//! Deterministic `DataLoader`, datasets, and resumable epoch/cursor state.
//!
//! Pure `std` implementation with `#![deny(unsafe_code)]`, deterministic Fisher-Yates
//! shuffling via [`Rng`], contiguous non-overlapping `u16` little-endian token shard loading
//! with exact wrap and target-coverage tracking, and strict `.smpt` metadata serialization.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::sync::Mutex;

use crate::rng::Rng;
use crate::Tensor;

/// A single input/target sample pair yielded by a [`Dataset`].
#[derive(Debug, Clone)]
pub struct Sample {
    /// Input tensor for this sample.
    pub input: Tensor,
    /// Target tensor for this sample.
    pub target: Tensor,
}

/// Random-access dataset yielding [`Sample`] pairs.
pub trait Dataset {
    /// Returns the total number of samples in the dataset.
    fn len(&self) -> usize;

    /// Returns `true` if the dataset contains no samples.
    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Returns the sample at index `idx`.
    fn get(&self, idx: usize) -> Sample;
}

/// In-memory dataset backed by parallel vectors of input and target tensors.
#[derive(Debug, Clone)]
pub struct TensorDataset {
    xs: Vec<Tensor>,
    ys: Vec<Tensor>,
}

impl TensorDataset {
    /// Creates a new [`TensorDataset`] from parallel input (`xs`) and target (`ys`) vectors.
    ///
    /// Returns an error if `xs.len() != ys.len()`.
    pub fn new(xs: Vec<Tensor>, ys: Vec<Tensor>) -> Result<Self, String> {
        if xs.len() != ys.len() {
            return Err(format!(
                "TensorDataset length mismatch: xs has {} items, ys has {} items",
                xs.len(),
                ys.len()
            ));
        }
        Ok(Self { xs, ys })
    }
}

impl Dataset for TensorDataset {
    fn len(&self) -> usize {
        self.xs.len()
    }

    fn get(&self, idx: usize) -> Sample {
        Sample {
            input: self.xs[idx].clone(),
            target: self.ys[idx].clone(),
        }
    }
}

#[derive(Debug)]
struct CoverageState {
    covered: Vec<bool>,
    unique_covered: usize,
    wraps: u64,
    last_start: Option<usize>,
}

/// Contiguous `u16` little-endian token shard dataset yielding non-overlapping causal LM windows.
///
/// Each window consumes `stride = seq_len + 1` consecutive tokens:
/// - `input = tok[start..start + seq_len]`
/// - `target = tok[start + 1..start + seq_len + 1]`
///
/// Tracks exact wrap count and deduplicated target token coverage via a `Vec<bool>` bitset.
#[derive(Debug)]
pub struct TokenShardDataset {
    tokens: Vec<u16>,
    seq_len: usize,
    vocab_size: usize,
    stride: usize,
    num_windows: usize,
    coverage: Mutex<CoverageState>,
}

impl TokenShardDataset {
    /// Opens and validates a little-endian `u16` token shard file from disk.
    ///
    /// Rejects:
    /// - odd byte length (`len_bytes % 2 != 0`)
    /// - `seq_len == 0`
    /// - `vocab_size == 0`
    /// - `total_tokens <= seq_len`
    /// - any `token_id >= vocab_size`
    pub fn open(path: &Path, seq_len: usize, vocab_size: usize) -> Result<Self, String> {
        let bytes = fs::read(path)
            .map_err(|e| format!("failed to read token shard '{}': {e}", path.display()))?;
        Self::from_bytes(&bytes, seq_len, vocab_size)
    }

    /// Parses and validates a little-endian `u16` token shard from raw bytes.
    ///
    /// Rejects:
    /// - odd byte length (`bytes.len() % 2 != 0`)
    /// - `seq_len == 0`
    /// - `vocab_size == 0`
    /// - `total_tokens <= seq_len`
    /// - any `token_id >= vocab_size`
    pub fn from_bytes(bytes: &[u8], seq_len: usize, vocab_size: usize) -> Result<Self, String> {
        if seq_len == 0 {
            return Err("TokenShardDataset requires seq_len > 0".to_string());
        }
        if vocab_size == 0 {
            return Err("TokenShardDataset requires vocab_size > 0".to_string());
        }
        if bytes.len() % 2 != 0 {
            return Err(format!(
                "TokenShardDataset requires even byte length for u16 LE shard, got {} bytes",
                bytes.len()
            ));
        }

        let total_tokens = bytes.len() / 2;
        if total_tokens <= seq_len {
            return Err(format!(
                "TokenShardDataset requires total_tokens > seq_len, got total_tokens={total_tokens}, seq_len={seq_len}"
            ));
        }

        let mut tokens = Vec::with_capacity(total_tokens);
        for (i, chunk) in bytes.chunks_exact(2).enumerate() {
            let id = u16::from_le_bytes([chunk[0], chunk[1]]);
            if (id as usize) >= vocab_size {
                return Err(format!(
                    "TokenShardDataset token out of bounds at offset {i}: token_id={id} >= vocab_size={vocab_size}"
                ));
            }
            tokens.push(id);
        }

        let stride = seq_len + 1;
        let num_windows = total_tokens / stride;
        let coverage = Mutex::new(CoverageState {
            covered: vec![false; total_tokens],
            unique_covered: 0,
            wraps: 0,
            last_start: None,
        });

        Ok(Self {
            tokens,
            seq_len,
            vocab_size,
            stride,
            num_windows,
            coverage,
        })
    }

    /// Returns the sequence length per window.
    pub fn seq_len(&self) -> usize {
        self.seq_len
    }

    /// Returns the configured vocabulary size.
    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    /// Returns the stride (`seq_len + 1`) between non-overlapping windows.
    pub fn stride(&self) -> usize {
        self.stride
    }

    /// Returns the total number of tokens in the shard.
    pub fn total_tokens(&self) -> usize {
        self.tokens.len()
    }

    /// Returns the number of times reads have wrapped back to or behind the previous window start.
    pub fn wraps(&self) -> u64 {
        self.coverage.lock().expect("coverage mutex poisoned").wraps
    }

    /// Returns the exact deduplicated count of target token offsets read so far.
    pub fn unique_targets_covered(&self) -> usize {
        self.coverage
            .lock()
            .expect("coverage mutex poisoned")
            .unique_covered
    }
}

impl Dataset for TokenShardDataset {
    fn len(&self) -> usize {
        self.num_windows
    }

    fn get(&self, idx: usize) -> Sample {
        let win_idx = idx % self.num_windows;
        let start = win_idx * self.stride;
        let target_start = start + 1;
        let target_end = target_start + self.seq_len;

        let input_data: Vec<f32> = self.tokens[start..start + self.seq_len]
            .iter()
            .map(|&t| t as f32)
            .collect();
        let target_data: Vec<f32> = self.tokens[target_start..target_end]
            .iter()
            .map(|&t| t as f32)
            .collect();

        {
            let mut cov = self.coverage.lock().expect("coverage mutex poisoned");
            if let Some(prev) = cov.last_start {
                if start <= prev {
                    cov.wraps += 1;
                }
            }
            cov.last_start = Some(start);
            for pos in target_start..target_end {
                if !cov.covered[pos] {
                    cov.covered[pos] = true;
                    cov.unique_covered += 1;
                }
            }
        }

        Sample {
            input: Tensor::from_vec(input_data, &[self.seq_len]),
            target: Tensor::from_vec(target_data, &[self.seq_len]),
        }
    }
}

const META_EPOCH: &str = "dataloader.epoch";
const META_CURSOR: &str = "dataloader.cursor";
const META_DATASET_LEN: &str = "dataloader.dataset_len";
const META_BATCH_SIZE: &str = "dataloader.batch_size";
const META_SHUFFLE: &str = "dataloader.shuffle";
const META_SEED: &str = "dataloader.seed";

/// Serializable iteration state for [`DataLoader`], suitable for embedding in `.smpt` metadata.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DataLoaderState {
    /// Current epoch number (0-indexed).
    pub epoch: u64,
    /// Current sample cursor within the epoch permutation.
    pub cursor: usize,
    /// Number of samples in the dataset when state was captured.
    pub dataset_len: usize,
    /// Batch size when state was captured.
    pub batch_size: usize,
    /// Whether shuffling was enabled when state was captured.
    pub shuffle: bool,
    /// Base PRNG seed used to deterministically reconstruct per-epoch permutations.
    pub seed: u64,
}

impl DataLoaderState {
    /// Encodes this state as key-value metadata entries for `.smpt` embedding.
    pub fn to_metadata_entries(&self) -> Vec<(String, String)> {
        vec![
            (META_EPOCH.to_string(), self.epoch.to_string()),
            (META_CURSOR.to_string(), self.cursor.to_string()),
            (META_DATASET_LEN.to_string(), self.dataset_len.to_string()),
            (META_BATCH_SIZE.to_string(), self.batch_size.to_string()),
            (META_SHUFFLE.to_string(), self.shuffle.to_string()),
            (META_SEED.to_string(), self.seed.to_string()),
        ]
    }

    /// Decodes a [`DataLoaderState`] strictly from a metadata map.
    pub fn from_metadata(map: &BTreeMap<String, String>) -> Result<Self, String> {
        fn parse_field<T: std::str::FromStr>(
            map: &BTreeMap<String, String>,
            key: &str,
        ) -> Result<T, String>
        where
            T::Err: std::fmt::Display,
        {
            let raw = map
                .get(key)
                .ok_or_else(|| format!("missing DataLoader metadata key '{key}'"))?;
            raw.parse::<T>().map_err(|e| {
                format!("invalid DataLoader metadata value for '{key}' ('{raw}'): {e}")
            })
        }

        Ok(Self {
            epoch: parse_field(map, META_EPOCH)?,
            cursor: parse_field(map, META_CURSOR)?,
            dataset_len: parse_field(map, META_DATASET_LEN)?,
            batch_size: parse_field(map, META_BATCH_SIZE)?,
            shuffle: parse_field(map, META_SHUFFLE)?,
            seed: parse_field(map, META_SEED)?,
        })
    }
}

/// Deterministic, resumable batch loader over any [`Dataset`].
pub struct DataLoader<D: Dataset> {
    dataset: D,
    batch_size: usize,
    shuffle: bool,
    drop_last: bool,
    seed: u64,
    epoch: u64,
    cursor: usize,
    order: Vec<usize>,
}

impl<D: Dataset> DataLoader<D> {
    /// Creates a new [`DataLoader`].
    ///
    /// Returns an error if `batch_size == 0`.
    pub fn new(
        dataset: D,
        batch_size: usize,
        shuffle: bool,
        drop_last: bool,
        seed: u64,
    ) -> Result<Self, String> {
        if batch_size == 0 {
            return Err("DataLoader requires batch_size > 0".to_string());
        }
        let order = build_order(dataset.len(), shuffle, seed, 0);
        Ok(Self {
            dataset,
            batch_size,
            shuffle,
            drop_last,
            seed,
            epoch: 0,
            cursor: 0,
            order,
        })
    }

    /// Returns the next batch of samples, or `None` when the current epoch is exhausted.
    ///
    /// When returning `None` at epoch end, the loader advances `epoch`, resets `cursor` to `0`,
    /// and prepares the deterministic permutation for the next epoch so subsequent calls continue
    /// seamlessly.
    pub fn next_batch(&mut self) -> Option<Vec<Sample>> {
        let total = self.order.len();
        if total == 0 {
            return None;
        }
        let remaining = total.saturating_sub(self.cursor);
        if remaining == 0 || (self.drop_last && remaining < self.batch_size) {
            self.epoch = self.epoch.wrapping_add(1);
            self.cursor = 0;
            self.order = build_order(self.dataset.len(), self.shuffle, self.seed, self.epoch);
            return None;
        }

        let take = self.batch_size.min(remaining);
        let mut batch = Vec::with_capacity(take);
        for &idx in &self.order[self.cursor..self.cursor + take] {
            batch.push(self.dataset.get(idx));
        }
        self.cursor += take;
        Some(batch)
    }

    /// Captures the current resumable loader state.
    pub fn state(&self) -> DataLoaderState {
        DataLoaderState {
            epoch: self.epoch,
            cursor: self.cursor,
            dataset_len: self.dataset.len(),
            batch_size: self.batch_size,
            shuffle: self.shuffle,
            seed: self.seed,
        }
    }

    /// Restores a previously saved [`DataLoaderState`], strictly validating configuration match.
    ///
    /// Rejects mismatches in `dataset_len`, `batch_size`, or `shuffle`, as well as out-of-range
    /// `cursor > dataset_len`.
    pub fn load_state(&mut self, st: &DataLoaderState) -> Result<(), String> {
        let actual_len = self.dataset.len();
        if st.dataset_len != actual_len {
            return Err(format!(
                "DataLoaderState dataset_len mismatch: state has {}, loader has {actual_len}",
                st.dataset_len
            ));
        }
        if st.batch_size != self.batch_size {
            return Err(format!(
                "DataLoaderState batch_size mismatch: state has {}, loader has {}",
                st.batch_size, self.batch_size
            ));
        }
        if st.shuffle != self.shuffle {
            return Err(format!(
                "DataLoaderState shuffle mismatch: state has {}, loader has {}",
                st.shuffle, self.shuffle
            ));
        }
        if st.cursor > actual_len {
            return Err(format!(
                "DataLoaderState cursor out of range: cursor={} > dataset_len={actual_len}",
                st.cursor
            ));
        }

        self.epoch = st.epoch;
        self.cursor = st.cursor;
        self.seed = st.seed;
        self.order = build_order(actual_len, self.shuffle, self.seed, self.epoch);
        Ok(())
    }

    /// Returns a shared reference to the underlying dataset.
    pub fn dataset(&self) -> &D {
        &self.dataset
    }

    /// Returns a mutable reference to the underlying dataset.
    pub fn dataset_mut(&mut self) -> &mut D {
        &mut self.dataset
    }
}

fn build_order(len: usize, shuffle: bool, seed: u64, epoch: u64) -> Vec<usize> {
    if !shuffle {
        return (0..len).collect();
    }
    let mixed = seed ^ epoch.wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(17);
    let mut rng = Rng::new(mixed);
    rng.randperm(len)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_id_dataset(n: usize) -> TensorDataset {
        let xs: Vec<Tensor> = (0..n)
            .map(|i| Tensor::from_slice(&[i as f32], &[1]))
            .collect();
        let ys: Vec<Tensor> = (0..n)
            .map(|i| Tensor::from_slice(&[(i * 10) as f32], &[1]))
            .collect();
        TensorDataset::new(xs, ys).unwrap()
    }

    fn tokens_to_le_bytes(tokens: &[u16]) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(tokens.len() * 2);
        for &t in tokens {
            bytes.extend_from_slice(&t.to_le_bytes());
        }
        bytes
    }

    fn batch_ids(batch: &[Sample]) -> Vec<usize> {
        batch.iter().map(|s| s.input.to_vec()[0] as usize).collect()
    }

    #[test]
    fn rejects_invalid_configurations() {
        // batch_size == 0
        assert!(DataLoader::new(make_id_dataset(4), 0, false, false, 7).is_err());

        // seq_len == 0
        let valid_bytes = tokens_to_le_bytes(&[0, 1, 2, 3]);
        assert!(TokenShardDataset::from_bytes(&valid_bytes, 0, 16).is_err());

        // vocab_size == 0
        assert!(TokenShardDataset::from_bytes(&valid_bytes, 2, 0).is_err());

        // odd-byte shard
        assert!(TokenShardDataset::from_bytes(&[0u8, 1u8, 2u8], 1, 16).is_err());

        // len <= seq_len
        let two_tokens = tokens_to_le_bytes(&[0, 1]);
        assert!(TokenShardDataset::from_bytes(&two_tokens, 2, 16).is_err());
        assert!(TokenShardDataset::from_bytes(&two_tokens, 3, 16).is_err());

        // OOB token ID
        let oob_bytes = tokens_to_le_bytes(&[0, 1, 16, 2]);
        assert!(TokenShardDataset::from_bytes(&oob_bytes, 2, 16).is_err());

        // TensorDataset length mismatch
        assert!(TensorDataset::new(vec![Tensor::zeros(&[1])], vec![]).is_err());
    }

    #[test]
    fn six_token_fixture_unique_targets_and_wraps() {
        // Raw tokens [10, 11, 12, 13, 14, 15], seq_len=2, stride=3 -> 2 windows:
        // win 0 (start=0): input=[10,11], target=[11,12] (target offsets [1,2])
        // win 1 (start=3): input=[13,14], target=[14,15] (target offsets [4,5])
        let bytes = tokens_to_le_bytes(&[10, 11, 12, 13, 14, 15]);
        let ds = TokenShardDataset::from_bytes(&bytes, 2, 32).unwrap();
        assert_eq!(ds.seq_len(), 2);
        assert_eq!(ds.stride(), 3);
        assert_eq!(ds.total_tokens(), 6);
        assert_eq!(ds.len(), 2);

        // 3 reads starting at [0, 3, 0]
        let s0 = ds.get(0);
        assert_eq!(s0.input.to_vec(), vec![10.0, 11.0]);
        assert_eq!(s0.target.to_vec(), vec![11.0, 12.0]);
        assert_eq!(ds.wraps(), 0);
        assert_eq!(ds.unique_targets_covered(), 2);

        let s1 = ds.get(1);
        assert_eq!(s1.input.to_vec(), vec![13.0, 14.0]);
        assert_eq!(s1.target.to_vec(), vec![14.0, 15.0]);
        assert_eq!(ds.wraps(), 0);
        assert_eq!(ds.unique_targets_covered(), 4);

        // Third read wraps back to start=0, re-reading target offsets [1,2]
        let s2 = ds.get(0);
        assert_eq!(s2.input.to_vec(), vec![10.0, 11.0]);
        assert_eq!(s2.target.to_vec(), vec![11.0, 12.0]);
        assert_eq!(ds.wraps(), 1);
        assert_eq!(ds.unique_targets_covered(), 4);
    }

    #[test]
    fn drop_last_true_and_false() {
        let mut keep = DataLoader::new(make_id_dataset(10), 4, false, false, 1).unwrap();
        let b1 = keep.next_batch().unwrap();
        let b2 = keep.next_batch().unwrap();
        let b3 = keep.next_batch().unwrap();
        assert_eq!(batch_ids(&b1), vec![0, 1, 2, 3]);
        assert_eq!(batch_ids(&b2), vec![4, 5, 6, 7]);
        assert_eq!(batch_ids(&b3), vec![8, 9]);
        assert!(keep.next_batch().is_none());
        assert_eq!(keep.state().epoch, 1);
        assert_eq!(keep.state().cursor, 0);

        let mut drop = DataLoader::new(make_id_dataset(10), 4, false, true, 1).unwrap();
        assert_eq!(batch_ids(&drop.next_batch().unwrap()), vec![0, 1, 2, 3]);
        assert_eq!(batch_ids(&drop.next_batch().unwrap()), vec![4, 5, 6, 7]);
        assert!(drop.next_batch().is_none());
        assert_eq!(drop.state().epoch, 1);
        assert_eq!(drop.state().cursor, 0);
    }

    #[test]
    fn shuffle_determinism_across_fresh_loaders() {
        let mut a = DataLoader::new(make_id_dataset(16), 4, true, false, 12345).unwrap();
        let mut b = DataLoader::new(make_id_dataset(16), 4, true, false, 12345).unwrap();
        let mut c = DataLoader::new(make_id_dataset(16), 4, true, false, 99999).unwrap();

        let mut seq_a = Vec::new();
        let mut seq_b = Vec::new();
        let mut seq_c = Vec::new();
        while let Some(batch) = a.next_batch() {
            seq_a.push(batch_ids(&batch));
        }
        while let Some(batch) = b.next_batch() {
            seq_b.push(batch_ids(&batch));
        }
        while let Some(batch) = c.next_batch() {
            seq_c.push(batch_ids(&batch));
        }

        assert_eq!(seq_a, seq_b);
        assert_ne!(seq_a, seq_c);
    }

    #[test]
    fn resume_5_save_restore_7_matches_12_uninterrupted() {
        let mut full = DataLoader::new(make_id_dataset(24), 2, true, false, 4242).unwrap();
        let mut expected = Vec::new();
        for _ in 0..12 {
            expected.push(batch_ids(&full.next_batch().unwrap()));
        }

        let mut part1 = DataLoader::new(make_id_dataset(24), 2, true, false, 4242).unwrap();
        let mut actual = Vec::new();
        for _ in 0..5 {
            actual.push(batch_ids(&part1.next_batch().unwrap()));
        }
        let saved_entries = part1.state().to_metadata_entries();
        let meta: BTreeMap<String, String> = saved_entries.into_iter().collect();
        let restored_state = DataLoaderState::from_metadata(&meta).unwrap();

        let mut part2 = DataLoader::new(make_id_dataset(24), 2, true, false, 0).unwrap();
        part2.load_state(&restored_state).unwrap();
        for _ in 0..7 {
            actual.push(batch_ids(&part2.next_batch().unwrap()));
        }

        assert_eq!(actual, expected);
    }

    #[test]
    fn load_state_rejects_config_mismatches() {
        let loader = DataLoader::new(make_id_dataset(12), 4, true, false, 7).unwrap();
        let base = loader.state();

        let mut mismatch_len = base.clone();
        mismatch_len.dataset_len = 11;
        let mut l = DataLoader::new(make_id_dataset(12), 4, true, false, 7).unwrap();
        assert!(l.load_state(&mismatch_len).is_err());

        let mut mismatch_bs = base.clone();
        mismatch_bs.batch_size = 2;
        assert!(l.load_state(&mismatch_bs).is_err());

        let mut mismatch_shuffle = base.clone();
        mismatch_shuffle.shuffle = false;
        assert!(l.load_state(&mismatch_shuffle).is_err());

        let mut oob_cursor = base;
        oob_cursor.cursor = 13;
        assert!(l.load_state(&oob_cursor).is_err());
    }
}
