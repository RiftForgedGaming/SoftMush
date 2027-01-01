//! Zero-dependency cross-platform dynamic shared-library loader (`LoadLibraryW`/`GetProcAddress`/
//! `FreeLibrary` on Windows; `dlopen`/`dlsym`/`dlclose` on Unix).
#![allow(unsafe_code)]

use std::ffi::{c_char, c_void, CString};
use std::mem::{size_of, transmute_copy};
use std::path::{Path, PathBuf};

use crate::types::{BackendKind, GpuError, GpuResult};

#[cfg(windows)]
mod os {
    use std::ffi::{c_char, c_void};
    use std::os::windows::ffi::OsStrExt;
    use std::path::Path;

    #[link(name = "kernel32")]
    extern "system" {
        fn LoadLibraryW(lp_lib_file_name: *const u16) -> *mut c_void;
        fn GetProcAddress(h_module: *mut c_void, lp_proc_name: *const c_char) -> *mut c_void;
        fn FreeLibrary(h_lib_module: *mut c_void) -> i32;
        fn GetLastError() -> u32;
    }

    pub fn open(path: &Path) -> Result<*mut c_void, String> {
        let wide: Vec<u16> = path
            .as_os_str()
            .encode_wide()
            .chain(std::iter::once(0))
            .collect();
        // SAFETY: `wide` is a valid NUL-terminated UTF-16 string live across `LoadLibraryW`.
        let handle = unsafe { LoadLibraryW(wide.as_ptr()) };
        if handle.is_null() {
            // SAFETY: `GetLastError` reads the calling thread's last Win32 error code.
            let code = unsafe { GetLastError() };
            Err(format!("LoadLibraryW failed with Win32 error {code}"))
        } else {
            Ok(handle)
        }
    }

    pub fn sym(handle: *mut c_void, name: *const c_char) -> *mut c_void {
        // SAFETY: `handle` is a valid module returned by `LoadLibraryW` and `name` is NUL-terminated.
        unsafe { GetProcAddress(handle, name) }
    }

    pub fn close(handle: *mut c_void) {
        if !handle.is_null() {
            // SAFETY: `handle` is a valid module handle owned exclusively by `DynLib::drop`.
            unsafe {
                let _ = FreeLibrary(handle);
            }
        }
    }
}

#[cfg(unix)]
mod os {
    use std::ffi::{c_char, c_int, c_void, CStr, CString};
    use std::os::unix::ffi::OsStrExt;
    use std::path::Path;

    const RTLD_NOW: c_int = 2;
    #[cfg(target_os = "macos")]
    const RTLD_LOCAL: c_int = 4;
    #[cfg(not(target_os = "macos"))]
    const RTLD_LOCAL: c_int = 0;

    extern "C" {
        fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
        fn dlclose(handle: *mut c_void) -> c_int;
        fn dlerror() -> *const c_char;
    }

    pub fn open(path: &Path) -> Result<*mut c_void, String> {
        let cpath = CString::new(path.as_os_str().as_bytes())
            .map_err(|_| "library path contains interior NUL byte".to_string())?;
        // SAFETY: `cpath` is a valid NUL-terminated C string live across `dlopen`.
        let handle = unsafe { dlopen(cpath.as_ptr(), RTLD_NOW | RTLD_LOCAL) };
        if handle.is_null() {
            // SAFETY: `dlerror` returns a thread-local C string or NULL.
            let err_ptr = unsafe { dlerror() };
            let msg = if err_ptr.is_null() {
                "dlopen returned NULL".to_string()
            } else {
                // SAFETY: `err_ptr` is non-null NUL-terminated string from `dlerror`.
                unsafe { CStr::from_ptr(err_ptr) }
                    .to_string_lossy()
                    .into_owned()
            };
            Err(msg)
        } else {
            Ok(handle)
        }
    }

    pub fn sym(handle: *mut c_void, name: *const c_char) -> *mut c_void {
        // SAFETY: `handle` is a live `dlopen` handle and `name` is NUL-terminated.
        unsafe { dlsym(handle, name) }
    }

    pub fn close(handle: *mut c_void) {
        if !handle.is_null() {
            // SAFETY: `handle` is a live `dlopen` handle owned exclusively by `DynLib::drop`.
            unsafe {
                let _ = dlclose(handle);
            }
        }
    }
}

/// Owned handle to a dynamically loaded shared library (`.dll` / `.so` / `.dylib`).
#[derive(Debug)]
pub(crate) struct DynLib {
    handle: *mut c_void,
    path: PathBuf,
}

// SAFETY: OS dynamic module handles (`HMODULE` / `dlopen` handle) are immutable opaque tokens that
// remain valid across threads until `DynLib::drop` unloads the library when the last `Arc` drops.
unsafe impl Send for DynLib {}
// SAFETY: `GetProcAddress`/`dlsym` and exported C function pointers are safe to reference across
// threads for the lifetime of the loaded module.
unsafe impl Sync for DynLib {}

impl DynLib {
    /// Opens a dynamic library from an explicit path.
    pub(crate) fn open(backend: BackendKind, path: &Path) -> GpuResult<Self> {
        os::open(path)
            .map(|handle| Self {
                handle,
                path: path.to_path_buf(),
            })
            .map_err(|detail| GpuError::LibraryNotFound {
                backend,
                searched: vec![path.to_path_buf()],
                detail,
            })
    }

    /// Tries a list of candidate paths in order, returning the first library that loads cleanly.
    pub(crate) fn open_first(backend: BackendKind, candidates: &[PathBuf]) -> GpuResult<Self> {
        let mut last_err = String::from("no candidate paths found");
        for cand in candidates {
            // Skip nonexistent explicit file paths so we report a clean error unless it's a bare
            // OS library name (no parent directory) resolved via PATH / LD_LIBRARY_PATH.
            let is_bare = cand.parent().map_or(true, |p| p.as_os_str().is_empty());
            if !is_bare && !cand.exists() {
                continue;
            }
            match os::open(cand) {
                Ok(handle) => {
                    return Ok(Self {
                        handle,
                        path: cand.clone(),
                    });
                }
                Err(e) => {
                    last_err = format!("{}: {e}", cand.display());
                }
            }
        }
        Err(GpuError::LibraryNotFound {
            backend,
            searched: candidates.to_vec(),
            detail: last_err,
        })
    }

    /// Returns the filesystem path or name from which this library was loaded.
    #[inline]
    pub(crate) fn path(&self) -> &Path {
        &self.path
    }

    /// Resolves a C function pointer symbol of type `T`.
    ///
    /// # Safety
    /// Caller must ensure `T` is a C ABI function pointer type whose signature matches the
    /// exported symbol `symbol` verbatim.
    pub(crate) unsafe fn resolve<T: Copy>(
        &self,
        backend: BackendKind,
        symbol: &'static str,
    ) -> GpuResult<T> {
        debug_assert_eq!(size_of::<T>(), size_of::<*mut c_void>());
        let cname =
            CString::new(symbol).map_err(|_| GpuError::SymbolNotFound { backend, symbol })?;
        let ptr = os::sym(self.handle, cname.as_ptr() as *const c_char);
        if ptr.is_null() {
            return Err(GpuError::SymbolNotFound { backend, symbol });
        }
        // SAFETY: `ptr` is a non-null symbol address returned by `GetProcAddress`/`dlsym`, and
        // caller guarantees `T` is a matching C ABI `extern "C" fn` pointer type of pointer size.
        Ok(unsafe { transmute_copy::<*mut c_void, T>(&ptr) })
    }
}

impl Drop for DynLib {
    fn drop(&mut self) {
        os::close(self.handle);
        self.handle = std::ptr::null_mut();
    }
}

/// Builds a prioritized list of candidate library paths for a native SoftMush backend DLL/SO.
pub(crate) fn candidate_library_paths(
    env_var: &str,
    subdir: &str,
    base_name: &str,
) -> Vec<PathBuf> {
    let filename = platform_lib_filename(base_name);
    let mut out = Vec::new();

    if let Ok(custom) = std::env::var(env_var) {
        if !custom.is_empty() {
            out.push(PathBuf::from(custom));
        }
    }

    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            push_unique(&mut out, dir.join(&filename));
            for anc in dir.ancestors().take(5) {
                push_unique(&mut out, anc.join(subdir).join(&filename));
            }
        }
    }

    if let Ok(cwd) = std::env::current_dir() {
        for anc in cwd.ancestors().take(5) {
            push_unique(&mut out, anc.join(subdir).join(&filename));
        }
    }

    let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    for anc in manifest.ancestors().take(4) {
        push_unique(&mut out, anc.join(subdir).join(&filename));
    }

    push_unique(&mut out, PathBuf::from(&filename));
    out
}

fn push_unique(list: &mut Vec<PathBuf>, p: PathBuf) {
    if !list.iter().any(|existing| existing == &p) {
        list.push(p);
    }
}

/// Formats a platform shared-library filename (`foo.dll` / `libfoo.dylib` / `libfoo.so`).
pub(crate) fn platform_lib_filename(base_name: &str) -> String {
    #[cfg(windows)]
    {
        format!("{base_name}.dll")
    }
    #[cfg(target_os = "macos")]
    {
        format!("lib{base_name}.dylib")
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        format!("lib{base_name}.so")
    }
}
