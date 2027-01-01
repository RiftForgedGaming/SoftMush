<#
.SYNOPSIS
    CPU-only build script for SoftMush opt-in CUDA backend (softmush_cuda.dll + softmush_cuda.lib).
.DESCRIPTION
    Compiles softmush_cuda.cu using CUDA Toolkit v12.9 nvcc.exe (with cublas_v2.h + cublas.lib) and VS 18 MSVC 14.44 (vcvars64.bat -vcvars_ver=14.44) targeting
    sm_86 (RTX 3060), sm_89 (RTX 4060), and compute_89 PTX (forward compatibility for Blackwell
    and future NVIDIA GPUs), with /W3 and 0 warnings.
    Does NOT execute any GPU code.
#>
param(
    [string]$CudaRoot = "",
    [string]$OutDir = $PSScriptRoot
)

$ErrorActionPreference = "Stop"

if (-not $CudaRoot) {
    $cudaBase = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA"
    $candidates = @(
        (Join-Path $cudaBase "v12.9"),
        (Join-Path $cudaBase "v12.8"),
        (Join-Path $cudaBase "v12.6")
    )
    foreach ($cand in $candidates) {
        $nvccCand    = Join-Path $cand "bin\nvcc.exe"
        $hdrCand     = Join-Path $cand "include\cublas_v2.h"
        $libCand     = Join-Path $cand "lib\x64\cublas.lib"
        if ((Test-Path $nvccCand) -and (Test-Path $hdrCand) -and (Test-Path $libCand)) {
            $CudaRoot = $cand
            break
        }
    }
    if (-not $CudaRoot) {
        throw "No CUDA toolkit with nvcc.exe + cublas_v2.h + cublas.lib found under $cudaBase."
    }
}

$NvccPath = Join-Path $CudaRoot "bin\nvcc.exe"
if (-not (Test-Path $NvccPath)) {
    throw "nvcc.exe not found at: $NvccPath"
}

# Locate vcvars64.bat (prefer VS 18, fallback to VS 2022)
$vcvarsCandidates = @(
    "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat",
    "C:\Program Files\Microsoft Visual Studio\18\BuildTools\VC\Auxiliary\Build\vcvars64.bat",
    "C:\Program Files\Microsoft Visual Studio\18\Professional\VC\Auxiliary\Build\vcvars64.bat",
    "C:\Program Files\Microsoft Visual Studio\18\Enterprise\VC\Auxiliary\Build\vcvars64.bat",
    "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat",
    "C:\Program Files\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat",
    "C:\Program Files\Microsoft Visual Studio\2022\Professional\VC\Auxiliary\Build\vcvars64.bat",
    "C:\Program Files\Microsoft Visual Studio\2022\Enterprise\VC\Auxiliary\Build\vcvars64.bat"
)

$vcvars = $vcvarsCandidates | Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $vcvars) {
    throw "vcvars64.bat not found in standard Visual Studio 18/2022 locations."
}

# Prefer MSVC v143 (14.44) side-by-side toolset inside VS 18 if present (avoids cudafe++ crash on 14.52)
$vcvarsVerArg = ""
if ($vcvars -like "*\18\*") {
    $vcRoot = Split-Path (Split-Path (Split-Path $vcvars -Parent) -Parent) -Parent
    $msvcDir = Join-Path $vcRoot "Tools\MSVC"
    $v144 = Get-ChildItem $msvcDir -Directory -ErrorAction SilentlyContinue |
        Where-Object { $_.Name -like "14.44.*" } |
        Select-Object -First 1
    if ($v144) {
        $vcvarsVerArg = "-vcvars_ver=14.44"
    }
}

$src = Join-Path $PSScriptRoot "softmush_cuda.cu"
$dll = Join-Path $OutDir "softmush_cuda.dll"

Write-Host "Using vcvars64 : $vcvars $vcvarsVerArg"
Write-Host "Using nvcc     : $NvccPath"
Write-Host "Building DLL   : $dll (targets: sm_86, sm_89, compute_89 PTX)"

$nvccArgs = @(
    "-O3",
    "--shared",
    "-gencode", "arch=compute_86,code=sm_86",
    "-gencode", "arch=compute_89,code=sm_89",
    "-gencode", "arch=compute_89,code=compute_89",
    "-Xcompiler", "/W3",
    "-lcublas",
    "-o", "`"$dll`"",
    "`"$src`""
) -join " "

$cmd = "`"$vcvars`" $vcvarsVerArg >nul && `"$NvccPath`" $nvccArgs"
cmd.exe /c $cmd
if ($LASTEXITCODE -ne 0) {
    throw "nvcc build failed with exit code $LASTEXITCODE"
}

Write-Host "Build succeeded:"
Get-Item (Join-Path $OutDir "softmush_cuda.dll"), (Join-Path $OutDir "softmush_cuda.lib") -ErrorAction SilentlyContinue |
    Select-Object Name, Length, LastWriteTime
