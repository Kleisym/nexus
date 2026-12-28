param(
    [string]$NdkPath = $env:ANDROID_NDK_HOME,
    [int]$ApiLevel = 28
)

$ErrorActionPreference = "Stop"

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$RepoRoot  = Split-Path -Parent $ScriptDir
$NativeDir = Join-Path $RepoRoot "native"
$OutDir    = Join-Path $ScriptDir "build_arm64"

if (-not $NdkPath) {
    $Candidates = @()
    if ($env:ANDROID_NDK_ROOT) { $Candidates += $env:ANDROID_NDK_ROOT }
    if ($env:ANDROID_HOME) {
        $NdkDir = Join-Path $env:ANDROID_HOME "ndk"
        if (Test-Path $NdkDir) {
            $Candidates += (Get-ChildItem $NdkDir -Directory | Sort-Object Name -Descending | Select-Object -ExpandProperty FullName)
        }
    }
    if ($env:LOCALAPPDATA) {
        $LocalNdk = Join-Path $env:LOCALAPPDATA "Android\Sdk\ndk"
        if (Test-Path $LocalNdk) {
            $Candidates += (Get-ChildItem $LocalNdk -Directory | Sort-Object Name -Descending | Select-Object -ExpandProperty FullName)
        }
    }
    $DefaultSdkNdk = Join-Path $env:SystemDrive "android-sdk\ndk"
    if (Test-Path $DefaultSdkNdk) {
        $Candidates += (Get-ChildItem $DefaultSdkNdk -Directory | Sort-Object Name -Descending | Select-Object -ExpandProperty FullName)
    }
    if ($Candidates.Count -gt 0) {
        $NdkPath = $Candidates[0]
    }
}

if (-not $NdkPath -or -not (Test-Path $NdkPath)) {
    throw "Android NDK not found. Set ANDROID_NDK_HOME or pass -NdkPath."
}

$ToolchainBin = Join-Path $NdkPath "toolchains\llvm\prebuilt\windows-x86_64\bin"
$Clangxx = Join-Path $ToolchainBin "aarch64-linux-android$ApiLevel-clang++.cmd"
if (-not (Test-Path $Clangxx)) {
    $Clangxx = Join-Path $ToolchainBin "aarch64-linux-android$ApiLevel-clang++"
}
if (-not (Test-Path $Clangxx)) {
    throw "NDK compiler not found: $Clangxx"
}

New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

$CommonFlags = @(
    "-std=c++20",
    "-O3",
    "-DNDEBUG",
    "-D_FILE_OFFSET_BITS=64",
    "-march=armv8.2-a+dotprod+fp16",
    "-I$NativeDir"
)

Write-Host "=== Using NDK: $NdkPath (API $ApiLevel) ==="
Write-Host "=== Building libnexus_core.so (ARM64 NEON+DotProd+FP16) ==="
& $Clangxx @CommonFlags -fPIC -shared -DNEXUS_BUILD_DLL `
    (Join-Path $NativeDir "nexus_xplane.cpp") `
    (Join-Path $NativeDir "nexus_quant_kernels.cpp") `
    (Join-Path $NativeDir "nexus_kv_kernels.cpp") `
    (Join-Path $NativeDir "nexus_nexter.cpp") `
    (Join-Path $NativeDir "nexus_guard.cpp") `
    (Join-Path $NativeDir "nexus_ggml_bridge.cpp") `
    -pthread -llog `
    -o (Join-Path $OutDir "libnexus_core.so")
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "=== Building nexus_tests_arm64 ==="
& $Clangxx @CommonFlags -fPIE -pie `
    (Join-Path $NativeDir "nexus_tests.cpp") `
    "-L$OutDir" "-lnexus_core" '-Wl,-rpath,$ORIGIN' -pthread `
    -o (Join-Path $OutDir "nexus_tests_arm64")
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "=== ANDROID ARM64 BUILD SUCCESS ==="
Get-ChildItem $OutDir | Select-Object Name, Length
