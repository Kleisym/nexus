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

# Baseline ARM64 flags intentionally exclude +i8mm for ARMv8.2 compatibility.
$CommonFlags = @(
    "-std=c++20",
    "-O3",
    "-DNDEBUG",
    "-D_FILE_OFFSET_BITS=64",
    "-march=armv8.2-a+dotprod+fp16",
    "-I$NativeDir"
)

$ExtraDefs = @()
$ExtraObjs = @()
$I8mmObj = Join-Path $OutDir "nexus_quant_i8mm.o"

Write-Host "=== Using NDK: $NdkPath (API $ApiLevel) ==="
Write-Host "=== Probing isolated ARM64 I8MM kernel TU ==="
$SavedEap = $ErrorActionPreference
$ErrorActionPreference = "Continue"
$I8mmFlags = @(
    "-std=c++20",
    "-O3",
    "-DNDEBUG",
    "-D_FILE_OFFSET_BITS=64",
    "-march=armv8.2-a+dotprod+fp16+i8mm",
    "-DNEXUS_ENABLE_I8MM_KERNELS=1",
    "-I$NativeDir",
    "-fPIC",
    "-c",
    (Join-Path $NativeDir "nexus_quant_i8mm.cpp"),
    "-o",
    $I8mmObj
)
& $Clangxx @I8mmFlags 2>$null
$I8mmRc = $LASTEXITCODE
$ErrorActionPreference = $SavedEap

if ($I8mmRc -eq 0 -and (Test-Path $I8mmObj)) {
    $ExtraDefs += "-DNEXUS_ENABLE_I8MM_KERNELS=1"
    $ExtraObjs += $I8mmObj
    Write-Host "  ARM64 I8MM: enabled"
} else {
    if (Test-Path $I8mmObj) { Remove-Item -Force $I8mmObj }
    Write-Host "  ARM64 I8MM: skipped (NDK clang unsupported)"
}

Write-Host "=== Building libnexus_core.so (ARM64 NEON+DotProd+FP16) ==="
& $Clangxx @CommonFlags @ExtraDefs -fPIC -shared -DNEXUS_BUILD_DLL `
    (Join-Path $NativeDir "nexus_xplane.cpp") `
    (Join-Path $NativeDir "nexus_quant_kernels.cpp") `
    (Join-Path $NativeDir "nexus_kv_kernels.cpp") `
    (Join-Path $NativeDir "nexus_nexter.cpp") `
    (Join-Path $NativeDir "nexus_guard.cpp") `
    (Join-Path $NativeDir "nexus_ggml_bridge.cpp") `
    (Join-Path $NativeDir "nexus_sam.cpp") `
    (Join-Path $NativeDir "nexus_vision.cpp") `
    (Join-Path $NativeDir "nexus_moe_hypervisor.cpp") `
    (Join-Path $NativeDir "nexus_ssm_spec.cpp") `
    (Join-Path $NativeDir "nexus_layer_streamer.cpp") `
    (Join-Path $NativeDir "nexus_hybrid_kernels.cpp") `
    (Join-Path $NativeDir "nexus_nxq_kernels.cpp") `
    (Join-Path $NativeDir "nexus_lattice_kernels.cpp") `
    (Join-Path $NativeDir "nexus_fused_nxq.cpp") `
    @ExtraObjs `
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
