param(
    [string]$InputDir = "data\captures",
    [string]$OutputRoot = "runs",
    [string]$TorchIndexUrl = "https://download.pytorch.org/whl/cu121",
    [int]$MaxFrames = 80,
    [int]$FrameStride = 6,
    [int]$MaxImageSide = 960,
    [int]$MaxSplats = 8000,
    [int]$GsSteps = 500,
    [int]$GsRenderSide = 192,
    [int]$SplatSampleStride = 16,
    [switch]$CpuOnly,
    [switch]$SkipInstall
)

$ErrorActionPreference = "Stop"

function Resolve-RepoPath([string]$Path) {
    if ([System.IO.Path]::IsPathRooted($Path)) {
        return $Path
    }
    return Join-Path (Get-Location).Path $Path
}

$venvPython = Join-Path (Get-Location).Path ".venv\Scripts\python.exe"

if (-not (Test-Path $venvPython)) {
    Write-Host "[PathFree] Creating .venv"
    python -m venv .venv
}

if (-not $SkipInstall) {
    Write-Host "[PathFree] Installing Python dependencies"
    if ($CpuOnly) {
        & $venvPython -m pip install -e .
    } else {
        & $venvPython -m pip install torch --index-url $TorchIndexUrl
        & $venvPython -m pip install -e .
    }
}

$inputPath = Resolve-RepoPath $InputDir
if (-not (Test-Path $inputPath)) {
    New-Item -ItemType Directory -Force -Path $inputPath | Out-Null
    throw "No capture directory existed, so it was created: $inputPath. Put an .mp4/.mov video there and run again."
}

$video = Get-ChildItem -Path $inputPath -File |
    Where-Object { $_.Extension.ToLowerInvariant() -in @(".mp4", ".mov", ".m4v", ".avi", ".mkv", ".webm") } |
    Sort-Object LastWriteTime -Descending |
    Select-Object -First 1

if ($null -eq $video) {
    throw "No video file found in $inputPath. Put an .mp4/.mov video there and run again."
}

$stem = [System.IO.Path]::GetFileNameWithoutExtension($video.Name)
$timestamp = Get-Date -Format "yyyyMMdd_HHmmss"
$outputDir = Join-Path (Resolve-RepoPath $OutputRoot) "$stem`_$timestamp"

Write-Host "[PathFree] Input : $($video.FullName)"
Write-Host "[PathFree] Output: $outputDir"

& $venvPython -m pathfree_gs $video.FullName `
    --output $outputDir `
    --backend torch-gs `
    --max-frames $MaxFrames `
    --frame-stride $FrameStride `
    --max-image-side $MaxImageSide `
    --splat-sample-stride $SplatSampleStride `
    --max-splats $MaxSplats `
    --gs-steps $GsSteps `
    --gs-render-side $GsRenderSide

$viewer = Join-Path $outputDir "viewer.html"
Write-Host ""
Write-Host "[PathFree] Done."
Write-Host "[PathFree] Gaussian PLY: $(Join-Path $outputDir 'scene_gaussians.ply')"
Write-Host "[PathFree] Viewer HTML : $viewer"
Write-Host ""
Write-Host "Open directly:"
Write-Host "  $viewer"
Write-Host ""
Write-Host "Or serve the repository and open:"
Write-Host "  .\.venv\Scripts\python.exe -m http.server 8765 --bind 127.0.0.1"
Write-Host "  http://127.0.0.1:8765/$($viewer.Replace((Get-Location).Path + '\', '').Replace('\', '/'))"
