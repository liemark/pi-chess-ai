$ErrorActionPreference = "Stop"

$vswhere = Join-Path ([Environment]::GetFolderPath("ProgramFilesX86")) "Microsoft Visual Studio\Installer\vswhere.exe"
if (-not (Test-Path -LiteralPath $vswhere)) {
    throw "Install Visual Studio C++ Build Tools (x64) to build pi chess."
}
$vsPath = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (-not $vsPath) {
    throw "No Visual Studio installation with x64 C++ Build Tools was found."
}
$vcvars = Join-Path $vsPath "VC\Auxiliary\Build\vcvars64.bat"
$build = Join-Path $PSScriptRoot "build"
New-Item -ItemType Directory -Path $build -Force | Out-Null

Push-Location $build
try {
    $compile = 'cl /nologo /LD /MT /O2 /W4 /EHsc /openmp /std:c++17 /Fe:pichess_analysis_core.dll ..\game.cpp ..\search.cpp'
    & cmd.exe /d /c "call `"$vcvars`" >nul && $compile"
    if ($LASTEXITCODE -ne 0) {
        throw "Native build failed with exit code $LASTEXITCODE."
    }
    $target = Join-Path (Split-Path -Parent $PSScriptRoot) "python\pichess_analysis_core.dll"
    Copy-Item -LiteralPath (Join-Path $build "pichess_analysis_core.dll") -Destination $target -Force
    Write-Host "Built $target"
} finally {
    Pop-Location
}
