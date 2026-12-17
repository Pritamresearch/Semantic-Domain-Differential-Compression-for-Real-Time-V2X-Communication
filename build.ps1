$ErrorActionPreference = "Stop"

if (-not (Test-Path "build")) {
    New-Item -ItemType Directory -Path "build" | Out-Null
}

$cxxFlags = @("-std=c++20", "-O3", "-Wall", "-Wextra", "-Wpedantic", "-Iinclude")

Write-Host "Compiling test_carle.exe..."
& g++ @cxxFlags src/codec.cpp src/bitstream.cpp src/hybrid.cpp tests/test_carle.cpp -o build/test_carle.exe
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "Compiling carle_benchmark.exe..."
& g++ @cxxFlags src/codec.cpp src/bitstream.cpp src/hybrid.cpp src/benchmark.cpp -o build/carle_benchmark.exe
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "`nRunning unit tests..."
& .\build\test_carle.exe
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "`nRunning benchmark..."
& .\build\carle_benchmark.exe
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
