$ErrorActionPreference = 'Stop'
Push-Location $PSScriptRoot
try {
    & ./download.ps1
    Get-Content Dockerfile | docker build -t dxnn-plate:1 -
    if ($LASTEXITCODE) {throw '이미지 빌드 실패'}
    docker run --rm --network none --cpus 3 --memory 2g -v "${PWD}:/project" dxnn-plate:1 python -B verify.py
    if ($LASTEXITCODE) {throw 'ONNX 검증 실패'}
} finally {
    Pop-Location
}
