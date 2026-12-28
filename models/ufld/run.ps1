$ErrorActionPreference='Stop'
Set-Location $PSScriptRoot
$sha='353df107756b8c03c22c27201e33fc63d84ecfe6'
if (!(Test-Path source)) {
    git clone https://github.com/cfzd/Ultra-Fast-Lane-Detection.git source
    git -C source checkout --detach $sha
}
if ((git -C source rev-parse HEAD) -ne $sha) {throw '코드 버전 불일치'}
if (!(Test-Path culane_18.pth)) {
    curl.exe -fsSL --retry 2 'https://drive.usercontent.google.com/download?id=1zXBRTw50WOzvUp6XKsi8Zrk3MUC3uFuq&export=download&confirm=t' -o culane_18.pth
}
if ((Get-FileHash culane_18.pth).Hash -ne '7CB18E128FDA9F7F6BE36A338DD8E7A2A948CE2A03DAD878F0E651409B4A5B51') {throw '가중치 불일치'}
New-Item -Force -ItemType Directory calibration,result | Out-Null
foreach ($r in (Get-Content -Raw roads.json | ConvertFrom-Json)) {
    if (!(Test-Path $r.path)) {curl.exe -fsSL --retry 2 $r.url -o $r.path}
    if ((Get-FileHash $r.path).Hash -ne $r.sha256) {throw $r.path}
}
Get-Content Dockerfile | docker build -t dxnn-ufld:1 -
if ($LASTEXITCODE) {throw '빌드 실패'}
docker run --rm --network none --read-only --tmpfs /tmp --memory 4g --cpus 3 --cap-drop ALL --security-opt no-new-privileges -v "${PWD}:/data:ro" -v "${PWD}/result:/result" -w /data dxnn-ufld:1 python -u export.py
if ($LASTEXITCODE) {throw '변환 실패'}
