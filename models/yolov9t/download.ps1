$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
$rev='9790ed20d475be1e940a7e2a3f492a97c2ebed9b'
if (!(Test-Path original.onnx)) {curl.exe -fLsS --retry 3 'https://github.com/ankandrew/open-image-models/releases/download/assets/yolo-v9-t-384-license-plates-end2end.onnx' -o original.onnx}
if ((Get-FileHash original.onnx).Hash -ne '888397B96D761C89DB40BC9C305838E8652660F5E282C2CADEBBE8D2951A77A8'){throw '모델 해시 불일치'}
New-Item -ItemType Directory -Force samples | Out-Null
$i=0
foreach ($path in Get-Content samples.txt) {
    $i++
    if (!(Test-Path "samples/$i.jpg")) {curl.exe -fLsS --retry 3 "https://raw.githubusercontent.com/openalpr/benchmarks/$rev/$path" -o "samples/$i.jpg"
    if ($LASTEXITCODE){throw $path}}
}
curl.exe -fLsS --retry 3 https://raw.githubusercontent.com/ankandrew/open-image-models/f22000e02b30642f317cdba7755c0631638b109e/test/assets/car_image.webp -o samples/official.webp
if ($LASTEXITCODE){throw '공식 예제 다운로드 실패'}
