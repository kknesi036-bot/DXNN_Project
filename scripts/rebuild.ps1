param([switch]$RefreshModels,[switch]$FullOptimization)
$ErrorActionPreference='Stop'
Set-Location (Split-Path $PSScriptRoot -Parent)
$root=$PWD.Path
function Confirm-TaskExit { if($LASTEXITCODE -ne 0){throw "명령 실패 $LASTEXITCODE"} }
if ($RefreshModels) {
    foreach ($file in @('models/meta_yolov8m/run.ps1','models/meta_yolov8m/split.ps1','models/ufld/run.ps1','models/yolov9t/reproduce.ps1')) {
        Set-Location $root
        & "$root/$file"
        Confirm-TaskExit
    }
    Set-Location $root
}
$wheel='dx_com-2.3.0-cp310-cp310-manylinux_2_31_x86_64.whl'
if (!(Test-Path "docker/$wheel")) {
    curl.exe -fSL "https://sdk.deepx.ai/release/dxcom/v2.3.0/$wheel" -o "docker/$wheel"
    Confirm-TaskExit
}
if ((Get-FileHash "docker/$wheel").Hash -ne '718c050c77d5b31ebe25962897d16af68ac795cdc8491cc689bd22b7e2771d2c') { throw 'SDK 해시 불일치' }
docker build -t dxnn-local:230 docker
Confirm-TaskExit
$runtime=Join-Path $root '../../work/dxrt'
if (!(Test-Path $runtime)) {
    git clone --branch v3.3.0 --depth 1 https://github.com/DEEPX-AI/dx_rt $runtime
    Confirm-TaskExit
}
if ((git -C $runtime rev-parse HEAD) -ne 'cef43f9a69a8df650ad9119b107df13cd3903836') {throw '파서 소스 확인 필요'}
docker build -t dxnn-parser:330ort -f docker/Dockerfile.ort $runtime
Confirm-TaskExit
$mount="${root}:/p"
foreach ($model in @('sample','original','ufld','640','768')) {
    $basic=[int](($model -eq '768') -and !$FullOptimization)
    docker run --rm --network none --memory 11g --cpus 10 --shm-size 1g -e "DX_FAST=$basic" -v $mount dxnn-local:230 python3 scripts/compile.py $model
    Confirm-TaskExit
    if ($basic) {Copy-Item validation/basic/meta_yolov8m_768.dxnn dxnn/ -Force}
}
docker run --rm --network none -v $mount dxnn-local:230 python3 scripts/verify.py
Confirm-TaskExit
docker run --rm --network none -v $mount dxnn-local:230 python3 scripts/cpu_test.py
Confirm-TaskExit
docker run --rm --network none -v $mount dxnn-parser:330ort bash scripts/parse.sh
Confirm-TaskExit

docker run --rm --network none -v $mount dxnn-local:230 python3 scripts/report.py
Confirm-TaskExit
docker run --rm --network none -v $mount dxnn-local:230 python3 scripts/package.py
Confirm-TaskExit
