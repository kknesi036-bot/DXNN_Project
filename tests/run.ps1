param([switch]$Recompile)
$ErrorActionPreference='Stop'
$root=(Resolve-Path "$PSScriptRoot/..").Path
$w=Join-Path $root ("../../work/tdd-"+[guid]::NewGuid().ToString('N'))
Set-Location $root
function Confirm-ExitCode {if($LASTEXITCODE){throw "실행 실패 $LASTEXITCODE"}}
function Get-ModelHashes { Get-ChildItem $root -Recurse -Filter *.dxnn | Get-FileHash | Sort-Object Path | ForEach-Object { "$($_.Hash) $($_.Path)" } }
$before=Get-ModelHashes
try {
    New-Item -Type Directory -Force "$w/p","$w/export-tests","$w/cov","$w/green" | Out-Null
    $w=(Resolve-Path $w).Path
    Copy-Item scripts,models,configs,tests,validation,dxnn,logs,calibration,postprocessing,onnx,reports "$w/p" -Recurse
    Copy-Item models "$w/export-tests" -Recurse
    foreach ($pair in @('dxnn-local:230,python3,310','dxnn-meta:8.3.27,python,311')){
        $a=$pair.Split(',')
        docker run --rm -v "${w}:/w" $a[0] $a[1] -m pip install --quiet --target "/w/d$($a[2])" coverage==7.8.2 pytest==8.4.1
        Confirm-ExitCode
    }
    pwsh -NoProfile -File tests/windows.ps1 -Work $w
    Confirm-ExitCode
    pwsh -NoProfile -File tests/export-tests.ps1 -Work $w
    Confirm-ExitCode
    $opts=@('run','--rm','--network','none','--cpus','5','--memory','5g','--shm-size','1g','-e','OMP_NUM_THREADS=4','-e','PYTHONPATH=/dep','-e','COVERAGE_FILE=/cov/.coverage','-v',"${w}/d310:/dep:ro",'-v',"${w}/green:/cov",'-v',"${w}/cov:/exports:ro",'-v',"${w}/p:/p",'-w','/p')
    $cov=@('python3','-m','coverage','run','--branch','--parallel-mode','--include=/p/scripts/*,/p/models/*/*.py,/p/postprocessing/*.py')
    if($Recompile){
        foreach($key in @('sample','original','ufld','640','768','split')){
            $fast=[int]($key -in '768','split')
            docker @opts -e "DX_FAST=$fast" dxnn-local:230 @cov scripts/compile.py $key
            Confirm-ExitCode
            if($key -eq '768'){Copy-Item "$w/p/validation/basic/meta_yolov8m_768.dxnn" "$w/p/dxnn/" -Force}
        }
    }
    docker @opts dxnn-local:230 @cov -m pytest -q tests --junitxml=reports/tdd/junit.xml
    Confirm-ExitCode
    docker @opts dxnn-parser:330ort bash scripts/parse.sh
    Confirm-ExitCode
    foreach($name in 'verify','cpu_test','check_split','report','package'){
        docker @opts dxnn-local:230 @cov "scripts/$name.py"
        Confirm-ExitCode
    }
    docker @opts dxnn-local:230 python3 tests/measure.py
    Confirm-ExitCode
    Write-Output "테스트 산출물 $w/p/reports/tdd"
} finally {
    if(Compare-Object $before (Get-ModelHashes)){throw '기존 DXNN 변경 감지'}
}
