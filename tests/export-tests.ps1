param([Parameter(Mandatory)][string]$Work)
$ErrorActionPreference='Stop'
$root=(Resolve-Path "$Work/export-tests").Path
if(!(Test-Path "$Work/d311/coverage")){throw '테스트 의존성 확인 필요'}
function docker {
    $argv=@( $args | ForEach-Object {if($_ -is [array]){$_ -join ','}elseif($_ -match '^dxnn-(plate|ufld|meta):'){ "$_-tdd" }else{$_}})
    if($argv[0] -eq 'build'){
        if($argv[-1] -eq '-'){$input | docker.exe @argv}else{docker.exe @argv}
    }elseif($argv[0] -eq 'run'){
        $cmd=$argv[-1]
        if ($cmd -notin @('export.py','split.py','verify.py','check_postprocess.py')){throw $cmd}
        $tail=$argv[1..($argv.Length-2)]; $tail | ConvertTo-Json | Set-Content "$Work/args.json"
        docker.exe run -e COVERAGE_FILE=/cov/.coverage -e PYTHONPATH=/dep -v "${Work}/d311:/dep:ro" -v "${Work}/cov:/cov" @tail -m coverage run --branch --parallel-mode '--include=/in/*.py,/data/*.py,/project/*.py' '--omit=/data/source/*' $cmd
    }else{throw $argv[0]}
    if($LASTEXITCODE){throw "컨테이너 실패 $LASTEXITCODE"}
}
foreach($f in 'meta_yolov8m/run.ps1','meta_yolov8m/split.ps1','ufld/run.ps1','yolov9t/reproduce.ps1'){
    & "$root/models/$f"
    Write-Output "PASS $f"
}
docker run --rm --network none --cpus 3 --memory 3g -v "${root}/models/ufld:/data:ro" -w /data dxnn-ufld:1 python -B check_postprocess.py
Write-Output 'PASS check_postprocess'


