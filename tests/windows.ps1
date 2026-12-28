param([Parameter(Mandatory)][string]$Work)
$ErrorActionPreference='Stop'
$src=(Resolve-Path "$PSScriptRoot/..").Path
$base=Join-Path $Work ("ps-"+[guid]::NewGuid().ToString('N'))
$proj=Join-Path $base 'app/project'
New-Item -Type Directory -Force "$proj/scripts","$proj/docker","$proj/models/ufld","$proj/models/meta_yolov8m","$proj/models/yolov9t","$proj/dxnn","$proj/validation/basic","$base/work/dxrt" | Out-Null
Copy-Item "$src/scripts/rebuild.ps1" "$proj/scripts/"
Copy-Item "$src/docker/*.whl" "$proj/docker/"
foreach($d in 'ufld','meta_yolov8m','yolov9t'){Copy-Item "$src/models/$d/*.ps1" "$proj/models/$d/"}
$errorsFound=[Collections.Generic.List[string]]::new()
function Test-CaseRun($label,[scriptblock]$body){
    Push-Location $base
    try {& $body; "PASS $label"} catch {$errorsFound.Add($label); "FAIL $label $_"} finally {Pop-Location}
}
function Assert-Rejected([scriptblock]$cmd){
    try {& $cmd} catch {return}
    throw '실패해야 하는 명령이 성공했습니다'
}
function Invoke-RestMethod($url){
    if ($url -like '*/HEAD'){return @{sha='abc'}}
    return @(@{name='1.jpg';download_url='test'},@{name='ignore.txt'})
}
function curl.exe {
    $target=$args[-1]
    if ($target -like '*.jpg'){Set-Content $target 'test';$global:LASTEXITCODE=0}
    else {$global:LASTEXITCODE=22}
}
function git { $global:LASTEXITCODE=0; 'cef43f9a69a8df650ad9119b107df13cd3903836' }
$commands=[Collections.Generic.List[string]]::new()
function docker {
    $commands.Add(($args -join ' '))
    $global:LASTEXITCODE=if ($bad -and $args -contains 'ufld'){1}else{0}
}
Test-CaseRun 'PowerShell syntax' {
    foreach($s in Get-ChildItem $proj -Recurse -Filter *.ps1){
        $problems=$null
        [Management.Automation.Language.Parser]::ParseFile($s.FullName,[ref]$null,[ref]$problems)|Out-Null
        if($problems){throw $s.Name}
    }
}
Test-CaseRun 'roads location' {
    & "$proj/models/ufld/roads.ps1"
    if ((Test-Path "$base/roads.json") -or !(Test-Path "$proj/models/ufld/roads.json")){throw '현재 폴더에 잘못 저장됨'}
    if((Get-Content "$proj/models/ufld/roads.json" -Raw | ConvertFrom-Json).Count -ne 2){throw '목록 오류'}
}
Test-CaseRun 'meta download failure' {Assert-Rejected {& "$proj/models/meta_yolov8m/download.ps1"}}
Test-CaseRun 'plate download failure' {Assert-Rejected {& "$proj/models/yolov9t/download.ps1"}}
Test-CaseRun 'ufld wrong revision' {Assert-Rejected {& "$proj/models/ufld/run.ps1"}}
Test-CaseRun 'default rebuild plan' {
    $commands.Clear()
    Set-Content "$proj/validation/basic/meta_yolov8m_768.dxnn" 'fixture'
    & "$proj/scripts/rebuild.ps1"
    if ($commands.Count -ne 12 -or $commands[6] -notmatch 'DX_FAST=1.*768' -or !(Test-Path "$proj/dxnn/meta_yolov8m_768.dxnn")){throw '기본 경로 확인 실패'}
}
Test-CaseRun 'full rebuild plan' {
    $commands.Clear()
    & "$proj/scripts/rebuild.ps1" -FullOptimization
    if ($commands.Count -ne 12 -or ($commands -match 'DX_FAST=1')){throw '전체 최적화 오류'}
}
Test-CaseRun 'rebuild stops on failure' {
    $commands.Clear()
    $bad=$true
    Assert-Rejected {& "$proj/scripts/rebuild.ps1"}
    if($commands.Count -ne 5){throw '종료 코드 처리 실패'}
}
Test-CaseRun 'wheel hash' {
    $commands.Clear()
    Get-ChildItem "$proj/docker/*.whl" | Set-Content -Value 'invalid'
    Assert-Rejected {& "$proj/scripts/rebuild.ps1"}
    if($commands.Count){throw '손상된 SDK로 계속 실행됨'}
}
if($errorsFound.Count){throw "$errorsFound"}
