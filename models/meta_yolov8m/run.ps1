$ErrorActionPreference='Stop'
Set-Location $PSScriptRoot
./download.ps1
docker build -t dxnn-meta:8.3.27 .
if ($LASTEXITCODE) {throw 'Docker 빌드 실패'}
New-Item -ItemType Directory -Force export | Out-Null
docker run --rm --network none --read-only --user 65534:65534 --cap-drop ALL --security-opt no-new-privileges --pids-limit 192 --cpus 5 --memory 5g --tmpfs /tmp:rw,size=512m -v "${PSScriptRoot}:/in:ro" -v "${PSScriptRoot}/export:/out:rw" -w /in dxnn-meta:8.3.27 python -Bu export.py 1> export.stdout.log 2> export.stderr.log
$LASTEXITCODE | Set-Content export.exitcode
if ($LASTEXITCODE) {throw '변환 실패'}
