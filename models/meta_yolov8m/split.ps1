$ErrorActionPreference='Stop'
Set-Location $PSScriptRoot
docker run --rm --network none --read-only --user 65534:65534 --cap-drop ALL --security-opt no-new-privileges --pids-limit 192 --cpus 5 --memory 5g --tmpfs /tmp:rw,size=512m -v "${PSScriptRoot}:/in:ro" -v "${PSScriptRoot}/export:/out:rw" -w /in dxnn-meta:8.3.27 python -Bu split.py 1> split.stdout.log 2> split.stderr.log
$LASTEXITCODE | Set-Content split.exitcode
if ($LASTEXITCODE) {throw '분할 검증 실패'}
