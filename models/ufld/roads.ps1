$ErrorActionPreference='Stop'
Set-Location $PSScriptRoot
New-Item -Force -ItemType Directory calibration | Out-Null
$records = foreach ($repo in 'CarND-LaneLines-P1','CarND-Advanced-Lane-Lines') {
  $sha = (Invoke-RestMethod "https://api.github.com/repos/udacity/$repo/commits/HEAD").sha
  $items = Invoke-RestMethod "https://api.github.com/repos/udacity/$repo/contents/test_images?ref=$sha"
  foreach ($img in $items) {
    if ($img.name -notmatch '\.jpg$') {continue}
    $path="calibration/$repo-$($img.name)"
    curl.exe -fsSL --retry 2 $img.download_url -o $path
    if ($LASTEXITCODE) {throw $img.name}
    [PSCustomObject]@{url=$img.download_url;path=$path;sha256=(Get-FileHash $path).Hash}
  }
}
$records | ConvertTo-Json | Set-Content roads.json
