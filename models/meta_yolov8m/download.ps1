$ErrorActionPreference="Stop"
Set-Location $PSScriptRoot
$base="https://raw.githubusercontent.com/VasuTammisetti/Real-Time-Camera-Based-Rear-Car-Signal-Detection-in-ADAS-Using-Meta-Learning/da4c682120b0bd07b52971901e77573f503116ac"
foreach($f in "best_new.pt","data/data_4to3label.zip","postprocessing_latest.py","README.md"){
  $out=Split-Path -Leaf $f
  if ($out -eq "README.md") {$out="upstream.md"}
  if (!(Test-Path $out)) {curl.exe -fLsS --retry 3 "$base/$f" -o $out; if($LASTEXITCODE){throw $f}}
}
if ((Get-FileHash best_new.pt).Hash -ne "55373CBEF919B70C7C5CD0F094233CA8CCD6F421BE5D4FFDBD7FF50882C2A566"){throw "모델 해시 불일치"}
