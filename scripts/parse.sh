#!/bin/bash
set -eu
for f in dxnn/*.dxnn; do
    n=$(basename "$f" .dxnn)
    parse_model -m "$f" -v > "validation/$n.txt" 2>&1 || { echo "$n 실패"; exit 1; }
    grep -q 'NPU Tasks Count' "validation/$n.txt"
    echo "$n OK"
done
