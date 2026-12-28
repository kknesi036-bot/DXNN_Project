from pathlib import Path as P
import tarfile,hashlib
entries=[P('dxnn/SHA256SUMS'),P('scripts/kit_test.py'),P('reports/compatibility_report.md'),P('reports/compilation_report.md')]
expected={'meta_yolov8m_640.dxnn','meta_yolov8m_768.dxnn','ufld_v1_culane_resnet18.dxnn','yolov9t_license_plate_384.dxnn'}
lines=entries[0].read_text().splitlines()
if len(lines)!=4 or {line.split()[1] for line in lines if len(line.split())==2}!=expected:
    raise ValueError('배포 모델 네 개의 파일명이 정확히 한 번씩 있어야 합니다')
for line in lines:
    sha,n=line.split()
    f=P('dxnn',n)
    if hashlib.sha256(f.read_bytes()).hexdigest()!=sha: raise ValueError(f'{n} 해시 불일치')
    entries.extend([f,P('validation',f.stem+'.rgb'),P('validation',f.stem+'.fp32.npy')])
if not (len(entries)==16): raise ValueError("패키지 항목 수 오류")
bundle=P('DXM1-kit.tar.gz')
with tarfile.open(bundle,'w:gz',compresslevel=1) as t:
    for f in entries: t.add(f,arcname=f.as_posix())
with tarfile.open(bundle,'r:gz') as t:
    for f in entries:
        if not (t.extractfile(f.as_posix()).read()==f.read_bytes()): raise ValueError("압축 파일의 내용이 원본과 다릅니다")
print(bundle,bundle.stat().st_size,hashlib.sha256(bundle.read_bytes()).hexdigest())
