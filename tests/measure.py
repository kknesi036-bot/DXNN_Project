"""여러 컨테이너의 경로를 실제 프로젝트 파일에 대응시켜 합산한다."""
from pathlib import Path as P
from coverage import Coverage, CoverageData
import json,hashlib
dest=P('reports/tdd')
dest.mkdir(exist_ok=True,parents=True)
targets=sorted([*P('scripts').glob('*.py'),*P('models').glob('*/*.py'),*P('postprocessing').glob('*.py')])
targets=[p.resolve() for p in targets if p.name!='postprocessing_latest.py']
cov=Coverage(data_file=str(dest/'.coverage'),branch=True,config_file=False)
cov.erase()
out=cov.get_data()
paths={'/in/':'models/meta_yolov8m','/data/':'models/ufld','/project/':'models/yolov9t'}
for folder in ('/cov','/exports'):
    for raw in P(folder).glob('.coverage.*'):
        data=CoverageData(basename=str(raw))
        data.read()
        for name in data.measured_files():
            target=P(name)
            if folder=='/exports':
                if str(target.parent)+'/' not in paths: continue
                target=P(paths[str(target.parent)+'/'],target.name).resolve()
            if target not in targets: continue
            out.add_arcs({str(target):data.arcs(name) or []})
out.touch_files([str(t) for t in targets])
cov.save()
cov.json_report(morfs=[str(p) for p in targets],outfile=str(dest/'coverage.json'))
cov.html_report(morfs=[str(p) for p in targets],directory=str(dest/'html'),title='DX-M1 Python 테스트 커버리지')
with (dest/'coverage.txt').open('w') as f:
    cov.report(morfs=[str(p) for p in targets],file=f,show_missing=True)
summary=json.loads((dest/'coverage.json').read_text())
assert len(summary['files'])==len(targets)
(dest/'tested-sources.json').write_text(json.dumps({str(p.relative_to(P.cwd())):hashlib.sha256(p.read_bytes()).hexdigest() for p in targets},indent=2))
print((dest/'coverage.txt').read_text())
print(summary['totals'])
