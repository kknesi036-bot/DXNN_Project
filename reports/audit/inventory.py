"""프로젝트 루트에서 python -X utf8 reports/audit/inventory.py"""
import ast,hashlib,json,re,tarfile,zipfile
from pathlib import Path as P
out=P('reports/audit')
scan=[]; rows=[]; grep=[]
patterns={'추적':r'bo[t]?[-_ ]?sort|track_id|trackid|multiobjecttracker|\.track\(|kalman|re_?id\b','시간 및 판정':r'blin[k]|flash(?:ing)?|lane.?change|turn.?signal|violation|점멸|미점등|차선.?변경','OCR':r'pp.?ocr|paddleocr|pytesseract|easyocr|ocr\b','저장':r'sqlite|create table|insert into|ring.?buffer|circular.?buffer|deque\(|ffmpeg|gstreamer|videowriter|avcodec|bitstream','영상':r'videocapture|v4l2|gst_pipeline|libcamera|\.read\(\)|cap\.set','실행':r'run_?async|register_callback|\.wait\(|\.run\(|dx_engine|dxrt|inferenceengine|asyncio|\.submit\(|queue\(|threading|multiprocessing','속도':r'\bfps\b|frame_?id|frame_?skip|frame_?rate|timestamp|monotonic\(|perf_counter\('}
for f in sorted(P('.').rglob('*')):
    if not f.is_file() or '.git' in f.parts or f.parts[0]=='reports':continue
    if f.suffix not in ('.py','.ps1','.sh','.c','.h','.cpp','.hpp','.m') and f.name!='Makefile' and not f.name.startswith('Dockerfile'):continue
    s=f.read_text(encoding='utf-8-sig',errors='replace')
    group='외부 UFLD' if 'source' in f.parts else '외부 Meta' if f.name=='postprocessing_latest.py' else '시험' if f.parts[0]=='tests' else '환경' if f.name.startswith('Dockerfile') else '자체 도구'
    calls=[];defs=[];imports=[]
    if f.suffix=='.py':
        try: t=ast.parse(s)
        except SyntaxError as e:print(f,e);t=ast.parse('')
        for n in ast.walk(t):
            if isinstance(n,(ast.FunctionDef,ast.ClassDef,ast.AsyncFunctionDef)):defs.append(f'{n.name}@{n.lineno}')
            if isinstance(n,(ast.Import,ast.ImportFrom)):imports.append(ast.unparse(n))
            if isinstance(n,ast.Call):calls.append((n.lineno,ast.unparse(n.func)))
    rows.append([str(f),group,len(s.splitlines()),hashlib.sha256(f.read_bytes()).hexdigest(),', '.join(defs)])
    scan.append({'file':f.as_posix(),'imports':imports,'calls':sorted(calls)})
    for i,line in enumerate(s.splitlines(),1):
        for name,pattern in patterns.items():
            if re.search(pattern,line,re.I):grep.append([name,group,f.as_posix(),i,line.strip()])
for fn,header,values in [('inventory','경로 분류 행수 SHA256 정의',rows),('matches','구분 분류 파일 행 코드',grep)]:
    (out/(fn+'.tsv')).write_text('\n'.join('\t'.join(str(x).replace('\t',' ') for x in row) for row in [header.split()]+values),encoding='utf-8-sig')
(out/'calls.json').write_text(json.dumps(scan,ensure_ascii=False,indent=1),encoding='utf-8')
from collections import Counter
print(len(rows),Counter(x[1] for x in rows),Counter(x[0] for x in grep))
print(Counter(x[0] for x in grep if x[1]=='자체 도구'))
print('python',sum(x[0].endswith('.py') for x in rows))
for f in P('.').glob('*.tar.gz'):
    with tarfile.open(f) as t:
        print(f.name,len(t.getnames()),[n for n in t.getnames() if n.endswith(('.py','.sh','.so'))])
        for p in ['scripts/kit_test.py', *[m.as_posix() for m in P('dxnn').glob('*.dxnn')]]:
            print(p,'identical',t.extractfile(p).read()==P(p).read_bytes())
with zipfile.ZipFile('models/meta_yolov8m/data_4to3label.zip') as z:print('train zip',Counter(P(n).suffix for n in z.namelist()))


