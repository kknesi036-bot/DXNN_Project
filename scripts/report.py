import json,re
from pathlib import Path as P
files=sorted(P('dxnn').glob('*.dxnn'))
if not (len(files)==4): raise ValueError("배포할 모델 네 개가 필요합니다")
report=['# DX-COM 컴파일 결과','', '각 이름은 실제 배포 파일에 연결된다. 시간은 dxcom 호출부터 프로세스 종료까지이며 동시 작업과 컨테이너 환경의 영향을 포함한다. 메모리는 DX-RT 3.3.0 parse_model의 기본 6중 버퍼 기준 추정치다.','', '|모델|종료|바이트|초|NPU/CPU 그룹|메모리 표시|보정 폴더 사진 수|CPU 비교 건수|최대 절대차|','|---|---:|---:|---:|---|---|---:|---:|---:|']
details=[]
for f in files:
    n=f.stem
    d=json.loads(P('validation',n+'.json').read_text())
    r=d['run']
    text=P('validation',n+'.txt').read_text()
    text=re.sub(r'\x1b\[[0-9;]*m','',text)
    mem=re.search(r'Total\s+: (.*)',text)[1]
    tests=json.loads(P('validation',n+'.cpu.json').read_text())
    ng=len(d['rmap'])
    cg=len(d['header']['data']['cpu_models'])
    if not ('Task[1]: cpu_0' in text and r['exit']==0): raise ValueError("CPU 작업 또는 종료 코드 확인 실패")
    report.append(f"|[{n}](../dxnn/{n}.dxnn)|0|{r['bytes']:,}|{r['seconds']:.3f}|{ng}/{cg}|{mem}|{r['calibration']}|{len(tests)}|{max(t['max_abs'] for t in tests):.6g}|")
    details.extend(['','## '+n,'','- 원본 계보 '+r['source'],'- ONNX SHA256 '+r['onnx_sha256'],'- DXNN SHA256 '+r['sha256'],'- [프로세스 기록](../'+d['log']+') · [텐서 및 내장 설정](../validation/'+n+'.json) · [공식 파서](../validation/'+n+'.txt) · [CPU 비교](../validation/'+n+'.cpu.json)','', '~~~bash',' '.join(r['cmd']),'~~~',''])
    for k,v in d['ops'].items():
        details.append('- '+k+' 연산 집계 '+', '.join(f'{op} {num}' for op,num in v.items()))
report.extend(['','네 파일 모두 Level 4 중 구조 확인과 CPU 부분 검증까지 통과했다. NPU 명령을 실행하지 않았으며 오차는 FP32 중간 텐서로 CPU 부분만 비교한 결과다. 실제 INT8 오차는 미측정이다.','', '각 로그 디렉터리에 실행 설정 사본과 stdout.log, stderr.log, run.json이 있다. NPU 연산은 DXNN 내부 시각화 그래프 기준이고 CPU 연산은 실제 내장 ONNX 기준이다. 컴파일러가 상수 접기와 연산 융합, 전처리 삽입 등을 수행하므로 원본 개수와 다를 수 있다.'])
P('reports/compilation_report.md').write_text('\n'.join(report+details)+'\n',encoding='utf-8')

