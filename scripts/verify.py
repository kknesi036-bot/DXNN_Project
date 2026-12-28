import json,struct,hashlib,collections
from pathlib import Path as P
import onnx
def digest(b): return hashlib.sha256(b).hexdigest()
def inspect(f):
    b=f.read_bytes()
    if len(b)<8192 or b[:4]!=b'DXNN' or struct.unpack('<I',b[4:8])!=(8,):
        raise ValueError(f'{f} DXNN v8 헤더 손상')
    h=json.JSONDecoder().raw_decode(b[8:8192].decode())[0]
    if not (h['signature']=='DXNN' and h['version']==8 and h['hw_config']['chip_version']=='M1A'): raise ValueError("칩 또는 헤더 식별자 불일치")
    d=h['data']
    def part(z):
        start=h['size']+z['offset']
        if not (start>=h['size'] and 0<=z['size']<=len(b)-start): raise ValueError("데이터 구간이 파일 범위를 벗어납니다")
        return b[start:start+z['size']]
    def validate(z):
        if 'offset' in z: part(z)
        else:
            for v in z.values(): validate(v)
    validate(d)
    conf=json.loads(part(d['compile_config']))
    graph=json.loads(part(d['graph_info']))
    if conf['is_dummy_loader']: raise ValueError("더미 보정이 사용됐습니다")
    tasks=d['compiled_data']['M1A_4K']
    if not (tasks and set(tasks)==set(d['npu_models'])): raise ValueError("NPU 작업 이름 불일치")
    if not (set(graph['toposort_order'])==set(tasks)|set(d['cpu_models'])): raise ValueError("그래프 실행 순서의 작업 목록 불일치")
    rmap={}
    for k,v in tasks.items():
        if not (part(v['weight']) and part(v['rmap'])): raise ValueError("가중치 또는 명령 누락")
        rmap[k]=json.loads(part(v['rmap_info']))
    ops={}
    for t in ('cpu_models','vis_npu_models'):
        for name,v in d[t].items():
            m=onnx.load_from_string(part(v))
            ops[name]=dict(collections.Counter(n.op_type for n in m.graph.node))
    sha=digest(b)
    run=next((q for q in sorted(P('logs').glob('*/run.json'),reverse=True) if json.loads(q.read_text()).get('sha256')==sha),None)
    if run is None: raise ValueError(f'{f} SHA256과 일치하는 실행 기록이 없습니다')
    rec=json.loads(run.read_text())
    if not (rec['exit']==0 and rec['bytes']==len(b) and digest(P(rec['cmd'][2]).read_bytes())==rec['onnx_sha256']): raise ValueError("컴파일 종료 코드, 크기 또는 ONNX 해시 불일치")
    if not (conf['dataset_path']==json.loads(P(rec['cmd'][4]).read_text())['default_loader']['dataset_path']): raise ValueError("보정 경로 불일치")
    out=dict(header=h,config=conf,graph=graph,rmap=rmap,ops=ops,log=str(run),run=rec)
    P('validation',f.stem+'.json').write_text(json.dumps(out,indent=2))
    print(f.name,conf['calibration_num'],graph['toposort_order'],[(k,v['size']) for k,v in rmap.items()])
    return sha+'  '+f.name
if __name__=='__main__':
    files=sorted(P('dxnn').glob('*.dxnn'))
    rows=[inspect(f) for f in files]
    if len(rows)!=4: raise ValueError('DXNN 네 파일 필요')
    P('dxnn/SHA256SUMS').write_text('\n'.join(rows)+'\n')
