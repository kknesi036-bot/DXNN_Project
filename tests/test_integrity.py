"""파괴 시험은 tmp_path에 새로 만든 복사본만 사용한다."""
from pathlib import Path as P
import json
import pytest
from scripts.verify import inspect

@pytest.mark.parametrize('mutation,reason',[
    ('weight','가중치'),('missing_task','NPU 작업'),('order','실행 순서'),
    ('dummy','더미 보정'),('exit','종료 코드'),('config','보정 경로')])
def test_integrity(tmp_path,monkeypatch,mutation,reason):
    root=P.cwd()
    sample=next((root/'logs').glob('*sample/*.dxnn'))
    b=bytearray(sample.read_bytes())
    h=json.JSONDecoder().raw_decode(b[8:8192].decode())[0]
    d=h['data']
    if mutation=='weight':
        d['compiled_data']['M1A_4K']['npu_0']['weight']['size']=0
    if mutation=='missing_task':
        d['npu_models'].clear()
    if mutation in ('weight','missing_task'):
        b[8:8192]=json.dumps(h).encode().ljust(8184,b' ')
    if mutation in ('order','dummy'):
        obj=d['graph_info' if mutation=='order' else 'compile_config']
        start=h['size']+obj['offset']
        end=start+obj['size']
        payload=json.loads(b[start:end])
        if mutation=='order':payload['toposort_order']=[]
        else:payload['is_dummy_loader']=True
        encoded=json.dumps(payload,separators=(',',':')).encode()
        assert len(encoded)<=obj['size']
        b[start:end]=encoded.ljust(obj['size'],b' ')
    monkeypatch.chdir(tmp_path)
    if mutation in ('exit','config'):
        rec=json.loads((sample.parent/'run.json').read_text())
        rec['cmd'][2]=str(root/rec['cmd'][2])
        rec['cmd'][4]='bad.json'
        P('bad.json').write_text(json.dumps({'default_loader':{'dataset_path':'wrong'}}))
        if mutation=='exit':rec['exit']=1
        P('logs/check').mkdir(parents=True)
        P('logs/check/run.json').write_text(json.dumps(rec))
    f=P('fault.dxnn')
    f.write_bytes(b)
    with pytest.raises(ValueError,match=reason): inspect(f)

