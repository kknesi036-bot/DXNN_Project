"""실제 모델과 이미지 기반 통합 시험. 별도 테스트 복사본에서 실행한다."""
import hashlib,json
from pathlib import Path as P
import onnx
import numpy as np
import pytest

@pytest.mark.parametrize('name,expected',[
('meta_yolov8m/best_new.pt','55373cbef919b70c7c5cd0f094233ca8ccd6f421be5d4ffdbd7ff50882c2a566'),
('ufld/culane_18.pth','7cb18e128fda9f7f6be36a338dd8e7a2a948ce2a03dad878f0e651409b4a5b51'),
('yolov9t/original.onnx','888397b96d761c89db40bc9c305838e8652660f5e282c2cadebbe8d2951a77a8')])
def test_checkpoint(name,expected):
    assert hashlib.sha256(P('models',name).read_bytes()).hexdigest()==expected

@pytest.mark.parametrize('s,n',[(640,8400),(768,12096)])
def test_meta(s,n):
    d=P('models/meta_yolov8m/export')
    m=onnx.load(d/f'meta_yolov8m_{s}.onnx')
    onnx.checker.check_model(m,full_check=True)
    assert list(json.loads((d/'model.json').read_text())['names'].values())==['Signal','BIS','CL','CLs']
    assert [x.dim_value for x in m.graph.input[0].type.tensor_type.shape.dim]==[1,3,s,s]
    assert [x.dim_value for x in m.graph.output[0].type.tensor_type.shape.dim]==[1,8,n]
    stats=json.loads((d/f'{s}.json').read_text())
    assert len(stats['tests'])==5 and all(i['xywh_max']<.05 and i['score_max']<.001 for i in stats['tests'])
    assert len(list((d/f'calib_{s}').glob('*.png')))==84

def test_lane_model():
    stats=json.loads(P('models/ufld/result/validation.json').read_text())
    assert stats['parameters']==44522192
    assert len(stats['images'])==14
    assert all(x['argmax_diff']==0 and x['points_equal'] and x['max_abs']<1e-4 for x in stats['images'].values())

def test_plate_model():
    s=json.loads(P('models/yolov9t/graph.json').read_text())
    assert s['original']['ops']['NonMaxSuppression']==s['postprocess']['ops']['NonMaxSuppression']==1
    assert 'NonMaxSuppression' not in s['network']['ops']
    stats=json.loads(P('models/yolov9t/validation.json').read_text())
    assert len(stats)==73 and all(t['maximum_error']<1e-4 for t in stats)

@pytest.mark.parametrize('key,h,w,count',[('640',640,640,84),('768',768,768,84),('ufld',288,800,14),('original',384,384,35),('split',384,384,35)])
def test_real_compile(key,h,w,count):
    files=[p for p in P('logs').glob(f'*_{key}*/run.json') if json.loads(p.read_text()).get('sha256')]
    assert files
    r=json.loads(sorted(files)[-1].read_text())
    assert r['cmd'][0]=='dxcom' and r['exit']==0 and r['bytes']>8192
    assert hashlib.sha256(P(r['source']).read_bytes()).hexdigest()==r['onnx_sha256']
    config=json.loads(P(r['cmd'][4]).read_text())
    assert config['inputs']=={'images':[1,3,h,w]} and config['calibration_num']==count
    assert any('normalize' in x for x in config['default_loader']['preprocessings'])==(key=='ufld')
    f=next(P(r['cmd'][6]).glob('*.dxnn'))
    assert f.stat().st_size==r['bytes'] and hashlib.sha256(f.read_bytes()).hexdigest()==r['sha256']

