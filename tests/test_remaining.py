"""검증 실패 경로와 선택 실행의 경계 조건. 파일 쓰기는 tmp_path로 한정한다."""
import hashlib
import json
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import types

import numpy as np
import onnx
from onnx import helper as h, TensorProto as T
from PIL import Image
import pytest
from models.yolov9t import postprocess as plate
from scripts import verify

ROOT = Path(__file__).resolve().parents[1]


def execute(mp, script, *args):
    path = ROOT / script
    mp.setattr(sys, 'argv', [str(path), *args])
    mp.setattr(sys, 'path', sys.path.copy())
    runpy.run_path(str(path), run_name='__main__')


def test_no_detection_in_plate_crop(tmp_path, monkeypatch):
    """원본에서 검출한 뒤 ROI에서 사라지면 보정용 이미지에 추가하지 않는다."""
    monkeypatch.chdir(tmp_path)
    Path('samples').mkdir()
    Image.new('RGB', (384, 384), 'white').save('samples/one.jpg')
    shutil.copyfile(ROOT/'models/yolov9t/original.onnx', 'original.onnx')
    box = np.array([[0,170,180,210,200,0,.95]], np.float32)
    empty = np.empty((0,7), np.float32)
    predictions = iter([box, empty, empty])
    class Reference:
        def run(self, _, feed):
            return [next(predictions)]
    class Network:
        def run(self, _, feed):
            return [feed['images']]
    tail = iter([box.copy(), empty.copy(), empty.copy()])
    monkeypatch.setitem(sys.modules, 'postprocess', plate)
    monkeypatch.setattr(plate, 'session', lambda name: Reference() if name=='original.onnx' else Network())
    monkeypatch.setattr(plate, 'PlateCPU', lambda: lambda heads: next(tail))
    execute(monkeypatch, 'models/yolov9t/verify.py')
    rows = json.loads(Path('validation.json').read_text())
    assert [(r['name'],r['shape']) for r in rows] == [
        ('one.jpg',[1,7]), ('roi_one.png',[0,7]), ('zero',[0,7])]
    assert not list(Path('calibration').iterdir())


def test_no_calibration_images(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    Path('configs').mkdir()
    shutil.copy(ROOT/'configs/sample.json','configs')
    folder=Path('calibration/calibration_dataset')
    folder.mkdir(parents=True)
    (folder/'readme.txt').write_text('사진 없음')
    monkeypatch.setattr(subprocess,'run',lambda *a,**kw:pytest.fail('컴파일을 호출했습니다'))
    with pytest.raises(ValueError,match='보정 이미지가 없습니다'):
        execute(monkeypatch,'scripts/compile.py','sample')
    assert not Path('configs/MobileNetV2-1.json').exists()


def graph(inp, outputs):
    """작은 ONNX 그래프를 만들어 ORT가 실제 경계 텐서를 처리하게 한다."""
    spec=lambda name:h.make_tensor_value_info(name,T.FLOAT,[1,3,2,2])
    nodes=[h.make_node('Identity',[inp],[name]) for name in outputs]
    model=h.make_model(h.make_graph(nodes,'test',[spec(inp)],[spec(outputs[-1])]),
                       opset_imports=[h.make_opsetid('',13)],ir_version=8)
    onnx.checker.check_model(model)
    return model


@pytest.mark.parametrize('case,message',[
    ('no_cpu','단일 CPU 그래프'),
    ('boundary','CPU 입력 텐서가 없습니다'),
    ('shape','출력 크기 또는 유한값'),
    ('empty','검증 사진이 없습니다')])
def test_invalid_cpu_graph(case,message,tmp_path,monkeypatch):
    monkeypatch.chdir(tmp_path)
    for d in ['validation','dxnn','images']: Path(d).mkdir()
    if case!='empty':
        Image.new('RGB',(2,2),'red').save('images/tiny.png')
    model=graph('images',['boundary','result'])
    onnx.save(model,'ref.onnx')
    tail=graph('unknown' if case=='boundary' else 'boundary',['final'])
    if case=='shape':
        tail.graph.node[0].op_type='Flatten'
        tail.graph.output[0].CopyFrom(h.make_tensor_value_info('final',T.FLOAT,[1,12]))
        onnx.checker.check_model(tail)
    buf=tail.SerializeToString()
    Path('dxnn/demo.dxnn').write_bytes(buf)
    parts={} if case=='no_cpu' else {'cpu_0':{'offset':0,'size':len(buf)}}
    def fixture_inspect(path):
        assert path==Path('dxnn/demo.dxnn')
        doc={'config':{'dataset_path':'images'},'run':{'cmd':['dxcom','-m','ref.onnx']},
             'header':{'size':0,'data':{'cpu_models':parts}}}
        Path('validation/demo.json').write_text(json.dumps(doc))
    monkeypatch.setattr(verify,'inspect',fixture_inspect)
    with pytest.raises(ValueError,match=message):
        execute(monkeypatch,'scripts/cpu_test.py')
    assert not Path('validation/demo.cpu.json').exists()


def test_run_only_selected_model(tmp_path,monkeypatch):
    monkeypatch.chdir(tmp_path)
    Path('dxnn').mkdir()
    Path('validation').mkdir()
    Path('dxnn/ufld.dxnn').write_bytes(b'fixture')
    sha=hashlib.sha256(b'fixture').hexdigest()
    Path('dxnn/SHA256SUMS').write_text(f'{sha}  skip.dxnn\n{sha}  ufld.dxnn\n')
    Path('validation/ufld.rgb').write_bytes(b'abc')
    ref=np.zeros((1,201,18,4),np.float32)
    np.save('validation/ufld.fp32.npy',ref)
    calls=[]
    class Engine:
        def __init__(self,path,options):
            calls.append(path)
            assert options.use_ort
        def get_input_size(self): return 3
        def get_output_tensors_info(self): return []
        def run(self,inputs): return [ref]
    monkeypatch.setitem(sys.modules,'dx_engine',types.SimpleNamespace(
        InferenceEngine=Engine,InferenceOption=types.SimpleNamespace))
    execute(monkeypatch,'scripts/kit_test.py','ufld')
    assert calls==['dxnn/ufld.dxnn']
    np.testing.assert_array_equal(np.load('kit_results/ufld.npy'),ref)
    assert not Path('kit_results/skip.npy').exists()

