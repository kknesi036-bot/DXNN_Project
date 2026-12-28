from pathlib import Path as P
import hashlib, json, os, runpy, subprocess, sys, types
import numpy as np
import pytest
from scripts import kit_test as kit
ROOT=P.cwd()

def run_py(monkeypatch,name,*args):
    script=ROOT/'scripts'/name
    monkeypatch.setattr(sys,'argv',[str(script),*args])
    monkeypatch.syspath_prepend(str(script.parent))
    return runpy.run_path(str(script),run_name='__main__')

def test_empty_cpu_filter(tmp_path,monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.syspath_prepend(str(ROOT/'models/yolov9t'))
    with pytest.raises(ValueError): run_py(monkeypatch,'cpu_test.py','missing')

def test_no_compiler_target(tmp_path,monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit) as e: run_py(monkeypatch,'compile.py')
    assert e.value.code!=0

def test_optimized_verify(tmp_path):
    (tmp_path/'dxnn').mkdir()
    r=subprocess.run([sys.executable,'-O',str(ROOT/'scripts/verify.py')],cwd=tmp_path,capture_output=True)
    assert r.returncode!=0 and not (tmp_path/'dxnn/SHA256SUMS').exists()

def test_package_hash_in_optimized_mode(tmp_path):
    for d in ('dxnn','validation','reports','scripts'): (tmp_path/d).mkdir()
    for f in ('reports/compilation_report.md','reports/compatibility_report.md','scripts/kit_test.py'):
        (tmp_path/f).write_text('data')
    lines=[]
    for model in ('meta_yolov8m_640','meta_yolov8m_768','ufld_v1_culane_resnet18','yolov9t_license_plate_384'):
        lines.append('0'*64+'  '+model+'.dxnn')
        for d,ext in [('validation','.rgb'),('validation','.fp32.npy'),('dxnn','.dxnn')]:
            (tmp_path/d/(model+ext)).write_bytes(b'test')
    (tmp_path/'dxnn/SHA256SUMS').write_text('\n'.join(lines))
    r=subprocess.run([sys.executable,'-O',str(ROOT/'scripts/package.py')],cwd=tmp_path,capture_output=True)
    assert r.returncode!=0 and not (tmp_path/'DXM1-kit.tar.gz').exists()

@pytest.mark.parametrize('mode',['failure','empty','missing','multiple','garbage','valid','repeat'])
def test_compiler(monkeypatch,tmp_path,mode):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv('DX_FAST',raising=False)
    for d in ['logs','configs','onnx','models/yolov9t/calibration','dxnn']: P(d).mkdir(parents=True)
    P('configs/sample.json').write_bytes((ROOT/'configs/sample.json').read_bytes())
    P('models/yolov9t/calibration/01.png').write_bytes(b'fixture')
    P('models/yolov9t/original.onnx').write_bytes(b'fixture')
    out=P('dxnn/yolov9t_license_plate_384.dxnn')
    out.write_bytes(b'old')
    example=next((ROOT/'logs').glob('*sample/*.dxnn')).read_bytes()
    def fake(cmd,stdout,stderr):
        stdout.write(b'out');stderr.write(b'err')
        target=P(cmd[cmd.index('-o')+1])
        if mode!='missing': (target/'x.dxnn').write_bytes({'empty':b'','garbage':b'garbage'}.get(mode,example))
        if mode=='multiple': (target/'y.dxnn').write_bytes(example)
        return types.SimpleNamespace(returncode=int(mode=='failure'))
    monkeypatch.setattr(subprocess,'run',fake)
    if mode in ('valid','repeat'):
        run_py(monkeypatch,'compile.py','original')
        assert out.read_bytes()==example
        if mode=='repeat':
            run_py(monkeypatch,'compile.py','original')
            assert len(list(P('logs').glob('*/run.json')))==2
    else:
        with pytest.raises(SystemExit) as e: run_py(monkeypatch,'compile.py','original')
        assert e.value.code!=0 and out.read_bytes()==b'old'
    log=next(P('logs').glob('*/run.json'))
    assert json.loads(log.read_text())['exit']==int(mode=='failure')
    assert (log.parent/'stdout.log').read_bytes()==b'out'
    assert (log.parent/'stderr.log').read_bytes()==b'err'

@pytest.mark.parametrize('case',['meta','ufld','yolo','badinput','badcount','badshape','nan','hash','badnms'])
def test_kit_double(tmp_path,monkeypatch,case):
    monkeypatch.chdir(tmp_path)
    P('dxnn').mkdir();P('validation').mkdir()
    n=case if case in ('meta','ufld') else 'yolo'
    shape={'meta':(1,8,8400),'ufld':(1,201,18,4),'yolo':(0,7)}[n]
    ref=np.zeros(shape,'f')
    np.save('validation/'+n+'.fp32.npy',ref)
    P('validation/'+n+'.rgb').write_bytes(b'RGB')
    P('dxnn/'+n+'.dxnn').write_bytes(b'stub')
    sha=hashlib.sha256(b'stub').hexdigest()
    P('dxnn/SHA256SUMS').write_text(('bad' if case=='hash' else sha)+'  '+n+'.dxnn\n')
    class Engine:
        def __init__(self,path,opt): assert opt.use_ort
        def get_input_size(self): return 4 if case=='badinput' else 3
        def get_output_tensors_info(self): return []
        def run(self,x):
            assert x[0].tobytes()==b'RGB'
            if case=='badcount': return []
            if case=='nan': return [np.full((1,7),np.nan)]
            if case=='badnms': return [np.zeros((1,6))]
            return [ref]
    monkeypatch.setitem(sys.modules,'dx_engine',types.SimpleNamespace(InferenceEngine=Engine,InferenceOption=types.SimpleNamespace))
    if case=='badshape':
        with pytest.raises(ValueError): kit.compare('meta',np.ones((1,3)),np.ones((1,4)))
    elif case in ('meta','yolo','ufld'):
        run_py(monkeypatch,'kit_test.py',n)
        np.testing.assert_equal(np.load('kit_results/'+n+'.npy'),ref)
    else:
        with pytest.raises((ValueError,RuntimeError)):run_py(monkeypatch,'kit_test.py')
        assert not P('kit_results/'+n+'.npy').exists()


def test_ufld_compile_config(monkeypatch,tmp_path):
    from PIL import Image
    monkeypatch.chdir(tmp_path)
    for name in ('models/ufld/calibration','configs','onnx','logs'): P(name).mkdir(parents=True)
    P('configs/sample.json').write_bytes((ROOT/'configs/sample.json').read_bytes())
    P('models/ufld/result').mkdir()
    P('models/ufld/result/ufld_v1_culane_resnet18.onnx').write_bytes(b'input')
    Image.new('RGB',(1920,1080),'red').save('models/ufld/calibration/road.jpg')
    monkeypatch.setenv('DX_FAST','1')
    def fake(cmd,stdout,stderr):
        c=json.loads(P(cmd[4]).read_text())
        assert c['inputs']=={'images':[1,3,288,800]}
        assert Image.open(P(c['default_loader']['dataset_path'])/'road.png').size==(800,288)
        assert c['default_loader']['preprocessings'][3]['normalize']['mean']==[.485,.456,.406]
        assert cmd[-2:]==['--opt_level','0']
        (P(cmd[6])/'stub.dxnn').write_bytes(next((ROOT/'logs').glob('*sample/*.dxnn')).read_bytes())
        return types.SimpleNamespace(returncode=0)
    monkeypatch.setattr(subprocess,'run',fake)
    run_py(monkeypatch,'compile.py','ufld')
    assert P('validation/basic/ufld_v1_culane_resnet18.dxnn').is_file()

def test_corrupt_header_fields(tmp_path):
    from scripts.verify import inspect
    b=next((ROOT/'logs').glob('*sample/*.dxnn')).read_bytes()
    p=tmp_path/'bad.dxnn'
    h=json.JSONDecoder().raw_decode(b[8:8192].decode())[0]
    for k,v in [('signature','FAIL'),('version',7)]:
        data=json.dumps({**h,k:v}).encode()
        p.write_bytes(b[:8]+data.ljust(8184,b' ')+b[8192:])
        with pytest.raises(ValueError): inspect(p)

def test_bad_bundle_hash(tmp_path,monkeypatch):
    monkeypatch.chdir(tmp_path)
    P('dxnn').mkdir()
    P('dxnn/SHA256SUMS').write_bytes((ROOT/'dxnn/SHA256SUMS').read_bytes())
    for line in P('dxnn/SHA256SUMS').read_text().splitlines():
        P('dxnn',line.split()[1]).write_bytes(b'broken')
    with pytest.raises(ValueError,match='해시'): run_py(monkeypatch,'package.py')
