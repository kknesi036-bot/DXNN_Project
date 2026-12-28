"""모델 후처리와 배포 전 검증의 회귀 시험."""
from pathlib import Path as P
import hashlib, json, sys, runpy, types, shutil, subprocess, importlib.util
import numpy as np
import pytest
from models.ufld.postprocess import decode
from models.yolov9t import postprocess as plate
from postprocessing import postprocess as fallback
from scripts import kit_test as kit
from scripts import verify

ROOT=P.cwd()
@pytest.fixture(params=[plate,fallback],ids=['model','release'])
def api(request):
    return request.param

@pytest.mark.parametrize('shape',[(384,384),(479,640),(640,479),(1,2000)])
def test_resize(api,shape):
    im=np.zeros((*shape,3),np.uint8)
    im[:]=[255,0,0]
    padded,r,pad=api.letterbox(im)
    assert padded.shape==(384,384,3)
    t=api.tensor(padded)
    assert t.dtype==np.float32 and t.shape==(1,3,384,384)
    np.testing.assert_equal(t[0,:,191,191],[0,0,1])

def test_restore(api):
    row=np.array([[0,12,22,16,28,0,.25],[0,0,0,1,1,0,.24]],np.float32)
    before=row.copy()
    np.testing.assert_array_equal(api.restore(row,2,(10,20)),[[0,1,1,3,4,0,.25]])
    np.testing.assert_equal(row,before)
    assert api.restore(row[:0],1,(0,0)).shape==(0,7)

@pytest.mark.parametrize('ratio',[0,-1,np.nan,np.inf])
def test_bad_ratio(api,ratio):
    with pytest.raises(ValueError):
        api.restore(np.ones((1,7),np.float32),ratio,(0,0))

def test_invalid_image(api):
    with pytest.raises(ValueError): api.letterbox(np.empty((0,0,3)))

def test_heads(api):
    c=api.PlateCPU()
    a=[np.zeros((1,65,s,s),np.float32) for s in [48,24,12]]
    np.testing.assert_array_equal(c(a),c([h[0].transpose(1,2,0) for h in a[::-1]]))
    for bad in (a[:2],[a[0]]*3,[x.astype('f8') for x in a]):
        with pytest.raises(ValueError): c(bad)
    a[0].flat[0]=np.nan
    with pytest.raises(ValueError): c(a)

def test_lane():
    a=np.zeros((1,201,18,4),np.float32)
    a[:,200]=10
    assert decode(a)==[[]]*4
    a[:,0,:2,1]=100
    assert decode(a)==[[]]*4
    a[:,0,2,1]=100
    assert decode(a,800,288)[1]==[(3,140),(3,130),(3,120)]
    with pytest.raises(ValueError): decode(a.squeeze())
    with pytest.raises(ValueError): decode(a,0,480)
    a.flat[0]=np.inf
    with pytest.raises(ValueError): decode(a)

def test_kit_unknown_selection(monkeypatch,tmp_path):
    monkeypatch.chdir(tmp_path)
    P('dxnn').mkdir()
    P('dxnn/SHA256SUMS').write_text('bad  foo.dxnn\n')
    monkeypatch.setattr(sys,'argv',['kit_test.py','misspelling'])
    with pytest.raises(ValueError): runpy.run_path(str(ROOT/'scripts/kit_test.py'),run_name='__main__')

def test_duplicate_manifest(tmp_path,monkeypatch):
    monkeypatch.chdir(tmp_path)
    for sub in ('scripts','reports','dxnn','validation'): P(sub).mkdir()
    for p in ('scripts/kit_test.py','reports/compatibility_report.md','reports/compilation_report.md','validation/a.rgb','validation/a.fp32.npy','dxnn/a.dxnn'):
        P(p).write_bytes(b'test')
    P('dxnn/SHA256SUMS').write_text((hashlib.sha256(b'test').hexdigest()+'  a.dxnn\n')*4)
    with pytest.raises(ValueError): runpy.run_path(str(ROOT/'scripts/package.py'))
    assert not P('DXM1-kit.tar.gz').exists()

def test_missing_cpu_samples(monkeypatch,tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.syspath_prepend(str(ROOT/'models/ufld'))
    # 빈 폴더에서 성공하는 회귀를 방지한다
    P('result').mkdir()
    (P('result')/'ufld_v1_culane_resnet18.onnx').symlink_to(ROOT/'models/ufld/result/ufld_v1_culane_resnet18.onnx')
    with pytest.raises((ValueError,FileNotFoundError)):
        runpy.run_path(str(ROOT/'models/ufld/check_postprocess.py'))

@pytest.mark.parametrize('mutation',['bad_magic','short','truncated','unknown_hash'])
def test_corrupt_dxnn(tmp_path,mutation):
    b=bytearray(next((ROOT/'logs').glob('*sample/*.dxnn')).read_bytes())
    if mutation=='bad_magic': b[0]=0
    if mutation=='short': b=b[:5]
    if mutation=='truncated': b=b[:8192]
    if mutation=='unknown_hash': b[-1]^=1
    p=tmp_path/'bad.dxnn'
    p.write_bytes(b)
    with pytest.raises((ValueError,AssertionError)): verify.inspect(p)


