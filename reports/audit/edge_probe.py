"""감사 전용 경계 입력. 프로젝트 사본 루트, dxnn-local:230, PYTHONPATH=/p."""
import os, sys, runpy, tempfile, json, hashlib, types, shutil, subprocess
from pathlib import Path
import numpy as np
from models.ufld.postprocess import decode
from models.yolov9t.postprocess import restore, letterbox
from scripts.kit_test import compare
root=Path.cwd()
logits=np.full((1,201,18,4),-60,dtype=np.float32)
logits[:,199,:,:]=60
print('lane last grid',decode(logits)[0][0])
logits[:]=0
print('all equal logits lane lengths',list(map(len,decode(logits))))
img=np.zeros((1080,1920,3),np.uint8)
_,r,p=letterbox(img)
box=restore(np.array([[0,10,20,90,120,0,.95]],np.float32),r,p)
print('padding box restore',box.tolist(),'negative-index crop size',img[int(box[0,2]):int(box[0,4])].shape)
for name,shape in [('ufld',(1,201,18,4)),('meta',(1,8,8400))]:
    a=np.zeros(shape,np.float32)
    b=a.copy()
    a[:,0]=1
    b[:,1]=1000
    compare(name,b,a)
    print(name,'compare returned without failure')
compare('yolo',np.empty((0,7)),np.array([[0,1,1,20,20,0,.95]]))
print('no detections vs one positive: compare returned without failure')
for file in sorted(Path('validation').glob('*.rgb')):
    meta=json.loads(file.with_suffix('.json').read_text())
    print(file.stem,'bytes',file.stat().st_size,'shapes',[(v['shape'],v['dtype']) for v in meta['rmap']['npu_0']['inputs']], 'user_samples',meta['run']['calibration'],'embedded',meta['config']['calibration_num'])
with tempfile.TemporaryDirectory() as tmp:
    os.chdir(tmp)
    for name in ['configs','logs','onnx','dxnn','models/yolov9t/calibration']:
        Path(name).mkdir(parents=True)
    shutil.copy(root/'configs/sample.json','configs')
    Path('models/yolov9t/original.onnx').write_bytes(b'fixture')
    Path('models/yolov9t/calibration/a.jpg').touch()
    dest=Path('dxnn/yolov9t_license_plate_384.dxnn')
    dest.write_bytes(b'prior fixture')
    def fake(cmd,stdout,stderr):
        (Path(cmd[6])/'invalid.dxnn').write_bytes(b'DXNN'+(8).to_bytes(4,'little')+bytes(9000))
        return types.SimpleNamespace(returncode=0)
    real=subprocess.run
    try:
        subprocess.run=fake
        sys.argv=['compile.py','original']
        runpy.run_path(str(root/'scripts/compile.py'),run_name='__main__')
        print('invalid DXNN header only: published before validation',dest.stat().st_size)
        from scripts.verify import inspect
        try:inspect(dest)
        except Exception as e:print('subsequent verifier rejected',type(e).__name__)
    finally:
        subprocess.run=real
        os.chdir(root)
