from pathlib import Path as P
import json, onnx
from PIL import Image
import numpy as np, onnxruntime as ort, sys, cv2
sys.path.insert(0,str(P(__file__).resolve().parents[1]))
from scripts.verify import inspect
from models.yolov9t.postprocess import letterbox
opt=ort.SessionOptions()
opt.intra_op_num_threads=3
def session(buf):
    return ort.InferenceSession(buf, opt, providers=['CPUExecutionProvider'])
def test(f):
    inspect(f)
    name=f.stem
    doc=json.loads(P('validation',name+'.json').read_text())
    cfg=doc['config']
    src=doc['run']['cmd'][2]
    b=f.read_bytes()
    h=doc['header']
    if not (len(h['data']['cpu_models'])==1): raise ValueError("단일 CPU 그래프가 필요합니다")
    part=h['data']['cpu_models']['cpu_0']
    first=h['size']+part['offset']
    raw=b[first:first+part['size']]
    cpu=session(raw)
    m=onnx.load(src)
    names=[i.name for i in cpu.get_inputs()]
    print(name,names,flush=True)
    defined={o for n in m.graph.node for o in n.output}
    if not (set(names)<=defined): raise ValueError("ONNX에 CPU 입력 텐서가 없습니다")
    for i in names:
        m.graph.output.append(onnx.helper.make_tensor_value_info(i,onnx.TensorProto.FLOAT,None))
    full=session(m.SerializeToString())
    del m
    samples=sorted(P(cfg['dataset_path']).glob('*.png'))
    if name.startswith('meta'): samples=sorted(P('models/meta_yolov8m/export').glob('test_'+name.split('_')[-1]+'_*.png'))
    if name.startswith('yolo'): samples=sorted(P('models/yolov9t/samples').glob('*.jpg'))
    results=[]
    for i,p in enumerate(samples):
        im=np.asarray(Image.open(p).convert('RGB'))
        if name.startswith('yolo'): im=letterbox(cv2.imread(str(p)))[0][:,:,::-1]
        if not i: im.copy().tofile('validation/'+name+'.rgb')
        x=im.astype('float32')/255
        if name.startswith('ufld'): x=(x-np.float32([.485,.456,.406]))/np.float32([.229,.224,.225])
        y,*ins=full.run(None,{'images':x.transpose(2,0,1)[None]})
        if not i: np.save('validation/'+name+'.fp32.npy',y)
        z=cpu.run(None,dict(zip(names,ins)))[0]
        if not (y.shape==z.shape and np.isfinite(y).all()): raise ValueError("출력 크기 또는 유한값 검사 실패")
        results.append(dict(sample=str(p),shape=list(y.shape),max_abs=float(np.max(abs(y-z),initial=0))))
        np.testing.assert_allclose(z,y,atol=1e-4,rtol=1e-5)
    if not results: raise ValueError("검증 사진이 없습니다")
    print(len(results),max(x['max_abs'] for x in results),doc['ops']['cpu_0'])
    P('validation',name+'.cpu.json').write_text(json.dumps(results,indent=2))
files=sorted(P('dxnn').glob('*.dxnn'))
if not files or any(not any(f.name.startswith(arg) for f in files) for arg in sys.argv[1:]):
    raise ValueError('검증할 DXNN 파일 또는 지정된 모델이 없습니다')
for f in files:
    if len(sys.argv)==1 or any(f.name.startswith(x) for x in sys.argv[1:]): test(f)

