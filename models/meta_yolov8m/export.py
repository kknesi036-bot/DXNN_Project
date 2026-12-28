import hashlib, json, zipfile, collections, subprocess, sys, math
from pathlib import Path
import cv2, numpy as np, torch, onnx, onnxruntime as ort, ultralytics
from ultralytics.nn import modules, tasks
from ultralytics.data.augment import LetterBox
from torch import nn

out=Path('/out')
sha=lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(name,data):
    (out/name).write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')
def describe(v):
    t=v.type.tensor_type
    return [v.name,onnx.TensorProto.DataType.Name(t.elem_type),[d.dim_value or d.dim_param for d in t.shape.dim]]
def macs(model,example):
    counts=[]
    def measure(layer,inputs,y):
        counts.append(y.numel()*math.prod(layer.weight.shape[1:]))
    handles=[mod.register_forward_hook(measure) for mod in model.modules() if isinstance(mod,nn.Conv2d)]
    model(example)
    for h in handles:
        h.remove()
    return sum(counts)
assert sha('best_new.pt')=='55373cbef919b70c7c5cd0f094233ca8ccd6f421be5d4ffdbd7ff50882c2a566'
assert sha('data_4to3label.zip')=='74f7036fdf6040a856d77e5c75fe4811bc4988b3741973d3866f4dd8f429a4fb'
(out/'requirements.txt').write_bytes(subprocess.check_output([sys.executable,'-m','pip','freeze']))
with zipfile.ZipFile('data_4to3label.zip') as z:
    train,val={},{}
    for f in sorted(z.namelist()):
        if f.endswith('.jpg'):
            key=hashlib.sha256(z.read(f)).hexdigest()
            (train if '/train/' in f else val)[key]=f
    val={k:v for k,v in val.items() if k not in train}
    save('dataset.json',dict(train=train,val=val))
    for s in (640,768):
        d=out/f'calib_{s}'
        d.mkdir(exist_ok=True)
        for prefix,files in [('train',train),('val',dict(list(val.items())[:5]))]:
            for i,f in enumerate(files.values()):
                im=cv2.imdecode(np.frombuffer(z.read(f),np.uint8),cv2.IMREAD_COLOR)
                img=LetterBox(new_shape=(s,s),auto=False)(image=im)
                assert cv2.imwrite(str(d/f'{i:03}.png' if prefix=='train' else out/f'test_{s}_{i}.png'),img)
print('calibration',len(train),'validation',len(val))
allow=[nn.Sequential,nn.Conv2d,nn.BatchNorm2d,nn.SiLU,nn.Upsample,nn.MaxPool2d,nn.ModuleList,
       tasks.DetectionModel,modules.Conv,modules.C2f,modules.Concat,modules.Bottleneck,modules.Detect,modules.DFL,modules.SPPF,set,torch.Size]
with torch.serialization.safe_globals(allow):
    ckpt=torch.load('best_new.pt',map_location='cpu',weights_only=True)
model=ckpt['model'].float().eval()
head=model.model[-1]
meta=dict(version=ckpt['version'],date=ckpt['date'],license=ckpt['license'],names=model.names,
          params=sum(p.numel() for p in model.parameters()),yaml=model.yaml,
          end2end=head.end2end,train_args={k:ckpt['train_args'][k] for k in ('task','imgsz','epochs','batch','model')})
print(meta)
save('model.json',meta)
assert list(model.names.values())==['Signal','BIS','CL','CLs'] and head.nc==4
head.dynamic=False
head.format='onnx'
opt=ort.SessionOptions()
opt.intra_op_num_threads=4
with torch.inference_mode():
    for s in (640,768):
        fn=out/f'meta_yolov8m_{s}.onnx'
        x=[torch.from_numpy(np.ascontiguousarray(cv2.imread(str(out/f'test_{s}_{i}.png'))[:,:,::-1].transpose(2,0,1))).unsqueeze(0).float()/255 for i in range(5)]
        head.export=False
        refs=[model(t)[0].numpy() for t in x]
        head.export=True
        model(x[0])
        torch.onnx.export(model,x[0],str(fn),input_names=['images'],output_names=['output0'],opset_version=13,do_constant_folding=True,dynamo=False)
        m=onnx.load(fn)
        onnx.checker.check_model(m,full_check=True)
        session=ort.InferenceSession(str(fn),sess_options=opt,providers=['CPUExecutionProvider'])
        tests=[]
        for i,(t,ref) in enumerate(zip(x,refs)):
            pred=session.run(None,{'images':t.numpy()})[0]
            diff=np.abs(pred-ref)
            tests.append(dict(index=i,xywh_max=float(diff[:,:4].max()),score_max=float(diff[:,4:].max()),mae=float(diff.mean()),conf_max=float(pred[:,4:].max())))
            print(s,tests[-1])
            assert pred.shape==ref.shape and np.isfinite(pred).all() and diff[:,:4].max()<.05 and diff[:,4:].max()<.001
        info=dict(sha256=sha(fn),bytes=fn.stat().st_size,opset=m.opset_import[0].version,inputs=list(map(describe,m.graph.input)),outputs=list(map(describe,m.graph.output)),ops=collections.Counter(n.op_type for n in m.graph.node),tests=tests)
        save(f'{s}.json',info)
        info['conv_macs']=macs(model,x[0])
        print(info['conv_macs'])
        save(f'{s}.json',info)
