from pathlib import Path
from collections import Counter
import json, hashlib, sys, subprocess
import torch, torchvision, numpy as np, onnx, onnxruntime as ort
from torchvision import transforms as T
from PIL import Image
sys.path.insert(0, '/data/source')
from model.model import parsingNet
from data.constant import culane_row_anchor
torch.set_num_threads(2)
torch.set_grad_enabled(False)
weight = Path('culane_18.pth')
ckpt = torch.load(weight, map_location='cpu', weights_only=True)['model']
state = {k.removeprefix('module.'):v for k,v in ckpt.items()}
net = parsingNet(pretrained=False, backbone='18', cls_dim=(201,18,4),use_aux=False).eval()
keys = net.load_state_dict(state,strict=False)
print(keys)
assert not keys.missing_keys and all(k.startswith('aux_') for k in keys.unexpected_keys)
pre = T.Compose([T.Resize((288,800)),T.ToTensor(),T.Normalize((.485,.456,.406),(.229,.224,.225))])
def decode(y):
    v=y[0,:,::-1,:]
    p=np.exp(v[:-1]-v[:-1].max(0))
    loc=np.sum(p/p.sum(0)*np.arange(1,201)[:,None,None],0)
    loc[v.argmax(0)==200]=0
    return [[(int(x*799/199*w/800)-1,int(h*(row/288))-1) for x,row in zip(lane,culane_row_anchor[::-1]) if x>0] if np.count_nonzero(lane)>2 else [] for lane in loc.T]
roads=sorted(Path('calibration').glob('*.jpg'))
def sample(f):
    return pre(Image.open(f).convert('RGB')).unsqueeze(0)
out=Path('/result/ufld_v1_culane_resnet18.onnx')
torch.onnx.export(net,sample(roads[0]),out,input_names=['images'],output_names=['logits'],opset_version=13,dynamo=False,do_constant_folding=True)
m=onnx.load(out)
onnx.checker.check_model(m,full_check=True)
opts=ort.SessionOptions()
opts.intra_op_num_threads=2
session=ort.InferenceSession(str(out),sess_options=opts,providers=['CPUExecutionProvider'])
def info(f):
    return dict(bytes=f.stat().st_size,sha256=hashlib.sha256(f.read_bytes()).hexdigest())
macs={}
shapes=onnx.shape_inference.infer_shapes(m).graph.value_info
for node in m.graph.node:
    if node.op_type not in ('Conv','Gemm'): continue
    param=next(t for t in m.graph.initializer if t.name==node.input[1])
    shape=next(t.type.tensor_type.shape for t in shapes if t.name==node.output[0])
    macs[node.name]=int(np.prod(param.dims)*np.prod([i.dim_value for i in shape.dim][2:]))
stats=dict(original=info(weight),onnx=info(out),parameters=sum(x.numel() for x in net.parameters()),ops=Counter(n.op_type for n in m.graph.node),macs=macs,total_mac=sum(macs.values()),images={})
for f in roads:
    w,h=Image.open(f).size
    x=sample(f)
    a=net(x).numpy()
    b=session.run(None,{'images':x.numpy()})[0]
    assert b.shape==a.shape==(1,201,18,4)
    np.testing.assert_allclose(a,b,rtol=1e-4,atol=1e-4,equal_nan=False)
    stats['images'][f.name]=dict(max_abs=float(abs(a-b).max()),mean_abs=float(abs(a-b).mean()),argmax_diff=int((a.argmax(1)!=b.argmax(1)).sum()),points_equal=decode(a)==decode(b))
print(json.dumps(stats,indent=2))
Path('/result/validation.json').write_text(json.dumps(stats,indent=2))
Path('/result/requirements.txt').write_bytes(subprocess.check_output([sys.executable,'-m','pip','freeze']))

