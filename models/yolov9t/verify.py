from postprocess import *
import json, hashlib, onnx
from collections import Counter

def summary(name):
    path = Path(name)
    m = onnx.load(name)
    onnx.checker.check_model(m,full_check=True)
    g = onnx.shape_inference.infer_shapes(m).graph
    shapes = {v.name:[d.dim_param or d.dim_value for d in v.type.tensor_type.shape.dim]
              for v in [*g.input,*g.value_info,*g.output]}
    weights = {i.name:list(i.dims) for i in g.initializer}
    macs = 0
    for n in g.node:
        if n.op_type == 'Conv':
            macs += int(np.prod(shapes[n.output[0]]) * np.prod(weights[n.input[1]][1:]))
        if n.op_type == 'MatMul':
            macs += int(np.prod(shapes[n.output[0]]) * shapes[n.input[0]][-1])
    return dict(bytes=path.stat().st_size,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                producer=m.producer_name,version=m.producer_version,opset=m.opset_import[0].version,
                inputs={v.name:[onnx.helper.printable_type(v.type),shapes[v.name]] for v in g.input},
                outputs={v.name:[onnx.helper.printable_type(v.type),shapes[v.name]] for v in g.output},
                ops=Counter(n.op_type for n in g.node),macs=macs)

m = onnx.load('original.onnx')
g = m.graph
heads = [g.node[i].input[0] for i in (641,642,643)]
onnx.utils.extract_model('original.onnx','network.onnx',['images'],heads)
onnx.utils.extract_model('original.onnx','postprocess.onnx',heads,['output0'])
stats = {n:summary(n+'.onnx') for n in ['original','network','postprocess']}
stats['NMS'] = {x.name:onnx.numpy_helper.to_array(x).tolist() for x in g.initializer if x.name in g.node[677].input}
Path('graph.json').write_text(json.dumps(stats,indent=2))
Path('nodes.tsv').write_text('순서\t연산\t이름\t입력\t출력\n'+''.join(f"{k}\t{n.op_type}\t{n.name}\t{','.join(n.input)}\t{','.join(n.output)}\n" for k,n in enumerate(g.node)))
print(stats,flush=True)
ref,net,tail = session('original.onnx'),session('network.onnx'),PlateCPU()
out = Path('calibration')
out.mkdir(exist_ok=True)
tests = []
def compare(name,img):
    x = tensor(img)
    expected = ref.run(None,{'images':x})[0]
    actual = tail(net.run(None,{'images':x}))
    np.testing.assert_allclose(actual,expected,rtol=1e-5,atol=1e-4)
    tests.append(dict(name=name,shape=list(actual.shape),maximum_error=float(abs(expected-actual).max(initial=0)),
                      prediction=expected.tolist()))
    return expected

for path in sorted(Path('samples').glob('*')):
    bgr = cv2.imread(str(path))
    h,w = bgr.shape[:2]
    padded,r,pad = letterbox(bgr)
    pred = restore(compare(path.name,padded),r,pad)
    if path.suffix != '.jpg' or not len(pred):
        continue
    x1,y1,x2,y2 = pred[pred[:,6].argmax(),1:5]
    width = max(x2-x1,(y2-y1)*2)
    cx,cy = (x1+x2)/2,(y1+y2)/2
    roi = bgr[max(0,round(cy-2.8*width)):round(cy+1.3*width),max(0,round(cx-2.5*width)):round(cx+2.5*width)]
    crop = letterbox(roi)[0]
    name = f'roi_{path.stem}.png'
    if len(compare(name,crop)):
        assert cv2.imwrite(str(out/name),crop)
compare('zero',np.zeros((384,384,3),np.uint8))
Path('validation.json').write_text(json.dumps(tests,indent=2))
print(len(tests),max(x['maximum_error'] for x in tests),len(list(out.glob('*.png'))))
