from pathlib import Path as P
import json, onnx
import numpy as np, cv2, onnxruntime as ort, sys
sys.path.insert(0,str(P(__file__).resolve().parents[1]))
from scripts.verify import inspect
from postprocessing.postprocess import PlateCPU,letterbox,tensor
f=P('postprocessing/plate_fixed_heads.dxnn')
inspect(f)
doc=json.loads(P('validation/plate_fixed_heads.json').read_text())
part=doc['header']['data']['cpu_models']['cpu_0']
offset=doc['header']['size']+part['offset']
cpu=ort.InferenceSession(f.read_bytes()[offset:offset+part['size']],providers=['CPUExecutionProvider'])
net=onnx.load('models/yolov9t/original.onnx')
inputs=[v.name for v in cpu.get_inputs()]
for i in inputs: net.graph.output.append(onnx.helper.make_tensor_value_info(i,onnx.TensorProto.FLOAT,None))
opt=ort.SessionOptions()
opt.intra_op_num_threads=3
base=ort.InferenceSession(net.SerializeToString(),opt,providers=['CPUExecutionProvider'])
post=PlateCPU()
results=[]
for p in sorted(P('models/yolov9t/samples').glob('*.jpg')):
    x=tensor(letterbox(cv2.imread(str(p)))[0])
    ref,*middle=base.run(None,{'images':x})
    heads=cpu.run(None,dict(zip(inputs,middle)))
    final=post(heads)
    np.testing.assert_allclose(ref,final,atol=1e-4,rtol=1e-5)
    results.append([str(p),float(np.max(abs(ref-final),initial=0))])
if not results: raise ValueError('검증 이미지가 없습니다')
print(len(results),max(x[1] for x in results))
P('postprocessing/check.json').write_text(json.dumps(results,indent=2))

