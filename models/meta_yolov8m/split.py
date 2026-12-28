"""최종 검출 Conv 6개를 경계로 원본 그래프를 둘로 나누고 실제 영상으로 비교한다."""
import collections, json, hashlib
from pathlib import Path
import cv2, numpy as np, onnx, onnxruntime as ort
from onnx import helper, TensorProto
root=Path('/out')
opt=ort.SessionOptions()
opt.intra_op_num_threads=4
def session(path):
    return ort.InferenceSession(str(path),sess_options=opt,providers=['CPUExecutionProvider'])
def describe(path):
    m=onnx.load(path)
    onnx.checker.check_model(m,full_check=True)
    return dict(bytes=path.stat().st_size,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),ops=collections.Counter(n.op_type for n in m.graph.node))
for s in (640,768):
    fp=root/f'meta_yolov8m_{s}.onnx'
    raw=root/f'raw_{s}.onnx'
    cpu=root/f'decode_{s}.onnx'
    boundary={f'/model.22/cv{branch}.{i}/cv{branch}.{i}.2/Conv_output_0':[1,c,s//stride,s//stride]
              for i,stride in enumerate((8,16,32)) for branch,c in [(2,64),(3,4)]}
    m=onnx.load(fp)
    del m.graph.value_info[:]
    m.graph.value_info.extend([helper.make_tensor_value_info(k,TensorProto.FLOAT,v) for k,v in boundary.items()])
    e=onnx.utils.Extractor(m)
    onnx.save(e.extract_model(['images'],list(boundary)),raw)
    onnx.save(e.extract_model(list(boundary),['output0']),cpu)
    del m,e
    info=dict(boundary=boundary,raw=describe(raw),cpu=describe(cpu),tests=[])
    f,r,d=map(session,(fp,raw,cpu))
    for i in range(5):
        bgr=cv2.imread(str(root/f'test_{s}_{i}.png'))
        x=np.ascontiguousarray(bgr[:,:,::-1].transpose(2,0,1)[None]).astype(np.float32)/255
        ref=f.run(None,{'images':x})[0]
        logits=r.run(list(boundary),{'images':x})
        y=d.run(None,dict(zip(boundary,logits)))[0]
        delta=np.abs(ref-y)
        test=dict(index=i,xywh_max=float(delta[:,:4].max()),score_max=float(delta[:,4:].max()),mae=float(delta.mean()))
        print(s,test)
        assert test['xywh_max']<0.05 and test['score_max']<0.001
        info['tests'].append(test)
    (root/f'split_{s}.json').write_text(json.dumps(info,indent=2)+'\n')
    del f,r,d
