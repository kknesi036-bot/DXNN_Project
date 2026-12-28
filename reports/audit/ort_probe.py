"""동일한 30장에 대한 감사 전용 PC CPU 측정. 실제 동영상 파이프라인이 아님."""
from pathlib import Path as P
import time, cv2, numpy as np, onnxruntime as ort, json
from PIL import Image
from models.ufld.postprocess import decode
from models.yolov9t.postprocess import letterbox,tensor,restore
opt=ort.SessionOptions()
opt.intra_op_num_threads=4
cv2.setNumThreads(1)
def lane(im):
    a=np.asarray(Image.fromarray(im[:,:,::-1]).resize((800,288),Image.Resampling.BILINEAR),np.float32)
    x=(a/255-np.float32([.485,.456,.406]))/np.float32([.229,.224,.225])
    return np.ascontiguousarray(x.transpose(2,0,1)[None]),None
def meta(im):
    a=cv2.copyMakeBorder(cv2.resize(im,(640,360)),140,140,0,0,cv2.BORDER_CONSTANT,value=(114,)*3)
    return np.ascontiguousarray(a[:,:,::-1].transpose(2,0,1)[None],dtype=np.float32)/255,None
def plate(im):
    a,r,p=letterbox(im)
    return tensor(a),(r,p)
roads=[cv2.resize(cv2.imread(str(p)),(1920,1080)) for p in sorted(P('models/ufld/calibration').glob('*.jpg'))]
plates=[cv2.imread(str(p)) for p in sorted(P('models/yolov9t/calibration').glob('*.png'))]
for name,prep,imgs in [('meta_yolov8m_640',meta,roads),('ufld_v1_culane_resnet18',lane,roads),('yolov9t_license_plate_384_original',plate,plates)]:
    sess=ort.InferenceSession('onnx/'+name+'.onnx',opt,providers=['CPUExecutionProvider'])
    times=[]; infer=[]; outbounds=0
    for i in range(-3,30):
        im=imgs[i%len(imgs)]
        t=time.perf_counter()
        x,extra=prep(im)
        t1=time.perf_counter()
        y=sess.run(None,{'images':x})[0]
        t2=time.perf_counter()
        if prep==lane:
            lanes=decode(y,1920,1080)
            if i>=0: outbounds+=sum(not(0<=a<1920 and 0<=b<1080) for line in lanes for a,b in line)
        elif prep==plate: restore(y,*extra)
        t3=time.perf_counter()
        assert np.isfinite(y).all()
        if i>=0:times.append((t3-t)*1000);infer.append((t2-t1)*1000)
    print(json.dumps(dict(name=name,threads=4,provider=sess.get_providers(),available_images=len(imgs),warmup=3,frames=len(times),mean_ms=np.mean(times),p95_ms=np.percentile(times,95),inference_mean_ms=np.mean(infer),isolated_rate=1000/np.mean(times),out_of_bounds=outbounds if prep==lane else None,elapsed_ms=times)),flush=True)
