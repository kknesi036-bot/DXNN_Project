"""프로젝트 루트에서 dxnn-meta:8.3.27로 실행. 출력은 /tmp로 한정."""
from pathlib import Path
import time, json, traceback, torch, cv2, numpy as np, inspect
from models.meta_yolov8m.postprocessing_latest import angle_orientation
from ultralytics.engine.predictor import BasePredictor
def counts(boxes):
    obj=angle_orientation.__new__(angle_orientation)
    obj.left_signal,obj.right_signal=[],[]
    return [len(x) for x in obj.split_and_assign(torch.tensor(boxes,dtype=torch.float32),1920,False)]
print('same_signal_two_vehicles',counts([[0,0,110,100,.9,2],[50,0,160,100,.9,2],[70,60,80,70,.9,0]]))
print('class3_only',counts([[0,0,110,100,.9,3]]))
print('ultralytics', [s.strip() for s in inspect.getsource(BasePredictor.preprocess).splitlines() if 'RGB' in s])
model=angle_orientation('models/meta_yolov8m/export/meta_yolov8m_640.onnx')
try:
    model.process_video('/tmp/does-not-exist.avi','/tmp/not-created.mp4')
except Exception as e: print('missing_video',type(e).__name__,str(e))
writer=cv2.VideoWriter('/tmp/road.avi',cv2.VideoWriter_fourcc(*'MJPG'),30,(1920,1080))
assert writer.isOpened()
for i in range(30):
    bgr=cv2.imread('models/meta_yolov8m/export/test_640_%d.png'%(i%5))
    writer.write(cv2.resize(bgr,(1920,1080)))
writer.release()
def stats(p):
    cap=cv2.VideoCapture(p)
    geom=[cap.get(k) for k in [3,4,5]]
    count=0
    while cap.read()[0]: count+=1
    cap.release()
    return geom,count
print('input',stats('/tmp/road.avi'))
try:
    start=time.perf_counter()
    model.process_video('/tmp/road.avi','/tmp/out.mp4')
    seconds=time.perf_counter()-start
    print('wall_seconds',seconds,'output',stats('/tmp/out.mp4'))
    for img in [bgr,bgr[:,:,::-1].copy()]:
        pred=model.model(img,conf=.1,iou=.5,verbose=False)[0].boxes.data
        print('float boxes,top scores,after int',len(pred),pred[:4,4].tolist(),pred[:4,4].int().tolist())
except Exception:
    traceback.print_exc()
    raise
