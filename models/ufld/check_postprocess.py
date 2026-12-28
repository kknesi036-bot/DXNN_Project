from postprocess import decode
from torchvision import transforms as T
from PIL import Image
from pathlib import Path
import onnxruntime as ort
import numpy as np
session=ort.InferenceSession("result/ufld_v1_culane_resnet18.onnx",providers=['CPUExecutionProvider'])
pre = T.Compose([T.Resize((288,800)),T.ToTensor(),T.Normalize((.485,.456,.406),(.229,.224,.225))])
photos=sorted(Path('calibration').glob('*.jpg'))
if not photos:
    raise ValueError("차선 검증용 이미지가 없습니다")
for f in photos:
    img=Image.open(f).convert('RGB')
    logits=session.run(None,{'images':pre(img)[None].numpy()})[0]
    pts=decode(logits,*img.size)
    if not (len(pts)==4): raise ValueError("검증 실패 models/ufld/check_postprocess.py 16행")
    print(f.name,[len(lane) for lane in pts])
