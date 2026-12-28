"""YOLOv9-t의 원본 DFL, 좌표 복원 및 NMS를 CPU에서 실행한다."""
from pathlib import Path
import cv2
import numpy as np
import onnxruntime as ort


def letterbox(bgr):
    if not isinstance(bgr,np.ndarray) or bgr.ndim!=3 or bgr.shape[-1]!=3 or not bgr.size:
        raise ValueError("비어 있지 않은 BGR 사진이 필요합니다")
    h, w = bgr.shape[:2]
    r = 384 / max(h, w)
    W, H = max(1,round(w*r)), max(1,round(h*r))
    x, y = (384-W)/2, (384-H)/2
    padded = cv2.copyMakeBorder(cv2.resize(bgr, (W,H)), round(y-.1), round(y+.1),
                                round(x-.1), round(x+.1), cv2.BORDER_CONSTANT,
                                value=(114,114,114))
    return padded, r, (x,y)


def tensor(padded):
    return (padded[:,:,::-1].transpose(2,0,1)[None] / 255.).astype(np.float32)


def restore(prediction, ratio, padding, confidence=0.25):
    """출력은 [배치, x1, y1, x2, y2, 클래스, 신뢰도] 형식이다."""
    if not np.isfinite(ratio) or ratio<=0:
        raise ValueError("배율은 양의 유한값이어야 합니다")
    filtered = prediction[prediction[:,6] >= confidence].copy()
    filtered[:,1:5] = (filtered[:,1:5] - np.tile(padding,2)) / ratio
    return filtered


def session(path):
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = 2
    return ort.InferenceSession(str(path), opt, providers=['CPUExecutionProvider'])


class PlateCPU:
    def __init__(self):
        self.tail = session(Path(__file__).with_name('postprocess.onnx'))

    def __call__(self, heads):
        """역양자화된 FP32 헤드를 크기로 대응한다. NCHW, NHWC 모두 허용."""
        heads = [np.asarray(h) for h in heads]
        if len(heads) != 3 or any(h.dtype != np.float32 or not np.isfinite(h).all() for h in heads):
            raise ValueError("FP32 헤드 3개가 필요합니다")
        feed = {}
        for i in self.tail.get_inputs():
            for h in heads:
                if h.ndim == 3:
                    h = h[None]
                if h.ndim == 4 and h.shape[-1] == 65:
                    h = h.transpose(0,3,1,2)
                if list(h.shape) == i.shape:
                    feed[i.name] = np.ascontiguousarray(h)
        if len(feed)!=3:
            raise ValueError("크기가 다른 세 가지 헤드가 필요합니다")
        return self.tail.run(None,feed)[0]
