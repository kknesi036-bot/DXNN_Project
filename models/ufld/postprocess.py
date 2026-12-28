"""공식 demo.py의 CULane 차선 복원. DXNN 출력은 먼저 FP32 NCHW로 정렬한다."""
import numpy as np

ANCHORS = (121,131,141,150,160,170,180,189,199,209,219,228,238,248,258,267,277,287)

def decode(logits, width=1920, height=1080):
    """반환값은 아래에서 위로 정렬된 좌표 목록 4개다. 누락 차선은 빈 목록이다."""
    if not all(isinstance(d,(int,np.integer)) and d>0 for d in (width,height)):
        raise ValueError("양의 정수 영상 크기가 필요합니다.")
    y = np.asarray(logits, dtype=np.float32)
    if y.shape != (1,201,18,4) or not np.isfinite(y).all():
        raise ValueError("유한한 1×201×18×4 로짓이 필요합니다.")
    v = y[0,:,::-1,:]
    p = np.exp(v[:-1]-v[:-1].max(0))
    loc = np.sum(p/p.sum(0)*np.arange(1,201)[:,None,None],0)
    loc[v.argmax(0)==200] = 0
    return [
        [(int(x*(799/199)*width/800)-1, int(height*(row/288))-1)
         for x,row in zip(lane, ANCHORS[::-1]) if x>0]
        if np.count_nonzero(lane)>2 else []
        for lane in loc.T
    ]
