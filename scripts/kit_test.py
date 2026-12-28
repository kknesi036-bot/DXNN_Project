"""교육키트에서 실행. 프로젝트 디렉터리 기준 Python 3.10 및 DX-RT 3.3.0 Python 바인딩."""
from pathlib import Path
import numpy as np
import hashlib, sys, time
def compare(name,y,ref):
    print(name,'실기 출력',y.shape,'FP32 기준',ref.shape)
    if name.startswith('yolo'):
        if y.ndim!=2 or y.shape[-1]!=7: raise ValueError('NMS 출력 형식 확인 필요')
        for label,arr in [('FP32',ref),('실기',y)]:
            print(label,'점수 0.25 이상',arr[arr[:,6]>=.25][:10])
        return
    if y.shape!=ref.shape: raise ValueError('출력 레이아웃 확인 필요')
    if name.startswith('ufld'):
        print('Argmax 일치율',float((ref.argmax(1)==y.argmax(1)).mean()))
    else:
        print('좌표 평균 절대차',np.abs(y[:,:4]-ref[:,:4]).mean(),'점수 평균 절대차',np.abs(y[:,4:]-ref[:,4:]).mean())
    print('최대 절대차',np.abs(y-ref).max())
def run(path):
    from dx_engine import InferenceEngine,InferenceOption
    opt=InferenceOption()
    opt.use_ort=True
    ie=InferenceEngine(str(path),opt)
    n=path.stem
    data=np.fromfile('validation/'+n+'.rgb',np.uint8)
    if data.size!=ie.get_input_size(): raise ValueError('입력 크기 확인 필요')
    print(ie.get_output_tensors_info())
    start=time.perf_counter()
    outputs=ie.run([data])
    print('첫 동기 호출 ms',(time.perf_counter()-start)*1000)
    if len(outputs)!=1: raise RuntimeError('CPU 후처리와 ORT 활성화 확인 필요')
    y=np.asarray(outputs[0])
    if not np.isfinite(y).all(): raise ValueError('유한하지 않은 출력')
    compare(n,y,np.load('validation/'+n+'.fp32.npy'))
    Path('kit_results').mkdir(exist_ok=True)
    np.save('kit_results/'+n+'.npy',y)
if __name__=='__main__':
    lines=Path('dxnn/SHA256SUMS').read_text().splitlines()
    names=[line.split()[1] for line in lines]
    if (not names or len(set(names))!=len(names) or
            any(Path(n).name!=n or not n.endswith('.dxnn') for n in names)
            or set(sys.argv[1:])-{Path(n).stem for n in names}):
        raise ValueError('모델 목록 또는 선택한 이름을 확인하세요')
    for line in lines:
        sha,name=line.split()
        path=Path('dxnn',name)
        if sys.argv[1:] and path.stem not in sys.argv[1:]: continue
        if hashlib.sha256(path.read_bytes()).hexdigest()!=sha: raise ValueError(name)
        run(path)
