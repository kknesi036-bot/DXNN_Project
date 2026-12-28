import tempfile, os, json, subprocess, sys, time, hashlib, shutil, resource
from pathlib import Path as P
def sha(f): return hashlib.sha256(f.read_bytes()).hexdigest()
def run(key):
    fast=os.getenv('DX_FAST')=='1'
    plate='yolov9t_license_plate_384'
    name,src,ds,h,w={
      'sample':('MobileNetV2-1',None,'calibration/calibration_dataset',224,224),
      'original':(plate,'models/yolov9t/original.onnx','models/yolov9t/calibration',384,384),
      'split':(plate,'models/yolov9t/network.onnx','models/yolov9t/calibration',384,384),
      'ufld':('ufld_v1_culane_resnet18','models/ufld/result/ufld_v1_culane_resnet18.onnx','models/ufld/calibration',288,800),
      **{str(n):(f'meta_yolov8m_{n}',f'models/meta_yolov8m/export/meta_yolov8m_{n}.onnx',f'models/meta_yolov8m/export/calib_{n}',n,n) for n in (640,768)}}[key]
    model=P('onnx')/(name+('_original' if key=='original' else '')+'.onnx')
    if fast and src: model=model.with_stem(model.stem+'_basic')
    if src: shutil.copyfile(src,model)
    c=json.loads(P('configs/sample.json').read_text())
    loader=c['default_loader']
    if key=='ufld':
        from PIL import Image
        target=P('calibration/ufld_800x288')
        target.mkdir(parents=True,exist_ok=True)
        for srcfile in P(ds).glob('*.jpg'):
            Image.open(srcfile).convert('RGB').resize((800,288),Image.Resampling.BILINEAR).save(target/(srcfile.stem+'.png'))
        ds=str(target)
    loader['dataset_path']=ds
    images=sorted(x for x in P(ds).iterdir() if x.suffix[1:] in loader['file_extensions'])
    if not images: raise ValueError('보정 이미지가 없습니다')
    c['calibration_num']=len(images)
    if src:
        c['inputs']={'images':[1,3,h,w]}
        pre=loader['preprocessings'][2:]
        if key!='ufld': pre.pop(2)
        loader['preprocessings']=[dict(resize=dict(width=w,height=h,mode='default',interpolation='LINEAR'))]+pre
    cfg=P('configs')/(model.stem+'.json')
    cfg.write_text(json.dumps(c,indent=2))
    tag=time.strftime('%Y%m%d_%H%M%S')+'_'+key+('_basic' if fast else '')
    dest=P(tempfile.mkdtemp(prefix=tag+'_',dir='logs')).resolve().relative_to(P.cwd())
    shutil.copy(cfg,dest)
    cmd=['dxcom','-m',str(model),'-c',str(cfg),'-o',str(dest)]
    if fast: cmd+=['--opt_level','0']
    info=dict(cmd=cmd,source=src,onnx_sha256=sha(model),calibration=len(images))
    print(cmd,flush=True)
    start=time.monotonic()
    with (dest/'stdout.log').open('wb') as a,(dest/'stderr.log').open('wb') as b:
        info['exit']=subprocess.run(cmd,stdout=a,stderr=b).returncode
    info.update(seconds=round(time.monotonic()-start,3),peak_KiB_upper=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
    binaries=list(dest.rglob('*.dxnn'))
    valid=False
    if info['exit']==0 and len(binaries)==1 and binaries[0].stat().st_size>8192:
        with binaries[0].open('rb') as stream:
            valid=stream.read(8)==b'DXNN'+(8).to_bytes(4,'little')
    if valid:
        f=binaries[0]
        info.update(bytes=f.stat().st_size,sha256=sha(f))
        if key=='split': shutil.copyfile(f,'postprocessing/plate_fixed_heads.dxnn')
        elif src:
            folder=P('validation/basic' if fast else 'dxnn')
            folder.mkdir(exist_ok=True,parents=True)
            shutil.copyfile(f,folder/(name+'.dxnn'))
    (dest/'run.json').write_text(json.dumps(info,indent=2))
    print(info,flush=True)
    with open('PROJECT_STATE.md','a') as a: print(f"\n{dest} 종료 {info['exit']} / DXNN {info.get('bytes',0)} bytes",file=a)
    return 'sha256' in info
if len(sys.argv)==1: sys.exit('컴파일 대상을 입력하세요')
for k in sys.argv[1:]:
    if k=='auto': k='original'
    if not run(k):
        if k=='original': print('분리본을 별도로 검토하세요')
        if k=='sample': sys.exit(1)
        print('실패',k);sys.exit(1)

