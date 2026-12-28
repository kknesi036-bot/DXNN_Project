"""전체 재컴파일 없이도 예제·분리본의 결과 저장 위치를 회귀 검사한다."""
import json
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import pytest

ROOT=Path(__file__).resolve().parents[1]

@pytest.mark.parametrize('key',['sample','split'])
def test_compiler_destination(key,monkeypatch,tmp_path):
    monkeypatch.chdir(tmp_path)
    for folder in ['configs','onnx','logs','postprocessing','dxnn']:
        Path(folder).mkdir()
    shutil.copy(ROOT/'configs/sample.json','configs')
    if key=='sample':
        dataset=Path('calibration/calibration_dataset')
        source=Path('onnx/MobileNetV2-1.onnx')
        binary=next((ROOT/'logs').glob('*sample/*.dxnn'))
    else:
        dataset=Path('models/yolov9t/calibration')
        source=Path('models/yolov9t/network.onnx')
        binary=ROOT/'postprocessing/plate_fixed_heads.dxnn'
    dataset.mkdir(parents=True)
    source.write_bytes(b'fixture')
    (dataset/'example.png').write_bytes(b'fixture')
    monkeypatch.delenv('DX_FAST',raising=False)
    def replay(cmd,stdout,stderr):
        assert cmd[0]=='dxcom'
        assert Path(cmd[2]).read_bytes()==source.read_bytes()
        assert json.loads(Path(cmd[4]).read_text())['default_loader']['dataset_path']==str(dataset)
        shutil.copy(binary,Path(cmd[6])/'output.dxnn')
        return subprocess.CompletedProcess(cmd,0)
    monkeypatch.setattr(subprocess,'run',replay)
    script=ROOT/'scripts/compile.py'
    monkeypatch.setattr(sys,'argv',[str(script),key])
    runpy.run_path(str(script),run_name='__main__')
    assert not list(Path('dxnn').iterdir())
    assert json.loads(next(Path('logs').glob('*/run.json')).read_text())['bytes']==binary.stat().st_size
    fixed=Path('postprocessing/plate_fixed_heads.dxnn')
    if key=='sample':
        assert not fixed.exists()
    else:
        assert fixed.read_bytes()==binary.read_bytes()
