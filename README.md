# DX-M1 차량·등화·차선·번호판 모델

배포 대상은 dxnn 폴더의 네 파일이다. Meta 640과 768은 동일 가중치의 선택지다. 한 파이프라인에서 한 해상도를 고른다. 원본, 재현 코드, 기능 검증용 공개 사진은 models 아래에 있다. 공개 사진과 모델의 재배포·상용 이용 조건은 별도 확인이 필요하다.

- [개발 환경 및 SDK 출처](reports/environment_report.md)
- [모델 원본·변환·연산량](reports/model_analysis.md)
- [명령, SHA256, 연산 배치, 소요 시간](reports/compilation_report.md)
- [교육키트 배포와 실행 명령](reports/compatibility_report.md)
- [진행 기록](PROJECT_STATE.md)

## 다시 실행

Windows PowerShell 7에서 이 폴더로 이동한다. 실행하면 결과 파일을 새로 쓰므로 기존 결과를 보존하려면 복사본에서 진행한다. 원본 생성 시점의 로그는 시각별로 별도 보관된다.

~~~powershell
./scripts/rebuild.ps1
~~~

기존 ONNX와 보정 자료에서 시작한다. 모델별 다운로드 및 변환부터 실행하려면 -RefreshModels를 추가한다. Meta 768을 포함해 모두 최적화 레벨 1로 다시 컴파일하려면 -FullOptimization을 추가한다. 기본 재실행은 768만 --opt_level 0을 쓴다. 원본 전체 번호판 모델 실패 시 분리본으로 자동 대체해 성공으로 처리하지 않는다.

- 예제는 onnx/MobileNetV2-1.onnx, configs/sample.json, calibration/calibration_dataset을 사용한다. 원본 URL은 환경 보고서에 있다.
- scripts/compile.py는 각 호출의 원본 ONNX 및 해시, 설정, 표준 출력·오류, 종료 코드, 소요 시간을 logs에 저장한다. 캡처한 peak_KiB_upper는 해당 Python 프로세스가 앞서 호출한 자식도 포함할 수 있다.
- scripts/verify.py는 DXNN 구간 범위, M1A 프로필, 명령과 가중치, 실행 이력과 체크섬을 검증한다. scripts/cpu_test.py는 CPU 부분만 실제 ONNX Runtime에서 실행한다. scripts/parse.sh는 ORT가 활성화된 공식 파서를 호출한다.
- requirements.txt는 컴파일 컨테이너에서 추출한 설치 목록이다. 로컬 wheel의 경로는 컨테이너 기준이므로 재구축에는 docker/Dockerfile을 사용한다. 모델별 Python 환경은 각 models 하위 Dockerfile로 분리했다.

## 시험용 예비 모델

postprocessing/plate_fixed_heads.dxnn은 원본의 NMS와 디코딩을 외부로 분리한 별도 실험이다. 기본 파일 네 개와 구분한다. 이 모델도 세 번의 Concat을 위해 ORT가 필요하다. 3개 FP32 헤드를 postprocessing/postprocess.py의 PlateCPU에 전달하고 postprocess.onnx를 같은 폴더에 둔다. 이 모델의 내장 CPU 그래프와 외부 후처리를 연결한 결과는 사진 36장에서 원본 ONNX와 일치했다. postprocessing/check.json 및 validation/plate_fixed_heads.json 참조. 입력은 FP32 경계 텐서이며 NPU 양자화 결과는 포함하지 않는다.
