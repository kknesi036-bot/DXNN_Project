1. WSL2 docker-desktop 실행 및 hello-world 성공. SDK 조사 중.
2. 공식 모델 3종 원본 다운로드 확인. DX-COM 2.3.0 포털 로그인 필요. Ubuntu 22.04 최신 공개판 빌드 중.
공식 v2.3.0 태그 f69cc27662c5280b19fd8e14d3ccc7dd5f4e8ee2에서 SDK wheel 확보 완료. 4개 ONNX 검증 성공.

logs/20261228_181546_sample 종료 0 / DXNN 7637063 bytes

logs/20261228_181556_original 종료 0 / DXNN 5791882 bytes

logs/20261228_181925_ufld 종료 1 / DXNN 0 bytes

logs/20261228_181925_ufld_basic 종료 1 / DXNN 0 bytes

logs/20261228_182005_ufld 종료 0 / DXNN 89742647 bytes

logs/20261228_181939_640_basic 종료 -15 / DXNN 0 bytes

logs/20261228_182418_split_basic 종료 0 / DXNN 5616192 bytes

logs/20261228_181937_640 종료 0 / DXNN 54772241 bytes

logs/20261228_182602_768 종료 -15 / DXNN 0 bytes
 
## 중간 검증 기록

- 2.3.0 공개 wheel 확보로 로그인 불필요. 2.5.1 예비 이미지는 모델에 사용하지 않음.
- MobileNetV2 예제 성공 후 대상 작업을 시작했다. 처음에는 순차로 실행했고 실제 Docker 사용량을 확인한 뒤 전용 컨테이너로 병행했다. 640 기본 최적화 중복 실행과 768 전체 최적화 중복 실행은 각각 종료 코드 -15로 직접 중단했다. 개별 dxcom 종료 코드는 각 run.json 기준이다.
- UFLD 최초 2회는 DX-COM torchvision resize가 종횡비를 유지해 너비 1422가 되어 실패했다. PIL bilinear로 사전에 800×288 PNG로 저장해 동일 해상도에서 보정했다. 원본 및 ONNX 신경망은 그대로다. 재시도 성공.
- 번호판은 원본 전체 컴파일 성공. 별도 고정 출력 예비 모델 5,616,192바이트, 76.299초, 종료 코드 0. 이름은 postprocessing/plate_fixed_heads.dxnn으로 변경했다. 예비 모델의 로그는 logs/20261228_182418_split_basic이다.
- ONNX Runtime을 연결한 DX-RT 3.3.0 파서를 빌드했다. 내장 CPU 그래프는 원래 모델에서 추출한 FP32 중간 텐서를 이용해 검증했다. 장비 성능·정확도는 실기에서 확인해야 한다.

logs/20261228_182044_768_basic 종료 0 / DXNN 54906643 bytes

## 완료

네 대상 모두 종료 0, DX-RT 3.3.0 ORT 파싱 및 CPU 부분 동등성 통과. Level 4 구조·부분 검증 완료. 독립 M1 시뮬레이션과 실기 추론 미수행. 최종 채택 640은 레벨 1 최적화, 768은 레벨 0 최적화다. 결과와 해시는 reports/compilation_report.md 및 dxnn/SHA256SUMS 참조.
DXM1-kit.tar.gz의 16개 항목을 원본과 바이트 단위로 대조했다. 압축 파일 SHA256 fcf474909e27cc039d9e273017e12ca74cbe1ca4f87dda66c97b806c791318f7.
다음 단계는 reports/compatibility_report.md의 실기 절차다. 교육키트의 ORT 활성화와 버전 확인 후 Level 5를 진행한다.

회귀 시험 완료. 기존 DXNN 12개 해시 보존. 최종 Python 71개와 PowerShell 9개 통과. reports/tdd/RESULTS.md 참조. 배포 압축본 내부 kit_test.py는 이전 버전이므로 프로젝트 scripts/kit_test.py 사용.

추가 9건을 포함한 Python 80건 통과. 독립 실행으로 637/637 실행문, 188/188 분기 및 기존 DXNN 12개 불변 확인. reports/tdd/RESULTS.md 참조.
