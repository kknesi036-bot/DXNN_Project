# 개발 환경 진단

2026-12-29 한국 시간 Windows에서 실행했다. 로그 폴더 시각은 컨테이너 UTC 기준이다.

- 샌드박스에서 WSL E_ACCESSDENIED, Docker API 접근 거부, DNS 실패를 재현했다. 승인된 호스트 명령으로 재확인해 WSL2 docker-desktop 실행, Docker Desktop 4.99.0, Linux amd64 Engine 29.9.3 API 1.56, desktop-linux 컨텍스트, hello-world 실행 성공을 확인했다. 기존 실행 컨테이너 3개는 그대로 두었다.
- Docker 32 CPU, 메모리 16,243,691,520바이트. C 드라이브 시작 시 111.72 GiB 여유. Windows Python 3.13.12. GitHub DNS 조회 성공, GitHub 및 DEEPX 포털 HTTP 200. RTX 5080 16,303 MiB, 드라이버 621.47, nvidia-smi의 CUDA UMD 13.5. Docker --gpus all에서 GPU 식별 성공. CUDA 연산은 시험하지 않았다.
- 다운로드, 문서, 바탕화면의 SDK 관련 이름 및 Docker 이미지, PATH에서 기존 설치본을 발견하지 못했다. PyPI는 2.4.1, 2.5.0, 2.5.1만 반환했다. [릴리스 안내](https://github.com/DEEPX-AI/dx-all-suite/blob/main/RELEASE_NOTES.md)와 일치한다. 포털의 2.3.0 자료 번호 700은 로그인 필요. GitHub 릴리스에 별도 파일이 없었고 v2.3.0 AllSuite에서 바로 사용할 공식 이미지 참조도 찾지 못했다.
- [DX-Compiler v2.3.0 배포 설정](https://github.com/DEEPX-AI/dx-compiler/blob/f69cc27662c5280b19fd8e14d3ccc7dd5f4e8ee2/compiler.properties)의 [공식 wheel](https://sdk.deepx.ai/release/dxcom/v2.3.0/dx_com-2.3.0-cp310-cp310-manylinux_2_31_x86_64.whl)을 받았다. SHA256 718c050c77d5b31ebe25962897d16af68ac795cdc8491cc689bd22b7e2771d2c. 예비 2.5.1 이미지도 빌드했으나 대상 컴파일에는 2.3.0만 사용했다.
- Ubuntu 22.04 x86_64, Python 3.10, torch 2.7.1+cpu, ONNX 1.18.0, ORT 1.23.2. 네트워크를 차단하고 CPU 10개, 메모리 11 GiB로 제한한 전용 Docker 컨테이너에서 순차 컴파일했다. 설치 목록은 requirements.txt, CLI 옵션은 environment/help.txt에 있다. [공식 ONNX 요건](https://github.com/DEEPX-AI/dx-compiler/blob/v2.3.0/source/docs/02_04_ONNX_File_Configuration.md)에 명시된 opset 11~21 범위에 해당한다.
- 예제 원본은 https://sdk.deepx.ai/modelzoo/onnx/MobileNetV2-1.onnx 와 https://sdk.deepx.ai/modelzoo/json/MobileNetV2-1.json 및 https://sdk.deepx.ai/dataset/calibration_dataset.tar.gz 이다. 예제 설정에서 데이터 경로를 바꿨다.
