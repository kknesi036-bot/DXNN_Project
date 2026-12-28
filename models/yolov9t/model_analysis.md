# YOLOv9-t 번호판 모델 검증

## 원본과 실행 환경

요청한 모델 키는 `yolo-v9-t-384-license-plate-end2end`다. [공식 매핑 코드](https://github.com/ankandrew/open-image-models/blob/f22000e02b30642f317cdba7755c0631638b109e/open_image_models/detection/core/hub.py#L119-L124)가 지정한 [ONNX 원본](https://github.com/ankandrew/open-image-models/releases/download/assets/yolo-v9-t-384-license-plates-end2end.onnx)은 파일명에서 plates를 복수형으로 쓴다. 단일 클래스 License Plate, 릴리스 태그 assets, 자산 ID 195700452, 2024-09-29 등록, 제작 도구 PyTorch 2.3.1이다. 위 커밋은 모델 키와 전처리 확인에 쓴 코드 기준점이며 가중치의 학습 커밋은 미확인이다.

- original.onnx는 7,771,218바이트, SHA256은 `888397b96d761c89db40bc9c305838e8652660f5e282c2cadebbe8d2951a77a8`이다.
- PowerShell에서 이 폴더의 `./reproduce.ps1` 실행 시 원본 검증, 이미지 준비, 모델 분리, 테스트가 진행된다. Docker Linux amd64, Python 3.11, NumPy 1.26.4, ONNX 1.17.0, ONNX Runtime 1.22.1 CPU, OpenCV headless 4.11.0.86을 사용했다.
- [공식 전처리](https://github.com/ankandrew/open-image-models/blob/f22000e02b30642f317cdba7755c0631638b109e/open_image_models/detection/core/yolo_v9/preprocess.py)에 맞춰 BGR 영상을 종횡비 유지 선형 보간하고 114로 대칭 패딩한다. RGB 순서로 바꾼 뒤 255로 나눠 FP32 NCHW로 변환한다.

## 그래프와 분리 검증

원본 opset은 17이다. 고정 입력 images FP32 [1,3,384,384]에서 가변 출력 output0 FP32 [N,7]을 얻는다. 첫 축의 기호 이름은 batch이지만 실제 행 수는 NMS 결과에 따라 달라진다. 각 행은 배치 인덱스, 좌상단 x와 y, 우하단 x와 y, 클래스, 점수 순서다. 내장 NonMaxSuppression 노드는 최대 100개, IoU 0.45, 점수 0.001을 사용한다. 외부 기본 점수 필터는 0.25다.

원본 692개 노드의 입출력은 nodes.tsv, 연산별 집계·해시·텐서 정보는 graph.json에 기록했다. Conv 및 MatMul만 출력 원소 수와 내적 길이를 곱해 합산하면 원본은 1,274,602,752 MAC, 분리한 신경망은 1,274,360,832 MAC이다. 1 MAC을 2 FLOPs로 환산한 원본의 2.549 GFLOPs는 기존 2.77보다 약 8% 낮다. 활성화, 요소별 계산, 풀링, NMS 등은 이 집계에서 제외했다. INT8 처리량과 실제 지연은 별도로 측정해야 한다.

- network.onnx는 앞 641개 노드의 검출부다. 3개 FP32 출력 [1,65,S,S]에서 S는 48, 24, 12다. 각 셀에 좌표 분포 64채널과 클래스 1채널을 보존했다.
- postprocess.onnx는 남은 51개 노드로 DFL, 좌표 디코딩, 시그모이드와 NMS를 실행한다. postprocess.py와 같은 폴더에 두고 사용한다. 분리본 채택 시에만 역양자화된 FP32 헤드 3개를 `PlateCPU()(heads)`에 전달한다. 원본 전체가 컴파일되면 NMS를 중복 실행하지 않는다. `restore(prediction, ratio, padding)`으로 점수를 걸러 원본 좌표를 복원한다. 실제 DXNN 출력의 자료형과 배치는 키트에서 확인해야 한다.
- ONNX Checker 전체 검사 3개를 통과했다. 실사진 37장, 사진에서 얻은 ROI 35장, 검은 입력 1개로 원본과 분리본을 CPU에서 비교했다. 73건 모두 출력 크기가 일치했고 최대 절대 오차는 0이었다. validation.json에 각 결과가 있다. 이 수치는 FP32 그래프 분리 오차만 나타낸다.

## 보정 자료의 범위

[OpenALPR 공개 벤치마크](https://github.com/openalpr/benchmarks/tree/9790ed20d475be1e940a7e2a3f492a97c2ebed9b/endtoend) 브라질·유럽·미국 각 12장에 대해 원본 모델 최고 점수 0.25 이상 검출을 중심으로 차량 주변을 잘랐다. samples.txt의 1부터 시작하는 행 번호가 samples의 파일 번호다. calibration 폴더의 ROI 35장은 384×384 PNG로 이미 패딩했다. 자른 후 34장에서 0.25 이상 검출이 유지됐다. 수동 정답 검증을 거친 국내 자료가 아니므로 기능 확인용이다. [공식 테스트 사진](https://github.com/ankandrew/open-image-models/blob/f22000e02b30642f317cdba7755c0631638b109e/test/assets/car_image.webp)은 동등성 검사에만 썼고 최고 점수 0.0723으로 기본 필터를 통과하지 않았다.
