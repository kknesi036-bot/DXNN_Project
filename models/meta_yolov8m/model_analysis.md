# Meta-YOLOv8m 변환 및 검증

두 해상도 모두 공식 체크포인트에서 고정형 FP32 ONNX를 만들었다. ONNX Checker 전체 검사와 ONNX Runtime CPU 추론을 통과했다. DX-COM 및 실기 결과는 프로젝트 상위 보고서에서 별도로 다룬다.

## 원본과 구조

- [저자 저장소](https://github.com/VasuTammisetti/Real-Time-Camera-Based-Rear-Car-Signal-Detection-in-ADAS-Using-Meta-Learning/tree/da4c682120b0bd07b52971901e77573f503116ac)의 커밋 da4c682120b0bd07b52971901e77573f503116ac로 고정했다.
- [best_new.pt](https://raw.githubusercontent.com/VasuTammisetti/Real-Time-Camera-Based-Rear-Car-Signal-Detection-in-ADAS-Using-Meta-Learning/da4c682120b0bd07b52971901e77573f503116ac/best_new.pt) 52,047,947바이트의 SHA256은 55373cbef919b70c7c5cd0f094233ca8ccd6f421be5d4ffdbd7ff50882c2a566 이다.
- [data_4to3label.zip](https://raw.githubusercontent.com/VasuTammisetti/Real-Time-Camera-Based-Rear-Car-Signal-Detection-in-ADAS-Using-Meta-Learning/da4c682120b0bd07b52971901e77573f503116ac/data/data_4to3label.zip) 31,497,277바이트의 SHA256은 74f7036fdf6040a856d77e5c75fe4811bc4988b3741973d3866f4dd8f429a4fb 이다.
- 모델 내부 기록은 Ultralytics 8.3.27, yolov8m.pt 기반 detect, 학습 해상도 768, 300 epochs, batch 16이다. 깊이 계수 0.67, 너비 계수 0.75, 파라미터 25,858,636개, end2end=False로 확인했다. 자세한 구조는 export/model.json에 있다.
- 클래스 0 Signal, 1 BIS, 2 CL, 3 CLs를 모두 보존했다. CLs 의미는 미확인이다. 원본 postprocessing_latest.py는 conf 0.1 및 IoU 0.5를 사용하고, 클래스 0·1·2에 대해 신호등화 면적 중 차량과 겹치는 비율이 0.5를 넘는지 검사한다. 이 후처리와 NMS는 ONNX 외부 단계다.

## 입출력과 검증

|항목|640|768|
|---|---:|---:|
|파일|export/meta_yolov8m_640.onnx|export/meta_yolov8m_768.onnx|
|크기, 바이트|103,603,500|103,677,420|
|images, FP32|1×3×640×640|1×3×768×768|
|output0, FP32|1×8×8400|1×8×12096|
|PyTorch 대비 최대 xywh 절대오차, 픽셀|0.00213623|0.00152588|
|클래스 점수 최대 절대오차|2.3246×10⁻⁶|4.0532×10⁻⁶|
|합성곱 GMAC/장|39.345792|56.65794048|
|합성곱 GFLOP/장|78.691584|113.31588096|

- 640 ONNX SHA256은 888756eab0d2da34e2eafce37754107bb724102a855f702c9e489f20641b48cd 이다.
- 768 ONNX SHA256은 9f1bb236fbe86278e5f50e8e9ab73fbc9dffe56481da89e011b17bd3aaaccab5 이다.
- 두 그래프 모두 opset 13이며 입력과 출력 크기는 고정이다. 변환 시 Detect의 입력 크기 분기가 상수로 기록된다는 경고가 있다. 각 파일은 표에 지정된 크기로만 사용한다. 출력의 8개 채널은 입력 기준 중심 x·y, 폭·높이와 클래스별 점수 4개다.
- 두 그래프 각각 Conv 84, Sigmoid 78, Mul 96, Shape 9, Constant 66, Gather 9, Add 23, Div 10, Slice 18, Concat 19, MaxPool 3, Resize 2, Reshape 5, Split 1, Transpose 1, Softmax 1, Sub 2개다.
- 실제 PyTorch 순전파 중 각 Conv2d 출력 원소 수에 필터 한 개의 원소 수를 곱해 누적했다. MAC당 2 FLOP을 가정했다. 기존 추정 79.3 및 114.2 GFLOP보다 약 0.61 및 0.88 작다. 활성화, 덧셈, 메모리 전송 등의 비용은 제외했다. INT8 처리량 및 실제 FPS는 별도 측정이 필요하다.
- 학습 이미지 84장을 바이트 단위 SHA256으로 중복 제거 후 보정용으로 준비했다. 검증 이미지 26장 중 학습과 중복된 7장을 제외하고 남은 19장에서 순서대로 5장을 사용했다. export/dataset.json의 삽입 순서가 각 파일의 0부터 시작하는 번호에 대응한다. 원본 출처의 실제 도로·후방 차량 사진이며 배포 지역과 야간·기상별 대표성, 최종 정밀도는 검증하지 않았다.
- OpenCV BGR 디코딩 후 Ultralytics LetterBox(auto=False)로 종횡비를 보존하며 중앙 정렬하고 회색 114 패딩을 넣었다. export/calib_640 및 export/calib_768의 PNG는 이미 레터박스 처리했다. ONNX에는 RGB NCHW float32로 255로 나눈 값을 넣는다. 원본 추론은 모델의 일반 평가 경로로 수행했다. 각각 5장에 대해 xywh 최대 절대오차 0.05픽셀 미만 및 점수 0.001 미만 기준을 통과했다. 상세값은 export/640.json 및 export/768.json에 있다.

## 디코딩 분리 대안

원본의 세 가지 stride 8, 16, 32마다 회귀 64채널과 분류 4채널의 Conv 출력을 보존했다. export/raw_해상도.onnx에서 나온 6개 NCHW FP32 텐서를 이름 기준으로 export/decode_해상도.onnx에 전달한다. 각 경계의 이름과 크기 및 파일별 SHA256은 export/split_해상도.json에서 확인할 수 있다. 분리 전후 ONNX Runtime 비교에서 위 검증 이미지 5장 모두 두 해상도에서 최대 절대오차가 0이었다. 양자화된 출력 사용 시 실제 런타임의 레이아웃과 역양자화 여부를 먼저 확인해야 한다. 분리본은 원본 전체 그래프 컴파일이 어려울 때 사용할 수 있도록 별도 생성했다.

## 재실행

PowerShell에서 이 폴더로 이동해 아래 두 명령을 차례로 실행한다.

~~~powershell
./run.ps1
./split.ps1
~~~

Docker에서 Python 3.11, PyTorch 2.7.1+cpu, Ultralytics 8.3.27, ONNX 1.17.0, ONNX Runtime 1.20.1을 사용했다. 전체 버전은 export/requirements.txt에 기록했다. 가중치와 ZIP 해시를 검증한 후 외부 네트워크를 끊고 비루트 사용자, 읽기 전용 루트, 제한된 메모리로 실행했다. 검토한 모델 클래스만 허용하고 torch.load(weights_only=True)를 적용했다. 원본 후처리 파일은 참고용이며 실행하지 않았다.

초기에는 ONNX 내부의 기호형 중간 크기 때문에 MAC 집계가 실패했다. initial.stderr.log에 기록했다. 직접 관측한 PyTorch 출력 크기를 쓰도록 수정한 후 전체 변환과 분할 검증을 다시 실행해 각각 종료 코드 0을 확인했다. 실행 로그는 export.stdout.log, export.stderr.log, split.stdout.log, split.stderr.log에 있다.
