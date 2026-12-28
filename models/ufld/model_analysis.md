# UFLD v1 CULane ResNet18

[공식 소스](https://github.com/cfzd/Ultra-Fast-Lane-Detection/tree/353df107756b8c03c22c27201e33fc63d84ecfe6)의 configs/culane.py, model/model.py, demo.py를 대조했다. [공식 CULane 가중치](https://drive.google.com/file/d/1zXBRTw50WOzvUp6XKsi8Zrk3MUC3uFuq/view?usp=sharing)는 README 링크에서 다운로드했다. 별도 가중치 버전 태그는 없다.

|파일|바이트|SHA256|
|---|---:|---|
|culane_18.pth|178147972|7cb18e128fda9f7f6be36a338dd8e7a2a948ce2a03dad878f0e651409b4a5b51|
|result/ufld_v1_culane_resnet18.onnx|178080856|91a9c8364ffd2ec86cd0ca0f43552fbe4da1eb5880590e5da2130ca1525e6a77|

## 변환 및 검증

PowerShell에서 이 폴더의 ./run.ps1을 실행한다. 이미지 생성 후 네트워크가 차단된 Docker에서 읽기 전용 원본을 weights_only=True로 로드했다. 공식 데모의 use_aux=False를 적용했고 추론 파라미터 누락은 없다. 기동 환경은 Python 3.11, PyTorch 2.7.1+cpu, torchvision 0.22.1+cpu, ONNX 1.17.0, ONNX Runtime 1.21.1이다. 전체 패키지는 result/requirements.txt에 기록했다.

- 입력 images는 고정 1×3×288×800 FP32이다. PIL RGB를 패딩 없이 가로 800, 세로 288로 bilinear 리사이즈하고 255로 나눈 뒤 채널별 평균 (0.485, 0.456, 0.406)을 빼고 표준편차 (0.229, 0.224, 0.225)로 나눈다.
- 출력 logits는 고정 1×201×18×4 FP32이다. 가로 위치 200개와 배경 1개, 기준 행 18개, 차선 4개에 대한 14,472개 로짓을 보존했다. CPU에서 postprocess.py의 decode를 사용한다. 원본 데모처럼 좌표를 잘라내지 않으므로 영상 인덱싱 전 범위 확인이 필요하다.
- Opset 13, 파라미터 44,522,192개. 총 54개 노드는 Conv 21, Relu 18, MaxPool 1, Add 8, Constant 2, Reshape 2, Gemm 2로 구성된다.
- Conv와 Gemm의 가중치 원소 수에 출력 공간 크기를 곱해 합산한 결과는 8,361,824,256 MAC/장이다. 1 MAC을 2 FLOPs로 세면 16.724 GFLOPs/장, 초당 15장에 약 0.251 TFLOPs/s다. 이전 범위의 두 값은 이 계산에서 단위 차이로 설명된다. 바이어스, 활성화, 풀링 및 잔차 덧셈은 제외했다. INT8 NPU 성능은 측정하지 않았다.

ONNX checker 전체 검사와 CPU 추론을 통과했다. Udacity 공개 차선 예제 사진 14장에서 PyTorch 대비 최대 절대오차 1.00136×10⁻⁵, 평균 절대오차 5.68214×10⁻⁷이었다. 1,008개 위치의 Argmax 및 원본 해상도 복원 좌표가 일치했다. 상세 수치는 result/validation.json에 있다. roads.json에 원본 URL과 SHA256을 포함했다. 사진은 기능 확인 및 임시 보정용으로, 국내 도로에서의 정확도나 INT8 양자화 이후의 동등성은 별도 평가해야 한다. DXNN 관련 결과는 프로젝트 통합 보고서를 참조한다.
