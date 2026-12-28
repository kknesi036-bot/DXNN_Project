# 호환성 및 교육키트 배포

[AllSuite 2.3.0](https://github.com/DEEPX-AI/dx-all-suite/blob/v2.3.0/RELEASE_NOTES.md)의 DX-COM 2.3.0과 DX-RT 3.3.0을 기준으로 했다. wheel 및 dxcom --version은 2.3.0, 생성 파일의 내부 버전 문자열은 2.3.0-rc.6이다. DXNN v8, M1A_4K 대상이다. x86-64 호스트에서 [공식 DX-RT 3.3.0](https://github.com/DEEPX-AI/dx_rt/tree/cef43f9a69a8df650ad9119b107df13cd3903836)을 소스로 빌드해 parse_model -v로 검사했다. 최종 파서는 USE_ORT=ON 및 ONNX Runtime 1.20.1을 사용한다. 파일 구조와 CPU 그래프를 읽을 수 있어도 ARM64에서의 구동과 성능은 별도 확인해야 한다.

## 실기에서 주의할 점

- **CPU 후처리 활성화가 필요하다.** DX-RT가 ONNX Runtime을 지원하도록 빌드돼 있어야 한다. run_model은 --use-ort를 생략하면 기본적으로 NPU 부분만 실행한다. Meta의 디코딩, UFLD의 최종 Reshape, 번호판 NMS는 CPU에 할당된다.
- DXNN의 논리 입력은 배치 1, RGB 순서의 UINT8 NHWC이다. Meta는 해당 정사각형으로 레터박스, 번호판은 384 정사각형으로 레터박스, UFLD는 800×288로 직접 리사이즈한다. 255 나눗셈과 UFLD의 평균·표준편차 보정은 이미 컴파일된 그래프에 포함된다. ONNX 전처리처럼 한 번 더 나누지 않는다.
- 번호판 출력은 N×7이다. 파서의 28바이트는 한 행의 크기다. [DX-RT 3.3.0 CPU 코드](https://github.com/DEEPX-AI/dx_rt/blob/cef43f9a69a8df650ad9119b107df13cd3903836/lib/cpu_handle.cpp#L526-L589)는 가변 출력을 ORT가 할당하게 하고 실행 후 텐서 크기를 갱신한다. 직접 버퍼를 28바이트로 고정하지 말고 검출 0개 및 여러 개를 모두 시험한다. 기본 번호판 DXNN에는 NMS가 포함되므로 재적용하지 않는다.
- Meta는 출력 좌표 복원과 NMS, 차량·등화 연결이 별도로 필요하다. UFLD 차선 좌표 복원은 models/ufld/postprocess.py를 참조한다. 검증 사진과 보정 자료는 국내 실사용 정확도의 근거가 아니다.

## 복사 및 확인

교육키트에 DX-RT 3.3.0과 ORT 지원, 드라이버 2.4.1 및 펌웨어 2.5.6의 실제 설치 여부를 먼저 확인한다. 버전 변경은 자동으로 수행하지 않는다. 배포용 압축 파일을 USB 또는 내부망으로 옮긴 뒤 아래 명령을 실행한다. 실제 키트 접속이나 업로드는 수행하지 않았다.

~~~bash
tar -xzf DXM1-kit.tar.gz
dxrt-cli -s
dxrt-cli -i
(cd dxnn && sha256sum -c SHA256SUMS)
for m in dxnn/*.dxnn; do
  parse_model -m "$m" -v || break
  run_model -m "$m" --use-ort --single -l 1 -v || break
  run_model -m "$m" --use-ort --profiler -l 100 || break
done
python3 scripts/kit_test.py
~~~

[CLI](https://github.com/DEEPX-AI/dx_rt/blob/v3.3.0/cli/run_model.cpp)의 속도 시험과 실제 사진 출력 비교는 다르다. Python 시험에는 dx_engine 및 NumPy가 필요하다. validation의 모델별 .rgb 한 장을 읽고 kit_results에 출력 배열을 저장한다. .fp32.npy는 같은 입력의 원본 ONNX 기준이다. 번호판은 NMS로 개수가 바뀔 수 있어 상위 검출을 출력한다. 좌표·신뢰도 및 IoU를 비교한다. Python 및 CLI 실기 명령은 이 PC에서 NPU로 실행하지 않았다.

## 검증 범위

DX-COM 2.3.0의 공개 Python 인터페이스에서 compile과 version만 확인했고 CLI에 독립 실행형 M1 시뮬레이션은 없었다. DXNN 헤더와 구간 범위, 가중치와 명령 존재, 그래프 연결, 실행 기록 및 해시를 대조했다. 각 DXNN의 CPU ONNX를 추출해 실제 사진에서 얻은 원본 모델의 FP32 중간 텐서를 입력했다. 이 결과로 NPU 내부의 INT8 연산, NPU에서 CPU로 전송되는 버퍼의 레이아웃, 정확도 저하, 지연 시간 또는 발열을 검증할 수는 없다.

## 보정 기록 해석

JSON에 지정한 보정 사진 수는 640과 768 각 84장, UFLD 14장, 번호판 35장이다. DX-COM의 진행 표시 분모와 DXNN 내부 compile_config.calibration_num은 100으로 기록됐다. 이 숫자를 실제 독립 표본 100장으로 보지 않았다. 내부 dataset_path 및 is_dummy_loader=false를 확인했다. 진행률은 중간 출력이 생략될 수 있으며 SDK가 실제 사용한 각 사진의 목록까지 노출하지 않는다. 보정은 실제 사진을 사용한 기능 검증용이고 EMA 방식을 사용했다.

## 컴파일 옵션

Meta 640, UFLD 및 번호판은 기본값인 최적화 레벨 1을 사용했다. Meta 768은 별도 컨테이너에서 빠른 기본 최적화 레벨 0으로 검증했다. 따라서 두 해상도의 컴파일 시간 또는 키트에서 측정할 지연 시간을 해상도만의 차이로 해석하지 않는다. [DX-COM 옵션](https://github.com/DEEPX-AI/dx-compiler/blob/v2.3.0/source/docs/02_06_Execution_of_DX-COM.md)에 따르면 레벨 0은 추론 지연이 더 길 수 있다. 최종 속도 비교 전 두 모델의 최적화 레벨을 맞춘다.
