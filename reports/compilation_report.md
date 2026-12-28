# DX-COM 컴파일 결과

각 이름은 실제 배포 파일에 연결된다. 시간은 dxcom 호출부터 프로세스 종료까지이며 동시 작업과 컨테이너 환경의 영향을 포함한다. 메모리는 DX-RT 3.3.0 parse_model의 기본 6중 버퍼 기준 추정치다.

|모델|종료|바이트|초|NPU/CPU 그룹|메모리 표시|보정 폴더 사진 수|CPU 비교 건수|최대 절대차|
|---|---:|---:|---:|---|---|---:|---:|---:|
|[meta_yolov8m_640](../dxnn/meta_yolov8m_640.dxnn)|0|54,772,241|381.359|1/1|244.21 MB (256,072,704 bytes)|84|5|0|
|[meta_yolov8m_768](../dxnn/meta_yolov8m_768.dxnn)|0|54,906,643|517.988|1/1|389.41 MB (408,325,824 bytes)|84|5|0|
|[ufld_v1_culane_resnet18](../dxnn/ufld_v1_culane_resnet18.dxnn)|0|89,742,647|20.872|1/1|73.62 MB (77,196,928 bytes)|14|14|0|
|[yolov9t_license_plate_384](../dxnn/yolov9t_license_plate_384.dxnn)|0|5,791,882|205.461|1/1|37.59 MB (39,414,528 bytes)|35|36|0|

네 파일 모두 Level 4 중 구조 확인과 CPU 부분 검증까지 통과했다. NPU 명령을 실행하지 않았으며 오차는 FP32 중간 텐서로 CPU 부분만 비교한 결과다. 실제 INT8 오차는 미측정이다.

각 로그 디렉터리에 실행 설정 사본과 stdout.log, stderr.log, run.json이 있다. NPU 연산은 DXNN 내부 시각화 그래프 기준이고 CPU 연산은 실제 내장 ONNX 기준이다. 컴파일러가 상수 접기와 연산 융합, 전처리 삽입 등을 수행하므로 원본 개수와 다를 수 있다.

## meta_yolov8m_640

- 원본 계보 models/meta_yolov8m/export/meta_yolov8m_640.onnx
- ONNX SHA256 888756eab0d2da34e2eafce37754107bb724102a855f702c9e489f20641b48cd
- DXNN SHA256 d5b14d81607f8d72b5bb8e9cef77edc733e8e372bf8d87c1d95a26b7ab72a76b
- [프로세스 기록](../logs/20261228_181937_640/run.json) · [텐서 및 내장 설정](../validation/meta_yolov8m_640.json) · [공식 파서](../validation/meta_yolov8m_640.txt) · [CPU 비교](../validation/meta_yolov8m_640.cpu.json)

~~~bash
dxcom -m onnx/meta_yolov8m_640.onnx -c configs/meta_yolov8m_640.json -o logs/20261228_181937_640
~~~

- cpu_0 연산 집계 Concat 6, Reshape 5, Split 2, Sigmoid 1, Transpose 1, Softmax 1, Conv 1, Add 4, Mul 4
- npu_0 연산 집계 Conv 91, SiLU 85, Add 12, Concat 13, MaxPool 3, Resize 2

## meta_yolov8m_768

- 원본 계보 models/meta_yolov8m/export/meta_yolov8m_768.onnx
- ONNX SHA256 9f1bb236fbe86278e5f50e8e9ab73fbc9dffe56481da89e011b17bd3aaaccab5
- DXNN SHA256 4d5fdb07bd65e22e11f29f9d02dc6d40b6d0a82e4659a0223f221923f61b4b95
- [프로세스 기록](../logs/20261228_182044_768_basic/run.json) · [텐서 및 내장 설정](../validation/meta_yolov8m_768.json) · [공식 파서](../validation/meta_yolov8m_768.txt) · [CPU 비교](../validation/meta_yolov8m_768.cpu.json)

~~~bash
dxcom -m onnx/meta_yolov8m_768_basic.onnx -c configs/meta_yolov8m_768_basic.json -o logs/20261228_182044_768_basic --opt_level 0
~~~

- cpu_0 연산 집계 Concat 6, Reshape 5, Split 2, Sigmoid 1, Transpose 1, Softmax 1, Conv 1, Add 4, Mul 4
- npu_0 연산 집계 Conv 91, SiLU 85, Add 12, Concat 13, MaxPool 3, Resize 2

## ufld_v1_culane_resnet18

- 원본 계보 models/ufld/result/ufld_v1_culane_resnet18.onnx
- ONNX SHA256 91a9c8364ffd2ec86cd0ca0f43552fbe4da1eb5880590e5da2130ca1525e6a77
- DXNN SHA256 7a0ed1b6b2093a301477ae99c5053ecd0ef82232f82e92d9f70625e74e797a64
- [프로세스 기록](../logs/20261228_182005_ufld/run.json) · [텐서 및 내장 설정](../validation/ufld_v1_culane_resnet18.json) · [공식 파서](../validation/ufld_v1_culane_resnet18.txt) · [CPU 비교](../validation/ufld_v1_culane_resnet18.cpu.json)

~~~bash
dxcom -m onnx/ufld_v1_culane_resnet18.onnx -c configs/ufld_v1_culane_resnet18.json -o logs/20261228_182005_ufld
~~~

- cpu_0 연산 집계 Reshape 1
- npu_0 연산 집계 Conv 21, Relu 18, MaxPool 1, Add 10, Reshape 1, MatMul 2

## yolov9t_license_plate_384

- 원본 계보 models/yolov9t/original.onnx
- ONNX SHA256 888397b96d761c89db40bc9c305838e8652660f5e282c2cadebbe8d2951a77a8
- DXNN SHA256 85906fbc661fce307e48e905553ffc520200ee94b9e1743190461591eccedd49
- [프로세스 기록](../logs/20261228_181556_original/run.json) · [텐서 및 내장 설정](../validation/yolov9t_license_plate_384.json) · [공식 파서](../validation/yolov9t_license_plate_384.txt) · [CPU 비교](../validation/yolov9t_license_plate_384.cpu.json)

~~~bash
dxcom -m onnx/yolov9t_license_plate_384_original.onnx -c configs/yolov9t_license_plate_384_original.json -o logs/20261228_181556_original
~~~

- cpu_0 연산 집계 Concat 8, Reshape 10, Split 2, Sigmoid 1, Transpose 4, Softmax 1, Conv 1, Add 6, Mul 6, Gather 10, ReduceMax 1, ArgMax 1, Cast 3, MatMul 1, NonMaxSuppression 1, Unsqueeze 1
- npu_0 연산 집계 Conv 195, SiLU 187, Concat 26, AveragePool 5, Add 44, MaxPool 3, Resize 2
