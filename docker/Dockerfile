FROM ubuntu:22.04
ENV DEBIAN_FRONTEND=noninteractive PIP_DISABLE_PIP_VERSION_CHECK=1 OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=2
RUN apt-get update -qq && apt-get install -y --no-install-recommends python3-pip libgl1 libglib2.0-0 libgomp1 ca-certificates curl
RUN pip install -U pip && pip install torch==2.7.1+cpu torchvision==0.22.1+cpu --extra-index-url https://download.pytorch.org/whl/cpu
COPY *.whl /tmp/
RUN pip install /tmp/*.whl setuptools==80.9.0 pyyaml onnx==1.18.0 numpy==1.26.4 opencv-python==4.11.0.86
WORKDIR /p

