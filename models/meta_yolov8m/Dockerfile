FROM python:3.11-slim-bookworm
ENV OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2 YOLO_CONFIG_DIR=/tmp/Ultralytics MPLCONFIGDIR=/tmp/matplotlib HOME=/tmp
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir torch==2.7.1+cpu torchvision==0.22.1+cpu --index-url https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir ultralytics==8.3.27 numpy==1.26.4 opencv-python==4.11.0.86 onnx==1.17.0 onnxruntime==1.20.1
