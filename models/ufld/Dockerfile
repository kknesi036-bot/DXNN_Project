FROM python:3.11-slim-bookworm
ENV OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.7.1+cpu torchvision==0.22.1+cpu
RUN pip install --no-cache-dir numpy==1.26.4 onnx==1.17.0 onnxruntime==1.21.1
