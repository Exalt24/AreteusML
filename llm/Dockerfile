# Training image for the QLoRA run. Python 3.12 and CUDA 12.8 so a Blackwell card (RTX 50 series) works.
FROM pytorch/pytorch:2.8.0-cuda12.8-cudnn9-devel

RUN pip install --no-cache-dir \
    "transformers>=4.51,<5" "peft>=0.15" "bitsandbytes>=0.46" "accelerate>=1.5" \
    pandas pyarrow scikit-learn

WORKDIR /work
ENV HF_HOME=/hf PYTHONUNBUFFERED=1
