# GPU benchmark image. Build from the repo root:
#   docker build -f runpod/Dockerfile -t <registry-user>/areteusml-gpu-bench .
# Run it on any NVIDIA machine with the container toolkit:
#   docker run --rm --gpus all -p 8000:8000 <registry-user>/areteusml-gpu-bench
# Or push it and deploy it as a RunPod pod with port 8000/http exposed: the pod
# writes status.json and result.json to /out and serves them on port 8000, the
# same files run_gpu_inference.py reads back from a pod it creates itself.
FROM runpod/pytorch:2.8.0-py3.11-cuda12.8.1-cudnn-devel-ubuntu22.04

RUN pip install --no-cache-dir transformers pandas pyarrow scikit-learn loguru pandera

WORKDIR /workspace/AreteusML
COPY ml ./ml
COPY runpod/pod_benchmark.py ./runpod/pod_benchmark.py

ENV BENCH_OUT=/out BENCH_REPO=/workspace/AreteusML
EXPOSE 8000

CMD ["bash", "-c", "mkdir -p /out && (python -m http.server 8000 --directory /out &) && python runpod/pod_benchmark.py; sleep infinity"]
