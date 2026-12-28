# QLoRA fine-tune, serving and evaluation of a small LLM

Full write-up of the run summarised in the main README. Preference optimisation (DPO), SGLang, TensorRT-LLM, fp8 weights, distillation on synthetic data, a mixture of experts model and a vision language model on receipts are in [`more-runs.md`](more-runs.md).


The same Banking77 task, this time with a chat model that has to answer with one of the 77 intent names. `llm/train_qlora.py` loads Qwen2.5-1.5B-Instruct in 4-bit NF4 with bitsandbytes and trains a LoRA adapter (rank 16 on the attention and MLP projections, 18,464,768 trainable parameters, 1.18% of the model) in a plain PyTorch loop, with the loss on the answer tokens only. `llm/serve.py` merges the adapter into the base model and serves it behind a FastAPI chat endpoint in the OpenAI request shape, with a small batcher that runs requests arriving together as one generate call. `llm/evaluate.py` sends the test split to that endpoint and scores it. Both models are scored on the same 1,963 test rows (a stratified 70/15/15 split of all 13,083 messages, seed 42), and an answer that is not one of the 77 names counts as wrong and is counted on its own line.

Run on 2026-12-19 on the local RTX 5070 Ti (16 GB):

| Model | Accuracy | F1 macro | Answers that are not an intent name | Requests per second | p50 / p95 latency |
|-------|----------|----------|-------------------------------------|---------------------|-------------------|
| Qwen2.5-1.5B-Instruct, base, same prompt | 42.1% | 41.6% | 226 of 1,963 | 29.8 | 0.485 s / 0.763 s |
| Same model, QLoRA adapter merged | **70.2%** | **71.0%** | 70 of 1,963 | 31.1 | 0.483 s / 0.729 s |
| Same merged model on vLLM in Docker (32 client threads) | 70.0% | 70.9% | 70 of 1,963 | 328.4 | 0.095 s / 0.136 s |
| Adapter trained with Unsloth (same rows and loop), merged, Transformers | 71.7% | 72.2% | 34 of 1,963 | 33.0 | 0.469 s / 0.699 s |

The training run used 1,000 randomly chosen rows of the 9,158 training rows, one epoch, 125 optimizer steps of 8 rows, and took 396 seconds with a peak of 6.5 GB of GPU memory; the logged training loss went from 0.62 at step 10 to 0.19 at step 120 ([`train_log.json`](train_log.json)). The full results with eight wrong answers each are in [`results-base.json`](results-base.json) and [`results-finetuned.json`](results-finetuned.json). The latency figures come from 16 client threads against a server that batches up to 16 requests, so they describe throughput under that load and not one request alone.

What this does and does not show:

- The adapter lifts accuracy from 42.1% to 70.2%, so the fine-tune is doing real work, but it is far below ModernBERT-base on this task. That model trains on 8,502 messages and is scored on the official test set, and this one trains on 1,000, so the two are not a like-for-like comparison and I make no claim about which approach is better.
- vLLM does not run on native Windows, so the vLLM row comes from the official `vllm/vllm-openai` Docker image (GPU passed through Docker Desktop) with the merged model from `llm/merge.py` mounted read-only, served with `--dtype bfloat16 --max-model-len 2048 --gpu-memory-utilization 0.6`; the server loaded the 2.97 GiB model in about 19 seconds. It handled the 1,963 requests in 6.0 seconds against 63.2 for the Transformers server, about ten times the throughput, though the client used 32 threads there and 16 for the Transformers server, so read the ratio as rough. Its accuracy is 0.15 points under the Transformers run (3 rows of 1,963), which is the kind of difference two bf16 implementations produce; I did not chase it. SGLang and TensorRT-LLM runs, and a vLLM rerun that traces the 70 answers that are not an intent name to the model's repetition penalty setting, are in [`more-runs.md`](more-runs.md).
- `llm/train_unsloth.py` repeats the training with Unsloth (version 2026.12.11, installed on Windows with `triton-windows`) loading the 4-bit model and attaching the same rank 16 adapter, with the same 1,000 rows, the same loss mask and the same loop. It finished the 125 steps in 67 seconds at a peak of 5.1 GB, against 396 seconds and 6.5 GB for `train_qlora.py`, but the first run shared the GPU with other jobs on this machine, so I do not quote that as a speed-up. Its adapter scored 71.7% against 70.2% for the first adapter; the two runs differ in dropout (Unsloth's fast path wants none) and in kernels, one run of each, so I read the 1.5 points as noise and not as a win for either. Not tried: Axolotl.
- The base is 1.5B parameters. `--base` takes a larger model and the code path is the same, but I have only run the 1.5B one and did not try 7B.
- The adapter weights (74 MB) are not in the repo. `llm/Dockerfile` is the training image for a Blackwell card; I have not built it.

Repeat it (Python 3.12, `pip install torch "transformers==4.57.6" "peft<1" bitsandbytes accelerate pandas pyarrow scikit-learn fastapi uvicorn`, with the transformers version these runs used; a CUDA 12.8 build of torch for an RTX 50 series card):

```
python -m llm.train_qlora --out out/adapter --limit 1000 --bs 4 --accum 2
python -m llm.serve --base Qwen/Qwen2.5-1.5B-Instruct --port 8000                            # base model
python -m llm.evaluate --url http://127.0.0.1:8000 --model base --out docs/llm/results-base.json
python -m llm.serve --base Qwen/Qwen2.5-1.5B-Instruct --adapter out/adapter --port 8000      # merged adapter
python -m llm.evaluate --url http://127.0.0.1:8000 --model finetuned --out docs/llm/results-finetuned.json

# vLLM instead of the Transformers server: merge the adapter, then serve the merged folder in Docker
python -m llm.merge --base Qwen/Qwen2.5-1.5B-Instruct --adapter out/adapter --out out/merged
docker run -d --name vllm --gpus all -p 127.0.0.1:8013:8000 -v ./out/merged:/model:ro vllm/vllm-openai:latest --model /model --served-model-name finetuned-vllm --dtype bfloat16 --max-model-len 2048 --gpu-memory-utilization 0.6
python -m llm.evaluate --url http://127.0.0.1:8013 --model finetuned-vllm --out docs/llm/results-finetuned-vllm.json --workers 32
```

Seven tests in `llm/tests/test_llm.py` cover the label mask (prompt tokens ignored, answer tokens kept), truncation, batch padding, the OpenAI-shaped response, batching that keeps each answer with its caller, and a failing batch that returns an error while the server keeps working. Eleven more in `llm/tests/test_llm_extras.py` cover the preference pairs and the held-out row selection, the DPO loss and pair encoding, the teacher reply parser, the synthetic row reader, the receipt scorer, the lenient intent matcher and the direct scorer, and `llm/tests/test_ddp.py` covers the two-GPU training helpers. They load no model and need no GPU.

