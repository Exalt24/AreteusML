# QLoRA fine-tune, serving and evaluation of a small LLM

Full write-up of the run summarised in the main README.


The same Banking77 task, this time with a chat model that has to answer with one of the 77 intent names. [`llm/train_qlora.py`](../../llm/train_qlora.py) loads Qwen2.5-1.5B-Instruct in 4-bit NF4 with bitsandbytes and trains a LoRA adapter (rank 16 on the attention and MLP projections, 18,464,768 trainable parameters, 1.18% of the model) in a plain PyTorch loop, with the loss on the answer tokens only. [`llm/serve.py`](../../llm/serve.py) merges the adapter into the base model and serves it behind a FastAPI chat endpoint in the OpenAI request shape, with a small batcher that runs requests arriving together as one generate call. [`llm/evaluate.py`](../../llm/evaluate.py) sends the test split to that endpoint and scores it. Both models are scored on the same 1,963 test rows the ModernBERT run uses (stratified 70/15/15 split, seed 42), and an answer that is not one of the 77 names counts as wrong and is counted on its own line.

Run on 2026-12-19 on the local RTX 5070 Ti (16 GB):

| Model | Accuracy | F1 macro | Answers that are not an intent name | Requests per second | p50 / p95 latency |
|-------|----------|----------|-------------------------------------|---------------------|-------------------|
| Qwen2.5-1.5B-Instruct, base, same prompt | 42.1% | 41.6% | 226 of 1,963 | 29.8 | 0.485 s / 0.763 s |
| Same model, QLoRA adapter merged | **70.2%** | **71.0%** | 70 of 1,963 | 31.1 | 0.483 s / 0.729 s |

The training run used 1,000 randomly chosen rows of the 9,158 training rows, one epoch, 125 optimizer steps of 8 rows, and took 396 seconds with a peak of 6.5 GB of GPU memory; the logged training loss went from 0.62 at step 10 to 0.19 at step 120 ([`docs/llm/train_log.json`](train_log.json)). The full results with eight wrong answers each are in [`docs/llm/results-base.json`](results-base.json) and [`docs/llm/results-finetuned.json`](results-finetuned.json). The latency figures come from 16 client threads against a server that batches up to 16 requests, so they describe throughput under that load and not one request alone.

What this does and does not show:

- The adapter lifts accuracy from 42.1% to 70.2%, so the fine-tune is doing real work, but it is far below the 91.3% of ModernBERT-base above. That model trained on all 9,158 rows and this one on 1,000, so the two are not a like-for-like comparison and I make no claim about which approach is better.
- vLLM does not run on native Windows, so I did not use it. The serving here is Hugging Face Transformers with the FastAPI batcher, which is slower than vLLM; I have not run vLLM, SGLang or any other inference server for this repo.
- The base is 1.5B parameters. `--base` takes a larger model and the code path is the same, but I have only run the 1.5B one and did not try 7B.
- The adapter weights (74 MB) are not in the repo. `llm/Dockerfile` is the training image for a Blackwell card; I have not built it.

Repeat it (Python 3.12, `pip install torch transformers peft bitsandbytes accelerate pandas pyarrow scikit-learn fastapi uvicorn`; a CUDA 12.8 build of torch for an RTX 50 series card):

```
python -m llm.train_qlora --out out/adapter --limit 1000 --bs 4 --accum 2
python -m llm.serve --base Qwen/Qwen2.5-1.5B-Instruct --port 8000                            # base model
python -m llm.evaluate --url http://127.0.0.1:8000 --model base --out docs/llm/results-base.json
python -m llm.serve --base Qwen/Qwen2.5-1.5B-Instruct --adapter out/adapter --port 8000      # merged adapter
python -m llm.evaluate --url http://127.0.0.1:8000 --model finetuned --out docs/llm/results-finetuned.json
```

Seven tests in [`llm/tests/test_llm.py`](../../llm/tests/test_llm.py) cover the label mask (prompt tokens ignored, answer tokens kept), truncation, batch padding, the OpenAI-shaped response, batching that keeps each answer with its caller, and a failing batch that returns an error while the server keeps working. They load no model and need no GPU.

