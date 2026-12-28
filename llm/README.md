# Small LLM experiments on Banking77

The same 77 intent task, done with a small instruct model: fine-tune it, serve it, score it. Commands and results are in [docs/llm/README.md](../docs/llm/README.md); the further runs are in [docs/llm/more-runs.md](../docs/llm/more-runs.md).

| Step | Scripts |
|---|---|
| Data | `data.py` (chat examples), `synth.py` (synthetic rows from a teacher model), `prefs.py` (preference pairs from the model's own mistakes) |
| Train | `train_qlora.py`, `train_unsloth.py` (the same run through Unsloth), `train_ddp.py` (several GPUs), `train_dpo.py` |
| Serve | `merge.py` (fold the adapter into the base model), `serve.py` (OpenAI-style chat endpoint) |
| Score | `evaluate.py` (over HTTP), `score_direct.py` (in process), `eval_vllm.py` (vLLM offline), `multigpu_compare.py` (one GPU against two) |
| Other | `moe_stats.py` (mixture of experts parameter counts), `receipts.py` (field extraction from receipt images) |

`Dockerfile` is the training image and `tests/` covers the code.
