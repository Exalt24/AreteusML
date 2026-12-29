# More LLM runs: DPO, SGLang, TensorRT-LLM, distillation, a mixture of experts, receipts and two GPUs

Seven more runs on top of the QLoRA fine-tune in [README.md](README.md), all on 2026-12-19 on the same local RTX 5070 Ti (16 GB, Windows with Docker Desktop). The text classification rows are scored by `llm/evaluate.py` on the same 1,963 Banking77 test rows (stratified 70/15/15 split, seed 42) with the same prompt, unless a section says otherwise: receipts are a different task, the teacher was scored on 300 rows and two OLMoE rows on 500. An answer that is not one of the 77 intent names counts as wrong and is counted on its own. Each section has the table row, the exact commands and the limits. Two additions are dated 2026-12-28: the DPO control row, and the two-GPU run in section 6, which used a rented machine and its own scoring script. The synthetic against real comparison in section 3 is dated 2026-12-29. One run of each, so a gap of a point or two between rows is inside what a rerun can move.

| Run | Model | Accuracy | F1 macro | Not an intent name | Requests per second |
|-----|-------|----------|----------|--------------------|---------------------|
| Reference | Qwen2.5-1.5B-Instruct, base | 42.1% | 41.6% | 226 | 29.8 |
| Reference | Same, QLoRA adapter merged | 70.2% | 71.0% | 70 | 31.1 |
| DPO, plain | Base plus DPO adapter | 5.9% | 6.5% | 1,711 | 16.9 |
| DPO with a likelihood term | Base plus adapter | 62.5% | 60.3% | 27 | 29.4 |
| DPO with a likelihood term | Tuned model plus adapter | 67.6% | 66.2% | 3 | 28.4 |
| Control: likelihood term only, no DPO (2026-12-28) | Base plus adapter | 62.9% | 61.5% | 46 | not measured |
| SGLang, bf16 | Merged model, second run | 71.1% | 71.0% | 9 | 206.7 |
| SGLang, fp8 weights | Merged model, second run | 71.0% | 70.9% | 9 | 197.6 |
| TensorRT-LLM, PyTorch backend | Merged model, second run | 70.9% | 70.7% | 8 | 286.8 |
| vLLM 0.35.0, same session | Merged model, second run | 70.2% | 71.1% | 71 | 346.7 |
| vLLM 0.35.0 without the model's generation config | Merged model, second run | 70.9% | 70.9% | 8 | 337.4 |
| Distillation, student 0.5B | Trained on 2,302 synthetic rows only | 52.5% | 52.1% | 41 | 58.0 |
| Student control | Same 0.5B, 1,000 real rows | 57.9% | 56.3% | 45 | 54.8 |
| Student base | Qwen2.5-0.5B-Instruct, no training | 19.3% | 19.9% | 857 | 61.8 |
| Teacher | Qwen3 14B through Ollama, zero shot, 300 rows | 64.7% | not computed | 3 | not measured |
| Mixture of experts | OLMoE-1B-7B-Instruct, 4-bit, zero shot | 1.6% | 1.9% | 1,794 | 1.7 |
| Mixture of experts | Same, 10 worked examples, 500 rows | 42.4% | 39.0% | 67 | 2.9 |

The Transformers rows use 16 client threads, the SGLang, TensorRT-LLM and vLLM rows 32, as in the first write-up, so throughput is comparable inside each group and only roughly across them.

## 1. Preference optimisation (DPO)

`llm/prefs.py` runs a model over 4,000 training rows (never the 1,000 the QLoRA run used, never validation or test rows) and turns every wrong answer into a pair: chosen is the gold intent name, rejected is what the model said, kept as it came out. The base model was right on 42.4% of those rows and gave 2,303 pairs; the tuned model was right on 70.3% and gave 1,188. [`train_dpo.py`](../../llm/train_dpo.py) trains a rank 16 LoRA adapter on 1,000 pairs in a plain PyTorch loop: the policy is the model with the adapter on, the reference is the same weights with the adapter switched off, beta 0.1, learning rate 5e-5, 125 steps of 8 pairs, 219 seconds and 4.2 GB of GPU memory ([`train_log_dpo_base.json`](train_log_dpo_base.json), [`train_log_dpo_tuned.json`](train_log_dpo_tuned.json)). The pairs are in [`preferences-base-model-errors.jsonl`](preferences-base-model-errors.jsonl) and [`preferences-tuned-model-errors.jsonl`](preferences-tuned-model-errors.jsonl).

- Plain DPO broke the model: 5.9% accuracy, and 1,711 of 1,963 answers were not an intent name ([`results-dpo-base-plain.json`](results-dpo-base-plain.json)). The model names a label and then keeps writing more labels, and in most of the saved failures the first label is already wrong. My reading of the run-on is that DPO lowers the probability of the rejected sequence, the end token after a wrong label is part of that sequence, and so the model stopped stopping. The model's own repetition penalty of 1.1 also covers tokens in the prompt, where the end token appears, which may add to it. The next point tests both. Training had reported a clean loss (0.14 at step 120) and 97.5% of pairs preferred over the reference, which is why the held-out score is the number to read ([`train_log_dpo_plain.json`](train_log_dpo_plain.json)).
- Tested on 2026-12-29: plain DPO again, with the end token left out of both answers' log probabilities (`--skip-end-token`, [`train_log_dpo_plain_skip_end.json`](train_log_dpo_plain_skip_end.json)). Set against plain DPO retrained the same day with the same code (10.2%, 1,349 invalid with the penalty; 12.7% and 1,169 without), it scored 15.8% with 379 invalid with the penalty and 17.1% with 179 without ([`results-penalty-full.json`](results-penalty-full.json)). So the end token in the loss explains most of the unreadable answers and only a little of the lost accuracy. The penalty accounts for a smaller share of both.
- Two separate things went wrong, measured by [`end_token.py`](../../llm/end_token.py) on 500 test rows for the stop and 200 for the names ([`results-end-token.json`](results-end-token.json)). The first is the stop signal: right after the correct name the untrained model ends its answer with probability 99.7%, after plain DPO 31%, with the end token left out of the loss 99.0%, and with the likelihood term 99.9%. The second is the names themselves. Scoring all 77 names and taking the likeliest, with nothing generated, the untrained model is right on 49% of rows, plain DPO on 22.5%, plain DPO without the end token on 20% and DPO with the term on 63.5%. The mean log probability of the right name fell from -3.6 to -10.2 under plain DPO. So leaving the end token out stops the run-on and does nothing for the choice of name, while the likelihood term holds both.
- Adding the length-normalised log likelihood of the chosen answer to the loss (`--sft-alpha 1.0`, the RPO loss) fixed that: the base model went from 42.1% to 62.5% with 27 invalid answers.
- The control answers whether DPO itself did anything. The same loop with the preference loss switched off (`--no-dpo`) trains only on the right answers, with the same pairs, steps and settings. It scored 62.9%, level with the 62.5% of DPO plus the term, so on this task the gain came from the right answers and not from the preference loss ([`results-dpo-control-supervised-only.json`](results-dpo-control-supervised-only.json), [`train_log_dpo_control_supervised-only.json`](train_log_dpo_control_supervised-only.json)). Both arms were then scored the same way, with the server's generator called directly in batches of 16 and not over HTTP: DPO plus the term, retrained for this check, scored 61.8% with 26 invalid answers ([`results-dpo-control-dpo-plus-term.json`](results-dpo-control-dpo-plus-term.json)), and the control 62.9% with 46. A gap of one point is inside what a rerun can move. [`score_direct.py`](../../llm/score_direct.py) does that scoring.
- On top of the already tuned model the same recipe gave 67.6%, below the 70.2% it started from, though invalid answers fell from 70 to 3. I did not tune beta, the learning rate or the pair count, so I read this as "preference pairs from the model's own mistakes did not beat more supervised data here" and nothing wider.

```
python -m llm.prefs --base Qwen/Qwen2.5-1.5B-Instruct --out out/prefs-base.jsonl --rows 4000
python -m llm.train_dpo --base Qwen/Qwen2.5-1.5B-Instruct --prefs out/prefs-base.jsonl --out out/dpo-base            # add --sft-alpha 0 for plain DPO
python -m llm.serve --base Qwen/Qwen2.5-1.5B-Instruct --adapter out/dpo-base --port 8000
python -m llm.evaluate --url http://127.0.0.1:8000 --model dpo-base --out docs/llm/results-dpo-base.json --workers 16

# the same on the tuned model (out/merged comes from llm.merge)
python -m llm.prefs --base out/merged --out out/prefs-tuned.jsonl --rows 4000
python -m llm.train_dpo --base out/merged --prefs out/prefs-tuned.jsonl --out out/dpo-tuned
python -m llm.serve --base out/merged --adapter out/dpo-tuned --port 8000
python -m llm.evaluate --url http://127.0.0.1:8000 --model dpo-tuned --out docs/llm/results-dpo-tuned.json --workers 16

# the control, scored in this process and not over HTTP
python -m llm.train_dpo --base Qwen/Qwen2.5-1.5B-Instruct --prefs out/prefs-base.jsonl --out out/dpo-control --no-dpo
python -m llm.score_direct --base Qwen/Qwen2.5-1.5B-Instruct --adapter out/dpo-control --name dpo-control-supervised-only --out docs/llm/results-dpo-control-supervised-only.json

# where plain DPO breaks: the end token left out of the loss, then the stop probability and all 77 names scored
python -m llm.train_dpo --base Qwen/Qwen2.5-1.5B-Instruct --prefs out/prefs-base.jsonl --out out/penalty/dpo-plain-skip-end --sft-alpha 0 --skip-end-token
python -m llm.end_token --base Qwen/Qwen2.5-1.5B-Instruct --model base= --model plain=out/penalty/dpo-plain --model skip=out/penalty/dpo-plain-skip-end --model term=out/penalty/dpo-term --rows 500 --rank-rows 200 --out docs/llm/results-end-token.json
```

Limits: one run per setting, 1,000 pairs, no reward model and no online sampling, so this is offline DPO and not an RL loop. The plain DPO row came from the loop before the likelihood term was added, which is the same loop with `--sft-alpha 0`.

## 2. SGLang, fp8 weights and TensorRT-LLM

The merged tuned model from `llm.merge` served from official Docker images on the same GPU (SGLang, TensorRT-LLM, and vLLM again so all three ran in one session), each scored twice on the same server. The second run on each server was the faster one, which I read as warm-up (graph capture and kernel compilation on the first requests); the second run is the one in the summary table and both are kept in this folder.

| Server | Run | Accuracy | Requests per second | p50 / p95 latency | Weights in GPU memory |
|--------|-----|----------|---------------------|-------------------|-----------------------|
| SGLang bf16 | first | 70.8% | 131.1 | 0.153 s / 0.282 s | 3.03 GB |
| SGLang bf16 | second | 71.1% | 206.7 | 0.151 s / 0.256 s | |
| SGLang fp8 | first | 70.4% | 125.0 | 0.166 s / 0.292 s | 1.76 GB |
| SGLang fp8 | second | 71.0% | 197.6 | 0.157 s / 0.265 s | |
| TensorRT-LLM | first | 71.0% | 173.1 | 0.140 s / 0.535 s | |
| TensorRT-LLM | second | 70.9% | 286.8 | 0.105 s / 0.174 s | |
| vLLM 0.35.0 | first | 70.1% | 331.0 | 0.094 s / 0.133 s | 2.97 GB |
| vLLM 0.35.0 | second | 70.2% | 346.7 | 0.090 s / 0.130 s | |
| vLLM 0.35.0, `--generation-config vllm` | first | 71.1% | 334.3 | 0.093 s / 0.135 s | |
| vLLM 0.35.0, `--generation-config vllm` | second | 70.9% | 337.4 | 0.091 s / 0.138 s | |

The files are `results-finetuned-sglang.json`, `results-finetuned-sglang-run2.json`, `results-finetuned-sglang-fp8.json`, `results-finetuned-sglang-fp8-run2.json`, `results-finetuned-trtllm.json`, `results-finetuned-trtllm-run2.json`, `results-finetuned-vllm-session2-run1.json`, `results-finetuned-vllm-session2-run2.json` and the two `results-finetuned-vllm-no-generation-config-run*.json`; start-up logs are in [`logs/`](logs/).

- SGLang is `lmsysorg/sglang:latest` (60 GB), FlashInfer attention, started with `--dtype bfloat16 --context-length 2048 --mem-fraction-static 0.6`. It ran on the Blackwell card without changes.
- The quantisation comparison is SGLang's own `--quantization fp8` flag on the same merged model, which stores the weights in 8 bits at load time. The weights take 1.76 GB against 3.03 GB and accuracy moved by 0.1 points, inside run to run noise. Speed did not improve (197.6 against 206.7 requests per second) because a 1.5B model on a 16 GB card is not limited by weight memory at this load. I did not compare AWQ or GPTQ.
- TensorRT-LLM is NVIDIA's `nvcr.io/nvidia/tensorrt-llm/release:1.3.0rc29` (54 GB) running `trtllm-serve /model --backend pytorch`. That is the PyTorch backend of TensorRT-LLM 1.3, which compiled its FlashInfer sampling kernels for the card on first start (about two minutes in the log). I did not build a separate TensorRT engine with `trtllm-build`, so this row is TensorRT-LLM's runtime and not an ahead-of-time engine. It ran on the RTX 5070 Ti and answered all 1,963 requests.
- vLLM, run again in the same session as the others, was the fastest: 346.7 requests per second against 286.8 for TensorRT-LLM and 206.7 for SGLang, so on this card and this short classification load the order is vLLM, TensorRT-LLM, SGLang. The first vLLM write-up (328.4) agrees with it.
- The count of answers that are not an intent name was 70 on vLLM and on the Transformers server but 7 to 9 on SGLang and TensorRT-LLM. The merged model's `generation_config.json` carries `repetition_penalty` 1.1, which vLLM and Hugging Face apply on their own and, going by the counts, the other two did not; label names appear in the prompt, so a repetition penalty pushes the model off them. Starting vLLM with `--generation-config vllm` (ignore the model's file) gave 70.9% with 8 invalid answers at 337.4 requests per second. So the 70.2% and 70.0% rows elsewhere in these docs include that penalty, and so does every Transformers row (base, tuned, DPO, students). It does not cost every model the same. On 400 of the test rows, turning it off moved the untrained 1.5B model from 43.0% to 44.3% and the untrained 0.5B model from 20.0% to 24.5% (`results-penalty-400-*.json`), while the tuned model moved 0.7 points on vLLM. So the untrained rows are held down more than the tuned ones, and the gains over them would be somewhat smaller without the penalty. The rerun on all 1,963 rows is below.

Dated 2026-12-29, [`penalty.py`](../../llm/penalty.py): each Transformers model scored twice in one process, with its own penalty and with it off ([`results-penalty-full.json`](results-penalty-full.json)). Adapters that were no longer on disk were trained again with the same settings, so the DPO rows are new trainings.

| Model | With the penalty | Without | Invalid answers, with and without |
|-------|------------------|---------|-----------------------------------|
| 1.5B, no training | 42.3% | 44.1% | 226 and 83 |
| 1.5B base, plain DPO | 10.2% | 12.7% | 1349 and 1169 |
| 1.5B base, DPO plus the likelihood term | 62.0% | 62.4% | 30 and 6 |
| 1.5B base, right answers only | 62.9% | 63.6% | 49 and 7 |
| 0.5B, no training | 19.3% | 23.7% | 868 and 361 |
| 0.5B, every synthetic row | 52.9% | 53.2% | 37 and 14 |
| 0.5B, 1,000 real rows | 58.3% | 58.7% | 45 and 19 |
| 0.5B, 1,000 synthetic rows | 45.6% | 46.2% | 77 and 28 |
| 0.5B, synthetic plus 2 real per intent | 56.2% | 56.6% | 43 and 16 |
| 0.5B, filtered synthetic rows | 51.1% | 51.8% | 123 and 52 |
| 0.5B, filtered plus 2 real per intent | 54.7% | 55.5% | 139 and 75 |
| 0.5B, 2 real rows per intent only | 53.6% | 54.3% | 113 and 68 |
| 1.5B, QLoRA | 69.9% | 70.7% | 61 and 7 |
| 1.5B tuned, DPO plus the likelihood term | 68.6% | 68.6% | 2 and 1 |
| 1.5B base, plain DPO with the end token left out | 15.8% | 17.1% | 379 and 179 |
| 0.5B, 1,000 rows written from examples | 47.7% | 48.5% | 119 and 62 |
| 0.5B, every row written from examples | 61.1% | 61.2% | 41 and 31 |

The untrained models are held down the most, by 1.8 points (1.5B) and 4.4 (0.5B). Every working trained model moves by less than a point, so the gains over the untrained rows are about that much smaller than the tables say. Plain DPO moves 2.5 points and stays broken either way. Its retrained adapter scored 10.2% against the 5.9% in section 1, a wider gap than the other repeats.

The QLoRA adapter trained again for this check was also merged and served on vLLM 0.35.0 with its penalty on: 69.7% on the 1,963 rows with 64 answers that are not an intent name, against 70.0% and 70 for the first adapter ([`results-finetuned-vllm-rerun.json`](results-finetuned-vllm-rerun.json), [server log](logs/vllm-0.35.0-rerun.log)).

```
docker run --rm --name sglang --gpus all --ipc=host -p 127.0.0.1:8031:30000 -v ./out/merged:/model:ro lmsysorg/sglang:latest python3 -m sglang.launch_server --model-path /model --host 0.0.0.0 --port 30000 --served-model-name finetuned-sglang --dtype bfloat16 --context-length 2048 --mem-fraction-static 0.6
python -m llm.evaluate --url http://127.0.0.1:8031 --model finetuned-sglang --out docs/llm/results-finetuned-sglang.json --workers 32
# fp8 weights: the same command with --quantization fp8
docker run --rm --name trtllm --gpus all --ipc host --ulimit memlock=-1 --ulimit stack=67108864 -p 127.0.0.1:8061:8000 -v ./out/merged:/model:ro nvcr.io/nvidia/tensorrt-llm/release:1.3.0rc29 trtllm-serve /model --host 0.0.0.0 --port 8000 --backend pytorch
python -m llm.evaluate --url http://127.0.0.1:8061 --model /model --out docs/llm/results-finetuned-trtllm.json --workers 32
# vLLM without the model's own repetition penalty (the results-finetuned-vllm-no-generation-config files)
docker run -d --name vllm --gpus all -p 127.0.0.1:8013:8000 -v ./out/merged:/model:ro vllm/vllm-openai:latest --model /model --served-model-name finetuned-vllm --dtype bfloat16 --max-model-len 2048 --gpu-memory-utilization 0.6 --generation-config vllm

# the repetition penalty check: 1.5B and 0.5B, each at 1.1 and 1.0
python -m llm.score_direct --base Qwen/Qwen2.5-1.5B-Instruct --limit 400 --repetition-penalty 1.0 --name base-1.5b --out docs/llm/results-penalty-400-1.5b-1.0.json
```

Limits: one GPU, one model size, a short prompt with a 24 token answer and no streaming, so these numbers say how the three servers batch short classification requests on this card and not how they compare on long generations. Serving one model split across two GPUs was measured later, in section 6.

## 3. Distillation and synthetic training data

A larger teacher writes the training rows and a smaller student learns from them. [`synth.py`](../../llm/synth.py) asks Qwen3 14B (Ollama, thinking off, temperature 0.8) for 10 customer messages per call, three styles per intent (short and casual, detailed, typo-ridden), 77 intents, and keeps the JSON it gets back. The teacher is told only the intent name turned into words, never a real Banking77 row, so the student sees no real training text. That gave 2,302 distinct messages after dropping duplicates and malformed replies, in 741 seconds ([`synthetic-banking77.jsonl`](synthetic-banking77.jsonl)). The student is Qwen2.5-0.5B-Instruct, QLoRA with the same recipe as the 1.5B run (`llm/train_qlora.py --data`), one epoch, 288 steps, 1,032 seconds. Scored on the real test rows:

| Model | Training rows | Accuracy | F1 macro | Not an intent name |
|-------|---------------|----------|----------|--------------------|
| Qwen2.5-0.5B-Instruct, no training | none | 19.3% | 19.9% | 857 |
| Student | 2,302 synthetic rows from the teacher | 52.5% | 52.1% | 41 |
| Control | 1,000 real Banking77 rows | 57.9% | 56.3% | 45 |
| Teacher, Qwen3 14B zero shot | none (300 test rows) | 64.7% | not computed | 3 |

Synthetic text from a name alone took the 0.5B model from 19.3% to 52.5% on real messages, 5.4 points under the same model trained on 1,000 real rows. Its teacher scored 64.7% on its own 300 row sample. The files are [`results-student-synthetic.json`](results-student-synthetic.json), [`results-student-real.json`](results-student-real.json), [`results-base-0.5b.json`](results-base-0.5b.json) and [`results-teacher-qwen3-14b.json`](results-teacher-qwen3-14b.json).

```
python -m llm.synth --model qwen3:14b --per-style 10 --styles 3 --out out/synth.jsonl
python -m llm.synth --model qwen3:14b --score-teacher 300 --out docs/llm/results-teacher-qwen3-14b.json
python -m llm.train_qlora --base Qwen/Qwen2.5-0.5B-Instruct --data docs/llm/synthetic-banking77.jsonl --out out/student-synth --bs 4 --accum 2
python -m llm.serve --base Qwen/Qwen2.5-0.5B-Instruct --adapter out/student-synth --port 8000
python -m llm.evaluate --url http://127.0.0.1:8000 --model student-synth --out docs/llm/results-student-synthetic.json --workers 16

# the control: the same student on 1,000 real rows
python -m llm.train_qlora --base Qwen/Qwen2.5-0.5B-Instruct --limit 1000 --out out/student-real --bs 4 --accum 2
python -m llm.serve --base Qwen/Qwen2.5-0.5B-Instruct --adapter out/student-real --port 8000
python -m llm.evaluate --url http://127.0.0.1:8000 --model student-real --out docs/llm/results-student-real.json --workers 16

# the untrained student
python -m llm.serve --base Qwen/Qwen2.5-0.5B-Instruct --port 8000
python -m llm.evaluate --url http://127.0.0.1:8000 --model base-0.5b --out docs/llm/results-base-0.5b.json --workers 16
```

Limits: in the table above the student has 2.3 times as many rows as the control, so it is not a matched comparison of synthetic against real text; the matched one is below. The teacher's labels are the intent it was asked to write about, so some rows may be mislabelled. The teacher score is on a 300 row sample (seed 42) and not the full test set. The student copies the teacher's labels and not its probabilities, so this is data distillation and not logit distillation.

### Synthetic against real rows

Dated 2026-12-29. Nine runs with the same 0.5B student, the same recipe and the same 1,963 test rows; the first two repeat the student and the control above. The first seven were listed in [`gap.py`](../../llm/gap.py) before any was scored. The two seeded runs, the last two rows, were added after those results, as the step they pointed to: the teacher is shown 2 real training messages for each intent (154 in all) and asked for new ones like them.

| Training rows | Rows | Steps | Accuracy | F1 macro | Not an intent name |
|---------------|------|-------|----------|----------|--------------------|
| Every synthetic row | 2,302 | 288 | 52.8% | 52.4% | 37 |
| Real rows | 1,000 | 125 | 58.3% | 56.8% | 45 |
| Synthetic rows, as many as the real control | 1,000 | 125 | 45.7% | 44.7% | 74 |
| Every synthetic row plus 2 real rows for each intent | 2,456 | 307 | 56.2% | 55.5% | 43 |
| Synthetic rows the teacher labels the same way a second time | 1,204 | 151 | 51.1% | 50.3% | 125 |
| Those filtered rows plus 2 real rows for each intent | 1,358 | 170 | 54.7% | 54.1% | 139 |
| Only the 2 real rows for each intent | 154 | 125 | 53.6% | 55.5% | 117 |
| Seeded synthetic rows, as many as the real control | 1,000 | 125 | 47.8% | 46.2% | 119 |
| Every seeded synthetic row | 2,301 | 288 | 61.0% | 60.1% | 41 |

- The two repeats landed within 0.4 points of the first runs, which is the scale to read the other differences against.
- At equal rows and steps, real text beat synthetic by 12.6 points (58.3% against 45.7%). The 5.4 point gap in the first table understated it, since the synthetic run had 2.3 times the rows.
- 154 real rows, repeated to fill the same 125 steps, landed level with all 2,302 synthetic rows.
- Adding those 154 real rows to the synthetic set gained 3.4 points and left it 2.1 short of 1,000 real rows.
- Asked a second time, the teacher gave the same intent for 1,204 of the 2,302 rows, covering 73 of the 77 intents. Training on only those scored 1.7 points below the full set, on about half the rows and steps, with more answers that are not an intent name. The filter did not make up for the rows it removed.
- Showing the teacher those 154 rows did the most of anything tried. All 2,301 seeded rows reached 61.0%: 8.2 points over the unseeded set of the same size and 2.7 over 1,000 real rows. The same 154 rows gave 53.6% when the student trained on them directly and 56.2% when they were added to the unseeded set.
- At equal rows real text still wins: 1,000 seeded rows scored 47.8% against 58.3%, only 2.1 over unseeded. The seeded full set passes the real control on having 2.3 times as many rows.
- No seeded row is in the test split, and one of the 2,301 also appears in the validation split.

```
python -m llm.gap filter    # Ollama with qwen3:14b labels every synthetic row again
python -m llm.gap build
python -m llm.synth --model qwen3:14b --examples out/gap/real-few.jsonl --out docs/llm/synthetic-banking77-seeded.jsonl
python -m llm.gap run       # trains, serves and scores each set, in the training image
python -m llm.gap report
```

The scores are in the `results-gap-*.json` files, the loss logs in `train_log_gap_*.json` the filtered set in [`synthetic-banking77-teacher-agrees.jsonl`](synthetic-banking77-teacher-agrees.jsonl) and the seeded set in [`synthetic-banking77-seeded.jsonl`](synthetic-banking77-seeded.jsonl).

## 4. A mixture of experts model

OLMoE-1B-7B-0924-Instruct has 64 experts per layer and sends each token to 8. [`moe_stats.py`](../../llm/moe_stats.py) counts parameters on the meta device: 6,919,161,856 in total, of which 6,442,450,944 sit in experts, so about 1,282,017,280 are active for each token (18.5%) ([`moe-stats-olmoe.json`](moe-stats-olmoe.json)). The bf16 weights are about 14 GB, so I loaded it in 4-bit NF4 and served it with the same Transformers server (`llm.serve --load-4bit`), same prompt, zero shot.

- On all 1,963 rows: 1.6% accuracy, 1,794 answers not an intent name, 1.7 requests per second, 9.5 s median latency ([`results-olmoe.json`](results-olmoe.json)). The model explains instead of answering with a name, for example "To link the new card, you can use the card_linking intent".
- On a 500 row sample (seed 42), scoring the first intent name found anywhere in the reply gave 14.6% ([`results-olmoe-500-zeroshot.json`](results-olmoe-500-zeroshot.json)). With 10 worked examples before the question (one per intent, taken from training rows) strict accuracy was 42.4% and the lenient figure 42.8%, with 67 answers not an intent name ([`results-olmoe-500-10shot.json`](results-olmoe-500-10shot.json)).
- Speed: 1.7 to 2.9 requests per second against 29 to 33 for the dense 1.5B models on the same server code. That gap comes from the Hugging Face implementation looping over experts and from 4-bit dequantising, not from the architecture, and I did not run OLMoE on a kernel built for experts.

```
python -m llm.moe_stats allenai/OLMoE-1B-7B-0924-Instruct
python -m llm.serve --base allenai/OLMoE-1B-7B-0924-Instruct --load-4bit --port 8000
python -m llm.evaluate --url http://127.0.0.1:8000 --model olmoe --out docs/llm/results-olmoe.json --workers 16
python -m llm.evaluate --url http://127.0.0.1:8000 --model olmoe --out docs/llm/results-olmoe-500-zeroshot.json --limit 500 --lenient --workers 16
python -m llm.evaluate --url http://127.0.0.1:8000 --model olmoe --out docs/llm/results-olmoe-500-10shot.json --limit 500 --lenient --shots 10 --workers 16
```

Limits: one MoE model, not fine-tuned, and the few-shot rows are a 500 row sample, so they are not comparable to the full-set rows above them. The prompt is the dense models' prompt, not one tuned for OLMoE.

## 5. Document understanding with a vision language model

[`receipts.py`](../../llm/receipts.py) gives Qwen2-VL-2B-Instruct (bf16, about 2.2B parameters) a photographed receipt and asks for JSON with the total, subtotal, tax and the line items. The documents are a seeded sample of 50 from the CORD v2 test split (`naver-clova-ix/cord-v2`, CC BY 4.0), real receipts with labelled fields. A field is scored only on receipts whose labels contain it; numbers are compared as digit strings (1,591,600 equals 1591600), item names as lower case letters and digits. An answer that is not valid JSON scores as wrong on every field.

| Field | Receipts that have it | Exactly right | Accuracy |
|-------|-----------------------|---------------|----------|
| Total | 47 | 39 | 83.0% |
| Subtotal | 32 | 26 | 81.3% |
| Tax | 23 | 8 | 34.8% |
| Number of line items | 50 | 44 | 88.0% |
| First item price | 49 | 43 | 87.8% |
| First item name | 50 | 31 | 62.0% |

Valid JSON on 47 of 50 receipts, 3.0 seconds per receipt on the GPU, and 27 receipts with every amount present in the labels (total, subtotal, tax) exactly right. The scores and five example records are in [`results-receipts.json`](results-receipts.json) and the log is [`logs/receipts.log`](logs/receipts.log).

```
pip install pillow torchvision huggingface_hub     # on top of the packages above
python -m llm.receipts --docs 50 --out docs/llm/results-receipts.json
```

Limits: 50 receipts from one dataset, from Indonesian shops and restaurants, with one prompt and no tuning. I did not look into why tax is the weakest field, so I cannot say how much is the model and how much is the labels. Nothing here is fine-tuned.

## 6. Two GPUs: distributed training and tensor parallel serving

Run 2026-12-28 on a rented RunPod machine with two RTX 5080 cards (0.78 USD an hour), because the local machine has one GPU. [`runpod/run_multigpu.py`](../../runpod/run_multigpu.py) rents the machine, runs [`multigpu_compare.py`](../../llm/multigpu_compare.py) on it, copies the results back and terminates it.

Training: [`train_ddp.py`](../../llm/train_ddp.py) is the QLoRA run under PyTorch DistributedDataParallel. Each process holds the 4-bit base model on its own GPU, takes its own slice of the 1,000 rows, and the adapter gradients are averaged before each optimizer step. The effective step stays 8 rows either way.

| Training | Steps | Seconds | Peak memory per GPU |
|----------|-------|---------|---------------------|
| 1 GPU | 125 | 107 | 6.6 GB |
| 2 GPUs | 125 | 57 | 6.5 GB |

Serving: each merged model was scored on the 1,963 test rows with vLLM 0.11.0's offline engine ([`eval_vllm.py`](../../llm/eval_vllm.py)), on one GPU and split across two with tensor parallelism. `eval_vllm.py` ignores the model's generation config, so these rows run without the repetition penalty and compare with the 70.9% row in section 2, not with the 70.2% one.

| Model | Tensor parallel | Accuracy | F1 macro | Not an intent name | Requests per second |
|-------|-----------------|----------|----------|--------------------|---------------------|
| Adapter trained on 1 GPU | 1 | 70.8% | 70.6% | 3 | 215.7 |
| Adapter trained on 2 GPUs | 1 | 71.1% | 71.0% | 6 | 214.6 |
| Adapter trained on 2 GPUs | 2 | 71.0% | 70.9% | 6 | 176.4 |

Training on two cards took a bit over half the time and the model scored the same. Splitting this 1.5B model across two cards served fewer requests per second than one card, since the cards have to exchange data inside every layer, so splitting is for a model that does not fit on one.

```
python -m llm.multigpu_compare --out out/multigpu     # on a machine with two GPUs
python runpod/run_multigpu.py                         # or rent one; needs RUNPOD_API_KEY
```

Limits: one run of each, two cards in one machine and not several machines, a small model, and offline batch scoring and not a live server under load. The full numbers are in [`results-multigpu.json`](results-multigpu.json) and the pod's log in [`logs/multigpu-runpod.log`](logs/multigpu-runpod.log). vLLM is pinned to 0.11.0 because the newest release failed on the rented host's GPU driver.

## 7. Not run

- Training across more than one machine, and tensor parallel serving of a model too large for one card, were not run.
- Quantisation beyond the fp8 weights above (AWQ, GPTQ, vLLM's own fp8) and a 7B base model were not run.
- Axolotl and a second MoE model were not run.
