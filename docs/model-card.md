# Model Card: AreteusML Banking Intent Classifier

**Generated:** 2026-12-28 09:08 UTC

## Model Description

Fine-tuned **ModernBERT-base** (`answerdotai/ModernBERT-base`) for intent
classification on the Banking77 dataset. The model classifies customer
banking queries into 77 intent categories to support automated routing
and customer service workflows.

- **Architecture:** ModernBERT-base (encoder-only transformer)
- **Task:** Multi-class text classification (77 classes)
- **Data:** Banking77, 8,502 training, 1,501 validation and 3,080 official test messages
- **Language:** English
- **Fine-tuning:** Class-weighted cross-entropy loss with early stopping

## Intended Use

- **Primary:** Research and educational demonstration of production ML
  pipeline practices (data validation, experiment tracking, model export,
  explainability).
- **Secondary:** Prototyping automated intent routing for banking chatbots.
- **Out of scope:** Direct deployment in production financial systems
  without additional validation, multilingual support, or handling of
  adversarial/out-of-distribution inputs.

## Performance Metrics

**The served INT8 model is right on 92.8% of the 3,080 test messages.** [Try it in the browser](https://areteusml.streamlit.app).

### ModernBERT (Fine-tuned, full precision)
| Metric | Value |
|--------|-------|
| Accuracy | 0.9325 |
| F1 Macro | 0.9324 |
| F1 Micro | 0.9325 |
| F1 Weighted | 0.9324 |
| Precision Macro | 0.9348 |
| Precision Micro | 0.9325 |
| Precision Weighted | 0.9348 |
| Recall Macro | 0.9325 |
| Recall Micro | 0.9325 |
| Recall Weighted | 0.9325 |
| Test Rows | 3080 |

### Classical Baselines (TF-IDF)
| Model | Accuracy | F1 macro |
|-------|---------:|---------:|
| TF-IDF + SVM | 0.8896 | 0.8896 |
| TF-IDF + LogReg | 0.8656 | 0.8657 |
| TF-IDF + RandomForest | 0.8532 | 0.8532 |

### ONNX Export Benchmarks
| Variant | Latency (ms/sample) | Speedup |
|---------|--------------------:|--------:|
| PyTorch FP32 | 20.15 | 1.00x |
| ONNX FP32 | 10.78 | 1.87x |
| ONNX INT8 | 6.59 | 3.06x |

The INT8 model the API serves scores 0.9279 accuracy and 0.9278 macro F1 on the 3,080 test messages.

On an x86 processor without VNNI, ONNX Runtime's fast 8 bit multiply overflows: emulated as such a processor, the
same file scored 0.9185 and marked 390 answers for review instead of 240. The loader tests for this and turns on
the exact kernels there (`ml/int8.py`), which brought the emulated run back to 0.9299 with 240 marked.

## Training Details

- **Optimizer:** AdamW with batches of 16 on cards with 12 GB or more; Adafactor with batches of 2
  below that. Both use 32 messages per weight update.
- **Learning rate:** 2e-5, cosine schedule, 10% warm-up, weight decay 0.01
- **Epochs:** Up to 10 with early stopping on validation macro F1 (patience 3)
- **Class weighting:** Inverse frequency weights to handle class imbalance
- **Evaluation:** The official Banking77 test file, scored once after training
- **Experiment tracking:** MLflow
- **Seed:** 42

## Limitations

- **Domain specificity:** Trained exclusively on banking queries; will not
  generalize to other domains without fine-tuning.
- **Language:** English only. No multilingual capability.
- **Class granularity:** Some Banking77 classes are semantically overlapping
  (e.g., "card_arrival" vs "card_delivery_estimate"), which creates an
  inherent ceiling on achievable accuracy.
- **Input length:** Trained on messages cut at 64 tokens; long messages are outside what it saw.
- **Typing mistakes:** On the test file the INT8 model scores 92.8% as written, 81.8% with one
  typo in each message and 67.1% with two (`results/robustness.json`).
- **Capitals:** The model is case sensitive: 38.5% on the test file typed all in capitals. The API
  lowers each line typed mostly in capitals before the model reads it, which scores 91.3%.
- **Temporal drift:** Training data is static; real-world banking language
  evolves and may degrade performance over time.

## Bias Considerations

- **Dataset bias:** Banking77 is crowd-sourced and may not represent the
  full diversity of real banking customers (accents, dialects, phrasing
  patterns across demographics).
- **Class imbalance:** Some intents are underrepresented. Training weights the
  loss by intent. Over five training seeds the mean test accuracy was 92.6% with the weighting and 92.9% without it,
  and seed by seed the gap went either way (under 1 point), so the weighting shows no clear effect;
  `scripts/rigor_ablations.py` runs the comparison.
- **Fairness:** No explicit fairness auditing has been performed across
  protected attributes (age, gender, ethnicity). Any production deployment
  should include bias testing with representative user populations.
- **Geographic bias:** Training data skews toward English-speaking banking
  terminology and may not reflect banking practices in all regions.

## Ethical Considerations

- This model processes financial-domain text. Misclassification could lead
  to incorrect routing of sensitive customer requests (e.g., fraud reports
  being routed to general inquiries).
- The model should always be paired with a human fallback mechanism in any
  customer-facing deployment.

## EU AI Act Risk Classification Awareness

Under the EU AI Act framework:

- **Risk category:** This model would likely fall under **limited risk** if
  used for internal routing assistance, or **high risk** if used as part of
  a system that makes or influences decisions about financial services
  access.
- **Transparency:** Users interacting with a system powered by this model
  should be informed they are interacting with an AI system.
- **Human oversight:** A human-in-the-loop is recommended for any
  consequential decisions based on model predictions.
- **Data governance:** Training data (Banking77, CC BY 4.0, PolyAI) is publicly
  available.

## How to Use

With a model you trained (`python -m ml.training.train`). The published release holds only the INT8 ONNX
export, which the API serves.

```python
from transformers import pipeline

clf = pipeline("text-classification", model="ml/models/production")
result = clf("I need to activate my new card")
print(result)
```

## Citation

```
@inproceedings{casanueva2020efficient,
    title={Efficient Intent Detection with Dual Sentence Encoders},
    author={Casanueva et al.},
    booktitle={NLP for ConvAI - ACL 2020},
    year={2020}
}
```
