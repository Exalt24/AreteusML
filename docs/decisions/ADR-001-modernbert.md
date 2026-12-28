# ADR-001: ModernBERT as Base Model

## Context

Need a base model for Banking77 77-class intent classification. Candidates considered: DeBERTa-v3, DistilBERT, ModernBERT-base.

## Decision

Use ModernBERT-base.

## Consequences

- Full precision on the CPU, one message at a time (Ryzen 7 9800X3D): DistilBERT 7.5 ms, ModernBERT-base 22 ms, DeBERTa-v3-base 46 ms (`scripts/rigor_ablations.py latency`; DeBERTa timed on token ids of the same lengths). So it is about twice as fast as DeBERTa-v3 and about three times slower than DistilBERT
- A frozen bge-small encoder with a linear classifier scores as well on this task and is far smaller (see Key Results in the README); ModernBERT stays the served model
- 8192 token context window (vs 512 for most BERT variants), future-proofs for longer inputs
- Trains on one consumer card: batches of 16 from 12 GB up (the published run used an RTX 5070 Ti); below that, batches of 2, gradient checkpointing and Adafactor
