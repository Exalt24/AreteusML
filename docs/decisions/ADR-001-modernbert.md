# ADR-001: ModernBERT as Base Model

## Context

Need a base model for Banking77 77-class intent classification. Candidates considered: DeBERTa-v3, DistilBERT, ModernBERT-base.

## Decision

Use ModernBERT-base.

## Consequences

- Its authors report it is faster than DeBERTa-v3, which matters for training and serving; nothing here timed DeBERTa or DistilBERT
- 8192 token context window (vs 512 for most BERT variants), future-proofs for longer inputs
- Trains on one consumer card: batches of 16 from 12 GB up (the published run used an RTX 5070 Ti); below that, batches of 2, gradient checkpointing and Adafactor
