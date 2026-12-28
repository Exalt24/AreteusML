# ADR-001: ModernBERT as Base Model

## Context

Need a base model for Banking77 77-class intent classification. Candidates evaluated: DeBERTa-v3, DistilBERT, ModernBERT-base.

## Decision

Use ModernBERT-base.

## Consequences

- 2-4x faster than DeBERTa-v3 with comparable accuracy, thanks to built-in FlashAttention and unpadding
- 8192 token context window (vs 512 for most BERT variants), future-proofs for longer inputs
- Released December 2024, showing we pick current tooling not legacy defaults
- Trains on consumer hardware: batches of 16 on a 12 GB card or more; a 6 GB card needs batches of 2, gradient checkpointing and Adafactor
