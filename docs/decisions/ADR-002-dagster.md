# ADR-002: Dagster as Pipeline Orchestrator

## Context

Need an ML pipeline orchestrator to manage data ingestion, training, evaluation, and export steps. Candidates considered: Airflow, Prefect, Dagster.

## Decision

Use Dagster.

## Consequences

- Asset-centric model maps naturally to ML artifacts (datasets, trained models, metrics) rather than task-centric DAGs
- Excellent local dev experience with built-in UI, no external scheduler or database needed
- Less to run locally than Airflow: one command, `dagster dev`, starts the UI and the background daemon
