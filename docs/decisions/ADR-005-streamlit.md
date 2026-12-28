# ADR-005: Streamlit for Dashboard

## Context

Need a dashboard for model monitoring and live demo. Candidates evaluated: Gradio, Streamlit, Next.js.

## Decision

Use Streamlit.

## Consequences

- Better suited for multi-page monitoring dashboards (metrics, data drift, model performance) vs Gradio's single-model-demo focus
- Runs from the same Python environment as the rest, so there is no second toolchain
- Multi-page app support allows separating live inference, training metrics, and explainability into clean views
- Next.js would mean a TypeScript front end beside the Python code; Streamlit is Python like the rest and calls the API over HTTP
