"""Generate Evidently drift report comparing reference and current predictions."""

from pathlib import Path

import pandas as pd
from evidently.legacy.metric_preset import DataDriftPreset
from evidently.legacy.report import Report

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def build_report(ref_df: pd.DataFrame, cur_df: pd.DataFrame) -> Report:
    """Drift in which intents come up and how sure the model is."""
    columns = ["predicted_label", "confidence"]
    # The intent id is a name that happens to be a number: its average means nothing.
    as_names = {"predicted_label": str}
    report = Report(metrics=[DataDriftPreset()])
    report.run(reference_data=ref_df[columns].astype(as_names), current_data=cur_df[columns].astype(as_names))
    return report


def main():
    ref_path = PROJECT_ROOT / "artifacts" / "data" / "reference_predictions.parquet"
    cur_path = PROJECT_ROOT / "artifacts" / "data" / "current_predictions.parquet"
    # Beside your other reports, so the sample that ships with the project is left as it is.
    output_path = PROJECT_ROOT / "artifacts" / "reports" / "evidently_report.html"

    print(f"Loading reference predictions from {ref_path}")
    ref_df = pd.read_parquet(ref_path)
    print(f"  {len(ref_df)} samples")

    print(f"Loading current predictions from {cur_path}")
    cur_df = pd.read_parquet(cur_path)
    print(f"  {len(cur_df)} samples")

    print("Generating drift report...")
    report = build_report(ref_df, cur_df)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    report.save_html(str(output_path))
    print(f"\nDrift report saved to {output_path}")


if __name__ == "__main__":
    main()
