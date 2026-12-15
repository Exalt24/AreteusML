"""A model registry with a promotion gate, backed by MLflow with a local SQLite store.

Every candidate is logged as a run (params, metrics, stamp, model artifact) and
registered as a new model version. The version only gets the ``champion`` alias
when the gate passes:

* with no champion yet, the candidate must clear an absolute metric floor;
* with a champion, the candidate must beat the champion's metric by more than
  ``min_improvement``, and both must have been measured on the same evaluation
  split (same data hash), otherwise the comparison is refused as meaningless.

Every decision, promoted or refused, is written back to the model version as tags.
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import mlflow
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

if TYPE_CHECKING:
    from collections.abc import Callable

CHAMPION_ALIAS = "champion"
DEFAULT_GATE_METRIC = "val_f1_macro"
EVAL_HASH_KEY = "data_val_sha256"


def sqlite_uri(path: str | Path) -> str:
    """Tracking URI for a local SQLite file (created on first use)."""
    return f"sqlite:///{Path(path).resolve().as_posix()}"


@dataclass(frozen=True)
class GateDecision:
    """Outcome of one promotion attempt."""

    promoted: bool
    reason: str
    metric: str
    candidate_value: float
    candidate_version: str
    champion_version: str | None
    champion_value: float | None
    threshold: float

    def as_tags(self) -> dict[str, str]:
        return {
            "gate.decision": "promoted" if self.promoted else "refused",
            "gate.reason": self.reason,
            "gate.metric": self.metric,
            "gate.candidate_value": f"{self.candidate_value:.6f}",
            "gate.champion_version": self.champion_version or "none",
            "gate.champion_value": "none" if self.champion_value is None else f"{self.champion_value:.6f}",
            "gate.threshold": f"{self.threshold:.6f}",
        }


@dataclass(frozen=True)
class Candidate:
    run_id: str
    version: str


class GatedRegistry:
    """Log candidates, register them and promote through a metric gate."""

    def __init__(self, tracking_uri: str, experiment: str, model_name: str) -> None:
        self.tracking_uri = tracking_uri
        self.experiment = experiment
        self.model_name = model_name
        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_registry_uri(tracking_uri)
        self.client = MlflowClient(tracking_uri=tracking_uri, registry_uri=tracking_uri)
        if self.client.get_experiment_by_name(experiment) is None:
            # Keep artifacts beside the SQLite file instead of a stray ./mlruns folder.
            artifact_root = (Path(tracking_uri.removeprefix("sqlite:///")).parent / "artifacts").as_uri()
            self.client.create_experiment(experiment, artifact_location=artifact_root)
        mlflow.set_experiment(experiment)

    # -- logging and registering -------------------------------------------------

    def log_candidate(
        self,
        run_name: str,
        log_model: Callable[[], Any],
        params: dict[str, Any],
        metrics: dict[str, float],
        stamp: dict[str, Any],
        extra_artifacts: list[str | Path] | None = None,
    ) -> Candidate:
        """Log one training run and register its model as a new version.

        ``log_model`` is called inside the run and must return the MLflow
        ``ModelInfo`` (for example ``lambda: mlflow.sklearn.log_model(pipe, name="model")``);
        its ``model_uri`` becomes the registered version's source.
        """
        mlflow.set_experiment(self.experiment)
        with mlflow.start_run(run_name=run_name) as run:
            mlflow.log_params({k: str(v) for k, v in params.items()})
            mlflow.log_params({f"stamp.{k}": str(v) for k, v in stamp.items()})
            mlflow.set_tags({f"stamp.{k}": str(v) for k, v in stamp.items()})
            mlflow.log_metrics(metrics)
            model_uri = log_model().model_uri
            for artifact in extra_artifacts or []:
                mlflow.log_artifact(str(artifact))
            run_id = run.info.run_id

        version = self.client.create_model_version(
            name=self._ensure_registered_model(),
            source=model_uri,
            run_id=run_id,
            tags={f"stamp.{k}": str(v) for k, v in stamp.items()},
        )
        return Candidate(run_id=run_id, version=str(version.version))

    def _ensure_registered_model(self) -> str:
        with contextlib.suppress(MlflowException):  # raises when it already exists
            self.client.create_registered_model(self.model_name)
        return self.model_name

    # -- reading the champion ----------------------------------------------------

    def champion_version(self) -> str | None:
        try:
            return str(self.client.get_model_version_by_alias(self.model_name, CHAMPION_ALIAS).version)
        except MlflowException:
            return None

    def version_metric(self, version: str, metric: str) -> float:
        mv = self.client.get_model_version(self.model_name, version)
        value = self.client.get_run(mv.run_id).data.metrics.get(metric)
        if value is None:
            raise KeyError(f"version {version} has no metric {metric!r}")
        return float(value)

    def version_tag(self, version: str, key: str) -> str | None:
        return self.client.get_model_version(self.model_name, version).tags.get(key)

    # -- the gate ----------------------------------------------------------------

    def promote_if_better(
        self,
        candidate: Candidate,
        metric: str = DEFAULT_GATE_METRIC,
        min_improvement: float = 0.0,
        floor: float = 0.0,
    ) -> GateDecision:
        """Apply the gate, record the decision on the version and move the alias on a pass."""
        cand_value = self.version_metric(candidate.version, metric)
        champ = self.champion_version()
        champ_value: float | None = None

        if champ is None:
            promoted = cand_value >= floor
            threshold = floor
            reason = (
                f"no champion yet and {metric} {cand_value:.4f} clears the floor {floor:.4f}"
                if promoted
                else f"no champion yet but {metric} {cand_value:.4f} is under the floor {floor:.4f}"
            )
        else:
            champ_value = self.version_metric(champ, metric)
            threshold = champ_value + min_improvement
            cand_hash = self.version_tag(candidate.version, f"stamp.{EVAL_HASH_KEY}")
            champ_hash = self.version_tag(champ, f"stamp.{EVAL_HASH_KEY}")
            if cand_hash != champ_hash:
                promoted = False
                reason = (
                    f"evaluation split differs from the champion's ({EVAL_HASH_KEY} "
                    f"{str(cand_hash)[:12]} vs {str(champ_hash)[:12]}), so the metrics are not comparable"
                )
            elif cand_value > threshold:
                promoted = True
                reason = f"{metric} {cand_value:.4f} beats champion v{champ} {champ_value:.4f} by more than {min_improvement:.4f}"
            else:
                promoted = False
                reason = f"{metric} {cand_value:.4f} does not beat champion v{champ} {champ_value:.4f} by more than {min_improvement:.4f}"

        decision = GateDecision(
            promoted=promoted,
            reason=reason,
            metric=metric,
            candidate_value=cand_value,
            candidate_version=candidate.version,
            champion_version=champ,
            champion_value=champ_value,
            threshold=threshold,
        )
        for key, value in decision.as_tags().items():
            self.client.set_model_version_tag(self.model_name, candidate.version, key, value)
            self.client.set_tag(candidate.run_id, key, value)
        if promoted:
            self.client.set_registered_model_alias(self.model_name, CHAMPION_ALIAS, candidate.version)
        return decision

    def load_champion(self) -> Any:
        """Load the champion as a generic pyfunc model."""
        return mlflow.pyfunc.load_model(f"models:/{self.model_name}@{CHAMPION_ALIAS}")
