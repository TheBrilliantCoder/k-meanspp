"""Optional Weights & Biases (W&B) experiment logging wrapper."""

from __future__ import annotations

from typing import Any


class ExperimentLogger:
    """Thin wrapper around wandb that gracefully no-ops when disabled or not installed."""

    def __init__(self, enabled: bool = False, project: str = "adaboost-icml1996", run_name: str | None = None, config: dict[str, Any] | None = None) -> None:
        self.enabled = False
        self._run = None
        if enabled:
            try:
                import wandb  # type: ignore

                self._run = wandb.init(project=project, name=run_name, config=config or {})
                self.enabled = True
            except Exception as exc:
                print(f"[wandb] Disabled (could not initialize): {exc}")

    def log(self, metrics: dict[str, Any], step: int | None = None) -> None:
        if self.enabled and self._run is not None:
            self._run.log(metrics, step=step)

    def finish(self) -> None:
        if self.enabled and self._run is not None:
            self._run.finish()

