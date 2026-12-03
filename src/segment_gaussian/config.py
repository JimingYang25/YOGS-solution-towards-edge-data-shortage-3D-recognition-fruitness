"""All optimization knobs live here; no hidden global state."""
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .io import read_json


@dataclass
class TrainConfig:
    iterations: int = 3000
    seed: int = 42
    initial_max_gaussians: int = 5000
    max_gaussians: int = 30000
    background_alpha_weight: float = 0.1
    foreground_alpha_weight: float = 0.0  # Do not force a transparent object opaque.
    scale_regularization: float = 0.0001
    dssim_weight: float = 0.0
    refine_start: int = 300
    refine_stop: int = 2400
    refine_every: int = 100
    gradient_threshold: float = 0.0002
    max_splits_per_refinement: int = 256
    save_every: int = 500
    log_every: int = 25
    learning_rates: dict = field(default_factory=lambda: {
        "means": 0.00016, "log_scales": 0.005, "quats": 0.001,
        "opacity_logits": 0.05, "color_logits": 0.0025})

    def validate(self):
        from math import isfinite
        from .model import PARAMETERS

        for name in ("iterations", "initial_max_gaussians", "max_gaussians", "refine_every",
                     "save_every", "log_every", "max_splits_per_refinement"):
            if not isinstance(getattr(self, name), int) or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.initial_max_gaussians > self.max_gaussians:
            raise ValueError("initial_max_gaussians must not exceed max_gaussians")
        if self.refine_start < 0 or self.refine_stop < self.refine_start:
            raise ValueError("Invalid refinement interval")
        for name in ("background_alpha_weight", "foreground_alpha_weight", "scale_regularization",
                     "gradient_threshold"):
            if not isfinite(getattr(self, name)) or getattr(self, name) < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if not isfinite(self.dssim_weight) or not 0 <= self.dssim_weight <= 1:
            raise ValueError("dssim_weight must be finite and between 0 and 1")
        if set(self.learning_rates) != set(PARAMETERS) or any(
                not isfinite(v) or v <= 0 for v in self.learning_rates.values()):
            raise ValueError("Provide one finite positive learning rate per named Gaussian parameter")
        return self

    def to_dict(self):
        return asdict(self)

    @classmethod
    def load(cls, path: Path | None):
        return cls(**read_json(path)).validate() if path else cls().validate()
