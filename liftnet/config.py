from dataclasses import dataclass


@dataclass(frozen=True)
class TrainingConfig:
    image_size: int = 352
    epochs: int = 20
    batch: int = 12
    microbatch: int = 6
    lr: float = 1e-3
    pretrained_lr: float = 1e-4
    decay: float = 1e-4
    threshold: float = 0.5
