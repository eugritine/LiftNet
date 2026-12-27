"""Training schedule, deep supervision, and CUDA graph replay for LiftNet."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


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


def sampling_plan(count: int, seed: int, config: TrainingConfig) -> torch.Tensor:
    """Draw all epoch permutations first, then the horizontal flip indicators."""
    length = count // config.batch * config.batch
    if length == 0:
        raise ValueError(f"Training requires at least {config.batch} images")
    generator = torch.Generator(device="cpu").manual_seed(seed)
    indices = torch.stack([
        torch.randperm(count, generator=generator)[:length] for _ in range(config.epochs)
    ])
    flips = torch.randint(2, indices.shape, generator=generator)
    return torch.stack((indices, flips))


def make_optimizer(model: nn.Module, config: TrainingConfig):
    decoder, encoder = [], []
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            group = encoder if name.startswith("pvt.") else decoder
            group.append(parameter)
    if not encoder or not decoder:
        raise ValueError("Expected trainable PVT encoder and decoder parameters")
    optimizer = torch.optim.AdamW(
        [{"params": decoder, "lr": config.lr},
         {"params": encoder, "lr": config.pretrained_lr}],
        weight_decay=config.decay,
    )
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.epochs)
    return optimizer, schedule


def region_loss(logits, target, valid):
    """Pixelwise BCE and per-image soft Dice, restricted to valid pixels."""
    bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    bce = (bce * valid).sum() / valid.sum()
    prob = logits.sigmoid() * valid
    numerator = 2 * (prob * target).sum((1, 2)) + 1
    denominator = (prob + target).sum((1, 2)) + 1
    dice = 1 - (numerator / denominator).mean()
    return 0.5 * (bce + dice)


def supervision_loss(regions, edges, target, valid):
    """Combine fine, intermediate, coarse, and edge predictions."""
    if len(regions) != 3 or len(edges) != 1:
        raise ValueError("Expected three region heads and one edge head")
    if any(z.shape != target.shape for z in (*regions, *edges)):
        raise ValueError("All heads must match the target resolution")

    weights = (1, 2, 3)
    region = sum(
        weight * region_loss(z.float(), target, valid)
        for weight, z in zip(weights, regions)
    ) / sum(weights)

    def dilate(mask):
        return F.max_pool2d(mask[:, None], kernel_size=3, stride=1, padding=1)[:, 0]

    # A valid boundary pixel needs both foreground and background in its neighborhood.
    boundary = dilate(target) * dilate((1 - target) * valid) * valid
    prob = edges[0].float().sigmoid() * valid
    numerator = 2 * (prob * boundary).sum((1, 2)) + 1
    denominator = (prob.square() + boundary).sum((1, 2)) + 1
    return region + 1 - (numerator / denominator).mean()


class MicrobatchGraph:
    """Capture forward/backward on a side stream. AdamW stays outside the graph."""

    def __init__(self, model: nn.Module, config: TrainingConfig):
        self.model = model
        self.scale = config.microbatch / config.batch
        self.calls = 0
        self.graph = None

    def _backward(self, images, target, valid):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            regions, edges = self.model.supervision(images)
            value = supervision_loss(regions, edges, target, valid) * self.scale
        value.backward()
        return value.detach()

    def __call__(self, images, target, valid):
        self.calls += 1
        if self.calls <= 6:
            return self._backward(images, target, valid)

        batch = images, target, valid
        if self.graph is None:
            self.buffers = tuple(x.clone() for x in batch)
            self.gradients = [(p, p.grad) for p in self.model.parameters()]
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=torch.cuda.current_stream()):
                self.value = self._backward(*self.buffers)

        if any(p.grad is not grad for p, grad in self.gradients):
            raise RuntimeError("CUDA graph replay requires fixed gradient buffers")
        for buffer, source in zip(self.buffers, batch):
            if (buffer.shape, buffer.dtype, buffer.device) != (source.shape, source.dtype, source.device):
                raise ValueError("CUDA graph input shape, dtype or device changed")
            buffer.copy_(source)
        self.graph.replay()
        return self.value.clone()
