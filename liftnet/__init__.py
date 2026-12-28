"""LiftNet segmentation model."""

enc = ("pvt.",)

__all__ = ["LiftNet", "build", "enc"]


def __getattr__(name):
    # Preparing datasets and scoring saved masks do not require PyTorch.
    if name in {"LiftNet", "build"}:
        from . import model

        return getattr(model, name)
    raise AttributeError(name)
