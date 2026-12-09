"""Grouping images of different sizes into one padded tensor."""
import torch


class ImageBatch:
    """A stacked image tensor together with a mask that flags padded pixels with ``True``."""

    def __init__(self, data, padding):
        self.data = data
        self.padding = padding

    def to(self, device):
        padding = self.padding
        return ImageBatch(self.data.to(device), padding.to(device) if padding is not None else None)

    def split(self):
        return self.data, self.padding

    def __repr__(self):
        return str(self.data)


def _largest_extent(shapes):
    """Per-axis maximum over a list of ``[C, H, W]`` shapes."""
    extent = shapes[0]
    for shape in shapes[1:]:
        for axis, size in enumerate(shape):
            extent[axis] = max(extent[axis], size)
    return extent


def pad_image_batch(images):
    """Zero-pad ``[C, H, W]`` tensors to a common size and stack them into ``[B, C, H, W]``."""
    if images[0].ndim != 3:
        raise ValueError("only [C, H, W] image tensors can be batched")
    size = [len(images)] + _largest_extent([list(image.shape) for image in images])
    batch, _, height, width = size
    data = torch.zeros(size, dtype=images[0].dtype, device=images[0].device)
    padding = torch.ones((batch, height, width), dtype=torch.bool, device=images[0].device)
    for image, slot, mask in zip(images, data, padding):
        slot[: image.shape[0], : image.shape[1], : image.shape[2]].copy_(image)
        mask[: image.shape[1], : image.shape[2]] = False
    return ImageBatch(data, padding)
