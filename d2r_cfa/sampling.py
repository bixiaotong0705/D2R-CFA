"""Deterministic differentiable bilinear sampling for learned offsets."""

import torch
import torch.nn.functional as F


def bilinear_border(input: torch.Tensor, grid: torch.Tensor) -> torch.Tensor:
    # Keep native inference, including its FP16 rounding.
    if not torch.is_grad_enabled():
        return F.grid_sample(input, grid, mode="bilinear", padding_mode="border", align_corners=False)
    if input.is_cuda and not torch.are_deterministic_algorithms_enabled():
        raise RuntimeError("Enable torch.use_deterministic_algorithms(True) for CUDA training")
    batch, channels, height, width = input.shape
    output_height, output_width = grid.shape[1:3]
    # Match grid_sample's half-pixel normalization and zero border derivative.
    x = torch.addcmul(grid.new_tensor(-1), grid[..., 0] + 1, grid.new_tensor(width)) * 0.5
    y = torch.addcmul(grid.new_tensor(-1), grid[..., 1] + 1, grid.new_tensor(height)) * 0.5
    x = torch.where((x > 0) & (x < width - 1), x, x.clamp(0, width - 1).detach())
    y = torch.where((y > 0) & (y < height - 1), y, y.clamp(0, height - 1).detach())

    x0, y0 = x.floor().long(), y.floor().long()
    x1, y1 = (x0 + 1).clamp(max=width - 1), (y0 + 1).clamp(max=height - 1)
    dx, dy = x - x0, y - y0
    flat = input.reshape(batch, channels, height * width)

    def at(ix, iy):
        index = (iy * width + ix).reshape(batch, 1, -1).expand(-1, channels, -1)
        return torch.gather(flat, 2, index).reshape(batch, channels, output_height, output_width)

    return (
        at(x0, y0) * ((1 - dx) * (1 - dy)).unsqueeze(1)
        + at(x1, y0) * (dx * (1 - dy)).unsqueeze(1)
        + at(x0, y1) * ((1 - dx) * dy).unsqueeze(1)
        + at(x1, y1) * (dx * dy).unsqueeze(1)
    )
