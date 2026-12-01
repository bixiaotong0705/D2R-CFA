"""Keep the frozen teachers outside DDP and synchronize the fixed projections."""

from types import SimpleNamespace

import torch
from torch import distributed as dist
from torch import nn


def student_only_parallel(teachers):
    """Replace the trainer's DDP factory without replacing the torch.nn types globally."""
    def wrap(module, *args, **kwargs):
        if any(module is teacher for teacher in teachers):
            return module.eval()
        return nn.parallel.DistributedDataParallel(module, *args, **kwargs)

    trainer_nn = SimpleNamespace(**vars(nn))
    trainer_nn.parallel = SimpleNamespace(**vars(nn.parallel))
    trainer_nn.parallel.DistributedDataParallel = wrap
    return trainer_nn


@torch.no_grad()
def synchronize_projections(trainer):
    parameters = dict(trainer.distillation_loss.named_parameters())
    optimized = {id(param) for group in trainer.optimizer.param_groups for param in group["params"]}
    for parameter in parameters.values():
        if id(parameter) in optimized:
            raise RuntimeError("Offline teacher projections must be excluded from the student optimizer")
        dist.broadcast(parameter, src=0)
        parameter.requires_grad_(False)

    if dist.get_rank() == 0:
        path = trainer.save_dir / "offline-projections.pt"
        temporary = path.with_suffix(".partial")
        torch.save({name: value.detach().cpu() for name, value in parameters.items()}, temporary)
        temporary.replace(path)
