"""Run a synthetic forward/backward check without a dataset or checkpoint."""

import argparse
from pathlib import Path

import torch

from .losses import PairDiscriminationBCE
from .models import BACKEND, FUSION_SOURCE, SAMPLING_SOURCE, build_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", type=Path, default=BACKEND)
    parser.add_argument("--fusion-source", type=Path, default=FUSION_SOURCE)
    parser.add_argument("--sampling-source", type=Path, default=SAMPLING_SOURCE)
    options = parser.parse_args()

    torch.set_num_threads(2)
    torch.manual_seed(0)
    for task, classes in (("obb", 5), ("hbb", 3), ("hbb", 1)):
        model = build_model(
            options.backend, options.fusion_source, options.sampling_source,
            task=task, classes=classes,
        ).eval()
        signal = torch.rand(1, 6, 64, 64)
        predictions = model(signal)[0]
        if predictions.ndim != 3 or predictions.shape[1] != 4 + classes + (task == "obb"):
            raise AssertionError(f"Unexpected {task} prediction shape: {tuple(predictions.shape)}")
        if not torch.isfinite(predictions).all():
            raise AssertionError(f"Non-finite predictions for {task}/{classes}")
        predictions.square().mean().backward()
        for layer, parameter in (
            (13, model.model[13].interaction.fc[0].weight),
            (18, model.model[18].interaction.fc[0].weight),
            (28, model.model[28].offset.weight),
        ):
            gradient = parameter.grad
            if gradient is None or not torch.isfinite(gradient).all() or not gradient.abs().any():
                raise AssertionError(f"Missing gradient at layer {layer} for {task}/{classes}")
        print(f"{task} ({classes} classes): {tuple(predictions.shape)}, gradients OK")

    logits = torch.zeros(1, 5, requires_grad=True)
    target = torch.tensor([[0.0, 0.8, 0.0, 0.0, 0.0]])
    ranking = PairDiscriminationBCE([1.0, 1.4, 2.0, 1.2, 1.7])
    ranking(logits, target).sum().backward()
    if not ranking.last_pair_sum > 0 or not torch.isfinite(logits.grad).all():
        raise AssertionError("Invalid ranking loss or gradient")
    print("Inter-class logit ranking: loss and gradient OK")


if __name__ == "__main__":
    main()
