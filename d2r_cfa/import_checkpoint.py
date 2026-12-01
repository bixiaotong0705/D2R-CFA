"""Convert trusted legacy experiment checkpoints to the published model format."""

import argparse
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import ModuleType

import torch

from .losses import MatchedClassBCE, PairDiscriminationBCE
from .models import LateralFusion, configure_backend
from .obb_calibration import sha256


def legacy_modules():
    fusion = sys.modules["d2r_cfa._external_fusion"]
    sampling = sys.modules["d2r_cfa._external_sampling"]
    aliases = {}
    for module, name, obj in (
        ("ablation", "CIFAdd", LateralFusion),
        ("cif", "CIFusion", fusion.CIFusion),
        ("dysample", "DySample", sampling.DySample),
        ("class_rebalance", "MatchedClassBCE", MatchedClassBCE),
        ("pair_discrimination", "PairDiscriminationBCE", PairDiscriminationBCE),
    ):
        aliases[module] = ModuleType(module)
        setattr(aliases[module], name, obj)
    return aliases


@torch.no_grad()
def convert(weights, output, head=None):
    if output.exists():
        raise FileExistsError(output)
    configure_backend()
    weights_hash = sha256(weights)
    aliases = legacy_modules()
    previous = {name: sys.modules.get(name) for name in aliases}
    sys.modules.update(aliases)
    try:
        checkpoint = torch.load(weights, map_location="cpu", weights_only=False)
    finally:
        for name, module in previous.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module
    model = (checkpoint.get("ema") or checkpoint["model"]).float().eval().requires_grad_(False)
    for layer in model.modules():
        if isinstance(layer, LateralFusion) and "cif" in layer._modules:
            layer.interaction = layer._modules.pop("cif")
    # Conversion exports inference state, so legacy training losses are unnecessary.
    if hasattr(model, "criterion"):
        del model.criterion

    head_hash = None
    if head is not None:
        replacement = torch.load(head, map_location="cpu", weights_only=True)
        if replacement["base_sha256"] != weights_hash:
            raise ValueError("The supplied classification head was fitted to a different checkpoint")
        parameters = dict(model.named_parameters())
        for name, value in replacement["head"].items():
            target = parameters[name]
            if target.shape != value.shape:
                raise ValueError(f"Classification head parameter shape differs at {name}")
            target.copy_(value)
        head_hash = sha256(head)

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        checkpoint_path = Path(temporary) / "converted.pt"
        torch.save({
            "model": model,
            "epoch": checkpoint.get("epoch"),
            "source_checkpoint_sha256": weights_hash,
            "source_head_sha256": head_hash,
        }, checkpoint_path)
        checkpoint_path.rename(output)
    print(f"Converted {weights_hash} to {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", required=True, type=Path, help="Trusted local legacy checkpoint")
    parser.add_argument("--head", type=Path, help="Optional matching archived classification-head state")
    parser.add_argument("--output", required=True, type=Path, help="New model checkpoint")
    args = parser.parse_args()
    convert(args.weights, args.output, args.head)


if __name__ == "__main__":
    main()
