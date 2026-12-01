"""Profile one 640-pixel DroneVehicle inference following the paper's counting convention."""

import argparse
from contextlib import redirect_stdout
import json
from pathlib import Path
import sys

import thop
import torch

from .models import build_model


def main():
    config = Path(__file__).resolve().parents[1] / "configs" / "dronevehicle-variants.json"
    variants = json.loads(config.read_text(encoding="utf-8"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=variants, default="full")
    args = parser.parse_args()
    variant = variants[args.variant]

    torch.set_num_threads(2)
    dimensions = (1, 6, 640, 640)
    with redirect_stdout(sys.stderr), torch.inference_mode():
        model = build_model(calf=variant["calf"], dcsa=variant["dcsa"]).eval()
        macs, _ = thop.profile(model, inputs=(torch.zeros(dimensions),), verbose=False)

    # THOP misses the functional operations of these blocks at their fixed 640-pixel shapes.
    interpolation = 7 * 384 * 80**2 if variant["dcsa"] else 0
    grid = 80 + 6 * 32 * 40**2 + 16 * 4 * 80**2 if variant["dcsa"] else 0
    fusion = 2 * (384 * 80**2 + 768 * 40**2) if variant["calf"] else 0
    print(json.dumps({
        "variant": args.variant,
        "input_shape": dimensions,
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "thop_version": thop.__version__,
        "thop_macs": int(macs),
        "extra_bilinear_flops": interpolation,
        "extra_sampling_grid_flops": grid,
        "extra_fusion_flops": fusion,
        "estimated_gflops": (2 * macs + interpolation + grid + fusion) / 1e9,
        "scope": "Student forward, excluding preprocessing, NMS and optional postprocessing",
    }, indent=2))


if __name__ == "__main__":
    main()
