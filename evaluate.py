"""Evaluate a trusted DroneVehicle checkpoint with one forward per pair."""

import argparse
import functools
import hashlib
import json
import os
from collections.abc import Sequence
from pathlib import Path
from unittest.mock import patch

VENDOR = Path(__file__).resolve().parent / "vendor"


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", type=Path, default=VENDOR / "detector")
    parser.add_argument("--fusion-source", type=Path, default=VENDOR / "fusion")
    parser.add_argument("--sampling-source", type=Path, default=VENDOR / "sampling")
    parser.add_argument("--data", type=Path, required=True, help="Local DroneVehicle dataset YAML")
    parser.add_argument("--weights", type=Path, required=True, help="Trusted checkpoint from train.py")
    parser.add_argument("--device", default="0", help="A single CUDA device index, or cpu")
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--half", action="store_true", help="Use the historical CUDA FP16 evaluation mode")
    parser.add_argument("--modality", choices=("paired", "rgb", "ir"), help="Select the input for an untagged checkpoint")
    parser.add_argument("--project", type=Path, default=Path("evaluations"))
    parser.add_argument("--name", default="dronevehicle")
    args = parser.parse_args(argv)
    if args.device != "cpu" and not args.device.isdecimal():
        parser.error("--device must be a single CUDA index or cpu")
    if args.device == "cpu" and args.half:
        parser.error("--half requires a CUDA device")
    if min(args.imgsz, args.batch) < 1 or args.workers < 0:
        parser.error("Image size and batch must be positive. Workers must be nonnegative.")
    for path in (args.data, args.weights):
        if not path.is_file():
            parser.error(f"File not found: {path}")
    output = (args.project / args.name).resolve()
    if output.exists():
        parser.error(f"Evaluation directory already exists: {output}")

    os.environ.setdefault("YOLO_AUTOINSTALL", "false")
    import torch

    from d2r_cfa.eval_metrics import evaluation_details
    from d2r_cfa.models import configure_backend

    configure_backend(args.backend, args.fusion_source, args.sampling_source)
    from ultralytics.data import utils as data_utils
    from ultralytics.engine import validator as engine
    from ultralytics.models.yolo.obb import OBBValidator

    with args.weights.open("rb") as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
        stream.seek(0)
        checkpoint = torch.load(stream, map_location="cpu", weights_only=False)
    model = (checkpoint.get("ema") or checkpoint["model"]).float().eval().requires_grad_(False)
    modality = args.modality or checkpoint.get("input_modality", "paired")
    if modality in ("rgb", "ir"):
        from d2r_cfa.refit import model_input

        def select_modality(_module, inputs):
            return (model_input(inputs[0], modality),)

        model.register_forward_pre_hook(select_modality)
    options = dict(
        task="obb", data=str(args.data.resolve()), device=args.device, split=args.split,
        imgsz=args.imgsz, batch=args.batch, workers=args.workers, ch=6, half=args.half,
        rect=True, augment=False, conf=0.25, iou=0.70, max_det=300, plots=False,
    )
    validator = OBBValidator(args=options, save_dir=output)
    native_print_results = validator.print_results

    def print_results():
        validator.args.plots = False
        return native_print_results()

    # The legacy validation path always attempts plotting, even with plots=False.
    with (
        patch.object(data_utils, "check_font", lambda *args, **kwargs: None),
        patch.object(engine, "AutoBackend", functools.partial(engine.AutoBackend, fuse=False)),
        patch.object(validator, "plot_val_samples", lambda *args, **kwargs: None),
        patch.object(validator, "plot_predictions", lambda *args, **kwargs: None),
        patch.object(validator, "print_results", print_results),
    ):
        metrics = validator(model=model)

    report = {
        "checkpoint_sha256": digest.hexdigest(),
        "split": args.split,
        "input_modality": modality,
        "images": validator.seen,
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "options": options,
        "metrics": {key: float(value) for key, value in metrics.items()},
        **evaluation_details(validator, overlap="probiou"),
    }
    (output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
