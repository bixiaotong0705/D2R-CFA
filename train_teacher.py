"""Train one three-channel RGB or infrared teacher for D2R-CFA."""

import argparse
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from unittest.mock import patch

BACKEND = Path(__file__).resolve().parent / "vendor" / "detector"


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", type=Path, default=BACKEND)
    parser.add_argument("--task", choices=("obb", "detect"), required=True)
    parser.add_argument("--data", type=Path, required=True, help="YOLO dataset YAML for one modality")
    parser.add_argument("--device", default="0", help="A single CUDA device index, or cpu")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--project", type=Path, default=Path("teachers"))
    parser.add_argument("--name", required=True)
    args = parser.parse_args(argv)
    if args.device != "cpu" and not args.device.isdecimal():
        parser.error("--device must be a single CUDA index or cpu")
    if not args.data.is_file():
        parser.error(f"File not found: {args.data}")
    output = (args.project / args.name).resolve()
    if output.exists():
        parser.error(f"Run directory already exists: {output}")

    source = (args.backend / "teacherTraining").resolve()
    if not (source / "ultralytics" / "__init__.py").is_file():
        parser.error(f"Teacher runtime not found under {source}")
    if "ultralytics" in sys.modules:
        parser.error("Run teacher training in a separate Python process")
    sys.path.insert(0, str(source))
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    os.environ.setdefault("YOLO_AUTOINSTALL", "false")

    import torch
    from ultralytics.data import utils as data_utils
    from ultralytics.models.yolo.detect import DetectionTrainer
    from ultralytics.models.yolo.obb import OBBTrainer
    from ultralytics.utils import checks

    base_trainer = OBBTrainer if args.task == "obb" else DetectionTrainer
    model_name = "yolov8m-obb.yaml" if args.task == "obb" else "yolov8m.yaml"
    model = source / "ultralytics" / "cfg" / "models" / "v8" / model_name

    class TeacherTrainer(base_trainer):
        def get_validator(self):
            validator = super().get_validator()
            validator.args.augment = False
            return validator

        def final_eval(self):
            # The pinned trainer reloads the checkpoints it just wrote via torch.load.
            native_paths = {self.last.resolve(), self.best.resolve()}
            original_load = torch.load

            def load_run_checkpoint(file, *load_args, **load_kwargs):
                if isinstance(file, (str, Path)) and Path(file).resolve() in native_paths:
                    load_kwargs.setdefault("weights_only", False)
                return original_load(file, *load_args, **load_kwargs)

            with patch.object(torch, "load", load_run_checkpoint):
                return super().final_eval()

    overrides = dict(
        model=str(model), data=str(args.data.resolve()), device=args.device,
        epochs=args.epochs, batch=args.batch, imgsz=args.imgsz, workers=args.workers,
        rect=args.task == "obb", optimizer="auto", lr0=0.001, seed=0, amp=False,
        augment=True, pretrained=False, patience=0, plots=False, conf=0.25, iou=0.7,
        project=str(output.parent), name=output.name, exist_ok=False,
    )
    with (
        patch.object(data_utils, "check_font", lambda *args, **kwargs: None),
        patch.object(checks, "check_pip_update_available", lambda *args, **kwargs: False),
    ):
        TeacherTrainer(overrides=overrides).train()


if __name__ == "__main__":
    main()
