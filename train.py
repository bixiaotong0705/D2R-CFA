"""Train the six-channel D2R-CFA detector on DroneVehicle."""

import argparse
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
    parser.add_argument("--teacher-rgb", type=Path, required=True, help="Trusted RGB OBB checkpoint")
    parser.add_argument("--teacher-ir", type=Path, required=True, help="Trusted infrared OBB checkpoint")
    parser.add_argument("--class-stats", type=Path, required=True, help="Census of the training labels")
    parser.add_argument("--device", default="0", help="A single CUDA device index, or cpu")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--project", type=Path, default=Path("runs"))
    parser.add_argument("--name", default="dronevehicle")
    args = parser.parse_args(argv)
    if args.device != "cpu" and not args.device.isdecimal():
        parser.error("--device must be a single CUDA index or cpu")
    for path in (args.data, args.teacher_rgb, args.teacher_ir, args.class_stats):
        if not path.is_file():
            parser.error(f"File not found: {path}")
    if (args.project / args.name).exists():
        parser.error(f"Run directory already exists: {args.project / args.name}")

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    os.environ.setdefault("YOLO_AUTOINSTALL", "false")
    import torch

    from d2r_cfa.losses import DRONEVEHICLE_CLASSES, PairDiscriminationBCE, weights_from_census
    from d2r_cfa.models import build_model, configure_backend

    configure_backend(args.backend, args.fusion_source, args.sampling_source)
    from ultralytics.data import utils as data_utils
    from ultralytics.engine import trainer as engine
    from ultralytics.models.yolo.obb import OBBTrainer
    from ultralytics.utils import checks

    weights, census = weights_from_census(json.loads(args.class_stats.read_text(encoding="utf-8")))
    original_kd_loss = engine.Multimodal_Distillation_loss.get_loss

    def device_aware_kd_loss(distillation):
        distillation.device = distillation.student_outputs_rgb[0].device
        return original_kd_loss(distillation)

    class Trainer(OBBTrainer):
        def get_model(self, cfg=None, weights=None, verbose=True):
            names = self.data["names"]
            names = [names[index] for index in range(len(names))] if isinstance(names, dict) else list(names)
            if tuple(names) != DRONEVEHICLE_CLASSES:
                raise ValueError(f"DroneVehicle class order must be {DRONEVEHICLE_CLASSES}")
            return build_model(args.backend, args.fusion_source, args.sampling_source, verbose=verbose)

        def get_validator(self):
            validator = super().get_validator()
            validator.args.augment = False
            # The pinned validator otherwise plots even when plots is disabled.
            validator.plot_val_samples = lambda *args, **kwargs: None
            validator.plot_predictions = lambda *args, **kwargs: None
            self.loss_names = ("box_loss", "cls_loss", "dfl_loss", "im_loss", "cm_loss")
            return validator

        def final_eval(self):
            # The pinned trainer reloads the checkpoints it just wrote via torch.load.
            # Limit the compatibility override to those trusted files.
            native_paths = {self.last.resolve(), self.best.resolve()}
            original_load = torch.load

            def load_run_checkpoint(file, *load_args, **load_kwargs):
                if isinstance(file, (str, Path)) and Path(file).resolve() in native_paths:
                    load_kwargs.setdefault("weights_only", False)
                return original_load(file, *load_args, **load_kwargs)

            with patch.object(torch, "load", load_run_checkpoint):
                return super().final_eval()

    def install_classification_loss(trainer) -> None:
        criterion = trainer.model.init_criterion()
        criterion.bce = PairDiscriminationBCE(weights, True, 0.1).to(trainer.device)
        trainer.model.criterion = criterion
        (trainer.save_dir / "class-census.json").write_text(
            json.dumps(census, indent=2) + "\n", encoding="utf-8"
        )

    teachers = {}
    for key, path in (("Teacher_Model_RGB", args.teacher_rgb), ("Teacher_Model_IR", args.teacher_ir)):
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        teacher = checkpoint.get("ema") or checkpoint["model"]
        teachers[key] = teacher.float().eval().requires_grad_(False)

    overrides = dict(
        model=str((args.backend / "model_yaml_obb" / "yolov8_obb_fusion.yaml").resolve()),
        data=str(args.data.resolve()), epochs=args.epochs, batch=args.batch, imgsz=args.imgsz,
        workers=args.workers, seed=0, device=args.device, amp=False, rect=False,
        optimizer="auto", lr0=0.001, augment=True, plots=False, pretrained=False,
        patience=0, project=str(args.project.resolve()), name=args.name, exist_ok=False,
        Distillation="MultiDistillation", distill_weight=0.8, loss_type="CWD", online=False,
        **teachers,
    )
    torch.use_deterministic_algorithms(True)
    with (
        patch.object(data_utils, "check_font", lambda *args, **kwargs: None),
        patch.object(checks, "check_pip_update_available", lambda *args, **kwargs: False),
        patch.object(engine.Multimodal_Distillation_loss, "get_loss", device_aware_kd_loss),
    ):
        trainer = Trainer(overrides=overrides)
        trainer.add_callback("on_train_start", install_classification_loss)
        trainer.train()


if __name__ == "__main__":
    main()
