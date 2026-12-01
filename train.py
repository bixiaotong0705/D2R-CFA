"""Train the six-channel D2R-CFA detector on DroneVehicle."""

import argparse
import hashlib
import json
import os
from collections.abc import Sequence
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent
VENDOR = ROOT / "vendor"


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main(argv: Sequence[str] | None = None) -> None:
    variants = json.loads((ROOT / "configs" / "dronevehicle-variants.json").read_text(encoding="utf-8"))
    variants["external-donor"] = json.loads(
        (ROOT / "configs" / "dronevehicle-external-donor.json").read_text(encoding="utf-8")
    )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", type=Path, default=VENDOR / "detector")
    parser.add_argument("--fusion-source", type=Path, default=VENDOR / "fusion")
    parser.add_argument("--sampling-source", type=Path, default=VENDOR / "sampling")
    parser.add_argument("--variant", choices=variants, default="full", help="DroneVehicle architecture and training preset")
    parser.add_argument("--data", type=Path, required=True, help="Local DroneVehicle dataset YAML")
    parser.add_argument("--teacher-rgb", type=Path, help="Trusted RGB OBB checkpoint for DTFD")
    parser.add_argument("--teacher-ir", type=Path, help="Trusted infrared OBB checkpoint for DTFD")
    parser.add_argument("--class-stats", type=Path, help="Census of the training labels for ICLR")
    parser.add_argument("--device", default="0", help="A single CUDA device index, or cpu")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--workers", type=int, help="Override the variant's archived worker count")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--project", type=Path, default=Path("runs"))
    parser.add_argument("--name")
    args = parser.parse_args(argv)
    variant = variants[args.variant]
    external_donor = args.variant == "external-donor"
    args.workers = variant["workers"] if args.workers is None else args.workers
    args.name = args.name or ("dronevehicle" if args.variant == "full" else f"dronevehicle-{args.variant}")
    if args.device != "cpu" and not args.device.isdecimal():
        parser.error("--device must be a single CUDA index or cpu")
    if min(args.epochs, args.batch, args.imgsz) < 1 or min(args.workers, args.seed) < 0:
        parser.error("Epochs, batch and image size must be positive. Workers and seed must be nonnegative.")
    files = [args.data]
    if variant["dtfd"]:
        if args.teacher_rgb is None or args.teacher_ir is None:
            parser.error("DTFD requires --teacher-rgb and --teacher-ir")
        files.extend((args.teacher_rgb, args.teacher_ir))
    if variant["iclr"]:
        if args.class_stats is None:
            parser.error("ICLR requires --class-stats")
        files.append(args.class_stats)
    for path in files:
        if not path.is_file():
            parser.error(f"File not found: {path}")
    if (args.project / args.name).exists():
        parser.error(f"Run directory already exists: {args.project / args.name}")

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    os.environ.setdefault("YOLO_AUTOINSTALL", "false")
    import torch

    from d2r_cfa.losses import DRONEVEHICLE_CLASSES, PairDiscriminationBCE, weights_from_census
    from d2r_cfa.models import build_donor, build_model, configure_backend

    configure_backend(args.backend, args.fusion_source, args.sampling_source)
    from ultralytics.data import utils as data_utils
    from ultralytics.engine import trainer as engine
    from ultralytics.models.yolo.obb import OBBTrainer
    from ultralytics.utils import checks

    if variant["iclr"]:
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
            if external_donor:
                return build_donor(args.backend, args.fusion_source, args.sampling_source)
            return build_model(
                args.backend, args.fusion_source, args.sampling_source,
                calf=variant["calf"], dcsa=variant["dcsa"], verbose=verbose,
            )

        def get_validator(self):
            validator = super().get_validator()
            validator.args.augment = False
            # The pinned validator otherwise plots even when plots is disabled.
            validator.plot_val_samples = lambda *args, **kwargs: None
            validator.plot_predictions = lambda *args, **kwargs: None
            native_print_results = validator.print_results

            def print_results():
                validator.args.plots = False
                return native_print_results()

            validator.print_results = print_results
            self.loss_names = ("box_loss", "cls_loss", "dfl_loss")
            if self.FIA:
                self.loss_names += ("lif_loss",)
            if variant["dtfd"]:
                self.loss_names += ("im_loss", "cm_loss")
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

    teacher_settings = {"Distillation": None}
    teacher_digests = {}
    if variant["dtfd"]:
        teacher_settings.update(Distillation="MultiDistillation", distill_weight=0.8, loss_type="CWD", online=False)
        for modality, path in (("RGB", args.teacher_rgb), ("IR", args.teacher_ir)):
            checkpoint = torch.load(path, map_location="cpu", weights_only=False)
            teacher = checkpoint.get("ema") or checkpoint["model"]
            teacher_settings[f"Teacher_Model_{modality}"] = teacher.float().eval().requires_grad_(False)
            teacher_digests[modality.lower()] = file_sha256(path)

    def record_training(trainer) -> None:
        if variant["iclr"]:
            criterion = trainer.model.init_criterion()
            criterion.bce = PairDiscriminationBCE(weights, True, 0.1).to(trainer.device)
            trainer.model.criterion = criterion
            (trainer.save_dir / "class-census.json").write_text(
                json.dumps(census, indent=2) + "\n", encoding="utf-8"
            )
        report = {
            "variant": args.variant,
            "preset": variant,
            "data_yaml_sha256": file_sha256(args.data),
            "teacher_sha256": teacher_digests,
            "student_parameters": sum(parameter.numel() for parameter in trainer.model.parameters()),
            "optimizer": type(trainer.optimizer).__name__,
            "optimizer_groups": [
                {key: value for key, value in group.items() if key != "params"}
                for group in trainer.optimizer.param_groups
            ],
            "effective_args": vars(trainer.args),
        }
        (trainer.save_dir / "run-config.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    model_config = "yolov8_LIF_obb.yaml" if external_donor else "yolov8_obb_fusion.yaml"
    overrides = dict(
        model=str((args.backend / "model_yaml_obb" / model_config).resolve()),
        data=str(args.data.resolve()), epochs=args.epochs, batch=args.batch, imgsz=args.imgsz,
        workers=args.workers, seed=args.seed, device=args.device, amp=False, rect=False,
        optimizer="auto", lr0=0.001, augment=True, plots=False, pretrained=False,
        patience=0, project=str(args.project.resolve()), name=args.name, exist_ok=False,
        **teacher_settings,
    )
    with (
        patch.object(data_utils, "check_font", lambda *args, **kwargs: None),
        patch.object(checks, "check_pip_update_available", lambda *args, **kwargs: False),
        patch.object(engine.Multimodal_Distillation_loss, "get_loss", device_aware_kd_loss),
    ):
        trainer = Trainer(overrides=overrides)
        torch.use_deterministic_algorithms(True)
        trainer.add_callback("on_train_start", record_training)
        trainer.train()


if __name__ == "__main__":
    main()
