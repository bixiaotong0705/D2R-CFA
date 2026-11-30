"""Train and evaluate the horizontal-box detector on FLIR-aligned or LLVIP."""

import argparse
import hashlib
import json
import os
from functools import partial
from pathlib import Path
from unittest.mock import patch

from .models import BACKEND, FUSION_SOURCE, SAMPLING_SOURCE, build_model, configure_backend


CLASS_NAMES = {"flir-aligned": ("car", "person", "bicycle"), "llvip": ("person",)}


def _class_parameters(dataset, path):
    if dataset == "llvip":
        return [1.0], [-1]

    from .losses import weights_from_counts

    data = json.loads(path.read_text(encoding="utf-8"))
    names = CLASS_NAMES[dataset]
    counts, competitors = data["targets"], data["competitor"]
    if tuple(data["class_order"]) != names or len(counts) != len(names) or len(competitors) != len(names):
        raise ValueError(f"FLIR class statistics must follow the class order {names}")
    for index, other in enumerate(competitors):
        if type(other) is not int or not -1 <= other < len(names):
            raise ValueError("Competitor indices must identify a class or be -1")
        if other != -1 and (other == index or competitors[other] != index):
            raise ValueError("Competitor pairs must be reciprocal and contain distinct classes")
    return weights_from_counts(counts), competitors


def _names(model_names):
    return tuple(model_names.values() if isinstance(model_names, dict) else model_names)


def _train(args, output):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch
    from ultralytics.data import utils as data_utils
    from ultralytics.engine import trainer as engine
    from ultralytics.models.yolo.detect import DetectionTrainer
    from ultralytics.utils import checks

    from .losses import PairDiscriminationBCE

    names = CLASS_NAMES[args.dataset]
    weights, competitors = _class_parameters(args.dataset, args.class_stats)
    teacher_models = {}
    for key, path in (("Teacher_Model_RGB", args.teacher_rgb), ("Teacher_Model_IR", args.teacher_ir)):
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        teacher = checkpoint.get("ema") or checkpoint["model"]
        layers = teacher.model
        if (
            _names(teacher.names) != names
            or type(layers[-1]).__name__ != "Detect"
            or layers[0].conv.in_channels != 3
            or tuple(layers[i].cv2.conv.out_channels for i in (4, 6, 8)) != (192, 384, 576)
        ):
            raise ValueError(f"Expected a matching single-modality horizontal-box teacher at {path}")
        teacher_models[key] = teacher.float().eval().requires_grad_(False)

    original_kd_loss = engine.Multimodal_Distillation_loss.get_loss

    def device_aware_kd_loss(distillation):
        distillation.device = distillation.student_outputs_rgb[0].device
        return original_kd_loss(distillation)

    class Trainer(DetectionTrainer):
        def get_model(self, cfg=None, weights=None, verbose=True):
            if _names(self.data["names"]) != names:
                raise ValueError(f"{args.dataset} class order must be {names}")
            return build_model(
                args.backend, args.fusion_source, args.sampling_source,
                task="hbb", classes=len(names), verbose=verbose,
            )

        def get_dataloader(self, dataset_path, batch_size=16, rank=0, mode="train"):
            if args.stop_epoch is not None and mode == "val":
                return None
            return super().get_dataloader(dataset_path, batch_size, rank, mode)

        def get_validator(self):
            validator = super().get_validator()
            validator.args.augment = False
            self.loss_names = ("box_loss", "cls_loss", "dfl_loss", "im_loss", "cm_loss")
            return validator

        def validate(self):
            if args.stop_epoch is not None:
                return {}, 0.0
            # The pinned validator plots its first batches even with plots=False.
            with (
                patch.object(self.validator, "plot_val_samples"),
                patch.object(self.validator, "plot_predictions"),
            ):
                return super().validate()

        def final_eval(self):
            # The evaluation command scores the selected checkpoint separately.
            pass

    def prepare_training(trainer):
        torch.use_deterministic_algorithms(True)
        trainer.distillation_loss.requires_grad_(False)
        criterion = trainer.model.init_criterion()
        criterion.bce = PairDiscriminationBCE(weights, competitors=competitors).to(trainer.device)
        trainer.model.criterion = criterion
        if args.stop_epoch is not None:
            trainer.metrics, trainer.fitness, trainer.best_fitness = {}, 0.0, 1.0

    def stop_after_epoch(trainer):
        if trainer.epoch + 1 == args.stop_epoch:
            trainer.stop = True

    model_yaml = args.backend / "model_yaml" / "yolov8_naive_add.yaml"
    overrides = dict(
        model=str(model_yaml.resolve()), data=str(args.data.resolve()), task="detect", ch=6,
        project=str(output.parent), name=output.name, exist_ok=False, imgsz=args.imgsz,
        batch=args.batch, epochs=args.epochs, workers=args.workers, device=args.device,
        seed=0, deterministic=True, amp=False, rect=False, optimizer="auto", lr0=0.001,
        augment=args.dataset == "llvip", pretrained=False, plots=False, patience=0,
        val=args.stop_epoch is None, save=True, conf=0.25, iou=0.70, max_det=300,
        Distillation="MultiDistillation", distill_weight=0.8, loss_type="CWD", online=False,
        **teacher_models,
    )
    with (
        patch.object(data_utils, "check_font", return_value=None),
        patch.object(checks, "check_pip_update_available", return_value=False),
        patch.object(engine.Multimodal_Distillation_loss, "get_loss", device_aware_kd_loss),
    ):
        trainer = Trainer(overrides=overrides)
        trainer.add_callback("on_train_start", prepare_training)
        if args.stop_epoch is not None:
            trainer.add_callback("on_fit_epoch_end", stop_after_epoch)
        trainer.train()


def _evaluate(args, output):
    import torch
    from ultralytics.data import utils as data_utils
    from ultralytics.engine import validator as engine
    from ultralytics.models.yolo.detect import DetectionValidator

    with args.weights.open("rb") as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
        stream.seek(0)
        checkpoint = torch.load(stream, map_location="cpu", weights_only=False)
    model = (checkpoint.get("ema") or checkpoint["model"]).float().eval().requires_grad_(False)
    if _names(model.names) != CLASS_NAMES[args.dataset] or type(model.model[-1]).__name__ != "Detect":
        raise ValueError(f"Expected a {args.dataset} horizontal-box detector checkpoint")
    options = dict(
        data=str(args.data.resolve()), device=args.device, task="detect", ch=6,
        mode="val", split=args.split, imgsz=args.imgsz, batch=args.batch, workers=args.workers,
        rect=True, half=False, conf=0.25, iou=0.70, max_det=300, plots=False, augment=False,
    )
    validator = DetectionValidator(args=options, save_dir=output)
    with (
        patch.object(data_utils, "check_font", return_value=None),
        patch.object(engine, "AutoBackend", partial(engine.AutoBackend, fuse=False)),
        patch.object(validator, "plot_val_samples"),
        patch.object(validator, "plot_predictions"),
    ):
        metrics = validator(model=model)
    report = {
        "dataset": args.dataset,
        "checkpoint_sha256": digest.hexdigest(),
        "split": args.split,
        "images": validator.seen,
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "options": options,
        "metrics": {key: float(value) for key, value in metrics.items()},
    }
    (output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train")
    evaluate = commands.add_parser("evaluate")
    for command in (train, evaluate):
        command.add_argument("--dataset", choices=CLASS_NAMES, required=True)
        command.add_argument("--data", type=Path, required=True, help="Local dataset YAML")
        command.add_argument("--backend", type=Path, default=BACKEND)
        command.add_argument("--fusion-source", type=Path, default=FUSION_SOURCE)
        command.add_argument("--sampling-source", type=Path, default=SAMPLING_SOURCE)
        command.add_argument("--device", default="0", help="A single CUDA index or cpu")
        command.add_argument("--imgsz", type=int)
        command.add_argument("--batch", type=int)
        command.add_argument("--workers", type=int, default=0)
        command.add_argument("--name")
    train.add_argument("--project", type=Path, default=Path("runs"))
    train.add_argument("--teacher-rgb", type=Path, required=True, help="Trusted RGB teacher checkpoint")
    train.add_argument("--teacher-ir", type=Path, required=True, help="Trusted infrared teacher checkpoint")
    train.add_argument("--class-stats", type=Path, help="FLIR training-only class statistics JSON")
    train.add_argument("--epochs", type=int, help="Length of the learning-rate schedule")
    train.add_argument("--stop-epoch", type=int, help="Freeze this epoch and skip training validation (LLVIP default: 37)")
    evaluate.add_argument("--project", type=Path, default=Path("evaluations"))
    evaluate.add_argument("--weights", type=Path, required=True, help="Trusted checkpoint from training")
    evaluate.add_argument("--split", choices=("val", "test"), help="Evaluation split (LLVIP: test, FLIR-aligned: val)")
    args = parser.parse_args(argv)

    llvip = args.dataset == "llvip"
    training = args.command == "train"
    if args.device != "cpu" and not args.device.isdecimal():
        parser.error("--device must be a single CUDA index or cpu")
    if args.imgsz is None:
        args.imgsz = 1280 if llvip else 640
    if args.batch is None:
        args.batch = (2 if llvip else 8) if training else 1
    if args.imgsz < 1 or args.batch < 1 or args.workers < 0:
        parser.error("--imgsz and --batch must be positive and --workers nonnegative")
    if training:
        if args.epochs is None:
            args.epochs = 100 if llvip else 200
        if args.epochs < 1:
            parser.error("--epochs must be positive")
        if llvip and args.stop_epoch is None:
            if args.epochs < 37:
                parser.error("LLVIP schedules shorter than 37 epochs require an explicit --stop-epoch")
            args.stop_epoch = 37
        if args.stop_epoch is not None and not 1 <= args.stop_epoch <= args.epochs:
            parser.error("--stop-epoch must be within the positive --epochs schedule")
        if not llvip and args.class_stats is None:
            parser.error("FLIR training requires --class-stats")
        paths = (args.teacher_rgb, args.teacher_ir, args.class_stats)
    else:
        if args.split is None:
            args.split = "test" if llvip else "val"
        paths = (args.weights,)
    for path in (args.data, *paths):
        if path is not None and not path.is_file():
            parser.error(f"File not found: {path}")
    output = (args.project / (args.name or args.dataset)).resolve()
    if output.exists():
        parser.error(f"Output directory already exists: {output}")

    configure_backend(args.backend, args.fusion_source, args.sampling_source)
    if training:
        _train(args, output)
    else:
        _evaluate(args, output)


if __name__ == "__main__":
    main()
