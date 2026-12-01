"""Train and evaluate the horizontal-box detector on FLIR-aligned or LLVIP."""

import argparse
import hashlib
import json
import os
from contextlib import ExitStack, contextmanager
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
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


@contextmanager
def _without_validation_plots(validator):
    native_print = validator.print_results

    def print_results():
        validator.args.plots = False
        return native_print()

    # The pinned validation loop otherwise plots even when plots=False.
    with (
        patch.object(validator, "plot_val_samples"),
        patch.object(validator, "plot_predictions"),
        patch.object(validator, "print_results", print_results),
    ):
        yield


def _train(args, output):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch
    from torch import distributed as dist
    from ultralytics.data import utils as data_utils
    from ultralytics.engine import trainer as engine
    from ultralytics.models.yolo.detect import DetectionTrainer
    from ultralytics.utils import checks
    from ultralytics.utils.torch_utils import de_parallel

    from .eval_metrics import evaluation_details
    from .hbb_ddp import student_only_parallel, synchronize_projections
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

    distillation_type = engine.Multimodal_Distillation_loss
    native_init, native_loss = distillation_type.__init__, distillation_type.get_loss

    def initialize_distillation(distillation, student_model, *args, **kwargs):
        native_init(distillation, de_parallel(student_model), *args, **kwargs)

    def device_aware_loss(distillation):
        distillation.device = distillation.student_outputs_rgb[0].device
        return native_loss(distillation)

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
            if args.distributed:
                torch.cuda.empty_cache()
            try:
                with _without_validation_plots(self.validator):
                    metrics, fitness = super().validate()
                report = {
                    "epoch": self.epoch + 1,
                    "fitness": float(fitness),
                    "split": "val",
                    "images": self.validator.seen,
                    "batch": self.test_loader.batch_size,
                    "half": self.validator.args.half,
                    "rect": self.test_loader.dataset.rect,
                    "metrics": {key: float(value) for key, value in metrics.items()},
                    **evaluation_details(self.validator, overlap="iou"),
                }
                with (self.save_dir / "validation-details.jsonl").open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(report) + "\n")
                return metrics, fitness
            finally:
                if args.distributed:
                    torch.cuda.empty_cache()

        def save_model(self):
            last, best = self.last, self.best
            self.last, self.best = last.with_suffix(".partial"), best.with_suffix(".partial")
            try:
                super().save_model()
                if self.best_fitness == self.fitness:
                    self.best.replace(best)
                self.last.replace(last)
            finally:
                self.last, self.best = last, best
                if args.distributed:
                    torch.cuda.empty_cache()

        def final_eval(self):
            # The evaluation command scores the selected checkpoint separately.
            pass

    def prepare_training(trainer):
        torch.use_deterministic_algorithms(True)
        if args.distributed:
            synchronize_projections(trainer)
        trainer.distillation_loss.requires_grad_(False)
        student = de_parallel(trainer.model)
        criterion = student.init_criterion()
        criterion.bce = PairDiscriminationBCE(weights, competitors=competitors).to(trainer.device)
        student.criterion = criterion
        if args.stop_epoch is not None:
            trainer.metrics, trainer.fitness, trainer.best_fitness = {}, 0.0, 1.0

    def stop_after_epoch(trainer):
        if trainer.epoch + 1 == args.stop_epoch:
            trainer.stop = True

    model_yaml = args.backend / "model_yaml" / "yolov8_naive_add.yaml"
    overrides = dict(
        model=str(model_yaml.resolve()), data=str(args.data.resolve()), task="detect", ch=6,
        project=str(output.parent), name=output.name, exist_ok=args.distributed, imgsz=args.imgsz,
        batch=args.batch, epochs=args.epochs, workers=args.workers, device=args.device,
        seed=0, deterministic=True, amp=False, rect=False, optimizer="auto", lr0=0.001,
        augment=args.dataset == "llvip", pretrained=False, plots=False, patience=0,
        val=args.stop_epoch is None, save=True, conf=0.25, iou=0.70, max_det=300,
        Distillation="MultiDistillation", distill_weight=0.8, loss_type="CWD", online=False,
        **teacher_models,
    )
    try:
        with ExitStack() as patches:
            patches.enter_context(patch.object(data_utils, "check_font", return_value=None))
            patches.enter_context(patch.object(checks, "check_pip_update_available", return_value=False))
            patches.enter_context(patch.object(distillation_type, "get_loss", device_aware_loss))
            if args.distributed:
                teachers = tuple(teacher_models.values())
                patches.enter_context(patch.object(engine, "nn", student_only_parallel(teachers)))
                patches.enter_context(patch.object(distillation_type, "__init__", initialize_distillation))
            trainer = Trainer(overrides=overrides)
            trainer.add_callback("on_train_start", prepare_training)
            if args.stop_epoch is not None:
                trainer.add_callback("on_fit_epoch_end", stop_after_epoch)
            trainer.train()
    finally:
        if args.distributed and dist.is_initialized():
            dist.destroy_process_group()


def _evaluate(args, output):
    import torch
    from ultralytics.data import utils as data_utils
    from ultralytics.engine import validator as engine
    from ultralytics.models.yolo.detect import DetectionValidator

    from .eval_metrics import evaluation_details

    with args.weights.open("rb") as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
        stream.seek(0)
        checkpoint = torch.load(stream, map_location="cpu", weights_only=False)
    model = (checkpoint.get("ema") or checkpoint["model"]).float().eval().requires_grad_(False)
    checkpoint_epoch = checkpoint.get("epoch", -1)
    if _names(model.names) != CLASS_NAMES[args.dataset] or type(model.model[-1]).__name__ != "Detect":
        raise ValueError(f"Expected a {args.dataset} horizontal-box detector checkpoint")
    options = dict(
        data=str(args.data.resolve()), device=args.device, task="detect", ch=6,
        mode="val", split=args.split, imgsz=args.imgsz, batch=args.batch, workers=args.workers,
        rect=True, half=args.half, conf=0.25, iou=0.70, max_det=300, plots=False, augment=False,
    )
    validator_type = DetectionValidator
    if args.edge_vote:
        from .llvip_vote import EdgeVoteValidator

        validator_type = EdgeVoteValidator
    validator = validator_type(args=options, save_dir=output)
    with (
        patch.object(data_utils, "check_font", return_value=None),
        patch.object(engine, "AutoBackend", partial(engine.AutoBackend, fuse=False)),
        _without_validation_plots(validator),
    ):
        metrics = validator(model=model)
    report = {
        "dataset": args.dataset,
        "checkpoint_sha256": digest.hexdigest(),
        "checkpoint_epoch": checkpoint_epoch + 1 if checkpoint_epoch >= 0 else None,
        "split": args.split,
        "images": validator.seen,
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "postprocessing": "four-edge vote" if args.edge_vote else "native NMS",
        "options": options,
        "metrics": {key: float(value) for key, value in metrics.items()},
        **evaluation_details(validator, overlap="iou"),
    }
    (output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def _distributed_rank(parser, args):
    devices = args.device.split(",")
    if len(devices) == 1:
        if args.device != "cpu" and not args.device.isdecimal():
            parser.error("--device must be a CUDA index, cpu, or two CUDA indices for FLIR training")
        if "LOCAL_RANK" in os.environ:
            parser.error("Launch single-device training or evaluation directly with python")
        return -1

    if args.command != "train" or args.dataset != "flir-aligned":
        parser.error("Two-device training is supported for FLIR-aligned only")
    if len(devices) != 2 or not all(device.isdecimal() for device in devices) or len(set(map(int, devices))) != 2:
        parser.error("Specify two distinct CUDA indices with --device, such as 0,1")
    rank = os.environ.get("RANK")
    if os.environ.get("WORLD_SIZE") != "2" or rank not in {"0", "1"} or os.environ.get("LOCAL_RANK") != rank:
        parser.error("Launch two-device training with torchrun --standalone --nproc-per-node=2")
    if args.batch % 2:
        parser.error("The global --batch must be divisible by two for FLIR-aligned DDP")
    from torch.distributed import is_nccl_available

    if not is_nccl_available():
        parser.error("FLIR-aligned DDP requires PyTorch with NCCL support")
    return int(rank)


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
        command.add_argument("--device", default="0", help="CUDA index, cpu, or two CUDA indices for FLIR training")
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
    evaluate.add_argument("--edge-vote", action="store_true", help="Refine LLVIP box edges from the same model outputs")
    evaluate.add_argument("--half", action="store_true", help="Use FP16 inference for FLIR-aligned evaluation on CUDA")
    args = parser.parse_args(argv)

    llvip = args.dataset == "llvip"
    training = args.command == "train"
    if args.imgsz is None:
        args.imgsz = 1280 if llvip else 640
    if args.batch is None:
        args.batch = (2 if llvip else 8) if training else 1
    if args.imgsz < 1 or args.batch < 1 or args.workers < 0:
        parser.error("--imgsz and --batch must be positive and --workers nonnegative")
    rank = _distributed_rank(parser, args)
    args.distributed = rank >= 0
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
        if args.edge_vote and (not llvip or args.batch != 1):
            parser.error("--edge-vote requires LLVIP evaluation with --batch 1")
        if args.half and (llvip or args.device == "cpu"):
            parser.error("--half requires FLIR-aligned evaluation on CUDA")
        paths = (args.weights,)
    for path in (args.data, *paths):
        if path is not None and not path.is_file():
            parser.error(f"File not found: {path}")
    output = (args.project / (args.name or args.dataset)).resolve()
    if rank <= 0 and output.exists():
        parser.error(f"Output directory already exists: {output}")

    with ExitStack() as runtime:
        if args.distributed and not os.environ.get("YOLO_CONFIG_DIR"):
            settings = runtime.enter_context(TemporaryDirectory(prefix=f"d2r-cfa-rank-{rank}-"))
            runtime.enter_context(patch.dict(os.environ, {"YOLO_CONFIG_DIR": settings}))
        configure_backend(args.backend, args.fusion_source, args.sampling_source)
        if rank == 0:
            try:
                output.mkdir(parents=True, exist_ok=False)
            except FileExistsError:
                parser.error(f"Output directory already exists: {output}")
        if training:
            _train(args, output)
        else:
            _evaluate(args, output)


if __name__ == "__main__":
    main()
