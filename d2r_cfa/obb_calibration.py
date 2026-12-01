"""Capture, fit and replay the single-forward DroneVehicle box refinement."""

import argparse
import functools
import gzip
import hashlib
import json
import os
from pathlib import Path
from unittest.mock import patch

import joblib
import numpy as np
from threadpoolctl import threadpool_limits
import torch
import yaml

from .eval_metrics import summarize
from .models import configure_backend


PANEL = Path(__file__).resolve().parents[1] / "configs" / "dronevehicle-calibration-panel.json"
NAMES = ("car", "truck", "feright_car", "bus", "van")


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def capture(args):
    from .obb_refinement import consensus
    from ultralytics.data import utils as data_utils
    from ultralytics.engine import validator as engine
    from ultralytics.models.yolo.obb import OBBValidator
    from ultralytics.utils.metrics import batch_probiou

    if not args.weights.is_file() or not args.data.is_file():
        raise FileNotFoundError("Provide an existing dataset YAML and trusted refit checkpoint")
    output = args.output.resolve()
    output.mkdir(parents=True)
    by_fold = {}
    data = args.data.resolve()
    native_split = args.split
    if args.split == "train-panel":
        panel = read_json(args.panel)
        if panel["split"] != "official train":
            raise ValueError("The refinement panel must come from official train")
        by_fold = {name: fold for fold, names in panel["folds"].items() for name in names}
        if len(by_fold) != sum(map(len, panel["folds"].values())):
            raise ValueError("Refinement folds overlap")
        config = yaml.safe_load(data.read_text(encoding="utf-8"))
        dataset_root = Path(config["path"])
        train = dataset_root / config["train"]
        manifest = output / "train-panel.txt"
        paths = [train / name for name in sorted(by_fold)]
        if any(not path.is_file() for path in paths):
            raise ValueError("Prepared training directory does not contain all panel images")
        manifest.write_text("".join(path.as_posix() + "\n" for path in paths), encoding="utf-8")
        config["val"] = manifest.as_posix()
        data = output / "train-panel.yaml"
        data.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
        native_split = "val"

    checkpoint = torch.load(args.weights, map_location="cpu", weights_only=False)
    model = (checkpoint.get("ema") or checkpoint["model"]).float().eval().requires_grad_(False)
    names = tuple(model.names[index] for index in range(len(model.names)))
    if names != NAMES:
        raise ValueError(f"Unexpected DroneVehicle model class order: {names}")
    seen = set()
    predictions = output / "predictions.jsonl.gz"
    native_options = {
        "task": "obb", "data": str(data), "device": args.device, "split": native_split,
        "imgsz": 640, "batch": 1, "workers": args.workers, "ch": 6, "half": False, "rect": True,
        "augment": False, "conf": 0.25, "iou": 0.70, "max_det": 300, "plots": False,
    }

    class CaptureValidator(OBBValidator):
        def postprocess(self, prediction):
            decoded = prediction[0] if isinstance(prediction, (tuple, list)) else prediction
            kept = super().postprocess(decoded.clone())
            self.center, _, self.features = consensus(kept[0], decoded, batch_probiou)
            return kept

        def update_metrics(self, preds, batch):
            name = Path(batch["im_file"][0]).name
            if name in seen or (by_fold and name not in by_fold):
                raise ValueError(f"Unexpected or repeated image: {name}")
            seen.add(name)
            gt = self._prepare_batch(0, batch)
            row = {
                "name": name,
                "target": gt["cls"].long().tolist(),
                "gt": gt["bbox"].tolist(),
                "predictions": {"center": self._prepare_pred(self.center, gt).tolist()},
                "features": self.features.tolist(),
            }
            if by_fold:
                row["fold"] = by_fold[name]
            stream.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
            super().update_metrics(preds, batch)

    validator = CaptureValidator(args=native_options, save_dir=output)
    with (
        gzip.open(predictions, "wt", encoding="utf-8", compresslevel=2) as stream,
        patch.object(data_utils, "check_font", lambda *a, **kw: None),
        patch.object(engine, "AutoBackend", functools.partial(engine.AutoBackend, fuse=False)),
        patch.object(validator, "plot_val_samples", lambda *a, **kw: None),
        patch.object(validator, "plot_predictions", lambda *a, **kw: None),
    ):
        validator(model=model)

    if len(seen) != validator.seen or (by_fold and seen != set(by_fold)):
        raise ValueError("Captured images differ from the selected split")
    write_json(output / "capture.json", {
        "split": args.split,
        "images": len(seen),
        "targets": int(validator.nt_per_class.sum()),
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "checkpoint_sha256": sha256(args.weights),
        "panel_sha256": sha256(args.panel) if by_fold else None,
        "predictions_sha256": sha256(predictions),
        "forward_passes_per_pair": 1,
    })


def read_capture(directory):
    receipt = read_json(directory / "capture.json")
    path = directory / "predictions.jsonl.gz"
    if sha256(path) != receipt["predictions_sha256"]:
        raise ValueError(f"Capture predictions do not match {directory / 'capture.json'}")
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    if (
        len(rows) != receipt["images"] or len({row["name"] for row in rows}) != len(rows)
        or sum(len(row["target"]) for row in rows) != receipt["targets"]
    ):
        raise ValueError("Capture row counts do not match its receipt")
    return rows, receipt


def native_score(views, operators):
    from ultralytics.utils.metrics import ap_per_class

    predictions = np.concatenate([view["pred"] for view in views])
    targets = np.concatenate([view["target"] for view in views])
    matches = np.concatenate([operators.match(view, view["pred"])[0] for view in views])
    if matches.any():
        _, _, p, r, f1, ap, classes, *_ = ap_per_class(
            matches, predictions[:, 4], predictions[:, 5], targets, names=dict(enumerate(NAMES)),
        )
    else:
        p, r, f1, ap, classes = (), (), (), (), ()
    return summarize(
        NAMES, ap, classes, p, r, f1, matches, predictions[:, 5], targets,
        overlap="probiou", confidence=0.25,
    )


def refine(rows, fitted, operators, *, oriented):
    ranked = [operators.view_for_scoring(row, "center", fitted["ranker"], .25) for row in rows]
    if not any(len(view["pred"]) for view in ranked):
        return ranked
    size_only = operators.corrected(ranked, fitted["linear_geometry"], "size", .5)
    coupled = operators.reorder(size_only, fitted["factorized_ranker"], .25)
    if not oriented:
        return coupled
    deltas = operators.corrections(coupled, fitted["oriented_geometry"])
    return operators.apply(coupled, deltas, .5, 0.0)


def fit(args):
    from . import obb_refinement as ops

    rows, receipt = read_capture(args.capture)
    if receipt["split"] != "train-panel":
        raise ValueError("Fit uses the official training panel only")
    by_fold = {fold: [row for row in rows if row.get("fold") == fold] for fold in ("fit", "hold")}
    panel = read_json(args.panel)
    if (
        receipt["panel_sha256"] != sha256(args.panel)
        or len(by_fold["fit"]) != 720 or len(by_fold["hold"]) != 240
        or any({row["name"] for row in by_fold[key]} != set(panel["folds"][key]) for key in by_fold)
    ):
        raise ValueError("Capture must match the fixed 720/240 DroneVehicle training panel")

    training, holdout = by_fold["fit"], by_fold["hold"]
    ranker, _ = ops.fit_ranker(training, "center")
    ranked = [ops.view_for_scoring(row, "center", ranker, .25) for row in training]
    linear = ops.fit_geometry(ranked)
    size_only = ops.corrected(ranked, linear, "size", .5)
    factorized, _ = ops.fit_models(size_only)
    coupled = ops.reorder(size_only, factorized, .25)
    oriented, _ = ops.fit_oriented_geometry(coupled)
    fitted = {
        "ranker": ranker, "linear_geometry": linear,
        "factorized_ranker": factorized, "oriented_geometry": oriented,
    }

    holdout_coupled = native_score(refine(holdout, fitted, ops, oriented=False), ops)
    holdout_oriented = native_score(refine(holdout, fitted, ops, oriented=True), ops)
    args.output.mkdir(parents=True)
    model_file = args.output / "refinement.joblib"
    joblib.dump(fitted, model_file, compress=3)
    write_json(args.output / "fit.json", {
        "checkpoint_sha256": receipt["checkpoint_sha256"],
        "panel_sha256": receipt["panel_sha256"],
        "predictions_sha256": receipt["predictions_sha256"],
        "model_sha256": sha256(model_file),
        "fit_images": len(training),
        "holdout_images": len(holdout),
        "holdout_coupled": holdout_coupled,
        "holdout_oriented": holdout_oriented,
    })


def score(args):
    from . import obb_refinement as ops

    rows, receipt = read_capture(args.capture)
    if receipt["split"] not in ("val", "test"):
        raise ValueError("Score a captured official val or test split")
    fitted = read_json(args.fit / "fit.json")
    model_file = args.fit / "refinement.joblib"
    if sha256(model_file) != fitted["model_sha256"] or fitted["checkpoint_sha256"] != receipt["checkpoint_sha256"]:
        raise ValueError("Refinement artifacts or detector checkpoint do not match their receipt")
    views = refine(rows, joblib.load(model_file), ops, oriented=args.method == "oriented")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, {**receipt, "method": args.method, "refinement_sha256": sha256(model_file),
                             "details": native_score(views, ops)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    collector = actions.add_parser("capture")
    collector.add_argument("--data", required=True, type=Path)
    collector.add_argument("--weights", required=True, type=Path, help="Trusted refined classification checkpoint")
    collector.add_argument("--split", choices=("train-panel", "val", "test"), required=True)
    collector.add_argument("--device", default="0")
    collector.add_argument("--workers", default=0, type=int)
    collector.add_argument("--panel", type=Path, default=PANEL)
    fitter = actions.add_parser("fit")
    fitter.add_argument("--capture", required=True, type=Path)
    fitter.add_argument("--panel", type=Path, default=PANEL)
    scorer = actions.add_parser("score")
    scorer.add_argument("--capture", required=True, type=Path)
    scorer.add_argument("--fit", required=True, type=Path, help="Trusted local output of the fit stage")
    scorer.add_argument("--method", choices=("coupled", "oriented"), default="oriented")
    for action in (collector, fitter, scorer):
        action.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    os.environ.setdefault("YOLO_AUTOINSTALL", "false")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    configure_backend()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    with torch.inference_mode(), threadpool_limits(limits=2):
        {"capture": capture, "fit": fit, "score": score}[args.action](args)


if __name__ == "__main__":
    main()
