"""Replay the two-stage DroneVehicle classification refit on a training-only panel."""

import argparse
import csv
import gzip
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

from .losses import DRONEVEHICLE_CLASSES, PairDiscriminationBCE, weights_from_census
from .models import BACKEND, FUSION_SOURCE, SAMPLING_SOURCE, configure_backend


CONFIGS = Path(__file__).resolve().parents[1] / "configs"
BOX = [0, 1, 2, 3, 6]


def read_json(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig") as stream:
        return json.load(stream)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def model_input(image, modality):
    if modality == "rgb":
        return image[:, :3].contiguous()
    if modality == "ir":
        return image[:, 3:].contiguous()
    return image


def score_targets(base, donor, gt_boxes, gt_classes, overlap_fn):
    if not len(base) or not len(donor):
        return base[:0], base[:0, 4]
    overlap = overlap_fn(torch.from_numpy(base[:, BOX]), torch.from_numpy(donor[:, BOX])).numpy()
    same = base[:, 5, None] == donor[:, 5]
    transferred = base[:, 4].copy()
    weak = np.isin(base[:, 5], (1, 2, 4))
    evidence = np.where(overlap[weak] >= 0.5, donor[:, 4] * overlap[weak], 0)
    support = np.where(same[weak], evidence, 0).max(axis=1)
    conflict = np.where(~same[weak], evidence, 0).max(axis=1)
    relative = np.clip((transferred[weak] - 0.25) / 0.75, 1e-6, 1 - 1e-6)
    logits = np.log(relative / (1 - relative)) + support - conflict
    score = 0.25 + 0.75 / (1 + np.exp(-logits))
    transferred[weak] = np.where(support != conflict, score, transferred[weak])

    compatible = np.where(same, overlap, 0)
    donor_index = compatible.argmax(axis=1)
    accepted = compatible[np.arange(len(base)), donor_index] >= 0.5
    transferred[accepted] = 0.5 * (transferred[accepted] + donor[donor_index[accepted], 4])

    overlap_gt = overlap_fn(torch.from_numpy(gt_boxes), torch.from_numpy(base[:, BOX])).numpy()
    best = np.where(gt_classes[:, None] == base[:, 5], overlap_gt, 0).max(axis=0, initial=0)
    delta = transferred - base[:, 4]
    chosen = ((best >= 0.75) & (delta >= 0.01)) | ((best < 0.5) & (delta <= -0.01))
    return base[chosen], transferred[chosen]


def rival_loss(raw, target, criterion, rival_pairs, gain, make_anchors, overlap_fn):
    labels = target["cls"].reshape(-1).long()
    if not rival_pairs or not labels.numel():
        return None, 0

    features, angles = raw
    channels = torch.cat([layer.reshape(1, criterion.no, -1) for layer in features], dim=2)
    distribution, logits = channels.split((criterion.reg_max * 4, criterion.nc), dim=1)
    logits = logits[0].T
    selected = []
    with torch.no_grad():
        anchors, strides = make_anchors(features, criterion.stride, 0.5)
        decoded = criterion.bbox_decode(anchors, distribution.permute(0, 2, 1), angles.permute(0, 2, 1))[0]
        decoded[:, :4] *= strides
        hw = torch.as_tensor(features[0].shape[2:], device=decoded.device) * criterion.stride[0]
        ground_truth = target["bboxes"].clone()
        ground_truth[:, :4] *= hw[[1, 0, 1, 0]]
        overlap = overlap_fn(ground_truth, decoded)
        best_iou, indices = overlap.max(dim=0)
        best_classes = labels[indices]
        for truth, rival in rival_pairs:
            same_class = (overlap[labels == rival] >= 0.5).any(dim=0)
            candidates = (best_classes == truth) & (best_iou >= 0.5) & ~same_class & (logits[:, rival].sigmoid() > 0.25)
            if candidates.any():
                anchor = logits[:, rival].masked_fill(~candidates, -torch.inf).argmax()
                selected.append((anchor, truth, rival))

    if not selected:
        return None, 0
    margins = torch.stack([logits[anchor, rival] - logits[anchor, truth].detach() for anchor, truth, rival in selected])
    return gain * criterion.hyp.cls * F.softplus(margins).mean(), len(selected)


@torch.no_grad()
def cache_panel(validator, dataset, images, model, modality, donor, donor_rows, overlap_fn):
    samples = {}
    offered = matched = 0
    for name, index in images.items():
        batch = dataset.collate_fn([dataset[index]])
        prepared = validator.preprocess(dict(batch))
        gt = validator._prepare_batch(0, prepared)
        raw = model(model_input(prepared["img"], modality))[0]
        base = validator._prepare_pred(validator.postprocess(raw.clone())[0], gt).cpu().numpy()
        if donor is not None:
            donor_raw = donor(prepared["img"])[0]
            rows = validator._prepare_pred(validator.postprocess(donor_raw)[0], gt).cpu().numpy()
            donor_rows[name] = rows.tolist()
        else:
            rows = np.asarray(donor_rows[name], dtype=np.float32).reshape(-1, 7)
        candidates, scores = score_targets(base, rows, gt["bbox"].cpu().numpy(), gt["cls"].cpu().numpy(), overlap_fn)

        anchors = None
        if len(candidates):
            device = raw.device
            predictions = validator._prepare_pred(raw[0].T.contiguous(), gt)
            source = torch.from_numpy(candidates).to(device)
            teacher = torch.from_numpy(scores).to(device)
            labels = source[:, 5].long()
            overlap = overlap_fn(source[:, BOX], predictions[:, [0, 1, 2, 3, -1]])
            agrees = (predictions[:, 4 + labels].T - source[:, 4:5]).abs() <= 0.002
            quality, index = overlap.masked_fill(~agrees, 0).max(dim=1)
            ok = quality >= 0.995
            offered += len(ok)
            matched += int(ok.sum())
            anchors = tuple(value.cpu() for value in (
                index[ok], labels[ok], torch.logit(teacher[ok], eps=1e-5), (teacher[ok] - source[ok, 4]).sign(),
            ))
        samples[name] = (batch["img"], {key: batch[key] for key in ("batch_idx", "cls", "bboxes")}, anchors)

    if offered == 0 or matched / offered < 0.95:
        raise ValueError(f"Expected usable score-transfer anchors, matched {matched}/{offered}")
    return samples, {"matched": matched, "offered": offered}


def fit_stage(model, tuned, criterion, samples, device, modality, config, stage, output, make_anchors, overlap_fn):
    optimizer = torch.optim.AdamW(tuned, lr=config["learning_rate"], weight_decay=config["weight_decay"])
    model.model[-1].training = True
    updates = 0
    for parameter in tuned:
        parameter.requires_grad_(True)
    with (output / f"{stage}.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("epoch", "updates", "mean_cls_loss", "mean_rival_loss", "rivals", "mean_transfer_loss", "transfer_targets"))
        for epoch, order in enumerate(config[stage], 1):
            cls_sum = rival_sum = transfer_sum = 0.0
            rivals = transfers = 0
            for name in order:
                image, labels, anchors = samples[name]
                raw = model(model_input(image.to(device).float() / 255, modality))
                target = {key: value.to(device) for key, value in labels.items()}
                loss, components = criterion(raw, target)
                penalty, count = rival_loss(raw, target, criterion, config["rivals"].get(name, ()),
                                            config["margin_gain"], make_anchors, overlap_fn)
                if penalty is not None:
                    loss = loss + penalty
                    rival_sum += float(penalty.detach())
                    rivals += count
                if stage == "transfer" and anchors is not None and anchors[0].numel():
                    index, label, desired, direction = (value.to(device) for value in anchors)
                    logits = torch.cat([feat[:, criterion.reg_max * 4:].flatten(2) for feat in raw[0]], dim=2)
                    error = (direction * (desired - logits[0, label, index])).clamp_min(0)
                    transfer = config["transfer_gain"] * criterion.hyp.cls * F.smooth_l1_loss(
                        error, torch.zeros_like(error), beta=0.25,
                    )
                    loss = loss + transfer
                    transfer_sum += float(transfer.detach())
                    transfers += int((error > 0).sum())

                if not torch.isfinite(loss):
                    raise RuntimeError(f"Non-finite {stage} loss on {name}")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                updates += 1
                cls_sum += float(components[1])
            if not rivals or (stage == "transfer" and not transfers):
                raise RuntimeError(f"Missing observed supervision in {stage} epoch {epoch}")
            writer.writerow((epoch, updates, cls_sum / len(order), rival_sum / len(order), rivals,
                             transfer_sum / len(order), transfers))
            stream.flush()
            print(f"{stage} epoch {epoch}: {updates} updates, {rivals} rivals, {transfers} score targets", flush=True)
    model.eval().requires_grad_(False)
    return updates


def frozen_digest(model, tuned_names):
    digest = hashlib.sha256()
    for name, value in model.state_dict().items():
        if name not in tuned_names:
            digest.update(name.encode())
            digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def load_model(path, device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    model = (checkpoint.get("ema") or checkpoint["model"]).float().eval().requires_grad_(False)
    names = model.names
    if tuple(names[i] for i in range(len(names))) != DRONEVEHICLE_CLASSES or type(model.model[-1]).__name__ != "OBB":
        raise ValueError(f"Expected a five-class DroneVehicle OBB checkpoint at {path}")
    return model.to(device)


def main(argv=None):
    variants = read_json(CONFIGS / "dronevehicle-variants.json")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=(*variants, "rgb", "ir"), default="full")
    parser.add_argument("--config", type=Path, default=CONFIGS / "dronevehicle-refit.json")
    parser.add_argument("--data", type=Path, required=True, help="Paired DroneVehicle dataset YAML")
    parser.add_argument("--weights", type=Path, required=True, help="Trusted frozen base checkpoint")
    parser.add_argument("--class-stats", type=Path, help="Training-only class census for ICLR")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="0")
    parser.add_argument("--backend", type=Path, default=BACKEND)
    parser.add_argument("--fusion-source", type=Path, default=FUSION_SOURCE)
    parser.add_argument("--sampling-source", type=Path, default=SAMPLING_SOURCE)
    donor = parser.add_mutually_exclusive_group(required=True)
    donor.add_argument("--donor-weights", type=Path, help="Trusted paired detector trained on official train")
    donor.add_argument("--donor-predictions", type=Path, help="Frozen training-panel JSON or JSON.gz")
    args = parser.parse_args(argv)
    iclr = variants.get(args.variant, {}).get("iclr", False)
    modality = args.variant if args.variant in ("rgb", "ir") else "paired"
    if iclr and args.class_stats is None:
        parser.error("An ICLR refit requires --class-stats")
    if args.device != "cpu" and not args.device.isdecimal():
        parser.error("--device must be a single CUDA index or cpu")
    if args.output.exists():
        parser.error(f"Output directory already exists: {args.output}")
    config = read_json(args.config)
    if config["split"] != "official train fit" or any(
        not config[stage] or not all(config[stage]) for stage in ("repair", "transfer")
    ):
        parser.error("The refit requires a nonempty training-only panel and both schedules")
    selected = {name for stage in ("repair", "transfer") for order in config[stage] for name in order}
    config["rivals"] = {
        name: sorted({tuple(DRONEVEHICLE_CLASSES.index(label) for label in pair.split("->")) for pair in pairs})
        for name, pairs in config["rivals"].items()
    }

    os.environ.setdefault("YOLO_AUTOINSTALL", "false")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    configure_backend(args.backend, args.fusion_source, args.sampling_source)
    import cv2
    from ultralytics.data import utils as data_utils
    from ultralytics.models.yolo.obb import OBBValidator
    from ultralytics.utils.loss import make_anchors, v8OBBLoss
    from ultralytics.utils.metrics import batch_probiou
    from ultralytics.utils.torch_utils import select_device

    cv2.setNumThreads(1)
    torch.set_num_threads(min(2, torch.get_num_threads()))
    torch.manual_seed(config["seed"])
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    device = select_device(args.device, batch=1)
    model = load_model(args.weights, device)
    first = model.model[0]
    channels = getattr(getattr(first, "conv", None), "in_channels", 6)
    if channels != (6 if modality == "paired" else 3):
        parser.error(f"Checkpoint input does not match the selected {modality} variant")
    settings = model.args if isinstance(model.args, dict) else vars(model.args)
    criterion = v8OBBLoss(model)
    criterion.hyp = SimpleNamespace(**{key: float(settings[key]) for key in ("box", "cls", "dfl")})
    if iclr:
        weights, _ = weights_from_census(read_json(args.class_stats))
        criterion.bce = PairDiscriminationBCE(weights).to(device)

    donor_model = None
    if args.donor_weights is not None:
        donor_sha = sha256(args.donor_weights)
        donor_model = load_model(args.donor_weights, device)
        donor_rows = {}
    else:
        pack = read_json(args.donor_predictions)
        if pack["split"] != "official train fit" or not selected <= pack["detections"].keys():
            parser.error("Donor predictions must cover the fixed training-only panel")
        donor_sha, donor_rows = pack["donor_sha256"], pack["detections"]

    args.output.mkdir(parents=True)
    options = dict(task="obb", imgsz=config["imgsz"], batch=1, ch=6, half=False, rect=True,
                   augment=False, split="train", conf=0.25, iou=0.70, max_det=300, workers=0, plots=False)
    validator = OBBValidator(args=options, save_dir=args.output)
    validator.device, validator.stride, validator.training = device, 32, False
    with patch.object(data_utils, "check_font", lambda *args, **kwargs: None):
        validator.data = data_utils.check_det_dataset(str(args.data.resolve()), autodownload=False)
    if validator.data["names"] != dict(enumerate(DRONEVEHICLE_CLASSES)):
        raise ValueError(f"DroneVehicle class order must be {DRONEVEHICLE_CLASSES}")
    dataset = validator.get_dataloader(validator.data["train"], 1).dataset
    indices = {Path(path).name: index for index, path in enumerate(dataset.im_files)}
    if len(indices) != len(dataset) or not selected <= indices.keys():
        raise ValueError("Refit frame names must be unique and present in the configured training split")
    validator.init_metrics(model)
    samples, alignment = cache_panel(validator, dataset, {name: indices[name] for name in sorted(selected)},
                                     model, modality, donor_model, donor_rows, batch_probiou)
    if donor_model is not None:
        with gzip.open(args.output / "donor-predictions.json.gz", "wt", encoding="utf-8") as stream:
            json.dump({"split": "official train fit", "donor_sha256": donor_sha, "detections": donor_rows}, stream)
        del donor_model

    head = model.model[-1]
    ids = {id(parameter) for branch in head.cv3 for parameter in branch[-1].parameters()}
    tuned = {name: parameter for name, parameter in model.named_parameters() if id(parameter) in ids}
    if len(tuned) != 6 or sum(parameter.numel() for parameter in tuned.values()) != 2895:
        raise ValueError("Expected the six OBB classification output tensors")
    frozen = frozen_digest(model, tuned)
    starting_head = [parameter.detach().clone() for parameter in tuned.values()]
    updates = {
        stage: fit_stage(model, tuple(tuned.values()), criterion, samples, device, modality,
                         config, stage, args.output, make_anchors, batch_probiou)
        for stage in ("repair", "transfer")
    }
    if frozen != frozen_digest(model, tuned):
        raise RuntimeError("A frozen model tensor changed during the classification refit")
    if all(torch.equal(before, after) for before, after in zip(starting_head, tuned.values(), strict=True)):
        raise RuntimeError("The classification refit left all trained tensors unchanged")
    report = {
        "variant": args.variant, "input_modality": modality, "iclr": iclr,
        "base_sha256": sha256(args.weights), "donor_sha256": donor_sha, "config_sha256": sha256(args.config),
        "data_yaml_sha256": sha256(args.data), "frozen_tensor_sha256": frozen,
        "updates": updates, "anchor_alignment": alignment, "training_frames": len(samples),
    }
    temporary = args.output / "refined.partial"
    torch.save({"model": model.cpu(), "train_args": settings, "input_modality": modality, "refit": report}, temporary)
    temporary.replace(args.output / "refined.pt")
    (args.output / "refit.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
