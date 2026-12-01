"""Export native AP and matching statistics without changing validation."""

import numpy as np
import torch


THRESHOLDS = tuple(round(0.5 + index * 0.05, 2) for index in range(10))


def summarize(
    names, ap, class_ids, precision, recall, f1, matches, predicted, targets,
    *, overlap, confidence,
):
    """Report metrics in fractions and counts at the original confidence cutoff."""
    names = [names[index] for index in range(len(names))]
    ap = np.asarray(ap, dtype=float).reshape(-1, len(THRESHOLDS))
    matches = np.asarray(matches, dtype=bool).reshape(-1, len(THRESHOLDS))
    class_ids = [int(index) for index in class_ids]
    if len(matches) != len(predicted):
        raise ValueError("Prediction classes and native match rows differ")
    if not (len(ap) == len(class_ids) == len(precision) == len(recall) == len(f1)):
        raise ValueError("Native AP and operating-point class counts differ")
    if predicted.min(initial=0) < 0 or predicted.max(initial=0) >= len(names):
        raise ValueError("Prediction class outside the dataset class order")
    if targets.min(initial=0) < 0 or targets.max(initial=0) >= len(names):
        raise ValueError("Target class outside the dataset class order")

    index_by_class = {class_id: index for index, class_id in enumerate(class_ids)}
    per_class = []
    for class_id, name in enumerate(names):
        class_matches = matches[predicted == class_id]
        ground_truth = int(np.count_nonzero(targets == class_id))
        if class_id in index_by_class:
            index = index_by_class[class_id]
            curve = ap[index].tolist()
            scores = (float(precision[index]), float(recall[index]), float(f1[index]))
        elif ground_truth and not matches.any():
            # The native validator skips AP computation entirely if there is no TP.
            curve, scores = [0.0] * len(THRESHOLDS), (0.0, 0.0, 0.0)
        elif ground_truth:
            raise ValueError(f"Native AP is missing for {name} despite ground truth")
        else:
            curve, scores = None, (None, None, None)
        per_class.append({
            "id": class_id,
            "name": name,
            "targets": ground_truth,
            "predictions": len(class_matches),
            "precision": scores[0],
            "recall": scores[1],
            "f1": scores[2],
            "ap": curve,
            "ap50": curve[0] if curve is not None else None,
            "ap75": curve[5] if curve is not None else None,
            "ap90": curve[8] if curve is not None else None,
            "ap50_95": float(np.mean(curve)) if curve is not None else None,
            "fixed_confidence_counts": matching_counts(class_matches, ground_truth),
        })

    measured_classes = [row for row in per_class if row["ap"] is not None]
    keys = ("precision", "recall", "f1", "ap50", "ap75", "ap90", "ap50_95")
    overall = {
        key: float(np.mean([row[key] for row in measured_classes])) if measured_classes else None
        for key in keys
    }
    return {
        "overlap_metric": overlap,
        "units": "fraction_0_to_1",
        "iou_thresholds": THRESHOLDS,
        "confidence_cutoff": float(confidence),
        "precision_recall_f1_operating_point": "native best smoothed mean F1",
        "overall": overall,
        "per_class": per_class,
        "fixed_confidence_counts": matching_counts(matches, len(targets)),
    }


def matching_counts(matches, targets):
    counts = {}
    for label, column in (("0.50", 0), ("0.75", 5), ("0.90", 8)):
        true_positives = int(matches[:, column].sum())
        if true_positives > targets:
            raise ValueError("Native matches exceed ground truth")
        counts[label] = {
            "tp": true_positives,
            "fp": len(matches) - true_positives,
            "fn": targets - true_positives,
        }
    return counts


def evaluation_details(validator, *, overlap):
    """Read one completed native HBB or OBB validation call."""
    thresholds = validator.iouv.detach().cpu().numpy()
    if not np.allclose(thresholds, THRESHOLDS):
        raise ValueError(f"Unexpected native AP threshold grid: {thresholds}")
    stats = {
        key: torch.cat(validator.stats[key]).cpu().numpy()
        for key in ("tp", "pred_cls", "target_cls")
    }
    box = validator.metrics.box
    return {"details": summarize(
        validator.names, box.all_ap, box.ap_class_index, box.p, box.r, box.f1,
        stats["tp"], stats["pred_cls"], stats["target_cls"],
        overlap=overlap, confidence=validator.args.conf,
    )}
