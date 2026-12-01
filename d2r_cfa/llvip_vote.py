"""LLVIP four-edge refinement from the existing dense predictions."""

import torch
from ultralytics.models.yolo.detect import DetectionValidator
from ultralytics.utils.metrics import box_iou
from ultralytics.utils.ops import xywh2xyxy


_VOTE_IOU = 0.70
_EDGE_WEIGHT = 0.50
_MIDPOINT_WEIGHT = 0.50
_MAX_CANDIDATES = 30_000


def vote_edges(kept, boxes, scores):
    """Assign each candidate to its highest-IoU detection and refine the four edges."""
    overlaps = box_iou(kept[:, :4], boxes)
    owners = overlaps.argmax(dim=0)
    assigned = torch.arange(len(kept), device=kept.device)[:, None] == owners
    weights = overlaps * assigned * (overlaps >= _VOTE_IOU) * scores
    total = weights.sum(dim=1, keepdim=True)
    original = kept[:, :4]
    average = torch.where(total > 0, weights @ boxes / total.clamp_min(1e-7), original)
    voted = kept.clone()
    voted[:, :4] = original + _EDGE_WEIGHT * (average - original)
    return voted


class EdgeVoteValidator(DetectionValidator):
    """Refine native NMS coordinates from the same model evaluation."""

    def postprocess(self, predictions):
        raw = predictions[0] if isinstance(predictions, (tuple, list)) else predictions
        dense = raw[0].T
        # Copy the eligible anchors before native NMS converts its input coordinates.
        anchors = dense[dense[:, 4] > self.args.conf]
        if len(anchors) > _MAX_CANDIDATES:
            anchors = anchors[anchors[:, 4].argsort(descending=True)[:_MAX_CANDIDATES]]
        kept = super().postprocess(predictions)
        self.voted = (
            vote_edges(kept[0], xywh2xyxy(anchors[:, :4]), anchors[:, 4])
            if len(anchors) and 0 < len(kept[0]) < self.args.max_det else kept[0]
        )
        return kept

    def _prepare_pred(self, pred, batch):
        original = super()._prepare_pred(pred, batch)
        voted = super()._prepare_pred(self.voted, batch)
        # Clip and scale both boxes before interpolating in the input-image coordinates.
        original[:, :4] = (original[:, :4] + voted[:, :4]) * _MIDPOINT_WEIGHT
        return original
