"""Model integration for the paired RGB–infrared detector."""

import ast
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F
import yaml

from .sampling import bilinear_border


_VENDOR = Path(__file__).resolve().parents[1] / "vendor"
BACKEND = _VENDOR / "detector"
FUSION_SOURCE = _VENDOR / "fusion"
SAMPLING_SOURCE = _VENDOR / "sampling"

_FUSION_MODULE = "d2r_cfa._external_fusion"
_SAMPLING_MODULE = "d2r_cfa._external_sampling"
_configured_paths = None


def _sample(input, grid, *, mode, align_corners, padding_mode):
    if (mode, align_corners, padding_mode) != ("bilinear", False, "border"):
        raise ValueError("Expected bilinear sampling with border padding and align_corners=False")
    return bilinear_border(input, grid)


def configure_backend(backend=BACKEND, fusion_source=FUSION_SOURCE, sampling_source=SAMPLING_SOURCE):
    """Load the pinned external modules before building or restoring a model."""
    global _configured_paths
    backend, fusion_source, sampling_source = (
        Path(path).resolve() for path in (backend, fusion_source, sampling_source)
    )
    paths = (backend, fusion_source, sampling_source)
    if _configured_paths is not None:
        if paths != _configured_paths:
            raise RuntimeError("Start a new process to switch external source checkouts")
        return

    detector_package = backend / "ultralytics" / "__init__.py"
    fusion_path = fusion_source / "ultralytics" / "nn" / "modules" / "block.py"
    sampling_path = sampling_source / "dysample.py"
    for path in (detector_package, fusion_path, sampling_path):
        if not path.is_file():
            raise FileNotFoundError(f"{path} is missing. Run git submodule update --init.")

    loaded = sys.modules.get("ultralytics")
    if loaded and Path(loaded.__file__).resolve() != detector_package:
        raise RuntimeError("Configure D2R-CFA before importing a different ultralytics package")

    # Both external codebases use the ultralytics package name. The fusion
    # operator only needs torch, so load its class in its own module namespace.
    fusion_ast = ast.parse(fusion_path.read_text(encoding="utf-8"), filename=str(fusion_path))
    interaction = next(
        (node for node in fusion_ast.body if isinstance(node, ast.ClassDef) and node.name == "CIFusion"),
        None,
    )
    if interaction is None:
        raise RuntimeError(f"Expected the pinned channel interaction class in {fusion_path}")
    fusion = ModuleType(_FUSION_MODULE)
    fusion.__file__ = str(fusion_path)
    fusion.__dict__.update(torch=torch, nn=nn)
    exec(compile(ast.Module(body=[interaction], type_ignores=[]), str(fusion_path), "exec"), fusion.__dict__)

    sampling = ModuleType(_SAMPLING_MODULE)
    sampling.__file__ = str(sampling_path)
    exec(compile(sampling_path.read_text(encoding="utf-8"), str(sampling_path), "exec"), sampling.__dict__)
    sampling.F = SimpleNamespace(
        pixel_shuffle=F.pixel_shuffle,
        pixel_unshuffle=F.pixel_unshuffle,
        grid_sample=_sample,
    )

    sys.path.insert(0, str(backend))
    sys.modules.update({_FUSION_MODULE: fusion, _SAMPLING_MODULE: sampling})
    _configured_paths = paths


class LateralFusion(nn.Module):
    """Apply channel interaction and sum the two lateral feature maps."""

    def __init__(self, channels):
        super().__init__()
        self.interaction = sys.modules[_FUSION_MODULE].CIFusion(channels)

    def forward(self, features):
        visible, infrared = self.interaction(torch.cat(features, dim=1)).chunk(2, dim=1)
        return visible + infrared


def build_model(
    backend=BACKEND, fusion_source=FUSION_SOURCE, sampling_source=SAMPLING_SOURCE,
    *, task="obb", classes=5, calf=True, dcsa=True, verbose=False,
):
    configure_backend(backend, fusion_source, sampling_source)
    from ultralytics.nn.tasks import DetectionModel, OBBModel

    if task == "obb":
        config_path = Path(backend) / "model_yaml_obb" / "yolov8_obb_fusion.yaml"
        model_type = OBBModel
    elif task == "hbb":
        config_path = Path(backend) / "model_yaml" / "yolov8_naive_add.yaml"
        model_type = DetectionModel
    else:
        raise ValueError(f"Unsupported detection task: {task}")

    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    config.update(nc=classes, ch=6, scale="m")
    model = model_type(cfg=config, ch=6, nc=classes, verbose=verbose)

    replacements = []
    with torch.random.fork_rng(devices=[]):
        if calf:
            torch.manual_seed(1000)
            replacements.extend(((13, "Add", LateralFusion(192)), (18, "Add", LateralFusion(384))))
        if dcsa:
            torch.manual_seed(2000)
            resampler = sys.modules[_SAMPLING_MODULE].DySample
            replacements.append((28, "Upsample", resampler(384, scale=2, style="lp", groups=4)))

    for index, expected, module in replacements:
        old = model.model[index]
        if type(old).__name__ != expected:
            raise RuntimeError(f"Unexpected layer {index} in {config_path}: {type(old).__name__}")
        module.i, module.f = old.i, old.f
        module.type = type(module).__name__
        module.np = sum(parameter.numel() for parameter in module.parameters())
        model.model[index] = module
    return model


def build_donor(backend=BACKEND, fusion_source=FUSION_SOURCE, sampling_source=SAMPLING_SOURCE):
    """Build the upstream illumination-fusion reference with the matched initial state."""
    control = build_model(backend, fusion_source, sampling_source, calf=False, dcsa=False)
    from ultralytics.nn.tasks import OBBModel

    path = Path(backend) / "model_yaml_obb" / "yolov8_LIF_obb.yaml"
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    config.update(nc=5, ch=6, scale="m")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        donor = OBBModel(cfg=config, ch=6, nc=5, verbose=False)

    for index, source in enumerate(control.model):
        target = donor.model[index + (index >= 2)]
        if type(source).__name__ == "Add":
            if type(target).__name__ != "LIFAdd" or source.state_dict() or target.state_dict():
                raise ValueError(f"Unexpected upstream fusion layer at index {index}")
        else:
            if type(target) is not type(source):
                raise ValueError(f"Upstream donor layer at index {index} does not match the control")
            target.load_state_dict(source.state_dict(), strict=True)
    return donor
