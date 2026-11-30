"""Prepare paired FLIR-aligned or LLVIP images and YOLO horizontal-box labels."""

import argparse
import io
import math
import re
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path
from zipfile import ZipFile

from PIL import Image
import yaml


FLIR_CLASSES = ("car", "person", "bicycle")


def split_directories(root, split):
    directories = tuple(root / kind / split for kind in ("images", "images_ir", "labels"))
    for directory in directories:
        directory.mkdir(parents=True)
    return directories


def flir_labels(annotation, size):
    root = ET.fromstring(annotation)
    width, height = int(root.findtext("size/width")), int(root.findtext("size/height"))
    if size != (width, height):
        raise ValueError(f"XML dimensions {(width, height)} do not match image dimensions {size}")
    rows = []
    for obj in root.findall("object"):
        name = obj.findtext("name").strip()
        if name == "dog":
            continue
        x1, y1, x2, y2 = (float(obj.findtext(f"bndbox/{edge}")) for edge in ("xmin", "ymin", "xmax", "ymax"))
        if not all(map(math.isfinite, (x1, y1, x2, y2))):
            raise ValueError(f"Non-finite FLIR box {(x1, y1, x2, y2)}")
        # The aligned release includes a training car box ending one pixel outside the right edge.
        x2 = min(x2, float(width))
        if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
            raise ValueError(f"Invalid FLIR box {(x1, y1, x2, y2)} in image {size}")
        row = (FLIR_CLASSES.index(name), (x1 + x2) / (2 * width), (y1 + y2) / (2 * height),
               (x2 - x1) / width, (y2 - y1) / height)
        rows.append(" ".join(map(str, row)) + "\n")
    return "".join(rows).encode("utf-8")


def prepare_flir(archive, root):
    seen = set()
    counts = {}
    for split, name in (("train", "align_train.txt"), ("test", "align_validation.txt")):
        visible_dir, infrared_dir, label_dir = split_directories(root, split)
        identifiers = archive.read(f"align/{name}").decode("utf-8-sig").splitlines()
        if not identifiers:
            raise ValueError(f"Empty FLIR split: {name}")
        for identifier in identifiers:
            if not re.fullmatch(r"FLIR_\d+_PreviewData", identifier) or identifier in seen:
                raise ValueError(f"Invalid or duplicate FLIR identifier: {identifier}")
            seen.add(identifier)
            stem = identifier.removesuffix("_PreviewData")
            visible = archive.read(f"align/JPEGImages/{stem}_RGB.jpg")
            infrared = archive.read(f"align/JPEGImages/{identifier}.jpeg")
            with Image.open(io.BytesIO(visible)) as rgb, Image.open(io.BytesIO(infrared)) as ir:
                if rgb.size != ir.size:
                    raise ValueError(f"Unmatched FLIR image sizes: {stem}")
                labels = flir_labels(archive.read(f"align/Annotations/{identifier}.xml"), rgb.size)
            (visible_dir / f"{stem}.jpg").write_bytes(visible)
            (infrared_dir / f"{stem}.jpg").write_bytes(infrared)
            (label_dir / f"{stem}.txt").write_bytes(labels)
        counts[split] = len(identifiers)
    return counts


def llvip_ids(archive, prefix, suffix):
    pattern = re.compile(re.escape(prefix) + r"(\d{6})" + re.escape(suffix))
    identifiers = [match.group(1) for name in archive.namelist() if (match := pattern.fullmatch(name))]
    if not identifiers or len(set(identifiers)) != len(identifiers):
        raise ValueError(f"Missing or duplicate LLVIP files under {prefix}")
    return set(identifiers)


def prepare_llvip(archive, label_archive, root):
    seen = set()
    counts = {}
    for split, label_split in (("train", "train"), ("test", "val")):
        visible_prefix = f"LLVIP/visible/{split}/"
        infrared_prefix = f"LLVIP/infrared/{split}/"
        label_prefix = f"LLVIP_Mul_labels/labels/{label_split}/"
        identifiers = llvip_ids(archive, visible_prefix, ".jpg")
        if identifiers != llvip_ids(archive, infrared_prefix, ".jpg") or identifiers != llvip_ids(label_archive, label_prefix, ".txt"):
            raise ValueError(f"LLVIP visible, infrared and label IDs differ for {split}")
        if seen & identifiers:
            raise ValueError("LLVIP train and test IDs overlap")
        seen.update(identifiers)
        visible_dir, infrared_dir, label_dir = split_directories(root, split)
        for stem in sorted(identifiers):
            image_name = f"{stem}.jpg"
            label_name = f"{stem}.txt"
            visible = archive.read(visible_prefix + image_name)
            infrared = archive.read(infrared_prefix + image_name)
            with Image.open(io.BytesIO(visible)) as rgb, Image.open(io.BytesIO(infrared)) as ir:
                if rgb.size != ir.size:
                    raise ValueError(f"Unmatched LLVIP image sizes: {stem}")
            (visible_dir / image_name).write_bytes(visible)
            (infrared_dir / image_name).write_bytes(infrared)
            (label_dir / label_name).write_bytes(label_archive.read(label_prefix + label_name))
        counts[split] = len(identifiers)
    return counts


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("flir-aligned", "llvip"), required=True)
    parser.add_argument("--archive", type=Path, required=True, help="Aligned image release ZIP")
    parser.add_argument("--label-archive", type=Path, help="YOLO label ZIP, required for LLVIP")
    parser.add_argument("--output", type=Path, required=True, help="New dataset directory")
    args = parser.parse_args(argv)
    if args.dataset == "llvip" and args.label_archive is None:
        parser.error("LLVIP requires --label-archive")
    if args.dataset == "flir-aligned" and args.label_archive is not None:
        parser.error("FLIR-aligned labels come from the image archive XML")
    output = args.output.resolve()
    if output.exists():
        parser.error(f"Output already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(args.archive) as archive, tempfile.TemporaryDirectory(dir=output.parent) as temporary:
        stage = Path(temporary) / "prepared"
        if args.dataset == "llvip":
            with ZipFile(args.label_archive) as label_archive:
                counts = prepare_llvip(archive, label_archive, stage)
        else:
            counts = prepare_flir(archive, stage)
        template = Path(__file__).resolve().parent / "configs" / f"{args.dataset}.yaml"
        config = yaml.safe_load(template.read_text(encoding="utf-8"))
        config["path"] = output.as_posix()
        (stage / template.name).write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
        stage.rename(output)
    print(f"Prepared {args.dataset} ({counts['train']} train, {counts['test']} holdout) at {output}")


if __name__ == "__main__":
    main()
