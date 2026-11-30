"""Prepare official DroneVehicle RGB/IR pairs and the supplied OBB labels."""

import argparse
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import yaml
from PIL import Image

from d2r_cfa.losses import DRONEVEHICLE_CLASSES


LABEL_FOLDERS = {
    "train": "DroneVehicle_train_val_labels/labels/train/",
    "val": "DroneVehicle_train_val_labels/labels/val/",
    "test": "DroneVehicle_test_labels/labels/val/",
}


def image_files(root, folder):
    matches = [path for path in root.rglob(folder) if path.is_dir()]
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one {folder} directory inside {root}")
    paths = sorted(path for path in matches[0].iterdir() if path.suffix.lower() in {".jpg", ".jpeg", ".png"})
    files = {path.stem: path for path in paths}
    if not files or len(files) != len(paths):
        raise ValueError(f"Missing images or duplicate image IDs in {matches[0]}")
    return files


def prepare(options):
    output = options.output.resolve()
    if output.exists():
        raise FileExistsError(output)

    census = {"class_order": list(DRONEVEHICLE_CLASSES), "splits": {}}
    pairs = {}
    with ZipFile(options.label_archive) as archive:
        for split, prefix in LABEL_FOLDERS.items():
            sources = getattr(options, split)
            visible = image_files(sources, f"{split}img")
            infrared = image_files(sources, f"{split}imgr")
            members = [
                name for name in archive.namelist()
                if name.startswith(prefix) and PurePosixPath(name).parent.as_posix() == prefix.rstrip("/")
                and name.endswith(".txt")
            ]
            labels = {PurePosixPath(name).stem: name for name in members}
            if len(labels) != len(members) or visible.keys() != infrared.keys() or visible.keys() != labels.keys():
                raise ValueError(f"{split} image and label IDs do not match")
            pairs[split] = (visible, infrared, labels)

        for split, (visible, infrared, labels) in pairs.items():
            color_dir, infrared_dir, label_dir = (
                output / folder / split for folder in ("images", "images_ir", "labels")
            )
            for folder in (color_dir, infrared_dir, label_dir):
                folder.mkdir(parents=True)
            digest = hashlib.sha256()
            counts = [0] * len(DRONEVEHICLE_CLASSES)
            for stem in sorted(labels):
                for source, directory in ((visible[stem], color_dir), (infrared[stem], infrared_dir)):
                    with Image.open(source) as image:
                        if image.size != (840, 712):
                            raise ValueError(f"Expected 840 × 712 pixels in {source}")
                        image.convert("RGB").crop((100, 100, 740, 612)).save(
                            directory / f"{stem}.png", compress_level=1
                        )
                raw_label = archive.read(labels[stem])
                label_name = f"{stem}.txt"
                (label_dir / label_name).write_bytes(raw_label)
                digest.update(label_name.encode("utf-8") + b"\0" + hashlib.sha256(raw_label).digest())
                for row in raw_label.decode("utf-8-sig").splitlines():
                    if not row.strip():
                        continue
                    class_id, *coordinates = row.split()
                    index = int(class_id)
                    if not (0 <= index < len(counts) and len(coordinates) == 8
                            and all(math.isfinite(float(value)) for value in coordinates)):
                        raise ValueError(f"Invalid OBB label in {labels[stem]}: {row}")
                    counts[index] += 1
            census["splits"][split] = {
                "label_tree_sha256": digest.hexdigest(),
                "classes": {name: {"targets": count} for name, count in zip(DRONEVEHICLE_CLASSES, counts)},
            }
            print(f"{split}: {len(labels)} prepared pairs", flush=True)

    config = {
        "path": output.as_posix(), "train": "images/train", "val": "images/val",
        "test": "images/test", "ch": 6, "nc": len(DRONEVEHICLE_CLASSES),
        "names": list(DRONEVEHICLE_CLASSES),
    }
    (output / "dronevehicle.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    (output / "class-census.json").write_text(json.dumps(census, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for split in LABEL_FOLDERS:
        parser.add_argument(f"--{split}", type=Path, required=True, help=f"Extracted {split} image archive")
    parser.add_argument("--label-archive", type=Path, required=True, help="Supplied YOLO label ZIP")
    parser.add_argument("--output", type=Path, required=True, help="New directory for the prepared data")
    prepare(parser.parse_args())


if __name__ == "__main__":
    main()
