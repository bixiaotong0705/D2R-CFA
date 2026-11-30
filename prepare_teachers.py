"""Create one training and validation view per teacher modality from prepared pairs."""

import argparse
import shutil
import tempfile
from collections import Counter
from pathlib import Path

import yaml


CONFIGS = Path(__file__).resolve().parent / "configs"
VAL_SPLITS = {"dronevehicle": "val", "flir-aligned": "test", "llvip": "train"}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
LLVIP_ZERO_WIDTH = {"020118", "020236", "090437", "091180", "170350"}


def index_files(directory, suffixes):
    paths = [path for path in directory.iterdir() if path.is_file() and path.suffix.lower() in suffixes]
    files = {path.stem: path for path in paths}
    if not files or len(files) != len(paths):
        raise ValueError(f"Expected nonempty, unique sample files in {directory}")
    return files


def load_pairs(source, split):
    images = index_files(source / "images" / split, IMAGE_SUFFIXES)
    infrared = index_files(source / "images_ir" / split, IMAGE_SUFFIXES)
    labels = index_files(source / "labels" / split, {".txt"})
    if images.keys() != infrared.keys() or images.keys() != labels.keys():
        raise ValueError(f"Visible, infrared and label IDs differ for {split}")
    return {stem: (image, infrared[stem], labels[stem]) for stem, image in images.items()}


def llvip_holdout(stems):
    counts = Counter(stem[:2] for stem in stems)
    prefixes = sorted(counts, reverse=True)
    if len(prefixes) < 2:
        raise ValueError("LLVIP teacher preparation requires at least two training filename prefixes")
    # Retain whole groups and choose the leading groups nearest to a tenth of training data.
    group_count = min(
        range(1, len(prefixes)),
        key=lambda n: abs(sum(counts[prefix] for prefix in prefixes[:n]) - len(stems) * 0.1),
    )
    held_out = set(prefixes[:group_count])
    return {stem for stem in stems if stem[:2] in held_out}


def link_or_copy(source, target):
    try:
        target.hardlink_to(source.resolve())
    except OSError:
        shutil.copyfile(source, target)


def prepare(dataset, source, output):
    output = output.resolve()
    if output.exists():
        raise FileExistsError(output)
    training = load_pairs(source, "train")
    if dataset == "llvip":
        held_out = llvip_holdout(training)
        validation = {stem: training.pop(stem) for stem in held_out}
    else:
        validation = load_pairs(source, VAL_SPLITS[dataset])

    classes = yaml.safe_load((CONFIGS / f"{dataset}.yaml").read_text(encoding="utf-8"))["names"]
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temporary:
        stage = Path(temporary) / "prepared"
        for modality, index in (("rgb", 0), ("ir", 1)):
            for split, pairs in (("train", training), ("val", validation)):
                images = stage / modality / "images" / split
                labels = stage / modality / "labels" / split
                images.mkdir(parents=True)
                labels.mkdir(parents=True)
                for stem in sorted(pairs):
                    pair = pairs[stem]
                    link_or_copy(pair[index], images / pair[index].name)
                    target = labels / pair[2].name
                    if dataset == "llvip" and stem in LLVIP_ZERO_WIDTH:
                        raw = pair[2].read_bytes()
                        cleaned = b"".join(
                            row for row in raw.splitlines(keepends=True)
                            if not row.strip() or float(row.split()[3]) != 0.0
                        )
                        target.write_bytes(cleaned)
                    else:
                        link_or_copy(pair[2], target)
            config = {
                "path": (output / modality).as_posix(), "train": "images/train", "val": "images/val",
                "nc": len(classes), "names": classes,
            }
            (stage / f"{modality}.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
        stage.rename(output)
    print(f"Prepared {dataset} teachers ({len(training)} train, {len(validation)} val per modality) at {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=VAL_SPLITS, required=True)
    parser.add_argument("--source", type=Path, required=True, help="Prepared paired dataset root")
    parser.add_argument("--output", type=Path, required=True, help="New teacher dataset directory")
    args = parser.parse_args()
    prepare(args.dataset, args.source, args.output)


if __name__ == "__main__":
    main()
