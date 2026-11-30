# D2R-CFA

D2R-CFA detects objects in paired visible and infrared images. It uses channel-adaptive lateral fusion at P3 and P4 and offsets predicted from the coarse feature map for P4-to-P3 aggregation. Two frozen single-modality teachers supervise the student backbones before fusion. The training loss reweights matched classes and adds a score constraint for selected class pairs.

The repository contains the project integration and training code for DroneVehicle oriented bounding boxes (OBB) and FLIR-aligned and LLVIP horizontal bounding boxes (HBB). Git submodules pin the three upstream source dependencies. Obtain datasets and checkpoints separately. [Third-party notices](THIRD_PARTY_NOTICES.md)

## Setup

```bash
git -c core.longpaths=true clone --recurse-submodules https://github.com/bixiaotong0705/D2R-CFA.git
cd D2R-CFA
python -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

Run the installation in an active Python virtual environment. The original DroneVehicle training used Linux, Python 3.10.20, PyTorch 2.11.0 with CUDA 12.8, and an NVIDIA RTX 5090. For a CPU check, use the `cpu` wheel index in place of `cu128`. [PyTorch installation commands](https://pytorch.org/get-started/previous-versions/#v2110)

The `core.longpaths` setting lets Git for Windows check out deep paths in the source dependencies. If you cloned without `--recurse-submodules`, run `git -c core.longpaths=true submodule update --init --recursive`. The `--backend`, `--fusion-source`, and `--sampling-source` arguments can point to existing checkouts of the pinned dependencies in place of `vendor/detector`, `vendor/fusion`, and `vendor/sampling`.

```bash
python -m d2r_cfa.smoke --backend vendor/detector --fusion-source vendor/fusion --sampling-source vendor/sampling
```

The synthetic check requires source dependencies and runs without image data or weights.

## Datasets

For each dataset, arrange matching visible and infrared files under `images/` and `images_ir/` with identical relative names and extensions. Keep matching text labels under `labels/`. Choose a dataset root with no directory name containing the string `images` above it, since the loader derives the infrared path from the visible path by substitution. Start with fresh image caches. The student receives six channels in RGB-then-IR order, three channels per modality.

```text
<dataset>/
  images/{train,val,test}/
  images_ir/{train,val,test}/
  labels/{train,val,test}/
```

For FLIR-aligned and LLVIP, copy the matching template from `configs/` to `data/` and update its `path` to the absolute path of the prepared dataset. The YAML fields define which directories are used, so splits can share a physical directory when indicated below. DroneVehicle preparation writes its own YAML.

### DroneVehicle

Download the 17,990 training, 1,469 validation, and 8,980 test pairs. Dataset preparation removes the 100-pixel border on all four sides of the released 840 × 712 images to obtain paired 640 × 512 images. The supplied YOLO OBB label rows contain a class ID followed by four normalized corners in `x1 y1 x2 y2 x3 y3 x4 y4` order. The label spelling `feright_car` follows the published class IDs. [Train download (code `ngar`)](https://pan.baidu.com/s/1ptZCJ1mKYqFnMnsgqEyoGg) · [Validation download (code `jnj6`)](https://pan.baidu.com/s/1e6e9mESZecpME4IEdU8t3Q) · [Test download (code `tqwc`)](https://pan.baidu.com/s/1JlXO4jEUQgkR1Vco1hfKhg) · [Dataset instructions](https://github.com/VisDrone/DroneVehicle#dataset) · [YOLO label archive](https://pan.baidu.com/s/1NBDTPIgdlvnARiO_Uy8c-w?pwd=ir9b)

Extract the three image archives before running the preparation command. Keep the YOLO label archive as a ZIP. The script finds the official visible and infrared folders within the extracted split directories, crops the raw images, and writes `dronevehicle.yaml` and `class-census.json` under `--output`.

```bash
python prepare_dronevehicle.py --train downloads/dronevehicle-train --val downloads/dronevehicle-val --test downloads/dronevehicle-test --label-archive downloads/labels.zip --output data/dronevehicle
```

The official validation set selects the checkpoint, and the separate test set is used for final evaluation. For an existing prepared layout, use `configs/dronevehicle.yaml` as a template and update `path`. `configs/dronevehicle-class-stats.json` records the training-label census used in the original run. If your labels differ, use the census produced by the preparation script. The digest hashes sorted POSIX paths relative to `labels/train/`, each encoded in UTF-8 and followed by a NUL byte and the raw SHA-256 digest of the corresponding label file.

### FLIR-aligned

Use the aligned release. `align/align_train.txt` and `align/align_validation.txt` define 4,129 training pairs and 1,013 publisher holdout pairs in the verified archive. The converter pairs `JPEGImages/<id>_RGB.jpg` with `JPEGImages/<id>_PreviewData.jpeg` under the shared name `<id>.jpg`. It reads the corresponding XML files, omits `dog` annotations, and writes normalized HBB rows (`class x_center y_center width height`) in class order `car`, `person`, `bicycle`. [Aligned release notes](https://github.com/CalayZhou/Multispectral-Pedestrian-Detection-Resource/issues/6) · [Aligned FLIR download](https://drive.google.com/file/d/1xHDMGl6HJZwtarNWkEV3T4O9X4ZQYz2Y/view)

```bash
python prepare_hbb.py --dataset flir-aligned --archive data/aligned.zip --output datasets/FLIR-aligned
```

Put the publisher holdout in the prepared `test/` directories. `configs/flir-aligned.yaml` exposes that holdout as `val` for the checkpoint selection protocol. Report results computed on these 1,013 pairs as selection-set validation. The published split provides no separate independent test set for this protocol.

### LLVIP

Use the aligned dataset. From the archive, map `LLVIP/visible/{train,test}` to `images/{train,test}` and `LLVIP/infrared/{train,test}` to `images_ir/{train,test}`. The dataset contains 12,025 training and 3,463 official test pairs. In the YOLO label archive, copy `LLVIP_Mul_labels/labels/train` to `labels/train/` and `LLVIP_Mul_labels/labels/val` to `labels/test/`. Labels are normalized HBB rows with `person` as class 0. [Official dataset download page](https://github.com/bupt-ai-cz/LLVIP/blob/main/download_dataset.md) · [Aligned LLVIP download](https://drive.google.com/file/d/1VTlT3Y7e1h-Zsne4zahjx5q0TK2ClMVv/view) · [YOLO label archive](https://pan.baidu.com/s/1NBDTPIgdlvnARiO_Uy8c-w?pwd=ir9b)

```bash
python prepare_hbb.py --dataset llvip --archive data/LLVIP.zip --label-archive data/labels.zip --output datasets/LLVIP
```

The fixed-epoch protocol uses all official training pairs and stops after epoch 37 of a 100-epoch schedule. `configs/llvip.yaml` points the validator's required `val` entry at the training images. Training skips validation in the fixed-epoch recipe, and only the subsequent evaluation reads the 3,463 official test pairs.

## Training and evaluation

Train one RGB teacher and one infrared teacher per dataset. For each teacher, prepare a single-modality dataset root that presents only the corresponding modality under `images/`, with matching `labels/`. Use a data YAML with `path`, `train`, `val`, `nc`, and `names`. Keep the same box format and class IDs as the paired dataset.

For DroneVehicle, use the official train/validation split. For FLIR-aligned, use the publisher holdout to select the teacher checkpoints, as in the student run. For LLVIP, create an internal split from the official training pairs. The reference teachers use 10,684 training and 1,341 internal validation pairs, holding out whole groups by the first two digits of the filename. The reference teacher preparation removes the five zero-width annotations in training-domain files `020118`, `020236`, `090437`, `091180`, and `170350`.

```bash
python train_teacher.py --task obb --data data/dronevehicle-rgb.yaml --name dronevehicle_rgb
python train_teacher.py --task obb --data data/dronevehicle-ir.yaml --name dronevehicle_ir
```

For both HBB datasets, use `--task detect` and their respective single-modality YAMLs and run names. The teacher scripts default to 200 epochs, 640-pixel inputs, and batch size four. Each writes `teachers/<name>/weights/best.pt`. The student starts from its model configuration, loads trusted local teacher checkpoints, and holds their parameters fixed.

### DroneVehicle OBB

```bash
python train.py --data data/dronevehicle/dronevehicle.yaml --teacher-rgb teachers/dronevehicle_rgb/weights/best.pt --teacher-ir teachers/dronevehicle_ir/weights/best.pt --class-stats data/dronevehicle/class-census.json --device 0 --epochs 200 --batch 8 --imgsz 640 --workers 0 --project runs --name dronevehicle
python evaluate.py --data data/dronevehicle/dronevehicle.yaml --weights runs/dronevehicle/weights/best.pt --split test --device 0
```

### FLIR-aligned HBB

The score constraint uses the reciprocal `car`/`person` pair, selected from the sum of the two off-diagonal confusion counts on the training set of the fixed additive-fusion control. `bicycle` has no competing class. Keep these choices fixed when evaluating on the publisher holdout.

The release command runs on one GPU. The recorded benchmark run used two GPUs and a global batch size of eight.

```bash
python -m d2r_cfa.hbb train --dataset flir-aligned --data data/flir-aligned.yaml --teacher-rgb teachers/flir_rgb/weights/best.pt --teacher-ir teachers/flir_ir/weights/best.pt --class-stats configs/flir-class-stats.json --device 0 --epochs 200 --batch 8 --imgsz 640 --project runs --name flir-aligned
python -m d2r_cfa.hbb evaluate --dataset flir-aligned --data data/flir-aligned.yaml --weights runs/flir-aligned/weights/best.pt --split val --device 0 --imgsz 640
```

### LLVIP HBB

LLVIP has one class, so the class weight is one and the pair term is zero. Evaluate `last.pt` from the fixed stopping epoch at the 1,280-pixel resolution.

```bash
python -m d2r_cfa.hbb train --dataset llvip --data data/llvip.yaml --teacher-rgb teachers/llvip_rgb/weights/best.pt --teacher-ir teachers/llvip_ir/weights/best.pt --device 0 --epochs 100 --stop-epoch 37 --batch 2 --imgsz 1280 --workers 4 --project runs --name llvip
python -m d2r_cfa.hbb evaluate --dataset llvip --data data/llvip.yaml --weights runs/llvip/weights/last.pt --split test --device 0 --imgsz 1280
```
