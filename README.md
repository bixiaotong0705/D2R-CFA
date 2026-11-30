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

## Training and evaluation

For input preparation, see `python prepare_dronevehicle.py --help` or `python prepare_hbb.py --help`. Dataset YAML templates are in `configs/`.

Train one RGB teacher and one infrared teacher per dataset. For each teacher, prepare a single-modality dataset root that presents only the corresponding modality under `images/`, with matching `labels/`. Use a data YAML with `path`, `train`, `val`, `nc`, and `names`. Keep the same box format and class IDs as the paired dataset.

Select teacher checkpoints on the official validation split for DroneVehicle, the publisher holdout for FLIR-aligned, and a training-domain holdout for LLVIP.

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

## Datasets

- **DroneVehicle** [Images](https://github.com/VisDrone/DroneVehicle#dataset) · [YOLO labels](https://pan.baidu.com/s/1NBDTPIgdlvnARiO_Uy8c-w?pwd=ir9b)
- **FLIR-aligned** [Aligned dataset](https://drive.google.com/file/d/1xHDMGl6HJZwtarNWkEV3T4O9X4ZQYz2Y/view)
- **LLVIP** [Aligned dataset](https://github.com/bupt-ai-cz/LLVIP/blob/main/download_dataset.md) · [YOLO labels](https://pan.baidu.com/s/1NBDTPIgdlvnARiO_Uy8c-w?pwd=ir9b)
