# Reproducing the experiments

Use the pinned detector, fusion, and sampling submodules and the environment in the [README](README.md). The recorded runs used Linux, Python 3.10.20, PyTorch 2.11.0+cu128, and RTX 5090 GPUs. Student training used seed 0, FP32, no AMP, and SGD (base LR 0.01, momentum 0.937 after warm-up, weight decay 0.0005). Inputs contain three visible channels followed by three infrared channels. Teachers are separate, frozen single-modality detectors during student training.

## Prepare the inputs

Download the archives linked in the README. Extract the three DroneVehicle image archives into the directories below and keep the YOLO labels as a ZIP. Use the aligned image archives for both HBB datasets. The preparation commands expect new output directories.

```bash
python prepare_dronevehicle.py --train downloads/dronevehicle-train --val downloads/dronevehicle-val --test downloads/dronevehicle-test --label-archive downloads/labels.zip --output data/dronevehicle
python prepare_hbb.py --dataset flir-aligned --archive downloads/aligned.zip --output data/flir-aligned
python prepare_hbb.py --dataset llvip --archive downloads/LLVIP.zip --label-archive downloads/labels.zip --output data/llvip
```

| Dataset | Training pairs | Student selection | Scored split | Boxes |
| --- | ---: | --- | --- | --- |
| DroneVehicle | 17,990 | Official val, 1,469 pairs | Official val for ablations. Official val and 8,980-pair official test for comparison. | OBB |
| FLIR-aligned | 4,129 | Publisher holdout, 1,013 pairs | The same 1,013 pairs used for model selection. | HBB |
| LLVIP | 12,025 | Prespecified epoch 37 of a 100-epoch schedule | Official test, 3,463 pairs. | HBB |

DroneVehicle preparation crops the 100-pixel border on each side of the 840 × 712 originals, preserves the supplied YOLO polygon rows, and generates `class-census.json` from the official training labels. FLIR-aligned preparation converts the release XML to three-class YOLO labels, removes `dog` rows and clips the known right-edge overrun. The verified compressed release includes 4,129 identifiers in `align_train.txt`. LLVIP preparation maps the aligned official test images to the `val` portion of the supplied YOLO label archive and preserves those label bytes. The student YAML for fixed-epoch LLVIP has a training-only `val` placeholder. The fixed-epoch run skips validation and uses only training samples until the test evaluation.

| Artifact | SHA-256 |
| --- | --- |
| Shared converted YOLO label archive | `fc12114ae9357b539a61ba3940fe5ac94e51aaf7db122b27fb8e701d0023f8cd` |
| FLIR-aligned image archive | `1771794405fcbbb90a7d898845bfe551e3f3f52b5ffae7185a88cb8c356e74ff` |
| LLVIP aligned image archive | `b3b55475c093ac54663c467859eb31a82b840b53a7196ad1887cb547e4518b45` |
| DroneVehicle training label tree | `613e010c2a35469c5cb06597942ae21a07d15870fd52dff3f1430e03c67d1d7e` |

## Train the RGB and infrared teachers

`prepare_teachers.py` creates a dataset YAML per modality. DroneVehicle uses its official train/val split. FLIR-aligned uses the official training set and the publisher holdout. LLVIP holds out whole filename-prefix groups from the official training set to obtain 10,684/1,341 training/validation pairs and removes five zero-width annotation rows in those teacher views. Student labels remain as supplied. Teacher checkpoints use native validation fitness, `0.1 × mAP50 + 0.9 × mAP50–95`.

```bash
python prepare_teachers.py --dataset dronevehicle --source data/dronevehicle --output data/dronevehicle-teachers
python prepare_teachers.py --dataset flir-aligned --source data/flir-aligned --output data/flir-aligned-teachers
python prepare_teachers.py --dataset llvip --source data/llvip --output data/llvip-teachers

python train_teacher.py --task obb --data data/dronevehicle-teachers/rgb.yaml --name dronevehicle_rgb
python train_teacher.py --task obb --data data/dronevehicle-teachers/ir.yaml --name dronevehicle_ir
python train_teacher.py --task detect --data data/flir-aligned-teachers/rgb.yaml --name flir_rgb
python train_teacher.py --task detect --data data/flir-aligned-teachers/ir.yaml --name flir_ir
python train_teacher.py --task detect --data data/llvip-teachers/rgb.yaml --name llvip_rgb
python train_teacher.py --task detect --data data/llvip-teachers/ir.yaml --name llvip_ir
```

The recorded teachers trained for 200 epochs at 640 pixels and batch 4. Training from the supplied configuration produces new checkpoints under `teachers/<name>/weights/`. The [reference artifact manifest](configs/reference-artifacts.json) identifies the historical checkpoint files used in the original experiments. Those hashes can verify a separately obtained reference checkpoint. A new fit can produce a different checkpoint and metrics.

## Train and score the native students

CALF applies channel interaction at P3/P4 with a bottleneck reduction ratio of 16. P5 uses addition. DCSA replaces P4-to-P3 nearest-neighbor upsampling with four sampling groups and offset scale 0.25. DTFD uses offline dual-teacher distillation with CWD, unit temperature, attention constant 0.0001 and a cosine schedule from 0.8 to 0.08. ICLR uses the fourth-root class-frequency weighting clipped to [1, 2], and a pair loss with gain 0.1. The reciprocal pairs are car/van and truck/freight car for DroneVehicle and car/person for FLIR-aligned. Single-class LLVIP reduces to standard BCE.

The native evaluator uses one unfused forward per pair, rectangular batching, confidence 0.25, NMS threshold 0.70, and at most 300 detections. It computes 101-point AP at IoU thresholds 0.50 through 0.95. OBB uses ProbIoU and HBB uses box IoU. Precision, recall and F1 use the smoothed mean-F1 working point. The examples below score FP32 unless an evaluation precision flag is specified. A nominal size of 640 or 1280 can produce a rectangular input tensor when `rect` is enabled.

### DroneVehicle OBB

```bash
python train.py --variant full --data data/dronevehicle/dronevehicle.yaml --teacher-rgb teachers/dronevehicle_rgb/weights/best.pt --teacher-ir teachers/dronevehicle_ir/weights/best.pt --class-stats data/dronevehicle/class-census.json --device 0 --epochs 200 --batch 8 --imgsz 640 --workers 0 --name dronevehicle
python evaluate.py --data data/dronevehicle/dronevehicle.yaml --weights runs/dronevehicle/weights/best.pt --split val --name dronevehicle-native-val
python evaluate.py --data data/dronevehicle/dronevehicle.yaml --weights runs/dronevehicle/weights/best.pt --split test --name dronevehicle-native-test
```

Freeze the best checkpoint on official validation before test scoring. The original full-model parent is epoch 169. Its archived native fixed 640 FP32 test response is 80.64450% mAP50 and 66.77372% mAP50–95. The corrected manuscript rows add classification and box refinements described below.

### FLIR-aligned HBB

Run the historical global batch of eight across two GPUs on a single Linux host. The fixed class counts and reciprocal competitor mapping come from official training data, independently of the publisher holdout.

```bash
torchrun --standalone --nproc-per-node=2 -m d2r_cfa.hbb train --dataset flir-aligned --data data/flir-aligned/flir-aligned.yaml --teacher-rgb teachers/flir_rgb/weights/best.pt --teacher-ir teachers/flir_ir/weights/best.pt --class-stats configs/flir-class-stats.json --device 0,1 --epochs 200 --batch 8 --imgsz 640 --workers 4 --name flir-aligned
python -m d2r_cfa.hbb evaluate --dataset flir-aligned --data data/flir-aligned/flir-aligned.yaml --weights runs/flir-aligned/weights/best.pt --split val --device 0 --imgsz 640 --name flir-native-val
```

The manuscript row 76.8% / 44.4% rounds from 76.76970% / 44.36535% at epoch 51. These are native in-training validation metrics on the 1,013-pair selection set, with FP16, batch 8 and rectangular loading. A separately run FP32 evaluator measures the same metric family with a different execution setting. To rescore a restored epoch-51 checkpoint at the paper row's precision and batch size, use:

```bash
python -m d2r_cfa.hbb evaluate --dataset flir-aligned --data data/flir-aligned/flir-aligned.yaml --weights weights/reference-flir-e51.pt --split val --device 0 --imgsz 640 --half --batch 8 --name flir-reference-val
```

The historical launch used `CUDA_DEVICE_ORDER=PCI_BUS_ID`, GPU order `1,0`, `NCCL_P2P_DISABLE=1`, `NCCL_IB_DISABLE=1`, and two threads each for OpenMP, MKL and OpenBLAS. Those communication settings addressed the original host. The release entry point was exercised with a two-process CPU/Gloo test harness. The CUDA/NCCL run requires two suitable GPUs. The run had CUDA recovery boundaries, and the epoch-51 table receipt was captured after 191 committed epochs. Starting a fresh job follows the recipe and can yield a different best epoch and score. These results describe performance on the same holdout used for teacher and student selection.

### LLVIP HBB

```bash
python -m d2r_cfa.hbb train --dataset llvip --data data/llvip/llvip.yaml --teacher-rgb teachers/llvip_rgb/weights/best.pt --teacher-ir teachers/llvip_ir/weights/best.pt --device 0 --epochs 100 --stop-epoch 37 --batch 2 --imgsz 1280 --workers 4 --name llvip
python -m d2r_cfa.hbb evaluate --dataset llvip --data data/llvip/llvip.yaml --weights runs/llvip/weights/last.pt --split test --device 0 --imgsz 1280 --name llvip-native-test
python -m d2r_cfa.hbb evaluate --dataset llvip --data data/llvip/llvip.yaml --weights runs/llvip/weights/last.pt --split test --device 0 --imgsz 1280 --edge-vote --name llvip-edge-vote-test
```

Use `last.pt` at epoch 37, based on the 100-epoch schedule. The archived FP32 native result at 1280 is 95.54040% / 69.30191%. The manuscript 95.5% / 69.4% uses the same student and one forward per pair, with the selected low-strength four-edge vote after native NMS (95.53286% / 69.36543%). The vote adjusts retained boxes using same-class candidates with IoU at least 0.70. Scores, classes, and the set of retained detections are fixed across the two evaluations. The rule was selected on a 1,341-pair internal validation run before scoring the 3,463-pair test. The original fixed-epoch archive also has a separate 640-pixel native test measurement (94.22431% / 68.55912%).

## DroneVehicle ablations and corrected comparison

### Component ablation parents

Train the full model or one of the variants below with `train.py --variant <variant>`. The common student settings are 200 epochs, global batch 8, and 640 pixels on one GPU. Provide both teacher paths for rows using DTFD. Provide the training class census for rows using ICLR. Use `train_teacher.py --task obb` for the RGB and infrared controls. The `--workers` setting was 0 for the historical full model and 4 for the other paired variants. The archived parents were selected on validation; the epoch numbers are reference identities.

| Case | Variant | CALF | DCSA | DTFD | ICLR | Parent best epoch | Matched refit mAP50 / mAP50–95 (%) |
| --- | --- | :---: | :---: | :---: | :---: | ---: | ---: |
| 1 | `base` | | | | | 173 | 85.28 / 71.38 |
| 2 | `dtfd` | | | ✓ | | 161 | 84.66 / 70.88 |
| 3 | `calf` | ✓ | | | | 184 | 84.08 / 70.61 |
| 4 | `dcsa` | | ✓ | | | 162 | 85.01 / 71.11 |
| 5 | `iclr` | | | | ✓ | 163 | 85.43 / 71.56 |
| 6 | `calf-dcsa` | ✓ | ✓ | | | 158 | 84.81 / 71.00 |
| 7 | `calf-dcsa-dtfd` | ✓ | ✓ | ✓ | | 163 | 85.68 / 72.00 |
| 8 | `full` | ✓ | ✓ | ✓ | ✓ | 169 | 86.49 / 73.00 |

The last column is from the matched **two-stage classification refit** on official training images. It updates the 2,895 parameters in the three classification output layers while freezing the backbone, box regression, angle prediction and other layers. The stages perform 1,440 updates each on the same 720 training pairs using batch 1 and AdamW (LR 0.00003, weight decay 0.001). The first stage uses the recorded hard-sampling sequence and a rival-class penalty (gain 0.1). The second uses the recorded uniform sequence and adds training-only score targets from the fixed local complete-detector donor, with transfer gain 0.25. ICLR is carried over only for `iclr` and `full`. The eight results use the full 1,469-pair official validation set and one 640 FP32 forward per pair at batch 1, rect, confidence 0.25, and NMS 0.70. The corresponding historical RGB/IR controls after the matched refit gave 68.8953% / 46.6618% and 74.8246% / 54.9393% on the same split, respectively.

Train a compatible local donor on the pinned upstream detector graph using the same teachers. This external reference is used only to build training targets for the refit. Its own checkpoint is selected on the DroneVehicle validation set. A new donor fit may differ from the historical artifact. The original donor checkpoint and original training-panel prediction pack each have a SHA-256 entry in the reference manifest. Supply either a local donor checkpoint via `--donor-weights` or a frozen training-panel pack via `--donor-predictions`.

```bash
python train.py --variant external-donor --data data/dronevehicle/dronevehicle.yaml --teacher-rgb teachers/dronevehicle_rgb/weights/best.pt --teacher-ir teachers/dronevehicle_ir/weights/best.pt --name dronevehicle-donor
```

To refit a paired checkpoint, select the same variant used to train it. The default refit configuration supplies the archived 720-pair panel and both sample orders. Use an empty output directory for each variant.

```bash
python -m d2r_cfa.refit --data data/dronevehicle/dronevehicle.yaml --weights runs/dronevehicle/weights/best.pt --variant full --class-stats data/dronevehicle/class-census.json --donor-weights runs/dronevehicle-donor/weights/best.pt --output runs/dronevehicle-full-refit
python evaluate.py --data data/dronevehicle/dronevehicle.yaml --weights runs/dronevehicle-full-refit/refined.pt --split val --device 0 --batch 1 --name dronevehicle-full-refit-val
```

After the full refit, reuse its training-only donor pack for the other seven rows.

```bash
for variant in base dtfd calf dcsa iclr calf-dcsa calf-dcsa-dtfd; do
  training_args=()
  refit_args=()
  case "$variant" in
    dtfd|calf-dcsa-dtfd) training_args+=(--teacher-rgb teachers/dronevehicle_rgb/weights/best.pt --teacher-ir teachers/dronevehicle_ir/weights/best.pt) ;;
    iclr)
      training_args+=(--class-stats data/dronevehicle/class-census.json)
      refit_args+=(--class-stats data/dronevehicle/class-census.json) ;;
  esac
  python train.py --variant "$variant" --data data/dronevehicle/dronevehicle.yaml --name "dronevehicle-$variant" "${training_args[@]}"
  python -m d2r_cfa.refit --data data/dronevehicle/dronevehicle.yaml --weights "runs/dronevehicle-$variant/weights/best.pt" --variant "$variant" --donor-predictions runs/dronevehicle-full-refit/donor-predictions.json.gz --output "runs/dronevehicle-$variant-refit" "${refit_args[@]}"
  python evaluate.py --data data/dronevehicle/dronevehicle.yaml --weights "runs/dronevehicle-$variant-refit/refined.pt" --split val --device 0 --batch 1 --name "dronevehicle-$variant-refit-val"
done
```

Use the corresponding frozen teacher as the parent for each single-modality validation control. The refined checkpoint records whether the evaluator should read the visible or infrared stream.

```bash
for modality in rgb ir; do
  python -m d2r_cfa.refit --data data/dronevehicle/dronevehicle.yaml --weights "teachers/dronevehicle_$modality/weights/best.pt" --variant "$modality" --donor-predictions runs/dronevehicle-full-refit/donor-predictions.json.gz --output "runs/dronevehicle-$modality-refit"
  python evaluate.py --data data/dronevehicle/dronevehicle.yaml --weights "runs/dronevehicle-$modality-refit/refined.pt" --split val --batch 1 --name "dronevehicle-$modality-refit-val"
done
```

The raw historical parent audit used FP16, batch 8 and rectangular loading. For example, the raw `full` reference under that protocol gives 86.0798% / 72.6562% on val. To run this scoring configuration on a trusted parent checkpoint:

```bash
python evaluate.py --data data/dronevehicle/dronevehicle.yaml --weights runs/dronevehicle/weights/best.pt --split val --device 0 --half --batch 8 --name dronevehicle-parent-fp16-val
```

### Corrected DroneVehicle comparison

The comparison rows use the fixed full-model parent and the two-stage adapted classification head, then one native detector forward per RGB/IR pair. The earlier scoring recipe applies center voting and score/size correction. The later recipe retains those steps and adds an axis-aware width/height residual with strength 0.5 and angle strength 0. The calibration parameters were fitted to 720 official-training image pairs and selected on a distinct panel of 240 official-training pairs. These panels are disjoint from each other for calibration, while both came from the parent detector's training split. Official test results had already been inspected during the broader research campaign.

Generate the calibration capture using the fixed `refined.pt` from the full-variant step above. The calibration command fits the two scoring recipes using the archived panel in `configs/dronevehicle-calibration-panel.json` and records its own holdout AP. Finish fitting before capturing the official val and test. Both scoring methods reuse each split's capture, so each image pair requires one forward pass.

```bash
python -m d2r_cfa.obb_calibration capture --data data/dronevehicle/dronevehicle.yaml --weights runs/dronevehicle-full-refit/refined.pt --split train-panel --output runs/dv-calibration-train
python -m d2r_cfa.obb_calibration fit --capture runs/dv-calibration-train --output runs/dv-calibration

for split in val test; do
  python -m d2r_cfa.obb_calibration capture --data data/dronevehicle/dronevehicle.yaml --weights runs/dronevehicle-full-refit/refined.pt --split "$split" --output "runs/dv-capture-$split"
  for method in coupled oriented; do
    python -m d2r_cfa.obb_calibration score --capture "runs/dv-capture-$split" --fit runs/dv-calibration --method "$method" --output "evaluations/dv-$method-$split.json"
  done
done
```

| Frozen scoring recipe | Official val mAP50 / mAP50–95 (%) | Official test mAP50 / mAP50–95 (%) |
| --- | ---: | ---: |
| Joint score and size correction | 86.6054 / 73.5658 | 81.4059 / 67.8449 |
| Joint correction with the later axis-aware residual | 86.5994 / 73.7023 | 81.3993 / 67.9568 |

The release scorer was checked by refitting from the archived 960-pair calibration capture and rescoring the original 1,469-pair val and 8,980-pair test captures. Across both recipes and both splits, AP50, AP75, AP90 and AP50–95 agreed with the corresponding recorded scores within 0.00010 percentage points. These checks reuse archived detector predictions.

The manuscript text's 86.6 / 73.6 val and 81.4 / 68.0 test values come from different rows of this table. To compare both splits with one frozen scoring recipe, use the same row. Both archived results use the same 640 FP32 unfused detector (TF32 off), rect, batch 1, ProbIoU, confidence 0.25 and native rotated NMS 0.70.

Run the network-only complexity estimator independently of scoring. The full variant has 37,143,090 parameters. The 118.8777 GFLOPs estimate for one 1 × 6 × 640 × 640 input uses `2 × THOP MACs` plus analytic costs for fusion, grid generation and sampling operations. Calibration and NMS have separate costs.

```bash
python -m d2r_cfa.profile_obb --variant full > profile.json
```

## Checkpoint and metric verification

The [reference artifact manifest](configs/reference-artifacts.json) records historical source identities and expected stage metrics, expressed as percentages. The historical checkpoints and calibration state require a separate artifact archive. Public dataset downloads are listed in the README. Use `sha256sum <file>` on Linux or `Get-FileHash -Algorithm SHA256 <file>` in PowerShell to verify a restored file. When retraining or refitting from the recipes, compare the inputs, processing variant, precision, split and metrics. Evaluation outputs record the checkpoint digest, split, settings and metrics for the new run. Compare AP on a fixed split with the corresponding stage in the manifest.

For separately archived, trusted checkpoints, the converter can rebind the historical model classes to the release package. For the exact detector used by the corrected DroneVehicle comparison, supply the matching short-adapted parent and epoch-2 classification head from the manifest. The converter checks the head's recorded parent SHA-256.

```bash
python -m d2r_cfa.import_checkpoint --weights weights/reference-dv-short-ft.pt --head weights/reference-dv-joint-head.pt --output weights/reference-dv-refined.pt
```

Use the resulting `reference-dv-refined.pt` in place of a newly fitted checkpoint in the capture commands. For a legacy native student such as FLIR epoch 51, run the converter with the student checkpoint alone. Use the original archived files for SHA-256 comparisons.

The comparison rows from other papers retain their published values and citations. A score from reevaluating an external release belongs to that explicitly identified weight and protocol. For example, the published comparison source reports DroneVehicle test 81.4% / 68.1%, FLIR-aligned mAP50–95 of 46.1%, and LLVIP mAP50–95 of 70.8%. [M²D-LIF paper](https://openaccess.thecvf.com/content/ICCV2025/html/Zhao_Rethinking_Multi-modal_Object_Detection_from_the_Perspective_of_Mono-Modality_Feature_ICCV_2025_paper.html)
