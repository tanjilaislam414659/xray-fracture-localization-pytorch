# X-Ray Fracture Localization

This independent research project investigates how local contrast enhancement affects fracture localization in musculoskeletal X-rays. Using FracAtlas v7, it compares standard grayscale preprocessing with contrast-limited adaptive histogram equalization (CLAHE) under the same training conditions for a PyTorch object detector that runs on a CPU. The model selected on the validation set is evaluated on held-out images. A standalone inference tool exports annotated images and machine-readable bounding boxes in the original image coordinates.

## Results

| Preprocessing | Train images | Validation images | Best epoch | Validation AP@0.50 | Test images | Test AP@0.50 |
|---|---:|---:|---:|---:|---:|---:|
| Grayscale | 2,790 | 598 | 6 | **10.43%** | 597 | **7.20%** |
| CLAHE | 2,790 | 598 | 6 | 8.47% | — | — |

Grayscale won on validation and was the only checkpoint evaluated on test. At the validation-selected score threshold of 0.4136, the test set had **31 matched boxes, 153 false positives and 95 missed boxes**, for 16.85% precision and 24.60% recall. The test set contains 102 fractured images and 126 ground-truth boxes. Both runs took about 12 minutes each on this CPU. [Machine-readable results](reports/results.json)

![Four held-out radiographs showing a matched fracture, a miss without a detection, a localization miss and a false positive on a verified negative](reports/test-examples.png)

- `IMG0002472.jpg` shows a matched fracture with a score of 0.73. [Standalone inference overlay](reports/demo-prediction.png) · [Detection JSON](reports/demo-prediction.png.json)
- `IMG0000092.jpg` had a labeled fracture and no detections above the threshold.
- `IMG0001236.jpg` had a localization miss. The best overlap for one missed box was IoU 0.36.
- `IMG0002948.jpg` was a verified negative with four predicted boxes, including one scored 0.80.

## Preprocessing

The pipeline decodes each JPEG to grayscale, scales the longest edge to 256 px and centers the result on a square canvas. The CLAHE arm applies OpenCV CLAHE with a clip limit of 2.0 and an 8 × 8 tile grid to the resized image before padding. Both arms map each box using the actual rounded resize dimensions and padding offsets. The coordinate test checks known boxes, image boundaries and the inverse mapping.

![Three training radiographs before preprocessing, after grayscale resize and padding, and after CLAHE with the same geometry](reports/preprocessing.png)

## Dataset and split

The verified v7 archive contains **4,085 JPEG files, 4,083 CSV records, 719 COCO image entries and 924 COCO boxes**. The Figshare description lists 4,073 images. The counts here come from the downloaded archive. A verified negative has CSV `fractured=0` and `fracture_count=0`, sits in the `Non_fractured` folder, and has zero COCO boxes.

The audit found 14 groups of byte-identical files and 80 groups of identical decoded grayscale pixels. Three pixel-duplicate groups disagree on the binary fracture label and 14 groups disagree on the boxes among their positive members. The 98 excluded IDs include 59 truncated JPEGs, two IDs with multiple image paths, one COCO/image size disagreement and members of conflicting duplicate groups. The audit found zero invalid box geometries among the readable, uniquely mapped images it could check. See the [full audit](reports/dataset-audit.json).

| Split | Images | Fractured | Verified negatives | Fracture boxes |
|---|---:|---:|---:|---:|
| Train | 2,790 | 479 | 2,311 | 625 |
| Validation | 598 | 103 | 495 | 128 |
| Test | 597 | 102 | 495 | 126 |
| Total | 3,985 | 684 | 3,301 | 879 |

Seed 71 creates an approximately 70/15/15 stratified split. Matching decoded grayscale images stay together across all three splits. The metadata has no patient identifiers, so this is an image split and may contain different views from the same patient across splits.

## Model and evaluation

The detector uses a TorchVision MobileNetV3-Small backbone initialized with ImageNet weights, a three-scale feature pyramid and a stride-8 prediction head. It has 927,541 parameters. The earliest backbone blocks are frozen. Training uses focal classification loss, generalized IoU and Smooth L1 for box regression, plus random horizontal flips with box remapping. Grayscale images are passed through the RGB-normalized backbone as three channels.

Both experiments run six epochs with the same images, initialization, seeds, 16-image batches, four PyTorch threads and AdamW settings. Validation AP@0.50 picks the preprocessing mode and checkpoint. The selected checkpoint's validation F1 sets the confidence threshold for examples and inference. AP uses 101-point precision interpolation with one-to-one matching at IoU 0.50, and includes scores down to 0.005 after non-max suppression. Precision and recall use the fixed validation threshold.

Each completed epoch writes an atomic `last.pt` checkpoint with optimizer state and training history. Re-running the same command resumes from that checkpoint and repeats an interrupted partial epoch. The best validation checkpoint is saved separately as `best.pt`.

## Reproduce on Windows

Run these commands from the repository root in PowerShell. Setup reuses Python 3.11 when available. It can install the official 64-bit Windows Python 3.11.9 build into the workspace if needed. Fetch verifies the archive and initial model weights against pinned checksums. The scripts keep the archive, extracted data, cached images, environment and checkpoints in Git-ignored paths.

The reported run used Windows 11, Python 3.11.15, PyTorch 2.10.0+cpu, TorchVision 0.25.0+cpu and OpenCV 4.12.0.

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\setup.ps1
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\fetch.ps1
$py = '.\.venv\Scripts\python.exe'
& $py -u -m fracture.prepare
& $py -m unittest discover -s tests -v
```

Run the smoke check first. This trains on 48 images and validates on 24 images, evenly split between positive and negative examples. The smoke report is saved separately in [reports/smoke.json](reports/smoke.json).

```powershell
& $py -u -m fracture.train --mode gray --run runs/smoke --epochs 1 --smoke
```

Train both preprocessing variants and evaluate the validation-selected checkpoint on the test split.

```powershell
& $py -u -m fracture.train --mode gray --run runs/gray --epochs 6
& $py -u -m fracture.train --mode clahe --run runs/clahe --epochs 6
& $py -m fracture.evaluate
```

Run inference on the held-out example from the test report. Set the image argument to any supported grayscale or color JPEG or PNG to try another radiograph.

```powershell
$case = (Get-Content .\reports\results.json -Raw | ConvertFrom-Json).demo
& $py -m fracture.infer --checkpoint $case.checkpoint --image $case.image --output reports/demo-prediction.png
```

Inference saves `reports/demo-prediction.png` and `reports/demo-prediction.png.json`, with confidence scores and box coordinates in original pixels. The checkpoints and full held-out detections are stored under `runs/`.

## Attribution

FracAtlas v7 by Iftekharul Abedeen, Md. Ashiqur Rahman, Fatema Zohra Prottyasha, Tasnim Ahmed, Tareque Mohmud Chowdhury, and Swakkhar Shatabda (2023). The Figshare record lists CC BY 4.0. The figures in this README adapt FracAtlas radiographs by adding annotations and, for the preprocessing grid, resizing and adjusting contrast. [Versioned dataset and license](https://doi.org/10.6084/m9.figshare.22363012.v7) · [Scientific Data paper](https://doi.org/10.1038/s41597-023-02432-4) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

Figshare file ID `65518038`. Archive MD5 `fe9da2c7c285915ebee69dfdab8fd396`. Archive SHA-256 `b67ec2d290a022b3dcf47f78e9a37f7edcc80592c0571f439355bf00bd9f0e23`.
