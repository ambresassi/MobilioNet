# MobilioNet

A model that predicts **semantic segmentation and depth from one RGB frame**, in
a single forward pass, small enough to run on a phone. It was built for an
assistive navigation app: it marks which parts of the scene are safe to walk
on, and estimates how far away things are.

A demonstration video of MobilioNet running in the navigation app is in this
repository: `MobilioNet_demonstration_video_480_compressed.mp4`.

DINOv3 ConvNeXt-Tiny backbone, FPN heads, 480x480 input, exported to ONNX for
Unity/Sentis.

## What's in here

```
models/train.py        training; also defines the three heads
dataset/dataloader.py  the three datasets and the class taxonomies
evaluation/            metrics on the SANPO test set
export/                torch -> ONNX -> Unity graph
scripts/               the commands that produced the released models
results/               what those models scored, and their training curves
third_party/dinov3/    Meta's DINOv3, vendored so the backbone code is fixed
```

## The two models

|              | **MobilioNet-B**            | **MobilioNet-D**              |
|--------------|-----------------------------|-------------------------------|
| Focus        | segmentation                | segmentation and depth        |
| Classes      | 3 (`3safety`)               | 4 (`4safety_xwalk_v3`)        |
| Seg head     | FPN, width 128              | FPN, width 128                |
| Depth head   | 1x1 conv                    | 1x1 conv on stage 3           |
| Pretrained on| SANPO synthetic             | Mapillary Vistas              |
| Finetuned on | SANPO real, chest + head    | SANPO real, chest + head      |
| Best weights | `best.pt`                   | `best_combined.pt`            |

The 3 classes are `safe_to_walk`, `not_safe_to_walk` and `obstacle`.
`4safety_xwalk_v3` adds `crosswalk` and folds sky into `obstacle`.

In figures and tables, the class called `obstacle` in the code is written
**background**.

## There are no weights here

The models have to be trained locally. That takes about 7 hours of GPU time
for MobilioNet-B and about 8 for MobilioNet-D.

The reason is licensing. Both models are fine-tuned from Meta's DINOv3 weights,
which makes them derivative works under the DINOv3 License. 

Datasets are not included either. Get SANPO and Mapillary Vistas from their own
sources.

## Setup

**1. Environment**

```bash
conda create -n mobilionet python=3.12 && conda activate mobilionet
pip install -r requirements.txt
```

**2. The backbone**

Meta gates the DINOv3 weights behind a form. Run the script with no arguments
and it prints the procedure:

```bash
scripts/fetch_backbone.sh
```


**3. Datasets**

Edit these paths to point at the local copies:

| path | file | needed for |
|---|---|---|
| `SANPO_ROOT` | `models/train.py`, both `evaluation/` scripts | everything |
| `MAPILLARY_ROOT` | `models/train.py` | MobilioNet-D only |
| `NYU_DEPTH_ROOT` | `models/train.py` | optional, `--add-depth-aux` |

Train and test splits are read from `SANPO_ROOT/_meta/*/splits/*.txt`. Nothing
else needs configuring: the paths to the backbone and to DINOv3 are worked out
from where this repository sits, so it can be moved or renamed freely.

## Training

**MobilioNet-B** — one script, about 7 hours:

```bash
scripts/train_MobilioNet-B.sh
```

**MobilioNet-D** — two scripts, in this order:

```bash
scripts/pretrain_mapillary.sh     # 5-6 h
scripts/train_MobilioNet-D.sh     # 2.5 h, also exports the ONNX
```

MobilioNet-D does not train from scratch. It starts from a Mapillary
segmentation pretrain, so the first script has to finish before the second will
run. The second one stops with instructions if that step is missing.

These are plain shell scripts, not job files. The published results came from one A100 with 8 CPU cores and 32 GB of
RAM.

If a run dies partway, restart it with `--resume <run-dir>/latest.pt` added to
that command. A stage that already finished exits straight away, so re-running a
whole script is safe.

## Checking the results

Compare against `results/`. The published models scored:

| model | test split | frames | mIoU | depth δ<1.25 | AbsRel |
|---|---|---|---|---|---|
| MobilioNet-B | chest | 15,287 | 0.775 | 0.824 | 0.154 |
| MobilioNet-B | chest + head | 23,073 | 0.828 | 0.753 | 0.229 |
| MobilioNet-D | chest | 15,287 | 0.737 | 0.771 | 0.196 |

Depth figures are for obstacle pixels closer than 10 m, which is the number
SANPO's paper Table 5 reports.

## Evaluating and exporting

```bash
python evaluation/eval_sanpo_chest.py      --ckpt <ckpt> --taxonomy <tax> --out-json <json>
python evaluation/eval_sanpo_chest_head.py --ckpt <ckpt> --taxonomy <tax> --out-json <json>

python export/export_onnx.py --ckpt <ckpt> --out model_op15.onnx \
    --num-classes 4 --seg-head fpn        # use 3 for MobilioNet-B
python export/patch_onnx.py --src model_op15.onnx --dst model_unity.onnx
```

**The two evaluation scripts compute identical metrics.** The only difference is
which test split they default to:

| script | split | frames |
|---|---|---|
| `eval_sanpo_chest.py` | chest, 30 sessions | 15,287 |
| `eval_sanpo_chest_head.py` | chest and head, 48 sessions | 23,073 |



## Things that are easy to get wrong

**Depth beyond 10 m is clipped, not masked.** Those pixels stay in training as a
flat 10 m target. Masking them would throw away about 16% of the supervision.

**`depth == 0` means no data, not zero distance.** It is SANPO's stereo failure
value, and it is masked out. 

**Checkpoints are not standalone.** They only store the backbone stages that
were unfrozen. Loading one rebuilds the DINOv3 backbone first, then applies
them. `export/` and `evaluation/` handle.

## License

- `third_party/dinov3/` belongs to Meta and is under the DINOv3 License, which
  is not an open-source license.
- Any checkpoint trained with this code is a derivative of the DINOv3 weights.
  Redistributing one carries Meta's license with it.

Tag `v1.0.0` is the code that produced the numbers above. Later commits on
`main` may not.
