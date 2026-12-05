# Annotations used in the project

Only the **labels** are stored here (small). Download the **images** with the links below (Hugging Face / Zenodo, no Baidu).

## AI-TOD-v2: `AI-TOD-v2/annotations_v2.zip` (11.8 MB)

| File inside | Content |
|---|---|
| `annotations/aitod_train_v2.json` | 11,214 train images, COCO format, 8 classes |
| `annotations/aitod_val_v2.json` | 2,804 val images (our evaluation set: every AI-TOD number is on val) |

Same file as `annotations_v2.zip` of the official release (md5 `6381366e2552bc350c7a09c3a28d1f1c`).
Classes in the order used for the stages: airplane, bridge, storage tank, ship | swimming pool, vehicle, person, windmill.
4+4 = first four, then last four; 2+2+2+2 = pairs in that order. Images are 800 × 800 px, mean object size 12.8 px.

**Images:** <https://huggingface.co/datasets/jwwangchn/AI-TOD>
```bash
# val (2.5 GB) and train (9.8 GB, four parts joined with cat)
wget https://huggingface.co/datasets/jwwangchn/AI-TOD/resolve/main/val.zip
for i in 1 2 3 4; do wget https://huggingface.co/datasets/jwwangchn/AI-TOD/resolve/main/train.zip.part$i; done
cat train.zip.part1 train.zip.part2 train.zip.part3 train.zip.part4 > train.zip
unzip -q val.zip && unzip -q train.zip && unzip -q annotations_v2.zip
```
`code/setup/02_download_dataset.sh` does all of this with checks (set `DATASET_ROOT` in `code/config.env`).
License: CC BY-NC-SA 4.0 (non-commercial). Cite Wang et al., ICPR 2021 and Xu et al., ISPRS 2022.

## DIOR-IOD (STAR-IOD protocol): `DIOR-IOD/DIOR-IOD_STAR-IOD_annotations.zip` (12 MB, 110 MB unpacked)

The class splits released by STAR-IOD (originally only on Baidu Netdisk). COCO-format JSON; `file_name` is the DIOR image name (e.g. `00001.jpg`).

| Folder inside | Setting | Files |
|---|---|---|
| `DIOR-IOD/annotation/` | **10+10** | `train.json` (all 20 classes), `train_task_1.json`, `train_task_2.json`, `test_task_1.json`, `test_task_2.json`, `test_task_12.json` (test set, all 20 classes) |
| `DIOR-IOD/4task/` | **5+5+5+5** | `train_task_1..4.json`, `test_task_1.json`, `test_task_12.json`, `test_task_123.json`, `test_task_1234.json` |

Our code reads `annotation/train.json` and `annotation/test_task_12.json` (= `4task/test_task_1234.json`) and builds the stages with STAR-IOD's class order; `code/run/check_dior_split.sh stariod` checks the per-class counts against STAR-IOD's Table 1. Point `DIOR_IOD_ROOT` (in `code/config.env`) at the folder where you unzip this file.

**Images** (all 23,463 DIOR images, put every `.jpg` in one folder = `DIOR_IMAGE_ROOT`):
- Hugging Face: <https://huggingface.co/datasets/torchgeo/dior> (`Images_trainval.zip` 3.9 GB, `Images_test.zip` 3.5 GB)
  ```bash
  wget https://huggingface.co/datasets/torchgeo/dior/resolve/main/Images_trainval.zip
  wget https://huggingface.co/datasets/torchgeo/dior/resolve/main/Images_test.zip
  mkdir -p JPEGImages && unzip -j -q Images_trainval.zip '*.jpg' -d JPEGImages && unzip -j -q Images_test.zip '*.jpg' -d JPEGImages
  ls JPEGImages | wc -l      # 23463
  ```
- or Zenodo (the official release with VOC XML labels, the copy our runs used): <https://zenodo.org/records/11213149>, `DIOR-VOC.zip` 7.4 GB, md5 `fc722ffcfc4579fcb7acc111cb79b08d`; images in `DIOR-VOC/VOC2007/JPEGImages`.

Cite Li et al., ISPRS 2020 (DIOR) and STAR-IOD (arXiv:2605.20738) for the splits.
