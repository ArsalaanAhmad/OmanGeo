# OmanGeo

A Sentinel-2 benchmark for geological unit segmentation in the Hajar Mountains, Oman.

[![Code: MIT](https://img.shields.io/badge/code-MIT-blue.svg)](LICENSE)
[![Data: CC BY 4.0](https://img.shields.io/badge/data-CC%20BY%204.0-lightgrey.svg)](DATA_LICENSE.md)
[![Hugging Face](https://img.shields.io/badge/data-Hugging%20Face-yellow.svg)](https://huggingface.co/datasets/ArsalaanAhmad/OmanGeo)
[![DOI](https://img.shields.io/badge/DOI-10.57967%2Fhf%2F12717-blue.svg)](https://doi.org/10.57967/hf/12717)

Oman's Hajar Mountains contain the Samail ophiolite, widely regarded as the largest and best-exposed section of oceanic crust and upper mantle on land anywhere in the world. Here, rocks that formed beneath an ocean floor were thrust onto the Arabian continent. Because the climate is arid and almost nothing grows on the slopes, they lie bare at the surface, alongside the limestones, deep-sea sediments and ancient basement around them. Few places on Earth show this much geology this clearly from orbit.

OmanGeo turns that landscape into a machine-learning benchmark. Two Sentinel-2 tiles are labelled pixel by pixel with six geological units from the Oman national geological map. The release includes a train/val/test split and a cross-validation designed to stop spatial leakage, an evaluation script, and four baselines.

Why it matters: geological maps underpin mineral exploration, groundwater studies, infrastructure planning and hazard assessment, yet they are still drawn largely by hand from fieldwork. Open benchmarks for land cover are plentiful; benchmarks for geology are scarce. Geology is also a harder target. Units are defined by age and origin rather than surface colour, so a model has to use texture, landform and spatial context, not spectra alone.

![Sentinel-2 true colour (top) and OmanGeo labels (bottom)](docs/figures/overview.jpg)

## Dataset summary

| | |
|---|---|
| Imagery | Sentinel-2A L2A, 2025-08-29, MGRS tiles T40QEL and T40QFL |
| Bands | B02, B03, B04, B08 (10 m); B11, B12 (20 m, resampled to 10 m) |
| Coverage | ~23,000 km², 2 × 10980 × 10980 px with a 9.8 km overlap |
| Labels | 6 geological units + ignore, from the Oman geological map (UN Geoportal) |
| Chips | 512 × 512 px GeoTIFF, EPSG:32640 |
| Fixed split | 591 train / 66 val / 186 test / 2 probe chips |
| Cross-validation | 5 spatial folds, 802 chips |
| Metric | mIoU (strict), with a 10 px boundary-tolerant variant |
| Licence | Data CC BY 4.0, code MIT |

## Classes

| ID | Class | Map unit | Description | Share of labelled px |
|---|---|---|---|---|
| 0 | ignore | other units, sea | not scored | — |
| 1 | Ophiolite | Ophiolite | Samail ophiolite: obducted oceanic crust and mantle peridotite | 28.5% |
| 2 | Listwaenite | Listwaenite | Carbonated mantle peridotite; one outcrop | 0.03% |
| 3 | Hajar | Hajar Super Group | Permian–Cretaceous shelf carbonates (limestone, dolomite) | 17.9% |
| 4 | Hawasina | Hawasinah | Deep-marine sediments and volcanics, thrust beneath the ophiolite | 12.0% |
| 5 | Huqf | Huqf | Proterozoic–Cambrian rocks exposed in the mountain cores | 6.4% |
| 6 | Alluvium | Alluvium | Quaternary wadi gravels, sands and basin fill | 35.2% |

Map units outside these six (Hadhramaut Group, Fars, Aruma and others) and the sea are set to 0 and ignored. They still contain real imagery.

![Example 512 × 512 chips: image (top) and mask (bottom)](docs/figures/sample_chips.jpg)

## Download

The data is on [Hugging Face](https://huggingface.co/datasets/ArsalaanAhmad/OmanGeo) (~5 GB). Download it into a clone of this repository so that every script finds it:

```bash
git clone https://github.com/ArsalaanAhmad/OmanGeo.git
cd OmanGeo
pip install -U huggingface_hub
hf download ArsalaanAhmad/OmanGeo --repo-type dataset --local-dir .
```

| Path | Content | Size |
|---|---|---|
| `dataset/` | Fixed split: `train/ val/ test/ probe/`, each with `images/` and `masks/`; `chip_index.csv`, `norm_stats.json` | 1.7 GB |
| `dataset_cv/` | CV chips: `images/`, `masks/`; `chip_index.csv` gives each chip's fold | 1.6 GB |
| `Q*_HighRes_Image.tif` | Full tiles, 6 × uint16, for custom chipping | 0.95 GB each |
| `Q*_HighRes_Mask.tif` | Full-tile labels, uint8 | ~1 MB each |

Add `--include "dataset/*"` to fetch only the fixed split.

## Quick start

```python
import json, numpy as np, rasterio

with rasterio.open("dataset/train/images/QEL_r00000_c00000.tif") as f:
    image = f.read().astype("float32")      # (6, 512, 512): B02 B03 B04 B08 B11 B12
with rasterio.open("dataset/train/masks/QEL_r00000_c00000.tif") as f:
    mask = f.read(1)                        # 0 = ignore, 1-6 = classes

stats = json.load(open("dataset/norm_stats.json"))          # training-set mean / std
image = (image - np.array(stats["mean"])[:, None, None]) / np.array(stats["std"])[:, None, None]
```

Values are L2A digital numbers; reflectance = (DN − 1000) / 10000. A PyTorch `ChipDataset` with normalisation and augmentation is in [`benchmark/common.py`](benchmark/common.py).

## Splits

Geological units extend for tens of kilometres. If train and test chips are neighbours, a model can score well by recognising the same outcrop, which overstates how well it maps unseen ground. OmanGeo therefore uses separate regions for each split, with at least 256 px (2.56 km) between any two chips of different splits.

| Split | Region | Chips | Labelled px |
|---|---|---|---|
| train | QEL + western QFL | 591 | 136.6 M |
| val | 7 blocks of 3 × 3 chips inside the train region | 66 | 16.8 M |
| test | eastern QFL, beyond a 256 px dead zone | 186 | 43.7 M |
| probe | 2 chips on the Listwaenite outcrop (absent from test) | 2 | 0.5 M |

For cross-validation, the area is divided into five north–south strips with 256 px gaps. Each fold tests on one strip and trains on the other four, which shows how much performance varies by location.

<p align="center"><img src="docs/figures/split_layout.png" width="49%" alt="Fixed split layout"> <img src="docs/figures/cv_layout.png" width="49%" alt="Cross-validation strips"></p>

## Evaluation

Write one prediction per chip (same file name, values 1–6), then:

```bash
python evaluate.py --split test --pred-dir path/to/preds --boundary-px 10
python evaluate.py --cv-fold 0  --pred-dir path/to/preds_cv0 --boundary-px 10
```

The script mosaics the chips so every pixel counts once. It reports overall accuracy, per-class IoU, precision, recall and F1, and mean IoU over the classes present. With `--boundary-px 10` it also reports the same metrics ignoring a 10 px (100 m) band along label boundaries, because map boundaries are rarely exact at 10 m resolution. Report the strict mIoU as the main number. Select checkpoints on `val` only.

## Baseline results

Fixed split, test set: mean ± std over 3 seeds (random forest: 1 seed). The per-class columns are IoU.

| Model | OA | mIoU | mIoU (10 px tol.) | Ophiolite | Hajar | Hawasina | Huqf | Alluvium |
|---|---|---|---|---|---|---|---|---|
| Random forest | 0.45 | 0.28 | 0.29 | 0.60 | 0.30 | 0.11 | 0.22 | 0.17 |
| U-Net (ResNet-34) | 0.80 | 0.61 ± 0.01 | 0.67 ± 0.01 | 0.79 | 0.65 | 0.44 | 0.47 | 0.72 |
| DeepLabV3+ (ResNet-50) | 0.79 | 0.61 ± 0.03 | 0.66 ± 0.03 | 0.76 | 0.71 | 0.37 | 0.55 | 0.67 |
| SegFormer-B2 | 0.80 | 0.62 ± 0.03 | 0.67 ± 0.03 | 0.79 | 0.71 | 0.42 | 0.49 | 0.70 |

Spatial 5-fold cross-validation: mean ± std over folds.

| Model | OA | mIoU | mIoU (10 px tol.) | Listwaenite IoU* |
|---|---|---|---|---|
| Random forest | 0.51 ± 0.07 | 0.30 ± 0.03 | 0.31 ± 0.03 | 0.02 |
| U-Net (ResNet-34) | 0.86 ± 0.02 | 0.66 ± 0.07 | 0.71 ± 0.06 | 0.00 |
| DeepLabV3+ (ResNet-50) | 0.85 ± 0.01 | 0.65 ± 0.05 | 0.71 ± 0.04 | 0.04 |
| SegFormer-B2 | 0.85 ± 0.02 | 0.66 ± 0.04 | 0.71 ± 0.04 | 0.15 |

\* Listwaenite occurs only in folds 2 and 3.

Spatial context more than doubles mIoU over per-pixel classification. The three networks finish within about a point of each other, which is less than their seed-to-seed and fold-to-fold variation, so the choice of test region matters more than the choice of architecture. Hawasina and Huqf are the hardest common classes. Listwaenite, with a single outcrop, remains largely unsolved.

All deep models use the same recipe: ImageNet-pretrained encoders adapted to 6 bands, 60 epochs, batch 8, AdamW with cosine decay, cross-entropy + Dice loss, flip/rotation augmentation and class-balanced sampling, with no test-time augmentation. Per-run numbers are in [`results/`](results/). Training commands, the full benchmark script and a [Colab notebook](notebooks/colab_benchmark.ipynb) are described in [docs/DATASET.md](docs/DATASET.md#reproducing-everything).

## Limitations

- Labels are rasterised from a geological map of unstated scale, so boundaries are approximate. Units are defined stratigraphically, and one unit can contain several rock types.
- The dataset covers one acquisition date and two adjacent tiles. Test regions are spatially separate from training but lie in the same geological province.
- The 2.56 km buffers prevent overlapping or touching chips, but cannot remove all spatial correlation.
- Listwaenite comes from a single outcrop, so its scores are indicative only.

Band details, label provenance, per-split and per-fold class statistics, per-class CV results and an FAQ are in **[docs/DATASET.md](docs/DATASET.md)**.

## Citation

```bibtex
@misc{ahmad2026omangeo,
  author = {Ahmad, Arsalaan},
  title  = {{OmanGeo}: A {Sentinel-2} Benchmark for Geological Unit Segmentation in the {Hajar} Mountains, {Oman}},
  year   = {2026},
  publisher = {Hugging Face},
  doi    = {10.57967/hf/12717},
  url    = {https://huggingface.co/datasets/ArsalaanAhmad/OmanGeo}
}
```

## Licence and acknowledgements

Code: MIT ([LICENSE](LICENSE)). Data: CC BY 4.0 ([DATA_LICENSE.md](DATA_LICENSE.md)). When using or redistributing the data, please include:

> Labels derived from geological map data provided by the Ministry of Agriculture, Fisheries Wealth and Water Resources, Oman. Contains modified Copernicus Sentinel data 2025.

Sentinel-2 imagery courtesy of Copernicus/ESA. The geological map is from the Ministry of Agriculture, Fisheries Wealth and Water Resources, Oman, via the UN Geoportal. Questions and issues are welcome on [GitHub](https://github.com/ArsalaanAhmad/OmanGeo/issues).
