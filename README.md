# OmanGeo: Sentinel-2 geological unit segmentation in the Hajar Mountains, Oman

[![Code: MIT](https://img.shields.io/badge/code-MIT-blue.svg)](LICENSE)
[![Data: CC BY 4.0](https://img.shields.io/badge/data-CC%20BY%204.0-lightgrey.svg)](DATA_LICENSE.md)
[![Dataset on Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20dataset-OmanGeo-yellow.svg)](https://huggingface.co/datasets/ArsalaanAhmad/OmanGeo)

**OmanGeo** is a benchmark for mapping geological units from satellite imagery. It covers about 23,000 km² of the Hajar Mountains around the Samail ophiolite in northern Oman. Every 10 m pixel of two Sentinel-2 tiles is labelled with one of six map units, rasterised from the Oman national geological map. The release provides ready-to-train chips, a leakage-controlled train/val/test split, spatial 5-fold cross-validation, an evaluation script, and four baselines.

![OmanGeo overview](docs/figures/overview.jpg)

## Contents
- [At a glance](#at-a-glance)
- [Download](#download)
- [Quick start](#quick-start)
- [Data description](#data-description)
- [Splits](#splits)
- [Evaluation protocol](#evaluation-protocol)
- [Baselines and results](#baselines-and-results)
- [Reproducing everything](#reproducing-everything)
- [Limitations](#limitations)
- [FAQ](#faq)
- [Citation](#citation)
- [Licence and attribution](#licence-and-attribution)

## At a glance
| | |
|---|---|
| Task | Semantic segmentation, 6 classes plus ignore |
| Imagery | Sentinel-2 L2A, 2025-08-29, tiles T40QEL and T40QFL |
| Bands | B02, B03, B04, B08 (10 m) and B11, B12 (20 m resampled to 10 m) |
| Area | ~23,000 km² (2 × 10980 × 10980 px, 9.8 km overlap), ~216 M labelled px |
| Labels | Oman national geological map (Ministry of Agriculture, Fisheries Wealth and Water Resources), via the UN Geoportal |
| Chips | 512 × 512 px GeoTIFF, georeferenced (EPSG:32640) |
| Fixed split | train 591 · val 66 · test 186 · probe 2 chips |
| Cross-validation | 5 spatial folds, 802 chips |
| Primary metric | mIoU over the classes present, strict; a boundary-tolerant score is reported alongside |
| Best baseline | ~0.62 mIoU (fixed test), ~0.66 mIoU (CV) |

## Download
The data is hosted on Hugging Face: **[huggingface.co/datasets/ArsalaanAhmad/OmanGeo](https://huggingface.co/datasets/ArsalaanAhmad/OmanGeo)** (~5 GB).

```bash
git clone https://github.com/ArsalaanAhmad/OmanGeo.git
cd OmanGeo
pip install -U huggingface_hub
huggingface-cli download ArsalaanAhmad/OmanGeo --repo-type dataset --local-dir .
```
Downloading into the repository root puts every file where the scripts expect it. Fetch only what you need with `--include`, for example `--include "dataset/*"` for the fixed split only (~1.7 GB).

| Path | Content | Size |
|---|---|---|
| `dataset/` | Fixed split: `train/ val/ test/ probe/`, each with `images/` and `masks/`; `chip_index.csv`, `norm_stats.json`, `split_layout.json`, `split_stats.csv` | ~1.7 GB |
| `dataset_cv/` | CV chips: `images/`, `masks/`; `chip_index.csv` (fold of each chip), `fold_stats.csv`, `cv_layout.json` | ~1.6 GB |
| `QEL_HighRes_Image.tif`, `QFL_HighRes_Image.tif` | Full tiles, 6 bands, uint16 | ~1.4 GB each |
| `QEL_HighRes_Mask.tif`, `QFL_HighRes_Mask.tif` | Full-tile labels, uint8 | a few MB each |

Use the chips to benchmark. Use the full tiles if you need different chip sizes or your own splits; `make_splits.py` and `make_cv_folds.py` regenerate the released chips exactly.

## Quick start
```python
import json, numpy as np, rasterio

stats = json.load(open("dataset/norm_stats.json"))            # train-only mean/std, DN units
mean, std = (np.array(stats[k], "float32")[:, None, None] for k in ("mean", "std"))

with rasterio.open("dataset/train/images/QEL_r00000_c00000.tif") as src:
    img = src.read().astype("float32")                          # (6, 512, 512): B02 B03 B04 B08 B11 B12
with rasterio.open("dataset/train/masks/QEL_r00000_c00000.tif") as src:
    mask = src.read(1)                                          # (512, 512): 0 = ignore, 1..6 = classes

x = (img - mean) / std                                          # network input
y = mask.astype("int64") - 1                                    # 0..5 for training; -1 = ignore
reflectance = (img - 1000) / 10000                              # if you need physical units
```
`benchmark/common.py` has a ready-made PyTorch `ChipDataset`. It applies the normalisation, maps ignore to 255, and adds rotation/flip augmentation. To list the chips of a split, read `dataset/chip_index.csv`, or `dataset_cv/chip_index.csv` for CV.

![Sample chips](docs/figures/sample_chips.jpg)

## Data description
### Imagery
| Band | Sentinel-2 band | Wavelength (nm) | Native resolution |
|---|---|---|---|
| 1 | B02 blue | 490 | 10 m |
| 2 | B03 green | 560 | 10 m |
| 3 | B04 red | 665 | 10 m |
| 4 | B08 NIR | 842 | 10 m |
| 5 | B11 SWIR-1 | 1610 | 20 m → 10 m |
| 6 | B12 SWIR-2 | 2190 | 20 m → 10 m |

- **Product**: Sentinel-2A Level-2A (bottom-of-atmosphere reflectance), acquired 2025-08-29 06:43 UTC, processing baseline N0511, relative orbit R120, from the Copernicus Browser.
- **Values**: uint16 digital numbers that still include the L2A offset. **Reflectance = (DN − 1000) / 10000.**
- **Clouds**: 0.6% thin cirrus on QEL, ~0% on QFL; no cloud masking applied. QFL's north-east corner is sea, labelled ignore.
- **Grid**: the native MGRS tile grid, EPSG:32640 (UTM 40N). The tiles overlap by 978 columns (QEL cols 10002–10979 = QFL cols 0–977), and the labels agree 100% there. Global column = QEL column, or QFL column + 10002.

### Classes
| ID | Class | Map unit | Description | Share of labelled px | Colour |
|---|---|---|---|---|---|
| 0 | *ignore* | other units, sea | not scored | — | `#d9d9d9` |
| 1 | Ophiolite | Ophiolite | Samail ophiolite: obducted oceanic crust and mantle peridotite | ~28.6% | `#1b7837` |
| 2 | Listwaenite | Listwaenite | Carbonated mantle peridotite (rare; one outcrop) | 0.03% | `#e6550d` |
| 3 | Hajar | Hajar Super Group | Shelf carbonates (limestone, dolomite) | ~18% | `#3182bd` |
| 4 | Hawasina | Hawasinah | Deep-marine sedimentary and volcanic nappes | ~12% | `#9e5fb0` |
| 5 | Huqf | Huqf | Proterozoic–Cambrian rocks exposed in the mountain windows | ~6.4% | `#8c510a` |
| 6 | Alluvium | Alluvium | Quaternary wadi gravels, sands and basin fill | ~35% | `#f2e394` |

Each class corresponds to exactly one unit of the source map (`class_map.json`). Map units outside these six are set to **0 = ignore**, along with sea and unmapped areas. These units are Hadhramaut Group (705 km², mostly in QFL), Fars, Samail Nappe, Aruma, Tertiary, Shatan and Dune Sand. Ignore pixels contain real imagery: they are unlabelled, not empty.

### Labels
- **Source**: the "Geology_Oman" polygon layer on the [UN Geoportal](https://geoportal.un.org/arcgis/home/item.html?id=5ea4cd010fca49f0b5a68c828eba7597). Data source: Ministry of Agriculture, Fisheries Wealth and Water Resources, Oman. Field `geology`, 26 units, accessed 2026-08-16.
- **Rasterisation**: the layer was reprojected to EPSG:32640 and burned onto each tile's 10 m grid with the pixel-centre rule (not all-touched). `build_labels.py` reproduces the released masks at 99.94–99.95% of pixels, either from the live service or from a local export.
- **Nature of the labels**: these are geological map units, not spectral land cover. Boundaries are only as precise as the source map (scale not stated), and a unit can contain several rock types. Hence the boundary-tolerant metric.

### Chips and files
- **Chips**: 512 × 512 GeoTIFFs, deflate-compressed. Images are 6 × uint16; masks are uint8 with nodata 0. The name gives the source tile and pixel offset: `QFL_r01536_c01774.tif` = QFL, row 1536, column 1774. Chips with more than 50% ignore are skipped.
- **`chip_index.csv`**: one row per chip: split (or fold), file, tile, tile and global offsets, and per-class pixel counts. Use it for class-balanced sampling.
- **`norm_stats.json`**: per-band mean and std in DN, computed on train chips only. Use the same statistics for CV.
- **`split_layout.json` / `cv_layout.json`**: the exact chip windows; `split_stats.csv` / `fold_stats.csv`: class shares per split or fold.

## Splits
Geological units span tens of kilometres, so random chip splits leak spatially correlated pixels between train and test and inflate scores. OmanGeo uses **spatially separated regions with 256 px (2.56 km) buffers**: every chip in one split is at least 256 px from every chip in any other split. The overlap strip between the tiles appears only once.

### Fixed split (`dataset/`)
![Fixed split](docs/figures/split_layout.png)

| Split | Region | Chips | Labelled px | Use |
|---|---|---|---|---|
| train | QEL + QFL cols 978–5361 | 591 | 136.6 M | training |
| val | 7 class-stratified 3 × 3-chip blocks inside the train region | 66 | 16.8 M | model selection only |
| test | QFL cols 5618–10979 (east of a 256 px dead zone) | 186 | 43.7 M | **report this** |
| probe | 2 chips on the Listwaenite outcrop | 2 | 0.5 M | Listwaenite only (absent from test) |

| Split | Ophiolite | Listwaenite | Hajar | Hawasina | Huqf | Alluvium |
|---|---|---|---|---|---|---|
| train | 28.3% | 0.02% | 15.4% | 14.8% | 5.5% | 36.0% |
| val | 30.6% | 0 | 15.7% | 12.9% | 5.0% | 35.8% |
| test | 24.8% | 0 | 27.0% | 5.5% | 9.0% | 33.7% |
| probe | 41.4% | 4.1% | 9.2% | 2.7% | 0 | 42.7% |

### Spatial 5-fold cross-validation (`dataset_cv/`)
![CV folds](docs/figures/cv_layout.png)

Five north–south strips (global columns below) separated by 256 px gaps. Fold *k* tests on strip *k* and trains on the other four. Each strip spans the full latitude range, and the fold 2/3 boundary splits the Listwaenite outcrop.

| Fold | Global cols | Chips | Ophiolite | Listwaenite | Hajar | Hawasina | Huqf | Alluvium |
|---|---|---|---|---|---|---|---|---|
| 0 | 0–4095 | 176 | 15.5% | 0 | 17.7% | 26.5% | 3.6% | 36.8% |
| 1 | 4352–8447 | 176 | 16.7% | 0 | 23.3% | 10.9% | 7.1% | 42.1% |
| 2 | 8704–11775 | 132 | 45.9% | 0.07% | 9.9% | 6.7% | 1.1% | 36.3% |
| 3 | 12032–16639 | 198 | 42.1% | 0.06% | 11.8% | 6.9% | 12.1% | 27.1% |
| 4 | 16896–20479 | 120 | 23.1% | 0 | 30.1% | 5.9% | 6.4% | 34.6% |

CV folds have no validation set. Fix the epoch count and hyperparameters on the fixed split, train every fold with that schedule, and report mean ± std over folds.

## Evaluation protocol
Score with `evaluate.py`, so that results are comparable:
```bash
python evaluate.py --split test  --pred-dir preds/test  --boundary-px 10 --out test.json
python evaluate.py --split probe --pred-dir preds/probe
python evaluate.py --cv-fold 3   --pred-dir preds/cv3   --boundary-px 10
```
- **Predictions**: one `.tif` or `.npy` per chip, same file name as the chip, values 1–6.
- **Mosaicking**: chips are pasted back onto the global grid, so each labelled pixel counts once (edge chips overlap).
- **Metrics**: overall accuracy (OA), per-class IoU / precision / recall / F1, and macro mIoU and F1 over **the classes present** in the evaluated region. Listwaenite is absent from the fixed test set, so it drops out there automatically.
- **Boundary-tolerant score** (`--boundary-px 10`): also reports metrics ignoring pixels within 10 px (100 m) of a label boundary, to separate model errors from map-boundary imprecision. Report it **next to**, not instead of, the strict score.

**Report**: strict test mIoU (mean ± std over ≥ 3 seeds) and per-class IoU; CV mIoU (mean ± std over the 5 folds); probe Listwaenite IoU separately. Select models on `val` only, never on test.

## Baselines and results
| Model | Encoder | Params | Input |
|---|---|---|---|
| Random Forest | per-pixel, 6 bands + 5 band ratios | – | single pixel |
| U-Net | ResNet-34 (ImageNet) | 24.4 M | 512 × 512 chip |
| DeepLabV3+ | ResNet-50 (ImageNet) | 26.7 M | 512 × 512 chip |
| SegFormer | MiT-B2 (ImageNet) | 24.7 M | 512 × 512 chip |

Deep models share one recipe: 60 epochs, batch 8, AdamW with warm-up and cosine decay, cross-entropy + Dice loss, rotation/flip augmentation, and class-balanced chip sampling. Predictions use no test-time augmentation (`predict.py --tta` adds 8× flip/rotation TTA). Fixed-split runs keep the best-val epoch; CV runs use the final epoch.

### Fixed split, test set (mean ± std over 3 seeds; Random Forest 1 seed)
| Model | OA | **mIoU** | mIoU (10 px tol.) | Ophiolite | Hajar | Hawasina | Huqf | Alluvium |
|---|---|---|---|---|---|---|---|---|
| Random Forest | 0.452 | **0.280** | 0.288 | 0.597 | 0.296 | 0.111 | 0.224 | 0.174 |
| U-Net R34 | 0.798 ± 0.006 | **0.614 ± 0.011** | 0.665 ± 0.012 | 0.790 | 0.650 | 0.436 | 0.475 | 0.718 |
| DeepLabV3+ R50 | 0.795 ± 0.017 | **0.613 ± 0.026** | 0.664 ± 0.028 | 0.757 | 0.712 | 0.372 | 0.550 | 0.672 |
| SegFormer-B2 | 0.805 ± 0.019 | **0.623 ± 0.029** | 0.674 ± 0.033 | 0.791 | 0.713 | 0.417 | 0.492 | 0.702 |

### Spatial 5-fold CV (mean ± std over folds)
| Model | OA | **mIoU** | mIoU (10 px tol.) | Ophiolite | Listwaenite* | Hajar | Hawasina | Huqf | Alluvium |
|---|---|---|---|---|---|---|---|---|---|
| Random Forest | 0.512 ± 0.065 | **0.297 ± 0.027** | 0.309 ± 0.027 | 0.590 | 0.016 | 0.377 | 0.324 | 0.133 | 0.170 |
| U-Net R34 | 0.858 ± 0.017 | **0.657 ± 0.065** | 0.715 ± 0.058 | 0.827 | 0.000 | 0.802 | 0.577 | 0.575 | 0.740 |
| DeepLabV3+ R50 | 0.853 ± 0.015 | **0.649 ± 0.049** | 0.706 ± 0.043 | 0.823 | 0.042 | 0.794 | 0.563 | 0.550 | 0.734 |
| SegFormer-B2 | 0.853 ± 0.018 | **0.659 ± 0.042** | 0.712 ± 0.038 | 0.822 | 0.152 | 0.808 | 0.543 | 0.572 | 0.735 |

\* Listwaenite is present only in folds 2 and 3; its value is the mean of those two folds. Probe-set Listwaenite IoU: Random Forest 0.258, SegFormer 0.285 ± 0.210, U-Net 0.000, DeepLabV3+ 0.000.

**Takeaways**
- Spatial context more than doubles accuracy over per-pixel classification.
- The three deep architectures are **statistically tied**: their differences (≈ 0.01 mIoU) are smaller than the seed-to-seed and fold-to-fold spread.
- **Region difficulty dominates**: the same model scores 0.57–0.77 mIoU depending on the fold.
- Hawasina and Huqf are the hardest common classes. **Listwaenite is essentially unsolved**, an open challenge for rare-class methods.

Every run is listed in [`results/all_runs.csv`](results/all_runs.csv); more detail is in [`results/benchmark_final.md`](results/benchmark_final.md).

## Reproducing everything
```bash
pip install -r requirements.txt        # install the PyTorch build for your GPU first: https://pytorch.org
```
**Train, predict and score one model:**
```bash
python benchmark/train.py   --config benchmark/configs/unet_r34.yaml --target fixed --seed 0   # or --target cv0 … cv4
python benchmark/predict.py --run runs/unet_r34/fixed/seed0 --split test                      # preds + metrics_test.json
python benchmark/rf_baseline.py --target fixed --seed 0
```
**The full benchmark** (all models × 3 seeds on the fixed split + 5 CV folds; re-runnable, resumes after interruptions):
```bash
bash benchmark/run_benchmark.sh
python benchmark/summarize.py          # -> results/*.csv
```
About 13 GPU-hours on a T4, or 6–7 on an L4. No GPU? Use [`notebooks/colab_benchmark.ipynb`](notebooks/colab_benchmark.ipynb): run `python make_colab_bundle.py`, upload `colab_bundle/` to Google Drive and follow the notebook. Runs are saved to Drive and resume after disconnects.

**Rebuild the data from scratch** (needs the full tiles):
```bash
python build_labels.py --from-service --compare   # re-rasterise the labels from the UN Geoportal layer
python sanity_check.py                            # -> sanity_report.txt
python make_splits.py                             # -> dataset/
python make_cv_folds.py                           # -> dataset_cv/
python docs/make_readme_figures.py                # README figures
```
All steps are deterministic (fixed seeds).

## Limitations
1. **Two adjacent tiles, one date.** The test regions are spatially disjoint from training but lie in the same geological province. Generalisation to other regions, seasons or sensors is untested.
2. **Map-derived labels.** Boundaries carry the source map's imprecision, and units are stratigraphic/tectonic, not purely spectral. Labels follow the map, not the visible surface, so thin cover over bedrock may be labelled either way.
3. **Spatial autocorrelation.** 2.56 km buffers prevent shared or touching chips but cannot remove correlation, because units extend much further.
4. **Different class mixes.** The fixed test region has more Hajar (27% vs 15%) and less Hawasina (5.5% vs 15%) than train, so report per-class IoU.
5. **Listwaenite** comes from a single outcrop (0.03% of pixels). Its scores are indicative only.

## FAQ
**Which number do I report?**
Strict mIoU on the fixed test set (≥ 3 seeds) and CV mean ± std, both from `evaluate.py`. Add per-class IoU and the boundary-tolerant score.

**Can I use val for training?**
Only after model selection is final. Never tune on test.

**Should Listwaenite be in the mIoU?**
The evaluator averages over the classes present, so it counts in CV folds 2–3 and the probe set but not in the fixed test set. Use `--exclude 2` if you want a like-for-like 5-class average across folds, and say so.

**Why are some pixels 0?**
They belong to map units outside the six classes, to the sea, or to nothing on the map. Treat 0 as ignore and never predict it.

**Can I add other bands, a DEM or other dates?**
Yes: the chips are georeferenced, so any co-registered layer can be sampled at the same windows. Report it as a separate setting.

**Are the CV chips the same pixels as the fixed split?**
Yes. Both are cut from the same tiles, so never mix the two protocols within one experiment.

## Citation
If you use OmanGeo, please cite (see also [CITATION.cff](CITATION.cff)):
```bibtex
@misc{ahmad2026omangeo,
  author = {Ahmad, Arsalaan},
  title  = {{OmanGeo}: A {Sentinel-2} Benchmark for Geological Unit Segmentation in the {Hajar} Mountains, {Oman}},
  year   = {2026},
  url    = {https://github.com/ArsalaanAhmad/OmanGeo}
}
```

## Licence and attribution
- **Code**: MIT ([LICENSE](LICENSE)).
- **Data**: CC BY 4.0 ([DATA_LICENSE.md](DATA_LICENSE.md)). When you use or redistribute it, credit:
  > Labels derived from geological map data provided by the Ministry of Agriculture, Fisheries Wealth and Water Resources, Oman. Contains modified Copernicus Sentinel data 2025.

**Acknowledgements**: Copernicus / ESA for Sentinel-2 imagery; the Ministry of Agriculture, Fisheries Wealth and Water Resources, Oman, for the geological map; the UN Geoportal for hosting it.

Questions and issues: please open a [GitHub issue](https://github.com/ArsalaanAhmad/OmanGeo/issues).
