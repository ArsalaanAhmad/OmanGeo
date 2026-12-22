# OmanGeo

**A Sentinel-2 benchmark for geological unit segmentation in the Hajar Mountains, Oman.**

OmanGeo maps six geological units (Ophiolite, Listwaenite, Hajar Supergroup, Hawasina, Huqf Supergroup, Alluvium) across the Hajar Mountains around the Samail ophiolite. It covers two Sentinel-2 L2A tiles (T40QEL, T40QFL; 6 bands at 10 m, ~23,000 km²), with labels rasterised from the Oman national geological map. It comes with a leakage-controlled fixed split, spatial 5-fold cross-validation, an evaluation script and baselines.

- **Data**: Hugging Face (link coming soon). Licence: CC BY 4.0 ([DATA_LICENSE.md](DATA_LICENSE.md)).
- **Code**: this repository. Licence: MIT ([LICENSE](LICENSE)).
- **Results**: [results/](results/) and the summary below.

### Baseline results (mIoU on the test sets)
| Model | Fixed split (3 seeds) | Spatial 5-fold CV |
|---|---|---|
| Random Forest (per pixel) | 0.280 | 0.297 ± 0.027 |
| U-Net (ResNet-34) | 0.614 ± 0.011 | 0.657 ± 0.065 |
| DeepLabV3+ (ResNet-50) | 0.613 ± 0.026 | 0.649 ± 0.049 |
| SegFormer (MiT-B2) | 0.623 ± 0.029 | 0.659 ± 0.042 |

Spatial context more than doubles accuracy over per-pixel classification. The three deep models are statistically tied: their differences are smaller than the spread across seeds and folds. Full per-class tables are in [results/benchmark_final.md](results/benchmark_final.md).

## Source data
| | QEL | QFL |
|---|---|---|
| Image | 6 bands, uint16, 10980×10980, 10 m, EPSG:32640 | same |
| Mask | 1 band, float32 → stored as uint8 in chips, 0 = nodata | same |
| x-extent (m) | 499980 – 609780 | 600000 – 709800 |
| Mask nodata | 0.42% | 11.86% (excluded units + sea) |

- **The tiles overlap**: QEL cols 10002–10979 and QFL cols 0–977 (978 px, 9.78 km) cover the same ground. Where both are labelled, the masks agree 100%. Every split covers this strip exactly once.
- Pixels with mask nodata contain **real imagery** (never all-zero), so they are unlabelled, not empty. Use `ignore_index=0`.

### Provenance
**Imagery**: Sentinel-2A Level-2A (bottom-of-atmosphere reflectance), acquired 2025-08-29 06:43:21 UTC, processing baseline N0511, relative orbit R120, MGRS tiles **T40QEL** and **T40QFL**. Downloaded from the Copernicus Browser on 2026-08-15.
- Band order (checked against the SAFE files): **B02, B03, B04, B08** (10 m, copied unchanged), then **B11, B12** (20 m, resampled to 10 m; closest to bilinear, exact method not recorded). Stacked in QGIS 3.44 on the native 10980×10980 tile grid.
- Values are digital numbers (DN) with the baseline-04.00 offset still in them: **reflectance = (DN − 1000) / 10000**.
- Clouds (from the L2A scene classification): 0.6% thin cirrus on QEL, ~0% on QFL. No cloud masking was applied.

**Labels**: UN Geoportal item "Geology_Oman" (data source: Ministry of Agriculture, Fisheries Wealth and Water Resources, Oman), https://geoportal.un.org/arcgis/home/item.html?id=5ea4cd010fca49f0b5a68c828eba7597. A polygon layer with 26 units in the `geology` field, accessed 2026-08-16. Map scale is not stated by the provider. The layer was exported to EPSG:4326, reprojected to EPSG:32640 and rasterised in QGIS onto the Sentinel-2 grid with the default pixel-centre rule (not all-touched). Re-rasterising the source reproduces the masks at 99.94–99.95%. Permission to redistribute the derived labels was obtained from the provider.

**Attribution**: "Labels derived from geological map data provided by the Ministry of Agriculture, Fisheries Wealth and Water Resources, Oman. Contains modified Copernicus Sentinel data 2025."

## Classes (`class_map.json`)
| ID | Unit | Description | % of valid px (both tiles, overlap once) |
|---|---|---|---|
| 1 | Ophiolite (Samail) | Obducted oceanic crust & mantle peridotite | ~28.6 |
| 2 | Listwaenite | Carbonated mantle peridotite (rare class) | 0.03 (61,563 px, one outcrop) |
| 3 | Hajar Supergroup | Platform carbonates / limestone | ~18 |
| 4 | Hawasina | Deep-marine sedimentary & volcanic nappes | ~12 |
| 5 | Huqf Supergroup | Proterozoic–Cambrian basement rocks | ~6.4 |
| 6 | Alluvium | Quaternary wadi gravel, sand, basin deposits | ~35 |

Each class is one unit of the source map, matched by name: Ophiolite, Listwaenite, "Hajar Super Group", "Hawasinah", Huqf, Alluvium.

**Excluded units (set to 0 = ignore).** Of the 26 units in the source layer, these six are kept. The remaining units present in the study area are ignored, together with areas without map coverage (mainly sea in QFL's north-east):

| Excluded unit | km² in QEL | km² in QFL |
|---|---|---|
| Hadhramaut Group (Paleogene cover) | 1.6 | 705.0 |
| Fars | 40.9 | – |
| Samail Nappe | – | 49.6 |
| Aruma | – | 31.6 |
| Tertiary | – | 13.3 |
| Shatan | – | 5.0 |
| Dune Sand | – | 4.4 |

Full per-tile and per-half breakdown: `sanity_report.txt` (from `python sanity_check.py`).
Classes 3 (Hajar) and 5 (Huqf) occur almost only in the northern halves, so a top/bottom split cannot be used.

## 1. Fixed split (`python make_splits.py` → `dataset/`)
![layout](docs/figures/split_layout.png)

| Split | Area | Chips | Valid px | Share |
|---|---|---|---|---|
| train | QEL + QFL cols 978–5361 | 591 | 136.6M | 69.1% |
| val | 7 stratified 3×3-chip blocks inside the train area | 66 | 16.8M | 8.5% |
| test | QFL cols 5618–10979 | 186 | 43.7M | 22.1% |
| probe | 2 chips at the lower-right end of the Listwaenite outcrop | 2 | 0.5M | 0.3% |

- **Buffers**: every chip in one split is at least 256 px (2.56 km) from every chip in any other split. QFL cols 5362–5617 form a dead zone between train and test that no chip touches.
- **Chips**: 512×512 GeoTIFFs. Images are uint16 (6 bands); masks are uint8 with nodata 0. Both are deflate-compressed and georeferenced. Chips with more than 50% nodata are skipped. File names give the source tile and pixel offset: `QFL_r01536_c01774.tif`.
- **Edge chips**: the 512 grid leaves the last 228 rows (and 242 east columns) uncovered, so one extra row (and column, in test) of chips sits flush with the tile edge. In train they simply overlap the row before. In val, test and probe, pixels already covered by an earlier chip are set to 0 (ignore), so each labelled pixel is scored once. Checked: labelled px in the chips equal unique labelled px for every eval split.
- **Shifted train chips**: 104 train chips that fell in a buffer were moved 256 px away from it instead of being dropped, so some train chips overlap each other. This happens only within train, so nothing leaks across splits.
- `dataset/chip_index.csv` lists each chip's split, source tile, offsets and **per-class pixel counts**. Use them to oversample Listwaenite: only 5 train chips contain it, 0.021% of train pixels.
- `dataset/norm_stats.json`: per-band mean and std from **train only**.

### Class mix per split (% of valid px)
| Split | Ophiolite | Listwaenite | Hajar | Hawasina | Huqf | Alluvium |
|---|---|---|---|---|---|---|
| train | 28.26 | 0.021 | 15.41 | 14.84 | 5.46 | 36.02 |
| val | 30.57 | 0 | 15.73 | 12.85 | 5.01 | 35.84 |
| test | 24.83 | 0 | 26.99 | 5.49 | 9.04 | 33.65 |
| probe | 41.36 | 4.09 | 9.16 | 2.72 | 0 | 42.66 |

Listwaenite: 29,352 px (48%) are in train and 21,445 (35%) in probe. The remaining 17% fall in the buffer around probe and are used by no split.

## 2. Spatial 5-fold cross-validation (`python make_cv_folds.py` → `dataset_cv/`)
![cv](docs/figures/cv_layout.png)

Five vertical strips with 256-px gaps between them. The chips are written once; fold *k* tests on strip *k* and trains on the other four. Every strip spans the full north–south range, so each one contains all five main classes. The fold 2/3 boundary cuts the Listwaenite outcrop, so each of those two folds can be tested on class 2 with the other part of the outcrop in train.

| Fold | Global cols | Chips | Valid px | Ophiolite | Listwaenite | Hajar | Hawasina | Huqf | Alluvium |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 0–4095 | 176 | 44.8M | 15.49 | 0 | 17.70 | 26.45 | 3.57 | 36.80 |
| 1 | 4352–8447 | 176 | 44.9M | 16.65 | 0 | 23.34 | 10.89 | 7.07 | 42.05 |
| 2 | 8704–11775 | 132 | 33.4M | 45.91 | 0.07 (24,141 px) | 9.86 | 6.74 | 1.10 | 36.31 |
| 3 | 12032–16639 | 198 | 50.4M | 42.08 | 0.06 (31,651 px) | 11.82 | 6.85 | 12.05 | 27.14 |
| 4 | 16896–20479 | 120 | 28.3M | 23.05 | 0 | 30.06 | 5.89 | 6.41 | 34.59 |

Global col = QEL col, or QFL col + 10002. Folds have no val set: choose the epoch count and hyperparameters on the fixed split's val, then train every fold with that same schedule. Report the mean ± std over the 5 folds.

## 3. Evaluation (`evaluate.py`)
```
python evaluate.py --split test  --pred-dir preds/test --boundary-px 10 --out results/test.json
python evaluate.py --split probe --pred-dir preds/probe
python evaluate.py --cv-fold 3   --pred-dir preds/cv3 --exclude 2      # leave Listwaenite out of the averages
```
Predictions are one `.tif` or `.npy` per chip, with the same name as the chip. Chips are pasted back onto the global map, so overlapping pixels count once. The script reports OA, per-class IoU/precision/recall/F1, and macro mIoU/F1 over every class present in the evaluated chips. Listwaenite has no pixels in the fixed test split, so it drops out there automatically. `--exclude` leaves chosen classes out of the averages. `--boundary-px r` adds a score that ignores pixels within *r* px of a class boundary, to allow for map-label imprecision.
Checked: masks used as predictions score 1.0. A 5-px shift scores mIoU 0.955 strict and 0.989 with `--boundary-px 10`.

## 4. Benchmark (`benchmark/`)
Run everything from the repository root. A GPU is needed for the deep models; see the Colab section.

| Model | Config | Parameters |
|---|---|---|
| Random Forest, per pixel: 6 bands + 5 band ratios, no spatial context | `rf_baseline.py` | – |
| U-Net, ResNet-34 encoder | `configs/unet_r34.yaml` | 24.4M |
| DeepLabV3+, ResNet-50 encoder | `configs/deeplabv3plus_r50.yaml` | 26.7M |
| SegFormer, MiT-B2 encoder | `configs/segformer_b2.yaml` | 24.7M |

The deep models start from ImageNet weights; segmentation-models-pytorch adapts the first convolution to 6 bands. Shared settings: 60 epochs, batch 8, AdamW with warm-up and cosine decay, cross-entropy + Dice loss, 90° rotations and flips for augmentation, and rare-class oversampling (chips are drawn with weights by class rarity, using `chip_index.csv`). Inputs are z-scored with `dataset/norm_stats.json`.

```
python benchmark/train.py   --config benchmark/configs/unet_r34.yaml --target fixed --seed 0   # or --target cv0..cv4
python benchmark/predict.py --run runs/unet_r34/fixed/seed0 --split test     # writes preds/ + metrics_test.json
python benchmark/rf_baseline.py --target fixed --seed 0
bash   benchmark/run_benchmark.sh        # all models x (fixed: 3 seeds, CV: 5 folds x 1 seed); re-runnable
python benchmark/summarize.py            # results/all_runs.csv, fixed_test.csv, cv.csv
```
- **Fixed split**: the best epoch is chosen by val mIoU (`best.pt`). Report test mean ± std over seeds. The probe set is reported separately.
- **CV folds** have no val set: they train for the same fixed schedule and use the final epoch (`last.pt`). Report mean ± std over folds.
- Every epoch writes `last.pt`, and re-running the same command resumes from it.

### Running on Google Colab
1. `python make_colab_bundle.py` creates `colab_bundle/` with `code.zip`, `dataset.zip` and `dataset_cv.zip` (~3.4 GB).
2. Upload that folder to Google Drive as `MyDrive/oman_geology/` (or edit `BUNDLE` in the notebook).
3. Open `notebooks/colab_benchmark.ipynb` in Colab with a GPU runtime and run the cells. It unpacks to the Colab machine's local disk and writes runs to Drive, so a disconnect costs at most one epoch.

## 5. Rebuilding the labels (`build_labels.py`)
```
python build_labels.py --from-service --compare          # download the UN layer and rasterise it
python build_labels.py --vector Geology_Oman.shp --compare
```
Rasterises the six `source_unit`s from `class_map.json` onto each tile's grid (pixel-centre rule) and writes `*_HighRes_Mask_rebuilt.tif`; it never overwrites the originals. Both routes reproduce the released masks at 99.94% (QEL) and 99.95% (QFL) of pixels.

## Limitations (state these in the paper)
1. **Listwaenite is a rare class from a single outcrop** (0.03% of pixels). Its scores come only from the probe set and CV folds 2/3, which test unseen parts of an outcrop the model has partly seen. Treat them as indicative.
2. **Map-derived labels.** Class boundaries are only as precise as the source map, whose scale is not stated, and units are defined by stratigraphy and tectonics, so one unit can contain several rock types. Report boundary-tolerant scores next to the strict ones.
3. **Spatial autocorrelation.** The 256-px (2.56 km) buffers prevent shared or touching chips but cannot remove correlation, because units extend much further.
4. **Train and test differ.** The fixed test region has more Hajar (27% vs 15%) and less Hawasina (5% vs 15%) than train. Report per-class metrics.
5. **Scope.** Two adjacent tiles (~210 × 110 km) from one acquisition date. Generalization beyond this part of the Oman mountains is untested.

## Files
- `sanity_check.py` → `sanity_report.txt`: shapes, CRS, overlap agreement, class counts and percentages, band statistics.
- `build_labels.py`: rebuilds the masks from the source map.
- `make_splits.py` → `dataset/`: the fixed split. `--dry-run` shows the layout without writing chips.
- `make_cv_folds.py` → `dataset_cv/`: the cross-validation folds. Writes `chip_index.csv`, `fold_stats.csv` and `cv_layout.png`.
- `evaluate.py`: metrics.
- `benchmark/`: `common.py`, `train.py`, `predict.py`, `rf_baseline.py`, `summarize.py`, `run_benchmark.sh`, `configs/`.
- `notebooks/colab_benchmark.ipynb` and `make_colab_bundle.py`: running on Colab.
- `class_map.json`: class IDs, names and source map units. `requirements.txt`: library versions used.
- Everything is deterministic (fixed seeds). Re-running the scripts reproduces the same chips.

## Citation
If you use OmanGeo, please cite it (see [CITATION.cff](CITATION.cff)):
```
A. Ahmad, "OmanGeo: a Sentinel-2 benchmark for geological unit segmentation in the Hajar Mountains, Oman," 2026.
```

## Licence and attribution
- Code: MIT. Data: CC BY 4.0.
- Attribution: "Labels derived from geological map data provided by the Ministry of Agriculture, Fisheries Wealth and Water Resources, Oman. Contains modified Copernicus Sentinel data 2025."
