# OmanGeo

Mapping rock units from Sentinel-2 imagery in the Hajar Mountains of Oman.

[![Code: MIT](https://img.shields.io/badge/code-MIT-blue.svg)](LICENSE)
[![Data: CC BY 4.0](https://img.shields.io/badge/data-CC%20BY%204.0-lightgrey.svg)](DATA_LICENSE.md)
[![Hugging Face](https://img.shields.io/badge/data-Hugging%20Face-yellow.svg)](https://huggingface.co/datasets/ArsalaanAhmad/OmanGeo)

![Sentinel-2 image and geological labels of the study area](docs/figures/overview.jpg)

## Why this dataset

Geological maps sit underneath a lot of practical work: finding minerals and groundwater, planning roads and towns, assessing landslide and earthquake risk. They are still made mostly by hand, from fieldwork and photo interpretation. Many regions have only coarse or outdated maps.

Satellites now image the whole planet every few days, so the natural question is whether a model can learn to draw these maps. There is plenty of benchmark data for land cover (forests, crops, buildings), but very little for geology. Geology is also a harder problem. A geological unit is defined by its age and origin, not its colour, so a model has to pick up texture, landform and context, not just spectra.

The Hajar Mountains are a good place to start. The climate is arid and there is almost no vegetation, so the rocks are exposed. The area includes the Samail ophiolite, one of the largest and best-exposed slices of oceanic crust and mantle on land anywhere, studied by geologists for decades. OmanGeo pairs that terrain with the national geological map, turning it into a dataset that machine-learning models can be trained and fairly tested on.

## What's in it

- **Imagery**: two Sentinel-2 L2A tiles (T40QEL, T40QFL) from 29 August 2025, about 23,000 km² at 10 m. Six bands: blue, green, red, near-infrared and two shortwave-infrared bands (B02, B03, B04, B08, B11, B12).
- **Labels**: every pixel is assigned one of six geological units, rasterised from the Oman geological map. Pixels from other map units, and the sea, are marked 0 and ignored.
- **Ready-made chips**: 512 × 512 GeoTIFFs with a fixed train/val/test split and a spatial 5-fold cross-validation.
- **Code**: an evaluation script, four baselines, and every script used to build the data, so the release can be regenerated end to end.

| ID | Class | What it is | Share |
|---|---|---|---|
| 1 | Ophiolite | Samail ophiolite: former oceanic crust and mantle | 29% |
| 2 | Listwaenite | Carbonated mantle rock; rare, one outcrop | 0.03% |
| 3 | Hajar | Limestone and dolomite of the Hajar Supergroup | 18% |
| 4 | Hawasina | Deep-sea sediments and volcanics, thrust into place | 12% |
| 5 | Huqf | The oldest rocks, exposed in the mountain cores | 6% |
| 6 | Alluvium | Gravel and sand in wadis and basins | 35% |

![Example chips](docs/figures/sample_chips.jpg)

## Getting the data

The data (about 5 GB) is on [Hugging Face](https://huggingface.co/datasets/ArsalaanAhmad/OmanGeo). Download it into a clone of this repository so the scripts find everything:

```bash
git clone https://github.com/ArsalaanAhmad/OmanGeo.git
cd OmanGeo
pip install -U huggingface_hub
hf download ArsalaanAhmad/OmanGeo --repo-type dataset --local-dir .
```

Add `--include "dataset/*"` to download only the fixed split (1.7 GB). You will get:

```
dataset/        train/ val/ test/ probe/   (images/ + masks/ in each), chip_index.csv, norm_stats.json
dataset_cv/     images/ masks/             chips for the 5 CV folds, chip_index.csv says which fold
QEL_HighRes_Image.tif, QFL_HighRes_Image.tif   full tiles, if you want to cut your own chips
QEL_HighRes_Mask.tif,  QFL_HighRes_Mask.tif
```

Loading a chip:

```python
import json, numpy as np, rasterio

with rasterio.open("dataset/train/images/QEL_r00000_c00000.tif") as f:
    image = f.read().astype("float32")      # (6, 512, 512), bands B02 B03 B04 B08 B11 B12
with rasterio.open("dataset/train/masks/QEL_r00000_c00000.tif") as f:
    mask = f.read(1)                        # 0 = ignore, 1-6 = classes

stats = json.load(open("dataset/norm_stats.json"))          # computed on the training set
image = (image - np.array(stats["mean"])[:, None, None]) / np.array(stats["std"])[:, None, None]
```

Pixel values are Sentinel-2 digital numbers; reflectance is `(DN - 1000) / 10000`. A PyTorch dataset class with augmentation is in [`benchmark/common.py`](benchmark/common.py).

## How the splits work

Rock units stretch for tens of kilometres. If training and test chips sit side by side, a model can score well just by recognising the same outcrop, which overstates how well it maps new ground. To avoid that, every split is a separate region, with a gap of at least 2.56 km between any two chips from different splits.

- **Fixed split**: train on the western part of the area and test on the eastern part of QFL. A small validation set sits inside the training region, for choosing checkpoints. Two extra "probe" chips cover the Listwaenite outcrop, which the test region doesn't contain.
- **Cross-validation**: the area is cut into five north–south strips, and each strip takes a turn as the test set. This shows how much scores vary from place to place.

<p align="center"><img src="docs/figures/split_layout.png" width="49%" alt="Fixed split"> <img src="docs/figures/cv_layout.png" width="49%" alt="Cross-validation folds"></p>

## Evaluating a model

Save one prediction per chip (same file name, values 1–6) and run:

```bash
python evaluate.py --split test --pred-dir path/to/predictions --boundary-px 10
```

The main metric is mean IoU over the classes present. The script also prints a second score that ignores a 100 m band along every map boundary, since boundaries on a geological map are rarely exact to 10 m. Please report the strict score, with the boundary-tolerant one alongside it. Choose checkpoints on `val`, never on `test`.

## Baseline results

Mean IoU on held-out regions. The fixed split is averaged over 3 training runs; cross-validation over 5 folds.

| Model | Fixed test | 5-fold CV |
|---|---|---|
| Random forest (per pixel) | 0.28 | 0.30 ± 0.03 |
| U-Net, ResNet-34 | 0.61 ± 0.01 | 0.66 ± 0.07 |
| DeepLabV3+, ResNet-50 | 0.61 ± 0.03 | 0.65 ± 0.05 |
| SegFormer-B2 | 0.62 ± 0.03 | 0.66 ± 0.04 |

Looking at the surrounding landscape, not just individual pixels, more than doubles accuracy. The three deep networks finish within a point of each other, less than their run-to-run variation, so none is clearly better. Scores depend more on *where* you test than on *which* model you use. Hawasina and Huqf are the hardest common classes. Listwaenite, with a single outcrop, is mostly missed. There is plenty of room left for better methods.

To reproduce the baselines, see [docs/DATASET.md](docs/DATASET.md#reproducing-everything). There is also a [Colab notebook](notebooks/colab_benchmark.ipynb) if you don't have a GPU.

## Good to know

- The labels come from a geological map, not from field checks of every pixel. Boundaries are approximate, and a unit can contain more than one rock type.
- The dataset covers one date and one region. How well models transfer to other mountains, or other seasons, is an open question.
- Full details are in **[docs/DATASET.md](docs/DATASET.md)**: band specifications, how the labels were made, per-split class statistics, per-class results, and an FAQ.

## Citation

```bibtex
@misc{ahmad2026omangeo,
  author = {Ahmad, Arsalaan},
  title  = {{OmanGeo}: A {Sentinel-2} Benchmark for Geological Unit Segmentation in the {Hajar} Mountains, {Oman}},
  year   = {2026},
  url    = {https://github.com/ArsalaanAhmad/OmanGeo}
}
```

## Licence

The code is MIT-licensed. The data is CC BY 4.0. If you use or share the data, please include:

> Labels derived from geological map data provided by the Ministry of Agriculture, Fisheries Wealth and Water Resources, Oman. Contains modified Copernicus Sentinel data 2025.

Thanks to Copernicus/ESA for the Sentinel-2 imagery, and to the Ministry of Agriculture, Fisheries Wealth and Water Resources and the UN Geoportal for the geological map. Questions are welcome as [GitHub issues](https://github.com/ArsalaanAhmad/OmanGeo/issues).
