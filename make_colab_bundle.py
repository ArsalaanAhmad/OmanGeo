"""Pack code + chips into colab_bundle/ for upload to Google Drive (see notebooks/colab_benchmark.ipynb).

  python make_colab_bundle.py

colab_bundle/code.zip        class_map.json, evaluate.py, make_splits.py, benchmark/, requirements.txt
colab_bundle/dataset.zip     dataset/      (fixed split chips, index, stats)
colab_bundle/dataset_cv.zip  dataset_cv/   (CV chips, index)
Chips are already deflate-compressed GeoTIFFs, so the zips are stored without recompression.
"""
import os
import zipfile

OUT = "colab_bundle"
CODE = ["class_map.json", "evaluate.py", "make_splits.py", "requirements.txt", "benchmark"]


def add(z, path):
    if os.path.isdir(path):
        for root, _, files in os.walk(path):
            if "__pycache__" in root:
                continue
            for f in files:
                z.write(os.path.join(root, f))
    else:
        z.write(path)


def main():
    os.makedirs(OUT, exist_ok=True)
    for name, paths, comp in [("code", CODE, zipfile.ZIP_DEFLATED), ("dataset", ["dataset"], zipfile.ZIP_STORED),
                              ("dataset_cv", ["dataset_cv"], zipfile.ZIP_STORED)]:
        p = f"{OUT}/{name}.zip"
        with zipfile.ZipFile(p, "w", comp) as z:
            for path in paths:
                add(z, path)
        print(f"{p}: {os.path.getsize(p) / 1e6:,.0f} MB")
    print(f"Upload the {OUT}/ folder to Google Drive as MyDrive/oman_geology/")


if __name__ == "__main__":
    main()
