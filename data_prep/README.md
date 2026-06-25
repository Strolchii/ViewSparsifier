# Data preparation

Scripts that turn the raw GroMo 2025 dataset into the layout expected by training
and evaluation. Every script uses paths relative to the repository root, so run
them from there, for example `python data_prep/clean_metadata.py`.

## Expected raw layout

The raw challenge data is expected under `./data/`:

```
data/
  images/<crop>/p<P>/d<D>/L<L>/<crop>_p<P>_d<D>_L<L>_<deg>.png
  csv files/uncleaned/<crop>.csv
```

`<crop>` is one of `mustard`, `okra`, `radish`, `wheat`. `p<P>` is the plant,
`d<D>` is the day, `L<L>` is one of the five height levels, and `<deg>` is the
rotation angle in degrees (0, 15, 30, ..., 345; that is 24 views per level).

## Pipeline order

Run the steps in this order. Most scripts process one crop at a time, so set the
crop variable near the top of the file and run it once per crop.

### 1. clean_metadata.py
Reads `data/csv files/uncleaned/<crop>.csv` and writes
`data/csv files/cleaned/<crop>.csv`. It rebuilds the directory path column from
the original filenames, drops the raw filename, and removes duplicate rows.
Set `meta_file` at the top to the crop you want to process.

### 2. create_splits.py
Reads `data/csv files/cleaned/<crop>.csv` and writes
`data/csv files/splits/<crop>_train_split.csv` and `<crop>_eval_split.csv`.
The split groups by plant (the `p<P>` level) so that all views of one plant stay
in the same split, and it targets roughly 20 percent for evaluation (tolerance
2.5 percent, refined at the day level if needed). Seed is 42.
Set `meta_file` at the top to the crop you want to process.

### 3. cut_images.py (optional, for the image based pipeline)
Writes center cropped PNGs to `data/images-cutted/` for `mustard`, `okra` and
`radish`. Wheat is left out on purpose, since its thin stalks would be cut off.
The per crop crop boxes (pixels removed after resizing to 3024 by 4032) are:

| crop    | top | bottom | left | right |
|---------|-----|--------|------|-------|
| mustard | 200 | 80     | 0    | 0     |
| okra    | 0   | 350    | 0    | 0     |
| radish  | 280 | 0      | 0    | 0     |
| wheat   | none (uncropped) |   |   |   |

You only need this step if you train directly on images. For the feature based
pipeline the `*_cropped.py` extractors apply the same crop on the fly.

### 4. Feature extraction (recommended)
The winning models train on precalculated, frozen features instead of raw images.
Each extractor reads every PNG under `data/images/`, runs a frozen vision encoder
with mean pooling, and stores one `.pkl` feature tensor per image under
`data/precalculated_features/<encoder>/<images or images-cutted>/...`, mirroring
the input folder structure.

Two flavours per encoder:
* `extract_*.py` writes to `precalculated_features/<encoder>/images/`
  (full, uncropped frames).
* `extract_*_cropped.py` writes to `precalculated_features/<encoder>/images-cutted/`
  and applies the per crop center crop above on the fly (wheat stays uncropped).

Available extractors:
* `extract_fb_dinov2.py` and `extract_fb_dinov2_cropped.py`: DINOv2 (the winning
  encoder, `facebook/dinov2-giant`).
* `extract_google_siglip2.py` and `extract_google_siglip2_cropped.py`: SigLIP and
  PaliGemma SigLIP encoders.
* `extract_timm_vit.py` and `extract_timm_vit_cropped.py`: timm ViT encoders
  (EVA-02, ViT So150M2, and similar). Set `img_size` at the top.

Set `model`, `num_gpus` and `batch_size` near the top of each extractor. They use
one process per GPU. The folder name under `precalculated_features/` is derived
from the model name, and it must match the last part of `input_model` used in the
training config (for example `precalc/fb-dinov2-giant` loads features from
`precalculated_features/fb-dinov2-giant/`).

## How training consumes the result

`CropDatasetLevelwise` and `CropDataset` read:
* features from
  `data/precalculated_features/<encoder>/<images or images-cutted>/<crop>/p../d../L../<name>.pkl`
  when `input_model` starts with `precalc/`, or
* the PNGs under `data/images/` or `data/images-cutted/` otherwise.

`center_cropping=True` selects the `images-cutted` variant, `center_cropping=False`
selects the full `images` variant.
