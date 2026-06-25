# ViewSparsifier: Killing Redundancy in Multi View Plant Phenotyping

Code for our winning solution to the Growth Modelling (GroMo) Grand Challenge at
ACM Multimedia 2025. ViewSparsifier predicts plant age (Days) and leaf count
(Leafs) from many overlapping camera views per plant. It reduces view redundancy
by training on a small, randomly chosen subset of views and by averaging
predictions over all rotational permutations of that subset.

Paper: ViewSparsifier, Proceedings of the 33rd ACM International Conference on Multimedia, 2025 (pages 14210 to 14215). University of the Bundeswehr Munich.

![ViewSparsifier architecture](images/architecture.png)

## Method in short

1. A frozen vision transformer (DINOv2 Giant) turns each selected view into a
   feature vector. For two combinations the transformer is trained instead
   (see below).
2. A binary selection vector of length 24 picks a subset of the 24 views of one
   height level. During training one random circular rotation of the vector is
   sampled per sample, during evaluation predictions from all 24 rotations are
   averaged.
3. The selected features get positional encodings, pass through a one layer
   transformer encoder, are mean pooled, and a two layer MLP with a PReLU
   activation regresses the target.

There is one specialized model per crop and task, so eight models in total.

## Repository layout

```
ViewSparsifier/        core library (model, datasets, trainer, evaluation, losses, optimizer, utils)
train_vectorwise.py    training entry point (GroMo challenge setting)
train_matrixwise.py    training entry point (experimental cross level extension)
eval.py                standalone evaluation of a checkpoint
data_prep/             dataset cleaning, splitting, cropping and feature extraction (see data_prep/README.md)
tools/                 notebooks for inspecting datasets, augmentations and selection generators
old/                   archived submissions and ablation notebooks (not needed to reproduce)
environment.yml        conda environment
```

## Setup

```
conda env create -f environment.yml
conda activate viewsparsifier
```

The code was run with Python 3.12, PyTorch 2.6 (CUDA 12.4), timm and transformers.

## Data

Place the raw GroMo 2025 data under `./data/` and run the preparation pipeline.
The full pipeline (cleaning, splitting, optional cropping, feature extraction) is
documented in [data_prep/README.md](data_prep/README.md). The winning models read
precalculated, frozen DINOv2 features, so the relevant extractors are
`data_prep/extract_fb_dinov2.py` and `data_prep/extract_fb_dinov2_cropped.py`.

## Training

Run from the repository root. Pick the task and crop by editing `prediction_type`
and `crop` in the config near the top of the script.

```
python train_vectorwise.py   # GroMo challenge setting (single height level)
python train_matrixwise.py   # experimental cross level extension (not submitted)
```

`train_vectorwise.py` is the script that produced the winning submissions. When
`use_best_run = True` (the default) it loads the verified winning hyperparameters
for the selected (task, crop) from the `best_runs` table in the script and ignores
the raw defaults. Set `use_best_run = False` to experiment with the plain config.

### Winning configurations per plant

The eight winning models share the architecture and these fixed choices: seed 11,
batch size 32, C-AdamW optimizer, cosine schedule with one warmup epoch, fusion
learning rate 4.2e-5, head learning rate 7.5e-4, minimum view spacing of 1 (so no
two selected views are directly adjacent). They differ only in the values below.

| Task  | Crop    | Views | Vector seed | Fusion dropout | Center crop | Encoder                         | Epochs |
|-------|---------|-------|-------------|----------------|-------------|---------------------------------|--------|
| Days  | mustard | 10    | 47          | 0.1125         | yes         | frozen DINOv2 Giant (224)       | 15     |
| Days  | okra    | 10    | 48          | 0.0            | yes         | frozen DINOv2 Giant (224)       | 15     |
| Days  | radish  | 6     | 45          | 0.1125         | yes         | frozen DINOv2 Giant (224)       | 15     |
| Days  | wheat   | 10    | 47          | 0.0            | no          | trainable DINOv2 Base (518)     | 4      |
| Leafs | mustard | 10    | 47          | 0.0            | yes         | trainable DINOv2 Base (518)     | 4      |
| Leafs | okra    | 10    | 47          | 0.1125         | yes         | frozen DINOv2 Giant (224)       | 15     |
| Leafs | radish  | 11    | 46          | 0.0            | yes         | frozen DINOv2 Giant (224)       | 15     |
| Leafs | wheat   | 11    | 46          | 0.1125         | no          | frozen DINOv2 Giant (224)       | 15     |

Notes:
* Center cropping removes static border regions. It is enabled for every crop
  except wheat, whose thin stalks would be cut off.
* Wheat Days and Mustard Leafs are the only two combinations where the vision
  transformer is trained (DINOv2 Base at 518 pixels, base learning rate 1e-5,
  4 epochs). For these the checkpoint also stores the backbone. All other
  combinations use frozen, precalculated DINOv2 Giant features.
* The values above reproduce the selection vectors of the winning run exactly.
  The winning configuration is trained on train plus validation with early
  stopping after 4 epochs (the model marked with a dagger in the paper).

The matrix variant (`train_matrixwise.py`) is an experimental extension that uses
all five height levels at once through a 5 by 24 selection matrix. It was only
explored for Radish Age (5 views, seed 46) and Wheat Leaf (17 views, seed 11) and
is not part of the official submission.

## Weights

The trained checkpoints live under `weights/Days/` and `weights/Leafs/`, one per
crop. These are the vector wise submission models only (the winning configuration
trained on train plus validation with early stopping after 4 epochs). Because GitHub rejects files above
100 MB, each checkpoint is stored as
`<name>.pth.part00`, `<name>.pth.part01` and so on. Rebuild the `.pth` files once
after cloning:

```
python weights/merge_weights.py
```

## Evaluation

`eval.py` rebuilds the winning configuration for a chosen (task, crop), loads a
checkpoint and reports MAE and RMSE on the evaluation split with the same
permutation averaging as in training. Set the checkpoint location with
`weights_dir` and pick the model with `prediction_type` and `crop` in the config
inside the file.

```
python eval.py
```

## Results

Mean Absolute Error on the challenge test split, averaged over the four crops
(lower is better). ViewSparsifier ranked first in both tasks.

| Task                 | Baseline | ViewSparsifier (best) |
|----------------------|----------|-----------------------|
| Plant Age (Days)     | 7.74     | 3.17                  |
| Leaf Count (Leafs)   | 5.52     | 1.99                  |

## Citation

If you use this code, please cite ViewSparsifier:

```bibtex
@inproceedings{kampa2025viewsparsifier,
  title={ViewSparsifier: Killing Redundancy in Multi-View Plant Phenotyping},
  author={Kampa, Robin-Nico and Deuser, Fabian and Habel, Konrad and Oswald, Norbert},
  booktitle={Proceedings of the 33rd ACM International Conference on Multimedia},
  pages={14210--14215},
  year={2025}
}
```

## Credits

Claude Code was used to clean up and publish this code more than a year after the
experiments. If you hit a bug or have a question, please contact the authors.
