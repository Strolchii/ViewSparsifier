"""
Standalone evaluation for ViewSparsifier (vector wise, GroMo 2025 setting).

It rebuilds the exact winning configuration for a given (prediction_type, crop),
loads the matching checkpoint and reports Mean Absolute Error (MAE) and Root Mean
Square Error (RMSE) on the evaluation split, using the same permutation averaging
as during training.

By default it evaluates the winning weights stored in ./weights, which are the
sub-3 models from the paper (trained on train plus validation, early stopping
after 4 epochs, the configuration marked with a dagger).

Run it from the repository root, for example:
    python eval.py

Pick which model to evaluate by editing prediction_type and crop in the config
below. The best_runs table mirrors the one in
experiment_scripts/train_vectorwise.py.
"""

import os
import torch

import numpy as np

from dataclasses import dataclass
from timm.data import resolve_data_config

from ViewSparsifier.model import CropModel
from ViewSparsifier.evaluate import evaluate
from ViewSparsifier.dataset import CropDatasetLevelwise
from ViewSparsifier.utils import generate_24_vector, setup_system
from ViewSparsifier.transforms import get_transforms_val


frozen_giant = dict(input_model='precalc/fb-dinov2-giant', image_size=224)
trained_base = dict(input_model='timm/vit_base_patch14_dinov2.lvd142m', image_size=518)

# Same winning vector wise configuration as in train_vectorwise.py.
best_runs = {
    ('Days', 'mustard'): dict(ones_count=10, selection_vector_seed=47, distance_between_ones=1, fusion_dropout=0.1125, center_cropping=True,  **frozen_giant),
    ('Days', 'okra'):    dict(ones_count=10, selection_vector_seed=48, distance_between_ones=1, fusion_dropout=0.0,    center_cropping=True,  **frozen_giant),
    ('Days', 'radish'):  dict(ones_count=6,  selection_vector_seed=45, distance_between_ones=1, fusion_dropout=0.1125, center_cropping=True,  **frozen_giant),
    ('Days', 'wheat'):   dict(ones_count=10, selection_vector_seed=47, distance_between_ones=1, fusion_dropout=0.0,    center_cropping=False, **trained_base),
    ('Leafs', 'mustard'):dict(ones_count=10, selection_vector_seed=47, distance_between_ones=1, fusion_dropout=0.0,    center_cropping=True,  **trained_base),
    ('Leafs', 'okra'):   dict(ones_count=10, selection_vector_seed=47, distance_between_ones=1, fusion_dropout=0.1125, center_cropping=True,  **frozen_giant),
    ('Leafs', 'radish'): dict(ones_count=11, selection_vector_seed=46, distance_between_ones=1, fusion_dropout=0.0,    center_cropping=True,  **frozen_giant),
    ('Leafs', 'wheat'):  dict(ones_count=11, selection_vector_seed=46, distance_between_ones=1, fusion_dropout=0.1125, center_cropping=False, **frozen_giant),
}


@dataclass
class EvalConfiguration:
    prediction_type: str = 'Days'   # GroMo 2025 Task ('Days', 'Leafs')
    crop: str = 'radish'            # Crop type ('mustard', 'okra', 'radish', 'wheat')

    weights_dir: str = './weights'  # Expects {weights_dir}/{prediction_type}/{crop}.pth
    data_path: str = './data/'

    seed: int = 11
    batch_size_eval: int = 32
    using_unique_permutations_for_eval: bool = True
    num_workers: int = 0 if os.name == 'nt' else 4
    device: str = 'cuda' if torch.cuda.is_available() else 'cpu'
    verbose: bool = True


config = EvalConfiguration()

if __name__ == '__main__':
    key = (config.prediction_type, config.crop)
    if key not in best_runs:
        raise KeyError(f'No best run defined for {key}.')
    run = best_runs[key]

    setup_system(seed=config.seed)

    checkpoint_path = os.path.join(config.weights_dir, config.prediction_type, f'{config.crop}.pth')
    print('Evaluating {} / {}'.format(config.prediction_type, config.crop))
    print('Checkpoint:', checkpoint_path)
    print('Configuration:', run)

    if 'precalc' not in run['input_model']:
        input_model_config = resolve_data_config(model=run['input_model'], use_test_size=True)
        mean = input_model_config['mean']
        std = input_model_config['std']
    else:
        mean = 0
        std = 0

    # -----------------------------------------------------------------------------#
    # Model                                                                        #
    # -----------------------------------------------------------------------------#

    model = CropModel(
        input_model=run['input_model'],
        views_per_sample=run['ones_count'],
        image_size=run['image_size'],
        fusion_dropout=run['fusion_dropout'],
    )

    state_dict = torch.load(checkpoint_path, map_location='cpu')
    model.load_state_dict(state_dict, strict=False)
    model = model.to(config.device)
    model.eval()

    # -----------------------------------------------------------------------------#
    # DataLoader                                                                   #
    # -----------------------------------------------------------------------------#

    selection_vector = generate_24_vector(
        ones_count=run['ones_count'],
        distance_between_ones=run['distance_between_ones'],
        seed=run['selection_vector_seed'],
    )

    eval_dataset = CropDatasetLevelwise(
        input_model=run['input_model'],
        prediction_type=config.prediction_type,
        selection_vector=selection_vector,
        using_permutations=config.using_unique_permutations_for_eval,
        data_path=config.data_path,
        csv_file=f'{config.data_path}csv files/splits/{config.crop}_eval_split.csv',
        crop=config.crop,
        center_cropping=run['center_cropping'],
        transform=get_transforms_val(image_size=(run['image_size'], run['image_size']), mean=mean, std=std),
    )

    eval_dataloader = torch.utils.data.DataLoader(
        eval_dataset,
        batch_size=config.batch_size_eval,
        num_workers=config.num_workers,
        shuffle=False,
        pin_memory=True,
    )

    print('Val Length:', len(eval_dataset))

    # -----------------------------------------------------------------------------#
    # Eval                                                                         #
    # -----------------------------------------------------------------------------#

    print(f'\n{"-" * 30}[ GroMo Evaluation ]{"-" * 30}')

    MAE, RMSE, _ = evaluate(
        config=config,
        model=model,
        eval_dataloader=eval_dataloader,
    )

    print('\nMAE = {:.4f}, RMSE = {:.4f}'.format(MAE, RMSE))
