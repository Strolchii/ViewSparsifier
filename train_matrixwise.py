"""
ViewSparsifier matrix wise training (experimental cross level extension).

This variant is NOT part of the official GroMo 2025 submission. It explores using
all five height levels at once instead of a single one. Views are picked with a
binary selection matrix of shape 5 by 24 (rows are height levels, columns are the
24 rotation angles). One random circular rotation of the matrix is sampled per
instance during training and all rotations are averaged during evaluation
(see CropDataset).

Run it from the repository root:
    python train_matrixwise.py

How the per plant configuration works
=====================================
In the paper the matrix variant was only ablated on two combinations, Radish Age
Prediction and Wheat Leaf Count Estimation (Tables II and III). The two best
randomly generated matrices are listed in best_runs below and applied when
use_best_run is True. Both use frozen, precalculated DINOv2 Giant features.

Per plant best run summary (task, crop): selected views, matrix seed, minimum
views per height level, minimum column spacing.

    Days  radish : 5 views,  seed 46, 1 per level, spacing 2  (one view per height level)
    Leafs wheat  : 17 views, seed 11, 1 per level, spacing 1

Notes:
  * To keep the comparison fair, matrix runs use 75 epochs while the vector runs
    use 15. A matrix forward pass processes all five height levels at once, so it
    takes more epochs to reach a comparable number of forward passes.
  * Wheat Leaf with 17 views requires a column spacing of 1, because 17 distinct
    columns cannot be placed in 24 columns with a spacing of 2.
  * The remaining six combinations were not explored as matrices; only vector
    wise best runs exist for them (see train_vectorwise.py).
"""

import os
import sys

import math
import time
import torch
import shutil

import numpy as np

from torch.amp import GradScaler
from torch.utils.data import DataLoader
from dataclasses import dataclass
from timm.data import resolve_data_config
from transformers import get_constant_schedule_with_warmup, get_polynomial_decay_schedule_with_warmup, get_cosine_schedule_with_warmup

from ViewSparsifier.trainer import train
from ViewSparsifier.adamwc import AdamWC
from ViewSparsifier.model import CropModel
from ViewSparsifier.evaluate import evaluate
from ViewSparsifier.dataset import CropDataset
from ViewSparsifier.loss import MSE, CCC, MSECCC, CORR, RMSE, MAE
from ViewSparsifier.utils import generate_5x24_matrix, setup_system, Logger
from ViewSparsifier.transforms import get_transforms_train, get_transforms_val


@dataclass
class TrainingConfiguration:
    '''
    Describes configuration of the training process
    '''

    # Task and Crop Configuration
    prediction_type: str = 'Leafs'  # GroMo 2025 Task ('Days', 'Leafs')
    crop: str = 'wheat'             # Crop type ('mustard', 'okra', 'radish', 'wheat')

    # Model Parameters
    input_model: str = 'precalc/fb-dinov2-giant'    # Model identifier ('precalc/' prefix indicates that precalculated features are used)
    image_size: int = 518                           # Input image size (518 or 224; ignored if precalculated features are used)

    # Image Selection Parameters
    selection_matrix_seed: int = 11       # Seed for generating random selection matrix
    ones_count: int = 17                  # Number of selected images per forward pass
    min_ones_per_row: int = 1             # Min selected images per camera level (row-wise)
    distance_between_ones: int = 1        # Min spacing between selected angles (column-wise)

    # Optimizer Settings
    using_adamwc: bool = True             # Use Cautious AdamW (C-AdamW) optimizer
    decay_exclue_bias: bool = False       # Exclude bias terms from weight decay
    clip_grad: float = 100.0              # Gradient clipping (None or float)

    # Learning Rate Configuration
    lr_base: float = 5.0e-7               # Learning rate for base model (ignored if precalculated features are used)
    lr_fusion: float = 4.2e-5             # Learning rate for fusion layer
    lr_head: float = 7.5e-4               # Learning rate for head
    scheduler: str = 'cosine'             # LR scheduler ('polynomial', 'cosine', 'constant', None)
    warmup_epochs: int = 1                # Warmup epochs for LR scheduler
    lr_end: float = 1e-7                  # Final LR (used only in polynomial scheduler)

    # Training Hyperparameters
    seed: int = 11
    epochs: int = 75                      # Total training epochs (matrix runs use 75)
    batch_size: int = 32                  # Batch size for training
    mixed_precision: bool = True          # Use mixed precision training
    gradient_accumulation: int = 1        # Steps to accumulate gradients
    center_cropping: bool = True          # Enable center cropping (set False only for wheat)
    fusion_dropout: float = 0.0           # 0.0 or 0.1125 depending on task/crop combination

    # Evaluation Parameters
    batch_size_eval: int = 32                           # Batch size for evaluation
    eval_every_n_epoch: int = 1                         # Evaluation interval (in epochs)
    using_unique_permutations_for_eval: bool = True     # Evaluate with unique permutations of inputs

    # Loss
    loss: str = 'MSE'  # Loss function ('MSE', 'MAE', 'CCC', 'MSECCC', 'RMSE')

    # Paths and Checkpoints
    data_path: str = './data/'                              # Dataset path
    model_path: str = './results/Viewsparsifier_matrixwise' # Path to save model checkpoints
    checkpoint_start = None                                 # Starting checkpoint (if resuming training)

    # Hardware and Performance Settings
    gpu_ids: tuple = (0,1,2,3)                                      # GPUs for training
    num_workers: int = 0 if os.name == 'nt' else 4                  # DataLoader workers (0 for Windows)
    device: str = 'cuda' if torch.cuda.is_available() else 'cpu'    # Compute device

    # CuDNN Settings
    cudnn_benchmark: bool = True                    # Optimize CuDNN for fixed input size
    cudnn_deterministic: bool = False               # Make CuDNN deterministic (reproducibility)

    # Logging
    verbose: bool = True                            # Enable verbose logging


# -----------------------------------------------------------------------------#
# Best run table (experimental matrix wise configuration per task and crop)    #
# -----------------------------------------------------------------------------#
# Only Radish Age and Wheat Leaf were explored as matrices (paper Tables II, III).
# Set use_best_run to True to overwrite the relevant config fields for the
# (prediction_type, crop) selected above.
use_best_run = True

frozen_giant = dict(input_model='precalc/fb-dinov2-giant', image_size=224, epochs=75, fusion_dropout=0.0)

best_runs = {
    ('Days', 'radish'): dict(ones_count=5,  selection_matrix_seed=46, min_ones_per_row=1, distance_between_ones=2, center_cropping=True,  **frozen_giant),
    ('Leafs', 'wheat'): dict(ones_count=17, selection_matrix_seed=11, min_ones_per_row=1, distance_between_ones=1, center_cropping=False, **frozen_giant),
}

# -----------------------------------------------------------------------------#
# Train Config                                                                 #
# -----------------------------------------------------------------------------#

config = TrainingConfiguration()

if use_best_run:
    key = (config.prediction_type, config.crop)
    if key not in best_runs:
        raise KeyError(f'No matrix best run defined for {key}. Only ("Days", "radish") and ("Leafs", "wheat") exist. Set use_best_run = False to use the raw config.')
    for field_name, value in best_runs[key].items():
        setattr(config, field_name, value)
    print('Applied best run configuration for {}: {}'.format(key, best_runs[key]))

if 'precalc' not in config.input_model:
    input_model_config = resolve_data_config(model=config.input_model, use_test_size=True)
    mean = input_model_config['mean']
    std = input_model_config['std']
else:
    # No images; mean and std are not required, so dummy values are assigned
    mean = 0
    std = 0

if __name__ == '__main__':
    model_path = '{}/{}/{}/{}/{}/'.format(
        config.model_path,
        config.prediction_type,
        config.crop,
        config.input_model,
        time.strftime('%H%M%S') + f"-seed{config.seed}-mseed{config.selection_matrix_seed}"
    )

    if not os.path.exists(model_path):
        os.makedirs(model_path)
    shutil.copyfile(__file__, '{}/train.py'.format(model_path))

    # Redirect print to both console and log file
    sys.stdout = Logger(os.path.join(model_path, 'log.txt'))

    setup_system(
        seed=config.seed,
        cudnn_benchmark=config.cudnn_benchmark,
        cudnn_deterministic=config.cudnn_deterministic
    )

    # -----------------------------------------------------------------------------#
    # Model                                                                       #
    # -----------------------------------------------------------------------------#

    print('\nprediction_type: {}, crop: {}'.format(
        config.prediction_type,
        config.crop,
    ))

    print('input_model: {}'.format(
        config.input_model
    ))

    model = CropModel(
        input_model = config.input_model,
        views_per_sample = config.ones_count,
        image_size = config.image_size,
        fusion_dropout = config.fusion_dropout
    )

    # load pretrained Checkpoint
    if config.checkpoint_start is not None:
        print('Start from:', config.checkpoint_start)
        model_state_dict = torch.load(config.checkpoint_start)
        model.load_state_dict(model_state_dict, strict=False)

    print('GPUs available:', torch.cuda.device_count())

    # Data parallel
    if torch.cuda.device_count() > 1 and len(config.gpu_ids) > 1:
        model = torch.nn.DataParallel(model, device_ids=config.gpu_ids)

    # Model to device
    model = model.to(config.device)

    # -----------------------------------------------------------------------------#
    # DataLoader                                                                  #
    # -----------------------------------------------------------------------------#

    selection_matrix = generate_5x24_matrix(
        ones_count=config.ones_count,
        min_ones_per_row=config.min_ones_per_row,
        distance_between_ones=config.distance_between_ones,
        seed=config.selection_matrix_seed
        )

    # Save selection matrix
    np.save(os.path.join(model_path, 'selection_matrix.npy'), selection_matrix)

    # Train
    train_dataset = CropDataset(
        input_model=config.input_model,
        prediction_type=config.prediction_type,
        selection_matrix=selection_matrix,
        using_permutations=True,
        data_path=config.data_path,
        csv_file=f'{config.data_path}csv files/splits/{config.crop}_train_split.csv',
        crop=config.crop,
        center_cropping=config.center_cropping,
        transform=get_transforms_train(image_size=(config.image_size, config.image_size), mean=mean, std=std)
    )

    train_dataloader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        num_workers=config.num_workers,
        shuffle=True,
        pin_memory=True,
    )

    eval_dataset = CropDataset(
        input_model=config.input_model,
        prediction_type=config.prediction_type,
        selection_matrix=selection_matrix,
        using_permutations=config.using_unique_permutations_for_eval,
        data_path=config.data_path,
        csv_file=f'{config.data_path}csv files/splits/{config.crop}_eval_split.csv',
        crop=config.crop,
        center_cropping=config.center_cropping,
        transform=get_transforms_val(image_size=(config.image_size, config.image_size), mean=mean, std=std)
    )

    eval_dataloader = DataLoader(
        eval_dataset,
        batch_size=config.batch_size_eval,
        num_workers=config.num_workers,
        shuffle=False,
        pin_memory=True,
    )

    print('Train Length:', len(train_dataset))
    print('Val Length:', len(eval_dataset))

    # -----------------------------------------------------------------------------#
    # Loss                                                                        #
    # -----------------------------------------------------------------------------#

    if config.loss == 'MSE':
        loss_function = MSE()
    elif config.loss == 'MAE':
        loss_function = MAE()
    elif config.loss == 'CCC':
        loss_function = CCC()
    elif config.loss == 'MSECCC':
        loss_function = MSECCC()
    elif config.loss == 'CORR':
        loss_function = CORR()
    elif config.loss == 'RMSE':
        loss_function = RMSE()
    else:
        raise ReferenceError('Loss function does not exist.')

    if config.mixed_precision:
        scaler = GradScaler('cuda', init_scale=2. ** 10)
    else:
        scaler = None

    # -----------------------------------------------------------------------------#
    # optimizer                                                                    #
    # -----------------------------------------------------------------------------#
    named_params = list(model.named_parameters())

    base_params = [(n, p) for n, p in named_params if 'head_method' not in n and 'viewXfusion' not in n]
    fusion_params = [(n, p) for n, p in named_params if 'viewXfusion' in n]
    head_params = [(n, p) for n, p in named_params if 'head_method' in n]

    if config.decay_exclue_bias:
        no_decay = ['bias', 'LayerNorm.bias']
        params_for_AdamW = [
            {
                'params': [p for n, p in base_params if not any(nd in n for nd in no_decay)],
                'weight_decay': 0.01,
                'lr': config.lr_base
            },
            {
                'params': [p for n, p in base_params if any(nd in n for nd in no_decay)],
                'weight_decay': 0.0,
                'lr': config.lr_base
            },
            {
                'params': [p for n, p in fusion_params if not any(nd in n for nd in no_decay)],
                'weight_decay': 0.01,
                'lr': config.lr_fusion
            },
            {
                'params': [p for n, p in fusion_params if any(nd in n for nd in no_decay)],
                'weight_decay': 0.0,
                'lr': config.lr_fusion
            },
            {
                'params': [p for n, p in head_params if not any(nd in n for nd in no_decay)],
                'weight_decay': 0.01,
                'lr': config.lr_head
            },
            {
                'params': [p for n, p in head_params if any(nd in n for nd in no_decay)],
                'weight_decay': 0.0,
                'lr': config.lr_head
            },
        ]

    else:
        params_for_AdamW = [
            {
                'params': [p for n, p in base_params],
                'lr': config.lr_base
            },
            {
                'params': [p for n, p in fusion_params],
                'lr': config.lr_fusion
            },
            {
                'params': [p for n, p in head_params],
                'lr': config.lr_head
            },
        ]

    if config.using_adamwc:
        optimizer = AdamWC(params_for_AdamW)
    else:
        optimizer = torch.optim.AdamW(params_for_AdamW)

    # -----------------------------------------------------------------------------#
    # Scheduler                                                                   #
    # -----------------------------------------------------------------------------#

    train_steps = math.floor((len(train_dataloader) * config.epochs) / config.gradient_accumulation)
    warmup_steps = len(train_dataloader) * config.warmup_epochs

    if config.scheduler == 'polynomial':
        print('\nScheduler: polynomial - max LR: {} - end LR: {}'.format(config.lr_base, config.lr_end))
        scheduler = get_polynomial_decay_schedule_with_warmup(
            optimizer,
            num_training_steps=train_steps,
            lr_end=config.lr_end,
            power=1.5,
            num_warmup_steps=warmup_steps
        )

    elif config.scheduler == 'cosine':
        print('\nScheduler: cosine - max LR: {}'.format(config.lr_base))
        scheduler = get_cosine_schedule_with_warmup(
            optimizer,
            num_training_steps=train_steps,
            num_warmup_steps=warmup_steps
        )

    elif config.scheduler == 'constant':
        print('\nScheduler: constant - max LR: {}'.format(config.lr_base))
        scheduler = get_constant_schedule_with_warmup(
            optimizer,
            num_warmup_steps=warmup_steps
        )

    else:
        scheduler = None

    print('Warmup Epochs: {} - Warmup Steps: {}'.format(str(config.warmup_epochs).ljust(2), warmup_steps))
    print('Train Epochs:  {} - Train Steps:  {}'.format(config.epochs, train_steps))

    # -----------------------------------------------------------------------------#
    # Train                                                                        #
    # -----------------------------------------------------------------------------#

    print(f'\n{"-" * 30}[ GroMo Training ]{"-" * 30}')

    start_epoch = 0
    best_score = 0

    for epoch in range(1, config.epochs + 1):
        model.train()

        print('\n{}[Epoch: {}]{}'.format(30 * '-', epoch, 30 * '-'))

        train_loss = train(config,
            model,
            dataloader=train_dataloader,
            loss_function=loss_function,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
        )

        print('Epoch: {}, Train Loss = {:.3f}, Lr = {:.6f}'.format(epoch,
                                                                   train_loss,
                                                                   optimizer.param_groups[0]['lr']))

        # evaluate
        if (epoch % config.eval_every_n_epoch == 0 and epoch != 0) or epoch == config.epochs:
            model.eval()
            print('\n{}[{}]{}'.format(30 * '-', 'Evaluate', 30 * '-'))
            MAE, RMSE, _ = evaluate(
                config=config,
                model=model,
                eval_dataloader=eval_dataloader,
            )
            print('Epoch: {}, Eval MAE = {:.3f}, Eval RMSE = {:.3f}'.format(epoch, MAE, RMSE))
            if torch.cuda.device_count() > 1 and len(config.gpu_ids) > 1:
                torch.save(model.module.state_dict(), '{}/weights_e{}_mae-{:.4f}_rmse-{:.4f}.pth'.format(model_path, epoch, MAE, RMSE))
            else:
                torch.save(model.state_dict(), '{}/weights_e{}_mae-{:.4f}_rmse-{:.4f}.pth'.format(model_path, epoch, MAE, RMSE))

    if torch.cuda.device_count() > 1 and len(config.gpu_ids) > 1:
        torch.save(model.module.state_dict(), '{}/weights_end.pth'.format(model_path))
    else:
        torch.save(model.state_dict(), '{}/weights_end.pth'.format(model_path))
