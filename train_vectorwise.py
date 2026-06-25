"""
ViewSparsifier vector wise training (GroMo 2025 challenge setting).

This is the script that produced our winning submissions. Each height level is
treated as an independent sample (see CropDatasetLevelwise) and only the 24 views
of a single height level are used per prediction, as required by the challenge
rules. A binary selection vector of length 24 picks a subset of those views, and
during training one random circular rotation of that vector is sampled per
instance. During evaluation all 24 rotations are averaged.

Run it from the repository root:
    python train_vectorwise.py

How the per plant configuration works
=====================================
The model architecture is identical for all eight crop and task combinations.
Only a handful of values change per combination. They are collected in the
best_runs table below and, when use_best_run is True, copied into the config
before training. The values were verified to reproduce exactly the selection
vectors of our winning runs (sub-3 in old/submit, the model marked with a dagger
in the paper: trained on train plus validation, early stopping after 4 epochs).

Per plant best run summary (task, crop): views, vector seed, fusion dropout,
center cropping, feature encoder.

    Days  mustard : 10 views, seed 47, dropout 0.1125, crop yes, frozen DINOv2 Giant
    Days  okra    : 10 views, seed 48, dropout 0.0,    crop yes, frozen DINOv2 Giant
    Days  radish  :  6 views, seed 45, dropout 0.1125, crop yes, frozen DINOv2 Giant
    Days  wheat   : 10 views, seed 47, dropout 0.0,    crop no,  trainable DINOv2 Base (518)
    Leafs mustard : 10 views, seed 47, dropout 0.0,    crop yes, trainable DINOv2 Base (518)
    Leafs okra    : 10 views, seed 47, dropout 0.1125, crop yes, frozen DINOv2 Giant
    Leafs radish  : 11 views, seed 46, dropout 0.0,    crop yes, frozen DINOv2 Giant
    Leafs wheat   : 11 views, seed 46, dropout 0.1125, crop no,  frozen DINOv2 Giant

Notes on the recurring choices:
  * distance_between_ones is 1 for every combination, so two selected views are
    never directly adjacent (a minimum spacing of 30 degrees).
  * center cropping removes the static border regions and is enabled for every
    crop except wheat, whose thin stalks would be cut off.
  * Wheat Days and Mustard Leafs are the only two combinations where the vision
    transformer is trained (DINOv2 Base at 518 pixels, base learning rate 1e-5,
    4 epochs). For these two the saved checkpoint also contains the backbone,
    which is why weights/Days/wheat.pth and weights/Leafs/mustard.pth are large.
  * All other combinations use frozen, precalculated DINOv2 Giant features at
    224 pixels (input_model prefixed with precalc/) and train for 15 epochs.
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
from ViewSparsifier.dataset import CropDatasetLevelwise
from ViewSparsifier.loss import MSE, CCC, MSECCC, CORR, RMSE, MAE
from ViewSparsifier.utils import generate_24_vector, setup_system, Logger
from ViewSparsifier.transforms import get_transforms_train, get_transforms_val


@dataclass
class TrainingConfiguration:
    '''
    Describes configuration of the training process
    '''

    # Task and Crop Configuration
    prediction_type: str = 'Days'   # GroMo 2025 Task ('Days', 'Leafs')
    crop: str = 'radish'            # Crop type ('mustard', 'okra', 'radish', 'wheat')

    # Model Parameters
    input_model: str = 'precalc/fb-dinov2-giant'    # Model identifier ('precalc/' prefix indicates that precalculated features are used)
    image_size: int = 518                           # Input image size (518 or 224; ignored if precalculated features are used)

    # Image Selection Parameters
    selection_vector_seed: int = 46       # Seed for generating random selection vector
    ones_count: int = 11                  # Number of selected images per forward pass
    distance_between_ones: int = 1        # Min spacing between selected angles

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
    epochs: int = 15                      # Total training epochs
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
    model_path: str = './results/Viewsparsifier_vectorwise' # Path to save model checkpoints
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
# Best run table (winning vector wise configuration per task and crop)         #
# -----------------------------------------------------------------------------#
# Set use_best_run to True to overwrite the relevant config fields with the
# exact values of our winning run for the (prediction_type, crop) selected
# above. Set it to False to train with the raw TrainingConfiguration values.
use_best_run = True

frozen_giant = dict(input_model='precalc/fb-dinov2-giant', image_size=224, epochs=15, lr_base=5.0e-7)
trained_base = dict(input_model='timm/vit_base_patch14_dinov2.lvd142m', image_size=518, epochs=4, lr_base=1.0e-5)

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

# -----------------------------------------------------------------------------#
# Train Config                                                                 #
# -----------------------------------------------------------------------------#

config = TrainingConfiguration()

if use_best_run:
    key = (config.prediction_type, config.crop)
    if key not in best_runs:
        raise KeyError(f'No best run defined for {key}. Set use_best_run = False to use the raw config.')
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
        time.strftime('%H%M%S') + f"-seed{config.seed}-vseed{config.selection_vector_seed}"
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

    selection_vector = generate_24_vector(
        ones_count=config.ones_count,
        distance_between_ones=config.distance_between_ones,
        seed=config.selection_vector_seed
        )

    # Save selection vector
    np.save(os.path.join(model_path, 'selection_vector.npy'), selection_vector)

    # Train
    train_dataset = CropDatasetLevelwise(
        input_model=config.input_model,
        prediction_type=config.prediction_type,
        selection_vector=selection_vector,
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

    eval_dataset = CropDatasetLevelwise(
        input_model=config.input_model,
        prediction_type=config.prediction_type,
        selection_vector=selection_vector,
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
