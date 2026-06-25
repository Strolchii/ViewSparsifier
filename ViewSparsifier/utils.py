import os
import sys
import random
import errno
import time
import torch
import numpy as np

from datetime import timedelta


class AverageMeter:
    """
    Computes and stores the average and current value
    """

    def __init__(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val):
        self.val = val
        self.sum += val
        self.count += 1
        self.avg = self.sum / self.count


def setup_system(seed, cudnn_benchmark=True, cudnn_deterministic=True) -> None:
    '''
    Set seeds for for reproducible training
    '''
    # python
    random.seed(seed)
    
    # numpy
    np.random.seed(seed)
    
    # pytorch
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if torch.cuda.is_available():
        torch.backends.cudnn_benchmark_enabled = cudnn_benchmark
        torch.backends.cudnn.deterministic = cudnn_deterministic


def mkdir_if_missing(dir_path):
    try:
        os.makedirs(dir_path)
    except OSError as e:
        if e.errno != errno.EEXIST:
            raise


class Logger(object):
    def __init__(self, fpath=None):
        self.console = sys.stdout
        self.file = None
        if fpath is not None:
            mkdir_if_missing(os.path.dirname(fpath))
            self.file = open(fpath, 'w')

    def __del__(self):
        self.close()

    def __enter__(self):
        pass

    def __exit__(self, *args):
        self.close()

    def write(self, msg):
        self.console.write(msg)
        if self.file is not None:
            self.file.write(msg)

    def flush(self):
        self.console.flush()
        if self.file is not None:
            self.file.flush()
            os.fsync(self.file.fileno())

    def close(self):
        self.console.close()
        if self.file is not None:
            self.file.close()


def sec_to_min(seconds):
    
    seconds = int(seconds)
    minutes = seconds // 60
    seconds_remaining = seconds % 60
    
    if seconds_remaining < 10:
        seconds_remaining = '0{}'.format(seconds_remaining)
    
    return '{}:{}'.format(minutes, seconds_remaining)


def sec_to_time(seconds):
    return "{:0>8}".format(str(timedelta(seconds=int(seconds))))


def print_time_stats(t_train_start, t_epoch_start, epochs_remaining, steps_per_epoch):
    
    elapsed_time = time.time() - t_train_start
    speed_epoch = time.time() - t_epoch_start 
    speed_batch = speed_epoch / steps_per_epoch
    eta = speed_epoch * epochs_remaining
        
    print("Elapsed {}, {} time/epoch, {:.2f} s/batch, remaining {}".format(
                sec_to_time(elapsed_time), sec_to_time(speed_epoch), speed_batch, sec_to_time(eta)))


def generate_5x24_matrix(ones_count=36, min_ones_per_row=1, distance_between_ones=1, seed=42):
    """
    Returns a 5x24 NumPy array with:
    - Exactly `ones_count` ones
    - At least `min_ones_per_row` ones per row
    - All ones are at least `distance_between_ones` columns apart (regardless of row)
    - Uses provided `seed` for reproducibility
    """
    assert 1 <= min_ones_per_row <= 24, "min_ones_per_row must be between 1 and 24"
    assert 0 <= distance_between_ones <= 24, "distance_between_ones must be between 0 and 24"
    assert 0 <= ones_count <= 24*5, "ones_count must be between 0 and 24*5"
    assert ones_count >= 5 * min_ones_per_row, "Not enough ones to satisfy min per row"

    rng = random.Random(seed)

    matrix = np.zeros((5, 24), dtype=int)
    ones_positions = []

    def is_valid(col):
        return all(abs(col - c) >= distance_between_ones for _, c in ones_positions)

    # Step 1: Place at least `min_ones_per_row` in each row
    for row in range(5):
        candidates = [c for c in range(24) if matrix[row, c] == 0 and is_valid(c)]
        rng.shuffle(candidates)
        placed = 0
        for col in candidates:
            matrix[row, col] = 1
            ones_positions.append((row, col))
            placed += 1
            if placed >= min_ones_per_row:
                break

    # Step 2: Fill up to ones_count
    attempts = 0
    while len(ones_positions) < ones_count and attempts < 5000:
        row, col = rng.randint(0, 4), rng.randint(0, 23)
        if matrix[row, col] == 0 and is_valid(col):
            matrix[row, col] = 1
            ones_positions.append((row, col))
        attempts += 1

    if len(ones_positions) < ones_count:
        raise ValueError("Unable to place all ones with given distance constraint.")

    return matrix


def generate_24_vector(ones_count=36, distance_between_ones=1, seed=42):
    """
    Returns a 24 NumPy vector with:
    - Exactly `ones_count` ones
    - All ones are at least `distance_between_ones` apart
    - Uses provided `seed` for reproducibility
    """
    assert 0 <= distance_between_ones <= 24, "distance_between_ones must be between 0 and 24"
    assert 1 <= ones_count <= 24, "ones_count must be between 1 and 24"

    rng = random.Random(seed)

    vector = np.zeros(24, dtype=int)
    ones_positions = []

    def is_valid(pos):
        return all(abs(pos - existing) >= distance_between_ones + 1 for existing in ones_positions)

    attempts = 0
    while len(ones_positions) < ones_count and attempts < 10000:
        pos = rng.randint(0, 23)
        if vector[pos] == 0 and is_valid(pos):
            vector[pos] = 1
            ones_positions.append(pos)
        attempts += 1

    if len(ones_positions) < ones_count:
        raise ValueError("Unable to place all ones with given distance constraint.")

    return vector