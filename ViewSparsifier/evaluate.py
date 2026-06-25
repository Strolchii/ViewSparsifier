import time
import torch

from tqdm import tqdm
from torch.amp import autocast
from .utils import AverageMeter


def evaluate(config, model, eval_dataloader, weight=None):
    with torch.no_grad():
        preds, labels = predict(config, model, eval_dataloader, weight=weight)
        mae = torch.mean(torch.abs(preds - labels))
        rmse = torch.sqrt(torch.mean((preds-labels)**2))

    return mae.cpu().numpy(), rmse.cpu().numpy(), preds


def predict(train_config, model, dataloader, weight=None):
    model.eval()
    mae = AverageMeter()
    rmse = AverageMeter()

    # wait before starting progress bar
    time.sleep(0.1)

    if train_config.verbose:
        bar = tqdm(dataloader, total=len(dataloader))
    else:
        bar = dataloader

    # Initialize aggregated predictions:
    weight_factor  = 1 / dataloader.dataset.len_of_perm_indices()
    num_uninque_instances = int( len(dataloader.dataset) * weight_factor )
    aggregated_preds = torch.zeros(num_uninque_instances, device=train_config.device)
    labels = torch.tensor(dataloader.dataset.get_all_labels(), dtype=torch.float32)
    labels = labels.to(train_config.device)

    with torch.no_grad():
        for img, label_id, identifier in bar:
            with autocast(device_type=train_config.device):
                # data (batches) to device   
                img = img.to(train_config.device)
                label_id = label_id.to(train_config.device)
                identifier = identifier.to(train_config.device)
                # Forward pass
                pred = model(img).squeeze()
                # Denormalization
                pred = pred
                # Accumulate predictions per instance using index_add_
                aggregated_preds.index_add_(0, identifier, (weight_factor * pred).float())

            # Calculating MAE and RMSE (only for loading bar)
            mae.update(torch.mean(torch.abs(pred-label_id)))
            rmse.update(torch.sqrt(torch.mean((pred-label_id)**2)))
            bar.set_postfix(ordered_dict={'MAE': f'{mae.avg:.4f}', 'RMSE': f'{rmse.avg:.4f}'})

    if train_config.verbose:
        bar.close()

    return aggregated_preds, labels