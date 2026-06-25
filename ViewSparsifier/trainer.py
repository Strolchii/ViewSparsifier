import time
import torch

import torch.nn.functional as F

from tqdm import tqdm
from torch.amp import autocast
from .utils import AverageMeter


def train(train_config, model, dataloader, loss_function, optimizer, scheduler=None, scaler=None):
    model.train()
    losses = AverageMeter()
    mae = AverageMeter()
    rmse = AverageMeter()

    # wait before starting progress bar
    time.sleep(0.1)    
    optimizer.zero_grad(set_to_none=True)
    step = 1
    
    if train_config.verbose:
        bar = tqdm(dataloader, total=len(dataloader))
    else:
        bar = dataloader

    # for loop over one epoch
    for img, label_id, _ in bar:
        if scaler:
            with autocast(device_type=train_config.device):
                # data (batches) to device   
                img = img.to(train_config.device)
                label_id = label_id.to(train_config.device) 
                # Forward pass
                pred = model(img).squeeze()
                loss = loss_function(pred, label_id)
                losses.update(loss.item())

            # Calculating RMSE and MAE
            mae_value = torch.mean(torch.abs(pred-label_id))
            mae.update(mae_value)
            rmse_value = torch.sqrt(torch.mean((pred-label_id)**2))
            rmse.update(rmse_value)
            # Calculate gradient using backward pass
            scaler.scale(loss).backward()
            
            if train_config.clip_grad:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_value_(model.parameters(), train_config.clip_grad) 
            
            if step % train_config.gradient_accumulation == 0:
                # Update model parameters (weights)
                scaler.step(optimizer)
                scaler.update()
                # Zero gradients for next step
                optimizer.zero_grad()
                # Scheduler
                if train_config.scheduler in ["polynomial", "cosine", "constant"]:
                    scheduler.step()
   
        else:
            # data (batches) to device   
            img = img.to(train_config.device)
            label_id = label_id.to(train_config.device)
            # Forward pass
            pred = model(img).squeeze()
            loss = loss_function(pred, label_id)
            losses.update(loss.item())

            # Calculating RMSE and MAE
            mae_value = torch.mean(torch.abs(pred-label_id))
            mae.update(mae_value)
            rmse_value = torch.sqrt(torch.mean((pred-label_id)**2))
            rmse.update(rmse_value)
            # Calculate gradient using backward pass
            loss.backward()
                       
            if train_config.clip_grad:
                torch.nn.utils.clip_grad_value_(model.parameters(), train_config.clip_grad)        
                        
            if step % train_config.gradient_accumulation == 0:
                # Update model parameters (weights)
                optimizer.step()
                # Zero gradients for next step
                optimizer.zero_grad()
                # Scheduler
                if train_config.scheduler in ["polynomial", "cosine", "constant"]:
                    scheduler.step()

        if train_config.verbose:
            monitor = {"loss": "{:.4f}".format(loss.item()),
                       "loss_avg": "{:.4f}".format(losses.avg),
                       "MAE": "{:.4f}".format(mae_value.detach().cpu().numpy()),
                       "MAE_avg": "{:.4f}".format(mae.avg),
                       "RMSE": "{:.4f}".format(rmse_value.detach().cpu().numpy()),
                       "RMSE_avg": "{:.4f}".format(rmse.avg),
                       "lr": "{:.6f}".format(optimizer.param_groups[0]['lr']),
            }
            bar.set_postfix(ordered_dict=monitor)
        
        step += 1

    if train_config.verbose:
        bar.close()

    return losses.avg

