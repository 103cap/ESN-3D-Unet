#训练中通过早停防止过拟合问题，在验证集上连续20轮iou没有提升就停止训练，并保存最佳模型参数到models文件夹下。
#模型训练过程中使用了AMP混合精度训练，可以加速训练过程并节省显存。
#模型dataset部分引入了数据增强方法，提高了模型的泛化能力。
#目前训练轮次控制在100epoch，没有出现明显的梯度消失和过拟合现象，训练过程比较稳定。
#当前模型相比baseline具有较高的dice系数和sensetivity指标。

import time
import os
import math
import argparse
from glob import glob
from collections import OrderedDict
import random
import warnings
from datetime import datetime
from typing import Optional
import numpy as np
from tqdm import tqdm
from torch.cuda.amp import autocast, GradScaler
from sklearn.model_selection import train_test_split
try:
    import joblib
except Exception:  # pragma: no cover
    from sklearn.externals import joblib

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Variable
import torch.optim as optim
from torch.optim import lr_scheduler
from torch.utils.data import DataLoader
import torch.backends.cudnn as cudnn
import torchvision
from torchvision import datasets, models, transforms

from dataset import Dataset

from metrics import dice_coef, batch_iou, mean_iou, iou_score
import losses
from utils import str2bool, count_params
import pandas as pd
import nestedunet
from torch.cuda.amp import autocast, GradScaler
from torch.optim.lr_scheduler import ReduceLROnPlateau  # <-- 新增：main 里 isinstance 用到了
from torch.nn.utils import clip_grad_norm_              # <-- 新增：train 里用到了

arch_names = list(nestedunet.__dict__.keys())
loss_names = list(losses.__dict__.keys())
loss_names.append('BCEWithLogitsLoss')

IMG_PATH = glob(r"..\..\data\processed\2D\trainImage\*")
MASK_PATH = glob(r"..\..\data\processed\2D\trainMask\*")

class AverageMeter:
    """计算并存储当前值与平均值"""
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0.0
        self.avg = 0.0
        self.sum = 0.0
        self.count = 0

    def update(self, val, n=1):
        v = float(val)
        n = int(n)
        self.val = v
        self.sum += v * n
        self.count += n
        self.avg = self.sum / max(1, self.count)
        
def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument('--name', default=None,
                        help='model name: (default: arch+timestamp)')
    parser.add_argument('--arch', '-a', metavar='ARCH', default='NestedUnet',
                        choices=arch_names,
                        help='model architecture: ' +
                            ' | '.join(arch_names) +
                            ' (default: NestedUNet)')
    parser.add_argument('--deepsupervision', default=False, type=str2bool)
    parser.add_argument('--dataset', default="jiu0Monkey",
                        help='dataset name')
    parser.add_argument('--input-channels', default=4, type=int,
                        help='input channels')
    parser.add_argument('--image-ext', default='png',
                        help='image file extension')
    parser.add_argument('--mask-ext', default='png',
                        help='mask file extension')
    parser.add_argument('--aug', default=False, type=str2bool)
    parser.add_argument('--amp', default=False, type=str2bool,
                        help='use torch.cuda.amp mixed precision')

    # Attention (CBAM)
    parser.add_argument('--use-cbam', default=False, type=str2bool,
                        help='enable CBAM attention in decoder blocks')
    parser.add_argument('--cbam-reduction', default=16, type=int,
                        help='CBAM channel reduction ratio (default: 16)')
    parser.add_argument('--cbam-kernel-size', default=7, type=int,
                        help='CBAM spatial kernel size (default: 7)')
    parser.add_argument('--loss', default='BCEDiceLoss',
                        choices=loss_names,
                        help='loss: ' +
                            ' | '.join(loss_names) +
                            ' (default: BCEDiceLoss)')
    parser.add_argument('--epochs', default=100, type=int, metavar='N',
                        help='number of total epochs to run')
    parser.add_argument('--early-stop', default=20, type=int,
                        metavar='N', help='early stopping (default: 20)')
    parser.add_argument('-b', '--batch-size', default=18, type=int,
                        metavar='N', help='mini-batch size (default: 16)')
    parser.add_argument('--optimizer', default='Adam',
                        choices=['Adam', 'SGD'],
                        help='loss: ' +
                            ' | '.join(['Adam', 'SGD']) +
                            ' (default: Adam)')
    parser.add_argument('--lr', '--learning-rate', default=3e-4, type=float,
                        metavar='LR', help='initial learning rate')
    parser.add_argument('--momentum', default=0.9, type=float,
                        help='momentum')
    parser.add_argument('--weight-decay', default=1e-4, type=float,
                        help='weight decay')
    parser.add_argument('--nesterov', default=False, type=str2bool,
                        help='nesterov')

    # DataLoader tuning
    parser.add_argument('--num-workers', default=4, type=int)
    parser.add_argument('--pin-memory', default=True, type=str2bool)
    # Windows 上 persistent_workers 偶发不稳定：默认关
    parser.add_argument('--persistent-workers', default=False if os.name == 'nt' else True, type=str2bool)
    parser.add_argument('--prefetch-factor', default=2, type=int)

    # ===== 新增：你 main()/train() 已经在用到的参数（否则会 AttributeError）=====
    parser.add_argument(
        "--save-metric",
        default="val_iou",
        type=str,
        choices=["val_loss", "val_iou", "val_dice"],
        help="保存 best 模型所依据的验证指标",
    )
    parser.add_argument(
        "--lr-scheduler",
        dest="lr_scheduler",
        default="none",
        type=str,
        choices=["none", "plateau", "cosine"],
        help="学习率调度策略：none/plateau/cosine",
    )
    parser.add_argument("--plateau-factor", dest="plateau_factor", default=0.5, type=float)
    parser.add_argument("--plateau-patience", dest="plateau_patience", default=5, type=int)
    parser.add_argument("--min-lr", dest="min_lr", default=1e-6, type=float)

    parser.add_argument("--grad-clip-norm", dest="grad_clip_norm", default=0.0, type=float)

    args = parser.parse_args()
    return args


def _metric_higher_is_better(metric_name: str) -> bool:
    return metric_name != "val_loss"


def _get_metric_value(log: dict, metric_name: str) -> float:
    if metric_name not in log:
        raise KeyError(f"save_metric='{metric_name}' 不在 val_log 中，现有 keys={list(log.keys())}")
    return float(log[metric_name])


def _create_lr_scheduler(args, optimizer):
    if args.lr_scheduler == "none":
        return None
    if args.lr_scheduler == "cosine":
        return lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=float(args.min_lr))
    if args.lr_scheduler == "plateau":
        mode = "max" if _metric_higher_is_better(args.save_metric) else "min"
        return ReduceLROnPlateau(
            optimizer,
            mode=mode,
            factor=float(args.plateau_factor),
            patience=int(args.plateau_patience),
            min_lr=float(args.min_lr),
            verbose=True,
        )
    raise ValueError(f"未知 lr_scheduler: {args.lr_scheduler}")


def train(args, train_loader, model, criterion, optimizer, scaler: Optional[GradScaler] = None):
    model.train()

    losses = AverageMeter()
    ious = AverageMeter()
    dices = AverageMeter()

    amp_enabled = bool(args.amp) and (scaler is not None)

    for _, (input, target) in tqdm(enumerate(train_loader), total=len(train_loader)):
        input = input.cuda(non_blocking=True)
        target = target.cuda(non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with autocast(enabled=amp_enabled):
            if args.deepsupervision:
                outputs = model(input)
                loss = sum(criterion(o, target) for o in outputs) / len(outputs)
                logits = outputs[-1]
            else:
                logits = model(input)
                loss = criterion(logits, target)

        with torch.no_grad():
            iou = iou_score(logits.float(), target)
            dice = dice_coef(logits.float(), target)

        if amp_enabled:
            scaler.scale(loss).backward()

            # AMP + 梯度裁剪：先 unscale
            if args.grad_clip_norm and float(args.grad_clip_norm) > 0:
                scaler.unscale_(optimizer)
                clip_grad_norm_(model.parameters(), max_norm=float(args.grad_clip_norm))

            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if args.grad_clip_norm and float(args.grad_clip_norm) > 0:
                clip_grad_norm_(model.parameters(), max_norm=float(args.grad_clip_norm))
            optimizer.step()

        losses.update(loss.item(), input.size(0))
        ious.update(iou, input.size(0))
        dices.update(dice, input.size(0))

    return OrderedDict(loss=losses.avg, iou=ious.avg, dice=dices.avg)


@torch.no_grad()
def validate(args, val_loader, model, criterion):
    model.eval()

    losses = AverageMeter()
    ious = AverageMeter()
    dices = AverageMeter()

    amp_enabled = bool(args.amp)

    for _, (input, target) in tqdm(enumerate(val_loader), total=len(val_loader)):
        input = input.cuda(non_blocking=True)
        target = target.cuda(non_blocking=True)

        with autocast(enabled=amp_enabled):
            if args.deepsupervision:
                outputs = model(input)
                loss = sum(criterion(o, target) for o in outputs) / len(outputs)
                logits = outputs[-1]
            else:
                logits = model(input)
                loss = criterion(logits, target)

        iou = iou_score(logits.float(), target)
        dice = dice_coef(logits.float(), target)

        losses.update(loss.item(), input.size(0))
        ious.update(iou, input.size(0))
        dices.update(dice, input.size(0))

    return OrderedDict(val_loss=losses.avg, val_iou=ious.avg, val_dice=dices.avg)


def main():
    args = parse_args()

    # --- 打印配置（你现在已经有这段就保留；没有就加上） ---
    print('Config -----')
    for k, v in vars(args).items():
        print(f'{k}: {v}')
    print('------------')

    # --- 准备保存目录 ---
    os.makedirs(f'models/{args.name}', exist_ok=True)

    # 保存 args.pkl（你原版已有这行就保留）
    joblib.dump(args, f'models/{args.name}/args.pkl')

    cudnn.benchmark = True

    # data split（你原版使用 IMG_PATH/MASK_PATH，这里继续沿用）
    img_paths = IMG_PATH
    mask_paths = MASK_PATH
    train_img_paths, val_img_paths, train_mask_paths, val_mask_paths = train_test_split(
        img_paths, mask_paths, test_size=0.2, random_state=41
    )

    # datasets
    train_dataset = Dataset(args, train_img_paths, train_mask_paths, args.aug)
    val_dataset = Dataset(args, val_img_paths, val_mask_paths)

    # loaders（对齐你新增的 dataloader 参数）
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=int(args.num_workers),
        pin_memory=bool(args.pin_memory),
        persistent_workers=bool(args.persistent_workers) if int(args.num_workers) > 0 else False,
        prefetch_factor=int(args.prefetch_factor) if int(args.num_workers) > 0 else None,
        drop_last=True
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=int(args.num_workers),
        pin_memory=bool(args.pin_memory),
        persistent_workers=bool(args.persistent_workers) if int(args.num_workers) > 0 else False,
        prefetch_factor=int(args.prefetch_factor) if int(args.num_workers) > 0 else None,
        drop_last=False
    )

    # model
    print(f"=> creating model {args.arch}")
    model = nestedunet.__dict__[args.arch](args).cuda()
    print(count_params(model))

    # criterion
    if args.loss == 'BCEWithLogitsLoss':
        criterion = nn.BCEWithLogitsLoss().cuda()
    else:
        criterion = losses.__dict__[args.loss]().cuda()

    # optimizer
    if args.optimizer == 'Adam':
        optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr)
    else:
        optimizer = optim.SGD(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=args.lr,
            momentum=args.momentum,
            weight_decay=args.weight_decay,
            nesterov=args.nesterov
        )

    # AMP / scheduler / EMA
    scaler = GradScaler(enabled=bool(args.amp))
    scheduler = _create_lr_scheduler(args, optimizer)
    # ema = EMA(model, decay=float(args.ema_decay)) if bool(args.ema) else None

    # logging
    log = pd.DataFrame(index=[], columns=['epoch', 'lr', 'loss', 'iou', 'dice', 'val_loss', 'val_iou', 'val_dice'])

    # best/early stop（用 save_metric 统一控制）
    best_score = float("-inf") if _metric_higher_is_better(args.save_metric) else float("+inf")
    trigger = 0

    for epoch in range(args.epochs):
        print(f'Epoch [{epoch}/{args.epochs}]')

        train_log = train(args, train_loader, model, criterion, optimizer, scaler=scaler)

        # validate（EMA 权重验证）
        # if ema is not None:
        #     ema.apply_shadow(model)
        #     val_log = validate(args, val_loader, model, criterion)
        #     ema.restore(model)
        # else:
        val_log = validate(args, val_loader, model, criterion)

        # scheduler step（验证后 step；plateau 用 save_metric）
        if scheduler is not None:
            if isinstance(scheduler, ReduceLROnPlateau):
                scheduler.step(_get_metric_value(val_log, args.save_metric))
            else:
                scheduler.step()

        lr_now = float(optimizer.param_groups[0]['lr'])

        print(
            'loss %.4f - iou %.4f - dice %.4f - val_loss %.4f - val_iou %.4f - val_dice %.4f'
            % (train_log['loss'], train_log['iou'], train_log['dice'],
               val_log['val_loss'], val_log['val_iou'], val_log['val_dice'])
        )

        tmp = pd.Series(
            [epoch, lr_now, train_log['loss'], train_log['iou'], train_log['dice'],
             val_log['val_loss'], val_log['val_iou'], val_log['val_dice']],
            index=['epoch', 'lr', 'loss', 'iou', 'dice', 'val_loss', 'val_iou', 'val_dice']
        )
        log = log.append(tmp, ignore_index=True)
        log.to_csv(f'models/{args.name}/log.csv', index=False)

        # best 逻辑（对齐 3dunet trainer：用一个 eval 指标决定 best）
        current = _get_metric_value(val_log, args.save_metric)
        is_better = (current > best_score) if _metric_higher_is_better(args.save_metric) else (current < best_score)

        trigger += 1
        if is_better:
            best_score = current
            trigger = 0

            # 保存 best：若启用 EMA，则保存 EMA 权重
            # if ema is not None:
            #     ema.apply_shadow(model)
            #     torch.save(model.state_dict(), f'models/{args.name}/model.pth')
            #     ema.restore(model)
            # else:
            torch.save(model.state_dict(), f'models/{args.name}/model.pth')

            print("=> saved best model")

        # early stop
        if args.early_stop is not None and trigger >= int(args.early_stop):
            print("=> early stopping")
            break

        # lr stop（可选，借鉴 3dunet should_stop 思路）
        if lr_now < float(args.min_lr):
            print("=> lr below min_lr, stopping")
            break

        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
