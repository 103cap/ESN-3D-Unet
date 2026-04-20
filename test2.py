# -*- coding: utf-8 -*-

import time
import os
import math
import argparse
from glob import glob
from collections import OrderedDict
import random
import warnings
from datetime import datetime

import numpy as np
from tqdm import tqdm

from sklearn.model_selection import train_test_split
#from skimage.io import imread, imsave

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

import nestedunet
from metrics import dice_coef, batch_iou, mean_iou, iou_score ,ppv,sensitivity
import losses
from utils import str2bool, count_params
try:
    import joblib
except Exception:  # pragma: no cover
    from sklearn.externals import joblib
#from hausdorff import hausdorff_distance
import imageio
#import ttach as tta
import SimpleITK as sitk

IMG_PATH = glob(r"..\..\data\processed\2D\testImage\*")
MASK_PATH = glob(r"..\..\data\processed\2D\testMask\*")#Mask是标签

# 先执行GetPicture 再执行 Calculate
MODE = 'GetPicture' #'Calculate'

wt_dices = []
tc_dices = []
et_dices = []
wt_sensitivities = []
tc_sensitivities = []
et_sensitivities = []
wt_ppvs = []
tc_ppvs = []
et_ppvs = []
wt_Hausdorf = []
tc_Hausdorf = []
et_Hausdorf = []

def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument('--name', default='jiu0Monkey_NestedUnet_woDS',
                        help='model name')
    parser.add_argument('--mode', default=MODE,
                        help='')

    # ===== 新增：按通道阈值（默认不改变你当前行为）=====
    parser.add_argument('--wt-thr', default=0.5, type=float, help='WT threshold')
    parser.add_argument('--tc-thr', default=0.5, type=float, help='TC threshold')
    parser.add_argument('--et-thr', default=0.34, type=float, help='ET threshold')

    # ===== 新增：TTA（翻转集成）=====
    parser.add_argument('--tta', default=False, type=str2bool, help='use simple flip TTA')

    # ===== 新增：ET 后处理（3D 连通域）=====
    parser.add_argument('--et-post', default='none', choices=['none', 'lcc', 'minsize'],
                        help='ET postprocess: none | lcc (keep largest CC) | minsize (remove small CC)')
    parser.add_argument('--et-min-size', default=30, type=int,
                        help='min component size (voxels) for et-post=minsize')

    parser.add_argument('--model-dir', default='models', type=str,
                        help='模型目录根路径（包含 <name>/args.pkl 和 <name>/model.pth）')

    parser.add_argument('--batch-size', default=-1, type=int, help='override batch size for testing; -1 means use args.pkl')
    return parser.parse_args()

# =========================
# 新增：TTA / 阈值 / 后处理工具函数
# =========================
def tta_predict_logits(model, x: torch.Tensor) -> torch.Tensor:
    """Simple flip TTA for segmentation. Return averaged logits.
    x: [N,C,H,W]
    """
    logits0 = model(x)

    # left-right flip (W dim)
    x1 = torch.flip(x, dims=[3])
    logits1 = torch.flip(model(x1), dims=[3])

    # up-down flip (H dim)
    x2 = torch.flip(x, dims=[2])
    logits2 = torch.flip(model(x2), dims=[2])

    return (logits0 + logits1 + logits2) / 3.0

def accumulate_slice_masks(OneWT, OneTC, OneET, patch_pos: int, prob3: np.ndarray, thr3):
    """Write one slice (patch_pos) into 3D volumes.
    prob3: [3,H,W] probabilities in numpy
    thr3: (wt_thr, tc_thr, et_thr)
    """
    wt_thr, tc_thr, et_thr = thr3
    OneWT[patch_pos, :, :] = (prob3[0] > wt_thr).astype(np.uint8)
    OneTC[patch_pos, :, :] = (prob3[1] > tc_thr).astype(np.uint8)
    OneET[patch_pos, :, :] = (prob3[2] > et_thr).astype(np.uint8)

def et_postprocess_3d(et_mask_3d: np.ndarray, mode: str = 'none', min_size: int = 30) -> np.ndarray:
    """Postprocess ET prediction in 3D using SimpleITK connected components.
    et_mask_3d: [D,H,W] uint8 {0,1}
    """
    if mode == 'none':
        return et_mask_3d

    img = sitk.GetImageFromArray(et_mask_3d.astype(np.uint8), isVector=False)
    cc = sitk.ConnectedComponent(img)

    if mode == 'lcc':
        # keep largest connected component
        relabel = sitk.RelabelComponent(cc, sortByObjectSize=True)
        out = sitk.BinaryThreshold(relabel, lowerThreshold=1, upperThreshold=1, insideValue=1, outsideValue=0)
        return sitk.GetArrayFromImage(out).astype(np.uint8)

    if mode == 'minsize':
        # remove components smaller than min_size voxels
        relabel = sitk.RelabelComponent(cc, sortByObjectSize=True, minimumObjectSize=int(min_size))
        out = sitk.BinaryThreshold(relabel, lowerThreshold=1, upperThreshold=2**31-1, insideValue=1, outsideValue=0)
        return sitk.GetArrayFromImage(out).astype(np.uint8)

    return et_mask_3d

def hausdorff_distance(lT,lP):
    labelPred=sitk.GetImageFromArray(lP, isVector=False)
    labelTrue=sitk.GetImageFromArray(lT, isVector=False)
    hausdorffcomputer=sitk.HausdorffDistanceImageFilter()
    hausdorffcomputer.Execute(labelTrue>0.5,labelPred>0.5)
    return hausdorffcomputer.GetAverageHausdorffDistance()#hausdorffcomputer.GetHausdorffDistance()

def CalculateWTTCET(wtpbregion,wtmaskregion,tcpbregion,tcmaskregion,etpbregion,etmaskregion):
    #开始计算WT
    dice = dice_coef(wtpbregion,wtmaskregion)
    wt_dices.append(dice)
    ppv_n = ppv(wtpbregion, wtmaskregion)
    wt_ppvs.append(ppv_n)
    Hausdorff = hausdorff_distance(wtmaskregion, wtpbregion)
    wt_Hausdorf.append(Hausdorff)
    sensitivity_n = sensitivity(wtpbregion, wtmaskregion)
    wt_sensitivities.append(sensitivity_n)
    # 开始计算TC
    dice = dice_coef(tcpbregion, tcmaskregion)
    tc_dices.append(dice)
    ppv_n = ppv(tcpbregion, tcmaskregion)
    tc_ppvs.append(ppv_n)
    Hausdorff = hausdorff_distance(tcmaskregion, tcpbregion)
    tc_Hausdorf.append(Hausdorff)
    sensitivity_n = sensitivity(tcpbregion, tcmaskregion)
    tc_sensitivities.append(sensitivity_n)
    # 开始计算ET
    dice = dice_coef(etpbregion, etmaskregion)
    et_dices.append(dice)
    ppv_n = ppv(etpbregion, etmaskregion)
    et_ppvs.append(ppv_n)
    Hausdorff = hausdorff_distance(etmaskregion, etpbregion)
    et_Hausdorf.append(Hausdorff)
    sensitivity_n = sensitivity(etpbregion, etmaskregion)
    et_sensitivities.append(sensitivity_n)

def GetPatchPosition(PatchPath):
    npName = os.path.basename(PatchPath)
    firstName = npName
    overNum = npName.find(".npy")
    npName = npName[0:overNum]
    PeopleName = npName
    overNum = npName.find("_")
    while(overNum != -1):
        npName = npName[overNum+1:len(npName)]
        overNum = npName.find("_")
    overNum = firstName.find("_"+npName+".npy")
    PeopleName = PeopleName[0:overNum]
    return int(npName),PeopleName

def main():
    val_args = parse_args()

    # 统一确定模型根目录，并兼容旧目录 models_nestednet_2
    model_dir = val_args.model_dir
    if model_dir == 'models':
        if (not os.path.exists(os.path.join('models', val_args.name))) and os.path.exists(os.path.join('models_nestednet_2', val_args.name)):
            model_dir = 'models_nestednet_2'

    # 1) 读取训练配置
    args_pkl_path = os.path.join(model_dir, val_args.name, 'args.pkl')
    args = joblib.load(args_pkl_path)

    # 新增：测试时可覆盖 batch_size，保证不同实验可比
    if int(val_args.batch_size) > 0:
        args.batch_size = int(val_args.batch_size)

    # 2) 创建模型并加载权重（只做一次）
    print("=> creating model %s" % args.arch)
    model = nestedunet.__dict__[args.arch](args).cuda()
    model_pth_path = os.path.join(model_dir, args.name, 'model.pth')
    model.load_state_dict(torch.load(model_pth_path, map_location='cuda'))
    model.eval()

    # Data loading code
    val_img_paths = IMG_PATH
    val_mask_paths = MASK_PATH

    val_dataset = Dataset(args, val_img_paths, val_mask_paths)
    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        pin_memory=True,
        drop_last=False
    )

    savedir = os.path.join('output4', args.name)
    os.makedirs(savedir, exist_ok=True)

    with warnings.catch_warnings():
        warnings.simplefilter('ignore')

        with torch.no_grad():
            startFlag = 1
            for mynum, (input, target) in tqdm(enumerate(val_loader), total=len(val_loader)):
                input = input.cuda()

                # 支持 TTA：输出 logits -> sigmoid 概率
                if val_args.tta:
                    logits = tta_predict_logits(model, input)
                else:
                    logits = model(input)

                output = torch.sigmoid(logits).cpu().numpy()  # [N,3,H,W]
                target = target.cpu().numpy()

                img_paths = val_img_paths[args.batch_size * mynum:args.batch_size * (mynum + 1)]
                thr3 = (val_args.wt_thr, val_args.tc_thr, val_args.et_thr)

                for i in range(output.shape[0]):
                    if (startFlag == 1):
                        startFlag = 0
                        PatchPosition, NameNow = GetPatchPosition(img_paths[i])
                        LastName = NameNow

                        OnePeople = np.zeros([155, 160, 160], dtype=np.uint8)
                        OneMask = np.zeros([155, 160, 160], dtype=np.uint8)
                        OneWT = np.zeros([155, 160, 160], dtype=np.uint8)
                        OneTC = np.zeros([155, 160, 160], dtype=np.uint8)
                        OneET = np.zeros([155, 160, 160], dtype=np.uint8)

                        OneWTMask = np.zeros([155, 160, 160], dtype=np.uint8)
                        OneTCMask = np.zeros([155, 160, 160], dtype=np.uint8)
                        OneETMask = np.zeros([155, 160, 160], dtype=np.uint8)

                        accumulate_slice_masks(OneWT, OneTC, OneET, PatchPosition, output[i], thr3)

                        OneWTMask[PatchPosition, :, :] = target[i, 0, :, :]
                        OneTCMask[PatchPosition, :, :] = target[i, 1, :, :]
                        OneETMask[PatchPosition, :, :] = target[i, 2, :, :]

                    PatchPosition, NameNow = GetPatchPosition(img_paths[i])

                    if (NameNow != LastName):
                        # ET 3D 后处理
                        OneET = et_postprocess_3d(OneET, mode=val_args.et_post, min_size=val_args.et_min_size)

                        CalculateWTTCET(OneWT, OneWTMask, OneTC, OneTCMask, OneET, OneETMask)

                        # 保存 NII（原逻辑不变）
                        for idz in range(OneWT.shape[0]):
                            for idx in range(OneWT.shape[1]):
                                for idy in range(OneWT.shape[2]):
                                    if (OneWT[idz, idx, idy] == 1):
                                        OnePeople[idz, idx, idy] = 2
                                    if (OneTC[idz, idx, idy] == 1):
                                        OnePeople[idz, idx, idy] = 1
                                    if (OneET[idz, idx, idy] == 1):
                                        OnePeople[idz, idx, idy] = 4
                        SavePeoPle = np.zeros([155, 240, 240], dtype=np.uint8)
                        SavePeoPle[:, 40:200, 40:200] = OnePeople[:, :, :]
                        saveout = sitk.GetImageFromArray(SavePeoPle)
                        sitk.WriteImage(saveout, os.path.join(savedir, LastName + ".nii.gz"))

                        LastName = NameNow

                        # reset buffers
                        OnePeople = np.zeros([155, 160, 160], dtype=np.uint8)
                        OneMask = np.zeros([155, 160, 160], dtype=np.uint8)
                        OneWT = np.zeros([155, 160, 160], dtype=np.uint8)
                        OneTC = np.zeros([155, 160, 160], dtype=np.uint8)
                        OneET = np.zeros([155, 160, 160], dtype=np.uint8)

                        OneWTMask = np.zeros([155, 160, 160], dtype=np.uint8)
                        OneTCMask = np.zeros([155, 160, 160], dtype=np.uint8)
                        OneETMask = np.zeros([155, 160, 160], dtype=np.uint8)

                        accumulate_slice_masks(OneWT, OneTC, OneET, PatchPosition, output[i], thr3)

                        OneWTMask[PatchPosition, :, :] = target[i, 0, :, :]
                        OneTCMask[PatchPosition, :, :] = target[i, 1, :, :]
                        OneETMask[PatchPosition, :, :] = target[i, 2, :, :]

                    if (NameNow == LastName):
                        accumulate_slice_masks(OneWT, OneTC, OneET, PatchPosition, output[i], thr3)

                        OneWTMask[PatchPosition, :, :] = target[i, 0, :, :]
                        OneTCMask[PatchPosition, :, :] = target[i, 1, :, :]
                        OneETMask[PatchPosition, :, :] = target[i, 2, :, :]

                    if mynum == len(val_loader) - 1:
                        OneET = et_postprocess_3d(OneET, mode=val_args.et_post, min_size=val_args.et_min_size)
                        CalculateWTTCET(OneWT, OneWTMask, OneTC, OneTCMask, OneET, OneETMask)

                        for idz in range(OneWT.shape[0]):
                            for idx in range(OneWT.shape[1]):
                                for idy in range(OneWT.shape[2]):
                                    if (OneWT[idz, idx, idy] == 1):
                                        OnePeople[idz, idx, idy] = 2
                                    if (OneTC[idz, idx, idy] == 1):
                                        OnePeople[idz, idx, idy] = 1
                                    if (OneET[idz, idx, idy] == 1):
                                        OnePeople[idz, idx, idy] = 4
                        SavePeoPle = np.zeros([155, 240, 240], dtype=np.uint8)
                        SavePeoPle[:, 40:200, 40:200] = OnePeople[:, :, :]
                        saveout = sitk.GetImageFromArray(SavePeoPle)
                        sitk.WriteImage(saveout, os.path.join(savedir, LastName + ".nii.gz"))

            torch.cuda.empty_cache()

    print('WT Dice: %.4f' % np.mean(wt_dices))
    print('TC Dice: %.4f' % np.mean(tc_dices))
    print('ET Dice: %.4f' % np.mean(et_dices))
    print("=============")
    print('WT PPV: %.4f' % np.mean(wt_ppvs))
    print('TC PPV: %.4f' % np.mean(tc_ppvs))
    print('ET PPV: %.4f' % np.mean(et_ppvs))
    print("=============")
    print('WT sensitivity: %.4f' % np.mean(wt_sensitivities))
    print('TC sensitivity: %.4f' % np.mean(tc_sensitivities))
    print('ET sensitivity: %.4f' % np.mean(et_sensitivities))
    print("=============")
    print('WT Hausdorff: %.4f' % np.mean(wt_Hausdorf))
    print('TC Hausdorff: %.4f' % np.mean(tc_Hausdorf))
    print('ET Hausdorff: %.4f' % np.mean(et_Hausdorf))
    print("=============")

if __name__ == '__main__':
    main( )
