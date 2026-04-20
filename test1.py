# -*- coding: utf-8 -*-

import os
import argparse
import warnings
from glob import glob

import numpy as np
from tqdm import tqdm

import torch

from dataset import Dataset
import nestedunet
from metrics import dice_coef, ppv, sensitivity
from utils import str2bool

try:
    import joblib
except Exception:  # pragma: no cover
    from sklearn.externals import joblib

import imageio

# 可选：TTA（不强制依赖）
try:
    import ttach as tta  # type: ignore
    _HAS_TTA = True
except Exception:  # pragma: no cover
    tta = None
    _HAS_TTA = False

# 可选：Hausdorff（用 SimpleITK，避免外部 hausdorff.py 依赖）
try:
    import SimpleITK as sitk  # type: ignore
    _HAS_SITK = True
except Exception:  # pragma: no cover
    sitk = None
    _HAS_SITK = False


# Data loading code
IMG_PATH = glob(r"..\..\data\processed\2D\testImage\*")
MASK_PATH = glob(r"..\..\data\processed\2D\testMask\*")

# 先执行 GetPicture 再执行 Calculate
MODE = "GetPicture"  # "GetPicture" or "Calculate"


def hausdorff_distance_avg(mask_true: np.ndarray, mask_pred: np.ndarray) -> float:
    """
    Average Hausdorff distance (SimpleITK).
    mask_true/mask_pred: 2D {0,1} numpy
    """
    if not _HAS_SITK:
        # 没装 SimpleITK 时，不阻断可视化；Calculate 模式下会给出 NaN
        return float("nan")

    label_pred = sitk.GetImageFromArray(mask_pred.astype(np.uint8), isVector=False)
    label_true = sitk.GetImageFromArray(mask_true.astype(np.uint8), isVector=False)
    f = sitk.HausdorffDistanceImageFilter()
    f.Execute(label_true > 0.5, label_pred > 0.5)
    return float(f.GetAverageHausdorffDistance())


def colorize_wt_tc_et(wt: np.ndarray, tc: np.ndarray, et: np.ndarray) -> np.ndarray:
    """
    将 WT/TC/ET 三张二值 mask 渲染成 RGB 图（与 test2 的三通道定义一致）
    颜色约定：
      WT -> 绿色 (0,128,0)
      TC -> 红色 (255,0,0)
      ET -> 黄色 (255,255,0)
    叠加优先级：ET 覆盖 TC 覆盖 WT（与原 test1 的 if 顺序一致）
    """
    h, w = wt.shape
    rgb = np.zeros((h, w, 3), dtype=np.uint8)

    wt = wt.astype(bool)
    tc = tc.astype(bool)
    et = et.astype(bool)

    # WT: green
    rgb[wt] = (0, 128, 0)
    # TC: red (override WT)
    rgb[tc] = (255, 0, 0)
    # ET: yellow (override TC/WT)
    rgb[et] = (255, 255, 0)
    return rgb


def decode_png_to_masks(rgb: np.ndarray):
    """
    从保存的 RGB png 解码 WT/TC/ET（与 colorize_wt_tc_et 相匹配）
    """
    # WT：任意非黑色
    wt = (rgb[..., 0] != 0) | (rgb[..., 1] != 0) | (rgb[..., 2] != 0)
    # TC：红(255,0,0) 或 黄(255,255,0) => R==255
    tc = (rgb[..., 0] == 255)
    # ET：黄(255,255,0) => R==255 且 G==255
    et = (rgb[..., 0] == 255) & (rgb[..., 1] == 255)
    return wt.astype(np.float32), tc.astype(np.float32), et.astype(np.float32)


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--name", default="jiu0Monkey_NestedUnet_woDS", help="model name")
    parser.add_argument("--mode", default=MODE, choices=["GetPicture", "Calculate"], help="run mode")

    # ===== 对齐 test2：按通道阈值 =====
    parser.add_argument("--wt-thr", default=0.5, type=float, help="WT threshold")
    parser.add_argument("--tc-thr", default=0.5, type=float, help="TC threshold")
    parser.add_argument("--et-thr", default=0.34, type=float, help="ET threshold")

    # ===== 对齐 test2：模型目录 & 测试 batch size 覆盖 =====
    parser.add_argument("--model-dir", default="models", type=str,
                        help="模型目录根路径（包含 <name>/args.pkl 和 <name>/model.pth）")
    parser.add_argument("--batch-size", default=-1, type=int,
                        help="override batch size for testing; -1 means use args.pkl")

    # 可选：TTA
    parser.add_argument("--tta", default=False, type=str2bool, help="use ttach D4 TTA (requires ttach installed)")

    return parser.parse_args()


def main():
    val_args = parse_args()

    # 统一确定模型根目录，并兼容旧目录 models_nestednet_2
    model_dir = val_args.model_dir
    if model_dir == "models":
        if (not os.path.exists(os.path.join("models", val_args.name))) and os.path.exists(
            os.path.join("models_nestednet_2", val_args.name)
        ):
            model_dir = "models_nestednet_2"

    # 1) 读取训练配置
    args_pkl_path = os.path.join(model_dir, val_args.name, "args.pkl")
    args = joblib.load(args_pkl_path)

    # 允许测试覆盖 batch_size（便于不同实验对齐）
    if int(val_args.batch_size) > 0:
        args.batch_size = int(val_args.batch_size)

    # 2) 创建模型并加载权重
    print("=> creating model %s" % args.arch)
    model = nestedunet.__dict__[args.arch](args).cuda()

    model_pth_path = os.path.join(model_dir, args.name, "model.pth")
    model.load_state_dict(torch.load(model_pth_path, map_location="cuda"))
    model.eval()

    # 可选 TTA（与原 test1 行为一致：默认包一层 D4）
    if bool(val_args.tta):
        if not _HAS_TTA:
            raise RuntimeError("你启用了 --tta，但当前环境未安装 ttach。请先 pip install ttach 或关闭 --tta。")
        model = tta.SegmentationTTAWrapper(model, tta.aliases.d4_transform(), merge_mode="mean")

    # 3) 数据
    val_img_paths = IMG_PATH
    val_mask_paths = MASK_PATH

    # 做图展示建议关闭增强；兼容 Dataset 构造函数签名变化
    try:
        val_dataset = Dataset(args, val_img_paths, val_mask_paths, aug=False)
    except TypeError:
        val_dataset = Dataset(args, val_img_paths, val_mask_paths)

    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        pin_memory=True,
        drop_last=False,
    )

    # 4) 输出目录（test1 对应 output3）
    out_dir = os.path.join("output3", args.name)
    gt_dir = os.path.join(out_dir, "GT")
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(gt_dir, exist_ok=True)

    wt_thr, tc_thr, et_thr = float(val_args.wt_thr), float(val_args.tc_thr), float(val_args.et_thr)

    if val_args.mode == "GetPicture":
        # =========================
        # 生成预测 png + GT png（用于展示/可选 Calculate）
        # =========================
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")

            # 4.1 预测图
            with torch.no_grad():
                for batch_idx, (inp, target) in tqdm(enumerate(val_loader), total=len(val_loader)):
                    inp = inp.cuda()

                    # forward
                    if getattr(args, "deepsupervision", False):
                        logits = model(inp)[-1]
                    else:
                        logits = model(inp)

                    prob = torch.sigmoid(logits).detach().cpu().numpy()  # [N,3,H,W]

                    batch_paths = val_img_paths[args.batch_size * batch_idx: args.batch_size * (batch_idx + 1)]

                    for i in range(prob.shape[0]):
                        np_name = os.path.basename(batch_paths[i])
                        rgb_name = os.path.splitext(np_name)[0] + ".png"

                        wt = prob[i, 0] > wt_thr
                        tc = prob[i, 1] > tc_thr
                        et = prob[i, 2] > et_thr

                        rgb = colorize_wt_tc_et(wt, tc, et)
                        imageio.imwrite(os.path.join(out_dir, rgb_name), rgb)

            torch.cuda.empty_cache()

        # 4.2 GT 图（从原始 label {0,1,2,4} 转成 WT/TC/ET 并按同一配色保存）
        print("Saving GT (npy -> png)")
        for idx in tqdm(range(len(val_mask_paths))):
            mask_path = val_mask_paths[idx]
            name = os.path.basename(mask_path)
            rgb_name = os.path.splitext(name)[0] + ".png"

            npmask = np.load(mask_path)  # (H,W) with values {0,1,2,4}

            # BraTS 约定：
            # WT = 1/2/4
            # TC = 1/4
            # ET = 4
            wt = (npmask != 0)
            tc = (npmask == 1) | (npmask == 4)
            et = (npmask == 4)

            gt_rgb = colorize_wt_tc_et(wt, tc, et)
            imageio.imwrite(os.path.join(gt_dir, rgb_name), gt_rgb)

        print("Done!")
        return

    # =========================
    # Calculate：从 output3 的 png 读回并计算指标
    # （建议论文主指标仍以 test2 为准；test1 的 Calculate 主要用于快速核对）
    # =========================
    mask_pngs = sorted(glob(os.path.join(gt_dir, "*.png")))
    pred_pngs = sorted(glob(os.path.join(out_dir, "*.png")))

    if len(mask_pngs) == 0 or len(pred_pngs) == 0:
        print("请先运行 GetPicture 生成 output3/<name>/ 与 output3/<name>/GT/ 下的 png。")
        return

    if len(mask_pngs) != len(pred_pngs):
        print(f"警告：GT png 数量({len(mask_pngs)})与预测 png 数量({len(pred_pngs)})不一致。")
        n = min(len(mask_pngs), len(pred_pngs))
        mask_pngs, pred_pngs = mask_pngs[:n], pred_pngs[:n]

    wt_dices, tc_dices, et_dices = [], [], []
    wt_ppvs, tc_ppvs, et_ppvs = [], [], []
    wt_sens, tc_sens, et_sens = [], [], []
    wt_hd, tc_hd, et_hd = [], [], []

    for mp, pp in tqdm(list(zip(mask_pngs, pred_pngs)), total=len(mask_pngs)):
        gt_rgb = imageio.imread(mp)
        pr_rgb = imageio.imread(pp)

        wt_gt, tc_gt, et_gt = decode_png_to_masks(gt_rgb)
        wt_pr, tc_pr, et_pr = decode_png_to_masks(pr_rgb)

        # Dice / PPV / Sens
        wt_dices.append(dice_coef(wt_pr, wt_gt))
        tc_dices.append(dice_coef(tc_pr, tc_gt))
        et_dices.append(dice_coef(et_pr, et_gt))

        wt_ppvs.append(ppv(wt_pr, wt_gt))
        tc_ppvs.append(ppv(tc_pr, tc_gt))
        et_ppvs.append(ppv(et_pr, et_gt))

        wt_sens.append(sensitivity(wt_pr, wt_gt))
        tc_sens.append(sensitivity(tc_pr, tc_gt))
        et_sens.append(sensitivity(et_pr, et_gt))

        # Hausdorff（Average HD）
        wt_hd.append(hausdorff_distance_avg(wt_gt, wt_pr))
        tc_hd.append(hausdorff_distance_avg(tc_gt, tc_pr))
        et_hd.append(hausdorff_distance_avg(et_gt, et_pr))

    print("WT Dice: %.4f" % float(np.mean(wt_dices)))
    print("TC Dice: %.4f" % float(np.mean(tc_dices)))
    print("ET Dice: %.4f" % float(np.mean(et_dices)))
    print("=============")
    print("WT PPV: %.4f" % float(np.mean(wt_ppvs)))
    print("TC PPV: %.4f" % float(np.mean(tc_ppvs)))
    print("ET PPV: %.4f" % float(np.mean(et_ppvs)))
    print("=============")
    print("WT sensitivity: %.4f" % float(np.mean(wt_sens)))
    print("TC sensitivity: %.4f" % float(np.mean(tc_sens)))
    print("ET sensitivity: %.4f" % float(np.mean(et_sens)))
    print("=============")
    print("WT Hausdorff: %.4f" % float(np.nanmean(wt_hd)))
    print("TC Hausdorff: %.4f" % float(np.nanmean(tc_hd)))
    print("ET Hausdorff: %.4f" % float(np.nanmean(et_hd)))
    print("=============")


if __name__ == "__main__":
    main()