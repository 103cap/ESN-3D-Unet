import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Optional  # 新增：兼容 Python<3.10

try:
    from LovaszSoftmax.pytorch.lovasz_losses import lovasz_hinge
except ImportError:
    pass


def _flatten_per_channel(x: torch.Tensor) -> torch.Tensor:
    """
    (N, C, H, W) -> (C, N*H*W)
    """
    assert x.dim() == 4, f"expected 4D tensor (N,C,H,W), got {x.shape}"
    c = x.size(1)
    x = x.permute(1, 0, 2, 3).contiguous()
    return x.view(c, -1)


def compute_per_channel_dice(
    probs: torch.Tensor,
    target: torch.Tensor,
    epsilon: float = 1e-6,
    weight: Optional[torch.Tensor] = None,  # 修改：替换 `torch.Tensor | None`
    squared_denom: bool = True,
) -> torch.Tensor:
    """
    probs/target: (N, C, H, W) 且 probs 已经是 sigmoid 后的概率
    return: (C,) per-channel dice
    """
    assert probs.shape == target.shape, f"shape mismatch: {probs.shape} vs {target.shape}"
    target = target.float()

    p = _flatten_per_channel(probs)
    t = _flatten_per_channel(target)

    intersect = (p * t).sum(-1)  # (C,)

    if squared_denom:
        denom = (p * p).sum(-1) + (t * t).sum(-1)
    else:
        denom = p.sum(-1) + t.sum(-1)

    dice = (2.0 * intersect) / denom.clamp_min(epsilon)

    if weight is not None:
        w = weight.detach().float()
        if w.numel() != dice.numel():
            raise ValueError(f"weight has {w.numel()} elements but got C={dice.numel()}")
        # 这里只做加权不做归一化也可以；按需选择
        dice = dice * w

    return dice


class DiceLoss(nn.Module):
    """
    多通道 DiceLoss（sigmoid），返回 1-mean(dice)
    可选 per-channel weight。
    """
    def __init__(self, channel_weights=None, squared_denom: bool = True):
        super().__init__()
        self.squared_denom = bool(squared_denom)
        self.register_buffer("channel_weights", None)
        if channel_weights is not None:
            self.register_buffer("channel_weights", torch.as_tensor(channel_weights, dtype=torch.float32))

    def forward(self, input: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(input)
        dice = compute_per_channel_dice(
            probs, target, epsilon=1e-6, weight=self.channel_weights, squared_denom=self.squared_denom
        )  # (C,)
        # 如果传了权重，上面 dice 已乘权重；这里用均值即可
        return 1.0 - dice.mean()


class GeneralizedDiceLoss(nn.Module):
    """
    GDL：按每个通道 label 体积的倒数平方加权，缓解类别不平衡（TC/ET 小目标常更受益）
    """
    def __init__(self, epsilon: float = 1e-6, squared_denom: bool = False):
        super().__init__()
        self.epsilon = float(epsilon)
        self.squared_denom = bool(squared_denom)

    def forward(self, input: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(input)
        probs_f = _flatten_per_channel(probs)
        target_f = _flatten_per_channel(target.float())

        w = target_f.sum(-1)  # (C,)
        w = 1.0 / (w * w).clamp_min(self.epsilon)
        w = w.detach()

        intersect = (probs_f * target_f).sum(-1)  # (C,)

        if self.squared_denom:
            denom = (probs_f * probs_f).sum(-1) + (target_f * target_f).sum(-1)
        else:
            denom = probs_f.sum(-1) + target_f.sum(-1)

        gdl = (2.0 * (w * intersect).sum()) / (w * denom.clamp_min(self.epsilon)).sum().clamp_min(self.epsilon)
        return 1.0 - gdl


class BCEDiceLoss(nn.Module):
    """
    BCE + Dice（将所有通道一起展平后计算 Dice）

    适用场景：
    - multi-label 的输出也能用，但 Dice 项是“跨通道混在一起算”的；
      在 WT/TC/ET 这种三通道任务上，WT（大区域）更容易主导 Dice 梯度。
    """
    def __init__(self):
        super(BCEDiceLoss, self).__init__()

    def forward(self, input, target):
        # input: (N, C, H, W) logits（未 sigmoid）
        # target: (N, C, H, W) 0/1 mask（float 或 int 都行）

        # 1) BCEWithLogits：内部自带 sigmoid，数值更稳定
        bce = F.binary_cross_entropy_with_logits(input, target)

        # 2) Dice：这里需要显式 sigmoid，把 logits 转为概率
        smooth = 1e-5
        input = torch.sigmoid(input)

        # 3) 将 (N, C, H, W) 展平成 (N, C*H*W)
        #    这一步导致 Dice 是“所有通道一起算一个 Dice”
        num = target.size(0)          # batch size: N
        input = input.view(num, -1)   # (N, C*H*W)
        target = target.view(num, -1) # (N, C*H*W)

        # 4) 计算 Dice（按 batch 内每个样本分别算）
        intersection = (input * target)  # (N, C*H*W)
        dice = (2. * intersection.sum(1) + smooth) / (input.sum(1) + target.sum(1) + smooth)  # (N,)

        # 5) Dice loss = 1 - mean(dice)
        dice = 1 - dice.sum() / num

        # 6) 合并 BCE 与 Dice（这里 BCE 权重固定 0.5）
        return 0.5 * bce + dice


class BCEDiceLossV2(nn.Module):
    """
    BCEWithLogits + Dice（按通道分别计算 Dice，再对通道做平均/加权）

    相比 BCEDiceLoss 的改进点：
    - Dice 不再把所有通道混在一起，而是对每个通道（如 WT/TC/ET）分别算 Dice；
      更适合多通道 multi-label 分割，可缓解小目标（TC/ET）被大目标（WT）淹没。
    - 支持 channel_weights 对不同通道加权（可选）。

    参数：
    - dice_weight: Dice loss 的系数
    - bce_weight: BCE loss 的系数
    - channel_weights: 长度为 C 的权重（如 [WT, TC, ET]）
    """
    def __init__(self, dice_weight: float = 1.0, bce_weight: float = 0.5, channel_weights=None):
        super().__init__()
        self.dice_weight = float(dice_weight)
        self.bce_weight = float(bce_weight)

        # register_buffer：权重随模型一起 .cuda()/.to(device)，但不参与梯度更新
        self.register_buffer('channel_weights', None)
        if channel_weights is not None:
            w = torch.as_tensor(channel_weights, dtype=torch.float32)
            self.register_buffer('channel_weights', w)

    def forward(self, input, target):
        # input/target: [N, C, H, W]
        # input 为 logits，target 为 0/1 mask

        # 1) BCEWithLogits：多通道整体一起算（按元素平均）
        bce = F.binary_cross_entropy_with_logits(input, target)

        # 2) Dice：先 sigmoid 得到概率
        smooth = 1e-5
        probs = torch.sigmoid(input)

        # 3) reshape 成 (N, C, HW)，为每个通道单独计算交并
        n, c = target.shape[:2]
        probs = probs.view(n, c, -1)
        target = target.view(n, c, -1)

        # 4) per-channel Dice（先得到每个样本、每个通道的 dice）
        intersection = (probs * target).sum(-1)         # (N, C)
        denom = probs.sum(-1) + target.sum(-1)          # (N, C)
        dice_per_ch = (2.0 * intersection + smooth) / (denom + smooth)  # (N, C)

        # 5) 先对 batch 求均值，得到每个通道的 dice，再转成 loss
        #    dice_loss_per_ch: (C,)
        dice_loss_per_ch = 1.0 - dice_per_ch.mean(0)

        # 6) 若提供通道权重，则对通道加权求和；否则直接通道平均
        if self.channel_weights is not None:
            w = self.channel_weights
            if w.numel() != dice_loss_per_ch.numel():
                raise ValueError(f'channel_weights has {w.numel()} elements but got C={dice_loss_per_ch.numel()}')
            # 归一化权重，避免权重尺度改变整体 loss 数值范围
            w = w / (w.sum() + 1e-12)
            dice_loss = (dice_loss_per_ch * w).sum()
        else:
            dice_loss = dice_loss_per_ch.mean()

        # 7) 合并 BCE 与 Dice
        return self.bce_weight * bce + self.dice_weight * dice_loss
#在 BCEDiceLossV2 里“按通道算 Dice”，意思就是 WT/TC/ET 分别各算一个 Dice，再平均/加权；
# 而旧的 BCEDiceLoss 是把 (3, H, W) 这三张图“展平混在一起”算一个 Dice，容易让面积大的 WT 影响更大。

class LovaszHingeLoss(nn.Module):
    def __init__(self):
        super(LovaszHingeLoss, self).__init__()

    def forward(self, input, target):
        input = input.squeeze(1)
        target = target.squeeze(1)
        loss = lovasz_hinge(input, target, per_image=True)

        return loss


class BCEDiceLossV3(nn.Module):
    """
    BCEWithLogits + DiceLoss / GeneralizedDiceLoss
    - 适用于 (N,C,H,W) multi-label
    - 支持 BCE 的 pos_weight（对小目标更有效）
    """
    def __init__(
        self,
        bce_weight: float = 0.5,
        dice_weight: float = 1.0,
        channel_weights=None,
        pos_weight=None,
        use_gdl: bool = False,
        squared_denom: bool = True,
    ):
        super().__init__()
        self.bce_weight = float(bce_weight)
        self.dice_weight = float(dice_weight)

        pw = None
        if pos_weight is not None:
            pw = torch.as_tensor(pos_weight, dtype=torch.float32)
        self.bce = nn.BCEWithLogitsLoss(pos_weight=pw)

        self.dice = GeneralizedDiceLoss(squared_denom=False) if bool(use_gdl) else DiceLoss(
            channel_weights=channel_weights, squared_denom=bool(squared_denom)
        )

    def forward(self, input: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        bce = self.bce(input, target.float())
        dice = self.dice(input, target)
        return self.bce_weight * bce + self.dice_weight * dice
