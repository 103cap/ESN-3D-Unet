import numpy as np
import random
import torch
import torch.utils.data

# =========================
# 数据增强管线（2D，npy）
# 核心原则：
# 1) 几何变换（翻转/旋转）必须同时作用于 image 和 label，并且参数一致，否则图和标注会错位。
# 2) 强度变换（亮度/对比度/gamma/噪声）只作用于 image，label 不变。
# 3) 本实现只做 90 度旋转（np.rot90），不会引入插值，从而避免把 mask 插值成小数。
# =========================

class Compose2D:
    """将多个增强操作按顺序串起来执行（流水线）。"""
    def __init__(self, transforms):
        self.transforms = transforms

    def __call__(self, image, label, rng: np.random.RandomState):
        """
        参数
        - image: (C, H, W) 的 numpy 数组
        - label: (K, H, W) 的 numpy 数组（例如 K=3 对应 WT/TC/ET）
        - rng: 随机数生成器（保证同一次调用中各增强共享同一个随机源）
        """
        for t in self.transforms:
            image, label = t(image, label, rng)
        return image, label


class RandomFlip2D:
    """随机翻转：沿高度(H)或宽度(W)翻转。对 image 和 label 同步执行。"""
    def __init__(self, p=0.5):
        self.p = float(p)

    def __call__(self, image, label, rng):
        # 以概率 p 做上下翻转（H 轴：axis=1）
        if rng.rand() < self.p:
            image = np.flip(image, axis=1).copy()
            label = np.flip(label, axis=1).copy()

        # 以概率 p 做左右翻转（W 轴：axis=2）
        if rng.rand() < self.p:
            image = np.flip(image, axis=2).copy()
            label = np.flip(label, axis=2).copy()

        return image, label


class RandomRotate902D:
    """随机旋转：以 0/90/180/270 度旋转。对 image 和 label 同步执行。"""
    def __call__(self, image, label, rng):
        # 从 {0,1,2,3} 中随机选 k，表示旋转 k*90 度
        k = int(rng.randint(0, 4))
        if k:
            # 只在 (H,W) 平面旋转；通道维 C/K 不动
            image = np.rot90(image, k=k, axes=(1, 2)).copy()
            label = np.rot90(label, k=k, axes=(1, 2)).copy()
        return image, label


class RandomIntensityScaleShift:
    """
    强度缩放与平移（只作用于 image）：
    image <- image * scale + shift
    - scale 在 [scale_range] 内随机
    - shift 与样本自身 std 成比例，避免不同样本强度范围差异导致增强过强/过弱
    """
    def __init__(self, scale_range=(0.9, 1.1), shift_std_factor=0.1, p=0.2):#20%的样本会做强度增强，缩放幅度在0.9到1.1之间，平移幅度在-0.1*std到0.1*std之间
        self.scale_range = scale_range
        self.shift_std_factor = float(shift_std_factor)
        self.p = float(p)

    def __call__(self, image, label, rng):
        # 以概率 p 执行，否则原样返回
        if rng.rand() >= self.p:
            return image, label

        scale = float(rng.uniform(self.scale_range[0], self.scale_range[1]))

        # shift 幅度参考当前样本的标准差（std=0 时用 1.0 兜底）
        std = float(np.std(image))
        shift = float(rng.uniform(-self.shift_std_factor, self.shift_std_factor) * (std if std > 0 else 1.0))

        image = image * scale + shift
        return image, label


class RandomGamma:
    """
    Gamma 校正（只作用于 image）：
    - 先将 image 线性归一到 [0,1]
    - 做 x^gamma
    - 再映射回原强度范围
    """
    def __init__(self, gamma_range=(0.7, 1.5), p=0.15, eps=1e-6):
        self.gamma_range = gamma_range
        self.p = float(p)
        self.eps = float(eps)

    def __call__(self, image, label, rng):
        if rng.rand() >= self.p:
            return image, label

        gamma = float(rng.uniform(self.gamma_range[0], self.gamma_range[1]))

        vmin = float(np.min(image))
        vmax = float(np.max(image))
        # 若几乎没有动态范围，gamma 没意义，直接返回
        if vmax - vmin < self.eps:
            return image, label

        x = (image - vmin) / (vmax - vmin + self.eps)
        x = np.clip(x, 0.0, 1.0)
        x = np.power(x, gamma)

        image = x * (vmax - vmin) + vmin
        return image, label


class RandomGaussianNoise:
    """高斯噪声（只作用于 image）。噪声 std 与样本自身 std 成比例。"""
    def __init__(self, std_range=(0.0, 0.05), p=0.15):
        self.std_range = std_range
        self.p = float(p)

    def __call__(self, image, label, rng):
        if rng.rand() >= self.p:
            return image, label

        base_std = float(np.std(image))
        rel = float(rng.uniform(self.std_range[0], self.std_range[1]))
        std = rel * (base_std if base_std > 0 else 1.0)

        noise = rng.normal(loc=0.0, scale=std, size=image.shape).astype(image.dtype, copy=False)
        image = image + noise
        return image, label


def build_train_augment_pipeline():
    """构建训练时使用的数据增强流水线。"""
    return Compose2D([
        # 几何增强（同步作用于 image/label）
        RandomFlip2D(p=0.5),
        RandomRotate902D(),

        # 强度增强（只作用于 image）
        RandomIntensityScaleShift(scale_range=(0.9, 1.1), shift_std_factor=0.10, p=0.20),
        RandomGamma(gamma_range=(0.7, 1.5), p=0.15),
        RandomGaussianNoise(std_range=(0.0, 0.05), p=0.15),
    ])


class Dataset(torch.utils.data.Dataset):

    def __init__(self, args, img_paths, mask_paths, aug=False):
        self.args = args
        self.img_paths = img_paths
        self.mask_paths = mask_paths
        self.aug = aug

        self._aug_pipeline = build_train_augment_pipeline() if aug else None

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, idx):
        img_path = self.img_paths[idx]
        mask_path = self.mask_paths[idx]
        # 读numpy数据(npy)的代码
        npimage = np.load(img_path)
        npmask = np.load(mask_path)
        npimage = npimage.transpose((2, 0, 1))  # (H,W,C) -> (C,H,W)维度变

        WT_Label = npmask.copy()
        WT_Label[npmask == 1] = 1.
        WT_Label[npmask == 2] = 1.
        WT_Label[npmask == 4] = 1.
        TC_Label = npmask.copy()
        TC_Label[npmask == 1] = 1.
        TC_Label[npmask == 2] = 0.
        TC_Label[npmask == 4] = 1.
        ET_Label = npmask.copy()
        ET_Label[npmask == 1] = 0.
        ET_Label[npmask == 2] = 0.
        ET_Label[npmask == 4] = 1.

        nplabel = np.empty((160, 160, 3), dtype=np.float32)
        nplabel[:, :, 0] = WT_Label
        nplabel[:, :, 1] = TC_Label
        nplabel[:, :, 2] = ET_Label
        nplabel = nplabel.transpose((2, 0, 1))  # (3,H,W)

        # === Augmentations (geometry: image+label, intensity: image only) ===
        if self._aug_pipeline is not None:
            # Use numpy RandomState; each worker process will have its own RNG state.
            rng = np.random.RandomState()
            npimage, nplabel = self._aug_pipeline(npimage, nplabel, rng)

        # dtype + contiguous (helps DataLoader/pin_memory)
        npimage = np.ascontiguousarray(npimage.astype("float32"))
        nplabel = np.ascontiguousarray(nplabel.astype("float32"))

        return npimage, nplabel

