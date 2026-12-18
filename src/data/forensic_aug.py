"""
Forensic Data Augmentations & Self-Blended Pseudo-Fake Synthesis (SBI-Style)
for Generalizable Deepfake Video Detection.

Pure OpenCV / NumPy / PyTorch implementation (no external albumentations/dlib dependencies)
so it runs identically locally and in Kaggle notebooks.
"""

import random
from typing import Tuple, Optional
import cv2
import numpy as np
from PIL import Image
import torch
import torchvision.transforms as transforms


def apply_jpeg_compression(img_rgb: np.ndarray, q_min: int = 35, q_max: int = 95) -> np.ndarray:
    """Apply random JPEG compression artifacts to an RGB uint8 image."""
    quality = random.randint(q_min, q_max)
    bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    ok, enc = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        return img_rgb
    dec = cv2.imdecode(enc, cv2.IMREAD_COLOR)
    return cv2.cvtColor(dec, cv2.COLOR_BGR2RGB)


def apply_degradation(img_rgb: np.ndarray) -> np.ndarray:
    """Apply random blur or downscale-upscale resampling to simulate wild video compression."""
    h, w = img_rgb.shape[:2]
    mode = random.choice(["blur", "resize", "sharpen"])
    if mode == "blur":
        k = random.choice([3, 5])
        return cv2.GaussianBlur(img_rgb, (k, k), sigmaX=random.uniform(0.3, 1.3))
    elif mode == "resize":
        scale = random.uniform(0.45, 0.85)
        small = cv2.resize(img_rgb, (max(16, int(w * scale)), max(16, int(h * scale))), interpolation=cv2.INTER_LINEAR)
        interp = random.choice([cv2.INTER_LINEAR, cv2.INTER_CUBIC, cv2.INTER_AREA])
        return cv2.resize(small, (w, h), interpolation=interp)
    else:
        blur = cv2.GaussianBlur(img_rgb, (3, 3), 1.0)
        alpha = random.uniform(1.1, 1.5)
        return np.clip(cv2.addWeighted(img_rgb, alpha, blur, 1.0 - alpha, 0), 0, 255).astype(np.uint8)


def generate_self_blended_face(img_rgb: np.ndarray) -> np.ndarray:
    """
    Generate a Self-Blended Image (SBI)-style pseudo-fake from a real face crop.
    Combines subtle affine warping, color/illumination shift, sharpness/JPEG mismatch,
    and a smoothly feathered elliptical/polygonal facial blending boundary.
    """
    h, w = img_rgb.shape[:2]
    src = img_rgb.copy().astype(np.float32)
    tgt = img_rgb.copy().astype(np.float32)

    # 1. Subtle geometric affine mismatch on source face
    angle = random.uniform(-4.5, 4.5)
    scale = random.uniform(0.95, 1.05)
    tx = random.uniform(-0.04 * w, 0.04 * w)
    ty = random.uniform(-0.04 * h, 0.04 * h)
    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, scale)
    M[0, 2] += tx
    M[1, 2] += ty
    src = cv2.warpAffine(src, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)

    # 2. Color / illumination / compression mismatch between inner & outer face
    if random.random() < 0.85:
        channel_gains = np.array([
            random.uniform(0.88, 1.12),
            random.uniform(0.88, 1.12),
            random.uniform(0.88, 1.12),
        ], dtype=np.float32)
        brightness = random.uniform(-14.0, 14.0)
        src = np.clip(src * channel_gains + brightness, 0, 255)

    if random.random() < 0.5:
        src_u8 = np.clip(src, 0, 255).astype(np.uint8)
        src_u8 = apply_degradation(src_u8)
        src = src_u8.astype(np.float32)

    # 3. Smooth randomized face-region blending mask
    mask = np.zeros((h, w), dtype=np.float32)
    cx = int(w * random.uniform(0.42, 0.58))
    cy = int(h * random.uniform(0.40, 0.58))
    ax = int(w * random.uniform(0.22, 0.36))
    ay = int(h * random.uniform(0.26, 0.40))
    ell_angle = random.uniform(-15.0, 15.0)
    cv2.ellipse(mask, (cx, cy), (ax, ay), ell_angle, 0, 360, 1.0, -1)

    # Feather the boundary so both sharp and soft blending seams exist
    ksize = random.choice([11, 15, 21, 27, 35])
    mask = cv2.GaussianBlur(mask, (ksize, ksize), sigmaX=random.uniform(3.0, 11.0))
    mask = np.clip(mask, 0.0, 1.0)[..., None]

    blended = mask * src + (1.0 - mask) * tgt
    return np.clip(blended, 0, 255).astype(np.uint8)


class ForensicTransform:
    """
    Training & evaluation transform pipeline with forensic degradations
    (JPEG compression, blur/resampling, optional RandomErasing) matching ImageNet normalization.
    """
    def __init__(
        self,
        image_size: int = 224,
        is_train: bool = True,
        jpeg_prob: float = 0.5,
        degrade_prob: float = 0.3,
        erase_prob: float = 0.15,
    ):
        self.image_size = image_size
        self.is_train = is_train
        self.jpeg_prob = jpeg_prob
        self.degrade_prob = degrade_prob

        self.to_tensor_norm = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        self.random_erasing = transforms.RandomErasing(p=erase_prob, scale=(0.02, 0.12), ratio=(0.3, 3.3))

    def __call__(self, img: Image.Image, make_sbi: bool = False, flip: Optional[bool] = None) -> torch.Tensor:
        img_resized = img.resize((self.image_size, self.image_size), Image.BILINEAR)
        arr = np.array(img_resized, dtype=np.uint8)

        if make_sbi:
            arr = generate_self_blended_face(arr)

        if self.is_train:
            do_flip = flip if flip is not None else (random.random() < 0.5)
            if do_flip:
                arr = np.ascontiguousarray(arr[:, ::-1, :])
            if random.random() < self.degrade_prob:
                arr = apply_degradation(arr)
            if random.random() < self.jpeg_prob:
                arr = apply_jpeg_compression(arr, q_min=35, q_max=95)
            # Mild brightness/contrast jitter
            if random.random() < 0.4:
                alpha = random.uniform(0.9, 1.1)
                beta = random.uniform(-10.0, 10.0)
                arr = np.clip(arr.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

        tensor = self.to_tensor_norm(Image.fromarray(arr))
        if self.is_train:
            tensor = self.random_erasing(tensor)
        return tensor

