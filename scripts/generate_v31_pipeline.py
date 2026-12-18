"""
Generates self-contained Kaggle notebook `kaggle_kernel_v31_dg/effresnet_v31_dg.ipynb`
for Domain-Generalization Fine-Tuning (v3.1) of our converged v3 checkpoints:
  - Warm-starts directly from `best_unified_v3.pth` and `best_convnext_unified_v3.pth`
    (attached via Kaggle kernel_sources: ramasanju/effresnet-v3-ablation).
  - Trains STRICTLY on FF++ zero-leakage SPLITS['train'] (ZERO Celeb-DF / DFDC leakage):
      1. Symmetric wild-video codec compression (JPEG Q=28..95, p=0.60) + downscale/blur (p=0.45)
         + mild color/gamma shift on BOTH real and fake faces so SRM & FFT stop overfitting to
         FF++ codec noise and stop flagging compressed real DFDC videos as fake.
      2. Conservative, clean-boundary Self-Blended Images (14% of real frames -> ~50:50 overall
         class balance) without per-frame asymmetric blur mismatch inside clips.
      3. Clip-consistent temporal DG fine-tuning with frozen CNN/SRM BatchNorm stats.
      4. Val checkpoint selection balancing Clean FF++ AUC + Degraded FF++ BalAcc.
  - Evaluates side-by-side on:
      1. FF++ Held-Out Test Set (900 videos, 14,400 frames) + per-method + gate ablation
      2. Celeb-DF v2 (1,000 balanced videos) + gate ablation
      3. DFDC (152 balanced videos) + gate ablation
"""

import json
from pathlib import Path


def _read_src(path: str) -> str:
    return Path(path).read_text(encoding="utf-8")


def _make_nb(cells):
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.10.12"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def _md(src):
    return {"cell_type": "markdown", "metadata": {}, "source": src}


def _code(src):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": src}


def build_v31_dg_notebook():
    dataset_code = _read_src("src/data/dataset.py").replace(
        "from .forensic_aug import ForensicTransform", "# ForensicTransform defined below"
    )
    model_code = _read_src("src/models/effresnet_v3.py")

    dg_aug_and_ds_code = r'''# ── DOMAIN-GENERALIZATION AUGMENTATIONS (CLIP-CONSISTENT & SYMMETRIC) ────────
def dg_jpeg_compress(img_rgb: np.ndarray, quality: int) -> np.ndarray:
    bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    ok, enc = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        return img_rgb
    dec = cv2.imdecode(enc, cv2.IMREAD_COLOR)
    return cv2.cvtColor(dec, cv2.COLOR_BGR2RGB)


def dg_degrade(img_rgb: np.ndarray, mode: str, param: float) -> np.ndarray:
    h, w = img_rgb.shape[:2]
    if mode == "blur":
        k = 3 if param < 0.9 else 5
        return cv2.GaussianBlur(img_rgb, (k, k), sigmaX=param)
    elif mode == "resize":
        scale = float(param)
        small = cv2.resize(img_rgb, (max(24, int(w * scale)), max(24, int(h * scale))), interpolation=cv2.INTER_AREA)
        return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    else:  # sharpen
        blur = cv2.GaussianBlur(img_rgb, (3, 3), 1.0)
        return np.clip(cv2.addWeighted(img_rgb, param, blur, 1.0 - param, 0), 0, 255).astype(np.uint8)


def dg_clean_sbi(img_rgb: np.ndarray, params: Optional[dict] = None) -> np.ndarray:
    """
    Conservative, landmark-free Self-Blended Face synthesis:
    - Mild geometric offset & color gain mismatch across a feathered oval mask
    - NO internal one-sided blur mismatch so blur never becomes a shortcut for 'fake'.
    """
    h, w = img_rgb.shape[:2]
    p = params or {
        "angle": random.uniform(-2.8, 2.8),
        "scale": random.uniform(0.96, 1.04),
        "tx": random.uniform(-0.025 * w, 0.025 * w),
        "ty": random.uniform(-0.025 * h, 0.025 * h),
        "gains": (random.uniform(0.90, 1.10), random.uniform(0.90, 1.10), random.uniform(0.90, 1.10)),
        "beta": random.uniform(-10.0, 10.0),
        "cx": int(w * random.uniform(0.45, 0.55)),
        "cy": int(h * random.uniform(0.44, 0.56)),
        "ax": int(w * random.uniform(0.22, 0.34)),
        "ay": int(h * random.uniform(0.26, 0.38)),
        "ell_angle": random.uniform(-10.0, 10.0),
        "ksize": random.choice([11, 15, 21]),
        "sigma": random.uniform(3.0, 8.0),
    }
    src = img_rgb.copy().astype(np.float32)
    tgt = img_rgb.copy().astype(np.float32)

    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), p["angle"], p["scale"])
    M[0, 2] += p["tx"]
    M[1, 2] += p["ty"]
    src = cv2.warpAffine(src, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    src = np.clip(src * np.array(p["gains"], dtype=np.float32) + p["beta"], 0, 255)

    mask = np.zeros((h, w), dtype=np.float32)
    cv2.ellipse(mask, (p["cx"], p["cy"]), (p["ax"], p["ay"]), p["ell_angle"], 0, 360, 1.0, -1)
    mask = cv2.GaussianBlur(mask, (p["ksize"], p["ksize"]), sigmaX=p["sigma"])
    mask = np.clip(mask, 0.0, 1.0)[..., None]
    return np.clip(mask * src + (1.0 - mask) * tgt, 0, 255).astype(np.uint8)


class DGForensicTransform:
    """Symmetric wild-video degradation transform matching ImageNet normalization."""
    def __init__(self, image_size=224, is_train=True, jpeg_prob=0.60, degrade_prob=0.45, color_prob=0.50):
        self.image_size = image_size
        self.is_train = is_train
        self.jpeg_prob = jpeg_prob
        self.degrade_prob = degrade_prob
        self.color_prob = color_prob
        self.to_tensor_norm = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])

    def sample_clip_params(self) -> dict:
        w = h = self.image_size
        mode = random.choice(["blur", "resize", "resize", "sharpen"])
        param = random.uniform(0.4, 1.2) if mode == "blur" else (random.uniform(0.42, 0.85) if mode == "resize" else random.uniform(1.1, 1.4))
        return {
            "flip": random.random() < 0.5,
            "crop_scale": random.uniform(0.88, 1.0) if random.random() < 0.4 else 1.0,
            "do_degrade": random.random() < self.degrade_prob,
            "deg_mode": mode,
            "deg_param": param,
            "do_jpeg": random.random() < self.jpeg_prob,
            "jpeg_q": random.randint(28, 95),
            "do_color": random.random() < self.color_prob,
            "alpha": random.uniform(0.88, 1.12),
            "beta": random.uniform(-12.0, 12.0),
            "sbi_params": {
                "angle": random.uniform(-2.8, 2.8),
                "scale": random.uniform(0.96, 1.04),
                "tx": random.uniform(-0.025 * w, 0.025 * w),
                "ty": random.uniform(-0.025 * h, 0.025 * h),
                "gains": (random.uniform(0.90, 1.10), random.uniform(0.90, 1.10), random.uniform(0.90, 1.10)),
                "beta": random.uniform(-10.0, 10.0),
                "cx": int(w * random.uniform(0.45, 0.55)),
                "cy": int(h * random.uniform(0.44, 0.56)),
                "ax": int(w * random.uniform(0.22, 0.34)),
                "ay": int(h * random.uniform(0.26, 0.38)),
                "ell_angle": random.uniform(-10.0, 10.0),
                "ksize": random.choice([11, 15, 21]),
                "sigma": random.uniform(3.0, 8.0),
            },
        }

    def __call__(self, img: Image.Image, make_sbi: bool = False, params: Optional[dict] = None) -> torch.Tensor:
        arr = np.array(img.resize((self.image_size, self.image_size), Image.BILINEAR), dtype=np.uint8)
        if make_sbi:
            arr = dg_clean_sbi(arr, params["sbi_params"] if params else None)
        if self.is_train:
            p = params or self.sample_clip_params()
            if p["crop_scale"] < 0.999:
                cs = int(self.image_size * p["crop_scale"])
                off = (self.image_size - cs) // 2
                arr = cv2.resize(arr[off:off+cs, off:off+cs], (self.image_size, self.image_size), interpolation=cv2.INTER_LINEAR)
            if p["flip"]:
                arr = np.ascontiguousarray(arr[:, ::-1, :])
            if p["do_color"]:
                arr = np.clip(arr.astype(np.float32) * p["alpha"] + p["beta"], 0, 255).astype(np.uint8)
            if p["do_degrade"]:
                arr = dg_degrade(arr, p["deg_mode"], p["deg_param"])
            if p["do_jpeg"]:
                arr = dg_jpeg_compress(arr, p["jpeg_q"])
        return self.to_tensor_norm(Image.fromarray(arr))


ForensicTransform = DGForensicTransform


class FFPPTrainFrameDG(Dataset):
    """Balanced DG frame dataset (~50:50 effective Real:Fake after conservative 14% SBI)."""
    def __init__(self, video_entries, real_frames_per_vid=7, fake_frames_per_vid=6, sbi_prob=0.14):
        self.items = []
        for v in video_entries:
            n_rep = real_frames_per_vid if v["label"] == 0 else fake_frames_per_vid
            for _ in range(n_rep):
                self.items.append(v)
        self.sbi_prob = sbi_prob
        self.tf = DGForensicTransform(224, is_train=True, jpeg_prob=0.60, degrade_prob=0.45, color_prob=0.50)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        v = self.items[idx]
        p = random.choice(v["frames"])
        try:
            img = Image.open(p).convert("RGB")
        except Exception:
            img = Image.new("RGB", (224, 224))
        lbl = v["label"]
        make_sbi = (lbl == 0) and (random.random() < self.sbi_prob)
        if make_sbi:
            lbl = 1
        return self.tf(img, make_sbi=make_sbi), torch.tensor(lbl, dtype=torch.float32)


class FFPPTrainClipDG(Dataset):
    """Clip-consistent DG dataset: applies identical codec/degrade params across all T frames of a clip."""
    def __init__(self, video_entries, clip_len=8, sbi_prob=0.12):
        self.entries = video_entries
        self.clip_len = clip_len
        self.sbi_prob = sbi_prob
        self.tf = DGForensicTransform(224, is_train=True, jpeg_prob=0.60, degrade_prob=0.45, color_prob=0.50)

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, idx):
        v = self.entries[idx]
        fl = v["frames"]
        if len(fl) >= self.clip_len:
            start = random.randint(0, len(fl) - self.clip_len)
            chosen = fl[start:start + self.clip_len]
        else:
            chosen = [fl[i % len(fl)] for i in range(self.clip_len)]
        lbl = v["label"]
        make_sbi = (lbl == 0) and (random.random() < self.sbi_prob)
        if make_sbi:
            lbl = 1
        clip_p = self.tf.sample_clip_params()
        imgs = []
        for path in chosen:
            try:
                im = Image.open(path).convert("RGB")
            except Exception:
                im = Image.new("RGB", (224, 224))
            imgs.append(self.tf(im, make_sbi=make_sbi, params=clip_p))
        return torch.stack(imgs), torch.tensor(lbl, dtype=torch.float32)


class FFPPEvalAllFramesDS(Dataset):
    """Evaluates ALL 16 frames of FF++ val/test videos (clean or deterministic wild-degraded)."""
    def __init__(self, video_entries, wild_degrade=False):
        self.items = [(p, v["label"], v["vid_id"], v["method"]) for v in video_entries for p in v["frames"]]
        self.wild_degrade = wild_degrade
        self.norm = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        p, lbl, vid, meth = self.items[idx]
        try:
            img = Image.open(p).convert("RGB")
        except Exception:
            img = Image.new("RGB", (224, 224))
        arr = np.array(img.resize((224, 224), Image.BILINEAR), dtype=np.uint8)
        if self.wild_degrade:
            # Deterministic wild codec simulation per index (identical for Real & Fake -> measures robustness without leakage)
            q = 32 + (idx * 17) % 45
            arr = dg_degrade(arr, "resize", 0.65)
            arr = dg_jpeg_compress(arr, q)
        return self.norm(Image.fromarray(arr)), torch.tensor(lbl, dtype=torch.float32), vid, meth


class FFPPEvalTwoClipDS(Dataset):
    def __init__(self, video_entries, clip_len=8, wild_degrade=False):
        self.entries = video_entries
        self.clip_len = clip_len
        self.wild_degrade = wild_degrade
        self.norm = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, idx):
        v = self.entries[idx]
        fl = v["frames"]
        c0 = [fl[i] for i in range(0, len(fl), 2)][:self.clip_len]
        c1 = [fl[i] for i in range(1, len(fl), 2)][:self.clip_len]
        while len(c0) < self.clip_len:
            c0.append(fl[len(c0) % len(fl)])
        while len(c1) < self.clip_len:
            c1.append(fl[len(c1) % len(fl)])

        def load_clip(paths):
            imgs = []
            for p in paths:
                try:
                    im = Image.open(p).convert("RGB")
                except Exception:
                    im = Image.new("RGB", (224, 224))
                arr = np.array(im.resize((224, 224), Image.BILINEAR), dtype=np.uint8)
                if self.wild_degrade:
                    q = 32 + (idx * 17) % 45
                    arr = dg_degrade(arr, "resize", 0.65)
                    arr = dg_jpeg_compress(arr, q)
                imgs.append(self.norm(Image.fromarray(arr)))
            return torch.stack(imgs)

        return load_clip(c0), load_clip(c1), torch.tensor(v["label"], dtype=torch.float32), v["vid_id"], v["method"]'''

    train_and_eval_code = r'''# ── METRICS & EVALUATION HELPERS ─────────────────────────────────────────────
def compute_eer(y_true, y_prob):
    if len(set(y_true)) < 2:
        return 50.0
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    fnr = 1.0 - tpr
    idx = np.nanargmin(np.abs(fnr - fpr))
    return round(float((fpr[idx] + fnr[idx]) / 2.0 * 100.0), 2)


def compute_metrics(y_true, y_prob, thr=0.5):
    y_true = np.asarray(y_true)
    y_prob = np.nan_to_num(np.asarray(y_prob), nan=0.5)
    y_pred = (y_prob >= thr).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    r_acc = tn / max(1, tn + fp) * 100.0
    f_acc = tp / max(1, fn + tp) * 100.0
    auc = roc_auc_score(y_true, y_prob) * 100.0 if len(set(y_true)) > 1 else 50.0
    return {
        "accuracy": round(accuracy_score(y_true, y_pred) * 100.0, 2),
        "balanced_acc": round(0.5 * (r_acc + f_acc), 2),
        "real_spec": round(r_acc, 2),
        "fake_rec": round(f_acc, 2),
        "precision": round(precision_score(y_true, y_pred, zero_division=0) * 100.0, 2),
        "f1_score": round(f1_score(y_true, y_pred, zero_division=0) * 100.0, 2),
        "auc_roc": round(auc, 2),
        "eer": compute_eer(y_true, y_prob),
        "cm": cm.tolist(),
    }


def summarize_video_results(v_lbls, v_probs, v_methods):
    overall = compute_metrics(v_lbls, v_probs)
    real_idx = [i for i, m in enumerate(v_methods) if m == "real"]
    per_method = {}
    for meth in sorted(set(v_methods)):
        if meth == "real":
            continue
        m_idx = [i for i, m in enumerate(v_methods) if m == meth]
        per_method[meth] = compute_metrics([v_lbls[i] for i in real_idx + m_idx], [v_probs[i] for i in real_idx + m_idx])
    overall["avg_1to1_method_acc"] = round(float(np.mean([m["accuracy"] for m in per_method.values()])), 2)
    return overall, per_method


@torch.no_grad()
def evaluate_ffpp(model, frame_loader, clip_loader, zero_fft=False, zero_srm=False, eval_frames=True):
    model.eval()
    of = model.alpha_freq.data.clone() if model.use_fft else None
    os_ = model.alpha_srm.data.clone() if model.use_srm else None
    if zero_fft and model.use_fft:
        model.alpha_freq.data.zero_()
    if zero_srm and model.use_srm:
        model.alpha_srm.data.zero_()

    v_y, v_p, v_m = [], [], []
    for c0, c1, y, _, meth in clip_loader:
        c0, c1 = c0.to(device, non_blocking=True), c1.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            p = 0.5 * (torch.sigmoid(model(c0)).squeeze(1) + torch.sigmoid(model(c1)).squeeze(1))
        v_p.extend(p.cpu().numpy().tolist())
        v_y.extend(y.numpy().tolist())
        v_m.extend(meth)

    frame_m = None
    if eval_frames and frame_loader is not None:
        all_y, all_p = [], []
        for x, y, _, _ in frame_loader:
            x = x.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                pf = torch.sigmoid(model(x)).squeeze(1)
            all_y.extend(y.numpy().tolist())
            all_p.extend(pf.cpu().numpy().tolist())
        frame_m = compute_metrics(all_y, all_p)

    v_overall, v_per_m = summarize_video_results(v_y, v_p, v_m)
    if of is not None:
        model.alpha_freq.data.copy_(of)
    if os_ is not None:
        model.alpha_srm.data.copy_(os_)
    return frame_m, v_overall, v_per_m


# ── CROSS-DATASET HELPERS (STRICTLY UNSEEN EVALUATION ONLY) ──────────────────
def extract_celebdf_vid(filename: str) -> str:
    stem = Path(filename).stem
    for sep in ["_frame", "_face"]:
        if sep in stem:
            return stem.split(sep)[0]
    parts = stem.split("_")
    if len(parts) >= 4 and parts[0].startswith("id") and parts[1].startswith("id"):
        return "_".join(parts[:3])
    if len(parts) >= 3 and parts[0].startswith("id"):
        return "_".join(parts[:2])
    return parts[0] if len(parts) >= 2 else stem


def find_ds_files(keyword, subfilter=None):
    reals, fakes = [], []
    root = Path("/kaggle/input")
    cand_dirs = [p for p in root.iterdir() if p.is_dir() and keyword in p.name.lower()] if root.exists() else []
    ds_sub = root / "datasets"
    if ds_sub.exists():
        for user_d in ds_sub.iterdir():
            if user_d.is_dir():
                cand_dirs.extend([p for p in user_d.iterdir() if p.is_dir() and keyword in p.name.lower()])
    search_roots = cand_dirs if cand_dirs else [root]
    for sr in search_roots:
        for p in sr.rglob("*.*"):
            if p.suffix.lower() in [".jpg", ".png", ".jpeg"] and keyword in str(p).lower():
                pl = str(p).lower()
                if subfilter and subfilter not in pl:
                    continue
                if "real" in p.parent.name.lower() or "/real/" in pl:
                    reals.append(p)
                elif "fake" in p.parent.name.lower() or "/fake/" in pl:
                    fakes.append(p)
    return reals, fakes


def build_balanced_videos(real_files, fake_files, vid_fn, max_vids_per_class=500, seed=42):
    rng = random.Random(seed)
    def group(files, label):
        d = defaultdict(list)
        for p in sorted(files):
            d[vid_fn(p.name)].append(str(p))
        keys = sorted(d.keys())
        if len(keys) > max_vids_per_class:
            rng.shuffle(keys)
            keys = keys[:max_vids_per_class]
        return [(k, sorted(d[k]), label) for k in keys]
    r_v = group(real_files, 0)
    f_v = group(fake_files, 1)
    n_bal = min(len(r_v), len(f_v))
    return r_v[:n_bal] + f_v[:n_bal]


class Video16EvalDS(Dataset):
    def __init__(self, vids, max_frames=16):
        self.vids = vids
        self.max_frames = max_frames
        self.tf = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])

    def __len__(self):
        return len(self.vids)

    def __getitem__(self, idx):
        vid, fl, lbl = self.vids[idx]
        if len(fl) >= self.max_frames:
            step = len(fl) / self.max_frames
            chosen = [fl[min(len(fl) - 1, int(k * step))] for k in range(self.max_frames)]
        else:
            chosen = [fl[k % len(fl)] for k in range(self.max_frames)]
        imgs = []
        for p in chosen:
            try:
                imgs.append(self.tf(Image.open(p).convert("RGB")))
            except Exception:
                imgs.append(self.tf(Image.new("RGB", (224, 224))))
        return torch.stack(imgs), torch.tensor(lbl, dtype=torch.float32), vid


@torch.no_grad()
def eval_cross_ds(model, loader, zero_fft=False, zero_srm=False):
    model.eval()
    of = model.alpha_freq.data.clone() if model.use_fft else None
    os_ = model.alpha_srm.data.clone() if model.use_srm else None
    if zero_fft and model.use_fft:
        model.alpha_freq.data.zero_()
    if zero_srm and model.use_srm:
        model.alpha_srm.data.zero_()
    ys, ps = [], []
    for x16, y, _ in loader:
        x16 = x16.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            c0 = x16[:, 0::2]
            c1 = x16[:, 1::2]
            p = 0.5 * (torch.sigmoid(model(c0)).squeeze(1) + torch.sigmoid(model(c1)).squeeze(1))
        ps.extend(p.cpu().numpy().tolist())
        ys.extend(y.numpy().tolist())
    if of is not None:
        model.alpha_freq.data.copy_(of)
    if os_ is not None:
        model.alpha_srm.data.copy_(os_)
    return compute_metrics(ys, ps)


# ── MAIN v3.1 FINE-TUNE + FULL BENCHMARK ─────────────────────────────────────
DATASET_ROOT = discover_dataset_root()
SPLITS = create_clean_video_splits(DATASET_ROOT, max_frames_per_video=16, seed=42)
print("FF++ Splits:", {k: len(v) for k, v in SPLITS.items()})

OUTPUT_DIR = Path("/kaggle/working/output_v31")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

val_clip_clean = DataLoader(FFPPEvalTwoClipDS(SPLITS["val"], 8, wild_degrade=False), batch_size=4, shuffle=False, num_workers=2, pin_memory=True)
val_clip_wild  = DataLoader(FFPPEvalTwoClipDS(SPLITS["val"], 8, wild_degrade=True),  batch_size=4, shuffle=False, num_workers=2, pin_memory=True)
test_frame_loader = DataLoader(FFPPEvalAllFramesDS(SPLITS["test"], wild_degrade=False), batch_size=32, shuffle=False, num_workers=2, pin_memory=True)
test_clip_loader  = DataLoader(FFPPEvalTwoClipDS(SPLITS["test"], 8, wild_degrade=False), batch_size=4, shuffle=False, num_workers=2, pin_memory=True)

eval_cross_sets = {}
c_r, c_f = find_ds_files("celeb", subfilter="/test/")
if not c_r or not c_f:
    c_r, c_f = find_ds_files("celeb")
if c_r and c_f:
    bal_c = build_balanced_videos(c_r, c_f, extract_celebdf_vid, max_vids_per_class=500)
    print(f"Celeb-DF v2 Balanced Videos: {len(bal_c)} ({len(bal_c)//2} Real / {len(bal_c)//2} Fake)")
    eval_cross_sets["CelebDF_v2_Balanced"] = DataLoader(Video16EvalDS(bal_c), batch_size=2, shuffle=False, num_workers=2)

d_r, d_f = find_ds_files("dfdc")
if d_r and d_f:
    bal_d = build_balanced_videos(d_r, d_f, lambda n: Path(n).stem.split("_")[0], max_vids_per_class=500)
    print(f"DFDC Balanced Videos: {len(bal_d)} ({len(bal_d)//2} Real / {len(bal_d)//2} Fake)")
    eval_cross_sets["DFDC_Balanced"] = DataLoader(Video16EvalDS(bal_d), batch_size=2, shuffle=False, num_workers=2)


def run_dg_finetune(src_ckpt_name: str, out_ckpt_name: str, tag: str):
    found = list(Path("/kaggle/input").rglob(src_ckpt_name))
    assert found, f"Missing source checkpoint {src_ckpt_name}"
    ck = torch.load(found[0], map_location=device, weights_only=False)
    print(f"\n=== Starting {tag} DG Fine-Tune from {found[0]} (epoch {ck.get('epoch')}) ===")

    model = EFFResNetUnifiedV3(
        backbone_type=ck["backbone_type"],
        pretrained=False,
        use_multiscale=ck["use_multiscale"],
        use_fft=ck["use_fft"],
        use_srm=ck["use_srm"],
        use_temporal=ck["use_temporal"],
    ).to(device)
    model.load_state_dict(ck["model_state_dict"])

    ckpt_path = OUTPUT_DIR / out_ckpt_name
    bce = nn.BCEWithLogitsLoss()
    hist = []
    best_score = -1.0

    # Stage A: 4 epochs frame-level DG adaptation (updates backbone + SRM/FFT BN & gates @ bs=32)
    tr_frame_ds = FFPPTrainFrameDG(SPLITS["train"], real_frames_per_vid=7, fake_frames_per_vid=5, sbi_prob=0.14)
    tr_frame_loader = DataLoader(tr_frame_ds, batch_size=32, shuffle=True, num_workers=2, pin_memory=True, drop_last=True)

    bb_p, hd_p = [], []
    for pn, p in model.named_parameters():
        if any(k in pn for k in ["eff_stage", "res_stage", "convnext"]):
            bb_p.append(p)
        else:
            hd_p.append(p)
    opt = torch.optim.AdamW([{"params": bb_p, "lr": 2e-5}, {"params": hd_p, "lr": 8e-5}], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=4, eta_min=2e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    for ep in range(1, 5):
        model.train()
        t0 = time.time()
        tr_loss = 0.0
        for x, y in tr_frame_loader:
            x = x.to(device, non_blocking=True)
            y_s = (y.to(device, non_blocking=True).unsqueeze(1)) * 0.95 + 0.025
            opt.zero_grad()
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                out = model(x, return_dict=True)
                loss = bce(out["logits"], y_s)
                if out["aux_freq_logits"] is not None:
                    loss = loss + 0.20 * bce(out["aux_freq_logits"], y_s)
                if out["aux_srm_logits"] is not None:
                    loss = loss + 0.20 * bce(out["aux_srm_logits"], y_s)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            tr_loss += loss.item()
        sched.step()

        _, vm_clean, _ = evaluate_ffpp(model, None, val_clip_clean, eval_frames=False)
        _, vm_wild, _ = evaluate_ffpp(model, None, val_clip_wild, eval_frames=False)
        # Joint FF++ selection criterion (never touches external datasets!)
        dg_score = 0.45 * vm_clean["balanced_acc"] + 0.55 * (0.5 * vm_wild["auc_roc"] + 0.5 * vm_wild["balanced_acc"])
        af = torch.tanh(model.alpha_freq).item() if model.use_fft else 0.0
        asrm = torch.tanh(model.alpha_srm).item() if model.use_srm else 0.0
        hist.append({"stage": "frame_dg", "epoch": ep, "loss": round(tr_loss / len(tr_frame_loader), 4),
                     "val_clean": vm_clean, "val_wild": vm_wild, "dg_score": round(dg_score, 2),
                     "alpha_freq": round(af, 4), "alpha_srm": round(asrm, 4)})
        print(f"[{tag}-F] Ep {ep}/4 ({time.time()-t0:.0f}s) | Loss:{tr_loss/len(tr_frame_loader):.4f} | CleanBal:{vm_clean['balanced_acc']}% | WildAUC:{vm_wild['auc_roc']}% WildBal:{vm_wild['balanced_acc']}% WildRSpec:{vm_wild['real_spec']}% | Gates:{af:.3f}/{asrm:.3f}")
        if dg_score > best_score:
            best_score = dg_score
            torch.save({"epoch": f"F{ep}", "backbone_type": ck["backbone_type"], "use_multiscale": ck["use_multiscale"],
                        "use_fft": ck["use_fft"], "use_srm": ck["use_srm"], "use_temporal": ck["use_temporal"],
                        "model_state_dict": model.state_dict()}, ckpt_path)

    # Reload best frame-DG checkpoint before temporal alignment
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=False)["model_state_dict"])

    # Stage B: 2 epochs clip-consistent temporal alignment with frozen BN stats
    tr_clip_ds = FFPPTrainClipDG(SPLITS["train"], clip_len=8, sbi_prob=0.12)
    tr_clip_loader = DataLoader(tr_clip_ds, batch_size=4, shuffle=True, num_workers=2, pin_memory=True, drop_last=True)
    bce_clip = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([0.44 / 0.56], device=device))
    base_p, temp_p = [], []
    for pn, p in model.named_parameters():
        if "temporal_head" in pn or "beta_temp" in pn or "classifier" in pn:
            temp_p.append(p)
        else:
            base_p.append(p)
    opt_t = torch.optim.AdamW([{"params": base_p, "lr": 5e-6}, {"params": temp_p, "lr": 8e-5}], weight_decay=1e-4)
    sched_t = torch.optim.lr_scheduler.CosineAnnealingLR(opt_t, T_max=2, eta_min=1e-6)

    for ep in range(1, 3):
        model.train()
        model.freeze_all_batchnorm_eval()
        t0 = time.time()
        tr_loss = 0.0
        opt_t.zero_grad()
        for step, (x, y) in enumerate(tr_clip_loader):
            x = x.to(device, non_blocking=True)
            y_s = (y.to(device, non_blocking=True).unsqueeze(1)) * 0.95 + 0.025
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                out = model(x, return_dict=True)
                loss = bce_clip(out["logits"], y_s)
                if out["aux_freq_logits"] is not None:
                    loss = loss + 0.15 * bce_clip(out["aux_freq_logits"], y_s)
                if out["aux_srm_logits"] is not None:
                    loss = loss + 0.15 * bce_clip(out["aux_srm_logits"], y_s)
            scaler.scale(loss / 2).backward()
            if (step + 1) % 2 == 0 or (step + 1) == len(tr_clip_loader):
                scaler.unscale_(opt_t)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt_t)
                scaler.update()
                opt_t.zero_grad()
            tr_loss += loss.item()
        sched_t.step()

        _, vm_clean, _ = evaluate_ffpp(model, None, val_clip_clean, eval_frames=False)
        _, vm_wild, _ = evaluate_ffpp(model, None, val_clip_wild, eval_frames=False)
        dg_score = 0.45 * vm_clean["balanced_acc"] + 0.55 * (0.5 * vm_wild["auc_roc"] + 0.5 * vm_wild["balanced_acc"])
        bt = torch.tanh(model.beta_temp).item() if model.use_temporal else 0.0
        hist.append({"stage": "temp_dg", "epoch": ep, "loss": round(tr_loss / len(tr_clip_loader), 4),
                     "val_clean": vm_clean, "val_wild": vm_wild, "dg_score": round(dg_score, 2), "beta_temp": round(bt, 4)})
        print(f"[{tag}-T] Ep {ep}/2 ({time.time()-t0:.0f}s) | Loss:{tr_loss/len(tr_clip_loader):.4f} | CleanBal:{vm_clean['balanced_acc']}% | WildAUC:{vm_wild['auc_roc']}% WildBal:{vm_wild['balanced_acc']}% WildRSpec:{vm_wild['real_spec']}% | beta:{bt:.3f}")
        if dg_score >= best_score - 0.15:  # allow temporal-aligned ckpt if tied on val
            best_score = max(best_score, dg_score)
            torch.save({"epoch": f"T{ep}", "backbone_type": ck["backbone_type"], "use_multiscale": ck["use_multiscale"],
                        "use_fft": ck["use_fft"], "use_srm": ck["use_srm"], "use_temporal": ck["use_temporal"],
                        "model_state_dict": model.state_dict()}, ckpt_path)

    # Final Evaluation on FF++ Held-Out Test + Celeb-DF v2 + DFDC
    best_ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(best_ck["model_state_dict"])

    fm, vm, pm = evaluate_ffpp(model, test_frame_loader, test_clip_loader, eval_frames=True)
    _, vnf, _ = evaluate_ffpp(model, None, test_clip_loader, zero_fft=True, eval_frames=False)
    _, vns, _ = evaluate_ffpp(model, None, test_clip_loader, zero_srm=True, eval_frames=False)
    _, vnb, _ = evaluate_ffpp(model, None, test_clip_loader, zero_fft=True, zero_srm=True, eval_frames=False)
    ff_ab = {"no_fft_auc": vnf["auc_roc"], "no_srm_auc": vns["auc_roc"], "no_both_auc": vnb["auc_roc"]}
    print(f">>> [{tag}] FF++ TEST: VidAcc={vm['accuracy']}% | BalAcc={vm['balanced_acc']}% | AUC={vm['auc_roc']}% | RealSpec={vm['real_spec']}% | FakeRec={vm['fake_rec']}% | EER={vm['eer']}%")
    print(f">>> [{tag}] FF++ Gate Ablation: {ff_ab}")

    cross_res = {}
    for ds_name, loader in eval_cross_sets.items():
        res = eval_cross_ds(model, loader)
        r_nf = eval_cross_ds(model, loader, zero_fft=True)
        r_ns = eval_cross_ds(model, loader, zero_srm=True)
        r_nb = eval_cross_ds(model, loader, zero_fft=True, zero_srm=True)
        res["gate_ablation"] = {"no_fft_auc": r_nf["auc_roc"], "no_srm_auc": r_ns["auc_roc"], "no_both_auc": r_nb["auc_roc"]}
        cross_res[ds_name] = res
        print(f">>> [{tag}] {ds_name}: AUC={res['auc_roc']}% | BalAcc={res['balanced_acc']}% | RealSpec={res['real_spec']}% | FakeRec={res['fake_rec']}% | EER={res['eer']}% | GateAb={res['gate_ablation']}")

    del model
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "selected_epoch": best_ck["epoch"],
        "ffpp_test_frame": fm,
        "ffpp_test_video": vm,
        "ffpp_per_method": pm,
        "ffpp_gate_ablation": ff_ab,
        "cross_dataset": cross_res,
        "history": hist,
    }


summary = {}
summary["3_unified_v31_dg"] = run_dg_finetune("best_unified_v3.pth", "best_unified_v31_dg.pth", "Unified_v31_DG")
with open(OUTPUT_DIR / "v31_dg_results.json", "w") as f:
    json.dump(summary, f, indent=2)

summary["4_convnext_unified_v31_dg"] = run_dg_finetune("best_convnext_unified_v3.pth", "best_convnext_unified_v31_dg.pth", "ConvNeXt_v31_DG")
with open(OUTPUT_DIR / "v31_dg_results.json", "w") as f:
    json.dump(summary, f, indent=2)

print("ALL V3.1 DOMAIN-GENERALIZATION RUNS & EVALUATIONS COMPLETE!")'''

    cells = [
        _md(
            "# EFFResNet-Unified v3.1: Domain-Generalization Fine-Tuning & Cross-Dataset Re-Evaluation\n"
            "Warm-starts from `v3` FF++ checkpoints and fine-tunes ONLY on zero-leakage FF++ `train` using:\n"
            "- Symmetric wild-video codec/resolution degradations on Real & Fake\n"
            "- Conservative clean-boundary SBI synthesis (`~14%`, balanced 50:50 overall)\n"
            "- Clip-consistent temporal fine-tuning with frozen BN stats\n"
            "Evaluates on **FF++ Held-Out Test**, **Celeb-DF v2**, and **DFDC** with SRM/FFT gate ablations."
        ),
        _code(
            "import os, sys, time, json, random, math, re, gc\n"
            "from pathlib import Path\n"
            "from collections import defaultdict\n"
            "from typing import List, Tuple, Optional, Dict, Set, Union\n\n"
            "import cv2\n"
            "import numpy as np\n"
            "import timm\n"
            "from PIL import Image\n"
            "import torch\n"
            "import torch.nn as nn\n"
            "import torch.nn.functional as F\n"
            "from torch.utils.data import Dataset, DataLoader\n"
            "import torchvision.transforms as transforms\n"
            "import torchvision.models as models\n"
            "from torchvision.models import EfficientNet_B0_Weights, ResNet50_Weights\n"
            "from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, roc_curve, confusion_matrix\n\n"
            "def set_seed(seed=42):\n"
            "    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)\n"
            "    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)\n"
            "set_seed(42)\n"
            "device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')\n"
            "print('PyTorch:', torch.__version__, '| Device:', device)\n"
            "if torch.cuda.is_available(): print('GPU:', torch.cuda.get_device_name(0))"
        ),
        _code(dg_aug_and_ds_code),
        _code(dataset_code),
        _code(model_code),
        _code(train_and_eval_code),
    ]

    nb_path = Path("kaggle_kernel_v31_dg/effresnet_v31_dg.ipynb")
    nb_path.parent.mkdir(parents=True, exist_ok=True)
    nb_path.write_text(json.dumps(_make_nb(cells), indent=2), encoding="utf-8")

    meta = {
        "id": "ramasanju/effresnet-v3-1-domain-generalization-finetune",
        "title": "EFFResNet v3.1 Domain Generalization FineTune",
        "code_file": "effresnet_v31_dg.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": True,
        "dataset_sources": [
            "adham7elmy/faceforencispp-extracted-frames",
            "pranabr0y/celebdf-v2image-dataset",
            "itamargr/dfdc-faces-of-the-train-sample",
        ],
        "kernel_sources": ["ramasanju/effresnet-v3-ablation"],
        "competition_sources": [],
        "model_sources": [],
    }
    (nb_path.parent / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Generated: {nb_path}")


if __name__ == "__main__":
    build_v31_dg_notebook()
