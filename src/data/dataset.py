"""
Dataset module for FaceForensics++ extracted face frames.
Provides:
1. Strict zero-leakage actor/source-cluster Train / Val / Test splitting via Union-Find.
2. Video-clip dataset (FFPPClipDataset) with optional Self-Blended Image (SBI) pseudo-fake synthesis.
3. Backward-compatible single-frame helpers (`FaceForensicsFramesDataset`, `create_manifest`, `get_transforms`).
"""

import re
from pathlib import Path
from typing import List, Tuple, Optional, Dict, Set
from collections import defaultdict
import random
from PIL import Image
import torch
from torch.utils.data import Dataset
import torchvision.transforms as transforms

from .forensic_aug import ForensicTransform


def _extract_actor_ids(folder_name: str) -> Set[str]:
    """
    Extract constituent source actor/video IDs from a FF++ folder name.
    Examples:
        '000' -> {'000'}
        '000_003' -> {'000', '003'}
        'Deepfakes_000_003' -> {'000', '003'}
    """
    tokens = re.findall(r"\d+", folder_name)
    if tokens:
        return set(tokens)
    return {folder_name}


class _UnionFind:
    def __init__(self):
        self.parent: Dict[str, str] = {}

    def find(self, x: str) -> str:
        if x not in self.parent:
            self.parent[x] = x
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def discover_dataset_root(candidate_roots: Optional[List[str]] = None) -> Path:
    """Find the valid FaceForensics++ dataset root path."""
    default_candidates = [
        "/kaggle/input/faceforencispp-extracted-frames",
        "/kaggle/input/datasets/adham7elmy/faceforencispp-extracted-frames",
        "/kaggle/input/faceforensics-extracted-frames",
        "./sample_dataset",
    ]
    if candidate_roots:
        default_candidates = candidate_roots + default_candidates

    for c in default_candidates:
        p = Path(c)
        if p.exists() and (p / "real").exists():
            return p

    kaggle_input = Path("/kaggle/input")
    if kaggle_input.exists():
        for sub in kaggle_input.rglob("real"):
            if sub.is_dir() and (sub.parent / "fake").exists():
                return sub.parent

    raise FileNotFoundError("Could not locate FaceForensics++ dataset directory with 'real' and 'fake' folders.")


def collect_ffpp_videos(dataset_root: Path) -> Tuple[Dict[str, dict], Dict[str, dict]]:
    """
    Scan dataset_root/real and dataset_root/fake into video dictionaries.
    Returns (real_videos, fake_videos) where each entry maps vid_key -> {'frames': [...], 'method': str, 'actors': set}.
    """
    real_dir = dataset_root / "real"
    fake_dir = dataset_root / "fake"
    exts = {".png", ".jpg", ".jpeg"}

    real_videos: Dict[str, dict] = {}
    if real_dir.exists():
        for vid_folder in sorted(real_dir.iterdir()):
            if vid_folder.is_dir():
                frames = sorted(str(p) for p in vid_folder.iterdir() if p.suffix.lower() in exts)
                if frames:
                    real_videos[f"real_{vid_folder.name}"] = {
                        "frames": frames,
                        "method": "real",
                        "label": 0,
                        "actors": _extract_actor_ids(vid_folder.name),
                    }

    fake_videos: Dict[str, dict] = {}
    if fake_dir.exists():
        for method in sorted(fake_dir.iterdir()):
            if method.is_dir():
                for vid_folder in sorted(method.iterdir()):
                    if vid_folder.is_dir():
                        frames = sorted(str(p) for p in vid_folder.iterdir() if p.suffix.lower() in exts)
                        if frames:
                            key = f"{method.name}_{vid_folder.name}"
                            fake_videos[key] = {
                                "frames": frames,
                                "method": method.name,
                                "label": 1,
                                "actors": _extract_actor_ids(vid_folder.name),
                            }

    return real_videos, fake_videos


def _sample_uniform_frames(frames: List[str], max_frames: int) -> List[str]:
    if len(frames) <= max_frames:
        return list(frames)
    step = len(frames) / max_frames
    return [frames[int(i * step)] for i in range(max_frames)]


def create_clean_video_splits(
    dataset_root: Path,
    max_frames_per_video: int = 16,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    seed: int = 42,
    balance_train_videos: bool = True,
) -> Dict[str, List[dict]]:
    """
    Build Train / Val / Test splits at the video level with ZERO actor/source-ID overlap.
    Uses Union-Find connected components across all real and fake video pairs so that
    any actor ID appearing in train NEVER appears in val or test.

    Returns dict with keys 'train', 'val', 'test', each a list of video dicts:
        {'vid_id': str, 'frames': List[str], 'label': int, 'method': str}
    """
    rng = random.Random(seed)
    real_videos, fake_videos = collect_ffpp_videos(dataset_root)

    all_videos = {}
    all_videos.update(real_videos)
    all_videos.update(fake_videos)

    uf = _UnionFind()
    for info in all_videos.values():
        actors = sorted(info["actors"])
        for a in actors[1:]:
            uf.union(actors[0], a)
        if actors:
            uf.find(actors[0])

    clusters: Dict[str, List[str]] = defaultdict(list)
    for vid_id, info in all_videos.items():
        rep = uf.find(sorted(info["actors"])[0])
        clusters[rep].append(vid_id)

    cluster_keys = sorted(clusters.keys())
    rng.shuffle(cluster_keys)

    n_total = len(cluster_keys)
    n_train = int(n_total * train_ratio)
    n_val = max(1, int(n_total * val_ratio))

    train_clusters = cluster_keys[:n_train]
    val_clusters = cluster_keys[n_train : n_train + n_val]
    test_clusters = cluster_keys[n_train + n_val :]

    def collect_split(c_keys: List[str]) -> List[dict]:
        entries = []
        for ck in c_keys:
            for vid_id in sorted(clusters[ck]):
                info = all_videos[vid_id]
                chosen = _sample_uniform_frames(info["frames"], max_frames_per_video)
                entries.append({
                    "vid_id": vid_id,
                    "frames": chosen,
                    "label": info["label"],
                    "method": info["method"],
                    "actors": info["actors"],
                })
        return entries

    train_vids = collect_split(train_clusters)
    val_vids = collect_split(val_clusters)
    test_vids = collect_split(test_clusters)

    # Verify zero actor leakage across all three splits
    tr_actors = {a for v in train_vids for a in v["actors"]}
    va_actors = {a for v in val_vids for a in v["actors"]}
    te_actors = {a for v in test_vids for a in v["actors"]}
    assert tr_actors.isdisjoint(va_actors), "Actor leakage detected between train and val!"
    assert tr_actors.isdisjoint(te_actors), "Actor leakage detected between train and test!"
    assert va_actors.isdisjoint(te_actors), "Actor leakage detected between val and test!"

    if balance_train_videos:
        tr_real = [v for v in train_vids if v["label"] == 0]
        tr_fake = [v for v in train_vids if v["label"] == 1]
        # Stratify fake videos evenly across manipulation methods up to 2x real count
        by_method: Dict[str, List[dict]] = defaultdict(list)
        for v in tr_fake:
            by_method[v["method"]].append(v)
        per_method = max(1, (len(tr_real) * 2) // max(1, len(by_method)))
        balanced_fake = []
        for m_name in sorted(by_method.keys()):
            pool = by_method[m_name]
            rng.shuffle(pool)
            balanced_fake.extend(pool[:per_method])
        # Repeat real videos 2x so Real:Fake is 1:1 (~2800 balanced clips/epoch)
        balanced_real = tr_real + [dict(v, vid_id=f"{v['vid_id']}_rep") for v in tr_real]
        train_vids = balanced_real + balanced_fake

    rng.shuffle(train_vids)
    return {"train": train_vids, "val": val_vids, "test": test_vids}


class FFPPClipDataset(Dataset):
    """
    Video-clip dataset returning (T, 3, H, W) clips for Temporal Consistency training/eval,
    with optional dynamic Self-Blended Image (SBI) pseudo-fake synthesis on Real clips.
    When clip_len == 1, operates on individual frames and returns (3, H, W).
    """
    def __init__(
        self,
        video_entries: List[dict],
        clip_len: int = 8,
        is_train: bool = True,
        sbi_prob: float = 0.35,
        transform: Optional[ForensicTransform] = None,
    ):
        self.clip_len = clip_len
        self.is_train = is_train
        self.sbi_prob = sbi_prob if is_train else 0.0
        self.transform = transform or ForensicTransform(image_size=224, is_train=is_train)

        if clip_len == 1:
            self.items = [
                (frame_path, v["label"], v["vid_id"], v["method"])
                for v in video_entries
                for frame_path in v["frames"]
            ]
        else:
            self.items = video_entries

    def __len__(self) -> int:
        return len(self.items)

    def _load_pil(self, path: str) -> Image.Image:
        try:
            return Image.open(path).convert("RGB")
        except Exception:
            return Image.new("RGB", (224, 224), (0, 0, 0))

    def __getitem__(self, idx: int):
        if self.clip_len == 1:
            path, label, vid_id, method = self.items[idx]
            make_sbi = (label == 0) and (random.random() < self.sbi_prob)
            if make_sbi:
                label = 1
                method = "SBI_PseudoFake"
            tensor = self.transform(self._load_pil(path), make_sbi=make_sbi)
            return tensor, torch.tensor(label, dtype=torch.float32), vid_id, method

        entry = self.items[idx]
        frames = entry["frames"]
        label = entry["label"]
        vid_id = entry["vid_id"]
        method = entry["method"]

        if len(frames) >= self.clip_len:
            if self.is_train:
                start = random.randint(0, len(frames) - self.clip_len)
                chosen = frames[start : start + self.clip_len]
            else:
                step = len(frames) / self.clip_len
                chosen = [frames[int(i * step)] for i in range(self.clip_len)]
        else:
            # Pad by repeating frames evenly if video has fewer than clip_len frames
            chosen = [frames[i % len(frames)] for i in range(self.clip_len)]

        make_sbi = (label == 0) and (random.random() < self.sbi_prob)
        if make_sbi:
            label = 1
            method = "SBI_PseudoFake"

        clip_flip = random.random() < 0.5 if self.is_train else False
        clip_tensors = [
            self.transform(self._load_pil(p), make_sbi=make_sbi, flip=clip_flip)
            for p in chosen
        ]
        clip_tensor = torch.stack(clip_tensors, dim=0)  # (T, 3, H, W)
        return clip_tensor, torch.tensor(label, dtype=torch.float32), vid_id, method


# ── BACKWARD-COMPATIBLE SINGLE-FRAME API ─────────────────────────────────────
class FaceForensicsFramesDataset(Dataset):
    """Legacy single-frame dataset kept for compatibility with existing scripts."""
    def __init__(self, samples: List[Tuple[str, int]], transform: Optional[transforms.Compose] = None, sequence_len: int = 1):
        self.samples = samples
        self.transform = transform
        self.sequence_len = sequence_len

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        path, label = self.samples[idx]
        try:
            image = Image.open(path).convert("RGB")
        except Exception:
            image = Image.new("RGB", (224, 224), (0, 0, 0))
        tensor = self.transform(image) if self.transform is not None else transforms.ToTensor()(image)
        return tensor, torch.tensor(label, dtype=torch.float32)


def create_manifest(
    dataset_root: Path,
    max_frames_per_video: int = 10,
    val_split: float = 0.2,
    seed: int = 42,
    balance_classes: bool = True,
) -> Tuple[List[Tuple[str, int]], List[Tuple[str, int]]]:
    """Legacy manifest builder updated to use leak-free actor clustering."""
    splits = create_clean_video_splits(
        dataset_root,
        max_frames_per_video=max_frames_per_video,
        train_ratio=1.0 - val_split,
        val_ratio=val_split,
        seed=seed,
        balance_train_videos=balance_classes,
    )
    tr = [(p, v["label"]) for v in splits["train"] for p in v["frames"]]
    va = [(p, v["label"]) for v in splits["val"] + splits["test"] for p in v["frames"]]
    return tr, va


def get_transforms(image_size: int = 224) -> Tuple[transforms.Compose, transforms.Compose]:
    train_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    val_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    return train_transform, val_transform
