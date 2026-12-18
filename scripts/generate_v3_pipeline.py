"""
Generates self-contained Kaggle notebooks for EFFResNet-Unified v3:
1. kaggle_kernel_v3_train/effresnet_v3_ablation.ipynb
   - Strict zero-leakage Union-Find FF++ Train/Val/Test split
   - Stage 1: Baseline EFFResNet-ViT (7x7, batch_size=32 frames, 10 epochs)
   - Stage 2: + 14x14 Multi-Scale FPN + Active 14x14 SRM & FFT (batch_size=32 frames, 10 epochs)
   - Stage 3: + Residual Temporal Consistency Attention (6 clip epochs w/ frozen BN stats)
   - Stage 4: ConvNeXt-Small (IN-22k) + 14x14 SRM & FFT + Temporal (8 frame + 5 clip epochs)
   - Evaluates ALL 16 frames per video on Held-Out FF++ Test + per-method breakdown + gate ablation
2. kaggle_kernel_v3_eval/cross_dataset_eval_v3.ipynb
   - Side-by-side cross-dataset eval of all 4 v3 checkpoints on Celeb-DF v2, DFDC, and CIPLab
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


def build_v3_train_notebook():
    forensic_code = _read_src("src/data/forensic_aug.py")
    dataset_code = _read_src("src/data/dataset.py").replace(
        "from .forensic_aug import ForensicTransform", "# ForensicTransform defined above"
    )
    model_code = _read_src("src/models/effresnet_v3.py")

    cells = [
        _md(
            "# EFFResNet-Unified v3: High-Accuracy Multi-Scale Spatio-Frequency + Temporal Suite\n"
            "1. **Zero-Leakage FF++ Split**: Union-Find actor clustering across Train (70%) / Val (15%) / Test (15%).\n"
            "2. **Baseline (`EFFResNet-ViT`, 7x7)**: Trained cleanly at batch_size=32 frames (1:1 Real:Fake videos).\n"
            "3. **Novelty 1 (`multiscale_forensic`, 14x14)**: Multi-scale FPN + 9-ch SRM + 6-ch FFT (Mag+Phase) @ 14x14 (196 tokens).\n"
            "4. **Novelty 2 (`unified_v3`, +Temporal)**: Residual Temporal Consistency Attention fine-tuned with frozen CNN BN stats.\n"
            "5. **Backbone Extension (`convnext_unified_v3`)**: ConvNeXt-Small (IN-22k) + 14x14 SRM/FFT + Temporal Attention."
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
        _code(forensic_code),
        _code(dataset_code),
        _code(model_code),
        _code(
            "# ── FAST FRAME & CLIP DATASETS + EVALUATION HELPERS ──────────────\n"
            "class FFPPTrainFrameDS(Dataset):\n"
            "    \"\"\"Samples `frames_per_vid` random frames per balanced video per epoch at batch_size=32.\"\"\"\n"
            "    def __init__(self, video_entries, frames_per_vid=8, light_jpeg=False):\n"
            "        self.items = [(v, i) for v in video_entries for i in range(frames_per_vid)]\n"
            "        self.tf = ForensicTransform(224, is_train=True, jpeg_prob=0.15 if light_jpeg else 0.0, degrade_prob=0.0, erase_prob=0.0)\n"
            "    def __len__(self): return len(self.items)\n"
            "    def __getitem__(self, idx):\n"
            "        v, _ = self.items[idx]\n"
            "        p = random.choice(v['frames'])\n"
            "        try: img = Image.open(p).convert('RGB')\n"
            "        except: img = Image.new('RGB', (224, 224))\n"
            "        return self.tf(img, make_sbi=False), torch.tensor(v['label'], dtype=torch.float32)\n\n"
            "class FFPPEvalAllFramesDS(Dataset):\n"
            "    \"\"\"Evaluates ALL 16 frames of every val/test video.\"\"\"\n"
            "    def __init__(self, video_entries):\n"
            "        self.items = [(p, v['label'], v['vid_id'], v['method']) for v in video_entries for p in v['frames']]\n"
            "        self.tf = ForensicTransform(224, is_train=False)\n"
            "    def __len__(self): return len(self.items)\n"
            "    def __getitem__(self, idx):\n"
            "        p, lbl, vid, meth = self.items[idx]\n"
            "        try: img = Image.open(p).convert('RGB')\n"
            "        except: img = Image.new('RGB', (224, 224))\n"
            "        return self.tf(img), torch.tensor(lbl, dtype=torch.float32), vid, meth\n\n"
            "class FFPPEvalTwoClipDS(Dataset):\n"
            "    \"\"\"Evaluates ALL 16 frames per video as 2 non-overlapping 8-frame clips (even + odd).\"\"\"\n"
            "    def __init__(self, video_entries, clip_len=8):\n"
            "        self.entries = video_entries; self.clip_len = clip_len\n"
            "        self.tf = ForensicTransform(224, is_train=False)\n"
            "    def __len__(self): return len(self.entries)\n"
            "    def __getitem__(self, idx):\n"
            "        v = self.entries[idx]; fl = v['frames']\n"
            "        c0 = [fl[i] for i in range(0, len(fl), 2)][:self.clip_len]\n"
            "        c1 = [fl[i] for i in range(1, len(fl), 2)][:self.clip_len]\n"
            "        while len(c0) < self.clip_len: c0.append(fl[len(c0) % len(fl)])\n"
            "        while len(c1) < self.clip_len: c1.append(fl[len(c1) % len(fl)])\n"
            "        def load_clip(paths):\n"
            "            imgs = []\n"
            "            for p in paths:\n"
            "                try: imgs.append(self.tf(Image.open(p).convert('RGB')))\n"
            "                except: imgs.append(self.tf(Image.new('RGB', (224, 224))))\n"
            "            return torch.stack(imgs)\n"
            "        return load_clip(c0), load_clip(c1), torch.tensor(v['label'], dtype=torch.float32), v['vid_id'], v['method']\n\n"
            "def compute_eer(y_true, y_prob):\n"
            "    if len(set(y_true)) < 2: return 50.0\n"
            "    fpr, tpr, _ = roc_curve(y_true, y_prob); fnr = 1.0 - tpr\n"
            "    idx = np.nanargmin(np.abs(fnr - fpr))\n"
            "    return round(float((fpr[idx] + fnr[idx]) / 2.0 * 100.0), 2)\n\n"
            "def compute_metrics(y_true, y_prob, thr=0.5):\n"
            "    y_true = np.asarray(y_true); y_prob = np.nan_to_num(np.asarray(y_prob), nan=0.5)\n"
            "    y_pred = (y_prob >= thr).astype(int)\n"
            "    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])\n"
            "    tn, fp, fn, tp = cm.ravel()\n"
            "    r_acc = tn / max(1, tn + fp) * 100.0; f_acc = tp / max(1, fn + tp) * 100.0\n"
            "    auc = roc_auc_score(y_true, y_prob) * 100.0 if len(set(y_true)) > 1 else 50.0\n"
            "    return {\n"
            "        'accuracy': round(accuracy_score(y_true, y_pred) * 100.0, 2),\n"
            "        'balanced_acc': round(0.5 * (r_acc + f_acc), 2),\n"
            "        'real_spec': round(r_acc, 2), 'fake_rec': round(f_acc, 2),\n"
            "        'precision': round(precision_score(y_true, y_pred, zero_division=0) * 100.0, 2),\n"
            "        'f1_score': round(f1_score(y_true, y_pred, zero_division=0) * 100.0, 2),\n"
            "        'auc_roc': round(auc, 2), 'eer': compute_eer(y_true, y_prob), 'cm': cm.tolist(),\n"
            "    }\n\n"
            "def summarize_video_results(v_lbls, v_probs, v_methods):\n"
            "    overall = compute_metrics(v_lbls, v_probs)\n"
            "    real_idx = [i for i, m in enumerate(v_methods) if m == 'real']\n"
            "    per_method = {}\n"
            "    for meth in sorted(set(v_methods)):\n"
            "        if meth == 'real': continue\n"
            "        m_idx = [i for i, m in enumerate(v_methods) if m == meth]\n"
            "        per_method[meth] = compute_metrics([v_lbls[i] for i in real_idx + m_idx], [v_probs[i] for i in real_idx + m_idx])\n"
            "    overall['avg_1to1_method_acc'] = round(float(np.mean([m['accuracy'] for m in per_method.values()])), 2)\n"
            "    return overall, per_method\n\n"
            "@torch.no_grad()\n"
            "def evaluate_model(model, frame_loader, clip_loader, zero_fft=False, zero_srm=False):\n"
            "    model.eval()\n"
            "    of = model.alpha_freq.data.clone() if model.use_fft else None\n"
            "    os_ = model.alpha_srm.data.clone() if model.use_srm else None\n"
            "    if zero_fft and model.use_fft: model.alpha_freq.data.zero_()\n"
            "    if zero_srm and model.use_srm: model.alpha_srm.data.zero_()\n"
            "    if not model.use_temporal:\n"
            "        vid_p, vid_y, vid_m = defaultdict(list), {}, {}\n"
            "        all_y, all_p = [], []\n"
            "        for x, y, vid, meth in frame_loader:\n"
            "            x = x.to(device, non_blocking=True)\n"
            "            with torch.amp.autocast('cuda', enabled=(device.type=='cuda')):\n"
            "                p = torch.sigmoid(model(x)).squeeze(1)\n"
            "            pl = p.cpu().numpy().tolist(); yl = y.numpy().tolist()\n"
            "            all_y.extend(yl); all_p.extend(pl)\n"
            "            for pr, yv, vi, me in zip(pl, yl, vid, meth):\n"
            "                vid_p[vi].append(pr); vid_y[vi] = yv; vid_m[vi] = me\n"
            "        frame_m = compute_metrics(all_y, all_p)\n"
            "        keys = sorted(vid_p.keys())\n"
            "        v_overall, v_per_m = summarize_video_results([vid_y[k] for k in keys], [float(np.mean(vid_p[k])) for k in keys], [vid_m[k] for k in keys])\n"
            "    else:\n"
            "        v_y, v_p, v_m = [], [], []\n"
            "        for c0, c1, y, _, meth in clip_loader:\n"
            "            c0, c1 = c0.to(device, non_blocking=True), c1.to(device, non_blocking=True)\n"
            "            with torch.amp.autocast('cuda', enabled=(device.type=='cuda')):\n"
            "                p0 = torch.sigmoid(model(c0)).squeeze(1)\n"
            "                p1 = torch.sigmoid(model(c1)).squeeze(1)\n"
            "                p = 0.5 * (p0 + p1)\n"
            "            v_p.extend(p.cpu().numpy().tolist()); v_y.extend(y.numpy().tolist()); v_m.extend(meth)\n"
            "        all_y, all_p = [], []\n"
            "        for x, y, _, _ in frame_loader:\n"
            "            x = x.to(device, non_blocking=True)\n"
            "            with torch.amp.autocast('cuda', enabled=(device.type=='cuda')):\n"
            "                pf = torch.sigmoid(model(x)).squeeze(1)\n"
            "            all_y.extend(y.numpy().tolist()); all_p.extend(pf.cpu().numpy().tolist())\n"
            "        frame_m = compute_metrics(all_y, all_p)\n"
            "        v_overall, v_per_m = summarize_video_results(v_y, v_p, v_m)\n"
            "    if of is not None: model.alpha_freq.data.copy_(of)\n"
            "    if os_ is not None: model.alpha_srm.data.copy_(os_)\n"
            "    return frame_m, v_overall, v_per_m"
        ),
        _code(
            "# ── RUN ALL 4 CLEAN ABLATIONS ON FF++ ────────────────────────────\n"
            "DATASET_ROOT = discover_dataset_root()\n"
            "SPLITS = create_clean_video_splits(DATASET_ROOT, max_frames_per_video=16, seed=42)\n"
            "print('Splits:', {k: len(v) for k, v in SPLITS.items()})\n\n"
            "OUTPUT_DIR = Path('/kaggle/working/output_v3')\n"
            "OUTPUT_DIR.mkdir(parents=True, exist_ok=True)\n\n"
            "val_frame_loader = DataLoader(FFPPEvalAllFramesDS(SPLITS['val']),  batch_size=32, shuffle=False, num_workers=2, pin_memory=True)\n"
            "test_frame_loader = DataLoader(FFPPEvalAllFramesDS(SPLITS['test']), batch_size=32, shuffle=False, num_workers=2, pin_memory=True)\n"
            "val_clip_loader = DataLoader(FFPPEvalTwoClipDS(SPLITS['val'], 8),  batch_size=4, shuffle=False, num_workers=2, pin_memory=True)\n"
            "test_clip_loader = DataLoader(FFPPEvalTwoClipDS(SPLITS['test'], 8), batch_size=4, shuffle=False, num_workers=2, pin_memory=True)\n\n"
            "def train_frame_stage(model, epochs, lr_backbone, lr_head, ckpt_name, light_jpeg=False):\n"
            "    tr_ds = FFPPTrainFrameDS(SPLITS['train'], frames_per_vid=8, light_jpeg=light_jpeg)\n"
            "    tr_loader = DataLoader(tr_ds, batch_size=32, shuffle=True, num_workers=2, pin_memory=True, drop_last=True)\n"
            "    bb_params, hd_params = [], []\n"
            "    for pn, p in model.named_parameters():\n"
            "        if any(k in pn for k in ['eff_stage', 'res_stage', 'convnext']): bb_params.append(p)\n"
            "        else: hd_params.append(p)\n"
            "    opt = torch.optim.AdamW([{'params': bb_params, 'lr': lr_backbone}, {'params': hd_params, 'lr': lr_head}], weight_decay=1e-4)\n"
            "    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-6)\n"
            "    scaler = torch.amp.GradScaler('cuda', enabled=(device.type=='cuda'))\n"
            "    bce = nn.BCEWithLogitsLoss()\n"
            "    best_auc, hist = 0.0, []\n"
            "    ckpt_path = OUTPUT_DIR / ckpt_name\n"
            "    for ep in range(1, epochs + 1):\n"
            "        model.train(); t0 = time.time(); tr_loss = 0.0\n"
            "        for x, y in tr_loader:\n"
            "            x = x.to(device, non_blocking=True); y_s = (y.to(device, non_blocking=True).unsqueeze(1)) * 0.95 + 0.025\n"
            "            opt.zero_grad()\n"
            "            with torch.amp.autocast('cuda', enabled=(device.type=='cuda')):\n"
            "                out = model(x, return_dict=True)\n"
            "                loss = bce(out['logits'], y_s)\n"
            "                if out['aux_freq_logits'] is not None: loss = loss + 0.15 * bce(out['aux_freq_logits'], y_s)\n"
            "                if out['aux_srm_logits'] is not None: loss = loss + 0.15 * bce(out['aux_srm_logits'], y_s)\n"
            "            scaler.scale(loss).backward(); scaler.unscale_(opt)\n"
            "            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)\n"
            "            scaler.step(opt); scaler.update(); tr_loss += loss.item()\n"
            "        sched.step()\n"
            "        fm, vm, _ = evaluate_model(model, val_frame_loader, val_clip_loader)\n"
            "        af = torch.tanh(model.alpha_freq).item() if model.use_fft else 0.0\n"
            "        asrm = torch.tanh(model.alpha_srm).item() if model.use_srm else 0.0\n"
            "        hist.append({'epoch': ep, 'loss': round(tr_loss/len(tr_loader), 4), 'val_frame': fm, 'val_video': vm, 'alpha_freq': round(af,4), 'alpha_srm': round(asrm,4)})\n"
            "        print(f'[{ckpt_name}] Ep {ep}/{epochs} ({time.time()-t0:.0f}s) | Loss:{tr_loss/len(tr_loader):.4f} | ValVidAUC:{vm[\"auc_roc\"]}% | BalAcc:{vm[\"balanced_acc\"]}% | 1:1Acc:{vm[\"avg_1to1_method_acc\"]}% | Gates:{af:.3f}/{asrm:.3f}')\n"
            "        if vm['auc_roc'] > best_auc:\n"
            "            best_auc = vm['auc_roc']\n"
            "            torch.save({'epoch': ep, 'backbone_type': model.backbone_type, 'use_multiscale': model.use_multiscale, 'use_fft': model.use_fft, 'use_srm': model.use_srm, 'use_temporal': model.use_temporal, 'model_state_dict': model.state_dict(), 'val_video': vm}, ckpt_path)\n"
            "    return ckpt_path, hist\n\n"
            "def train_temporal_stage(model, epochs, lr_main, lr_temp, ckpt_name):\n"
            "    tr_ds = FFPPClipDataset(SPLITS['train'], clip_len=8, is_train=True, sbi_prob=0.0, transform=ForensicTransform(224, is_train=True, jpeg_prob=0.15, degrade_prob=0.0, erase_prob=0.0))\n"
            "    tr_loader = DataLoader(tr_ds, batch_size=4, shuffle=True, num_workers=2, pin_memory=True, drop_last=True)\n"
            "    base_p, temp_p = [], []\n"
            "    for pn, p in model.named_parameters():\n"
            "        if 'temporal_head' in pn or 'beta_temp' in pn or 'classifier' in pn: temp_p.append(p)\n"
            "        else: base_p.append(p)\n"
            "    opt = torch.optim.AdamW([{'params': base_p, 'lr': lr_main}, {'params': temp_p, 'lr': lr_temp}], weight_decay=1e-4)\n"
            "    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-6)\n"
            "    scaler = torch.amp.GradScaler('cuda', enabled=(device.type=='cuda'))\n"
            "    bce = nn.BCEWithLogitsLoss()\n"
            "    best_auc, hist = 0.0, []\n"
            "    ckpt_path = OUTPUT_DIR / ckpt_name\n"
            "    for ep in range(1, epochs + 1):\n"
            "        model.train(); model.freeze_all_batchnorm_eval()  # Keep BN stats rock-solid!\n"
            "        t0 = time.time(); tr_loss = 0.0; opt.zero_grad()\n"
            "        for step, (x, y, _, _) in enumerate(tr_loader):\n"
            "            x = x.to(device, non_blocking=True); y_s = (y.to(device, non_blocking=True).unsqueeze(1)) * 0.95 + 0.025\n"
            "            with torch.amp.autocast('cuda', enabled=(device.type=='cuda')):\n"
            "                out = model(x, return_dict=True)\n"
            "                loss = bce(out['logits'], y_s)\n"
            "                if out['aux_freq_logits'] is not None: loss = loss + 0.10 * bce(out['aux_freq_logits'], y_s)\n"
            "                if out['aux_srm_logits'] is not None: loss = loss + 0.10 * bce(out['aux_srm_logits'], y_s)\n"
            "            scaler.scale(loss / 2).backward()\n"
            "            if (step + 1) % 2 == 0 or (step + 1) == len(tr_loader):\n"
            "                scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)\n"
            "                scaler.step(opt); scaler.update(); opt.zero_grad()\n"
            "            tr_loss += loss.item()\n"
            "        sched.step()\n"
            "        _, vm, _ = evaluate_model(model, val_frame_loader, val_clip_loader)\n"
            "        bt = torch.tanh(model.beta_temp).item()\n"
            "        hist.append({'epoch': ep, 'loss': round(tr_loss/len(tr_loader), 4), 'val_video': vm, 'beta_temp': round(bt, 4)})\n"
            "        print(f'[{ckpt_name}] Ep {ep}/{epochs} ({time.time()-t0:.0f}s) | Loss:{tr_loss/len(tr_loader):.4f} | ValVidAUC:{vm[\"auc_roc\"]}% | BalAcc:{vm[\"balanced_acc\"]}% | 1:1Acc:{vm[\"avg_1to1_method_acc\"]}% | beta:{bt:.3f}')\n"
            "        if vm['auc_roc'] > best_auc:\n"
            "            best_auc = vm['auc_roc']\n"
            "            torch.save({'epoch': ep, 'backbone_type': model.backbone_type, 'use_multiscale': model.use_multiscale, 'use_fft': model.use_fft, 'use_srm': model.use_srm, 'use_temporal': model.use_temporal, 'model_state_dict': model.state_dict(), 'val_video': vm}, ckpt_path)\n"
            "    return ckpt_path, hist\n\n"
            "def finalize_eval(name, model, ckpt_path, hist):\n"
            "    ck = torch.load(ckpt_path, map_location=device, weights_only=False)\n"
            "    model.load_state_dict(ck['model_state_dict'])\n"
            "    fm, vm, pm = evaluate_model(model, test_frame_loader, test_clip_loader)\n"
            "    ab = {}\n"
            "    if model.use_fft or model.use_srm:\n"
            "        _, vnf, _ = evaluate_model(model, test_frame_loader, test_clip_loader, zero_fft=True)\n"
            "        _, vns, _ = evaluate_model(model, test_frame_loader, test_clip_loader, zero_srm=True)\n"
            "        _, vnb, _ = evaluate_model(model, test_frame_loader, test_clip_loader, zero_fft=True, zero_srm=True)\n"
            "        ab = {'no_fft_auc': vnf['auc_roc'], 'no_srm_auc': vns['auc_roc'], 'no_both_auc': vnb['auc_roc']}\n"
            "    print(f'>>> [{name}] TEST: VidAUC={vm[\"auc_roc\"]}% | BalAcc={vm[\"balanced_acc\"]}% | 1:1AvgAcc={vm[\"avg_1to1_method_acc\"]}% | RealSpec={vm[\"real_spec\"]}% | FakeRec={vm[\"fake_rec\"]}% | EER={vm[\"eer\"]}%')\n"
            "    if ab: print('>>> Gate Ablation:', ab)\n"
            "    return {'best_epoch': ck['epoch'], 'test_frame': fm, 'test_video': vm, 'test_per_method': pm, 'gate_ablation': ab, 'history': hist}\n\n"
            "results = {}\n"
            "# 1. Baseline EFFResNet-ViT (7x7)\n"
            "m1 = EFFResNetUnifiedV3('effresnet', pretrained=True, use_multiscale=False, use_fft=False, use_srm=False, use_temporal=False).to(device)\n"
            "p1, h1 = train_frame_stage(m1, epochs=10, lr_backbone=1e-4, lr_head=2e-4, ckpt_name='best_baseline_v3.pth')\n"
            "results['1_baseline'] = finalize_eval('1_baseline', m1, p1, h1)\n"
            "with open(OUTPUT_DIR / 'v3_ablation_results.json', 'w') as f: json.dump(results, f, indent=2)\n"
            "del m1; gc.collect(); torch.cuda.empty_cache()\n\n"
            "# 2. Novelty 1: + 14x14 FPN + Active SRM & FFT\n"
            "m2 = EFFResNetUnifiedV3('effresnet', pretrained=True, use_multiscale=True, use_fft=True, use_srm=True, use_temporal=False, init_gate=0.25).to(device)\n"
            "m2.load_warmstart(torch.load(p1, map_location=device, weights_only=False)['model_state_dict'])\n"
            "p2, h2 = train_frame_stage(m2, epochs=10, lr_backbone=5e-5, lr_head=2e-4, ckpt_name='best_multiscale_forensic_v3.pth', light_jpeg=True)\n"
            "results['2_multiscale_forensic'] = finalize_eval('2_multiscale_forensic', m2, p2, h2)\n"
            "with open(OUTPUT_DIR / 'v3_ablation_results.json', 'w') as f: json.dump(results, f, indent=2)\n"
            "del m2; gc.collect(); torch.cuda.empty_cache()\n\n"
            "# 3. Novelty 2: + Residual Temporal Consistency Attention (Full EFFResNet-Unified v3)\n"
            "m3 = EFFResNetUnifiedV3('effresnet', pretrained=False, use_multiscale=True, use_fft=True, use_srm=True, use_temporal=True, init_gate=0.25).to(device)\n"
            "m3.load_warmstart(torch.load(p2, map_location=device, weights_only=False)['model_state_dict'])\n"
            "p3, h3 = train_temporal_stage(m3, epochs=6, lr_main=2e-5, lr_temp=1.5e-4, ckpt_name='best_unified_v3.pth')\n"
            "results['3_unified_v3'] = finalize_eval('3_unified_v3', m3, p3, h3)\n"
            "with open(OUTPUT_DIR / 'v3_ablation_results.json', 'w') as f: json.dump(results, f, indent=2)\n"
            "del m3; gc.collect(); torch.cuda.empty_cache()\n\n"
            "# 4. Stronger Backbone Extension: ConvNeXt-Small (IN-22k) + 14x14 SRM/FFT + Temporal\n"
            "m4_f = EFFResNetUnifiedV3('convnext', pretrained=True, use_multiscale=True, use_fft=True, use_srm=True, use_temporal=False, init_gate=0.25).to(device)\n"
            "p4_f, h4_f = train_frame_stage(m4_f, epochs=8, lr_backbone=8e-5, lr_head=2e-4, ckpt_name='best_convnext_frame_v3.pth', light_jpeg=True)\n"
            "del m4_f; gc.collect(); torch.cuda.empty_cache()\n"
            "m4 = EFFResNetUnifiedV3('convnext', pretrained=False, use_multiscale=True, use_fft=True, use_srm=True, use_temporal=True, init_gate=0.25).to(device)\n"
            "m4.load_warmstart(torch.load(p4_f, map_location=device, weights_only=False)['model_state_dict'])\n"
            "p4, h4_t = train_temporal_stage(m4, epochs=5, lr_main=2e-5, lr_temp=1.5e-4, ckpt_name='best_convnext_unified_v3.pth')\n"
            "results['4_convnext_unified_v3'] = finalize_eval('4_convnext_unified_v3', m4, p4, h4_f + h4_t)\n"
            "with open(OUTPUT_DIR / 'v3_ablation_results.json', 'w') as f: json.dump(results, f, indent=2)\n"
            "del m4; gc.collect(); torch.cuda.empty_cache()\n"
            "print('ALL V3 ABLATIONS COMPLETE!')"
        ),
    ]

    nb_path = Path("kaggle_kernel_v3_train/effresnet_v3_ablation.ipynb")
    nb_path.parent.mkdir(parents=True, exist_ok=True)
    nb_path.write_text(json.dumps(_make_nb(cells), indent=2), encoding="utf-8")

    meta = {
        "id": "ramasanju/effresnet-v3-ablation",
        "title": "EFFResNet v3 Ablation",
        "code_file": "effresnet_v3_ablation.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": True,
        "dataset_sources": ["adham7elmy/faceforencispp-extracted-frames"],
        "kernel_sources": [],
        "competition_sources": [],
        "model_sources": [],
    }
    (nb_path.parent / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Generated: {nb_path}")


def build_v3_cross_eval_notebook():
    model_code = _read_src("src/models/effresnet_v3.py")
    cells = [
        _md(
            "# EFFResNet-Unified v3: Cross-Dataset Zero-Shot Evaluation (Celeb-DF v2 & DFDC)\n"
            "Evaluates all 4 v3 checkpoints (`1_baseline`, `2_multiscale_forensic`, `3_unified_v3`, `4_convnext_unified_v3`)\n"
            "side-by-side on unseen **Celeb-DF v2** and **DFDC** with balanced video metrics, EER, and gate ablations."
        ),
        _code(
            "import os, time, json, random, math, re\n"
            "from pathlib import Path\n"
            "from collections import defaultdict\n"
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
            "device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')\n"
            "print('PyTorch:', torch.__version__, '| Device:', device)"
        ),
        _code(model_code),
        _code(
            "# ── DATASET & METRIC HELPERS (CELEB-DF V2 & DFDC ONLY) ───────────\n"
            "def compute_metrics(y_true, y_prob, thr=0.5):\n"
            "    y_true = np.asarray(y_true); y_prob = np.nan_to_num(np.asarray(y_prob), nan=0.5)\n"
            "    y_pred = (y_prob >= thr).astype(int)\n"
            "    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])\n"
            "    tn, fp, fn, tp = cm.ravel()\n"
            "    real_acc = tn / max(1, tn + fp) * 100.0\n"
            "    fake_acc = tp / max(1, fn + tp) * 100.0\n"
            "    fpr, tpr, _ = roc_curve(y_true, y_prob); fnr = 1.0 - tpr\n"
            "    eer = float((fpr[np.nanargmin(np.abs(fnr - fpr))] + fnr[np.nanargmin(np.abs(fnr - fpr))]) / 2.0 * 100.0)\n"
            "    return {\n"
            "        'accuracy': round(accuracy_score(y_true, y_pred) * 100.0, 2),\n"
            "        'balanced_acc': round(0.5 * (real_acc + fake_acc), 2),\n"
            "        'real_spec': round(real_acc, 2),\n"
            "        'fake_rec': round(fake_acc, 2),\n"
            "        'precision': round(precision_score(y_true, y_pred, zero_division=0) * 100.0, 2),\n"
            "        'f1_score': round(f1_score(y_true, y_pred, zero_division=0) * 100.0, 2),\n"
            "        'auc_roc': round(roc_auc_score(y_true, y_prob) * 100.0, 2),\n"
            "        'eer': round(eer, 2),\n"
            "        'cm': cm.tolist(),\n"
            "    }\n\n"
            "def extract_celebdf_vid(filename: str) -> str:\n"
            "    stem = Path(filename).stem\n"
            "    for sep in ['_frame', '_face']:\n"
            "        if sep in stem: return stem.split(sep)[0]\n"
            "    parts = stem.split('_')\n"
            "    if len(parts) >= 4 and parts[0].startswith('id') and parts[1].startswith('id'):\n"
            "        return '_'.join(parts[:3])\n"
            "    if len(parts) >= 3 and parts[0].startswith('id'):\n"
            "        return '_'.join(parts[:2])\n"
            "    return parts[0] if len(parts) >= 2 else stem\n\n"
            "def find_ds_files(keyword, subfilter=None):\n"
            "    reals, fakes = [], []\n"
            "    for p in Path('/kaggle/input').rglob('*.*'):\n"
            "        if p.suffix.lower() in ['.jpg', '.png', '.jpeg'] and keyword in str(p).lower():\n"
            "            pl = str(p).lower()\n"
            "            if subfilter and subfilter not in pl: continue\n"
            "            if 'real' in p.parent.name.lower() or '/real/' in pl: reals.append(p)\n"
            "            elif 'fake' in p.parent.name.lower() or '/fake/' in pl: fakes.append(p)\n"
            "    return reals, fakes\n\n"
            "def build_balanced_videos(real_files, fake_files, vid_fn, max_vids_per_class=500, seed=42):\n"
            "    rng = random.Random(seed)\n"
            "    def group(files, label):\n"
            "        d = defaultdict(list)\n"
            "        for p in sorted(files): d[vid_fn(p.name)].append(str(p))\n"
            "        keys = sorted(d.keys())\n"
            "        if len(keys) > max_vids_per_class:\n"
            "            rng.shuffle(keys); keys = keys[:max_vids_per_class]\n"
            "        return [(k, sorted(d[k]), label) for k in keys]\n"
            "    r_v = group(real_files, 0); f_v = group(fake_files, 1)\n"
            "    n_bal = min(len(r_v), len(f_v))\n"
            "    return r_v[:n_bal] + f_v[:n_bal]\n\n"
            "class Video16EvalDS(Dataset):\n"
            "    def __init__(self, vids, max_frames=16):\n"
            "        self.vids = vids; self.max_frames = max_frames\n"
            "        self.tf = transforms.Compose([transforms.Resize((224,224)), transforms.ToTensor(), transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])])\n"
            "    def __len__(self): return len(self.vids)\n"
            "    def __getitem__(self, idx):\n"
            "        vid, fl, lbl = self.vids[idx]\n"
            "        if len(fl) >= self.max_frames:\n"
            "            step = len(fl) / self.max_frames\n"
            "            chosen = [fl[min(len(fl)-1, int(k*step))] for k in range(self.max_frames)]\n"
            "        else:\n"
            "            chosen = [fl[k % len(fl)] for k in range(self.max_frames)]\n"
            "        imgs = []\n"
            "        for p in chosen:\n"
            "            try: imgs.append(self.tf(Image.open(p).convert('RGB')))\n"
            "            except: imgs.append(self.tf(Image.new('RGB', (224, 224))))\n"
            "        return torch.stack(imgs), torch.tensor(lbl, dtype=torch.float32), vid  # (16, 3, 224, 224)\n\n"
            "@torch.no_grad()\n"
            "def eval_video_ds(model, loader, use_temporal, zero_fft=False, zero_srm=False):\n"
            "    model.eval()\n"
            "    of = model.alpha_freq.data.clone() if model.use_fft else None\n"
            "    os_ = model.alpha_srm.data.clone() if model.use_srm else None\n"
            "    if zero_fft and model.use_fft: model.alpha_freq.data.zero_()\n"
            "    if zero_srm and model.use_srm: model.alpha_srm.data.zero_()\n"
            "    ys, ps = [], []\n"
            "    for x16, y, _ in loader:\n"
            "        x16 = x16.to(device, non_blocking=True)  # (B, 16, 3, 224, 224)\n"
            "        B = x16.size(0)\n"
            "        with torch.amp.autocast('cuda', enabled=(device.type=='cuda')):\n"
            "            if use_temporal:\n"
            "                c0 = x16[:, 0::2]  # (B, 8, ...)\n"
            "                c1 = x16[:, 1::2]  # (B, 8, ...)\n"
            "                p = 0.5 * (torch.sigmoid(model(c0)).squeeze(1) + torch.sigmoid(model(c1)).squeeze(1))\n"
            "            else:\n"
            "                p = torch.sigmoid(model(x16.view(B * 16, 3, 224, 224))).view(B, 16).mean(dim=1)\n"
            "        ps.extend(p.cpu().numpy().tolist()); ys.extend(y.numpy().tolist())\n"
            "    if of is not None: model.alpha_freq.data.copy_(of)\n"
            "    if os_ is not None: model.alpha_srm.data.copy_(os_)\n"
            "    return compute_metrics(ys, ps)"
        ),
        _code(
            "# ── EXECUTE BENCHMARK ON CELEB-DF V2 & DFDC ──────────────────────\n"
            "ckpt_names = ['best_baseline_v3.pth', 'best_multiscale_forensic_v3.pth', 'best_unified_v3.pth', 'best_convnext_unified_v3.pth']\n"
            "ckpts = []\n"
            "for cname in ckpt_names:\n"
            "    found = list(Path('/kaggle/input').rglob(cname))\n"
            "    if found: ckpts.append(found[0])\n"
            "print('Discovered v3 checkpoints:', [p.name for p in ckpts])\n\n"
            "eval_sets = {}\n"
            "c_r, c_f = find_ds_files('celeb', subfilter='/test/')\n"
            "if not c_r or not c_f:\n"
            "    c_r, c_f = find_ds_files('celeb')\n"
            "if c_r and c_f:\n"
            "    bal_c = build_balanced_videos(c_r, c_f, extract_celebdf_vid, max_vids_per_class=500)\n"
            "    print(f'Celeb-DF v2 Balanced Videos: {len(bal_c)} ({len(bal_c)//2} Real / {len(bal_c)//2} Fake)')\n"
            "    eval_sets['CelebDF_v2_Balanced'] = DataLoader(Video16EvalDS(bal_c), batch_size=2, shuffle=False, num_workers=2)\n\n"
            "d_r, d_f = find_ds_files('dfdc')\n"
            "if d_r and d_f:\n"
            "    bal_d = build_balanced_videos(d_r, d_f, lambda n: Path(n).stem.split('_')[0], max_vids_per_class=500)\n"
            "    print(f'DFDC Balanced Videos: {len(bal_d)} ({len(bal_d)//2} Real / {len(bal_d)//2} Fake)')\n"
            "    eval_sets['DFDC_Balanced'] = DataLoader(Video16EvalDS(bal_d), batch_size=2, shuffle=False, num_workers=2)\n\n"
            "report = {}\n"
            "for cp in ckpts:\n"
            "    ck = torch.load(cp, map_location=device, weights_only=False)\n"
            "    m = EFFResNetUnifiedV3(\n"
            "        backbone_type=ck['backbone_type'], pretrained=False,\n"
            "        use_multiscale=ck['use_multiscale'], use_fft=ck['use_fft'],\n"
            "        use_srm=ck['use_srm'], use_temporal=ck['use_temporal']\n"
            "    ).to(device)\n"
            "    m.load_state_dict(ck['model_state_dict'])\n"
            "    name = cp.stem\n"
            "    report[name] = {}\n"
            "    for ds_name, loader in eval_sets.items():\n"
            "        res = eval_video_ds(m, loader, ck['use_temporal'])\n"
            "        ab = {}\n"
            "        if ck['use_fft'] or ck['use_srm']:\n"
            "            r_nf = eval_video_ds(m, loader, ck['use_temporal'], zero_fft=True)\n"
            "            r_ns = eval_video_ds(m, loader, ck['use_temporal'], zero_srm=True)\n"
            "            r_nb = eval_video_ds(m, loader, ck['use_temporal'], zero_fft=True, zero_srm=True)\n"
            "            ab = {'no_fft_auc': r_nf['auc_roc'], 'no_srm_auc': r_ns['auc_roc'], 'no_both_auc': r_nb['auc_roc']}\n"
            "        res['gate_ablation'] = ab\n"
            "        report[name][ds_name] = res\n"
            "        print(f'[{name}] on {ds_name}: AUC={res[\"auc_roc\"]}% | BalAcc={res[\"balanced_acc\"]}% | RealSpec={res[\"real_spec\"]}% | FakeRec={res[\"fake_rec\"]}% | EER={res[\"eer\"]}%')\n"
            "        if ab: print('   -> Gate Ablation:', ab)\n\n"
            "out_dir = Path('/kaggle/working/output_cross_v3')\n"
            "out_dir.mkdir(parents=True, exist_ok=True)\n"
            "with open(out_dir / 'cross_dataset_v3_summary.json', 'w') as f:\n"
            "    json.dump(report, f, indent=2)\n"
            "print('Saved cross_dataset_v3_summary.json')"
        ),
    ]

    nb_path = Path("kaggle_kernel_v3_eval/cross_dataset_eval_v3.ipynb")
    nb_path.parent.mkdir(parents=True, exist_ok=True)
    nb_path.write_text(json.dumps(_make_nb(cells), indent=2), encoding="utf-8")

    meta = {
        "id": "ramasanju/effresnet-v3-cross-dataset-eval",
        "title": "EFFResNet v3 Cross Dataset Eval",
        "code_file": "cross_dataset_eval_v3.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": True,
        "dataset_sources": [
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
    build_v3_train_notebook()
    build_v3_cross_eval_notebook()
