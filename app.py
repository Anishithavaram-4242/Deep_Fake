"""
EFFResNetUnifiedV3 — Streamlit Deepfake Video Detector
=====================================================
Interactive UI to upload any video (MP4/AVI/MOV/MKV/WEBM), detect faces,
extract temporal clips, run EFFResNetUnifiedV3 / v3.1 DG inference, and
visualize per-frame probabilities alongside SRM & 2D-FFT forensic signals.

Launch:
    streamlit run app.py
"""

import json
import math
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import plotly.graph_objects as go
import streamlit as st
import torch
import torchvision.transforms as transforms
from PIL import Image

from src.models.effresnet_v3 import EFFResNetUnifiedV3, get_srm_filters


# ---------------------------------------------------------------------------
# Configuration & Verified Model Registry
# ---------------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parent

MODEL_REGISTRY: Dict[str, dict] = {
    "ConvNeXt-Unified v3.1 DG (Recommended — Best Cross-Dataset)": {
        "path": ROOT_DIR / "kernel_outputs_v31_dg" / "output_v31" / "best_convnext_unified_v31_dg.pth",
        "subtitle": "59.15M params • FF++ 95.44% Acc / 98.72% AUC • DFDC 84.07% AUC (86.84% RealSpec) • Celeb-DF 78.70% AUC",
        "recommended": True,
    },
    "ConvNeXt-Unified v3 (Clean FF++ Peak Accuracy)": {
        "path": ROOT_DIR / "kernel_outputs_v3_train" / "output_v3" / "best_convnext_unified_v3.pth",
        "subtitle": "59.15M params • FF++ Peak 96.33% Acc / 99.18% AUC • Celeb-DF 78.91% AUC (sensitive to heavy DFDC compression)",
        "recommended": False,
    },
    "Unified v3.1 DG (EfficientNet-B0 + ResNet-50)": {
        "path": ROOT_DIR / "kernel_outputs_v31_dg" / "output_v31" / "best_unified_v31_dg.pth",
        "subtitle": "37.64M params • FF++ 94.67% Acc / 98.92% AUC • DFDC 72.22% AUC • Faster on CPU",
        "recommended": False,
    },
}

SAMPLE_DATA_DIR = ROOT_DIR / "sample_data"


def get_sample_videos() -> Dict[str, Path]:
    """Discover sample videos in sample_data/ (and sample_videos/ if present)."""
    found: Dict[str, Path] = {}
    for folder in [SAMPLE_DATA_DIR, ROOT_DIR / "sample_videos"]:
        if not folder.exists():
            continue
        for p in sorted(folder.rglob("*.mp4")):
            rel = p.relative_to(folder).as_posix()
            found[rel] = p
    return found

EVAL_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BILINEAR),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


# ---------------------------------------------------------------------------
# Cached Model & Face Detector Loaders
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading deepfake detection model...")
def load_detector_model(ckpt_path_str: str) -> Tuple[EFFResNetUnifiedV3, torch.device, dict]:
    """Load EFFResNetUnifiedV3 checkpoint once and cache across interactions."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_path = Path(ckpt_path_str)
    try:
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    except TypeError:
        ck = torch.load(ckpt_path, map_location=device)

    model = EFFResNetUnifiedV3(
        backbone_type=ck["backbone_type"],
        pretrained=False,
        use_multiscale=ck["use_multiscale"],
        use_fft=ck["use_fft"],
        use_srm=ck["use_srm"],
        use_temporal=ck["use_temporal"],
    ).to(device)
    model.load_state_dict(ck["model_state_dict"])
    model.eval()

    meta = {
        "epoch": ck.get("epoch", "?"),
        "backbone_type": ck["backbone_type"],
        "params_m": round(sum(p.numel() for p in model.parameters()) / 1e6, 2),
        "alpha_freq": round(float(torch.tanh(model.alpha_freq).item()), 4) if model.use_fft else 0.0,
        "alpha_srm": round(float(torch.tanh(model.alpha_srm).item()), 4) if model.use_srm else 0.0,
        "beta_temp": round(float(torch.tanh(model.beta_temp).item()), 4) if model.use_temporal else 0.0,
    }
    return model, device, meta


@st.cache_resource
def load_face_cascades() -> List[cv2.CascadeClassifier]:
    """Load OpenCV Haar cascades ordered from most accurate to broad fallback."""
    names = ["haarcascade_frontalface_alt2.xml", "haarcascade_frontalface_default.xml"]
    cascades = []
    for name in names:
        clf = cv2.CascadeClassifier(cv2.data.haarcascades + name)
        if not clf.empty():
            cascades.append(clf)
    return cascades


# ---------------------------------------------------------------------------
# Video Frame Sampling & Square Face Cropping
# ---------------------------------------------------------------------------
def _expand_square_crop(rgb: np.ndarray, box: Tuple[int, int, int, int], margin: float) -> Image.Image:
    """Crop a square region centered slightly upward around (x, y, w, h) to keep forehead & blending seams."""
    x, y, w, h = box
    H, W = rgb.shape[:2]
    side = int(max(w, h) * (1.0 + 2.0 * margin))
    cx = x + w // 2
    cy = y + int(h * 0.46)
    x1 = max(0, cx - side // 2)
    y1 = max(0, cy - side // 2)
    x2 = min(W, x1 + side)
    y2 = min(H, y1 + side)
    # Shift window if clipped at boundary to preserve squareness when possible
    if x2 - x1 < side and W >= side:
        x1 = max(0, W - side)
        x2 = x1 + side
    if y2 - y1 < side and H >= side:
        y1 = max(0, H - side)
        y2 = y1 + side
    return Image.fromarray(rgb[y1:y2, x1:x2])


def _center_square_crop(rgb: np.ndarray) -> Image.Image:
    H, W = rgb.shape[:2]
    side = min(H, W)
    y1 = (H - side) // 2
    x1 = (W - side) // 2
    return Image.fromarray(rgb[y1:y1 + side, x1:x1 + side])


def extract_video_faces(
    video_path: str,
    num_frames: int = 16,
    crop_face: bool = True,
    margin: float = 0.32,
) -> dict:
    """
    Uniformly sample `num_frames` from video, detect & track the primary face,
    and return cropped PIL images + metadata.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Could not open video file: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    if total_frames <= 0:
        # Fallback sequential read when container header lacks frame count
        all_rgb = []
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            all_rgb.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        cap.release()
        total_frames = len(all_rgb)
        if total_frames == 0:
            raise ValueError("Video contains 0 readable frames.")
        step = max(1.0, total_frames / num_frames)
        chosen_idx = [min(total_frames - 1, int(i * step)) for i in range(num_frames)]
        raw_frames = [(idx, all_rgb[idx]) for idx in chosen_idx]
    else:
        step = total_frames / num_frames
        chosen_idx = [min(total_frames - 1, int(i * step)) for i in range(num_frames)]
        target_set = set(chosen_idx)
        decoded: Dict[int, np.ndarray] = {}
        idx = 0
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            if idx in target_set:
                decoded[idx] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            idx += 1
        cap.release()
        if not decoded:
            raise ValueError("Failed to decode frames from video.")
        raw_frames = [(i, decoded[i]) for i in chosen_idx if i in decoded]

    cascades = load_face_cascades() if crop_face else []
    cropped_faces: List[Image.Image] = []
    timestamps: List[float] = []
    frame_indices: List[int] = []
    detect_flags: List[bool] = []
    last_box: Optional[Tuple[int, int, int, int]] = None

    for f_idx, rgb in raw_frames:
        timestamps.append(round(f_idx / fps, 2) if fps > 0 else float(f_idx))
        frame_indices.append(f_idx)
        if not crop_face:
            cropped_faces.append(Image.fromarray(rgb))
            detect_flags.append(True)
            continue

        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        min_side = max(40, min(rgb.shape[:2]) // 10)
        box = None
        for clf in cascades:
            faces = clf.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(min_side, min_side))
            if len(faces) > 0:
                x, y, w, h = max(faces, key=lambda b: int(b[2]) * int(b[3]))
                box = (int(x), int(y), int(w), int(h))
                break

        if box is not None:
            last_box = box
            cropped_faces.append(_expand_square_crop(rgb, box, margin=margin))
            detect_flags.append(True)
        elif last_box is not None:
            # Temporal box fallback if face briefly blurs or turns
            cropped_faces.append(_expand_square_crop(rgb, last_box, margin=margin))
            detect_flags.append(False)
        else:
            cropped_faces.append(_center_square_crop(rgb))
            detect_flags.append(False)

    duration = (total_frames / fps) if fps > 0 else 0.0
    return {
        "faces": cropped_faces,
        "timestamps": timestamps,
        "frame_indices": frame_indices,
        "faces_detected": detect_flags,
        "video_info": {
            "total_frames": total_frames,
            "fps": round(fps, 2),
            "duration_sec": round(duration, 2),
            "resolution": f"{width}x{height}",
            "sampled_frames": len(cropped_faces),
            "detected_face_count": sum(detect_flags),
        },
    }


# ---------------------------------------------------------------------------
# Inference Engine (Matches Paper Protocol Bit-for-Bit Without Duplicate Runs)
# ---------------------------------------------------------------------------
@torch.no_grad()
def predict_video(
    model: EFFResNetUnifiedV3,
    device: torch.device,
    faces: List[Image.Image],
    threshold: float = 0.50,
) -> dict:
    """
    Runs EFFResNetUnifiedV3 once via `extract_frame_representations`, then computes:
      1. Video-level Residual Temporal Consistency score (2x 8-frame even/odd clips when T >= 16)
      2. Per-frame probabilities
      3. Auxiliary 2D-FFT and 5x5 SRM stream scores
    """
    x = torch.stack([EVAL_TRANSFORM(img) for img in faces]).to(device)  # (N, 3, 224, 224)
    N = x.size(0)

    # Single backbone pass in batches of 8 to keep peak RAM low on CPU
    feat_chunks, fft_chunks, srm_chunks = [], [], []
    for i in range(0, N, 8):
        rep = model.extract_frame_representations(x[i:i + 8])
        feat_chunks.append(rep["frame_feat"])
        if rep["aux_freq_logits"] is not None:
            fft_chunks.append(rep["aux_freq_logits"])
        if rep["aux_srm_logits"] is not None:
            srm_chunks.append(rep["aux_srm_logits"])

    frame_feats = torch.cat(feat_chunks, dim=0)  # (N, 256)
    frame_probs = torch.sigmoid(model.classifier(frame_feats)).squeeze(1).cpu().numpy().tolist()

    fft_probs = (
        torch.sigmoid(torch.cat(fft_chunks, dim=0)).squeeze(1).cpu().numpy().tolist()
        if fft_chunks else None
    )
    srm_probs = (
        torch.sigmoid(torch.cat(srm_chunks, dim=0)).squeeze(1).cpu().numpy().tolist()
        if srm_chunks else None
    )

    # Exact video-level aggregation matching `eval_cross_ds` / `evaluate_ffpp`
    if model.use_temporal and N >= 2:
        if N >= 16:
            c0 = frame_feats[0::2][:8]
            c1 = frame_feats[1::2][:8]
            clips = torch.stack([c0, c1], dim=0)  # (2, 8, 256)
        else:
            clips = frame_feats.unsqueeze(0)        # (1, N, 256)
        mean_feat = clips.mean(dim=1)
        video_feat = mean_feat + torch.tanh(model.beta_temp) * model.temporal_head(clips)
        clip_probs = torch.sigmoid(model.classifier(video_feat)).squeeze(1).cpu().numpy().tolist()
        temporal_prob = float(np.mean(clip_probs))
    else:
        temporal_prob = float(np.mean(frame_probs))

    mean_frame_prob = float(np.mean(frame_probs))
    median_frame_prob = float(np.median(frame_probs))
    majority_ratio = float(np.mean(np.array(frame_probs) >= threshold))

    primary_prob = temporal_prob if model.use_temporal else mean_frame_prob
    is_fake = primary_prob >= threshold
    margin_dist = abs(primary_prob - threshold) / max(threshold, 1.0 - threshold)
    confidence_pct = min(100.0, max(0.0, margin_dist * 100.0))

    return {
        "verdict": "AI-GENERATED / DEEPFAKE" if is_fake else "REAL / AUTHENTIC",
        "is_fake": bool(is_fake),
        "primary_prob": round(primary_prob, 4),
        "temporal_prob": round(temporal_prob, 4),
        "mean_frame_prob": round(mean_frame_prob, 4),
        "median_frame_prob": round(median_frame_prob, 4),
        "majority_fake_ratio": round(majority_ratio, 4),
        "confidence_pct": round(confidence_pct, 1),
        "fft_mean_prob": round(float(np.mean(fft_probs)), 4) if fft_probs else None,
        "srm_mean_prob": round(float(np.mean(srm_probs)), 4) if srm_probs else None,
        "per_frame_probs": [round(float(p), 4) for p in frame_probs],
        "per_frame_fft": [round(float(p), 4) for p in fft_probs] if fft_probs else None,
        "per_frame_srm": [round(float(p), 4) for p in srm_probs] if srm_probs else None,
        "frames_flagged_fake": int(np.sum(np.array(frame_probs) >= threshold)),
        "num_frames": len(frame_probs),
    }


# ---------------------------------------------------------------------------
# Forensic Visualization Helpers (SRM Residual & 2D-FFT Spectrum)
# ---------------------------------------------------------------------------
def compute_forensic_maps(pil_img: Image.Image) -> Tuple[np.ndarray, np.ndarray]:
    """Compute visual 5x5 SRM noise residual & centered 2D-FFT log-magnitude heatmap for UI inspection."""
    arr = np.array(pil_img.resize((224, 224), Image.BILINEAR), dtype=np.float32) / 255.0
    tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)  # (1, 3, 224, 224)

    # SRM noise energy across the 3 kernels averaged over RGB
    kernels = get_srm_filters()  # (3, 1, 5, 5)
    gray_t = tensor.mean(dim=1, keepdim=True)
    res = torch.nn.functional.conv2d(gray_t, kernels, padding=2).abs().mean(dim=1).squeeze(0).numpy()
    p99 = np.percentile(res, 99.0) + 1e-6
    srm_u8 = np.clip(res / p99 * 255.0, 0, 255).astype(np.uint8)
    srm_color = cv2.cvtColor(cv2.applyColorMap(srm_u8, cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB)

    # 2D-FFT log-magnitude spectrum (centered)
    fft = np.fft.fftshift(np.fft.fft2(arr.mean(axis=2)))
    mag = np.log1p(np.abs(fft))
    mag_norm = (mag - mag.min()) / (mag.max() - mag.min() + 1e-6)
    fft_u8 = np.clip(mag_norm * 255.0, 0, 255).astype(np.uint8)
    fft_color = cv2.cvtColor(cv2.applyColorMap(fft_u8, cv2.COLORMAP_VIRIDIS), cv2.COLOR_BGR2RGB)

    return srm_color, fft_color


def build_timeline_chart(timestamps: List[float], res: dict, threshold: float) -> go.Figure:
    """Create interactive Plotly frame-by-frame probability timeline."""
    probs_pct = [p * 100.0 for p in res["per_frame_probs"]]
    frames_x = [f"F{i+1} ({t:.1f}s)" for i, t in enumerate(timestamps)]

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=frames_x,
        y=probs_pct,
        mode="lines+markers",
        name="Spatial+Forensic Frame Score",
        line=dict(color="#38bdf8", width=3),
        marker=dict(
            size=9,
            color=["#ef4444" if p >= threshold * 100 else "#22c55e" for p in probs_pct],
            line=dict(width=1.5, color="#0f172a"),
        ),
        hovertemplate="%{x}<br>Fake Prob: %{y:.1f}%<extra></extra>",
    ))

    if res["per_frame_srm"] is not None:
        fig.add_trace(go.Scatter(
            x=frames_x,
            y=[p * 100.0 for p in res["per_frame_srm"]],
            mode="lines",
            name="5x5 SRM Noise Stream",
            line=dict(color="#f59e0b", width=1.6, dash="dot"),
        ))

    if res["per_frame_fft"] is not None:
        fig.add_trace(go.Scatter(
            x=frames_x,
            y=[p * 100.0 for p in res["per_frame_fft"]],
            mode="lines",
            name="2D-FFT Spectral Stream",
            line=dict(color="#a78bfa", width=1.6, dash="dash"),
        ))

    fig.add_hline(
        y=threshold * 100.0,
        line_dash="dash",
        line_color="#ef4444",
        annotation_text=f"Decision Threshold ({threshold*100:.0f}%)",
        annotation_position="top right",
    )
    fig.add_hline(
        y=res["primary_prob"] * 100.0,
        line_dash="solid",
        line_color="#14b8a6",
        annotation_text=f"Final Video Score ({res['primary_prob']*100:.1f}%)",
        annotation_position="bottom right",
    )

    fig.update_layout(
        title="Frame-by-Frame AI Manipulation Probability Timeline",
        xaxis_title="Sampled Frame (Timestamp)",
        yaxis_title="AI / Fake Probability (%)",
        yaxis=dict(range=[0, 105]),
        template="plotly_dark",
        height=390,
        margin=dict(l=20, r=20, t=45, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
    )
    return fig


# ---------------------------------------------------------------------------
# Streamlit App UI
# ---------------------------------------------------------------------------
def main():
    st.set_page_config(
        page_title="EFFResNetUnifiedV3 — AI Deepfake Video Detector",
        page_icon="🛡️",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    st.markdown("""
    <style>
      .verdict-card-fake {
        padding: 1.25rem 1.5rem;
        border-radius: 12px;
        background: linear-gradient(135deg, rgba(185,28,28,0.25), rgba(127,29,29,0.45));
        border: 2px solid #ef4444;
        margin-bottom: 1rem;
      }
      .verdict-card-real {
        padding: 1.25rem 1.5rem;
        border-radius: 12px;
        background: linear-gradient(135deg, rgba(21,128,61,0.25), rgba(20,83,45,0.45));
        border: 2px solid #22c55e;
        margin-bottom: 1rem;
      }
      .verdict-title {
        font-size: 1.65rem;
        font-weight: 800;
        margin: 0;
      }
      .verdict-sub {
        font-size: 0.95rem;
        opacity: 0.92;
        margin-top: 0.35rem;
      }
    </style>
    """, unsafe_allow_html=True)

    st.title("🛡️ EFFResNetUnifiedV3 — Deepfake Video Detector")
    st.caption(
        "Multi-Scale 14×14 ConvNeXt FPN + 9-ch 5×5 SRM Steganalysis + 6-ch 2D-FFT + Residual Temporal Consistency Head"
    )

    # ── Sidebar Controls ─────────────────────────────────────────────────
    with st.sidebar:
        st.header("⚙️ Detector Settings")

        available_models = {
            name: info for name, info in MODEL_REGISTRY.items() if info["path"].exists()
        }
        if not available_models:
            st.error("No trained `.pth` checkpoints found in `kernel_outputs_v31_dg/` or `kernel_outputs_v3_train/`.")
            st.stop()

        model_choice = st.selectbox("Model Checkpoint", list(available_models.keys()), index=0)
        sel_info = available_models[model_choice]
        st.info(sel_info["subtitle"])

        num_frames = st.select_slider(
            "Sampled Frames per Video",
            options=[8, 16, 24, 32],
            value=16,
            help="16 frames matches our exact paper evaluation protocol (2 non-overlapping 8-frame temporal clips).",
        )
        threshold = st.slider(
            "Decision Threshold (Fake ≥ threshold)",
            min_value=0.10, max_value=0.90, value=0.50, step=0.05,
        )
        crop_face = st.checkbox(
            "Auto-detect & crop face",
            value=True,
            help="Enable for normal full-scene videos; disable only if uploading pre-cropped 224×224 face clips.",
        )
        face_margin = st.slider(
            "Face Crop Margin",
            min_value=0.15, max_value=0.45, value=0.32, step=0.02,
            disabled=not crop_face,
            help="Preserves forehead, jawline, and blending boundaries around the detected face.",
        )

        st.divider()
        st.markdown("### 📊 Verified Benchmark Scores")
        st.markdown(
            "- **FF++ (900 vids, zero leakage):** 95.44% Acc / **98.72% AUC** *(96.33% / 99.18% on v3)*\n"
            "- **DFDC (152 balanced):** **84.07% AUC** | **86.84% RealSpec**\n"
            "- **Celeb-DF v2 (1,000 vids):** **78.70% AUC**"
        )

    # Load cached model & show active gate scalars in sidebar
    model, device, meta = load_detector_model(str(sel_info["path"]))
    with st.sidebar:
        st.caption(
            f"Device: `{device.type.upper()}` • Epoch `{meta['epoch']}` • `{meta['params_m']}M` params\n\n"
            f"Learned Gates: `α_fft={meta['alpha_freq']}` | `α_srm={meta['alpha_srm']}` | `β_temp={meta['beta_temp']}`"
        )

    # ── Video Upload / Sample Selection ──────────────────────────────────
    st.subheader("1. Attach a Video")
    col_up, col_samp = st.columns([2.2, 1.0])

    with col_up:
        uploaded = st.file_uploader(
            "Upload video file (MP4, AVI, MOV, MKV, WEBM)",
            type=["mp4", "avi", "mov", "mkv", "webm"],
        )

    with col_samp:
        existing_samples = get_sample_videos()
        sample_choice = st.selectbox(
            "Or try a workspace sample video",
            ["(None — use uploaded video)"] + list(existing_samples.keys()),
        )

    video_path_to_run: Optional[str] = None
    display_name: str = ""

    if uploaded is not None:
        upload_sig = f"{uploaded.name}_{uploaded.size}"
        cached = st.session_state.get("uploaded_cache")
        if cached is None or cached["sig"] != upload_sig or not Path(cached["path"]).exists():
            suffix = Path(uploaded.name).suffix or ".mp4"
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(uploaded.getbuffer())
                st.session_state["uploaded_cache"] = {"sig": upload_sig, "path": tmp.name}
        video_path_to_run = st.session_state["uploaded_cache"]["path"]
        display_name = uploaded.name
    elif sample_choice in existing_samples:
        video_path_to_run = str(existing_samples[sample_choice])
        display_name = existing_samples[sample_choice].name

    if not video_path_to_run:
        st.markdown(
            "Upload a video above (or pick a sample on the right) and click **Analyze Video** to check whether it is **Real** or **AI-Generated / Deepfake**."
        )
        return

    col_vid, col_ctrl = st.columns([1.4, 1.0])
    with col_vid:
        st.video(video_path_to_run)
    with col_ctrl:
        st.markdown(f"**Selected file:** `{display_name}`")
        st.markdown(f"**Active model:** `{model_choice.split(' (')[0]}`")
        st.markdown(f"**Sampling:** `{num_frames}` frames (`{'Temporal + Spatial' if model.use_temporal else 'Spatial Mean'}`)")
        analyze_clicked = st.button("🔍 Analyze Video for AI Manipulation", type="primary", use_container_width=True)

    # Persist last run in session state so interactive frame/chart tweaks don't wipe results
    run_key = f"{video_path_to_run}|{model_choice}|{num_frames}|{crop_face}|{round(face_margin, 2)}"
    if analyze_clicked:
        t0 = time.time()
        with st.spinner("Detecting faces, extracting FFT/SRM forensic streams & running Temporal ViT..."):
            try:
                ext = extract_video_faces(
                    video_path_to_run,
                    num_frames=num_frames,
                    crop_face=crop_face,
                    margin=face_margin,
                )
                pred = predict_video(model, device, ext["faces"], threshold=threshold)
            except Exception as exc:
                st.error(f"Analysis failed: {exc}")
                return
        elapsed = round(time.time() - t0, 2)
        st.session_state["last_analysis"] = {
            "key": run_key,
            "name": display_name,
            "ext": ext,
            "pred": pred,
            "elapsed": elapsed,
            "model_name": model_choice,
        }

    # Clean up temp file if created on rerun? Wait: keep until browser session replaces it, OS temp cleans up.
    if "last_analysis" not in st.session_state:
        return

    data = st.session_state["last_analysis"]
    ext = data["ext"]
    res = data["pred"]
    vinfo = ext["video_info"]

    # Recompute verdict cleanly if user adjusts threshold slider post-run
    primary_p = res["primary_prob"]
    is_fake_live = primary_p >= threshold
    verdict_text = "AI-GENERATED / DEEPFAKE" if is_fake_live else "REAL / AUTHENTIC"
    margin_dist = abs(primary_p - threshold) / max(threshold, 1.0 - threshold)
    conf_live = round(min(100.0, max(0.0, margin_dist * 100.0)), 1)
    flagged_live = int(sum(1 for p in res["per_frame_probs"] if p >= threshold))

    st.divider()
    st.subheader("2. Detection Verdict")

    card_cls = "verdict-card-fake" if is_fake_live else "verdict-card-real"
    icon = "🚨" if is_fake_live else "✅"
    st.markdown(
        f"""
        <div class="{card_cls}">
          <div class="verdict-title">{icon} Prediction: {verdict_text}</div>
          <div class="verdict-sub">
            File: <b>{data['name']}</b> &nbsp;|&nbsp;
            Fake Probability: <b>{primary_p*100:.2f}%</b> &nbsp;|&nbsp;
            Real Probability: <b>{(1.0-primary_p)*100:.2f}%</b> &nbsp;|&nbsp;
            Confidence: <b>{conf_live:.1f}%</b>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if crop_face and vinfo["detected_face_count"] == 0:
        st.warning(
            "No human faces were detected by the Haar cascade; prediction ran on center-cropped frames "
            "and may be less reliable. Try unchecking 'Auto-detect & crop face' if this is already a tight face crop."
        )
    elif 0.40 <= primary_p <= 0.60:
        st.warning(
            f"Borderline score ({primary_p*100:.1f}%): near the {threshold*100:.0f}% decision boundary. "
            "Inspect the frame timeline and forensic maps below."
        )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Fake Probability (Temporal)", f"{primary_p*100:.2f}%")
    m2.metric("Decision Confidence", f"{conf_live:.1f}%")
    m3.metric("Frames Flagged Fake", f"{flagged_live} / {res['num_frames']}")
    m4.metric("Inference Time", f"{data['elapsed']:.2f}s ({device.type.upper()})")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Frame Mean Score", f"{res['mean_frame_prob']*100:.2f}%")
    c2.metric("Frame Median Score", f"{res['median_frame_prob']*100:.2f}%")
    c3.metric("5x5 SRM Noise Score", f"{res['srm_mean_prob']*100:.2f}%" if res["srm_mean_prob"] is not None else "N/A")
    c4.metric("2D-FFT Spectral Score", f"{res['fft_mean_prob']*100:.2f}%" if res["fft_mean_prob"] is not None else "N/A")

    st.caption(
        f"Video Metadata: Resolution `{vinfo['resolution']}` • FPS `{vinfo['fps']}` • "
        f"Duration `{vinfo['duration_sec']}s` • Total Frames `{vinfo['total_frames']}` • "
        f"Direct Face Detections `{vinfo['detected_face_count']}/{vinfo['sampled_frames']}`"
    )

    # ── Timeline Chart ───────────────────────────────────────────────────
    st.plotly_chart(build_timeline_chart(ext["timestamps"], res, threshold), use_container_width=True)

    # ── Tabs: Forensic Inspector | Extracted Face Crops | JSON Export ────
    tab_forensic, tab_crops, tab_json = st.tabs([
        "🔬 Forensic Stream Inspector (SRM & 2D-FFT)",
        "🖼️ Extracted Face Crops",
        "📄 Export JSON Report",
    ])

    with tab_forensic:
        default_idx = int(np.argmax(res["per_frame_probs"]))
        sel_idx = st.slider(
            "Select Sampled Frame to Inspect (defaults to highest fake-score frame)",
            min_value=1, max_value=len(ext["faces"]), value=default_idx + 1,
        ) - 1
        sel_face = ext["faces"][sel_idx]
        srm_map, fft_map = compute_forensic_maps(sel_face)

        fc1, fc2, fc3 = st.columns(3)
        with fc1:
            st.image(sel_face.resize((224, 224)), caption=f"Frame #{sel_idx+1} ({ext['timestamps'][sel_idx]:.2f}s) — Score: {res['per_frame_probs'][sel_idx]*100:.1f}%", use_container_width=True)
        with fc2:
            srm_lbl = f"{res['per_frame_srm'][sel_idx]*100:.1f}%" if res["per_frame_srm"] else "N/A"
            st.image(srm_map, caption=f"5x5 SRM High-Pass Noise Residual (SRM Score: {srm_lbl})", use_container_width=True)
        with fc3:
            fft_lbl = f"{res['per_frame_fft'][sel_idx]*100:.1f}%" if res["per_frame_fft"] else "N/A"
            st.image(fft_map, caption=f"Centered 2D-FFT Log-Magnitude Spectrum (FFT Score: {fft_lbl})", use_container_width=True)

    with tab_crops:
        cols_per_row = 4
        for row_start in range(0, len(ext["faces"]), cols_per_row):
            cols = st.columns(cols_per_row)
            for j in range(cols_per_row):
                idx = row_start + j
                if idx < len(ext["faces"]):
                    p = res["per_frame_probs"][idx]
                    tag = "FAKE" if p >= threshold else "REAL"
                    det_note = "" if ext["faces_detected"][idx] else " (fallback)"
                    cols[j].image(
                        ext["faces"][idx].resize((224, 224)),
                        caption=f"F{idx+1} ({ext['timestamps'][idx]:.1f}s): {tag} {p*100:.1f}%{det_note}",
                        use_container_width=True,
                    )

    with tab_json:
        report_payload = {
            "file": data["name"],
            "model": data["model_name"],
            "model_meta": meta,
            "video_info": vinfo,
            "threshold": threshold,
            "verdict": verdict_text,
            "prediction": res,
            "inference_time_sec": data["elapsed"],
        }
        report_str = json.dumps(report_payload, indent=2)
        st.download_button(
            "⬇️ Download Forensic Report (.json)",
            data=report_str,
            file_name=f"{Path(data['name']).stem}_deepfake_report.json",
            mime="application/json",
        )
        st.code(report_str, language="json")


if __name__ == "__main__":
    main()
