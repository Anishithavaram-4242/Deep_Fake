"""
Generates high-resolution (300 DPI) IEEE conference publication figures directly
from the verified v3 and v3.1 JSON experiment logs:
  - kernel_outputs_v3_train/output_v3/v3_ablation_results.json
  - kernel_outputs_v3_eval/output_cross_v3/cross_dataset_v3_summary.json
  - kernel_outputs_v31_dg/output_v31/v31_dg_results.json

Outputs saved to `paper/figures/`:
  1. fig1_architecture.png             - EFFResNetUnifiedV3 architecture schematic
  2. fig2_ffpp_ablations.png           - FF++ ablation progression & per-method breakdown
  3. fig3_cross_dataset_dg.png         - Celeb-DF v2 & DFDC cross-dataset + DFDC DG recovery
  4. fig4_confusion_matrices.png       - Video-level confusion matrices across FF++, Celeb-DF, DFDC
  5. fig5_training_and_gate_analysis.png - Training/wild-DG dynamics & gate activity/ablation
"""

import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch


# Global IEEE publication styling
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 8.5,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "axes.spines.top": False,
    "axes.spines.right": False,
})

# Colorblind-safe Okabe-Ito inspired IEEE palette
C_NAVY = "#1F4E78"
C_BLUE = "#2E75B6"
C_TEAL = "#008080"
C_ORANGE = "#D95F02"
C_GOLD = "#E69F00"
C_PURPLE = "#7570B3"
C_RED = "#C0392B"
C_GREEN = "#2E8B57"
C_GRAY = "#595959"
C_LIGHT = "#F4F6F9"


def load_results():
    v3_ff = json.loads(Path("kernel_outputs_v3_train/output_v3/v3_ablation_results.json").read_text())
    v3_cross = json.loads(Path("kernel_outputs_v3_eval/output_cross_v3/cross_dataset_v3_summary.json").read_text())
    v31_dg = json.loads(Path("kernel_outputs_v31_dg/output_v31/v31_dg_results.json").read_text())
    return v3_ff, v3_cross, v31_dg


def _draw_box(ax, x, y, w, h, title, subtitle="", fc="#EAF2F8", ec="#1F4E78", lw=1.3, title_fs=9.2, sub_fs=7.6):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.012,rounding_size=0.018",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3,
    )
    ax.add_patch(box)
    if subtitle:
        ax.text(x + w / 2, y + h * 0.63, title, ha="center", va="center", fontsize=title_fs, fontweight="bold", color="#111111", zorder=4)
        ax.text(x + w / 2, y + h * 0.28, subtitle, ha="center", va="center", fontsize=sub_fs, color="#333333", zorder=4)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=title_fs, fontweight="bold", color="#111111", zorder=4)


def _draw_arrow(ax, x1, y1, x2, y2, color="#333333", lw=1.3, label=None, label_pos=(0, 0), rad=0.0):
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>,head_length=5,head_width=3",
        connectionstyle=f"arc3,rad={rad}",
        color=color, linewidth=lw, zorder=2,
    )
    ax.add_patch(arr)
    if label:
        ax.text(label_pos[0], label_pos[1], label, fontsize=7.5, color=color, fontweight="bold", ha="center", va="center",
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85), zorder=5)


def make_fig1_architecture(out_dir: Path):
    fig, ax = plt.subplots(figsize=(12.0, 5.6))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Background group panels
    ax.add_patch(FancyBboxPatch((0.145, 0.04), 0.365, 0.91, boxstyle="round,pad=0.01,rounding_size=0.02",
                                facecolor="#F8FAFC", edgecolor="#CBD5E1", linestyle="--", linewidth=1.0, zorder=1))
    ax.text(0.327, 0.93, "Multi-Scale Spatial + High-Res Forensic Streams (14x14)",
            ha="center", va="center", fontsize=8.6, fontweight="bold", color=C_NAVY)

    ax.add_patch(FancyBboxPatch((0.535, 0.04), 0.450, 0.91, boxstyle="round,pad=0.01,rounding_size=0.02",
                                facecolor="#FBF9F5", edgecolor="#E2D9C8", linestyle="--", linewidth=1.0, zorder=1))
    ax.text(0.760, 0.93, "Cross-Attention Fusion, ViT & Residual Temporal Head",
            ha="center", va="center", fontsize=8.6, fontweight="bold", color="#7C3A00")

    # 1. Input Video Clip
    _draw_box(ax, 0.012, 0.39, 0.112, 0.22, "Face Clip\nInput", "(B, T, 3, 224, 224)\nDG Augmentations", fc="#FFF8E7", ec=C_GOLD, lw=1.5)

    # 2. Three parallel streams + Aux heads neatly offset vertically (zero occlusion!)
    # Top: Dual-Spectrum 2D FFT + Aux FFT above-right
    _draw_box(ax, 0.165, 0.64, 0.215, 0.17, "2D-FFT Stream", "Log-Mag + Phase (6ch)\n5x ResSE -> (14x14, 256)", fc="#EBF5FB", ec=C_BLUE)
    _draw_box(ax, 0.405, 0.79, 0.092, 0.105, "Aux FFT", "GAP -> 1\nBCE (0.15/0.20)", fc="#E8EEF5", ec=C_GRAY, title_fs=8.0, sub_fs=6.8)

    # Middle: Spatial Backbone + FPN
    _draw_box(ax, 0.165, 0.37, 0.215, 0.21, "Spatial Backbone + FPN", "EffNet-B0+ResNet50 OR ConvNeXt-S\nMid(14x14)+Up(Top 7x7) -> 196 tok.", fc="#E8F6F3", ec=C_TEAL, lw=1.5)

    # Bottom: Multi-Channel SRM + Aux SRM below-right
    _draw_box(ax, 0.165, 0.15, 0.215, 0.17, "9-ch 5x5 SRM Stream", "3 Fixed Kernels x RGB\n5x ResSE -> (14x14, 256)", fc="#FDEDEC", ec=C_RED)
    _draw_box(ax, 0.405, 0.055, 0.092, 0.105, "Aux SRM", "GAP -> 1\nBCE (0.15/0.20)", fc="#F8ECEB", ec=C_GRAY, title_fs=8.0, sub_fs=6.8)

    # 3. Gated Cross-Attention & ViT
    _draw_box(ax, 0.555, 0.54, 0.185, 0.30, "Gated Forensic\nCross-Attention", "8-Head Q=Spatial, KV=FFT/SRM\ntanh(alpha_f) ~ 0.20\ntanh(alpha_s) ~ 0.23", fc="#FFF3E0", ec=C_ORANGE, lw=1.4)
    _draw_box(ax, 0.555, 0.14, 0.185, 0.27, "ViT + DW Locality", "4x Transformer (8 heads)\n[CLS] + 3x3 DWConv Pool\n-> frame_feat (B*T, 256)", fc="#F3E5F5", ec=C_PURPLE, lw=1.4)

    # 4. Residual Temporal Consistency Head & Output
    _draw_box(ax, 0.775, 0.44, 0.195, 0.34, "Residual Temporal\nConsistency Head", "Delta: F[t] - F[t-1]\n4-Head Temp. Attn + Pool\nmean + tanh(beta)*temp (~0.255)", fc="#E8F8F5", ec=C_GREEN, lw=1.5)
    _draw_box(ax, 0.795, 0.13, 0.155, 0.18, "Video Classifier", "MLP (256->128->1)\nFake Probability", fc="#1F4E78", ec="#0F2C47", lw=1.5)
    for txt in ax.texts[-2:]:
        txt.set_color("white")

    # Arrows from Input
    _draw_arrow(ax, 0.124, 0.53, 0.165, 0.725, color=C_BLUE, rad=0.10)
    _draw_arrow(ax, 0.124, 0.50, 0.165, 0.475, color=C_TEAL)
    _draw_arrow(ax, 0.124, 0.47, 0.165, 0.235, color=C_RED, rad=-0.10)

    # Branch to Aux heads cleanly
    _draw_arrow(ax, 0.360, 0.81, 0.405, 0.84, color=C_GRAY, rad=-0.08)
    _draw_arrow(ax, 0.360, 0.15, 0.405, 0.11, color=C_GRAY, rad=0.08)

    # Clean non-crossing arrows into Gated Cross-Attention
    _draw_arrow(ax, 0.380, 0.70, 0.555, 0.73, color=C_BLUE, label="t_freq (196, 256)", label_pos=(0.468, 0.742))
    _draw_arrow(ax, 0.380, 0.48, 0.555, 0.66, color=C_TEAL, label="196 spatial tokens", label_pos=(0.468, 0.595))
    _draw_arrow(ax, 0.380, 0.26, 0.555, 0.59, color=C_RED, label="t_srm (196, 256)", label_pos=(0.468, 0.395))

    # Cross-Attn -> ViT -> Temporal -> Classifier
    _draw_arrow(ax, 0.647, 0.54, 0.647, 0.41, color="#333333")
    _draw_arrow(ax, 0.740, 0.275, 0.775, 0.56, color=C_PURPLE, rad=-0.10)
    _draw_arrow(ax, 0.872, 0.44, 0.872, 0.31, color=C_GREEN)

    ax.set_title("EFFResNetUnifiedV3: Multi-Scale Spatio-Frequency-SRM & Residual Temporal Architecture", pad=8, fontsize=11.5)
    fig.savefig(out_dir / "fig1_architecture.png")
    plt.close(fig)


def make_fig2_ffpp_ablations(out_dir: Path, v3_ff: dict, v31_dg: dict):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.5), gridspec_kw={"width_ratios": [1.0, 1.2]})

    # Panel A: FF++ Overall Progression
    stages = [
        ("1_baseline", "Baseline\n(7x7)"),
        ("2_multiscale_forensic", "+14x14\nSRM+FFT"),
        ("3_unified_v3", "+Temporal\n(v3)"),
        ("4_convnext_unified_v3", "ConvNeXt\n(v3)"),
        ("4_convnext_unified_v31_dg", "ConvNeXt\n(v3.1 DG)"),
    ]
    vid_acc, bal_acc, vid_auc = [], [], []
    for k, _ in stages:
        src = v31_dg[k]["ffpp_test_video"] if k in v31_dg else v3_ff[k]["test_video"]
        vid_acc.append(src["accuracy"])
        bal_acc.append(src["balanced_acc"])
        vid_auc.append(src["auc_roc"])

    x = np.arange(len(stages))
    w = 0.25
    b1 = ax1.bar(x - w, vid_acc, width=w, label="Video Acc (%)", color=C_BLUE)
    b2 = ax1.bar(x, bal_acc, width=w, label="1:1 Balanced Acc (%)", color=C_TEAL)
    b3 = ax1.bar(x + w, vid_auc, width=w, label="Video AUC-ROC (%)", color=C_ORANGE)

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.18, f"{h:.1f}", ha="center", va="bottom", fontsize=7.0, rotation=90)

    ax1.set_xticks(x)
    ax1.set_xticklabels([s[1] for s in stages])
    ax1.set_ylim(90.0, 103.6)
    ax1.set_ylabel("Percentage (%)")
    ax1.set_title("(a) FF++ Held-Out Test Ablation (900 Videos)")
    ax1.grid(axis="y", linestyle=":", alpha=0.5)
    ax1.legend(loc="upper center", ncol=3, frameon=True, framealpha=0.92)

    # Panel B: Per-Method FF++ Breakdown
    methods = ["Deepfakes", "Face2Face", "FaceShifter", "FaceSwap", "NeuralTextures"]
    m_base = [v3_ff["1_baseline"]["test_per_method"][m]["accuracy"] for m in methods]
    m_v3 = [v3_ff["4_convnext_unified_v3"]["test_per_method"][m]["accuracy"] for m in methods]
    m_v31 = [v31_dg["4_convnext_unified_v31_dg"]["ffpp_per_method"][m]["accuracy"] for m in methods]

    x2 = np.arange(len(methods))
    b_a = ax2.bar(x2 - w, m_base, width=w, label="Baseline (7x7)", color=C_GRAY)
    b_b = ax2.bar(x2, m_v3, width=w, label="ConvNeXt v3 (Clean Peak)", color=C_NAVY)
    b_c = ax2.bar(x2 + w, m_v31, width=w, label="ConvNeXt v3.1 DG", color=C_GREEN)

    for bars in (b_a, b_b, b_c):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.25, f"{h:.1f}", ha="center", va="bottom", fontsize=7.2, rotation=90)

    ax2.set_xticks(x2)
    ax2.set_xticklabels(methods)
    ax2.set_ylim(84.0, 102.5)
    ax2.set_ylabel("Balanced 1:1 Video Accuracy (%)")
    ax2.set_title("(b) Per-Manipulation Method Accuracy (150 Real vs 150 Fake)")
    ax2.grid(axis="y", linestyle=":", alpha=0.5)
    ax2.legend(loc="lower left", frameon=True, framealpha=0.9)

    plt.tight_layout()
    fig.savefig(out_dir / "fig2_ffpp_ablations.png")
    plt.close(fig)


def make_fig3_cross_dataset_dg(out_dir: Path, v3_cross: dict, v31_dg: dict):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # Panel A: Cross-Dataset AUC across all 6 variants
    models = [
        ("best_baseline_v3", "Base\n(7x7)", "v3"),
        ("best_multiscale_forensic_v3", "+14x14\nSRM/FFT", "v3"),
        ("best_unified_v3", "Unified\nv3", "v3"),
        ("best_convnext_unified_v3", "ConvNeXt\nv3", "v3"),
        ("3_unified_v31_dg", "Unified\nv3.1 DG", "v31"),
        ("4_convnext_unified_v31_dg", "ConvNeXt\nv3.1 DG", "v31"),
    ]
    celeb_auc, dfdc_auc = [], []
    for key, _, src_tag in models:
        d = v3_cross[key] if src_tag == "v3" else v31_dg[key]["cross_dataset"]
        celeb_auc.append(d["CelebDF_v2_Balanced"]["auc_roc"])
        dfdc_auc.append(d["DFDC_Balanced"]["auc_roc"])

    x = np.arange(len(models))
    w = 0.34
    b1 = ax1.bar(x - w / 2, celeb_auc, width=w, label="Celeb-DF v2 (1,000 vids)", color=C_BLUE)
    b2 = ax1.bar(x + w / 2, dfdc_auc, width=w, label="DFDC (152 bal. vids)", color=C_ORANGE)

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.6, f"{h:.2f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")

    ax1.axhline(50.0, color="#999999", linestyle="--", linewidth=0.9, label="Random Chance (50%)")
    ax1.set_xticks(x)
    ax1.set_xticklabels([m[1] for m in models])
    ax1.set_ylim(45.0, 92.0)
    ax1.set_ylabel("Zero-Shot Video AUC-ROC (%)")
    ax1.set_title("(a) Zero-Shot Cross-Dataset AUC Progression (v3 vs. v3.1 DG)")
    ax1.grid(axis="y", linestyle=":", alpha=0.5)
    ax1.legend(loc="upper left", frameon=True, framealpha=0.9)

    # Panel B: DFDC Collapse -> Recovery Breakdown
    metrics = ["RealSpec\n(Real ID %)", "FakeRec\n(Fake ID %)", "Balanced\nAcc (%)", "Video\nAUC (%)"]
    v3_dfdc = v3_cross["best_convnext_unified_v3"]["DFDC_Balanced"]
    v31_dfdc = v31_dg["4_convnext_unified_v31_dg"]["cross_dataset"]["DFDC_Balanced"]
    vals_v3 = [v3_dfdc["real_spec"], v3_dfdc["fake_rec"], v3_dfdc["balanced_acc"], v3_dfdc["auc_roc"]]
    vals_v31 = [v31_dfdc["real_spec"], v31_dfdc["fake_rec"], v31_dfdc["balanced_acc"], v31_dfdc["auc_roc"]]

    x2 = np.arange(len(metrics))
    ba = ax2.bar(x2 - w / 2, vals_v3, width=w, label="ConvNeXt v3 (Before DG)", color=C_RED, alpha=0.85)
    bb = ax2.bar(x2 + w / 2, vals_v31, width=w, label="ConvNeXt v3.1 DG (After DG)", color=C_GREEN)

    for bars in (ba, bb):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.2f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold")

    ax2.annotate("+84.2% RealSpec\n(+27.6% BalAcc)", xy=(0.17, 92.2), xytext=(0.82, 104.5),
                 arrowprops=dict(arrowstyle="->", color=C_GREEN, lw=1.4),
                 fontsize=8.3, fontweight="bold", color=C_GREEN, ha="center")

    ax2.set_xticks(x2)
    ax2.set_xticklabels(metrics)
    ax2.set_ylim(0.0, 114.0)
    ax2.set_ylabel("Percentage (%)")
    ax2.set_title("(b) Wild-Codec Domain Shift Recovery on DFDC")
    ax2.grid(axis="y", linestyle=":", alpha=0.5)
    ax2.legend(loc="lower right", frameon=True, framealpha=0.9)

    plt.tight_layout()
    fig.savefig(out_dir / "fig3_cross_dataset_dg.png")
    plt.close(fig)


def _plot_cm(ax, cm, title, cmap="Blues"):
    cm_arr = np.array(cm, dtype=float)
    row_sums = cm_arr.sum(axis=1, keepdims=True)
    pct = cm_arr / np.maximum(row_sums, 1.0) * 100.0
    ax.imshow(pct, interpolation="nearest", cmap=cmap, vmin=0, vmax=100)
    labels = ["Real", "Fake"]
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(labels)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_title(title, fontsize=9.8, pad=6)
    for i in range(2):
        for j in range(2):
            color = "white" if pct[i, j] > 55 else "#111111"
            ax.text(j, i, f"{int(cm_arr[i, j])}\n({pct[i, j]:.1f}%)",
                    ha="center", va="center", color=color, fontsize=9.5, fontweight="bold")
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color("#CCCCCC")


def make_fig4_confusion_matrices(out_dir: Path, v3_ff: dict, v3_cross: dict, v31_dg: dict):
    fig, axes = plt.subplots(2, 2, figsize=(8.8, 7.6))
    _plot_cm(axes[0, 0], v3_ff["4_convnext_unified_v3"]["test_video"]["cm"],
             "(a) FF++ Test - ConvNeXt v3\n(Acc: 96.33%, BalAcc: 96.73%)", cmap="Blues")
    _plot_cm(axes[0, 1], v31_dg["4_convnext_unified_v31_dg"]["ffpp_test_video"]["cm"],
             "(b) FF++ Test - ConvNeXt v3.1 DG\n(Acc: 95.44%, RealSpec: 98.00%)", cmap="Blues")
    _plot_cm(axes[1, 0], v3_cross["best_convnext_unified_v3"]["CelebDF_v2_Balanced"]["cm"],
             "(c) Celeb-DF v2 - ConvNeXt v3\n(Acc: 71.50%, AUC: 78.91%)", cmap="Greens")
    _plot_cm(axes[1, 1], v31_dg["4_convnext_unified_v31_dg"]["cross_dataset"]["DFDC_Balanced"]["cm"],
             "(d) DFDC - ConvNeXt v3.1 DG\n(Acc: 76.97%, AUC: 84.07%; v3 RealSpec was 2.6%)", cmap="Oranges")

    plt.tight_layout(h_pad=2.2, w_pad=2.0)
    fig.savefig(out_dir / "fig4_confusion_matrices.png")
    plt.close(fig)


def make_fig5_training_and_gate_analysis(out_dir: Path, v3_ff: dict, v3_cross: dict, v31_dg: dict):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.5))

    # Panel A: Training & Wild-Codec Val Evolution (v3.1 ConvNeXt DG vs v3 ConvNeXt Clean Val)
    h_v3 = v3_ff["4_convnext_unified_v3"]["history"][:8]  # 8 frame epochs
    ep_v3 = [h["epoch"] for h in h_v3]
    val_auc_v3 = [h["val_video"]["auc_roc"] for h in h_v3]

    h_v31 = v31_dg["4_convnext_unified_v31_dg"]["history"]
    ep_v31 = [f"{h['stage'][0].upper()}{h['epoch']}" for h in h_v31]
    clean_bal_v31 = [h["val_clean"]["balanced_acc"] for h in h_v31]
    wild_auc_v31 = [h["val_wild"]["auc_roc"] for h in h_v31]
    wild_rspec_v31 = [h["val_wild"]["real_spec"] for h in h_v31]

    x_v31 = np.arange(len(ep_v31))
    ax1.plot(x_v31, clean_bal_v31, marker="o", lw=2.0, color=C_NAVY, label="v3.1 DG Clean FF++ BalAcc (%)")
    ax1.plot(x_v31, wild_auc_v31, marker="s", lw=2.0, color=C_BLUE, label="v3.1 DG Wild-Degraded FF++ AUC (%)")
    ax1.plot(x_v31, wild_rspec_v31, marker="^", lw=2.0, linestyle="--", color=C_GREEN, label="v3.1 DG Wild-Degraded RealSpec (%)")
    ax1.axvline(3.5, color=C_GRAY, linestyle=":", lw=1.2)
    ax1.text(1.5, 98.4, "Frame DG Stage (4 ep, bs=32)", ha="center", fontsize=8.0, color=C_GRAY, fontweight="bold")
    ax1.text(4.5, 98.4, "Temporal (2 ep, BN frozen)", ha="center", fontsize=8.0, color=C_GRAY, fontweight="bold")

    ax1.set_xticks(x_v31)
    ax1.set_xticklabels(ep_v31)
    ax1.set_ylim(68.0, 101.0)
    ax1.set_xlabel("Fine-Tuning Stage / Epoch")
    ax1.set_ylabel("Validation Metric (%)")
    ax1.set_title("(a) ConvNeXt v3.1 Domain-Generalization Trajectory")
    ax1.grid(True, linestyle=":", alpha=0.5)
    ax1.legend(loc="lower right", frameon=True, framealpha=0.9)

    # Panel B: Gate Ablation AUC Effect (Full vs Zeroed Streams) across v3 & v3.1
    benchmarks = [
        ("FF++\n(ConvNeXt v3)", v3_ff["4_convnext_unified_v3"]["test_video"]["auc_roc"], v3_ff["4_convnext_unified_v3"]["gate_ablation"]),
        ("FF++\n(ConvNeXt v3.1)", v31_dg["4_convnext_unified_v31_dg"]["ffpp_test_video"]["auc_roc"], v31_dg["4_convnext_unified_v31_dg"]["ffpp_gate_ablation"]),
        ("Celeb-DF\n(Unified v3.1)", v31_dg["3_unified_v31_dg"]["cross_dataset"]["CelebDF_v2_Balanced"]["auc_roc"], v31_dg["3_unified_v31_dg"]["cross_dataset"]["CelebDF_v2_Balanced"]["gate_ablation"]),
        ("Celeb-DF\n(ConvNeXt v3)", v3_cross["best_convnext_unified_v3"]["CelebDF_v2_Balanced"]["auc_roc"], v3_cross["best_convnext_unified_v3"]["CelebDF_v2_Balanced"]["gate_ablation"]),
        ("Celeb-DF\n(ConvNeXt v3.1)", v31_dg["4_convnext_unified_v31_dg"]["cross_dataset"]["CelebDF_v2_Balanced"]["auc_roc"], v31_dg["4_convnext_unified_v31_dg"]["cross_dataset"]["CelebDF_v2_Balanced"]["gate_ablation"]),
        ("DFDC\n(ConvNeXt v3.1)", v31_dg["4_convnext_unified_v31_dg"]["cross_dataset"]["DFDC_Balanced"]["auc_roc"], v31_dg["4_convnext_unified_v31_dg"]["cross_dataset"]["DFDC_Balanced"]["gate_ablation"]),
    ]

    # Plot delta AUC = Full - no_both (positive means SRM+FFT actively improve AUC!)
    delta_no_fft = [full - ab["no_fft_auc"] for _, full, ab in benchmarks]
    delta_no_srm = [full - ab["no_srm_auc"] for _, full, ab in benchmarks]
    delta_no_both = [full - ab["no_both_auc"] for _, full, ab in benchmarks]

    xb = np.arange(len(benchmarks))
    wb = 0.25
    b_f = ax2.bar(xb - wb, delta_no_fft, width=wb, label="Delta vs. No-FFT", color=C_BLUE)
    b_s = ax2.bar(xb, delta_no_srm, width=wb, label="Delta vs. No-SRM", color=C_RED)
    b_b = ax2.bar(xb + wb, delta_no_both, width=wb, label="Delta vs. No-Both (FFT+SRM)", color=C_ORANGE)

    ax2.axhline(0.0, color="#222222", linewidth=1.0)
    for bars in (b_f, b_s, b_b):
        for bar in bars:
            h = bar.get_height()
            offset = 0.04 if h >= 0 else -0.05
            va = "bottom" if h >= 0 else "top"
            ax2.text(bar.get_x() + bar.get_width() / 2, h + offset, f"{h:+.2f}", ha="center", va=va, fontsize=6.5, rotation=90)

    ax2.set_xticks(xb)
    ax2.set_xticklabels([b[0] for b in benchmarks], fontsize=8.0)
    ax2.set_ylim(-1.60, 0.85)
    ax2.set_ylabel("AUC Gain from Forensic Streams (Delta %)")
    ax2.set_title("(b) SRM/FFT Gate Ablation: Positive vs. Negative Regime Shift")
    ax2.grid(axis="y", linestyle=":", alpha=0.5)
    ax2.legend(loc="upper left", frameon=True, framealpha=0.92)

    plt.tight_layout()
    fig.savefig(out_dir / "fig5_training_and_gate_analysis.png")
    plt.close(fig)


def main():
    out_dir = Path("paper/figures")
    out_dir.mkdir(parents=True, exist_ok=True)
    v3_ff, v3_cross, v31_dg = load_results()

    make_fig1_architecture(out_dir)
    make_fig2_ffpp_ablations(out_dir, v3_ff, v31_dg)
    make_fig3_cross_dataset_dg(out_dir, v3_cross, v31_dg)
    make_fig4_confusion_matrices(out_dir, v3_ff, v3_cross, v31_dg)
    make_fig5_training_and_gate_analysis(out_dir, v3_ff, v3_cross, v31_dg)

    generated = sorted(p.name for p in out_dir.glob("*.png"))
    print("Generated publication figures in paper/figures/:", generated)


if __name__ == "__main__":
    main()
