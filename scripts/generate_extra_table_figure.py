"""
Generate fig6_summary_tables.png: Clean 300-DPI publication-ready summary tables
and per-method accuracy heatmap directly from verified JSON logs.
"""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "paper" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

with open(ROOT / "kernel_outputs_v3_train" / "output_v3" / "v3_ablation_results.json", "r") as f:
    v3_res = json.load(f)
with open(ROOT / "kernel_outputs_v3_eval" / "output_cross_v3" / "cross_dataset_v3_summary.json", "r") as f:
    cross_res = json.load(f)
with open(ROOT / "kernel_outputs_v31_dg" / "output_v31" / "v31_dg_results.json", "r") as f:
    dg_res = json.load(f)


def main():
    fig = plt.figure(figsize=(15, 10), dpi=300, facecolor="white")
    gs = fig.add_gridspec(2, 1, height_ratios=[1.15, 1.0], hspace=0.32)

    # Top panel: Master Benchmark Summary Table
    ax_tbl = fig.add_subplot(gs[0])
    ax_tbl.axis("off")
    ax_tbl.set_title(
        "EFFResNetUnifiedV3 & v3.1 DG — Master Benchmark Summary (Verified JSON Logs)",
        fontsize=13, fontweight="bold", pad=12, color="#1a202c"
    )

    col_labels = [
        "Stage / Model",
        "FF++ Vid\nAcc (%)",
        "FF++ Bal\nAcc (%)",
        "FF++\nAUC (%)",
        "FF++\nEER (%)",
        "Celeb-DF\nAcc (%)",
        "Celeb-DF\nAUC (%)",
        "DFDC\nAcc (%)",
        "DFDC\nAUC (%)",
        "DFDC Real\nSpec (%)",
    ]

    s1_v = v3_res["1_baseline"]["test_video"]
    s2_v = v3_res["2_multiscale_forensic"]["test_video"]
    s3_v = v3_res["3_unified_v3"]["test_video"]
    s4_v = v3_res["4_convnext_unified_v3"]["test_video"]
    s3dg_v = dg_res["3_unified_v31_dg"]["ffpp_test_video"]
    s4dg_v = dg_res["4_convnext_unified_v31_dg"]["ffpp_test_video"]

    rows = [
        [
            "S1: Baseline (7x7 EffNet+ResNet)",
            f"{s1_v['accuracy']:.2f}", f"{s1_v['balanced_acc']:.2f}", f"{s1_v['auc_roc']:.2f}", f"{s1_v['eer']:.2f}",
            f"{cross_res['best_baseline_v3']['CelebDF_v2_Balanced']['accuracy']:.2f}",
            f"{cross_res['best_baseline_v3']['CelebDF_v2_Balanced']['auc_roc']:.2f}",
            f"{cross_res['best_baseline_v3']['DFDC_Balanced']['accuracy']:.2f}",
            f"{cross_res['best_baseline_v3']['DFDC_Balanced']['auc_roc']:.2f}",
            f"{cross_res['best_baseline_v3']['DFDC_Balanced']['real_spec']:.2f}",
        ],
        [
            "S2: +14x14 FPN + SRM + FFT",
            f"{s2_v['accuracy']:.2f}", f"{s2_v['balanced_acc']:.2f}", f"{s2_v['auc_roc']:.2f}", f"{s2_v['eer']:.2f}",
            f"{cross_res['best_multiscale_forensic_v3']['CelebDF_v2_Balanced']['accuracy']:.2f}",
            f"{cross_res['best_multiscale_forensic_v3']['CelebDF_v2_Balanced']['auc_roc']:.2f}",
            f"{cross_res['best_multiscale_forensic_v3']['DFDC_Balanced']['accuracy']:.2f}",
            f"{cross_res['best_multiscale_forensic_v3']['DFDC_Balanced']['auc_roc']:.2f}",
            f"{cross_res['best_multiscale_forensic_v3']['DFDC_Balanced']['real_spec']:.2f}",
        ],
        [
            "S3: +Residual Temporal (EffNet)",
            f"{s3_v['accuracy']:.2f}", f"{s3_v['balanced_acc']:.2f}", f"{s3_v['auc_roc']:.2f}", f"{s3_v['eer']:.2f}",
            f"{cross_res['best_unified_v3']['CelebDF_v2_Balanced']['accuracy']:.2f}",
            f"{cross_res['best_unified_v3']['CelebDF_v2_Balanced']['auc_roc']:.2f}",
            f"{cross_res['best_unified_v3']['DFDC_Balanced']['accuracy']:.2f}",
            f"{cross_res['best_unified_v3']['DFDC_Balanced']['auc_roc']:.2f}",
            f"{cross_res['best_unified_v3']['DFDC_Balanced']['real_spec']:.2f}",
        ],
        [
            "S4: ConvNeXt-Unified v3 (Peak)",
            f"{s4_v['accuracy']:.2f}", f"{s4_v['balanced_acc']:.2f}", f"{s4_v['auc_roc']:.2f}", f"{s4_v['eer']:.2f}",
            f"{cross_res['best_convnext_unified_v3']['CelebDF_v2_Balanced']['accuracy']:.2f}",
            f"{cross_res['best_convnext_unified_v3']['CelebDF_v2_Balanced']['auc_roc']:.2f}",
            f"{cross_res['best_convnext_unified_v3']['DFDC_Balanced']['accuracy']:.2f}",
            f"{cross_res['best_convnext_unified_v3']['DFDC_Balanced']['auc_roc']:.2f}",
            f"{cross_res['best_convnext_unified_v3']['DFDC_Balanced']['real_spec']:.2f}",
        ],
        [
            "S3-DG: Unified v3.1 DG (EffNet)",
            f"{s3dg_v['accuracy']:.2f}", f"{s3dg_v['balanced_acc']:.2f}", f"{s3dg_v['auc_roc']:.2f}", f"{s3dg_v['eer']:.2f}",
            f"{dg_res['3_unified_v31_dg']['cross_dataset']['CelebDF_v2_Balanced']['accuracy']:.2f}",
            f"{dg_res['3_unified_v31_dg']['cross_dataset']['CelebDF_v2_Balanced']['auc_roc']:.2f}",
            f"{dg_res['3_unified_v31_dg']['cross_dataset']['DFDC_Balanced']['accuracy']:.2f}",
            f"{dg_res['3_unified_v31_dg']['cross_dataset']['DFDC_Balanced']['auc_roc']:.2f}",
            f"{dg_res['3_unified_v31_dg']['cross_dataset']['DFDC_Balanced']['real_spec']:.2f}",
        ],
        [
            "S4-DG: ConvNeXt-v3.1 DG (Final)",
            f"{s4dg_v['accuracy']:.2f}", f"{s4dg_v['balanced_acc']:.2f}", f"{s4dg_v['auc_roc']:.2f}", f"{s4dg_v['eer']:.2f}",
            f"{dg_res['4_convnext_unified_v31_dg']['cross_dataset']['CelebDF_v2_Balanced']['accuracy']:.2f}",
            f"{dg_res['4_convnext_unified_v31_dg']['cross_dataset']['CelebDF_v2_Balanced']['auc_roc']:.2f}",
            f"{dg_res['4_convnext_unified_v31_dg']['cross_dataset']['DFDC_Balanced']['accuracy']:.2f}",
            f"{dg_res['4_convnext_unified_v31_dg']['cross_dataset']['DFDC_Balanced']['auc_roc']:.2f}",
            f"{dg_res['4_convnext_unified_v31_dg']['cross_dataset']['DFDC_Balanced']['real_spec']:.2f}",
        ],
    ]

    table = ax_tbl.table(
        cellText=rows,
        colLabels=col_labels,
        loc="center",
        cellLoc="center",
        colWidths=[0.285] + [0.079] * 9,
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 2.0)

    for (r, c), cell in table.get_celld().items():
        cell.set_edgecolor("#cbd5e0")
        if r == 0:
            cell.set_facecolor("#1e3a5f")
            cell.set_text_props(color="white", fontweight="bold", fontsize=8.5)
        elif r == 4:  # S4 peak
            cell.set_facecolor("#ebf8ff")
            if c == 0:
                cell.set_text_props(fontweight="bold", ha="left")
        elif r == 6:  # S4-DG final
            cell.set_facecolor("#e6fffa")
            cell.set_text_props(fontweight="bold")
            if c == 0:
                cell.set_text_props(ha="left", color="#0d6e6e")
        else:
            cell.set_facecolor("#f8fafc" if r % 2 == 1 else "white")
            if c == 0:
                cell.set_text_props(ha="left")

    # Bottom panel: Per-Method Video Accuracy Heatmap
    ax_hm = fig.add_subplot(gs[1])
    methods = ["Deepfakes", "Face2Face", "FaceShifter", "FaceSwap", "NeuralTextures"]
    stage_names = [
        "S1 Baseline",
        "S2 +FPN+SRM+FFT",
        "S3 +Temporal",
        "S4 ConvNeXt-v3",
        "S3-DG Unified v3.1",
        "S4-DG ConvNeXt-v3.1",
    ]
    mat = np.array([
        [v3_res["1_baseline"]["test_per_method"][m]["accuracy"] for m in methods],
        [v3_res["2_multiscale_forensic"]["test_per_method"][m]["accuracy"] for m in methods],
        [v3_res["3_unified_v3"]["test_per_method"][m]["accuracy"] for m in methods],
        [v3_res["4_convnext_unified_v3"]["test_per_method"][m]["accuracy"] for m in methods],
        [dg_res["3_unified_v31_dg"]["ffpp_per_method"][m]["accuracy"] for m in methods],
        [dg_res["4_convnext_unified_v31_dg"]["ffpp_per_method"][m]["accuracy"] for m in methods],
    ])

    cmap = LinearSegmentedColormap.from_list("forensic", ["#fef2f2", "#fef08a", "#86efac", "#15803d"])
    im = ax_hm.imshow(mat, cmap=cmap, vmin=87.0, vmax=99.5, aspect="auto")

    ax_hm.set_xticks(np.arange(len(methods)))
    ax_hm.set_yticks(np.arange(len(stage_names)))
    ax_hm.set_xticklabels(methods, fontsize=10.5, fontweight="bold")
    ax_hm.set_yticklabels(stage_names, fontsize=10, fontweight="bold")
    ax_hm.set_title(
        "FF++ Per-Method 1:1 Balanced Video Accuracy (%) Across All Ablation Stages",
        fontsize=12.5, fontweight="bold", pad=10, color="#1a202c"
    )

    for i in range(len(stage_names)):
        for j in range(len(methods)):
            val = mat[i, j]
            txt_color = "white" if val >= 97.5 else "#1a202c"
            ax_hm.text(j, i, f"{val:.2f}%", ha="center", va="center",
                       color=txt_color, fontsize=10, fontweight="bold")

    cbar = fig.colorbar(im, ax=ax_hm, fraction=0.025, pad=0.02)
    cbar.set_label("Video Accuracy (%)", fontsize=9.5)

    out_path = OUT_DIR / "fig6_summary_tables.png"
    fig.savefig(out_path, bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
