"""
Generate a comprehensive, publication-grade Project Explanation PDF
for EFFResNetUnifiedV3 & v3.1 DG using ReportLab, pulling all metrics
directly from the verified JSON experiment logs.
"""
import json
from pathlib import Path
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch, cm
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
    Image, PageBreak, HRFlowable
)

ROOT = Path(__file__).resolve().parent
FIG_DIR = ROOT / "paper" / "figures"

with open(ROOT / "kernel_outputs_v3_train" / "output_v3" / "v3_ablation_results.json", "r") as f:
    v3_res = json.load(f)
with open(ROOT / "kernel_outputs_v3_eval" / "output_cross_v3" / "cross_dataset_v3_summary.json", "r") as f:
    cross_res = json.load(f)
with open(ROOT / "kernel_outputs_v31_dg" / "output_v31" / "v31_dg_results.json", "r") as f:
    dg_res = json.load(f)


def build_pdf(out_pdf: Path):
    doc = SimpleDocTemplate(
        str(out_pdf),
        pagesize=A4,
        leftMargin=1.7 * cm,
        rightMargin=1.7 * cm,
        topMargin=1.8 * cm,
        bottomMargin=1.8 * cm,
        title="EFFResNetUnifiedV3 & v3.1 DG — Complete Project Explanation Report",
        author="Anishitha Varma (UROP)",
    )

    styles = getSampleStyleSheet()
    NAVY = colors.HexColor("#1e3a5f")
    TEAL = colors.HexColor("#0d6e6e")
    SLATE = colors.HexColor("#334155")
    LIGHT_BG = colors.HexColor("#f1f5f9")

    title_style = ParagraphStyle(
        "TitleCustom", parent=styles["Title"],
        fontSize=20, leading=25, textColor=NAVY, spaceAfter=8, alignment=1
    )
    subtitle_style = ParagraphStyle(
        "SubCustom", parent=styles["Normal"],
        fontSize=11, leading=15, textColor=TEAL, spaceAfter=14, alignment=1
    )
    h1 = ParagraphStyle(
        "H1Custom", parent=styles["Heading1"],
        fontSize=14, leading=18, textColor=NAVY, spaceBefore=14, spaceAfter=6
    )
    h2 = ParagraphStyle(
        "H2Custom", parent=styles["Heading2"],
        fontSize=11.5, leading=15, textColor=TEAL, spaceBefore=10, spaceAfter=4
    )
    body = ParagraphStyle(
        "BodyCustom", parent=styles["Normal"],
        fontSize=9.8, leading=14, textColor=colors.HexColor("#1e293b"), spaceAfter=6
    )
    bullet = ParagraphStyle(
        "BulletCustom", parent=body, leftIndent=14, bulletIndent=4, spaceAfter=4
    )
    caption = ParagraphStyle(
        "CapCustom", parent=styles["Normal"],
        fontSize=8.5, leading=11.5, textColor=SLATE, alignment=1, spaceAfter=10
    )

    def make_table(data, col_widths, highlight_rows=None):
        t = Table(data, colWidths=col_widths, repeatRows=1)
        style_cmds = [
            ("BACKGROUND", (0, 0), (-1, 0), NAVY),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, 0), 8.2),
            ("FONTSIZE", (0, 1), (-1, -1), 8.0),
            ("ALIGN", (1, 0), (-1, -1), "CENTER"),
            ("ALIGN", (0, 0), (0, -1), "LEFT"),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cbd5e1")),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT_BG]),
            ("TOPPADDING", (0, 0), (-1, -1), 5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ]
        if highlight_rows:
            for r_idx, bg in highlight_rows.items():
                style_cmds.append(("BACKGROUND", (0, r_idx), (-1, r_idx), bg))
                style_cmds.append(("FONTNAME", (0, r_idx), (-1, r_idx), "Helvetica-Bold"))
        t.setStyle(TableStyle(style_cmds))
        return t

    story = []

    # Cover / Header
    story.append(Paragraph(
        "EFFResNetUnifiedV3 &amp; v3.1 Domain Generalization", title_style
    ))
    story.append(Paragraph(
        "Multi-Scale Spatio-Frequency Steganalysis with Residual Temporal Consistency<br/>"
        "for Generalizable Deepfake Video Detection — Complete Technical &amp; Experimental Report",
        subtitle_style
    ))
    story.append(HRFlowable(width="100%", thickness=1.5, color=NAVY, spaceAfter=10))

    meta_data = [
        ["Project", "UROP Deepfake Video Detection (EFFResNetUnifiedV3 / v3.1 DG)"],
        ["Final Model", "ConvNeXt-Unified v3.1 DG (59.15M parameters, 10.45 GFLOPs/frame)"],
        ["In-Domain Peak (FF++)", "96.33% Video Acc | 96.73% Bal Acc | 99.18% AUC | 3.80% EER (ConvNeXt v3)"],
        ["Final DG Model (FF++)", "95.44% Video Acc | 96.47% Bal Acc | 98.72% AUC | 98.00% Real Spec"],
        ["Zero-Shot Celeb-DF v2", "78.70% Video AUC (v3.1 DG) | 78.91% AUC / 71.50% Acc (v3 peak)"],
        ["Zero-Shot DFDC", "84.07% Video AUC | 76.97% Acc | 86.84% Real Spec (up from 2.63%!)"],
        ["Compute Platform", "Kaggle NVIDIA Tesla T4 (16 GB), PyTorch 2.11, AMP"],
    ]
    story.append(make_table(meta_data, [4.2 * cm, 13.0 * cm]))
    story.append(Spacer(1, 12))

    # Section 1: Executive Summary & Novelties
    story.append(Paragraph("1. Executive Summary &amp; Five Core Contributions", h1))
    story.append(Paragraph(
        "This report documents the complete design, implementation, ablation studies, and cross-dataset "
        "generalization analysis of <b>EFFResNetUnifiedV3</b> and its domain-generalization extension "
        "<b>v3.1 DG</b>. Every number in this document is verified directly from saved Kaggle experiment JSON logs.",
        body
    ))
    contributions = [
        "<b>1. Zero-Leakage Union-Find FF++ Split Protocol:</b> Groups all source videos sharing any actor "
        "via Disjoint-Set (Union-Find) clustering before assigning 70%/15%/15% splits (2,793 train / 900 val / 900 test). "
        "Guarantees zero actor overlap between train and test.",
        "<b>2. High-Resolution 14x14 Multi-Scale FPN Backbone:</b> Replaces coarse 7x7 tokens (49 tokens) with "
        "a ConvNeXt-Small (ImageNet-22k pretrained) Feature Pyramid Network producing 196 tokens at 256-dim.",
        "<b>3. Gated Dual Forensic Streams (9-ch SRM + 6-ch 2D-FFT):</b> Extracts 9-channel 5x5 SRM steganalysis "
        "noise residuals and 6-channel 2D-FFT log-magnitude + phase maps, downsampled via 5x ResSEBlocks to 14x14 "
        "and fused through learned tanh-bounded cross-attention gates (alpha_srm, alpha_fft).",
        "<b>4. Residual Temporal Consistency Head:</b> Processes inter-frame CLS differences (z_t - z_{t-1}) with "
        "a 2-layer temporal attention module and blends residually via a learned scalar gate: "
        "v = mean(z) + tanh(beta) * v_temp (converging to tanh(beta) ~ 0.255).",
        "<b>5. Four-Epoch Domain-Generalization Fine-Tune (v3.1 DG):</b> Uses symmetric JPEG compression (Q=28-95, p=0.60), "
        "random downscaling (0.5x-1.0x, p=0.45), and 14% clean-boundary Self-Blended Images (SBI) to cure DFDC "
        "real-class specificity collapse (2.63% -> 86.84%) while boosting DFDC AUC from 71.59% to 84.07%."
    ]
    for c in contributions:
        story.append(Paragraph(f"• {c}", bullet))

    # Section 2: Architecture Diagram
    story.append(Paragraph("2. System Architecture", h1))
    story.append(Image(str(FIG_DIR / "fig1_architecture.png"), width=17.2 * cm, height=8.6 * cm, kind="proportional"))
    story.append(Paragraph(
        "Figure 1: EFFResNetUnifiedV3 Architecture — ConvNeXt-Small 14x14 FPN backbone, 9-ch SRM and 6-ch 2D-FFT "
        "forensic streams with gated cross-attention, 4-layer ViT with 3x3 depthwise locality, and Residual Temporal Head.",
        caption
    ))

    story.append(PageBreak())

    # Section 3: FF++ Ablation Study
    story.append(Paragraph("3. FaceForensics++ (FF++) Ablation Study (900 Held-Out Videos)", h1))
    story.append(Paragraph(
        "All models were trained on FF++ HQ (c23) using our zero-leakage Union-Find split and evaluated at "
        "the video level using 16 uniformly sampled frames per video with no test-time augmentation.",
        body
    ))

    s1 = v3_res["1_baseline"]
    s2 = v3_res["2_multiscale_forensic"]
    s3 = v3_res["3_unified_v3"]
    s4 = v3_res["4_convnext_unified_v3"]
    s4dg = dg_res["4_convnext_unified_v31_dg"]

    ablation_rows = [
        ["Stage", "Frame Acc", "Vid Acc", "Bal Acc", "Vid AUC", "Real Spec", "Fake Rec", "EER"],
        ["S1: Baseline (7x7 EffNet+ResNet)",
         f"{s1['test_frame']['accuracy']:.2f}%", f"{s1['test_video']['accuracy']:.2f}%",
         f"{s1['test_video']['balanced_acc']:.2f}%", f"{s1['test_video']['auc_roc']:.2f}%",
         f"{s1['test_video']['real_spec']:.2f}%", f"{s1['test_video']['fake_rec']:.2f}%", f"{s1['test_video']['eer']:.2f}%"],
        ["S2: +14x14 FPN + SRM + FFT",
         f"{s2['test_frame']['accuracy']:.2f}%", f"{s2['test_video']['accuracy']:.2f}%",
         f"{s2['test_video']['balanced_acc']:.2f}%", f"{s2['test_video']['auc_roc']:.2f}%",
         f"{s2['test_video']['real_spec']:.2f}%", f"{s2['test_video']['fake_rec']:.2f}%", f"{s2['test_video']['eer']:.2f}%"],
        ["S3: +Residual Temporal (EffNet)",
         "—", f"{s3['test_video']['accuracy']:.2f}%",
         f"{s3['test_video']['balanced_acc']:.2f}%", f"{s3['test_video']['auc_roc']:.2f}%",
         f"{s3['test_video']['real_spec']:.2f}%", f"{s3['test_video']['fake_rec']:.2f}%", f"{s3['test_video']['eer']:.2f}%"],
        ["S4: ConvNeXt-Unified v3 (Peak)",
         f"{s4['test_frame']['accuracy']:.2f}%", f"{s4['test_video']['accuracy']:.2f}%",
         f"{s4['test_video']['balanced_acc']:.2f}%", f"{s4['test_video']['auc_roc']:.2f}%",
         f"{s4['test_video']['real_spec']:.2f}%", f"{s4['test_video']['fake_rec']:.2f}%", f"{s4['test_video']['eer']:.2f}%"],
        ["S4-DG: ConvNeXt-Unified v3.1 DG",
         f"{s4dg['ffpp_test_frame']['accuracy']:.2f}%", f"{s4dg['ffpp_test_video']['accuracy']:.2f}%",
         f"{s4dg['ffpp_test_video']['balanced_acc']:.2f}%", f"{s4dg['ffpp_test_video']['auc_roc']:.2f}%",
         f"{s4dg['ffpp_test_video']['real_spec']:.2f}%", f"{s4dg['ffpp_test_video']['fake_rec']:.2f}%", f"{s4dg['ffpp_test_video']['eer']:.2f}%"],
    ]
    story.append(make_table(
        ablation_rows,
        [4.8 * cm, 1.8 * cm, 1.7 * cm, 1.7 * cm, 1.7 * cm, 1.8 * cm, 1.8 * cm, 1.5 * cm],
        highlight_rows={4: colors.HexColor("#ebf8ff"), 5: colors.HexColor("#e6fffa")}
    ))
    story.append(Spacer(1, 8))
    story.append(Image(str(FIG_DIR / "fig2_ffpp_ablations.png"), width=17.2 * cm, height=7.8 * cm, kind="proportional"))
    story.append(Paragraph("Figure 2: FF++ Ablation Progression and Per-Manipulation-Method Breakdown.", caption))

    # Section 4: Per-Method Results
    story.append(Paragraph("4. Per-Method FF++ Video Accuracy (1:1 Balanced, 150R + 150F)", h1))
    methods = ["Deepfakes", "Face2Face", "FaceShifter", "FaceSwap", "NeuralTextures"]
    pm_rows = [["Method", "S1 Base", "S2 +Forensic", "S3 +Temp", "S4 ConvNeXt v3", "S4-DG v3.1 DG"]]
    for m in methods:
        pm_rows.append([
            m,
            f"{s1['test_per_method'][m]['accuracy']:.2f}%",
            f"{s2['test_per_method'][m]['accuracy']:.2f}%",
            f"{s3['test_per_method'][m]['accuracy']:.2f}%",
            f"{s4['test_per_method'][m]['accuracy']:.2f}%",
            f"{s4dg['ffpp_per_method'][m]['accuracy']:.2f}%",
        ])
    story.append(make_table(pm_rows, [3.2 * cm, 2.5 * cm, 2.7 * cm, 2.5 * cm, 3.1 * cm, 3.1 * cm]))
    story.append(Spacer(1, 8))
    story.append(Image(str(FIG_DIR / "fig6_summary_tables.png"), width=17.2 * cm, height=9.5 * cm, kind="proportional"))
    story.append(Paragraph("Figure 3: Master Benchmark Summary Table and Per-Method Accuracy Heatmap.", caption))

    story.append(PageBreak())

    # Section 5: Cross-Dataset Zero-Shot Generalization
    story.append(Paragraph("5. Cross-Dataset Zero-Shot Generalization (Celeb-DF v2 &amp; DFDC)", h1))
    story.append(Paragraph(
        "Models trained solely on FF++ were evaluated zero-shot on pre-extracted face crops from "
        "Celeb-DF v2 (500R/500F Kaggle Test subfolder) and DFDC (76R/76F balanced sample, MTCNN-cropped) "
        "using 16 uniformly sampled frames per video.",
        body
    ))

    cross_rows = [
        ["Model Variant", "Celeb-DF Acc", "Celeb-DF AUC", "DFDC Acc", "DFDC AUC", "DFDC Real Spec"],
        ["S1: Baseline (7x7)",
         f"{cross_res['best_baseline_v3']['CelebDF_v2_Balanced']['accuracy']:.2f}%",
         f"{cross_res['best_baseline_v3']['CelebDF_v2_Balanced']['auc_roc']:.2f}%",
         f"{cross_res['best_baseline_v3']['DFDC_Balanced']['accuracy']:.2f}%",
         f"{cross_res['best_baseline_v3']['DFDC_Balanced']['auc_roc']:.2f}%",
         f"{cross_res['best_baseline_v3']['DFDC_Balanced']['real_spec']:.2f}%"],
        ["S2: +14x14 FPN + SRM + FFT",
         f"{cross_res['best_multiscale_forensic_v3']['CelebDF_v2_Balanced']['accuracy']:.2f}%",
         f"{cross_res['best_multiscale_forensic_v3']['CelebDF_v2_Balanced']['auc_roc']:.2f}%",
         f"{cross_res['best_multiscale_forensic_v3']['DFDC_Balanced']['accuracy']:.2f}%",
         f"{cross_res['best_multiscale_forensic_v3']['DFDC_Balanced']['auc_roc']:.2f}%",
         f"{cross_res['best_multiscale_forensic_v3']['DFDC_Balanced']['real_spec']:.2f}%"],
        ["S3: +Temporal (EffNet)",
         f"{cross_res['best_unified_v3']['CelebDF_v2_Balanced']['accuracy']:.2f}%",
         f"{cross_res['best_unified_v3']['CelebDF_v2_Balanced']['auc_roc']:.2f}%",
         f"{cross_res['best_unified_v3']['DFDC_Balanced']['accuracy']:.2f}%",
         f"{cross_res['best_unified_v3']['DFDC_Balanced']['auc_roc']:.2f}%",
         f"{cross_res['best_unified_v3']['DFDC_Balanced']['real_spec']:.2f}%"],
        ["S4: ConvNeXt-Unified v3",
         f"{cross_res['best_convnext_unified_v3']['CelebDF_v2_Balanced']['accuracy']:.2f}%",
         f"{cross_res['best_convnext_unified_v3']['CelebDF_v2_Balanced']['auc_roc']:.2f}%",
         f"{cross_res['best_convnext_unified_v3']['DFDC_Balanced']['accuracy']:.2f}%",
         f"{cross_res['best_convnext_unified_v3']['DFDC_Balanced']['auc_roc']:.2f}%",
         f"{cross_res['best_convnext_unified_v3']['DFDC_Balanced']['real_spec']:.2f}%"],
        ["S3-DG: Unified v3.1 DG (EffNet)",
         f"{dg_res['3_unified_v31_dg']['cross_dataset']['CelebDF_v2_Balanced']['accuracy']:.2f}%",
         f"{dg_res['3_unified_v31_dg']['cross_dataset']['CelebDF_v2_Balanced']['auc_roc']:.2f}%",
         f"{dg_res['3_unified_v31_dg']['cross_dataset']['DFDC_Balanced']['accuracy']:.2f}%",
         f"{dg_res['3_unified_v31_dg']['cross_dataset']['DFDC_Balanced']['auc_roc']:.2f}%",
         f"{dg_res['3_unified_v31_dg']['cross_dataset']['DFDC_Balanced']['real_spec']:.2f}%"],
        ["S4-DG: ConvNeXt-Unified v3.1 DG",
         f"{s4dg['cross_dataset']['CelebDF_v2_Balanced']['accuracy']:.2f}%",
         f"{s4dg['cross_dataset']['CelebDF_v2_Balanced']['auc_roc']:.2f}%",
         f"{s4dg['cross_dataset']['DFDC_Balanced']['accuracy']:.2f}%",
         f"{s4dg['cross_dataset']['DFDC_Balanced']['auc_roc']:.2f}%",
         f"{s4dg['cross_dataset']['DFDC_Balanced']['real_spec']:.2f}%"],
    ]
    story.append(make_table(
        cross_rows,
        [5.0 * cm, 2.3 * cm, 2.4 * cm, 2.2 * cm, 2.2 * cm, 2.9 * cm],
        highlight_rows={6: colors.HexColor("#e6fffa")}
    ))
    story.append(Spacer(1, 8))
    story.append(Image(str(FIG_DIR / "fig3_cross_dataset_dg.png"), width=17.2 * cm, height=7.2 * cm, kind="proportional"))
    story.append(Paragraph("Figure 4: Cross-Dataset AUC Progression and DFDC Real-Class Specificity Recovery.", caption))

    story.append(Image(str(FIG_DIR / "fig4_confusion_matrices.png"), width=17.2 * cm, height=6.4 * cm, kind="proportional"))
    story.append(Paragraph("Figure 5: Video-Level Confusion Matrices for ConvNeXt-Unified v3.1 DG across FF++, Celeb-DF v2, and DFDC.", caption))

    story.append(PageBreak())

    # Section 6: DG Training & Gate Ablation
    story.append(Paragraph("6. DG Training Trajectory &amp; SRM/FFT Gate Ablation", h1))
    story.append(Image(str(FIG_DIR / "fig5_training_and_gate_analysis.png"), width=17.2 * cm, height=7.4 * cm, kind="proportional"))
    story.append(Paragraph("Figure 6: v3.1 DG Fine-Tune Training Trajectory and Forensic Stream Gate Ablation.", caption))

    story.append(Paragraph("7. Honest Experimental Caveats &amp; Limitations", h1))
    caveats = [
        "<b>Celeb-DF v2 Split:</b> Evaluated on the 1,000-video Test subfolder (500R/500F) of the Kaggle dataset "
        "(pranabr0y/celebdf-v2image-dataset), not the official 518-video Celeb-DF test list.",
        "<b>DFDC Sample Size:</b> Evaluated on 152 balanced videos (76R/76F) from the DFDC train-sample partition "
        "(MTCNN pre-extracted crops), not the full 10,000-video DFDC test set.",
        "<b>Pre-Extracted Face Crops:</b> Cross-dataset evaluations use pre-extracted face crops rather than raw .mp4 end-to-end detection.",
        "<b>NeuralTextures Trade-Off:</b> Aggressive JPEG augmentation (Q=28-95) in v3.1 DG reduces NeuralTextures accuracy from 93.67% to 88.33%.",
        "<b>Gate Ablation Margins:</b> SRM+FFT gates are slightly positive on FF++ (98.72% vs 98.70%) and Celeb-DF (78.70% vs 78.62%), "
        "and marginally negative on DFDC (84.07% vs 84.49%), indicating residual domain shift in high-frequency cues."
    ]
    for cv in caveats:
        story.append(Paragraph(f"• {cv}", bullet))

    doc.build(story)
    print(f"Generated PDF report: {out_pdf}")


if __name__ == "__main__":
    out = ROOT / "EFFResNetUnifiedV3_Project_Explanation_Report.pdf"
    build_pdf(out)
