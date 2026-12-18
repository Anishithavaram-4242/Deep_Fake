# EFFResNetUnifiedV3 & v3.1 Domain Generalization

> **UROP Research Project** — Multi-Scale Spatio-Frequency Steganalysis with Residual Temporal Consistency for Generalizable Deepfake Video Detection

---

## Package Structure

```
EFFResNetUnifiedV3_Complete_Project/
├── README.md                                          # Project guide, results, & git setup
├── app.py                                             # Interactive Streamlit Deepfake Video Detector
├── requirements.txt                                   # Python dependencies
├── .gitignore                                         # Excludes large .pth checkpoints & cache
├── push_to_github.bat                                 # Ready-to-run GitHub push script
│
├── sample_data/                                       # 10 Verified Single-Face Test Clips (5 Real / 5 Fake)
│   ├── real/                                          # FF++ (2), Celeb-DF v2 (2), DFDC (1)
│   └── fake/                                          # FF++ DF/FS (2), Celeb-DF v2 (2), DFDC (1)
│
├── docs/                                              # Project Explanation PDFs (for Sir / Review)
│   ├── EFFResNetUnifiedV3_Project_Explanation_Report.pdf  # ★ Updated v3 + v3.1 DG Complete Report
│   ├── EFFResNet_Unified_BlackInk_Complete_Report.pdf     # Earlier v1/v2 Black-Ink Report
│   └── UROP_Deepfake_Project_Comprehensive_Report.pdf     # Earlier UROP Comprehensive Report
│
├── figures/                                           # Fresh 300-DPI Graphs, Tables & Diagrams
│   ├── fig1_architecture.png                          # Full EFFResNetUnifiedV3 architecture schematic
│   ├── fig2_ffpp_ablations.png                        # FF++ ablation progression + per-method chart
│   ├── fig3_cross_dataset_dg.png                      # Cross-dataset AUC + DFDC recovery chart
│   ├── fig4_confusion_matrices.png                    # Video-level confusion matrices (FF++/Celeb-DF/DFDC)
│   ├── fig5_training_and_gate_analysis.png            # DG training trajectory + SRM/FFT gate ablation
│   └── fig6_summary_tables.png                        # Master summary table + per-method accuracy heatmap
│
├── paper/                                             # IEEEtran Conference Paper (Overleaf-ready)
│   ├── main.tex                                       # 13-page Q1-style IEEEtran paper
│   ├── references.bib                                 # 22 BibTeX references
│   └── figures/                                       # Copy of all 6 figures for Overleaf compilation
│
├── results/                                           # Verified Kaggle Experiment JSON Logs
│   ├── v3_ablation_results.json                       # FF++ 4-stage ablation + per-method + gate ablation
│   ├── cross_dataset_v3_summary.json                  # Zero-shot Celeb-DF v2 & DFDC (v3 models)
│   └── v31_dg_results.json                            # v3.1 DG fine-tune + FF++ & cross-dataset results
│
├── src/                                               # Core PyTorch Source Code
│   ├── models/effresnet_v3.py                         # EFFResNetUnifiedV3 (all 4 stages + ConvNeXt)
│   ├── data/dataset.py                                # Zero-leakage Union-Find FF++ split builder
│   ├── data/forensic_aug.py                           # Symmetric JPEG, downscale, & clean SBI augmentations
│   ├── training/trainer.py                            # Training loop utilities
│   └── utils/metrics.py                               # Video/frame AUC, EER, BalAcc, RealSpec, FakeRec
│
├── scripts/                                           # Pipeline Generators, Figure Scripts & Inference
│   ├── generate_v3_pipeline.py                        # Generates Kaggle v3 training notebook
│   ├── generate_v31_pipeline.py                       # Generates Kaggle v3.1 DG fine-tune notebook
│   ├── generate_paper_figures.py                    # Generates fig1–fig5 at 300 DPI
│   ├── generate_extra_table_figure.py                 # Generates fig6 (master table & heatmap) at 300 DPI
│   ├── generate_v3_report_pdf.py                      # Generates EFFResNetUnifiedV3_Project_Explanation_Report.pdf
│   └── predict.py                                     # Video/image inference script
│
└── notebooks/                                         # Kaggle Notebooks (v3 train, v3 eval, v3.1 DG)
```

---

## Key Verified Results (Zero Actor Leakage)

- **Final Model:** `ConvNeXt-Unified v3.1 DG` (59.15M parameters, 10.45 GFLOPs/frame)
- **FF++ Held-Out Test (900 videos, Union-Find zero actor leakage):**
  - `ConvNeXt-Unified v3` (Clean Peak): **96.33% Video Acc** | **96.73% Bal Acc** | **99.18% AUC** | **3.80% EER**
  - `ConvNeXt-Unified v3.1 DG` (Final): **95.44% Video Acc** | **96.47% Bal Acc** | **98.72% AUC** | **98.00% Real Spec**
- **Zero-Shot Celeb-DF v2 (500R / 500F Kaggle Test subfolder):**
  - `ConvNeXt-Unified v3.1 DG`: **78.70% AUC** (66.30% Acc)
  - `ConvNeXt-Unified v3`: **78.91% AUC** (71.50% Acc)
- **Zero-Shot DFDC (76R / 76F MTCNN-cropped balanced subset):**
  - `ConvNeXt-Unified v3.1 DG`: **84.07% AUC** | **76.97% Acc** | **86.84% Real Spec** (recovered from 2.63%!)

---

## Running the Streamlit Demo

```bash
pip install -r requirements.txt
streamlit run app.py
```

Place trained `.pth` checkpoints under `kernel_outputs_v31_dg/output_v31/` (`best_convnext_unified_v31_dg.pth`) or `kernel_outputs_v3_train/output_v3/` (`best_convnext_unified_v3.pth`), then open `http://localhost:8501` and upload a video or choose any clip from `sample_data/`.

---

## Pushing to GitHub

To initialize and push this folder to your GitHub repository:

```bash
git init
git branch -M main
git remote add origin https://github.com/Anishithavaram-4242/Deep_Fake.git
git add .
git commit -m "Add EFFResNetUnifiedV3 & v3.1 DG complete project, figures, PDF report, and IEEE paper"
git push -u origin main
```

---

## Contributors

- **Anishitha Varma** (`Anishithavaram-4242`)

> **Note:** Trained `.pth` model weights (127–237 MB each) are excluded from this archive to keep it lightweight for GitHub, Overleaf, and review uploads. All checkpoints are archived locally and on Kaggle (`ramasanju/effresnet-v3-ablation` and `ramasanju/effresnet-v3-1-domain-generalization-finetune`).

