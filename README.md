# Breast Cancer Detection via Thermography: ViT vs. Hybrid Quantum-Classical ML

**Project ID:** ID4801-P150  
**Authors:** [B. Lepakshi Kalyan](https://github.com/lepakshikalyan) & [K. Bala Krishna](https://github.com/BalaKrishna1015)  
**Mentor:** Dr. M. Sabarimalai Manikandan (IIT Palakkad)

Binary classification (**Benign** vs. **Malignant**) of segmented breast infrared thermograms from the **DMR-IR benchmark**, comparing a classical **Vision Transformer (ViT-Base/16)** against a **Hybrid CNN-Quantum Machine Learning (CNN-QML)** classifier implemented natively in PyTorch.

---

## Key Results (DMR-IR Benchmark)

| Model | Parameters | Test Accuracy | Sensitivity (Malignant) | Specificity (Benign) | F1-Score |
|---|---:|---:|---:|---:|---:|
| **Hybrid CNN-QML (4 qubits, 2 layers)** | **102,310** | **79.59%** | **85.19%** | **74.84%** | **0.7961** |
| ViT-Base/16 (Run 1, Epoch 9) | ~86,000,000 | 70.41% | 85.19% | 57.86% | 0.7004 |
| ViT-Base/16 (Run 3, Epoch 2) | ~86,000,000 | 65.31% | 45.19% | 82.39% | — |
| ViT-Base/16 (Run 2, Epoch 6) | ~86,000,000 | 63.95% | 86.67% | 44.65% | — |
| Hybrid ViT-QML (frozen backbone) | 51,142 trainable | 56.80% | 81.48% | 35.85% | 0.5469 |

- **840x parameter reduction** with Hybrid CNN-QML (`102,310` vs. `~86M` parameters) and **+9.18% accuracy** over the best ViT run.
- **No external quantum libraries required**: the 4-qubit Variational Quantum Circuit (`QuantumLayer` in `src/qml_model.py`) simulates statevectors, angle encoding, `RY`/`RZ` rotations, ring `CNOT` entanglement, and Pauli-Z expectation measurements in native `torch.complex64` with end-to-end autograd.

---

## Architectures & Visual Results

### Hybrid CNN-QML Architecture
![Hybrid CNN-QML Architecture](results/report_figures/fig_architecture_cnn_qml.png)

### Vision Transformer (ViT-Base/16) Architecture
![ViT-Base/16 Architecture](results/report_figures/fig_architecture_vit.png)

### Performance Comparison & Confusion Matrices
| Model Comparison | Confusion Matrices |
|---|---|
| ![Model Comparison](results/report_figures/fig5_model_comparison_barchart.png) | ![Confusion Matrices](results/report_figures/fig3_confusion_matrices.png) |

---

## Repository Structure

```text
├── app.py                              # Streamlit GUI for live thermogram classification
├── requirements.txt                    # Python dependencies
├── .gitignore                          # Excludes raw datasets, large checkpoints, and logs
├── src/
│   ├── config.py                       # Paths, transforms, and training hyperparameters
│   ├── preprocess_dmr.py               # DMR-IR archive extraction and patient-level splits
│   ├── preprocess.py                   # Legacy IIR dataset preprocessing pipeline
│   ├── dataset.py                      # PyTorch Dataset, augmentations, and weighted DataLoaders
│   ├── model.py                        # BreastCancerViT (ViT-Base/16 + custom MLP head)
│   ├── qml_model.py                    # QuantumLayer, HybridCNNQuantumClassifier, HybridViTQuantumClassifier
│   ├── train.py                        # ViT training loop with AMP, AdamW, and CosineAnnealingLR
│   ├── train_qml.py                    # Hybrid QML training and isolated test evaluation
│   ├── evaluate.py                     # Standalone ViT test evaluation and ROC/PR/CM plots
│   ├── eda.py                          # Exploratory data analysis plots
│   └── utils.py                        # Metrics, logging, checkpointing, EarlyStopping, plotting
├── data/
│   ├── raw/.gitkeep                    # Place raw dataset files here (not tracked in Git)
│   └── processed/split_info.json       # Patient-level DMR-IR split metadata
└── results/
    ├── report_figures/                 # Architecture diagrams and comparison figures
    └── qml_results/models/
        └── best_cnn_qml_model.pth      # Trained CNN-QML checkpoint (417 KB) for instant demo
```

> **Note on `data/` and `results/`:** Raw/processed thermal images (`archive.zip`) and the ~985 MB ViT checkpoint are excluded via `.gitignore` to keep the repository lightweight and within GitHub file-size limits. The 417 KB `best_cnn_qml_model.pth` checkpoint is included so the GUI demo runs immediately after cloning.

---

## Quick Start

### 1. Install Dependencies
```bash
python -m venv venv
# Windows: venv\Scripts\activate
# Linux/macOS: source venv/bin/activate
pip install -r requirements.txt
```

### 2. Run the Streamlit GUI Demo
```bash
streamlit run app.py
```
Upload any PNG/JPG/JPEG breast thermogram; images are automatically resized to `224x224` and normalized using ImageNet statistics before inference.

### 3. Prepare Dataset & Train from Scratch
1. Place the DMR-IR archive (`archive.zip`) in the repository root and run patient-level preprocessing:
   ```bash
   python -m src.preprocess_dmr
   ```
2. Train and evaluate **Hybrid CNN-QML**:
   ```bash
   python -m src.train_qml --model cnn --qubits 4 --layers 2 --epochs 15
   ```
3. Train and evaluate **ViT-Base/16**:
   ```bash
   python -m src.train
   python -m src.evaluate
   ```
