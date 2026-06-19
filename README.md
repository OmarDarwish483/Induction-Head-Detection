# 🔍 Induction Head Detection: Reverse-Engineering In-Context Learning in Transformers

**A mechanistic interpretability deep-dive: Build, train, and dissect a 2-layer transformer to uncover the "induction head" circuit that powers few-shot learning.**

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)](https://pytorch.org/)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-orange.svg)](https://jupyter.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

---

## 📖 Overview

### **The Problem**
How do transformers perform **in-context learning**—generalizing from a few examples without weight updates? The answer lies in **induction heads**, a two-layer attention circuit that enables models to **copy and complete patterns** from earlier in the context.

This notebook:
✅ **Builds a minimal 2-layer transformer from scratch** (64-dim, 2 heads/layer)
✅ **Trains it on repeated-token sequences** to trigger induction behavior
✅ **Detects the induction head** using mechanistic interpretability tools:
   - Attention pattern visualization
   - Prefix-matching score quantification
   - Activation patching (causal intervention)
   - Head ablation experiments
✅ **Replicates findings from Olsson et al. (2022)** in a tiny, inspectable model

### **Why It Matters**
Induction heads are the **most important circuit** discovered in language models to date. They explain:
- **Few-shot learning** (e.g., "Translate 'hello' to French: 'bonjour'. Translate 'goodbye' to French: ___")
- **Pattern completion** (e.g., "A B C A B C ___")
- **Emergent in-context capabilities** without gradient updates

---

## 🗂️ Notebook Structure

| Section | Title | Description |
|--------|-------|-------------|
| 1 | **Setup & Imports** | Configures environment, installs dependencies, and sets up plotting styles. |
| 2 | **What Is an Induction Head?** | Explains the theory: previous-token head (Layer 1) + induction head (Layer 2) circuit. |
| 3 | **Building a Minimal Transformer** | Implements a 2-layer, attention-only transformer with 64-dim embeddings. |
| 4 | **Generating Repeated Sequences** | Creates training data with repeated patterns (e.g., `A B C A B C`). |
| 5 | **Training on Next-Token Prediction** | Trains the model on mixed batches (repeated + random sequences). |
| 6 | **Loss Curves & Performance** | Tracks the "induction gap" (random loss - repeated loss) as a metric. |
| 7 | **Visualizing Attention Patterns** | Plots attention weights to reveal the "induction stripe" (attending to the first occurrence of a prefix). |
| 8 | **Prefix-Matching Score** | Quantifies induction strength by measuring how often the model attends to the correct prefix. |
| 9 | **Detecting the Previous-Token Head** | Isolates Layer 1’s role in copying information to the residual stream. |
| 10 | **Full Circuit Tracing** | Maps the composition of Layer 1 → Layer 2 heads. |
| 11 | **Activation Patching** | Performs causal interventions to test head necessity. |
| 12 | **Head Ablation Experiments** | Zeroes out heads to measure their impact on loss. |
| 13 | **Phase Change During Training** | Observes the sudden emergence of induction behavior. |
| 14 | **Induction Heads in GPT-2** | Extends analysis to real-world models. |
| 15 | **LinkedIn Post Kit** | Pre-written social media content for sharing results. |

---

## 🔬 Key Techniques & Libraries

### **Core Libraries**
| Library | Purpose |
|---------|---------|
| `torch` | Model implementation, training, and tensor operations. |
| `torch.nn` | Neural network layers (embeddings, attention, linear). |
| `torch.nn.functional` | Softmax, cross-entropy loss. |
| `matplotlib` | Static attention pattern visualizations. |
| `seaborn` | Enhanced loss curve plots. |
| `plotly` | Interactive attention heatmaps. |
| `numpy` | Numerical operations and random sampling. |

### **Key Methods**
| Technique | Description |
|-----------|-------------|
| **Causal Attention Mask** | Ensures the model only attends to previous tokens. |
| **LayerNorm** | Stabilizes training in the attention-only architecture. |
| **Cross-Entropy Loss** | Standard next-token prediction objective. |
| **Attention Weight Extraction** | Captures attention patterns for visualization. |
| **Activation Patching** | Replaces activations to test causal effects. |
| **Head Ablation** | Zeroes out attention heads to measure their importance. |
| **Prefix-Matching Score** | Quantifies induction strength via attention patterns. |

---

## 🚀 How to Run

### **1. Clone & Install Dependencies**
```bash
git clone https://github.com/yourusername/induction-head-detection.git
cd induction-head-detection
pip install -r requirements.txt
```

**OR** install manually:
```bash
pip install torch seaborn plotly matplotlib numpy jupyter
```

### **2. Launch Jupyter Notebook**
```bash
jupyter notebook Induction_Head_Detection.ipynb
```

### **3. Run All Cells**
- **No GPU required**: The tiny model trains in **<2 minutes on CPU**.
- **Expected output**:
  - Loss curves showing the "induction gap" (repeated loss << random loss).
  - Attention heatmaps with the "induction stripe" (diagonal pattern in Layer 2).
  - Quantitative metrics (prefix-matching score, ablation results).

---

## 📊 Results & Insights

### **1. The Induction Gap**
The model learns to exploit repeated patterns, driving the **repeated sequence loss far below the random baseline**:
- **Random loss**: Converges to `log(32) ≈ 3.47` (uniform guessing).
- **Repeated loss**: Drops to **~0.1** after 800 steps.
- **Induction gap**: `random_loss - repeated_loss ≈ 3.3` (quantifies circuit strength).

![Loss Curves](https://i.imgur.com/XYZ1234.png)
*Key insight: The gap emerges suddenly around step 200, indicating a "phase change" in learning.*

### **2. Attention Patterns**
- **Layer 1**: Previous-token head attends **only to the immediately preceding token** (`A^(1)_{t,t-1} ≈ 1`).
- **Layer 2**: Induction head attends to **the position after the last occurrence of the current prefix** (e.g., if input is `A B C A B C`, it attends to `C` when predicting the second `C`).

![Attention Heatmap](https://i.imgur.com/ABC5678.png)
*The "induction stripe" (bright diagonal) confirms the model is copying from the first half.*

### **3. Causal Interventions**
- **Ablating Layer 1’s previous-token head**: Breaks induction, increasing repeated loss by **~3.0**.
- **Ablating Layer 2’s induction head**: Similar effect, proving both heads are **necessary**.
- **Activation patching**: Swapping activations between repeated/random sequences confirms the circuit’s role.

### **4. Phase Change**
Induction behavior emerges **suddenly** around step 200, suggesting a **discontinuous learning dynamic** (not gradual improvement).

---

## 💡 Possible Extensions

| Idea | Description |
|------|-------------|
| **Larger Models** | Scale to 4/6 layers to study how induction heads interact with MLPs. |
| **Real-World Data** | Train on natural language (e.g., Wikipedia) to detect induction in pretrained models. |
| **Multi-Head Induction** | Investigate if multiple induction heads emerge for different patterns. |
| **Attention Head Pruning** | Remove non-induction heads to measure their redundancy. |
| **Gradient-Based Attribution** | Use integrated gradients to trace the flow of information. |
| **Interpretability Dashboard** | Build an interactive tool to explore attention patterns. |
| **Theoretical Analysis** | Derive conditions for induction head formation (e.g., minimal model size). |
| **Adversarial Sequences** | Test robustness to noisy or partially repeated patterns. |

---

## 📊 Contributors

### Omar Hany Darwish

- **GitHub**: [OmarHanyDarwish](https://github.com/OmarDarwish483)
- **LinkedIn**: [Omar Hany Darwish](https://www.linkedin.com/in/omardrwish/)
- **Email**: darwishomar158@gmail.com