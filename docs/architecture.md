# StageMamba Architecture Details

## Overview

StageMamba is a **Stage-Aware Multi-Level Feature Fusion** framework that combines:

1. **EfficientNet-B4 Backbone** — hierarchical feature extraction
2. **MLFF Module** — multi-scale feature fusion
3. **VSS-Mamba Encoder** — efficient long-range dependency modeling
4. **MLP Classifier** — 10-class disease prediction

---

## Component Details

### 1. EfficientNet-B4 Backbone

Produces 4 feature maps from stages 2–5:

| Stage | Channels | Spatial Stride | Features captured |
|-------|----------|----------------|-------------------|
| C2    | 24       | 4×             | Edges, vessel textures |
| C3    | 32       | 8×             | Low-level patterns |
| C4    | 56       | 16×            | Mid-level structures |
| C5    | 160      | 32×            | Semantic lesion patterns |

---

### 2. Multi-Level Feature Fusion (MLFF)

Four sub-modules:

#### (a) Stage Enhancer
- Depthwise conv → Dilated conv (dilation=2) → Channel Attention → Spatial Attention → Skip connection
- Refines each stage independently

#### (b) Lateral Reduce
- 1×1 Conv + BN + SiLU
- Compresses channels to unified `mid_channels=64`

#### (c) Fuse Mix
- Cross-stage concatenation + Depthwise-separable Conv
- Aggregates adjacent pyramid levels (C2+C3 → P2, C3+C4 → P3, C4+C5 → P4)

#### (d) Unify Channel
- Concatenates P2, P3↑, P4↑ (all upsampled to P2 spatial size)
- 1×1 Conv projects to `out_channels=256`

---

### 3. VSS-Mamba Encoder

**Selective State-Space Model** applied in 4 directions:

- Row-forward scan
- Row-backward scan  
- Column-forward scan
- Column-backward scan

Outputs averaged over all 4 directions for robustness.

**Advantages over Transformers:**
- Linear O(L) complexity vs. quadratic O(L²) self-attention
- Faster inference for high-resolution fundus images
- Residual paths + LayerNorm for training stability

**SSM Block internals:**
```
LayerNorm → Linear_in → [Conv1D → SiLU → SSM] ⊗ [SiLU(z)] → Linear_out → + residual
```

---

### 4. MLP Classifier

```
GlobalAvgPool → Flatten → FC(256→512) → GELU → Dropout(0.3) → FC(512→10)
```

---

## Training Configuration (Paper)

| Setting          | Value            |
|------------------|------------------|
| Optimizer        | Adam             |
| Learning rate    | 1e-4             |
| LR schedule      | Cosine annealing |
| Batch size       | 16               |
| Epochs           | 30               |
| Image size       | 380×380          |
| Loss             | CrossEntropy (label_smoothing=0.1) |
| AMP              | ✅               |
| Weight decay     | 1e-4             |

---

## Parameter Count

| Component     | Parameters |
|---------------|------------|
| EfficientNet-B4 backbone | ~17.6M |
| MLFF          | ~1.2M      |
| VSS Encoder   | ~3.1M      |
| MLP Head      | ~0.3M      |
| **Total**     | **~22.2M** |
