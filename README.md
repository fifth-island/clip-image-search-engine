# CLIP-Based Semantic Image Search Engine

A zero-shot semantic image search engine that retrieves images from natural language queries using [OpenAI CLIP](https://github.com/openai/CLIP). Type a description like *"a bright yellow flower in sunlight"* and get back the most relevant images — no tags, filenames, or metadata needed.

<p align="center">
  <img src="figures/2_0_search_pipeline.png" width="700" alt="Search pipeline"/>
</p>

## Highlights

| Metric | Score (K=10) |
|--------|:---:|
| mAP | 71.9% |
| MRR | 90.5% |
| NDCG | 91.3% |
| Precision@10 | 78.7% |
| Complex query P@10 | 90.0% |

## How It Works

1. **Offline indexing** — Pre-compute CLIP ViT-B/32 image embeddings for all 10,000 CIFAR-100 test images (512-d, L2-normalized).
2. **Online querying** — Encode the user's text query with CLIP's text encoder, compute cosine similarity (a single matrix-vector dot product), and return the top-K most similar images.

<p align="center">
  <img src="figures/2_0_architecture_overview.png" width="700" alt="Architecture overview"/>
</p>

## Example Results

### Simple Queries

| Query | Precision |
|-------|:---------:|
| "a photo of a sunflower" | 100% (5/5) |
| "a red bicycle on the road" | 80% (4/5) |
| "a person with a green background" | 0% (0/5) |
| "an animal in nature" | 100% (5/5) |

<p align="center">
  <img src="figures/2_3_test1_sunflower.png" width="700" alt="Sunflower query results"/>
</p>

### Complex Free-Form Queries

| Query | Precision@10 |
|-------|:---:|
| "a bright yellow flower in sunlight" | 90% |
| "a large vehicle driving on the street" | 90% |
| "a small furry animal sitting on grass" | 90% |
| "an old stone building with towers" | 100% |
| "an insect with colorful wings" | 80% |

<p align="center">
  <img src="figures/4_2_query4.png" width="700" alt="Stone building query results"/>
</p>

## Exploratory Data Analysis

Before building the search engine, we performed a thorough EDA to understand CLIP's behavior on CIFAR-100.

### CLIP Embedding Space (t-SNE)

A t-SNE projection of CLIP image embeddings reveals clear semantic clustering — flowers group together, vehicles cluster separately, animals form their own neighborhoods. This confirms CLIP captures high-level semantic structure even from 32×32 images.

<p align="center">
  <img src="figures/1_3_tsne_embeddings.png" width="600" alt="t-SNE embeddings"/>
</p>

### Zero-Shot Classification Accuracy

Using CLIP's zero-shot capability, accuracy varies significantly across classes. Some (sunflower, castle) are nearly perfect while others (crocodile, bicycle) are frequently confused — directly predicting which search queries will be easy vs. hard.

<p align="center">
  <img src="figures/1_4_zeroshot_accuracy.png" width="700" alt="Zero-shot accuracy"/>
</p>

### Cross-Modal Similarity Heatmap

Strong diagonal dominance in the similarity matrix confirms CLIP correctly aligns images with their text descriptions, with clear margin between relevant and irrelevant matches.

<p align="center">
  <img src="figures/1_5_similarity_heatmap.png" width="550" alt="Similarity heatmap"/>
</p>

### Prompt Sensitivity

CLIP is surprisingly robust to prompt wording — all semantically relevant prompts score well above negative controls, and adding visual attributes boosts similarity further.

<p align="center">
  <img src="figures/1_6_prompt_sensitivity.png" width="700" alt="Prompt sensitivity"/>
</p>

## Evaluation

We evaluated the engine with four standard IR metrics across 30 queries.

### Per-Query Average Precision

10/30 queries achieve perfect AP (1.0). The 5 worst queries (crocodile, bicycle, beetle, beaver, caterpillar) align with the hardest zero-shot classes from the EDA.

<p align="center">
  <img src="figures/3_3_per_query_ap.png" width="700" alt="Per-query AP"/>
</p>

### Multi-Metric Comparison Across K

| K | mAP | MRR | NDCG | P@K |
|---|:---:|:---:|:---:|:---:|
| 1 | 0.867 | 0.867 | 0.867 | 0.867 |
| 5 | 0.752 | 0.905 | 0.906 | 0.807 |
| 10 | 0.719 | 0.905 | 0.913 | 0.787 |
| 50 | 0.583 | 0.903 | 0.906 | 0.692 |

MRR and NDCG plateau from K ≈ 5 (~0.90), while mAP declines continuously — showing the engine's top results are strong but deeper ranks accumulate noise.

<p align="center">
  <img src="figures/3_8_all_metrics_vs_K.png" width="600" alt="All metrics vs K"/>
</p>

### Precision-Recall Curve

<p align="center">
  <img src="figures/3_7_precision_recall_curve.png" width="700" alt="Precision-Recall curve"/>
</p>

## Embedding Space Visualization

To understand *why* the search engine works, we visualize query positions in CLIP's image embedding space via t-SNE. Each query star is placed at the centroid of its top-5 retrieved images (to avoid the [modality gap](https://arxiv.org/abs/2203.02053) artifact).

<p align="center">
  <img src="figures/4_4_tsne_search_visualization.png" width="700" alt="t-SNE search visualization"/>
</p>

Every query lands squarely inside its target cluster — geometric evidence for the high retrieval precision.

## Key Findings

1. **CLIP enables effective zero-shot image retrieval** — mAP of 71.9% on 32×32 images across 100 fine-grained classes with zero domain adaptation.
2. **Navigational search excels** — MRR of 90.5% means users find a correct result at position 1 for 87% of queries.
3. **Ranking quality is top-heavy** — NDCG (91.3%) >> mAP (71.9%) tells us relevant results concentrate at the top, but noise enters deeper ranks.
4. **K = 5–10 is the practical sweet spot** — large enough for choice, small enough for >70% precision.
5. **Complex queries work well** (90% P@10) when attributes are visually consistent. Compositional queries with conflicting cues remain a weakness.
6. **Failure cases are predictable** — classes hard for zero-shot classification are consistently hard for retrieval.

## Repository Structure

```
clip-image-search-engine/
├── README.md                  ← This file
├── notebook.ipynb             ← Full Jupyter notebook (EDA + search engine + evaluation)
├── figures/                   ← All generated visualizations (28 PNGs)
│   ├── 1_1_class_distribution.png
│   ├── 1_2_sample_images.png
│   ├── ...
│   └── 4_4_tsne_search_visualization.png
├── docs/
│   ├── report.pdf             ← Full technical report (LaTeX-compiled)
│   └── report.tex             ← LaTeX source
├── LICENSE
└── .gitignore
```

## Setup & Usage

### Requirements

```
torch
torchvision
clip  # pip install git+https://github.com/openai/CLIP.git
scikit-learn
matplotlib
seaborn
numpy
```

### Quick Start

```python
import clip
import torch
from torchvision.datasets import CIFAR100

# Load model
device = "cuda" if torch.cuda.is_available() else "cpu"
model, preprocess = clip.load("ViT-B/32", device=device)

# Load dataset
dataset = CIFAR100(root="./data", train=False, download=True)

# Pre-compute image embeddings (done once)
# ... see notebook for full implementation

# Search!
results = search("a bright yellow flower in sunlight", top_k=10)
```

See [notebook.ipynb](notebook.ipynb) for the complete implementation.

## Tools & Technologies

| Component | Tool |
|-----------|------|
| Model | OpenAI CLIP ViT-B/32 |
| Framework | PyTorch |
| Dataset | CIFAR-100 test set (torchvision) |
| Evaluation | scikit-learn, custom AP/MRR/NDCG |
| Visualization | matplotlib, seaborn, scikit-learn (t-SNE) |
| AI Agents | Google Gemini 2.5 Flash, Claude Opus 4.6 (GitHub Copilot) |

## Report

The full technical report is available as:
- **PDF**: [docs/report.pdf](docs/report.pdf)
- **LaTeX source**: [docs/report.tex](docs/report.tex)

## License

MIT

## Acknowledgments

- [OpenAI CLIP](https://github.com/openai/CLIP) — Radford et al., 2021
- [CIFAR-100](https://www.cs.toronto.edu/~kriz/cifar.html) — Krizhevsky, 2009
- [Modality Gap](https://arxiv.org/abs/2203.02053) — Liang et al., 2022
- Course: DATA0297 Deep Learning, Spring 2026
