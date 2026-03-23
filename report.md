# Building a Semantic Image Search Engine with CLIP — From Zero-Shot Magic to 90% Precision

**Joao Quintanilha** · Spring 2026

---

Ever typed a description like *"a bright yellow flower in sunlight"* and wished your computer could just… find it? No tags. No filenames. No metadata. Just pure meaning.

That's exactly what we built — a **semantic image search engine** powered by OpenAI's **CLIP (Contrastive Language–Image Pre-training)**. You type a sentence, and it returns the most visually relevant images from a database of 10,000 pictures. And here's the kicker: **we never trained it on a single one of those images.**

Let's walk through how it works, where it shines, and where it falls flat.

---

## The Setup

**Dataset:** We used the **CIFAR-100 test set** — 10,000 images across 100 fine-grained classes (think: sunflower, castle, bicycle, crocodile), each a tiny 32×32 pixels. Low resolution makes this a deliberately tough benchmark.

**Model:** CLIP ViT-B/32, completely off the shelf. No fine-tuning. Both images and text get encoded into 512-dimensional vectors, and retrieval is just a cosine similarity lookup. That's it — one matrix multiply and you've got your results.

**AI Assistants:** Two AI coding agents worked in tandem throughout this project: **Gemini 2.5 Flash** (inside Google Colab) and **Claude Opus 4.6** (via GitHub Copilot in VS Code). More on that collaboration later — it turned out to be one of the most interesting parts of the project.

---

## Exploring the Data First

Before building anything, we poked around the dataset and CLIP's behavior. Here's what we found.

### Perfectly Balanced Classes

CIFAR-100 has exactly 100 images per class — no imbalance to worry about.

![Class distribution in the CIFAR-100 test set](figures/1_1_class_distribution.png)

### What Do These Tiny Images Even Look Like?

At 32×32, you're working with glorified thumbnails. But there's enough signal for CLIP to work with.

<p align="center">
  <img src="figures/1_2_sample_images.png" width="60%" alt="Sample images from selected CIFAR-100 classes">
</p>

### CLIP Already "Gets" Semantics

We ran t-SNE on CLIP's image embeddings for 18 selected classes, and the result was striking: flowers cluster together, vehicles group up, animals form their own neighborhood. Even at 32×32, CLIP captures high-level semantic structure.

<p align="center">
  <img src="figures/1_3_tsne_embeddings.png" width="85%" alt="t-SNE projection of CLIP image embeddings">
</p>

### Zero-Shot Classification: Who's Easy, Who's Hard?

We tested CLIP's zero-shot accuracy by matching every image against 100 text prompts ("a photo of a {class}"). Some classes are nearly perfect (sunflower, castle). Others — like crocodile and bicycle — get constantly confused with visually similar neighbors.

This is a preview of what the search engine will find easy and hard.

![Zero-shot classification accuracy per class](figures/1_4_zeroshot_accuracy.png)

![Zero-shot accuracy summary](figures/1_4b_zeroshot_summary.png)

### The Similarity Heatmap: Diagonal Dominance

A heatmap of image-vs-text similarity for 10 sample pairs shows exactly what you'd hope: strong diagonal (each image matches its own text), weak off-diagonal. Some cross-class leakage exists — dinosaur scores 0.22 with "a bear" — but the separation is clean enough for retrieval.

<p align="center">
  <img src="figures/1_5_similarity_heatmap.png" width="97%" alt="Cross-modal cosine similarity heatmap">
</p>

### Does Wording Matter? Not Really.

We tested multiple paraphrases for the same concept ("a bear", "a photo of a brown bear", "a large furry mammal"). CLIP is surprisingly robust — descriptive language works just as well as templated prompts. Users don't need to speak "CLIP-ese."

![Prompt sensitivity analysis](figures/1_6_prompt_sensitivity.png)

---

## How the Search Engine Works

The architecture is refreshingly simple:

1. **Offline indexing:** Pre-compute CLIP image embeddings for all 10,000 images (done once).
2. **Online querying:** Encode the user's text, compute dot product against all image embeddings, return the top-K matches.

Since CLIP produces L₂-normalized embeddings, cosine similarity is just a dot product:

$$\text{sim}(q, i_k) = q \cdot i_k$$

The entire retrieval step is a single matrix multiplication. No iterative search, no index structures — just linear algebra.

<p align="center">
  <img src="figures/2_0_architecture_overview.png" width="85%" alt="Architecture overview">
</p>

<p align="center">
  <img src="figures/2_0_search_pipeline.png" width="85%" alt="Search pipeline">
</p>

### Putting It to the Test

We ran four queries of increasing difficulty:

| Query | Type | Precision |
|-------|------|-----------|
| "a photo of a sunflower" | Simple / specific | 100% (5/5) |
| "a red bicycle on the road" | Descriptive / attribute | 80% (4/5) |
| "a person with a green background" | Compositional | 0% (0/5) |
| "an animal in nature" | Abstract / superclass | 100% (5/5) |

<p align="center">
  <img src="figures/2_3_test1_sunflower.png" width="85%" alt="Results: a photo of a sunflower">
</p>

<p align="center">
  <img src="figures/2_3_test2_bicycle.png" width="85%" alt="Results: a red bicycle on the road">
</p>

<p align="center">
  <img src="figures/2_3_test3_person_green.png" width="85%" alt="Results: a person with a green background">
</p>

<p align="center">
  <img src="figures/2_3_test4_animal_nature.png" width="85%" alt="Results: an animal in nature">
</p>

Single-concept and superclass queries? Nailed it. But the compositional query — "a person with a green background" — was a total miss. CLIP latched onto "green" and ignored "person." This is a known limitation: when subject and attribute pull in different directions, CLIP picks the dominant visual cue.

<p align="center">
  <img src="figures/2_4_search_quality_summary.png" width="97%" alt="Search quality summary">
</p>

---

## The Numbers: How Good Is It Really?

We evaluated across 30 queries using four standard information retrieval metrics. Here's the full picture.

### Mean Average Precision (mAP): 71.9%

AP measures how well relevant results are ranked:

$$AP@K = \frac{1}{\min(R, K)} \sum_{k=1}^{K} P(k) \cdot \text{rel}(k)$$

- **Perfect retrieval (AP = 1.0):** 10 out of 30 queries — classes with distinctive visual features (castle, dinosaur, cloud).
- **Strong (AP > 0.8):** 9 more queries — clear everyday objects (apple, bed, bridge).
- **Weak (AP < 0.4):** 5 queries — the usual suspects (crocodile ↔ lizard, bicycle ↔ motorcycle, beetle ↔ insects).

The worst-performing queries line up exactly with the hardest zero-shot classes from the EDA. Classification difficulty predicts search quality.

![Per-query Average Precision](figures/3_3_per_query_ap.png)

mAP drops as K increases — from 0.867 at K=1 down to 0.583 at K=50. The steep fall from K=1 to K=3 tells us ~13% of queries already have errors by position 3.

<p align="center">
  <img src="figures/3_4_mAP_vs_K.png" width="75%" alt="mAP as a function of K">
</p>

### Mean Reciprocal Rank (MRR): 90.5%

MRR asks: *how quickly does the first correct result appear?*

For **26 out of 30 queries (87%)**, the very first result is relevant. The four exceptions:
- *beetle* — first hit at rank 4
- *bicycle* — first hit at rank 5
- *bus* — first hit at rank 2
- *crocodile* — first hit at rank 5

In practice, users almost always see a correct result immediately.

![Per-query Reciprocal Rank](figures/3_5_mrr.png)

### NDCG: 91.3%

Normalized Discounted Cumulative Gain rewards placing relevant results higher through logarithmic discounting:

$$DCG@K = \sum_{k=1}^{K} \frac{\text{rel}(k)}{\log_2(k+1)}, \qquad NDCG@K = \frac{DCG@K}{IDCG@K}$$

This is the highest score across all metrics, and it reveals something important: even when irrelevant results sneak in, the relevant ones cluster at the top. Errors at ranks 7–10 barely move the needle.

![Per-query NDCG](figures/3_6_ndcg.png)

### Precision-Recall Curve

Precision stays above 80% up to ~20% recall, then gradually declines. The best queries maintain near-perfect precision across all recall levels. The worst ones (crocodile, bicycle) drop sharply after the first few hits.

![Precision-Recall curves](figures/3_7_precision_recall_curve.png)

### The Big Picture: All Metrics vs. K

| K | mAP | MRR | NDCG | P@K |
|---|-----|-----|------|-----|
| 1 | 0.867 | 0.867 | 0.867 | 0.867 |
| 5 | 0.752 | 0.905 | 0.906 | 0.807 |
| 10 | 0.719 | 0.905 | 0.913 | 0.787 |
| 50 | 0.583 | 0.903 | 0.906 | 0.692 |

Three behavioral regimes emerge:
- **At K=1, all metrics are identical (86.7%)** — with one result, every metric is just "is it correct?"
- **MRR and NDCG plateau from K≈5 onward (~0.90–0.91).** MRR only cares about the first hit. NDCG's log discount makes later ranks negligible.
- **mAP declines continuously (0.867 → 0.583)** — it penalizes every mistake at every rank. The strictest metric.

The takeaway: if users only look at the top 3–5 results, the engine performs at >90% quality. Deeper browsing reveals precision erosion — typical for cross-modal retrieval on fine-grained datasets.

<p align="center">
  <img src="figures/3_8_all_metrics_vs_K.png" width="85%" alt="All metrics vs K">
</p>

### Why the Metrics Disagree

The consistent ordering — mAP < P@K < MRR ≈ NDCG — tells a story:
- **mAP** penalizes every position where a relevant result is missing (strictest).
- **P@K** measures the fraction correct but ignores ordering within top-K.
- **NDCG** is forgiving — log discounting makes rank 7–10 errors nearly invisible.
- **MRR** only cares about the first hit (most generous).

The gap tells us the engine's real weakness isn't *finding* relevant results — it's *keeping the full ranked list clean*. Noise infiltrates the middle and bottom ranks.

---

## Complex Queries: Where It Gets Interesting

Simple class-name lookups are fine, but what about richer, more natural descriptions? We designed 5 complex queries:

| # | Query | Precision@10 |
|---|-------|-------------|
| 1 | "a bright yellow flower in sunlight" | 90% |
| 2 | "a large vehicle driving on the street" | 90% |
| 3 | "a small furry animal sitting on grass" | 90% |
| 4 | "an old stone building with towers" | 100% |
| 5 | "an insect with colorful wings" | 80% |
| | **Mean** | **90%** |

<p align="center">
  <img src="figures/4_2_query1.png" width="85%" alt="Query: yellow flower in sunlight">
</p>

<p align="center">
  <img src="figures/4_2_query2.png" width="85%" alt="Query: large vehicle on the street">
</p>

<p align="center">
  <img src="figures/4_2_query3.png" width="85%" alt="Query: furry animal on grass">
</p>

<p align="center">
  <img src="figures/4_2_query4.png" width="85%" alt="Query: stone building with towers">
</p>

<p align="center">
  <img src="figures/4_2_query5.png" width="85%" alt="Query: insect with colorful wings">
</p>

<p align="center">
  <img src="figures/4_3_complex_query_summary.png" width="85%" alt="Complex query precision summary">
</p>

**Key insights:**
- **Complex queries can actually outperform simple ones** (90% vs. 71.9% mAP) — when the relevant class set is broader, CLIP has more valid matches to find.
- **Attribute alignment matters more than query complexity.** Queries where all descriptors converge on the same classes (flower + yellow → sunflower; building + stone + towers → castle) perform best. Queries where attributes pull in different directions (insect + colorful → butterfly vs. snake) are weaker.
- **CLIP's compositional ability is better than the initial tests suggested.** The earlier failure ("person with green background" at 0%) was a worst case. Most multi-attribute queries hit 80–100% when the attributes are visually consistent.

---

## Visualizing *Why* It Works: t-SNE of the Embedding Space

To understand the geometry behind the search engine, we projected CLIP's image embeddings into 2D via t-SNE and placed each text query at the centroid of its top-5 retrieved images.

<p align="center">
  <img src="figures/4_4_tsne_search_visualization.png" width="90%" alt="t-SNE with query centroids and retrieval lines">
</p>

**Why centroids instead of raw text embeddings?** CLIP encodes images and text into a shared 512-dimensional space, but the two modalities still occupy distinct sub-regions — the so-called *modality gap*. Direct t-SNE of text + image collapses all text points into a single uninformative blob. Placing queries at their retrieval centroids shows *where in image space* each query looks.

**What we see:**
- **Clear semantic clustering** — flowers together, vehicles together, animals in their own neighborhood.
- **Every query star lands inside its target cluster**, with retrieval lines staying within-cluster — geometric proof of the high precision scores.
- **Cluster spread** reflects intra-class diversity, inter-class overlap, and 32×32 noise.

---

## Conclusions

| Metric | Score (K=10) |
|--------|-------------|
| mAP | 71.9% |
| MRR | 90.5% |
| NDCG | 91.3% |
| Mean P@10 | 78.7% |
| Complex query P@10 | 90.0% |

**The bottom line:**

1. **CLIP enables effective zero-shot image retrieval** with no task-specific training. 71.9% mAP on 32×32 images across 100 fine-grained classes is impressive for a system with zero domain adaptation.

2. **The engine excels at "find me one" search.** MRR of 90.5% means the first result is correct 87% of the time.

3. **Ranking quality is top-heavy.** NDCG (91.3%) >> mAP (71.9%) tells us relevant results concentrate at the top, but noise creeps into deeper ranks.

4. **K = 5–10 is the sweet spot** — enough variety for users, high enough precision to be useful.

5. **Descriptive, natural queries work surprisingly well** (90% P@10) — as long as the attributes point in the same direction. Conflicting cues (subject vs. background) remain a weakness.

6. **Failure cases are predictable.** If a class is hard for zero-shot classification, it'll be hard for search too.

### Limitations

- **32×32 resolution** limits fine-grained discrimination. Higher-res images would likely boost all metrics.
- **Binary relevance only.** Graded relevance (perfect match vs. related class) would give richer NDCG analysis.
- **No re-ranking or query expansion.** A production system could improve results with pseudo-relevance feedback.

### Tech Stack

- **Model:** OpenAI CLIP ViT-B/32
- **Framework:** PyTorch
- **Dataset:** CIFAR-100 test set (torchvision)
- **Evaluation:** scikit-learn, custom AP/MRR/NDCG implementations
- **Visualization:** matplotlib, seaborn, scikit-learn (t-SNE)
- **AI Agents:** Gemini 2.5 Flash (Colab) + Claude Opus 4.6 (GitHub Copilot / VS Code)

---

## The AI Collaboration Story

This might be the most interesting part of the whole project.

### The Dual-Agent Setup

The assignment prescribed Google Gemini as the AI coding agent. In practice, we ran a **dual-agent workflow**: **Gemini 2.5 Flash** (free-tier, inside Colab) alongside **Claude Opus 4.6** (GitHub Copilot in VS Code). Not as replacements for each other — as *collaborators* with distinct roles.

**Claude** was the **builder**. With direct file-system access in VS Code, it handled code generation (embeddings, search function, all four evaluation metrics, t-SNE), notebook structuring, and report writing.

**Gemini** was the **analyst and proofreader**. With direct access to Colab cell outputs, it interpreted metrics, spotted anomalies in figures, cross-validated code against lecture definitions, and offered second opinions on why certain classes underperformed.

This division emerged naturally: Claude excelled at *producing* structured, multi-step artifacts. Gemini excelled at *reviewing* them in context.

### What Went Well

1. **Iteration speed.** The project followed a natural EDA → build → evaluate → visualize → report pipeline. Claude could execute multi-step requests in a single turn — for example, adding three missing IR metrics (MRR, NDCG, Precision-Recall) with code, plots, and interpretation in one go.

2. **Built-in cross-validation.** Two independent agents reviewing the same output increased confidence. Gemini confirmed that our mAP formula used min(R,K) normalization (matching the lecture definition) rather than K — a subtlety that could've gone unnoticed.

3. **Natural-language steering.** Both agents responded well to high-level instructions ("add a t-SNE visualization showing where queries land relative to image clusters") without needing pseudocode.

### The Hard Parts

1. **The t-SNE modality gap.** First attempt at joint text+image t-SNE collapsed all five text queries into a single point — completely uninformative. *Fix:* Run t-SNE on image embeddings only, place queries at centroids of their top-5 retrievals. Problem solved.

2. **Mermaid diagrams don't work in Colab.** Claude initially generated Mermaid architecture diagrams (great in VS Code, useless in Colab). *Fix:* Rewrote as pure matplotlib figures with `FancyBboxPatch` and arrow annotations.

3. **Gemini's depth limitations.** The free-tier model occasionally produced shallower analysis — for instance, omitting the logarithmic-discount explanation for NDCG's plateau behavior. *Fix:* Used Gemini for factual validation, Claude for detailed write-ups.

4. **Incomplete evaluation suite.** The initial implementation only had mAP. Comparing against the lecture handout revealed three missing metrics. *Fix:* One prompt to Claude produced all three new sections — code, plots, interpretation — in a single iteration.

### The Real Lesson

Working with two AI agents simultaneously was productive, but it required the human to be a **project manager**: deciding what to build, choosing which agent to consult, and critically evaluating outputs. The agents didn't replace domain knowledge — they *amplified* it.

You still needed to:
- Recognize the evaluation was incomplete (requires knowing the lecture material)
- Diagnose the t-SNE modality-gap failure (requires understanding CLIP's geometry)
- Judge whether an interpretation was substantive or superficial

The biggest win was **iteration speed** — hours of coding, plotting, and formatting compressed into rapid prompt-response cycles. The biggest risk was **over-trust** — accepting plausible-sounding analysis without checking the numbers. The dual-agent setup partially mitigated this by providing a built-in second reviewer.

**Bottom line:** AI coding agents are powerful *collaborators* for data-science workflows, but their output quality scales directly with the specificity and domain awareness of the human's prompts.

---

## References

1. A. Radford et al., "Learning transferable visual models from natural language supervision," *ICML*, 2021.
2. V. V. Liang et al., "Mind the gap: Understanding the modality gap in multi-modal contrastive representation learning," *NeurIPS*, 2022.
3. A. Krizhevsky, "Learning multiple layers of features from tiny images," Tech. report, University of Toronto, 2009.
