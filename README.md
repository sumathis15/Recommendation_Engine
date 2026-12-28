# Fashion Image Recommendation Engine

Content-based image recommendation on **Fashion-MNIST** using a **ResNet18** (transfer learning), precomputed **512-dimensional embeddings**, and **cosine similarity**. Includes a Jupyter notebook for training/evaluation and a Streamlit app for upload-and-recommend.

> **Companion guide:** [Image Recommendation Guide.md](Image%20Recommendation%20Guide.md) is a beginner-friendly walkthrough of the same ideas. This README is the **viva / exam preparation document**: what was built, what was changed to improve it, why each change helps, and how to defend it.

---

## Table of contents

1. [Project in one minute](#1-project-in-one-minute)
2. [Results: before vs after](#2-results-before-vs-after)
3. [What went wrong originally (diagnosis)](#3-what-went-wrong-originally-diagnosis)
4. [Every change we made and why it improved accuracy](#4-every-change-we-made-and-why-it-improved-accuracy)
5. [System architecture](#5-system-architecture)
6. [The dataset](#6-the-dataset)
7. [The model: ResNet18 and transfer learning](#7-the-model-resnet18-and-transfer-learning)
8. [Preprocessing (and why train/inference must match)](#8-preprocessing-and-why-traininference-must-match)
9. [Training procedure in detail](#9-training-procedure-in-detail)
10. [Embeddings, L2 normalization, cosine similarity](#10-embeddings-l2-normalization-cosine-similarity)
11. [How a recommendation is produced (app workflow)](#11-how-a-recommendation-is-produced-app-workflow)
12. [Evaluation: what the numbers mean and do not mean](#12-evaluation-what-the-numbers-mean-and-do-not-mean)
13. [Design decisions we reversed (boost, sample_images)](#13-design-decisions-we-reversed-boost-sample_images)
14. [Limitations and honest caveats](#14-limitations-and-honest-caveats)
15. [Viva questions and model answers](#15-viva-questions-and-model-answers)
16. [Setup and how to run](#16-setup-and-how-to-run)
17. [Repository layout and git/LFS notes](#17-repository-layout-and-gitlfs-notes)
18. [Glossary](#18-glossary)
19. [Simple guide: run the app and give a demo](#19-simple-guide-run-the-app-and-give-a-demo)
20. [Complete viva flow script](#20-complete-viva-flow-script)
21. [Detailed explanation script (when no questions are asked)](#21-detailed-explanation-script-when-no-questions-are-asked)

---

## 1. Project in one minute

| Item | Value |
|------|-------|
| Task | Given a clothing image, return the 5 most visually similar items from a 60,000-image catalog |
| Dataset | Fashion-MNIST (28x28 grayscale, 10 classes) |
| Backbone | ResNet18 pretrained on ImageNet |
| Training | Two phases: train the classifier head, then fine-tune `layer4` + head |
| Embedding | 512-d vector from the layer before the classifier, L2-normalized |
| Search | Cosine similarity against `features/features.npy` (60,000 x 512) |
| Classification accuracy | **92.81%** on the 10,000-image test set |
| Recommendation hit@5 | **93.04%** of top-5 results share the query's class (1,000 sampled queries) |
| UI | Streamlit (`app.py`) |

**Core idea:** the classifier is only a *means*. We train a network to separate 10 clothing types, which forces its internal representation to encode shape and texture. We then discard the classification layer and use that representation as a "visual fingerprint" for similarity search.

---

## 2. Results: before vs after

| Aspect | Before | After |
|--------|--------|-------|
| Test accuracy | **81.25%** | **92.81%** (+11.56 points) |
| Training images used | 8,000 (subset) | **60,000** (full train set) |
| Catalog size (embeddings) | 8,000 | **60,000** |
| Epochs | 2 | **8 (head) + 4 (fine-tune) = 12** |
| Trainable parts | Final layer only | Final layer, then `layer4` + final layer |
| Data augmentation | None | Random horizontal flip + rotation (10 degrees) |
| Normalization | `Normalize(0.5, 0.5)` in notebook, ImageNet stats in app (**mismatch**) | ImageNet mean/std **everywhere** |
| Embeddings | Raw | **L2-normalized** |
| Recommendation quality | Poor (about 1 of 5 matching, reported at the start) | **93.04%** hit@5 |
| Training time (CPU) | Minutes | About 7.5 hours |

Why the accuracy rose: see [Section 4](#4-every-change-we-made-and-why-it-improved-accuracy).

---

## 3. What went wrong originally (diagnosis)

Four independent problems stacked on top of each other:

1. **Preprocessing mismatch (the most damaging bug for recommendations).**
   The notebook trained and built the catalog with `Normalize((0.5,), (0.5,))`, but `utils/preprocessing.py` (used by the app) normalized with ImageNet mean/std. An uploaded image therefore landed in a *different numerical space* from the catalog embeddings, so cosine similarity compared incompatible vectors.

2. **Tiny training set.** Only the first 8,000 of 60,000 training images were used (`Subset(train_dataset, range(8000))`) "for CPU speed". The model saw 13% of the available data.

3. **Weak optimization.** Only 2 epochs, and the entire backbone was frozen, so only the last linear layer learned. ImageNet features (natural photos) are not tuned to 28x28 grayscale clothing.

4. **Small catalog.** Only 8,000 items could be recommended, so even a perfect matcher had fewer good neighbors to choose from.

A fifth issue was *conceptual*: recommendations were weak partly because embeddings were never normalized, so vector length could distort similarity.

---

## 4. Every change we made and why it improved accuracy

Each change below lists: **what**, **where in code**, **why it helps**, and **what to say in a viva**.

### Change 1: Use the full 60,000-image training set

- **Where:** `scripts/train_model.py` and `FinalProject_1.ipynb` (removed the `Subset(..., range(8000))`).
- **Why:** More data lowers variance and gives the network more examples of every class variation (sleeve length, stripes, shoe angle). This is usually the single most reliable way to raise accuracy.
- **Viva line:** "The original used 13% of the data for speed. Training on all 60k gives the model far more intra-class variety, improving generalization."

### Change 2: Two-phase training (head, then fine-tune `layer4`)

- **Where:** `train_model.py`: Phase 1 and Phase 2.
- **Phase 1 (8 epochs):** backbone frozen, train only `model.fc` with Adam, lr = 1e-3. This quickly learns a classifier on top of fixed ImageNet features.
- **Phase 2 (4 epochs):** unfreeze `layer4` (the last residual stage) and train it with a **lower learning rate (1e-4)** while the head keeps 1e-3.
- **Why two phases?** If you unfreeze everything immediately, a randomly initialized head sends large, noisy gradients into good pretrained weights and can destroy them. Training the head first gives it sensible weights, so fine-tuning then makes small, useful adjustments.
- **Why only `layer4`?** Early layers learn generic edges/textures that transfer well. Late layers are task-specific, so adapting them to clothing gives the biggest gain at the lowest cost and risk of overfitting. Fine-tuning everything would also be much slower on CPU.
- **Why a lower lr for the backbone?** Pretrained weights are already good. A small learning rate nudges them rather than overwriting them ("catastrophic forgetting").
- **Effect observed:** head-only training plateaued at roughly 84% training accuracy; fine-tuning `layer4` pushed training accuracy to about 93% and gave **92.81% test accuracy**.
- **Viva line:** "Head-only training was capped by frozen ImageNet features. Fine-tuning `layer4` lets the network adapt its high-level features to fashion items."

### Change 3: More epochs (2 to 12 total)

- **Why:** 2 epochs left the model under-trained. Loss was still dropping.
- **Caveat to mention:** more epochs risk overfitting; augmentation and the held-out test set guard against that.

### Change 4: Data augmentation (train only)

- **Where:** `train_transform` in `train_model.py`: `RandomHorizontalFlip()` and `RandomRotation(10)`.
- **Why:** Each epoch the model sees slightly different versions of the same image, acting as a regularizer and teaching mild invariance to orientation. Clothing is largely left/right symmetric, and small tilts are realistic, so these augmentations are *label-preserving*.
- **Important:** augmentation is applied **only to the training transform**. `eval_transform` (test and catalog feature extraction) is deterministic, so evaluation and embeddings are stable and reproducible.
- **Why not vertical flip?** A flipped shoe/trousers image is unrealistic and could change meaning or confuse the model.

### Change 5: ImageNet normalization everywhere (fixes the mismatch)

- **Where:** `IMAGENET_MEAN = (0.485, 0.456, 0.406)`, `IMAGENET_STD = (0.229, 0.224, 0.225)` in `train_model.py`, the notebook, and `utils/preprocessing.py`.
- **Why it matters:**
  1. The pretrained ResNet18 expects inputs normalized with ImageNet statistics. Feeding it differently scaled inputs degrades the pretrained features.
  2. **Training, catalog extraction and app inference must all use the identical transform.** Otherwise a query embedding is not comparable to catalog embeddings.
- **Viva line:** "Preprocessing parity between offline feature extraction and online inference is mandatory for embedding-based retrieval."

### Change 6: L2-normalize all embeddings

- **Where:** end of `train_model.py` (catalog) and `get_embedding()` in `app.py` plus `_cosine_scores()` in `utils/recommender.py` (query).
- **Why:** Cosine similarity should depend on *direction* (the pattern of features), not *length*. Normalizing to unit length makes comparisons fair and keeps similarities in a consistent range.
- Details in [Section 10](#10-embeddings-l2-normalization-cosine-similarity).

### Change 7: Larger, aligned catalog (60,000 embeddings)

- **Where:** `features/features.npy` shape `(60000, 512)`; row `i` corresponds to training image `i`.
- **Why:** More candidates means closer neighbors exist for almost any query. Alignment (row index = dataset index) is what lets the app show the right image for each result.

### Change 8: Honest, simple ranking (removed the "boost")

- We briefly had an optional "Boost same category" (+0.15 to items in the predicted class). It was removed because it re-ranked results using the classifier's guess rather than pure visual similarity.
- See [Section 13](#13-design-decisions-we-reversed-boost-sample_images).

### Summary: contribution of each change

| Change | Mainly improves | Mechanism |
|--------|-----------------|-----------|
| Full 60k data | Classification accuracy | Lower variance, more variety |
| Two-phase + fine-tune `layer4` | Classification accuracy (biggest jump) | Adapts features to the domain safely |
| More epochs | Classification accuracy | Less under-fitting |
| Augmentation | Generalization | Regularization / invariance |
| ImageNet normalization (consistent) | Recommendation correctness | Same feature space for catalog and queries |
| L2 normalization | Recommendation quality | Direction-only similarity |
| 60k catalog | Recommendation quality | More and closer neighbors |

> Note: we did not run a formal ablation (turning each change off individually) because a full run takes about 7.5 hours on CPU. The attribution above is based on standard behavior and on the observed jump in training/test accuracy between phases. If asked, say so honestly.

---

## 5. System architecture

```
                         OFFLINE (done once, in train_model.py / notebook)
 ┌────────────────────────────────────────────────────────────────────────────┐
 │ Fashion-MNIST train (60k) ─► resize 224, gray→3ch, ImageNet normalize      │
 │        │                                                                   │
 │        ▼                                                                   │
 │  ResNet18 (ImageNet weights)                                               │
 │   Phase 1: train fc          Phase 2: train layer4 + fc                    │
 │        │                                                                   │
 │        ▼                                                                   │
 │  models/fashion_model.pth                                                  │
 │        │  remove fc → 512-d output                                         │
 │        ▼                                                                   │
 │  embed all 60k train images, L2-normalize                                  │
 │        ▼                                                                   │
 │  features/features.npy (60000×512)   features/labels.npy (60000)           │
 └────────────────────────────────────────────────────────────────────────────┘

                         ONLINE (app.py, per upload)
 ┌────────────────────────────────────────────────────────────────────────────┐
 │ Upload ─► same preprocessing ─► ResNet18 (no fc) ─► 512-d ─► L2-normalize  │
 │                         │                                                  │
 │                         └─► classifier (with fc) ─► "Detected category"    │
 │                                                                            │
 │ cosine_similarity(query, features.npy) ─► top-5 indices                    │
 │ indices ─► Fashion-MNIST train[i] ─► display 5 images + class + score      │
 └────────────────────────────────────────────────────────────────────────────┘
```

Key point: **search uses only `features.npy`**. The raw images are loaded afterwards purely to *display* the winners. `labels.npy` is used for captions and for the hit-rate metric, not for ranking.

---

## 6. The dataset

**Fashion-MNIST** (Zalando): 70,000 grayscale 28x28 images, 10 balanced classes.

| Index | Class | Index | Class |
|-------|-------|-------|-------|
| 0 | T-shirt/top | 5 | Sandal |
| 1 | Trouser | 6 | Shirt |
| 2 | Pullover | 7 | Sneaker |
| 3 | Dress | 8 | Bag |
| 4 | Coat | 9 | Ankle boot |

| Split | Size | Role |
|-------|------|------|
| Train | 60,000 | Train the model **and** form the recommendation catalog |
| Test | 10,000 | **Only** for measuring accuracy; never trained on; not in the catalog |

Stored locally as IDX binary files in `data/FashionMNIST/raw/`. `torchvision.datasets.FashionMNIST` parses them; there are no individual image files. The raw dataset is **not committed to git** (downloadable via `scripts/download_fashion_mnist.py`).

**Why Fashion-MNIST is hard in places:** T-shirt, Shirt, Pullover and Coat look alike at 28x28. This is why "Shirt" has the lowest accuracy and lowest hit rate (see [Section 12](#12-evaluation-what-the-numbers-mean-and-do-not-mean)).

---

## 7. The model: ResNet18 and transfer learning

### ResNet18

A convolutional network with **18 weighted layers**: an initial 7x7 convolution, four residual stages (`layer1` to `layer4`, each with 2 basic blocks), global average pooling, and a final fully connected layer. The defining feature is the **skip (residual) connection**: each block computes `output = F(x) + x`. This lets gradients flow through deep networks and avoids the vanishing gradient problem.

Output of global average pooling: a **512-dimensional** vector. That is our embedding.

### 7.1 Layers in detail: why there are 4 layers inside each "layer"

The naming is confusing: `layer1` is not one layer. It is a **group (stage)** of layers. Each group has **2 blocks**, and each block has **2 convolutions**, so 2 x 2 = 4.

```
layer1
 ├── Block 1:  conv → conv   (+ shortcut)
 └── Block 2:  conv → conv   (+ shortcut)
```

**Analogy:** a building with 4 floors (`layer1` to `layer4`), 2 rooms on each floor (blocks), and 2 workers in each room (convolutions).

**How the 18 layers add up:**

| Part | Layers | Count |
|------|--------|-------|
| `conv1` | 1 convolution | 1 |
| `layer1` | 2 blocks x 2 convolutions | 4 |
| `layer2` | 2 blocks x 2 convolutions | 4 |
| `layer3` | 2 blocks x 2 convolutions | 4 |
| `layer4` | 2 blocks x 2 convolutions | 4 |
| `fc` | 1 fully connected layer | 1 |
| **Total** | | **18** |

Pooling and ReLU have no weights. By convention, batch normalization and the 3 small 1x1 shortcut convolutions are not counted either.

**Why this design:**

- **What a convolution does:** slides small 3x3 filters over the image to look for patterns such as edges.
- **Why 2 convolutions per block:** the first finds patterns and the second combines them. The shortcut then adds the block's input back (`output = F(x) + x`), so the block only has to learn what to improve.
- **Why 2 blocks per group:** a design choice that keeps ResNet18 small and fast. ResNet34 uses 3, 4, 6 and 3 blocks in its four groups.
- **Why 4 groups:** each group works at a different level of detail. From `layer2` onward, each group halves the image size and doubles the channels.

| Stage | Output size | Channels | Roughly learns |
|-------|-------------|----------|----------------|
| `conv1` + pooling | 56x56 | 64 | Simple edges |
| `layer1` | 56x56 | 64 | Edges, lines |
| `layer2` | 28x28 | 128 | Textures, corners |
| `layer3` | 14x14 | 256 | Parts, such as a sleeve or sole |
| `layer4` | 7x7 | 512 | Whole shapes, such as a shoe or dress |
| Average pooling | 1x1 | **512** | The final 512-number embedding |

The "Roughly learns" column is a general guide, not something we measured.

**Viva line:** "ResNet18 has four stages, each with two residual blocks, and each block has two 3x3 convolutions, so there are four convolutions per stage. Across the stages, the spatial size shrinks and the channels grow from 64 to 512, so the network moves from simple edges to complex shapes."

### Transfer learning

We start from weights learned on ImageNet (1.28M natural images). Early layers detect edges, corners, textures: universal visual primitives. We reuse them rather than learning from scratch, which needs far less data and compute.

### What we change

- Replace `model.fc` (1000 ImageNet classes) with `nn.Linear(512, 10)`.
- Phase 1 freezes everything except `fc`.
- Phase 2 unfreezes `layer4`.

### Embedding model vs classifier

`utils/model.py` loads the **same weights** two ways:

| Function | Final layer | Output | Use |
|----------|-------------|--------|-----|
| `load_classifier_model` | `Linear(512, 10)` | 10 logits | "Detected category" |
| `load_embedding_model` | `Identity()` | 512-d vector | Similarity search |

`strict=False` is used for the embedder because the saved `fc.*` keys have no matching layer once `fc` is replaced by `Identity`.

---

## 8. Preprocessing (and why train/inference must match)

The same pipeline is used for evaluation, catalog extraction and app inference:

```
Resize to 224x224 → Grayscale(3 channels) → ToTensor (0..1) → Normalize(ImageNet mean, std)
```

| Step | Reason |
|------|--------|
| Resize 224x224 | ResNet18 was pretrained at this resolution; spatial sizes inside the network assume it |
| Grayscale to 3 channels | Fashion-MNIST is 1-channel; the pretrained first conv expects 3 |
| ToTensor | Scales pixels from 0-255 to 0.0-1.0 and reorders to CxHxW |
| ImageNet Normalize | Matches the statistics the pretrained weights were trained with |

Uploaded photos of any size or color are converted into the same format, so the app accepts PNG/JPG.

**Golden rule:** whatever transform produced the catalog must be the transform applied to the query. Our original bug violated this.

---

## 9. Training procedure in detail

Source of truth: [scripts/train_model.py](scripts/train_model.py) (the notebook mirrors it).

### Hyperparameters

| Parameter | Value | Note |
|-----------|-------|------|
| Optimizer | Adam | Adaptive; robust default for fine-tuning |
| Loss | CrossEntropyLoss | Standard multi-class loss |
| Batch size | 64 | CPU memory friendly |
| Epochs, head | 8 | Backbone frozen |
| Epochs, fine-tune | 4 | `layer4` + head |
| LR, head | 1e-3 | |
| LR, `layer4` | 1e-4 | 10x smaller to protect pretrained weights |
| Device | CPU | About 7.5 hours total |

### Flow

1. Load ResNet18 with `IMAGENET1K_V1` weights, freeze all parameters.
2. Replace `fc` with `Linear(512, 10)`.
3. **Phase 1:** optimize only `fc.parameters()` for 8 epochs.
4. Unfreeze `layer4`; build an optimizer with two parameter groups (different LRs).
5. **Phase 2:** train for 4 epochs.
6. Save `state_dict` to `models/fashion_model.pth`.
7. Evaluate on the 10,000 test images: **92.81%**.
8. Build a feature extractor (all layers except `fc`), run the 60,000 training images through it in `eval()` mode with no augmentation, stack results, L2-normalize, save `features.npy` and `labels.npy`.

### Why `model.eval()` and `torch.no_grad()` for features/test

`eval()` makes BatchNorm use running statistics (not batch statistics) and disables training-only behavior; `no_grad()` saves memory and compute. Without `eval()`, embeddings would vary with batch composition.

### Why shuffle only the training loader

Shuffling prevents the optimizer from seeing class-ordered batches. Test and feature loaders keep `shuffle=False` so **row order equals dataset index**, which the app relies on.

---

## 10. Embeddings, L2 normalization, cosine similarity

### Embedding

A 512-number vector produced by the network for an image. Visually similar images produce nearby vectors. It exists because the classifier was trained to separate clothing types, so the penultimate layer encodes distinguishing structure.

### L2 normalization

Divide a vector by its Euclidean length so its length becomes 1:

```
x_normalized = x / ||x||₂ ,   ||x||₂ = sqrt(x₁² + x₂² + ... + x₅₁₂²)
```

We verified `||f|| ≈ 1.0` for catalog rows.

**Why:** the raw length of an embedding can reflect image contrast or "activation strength", not shape. Normalizing removes that nuisance factor so we compare *what the features say*, not *how loud they are*.

### Cosine similarity

```
cos(a, b) = (a · b) / (||a|| ||b||)
```

Measures the angle between vectors: 1 means same direction, 0 unrelated. For unit vectors, cosine similarity equals the **dot product**, which is fast. (In the hit-rate check we literally used `features @ query`.)

### Why not Euclidean distance?

For L2-normalized vectors the two are monotonically related: `||a-b||² = 2 - 2·cos(a,b)`. Rankings would be identical. Cosine is the conventional, easier-to-explain choice.

### Brute-force search

Compare the query to all 60,000 vectors (60,000 x 512 multiply-adds). It is fast enough (well under a second) at this scale. For millions of items you would use approximate nearest neighbor indexes (FAISS, HNSW).

---

## 11. How a recommendation is produced (app workflow)

Implemented in [app.py](app.py) and [utils/recommender.py](utils/recommender.py).

1. **Startup (cached):** load classifier and embedder from `fashion_model.pth`, load `features.npy`/`labels.npy` into `ContentRecommender`, open the Fashion-MNIST train set for display.
2. **Upload:** user selects a PNG/JPG; it is converted to RGB.
3. **Preprocess:** `preprocess_image()` yields a `(1, 3, 224, 224)` tensor.
4. **Two forward passes from the same tensor:**
   - Classifier: `argmax` of logits gives "Detected category" (informational only).
   - Embedder: 512-d vector, L2-normalized.
5. **Score:** `cosine_similarity(query, features)` returns 60,000 scores.
6. **Rank:** `argsort` descending, take the top 5 indices.
7. **Display:** for each index `i`, load `FashionMNIST(train=True)[i]`, show the image, class name (`labels.npy[i]`), catalog index, and the **visual match** score.

The score printed on screen is the exact score used for ranking, so the order always matches the numbers shown.

### Why recommendations are not by filename

The app never searches filenames. Indices are the **result** of the similarity search; images are looked up by index only to be shown.

### `data/test_upload/`

Ten small PNGs (one per class) for quickly trying uploads. They come from the test split, so they are not in the 60k catalog.

---

## 12. Evaluation: what the numbers mean and do not mean

### Classification accuracy: 92.81%

Measured on the **10,000 held-out test images** the model never trained on. This is a trustworthy generalization estimate. For reference, a strong ResNet trained at full scale reaches roughly 93-95% on Fashion-MNIST, so 92.81% with limited CPU training is solid.

### Recommendation hit@5: 93.04%

Definition: for a query, look at its top-5 neighbors; count how many share the query's class; average over queries (here 1,000 random catalog items, excluding the query itself).

Per-class results (same 1,000-query sample):

| Class | Hit@5 | Class | Hit@5 |
|-------|-------|-------|-------|
| Bag | 99.2% | Sandal | 98.7% |
| Trouser | 99.1% | Sneaker | 97.8% |
| Dress | 96.4% | Ankle boot | 95.7% |
| Pullover | 90.0% | T-shirt | 89.1% |
| Coat | 88.8% | **Shirt** | **76.3%** |

**Interpretation:** distinct shapes (bags, trousers, footwear) are near-perfect. Upper-body garments confuse each other, with **Shirt** the weakest, mirroring the known difficulty of the dataset.

### Important honesty point (be ready for this)

The hit-rate queries come from the **training** images, which the model was trained on. That makes the number somewhat optimistic compared with unseen uploads. The cleaner statement is:

- **Classification generalization = 92.81%** (true held-out test).
- **Hit@5 = 93.04%** measures retrieval consistency within the catalog, not a strict unseen-data score.

To evaluate retrieval on truly unseen data, embed the 10,000 test images and measure how often their top-5 neighbors in the 60k catalog share their class. That would be the next evaluation to add.

### "Same class" is a proxy

Two items can be visually similar yet differently labeled (e.g., Shirt vs T-shirt). Class agreement is a convenient automatic metric, not a perfect measure of human-perceived similarity.

---

## 13. Design decisions we reversed (boost, sample_images)

### "Boost same category" (removed)

- It added +0.15 to cosine scores for catalog items in the classifier's predicted class.
- **Why removed:** it let the classifier override visual similarity; the displayed score no longer matched the ranking; the constant 0.15 was arbitrary; a wrong classification would boost the wrong class.
- **Now:** ranking is pure cosine similarity. The detected category is displayed but does not influence results.
- **If asked about alternatives:** a transparent hard filter ("search only within predicted class") or training with metric learning (contrastive/triplet loss) are principled approaches.

### `sample_images/` PNG export (removed)

- We had exported 60,000 PNGs so the app could show results. That bloated git and VS Code (thousands of untracked files).
- **Now:** the app reads images straight from the Fashion-MNIST IDX files via torchvision using the catalog index. Nothing to export or commit.

---

## 14. Limitations and honest caveats

1. **Domain-specific:** trained on 28x28 grayscale clothing icons. Real-world color photos will work poorly because they are far outside the training distribution.
2. **Resolution:** upscaling 28x28 to 224x224 adds no detail; it only fits the network's input size.
3. **Catalog = training set:** recommendations come from the same images the model learned from. Unseen-data retrieval quality was not formally measured (see Section 12).
4. **No ablation study:** attribution of gains to each change is reasoned, not experimentally isolated.
5. **Class label as relevance:** hit@5 treats "same class" as relevant, which is a proxy.
6. **Brute-force search:** fine for 60k, not for millions.
7. **Content-based only:** no user history, so no personalization (that would be collaborative filtering).
8. **Single run / single seed:** accuracy could vary by a fraction of a point across runs.

---

## 15. Viva questions and model answers

**Q1. What is the project and why is it called content-based?**
It recommends items using the content (pixels, via learned features) of an image rather than user behavior. Similar-looking items are returned.

**Q2. How did you improve accuracy from 81.25% to 92.81%?**
Used all 60k images (was 8k), trained 12 epochs instead of 2, added two-phase training that fine-tunes `layer4`, added augmentation, and fixed preprocessing to consistent ImageNet normalization.

**Q3. Why transfer learning?**
Pretrained ImageNet layers already detect edges and textures. Reusing them needs less data/compute and converges faster than training from scratch.

**Q4. Why train the head first and then fine-tune?**
A random head produces large gradients that can damage pretrained weights. Training the head first stabilizes it; fine-tuning afterward with a small learning rate refines features safely.

**Q5. Why only unfreeze `layer4`?**
Early layers are generic; later layers are task-specific. Adapting `layer4` gives most of the benefit with lower overfitting risk and far lower CPU cost.

**Q6. Why a lower learning rate (1e-4) for `layer4`?**
To avoid catastrophic forgetting of pretrained knowledge. The new head can use a larger rate (1e-3).

**Q7. What was the preprocessing bug?**
Training/catalog used mean 0.5/std 0.5 while the app used ImageNet statistics, so query and catalog embeddings were in different spaces. Fixed by using one shared ImageNet normalization.

**Q8. Why resize 28x28 to 224x224 and convert to 3 channels?**
ResNet18 expects 224x224 RGB-like input. Grayscale is replicated across 3 channels to match the pretrained first convolution.

**Q9. What is an embedding?**
A 512-number vector from the layer before the classifier that summarizes an image's visual content; similar images have nearby vectors.

**Q10. Why L2-normalize?**
So similarity depends on direction not magnitude, giving fair comparisons. For unit vectors cosine similarity equals the dot product.

**Q11. Cosine similarity vs Euclidean distance?**
For unit vectors they produce the same ranking since `||a-b||² = 2 - 2cos`. Cosine is standard for embeddings.

**Q12. Why remove the final fully connected layer for embeddings?**
It maps features to 10 class scores and discards information. The 512-d vector before it is richer and better for similarity.

**Q13. Why is augmentation applied only to training?**
To regularize learning. Test and catalog extraction must be deterministic so metrics and embeddings are repeatable.

**Q14. Why not use vertical flip?**
Upside-down clothing is unrealistic and may harm learning; horizontal flip and small rotations preserve the label.

**Q15. What is `model.eval()` and why needed?**
It switches BatchNorm/Dropout to inference behavior so outputs are deterministic and independent of batch composition.

**Q16. Why `shuffle=False` for feature extraction?**
So row `i` of `features.npy` is training image `i`; the app depends on this alignment to display results.

**Q17. How does the app display images if you do not store PNGs?**
It loads `FashionMNIST(train=True)` and indexes it with the catalog index returned by the search.

**Q18. What do `features.npy` and `labels.npy` contain?**
`features.npy`: 60,000x512 L2-normalized embeddings (search index). `labels.npy`: 60,000 class IDs (captions and evaluation, not ranking).

**Q19. Is 93.04% hit@5 the true recommendation accuracy?**
It is class-consistency of neighbors within the catalog, measured on training items, so it is optimistic. True generalization is best represented by the 92.81% test classification accuracy; retrieval on test items is future work.

**Q20. Why is Shirt the worst class?**
It resembles T-shirt, Pullover and Coat at low resolution; confusion among these is a known Fashion-MNIST difficulty.

**Q21. What would you do to improve further?**
Fine-tune more layers or the full network, use a learning-rate schedule, stronger augmentation, metric learning (triplet/contrastive loss) for retrieval, test-time augmentation, and ANN search (FAISS) for scale.

**Q22. Why did you remove the boost feature?**
It re-ranked by the classifier's guess rather than visual similarity, made displayed scores inconsistent with ranking, and used an arbitrary constant. Pure cosine ranking is transparent and honest.

**Q23. How is this different from collaborative filtering?**
Collaborative filtering uses user-item interactions; this uses only item content, so it works for new items with no history (no cold-start for items) but is not personalized.

**Q24. Why store model and features in git but not the dataset?**
The dataset is large and downloadable; the model (about 43 MB) and features (about 117 MB, via Git LFS) are small relative to raw data and are needed for the app to run without retraining (about 7.5 hours).

**Q25. What are the training and test set roles?**
Train (60k): learn weights and form the catalog. Test (10k): unbiased accuracy measurement, never trained on.

**Q26. What is the loss function?**
Cross-entropy: penalizes low predicted probability for the true class. Combined with softmax over 10 logits.

**Q27. Why Adam?**
Per-parameter adaptive learning rates; works well with minimal tuning for fine-tuning tasks.

**Q28. What does "residual connection" do?**
Adds the block input to its output (`F(x) + x`), easing optimization of deep networks and mitigating vanishing gradients.

**Q29. Could this run on a GPU?**
Yes: change `device` to `cuda`. Training would be dramatically faster than the 7.5 hours on CPU.

**Q30. How would you scale to millions of items?**
Use approximate nearest neighbor search (FAISS/HNSW), store embeddings in a vector database, and precompute/cache.

---

## 16. Setup and how to run

### Prerequisites

- Python 3.8+ (project venv uses PyTorch CPU build)
- In git: `models/fashion_model.pth`, `features/features.npy` (Git LFS), `features/labels.npy`, `data/test_upload/`
- Not in git: `data/FashionMNIST/` (download locally)

### Install

```powershell
python -m venv venv
.\venv\Scripts\activate
pip install -r requirements.txt
```

If PyTorch is missing in the venv:

```powershell
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

### After cloning (Git LFS)

```bash
git lfs install
git lfs pull
```

### Download the dataset (one time)

```powershell
.\venv\Scripts\python scripts\download_fashion_mnist.py
```

This fetches 60,000 train images (needed to **display** results) and 10,000 test images (accuracy checks) into `data/FashionMNIST/raw/`.

### Run the app

Always use the **venv** Python (global Python may have a broken PyTorch DLL):

```powershell
venv\Scripts\python.exe -m streamlit run app.py
```

Then upload, for example, `data/test_upload/test_sneaker.png`.

### Retrain (optional, about 7.5 hours on CPU)

```powershell
.\venv\Scripts\python scripts\train_model.py
```

Or open `FinalProject_1.ipynb` and set `FORCE_RETRAIN = True`.

### Verify artifacts

```powershell
.\venv\Scripts\python scripts\verify_training.py
```

Runs 10 checks: files exist, features are `(60000, 512)` and L2-normalized, labels are `(60000,)` with values 0-9, the model loads with all keys matched, test accuracy is at least 90% (currently **92.81%**), and the raw train data is present. Last run: **10/10 passed**.

---

## 17. Repository layout and git/LFS notes

| Path | Purpose |
|------|---------|
| `app.py` | Streamlit UI |
| `FinalProject_1.ipynb` | Train, evaluate, visualize (notebook version) |
| `utils/model.py` | Load classifier / embedding model |
| `utils/preprocessing.py` | Inference preprocessing (must match training) |
| `utils/recommender.py` | `ContentRecommender` (cosine similarity, top-k) |
| `scripts/train_model.py` | Full training + feature extraction |
| `scripts/verify_training.py` | Artifact sanity checks |
| `scripts/download_fashion_mnist.py` | Download 70k images locally |
| `models/fashion_model.pth` | Trained weights (about 43 MB) |
| `features/features.npy` | 60,000x512 embeddings (about 117 MB, **Git LFS**) |
| `features/labels.npy` | 60,000 class IDs |
| `data/test_upload/` | 10 demo images |
| `data/FashionMNIST/` | Local dataset, git-ignored |
| `Image Recommendation Guide.md` | Beginner learning guide |

**Why Git LFS:** GitHub rejects files over 100 MB; `features.npy` is about 117 MB, so it is tracked with LFS (`.gitattributes`).

---

## 18. Glossary

| Term | Meaning |
|------|---------|
| Transfer learning | Reusing a model pretrained on a large dataset for a new task |
| Fine-tuning | Continuing training of some pretrained layers on new data |
| Frozen layer | Layer whose weights are not updated (`requires_grad=False`) |
| Embedding | Fixed-length vector summarizing an item's content |
| L2 norm | Euclidean length of a vector |
| Cosine similarity | Cosine of the angle between two vectors |
| Residual connection | Skip connection adding block input to output |
| BatchNorm | Normalizes activations per batch; behaves differently in train vs eval |
| Augmentation | Random label-preserving transformations to expand training variety |
| Hit@5 | Average fraction of top-5 results sharing the query's class |
| Content-based | Recommends using item content, not user behavior |
| Catalog | The set of items that can be recommended (60k train images) |
| LFS | Git Large File Storage for files exceeding normal limits |

---

## 19. Simple guide: run the app and give a demo

Use this the day of the viva. First-time setup (venv, packages, Git LFS) is in [Section 16](#16-setup-and-how-to-run). Do that the evening before, not in the viva room.

### Before you leave home

1. Open PowerShell and go to the project:

   ```powershell
   cd C:\Recommendation_Engine
   ```

2. Check the model and the catalog are present:

   ```powershell
   Test-Path models\fashion_model.pth
   Test-Path features\features.npy
   Test-Path data\FashionMNIST\raw\train-images-idx3-ubyte
   ```

   All three should print `True`. If the last one is `False`, download the dataset once:

   ```powershell
   .\venv\Scripts\python.exe scripts\download_fashion_mnist.py
   ```

3. Start the app with the **venv** Python:

   ```powershell
   .\venv\Scripts\python.exe -m streamlit run app.py
   ```

4. Open the Local URL shown in the terminal (usually `http://localhost:8501`).

5. Upload `data\test_upload\test_sneaker.png`. You should see 5 images and a **visual match** score on each. Close the app with `Ctrl+C` when you are done checking.

### What to say while the app is running (about 3 minutes)

1. **Upload** `test_sneaker.png`. Say: "The app turns my image into a 512-number fingerprint, the same way the catalog was built."
2. **Point at "Detected category".** Say: "That is the classifier's guess. It is only shown on screen. It does not decide the recommendations."
3. **Point at the 5 images.** Say: "These are the 5 closest fingerprints out of 60,000 training images, using cosine similarity. The score is the same number used to rank them."
4. **Point at a caption**, for example `Sneaker · catalog #... · visual match 0.891`. Say: "The class name and catalog number are only for display. Search itself uses the embeddings in `features.npy`, not filenames."
5. **Upload a second image**, such as `test_bag.png` or `test_shirt.png`. A bag should look very consistent. A shirt may mix T-shirt, pullover or coat, because those classes look alike at 28x28. Say so if it happens: that is a known limitation, not a crash.

### If something fails during the demo

| What you see | What to do |
|--------------|------------|
| `DLL load failed while importing _C` | The global Python was used. Stop the app and run the venv command above. |
| Missing model or features | The repo was cloned without Git LFS. Run `git lfs pull`. |
| Results cannot show images | The Fashion-MNIST train files are missing. Run `scripts\download_fashion_mnist.py`. |
| Browser did not open | Copy the Local URL from the terminal into the browser. |

### What not to do in the viva

- Do not retrain. Training takes about 7.5 hours on CPU. The trained files are already in the repo.
- Do not claim the classifier chooses the 5 recommendations. It only displays the category.

---

## 20. Complete viva flow script

Practice this out loud. The lines in quotes are what you say. The rest is what you do. If the examiner interrupts, answer from [Section 15](#15-viva-questions-and-model-answers), then return to the next step.

**Total time to prepare for:** about 10 to 15 minutes, plus questions.

### Step 1. Opening (30 seconds)

> "This is a content-based fashion image recommender. You upload a clothing image, and the system returns the 5 most visually similar items from 60,000 Fashion-MNIST training images. It uses a ResNet18 trained with transfer learning, 512-dimensional embeddings, and cosine similarity. Test accuracy is 92.81%."

### Step 2. The problem and the idea (1 minute)

> "The system has two jobs. First, it learns to classify clothing into 10 types, so its internal features capture shape and texture. Second, it throws away the final classification layer and uses those features as a visual fingerprint. Recommendations are a similarity search over fingerprints, not a search by filename or by the predicted class."

Point at the architecture in [Section 5](#5-system-architecture) if you have the README open.

### Step 3. Why the first version was weak (1 minute)

> "The first version reached 81.25% test accuracy and weak recommendations, about 1 of 5 matching. There were four problems. It trained on only 8,000 of 60,000 images. It trained for only 2 epochs with the whole backbone frozen. The catalog also had only 8,000 items. And the notebook normalized images with mean 0.5 and std 0.5, while the app used ImageNet statistics, so the uploaded image and the catalog were not in the same numerical space."

### Step 4. What we changed, and why (2 to 3 minutes)

Say these in order. If time is short, cover changes 1, 2 and 4 in detail and name the rest.

1. > "We trained on all 60,000 images instead of 8,000, so the model saw much more variety inside each class."
2. > "Training is in two phases. First the backbone is frozen and only the new classifier head is trained, for 8 epochs. Then `layer4` is unfrozen and trained with the head for 4 epochs. The head starts with random weights, so training it first stops large early errors from damaging the pretrained features. `layer4` learns at one tenth of the head's learning rate, 0.0001 versus 0.001, so we adjust its knowledge instead of overwriting it."
3. > "We used 12 epochs in total instead of 2, because the model was under-trained."
4. > "We added horizontal flip and a small rotation, but only during training. Test images and catalog embeddings use a fixed transform, so the results stay repeatable."
5. > "Training, catalog creation and the app now all use the same ImageNet normalization. The pretrained model expects that scale, and the query must be preprocessed exactly like the catalog."
6. > "Every embedding is L2-normalized, so cosine similarity depends on direction, not on vector length."
7. > "The catalog grew from 8,000 to 60,000 images, so a closer match is more likely to exist."
8. > "We removed an optional same-category boost. It added 0.15 to items in the predicted class, which could override visual similarity. Ranking is now pure cosine similarity. The detected category is still shown, but it does not affect the 5 results."

If asked "which change helped most?":

> "We did not run a formal ablation, because a full CPU training run takes about 7.5 hours. The clearest observed jump was after fine-tuning `layer4`: head-only training was around 84% on the training set, and fine-tuning took it to about 93%, with 92.81% on the test set. The preprocessing fix matters separately, because a mismatched query cannot be compared fairly with the catalog even if the classifier is accurate."

### Step 5. Walk through one recommendation (2 minutes)

Open the running app, or describe it if the demo cannot run.

> "I upload an image. It is resized to 224 by 224, converted to 3 channels, and normalized with ImageNet statistics. The classifier prints a detected category, which is only for display. The embedding model, which has no final fully connected layer, produces 512 numbers. Those are L2-normalized and compared with all 60,000 catalog embeddings using cosine similarity. The 5 highest scores are returned. The app then loads Fashion-MNIST training image number `i` to display catalog row `i`. The visual match score on screen is the same score used for ranking."

Optional extra, if asked how ResNet18 is built:

> "ResNet18 has 18 weighted layers: one initial convolution, 16 convolutions in four stages, and one fully connected layer. Each stage is not a single layer. It contains 2 blocks, and each block contains 2 convolutions. Early stages see edges. Later stages see larger shapes. The 512 numbers come from `layer4`, after average pooling."

### Step 6. Results, said honestly (1 minute)

> "On the 10,000 held-out test images, classification accuracy is 92.81%. That is the clean generalization number, because the model never trained on those images.
>
> For recommendations, I also measured hit@5: 93.04% of the top 5 results share the query's class, on 1,000 sampled catalog queries. Bag, trouser, sandal and sneaker are near 99%. Shirt is the weakest, about 76%, because shirt, T-shirt, pullover and coat look similar at this resolution.
>
> Hit@5 is a proxy, and the queries were training images, so it is somewhat optimistic. It measures consistency inside the catalog. It is not a strict unseen-image retrieval score."

### Step 7. Limitations (30 seconds)

> "The model is trained on small grayscale icons, so real color photos are outside what it learned. Resizing 28 by 28 to 224 by 224 adds no new detail. The catalog is the training set. Search is brute force, which is fine for 60,000 items but not for millions. And the system is not personalized, because it does not use user history."

### Step 8. Future work, only if asked (30 seconds)

> "I would fine-tune more layers, add a learning-rate schedule, try metric learning such as triplet loss so the embeddings are trained directly for similarity, measure retrieval on the test images, and use an approximate nearest neighbor index such as FAISS if the catalog became much larger."

### Step 9. Closing (20 seconds)

> "To summarize: we fixed the preprocessing mismatch, trained on the full dataset with two-phase fine-tuning, and made recommendations a pure similarity search over 60,000 normalized embeddings. The app shows the 5 closest training images, and the score on each one is the score that ranked it."

### After the demo: likely questions

These are the questions most likely to follow this flow. Full answers are in [Section 15](#15-viva-questions-and-model-answers).

| If they ask | Start with |
|-------------|------------|
| Why ResNet18, not training from scratch? | Transfer learning reuses edge and texture features learned on ImageNet. |
| Why not freeze the whole backbone? | Head-only training was capped around 84% training accuracy. Fine-tuning `layer4` adapted the high-level features. |
| Why unfreeze only `layer4`? | Early layers are generic. The last stage is the most task-specific, and it is cheaper to train on CPU. |
| Why ImageNet normalization? | The pretrained weights expect that input scale, and train, catalog and app must match. |
| Why remove `fc` for embeddings? | The 10 class scores throw away detail. The 512 numbers before `fc` are richer for similarity. |
| Does a wrong category change the results? | No. The classifier is display only. Ranking uses the embedding. |
| Why is hit@5 not the same as accuracy? | Accuracy is on held-out test images. Hit@5 checks whether neighbors share a class, and our sample used training images. |
| Why not collaborative filtering? | We have no user history. Content-based search works from the image itself. |
| Why is `features.npy` in Git LFS? | It is about 117 MB, and GitHub rejects normal files over 100 MB. |

### One-page memory card

Read this once just before you enter.

- Task: upload an image, return 5 visually similar catalog items.
- Model: pretrained ResNet18, head for 8 epochs, then `layer4` + head for 4 epochs.
- Accuracy: 81.25% before, 92.81% after.
- Catalog: 60,000 embeddings, each 512 numbers, L2-normalized.
- Search: cosine similarity. The on-screen score is the ranking score.
- Classifier: shown as "Detected category". It does not rank the results.
- Weakest class: Shirt, because it looks like T-shirt, pullover and coat.
- Honest limit: hit@5 of 93.04% was measured on training images, so it is optimistic.

---

## 21. Detailed explanation script (when no questions are asked)

Use this when the examiner says "explain your project in detail" and does not ask questions. Speak the lines in order. Pause briefly at each heading, but do not wait for a question. If they interrupt, answer, then continue from the next heading.

**Time:** about 12 to 15 minutes. Section 20 is the shorter, question-friendly version. This section is the full spoken explanation.

### 1. What the project is

> "This project is a content-based image recommendation system for clothing. A user uploads one image, and the system returns the five most visually similar clothing images from a catalog of 60,000 images.
>
> Content-based means the recommendation uses only the content of the image, that is, its pixels and the visual features learned from those pixels. It does not use purchase history, ratings, or other users. Because of that, a brand-new image can be recommended immediately. The trade-off is that the system is not personalized.
>
> The catalog is the Fashion-MNIST training set. The model is a ResNet18 that started from ImageNet weights. Similarity is measured with cosine similarity on 512-dimensional embeddings. On the held-out test set, classification accuracy is 92.81 percent."

### 2. What problem it solves, and what it does not solve

> "The practical problem is: given a picture of an item, find other items that look like it. A normal classifier only answers 'what type is this?' A recommender must answer 'which stored items look most like this one?'
>
> Those are different jobs. Two sneakers can both be classified as sneaker and still look quite different. So the system does not recommend by class name, and it does not recommend by filename. It compares the visual fingerprints of the images.
>
> It also does not search the raw image files during ranking. The fingerprints are computed in advance and stored in features.npy. The images are loaded only after the five winners are known, so they can be displayed."

### 3. The dataset

> "Fashion-MNIST contains 70,000 grayscale images of clothing, each 28 by 28 pixels. There are 10 balanced classes: T-shirt, trouser, pullover, dress, coat, sandal, shirt, sneaker, bag, and ankle boot.
>
> The data is split into 60,000 training images and 10,000 test images. I use the training images for two things: to train the model, and to form the recommendation catalog. I use the test images only to measure accuracy. The model never trains on the test images, and the test images are not in the catalog.
>
> The images are stored locally as binary IDX files, not as thousands of separate PNGs. The app reads them through the Fashion-MNIST loader in torchvision. The raw dataset is not committed to git, because it is large and can be downloaded. What is committed is the trained model and the precomputed embeddings.
>
> One difficulty of this dataset is that several classes look alike at low resolution. Shirt, T-shirt, pullover, and coat are the usual confusions. That matters later when I explain the results."

### 4. Why ResNet18 and transfer learning

> "ResNet18 is a convolutional neural network with 18 weighted layers. Those 18 are one initial convolution, 16 convolutions arranged as four stages, and one fully connected layer. Pooling and ReLU are not counted, because they have no learnable weights.
>
> The word layer1, layer2, layer3, or layer4 does not mean a single layer. Each of those is a stage. Each stage contains 2 residual blocks, and each block contains 2 convolutions. So each stage contains 4 convolutions.
>
> A residual block computes its result and then adds the original input back: output equals F of x, plus x. That skip connection helps the network train, because each block only has to learn what to change, and the original information is not lost.
>
> Across the four stages, the image becomes smaller and the number of feature channels grows, from 64 up to 512. Early stages respond to simple edges. Later stages respond to larger shapes. After the last stage, average pooling produces one 512-number vector. That vector is the embedding used for recommendation.
>
> I did not train this network from random weights. I started from weights learned on ImageNet, which has more than a million ordinary photos. Early layers already know useful patterns such as edges and textures. Reusing them is transfer learning. It needs less data and less computation than learning everything from scratch."

### 5. What I changed on the model, and how it was trained

> "The original ResNet18 ends with a layer for 1,000 ImageNet classes. I replaced that with a new layer for our 10 clothing classes. That new layer starts with random weights, so it has to be trained.
>
> Training was done in two phases.
>
> In phase 1, I froze the whole pretrained backbone and trained only the new classifier head, for 8 epochs. The head has to learn first. If the backbone were unfrozen immediately, the large errors from the random head could damage the useful pretrained weights.
>
> In phase 2, I unfroze layer4, the last stage, and trained it together with the head for 4 more epochs. layer4 used a smaller learning rate, 0.0001, while the head used 0.001. The smaller rate adjusts the pretrained knowledge instead of overwriting it. I unfroze only layer4 because early stages are generic, while the last stage is the most specific to the task, and training fewer layers is also practical on a CPU.
>
> The optimizer was Adam and the loss was cross-entropy. The batch size was 64. During training only, I used a random horizontal flip and a rotation of up to 10 degrees. Those changes keep the clothing label the same, and they help the model generalize. Test images and catalog embeddings did not use random augmentation, so the measurements stay repeatable.
>
> This training run took about 7.5 hours on CPU. The trained weights were saved in fashion_model.pth. For the viva I use that saved model. I do not retrain during the demonstration."

### 6. Preprocessing, including ImageNet normalization

> "Every image, whether it is used for training evaluation, for building the catalog, or for an upload in the app, goes through the same preparation.
>
> First it is resized to 224 by 224, because that is the input size ResNet18 was pretrained on. Then the grayscale image is copied into 3 channels, because the pretrained first layer expects 3 channels. Then the pixel values are scaled from 0 to 255 down to 0 to 1.
>
> After that, ImageNet normalization is applied. For each channel, the value becomes pixel minus the ImageNet mean, divided by the ImageNet standard deviation. The means are about 0.485, 0.456, and 0.406. The standard deviations are about 0.229, 0.224, and 0.225. This does not change what the picture shows. It puts the numbers on the scale the pretrained model was trained with.
>
> This step is essential for another reason. The catalog embeddings and the uploaded image must be produced with the same preparation. If the query is normalized differently from the catalog, the similarity comparison is not fair, even if the classifier itself is accurate. In this project, training, catalog creation, and the app all use the same ImageNet values.
>
> Resizing a 28 by 28 image up to 224 by 224 does not add new detail. It only matches the input size the network expects. I should be clear about that if asked."

### 7. From classifier to recommender

> "The trained network can be used in two ways, and both ways load the same saved weights.
>
> With the final layer kept, the network outputs 10 scores. The highest score is the predicted class. In the app, this is shown as Detected category. That label is only displayed. It does not choose the five recommendations.
>
> With the final layer removed, the network outputs the 512-number embedding. This is the representation used for similarity. I remove the final layer because the 10 class scores throw away detail. Two different-looking sneakers can both receive a high sneaker score, while the 512 numbers still describe shape and pattern.
>
> After training, I passed all 60,000 training images through the network in evaluation mode, without the final layer. Evaluation mode matters because batch normalization behaves differently during training and inference. The feature loader is not shuffled, so row i of the saved features belongs to training image i. The app depends on that alignment when it displays a result.
>
> The saved files are features.npy, which is 60,000 rows by 512 columns, and labels.npy, which stores the class of each of those 60,000 images. labels.npy is used for the caption under each result and for the hit-rate check. It is not used to rank the recommendations."

### 8. L2 normalization and cosine similarity

> "Each embedding is L2-normalized. That means the vector is divided by its own length, so its length becomes 1. I do this for the catalog and for the uploaded image.
>
> The reason is that the raw length of an embedding can reflect things such as contrast or activation strength, not just the shape of the clothing. After normalization, comparison depends on direction, which represents the pattern of features.
>
> Cosine similarity measures the angle between two vectors. A value near 1 means the embeddings point in almost the same direction. A value near 0 means they are unrelated. For vectors that already have length 1, cosine similarity is simply the dot product.
>
> Euclidean distance would give the same ranking for normalized vectors, because the two measures are mathematically linked. I used cosine similarity because it is the usual choice for this kind of embedding search, and it is easier to explain.
>
> The search itself is brute force. The query is compared with all 60,000 catalog embeddings, and the 5 highest scores are kept. At 60,000 items this is fast enough. For millions of items, an approximate nearest-neighbor index would be needed."

### 9. What happens when someone uploads an image

> "When an image is uploaded, the app converts it to RGB and runs the same preprocessing used for the catalog. The resulting tensor is sent through the network twice.
>
> The classifier produces the detected category, which is printed under the uploaded image. The embedding model produces 512 numbers, which are then L2-normalized. Those 512 numbers are compared with every row of features.npy. The five highest cosine scores become the recommendations.
>
> For each winning index, the app loads Fashion-MNIST training image number i, and shows the image, the class name from labels.npy, the catalog index, and the visual match score. The score printed on the screen is the same score used to rank that result, so the order and the numbers agree.
>
> If the classifier guesses the wrong category, the five recommendations do not automatically become wrong for that reason. Ranking uses the embedding, not the printed category. The printed category can still be wrong, and I would say so if the screen shows an incorrect label."

### 10. How I measured the result

> "There are two different measurements, and they should not be mixed up.
>
> Classification accuracy is 92.81 percent on the 10,000 test images. Those images were not used for training, so this is the clean estimate of how well the model recognizes unseen images.
>
> For recommendation quality, I measured hit at 5. For a query, I look at its five nearest catalog neighbors and count how many share the query's class. Averaged over 1,000 sampled queries, the result was 93.04 percent. Bag, trouser, sandal, and sneaker were close to 99 percent. Shirt was the weakest, at about 76 percent, which matches the known confusion between shirt, T-shirt, pullover, and coat.
>
> Hit at 5 is only a proxy. Two images can look similar and still have different labels, or share a label and still look different. Also, those 1,000 queries came from training images, so the hit rate is somewhat optimistic. It measures consistency inside the catalog. It is not a strict test of recommendation quality on unseen images. If I extended the evaluation, I would embed the 10,000 test images and check whether their nearest neighbors in the 60,000-image catalog share the correct class."

### 11. Limitations I would state without being asked

> "The model was trained on small grayscale clothing icons, so ordinary color photographs are outside what it learned well. The catalog is the same set of images used for training. Search is brute force. The system is not personalized. And I would not claim that every visually similar pair is treated as correct by the class-based metric."

### 12. What I would do next

> "The next improvements would be to fine-tune more layers, use a learning-rate schedule, and train the embeddings directly for similarity, for example with triplet loss, instead of using classification only as an indirect way to learn features. I would also evaluate retrieval on the test images, and use an approximate search index if the catalog became much larger."

### 13. Closing, then stop

> "To summarize the whole system: a pretrained ResNet18 is trained to classify clothing, first by training the new head and then by fine-tuning layer4. The final classification layer is removed, and every training image becomes a 512-number, L2-normalized embedding. An uploaded image is processed the same way and compared with all 60,000 embeddings by cosine similarity. The app displays the five closest training images, and the score on each image is the score that ranked it. Test accuracy is 92.81 percent. That is the complete flow."

Then stop speaking. Do not add new topics unless the examiner asks.

### If they stay silent after the closing

Wait. Do not start repeating the explanation. A short follow-up is enough only if the silence continues:

> "I can demonstrate the app with a sample sneaker or bag image, or I can go deeper into training, embeddings, or the evaluation, whichever you prefer."

### Timing if the examiner asks you to keep it shorter

If they say "briefly", do not use this section. Use only these five sentences:

> "The system recommends the five most visually similar clothing images from 60,000 Fashion-MNIST training images. A pretrained ResNet18 is trained in two phases, then the final layer is removed so each image becomes a 512-number embedding. The upload is compared with the catalog by cosine similarity. The printed category is only for display and does not rank the results. Test accuracy is 92.81 percent."
