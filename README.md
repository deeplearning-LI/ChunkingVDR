# ChunkingVDR Training, Inference & ViDoRe v3 Reproducibility

Visual Document Retrieval (VDR) builds retrieval systems by encoding page
image into embedding with vision-language models. Existing methods face a
fundamental trade-off. Token-level multi-vector models enable fine-grained
evidence matching through late interaction, but require substantial storage
and incur high retrieval latency. Page-level single-vector models are more
efficient, but compress the entire page into a single global representation,
causing local evidence to be overlooked. To address this issue, we propose
**ChunkingVDR**, a chunk-level single-vector VDR framework. It first
constructs an axial chunk pyramid by partitioning pages along horizontal
and vertical reading axes. A lightweight residual alignment adapter then
calibrates query and chunk representations through multi-node contrastive
learning. Finally, a two-route multi-scale retrieval algorithm aggregates
query-relevant evidence across scales. Without costly token-level late
interaction, ChunkingVDR enables local-evidence-aware retrieval.
Experiments on the ViDoRe v3 benchmark show that ChunkingVDR consistently
improves mainstream single-vector backbones, with average gains of **2.10**
and **3.09** points under the **8B** and **2B** settings, respectively.
**ChunkingVDR-8B** achieves **96%** of the retrieval performance of the
best token-level multi-vector model while using only **1.99%** of its
storage and **12.05%** of its latency, achieving a better balance between
performance and efficiency.

Released checkpoints (in `weights/`):


| Adapter                  | Base model               | Embedding dim | Checkpoint dtype | ViDoRe v3 macro-NDCG@10 |
| -------------------------- | -------------------------- | --------------- | ------------------ | ------------------------- |
| `ChunkingVDR-8b_Adapter` | `Qwen3-VL-Embedding-8B`  | 4096          | float32          | **0.6109**              |
| `ChunkingVDR-7b_Adapter` | `Ops-MM-embedding-v1-7B` | 3584          | float32          | **0.5153**              |
| `ChunkingVDR-2b_Adapter` | `Qwen3-VL-Embedding-2B`  | 2048          | float32          | **0.5600**              |

For 7B, encode queries and page views with `Ops-MM-embedding-v1-7B` and apply
the shared adapter to its 3584-dimensional embeddings. The backbone commands
below use Qwen3-VL-Embedding for the 2B and 8B adapters.

---

## Folder layout

```
ChunkingVDR/
├── README.md                          ← this file
├── train.py                           ← training CLI for caching and adapter optimization
├── utils/
│   ├── encoding.py                    ← axial page crops and frozen backbone encoding
│   ├── embedding_cache.py             ← training data and embedding cache shards
│   ├── adapter.py                     ← residual adapter, MN-InfoNCE loss, and adapter export
│   ├── trainer.py                     ← optimizer loop, checkpoints, and resumption
│   └── serialization.py               ← atomic writes and checksums
├── infer.py                           ← minimal inference demo (load base + adapter, rank pages)
├── chunkingvdr.py                     ← full ViDoRe v3 evaluation pipeline
├── weights/
│   ├── ChunkingVDR-8b_Adapter/adapter.pt
│   ├── ChunkingVDR-7b_Adapter/adapter.pt
│   └── ChunkingVDR-2b_Adapter/adapter.pt
└── datasets/                          ← you download ViDoRe v3 here (Step 3)
```

`infer.py` and `chunkingvdr.py` are self-contained. Their dependencies are listed below.

---

## Step 1. Install ms-swift

The base model is loaded via [ms-swift](https://github.com/modelscope/ms-swift)
(modelscope/ms-swift), which provides `swift.infer_engine.TransformersEngine`.

```bash
# Recommended: fresh virtualenv
python -m venv .venv && source .venv/bin/activate

# Install ms-swift + dependencies
pip install 'ms-swift'
pip install torch numpy pandas Pillow

# flash-attn (strongly recommended for speed and used in our evaluation)
pip install flash-attn --no-build-isolation
```

If `flash-attn` wheel is unavailable for your CUDA/torch combination, build
from source: [https://github.com/Dao-AILab/flash-attention](https://github.com/Dao-AILab/flash-attention). You can also
fall back to `--attn_impl sdpa` in the steps below.

Tested environment:

```
Python 3.12.13
PyTorch 2.8.0+cu128 (CUDA 12.8)
transformers 5.6.2
accelerate 1.13.0
flash-attn 2.8.3 (+cu12torch28cxx11abitrue)
```

---

## Step 2. Download the base model

Pull either (or both) Qwen3-VL-Embedding checkpoints from Hugging Face:

```bash
# 2B base
huggingface-cli download Qwen/Qwen3-VL-Embedding-2B \
    --local-dir models/Qwen3-VL-Embedding-2B

# 8B base
huggingface-cli download Qwen/Qwen3-VL-Embedding-8B \
    --local-dir models/Qwen3-VL-Embedding-8B
```

Pair each adapter with the base model listed in the checkpoint table.
The base model stays **frozen** during adapter training. To train your own
adapter, follow [Train ChunkingVDR](#train-chunkingvdr). To evaluate a released
adapter, continue with Step 3.

---

## Step 3. Download ViDoRe v3

Source collection: [https://huggingface.co/collections/vidore/vidore-benchmark-v3](https://huggingface.co/collections/vidore/vidore-benchmark-v3)

The collection has **8 subdatasets**. Download each one as
`datasets/vidore_v3_<name>/` so `chunkingvdr.py` can discover it by the `vidore_v3` prefix.

```bash
mkdir -p datasets

for SUBSET in \
    vidore_v3_computer_science \
    vidore_v3_energy \
    vidore_v3_finance_en \
    vidore_v3_finance_fr \
    vidore_v3_hr \
    vidore_v3_industrial \
    vidore_v3_pharmaceuticals \
    vidore_v3_physics
do
    huggingface-cli download vidore/$SUBSET --repo-type dataset \
        --local-dir datasets/$SUBSET
done
```

`huggingface-cli download` produces the expected layout for each subdataset.

```
datasets/vidore_v3_<name>/
├── corpus/*.parquet     ← page images
├── queries/*.parquet    ← text queries
└── qrels/*.parquet      ← relevance judgements
```

You can also download a single subdataset and pass `--dataset vidore_v3_<name>`
to `chunkingvdr.py` to evaluate it.

---

## Step 4. Quick smoke test with `infer.py`

`infer.py` loads the base model and adapter, encodes text queries and page
images, and ranks the pages by cosine similarity. Use it to verify the
environment before running the full benchmark.

```bash
python infer.py \
    --model models/Qwen3-VL-Embedding-8B \
    --adapter_path weights/ChunkingVDR-8b_Adapter \
    --query "total revenue in 2023" \
    --query "operating margin vs prior year" \
    --images path/to/page_a.png path/to/page_b.png path/to/page_c.png
```

Expected output:

```
Query embedding shape:    (2, 4096)
Document embedding shape: (3, 4096)

Top-3 page(s) per query:
  [Q0] 'total revenue in 2023'
      page_b.png=0.4397  page_c.png=0.2439  page_a.png=0.1996
  [Q1] 'operating margin vs prior year'
      ...
```

If you see the embedding shapes printed and reasonable cosine scores,
the model is working. Use `--adapter_device cuda:0` (or another device) to
control where the MLP adapter runs. The base model follows
`--device_map auto` (default).

For programmatic use, the entry point is the `Retriever` class:

```python
from infer import Retriever

retriever = Retriever(
    model="models/Qwen3-VL-Embedding-8B",
    adapter_path="weights/ChunkingVDR-8b_Adapter",
)
q_emb = retriever.encode_queries(["some query"])           # (1, 4096) float32, L2-normalized
d_emb = retriever.encode_images([PIL.Image.open("p.png")]) # (N, 4096) float32, L2-normalized
scores = q_emb @ d_emb.T                                   # cosine similarity
```

---

## Step 5. Full ViDoRe v3 evaluation with `chunkingvdr.py`

`chunkingvdr.py` runs the complete ChunkingVDR pipeline on the ViDoRe v3
benchmark: page → axial pyramid blocks → adapter → block embeddings →
TMR scoring → NDCG@{1,3,5,10,20}, Recall@k, MRR.

### 5.1. Build the block index (per subdataset)

This step pre-computes the page-block embeddings and caches them under
`--cache_dir` (default `./cache/vdb`). The cache is keyed by
`(model, adapter_sha256, split_config)`, so building once lets you re-run
evaluation cheaply afterward.

```bash
python chunkingvdr.py \
    --mode index \
    --model models/Qwen3-VL-Embedding-8B \
    --adapter_path weights/ChunkingVDR-8b_Adapter \
    --vidore_dir datasets
```

This indexes all 8 subdatasets. To index just one:

```bash
python chunkingvdr.py \
    --mode index \
    --model models/Qwen3-VL-Embedding-8B \
    --adapter_path weights/ChunkingVDR-8b_Adapter \
    --vidore_dir datasets \
    --dataset vidore_v3_finance_en
```

### 5.2. Run evaluation

Use `--mode index_eval` (default) to index + evaluate in one shot, or
`--mode eval` to reuse an existing index:

```bash
python chunkingvdr.py \
    --mode eval \
    --model models/Qwen3-VL-Embedding-8B \
    --adapter_path weights/ChunkingVDR-8b_Adapter \
    --vidore_dir datasets
```

Output is written to `./results/vidore/v3/chunkingvdr/eval_results.json`
(override with `--output_file`). Per-dataset timing stats are written
alongside it.

### 5.3. Tips

- **First run is slow** (encodes every page block from every subdataset).
  Budget ~30 min/subdataset for 8B on a single GPU. Subsequent runs
  with the same `--cache_dir` skip indexing entirely.
- **2B model**: same commands, just swap `Qwen3-VL-Embedding-8B` →
  `Qwen3-VL-Embedding-2B` and `ChunkingVDR-8b_Adapter` →
  `ChunkingVDR-2b_Adapter`.
- **Smoke test**: pass `--num_samples 32` to evaluate on just 32 queries
  per subdataset. Useful for verifying the pipeline end-to-end before
  committing to a full run.
- **Memory pressure**: lower `--max_pixels` (default `1310720` ≈ 1.3 MP)
  or `--batch_size` (default `128`).

---

## Two-Route Multi-Scale Retrieval (TMR)

For a (query, page) pair, with adapted query representation `z_q` and the
page's adapted view embeddings `{z_u}`:

```
Per-page view set:
    V = {v_full} ∪ {horizontal bands at scales ℓ_1, …, ℓ_m}
              ∪ {vertical columns at scales ℓ_1, …, ℓ_m}
    For each view u:  z_u = Adapter(base_model(u))    # L2-normalized
                     s_u = cos(z_q, z_u)

Per axis A ∈ {H, V}, per scale ℓ_k:
    candidate set C_k^A = views on axis A at scale ℓ_k
    t_k^A = argmax_{u ∈ C_k^A} s_u                

Evidence route:
    P^A = {v_full, t_1^A, t_2^A, …, t_m^A}

Route score (Eq. 5 in the paper):
    RouteScore(P) = max_{t ∈ P} s_t + (1 / |P|) Σ_{t ∈ P} s_t + s_full

Page score:
    page_score = max(RouteScore(P^H), RouteScore(P^V))
```

TMR selects the highest-scoring view at each scale **independently**, regardless
of parent-child containment or other spatial relationships. The
`max(P)` and `s_full` terms may overlap when the full-page view itself is the
highest-scoring view.

All of the above is hardcoded in `chunkingvdr.py`.

---

## Train ChunkingVDR

This guide trains the **Residual Alignment Adapter** in ChunkingVDR with
**Multi-Node InfoNCE (MN-InfoNCE)**. The visual document embedding backbone
stays frozen. The trained adapter is shared by queries and document chunks,
and its checkpoint can be loaded by `infer.py` and `chunkingvdr.py`.

Run the commands below from the directory containing `train.py`.

### Method

Training uses two components of ChunkingVDR:

1. **Axial Chunking-Pyramid (ACP)** constructs horizontal bands at scales
   `{2, 3, 4}` and vertical columns at scales `{2, 3}`. This produces 14 local
   views per page. The full-page view belongs to the retrieval pyramid but
   is excluded from the training objective, as specified in Eq. (2).
2. **Residual Alignment Adapter with MN-InfoNCE** learns a common embedding
   space for queries and chunks. The adapter computes
   `z = normalize(x + alpha * MLP(LayerNorm(normalize(x))))`.

For a query and one candidate page, let `s` contain the cosine similarities
between the adapted query and that page's adapted local chunks. The training
score implements Eq. (2):

```text
v = top_k(s, K)
S(query, page) = tau_s * (logsumexp(v / tau_s) - log(K))
```

Each training example contains one positive page and two negative pages.
MN-InfoNCE applies cross-entropy to their page scores divided by `tau_c`,
with the positive page as the target, following Eq. (3). Other examples in
the batch are not added as negatives.

**Two-Route Multi-Scale Retrieval (TMR)** is used at retrieval time by
`chunkingvdr.py`. Its route score is different from the training score.
Evaluation uses the full-page view together with the local views.

### Training environment

Install the dependencies in [Step 1](#step-1-install-ms-swift) and download the matching backbone in [Step 2](#step-2-download-the-base-model).
The default backbone attention implementation is `flash_attn`. If
FlashAttention is unavailable, use `--attn_impl sdpa` when building the
embedding cache. A GPU is recommended for encoding the frozen backbone.
Adapter-only training can also run with `--device cpu`.

### Prepare the training examples

The paper uses 50,000 image-text pairs sampled from the **ColPali training
split**. Supply training examples as a UTF-8 JSONL file, with one JSON object
per line:

```json
{"query": "What is the total revenue?", "positive": "pages/revenue.png", "negatives": ["pages/expenses.png", "pages/balance_sheet.png"]}
{"query": "What is the operating margin?", "positive": "pages/margin.png", "negatives": ["pages/cash_flow.png", "pages/inventory.png"]}
```

The required fields are:


| Field       | Type            | Meaning                            |
| ------------- | ----------------- | ------------------------------------ |
| `query`     | string          | Retrieval query.                   |
| `positive`  | string          | Path to its relevant page image.   |
| `negatives` | list of strings | Paths to two negative page images. |

Image paths are resolved relative to `--image_root`, or to the JSONL file's
parent directory if `--image_root` is omitted. For example:

```text
data/
├── train.jsonl
└── pages/
    ├── revenue.png
    ├── expenses.png
    └── ...
```

Provide two negative pages for each query when preparing the JSONL file.
Use the ColPali training split for adapter training and ViDoRe v3 for
evaluation. Keep a record of the dataset version and the procedure used to
select training examples and negatives.

By default, `--dataset_limit 50000` selects at most 50,000 examples with
`--seed 42`. Smaller files use all their examples. Selection is deterministic,
and the selected examples retain their original file order. Set
`--dataset_limit 0` to use the entire supplied training file.

### Build frozen embeddings

The first stage encodes queries and ACP local views with the frozen base
model. It saves float32 embeddings on CPU for subsequent adapter training.
Query and image instructions match those in `infer.py`:

```text
Query: Find a document image that matches the given query.
Image: Represent the user's input.
```

For the 2B backbone:

```bash
python train.py \
    --mode cache \
    --model models/Qwen3-VL-Embedding-2B \
    --train_data data/train.jsonl \
    --image_root data \
    --cache_dir cache/train-2b
```

For the 8B backbone, use `models/Qwen3-VL-Embedding-8B` and a separate
cache directory such as `cache/train-8b`. Caches must match the backbone
and ACP settings used for training.

The default encoding batch size is 8. Lower `--encode_batch_size` if GPU
memory is limited. `--cache_batch_size` controls how many training examples
are stored in each cache file. Use `--batch_size` to set the optimizer batch size. The default image limit is `--max_pixels 1310720`.

### Train the adapter

Once embeddings are available, adapter training does not load the backbone:

```bash
python train.py \
    --mode train \
    --cache_dir cache/train-2b \
    --output_dir outputs/chunkingvdr-2b
```

For 8B, change the cache and output directories to `cache/train-8b` and
`outputs/chunkingvdr-8b`. Choose a new, empty output directory for each run.
The embedding dimension is inferred from
the cache. By default, the adapter's hidden dimension is half of that value:
2048 → 1024 for 2B, and 4096 → 2048 for 8B.

To run both stages with one command:

```bash
python train.py \
    --mode cache_train \
    --model models/Qwen3-VL-Embedding-2B \
    --train_data data/train.jsonl \
    --image_root data \
    --cache_dir cache/train-2b \
    --output_dir outputs/chunkingvdr-2b
```

The defaults that correspond to the paper's training description are:


| Setting                      | Argument              | Default    |
| ------------------------------ | ----------------------- | ------------ |
| Training examples            | `--dataset_limit`     | 50,000     |
| Horizontal ACP scales        | `--horizontal_levels` | `2,3,4`    |
| Vertical ACP scales          | `--vertical_levels`   | `2,3`      |
| Negative pages per query     | `--num_negatives`     | 2          |
| Top-K local chunks           | `--top_k`             | 2          |
| Aggregation temperature, τs | `--score_temperature` | 0.1        |
| Contrastive temperature, τc | `--temperature`       | 0.1        |
| Epochs                       | `--epochs`            | 2          |
| Optimizer batch size         | `--batch_size`        | 32 queries |
| Learning rate                | `--learning_rate`     | 0.0001     |

The residual weight `alpha` is learnable and starts at 0.1. The default
training run completes both epochs and exports the final adapter.

Additional implementation defaults are AdamW, weight decay 0.01, gradient
clipping at norm 1.0, GELU activation, dropout 0.5, and random seed 42. The
MLP's final linear layer starts at zero so the adapter initially preserves
the normalized base embeddings. These details make the implementation
explicit.

Each epoch shuffles the cache shards and the examples within each shard.
Optimizer batches can span cache-file boundaries, so the requested training
batch size is independent of the cache shard size. Use
`python train.py --help` for the complete interface.

### Checkpoints and continuation

Training writes:

```text
outputs/chunkingvdr-2b/
├── adapter.pt
├── training_state.pt
├── training_config.json
├── metrics.jsonl
└── checkpoint-100/
    ├── adapter.pt
    └── training_state.pt
```

`adapter.pt` contains only the adapter state dictionary, adapter name, and
adapter architecture configuration. Its parameters are saved in float32.
It does not contain the base-model weights or optimizer state and is the
file to distribute for inference.

`training_state.pt` stores the state needed to resume optimization, including
the optimizer, random-number generators, and data position. For example:

```bash
python train.py \
    --mode train \
    --cache_dir cache/train-2b \
    --output_dir outputs/chunkingvdr-2b \
    --resume outputs/chunkingvdr-2b/checkpoint-100/training_state.pt
```

Resume with the same cache and training settings. To start a new training
run from existing adapter weights with a fresh optimizer, use
`--init_adapter path/to/adapter.pt` instead.

`--save_steps` controls intermediate checkpoint frequency. For a short
pipeline check, use a small `--dataset_limit` in a separate cache directory
and set `--max_steps 2` for training.

### Evaluate the trained adapter

Pass the resulting adapter directory to the existing evaluation entry point:

```bash
python chunkingvdr.py \
    --mode index_eval \
    --model models/Qwen3-VL-Embedding-2B \
    --adapter_path outputs/chunkingvdr-2b \
    --vidore_dir datasets
```

Follow [Step 3](#step-3-download-vidore-v3) to prepare the benchmark data. [Step 5](#step-5-full-vidore-v3-evaluation-with-chunkingvdrpy) describes the evaluation options.
Always pair the adapter with the backbone used to build its training cache.

---

## Citation

TODO.
