# Setup Guide

Follow these steps in order. All commands run from the project root (`agent1_2_pipeline/`).

---

## Requirements

| | |
|---|---|
| Python | 3.12.x |
| RAM | ≥ 16 GB |
| Disk | ≥ 15 GB free |
| GPU | Optional (NVIDIA ≥ 4 GB VRAM). CPU-only works but is slower. |

---

## Step 1 — Create the Python Environment

```bash
python3.12 -m venv venv
source venv/bin/activate
```

---

## Step 2 — Install PyTorch

> Do this **before** `pip install -r requirements.txt`.

**CPU only (macOS or CPU Linux):**
```bash
pip install torch==2.5.1 torchvision torchaudio
```

**NVIDIA GPU (CUDA 12.1):**
```bash
pip install torch==2.5.1 torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

Verify:
```bash
python -c "import torch; print('CUDA:', torch.cuda.is_available())"
```

---

## Step 3 — Install All Other Dependencies

```bash
pip install -r requirements.txt
```

Verify:
```bash
python -c "import faiss, sentence_transformers, ollama; print('All imports OK')"
```

---

## Step 4 — Get the Graph Data

If `data/tx_data.pt` already exists, **skip this step**.

If you have the raw Elliptic++ CSVs, place them in `dataset/raw/` and run:
```bash
python -m agent1_detection.src.data.pipeline
```

This creates `data/tx_data.pt` and supporting files.

Verify:
```bash
python -c "
import torch
d = torch.load('data/tx_data.pt', weights_only=False)
print('Nodes:', d.x.shape)   # expect [203769, 182]
"
```

---

## Step 5 — Get the Trained Model Checkpoints

If the 5 checkpoint files already exist in `model_outputs/`, **skip this step**.

To train from scratch (5 seeds, ~5 min each on GPU or 6+ hrs on CPU):
```bash
python -m agent1_detection.src.models.balanced_biegcn.train_long --max_epochs 50 --seed 1
python -m agent1_detection.src.models.balanced_biegcn.train_long --max_epochs 50 --seed 7
python -m agent1_detection.src.models.balanced_biegcn.train_long --max_epochs 50 --seed 42
python -m agent1_detection.src.models.balanced_biegcn.train_long --max_epochs 50 --seed 123
python -m agent1_detection.src.models.balanced_biegcn.train_long --max_epochs 50 --seed 999
```

Verify:
```bash
ls model_outputs/best_seed*_long.pt   # should list 5 files
```

To confirm ensemble F1 = 0.5644:
```bash
python -m agent1_detection.src.models.balanced_biegcn.ensemble_recalibrated_long
```

---

## Step 6 — Build the Regulation Search Index

Run this **once**. Re-run it whenever you add new PDFs to `agent2_investigation/corpus/`.

```bash
python -m agent2_investigation.ingest
```

This reads the regulatory PDFs, splits them into clean sentence-aware chunks, and builds:
- `index/regulations.faiss` — dense semantic index (768-dim embeddings)
- `index/regulations_bm25.pkl` — keyword search index
- `index/metadata.pkl` — text and source info for every chunk
- `index/chunk_embeddings.npy` — pre-computed embeddings (used for MMR diversity)

Expected output: **~2021 unique chunks** from 4 PDFs.

Verify:
```bash
ls index/
# regulations.faiss  regulations_bm25.pkl  metadata.pkl  chunk_embeddings.npy
```

---

## Step 7 — Set Up Ollama

Install Ollama from [ollama.com/download](https://ollama.com/download), then:

```bash
# Pull the model (one-time download, ~5 GB)
ollama pull llama3.1:8b

# Start the server — keep this running in a separate terminal
ollama serve
```

---

## Step 8 — Run the Pipeline

```bash
# Quick test — Agent 1 only, no LLM needed
python run_pipeline.py --dry-run

# Full pipeline, 3 transactions from timestep 38
python run_pipeline.py --timestep 38 --max-transactions 3

# Research mode — best quality (HyDE + self-consistency)
python run_pipeline.py --timestep 38 --max-transactions 3 --hyde --self-consistency

# Run on all transactions (whole dataset)
python run_pipeline.py
```

Results are saved to `results/compliance_assessments.json`.

---

## Step 9 — Evaluate Retrieval Quality (Optional)

```bash
# Compare Baseline vs Hybrid vs Full pipeline
python -m agent2_investigation.evaluator

# Per-query breakdown table
python -m agent2_investigation.evaluator --per-query

# Check quote faithfulness rate
python -m agent2_investigation.evaluator --faithfulness-file results/compliance_assessments.json
```

---

## Troubleshooting

| Error | Fix |
|---|---|
| `ModuleNotFoundError` | Activate the venv: `source venv/bin/activate` and run from project root |
| `FileNotFoundError: best_seed1_long.pt` | Run Step 5 training commands |
| `FileNotFoundError: tx_data.pt` | Run Step 4 data pipeline |
| `FileNotFoundError: No index found` | Run `python -m agent2_investigation.ingest` (Step 6) |
| `ollama: model not found` | Run `ollama pull llama3.1:8b` |
| Everything returns `insufficient_evidence` | Ollama is not running — start with `ollama serve` |
| `CUDA out of memory` | Reduce batch size or force CPU with `CUDA_VISIBLE_DEVICES=""` |
| `UnicodeEncodeError` printing `──` (Windows) | The evaluator/ingest print unicode box characters that crash under cp1252. Set `PYTHONIOENCODING=utf-8` before running |

---

## Setup Checklist

```
[ ] Python 3.12 venv created and activated
[ ] PyTorch 2.5.1 installed
[ ] pip install -r requirements.txt done
[ ] data/tx_data.pt exists
[ ] 5 checkpoint files exist in model_outputs/
[ ] python -m agent2_investigation.ingest ran successfully (4 index files in index/)
[ ] ollama pull llama3.1:8b done
[ ] ollama serve is running in a separate terminal
[ ] python run_pipeline.py --dry-run works
[ ] python run_pipeline.py --timestep 38 --max-transactions 3 works end-to-end
```
