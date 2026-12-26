# Agent Replication Guide: `sft-to-grpo-sql`

Exact steps to verify the live SQLite execution Judge locally and reproduce the 3-stage `Qwen2.5-1.5B` Text-to-SQL experiment.

## Prerequisites & Hardware

- **Local unit tests:** Python 3.10+, CPU only (uses standard-library `sqlite3`).
- **Full GPU race:** 1× NVIDIA Tesla T4 (16 GB VRAM) or better (Colab T4 / L4 / A100). Total runtime on T4: ~16 minutes (`0.34` Colab compute units).
- **Model & Dataset (ungated):** `Qwen/Qwen2.5-1.5B` (raw Base, zero SFT) and `b-mc2/sql-create-context` (Spider + WikiSQL schemas; strictly disjoint splits: `120` SFT rows, `1,500` GRPO rows, `60` unseen test schemas).

## Environment Setup

```bash
pip install -q torch transformers peft datasets accelerate matplotlib
```

(`train_sft_grpo_sql.py` also auto-installs missing packages on startup.)

## Local Verification (CPU)

Run all 5 live-SQLite Judge unit tests (tag parsing, SQL execution, reward scoring):

```bash
python test_sql_judge.py
```

## Full GPU Experiment

Run Baseline, Run A (Pure GRPO), Run B (Cold-Start SFT with `-100` prompt masking), and Run C (SFT → GRPO), then regenerate `sft_vs_grpo_sql.png`:

```bash
python train_sft_grpo_sql.py
```

> **Implementation note:** Run C intentionally demonstrates the KL-anchor pitfall (`model.disable_adapter()` reverts to raw Base instead of SFT). To fix it in production, call `model = model.merge_and_unload()` after SFT before attaching a fresh LoRA adapter for GRPO.

## Key File Map

- `test_sql_judge.py` — 5 CPU unit tests for the `sqlite3` execution Judge.
- `train_sft_grpo_sql.py` — Self-contained 3-stage training, evaluation (`temp=0.0`), and chart script.
- `cold_start_problem.png`, `sft_vs_grpo_sql.png` — Diagrams and T4 results chart used in `README.md`.
