# Cold-Start SFT → GRPO on Real Text-to-SQL (Spider + WikiSQL, Live SQLite Judge)

A hands-on 3-stage experiment comparing **Pure GRPO**, **Cold-Start SFT**, and **SFT → GRPO** on **`Qwen/Qwen2.5-1.5B` (raw Base model, zero SFT)** across **60 unseen Spider + WikiSQL database schemas** (`b-mc2/sql-create-context`), graded live by executing every generated query inside real **`sqlite3`**.

Run on a single Google Colab **Tesla T4 (16 GB)** (`0.34` compute units total).

---

## Why Cold-Start SFT Matters

![The Cold-Start Problem in RL](cold_start_problem.png)

---

## Live T4 Results (`60` Unseen Database Schemas, `temp=0.0`)

Every schema in the test set is strictly disjoint from SFT (`120` rows) and GRPO (`1,500` rows).

| Stage | Time | Format (`<sql>`) | Valid SQLite | Exact SQL | Avg Reward |
|---|---:|---:|---:|---:|---:|
| **Raw Base** (`Qwen2.5-1.5B`) | — | `71.7%` | `71.7%` | `58.3%` | `0.94 / 1.50` |
| **Run A: Pure GRPO Alone** (`360` rollouts) | `530s` | **`100.0%`** | **`100.0%`** | `75.0%` | `1.25 / 1.50` |
| **Run B: Cold-Start SFT** (`120` rows, `-100` mask) | **`95s`** | **`100.0%`** | `98.3%` | **`78.3%`** | **`1.28 / 1.50`** |
| **Run C: SFT → GRPO** (`360` rollouts) | `357s` | **`100.0%`** | `98.3%` | `70.0%` | `1.20 / 1.50` |

![SFT vs GRPO on Text-to-SQL](sft_vs_grpo_sql.png)

---

## Three Real-World ML & PM Lessons Caught Live

1. **Cold-Start SFT is a 5.6× speed win:** Just `120` worked examples in **`95 seconds`** hit **`78.3%`** exact SQL — beating `530 seconds` of Pure GRPO (`75.0%`).
2. **Always anchor GRPO's KL leash to the SFT checkpoint (not raw Base!):** In Run C, calling `model.disable_adapter()` anchored the KL penalty to the **untouched `58.3%` Base model** instead of the **`78.3%` SFT weights**, literally pulling SFT *backward* (`78.3% → 70.0%`). In production, always merge SFT weights first (`merge_and_unload()`) before attaching a fresh GRPO LoRA adapter.
3. **Always read real benchmark outputs:** On Unseen Test #1 (*"What year was the team with the nickname pride established?"*), our models wrote the right query (`SELECT established FROM ...`), while WikiSQL's own gold label had a human error (`SELECT COUNT(established) ...`). On Test #7, GRPO fixed SFT's `AVG(crowd)` mistake to the right `SUM(crowd)`.

---

## Try It

Run all 5 live-SQLite Judge unit tests locally on CPU:

```bash
python test_sql_judge.py
```

Run the full 3-stage race on a GPU (Colab T4 / L4 / A100):

```bash
python train_sft_grpo_sql.py
```
