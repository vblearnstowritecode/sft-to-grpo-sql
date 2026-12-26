# Cold-Start SFT → GRPO on Text-to-SQL

## For Humans

A 3-stage race comparing **Pure GRPO**, **Cold-Start SFT**, and **SFT → GRPO** on raw **`Qwen2.5-1.5B` Base**, graded live by executing generated SQL inside **`sqlite3`**.

### The Idea

Pure RL struggles when a raw base model rarely hits the right format on its own. A tiny dose of supervised examples (Cold-Start SFT) teaches the format fast—before RL refines reasoning.

![The Cold-Start Problem in RL](cold_start_problem.png)

### Headline Results (Tesla T4 · 60 Unseen Spider + WikiSQL Schemas)

| Stage | Time | Format (`<sql>`) | Valid SQLite | Exact SQL | Avg Reward |
|---|---:|---:|---:|---:|---:|
| **Raw Base** (`Qwen2.5-1.5B`) | — | 71.7% | 71.7% | 58.3% | 0.94 / 1.50 |
| **Run A: Pure GRPO** (`360` rollouts) | 530s | **100.0%** | **100.0%** | 75.0% | 1.25 / 1.50 |
| **Run B: Cold-Start SFT** (`120` rows) | **95s** | **100.0%** | 98.3% | **78.3%** | **1.28 / 1.50** |
| **Run C: SFT → GRPO** (`360` rollouts) | 357s | **100.0%** | 98.3% | 70.0% | 1.20 / 1.50 |

![SFT vs GRPO on Text-to-SQL](sft_vs_grpo_sql.png)

- **Cold-Start SFT is 5.6× faster:** `120` examples in `95s` hit `78.3%` exact SQL, beating `530s` of Pure GRPO (`75.0%`).
- **Anchor KL to SFT, not raw Base:** In Run C, `disable_adapter()` anchored KL to the `58.3%` Base weights, pulling SFT backward (`78.3% → 70.0%`). Always `merge_and_unload()` SFT before starting GRPO.
- **Inspect real outputs:** On Unseen Test #1, our models wrote the right SQL while WikiSQL's gold label had a human error (`COUNT` instead of column select).

## For Agents

Want to run the live-SQLite Judge unit tests or reproduce the 3-stage T4 experiment?

👉 Read **[AGENT_REPLICATE.md](./AGENT_REPLICATE.md)**
