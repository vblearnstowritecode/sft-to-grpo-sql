"""
Day 9: Cold-Start SFT -> GRPO on Real Text-to-SQL (Spider + WikiSQL, Live SQLite Judge)

Model: Qwen/Qwen2.5-1.5B (raw Base model — ZERO SFT, ungated on HF)
Benchmark: b-mc2/sql-create-context (78,577 real Spider + WikiSQL rows with CREATE TABLE schemas)

3-Stage Race on the EXACT same 60 UNSEEN database schemas (zero overlap):
  - Baseline:  Untouched Qwen2.5-1.5B Base
  - Run A:     Pure GRPO Alone (20 steps x 32 rollouts) -> tests the Cold-Start Dead Zone
  - Run B:     Cold-Start SFT Only (120 worked SQL examples, -100 prompt mask)
  - Run C:     Cold-Start SFT -> GRPO (25 steps x 32 rollouts, live sqlite3 Judge)

Saves a white-background 2-panel chart: sft_vs_grpo_sql.png
"""

import copy
import math
import random
import re
import sqlite3
import subprocess
import sys
import time


def ensure_packages():
    for pkg in ("torch", "transformers", "peft", "datasets", "accelerate", "matplotlib"):
        try:
            __import__(pkg)
        except ImportError:
            print(f"Installing {pkg}...")
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])


ensure_packages()

import torch
import torch.nn.functional as F
from datasets import load_dataset
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer


# =============================================================================
# 1. Prompt Template & Live SQLite Execution Judge (0 GB VRAM)
# =============================================================================

PROMPT_TEMPLATE = (
    "Write a valid SQLite query for the schema below. "
    "Wrap ONLY the SQL query inside <sql>...</sql> tags.\n\n"
    "Schema: {schema}\n"
    "Question: {question}\n"
    "Answer:"
)


def normalize_sql(sql):
    """Canonicalize harmless formatting differences (case, spacing, quotes, semicolon)."""
    s = sql.strip().rstrip(";").strip()
    s = re.sub(r"\s+", " ", s)
    s = s.replace('"', "'")
    # Normalize spaces around common operators and punctuation
    s = re.sub(r"\s*([(),=<>!]+)\s*", r" \1 ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s.lower()


def executes_in_sqlite(schema, query):
    """Create the real schema in an in-memory SQLite DB and run the query."""
    try:
        conn = sqlite3.connect(":memory:")
        cur = conn.cursor()
        cur.executescript(schema)
        cur.execute(query)
        cur.fetchall()
        conn.close()
        return True
    except Exception:
        return False


def grade_sql_completion(completion_text, schema, gold_sql):
    """
    Live SQLite Verifiable Judge (max reward = 1.50):
      - +0.25 if clean <sql>...</sql> tags are present
      - +0.25 if the extracted SQL executes cleanly in real sqlite3 against the schema
      - +1.00 if valid SQL also matches the normalized gold SQL
    """
    match = re.search(r"<sql>(.*?)</sql>", completion_text, re.DOTALL | re.IGNORECASE)
    if not match:
        return 0.0, False, False, False, ""

    pred_sql = match.group(1).strip()
    if not pred_sql:
        return 0.0, False, False, False, ""

    fmt_ok = True
    exec_ok = executes_in_sqlite(schema, pred_sql)
    exact_ok = exec_ok and (normalize_sql(pred_sql) == normalize_sql(gold_sql))

    reward = 0.25 + (0.25 if exec_ok else 0.0) + (1.0 if exact_ok else 0.0)
    return reward, fmt_ok, exec_ok, exact_ok, pred_sql


def compute_group_advantages(rewards, group_size):
    """GRPO group normalization: (score - group_mean) / (group_std + 1e-8)."""
    advantages = []
    tied_groups = 0
    for i in range(0, len(rewards), group_size):
        group = rewards[i : i + group_size]
        mean = sum(group) / len(group)
        var = sum((r - mean) ** 2 for r in group) / len(group)
        std = math.sqrt(var)
        if std < 1e-6:
            tied_groups += 1
            advantages.extend([0.0] * len(group))
        else:
            advantages.extend([(r - mean) / (std + 1e-8) for r in group])
    return advantages, tied_groups


# =============================================================================
# 2. Load Spider + WikiSQL Benchmark with Strict Schema-Disjoint Splits
# =============================================================================

def load_sql_splits(n_sft=120, n_grpo=1500, n_test=60, seed=42):
    print("Loading b-mc2/sql-create-context (Spider + WikiSQL)...")
    ds = load_dataset("b-mc2/sql-create-context", split="train")
    rows = list(ds)
    rng = random.Random(seed)
    rng.shuffle(rows)

    # Keep only rows whose schema + gold SQL execute cleanly in real sqlite3
    # and enforce 1 unique schema per row across splits (zero schema leakage!)
    by_schema = {}
    target_unique = n_sft + n_grpo + n_test
    for r in rows:
        schema = r["context"].strip()
        question = r["question"].strip()
        gold = r["answer"].strip()
        if schema in by_schema or len(schema) > 450 or len(gold) > 200:
            continue
        if executes_in_sqlite(schema, gold):
            by_schema[schema] = {"schema": schema, "question": question, "gold": gold}
            if len(by_schema) >= target_unique:
                break

    items = list(by_schema.values())
    sft_items = items[:n_sft]
    test_items = items[n_sft : n_sft + n_test]
    grpo_items = items[n_sft + n_test : n_sft + n_test + n_grpo]
    print(
        f"Verified {len(items)} unique-schema SQLite databases -> "
        f"SFT: {len(sft_items)} | GRPO: {len(grpo_items)} | Unseen Test: {len(test_items)}"
    )
    return sft_items, grpo_items, test_items


# =============================================================================
# 3. Batched Evaluation on 60 Unseen Schemas (temp=0.0)
# =============================================================================

@torch.no_grad()
def evaluate_sql(model, tokenizer, test_items, batch_size=30, max_new_tokens=110):
    model.eval()
    device = next(model.parameters()).device
    fmt_hits = exec_hits = exact_hits = 0
    total_reward = 0.0
    samples = []

    for start in range(0, len(test_items), batch_size):
        chunk = test_items[start : start + batch_size]
        prompts = [PROMPT_TEMPLATE.format(schema=x["schema"], question=x["question"]) for x in chunk]
        enc = tokenizer(prompts, return_tensors="pt", padding=True).to(device)
        prompt_len = enc["input_ids"].shape[1]

        out = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            stop_strings=["</sql>", "\nSchema:", "\nQuestion:"],
            tokenizer=tokenizer,
        )

        for j, item in enumerate(chunk):
            text = tokenizer.decode(out[j, prompt_len:], skip_special_tokens=True)
            reward, fmt_ok, exec_ok, exact_ok, pred_sql = grade_sql_completion(
                text, item["schema"], item["gold"]
            )
            total_reward += reward
            fmt_hits += int(fmt_ok)
            exec_hits += int(exec_ok)
            exact_hits += int(exact_ok)
            samples.append(
                {
                    "schema": item["schema"],
                    "question": item["question"],
                    "gold": item["gold"],
                    "raw": text.strip(),
                    "pred_sql": pred_sql,
                    "reward": reward,
                    "exec_ok": exec_ok,
                    "exact_ok": exact_ok,
                }
            )

    n = len(test_items)
    model.train()
    return {
        "avg_reward": total_reward / n,
        "format_pct": 100.0 * fmt_hits / n,
        "exec_pct": 100.0 * exec_hits / n,
        "exact_pct": 100.0 * exact_hits / n,
        "samples": samples,
    }


# =============================================================================
# 4. Cold-Start SFT (Cross-Entropy ONLY on Answer Tokens, -100 Prompt Mask)
# =============================================================================

def run_cold_start_sft(model, tokenizer, sft_items, epochs=2, batch_size=8, lr=2e-4):
    print("\n" + "=" * 72)
    print(f"RUN B: COLD-START SFT ({len(sft_items)} worked examples x {epochs} epochs, -100 prompt mask)")
    print("=" * 72)
    device = next(model.parameters()).device
    model.train()
    model.config.use_cache = False

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    t0 = time.time()

    # Pre-tokenize prompt + target with -100 on all prompt tokens
    encoded = []
    for item in sft_items:
        prompt = PROMPT_TEMPLATE.format(schema=item["schema"], question=item["question"])
        target = f" <sql>{item['gold']}</sql>{tokenizer.eos_token}"
        p_ids = tokenizer.encode(prompt, add_special_tokens=False)
        t_ids = tokenizer.encode(target, add_special_tokens=False)
        input_ids = p_ids + t_ids
        labels = ([-100] * len(p_ids)) + t_ids
        encoded.append((input_ids, labels))

    for ep in range(epochs):
        random.shuffle(encoded)
        losses = []
        for start in range(0, len(encoded), batch_size):
            batch = encoded[start : start + batch_size]
            max_len = max(len(x[0]) for x in batch)
            inp = torch.full((len(batch), max_len), tokenizer.pad_token_id, dtype=torch.long, device=device)
            lbl = torch.full((len(batch), max_len), -100, dtype=torch.long, device=device)
            attn = torch.zeros((len(batch), max_len), dtype=torch.long, device=device)
            for i, (ids, l_ids) in enumerate(batch):
                inp[i, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)
                lbl[i, : len(l_ids)] = torch.tensor(l_ids, dtype=torch.long, device=device)
                attn[i, : len(ids)] = 1

            optimizer.zero_grad(set_to_none=True)
            loss = model(input_ids=inp, attention_mask=attn, labels=lbl).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(loss.item())

        print(f"  SFT Epoch {ep + 1}/{epochs} | avg Cross-Entropy loss: {sum(losses)/len(losses):.3f}")

    model.config.use_cache = True
    print(f"Finished Cold-Start SFT in {time.time() - t0:.1f}s")


# =============================================================================
# 5. Pure GRPO Loop (Used for BOTH Run A: Pure RL and Run C: SFT -> GRPO)
# =============================================================================

def get_completion_logprobs(model, input_ids, attention_mask, prompt_len, requires_grad=True):
    ctx = torch.enable_grad() if requires_grad else torch.no_grad()
    with ctx:
        logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
        comp_logits = logits[:, prompt_len - 1 : -1, :]
        comp_targets = input_ids[:, prompt_len:]
        log_probs = F.log_softmax(comp_logits.float(), dim=-1)
        return log_probs.gather(dim=-1, index=comp_targets.unsqueeze(-1)).squeeze(-1)


def run_grpo(
    name,
    model,
    tokenizer,
    grpo_items,
    steps=15,
    prompts_per_step=4,
    group_size=6,
    max_new_tokens=96,
    microbatch=4,
    lr=2e-5,
    kl_coef=0.01,
    clip_eps=0.2,
):
    print("\n" + "=" * 72)
    print(f"{name} ({steps} steps x {prompts_per_step} prompts x {group_size} tries = {steps * prompts_per_step * group_size} rollouts)")
    print("=" * 72)

    device = next(model.parameters()).device
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    history = {"steps": [], "rewards": [], "exec_pct": [], "exact_pct": [], "tied_groups": []}

    t0 = time.time()
    for step in range(steps):
        batch_items = grpo_items[(step * prompts_per_step) % (len(grpo_items) - prompts_per_step) :][:prompts_per_step]
        prompts, schemas, golds = [], [], []
        for item in batch_items:
            p = PROMPT_TEMPLATE.format(schema=item["schema"], question=item["question"])
            prompts.extend([p] * group_size)
            schemas.extend([item["schema"]] * group_size)
            golds.extend([item["gold"]] * group_size)

        enc = tokenizer(prompts, return_tensors="pt", padding=True).to(device)
        prompt_len = enc["input_ids"].shape[1]

        model.eval()
        with torch.no_grad():
            seq_ids = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=0.9,
                top_p=0.95,
                pad_token_id=tokenizer.pad_token_id,
                stop_strings=["</sql>", "\nSchema:", "\nQuestion:"],
                tokenizer=tokenizer,
            )

        comp_ids = seq_ids[:, prompt_len:]
        comp_mask = (comp_ids != tokenizer.pad_token_id).float()
        full_attn = torch.cat([enc["attention_mask"], comp_mask.long()], dim=1)

        rewards, execs, exacts = [], [], []
        for j in range(len(prompts)):
            text = tokenizer.decode(comp_ids[j], skip_special_tokens=True)
            r, _, exec_ok, exact_ok, _ = grade_sql_completion(text, schemas[j], golds[j])
            rewards.append(r)
            execs.append(int(exec_ok))
            exacts.append(int(exact_ok))

        advantages, tied_groups = compute_group_advantages(rewards, group_size)
        adv_tensor = torch.tensor(advantages, dtype=torch.float32, device=device)

        if tied_groups < prompts_per_step:
            old_logps, ref_logps = [], []
            with torch.no_grad():
                for mb in range(0, len(prompts), microbatch):
                    sl = slice(mb, mb + microbatch)
                    old_logps.append(get_completion_logprobs(model, seq_ids[sl], full_attn[sl], prompt_len, False))
                with model.disable_adapter():
                    for mb in range(0, len(prompts), microbatch):
                        sl = slice(mb, mb + microbatch)
                        ref_logps.append(get_completion_logprobs(model, seq_ids[sl], full_attn[sl], prompt_len, False))
            old_logp_all = torch.cat(old_logps, dim=0)
            ref_logp_all = torch.cat(ref_logps, dim=0)

            model.train()
            model.config.use_cache = False
            for _ in range(2):
                optimizer.zero_grad(set_to_none=True)
                num_mb = len(prompts) // microbatch
                for mb in range(0, len(prompts), microbatch):
                    sl = slice(mb, mb + microbatch)
                    new_logp = get_completion_logprobs(model, seq_ids[sl], full_attn[sl], prompt_len, True)
                    old_lp = old_logp_all[sl]
                    ref_lp = ref_logp_all[sl]
                    mask = comp_mask[sl]
                    adv = adv_tensor[sl].unsqueeze(1)

                    ratio = torch.exp(new_logp - old_lp)
                    surr1 = ratio * adv
                    surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv
                    policy_loss = -torch.min(surr1, surr2)

                    log_r = ref_lp - new_logp
                    kl_tok = torch.exp(log_r) - log_r - 1.0

                    tok_count = mask.sum().clamp(min=1.0)
                    loss = ((policy_loss + kl_coef * kl_tok) * mask).sum() / tok_count
                    (loss / num_mb).backward()

                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            model.config.use_cache = True

        avg_r = sum(rewards) / len(rewards)
        exec_p = 100.0 * sum(execs) / len(execs)
        exact_p = 100.0 * sum(exacts) / len(exacts)
        history["steps"].append(step + 1)
        history["rewards"].append(avg_r)
        history["exec_pct"].append(exec_p)
        history["exact_pct"].append(exact_p)
        history["tied_groups"].append(tied_groups)

        if (step + 1) % 5 == 0 or step == 0:
            print(
                f"  Step {step + 1:2d}/{steps} | reward: {avg_r:.2f}/1.50 | "
                f"valid SQLite: {exec_p:5.1f}% | exact SQL: {exact_p:5.1f}% | tied: {tied_groups}/{prompts_per_step}"
            )

    print(f"Finished {name} in {time.time() - t0:.1f}s")
    return history


# =============================================================================
# 6. Plot White-Background 2-Panel Comparison Chart
# =============================================================================

def plot_results(evals, pure_hist, sft_grpo_hist, out_path="sft_vs_grpo_sql.png"):
    import matplotlib.pyplot as plt
    import numpy as np

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8), facecolor="white")

    # Left: 4-Stage Unseen Test Scoreboard
    labels = ["Raw Base\n(Untrained)", "Run A:\nPure GRPO", "Run B:\nCold-Start SFT", "Run C:\nSFT -> GRPO"]
    exec_vals = [evals[k]["exec_pct"] for k in ("base", "pure_grpo", "sft", "sft_grpo")]
    exact_vals = [evals[k]["exact_pct"] for k in ("base", "pure_grpo", "sft", "sft_grpo")]

    x = np.arange(len(labels))
    w = 0.35
    ax1.set_facecolor("white")
    b1 = ax1.bar(x - w / 2, exec_vals, w, color="#93c5fd", label="Valid SQLite Exec %")
    b2 = ax1.bar(x + w / 2, exact_vals, w, color="#0f766e", label="Exact SQL Match %")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.0f}%", ha="center", va="bottom", fontsize=9, fontweight="bold")

    ax1.set_title("60 Unseen Spider/WikiSQL Schemas (temp=0.0)", fontsize=11.5, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=9)
    ax1.set_ylabel("Accuracy (%)")
    ax1.set_ylim(0, 110)
    ax1.grid(True, axis="y", alpha=0.25)
    ax1.legend(fontsize=9, loc="upper left")

    # Right: GRPO Rollout Reward (Pure RL vs SFT -> GRPO)
    ax2.set_facecolor("white")
    ax2.plot(pure_hist["steps"], pure_hist["rewards"], color="#dc2626", linewidth=2.2, linestyle="--", label="Run A: Pure GRPO Alone (Cold Start)")
    ax2.plot(sft_grpo_hist["steps"], sft_grpo_hist["rewards"], color="#0f766e", linewidth=2.4, label="Run C: SFT -> GRPO (Unlocked!)")
    ax2.set_title("Live SQLite Reward During GRPO Training", fontsize=11.5, fontweight="bold")
    ax2.set_xlabel("GRPO Step (24 rollouts/step)")
    ax2.set_ylabel("Avg Reward (max 1.50)")
    ax2.set_ylim(-0.05, 1.60)
    ax2.grid(True, alpha=0.25)
    ax2.legend(fontsize=9, loc="lower right")

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, facecolor="white")
    print(f"Saved chart -> {out_path}")


# =============================================================================
# 7. Main 3-Stage Experiment
# =============================================================================

def make_fresh_lora(base_model):
    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        bias="none",
        task_type="CAUSAL_LM",
    )
    return get_peft_model(base_model, lora_cfg)


def main():
    torch.manual_seed(42)
    random.seed(42)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | GPU: {torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'}")

    sft_items, grpo_items, test_items = load_sql_splits(n_sft=120, n_grpo=1500, n_test=60)

    model_id = "Qwen/Qwen2.5-1.5B"
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    load_dtype = torch.bfloat16 if use_bf16 else torch.float16
    print(f"\nLoading raw Base model: {model_id} (ZERO SFT, {load_dtype})...")
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    evals = {}

    # --- Stage 0: Untouched Base Baseline ---
    base_raw = AutoModelForCausalLM.from_pretrained(model_id, dtype=load_dtype, device_map="auto")
    model_a = make_fresh_lora(base_raw)
    evals["base"] = evaluate_sql(model_a, tokenizer, test_items)
    print(
        f"\n[BASELINE  ] Format: {evals['base']['format_pct']:5.1f}% | "
        f"Valid SQLite: {evals['base']['exec_pct']:5.1f}% | "
        f"Exact Match: {evals['base']['exact_pct']:5.1f}% | Reward: {evals['base']['avg_reward']:.2f}/1.50"
    )

    # --- Run A: Pure GRPO Alone (Cold Start) ---
    pure_hist = run_grpo("RUN A: PURE GRPO ALONE (Cold Start)", model_a, tokenizer, grpo_items, steps=15)
    evals["pure_grpo"] = evaluate_sql(model_a, tokenizer, test_items)
    print(
        f"[PURE GRPO ] Format: {evals['pure_grpo']['format_pct']:5.1f}% | "
        f"Valid SQLite: {evals['pure_grpo']['exec_pct']:5.1f}% | "
        f"Exact Match: {evals['pure_grpo']['exact_pct']:5.1f}% | Reward: {evals['pure_grpo']['avg_reward']:.2f}/1.50"
    )

    # Clean up Run A LoRA and reload clean base for Run B -> Run C
    del model_a, base_raw
    torch.cuda.empty_cache()

    base_raw_2 = AutoModelForCausalLM.from_pretrained(model_id, dtype=load_dtype, device_map="auto")
    model_bc = make_fresh_lora(base_raw_2)

    # --- Run B: Cold-Start SFT Only ---
    run_cold_start_sft(model_bc, tokenizer, sft_items, epochs=2, batch_size=8, lr=2e-4)
    evals["sft"] = evaluate_sql(model_bc, tokenizer, test_items)
    print(
        f"[SFT ONLY  ] Format: {evals['sft']['format_pct']:5.1f}% | "
        f"Valid SQLite: {evals['sft']['exec_pct']:5.1f}% | "
        f"Exact Match: {evals['sft']['exact_pct']:5.1f}% | Reward: {evals['sft']['avg_reward']:.2f}/1.50"
    )

    # --- Run C: Cold-Start SFT -> GRPO ---
    sft_grpo_hist = run_grpo("RUN C: COLD-START SFT -> GRPO", model_bc, tokenizer, grpo_items, steps=15)
    evals["sft_grpo"] = evaluate_sql(model_bc, tokenizer, test_items)
    print(
        f"[SFT->GRPO ] Format: {evals['sft_grpo']['format_pct']:5.1f}% | "
        f"Valid SQLite: {evals['sft_grpo']['exec_pct']:5.1f}% | "
        f"Exact Match: {evals['sft_grpo']['exact_pct']:5.1f}% | Reward: {evals['sft_grpo']['avg_reward']:.2f}/1.50"
    )

    # Print 4 real unseen test examples where SFT -> GRPO shines
    flips = [
        i
        for i in range(len(test_items))
        if (not evals["sft"]["samples"][i]["exact_ok"]) and evals["sft_grpo"]["samples"][i]["exact_ok"]
    ]
    print("\n" + "=" * 72)
    print(f"REAL UNSEEN SPIDER/WIKISQL EXAMPLES (GRPO flipped SFT mistakes: {len(flips)}/{len(test_items)})")
    print("=" * 72)
    show = flips[:3] + [i for i in range(len(test_items)) if i not in flips[:3]][:1]
    for idx in show[:4]:
        b = evals["base"]["samples"][idx]
        p = evals["pure_grpo"]["samples"][idx]
        s = evals["sft"]["samples"][idx]
        g = evals["sft_grpo"]["samples"][idx]
        print(f"\n--- Unseen Test #{idx + 1} ---")
        print(f"Schema:   {b['schema']}")
        print(f"Question: {b['question']}")
        print(f"Gold SQL: {b['gold']}")
        print(f"  [Base     | r={b['reward']:.2f}]: {b['raw'][:140].replace(chr(10), ' ')}")
        print(f"  [Pure RL  | r={p['reward']:.2f}]: {p['raw'][:140].replace(chr(10), ' ')}")
        print(f"  [SFT Only | r={s['reward']:.2f}]: {s['pred_sql'] or s['raw'][:140]}")
        print(f"  [SFT+GRPO | r={g['reward']:.2f}]: {g['pred_sql'] or g['raw'][:140]}")

    plot_results(evals, pure_hist, sft_grpo_hist)


if __name__ == "__main__":
    main()
