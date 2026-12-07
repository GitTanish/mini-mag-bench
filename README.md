# mini-mag-bench

A controlled, iso-token benchmark comparing **Naive RAG** against **Memory-Augmented Generation (MAG)** on long-horizon multi-session conversations ([LoCoMo](https://github.com/snap-research/locomo)).

Built as a transparent, reproducible stepping stone toward multi-graph memory architectures like **MAGMA**—without hiding behind black-box agent frameworks.

---

## Why This Exists

Most memory demos compare a complex agent against a weak baseline without controlling for prompt length or isolating *why* answers fail. `mini-mag-bench` enforces four guardrails:

1. **Iso-Token Context Budget:** Every system is strictly capped at **1,000 retrieved tokens** (`tiktoken`), measuring information density per token rather than context stuffing.
2. **Lower & Upper Bounds:** Every run includes a **Blind** baseline (zero memory) and an **Oracle** ceiling (gold evidence turns injected directly) to validate the eval harness.
3. **Ablation Ladder:** Systems are evaluated incrementally so each architectural gain is isolated:
   - `0_blind` — Empty context (parametric guessing floor)
   - `1_naive_rag` — Raw dialogue turns + dense vector retrieval (Qdrant local)
   - `2_atomic_mag` — Distilled, timestamped atomic facts (`append-only`)
   - `3_evolving_mag` — Atomic facts + `ADD`/`UPDATE` conflict resolution + `temporal`/`entity` edges (NetworkX)
   - `4_oracle` — Ground-truth LoCoMo evidence turns (generator ceiling)
4. **Deterministic Error Attribution:** Every `MemoryNode` tracks its `source_turn_ids` back to raw LoCoMo `dia_id`s, enabling exact `Recall@K` and 3-bucket failure attribution (**Write Failure** vs. **Retrieval Failure** vs. **Generation Failure**), plus **McNemar's test** ($p$-value) on paired outcomes.

---

## Quickstart

### 1. Install dependencies

```bash
uv venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
uv pip install -r requirements.txt
```

### 2. Download LoCoMo

Place `locomo10.json` from [snap-research/locomo](https://github.com/snap-research/locomo) into `data/locomo10.json`.

### 3. Set a provider API key

`config.py` has a `PROVIDER` switch — `sarvam` (default), `groq`, or `nim`. Each uses the OpenAI-compatible client and reads its own key from `.env`:

```bash
# .env
SARVAM_API_KEY="your-key-here"   # or GROQ_API_KEY / NIM_API_KEY
GROQ_API_KEY="your-key-here"     # only needed when JUDGE_PROVIDER="groq"
```

Change `PROVIDER` to switch the generator. `JUDGE_PROVIDER` can point the judge at a different provider/model; set it equal to `PROVIDER` to use one.

### 4. Run the benchmark & analysis

```bash
# Run all systems and log raw traces to runs.sqlite
python run_eval.py

# Compute Recall@K, 3-bucket error attribution, McNemar p-value, and export charts
python analyze.py
```

## Results (2 LoCoMo Conversations, 1,000-Token Cap)

Placeholder — populate after running `analyze.py`:

| System | Overall Acc | Single-Hop | Temporal | Multi-Hop | Adversarial | Evidence Recall@K | Avg Tokens | P50 Latency |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `0_blind` | — | — | — | — | — | — | 0 | — |
| `1_naive_rag` | — | — | — | — | — | — | — | — |
| `2_atomic_mag` | — | — | — | — | — | — | — | — |
| `3_evolving_mag` | — | — | — | — | — | — | — | — |
| `4_oracle` | — | — | — | — | — | — | 100% | — |

Statistical significance (`3_evolving_mag` vs. `1_naive_rag`, McNemar's test): $p$ = TBD

## Roadmap

- [x] Evaluation spine (`config.py`, `trace_db.py`, `run_eval.py`) with Blind/Oracle bounds
- [ ] Memory rungs (`systems.py`) using Qdrant (local) + NetworkX
- [ ] Analysis & chart exporter (`analyze.py`)
- [ ] Interactive frontend for inspecting `runs.sqlite` traces and the evolving memory graph
