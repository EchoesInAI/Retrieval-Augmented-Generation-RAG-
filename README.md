# Building RAG — A Hands-On Notebook

A runnable, build-it-from-scratch demo of Retrieval-Augmented Generation (RAG), centered on a single running example: a **customer support chatbot** that answers questions from a company's own documentation.

Every concept is **demonstrated in code** rather than just described — you watch a bot hallucinate, then fix it; you see the same document chunked three ways; you score dense vs. sparse vs. hybrid retrieval live; you build query rewriting, decomposition, and re-ranking using the Claude API.

## What the notebook covers

| Section | Concept | What the code shows |
|---------|---------|---------------------|
| §1–2 | What RAG is + the pipeline | A bot hallucinating, then answering correctly once retrieval is added |
| §3 | Chunking | The same document cut 3 ways (fixed / paragraph / semantic), side by side, plus a retrieval comparison showing how a bad cut breaks search |
| §4 | Retrieval | Dense vs. sparse (BM25) vs. hybrid, scored on three test queries — natural-language, exact-code, and mixed |
| §5 | Query optimization | Rewriting, decomposition, and re-ranking — all real Claude calls |
| §6 | RAG vs. fine-tuning vs. prompting | A rule-based decision helper that turns the decision matrix into a function |
| §7–8 | Maturity levels & debugging | A naive vs. advanced pipeline on the same tricky query, plus a `diagnose()` function for the "did we retrieve the right chunk?" debugging fork |

## The stack

Two dependencies and one API key — everything runs inside the notebook.

- **`sentence-transformers`** — local, real embeddings (`all-MiniLM-L6-v2`) so semantic search genuinely works. No embedding API needed.
- **`anthropic`** — the Claude API, used for the generation, rewriting, decomposition, and re-ranking steps.
- **`numpy`** — vector math for cosine similarity and BM25 scoring.

The first dependency pulls in PyTorch (a few hundred MB), so the initial install takes a minute. After that, embeddings are local and free.

## Prerequisites

- Python 3.9 or newer
- Jupyter (`pip install jupyterlab` or `pip install notebook`)
- A Claude API key — get one at https://console.anthropic.com

## Setup

**1. Install Jupyter** (if you don't already have it):

```bash
pip install jupyterlab
```

**2. Set your Claude API key** as an environment variable. This is the recommended approach so the key never lives inside the notebook file:

```bash
# macOS / Linux
export ANTHROPIC_API_KEY="sk-ant-..."

# Windows (PowerShell)
$env:ANTHROPIC_API_KEY="sk-ant-..."
```

> Prefer not to set an env var? The notebook has a commented line in the API-key cell where you can paste the key directly for a quick test. If you do that, avoid committing the notebook afterwards.

**3. Launch Jupyter and open the notebook:**

```bash
jupyter lab RAG.ipynb
```

**4. Run the cells top to bottom.** The first code cell installs `anthropic`, `sentence-transformers`, and `numpy` for you, so you don't need a separate install step.

## How to run it

Run the cells in order — each section builds on the ones before it. A few cells are designed for you to **edit and re-run** to build intuition:

- In §3, change `size=120` in `chunk_fixed(...)` to `40` or `400` and re-run to feel the chunk-size tradeoff.
- In §4, edit the query strings passed to `compare_retrievers(...)` to see how dense, sparse, and hybrid each respond to different kinds of questions.
- In §5, change the `compound` question in the decomposition cell to see how Claude splits different multi-part questions.
- Throughout, swap the Claude model (see below) to compare answer quality.

> **Important:** when you edit a function in §4 (e.g. the tokenizer or BM25), you must re-run that cell *before* the comparison cells. The BM25 index variables (`DOC_TOKENS`, `DF`, `AVG_LEN`) are built at cell-run time, so they keep their old values until the cell is re-executed. If outputs ever look unchanged after an edit, **Kernel → Restart Kernel and Run All Cells**.

## Configuration

All the knobs live in one cell near the top of the notebook:

```python
CLAUDE_MODEL = "claude-sonnet-4-6"   # the default — fast and cheap
EMBED_MODEL  = "all-MiniLM-L6-v2"    # local, semantic embeddings
TOP_K        = 3                     # how many chunks to retrieve
```

To change the Claude model, edit the single `CLAUDE_MODEL` line:

| Model ID | When to use |
|----------|-------------|
| `claude-sonnet-4-6` | **Default.** Fast, cheap, great for this demo. |
| `claude-opus-4-7` | Most capable — use for the best answers. |
| `claude-haiku-4-5-20251001` | Cheapest / fastest for high-volume runs. |

> Model IDs change over time. Check the current list at https://docs.claude.com/en/docs/about-claude/models/overview.

## What you'll see in the output

A quick guide to reading the more interesting cells, so you know what "working correctly" looks like.

**§1–2 — Retrieval before/after.** The first answer (no retrieval) will sound confident but invent details about Acme's product. The second answer (with retrieval) will quote the actual `api-keys` doc and cite it in square brackets. Same model, same question — the difference is the retrieved context.

**§3 — Chunking comparison.** The fixed-size output cuts the 5-step API key procedure mid-sequence (you'll see one chunk starting at "Step 3" with no context for steps 1–2). The paragraph output keeps the whole procedure intact. The retrieval comparison cell then shows how the paragraph cut returns the complete procedure for a "what are the exact steps?" query, while fixed-size returns a fragment.

**§4 — `compare_retrievers` output.** A table with one row per doc and three score columns:
- `dense` — how semantically similar the doc is to the query (0.00 to 1.00)
- `sparse` — how many of the query's literal words appear in the doc (BM25)
- `hybrid` — average of the two

Rows are sorted by hybrid score, and the top one is the "winner." For Query 1 (natural language) dense does the heavy lifting and sparse scores zero for docs that don't contain the query's content words. For Query 2 (`ERR_BILLING_403`) sparse nails it — exact-string match on the one doc that contains it. For Query 3 (mixed) both contribute and hybrid finds the right answer.

**§5 — Query rewriting/decomposition.** You'll see the messy raw query, then Claude's cleaned-up version, then how retrieval changes between the two. Decomposition prints the original compound question split into 2–3 sub-questions, with retrieval results for each.

**§7 — Naive vs. advanced pipeline.** The naive answer may miss nuance or pull a slightly off doc; the advanced version (rewrite → hybrid → rerank → generate) consistently produces a more accurate, grounded answer on the same tricky query.

## Cost

The notebook makes a modest number of Claude API calls (generation, rewriting, decomposition, re-ranking). A full top-to-bottom run on Sonnet costs well under a few US cents. The embedding model runs **locally and free** — no per-call cost for retrieval. If you re-run the demo repeatedly, Haiku can cut costs further with negligible quality loss at this scale.

## Project layout

```
RAG.ipynb         # the notebook — run this
README.md         # you are here
```

The sample "company docs" are defined inline in the notebook (a `DOCS` list in §1–2), so there are no external data files to manage.

## Troubleshooting

**`No API key found`** — the key isn't set. Re-check the setup steps, or restart the Jupyter kernel after setting the env var (the kernel reads the environment at startup, not on each cell run).

**First run is slow / downloads a lot** — that's `sentence-transformers` fetching the embedding model and PyTorch on first use. Cached afterwards, so later runs are fast.

**`401` / authentication error from Claude** — the key is set but invalid or expired. Generate a fresh one at https://console.anthropic.com.

**Rate limit (`429`) errors** — you're calling faster than your tier allows. Wait a moment and re-run the cell; for heavy experimentation consider switching `CLAUDE_MODEL` to Haiku.

**§4 outputs look identical after I edit the tokenizer or BM25** — the BM25 index (`DOC_TOKENS`, `DF`, `AVG_LEN`) is built once when its cell runs. Editing the function isn't enough; you must re-run the cell that builds the index, and then re-run the `compare_retrievers` cells. When in doubt: **Kernel → Restart Kernel and Run All Cells**.

**JSON parse errors in §5 decomposition or re-ranking** — these cells ask Claude to return a JSON array. If Claude wraps the array in extra prose, the parser tries to recover by slicing between `[` and `]`. If that fails, the cell falls back gracefully to the original query / scores. Re-running usually fixes it.

## Where to go next

The notebook ends with a section on taking this toward production:

- **Swap the in-memory index for a real vector database** (Pinecone, Weaviate, pgvector, Chroma). Only the `retrieve()` function needs to change — the rest of the pipeline stays identical.
- **Persist embeddings** so you don't recompute them every run; re-embed only changed docs (incremental indexing).
- **Add evaluation** — measure retrieval hit-rate and answer faithfulness on a fixed question set (tools: RAGAS, TruLens) so you can tell whether a change actually helped.
- **Tune the hybrid weight** (the `0.5 / 0.5` blend in `compare_retrievers`) and `TOP_K` against your own data.
- **Use prompt caching** to cut cost on repeated calls with the same system prompt or document context.

Every concept maps back to the two decisions that decide a RAG system's fate: **how you chunk, and how you retrieve.**
