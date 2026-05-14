# Saul Goodman

Saul Goodman, **the most useless lawyer you'll ever have**, parses your casefiles, retrieves evidence with a hybrid pipeline, drafts claim-by-claim with explicit citations, audits its own faithfulness, and *learns from you, the client's edits* so future drafts get better. Mr. Goodman has helped clients like **Walter White aka Heisenberg**  with his promlems previously.

## Mr. Goodman's X-Ray report

```
                          ┌──────────────────────────────────────────────────┐
                          │                   INGESTION                      │
                          │  PDF → MinerU → chunks (headings, tables, figs)  │
                          │       → embeddings (Chroma) + BM25 index         │
                          └──────────────────────────────────────────────────┘
                                                │
                                                ▼
   ┌────────┐                  ┌────────────────────────────────────┐
   │  Task  │ ───────────────► │             RETRIEVAL              │
   └────────┘                  │  Query planner (Ollama → N queries)│
                               │  Dense (Chroma) + BM25  →  RRF     │
                               │  Cross-encoder reranker            │
                               │  ⤴ shaped by citation-trust deltas │
                               └────────────────────────────────────┘
                                                │
                                                ▼
                               ┌────────────────────────────────────┐
                               │           EVIDENCE PACK            │
                               │       E1, E2, ... with provenance  │
                               └────────────────────────────────────┘
                                                │
                                                ▼
                               ┌────────────────────────────────────┐
                               │             GENERATION             │
                               │  Drafter (Ollama, structured JSON) │
                               │  ⤴ shaped by style + domain + few- │
                               │    shot lessons from past edits    │
                               │  Faithfulness auditor (Ollama)     │
                               └────────────────────────────────────┘
                                                │
                                                ▼
                               ┌────────────────────────────────────┐
                               │            INSPECTION              │
                               │   JSON trace + clickable HTML view │
                               └────────────────────────────────────┘
                                                │
                                                ▼
                               ┌────────────────────────────────────┐
                               │       OPERATOR EDIT (browser)      │
                               │  Edit claims, citations, add, del  │
                               └────────────────────────────────────┘
                                                │
                                                ▼
                               ┌────────────────────────────────────┐
                               │          IMPROVEMENT LOOP          │
                               │  Capture (claim-level diff)        │
                               │   → Extract lessons (LLM + rules)  │
                               │   → LessonStore (JSONL, corrob.)   │
                               │   → 4 feedback channels feed back: │
                               │     • style → drafter prompt       │
                               │     • domain → retrieved per task  │
                               │     • few-shot → retrieved per task│
                               │     • citation trust → reranker    │
                               └────────────────────────────────────┘
                                                │
                                                └────► next draft is shaped
                                                        by everything learned
```

Three properties this enables:

1. **Grounded** — every claim cites the specific evidence chunk that supports it, and unsupported claims are flagged.
2. **Inspectable** — every run produces a trace JSON you can audit, plus an HTML viewer where clicking a claim highlights its evidence.
3. **Self-improving** — operator edits are turned into reusable lessons that flow back into prompts and ranking, so the system gets better with use rather than staying flat.

## Before Mr. Goodman starts working on your case, you need to do the following:
> [!NOTE]
> On first attempt Mr. Goodman takes a fair amount of time to setup everything, so bear with the old man.

```bash
# 1. Install
uv sync

# 2. Config
cp env.example .env

# 3. Start Ollama in another terminal and pull a model
ollama serve
ollama pull gemma4:latest
ollama pull qwen3:8b
ollama pull qwen3.5:9b
# make sure all three of them are running, if your machine doesn't have the capacity change the OLLAMA_JUDGE_MODEL in env to same model as the others.

# 4. Ingest your PDFs
goodman ingest path/to/pdfs/

# 5. Ask a question
goodman answer "Compare the Transformer's BLEU on EN-FR vs prior ensembles"
#   → produces a grounded, audited draft
#   → asks "Review and edit this draft now?"
#   → if yes, opens a browser editor; edits become lessons for next time
```

## Mr. Goodman's Expertise

Run `goodman --help` to see all his expertises; `goodman <command> --help` for details on any one.

### `goodman ingest <paths...>`
Parse PDFs through MinerU, chunk structure-aware, embed, store in Chroma, rebuild BM25. Accepts files or directories.

```bash
goodman ingest paper.pdf
goodman ingest ./pdfs/                          # all PDFs in directory
goodman ingest paper.pdf --force-reparse        # ignore parsed-output cache
goodman ingest paper.pdf --lang en              # MinerU language hint
goodman ingest paper.pdf --skip-bm25            # don't rebuild BM25
```

### `goodman answer "<task>"`
**The main command.** Plans queries, retrieves hybrid evidence, drafts claim-by-claim, audits, persists a trace, and asks if you want to edit.

```bash
goodman answer "Summarize the methodology in section 3"
goodman answer "..." --top-k 12                 # more evidence chunks
goodman answer "..." --source attention.pdf     # restrict to one document
goodman answer "..." --html                     # also render an HTML trace
goodman answer "..." --no-lessons               # disable learned lessons (A/B)
goodman answer "..." --no-prompt-edit           # skip the post-draft edit prompt
goodman answer "..." --no-audit                 # skip faithfulness audit
goodman answer "..." --no-planner               # use raw task as single query
```

### `goodman edit <trace_id>`
Open the browser editor for any past draft trace. Trace IDs are printed at the end of every `answer` run, or look in `output/traces/`.

```bash
goodman edit abc123ef                           # by trace ID
goodman edit output/traces/trace_abc123ef.json  # by path
goodman edit abc123ef --no-learn                # capture edits but don't extract lessons
goodman edit abc123ef --no-open                 # print URL instead of auto-opening
```

In the browser editor you can: edit claim text, add/remove citations on a claim, delete a claim entirely, add new claims, change confidence. "Save & learn" extracts lessons; "Save without learning" just persists the edited draft.

### `goodman query "<text>"`
Pure retrieval — no generation. Useful for tuning chunking, embeddings, or rerank.

```bash
goodman query "BLEU score for Transformer big"
goodman query "..." --top-k 10
goodman query "..." --source attention.pdf
goodman query "..." --block-type table          # filter by chunk type
```

### `goodman rebuild-bm25`
Rebuild the BM25 index from the current Chroma contents. Normally done automatically by `ingest`; run this manually if you imported chunks some other way.

### `goodman lessons list`
Inspect what the system has learned from past edits.

```bash
goodman lessons list                            # active lessons
goodman lessons list --type style               # filter by type
goodman lessons list --type domain
goodman lessons list --type few_shot
goodman lessons list --type citation_trust
goodman lessons list --all                      # include deactivated
```

### `goodman lessons show <lesson_id>`
Show the full JSON of one lesson — provenance, structured form, sightings, confidence.

### `goodman lessons deactivate <lesson_id>`
Soft-delete a bad lesson. It stops affecting drafts immediately but stays on disk for audit.

## The improvement loop in detail

Edits get processed into four kinds of reusable signals:

| Channel | What it captures | Where it's applied |
| --- | --- | --- |
| **Style** | Phrasing/tone preferences | Drafter system prompt |
| **Domain** | Topic-specific guidance | Retrieved by task similarity, added to prompt |
| **Few-shot** | Concrete (task → good claim) pairs | Retrieved by task similarity, added to prompt |
| **Citation trust** | Per-chunk operator behavior | Score delta in the reranker |

Lessons are used immediately at low confidence (0.30) and gain confidence with corroboration (1→0.30, 2→0.65, 3→0.77, 5→0.86, 10→0.93). Stored as JSONL in `output/lessons/lessons.jsonl` — easy to inspect, version-control, or copy between environments.

## Project layout

```
saul_goodman/
├── env.example.txt              ← preview-friendly copy of .env.example
├── .env.example                 ← config defaults
├── .gitignore
├── README.md
├── pyproject.toml               ← registers the `goodman` CLI
│
└── src/
    └── mineru_rag/
        ├── cli.py               ← THE `goodman` CLI (all commands)
        ├── config.py            ← settings from env
        ├── pipeline.py          ← DraftingPipeline (lesson-aware)
        │
        │  # ── INGESTION ───────────────────────────────────────────
        ├── parser.py            ← MinerU pipeline wrapper
        ├── table_text.py        ← flatten HTML tables (rowspan/colspan)
        ├── chunker.py           ← structure-aware chunking
        ├── embedder.py          ← sentence-transformers wrapper
        ├── vector_store.py      ← Chroma persistent client
        ├── ingest.py            ← parse → chunk → embed → store
        ├── search.py            ← simple dense-only searcher
        │
        │  # ── RETRIEVAL ───────────────────────────────────────────
        ├── retrieval/
        │   ├── bm25.py          ← persistent BM25 index
        │   ├── reranker.py      ← RRF + cross-encoder (accepts trust_deltas)
        │   ├── retriever.py     ← HybridRetriever
        │   └── query_planner.py ← Ollama: task → focused queries
        │
        │  # ── GENERATION ──────────────────────────────────────────
        ├── generation/
        │   ├── evidence_pack.py ← numbered evidence E1, E2, ...
        │   ├── drafter.py       ← Ollama structured output
        │   └── auditor.py       ← faithfulness check
        │
        │  # ── INSPECTION ──────────────────────────────────────────
        ├── inspection/
        │   ├── trace.py         ← persisted JSON record of every run
        │   └── render.py        ← clickable HTML viewer
        │
        │  # ── FEEDBACK LOOP ───────────────────────────────────────
        └── feedback/
            ├── capture.py       ← claim-level diff: KEPT/MODIFIED/ADDED/DELETED
            ├── lessons.py       ← Lesson + LessonStore (JSONL, corroboration)
            ├── extractor.py     ← edit → lessons (mechanical + LLM)
            ├── retrieval.py     ← find relevant lessons for new tasks
            ├── server.py        ← localhost HTTP server for editor UI
            ├── review.py        ← ties UI + capture + extract together
            └── static/editor.html  ← self-contained browser editor
```


Plus dataset files live alongside the project:
 
```
eval/
└── datasets/                    ← your YAML datasets, version-controllable
    └── attention.yaml           ← sample
```
 
Runtime output (gitignored):
 
```
output/
├── parsed/                      ← MinerU artifacts
├── chroma/                      ← vector DB
├── bm25/                        ← BM25 pickle
├── traces/                      ← trace_<id>.json + .html + _edited.json
├── lessons/lessons.jsonl        ← accumulated learned knowledge
└── eval/                        ← eval_<dataset>_<id>.json (+ optional .md)
```
 
## Evaluation
 
The point of evaluation here is one specific thing: **does what the draft says actually match what the source documents say?**
 
The eval pipeline runs each question in a dataset through the full system, then a *separate, larger* judge model checks every generated claim against its cited evidence. The judge defaults to `qwen3.5:9b` (set `OLLAMA_JUDGE_MODEL` to change). Using the same model as the drafter is allowed but the system warns you — self-judging systematically over-rates the system's output.
 
### What gets measured
 
Per claim (3-way verdict from the judge):
- **supported** — cited evidence directly states the claim
- **partial** — evidence relates but doesn't fully state it, or claim overreaches
- **unsupported** — evidence does not support the claim (or none was cited)
For unsupported/partial claims with citations, a second judge pass checks whether the claim exists *anywhere* in the retrieved evidence — distinguishes "wrong citation" from "made up." Result is recorded as `in_corpus: true/false`.
 
Plus three deterministic / non-LLM checks per question:
- **Numeric exactness** — every number in a claim must appear in cited evidence (catches `$1.5M` vs `$1.2M`).
- **Date exactness** — same, for dates.
- **Refusal correctness** — for negative questions (`answerable: false`), did the system honestly refuse rather than fabricate?
Plus, when expected facts are provided:
- **Fact recall** — did the draft cover every expected fact?
### Bootstrapping a dataset
 
Writing 20 evaluation questions by hand is hours of work. The bootstrap flow cuts it to minutes: it samples chunks from your already-ingested document and asks the LLM to propose questions with expected facts. You then accept/edit/skip each one interactively.
 
```bash
# 1. Ingest your case file(s)
goodman ingest path/to/contract.pdf
 
# 2. Bootstrap a dataset (interactive review of each proposal)
goodman eval bootstrap contract.pdf
 
# 3. Run the eval
goodman eval support eval/datasets/contract.yaml
```
 
The dataset YAML is human-friendly — edit it whenever you want, version-control it, copy it between environments.
 
### A/B test the improvement loop
 
```bash
# Baseline — no lessons applied
goodman eval support eval/datasets/contract.yaml --no-lessons --markdown
 
# After running the system + reviewing edits a few times:
goodman eval support eval/datasets/contract.yaml --markdown
 
# Diff the two runs to see what changed
goodman eval diff <baseline_run_id> <after_loop_run_id>
```
 
If the loop is doing its job, the second run should show a higher support score, fewer uncited claims, and better numeric/date exactness on the same questions.
 
### Dataset format
 
```yaml
documents:
  - contract_dispute.pdf
questions:
  - id: q1
    question: "What was the settlement amount?"
    expected_facts:
      - "$1.2 million"
    difficulty: easy
  - id: q2
    question: "Were punitive damages awarded?"
    answerable: false      # negative example: correct response is to refuse
```
 
Only `question` is required. Everything else is optional and only kicks in if you provide it.

## Notes & caveats

- **Lessons are extracted by an LLM and aren't perfect.** Small local models occasionally extract a "lesson" that isn't really one. Three protections: confidence starts at 0.30, multiple corroborations needed to reach high confidence, and `goodman lessons deactivate <id>` to remove anything bad.
- **Citation trust is scoped narrowly.** A negative trust delta on chunk `paper_A.pdf::abc123` does *not* generalize to other chunks. Chunk IDs aren't semantically meaningful across documents.
- **Few-shot examples are not deduped.** Every operator-approved claim is its own example. Style/domain lessons dedupe by fingerprint; few-shots accumulate.
- **The editor is single-user dev tooling.** It binds to a random localhost port, serves one trace, accepts one save, shuts down.