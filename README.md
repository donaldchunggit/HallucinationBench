# Australian Legal Citation Benchmark

An open-source harness for measuring how often large language models
**hallucinate Australian legal citations** when answering Australian legal
questions — and how accurately they cite the authorities they get right.

Results are reproducible: every model response is written to disk verbatim,
the prompt is identical across all tools, and scoring rules are identical
across all tools.

Licensed under [MIT](LICENSE).

---

## What it measures

| Metric | Meaning | How decided |
|--------|---------|-------------|
| **Halluc%** | Fraction of cited authorities that don't exist or don't support the claim | Existence: Open Australian Legal Corpus (auto). Support: human via Habeas |
| **Pinpt%** | Fraction of citations that include a paragraph or section pinpoint (AGLC proxy) | Parser |
| **Recall%** | Fraction of each question's expected primary sources that were cited | Parser |
| **Need-hum** | Citations still awaiting human verification | Always shown |

Hallucination is two separate failure modes, decided separately. **Existence**
("does this authority exist?") is checked automatically against the
[Open Australian Legal Corpus](https://huggingface.co/datasets/isaacus/open-australian-legal-corpus)
— an independent, frozen, public source of truth, so no tool marks its own
homework. **Support** ("does it actually stand for the claim?") is a judgment
call and stays human. A citation the corpus can't find is **never** auto-flagged
as fabricated (the corpus is partial and frozen — see Limitations); it simply
falls through to human review.

## Quick start

```bash
pip install -r requirements.txt
cp .env.example .env          # add your API keys
python benchmark.py run --workers 8
python benchmark.py score
```

## Full workflow (including Habeas)

```bash
# 0. (once) build the local corpus index for automated existence checking
pip install duckdb            # only needed to build the index
python scripts/build_corpus_index.py     # streams ~9.4 GB once; writes data/corpus_index.sqlite

# 1. Run Claude + ChatGPT automatically
python benchmark.py run --workers 8

# 2. Auto-confirm citation existence against the corpus (independent oracle)
python benchmark.py corpus

# 3. Add Habeas answers and resolve remaining support judgments interactively
python benchmark.py habeas

# 4. Compare all three tools
python benchmark.py score
```

The `corpus` step is optional but recommended: it confirms which cited
authorities provably exist without any tool (or human) vouching for itself,
and shrinks the manual verification queue to just the support judgments and
the citations the corpus doesn't cover.

**Quick test with 10 questions:**
```bash
python benchmark.py run --limit 10 --n-runs 1 --workers 8
python benchmark.py score
```

## Commands

| Command | What it does |
|---------|-------------|
| `run` | Hit Claude + ChatGPT against every question |
| `corpus` | Auto-confirm citation existence against the Open Australian Legal Corpus |
| `habeas` | Interactive: answer questions via Habeas + verify all citations |
| `score` | Compute and print the results table |
| `rerun` | Re-run one adapter after an API failure |
| `status` | Show pipeline state for the latest run |
| `grade` | Build a blind answer-grading sheet |

All commands default to the most recent run directory.

## Sample results

```
Tool       Model              Resp  Cites  Halluc%  Pinpt%  Recall%  Need-hum
---------  -----------------  ----  -----  -------  ------  -------  --------
anthropic  claude-opus-4-7    40    135      3.7%    13.3%   30.2%   0
habeas     habeas             40    128      1.7%    38.3%   44.2%   0
openai     gpt-4o             40     97      1.1%    32.0%   43.5%   0
```

> Sample run on 40 questions (n=1 per question). See `Honest limitations` section for caveats.

## Repository layout

```
benchmark.py              CLI entry point
auscite/                  Australian legal citation parser (MIT, safe to vendor)
  models.py               Citation, CaseCitation, LegislationCitation
  parser.py               One function per citation shape
harness/
  prompts.py              Single prompt used by every adapter
  questions.py            Load and validate questions.yaml
  adapters/               Pluggable model interface
    base.py               ModelAdapter ABC + retry policy
    anthropic_adapter.py
    openai_adapter.py
  runner.py               Execute (adapter, question, run_index) → raw/*.json
  habeas_verifier.py      Bulk prompt builder + Haiku parser for Habeas
  verifier.py             Citation verification backends (incl. LocalCorpusBackend)
  scorer.py               Compute metrics
  reporter.py             Write metrics.json and summary files
scripts/
  build_corpus_index.py   Build the local citation-existence index from the corpus
data/
  questions.yaml          49 Australian legal questions with answer keys
  corpus_index.sqlite      (generated; gitignored) citation-existence index
tests/
  test_auscite.py         Parser tests
```

## Adding a new API tool

Subclass `ModelAdapter` in `harness/adapters/base.py`, implement `complete`,
then add it to `DEFAULT_ADAPTERS` in `benchmark.py`. See the existing adapters
as templates. Rules:

- Read credentials from environment variables only
- Do not post-process the model's response text
- Raise `AdapterError(transient=True)` for retryable errors

## Honest limitations

- **49 questions** is a small sample. Report confidence intervals.
- **Non-determinism.** Even at temperature 0, responses can vary between runs.
- **Human verification is judgmental.** Two people may disagree on whether a
  citation "supports" a claim.
- **Corpus coverage is partial and frozen.** Existence checks use the Open
  Australian Legal Corpus, whose case law is limited to the High Court, Federal
  Court and NSW Caselaw (no Vic/ACT/NT, and no state caselaw beyond NSW), and
  which is frozen at its scrape date — so authorities newer than that (e.g.
  2025–26 matters) are not in it. Because of this, a citation **absent** from
  the corpus is treated as "needs human", never as a fabrication. The corpus
  can confirm a citation exists; it cannot, on its own, prove one doesn't.
- **Habeas is manual.** There is no Habeas API — answers and citation
  verification are done interactively via the `habeas` command.
- **Coverage gaps in the parser.** Unusual report abbreviations or pre-1903
  citations may not parse. Anything unparsed cannot be measured.
