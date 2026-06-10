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
| **Halluc%** | Fraction of cited authorities that don't exist or don't support the claim | Human via Habeas |
| **Pinpt%** | Fraction of citations that include a paragraph or section pinpoint (AGLC proxy) | Parser |
| **Recall%** | Fraction of each question's expected primary sources that were cited | Parser |
| **Need-hum** | Citations still awaiting human verification | Always shown |

## Quick start

```bash
pip install -r requirements.txt
cp .env.example .env          # add your API keys
python benchmark.py run --workers 8
python benchmark.py score
```

## Full workflow (including Habeas)

```bash
# 1. Run Claude + ChatGPT automatically
python benchmark.py run --workers 8

# 2. Verify citations and add Habeas answers interactively
python benchmark.py habeas

# 3. Compare all three tools
python benchmark.py score
```

**Quick test with 10 questions:**
```bash
python benchmark.py run --limit 10 --n-runs 1 --workers 8
python benchmark.py score
```

## Commands

| Command | What it does |
|---------|-------------|
| `run` | Hit Claude + ChatGPT against every question |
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
  verifier.py             Citation verification backends
  scorer.py               Compute metrics
  reporter.py             Write metrics.json and summary files
data/
  questions.yaml          40 Australian legal questions with answer keys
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

- **40 questions** is a small sample. Report confidence intervals.
- **Non-determinism.** Even at temperature 0, responses can vary between runs.
- **Human verification is judgmental.** Two people may disagree on whether a
  citation "supports" a claim.
- **Habeas is manual.** There is no Habeas API — answers and citation
  verification are done interactively via the `habeas` command.
- **Coverage gaps in the parser.** Unusual report abbreviations or pre-1903
  citations may not parse. Anything unparsed cannot be measured.
