# Knowledge-Freshness-RAG

*Work in progress: the tables are not final.*

Documents change, but their old versions often stay in the search index. A system that answers from them is wrong
and sounds sure. This project measures how often that happens, which fix helps, and what each fix breaks.

<!-- headline -->
<!-- /headline -->

```mermaid
flowchart LR
    Q[Question] --> D[Read the day<br>it is about]
    D --> S[Hybrid search in Qdrant<br>filter: start ≤ day < end]
    S --> R[Optional:<br>re-rank]
    R --> A[Answer with<br>source and dates]
    V[(All versions<br>with start and end)] --> S
    V --> H[What did the rule say<br>before and after?]
    H --> A
    V --> G[Guard: is anything<br>replaced but not marked?]
```

## Results

Five ways to search. All get the same passages, the same small models and show 5 passages. "First" is the passage at
the top of the list. The brackets are 95% intervals.

**UK payroll law**: my own questions about minimum wage, sick pay, tax allowances and similar rules, over every
version since 2015.

<!-- law -->
<!-- /law -->

**Wikipedia sentences that changed in 2024** (HoH, a public benchmark), each question asked once about today and once
about an earlier month:

<!-- hoh -->
<!-- /hoh -->

<!-- findings -->
<!-- /findings -->

![Share of questions with the right version first, against the weight of the bonus for recent passages](docs/recency.svg)

The chart shows the tuning questions. A small bonus changes little. A bonus that is strong enough to lift the newest
version also lifts new texts about something else over old rules that still hold.

## When to use which

<!-- guide -->
<!-- /guide -->

## Run it

```bash
uv sync
uv run fresh data --sets law     # 40 minutes: the archive asks for 5 seconds between two requests
uv run fresh ask "How much was statutory sick pay in the 2022/23 tax year?"
```

<!-- example -->
<!-- /example -->

No language model is needed. With one, `uv sync --extra llm` and `fresh ask --model "…"` write a sentence instead of
showing the passage.

| Command | What it does |
|---|---|
| `fresh ask "…"` | Reads the day, searches, shows the version of that day and what changed before and after |
| `fresh guard` | Age of the index, and replaced passages that nobody marked. Exit code 1 if there are any |
| `fresh measure` | All arrangements and controls on both sets |
| `fresh read --what as_of` | Three runs of a language model over the test questions |
| `fresh report`, `fresh check` | Write the tables of this file from `evals/results`, or fail if they do not match |

By default Qdrant runs inside the program. Set `QDRANT_URL` to use a server.

## How it works

**Versions.** Every passage is one version of one text, with the day on which it became valid and the day on which it
stopped. Both are date fields in Qdrant. A law and its successor share a chain id, so the program can look up what a
rule said before and after.

**The day of the question.** Rules read it: "in July 2022", "in the 2021/22 tax year", "before April 2024", "two years
ago". The year in the name of a law and the year in which somebody was hired are not the day of the question. Without
a time the question is about today.

**The arrangements.** *Newest version only* filters on a flag. *Bonus for recent passages* adds
`weight × 0.5^(age / half-life)` to the score, computed inside Qdrant. Weight and half-life were chosen on separate
tuning questions. *Version valid on the day* filters on both dates. If the text that fits best had no valid version on
that day, the program says so instead of taking the next best text.

**The answer.** The language model only picks a passage and writes a sentence. The dates, the source and the note about
a change come from the index, so the model cannot invent them.

**The guard.** `fresh guard` compares the texts of one law with each other. If two are nearly the same and the older one
still counts as valid, somebody forgot to close it. With `--forget 3` you can see what that looks like.

## A language model reads the passages

<!-- answers -->
<!-- /answers -->

**Who reads the day better?** Rules are fast and free. A model understands more ways to say it.

<!-- days -->
<!-- /days -->

## Checks

**Do the dates cause the gain?** Inside every chain the versions traded their dates at random. If the gain came from
anything else, it would stay.

<!-- controls -->
<!-- /controls -->

**Why not delete old versions?**

<!-- deleted -->
<!-- /deleted -->

**More variants**

<!-- details -->
<!-- /details -->

<!-- checks -->
<!-- /checks -->

## Cost

<!-- cost -->
<!-- /cost -->

## What did not work

<!-- failures -->
<!-- /failures -->

## Limits

- The questions about the law, the rules that read the day and the code have the same author, an AI assistant. The
  facts were checked against the text of the law, but questions of real users would be phrased in more ways.
- A passage counts as right only if it is the rule that the question was written for. Sometimes another rule holds the
  same answer. That makes all rows a little lower.
- The archive dates a version by the day on which the text changed. Tax law is often changed some weeks before the tax
  year for which it counts. For such weeks the program shows the new amount too early.
- The Wikipedia set holds only sentences that changed, so it cannot show what a fix does to old facts that still hold.
  Its questions about the past are made from three patterns.
- Not measured: large collections, large models, documents that change every hour, and cases in which a model trusts its
  memory more than the passage.

## Tools

Python 3.12, uv, Qdrant 1.15 (date filters, hybrid search with RRF, score formula), LangChain (`langchain-qdrant`),
fastembed with ONNX models (bge-small-en-v1.5, BM25, ms-marco-MiniLM-L-6-v2), Ollama, pytest, GitHub Actions, and
[rag-evalkit](https://github.com/ozeripek84/Evaluation-Dashboard-RAG), my own release gate: CI stops a change of the
stored results that makes the search worse than the baseline.

## Sources and licences

- Law: [legislation.gov.uk](https://www.legislation.gov.uk). Contains public sector information licensed under the
  [Open Government Licence v3.0](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/). The
  repository holds no law text, only a download script and short quotes. This is not legal advice.
- Wikipedia: the dataset of
  [HoH: A Dynamic Benchmark for Evaluating the Impact of Outdated Information on Retrieval-Augmented Generation](https://arxiv.org/abs/2503.04800)
  (Ouyang et al., ACL 2025), [on Hugging Face](https://huggingface.co/datasets/russwest404/HoH-QAs) under Apache-2.0.
  Its sentences come from Wikipedia (CC BY-SA). They are downloaded, not stored here.
- Ideas: the bonus with a half-life follows
  [Freshness and the Limits of Heuristic Trend Detection in Temporal RAG](https://arxiv.org/abs/2509.19376) (Grofsky).
  That re-rankers can prefer an outdated passage is the finding of
  [FRESCO](https://arxiv.org/abs/2604.14227) (An et al.). That a filter on dates breaks when the date in the
  question or in the document is vague is argued in Re³: Relevance & Recency Retrieval for Mitigating Temporal
  Hallucination (Cao et al., ACL 2026).
- Code: MIT.

This is an independent portfolio project. It contains no system or data of any employer.
