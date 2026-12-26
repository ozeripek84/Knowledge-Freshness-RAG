# Knowledge-Freshness-RAG

Documents change, but their old versions often stay in the search index. A system that answers from them is wrong
and sounds sure. This project measures how often that happens, which fix helps, and what each fix breaks.

## Purpose

**The problem.** A rule changes, the old text stays in the search index, and the assistant answers from it: well written,
with a source, and wrong. **The data:** UK payroll law with all its versions since 2015, and Wikipedia sentences that
changed in 2024. **The method:** search the same passages in five ways, and count for questions about today, about a past
day and about rules that never changed which version comes first. **What it is for:** to choose a fix with its price in
view, because the simple ones repair today and break the past.

**[Walkthrough notebook](walkthrough.ipynb)**: the project as a lesson, step by step: the failure rebuilt with six invented
sentences, the measures by hand, what each of the five ways repairs and breaks, paired tests, and how to show a
contradiction instead of hiding it. It reads the stored records and needs no language model. Run from top to bottom on
GitHub Actions. To open it yourself: `uv run --group notebook --with jupyterlab jupyter lab walkthrough.ipynb`.

<!-- headline -->
**In short:** for questions about today, a plain hybrid search put an outdated version first in 54% of 37 questions about UK payroll law and in 52% of 1,000 about Wikipedia sentences. With a filter on the day that the question is about, it was 0% in both. Keeping only the newest version does that too, but then questions about a past day find the right version in 2% and 0% instead of 67% and 94%. A small language model that reads the passages gave the right answer about today's law in 24% of the cases with plain search and in 78% with the filter.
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

**The model is small, on purpose.** The answers were written by `qwen3.5:4b`, a small free model that runs on an ordinary computer, so the method carries the gain: the same model goes from 24% right to 78% when the search gives it the version that was valid on the day. I expect a stronger model to do better, but that was not measured. It would not repair a search that hands it only outdated versions.

Five ways to search. All get the same passages, the same small models and show 5 passages. "First" is the passage at
the top of the list. The brackets are 95% intervals. The p-values below come from exact paired tests and are not
corrected for the number of comparisons.

**UK payroll law**: questions written for this project about minimum wage, sick pay, tax allowances and similar rules,
over every version since 2015.

<!-- law -->
|  | Outdated version first, questions about today | Right version first, questions about today | Right version first, questions about a past day | Right version first, questions about unchanged rules | Right version among the 5 shown, all questions | Says that the rule was not in force |
| --- | --- | --- | --- | --- | --- | --- |
| Plain hybrid search | 54% (38-69) | 32% (20-49) | 29% (18-43) | 61% (46-74) | 71% | 0 of 12 |
| Newest version only | 0% (0-9) | 76% (60-87) | 2% (0-12) | 59% (43-72) | 62% | 0 of 12 |
| Bonus for recent passages | 19% (9-34) | 65% (49-78) | 13% (6-26) | 54% (39-68) | 72% | 0 of 12 |
| Version valid on the day | 0% (0-9) | 73% (57-85) | 67% (52-79) | 59% (43-72) | 91% | 12 of 12 |
| Version valid on the day, re-ranked | 0% (0-9) | 78% (63-89) | 69% (54-80) | 73% (58-84) | 93% | 12 of 12 |
| Questions | 37 | 37 | 45 | 41 | 123 | 12 |
<!-- /law -->

**Wikipedia sentences that changed in 2024** (HoH, a public benchmark), each question asked once about today and once
about an earlier month:

<!-- hoh -->
|  | Outdated version first, questions about today | Right version first, questions about today | Right version first, questions about a past day | Right version among the 5 shown, all questions |
| --- | --- | --- | --- | --- |
| Plain hybrid search | 52% (49-55) | 44% (41-47) | 45% (42-48) | 98% |
| Newest version only | 0% (0-0.4) | 95% (94-97) | 0% (0-0.4) | 49% |
| Bonus for recent passages | 30% (28-33) | 65% (62-68) | 26% (24-29) | 98% |
| Version valid on the day | 0% (0-0.4) | 95% (93-96) | 94% (92-95) | 98% |
| Version valid on the day, re-ranked | 0% (0-0.4) | 95% (94-96) | 94% (93-96) | 97% |
| Questions | 1,000 | 1,000 | 1,000 | 2,000 |
<!-- /hoh -->

<!-- findings -->
- **To a search engine, two versions of a text are the same text.** Without dates, which one comes first is close to a coin toss, and a law with many old versions loses more often.
- **Only the filter on the day answers both kinds of question.** Against plain search it gains for today (law: p < 0.001, paired test) and for a past day (p < 0.001). Wikipedia shows the same.
- **A bonus for recent passages helps today and hurts the past.** On Wikipedia the right version for today goes from 44% to 65%, for a past day from 45% to 26% (both p < 0.001). On the law it gains for today (32% to 65%, p = 0.002). A past day (29% to 13%) and unchanged rules (61% to 54%) lose there too, but these are few questions, and plain search itself moves by some of them when the index is built again (see Checks).
- **No arrangement is clearly worse on rules that did not change.** Where they fail there, the search found a different rule. Dates cannot repair that. Re-ranking after the filter repairs some of it on the law (6 questions gained, none lost, p = 0.031) and nothing on Wikipedia, where the right text is almost always found.
- **Re-ranking is no substitute for dates.** Without the filter, the re-ranker still puts an outdated version first in 65% (law) and 48% (Wikipedia) of the questions about today.
<!-- /findings -->

![Share of questions with the right version first, against the weight of the bonus for recent passages](docs/recency.svg)

The chart shows the tuning questions. On Wikipedia a small bonus is enough to decide between two versions with equal
scores, right for today and wrong for the past. More weight adds nothing, because the other pairs do not tie. On the law
it takes a strong bonus to lift the newest version, and the strongest one also lifts new texts about something else over
old rules that still hold.

## When to use which

<!-- guide -->
| Your situation | Use | Measured on the law |
| --- | --- | --- |
| Questions are only about today | Newest version only | As good as the filter on the day (76% and 73%), and simpler |
| Questions are also about past days: audits, disputes, old invoices | Version valid on the day | 67% instead of 2% for a past day. It also noticed all 12 times that a rule was not in force |
| Many texts look alike, and up to a second does not matter | The same, re-ranked | 73% instead of 59% on unchanged rules, for 0.8 s instead of 4 ms |
| Nobody recorded which version replaced which | Link the versions by their texts first | 57% for today: better than nothing (32%), worse than recorded links (76%) |
| Only a publication date is known, and texts have no successor (news) | Bonus for recent passages | Tune the weight on your own questions, and include old facts that still hold |
<!-- /guide -->

## Run it

```bash
uv sync
uv run fresh data --sets law     # 40 minutes: the archive asks for 5 seconds between two requests
uv run fresh ask "How much was statutory sick pay in the 2022/23 tax year?"
```

```text
The question is about 1 October 2022.

Social Security Contributions and Benefits Act 1992, section 157: Rates of payment.
  valid from 6 April 2022 until 6 April 2023
  157) 1) Statutory sick pay shall be payable by an employer at the weekly rate of £99.35. …
  Changed on 6 April 2022. Before: 1) Statutory sick pay shall be payable by an employer at the weekly rate of £96.35.
  Changed again on 6 April 2023. Since then: 1) Statutory sick pay shall be payable by an employer at the weekly rate of £109.40.
```

“Today” is 25 December 2026, the day for which the questions were checked. `--today` changes it.

| Command | What it does |
|---|---|
| `fresh ask "…"` | Reads the day, searches, shows the version of that day and what changed before and after |
| `fresh guard` | Age of the index, and replaced passages that nobody marked. Exit code 1 if there are any |
| `fresh measure` | All arrangements and controls on both sets |
| `fresh read --what as_of` | Three runs of a language model over the test questions |
| `fresh report`, `fresh check` | Write the tables of this file from `evals/results`, or fail if they do not match |

By default Qdrant runs inside the program. Set `QDRANT_URL` to use a server.

## Bring your own model

No language model is needed: without one, the program shows the passage itself. To get a sentence instead, run
`uv sync --extra llm`, copy `.env.example` to `.env`, and add `--model` to `fresh ask`. Three ways to fill in `.env`:

```bash
# 1. Default: a free model on your own computer, through Ollama. No key.
LLM_PROVIDER=ollama
LLM_MODEL=qwen3.5:4b

# 2. OpenAI, or any service or local server with the same interface
LLM_PROVIDER=openai
LLM_MODEL=the-model-id-of-your-service
OPENAI_BASE_URL=https://your-service.example/v1   # leave empty for OpenAI itself
OPENAI_API_KEY=your-key

# 3. Anthropic. An empty LLM_MODEL takes the default of the code.
LLM_PROVIDER=anthropic
ANTHROPIC_API_KEY=your-key
```

The answers in this file were measured with `qwen3.5:4b`. To measure another model on the same questions, run
`uv run fresh read --what as_of`. Tests run every path against a fake server, but no other model was measured.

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
All 152 test questions about the law, three runs of `qwen3.5:4b`, a small local model without a graphics card (23 to 58 seconds per answer). Mean of the runs, in brackets the lowest and the highest. Code decides what is right: the answer must contain the amount or the words that only the right version has. (GitHub Actions: [first and third row](https://github.com/ozeripek84/Knowledge-Freshness-RAG/actions/runs/51707270331), [second row](https://github.com/ozeripek84/Knowledge-Freshness-RAG/actions/runs/51696690321), in a run whose other model jobs could not start Ollama.)

|  | Right, today | Outdated answer, today | Right, past day | Right, unchanged rules | Right source, so right dates, all three | Declined, rule not in force | Declined, other topic |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Plain search | 24% (22-27) | 34% (32-35) | 23% (13-29) | 69% (66-73) | 40% (38-42) | 36% (25-42) | 96% (94-100) |
| Plain search, the prompt says when each version was valid | 50% (49-51) | 21% (19-22) | 42% (38-47) | 76% (76-78) | 59% (56-62) | 72% (67-75) | 94% (94-94) |
| Version valid on the day, the prompt says when it was valid | 78% (78-78) | 0% (0-0) | 67% (62-69) | 77% (73-80) | 77% (74-78) | 100% (100-100) | 94% (94-94) |

**Telling the model the dates helps, but not enough.** With the dates in the prompt it gives more right answers about today and about a past day (p = 0.005 or lower, paired test over the questions). Searching for the right version is better again (p = 0.003 or lower): the right version is not always among the five passages, and when it is, the model does not always pick it. On unchanged rules none of the three is clearly better.
<!-- /answers -->

**Who reads the day of the question better, rules or the model?**

<!-- days -->
| The day leads to the right version |  | Rules | Language model |
| --- | --- | --- | --- |
| UK payroll law | about today | 36 of 37 | 36 of 37 |
| UK payroll law | about a past day | 41 of 45 | 32 of 45 |
| UK payroll law | about unchanged rules | 41 of 41 | 41 of 41 |
| Wikipedia (HoH) | about today | 148 of 150 | 147 of 150 |
| Wikipedia (HoH) | about a past day | 149 of 150 | 91 of 150 |

The rules win for past days (p = 0.012 or lower) and take no time, the model takes 8 seconds. In 62 of its 72 mistakes about a past day the model simply answered with today, although the question named a time. This is not a fair race, though: the rules and the questions were written by the same author, and the Wikipedia questions follow three patterns.
<!-- /days -->

## Checks

**Do the dates cause the gain?** Inside every chain the versions traded their dates at random. If the gain came from
anything else, it would stay.

<!-- controls -->
|  |  | today: plain | today: with it | today: dates shuffled | past day: plain | past day: with it | past day: dates shuffled |
| --- | --- | --- | --- | --- | --- | --- | --- |
| UK payroll law | Newest version only | 32% | 76% | 16% | 29% | 2% | 18% |
| UK payroll law | Bonus for recent passages | 32% | 65% | 16% | 29% | 13% | 29% |
| UK payroll law | Version valid on the day | 32% | 73% | 16% | 29% | 67% | 18% |
| UK payroll law | Version valid on the day, re-ranked | 32% | 78% | 19% | 29% | 69% | 18% |
| Wikipedia (HoH) | Newest version only | 44% | 95% | 47% | 45% | 0% | 47% |
| Wikipedia (HoH) | Bonus for recent passages | 44% | 65% | 44% | 45% | 26% | 45% |
| Wikipedia (HoH) | Version valid on the day | 44% | 95% | 47% | 45% | 94% | 48% |
| Wikipedia (HoH) | Version valid on the day, re-ranked | 44% | 95% | 48% | 45% | 94% | 48% |
<!-- /controls -->

**Why not delete old versions?**

<!-- deleted -->
| Right version first |  | Questions about today | Questions about a past day |
| --- | --- | --- | --- |
| UK payroll law | All versions kept, version valid on the day | 73% | 67% |
| UK payroll law | Old versions deleted, plain search | 76% | 2% |
| UK payroll law | Old versions deleted, version valid on the day | 73% | 0% |
| Wikipedia (HoH) | All versions kept, version valid on the day | 95% | 94% |
| Wikipedia (HoH) | Old versions deleted, plain search | 96% | 0% |
| Wikipedia (HoH) | Old versions deleted, version valid on the day | 95% | 0% |
<!-- /deleted -->

**More variants**

<!-- details -->
| Right version first |  | Questions about today | Questions about a past day | Questions about unchanged rules |
| --- | --- | --- | --- | --- |
| UK payroll law | Version valid on the day, the day is given | 76% | 73% | 59% |
| UK payroll law | … the day is read from the question by rules | 73% | 67% | 59% |
| UK payroll law | … and the versions were linked by their texts | 54% | 62% | 56% |
| UK payroll law | Plain hybrid search, re-ranked | 22% | 24% | 76% |
| Wikipedia (HoH) | Version valid on the day, the day is given | 95% | 95% |  |
| Wikipedia (HoH) | … the day is read from the question by rules | 95% | 94% |  |
| Wikipedia (HoH) | … and the versions were linked by their texts | 93% | 94% |  |
| Wikipedia (HoH) | Plain hybrid search, re-ranked | 49% | 42% |  |
<!-- /details -->

<!-- checks -->
**Same result with LangChain.** Plain search, newest version and version of the day are also built with `QdrantVectorStore`. For all 152 questions about the law and all 2,000 about Wikipedia it shows the same passages in the same order as the plain Qdrant client.

**Building the index again.** Two versions often get exactly the same BM25 score, and then the inner order of the database decides. Over 5 builds with the passages in a new order, plain search found the right version for today in 11 to 13 of 37 questions about the law and 445 to 454 of 1,000 about Wikipedia. With a filter on dates there is no second version left to tie with: nothing moved on the law, and at most 3 questions on Wikipedia.

**Links between versions, found by text alone.** UK payroll law: 282 of 362 replacements were found, and 45 wrong ones were added. Wikipedia (HoH): 7,684 of 7,889 replacements were found, and 142 wrong ones were added.

**The note about a change.** Where the asked fact differs between two versions of a law, the note appeared in 93 of 105 cases (Wikipedia: 1,925 of 1,983). It is not precise: in 19 of 26 cases where the fact was the same, it still pointed at some other change in the same rule.
<!-- /checks -->

## Cost

<!-- cost -->
Time of one search on a [GitHub Actions machine](https://github.com/ozeripek84/Knowledge-Freshness-RAG/actions/runs/51708659797) with 4 cores and a Qdrant server next to it. Turning the question into a vector comes on top, 5 to 6 ms for every arrangement.

|  |  | p50 ms | p95 ms | p50 compared with plain |
| --- | --- | --- | --- | --- |
| UK payroll law | Plain hybrid search | 2.5 | 2.5 |  |
| UK payroll law | Newest version only | 2.5 | 2.6 | +0.0 |
| UK payroll law | Bonus for recent passages | 2.8 | 3.4 | +0.3 |
| UK payroll law | Version valid on the day | 4.2 | 4.3 | +1.7 |
| UK payroll law | Version valid on the day, re-ranked | 822.4 | 1012.7 | +819.9 |
| Wikipedia (HoH) | Plain hybrid search | 3.6 | 7.1 |  |
| Wikipedia (HoH) | Newest version only | 3.4 | 6.3 | -0.2 |
| Wikipedia (HoH) | Bonus for recent passages | 4.0 | 4.7 | +0.4 |
| Wikipedia (HoH) | Version valid on the day | 6.3 | 11.3 | +2.7 |
| Wikipedia (HoH) | Version valid on the day, re-ranked | 121.9 | 168.8 | +118.3 |

Vectors and texts take little space. UK payroll law, 633 passages: 2.3 MB with all versions, 0.9 MB with only the newest; Wikipedia (HoH), 15,401 passages: 27.7 MB with all versions, 13.5 MB with only the newest.
<!-- /cost -->

## What did not work

<!-- failures -->
- **Declining when nothing is similar.** The best threshold from the tuning questions declines 17 of 17 questions on other topics, but also 26 of 135 that have an answer. The program does not use it. The search shows the nearest rule even for a question that no rule answers. A language model declines nearly all of these (see above).
- **A strong bonus.** On the tuning questions the strongest one found the right version of unchanged rules for 1 of 10 questions, no bonus for 8. New texts about something else push the old rule down.
- **Trusting the order of equal scores.** Two versions of a law often get exactly the same RRF score, and Qdrant returned them in a new order on every call. Now a hash of the passage id decides, so a run can be repeated and no version has an advantage.
- **Comparing one clause.** The first version of the change note looked only at the clause that fits the question best. In a list of rates that is often the introduction, which stays the same while the amounts change.
- **Rules for the day, where life events come in.** “I joined a firm in 2019. By when did the employer have to …” is about 2019, “couples who married before 2005” is not. The rules get some of these wrong.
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
- The models are quantised to 8 bits. On another type of processor a few questions change sides.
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
