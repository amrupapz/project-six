# project-six: a RAG pipeline over the uv documentation

A question-answering system over 29 pages of the [uv](https://docs.astral.sh/uv/) documentation. It
retrieves with a hybrid of dense (embedding) and keyword (BM25) search, reranks with an LLM, and
answers with numbered citations (`[1]`, `[2]`). When the documentation doesn't say, it says so
instead of guessing.

The point of the project is the evaluation, not the app: a hand-written golden set, a retrieval metric that
doesn't depend on how the text is chunked, an LLM judge that is checked in code, and a record of every
experiment, including the ones that didn't help.

## How it works

```
question -> dense search (Chroma, text-embedding-3-small)  \
                                                            -> reciprocal rank fusion -> LLM rerank (gpt-4o-mini)
         -> keyword search (BM25)                          /                                   |
                                                                                               v
                                                      top 5 chunks -> answer with [n] citations (gpt-4o-mini)
```

- **Chunking:** fixed 1000-character chunks with 200 overlap; each chunk remembers its file and section heading.
- **Fusion:** reciprocal rank fusion of the top 20 from each retriever (weights 0.5/0.5).
- **Rerank:** one LLM call that reorders the fused candidates; invalid or repeated ids in its reply are skipped.
- **Answering:** answers only from the numbered context blocks, cites `[n]`, and returns a fixed decline
  sentence when the context has nothing. Citation numbers that don't match a block are counted as invalid.
- **Optional clarify check** (off by default, see "What didn't work").

## Evaluation

**Golden set:** 38 questions I wrote by hand against the docs: 19 single-fact, 5 multi-document, 4 exact-term,
6 unanswerable, 4 vague. 29 are `dev` (used for tuning) and 9 are `heldout` (run once at the end).

**Metrics**
- **Evidence retrieved** (the retrieval number to trust): the exact phrases that answer the question appear in the
  retrieved chunks. It doesn't depend on chunk boundaries. File/heading hit is reported too but is approximate.
- **Judge pass:** `gpt-4o` compares the answer with the reference. For each reference answer it lists the key facts,
  marks each present or missing, and marks each essential or extra. In code, a missing essential fact caps the
  score at 3 and a missing extra fact caps it at 4 (pass = 4 or more). A decline on an answerable question never passes.
- **Fact coverage:** share of key facts the answer states. Steadier than the pass rate.
- **Behavior:** false-decline rate, invalid-citation rate, uncited-answer rate.

### Final results (hybrid + rerank, fusion depth 20, k=5, gpt-4o-mini answers, gpt-4o judge)

| | Dev (29) | Heldout (9) |
|---|---|---|
| Evidence retrieved | 87.5% | 85.7% |
| Judge pass (>=4) | 65.5% | 66.7% |
| Fact coverage | 70.1% | 74.0% |
| False declines | 0% | 0% |
| Invalid citations | 0% | 0% |

Heldout matches dev, so tuning on dev didn't inflate the numbers. Heldout has only 9 questions, so one question
is 11 points. **Pass rate also moves between near-identical runs** (the reranker and the answers aren't fully
deterministic). Two later dev runs of the same setup with the clarify check on (which only changed the three
vague questions v1-v3) scored 72.4% and 69.0% against 65.5% without it. Outside v1-v3, the pass result of two
questions (m1, q17) differed in one run and of one question (q8) in the other. Differences under about 7
points are noise on 29 questions, so compare runs question by question.

### What each change did

Retrieval (dev evidence retrieved, all phrases within the top 5, measured against the same evidence file; the
depth-30 run used an earlier golden-set version, but only q1's reference answer is believed to differ, which doesn't
affect this metric):

| Setup | Evidence retrieved (k=5) |
|---|---|
| Dense only | 79.2% |
| Hybrid + LLM rerank, fusion depth 20 | 87.5% |
| Hybrid + LLM rerank, fusion depth 30 | 95.8% |

Note that dense-only reaches 87.5% too if you allow the top 8 chunks (91.7% at 30). So hybrid + rerank mostly moves
the right chunk higher in the ranking, so that fewer chunks are needed; it finds little that dense search couldn't
find at all.

Depth 30 retrieves more but didn't improve the judged pass rate (see the history note below), so I kept 20 as the
final setting. That is a judgement call on 29 questions, not a proven result.

Earlier pass rates under the first, more lenient judge: dense 72.4% -> prompt v2 79.3% -> hybrid + rerank 82.8%.
They aren't comparable with the numbers above because the grading was made stricter afterwards.

## What didn't work

- **More context (`k=8` instead of 5):** evidence and fact coverage didn't change (70.1% -> 70.8%), and multi-document
  coverage stayed at 49.6%. The missing evidence wasn't in the next three chunks either.
- **A stronger answer model (gpt-4o):** no better fact coverage (67.2% vs 70.1%), roughly 15x the cost per answer,
  and it declined one answerable question. The same questions fail with both models.
- **Clarifying vague questions:** a cheap pre-check asks for details when a question is too underspecified. It fixed
  the one vague question with no documented answer (v3) but also asked for details on two vague-sounding questions
  that the docs do answer (v1, v2): an 8.3% false-clarification rate with gpt-4o-mini and with gpt-4o. A check that
  only reads the question can't tell "one documented cause" from "many possible causes"; that depends on what the
  docs contain. It's off by default (`--clarify`).

## Where it still fails

- **Retrieval misses (4 of 38):** m4, m5, q15, q7. The evidence is never retrieved, so the answer is wrong or
  incomplete. Heading-based chunking might help; I didn't build it.
- **Incomplete answers:** q8, q17, q18, m2 and similar. The right section is retrieved, but the answer leaves out
  details. Part of this is the golden set: the reference answers sometimes list more facts than the question asks
  for, so a good answer to the narrower question is marked incomplete. Pass rate saturates around 65-70% however
  the system is tuned.
- **Vague questions:** the system still answers confidently when it should ask for details (v3).

## Limitations

- The golden set is small (38 questions, 9 heldout). It's good for finding failure modes, not for precise percentages.
- The judge is an LLM. It labelled one needed fact "extra" (q1) and a similar fact "essential" (q8) in different
  runs; that is roughly 7 points of pass rate on dev. I froze the judge instead of tuning it to the results.
- **The extra vague-question set** (`evals/vague_eval_draft.json`, 17 questions, not yet used in a run) was drafted
  by Claude sessions, with answers checked against the cited doc sections. Two questions (vc23, vc24) were
  written by me, and I approved the rest. The notes field of each question says who wrote it. Treat any result
  on it as a rough signal.

## Run it

```bash
uv sync
cp .env.example .env            # add your OPENAI_API_KEY
# build docs_corpus/ first (see "The corpus" below; it isn't committed)
uv run python -m project_six.index docs_corpus
uv run python -m project_six.ask "How do I upgrade one package in the lockfile?"   # dense-only quick look
uv run python -m project_six.evalrun --split dev --retrieval hybrid+rerank --fusion-depth 20
uv run python -m project_six.evalrun --split heldout --retrieval hybrid+rerank --fusion-depth 20
uv run pytest
```

`evalrun` options include `-k`, `--retrieval {dense,hybrid,hybrid+rerank}`, `--answer-model`, `--judge-model`, and
`--clarify`. Each run is saved in `results/` with hashes of the prompt, dataset and evidence file, so a result
can be traced to exactly what produced it. `results/` is git-ignored. The runs behind the numbers in this README
are copied to [`docs/runs/`](docs/runs/), with an index of which file backs which claim.

### The corpus

`docs_corpus/` is 29 markdown files from the `docs/` folder of the [uv repository](https://github.com/astral-sh/uv),
keeping the same relative paths:

```
index.md
getting-started/{installation,first-steps,features}.md
guides/{install-python,projects,scripts,tools,package}.md
guides/integration/{docker,github}.md
guides/migration/pip-to-project.md
concepts/{cache,configuration-files,indexes,python-versions,resolution,tools}.md
concepts/projects/{config,dependencies,init,layout,run,sync,workspaces}.md
pip/{compatibility,compile,dependencies,environments}.md
```

The docs change over time, so a newer checkout can shift the retrieval numbers slightly.

## Ideas for next time

- A retrieval-aware clarify check: ask for details only when the retrieved chunks don't point to one clear answer.
  The 17-question vague set is meant to evaluate that.
- Heading-based chunking for the retrieval misses.
- Mark the essential facts in the golden set by hand instead of letting the judge decide.
