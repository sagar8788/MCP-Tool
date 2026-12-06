# Evaluation questions (v1)

`questions.jsonl` is the frozen evaluation set: **185 questions** over the Python 3.13 docs.
`VERSION.json` holds the counts and a SHA-256 of the file. Change the questions only by creating
a new version and a new baseline.

| Type | Count | What it is |
|---|---|---|
| single_hop | 136 | answered by one passage |
| multi_hop | 23 | needs two passages (10 chosen from generated candidates, 13 written to combine two verified passages) |
| unanswerable | 26 | hand-written: 15 about libraries outside the docs, 7 about APIs that do not exist, 4 off-topic |

## Provenance (read this before trusting the numbers)
- 166 candidates were generated from corpus chunks. 146 were kept: 126 from Qwen 2.5 7B and 20
  from Groq `gpt-oss-120b`.
- **Review was done by Claude (an AI model), not by a human.** Every row has `"reviewer": "claude"`.
  Claude read each candidate next to its source passage and accepted it, edited it (54 of the 185
  final questions carry edits) or rejected it (20 candidates). Decisions are in `claude_decisions.jsonl`, applied by `claude_review_apply.py`.
- Common reasons for rejection or edit: the answer was not supported by the passage, the passage
  was cut off before the answer (a chunk boundary), the question was not self-contained, or two
  unrelated facts had been glued into a fake "multi-hop" question. For multi-hop rows where only
  one passage mattered, the irrelevant gold span was dropped and the type changed to single_hop.
- A human can re-review with `uv run rag-review` (it shows the question next to the passage) and
  freeze again with `uv run rag-review --freeze`.

## Gold labels
Each answerable question has one or more gold spans `{doc_id, char_start, char_end}` in the
original text files. A retrieved chunk counts as relevant when it is from the same document and
its character range overlaps a gold span, so labels survive a change of chunking.

## Known limitations
- Some questions could also be answered by another page (for example `library/re` and the regex
  HOWTO). Those retrievals score as misses, so recall is slightly understated.
- Only 26 unanswerable questions: thresholds chosen on them are noisy.
- 13 multi-hop questions were written after reading the passages, so they reflect what a person
  who knows the docs would ask, not what users ask.
- Most questions were generated from a passage, so they share its wording. That favours BM25
  and dense retrieval over a harder paraphrased test.
