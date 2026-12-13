# Evaluating Archon

This folder holds the questions Archon is measured against, and the results.
This page explains how to build that set of questions by reviewing the draft.
You need no experience with evaluating RAG systems.

## What the golden set is for

A RAG system answers in two steps: it **retrieves** passages from the books,
then a model **writes** an answer from them. Either step can fail without the
other showing it. A fluent answer can come from the wrong pages.

The **golden set** (`golden_set.json`) is a fixed list of questions. For each
one we know the answer and the pages it is on (its **expected passages**).
Because we know the right pages, the evaluation can check two things:

- **Retrieval:** did search find those pages, and how near the top?
- **Answers:** did the answer stick to the sources, and did it cite them?

It also holds 6 questions the books do **not** cover, such as CSS grid. Archon
should answer those with *not covered* rather than reach for general knowledge.

The set only measures something real if every entry is correct. A machine
writes the first draft, and you check it by hand.

## 1. Draft the questions

With Qdrant and Ollama running and the books ingested (`make ingest`):

```sh
make eval-draft
```

This takes 4 passages at random from each book's chapters, skipping short
passages and front or back matter such as the preface and the index. The judge
model writes one question and one answer for each passage. The command saves
them in `golden_set.draft.json`, together with the 6 uncovered questions.

## 2. Review each entry

Open `golden_set.draft.json`. Each entry looks like this:

```json
{
  "question": "Why does a follower apply the leader's log in order?",
  "expected_answer": "…",
  "expected_passages": [{ "book_title": "…", "page_start": 151, "page_end": 153 }],
  "covered": true,
  "heading_path": "Book › 5. Replication › Leaders and Followers",
  "printed_pages": "131–133",
  "passage_text": "…the passage the question was written from…",
  "reviewed": false
}
```

`heading_path`, `printed_pages` and `passage_text` are **review aids**. They
show you where the passage is and what it says. They are not part of the final
golden set.

For each entry:

1. **Read `passage_text`.** Use `printed_pages` to look it up in the book if
   you need more context.
2. **Keep the question only if both are true:**
   - the passage *alone* answers it. A question that needs other chapters or
     outside knowledge cannot be scored against these pages.
   - a reader of the book would plausibly ask it. Drop trivia, such as "what is
     the third word of the heading?", and questions that only make sense to
     someone already looking at the passage, such as "what does the author say
     here?".
3. **Correct `expected_answer`** so it says what the passage says, no more. A
   few sentences are enough.
4. **Set `"reviewed": true` on 3 entries per book**, the best 3 out of 4. You
   can rewrite a question rather than drop it, as long as the passage still
   answers it.
5. **Leave the 6 uncovered entries** (`"covered": false`) as they are. They are
   already marked reviewed.

Do not change `expected_passages`. They are the positions the evaluation
matches retrieved sources against.

This takes about an hour for the whole draft.

## 3. Finalize, then evaluate

```sh
make eval-finalize   # writes the reviewed entries to golden_set.json, without review aids
make eval-retrieval  # retrieval metrics only, a few minutes
make eval            # everything, answers judged too, about an hour
```

`make eval-finalize` prints how many questions each book got. Check it reads
3 per book and 6 uncovered. The evaluation refuses to run on the draft. It
also refuses a golden set with no covered questions.

## Which files are committed

| File | In git? | Why |
|---|---|---|
| `README.md` | committed | this guide |
| `golden_set.json` | committed | questions, answers and page positions only, so anyone can rerun the evaluation |
| `results.md` | committed | the scored results the project reports |
| `golden_set.draft.json` | ignored | holds `passage_text`, copied from the books, which are copyrighted |
| `runs/` | ignored | per-question details of each run, which quote the retrieved passages |
