# Archon prompts and chat model — design (plan Task 11)

Parent design: `docs/superpowers/specs/2026-12-11-archon-rag-design.md`
("Answering a question" steps 1, 4 and 6; "Streaming and coverage"; "Code
architecture"). Plan task: `docs/superpowers/plans/2026-12-11-archon-rag.md`,
"Task 11: Prompts and chat model". Answer model and assembly:
`docs/superpowers/specs/2026-12-13-archon-answer-design.md`. Vocabulary:
`CONTEXT.md` (**Question**, **Standalone question**, **Source**,
**Citation**, **General-knowledge section**, **Book part**). The parent
design and plan still apply; this document narrows them and records where it
departs from them.

The owner asked for the calls to be made by the builder. Every decision below
is *my call* unless marked otherwise.

## Intent

The answering graph (Task 12) makes two kinds of call to the chat model. The
first rewrites a follow-up into a **standalone question**. The second writes
the answer from numbered **sources**. This task provides the messages for
both calls and the one function that builds the chat model.

The answer prompt is the first line of defence for the design's two
anti-goals. It asks the model to cite only by `[n]` and to put whatever the
books do not cover under the general-knowledge heading. Assembly (Task 10) is
the second line: it fixes what the model gets wrong. So the prompt aims to
make assembly's job rare, and nothing breaks when the model ignores it.

Done means:

- `answer_messages` and `condense_messages` return LangChain messages ready
  for `BaseChatModel.astream` / `ainvoke`.
- `build_chat_model` returns a chat model with thinking off and the
  configured context window, built without contacting Ollama.

## Goals

- `src/archon/answering/prompts.py`: pure functions from plain values to
  `list[BaseMessage]`. No I/O, no settings, no model.
- `src/archon/answering/chat_model.py`: the langchain-ollama wrapper, the only
  module that imports `langchain_ollama`.
- The rest of the code sees only `BaseChatModel`, so a vLLM or cloud model
  can replace Ollama later by changing this one module.

## Non-goals

- **Choosing which history turns to send.** The graph (Task 12) passes the
  last `history_turns` turns. `condense_messages` uses what it is given.
- **Parsing the condense output.** The graph strips the reply and uses it as
  the standalone question.
- **Retries, timeouts, and errors when Ollama is down.** Task 14 turns a
  failed call into an `error` event.
- **Structured output.** The answer streams as plain Markdown (parent
  design, "Streaming and coverage").
- **Tuning prompt wording against real answers.** The evaluation (Task 18)
  measures how well the wording works. This task fixes only the rules that the
  tests pin.

## Interface

### `src/archon/answering/prompts.py`

```python
def condense_messages(question: str, history: Sequence[ChatTurn]) -> list[BaseMessage]
def answer_messages(question: str, sources: Sequence[Source]) -> list[BaseMessage]
```

Both functions return `[SystemMessage(rules), HumanMessage(material)]`, from
`langchain_core.messages`. The rules are module constants. The heading inside
them comes from `GENERAL_KNOWLEDGE_HEADING` in `answer.py`, so the prompt and
assembly cannot drift apart. The rules never change between calls; only the
human message carries the question, the sources and the history.

### `src/archon/answering/chat_model.py`

```python
def build_chat_model(
    model_name: str, base_url: str, context_window_tokens: int
) -> BaseChatModel
```

It returns `ChatOllama(model=model_name, base_url=base_url, reasoning=False,
num_ctx=context_window_tokens, temperature=ANSWER_TEMPERATURE)`, where
`ANSWER_TEMPERATURE = 0.2` is a named constant.

- `reasoning=False` turns Qwen3.5's thinking mode off. The installed
  langchain-ollama documents `False` as "the model will not perform any
  reasoning". `None` would leave `<think>` tags inside the answer text.
- `validate_model_on_init` stays `False`, its default, so building the model
  never contacts Ollama. Tests and `build_answering_services` (Task 12) then
  run with Ollama down. A model that has not been pulled fails at the first
  call, and Task 14 turns that into an `error` event.
- `num_predict` stays unset: Ollama's default is no limit (`-1`). A long
  synthesis must never be cut at a token cap. The only limit is the context
  window. (The installed docstring says "Default: 128", which is out of date
  for current Ollama. The integration test below catches a short cap.)
- `keep_alive` and the other sampling options stay at Ollama's defaults.
- One model serves both calls. Condensing at temperature 0.2 is fine for a
  one-line rewrite, and a second model object would buy nothing.

## Answer prompt

### System message (the rules)

The rules the plan requires, and the tests pin each one by a key phrase:

1. Answer as a long, structured Markdown synthesis that draws on several
   sources where they apply. Use headings and lists where they help.
2. After every claim taken from source *n*, cite `[n]`. Cite each source on
   its own (`[1][3]`, not `[1, 3]`).
3. Never write book titles, chapter names or page numbers; the app adds the
   references.
4. Use only the sources for the cited part. When the sources do not cover the
   whole question, or only part of it, say so plainly in the book part. Then
   end with a section headed exactly `## General knowledge — not from your
   books`, written from general knowledge, with no citations.
5. Any claim that does not come from a source goes in that section, not in the
   book part. (This serves the answer spec's non-goal "Finding uncited
   sentences": the prompt asks, and the evaluation measures.)
6. When there are no sources, write only that section.

Draft wording (the builder may tune phrasing, but not the rules):

```text
You answer backend-engineering questions from passages of the owner's books.

Write a long, structured Markdown answer that brings the passages together.
Use headings and lists where they help.

After every claim taken from a passage, cite it by its number in square
brackets, like [2]. Cite each passage on its own: [1][3], never [1, 3].
Never write book titles, chapter names or page numbers; the app adds the
references.

Use only the passages for the cited part of the answer. If the passages do not
cover the whole question, say plainly what they do not cover. Then end with a
section headed exactly:

## General knowledge — not from your books

and answer the rest there from general knowledge, with no citations. Anything
not taken from a passage belongs in that section.

If there are no passages, write only that section.
```

"Passage" is used in the prompt itself because it is plainer for the model
than "source". In code and tests, the term stays **Source**.

### Human message (the material)

Sources come first, then the question. A model reads its instructions better
when the question comes last, nearest to where it starts writing.

```text
Passages:

[1] DDIA › 5. Replication › Leaders and Followers
<chunk text>

[2] …

Question: <question>
```

- Each source is written as `[n] {heading_path}\n{text}`, where `n` is
  `Source.number`, not its position in the list. The sources are joined by a
  blank line, in the order given.
- The heading path names the book and the chapter. It helps the model link
  passages together. Rule 3 keeps those names out of the answer, and the
  heading path already sits beside the chunk's text in the stored
  contextualized text.
- **No sources:** the material is a single line, `Passages: none — the books
  have nothing on this question.`, followed by the question. Combined with
  rule 6, the model writes only the general-knowledge section. Assembly
  handles the result whatever it writes: it becomes *not covered*.
- Chunk text is passed through as it is. Brackets inside a book's text (such as
  `items[1]`) may lead the model to copy one, and assembly handles that.

## Condense prompt

### System message

```text
Rewrite the follow-up question so it can be understood without the
conversation: replace pronouns and references like "it" or "that approach"
with what they mean. Keep the question's language and intent. Do not answer
it. If it already stands alone, return it unchanged. Reply with the question
only.
```

### Human message

```text
Conversation:

User: <content>

Assistant: <content>

…

Follow-up question: <question>
```

- The turns are written as one transcript, not as separate chat messages. The
  model is asked to rewrite the follow-up, not to continue the chat, and real
  turns would tempt it to answer.
- The turns are labeled `User:` and `Assistant:`, in the order given.
- **Each assistant turn is cut to its first `ASSISTANT_TURN_CHARACTER_LIMIT =
  1500` characters**, with `…` added when it was cut. A past answer can run to
  thousands of tokens of synthesis and references. The rewrite needs only its
  topic, and four full answers would crowd out the context window. User turns
  are short and kept whole.
- **Empty history:** the transcript is left out entirely. The graph skips
  condense when there is no history, so this case only has to be well formed.

## Import contracts

- `prompts.py` imports `answer.py` (`ChatTurn`, `GENERAL_KNOWLEDGE_HEADING`)
  and `sources.py`. It sits on the `(prompts) | (assembly) | (services)` line
  above them, so the existing contract allows this.
- Add the plan's protected contract:

  ```toml
  [[tool.importlinter.contracts]]
  name = "Only chat_model imports langchain-ollama"
  type = "protected"
  protected_modules = ["langchain_ollama"]
  allowed_importers = ["archon.answering.chat_model"]
  ```

- `langchain_core` is not wrapped. It is the provider-neutral interface
  (`BaseChatModel`, messages) that the design picked on purpose.

## Testing

Test-first, per `CLAUDE.md`. The sources are built from small handwritten
`Chunk`s, never from real book text.

`tests/answering/test_prompts.py`, the plan's tests:

- `test_answer_prompt_numbers_sources_and_names_heading`: two sources numbered
  1 and 2. The human message contains `[1] {heading_path}\n{text}` and the
  same for `[2]`, in that order, followed by the question. The system message
  contains the heading line `## General knowledge — not from your books`.
- `test_answer_prompt_with_no_sources_requests_general_section_only`: the
  human message has no `[n]` block and does have the "none" line. The system
  message contains the "write only that section" rule.
- `test_condense_prompt_includes_history_turns`: two turns appear as `User:` /
  `Assistant:` lines in order, followed by the follow-up question.

and from this spec:

- `test_answer_prompt_uses_source_numbers_not_positions`: sources numbered 2
  and 5 are written as `[2]` and `[5]`.
- `test_answer_prompt_forbids_titles_and_grouped_citations`: the system
  message names book titles and page numbers as forbidden and shows `[1][3]`.
- `test_question_comes_after_the_sources`.
- `test_long_assistant_turn_is_cut`: a 5000-character assistant turn arrives
  as its first 1500 characters plus `…`. A user turn of the same length
  arrives whole.
- `test_messages_are_system_then_human` (one test for both builders,
  parametrized).

`tests/answering/test_chat_model.py`:

- `test_chat_model_has_reasoning_off_and_context_window` (the plan's test):
  build the model and check that `isinstance(model, BaseChatModel)`, and that
  `reasoning is False`, `num_ctx`, `temperature`, `model` and `base_url` hold
  the values passed or the constant. Building it contacts nothing.
- `test_real_chat_model_answers_without_thinking`, marked `integration` and
  skipped when Ollama or the model is missing. It sends one short real prompt
  and checks that the reply is non-empty, has no `<think>`, and has no
  `reasoning_content` in `additional_kwargs`. This is the one check that
  `reasoning=False` really turns thinking off on Qwen3.5.

## Left to the builder

- Prompt phrasing within the rules above.
- Names of private helpers (such as the one that writes a source block).
- How the integration test detects a missing model (for example, catching the
  error from the first call and calling `pytest.skip`).

## Docs to sync in the same change

- Parent plan, Task 11: point to this spec and its plan, as Tasks 9 and 10 do,
  and list the extra tests and `ASSISTANT_TURN_CHARACTER_LIMIT`.
- Parent design, "Answering a question" step 1: note that past answers are
  cut before they go to condense.
- `CONTEXT.md`: no new terms.
