# Archon Prompts and Chat Model Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Give the answering graph the messages for its two chat-model calls
(condense a follow-up, write the answer) and the one function that builds the
chat model with thinking off.

**Architecture:** `answering/prompts.py` holds two pure functions that turn
plain values into `[SystemMessage, HumanMessage]`. The rules are module
constants built from `GENERAL_KNOWLEDGE_HEADING`. `answering/chat_model.py` is
the langchain-ollama wrapper: `build_chat_model(...) -> BaseChatModel`, the
only module that may import `langchain_ollama`.

**Tech Stack:** Python 3.14, `langchain-core` messages and `BaseChatModel`,
and `langchain-ollama` `ChatOllama`, all already in `pyproject.toml`. pytest;
`httpx` (already a dependency) for the integration test's Ollama probe. No new
dependencies.

**Spec:** `docs/superpowers/specs/2026-12-13-archon-prompts-design.md`. It
narrows the parent plan's Task 11
(`docs/superpowers/plans/2026-12-11-archon-rag.md`). Read the spec and
`CONTEXT.md` first. The spec's "Answer prompt" and "Condense prompt" sections
hold the rules and the draft wording.

## Global Constraints

- **Signatures:**
  - `condense_messages(question: str, history: Sequence[ChatTurn]) -> list[BaseMessage]`
  - `answer_messages(question: str, sources: Sequence[Source]) -> list[BaseMessage]`
  - `build_chat_model(model_name: str, base_url: str, context_window_tokens: int) -> BaseChatModel`
- **Both prompt builders return exactly `[SystemMessage(rules),
  HumanMessage(material)]`.** The rules are constants and never vary per
  call.
- **The heading comes from `GENERAL_KNOWLEDGE_HEADING`**, written in the rules
  as `## General knowledge — not from your books`. Never retype it.
- **Source block:** `[{source.number}] {chunk.heading_path}\n{chunk.text}`,
  with blocks joined by a blank line in the order given, then the question
  last.
- **No sources line:** `Passages: none — the books have nothing on this
  question.`
- **History:** turns are labeled `User:` / `Assistant:` in order. Assistant
  turns are cut to `ASSISTANT_TURN_CHARACTER_LIMIT = 1500` characters plus
  `…`, and user turns are kept whole. With empty history, the transcript is
  left out.
- **Chat model:** `ChatOllama(model=model_name, base_url=base_url,
  reasoning=False, num_ctx=context_window_tokens,
  temperature=ANSWER_TEMPERATURE)`, with `ANSWER_TEMPERATURE = 0.2`.
  `validate_model_on_init`, `num_predict` and `keep_alive` are left unset.
- **Pure prompts:** no I/O, settings or logging in `prompts.py`. The wrapper
  takes plain values, never `Settings`.
- **Tests use handwritten chunks**, never book text.
- **Python 3.14 syntax**, no `from __future__ import annotations`. Names come
  from `CONTEXT.md`. Inside the prompt text, "passage" is allowed; in code it
  is **source**.
- **Clean code:** load the `clean-code` skill before writing `src/`.
- **Review before commit:** run the `clean-code-reviewer` agent on the staged
  change, fix what holds up, then commit.
- **Gate:** run `make check` once per commit, after `git add` (coverage ≥ 80%;
  `prompts.py` and `chat_model.py` at 100%). While iterating, run only the
  task's test file.
- **Branch:** `feat/prompts-chat-model`, already created from `main`. The spec
  and this plan are uncommitted on it; Task 2 commits them.

## Review Focus

1. **Source numbers that are not 1..n** (for example 2 and 5 after a
   filter): the blocks must show `[2]` and `[5]`, otherwise the model's
   citations point at the wrong reference. This is pinned in Task 1.
2. **A very long past answer in the history:** it must be cut, otherwise
   condense overflows the context window. Pinned in Task 1.
3. **An empty source list:** the prompt must still be well formed and ask for
   general knowledge only. Pinned in Task 1.
4. **`reasoning` left at `None`:** `<think>` tags would leak into the
   answer. Pinned in Task 2, by a unit test and the integration test.
5. **Building the model when Ollama is down:** it must not raise, because
   services are built at API start. Pinned in Task 2, where the unit test
   runs with no server.

---

## File Structure

```
src/archon/answering/
  prompts.py       condense_messages(), answer_messages() + rule constants  (Task 1)
  chat_model.py    build_chat_model(), ANSWER_TEMPERATURE                    (Task 2)
tests/answering/
  test_prompts.py                                                            (Task 1)
  test_chat_model.py                                                         (Task 2)
pyproject.toml     protected contract for langchain_ollama                   (Task 2)
```

---

### Task 1: Prompts

**Files:**
- Create: `src/archon/answering/prompts.py`
- Test: `tests/answering/test_prompts.py`

**Interfaces:**
- Consumes: `ChatTurn` and `GENERAL_KNOWLEDGE_HEADING` from `answer.py`;
  `Source` from `sources.py`; `Chunk` and `Location` (for the test helper,
  shaped like `make_source` in `tests/answering/test_assembly.py`).
- Produces: `condense_messages`, `answer_messages`,
  `ASSISTANT_TURN_CHARACTER_LIMIT` (Task 12 calls the two functions).

- [ ] **Step 1: Write the failing tests** in `tests/answering/test_prompts.py`.
  Helpers: `make_source(number)`, which gives text `f"Passage {number}."` and
  a heading path like `"DDIA › 1. Chapter 1"`, and `texts(messages)`, which
  returns `(system.content, human.content)`.

```python
HEADING_LINE = f"## {GENERAL_KNOWLEDGE_HEADING}"

def test_answer_prompt_numbers_sources_and_names_heading() -> None:
    sources = [make_source(1), make_source(2)]
    system, human = texts(answer_messages("How does Raft elect?", sources))
    first = f"[1] {sources[0].chunk.heading_path}\n{sources[0].chunk.text}"
    second = f"[2] {sources[1].chunk.heading_path}\n{sources[1].chunk.text}"
    assert f"{first}\n\n{second}" in human
    assert HEADING_LINE in system

def test_answer_prompt_with_no_sources_requests_general_section_only() -> None:
    system, human = texts(answer_messages("What is Paxos?", []))
    assert "Passages: none — the books have nothing on this question." in human
    assert re.search(r"\[\d+\]", human) is None
    assert "If there are no passages, write only that section." in system

def test_answer_prompt_uses_source_numbers_not_positions() -> None:
    _, human = texts(answer_messages("Q?", [make_source(2), make_source(5)]))
    assert "[2] " in human and "[5] " in human and "[1] " not in human

def test_answer_prompt_forbids_titles_and_grouped_citations() -> None:
    system, _ = texts(answer_messages("Q?", [make_source(1)]))
    assert "Never write book titles, chapter names or page numbers" in system
    assert "[1][3], never [1, 3]" in system

def test_question_comes_after_the_sources() -> None:
    _, human = texts(answer_messages("How does Raft elect?", [make_source(1)]))
    assert human.endswith("Question: How does Raft elect?")
    assert human.index("[1] ") < human.index("Question:")

def test_condense_prompt_includes_history_turns() -> None:
    history = [ChatTurn(role="user", content="What is Raft?"),
               ChatTurn(role="assistant", content="A consensus algorithm [1].")]
    _, human = texts(condense_messages("How does it elect?", history))
    assert human.index("User: What is Raft?") < human.index(
        "Assistant: A consensus algorithm [1].") < human.index(
        "Follow-up question: How does it elect?")

def test_long_assistant_turn_is_cut() -> None:
    long_text = "x" * 5000
    history = [ChatTurn(role="user", content=long_text),
               ChatTurn(role="assistant", content=long_text)]
    _, human = texts(condense_messages("And then?", history))
    assert f"User: {long_text}" in human
    assert f"Assistant: {'x' * ASSISTANT_TURN_CHARACTER_LIMIT}…\n" in human

def test_condense_prompt_without_history_has_no_transcript() -> None:
    _, human = texts(condense_messages("What is Raft?", []))
    assert human == "Follow-up question: What is Raft?"

@pytest.mark.parametrize("messages", [
    answer_messages("Q?", []), condense_messages("Q?", [])], ids=["answer", "condense"])
def test_messages_are_system_then_human(messages: list[BaseMessage]) -> None:
    assert [type(m) for m in messages] == [SystemMessage, HumanMessage]
```

  The exact strings in the asserts fix the human-message layout from the
  spec: `Passages:\n\n<blocks>\n\nQuestion: <q>` and
  `Conversation:\n\n<turns joined by a blank line>\n\nFollow-up question: <q>`.
  Assert key phrases from the system rules exactly as the spec's draft wording
  has them. The test file is not formatted by hand: run `make format`.

- [ ] **Step 2: Run it and watch it fail**

  Run: `uv run pytest tests/answering/test_prompts.py --no-cov -q`
  Expected: collection error, `ModuleNotFoundError: archon.answering.prompts`.

- [ ] **Step 3: Implement `src/archon/answering/prompts.py`.**
  - Module docstring.
  - Constants: `ASSISTANT_TURN_CHARACTER_LIMIT`, `ANSWER_RULES` and
    `CONDENSE_RULES`. Take their text from the spec's draft wording, with the
    heading line interpolated from `GENERAL_KNOWLEDGE_HEADING`.
  - The two public functions, then their private helpers in stepdown order: a
    source block, the passages section, a transcript line, and cutting an
    assistant turn.
  - Import `langchain_core.messages` at runtime. Put type-only imports
    (`Sequence`, `Source`, `ChatTurn` when used only in annotations) under
    `TYPE_CHECKING`, as in `reranker.py`.

- [ ] **Step 4: Run it and watch it pass**

  Run: `uv run pytest tests/answering/test_prompts.py --no-cov -q`
  Expected: all tests pass (10, counting the two parametrized cases).

- [ ] **Step 5: Review, gate, commit**

  `git add src/archon/answering/prompts.py tests/answering/test_prompts.py`,
  run the clean-code-reviewer on the staged change, fix what holds up, re-run
  the tests, then run `make check` (Expected: all hooks pass).

```bash
git commit -m "feat(answering): condense and answer prompts"
```

---

### Task 2: Chat model, import contract, docs

**Files:**
- Create: `src/archon/answering/chat_model.py`
- Test: `tests/answering/test_chat_model.py`
- Modify: `pyproject.toml` (append the contract after the sentence-transformers one)
- Modify: `docs/superpowers/plans/2026-12-11-archon-rag.md` (Task 11),
  `docs/superpowers/specs/2026-12-11-archon-rag-design.md` ("Answering a
  question" step 1)

**Interfaces:**
- Consumes: nothing from Task 1.
- Produces: `build_chat_model(model_name, base_url, context_window_tokens) ->
  BaseChatModel` and `ANSWER_TEMPERATURE` (Task 12's
  `build_answering_services` calls it with `settings.chat_model`,
  `settings.ollama_base_url` and `settings.context_window_tokens`).

- [ ] **Step 1: Write the failing tests** in `tests/answering/test_chat_model.py`

```python
def test_chat_model_has_reasoning_off_and_context_window() -> None:
    model = build_chat_model("qwen3.5:9b", "http://localhost:1", 16384)  # nothing listens there
    assert isinstance(model, BaseChatModel)
    assert isinstance(model, ChatOllama)  # the test may import the wrapped library
    assert model.reasoning is False
    assert model.num_ctx == 16384
    assert model.temperature == ANSWER_TEMPERATURE
    assert model.model == "qwen3.5:9b"
    assert model.base_url == "http://localhost:1"

@pytest.mark.integration
def test_real_chat_model_answers_without_thinking(chat_model: BaseChatModel) -> None:
    reply = chat_model.invoke("Name one consensus algorithm. Reply in one short sentence.")
    assert str(reply.content).strip()
    assert "<think>" not in str(reply.content)
    assert "reasoning_content" not in reply.additional_kwargs
```

  The `chat_model` fixture lives in the test module. It reads `Settings(_env_file=None)`
  defaults for the model name and URL. It probes `GET {base_url}/api/tags`
  with `httpx` (1-second timeout), and calls `pytest.skip` when Ollama is
  unreachable or the model is not in the listed `models[].name`. Otherwise it
  returns `build_chat_model(...)` with `context_window_tokens=4096`, which is
  enough for one sentence. (Importing `ChatOllama` in a test is fine: the
  protected contract covers `src/archon` only.)

- [ ] **Step 2: Run it and watch it fail**

  Run: `uv run pytest tests/answering/test_chat_model.py --no-cov -q -m "not integration"`
  Expected: collection error, `ModuleNotFoundError: archon.answering.chat_model`.

- [ ] **Step 3: Implement `src/archon/answering/chat_model.py`.** Write a
  module docstring, `ANSWER_TEMPERATURE = 0.2`, and `build_chat_model`
  returning the `ChatOllama` from Global Constraints. Each argument that is
  not obvious gets a one-line *why* comment: `reasoning=False` (Qwen3.5
  thinking, and why `None` is not enough), and unset `num_predict` (no cap
  on long answers). The return type is `BaseChatModel`.

- [ ] **Step 4: Run it and watch it pass**

  Run: `uv run pytest tests/answering/test_chat_model.py --no-cov -q -m "not integration"`
  Expected: 1 passed.
  Then: `uv run pytest tests/answering/test_chat_model.py --no-cov -q -m integration`
  Expected: 1 passed with Ollama running and `qwen3.5:9b` pulled, otherwise 1
  skipped. Report which happened.

- [ ] **Step 5: Add the import contract** to `pyproject.toml`:

```toml
[[tool.importlinter.contracts]]
name = "Only chat_model imports langchain-ollama"
type = "protected"
protected_modules = ["langchain_ollama"]
allowed_importers = ["archon.answering.chat_model"]
```

  Run: `uv run lint-imports`
  Expected: every contract KEPT, the new one included.

- [ ] **Step 6: Sync the docs** (spec, "Docs to sync"):
  - Parent plan, Task 11: replace the body with "Done by
    `docs/superpowers/plans/2026-12-13-archon-prompts.md` (spec:
    `docs/superpowers/specs/2026-12-13-archon-prompts-design.md`)". Keep the
    Interfaces block, and add `ASSISTANT_TURN_CHARACTER_LIMIT`, the
    no-sources line and the integration test.
  - Parent design, "Answering a question" step 1: add "past answers are cut
    to their opening before they go to condense".

- [ ] **Step 7: Review, gate, commit**

  `git add` the chat-model module and its test, `pyproject.toml`, both
  synced docs, this plan and the spec. Run the clean-code-reviewer on the
  staged `src/` change, fix what holds up, then run `make check` (Expected:
  all hooks pass).

```bash
git commit -m "feat(answering): chat model with thinking off; prompts spec and plan"
```

---

## Finish

Push, open a PR, wait for CI, merge, pull `main`, delete the branch locally
and on the remote (user CLAUDE.md branch flow), but only when the owner asks.
