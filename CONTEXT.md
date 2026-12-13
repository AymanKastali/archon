# Archon — ubiquitous language

Every name in code, tests, prompts and docs uses these terms with exactly these
meanings. If a new concept is hard to name, settle the name here first.

## Library side (ingestion)

| Term | Meaning | Avoid |
|---|---|---|
| **Book** | One reference PDF the owner supplied, identified by its title. | document, file, source |
| **Library** | The set of all ingested books. | corpus, collection, knowledge base |
| **Ingestion** | Turning books into searchable chunks: parse, chunk, embed, store. | indexing, loading |
| **Not added** | A book in the folder that ingestion left out of the library: it has no text layer or cannot be read. An earlier complete version, if any, stays. | rejected, failed |
| **Fingerprint** | SHA-256 of a book's file; an unchanged fingerprint means the book is skipped on re-ingestion. | hash, checksum |
| **Chunk** | A contiguous passage of one book, cut along the book's own structure, stored with its location. | node, split, document, segment |
| **Heading path** | `Book › Chapter › Section` prefixed to a chunk's text before embedding and keyword indexing. | breadcrumb, context header |
| **Contextualized text** | A chunk's heading path, a blank line, then its text; what is embedded and keyword-indexed. | enriched text |
| **Location** | Where a chunk sits: book title, chapter, section, and the page range as positions and as printed page numbers. | metadata (too vague) |
| **Printed page number** | The number printed on a page, as the PDF's page labels give it; what references show. | page label |
| **Page position** | A page's 1-based position in the file; used for ordering and matching, never shown. | page index |

## Question side (answering)

| Term | Meaning | Avoid |
|---|---|---|
| **Question** | What the owner typed. | query, prompt, input |
| **Asked question** | A question as sent to be answered: the question, the chat history sent along, and optionally the books to answer from. | request, ask request |
| **Standalone question** | A follow-up question rewritten so it makes sense without chat history. | condensed query |
| **Candidate** | A chunk returned by hybrid search, before reranking. | hit, result |
| **Hybrid search** | Dense (meaning) search and BM25 (keyword) search run together and merged with Reciprocal Rank Fusion. | retrieval (use for the whole stage only) |
| **Rerank** | Re-scoring candidates with the cross-encoder and keeping the best few. | filter |
| **Source** | A reranked chunk handed to the model, numbered `[1]`, `[2]`, … | context, evidence |
| **Citation** | A `[n]` marker in the answer pointing at source *n*. | reference (that is the bottom list) |
| **Reference** | One entry in the list under the answer, built by the app from a cited source's location — never written by the model. | citation, footnote |
| **Answer** | The model's synthesized text plus its references. | response, completion |
| **Coverage** | Whether the sources cover the question: *covered*, *partially covered*, *not covered*. | grounded flag |
| **General-knowledge section** | The clearly labeled part of an answer that is not from the books; never carries citations. | fallback, hallucination |
| **Book part** | The part of an answer above the general-knowledge section; the only part whose citations become references. | cited part |

## Chats

| Term | Meaning | Avoid |
|---|---|---|
| **Chat** | A titled, saved conversation: the exchanges asked in it, in order. | conversation, thread, session |
| **Exchange** | One question asked in a chat together with its final answer; the unit a chat saves. | turn (a chat turn is one message), message, entry |
| **Chat turn** | One message of the history handed to answering: a question (`user`) or an answer's text (`assistant`). | exchange |
| **Chat question** | A question as the chat UI sends it: the chat it is asked in, the question, and optionally the books. The API turns it into an asked question. | request |
| **Chat title** | A chat's name in the sidebar: its first question, shortened, until the owner renames it. | name, label |

## Quality side

| Term | Meaning | Avoid |
|---|---|---|
| **Golden set** | Hand-reviewed questions with their expected source passages, used for evaluation. | test data, benchmark |
| **Retrieval metrics** | Hit rate@k, MRR, nDCG@k — scored without an LLM judge. | |
| **Answer metrics** | Faithfulness, answer relevancy, contextual precision/recall — scored by DeepEval with a judge model. | |
| **Expected passage** | A book and page-position range a golden question's answer is found on. | ground truth chunk |
| **Golden question** | One entry of the golden set: question, expected answer, expected passages, and whether the books cover it. | test case, sample |
| **Draft golden set** | Machine-drafted golden questions awaiting the owner's review; never scored. | |
| **Pipeline variant** | A named setting of search mode and reranking that the evaluation compares. | config, experiment |
| **Judge model** | The chat model DeepEval uses to score answers. | evaluator, grader |
| **Abstention** | Answering *not covered* to a question the books do not cover. | refusal |
| **Citation hit rate** | Share of covered questions whose answer cites at least one source on an expected passage. | |
| **Trace** | The Langfuse record of one question's journey through the pipeline. | log |
| **Log event** | One thing a command reports while it works: an event name plus named fields, written to standard error. | log message, print |
