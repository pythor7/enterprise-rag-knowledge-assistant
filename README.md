# Enterprise Knowledge Assistant

**MCA Semester III minor project — Retrieval-Augmented Generation for enterprise knowledge management**

A single-user local Python application with a browser interface. It indexes PDF, TXT and MD files, retrieves ranked passages with source names, and either shows verbatim evidence excerpts or calls a local Ollama LLM for a grounded generated response. No cloud API key is required.

## Architecture

![Application architecture](docs/architecture.png)

## Quick start (recommended, no LLM download)

Use Python 3.10–3.12. Extract the project archive and open a terminal in this repository folder.

```bash
python -m venv .venv
```

Activate the environment:

- Windows PowerShell: `.venv\Scripts\Activate.ps1`
- macOS / Linux: `source .venv/bin/activate`

```bash
python -m pip install -r requirements.txt
python app.py
```

Open **http://127.0.0.1:8501**. Select **Load sample policies**, ask “How often is privileged access reviewed?”, and review the returned passages. The evidence-excerpt mode is retrieval, not generative AI; it is useful for testing the retrieval pipeline without downloading a model.

## Full RAG demo

1. Install [Ollama](https://ollama.com/download) on your own computer.
2. In a terminal, run `ollama pull llama3.2:3b`. Start Ollama if necessary with `ollama serve`; if it is already running, do not start another copy.
3. Run `python app.py`. Load sample documents or upload your own public files.
4. Select **RAG · local Ollama model**, leave the model name as `llama3.2:3b`, and ask a question. The answer is generated from retrieved passages, with source IDs.
5. To use neural retrieval, also install `python -m pip install -r requirements-semantic.txt`, choose **Sentence Transformers + FAISS**, and rebuild the index. The model downloads on first use. Availability and speed depend on hardware and network access.

The default lexical pipeline was tested in the preparation environment. The optional neural and Ollama integrations require local model installation; live generation and neural retrieval were not run there. The generation interface has mock-based unit tests only.

## How the implementation works

- **Ingestion:** pypdf extracts PDF pages, while TXT/MD use UTF-8. Chunks have filename, page where applicable, and ordinal.
- **Chunking:** 120 words per chunk with 25-word overlap. This is a heuristic, not a token guarantee; encoder truncation remains possible.
- **Lexical retrieval:** word and bigram TF-IDF vectors, cosine ranking, score cutoff 0.12.
- **Optional semantic retrieval:** normalized all-MiniLM-L6-v2 embeddings, FAISS IndexFlatIP (exact inner product); score cutoff 0.35. Both cutoffs are heuristic, not calibrated confidence probabilities.
- **Evidence mode:** up to three matching sentences from retrieved chunks; source IDs displayed.
- **RAG mode:** top-k context and question passed to local Ollama; missing or unknown citation marker warning. Marker validation is not factual verification.

## Files

| File | Purpose |
|---|---|
| app.py | Loopback HTTP server and JSON endpoints |
| rag_engine.py | Document ingestion, vector search, response generation |
| web/ | HTML, CSS and JavaScript client |
| sample_documents/ | Five fictional policy documents for safe demonstrations |
| tests/test_cases.json | Twelve answerable and three unrelated questions |
| evaluate.py | Reproducible retrieval and excerpt evaluation; emits CSV and JSON |
| tests/test_engine.py | Unit tests (including mocked model output) |
| tests/smoke_http.py | HTTP integration smoke test against running server |
| docs/ | Architecture and measured test outputs |

## Evaluation

```bash
python -m unittest discover -s tests -v
python evaluate.py
# With app.py running in another terminal:
python tests/smoke_http.py
```

The bundled results are from a small synthetic corpus. Hit@k counts answerable queries with the expected source among the first k returned passages. Phrase matching checks whether the expected phrase occurs in excerpts. Abstention counts unrelated queries with no qualifying retrieval. These are illustrative checks, not general accuracy, LLM quality, a production benchmark, or evidence of business impact.

For your own viva evidence, run the full RAG mode and capture three actual screenshots: indexed knowledge base, generated answer with retrieved passages, and an out-of-scope question. Review each answer against the cited document. Record unexpected outputs honestly rather than assuming all answers pass.

## Security and limitations

Local loopback server for one user, no authentication or document-level permissions. Documents and vectors are held in process memory, not stored in a database. Clear the knowledge base to release the current index; restarting the process also clears it. Do not upload sensitive, personal, employer-owned, client or production data. Scanned PDFs need OCR, which is not implemented. The source prompt and marker checks do not guarantee protection against prompt injection or hallucinations. Production deployment would need identity, permission filtering, secure storage, monitoring, threat testing and human review.

## GitHub submission

Create an empty repository called `enterprise-knowledge-assistant-rag` on your GitHub account. Use public visibility only if your faculty requires or permits it and all content is safe to publish. Otherwise grant faculty access to a private repository.

```bash
git init
git add .
git commit -m "MCA minor project: enterprise knowledge assistant"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/enterprise-knowledge-assistant-rag.git
git push -u origin main
```

Replace YOUR-USERNAME; verify the repository URL and access before submission. Do not include private academic details, reports with enrolment numbers, secrets, or confidential documents in the public code repository. The report is supplied separately. Review and understand the code, follow the university's rules for attribution/AI-assisted work, and use the real plagiarism report from your approved checker.
