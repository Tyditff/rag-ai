# RAG AI

A local Streamlit app for Vietnamese and English Q&A over documents, webpages, and pasted text. It combines hybrid retrieval, source citations, and answer verification through Ollama. Models and the knowledge base run locally. Network access is used for webpage downloads and initial setup.

## Run locally

Use Python 3.11+ and a running [Ollama](https://ollama.com/download) installation. Run the commands from the repository root, where `requirements.txt` and `rag/` are located. [Vietnamese setup guide for Windows](docs/HUONG_DAN_CHAY.md)

```bash
ollama pull llama3.1:latest
ollama pull embeddinggemma:latest
python -m venv .venv
```

Activate the environment with `.\.venv\Scripts\Activate.ps1` in Windows PowerShell or `source .venv/bin/activate` on macOS or Linux.

```bash
python -m pip install -r requirements.txt
python -m streamlit run rag/app.py --server.address 127.0.0.1
```

Open [http://127.0.0.1:8501](http://127.0.0.1:8501).

## Try the demo

1. Load [Python's virtual environments tutorial](https://docs.python.org/3/tutorial/venv.html).
2. Ask “Which command creates a virtual environment?” and open **Retrieved passages** to inspect the cited excerpt.
3. Ask “How do I activate a virtual environment on Windows?” using the same index. Questions are retrieved independently.
4. Try a question about a fact absent from the page, such as “What is the weather in Bangkok today?” The prompt tells the model to report when the excerpts provide insufficient information.

If a site refuses the download with HTTP 403, open it in your browser. If you can view the page, copy the relevant text, choose **Paste text**, and click **Load text**.

After upgrading an open session, click **Lập chỉ mục lại** to fetch the webpage with the new parser and replace the previous vectors. Queries that name articles, clauses, chapters, or sections use exact metadata when available. **Debug Mode** shows the lookup scopes, parent-child expansion, discarded chunks, and assembled context.

## Use the knowledge base

1. Select **Knowledge base** and upload PDF, DOCX, TXT, Markdown, or XLSX files. Select an existing entry when replacing it with a new file.
2. Click **Lập chỉ mục lại** after adding, replacing, or deleting documents, or changing the embedding model, chunk size, or overlap.
3. Ask a question and expand **Nguồn S…** to see the quotation, original passage, and location. Use **Lọc nguồn** for document, chapter, or article filters.
4. Enable **Debug Mode** for retrieval scores, context, token usage, and verification. Choose a second model and retrieval configuration in the sidebar to run a comparison.

The parsed documents are stored in `.rag_data/knowledge.sqlite3` at the repository root. Set `LOCAL_RAG_DB` to use a different local path. Embeddings and chat history live in the Streamlit session. TXT and Markdown support UTF-8 and BOM-marked UTF-16. Apply OCR to image-only PDFs before uploading.

The app selects EmbeddingGemma when it is installed. Choose BGE-M3 in the sidebar after running `ollama pull bge-m3`, then rebuild the index for the selected embedding model.

Hybrid retrieval combines dense and BM25 rankings with reciprocal rank fusion. It checks topic and audience before expanding a matching parent. Use **Ứng viên retrieval** to set the candidate pool and **Đoạn gửi vào context** to cap final evidence. Debug Mode shows vector, BM25, RRF, topic, scope, and optional reranker stages with provenance and rejection reasons.

To use the local BGE reranker, install `requirements-reranker.txt`. Download `onnx/model_int8.onnx` and `tokenizer.json` from the model repository and place both files in `.rag_data/models/bge-reranker-v2-m3-int8/`. Set `LOCAL_RAG_RERANKER_DIR` to use another directory. Select **bge-reranker-v2-m3-int8** in the sidebar. [ONNX model files](https://huggingface.co/onnx-community/bge-reranker-v2-m3-ONNX/tree/main)

## How it works

1. Requests downloads an HTML or plain-text page, and Beautiful Soup extracts the main content when available. You can also paste page text directly. The app caps the final page body at 8 MiB and the text it indexes at 750,000 characters.
2. Structured passages retain the document name, heading hierarchy, and locations identified during parsing. The index searches smaller chunks and returns the larger source passage for generation.
3. Ollama returns structured claims and evidence. The verification layer validates source IDs, quotes, numeric claims, and basic intervals, then runs a local review when verification is enabled. Unsupported claims can be removed, retried once, or returned as insufficient evidence.

Run this app locally. Webpages rendered entirely by JavaScript or requiring a login may yield little or no readable text.

## Repository layout

| Path | Contents |
|---|---|
| `rag/` | Streamlit entry point and RAG pipeline |
| `benchmarks/` | Benchmark datasets, runners, and scoring |
| [`benchmarks/results/`](benchmarks/results/README.md) | Archived measurements, including failed and partial answers |
| `docs/` | Setup, architecture, audit, and benchmark reports |
| `tests/` | Unit and Streamlit/Ollama integration tests |
| `.rag_data/` | Local database, model files, new benchmark runs, and debug traces |

## Run checks and benchmark

```bash
python -m unittest discover -s tests -p test_rag.py
python -m benchmarks.benchmark_rag --config B
python -m benchmarks.benchmark_rag --config F --split heldout
python -m benchmarks.benchmark_summary
python -m benchmarks.benchmark_semantic --embedding embeddinggemma:latest --answers 6 --output .rag_data/benchmarks/semantic-gemma.json
python -m benchmarks.rag_eval --profile retrieval --embedding embeddinggemma:latest --revision local --output .rag_data/benchmarks/retrieval.jsonl
python -m benchmarks.rag_eval --profile answer --revision local --output .rag_data/benchmarks/answers.jsonl
```

Set `RAG_RUN_INTEGRATION=1` to include the two integration tests with Ollama running. The summary runner reads the archived A–F data by default. To summarize a new run, pass `--input .rag_data/benchmarks/BENCHMARK_RESULTS.jsonl`.

The 110-question evaluation includes a 60-question held-out set from six synthetic domains. See the [benchmark report](docs/BENCHMARK_REPORT.md), [semantic retrieval report](docs/SEMANTIC_RETRIEVAL_REPORT.md), and [A–G replay instructions](docs/ROOT_CAUSE_ANALYSIS.md#tái-chạy) for the data and its limitations.

For implementation and maintenance details, see the [architecture](docs/RAG_ARCHITECTURE.md), [audit](docs/RAG_AUDIT.md), and [changelog](docs/CHANGELOG.md).

## License and attribution

Distributed under [Apache License 2.0](LICENSE). Adapted from the Llama 3.1 Local RAG tutorial by Shubham Saboo and the Awesome LLM Apps contributors. [Attribution](NOTICE) · [Upstream tutorial](https://github.com/Shubhamsaboo/awesome-llm-apps/tree/main/rag_tutorials/llama3.1_local_rag)
