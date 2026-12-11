# Local Document RAG

A Streamlit app for Vietnamese and English Q&A over internal documents, webpages, and pasted text. Models and the knowledge base run locally. Network access is used for webpage downloads and initial setup.

## Run locally

Use Python 3.11+ and a running [Ollama](https://ollama.com/download) installation. Run the commands from `rag_tutorials/llama3.1_local_rag` in your checkout.

```bash
ollama pull llama3.1
ollama pull embeddinggemma
python -m venv .venv
```

Activate the environment with `.\.venv\Scripts\Activate.ps1` in Windows PowerShell or `source .venv/bin/activate` on macOS or Linux.

```bash
python -m pip install -r requirements.txt
python -m streamlit run llama3.1_local_rag.py --server.address 127.0.0.1
```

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

The parsed documents are stored in `.rag_data/knowledge.sqlite3` next to the app. Set `LOCAL_RAG_DB` to use a different local path. Embeddings and chat history live in the Streamlit session. TXT and Markdown support UTF-8 and BOM-marked UTF-16. Apply OCR to image-only PDFs before uploading.

The app selects EmbeddingGemma when it is installed. Choose BGE-M3 in the sidebar after running `ollama pull bge-m3`, then rebuild the index for the selected embedding model.

Hybrid retrieval combines dense and BM25 rankings with reciprocal rank fusion. It checks topic and audience before expanding a matching parent. Use **Ứng viên retrieval** to set the candidate pool and **Đoạn gửi vào context** to cap final evidence. Debug Mode shows vector, BM25, RRF, topic, scope, and optional reranker stages with provenance and rejection reasons.

To use the local BGE reranker, install `requirements-reranker.txt`. Download `onnx/model_int8.onnx` and `tokenizer.json` from the model repository and place both files in `.rag_data/models/bge-reranker-v2-m3-int8/`. Set `LOCAL_RAG_RERANKER_DIR` to use another directory. Select **bge-reranker-v2-m3-int8** in the sidebar. [ONNX model files](https://huggingface.co/onnx-community/bge-reranker-v2-m3-ONNX/tree/main)

## How it works

1. Requests downloads an HTML or plain-text page, and Beautiful Soup extracts the main content when available. You can also paste page text directly. The app caps the final page body at 8 MiB and the text it indexes at 750,000 characters.
2. Structured passages retain the document name, heading hierarchy, and locations identified during parsing. The index searches smaller chunks and returns the larger source passage for generation.
3. Ollama returns structured claims and evidence. The verification layer validates source IDs, quotes, numeric claims, and basic intervals, then runs a local review when verification is enabled. Unsupported claims can be removed, retried once, or returned as insufficient evidence.

Run this app locally. Webpages rendered entirely by JavaScript or requiring a login may yield little or no readable text.

## Run checks and benchmark

```bash
python -m unittest discover -s . -p test_rag.py
python benchmark_rag.py --config B
python benchmark_rag.py --config F --split heldout
python benchmark_summary.py
python benchmark_semantic.py --embedding embeddinggemma:latest --answers 6 --output semantic-gemma.json
python benchmark_semantic.py --embedding bge-m3:latest --bge-reranker --answers 6 --output semantic-bge.json
python rag_eval.py --profile retrieval --revision local --output .rag_data/retrieval.jsonl
python rag_eval.py --profile answer --revision local --output .rag_data/answers.jsonl
python rag_ablation.py --legal-html .rag_data/article-regression-source.html --output .rag_data/ablation.json
```

The [semantic retrieval report](SEMANTIC_RETRIEVAL_REPORT.md) includes Top 50 traces and local model ablations. The [audit](RAG_AUDIT.md), [architecture](RAG_ARCHITECTURE.md), [prior benchmark](BENCHMARK_REPORT.md), and [changelog](CHANGELOG.md) document the rest of the pipeline.

The current 110-question evaluation uses the old questions for development and a new 60-question held-out set from six synthetic domains. The A–G replay uses the supplied public legal HTML snapshot and a reconstructed incident fixture. The replay documentation identifies the original stage failures and links to the local traces. [Root cause analysis](ROOT_CAUSE_ANALYSIS.md)

Based on the Llama 3.1 Local RAG tutorial from [Awesome LLM Apps](https://github.com/Shubhamsaboo/awesome-llm-apps/tree/main/rag_tutorials/llama3.1_local_rag).
