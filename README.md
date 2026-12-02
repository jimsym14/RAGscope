# RAGscope

The app behind my B.Sc. thesis at the University of Piraeus. The question: how well do small language models that run on a laptop answer questions about real financial documents, and which retrieval setup helps them most?

It started as the thesis evaluation dashboard. Since then I turned the chat into something I actually use: it shows where each answer came from and how the passages were found.

![Chat answering a question about Apple's 10-K filings, with the quoted sources](docs/images/chat.png)

## What I tested

- **5 local models (3B to 9B):** Llama 3.2 3B, Llama 3.1 8B, Qwen 3.5 9B, DeepSeek-R1 8B and Gemma 4, all running through Ollama.
- **4 RAG setups:** plain dense search, hybrid search with BM25, a cross-encoder reranker, and HyDE.
- **Data:** 103 questions on Apple's 10-K filings from 2016 to 2025, plus 20 adversarial questions that the model should refuse.
- **Scoring:** Ragas metrics (faithfulness, relevancy, context precision and recall) and two LLM judges (GPT-5 Mini and DeepSeek).

## Results

Gemma 4 with the reranker setup (CFG-3) got the best overall score, 0.715. The two judges agreed closely (r = 0.855). The charts come from the thesis, so their labels are in Greek.

![Overall score of each run, per judge](docs/images/overall-scores.png)

![Speed vs. quality: the Pareto front](docs/images/pareto.png)

## The app

**Chat.** Ask about the filings (or your own documents) with a local model. By default it uses the setup that won in the thesis. Each answer has:

- a **RAG trace** that walks through the steps: which company and year it detected, the vector and keyword searches, reranking, and which passages went to the model;
- **sources** as quotes from the filings, with page numbers, and a check that the figures in the answer really appear in them.

![The RAG trace of an answer](docs/images/rag-trace.png)

Answer profiles (analyst, accountant, executive, auditor, investor, or your own) change what the answer focuses on, and you can change the model, context size and search settings from the sidebar.

**Knowledge base.** Upload PDFs, Office files, images or text, rebuild the index, limit the search to some files, and explore the embeddings in 3D.

![Knowledge base page](docs/images/knowledge-base.png)

**Evaluation.** The dashboard with all the thesis results: overview, ablations, reasoning, robustness, case studies, judge comparison and the run registry. This part is in Greek, since it was built for the thesis.

![Evaluation dashboard](docs/images/evaluation.png)

## Running it

You need Python 3.12+ and [Ollama](https://ollama.com) for the chat.

```bash
git lfs pull          # prebuilt Chroma index for the 10-K filings
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
ollama pull llama3.1:8b
streamlit run app.py
```

The evaluation dashboard only reads the stored results, so it works without Ollama or API keys. If the index is missing, the app can rebuild it from the PDFs in `10-K_Filings/`.

Judge API keys are only needed to re-run the experiments. Copy `.env.example` to `.env` and fill them in. The same file can point the app to another data folder or vector store (`RAGSCOPE_DATA_DIR`, `RAGSCOPE_VECTOR_STORE`).

## Project layout

```text
app.py, views/, ui/        Streamlit app
chat_pipeline.py           retrieval and answer generation for the chat
document_pipeline.py       ingestion and indexing
financial_retrieval.py     company/year detection and filing-aware search
evaluation_engine.py       experiment runner
judge_providers.py         LLM judges
adversarial_benchmark.py   refusal test
data/                      questions, stored results, vector index
docs/                      data guide and notes on reproducing the runs
tests/                     unit tests
```

The stored results are what the thesis reports. Running the experiments again needs the same models, enough hardware to run them and judge API keys, and the numbers can vary a bit. See [docs/reproduce_experiments.md](docs/reproduce_experiments.md) and [docs/data.md](docs/data.md).
