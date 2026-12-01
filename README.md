# RAGscope

The app behind my B.Sc. thesis at the University of Piraeus. The question: how well do small language models that run on a laptop answer questions about real financial documents, and which retrieval setup helps them most?

![RAGscope chat answering a question about Apple's 10-K filings, with sources](docs/images/chat.png)

## What I tested

- **5 local models (3B to 9B):** Llama 3.2 3B, Llama 3.1 8B, Qwen 3.5 9B, DeepSeek-R1 8B and Gemma 4, all running through Ollama.
- **4 RAG setups:** plain dense search, hybrid search with BM25, a cross-encoder reranker, and HyDE.
- **Data:** 103 questions on Apple's 10-K filings from 2016 to 2025, plus 20 adversarial questions that the model should refuse.
- **Scoring:** Ragas metrics (faithfulness, relevancy, context precision and recall) and two LLM judges (GPT-5 Mini and DeepSeek).

## Results

Gemma 4 with the reranker setup (CFG-3) got the best overall score, 0.715. The two judges agreed closely (r = 0.855). The charts come from the thesis, so their labels are in Greek.

![Overall score of each run, per judge](docs/images/overall-scores.png)

![Speed vs. quality: the Pareto front](docs/images/pareto.png)

## What's in the app

- **Evaluation:** the dashboard with all stored results: overview, ablations, reasoning, robustness, case studies and judge comparison. The interface is in Greek, since it was built for the thesis.
- **Chat:** ask questions about the 10-K PDFs (or your own) with a local model.
- **Vector Visualizer:** look at the document embeddings.

## Run the dashboard

The dashboard only reads the saved results, so you don't need Ollama, models or API keys for it.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Run the chat

```bash
pip install -r requirements-rag.txt
ollama pull llama3.1:8b
git lfs pull    # prebuilt Chroma index; if it's missing the app rebuilds it from the PDFs
streamlit run app.py
```

## Project layout

```text
app.py, views/, ui/        Streamlit app
document_pipeline.py       PDF ingestion and RAG chat
evaluation_engine.py       experiment runner
judge_providers.py         LLM judges (optional, needs API keys in .env)
adversarial_benchmark.py   refusal test
data/                      questions and stored results
docs/                      data guide and notes on reproducing the runs
tests/                     unit tests
```

The stored results are what the thesis reports. Running the experiments again needs the same models, enough local hardware to run them, and judge API keys, and results can vary a bit. See [docs/reproduce_experiments.md](docs/reproduce_experiments.md) and [docs/data.md](docs/data.md) for details.
