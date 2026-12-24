# Local RAG Comparison

Compares five RAG methods, plus a no-RAG baseline, on the same documents and questions. The answering, embedding, reranking and judge models all run locally with [Ollama](https://ollama.com) and PyTorch.

<img src="https://silverstone1903.github.io/images/rag_compare_methods_alcatraz.png" width="100%" />

Blog post (in Turkish): [Ollama Deneyleri Serisi: RAG Yöntemlerini Kıyaslamak](https://silverstone1903.github.io/posts/2026/12/comparing-rag-methods/)

## Methods

| Method | What it does |
| --- | --- |
| No RAG | The model answers from memory, without seeing the documents |
| Naive | Finds the passages whose meaning is closest to the question |
| Parent-child | Finds small passages, then sends the wider text around them |
| Hybrid | Combines embedding search with BM25 |
| Hybrid + reranker | Hybrid search, then a second model reorders the best 30 passages |
| Multi-query | Rewrites the question three ways and searches with all of them |

Only the retrieval step changes. These stay the same for every method:

- **LLM:** `gemma3:12b`
- **Embeddings:** `embeddinggemma`
- **Reranker:** `BAAI/bge-reranker-v2-m3`
- **Judge:** `qwen3-vl:8b-instruct`
- **Vector database:** Chroma

## Prerequisites

- Windows and an NVIDIA GPU (tested on an RTX 4060Ti)
- [Ollama](https://ollama.com)
- [uv](https://docs.astral.sh/uv/)

## Setup

```bash
git clone https://github.com/silverstone1903/comparing-rag-methods-ollama
cd comparing-rag-methods-ollama
uv sync
```

```bash
ollama pull gemma3:12b # answers
ollama pull embeddinggemma # embeddings
ollama pull qwen3-vl:8b-instruct # judge
```

Download the English manuals and build the index:

```bash
uv run python eval/download_mmlongbench.py
uv run python -m rag guidebooks
```

## Run the App

```bash
uv run streamlit run app.py
```

Open <http://localhost:8501> and select **Product and travel guides (English)**. The reranker model is downloaded from Hugging Face on first use.

## Run the Evaluation

```bash
uv run python -m eval.run --name test --corpus guidebooks # 71 questions x 6 methods
uv run python -m eval.judge --name test # score the answers
```

## Results

Scores on the 101 answerable questions from both document sets:

| Method | Facts covered | Fully correct | Evidence found | Median time |
| --- | ---: | ---: | ---: | ---: |
| Hybrid + reranker | **84.8%** | 68 / 101 | **86.1%** | 3.5 s |
| Parent-child | 82.9% | **71 / 101** | 76.2% | 3.3 s |
| Hybrid | 79.5% | 62 / 101 | 80.2% | 3.6 s |
| Naive | 79.0% | 60 / 101 | 78.2% | 3.3 s |
| Multi-query | 77.8% | 59 / 101 | 74.3% | 7.7 s |
| No RAG | 8.5% | 3 / 101 | - | 0.5 s |

## Documents

- **English:** 18 manuals and guides from [MMLongBench-Doc](https://huggingface.co/datasets/yubo2333/MMLongBench-Doc). Some of the questions are also based on this dataset. The PDFs are not included in this repo.
- **Turkish:** the 2011 Honda Jazz owner's manual. To use it save the PDF as `uploads/Honda Jazz Kullanım Kılavuzu 2011.pdf` and run `uv run python -m rag honda`. Without it, the app shows "document not found" until you select the English documents.

## Project Structure

```text
app.py # Streamlit app
app_pages/ # compare, results and documents pages
rag/ # settings, indexing, retrieval methods, judge
eval/ # dataset download, test run, scoring
eval/questions/ #question sets
uploads/ # your PDF goes here
```
