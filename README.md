# Naive Vector RAG

**Author:** Junaid Shabir (MSDS26028) · Tools and Techniques for Data Science, ITU · Assignment 2, Task 2 (Implementation 1)

This repository implements the **Naive (vanilla) RAG** approach: a single dense vector retriever followed by an answer generator. It is the baseline architecture described by Lewis et al. (2020).

## Approach

```
documents -> chunking -> embeddings -> vector index
question  -> embedding -> cosine top-k -> prompt (context + question) -> generator -> answer with citations
```

| Step | What happens | Code |
|---|---|---|
| Document processing | 8 Markdown documents in `data/` are loaded; each is split into chunks of 2 lines with 1 line of overlap, and the document title is prefixed to every chunk so that it keeps its context. | `load_documents`, `chunk_document` |
| Embedding | Each chunk becomes a 64-dimensional **LSA embedding**: TF-IDF (unigrams + bigrams) followed by truncated SVD. Vectors are L2-normalised. LSA is used so the project runs fully offline; any sentence-transformer model can be swapped in. | `VectorIndex.build` |
| Indexing | The vectors and chunks are stored in an in-memory index, saved to `index.pkl`. | `VectorIndex.save` |
| Retrieval | The question is embedded with the same model and the top-k chunks are returned by cosine similarity (dot product of normalised vectors). | `VectorIndex.search` |
| Generation | The retrieved chunks and the question are put into a grounded prompt. If `GROQ_API_KEY` or `OPENAI_API_KEY` is set, an LLM writes the answer; otherwise an offline extractive generator picks the best-matching sentences. Every sentence carries a `[source.md]` citation. | `generator.py` |

**Document collection:** short study notes on Python, Pandas, R, Neo4j/Cypher, ETL/ELT, RAG, Transformers and SQL data cleaning (`data/`).

## Setup

```bash
git clone <this repo>
cd naive-vector-rag
pip install -r requirements.txt
```

Optional, for LLM generation:
```bash
export GROQ_API_KEY=your_key        # or OPENAI_API_KEY
export LLM_MODEL=llama-3.1-8b-instant
```

## Run

```bash
python rag.py --rebuild "What is the difference between ETL and ELT?"   # build index and ask
python rag.py "What does MATCH do in Cypher?"                           # reuse index
python rag.py                                                           # interactive mode
python -m pytest -q                                                     # tests
```

Example output:
```
Retrieved chunks:
  0.668  [etl_elt.md] ETL and ELT Workflows and Tools: ELT stands for Extract, Load, Transform...
Answer: ELT stands for Extract, Load, Transform. [etl_elt.md] ...
```

## Dependencies
Python 3.9+, numpy, scikit-learn, pytest.

## Limitations
Naive RAG relies on one retriever, so a question phrased with different words than the documents can miss the right chunk, and there is no re-ranking. These limits are addressed in the companion repository **hybrid-rerank-rag**.
