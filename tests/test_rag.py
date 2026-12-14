import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
os.chdir(os.path.dirname(os.path.dirname(__file__)))
from rag import load_documents, chunk_document, VectorIndex, answer
from generator import extractive_answer

def idx():
    chunks = [c for d in load_documents("data") for c in chunk_document(d)]
    return VectorIndex().build(chunks)

def test_chunking():
    doc = {"source": "x.md", "text": "# T\na.\nb.\nc.\nd."}
    ch = chunk_document(doc, size=2, overlap=1)
    assert len(ch) == 3 and ch[0]["text"].startswith("T:")

def test_retrieval_finds_right_document():
    i = idx()
    cases = {"What is Cypher and MATCH in Neo4j?": "neo4j_cypher.md",
             "difference between ETL and ELT": "etl_elt.md",
             "how does groupby split apply combine work": "pandas.md",
             "self-attention query key value": "transformers.md"}
    for q, src in cases.items():
        assert src in [h["source"] for h in i.search(q, 3)], q

def test_answer_cites_source():
    text, hits = answer(idx(), "What does dbt do?", show=False)
    assert "[" in text and "etl_elt.md" in text

def test_unknown():
    assert "don't know" in extractive_answer("zzz qqq", [{"source": "a", "text": "hello world."}])
