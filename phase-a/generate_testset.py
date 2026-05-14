"""
Task A.1 — Synthetic Test Set Generation
Creates testset_v1.csv with 50 questions (50% simple, 25% reasoning, 25% multi-context).
"""

from __future__ import annotations

import sys
from pathlib import Path

# Add parent dir to path so we can import rag_pipeline
sys.path.insert(0, str(Path(__file__).parent.parent))

from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from ragas.testset import TestsetGenerator
try:
    from ragas.testset.evolutions import simple, reasoning, multi_context
    HAS_LEGACY_RAGAS_EVOLUTIONS = True
except ImportError:
    HAS_LEGACY_RAGAS_EVOLUTIONS = False

CORPUS_DIR = Path(__file__).parent.parent / "docs"
OUTPUT_DIR = Path(__file__).parent
TEST_SIZE = 50


def load_documents():
    """Load chunked documents using the shared pipeline loader (PDF/MD/Parquet)."""
    from rag_pipeline import RAGPipeline

    pipeline = RAGPipeline()
    chunks = pipeline.get_documents()
    if not chunks:
        raise FileNotFoundError(
            f"No documents found in {CORPUS_DIR}.\n"
            "Run: python setup_docs.py or copy corpus files into docs/."
        )
    print(f"[A.1] Loaded {len(chunks)} chunks from corpus")
    return chunks


def generate_testset():
    print("[A.1] Loading documents...")
    documents = load_documents()

    print("[A.1] Initialising RAGAS TestsetGenerator (gpt-4o-mini)...")
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    embeddings = OpenAIEmbeddings()
    try:
        generator = TestsetGenerator.from_langchain(
            generator_llm=llm,
            critic_llm=llm,
            embeddings=embeddings,
        )
    except TypeError:
        generator = TestsetGenerator.from_langchain(
            llm=llm,
            embedding_model=embeddings,
        )

    print(f"[A.1] Generating {TEST_SIZE} questions...")
    if HAS_LEGACY_RAGAS_EVOLUTIONS:
        testset = generator.generate_with_langchain_docs(
            documents=documents,
            test_size=TEST_SIZE,
            distributions={
                simple: 0.50,
                reasoning: 0.25,
                multi_context: 0.25,
            },
        )
    else:
        # RAGAS >= 0.4 switched to testset_size/query_distribution.
        testset = generator.generate_with_langchain_docs(
            documents=documents,
            testset_size=TEST_SIZE,
        )

    df = testset.to_pandas()
    out_path = OUTPUT_DIR / "testset_v1.csv"
    df.to_csv(out_path, index=False)
    print(f"[A.1] Saved {len(df)} rows → {out_path}")

    # Distribution check
    if "evolution_type" in df.columns:
        print("\n[A.1] Distribution:")
        print(df["evolution_type"].value_counts().to_string())
    else:
        print("[A.1] Column 'evolution_type' not found — check RAGAS version.")

    return df


if __name__ == "__main__":
    df = generate_testset()
    print("\n[A.1] Done. Next step: review testset_v1.csv and fill testset_review_notes.md")
