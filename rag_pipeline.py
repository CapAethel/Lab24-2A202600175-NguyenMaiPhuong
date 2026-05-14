"""
RAG Pipeline — Day 18 baseline.
Used by all Phase A/B/C scripts as the evaluation target.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

from langchain_community.document_loaders import PyMuPDFLoader, DirectoryLoader
# LangChain moved text splitters into a dedicated package in newer versions.
try:
    from langchain_text_splitters import RecursiveCharacterTextSplitter
except ImportError:  # Backward compatibility for older LangChain installs.
    from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import PromptTemplate

CORPUS_DIR = Path(__file__).parent / "docs"
CHROMA_DIR = Path(__file__).parent / "chroma_db"
ENV_FILE = Path(__file__).parent / ".env"


def load_env_file() -> None:
    """Load environment variables from local .env if present."""
    if not ENV_FILE.exists():
        return

    for line in ENV_FILE.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, value = stripped.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and value and key not in os.environ:
            os.environ[key] = value


# Make .env available to all scripts that import rag_pipeline.
load_env_file()

RAG_PROMPT = PromptTemplate(
    template="""Use the following context to answer the question.
If the answer is not found in the context, say "I don't know based on the provided documents."

Context:
{context}

Question: {question}
Answer:""",
    input_variables=["context", "question"],
)


class RAGPipeline:
    """Simple RAG pipeline: PDF corpus → Chroma → GPT-4o-mini."""

    def __init__(
        self,
        corpus_dir: Path = CORPUS_DIR,
        chroma_dir: Path = CHROMA_DIR,
        model: str = "gpt-4o-mini",
        top_k: int = 4,
    ):
        self._ensure_openai_api_key()
        self.corpus_dir = corpus_dir
        self.chroma_dir = chroma_dir
        self.model = model
        self.top_k = top_k
        self.llm = ChatOpenAI(model=model, temperature=0)
        self.embeddings = OpenAIEmbeddings()
        self._vectorstore: Optional[Chroma] = None

    @staticmethod
    def _ensure_openai_api_key() -> None:
        """Load OPENAI_API_KEY from .env if not already present in the environment."""
        if os.getenv("OPENAI_API_KEY"):
            return

        load_env_file()

        if not os.getenv("OPENAI_API_KEY"):
            raise EnvironmentError(
                "OPENAI_API_KEY is missing. Set it in environment or add OPENAI_API_KEY=... to .env."
            )

    # ------------------------------------------------------------------
    # Index
    # ------------------------------------------------------------------

    def _load_documents(self):
        """Load all PDFs, markdown, and parquet files from corpus_dir."""
        import pandas as pd
        from langchain_core.documents import Document

        docs = []
        for pdf in sorted(self.corpus_dir.glob("**/*.pdf")):
            loader = PyMuPDFLoader(str(pdf))
            docs.extend(loader.load())
        for md in sorted(self.corpus_dir.glob("**/*.md")):
            from langchain_community.document_loaders import UnstructuredMarkdownLoader
            loader = UnstructuredMarkdownLoader(str(md))
            docs.extend(loader.load())
        for parquet_file in sorted(self.corpus_dir.glob("**/*.parquet")):
            df = pd.read_parquet(parquet_file)
            for _, row in df.iterrows():
                synopsis = str(row.get("Synopsis", "")).strip()
                if not synopsis or synopsis == "nan":
                    continue
                title = str(row.get("Main Title", "")).strip()
                tags = str(row.get("Tags", "")).strip()
                year = str(row.get("Year", "")).strip()
                cast = str(row.get("Cast", "")).strip()
                page_content = f"Title: {title}\nSynopsis: {synopsis}"
                if tags and tags != "nan":
                    page_content += f"\nTags: {tags}"
                if cast and cast != "nan":
                    page_content += f"\nCast: {cast}"
                docs.append(Document(
                    page_content=page_content,
                    metadata={
                        "source": str(parquet_file),
                        "title": title,
                        "year": year,
                        "type": str(row.get("Type", "")),
                    },
                ))
            print(f"[RAG] Loaded {len(df)} rows from {parquet_file.name}")
        return docs

    def build_index(self, force: bool = False) -> "RAGPipeline":
        """Chunk documents and build Chroma index."""
        if not force and self.chroma_dir.exists():
            print("[RAG] Loading existing index from", self.chroma_dir)
            self._vectorstore = Chroma(
                persist_directory=str(self.chroma_dir),
                embedding_function=self.embeddings,
            )
            return self

        print("[RAG] Building index from", self.corpus_dir)
        docs = self._load_documents()
        if not docs:
            raise FileNotFoundError(
                f"No documents found in {self.corpus_dir}. "
                "Copy PDFs/markdown files there first."
            )

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=800,
            chunk_overlap=100,
        )
        chunks = splitter.split_documents(docs)
        print(f"[RAG] {len(docs)} pages → {len(chunks)} chunks")

        self.chroma_dir.mkdir(parents=True, exist_ok=True)
        self._vectorstore = Chroma.from_documents(
            documents=chunks,
            embedding=self.embeddings,
            persist_directory=str(self.chroma_dir),
        )
        self._vectorstore.persist()
        print("[RAG] Index saved to", self.chroma_dir)
        return self

    # ------------------------------------------------------------------
    # Query
    # ------------------------------------------------------------------

    def query(self, question: str) -> tuple[str, list[str]]:
        """
        Returns (answer, list_of_context_strings).
        contexts are the raw chunk texts passed to the LLM.
        """
        if self._vectorstore is None:
            self.build_index()

        retriever = self._vectorstore.as_retriever(
            search_type="similarity",
            search_kwargs={"k": self.top_k},
        )
        source_documents = retriever.invoke(question)
        contexts = [doc.page_content for doc in source_documents]
        context_text = "\n\n".join(contexts)
        prompt = RAG_PROMPT.format(context=context_text, question=question)
        response = self.llm.invoke(prompt)
        answer = response.content if hasattr(response, "content") else str(response)
        return answer, contexts

    # ------------------------------------------------------------------
    # Convenience
    # ------------------------------------------------------------------

    def get_documents(self):
        """Return LangChain Document objects for testset generation."""
        docs = self._load_documents()
        splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)
        return splitter.split_documents(docs)


# CLI smoke test
if __name__ == "__main__":
    import sys
    question = " ".join(sys.argv[1:]) or "What is RAGAS?"
    pipeline = RAGPipeline()
    pipeline.build_index()
    answer, contexts = pipeline.query(question)
    print(f"\nQ: {question}")
    print(f"A: {answer}")
    print(f"\n[{len(contexts)} context chunks retrieved]")
