import os
import asyncio
import logging
from dotenv import load_dotenv
from pypdf import PdfReader
import chromadb
import logfire
from app.config.rails import create_guardrails

logger = logging.getLogger(__name__)

class RagService:
    def __init__(self):
        load_dotenv()
        self.chroma_client = chromadb.PersistentClient(path="./chroma_db")
        self.rails = create_guardrails()
        self.collection = self.chroma_client.get_or_create_collection(name="my_collection")

    # ... keep load_pdf, chunk_pages, and ingest_chunks as they are ...

    async def query_documents(self, query: str, top_k: int = 3) -> str:
        logger.info(f"Querying documents with query: {query} and top_k: {top_k}")
        if self.collection.count() == 0:
            raise ValueError("Collection is empty. Ingest a PDF first.")

        # Step A: Retrieve from ChromaDB
        with logfire.span("chromadb_retrieval", top_k=top_k):
            results = self.collection.query(query_texts=[query], n_results=top_k)
            context = "\n\n---\n\n".join(results["documents"][0])

        # Step B: Call NeMo Guardrails (runs input rails -> Groq -> output rails)
        with logfire.span("nemo_guardrails_generate"):
            response = await self.rails.generate_async(
                messages=[
                    {
                        "role": "system",
                        "content": f"Answer the question using ONLY the context below.\n\nContext:\n{context}"
                    },
                    {
                        "role": "user",
                        "content": query
                    }
                ]
            )
        return response["content"]

async def main():
    rag = RagService()
    pages = rag.load_pdf("sample.pdf")
    chunks = rag.chunk_pages(pages, chunk_size=1000, overlap=200)
    rag.ingest_chunks(chunks, doc_prefix="sample_pdf")

    # Call rag.query_documents(), NOT self.rails.generate_query()
    answer = await rag.query_documents("Summarize the key points.")
    print(answer)

if __name__ == "__main__":
    asyncio.run(main())
