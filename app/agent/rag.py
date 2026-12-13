import logging
import re
from dotenv import load_dotenv
import chromadb
import logfire
from app.config.rails import create_guardrails
from app.memory.db_memory import RdbmsMemoryService

logger = logging.getLogger(__name__)

class RagService:
    def __init__(self):
        load_dotenv()
        self.chroma_client = chromadb.PersistentClient(path="./chroma_db")
        self.rails = create_guardrails()
        self.collection = self.chroma_client.get_or_create_collection(name="my_collection")
        self.memory = RdbmsMemoryService()

    def chunk_pages(
        self,
        pages: list[dict[str, str | int]],
        chunk_size: int = 1000,
        overlap: int = 200,
    ) -> list[dict[str, str | int]]:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be greater than zero.")
        if overlap < 0 or overlap >= chunk_size:
            raise ValueError("overlap must be between zero and chunk_size - 1.")

        stride = chunk_size - overlap
        chunks = []
        for page in pages:
            text = page.get("text")
            page_number = page.get("page")
            if not isinstance(text, str) or not isinstance(page_number, int):
                raise ValueError("Each page must contain text and an integer page number.")

            for start in range(0, len(text), stride):
                chunk_text = text[start : start + chunk_size]
                if chunk_text:
                    chunks.append({"text": chunk_text, "page": page_number})

        return chunks

    async def query_documents(self, query: str, top_k: int = 3, user_id: str = "default") -> str:
        """Query the ingested documents and return a response based on the context."""
        await self.memory.init_db()
        past_message = await self.memory.get_recent_history(user_id=user_id)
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
                    *past_message, #include all the past message of the user 
                    {
                        "role": "user",
                        "content": query
                    }
                ]
            )
        clean_answer = re.sub(
        r"<think>.*?</think>\s*", "", response["content"], flags=re.DOTALL
    ).strip()
        await self.memory.add_turn(user_id=user_id, user_msg=query, clean_answer=clean_answer)
        return clean_answer
