import pytest 
from unittest.mock import AsyncMock, MagicMock
from fastapi.testclient import TestClient
from app.agent.rag import RagService
from app.api.api import app

#test deterministic sliding window for the chunking logic
def test_chunk_pages_creates_overlapping_chunks():
    rag = RagService.__new___(RagService)

    pages = [{"text": "A" * 1200, "page": 1}]

    chunks = rag.chunk_pages(pages, chunk_size=500, overlap=100)

    assert len(chunks) == 3
    assert len(chunks[0]["text"]) == 1000
    assert len(chunks[1]["text"]) == 400

    assert len(chunks[0]["page"]) == 1


#test async Rag query + postgres memory saving with mock
@pytest.mark.asyncio
async def test_query_documents_uses_memory_and_strips_think_tags():
    rag = RagService.__new__(RagService)

    rag.collection = MagicMock()
    rag.collection.count.return_value = 5
    rag.collection.query.return_value = {
        "documents": [["Minimum attence requireqd is 80%"]]
    }

    rag.memory = MagicMock()
    rag.memory.get_recent_history = AsyncMock(return_value=[])
    rag.memory.add_turn = AsyncMock()

    answer = await rag.query_documents(user_id="student_01", query="What is the attendance rule?")
    assert answer == "Minimum attendance required is 80%"



def test_chat_rag_endpoint_validates_payload():

    client = TestClient(app)
    response = client.post("/chat/rag", json={"query": "What is the attendance rule?", "top_k": 3, "user_id": "student_01"})
    assert response.status_code == 200