import pytest
from unittest.mock import AsyncMock, MagicMock, patch
from fastapi.testclient import TestClient
from app.agent.rag import RagService
from app.api.api import app

# 1. Fixed __new__ (two underscores on each side)
def test_chunk_pages_creates_overlapping_chunks():
    rag = RagService.__new__(RagService)
    pages = [{"text": "A" * 1200, "page": 1}]

    chunks = rag.chunk_pages(pages, chunk_size=1000, overlap=200)

    assert len(chunks) == 2
    assert len(chunks[0]["text"]) == 1000
    assert len(chunks[1]["text"]) == 400
    assert chunks[0]["page"] == 1

# 2. Async test (requires `pip install pytest-asyncio`)
@pytest.mark.asyncio
async def test_query_documents_uses_memory_and_strips_think_tags():
    rag = RagService.__new__(RagService)

    rag.collection = MagicMock()
    rag.collection.count.return_value = 5
    rag.collection.query.return_value = {
        "documents": [["Minimum attendance required is 80%."]]
    }

    rag.rails = MagicMock()
    rag.rails.generate_async = AsyncMock(
        return_value={"content": "<think>Checking...</think>\nMinimum attendance is 80%."}
    )

    rag.memory = MagicMock()
    rag.memory.get_recent_history = AsyncMock(return_value=[])
    rag.memory.add_turn = AsyncMock()

    answer = await rag.query_documents(user_id="student_01", query="What is the attendance rule?")

    assert answer == "Minimum attendance is 80%."
    rag.memory.get_recent_history.assert_awaited_once_with("student_01", limit=10)
    rag.memory.add_turn.assert_awaited_once_with(
        "student_01", "What is the attendance rule?", "Minimum attendance is 80%."
    )

# 3. Mock rag_service on the API route so TestClient doesn't need live Postgres/Groq
def test_chat_rag_endpoint_returns_200():
    with patch(
        "app.api.api.rag_service.query_documents",
        new=AsyncMock(return_value="80% attendance required."),
    ):
        client = TestClient(app)
        response = client.post(
            "/chat/rag",
            json={"user_id": "student_01", "query": "What is the attendance rule?"},
        )
        assert response.status_code == 200
        assert response.json()["answer"] == "80% attendance required."