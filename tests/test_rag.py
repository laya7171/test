from unittest.mock import AsyncMock, MagicMock, patch
import pytest
from fastapi.testclient import TestClient
from app.agent.rag import RagService
from app.api.api import app

def test_chunk_pages_creates_overlapping_chunks():
    rag = RagService.__new__(RagService)
    pages = [{"text": "A" * 1200, "page": 1}]

    chunks = rag.chunk_pages(pages, chunk_size=1000, overlap=200)

    assert len(chunks) == 2
    assert len(chunks[0]["text"]) == 1000
    assert len(chunks[1]["text"]) == 400
    assert chunks[0]["text"][-200:] == chunks[1]["text"][:200]
    assert chunks[0]["page"] == 1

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
    rag.memory.init_db = AsyncMock()
    rag.memory.get_recent_history = AsyncMock(return_value=[])
    rag.memory.add_turn = AsyncMock()

    answer = await rag.query_documents(user_id="student_01", query="What is the attendance rule?")

    assert answer == "Minimum attendance is 80%."
    rag.memory.init_db.assert_awaited_once()
    rag.memory.get_recent_history.assert_awaited_once_with(user_id="student_01")
    rag.memory.add_turn.assert_awaited_once_with(
        user_id="student_01",
        user_msg="What is the attendance rule?",
        clean_answer="Minimum attendance is 80%.",
    )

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