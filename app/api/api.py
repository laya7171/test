import os
from contextlib import asynccontextmanager
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel
from app.agent.rag import RagService
from app.memory.db_memory import RdbmsMemoryService

load_dotenv()

db_memory = RdbmsMemoryService()
rag_service = RagService()

@asynccontextmanager
async def lifespan(app: FastAPI):
    await db_memory.init_db()
    yield
    await db_memory.close_db()

# Keep lifespan attached here (do not overwrite app = FastAPI() below)
app = FastAPI(lifespan=lifespan)

class QueryRequest(BaseModel):
    query: str
    top_k: int = 3
    user_id: str

@app.get("/")
def read_root(request: Request):
    forwarded_for = request.headers.get("x-forwarded-for")
    via_caddy = request.headers.get("via")
    print(f"Caddy headers -> Via: {via_caddy} | X-Forwarded-For: {forwarded_for}")
    return {
        "message": "server running",
        "routed_by_caddy": via_caddy is not None,
        "forwarded_for": forwarded_for,
    }

@app.post("/chat/rag")
async def chat_rag(payload: QueryRequest):
    try:
        answer = await rag_service.query_documents(
            payload.query,
            top_k=payload.top_k,
            user_id=payload.user_id,
        )
        return {"query": payload.query, "answer": answer}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
