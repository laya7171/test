import os
import logging
import logfire
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from app.agent.rag import RagService

load_dotenv()

# 1. Configure Logfire and standard Python logging
logfire.configure(
    send_to_logfire=True,
    token=os.getenv("LOGFIRE_API_KEY"),
)

logging.basicConfig(
    level=logging.INFO,
    handlers=[logfire.LogfireLoggingHandler()],
)
logger = logging.getLogger(__name__)

app = FastAPI()
logfire.instrument_fastapi(app)

# 2. Initialize RagService ONCE at startup (not inside the endpoint)
rag_service = RagService()

class QueryRequest(BaseModel):
    query: str
    top_k: int = 3

@app.get("/")
def read_root():
    return {"message": "root running"}

@app.post("/chat/rag")
async def chat_rag(payload: QueryRequest):
    try:
        logger.info(f"Incoming /chat/rag request: {payload.query}")
        answer = await rag_service.query_documents(
            payload.query,
            top_k=payload.top_k
        )
        return {"query": payload.query, "answer": answer}

    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as exc:
        logger.exception("RAG pipeline failed")
        raise HTTPException(status_code=500, detail=f"RAG error: {exc}")
