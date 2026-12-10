
import uuid

from fastapi import FastAPI, HTTPException

from schema.schemas import ChatRequest, ChatResponse
from agent.rag import call_agent


app = FastAPI()


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest) -> ChatResponse:

    session_id = getattr(request, "session_id", None) or str(uuid.uuid4())

    try:

        reply = call_agent(request.message)

        return ChatResponse(
            response=reply,
            session_id=session_id
        )

    except Exception as exc:

        print(f"Agent error: {exc}")

        raise HTTPException(
            status_code=500,
            detail="Agent error"
        ) from exc
