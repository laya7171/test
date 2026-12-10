import uuid

from fastapi import FastAPI, HTTPException

from schema.schemas import ChatRequest, ChatResponse
from agent.graph import agent

app = FastAPI()


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest) -> ChatResponse:
    try:
        result = await agent.ainvoke(
            {"messages": [{"role": "user", "content": request.message}]}
        )
        reply = result["messages"][-1].content
    except Exception as exc:
        print(exc)
        raise HTTPException(status_code=500, detail="Agent error") from exc

    session_id = getattr(request, "session_id", None) or str(uuid.uuid4())
    return ChatResponse(response=reply, session_id=session_id)