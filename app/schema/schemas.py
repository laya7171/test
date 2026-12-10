from pydantic import BaseModel, Field

class ChatRequest(BaseModel):
    message: str = Field(..., description="The message to send to the chat model.")
    session_id: str = Field(..., description="A unique identifier for the chat session.")


class ChatResponse(BaseModel):
    response: str
    session_id: str
    status: str = "success"