# from app.schema.schemas import ChatRequest, ChatResponse


# def test_chat_request_accepts_optional_session_id():
#     request = ChatRequest(message="Hello", session_id="session-123")

#     assert request.message == "Hello"
#     assert request.session_id == "session-123"


# def test_chat_request_defaults_session_id_to_none():
#     request = ChatRequest(message="Hello")

#     assert request.session_id is None


# def test_chat_response_includes_session_id():
#     response = ChatResponse(response="Hi there", session_id="session-123")

#     assert response.response == "Hi there"
#     assert response.session_id == "session-123"
