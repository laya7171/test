
import os
import requests

from fastapi import FastAPI, Request, HTTPException
from dotenv import load_dotenv

load_dotenv()

app = FastAPI()

VERIFY_TOKEN = os.getenv("VERIFY_TOKEN")
ACCESS_TOKEN = os.getenv("INSTAGRAM_ACCESS_TOKEN")


# Instagram webhook verification
@app.get("/webhook")
async def verify_webhook(request: Request):

    params = request.query_params

    mode = params.get("hub.mode")
    token = params.get("hub.verify_token")
    challenge = params.get("hub.challenge")

    if mode == "subscribe" and token == VERIFY_TOKEN:
        return int(challenge)

    raise HTTPException(status_code=403)


# Receive Instagram messages
@app.post("/webhook")
async def receive_message(request: Request):

    body = await request.json()

    try:
        messaging = body["entry"][0]["messaging"][0]

        sender_id = messaging["sender"]["id"]
        message = messaging.get("message", {})

        if "text" in message and not message.get("is_echo", False):
            print("Received:", message["text"])

            send_message(sender_id, "Hi user!")

    except (KeyError, IndexError, TypeError):
        pass

    return {"status": "received"}


# Send Instagram DM
def send_message(recipient_id: str, text: str):

    url = "https://graph.facebook.com/vXX.X/me/messages"

    payload = {
        "recipient": {"id": recipient_id},
        "message": {"text": text}
    }

    headers = {
        "Authorization": f"Bearer {ACCESS_TOKEN}",
        "Content-Type": "application/json"
    }

    response = requests.post(
        url,
        json=payload,
        headers=headers
    )

    response.raise_for_status()
