
import os
import uuid
import requests

from typing import Optional
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel


# --------------------------------------------------
# 1. APPLICATION CONFIGURATION
# --------------------------------------------------

app = FastAPI(
    title="Intelligent AI Chatbot API",
    description="AI chatbot backend powered by FastAPI and Ollama",
    version="1.0.0"
)

OLLAMA_URL = os.getenv(
    "OLLAMA_URL",
    "http://localhost:11434/api/chat"
)

OLLAMA_MODEL = os.getenv(
    "OLLAMA_MODEL",
    "llama3.2:1b"
)

MAX_HISTORY_MESSAGES = 20


# --------------------------------------------------
# 2. CONVERSATION STORAGE
# --------------------------------------------------

conversations = {}


# --------------------------------------------------
# 3. REQUEST MODEL
# --------------------------------------------------

class ChatRequest(BaseModel):

    message: str

    conversation_id: Optional[str] = None


# --------------------------------------------------
# 4. HEALTH CHECK ENDPOINT
# --------------------------------------------------

@app.get("/")
def home():

    return {
        "message": "Welcome to Intelligent AI Chatbot API",
        "status": "Running successfully"
    }


@app.get("/health")
def health_check():

    return {
        "status": "healthy",
        "model": OLLAMA_MODEL
    }


# --------------------------------------------------
# 5. CHAT ENDPOINT
# --------------------------------------------------

@app.post("/chat")
def chat(request: ChatRequest):

    # Validate message
    if not request.message.strip():

        raise HTTPException(
            status_code=400,
            detail="Message cannot be empty"
        )

    # Generate or reuse conversation ID
    conversation_id = (
        request.conversation_id
        or str(uuid.uuid4())
    )

    # Retrieve previous conversation
    history = conversations.get(
        conversation_id,
        []
    )

    # Prepare messages for the LLM
    messages = history + [
        {
            "role": "user",
            "content": request.message
        }
    ]

    try:

        # Send request to Ollama
        response = requests.post(

            OLLAMA_URL,

            json={
                "model": OLLAMA_MODEL,
                "messages": messages,
                "stream": False
            },

            timeout=120
        )

        response.raise_for_status()

        result = response.json()

        answer = result["message"]["content"]

        if not isinstance(answer, str) or not answer.strip():

            raise ValueError("Empty response from AI model")

        # Add successful interaction to history
        updated_history = messages + [
            {
                "role": "assistant",
                "content": answer
            }
        ]

        # Keep only recent messages
        updated_history = updated_history[
            -MAX_HISTORY_MESSAGES:
        ]

        conversations[conversation_id] = updated_history

        return {

            "conversation_id": conversation_id,

            "question": request.message,

            "answer": answer,

            "history_messages": len(updated_history)

        }

    except requests.exceptions.Timeout:

        raise HTTPException(
            status_code=504,
            detail="AI model response timed out"
        )

    except requests.exceptions.ConnectionError:

        raise HTTPException(
            status_code=503,
            detail="Unable to connect to Ollama. Check whether Ollama is running."
        )

    except requests.exceptions.RequestException as error:

        raise HTTPException(
            status_code=502,
            detail=f"Ollama request failed: {error}"
        )

    except (ValueError, KeyError, TypeError):

        raise HTTPException(
            status_code=502,
            detail="Invalid response received from AI model"
        )


# --------------------------------------------------
# 6. VIEW CONVERSATION HISTORY
# --------------------------------------------------

@app.get("/history/{conversation_id}")
def get_history(conversation_id: str):

    if conversation_id not in conversations:

        raise HTTPException(
            status_code=404,
            detail="Conversation not found"
        )

    return {

        "conversation_id": conversation_id,

        "history": conversations[conversation_id]

    }


# --------------------------------------------------
# 7. CLEAR CONVERSATION
# --------------------------------------------------

@app.delete("/conversation/{conversation_id}")
def clear_conversation(conversation_id: str):

    if conversation_id not in conversations:

        raise HTTPException(
            status_code=404,
            detail="Conversation not found"
        )

    del conversations[conversation_id]

    return {

        "message": "Conversation cleared successfully",

        "conversation_id": conversation_id

    }


# --------------------------------------------------
# 8. LIST ACTIVE CONVERSATIONS
# --------------------------------------------------

@app.get("/conversations")
def list_conversations():

    return {

        "total_conversations": len(conversations),

        "conversation_ids": list(conversations.keys())

    }
