import os
from pathlib import Path
from nemoguardrails import RailsConfig, LLMRails
from langchain_groq import ChatGroq

CONFIG_DIR = Path(__file__).resolve().parent

def create_guardrails() -> LLMRails:
    config = RailsConfig.from_path(str(CONFIG_DIR))
    llm = ChatGroq(
        model=os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"),
        api_key=os.getenv("GROQ_API_KEY"),
    )
    return LLMRails(config=config, llm=llm)
