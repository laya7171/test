from pathlib import Path

from nemoguardrails.integrations.langchain.middleware import (
    GuardrailsMiddleware
)

CONFIG_DIR = Path(__file__).resolve().parent


def create_guardrails():
    return GuardrailsMiddleware(
        config_path=str(CONFIG_DIR)
    )