
import os
import json

# Load environment variables BEFORE importing LangChain
from dotenv import load_dotenv
load_dotenv()

import logfire

# Connect Logfire to your project
logfire.configure()

from langchain.agents import create_agent
from langchain_groq import ChatGroq
from langchain.tools import tool

from config.rails import create_guardrails


# -----------------------------
# TOOL
# -----------------------------

@tool
def data_tool(query: str) -> str:
    """
    A tool that extracts information from the data source.
    """

    with logfire.span("data_tool.execute", query=query):
        logfire.info("Fetching data from source")

        result = {"data": "ram"}

        logfire.info(
            "Data tool completed",
            returned_fields=list(result.keys())
        )

        return json.dumps(result)


# -----------------------------
# ENVIRONMENT
# -----------------------------

if not os.getenv("GROQ_API_KEY"):
    raise ValueError("GROQ_API_KEY environment variable is not set.")


# -----------------------------
# LLM
# -----------------------------

llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0.7,
    api_key=os.getenv("GROQ_API_KEY")
)


# -----------------------------
# GUARDRAILS
# -----------------------------

guardrails = create_guardrails()


# -----------------------------
# AGENT
# -----------------------------

system_prompt = """
You are a helpful assistant that extracts information
from the data tool.

Use the data_tool when the user asks for information
that requires its data.

Present the relevant information in a structured format.
Do not invent information.
"""

agent = create_agent(
    model=llm,
    tools=[data_tool],
    system_prompt=system_prompt,
    middleware=[guardrails]
)


# -----------------------------
# AGENT INVOCATION
# -----------------------------

if __name__ == "__main__":

    user_query = "What is the latest data available?"

    try:
        with logfire.span("agent.invoke", agent_name="data_agent"):

            logfire.info("Agent invocation started")

            res = agent.invoke({
                "messages": [
                    {
                        "role": "user",
                        "content": user_query
                    }
                ]
            })

            final_response = res["messages"][-1].content

            logfire.info(
                "Agent invocation completed",
                message_count=len(res["messages"]),
                response_length=len(final_response)
            )

            print(final_response)

    except Exception:
        logfire.exception("Agent invocation failed")
        raise
