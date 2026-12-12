from app.agent.rag_components import llm, retriever
import pandas as pd
import json

questions = [...]
ground_truth = [...]


answer = []
contexts_list = []

for question in questions:
    docs = retriever.invoke(question)

    contexts = [doc.page_content for doc in docs]

    result = llm.invoke(question)


context = retriever.invoke("What is the main idea of the document?")
print(context)