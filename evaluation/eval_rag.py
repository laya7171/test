import os
import pandas as pd

from dotenv import load_dotenv
from datasets import Dataset

# RAGAS imports
from ragas import evaluate
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.metrics import (
    Faithfulness,
    AnswerRelevancy,
    ContextPrecision,
    ContextRecall
)

# LangChain imports
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings


# 1. Load environment variables
load_dotenv()

api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    raise ValueError("GROQ_API_KEY not found in .env file")


# 2. Load evaluation dataset
df = pd.read_csv("rag_eval_dataset.csv")

# Convert context strings into lists
df["contexts"] = df["contexts"].apply(lambda x: [x])

# Check dataset
print(df.head())
print(df.isnull().sum())

dataset = Dataset.from_pandas(df)

print(dataset)


# 3. Configure evaluation LLM
judge_llm = ChatGroq(
    model="openai/gpt-oss-120b",
    api_key=api_key,
    temperature=0
)

ragas_llm = LangchainLLMWrapper(judge_llm)


# 4. Configure embedding model
embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

ragas_embedding = LangchainEmbeddingsWrapper(embedding_model)


# 5. Define evaluation metrics
metrics = [
    Faithfulness(),
    AnswerRelevancy(),
    ContextPrecision(),
    ContextRecall()
]


# 6. Run evaluation
result = evaluate(
    dataset=dataset,
    metrics=metrics,
    llm=ragas_llm,
    embeddings=ragas_embeddings
)


# 7. Display results
print(result)

result_df = result.to_pandas()

print(result_df)


# 8. Save results
result_df.to_csv("rag_eval_results.csv", index=False)

print("Evaluation completed. Results saved!")