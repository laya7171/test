import os
import asyncio
import sys
from dotenv import load_dotenv
from ragas import evaluate
from datasets import Dataset
from ragas.metrics import faithfulness, answer_relevancy, context_recall
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from app.agent.rag import RagService
from app.memory.db_memory import RdbmsMemoryService

load_dotenv()

EVAL_SAMPLE = [
    {
        "question": "What is the minimum attendance required to sit for final exams?",
        "ground_truth": "Students must maintain at least 80% attendance in each subject.",
    },
    {
        "question": "How many semesters are in the BSc CSIT program?",
        "ground_truth": "The BSc CSIT program consists of 8 semesters over 4 academic years.",
    },
]

async def run_ragas_eval():
    db_memory = RdbmsMemoryService()
    await db_memory.init_db()
    rag = RagService(memory=db_memory)

    records = {"question": [], "answer": [], "contexts": [], "ground_truth": []}

    # 1. Loop through all questions first
    for idx, items in enumerate(EVAL_SAMPLE):
        q = items["question"]

        raw_results = rag.collection.query(query_texts=[q], n_results=3)
        contexts = raw_results["documents"][0]

        ans = await rag.query_documents(user_id=f"eval_user_{idx}", query=q, top_k=3)

        records["question"].append(q)
        records["answer"].append(ans)
        records["ground_truth"].append(items["ground_truth"])
        records["contexts"].append(contexts)

    # 2. Close DB pool AFTER the loop finishes
    await db_memory.close_db()

    # 3. Run Ragas evaluation once across the full dataset
    judge_llm = LangchainLLMWrapper(
        llm=ChatGroq(
            model="llama-3.3-70b-versatile",
            temperature=0.0,
            max_tokens=1024,
            api_key=os.getenv("GROQ_API_KEY"),
        )
    )
    judge_embeddings = LangchainEmbeddingsWrapper(
        embeddings=HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    )

    dataset = Dataset.from_dict(records)
    scores = evaluate(
        dataset=dataset,
        metrics=[faithfulness, answer_relevancy, context_recall],
        llm=judge_llm,
        embeddings=judge_embeddings,
    )

    print("\nEvaluation Scores:")
    print(scores)

    df = scores.to_pandas()
    assert df["faithfulness"].mean() > 0.7, "Faithfulness score is below threshold"

if __name__ == "__main__":
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    asyncio.run(run_ragas_eval())
