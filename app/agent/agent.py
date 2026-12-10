
import os
from pathlib import Path

from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_groq import ChatGroq

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough


load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent
PDF_PATH = BASE_DIR / "data" / "document.pdf"
DB_PATH = BASE_DIR / "chroma_db"


# 1. Initialize embeddings
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


# 2. Load existing vector database or create one
if (DB_PATH / "chroma.sqlite3").exists():

    vectorstore = Chroma(
        persist_directory="./data/chroma_db",
        embedding_function=embeddings
    )

else:

    loader = PyPDFLoader(str(PDF_PATH))
    documents = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    chunks = splitter.split_documents(documents)

    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=str(DB_PATH)
    )


# 3. Create retriever
retriever = vectorstore.as_retriever(
    search_kwargs={"k": 4}
)


# 4. Initialize LLM
api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    raise ValueError("GROQ_API_KEY is missing from .env")

llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0,
    api_key=api_key
)


# 5. Create prompt
prompt = ChatPromptTemplate.from_template("""
You are a helpful assistant.

Answer using only the following context.

If the answer is unavailable in the context,
say that you don't know.

Context:
{context}

Question:
{question}

Answer:
""")


# 6. Format retrieved documents
def format_docs(docs):
    return "\n\n".join(
        doc.page_content for doc in docs
    )


# 7. Create RAG chain
rag_chain = (
    {
        "context": retriever("question") | format_docs,
        "question": RunnablePassthrough()
    }
    | prompt
    | llm
    | StrOutputParser()
)


# 8. Agent entry point
def call_agent(message: str) -> str:

    response = rag_chain.invoke(message)

    return response
