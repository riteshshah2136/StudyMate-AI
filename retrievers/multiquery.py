
from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_classic.retrievers.multi_query import MultiQueryRetriever
from langchain.chat_models import init_chat_model

load_dotenv()

embeddings=HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

vectorstore=Chroma(
    persist_directory="chroma_db",
    embedding_function=embeddings
)

retriever=vectorstore.as_retriever(
    search_kwargs={"k":3}
)

llm=init_chat_model(
    model="gemini-3.5-flash-lite",
    model_provider="google_genai"
)

multi_query_retriever=MultiQueryRetriever.from_llm(
    retriever=retriever,
    llm=llm
)

query="How does solar energy work?"

docs=multi_query_retriever.invoke(query)

print("\nRetrieved Documents:\n")

for doc in docs:
    print(doc.page_content)
    print("-"*50)
