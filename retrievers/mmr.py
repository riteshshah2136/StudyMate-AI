
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

embeddings=HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

vectorstore=Chroma(
    persist_directory="chroma_db",
    embedding_function=embeddings
)

similarity_retriever=vectorstore.as_retriever(
    search_type="similarity",
    search_kwargs={"k":3}
)

print("\n===== Similarity Search Results =====\n")

similarity_docs=similarity_retriever.invoke(
    "How does solar energy work?"
)

for doc in similarity_docs:
    print(doc.page_content)


mmr_retriever=vectorstore.as_retriever(
    search_type="mmr",
    search_kwargs={
        "k":3,
        "fetch_k":10
    }
)

print("\n===== MMR Results =====\n")

mmr_docs=mmr_retriever.invoke(
    "How does solar energy work?"
)

for doc in mmr_docs:
    print(doc.page_content)
