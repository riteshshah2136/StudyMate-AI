from langchain_community.vectorstores import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings

from dotenv import load_dotenv
load_dotenv()
from langchain_core.documents import Document

docs = [
    Document(
        page_content="Python is a high-level programming language widely used in Artificial Intelligence, Machine Learning, web development, and automation.",
        metadata={"topic": "Python", "category": "Programming"}
    ),
    Document(
        page_content="Pandas is a Python library used for data manipulation and analysis. It provides DataFrame and Series structures to handle structured data.",
        metadata={"topic": "Pandas", "category": "Data Science"}
    ),
    Document(
        page_content="NumPy is a Python library used for numerical computing. It supports multidimensional arrays, mathematical operations, and linear algebra.",
        metadata={"topic": "NumPy", "category": "Data Science"}
    )
]

embedding_model = GoogleGenerativeAIEmbeddings(
    model="models/gemini-embedding-001"
)

vectorstore= Chroma.from_documents(
    documents=docs,
    embedding=embedding_model,
    persist_directory="chroma-db"
)


result=vectorstore.similarity_search("what is used for data analysis?",k=2)

for r in result:
    print(r.page_content)