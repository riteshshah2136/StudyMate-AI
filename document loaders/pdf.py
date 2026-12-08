from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

data=PyPDFLoader("document loaders/rag_test_notes.pdf")
docs=data.load()
splitter=RecursiveCharacterTextSplitter(
    chunk_size=200,
    chunk_overlap=10
)
chunks=splitter.split_documents(docs)


print(chunks[0].page_content)