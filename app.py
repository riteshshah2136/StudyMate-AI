
import streamlit as st
import tempfile
import uuid
import os

from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain.chat_models import init_chat_model
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

st.set_page_config(
    page_title="Book RAG Assistant",
    page_icon="📚",
    layout="wide"
)

# Initialize session state
if "vectorstore" not in st.session_state:
    st.session_state.vectorstore=None

if "messages" not in st.session_state:
    st.session_state.messages=[]

if "book_name" not in st.session_state:
    st.session_state.book_name=None


# Load models
@st.cache_resource
def load_embedding_model():
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

@st.cache_resource
def load_llm():
    return init_chat_model(
        model="gemini-3.5-flash-lite",
        model_provider="google_genai"
    )

embedding_model=load_embedding_model()
llm=load_llm()


# Prompt template
prompt=ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """You are a helpful AI assistant.

Use ONLY the provided context to answer the question.

If the answer is not present in the context,
say: "I could not find the answer in the document."
"""
        ),
        (
            "human",
            """Context:
{context}

Question:
{question}
"""
        )
    ]
)


# Sidebar
with st.sidebar:
    st.title("📚 Book RAG Assistant")

    st.write("Upload a PDF book to start chatting with it.")

    uploaded_file=st.file_uploader(
        "Upload your book",
        type=["pdf"]
    )

    if uploaded_file is not None:

        if st.button("Process Book",use_container_width=True):

            with st.spinner("Processing your book..."):

                temp_path=None

                try:
                    with tempfile.NamedTemporaryFile(
                        delete=False,
                        suffix=".pdf"
                    ) as temp_file:

                        temp_file.write(uploaded_file.getvalue())
                        temp_path=temp_file.name

                    # Load PDF
                    loader=PyPDFLoader(temp_path)
                    docs=loader.load()

                    # Split documents
                    splitter=RecursiveCharacterTextSplitter(
                        chunk_size=1000,
                        chunk_overlap=200
                    )

                    chunks=splitter.split_documents(docs)

                    # Create vector database
                    vectorstore=Chroma.from_documents(
                        documents=chunks,
                        embedding=embedding_model,
                        persist_directory="chroma_db",
                        collection_name=f"book_{uuid.uuid4().hex}"
                    )

                    st.session_state.vectorstore=vectorstore
                    st.session_state.book_name=uploaded_file.name
                    st.session_state.messages=[]

                    st.success("Book processed successfully!")

                    st.write(f"Total pages: {len(docs)}")
                    st.write(f"Total chunks: {len(chunks)}")

                except Exception as e:
                    st.error(f"Error processing book: {e}")

                finally:
                    if temp_path and os.path.exists(temp_path):
                        os.remove(temp_path)


# Main UI
st.title("📖 Chat with Your Book")

st.caption("Upload a PDF and ask questions about its content.")

if st.session_state.book_name:
    st.success(f"Currently loaded: {st.session_state.book_name}")
else:
    st.info("Please upload and process a PDF book using the sidebar.")


# Display chat history
for message in st.session_state.messages:

    with st.chat_message(message["role"]):
        st.markdown(message["content"])


# Chat input
query=st.chat_input(
    "Ask something about your book...",
    disabled=st.session_state.vectorstore is None
)

if query:

    st.session_state.messages.append(
        {"role":"user","content":query}
    )

    with st.chat_message("user"):
        st.markdown(query)

    with st.chat_message("assistant"):

        with st.spinner("Searching your book..."):

            try:
                retriever=st.session_state.vectorstore.as_retriever(
                    search_type="mmr",
                    search_kwargs={
                        "k":4,
                        "fetch_k":10,
                        "lambda_mult":0.5
                    }
                )

                docs=retriever.invoke(query)

                context="\n\n".join(
                    [doc.page_content for doc in docs]
                )

                final_prompt=prompt.invoke(
                    {
                        "context":context,
                        "question":query
                    }
                )

                response=llm.invoke(final_prompt)

                answer=response.text

                st.markdown(answer)

                st.session_state.messages.append(
                    {"role":"assistant","content":answer}
                )

            except Exception as e:
                st.error(f"Something went wrong: {e}")
