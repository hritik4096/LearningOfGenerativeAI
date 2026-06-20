import os
from dotenv import load_dotenv

import streamlit as st

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

st.set_page_config(
    page_title="RAG Book Chat",
    page_icon="📚",
    layout="wide"
)

st.title("📚 Chat With Your PDF Book")
st.write("Upload a PDF and ask questions about its contents.")

# -------------------------
# Load Models
# -------------------------

@st.cache_resource
def load_embedding_model():
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

embedding_model = load_embedding_model()

llm = ChatMistralAI(
    model="mistral-small-latest"
)

# -------------------------
# Prompt Template
# -------------------------

prompt = ChatPromptTemplate.from_messages(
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

# -------------------------
# PDF Upload
# -------------------------

uploaded_file = st.file_uploader(
    "Upload PDF",
    type=["pdf"]
)

if uploaded_file:

    os.makedirs("uploads", exist_ok=True)

    file_path = os.path.join(
        "uploads",
        uploaded_file.name
    )

    with open(file_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    st.success("PDF uploaded successfully.")

    if st.button("Create Vector Database"):

        with st.spinner("Processing PDF..."):

            # Load PDF
            loader = PyPDFLoader(file_path)
            docs = loader.load()

            # Split into chunks
            splitter = RecursiveCharacterTextSplitter(
                chunk_size=1000,
                chunk_overlap=200
            )

            chunks = splitter.split_documents(docs)

            # Create ChromaDB
            vector_store = Chroma.from_documents(
                documents=chunks,
                embedding=embedding_model,
                persist_directory="chroma-db"
            )

        st.success("Vector Database Created Successfully!")

# -------------------------
# Chat Section
# -------------------------

st.divider()
st.subheader("Ask Questions")

query = st.text_input(
    "Enter your question"
)

if st.button("Ask"):

    if not query:
        st.warning("Please enter a question.")
        st.stop()

    if not os.path.exists("chroma-db"):
        st.error("Please upload a PDF and create the vector database first.")
        st.stop()

    with st.spinner("Searching and generating answer..."):

        vector_store = Chroma(
            persist_directory="chroma-db",
            embedding_function=embedding_model
        )

        retriever = vector_store.as_retriever(
            search_type="mmr",
            search_kwargs={
                "k": 4,
                "fetch_k": 10,
                "lambda_mult": 0.5
            }
        )

        docs = retriever.invoke(query)

        context = "\n\n".join(
            [doc.page_content for doc in docs]
        )

        final_prompt = prompt.invoke(
            {
                "context": context,
                "question": query
            }
        )

        response = llm.invoke(final_prompt)

    st.subheader("Answer")
    st.write(response.content)

    with st.expander("Retrieved Chunks"):
        for i, doc in enumerate(docs, start=1):
            st.markdown(f"### Chunk {i}")
            st.write(doc.page_content[:1000])