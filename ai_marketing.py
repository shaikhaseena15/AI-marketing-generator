import streamlit as st
from openai import OpenAI
import os
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import Chroma


load_dotenv()
api_key = os.getenv("OPENAI_API_KEY")

if not api_key:
    st.error("OPENAI_API_KEY not found. Please add it to your .env file.")
else:
    client = OpenAI(api_key=api_key)

st.title("AI Marketing Content Generator with RAG")


uploaded_file = st.file_uploader("Upload brand document (PDF)", type=["pdf"])

if uploaded_file:
    with open("temp.pdf", "wb") as f:
        f.write(uploaded_file.read())

    loader = PyPDFLoader("temp.pdf")
    docs = loader.load()

    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=200)
    split_docs = splitter.split_documents(docs)

    embeddings = OpenAIEmbeddings(openai_api_key=api_key)
    vectordb = Chroma.from_documents(split_docs, embeddings)

else:
    vectordb = None


product = st.text_input("Enter product/service name:")
platform = st.selectbox("Choose platform:", ["Twitter", "LinkedIn", "Instagram", "Email", "Blog"])
tone = st.selectbox("Choose tone:", ["Fun", "Professional", "Luxury", "Witty"])
word_limit = st.slider("Word limit", 20, 200, 100)


if st.button("Generate"):
    if not product:
        st.warning("Please enter a product/service name.")
    else:
        retrieved_context = ""
        if vectordb:
            docs = vectordb.similarity_search(product, k=2)
            retrieved_context = "\n".join([d.page_content for d in docs])

        prompt = f"""
        You are a marketing expert.
        Use context if available:

        {retrieved_context}

        Create a {platform} style post for: "{product}"
        Tone: {tone}.
        Limit: {word_limit} words.
        """

        response = client.chat.completions.create(
            model="gpt-4.1-mini",
            messages=[{"role": "user", "content": prompt}]
        )

        st.subheader("Generated Marketing Content:")
        st.write(response.choices[0].message.content.strip())
