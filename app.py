
import os
import streamlit as st
from dotenv import load_dotenv
from rag import ingest, build_index, answer

load_dotenv()

st.set_page_config(
    page_title="Enterprise Knowledge Assistant",
    page_icon="📚",
    layout="wide"
)

st.title("Enterprise RAG Knowledge Assistant")

st.caption(
    "AI-powered document question answering "
    "• Groq LLM • FAISS • Local Embeddings"
)

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Sidebar
with st.sidebar:

    st.header("Configuration")

    if os.getenv("GROQ_API_KEY"):
        st.success("Groq API key configured")
    else:
        st.warning("Groq API key missing")

    files = st.file_uploader(
        "Upload text-based PDFs",
        type=["pdf"],
        accept_multiple_files=True
    )

    model = st.text_input(
        "Groq model",
        value="openai/gpt-oss-20b"
    )

    threshold = st.slider(
        "Maximum retrieval distance (lower is stricter)",
        min_value=0.1,
        max_value=2.0,
        value=1.5,
        step=0.1
    )

    if st.button("Build document index", disabled=not files):

        st.session_state.pop("index", None)
        st.session_state.messages = []

        try:
            with st.spinner("Extracting and embedding documents..."):

                chunks = ingest([
                    (f.name, f.getvalue()) for f in files
                ])

                st.session_state.index = build_index(chunks)

            st.success(f"Indexed {len(chunks)} chunks")

        except Exception as exc:
            st.error(f"Indexing failed: {exc}")

    if st.button("Clear chat"):
        st.session_state.messages = []
        st.rerun()

# Check document index
if "index" not in st.session_state:
    st.info("Upload PDFs and build the index to begin.")
    st.stop()

# Display retrieved evidence
def show_sources(sources):

    if sources:
        with st.expander("Retrieved evidence"):

            for i, (doc, distance) in enumerate(sources, 1):

                st.markdown(
                    f'**[{i}] {doc.metadata["source"]} '
                    f'— page {doc.metadata["page"]}** '
                    f'· distance {distance:.3f}'
                )

                st.text(doc.page_content)

# Display chat history
for msg in st.session_state.messages:

    with st.chat_message(msg["role"]):

        st.markdown(msg["text"])
        show_sources(msg.get("sources", []))

# Question answering
if question := st.chat_input(
    "Ask a question about your documents"
):

    if not os.getenv("GROQ_API_KEY"):
        st.error("GROQ_API_KEY is missing. Check your .env file.")
        st.stop()

    st.session_state.messages.append({
        "role": "user",
        "text": question
    })

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):

        try:
            with st.spinner(
                "Retrieving evidence and generating answer..."
            ):

                response, sources = answer(
                    st.session_state.index,
                    question,
                    model=model,
                    threshold=threshold
                )

            st.markdown(response)
            show_sources(sources)

            st.session_state.messages.append({
                "role": "assistant",
                "text": response,
                "sources": sources
            })

        except Exception as exc:
            st.error(
                "Could not generate answer. Check your Groq "
                "API key, internet connection, model name "
                f"and API rate limits. Details: {exc}"
            )
