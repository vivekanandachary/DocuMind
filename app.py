# Streamlit app for DocuMind
# Run with: streamlit run app.py

import streamlit as st

import rag

st.set_page_config(page_title="DocuMind", page_icon="📄")
st.title("📄 DocuMind")
st.write("Ask questions about your documents. Every answer shows where it came from.")

# things we keep between clicks
if "index" not in st.session_state:
    st.session_state.index = None
    st.session_state.doc_key = None
    st.session_state.messages = []
    st.session_state.questions = []

# ---------- sidebar ----------
st.sidebar.header("Documents")
files = st.sidebar.file_uploader("Upload PDF or Word files", type=["pdf", "docx"],
                                 accept_multiple_files=True)
use_samples = st.sidebar.button("Use sample documents")
if st.sidebar.button("Clear chat"):
    st.session_state.messages = []
    st.session_state.questions = []

if use_samples:
    st.session_state.index = rag.load_samples()
    st.session_state.doc_key = "samples"
    st.session_state.messages = []
    st.session_state.questions = []

elif files:
    key = tuple((f.name, f.size) for f in files)
    if key != st.session_state.doc_key:
        index = rag.DocIndex()
        for f in files:
            try:
                pages = rag.read_file(f, f.name)
            except Exception as error:
                st.sidebar.error(f"Could not read {f.name}: {error}")
                continue
            if not pages:
                st.sidebar.warning(f"{f.name} has no text (maybe a scanned PDF).")
                continue
            index.add_document(f.name, pages)
        if index.chunks:
            index.build()
            st.session_state.index = index
            st.session_state.doc_key = key
            st.session_state.messages = []
            st.session_state.questions = []

index = st.session_state.index
if index is None:
    st.info("Upload one or more documents in the sidebar, or click 'Use sample documents'.")
    st.stop()

docs = sorted({c["doc"] for c in index.chunks})
st.sidebar.write("Loaded:", ", ".join(docs))
st.sidebar.write(f"{len(index.chunks)} text chunks")
if st.session_state.doc_key == "samples":
    st.sidebar.caption("Try: How many days of annual leave do employees get? "
                       "Then: What about sick leave?")

# ---------- chat ----------
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["text"])
        if message.get("sources"):
            with st.expander("Sources"):
                for s in message["sources"]:
                    st.write(f"**{s['doc']}, page {s['page']}**")
                    st.write(s["text"])

question = st.chat_input("Ask a question about your documents")
if question:
    result = index.answer(question, st.session_state.questions)
    st.session_state.questions.append(question)
    st.session_state.messages.append({"role": "user", "text": question})
    st.session_state.messages.append({"role": "assistant", "text": result["text"],
                                      "sources": result["sources"]})
    st.rerun()
