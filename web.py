import io
import streamlit as st
from dotenv import load_dotenv
from google import genai
from google.genai import types
from sentence_transformers import SentenceTransformer, util
from rag import load_chunks

load_dotenv()
st.set_page_config(page_title="Ask My Notes", page_icon="📚")

@st.cache_resource
def load_embedder():
    return SentenceTransformer("all-MiniLM-L6-v2")

@st.cache_data(max_entries=3)
def process_pdf(data):
    chunks = load_chunks(io.BytesIO(data))
    vectors = load_embedder().encode([c["text"] for c in chunks]) if chunks else None
    return chunks, vectors

def answer(question, sources, history):
    chat = "\n".join(f"{m['role']}: {m['text']}" for m in history)
    context = "\n\n".join(f"[Page {c['page']}] {c['text']}" for c in sources)
    prompt = f"""You are a study assistant. Answer the question using the notes below.
The notes may not contain an exact definition. If they explain the topic,
its purpose or how it works, build a clear answer from that and mention page numbers.
Say "Not found in the notes." only if the notes are about something else.

Notes:
{context}

Earlier conversation (use it only to understand what the question refers to):
{chat}

Question: {question}"""
    client = genai.Client(http_options=types.HttpOptions(timeout=60_000))
    for model in ["gemini-3.5-flash-lite", "gemini-3.1-flash-lite", "gemini-3.5-flash"]:
        try:
            return client.interactions.create(model=model, input=prompt).output_text
        except Exception as e:
            print(model, "failed:", e)
    return "The models are busy. Try again in a minute."

def show(msg):
    with st.chat_message(msg["role"]):
        st.markdown(msg["text"])
        if msg.get("sources"):
            with st.expander("Sources"):
                for c in msg["sources"]:
                    st.caption(f"Page {c['page']}: {c['text'][:300]}...")

st.title("📚 Ask My Notes")
st.caption("Upload a text-based PDF and ask questions about it. Don't upload private documents.")

with st.sidebar:
    file = st.file_uploader("Upload your PDF", type="pdf")

if not file:
    st.info("Upload a PDF from the sidebar to begin.")
    st.stop()

with st.spinner("Reading your PDF..."):
    chunks, vectors = process_pdf(file.getvalue())
if not chunks:
    st.error("No text found. Scanned PDFs aren't supported yet.")
    st.stop()

# start a fresh chat when the PDF changes
if st.session_state.get("file_id") != file.file_id:
    st.session_state.file_id = file.file_id
    st.session_state.messages = []

for msg in st.session_state.messages:
    show(msg)

question = st.chat_input("Ask a question")
if question:
    history = st.session_state.messages[-4:]   # last 2 questions and answers
    previous = [m["text"] for m in history if m["role"] == "user"]
    search_text = " ".join(previous[-1:] + [question])

    user_msg = {"role": "user", "text": question}
    st.session_state.messages.append(user_msg)
    show(user_msg)

    with st.spinner("Searching your notes..."):
        scores = util.cos_sim(load_embedder().encode(search_text), vectors)[0]
        sources = [chunks[int(i)] for i in scores.argsort(descending=True)[:6]]
        reply = {"role": "assistant", "text": answer(question, sources, history), "sources": sources}
    st.session_state.messages.append(reply)
    show(reply)