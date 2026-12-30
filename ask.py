from dotenv import load_dotenv
from google import genai
from google.genai import types
from sentence_transformers import SentenceTransformer, util
from rag import load_chunks

load_dotenv()
client = genai.Client(http_options=types.HttpOptions(timeout=60_000))
embedder = SentenceTransformer("all-MiniLM-L6-v2")

chunks = load_chunks("notes.pdf")
# turn every chunk into a list of numbers (an embedding)
vectors = embedder.encode([c["text"] for c in chunks])

def search(question, k=3):
    scores = util.cos_sim(embedder.encode(question), vectors)[0]
    best = scores.argsort(descending=True)[:k]
    return [chunks[int(i)] for i in best]

def answer(question):
    context = "\n\n".join(f"[Page {c['page']}] {c['text']}" for c in search(question))
    prompt = f"""Answer using only the notes below and mention the page number.
If the answer isn't there, say "Not found in the notes."

Notes:
{context}

Question: {question}"""
    # if one model is busy, try the next
    for model in ["gemini-3.5-flash-lite", "gemini-3.1-flash-lite", "gemini-3.5-flash"]:
        try:
            return client.interactions.create(model=model, input=prompt).output_text
        except Exception as e:
            print(model, "failed:", e)
    return "Both models are busy. Try again in a minute."

while True:
    q = input("\nAsk (or type exit): ")
    if q.lower() == "exit":
        break
    print(answer(q))