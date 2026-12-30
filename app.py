print("1. starting", flush=True)
from dotenv import load_dotenv
from google import genai
from google.genai import types
print("2. libraries loaded", flush=True)

load_dotenv()
client = genai.Client(http_options=types.HttpOptions(timeout=30_000))  # 30 seconds
print("3. calling Gemini...", flush=True)

reply = client.interactions.create(
    model="gemini-3.5-flash",
    input="Explain RAG in two lines",
)
print(reply.output_text)