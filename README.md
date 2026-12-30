# Ask My Notes
**Live demo:** https://ask-your-notes-ka7h39bjy38yxo62xcmzft.streamlit.app/

Upload a PDF, ask questions, and get answers with page numbers and sources.

## Features
- RAG using Sentence Transformers and Gemini
- Follow-up questions with chat memory
- Fallback to other models when one is busy

## Run locally
1. `pip install -r requirements.txt`
2. Add `GEMINI_API_KEY` to a `.env` file
3. `streamlit run web.py`

Works with text-based PDFs, not scanned ones. Don't upload private documents.