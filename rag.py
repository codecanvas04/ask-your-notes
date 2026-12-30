from pypdf import PdfReader

def load_chunks(path, size=800, overlap=150):
    chunks = []
    reader = PdfReader(path)
    for page_no, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        # take 800 characters at a time, overlapping by 150
        for start in range(0, len(text), size - overlap):
            piece = text[start:start + size].strip()
            if piece:
                chunks.append({"page": page_no, "text": piece})
    return chunks

if __name__ == "__main__":
    chunks = load_chunks("notes.pdf")
    print("Total chunks:", len(chunks))
    if chunks:
        print("Page", chunks[0]["page"])
        print(chunks[0]["text"][:300])