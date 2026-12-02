import pymupdf

PDF_PATH = "book.pdf"

document = pymupdf.open(PDF_PATH)

chunks = []

for page_number, page in enumerate(document):
    text = page.get_text()

    # Remove unnecessary whitespace
    text = " ".join(text.split())

    if not text:
        continue

    words = text.split()

    chunk_size = 300
    overlap = 50

    start = 0

    while start < len(words):

        end = start + chunk_size

        chunk_words = words[start:end]

        chunk_text = " ".join(chunk_words)

        chunks.append({
            "text": chunk_text,
            "page": page_number + 1
        })

        start += chunk_size - overlap


print("Book processed successfully!")
print("Total pages:", len(document))
print("Total chunks:", len(chunks))

print("\n--- Example Chunk ---")
print("Page:", chunks[20]["page"])
print(chunks[20]["text"][:1000])