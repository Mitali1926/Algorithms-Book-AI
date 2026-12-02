import pymupdf
from sentence_transformers import SentenceTransformer
import numpy as np
import pickle

PDF_PATH = "book.pdf"

print("Reading book...")

document = pymupdf.open(PDF_PATH)

chunks = []

# -----------------------------
# Create chunks
# -----------------------------

for page_number, page in enumerate(document):

    text = page.get_text()
    text = " ".join(text.split())

    if not text:
        continue

    words = text.split()

    chunk_size = 300
    overlap = 50

    start = 0

    while start < len(words):

        end = start + chunk_size

        chunk_text = " ".join(words[start:end])

        chunks.append({
            "text": chunk_text,
            "page": page_number + 1
        })

        start += chunk_size - overlap


print("Total chunks:", len(chunks))


# -----------------------------
# Load embedding model
# -----------------------------

print("Loading embedding model...")

model = SentenceTransformer("all-MiniLM-L6-v2")


# -----------------------------
# Generate embeddings
# -----------------------------

print("Creating embeddings...")

texts = [chunk["text"] for chunk in chunks]

embeddings = model.encode(
    texts,
    show_progress_bar=True,
    normalize_embeddings=True
)


# -----------------------------
# Save everything
# -----------------------------

np.save("embeddings.npy", embeddings)

with open("chunks.pkl", "wb") as file:
    pickle.dump(chunks, file)


print("\nDatabase created successfully!")
print("Saved embeddings.npy")
print("Saved chunks.pkl")