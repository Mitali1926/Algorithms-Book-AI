import pymupdf
from sentence_transformers import SentenceTransformer
import numpy as np

PDF_PATH = "book.pdf"

print("Loading book...")

document = pymupdf.open(PDF_PATH)

chunks = []

# -----------------------------
# STEP 1: Create book chunks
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
        chunk_words = words[start:end]

        chunk_text = " ".join(chunk_words)

        chunks.append({
            "text": chunk_text,
            "page": page_number + 1
        })

        start += chunk_size - overlap


print("Total chunks:", len(chunks))


# -----------------------------
# STEP 2: Load embedding model
# -----------------------------

print("Loading embedding model...")

model = SentenceTransformer("all-MiniLM-L6-v2")


# -----------------------------
# STEP 3: Create embeddings
# -----------------------------

print("Creating embeddings...")

texts = [chunk["text"] for chunk in chunks]

embeddings = model.encode(
    texts,
    show_progress_bar=True,
    normalize_embeddings=True
)

print("Embeddings created!")


# -----------------------------
# STEP 4: Ask user a question
# -----------------------------

question = input("\nAsk a question from the book: ")

question_embedding = model.encode(
    [question],
    normalize_embeddings=True
)[0]


# -----------------------------
# STEP 5: Calculate similarity
# -----------------------------

scores = np.dot(embeddings, question_embedding)

top_indices = np.argsort(scores)[-3:][::-1]


# -----------------------------
# STEP 6: Display results
# -----------------------------

print("\n--- Most Relevant Book Sections ---\n")

for rank, index in enumerate(top_indices, start=1):

    chunk = chunks[index]

    print(f"RESULT {rank}")
    print(f"PDF Page: {chunk['page']}")
    print(f"Similarity Score: {scores[index]:.4f}")
    print()
    print(chunk["text"][:1500])
    print("\n" + "=" * 70 + "\n")