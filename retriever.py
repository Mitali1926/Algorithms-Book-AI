import numpy as np
import pickle
from sentence_transformers import SentenceTransformer

print("Loading book database...")

# Load saved book embeddings
embeddings = np.load("embeddings.npy")

# Load saved book chunks
with open("chunks.pkl", "rb") as file:
    chunks = pickle.load(file)

print("Loading embedding model...")

model = SentenceTransformer("all-MiniLM-L6-v2")

print("Database loaded successfully!")


def search_book(question, top_k=5):

    # Convert the user's question into an embedding
    question_embedding = model.encode(
        [question],
        normalize_embeddings=True
    )[0]

    # Calculate similarity with all book chunks
    scores = np.dot(embeddings, question_embedding)

    # Get the best matching chunks
    top_indices = np.argsort(scores)[-top_k:][::-1]

    results = []

    for index in top_indices:
        results.append({
            "text": chunks[index]["text"],
            "page": chunks[index]["page"],
            "score": float(scores[index])
        })

    return results


# Ask user for a question
question = input("\nAsk a question from the book: ")

results = search_book(question)

print("\n--- Retrieved Book Content ---\n")

for i, result in enumerate(results, start=1):

    print(f"Result {i}")
    print(f"PDF Page: {result['page']}")
    print(f"Similarity Score: {result['score']:.4f}")
    print()
    print(result["text"][:1000])

    print("\n" + "=" * 70 + "\n")