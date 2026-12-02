import numpy as np
import pickle
import ollama
from sentence_transformers import SentenceTransformer


print("Loading Book LLM...")

# --------------------------------
# Load stored book database
# --------------------------------

embeddings = np.load("embeddings.npy")

with open("chunks.pkl", "rb") as file:
    chunks = pickle.load(file)

# Load embedding model
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

print("Book LLM loaded successfully!")


# --------------------------------
# Search the book
# --------------------------------

def search_book(question, top_k=5):

    question_embedding = embedding_model.encode(
        [question],
        normalize_embeddings=True
    )[0]

    scores = np.dot(embeddings, question_embedding)

    top_indices = np.argsort(scores)[-top_k:][::-1]

    results = []

    for index in top_indices:

        results.append({
            "text": chunks[index]["text"],
            "page": chunks[index]["page"],
            "score": float(scores[index])
        })

    return results


# --------------------------------
# Generate answer using LLM
# --------------------------------

def generate_answer(question, results):

    context = ""

    for result in results:
        context += (
            f"\nPDF Page {result['page']}:\n"
            f"{result['text']}\n"
        )

    prompt = f"""
You are a question-answering assistant for the textbook
Introduction to Algorithms.

You must answer the question ONLY using the book context
provided below.

Do not use your own outside knowledge.

If the answer cannot be found in the provided context,
respond exactly:

"The answer is not available in the provided book."

Give a clear and concise answer suitable for a student.

BOOK CONTEXT:
{context}

QUESTION:
{question}

ANSWER:
"""

    response = ollama.chat(
        model="qwen2.5:3b",
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ]
    )

    return response["message"]["content"]


# --------------------------------
# Main program
# --------------------------------

print("\nAsk questions from Introduction to Algorithms.")
print("Type 'exit' to close the program.")

while True:

    question = input("\nYour Question: ")

    if question.lower() == "exit":
        print("Goodbye!")
        break

    print("\nSearching the book...")

    results = search_book(question)

    print("Generating answer...\n")

    answer = generate_answer(question, results)

    print("ANSWER:")
    print(answer)

    pages = sorted(set(result["page"] for result in results))

    print("\nRetrieved PDF Pages:", pages)