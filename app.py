import streamlit as st
import numpy as np
import pickle
import ollama
from sentence_transformers import SentenceTransformer


# --------------------------------------------------
# PAGE SETTINGS
# --------------------------------------------------

st.set_page_config(
    page_title="Algorithms Book AI",
    page_icon="📚",
    layout="centered"
)

st.title("📚 Algorithms Book AI")
st.caption("Ask questions from Introduction to Algorithms")
# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

with st.sidebar:

    st.header("📚 Book AI Assistant")

    st.write(
        "A RAG-based question answering system "
        "for Introduction to Algorithms."
    )

    st.divider()

    st.subheader("About the System")

    st.write("📖 Book: Introduction to Algorithms")
    st.write("🧠 LLM: Qwen 2.5 3B")
    st.write("🔎 Retrieval: Semantic Search")
    st.write("💾 Embeddings: MiniLM")
    st.write("🏠 LLM runs locally using Ollama")

    st.divider()

    st.subheader("How it works")

    st.write(
        """
        1. User asks a question.
        2. The question is converted into an embedding.
        3. Relevant textbook sections are retrieved.
        4. The sections are provided to the local LLM.
        5. The LLM generates an answer using only the book.
        """
    )

    st.divider()

    if st.button("🗑️ Clear Chat"):

        st.session_state.messages = []
        st.rerun()

# --------------------------------------------------
# LOAD DATABASE AND MODEL
# --------------------------------------------------

@st.cache_resource
def load_system():

    embeddings = np.load("embeddings.npy")

    with open("chunks.pkl", "rb") as file:
        chunks = pickle.load(file)

    embedding_model = SentenceTransformer(
        "all-MiniLM-L6-v2"
    )

    return embeddings, chunks, embedding_model


embeddings, chunks, embedding_model = load_system()


# --------------------------------------------------
# RETRIEVAL FUNCTION
# --------------------------------------------------

def search_book(question, top_k=5):

    question_embedding = embedding_model.encode(
        [question],
        normalize_embeddings=True
    )[0]

    scores = np.dot(
        embeddings,
        question_embedding
    )

    top_indices = np.argsort(scores)[-top_k:][::-1]

    results = []

    for index in top_indices:

        score = float(scores[index])

        # Only keep reasonably relevant chunks
        if score >= 0.30:

            results.append({
                "text": chunks[index]["text"],
                "page": chunks[index]["page"],
                "score": score
            })

    return results


# --------------------------------------------------
# LLM FUNCTION
# --------------------------------------------------

def generate_answer(question, results):

    if not results:
        return "The answer is not available in the provided book."

    context = ""

    for result in results:

        context += (
            f"\nPDF Page {result['page']}:\n"
            f"{result['text']}\n"
        )

    prompt = f"""
You are a question-answering assistant for the textbook
Introduction to Algorithms.

Answer the question ONLY using the BOOK CONTEXT below.

Do not use outside knowledge.

If the answer cannot be found in the provided context,
respond exactly:

"The answer is not available in the provided book."

Give a clear, concise, student-friendly answer.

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


# --------------------------------------------------
# CHAT HISTORY
# --------------------------------------------------

if "messages" not in st.session_state:
    st.session_state.messages = []


for message in st.session_state.messages:

    with st.chat_message(message["role"]):
        st.markdown(message["content"])

        if message.get("pages"):
            st.caption(
                "📖 Retrieved PDF pages: "
                + ", ".join(
                    str(page)
                    for page in message["pages"]
                )
            )
        if message.get("evidence"):

            with st.expander("🔍 View Retrieved Evidence"):

                for i, result in enumerate(
                    message["evidence"],
                    start=1
                ):

                    st.markdown(
                        f"**Evidence {i} — "
                        f"PDF Page {result['page']}**"
                    )

                    st.caption(
                        f"Similarity score: "
                        f"{result['score']:.4f}"
                    )

                    st.write(result["text"])

                    st.divider()

# --------------------------------------------------
# USER INPUT
# --------------------------------------------------

question = st.chat_input(
    "Ask a question from the book..."
)

if question:

    # Save and display user question
    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.markdown(question)

    # --------------------------------
    # Retrieve book content
    # --------------------------------

    with st.spinner("Searching the book..."):
        results = search_book(question)

    # --------------------------------
    # Generate answer
    # --------------------------------

    with st.spinner("Generating answer..."):
        answer = generate_answer(
            question,
            results
        )

    pages = sorted(
        set(
            result["page"]
            for result in results
        )
    )

    answer_not_found = (
        "not available in the provided book"
        in answer.lower()
    )

    # --------------------------------
    # Display assistant answer
    # --------------------------------

    with st.chat_message("assistant"):

        st.markdown(answer)

        if not answer_not_found:

            st.caption(
                "📖 Retrieved PDF pages: "
                + ", ".join(
                    str(page)
                    for page in pages
                )
            )

            # ----------------------------
            # Retrieved Evidence
            # ----------------------------

            with st.expander("🔍 View Retrieved Evidence"):

                for i, result in enumerate(
                    results,
                    start=1
                ):

                    st.markdown(
                        f"**Evidence {i} — "
                        f"PDF Page {result['page']}**"
                    )

                    st.caption(
                        f"Similarity score: "
                        f"{result['score']:.4f}"
                    )

                    st.write(
                        result["text"]
                    )

                    st.divider()

    # --------------------------------
    # Save assistant response
    # --------------------------------

    st.session_state.messages.append({
    "role": "assistant",
    "content": answer,
    "pages": (
        pages
        if not answer_not_found
        else []
    ),
    "evidence": (
        results
        if not answer_not_found
        else []
    )
})