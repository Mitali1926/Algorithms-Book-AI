# 📚 Algorithms Book AI

A **RAG-based Question Answering System** for the textbook *Introduction to Algorithms (Fourth Edition)* by Thomas H. Cormen, Charles E. Leiserson, Ronald L. Rivest, and Clifford Stein.

The application allows users to ask questions about the textbook and generates answers grounded in relevant content retrieved from the book.

## 🎯 Project Objective

The objective of this project is to build an LLM-powered academic assistant that:

- Accepts natural-language questions from users.
- Searches relevant information from the textbook.
- Uses retrieved textbook content as context for an LLM.
- Generates clear and student-friendly answers.
- Displays the PDF pages and retrieved evidence used for answering.
- Avoids answering unsupported questions outside the provided book.

## 🧠 How It Works

The project uses **Retrieval-Augmented Generation (RAG)**.

```text
Introduction to Algorithms PDF
              │
              ▼
        Text Extraction
           PyMuPDF
              │
              ▼
         Text Chunking
     ~300 words per chunk
       50-word overlap
              │
              ▼
        MiniLM Embeddings
              │
              ▼
     Stored Book Embeddings
              │
              ▼
         User Question
              │
              ▼
      Question Embedding
              │
              ▼
       Semantic Search
              │
              ▼
   Relevant Book Passages
              │
              ▼
        Qwen 2.5 3B
        through Ollama
              │
              ▼
      Book-Grounded Answer
              │
              ▼
       Streamlit Interface
```

## 🛠️ Technologies Used

- **Python** — main programming language
- **Streamlit** — web application interface
- **PyMuPDF** — PDF text extraction
- **Sentence Transformers** — embedding generation
- **all-MiniLM-L6-v2** — embedding model
- **NumPy** — vector similarity calculations
- **Qwen 2.5 3B** — local Large Language Model
- **Ollama** — runs the LLM locally
- **RAG** — Retrieval-Augmented Generation architecture

## ✨ Features

- 📖 Question answering from the prescribed textbook
- 🔎 Semantic search over textbook content
- 🧠 Local LLM-based answer generation
- 📄 Retrieved PDF page references
- 🔍 View Retrieved Evidence option
- 📊 Similarity scores for retrieved passages
- 💬 Chat-style user interface
- 🗑️ Clear-chat functionality
- 🚫 Rejects questions whose answers are not supported by the provided book
- 🏠 LLM runs locally using Ollama

## 📂 Project Structure

```text
Book_LLM/
│
├── app.py
├── rag.py
├── retriever.py
├── build_database.py
├── chunker.py
├── pdf_reader.py
├── requirements.txt
├── embeddings.npy
├── chunks.pkl
├── .gitignore
└── README.md
```

### Important Files

**`app.py`**  
Main Streamlit web application.

**`build_database.py`**  
Extracts the textbook content, creates chunks, generates embeddings, and stores the processed database.

**`retriever.py`**  
Performs semantic retrieval of relevant textbook passages.

**`rag.py`**  
Terminal-based version of the complete RAG question-answering system.

**`pdf_reader.py`**  
Tests PDF text extraction using PyMuPDF.

**`chunker.py`**  
Divides extracted textbook content into smaller overlapping chunks.

**`embeddings.npy`**  
Stores vector embeddings generated from textbook chunks.

**`chunks.pkl`**  
Stores processed textbook chunks and associated page information.

## 🚀 Installation

### 1. Clone the repository

```bash
git clone https://github.com/Mitali1926/Algorithms-Book-AI.git
```

Move into the project directory:

```bash
cd Algorithms-Book-AI
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

On Windows Command Prompt:

```bash
venv\Scripts\activate
```

### 3. Install Python dependencies

```bash
pip install -r requirements.txt
```

### 4. Install Ollama

Install Ollama separately on the system.

Then download the Qwen model:

```bash
ollama pull qwen2.5:3b
```

### 5. Add the textbook

The textbook PDF is **not included in this repository**.

Place your legally obtained copy of *Introduction to Algorithms, Fourth Edition* in the project directory and rename it:

```text
book.pdf
```

If the pre-generated database files are unavailable or need to be rebuilt, run:

```bash
python build_database.py
```

### 6. Run the application

```bash
streamlit run app.py
```

The application should open in your web browser.

## 💡 Example Questions

Try questions such as:

```text
What is an algorithm?
```

```text
What is dynamic programming?
```

```text
Explain insertion sort.
```

```text
Explain Dijkstra's algorithm.
```

For an unsupported question such as:

```text
Who wrote Harry Potter?
```

the system is designed to respond:

> The answer is not available in the provided book.

## 🔍 RAG Pipeline

### 1. Document Processing

The textbook PDF is read using PyMuPDF and its text is extracted.

### 2. Chunking

The extracted text is divided into smaller overlapping chunks so that relevant information can be retrieved efficiently while preserving context across chunk boundaries.

### 3. Embedding Generation

Each chunk is converted into a numerical vector representation using `all-MiniLM-L6-v2`.

### 4. Semantic Retrieval

The user's question is also converted into an embedding.

Similarity between the question embedding and textbook embeddings is calculated to identify the most relevant textbook passages.

### 5. LLM Generation

The retrieved passages and user question are provided to **Qwen 2.5 3B**.

The model is instructed to answer using only the supplied textbook context.

### 6. Response

The generated answer is displayed through Streamlit together with retrieved PDF pages and an option to inspect the supporting evidence.

## 📌 Why RAG?

Training a large language model from scratch requires significant computational resources and large training datasets.

RAG provides a more practical solution for this project because the existing language model can generate responses while retrieval supplies relevant information from the prescribed textbook.

This also makes the source material inspectable through the application's retrieved-evidence feature.

## ⚠️ Note

The textbook PDF is intentionally excluded from this public repository because it is copyrighted material.

Users should provide their own legally obtained copy of the textbook.

## 👩‍💻 Author

**Mitali Gupta**

Developed as an academic LLM project using Retrieval-Augmented Generation.