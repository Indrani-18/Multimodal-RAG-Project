from extractor import extract_pdf
from embeddings import embed_text
from vector_store import VectorStore
from llm import ask_gpt


# Build vector store

def build_vector_store(pdf_path):

    text_chunks, image_chunks = extract_pdf(
        pdf_path
    )

    store = VectorStore()

    # Add text chunks
    for chunk in text_chunks:

        vector = embed_text(
            chunk["content"]
        )

        store.add_vector(
            vector,
            chunk
        )
            # Add image placeholders
    for image in image_chunks:

        vector = embed_text(
            image["content"]
        )

        store.add_vector(
            vector,
            image
        )

    return store
# Search relevant chunks

def retrieve_chunks(store, query):

    query_vector = embed_text(query)

    results = store.search(
        query_vector,
        k=5
    )

    return results
# Create prompt

def create_prompt(query, chunks):

    context = ""

    for chunk in chunks:

        if chunk["type"] == "text":

            context += (
                f"\nPage {chunk['page']}:\n"
                f"{chunk['content']}\n"
            )

        elif chunk["type"] == "image":

            context += (
                f"\nImage found on "
                f"page {chunk['page']}\n"
            )

    prompt = f"""
You are an intelligent AI assistant.
Use the provided document context to answer the question.

Context:
{context}

Question:
{query}

Answer:
"""

    return prompt


# Main pipeline

def run_rag(pdf_path, query):

    store = build_vector_store(pdf_path)

    chunks = retrieve_chunks(
        store,
        query
    )

    prompt = create_prompt(
        query,
        chunks
    )

    answer = ask_gpt(prompt)

    return answer
