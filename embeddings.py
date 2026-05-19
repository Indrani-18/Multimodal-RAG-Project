from sentence_transformers import SentenceTransformer


model = SentenceTransformer(
    'all-MiniLM-L6-v2'
)


# Generate embeddings

def embed_text(text):

    embedding = model.encode(text)

    return embedding