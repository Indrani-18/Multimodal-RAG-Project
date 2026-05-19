import faiss
import numpy as np


class VectorStore:

    def __init__(self, dimension=384):

        self.index = faiss.IndexFlatL2(dimension)

        self.metadata = []

    def add_vector(self, vector, metadata):

        vector = np.array(
            [vector]
        ).astype("float32")

        self.index.add(vector)

        self.metadata.append(metadata)

    def search(self, query_vector, k=5):

        query_vector = np.array(
            [query_vector]
        ).astype("float32")

        distances, indices = self.index.search(
            query_vector,
            k
        )
        results = []

        for idx in indices[0]:

            if idx < len(self.metadata):
                results.append(self.metadata[idx])

        return results
