"""
retriever.py — RAG Retrieval Engine
=====================================
WHAT THIS FILE DOES (in plain English):
  This is the "R" in RAG (Retrieval-Augmented Generation).
  
  ANALOGY: Imagine a library with 1000 books. You have a question.
  A smart librarian doesn't hand you all 1000 books — they pick
  the 3 most relevant ones. That's EXACTLY what this file does.

  HOW IT WORKS:
  1. We convert the user's question into a list of numbers (a "vector" or
     "embedding"). Think of it like GPS coordinates for the MEANING of text.
  2. We convert each document chunk into its own list of numbers.
  3. We use "cosine similarity" to measure how close the question's
     coordinates are to each chunk's coordinates.
  4. The 3 closest chunks = most relevant context. We return those.

WHAT IS COSINE SIMILARITY?
  Imagine two arrows pointing in different directions in space.
  Cosine similarity = how much they point in the SAME direction.
  - Score of 1.0 = identical meaning
  - Score of 0.0 = completely unrelated
  We pick the chunks with the highest scores.
"""

import numpy as np  # numpy: the math library for working with arrays of numbers
from sentence_transformers import SentenceTransformer  # The AI model that converts text → numbers
from sklearn.metrics.pairwise import cosine_similarity  # The math for measuring similarity


# -------------------------------------------------------------------------
# We load the model ONCE at module level (not inside the function).
# WHY? Loading a model takes ~2-3 seconds. If we loaded it inside the
# function, it would reload every time we call retrieve_relevant_chunks().
# Loading it here = loads once when the file is first imported.
#
# "all-MiniLM-L6-v2" is a small, fast, free model — perfect for our use case.
# It converts any text into a 384-dimensional vector (list of 384 numbers).
# -------------------------------------------------------------------------
_model = None  # We use lazy loading — only load when first needed


def _get_model():
    """
    Returns the sentence transformer model, loading it only once.
    This pattern is called 'lazy initialization'.
    """
    global _model
    if _model is None:
        # This downloads ~90MB on first run (then caches it forever)
        _model = SentenceTransformer("all-MiniLM-L6-v2")
    return _model


def retrieve_relevant_chunks(query: str, chunks: list, top_k: int = 3) -> list:
    """
    Finds the top_k most relevant chunks for a given query.

    EXAMPLE:
      query  = "How does the attention mechanism work?"
      chunks = ["Chunk about cats...", "Chunk about transformers...",
                "Chunk about attention layers...", "Chunk about food..."]
      Output = ["Chunk about attention layers...", "Chunk about transformers..."]
                (the 2 most relevant, in order of relevance)

    Parameters:
      query   — the user's original question/prompt
      chunks  — list of document chunks from chunker.py
      top_k   — how many relevant chunks to return (default: 3)

    Returns:
      List of the most relevant chunk strings, sorted by relevance (best first).
    """

    # -------------------------------------------------------------------------
    # EDGE CASE: No chunks available (user didn't upload a document)
    # -------------------------------------------------------------------------
    if not chunks:
        return []

    # -------------------------------------------------------------------------
    # EDGE CASE: If we have fewer chunks than top_k, just return all of them
    # -------------------------------------------------------------------------
    top_k = min(top_k, len(chunks))

    try:
        model = _get_model()

        # ---------------------------------------------------------------------
        # STEP 1: Convert query text → embedding (list of 384 numbers)
        # The [0] at the end: model.encode returns a 2D array, we want 1D
        # ---------------------------------------------------------------------
        query_embedding = model.encode([query])  # Shape: (1, 384)

        # ---------------------------------------------------------------------
        # STEP 2: Convert ALL chunks → embeddings
        # This gives us a 2D array: (number_of_chunks, 384)
        # Each row = one chunk's embedding
        # ---------------------------------------------------------------------
        chunk_embeddings = model.encode(chunks)  # Shape: (num_chunks, 384)

        # ---------------------------------------------------------------------
        # STEP 3: Compute cosine similarity between query and every chunk
        #
        # cosine_similarity(query_embedding, chunk_embeddings) gives us:
        #   [[0.82, 0.21, 0.75, 0.09]]  ← similarity score for each chunk
        #   (1 row because we have 1 query, N columns for N chunks)
        #
        # .flatten() converts [[0.82, 0.21, ...]] → [0.82, 0.21, ...]
        # ---------------------------------------------------------------------
        similarities = cosine_similarity(query_embedding, chunk_embeddings).flatten()

        # ---------------------------------------------------------------------
        # STEP 4: Get indices of top_k highest similarity scores
        #
        # np.argsort([0.82, 0.21, 0.75]) → [1, 2, 0]  (indices sorted low→high)
        # [-top_k:] grabs the last top_k items = highest scores
        # [::-1] reverses so best score is first
        # ---------------------------------------------------------------------
        top_indices = np.argsort(similarities)[-top_k:][::-1]

        # Return the actual chunk text strings (not the numbers)
        return [chunks[i] for i in top_indices]

    except Exception as e:
        # If something goes wrong with embeddings, return empty list gracefully
        print(f"Retrieval error: {e}")
        return []
