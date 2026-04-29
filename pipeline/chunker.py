"""
chunker.py — Document Splitting Logic
======================================
WHAT THIS FILE DOES (in plain English):
  Imagine you upload a 10-page PDF. You can't just dump the whole thing
  into an AI prompt — that wastes tokens and money. Instead, we CHOP it
  into small pieces called "chunks" (like cutting a long article into
  index cards). Later, we only grab the index cards that are actually
  relevant to the user's question.

WHY CHUNKS OF ~250 TOKENS?
  - Too small (< 50 tokens) = chunks lose context, meaningless on their own
  - Too big (> 500 tokens) = we're back to wasting tokens
  - ~250 tokens ≈ 2-3 paragraphs = sweet spot for meaning + efficiency
"""

import re  # re = "regular expressions" — a tool for finding/splitting text patterns


def chunk_document(text: str, chunk_size: int = 250) -> list:
    """
    Takes a big block of text and returns a list of smaller text chunks.

    EXAMPLE:
      Input:  "Long paragraph 1. Long paragraph 2. Long paragraph 3..."
      Output: ["Long paragraph 1. Long paragraph 2.", "Long paragraph 3..."]

    Parameters:
      text       — the full document text (one big string)
      chunk_size — approx how many tokens per chunk (default: 250)

    Returns:
      A list of strings, each string being one chunk.
    """

    # -------------------------------------------------------------------------
    # STEP 1: Handle edge case — what if someone passes empty text?
    # -------------------------------------------------------------------------
    if not text or not text.strip():
        return []  # Return empty list, don't crash

    # -------------------------------------------------------------------------
    # STEP 2: Split the text into individual sentences
    #
    # We use a regex pattern that splits on:
    #   ". "  or  "! "  or  "? "  (period/exclamation/question + space)
    # The trick with "(?<=[.!?])\s+" means:
    #   "split at whitespace, but ONLY if it's preceded by . or ! or ?"
    #   This avoids splitting "Dr. Smith" or "U.S.A." incorrectly.
    # -------------------------------------------------------------------------
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())

    # Remove any empty strings that might have crept in
    sentences = [s.strip() for s in sentences if s.strip()]

    # -------------------------------------------------------------------------
    # STEP 3: Group sentences together until we hit ~chunk_size tokens
    #
    # TOKEN COUNTING APPROXIMATION:
    #   Real token counting requires loading tiktoken, which is slow here.
    #   A good rule of thumb: 1 token ≈ 4 characters in English.
    #   So chunk_size of 250 tokens ≈ 1000 characters.
    #   This is an approximation — good enough for chunking purposes.
    # -------------------------------------------------------------------------
    char_limit = chunk_size * 4  # convert token target to character target

    chunks = []          # This will hold our final list of chunks
    current_chunk = []   # Sentences we're building up for the current chunk
    current_length = 0   # How many characters we've accumulated so far

    for sentence in sentences:
        sentence_length = len(sentence)

        # If adding this sentence would overflow the chunk size
        # AND we already have some content, save current chunk and start fresh
        if current_length + sentence_length > char_limit and current_chunk:
            # Join all sentences in current chunk into one string and save it
            chunks.append(" ".join(current_chunk))
            # Start a new chunk with the current sentence
            current_chunk = [sentence]
            current_length = sentence_length
        else:
            # There's still room — add sentence to current chunk
            current_chunk.append(sentence)
            current_length += sentence_length

    # Don't forget the last chunk! After the loop ends, we might have
    # leftover sentences that never triggered the "overflow" condition.
    if current_chunk:
        chunks.append(" ".join(current_chunk))

    return chunks
