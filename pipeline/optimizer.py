"""
optimizer.py — Prompt Optimization Engine
==========================================
WHAT THIS FILE DOES (in plain English):
  This is the BRAIN of the whole project. It takes a bloated, wordy
  prompt and makes it shorter and cheaper WITHOUT losing meaning.

  Think of it like editing an essay:
  BEFORE: "Could you please, if it's not too much trouble, explain to me
           in comprehensive detail exactly how neural networks function
           and work in the field of machine learning and AI?"
  AFTER:  "Explain how neural networks work in machine learning."
  
  Same question. Half the words. Costs less money.

THREE STRATEGIES APPLIED IN ORDER:
  Strategy C → Strip filler phrases with regex (fast, free, no API call)
  Strategy A → Add ONLY the most relevant document chunks (not whole doc)
  Strategy B → Use Gemini AI to compress the prompt further (the final polish)
"""

import re       # For pattern matching and text replacement
import google.generativeai as genai  # Google's Gemini AI library


def _strip_filler_phrases(text: str) -> str:
    """
    STRATEGY C: Remove common "filler" phrases that add words but no meaning.

    These are polite/verbose phrases people write but that waste tokens:
    - "Can you please explain X" → "Explain X"
    - "I was wondering if you could tell me about X" → "Tell me about X"
    - "As an AI language model, you should..." → (just removed)

    HOW IT WORKS:
    We define patterns using regex (regular expressions).
    Each pattern is replaced with empty string "" (basically deleted).
    The 're.IGNORECASE' flag means "Can you" and "CAN YOU" both match.

    Returns:
      The cleaned text string with filler removed.
    """

    # List of filler patterns to remove.
    # Each is a regex pattern — the \s* means "zero or more spaces"
    filler_patterns = [
        r"can you please\s*",
        r"could you please\s*",
        r"could you\s*",
        r"can you\s*",
        r"i was wondering if\s*",
        r"would you be able to\s*",
        r"i would like you to\s*",
        r"i want you to\s*",
        r"please\s+",             # "please " at start of instructions
        r"in detail\s*",
        r"in great detail\s*",
        r"in comprehensive detail\s*",
        r"thoroughly\s*",
        r"comprehensively\s*",
        r"as an ai language model,?\s*",
        r"as an ai,?\s*",
        r"as a language model,?\s*",
        r"feel free to\s*",
        r"don't hesitate to\s*",
    ]

    cleaned = text
    for pattern in filler_patterns:
        cleaned = re.sub(pattern, "", cleaned, flags=re.IGNORECASE)

    # Clean up any double spaces or leading/trailing whitespace left behind
    cleaned = re.sub(r'\s+', ' ', cleaned).strip()

    # Capitalize first letter if it got lowercased (e.g. "explain X" → "Explain X")
    if cleaned and cleaned[0].islower():
        cleaned = cleaned[0].upper() + cleaned[1:]

    return cleaned


def _build_context_string(retrieved_chunks: list) -> str:
    """
    STRATEGY A: Build a compact context block from ONLY the top-3 chunks.

    Instead of dumping the entire uploaded document into the prompt
    (which costs a ton of tokens), we only include the 3 most relevant
    pieces. We label them "Context 1:", "Context 2:", etc. so the AI
    knows to use them as background information.

    Returns:
      A formatted string like:
      "Relevant Context:
       Context 1: [chunk text]
       Context 2: [chunk text]
       ..."
    Or empty string if no chunks provided.
    """

    if not retrieved_chunks:
        return ""

    context_parts = ["Relevant Context:"]
    for i, chunk in enumerate(retrieved_chunks, 1):
        context_parts.append(f"Context {i}: {chunk}")

    # Join with double newlines for readability
    return "\n\n".join(context_parts)


def optimize_prompt(prompt: str, retrieved_chunks: list, api_key: str) -> str:
    """
    MAIN FUNCTION: Applies all 3 strategies to produce the final optimized prompt.

    PIPELINE ORDER:
      1. Strip filler words (Strategy C) — free, instant
      2. Add filtered context (Strategy A) — free, just string building
      3. Compress with Gemini (Strategy B) — costs 1 small API call

    Parameters:
      prompt           — the user's original text prompt
      retrieved_chunks — top-3 relevant chunks from retriever.py (can be [])
      api_key          — your Gemini API key

    Returns:
      The final optimized prompt string (shorter, but same meaning).
    """

    # -------------------------------------------------------------------------
    # STRATEGY C: Remove filler words first
    # Do this BEFORE adding context, so we don't accidentally strip
    # words from the document chunks
    # -------------------------------------------------------------------------
    cleaned_prompt = _strip_filler_phrases(prompt)

    # -------------------------------------------------------------------------
    # STRATEGY A: Build the context block from relevant chunks only
    # If no document was uploaded, context_string will be ""
    # -------------------------------------------------------------------------
    context_string = _build_context_string(retrieved_chunks)

    # Combine context + cleaned prompt into one string for compression
    if context_string:
        combined = f"{context_string}\n\nQuestion: {cleaned_prompt}"
    else:
        combined = cleaned_prompt

    # -------------------------------------------------------------------------
    # STRATEGY B: Use Gemini to compress the prompt further
    #
    # We ask Gemini itself to be a "prompt compression expert".
    # This is meta: we use an LLM to make prompts shorter for another LLM call.
    # Cost: very small (this is a tiny request)
    # -------------------------------------------------------------------------
    try:
        genai.configure(api_key=api_key)
        model = genai.GenerativeModel("gemini-2.5-flash")

        # This is the system instruction we give to the compression AI
        compression_instruction = """You are a prompt compression expert.
Rewrite the following prompt to be as concise as possible while preserving full meaning and intent.
Remove filler words, redundancy, and unnecessary politeness.
If there is context provided, keep it but summarize it tightly.
Output ONLY the compressed prompt. No explanations, no preamble."""

        compression_request = f"{compression_instruction}\n\nPrompt to compress:\n{combined}"

        response = model.generate_content(compression_request)
        try:
            optimized = response.text.strip()
        except ValueError:
            # Response was safety-blocked; fall back to the cleaned version
            return combined

        # Safety check: if Gemini somehow returns empty, fall back to our cleaned version
        if not optimized:
            return combined

        return optimized

    except Exception as e:
        # If the API call fails (network issue, bad key, etc.),
        # we don't crash the whole app — we just return the partially
        # optimized prompt (after filler removal + context filtering)
        print(f"Compression API call failed: {e}")
        return combined
