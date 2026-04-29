"""
metrics.py — Token Counter & Cost Calculator
=============================================
WHAT THIS FILE DOES (in plain English):
  This is the "accountant" of the project. It counts tokens and calculates
  exactly how much money was spent on each API call.

  It answers the key questions:
  - "How many tokens did the original prompt use?"
  - "How many tokens did the optimized prompt use?"
  - "How much money did we save?"
  - "What percentage smaller was the optimized prompt?"

WHAT IS A TOKEN?
  LLMs don't read words — they read "tokens".
  A token is roughly 3-4 characters, or about 0.75 words.
  Examples:
  - "hello" = 1 token
  - "optimization" = 3 tokens  
  - "I love machine learning" = 4 tokens
  
  You're billed per token, so fewer tokens = less money.

GEMINI 1.5 FLASH PRICING (as of 2025, free up to limits):
  Input:  $0.075 per 1,000,000 tokens = $0.000075 per 1,000 tokens
  Output: $0.30  per 1,000,000 tokens = $0.000300 per 1,000 tokens
  
  These are tiny numbers, but at scale (millions of requests) it adds up fast.
  That's why companies care about prompt optimization!
"""

import tiktoken  # OpenAI's token counting library — works for estimating all LLM tokens


def count_tokens(text: str) -> int:
    """
    Counts approximately how many tokens a string of text uses.

    We use tiktoken with "cl100k_base" encoding.
    This is OpenAI's encoding — Gemini uses its own tokenizer,
    but cl100k_base gives a very close approximation and is
    free/offline (no API call needed).

    EXAMPLE:
      count_tokens("Hello, how are you?") → 5

    Parameters:
      text — any string of text

    Returns:
      Integer: the number of tokens in the text
    """

    if not text:
        return 0

    try:
        # Load the cl100k_base encoding (used by GPT-4, close to Gemini)
        # This is cached after first load — fast on subsequent calls
        encoding = tiktoken.get_encoding("cl100k_base")

        # encode() converts text → list of token IDs
        # len() of that list = number of tokens
        tokens = encoding.encode(text)
        return len(tokens)

    except Exception:
        # Fallback: rough approximation if tiktoken fails
        # (1 token ≈ 4 characters is a widely-used rule of thumb)
        return max(1, len(text) // 4)


def calculate_cost(input_tokens: int, output_tokens: int, model: str = "flash") -> float:
    """
    Calculates the USD cost of one API call based on token counts.

    PRICING TABLE (hardcoded — update if Google changes their prices):
      gemini-1.5-flash:
        Input:  $0.075  per 1M tokens
        Output: $0.30   per 1M tokens

    EXAMPLE:
      calculate_cost(500, 200) → 0.0000975
      (500 * 0.000000075) + (200 * 0.0000003) = $0.0000975

    Parameters:
      input_tokens  — tokens sent TO the model (the prompt)
      output_tokens — tokens received FROM the model (the response)
      model         — which model (currently only "flash" supported)

    Returns:
      Float: cost in USD (will be a very small number like 0.000045)
    """

    # Pricing per SINGLE token (not per 1000, not per 1M — per 1)
    # We store it this way to keep the math simple: tokens × price_per_token
    pricing = {
        "flash": {
            "input":  0.075  / 1_000_000,   # $0.075 per million → per token
            "output": 0.30   / 1_000_000,   # $0.30  per million → per token
        }
    }

    # Use "flash" as default if model not found in our pricing table
    model_pricing = pricing.get(model, pricing["flash"])

    input_cost  = input_tokens  * model_pricing["input"]
    output_cost = output_tokens * model_pricing["output"]

    return input_cost + output_cost


def build_comparison(
    original_prompt: str,
    optimized_prompt: str,
    orig_llm_result: dict,
    opt_llm_result: dict
) -> dict:
    """
    Assembles the final comparison object that the UI displays.

    This function takes all the raw data and packages it into one
    clean dictionary with everything the UI needs to show.

    WHAT "ORIG_LLM_RESULT" LOOKS LIKE (comes from llm_client.py):
    {
        "response": "AI's answer text...",
        "input_tokens": 142,
        "output_tokens": 89,
        "error": None
    }

    Parameters:
      original_prompt  — the unmodified user prompt
      optimized_prompt — the compressed version
      orig_llm_result  — result dict from call_llm(original_prompt)
      opt_llm_result   — result dict from call_llm(optimized_prompt)

    Returns:
      Complete comparison dict (see structure below).
    """

    # -------------------------------------------------------------------------
    # TOKEN COUNTS
    # We use the ACTUAL token counts from the API response when available
    # (because the API tracks this precisely), but fall back to our local
    # tiktoken estimate if the API didn't return usage data.
    # -------------------------------------------------------------------------
    orig_input_tokens  = orig_llm_result.get("input_tokens") or count_tokens(original_prompt)
    orig_output_tokens = orig_llm_result.get("output_tokens") or count_tokens(orig_llm_result.get("response", ""))

    opt_input_tokens   = opt_llm_result.get("input_tokens") or count_tokens(optimized_prompt)
    opt_output_tokens  = opt_llm_result.get("output_tokens") or count_tokens(opt_llm_result.get("response", ""))

    # Total tokens = what you sent + what came back (both cost money)
    orig_total_tokens = orig_input_tokens + orig_output_tokens
    opt_total_tokens  = opt_input_tokens  + opt_output_tokens

    # -------------------------------------------------------------------------
    # COST CALCULATIONS
    # -------------------------------------------------------------------------
    original_cost  = calculate_cost(orig_input_tokens, orig_output_tokens)
    optimized_cost = calculate_cost(opt_input_tokens, opt_output_tokens)
    cost_saved     = max(0.0, original_cost - optimized_cost)  # Can't save negative money

    # -------------------------------------------------------------------------
    # PERCENTAGE CALCULATIONS
    # token_reduction_pct = how much smaller (%) the optimized prompt is
    #
    # EXAMPLE: original=200 tokens, optimized=120 tokens
    #   reduction = (200 - 120) / 200 * 100 = 40% reduction
    # -------------------------------------------------------------------------
    if orig_total_tokens > 0:
        token_reduction_pct = ((orig_total_tokens - opt_total_tokens) / orig_total_tokens) * 100
    else:
        token_reduction_pct = 0.0

    tokens_saved = orig_total_tokens - opt_total_tokens

    # -------------------------------------------------------------------------
    # FINAL RESULT OBJECT
    # This is what gets displayed in the Streamlit UI
    # -------------------------------------------------------------------------
    return {
        # The prompts themselves
        "original_prompt":        original_prompt,
        "optimized_prompt":       optimized_prompt,

        # Token counts
        "original_input_tokens":  orig_input_tokens,
        "original_output_tokens": orig_output_tokens,
        "original_total_tokens":  orig_total_tokens,
        "optimized_input_tokens": opt_input_tokens,
        "optimized_output_tokens":opt_output_tokens,
        "optimized_total_tokens": opt_total_tokens,
        "tokens_saved":           tokens_saved,
        "token_reduction_pct":    round(token_reduction_pct, 1),

        # Costs in USD
        "original_cost_usd":      original_cost,
        "optimized_cost_usd":     optimized_cost,
        "cost_saved_usd":         cost_saved,

        # AI responses
        "original_response":      orig_llm_result.get("response", ""),
        "optimized_response":     opt_llm_result.get("response", ""),

        # Any errors that occurred
        "original_error":         orig_llm_result.get("error"),
        "optimized_error":        opt_llm_result.get("error"),
    }
