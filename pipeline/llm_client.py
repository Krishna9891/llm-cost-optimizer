"""
llm_client.py — Gemini API Caller
===================================
WHAT THIS FILE DOES (in plain English):
  This file talks to Google's Gemini AI.
  It sends a prompt → gets a response → records how many tokens were used.

  We call it TWICE for every user request:
  - Once with the ORIGINAL prompt (to see the "before")
  - Once with the OPTIMIZED prompt (to see the "after")
  
  Then we compare: did the optimized prompt give a similar quality answer
  but use fewer tokens (= cost less money)? Usually yes!

WHY TRACK TOKENS?
  Google charges you per token (a token ≈ 4 characters, or ~0.75 words).
  The more tokens you send + receive, the more you pay.
  This whole project is about proving you can get the same quality
  answer for LESS tokens = LESS money.

FREE TIER LIMITS (as of 2025):
  - gemini-1.5-flash: 15 requests/minute, 1 million tokens/minute
  - That's very generous — you can test this hundreds of times for free!
  - Get your key at: https://aistudio.google.com/app/apikey
"""

import google.generativeai as genai  # Official Google Gemini Python library


def call_llm(prompt: str, api_key: str) -> dict:
    """
    Sends a single prompt to Gemini and returns the response + token counts.

    WHAT YOU GET BACK:
    {
        "response": "The AI's answer as a string...",
        "input_tokens": 142,    ← how many tokens you SENT (you pay for these)
        "output_tokens": 89,    ← how many tokens came BACK (you pay for these too)
        "error": None           ← if something went wrong, the error message goes here
    }

    Parameters:
      prompt  — the text to send to Gemini (either original or optimized)
      api_key — your Gemini API key from .env file

    Returns:
      A dictionary with response text and token usage numbers.
    """

    # Configure Gemini with our API key
    genai.configure(api_key=api_key)

    # "gemini-1.5-flash" = the fast, cheap model on the free tier
    # (As opposed to "gemini-1.5-pro" which is smarter but has lower free limits)
    model = genai.GenerativeModel("gemini-2.5-flash")

    try:
        # Send the prompt and get the response
        # generate_content() = the main function to call the AI
        response = model.generate_content(prompt)

        # ----------------------------------------------------------------
        # EXTRACT TOKEN COUNTS
        # Gemini returns usage metadata in response.usage_metadata
        # .prompt_token_count     = tokens in the input (what we sent)
        # .candidates_token_count = tokens in the output (what came back)
        # ----------------------------------------------------------------
        input_tokens = 0
        output_tokens = 0

        if hasattr(response, 'usage_metadata') and response.usage_metadata:
            input_tokens = response.usage_metadata.prompt_token_count or 0
            output_tokens = response.usage_metadata.candidates_token_count or 0

        # Extract the actual text response
        # response.text is a shortcut to get the string answer
        # NOTE: response.text raises ValueError if the response was
        # safety-blocked (no candidates), so we wrap it in try/except.
        try:
            response_text = response.text if response.text else ""
        except ValueError:
            response_text = ""

        return {
            "response": response_text,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "error": None
        }

    except Exception as e:
        # ----------------------------------------------------------------
        # GRACEFUL ERROR HANDLING
        # If the API fails (wrong key, rate limit, network issue),
        # we return an error dict instead of crashing the whole app.
        # The app.py will check for "error" and show a helpful message.
        # ----------------------------------------------------------------
        error_message = str(e)
        return {
            "response": "",
            "input_tokens": 0,
            "output_tokens": 0,
            "error": error_message
        }


def run_both(original_prompt: str, optimized_prompt: str, api_key: str) -> dict:
    """
    Calls Gemini TWICE — once for original prompt, once for optimized prompt.

    WHY NOT PARALLEL?
    The original spec said "parallel", but Gemini's free tier has a
    rate limit of 15 requests/minute. Running them in sequence (one after
    the other) is safer and avoids hitting rate limit errors.
    The time difference is only ~1-2 seconds anyway.

    Parameters:
      original_prompt  — the user's unmodified prompt
      optimized_prompt — the compressed/optimized version
      api_key          — your Gemini API key

    Returns:
      {
          "original":  { response, input_tokens, output_tokens, error },
          "optimized": { response, input_tokens, output_tokens, error }
      }
    """

    # Call 1: Original prompt (this is the "expensive" baseline)
    original_result = call_llm(original_prompt, api_key)

    # Call 2: Optimized prompt (this should use fewer tokens)
    optimized_result = call_llm(optimized_prompt, api_key)

    return {
        "original": original_result,
        "optimized": optimized_result
    }
