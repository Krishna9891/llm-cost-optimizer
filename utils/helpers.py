"""
utils/helpers.py — Shared Utility Functions
============================================
WHAT THIS FILE DOES (in plain English):
  This is the "miscellaneous drawer" of the project.
  Small helper functions that are used in multiple places go here,
  so we don't have to copy-paste them into every file.

  Current helpers:
  - read_uploaded_file()  → reads text from .txt files uploaded in Streamlit
  - format_cost()         → formats tiny dollar numbers nicely for display
  - format_percentage()   → formats percentage numbers nicely
"""


def read_uploaded_file(uploaded_file) -> str:
    """
    Reads text content from a file uploaded via Streamlit's file_uploader.

    CONTEXT: When a user uploads a .txt file in the app, Streamlit gives us
    a special "UploadedFile" object (not a regular Python file). This function
    handles reading it properly.

    SUPPORTED FORMATS: .txt files only (simple and dependency-free)

    Parameters:
      uploaded_file — the Streamlit UploadedFile object (or None)

    Returns:
      String of the file's text content, or "" if something goes wrong.
    """

    if uploaded_file is None:
        return ""

    try:
        # uploaded_file.read() gives us raw bytes (binary data)
        # .decode("utf-8") converts bytes → regular Python string
        # "utf-8" is the standard text encoding — handles English + most special chars
        # errors="replace" means: if there's a weird character, replace it with ?
        # instead of crashing
        content = uploaded_file.read().decode("utf-8", errors="replace")
        return content.strip()

    except Exception as e:
        print(f"Error reading uploaded file: {e}")
        return ""


def format_cost(cost_usd: float) -> str:
    """
    Formats a tiny USD cost number into a readable string.

    The costs we deal with are TINY (like $0.000045), which Python
    would show as "4.5e-05" in scientific notation — confusing!
    This function always shows it as a decimal with enough digits.

    EXAMPLES:
      format_cost(0.000045)  → "$0.000045"
      format_cost(0.0)       → "$0.000000"
      format_cost(0.001234)  → "$0.001234"

    Parameters:
      cost_usd — float cost in US dollars

    Returns:
      Formatted string like "$0.000045"
    """
    return f"${cost_usd:.6f}"


def format_percentage(pct: float) -> str:
    """
    Formats a percentage number with a + or - sign and 1 decimal place.

    EXAMPLES:
      format_percentage(34.5)   → "+34.5%"
      format_percentage(-5.2)   → "-5.2%"
      format_percentage(0.0)    → "0.0%"

    Parameters:
      pct — the percentage as a float

    Returns:
      Formatted percentage string
    """
    if pct > 0:
        return f"+{pct:.1f}%"
    elif pct < 0:
        return f"{pct:.1f}%"
    else:
        return "0.0%"
