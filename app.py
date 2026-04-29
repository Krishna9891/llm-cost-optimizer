"""
app.py — Main Streamlit Application
=====================================
WHAT THIS FILE DOES (in plain English):
  This is the file you RUN to start the whole app.
  It builds the web interface that users see and interact with.

  HOW STREAMLIT WORKS (if you've never used it):
  - Streamlit is a Python library that turns Python scripts into web apps.
  - Every time the user interacts (clicks a button, types text), the entire
    script runs from top to bottom again. This is Streamlit's "magic".
  - st.write(), st.button(), st.text_area() etc. create UI elements.
  - No HTML, no CSS, no JavaScript needed from your side!

HOW TO RUN THIS APP:
  1. Install dependencies:     pip install -r requirements.txt
  2. Set up your API key:      copy .env.example to .env, add your Gemini key
  3. Start the app:            streamlit run app.py
  4. Open your browser to:     http://localhost:8501
"""

import streamlit as st         # The web UI framework
import os                       # For reading environment variables
import json                     # For displaying the JSON breakdown
from dotenv import load_dotenv  # For loading .env file

# Import our pipeline modules (the files we built in /pipeline/)
from pipeline.chunker   import chunk_document
from pipeline.retriever import retrieve_relevant_chunks
from pipeline.optimizer import optimize_prompt
from pipeline.llm_client import run_both
from pipeline.metrics   import build_comparison

# Import our utility helpers
from utils.helpers import read_uploaded_file, format_cost

# ─────────────────────────────────────────────────────────────────────────────
# SETUP: Load environment variables from .env file
# load_dotenv() reads your .env file and puts the values into os.environ
# so we can access them with os.getenv("GEMINI_API_KEY")
# ─────────────────────────────────────────────────────────────────────────────
load_dotenv()


# ─────────────────────────────────────────────────────────────────────────────
# PAGE CONFIGURATION
# Must be the FIRST Streamlit command called (Streamlit rule!)
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="RAG LLM Cost Optimizer",
    page_icon="💰",
    layout="wide",          # Use full browser width (not narrow centered column)
    initial_sidebar_state="collapsed"
)


# ─────────────────────────────────────────────────────────────────────────────
# CUSTOM CSS
# We inject a tiny bit of CSS to make things look a bit nicer.
# st.markdown() with unsafe_allow_html=True lets us write raw HTML/CSS.
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    /* Make the metric cards look cleaner */
    [data-testid="stMetricValue"] {
        font-size: 1.8rem;
        font-weight: 700;
    }
    /* Add a subtle background to text areas */
    .stTextArea textarea {
        font-family: monospace;
        font-size: 0.9rem;
    }
    /* Style the main title */
    .main-title {
        text-align: center;
        padding: 1rem 0;
        border-bottom: 2px solid #f0f0f0;
        margin-bottom: 2rem;
    }
    /* Green color for savings */
    .savings-positive {
        color: #00a86b;
        font-weight: bold;
    }
    /* Section headers */
    .section-header {
        font-size: 1.1rem;
        font-weight: 600;
        color: #444;
        padding: 0.5rem 0;
        border-bottom: 1px solid #eee;
        margin-bottom: 1rem;
    }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# HEADER
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="main-title">
    <h1>💰 RAG-Based LLM Cost Optimizer</h1>
    <p style="color: #666; font-size: 1.1rem;">
        See exactly how much money and tokens you save with prompt optimization
    </p>
</div>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# API KEY HANDLING
# We try to get it from .env first. If not found, show an input box in the UI.
# This way the app works both locally (via .env) and in shared demos.
# ─────────────────────────────────────────────────────────────────────────────
api_key = os.getenv("GEMINI_API_KEY", "")

if not api_key:
    st.warning("⚠️ No API key found in .env file. Enter it below to continue.")
    st.markdown("""
    **How to get a FREE Gemini API key:**
    1. Go to → [Google AI Studio](https://aistudio.google.com/app/apikey)
    2. Click **"Create API Key"**
    3. Copy it and either:
       - Paste below (works for this session only), OR
       - Add it to your `.env` file as `GEMINI_API_KEY=your_key` (permanent)
    """)
    api_key = st.text_input(
        "Gemini API Key",
        type="password",          # Shows as dots so key is hidden
        placeholder="AIza...",
        help="Your key stays in your browser and is never stored anywhere."
    )


# ─────────────────────────────────────────────────────────────────────────────
# MAIN LAYOUT
# We split the page into two columns: inputs on left, outputs on right
# st.columns([1, 1.5]) means left is 1 unit wide, right is 1.5 units wide
# ─────────────────────────────────────────────────────────────────────────────
left_col, right_col = st.columns([1, 1.5], gap="large")


# ─────────────────────────────────────────────────────────────────────────────
# LEFT COLUMN: Inputs
# ─────────────────────────────────────────────────────────────────────────────
with left_col:
    st.markdown("### 📝 Your Input")

    # Big text area for the user's prompt
    user_prompt = st.text_area(
        "Enter your prompt",
        height=220,
        placeholder=(
            "Example: Could you please explain to me in comprehensive detail "
            "exactly how the attention mechanism works in transformer architecture, "
            "and why it was such an important breakthrough in natural language processing?"
        ),
        help="Type any question or instruction. Filler words like 'Could you please' "
             "will be stripped automatically."
    )

    # File uploader for optional document
    st.markdown("**Upload a document (optional)**")
    st.caption("Upload a .txt file to enable RAG — the system will find the most "
               "relevant parts and inject only those into the prompt.")
    uploaded_file = st.file_uploader(
        "Choose a .txt file",
        type=["txt"],
        help="Upload any .txt document. The system will chunk it and retrieve "
             "only the top-3 most relevant sections for your prompt."
    )

    # Show a hint about the sample doc
    st.info(
        "💡 **Test with sample doc:** Use the file `sample_docs/sample.txt` "
        "included in the project folder — it's about ML and Transformers, "
        "perfect for testing RAG retrieval.",
        icon="💡"
    )

    # The main action button
    # st.button returns True when clicked, False otherwise
    run_button = st.button(
        "🚀 Optimize & Compare",
        use_container_width=True,   # Make button full width of column
        type="primary",             # Blue/highlighted style
        disabled=not api_key        # Grey out if no API key provided
    )


# ─────────────────────────────────────────────────────────────────────────────
# RIGHT COLUMN: Outputs
# This section only runs when the button is clicked AND we have a prompt
# ─────────────────────────────────────────────────────────────────────────────
with right_col:

    if run_button:

        # ----------------------------------------------------------------
        # VALIDATION: Check we have everything we need before running
        # ----------------------------------------------------------------
        if not user_prompt.strip():
            st.error("❌ Please enter a prompt first!")
            st.stop()   # Stop execution here, don't run the pipeline

        if not api_key.strip():
            st.error("❌ Please provide your Gemini API key!")
            st.stop()

        # ----------------------------------------------------------------
        # RUN THE PIPELINE
        # We wrap everything in a progress indicator so the user knows
        # something is happening (the pipeline takes 5-15 seconds)
        # ----------------------------------------------------------------
        with st.spinner("🔄 Running optimization pipeline... (this takes ~10 seconds)"):

            # ── STEP 1: Read uploaded document (if any) ─────────────────
            document_text = ""
            if uploaded_file is not None:
                document_text = read_uploaded_file(uploaded_file)

            # ── STEP 2: Chunk the document (if we have one) ──────────────
            chunks = []
            if document_text:
                chunks = chunk_document(document_text)
                # Show a tiny status message (appears then disappears)
                st.toast(f"📄 Document split into {len(chunks)} chunks")

            # ── STEP 3: Retrieve relevant chunks via RAG ─────────────────
            retrieved_chunks = []
            if chunks:
                retrieved_chunks = retrieve_relevant_chunks(user_prompt, chunks, top_k=3)
                st.toast(f"🔍 Retrieved {len(retrieved_chunks)} relevant chunks")

            # ── STEP 4: Optimize the prompt ───────────────────────────────
            try:
                optimized_prompt = optimize_prompt(user_prompt, retrieved_chunks, api_key)
            except Exception as e:
                st.error(f"❌ Optimization failed: {e}")
                st.stop()

            # Build the original prompt (with context if we have any)
            if retrieved_chunks:
                context_block = "\n\n".join([f"Context {i+1}: {c}"
                                             for i, c in enumerate(retrieved_chunks)])
                original_with_context = f"Relevant Context:\n{context_block}\n\nQuestion: {user_prompt}"
            else:
                original_with_context = user_prompt

            # ── STEP 5 & 6: Call Gemini twice (original + optimized) ──────
            try:
                llm_results = run_both(original_with_context, optimized_prompt, api_key)
            except Exception as e:
                st.error(f"❌ API calls failed: {e}")
                st.stop()

            # ── STEP 7 & 8: Calculate metrics and build comparison ────────
            comparison = build_comparison(
                original_prompt=original_with_context,
                optimized_prompt=optimized_prompt,
                orig_llm_result=llm_results["original"],
                opt_llm_result=llm_results["optimized"]
            )

        # ── End of spinner ────────────────────────────────────────────────

        # If there were API errors, show them
        if comparison.get("original_error") or comparison.get("optimized_error"):
            if comparison.get("original_error"):
                st.error(f"⚠️ Error on original prompt: {comparison['original_error']}")
            if comparison.get("optimized_error"):
                st.error(f"⚠️ Error on optimized prompt: {comparison['optimized_error']}")
            if not comparison["original_response"] and not comparison["optimized_response"]:
                st.stop()

        st.success("✅ Done! Here's your optimization report:")
        st.markdown("---")

        # ================================================================
        # SECTION 1: PROMPTS COMPARISON
        # ================================================================
        st.markdown('<div class="section-header">📋 Section 1 — Prompts: Before vs After</div>',
                    unsafe_allow_html=True)

        prompt_col1, prompt_col2 = st.columns(2)

        with prompt_col1:
            st.markdown("**🔴 Original Prompt**")
            st.text_area(
                "original_prompt_display",
                value=comparison["original_prompt"],
                height=160,
                disabled=True,              # Read-only
                label_visibility="collapsed"
            )
            st.caption(f"Tokens: {comparison['original_total_tokens']:,} "
                       f"(in: {comparison['original_input_tokens']:,} + "
                       f"out: {comparison['original_output_tokens']:,})")

        with prompt_col2:
            st.markdown("**🟢 Optimized Prompt**")
            st.text_area(
                "optimized_prompt_display",
                value=comparison["optimized_prompt"],
                height=160,
                disabled=True,
                label_visibility="collapsed"
            )
            st.caption(f"Tokens: {comparison['optimized_total_tokens']:,} "
                       f"(in: {comparison['optimized_input_tokens']:,} + "
                       f"out: {comparison['optimized_output_tokens']:,})")

        st.markdown("---")

        # ================================================================
        # SECTION 2: SAVINGS METRICS
        # Big number cards showing the key savings stats
        # ================================================================
        st.markdown('<div class="section-header">💸 Section 2 — Savings Summary</div>',
                    unsafe_allow_html=True)

        m1, m2, m3, m4 = st.columns(4)

        with m1:
            reduction = comparison["token_reduction_pct"]
            # Delta shows change vs baseline — negative reduction = good (green arrow)
            st.metric(
                label="Token Reduction",
                value=f"{reduction:.1f}%",
                delta=f"-{reduction:.1f}%" if reduction > 0 else "0%",
                delta_color="normal"
            )

        with m2:
            tokens_saved = comparison["tokens_saved"]
            st.metric(
                label="Tokens Saved",
                value=f"{tokens_saved:,}",
                delta=f"-{tokens_saved:,}" if tokens_saved > 0 else "0",
                delta_color="normal"
            )

        with m3:
            st.metric(
                label="Original Cost",
                value=format_cost(comparison["original_cost_usd"])
            )

        with m4:
            cost_saved = comparison["cost_saved_usd"]
            st.metric(
                label="Cost Saved",
                value=format_cost(cost_saved),
                delta=f"-{format_cost(cost_saved)}" if cost_saved > 0 else "$0",
                delta_color="normal"
            )

        # Insight message based on results
        if comparison["token_reduction_pct"] > 20:
            st.success(
                f"🎉 Excellent! You reduced your prompt by {comparison['token_reduction_pct']:.1f}% "
                f"and saved {comparison['tokens_saved']:,} tokens. "
                f"At scale (1M requests/day), that would save "
                f"${comparison['cost_saved_usd'] * 1_000_000:.2f}/day!"
            )
        elif comparison["token_reduction_pct"] > 0:
            st.info(
                f"ℹ️ Saved {comparison['token_reduction_pct']:.1f}% tokens. "
                f"Already a great prompt — small but real savings."
            )
        else:
            st.warning(
                "⚠️ The optimized prompt is similar in length. "
                "This can happen with very short or already-concise prompts."
            )

        st.markdown("---")

        # ================================================================
        # SECTION 3: RESPONSES SIDE BY SIDE
        # ================================================================
        st.markdown('<div class="section-header">🤖 Section 3 — AI Responses: Side by Side</div>',
                    unsafe_allow_html=True)
        st.caption("Same question, same AI model — compare quality with your own eyes.")

        resp_col1, resp_col2 = st.columns(2)

        with resp_col1:
            st.markdown("**🔴 Original Response**")
            if comparison["original_response"]:
                st.markdown(
                    f'<div style="background:#fff5f5; border-left: 4px solid #ff6b6b; '
                    f'padding: 1rem; border-radius: 4px; font-size: 0.9rem; '
                    f'color: #1a1a1a; max-height: 400px; overflow-y: auto;">'
                    f'{comparison["original_response"]}'
                    f'</div>',
                    unsafe_allow_html=True
                )
            else:
                st.warning("No response (API error)")

        with resp_col2:
            st.markdown("**🟢 Optimized Response**")
            if comparison["optimized_response"]:
                st.markdown(
                    f'<div style="background:#f0fff4; border-left: 4px solid #51cf66; '
                    f'padding: 1rem; border-radius: 4px; font-size: 0.9rem; '
                    f'color: #1a1a1a; max-height: 400px; overflow-y: auto;">'
                    f'{comparison["optimized_response"]}'
                    f'</div>',
                    unsafe_allow_html=True
                )
            else:
                st.warning("No response (API error)")

        st.markdown("---")

        # ================================================================
        # SECTION 4: FULL JSON BREAKDOWN (collapsible)
        # ================================================================
        with st.expander("🔍 Section 4 — Full Data Breakdown (click to expand)"):
            st.caption(
                "This is the raw result object from the pipeline. "
                "Useful for debugging and for your project report/demo."
            )

            # Build a clean version of the dict for display
            display_data = {
                "prompts": {
                    "original_prompt": comparison["original_prompt"],
                    "optimized_prompt": comparison["optimized_prompt"],
                },
                "tokens": {
                    "original_input_tokens":   comparison["original_input_tokens"],
                    "original_output_tokens":  comparison["original_output_tokens"],
                    "original_total_tokens":   comparison["original_total_tokens"],
                    "optimized_input_tokens":  comparison["optimized_input_tokens"],
                    "optimized_output_tokens": comparison["optimized_output_tokens"],
                    "optimized_total_tokens":  comparison["optimized_total_tokens"],
                    "tokens_saved":            comparison["tokens_saved"],
                    "token_reduction_pct":     f"{comparison['token_reduction_pct']}%",
                },
                "costs_usd": {
                    "original_cost":  comparison["original_cost_usd"],
                    "optimized_cost": comparison["optimized_cost_usd"],
                    "cost_saved":     comparison["cost_saved_usd"],
                },
                "responses": {
                    "original_response":  comparison["original_response"][:300] + "..."
                                          if len(comparison["original_response"]) > 300
                                          else comparison["original_response"],
                    "optimized_response": comparison["optimized_response"][:300] + "..."
                                          if len(comparison["optimized_response"]) > 300
                                          else comparison["optimized_response"],
                }
            }

            st.json(display_data)

    # Show a placeholder message when the app first loads (button not clicked yet)
    elif not run_button:
        st.markdown("""
        <div style="text-align: center; padding: 4rem 2rem; color: #999;">
            <div style="font-size: 4rem;">💡</div>
            <h3 style="color: #bbb;">Results will appear here</h3>
            <p>Enter your prompt on the left and click <strong>Optimize & Compare</strong></p>
            <hr style="border-color: #eee; margin: 2rem 0;">
            <p style="font-size: 0.9rem;">
                <strong>What this app does:</strong><br>
                Takes your prompt → Strips filler words → Retrieves relevant context (RAG)<br>
                → Compresses with Gemini → Calls Gemini twice → Shows you the savings
            </p>
        </div>
        """, unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# FOOTER
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    "<div style='text-align: center; color: #999; font-size: 0.8rem;'>"
    "RAG-Based LLM Cost Optimizer | Built with Streamlit + Google Gemini | "
    "Free API tier — no credit card needed"
    "</div>",
    unsafe_allow_html=True
)
