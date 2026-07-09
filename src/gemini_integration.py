"""
gemini_integration.py
----------------------
Generates a plain-language fraud-risk explanation for a single transaction
using Google's Gemini API.

This replaces the project's previous DeepSeek integration. Swapping LLM
providers only required changes in this one file -- the rest of the app
talks to `get_explanation()` and never has to know which model is behind
it, which is the whole point of isolating it like this.

Setup
-----
1. Get a free API key from https://aistudio.google.com/app/apikey
2. Put it in a `.env` file at the project root:
       GEMINI_API_KEY=your-key-here
3. (Optional) override the model with GEMINI_MODEL in the same .env file.
   Defaults to "gemini-2.5-flash", a fast, low-cost model that's a good
   fit for this kind of short, structured explanation task.
"""

import os

from dotenv import load_dotenv

load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

try:
    from google import genai
except ImportError:  # pragma: no cover - surfaced as a friendly message instead of a crash
    genai = None


def _build_client():
    if genai is None or not API_KEY:
        return None
    return genai.Client(api_key=API_KEY)


_client = _build_client()


def _format_transaction(transaction):
    """Render a transaction (pandas Series or dict) as readable key/value lines."""
    if hasattr(transaction, "to_dict"):
        data = transaction.to_dict()
    else:
        data = dict(transaction)

    # These are derived/internal columns the model already "knows about"
    # implicitly via the rest of the prompt; showing them as raw numbers
    # (e.g. anomaly_score: 87.3) without context can confuse the LLM, so we
    # surface them separately below instead.
    skip = {"is_anomaly", "anomaly_score"}
    lines = [f"- {key}: {value}" for key, value in data.items() if key not in skip]
    return "\n".join(lines)


def _build_anomaly_note(transaction):
    """Summarize the model's own verdict, so Gemini's explanation is consistent with it."""
    getter = transaction.get if hasattr(transaction, "get") else lambda *_a: None
    is_anomaly = getter("is_anomaly", None)
    anomaly_score = getter("anomaly_score", None)

    if is_anomaly is None:
        return ""

    verdict = "ANOMALOUS" if is_anomaly else "normal"
    if anomaly_score is not None:
        return (
            f"\nOur anomaly-detection model flagged this transaction as {verdict} "
            f"with a risk score of {float(anomaly_score):.1f}/100 (higher = more suspicious)."
        )
    return f"\nOur anomaly-detection model flagged this transaction as {verdict}."


def get_explanation(transaction):
    """
    Ask Gemini to explain, in plain language, whether a transaction looks
    fraudulent and why. `transaction` may be a pandas Series or a dict --
    anything that came out of a single DataFrame row.

    Returns a plain-text string in all cases (including configuration or
    API errors) so the Streamlit UI never has to special-case failures.
    """
    if genai is None:
        return (
            "The `google-genai` package isn't installed. "
            "Run `pip install google-genai` and try again."
        )
    if not API_KEY:
        return (
            "No Gemini API key found. Set GEMINI_API_KEY in your .env file "
            "(see gemini_integration.py docstring for setup steps)."
        )
    if _client is None:
        return "Gemini client could not be initialized. Check your API key and try again."

    anomaly_note = _build_anomaly_note(transaction)

    prompt = f"""You are a financial fraud analyst. Review the transaction below and explain, in clear and concise language, whether it looks potentially fraudulent and why.

Transaction details:
{_format_transaction(transaction)}
{anomaly_note}

Structure your answer as:
1. One-sentence verdict (e.g. "This transaction looks low-risk" / "This transaction shows several red flags").
2. 2-4 bullet points covering the specific factors that support your verdict (amount, time, location, merchant, frequency, etc).
3. One short suggested next step (e.g. "no action needed" / "recommend a manual review" / "contact the cardholder to confirm").

Keep the whole response under 150 words and avoid restating the raw transaction fields verbatim."""

    try:
        response = _client.models.generate_content(
            model=MODEL_NAME,
            contents=prompt,
        )
        text = getattr(response, "text", None)
        return text.strip() if text else "Gemini returned an empty response. Please try again."
    except Exception as exc:
        return f"Error generating explanation: {exc}"
