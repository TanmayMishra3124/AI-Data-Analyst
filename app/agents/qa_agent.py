from typing import Any, Dict, List

from app.services.llm_service import llm_service
from app.utils.logger import get_logger

logger = get_logger(__name__)

# Short prompts — Mistral doesn't need essays, just clear instructions
_INSIGHT_SYSTEM = (
    "You are a data analyst. Analyse the dataset summary below and provide "
    "3-5 concise business insights. Focus on trends, anomalies, and top performers. "
    "Be specific and factual. Avoid generic statements."
)

_QA_SYSTEM = (
    "You are a data analyst assistant. Answer the user's question using only "
    "the dataset summary provided. Be concise and direct. If the answer is not "
    "in the data, say so clearly."
)


def run_qa_agent(analysis_summary: str) -> Dict[str, Any]:
    logger.info("Q&A Agent started — generating insights.")

    if not llm_service.is_available():
        logger.warning("Ollama unavailable — using fallback insights.")
        return {
            "insights": _fallback_insights(analysis_summary),
            "llm_time_seconds": 0.0,
            "ollama_available": False,
        }

    user_prompt = f"Dataset Summary:\n{analysis_summary}\n\nGenerate insights:"
    try:
        insights, elapsed = llm_service.ask(_INSIGHT_SYSTEM, user_prompt)
        logger.info(f"Insights generated in {elapsed}s")
        return {"insights": insights, "llm_time_seconds": elapsed, "ollama_available": True}
    except Exception as e:
        logger.error(f"LLM insight generation failed: {e}", exc_info=True)
        return {
            "insights": _fallback_insights(analysis_summary),
            "llm_time_seconds": 0.0,
            "ollama_available": False,
        }


def answer_question(
    question: str,
    analysis_summary: str,
    chat_history: List[Dict[str, str]],
) -> Dict[str, Any]:
    logger.info(f"Q&A Agent answering: {question[:80]}…")

    if not llm_service.is_available():
        return {
            "answer": (
                "⚠️ Ollama is not running. Start it with `ollama serve` to enable Q&A. "
                "Statistics and charts are still available above."
            ),
            "llm_time_seconds": 0.0,
            "ollama_available": False,
        }

    # Include last 4 exchanges for context without making the prompt too long
    recent = chat_history[-8:] if len(chat_history) > 8 else chat_history
    history_text = "\n".join(f"{m['role'].capitalize()}: {m['content']}" for m in recent)
    if history_text:
        history_text += "\n"

    user_prompt = (
        f"Dataset Summary:\n{analysis_summary}\n\n"
        f"Conversation so far:\n{history_text}"
        f"User: {question}\nAnswer:"
    )

    try:
        answer, elapsed = llm_service.ask(_QA_SYSTEM, user_prompt)
        logger.info(f"Q&A response in {elapsed}s")
        return {"answer": answer, "llm_time_seconds": elapsed, "ollama_available": True}
    except Exception as e:
        logger.error(f"Q&A LLM call failed: {e}", exc_info=True)
        return {
            "answer": f"Sorry, something went wrong: {e}",
            "llm_time_seconds": 0.0,
            "ollama_available": False,
        }


def _fallback_insights(analysis_summary: str) -> str:
    lines = analysis_summary.split("\n")
    parts = [
        "📊 **Dataset Overview** (AI insights unavailable — Ollama not running)\n",
        "Here are the key statistics from your dataset:\n",
    ] + [f"- {l.strip()}" for l in lines[:10] if l.strip()]
    parts.append("\n💡 To enable AI insights, run: `ollama serve` then `ollama pull mistral`")
    return "\n".join(parts)
