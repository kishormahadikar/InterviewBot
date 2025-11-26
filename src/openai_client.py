from typing import Optional, List, Dict, Any
from functools import lru_cache
import logging
import json

from .config import get_settings
from .errors import GenericAppError

# Try to import the modern OpenAI client and error types
try:
    from openai import OpenAI
    try:
        # openai.error may exist
        import openai as _openai_module

        OpenAIError = getattr(_openai_module, "error", None)
        # If openai.error.OpenAIError exists, use it
        if OpenAIError is not None and hasattr(OpenAIError, "OpenAIError"):
            OpenAIError = OpenAIError.OpenAIError
        else:
            # fallback to a generic Exception type if not available
            OpenAIError = Exception
    except Exception:
        OpenAIError = Exception
except Exception:
    # If the import fails altogether, define placeholders to allow code to import.
    OpenAI = None
    OpenAIError = Exception

logger = logging.getLogger(__name__)

_settings = None
_client = None


def _get_settings():
    global _settings
    if _settings is None:
        _settings = get_settings()
    return _settings


def _get_client():
    """
    Lazily initialize and return the OpenAI client.
    """
    global _client
    if _client is not None:
        return _client

    settings = _get_settings()
    try:
        if OpenAI is None:
            raise RuntimeError("OpenAI client library is not available.")
        # The OpenAI constructor in openai>=1 accepts api_key and base_url
        client = OpenAI(api_key=settings.OPENAI_API_KEY, base_url=settings.OPENAI_BASE_URL)
        _client = client
        return _client
    except Exception as exc:
        logger.exception("Failed to initialize OpenAI client: %s", exc)
        raise GenericAppError("Failed to initialize OpenAI client.") from exc


def _extract_text_from_response(resp: Any) -> str:
    """
    Defensive extraction of text content from different shapes of responses.
    """
    try:
        choices = getattr(resp, "choices", None)
        if choices and len(choices) > 0:
            first = choices[0]
            msg = getattr(first, "message", None)
            if msg:
                content = getattr(msg, "content", None)
                if content:
                    return str(content).strip()
                if isinstance(msg, dict) and "content" in msg:
                    return str(msg["content"]).strip()
            text = getattr(first, "text", None)
            if text:
                return str(text).strip()
            if isinstance(first, dict):
                m = first.get("message") or {}
                if isinstance(m, dict) and "content" in m:
                    return str(m["content"]).strip()
                if "text" in first:
                    return str(first["text"]).strip()

        if isinstance(resp, dict):
            choices = resp.get("choices")
            if choices and len(choices) > 0:
                c = choices[0]
                if isinstance(c, dict):
                    m = c.get("message") or {}
                    if isinstance(m, dict) and "content" in m:
                        return str(m["content"]).strip()
                    if "text" in c:
                        return str(c["text"]).strip()
            if "text" in resp:
                return str(resp["text"]).strip()
            if "output" in resp:
                out = resp["output"]
                if isinstance(out, list) and len(out) > 0:
                    first_out = out[0]
                    if isinstance(first_out, dict) and "content" in first_out:
                        return str(first_out["content"]).strip()
                    return str(first_out).strip()

        return str(resp).strip()
    except Exception:
        try:
            return str(resp)
        except Exception:
            return ""


def _call_chat(
    messages: List[Dict[str, str]],
    temperature: float = 0.7,
    max_completion_tokens: Optional[int] = 512,
    model: Optional[str] = None,
) -> str:
    """
    Convenience wrapper around the OpenAI chat/completions API.
    Returns the assistant text content.
    """
    client = _get_client()
    settings = _get_settings()
    model_name = model or settings.OPENAI_MODEL_NAME

    try:
        response = client.chat.completions.create(
            model=model_name, messages=messages, temperature=temperature, max_completion_tokens=max_completion_tokens
        )
        text = _extract_text_from_response(response)
        return text
    except Exception as exc:
        if isinstance(exc, OpenAIError) or exc.__class__.__module__.startswith("openai"):
            logger.exception("OpenAI API error: %s", exc)
            raise GenericAppError("An error occurred while communicating with the language model.") from exc
        else:
            logger.exception("Unexpected error calling OpenAI API: %s", exc)
            raise GenericAppError("An unexpected error occurred while generating text.") from exc


def summarize_resume(pdf_text: str) -> str:
    """
    Summarize resume text into a concise profile focusing on role, skills, and experience.
    Returns a short summary string.
    """
    if not pdf_text:
        return ""

    system_prompt = {
        "role": "system",
        "content": (
            "You are an expert technical recruiter. Given the plain text of a candidate's resume, "
            "produce a concise profile summary that highlights the candidate's likely role/title, "
            "key skills and technologies, and a brief summary of relevant experience. "
            "Prefer short bullet points (3-5) or a compact paragraph (2-4 sentences). "
            "Do not invent facts; only use information present in the resume text."
        ),
    }
    user_prompt = {"role": "user", "content": f"Resume text:\n\n{pdf_text}"}

    try:
        summary = _call_chat(messages=[system_prompt, user_prompt], temperature=0.2, max_completion_tokens=300)
        return summary
    except GenericAppError:
        raise
    except Exception as exc:
        logger.exception("Failed to summarize resume: %s", exc)
        raise GenericAppError("Failed to summarize resume.") from exc


def generate_interview_question(
    resume_summary: str,
    conversation_history: List[Dict[str, str]],
    config: Optional[Dict[str, Any]] = None,
) -> str:
    """
    Given a resume summary and conversation history, ask the model to produce the next interview question.
    """
    config = config or {}
    temperature = float(config.get("temperature", 0.7))
    max_completion_tokens = int(config.get("max_completion_tokens", config.get("max_tokens", 80)))

    system_prompt = {
        "role": "system",
        "content": (
            "You are an expert interviewer. Your goal is to behave like a skilled, professional technical interviewer "
            "who asks clear, non-leading, open-ended questions that probe for competence, reasoning, and depth. "
            "Given a candidate resume summary and the conversation so far, produce a single concise next interview question. "
            "Guidelines: 1) Prefer open-ended or behavioral prompts (e.g., 'Tell me about a time...', 'How would you design...'). "
            "2) Avoid simply repeating facts the candidate mentioned; do not 'lock on' to a single keyword unless warranted by context. "
            "3) If the conversation shows gaps or ambiguity in the candidate's prior answer, the model should ask a targeted clarifying or follow-up question. "
            "4) Keep the question focused and appropriate for a technical interview (mix of conceptual, design, and behavioral). "
            "5) Return only the question text — do not include analysis, commentary, or metadata."
        ),
    }

    user_parts = [
        {"role": "user", "content": f"Candidate resume summary:\n{resume_summary}"},
        {"role": "user", "content": "Conversation history:"},
    ]

    for msg in conversation_history or []:
        role = msg.get("role", "user")
        user_parts.append({"role": role, "content": msg.get("content", "")})

    user_parts.append(
        {"role": "user", "content": "Now produce the next interview question only."}
    )

    try:
        question = _call_chat(messages=[system_prompt] + user_parts, temperature=temperature, max_completion_tokens=max_completion_tokens)
        return question.strip().strip('"').strip()
    except GenericAppError:
        raise
    except Exception as exc:
        logger.exception("Failed to generate interview question: %s", exc)
        raise GenericAppError("Failed to generate interview question.") from exc


def analyze_candidate_answer(question: str, answer: str, resume_summary: str) -> Dict[str, Any]:
    """
    Analyze the candidate's answer. Return structured evaluation JSON.
    """
    system_prompt = {
        "role": "system",
        "content": (
            "You are an experienced interviewer and evaluator. Given a question, the candidate's answer, and the resume summary, "
            "return a JSON object ONLY (no additional prose) with the following keys: "
            "  - score: integer 0-10 where 0=very poor and 10=excellent, "
            "  - strengths: a short list of 1-4 specific strengths observed in the answer, "
            "  - improvements: a short list of 1-4 concrete, actionable improvements, "
            "  - follow_up_question: a concise follow-up question to probe weaker areas or request clarification (null if none). "
            "Guidelines: 1) Base scoring on correctness, clarity, depth, and relevance to the question. 2) Do not invent facts — evaluate only what's present. "
            "3) Keep the JSON compact and machine-parseable. 4) If unsure, set follow_up_question to null rather than filler text."
        ),
    }

    user_prompt = {
        "role": "user",
        "content": (
            f"Question:\n{question}\n\nAnswer:\n{answer}\n\nResume summary:\n{resume_summary}\n\n"
            "Return JSON only."
        ),
    }

    try:
        raw = _call_chat(messages=[system_prompt, user_prompt], temperature=0.0, max_completion_tokens=400)

        try:
            parsed = json.loads(raw)
        except Exception:
            start = raw.find("{")
            end = raw.rfind("}")
            parsed = json.loads(raw[start : end + 1]) if start != -1 and end != -1 else None

        if not isinstance(parsed, dict):
            return {"score": 0, "strengths": [], "improvements": ["Could not parse."], "follow_up_question": None, "raw": raw}

        score = parsed.get("score", 0)
        try:
            score = int(round(float(score)))
            score = max(0, min(10, score))
        except Exception:
            score = 0

        return {
            "score": score,
            "strengths": parsed.get("strengths", []),
            "improvements": parsed.get("improvements", []),
            "follow_up_question": parsed.get("follow_up_question"),
        }

    except GenericAppError:
        raise
    except Exception as exc:
        logger.exception("Failed to analyze answer: %s", exc)
        raise GenericAppError("Failed to analyze candidate answer.") from exc


def analyze_proctoring_events(events: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Summarize proctoring events. Return JSON with label + explanation.
    """
    system_prompt = {
        "role": "system",
        "content": (
            "Given a list of proctoring events, return JSON: {label, explanation}. "
            "Label ∈ ['no_issues','minor_concerns','likely_cheating']."
        ),
    }

    user_prompt = {"role": "user", "content": json.dumps(events, indent=2, default=str)}

    try:
        raw = _call_chat(messages=[system_prompt, user_prompt], temperature=0, max_completion_tokens=200)

        try:
            parsed = json.loads(raw)
        except Exception:
            start, end = raw.find("{"), raw.rfind("}")
            parsed = json.loads(raw[start : end + 1]) if start != -1 and end != -1 else None

        if not isinstance(parsed, dict):
            return {"label": "no_issues", "explanation": "Could not parse.", "raw": raw}

        label = parsed.get("label", "no_issues")
        explanation = parsed.get("explanation", "")

        if label not in ("no_issues", "minor_concerns", "likely_cheating"):
            lbl = str(label).lower()
            if "cheat" in lbl or "suspect" in lbl:
                label = "likely_cheating"
            elif "minor" in lbl or "concern" in lbl:
                label = "minor_concerns"
            else:
                label = "no_issues"

        return {"label": label, "explanation": explanation.strip()}

    except GenericAppError:
        raise
    except Exception as exc:
        logger.exception("Failed to analyze events: %s", exc)
        raise GenericAppError("Failed to analyze proctoring events.") from exc


# ---------------------------------------------------------------------
# NEW OPTIONAL FUNCTION (safe, unused unless you call it)
# ---------------------------------------------------------------------
async def get_resume_profile(resume_text: str) -> Dict[str, Any]:
    """
    Optional structured resume analysis.
    Added safely. Does NOT affect existing summarize_resume flow.
    Returns JSON:
      {
        name: str,
        top_skills: [],
        years_experience: int,
        domain_expertise: [],
        summary: str,
        recommended_interview_topics: [],
        suggested_first_question: str
      }
    """
    system_prompt = {
        "role": "system",
        "content": "Extract structured candidate profile data from resume text. Return JSON only."
    }

    user_prompt = {
        "role": "user",
        "content": f"Resume text:\n\n{resume_text}\n\nReturn structured JSON profile."
    }

    raw = _call_chat(messages=[system_prompt, user_prompt], temperature=0.2, max_completion_tokens=500)
    try:
        return json.loads(raw)
    except Exception:
        start, end = raw.find("{"), raw.rfind("}")
        if start != -1 and end != -1:
            return json.loads(raw[start:end+1])
        return {"raw": raw}
