import asyncio
import base64
import io
import json
import logging
import time
import traceback
import uuid
from typing import Any, Dict, List, Optional
from pathlib import Path 
import numpy as np
import cv2
import uuid
import aiofiles
from pypdf import PdfReader

from src.config import get_settings
from src import openai_client
from src import enhanced_speech_service
from src import video_monitor
from src.errors import (
    AppError,
    GenericAppError,
    error_to_payload,
    SpeechModeUnavailableError,
    ResumeProcessingError, # Added import for explicit error type
)

logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())

# Helper utilities for saving interview records (transcripts, proctoring screenshots, summaries)
import os
from datetime import datetime

def _ensure_record_dirs(session_id: str):
    base = Path("static") / "records" / session_id
    screenshots = base / "screenshots"
    os.makedirs(screenshots, exist_ok=True)
    return base, screenshots

def _write_records_sync(session: Dict[str, Any]) -> None:
    """
    Synchronous helper that writes transcripts, proctoring report, and candidate_result to disk.
    Called via asyncio.to_thread() to avoid blocking event loop.
    """
    try:
        sid = session.get("session_id") or session.get("session_id")
        if not sid:
            return
        base, screenshots_dir = _ensure_record_dirs(sid)

        # Transcript: iterate session['transcripts'] if present, else fall back to conversation_history
        transcripts = session.get("transcripts") or []
        if not transcripts:
            # convert conversation_history into transcripts
            for i, m in enumerate(session.get("conversation_history", [])):
                transcripts.append({
                    "ts": None,
                    "source": m.get("role", "unknown"),
                    "text": m.get("content", "")
                })

        # write transcript.md
        try:
            with open(base / "transcript.md", "w", encoding="utf-8") as f:
                for t in transcripts:
                    ts = t.get("ts")
                    if ts:
                        f.write(f"- [{datetime.fromtimestamp(ts).isoformat()}] ({t.get('source')})\n")
                    else:
                        f.write(f"- ({t.get('source')})\n")
                    f.write(f"  {t.get('text')}\n\n")
        except Exception:
            # ignore individual write errors but log
            logging.exception("Failed to write transcript.md for session %s", sid)

        # proctoring_report.md
        try:
            with open(base / "proctoring_report.md", "w", encoding="utf-8") as f:
                f.write("# Proctoring Report\n\n")
                for ev in session.get("proctoring_events", []):
                    ts = ev.get("timestamp")
                    if ts:
                        f.write(f"- [{datetime.fromtimestamp(ts).isoformat()}] {ev.get('code')}: {ev.get('message')}\n")
                    else:
                        f.write(f"- {ev.get('code')}: {ev.get('message')}\n")
                f.write("\n## Summaries\n\n")
                for pf in session.get("proctoring_flags", []):
                    f.write(f"- {pf.get('ts')}: {pf.get('summary')}\n\n")
        except Exception:
            logging.exception("Failed to write proctoring_report.md for session %s", sid)

        # candidate_result.md (enhanced with agent report if available)
        try:
            with open(base / "candidate_result.md", "w", encoding="utf-8") as f:
                f.write("# Candidate Interview Result\n\n")
                # best-effort name extraction (prefer agent-extracted name if available)
                resume_summary = session.get("resume_summary", "")
                name = None
                # attempt to find a name line in resume_summary
                if resume_summary:
                    first_line = resume_summary.splitlines()[0].strip() if resume_summary.splitlines() else ""
                    name = first_line if len(first_line) < 80 else None

                agent_report = session.get("final_agent_report") or {}
                agent_name = agent_report.get("candidate_name") if isinstance(agent_report, dict) else None
                inferred_name = agent_name or name

                f.write(f"**Session ID:** {sid}\n\n")
                f.write(f"**Candidate (inferred):** {inferred_name or 'N/A'}\n\n")

                # Agent-produced interview summary if available, otherwise resume summary
                f.write("## Interview Summary\n\n")
                if agent_report and agent_report.get("interview_summary"):
                    f.write(agent_report.get("interview_summary").strip() + "\n\n")
                else:
                    f.write(f"{session.get('resume_summary','')}\n\n")

                # Scores: prefer aggregated_score from agent, fall back to session average
                f.write("## Scores\n\n")
                agg_score = None
                if agent_report and isinstance(agent_report, dict):
                    try:
                        agg_score = int(agent_report.get("aggregated_score"))
                    except Exception:
                        agg_score = None

                if agg_score is None:
                    scores = session.get("scores", [])
                    avg = None
                    if scores:
                        try:
                            avg = sum(scores) / len(scores)
                        except Exception:
                            avg = None
                    f.write(f"- Average score: {avg if avg is not None else 'N/A'}\n\n")
                else:
                    f.write(f"- Aggregated (agent) score: {agg_score}/10\n\n")

                # Strengths and weaknesses from agent if present
                f.write("## Strengths & Weaknesses\n\n")
                if agent_report and isinstance(agent_report, dict):
                    strengths = agent_report.get("strengths", []) or []
                    weaknesses = agent_report.get("weaknesses", []) or []
                    if strengths:
                        f.write("### Strengths\n\n")
                        for s in strengths:
                            f.write(f"- {s}\n")
                        f.write("\n")
                    if weaknesses:
                        f.write("### Weaknesses\n\n")
                        for w in weaknesses:
                            f.write(f"- {w}\n")
                        f.write("\n")
                    recs = agent_report.get("recommendations", []) or []
                    if recs:
                        f.write("### Recommendations\n\n")
                        for r in recs:
                            f.write(f"- {r}\n")
                        f.write("\n")
                else:
                    f.write("See transcript and per-question feedback for details.\n\n")

                # Keywords / topics
                if agent_report and isinstance(agent_report, dict) and agent_report.get("keywords"):
                    f.write("## Top topics\n\n")
                    for k in agent_report.get("keywords", [])[:6]:
                        f.write(f"- {k}\n")
                    f.write("\n")

                # Safety flags
                if agent_report and isinstance(agent_report, dict) and agent_report.get("safety_flags"):
                    f.write("## Safety flags\n\n")
                    for sf in agent_report.get("safety_flags", []):
                        f.write(f"- {sf}\n")
                    f.write("\n")

                # Link screenshots
                f.write("## Screenshots\n\n")
                ss = session.get("proctoring_screenshots", []) or []
                if ss:
                    for s in ss:
                        rel = str(Path("static") / "records" / sid / "screenshots" / Path(s).name)
                        f.write(f"- {rel}\n")
                else:
                    f.write("No screenshots captured.\n")
        except Exception:
            logging.exception("Failed to write candidate_result.md for session %s", sid)

    except Exception:
        logging.exception("Unexpected error while saving session records")

def _save_screenshot_sync(session_id: str, img_bytes: bytes, ts: float) -> str:
    """
    Save raw image bytes to a screenshots directory for the session.
    Returns the saved file path (str) or empty string on failure.
    """
    try:
        base, screenshots = _ensure_record_dirs(session_id)
        ts_str = datetime.fromtimestamp(ts).strftime("%Y%m%d_%H%M%S_%f")
        filename = f"screenshot_{ts_str}.jpg"
        dest = screenshots / filename
        try:
            with open(dest, "wb") as fh:
                fh.write(img_bytes)
        except Exception:
            logging.exception("Failed to write screenshot for session %s", session_id)
            return ""
        return str(dest)
    except Exception:
        logging.exception("Failed to save screenshot for session %s", session_id)
        return ""

# In-memory session store
# session_id -> session dict
_sessions: Dict[str, Dict[str, Any]] = {}
_sessions_lock = asyncio.Lock()

# Default interview settings
DEFAULT_MAX_QUESTIONS = 5


async def _create_session_store_entry(session_id: str, entry: Dict[str, Any]) -> None:
    async with _sessions_lock:
        _sessions[session_id] = entry


async def get_session(session_id: str) -> Dict[str, Any]:
    async with _sessions_lock:
        s = _sessions.get(session_id)
        if s is None:
            raise GenericAppError(f"Session {session_id} not found.")
        return s


def _read_pdf_text(pdf_path: str) -> str:
    """
    Read text from PDF using pypdf (PdfReader). Raise GenericAppError/ResumeProcessingError on failure.
    """
    logger.info("Attempting to read PDF from path: %s", pdf_path)
    try:
        try:
            # pypdf new name
            from pypdf import PdfReader  # type: ignore
            logger.debug("Using pypdf for PDF reading.")
        except Exception as e:
            # fallback to PyPDF2
            from PyPDF2 import PdfReader  # type: ignore
            logger.debug("pypdf failed to import (%s). Falling back to PyPDF2.", e)

        # Check if the file exists before attempting to read it
        if not Path(pdf_path).exists():
            raise FileNotFoundError(f"PDF file not found at path: {pdf_path}")
            
        reader = PdfReader(pdf_path)
        text_parts: List[str] = []
        for page_num, page in enumerate(reader.pages):
            try:
                page_text = page.extract_text()
            except Exception:
                page_text = None
            if page_text:
                text_parts.append(page_text)
                logger.debug("Extracted %d characters from page %d.", len(page_text), page_num + 1)
        
        if not text_parts:
             raise ResumeProcessingError("PDF contained no extractable text. Check if it's a scanned image.")

        logger.info("Successfully extracted text from PDF (%d pages processed).", len(reader.pages))
        return "\n\n".join(text_parts)
    except FileNotFoundError as exc:
        logger.error("PDF Read FAILED (File Not Found): %s", exc)
        # Raise ResumeProcessingError for HTTPException mapping
        raise ResumeProcessingError(f"Resume file missing: {exc}") from exc
    except ResumeProcessingError:
        # Re-raise explicit error
        raise
    except Exception as exc:
        logger.exception("PDF Read FAILED (General Error): %s", exc)
        # Wrap all other failures in our application error type
        raise ResumeProcessingError(f"Failed to extract text from resume: {type(exc).__name__}: {exc}") from exc


async def process_resume_and_create_session(pdf_path: str) -> str:
    """
    Extract text, call summarize_resume, create session, return session_id.
    """
    settings = get_settings()
    loop = asyncio.get_running_loop()
    
    # --- STEP 1: READ PDF TEXT (Blocking) ---
    logger.info("Starting process_resume_and_create_session for path: %s", pdf_path)
    try:
        text = await loop.run_in_executor(None, _read_pdf_text, pdf_path)
    except ResumeProcessingError:
        raise # Allow the specific error to bubble up
    except Exception as exc:
        logger.exception("FATAL: Unhandled error during PDF text extraction thread execution.")
        raise ResumeProcessingError(f"PDF extraction thread failed unexpectedly: {exc}") from exc

    if not text:
        logger.error("Text extraction returned empty string.")
        raise ResumeProcessingError("Resume PDF contained no extractable text.")

    # --- STEP 2: SUMMARIZE RESUME (Blocking/Network) ---
    logger.info("PDF text extracted (length: %d). Starting LLM summarization.", len(text))
    try:
        summary = await loop.run_in_executor(None, openai_client.summarize_resume, text)
        if not summary:
            logger.error("LLM summarization returned empty string.")
            raise ResumeProcessingError("LLM failed to summarize the resume text.")
        logger.info("LLM summarization successful. Summary length: %d", len(summary))
    except Exception as exc:
        logger.exception("LLM Summarization FAILED: %s", exc)
        # Note: openai_client already wraps API errors in GenericAppError/AppError, but we re-raise.
        raise ResumeProcessingError(f"Failed to summarize resume using LLM. Check API key/model: {exc}") from exc

    # --- STEP 3: CREATE SESSION ---
    session_id = uuid.uuid4().hex
    entry = {
        "session_id": session_id,
        "created_at": time.time(),
        "resume_summary": summary,
        "conversation_history": [],  # list of {'role','content'}
        "current_question_index": 0,
        "max_questions": getattr(settings, "INTERVIEW_MAX_QUESTIONS", getattr(settings, "MAX_QUESTIONS", DEFAULT_MAX_QUESTIONS)),
        "proctoring_events": [],  # raw events appended by video_monitor
        "proctoring_flags": [],  # derived labels appended from analyzer
        "audio_buffer": bytearray(),
        "scores": [],  # collected numeric scores from analyze_candidate_answer
        "last_question_text": None,
        "interview_active": True,
    }
    await _create_session_store_entry(session_id, entry)
    logger.info("Session %s created successfully.", session_id)
    return session_id


async def _generate_next_question(session: Dict[str, Any]) -> str:
    """
    Ask the LLM to generate the next interview question based on resume summary and conversation_history.
    Pass the remaining question budget into the LLM so it can plan breadth vs depth.
    """
    resume_summary = session.get("resume_summary", "")
    conv = session.get("conversation_history", [])
    settings = get_settings()
    remaining = None
    try:
        max_q = int(session.get("max_questions", getattr(settings, "INTERVIEW_MAX_QUESTIONS", DEFAULT_MAX_QUESTIONS) or DEFAULT_MAX_QUESTIONS))
        current = int(session.get("current_question_index", 0) or 0)
        remaining = max(0, max_q - current)
    except Exception:
        remaining = None

    # openai_client.generate_interview_question is blocking, run in thread
    loop = asyncio.get_running_loop()
    try:
        config = {"temperature": 0.7, "max_tokens": 80}
        if remaining is not None:
            config["remaining_questions"] = int(remaining)
        question = await loop.run_in_executor(
            None,
            openai_client.generate_interview_question,
            resume_summary,
            conv,
            config,
        )
        return question or ""
    except Exception as exc:
        logger.exception("generate_interview_question failed: %s", exc)
        raise


async def _analyze_answer(session: Dict[str, Any], question: str, answer: str) -> Dict[str, Any]:
    """
    Call the LLM to analyze a candidate answer. Return the structured result.
    """
    resume_summary = session.get("resume_summary", "")
    loop = asyncio.get_running_loop()
    try:
        result = await loop.run_in_executor(
            None, openai_client.analyze_candidate_answer, question, answer, resume_summary
        )
        return result
    except Exception as exc:
        logger.exception("analyze_candidate_answer failed: %s", exc)
        raise


async def step_interview(session_id: str, incoming_answer: Optional[str]) -> List[Dict[str, Any]]:
    """
    Core state machine for the interview flow.
    Given a session and optionally an incoming answer, decide what to do next and return a list of
    messages to send to the frontend. Each message is a dict with at least 'type' key.

    Message types produced: 'status', 'question', 'feedback', 'error', 'end'.
    """
    session = await get_session(session_id)
    settings = get_settings()
    messages: List[Dict[str, Any]] = []

    try:
        # If interview inactive, return an end status
        if not session.get("interview_active", True):
            messages.append({"type": "status", "status": "ended", "reason": "Interview already completed."})
            return messages

        # If this is the first interaction (no last_question_text and no conversation), ask the LLM to craft an intro question
        if session.get("current_question_index", 0) == 0 and session.get("last_question_text") is None and incoming_answer in (None, ""):
            # Greeting/status
            messages.append({"type": "status", "status": "started", "message": "Interview session started."})

            # Try to generate an introductory prompt using the LLM so the intro is consistent with the interview style.
            loop = asyncio.get_running_loop()
            resume_summary = session.get("resume_summary", "")
            conv = session.get("conversation_history", []) or []
            intro_q = None
            try:
                intro_hint = [
                    {"role": "user", "content": "Produce a concise introductory prompt asking the candidate to introduce themselves: their role/title, top 2 technical strengths, and one recent accomplishment. Return only the prompt text."}
                ]
                # Call the same question generator but include the intro hint so the model returns a suitable first prompt.
                intro_q = await loop.run_in_executor(
                    None,
                    openai_client.generate_interview_question,
                    resume_summary,
                    conv + intro_hint,
                    {"temperature": 0.2, "max_completion_tokens": 80, "remaining_questions": session.get("max_questions")},
                )
                if isinstance(intro_q, str):
                    intro_q = intro_q.strip()
            except Exception as _:
                intro_q = None

            # Fallback to a safe default if LLM fails
            if not intro_q:
                intro_q = (
                    "Welcome to the interview. To start, please introduce yourself briefly: "
                    "tell me your primary role/title, your top 2 technical strengths, and one recent accomplishment."
                )

            # Update session state with the intro question
            session["last_question_text"] = intro_q
            session["conversation_history"].append({"role": "assistant", "content": intro_q})

            # Send intro as the first question
            messages.append({
                "type": "question",
                "text": intro_q,
                "index": session["current_question_index"] + 1,
                "total": session.get("max_questions"),
                "delay_ms": int(settings.INTER_QUESTION_PAUSE_SECONDS * 1000),
            })
            return messages

        # If incoming_answer provided, analyze it and provide feedback, then possibly ask next question or end.
        if incoming_answer is not None:
            last_q = session.get("last_question_text")
            if not last_q:
                # This might be a stray answer before a question; ask a question first
                try:
                    question = await _generate_next_question(session)
                except Exception as exc:
                    messages.append({"type": "error", "error": error_to_payload(exc)})
                    return messages
                session["last_question_text"] = question
                session["conversation_history"].append({"role": "assistant", "content": question})
                messages.append({
                    "type": "question",
                    "text": question,
                    "index": session["current_question_index"] + 1,
                    "total": session.get("max_questions"),
                    "delay_ms": int(settings.INTER_QUESTION_PAUSE_SECONDS * 1000),
                })
                return messages

            # Append candidate answer to conversation history
            session["conversation_history"].append({"role": "user", "content": incoming_answer})

            # Analyze answer (blocking) in thread
            try:
                analysis = await _analyze_answer(session, last_q, incoming_answer)
            except Exception as exc:
                messages.append({"type": "error", "error": error_to_payload(exc)})
                return messages

            # Record score if present
            try:
                score = int(analysis.get("score", 0))
            except Exception:
                score = 0
            session.setdefault("scores", []).append(score)

            # Send feedback to frontend
            messages.append({"type": "feedback", "analysis": analysis, "question": last_q})

            # Advance question index
            session["current_question_index"] = session.get("current_question_index", 0) + 1

            # Decide to end or ask another question
            max_q = int(session.get("max_questions", DEFAULT_MAX_QUESTIONS) or DEFAULT_MAX_QUESTIONS)
            if session["current_question_index"] >= max_q:
                # End interview and produce final summary
                session["interview_active"] = False
                avg_score = None
                try:
                    scores = session.get("scores", [])
                    if scores:
                        avg_score = sum(scores) / len(scores)
                except Exception:
                    avg_score = None

                summary_text = (
                    f"Interview completed. Resume summary:\n{session.get('resume_summary')}\n\n"
                    f"Average score: {avg_score if avg_score is not None else 'N/A'}\n"
                    "Thank you for participating."
                )
                # Save final records (transcripts, proctoring report, candidate result) asynchronously
                try:
                    # Run final interview analysis agent to produce summary & aggregated score before saving records.
                    try:
                        # Build transcript_text: prefer session['transcripts'] (raw speech transcripts) else fall back to conversation_history
                        transcripts = session.get("transcripts") or []
                        if transcripts and any(t.get("text") for t in transcripts):
                            transcript_text = "\n".join([t.get("text", "") for t in transcripts if t.get("text")])
                        else:
                            ch = session.get("conversation_history") or []
                            transcript_text = "\n".join([m.get("content", "") for m in ch if m.get("content")])
                        # Call the synchronous analyzer via a thread so we don't block the event loop directly
                        agent_report = await asyncio.to_thread(openai_client.analyze_full_interview, transcript_text, session.get("resume_summary", ""), session.get("per_question_analysis") or [])
                        if isinstance(agent_report, dict):
                            session["final_agent_report"] = agent_report
                    except Exception:
                        logging.exception("Final interview analysis failed for session %s", session_id)

                    await asyncio.to_thread(_write_records_sync, session)
                except Exception:
                    logging.exception("Failed to write session records for session %s", session_id)

                # Build records links (served via /static/records/<session_id>/)
                sid = session_id
                records_base = f"/static/records/{sid}"
                end_payload = {
                    "type": "end",
                    "summary": summary_text,
                    "records": {
                        "transcript": f"{records_base}/transcript.md",
                        "proctoring_report": f"{records_base}/proctoring_report.md",
                        "candidate_result": f"{records_base}/candidate_result.md",
                    },
                }
                messages.append(end_payload)
                return messages
            else:
                # Prefer a targeted follow-up question from the analysis if provided.
                follow_up = None
                try:
                    follow_up = analysis.get("follow_up_question") if isinstance(analysis, dict) else None
                except Exception:
                    follow_up = None

                if follow_up:
                    # Use follow-up question returned by the analyzer as the next prompt
                    next_q = str(follow_up).strip()
                else:
                    # Fall back to generating a new question as before
                    try:
                        next_q = await _generate_next_question(session)
                    except Exception as exc:
                        messages.append({"type": "error", "error": error_to_payload(exc)})
                        return messages

                # Update session with the next question and send it
                session["last_question_text"] = next_q
                session["conversation_history"].append({"role": "assistant", "content": next_q})
                messages.append({
                    "type": "question",
                    "text": next_q,
                    "index": session["current_question_index"] + 1,
                    "total": session.get("max_questions"),
                    "delay_ms": int(settings.INTER_QUESTION_PAUSE_SECONDS * 1000),
                })
                return messages

        # If no incoming answer and not first interaction, simply return current status
        messages.append({"type": "status", "status": "waiting", "message": "Awaiting answer."})
        return messages

    except Exception as exc:
        logger.exception("step_interview error: %s", exc)
        raise GenericAppError("Internal interview state machine error.") from exc


async def handle_interview_ws(websocket, session_id: str) -> None:
    try:
        # Ensure session exists
        try:
            await get_session(session_id)
        except Exception as exc:
            await websocket.send_json({"type": "error", "error": error_to_payload(exc)})
            await websocket.close(code=1000)
            return

        while True:
            try:
                msg = await websocket.receive_json()
            except Exception:
                try:
                    data = await websocket.receive_text()
                    msg = json.loads(data)
                except Exception:
                    await websocket.send_json({"type": "error", "error": error_to_payload(
                        GenericAppError("Invalid message received")
                    )})
                    continue

            mtype = msg.get("type")
            try:
                if mtype == "answer":
                    content = msg.get("content", "")
                    responses = await step_interview(session_id, content)
                    for r in responses:
                        await websocket.send_json(r)

                elif mtype in ("status", "diagnostic_ping"):
                    session = await get_session(session_id)
                    await websocket.send_json({
                        "type": "status",
                        "session_id": session_id,
                        "interview_active": session.get("interview_active", False),
                        "current_question_index": session.get("current_question_index", 0),
                    })

                elif mtype == "start":
                    responses = await step_interview(session_id, None)
                    for r in responses:
                        await websocket.send_json(r)

                elif mtype == "close":
                    await websocket.send_json({"type": "status", "status": "closing"})
                    await websocket.close(code=1000)
                    return

                else:
                    await websocket.send_json({"type": "error", "error": error_to_payload(
                        GenericAppError(f"Unknown message type: {mtype}")
                    )})

            except AppError as ae:
                await websocket.send_json({"type": "error", "error": error_to_payload(ae)})

            except Exception as exc:
                logger.exception("Unexpected error in interview WS loop.")
                await websocket.send_json({"type": "error", "error": error_to_payload(exc)})

    except Exception as exc:
        logger.exception("Interview websocket handler failed: %s", exc)
        try: await websocket.send_json({"type": "error", "error": error_to_payload(exc)})
        except: pass
        try: await websocket.close(code=1011)
        except: pass


async def handle_audio_ws(websocket, session_id: str) -> None:
    try:
        try:
            session = await get_session(session_id)
        except Exception as exc:
            await websocket.send_json({"type": "error", "error": error_to_payload(exc)})
            await websocket.close(code=1000)
            return

        while True:
            event = await websocket.receive()
            if event.get("type") == "websocket.disconnect":
                break

            if "bytes" in event and event["bytes"] is not None:
                chunk = event["bytes"]
                session.setdefault("audio_buffer", bytearray())
                session["audio_buffer"].extend(chunk)
                await websocket.send_json({"type": "status", "status": "received_chunk", "size": len(chunk)})
                continue

            text = event.get("text")
            if text:
                try:
                    msg = json.loads(text)
                except:
                    msg = {"type": "text", "content": text}

                mtype = msg.get("type")

                if mtype == "end_utterance":
                    buf = bytes(session.get("audio_buffer", b""))
                    session["audio_buffer"] = bytearray()

                    if not buf:
                        await websocket.send_json({"type": "transcript", "transcript": "", "info": "no_audio"})
                        continue

                    try:
                        result = await asyncio.to_thread(
                            enhanced_speech_service.recognize_audio,
                            buf,
                            msg.get("language", "en-US")
                        )
                        # Build response payload
                        resp = ({"type": "transcript",
                            "transcript": result.get("transcript", ""),
                            "engine": result.get("engine"),
                            "confidence": result.get("confidence"),
                        } if result.get("success") else {
                            "type": "transcript",
                            "transcript": "",
                            "error": result.get("error")
                        })

                        # Append recognized transcript to session record for later saving
                        try:
                            session.setdefault("transcripts", [])
                            if result.get("success"):
                                session["transcripts"].append({
                                    "ts": time.time(),
                                    "source": "speech",
                                    "text": result.get("transcript", ""),
                                    "engine": result.get("engine"),
                                    "confidence": result.get("confidence"),
                                })
                            else:
                                session["transcripts"].append({
                                    "ts": time.time(),
                                    "source": "speech",
                                    "text": "",
                                    "error": result.get("error")
                                })
                        except Exception:
                            logging.exception("Failed to append transcript for session %s", session_id)

                        await websocket.send_json(resp)

                    except Exception as exc:
                        logger.exception("Error recognizing audio")
                        await websocket.send_json({"type": "error", "error": error_to_payload(exc)})

                elif mtype == "clear":
                    session["audio_buffer"] = bytearray()
                    await websocket.send_json({"type": "status", "status": "buffer_cleared"})

                elif mtype == "close":
                    await websocket.send_json({"type": "status", "status": "closing"})
                    await websocket.close(code=1000)
                    return

                else:
                    await websocket.send_json({"type": "status", "status": "unknown_control", "received": msg})

            else:
                await websocket.send_json({"type": "status", "status": "ignored_event"})

    except Exception as exc:
        logger.exception("Audio websocket handler failed")
        try: await websocket.send_json({"type": "error", "error": error_to_payload(exc)})
        except: pass
        try: await websocket.close(code=1011)
        except: pass

async def handle_video_ws(websocket, session_id: str) -> None:
    try:
        try:
            session = await get_session(session_id)
        except Exception as exc:
            await websocket.send_json({"type": "error", "error": error_to_payload(exc)})
            await websocket.close(code=1000)
            return

        frame_count = 0
        last_summary_sent_at = 0.0
        SUMMARY_INTERVAL = 5.0

        while True:
            event = await websocket.receive()
            if event.get("type") == "websocket.disconnect":
                break

            img_bytes = None

            if "bytes" in event and event["bytes"] is not None:
                img_bytes = event["bytes"]

            elif "text" in event and event["text"]:
                try:
                    msg = json.loads(event["text"])

                    if msg.get("type") == "frame":
                        b64 = msg.get("data", "")
                        if b64.startswith("data:"):
                            b64 = b64.split(",", 1)[1]
                        img_bytes = base64.b64decode(b64)

                    elif msg.get("type") == "close":
                        await websocket.send_json({"type": "status", "status": "closing"})
                        await websocket.close(code=1000)
                        return

                except:
                    pass

            if not img_bytes:
                await websocket.send_json({"type": "status", "status": "no_frame_bytes"})
                continue

            arr = np.frombuffer(img_bytes, np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if img is None:
                await websocket.send_json({"type": "error", "error": error_to_payload(
                    GenericAppError("Failed to decode frame")
                )})
                continue

            result = await asyncio.to_thread(video_monitor.process_frame, session_id, img)

            frame_count += 1
            events = result.get("events_emitted", [])

            if events:
                session["proctoring_events"].extend(events)

                # Save screenshots for abnormal events (MULTIPLE_FACES, LOOKING_AWAY, NO_FACE)
                try:
                    for ev in events:
                        code = (ev.get("code") or "").upper()
                        if code in ("MULTIPLE_FACES", "LOOKING_AWAY", "NO_FACE"):
                            try:
                                saved = await asyncio.to_thread(_save_screenshot_sync, session_id, img_bytes, time.time())
                                if saved:
                                    session.setdefault("proctoring_screenshots", [])
                                    session["proctoring_screenshots"].append(saved)
                            except Exception:
                                logging.exception("Failed to save screenshot for session %s", session_id)
                except Exception:
                    logging.exception("Error handling event screenshots for session %s", session_id)

                await websocket.send_json({"type": "proctoring_event", "events": events})

            now = time.time()
            if events or (now - last_summary_sent_at >= SUMMARY_INTERVAL and session["proctoring_events"]):
                summary = await asyncio.to_thread(
                    openai_client.analyze_proctoring_events,
                    session["proctoring_events"][-20:]
                )
                session["proctoring_flags"].append({"ts": now, "summary": summary})
                last_summary_sent_at = now

                await websocket.send_json({"type": "proctoring_summary", "summary": summary})

            if frame_count % 30 == 0:
                await websocket.send_json({
                    "type": "status",
                    "frame_count": frame_count,
                    "face_count": result.get("face_count"),
                    "gaze_direction": result.get("gaze_direction"),
                })

    except Exception as exc:
        logger.exception("Video websocket handler failed")
        try: await websocket.send_json({"type": "error", "error": error_to_payload(exc)})
        except: pass
        try: await websocket.close(code=1011)
        except: pass
