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
    """
    resume_summary = session.get("resume_summary", "")
    conv = session.get("conversation_history", [])
    # openai_client.generate_interview_question is blocking, run in thread
    loop = asyncio.get_running_loop()
    try:
        question = await loop.run_in_executor(
            None,
            openai_client.generate_interview_question,
            resume_summary,
            conv,
            {"temperature": 0.7, "max_tokens": 80},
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

        # If this is the first interaction (no last_question_text and no conversation), send greeting and first question
        if session.get("current_question_index", 0) == 0 and session.get("last_question_text") is None and incoming_answer in (None, ""):
            # Greeting/status
            messages.append({"type": "status", "status": "started", "message": "Interview session started."})

            # Send a friendly greeting question asking the candidate to introduce themselves.
            # This serves as the first prompt; the normal question generator will be used on subsequent turns.
            greeting = (
                "Welcome to the interview. To start, please introduce yourself briefly: "
                "tell me your primary role/title, your top 2 technical strengths, and one recent accomplishment."
            )

            # Update session state with the greeting as the current question
            session["last_question_text"] = greeting
            session["conversation_history"].append({"role": "assistant", "content": greeting})

            # Send greeting as the first question (no extra delay so candidate can respond immediately)
            messages.append({
                "type": "question",
                "text": greeting,
                "index": session["current_question_index"] + 1,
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
                messages.append({"type": "end", "summary": summary_text})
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
                        await websocket.send_json({
                            "type": "transcript",
                            "transcript": result.get("transcript", ""),
                            "engine": result.get("engine"),
                            "confidence": result.get("confidence"),
                        } if result.get("success") else {
                            "type": "transcript",
                            "transcript": "",
                            "error": result.get("error")
                        })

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
