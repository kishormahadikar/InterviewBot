import logging
from typing import Any, Dict, Optional, Tuple

from src import python_speech_service as pss
from src.config import get_settings
from src.errors import (
    AppError,
    GenericAppError,
    SpeechModeUnavailableError,
    error_to_payload,
)

logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())


class NoSpeechDetectedError(AppError):
    def __init__(self, message: Optional[str] = None) -> None:
        super().__init__(
            message=message or "No speech detected in the audio or audio is too quiet.",
            code="no_speech_detected",
        )


def _normalize_engine_result(raw: Dict[str, Any]) -> Dict[str, Any]:
    """
    Ensure the engine result contains expected keys and normalized types.
    Expected engine outputs in python_speech_service already follow this shape, but normalize defensively.
    """
    transcript = raw.get("transcript") or ""
    if not isinstance(transcript, str):
        transcript = str(transcript)
    confidence = raw.get("confidence", None)
    # ensure None or float
    if confidence is not None:
        try:
            confidence = float(confidence)
        except Exception:
            confidence = None
    engine = raw.get("engine") or None
    if engine is None:
        # try to infer engine from raw or fallback to unknown
        engine = raw.get("engine", None) or "unknown"
    return {"transcript": transcript, "confidence": confidence, "engine": engine}


def recognize_audio(audio_bytes: bytes, language: str = "en-US") -> Dict[str, Any]:
    """
    Orchestrate backend speech recognition across available engines.

    Strategy:
      - If BACKEND_SPEECH_ENABLED is False -> return speech_mode_unavailable error.
      - Try engines in preferred order: SpeechRecognition, Vosk, PocketSphinx (only if available).
      - On engine-specific exceptions, log and continue to next engine.
      - If an engine returns empty transcript -> treat as no-speech (success=False with code no_speech_detected).
      - On first successful non-empty transcript, return success=True and normalized fields.
      - If all engines fail, return success=False with a SpeechModeUnavailableError payload.

    Return dict fields:
      - success: bool
      - transcript: str
      - engine: str | None
      - confidence: float | None
      - error: optional dict (normalized via errors.error_to_payload)
    """
    settings = get_settings()

    if not settings.BACKEND_SPEECH_ENABLED:
        err = SpeechModeUnavailableError("Backend speech processing is disabled by configuration.")
        payload = error_to_payload(err)
        return {
            "success": False,
            "transcript": "",
            "engine": None,
            "confidence": None,
            "error": payload,
        }

    # Build prioritized engine list based on availability
    # Preferred order: SpeechRecognition -> Vosk -> PocketSphinx
    engine_candidates: "list[Tuple[str, callable]]" = []
    try:
        if getattr(pss, "_sr_available", False):
            engine_candidates.append(("speech_recognition", pss.recognize_speech_recognition))
    except Exception:
        # defensive: if attribute access fails, skip
        logger.debug("Failed to inspect speech_recognition availability", exc_info=True)

    try:
        if getattr(pss, "_vosk_available", False):
            engine_candidates.append(("vosk", pss.recognize_vosk))
    except Exception:
        logger.debug("Failed to inspect vosk availability", exc_info=True)

    try:
        if getattr(pss, "_pocketsphinx_available", False):
            engine_candidates.append(("pocketsphinx", pss.recognize_pocketsphinx))
    except Exception:
        logger.debug("Failed to inspect pocketsphinx availability", exc_info=True)

    if not engine_candidates:
        # No engine available at all
        err = SpeechModeUnavailableError("No backend speech engines are available.")
        payload = error_to_payload(err)
        return {
            "success": False,
            "transcript": "",
            "engine": None,
            "confidence": None,
            "error": payload,
        }

    last_exception: Optional[Exception] = None

    for name, func in engine_candidates:
        logger.debug("Attempting speech recognition with engine=%s", name)
        try:
            raw_result = func(audio_bytes, language=language)
            # Normalize result
            norm = _normalize_engine_result(raw_result)
            transcript = norm["transcript"].strip()
            confidence = norm["confidence"]
            engine_used = norm["engine"] or name

            # Treat empty transcript as "no speech detected" (informative failure)
            if not transcript:
                no_speech_err = NoSpeechDetectedError(
                    f"No speech detected by engine '{engine_used}'."
                )
                payload = error_to_payload(no_speech_err)
                # Provide a helpful hint for frontend explicitly
                payload.setdefault(
                    "hint",
                    "No speech could be recognized. Please ensure you are speaking clearly and your microphone is working.",
                )
                logger.info("No speech detected by engine=%s", engine_used)
                return {
                    "success": False,
                    "transcript": "",
                    "engine": engine_used,
                    "confidence": confidence,
                    "error": payload,
                }

            # Successful recognition
            return {
                "success": True,
                "transcript": transcript,
                "engine": engine_used,
                "confidence": confidence,
                "error": None,
            }

        except GenericAppError as ge:
            # Engine-specific known error that we should log and try next engine
            last_exception = ge
            logger.warning("Engine %s reported a GenericAppError: %s", name, ge, exc_info=True)
            continue
        except Exception as e:
            # Unexpected failure from engine: log and try next
            last_exception = e
            logger.exception("Engine %s failed during recognition: %s", name, e)
            continue

    # If we reach here, all engines failed
    # Prefer returning the last engine exception mapped to a friendly payload, but use SpeechModeUnavailableError
    if last_exception is not None:
        # If last_exception is an AppError, use it directly; otherwise wrap message into SpeechModeUnavailableError
        if isinstance(last_exception, AppError):
            payload = error_to_payload(last_exception)
        else:
            # Provide a generic speech unavailable error while embedding last_exception message
            msg = f"All speech engines failed. Last error: {str(last_exception)}"
            wrapper = SpeechModeUnavailableError(msg)
            payload = error_to_payload(wrapper)
        return {
            "success": False,
            "transcript": "",
            "engine": None,
            "confidence": None,
            "error": payload,
        }

    # Fallback - should be unreachable
    fallback_err = SpeechModeUnavailableError("Speech recognition failed for unknown reasons.")
    return {
        "success": False,
        "transcript": "",
        "engine": None,
        "confidence": None,
        "error": error_to_payload(fallback_err),
    }