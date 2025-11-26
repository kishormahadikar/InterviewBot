from typing import Any, Dict, Optional


class AppError(Exception):
    """
    Base class for application-specific errors.
    Includes a machine-readable code and a human-readable message.
    """

    def __init__(self, message: Optional[str] = None, code: str = "app_error") -> None:
        self.code = code
        self.message = message or "An application error occurred."
        super().__init__(self.message)

    def to_payload(self) -> Dict[str, Any]:
        payload = {
            "type": self.__class__.__name__,
            "code": self.code,
            "message": self.message,
        }
        hint = _DEFAULT_HINTS.get(self.__class__, None) or _DEFAULT_HINTS_BY_CODE.get(self.code)
        if hint:
            payload["hint"] = hint
        return payload


class SpeechModeUnavailableError(AppError):
    def __init__(self, message: Optional[str] = None) -> None:
        super().__init__(
            message=message or "Speech mode is unavailable.",
            code="speech_mode_unavailable",
        )


class NoMicrophoneError(AppError):
    def __init__(self, message: Optional[str] = None) -> None:
        super().__init__(
            message=message or "No microphone detected.",
            code="no_microphone",
        )


class NetworkError(AppError):
    def __init__(self, message: Optional[str] = None) -> None:
        super().__init__(
            message=message or "A network error occurred.",
            code="network_error",
        )


class ProctoringError(AppError):
    def __init__(self, message: Optional[str] = None) -> None:
        super().__init__(
            message=message or "A proctoring error occurred.",
            code="proctoring_error",
        )


class ResumeProcessingError(AppError):
    def __init__(self, message: Optional[str] = None) -> None:
        super().__init__(
            message=message or "Failed to process the resume.",
            code="resume_processing_error",
        )


class GenericAppError(AppError):
    def __init__(self, message: Optional[str] = None) -> None:
        super().__init__(
            message=message or "An error occurred in the application.",
            code="generic_app_error",
        )


# Hints to present to users for specific exception classes
_DEFAULT_HINTS = {
    NoMicrophoneError: "Please check your microphone connection and browser permissions.",
    SpeechModeUnavailableError: "Speech mode is not available on this device or browser. Try a different browser or device.",
    NetworkError: "Please check your internet connection and try again.",
    ProctoringError: "Proctoring failed. Ensure your camera is connected and permissions are granted.",
    ResumeProcessingError: "Please verify the resume file format and size, then try again.",
}

# Also allow lookup by code in case an AppError subclass isn't present
_DEFAULT_HINTS_BY_CODE = {
    "no_microphone": _DEFAULT_HINTS.get(NoMicrophoneError),
    "speech_mode_unavailable": _DEFAULT_HINTS.get(SpeechModeUnavailableError),
    "network_error": _DEFAULT_HINTS.get(NetworkError),
    "proctoring_error": _DEFAULT_HINTS.get(ProctoringError),
    "resume_processing_error": _DEFAULT_HINTS.get(ResumeProcessingError),
    "generic_app_error": "Please try again or contact support if the problem persists.",
    "app_error": "Please try again or contact support.",
}


def error_to_payload(exc: Exception) -> Dict[str, Any]:
    """
    Normalize any exception into a JSON-serializable dict with fields:
      - type: exception class name
      - code: machine-readable error code (string)
      - message: human-readable message
      - hint: optional user-facing hint (string)

    Known AppError instances will preserve their code/message and may include a helpful hint.
    Unknown exceptions will be mapped to a generic internal error payload.
    """
    # If it's an AppError (our structured errors), use its data
    if isinstance(exc, AppError):
        payload = {
            "type": exc.__class__.__name__,
            "code": str(exc.code),
            "message": str(exc.message or exc),
        }
        # Prefer class-level hint, fallback to code-level hint
        hint = _DEFAULT_HINTS.get(exc.__class__) or _DEFAULT_HINTS_BY_CODE.get(exc.code)
        if hint:
            payload["hint"] = hint
        return payload

    # Map some common built-in exceptions to better codes/hints
    if isinstance(exc, ConnectionError):
        payload = {
            "type": exc.__class__.__name__,
            "code": "connection_error",
            "message": str(exc) or "A connection error occurred.",
            "hint": _DEFAULT_HINTS_BY_CODE.get("network_error"),
        }
        return payload

    # Fallback for all other exceptions
    message = str(exc) or "An internal error occurred."
    payload = {
        "type": exc.__class__.__name__,
        "code": "internal_error",
        "message": message,
        "hint": "An unexpected error occurred. Please try again or contact support.",
    }
    return payload