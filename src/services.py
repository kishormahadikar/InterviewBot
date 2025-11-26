"""
Legacy compatibility shim for the old `src.services` module.

All real logic has moved to src.services_fastapi. This module provides thin
wrappers preserving the older API surface so older imports continue to work.
Wrappers emit a DeprecationWarning advising callers to use the new module.
"""

from typing import Any, Awaitable, Callable
import warnings

from . import services_fastapi  # new implementation

# Helper to warn callers that this module is legacy
def _warn_deprecated(name: str) -> None:
    warnings.warn(
        f"src.services.{name} is deprecated and delegates to src.services_fastapi.{name}. "
        "Please update imports to use src.services_fastapi.",
        DeprecationWarning,
        stacklevel=3,
    )


# Thin async wrapper that delegates to services_fastapi.process_resume_and_create_session
async def start_interview_session(*args: Any, **kwargs: Any) -> Any:
    """
    Legacy entrypoint name preserved for compatibility.

    Delegates to: services_fastapi.process_resume_and_create_session(...)
    """
    _warn_deprecated("start_interview_session")
    return await services_fastapi.process_resume_and_create_session(*args, **kwargs)


# Provide a direct alias with deprecation warning for the exact new name as well
async def process_resume_and_create_session(*args: Any, **kwargs: Any) -> Any:
    """
    Deprecated passthrough to services_fastapi.process_resume_and_create_session.
    """
    _warn_deprecated("process_resume_and_create_session")
    return await services_fastapi.process_resume_and_create_session(*args, **kwargs)


# Session accessors / state machine passthroughs
async def get_session(*args: Any, **kwargs: Any) -> Any:
    _warn_deprecated("get_session")
    return await services_fastapi.get_session(*args, **kwargs)


async def step_interview(*args: Any, **kwargs: Any) -> Any:
    _warn_deprecated("step_interview")
    return await services_fastapi.step_interview(*args, **kwargs)


# Websocket handlers (async) passthroughs
async def handle_interview_ws(*args: Any, **kwargs: Any) -> Any:
    _warn_deprecated("handle_interview_ws")
    return await services_fastapi.handle_interview_ws(*args, **kwargs)


async def handle_audio_ws(*args: Any, **kwargs: Any) -> Any:
    _warn_deprecated("handle_audio_ws")
    return await services_fastapi.handle_audio_ws(*args, **kwargs)


async def handle_video_ws(*args: Any, **kwargs: Any) -> Any:
    _warn_deprecated("handle_video_ws")
    return await services_fastapi.handle_video_ws(*args, **kwargs)


# Export the new client functions/objects directly for convenience, but warn on access.
# For simple attribute access (non-call), provide thin wrappers that warn and return the target.
def _wrap_attr(name: str) -> Any:
    _warn_deprecated(name)
    return getattr(services_fastapi, name)


# Public surface exported (helps star-imports behave)
__all__ = [
    "start_interview_session",
    "process_resume_and_create_session",
    "get_session",
    "step_interview",
    "handle_interview_ws",
    "handle_audio_ws",
    "handle_video_ws",
]

# Backwards-compatible direct references (if some callers expect to import these symbols)
# Note: we intentionally do not create synchronous wrappers around the async functions;
# callers should await the returned coroutines as before.
for name in __all__:
    globals().setdefault(name, globals()[name])