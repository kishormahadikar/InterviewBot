import threading
import time
import logging
from typing import Dict, Any, List, Optional, Tuple

import numpy as np
import cv2

from src.config import get_settings
from src.errors import ProctoringError

log = logging.getLogger(__name__)

# Try to import MediaPipe lazily. If import fails, we'll raise ProctoringError when trying to use it.
try:
    import mediapipe as mp  # type: ignore
    from mediapipe.framework.formats import landmark_pb2  # type: ignore
    _MP_AVAILABLE = True
    _mp_face_mesh = mp.solutions.face_mesh
except Exception:
    _MP_AVAILABLE = False
    _mp_face_mesh = None

# Global face mesh instance and locks.
_face_mesh_instance = None  # type: Optional[mp.solutions.face_mesh.FaceMesh]
_face_mesh_init_lock = threading.Lock()
_face_mesh_process_lock = threading.Lock()  # protect concurrent calls to .process()

# Per-session storage: map session_id -> {"state": {...}, "lock": threading.Lock()}
_sessions: Dict[str, Dict[str, Any]] = {}
_sessions_lock = threading.Lock()  # guards creation/removal of per-session entries

# Settings access
_settings = get_settings()


def _init_face_mesh():
    """
    Lazily initialize the MediaPipe FaceMesh instance in a thread-safe way.
    """
    global _face_mesh_instance
    if _face_mesh_instance is not None:
        return _face_mesh_instance
    if not _MP_AVAILABLE or _mp_face_mesh is None:
        raise ProctoringError(
            "Proctoring requires MediaPipe. Install mediapipe package: pip install mediapipe"
        )
    with _face_mesh_init_lock:
        if _face_mesh_instance is None:
            # Note: configuration tuned for realtime video. Adjust min_detection_confidence or
            # max_num_faces to reduce CPU.
            _face_mesh_instance = _mp_face_mesh.FaceMesh(
                static_image_mode=False,
                max_num_faces=4,
                refine_landmarks=True,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5,
            )
    return _face_mesh_instance


def _get_session_entry(session_id: str) -> Dict[str, Any]:
    """
    Return or create the per-session entry which contains both state and a per-session lock.
    This function is thread-safe.
    """
    with _sessions_lock:
        entry = _sessions.get(session_id)
        if entry is None:
            entry = {
                "state": {
                    # events is a list of event dicts in chronological order
                    "events": [],
                    # last_event_times can track when each event type was last emitted
                    "last_event_times": {},
                    # face presence tracking
                    "last_face_seen_at": None,  # timestamp when a face was last seen; None means unknown/not-initialized
                    "no_face_event_emitted": False,  # whether we already emitted NO_FACE for current absence period
                    # gaze tracking
                    "gaze_start_at": None,  # when non-forward gaze started (None when looking forward)
                    "last_gaze": "unknown",
                    # last face_count observed (useful for transition detection)
                    "last_face_count": 0,
                },
                "lock": threading.Lock(),  # per-session lock for all state mutations
            }
            _sessions[session_id] = entry
        return entry


def _append_event(session_id: str, state: Dict[str, Any], event: Dict[str, Any]) -> None:
    """
    Append an event into session state in a thread-safe way. Caller must supply session_id and state
    and use the per-session lock when invoking this helper.
    """
    # This function assumes caller has acquired the session lock. Keep it minimal.
    events = state["events"]
    events.append(event)
    # track last emitted time for the code
    code = event.get("code")
    if code:
        state["last_event_times"][code] = event.get("timestamp", time.time())


def _compute_gaze_direction(landmarks: List[landmark_pb2.NormalizedLandmark], image_width: int) -> str:
    """
    Coarse heuristic to determine gaze direction: 'forward', 'left', 'right', or 'unknown'.
    We try to use iris center landmarks (if available) as the most reliable indicator;
    otherwise fall back to eye corner landmarks.

    Notes:
    - This is a heuristic and not robust. For production, consider using a specialized gaze estimator.
    - image_width is used to normalize thresholds across resolutions.
    """
    try:
        num_landmarks = len(landmarks)
        # Prefer iris center indices if available (MediaPipe FaceMesh iris model typically uses 468-476)
        left_iris_idx = 470  # approximate center of left iris (468-471)
        right_iris_idx = 475  # approximate center of right iris (473-476)

        if num_landmarks > right_iris_idx:
            left_iris = landmarks[left_iris_idx]
            right_iris = landmarks[right_iris_idx]
            gaze_x = (left_iris.x + right_iris.x) / 2.0
            # face center approximate using nose tip if available
            nose_idx = 1 if num_landmarks > 1 else None
            if nose_idx is not None:
                nose = landmarks[nose_idx]
                face_center_x = nose.x
            else:
                face_center_x = 0.5
        else:
            # Fallback to eye outer corners: 33 (left) and 263 (right) are commonly used
            left_eye_idx = 33
            right_eye_idx = 263
            if num_landmarks > right_eye_idx:
                left_eye = landmarks[left_eye_idx]
                right_eye = landmarks[right_eye_idx]
                gaze_x = (left_eye.x + right_eye.x) / 2.0
                # face center with nose tip if available
                nose_idx = 1 if num_landmarks > 1 else None
                face_center_x = landmarks[nose_idx].x if nose_idx is not None else 0.5
            else:
                return "unknown"

        # Convert normalized coords to pixel-ish by multiplying by image_width to make threshold intuitive
        dx = (gaze_x - face_center_x) * image_width
        # threshold in pixels: small threshold since normalized differences are small; tuned experimentally
        threshold_px = max(3.0, 0.03 * image_width)
        if abs(dx) <= threshold_px:
            return "forward"
        elif dx > threshold_px:
            return "right"
        else:
            return "left"
    except Exception:
        # If anything unexpected occurs, return unknown. Don't raise from here.
        log.exception("Error computing gaze direction; marking as unknown.")
        return "unknown"


def process_frame(session_id: str, frame_bgr: np.ndarray) -> Dict[str, Any]:
    """
    Process a single video frame for the given session.

    Returns a dict containing:
      - session_id
      - timestamp
      - face_count (int)
      - face_present (bool)
      - gaze_direction (str): 'forward'|'left'|'right'|'unknown'
      - events_emitted (list of events appended during this call)

    This function is thread-safe with respect to session state and MediaPipe usage.
    """
    ts = time.time()

    if not _settings.PROCTORING_ENABLED:
        return {
            "session_id": session_id,
            "timestamp": ts,
            "face_count": 0,
            "face_present": False,
            "gaze_direction": "unknown",
            "events_emitted": [],
        }

    # Validate input quickly
    if frame_bgr is None or not isinstance(frame_bgr, np.ndarray):
        raise ProctoringError("Invalid frame provided to proctoring.")

    try:
        face_mesh = _init_face_mesh()
    except ProctoringError as pe:
        # bubble up with sanitized message
        log.exception("MediaPipe initialization failed.")
        raise pe

    entry = _get_session_entry(session_id)
    state = entry["state"]
    session_lock = entry["lock"]

    # Optionally downscale to reduce CPU; small frames process faster.
    # For now we operate on original frame but include note for optimization.
    # TODO: consider resizing (e.g., cv2.resize) to a lower resolution if CPU-bound.

    # Convert BGR to RGB as MediaPipe expects RGB
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

    # Tell MediaPipe the image is not writeable to potentially save a copy (per docs)
    # and protect the .process() call with a lock because MediaPipe instances are not thread-safe.
    frame_rgb.setflags(write=False)
    try:
        with _face_mesh_process_lock:
            results = face_mesh.process(frame_rgb)
    finally:
        # restore writeable flag for callers who may reuse frame
        try:
            frame_rgb.setflags(write=True)
        except Exception:
            # ignore if cannot set back
            pass

    # Interpret results
    multi_face_landmarks = getattr(results, "multi_face_landmarks", None) if results is not None else None
    face_count = 0
    gaze_direction = "unknown"
    events_emitted: List[Dict[str, Any]] = []

    try:
        if multi_face_landmarks:
            face_count = len(multi_face_landmarks)
        else:
            face_count = 0

        face_present = face_count > 0

        # Use per-session lock to read/modify session state atomically
        with session_lock:
            # Handle multiple faces
            # Handle multiple faces with a short debounce window to avoid single-frame false positives.
            # We count consecutive frames where face_count > 1 and only emit MULTIPLE_FACES once the
            # configured debounce threshold (VIDEO_MULTIFACE_DEBOUNCE_FRAMES) is reached.
            try:
                debounce_frames = int(getattr(_settings, "VIDEO_MULTIFACE_DEBOUNCE_FRAMES", 3) or 3)
            except Exception:
                debounce_frames = 3

            if face_count > 1:
                # increment consecutive multi-face counter
                state["multi_face_run"] = (state.get("multi_face_run", 0) or 0) + 1
                # only emit if this is a new sustained multi-face period
                if (state.get("multi_face_run", 0) >= debounce_frames) and (state.get("last_face_count", 0) <= 1):
                    event = {
                        "timestamp": ts,
                        "code": "MULTIPLE_FACES",
                        "message": f"{face_count} faces detected",
                        "details": {"face_count": face_count, "session_id": session_id},
                    }
                    _append_event(session_id, state, event)
                    events_emitted.append(event)
            else:
                # reset consecutive multi-face counter when faces reduce to 1 or 0
                state["multi_face_run"] = 0

            state["last_face_count"] = face_count

            # Handle face absence / NO_FACE.
            absence_threshold = float(_settings.PROCTORING_FACE_ABSENCE_THRESHOLD_SECONDS or 0.0)

            last_seen = state.get("last_face_seen_at", None)
            no_face_emitted = bool(state.get("no_face_event_emitted", False))

            if not face_present:
                # If we've never seen a face in this session state yet
                if last_seen is None:
                    if absence_threshold <= 0:
                        # Emit NO_FACE immediately per reviewer feedback when threshold == 0
                        event = {
                            "timestamp": ts,
                            "code": "NO_FACE",
                            "message": "No face detected",
                            "details": {"duration_seconds": 0.0, "session_id": session_id},
                        }
                        _append_event(session_id, state, event)
                        events_emitted.append(event)
                        state["no_face_event_emitted"] = True
                    else:
                        # Start counting absence from now
                        state["last_face_seen_at"] = ts
                        state["no_face_event_emitted"] = False
                else:
                    # There was a prior time we considered as last seen; check duration
                    time_since_seen = ts - last_seen
                    if (not no_face_emitted) and (time_since_seen >= absence_threshold):
                        event = {
                            "timestamp": ts,
                            "code": "NO_FACE",
                            "message": f"No face detected for {time_since_seen:.2f} seconds",
                            "details": {"duration_seconds": time_since_seen, "session_id": session_id},
                        }
                        _append_event(session_id, state, event)
                        events_emitted.append(event)
                        state["no_face_event_emitted"] = True
            else:
                # face_present == True: update last_face_seen_at and reset no_face flags
                state["last_face_seen_at"] = ts
                state["no_face_event_emitted"] = False

        # Gaze estimation: we compute gaze per the first detected face (if any)
        if face_present and multi_face_landmarks and len(multi_face_landmarks) > 0:
            # Choose the first face for gaze estimation (primary subject)
            first_landmarks = multi_face_landmarks[0]
            # MediaPipe returns normalized landmarks
            landmarks = first_landmarks.landmark  # type: ignore
            height, width = frame_rgb.shape[:2]
            gaze_direction = _compute_gaze_direction(landmarks, width)

            # Update gaze state and possibly emit LOOKING_AWAY events
            with session_lock:
                look_away_threshold = float(_settings.PROCTORING_LOOK_AWAY_THRESHOLD or 0.0)
                last_gaze = state.get("last_gaze", "unknown")
                gaze_start_at = state.get("gaze_start_at", None)

                if gaze_direction != "forward":
                    # If we just transitioned into non-forward gaze, start timer
                    if gaze_start_at is None:
                        state["gaze_start_at"] = ts
                    else:
                        # check elapsed
                        elapsed = ts - gaze_start_at
                        if elapsed >= look_away_threshold and (state.get("last_event_times", {}).get("LOOKING_AWAY", 0) < gaze_start_at):
                            # Emit LOOKING_AWAY event
                            event = {
                                "timestamp": ts,
                                "code": "LOOKING_AWAY",
                                "message": f"Looking away ({gaze_direction}) for {elapsed:.2f} seconds",
                                "details": {
                                    "gaze_direction": gaze_direction,
                                    "duration_seconds": elapsed,
                                    "session_id": session_id,
                                },
                            }
                            _append_event(session_id, state, event)
                            events_emitted.append(event)
                else:
                    # looking forward: reset gaze timer
                    state["gaze_start_at"] = None

                state["last_gaze"] = gaze_direction
        else:
            gaze_direction = "unknown"

        # Return summarized info including any events appended during this call
        result = {
            "session_id": session_id,
            "timestamp": ts,
            "face_count": face_count,
            "face_present": face_present,
            "gaze_direction": gaze_direction,
            "events_emitted": events_emitted,
        }
        return result

    except Exception as exc:
        # Log full exception internally for diagnostics but raise a sanitized ProctoringError
        log.exception("Unexpected error while processing proctoring frame.")
        raise ProctoringError("Failed to process proctoring frame due to internal error.")


def get_recent_events(session_id: str, clear: bool = False) -> List[Dict[str, Any]]:
    """
    Retrieve recent proctoring events for a session.
    If clear is True, the session's events list will be cleared atomically.

    This function is thread-safe.
    """
    entry = _get_session_entry(session_id)
    state = entry["state"]
    session_lock = entry["lock"]

    with session_lock:
        events_copy = list(state.get("events", []))
        if clear:
            state["events"] = []
            state["last_event_times"] = {}
    return events_copy


# Optional utility: remove session state (e.g., cleanup when session ends)
def clear_session(session_id: str) -> None:
    """
    Remove session entry entirely. Thread-safe.
    """
    with _sessions_lock:
        if session_id in _sessions:
            del _sessions[session_id]


# Notes on optimization and thread-safety:
# - MediaPipe FaceMesh.process() is protected by _face_mesh_process_lock to avoid concurrent calls.
# - Per-session mutations are guarded by a per-session lock to avoid races on lists/dicts.
# - Consider downscaling frames (cv2.resize) before processing to reduce CPU, or run detection at a lower FPS.
# - Setting frame_rgb.flags.writeable = False before face_mesh.process() can avoid copies and speed up processing.
# - For production, replace the simple gaze heuristic with a proper gaze estimator/model for better accuracy.
