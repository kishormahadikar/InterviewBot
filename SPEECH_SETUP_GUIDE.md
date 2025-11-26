# speech_setup_docs.py
"""
SPEECH_SETUP_DOC

This module serves three purposes:
  1) Contain the human-facing setup and troubleshooting guide for the speech stack
  2) Provide a small, reviewable LangGraph (state machine) implementation
  3) Provide a lightweight test script generator and an embeddable test runner to verify
     microphone detection and basic environment readiness.

If you want a pure Markdown file, rename this module's content to SPEECH_SETUP_GUIDE.md
or write out the SPEECH_SETUP_DOC constant to disk (this module can do that for you).
"""

from __future__ import annotations
import os
import sys
import time
import json
import struct
import threading
import queue
import traceback
from dataclasses import dataclass, asdict
from typing import Callable, Dict, Optional, Any, List, Tuple
from datetime import datetime, timedelta


SPEECH_SETUP_DOC = """
Speech Stack Setup & Troubleshooting Guide
=========================================

Overview
--------
This document helps developers and QA engineers set up and troubleshoot a browser-first
speech system that falls back to backend speech and ultimately to manual text input.
Key design choices:
 - Browser-first speech capture (Web Speech API / MediaRecorder / WebRTC)
 - WebSocket streaming for audio/video using binary frames (no base64) for efficiency
 - Backend fallback using cloud speech services with retries, timeouts, and backoff
 - A minimal LangGraph (state machine) handles the interview flow: GREETING → ASK_QUESTION →
   WAIT_ANSWER → ANALYZE_ANSWER → NEXT_QUESTION | END
 - Simple in-memory session store for prototype; swap to Redis (or DB) for production

1) Installing system-level dependencies (PyAudio, PortAudio)
-----------------------------------------------------------
macOS (Homebrew):
  - brew install portaudio
  - pip install pyaudio
  (If pip install pyaudio fails: pip install pipwin on Windows or use --use-pep517)

Windows:
  - Recommended: use pipwin to install prebuilt wheels: pip install pipwin; pipwin install pyaudio
  - Or download PortAudio and build wheel (more advanced)

Linux (Ubuntu/Debian):
  - sudo apt-get update
  - sudo apt-get install portaudio19-dev python3-dev build-essential
  - pip install pyaudio

Alternative: use sounddevice (recommended if you only need recording/playback)
  - pip install sounddevice
  - On macOS/linux, sounddevice uses PortAudio too but can be simpler to install.

2) Ensure the OS/browser detects microphones
---------------------------------------------
- macOS: System Preferences → Sound → Input; verify microphone is listed and input level moves
- Windows: Control Panel → Sound → Recording; ensure device is enabled and not disabled by privacy
- Linux: pavucontrol (PulseAudio) or alsamixer; ensure device exists and is not muted

Browser permission checks:
- Chrome/Edge/Firefox: click the lock icon in the address bar to inspect permissions; ensure the site
  is allowed to use the microphone.
- WebRTC / MediaRecorder: ensure the site is served over HTTPS (or localhost) to allow microphone access.

Quick checks:
  - Open chrome://settings/content/microphone (Chrome) and verify the device and site exceptions.
  - If microphone shows as "not found" in browser, verify OS-level access and then restart the browser.

3) Running the test script (test_speech_setup.py)
-------------------------------------------------
A companion test script is provided (test_speech_setup.py). It:
 - Detects optional dependencies (sounddevice, pyaudio, speech_recognition)
 - Lists audio devices available to Python
 - Attempts a short (1s) loopback / recording test if a microphone is present
 - Provides clear textual outputs and exit codes

Interpretation:
 - "Devices found:" → good, OS sees one or more devices
 - "Recording OK" or a saved test file → microphone input is reachable
 - Permission errors → browser permissions / OS privacy settings problem
 - Missing dependencies → the script will print installation hints

4) Common problems & fixes
---------------------------
No microphone:
 - Confirm the physical device and cables
 - Confirm OS-level detection (Sound settings)
 - Try a different USB port or built-in mic

Permission denied (in browser):
 - Check site permission for microphone
 - Ensure page is loaded over HTTPS (or localhost)
 - For macOS 10.14+: grant mic access to the browser in System Preferences → Security & Privacy

SpeechRecognition engine issues:
 - If backend speech fails, check API keys & network access
 - Ensure you do not hardcode secrets; use environment variables or config files
 - For cloud-based engines, add per-request timeout and retries with exponential backoff

5) How fallback works (browser → backend → text)
-------------------------------------------------
 - Primary: Browser speech (Web Speech API or MediaRecorder + frontend VAD)
    - Low latency, transcribed locally (on-device) if using browser speech recognition
    - If MediaRecorder used, we stream binary PCM/Opus chunks to backend for transcription

 - Fallback 1: Backend speech service (Opus or 16kHz PCM)
    - Browser sends chunks over a binary WebSocket frame; server assembles and sends to engine
    - Backend selects engine based on policy (local engine, cloud engine, configured priorities)

 - Fallback 2: Manual text input
    - If both browser and backend speech fail or user prefers, the UI exposes a text input box

This ensures users can continue the interview even if speech capture or recognition fails.

Implementation & Robustness Notes (developer checklist)
------------------------------------------------------
A. WebSocket streaming (recommended binary format)
 - Use binary frames for audio/video payloads (avoid base64).
 - Define a stable packet header for audio:
   Header (fixed-size, network byte order):
     - uint32 timestamp_ms (milliseconds since epoch)
     - uint32 sequence (monotonic per-session)
     - uint8  is_final (0/1)
     - uint8  codec_id (1=pcm16, 2=opus)
     - uint16 sample_rate
     - uint8  channels
     - uint16 payload_length (or use WebSocket frame length)

 - Implement backpressure:
   - Client-side: queue with max size; on saturation drop-oldest or reject with error
   - Server-side: validate session_id, check origin, rate-limit per session

 - Connection health:
   - Implement ping/pong and reassembly checks; support cancelling recognitions on disconnect

B. Audio encoding & interoperability
 - Prefer Opus when using MediaRecorder/WebRTC (better resilience and bandwidth).
 - If using PCM: use 16-bit signed little-endian, mono, 16000 Hz unless otherwise negotiated.
 - On session handshake, advertise supported codecs and sample rates.

C. Backend speech service (enhanced_speech_service)
 - Engine selection policy with weights/priorities
 - Per-request timeout (configurable) and retry with exponential backoff
 - Return structured metadata: { confidence, engine_used, raw_response }
 - Fallback to text-mode gracefully if recognition fails

D. Video/proctoring pipeline
 - Run heavy processing (MediaPipe/OpenCV) on background workers (threadpool/process pool)
 - Aggregate proctoring events and emit summaries every 3–5 seconds
 - Provide privacy/consent notice and retention policy documentation

E. Session lifecycle & store
 - In-memory store OK for dev, add TTL and cleanup thread
 - For prod, use Redis with minimal PII; encrypt audio at rest if stored

F. LLM/OpenAI client robustness
 - Centralize retries, rate-limit handling, backoff; read API keys from env
 - Sanitize prompts and responses; log sanitized traces for debugging
 - Use deterministic truncation rules for long histories

G. Error schema
 - Standard error shape:
   { "code": "INVALID_SESSION", "message": "Session not found", "hint": "Check session_id", "details": {...} }

H. Security & privacy
 - Force HTTPS/WSS in production
 - Enforce origin checks for WebSockets
 - Provide explicit consent UI for audio/video capture and third-party ML usage

I. Frontend resilience
 - Expose retry paths, allow manual text mode, implement resumable uploads for long audio

Appendix: Example WebSocket audio packet (conceptual)
 - [timestamp_ms:uint32][sequence:uint32][is_final:uint8][codec:uint8][sample_rate:uint16]
   [channels:uint8][payload_bytes...]

End of document.
"""


# -------------------------
# Minimal LangGraph (graph.py-like) Implementation
# -------------------------
@dataclass
class Transition:
    to_state: str
    condition: Optional[Callable[[Any], bool]] = None
    timeout_seconds: Optional[float] = None  # optional timeout for automatic transition


class LangGraph:
    """
    Simple deterministic state machine (LangGraph) with optional timeouts.

    Usage:
      g = LangGraph(initial_state="GREETING")
      g.add_transition("GREETING", Transition("ASK_QUESTION"))
      g.start()
      g.trigger("ASK_QUESTION")
    """

    def __init__(self, initial_state: str):
        self.initial_state = initial_state
        self.current_state = initial_state
        self.states: Dict[str, List[Transition]] = {}
        self._lock = threading.Lock()
        self._timeout_timer: Optional[threading.Timer] = None

    def add_state(self, state_name: str):
        if state_name not in self.states:
            self.states[state_name] = []

    def add_transition(self, from_state: str, transition: Transition):
        self.add_state(from_state)
        self.add_state(transition.to_state)
        self.states[from_state].append(transition)

    def start(self):
        with self._lock:
            self.current_state = self.initial_state
            self._clear_timer()
            self._set_timer_for_state(self.current_state)

    def trigger(self, to_state: str, payload: Any = None) -> bool:
        """
        Trigger a transition to a named state if a deterministic transition exists.
        Returns True if transition performed, False otherwise.
        """
        with self._lock:
            transitions = self.states.get(self.current_state, [])
            # Find first transition matching to_state and condition
            for t in transitions:
                if t.to_state != to_state:
                    continue
                if t.condition is None or t.condition(payload):
                    self._do_transition(t)
                    return True
            return False

    def _do_transition(self, transition: Transition):
        self.current_state = transition.to_state
        self._clear_timer()
        self._set_timer_for_state(self.current_state)

    def _on_timeout(self, state: str):
        with self._lock:
            # Find any transition from state that has timeout and is due
            transitions = self.states.get(state, [])
            for t in transitions:
                if t.timeout_seconds is not None:
                    # Timeout transition fires to the first defined
                    self._do_transition(t)
                    return

    def _set_timer_for_state(self, state: str):
        # If any outgoing transition from this state has timeout, schedule the shortest
        transitions = self.states.get(state, [])
        timeouts = [t.timeout_seconds for t in transitions if t.timeout_seconds is not None]
        if timeouts:
            shortest = min(timeouts)
            self._timeout_timer = threading.Timer(shortest, self._on_timeout, args=(state,))
            self._timeout_timer.daemon = True
            self._timeout_timer.start()

    def _clear_timer(self):
        if self._timeout_timer:
            try:
                self._timeout_timer.cancel()
            except Exception:
                pass
        self._timeout_timer = None

    def get_state(self) -> str:
        with self._lock:
            return self.current_state

    def to_dict(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "initial_state": self.initial_state,
                "current_state": self.current_state,
                "states": {k: [asdict(t) for t in v] for k, v in self.states.items()},
            }


# -------------------------
# Audio/WebSocket packet helpers & constants
# -------------------------
# codec identifiers
CODEC_PCM16 = 1
CODEC_OPUS = 2

# Packet header format:
# uint32 timestamp_ms, uint32 sequence, uint8 is_final, uint8 codec_id,
# uint16 sample_rate, uint8 channels, uint16 reserved (alignment) => total 4+4+1+1+2+1+2 = 15 bytes
# For convenience we make it 16 bytes (pad 1 byte)
_AUD_HDR_STRUCT = struct.Struct("!I I B B H B B")  # network (big-endian)


def pack_audio_chunk(timestamp_ms: int, sequence: int, is_final: int, codec_id: int,
                     sample_rate: int, channels: int, payload: bytes) -> bytes:
    header = _AUD_HDR_STRUCT.pack(timestamp_ms, sequence, is_final, codec_id,
                                  sample_rate, channels, 0)
    return header + payload


def unpack_audio_chunk(frame: bytes) -> Tuple[dict, bytes]:
    if len(frame) < _AUD_HDR_STRUCT.size:
        raise ValueError("Frame too small for header")
    header = frame[:_AUD_HDR_STRUCT.size]
    payload = frame[_AUD_HDR_STRUCT.size:]
    timestamp_ms, sequence, is_final, codec_id, sample_rate, channels, _pad = _AUD_HDR_STRUCT.unpack(header)
    meta = {
        "timestamp_ms": timestamp_ms,
        "sequence": sequence,
        "is_final": bool(is_final),
        "codec_id": codec_id,
        "sample_rate": sample_rate,
        "channels": channels
    }
    return meta, payload


# -------------------------
# Error Schema
# -------------------------
@dataclass
class ErrorSchema:
    code: str
    message: str
    hint: Optional[str] = None
    details: Optional[dict] = None

    def to_dict(self):
        d = {"code": self.code, "message": self.message}
        if self.hint:
            d["hint"] = self.hint
        if self.details:
            d["details"] = self.details
        return d


COMMON_ERRORS = {
    "INVALID_SESSION": ErrorSchema("INVALID_SESSION", "Session not found", hint="Check session_id"),
    "AUTH_REQUIRED": ErrorSchema("AUTH_REQUIRED", "Authentication required", hint="Set API key in env"),
    "AUDIO_FORMAT_UNSUPPORTED": ErrorSchema("AUDIO_FORMAT_UNSUPPORTED", "Audio format unsupported",
                                           hint="Use opus or pcm16@16000"),
    "PROCTORING_ALERT": ErrorSchema("PROCTORING_ALERT", "Proctoring rule triggered"),
    "LLM_RATE_LIMIT": ErrorSchema("LLM_RATE_LIMIT", "LLM rate limited", hint="Retry with backoff"),
    "INTERNAL_ERROR": ErrorSchema("INTERNAL_ERROR", "Internal server error")
}


# -------------------------
# Simple in-memory Session Store with TTL cleanup
# -------------------------
class SessionStore:
    def __init__(self, ttl_seconds: int = 3600):
        self._store: Dict[str, Tuple[dict, datetime]] = {}
        self.ttl = ttl_seconds
        self._lock = threading.Lock()
        self._cleanup_thread = threading.Thread(target=self._cleanup_loop, daemon=True)
        self._cleanup_thread.start()

    def create(self, session_id: str, data: dict):
        with self._lock:
            self._store[session_id] = (data, datetime.utcnow())

    def get(self, session_id: str) -> Optional[dict]:
        with self._lock:
            row = self._store.get(session_id)
            if not row:
                return None
            data, created = row
            if datetime.utcnow() - created > timedelta(seconds=self.ttl):
                del self._store[session_id]
                return None
            return data

    def delete(self, session_id: str):
        with self._lock:
            if session_id in self._store:
                del self._store[session_id]

    def _cleanup_loop(self):
        while True:
            with self._lock:
                now = datetime.utcnow()
                to_del = []
                for k, (_, created) in list(self._store.items()):
                    if now - created > timedelta(seconds=self.ttl):
                        to_del.append(k)
                for k in to_del:
                    del self._store[k]
            time.sleep(max(10, int(self.ttl / 10)))


# -------------------------
# OpenAI client placeholder with retries (reads key from env)
# -------------------------
class OpenAIClient:
    def __init__(self, api_key_env: str = "OPENAI_API_KEY", max_retries: int = 3):
        self.api_key = os.environ.get(api_key_env)
        self.max_retries = max_retries
        # Do not raise here; allowed to be None for local test scripts

    def _request_with_retries(self, func: Callable[[], Any]) -> Any:
        delay = 1.0
        for attempt in range(1, self.max_retries + 1):
            try:
                return func()
            except Exception as e:
                if attempt == self.max_retries:
                    raise
                time.sleep(delay)
                delay *= 2

    def simple_completion(self, prompt: str, model: str = "gpt-4"):
        """
        Placeholder: implement actual API request here using openai package or http client.
        This method demonstrates retry/backoff pattern.
        """
        if not self.api_key:
            raise RuntimeError("OPENAI_API_KEY not set")
        def call():
            # Real implementation would call the OpenAI or other LLM API
            # Return a mocked response for tests
            return {"model": model, "prompt": prompt, "result": "MOCKED_RESPONSE", "meta": {}}
        return self._request_with_retries(call)


# -------------------------
# Test script generator & runner
# -------------------------
_TEST_SCRIPT_FILENAME = "test_speech_setup.py"
_TEST_SCRIPT_CONTENT = r'''#!/usr/bin/env python3
"""
test_speech_setup.py

A simple, import-guarded script to validate microphone availability and basic environment readiness.
It tries optional dependencies but does not fail if they're missing. Designed to be friendly for CI.
"""

import sys
import time

def main():
    print("test_speech_setup: Starting checks...")
    tried = False
    # Try sounddevice first
    try:
        import sounddevice as sd
        tried = True
        print("sounddevice available. Listing devices:")
        for i, dev in enumerate(sd.query_devices()):
            print(f"  [{i}] {dev['name']} - max_input_channels={dev.get('max_input_channels')}")
        # Try a short recording if an input-capable device exists
        default = sd.default.device
        if default is not None:
            print("Attempting short recording (1s) to verify microphone...")
            try:
                fs = 16000
                duration = 1.0
                rec = sd.rec(int(duration * fs), samplerate=fs, channels=1, dtype='int16')
                sd.wait()
                print("Recording successful (sounddevice).")
            except Exception as e:
                print("Recording failed:", str(e))
        else:
            print("No default device set in sounddevice.")
    except Exception as e:
        print("sounddevice not available:", str(e))

    # Try pyaudio as fallback
    try:
        import pyaudio
        tried = True
        pa = pyaudio.PyAudio()
        print("pyaudio available. Listing devices:")
        for i in range(pa.get_device_count()):
            info = pa.get_device_info_by_index(i)
            print(f"  [{i}] {info.get('name')} - maxInputChannels={info.get('maxInputChannels')}")
        pa.terminate()
    except Exception as e:
        print("pyaudio not available:", str(e))

    # Try speech_recognition micro check
    try:
        import speech_recognition as sr
        print("speech_recognition available. Recognizers:", sr.Recognizer)
    except Exception as e:
        print("speech_recognition not available:", str(e))

    if not tried:
        print("\\nNo audio libraries available (sounddevice or pyaudio).")
        print("Install with: pip install sounddevice   OR   pip install pyaudio   (see platform notes)")
        sys.exit(2)

    print("\\nAll checks done. If devices were listed, the OS and Python can see microphones.")
    sys.exit(0)

if __name__ == '__main__':
    main()
'''


def write_test_script(path: Optional[str] = None) -> str:
    path = path or os.path.join(os.getcwd(), _TEST_SCRIPT_FILENAME)
    if os.path.exists(path):
        return path
    with open(path, "w", encoding="utf-8") as f:
        f.write(_TEST_SCRIPT_CONTENT)
    try:
        os.chmod(path, 0o755)
    except Exception:
        pass
    return path


def run_embedded_test():
    """
    Run a lightweight check: try to import sounddevice or pyaudio, list devices, and print results.
    This is meant to mimic test_speech_setup.py without writing files.
    """
    print("Embedded test: Checking for audio capture libraries and devices...")
    tried = False
    try:
        import sounddevice as sd
        tried = True
        print("sounddevice found. Default device info (if any):", sd.default.device)
        try:
            devs = sd.query_devices()
            print(f"Found {len(devs)} device(s). Showing up to 5:")
            for dev in devs[:5]:
                print(" -", dev.get("name"), "inp_ch:", dev.get("max_input_channels"))
        except Exception as e:
            print("Could not list devices via sounddevice:", e)
    except Exception as e:
        print("sounddevice not available:", e)
    try:
        import pyaudio
        tried = True
        pa = pyaudio.PyAudio()
        cnt = pa.get_device_count()
        print(f"pyaudio found. Device count: {cnt}. Showing up to 5:")
        for i in range(min(5, cnt)):
            info = pa.get_device_info_by_index(i)
            print(" -", info.get("name"), "inp_ch:", info.get("maxInputChannels"))
        pa.terminate()
    except Exception as e:
        print("pyaudio not available:", e)

    if not tried:
        print("No audio libraries available. To run full checks install 'sounddevice' or 'pyaudio'.")
        print("See package notes in documentation.")
    else:
        print("Embedded test completed.")


# -------------------------
# Small unit test for CI: ensure SPEECH_SETUP_DOC exists
# -------------------------
def _ci_unit_check_speech_doc():
    try:
        from speech_setup_docs import SPEECH_SETUP_DOC  # type: ignore
        assert isinstance(SPEECH_SETUP_DOC, str) and len(SPEECH_SETUP_DOC) > 100
        print("CI check: SPEECH_SETUP_DOC present.")
        return True
    except Exception as e:
        print("CI check failed:", e)
        return False


# -------------------------
# CLI / __main__ behavior
# -------------------------
def _print_usage():
    print("speech_setup_docs.py usage:")
    print("  python speech_setup_docs.py --print-doc    # prints the doc to stdout")
    print("  python speech_setup_docs.py --write-test   # writes test_speech_setup.py to cwd")
    print("  python speech_setup_docs.py --run-test     # runs embedded test routine")
    print("  python speech_setup_docs.py --ci-check     # run small CI unit check")
    print("  python speech_setup_docs.py --dump-md PATH # write the SPEECH_SETUP_DOC to PATH")


def _dump_md(path: str):
    with open(path, "w", encoding="utf-8") as f:
        f.write(SPEECH_SETUP_DOC)
    print("Wrote documentation to", path)


if __name__ == "__main__":
    args = sys.argv[1:]
    if not args:
        _print_usage()
        sys.exit(0)
    cmd = args[0]
    try:
        if cmd == "--print-doc":
            print(SPEECH_SETUP_DOC)
        elif cmd == "--write-test":
            p = write_test_script()
            print("Wrote test script to:", p)
        elif cmd == "--run-test":
            run_embedded_test()
        elif cmd == "--ci-check":
            ok = _ci_unit_check_speech_doc()
            sys.exit(0 if ok else 2)
        elif cmd == "--dump-md":
            if len(args) < 2:
                print("Missing path argument for --dump-md")
                sys.exit(2)
            _dump_md(args[1])
        else:
            print("Unknown command:", cmd)
            _print_usage()
    except Exception as e:
        print("Error during command:", e)
        traceback.print_exc()
        sys.exit(1)