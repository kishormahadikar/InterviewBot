import io
import json
import logging
import threading
import wave
from typing import Any, Dict, Optional, Tuple

from src.errors import GenericAppError

logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())

# Optional/backwards-compatible imports for speech engines.
_vosk = None
_pocketsphinx = None
_speech_recognition = None
_soundfile = None

try:
    import vosk as _vosk  # type: ignore

    _vosk_available = True
    _vosk = _vosk
except Exception as e:  # pragma: no cover - defensive import handling
    _vosk_available = False
    logger.debug("Vosk import failed: %s", e)

try:
    import pocketsphinx as _pocketsphinx_mod  # type: ignore

    _pocketsphinx = _pocketsphinx_mod
    _pocketsphinx_available = True
except Exception as e:  # pragma: no cover - defensive import handling
    _pocketsphinx_available = False
    logger.debug("pocketsphinx import failed: %s", e)

try:
    import speech_recognition as _sr  # type: ignore

    _speech_recognition = _sr
    _sr_available = True
except Exception as e:  # pragma: no cover - defensive import handling
    _sr_available = False
    logger.debug("speech_recognition import failed: %s", e)

try:
    import soundfile as _sf  # type: ignore

    _soundfile = _sf
    _sf_available = True
except Exception as e:  # pragma: no cover - defensive import handling
    _sf_available = False
    logger.debug("soundfile import failed: %s", e)

# Caches to avoid expensive per-call initialization
_VOSK_MODELS: Dict[str, Any] = {}
_VOSK_MODELS_LOCK = threading.Lock()

_POCKETSPHINX_DECODERS: Dict[str, Tuple[Any, threading.Lock]] = {}
_POCKETSPHINX_LOCK = threading.Lock()


def _read_wave_bytes_wavmodule(bio: io.BytesIO) -> Tuple[bytes, int]:
    """
    Read WAV bytes using the stdlib wave module and return raw PCM16 little-endian bytes and sample rate.
    This only supports PCM WAV files. If the WAV is not PCM or not 16-bit, raise an Exception so the
    caller can fall back to using soundfile for more general decoding/conversion.
    """
    try:
        bio.seek(0)
        with wave.open(bio, "rb") as wf:
            n_channels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            framerate = wf.getframerate()
            n_frames = wf.getnframes()
            frames = wf.readframes(n_frames)
    except wave.Error as e:
        logger.debug("wave module failed to read WAV: %s", e)
        raise

    # If not PCM16 (sampwidth != 2) or not little endian, fall back to soundfile for robust conversion.
    if sampwidth != 2:
        raise ValueError("WAV is not 16-bit PCM; need conversion")

    # If stereo/multi-channel, convert to mono by simple averaging.
    if n_channels == 1:
        return frames, framerate

    # Convert interleaved bytes to mono by averaging samples
    import array

    # 'h' is signed short (2 bytes)
    arr = array.array("h")
    arr.frombytes(frames)
    mono = array.array("h", (0 for _ in range(len(arr) // n_channels)))
    idx = 0
    for i in range(0, len(arr), n_channels):
        s = 0
        for ch in range(n_channels):
            s += arr[i + ch]
        mono[idx] = int(s / n_channels)
        idx += 1
    return mono.tobytes(), framerate


def _read_audio_bytes_with_soundfile(bio: io.BytesIO) -> Tuple[bytes, int]:
    """
    Read arbitrary audio bytes using soundfile (libsndfile). Returns PCM16 little-endian bytes and sample rate.
    Raises GenericAppError with helpful hint if soundfile is not available or reading fails.
    """
    if not _sf_available:
        logger.debug("soundfile not available to decode non-PCM WAV or compressed audio.")
        raise GenericAppError(
            "Unable to decode audio: soundfile (pysoundfile) is not installed.",
        )

    try:
        bio.seek(0)
        # Prefer explicit SoundFile API which is sometimes more tolerant with file-like objects
        with _soundfile.SoundFile(bio) as sf:
            data = sf.read(dtype="int16")  # may return (n_frames, n_channels) numpy array or 1D
            samplerate = sf.samplerate
    except Exception as e:
        logger.debug("soundfile failed to read audio bytes: %s", e, exc_info=True)
        # Provide a GenericAppError so callers can uniformly handle errors
        raise GenericAppError(
            f"Failed to decode audio via soundfile: {e}. Ensure the file is a supported audio format.",
        )

    # Convert numpy arrays to bytes and mix to mono if necessary
    try:
        import numpy as _np

        arr = _np.asarray(data)
        if arr.ndim == 2 and arr.shape[1] > 1:
            # average channels -> mono
            arr = _np.mean(arr.astype("int32"), axis=1).astype("int16")
        elif arr.ndim == 2 and arr.shape[1] == 1:
            arr = arr[:, 0].astype("int16")
        else:
            arr = arr.astype("int16")
        pcm_bytes = arr.tobytes()
    except Exception:
        # Fallback if numpy is not available: try to handle single-channel list/sequence
        try:
            # data might already be native Python sequence of ints
            pcm_bytes = bytes(bytearray(data))
        except Exception as e:
            logger.debug("Failed to normalize soundfile output: %s", e, exc_info=True)
            raise GenericAppError(
                f"Failed to normalize audio data: {e}",
            )

    return pcm_bytes, int(samplerate)


def _ensure_pcm16_mono(audio_bytes: bytes) -> Tuple[bytes, int]:
    """
    Normalize arbitrary audio bytes to PCM16 little-endian mono raw bytes and return (pcm_bytes, samplerate).

    Strategy:
    1) Try to read as WAV using the stdlib wave module (fast path for common WAV files).
       If the WAV is 16-bit PCM, return raw frames; if stereo, mix to mono.
    2) Otherwise, fall back to soundfile for robust decoding/conversion (supports MP3, OGG, etc).
    """
    bio = io.BytesIO(audio_bytes)

    # Fast path: try stdlib wave (only supports WAV/PCM)
    try:
        pcm_bytes, sr = _read_wave_bytes_wavmodule(bio)
        logger.debug("Decoded audio via wave module at %d Hz", sr)
        return pcm_bytes, int(sr)
    except Exception as e:
        logger.debug("wave fallback: %s", e)

    # Fallback: use soundfile for broader support and conversions
    return _read_audio_bytes_with_soundfile(bio)


def recognize_vosk(audio_bytes: bytes, language: str = "en-US") -> Dict[str, Any]:
    """
    Recognize speech using Vosk.
    Returns: { transcript: str, confidence: Optional[float], engine: 'vosk', raw: dict }
    """
    if not _vosk_available:
        raise GenericAppError("Vosk engine is not available. Please install the 'vosk' package.")

    pcm, sr = _ensure_pcm16_mono(audio_bytes)

    # Cache models by language string (can be a model path or identifier)
    model_key = language
    model = _VOSK_MODELS.get(model_key)
    if model is None:
        with _VOSK_MODELS_LOCK:
            model = _VOSK_MODELS.get(model_key)
            if model is None:
                try:
                    # Allow language to be a path or short name; caller may pass a real model path.
                    model = _vosk.Model(model_key)
                    _VOSK_MODELS[model_key] = model
                    logger.debug("Loaded Vosk model for key=%s", model_key)
                except Exception as e:
                    logger.exception("Failed to load Vosk model for key=%s", model_key)
                    raise GenericAppError(
                        f"Failed to load Vosk model for '{model_key}': {e}"
                    )

    try:
        recognizer = _vosk.KaldiRecognizer(model, sr)
    except Exception as e:
        logger.exception("Failed to create Vosk KaldiRecognizer: %s", e)
        raise GenericAppError("Failed to initialize Vosk recognizer: %s" % e)

    try:
        # Feed raw PCM16 bytes. KaldiRecognizer expects 16-bit little-endian PCM.
        recognizer.AcceptWaveform(pcm)
        # prefer FinalResult to include any final scored words
        raw_result = recognizer.FinalResult()
        parsed = json.loads(raw_result) if isinstance(raw_result, str) else raw_result
        transcript = parsed.get("text", "") if isinstance(parsed, dict) else ""
        confidence = None
        # If result contains word-level confidences, compute an average
        if isinstance(parsed, dict) and "result" in parsed and isinstance(parsed["result"], list):
            confs = [r.get("conf") for r in parsed["result"] if isinstance(r.get("conf"), (int, float))]
            if confs:
                confidence = float(sum(confs) / len(confs))
        return {
            "transcript": transcript,
            "confidence": confidence,
            "engine": "vosk",
            "raw": parsed,
        }
    except Exception as e:
        logger.exception("Vosk recognition failed: %s", e)
        raise GenericAppError(f"Vosk recognition failed: {e}")


def recognize_pocketsphinx(audio_bytes: bytes, language: str = "en-US") -> Dict[str, Any]:
    """
    Recognize speech using PocketSphinx.
    Returns: { transcript: str, confidence: Optional[float], engine: 'pocketsphinx', raw: dict }

    Notes:
    - Pocketsphinx uses local acoustic/language models. This function uses the default decoder
      configuration; callers may extend it to provide specific model paths via the 'language' argument.
    - Decoder instances are cached and protected by per-decoder locks to avoid expensive reinitialization.
    """
    if not _pocketsphinx_available:
        raise GenericAppError("PocketSphinx engine is not available. Please install the 'pocketsphinx' package.")

    pcm, sr = _ensure_pcm16_mono(audio_bytes)

    decoder_key = language

    dec_lock: threading.Lock
    decoder: Any

    entry = _POCKETSPHINX_DECODERS.get(decoder_key)
    if entry is None:
        with _POCKETSPHINX_LOCK:
            entry = _POCKETSPHINX_DECODERS.get(decoder_key)
            if entry is None:
                try:
                    config = _pocketsphinx.Decoder.default_config()
                    # Users can pass a language string that maps to specific model dirs in future.
                    decoder = _pocketsphinx.Decoder(config)
                    dec_lock = threading.Lock()
                    _POCKETSPHINX_DECODERS[decoder_key] = (decoder, dec_lock)
                    logger.debug("Created new PocketSphinx decoder for key=%s", decoder_key)
                except Exception as e:
                    logger.exception("Failed to initialize PocketSphinx Decoder: %s", e)
                    raise GenericAppError(f"Failed to initialize PocketSphinx: {e}")
            else:
                decoder, dec_lock = entry
    else:
        decoder, dec_lock = entry

    # Ensure decoder usage is thread-safe
    with dec_lock:
        try:
            decoder.start_utt()
            # pocketsphinx expects 16-bit PCM raw data
            decoder.process_raw(pcm, no_search=False, full_utt=True)
            decoder.end_utt()
            hyp = decoder.hyp()
            transcript = hyp.hypstr if hyp is not None else ""
            # pocketsphinx does not provide a straightforward confidence; set None
            return {
                "transcript": transcript,
                "confidence": None,
                "engine": "pocketsphinx",
                "raw": {"hypothesis": hyp.__dict__ if hyp is not None else None},
            }
        except Exception as e:
            logger.exception("PocketSphinx recognition failed: %s", e)
            raise GenericAppError(f"PocketSphinx recognition failed: {e}")


def recognize_speech_recognition(audio_bytes: bytes, language: str = "en-US") -> Dict[str, Any]:
    """
    Recognize speech using the SpeechRecognition library's default remote recognizer (Google Web Speech).
    Returns: { transcript: str, confidence: Optional[float], engine: 'speech_recognition', raw: Any }

    Notes:
    - This function uses the online Google recognizer available via speech_recognition. For private/offline
      use, prefer recognize_vosk or recognize_pocketsphinx.
    - The SpeechRecognition API does not expose word-level confidences for the Google recognizer; confidence will be None.
    """
    if not _sr_available:
        raise GenericAppError("speech_recognition library is not installed. Please install 'SpeechRecognition'.")

    pcm, sr = _ensure_pcm16_mono(audio_bytes)

    try:
        audio_data = _speech_recognition.AudioData(pcm, sr, 2)  # 2 bytes/sample for 16-bit
        recognizer = _speech_recognition.Recognizer()
        # Use Google's free recognizer; RequestError / UnknownValueError handled below
        transcript = recognizer.recognize_google(audio_data, language=language)
        return {
            "transcript": transcript or "",
            "confidence": None,
            "engine": "speech_recognition",
            "raw": None,
        }
    except _speech_recognition.UnknownValueError:
        # No speech recognized
        return {"transcript": "", "confidence": None, "engine": "speech_recognition", "raw": None}
    except _speech_recognition.RequestError as e:
        logger.exception("SpeechRecognition RequestError: %s", e)
        raise GenericAppError(f"SpeechRecognition request failed: {e}")
    except Exception as e:
        logger.exception("SpeechRecognition failed: %s", e)
        raise GenericAppError(f"SpeechRecognition failed: {e}")