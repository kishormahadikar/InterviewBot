#!/usr/bin/env python3
"""
CLI script to test local Python speech environment.

Features:
1) Check importability of pyaudio, speech_recognition, vosk, pocketsphinx and print a summary table.
2) Attempt to list microphone devices using PyAudio and print the count; warn if none.
3) Optionally run a short recording test (default 3s) using PyAudio and pass to SpeechRecognition
   recognizer (Google by default, fallback to pocketsphinx if available) and print the result.
4) Print actionable hints for common failures.

Safe to run multiple times.
"""

from __future__ import annotations

import argparse
import sys
import time
import platform
import traceback
from typing import Dict, Optional, Tuple

# Lazy import helpers
_import_results: Dict[str, Tuple[bool, Optional[str]]] = {}


def try_import(name: str):
    """Try importing a module by name, return (ok, error_message_or_none)."""
    try:
        module = __import__(name)
        _import_results[name] = (True, None)
        return module
    except Exception as e:
        _import_results[name] = (False, f"{type(e).__name__}: {e}")
        return None


# Try imports (do not raise)
pyaudio = try_import("pyaudio")
sr = try_import("speech_recognition")
vosk = try_import("vosk")
pocketsphinx = try_import("pocketsphinx")


def print_environment_info():
    print("Environment:")
    print(f"  Python: {platform.python_implementation()} {platform.python_version()}")
    print(f"  Platform: {platform.system()} {platform.release()} ({platform.machine()})")
    print()


def print_import_summary():
    print("Module import check:")
    names = [("pyaudio", "pyaudio"), ("SpeechRecognition", "speech_recognition"), ("vosk", "vosk"), ("pocketsphinx", "pocketsphinx")]
    # header
    print(f"{'Module':20} {'Status':8}  {'Details'}")
    print(f"{'-'*20} {'-'*8}  {'-'*40}")
    for display, key in names:
        ok, details = _import_results.get(key, (False, "Not attempted"))
        status = "OK" if ok else "FAIL"
        detail_short = "" if ok else (details or "")
        if len(detail_short) > 60:
            detail_short = detail_short[:57] + "..."
        print(f"{display:20} {status:8}  {detail_short}")
    print()


def list_audio_devices() -> Tuple[int, Optional[str]]:
    """
    List input-capable audio devices using PyAudio.
    Returns (input_device_count, optional_error_message)
    """
    if not _import_results.get("pyaudio", (False,))[0]:
        return (0, "pyaudio not available")
    try:
        Pa = pyaudio
        p = Pa.PyAudio()
    except Exception as e:
        return (0, f"Failed to initialize PyAudio: {type(e).__name__}: {e}")
    try:
        device_count = p.get_device_count()
        input_devices = []
        for i in range(device_count):
            try:
                info = p.get_device_info_by_index(i)
            except Exception:
                continue
            # Some platforms return 'maxInputChannels' string in a weird way; ensure int
            max_input = info.get("maxInputChannels", 0)
            try:
                max_input = int(max_input)
            except Exception:
                try:
                    max_input = int(float(max_input))
                except Exception:
                    max_input = 0
            if max_input > 0:
                name = info.get("name", "<unnamed>")
                default_samplerate = info.get("defaultSampleRate", "unknown")
                input_devices.append((i, name, max_input, default_samplerate))
        print(f"PyAudio reports {len(input_devices)} input-capable device(s).")
        if len(input_devices) == 0:
            # Print summary of all devices briefly for debugging
            print("All devices (for debugging):")
            for i in range(device_count):
                try:
                    info = p.get_device_info_by_index(i)
                except Exception:
                    continue
                name = info.get("name", "<unnamed>")
                max_input = info.get("maxInputChannels", 0)
                max_output = info.get("maxOutputChannels", 0)
                default_samplerate = info.get("defaultSampleRate", "unknown")
                print(f"  #{i}: {name!r} in={max_input} out={max_output} sr={default_samplerate}")
        else:
            print("Input devices:")
            for i, name, max_input, srate in input_devices:
                print(f"  #{i}: {name!r}  channels={max_input}  defaultSampleRate={srate}")
        return (len(input_devices), None)
    except Exception as e:
        return (0, f"Error listing devices: {type(e).__name__}: {e}")
    finally:
        try:
            p.terminate()
        except Exception:
            pass


def record_and_recognize(duration: float = 3.0, device_index: Optional[int] = None) -> Tuple[bool, str]:
    """
    Record audio using PyAudio for `duration` seconds, feed it into SpeechRecognition recognizer,
    try Google (online) first, fallback to pocketsphinx if available.
    Returns (success, message_or_recognized_text)
    """
    if not _import_results.get("pyaudio", (False,))[0]:
        return False, "pyaudio not available; cannot record."
    if not _import_results.get("speech_recognition", (False,))[0]:
        return False, "speech_recognition not available; cannot run recognition."

    # local references
    Pa = pyaudio
    sr_mod = sr

    sample_rate = 16000
    channels = 1
    sample_width = 2  # bytes for paInt16
    frames_per_buffer = 1024

    try:
        p = Pa.PyAudio()
    except Exception as e:
        return False, f"Failed to initialize PyAudio: {type(e).__name__}: {e}"

    try:
        # Choose device index if provided; otherwise let PyAudio pick default
        if device_index is not None:
            stream = p.open(format=Pa.paInt16, channels=channels, rate=sample_rate,
                            input=True, frames_per_buffer=frames_per_buffer,
                            input_device_index=device_index)
        else:
            stream = p.open(format=Pa.paInt16, channels=channels, rate=sample_rate,
                            input=True, frames_per_buffer=frames_per_buffer)
    except Exception as e:
        # Common errors: OSError due to no device or permission denied
        try:
            p.terminate()
        except Exception:
            pass
        return False, f"Could not open audio input stream: {type(e).__name__}: {e}"

    try:
        print(f"Recording {duration:.1f}s of audio (sample_rate={sample_rate}, channels={channels})...")
        frames = []
        # read loop
        num_chunks = int(max(1, (duration * sample_rate) // frames_per_buffer))
        start = time.time()
        elapsed = 0.0
        # We'll read until we've accumulated at least duration seconds to be resilient to buffer rounding.
        while elapsed < duration:
            try:
                data = stream.read(frames_per_buffer, exception_on_overflow=False)
            except Exception as e:
                # On some platforms read may fail; try to continue or abort
                return False, f"Error while recording audio: {type(e).__name__}: {e}"
            frames.append(data)
            elapsed = time.time() - start
        print("Recording complete.")
    finally:
        try:
            stream.stop_stream()
            stream.close()
        except Exception:
            pass
        try:
            p.terminate()
        except Exception:
            pass

    raw_data = b"".join(frames)
    audio_data = None
    try:
        audio_data = sr_mod.AudioData(raw_data, sample_rate, sample_width)
    except Exception as e:
        return False, f"Failed to construct AudioData for recognition: {type(e).__name__}: {e}"

    recognizer = sr_mod.Recognizer()
    # Try Google Web Speech API first (may require internet), then fallback to Sphinx if available.
    # handle exceptions gracefully
    print("Running recognition (trying Google Web Speech API)...")
    try:
        text = recognizer.recognize_google(audio_data)
        return True, f"Google recognition success: {text}"
    except Exception as e_google:
        # Distinguish network/request errors vs unknown value
        google_exc = e_google
        google_msg = f"{type(e_google).__name__}: {e_google}"
        print(f"  Google recognition failed: {google_msg}")
        # Attempt pocketsphinx fallback if available
        if _import_results.get("pocketsphinx", (False,))[0]:
            print("  Trying pocketsphinx (offline) fallback...")
            try:
                text = recognizer.recognize_sphinx(audio_data)
                return True, f"Pocketsphinx recognition success: {text}"
            except Exception as e_sphinx:
                sphinx_msg = f"{type(e_sphinx).__name__}: {e_sphinx}"
                return False, f"Both Google and Pocketsphinx recognition failed.\nGoogle: {google_msg}\nPocketsphinx: {sphinx_msg}"
        else:
            return False, f"Google recognition failed ({google_msg}) and pocketsphinx not available for offline fallback."


def print_hints():
    print()
    print("Hints and next steps (common issues):")
    print("- If pyaudio import failed:")
    print("    * On Linux/macOS you may need to install PortAudio system libraries before installing pyaudio.")
    print("      Example (Debian/Ubuntu): sudo apt-get install portaudio19-dev libasound-dev")
    print("      Then reinstall pyaudio: pip install pyaudio")
    print("      On macOS you can use Homebrew: brew install portaudio")
    print("      Alternatively, on many systems you can install prebuilt wheels: pip install pipwin (Windows) then pipwin install pyaudio")
    print()
    print("- If SpeechRecognition import failed: pip install SpeechRecognition")
    print("- If vosk/pocketsphinx import failed: pip install vosk pocketsphinx (note: pocketsphinx has native dependencies)")
    print()
    print("- If no audio input devices are listed:")
    print("    * Ensure a microphone or an audio input device is connected and recognized by the OS.")
    print("    * On Linux, check ALSA/ PulseAudio / PipeWire configuration; try `arecord -l` or `pactl list sources`.")
    print("    * On Windows, check Sound settings -> Input devices.")
    print()
    print("- If opening the audio stream fails with permission errors (macOS):")
    print("    * macOS requires microphone permission per-application. Grant permission in System Preferences -> Security & Privacy -> Microphone.")
    print("    * If running from terminal, grant the terminal app microphone access.")
    print()
    print("- If recognition fails with network errors for Google:")
    print("    * The Google Web Speech API used here requires internet access; for offline recognition install pocketsphinx or use Vosk.")
    print("    * Vosk is another offline recognizer (pip install vosk) but requires downloading a language model.")
    print()
    print("- If you need to debug further:")
    print("    * Run this script with --record to test recording, and with --duration to change recording length.")
    print("    * Check Python exceptions in this output for clues.")
    print()


def main(argv=None):
    parser = argparse.ArgumentParser(description="Local Python speech environment tester.")
    parser.add_argument("--record", "-r", action="store_true", help="Run a short recording and recognition test (optional).")
    parser.add_argument("--duration", "-d", type=float, default=3.0, help="Recording duration in seconds (default 3.0).")
    parser.add_argument("--device", "-i", type=int, default=None, help="Input device index to use for recording (optional).")
    args = parser.parse_args(argv)

    print_environment_info()
    print_import_summary()
    count, err = list_audio_devices()
    if err:
        print(f"Device listing note: {err}")
    if count == 0:
        print("WARNING: No input-capable audio devices detected.")
        print("  You will not be able to record audio until an input device is available or configured.")
        print()

    if args.record:
        print("=" * 60)
        print(f"Recording test: duration={args.duration}s, device_index={args.device}")
        print("Note: This test will record a short snippet of audio and attempt recognition.")
        print("If you do not want this, re-run without --record.")
        print()
        success, message = record_and_recognize(duration=args.duration, device_index=args.device)
        if success:
            print("Recognition result:")
            # Print message possibly long; keep safe newline handling
            for line in str(message).splitlines():
                print("  " + line)
        else:
            print("Recording/Recognition failed:")
            for line in str(message).splitlines():
                print("  " + line)
        print("=" * 60)
    else:
        print("Recording test skipped. Run with --record to perform a short capture + recognition test.")
        print()

    print_hints()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nInterrupted by user. Exiting.")
        sys.exit(1)
    except Exception:
        print("An unexpected error occurred:")
        traceback.print_exc()
        sys.exit(2)