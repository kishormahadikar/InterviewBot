class SpeechManager {
  constructor(options = {}) {
    // Options and callbacks
    this.onTranscriptUpdate = options.onTranscriptUpdate || function () {};
    this.onFinalTranscript = options.onFinalTranscript || function () {};
    this.onModeChange = options.onModeChange || function () {};
    this.onError = options.onError || function () {};
    this.sessionId = options.sessionId || null;
    this.enableBackend = options.enableBackend !== undefined ? !!options.enableBackend : true;
    this.backendUrlTemplate = options.backendUrlTemplate || '/ws/audio/{session_id}';
    this.continuous = options.continuous !== undefined ? !!options.continuous : false;
    this.interimResults = options.interimResults !== undefined ? !!options.interimResults : true;
    this.fallbackThreshold = options.fallbackThreshold || 3;
    this.speechSynthesisVoiceName = options.speechSynthesisVoiceName || null;
    this.backendResponseTimeout = options.backendResponseTimeout || 15000; // ms

    // Internal state
    this.supportsRecognition = !!(window.SpeechRecognition || window.webkitSpeechRecognition);
    this.RecognitionConstructor = window.SpeechRecognition || window.webkitSpeechRecognition || null;
    this.supportsSynthesis = !!window.speechSynthesis;
    this.modeFailures = { browser: 0, backend: 0, text: 0 };
    this.currentMode = this._determineDefaultMode();
    this.isListening = false;

    // Browser mode handle
    this.recognition = null;

    // Backend mode handles
    this.mediaStream = null;
    this.audioContext = null;
    this.scriptNode = null;
    this.mediaSource = null;
    this.recordingBuffers = [];
    this.recordingLength = 0;
    this.chunksPerChannel = []; // per channel buffers
    this.sampleRate = 16000; // default, will use AudioContext.sampleRate if available
    this.websocket = null;
    this._backendResolve = null;
    this._backendReject = null;
    this._backendTimeoutId = null;

    // bind methods
    this.startListening = this.startListening.bind(this);
    this.stopListening = this.stopListening.bind(this);
    this.speak = this.speak.bind(this);
    this.switchMode = this.switchMode.bind(this);
    this.getMode = this.getMode.bind(this);
    this._onModeFailure = this._onModeFailure.bind(this);
    this.destroy = this.destroy.bind(this);
  }

  _determineDefaultMode() {
    if (this.supportsRecognition) return 'browser';
    if (this.enableBackend) return 'backend';
    return 'text';
  }

  getMode() {
    return this.currentMode;
  }

  switchMode(mode) {
    if (!['browser', 'backend', 'text'].includes(mode)) {
      this._reportError('invalid_mode', `Invalid mode requested: ${mode}`);
      return;
    }
    if (mode === 'browser' && !this.supportsRecognition) {
      this._reportError('unsupported', 'Browser speech recognition not available');
      return;
    }
    if (mode === 'backend' && !this.enableBackend) {
      this._reportError('unsupported', 'Backend mode disabled');
      return;
    }
    if (this.currentMode !== mode) {
      this._stopInternal(); // stop any ongoing recording/recognition
      this.currentMode = mode;
      this.onModeChange(mode);
    }
  }

  startListening() {
    if (this.isListening) {
      this._reportError('already_listening', 'Already listening');
      return;
    }
    if (this.currentMode === 'browser') {
      this._startBrowserRecognition();
    } else if (this.currentMode === 'backend') {
      this._startBackendCapture();
    } else {
      // text mode: nothing to do
      this._reportError('text_mode', 'Text mode does not support listening; host should provide typed input');
    }
  }

  stopListening() {
    if (!this.isListening) {
      this._reportError('not_listening', 'Not currently listening');
      return;
    }
    if (this.currentMode === 'browser') {
      this._stopBrowserRecognition();
    } else if (this.currentMode === 'backend') {
      this._stopBackendCaptureAndSend();
    } else {
      // nothing
      this.isListening = false;
    }
  }

  speak(text) {
    if (!this.supportsSynthesis) {
      this._reportError('synthesis_unsupported', 'SpeechSynthesis not supported in this browser');
      return;
    }
    try {
      const utter = new SpeechSynthesisUtterance(text);
      if (this.speechSynthesisVoiceName) {
        const voices = window.speechSynthesis.getVoices();
        const match = voices.find(v => v.name === this.speechSynthesisVoiceName);
        if (match) utter.voice = match;
      }
      window.speechSynthesis.cancel(); // stop any ongoing
      window.speechSynthesis.speak(utter);
    } catch (err) {
      this._reportError('synthesis_error', err && err.message ? err.message : String(err));
    }
  }

  // ---------- Browser recognition ----------
  _startBrowserRecognition() {
    if (!this.RecognitionConstructor) {
      this._reportError('no_recognition', 'SpeechRecognition is not available');
      this._onModeFailure('browser');
      return;
    }

    try {
      this.recognition = new this.RecognitionConstructor();
      this.recognition.continuous = !!this.continuous;
      this.recognition.interimResults = !!this.interimResults;
      this.recognition.lang = this.recognition.lang || 'en-US';

      this.recognition.onresult = (event) => {
        let interim = '';
        let finalTranscript = '';
        for (let i = event.resultIndex; i < event.results.length; ++i) {
          const res = event.results[i];
          const text = res[0] && res[0].transcript ? res[0].transcript.trim() : '';
          if (res.isFinal) {
            finalTranscript += (finalTranscript ? ' ' : '') + text;
          } else {
            interim += (interim ? ' ' : '') + text;
          }
        }
        if (interim) {
          try { this.onTranscriptUpdate(interim, false); } catch (e) {}
        }
        if (finalTranscript) {
          try { this.onTranscriptUpdate(finalTranscript, true); } catch (e) {}
          try { this.onFinalTranscript(finalTranscript); } catch (e) {}
        }
      };

      this.recognition.onerror = (ev) => {
        const err = ev && ev.error ? ev.error : 'unknown';
        const msg = ev && ev.message ? ev.message : 'Speech recognition error: ' + err;
        this._reportError('recog_error', msg);
        this._onModeFailure('browser');
      };

      this.recognition.onend = () => {
        // if we intentionally stopped, do nothing
        if (!this.isListening) return;
        // If continuous is desired, restart recognition automatically
        if (this.continuous) {
          try {
            this.recognition.start();
          } catch (e) {
            // may throw if permission revoked
            this._reportError('recog_error', e && e.message ? e.message : String(e));
            this._onModeFailure('browser');
          }
        } else {
          // not continuous: treat as ended normally -> stop listening
          this.isListening = false;
          // reset failures since recognition worked
          this.modeFailures.browser = 0;
        }
      };

      this.recognition.onstart = () => {
        this.isListening = true;
      };

      this.recognition.start();
    } catch (err) {
      this._reportError('recog_start_error', err && err.message ? err.message : String(err));
      this._onModeFailure('browser');
    }
  }

  _stopBrowserRecognition() {
    if (this.recognition) {
      try {
        this.recognition.onresult = null;
        this.recognition.onend = null;
        this.recognition.onerror = null;
        this.recognition.onstart = null;
        this.recognition.stop();
      } catch (e) {
        // ignore
      }
      this.recognition = null;
    }
    this.isListening = false;
  }

  // ---------- Backend capture ----------
  _startBackendCapture() {
    // initialize recording state
    this.recordingBuffers = [];
    this.recordingLength = 0;
    this.chunksPerChannel = [];
    this.mediaStream = null;
    this.audioContext = null;

    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      this._reportError('no_mic', 'getUserMedia is not available');
      this._onModeFailure('backend');
      return;
    }

    navigator.mediaDevices.getUserMedia({ audio: true })
      .then((stream) => {
        this.mediaStream = stream;
        try {
          this.audioContext = new (window.AudioContext || window.webkitAudioContext)();
          this.sampleRate = this.audioContext.sampleRate || 16000;
          this.mediaSource = this.audioContext.createMediaStreamSource(stream);
          // buffer size 4096 typical
          const bufferSize = 4096;
          const numChannels = Math.min(2, this.mediaSource.channelCount || 1);
          this.chunksPerChannel = Array.from({ length: numChannels }, () => []);
          this.scriptNode = this.audioContext.createScriptProcessor(bufferSize, numChannels, numChannels);
          this.scriptNode.onaudioprocess = (audioProcessingEvent) => {
            if (!this.isListening) return;
            const inputBuffer = audioProcessingEvent.inputBuffer;
            for (let ch = 0; ch < numChannels; ch++) {
              const inputData = inputBuffer.getChannelData(ch);
              // copy the Float32 data
              this.chunksPerChannel[ch].push(new Float32Array(inputData));
            }
            this.recordingLength += inputBuffer.length;
          };
          this.mediaSource.connect(this.scriptNode);
          this.scriptNode.connect(this.audioContext.destination); // required in some browsers
          this.isListening = true;
        } catch (err) {
          this._reportError('audio_context_error', err && err.message ? err.message : String(err));
          this._cleanupBackendStream();
          this._onModeFailure('backend');
        }
      })
      .catch((err) => {
        this._reportError('mic_permission_denied', err && err.message ? err.message : String(err));
        this._onModeFailure('backend');
      });
  }

  _stopBackendCaptureAndSend() {
    // finalize recording buffers into single Float32Array per channel
    const numChannels = this.chunksPerChannel.length || 1;
    const recordedLength = this.recordingLength || 0;
    if (recordedLength === 0) {
      // nothing recorded; cleanup and report
      this._cleanupBackendStream();
      this._reportError('no_audio', 'No audio was captured');
      this._onModeFailure('backend');
      return;
    }

    try {
      const interleavedBuffer = this._mergeAndInterleave(this.chunksPerChannel, recordedLength);
      const wavArrayBuffer = this._encodeWAV(interleavedBuffer, this.sampleRate, numChannels);
      // send via websocket
      this._cleanupBackendStream(); // stop media capture now
      this._sendAudioToBackend(wavArrayBuffer);
    } catch (err) {
      this._reportError('encoding_error', err && err.message ? err.message : String(err));
      this._cleanupBackendStream();
      this._onModeFailure('backend');
    } finally {
      this.isListening = false;
    }
  }

  _mergeAndInterleave(chunksPerChannel, recordedLength) {
    const numChannels = chunksPerChannel.length;
    const result = new Float32Array(recordedLength * numChannels);
    // merge per channel then interleave
    const channelsData = [];
    for (let ch = 0; ch < numChannels; ch++) {
      const channelBuffers = chunksPerChannel[ch];
      const channelData = new Float32Array(recordedLength);
      let offset = 0;
      for (let i = 0; i < channelBuffers.length; i++) {
        channelData.set(channelBuffers[i], offset);
        offset += channelBuffers[i].length;
      }
      channelsData.push(channelData);
    }
    // interleave
    let idx = 0;
    for (let i = 0; i < recordedLength; i++) {
      for (let ch = 0; ch < numChannels; ch++) {
        result[idx++] = channelsData[ch][i];
      }
    }
    return result;
  }

  _encodeWAV(interleaved, sampleRate, numChannels) {
    // 16-bit PCM WAV header
    const bytesPerSample = 2;
    const blockAlign = numChannels * bytesPerSample;
    const buffer = new ArrayBuffer(44 + interleaved.length * bytesPerSample);
    const view = new DataView(buffer);
    /* RIFF identifier */
    this._writeString(view, 0, 'RIFF');
    /* file length */
    view.setUint32(4, 36 + interleaved.length * bytesPerSample, true);
    /* RIFF type */
    this._writeString(view, 8, 'WAVE');
    /* format chunk identifier */
    this._writeString(view, 12, 'fmt ');
    /* format chunk length */
    view.setUint32(16, 16, true);
    /* sample format (raw) */
    view.setUint16(20, 1, true);
    /* channel count */
    view.setUint16(22, numChannels, true);
    /* sample rate */
    view.setUint32(24, sampleRate, true);
    /* byte rate (sample rate * block align) */
    view.setUint32(28, sampleRate * blockAlign, true);
    /* block align (channel count * bytes per sample) */
    view.setUint16(32, blockAlign, true);
    /* bits per sample */
    view.setUint16(34, bytesPerSample * 8, true);
    /* data chunk identifier */
    this._writeString(view, 36, 'data');
    /* data chunk length */
    view.setUint32(40, interleaved.length * bytesPerSample, true);

    // write PCM samples
    let offset = 44;
    for (let i = 0; i < interleaved.length; i++, offset += 2) {
      const s = Math.max(-1, Math.min(1, interleaved[i]));
      view.setInt16(offset, s < 0 ? s * 0x8000 : s * 0x7fff, true);
    }
    return buffer;
  }

  _writeString(view, offset, string) {
    for (let i = 0; i < string.length; i++) {
      view.setUint8(offset + i, string.charCodeAt(i));
    }
  }

  _sendAudioToBackend(arrayBuffer) {
    // prepare websocket url
    let url = this.backendUrlTemplate;
    if (this.sessionId) {
      url = url.replace('{session_id}', encodeURIComponent(this.sessionId));
    } else {
      // if no session id provided, remove placeholder or append default
      url = url.replace('{session_id}', '');
    }
    // if protocol relative, use ws or wss depending on current location
    if (url.startsWith('/')) {
      const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
      url = protocol + '//' + window.location.host + url;
    }

    try {
      this.websocket = new WebSocket(url);
      this.websocket.binaryType = 'arraybuffer';
      this.websocket.onopen = () => {
        try {
          // Send binary audio payload
          this.websocket.send(arrayBuffer);
          // Immediately signal end of utterance so server triggers recognition.
          // Sending a JSON control message after the binary chunk matches the server's expected protocol.
          try {
            this.websocket.send(JSON.stringify({ type: 'end_utterance', language: language || 'en-US' }));
          } catch (e) {
            // non-fatal if the control message cannot be sent
            this._reportError('ws_control_send_failed', 'Failed to send end_utterance control: ' + String(e));
          }
        } catch (err) {
          this._reportError('ws_send_error', err && err.message ? err.message : String(err));
          this._onModeFailure('backend');
          this._cleanupWebsocket();
        }
      };

      this.websocket.onmessage = (ev) => {
        // Expect JSON transcript response
        try {
          const data = typeof ev.data === 'string' ? JSON.parse(ev.data) : null;
          if (data && data.transcript) {
            const isFinal = data.final === undefined ? true : !!data.final;
            try { this.onTranscriptUpdate(data.transcript, isFinal); } catch (e) {}
            if (isFinal) {
              try { this.onFinalTranscript(data.transcript); } catch (e) {}
            }
            // success: reset failures
            this.modeFailures.backend = 0;
          } else {
            // unknown payload
            // still treat as success? we call error
            this._reportError('ws_unexpected_payload', 'Unexpected payload from backend websocket');
            this._onModeFailure('backend');
          }
        } catch (err) {
          this._reportError('ws_parse_error', err && err.message ? err.message : String(err));
          this._onModeFailure('backend');
        } finally {
          this._cleanupWebsocket();
        }
      };

      this.websocket.onerror = (ev) => {
        this._reportError('ws_error', 'WebSocket error');
        this._onModeFailure('backend');
        this._cleanupWebsocket();
      };

      this.websocket.onclose = () => {
        this._cleanupWebsocket();
      };

      // setup timeout for response
      this._backendTimeoutId = setTimeout(() => {
        this._reportError('backend_timeout', 'No response from backend within timeout');
        this._onModeFailure('backend');
        this._cleanupWebsocket();
      }, this.backendResponseTimeout);
    } catch (err) {
      this._reportError('ws_init_error', err && err.message ? err.message : String(err));
      this._onModeFailure('backend');
      this._cleanupWebsocket();
    }
  }

  _cleanupWebsocket() {
    if (this._backendTimeoutId) {
      clearTimeout(this._backendTimeoutId);
      this._backendTimeoutId = null;
    }
    if (this.websocket) {
      try {
        this.websocket.onopen = null;
        this.websocket.onmessage = null;
        this.websocket.onerror = null;
        this.websocket.onclose = null;
        if (this.websocket.readyState === WebSocket.OPEN || this.websocket.readyState === WebSocket.CONNECTING) {
          try { this.websocket.close(); } catch (e) {}
        }
      } catch (e) {}
      this.websocket = null;
    }
  }

  _cleanupBackendStream() {
    try {
      if (this.scriptNode) {
        try {
          this.scriptNode.disconnect();
        } catch (e) {}
        this.scriptNode.onaudioprocess = null;
        this.scriptNode = null;
      }
      if (this.mediaSource) {
        try { this.mediaSource.disconnect(); } catch (e) {}
        this.mediaSource = null;
      }
      if (this.mediaStream) {
        try {
          this.mediaStream.getTracks().forEach(t => t.stop());
        } catch (e) {}
        this.mediaStream = null;
      }
      if (this.audioContext) {
        try {
          // close audio context if supported
          if (typeof this.audioContext.close === 'function') {
            this.audioContext.close();
          }
        } catch (e) {}
        this.audioContext = null;
      }
    } catch (e) {
      // ignore cleanup errors
    } finally {
      this.isListening = false;
      this.chunksPerChannel = [];
      this.recordingLength = 0;
    }
  }

  // ---------- Failure handling and fallback ----------
  _onModeFailure(failedMode) {
    if (!['browser', 'backend', 'text'].includes(failedMode)) return;
    this.modeFailures[failedMode] = (this.modeFailures[failedMode] || 0) + 1;
    if (this.modeFailures[failedMode] >= this.fallbackThreshold) {
      // automatically switch to a safer mode
      let newMode = 'text';
      if (failedMode === 'browser') {
        newMode = this.enableBackend ? 'backend' : 'text';
      } else if (failedMode === 'backend') {
        newMode = 'text';
      } else {
        newMode = 'text';
      }
      if (newMode !== this.currentMode) {
        this._stopInternal();
        this.currentMode = newMode;
        try { this.onModeChange(newMode); } catch (e) {}
      }
    }
  }

  _reportError(code, message) {
    try {
      this.onError(code, message);
    } catch (e) {}
  }

  _stopInternal() {
    // stop recognition, backend, websocket, etc.
    if (this.recognition) {
      try {
        this.recognition.onresult = null;
        this.recognition.onend = null;
        this.recognition.onerror = null;
        this.recognition.onstart = null;
        this.recognition.abort && this.recognition.abort();
        try { this.recognition.stop(); } catch (e) {}
      } catch (e) {}
      this.recognition = null;
    }
    this._cleanupBackendStream();
    this._cleanupWebsocket();
    this.isListening = false;
  }

  destroy() {
    this._stopInternal();
    // clear callbacks to avoid leaks
    this.onTranscriptUpdate = function () {};
    this.onFinalTranscript = function () {};
    this.onModeChange = function () {};
    this.onError = function () {};
  }
}

// Expose a default global instance so the app can wire callbacks and control listening.
// The app will overwrite the onTranscriptUpdate/onFinalTranscript callbacks as needed.
try {
  if (typeof window !== 'undefined' && typeof window.SpeechManager === 'undefined') {
    window.SpeechManager = new SpeechManager();
  }
} catch (e) {
  // ignore if running in non-browser environment
}
