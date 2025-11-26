(() => {
  // Main frontend logic for interview page
  // Assumes presence of enhanced_speech.js exposing a global SpeechManager with:
  // - properties or methods: onTranscriptUpdate, onFinalTranscript, onModeChange, onError OR set callbacks directly
  // - speak(text)
  // - mode or getMode()
  // This script wires up UI elements expected by id:
  // question, transcript, inputAnswer, sendButton, speechMode, connectionStatus, diagnostics, localVideo
  // If any element missing, script will fail gracefully in console and continue.

  // Config
  const VIDEO_SEND_INTERVAL_MS = 1000; // capture a frame per second
  const VIDEO_JPEG_QUALITY = 0.7;
  const INTERVIEW_WS_PATH = '/ws/interview/';
  const VIDEO_WS_PATH = '/ws/video/';
  const MAX_RECONNECT_DELAY = 30000; // 30s

  // UI elements
  let elQuestion, elTranscript, elInput, elSend, elStartInterview, elSpeechMode, elConnectionStatus, elDiagnostics, elLocalVideo, elVoiceToggle, elLiveTranscript, elMicButton, elMicStatus;

  // State
  let sessionId = null;
  let interviewWs = null;
  let interviewReconnectAttempts = 0;
  let interviewReconnectTimer = null;

  let videoWs = null;
  let videoReconnectAttempts = 0;
  let videoReconnectTimer = null;

  let localStream = null;
  let videoCaptureTimer = null;
  let captureCanvas = null;
  let captureCtx = null;

  // Utilities
  function qs(name) {
    return new URLSearchParams(window.location.search).get(name);
  }

  function log(...args) {
    console.log('[interview]', ...args);
  }

  function setConnectionStatus(text, className) {
    if (elConnectionStatus) {
      elConnectionStatus.textContent = text;
      elConnectionStatus.className = className || '';
    }
  }

  function appendTranscript(text, type = 'info') {
    if (!elTranscript) return;
    const p = document.createElement('div');
    p.className = 'transcript-item ' + type;
    p.textContent = text;
    elTranscript.appendChild(p);
    // keep scroll at bottom
    elTranscript.scrollTop = elTranscript.scrollHeight;
  }

  function updateDiagnostics(diags) {
    if (!elDiagnostics) return;
    elDiagnostics.innerHTML = ''; // clear
    const ul = document.createElement('ul');
    for (const [k, v] of Object.entries(diags)) {
      const li = document.createElement('li');
      li.textContent = `${k}: ${v}`;
      ul.appendChild(li);
    }
    elDiagnostics.appendChild(ul);
  }

  // Session handling
  function requireSessionIdOrShowUpload() {
    sessionId = qs('session_id');
    if (!sessionId) {
      // Replace body with message and link back to upload
      document.body.innerHTML = '';
      const div = document.createElement('div');
      div.style.padding = '20px';
      div.style.fontFamily = 'sans-serif';
      const msg = document.createElement('p');
      msg.textContent = 'No session_id specified in the URL.';
      const a = document.createElement('a');
      a.href = 'upload.html';
      a.textContent = 'Go back to upload page';
      a.style.display = 'inline-block';
      a.style.marginTop = '10px';
      div.appendChild(msg);
      div.appendChild(a);
      document.body.appendChild(div);
      throw new Error('Missing session_id');
    }
  }

  // WebSocket helpers with reconnection
  function connectInterviewWebSocket() {
    if (!sessionId) return;
    const url = wsUrlFor(`${INTERVIEW_WS_PATH}${encodeURIComponent(sessionId)}`);
    log('Connecting interview WS to', url);
    interviewWs = new WebSocket(url);
    interviewWs.binaryType = 'arraybuffer';
    setConnectionStatus('Connecting...', 'connecting');

    interviewWs.addEventListener('open', () => {
      log('Interview WS open');
      interviewReconnectAttempts = 0;
      setConnectionStatus('Connected', 'connected');

      // Flush any queued messages first
      try {
        if (window._pendingInterviewQueue && Array.isArray(window._pendingInterviewQueue) && window._pendingInterviewQueue.length) {
          while (window._pendingInterviewQueue.length > 0) {
            const queued = window._pendingInterviewQueue.shift();
            try { interviewWs.send(JSON.stringify(queued)); } catch (e) { console.warn('Failed to flush queued interview message', e); }
          }
        }
      } catch (e) {
        console.warn('Error flushing interview queue', e);
      }

      // NOTE: Do NOT automatically start the interview on WS open.
      // A user must click the Start Interview button which sends {type: "start"}.
    });

    interviewWs.addEventListener('message', (evt) => {
      handleInterviewMessage(evt.data);
    });

    interviewWs.addEventListener('close', (evt) => {
      log('Interview WS closed', evt);
      setConnectionStatus('Disconnected', 'disconnected');
      scheduleReconnectInterview();
    });

    interviewWs.addEventListener('error', (err) => {
      console.error('Interview WS error', err);
      setConnectionStatus('Error', 'error');
      interviewWs.close();
    });
  }

  function scheduleReconnectInterview() {
    if (interviewReconnectTimer) return;
    interviewReconnectAttempts++;
    const delay = Math.min(1000 * Math.pow(2, interviewReconnectAttempts), MAX_RECONNECT_DELAY);
    log('Scheduling interview WS reconnect in', delay);
    interviewReconnectTimer = setTimeout(() => {
      interviewReconnectTimer = null;
      connectInterviewWebSocket();
    }, delay);
  }

  function safeSendInterview(obj) {
    try {
      if (interviewWs && interviewWs.readyState === WebSocket.OPEN) {
        interviewWs.send(JSON.stringify(obj));
        return true;
      } else {
        // Queue the message to send once WS connects
        window._pendingInterviewQueue = window._pendingInterviewQueue || [];
        window._pendingInterviewQueue.push(obj);
        // Attempt to establish connection if not already connecting/open
        if (!interviewWs || (interviewWs.readyState !== WebSocket.OPEN && interviewWs.readyState !== WebSocket.CONNECTING)) {
          try {
            connectInterviewWebSocket();
          } catch (e) {
            console.warn('Failed to (re)connect interview websocket', e);
          }
        }
        return true; // indicate queued
      }
    } catch (e) {
      console.error('Failed to send or queue interview ws message', e);
      return false;
    }
  }

  // Video websocket
  function connectVideoWebSocket() {
    if (!sessionId) return;
    const url = wsUrlFor(`${VIDEO_WS_PATH}${encodeURIComponent(sessionId)}`);
    log('Connecting video WS to', url);
    videoWs = new WebSocket(url);
    videoWs.binaryType = 'arraybuffer';
    videoWs.addEventListener('open', () => {
      log('Video WS open');
      videoReconnectAttempts = 0;
    });
    videoWs.addEventListener('message', (evt) => {
      // Typically server might respond with ack; we ignore or log
      // If server sends JSON, try parse
      try {
        const data = typeof evt.data === 'string' ? JSON.parse(evt.data) : null;
        if (data) log('Video WS message', data);
      } catch (_e) { /* ignore */ }
    });
    videoWs.addEventListener('close', () => {
      log('Video WS closed');
      scheduleReconnectVideo();
    });
    videoWs.addEventListener('error', (err) => {
      console.error('Video WS error', err);
      videoWs.close();
    });
  }

  function scheduleReconnectVideo() {
    if (videoReconnectTimer) return;
    videoReconnectAttempts++;
    const delay = Math.min(1000 * Math.pow(2, videoReconnectAttempts), MAX_RECONNECT_DELAY);
    log('Scheduling video WS reconnect in', delay);
    videoReconnectTimer = setTimeout(() => {
      videoReconnectTimer = null;
      connectVideoWebSocket();
    }, delay);
  }

  // Handle incoming interview messages
  function handleInterviewMessage(raw) {
    let msg = null;
    try {
      if (typeof raw === 'string') msg = JSON.parse(raw);
      else {
        // If binary, ignore for now
        log('Received binary message on interview WS');
        return;
      }
    } catch (e) {
      console.error('Failed to parse interview message', e);
      return;
    }
    if (!msg.type) {
      console.warn('Message missing type', msg);
      return;
    }
    log('Interview message', msg);
    switch (msg.type) {
      case 'question':
        {
          const q = msg.text || msg.content || '';
          const delay = typeof msg.delay_ms === 'number' ? Math.max(0, Number(msg.delay_ms)) : 0;

          // If a delay is specified, show a brief indicator then reveal question after delay.
          if (delay > 0) {
            try {
              if (elQuestion) elQuestion.textContent = 'Preparing next question...';
              appendTranscript(`Next question will appear in ${Math.round(delay/1000)}s`, 'status');
            } catch (e) {}
            // schedule reveal
            setTimeout(() => {
              try {
                const idx = msg.index || '';
                const total = msg.total || '';
                const qDisplay = (idx && total) ? `Question ${idx} of ${total}: ${q}` : q;
                if (elQuestion) elQuestion.textContent = qDisplay;
                appendTranscript('Question: ' + qDisplay, 'question');
                maybeSpeak(q);
                // enable mic UI so user can respond
                try { if (elMicButton) elMicButton.disabled = false; } catch (e) {}
              } catch (e) {
                console.error('Failed to display delayed question', e);
              }
            }, delay);
          } else {
            const idx = msg.index || '';
            const total = msg.total || '';
            const qDisplay = (idx && total) ? `Question ${idx} of ${total}: ${q}` : q;
            if (elQuestion) elQuestion.textContent = qDisplay;
            appendTranscript('Question: ' + qDisplay, 'question');
            maybeSpeak(q);
            try { if (elMicButton) elMicButton.disabled = false; } catch (e) {}
          }
        }
        break;
      case 'feedback':
        const analysis = msg.analysis || {};
        if (analysis && Object.keys(analysis).length > 0) {
          // Structured analysis from server
          const score = typeof analysis.score !== 'undefined' ? analysis.score : null;
          if (score !== null) {
            appendTranscript('Score: ' + score + '/10', 'feedback');
          }
          if (analysis.strengths && Array.isArray(analysis.strengths) && analysis.strengths.length) {
            appendTranscript('Strengths: ' + analysis.strengths.join('; '), 'feedback');
          } else if (analysis.strengths) {
            appendTranscript('Strengths: ' + String(analysis.strengths), 'feedback');
          }
          if (analysis.improvements && Array.isArray(analysis.improvements) && analysis.improvements.length) {
            appendTranscript('Improvements: ' + analysis.improvements.join('; '), 'feedback');
          } else if (analysis.improvements) {
            appendTranscript('Improvements: ' + String(analysis.improvements), 'feedback');
          }

          // Speak brief feedback if voice enabled
          const speakText = analysis.feedback || analysis.follow_up_question || msg.text || '';
          if (speakText) maybeSpeak(speakText);

          // If analysis provided a follow-up question, ask it immediately
          if (analysis.follow_up_question) {
            const fq = String(analysis.follow_up_question).trim();
            if (fq) {
              if (elQuestion) elQuestion.textContent = fq;
              appendTranscript('Follow-up: ' + fq, 'question');
              maybeSpeak(fq);
            }
          }
        } else {
          const fb = msg.text || msg.content || '';
          appendTranscript('Feedback: ' + fb, 'feedback');
          maybeSpeak(fb);
        }
        break;
      case 'status':
        appendTranscript('Status: ' + (msg.content || ''), 'status');
        break;
      case 'error':
        appendTranscript('Error: ' + (msg.content || ''), 'error');
        setConnectionStatus('Error: ' + (msg.content || ''), 'error');
        maybeSpeak('Error: ' + (msg.content || ''));
        break;
      default:
        appendTranscript('Message: ' + JSON.stringify(msg), 'info');
    }
  }

  // Utilities for TTS
  function isTtsAvailable() {
    return typeof window.speechSynthesis !== 'undefined' && typeof SpeechSynthesisUtterance !== 'undefined';
  }

  function maybeSpeak(text) {
    if (!text) return;
    if (!isTtsAvailable()) return;
    if (!elVoiceToggle) return;
    if (!elVoiceToggle.checked) return;

    // Init guards
    try {
      if (typeof window._tts_playing === 'undefined') window._tts_playing = false;
      if (typeof window._tts_was_listening === 'undefined') window._tts_was_listening = false;
      if (typeof window._last_spoken_text === 'undefined') window._last_spoken_text = "";
      if (typeof window._last_spoken_at === 'undefined') window._last_spoken_at = 0;
    } catch (e) {}

    // Avoid repeating identical text within 10s
    try {
      const now = Date.now();
      if (String(window._last_spoken_text) === String(text) && (now - (window._last_spoken_at || 0) < 10000)) {
        return;
      }
    } catch (e) {}

    try {
      const mgr = (typeof window !== 'undefined' && window.SpeechManager) ? window.SpeechManager : null;

      // Stop manager listening if active
      try {
        if (mgr && mgr.isListening) {
          try { mgr.stopListening(); } catch (e) {}
          window._tts_was_listening = true;
        } else {
          window._tts_was_listening = false;
        }
      } catch (e) {
        window._tts_was_listening = false;
      }

      try { if (elMicButton) elMicButton.disabled = true; } catch (e) {}

      const playUtterance = () => {
        window._tts_playing = true;
        const utter = new SpeechSynthesisUtterance(text);

        // Choose a valid voice if available
        try {
          const voices = window.speechSynthesis.getVoices() || [];
          if (voices.length > 0) {
            // prefer a default language match if possible
            const preferred = voices.find(v => v.lang && v.lang.startsWith('en')) || voices[0];
            if (preferred) utter.voice = preferred;
          }
        } catch (e) {}

        utter.onend = function () {
          try {
            window._tts_playing = false;
            window._last_spoken_text = text;
            window._last_spoken_at = Date.now();
            try { if (elMicButton) elMicButton.disabled = false; } catch (e) {}
            try {
              if (window._tts_was_listening && mgr && typeof mgr.startListening === 'function') {
                setTimeout(() => {
                  try { mgr.startListening(); } catch (e) { console.warn('Failed to restart listening after TTS', e); }
                }, 300);
              }
            } catch (e) {}
          } catch (e) {}
        };

        utter.onerror = function (ev) {
          console.warn('TTS error', ev);
          try { window._tts_playing = false; } catch (e) {}
          try { if (elMicButton) elMicButton.disabled = false; } catch (e) {}
        };

        try {
          if (window.speechSynthesis && window.speechSynthesis.speaking) {
            try { window.speechSynthesis.cancel(); } catch (e) {}
            setTimeout(() => {
              try { window.speechSynthesis.speak(utter); } catch (e) { console.warn('speak failed after cancel', e); }
            }, 120);
          } else {
            try { window.speechSynthesis.speak(utter); } catch (e) { console.warn('speak failed', e); }
          }
        } catch (e) {
          console.warn('TTS speak failed', e);
          try { window._tts_playing = false; } catch (e) {}
          try { if (elMicButton) elMicButton.disabled = false; } catch (e) {}
        }
      };

      playUtterance();
    } catch (e) {
      console.warn('TTS speak failed', e);
      try { window._tts_playing = false; } catch (e) {}
      try { if (elMicButton) elMicButton.disabled = false; } catch (e) {}
    }
  }

  // Wiring up SpeechManager callbacks
  function wireSpeechManager() {
    // Prefer the instance exposed on window (set by enhanced_speech.js). Fall back to any global named SpeechManager.
    const mgr = (typeof window !== 'undefined' && window.SpeechManager) ? window.SpeechManager : (typeof SpeechManager !== 'undefined' && SpeechManager ? SpeechManager : null);
    if (!mgr) {
      console.warn('SpeechManager not found');
      return;
    }

    // Partial transcript updates
      if (typeof mgr.onTranscriptUpdate !== 'undefined') {
      // If SpeechManager exposes properties that expect callbacks
      mgr.onTranscriptUpdate = (partial, isFinal = false) => {
        try {
          if (typeof window !== 'undefined' && window._tts_playing) {
            // Ignore interim updates produced while TTS is playing
            return;
          }
        } catch (e) {}

        if (elTranscript) {
          let partialEl = document.getElementById('transcriptPartial');
          if (!partialEl) {
            partialEl = document.createElement('div');
            partialEl.id = 'transcriptPartial';
            partialEl.className = 'transcript-partial';
            elTranscript.appendChild(partialEl);
          }
          partialEl.textContent = partial;
          elTranscript.scrollTop = elTranscript.scrollHeight;
        }
        // Mirror partial to live transcript textarea if available
        if (elLiveTranscript && !isFinal) {
          try {
            elLiveTranscript.value = partial;
            elLiveTranscript.scrollTop = elLiveTranscript.scrollHeight;
          } catch (e) {}
        }
      };
    } else if (typeof mgr.setOnTranscriptUpdate === 'function') {
      mgr.setOnTranscriptUpdate((partial, isFinal = false) => {
        try {
          if (typeof window !== 'undefined' && window._tts_playing) {
            return;
          }
        } catch (e) {}
        let partialEl = document.getElementById('transcriptPartial');
        if (!partialEl) {
          partialEl = document.createElement('div');
          partialEl.id = 'transcriptPartial';
          partialEl.className = 'transcript-partial';
          elTranscript.appendChild(partialEl);
        }
        partialEl.textContent = partial;
        elTranscript.scrollTop = elTranscript.scrollHeight;
        if (elLiveTranscript && !isFinal) {
          try {
            elLiveTranscript.value = partial;
            elLiveTranscript.scrollTop = elLiveTranscript.scrollHeight;
          } catch (e) {}
        }
      });
    }

    // Final transcripts
    const finalHandler = (finalText) => {
      try {
        if (typeof window !== 'undefined' && window._tts_playing) {
          // Ignore final transcripts produced while TTS is playing
          return;
        }
      } catch (e) {}

      const partialEl = document.getElementById('transcriptPartial');
      if (partialEl && partialEl.parentNode) partialEl.parentNode.removeChild(partialEl);

      // Mirror final recognition into the live-transcript textarea (append)
      if (elLiveTranscript) {
        try {
          const prev = elLiveTranscript.value && elLiveTranscript.value.trim() ? elLiveTranscript.value.trim() + '\n' : '';
          elLiveTranscript.value = prev + finalText;
          elLiveTranscript.scrollTop = elLiveTranscript.scrollHeight;
        } catch (e) {}
      }

      appendTranscript(finalText, 'answer');
      // send as answer to interview WS
      const mode = getSpeechMode();
      const payload = {
        type: 'answer',
        content: finalText,
        metadata: { mode: mode, source: 'speech' },
      };
      const ok = safeSendInterview(payload);
      if (!ok) {
        appendTranscript('Failed to send answer — connection closed', 'error');
      }
    };

    if (typeof mgr.onFinalTranscript !== 'undefined') {
      mgr.onFinalTranscript = finalHandler;
    } else if (typeof mgr.setOnFinalTranscript === 'function') {
      mgr.setOnFinalTranscript(finalHandler);
    }

    // Mode change
    const modeHandler = (mode) => {
      if (elSpeechMode) elSpeechMode.textContent = mode || 'unknown';
    };
    if (typeof mgr.onModeChange !== 'undefined') {
      mgr.onModeChange = modeHandler;
    } else if (typeof mgr.setOnModeChange === 'function') {
      mgr.setOnModeChange(modeHandler);
    } else {
      try {
        const initialMode = (typeof mgr.getMode === 'function') ? mgr.getMode() : (mgr.mode || 'unknown');
        if (elSpeechMode) elSpeechMode.textContent = initialMode || 'unknown';
      } catch (_e) {}
    }

    // Error handler
    const errHandler = (err) => {
      appendTranscript('Speech error: ' + (err && err.message ? err.message : String(err)), 'error');
      if (elConnectionStatus) elConnectionStatus.textContent = 'Speech error';
    };
    if (typeof mgr.onError !== 'undefined') {
      mgr.onError = errHandler;
    } else if (typeof mgr.setOnError === 'function') {
      mgr.setOnError(errHandler);
    }
  }

  // Setup microphone control UI and hook it to the SpeechManager
  function setupMicControls() {
    try {
      if (!elMicButton) return;
      // enable button if it was disabled
      elMicButton.disabled = false;
      // Ensure aria-pressed reflects initial state
      elMicButton.setAttribute('aria-pressed', 'false');
      // Click toggles listening
      elMicButton.addEventListener('click', () => {
        const mgr = (typeof window !== 'undefined' && window.SpeechManager) ? window.SpeechManager : null;
        if (!mgr) return;
        try {
          // Prevent starting listening while TTS is playing
          try {
            if (typeof window !== 'undefined' && window._tts_playing) {
              // ignore user start requests while TTS plays
              return;
            }
          } catch (e) {}

          if (mgr.isListening) {
            mgr.stopListening();
            if (elMicStatus) elMicStatus.textContent = 'Mic: inactive';
            elMicButton.setAttribute('aria-pressed', 'false');
            const lbl = document.getElementById('mic-button-label');
            if (lbl) lbl.textContent = 'Start';
          } else {
            mgr.startListening();
            if (elMicStatus) elMicStatus.textContent = 'Mic: listening';
            elMicButton.setAttribute('aria-pressed', 'true');
            const lbl = document.getElementById('mic-button-label');
            if (lbl) lbl.textContent = 'Stop';
          }
        } catch (e) {
          console.error('Mic control error', e);
          if (elMicStatus) elMicStatus.textContent = 'Mic: error';
        }
      });

      // If SpeechManager exists, update mic UI when final transcript arrives
      const mgr = (typeof window !== 'undefined' && window.SpeechManager) ? window.SpeechManager : null;
      if (mgr) {
        const origFinal = mgr.onFinalTranscript;
        mgr.onFinalTranscript = (text) => {
          try { if (typeof origFinal === 'function') origFinal(text); } catch (_) {}
          if (elMicStatus) elMicStatus.textContent = 'Mic: inactive';
          if (elMicButton) elMicButton.setAttribute('aria-pressed', 'false');
          const lbl = document.getElementById('mic-button-label');
          if (lbl) lbl.textContent = 'Start';
        };
      }
    } catch (e) {
      console.error('setupMicControls failed', e);
    }
  }

  function getSpeechMode() {
    try {
      if (typeof SpeechManager === 'undefined') return 'unknown';
      if (typeof SpeechManager.getMode === 'function') return SpeechManager.getMode();
      if (typeof SpeechManager.mode !== 'undefined') return SpeechManager.mode;
      return 'unknown';
    } catch (e) {
      return 'unknown';
    }
  }

  // Typed answer sending
  function sendTypedAnswer() {
    if (!elInput) return;
    const text = elInput.value.trim();
    if (!text) return;
    appendTranscript(text, 'answer');
    const payload = {
      type: 'answer',
      content: text,
      metadata: { mode: getSpeechMode(), source: 'typed' },
    };
    const ok = safeSendInterview(payload);
    if (!ok) {
      appendTranscript('Failed to send answer — connection closed', 'error');
    }
    elInput.value = '';
  }

  // Camera setup
  async function startCameraAndCapture() {
    if (!elLocalVideo) return;
    try {
      localStream = await navigator.mediaDevices.getUserMedia({ video: true, audio: true });
      elLocalVideo.srcObject = localStream;
      elLocalVideo.muted = true;
      elLocalVideo.play().catch(() => {});
      setupCaptureCanvas();
      connectVideoWebSocket();
      startVideoCaptureTimer();
      log('Camera started');
    } catch (e) {
      console.error('Failed to getUserMedia', e);
      appendTranscript('Camera/Microphone access denied or unavailable', 'error');
      updateDiagnosticsPartialPermission('mic', 'denied-or-unavailable');
      updateDiagnosticsPartialPermission('camera', 'denied-or-unavailable');
    }
  }

  function stopCamera() {
    if (videoCaptureTimer) {
      clearInterval(videoCaptureTimer);
      videoCaptureTimer = null;
    }
    if (localStream) {
      localStream.getTracks().forEach(t => t.stop());
      localStream = null;
    }
    if (elLocalVideo) {
      elLocalVideo.pause();
      elLocalVideo.srcObject = null;
    }
    if (videoWs) {
      videoWs.close();
      videoWs = null;
    }
  }

  function setupCaptureCanvas() {
    if (!elLocalVideo) return;
    captureCanvas = captureCanvas || document.createElement('canvas');
    captureCanvas.width = elLocalVideo.videoWidth || 640;
    captureCanvas.height = elLocalVideo.videoHeight || 480;
    captureCtx = captureCanvas.getContext('2d');
  }

  function startVideoCaptureTimer() {
    if (videoCaptureTimer) return;
    videoCaptureTimer = setInterval(captureAndSendFrame, VIDEO_SEND_INTERVAL_MS);
  }

  function captureAndSendFrame() {
    if (!localStream || !elLocalVideo || elLocalVideo.readyState < 2) return;
    if (!captureCanvas) setupCaptureCanvas();
    try {
      // Align canvas to actual video size
      if (captureCanvas.width !== elLocalVideo.videoWidth || captureCanvas.height !== elLocalVideo.videoHeight) {
        captureCanvas.width = elLocalVideo.videoWidth || captureCanvas.width;
        captureCanvas.height = elLocalVideo.videoHeight || captureCanvas.height;
      }
      captureCtx.drawImage(elLocalVideo, 0, 0, captureCanvas.width, captureCanvas.height);
      // Convert to Blob and send via videoWs if open
      if (videoWs && videoWs.readyState === WebSocket.OPEN) {
        captureCanvas.toBlob((blob) => {
          if (!blob) return;
          // Send as binary with a small header JSON as text first? We'll send as a simple message wrapper:
          // For simplicity, send a two-part message: first a JSON string with metadata prefixed, then the blob.
          // But many servers expect raw binary frames. We'll send the blob directly; the server can identify by session WS.
          try {
            videoWs.send(blob);
          } catch (e) {
            console.warn('Failed to send video blob', e);
          }
        }, 'image/jpeg', VIDEO_JPEG_QUALITY);
      }
    } catch (e) {
      console.error('Error capturing video frame', e);
    }
  }

  // Diagnostics: check support and permissions
  async function collectDiagnostics() {
    const diags = {};
    diags['User Agent'] = navigator.userAgent;
    diags['WebSocket support'] = !!window.WebSocket;
    diags['Speech Recognition support'] = !!(window.SpeechRecognition || window.webkitSpeechRecognition);
    diags['Speech Synthesis support'] = isTtsAvailable();
    diags['getUserMedia support'] = !!(navigator.mediaDevices && navigator.mediaDevices.getUserMedia);
    // Permissions
    async function queryPermission(name) {
      try {
        if (!navigator.permissions || !navigator.permissions.query) return 'unknown';
        const p = await navigator.permissions.query({ name });
        return p.state;
      } catch (e) {
        return 'unknown';
      }
    }

    diags['Microphone permission'] = await (async () => {
      // try permissions API first
      const micPerm = await queryPermission('microphone');
      if (micPerm !== 'unknown') return micPerm;
      // Fallback: attempt to getUserMedia with audio: false should not prompt; but we'll avoid prompting
      return 'unknown';
    })();

    diags['Camera permission'] = await (async () => {
      const camPerm = await queryPermission('camera').catch(() => 'unknown');
      if (camPerm !== 'unknown') return camPerm;
      return 'unknown';
    })();

    updateDiagnostics(diags);
  }

  function updateDiagnosticsPartialPermission(kind, value) {
    if (!elDiagnostics) return;
    // update existing diagnostics list item if present
    const uls = elDiagnostics.getElementsByTagName('ul');
    if (!uls || uls.length === 0) return;
    const ul = uls[0];
    for (const li of ul.children) {
      if (li.textContent.toLowerCase().startsWith(kind.toLowerCase())) {
        li.textContent = `${kind}: ${value}`;
        return;
      }
    }
    const li = document.createElement('li');
    li.textContent = `${kind}: ${value}`;
    ul.appendChild(li);
  }

  // Helpers
  function wsUrlFor(path) {
    // choose ws or wss based on page protocol
    const loc = window.location;
    const protocol = loc.protocol === 'https:' ? 'wss:' : 'ws:';
    const host = loc.host;
    // If path already contains leading slash, ensure no double slash
    return `${protocol}//${host}${path}`;
  }

  // DOM binding
  function bindUiElements() {
    // Try multiple ID/name variants to match the HTML (hyphenated vs camelCase)
    elQuestion = document.getElementById('question') || document.getElementById('ai-question-text') || document.querySelector('.ai-question, #ai-question');
    elTranscript = document.getElementById('transcript') || document.getElementById('live-transcript') || document.querySelector('.live-transcript');
    elInput = document.getElementById('inputAnswer') || document.getElementById('text-response') || document.getElementById('text-response-form') || document.querySelector('input[name="text-response"]');
    elSend = document.getElementById('sendButton') || document.getElementById('send-button') || document.querySelector('.send-button');
    elStartInterview = document.getElementById('start-interview') || document.querySelector('.start-interview');
    elSpeechMode = document.getElementById('speechMode') || document.getElementById('speech-mode');
    elConnectionStatus = document.getElementById('connectionStatus') || document.getElementById('ws-status');
    elDiagnostics = document.getElementById('diagnostics') || document.getElementById('diagnostics-panel') || document.querySelector('.diagnostics-panel');
    elLocalVideo = document.getElementById('localVideo') || document.getElementById('camera-preview') || document.querySelector('.camera-preview');
    elLiveTranscript = document.getElementById('live-transcript') || document.getElementById('live_transcript') || document.querySelector('.live-transcript');
    elVoiceToggle = document.getElementById('voiceOutputToggle') || document.getElementById('voiceOutputToggle');

    // Microphone UI
    elMicButton = document.getElementById('mic-button') || document.querySelector('.mic-button');
    elMicStatus = document.getElementById('mic-status') || document.querySelector('.mic-status');

    // Wire up events (safe-guarding against missing elements)
    if (elSend) {
      elSend.addEventListener('click', (e) => {
        e.preventDefault();
        sendTypedAnswer();
      });
    }

    // Start Interview button wiring
    if (elStartInterview) {
      elStartInterview.addEventListener('click', (e) => {
        e.preventDefault();
        // Disable to prevent double clicks
        try { elStartInterview.disabled = true; } catch (e) {}
        const ok = safeSendInterview({ type: 'start' });
        if (!ok) {
          appendTranscript('Failed to start interview — connection may be closed', 'error');
        } else {
          appendTranscript('Interview started', 'status');
        }
      });
    }
    if (elInput && (elInput.tagName === 'INPUT' || elInput.tagName === 'TEXTAREA')) {
      elInput.addEventListener('keydown', (e) => {
        if (e.key === 'Enter' && !e.shiftKey) {
          e.preventDefault();
          sendTypedAnswer();
        }
      });
    } else {
      // If elInput is a form or wrapper, try to find the actual input inside it
      try {
        const innerInput = elInput && elInput.querySelector ? elInput.querySelector('input[type="text"], textarea') : null;
        if (innerInput) {
          innerInput.addEventListener('keydown', (e) => {
            if (e.key === 'Enter' && !e.shiftKey) {
              e.preventDefault();
              sendTypedAnswer();
            }
          });
          // prefer innerInput as elInput for sendTypedAnswer to read the value
          elInput = innerInput;
        }
      } catch (_e) { /* ignore */ }
    }

    // setup a cleanup on unload
    window.addEventListener('beforeunload', () => {
      if (interviewWs) interviewWs.close();
      if (videoWs) videoWs.close();
      stopCamera();
    });
  }

  // Entry
  async function init() {
    try {
      requireSessionIdOrShowUpload();
    } catch (e) {
      // stopped due to missing session id; nothing else to do
      return;
    }
    bindUiElements();
    setConnectionStatus('Initializing...', 'initializing');

    // Provide session id to SpeechManager so backend mode can include it in audio WS
    try {
      if (typeof window !== 'undefined' && window.SpeechManager) {
        window.SpeechManager.sessionId = sessionId;
        // Ensure backend URL template is correct
        window.SpeechManager.backendUrlTemplate = '/ws/audio/{session_id}';
      }
    } catch (e) {
      console.warn('Failed to set sessionId on SpeechManager', e);
    }

    // Start interview WS
    connectInterviewWebSocket();

    // Start camera
    // Request permissions and start capturing if allowed
    await collectDiagnostics();
    // Try to start camera but do not throw on failure
    startCameraAndCapture().catch((e) => {
      console.warn('Camera start failed', e);
    });

    // Wire speech manager
    wireSpeechManager();
    setupMicControls();

    // Optionally display initial speech mode
    if (elSpeechMode) {
      elSpeechMode.textContent = getSpeechMode();
    }

    // If voice toggle not present, create a default (so speak() can be toggled in UI)
    if (!elVoiceToggle) {
      try {
        const container = document.createElement('div');
        container.style.position = 'fixed';
        container.style.right = '10px';
        container.style.bottom = '10px';
        container.style.background = 'rgba(255,255,255,0.9)';
        container.style.padding = '6px';
        container.style.borderRadius = '4px';
        container.style.fontFamily = 'sans-serif';
        const label = document.createElement('label');
        label.textContent = 'Voice Output ';
        const check = document.createElement('input');
        check.type = 'checkbox';
        check.checked = true;
        check.id = 'voiceOutputToggle';
        label.appendChild(check);
        container.appendChild(label);
        document.body.appendChild(container);
        elVoiceToggle = check;
      } catch (e) {
        /* ignore */
      }
    }

    // Periodically refresh diagnostics
    setInterval(collectDiagnostics, 30000);
  }

  // Kick off init on DOMContentLoaded
  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', init);
  } else {
    init();
  }

})();
