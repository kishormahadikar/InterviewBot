/*
  debug-speech.js
  Lightweight runtime patch that wires SpeechManager -> UI without editing app.js.
  - Mirrors interim and final transcripts into #live-transcript textarea.
  - Hooks the mic button (#mic-button) to start/stop SpeechManager listening.
  - Updates mic status text (#mic-status) and mic button label (#mic-button-label).
  This file is safe to load after enhanced_speech.js and app.js.
*/
(function () {
  function qs(sel) { return document.querySelector(sel); }

  function safeLog(...args) {
    try { console.log('[debug-speech]', ...args); } catch (e) {}
  }

  function initOnce() {
    const micBtn = qs('#mic-button') || qs('.mic-button');
    const micLabel = qs('#mic-button-label');
    const micStatus = qs('#mic-status') || qs('.mic-status');
    const liveTranscript = qs('#live-transcript') || qs('.live-transcript');
    // Try to find the SpeechManager instance exposed by enhanced_speech.js
    const mgr = (typeof window !== 'undefined' && window.SpeechManager) ? window.SpeechManager : null;

    if (!mgr) {
      safeLog('SpeechManager instance not found; cannot wire debug features.');
      return;
    }
    safeLog('Wiring debug-speech to SpeechManager', mgr);

    // Mirror interim updates
    const onTranscriptUpdate = (text, isFinal) => {
      try {
        if (liveTranscript) {
          if (isFinal) {
            // append final to textarea
            const prev = liveTranscript.value && liveTranscript.value.trim() ? liveTranscript.value.trim() + '\n' : '';
            liveTranscript.value = prev + text;
          } else {
            // show interim in textarea without committing
            liveTranscript.value = text;
          }
          liveTranscript.scrollTop = liveTranscript.scrollHeight;
        }
      } catch (e) { safeLog('mirror error', e); }
    };

    const onFinal = (text) => {
      try {
        if (liveTranscript) {
          const prev = liveTranscript.value && liveTranscript.value.trim() ? liveTranscript.value.trim() + '\n' : '';
          liveTranscript.value = prev + text;
          liveTranscript.scrollTop = liveTranscript.scrollHeight;
        }
      } catch (e) { safeLog('final mirror error', e); }
    };

    // Attach callbacks in a safe way (support property or setter APIs)
    try {
      if (typeof mgr.onTranscriptUpdate !== 'undefined') {
        mgr.onTranscriptUpdate = onTranscriptUpdate;
      } else if (typeof mgr.setOnTranscriptUpdate === 'function') {
        mgr.setOnTranscriptUpdate(onTranscriptUpdate);
      }
    } catch (e) { safeLog('attach onTranscriptUpdate failed', e); }

    try {
      if (typeof mgr.onFinalTranscript !== 'undefined') {
        mgr.onFinalTranscript = onFinal;
      } else if (typeof mgr.setOnFinalTranscript === 'function') {
        mgr.setOnFinalTranscript(onFinal);
      }
    } catch (e) { safeLog('attach onFinalTranscript failed', e); }

    // Mic button wiring: toggle start/stop
    if (micBtn) {
      micBtn.disabled = false;
      micBtn.setAttribute('aria-pressed', 'false');
      micBtn.addEventListener('click', (e) => {
        try {
          if (mgr.isListening) {
            if (typeof mgr.stopListening === 'function') mgr.stopListening();
            if (micStatus) micStatus.textContent = 'Mic: inactive';
            micBtn.setAttribute('aria-pressed', 'false');
            if (micLabel) micLabel.textContent = 'Start';
          } else {
            if (typeof mgr.startListening === 'function') mgr.startListening();
            if (micStatus) micStatus.textContent = 'Mic: listening';
            micBtn.setAttribute('aria-pressed', 'true');
            if (micLabel) micLabel.textContent = 'Stop';
          }
        } catch (err) {
          safeLog('mic toggle error', err);
          if (micStatus) micStatus.textContent = 'Mic: error';
        }
      });
    }

    // Keep UI in sync when final transcript arrives
    const origFinal = mgr.onFinalTranscript;
    mgr.onFinalTranscript = function (t) {
      try { if (typeof origFinal === 'function') origFinal(t); } catch (e) {}
      if (micStatus) micStatus.textContent = 'Mic: inactive';
      if (micBtn) micBtn.setAttribute('aria-pressed', 'false');
      if (micLabel) micLabel.textContent = 'Start';
    };

    // If SpeechManager reports errors, surface them to console and micStatus
    const origError = mgr.onError;
    mgr.onError = function (code, message) {
      try { if (typeof origError === 'function') origError(code, message); } catch (e) {}
      safeLog('SpeechManager error', code, message);
      if (micStatus) micStatus.textContent = 'Mic: error';
      appendToTranscript && appendToTranscript('Speech error: ' + (message || code));
    };

    safeLog('debug-speech wired');
  }

  function appendToTranscript(text) {
    try {
      const container = document.querySelector('.response-area') || document.body;
      const el = document.createElement('div');
      el.textContent = text;
      el.style.fontSize = '0.9rem';
      el.style.color = '#b00';
      container && container.appendChild && container.appendChild(el);
    } catch (e) {}
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', initOnce);
  } else {
    initOnce();
  }
})();
