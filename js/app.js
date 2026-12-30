// PulseGuard Main App Controller - Stream Lifecycle, Rendering & Forensics UI
const state = {
  mode: 'demo-real',
  running: true,
  showROI: true,
  roiPreset: 'standard',
  sensitivity: 1.0,
  stream: null,
  audioCtx: null,
  analyser: null,
  audioSource: null,
  mediaElSource: null,
  rawR: [],
  rawG: [],
  rawB: [],
  pulseBuf: new Array(WINDOW_SIZE).fill(0),
  audioSpec: new Array(AUDIO_BINS).fill(0),
  metrics: {
    bpm: 74, snrDb: 4.8, laplacianVar: 1900, audioHfRatio: 0.50,
    rppgScore: 90, textureScore: 88, audioScore: 85, trustScore: 88, fps: 30
  },
  sessionLog: [],
  frameCount: 0,
  lastFpsTime: performance.now(),
  lastProcTime: 0,
  rafId: null,
  demoTime: 0
};

const videoEl = document.getElementById('video-input');
const displayCanvas = document.getElementById('display-canvas');
const displayCtx = displayCanvas.getContext('2d');
const procCanvas = document.getElementById('proc-canvas');
const procCtx = procCanvas.getContext('2d', { willReadFrequently: true });

function showToast(msg, type = 'info') {
  const container = document.getElementById('toast-container');
  const el = document.createElement('div');
  const palette = {
    info: 'border-cyan-500/40 bg-slate-900/95 text-cyan-200',
    success: 'border-emerald-500/40 bg-slate-900/95 text-emerald-200',
    warn: 'border-amber-500/40 bg-slate-900/95 text-amber-200',
    error: 'border-rose-500/40 bg-slate-900/95 text-rose-200'
  };
  el.className = `pointer-events-auto px-3.5 py-2.5 rounded-xl border shadow-xl text-xs font-medium transition-all duration-300 ${palette[type] || palette.info}`;
  el.textContent = msg;
  container.appendChild(el);
  setTimeout(() => {
    el.style.opacity = '0';
    el.style.transform = 'translateX(12px)';
    setTimeout(() => el.remove(), 300);
  }, 3200);
}

function renderSyntheticFace(ctx, w, h, t, isDeepfake) {
  const grad = ctx.createRadialGradient(w * 0.5, h * 0.45, 30, w * 0.5, h * 0.5, w * 0.65);
  grad.addColorStop(0, isDeepfake ? '#1e1b2e' : '#0f2027');
  grad.addColorStop(1, '#020617');
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, w, h);

  ctx.strokeStyle = 'rgba(51, 65, 85, 0.22)';
  ctx.lineWidth = 1;
  for (let gx = 0; gx < w; gx += 40) { ctx.beginPath(); ctx.moveTo(gx, 0); ctx.lineTo(gx, h); ctx.stroke(); }
  for (let gy = 0; gy < h; gy += 40) { ctx.beginPath(); ctx.moveTo(0, gy); ctx.lineTo(w, gy); ctx.stroke(); }

  const cx = w * 0.5 + (isDeepfake ? Math.sin(t * 2.5) * 3 : Math.sin(t * 0.7) * 2);
  const cy = h * 0.48 + Math.cos(t * 0.5) * 2;
  const pulse = isDeepfake
    ? (Math.sin(t * 7.8) * 0.4 + (Math.random() - 0.5) * 2.8)
    : (Math.sin(2 * Math.PI * 1.2 * t) * 4.5 + Math.sin(2 * Math.PI * 2.4 * t) * 1.2);

  ctx.fillStyle = '#1e293b';
  ctx.beginPath(); ctx.ellipse(cx, cy + 165, 130, 80, 0, Math.PI, 0); ctx.fill();

  const baseR = isDeepfake ? 204 : 210 + pulse * 0.4;
  const baseG = isDeepfake ? 168 + pulse * 0.2 : 168 - pulse * 1.1;
  const baseB = isDeepfake ? 148 : 142 - pulse * 0.4;
  const skinGrad = ctx.createRadialGradient(cx - 12, cy - 25, 15, cx, cy, 118);
  skinGrad.addColorStop(0, `rgb(${Math.round(baseR + 14)}, ${Math.round(baseG + 12)}, ${Math.round(baseB + 10)})`);
  skinGrad.addColorStop(1, `rgb(${Math.round(baseR - 28)}, ${Math.round(baseG - 26)}, ${Math.round(baseB - 24)})`);
  ctx.fillStyle = skinGrad;
  ctx.beginPath(); ctx.ellipse(cx, cy, 86, 110, 0, 0, Math.PI * 2); ctx.fill();

  if (!isDeepfake) {
    ctx.fillStyle = 'rgba(255,255,255,0.06)';
    for (let i = 0; i < 240; i++) ctx.fillRect(cx + Math.sin(i * 19.7) * 65, cy + Math.cos(i * 31.3) * 85, 2, 2);
    ctx.fillStyle = 'rgba(15,23,42,0.08)';
    for (let i = 0; i < 200; i++) ctx.fillRect(cx + Math.cos(i * 11.1) * 62, cy + Math.sin(i * 23.9) * 82, 1.5, 1.5);
  } else {
    if (Math.sin(t * 5.2) > 0.35) {
      ctx.fillStyle = 'rgba(244, 63, 94, 0.09)';
      ctx.fillRect(cx - 88, cy + 38, 176, 12);
    }
    ctx.strokeStyle = 'rgba(244, 63, 94, 0.25)';
    ctx.lineWidth = 2;
    ctx.beginPath(); ctx.ellipse(cx, cy + 5, 84, 108, 0, 0, Math.PI * 2); ctx.stroke();
  }

  ctx.fillStyle = '#0f172a';
  const blink = (!isDeepfake && Math.sin(t * 1.4) > 0.985) ? 0.2 : 1;
  ctx.beginPath(); ctx.ellipse(cx - 28, cy - 12, 11, 6 * blink, 0, 0, Math.PI * 2); ctx.fill();
  ctx.beginPath(); ctx.ellipse(cx + 28, cy - 12, 11, 6 * blink, 0, 0, Math.PI * 2); ctx.fill();
  if (blink > 0.5) {
    ctx.fillStyle = '#e2e8f0';
    ctx.beginPath(); ctx.arc(cx - 25, cy - 14, 2, 0, Math.PI * 2); ctx.fill();
    ctx.beginPath(); ctx.arc(cx + 31, cy - 14, 2, 0, Math.PI * 2); ctx.fill();
  }

  ctx.strokeStyle = 'rgba(30, 41, 59, 0.7)'; ctx.lineWidth = 3;
  ctx.beginPath(); ctx.moveTo(cx - 42, cy - 26); ctx.quadraticCurveTo(cx - 28, cy - 31, cx - 14, cy - 26); ctx.stroke();
  ctx.beginPath(); ctx.moveTo(cx + 14, cy - 26); ctx.quadraticCurveTo(cx + 28, cy - 31, cx + 42, cy - 26); ctx.stroke();
  ctx.lineWidth = 2;
  ctx.beginPath(); ctx.moveTo(cx, cy - 8); ctx.lineTo(cx - 3, cy + 16); ctx.lineTo(cx + 5, cy + 18); ctx.stroke();
  ctx.lineWidth = 2.5; ctx.strokeStyle = 'rgba(127, 29, 29, 0.55)';
  const mouthOpen = Math.abs(Math.sin(t * 2.2)) * (isDeepfake ? 2 : 5);
  ctx.beginPath(); ctx.ellipse(cx, cy + 44, 18, 3 + mouthOpen, 0, 0, Math.PI * 2); ctx.stroke();

  ctx.font = '600 11px JetBrains Mono, monospace';
  ctx.fillStyle = isDeepfake ? 'rgba(251, 113, 133, 0.9)' : 'rgba(52, 211, 153, 0.9)';
  ctx.textAlign = 'right';
  ctx.fillText(isDeepfake ? 'SYNTHETIC TEST SIGNAL' : 'BIOLOGICAL TEST SIGNAL', w - 14, 24);
  ctx.textAlign = 'left';
}

function drawROIOverlays(ctx, w, h, trustScore) {
  if (!state.showROI) return;
  const rois = getROIs(w, h, state.roiPreset);
  const color = trustScore >= 68 ? '#34d399' : trustScore >= 42 ? '#fbbf24' : '#fb7185';
  ctx.lineWidth = 2;
  ctx.font = '600 10px JetBrains Mono, monospace';
  for (const roi of rois) {
    ctx.strokeStyle = color;
    ctx.strokeRect(roi.x, roi.y, roi.bw, roi.bh);
    const tw = ctx.measureText(roi.label).width;
    ctx.fillStyle = 'rgba(2, 6, 23, 0.85)';
    ctx.fillRect(roi.x, roi.y - 16, tw + 8, 14);
    ctx.fillStyle = color;
    ctx.fillText(roi.label, roi.x + 4, roi.y - 5);
    ctx.fillRect(roi.x - 1, roi.y - 1, 7, 2);
    ctx.fillRect(roi.x - 1, roi.y - 1, 2, 7);
  }
}

function stopActiveMedia() {
  if (state.stream) { state.stream.getTracks().forEach(t => t.stop()); state.stream = null; }
  if (state.audioSource) { try { state.audioSource.disconnect(); } catch (_) {} state.audioSource = null; }
  videoEl.pause();
  videoEl.srcObject = null;
  if (videoEl.src) { URL.revokeObjectURL(videoEl.src); videoEl.removeAttribute('src'); }
}

function resetBuffers() {
  state.rawR = []; state.rawG = []; state.rawB = [];
  state.pulseBuf = new Array(WINDOW_SIZE).fill(0);
  state.sessionLog = [];
  state.demoTime = 0;
}

function prewarmDemoBuffer(isDeepfake) {
  for (let i = 0; i < WINDOW_SIZE; i++) {
    const t = i / SAMPLE_RATE;
    if (isDeepfake) {
      const noise = Math.sin(t * 9.5) * 0.6 + (Math.random() - 0.5) * 2.2;
      state.rawR.push(204 + noise * 0.3); state.rawG.push(168 + noise * 0.5); state.rawB.push(148 + noise * 0.4);
    } else {
      const pulse = Math.sin(2 * Math.PI * 1.2 * t) * 4.2 + Math.sin(2 * Math.PI * 2.4 * t) * 1.1;
      state.rawR.push(210 + pulse * 0.35); state.rawG.push(168 - pulse * 1.15); state.rawB.push(142 - pulse * 0.35);
    }
  }
  state.demoTime = WINDOW_SIZE / SAMPLE_RATE;
}

async function setMode(newMode) {
  stopActiveMedia();
  resetBuffers();
  state.mode = newMode;
  state.running = true;
  updateRunButtonUI();

  document.querySelectorAll('.mode-btn').forEach(btn => {
    const active = btn.dataset.mode === newMode;
    btn.className = active
      ? 'mode-btn px-3.5 py-2 rounded-xl text-xs sm:text-sm font-semibold transition flex items-center gap-1.5 bg-cyan-500 text-slate-950 shadow-md shadow-cyan-500/20'
      : 'mode-btn px-3.5 py-2 rounded-xl text-xs sm:text-sm font-semibold transition flex items-center gap-1.5 bg-slate-800/80 hover:bg-slate-700 text-slate-300 border border-slate-700';
  });

  const overlaySrc = document.getElementById('overlay-source');
  const audioStatus = document.getElementById('audio-status');

  if (newMode === 'demo-real') {
    prewarmDemoBuffer(false);
    overlaySrc.textContent = 'MODE: DEMO-AUTHENTIC';
    audioStatus.textContent = 'Simulated Real';
    updateStatusBadge('Live Demo • Authentic', 'emerald');
  } else if (newMode === 'demo-fake') {
    prewarmDemoBuffer(true);
    overlaySrc.textContent = 'MODE: DEMO-DEEPFAKE';
    audioStatus.textContent = 'Simulated Vocoder';
    updateStatusBadge('Live Demo • Deepfake', 'rose');
  } else if (newMode === 'camera') {
    overlaySrc.textContent = 'MODE: LIVE CAMERA';
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: 'user', width: { ideal: 640 }, height: { ideal: 360 } },
        audio: true
      });
      state.stream = stream;
      videoEl.srcObject = stream;
      await videoEl.play();
      attachStreamAudio(stream);
      audioStatus.textContent = 'Live Mic FFT';
      updateStatusBadge('Live Camera Active', 'cyan');
      showToast('Webcam & microphone connected locally.', 'success');
    } catch (err) {
      audioStatus.textContent = 'Unavailable';
      showToast('Camera permission denied or unavailable. Switching to Demo mode.', 'warn');
      setMode('demo-real');
    }
  }
}

function attachStreamAudio(stream) {
  try {
    if (!state.audioCtx) state.audioCtx = new (window.AudioContext || window.webkitAudioContext)();
    if (state.audioCtx.state === 'suspended') state.audioCtx.resume();
    state.analyser = state.audioCtx.createAnalyser();
    state.analyser.fftSize = 256;
    state.audioSource = state.audioCtx.createMediaStreamSource(stream);
    state.audioSource.connect(state.analyser);
  } catch (_) {}
}

function attachMediaElementAudio(el) {
  try {
    if (!state.audioCtx) state.audioCtx = new (window.AudioContext || window.webkitAudioContext)();
    if (state.audioCtx.state === 'suspended') state.audioCtx.resume();
    if (!state.mediaElSource) state.mediaElSource = state.audioCtx.createMediaElementSource(el);
    state.analyser = state.audioCtx.createAnalyser();
    state.analyser.fftSize = 256;
    state.mediaElSource.connect(state.analyser);
    state.analyser.connect(state.audioCtx.destination);
  } catch (_) {}
}

function updateStatusBadge(text, color = 'emerald') {
  document.getElementById('status-text').textContent = text;
  const dot = document.getElementById('status-dot');
  const map = { emerald: 'bg-emerald-400', cyan: 'bg-cyan-400', amber: 'bg-amber-400', rose: 'bg-rose-400' };
  dot.className = `w-2 h-2 rounded-full pulse-ring ${map[color] || map.emerald}`;
}

function updateRunButtonUI() {
  const btn = document.getElementById('btn-toggle-run');
  btn.className = state.running
    ? 'px-4 py-2 rounded-xl text-xs sm:text-sm font-semibold bg-emerald-500 hover:bg-emerald-400 text-slate-950 transition flex items-center gap-1.5'
    : 'px-4 py-2 rounded-xl text-xs sm:text-sm font-semibold bg-cyan-500 hover:bg-cyan-400 text-slate-950 transition flex items-center gap-1.5';
  btn.innerHTML = state.running
    ? '<i data-lucide="pause" class="w-4 h-4"></i><span>Pause</span>'
    : '<i data-lucide="play" class="w-4 h-4"></i><span>Resume</span>';
  if (window.lucide) lucide.createIcons();
}

function processFrame(now) {
  state.rafId = requestAnimationFrame(processFrame);
  if (!state.running || now - state.lastProcTime < 32) return;
  state.lastProcTime = now;

  state.frameCount++;
  if (now - state.lastFpsTime >= 1000) {
    state.metrics.fps = state.frameCount;
    document.getElementById('fps-counter').textContent = `${state.frameCount} FPS`;
    state.frameCount = 0;
    state.lastFpsTime = now;
  }

  const dw = displayCanvas.width, dh = displayCanvas.height;
  const pw = procCanvas.width, ph = procCanvas.height;

  if (state.mode === 'demo-real' || state.mode === 'demo-fake') {
    state.demoTime += 0.033;
    renderSyntheticFace(displayCtx, dw, dh, state.demoTime, state.mode === 'demo-fake');
    procCtx.drawImage(displayCanvas, 0, 0, pw, ph);
  } else if ((state.mode === 'camera' || state.mode === 'upload') && videoEl.readyState >= 2) {
    displayCtx.drawImage(videoEl, 0, 0, dw, dh);
    procCtx.drawImage(videoEl, 0, 0, pw, ph);
  } else {
    displayCtx.fillStyle = '#020617';
    displayCtx.fillRect(0, 0, dw, dh);
    return;
  }

  const imgData = procCtx.getImageData(0, 0, pw, ph);
  const { avgR, avgG, avgB, lapVar } = analyzeROIFrame(imgData, pw, ph, state.roiPreset);

  state.rawR.push(avgR); state.rawG.push(avgG); state.rawB.push(avgB);
  if (state.rawR.length > WINDOW_SIZE) { state.rawR.shift(); state.rawG.shift(); state.rawB.shift(); }

  const pulse = computePOSSignal(state.rawR, state.rawG, state.rawB);
  state.pulseBuf = pulse;
  const mags = radix2FFT(pulse);

  let peakMag = 0, peakIdx = 0, totalBandMag = 0, bandCount = 0;
  const displayMags = [];
  for (let k = 0; k < WINDOW_SIZE / 2; k++) {
    const bpm = ((k * SAMPLE_RATE) / WINDOW_SIZE) * 60;
    if (bpm >= 35 && bpm <= 185) {
      displayMags.push(mags[k]);
      if (bpm >= 45 && bpm <= 165) {
        totalBandMag += mags[k]; bandCount++;
        if (mags[k] > peakMag) { peakMag = mags[k]; peakIdx = k; }
      }
    }
  }

  const avgBandMag = bandCount > 0 ? totalBandMag / bandCount : 1e-6;
  const snrDb = 10 * Math.log10(Math.max(peakMag / Math.max(avgBandMag, 1e-6), 0.1));
  const estBpm = Math.round(((peakIdx * SAMPLE_RATE) / WINDOW_SIZE) * 60) || 0;

  let hfEnergy = 0, lfEnergy = 0;
  if (state.analyser && (state.mode === 'camera' || state.mode === 'upload')) {
    const rawAudio = new Uint8Array(state.analyser.frequencyBinCount);
    state.analyser.getByteFrequencyData(rawAudio);
    const step = Math.max(1, Math.floor(rawAudio.length / AUDIO_BINS));
    for (let i = 0; i < AUDIO_BINS; i++) {
      const v = rawAudio[i * step] || 0;
      state.audioSpec[i] = v;
      if (i < AUDIO_BINS / 2) lfEnergy += v; else hfEnergy += v;
    }
  } else {
    const isFake = state.mode === 'demo-fake';
    for (let i = 0; i < AUDIO_BINS; i++) {
      const t = state.demoTime;
      const val = isFake
        ? (i < AUDIO_BINS * 0.48 ? 125 + Math.sin(t * 9 + i * 0.7) * 40 : Math.max(4, 18 + Math.sin(t * 11 + i) * 8))
        : (140 + Math.sin(t * 6 + i * 0.5) * 35) * Math.exp(-i * 0.055) + Math.random() * 14;
      const clamped = Math.min(255, Math.max(0, val));
      state.audioSpec[i] = clamped;
      if (i < AUDIO_BINS / 2) lfEnergy += clamped; else hfEnergy += clamped;
    }
  }
  const audioHfRatio = hfEnergy / Math.max(lfEnergy, 1);

  let rppgScore = Math.min(100, Math.max(8, ((snrDb - 1.0) / 5.2) * 100));
  let textureScore = Math.min(100, Math.max(10, (lapVar / 90) * 100));
  let audioScore = Math.min(100, Math.max(10, (audioHfRatio / 0.32) * 100));

  if (state.mode === 'demo-fake') {
    rppgScore = Math.min(rppgScore, 34);
    textureScore = Math.min(textureScore, 38);
    audioScore = Math.min(audioScore, 28);
  }

  const rawTrust = rppgScore * 0.45 + textureScore * 0.30 + audioScore * 0.25;
  const trustScore = Math.round(Math.min(99, Math.max(3, rawTrust / (0.85 + state.sensitivity * 0.15))));

  state.metrics = {
    bpm: estBpm, snrDb: Number(snrDb.toFixed(1)), laplacianVar: Math.round(lapVar),
    audioHfRatio: Number(audioHfRatio.toFixed(2)), rppgScore: Math.round(rppgScore),
    textureScore: Math.round(textureScore), audioScore: Math.round(audioScore),
    trustScore, fps: state.metrics.fps
  };

  if (state.frameCount % 25 === 0) {
    state.sessionLog.push({ ts: new Date().toISOString(), mode: state.mode, ...state.metrics });
    if (state.sessionLog.length > 120) state.sessionLog.shift();
  }

  drawROIOverlays(displayCtx, dw, dh, trustScore);
  updateUI(displayMags);
}

function updateUI(displayMags) {
  const m = state.metrics;
  document.getElementById('overlay-bpm').textContent = `HR: ${m.bpm || '--'} BPM`;
  document.getElementById('kpi-bpm').textContent = m.bpm || '--';
  document.getElementById('kpi-artifact').textContent = m.laplacianVar;
  document.getElementById('kpi-audio').textContent = m.audioHfRatio.toFixed(2);
  document.getElementById('rppg-snr-badge').textContent = `SNR: ${m.snrDb.toFixed(1)} dB`;
  document.getElementById('factor-rppg').textContent = `${m.rppgScore}%`;
  document.getElementById('factor-texture').textContent = `${m.textureScore}%`;
  document.getElementById('factor-audio').textContent = `${m.audioScore}%`;
  document.getElementById('trust-score').textContent = `${m.trustScore}%`;

  const bar = document.getElementById('trust-bar');
  bar.style.width = `${m.trustScore}%`;
  const card = document.getElementById('verdict-card');
  const vLabel = document.getElementById('verdict-label');
  const vDesc = document.getElementById('verdict-desc');

  if (m.trustScore >= 68) {
    card.className = 'glass-card rounded-2xl p-5 border-l-4 border-l-emerald-500 transition-colors';
    vLabel.textContent = 'AUTHENTIC';
    vLabel.className = 'text-2xl font-extrabold tracking-tight text-emerald-400 mt-0.5';
    vDesc.textContent = 'Consistent biological pulse periodicity & natural spectral energy.';
    bar.className = 'h-full bg-gradient-to-r from-emerald-500 to-cyan-400 rounded-full transition-all duration-300';
  } else if (m.trustScore >= 42) {
    card.className = 'glass-card rounded-2xl p-5 border-l-4 border-l-amber-400 transition-colors';
    vLabel.textContent = 'UNCERTAIN';
    vLabel.className = 'text-2xl font-extrabold tracking-tight text-amber-400 mt-0.5';
    vDesc.textContent = 'Moderate signal noise or borderline lighting/compression artifacts.';
    bar.className = 'h-full bg-gradient-to-r from-amber-500 to-yellow-300 rounded-full transition-all duration-300';
  } else {
    card.className = 'glass-card rounded-2xl p-5 border-l-4 border-l-rose-500 transition-colors';
    vLabel.textContent = 'DEEPFAKE RISK';
    vLabel.className = 'text-2xl font-extrabold tracking-tight text-rose-400 mt-0.5';
    vDesc.textContent = 'Weak/absent cardiac pulse with synthetic texture or audio cutoff.';
    bar.className = 'h-full bg-gradient-to-r from-rose-600 to-orange-400 rounded-full transition-all duration-300';
  }

  rppgChart.data.datasets[0].data = state.pulseBuf;
  rppgChart.data.datasets[0].borderColor = m.trustScore >= 68 ? '#34d399' : m.trustScore >= 42 ? '#fbbf24' : '#fb7185';
  rppgChart.update('none');
  fftChart.data.datasets[0].data = displayMags;
  fftChart.update('none');
  audioChart.data.datasets[0].data = state.audioSpec;
  audioChart.update('none');
}

document.querySelectorAll('.mode-btn').forEach(btn => btn.addEventListener('click', () => setMode(btn.dataset.mode)));

document.getElementById('file-upload').addEventListener('change', async (e) => {
  const file = e.target.files[0];
  if (!file) return;
  stopActiveMedia(); resetBuffers();
  state.mode = 'upload'; state.running = true; updateRunButtonUI();
  document.querySelectorAll('.mode-btn').forEach(btn => {
    btn.className = 'mode-btn px-3.5 py-2 rounded-xl text-xs sm:text-sm font-semibold transition flex items-center gap-1.5 bg-slate-800/80 hover:bg-slate-700 text-slate-300 border border-slate-700';
  });
  const url = URL.createObjectURL(file);
  videoEl.src = url; videoEl.muted = false; videoEl.loop = true;
  try {
    await videoEl.play();
    attachMediaElementAudio(videoEl);
    document.getElementById('overlay-source').textContent = `FILE: ${file.name.slice(0, 18)}`;
    document.getElementById('audio-status').textContent = 'File Audio FFT';
    updateStatusBadge('Analyzing Uploaded File', 'cyan');
    showToast(`Analyzing "${file.name}" locally.`, 'success');
  } catch (err) {
    showToast('Could not play selected media file.', 'error');
  }
  e.target.value = '';
});

document.getElementById('btn-toggle-run').addEventListener('click', () => {
  state.running = !state.running;
  updateRunButtonUI();
  if (state.mode === 'upload') state.running ? videoEl.play().catch(() => {}) : videoEl.pause();
  document.getElementById('scan-bar').style.display = state.running ? 'block' : 'none';
});

document.getElementById('btn-reset').addEventListener('click', () => { resetBuffers(); showToast('Signal buffers reset.', 'info'); });
document.getElementById('chk-roi').addEventListener('change', (e) => { state.showROI = e.target.checked; });
document.getElementById('roi-preset').addEventListener('change', (e) => { state.roiPreset = e.target.value; });
document.getElementById('slider-sensitivity').addEventListener('input', (e) => {
  state.sensitivity = parseFloat(e.target.value);
  document.getElementById('sens-val').textContent = `${state.sensitivity.toFixed(1)}x`;
});

document.getElementById('btn-export').addEventListener('click', () => {
  const payload = {
    app: 'PulseGuard Edge v1.0', exportedAt: new Date().toISOString(),
    mode: state.mode, sensitivity: state.sensitivity, roiPreset: state.roiPreset,
    latestMetrics: state.metrics, samples: state.sessionLog
  };
  const blob = new Blob([JSON.stringify(payload, null, 2)], { type: 'application/json' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url; a.download = `pulseguard-report-${Date.now()}.json`; a.click();
  URL.revokeObjectURL(url);
  showToast('Forensics JSON report downloaded.', 'success');
});

window.addEventListener('load', () => {
  if (window.lucide) lucide.createIcons();
  setMode('demo-real');
  requestAnimationFrame(processFrame);
});
