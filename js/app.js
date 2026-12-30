// PulseGuard Main App Controller - Stream Lifecycle, Face Tracking, Rendering & Forensics UI
const ONNX_MODEL_URL = 'models/pulseguard_visual.onnx?v=2';
const ONNX_INPUT_SIZE = 224;
const ONNX_MEAN = [0.485, 0.456, 0.406];
const ONNX_STD = [0.229, 0.224, 0.225];
const ONNX_INFER_EVERY_N_FRAMES = 5;

const AUDIO_ONNX_MODEL_URL = 'models/pulseguard_audio.onnx?v=2';
const ONNX_MODEL_VERSION = 'v2';
const AUDIO_MEL_BINS = 64;
const AUDIO_MEL_FRAMES = 128;
const AUDIO_MAX_FREQ_HZ = 8000;
const AUDIO_ANALYSER_FFT_SIZE = 1024;
const AUDIO_ONNX_MIN_FRAMES = 32;
const AUDIO_ONNX_INFER_EVERY_N_FRAMES = 25;
const ORT_WASM_CDN = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/';

const DETECTION_PROFILES = {
  balanced: { label: 'Balanced', authMin: 66, uncertainMin: 46, strongAnomaly: 0.25 },
  strict:   { label: 'Strict',   authMin: 74, uncertainMin: 52, strongAnomaly: 0.35 },
  lenient:  { label: 'Lenient',  authMin: 60, uncertainMin: 40, strongAnomaly: 0.18 }
};
const LAP_DELTA_MAX_SAMPLES = 30;
const FACE_JUMP_RESET_DIST = 0.08;

const MEDIAPIPE_WASM_URL = 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.18/wasm';
const MEDIAPIPE_FACE_MODEL_URL = 'https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite';
const FACE_DETECT_EVERY_N_FRAMES = 2;
const FACE_BOX_SMOOTH_ALPHA = 0.35;
const FACE_LOST_GRACE_MS = 450;
const FACE_CROP_PAD_RATIO = 0.15;

const EMA_ALPHA = 0.25;
const AUDIO_SILENCE_THRESHOLD = 4.0;
const AUDIO_SILENCE_GRACE_FRAMES = 12;

function isLiveStreamMode() {
  return state.mode === 'camera' || state.mode === 'upload' || state.mode === 'tab';
}

const state = {
  mode: 'demo-real',
  running: true,
  showROI: true,
  roiPreset: 'standard',
  detectionProfile: 'balanced',
  sensitivity: 1.0,
  stream: null,
  audioCtx: null,
  analyser: null,
  audioSource: null,
  mediaElSource: null,
  mediaElAnalyser: null,
  onnxSession: null,
  onnxStatus: 'idle',
  visualModelBytes: null,
  onnxBusy: false,
  onnxInferFrame: 0,
  onnxRealProb: null,
  onnxFakeProb: null,
  audioOnnxSession: null,
  audioOnnxStatus: 'idle',
  audioModelBytes: null,
  audioOnnxBusy: false,
  audioOnnxInferFrame: 0,
  onnxAudioRealProb: null,
  onnxAudioFakeProb: null,
  smoothOnnxAudioRealProb: null,
  audioMelRing: [],
  melMapCache: null,
  faceDetector: null,
  faceDetectorStatus: 'idle',
  faceDetectFrame: 0,
  lastVideoTimestampMs: -1,
  rawFaceNorm: null,
  trackedFaceNorm: null,
  prevFaceCenter: null,
  faceDetected: false,
  lastFaceSeenMs: 0,
  prevLapVar: null,
  lapDeltas: [],
  smoothOnnxRealProb: null,
  smoothRppgScore: null,
  smoothAudioScore: null,
  smoothTrustScore: null,
  silentAudioFrames: 0,
  audioActive: true,
  lastDisplayMags: [],
  rawR: [],
  rawG: [],
  rawB: [],
  pulseBuf: new Array(WINDOW_SIZE).fill(0),
  audioSpec: new Array(AUDIO_BINS).fill(0),
  metrics: {
    bpm: 74, snrDb: 4.8, laplacianVar: 1900, audioHfRatio: 0.50,
    rppgScore: 90, textureScore: 88, audioScore: 85, trustScore: 88, fps: 30,
    onnxRealProb: null, onnxAudioRealProb: null, rawVisProb: null, rawAudProb: null,
    flickerIndex: 0, temporalScore: 85, detectionProfile: 'balanced',
    faceTracked: true, audioActive: true,
    audioSampleRate: null, verdictReason: 'All active signals consistent', redFlags: []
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
const onnxCanvas = document.createElement('canvas');
onnxCanvas.width = ONNX_INPUT_SIZE;
onnxCanvas.height = ONNX_INPUT_SIZE;
const onnxCtx = onnxCanvas.getContext('2d', { willReadFrequently: true });

function getActiveProfile() {
  return DETECTION_PROFILES[state.detectionProfile] || DETECTION_PROFILES.balanced;
}

function formatBytes(bytes) {
  if (!bytes || !Number.isFinite(bytes)) return 'size unknown';
  if (bytes >= 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
  return `${(bytes / 1024).toFixed(1)} KB`;
}

async function fetchModelSizeBytes(url) {
  try {
    const res = await fetch(url, { method: 'HEAD', cache: 'no-store' });
    const cl = parseInt(res.headers.get('Content-Length') || '', 10);
    return Number.isFinite(cl) && cl > 0 ? cl : null;
  } catch (_) {
    return null;
  }
}

function updateArchStatusBadge(text, variant = 'amber', tooltip = '') {
  const badge = document.getElementById('arch-status-badge');
  if (!badge) return;
  const styles = {
    emerald: 'text-[11px] px-2.5 py-0.5 rounded-full bg-emerald-500/15 text-emerald-300 border border-emerald-500/30',
    cyan: 'text-[11px] px-2.5 py-0.5 rounded-full bg-cyan-500/15 text-cyan-300 border border-cyan-500/30',
    amber: 'text-[11px] px-2.5 py-0.5 rounded-full bg-amber-500/10 text-amber-300 border border-amber-500/30'
  };
  badge.className = styles[variant] || styles.amber;
  badge.textContent = text;
  badge.title = tooltip || text;
}

function refreshArchStatusBadge() {
  const hasVisual = state.onnxStatus === 'loaded';
  const hasAudio = state.audioOnnxStatus === 'loaded';
  const parts = [];
  if (hasVisual) parts.push(`Visual ${ONNX_MODEL_VERSION} (${formatBytes(state.visualModelBytes)})`);
  if (hasAudio) parts.push(`Audio ${ONNX_MODEL_VERSION} (${formatBytes(state.audioModelBytes)})`);
  const tooltip = parts.length > 0 ? parts.join(' | ') : 'Heuristic DSP mode (no ONNX model loaded)';
  if (hasVisual && hasAudio) {
    updateArchStatusBadge('Dual-ONNX Loaded', 'emerald', tooltip);
  } else if (hasVisual) {
    updateArchStatusBadge('Visual ONNX Loaded', 'emerald', tooltip);
  } else if (hasAudio) {
    updateArchStatusBadge('Audio ONNX Loaded', 'cyan', tooltip);
  } else {
    updateArchStatusBadge('Heuristic Mode', 'amber', tooltip);
  }
}

async function loadOnnxModel() {
  if (state.onnxSession || state.onnxStatus === 'loading' || state.onnxStatus === 'fallback') return;
  if (typeof ort === 'undefined') {
    state.onnxStatus = 'fallback';
    refreshArchStatusBadge();
    return;
  }
  state.onnxStatus = 'loading';
  try {
    if (ort.env && ort.env.wasm) {
      ort.env.wasm.wasmPaths = ORT_WASM_CDN;
    }
    const [session, bytes] = await Promise.all([
      ort.InferenceSession.create(ONNX_MODEL_URL, { executionProviders: ['wasm'] }),
      fetchModelSizeBytes(ONNX_MODEL_URL)
    ]);
    state.onnxSession = session;
    state.visualModelBytes = bytes;
    state.onnxStatus = 'loaded';
    refreshArchStatusBadge();
    showToast(`MobileNetV3 visual ONNX ${ONNX_MODEL_VERSION} loaded (${formatBytes(bytes)}).`, 'success');
  } catch (err) {
    console.warn('PulseGuard visual ONNX load failed, using fallback:', err);
    state.onnxSession = null;
    state.onnxStatus = 'fallback';
    refreshArchStatusBadge();
  }
}

async function loadAudioOnnxModel() {
  if (state.audioOnnxSession || state.audioOnnxStatus === 'loading' || state.audioOnnxStatus === 'fallback') return;
  if (typeof ort === 'undefined') {
    state.audioOnnxStatus = 'fallback';
    refreshArchStatusBadge();
    return;
  }
  state.audioOnnxStatus = 'loading';
  try {
    if (ort.env && ort.env.wasm) {
      ort.env.wasm.wasmPaths = ORT_WASM_CDN;
    }
    const [session, bytes] = await Promise.all([
      ort.InferenceSession.create(AUDIO_ONNX_MODEL_URL, { executionProviders: ['wasm'] }),
      fetchModelSizeBytes(AUDIO_ONNX_MODEL_URL)
    ]);
    state.audioOnnxSession = session;
    state.audioModelBytes = bytes;
    state.audioOnnxStatus = 'loaded';
    refreshArchStatusBadge();
    showToast(`Audio spoof ONNX ${ONNX_MODEL_VERSION} loaded (${formatBytes(bytes)}).`, 'success');
  } catch (err) {
    console.warn('PulseGuard audio ONNX load failed, using Web Audio heuristic:', err);
    state.audioOnnxSession = null;
    state.audioOnnxStatus = 'fallback';
    refreshArchStatusBadge();
  }
}

function hzToMel(hz) {
  return 2595 * Math.log10(1 + hz / 700);
}

function melToHz(mel) {
  return 700 * (Math.pow(10, mel / 2595) - 1);
}

function getMelMap(numFftBins, sampleRate) {
  const key = `${numFftBins}_${sampleRate}_${AUDIO_MAX_FREQ_HZ}`;
  if (state.melMapCache && state.melMapCache.key === key) return state.melMapCache.filters;

  const nyquist = sampleRate * 0.5;
  const fMax = Math.min(AUDIO_MAX_FREQ_HZ, nyquist);
  const melMin = hzToMel(0);
  const melMax = hzToMel(fMax);

  const melPoints = new Float64Array(AUDIO_MEL_BINS + 2);
  for (let i = 0; i < AUDIO_MEL_BINS + 2; i++) {
    melPoints[i] = melToHz(melMin + ((melMax - melMin) * i) / (AUDIO_MEL_BINS + 1));
  }

  const filters = new Array(AUDIO_MEL_BINS);
  for (let m = 0; m < AUDIO_MEL_BINS; m++) {
    const fLeft = melPoints[m];
    const fCenter = melPoints[m + 1];
    const fRight = melPoints[m + 2];
    const leftSpan = Math.max(fCenter - fLeft, 1e-6);
    const rightSpan = Math.max(fRight - fCenter, 1e-6);
    const indices = [];
    const weights = [];
    let weightSum = 0;

    for (let k = 0; k < numFftBins; k++) {
      const hz = (k * nyquist) / numFftBins;
      if (hz > fMax) break;
      let w = 0;
      if (hz >= fLeft && hz <= fCenter) {
        w = (hz - fLeft) / leftSpan;
      } else if (hz > fCenter && hz <= fRight) {
        w = (fRight - hz) / rightSpan;
      }
      if (w > 0) {
        indices.push(k);
        weights.push(w);
        weightSum += w;
      }
    }

    if (indices.length === 0) {
      const nearest = Math.max(0, Math.min(numFftBins - 1, Math.round((fCenter / nyquist) * numFftBins)));
      indices.push(nearest);
      weights.push(1);
      weightSum = 1;
    }

    for (let j = 0; j < weights.length; j++) weights[j] /= weightSum;
    filters[m] = { indices, weights };
  }

  state.melMapCache = { key, filters };
  return filters;
}

function pushAudioMelFrame(rawFloatDb) {
  const sr = (state.audioCtx && state.audioCtx.sampleRate) ? state.audioCtx.sampleRate : 48000;
  const filters = getMelMap(rawFloatDb.length, sr);
  const frame = new Float32Array(AUDIO_MEL_BINS);

  for (let m = 0; m < AUDIO_MEL_BINS; m++) {
    const { indices, weights } = filters[m];
    let power = 0;
    for (let j = 0; j < indices.length; j++) {
      const db = Number.isFinite(rawFloatDb[indices[j]]) ? rawFloatDb[indices[j]] : -100;
      const clampedDb = Math.max(-100, Math.min(0, db));
      power += Math.pow(10, clampedDb / 10) * weights[j];
    }
    const melDb = 10 * Math.log10(Math.max(power, 1e-10));
    frame[m] = melDb;
  }

  state.audioMelRing.push(frame);
  if (state.audioMelRing.length > AUDIO_MEL_FRAMES) state.audioMelRing.shift();
}

async function runAudioOnnxInference() {
  if (!state.audioOnnxSession || state.audioOnnxBusy) return;
  if (!isLiveStreamMode()) return;
  if (!state.audioActive || state.audioMelRing.length < AUDIO_ONNX_MIN_FRAMES) return;

  state.audioOnnxBusy = true;
  try {
    const tensorData = new Float32Array(AUDIO_MEL_BINS * AUDIO_MEL_FRAMES);
    const frameCount = state.audioMelRing.length;
    const offset = AUDIO_MEL_FRAMES - frameCount;
    let maxDb = -Infinity;
    for (let t = 0; t < frameCount; t++) {
      const frame = state.audioMelRing[t];
      for (let m = 0; m < AUDIO_MEL_BINS; m++) {
        if (frame[m] > maxDb) maxDb = frame[m];
      }
    }
    if (!Number.isFinite(maxDb)) maxDb = -80;

    for (let t = 0; t < frameCount; t++) {
      const frame = state.audioMelRing[t];
      const col = offset + t;
      for (let m = 0; m < AUDIO_MEL_BINS; m++) {
        const relDb = frame[m] - maxDb;
        tensorData[m * AUDIO_MEL_FRAMES + col] = Math.min(1, Math.max(0, (relDb + 80) / 80));
      }
    }

    const inputTensor = new ort.Tensor('float32', tensorData, [1, 1, AUDIO_MEL_BINS, AUDIO_MEL_FRAMES]);
    const inputName = (state.audioOnnxSession.inputNames && state.audioOnnxSession.inputNames[0]) || 'mel_spec';
    const outputName = (state.audioOnnxSession.outputNames && state.audioOnnxSession.outputNames[0]) || 'logits';
    const results = await state.audioOnnxSession.run({ [inputName]: inputTensor });
    const out = results[outputName];
    if (out && out.data && out.data.length >= 2) {
      const [fakeProb, realProb] = softmax2(out.data);
      state.onnxAudioFakeProb = fakeProb;
      state.onnxAudioRealProb = realProb;
      state.smoothOnnxAudioRealProb = emaSmooth(state.smoothOnnxAudioRealProb, realProb, EMA_ALPHA);
    }
  } catch (err) {
    console.warn('PulseGuard audio ONNX inference error:', err);
  } finally {
    state.audioOnnxBusy = false;
  }
}

function softmax2(logits) {
  const l0 = Number(logits[0]) || 0;
  const l1 = Number(logits[1]) || 0;
  const maxVal = Math.max(l0, l1);
  const e0 = Math.exp(l0 - maxVal);
  const e1 = Math.exp(l1 - maxVal);
  const sum = e0 + e1;
  return [e0 / sum, e1 / sum];
}

async function loadFaceDetector() {
  if (state.faceDetector || state.faceDetectorStatus === 'loading' || state.faceDetectorStatus === 'fallback') return;
  state.faceDetectorStatus = 'loading';
  try {
    const mp = window.MediaPipeVision || (window.mediaPipeReady ? await window.mediaPipeReady : null);
    if (!mp || !mp.FilesetResolver || !mp.FaceDetector) {
      throw new Error('MediaPipe Tasks Vision module unavailable.');
    }
    const vision = await mp.FilesetResolver.forVisionTasks(MEDIAPIPE_WASM_URL);
    try {
      state.faceDetector = await mp.FaceDetector.createFromOptions(vision, {
        baseOptions: { modelAssetPath: MEDIAPIPE_FACE_MODEL_URL, delegate: 'GPU' },
        runningMode: 'VIDEO',
        minDetectionConfidence: 0.45
      });
    } catch (_) {
      state.faceDetector = await mp.FaceDetector.createFromOptions(vision, {
        baseOptions: { modelAssetPath: MEDIAPIPE_FACE_MODEL_URL, delegate: 'CPU' },
        runningMode: 'VIDEO',
        minDetectionConfidence: 0.45
      });
    }
    state.faceDetectorStatus = 'loaded';
    showToast('MediaPipe face tracking active.', 'success');
  } catch (err) {
    console.warn('PulseGuard face detector load failed, falling back to static ROI box:', err);
    state.faceDetector = null;
    state.faceDetectorStatus = 'fallback';
  }
}

function updateTrackedFaceBox(video, nowMs) {
  if (state.faceDetectorStatus !== 'loaded' || !state.faceDetector) {
    state.rawFaceNorm = null;
    state.trackedFaceNorm = null;
    state.faceDetected = false;
    return;
  }

  state.faceDetectFrame++;
  if (state.faceDetectFrame % FACE_DETECT_EVERY_N_FRAMES === 0) {
    try {
      const vw = video.videoWidth;
      const vh = video.videoHeight;
      if (vw > 0 && vh > 0) {
        const ts = Math.max(nowMs, state.lastVideoTimestampMs + 1);
        state.lastVideoTimestampMs = ts;
        const result = state.faceDetector.detectForVideo(video, ts);
        const detections = (result && result.detections) ? result.detections : [];
        if (detections.length > 0) {
          let bestBox = null;
          let bestArea = 0;
          for (const det of detections) {
            const bb = det.boundingBox;
            if (!bb) continue;
            const area = bb.width * bb.height;
            if (area > bestArea) { bestArea = area; bestBox = bb; }
          }
          if (bestBox) {
            const nx = Math.max(0, Math.min(1, bestBox.originX / vw));
            const ny = Math.max(0, Math.min(1, bestBox.originY / vh));
            const nw = Math.max(0.02, Math.min(1 - nx, bestBox.width / vw));
            const nh = Math.max(0.02, Math.min(1 - ny, bestBox.height / vh));
            state.rawFaceNorm = { x: nx, y: ny, w: nw, h: nh };
            state.lastFaceSeenMs = nowMs;
            state.faceDetected = true;
          }
        } else if (nowMs - state.lastFaceSeenMs > FACE_LOST_GRACE_MS) {
          state.rawFaceNorm = null;
          state.trackedFaceNorm = null;
          state.faceDetected = false;
        }
      }
    } catch (err) {
      console.warn('PulseGuard face detection error:', err);
    }
  }

  if (state.rawFaceNorm && state.faceDetected) {
    if (!state.trackedFaceNorm) {
      state.trackedFaceNorm = { ...state.rawFaceNorm };
    } else {
      state.trackedFaceNorm = {
        x: emaSmooth(state.trackedFaceNorm.x, state.rawFaceNorm.x, FACE_BOX_SMOOTH_ALPHA),
        y: emaSmooth(state.trackedFaceNorm.y, state.rawFaceNorm.y, FACE_BOX_SMOOTH_ALPHA),
        w: emaSmooth(state.trackedFaceNorm.w, state.rawFaceNorm.w, FACE_BOX_SMOOTH_ALPHA),
        h: emaSmooth(state.trackedFaceNorm.h, state.rawFaceNorm.h, FACE_BOX_SMOOTH_ALPHA)
      };
    }
  }
}

function normToPixelBox(normBox, w, h) {
  if (!normBox) return null;
  return { x: normBox.x * w, y: normBox.y * h, w: normBox.w * w, h: normBox.h * h };
}

function preprocessVideoForOnnx(video, faceNorm) {
  const vw = video.videoWidth;
  const vh = video.videoHeight;
  let sx = 0, sy = 0, sWidth = vw, sHeight = vh;

  if (faceNorm && faceNorm.w > 0.02 && faceNorm.h > 0.02) {
    const fw = faceNorm.w * vw;
    const fh = faceNorm.h * vh;
    const cx = (faceNorm.x + faceNorm.w * 0.5) * vw;
    const cy = (faceNorm.y + faceNorm.h * 0.5) * vh;
    const side = Math.min(Math.max(fw, fh) * (1 + FACE_CROP_PAD_RATIO * 2), vw, vh);
    sx = Math.min(Math.max(0, cx - side * 0.5), vw - side);
    sy = Math.min(Math.max(0, cy - side * 0.5), vh - side);
    sWidth = side;
    sHeight = side;
  } else {
    const side = Math.min(vw, vh) * 0.85;
    sx = (vw - side) * 0.5;
    sy = (vh - side) * 0.5;
    sWidth = side;
    sHeight = side;
  }

  onnxCtx.drawImage(video, sx, sy, sWidth, sHeight, 0, 0, ONNX_INPUT_SIZE, ONNX_INPUT_SIZE);
  const rgba = onnxCtx.getImageData(0, 0, ONNX_INPUT_SIZE, ONNX_INPUT_SIZE).data;
  const area = ONNX_INPUT_SIZE * ONNX_INPUT_SIZE;
  const tensorData = new Float32Array(3 * area);
  for (let i = 0; i < area; i++) {
    const p = i * 4;
    tensorData[i] = (rgba[p] / 255 - ONNX_MEAN[0]) / ONNX_STD[0];
    tensorData[area + i] = (rgba[p + 1] / 255 - ONNX_MEAN[1]) / ONNX_STD[1];
    tensorData[2 * area + i] = (rgba[p + 2] / 255 - ONNX_MEAN[2]) / ONNX_STD[2];
  }
  return tensorData;
}

async function runOnnxInference() {
  if (!state.onnxSession || state.onnxBusy) return;
  if (!isLiveStreamMode()) return;
  if (videoEl.readyState < 2 || !videoEl.videoWidth || !videoEl.videoHeight) return;
  if (state.faceDetectorStatus === 'loaded' && !state.faceDetected) return;

  state.onnxBusy = true;
  try {
    const inputData = preprocessVideoForOnnx(videoEl, state.trackedFaceNorm);
    const inputTensor = new ort.Tensor('float32', inputData, [1, 3, ONNX_INPUT_SIZE, ONNX_INPUT_SIZE]);
    const inputName = (state.onnxSession.inputNames && state.onnxSession.inputNames[0]) || 'input';
    const outputName = (state.onnxSession.outputNames && state.onnxSession.outputNames[0]) || 'logits';
    const results = await state.onnxSession.run({ [inputName]: inputTensor });
    const out = results[outputName];
    if (out && out.data && out.data.length >= 2) {
      const [fakeProb, realProb] = softmax2(out.data);
      state.onnxFakeProb = fakeProb;
      state.onnxRealProb = realProb;
      state.smoothOnnxRealProb = emaSmooth(state.smoothOnnxRealProb, realProb, EMA_ALPHA);
    }
  } catch (err) {
    console.warn('PulseGuard ONNX inference error:', err);
  } finally {
    state.onnxBusy = false;
  }
}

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

function drawROIOverlays(ctx, w, h, trustScore, faceBox = null) {
  if (!state.showROI) return;
  const prof = getActiveProfile();
  const color = trustScore >= prof.authMin ? '#34d399' : trustScore >= prof.uncertainMin ? '#fbbf24' : '#fb7185';
  if (faceBox) {
    ctx.save();
    ctx.strokeStyle = 'rgba(34, 211, 238, 0.55)';
    ctx.lineWidth = 1.5;
    ctx.setLineDash([6, 4]);
    ctx.strokeRect(faceBox.x, faceBox.y, faceBox.w, faceBox.h);
    ctx.restore();
  }
  const rois = getROIs(w, h, state.roiPreset, faceBox);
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

function drawNoFaceOverlay(ctx, w, h) {
  ctx.save();
  ctx.font = '700 13px JetBrains Mono, monospace';
  const label = 'No Face Tracked';
  const tw = ctx.measureText(label).width;
  const bx = (w - tw) * 0.5 - 14;
  const by = 18;
  ctx.fillStyle = 'rgba(2, 6, 23, 0.88)';
  ctx.strokeStyle = 'rgba(251, 191, 36, 0.75)';
  ctx.lineWidth = 1.5;
  ctx.fillRect(bx, by, tw + 28, 30);
  ctx.strokeRect(bx, by, tw + 28, 30);
  ctx.fillStyle = '#fbbf24';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillText(label, w * 0.5, by + 15);
  ctx.restore();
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
  state.onnxInferFrame = 0;
  state.onnxRealProb = null;
  state.onnxFakeProb = null;
  state.audioOnnxInferFrame = 0;
  state.onnxAudioRealProb = null;
  state.onnxAudioFakeProb = null;
  state.smoothOnnxAudioRealProb = null;
  state.audioMelRing = [];
  state.faceDetectFrame = 0;
  state.rawFaceNorm = null;
  state.trackedFaceNorm = null;
  state.prevFaceCenter = null;
  state.faceDetected = false;
  state.lastFaceSeenMs = 0;
  state.prevLapVar = null;
  state.lapDeltas = [];
  state.smoothOnnxRealProb = null;
  state.smoothRppgScore = null;
  state.smoothAudioScore = null;
  state.smoothTrustScore = null;
  state.silentAudioFrames = 0;
  state.audioActive = true;
  state.lastDisplayMags = [];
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
  } else if (newMode === 'tab') {
    overlaySrc.textContent = 'MODE: SCAN TAB';
    if (!navigator.mediaDevices || !navigator.mediaDevices.getDisplayMedia) {
      showToast('Tab/screen capture is not supported in this browser.', 'error');
      setMode('demo-real');
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getDisplayMedia({
        video: true,
        audio: true
      });
      state.stream = stream;
      const vTrack = stream.getVideoTracks()[0];
      if (vTrack) {
        vTrack.onended = () => {
          if (state.mode === 'tab') {
            showToast('Tab sharing ended. Returned to Demo mode.', 'info');
            setMode('demo-real');
          }
        };
      }
      videoEl.srcObject = stream;
      await videoEl.play();
      if (stream.getAudioTracks().length > 0) {
        attachStreamAudio(stream);
        audioStatus.textContent = 'Tab Audio FFT';
        showToast('Scanning live tab video and audio locally.', 'success');
      } else {
        state.analyser = null;
        state.audioActive = false;
        audioStatus.textContent = 'No Audio (Excluded)';
        showToast('No tab audio shared. Scanning Visual + rPPG only.', 'warn');
      }
      updateStatusBadge('Live Tab Scan Active', 'cyan');
    } catch (err) {
      showToast('Tab capture cancelled or permission denied. Returned to Demo mode.', 'warn');
      setMode('demo-real');
    }
  }
}

function attachStreamAudio(stream) {
  try {
    if (!state.audioCtx) state.audioCtx = new (window.AudioContext || window.webkitAudioContext)();
    if (state.audioCtx.state === 'suspended') state.audioCtx.resume();
    state.analyser = state.audioCtx.createAnalyser();
    state.analyser.fftSize = AUDIO_ANALYSER_FFT_SIZE;
    state.audioSource = state.audioCtx.createMediaStreamSource(stream);
    state.audioSource.connect(state.analyser);
  } catch (_) {}
}

function attachMediaElementAudio(el) {
  try {
    if (!state.audioCtx) state.audioCtx = new (window.AudioContext || window.webkitAudioContext)();
    if (state.audioCtx.state === 'suspended') state.audioCtx.resume();
    if (!state.mediaElSource) state.mediaElSource = state.audioCtx.createMediaElementSource(el);
    if (!state.mediaElAnalyser) {
      state.mediaElAnalyser = state.audioCtx.createAnalyser();
      state.mediaElAnalyser.fftSize = AUDIO_ANALYSER_FFT_SIZE;
      state.mediaElSource.connect(state.mediaElAnalyser);
      state.mediaElAnalyser.connect(state.audioCtx.destination);
    }
    state.analyser = state.mediaElAnalyser;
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
  const isLiveMode = isLiveStreamMode();

  let dispFaceBox = null;
  let procFaceBox = null;

  if (!isLiveMode) {
    state.demoTime += 0.033;
    renderSyntheticFace(displayCtx, dw, dh, state.demoTime, state.mode === 'demo-fake');
    procCtx.drawImage(displayCanvas, 0, 0, pw, ph);
  } else if (videoEl.readyState >= 2) {
    displayCtx.drawImage(videoEl, 0, 0, dw, dh);
    procCtx.drawImage(videoEl, 0, 0, pw, ph);
    updateTrackedFaceBox(videoEl, now);
    dispFaceBox = normToPixelBox(state.trackedFaceNorm, dw, dh);
    procFaceBox = normToPixelBox(state.trackedFaceNorm, pw, ph);

    const trackerActive = state.faceDetectorStatus === 'loaded';
    if (trackerActive && !state.faceDetected) {
      drawNoFaceOverlay(displayCtx, dw, dh);
      document.getElementById('overlay-bpm').textContent = 'HR: -- BPM';
      state.prevLapVar = null;
      state.prevFaceCenter = null;
      state.metrics.faceTracked = false;
      return;
    }
    state.metrics.faceTracked = true;

    state.onnxInferFrame++;
    if (state.onnxSession && state.onnxInferFrame % ONNX_INFER_EVERY_N_FRAMES === 0) {
      runOnnxInference();
    }
  } else {
    displayCtx.fillStyle = '#020617';
    displayCtx.fillRect(0, 0, dw, dh);
    return;
  }

  const imgData = procCtx.getImageData(0, 0, pw, ph);
  const { avgR, avgG, avgB, lapVar } = analyzeROIFrame(imgData, pw, ph, state.roiPreset, procFaceBox);

  let flickerIndex = 0;
  let temporalScore = 85;
  if (isLiveMode) {
    let faceStable = true;
    if (state.trackedFaceNorm) {
      const cx = state.trackedFaceNorm.x + state.trackedFaceNorm.w * 0.5;
      const cy = state.trackedFaceNorm.y + state.trackedFaceNorm.h * 0.5;
      if (state.prevFaceCenter) {
        const shift = Math.hypot(cx - state.prevFaceCenter.x, cy - state.prevFaceCenter.y);
        if (shift > FACE_JUMP_RESET_DIST) {
          faceStable = false;
          state.prevLapVar = null;
        }
      }
      state.prevFaceCenter = { x: cx, y: cy };
    }
    if (faceStable && state.prevLapVar !== null) {
      state.lapDeltas.push(lapVar - state.prevLapVar);
      if (state.lapDeltas.length > LAP_DELTA_MAX_SAMPLES) state.lapDeltas.shift();
    }
    state.prevLapVar = lapVar;
    const flick = computeTemporalFlicker(state.lapDeltas);
    flickerIndex = flick.flickerIndex;
    temporalScore = flick.temporalScore;
  }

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
  state.lastDisplayMags = displayMags;

  const avgBandMag = bandCount > 0 ? totalBandMag / bandCount : 1e-6;
  const snrDb = 10 * Math.log10(Math.max(peakMag / Math.max(avgBandMag, 1e-6), 0.1));
  const estBpm = Math.round(((peakIdx * SAMPLE_RATE) / WINDOW_SIZE) * 60) || 0;

  let hfEnergy = 0, lfEnergy = 0, totalAudioEnergy = 0, audioFlatness = 0;
  if (state.analyser && isLiveMode) {
    const rawAudio = new Uint8Array(state.analyser.frequencyBinCount);
    const rawFloatDb = new Float32Array(state.analyser.frequencyBinCount);
    state.analyser.getByteFrequencyData(rawAudio);
    state.analyser.getFloatFrequencyData(rawFloatDb);
    const sr = (state.audioCtx && state.audioCtx.sampleRate) ? state.audioCtx.sampleRate : 48000;
    const nyquist = sr * 0.5;
    const maxBin = Math.min(rawAudio.length, Math.max(AUDIO_BINS, Math.floor((12000 / nyquist) * rawAudio.length)));
    const step = Math.max(1, maxBin / AUDIO_BINS);
    for (let i = 0; i < AUDIO_BINS; i++) {
      const v = rawAudio[Math.min(rawAudio.length - 1, Math.floor(i * step))] || 0;
      state.audioSpec[i] = v;
      totalAudioEnergy += v;
      if (i < AUDIO_BINS / 2) lfEnergy += v; else hfEnergy += v;
    }
    const avgAudioEnergy = totalAudioEnergy / AUDIO_BINS;
    const noAudioTrack = (state.mode === 'upload' && videoEl.audioTracks && videoEl.audioTracks.length === 0)
      || (state.mode === 'tab' && state.stream && state.stream.getAudioTracks().length === 0);
    if (noAudioTrack || avgAudioEnergy < AUDIO_SILENCE_THRESHOLD) {
      state.silentAudioFrames++;
      if (noAudioTrack || state.silentAudioFrames >= AUDIO_SILENCE_GRACE_FRAMES) {
        state.audioActive = false;
      }
    } else {
      state.silentAudioFrames = 0;
      state.audioActive = true;
      audioFlatness = computeSpectralFlatness(rawFloatDb, sr, 300, 7500);
      pushAudioMelFrame(rawFloatDb);
      state.audioOnnxInferFrame++;
      if (state.audioOnnxSession && state.audioOnnxInferFrame % AUDIO_ONNX_INFER_EVERY_N_FRAMES === 0) {
        runAudioOnnxInference();
      }
    }
  } else if (isLiveMode) {
    state.audioActive = false;
    state.audioSpec.fill(0);
  } else {
    state.audioActive = true;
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

  let rppgScore = isLiveMode
    ? Math.min(100, Math.max(5, ((snrDb - 0.8) / 2.2) * 100))
    : Math.min(100, Math.max(8, ((snrDb - 1.0) / 5.2) * 100));
  let textureScore = Math.min(100, Math.max(10, (lapVar / 90) * 100));
  let audioScore = Math.min(100, Math.max(10, (audioHfRatio / 0.32) * 100));
  if (isLiveMode && state.audioActive) {
    const flatnessPenalty = audioFlatness > 0.55
      ? Math.min(45, (audioFlatness - 0.55) * 100)
      : (audioFlatness < 0.008 ? 18 : 0);
    audioScore = Math.min(100, Math.max(10, audioScore - flatnessPenalty));
  }

  const usingOnnx = isLiveMode && state.smoothOnnxRealProb !== null;
  if (usingOnnx) {
    textureScore = Math.min(100, Math.max(1, state.smoothOnnxRealProb * 100 * 0.88 + temporalScore * 0.12));
  } else if (isLiveMode) {
    textureScore = Math.min(100, Math.max(10, textureScore * 0.80 + temporalScore * 0.20));
  }

  const usingAudioOnnx = isLiveMode && state.audioActive && state.smoothOnnxAudioRealProb !== null;
  if (usingAudioOnnx) {
    audioScore = Math.min(100, Math.max(1, state.smoothOnnxAudioRealProb * 100 * 0.80 + audioScore * 0.20));
  }

  if (state.mode === 'demo-fake') {
    rppgScore = Math.min(rppgScore, 34);
    textureScore = Math.min(textureScore, 38);
    audioScore = Math.min(audioScore, 28);
  }

  let wRppg = 0.45, wVisual = 0.30, wAudio = 0.25, wTemporal = 0.0;
  if (isLiveMode) {
    state.smoothRppgScore = emaSmooth(state.smoothRppgScore, rppgScore, EMA_ALPHA);
    rppgScore = state.smoothRppgScore;
    if (state.audioActive) {
      state.smoothAudioScore = emaSmooth(state.smoothAudioScore, audioScore, EMA_ALPHA);
      audioScore = state.smoothAudioScore;
      wRppg = 0.60;
      wVisual = 0.20;
      wAudio = 0.10;
      wTemporal = 0.10;
    } else {
      wRppg = 0.70;
      wVisual = 0.20;
      wAudio = 0.0;
      wTemporal = 0.10;
    }
  }

  const rawTrust = isLiveMode
    ? (rppgScore * wRppg + textureScore * wVisual + temporalScore * wTemporal + (state.audioActive ? audioScore * wAudio : 0))
    : (rppgScore * wRppg + textureScore * wVisual + audioScore * wAudio);
  let adjustedTrust = Math.min(99, Math.max(3, rawTrust / (0.85 + state.sensitivity * 0.15)));

  const profile = getActiveProfile();
  const redFlags = [];
  let verdictReason = 'All active signals consistent';
  let hardCap = 99;
  if (isLiveMode) {
    const activeMods = [];
    if (state.rawR.length >= 48) {
      activeMods.push({ name: 'rPPG Pulse', prob: rppgScore / 100 });
    }
    activeMods.push({
      name: usingOnnx ? 'Visual ONNX' : 'Spatial Texture',
      prob: usingOnnx ? state.smoothOnnxRealProb : textureScore / 100
    });
    if (state.audioActive) {
      activeMods.push({
        name: usingAudioOnnx ? 'Audio ONNX' : 'Audio Spectral',
        prob: usingAudioOnnx ? state.smoothOnnxAudioRealProb : audioScore / 100
      });
    }

    let strongAnomaly = false;
    const anomCap = Math.max(30, profile.uncertainMin - 4);
    if (usingOnnx && state.smoothOnnxRealProb < profile.strongAnomaly) {
      adjustedTrust = Math.min(adjustedTrust * 0.60, anomCap);
      hardCap = Math.min(hardCap, anomCap);
      strongAnomaly = true;
      redFlags.push('Visual ONNX high-confidence anomaly');
    }
    if (usingAudioOnnx && state.smoothOnnxAudioRealProb < profile.strongAnomaly) {
      adjustedTrust = Math.min(adjustedTrust * 0.62, anomCap + 1);
      hardCap = Math.min(hardCap, anomCap + 1);
      strongAnomaly = true;
      redFlags.push('Audio ONNX high-confidence anomaly');
    }

    const lowMods = activeMods.filter(mod => mod.prob < 0.42);
    if (!strongAnomaly && lowMods.length >= 2) {
      adjustedTrust = Math.min(adjustedTrust * 0.72, profile.uncertainMin - 2);
      hardCap = Math.min(hardCap, profile.uncertainMin - 2);
      redFlags.push(`Agreement risk: ${lowMods.map(mod => mod.name).join(' + ')}`);
    }

    // Saturated ONNX notice: high visual confidence cannot mask weak biological pulse (< 2.0 dB)
    const saturatedOnnxOverride = usingOnnx && state.smoothOnnxRealProb > 0.96 && state.rawR.length >= 64 && snrDb < 2.0;
    if (saturatedOnnxOverride) {
      adjustedTrust = Math.min(adjustedTrust, 43);
      hardCap = Math.min(hardCap, 43);
    }

    let highMod = null;
    let lowMod = null;
    for (const mod of activeMods) {
      if (mod.prob > 0.72 && (!highMod || mod.prob > highMod.prob)) highMod = mod;
      if (mod.prob < 0.35 && (!lowMod || mod.prob < lowMod.prob)) lowMod = mod;
    }

    const hasDisagreement = !strongAnomaly && lowMods.length < 2 && highMod && lowMod && highMod.name !== lowMod.name;
    if (!strongAnomaly && saturatedOnnxOverride) {
      verdictReason = 'Low biological pulse (rPPG SNR < 2.0 dB) despite high visual confidence';
    } else if (hasDisagreement) {
      adjustedTrust = Math.min(profile.authMin - 2, Math.max(profile.uncertainMin, adjustedTrust * 0.85));
      verdictReason = `Signal disagreement: ${highMod.name} vs ${lowMod.name}`;
    } else if (redFlags.length > 0) {
      verdictReason = `Flagged by: ${redFlags.join(', ')}`;
    }
    adjustedTrust = Math.min(99, Math.max(3, adjustedTrust));
  } else if (state.mode === 'demo-fake') {
    verdictReason = 'Synthetic deepfake demo profile active';
  }

  let trustScoreVal = isLiveMode
    ? (state.smoothTrustScore = emaSmooth(state.smoothTrustScore, adjustedTrust, EMA_ALPHA))
    : adjustedTrust;
  if (isLiveMode && hardCap < 99) {
    trustScoreVal = Math.min(trustScoreVal, hardCap);
  }
  const trustScore = Math.round(Math.min(99, Math.max(3, trustScoreVal)));

  if (isLiveMode && redFlags.length === 0
      && !verdictReason.startsWith('Signal disagreement:')
      && !verdictReason.startsWith('Low biological pulse')) {
    verdictReason = trustScore >= profile.authMin
      ? 'All active signals consistent'
      : 'Borderline confidence across active signals';
  }

  const qualityHints = [];
  if (isLiveMode) {
    if (state.faceDetectorStatus === 'loaded' && state.faceDetected && state.trackedFaceNorm) {
      if (state.trackedFaceNorm.w < 0.14 || state.trackedFaceNorm.h < 0.18) {
        qualityHints.push('Face too small - move closer');
      }
    }
    if (state.metrics.fps > 0 && state.metrics.fps < 12) {
      qualityHints.push('Low frame rate (<12 FPS)');
    }
    if (state.mode === 'tab' && !state.audioActive) {
      qualityHints.push('No tab audio shared');
    }
  }

  const audioSampleRate = (state.audioCtx && isLiveMode) ? state.audioCtx.sampleRate : null;
  state.metrics = {
    bpm: estBpm, snrDb: Number(snrDb.toFixed(1)), laplacianVar: Math.round(lapVar),
    audioHfRatio: state.audioActive || !isLiveMode ? Number(audioHfRatio.toFixed(2)) : 0,
    audioFlatness: isLiveMode && state.audioActive ? Number(audioFlatness.toFixed(4)) : null,
    rppgScore: Math.round(rppgScore),
    textureScore: Math.round(textureScore),
    audioScore: state.audioActive || !isLiveMode ? Math.round(audioScore) : null,
    trustScore, fps: state.metrics.fps,
    onnxRealProb: usingOnnx ? Number(state.smoothOnnxRealProb.toFixed(4)) : null,
    onnxAudioRealProb: usingAudioOnnx ? Number(state.smoothOnnxAudioRealProb.toFixed(4)) : null,
    rawVisProb: isLiveMode && state.onnxRealProb !== null ? Number(state.onnxRealProb.toFixed(4)) : null,
    rawAudProb: isLiveMode && state.audioActive && state.onnxAudioRealProb !== null ? Number(state.onnxAudioRealProb.toFixed(4)) : null,
    flickerIndex,
    temporalScore,
    detectionProfile: state.detectionProfile,
    audioSampleRate,
    faceTracked: !isLiveMode || state.faceDetectorStatus !== 'loaded' || state.faceDetected,
    audioActive: state.audioActive || !isLiveMode,
    qualityHints,
    redFlags,
    verdictReason,
    weights: {
      rppg: Math.round(wRppg * 100),
      visual: Math.round(wVisual * 100),
      audio: Math.round(wAudio * 100),
      temporal: Math.round(wTemporal * 100)
    }
  };

  if (state.frameCount % 25 === 0) {
    state.sessionLog.push({ ts: new Date().toISOString(), mode: state.mode, ...state.metrics });
    if (state.sessionLog.length > 120) state.sessionLog.shift();
  }

  drawROIOverlays(displayCtx, dw, dh, trustScore, dispFaceBox);
  updateUI(displayMags);
}

function updateUI(displayMags) {
  const m = state.metrics;
  const isLiveMode = isLiveStreamMode();
  document.getElementById('overlay-bpm').textContent = `HR: ${m.bpm || '--'} BPM`;
  document.getElementById('kpi-bpm').textContent = m.bpm || '--';
  document.getElementById('kpi-artifact').textContent = m.laplacianVar;
  document.getElementById('kpi-audio').textContent = m.audioActive ? m.audioHfRatio.toFixed(2) : 'N/A';
  document.getElementById('rppg-snr-badge').textContent = `SNR: ${m.snrDb.toFixed(1)} dB`;
  document.getElementById('factor-rppg').textContent = `${m.rppgScore}%`;
  document.getElementById('factor-texture').textContent = `${m.textureScore}%`;
  document.getElementById('factor-audio').textContent = m.audioActive && m.audioScore !== null ? `${m.audioScore}%` : 'N/A';
  document.getElementById('trust-score').textContent = `${m.trustScore}%`;

  if (m.weights) {
    const rLabel = document.getElementById('factor-rppg-label');
    const vLabel = document.getElementById('factor-texture-label');
    const aLabel = document.getElementById('factor-audio-label');
    if (rLabel) rLabel.textContent = `1. rPPG Pulse Score (${m.weights.rppg}%)`;
    if (vLabel) vLabel.textContent = m.onnxRealProb !== null
      ? `2. Visual ONNX Score (${m.weights.visual}%)`
      : `2. Spatial Texture Score (${m.weights.visual}%)`;
    if (aLabel) aLabel.textContent = !m.audioActive
      ? '3. Audio Spectral Score (Excluded)'
      : (m.onnxAudioRealProb !== null
        ? `3. Audio ONNX Score (${m.weights.audio}%)`
        : `3. Audio Spectral Score (${m.weights.audio}%)`);
  }

  if (isLiveMode) {
    const audioStatus = document.getElementById('audio-status');
    if (!m.audioActive) {
      audioStatus.textContent = 'No Audio (Excluded)';
    } else if (state.mode === 'camera') {
      audioStatus.textContent = 'Live Mic FFT';
    } else if (state.mode === 'tab') {
      audioStatus.textContent = 'Tab Audio FFT';
    } else if (state.mode === 'upload') {
      audioStatus.textContent = 'File Audio FFT';
    }
  }

  const telVis = document.getElementById('tel-vis-raw');
  const telAud = document.getElementById('tel-aud-raw');
  const telSnr = document.getElementById('tel-rppg-snr');
  const telFlk = document.getElementById('tel-flicker');
  const hintEl = document.getElementById('signal-quality-hint');
  if (telVis) telVis.textContent = m.rawVisProb !== null ? `${Math.round(m.rawVisProb * 100)}%` : 'N/A';
  if (telAud) telAud.textContent = m.rawAudProb !== null ? `${Math.round(m.rawAudProb * 100)}%` : 'N/A';
  if (telSnr) telSnr.textContent = `${m.snrDb.toFixed(1)} dB`;
  if (telFlk) telFlk.textContent = `${m.flickerIndex || 0}`;
  if (hintEl) {
    if (isLiveMode && m.qualityHints && m.qualityHints.length > 0) {
      hintEl.textContent = `Hint: ${m.qualityHints.join(' | ')}`;
      hintEl.className = 'text-[11px] text-amber-300/85 mt-1';
    } else {
      hintEl.textContent = '';
      hintEl.className = 'hidden text-[11px] text-amber-300/85 mt-1';
    }
  }

  const prof = getActiveProfile();
  const bar = document.getElementById('trust-bar');
  bar.style.width = `${m.trustScore}%`;
  const card = document.getElementById('verdict-card');
  const vLabel = document.getElementById('verdict-label');
  const vDesc = document.getElementById('verdict-desc');
  const vReason = document.getElementById('verdict-reason');

  if (m.trustScore >= prof.authMin) {
    card.className = 'glass-card rounded-2xl p-5 border-l-4 border-l-emerald-500 transition-colors';
    vLabel.textContent = 'AUTHENTIC';
    vLabel.className = 'text-2xl font-extrabold tracking-tight text-emerald-400 mt-0.5';
    vDesc.textContent = 'Consistent biological pulse periodicity & natural spectral energy.';
    bar.className = 'h-full bg-gradient-to-r from-emerald-500 to-cyan-400 rounded-full transition-all duration-300';
  } else if (m.trustScore >= prof.uncertainMin) {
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

  if (vReason) {
    const reasonText = m.verdictReason || 'All active signals consistent';
    vReason.textContent = reasonText;
    if (reasonText.startsWith('Flagged by:') || reasonText.startsWith('Low biological pulse')) {
      vReason.className = 'text-[11px] font-mono-tech text-rose-300 mt-1.5';
    } else if (reasonText.startsWith('Signal disagreement:')) {
      vReason.className = 'text-[11px] font-mono-tech text-amber-300 mt-1.5';
    } else if (m.trustScore >= prof.authMin) {
      vReason.className = 'text-[11px] font-mono-tech text-emerald-300/90 mt-1.5';
    } else if (state.mode === 'demo-fake') {
      vReason.className = 'text-[11px] font-mono-tech text-rose-300/90 mt-1.5';
    } else {
      vReason.className = 'text-[11px] font-mono-tech text-amber-300/90 mt-1.5';
    }
  }

  rppgChart.data.datasets[0].data = state.pulseBuf;
  rppgChart.data.datasets[0].borderColor = m.trustScore >= prof.authMin ? '#34d399' : m.trustScore >= prof.uncertainMin ? '#fbbf24' : '#fb7185';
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
document.getElementById('detection-profile').addEventListener('change', (e) => {
  state.detectionProfile = e.target.value;
  state.metrics.detectionProfile = state.detectionProfile;
  const prof = getActiveProfile();
  updateUI(state.lastDisplayMags);
  showToast(`Detection profile set to ${prof.label} (Auth >= ${prof.authMin}%, Risk < ${prof.uncertainMin}%).`, 'info');
});
document.getElementById('slider-sensitivity').addEventListener('input', (e) => {
  state.sensitivity = parseFloat(e.target.value);
  document.getElementById('sens-val').textContent = `${state.sensitivity.toFixed(1)}x`;
});

document.getElementById('btn-export').addEventListener('click', () => {
  const payload = {
    app: 'PulseGuard Edge v1.0', exportedAt: new Date().toISOString(),
    mode: state.mode, detectionProfile: state.detectionProfile,
    sensitivity: state.sensitivity, roiPreset: state.roiPreset,
    audioSampleRate: state.metrics.audioSampleRate,
    verdictReason: state.metrics.verdictReason,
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
  setTimeout(() => { loadOnnxModel(); loadAudioOnnxModel(); loadFaceDetector(); }, 0);
});
