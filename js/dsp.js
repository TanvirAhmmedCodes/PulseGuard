// PulseGuard DSP Module - rPPG (POS), Radix-2 FFT & Spatial Laplacian Forensics
const SAMPLE_RATE = 30;
const WINDOW_SIZE = 128;
const AUDIO_BINS = 32;

function radix2FFT(realIn) {
  const n = realIn.length;
  const re = new Float64Array(n);
  const im = new Float64Array(n);
  for (let i = 0; i < n; i++) re[i] = realIn[i];

  let j = 0;
  for (let i = 0; i < n; i++) {
    if (i < j) {
      const tr = re[i];
      re[i] = re[j];
      re[j] = tr;
    }
    let m = n >> 1;
    while (m >= 1 && j >= m) {
      j -= m;
      m >>= 1;
    }
    j += m;
  }

  for (let size = 2; size <= n; size <<= 1) {
    const half = size >> 1;
    const angle = (-2 * Math.PI) / size;
    const wReStep = Math.cos(angle);
    const wImStep = Math.sin(angle);
    for (let i = 0; i < n; i += size) {
      let wRe = 1, wIm = 0;
      for (let k = 0; k < half; k++) {
        const evenIdx = i + k;
        const oddIdx = evenIdx + half;
        const tRe = wRe * re[oddIdx] - wIm * im[oddIdx];
        const tIm = wRe * im[oddIdx] + wIm * re[oddIdx];
        re[oddIdx] = re[evenIdx] - tRe;
        im[oddIdx] = im[evenIdx] - tIm;
        re[evenIdx] += tRe;
        im[evenIdx] += tIm;
        const nextWRe = wRe * wReStep - wIm * wImStep;
        wIm = wRe * wImStep + wIm * wReStep;
        wRe = nextWRe;
      }
    }
  }

  const mags = new Float64Array(n / 2);
  for (let k = 0; k < n / 2; k++) {
    mags[k] = Math.sqrt(re[k] * re[k] + im[k] * im[k]);
  }
  return mags;
}

function computePOSSignal(rArr, gArr, bArr) {
  const n = rArr.length;
  if (n < 16) return new Array(WINDOW_SIZE).fill(0);

  let mr = 0, mg = 0, mb = 0;
  for (let i = 0; i < n; i++) {
    mr += rArr[i];
    mg += gArr[i];
    mb += bArr[i];
  }
  mr = (mr / n) || 1;
  mg = (mg / n) || 1;
  mb = (mb / n) || 1;

  const s1 = new Float64Array(n);
  const s2 = new Float64Array(n);
  let meanS1 = 0, meanS2 = 0;

  for (let i = 0; i < n; i++) {
    const rn = rArr[i] / mr;
    const gn = gArr[i] / mg;
    const bn = bArr[i] / mb;
    s1[i] = gn - bn;
    s2[i] = -2 * rn + gn + bn;
    meanS1 += s1[i];
    meanS2 += s2[i];
  }
  meanS1 /= n;
  meanS2 /= n;

  let v1 = 0, v2 = 0;
  for (let i = 0; i < n; i++) {
    s1[i] -= meanS1;
    s2[i] -= meanS2;
    v1 += s1[i] * s1[i];
    v2 += s2[i] * s2[i];
  }
  const std1 = Math.sqrt(v1 / n) || 1e-6;
  const std2 = Math.sqrt(v2 / n) || 1e-6;
  const alpha = std1 / std2;

  const out = new Array(WINDOW_SIZE).fill(0);
  const offset = WINDOW_SIZE - n;
  let sumH = 0, sumH2 = 0;
  for (let i = 0; i < n; i++) {
    const h = s1[i] + alpha * s2[i];
    out[offset + i] = h;
    sumH += h;
  }
  const meanH = sumH / n;
  for (let i = 0; i < n; i++) {
    const v = out[offset + i] - meanH;
    out[offset + i] = v;
    sumH2 += v * v;
  }
  const stdH = Math.sqrt(sumH2 / n) || 1e-6;
  for (let i = 0; i < n; i++) {
    const w = 0.5 * (1 - Math.cos((2 * Math.PI * i) / (n - 1)));
    out[offset + i] = (out[offset + i] / stdH) * w;
  }
  return out;
}

function emaSmooth(prev, next, alpha = 0.2) {
  if (prev === null || prev === undefined || Number.isNaN(prev)) return next;
  return prev + alpha * (next - prev);
}

function computeTemporalFlicker(lapDeltas) {
  if (!lapDeltas || lapDeltas.length < 6) {
    return { flickerIndex: 0, temporalScore: 85 };
  }
  let sumAbs = 0;
  let sum2 = 0;
  for (let i = 0; i < lapDeltas.length; i++) {
    const d = lapDeltas[i];
    sumAbs += Math.abs(d);
    sum2 += d * d;
  }
  const n = lapDeltas.length;
  const meanAbs = sumAbs / n;
  const rms = Math.sqrt(sum2 / n);
  const flickerIndex = Math.round(rms);
  const temporalScore = Math.round(Math.min(100, Math.max(15, 100 - Math.max(0, meanAbs - 12) * 0.75)));
  return { flickerIndex, temporalScore };
}

function computeSpectralFlatness(rawFloatDb, sampleRate, minHz = 300, maxHz = 7500) {
  if (!rawFloatDb || rawFloatDb.length === 0 || !sampleRate) return 0;
  const nyquist = sampleRate * 0.5;
  const nBins = rawFloatDb.length;
  let logSum = 0;
  let linSum = 0;
  let count = 0;
  for (let k = 0; k < nBins; k++) {
    const hz = (k * nyquist) / nBins;
    if (hz < minHz) continue;
    if (hz > maxHz) break;
    const db = Number.isFinite(rawFloatDb[k]) ? Math.max(-100, Math.min(0, rawFloatDb[k])) : -100;
    const power = Math.max(1e-12, Math.pow(10, db / 10));
    logSum += Math.log(power);
    linSum += power;
    count++;
  }
  if (count === 0) return 0;
  const geoMean = Math.exp(logSum / count);
  const arithMean = linSum / count;
  return Math.min(1, Math.max(0, geoMean / Math.max(arithMean, 1e-12)));
}

function clampROI(roi, w, h) {
  const x = Math.max(0, Math.min(w - 2, roi.x));
  const y = Math.max(0, Math.min(h - 2, roi.y));
  const bw = Math.max(2, Math.min(w - x, roi.bw));
  const bh = Math.max(2, Math.min(h - y, roi.bh));
  return { label: roi.label, x, y, bw, bh };
}

function getROIs(w, h, preset, faceBox = null) {
  if (faceBox && faceBox.w > 4 && faceBox.h > 4) {
    const fx = faceBox.x;
    const fy = faceBox.y;
    const fw = faceBox.w;
    const fh = faceBox.h;
    if (preset === 'forehead') {
      return [clampROI({ label: 'Forehead', x: fx + fw * 0.26, y: fy + fh * 0.01, bw: fw * 0.48, bh: fh * 0.11 }, w, h)];
    }
    if (preset === 'center') {
      return [clampROI({ label: 'Face ROI', x: fx + fw * 0.12, y: fy + fh * 0.10, bw: fw * 0.76, bh: fh * 0.78 }, w, h)];
    }
    return [
      clampROI({ label: 'Forehead', x: fx + fw * 0.28, y: fy + fh * 0.01, bw: fw * 0.44, bh: fh * 0.10 }, w, h),
      clampROI({ label: 'L-Cheek', x: fx + fw * 0.14, y: fy + fh * 0.55, bw: fw * 0.20, bh: fh * 0.15 }, w, h),
      clampROI({ label: 'R-Cheek', x: fx + fw * 0.66, y: fy + fh * 0.55, bw: fw * 0.20, bh: fh * 0.15 }, w, h)
    ];
  }

  if (preset === 'forehead') {
    return [{ label: 'Forehead', x: w * 0.38, y: h * 0.22, bw: w * 0.24, bh: h * 0.13 }];
  }
  if (preset === 'center') {
    return [{ label: 'Face ROI', x: w * 0.34, y: h * 0.26, bw: w * 0.32, bh: h * 0.44 }];
  }
  return [
    { label: 'Forehead', x: w * 0.40, y: h * 0.23, bw: w * 0.20, bh: h * 0.10 },
    { label: 'L-Cheek', x: w * 0.38, y: h * 0.49, bw: w * 0.08, bh: h * 0.10 },
    { label: 'R-Cheek', x: w * 0.54, y: h * 0.49, bw: w * 0.08, bh: h * 0.10 }
  ];
}

function analyzeROIFrame(imageData, pw, ph, preset, faceBox = null) {
  const data = imageData.data;
  const rois = getROIs(pw, ph, preset, faceBox);
  let sumR = 0, sumG = 0, sumB = 0, count = 0;
  let lapSum = 0, lapSum2 = 0, lapCount = 0;

  for (const roi of rois) {
    const x0 = Math.max(1, Math.floor(roi.x));
    const y0 = Math.max(1, Math.floor(roi.y));
    const x1 = Math.min(pw - 2, Math.floor(roi.x + roi.bw));
    const y1 = Math.min(ph - 2, Math.floor(roi.y + roi.bh));

    for (let y = y0; y <= y1; y++) {
      for (let x = x0; x <= x1; x++) {
        const idx = (y * pw + x) * 4;
        const r = data[idx], g = data[idx + 1], b = data[idx + 2];
        sumR += r; sumG += g; sumB += b; count++;

        const c = 0.299 * r + 0.587 * g + 0.114 * b;
        const up = 0.299 * data[((y - 1) * pw + x) * 4] + 0.587 * data[((y - 1) * pw + x) * 4 + 1] + 0.114 * data[((y - 1) * pw + x) * 4 + 2];
        const dn = 0.299 * data[((y + 1) * pw + x) * 4] + 0.587 * data[((y + 1) * pw + x) * 4 + 1] + 0.114 * data[((y + 1) * pw + x) * 4 + 2];
        const lt = 0.299 * data[(y * pw + (x - 1)) * 4] + 0.587 * data[(y * pw + (x - 1)) * 4 + 1] + 0.114 * data[(y * pw + (x - 1)) * 4 + 2];
        const rt = 0.299 * data[(y * pw + (x + 1)) * 4] + 0.587 * data[(y * pw + (x + 1)) * 4 + 1] + 0.114 * data[(y * pw + (x + 1)) * 4 + 2];
        const lap = up + dn + lt + rt - 4 * c;
        lapSum += lap;
        lapSum2 += lap * lap;
        lapCount++;
      }
    }
  }

  const avgR = count ? sumR / count : 120;
  const avgG = count ? sumG / count : 110;
  const avgB = count ? sumB / count : 100;
  const meanLap = lapCount ? lapSum / lapCount : 0;
  const lapVar = lapCount ? Math.max(0, lapSum2 / lapCount - meanLap * meanLap) : 0;

  return { avgR, avgG, avgB, lapVar };
}
