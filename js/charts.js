// PulseGuard Charts Module - Chart.js real-time visualizations
Chart.defaults.color = '#94a3b8';
Chart.defaults.font.family = "'JetBrains Mono', monospace";
Chart.defaults.font.size = 10;

const rppgChart = new Chart(document.getElementById('rppg-chart'), {
  type: 'line',
  data: {
    labels: Array.from({ length: WINDOW_SIZE }, (_, i) => i),
    datasets: [{
      label: 'BVP Signal',
      data: new Array(WINDOW_SIZE).fill(0),
      borderColor: '#34d399',
      backgroundColor: 'rgba(52, 211, 153, 0.08)',
      borderWidth: 2,
      pointRadius: 0,
      tension: 0.35,
      fill: true
    }]
  },
  options: {
    responsive: true,
    maintainAspectRatio: false,
    animation: false,
    plugins: { legend: { display: false } },
    scales: {
      x: { display: false },
      y: {
        grid: { color: 'rgba(51,65,85,0.35)' },
        suggestedMin: -2.5,
        suggestedMax: 2.5
      }
    }
  }
});

const fftLabels = [];
for (let k = 0; k < WINDOW_SIZE / 2; k++) {
  const freq = (k * SAMPLE_RATE) / WINDOW_SIZE;
  const bpm = Math.round(freq * 60);
  if (bpm >= 35 && bpm <= 185) fftLabels.push(bpm);
}

const fftChart = new Chart(document.getElementById('fft-chart'), {
  type: 'bar',
  data: {
    labels: fftLabels.map(b => `${b}`),
    datasets: [{
      label: 'Power',
      data: fftLabels.map(() => 0),
      backgroundColor: 'rgba(34, 211, 238, 0.65)',
      borderRadius: 3
    }]
  },
  options: {
    responsive: true,
    maintainAspectRatio: false,
    animation: false,
    plugins: { legend: { display: false } },
    scales: {
      x: {
        grid: { display: false },
        title: { display: true, text: 'BPM', color: '#64748b' }
      },
      y: { display: false, beginAtZero: true }
    }
  }
});

const audioChart = new Chart(document.getElementById('audio-chart'), {
  type: 'bar',
  data: {
    labels: Array.from({ length: AUDIO_BINS }, (_, i) => i % 8 === 0 ? `${Math.round((i / AUDIO_BINS) * 12)}k` : ''),
    datasets: [{
      label: 'Magnitude',
      data: new Array(AUDIO_BINS).fill(0),
      backgroundColor: Array.from({ length: AUDIO_BINS }, (_, i) =>
        i >= AUDIO_BINS / 2 ? 'rgba(244, 63, 94, 0.65)' : 'rgba(139, 92, 246, 0.7)'
      ),
      borderRadius: 2
    }]
  },
  options: {
    responsive: true,
    maintainAspectRatio: false,
    animation: false,
    plugins: { legend: { display: false } },
    scales: {
      x: { grid: { display: false } },
      y: { display: false, min: 0, max: 255 }
    }
  }
});
