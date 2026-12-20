'use strict';

const $ = (id) => document.getElementById(id);
const plots = [$('input-plot'), $('prediction-plot'), $('gt-plot')];
const controls = [$('category'), $('sample'), $('model'), $('reset')];
const defaultCamera = () => ({
  eye: {x: 0.96, y: 0.65, z: 1.28},
  center: {x: 0, y: 0, z: 0}, up: {x: 0, y: 1, z: 0},
  projection: {type: 'orthographic'},
});
const cache = new Map();
const syncing = new Set();
let manifest;
let camera = defaultCamera();
let aspect = {x: 1, y: 1, z: 1};
let activeSampleId = null;
let initialized = false;
let pendingCamera = null;
let syncRunning = false;

function showStatus(message, error = false) {
  $('status').textContent = message;
  $('status').classList.toggle('error', error);
}

function setBusy(busy) {
  controls.forEach((control) => { control.disabled = busy; });
  $('point-size').disabled = busy;
  document.querySelector('.panels').setAttribute('aria-busy', String(busy));
}

async function request(url, type) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`${url}：HTTP ${response.status}`);
  return type === 'json' ? response.json() : response.arrayBuffer();
}

async function loadCloud(item) {
  if (!cache.has(item.url)) {
    const loading = request(item.url, 'binary').then((buffer) => {
      const packed = new Float32Array(buffer);
      if (packed.length !== item.count * 3) throw new Error(`点数不符：${item.url}`);
      const x = new Float32Array(item.count);
      const y = new Float32Array(item.count);
      const z = new Float32Array(item.count);
      for (let i = 0; i < item.count; i++) {
        x[i] = packed[3 * i];
        y[i] = packed[3 * i + 1];
        z[i] = packed[3 * i + 2];
      }
      return {x, y, z};
    }).catch((error) => { cache.delete(item.url); throw error; });
    cache.set(item.url, loading);
  }
  return cache.get(item.url);
}

function trace(cloud, sample) {
  return {
    ...cloud, type: 'scatter3d', mode: 'markers', hoverinfo: 'skip',
    marker: {
      size: Number($('point-size').value), opacity: 1,
      color: cloud.y, cmin: sample.axis_ranges[1][0], cmax: sample.axis_ranges[1][1],
      colorscale: [[0, '#407ffc'], [0.5, '#31d5e9'], [1, '#cbfff7']],
      line: {width: 0}, showscale: false,
    },
  };
}

function layout(sample) {
  const axis = (range) => ({range, visible: false, autorange: false});
  return {
    margin: {l: 0, r: 0, t: 0, b: 0}, paper_bgcolor: '#0b1727',
    showlegend: false, hovermode: false, uirevision: 'keep-camera',
    scene: {
      xaxis: axis(sample.axis_ranges[0]), yaxis: axis(sample.axis_ranges[1]),
      zaxis: axis(sample.axis_ranges[2]), aspectmode: 'manual', aspectratio: {...aspect},
      camera: structuredClone(camera), dragmode: 'orbit', bgcolor: '#0b1727',
    },
  };
}

function viewUpdate() {
  return {'scene.camera': structuredClone(camera), 'scene.aspectmode': 'manual',
    'scene.aspectratio': {...aspect}};
}

// Keep rotation and orthographic zoom together when coalescing events.
async function flushCamera() {
  if (syncRunning) return;
  syncRunning = true;
  try {
    while (pendingCamera) {
      const {source, dragging} = pendingCamera;
      pendingCamera = null;
      await Promise.all(plots.filter((plot) => plot !== source).map(async (plot) => {
        // Preview with the bundled Plotly scene; commit through relayout on release.
        const scene = plot._fullLayout?.scene?._scene;
        if (dragging && scene?.setViewport && camera.projection) {
          scene.setViewport({camera, aspectratio: {...aspect}});
          return;
        }
        syncing.add(plot);
        try {
          await Plotly.relayout(plot, viewUpdate());
        } finally {
          syncing.delete(plot);
        }
      }));
    }
  } finally {
    syncRunning = false;
  }
}

function bindCamera(plot) {
  const onCamera = (event, dragging) => {
    if (syncing.has(plot) || !(event['scene.camera'] || event['scene.aspectratio'])) return;
    if (event['scene.camera']) camera = structuredClone(event['scene.camera']);
    if (event['scene.aspectratio']) aspect = {...event['scene.aspectratio']};
    if (!pendingCamera && !syncRunning) {
      requestAnimationFrame(() => flushCamera().catch((error) => showStatus(error.message, true)));
    }
    pendingCamera = {source: plot, dragging};
  };
  plot.on('plotly_relayouting', (event) => onCamera(event, true));
  plot.on('plotly_relayout', (event) => onCamera(event, false));
  plot.on('plotly_webglcontextlost', () => showStatus('三维显示上下文已丢失，请刷新网页。', true));
}

function currentSample() {
  return manifest.categories.find((category) => category.id === $('category').value)
    .samples.find((sample) => sample.id === $('sample').value);
}

function updateDetails(sample, model) {
  const prediction = sample.predictions[model];
  const count = (value) => `${value.toLocaleString('en-US')} 点`;
  $('sample-badge').textContent = sample.label;

  $('sample-id').textContent = sample.model_id;
  $('view-label').textContent = `扫描视角 ${sample.view_id} / PCN test`;
  $('input-count').textContent = count(sample.input.count);
  $('gt-count').textContent = count(sample.gt.count);
  $('prediction-count').textContent = count(prediction.count);
  $('prediction-model').textContent = model;
  for (const [id, key] of [['cd-l1', 'cd_l1_x1000'], ['fscore', 'fscore'],
    ['precision', 'precision'], ['recall', 'recall']]) {
    $(id).textContent = prediction.metrics[key].toFixed(4);
  }
}

async function renderSelected() {
  setBusy(true);
  showStatus('正在加载点云…');
  try {
    const sample = currentSample();
    const model = $('model').value;
    const changedSample = activeSampleId !== sample.id;
    const items = changedSample
      ? [sample.input, sample.predictions[model], sample.gt]
      : [sample.predictions[model]];
    const targets = changedSample ? plots : [plots[1]];
    const clouds = await Promise.all(items.map(loadCloud));
    await Promise.all(targets.map((plot, index) =>
      Plotly.react(plot, [trace(clouds[index], sample)], layout(sample), {
        responsive: true, displayModeBar: false, scrollZoom: true, displaylogo: false,
      })));
    if (!initialized) {
      plots.forEach(bindCamera);
      initialized = true;
    }
    activeSampleId = sample.id;
    updateDetails(sample, model);
    showStatus('已加载完整点集 · 拖动任意一栏同步观察');
  } catch (error) {
    showStatus(`加载失败：${error.message}。请确认通过本地服务打开网页。`, true);
  } finally {
    setBusy(false);
  }
}

function fillSamples() {
  const category = manifest.categories.find((item) => item.id === $('category').value);
  $('sample').replaceChildren(...category.samples.map((sample) =>
    new Option(`${sample.label} · CD-L1 ×1000  ${sample.pcn_cd_l1_x1000.toFixed(4)}`, sample.id)));
}

async function initialize() {
  manifest = await request('data/manifest.json', 'json');
  $('category').replaceChildren(...manifest.categories.map((category) =>
    new Option(`${category.label} / ${category.id}`, category.id)));
  const reportOrder = ['OriginalFoldingNet', 'FoldingNet', 'PCN', 'PCN_bn',
    'PCN_no_bn', 'PoinTr', 'AdaPoinTr'];
  $('model').replaceChildren(...reportOrder.map((model) => new Option(model, model)));
  $('model').value = 'PCN';
  fillSamples();
  $('category').addEventListener('change', () => { fillSamples(); renderSelected(); });
  $('sample').addEventListener('change', renderSelected);
  $('model').addEventListener('change', renderSelected);
  $('reset').addEventListener('click', async () => {
    camera = defaultCamera();
    aspect = {x: 1, y: 1, z: 1};
    pendingCamera = null;
    setBusy(true);
    try {
      while (syncRunning) await new Promise(requestAnimationFrame);
      await Promise.all(plots.map(async (plot) => {
        syncing.add(plot);
        try { await Plotly.relayout(plot, viewUpdate()); }
        finally { syncing.delete(plot); }
      }));
    } catch (error) { showStatus(error.message, true); }
    finally { setBusy(false); }
  });
  $('point-size').addEventListener('input', () => {
    const size = Number($('point-size').value);
    $('point-size-value').textContent = size.toFixed(2).replace(/0$/, '');
    Promise.all(plots.map((plot) => Plotly.restyle(plot, {'marker.size': size})))
      .catch((error) => showStatus(error.message, true));
  });
  await renderSelected();
}

initialize().catch((error) => showStatus(`初始化失败：${error.message}`, true));
