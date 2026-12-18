import { useEffect, useRef, useState } from 'react';
import Treatment from './Treatment.jsx';

const API_URL = (import.meta.env.VITE_API_URL || 'http://localhost:5000').replace(/\/$/, '');
const GITHUB_URL = 'https://github.com/mfarthas-al/tomato-leaf-disease-detection';

// Same colours the API draws its boxes with.
const DISEASES = {
  Early_Blight: {
    label: 'Early Blight',
    color: '#ff6432',
    about: 'A fungal disease that shows as dark brown spots with ring-like patterns, usually starting on the older, lower leaves.',
  },
  Late_Blight: {
    label: 'Late Blight',
    color: '#32b4ff',
    about: 'Large, irregular grey-green to brown patches that spread quickly in cool, wet weather and can destroy a crop within days.',
  },
  Leaf_Miner: {
    label: 'Leaf Miner',
    color: '#ffa500',
    about: 'Insect larvae that feed inside the leaf, leaving winding pale trails between the upper and lower surfaces.',
  },
  Healthy: {
    label: 'Healthy',
    color: '#3cc83c',
    about: 'An even green leaf with no spots, patches or trails.',
  },
};

const SAMPLES = [
  { file: 'early-blight.jpg', label: 'Early Blight' },
  { file: 'late-blight.jpg', label: 'Late Blight' },
  { file: 'leaf-miner.jpg', label: 'Leaf Miner' },
  { file: 'multiple.jpg', label: 'Two diseases' },
  { file: 'healthy.jpg', label: 'Healthy' },
];

const MAX_SIDE = 1600;

// Shrink large photos in the browser so uploads stay quick on mobile data.
async function prepareImage(file) {
  const bitmap = await createImageBitmap(file).catch(() => null);
  if (!bitmap) return file;
  const scale = Math.min(1, MAX_SIDE / Math.max(bitmap.width, bitmap.height));
  if (scale === 1 && file.size < 2 * 1024 * 1024) return file;
  const canvas = document.createElement('canvas');
  canvas.width = Math.round(bitmap.width * scale);
  canvas.height = Math.round(bitmap.height * scale);
  canvas.getContext('2d').drawImage(bitmap, 0, 0, canvas.width, canvas.height);
  const blob = await new Promise((resolve) => canvas.toBlob(resolve, 'image/jpeg', 0.9));
  return blob ? new File([blob], 'leaf.jpg', { type: 'image/jpeg' }) : file;
}

function Icon({ name, size = 18 }) {
  const paths = {
    upload: 'M12 16V4m0 0l-4 4m4-4l4 4M4 16v2a2 2 0 002 2h12a2 2 0 002-2v-2',
    camera: 'M3 8a2 2 0 012-2h2l1.5-2h7L17 6h2a2 2 0 012 2v10a2 2 0 01-2 2H5a2 2 0 01-2-2V8zm9 9a4 4 0 100-8 4 4 0 000 8z',
    scan: 'M4 8V5a1 1 0 011-1h3M16 4h3a1 1 0 011 1v3M20 16v3a1 1 0 01-1 1h-3M8 20H5a1 1 0 01-1-1v-3M8 12h8',
    leaf: 'M20 4C11 4 5 9 5 16c0 1.5.3 2.8.9 4 1.5-4 4.5-7.5 8.6-9.8-3.6 2.8-6 6-7 10 1.3.5 2.7.8 4.1.8 7.2 0 9.4-7 8.4-17z',
    check: 'M5 12l5 5L19 8',
    alert: 'M12 8v5m0 3.5v.01M10.3 3.9L2.6 17.5A2 2 0 004.3 20.5h15.4a2 2 0 001.7-3L13.7 3.9a2 2 0 00-3.4 0z',
    info: 'M12 16v-5m0-3v.01M12 21a9 9 0 100-18 9 9 0 000 18z',
    github: 'M9 19c-4.3 1.4-4.3-2.5-6-3m12 5v-3.5c0-1 .1-1.4-.5-2 2.8-.3 5.5-1.4 5.5-6a4.6 4.6 0 00-1.3-3.2 4.2 4.2 0 00-.1-3.2s-1.1-.3-3.5 1.3a12.3 12.3 0 00-6.2 0C6.5 2.8 5.4 3.1 5.4 3.1a4.2 4.2 0 00-.1 3.2A4.6 4.6 0 004 9.5c0 4.6 2.7 5.7 5.5 6-.6.6-.6 1.2-.5 2V21',
    refresh: 'M4 4v5h5M20 20v-5h-5M5.1 15A8 8 0 0019 16.9M18.9 9A8 8 0 005 7.1',
  };
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" fill="none" stroke="currentColor"
      strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <path d={paths[name]} />
    </svg>
  );
}

function useServerStatus() {
  const [status, setStatus] = useState('checking');
  useEffect(() => {
    let cancelled = false;
    const slow = setTimeout(() => !cancelled && setStatus((s) => (s === 'checking' ? 'waking' : s)), 3000);
    const check = async (attempt = 0) => {
      try {
        const res = await fetch(`${API_URL}/health`, { cache: 'no-store' });
        if (!res.ok) throw new Error();
        if (!cancelled) setStatus('online');
      } catch {
        // A sleeping free server can take about a minute to start, so keep trying for a while.
        if (cancelled) return;
        if (attempt < 12) setTimeout(() => check(attempt + 1), 5000);
        else setStatus('offline');
      }
    };
    check();
    return () => { cancelled = true; clearTimeout(slow); };
  }, []);
  return status;
}

const STATUS_TEXT = {
  checking: 'Connecting to model',
  waking: 'Starting model, up to a minute',
  online: 'Model online',
  offline: 'Model unavailable',
};

function summarise(detections) {
  const byClass = {};
  for (const d of detections) {
    const s = byClass[d.class_name] || { count: 0, best: 0 };
    s.count += 1;
    s.best = Math.max(s.best, d.confidence);
    byClass[d.class_name] = s;
  }
  return Object.entries(byClass).sort((a, b) => b[1].best - a[1].best);
}

export default function App() {
  const status = useServerStatus();
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState(null);
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);
  const [loading, setLoading] = useState(false);
  const [slowNote, setSlowNote] = useState(false);
  const [dragging, setDragging] = useState(false);
  const fileInput = useRef(null);
  const cameraInput = useRef(null);
  const resultRef = useRef(null);

  useEffect(() => () => preview && URL.revokeObjectURL(preview), [preview]);

  const choose = (f) => {
    if (!f) return;
    if (!f.type.startsWith('image/')) {
      setError('Please choose an image file (JPG or PNG).');
      return;
    }
    setFile(f);
    setPreview(URL.createObjectURL(f));
    setResult(null);
    setError(null);
  };

  const chooseSample = async (sample) => {
    const res = await fetch(`/samples/${sample.file}`);
    const blob = await res.blob();
    choose(new File([blob], sample.file, { type: 'image/jpeg' }));
  };

  const analyse = async () => {
    if (!file || loading) return;
    setLoading(true);
    setError(null);
    setResult(null);
    const slowTimer = setTimeout(() => setSlowNote(true), 6000);
    try {
      const body = new FormData();
      body.append('image', await prepareImage(file));
      const controller = new AbortController();
      const timeout = setTimeout(() => controller.abort(), 120000);
      const res = await fetch(`${API_URL}/predict`, { method: 'POST', body, signal: controller.signal });
      clearTimeout(timeout);
      const data = await res.json().catch(() => null);
      if (!data) throw new Error('The server sent an unexpected response.');
      if (data.status === 'error') throw new Error(data.message);
      setResult(data);
      if (window.matchMedia('(max-width: 900px)').matches) {
        setTimeout(() => resultRef.current?.scrollIntoView({ behavior: 'smooth', block: 'start' }), 50);
      }
    } catch (e) {
      setError(
        e.name === 'AbortError'
          ? 'The server took too long to answer. It may still be starting; please try again in a moment.'
          : e.message === 'Failed to fetch'
            ? 'Could not reach the model server. It may be starting up; please try again in a moment.'
            : e.message
      );
    } finally {
      clearTimeout(slowTimer);
      setSlowNote(false);
      setLoading(false);
    }
  };

  const reset = () => {
    setFile(null);
    setPreview(null);
    setResult(null);
    setError(null);
  };

  const summary = result?.status === 'ok' ? summarise(result.detections) : [];
  const diseases = summary.filter(([name]) => name !== 'Healthy');

  return (
    <div className="page">
      <header className="topbar">
        <div className="brand">
          <span className="brand-mark"><Icon name="leaf" size={18} /></span>
          <span className="brand-name">Tomato Leaf Disease Detection</span>
        </div>
        <div className="topbar-right">
          <span className={`status status-${status}`} role="status">
            <span className="status-dot" />
            {STATUS_TEXT[status]}
          </span>
          <a className="icon-link" href={GITHUB_URL} target="_blank" rel="noreferrer" aria-label="Source code on GitHub">
            <Icon name="github" size={20} />
          </a>
        </div>
      </header>

      <section className="hero">
        <div className="hero-inner">
          <p className="eyebrow eyebrow-lime">Final-year research project</p>
          <h1>Spot tomato leaf diseases from a single photo</h1>
          <p className="hero-copy">
            Upload a photo of a tomato leaf. The model checks that it is a tomato leaf, then marks every
            sign of Early Blight, Late Blight and Leaf Miner it can find, even when more than one appears on the same leaf.
          </p>
          <div className="hero-chips">
            {['Early_Blight', 'Late_Blight', 'Leaf_Miner', 'Healthy'].map((k) => (
              <span key={k} className="hero-chip">
                <span className="swatch" style={{ background: DISEASES[k].color }} />
                {DISEASES[k].label}
              </span>
            ))}
          </div>
        </div>
      </section>

      <main className="workspace">
        <section className="card">
          <p className="eyebrow">Step 1</p>
          <h2>Add a leaf photo</h2>

          <div
            className={`dropzone ${dragging ? 'dropzone-active' : ''} ${preview ? 'dropzone-filled' : ''}`}
            onClick={() => !preview && fileInput.current?.click()}
            onDragOver={(e) => { e.preventDefault(); setDragging(true); }}
            onDragLeave={() => setDragging(false)}
            onDrop={(e) => { e.preventDefault(); setDragging(false); choose(e.dataTransfer.files?.[0]); }}
            role={preview ? undefined : 'button'}
            tabIndex={preview ? undefined : 0}
            onKeyDown={(e) => !preview && (e.key === 'Enter' || e.key === ' ') && fileInput.current?.click()}
          >
            {preview ? (
              <>
                <img src={preview} alt="Selected leaf" className="preview" />
                {loading && (
                  <div className="scanning">
                    <div className="scan-line" />
                    <span className="scan-pill">
                      <span className="spinner" />
                      {slowNote ? 'Waking the model server…' : 'Analysing leaf…'}
                    </span>
                  </div>
                )}
              </>
            ) : (
              <div className="dropzone-empty">
                <span className="dropzone-icon"><Icon name="upload" size={26} /></span>
                <strong>Drop a photo here or click to browse</strong>
                <span>A clear, well-lit photo of a single tomato leaf works best</span>
              </div>
            )}
          </div>

          <input ref={fileInput} type="file" accept="image/*" hidden onChange={(e) => { choose(e.target.files?.[0]); e.target.value = ''; }} />
          <input ref={cameraInput} type="file" accept="image/*" capture="environment" hidden onChange={(e) => { choose(e.target.files?.[0]); e.target.value = ''; }} />

          <div className="actions">
            <button className="btn btn-quiet" onClick={() => fileInput.current?.click()} disabled={loading}>
              <Icon name="upload" /> {preview ? 'Change photo' : 'Choose photo'}
            </button>
            <button className="btn btn-quiet only-touch" onClick={() => cameraInput.current?.click()} disabled={loading}>
              <Icon name="camera" /> Take photo
            </button>
            <button className="btn btn-primary" onClick={analyse} disabled={!file || loading}>
              <Icon name="scan" /> {loading ? 'Analysing…' : 'Analyse leaf'}
            </button>
          </div>

          <div className="samples">
            <p className="samples-title">No tomato leaf nearby? Try a sample:</p>
            <div className="sample-row">
              {SAMPLES.map((s) => (
                <button key={s.file} className="sample" onClick={() => chooseSample(s)} disabled={loading} title={s.label}>
                  <img src={`/samples/${s.file}`} alt={`${s.label} sample`} loading="lazy" />
                  <span>{s.label}</span>
                </button>
              ))}
            </div>
          </div>
        </section>

        <section className="card result-card" ref={resultRef} aria-live="polite">
          <p className="eyebrow">Step 2</p>
          <h2>Result</h2>

          {!result && !error && (
            <div className="empty">
              <span className="empty-icon"><Icon name="scan" size={28} /></span>
              <p>{loading ? 'Looking for disease signs…' : 'Your result will appear here after you analyse a photo.'}</p>
            </div>
          )}

          {error && (
            <div className="banner banner-danger">
              <Icon name="alert" />
              <div>
                <strong>Could not analyse this photo</strong>
                <p>{error}</p>
              </div>
            </div>
          )}

          {result?.status === 'invalid' && (
            <div className="banner banner-warn">
              <Icon name="info" />
              <div>
                <strong>Not a tomato leaf</strong>
                <p>{result.message}</p>
              </div>
            </div>
          )}

          {result?.status === 'no_detection' && (
            <>
              <div className="banner banner-info">
                <Icon name="info" />
                <div>
                  <strong>No symptoms found</strong>
                  <p>{result.message}</p>
                </div>
              </div>
              <img className="annotated" src={`data:image/jpeg;base64,${result.annotated_image}`} alt="Analysed leaf" />
            </>
          )}

          {result?.status === 'ok' && (
            <>
              {diseases.length === 0 ? (
                <div className="banner banner-good">
                  <Icon name="check" />
                  <div>
                    <strong>This leaf looks healthy</strong>
                    <p>No signs of Early Blight, Late Blight or Leaf Miner were found.</p>
                  </div>
                </div>
              ) : (
                <div className="banner banner-danger">
                  <Icon name="alert" />
                  <div>
                    <strong>
                      {diseases.length > 1
                        ? `${diseases.length} diseases found on this leaf`
                        : `${DISEASES[diseases[0][0]].label} found`}
                    </strong>
                    <p>The coloured boxes show where each problem was found.</p>
                  </div>
                </div>
              )}

              <img className="annotated" src={`data:image/jpeg;base64,${result.annotated_image}`} alt="Leaf with detected areas marked" />

              <ul className="findings">
                {summary.map(([name, s]) => (
                  <li key={name} className="finding">
                    <span className="swatch swatch-lg" style={{ background: DISEASES[name].color }} />
                    <div className="finding-body">
                      <div className="finding-head">
                        <strong>{DISEASES[name].label}</strong>
                        <span className="finding-meta">
                          {s.count} {s.count === 1 ? 'area' : 'areas'} · {Math.round(s.best * 100)}% confidence
                        </span>
                      </div>
                      <p>{DISEASES[name].about}</p>
                    </div>
                  </li>
                ))}
              </ul>

              <Treatment
                treatment={result.treatment}
                colors={Object.fromEntries(Object.entries(DISEASES).map(([k, v]) => [k, v.color]))}
              />
            </>
          )}

          {(result || error) && (
            <button className="btn btn-quiet btn-block" onClick={reset}>
              <Icon name="refresh" /> Scan another leaf
            </button>
          )}
        </section>
      </main>

      <section className="steps">
        <p className="eyebrow">How it works</p>
        <h2>From photo to diagnosis</h2>
        <div className="step-grid">
          <div className="step">
            <span className="step-num">1</span>
            <h3>Leaf check</h3>
            <p>An EfficientNet image classifier first confirms the photo shows a tomato leaf, so other plants and objects are turned away.</p>
          </div>
          <div className="step">
            <span className="step-num">2</span>
            <h3>Disease detection</h3>
            <p>A YOLOv8 object detection model, trained on annotated tomato leaf photos, finds and boxes every affected area.</p>
          </div>
          <div className="step">
            <span className="step-num">3</span>
            <h3>Result and advice</h3>
            <p>Each finding is marked on the leaf, followed by treatment and prevention steps from a curated knowledge base based on Department of Agriculture Sri Lanka guidance.</p>
          </div>
        </div>
      </section>

      <footer className="footer">
        <p>
          Built by <strong>Mohamed Farthas</strong> as part of <strong>TomatoDoc</strong>, a final-year research
          project at SLIIT. This demo is for research purposes and is not a substitute for advice from an agricultural expert.
        </p>
        <p className="footer-small">
          Sample photos come from public tomato leaf datasets on Roboflow Universe (CC BY 4.0).{' '}
          <a href={GITHUB_URL} target="_blank" rel="noreferrer">Source code on GitHub</a>
        </p>
      </footer>
    </div>
  );
}
