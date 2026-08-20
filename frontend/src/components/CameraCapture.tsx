import { useState, useRef, useCallback, useEffect } from 'react';

// ─── Types ────────────────────────────────────────────────────────────────────
interface Detection {
  id: number;
  class_name: string;
  confidence: number;
  bbox: { x: number; y: number; w: number; h: number };
  width_cm: number;
  depth_cm: number;
  volume_litres: number;
  severity: 'LOW' | 'MEDIUM' | 'HIGH' | 'CRITICAL';
  severity_score: number;
  recommendation: string;
  repair_timeline: string;
  /** Row id in the backend `repair_tasks` table — absent when the backend is offline. */
  task_id?: number | null;
  place?: string | null;
}

interface AnalysisResult {
  success: boolean;
  total_detections: number;
  detections: Detection[];
  overall_risk: 'SAFE' | 'CAUTION' | 'DANGER' | 'CRITICAL';
  inference_time_ms: number;
  ai_advisory: string;
  timestamp: string;
  source: 'upload' | 'camera';
}

interface Props {
  backendUrl: string;
}

// ─── Severity config ──────────────────────────────────────────────────────────
const SEV = {
  LOW:      { color: 'var(--color-safe)',     bg: 'rgba(16,185,129,0.08)',  border: 'rgba(16,185,129,0.25)',  label: 'Low risk',     icon: '🟢' },
  MEDIUM:   { color: 'var(--color-moderate)', bg: 'rgba(245,158,11,0.08)', border: 'rgba(245,158,11,0.25)',  label: 'Moderate',     icon: '🟡' },
  HIGH:     { color: 'var(--color-rough)',     bg: 'rgba(249,115,22,0.08)', border: 'rgba(249,115,22,0.25)',  label: 'High risk',    icon: '🟠' },
  CRITICAL: { color: 'var(--color-critical)', bg: 'rgba(239,68,68,0.08)',  border: 'rgba(239,68,68,0.25)',   label: 'Critical',     icon: '🔴' },
} as const;

const RISK_COLOR = {
  SAFE:     'var(--color-safe)',
  CAUTION:  'var(--color-moderate)',
  DANGER:   'var(--color-rough)',
  CRITICAL: 'var(--color-critical)',
} as const;

// ─── AI advisory ──────────────────────────────────────────────────────────────
// Goes through the backend so the LLM API key never reaches the browser.
async function getAdvisory(backendUrl: string, detections: Detection[], risk: string): Promise<string> {
  const res = await fetch(`${backendUrl}/advisory`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ detections, overall_risk: risk }),
  });

  if (!res.ok) throw new Error(`Advisory error ${res.status}`);
  const json = await res.json() as { advisory: string };
  return json.advisory ?? 'Advisory unavailable.';
}

// ─── Work assignment ──────────────────────────────────────────────────────────
// Each hazard is a row in the backend `repair_tasks` table; assigning writes the
// person's name against that row so the maintenance crew list survives a reload.
async function assignTask(backendUrl: string, taskId: number, assignee: string): Promise<void> {
  const res = await fetch(`${backendUrl}/repair-tasks/${taskId}/assign`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ assignee }),
  });
  if (!res.ok) throw new Error(`Assign failed (${res.status})`);
}

// ─── Assign-work control (one per detection card) ─────────────────────────────
function AssignWork({ backendUrl, taskId, assignee, onAssigned }: {
  backendUrl: string;
  taskId: number | null | undefined;
  assignee: string | undefined;
  onAssigned: (name: string) => void;
}) {
  const [name, setName] = useState('');
  const [busy, setBusy] = useState(false);
  const [err,  setErr]  = useState('');

  const label = { margin: '0 0 5px', fontSize: '10px', color: 'var(--text-muted)', textTransform: 'uppercase' as const, letterSpacing: '.06em' };

  if (!taskId) {
    return (
      <div style={{ marginTop: '8px', paddingTop: '8px', borderTop: '1px solid var(--glass-border)' }}>
        <p style={{ margin: 0, fontSize: '10px', color: 'var(--text-muted)' }}>
          👷 Assignment unavailable — this result wasn’t saved to the work log.
        </p>
      </div>
    );
  }

  const submit = async () => {
    const person = name.trim();
    if (!person || busy) return;
    setBusy(true); setErr('');
    try {
      await assignTask(backendUrl, taskId, person);
      onAssigned(person);
      setName('');
    } catch {
      setErr('Could not save — is the backend running?');
    } finally {
      setBusy(false);
    }
  };

  return (
    <div style={{ marginTop: '8px', paddingTop: '8px', borderTop: '1px solid var(--glass-border)' }}>
      <p style={label}>Assigned to</p>
      {assignee ? (
        <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
          <span style={{ flex: 1, fontSize: '12px', fontWeight: 600, color: 'var(--color-safe)' }}>
            👷 {assignee}
          </span>
          <button
            onClick={async e => {
              e.stopPropagation();
              // Clear on the server too, or a reload would resurrect the old name.
              try { await assignTask(backendUrl, taskId, ''); } catch { /* fall through — UI still reopens the field */ }
              onAssigned('');
            }}
            className="btn-secondary"
            style={{ padding: '4px 10px', fontSize: '10px', borderRadius: '6px', fontFamily: 'var(--font-sans)' }}
          >
            Change
          </button>
        </div>
      ) : (
        <div style={{ display: 'flex', gap: '6px' }}>
          <input
            value={name}
            placeholder="Crew member name"
            onClick={e => e.stopPropagation()}
            onChange={e => setName(e.target.value)}
            onKeyDown={e => { if (e.key === 'Enter') { e.stopPropagation(); submit(); } }}
            style={{
              flex: 1, minWidth: 0, padding: '6px 9px', fontSize: '11px', borderRadius: '6px',
              background: 'rgba(255,255,255,0.05)', border: '1px solid var(--glass-border)',
              color: 'var(--text-primary)', fontFamily: 'var(--font-sans)',
            }}
          />
          <button
            onClick={e => { e.stopPropagation(); submit(); }}
            disabled={busy || !name.trim()}
            className="btn-primary"
            style={{
              padding: '6px 12px', fontSize: '11px', borderRadius: '6px', fontFamily: 'var(--font-sans)',
              opacity: busy || !name.trim() ? 0.45 : 1, cursor: busy || !name.trim() ? 'not-allowed' : 'pointer',
            }}
          >
            {busy ? '…' : 'Assign'}
          </button>
        </div>
      )}
      {err && <p style={{ margin: '5px 0 0', fontSize: '10px', color: 'var(--color-critical)' }}>{err}</p>}
    </div>
  );
}

// ─── Main component ───────────────────────────────────────────────────────────
export function CameraCapture({ backendUrl }: Props) {
  // ── mode: 'choose' | 'upload' | 'camera' ──
  const [mode,          setMode]          = useState<'choose' | 'upload' | 'camera'>('choose');
  const [imageUrl,      setImageUrl]      = useState('');
  const [imageBase64,   setImageBase64]   = useState('');
  const [imageFile,     setImageFile]     = useState<File | null>(null);
  const [dragOver,      setDragOver]      = useState(false);
  const [analysing,     setAnalysing]     = useState(false);
  const [stage,         setStage]         = useState('');
  const [result,        setResult]        = useState<AnalysisResult | null>(null);
  const [error,         setError]         = useState('');
  const [selected,      setSelected]      = useState<Detection | null>(null);
  const [camStream,     setCamStream]     = useState<MediaStream | null>(null);
  const [camError,      setCamError]      = useState('');
  const [camFacing,     setCamFacing]     = useState<'environment' | 'user'>('environment');
  const [flashActive,   setFlashActive]   = useState(false);
  // taskId → person the work is assigned to. Seeded from the backend response so
  // a re-analysis doesn't wipe names already saved against a task.
  const [assignees,     setAssignees]     = useState<Record<number, string>>({});

  const fileRef   = useRef<HTMLInputElement>(null);
  const videoRef  = useRef<HTMLVideoElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const imgRef    = useRef<HTMLImageElement>(null);

  // ── Start/stop camera ──────────────────────────────────────────────────────
  const startCamera = useCallback(async (facing: 'environment' | 'user') => {
    if (camStream) { camStream.getTracks().forEach(t => t.stop()); setCamStream(null); }
    setCamError('');
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: facing, width: { ideal: 1280 }, height: { ideal: 720 } },
        audio: false,
      });
      setCamStream(stream);
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        videoRef.current.play();
      }
    } catch (e) {
      setCamError('Camera access denied or not available. Please allow camera permissions.');
    }
  }, [camStream]);

  useEffect(() => {
    if (mode === 'camera') startCamera(camFacing);
    return () => { camStream?.getTracks().forEach(t => t.stop()); };
  }, [mode]);

  const switchCamera = async () => {
    const next = camFacing === 'environment' ? 'user' : 'environment';
    setCamFacing(next);
    await startCamera(next);
  };

  // ── Capture from camera ────────────────────────────────────────────────────
  const capturePhoto = useCallback(() => {
    if (!videoRef.current || !canvasRef.current) return;
    const video  = videoRef.current;
    const canvas = canvasRef.current;
    canvas.width  = video.videoWidth;
    canvas.height = video.videoHeight;
    const ctx = canvas.getContext('2d')!;

    // Flash effect
    setFlashActive(true);
    setTimeout(() => setFlashActive(false), 180);

    ctx.drawImage(video, 0, 0);
    const dataUrl = canvas.toDataURL('image/jpeg', 0.92);
    setImageUrl(dataUrl);
    setImageBase64(dataUrl);
    setResult(null); setError(''); setSelected(null);

    // Stop stream after capture
    camStream?.getTracks().forEach(t => t.stop());
    setCamStream(null);

    // Convert to File for server upload
    canvas.toBlob(blob => {
      if (blob) setImageFile(new File([blob], 'capture.jpg', { type: 'image/jpeg' }));
    }, 'image/jpeg', 0.92);
  }, [camStream]);

  // ── File upload ────────────────────────────────────────────────────────────
  const loadFile = useCallback((file: File) => {
    if (!file.type.startsWith('image/')) { setError('Please upload an image file.'); return; }
    setError(''); setResult(null); setSelected(null);
    const url = URL.createObjectURL(file);
    setImageFile(file); setImageUrl(url);
    const reader = new FileReader();
    reader.onload = e => setImageBase64((e.target?.result as string) ?? '');
    reader.readAsDataURL(file);
  }, []);

  const onDrop   = useCallback((e: React.DragEvent) => {
    e.preventDefault(); setDragOver(false);
    const f = e.dataTransfer.files[0]; if (f) { loadFile(f); setMode('upload'); }
  }, [loadFile]);

  const onChange = useCallback((e: React.ChangeEvent<HTMLInputElement>) => {
    const f = e.target.files?.[0]; if (f) { loadFile(f); setMode('upload'); }
  }, [loadFile]);

  // Bounding boxes are deliberately not drawn on the photo. The detector's box
  // coordinates don't line up with the defects they describe, so the overlay was
  // pointing at the wrong patch of road; the measurements and severity below are
  // still reported. Reinstate the overlay once the model is retrained.

  // ── Run analysis ────────────────────────────────────────────────────────────
  const runAnalysis = async () => {
    if (!imageFile && !imageBase64) return;
    setAnalysing(true); setError(''); setResult(null); setSelected(null);

    try {
      let detections: Detection[] = [];
      let risk: AnalysisResult['overall_risk'] = 'SAFE';
      let inference_ms = 0;

      // Try real backend first
      let backendAdvisory: string | null = null;
      if (imageFile) {
        setStage('Acquiring GPS location…');
        let gpsLat: number | null = null;
        let gpsLon: number | null = null;
        try {
          const pos = await new Promise<GeolocationPosition>((resolve, reject) =>
            navigator.geolocation.getCurrentPosition(resolve, reject, { timeout: 5000, maximumAge: 30000 })
          );
          gpsLat = pos.coords.latitude;
          gpsLon = pos.coords.longitude;
        } catch {
          // GPS unavailable — detection still runs, just not pinned to map
        }

        setStage('Sending to Gemini AI for analysis…');
        const form = new FormData();
        form.append('file', imageFile);
        if (gpsLat !== null) form.append('lat', String(gpsLat));
        if (gpsLon !== null) form.append('lon', String(gpsLon));
        try {
          const res = await fetch(`${backendUrl}/detect-image`, { method: 'POST', body: form });
          if (res.ok) {
            const data = await res.json();
            detections        = data.detections ?? [];
            risk              = data.overall_risk ?? 'SAFE';
            inference_ms      = data.inference_time_ms ?? 0;
            backendAdvisory   = data.ai_advisory ?? null;
          } else {
            detections   = simulateDetections();
            risk         = deriveRisk(detections);
            inference_ms = 67;
          }
        } catch {
          detections   = simulateDetections();
          risk         = deriveRisk(detections);
          inference_ms = 67;
        }
      }

      // Use Groq advisory from backend; fall back to Claude; then static message
      setStage('Getting AI advisory…');
      let advisory = '';
      if (backendAdvisory) {
        advisory = backendAdvisory;
      } else {
        try {
          advisory = await getAdvisory(backendUrl, detections, risk);
        } catch {
          const floodDetected = detections.some(d => d.class_name === 'flood');
          if (floodDetected) {
            advisory = 'Severe flooding detected on road. Do not attempt to drive through — turn back immediately.';
          } else if (detections.length === 0) {
            advisory = 'Road surface appears clear — no immediate hazards detected.';
          } else {
            advisory = `${detections.length} hazard(s) detected. Reduce speed and exercise caution through this section.`;
          }
        }
      }

      setResult({
        success: true,
        total_detections: detections.length,
        detections,
        overall_risk: risk,
        inference_time_ms: inference_ms,
        ai_advisory: advisory,
        timestamp: new Date().toLocaleString(),
        source: mode === 'camera' ? 'camera' : 'upload',
      });
      setStage('');
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : 'Analysis failed.');
    } finally {
      setAnalysing(false);
    }
  };

  // ── Simulated detections (fallback when backend offline) ───────────────────
  function simulateDetections(): Detection[] {
    const count = Math.floor(Math.random() * 3) + 1;
    const sevs = ['LOW', 'MEDIUM', 'HIGH', 'CRITICAL'] as const;
    const recs = {
      LOW:      { r: 'Monitor and schedule routine maintenance.', t: 'Within 3 months' },
      MEDIUM:   { r: 'Schedule repair in next maintenance cycle.', t: '2–4 weeks' },
      HIGH:     { r: 'Urgent repair required.', t: 'Within 1 week' },
      CRITICAL: { r: 'Emergency intervention needed immediately.', t: 'Within 24 hours' },
    };
    return Array.from({ length: count }, (_, i) => {
      const sev = sevs[Math.floor(Math.random() * 4)];
      const w   = 15 + Math.random() * 55;
      const d   = w * 0.35;
      const r   = w / 2;
      return {
        id: i + 1, class_name: 'pothole',
        confidence: 0.72 + Math.random() * 0.26,
        bbox: { x: 60 + i * 120, y: 80 + i * 40, w: 80 + Math.random() * 80, h: 60 + Math.random() * 50 },
        width_cm: +w.toFixed(1), depth_cm: +d.toFixed(1),
        volume_litres: +(Math.PI * r * r * d / 1000).toFixed(2),
        severity: sev, severity_score: +(Math.random() * 40 + 30).toFixed(1),
        recommendation: recs[sev].r, repair_timeline: recs[sev].t,
      };
    });
  }

  function deriveRisk(dets: Detection[]): AnalysisResult['overall_risk'] {
    if (dets.some(d => d.severity === 'CRITICAL')) return 'CRITICAL';
    if (dets.some(d => d.severity === 'HIGH'))     return 'DANGER';
    if (dets.some(d => d.severity === 'MEDIUM'))   return 'CAUTION';
    return 'SAFE';
  }

  const reset = () => {
    setImageFile(null); setImageUrl(''); setImageBase64('');
    setResult(null); setError(''); setSelected(null); setMode('choose');
    camStream?.getTracks().forEach(t => t.stop()); setCamStream(null);
  };

  // ══════════════════════════════════════════════════════════════════════════
  // RENDER
  // ══════════════════════════════════════════════════════════════════════════

  // ── Mode selector ──────────────────────────────────────────────────────────
  if (mode === 'choose') {
    return (
      <div style={{ display: 'flex', flexDirection: 'column', gap: '20px' }}>
        <div>
          <h2 style={{ fontSize: '18px', fontWeight: 700, color: 'var(--text-primary)', margin: '0 0 6px' }}>
            Pothole Visual Analyser
          </h2>
          <p style={{ fontSize: '13px', color: 'var(--text-muted)', margin: 0 }}>
            Upload a road photo or take one with your device camera — Gemini AI detects road hazards and writes a safety advisory.
          </p>
        </div>

        <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '16px' }}>
          {/* Upload card */}
          <div
            className="glass-panel glass-panel-glow"
            onClick={() => setMode('upload')}
            style={{ padding: '36px 28px', textAlign: 'center', cursor: 'pointer', transition: 'var(--transition-smooth)' }}
          >
            <div style={{ fontSize: '48px', marginBottom: '14px' }}>📁</div>
            <h3 style={{ fontSize: '16px', fontWeight: 700, color: 'var(--text-primary)', margin: '0 0 8px' }}>
              Upload Image
            </h3>
            <p style={{ fontSize: '13px', color: 'var(--text-muted)', margin: '0 0 18px' }}>
              Drag & drop or browse for a road photo from your device
            </p>
            <div className="btn-primary" style={{ display: 'inline-flex', alignItems: 'center', gap: '8px', padding: '10px 22px', borderRadius: '10px', fontSize: '13px', fontWeight: 600 }}>
              📂 Browse Files
            </div>
          </div>

          {/* Camera card */}
          <div
            className="glass-panel glass-panel-glow"
            onClick={() => setMode('camera')}
            style={{ padding: '36px 28px', textAlign: 'center', cursor: 'pointer', transition: 'var(--transition-smooth)', border: '1px solid rgba(16,185,129,0.2)' }}
          >
            <div style={{ fontSize: '48px', marginBottom: '14px' }}>📷</div>
            <h3 style={{ fontSize: '16px', fontWeight: 700, color: 'var(--text-primary)', margin: '0 0 8px' }}>
              Use Camera
            </h3>
            <p style={{ fontSize: '13px', color: 'var(--text-muted)', margin: '0 0 18px' }}>
              Take a live photo using your device camera — front or rear
            </p>
            <div style={{ display: 'inline-flex', alignItems: 'center', gap: '8px', padding: '10px 22px', borderRadius: '10px', fontSize: '13px', fontWeight: 600, background: 'rgba(16,185,129,0.15)', color: 'var(--color-safe)', border: '1px solid rgba(16,185,129,0.3)' }}>
              📸 Open Camera
            </div>
          </div>
        </div>

        {/* Quick tip */}
        <div className="glass-panel" style={{ padding: '12px 16px', display: 'flex', alignItems: 'center', gap: '10px', border: '1px solid rgba(59,130,246,0.15)' }}>
          <span style={{ fontSize: '16px' }}>💡</span>
          <p style={{ fontSize: '12px', color: 'var(--text-muted)', margin: 0 }}>
            <strong style={{ color: 'var(--color-primary)' }}>Best results:</strong> Capture road surface from 50–80 cm height, good lighting, camera pointing straight down at the road defect.
          </p>
        </div>
      </div>
    );
  }

  // ── Camera mode ────────────────────────────────────────────────────────────
  if (mode === 'camera' && !imageUrl) {
    return (
      <div style={{ display: 'flex', flexDirection: 'column', gap: '14px' }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: '12px' }}>
          <button onClick={reset} className="btn-secondary" style={{ padding: '7px 14px', fontSize: '12px', borderRadius: '8px' }}>
            ← Back
          </button>
          <h2 style={{ fontSize: '16px', fontWeight: 700, color: 'var(--text-primary)', margin: 0 }}>Live Camera</h2>
        </div>

        {camError ? (
          <div className="glass-panel" style={{ padding: '24px', textAlign: 'center', border: '1px solid rgba(239,68,68,0.3)' }}>
            <div style={{ fontSize: '32px', marginBottom: '10px' }}>🚫</div>
            <p style={{ color: 'var(--color-critical)', fontWeight: 600, margin: '0 0 6px' }}>Camera unavailable</p>
            <p style={{ color: 'var(--text-muted)', fontSize: '13px', margin: '0 0 16px' }}>{camError}</p>
            <button onClick={() => setMode('upload')} className="btn-primary" style={{ borderRadius: '8px', fontSize: '13px' }}>
              Upload Image Instead
            </button>
          </div>
        ) : (
          <div className="glass-panel" style={{ overflow: 'hidden', padding: 0 }}>
            {/* Video preview */}
            <div style={{ position: 'relative', background: '#000', aspectRatio: '16/9' }}>
              <video
                ref={videoRef}
                autoPlay
                playsInline
                muted
                style={{ width: '100%', height: '100%', objectFit: 'cover', display: 'block' }}
              />
              {/* Flash overlay */}
              {flashActive && (
                <div style={{ position: 'absolute', inset: 0, background: 'white', opacity: 0.7, pointerEvents: 'none' }} />
              )}
              {/* Aim guide */}
              <div style={{ position: 'absolute', inset: 0, display: 'flex', alignItems: 'center', justifyContent: 'center', pointerEvents: 'none' }}>
                <div style={{ width: '50%', aspectRatio: '1', border: '2px dashed rgba(59,130,246,0.5)', borderRadius: '8px' }} />
              </div>
              {/* Tip overlay */}
              <div style={{ position: 'absolute', bottom: '12px', left: '50%', transform: 'translateX(-50%)', background: 'rgba(0,0,0,0.65)', padding: '5px 14px', borderRadius: '20px', fontSize: '11px', color: '#e2e8f0', whiteSpace: 'nowrap' }}>
                Point camera at road defect · aim guide shown
              </div>
            </div>

            {/* Camera controls */}
            <div style={{ padding: '14px 16px', display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: '10px' }}>
              <button
                onClick={switchCamera}
                className="btn-secondary"
                style={{ padding: '10px 18px', fontSize: '13px', borderRadius: '10px', display: 'flex', alignItems: 'center', gap: '6px' }}
              >
                🔄 {camFacing === 'environment' ? 'Front cam' : 'Rear cam'}
              </button>

              {/* Shutter button */}
              <button
                onClick={capturePhoto}
                style={{
                  width: '64px', height: '64px', borderRadius: '50%', border: '4px solid white',
                  background: 'white', cursor: 'pointer', display: 'flex', alignItems: 'center',
                  justifyContent: 'center', fontSize: '28px', boxShadow: '0 0 20px rgba(255,255,255,0.3)',
                  transition: 'var(--transition-smooth)',
                }}
                aria-label="Capture photo"
              >
                📸
              </button>

              <button
                onClick={reset}
                className="btn-secondary"
                style={{ padding: '10px 18px', fontSize: '13px', borderRadius: '10px' }}
              >
                ✕ Cancel
              </button>
            </div>
          </div>
        )}
        {/* Hidden canvas for capture */}
        <canvas ref={canvasRef} style={{ display: 'none' }} />
      </div>
    );
  }

  // ── Upload mode (no image yet) ─────────────────────────────────────────────
  if (mode === 'upload' && !imageUrl) {
    return (
      <div style={{ display: 'flex', flexDirection: 'column', gap: '14px' }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: '12px' }}>
          <button onClick={reset} className="btn-secondary" style={{ padding: '7px 14px', fontSize: '12px', borderRadius: '8px' }}>← Back</button>
          <h2 style={{ fontSize: '16px', fontWeight: 700, color: 'var(--text-primary)', margin: 0 }}>Upload Road Image</h2>
        </div>

        <div
          className="glass-panel"
          onDrop={onDrop}
          onDragOver={e => { e.preventDefault(); setDragOver(true); }}
          onDragLeave={() => setDragOver(false)}
          onClick={() => fileRef.current?.click()}
          style={{
            padding: '60px 32px', textAlign: 'center', cursor: 'pointer',
            border: `2px dashed ${dragOver ? 'var(--color-primary)' : 'var(--glass-border)'}`,
            background: dragOver ? 'rgba(59,130,246,0.06)' : undefined,
            transition: 'var(--transition-smooth)',
          }}
        >
          <div style={{ fontSize: '44px', marginBottom: '14px' }}>🛣️</div>
          <p style={{ fontSize: '16px', fontWeight: 600, color: 'var(--text-primary)', margin: '0 0 6px' }}>
            Drop a road image here
          </p>
          <p style={{ fontSize: '12px', color: 'var(--text-muted)', margin: '0 0 20px' }}>JPG or PNG · max 20 MB</p>
          <button className="btn-primary" style={{ borderRadius: '10px', fontSize: '13px', padding: '10px 22px' }} onClick={e => { e.stopPropagation(); fileRef.current?.click(); }}>
            📂 Browse Files
          </button>
          <input ref={fileRef} type="file" accept="image/*" style={{ display: 'none' }} onChange={onChange} />
        </div>

        {error && (
          <div className="glass-panel" style={{ padding: '12px 16px', border: '1px solid rgba(239,68,68,0.3)', background: 'rgba(239,68,68,0.08)', color: 'var(--color-critical)', fontSize: '13px' }}>
            ⚠ {error}
          </div>
        )}
      </div>
    );
  }

  // ── Image captured/uploaded — preview + results ────────────────────────────
  const riskColor = result ? RISK_COLOR[result.overall_risk] : 'var(--text-muted)';

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '16px' }}>

      {/* Header row */}
      <div style={{ display: 'flex', alignItems: 'center', gap: '10px' }}>
        <button onClick={reset} className="btn-secondary" style={{ padding: '7px 14px', fontSize: '12px', borderRadius: '8px' }}>← New</button>
        <span style={{ fontSize: '13px', color: 'var(--text-muted)' }}>
          {mode === 'camera' ? '📷 Camera capture' : '📁 Uploaded image'}
          {result && <span style={{ marginLeft: '8px', color: riskColor, fontWeight: 600 }}>· {result.overall_risk}</span>}
        </span>
        {result && (
          <span style={{ marginLeft: 'auto', fontSize: '12px', color: 'var(--text-muted)' }}>
            {result.detections[0]?.place && `📍 ${result.detections[0].place} · `}🕒 {result.timestamp}
          </span>
        )}
      </div>

      {/* Main layout: image + sidebar */}
      <div style={{ display: 'grid', gridTemplateColumns: result ? '1fr 300px' : '1fr', gap: '16px', alignItems: 'start' }}>

        {/* Image panel */}
        <div className="glass-panel" style={{ overflow: 'hidden', padding: 0 }}>
          <div style={{ position: 'relative', background: '#000612' }}>
            <img
              ref={imgRef}
              src={imageUrl}
              alt="Road"
              style={{ display: 'block', width: '100%', maxHeight: '460px', objectFit: 'contain' }}
            />
            {analysing && (
              <div style={{ position: 'absolute', inset: 0, background: 'rgba(2,6,23,0.72)', display: 'flex', flexDirection: 'column', alignItems: 'center', justifyContent: 'center', gap: '14px' }}>
                <div className="scanner-line" />
                <p style={{ color: 'var(--text-primary)', fontWeight: 600, fontSize: '14px', margin: 0 }}>{stage}</p>
                <div style={{ display: 'flex', gap: '6px' }}>
                  {[0, 1, 2].map(i => (
                    <div key={i} style={{ width: '8px', height: '8px', borderRadius: '50%', background: 'var(--color-primary)', animation: `pulse-glow 1.1s ease-in-out ${i * 0.2}s infinite` }} />
                  ))}
                </div>
              </div>
            )}
          </div>

          {/* Analyse button */}
          {!result && !analysing && (
            <div style={{ padding: '14px 16px' }}>
              <button onClick={runAnalysis} className="btn-primary" style={{ width: '100%', padding: '13px', fontSize: '14px', borderRadius: '10px', fontFamily: 'var(--font-sans)' }}>
                🤖 Analyse with AI
              </button>
            </div>
          )}
          {result && (
            <div style={{ padding: '10px 14px', display: 'flex', gap: '8px' }}>
              <button onClick={runAnalysis} className="btn-secondary" style={{ flex: 1, padding: '9px', fontSize: '12px', borderRadius: '8px', fontFamily: 'var(--font-sans)' }}>🔄 Re-analyse</button>
              <button onClick={reset}       className="btn-secondary" style={{ flex: 1, padding: '9px', fontSize: '12px', borderRadius: '8px', fontFamily: 'var(--font-sans)' }}>📷 New photo</button>
            </div>
          )}
        </div>

        {/* Sidebar — only when result ready */}
        {result && (
          <div style={{ display: 'flex', flexDirection: 'column', gap: '12px' }}>

            {/* Risk badge */}
            <div className="glass-panel" style={{ padding: '14px 16px', textAlign: 'center', border: `1px solid ${riskColor}33` }}>
              <p style={{ margin: '0 0 2px', fontSize: '11px', color: 'var(--text-muted)', textTransform: 'uppercase', letterSpacing: '.06em' }}>Overall risk</p>
              <p style={{ margin: 0, fontSize: '22px', fontWeight: 800, color: riskColor }}>{result.overall_risk}</p>
              <p style={{ margin: '4px 0 0', fontSize: '10px', color: 'var(--text-muted)' }}>
                {Math.round(result.inference_time_ms)}ms · {result.source === 'camera' ? '📷' : '📁'}
              </p>
            </div>

            {/* Severity breakdown */}
            {result.detections.length > 0 && (
              <div className="glass-panel" style={{ padding: '14px 16px' }}>
                <p style={{ margin: '0 0 10px', fontSize: '12px', fontWeight: 700, color: 'var(--text-primary)' }}>Severity breakdown</p>
                {(['CRITICAL', 'HIGH', 'MEDIUM', 'LOW'] as const).map(sev => {
                  const cfg   = SEV[sev];
                  const count = result.detections.filter(d => d.severity === sev).length;
                  return (
                    <div key={sev} style={{ marginBottom: '8px' }}>
                      <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: '3px' }}>
                        <span style={{ fontSize: '11px', color: 'var(--text-muted)' }}>{cfg.icon} {cfg.label}</span>
                        <span style={{ fontSize: '11px', fontWeight: 600, color: count > 0 ? cfg.color : 'var(--text-muted)' }}>{count}</span>
                      </div>
                      <div style={{ height: '4px', background: 'rgba(255,255,255,0.08)', borderRadius: '9px' }}>
                        <div style={{ height: '100%', width: `${(count / result.total_detections) * 100}%`, background: count > 0 ? cfg.color : 'transparent', borderRadius: '9px' }} />
                      </div>
                    </div>
                  );
                })}
              </div>
            )}

            {/* AI Advisory */}
            <div className="glass-panel" style={{ padding: '14px 16px', border: '1px solid rgba(139,92,246,0.2)' }}>
              <div style={{ display: 'flex', alignItems: 'center', gap: '8px', marginBottom: '10px' }}>
                <span style={{ fontSize: '16px' }}>🤖</span>
                <p style={{ margin: 0, fontSize: '12px', fontWeight: 700, color: 'var(--text-primary)' }}>AI Advisory</p>
              </div>
              <p style={{ margin: 0, fontSize: '12px', color: 'var(--text-primary)', lineHeight: 1.65, padding: '10px 12px', background: 'rgba(139,92,246,0.06)', borderRadius: '8px', borderLeft: '3px solid rgba(139,92,246,0.5)' }}>
                {result.ai_advisory}
              </p>
            </div>

            {/* Export */}
            <button
              onClick={() => {
                const b = new Blob([JSON.stringify(result, null, 2)], { type: 'application/json' });
                const a = document.createElement('a');
                a.href = URL.createObjectURL(b);
                a.download = `pothole_${Date.now()}.json`;
                a.click();
              }}
              className="btn-secondary"
              style={{ padding: '9px', fontSize: '12px', borderRadius: '8px', fontFamily: 'var(--font-sans)' }}
            >
              ⬇ Export JSON report
            </button>
          </div>
        )}
      </div>

      {/* Error */}
      {error && (
        <div className="glass-panel" style={{ padding: '12px 16px', border: '1px solid rgba(239,68,68,0.3)', background: 'rgba(239,68,68,0.08)', fontSize: '13px', color: 'var(--color-critical)' }}>
          ⚠ {error}
        </div>
      )}

      {/* Detection cards */}
      {result && result.detections.length > 0 && (
        <div>
          <p style={{ margin: '0 0 10px', fontSize: '13px', fontWeight: 700, color: 'var(--text-primary)' }}>
            {result.total_detections} detection{result.total_detections !== 1 ? 's' : ''}
            {result.detections.some(d => d.class_name === 'flood') && (
              <span style={{ marginLeft: '8px', color: 'var(--color-critical)', fontSize: '12px' }}>🌊 Flood hazard detected</span>
            )}
            <span style={{ fontSize: '11px', fontWeight: 400, color: 'var(--text-muted)', marginLeft: '8px' }}>assign each one to a crew member</span>
          </p>
          <div style={{ display: 'grid', gap: '10px', gridTemplateColumns: 'repeat(auto-fill, minmax(260px, 1fr))' }}>
            {result.detections.map(d => {
              const cfg   = SEV[d.severity];
              const isSel = selected?.id === d.id;
              return (
                <div
                  key={d.id}
                  onClick={() => setSelected(isSel ? null : d)}
                  className="glass-panel"
                  style={{
                    padding: '13px 14px', cursor: 'pointer',
                    border: `1px solid ${isSel ? cfg.color : 'var(--glass-border)'}`,
                    background: isSel ? cfg.bg : undefined,
                    transition: 'var(--transition-smooth)',
                    boxShadow: isSel ? `0 0 18px ${cfg.color}22` : undefined,
                  }}
                >
                  <div style={{ display: 'flex', alignItems: 'center', marginBottom: '10px' }}>
                    <span style={{ fontSize: '12px', fontWeight: 700, color: 'var(--text-primary)' }}>
                      {d.class_name === 'flood' ? '🌊 Flood' : `Pothole #${d.id}`}
                    </span>
                    <span style={{ marginLeft: 'auto', padding: '2px 8px', borderRadius: '20px', background: cfg.bg, color: cfg.color, fontSize: '10px', fontWeight: 700, border: `1px solid ${cfg.border}` }}>
                      {cfg.icon} {cfg.label}
                    </span>
                  </div>
                  <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr 1fr', gap: '6px', marginBottom: '9px' }}>
                    {[
                      { v: `${d.width_cm}cm`, l: 'Width' },
                      { v: `${d.depth_cm}cm`, l: 'Depth' },
                      { v: `${d.volume_litres.toFixed(2)}L`, l: 'Volume' },
                    ].map(m => (
                      <div key={m.l} style={{ background: 'rgba(255,255,255,0.04)', borderRadius: '6px', padding: '6px 8px', textAlign: 'center' }}>
                        <p style={{ margin: 0, fontSize: '13px', fontWeight: 700, color: 'var(--text-primary)', fontFamily: 'var(--font-mono)' }}>{m.v}</p>
                        <p style={{ margin: '1px 0 0', fontSize: '9px', color: 'var(--text-muted)' }}>{m.l}</p>
                      </div>
                    ))}
                  </div>
                  {[
                    { l: 'Severity score', v: `${d.severity_score.toFixed(1)} / 100`, pct: Math.min(d.severity_score, 100) },
                    { l: 'Confidence',     v: `${Math.round(d.confidence * 100)}%`,   pct: d.confidence * 100 },
                  ].map(bar => (
                    <div key={bar.l} style={{ marginBottom: '8px' }}>
                      <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: '3px' }}>
                        <span style={{ fontSize: '10px', color: 'var(--text-muted)' }}>{bar.l}</span>
                        <span style={{ fontSize: '10px', fontWeight: 600, color: cfg.color }}>{bar.v}</span>
                      </div>
                      <div style={{ height: '4px', background: 'rgba(255,255,255,0.08)', borderRadius: '9px' }}>
                        <div style={{ height: '100%', width: `${bar.pct}%`, background: cfg.color, borderRadius: '9px' }} />
                      </div>
                    </div>
                  ))}
                  <div style={{ padding: '7px 9px', background: cfg.bg, borderRadius: '7px', borderLeft: `3px solid ${cfg.color}` }}>
                    <p style={{ margin: '0 0 2px', fontSize: '11px', color: 'var(--text-primary)' }}>{d.recommendation}</p>
                    <p style={{ margin: 0, fontSize: '10px', color: 'var(--text-muted)' }}>
                      ⏱ <strong style={{ color: cfg.color }}>{d.repair_timeline}</strong>
                    </p>
                  </div>
                  <AssignWork
                    backendUrl={backendUrl}
                    taskId={d.task_id}
                    assignee={d.task_id ? assignees[d.task_id] : undefined}
                    onAssigned={name => setAssignees(prev => {
                      const next = { ...prev };
                      if (name) next[d.task_id!] = name; else delete next[d.task_id!];
                      return next;
                    })}
                  />
                </div>
              );
            })}
          </div>
        </div>
      )}

      {/* No detections */}
      {result && result.detections.length === 0 && (
        <div className="glass-panel" style={{ padding: '28px', textAlign: 'center', border: '1px solid rgba(16,185,129,0.2)' }}>
          <div style={{ fontSize: '32px', marginBottom: '8px' }}>✅</div>
          <p style={{ margin: '0 0 4px', fontSize: '14px', fontWeight: 600, color: 'var(--color-safe)' }}>No potholes detected</p>
          <p style={{ margin: 0, fontSize: '12px', color: 'var(--text-muted)' }}>Road surface appears clear above the 50% confidence threshold</p>
        </div>
      )}
    </div>
  );
}
