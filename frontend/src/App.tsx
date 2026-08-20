import { Cpu, Shield, ShieldAlert, ShieldCheck } from 'lucide-react';
import { useEffect, useState } from 'react';
import { CameraCapture } from './components/CameraCapture';
import { MetricDashboard } from './components/MetricDashboard';
import { ModelSimulator } from './components/ModelSimulator';
import { RepairLog } from './components/RepairLog';
import { RoadMap } from './components/RoadMap';
import { TestingWorkbench } from './components/TestingWorkbench';

// Where the FastAPI server lives. Local dev falls back to 127.0.0.1, but a
// deployed build MUST be given VITE_BACKEND_URL at build time — Vite inlines
// this value into the bundle, so on Vercel the fallback would point the
// visitor's browser at their own machine and nothing would connect.
const BACKEND_URL = import.meta.env.VITE_BACKEND_URL ?? "http://127.0.0.1:8000";

type TabId = 'map' | 'simulator' | 'workbench' | 'metrics' | 'camera' | 'worklog';

function App() {
  const [activeTab,      setActiveTab]      = useState<TabId>('map');
  const [isConnected,    setIsConnected]    = useState<boolean>(false);
  const [isRetraining,   setIsRetraining]   = useState<boolean>(false);
  const [retrainSuccess, setRetrainSuccess] = useState<boolean | null>(null);

  const checkConnection = async () => {
    try {
      const response = await fetch(`${BACKEND_URL}/`);
      setIsConnected(response.ok);
    } catch {
      setIsConnected(false);
    }
  };

  useEffect(() => {
    checkConnection();
    const interval = setInterval(checkConnection, 5000);
    return () => clearInterval(interval);
  }, []);

  const handleRetrain = async () => {
    setIsRetraining(true);
    setRetrainSuccess(null);
    try {
      const response = await fetch(`${BACKEND_URL}/retrain`, { method: 'POST' });
      if (response.ok) { setRetrainSuccess(true); setIsConnected(true); }
      else              { setRetrainSuccess(false); }
    } catch {
      setRetrainSuccess(false);
    } finally {
      setIsRetraining(false);
    }
  };

  const isMapActive = activeTab === 'map';

  return (
    <div style={{ minHeight: '100vh', display: 'flex', flexDirection: 'column' }}>

      {/* ── Header ── */}
      <header className="app-header" style={{ padding: '16px 24px', display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>

        {/* Logo */}
        <div style={{ display: 'flex', alignItems: 'center', gap: '12px' }}>
          <div style={{ background: 'linear-gradient(135deg, var(--color-primary), #2563eb)', padding: '10px', borderRadius: '12px', display: 'flex', alignItems: 'center', justifyContent: 'center', boxShadow: '0 4px 12px rgba(59, 130, 246, 0.3)' }}>
            <Shield size={24} style={{ color: 'white' }} />
          </div>
          <div>
            <h1 style={{ fontSize: '20px', fontWeight: 800, letterSpacing: '-0.02em', background: 'linear-gradient(90deg, #ffffff, #9ca3af)', WebkitBackgroundClip: 'text', WebkitTextFillColor: 'transparent' }}>
              AegisRoad
            </h1>
            <p style={{ fontSize: '11px', color: 'var(--text-muted)', fontWeight: 500, letterSpacing: '0.02em', textTransform: 'uppercase' }}>
              Intelligent Road Condition Analytics
            </p>
          </div>
        </div>

        {/* Tab controls */}
        <div className="glass-panel" style={{ padding: '4px', display: 'flex', gap: '4px', borderRadius: '12px' }}>
          {(
            [
              { id: 'map',       label: 'Live Navigation Map' },
              { id: 'simulator', label: 'Real-time Simulation' },
              { id: 'workbench', label: 'Testing Workbench' },
              { id: 'metrics',   label: 'Model Performance' },
              { id: 'camera',    label: '📷 Camera Analyser' },
              { id: 'worklog',   label: '🧰 Repair Work Log' },
            ] as { id: TabId; label: string }[]
          ).map(tab => (
            <button
              key={tab.id}
              className={activeTab === tab.id ? 'btn-primary' : 'btn-secondary'}
              style={{ border: 'none', padding: '8px 16px', fontSize: '13px', borderRadius: '8px', fontFamily: 'var(--font-sans)', position: 'relative' }}
              onClick={() => setActiveTab(tab.id)}
            >
              {tab.label}
              {/* NEW badge only on camera tab */}
              {tab.id === 'camera' && (
                <span style={{
                  position: 'absolute', top: '-5px', right: '-5px',
                  background: 'var(--color-safe)', color: '#fff',
                  fontSize: '8px', fontWeight: 700,
                  padding: '2px 5px', borderRadius: '8px', lineHeight: '13px',
                }}>
                  NEW
                </span>
              )}
            </button>
          ))}
        </div>

        {/* Connection status */}
        <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
          {isConnected ? (
            <div className="glass-panel" style={{ padding: '6px 12px', display: 'flex', alignItems: 'center', gap: '8px', borderRadius: '8px', fontSize: '12px', border: '1px solid rgba(16, 185, 129, 0.2)' }}>
              <ShieldCheck size={14} style={{ color: 'var(--color-safe)' }} />
              <span style={{ color: 'var(--color-safe)', fontWeight: 600 }}>API CONNECTED</span>
              <span className="status-dot status-dot-active"></span>
            </div>
          ) : (
            <div className="glass-panel" style={{ padding: '6px 12px', display: 'flex', alignItems: 'center', gap: '8px', borderRadius: '8px', fontSize: '12px', border: '1px solid rgba(239, 68, 68, 0.2)' }}>
              <ShieldAlert size={14} style={{ color: 'var(--color-critical)' }} />
              <span style={{ color: 'var(--color-critical)', fontWeight: 600 }}>API DISCONNECTED</span>
              <span className="status-dot status-dot-inactive"></span>
            </div>
          )}
        </div>
      </header>

      {/* ── Main ── */}
      <main style={{
        flex: 1,
        padding: isMapActive ? '16px 24px' : '32px 24px',
        maxWidth: isMapActive ? '100%' : '1280px',
        width: '100%',
        margin: '0 auto',
        display: 'flex',
        flexDirection: 'column',
      }}>

        {/* Retrain banner */}
        {retrainSuccess !== null && (
          <div className="glass-panel pulse-glow" style={{
            padding: '12px 20px', marginBottom: '20px', borderRadius: '10px',
            border: `1px solid ${retrainSuccess ? 'var(--color-safe)' : 'var(--color-critical)'}30`,
            background: `rgba(${retrainSuccess ? '16, 185, 129' : '239, 68, 68'}, 0.08)`,
            display: 'flex', justifyContent: 'space-between', alignItems: 'center', fontSize: '13px',
          }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
              <Cpu size={16} style={{ color: retrainSuccess ? 'var(--color-safe)' : 'var(--color-critical)' }} />
              <span>
                {retrainSuccess
                  ? 'Success: Telemetry dataset regenerated and Random Forest model retrained.'
                  : 'Error: Failed to train the model. Ensure Python environment is functioning.'}
              </span>
            </div>
            <button
              onClick={() => setRetrainSuccess(null)}
              style={{ background: 'transparent', border: 'none', color: 'var(--text-muted)', cursor: 'pointer', fontWeight: 'bold' }}
            >
              ✕
            </button>
          </div>
        )}

        {/* Tab content */}
        <div style={{ flex: 1, display: 'flex', flexDirection: 'column' }}>
          {activeTab === 'map'       && <RoadMap       backendUrl={BACKEND_URL} />}
          {activeTab === 'simulator' && <ModelSimulator backendUrl={BACKEND_URL} />}
          {activeTab === 'workbench' && <TestingWorkbench backendUrl={BACKEND_URL} />}
          {activeTab === 'metrics'   && (
            <MetricDashboard
              backendUrl={BACKEND_URL}
              onRetrainTrigger={handleRetrain}
              isRetraining={isRetraining}
            />
          )}
          {activeTab === 'camera'  && <CameraCapture backendUrl={BACKEND_URL} />}
          {activeTab === 'worklog' && <RepairLog     backendUrl={BACKEND_URL} />}
        </div>
      </main>

      {/* ── Footer ── */}
      <footer style={{ padding: '24px', borderTop: '1px solid var(--glass-border)', textAlign: 'center', fontSize: '11px', color: 'var(--text-muted)', background: 'rgba(10, 15, 29, 0.4)' }}>
        AegisRoad Edge Classifier • Developed with Scikit-Learn & React • Local Telemetry Network
      </footer>

    </div>
  );
}

export default App;