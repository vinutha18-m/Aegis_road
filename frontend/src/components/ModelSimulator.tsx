import React, { useState, useEffect, useRef } from 'react';
import { Play, Pause, RefreshCw, Car, Compass, ShieldAlert } from 'lucide-react';

interface TelemetryPoint {
  time: number;
  vibration_z: number;
  vibration_x: number;
  vibration_y: number;
  speed: number;
  wetness: number;
  temperature: number;
  roughness_index: number;
}

interface PredictionData {
  prediction: string;
  probabilities: Record<string, number>;
  severity: {
    level: string;
    color: string;
    bg_color: string;
    text_color: string;
    explanation: string;
  };
}

interface ModelSimulatorProps {
  backendUrl: string;
}

// Road Profiles for simulation
interface RoadProfile {
  name: string;
  description: string;
  baseParams: {
    vibration_x: number;
    vibration_y: number;
    vibration_z: number;
    speed: number;
    wetness: number;
    temperature: number;
    roughness_index: number;
  };
  volatility: {
    vibration: number;
    speed: number;
  };
  potholeChance?: number; // Chance to inject a pothole spike
}

const ROAD_PROFILES: Record<string, RoadProfile> = {
  "highway": {
    name: "Expressway (Dry & Smooth)",
    description: "Dry asphalt highway with minimal structural defects. Cruising speeds.",
    baseParams: { vibration_x: 0.05, vibration_y: 0.05, vibration_z: 1.0, speed: 100, wetness: 5, temperature: 25, roughness_index: 0.08 },
    volatility: { vibration: 0.01, speed: 2 }
  },
  "wet_city": {
    name: "Urban Ring (Rainy conditions)",
    description: "City bypass with continuous wet asphalt. Higher hydroplaning risk.",
    baseParams: { vibration_x: 0.07, vibration_y: 0.06, vibration_z: 1.02, speed: 65, wetness: 80, temperature: 13, roughness_index: 0.15 },
    volatility: { vibration: 0.02, speed: 4 }
  },
  "potholed_street": {
    name: "Neglected Suburb (Pothole Hazard)",
    description: "Damaged structural pavement with cracks and random severe potholes.",
    baseParams: { vibration_x: 0.12, vibration_y: 0.10, vibration_z: 1.10, speed: 45, wetness: 15, temperature: 18, roughness_index: 0.45 },
    volatility: { vibration: 0.08, speed: 5 },
    potholeChance: 0.08 // 8% chance per update
  },
  "gravel_track": {
    name: "Unpaved Country Road (Gravel)",
    description: "Rough unpaved gravel. Steady high-frequency vibrations in all directions.",
    baseParams: { vibration_x: 0.40, vibration_y: 0.32, vibration_z: 1.30, speed: 35, wetness: 20, temperature: 15, roughness_index: 0.85 },
    volatility: { vibration: 0.06, speed: 3 }
  },
  "icy_pass": {
    name: "Freezing Mountain Pass (Black Ice)",
    description: "Shaded sub-zero mountain turns. High slickness, freezing temperatures.",
    baseParams: { vibration_x: 0.10, vibration_y: 0.08, vibration_z: 1.01, speed: 30, wetness: 90, temperature: -2.5, roughness_index: 0.20 },
    volatility: { vibration: 0.02, speed: 2 }
  }
};

export const ModelSimulator: React.FC<ModelSimulatorProps> = ({ backendUrl }) => {
  const [profileKey, setProfileKey] = useState<string>("highway");
  const [isRunning, setIsRunning] = useState<boolean>(true);
  const [telemetryHistory, setTelemetryHistory] = useState<TelemetryPoint[]>([]);
  const [latestPrediction, setLatestPrediction] = useState<PredictionData | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [distanceTraveled, setDistanceTraveled] = useState<number>(0);
  const [logMessages, setLogMessages] = useState<string[]>([]);
  
  const simulationTimerRef = useRef<any>(null);
  const activeProfile = ROAD_PROFILES[profileKey];
  const maxHistoryPoints = 30;

  // Initialize history
  useEffect(() => {
    const initHistory: TelemetryPoint[] = [];
    const p = ROAD_PROFILES[profileKey];
    for (let i = 0; i < maxHistoryPoints; i++) {
      initHistory.push({
        time: Date.now() - (maxHistoryPoints - i) * 300,
        vibration_z: p.baseParams.vibration_z,
        vibration_x: p.baseParams.vibration_x,
        vibration_y: p.baseParams.vibration_y,
        speed: p.baseParams.speed,
        wetness: p.baseParams.wetness,
        temperature: p.baseParams.temperature,
        roughness_index: p.baseParams.roughness_index
      });
    }
    setTelemetryHistory(initHistory);
    setDistanceTraveled(0);
    setLogMessages([`Initialized telemetry session on ${p.name}`]);
  }, [profileKey]);

  // Simulation engine
  useEffect(() => {
    if (isRunning) {
      simulationTimerRef.current = setInterval(() => {
        generateTelemetryUpdate();
      }, 350); // Fetch/generate every 350ms
    } else {
      if (simulationTimerRef.current) clearInterval(simulationTimerRef.current);
    }
    return () => {
      if (simulationTimerRef.current) clearInterval(simulationTimerRef.current);
    };
  }, [isRunning, profileKey, telemetryHistory]);

  const addLogMessage = (msg: string) => {
    setLogMessages(prev => [msg, ...prev.slice(0, 15)]);
  };

  const generateTelemetryUpdate = async () => {
    const p = ROAD_PROFILES[profileKey];
    
    // Simulate telemetry values with fluctuations
    let vibZ = p.baseParams.vibration_z + (Math.random() - 0.5) * p.volatility.vibration * 2;
    let vibX = p.baseParams.vibration_x + (Math.random() - 0.5) * p.volatility.vibration;
    let vibY = p.baseParams.vibration_y + (Math.random() - 0.5) * p.volatility.vibration;
    let currentSpeed = p.baseParams.speed + (Math.random() - 0.5) * p.volatility.speed * 2;
    let currentTemp = p.baseParams.temperature + (Math.random() - 0.5) * 0.2;
    let currentWet = Math.max(0, Math.min(100, p.baseParams.wetness + (Math.random() - 0.5) * 2));
    let roughness = Math.max(0, Math.min(1.0, p.baseParams.roughness_index + (Math.random() - 0.5) * 0.05));
    
    // Enforce limits
    vibX = Math.max(0.01, vibX);
    vibY = Math.max(0.01, vibY);
    currentSpeed = Math.max(5, currentSpeed);

    // Simulate pothole spike event
    let isPotholeImpact = false;
    if (p.potholeChance && Math.random() < p.potholeChance) {
      isPotholeImpact = true;
      vibZ = 2.0 + Math.random() * 0.8; // High vertical impact spike
      vibX = 0.35 + Math.random() * 0.2; // Sideways slip
      vibY = 0.25 + Math.random() * 0.15; // Sudden deceleration shock
      currentSpeed = currentSpeed - 5;    // Sudden speed loss
      roughness = 0.85;
    }

    const newPoint: TelemetryPoint = {
      time: Date.now(),
      vibration_z: parseFloat(vibZ.toFixed(3)),
      vibration_x: parseFloat(vibX.toFixed(3)),
      vibration_y: parseFloat(vibY.toFixed(3)),
      speed: parseFloat(currentSpeed.toFixed(1)),
      wetness: parseFloat(currentWet.toFixed(1)),
      temperature: parseFloat(currentTemp.toFixed(1)),
      roughness_index: parseFloat(roughness.toFixed(3))
    };

    const newHistory = [...telemetryHistory.slice(1), newPoint];
    setTelemetryHistory(newHistory);
    setDistanceTraveled(prev => prev + (currentSpeed * 0.35) / 3600); // Distance in km

    if (isPotholeImpact) {
      addLogMessage("⚠️ ALERT: Sudden vertical Z-axis telemetry anomaly! Severe impact detected.");
    }

    // Call predict API
    try {
      const response = await fetch(`${backendUrl}/predict`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(newPoint)
      });
      if (response.ok) {
        const pred: PredictionData = await response.json();
        setLatestPrediction(pred);
        setError(null);
      } else {
        setError("API returns error");
      }
    } catch (err) {
      setError("Is backend running? Predict connection lost.");
    }
  };

  // Helper to draw SVG lines for history
  const chartHeight = 80;
  const chartWidth = 320;
  const drawSvgPath = (extractor: (pt: TelemetryPoint) => number, minVal: number, maxVal: number) => {
    if (telemetryHistory.length < 2) return '';
    const range = maxVal - minVal;
    
    return telemetryHistory.map((pt, idx) => {
      const x = (idx / (maxHistoryPoints - 1)) * chartWidth;
      const val = extractor(pt);
      const normalizedVal = range > 0 ? (val - minVal) / range : 0.5;
      const y = chartHeight - normalizedVal * chartHeight;
      const prefix = idx === 0 ? 'M' : 'L';
      return `${prefix} ${x.toFixed(1)},${y.toFixed(1)}`;
    }).join(' ');
  };

  return (
    <div style={{ display: 'grid', gridTemplateColumns: '1fr 340px', gap: '24px' }}>
      
      {/* Simulation Screen */}
      <div style={{ display: 'flex', flexDirection: 'column', gap: '20px' }}>
        
        {/* Profile Selector & Controls */}
        <div className="glass-panel" style={{ padding: '20px', display: 'flex', flexWrap: 'wrap', justifyContent: 'space-between', alignItems: 'center', gap: '16px' }}>
          <div>
            <div style={{ fontSize: '12px', fontWeight: 600, color: 'var(--text-muted)', marginBottom: '6px', textTransform: 'uppercase' }}>Select Test Route Profile</div>
            <select 
              className="form-input" 
              style={{ padding: '10px', fontSize: '14px', width: '280px', background: 'rgba(0,0,0,0.3)' }}
              value={profileKey}
              onChange={(e) => setProfileKey(e.target.value)}
            >
              <option value="highway">🚗 Expressway (Dry & Smooth)</option>
              <option value="wet_city">🌧️ Urban Ring (Rainy Pavement)</option>
              <option value="potholed_street">⚠️ Neglected Suburb (Pothole Hazard)</option>
              <option value="gravel_track">🪵 Unpaved Country Road (Gravel)</option>
              <option value="icy_pass">❄️ Freezing Mountain Pass (Black Ice)</option>
            </select>
          </div>

          <div style={{ display: 'flex', gap: '12px', alignItems: 'center' }}>
            <button 
              className="btn-secondary" 
              style={{ display: 'flex', alignItems: 'center', gap: '6px', padding: '10px 16px' }}
              onClick={() => setIsRunning(!isRunning)}
            >
              {isRunning ? (
                <>
                  <Pause size={16} fill="white" />
                  <span>Pause Stream</span>
                </>
              ) : (
                <>
                  <Play size={16} fill="white" />
                  <span>Resume Stream</span>
                </>
              )}
            </button>
            <button 
              className="btn-secondary" 
              style={{ display: 'flex', alignItems: 'center', gap: '6px', padding: '10px' }}
              onClick={() => {
                setDistanceTraveled(0);
                setLogMessages([`Session reset on ${activeProfile.name}`]);
              }}
              title="Reset trip metrics"
            >
              <RefreshCw size={16} />
            </button>
          </div>
        </div>

        {/* Live Visualization Display */}
        <div className="glass-panel" style={{ padding: '24px', flex: 1, display: 'flex', flexDirection: 'column', gap: '20px' }}>
          
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', borderBottom: '1px solid rgba(255,255,255,0.08)', paddingBottom: '12px' }}>
            <div>
              <h2 style={{ fontSize: '18px', fontWeight: 700 }}>Telemetry HUD Stream</h2>
              <p style={{ fontSize: '13px', color: 'var(--text-muted)' }}>{activeProfile.description}</p>
            </div>
            
            {/* Trip summary */}
            <div style={{ textAlign: 'right' }}>
              <div style={{ fontSize: '11px', color: 'var(--text-muted)', fontWeight: 600, textTransform: 'uppercase' }}>Session Distance</div>
              <div className="code-font" style={{ fontSize: '18px', fontWeight: 800, color: 'var(--color-primary)' }}>{distanceTraveled.toFixed(3)} km</div>
            </div>
          </div>

          {/* Scrolling Sensor Graphs Grid */}
          <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '20px' }}>
            
            {/* Vibration Z (Vertical shocks) */}
            <div className="glass-panel" style={{ padding: '16px', background: 'rgba(0,0,0,0.15)' }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '13px', marginBottom: '8px' }}>
                <span style={{ fontWeight: 600, display: 'flex', alignItems: 'center', gap: '4px' }}>
                  <Car size={14} style={{ color: 'var(--color-primary)' }} /> Vertical Shock (Z-axis)
                </span>
                <span className="code-font" style={{ color: 'var(--color-primary)', fontWeight: 600 }}>
                  {telemetryHistory[telemetryHistory.length - 1]?.vibration_z.toFixed(2)} G
                </span>
              </div>
              <svg width="100%" height={chartHeight} viewBox={`0 0 ${chartWidth} ${chartHeight}`} style={{ overflow: 'visible' }}>
                {/* Horizontal baseline 1.0G */}
                <line x1="0" y1={chartHeight / 2} x2={chartWidth} y2={chartHeight / 2} stroke="rgba(255,255,255,0.1)" strokeDasharray="3" />
                <path
                  d={drawSvgPath((pt) => pt.vibration_z, 0.5, 2.5)}
                  fill="none"
                  stroke="var(--color-primary)"
                  strokeWidth="2"
                />
              </svg>
            </div>

            {/* Combined Lateral/Longitudinal Vibration */}
            <div className="glass-panel" style={{ padding: '16px', background: 'rgba(0,0,0,0.15)' }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '13px', marginBottom: '8px' }}>
                <span style={{ fontWeight: 600, display: 'flex', alignItems: 'center', gap: '4px' }}>
                  <Compass size={14} style={{ color: 'var(--color-rough)' }} /> Multi-Axis Sway (X/Y)
                </span>
                <span className="code-font" style={{ color: 'var(--color-rough)', fontWeight: 600 }}>
                  X:{telemetryHistory[telemetryHistory.length - 1]?.vibration_x.toFixed(2)} | Y:{telemetryHistory[telemetryHistory.length - 1]?.vibration_y.toFixed(2)}
                </span>
              </div>
              <svg width="100%" height={chartHeight} viewBox={`0 0 ${chartWidth} ${chartHeight}`} style={{ overflow: 'visible' }}>
                <path
                  d={drawSvgPath((pt) => pt.vibration_x, 0.0, 1.0)}
                  fill="none"
                  stroke="var(--color-rough)"
                  strokeWidth="1.5"
                  opacity="0.8"
                />
                <path
                  d={drawSvgPath((pt) => pt.vibration_y, 0.0, 1.0)}
                  fill="none"
                  stroke="#a855f7" // Purple
                  strokeWidth="1.5"
                  opacity="0.6"
                />
              </svg>
            </div>
          </div>

          {/* Secondary Telemetry Grid */}
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(4, 1fr)', gap: '12px', textAlign: 'center' }}>
            <div className="glass-panel" style={{ padding: '12px', background: 'rgba(255,255,255,0.02)' }}>
              <div style={{ fontSize: '10px', color: 'var(--text-muted)', fontWeight: 600, textTransform: 'uppercase' }}>Speed</div>
              <div className="code-font" style={{ fontSize: '16px', fontWeight: 700 }}>{telemetryHistory[telemetryHistory.length - 1]?.speed.toFixed(0)} <span style={{ fontSize: '10px', fontWeight: 400 }}>km/h</span></div>
            </div>
            <div className="glass-panel" style={{ padding: '12px', background: 'rgba(255,255,255,0.02)' }}>
              <div style={{ fontSize: '10px', color: 'var(--text-muted)', fontWeight: 600, textTransform: 'uppercase' }}>Wetness</div>
              <div className="code-font" style={{ fontSize: '16px', fontWeight: 700 }}>{telemetryHistory[telemetryHistory.length - 1]?.wetness.toFixed(0)}%</div>
            </div>
            <div className="glass-panel" style={{ padding: '12px', background: 'rgba(255,255,255,0.02)' }}>
              <div style={{ fontSize: '10px', color: 'var(--text-muted)', fontWeight: 600, textTransform: 'uppercase' }}>Temperature</div>
              <div className="code-font" style={{ fontSize: '16px', fontWeight: 700, color: (telemetryHistory[telemetryHistory.length - 1]?.temperature <= 2) ? 'var(--color-critical)' : 'inherit' }}>
                {telemetryHistory[telemetryHistory.length - 1]?.temperature.toFixed(1)}°C
              </div>
            </div>
            <div className="glass-panel" style={{ padding: '12px', background: 'rgba(255,255,255,0.02)' }}>
              <div style={{ fontSize: '10px', color: 'var(--text-muted)', fontWeight: 600, textTransform: 'uppercase' }}>Roughness</div>
              <div className="code-font" style={{ fontSize: '16px', fontWeight: 700 }}>{telemetryHistory[telemetryHistory.length - 1]?.roughness_index.toFixed(2)}</div>
            </div>
          </div>
        </div>

      </div>

      {/* Prediction Output & Event Console */}
      <div style={{ display: 'flex', flexDirection: 'column', gap: '20px' }}>
        
        {/* Prediction Card */}
        <div className="glass-panel glass-panel-glow" style={{ padding: '24px', flexShrink: 0 }}>
          <div style={{ fontSize: '12px', fontWeight: 600, color: 'var(--text-muted)', textTransform: 'uppercase', marginBottom: '8px' }}>Real-time Classification</div>
          
          {error ? (
            <div style={{ color: 'var(--color-severe)', fontSize: '13px', display: 'flex', alignItems: 'center', gap: '6px' }}>
              <ShieldAlert size={16} /> <span>{error}</span>
            </div>
          ) : latestPrediction ? (
            <div style={{ display: 'flex', flexDirection: 'column', gap: '16px' }}>
              <div>
                <div style={{ fontSize: '28px', fontWeight: 900, color: latestPrediction.severity.color, textShadow: `0 0 12px ${latestPrediction.severity.color}35` }}>
                  {latestPrediction.prediction}
                </div>
                <div style={{ display: 'flex', alignItems: 'center', gap: '6px', marginTop: '6px' }}>
                  <span style={{ 
                    width: '10px', 
                    height: '10px', 
                    borderRadius: '50%', 
                    backgroundColor: latestPrediction.severity.color,
                    boxShadow: `0 0 6px ${latestPrediction.severity.color}`
                  }}></span>
                  <span style={{ fontSize: '12px', fontWeight: 700, color: latestPrediction.severity.color, textTransform: 'uppercase', letterSpacing: '0.05em' }}>
                    {latestPrediction.severity.level} Risk Condition
                  </span>
                </div>
              </div>

              <div style={{ fontSize: '13px', color: 'var(--text-muted)', lineHeight: 1.5, background: 'rgba(0,0,0,0.1)', padding: '12px', borderRadius: '8px', borderLeft: `3px solid ${latestPrediction.severity.color}` }}>
                {latestPrediction.severity.explanation}
              </div>

              {/* Quick probabilities gauge bar */}
              <div>
                <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '11px', color: 'var(--text-muted)', fontWeight: 600, textTransform: 'uppercase', marginBottom: '6px' }}>
                  <span>Confidence Index</span>
                  <span className="code-font" style={{ color: latestPrediction.severity.color }}>
                    {Math.round((latestPrediction.probabilities[latestPrediction.prediction] || 0) * 100)}%
                  </span>
                </div>
                <div style={{ height: '4px', width: '100%', backgroundColor: 'rgba(255,255,255,0.05)', borderRadius: '2px', overflow: 'hidden' }}>
                  <div style={{ 
                    height: '100%', 
                    width: `${(latestPrediction.probabilities[latestPrediction.prediction] || 0) * 100}%`, 
                    backgroundColor: latestPrediction.severity.color,
                    boxShadow: `0 0 6px ${latestPrediction.severity.color}`
                  }}></div>
                </div>
              </div>
            </div>
          ) : (
            <div style={{ fontSize: '13px', color: 'var(--text-muted)' }}>Awaiting telemetry buffer...</div>
          )}
        </div>

        {/* Live Event Console */}
        <div className="glass-panel" style={{ padding: '20px', flex: 1, display: 'flex', flexDirection: 'column', overflow: 'hidden' }}>
          <div style={{ fontSize: '12px', fontWeight: 600, color: 'var(--text-muted)', textTransform: 'uppercase', borderBottom: '1px solid rgba(255,255,255,0.08)', paddingBottom: '8px', marginBottom: '10px' }}>
            Event Log Console
          </div>
          <div style={{ flex: 1, overflowY: 'auto', display: 'flex', flexDirection: 'column', gap: '8px', fontSize: '12px', fontFamily: 'var(--font-mono)' }}>
            {logMessages.map((msg, idx) => {
              const isAlert = msg.includes("⚠️") || msg.includes("ALERT");
              return (
                <div key={idx} style={{ 
                  color: isAlert ? 'var(--color-severe)' : 'var(--text-muted)', 
                  borderLeft: `2px solid ${isAlert ? 'var(--color-severe)' : 'rgba(255,255,255,0.1)'}`,
                  paddingLeft: '8px',
                  lineHeight: '1.4'
                }}>
                  {msg}
                </div>
              );
            })}
          </div>
        </div>

      </div>

    </div>
  );
};
export default ModelSimulator;
