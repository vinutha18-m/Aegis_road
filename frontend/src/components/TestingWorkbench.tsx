import React, { useState, useEffect } from 'react';
import { Sliders, Zap, Thermometer, ShieldAlert, Navigation, HelpCircle, Activity } from 'lucide-react';

interface PredictionResponse {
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

interface TestingWorkbenchProps {
  backendUrl: string;
}

const PRESETS = [
  {
    name: "Highway Cruise (Dry)",
    icon: "🚗",
    values: { vibration_x: 0.05, vibration_y: 0.05, vibration_z: 1.0, speed: 100, wetness: 5, temperature: 25, roughness_index: 0.08 }
  },
  {
    name: "Wet Asphalt (Rain)",
    icon: "🌧️",
    values: { vibration_x: 0.07, vibration_y: 0.06, vibration_z: 1.02, speed: 75, wetness: 85, temperature: 14, roughness_index: 0.12 }
  },
  {
    name: "Severe Pothole Impact",
    icon: "⚠️",
    values: { vibration_x: 0.35, vibration_y: 0.22, vibration_z: 2.1, speed: 35, wetness: 20, temperature: 18, roughness_index: 0.72 }
  },
  {
    name: "Gravel Road Bumps",
    icon: "🪵",
    values: { vibration_x: 0.42, vibration_y: 0.35, vibration_z: 1.35, speed: 40, wetness: 10, temperature: 20, roughness_index: 0.85 }
  },
  {
    name: "Black Ice Hazard",
    icon: "❄️",
    values: { vibration_x: 0.15, vibration_y: 0.12, vibration_z: 1.01, speed: 30, wetness: 90, temperature: -3, roughness_index: 0.25 }
  }
];

export const TestingWorkbench: React.FC<TestingWorkbenchProps> = ({ backendUrl }) => {
  const [params, setParams] = useState({
    vibration_x: 0.05,
    vibration_y: 0.05,
    vibration_z: 1.0,
    speed: 60.0,
    wetness: 10.0,
    temperature: 20.0,
    roughness_index: 0.1
  });

  const [predictionData, setPredictionData] = useState<PredictionResponse | null>(null);
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const triggerPrediction = async (currentParams = params) => {
    setIsLoading(true);
    setError(null);
    try {
      const response = await fetch(`${backendUrl}/predict`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(currentParams)
      });
      if (!response.ok) {
        throw new Error('API server returned an error');
      }
      const data = await response.json();
      setPredictionData(data);
    } catch (err: any) {
      setError(err.message || 'Connection failed. Is the backend running?');
    } finally {
      setIsLoading(false);
    }
  };

  useEffect(() => {
    const timer = setTimeout(() => {
      triggerPrediction();
    }, 200); // Debounce slider changes
    return () => clearTimeout(timer);
  }, [params]);

  const handleSliderChange = (key: string, val: number) => {
    setParams(prev => ({
      ...prev,
      [key]: val
    }));
  };

  const loadPreset = (presetValues: typeof params) => {
    setParams(presetValues);
    triggerPrediction(presetValues);
  };

  return (
    <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '24px' }}>
      
      {/* Parameters Panel */}
      <div className="glass-panel" style={{ padding: '24px', display: 'flex', flexDirection: 'column', gap: '20px' }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: '10px', borderBottom: '1px solid rgba(255,255,255,0.08)', paddingBottom: '12px' }}>
          <Sliders style={{ color: 'var(--color-primary)' }} />
          <h2 style={{ fontSize: '18px', fontWeight: 600 }}>Telemetry Simulators</h2>
        </div>

        {/* Presets */}
        <div>
          <div style={{ fontSize: '12px', fontWeight: 600, color: 'var(--text-muted)', marginBottom: '8px', textTransform: 'uppercase' }}>Quick Presets</div>
          <div style={{ display: 'flex', flexWrap: 'wrap', gap: '8px' }}>
            {PRESETS.map((p, idx) => (
              <button 
                key={idx} 
                className="btn-secondary" 
                style={{ padding: '8px 12px', fontSize: '13px', display: 'flex', alignItems: 'center', gap: '6px' }}
                onClick={() => loadPreset(p.values)}
              >
                <span>{p.icon}</span>
                <span>{p.name}</span>
              </button>
            ))}
          </div>
        </div>

        {/* Sliders Grid */}
        <div style={{ display: 'flex', flexDirection: 'column', gap: '16px' }}>
          
          {/* Vibration Z */}
          <div>
            <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '14px', marginBottom: '6px' }}>
              <span style={{ display: 'flex', alignItems: 'center', gap: '6px', color: 'var(--text-muted)' }}>
                <Activity size={16} /> Vertical Vibration (Z-axis)
              </span>
              <span className="code-font" style={{ fontWeight: 600, color: 'var(--color-primary)' }}>{params.vibration_z.toFixed(2)} G</span>
            </div>
            <input 
              type="range" 
              className="slider-input" 
              min="0.5" 
              max="3.0" 
              step="0.05"
              value={params.vibration_z}
              onChange={(e) => handleSliderChange('vibration_z', parseFloat(e.target.value))}
            />
            <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '10px', color: 'var(--text-muted)', marginTop: '2px' }}>
              <span>Smooth (1.0G)</span>
              <span>Extreme Shock (3.0G)</span>
            </div>
          </div>

          {/* Vibration X & Y */}
          <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '16px' }}>
            <div>
              <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '13px', marginBottom: '6px' }}>
                <span style={{ color: 'var(--text-muted)' }}>Lateral Vib (X-axis)</span>
                <span className="code-font">{params.vibration_x.toFixed(2)} G</span>
              </div>
              <input 
                type="range" 
                className="slider-input" 
                min="0.0" 
                max="1.2" 
                step="0.02"
                value={params.vibration_x}
                onChange={(e) => handleSliderChange('vibration_x', parseFloat(e.target.value))}
              />
            </div>
            <div>
              <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '13px', marginBottom: '6px' }}>
                <span style={{ color: 'var(--text-muted)' }}>Longitudinal Vib (Y-axis)</span>
                <span className="code-font">{params.vibration_y.toFixed(2)} G</span>
              </div>
              <input 
                type="range" 
                className="slider-input" 
                min="0.0" 
                max="1.2" 
                step="0.02"
                value={params.vibration_y}
                onChange={(e) => handleSliderChange('vibration_y', parseFloat(e.target.value))}
              />
            </div>
          </div>

          <div style={{ borderTop: '1px solid rgba(255,255,255,0.04)', paddingTop: '16px', display: 'flex', flexDirection: 'column', gap: '16px' }}>
            {/* Speed */}
            <div>
              <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '14px', marginBottom: '6px' }}>
                <span style={{ display: 'flex', alignItems: 'center', gap: '6px', color: 'var(--text-muted)' }}>
                  <Navigation size={16} /> Vehicle Speed
                </span>
                <span className="code-font" style={{ fontWeight: 600, color: 'var(--color-primary)' }}>{params.speed.toFixed(0)} km/h</span>
              </div>
              <input 
                type="range" 
                className="slider-input" 
                min="10" 
                max="130" 
                step="5"
                value={params.speed}
                onChange={(e) => handleSliderChange('speed', parseFloat(e.target.value))}
              />
            </div>

            {/* Wetness */}
            <div>
              <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '14px', marginBottom: '6px' }}>
                <span style={{ display: 'flex', alignItems: 'center', gap: '6px', color: 'var(--text-muted)' }}>
                  <Zap size={16} /> Surface Wetness
                </span>
                <span className="code-font" style={{ fontWeight: 600, color: 'var(--color-primary)' }}>{params.wetness.toFixed(0)}%</span>
              </div>
              <input 
                type="range" 
                className="slider-input" 
                min="0" 
                max="100" 
                step="5"
                value={params.wetness}
                onChange={(e) => handleSliderChange('wetness', parseFloat(e.target.value))}
              />
            </div>

            {/* Temperature & Roughness */}
            <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '16px' }}>
              <div>
                <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '13px', marginBottom: '6px' }}>
                  <span style={{ display: 'flex', alignItems: 'center', gap: '4px', color: 'var(--text-muted)' }}>
                    <Thermometer size={14} /> Temp
                  </span>
                  <span className="code-font">{params.temperature.toFixed(1)}°C</span>
                </div>
                <input 
                  type="range" 
                  className="slider-input" 
                  min="-15" 
                  max="40" 
                  step="1"
                  value={params.temperature}
                  onChange={(e) => handleSliderChange('temperature', parseFloat(e.target.value))}
                />
              </div>
              <div>
                <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '13px', marginBottom: '6px' }}>
                  <span style={{ color: 'var(--text-muted)' }}>Roughness Index</span>
                  <span className="code-font">{params.roughness_index.toFixed(2)}</span>
                </div>
                <input 
                  type="range" 
                  className="slider-input" 
                  min="0.0" 
                  max="1.0" 
                  step="0.05"
                  value={params.roughness_index}
                  onChange={(e) => handleSliderChange('roughness_index', parseFloat(e.target.value))}
                />
              </div>
            </div>

          </div>
        </div>
      </div>

      {/* Results Panel */}
      <div style={{ display: 'flex', flexDirection: 'column', gap: '20px' }}>
        
        {/* Prediction Display */}
        <div className="glass-panel glass-panel-glow" style={{ padding: '24px', flex: 1, position: 'relative', overflow: 'hidden' }}>
          <div className="scanner-line"></div>
          
          <div style={{ display: 'flex', alignItems: 'center', gap: '10px', borderBottom: '1px solid rgba(255,255,255,0.08)', paddingBottom: '12px', marginBottom: '20px' }}>
            <HelpCircle style={{ color: 'var(--color-primary)' }} />
            <h2 style={{ fontSize: '18px', fontWeight: 600 }}>Classification Diagnostics</h2>
          </div>

          {error ? (
            <div style={{ padding: '40px 20px', textAlign: 'center', color: 'var(--color-severe)', display: 'flex', flexDirection: 'column', alignItems: 'center', gap: '12px' }}>
              <ShieldAlert size={48} />
              <div style={{ fontWeight: 600 }}>Backend Connection Failed</div>
              <div style={{ fontSize: '13px', color: 'var(--text-muted)' }}>{error}</div>
              <button className="btn-primary" style={{ marginTop: '12px' }} onClick={() => triggerPrediction()}>Retry Connection</button>
            </div>
          ) : isLoading && !predictionData ? (
            <div style={{ display: 'flex', flexDirection: 'column', alignItems: 'center', justifyContent: 'center', height: '200px', color: 'var(--text-muted)' }}>
              <div className="pulse-glow" style={{ width: '40px', height: '40px', borderRadius: '50%', border: '4px solid var(--color-primary)', borderTopColor: 'transparent', animation: 'spin 1s linear infinite' }}></div>
              <div style={{ marginTop: '16px', fontSize: '14px' }}>Performing Model Inference...</div>
            </div>
          ) : predictionData ? (
            <div style={{ display: 'flex', flexDirection: 'column', gap: '20px' }}>
              
              {/* Output Label & Severity Banner */}
              <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: '16px', background: 'rgba(0,0,0,0.15)', padding: '16px', borderRadius: '12px', border: '1px solid rgba(255,255,255,0.04)' }}>
                <div>
                  <div style={{ fontSize: '11px', color: 'var(--text-muted)', textTransform: 'uppercase', fontWeight: 600, letterSpacing: '0.05em' }}>Classified Condition</div>
                  <div style={{ fontSize: '24px', fontWeight: 800, color: predictionData.severity.color, textShadow: `0 0 10px ${predictionData.severity.color}40` }}>{predictionData.prediction}</div>
                </div>
                <div style={{ 
                  padding: '8px 16px', 
                  borderRadius: '30px', 
                  backgroundColor: predictionData.severity.bg_color,
                  border: `1px solid ${predictionData.severity.color}30`,
                  color: predictionData.severity.color,
                  fontWeight: 800,
                  fontSize: '13px',
                  textTransform: 'uppercase',
                  letterSpacing: '0.05em'
                }}>
                  {predictionData.severity.level} Risk
                </div>
              </div>

              {/* Explanatory text */}
              <div className="glass-panel" style={{ padding: '16px', backgroundColor: 'rgba(255,255,255,0.02)', borderLeft: `4px solid ${predictionData.severity.color}` }}>
                <div style={{ display: 'flex', gap: '8px', alignItems: 'flex-start' }}>
                  <ShieldAlert size={18} style={{ color: predictionData.severity.color, flexShrink: 0, marginTop: '2px' }} />
                  <div>
                    <h4 style={{ fontSize: '14px', fontWeight: 600, color: '#f3f4f6', marginBottom: '4px' }}>Expert System Analysis</h4>
                    <p style={{ fontSize: '13px', color: 'var(--text-muted)', lineHeight: 1.5 }}>
                      {predictionData.severity.explanation}
                    </p>
                  </div>
                </div>
              </div>

              {/* Probabilities distribution */}
              <div>
                <h4 style={{ fontSize: '13px', fontWeight: 600, color: 'var(--text-muted)', textTransform: 'uppercase', marginBottom: '12px', letterSpacing: '0.05em' }}>Softmax Class Probabilities</h4>
                <div style={{ display: 'flex', flexDirection: 'column', gap: '10px' }}>
                  {Object.entries(predictionData.probabilities).map(([cls, prob]) => {
                    const isSelected = cls === predictionData.prediction;
                    const percent = Math.round(prob * 100);
                    return (
                      <div key={cls} style={{ display: 'flex', flexDirection: 'column', gap: '4px' }}>
                        <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '13px', fontWeight: isSelected ? 600 : 400 }}>
                          <span style={{ color: isSelected ? 'var(--text-primary)' : 'var(--text-muted)' }}>
                            {cls} {isSelected && '👈'}
                          </span>
                          <span className="code-font" style={{ color: isSelected ? predictionData.severity.color : 'var(--text-muted)' }}>{percent}%</span>
                        </div>
                        {/* Progress track */}
                        <div style={{ height: '6px', width: '100%', backgroundColor: 'rgba(255,255,255,0.05)', borderRadius: '3px', overflow: 'hidden' }}>
                          <div style={{ 
                            height: '100%', 
                            width: `${percent}%`, 
                            backgroundColor: isSelected ? predictionData.severity.color : 'rgba(255,255,255,0.15)',
                            borderRadius: '3px',
                            boxShadow: isSelected ? `0 0 8px ${predictionData.severity.color}80` : 'none',
                            transition: 'width 0.3s cubic-bezier(0.4, 0, 0.2, 1)'
                          }}></div>
                        </div>
                      </div>
                    );
                  })}
                </div>
              </div>

            </div>
          ) : (
            <div style={{ display: 'flex', flexDirection: 'column', alignItems: 'center', justifyContent: 'center', height: '200px', color: 'var(--text-muted)' }}>
              No data. Adjust sliders to query the model.
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
export default TestingWorkbench;
