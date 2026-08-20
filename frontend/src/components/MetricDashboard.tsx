import React, { useState, useEffect } from 'react';
import { AreaChart, AlertCircle, TrendingUp, CheckSquare, ListTodo, RefreshCw } from 'lucide-react';

interface ClassMetrics {
  precision: number;
  recall: number;
  'f1-score': number;
  support: number;
}

interface RocCurve {
  fpr: number[];
  tpr: number[];
  auc: number;
}

interface MetricsData {
  accuracy: number;
  macro_f1: number;
  weighted_f1: number;
  class_metrics: Record<string, ClassMetrics>;
  confusion_matrix: number[][];
  confusion_matrix_normalized: number[][];
  classes: string[];
  feature_importances: Record<string, number>;
  roc_curves: Record<string, RocCurve>;
}

interface MetricDashboardProps {
  backendUrl: string;
  onRetrainTrigger: () => Promise<void>;
  isRetraining: boolean;
}

const CLASS_COLORS: Record<string, string> = {
  "Smooth (Dry)": "#10b981", // emerald
  "Smooth (Wet)": "#eab308", // amber
  "Potholes": "#f43f5e",     // rose
  "Rough / Gravel": "#f97316", // orange
  "Icy / Snow": "#ef4444"      // red
};

export const MetricDashboard: React.FC<MetricDashboardProps> = ({ backendUrl, onRetrainTrigger, isRetraining }) => {
  const [metrics, setMetrics] = useState<MetricsData | null>(null);
  const [isLoading, setIsLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [visibleRocClasses, setVisibleRocClasses] = useState<Record<string, boolean>>({});

  const fetchMetrics = async () => {
    setIsLoading(true);
    setError(null);
    try {
      const response = await fetch(`${backendUrl}/metrics`);
      if (!response.ok) {
        throw new Error('API server returned an error');
      }
      const data = await response.json();
      setMetrics(data);
      // Initialize all ROC lines as visible
      const visibility: Record<string, boolean> = {};
      data.classes.forEach((cls: string) => {
        visibility[cls] = true;
      });
      setVisibleRocClasses(visibility);
    } catch (err: any) {
      setError(err.message || 'Failed to load model metrics. Is the backend running?');
    } finally {
      setIsLoading(false);
    }
  };

  useEffect(() => {
    fetchMetrics();
  }, [backendUrl]);

  const handleRetrain = async () => {
    await onRetrainTrigger();
    fetchMetrics();
  };

  const toggleRocClass = (cls: string) => {
    setVisibleRocClasses(prev => ({
      ...prev,
      [cls]: !prev[cls]
    }));
  };

  if (isLoading) {
    return (
      <div style={{ display: 'flex', flexDirection: 'column', alignItems: 'center', justifyContent: 'center', height: '300px', color: 'var(--text-muted)' }}>
        <div className="pulse-glow" style={{ width: '40px', height: '40px', borderRadius: '50%', border: '4px solid var(--color-primary)', borderTopColor: 'transparent', animation: 'spin 1s linear infinite' }}></div>
        <div style={{ marginTop: '16px', fontSize: '14px' }}>Loading evaluation metrics...</div>
      </div>
    );
  }

  if (error || !metrics) {
    return (
      <div className="glass-panel" style={{ padding: '40px 20px', textAlign: 'center', color: 'var(--color-severe)', display: 'flex', flexDirection: 'column', alignItems: 'center', gap: '12px' }}>
        <AlertCircle size={48} />
        <div style={{ fontWeight: 600 }}>Metrics Unavailable</div>
        <div style={{ fontSize: '13px', color: 'var(--text-muted)' }}>{error || "Model needs to be trained."}</div>
        <button className="btn-primary" style={{ marginTop: '12px' }} onClick={fetchMetrics}>Reload</button>
      </div>
    );
  }

  // Calculate grid mappings for SVG ROC Curve
  const rocPadding = 40;
  const rocSize = 300;
  const mapCoords = (x: number, y: number) => {
    // Maps [0, 1] to SVG space [rocPadding, rocSize - rocPadding]
    const svgX = rocPadding + x * (rocSize - 2 * rocPadding);
    // SVG y-axis is inverted (0 is top)
    const svgY = rocSize - rocPadding - y * (rocSize - 2 * rocPadding);
    return `${svgX.toFixed(1)},${svgY.toFixed(1)}`;
  };

  // Generate SVG path for a class ROC Curve
  const generateRocPath = (curve: RocCurve) => {
    return curve.fpr.map((fprVal, idx) => {
      const tprVal = curve.tpr[idx];
      const prefix = idx === 0 ? 'M' : 'L';
      return `${prefix} ${mapCoords(fprVal, tprVal)}`;
    }).join(' ');
  };

  // Feature importances sorted
  const sortedFeatures = Object.entries(metrics.feature_importances).sort((a, b) => b[1] - a[1]);

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '24px' }}>
      
      {/* Retrain Button & Summary Statistics */}
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: '16px', flexWrap: 'wrap' }}>
        <div>
          <h2 style={{ fontSize: '20px', fontWeight: 700 }}>Model Performance Benchmark</h2>
          <p style={{ fontSize: '13px', color: 'var(--text-muted)' }}>Metrics generated dynamically from standard validation datasets.</p>
        </div>
        <button 
          className={`btn-primary ${isRetraining ? 'btn-disabled' : ''}`} 
          onClick={handleRetrain} 
          disabled={isRetraining}
          style={{ display: 'flex', alignItems: 'center', gap: '8px' }}
        >
          <RefreshCw size={16} className={isRetraining ? 'spin-anim' : ''} />
          {isRetraining ? 'Retraining model...' : 'Regenerate & Retrain Model'}
        </button>
      </div>

      {/* Accuracy Cards Grid */}
      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))', gap: '16px' }}>
        
        {/* Accuracy Card */}
        <div className="glass-panel" style={{ padding: '20px', display: 'flex', alignItems: 'center', gap: '16px' }}>
          <div style={{ background: 'rgba(59, 130, 246, 0.1)', border: '1px solid rgba(59, 130, 246, 0.2)', padding: '12px', borderRadius: '12px' }}>
            <CheckSquare style={{ color: 'var(--color-primary)' }} />
          </div>
          <div>
            <div style={{ fontSize: '12px', color: 'var(--text-muted)', fontWeight: 600, textTransform: 'uppercase' }}>Overall Accuracy</div>
            <div style={{ fontSize: '24px', fontWeight: 800, color: '#f3f4f6' }}>{(metrics.accuracy * 100).toFixed(1)}%</div>
          </div>
        </div>

        {/* Macro F1 */}
        <div className="glass-panel" style={{ padding: '20px', display: 'flex', alignItems: 'center', gap: '16px' }}>
          <div style={{ background: 'rgba(16, 185, 129, 0.1)', border: '1px solid rgba(16, 185, 129, 0.2)', padding: '12px', borderRadius: '12px' }}>
            <TrendingUp style={{ color: 'var(--color-safe)' }} />
          </div>
          <div>
            <div style={{ fontSize: '12px', color: 'var(--text-muted)', fontWeight: 600, textTransform: 'uppercase' }}>Macro F1-Score</div>
            <div style={{ fontSize: '24px', fontWeight: 800, color: '#f3f4f6' }}>{(metrics.macro_f1 * 100).toFixed(1)}%</div>
          </div>
        </div>

        {/* Weighted F1 */}
        <div className="glass-panel" style={{ padding: '20px', display: 'flex', alignItems: 'center', gap: '16px' }}>
          <div style={{ background: 'rgba(249, 115, 22, 0.1)', border: '1px solid rgba(249, 115, 22, 0.2)', padding: '12px', borderRadius: '12px' }}>
            <ListTodo style={{ color: 'var(--color-rough)' }} />
          </div>
          <div>
            <div style={{ fontSize: '12px', color: 'var(--text-muted)', fontWeight: 600, textTransform: 'uppercase' }}>Weighted F1-Score</div>
            <div style={{ fontSize: '24px', fontWeight: 800, color: '#f3f4f6' }}>{(metrics.weighted_f1 * 100).toFixed(1)}%</div>
          </div>
        </div>
      </div>

      {/* Main Charts Row */}
      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(320px, 1fr))', gap: '24px' }}>
        
        {/* Confusion Matrix */}
        <div className="glass-panel" style={{ padding: '24px' }}>
          <h3 style={{ fontSize: '16px', fontWeight: 600, marginBottom: '20px', display: 'flex', alignItems: 'center', gap: '8px' }}>
            Confusion Matrix (Normalized)
          </h3>
          <div style={{ display: 'flex', flexDirection: 'column', gap: '4px' }}>
            {/* Grid Layout for Confusion Matrix */}
            <div style={{ display: 'grid', gridTemplateColumns: '100px repeat(5, 1fr)', gap: '4px', textAlign: 'center' }}>
              <div></div>
              {metrics.classes.map(cls => (
                <div key={cls} style={{ fontSize: '10px', fontWeight: 600, color: 'var(--text-muted)', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }} title={cls}>
                  {cls.split(' ')[0]}
                </div>
              ))}
            </div>

            {metrics.confusion_matrix_normalized.map((row, rIdx) => {
              const rowClass = metrics.classes[rIdx];
              return (
                <div key={rIdx} style={{ display: 'grid', gridTemplateColumns: '100px repeat(5, 1fr)', gap: '4px', height: '40px', alignItems: 'center' }}>
                  <div style={{ fontSize: '11px', color: 'var(--text-muted)', textAlign: 'right', paddingRight: '8px', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }} title={rowClass}>
                    {rowClass}
                  </div>
                  {row.map((val, cIdx) => {
                    const isDiagonal = rIdx === cIdx;
                    const count = metrics.confusion_matrix[rIdx][cIdx];
                    return (
                      <div 
                        key={cIdx} 
                        style={{ 
                          height: '100%', 
                          background: `rgba(${isDiagonal ? '59,130,246' : '244,63,94'}, ${Math.max(val, 0.05)})`,
                          border: `1px solid rgba(255, 255, 255, ${isDiagonal ? 0.15 : 0.02})`,
                          borderRadius: '4px',
                          display: 'flex',
                          flexDirection: 'column',
                          justifyContent: 'center',
                          alignItems: 'center',
                          fontSize: '11px',
                          fontWeight: 600,
                          color: val > 0.4 ? '#ffffff' : 'var(--text-muted)',
                          position: 'relative'
                        }}
                        title={`Actual: ${rowClass}, Predicted: ${metrics.classes[cIdx]} (${(val*100).toFixed(1)}%, n=${count})`}
                      >
                        <div>{val.toFixed(2)}</div>
                        <div style={{ fontSize: '8px', opacity: 0.7 }}>n={count}</div>
                      </div>
                    );
                  })}
                </div>
              );
            })}
          </div>
          <div style={{ display: 'flex', justifyContent: 'center', gap: '16px', fontSize: '10px', color: 'var(--text-muted)', marginTop: '16px' }}>
            <span style={{ display: 'flex', alignItems: 'center', gap: '4px' }}>
              <span style={{ width: '10px', height: '10px', background: 'rgba(59, 130, 246, 0.6)', borderRadius: '2px' }}></span> Diagonal (True Positives)
            </span>
            <span style={{ display: 'flex', alignItems: 'center', gap: '4px' }}>
              <span style={{ width: '10px', height: '10px', background: 'rgba(244, 63, 94, 0.4)', borderRadius: '2px' }}></span> Off-Diagonal (Errors)
            </span>
          </div>
        </div>

        {/* Feature Importances */}
        <div className="glass-panel" style={{ padding: '24px' }}>
          <h3 style={{ fontSize: '16px', fontWeight: 600, marginBottom: '20px' }}>Feature Importance Metrics</h3>
          <div style={{ display: 'flex', flexDirection: 'column', gap: '16px' }}>
            {sortedFeatures.map(([feat, importance]) => {
              const pct = (importance * 100).toFixed(1);
              let displayName = feat.replace('_', ' ').replace('vibration', 'Vibration');
              displayName = displayName.charAt(0).toUpperCase() + displayName.slice(1);
              
              return (
                <div key={feat} style={{ display: 'flex', flexDirection: 'column', gap: '6px' }}>
                  <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '13px' }}>
                    <span style={{ fontWeight: 500 }}>{displayName}</span>
                    <span className="code-font" style={{ color: 'var(--color-primary)', fontWeight: 600 }}>{pct}%</span>
                  </div>
                  <div style={{ height: '8px', width: '100%', backgroundColor: 'rgba(255,255,255,0.05)', borderRadius: '4px', overflow: 'hidden' }}>
                    <div style={{ 
                      height: '100%', 
                      width: `${pct}%`, 
                      background: 'linear-gradient(90deg, var(--color-primary), #2563eb)',
                      boxShadow: '0 0 8px rgba(59, 130, 246, 0.4)',
                      borderRadius: '4px'
                    }}></div>
                  </div>
                </div>
              );
            })}
          </div>
        </div>

      </div>

      {/* Secondary Charts Grid */}
      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(320px, 1fr))', gap: '24px' }}>
        
        {/* ROC Curve Chart (Interactive SVG) */}
        <div className="glass-panel" style={{ padding: '24px' }}>
          <h3 style={{ fontSize: '16px', fontWeight: 600, marginBottom: '16px', display: 'flex', alignItems: 'center', gap: '8px' }}>
            <AreaChart size={18} style={{ color: 'var(--color-primary)' }} /> Multi-Class ROC Curves
          </h3>
          <div style={{ display: 'flex', gap: '16px', alignItems: 'center' }}>
            
            {/* SVG Graph */}
            <div style={{ position: 'relative', width: `${rocSize}px`, height: `${rocSize}px` }}>
              <svg width={rocSize} height={rocSize} style={{ border: '1px solid rgba(255,255,255,0.05)', borderRadius: '8px', background: 'rgba(0,0,0,0.1)' }}>
                {/* Gridlines */}
                {[0.2, 0.4, 0.6, 0.8, 1.0].map((v) => {
                  const svgX = rocPadding + v * (rocSize - 2 * rocPadding);
                  const svgY = rocSize - rocPadding - v * (rocSize - 2 * rocPadding);
                  return (
                    <React.Fragment key={v}>
                      {/* Vertical line */}
                      <line x1={svgX} y1={rocPadding} x2={svgX} y2={rocSize - rocPadding} stroke="rgba(255,255,255,0.05)" strokeDasharray="3" />
                      {/* Horizontal line */}
                      <line x1={rocPadding} y1={svgY} x2={rocSize - rocPadding} y2={svgY} stroke="rgba(255,255,255,0.05)" strokeDasharray="3" />
                      {/* Labels */}
                      <text x={svgX} y={rocSize - rocPadding + 15} fill="var(--text-muted)" fontSize="8" textAnchor="middle">{v}</text>
                      <text x={rocPadding - 10} y={svgY + 3} fill="var(--text-muted)" fontSize="8" textAnchor="end">{v}</text>
                    </React.Fragment>
                  );
                })}
                {/* Baseline 0.5 classification line */}
                <line 
                  x1={rocPadding} 
                  y1={rocSize - rocPadding} 
                  x2={rocSize - rocPadding} 
                  y2={rocPadding} 
                  stroke="rgba(255, 255, 255, 0.15)" 
                  strokeDasharray="4" 
                />
                {/* Grid origin label */}
                <text x={rocPadding - 10} y={rocSize - rocPadding + 12} fill="var(--text-muted)" fontSize="8" textAnchor="end">0</text>
                <text x={rocPadding} y={rocSize - rocPadding + 15} fill="var(--text-muted)" fontSize="8" textAnchor="middle">0</text>
                
                {/* Axis Titles */}
                <text x={rocSize / 2} y={rocSize - 5} fill="var(--text-muted)" fontSize="10" fontWeight="600" textAnchor="middle">False Positive Rate (FPR)</text>
                <text x={12} y={rocSize / 2} fill="var(--text-muted)" fontSize="10" fontWeight="600" textAnchor="middle" transform={`rotate(-90 12 ${rocSize/2})`}>True Positive Rate (TPR)</text>

                {/* Plot ROC curves */}
                {Object.entries(metrics.roc_curves).map(([class_name, curve]) => {
                  if (!visibleRocClasses[class_name]) return null;
                  return (
                    <path
                      key={class_name}
                      d={generateRocPath(curve)}
                      fill="none"
                      stroke={CLASS_COLORS[class_name] || '#ffffff'}
                      strokeWidth="2"
                      style={{ transition: 'stroke-width 0.2s' }}
                    />
                  );
                })}
              </svg>
            </div>

            {/* Class toggles */}
            <div style={{ display: 'flex', flexDirection: 'column', gap: '8px', flex: 1 }}>
              <div style={{ fontSize: '11px', color: 'var(--text-muted)', fontWeight: 600, textTransform: 'uppercase', marginBottom: '4px' }}>Toggle Curves</div>
              {Object.entries(metrics.roc_curves).map(([class_name, curve]) => {
                const color = CLASS_COLORS[class_name];
                const isVisible = visibleRocClasses[class_name];
                return (
                  <button
                    key={class_name}
                    onClick={() => toggleRocClass(class_name)}
                    style={{
                      display: 'flex',
                      alignItems: 'center',
                      gap: '8px',
                      background: isVisible ? 'rgba(255,255,255,0.05)' : 'transparent',
                      border: '1px solid rgba(255,255,255,0.08)',
                      padding: '6px 10px',
                      borderRadius: '8px',
                      cursor: 'pointer',
                      color: isVisible ? 'var(--text-primary)' : 'var(--text-muted)',
                      fontSize: '12px',
                      transition: 'all 0.2s'
                    }}
                  >
                    <span style={{ 
                      width: '10px', 
                      height: '10px', 
                      backgroundColor: isVisible ? color : 'transparent',
                      border: `2px solid ${color}`,
                      borderRadius: '2px',
                      display: 'inline-block' 
                    }}></span>
                    <span style={{ textOverflow: 'ellipsis', overflow: 'hidden', whiteSpace: 'nowrap' }}>{class_name}</span>
                    <span style={{ fontSize: '10px', fontWeight: 600, marginLeft: 'auto', opacity: 0.8 }} className="code-font">({curve.auc.toFixed(2)})</span>
                  </button>
                );
              })}
            </div>

          </div>
        </div>

        {/* Evaluation Metrics Table */}
        <div className="glass-panel" style={{ padding: '24px' }}>
          <h3 style={{ fontSize: '16px', fontWeight: 600, marginBottom: '20px' }}>Class-Wise Metrics Breakdown</h3>
          <div style={{ overflowX: 'auto' }}>
            <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: '13px' }}>
              <thead>
                <tr style={{ borderBottom: '1px solid rgba(255,255,255,0.08)', color: 'var(--text-muted)', textAlign: 'left' }}>
                  <th style={{ padding: '8px 12px 12px 12px' }}>Class Name</th>
                  <th style={{ padding: '8px 12px 12px 12px' }}>Precision</th>
                  <th style={{ padding: '8px 12px 12px 12px' }}>Recall</th>
                  <th style={{ padding: '8px 12px 12px 12px' }}>F1-Score</th>
                  <th style={{ padding: '8px 12px 12px 12px' }}>Support</th>
                </tr>
              </thead>
              <tbody>
                {Object.entries(metrics.class_metrics).map(([cls, value]) => (
                  <tr key={cls} style={{ borderBottom: '1px solid rgba(255,255,255,0.04)', height: '44px' }}>
                    <td style={{ padding: '8px 12px', fontWeight: 600, display: 'flex', alignItems: 'center', gap: '8px' }}>
                      <span style={{ width: '8px', height: '8px', borderRadius: '50%', backgroundColor: CLASS_COLORS[cls] }}></span>
                      {cls}
                    </td>
                    <td style={{ padding: '8px 12px' }} className="code-font">{(value.precision * 100).toFixed(1)}%</td>
                    <td style={{ padding: '8px 12px' }} className="code-font">{(value.recall * 100).toFixed(1)}%</td>
                    <td style={{ padding: '8px 12px' }} className="code-font">{(value['f1-score'] * 100).toFixed(1)}%</td>
                    <td style={{ padding: '8px 12px', color: 'var(--text-muted)' }} className="code-font">{value.support}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>

      </div>

    </div>
  );
};
export default MetricDashboard;
