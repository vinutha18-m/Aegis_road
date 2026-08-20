import { useCallback, useEffect, useState } from 'react';

// ─── Types ────────────────────────────────────────────────────────────────────
interface RepairTask {
  id: number;
  place: string | null;
  lat: number | null;
  lon: number | null;
  detected_at: number;
  detected_at_iso: string | null;
  condition: string;
  severity: 'LOW' | 'MEDIUM' | 'HIGH' | 'CRITICAL';
  severity_score: number;
  width_cm: number;
  depth_cm: number;
  volume_litres: number;
  repair_timeline: string | null;
  recommendation: string | null;
  assigned_to: string | null;
  assigned_at_iso: string | null;
  status: 'UNASSIGNED' | 'ASSIGNED' | 'DONE';
}

interface TaskResponse {
  generated_at: string;
  by_status: Record<string, number>;
  items: RepairTask[];
}

/** One entry in the table picker. */
interface TableInfo { name: string; rows: number; }

/** A raw table from roads.db, as columns + rows. */
interface TableData {
  table: string;
  columns: string[];
  time_columns: string[];
  total_rows: number;
  rows: (string | number | null)[][];
}

interface Props {
  backendUrl: string;
}

// ─── Display config ───────────────────────────────────────────────────────────
const SEV_COLOR: Record<string, string> = {
  CRITICAL: 'var(--color-critical)',
  HIGH:     'var(--color-rough)',
  MEDIUM:   'var(--color-moderate)',
  LOW:      'var(--color-safe)',
};

const STATUS_COLOR: Record<string, string> = {
  UNASSIGNED: 'var(--text-muted)',
  ASSIGNED:   'var(--color-primary)',
  DONE:       'var(--color-safe)',
};

// Values worth rendering as a coloured pill wherever they appear in a raw table.
const BADGE_COLOR: Record<string, string> = {
  ...SEV_COLOR, ...STATUS_COLOR,
  SEVERE: 'var(--color-rough)', MINOR: 'var(--color-moderate)',
  OPEN: 'var(--color-moderate)', RESOLVED: 'var(--color-safe)',
};

const CONDITION_ICON: Record<string, string> = {
  pothole: '🕳', flood: '🌊', crack: '⚡', broken_surface: '🧱', debris: '🪨',
};

const TABLE_BLURB: Record<string, string> = {
  repair_tasks:        'Work orders raised per hazard — place, time, severity, repair deadline and crew assignment.',
  road_conditions:     'Permanent maintenance log — one summary row per camera upload. These never expire.',
  potholes:            'Live driver-map hazards. Rows expire 12 hours after they were reported.',
  flood_vulnerability: 'Static survey of flood-prone roads — elevation, drainage index and historic flood counts.',
};

const FILTERS = ['ALL', 'UNASSIGNED', 'ASSIGNED', 'DONE'] as const;
type Filter = typeof FILTERS[number];

/** "2026-08-18T09:47:06" → "18 Aug 2026, 09:47" — raw ISO is too noisy in a cell. */
function prettyDate(iso: string | null): string {
  if (!iso) return '—';
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso;
  return d.toLocaleString(undefined, {
    day: '2-digit', month: 'short', year: 'numeric', hour: '2-digit', minute: '2-digit',
  });
}

/** Unix seconds → the same readable form. A bare 1787026626 tells you nothing. */
function prettyUnix(v: string | number | null): string {
  if (v === null || v === '') return '—';
  const d = new Date(Number(v) * 1000);
  return Number.isNaN(d.getTime()) ? String(v) : prettyDate(d.toISOString());
}

// ─── Shared cell styles ───────────────────────────────────────────────────────
const th: React.CSSProperties = {
  position: 'sticky', top: 0, zIndex: 1, background: 'rgba(15,23,42,0.96)',
  textAlign: 'left', padding: '10px 13px', fontSize: '10px', fontWeight: 700,
  textTransform: 'uppercase', letterSpacing: '.06em', color: 'var(--text-muted)',
  borderBottom: '1px solid var(--glass-border)', whiteSpace: 'nowrap',
};
const td: React.CSSProperties = {
  padding: '9px 13px', fontSize: '12px', color: 'var(--text-primary)',
  borderBottom: '1px solid rgba(255,255,255,0.04)', whiteSpace: 'nowrap',
};
const tdNum: React.CSSProperties = { ...td, textAlign: 'right', fontFamily: 'var(--font-mono)' };

function Badge({ text, color }: { text: string; color: string }) {
  return (
    <span style={{
      padding: '2px 9px', borderRadius: '20px', fontSize: '10px', fontWeight: 700,
      color, background: `color-mix(in srgb, ${color} 14%, transparent)`,
      border: `1px solid color-mix(in srgb, ${color} 30%, transparent)`,
    }}>
      {text}
    </span>
  );
}

/** Download rows as CSV. BOM so Excel renders "2–4 weeks" instead of mojibake. */
function saveCsv(filename: string, header: string[], rows: unknown[][]) {
  const cell = (v: unknown) => `"${String(v ?? '').replace(/"/g, '""')}"`;
  const csv  = [header.join(','), ...rows.map(r => r.map(cell).join(','))].join('\r\n');
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob(['﻿' + csv], { type: 'text/csv;charset=utf-8' }));
  a.download = filename;
  a.click();
}

function Toolbar({ onRefresh, onExport, canExport }: {
  onRefresh: () => void; onExport: () => void; canExport: boolean;
}) {
  const btn: React.CSSProperties = { padding: '8px 14px', fontSize: '12px', borderRadius: '8px', fontFamily: 'var(--font-sans)' };
  return (
    <div style={{ marginLeft: 'auto', display: 'flex', gap: '8px' }}>
      <button onClick={onRefresh} className="btn-secondary" style={btn}>⟳ Refresh</button>
      <button onClick={onExport} disabled={!canExport} className="btn-secondary" style={{ ...btn, opacity: canExport ? 1 : 0.45 }}>
        ⬇ Export CSV
      </button>
    </div>
  );
}

function ErrorNote({ text }: { text: string }) {
  return (
    <div className="glass-panel" style={{ padding: '12px 16px', border: '1px solid rgba(239,68,68,0.3)', background: 'rgba(239,68,68,0.08)', fontSize: '13px', color: 'var(--color-critical)' }}>
      ⚠ {text}
    </div>
  );
}

// ══════════════════════════════════════════════════════════════════════════════
// WORK ORDERS — the crew-facing view of repair_tasks
// ══════════════════════════════════════════════════════════════════════════════
function WorkOrders({ backendUrl }: Props) {
  const [data,    setData]    = useState<TaskResponse | null>(null);
  const [filter,  setFilter]  = useState<Filter>('ALL');
  const [loading, setLoading] = useState(true);
  const [error,   setError]   = useState('');
  // Task id whose assignee field is open for editing, plus the draft name.
  const [editing, setEditing] = useState<number | null>(null);
  const [draft,   setDraft]   = useState('');
  const [busyId,  setBusyId]  = useState<number | null>(null);

  const load = useCallback(async () => {
    try {
      const res = await fetch(`${backendUrl}/repair-tasks`);
      if (!res.ok) throw new Error();
      setData(await res.json() as TaskResponse);
      setError('');
    } catch {
      setError('Could not reach the backend. Is the API running on port 8000?');
    } finally {
      setLoading(false);
    }
  }, [backendUrl]);

  useEffect(() => { load(); }, [load]);

  const saveAssignee = async (id: number, name: string) => {
    setBusyId(id);
    try {
      const res = await fetch(`${backendUrl}/repair-tasks/${id}/assign`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ assignee: name }),
      });
      if (!res.ok) throw new Error();
      setEditing(null); setDraft('');
      await load();
    } catch {
      setError('Could not save the assignment.');
    } finally {
      setBusyId(null);
    }
  };

  const markDone = async (id: number) => {
    setBusyId(id);
    try {
      await fetch(`${backendUrl}/repair-tasks/${id}/done`, { method: 'POST' });
      await load();
    } catch {
      setError('Could not update the status.');
    } finally {
      setBusyId(null);
    }
  };

  const items  = data?.items ?? [];
  const shown  = filter === 'ALL' ? items : items.filter(t => t.status === filter);
  const counts = data?.by_status ?? {};

  const exportCsv = () => {
    const cols: (keyof RepairTask)[] = [
      'id', 'place', 'detected_at_iso', 'condition', 'severity', 'severity_score',
      'width_cm', 'depth_cm', 'volume_litres', 'repair_timeline', 'assigned_to', 'status',
    ];
    saveCsv(
      `repair_tasks_${new Date().toISOString().slice(0, 10)}.csv`,
      cols as string[],
      shown.map(t => cols.map(c => t[c])),
    );
  };

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '16px' }}>

      {/* Summary tiles */}
      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(150px, 1fr))', gap: '12px' }}>
        {[
          { label: 'Total logged',  value: items.length,           color: 'var(--color-primary)' },
          { label: 'Unassigned',    value: counts.UNASSIGNED ?? 0, color: 'var(--color-moderate)' },
          { label: 'Assigned',      value: counts.ASSIGNED ?? 0,   color: 'var(--color-primary)' },
          { label: 'Completed',     value: counts.DONE ?? 0,       color: 'var(--color-safe)' },
          { label: 'Critical open', value: items.filter(t => t.severity === 'CRITICAL' && t.status !== 'DONE').length, color: 'var(--color-critical)' },
        ].map(tile => (
          <div key={tile.label} className="glass-panel" style={{ padding: '14px 16px', border: `1px solid ${tile.color}22` }}>
            <p style={{ margin: '0 0 3px', fontSize: '10px', color: 'var(--text-muted)', textTransform: 'uppercase', letterSpacing: '.06em' }}>
              {tile.label}
            </p>
            <p style={{ margin: 0, fontSize: '24px', fontWeight: 800, color: tile.color, fontFamily: 'var(--font-mono)' }}>
              {tile.value}
            </p>
          </div>
        ))}
      </div>

      {/* Status filter + toolbar */}
      <div style={{ display: 'flex', gap: '8px', flexWrap: 'wrap', alignItems: 'center' }}>
        {FILTERS.map(f => (
          <button
            key={f}
            onClick={() => setFilter(f)}
            className={filter === f ? 'btn-primary' : 'btn-secondary'}
            style={{ padding: '7px 14px', fontSize: '12px', borderRadius: '8px', fontFamily: 'var(--font-sans)', border: 'none' }}
          >
            {f === 'ALL' ? 'All' : f.charAt(0) + f.slice(1).toLowerCase()}
            <span style={{ marginLeft: '6px', opacity: 0.6 }}>{f === 'ALL' ? items.length : (counts[f] ?? 0)}</span>
          </button>
        ))}
        <Toolbar onRefresh={load} onExport={exportCsv} canExport={shown.length > 0} />
      </div>

      {error && <ErrorNote text={error} />}

      <div className="glass-panel" style={{ padding: 0, overflow: 'hidden' }}>
        {loading ? (
          <p style={{ padding: '40px', textAlign: 'center', color: 'var(--text-muted)', fontSize: '13px', margin: 0 }}>Loading work log…</p>
        ) : shown.length === 0 ? (
          <div style={{ padding: '44px', textAlign: 'center' }}>
            <div style={{ fontSize: '30px', marginBottom: '8px' }}>🗒</div>
            <p style={{ margin: '0 0 4px', fontSize: '14px', fontWeight: 600, color: 'var(--text-primary)' }}>
              {items.length === 0 ? 'No hazards logged yet' : `No ${filter.toLowerCase()} work orders`}
            </p>
            <p style={{ margin: 0, fontSize: '12px', color: 'var(--text-muted)' }}>
              {items.length === 0
                ? 'Analyse a road photo in the Camera Analyser — every hazard it finds is recorded here.'
                : 'Try a different status filter.'}
            </p>
          </div>
        ) : (
          <div style={{ overflowX: 'auto' }}>
            <table style={{ borderCollapse: 'collapse', width: '100%' }}>
              <thead>
                <tr>
                  {['#', 'Place', 'Detected', 'Condition', 'Severity', 'Score', 'Depth', 'Repair by', 'Assigned to', 'Status', ''].map((h, i) => (
                    <th key={i} style={{ ...th, textAlign: ['Score', 'Depth'].includes(h) ? 'right' : 'left' }}>{h}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {shown.map((t, idx) => {
                  const sevColor = SEV_COLOR[t.severity] ?? 'var(--text-muted)';
                  const busy     = busyId === t.id;
                  return (
                    <tr key={t.id} style={{ opacity: t.status === 'DONE' ? 0.55 : 1 }}>
                      {/* Row number, not the database id. Once un-located work
                          orders are filtered out the surviving ids are sparse
                          (86, 91, ...) and read as if rows are missing. The real
                          id still drives assign/done and is on the hover title. */}
                      <td
                        style={{ ...td, color: 'var(--text-muted)', fontFamily: 'var(--font-mono)' }}
                        title={`Record id ${t.id}`}
                      >
                        {idx + 1}
                      </td>
                      <td style={{ ...td, whiteSpace: 'normal', minWidth: '180px' }}>
                        {/* The endpoint now returns only located work orders, so
                            "No GPS fix" should never render. If reverse geocoding
                            failed but coordinates exist, show those rather than
                            claiming there is no fix — the crew can still navigate. */}
                        {t.place
                          ? `📍 ${t.place}`
                          : (t.lat != null && t.lon != null)
                            ? `📍 ${t.lat.toFixed(5)}, ${t.lon.toFixed(5)}`
                            : <span style={{ color: 'var(--text-muted)' }}>No GPS fix</span>}
                      </td>
                      <td style={{ ...td, color: 'var(--text-muted)' }}>{prettyDate(t.detected_at_iso)}</td>
                      <td style={td}>{CONDITION_ICON[t.condition] ?? '⚠'} {t.condition.replace('_', ' ')}</td>
                      <td style={td}><Badge text={t.severity} color={sevColor} /></td>
                      <td style={{ ...tdNum, color: sevColor, fontWeight: 700 }}>{t.severity_score.toFixed(1)}</td>
                      <td style={tdNum}>{t.depth_cm ? `${t.depth_cm} cm` : '—'}</td>
                      <td style={{ ...td, color: sevColor, fontWeight: 600 }}>⏱ {t.repair_timeline ?? '—'}</td>

                      {/* Assign / reassign */}
                      <td style={{ ...td, minWidth: '190px' }}>
                        {editing === t.id ? (
                          <span style={{ display: 'flex', gap: '5px' }}>
                            <input
                              autoFocus
                              value={draft}
                              placeholder="Crew member name"
                              onChange={e => setDraft(e.target.value)}
                              onKeyDown={e => {
                                if (e.key === 'Enter')  saveAssignee(t.id, draft.trim());
                                if (e.key === 'Escape') { setEditing(null); setDraft(''); }
                              }}
                              style={{
                                width: '110px', padding: '4px 8px', fontSize: '11px', borderRadius: '6px',
                                background: 'rgba(255,255,255,0.05)', border: '1px solid var(--glass-border)',
                                color: 'var(--text-primary)', fontFamily: 'var(--font-sans)',
                              }}
                            />
                            <button onClick={() => saveAssignee(t.id, draft.trim())} disabled={busy} className="btn-primary"
                              style={{ padding: '4px 9px', fontSize: '10px', borderRadius: '6px', fontFamily: 'var(--font-sans)' }}>
                              {busy ? '…' : 'Save'}
                            </button>
                            <button onClick={() => { setEditing(null); setDraft(''); }} className="btn-secondary"
                              style={{ padding: '4px 8px', fontSize: '10px', borderRadius: '6px', fontFamily: 'var(--font-sans)' }}>
                              ✕
                            </button>
                          </span>
                        ) : t.assigned_to ? (
                          <span
                            onClick={() => { setEditing(t.id); setDraft(t.assigned_to ?? ''); }}
                            title={`Assigned ${prettyDate(t.assigned_at_iso)} — click to change`}
                            style={{ cursor: 'pointer', color: 'var(--color-safe)', fontWeight: 600 }}
                          >
                            👷 {t.assigned_to} <span style={{ color: 'var(--text-muted)', fontWeight: 400 }}>✎</span>
                          </span>
                        ) : (
                          <button onClick={() => { setEditing(t.id); setDraft(''); }} className="btn-secondary"
                            style={{ padding: '4px 11px', fontSize: '10px', borderRadius: '6px', fontFamily: 'var(--font-sans)' }}>
                            + Assign
                          </button>
                        )}
                      </td>

                      <td style={td}><Badge text={t.status} color={STATUS_COLOR[t.status] ?? 'var(--text-muted)'} /></td>
                      <td style={td}>
                        {t.status !== 'DONE' && (
                          <button onClick={() => markDone(t.id)} disabled={busy} className="btn-secondary"
                            title="Mark this repair as completed"
                            style={{ padding: '4px 10px', fontSize: '10px', borderRadius: '6px', fontFamily: 'var(--font-sans)' }}>
                            ✓ Done
                          </button>
                        )}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </div>

      {data && (
        <p style={{ margin: 0, fontSize: '11px', color: 'var(--text-muted)', textAlign: 'right' }}>
          Read live from roads.db · {shown.length} of {items.length} row(s) shown
        </p>
      )}
    </div>
  );
}

// ══════════════════════════════════════════════════════════════════════════════
// RAW TABLE — any other table in roads.db, read-only
// ══════════════════════════════════════════════════════════════════════════════
function RawTable({ backendUrl, table }: Props & { table: string }) {
  const [data,    setData]    = useState<TableData | null>(null);
  const [loading, setLoading] = useState(true);
  const [error,   setError]   = useState('');
  // Stored path (e.g. "images/detect_123.jpg") of the photo open in the lightbox.
  const [preview, setPreview] = useState<string | null>(null);
  // Paths the browser failed to load — the DB references some files that were
  // never written to disk, and a broken thumbnail is worse than saying so.
  const [broken,  setBroken]  = useState<Set<string>>(new Set());

  const load = useCallback(async () => {
    setLoading(true);
    try {
      const res = await fetch(`${backendUrl}/db-tables/${table}`);
      if (!res.ok) throw new Error();
      setData(await res.json() as TableData);
      setError('');
    } catch {
      setError(`Could not load table "${table}".`);
      setData(null);
    } finally {
      setLoading(false);
    }
  }, [backendUrl, table]);

  useEffect(() => { load(); }, [load]);

  const cell = (col: string, v: string | number | null) => {
    if (v === null || v === '') return <span style={{ color: 'var(--text-muted)', fontStyle: 'italic' }}>null</span>;
    if (data?.time_columns.includes(col)) return <span style={{ fontFamily: 'var(--font-mono)' }}>{prettyUnix(v)}</span>;

    // Photo column — show a thumbnail that opens full size, not a bare path.
    if (col === 'image' && typeof v === 'string') {
      const path = v;
      const file = path.split('/').pop() ?? path;
      if (broken.has(path)) {
        return <span style={{ color: 'var(--text-muted)', fontStyle: 'italic' }} title={path}>🚫 file missing</span>;
      }
      return (
        <span
          onClick={() => setPreview(path)}
          title="Click to view full size"
          style={{ display: 'inline-flex', alignItems: 'center', gap: '8px', cursor: 'zoom-in' }}
        >
          <img
            src={`${backendUrl}/${path}`}
            alt={file}
            onError={() => setBroken(prev => new Set(prev).add(path))}
            style={{
              width: '46px', height: '32px', objectFit: 'cover', borderRadius: '4px',
              border: '1px solid var(--glass-border)', display: 'block',
            }}
          />
          <span style={{ color: 'var(--color-primary)', textDecoration: 'underline', fontSize: '11px' }}>{file}</span>
        </span>
      );
    }

    const colour = BADGE_COLOR[String(v).toUpperCase()];
    if (colour) return <Badge text={String(v)} color={colour} />;
    if (typeof v === 'number') return <span style={{ fontFamily: 'var(--font-mono)' }}>{v}</span>;
    return String(v);
  };

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '14px' }}>
      <div style={{ display: 'flex', alignItems: 'center' }}>
        <Toolbar
          onRefresh={load}
          onExport={() => data && saveCsv(`${data.table}.csv`, data.columns, data.rows)}
          canExport={!!data && data.rows.length > 0}
        />
      </div>

      {error && <ErrorNote text={error} />}

      <div className="glass-panel" style={{ padding: 0, overflow: 'hidden' }}>
        {loading ? (
          <p style={{ padding: '40px', textAlign: 'center', color: 'var(--text-muted)', fontSize: '13px', margin: 0 }}>Loading…</p>
        ) : !data || data.rows.length === 0 ? (
          <div style={{ padding: '44px', textAlign: 'center' }}>
            <div style={{ fontSize: '30px', marginBottom: '8px' }}>🗄</div>
            <p style={{ margin: 0, fontSize: '13px', color: 'var(--text-muted)' }}>This table is empty.</p>
          </div>
        ) : (
          <div style={{ overflowX: 'auto', maxHeight: '620px', overflowY: 'auto' }}>
            <table style={{ borderCollapse: 'collapse', width: '100%' }}>
              <thead><tr>{data.columns.map(c => <th key={c} style={th}>{c}</th>)}</tr></thead>
              <tbody>
                {data.rows.map((row, i) => (
                  <tr key={i}>{row.map((v, j) => <td key={j} style={td}>{cell(data.columns[j], v)}</td>)}</tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>

      {data && (
        <p style={{ margin: 0, fontSize: '11px', color: 'var(--text-muted)', textAlign: 'right' }}>
          {data.table} · showing {data.rows.length} of {data.total_rows} row(s) · newest first
        </p>
      )}

      {preview && <Lightbox backendUrl={backendUrl} path={preview} onClose={() => setPreview(null)} />}
    </div>
  );
}

// ─── Full-size photo overlay ──────────────────────────────────────────────────
function Lightbox({ backendUrl, path, onClose }: { backendUrl: string; path: string; onClose: () => void }) {
  // Escape closes, matching what every other image viewer does.
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => { if (e.key === 'Escape') onClose(); };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [onClose]);

  const url  = `${backendUrl}/${path}`;
  const file = path.split('/').pop() ?? path;

  return (
    <div
      onClick={onClose}
      style={{
        position: 'fixed', inset: 0, zIndex: 1000, background: 'rgba(2,6,23,0.88)',
        backdropFilter: 'blur(4px)', display: 'flex', alignItems: 'center',
        justifyContent: 'center', padding: '40px', cursor: 'zoom-out',
      }}
    >
      <div
        onClick={e => e.stopPropagation()}
        className="glass-panel"
        style={{ padding: '12px', maxWidth: '92vw', maxHeight: '92vh', display: 'flex', flexDirection: 'column', gap: '10px', cursor: 'default' }}
      >
        <div style={{ display: 'flex', alignItems: 'center', gap: '12px' }}>
          <span style={{ fontSize: '12px', fontWeight: 600, color: 'var(--text-primary)', fontFamily: 'var(--font-mono)' }}>
            {file}
          </span>
          <a href={url} target="_blank" rel="noreferrer"
            style={{ fontSize: '11px', color: 'var(--color-primary)' }}>
            open in new tab ↗
          </a>
          <button onClick={onClose} className="btn-secondary"
            style={{ marginLeft: 'auto', padding: '4px 11px', fontSize: '11px', borderRadius: '6px', fontFamily: 'var(--font-sans)' }}>
            ✕ Close
          </button>
        </div>
        <img
          src={url}
          alt={file}
          style={{ maxWidth: '88vw', maxHeight: '78vh', objectFit: 'contain', borderRadius: '8px', display: 'block' }}
        />
      </div>
    </div>
  );
}

// ══════════════════════════════════════════════════════════════════════════════
// TAB ROOT — table picker over every table in roads.db
// ══════════════════════════════════════════════════════════════════════════════
export function RepairLog({ backendUrl }: Props) {
  const [tables, setTables] = useState<TableInfo[]>([]);
  const [active, setActive] = useState('repair_tasks');
  const [error,  setError]  = useState('');

  // Row counts for the picker. Refetched when the picker is clicked so the
  // numbers don't go stale after a new analysis.
  const loadTables = useCallback(async () => {
    try {
      const res = await fetch(`${backendUrl}/db-tables`);
      if (!res.ok) throw new Error();
      const json = await res.json() as { tables: TableInfo[] };
      setTables(json.tables);
      setError('');
    } catch {
      setError('Could not reach the backend. Is the API running on port 8000?');
    }
  }, [backendUrl]);

  useEffect(() => { loadTables(); }, [loadTables]);

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '16px' }}>

      {/* Heading */}
      <div>
        <h2 style={{ fontSize: '18px', fontWeight: 700, color: 'var(--text-primary)', margin: '0 0 6px' }}>
          Repair Work Log
        </h2>
        <p style={{ fontSize: '13px', color: 'var(--text-muted)', margin: 0 }}>
          Every hazard AegisRoad has recorded in <code style={{ fontFamily: 'var(--font-mono)' }}>roads.db</code> — where it is,
          when it was found, how bad it is, how soon it must be fixed, and who is fixing it.
        </p>
      </div>

      {/* Table picker — name + row count */}
      <div style={{ display: 'flex', gap: '8px', flexWrap: 'wrap' }}>
        {tables.map(t => (
          <button
            key={t.name}
            onClick={() => { setActive(t.name); loadTables(); }}
            className={active === t.name ? 'btn-primary' : 'btn-secondary'}
            style={{ padding: '8px 15px', fontSize: '12px', borderRadius: '8px', fontFamily: 'var(--font-mono)', border: 'none' }}
          >
            {t.name}
            <span style={{ marginLeft: '8px', opacity: 0.6, fontWeight: 700 }}>{t.rows}</span>
          </button>
        ))}
      </div>

      {error && <ErrorNote text={error} />}

      {/* What the selected table holds */}
      {TABLE_BLURB[active] && (
        <p style={{ margin: 0, fontSize: '12px', color: 'var(--text-muted)', borderLeft: '3px solid var(--glass-border)', paddingLeft: '11px' }}>
          {TABLE_BLURB[active]}
        </p>
      )}

      {/* repair_tasks gets the crew view with assignment; the rest are read-only. */}
      {active === 'repair_tasks'
        ? <WorkOrders backendUrl={backendUrl} />
        : <RawTable backendUrl={backendUrl} table={active} />}
    </div>
  );
}
