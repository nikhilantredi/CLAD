import { useMemo, useState } from 'react';
import type { AuditRecord, DashboardPayload } from '../types/clad';

interface Props {
  dashboard: DashboardPayload | null;
  auditEvents: AuditRecord[];
}

export function MonitorView({ dashboard, auditEvents }: Props) {
  const [decisionFilter, setDecisionFilter] = useState<'ALL' | 'WARN' | 'ALLOW'>('ALL');
  const [search, setSearch] = useState('');

  const filteredEvents = useMemo(() => {
    return auditEvents.filter((ev) => {
      if (decisionFilter !== 'ALL' && ev.decision !== decisionFilter) return false;
      if (search.trim()) {
        const q = search.trim().toLowerCase();
        return (
          ev.transaction_id.toLowerCase().includes(q) ||
          ev.user_id.toLowerCase().includes(q) ||
          ev.payee_id.toLowerCase().includes(q)
        );
      }
      return true;
    });
  }, [auditEvents, decisionFilter, search]);

  if (!dashboard) {
    return (
      <div className="bg-white border border-slate-200 rounded-lg p-8 text-sm text-slate-500">
        Loading CLAD dataset and monitoring metrics...
      </div>
    );
  }

  const { dataset_summary, daily_trends, audit_summary } = dashboard;

  // SVG chart scaling for 90-day fraud timeline
  const width = 920;
  const height = 240;
  const padL = 42;
  const padR = 20;
  const padT = 20;
  const padB = 34;
  const innerW = width - padL - padR;
  const innerH = height - padT - padB;

  const maxDailyFraud = Math.max(
    10,
    ...daily_trends.map((d) => d.APP + d.ATO + d.SYNTHETIC_ID),
  );

  const xPos = (day: number) => padL + (day / Math.max(1, daily_trends.length - 1)) * innerW;
  const yPos = (val: number) => padT + innerH - (val / maxDailyFraud) * innerH;

  const buildPath = (key: 'APP' | 'ATO' | 'SYNTHETIC_ID') =>
    daily_trends
      .map((d, idx) => `${idx === 0 ? 'M' : 'L'} ${xPos(d.day).toFixed(1)} ${yPos(d[key]).toFixed(1)}`)
      .join(' ');

  return (
    <div className="space-y-6">
      {/* 4-Column KPI Strip */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <div className="bg-white border border-slate-200 rounded-lg p-5">
          <div className="text-xs text-slate-500">Synthetic Dataset Volume</div>
          <div className="text-2xl font-semibold font-mono tabular-nums text-slate-900 mt-1">
            {dataset_summary.total_transactions.toLocaleString()}
          </div>
          <div className="text-xs text-slate-600 mt-1">
            {dataset_summary.total_users.toLocaleString()} users · {dataset_summary.synthetic_accounts} ring accounts
          </div>
        </div>

        <div className="bg-white border border-slate-200 rounded-lg p-5">
          <div className="text-xs text-slate-500">Simulated Fraud Rate</div>
          <div className="text-2xl font-semibold font-mono tabular-nums text-slate-900 mt-1">
            {(dataset_summary.fraud_rate * 100).toFixed(2)}%
          </div>
          <div className="text-xs text-slate-600 mt-1 font-mono tabular-nums">
            APP {dataset_summary.fraud_by_type.APP} · ATO {dataset_summary.fraud_by_type.ATO} · Synth {dataset_summary.fraud_by_type.SYNTHETIC_ID}
          </div>
        </div>

        <div className="bg-white border border-slate-200 rounded-lg p-5">
          <div className="text-xs text-slate-500">Live Scored Transactions</div>
          <div className="text-2xl font-semibold font-mono tabular-nums text-slate-900 mt-1">
            {audit_summary.total_scored}
          </div>
          <div className="text-xs text-slate-600 mt-1 font-mono tabular-nums">
            {audit_summary.warn_count} WARN · {audit_summary.allow_count} ALLOW
          </div>
        </div>

        <div className="bg-white border border-slate-200 rounded-lg p-5">
          <div className="text-xs text-slate-500">User Override Outcomes</div>
          <div className="text-2xl font-semibold font-mono tabular-nums text-slate-900 mt-1">
            {audit_summary.cancelled_count} Cancelled
          </div>
          <div className="text-xs text-slate-600 mt-1 font-mono tabular-nums">
            {audit_summary.confirmed_count} Confirmed · Zero auto-blocks
          </div>
        </div>
      </div>

      {/* 90-Day Fraud Trend Visualization */}
      <div className="bg-white border border-slate-200 rounded-lg p-6">
        <div className="flex flex-wrap items-center justify-between gap-4 mb-4">
          <div>
            <h2 className="text-base font-semibold text-slate-900">
              90-Day Synthetic Fraud Activity &amp; Chronological Splits
            </h2>
            <p className="text-xs text-slate-600 mt-0.5">
              Generated with seed 42 starting 2026-06-01. Train (days 0–57), Validation (days 58–69), and Test (days 70–89) splits prevent future leakage.
            </p>
          </div>
          <div className="flex items-center gap-4 text-xs text-slate-700">
            <span className="flex items-center gap-1.5">
              <span className="w-3 h-0.5 bg-amber-600 inline-block" /> APP
            </span>
            <span className="flex items-center gap-1.5">
              <span className="w-3 h-0.5 bg-red-600 inline-block" /> ATO
            </span>
            <span className="flex items-center gap-1.5">
              <span className="w-3 h-0.5 bg-slate-900 inline-block" /> Synthetic ID
            </span>
          </div>
        </div>

        <div className="w-full overflow-x-auto">
          <svg viewBox={`0 0 ${width} ${height}`} className="w-full h-auto min-w-[640px]">
            {/* Split background regions */}
            <rect
              x={xPos(58)}
              y={padT}
              width={xPos(69) - xPos(58)}
              height={innerH}
              fill="#f1f5f9"
            />
            <rect
              x={xPos(70)}
              y={padT}
              width={xPos(89) - xPos(70)}
              height={innerH}
              fill="#fef3c7"
              fillOpacity={0.35}
            />

            {/* Gridlines */}
            {[0, 0.25, 0.5, 0.75, 1].map((frac) => {
              const val = Math.round(maxDailyFraud * frac);
              const y = yPos(val);
              return (
                <g key={frac}>
                  <line x1={padL} y1={y} x2={width - padR} y2={y} stroke="#e2e8f0" strokeWidth="1" />
                  <text x={padL - 8} y={y + 4} textAnchor="end" fontSize="10" fill="#64748b" fontFamily="JetBrains Mono">
                    {val}
                  </text>
                </g>
              );
            })}

            {/* Split labels */}
            <text x={xPos(28)} y={padT + 14} fontSize="10" fill="#475569" textAnchor="middle">
              Train (Day &lt; 58)
            </text>
            <text x={xPos(63.5)} y={padT + 14} fontSize="10" fill="#475569" textAnchor="middle">
              Val (58–69)
            </text>
            <text x={xPos(79.5)} y={padT + 14} fontSize="10" fill="#92400e" textAnchor="middle">
              Test (70–89)
            </text>

            {/* Trend paths */}
            <path d={buildPath('APP')} fill="none" stroke="#d97706" strokeWidth="1.8" />
            <path d={buildPath('ATO')} fill="none" stroke="#dc2626" strokeWidth="1.8" />
            <path d={buildPath('SYNTHETIC_ID')} fill="none" stroke="#0f172a" strokeWidth="1.8" />

            {/* X-axis ticks */}
            {[0, 15, 30, 45, 58, 70, 89].map((day) => (
              <text
                key={day}
                x={xPos(day)}
                y={height - 10}
                textAnchor="middle"
                fontSize="10"
                fill="#64748b"
                fontFamily="JetBrains Mono"
              >
                D{day}
              </text>
            ))}
          </svg>
        </div>
      </div>

      {/* Transaction Monitoring Table */}
      <div className="bg-white border border-slate-200 rounded-lg p-6">
        <div className="flex flex-wrap items-center justify-between gap-4 mb-4">
          <h2 className="text-base font-semibold text-slate-900">Transaction Monitoring &amp; Module Alerts</h2>
          <div className="flex flex-wrap items-center gap-3">
            <input
              type="text"
              placeholder="Search tx, user, or payee..."
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              className="px-3 py-1.5 text-xs border border-slate-200 rounded-md focus:outline-none focus:border-slate-900"
            />
            <div className="flex items-center gap-1 p-1 bg-slate-100 rounded-md">
              {(['ALL', 'WARN', 'ALLOW'] as const).map((f) => (
                <button
                  key={f}
                  type="button"
                  onClick={() => setDecisionFilter(f)}
                  className={`px-3 py-1 text-xs font-medium rounded transition-colors cursor-pointer ${
                    decisionFilter === f ? 'bg-white text-slate-900 shadow-xs' : 'text-slate-600 hover:text-slate-900'
                  }`}
                >
                  {f}
                </button>
              ))}
            </div>
          </div>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse text-xs">
            <thead>
              <tr className="border-b border-slate-200 text-slate-500">
                <th className="py-2.5 pr-4 font-medium">Transaction</th>
                <th className="py-2.5 pr-4 font-medium">User / Payee</th>
                <th className="py-2.5 pr-4 font-medium text-right">Amount</th>
                <th className="py-2.5 pr-4 font-medium">APP</th>
                <th className="py-2.5 pr-4 font-medium">ATO</th>
                <th className="py-2.5 pr-4 font-medium">Synthetic ID</th>
                <th className="py-2.5 pr-4 font-medium">Gate Decision</th>
                <th className="py-2.5 font-medium">User Action</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {filteredEvents.length === 0 ? (
                <tr>
                  <td colSpan={8} className="py-8 text-center text-slate-500">
                    No scored transactions match the active filter.
                  </td>
                </tr>
              ) : (
                filteredEvents.map((ev) => {
                  const fmtMod = (m: 'APP' | 'ATO' | 'SYNTHETIC_ID') => {
                    const out = ev.modules[m];
                    if (!out || out.status !== 'ok') return 'Offline';
                    const pct = ((out.calibrated_probability ?? out.score ?? 0) * 100).toFixed(0);
                    return `${pct}% (${out.risk_band})`;
                  };
                  return (
                    <tr key={ev.prediction_id} className="hover:bg-slate-50">
                      <td className="py-2.5 pr-4 font-mono text-slate-900">{ev.transaction_id}</td>
                      <td className="py-2.5 pr-4 font-mono text-slate-600">
                        {ev.user_id} → {ev.payee_id}
                      </td>
                      <td className="py-2.5 pr-4 text-right font-mono tabular-nums text-slate-900">
                        {ev.amount.toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 })}
                      </td>
                      <td className="py-2.5 pr-4 font-mono tabular-nums text-slate-700">{fmtMod('APP')}</td>
                      <td className="py-2.5 pr-4 font-mono tabular-nums text-slate-700">{fmtMod('ATO')}</td>
                      <td className="py-2.5 pr-4 font-mono tabular-nums text-slate-700">{fmtMod('SYNTHETIC_ID')}</td>
                      <td className="py-2.5 pr-4 font-semibold">
                        <span className={ev.decision === 'WARN' ? 'text-amber-700' : 'text-emerald-700'}>
                          {ev.decision}
                        </span>
                        <span className="text-slate-400 font-normal ml-1.5 font-mono">
                          ({(ev.unified_risk_score * 100).toFixed(0)}%)
                        </span>
                      </td>
                      <td className="py-2.5 font-mono text-slate-700">{ev.user_override}</td>
                    </tr>
                  );
                })
              )}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
