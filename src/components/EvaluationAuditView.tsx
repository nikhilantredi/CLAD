import { Download } from 'lucide-react';
import type { AuditRecord, ClassificationMetrics, DashboardPayload } from '../types/clad';

interface Props {
  dashboard: DashboardPayload | null;
  auditEvents: AuditRecord[];
}

function MetricRow({ label, m }: { label: string; m: ClassificationMetrics }) {
  return (
    <tr className="hover:bg-slate-50">
      <td className="py-2.5 pr-4 font-medium text-slate-900">{label}</td>
      <td className="py-2.5 pr-4 text-right font-mono tabular-nums font-semibold text-slate-900">
        {m.pr_auc.toFixed(4)}
      </td>
      <td className="py-2.5 pr-4 text-right font-mono tabular-nums text-slate-700">
        {m.precision.toFixed(3)}
      </td>
      <td className="py-2.5 pr-4 text-right font-mono tabular-nums text-slate-700">
        {m.recall.toFixed(3)}
      </td>
      <td className="py-2.5 pr-4 text-right font-mono tabular-nums text-slate-700">
        {m.f1.toFixed(3)}
      </td>
      <td className="py-2.5 pr-4 text-right font-mono tabular-nums text-slate-700">
        {(m.fpr * 100).toFixed(2)}%
      </td>
      <td className="py-2.5 pr-4 text-right font-mono tabular-nums text-slate-700">
        {(m.alert_rate * 100).toFixed(2)}%
      </td>
      <td className="py-2.5 text-right font-mono tabular-nums text-slate-600">
        {m.ece.toFixed(4)}
      </td>
    </tr>
  );
}

export function EvaluationAuditView({ dashboard, auditEvents }: Props) {
  if (!dashboard) {
    return (
      <div className="bg-white border border-slate-200 rounded-lg p-8 text-sm text-slate-500">
        Loading evaluation report and audit history...
      </div>
    );
  }

  const { evaluation } = dashboard;
  const stacker = evaluation.unified.logistic_stacker;

  return (
    <div className="space-y-6">
      {/* Newly Measured Evaluation Metrics */}
      <div className="bg-white border border-slate-200 rounded-lg p-6 space-y-4">
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div>
            <h1 className="text-xl font-semibold text-slate-900">
              Chronological Test-Split Evaluation &amp; Ablation Results
            </h1>
            <p className="text-sm text-slate-600 mt-0.5">
              Measured directly on {evaluation.test_rows.toLocaleString()} held-out test transactions (days 70–89, fraud rate {(evaluation.test_fraud_rate * 100).toFixed(2)}%) using validation-calibrated probabilities.
            </p>
          </div>
          <div className="flex flex-col items-end gap-2">
            <a
              href="/api/download-zip"
              download="CLAD_project.zip"
              className="px-3.5 py-2 text-xs font-medium bg-slate-900 text-white rounded-md hover:bg-slate-800 transition-colors inline-flex items-center gap-1.5 whitespace-nowrap shrink-0"
            >
              <Download className="w-3.5 h-3.5" />
              Download Project (.zip)
            </a>
            <div className="text-xs font-mono text-slate-600 tabular-nums">
              Stacker Confusion Matrix: TP {stacker.confusion_matrix.tp} · FP {stacker.confusion_matrix.fp} · FN {stacker.confusion_matrix.fn} · TN {stacker.confusion_matrix.tn}
            </div>
          </div>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse text-xs">
            <thead>
              <tr className="border-b border-slate-200 text-slate-500">
                <th className="py-2.5 pr-4 font-medium">Model / Configuration</th>
                <th className="py-2.5 pr-4 font-medium text-right">PR-AUC</th>
                <th className="py-2.5 pr-4 font-medium text-right">Precision</th>
                <th className="py-2.5 pr-4 font-medium text-right">Recall</th>
                <th className="py-2.5 pr-4 font-medium text-right">F1</th>
                <th className="py-2.5 pr-4 font-medium text-right">FPR</th>
                <th className="py-2.5 pr-4 font-medium text-right">Alert Rate</th>
                <th className="py-2.5 font-medium text-right">Cal. ECE</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              <MetricRow label="Module 1: APP (evaluated on APP fraud)" m={evaluation.modules.APP_on_APP} />
              <MetricRow label="Module 2: ATO (evaluated on ATO fraud)" m={evaluation.modules.ATO_on_ATO} />
              <MetricRow
                label="Module 3: Synthetic ID (evaluated on Synthetic ID)"
                m={evaluation.modules.SYNTHETIC_ID_on_SYNTHETIC_ID}
              />
              <MetricRow label="Unified Gate: Logistic Regression Stacker (All Fraud)" m={evaluation.unified.logistic_stacker} />
              <MetricRow label="Unified Gate: Rule-Based Fallback (All Fraud)" m={evaluation.unified.rule_fallback} />
              <MetricRow label="Ablation: Without APP Module (All Fraud)" m={evaluation.ablations.without_app} />
              <MetricRow label="Ablation: Without ATO Module (All Fraud)" m={evaluation.ablations.without_ato} />
              <MetricRow
                label="Ablation: Without Synthetic ID Module (All Fraud)"
                m={evaluation.ablations.without_synthetic_id}
              />
            </tbody>
          </table>
        </div>
      </div>

      {/* Historical README Phase 1.5 Reference */}
      <div className="bg-white border border-slate-200 rounded-lg p-6 space-y-3">
        <div>
          <h2 className="text-base font-semibold text-slate-900">
            Historical Phase 1.5 Baseline Findings (Preserved from Attached README)
          </h2>
          <p className="text-xs text-slate-600 mt-0.5">{evaluation.historical_readme_baseline.note}</p>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse text-xs">
            <thead>
              <tr className="border-b border-slate-200 text-slate-500">
                <th className="py-2 pr-4 font-medium">Transaction-Layer Baseline Model</th>
                <th className="py-2 pr-4 font-medium text-right">Overall PR-AUC</th>
                <th className="py-2 pr-4 font-medium text-right">APP</th>
                <th className="py-2 pr-4 font-medium text-right">ATO</th>
                <th className="py-2 font-medium text-right">Synthetic ID</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 font-mono tabular-nums">
              {evaluation.historical_readme_baseline.rows.map((r) => (
                <tr key={r.model} className="hover:bg-slate-50">
                  <td className="py-2 pr-4 font-sans text-slate-800">{r.model}</td>
                  <td className="py-2 pr-4 text-right text-slate-900">{r.overall.toFixed(3)}</td>
                  <td className="py-2 pr-4 text-right text-slate-700">{r.app.toFixed(3)}</td>
                  <td className="py-2 pr-4 text-right text-slate-700">{r.ato.toFixed(3)}</td>
                  <td className="py-2 text-right text-slate-900">{r.synthetic_id.toFixed(3)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* Audit Log Trail */}
      <div className="bg-white border border-slate-200 rounded-lg p-6 space-y-4">
        <div>
          <h2 className="text-base font-semibold text-slate-900">Persistent Audit Log</h2>
          <p className="text-xs text-slate-600 mt-0.5">
            Every Decision Gate evaluation and user Confirm/Cancel decision is persisted for compliance review.
          </p>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse text-xs">
            <thead>
              <tr className="border-b border-slate-200 text-slate-500">
                <th className="py-2 pr-4 font-medium">Prediction ID</th>
                <th className="py-2 pr-4 font-medium">Transaction</th>
                <th className="py-2 pr-4 font-medium">Gate Mode</th>
                <th className="py-2 pr-4 font-medium">Decision</th>
                <th className="py-2 pr-4 font-medium">Failed Modules</th>
                <th className="py-2 pr-4 font-medium">User Override</th>
                <th className="py-2 font-medium">Primary Reason</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {auditEvents.map((ev) => (
                <tr key={ev.prediction_id} className="hover:bg-slate-50">
                  <td className="py-2.5 pr-4 font-mono text-slate-900">{ev.prediction_id}</td>
                  <td className="py-2.5 pr-4 font-mono text-slate-600">{ev.transaction_id}</td>
                  <td className="py-2.5 pr-4 font-mono text-slate-600">{ev.gate_mode}</td>
                  <td className="py-2.5 pr-4 font-semibold">
                    <span className={ev.decision === 'WARN' ? 'text-amber-700' : 'text-emerald-700'}>
                      {ev.decision}
                    </span>
                  </td>
                  <td className="py-2.5 pr-4 font-mono text-slate-600">
                    {ev.failed_modules.length ? ev.failed_modules.join(', ') : 'None'}
                  </td>
                  <td className="py-2.5 pr-4 font-mono text-slate-800">{ev.user_override}</td>
                  <td className="py-2.5 text-slate-600 max-w-md truncate">{ev.reasons[0] || '—'}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
