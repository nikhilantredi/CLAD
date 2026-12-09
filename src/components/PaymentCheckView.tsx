import { useState } from 'react';
import {
  AlertTriangle,
  CheckCircle2,
  Lock,
  MessageSquare,
  RotateCcw,
  ShieldAlert,
  ShieldCheck,
  XCircle,
} from 'lucide-react';
import type {
  ChatbotAnswers,
  DecisionGateOutput,
  ModuleName,
  ModuleOutput,
  ScenarioPreset,
  TransactionContext,
  UserOverrideAction,
} from '../types/clad';

interface Props {
  scenarios: ScenarioPreset[];
  onAuditUpdated: () => void;
}

const CHATBOT_QUESTIONS: Array<{ key: keyof Omit<ChatbotAnswers, 'consented'>; prompt: string; hint: string }> = [
  {
    key: 'unexpected_call_or_message',
    prompt: 'Did someone contact you unexpectedly by phone or SMS right before this transfer?',
    hint: 'Unexpected inbound contact before a payment is a primary APP trigger.',
  },
  {
    key: 'urgency_or_secrecy_pressure',
    prompt: 'Are you being pressured to pay immediately or told not to verify with family or your bank?',
    hint: 'Artificial urgency or secrecy prevents independent verification.',
  },
  {
    key: 'asked_for_screen_share_or_otp',
    prompt: 'Were you asked to install remote screen-sharing software or read back a verification code?',
    hint: 'Screen sharing gives scammers live control over banking sessions.',
  },
  {
    key: 'authority_or_support_impersonation',
    prompt: 'Does the caller claim to be from bank fraud support, police, tax, or a government office?',
    hint: 'Legitimate institutions never instruct transfers to "safe" accounts.',
  },
  {
    key: 'unverified_payee_purpose',
    prompt: 'Are you sending funds to a new payee without verifying the account through an official channel?',
    hint: 'Check payee details independently before authorizing.',
  },
];

const DEFAULT_CHATBOT: ChatbotAnswers = {
  consented: false,
  unexpected_call_or_message: false,
  urgency_or_secrecy_pressure: false,
  asked_for_screen_share_or_otp: false,
  authority_or_support_impersonation: false,
  unverified_payee_purpose: false,
};

const MODULE_META: Record<ModuleName, { title: string; role: string }> = {
  APP: { title: 'APP Scam Detector', role: 'Transaction context + communication metadata + opt-in chatbot' },
  ATO: { title: 'Account Takeover Detector', role: '10-step payment sequence + device, location & typing drift' },
  SYNTHETIC_ID: { title: 'Synthetic Identity Detector', role: 'Bipartite identity cluster & time-aware payee graph' },
};

function RiskBandText({ band }: { band: ModuleOutput['risk_band'] }) {
  if (band === 'high') {
    return <span className="font-semibold text-red-700">High Risk</span>;
  }
  if (band === 'medium') {
    return <span className="font-semibold text-amber-700">Medium Risk</span>;
  }
  if (band === 'low') {
    return <span className="font-semibold text-emerald-700">Low Risk</span>;
  }
  return <span className="font-semibold text-slate-500">Unavailable</span>;
}

export function PaymentCheckView({ scenarios, onAuditUpdated }: Props) {
  const [selectedScenarioId, setSelectedScenarioId] = useState<string>(scenarios[0]?.id || '');
  const [tx, setTx] = useState<TransactionContext | null>(scenarios[0]?.transaction || null);
  const [chatbot, setChatbot] = useState<ChatbotAnswers>(DEFAULT_CHATBOT);
  const [failedModules, setFailedModules] = useState<ModuleName[]>([]);
  const [result, setResult] = useState<DecisionGateOutput | null>(null);
  const [overrideState, setOverrideState] = useState<UserOverrideAction>('PENDING');
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  if (!tx && scenarios.length > 0) {
    setTx(scenarios[0].transaction);
    setSelectedScenarioId(scenarios[0].id);
  }

  const handleSelectScenario = (sc: ScenarioPreset) => {
    setSelectedScenarioId(sc.id);
    setTx({
      ...sc.transaction,
      transaction_id: `tx_${Date.now().toString().slice(-6)}`,
    });
    setChatbot(DEFAULT_CHATBOT);
    setResult(null);
    setOverrideState('PENDING');
    setError(null);
  };

  const toggleFailedModule = (mod: ModuleName) => {
    setFailedModules((prev) =>
      prev.includes(mod) ? prev.filter((m) => m !== mod) : [...prev, mod],
    );
  };

  const computeLocalChatbotScore = (ans: ChatbotAnswers) => {
    if (!ans.consented) return 0;
    const weights: Array<[boolean, number]> = [
      [ans.unexpected_call_or_message, 0.22],
      [ans.urgency_or_secrecy_pressure, 0.26],
      [ans.asked_for_screen_share_or_otp, 0.28],
      [ans.authority_or_support_impersonation, 0.16],
      [ans.unverified_payee_purpose, 0.08],
    ];
    return Math.min(
      1,
      Math.round(weights.reduce((acc, [hit, w]) => acc + (hit ? w : 0), 0) * 1000) / 1000,
    );
  };

  const runScoreAll = async (overrideChatbot?: ChatbotAnswers) => {
    if (!tx) return;
    setLoading(true);
    setError(null);
    setOverrideState('PENDING');
    const activeChatbot = overrideChatbot ?? chatbot;
    const payloadTx: TransactionContext = {
      ...tx,
      chatbot_suspicion_score: activeChatbot.consented
        ? computeLocalChatbotScore(activeChatbot)
        : tx.chatbot_suspicion_score,
      chatbot_answers: activeChatbot.consented ? activeChatbot : undefined,
    };

    try {
      const res = await fetch('/api/score_all', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          transaction: payloadTx,
          simulate_failed_modules: failedModules,
        }),
      });
      if (!res.ok) {
        const errBody = await res.json().catch(() => ({}));
        throw new Error(errBody.error || 'Scoring request failed');
      }
      const data: DecisionGateOutput = await res.json();
      setResult(data);
      onAuditUpdated();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to reach CLAD scoring API');
    } finally {
      setLoading(false);
    }
  };

  const handleUserOverride = async (action: 'CONFIRMED' | 'CANCELLED') => {
    if (!result) return;
    try {
      const res = await fetch(`/api/audit/${result.prediction_id}/decision`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          action,
          notes:
            action === 'CANCELLED'
              ? 'User cancelled payment after reviewing CLAD warning'
              : 'User confirmed payment after reviewing CLAD warning',
        }),
      });
      if (res.ok) {
        setOverrideState(action);
        onAuditUpdated();
      }
    } catch {
      setError('Failed to record user override in audit log.');
    }
  };

  if (!tx) {
    return (
      <div className="bg-white border border-slate-200 rounded-lg p-8 text-center text-sm text-slate-500">
        Loading test-split scenarios from CLAD scoring engine...
      </div>
    );
  }

  const chatbotScore = computeLocalChatbotScore(chatbot);

  return (
    <div className="space-y-6">
      {/* Scenario Selector Bar */}
      <div className="bg-white border border-slate-200 rounded-lg p-5">
        <div className="flex flex-wrap items-center justify-between gap-4 mb-4">
          <div>
            <h1 className="text-xl font-semibold text-slate-900">
              Interactive Payment Risk &amp; Warning Simulator
            </h1>
            <p className="text-sm text-slate-600 mt-0.5">
              Select a chronological test-split scenario or adjust signals below. CLAD never blocks payments automatically—it issues ALLOW or WARN and preserves user control.
            </p>
          </div>
          <button
            type="button"
            onClick={() => runScoreAll()}
            disabled={loading}
            className="px-4 py-2 text-sm font-medium bg-slate-900 text-white rounded-md hover:bg-slate-800 disabled:opacity-50 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
          >
            {loading ? 'Scoring Layers...' : 'Score Transaction'}
          </button>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-5 gap-3">
          {scenarios.map((sc) => {
            const active = selectedScenarioId === sc.id;
            return (
              <button
                key={sc.id}
                type="button"
                onClick={() => handleSelectScenario(sc)}
                className={`text-left p-3 rounded-md border transition-colors cursor-pointer ${
                  active
                    ? 'border-slate-900 bg-slate-50'
                    : 'border-slate-200 bg-white hover:border-slate-300'
                }`}
              >
                <div className="text-xs text-slate-500 mb-1 truncate">{sc.expected_pattern}</div>
                <div className="text-sm font-semibold text-slate-900 leading-snug">{sc.title}</div>
                <div className="text-xs text-slate-600 mt-1 line-clamp-2">{sc.subtitle}</div>
              </button>
            );
          })}
        </div>
      </div>

      {/* Main 2-Column Split */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
        {/* Left: Input Controls + Consent Chatbot */}
        <div className="lg:col-span-5 space-y-6">
          <div className="bg-white border border-slate-200 rounded-lg p-5 space-y-5">
            <div className="flex items-center justify-between border-b border-slate-100 pb-3">
              <h2 className="text-base font-semibold text-slate-900">Transaction &amp; Layer Signals</h2>
              <span className="text-xs font-mono text-slate-500 tabular-nums">{tx.transaction_id}</span>
            </div>

            <div className="grid grid-cols-2 gap-3 text-sm">
              <label className="block">
                <span className="text-xs text-slate-600">Amount (INR)</span>
                <input
                  type="number"
                  min={1}
                  value={tx.amount}
                  onChange={(e) => setTx({ ...tx, amount: Math.max(1, Number(e.target.value)) })}
                  className="mt-1 w-full px-3 py-1.5 border border-slate-200 rounded-md font-mono tabular-nums text-slate-900 focus:outline-none focus:border-slate-900"
                />
              </label>
              <label className="block">
                <span className="text-xs text-slate-600">User Past Median</span>
                <input
                  type="number"
                  min={1}
                  value={tx.user_median_amount_past}
                  onChange={(e) =>
                    setTx({ ...tx, user_median_amount_past: Math.max(1, Number(e.target.value)) })
                  }
                  className="mt-1 w-full px-3 py-1.5 border border-slate-200 rounded-md font-mono tabular-nums text-slate-900 focus:outline-none focus:border-slate-900"
                />
              </label>
              <label className="block">
                <span className="text-xs text-slate-600">Hour of Day (0–23)</span>
                <input
                  type="number"
                  min={0}
                  max={23}
                  value={tx.hour_of_day}
                  onChange={(e) =>
                    setTx({ ...tx, hour_of_day: Math.min(23, Math.max(0, Number(e.target.value))) })
                  }
                  className="mt-1 w-full px-3 py-1.5 border border-slate-200 rounded-md font-mono tabular-nums text-slate-900 focus:outline-none focus:border-slate-900"
                />
              </label>
              <label className="block">
                <span className="text-xs text-slate-600">Payee ID</span>
                <input
                  type="text"
                  value={tx.payee_id}
                  onChange={(e) => setTx({ ...tx, payee_id: e.target.value })}
                  className="mt-1 w-full px-3 py-1.5 border border-slate-200 rounded-md font-mono text-slate-900 focus:outline-none focus:border-slate-900"
                />
              </label>
            </div>

            {/* Metadata & Session Toggles */}
            <div className="border-t border-slate-100 pt-4 space-y-3">
              <div className="text-xs font-semibold text-slate-700">Communication Metadata &amp; Session Signals</div>
              <div className="grid grid-cols-2 gap-2 text-xs">
                {[
                  ['is_new_payee', 'First-time Payee'],
                  ['unknown_call_active_or_recent', 'Unknown Call Metadata'],
                  ['unknown_sms_trigger', 'Unknown SMS Trigger'],
                  ['screen_share_active', 'Screen-Share Indicator'],
                  ['is_new_device', 'New Login Device'],
                  ['recent_sim_change', 'Recent SIM Swap'],
                ].map(([field, label]) => {
                  const key = field as keyof TransactionContext;
                  const checked = Boolean(tx[key]);
                  return (
                    <label
                      key={field}
                      className="flex items-center gap-2 p-2 border border-slate-200 rounded-md cursor-pointer hover:bg-slate-50"
                    >
                      <input
                        type="checkbox"
                        checked={checked}
                        onChange={(e) => setTx({ ...tx, [key]: e.target.checked ? 1 : 0 })}
                        className="accent-slate-900"
                      />
                      <span className="text-slate-700">{label}</span>
                    </label>
                  );
                })}
              </div>

              <div className="grid grid-cols-3 gap-3 text-xs pt-1">
                <label className="block">
                  <span className="text-slate-600">Location Jump (km)</span>
                  <input
                    type="number"
                    min={0}
                    value={tx.location_jump_km}
                    onChange={(e) => setTx({ ...tx, location_jump_km: Math.max(0, Number(e.target.value)) })}
                    className="mt-1 w-full px-2.5 py-1.5 border border-slate-200 rounded-md font-mono tabular-nums"
                  />
                </label>
                <label className="block">
                  <span className="text-slate-600">Failed Logins (24h)</span>
                  <input
                    type="number"
                    min={0}
                    value={tx.failed_logins_24h}
                    onChange={(e) => setTx({ ...tx, failed_logins_24h: Math.max(0, Number(e.target.value)) })}
                    className="mt-1 w-full px-2.5 py-1.5 border border-slate-200 rounded-md font-mono tabular-nums"
                  />
                </label>
                <label className="block">
                  <span className="text-slate-600">ID Cluster Size</span>
                  <input
                    type="number"
                    min={1}
                    value={tx.id_cluster_size}
                    onChange={(e) => setTx({ ...tx, id_cluster_size: Math.max(1, Number(e.target.value)) })}
                    className="mt-1 w-full px-2.5 py-1.5 border border-slate-200 rounded-md font-mono tabular-nums"
                  />
                </label>
              </div>
            </div>

            {/* Fault Tolerance / Missing Module Test */}
            <div className="border-t border-slate-100 pt-4">
              <div className="text-xs font-semibold text-slate-700 mb-2">
                Fault-Isolation Test (Simulate Module Offline)
              </div>
              <div className="flex flex-wrap gap-2">
                {(['APP', 'ATO', 'SYNTHETIC_ID'] as ModuleName[]).map((mod) => {
                  const offline = failedModules.includes(mod);
                  return (
                    <button
                      key={mod}
                      type="button"
                      onClick={() => toggleFailedModule(mod)}
                      className={`px-3 py-1.5 text-xs font-medium rounded-md border transition-colors cursor-pointer whitespace-nowrap shrink-0 ${
                        offline
                          ? 'bg-amber-50 border-amber-300 text-amber-800'
                          : 'bg-white border-slate-200 text-slate-700 hover:bg-slate-50'
                      }`}
                    >
                      {mod}: {offline ? 'Simulated Offline' : 'Online'}
                    </button>
                  );
                })}
              </div>
            </div>
          </div>

          {/* Consent-Based APP Chatbot */}
          <div className="bg-white border border-slate-200 rounded-lg p-5 space-y-4">
            <div className="flex items-start justify-between gap-3">
              <div>
                <h2 className="text-base font-semibold text-slate-900 flex items-center gap-2">
                  <MessageSquare className="w-4 h-4 text-slate-700" />
                  Consent-Based APP Safety Check
                </h2>
                <p className="text-xs text-slate-600 mt-1">
                  Privacy guarantee: Call audio, SMS bodies, and personal messages are never accessed or stored. Only your explicit opt-in answers below are scored.
                </p>
              </div>
            </div>

            {!chatbot.consented ? (
              <div className="p-4 bg-slate-50 border border-slate-200 rounded-md flex items-center justify-between gap-4">
                <div className="text-xs text-slate-700 flex items-center gap-2">
                  <Lock className="w-4 h-4 text-slate-500 shrink-0" />
                  <span>Opt in to answer 5 short questions about this payment.</span>
                </div>
                <button
                  type="button"
                  onClick={() => setChatbot({ ...chatbot, consented: true })}
                  className="px-3.5 py-2 text-xs font-medium bg-slate-900 text-white rounded-md hover:bg-slate-800 whitespace-nowrap shrink-0 cursor-pointer"
                >
                  Opt In &amp; Start Check
                </button>
              </div>
            ) : (
              <div className="space-y-3">
                {CHATBOT_QUESTIONS.map((q) => {
                  const val = chatbot[q.key];
                  return (
                    <div key={q.key} className="p-3 border border-slate-200 rounded-md space-y-2">
                      <div className="text-xs font-medium text-slate-900">{q.prompt}</div>
                      <div className="flex items-center justify-between gap-3">
                        <span className="text-xs text-slate-500">{q.hint}</span>
                        <div className="flex items-center gap-1 bg-slate-100 p-0.5 rounded-md shrink-0">
                          <button
                            type="button"
                            onClick={() => setChatbot({ ...chatbot, [q.key]: false })}
                            className={`px-2.5 py-1 text-xs rounded transition-colors cursor-pointer ${
                              !val ? 'bg-white text-slate-900 font-medium shadow-xs' : 'text-slate-600'
                            }`}
                          >
                            No
                          </button>
                          <button
                            type="button"
                            onClick={() => setChatbot({ ...chatbot, [q.key]: true })}
                            className={`px-2.5 py-1 text-xs rounded transition-colors cursor-pointer ${
                              val ? 'bg-amber-600 text-white font-medium' : 'text-slate-600'
                            }`}
                          >
                            Yes
                          </button>
                        </div>
                      </div>
                    </div>
                  );
                })}

                <div className="flex items-center justify-between pt-2">
                  <div className="text-xs text-slate-600">
                    Chatbot Suspicion Signal:{' '}
                    <span className="font-mono font-semibold text-slate-900 tabular-nums">
                      {chatbotScore.toFixed(2)}
                    </span>
                  </div>
                  <div className="flex items-center gap-2">
                    <button
                      type="button"
                      onClick={() => {
                        setChatbot(DEFAULT_CHATBOT);
                        runScoreAll(DEFAULT_CHATBOT);
                      }}
                      className="px-3 py-1.5 text-xs text-slate-600 hover:text-slate-900 flex items-center gap-1 cursor-pointer"
                    >
                      <RotateCcw className="w-3.5 h-3.5" />
                      Opt Out / Reset
                    </button>
                    <button
                      type="button"
                      onClick={() => runScoreAll(chatbot)}
                      className="px-3.5 py-1.5 text-xs font-medium bg-slate-900 text-white rounded-md hover:bg-slate-800 cursor-pointer"
                    >
                      Apply Answers &amp; Re-Score
                    </button>
                  </div>
                </div>
              </div>
            )}
          </div>
        </div>

        {/* Right: Unified Decision Gate + 3 Independent Modules */}
        <div className="lg:col-span-7 space-y-6">
          {error && (
            <div className="p-4 bg-red-50 border border-red-200 rounded-lg text-sm text-red-800">
              {error}
            </div>
          )}

          {!result ? (
            <div className="bg-white border border-slate-200 rounded-lg p-10 text-center space-y-3">
              <ShieldCheck className="w-8 h-8 text-slate-400 mx-auto" />
              <div className="text-base font-semibold text-slate-900">Ready to Score Payment</div>
              <p className="text-sm text-slate-600 max-w-md mx-auto">
                Click <span className="font-medium text-slate-900">Score Transaction</span> above to evaluate APP, ATO, and Synthetic Identity modules through the Unified Decision Gate.
              </p>
            </div>
          ) : (
            <>
              {/* Decision Gate Outcome Panel */}
              <div
                className={`border rounded-lg p-6 ${
                  result.decision === 'WARN'
                    ? 'bg-amber-50/70 border-amber-300'
                    : 'bg-emerald-50/60 border-emerald-200'
                }`}
              >
                <div className="flex flex-wrap items-start justify-between gap-4">
                  <div className="flex items-start gap-3">
                    {result.decision === 'WARN' ? (
                      <ShieldAlert className="w-6 h-6 text-amber-700 mt-0.5 shrink-0" />
                    ) : (
                      <ShieldCheck className="w-6 h-6 text-emerald-700 mt-0.5 shrink-0" />
                    )}
                    <div>
                      <div className="flex items-center gap-2 text-xs text-slate-600">
                        <span>Unified Decision Gate</span>
                        <span aria-hidden="true">·</span>
                        <span className="font-mono">{result.gate_mode}</span>
                        <span aria-hidden="true">·</span>
                        <span className="font-mono tabular-nums">{result.prediction_id}</span>
                      </div>
                      <h2 className="text-2xl font-bold text-slate-900 mt-1">
                        {result.decision === 'WARN'
                          ? 'WARN — Review Before Authorizing'
                          : 'ALLOW — Normal Activity Profile'}
                      </h2>
                    </div>
                  </div>

                  <div className="text-right">
                    <div className="text-xs text-slate-600">Calibrated Fusion Score</div>
                    <div className="text-2xl font-mono font-bold text-slate-900 tabular-nums">
                      {(result.unified_risk_score * 100).toFixed(1)}%
                    </div>
                  </div>
                </div>

                {/* Human-Readable Reasons */}
                <div className="mt-4 pt-4 border-t border-slate-200/80 space-y-1.5">
                  <div className="text-xs font-semibold text-slate-700">Contributing Risk Reasons</div>
                  <ul className="space-y-1 text-sm text-slate-800">
                    {result.reasons.map((r, i) => (
                      <li key={i} className="flex items-start gap-2">
                        <span className="text-slate-400 select-none">•</span>
                        <span>{r}</span>
                      </li>
                    ))}
                  </ul>
                </div>

                {result.failed_modules.length > 0 && (
                  <div className="mt-3 p-3 bg-white/80 border border-amber-200 rounded-md text-xs text-amber-900 flex items-center gap-2">
                    <AlertTriangle className="w-4 h-4 text-amber-700 shrink-0" />
                    <span>
                      Degraded mode active: {result.failed_modules.join(', ')} unavailable. Gate switched to conservative rule fallback without treating missing modules as safe.
                    </span>
                  </div>
                )}

                {/* User Confirm / Cancel Controls (Never Auto-Block) */}
                <div className="mt-5 pt-4 border-t border-slate-200/80 flex flex-wrap items-center justify-between gap-4">
                  <div className="text-xs text-slate-600">
                    {overrideState === 'PENDING'
                      ? 'Final control remains with the user. Confirm or cancel this transaction.'
                      : `Audit decision recorded: User ${overrideState.toLowerCase()} transaction.`}
                  </div>
                  <div className="flex items-center gap-3">
                    {overrideState === 'PENDING' ? (
                      <>
                        <button
                          type="button"
                          onClick={() => handleUserOverride('CANCELLED')}
                          className="px-4 py-2 text-xs font-medium bg-white border border-slate-300 text-slate-900 rounded-md hover:bg-slate-100 flex items-center gap-1.5 cursor-pointer"
                        >
                          <XCircle className="w-4 h-4 text-red-600" />
                          Cancel Payment
                        </button>
                        <button
                          type="button"
                          onClick={() => handleUserOverride('CONFIRMED')}
                          className="px-4 py-2 text-xs font-medium bg-slate-900 text-white rounded-md hover:bg-slate-800 flex items-center gap-1.5 cursor-pointer"
                        >
                          <CheckCircle2 className="w-4 h-4" />
                          Confirm &amp; Proceed
                        </button>
                      </>
                    ) : (
                      <span className="text-xs font-semibold text-slate-900 font-mono">
                        Status: {overrideState}
                      </span>
                    )}
                  </div>
                </div>
              </div>

              {/* Three Independent Module Outputs */}
              <div className="space-y-4">
                <h3 className="text-sm font-semibold text-slate-700">
                  Independent Detection Layer Outputs
                </h3>
                <div className="grid grid-cols-1 gap-4">
                  {(['APP', 'ATO', 'SYNTHETIC_ID'] as ModuleName[]).map((modKey) => {
                    const mod = result.modules[modKey];
                    const meta = MODULE_META[modKey];
                    const prob = mod.calibrated_probability ?? mod.score;
                    return (
                      <div key={modKey} className="bg-white border border-slate-200 rounded-lg p-5">
                        <div className="flex flex-wrap items-start justify-between gap-3">
                          <div>
                            <div className="flex items-center gap-2 text-xs text-slate-500">
                              <span className="font-mono">{modKey}</span>
                              <span aria-hidden="true">·</span>
                              <span>{mod.model_version}</span>
                              <span aria-hidden="true">·</span>
                              <span className="font-mono tabular-nums">{mod.latency_ms.toFixed(1)} ms</span>
                            </div>
                            <h4 className="text-base font-semibold text-slate-900 mt-0.5">{meta.title}</h4>
                            <p className="text-xs text-slate-500">{meta.role}</p>
                          </div>

                          <div className="text-right">
                            <div className="text-xs">
                              <RiskBandText band={mod.risk_band} />
                            </div>
                            <div className="text-lg font-mono font-semibold text-slate-900 tabular-nums mt-0.5">
                              {prob !== null ? `${(prob * 100).toFixed(1)}%` : 'N/A'}
                            </div>
                          </div>
                        </div>

                        <div className="mt-3 pt-3 border-t border-slate-100 text-sm text-slate-700">
                          {mod.reason}
                        </div>

                        {mod.contributing_features.length > 0 && (
                          <div className="mt-4 space-y-2">
                            <div className="text-xs font-medium text-slate-500">Top Feature Attributions</div>
                            <div className="space-y-1.5">
                              {mod.contributing_features.map((feat) => {
                                const widthPct = Math.min(100, Math.max(8, Math.abs(feat.impact) * 45));
                                const isRisk = feat.direction === 'risk_increasing';
                                return (
                                  <div key={feat.feature} className="grid grid-cols-12 items-center gap-2 text-xs">
                                    <div className="col-span-6 truncate text-slate-700" title={feat.label}>
                                      {feat.label}
                                    </div>
                                    <div className="col-span-2 text-right font-mono tabular-nums text-slate-500">
                                      {feat.value}
                                    </div>
                                    <div className="col-span-4 flex items-center gap-2">
                                      <div className="flex-1 h-1.5 bg-slate-100 rounded overflow-hidden">
                                        <div
                                          className={`h-full rounded ${isRisk ? 'bg-amber-600' : 'bg-emerald-600'}`}
                                          style={{ width: `${widthPct}%` }}
                                        />
                                      </div>
                                      <span className="font-mono tabular-nums text-slate-600 w-12 text-right">
                                        {feat.impact >= 0 ? `+${feat.impact.toFixed(2)}` : feat.impact.toFixed(2)}
                                      </span>
                                    </div>
                                  </div>
                                );
                              })}
                            </div>
                          </div>
                        )}
                      </div>
                    );
                  })}
                </div>
              </div>
            </>
          )}
        </div>
      </div>
    </div>
  );
}
