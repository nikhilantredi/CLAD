import fs from 'fs';
import path from 'path';
import crypto from 'crypto';

export type ModuleName = 'APP' | 'ATO' | 'SYNTHETIC_ID';
export type ModuleStatus = 'ok' | 'error' | 'unavailable';
export type RiskBand = 'low' | 'medium' | 'high' | 'unknown';
export type FinalDecision = 'ALLOW' | 'WARN';
export type UserOverrideAction = 'PENDING' | 'CONFIRMED' | 'CANCELLED';

export interface FeatureContribution {
  feature: string;
  label: string;
  value: number;
  impact: number;
  direction: 'risk_increasing' | 'risk_reducing';
}

export interface ModuleOutput {
  module: ModuleName;
  status: ModuleStatus;
  score: number | null;
  calibrated_probability: number | null;
  risk_band: RiskBand;
  flag: boolean;
  reason: string;
  contributing_features: FeatureContribution[];
  latency_ms: number;
  model_version: string;
  error_detail?: string;
}

export interface ChatbotAnswers {
  consented: boolean;
  unexpected_call_or_message: boolean;
  urgency_or_secrecy_pressure: boolean;
  asked_for_screen_share_or_otp: boolean;
  authority_or_support_impersonation: boolean;
  unverified_payee_purpose: boolean;
}

export interface TransactionContext {
  transaction_id: string;
  user_id: string;
  payee_id: string;
  amount: number;
  timestamp_utc?: string;
  day_index?: number;
  hour_of_day: number;
  payment_type: string;
  user_tx_count_past: number;
  user_median_amount_past: number;
  user_mean_amount_past: number;
  user_std_amount_past: number;
  time_since_last_tx_sec: number;
  tx_count_1h: number;
  tx_count_24h: number;
  is_new_payee: number;
  unknown_call_active_or_recent: number;
  unknown_sms_trigger: number;
  screen_share_active: number;
  chatbot_suspicion_score: number;
  chatbot_answers?: ChatbotAnswers;
  is_new_device: number;
  location_jump_km: number;
  login_to_tx_sec: number;
  failed_logins_24h: number;
  recent_sim_change: number;
  typing_drift_score: number;
  tx_velocity_1h: number;
  account_age_days: number;
  id_cluster_size: number;
  shared_phone_accounts: number;
  shared_address_accounts: number;
  shared_device_accounts: number;
  identity_consistency_score: number;
  identity_builder_score: number;
  payee_prior_senders_count: number;
  payee_same_cluster_senders_count: number;
}

export interface DecisionGateOutput {
  prediction_id: string;
  transaction_id: string;
  decision: FinalDecision;
  gate_mode: string;
  unified_risk_score: number;
  risk_band: RiskBand;
  reasons: string[];
  modules: Record<ModuleName, ModuleOutput>;
  failed_modules: ModuleName[];
  user_action_required: boolean;
  timestamp_utc: string;
}

export interface AuditRecord {
  prediction_id: string;
  transaction_id: string;
  user_id: string;
  payee_id: string;
  amount: number;
  payment_type: string;
  decision: FinalDecision;
  gate_mode: string;
  unified_risk_score: number;
  risk_band: RiskBand;
  failed_modules: ModuleName[];
  reasons: string[];
  modules: Record<ModuleName, ModuleOutput>;
  user_override: UserOverrideAction;
  override_notes?: string;
  created_at: string;
  updated_at: string;
}

interface TrainedLinearModel {
  featureNames: string[];
  means: number[];
  stds: number[];
  weights: number[];
  bias: number;
  plattA: number;
  plattB: number;
  threshold: number;
}

export interface ClassificationMetrics {
  pr_auc: number;
  precision: number;
  recall: number;
  f1: number;
  fpr: number;
  alert_rate: number;
  ece: number;
  confusion_matrix: { tn: number; fp: number; fn: number; tp: number };
  threshold: number;
}

export interface GraphClusterView {
  cluster_id: string;
  ring_label: string;
  user_ids: string[];
  nodes: Array<{ id: string; label: string; kind: 'user' | 'phone' | 'address' | 'device' | 'payee'; suspicious: boolean }>;
  edges: Array<{ source: string; target: string; relation: string }>;
}

const FEATURE_LABELS: Record<string, string> = {
  amount_to_user_median: 'Amount far above user normal median',
  amount_zscore: 'Unusual amount deviation vs past spending',
  is_new_payee: 'First-time / unverified payee',
  is_odd_hour: 'Late-night or off-peak transaction hour',
  tx_count_1h: 'Elevated 1-hour transaction burst',
  tx_count_24h: 'Elevated 24-hour transaction volume',
  unknown_call_active_or_recent: 'Recent unknown phone call metadata',
  unknown_sms_trigger: 'Unknown SMS trigger metadata',
  screen_share_active: 'Active screen-sharing indicator',
  chatbot_suspicion_score: 'Consent chatbot social-engineering signals',
  is_new_device: 'Unrecognized login device',
  location_jump_log: 'Abrupt geographic location jump',
  login_to_tx_log: 'Rapid login-to-payment timing',
  failed_logins_24h: 'Recent failed login attempts',
  recent_sim_change: 'Recent SIM / carrier swap indicator',
  typing_drift_score: 'Behavioural typing/swipe drift',
  time_since_last_tx_log: 'Compressed inter-transaction gap',
  id_cluster_size: 'Multi-account shared identity cluster',
  shared_phone_accounts: 'Multiple accounts sharing phone identifier',
  shared_address_accounts: 'Multiple accounts sharing address identifier',
  shared_device_accounts: 'Multiple accounts sharing device identifier',
  account_age_days: 'Short account tenure / onboarding age',
  identity_consistency_score: 'Low identity attribute consistency',
  identity_builder_score: 'Elevated synthetic builder pattern',
  payee_prior_senders_count: 'Concentrated inbound payee senders',
  payee_same_cluster_senders_count: 'Payee funded by same identity cluster',
  payee_cluster_concentration: 'High cluster concentration on payee',
};

const APP_FEATURES = [
  'amount_to_user_median',
  'is_new_payee',
  'is_odd_hour',
  'tx_count_24h',
  'unknown_call_active_or_recent',
  'unknown_sms_trigger',
  'screen_share_active',
  'chatbot_suspicion_score',
];

const ATO_FEATURES = [
  'amount_to_user_median',
  'amount_zscore',
  'is_odd_hour',
  'time_since_last_tx_log',
  'tx_count_1h',
  'tx_count_24h',
  'is_new_payee',
  'is_new_device',
  'location_jump_log',
  'login_to_tx_log',
  'failed_logins_24h',
  'recent_sim_change',
  'typing_drift_score',
];

const SYNTH_FEATURES = [
  'id_cluster_size',
  'shared_phone_accounts',
  'shared_address_accounts',
  'shared_device_accounts',
  'account_age_days',
  'identity_consistency_score',
  'identity_builder_score',
  'payee_prior_senders_count',
  'payee_same_cluster_senders_count',
  'payee_cluster_concentration',
  'amount_to_user_median',
  'tx_count_24h',
];

const ODD_HOURS = new Set([0, 1, 2, 3, 4, 5, 23]);

function sigmoid(z: number): number {
  if (z >= 0) {
    const ez = Math.exp(-z);
    return 1 / (1 + ez);
  }
  const ez = Math.exp(z);
  return ez / (1 + ez);
}

export function scoreToRiskBand(score: number | null): RiskBand {
  if (score === null || Number.isNaN(score)) return 'unknown';
  if (score >= 0.65) return 'high';
  if (score >= 0.30) return 'medium';
  return 'low';
}

export function evaluateChatbot(answers?: ChatbotAnswers): {
  consented: boolean;
  suspicion_score: number;
  flagged_signals: string[];
  summary: string;
} {
  if (!answers || !answers.consented) {
    return {
      consented: false,
      suspicion_score: 0,
      flagged_signals: [],
      summary: 'User did not opt in to the APP verification check.',
    };
  }
  const items: Array<[boolean, number, string]> = [
    [answers.unexpected_call_or_message, 0.22, 'unexpected call or message trigger'],
    [answers.urgency_or_secrecy_pressure, 0.26, 'urgency or secrecy pressure'],
    [answers.asked_for_screen_share_or_otp, 0.28, 'remote screen-sharing or OTP request'],
    [answers.authority_or_support_impersonation, 0.16, 'authority or support impersonation'],
    [answers.unverified_payee_purpose, 0.08, 'unverified payee purpose'],
  ];
  let score = 0;
  const flagged: string[] = [];
  for (const [hit, w, label] of items) {
    if (hit) {
      score += w;
      flagged.push(label);
    }
  }
  score = Math.min(1, Math.round(score * 1000) / 1000);
  return {
    consented: true,
    suspicion_score: score,
    flagged_signals: flagged,
    summary: flagged.length
      ? `Consent check flagged: ${flagged.join(', ')}`
      : 'Consent check completed with no coercion indicators reported.',
  };
}

function buildFeatureRecord(tx: TransactionContext): Record<string, number> {
  const med = Math.max(tx.user_median_amount_past || 1200, 1);
  const mean = Math.max(tx.user_mean_amount_past || 1400, 1);
  const std = Math.max(tx.user_std_amount_past || 600, 100);
  const amtRatio = Math.min(tx.amount / med, 50);
  const amtZ = Math.max(-5, Math.min((tx.amount - mean) / std, 25));
  const odd = ODD_HOURS.has(tx.hour_of_day) ? 1 : 0;
  const gapSec = Math.max(1, tx.time_since_last_tx_sec || 86400);

  let chatbotScore = tx.chatbot_suspicion_score || 0;
  if (tx.chatbot_answers?.consented) {
    chatbotScore = evaluateChatbot(tx.chatbot_answers).suspicion_score;
  }

  const priorSenders = Math.max(0, tx.payee_prior_senders_count || 0);
  const sameCluster = Math.max(0, tx.payee_same_cluster_senders_count || 0);

  return {
    amount_to_user_median: amtRatio,
    amount_zscore: amtZ,
    is_new_payee: tx.is_new_payee ? 1 : 0,
    is_odd_hour: odd,
    time_since_last_tx_log: Math.log1p(gapSec),
    tx_count_1h: Math.max(tx.tx_count_1h || 0, tx.tx_velocity_1h || 0),
    tx_count_24h: tx.tx_count_24h || 0,
    unknown_call_active_or_recent: tx.unknown_call_active_or_recent ? 1 : 0,
    unknown_sms_trigger: tx.unknown_sms_trigger ? 1 : 0,
    screen_share_active: tx.screen_share_active ? 1 : 0,
    chatbot_suspicion_score: chatbotScore,
    is_new_device: tx.is_new_device ? 1 : 0,
    location_jump_log: Math.log1p(Math.max(0, tx.location_jump_km || 0)),
    login_to_tx_log: Math.log1p(Math.max(1, tx.login_to_tx_sec || 120)),
    failed_logins_24h: tx.failed_logins_24h || 0,
    recent_sim_change: tx.recent_sim_change ? 1 : 0,
    typing_drift_score: tx.typing_drift_score || 0,
    id_cluster_size: Math.max(1, tx.id_cluster_size || 1),
    shared_phone_accounts: Math.max(1, tx.shared_phone_accounts || 1),
    shared_address_accounts: Math.max(1, tx.shared_address_accounts || 1),
    shared_device_accounts: Math.max(1, tx.shared_device_accounts || 1),
    account_age_days: Math.max(1, tx.account_age_days || 180),
    identity_consistency_score: tx.identity_consistency_score ?? 0.9,
    identity_builder_score: tx.identity_builder_score ?? 0.1,
    payee_prior_senders_count: priorSenders,
    payee_same_cluster_senders_count: sameCluster,
    payee_cluster_concentration: sameCluster / Math.max(1, priorSenders),
  };
}

function fitLogistic(
  X: number[][],
  y: number[],
  featureNames: string[],
  XVal: number[][],
  yVal: number[],
  epochs = 70,
  lr = 0.18,
): TrainedLinearModel {
  const n = X.length;
  const d = featureNames.length;
  const means = new Array(d).fill(0);
  const stds = new Array(d).fill(1);

  for (let j = 0; j < d; j++) {
    let s = 0;
    for (let i = 0; i < n; i++) s += X[i][j];
    means[j] = s / Math.max(1, n);
    let sq = 0;
    for (let i = 0; i < n; i++) {
      const diff = X[i][j] - means[j];
      sq += diff * diff;
    }
    stds[j] = Math.max(1e-4, Math.sqrt(sq / Math.max(1, n)));
  }

  let pos = 0;
  for (let i = 0; i < n; i++) if (y[i] === 1) pos++;
  const posWeight = Math.min(24, Math.max(1, (n - pos) / Math.max(1, pos)));

  const weights = new Array(d).fill(0);
  let bias = 0;
  const l2 = 0.002;

  for (let ep = 0; ep < epochs; ep++) {
    const gradW = new Array(d).fill(0);
    let gradB = 0;
    let totalW = 0;
    for (let i = 0; i < n; i++) {
      let z = bias;
      for (let j = 0; j < d; j++) {
        z += weights[j] * ((X[i][j] - means[j]) / stds[j]);
      }
      const p = sigmoid(z);
      const sampleW = y[i] === 1 ? posWeight : 1;
      const err = (p - y[i]) * sampleW;
      gradB += err;
      totalW += sampleW;
      for (let j = 0; j < d; j++) {
        gradW[j] += err * ((X[i][j] - means[j]) / stds[j]);
      }
    }
    bias -= lr * (gradB / Math.max(1, totalW));
    for (let j = 0; j < d; j++) {
      weights[j] -= lr * (gradW[j] / Math.max(1, totalW) + l2 * weights[j]);
    }
  }

  // Platt scaling on held-out validation split
  const valRawLogits = XVal.map((row) => {
    let z = bias;
    for (let j = 0; j < d; j++) z += weights[j] * ((row[j] - means[j]) / stds[j]);
    return z;
  });

  let plattA = 1.0;
  let plattB = 0.0;
  for (let ep = 0; ep < 90; ep++) {
    let gA = 0;
    let gB = 0;
    for (let i = 0; i < valRawLogits.length; i++) {
      const p = sigmoid(plattA * valRawLogits[i] + plattB);
      const err = p - yVal[i];
      gA += err * valRawLogits[i];
      gB += err;
    }
    plattA -= 0.05 * (gA / Math.max(1, valRawLogits.length));
    plattB -= 0.1 * (gB / Math.max(1, valRawLogits.length));
  }

  const valProbs = valRawLogits.map((z) => sigmoid(plattA * z + plattB));
  let bestT = 0.42;
  let bestF1 = -1;
  for (let k = 0; k <= 24; k++) {
    const t = 0.18 + k * 0.025;
    let tp = 0, fp = 0, fn = 0;
    for (let i = 0; i < valProbs.length; i++) {
      const pred = valProbs[i] >= t ? 1 : 0;
      if (pred === 1 && yVal[i] === 1) tp++;
      else if (pred === 1 && yVal[i] === 0) fp++;
      else if (pred === 0 && yVal[i] === 1) fn++;
    }
    const f1 = (2 * tp) / Math.max(1, 2 * tp + fp + fn);
    if (f1 > bestF1) {
      bestF1 = f1;
      bestT = t;
    }
  }

  return {
    featureNames,
    means,
    stds,
    weights,
    bias,
    plattA,
    plattB,
    threshold: Math.round(bestT * 1000) / 1000,
  };
}

function predictLinear(model: TrainedLinearModel, row: number[]): { raw: number; calibrated: number; contributions: number[] } {
  let z = model.bias;
  const contributions = new Array(model.weights.length).fill(0);
  for (let j = 0; j < model.weights.length; j++) {
    const norm = (row[j] - model.means[j]) / model.stds[j];
    const contrib = model.weights[j] * norm;
    contributions[j] = contrib;
    z += contrib;
  }
  const raw = sigmoid(z);
  const calibrated = sigmoid(model.plattA * z + model.plattB);
  return { raw, calibrated, contributions };
}

function computeMetrics(yTrue: number[], probs: number[], threshold: number): ClassificationMetrics {
  const n = yTrue.length;
  const pairs = probs.map((p, idx) => ({ p, y: yTrue[idx] })).sort((a, b) => b.p - a.p);
  const totalPos = pairs.filter((x) => x.y === 1).length;

  let tpCum = 0;
  let ap = 0;
  let prevRec = 0;
  for (let i = 0; i < pairs.length; i++) {
    if (pairs[i].y === 1) {
      tpCum++;
      const prec = tpCum / (i + 1);
      const rec = tpCum / Math.max(1, totalPos);
      ap += prec * (rec - prevRec);
      prevRec = rec;
    }
  }

  let tp = 0, fp = 0, tn = 0, fn = 0;
  for (let i = 0; i < n; i++) {
    const pred = probs[i] >= threshold ? 1 : 0;
    if (pred === 1 && yTrue[i] === 1) tp++;
    else if (pred === 1 && yTrue[i] === 0) fp++;
    else if (pred === 0 && yTrue[i] === 0) tn++;
    else fn++;
  }

  const precision = tp / Math.max(1, tp + fp);
  const recall = tp / Math.max(1, tp + fn);
  const f1 = (2 * precision * recall) / Math.max(1e-9, precision + recall);
  const fpr = fp / Math.max(1, fp + tn);
  const alertRate = (tp + fp) / Math.max(1, n);

  // 10-bin ECE
  let ece = 0;
  for (let b = 0; b < 10; b++) {
    const lo = b / 10;
    const hi = (b + 1) / 10;
    let cnt = 0, sumY = 0, sumP = 0;
    for (let i = 0; i < n; i++) {
      if (probs[i] >= lo && (b === 9 ? probs[i] <= hi : probs[i] < hi)) {
        cnt++;
        sumY += yTrue[i];
        sumP += probs[i];
      }
    }
    if (cnt > 0) ece += (cnt / Math.max(1, n)) * Math.abs(sumY / cnt - sumP / cnt);
  }

  return {
    pr_auc: Math.round(ap * 10000) / 10000,
    precision: Math.round(precision * 10000) / 10000,
    recall: Math.round(recall * 10000) / 10000,
    f1: Math.round(f1 * 10000) / 10000,
    fpr: Math.round(fpr * 100000) / 100000,
    alert_rate: Math.round(alertRate * 100000) / 100000,
    ece: Math.round(ece * 100000) / 100000,
    confusion_matrix: { tn, fp, fn, tp },
    threshold,
  };
}

export class CLADLiveEngine {
  private appModel!: TrainedLinearModel;
  private atoModel!: TrainedLinearModel;
  private synthModel!: TrainedLinearModel;
  private stackerModel!: TrainedLinearModel;
  private auditPath: string;
  private auditEvents: AuditRecord[] = [];
  private datasetSummary: Record<string, unknown> = {};
  private dailyTrends: Array<{ day: number; date: string; split: string; total: number; APP: number; ATO: number; SYNTHETIC_ID: number }> = [];
  private liveEvaluation: Record<string, unknown> = {};
  private graphClusters: GraphClusterView[] = [];
  private sampleScenarios: Array<{ id: string; title: string; subtitle: string; expected_pattern: string; transaction: TransactionContext }> = [];

  constructor() {
    this.auditPath = path.resolve(process.cwd(), 'CLAD/data/processed/live_audit_log.json');
    this.bootstrap();
  }

  private bootstrap() {
    const csvPath = path.resolve(process.cwd(), 'CLAD/data/synthetic/clad_synthetic_transactions.csv');
    let rows: Array<Record<string, string>> = [];
    if (fs.existsSync(csvPath)) {
      const content = fs.readFileSync(csvPath, 'utf-8').replace(/\r/g, '').trim();
      const lines = content.split('\n');
      const headers = lines[0].split(',').map((h) => h.trim());
      rows = lines.slice(1).map((line) => {
        const vals = line.split(',');
        const rec: Record<string, string> = {};
        for (let i = 0; i < headers.length; i++) rec[headers[i]] = (vals[i] ?? '').trim();
        return rec;
      });
    }

    // Build causal features & identity graph stats from the real generated CSV
    const userPhone = new Map<string, string>();
    const userAddr = new Map<string, string>();
    const userDev = new Map<string, string>();
    const phoneCount = new Map<string, number>();
    const addrCount = new Map<string, number>();
    const devCount = new Map<string, number>();
    const phoneUsers = new Map<string, string[]>();
    const addrUsers = new Map<string, string[]>();

    for (const r of rows) {
      const uid = r.user_id;
      if (!userPhone.has(uid)) {
        userPhone.set(uid, r.phone_hash);
        userAddr.set(uid, r.address_hash);
        userDev.set(uid, r.home_device_hash);
        phoneCount.set(r.phone_hash, (phoneCount.get(r.phone_hash) || 0) + 1);
        addrCount.set(r.address_hash, (addrCount.get(r.address_hash) || 0) + 1);
        devCount.set(r.home_device_hash, (devCount.get(r.home_device_hash) || 0) + 1);
        phoneUsers.set(r.phone_hash, [...(phoneUsers.get(r.phone_hash) || []), uid]);
        addrUsers.set(r.address_hash, [...(addrUsers.get(r.address_hash) || []), uid]);
      }
    }

    // Connected component cluster size via BFS on shared phone/address/device
    const clusterSize = new Map<string, number>();
    const clusterId = new Map<string, number>();
    const visited = new Set<string>();
    let cidCounter = 0;
    for (const uid of userPhone.keys()) {
      if (visited.has(uid)) continue;
      const queue = [uid];
      const members: string[] = [];
      visited.add(uid);
      while (queue.length > 0) {
        const cur = queue.shift()!;
        members.push(cur);
        const neighbors = new Set<string>([
          ...(phoneUsers.get(userPhone.get(cur)!) || []),
          ...(addrUsers.get(userAddr.get(cur)!) || []),
        ]);
        for (const nb of neighbors) {
          if (!visited.has(nb)) {
            visited.add(nb);
            queue.push(nb);
          }
        }
      }
      const cid = cidCounter++;
      for (const m of members) {
        clusterSize.set(m, members.length);
        clusterId.set(m, cid);
      }
    }

    // Build 5 showcase synthetic ring graphs from actual ring accounts in CSV
    const ringClusters = new Map<string, { users: Set<string>; payees: Set<string> }>();
    for (const r of rows) {
      if (r.is_synthetic_account === '1') {
        const addr = r.address_hash;
        if (!ringClusters.has(addr)) ringClusters.set(addr, { users: new Set(), payees: new Set() });
        ringClusters.get(addr)!.users.add(r.user_id);
        if (r.fraud_type === 'SYNTHETIC_ID') ringClusters.get(addr)!.payees.add(r.payee_id);
      }
    }
    this.graphClusters = Array.from(ringClusters.entries())
      .slice(0, 6)
      .map(([addr, info], idx) => {
        const userList = Array.from(info.users);
        const nodes: GraphClusterView['nodes'] = [];
        const edges: GraphClusterView['edges'] = [];
        const seenNodes = new Set<string>();
        const addNode = (id: string, label: string, kind: GraphClusterView['nodes'][0]['kind'], suspicious: boolean) => {
          if (!seenNodes.has(id)) {
            seenNodes.add(id);
            nodes.push({ id, label, kind, suspicious });
          }
        };
        addNode(`addr:${addr}`, addr, 'address', true);
        for (const u of userList) {
          addNode(`u:${u}`, u, 'user', true);
          const ph = userPhone.get(u)!;
          const dv = userDev.get(u)!;
          addNode(`ph:${ph}`, ph, 'phone', (phoneCount.get(ph) || 1) > 1);
          addNode(`dv:${dv}`, dv, 'device', (devCount.get(dv) || 1) > 1);
          edges.push({ source: `u:${u}`, target: `addr:${addr}`, relation: 'registered_address' });
          edges.push({ source: `u:${u}`, target: `ph:${ph}`, relation: 'phone_link' });
          edges.push({ source: `u:${u}`, target: `dv:${dv}`, relation: 'home_device' });
        }
        const mulePayees = Array.from(info.payees).slice(0, 3);
        for (const mp of mulePayees) {
          addNode(`pay:${mp}`, mp, 'payee', true);
          for (const u of userList.slice(0, 4)) {
            edges.push({ source: `u:${u}`, target: `pay:${mp}`, relation: 'bustout_transfer' });
          }
        }
        return {
          cluster_id: addr,
          ring_label: `Ring ${idx + 1} (${userList.length} accounts)`,
          user_ids: userList,
          nodes,
          edges,
        };
      });

    // Causal pass over rows
    const userAmts = new Map<string, number[]>();
    const userLastTs = new Map<string, number>();
    const userRecentTs = new Map<string, number[]>();
    const userPayees = new Map<string, Set<string>>();
    const payeeSenders = new Map<string, Set<string>>();

    const trainXApp: number[][] = [];
    const trainYApp: number[] = [];
    const valXApp: number[][] = [];
    const valYApp: number[] = [];
    const testXApp: number[][] = [];
    const testYApp: number[] = [];

    const trainXAto: number[][] = [];
    const trainYAto: number[] = [];
    const valXAto: number[][] = [];
    const valYAto: number[] = [];
    const testXAto: number[][] = [];
    const testYAto: number[] = [];

    const trainXSynth: number[][] = [];
    const trainYSynth: number[] = [];
    const valXSynth: number[][] = [];
    const valYSynth: number[] = [];
    const testXSynth: number[][] = [];
    const testYSynth: number[] = [];

    const testYAny: number[] = [];
    const valYAny: number[] = [];

    const dayBuckets = new Map<number, { day: number; split: string; total: number; APP: number; ATO: number; SYNTHETIC_ID: number }>();
    const fraudByType: Record<string, number> = { APP: 0, ATO: 0, SYNTHETIC_ID: 0, NONE: 0 };
    const splitCounts: Record<string, number> = { train: 0, val: 0, test: 0 };

    const samplePicker: Record<string, TransactionContext | undefined> = {};

    for (let idx = 0; idx < rows.length; idx++) {
      const r = rows[idx];
      const uid = r.user_id;
      const pid = r.payee_id;
      const amt = parseFloat(r.amount);
      const day = parseInt(r.day_index, 10);
      const hour = parseInt(r.hour_of_day, 10);
      const tsSec = Date.parse(r.timestamp_utc) / 1000;
      const split = r.split;
      const ftype = r.fraud_type;
      const isFraud = parseInt(r.is_fraud, 10);

      fraudByType[ftype] = (fraudByType[ftype] || 0) + 1;
      splitCounts[split] = (splitCounts[split] || 0) + 1;
      if (!dayBuckets.has(day)) {
        dayBuckets.set(day, { day, split, total: 0, APP: 0, ATO: 0, SYNTHETIC_ID: 0 });
      }
      const db = dayBuckets.get(day)!;
      db.total++;
      if (ftype === 'APP') db.APP++;
      else if (ftype === 'ATO') db.ATO++;
      else if (ftype === 'SYNTHETIC_ID') db.SYNTHETIC_ID++;

      const past = userAmts.get(uid) || [];
      let med = Math.max(amt, 1000);
      let mean = med;
      let std = Math.max(med * 0.4, 250);
      if (past.length > 0) {
        const sorted = [...past].sort((a, b) => a - b);
        med = sorted[Math.floor(sorted.length / 2)];
        mean = past.reduce((a, b) => a + b, 0) / past.length;
        const varSum = past.reduce((a, b) => a + (b - mean) * (b - mean), 0);
        std = Math.max(100, Math.sqrt(varSum / past.length));
      }

      const prevTs = userLastTs.get(uid);
      const gapSec = prevTs === undefined ? 86400 : Math.max(1, tsSec - prevTs);
      const recTs = (userRecentTs.get(uid) || []).filter((t) => tsSec - t <= 86400);
      const tx24h = recTs.length;
      const tx1h = recTs.filter((t) => tsSec - t <= 3600).length;
      const newPayee = userPayees.get(uid)?.has(pid) ? 0 : 1;

      const cid = clusterId.get(uid) ?? -1;
      const pSenders = payeeSenders.get(pid) || new Set<string>();
      let sameCluster = 0;
      for (const s of pSenders) {
        if (clusterId.get(s) === cid) sameCluster++;
      }

      const ctx: TransactionContext = {
        transaction_id: r.transaction_id,
        user_id: uid,
        payee_id: pid,
        amount: amt,
        timestamp_utc: r.timestamp_utc,
        day_index: day,
        hour_of_day: hour,
        payment_type: r.payment_type,
        user_tx_count_past: past.length,
        user_median_amount_past: Math.round(med * 100) / 100,
        user_mean_amount_past: Math.round(mean * 100) / 100,
        user_std_amount_past: Math.round(std * 100) / 100,
        time_since_last_tx_sec: gapSec,
        tx_count_1h: tx1h,
        tx_count_24h: tx24h,
        is_new_payee: newPayee,
        unknown_call_active_or_recent: parseInt(r.unknown_call_active_or_recent, 10),
        unknown_sms_trigger: parseInt(r.unknown_sms_trigger, 10),
        screen_share_active: parseInt(r.screen_share_active, 10),
        chatbot_suspicion_score: parseFloat(r.chatbot_suspicion_score),
        is_new_device: parseInt(r.is_new_device, 10),
        location_jump_km: parseFloat(r.location_jump_km),
        login_to_tx_sec: parseFloat(r.login_to_tx_sec),
        failed_logins_24h: parseInt(r.failed_logins_24h, 10),
        recent_sim_change: parseInt(r.recent_sim_change, 10),
        typing_drift_score: parseFloat(r.typing_drift_score),
        tx_velocity_1h: tx1h,
        account_age_days: parseFloat(r.account_age_days),
        id_cluster_size: clusterSize.get(uid) || 1,
        shared_phone_accounts: phoneCount.get(r.phone_hash) || 1,
        shared_address_accounts: addrCount.get(r.address_hash) || 1,
        shared_device_accounts: devCount.get(r.home_device_hash) || 1,
        identity_consistency_score: parseFloat(r.identity_consistency_score),
        identity_builder_score: parseFloat(r.identity_builder_score),
        payee_prior_senders_count: pSenders.size,
        payee_same_cluster_senders_count: sameCluster,
      };

      const fdict = buildFeatureRecord(ctx);
      const appVec = APP_FEATURES.map((k) => fdict[k]);
      const atoVec = ATO_FEATURES.map((k) => fdict[k]);
      const synthVec = SYNTH_FEATURES.map((k) => fdict[k]);

      // Sample every 2nd train row for fast startup training while evaluating ALL test rows
      if (split === 'train') {
        if (isFraud === 1 || idx % 2 === 0) {
          trainXApp.push(appVec);
          trainYApp.push(ftype === 'APP' ? 1 : 0);
          trainXAto.push(atoVec);
          trainYAto.push(ftype === 'ATO' ? 1 : 0);
          trainXSynth.push(synthVec);
          trainYSynth.push(ftype === 'SYNTHETIC_ID' ? 1 : 0);
        }
      } else if (split === 'val') {
        valXApp.push(appVec);
        valYApp.push(ftype === 'APP' ? 1 : 0);
        valXAto.push(atoVec);
        valYAto.push(ftype === 'ATO' ? 1 : 0);
        valXSynth.push(synthVec);
        valYSynth.push(ftype === 'SYNTHETIC_ID' ? 1 : 0);
        valYAny.push(isFraud);
      } else {
        testXApp.push(appVec);
        testYApp.push(ftype === 'APP' ? 1 : 0);
        testXAto.push(atoVec);
        testYAto.push(ftype === 'ATO' ? 1 : 0);
        testXSynth.push(synthVec);
        testYSynth.push(ftype === 'SYNTHETIC_ID' ? 1 : 0);
        testYAny.push(isFraud);

        if (!samplePicker.APP && ftype === 'APP' && ctx.screen_share_active === 1) samplePicker.APP = ctx;
        if (!samplePicker.ATO && ftype === 'ATO' && ctx.is_new_device === 1 && ctx.location_jump_km > 200) samplePicker.ATO = ctx;
        if (!samplePicker.SYNTHETIC_ID && ftype === 'SYNTHETIC_ID' && ctx.payee_same_cluster_senders_count >= 1) samplePicker.SYNTHETIC_ID = ctx;
        if (!samplePicker.TRAVEL && ftype === 'NONE' && ctx.location_jump_km > 250 && ctx.failed_logins_24h === 0) samplePicker.TRAVEL = ctx;
        if (!samplePicker.NORMAL && ftype === 'NONE' && ctx.is_new_payee === 0 && ctx.amount < med * 1.4 && past.length > 10) samplePicker.NORMAL = ctx;
      }

      // Update causal history AFTER extracting features
      past.push(amt);
      userAmts.set(uid, past);
      recTs.push(tsSec);
      userRecentTs.set(uid, recTs);
      userLastTs.set(uid, tsSec);
      if (!userPayees.has(uid)) userPayees.set(uid, new Set());
      userPayees.get(uid)!.add(pid);
      if (!payeeSenders.has(pid)) payeeSenders.set(pid, new Set());
      payeeSenders.get(pid)!.add(uid);
    }

    this.appModel = fitLogistic(trainXApp, trainYApp, APP_FEATURES, valXApp, valYApp);
    this.atoModel = fitLogistic(trainXAto, trainYAto, ATO_FEATURES, valXAto, valYAto);
    this.synthModel = fitLogistic(trainXSynth, trainYSynth, SYNTH_FEATURES, valXSynth, valYSynth);

    const valPApp = valXApp.map((r) => predictLinear(this.appModel, r).calibrated);
    const valPAto = valXAto.map((r) => predictLinear(this.atoModel, r).calibrated);
    const valPSynth = valXSynth.map((r) => predictLinear(this.synthModel, r).calibrated);
    const valStackX = valPApp.map((p, i) => [p, valPAto[i], valPSynth[i]]);
    this.stackerModel = fitLogistic(valStackX, valYAny, ['APP', 'ATO', 'SYNTHETIC_ID'], valStackX, valYAny, 80, 0.2);

    // Measure live test split metrics
    const testPApp = testXApp.map((r) => predictLinear(this.appModel, r).calibrated);
    const testPAto = testXAto.map((r) => predictLinear(this.atoModel, r).calibrated);
    const testPSynth = testXSynth.map((r) => predictLinear(this.synthModel, r).calibrated);
    const testStackX = testPApp.map((p, i) => [p, testPAto[i], testPSynth[i]]);
    const testPUnified = testStackX.map((r) => predictLinear(this.stackerModel, r).calibrated);
    const testPRule = testStackX.map((r) => Math.min(1, Math.max(0.36 * r[0] + 0.34 * r[1] + 0.30 * r[2], 0.75 * Math.max(r[0], r[1], r[2]))));
    const testNoApp = testStackX.map((r) => 0.53 * r[1] + 0.47 * r[2]);
    const testNoAto = testStackX.map((r) => 0.55 * r[0] + 0.45 * r[2]);
    const testNoSynth = testStackX.map((r) => 0.52 * r[0] + 0.48 * r[1]);

    this.datasetSummary = {
      source_file: 'CLAD/data/synthetic/clad_synthetic_transactions.csv',
      seed: 42,
      total_transactions: rows.length,
      total_users: userPhone.size,
      synthetic_accounts: Array.from(new Set(rows.filter((r) => r.is_synthetic_account === '1').map((r) => r.user_id))).length,
      total_fraud: rows.length - (fraudByType.NONE || 0),
      fraud_rate: Math.round(((rows.length - (fraudByType.NONE || 0)) / Math.max(1, rows.length)) * 100000) / 100000,
      fraud_by_type: fraudByType,
      split_counts: splitCounts,
    };

    const startMs = Date.UTC(2026, 5, 1);
    this.dailyTrends = Array.from(dayBuckets.values())
      .sort((a, b) => a.day - b.day)
      .map((d) => ({
        ...d,
        date: new Date(startMs + d.day * 86400000).toISOString().slice(0, 10),
      }));

    this.liveEvaluation = {
      test_rows: testYAny.length,
      test_fraud_rate: Math.round((testYAny.filter((x) => x === 1).length / Math.max(1, testYAny.length)) * 100000) / 100000,
      modules: {
        APP_on_APP: computeMetrics(testYApp, testPApp, this.appModel.threshold),
        ATO_on_ATO: computeMetrics(testYAto, testPAto, this.atoModel.threshold),
        SYNTHETIC_ID_on_SYNTHETIC_ID: computeMetrics(testYSynth, testPSynth, this.synthModel.threshold),
        APP_on_ALL: computeMetrics(testYAny, testPApp, this.appModel.threshold),
        ATO_on_ALL: computeMetrics(testYAny, testPAto, this.atoModel.threshold),
        SYNTHETIC_ID_on_ALL: computeMetrics(testYAny, testPSynth, this.synthModel.threshold),
      },
      unified: {
        logistic_stacker: computeMetrics(testYAny, testPUnified, this.stackerModel.threshold),
        rule_fallback: computeMetrics(testYAny, testPRule, 0.45),
        stacker_weights: {
          APP: Math.round(this.stackerModel.weights[0] * 1000) / 1000,
          ATO: Math.round(this.stackerModel.weights[1] * 1000) / 1000,
          SYNTHETIC_ID: Math.round(this.stackerModel.weights[2] * 1000) / 1000,
        },
      },
      ablations: {
        full_unified_stacker: computeMetrics(testYAny, testPUnified, this.stackerModel.threshold),
        without_app: computeMetrics(testYAny, testNoApp, 0.45),
        without_ato: computeMetrics(testYAny, testNoAto, 0.45),
        without_synthetic_id: computeMetrics(testYAny, testNoSynth, 0.45),
      },
      historical_readme_baseline: {
        note: 'Preserved historical Phase 1.5 transaction-layer 3-seed mean test PR-AUC (test fraud rate 2.8%) from attached README; not directly merged with newly rebuilt calibrated modules.',
        rows: [
          { model: 'A — XGBoost, history only', overall: 0.887, app: 0.630, ato: 0.859, synthetic_id: 0.881 },
          { model: 'B — XGBoost + account scores', overall: 0.891, app: 0.619, ato: 0.864, synthetic_id: 0.943 },
          { model: 'C — XGBoost + identity/payee graph', overall: 0.896, app: 0.624, ato: 0.866, synthetic_id: 0.990 },
          { model: 'D — LSTM, sequence only', overall: 0.904, app: 0.641, ato: 0.896, synthetic_id: 0.946 },
          { model: 'E — LSTM, sequence + all static features', overall: 0.900, app: 0.620, ato: 0.879, synthetic_id: 0.989 },
        ],
      },
    };

    this.sampleScenarios = [
      {
        id: 'app_scam',
        title: 'APP Social-Engineering Scam',
        subtitle: 'Genuine user pressured on an unknown call with active screen sharing',
        expected_pattern: 'APP Scam',
        transaction: samplePicker.APP || {
          transaction_id: 'tx_demo_app_01',
          user_id: 'usr_0142',
          payee_id: 'pay_scam_0088',
          amount: 18400,
          hour_of_day: 23,
          payment_type: 'BANK_TRANSFER',
          user_tx_count_past: 24,
          user_median_amount_past: 1650,
          user_mean_amount_past: 1900,
          user_std_amount_past: 700,
          time_since_last_tx_sec: 14200,
          tx_count_1h: 0,
          tx_count_24h: 2,
          is_new_payee: 1,
          unknown_call_active_or_recent: 1,
          unknown_sms_trigger: 1,
          screen_share_active: 1,
          chatbot_suspicion_score: 0.0,
          is_new_device: 0,
          location_jump_km: 2.1,
          login_to_tx_sec: 110,
          failed_logins_24h: 0,
          recent_sim_change: 0,
          typing_drift_score: 0.11,
          tx_velocity_1h: 0,
          account_age_days: 380,
          id_cluster_size: 1,
          shared_phone_accounts: 1,
          shared_address_accounts: 1,
          shared_device_accounts: 1,
          identity_consistency_score: 0.94,
          identity_builder_score: 0.08,
          payee_prior_senders_count: 1,
          payee_same_cluster_senders_count: 0,
        },
      },
      {
        id: 'ato_burst',
        title: 'Account Takeover Burst',
        subtitle: 'New device + 940 km location jump + typing drift + 14s login-to-pay',
        expected_pattern: 'ATO Takeover',
        transaction: samplePicker.ATO || {
          transaction_id: 'tx_demo_ato_01',
          user_id: 'usr_0319',
          payee_id: 'pay_ato_0041',
          amount: 12900,
          hour_of_day: 2,
          payment_type: 'P2P',
          user_tx_count_past: 31,
          user_median_amount_past: 1450,
          user_mean_amount_past: 1700,
          user_std_amount_past: 550,
          time_since_last_tx_sec: 190,
          tx_count_1h: 3,
          tx_count_24h: 4,
          is_new_payee: 1,
          unknown_call_active_or_recent: 0,
          unknown_sms_trigger: 0,
          screen_share_active: 0,
          chatbot_suspicion_score: 0,
          is_new_device: 1,
          location_jump_km: 940,
          login_to_tx_sec: 14,
          failed_logins_24h: 4,
          recent_sim_change: 1,
          typing_drift_score: 0.84,
          tx_velocity_1h: 3,
          account_age_days: 410,
          id_cluster_size: 1,
          shared_phone_accounts: 1,
          shared_address_accounts: 1,
          shared_device_accounts: 1,
          identity_consistency_score: 0.93,
          identity_builder_score: 0.09,
          payee_prior_senders_count: 0,
          payee_same_cluster_senders_count: 0,
        },
      },
      {
        id: 'synth_ring',
        title: 'Synthetic Identity Bust-Out',
        subtitle: '5-account shared identity ring cashing out to a ring mule payee',
        expected_pattern: 'Synthetic ID',
        transaction: samplePicker.SYNTHETIC_ID || {
          transaction_id: 'tx_demo_synth_01',
          user_id: 'usr_1545',
          payee_id: 'pay_mule_09_0',
          amount: 8800,
          hour_of_day: 15,
          payment_type: 'BANK_TRANSFER',
          user_tx_count_past: 18,
          user_median_amount_past: 1100,
          user_mean_amount_past: 1250,
          user_std_amount_past: 420,
          time_since_last_tx_sec: 1800,
          tx_count_1h: 1,
          tx_count_24h: 4,
          is_new_payee: 1,
          unknown_call_active_or_recent: 0,
          unknown_sms_trigger: 0,
          screen_share_active: 0,
          chatbot_suspicion_score: 0,
          is_new_device: 0,
          location_jump_km: 8,
          login_to_tx_sec: 55,
          failed_logins_24h: 0,
          recent_sim_change: 0,
          typing_drift_score: 0.18,
          tx_velocity_1h: 1,
          account_age_days: 42,
          id_cluster_size: 5,
          shared_phone_accounts: 3,
          shared_address_accounts: 5,
          shared_device_accounts: 3,
          identity_consistency_score: 0.41,
          identity_builder_score: 0.86,
          payee_prior_senders_count: 3,
          payee_same_cluster_senders_count: 3,
        },
      },
      {
        id: 'travel_hard_neg',
        title: 'Travelling Legitimate User',
        subtitle: 'Hard negative: 520 km travel jump, zero failed logins, regular payee',
        expected_pattern: 'Legitimate Hard Negative',
        transaction: samplePicker.TRAVEL || {
          transaction_id: 'tx_demo_travel_01',
          user_id: 'usr_0512',
          payee_id: 'pay_gen_0045',
          amount: 1850,
          hour_of_day: 16,
          payment_type: 'MERCHANT',
          user_tx_count_past: 29,
          user_median_amount_past: 1600,
          user_mean_amount_past: 1720,
          user_std_amount_past: 640,
          time_since_last_tx_sec: 48000,
          tx_count_1h: 0,
          tx_count_24h: 1,
          is_new_payee: 0,
          unknown_call_active_or_recent: 0,
          unknown_sms_trigger: 0,
          screen_share_active: 0,
          chatbot_suspicion_score: 0,
          is_new_device: 0,
          location_jump_km: 520,
          login_to_tx_sec: 165,
          failed_logins_24h: 0,
          recent_sim_change: 0,
          typing_drift_score: 0.08,
          tx_velocity_1h: 0,
          account_age_days: 420,
          id_cluster_size: 1,
          shared_phone_accounts: 1,
          shared_address_accounts: 1,
          shared_device_accounts: 1,
          identity_consistency_score: 0.96,
          identity_builder_score: 0.06,
          payee_prior_senders_count: 4,
          payee_same_cluster_senders_count: 0,
        },
      },
      {
        id: 'normal_payment',
        title: 'Routine Bill / Merchant Payment',
        subtitle: 'Known payee, typical amount, established device and normal session',
        expected_pattern: 'Normal Legitimate',
        transaction: samplePicker.NORMAL || {
          transaction_id: 'tx_demo_norm_01',
          user_id: 'usr_0088',
          payee_id: 'pay_gen_0012',
          amount: 950,
          hour_of_day: 13,
          payment_type: 'BILL_PAY',
          user_tx_count_past: 34,
          user_median_amount_past: 1100,
          user_mean_amount_past: 1220,
          user_std_amount_past: 410,
          time_since_last_tx_sec: 95000,
          tx_count_1h: 0,
          tx_count_24h: 1,
          is_new_payee: 0,
          unknown_call_active_or_recent: 0,
          unknown_sms_trigger: 0,
          screen_share_active: 0,
          chatbot_suspicion_score: 0,
          is_new_device: 0,
          location_jump_km: 1.5,
          login_to_tx_sec: 140,
          failed_logins_24h: 0,
          recent_sim_change: 0,
          typing_drift_score: 0.06,
          tx_velocity_1h: 0,
          account_age_days: 510,
          id_cluster_size: 1,
          shared_phone_accounts: 1,
          shared_address_accounts: 1,
          shared_device_accounts: 1,
          identity_consistency_score: 0.95,
          identity_builder_score: 0.07,
          payee_prior_senders_count: 8,
          payee_same_cluster_senders_count: 0,
        },
      },
    ];

    this.loadOrSeedAudit();
  }

  private loadOrSeedAudit() {
    try {
      fs.mkdirSync(path.dirname(this.auditPath), { recursive: true });
      if (fs.existsSync(this.auditPath)) {
        const raw = fs.readFileSync(this.auditPath, 'utf-8');
        this.auditEvents = JSON.parse(raw);
        return;
      }
    } catch {
      this.auditEvents = [];
    }

    // Score the 5 preset test-split scenarios cleanly into initial audit trail if none saved yet
    for (const sc of this.sampleScenarios) {
      const txClone = { ...sc.transaction };
      if (sc.id === 'app_scam') txClone.chatbot_suspicion_score = 0.78;
      const out = this.scoreAll(txClone, []);
      if (out.decision === 'WARN') {
        this.recordOverride(
          out.prediction_id,
          sc.id === 'app_scam' || sc.id === 'ato_burst' ? 'CANCELLED' : 'CONFIRMED',
          sc.id === 'app_scam' ? 'User cancelled after consent verification prompt' : undefined,
        );
      }
    }
  }

  private persistAudit() {
    try {
      fs.mkdirSync(path.dirname(this.auditPath), { recursive: true });
      fs.writeFileSync(this.auditPath, JSON.stringify(this.auditEvents.slice(0, 250), null, 2));
    } catch {
      // ignore disk write errors in read-only environments
    }
  }

  public scoreSingle(module: ModuleName, tx: TransactionContext): ModuleOutput {
    const t0 = performance.now();
    const fdict = buildFeatureRecord(tx);

    const runLinearModule = (
      mod: ModuleName,
      model: TrainedLinearModel,
      featureNames: string[],
      version: string,
      defaultOk: string,
      defaultWarn: string,
    ): ModuleOutput => {
      const vec = featureNames.map((k) => fdict[k]);
      const { raw, calibrated, contributions } = predictLinear(model, vec);
      const contribs: FeatureContribution[] = featureNames
        .map((name, idx) => ({
          feature: name,
          label: FEATURE_LABELS[name] || name.replace(/_/g, ' '),
          value: Math.round(vec[idx] * 1000) / 1000,
          impact: Math.round(contributions[idx] * 1000) / 1000,
          direction: (contributions[idx] >= 0 ? 'risk_increasing' : 'risk_reducing') as
            | 'risk_increasing'
            | 'risk_reducing',
        }))
        .sort((a, b) => Math.abs(b.impact) - Math.abs(a.impact))
        .slice(0, 4);

      const flag = calibrated >= model.threshold;
      const posReasons = contribs.filter((c) => c.impact > 0.15).map((c) => c.label.toLowerCase());
      let reason = flag ? (posReasons.slice(0, 3).join(' + ') || defaultWarn) : defaultOk;

      if (mod === 'SYNTHETIC_ID' && flag && tx.id_cluster_size >= 3) {
        const gParts = [`${tx.id_cluster_size}-account shared identity cluster`];
        if (tx.payee_same_cluster_senders_count >= 1) {
          gParts.push(`payee funded by ${tx.payee_same_cluster_senders_count} same-cluster accounts`);
        }
        reason = gParts.join(' + ');
      }

      return {
        module: mod,
        status: 'ok',
        score: Math.round(raw * 10000) / 10000,
        calibrated_probability: Math.round(calibrated * 10000) / 10000,
        risk_band: scoreToRiskBand(calibrated),
        flag,
        reason,
        contributing_features: contribs,
        latency_ms: Math.round((performance.now() - t0) * 100) / 100,
        model_version: version,
      };
    };

    if (module === 'APP') {
      return runLinearModule(
        'APP',
        this.appModel,
        APP_FEATURES,
        'app-cal-v2.0',
        'No social-engineering or coercion signals detected',
        'Elevated APP scam risk',
      );
    }
    if (module === 'ATO') {
      return runLinearModule(
        'ATO',
        this.atoModel,
        ATO_FEATURES,
        'ato-seq-cal-v2.0',
        'Session device, location, and velocity match normal behaviour',
        'Anomalous session takeover behaviour',
      );
    }
    return runLinearModule(
      'SYNTHETIC_ID',
      this.synthModel,
      SYNTH_FEATURES,
      'synth-graph-cal-v2.0',
      'Identity and payee graphs show isolated, consistent profile',
      'Coordinated synthetic identity cluster and mule-payee risk',
    );
  }

  public scoreAll(
    tx: TransactionContext,
    simulateFailedModules: ModuleName[] = [],
  ): DecisionGateOutput {
    const failedSet = new Set(simulateFailedModules);
    const modules = {} as Record<ModuleName, ModuleOutput>;
    const failedModules: ModuleName[] = [];
    const healthyProbs: Partial<Record<ModuleName, number>> = {};
    const reasons: string[] = [];

    for (const mod of ['APP', 'ATO', 'SYNTHETIC_ID'] as ModuleName[]) {
      if (failedSet.has(mod)) {
        modules[mod] = {
          module: mod,
          status: 'unavailable',
          score: null,
          calibrated_probability: null,
          risk_band: 'unknown',
          flag: false,
          reason: `${mod} module simulated offline for fault-isolation testing`,
          contributing_features: [],
          latency_ms: 0,
          model_version: 'unavailable',
          error_detail: 'Simulated module failure',
        };
        failedModules.push(mod);
        reasons.push(`[${mod} UNAVAILABLE] ${modules[mod].reason}`);
      } else {
        const res = this.scoreSingle(mod, tx);
        modules[mod] = res;
        const p = res.calibrated_probability ?? res.score ?? 0;
        healthyProbs[mod] = p;
        if (res.flag || p >= 0.30) {
          reasons.push(`[${mod}] ${res.reason}`);
        }
      }
    }

    const predictionId = `pred_${crypto.randomBytes(5).toString('hex')}`;
    const healthyKeys = Object.keys(healthyProbs) as ModuleName[];

    let decision: FinalDecision;
    let gateMode: string;
    let unifiedRiskScore: number;

    if (healthyKeys.length === 0) {
      decision = 'WARN';
      gateMode = 'rule_fallback_all_modules_failed';
      unifiedRiskScore = 1.0;
    } else if (failedModules.length === 0) {
      const vec = [healthyProbs.APP!, healthyProbs.ATO!, healthyProbs.SYNTHETIC_ID!];
      unifiedRiskScore = predictLinear(this.stackerModel, vec).calibrated;
      const anyHighFlag = (['APP', 'ATO', 'SYNTHETIC_ID'] as ModuleName[]).some(
        (m) => modules[m].flag && (healthyProbs[m] || 0) >= 0.65,
      );
      decision = unifiedRiskScore >= this.stackerModel.threshold || anyHighFlag ? 'WARN' : 'ALLOW';
      gateMode = 'logistic_stacker';
    } else {
      const ruleW: Record<ModuleName, number> = { APP: 0.36, ATO: 0.34, SYNTHETIC_ID: 0.30 };
      const wSum = healthyKeys.reduce((acc, m) => acc + ruleW[m], 0);
      const weighted = healthyKeys.reduce((acc, m) => acc + ruleW[m] * healthyProbs[m]!, 0) / Math.max(1e-6, wSum);
      const maxP = Math.max(...healthyKeys.map((m) => healthyProbs[m]!));
      const anyFlag = healthyKeys.some((m) => modules[m].flag);
      const penalty = 0.08 * failedModules.length;
      unifiedRiskScore = Math.min(1, Math.max(weighted, 0.75 * maxP) + penalty);
      decision = anyFlag || unifiedRiskScore >= 0.45 || failedModules.length >= 2 ? 'WARN' : 'ALLOW';
      gateMode = 'rule_fallback';
    }

    if (reasons.length === 0) {
      reasons.push('All active layers report normal transaction, session, and identity graph patterns.');
    }

    const now = new Date().toISOString();
    const gateOutput: DecisionGateOutput = {
      prediction_id: predictionId,
      transaction_id: tx.transaction_id,
      decision,
      gate_mode: gateMode,
      unified_risk_score: Math.round(unifiedRiskScore * 10000) / 10000,
      risk_band: scoreToRiskBand(unifiedRiskScore),
      reasons,
      modules,
      failed_modules: failedModules,
      user_action_required: decision === 'WARN',
      timestamp_utc: now,
    };

    this.auditEvents.unshift({
      prediction_id: predictionId,
      transaction_id: tx.transaction_id,
      user_id: tx.user_id,
      payee_id: tx.payee_id,
      amount: tx.amount,
      payment_type: tx.payment_type || 'P2P',
      decision,
      gate_mode: gateMode,
      unified_risk_score: gateOutput.unified_risk_score,
      risk_band: gateOutput.risk_band,
      failed_modules: failedModules,
      reasons,
      modules,
      user_override: 'PENDING',
      created_at: now,
      updated_at: now,
    });
    this.persistAudit();
    return gateOutput;
  }

  public recordOverride(predictionId: string, action: UserOverrideAction, notes?: string): AuditRecord | null {
    const found = this.auditEvents.find((e) => e.prediction_id === predictionId);
    if (!found) return null;
    found.user_override = action;
    found.override_notes = notes;
    found.updated_at = new Date().toISOString();
    this.persistAudit();
    return found;
  }

  public getAuditEvents(limit = 100) {
    return this.auditEvents.slice(0, limit);
  }

  public getDashboardData() {
    return {
      dataset_summary: this.datasetSummary,
      daily_trends: this.dailyTrends,
      evaluation: this.liveEvaluation,
      graph_clusters: this.graphClusters,
      audit_summary: {
        total_scored: this.auditEvents.length,
        warn_count: this.auditEvents.filter((e) => e.decision === 'WARN').length,
        allow_count: this.auditEvents.filter((e) => e.decision === 'ALLOW').length,
        cancelled_count: this.auditEvents.filter((e) => e.user_override === 'CANCELLED').length,
        confirmed_count: this.auditEvents.filter((e) => e.user_override === 'CONFIRMED').length,
      },
    };
  }

  public getScenarios() {
    return this.sampleScenarios;
  }
}
