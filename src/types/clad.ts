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

export interface ScenarioPreset {
  id: string;
  title: string;
  subtitle: string;
  expected_pattern: string;
  transaction: TransactionContext;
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

export interface DashboardPayload {
  dataset_summary: {
    source_file: string;
    seed: number;
    total_transactions: number;
    total_users: number;
    synthetic_accounts: number;
    total_fraud: number;
    fraud_rate: number;
    fraud_by_type: Record<string, number>;
    split_counts: Record<string, number>;
  };
  daily_trends: Array<{
    day: number;
    date: string;
    split: string;
    total: number;
    APP: number;
    ATO: number;
    SYNTHETIC_ID: number;
  }>;
  evaluation: {
    test_rows: number;
    test_fraud_rate: number;
    modules: Record<string, ClassificationMetrics>;
    unified: {
      logistic_stacker: ClassificationMetrics;
      rule_fallback: ClassificationMetrics;
      stacker_weights: Record<string, number>;
    };
    ablations: Record<string, ClassificationMetrics>;
    historical_readme_baseline: {
      note: string;
      rows: Array<{ model: string; overall: number; app: number; ato: number; synthetic_id: number }>;
    };
  };
  graph_clusters: GraphClusterView[];
  audit_summary: {
    total_scored: number;
    warn_count: number;
    allow_count: number;
    cancelled_count: number;
    confirmed_count: number;
  };
}
