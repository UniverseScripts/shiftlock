// Types for the JSON contract between the CLI and the web app (CLI `watch --json` and the /api/py/* endpoints).

export type Provider = "openai" | "anthropic" | "google" | "unknown";
export type Role = "baseline" | "candidate";
export type Outcome = "complete" | "truncated" | "refused" | "error";
export type DecisionValue = "go" | "conditional" | "no-go" | "inconclusive";

export interface Hit {
  path: string;
  line: number;
  model: string;
  provider: Provider;
  text: string;
}

export interface Alert {
  model: string;
  provider: Provider;
  shutdown_date: string;
  days_left: number;
  replacement: string | null;
  source: string;
  checked: string;
  locations: string[];
}

export interface Verdict {
  decision: DecisionValue;
  reasons: string[];
  usable_cases: number;
  total_cases: number;
  regressions: string[];
  advisory_regressions: string[];
  baseline_pass_rate: number | null;
  candidate_pass_rate: number | null;
  error_rate: number;
  cost_change: number | null;
  latency_change: number | null;
  rule_version: string;
}

export interface RoleStats {
  model: string;
  calls: number;
  complete: number;
  errors: number;
  rejected: number;
  latency_ms_p50: number | null;
  latency_ms_p95: number | null;
  latency_ms_mean: number | null;
  input_tokens: number;
  output_tokens: number;
  cost_usd: number | null;
}

export interface Call {
  case_id: string;
  sample: number;
  role: Role;
  model: string;
  outcome: Outcome;
  status_code: number | null;
  latency_ms: number;
  input_tokens: number | null;
  output_tokens: number | null;
  cost_usd: number | null;
  error: string | null;
}

export interface FailedCheck {
  case_id: string;
  role: Role;
  check: string;
  blocking: boolean;
  detail: string;
}

export interface Telemetry {
  by_role: { baseline: RoleStats; candidate: RoleStats };
  calls: Call[];
  failed_checks: FailedCheck[];
}

export interface ModelTarget {
  provider: Provider;
  model: string;
}

export interface RunSummary {
  run_id: string;
  created_at: string;
  report: string;
  baseline: ModelTarget;
  candidate: ModelTarget;
  cases: number;
  cost_cap_reached: boolean;
  verdict: Verdict;
  telemetry: Telemetry;
}

export interface ScanResult {
  root?: string;
  files_scanned: number;
  hits: Hit[];
}

export interface WatchReport {
  /** Set only on the stand-in file; the UI shows a red banner while it is true. */
  placeholder?: boolean;
  shiftlock_version: string;
  generated_at: string;
  today: string;
  days: number;
  scan: ScanResult;
  alerts: Alert[];
  runs: RunSummary[];
}

export interface Health {
  ok: boolean;
  live: boolean;
  version: string;
}

export interface WatchResponse {
  today: string;
  days: number;
  scan: ScanResult;
  alerts: Alert[];
}

export interface RunResponse {
  run: RunSummary;
  cached: boolean;
  cached_at: string | null;
}

export interface ApiError {
  error: string;
  retry_after_s?: number;
}

export interface DemoFile {
  path: string;
  content: string;
}
