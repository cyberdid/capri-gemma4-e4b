#!/usr/bin/env bash
# A/B evaluation runner comparing capri-gemma4-e4b:<tag> vs b12-bolt-e4b:q4km
# against B-12's existing Great Eval and Comprehensive Eval harnesses.
#
# B-12 is strictly read-only; all artifacts, logs, and comparison tables are
# written under ./eval_runs/<run_name>/.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FINETUNE_REPO="$(cd "$SCRIPT_DIR/.." && pwd)"
B12_REPO="${B12_REPO:-$HOME/Projects/B-12}"
OUT_ROOT="$FINETUNE_REPO/eval_runs"

TAG="q4km"
RUN_NAME=""
SUITE="both" # great | comprehensive | both
CANDIDATE_MODEL=""
CANDIDATE_PROFILE=""
CANDIDATE_TOKENIZER=""
BASELINE_MODEL="b12-bolt-e4b:q4km"
BASELINE_PROFILE=""
BASELINE_TOKENIZER=""
REPEATS="1"
NUM_CTX="8192"
CATEGORIES=""
SCENARIOS=""
COMPARE_ONLY=""
NO_SANDBOX="0"
DRY_RUN="0"

usage() {
  cat <<'EOF'
Usage: scripts/run_ab_eval.sh [OPTIONS]

Compare capri-gemma4-e4b:<tag> (candidate) vs b12-bolt-e4b:q4km (baseline)
using B-12's unmodified evaluation harnesses (read-only against B-12).

Options:
  --tag TAG                     Candidate Ollama tag (default: q4km)
  --run-name NAME               Output directory under eval_runs/ (default: ab-<tag>-<timestamp>)
  --suite great|comprehensive|both
                                Which B-12 eval suite(s) to run (default: both)
  --candidate-model NAME        Candidate Ollama model (default: capri-gemma4-e4b:<tag>)
  --candidate-profile PATH      Candidate B-12 profile JSON (default: deploy/capri-gemma4-e4b-<tag>.json)
  --candidate-tokenizer PATH    Candidate tokenizer directory
  --baseline-model NAME         Baseline Ollama model (default: b12-bolt-e4b:q4km)
  --baseline-profile PATH       Baseline B-12 profile JSON (default: <B12>/profiles/bolt-e4b-ollama-0.33.3.json)
  --baseline-tokenizer PATH     Baseline tokenizer directory
  --b12-repo PATH               Path to read-only B-12 checkout (default: $HOME/Projects/B-12)
  --out-root PATH               Root directory for eval outputs (default: <repo>/eval_runs)
  --repeats N                   Great Eval repeats per case (default: 1)
  --num-ctx N                   Context window size (default: 8192)
  --categories CSV              Optional Great Eval category filter (e.g. ua,tools,memory)
  --scenarios CSV               Optional Comprehensive Eval scenario ID filter (e.g. CM-01,MEM-07)
  --compare-only DIR            Skip running models; render comparison table for an existing run dir
  --no-sandbox                  Run Comprehensive Eval without bwrap sandbox
  --dry-run                     Validate paths and print planned commands without executing models
  -h, --help                    Show this help message
EOF
}

die() {
  echo "run_ab_eval: $*" >&2
  exit 1
}

while [ $# -gt 0 ]; do
  case "$1" in
    --tag) TAG="$2"; shift 2 ;;
    --run-name) RUN_NAME="$2"; shift 2 ;;
    --suite) SUITE="$2"; shift 2 ;;
    --candidate-model) CANDIDATE_MODEL="$2"; shift 2 ;;
    --candidate-profile) CANDIDATE_PROFILE="$2"; shift 2 ;;
    --candidate-tokenizer) CANDIDATE_TOKENIZER="$2"; shift 2 ;;
    --baseline-model) BASELINE_MODEL="$2"; shift 2 ;;
    --baseline-profile) BASELINE_PROFILE="$2"; shift 2 ;;
    --baseline-tokenizer) BASELINE_TOKENIZER="$2"; shift 2 ;;
    --b12-repo) B12_REPO="$2"; shift 2 ;;
    --out-root) OUT_ROOT="$2"; shift 2 ;;
    --repeats) REPEATS="$2"; shift 2 ;;
    --num-ctx) NUM_CTX="$2"; shift 2 ;;
    --categories) CATEGORIES="$2"; shift 2 ;;
    --scenarios) SCENARIOS="$2"; shift 2 ;;
    --compare-only) COMPARE_ONLY="$2"; shift 2 ;;
    --no-sandbox) NO_SANDBOX="1"; shift ;;
    --dry-run) DRY_RUN="1"; shift ;;
    -h|--help) usage; exit 0 ;;
    *) die "unknown argument: $1" ;;
  esac
done

case "$SUITE" in
  great|comprehensive|both) ;;
  *) die "invalid --suite '$SUITE' (expected: great, comprehensive, or both)" ;;
esac

if [ -z "$CANDIDATE_MODEL" ]; then
  CANDIDATE_MODEL="capri-gemma4-e4b:${TAG}"
fi
if [ -z "$CANDIDATE_PROFILE" ]; then
  CANDIDATE_PROFILE="$FINETUNE_REPO/deploy/capri-gemma4-e4b-${TAG}.json"
fi
if [ -z "$CANDIDATE_TOKENIZER" ]; then
  CANDIDATE_TOKENIZER="$HOME/.local/share/b12/tokenizers/capri-gemma4-e4b-${TAG}"
fi
if [ -z "$BASELINE_PROFILE" ]; then
  BASELINE_PROFILE="$B12_REPO/profiles/bolt-e4b-ollama-0.33.3.json"
fi
if [ -z "$BASELINE_TOKENIZER" ]; then
  if [ -d "$HOME/Downloads/B-12-runtime/tokenizer" ]; then
    BASELINE_TOKENIZER="$HOME/Downloads/B-12-runtime/tokenizer"
  else
    BASELINE_TOKENIZER="$HOME/.local/share/b12/tokenizers/bolt-e4b"
  fi
fi

B12_PYTHON="$B12_REPO/.venv/bin/python"
if [ ! -x "$B12_PYTHON" ]; then
  B12_PYTHON="$(command -v python3 || true)"
fi
[ -n "$B12_PYTHON" ] || die "Python interpreter not found"

render_comparison() {
  local run_dir="$1"
  PYTHONPATH="$B12_REPO${PYTHONPATH:+:$PYTHONPATH}" "$B12_PYTHON" - "$run_dir" "$BASELINE_MODEL" "$CANDIDATE_MODEL" <<'PY'
import json
import math
import statistics
import sys
from pathlib import Path

run_dir = Path(sys.argv[1]).resolve()
baseline_label = sys.argv[2]
candidate_label = sys.argv[3]

try:
    from evals.capri_comprehensive.statistical_analysis.metrics import wilson_score_interval
except Exception:
    def wilson_score_interval(successes: int, total: int, confidence: float = 0.95):
        if total <= 0:
            return 0.0, 0.0
        z = 1.959963984540054
        p = successes / total
        denom = 1.0 + (z * z) / total
        center = (p + (z * z) / (2.0 * total)) / denom
        margin = (z * math.sqrt((p * (1.0 - p) / total) + (z * z) / (4.0 * total * total))) / denom
        return round(max(0.0, center - margin), 6), round(min(1.0, center + margin), 6)

CHANNEL_MARKERS = ("<|channel>", "<channel|>", "<|thought>", "<think>", "</think>")


def percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    idx = (pct / 100.0) * (len(ordered) - 1)
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return ordered[lo]
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (idx - lo)


def load_great_metrics(arm_dir: Path) -> dict | None:
    results_path = arm_dir / "great" / "results.jsonl"
    if not results_path.is_file():
        return None
    rows = [json.loads(line) for line in results_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        return None
    total = len(rows)
    passed = sum(1 for r in rows if r.get("passed"))
    ci_low, ci_high = wilson_score_interval(passed, total, 0.95)
    ttfts_s: list[float] = []
    proto_errors: list[str] = []
    for r in rows:
        for t in r.get("turns", []):
            metrics = t.get("model_metrics") or []
            if metrics and metrics[0].get("ttft_s") is not None:
                ttfts_s.append(float(metrics[0]["ttft_s"]))
            if t.get("error_code") and t.get("state") == "failed":
                proto_errors.append(str(t["error_code"]))
            content = str(t.get("content") or "")
            if any(m in content for m in CHANNEL_MARKERS):
                proto_errors.append("channel_leak")
    return {
        "suite": "great",
        "passed": passed,
        "total": total,
        "pass_rate": passed / total,
        "wilson_95_low": ci_low,
        "wilson_95_high": ci_high,
        "ttft_p50_s": percentile(ttfts_s, 50.0),
        "ttft_p95_s": percentile(ttfts_s, 95.0),
        "protocol_error_count": len(proto_errors),
        "protocol_errors": sorted(set(proto_errors)),
    }


def load_comprehensive_metrics(arm_dir: Path) -> dict | None:
    batch_path = arm_dir / "comprehensive" / "batch_summary.json"
    if not batch_path.is_file():
        return None
    batch = json.loads(batch_path.read_text(encoding="utf-8"))
    reports = batch.get("reports", [])
    executed = [
        r for r in reports
        if r.get("status") in ("EXECUTED_PASS", "EXECUTED_FAIL")
    ]
    if not executed:
        return None
    total = len(executed)
    passed = sum(1 for r in executed if r.get("status") == "EXECUTED_PASS")
    ci_low, ci_high = wilson_score_interval(passed, total, 0.95)
    ttfts_s: list[float] = []
    proto_errors: list[str] = []
    for r in executed:
        for val_ms in r.get("ttft_ms_list") or []:
            if val_ms is not None and float(val_ms) > 0:
                ttfts_s.append(float(val_ms) / 1000.0)
        for t in r.get("turn_results") or []:
            if not (r.get("ttft_ms_list") or []):
                t_ms = t.get("ttft_ms")
                if t_ms is not None and float(t_ms) > 0:
                    ttfts_s.append(float(t_ms) / 1000.0)
            content = str(t.get("response_content") or "")
            if any(m in content for m in CHANNEL_MARKERS):
                proto_errors.append("channel_leak")
            if content.startswith("[failed:") or content.startswith("[error:"):
                proto_errors.append(content[:48])
    return {
        "suite": "comprehensive",
        "passed": passed,
        "total": total,
        "pass_rate": passed / total,
        "wilson_95_low": ci_low,
        "wilson_95_high": ci_high,
        "ttft_p50_s": percentile(ttfts_s, 50.0),
        "ttft_p95_s": percentile(ttfts_s, 95.0),
        "protocol_error_count": len(proto_errors),
        "protocol_errors": sorted(set(proto_errors)),
    }


def fmt_sec(val: float | None) -> str:
    return "n/a" if val is None else f"{val:.2f}s"


def fmt_delta_sec(cand: float | None, base: float | None) -> str:
    if cand is None or base is None:
        return "n/a"
    return f"{cand - base:+.2f}s"


comparison = {
    "run_dir": str(run_dir),
    "baseline_model": baseline_label,
    "candidate_model": candidate_label,
    "suites": {},
}

lines = [
    f"# B-12 A/B Evaluation Comparison (`{run_dir.name}`)",
    "",
    "| Suite | Model | Pass Rate | Wilson 95% CI | TTFT P50 | TTFT P95 | Protocol Errors |",
    "|---|---|---:|---:|---:|---:|---:|",
]

for suite_name, loader in (
    ("great", load_great_metrics),
    ("comprehensive", load_comprehensive_metrics),
):
    base = loader(run_dir / "baseline")
    cand = loader(run_dir / "candidate")
    if base is None and cand is None:
        continue
    comparison["suites"][suite_name] = {"baseline": base, "candidate": cand}
    for role_label, data in ((baseline_label, base), (candidate_label, cand)):
        if data is None:
            lines.append(f"| {suite_name} | {role_label} | n/a | n/a | n/a | n/a | n/a |")
            continue
        pr = f"{data['passed']}/{data['total']} ({data['pass_rate'] * 100:.1f}%)"
        ci = f"[{data['wilson_95_low'] * 100:.1f}%, {data['wilson_95_high'] * 100:.1f}%]"
        pe = str(data["protocol_error_count"])
        if data["protocol_errors"]:
            pe += f" ({', '.join(data['protocol_errors'][:3])})"
        lines.append(
            f"| {suite_name} | {role_label} | {pr} | {ci} | "
            f"{fmt_sec(data['ttft_p50_s'])} | {fmt_sec(data['ttft_p95_s'])} | {pe} |"
        )
    if base is not None and cand is not None:
        delta_pp = (cand["pass_rate"] - base["pass_rate"]) * 100.0
        delta_pe = cand["protocol_error_count"] - base["protocol_error_count"]
        lines.append(
            f"| {suite_name} | **Delta (cand - base)** | **{delta_pp:+.1f} pp** | — | "
            f"{fmt_delta_sec(cand['ttft_p50_s'], base['ttft_p50_s'])} | "
            f"{fmt_delta_sec(cand['ttft_p95_s'], base['ttft_p95_s'])} | {delta_pe:+d} |"
        )

report_md = "\n".join(lines) + "\n"
(run_dir / "ab_comparison.md").write_text(report_md, encoding="utf-8")
(run_dir / "ab_comparison.json").write_text(
    json.dumps(comparison, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
)
print(report_md)
PY
}

if [ -n "$COMPARE_ONLY" ]; then
  [ -d "$COMPARE_ONLY" ] || die "comparison directory does not exist: $COMPARE_ONLY"
  render_comparison "$COMPARE_ONLY"
  exit 0
fi

if [ -z "$RUN_NAME" ]; then
  RUN_NAME="ab-${TAG}-$(date +%Y%m%d-%H%M%S)"
fi
OUT_DIR="$OUT_ROOT/$RUN_NAME"

run_great_arm() {
  local arm="$1"
  local model="$2"
  local profile="$3"
  local tokenizer="$4"
  local arm_out="$OUT_DIR/$arm/great"
  mkdir -p "$arm_out"

  echo "== [$arm] Great Eval ($model) -> $arm_out"
  PYTHONPATH="$B12_REPO${PYTHONPATH:+:$PYTHONPATH}" "$B12_PYTHON" - \
    "$arm_out" "$model" "$profile" "$tokenizer" "$REPEATS" "$NUM_CTX" "$CATEGORIES" <<'PY'
import asyncio
import json
import sys
from pathlib import Path

out = Path(sys.argv[1]).resolve()
model = sys.argv[2]
profile = Path(sys.argv[3]).resolve()
tokenizer = Path(sys.argv[4]).resolve()
repeats = int(sys.argv[5])
num_ctx = int(sys.argv[6])
categories = {c.strip() for c in sys.argv[7].split(",") if c.strip()}

from b12.config import Settings
from evals import runner as great_runner


async def run() -> None:
    out.mkdir(parents=True, exist_ok=True)
    work = out / "work"
    settings = Settings(
        state_dir=work / "base",
        model=model,
        model_profile=profile,
        tokenizer_dir=tokenizer,
        num_ctx=num_ctx,
        output_tokens=512,
        temperature=0.0,
        top_p=1.0,
        seed=42,
        quiet_start="00:00",
        quiet_end="00:00",
    )
    results_path = out / "results.jsonl"
    done: set[tuple[str, int, int]] = set()
    if results_path.is_file():
        for line in results_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            done.add((row["case"], row["repeat"], row["num_ctx"]))

    cases = great_runner.load_cases(categories)
    for idx, case in enumerate(cases, 1):
        max_r = min(repeats, case.get("repeats", repeats))
        for repeat in range(max_r):
            if (case["id"], repeat, num_ctx) in done:
                continue
            row = await great_runner.run_case(case, repeat, settings, work)
            with results_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(
                f"[{idx}/{len(cases)}] {row['case']} r{repeat}: {'PASS' if row['passed'] else 'FAIL'}",
                flush=True,
            )
    summary = great_runner.summarize(out)
    print(json.dumps(summary["by_ctx"].get(str(num_ctx), {}), ensure_ascii=False, indent=2))


asyncio.run(run())
PY
}

run_comprehensive_arm() {
  local arm="$1"
  local model="$2"
  local profile="$3"
  local tokenizer="$4"
  local arm_out="$OUT_DIR/$arm/comprehensive"
  mkdir -p "$arm_out/artifacts"

  echo "== [$arm] Comprehensive Eval ($model) -> $arm_out"

  local runner_script="$arm_out/_run_comprehensive.py"
  cat > "$runner_script" <<'PY'
import json
import sys
import tempfile
import time
from pathlib import Path

arm_out = Path(sys.argv[1]).resolve()
model = sys.argv[2]
profile = Path(sys.argv[3]).resolve()
tokenizer = Path(sys.argv[4]).resolve()
num_ctx = int(sys.argv[5])
scenario_filter = {s.strip() for s in sys.argv[6].split(",") if s.strip()}

from b12.config import Settings
from evals.capri_comprehensive.runners.run_runtime_suite import runtime_scenarios
from evals.capri_comprehensive.runners.runner import ScenarioRunner
from evals.capri_comprehensive.runners.runtime_executor import RuntimeTurnExecutor

chosen = runtime_scenarios()
if scenario_filter:
    chosen = [sc for sc in chosen if sc.id in scenario_filter]
    if not chosen:
        raise SystemExit(f"no matching runtime scenarios for filter: {sorted(scenario_filter)}")

reports = []
passed = 0
failed = 0
with tempfile.TemporaryDirectory(prefix="capri-ab-comp-") as tmpdir:
    base = Path(tmpdir)
    model_settings = Settings(
        state_dir=base / "template",
        model=model,
        model_profile=profile,
        tokenizer_dir=tokenizer,
        num_ctx=num_ctx,
        output_tokens=1024,
        temperature=0.0,
        top_p=1.0,
        seed=42,
        quiet_start="00:00",
        quiet_end="00:00",
    )
    templates = {"pinned_primary": model_settings, "any_swappable": model_settings}
    executor = RuntimeTurnExecutor(base, templates=templates)
    runner = ScenarioRunner(artifacts_dir=arm_out / "artifacts", turn_executor=executor)

    for i, sc in enumerate(chosen, 1):
        t0 = time.monotonic()
        rep = runner.run(sc)
        reports.append(json.loads(rep.model_dump_json()))
        if rep.all_passed:
            passed += 1
            verdict = "PASS"
        else:
            failed += 1
            verdict = "FAIL"
        print(f"[{i}/{len(chosen)}] {sc.id} {verdict} ({time.monotonic() - t0:.1f}s)", flush=True)

batch = {
    "model": model,
    "passed": passed,
    "failed": failed,
    "total": len(reports),
    "reports": reports,
}
(arm_out / "batch_summary.json").write_text(
    json.dumps(batch, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
)
print(f"Comprehensive summary ({model}): {passed}/{len(reports)} passed", flush=True)
PY

  if [ "$NO_SANDBOX" = "0" ] && command -v bwrap >/dev/null 2>&1; then
    [ -d "$B12_REPO/.venv" ] || die "B-12 virtualenv not found at $B12_REPO/.venv (required for bwrap sandbox; create .venv or pass --no-sandbox)"
    [ -x "$B12_REPO/.venv/bin/python" ] || die "B-12 virtualenv python not executable at $B12_REPO/.venv/bin/python (required for bwrap sandbox; pass --no-sandbox)"
    local venv_real profile_real profile_dir tok_real arm_out_real
    venv_real="$(readlink -f "$B12_REPO/.venv")"
    profile_real="$(readlink -f "$profile")"
    profile_dir="$(dirname "$profile_real")"
    tok_real="$(readlink -f "$tokenizer")"
    arm_out_real="$(readlink -f "$arm_out")"
    local proc_args=(--proc /proc)
    [ "${B12_EVAL_PROC_BIND:-}" = "1" ] && proc_args=(--bind /proc /proc)

    bwrap \
      --ro-bind / / \
      --dev /dev "${proc_args[@]}" \
      --tmpfs /tmp --tmpfs /home --tmpfs /media --tmpfs /mnt --tmpfs /run/user \
      --dir "$HOME" \
      --ro-bind "$B12_REPO" "$B12_REPO" \
      --ro-bind "$venv_real" "$venv_real" \
      --ro-bind "$profile_dir" "$profile_dir" \
      --ro-bind "$tok_real" "$tok_real" \
      --bind "$arm_out_real" "$arm_out_real" \
      --unshare-pid --unshare-ipc --unshare-uts --die-with-parent --new-session \
      --setenv HOME "$HOME" \
      --setenv B12_EVAL_SANDBOX 1 \
      --setenv PYTHONPATH "$B12_REPO" \
      --unsetenv B12_STATE_DIR --unsetenv B12_MODEL --unsetenv B12_MODEL_PROFILE \
      --unsetenv B12_TOKENIZER_DIR \
      --chdir "$B12_REPO" \
      "$venv_real/bin/python" "$arm_out_real/_run_comprehensive.py" \
        "$arm_out_real" "$model" "$profile_real" "$tok_real" "$NUM_CTX" "$SCENARIOS"
  else
    PYTHONPATH="$B12_REPO${PYTHONPATH:+:$PYTHONPATH}" "$B12_PYTHON" "$runner_script" \
      "$arm_out" "$model" "$profile" "$tokenizer" "$NUM_CTX" "$SCENARIOS"
  fi
}

echo "=== Capri A/B Evaluation ==="
echo "  Run dir:            $OUT_DIR"
echo "  Suite:              $SUITE"
echo "  B-12 repo (RO):     $B12_REPO"
echo "  Baseline model:     $BASELINE_MODEL"
echo "  Baseline profile:   $BASELINE_PROFILE"
echo "  Baseline tokenizer: $BASELINE_TOKENIZER"
echo "  Candidate model:    $CANDIDATE_MODEL"
echo "  Candidate profile:  $CANDIDATE_PROFILE"
echo "  Candidate tokenizer:$CANDIDATE_TOKENIZER"

if [ "$DRY_RUN" = "1" ]; then
  echo "DRY RUN complete — no models were invoked and B-12 was not modified."
  exit 0
fi

[ -d "$B12_REPO" ] || die "B-12 repository not found: $B12_REPO"
[ -f "$BASELINE_PROFILE" ] || die "baseline profile not found: $BASELINE_PROFILE"
[ -d "$BASELINE_TOKENIZER" ] || die "baseline tokenizer dir not found: $BASELINE_TOKENIZER"
[ -f "$CANDIDATE_PROFILE" ] || die "candidate profile not found: $CANDIDATE_PROFILE"
[ -d "$CANDIDATE_TOKENIZER" ] || die "candidate tokenizer dir not found: $CANDIDATE_TOKENIZER"

if [ "$SUITE" = "comprehensive" ] || [ "$SUITE" = "both" ]; then
  if [ "$NO_SANDBOX" = "0" ] && command -v bwrap >/dev/null 2>&1; then
    [ -d "$B12_REPO/.venv" ] || die "B-12 virtualenv not found at $B12_REPO/.venv (required for bwrap sandbox; create .venv or pass --no-sandbox)"
  fi
fi

mkdir -p "$OUT_DIR"

if [ "$SUITE" = "great" ] || [ "$SUITE" = "both" ]; then
  run_great_arm "baseline" "$BASELINE_MODEL" "$BASELINE_PROFILE" "$BASELINE_TOKENIZER"
  run_great_arm "candidate" "$CANDIDATE_MODEL" "$CANDIDATE_PROFILE" "$CANDIDATE_TOKENIZER"
fi

if [ "$SUITE" = "comprehensive" ] || [ "$SUITE" = "both" ]; then
  run_comprehensive_arm "baseline" "$BASELINE_MODEL" "$BASELINE_PROFILE" "$BASELINE_TOKENIZER"
  run_comprehensive_arm "candidate" "$CANDIDATE_MODEL" "$CANDIDATE_PROFILE" "$CANDIDATE_TOKENIZER"
fi

render_comparison "$OUT_DIR"
