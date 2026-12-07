import csv
import math
from pathlib import Path

LOW_DISCRIMINATION_COVERAGE = 0.30


def wilson_interval(hits: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion, p = hits/n:

        centre = (p + z²/2n) / (1 + z²/n)
        margin = z · sqrt(p(1-p)/n + z²/4n²) / (1 + z²/n)

    Returns (max(0, centre - margin), min(1, centre + margin)); (0, 0) if n = 0.
    """
    if n == 0:
        return (0.0, 0.0)
    p = hits / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    margin = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - margin), min(1.0, centre + margin))


def _bucket_stats(rows: list[dict], k: int) -> dict:
    n = len(rows)
    if n == 0:
        return {"n": 0}

    def recall_at(depth: int) -> int:
        hits = 0
        for row in rows:
            rr = float(row["reciprocal_rank"])
            if rr > 0 and round(1 / rr) <= depth:
                hits += 1
        return hits

    hits_k = recall_at(k)
    lo, hi = wilson_interval(hits_k, n)
    return {
        "n": n,
        f"recall@1": recall_at(1) / n,
        f"recall@{k}": hits_k / n,
        f"recall@{k}_ci": (lo, hi),
        "mrr": sum(float(r["reciprocal_rank"]) for r in rows) / n,
        "mean_latency_ms": sum(float(r["latency_ms"]) for r in rows) / n,
    }


def stratified_summary(csv_path: Path, k: int = 5) -> dict:
    rows = list(csv.DictReader(open(csv_path)))
    if not rows:
        raise ValueError(f"{csv_path} has no rows")

    if "gold_doc_chunks" not in rows[0]:
        return {"unstratifiable": True, "overall": _bucket_stats(rows, k)}

    low_discrimination, discriminating = [], []
    for row in rows:
        doc_chunks = int(row["gold_doc_chunks"])
        coverage = min(k, doc_chunks) / doc_chunks if doc_chunks else 1.0
        (low_discrimination if coverage >= LOW_DISCRIMINATION_COVERAGE else discriminating).append(row)

    return {
        "unstratifiable": False,
        "overall": _bucket_stats(rows, k),
        "low_discrimination": _bucket_stats(low_discrimination, k),
        "discriminating": _bucket_stats(discriminating, k),
    }


def format_summary(arm_name: str, summary: dict, k: int = 5) -> str:
    lines = [f"--- {arm_name} ---"]
    if summary.get("unstratifiable"):
        s = summary["overall"]
        lines.append(f"  (no gold_doc_chunks column — cannot stratify)")
        lines.append(f"  overall n={s['n']} recall@{k}={s[f'recall@{k}']:.1%} mrr={s['mrr']:.3f}")
        return "\n".join(lines)

    for label, key in [
        ("small docs (top-k covers >=30%)", "low_discrimination"),
        ("large docs (top-k covers  <30%)", "discriminating"),
        ("BLENDED (composition-dependent)", "overall"),
    ]:
        s = summary[key]
        if s["n"] == 0:
            lines.append(f"  {label}: n=0")
            continue
        lo, hi = s[f"recall@{k}_ci"]
        lines.append(
            f"  {label}: n={s['n']:>2}  recall@1={s['recall@1']:.1%}  "
            f"recall@{k}={s[f'recall@{k}']:.1%} [{lo:.0%}-{hi:.0%}]  mrr={s['mrr']:.3f}"
        )
    return "\n".join(lines)


def build_report(results_dir: str, k: int = 5) -> str:
    root = Path(results_dir)
    out = []
    for run_dir in sorted(root.iterdir()):
        csv_path = run_dir / "raw.csv"
        if not csv_path.exists():
            continue
        out.append(format_summary(run_dir.name, stratified_summary(csv_path, k), k))
    return "\n".join(out) if out else "no runs found"


if __name__ == "__main__":
    print(build_report("results"))
