"""
LpW Study Analyzer — for researcher use
Run this after collecting CSV files from students.

Usage:
    python analyze.py
    python analyze.py --dir path/to/collected/data/folders

Produces:
    - Console summary with key statistics
    - merged_results.csv  (all students, clean dataset for SPSS/R/Excel)
    - correlations.txt    (LpW vs test score, latency vs test score, etc.)
"""

import csv, glob, os, sys, json, argparse, math
from collections import defaultdict

def safe(v, t=float, default=None):
    try: return t(v)
    except: return default

def pearson(xs, ys):
    n = len(xs)
    if n < 3: return None, None
    mx = sum(xs)/n; my = sum(ys)/n
    num = sum((x-mx)*(y-my) for x,y in zip(xs,ys))
    den = math.sqrt(sum((x-mx)**2 for x in xs) * sum((y-my)**2 for y in ys))
    if den == 0: return 0, None
    r = num/den
    # t-statistic for p-value approximation
    if abs(r) == 1: return r, 0.0
    t_stat = r * math.sqrt(n-2) / math.sqrt(1-r**2)
    # rough p-value (two-tailed, normal approximation for large n)
    import math as m
    p_approx = 2 * (1 - 0.5*(1 + m.erf(abs(t_stat)/m.sqrt(2))))
    return round(r, 4), round(p_approx, 4)

def load_all_csvs(directory):
    rows = []
    pattern = os.path.join(directory, "**", "study_results.csv")
    files = glob.glob(pattern, recursive=True)
    if not files:
        files = glob.glob(os.path.join(directory, "study_results.csv"))
    for f in files:
        with open(f, newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                row["_file"] = os.path.basename(os.path.dirname(f))
                rows.append(row)
    return rows

def analyze(rows, out_dir="."):
    print(f"\n{'='*65}")
    print("  LpW STUDY — RESEARCH DATASET ANALYSIS")
    print(f"{'='*65}")
    print(f"  Total participants: {len(rows)}")

    topics = defaultdict(list)
    for r in rows:
        topics[r.get("topic","?")].append(r)
    print(f"  Topics covered:     {len(topics)}")
    for t, rs in topics.items():
        print(f"    • {t:<30} n={len(rs)}")

    # key numeric fields
    def col(key): return [safe(r.get(key)) for r in rows if safe(r.get(key)) is not None]

    lat_means   = col("mean_latency_s")
    energy_means= col("mean_net_energy_j")
    lpw_session = col("session_lpw")
    pb_hits     = col("power_barrier_hits")
    test_pcts   = col("test_score_pct")
    exchanges   = col("num_exchanges")

    def stats(vals, name, unit=""):
        if not vals: return
        n=len(vals); mn=sum(vals)/n
        sd=math.sqrt(sum((v-mn)**2 for v in vals)/(n-1)) if n>1 else 0
        print(f"  {name:<28} n={n:<4} mean={mn:.3f}{unit}  sd={sd:.3f}  "
              f"min={min(vals):.3f}  max={max(vals):.3f}")

    print(f"\n  {'─'*63}")
    print("  DESCRIPTIVE STATISTICS")
    print(f"  {'─'*63}")
    stats(lat_means,    "Mean latency per session",   "s")
    stats(energy_means, "Mean energy per response",   "J")
    stats(lpw_session,  "Session LpW",                "")
    stats(pb_hits,      "Power Barrier hits",         "")
    stats(test_pcts,    "Test score",                 "%")
    stats(exchanges,    "Exchanges per session",      "")

    # ── key correlations ──────────────────────────────────────────────────────
    print(f"\n  {'─'*63}")
    print("  CORRELATIONS  (Pearson r, two-tailed p)")
    print("  Primary research hypotheses:")
    print(f"  {'─'*63}")

    pairs = [
        ("session_lpw",       "test_score_pct",   "H1: Session LpW → Test Score"),
        ("mean_latency_s",    "test_score_pct",   "H2: Mean Latency → Test Score"),
        ("mean_net_energy_j", "test_score_pct",   "H3: Mean Energy → Test Score"),
        ("num_exchanges",     "test_score_pct",   "H4: # Exchanges → Test Score"),
        ("power_barrier_hits","test_score_pct",   "H5: Power Barrier Hits → Test Score"),
        ("mean_latency_s",    "session_lpw",      "  Latency vs LpW"),
        ("mean_net_energy_j", "session_lpw",      "  Energy vs LpW"),
    ]

    corr_lines = []
    for xk, yk, label in pairs:
        xs = [safe(r.get(xk)) for r in rows if safe(r.get(xk)) is not None and safe(r.get(yk)) is not None]
        ys = [safe(r.get(yk)) for r in rows if safe(r.get(xk)) is not None and safe(r.get(yk)) is not None]
        if len(xs) < 3:
            line = f"  {label:<45} n<3, insufficient data"
        else:
            r, p = pearson(xs, ys)
            sig = "***" if p and p < 0.001 else "**" if p and p < 0.01 else "*" if p and p < 0.05 else "ns"
            line = f"  {label:<45} r={r:>7.4f}  p={str(p):<8}  {sig}  n={len(xs)}"
        print(line)
        corr_lines.append(line)

    # ── by-topic breakdown ────────────────────────────────────────────────────
    if len(topics) > 1:
        print(f"\n  {'─'*63}")
        print("  BY TOPIC")
        print(f"  {'Topic':<22} {'N':>4} {'Mean LpW':>12} {'Mean Lat':>10} {'Test%':>8}")
        print(f"  {'─'*63}")
        for topic, trows in sorted(topics.items()):
            lpws  = [safe(r.get("session_lpw"))    for r in trows if safe(r.get("session_lpw"))]
            lats  = [safe(r.get("mean_latency_s")) for r in trows if safe(r.get("mean_latency_s"))]
            tests = [safe(r.get("test_score_pct")) for r in trows if safe(r.get("test_score_pct"))]
            def m(v): return sum(v)/len(v) if v else float("nan")
            print(f"  {topic[:22]:<22} {len(trows):>4} {m(lpws):>12.3e} {m(lats):>10.2f}s {m(tests):>7.1f}%")

    # ── by-device breakdown ───────────────────────────────────────────────────
    gpus = defaultdict(list)
    for r in rows:
        gpus[r.get("gpu","Unknown")[:35]].append(r)
    if len(gpus) > 1:
        print(f"\n  {'─'*63}")
        print("  BY DEVICE (GPU)")
        for gpu, grows in sorted(gpus.items(), key=lambda x: -len(x[1])):
            lats  = [safe(r.get("mean_latency_s")) for r in grows if safe(r.get("mean_latency_s"))]
            lpws  = [safe(r.get("session_lpw"))    for r in grows if safe(r.get("session_lpw"))]
            tests = [safe(r.get("test_score_pct")) for r in grows if safe(r.get("test_score_pct"))]
            def m(v): return sum(v)/len(v) if v else float("nan")
            print(f"  {gpu[:35]:<35} n={len(grows):<3} lat={m(lats):.1f}s  lpw={m(lpws):.2e}  test={m(tests):.1f}%")

    # ── export merged CSV ─────────────────────────────────────────────────────
    out_csv = os.path.join(out_dir, "merged_results.csv")
    if rows:
        with open(out_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=[k for k in rows[0].keys() if not k.startswith("_")])
            w.writeheader()
            for r in rows:
                w.writerow({k:v for k,v in r.items() if not k.startswith("_")})
        print(f"\n  Merged CSV → {out_csv}  ({len(rows)} rows)")

    # ── export correlations ───────────────────────────────────────────────────
    out_txt = os.path.join(out_dir, "correlations.txt")
    with open(out_txt, "w", encoding="utf-8") as f:
        f.write("LpW STUDY — CORRELATION ANALYSIS\n")
        f.write(f"Generated: {__import__('datetime').datetime.now().isoformat()}\n")
        f.write(f"N participants: {len(rows)}\n\n")
        for line in corr_lines:
            f.write(line.strip() + "\n")
    print(f"  Correlations → {out_txt}")
    print(f"\n{'='*65}\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", default=".", help="Directory with data folders from students")
    args = parser.parse_args()
    rows = load_all_csvs(args.dir)
    if not rows:
        print(f"No study_results.csv files found in '{args.dir}'.")
        print("Collect the 'data' folders from students and place them here.")
    else:
        analyze(rows, out_dir=args.dir)
