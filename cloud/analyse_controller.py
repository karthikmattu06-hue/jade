#!/usr/bin/env python3
"""
analyse_controller.py -- one summary row per controller run, and a policy table.

Input: run folders written by disagg/jade_controller.py (ctrl_log.csv,
ctrl_requests.csv, ctrl_meta.json). Give a session folder (all pair*/ctrl_* in it)
or run folders directly.

Per run:
  TRACKING (event seconds with a requested cut > 0)
    req_kwh      energy the grid asked for: sum of P_base * cut
    got_kwh      energy actually shed: sum of max(0, P_base - P)   (P = 5-s mean pair power)
    delivered    got / req (1.0 = delivered exactly what was asked)
    compliant    share of those seconds with P <= target + 10 W
    over_w_p95   95th percentile of (P - target) when positive: how far over, when over
  LATENCY, per tier, for requests SCHEDULED during the event and in the 4 min after it
    served       ok / all requests of that tier (rejected = http429 counts as not served)
    ttft_p50/p99, tpot_p50/p99 (ms, served requests only)
  RELEASE (the post window)
    peak_w_after   highest 1-s pair power after the signal ends
    peak_w_base    highest 1-s pair power in the baseline window
    ramp_w_s_max   steepest rise of the 5-s mean power after the signal ends (W per s)
    prefill_at_limit_s  seconds the prefill GPU spent at >= 395 W after the signal

Usage:
  python analyse_controller.py ~/jade_runs/session_<date>          -> ctrl_summary.csv, ctrl_policy_table.csv
  python analyse_controller.py run_dir1 run_dir2 ...
"""
import csv
import glob
import json
import math
import os
import sys


def pct(xs, q):
    xs = sorted(xs)
    if not xs:
        return float("nan")
    return xs[min(len(xs) - 1, max(0, math.ceil(q / 100 * len(xs)) - 1))]


def run_dirs(args):
    out = []
    for a in args:
        if os.path.exists(os.path.join(a, "ctrl_log.csv")):
            out.append(a)
        else:
            out += sorted(glob.glob(os.path.join(a, "pair*", "ctrl_*")))
    return [d for d in out if os.path.exists(os.path.join(d, "ctrl_meta.json"))]


def analyse(d):
    meta = json.load(open(os.path.join(d, "ctrl_meta.json")))
    log = list(csv.DictReader(open(os.path.join(d, "ctrl_log.csv"))))
    req = list(csv.DictReader(open(os.path.join(d, "ctrl_requests.csv"))))
    p_base = meta.get("p_base_w", float("nan"))
    ev0, ev1, end = meta["event_start_wall"], meta["event_end_wall"], meta["end_wall"]
    name = os.path.basename(d.rstrip("/"))
    parts = name.split("_")                      # ctrl_<event>_r<rot>_<policy...>
    r = dict(run=os.path.relpath(d), policy=meta["policy"], rate=meta["rate"],
             event=parts[1] if len(parts) > 3 else os.path.basename(meta["signal"]),
             rotation=parts[2] if len(parts) > 3 else "", pair=os.path.basename(os.path.dirname(os.path.abspath(d))),
             p_base_w=round(p_base, 1))

    # Tracking
    cut_rows = [x for x in log if x["phase"] == "event" and float(x["cut"]) > 0 and x["target_w"]]
    req_ws = sum(p_base * float(x["cut"]) for x in cut_rows)
    got_ws = sum(max(0.0, p_base - float(x["p_pair_5s_w"])) for x in cut_rows)
    over = [float(x["p_pair_5s_w"]) - float(x["target_w"]) for x in cut_rows]
    r.update(cut_s=len(cut_rows), max_cut=round(max([float(x["cut"]) for x in cut_rows] or [0]), 3),
             req_kwh=round(req_ws / 3.6e6, 5), got_kwh=round(got_ws / 3.6e6, 5),
             delivered=round(got_ws / req_ws, 3) if req_ws else float("nan"),
             compliant=round(sum(o <= 10 for o in over) / len(over), 3) if over else float("nan"),
             over_w_p95=round(pct([o for o in over if o > 0], 95), 1) if any(o > 0 for o in over) else 0.0,
             max_level=max(int(x["level"]) for x in log))

    # Latency by tier, event and after
    for win, (a, b) in (("ev", (ev0, ev1)), ("after", (ev1, end))):
        for tier in ("premium", "standard", "flex"):
            rr = [x for x in req if x["tier"] == tier and a <= float(x["t_sched"]) < b]
            ok = [x for x in rr if x["status"] == "ok" and x["ttft_ms"]]
            r[f"{win}_{tier}_n"] = len(rr)
            r[f"{win}_{tier}_served"] = round(len(ok) / len(rr), 3) if rr else float("nan")
            for f in ("ttft", "tpot"):
                xs = [float(x[f + "_ms"]) for x in ok if x[f + "_ms"]]
                r[f"{win}_{tier}_{f}_p50"] = round(pct(xs, 50), 1)
                r[f"{win}_{tier}_{f}_p99"] = round(pct(xs, 99), 1)

    # Release
    base = [float(x["p_prefill_w"]) + float(x["p_decode_w"]) for x in log if x["phase"] == "base"]
    post = [x for x in log if x["phase"] == "post"]
    post_p = [float(x["p_prefill_w"]) + float(x["p_decode_w"]) for x in post]
    post_5s = [float(x["p_pair_5s_w"]) for x in post]
    r.update(peak_w_base=round(max(base), 1) if base else float("nan"),
             peak_w_after=round(max(post_p), 1) if post_p else float("nan"),
             ramp_w_s_max=round(max((post_5s[i + 1] - post_5s[i] for i in range(len(post_5s) - 1)), default=0.0), 1),
             prefill_at_limit_s=sum(float(x["p_prefill_w"]) >= 395 for x in post))
    return r


def main():
    dirs = run_dirs(sys.argv[1:] or ["."])
    if not dirs:
        sys.exit("no controller runs found")
    rows = [analyse(d) for d in dirs]
    keys = list(rows[0])
    with open("ctrl_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    # Policy table: mean (min-max) over rotations, per event
    show = ["delivered", "compliant", "over_w_p95", "got_kwh",
            "ev_premium_ttft_p99", "ev_premium_served", "ev_standard_served", "ev_flex_served",
            "ev_premium_tpot_p50", "after_premium_ttft_p99", "after_flex_served", "peak_w_after", "prefill_at_limit_s"]
    groups = {}
    for x in rows:
        groups.setdefault((x["event"], x["policy"]), []).append(x)
    out = []
    for (ev, pol), xs in sorted(groups.items()):
        o = {"event": ev, "policy": pol, "n": len(xs)}
        for k in show:
            v = [x[k] for x in xs if isinstance(x[k], (int, float)) and not math.isnan(x[k])]
            o[k] = f"{sum(v)/len(v):.3g} ({min(v):.3g}-{max(v):.3g})" if v else "nan"
        out.append(o)
    with open("ctrl_policy_table.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
    for o in out:
        print(o)
    print(f"wrote ctrl_summary.csv ({len(rows)} runs) and ctrl_policy_table.csv")


if __name__ == "__main__":
    main()
