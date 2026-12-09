#!/usr/bin/env python3
"""
jade_controller.py -- drives ONE prefill/decode pair through a grid stress event.

WHAT IT DOES
  1. Sends a steady open-loop load (--rate req/s, three tiers) through the pair's
     Jade admission proxy for the whole run.
  2. Measures the pair's power for --base-s seconds: P_base.
  3. Replays a grid price signal (grid/ercot_*.csv), --interval-s seconds per
     5-minute market interval, and turns each price into a requested cut:
         cut = MAX_CUT * clip((price - PRICE_LO) / (PRICE_HI - PRICE_LO), 0, 1)
         target W = P_base * (1 - cut)
     Defaults $200 -> 0 %, $1,000 and above -> 40 %. A modelling choice, not a
     market rule: the paper must say so.
  4. Once a second, a POLICY decides which levers to pull so the pair's measured
     power stays at or under the target, and how to let go when the price falls.
  5. Keeps the load running for --post-s seconds after the signal ends, to see
     the release (rebound) and the recovery.

POLICIES (one per pair; lambda_session.sh rotates them over the pairs)
  uniform_cap    What an operator does by default: cap BOTH GPUs at target/2.
                 No knowledge of which GPU does what.
  shed_only      Admission only, cheapest tier first: reject flex -> also reject
                 standard -> drain. Same feedback loop as Jade. No backlog to release.
  jade_instant   Jade's merit order (below) with feedback. When the event ends,
                 everything is undone at once and the deferred backlog is released at
                 once: what the 11 Nov / 9 Dec data say goes wrong.
  jade_capacity  Same merit order, but the release is capacity-aware: levers are undone
                 one rung at a time, and the deferred backlog is released over
                     ramp_s = held / (CAPACITY - rate)
                 so live load + backlog/ramp_s never exceeds the pair's capacity.
                 With no headroom, the backlog waits. (9 Dec finding: a fixed 30 s
                 ramp fails at 16 and 24 req/s because it ignores this.)

THE MERIT ORDER (Jade's ladder), cheapest latency cost per watt first, from the
11 Nov and 9 Dec lever rows. In power-systems terms this is economic dispatch:
the cheapest "generator" of negawatts is dispatched first.
  rung 1  decode SM clock 1100 MHz   ~ -60 W, TPOT +12-16 %, TTFT ~unchanged
  rung 2  decode SM clock  810 MHz   ~ -20 W more, TPOT +37-51 %
  rung 3  prefill SM clock 1100 MHz  ~ -15 W at 8 req/s ... -72 W at 24, TTFT +4-15 %
  rung 4  prefill SM clock  810 MHz  ~ -10 W more
  rung 5  defer flex requests        ~ -20 to -50 W, flex users wait
  rung 6  defer flex + standard      ~ -35 W more, standard users wait too   (added 9 Dec)
  rung 7  drain (reject all tiers)   ~ -270 W, nobody is served
  9 Dec, first real run: without rung 6, rungs 1-5 barely reached a 40 % cut at 16
  req/s, so the ladder fell through to drain and rejected 1,000-2,500 requests in 6
  of 8 runs. Rung 6 closes that gap without turning anyone away.
  Watts per rung are only used for hysteresis (should we step back down?); the
  loop itself acts on MEASURED power.

FEEDBACK LOOP (1 Hz, all policies except uniform_cap, which needs none because a
power cap is itself a feedback controller inside the GPU)
  measured P = mean of the last 5 one-second NVML power readings, both GPUs
  step UP one rung   if P > target + TOL_W for 3 s in a row, and 8 s since the last move
                     (> the 5 s averaging window, so a step is seen before the next one)
  step DOWN one rung if P < target - 1.0 * (that rung's watts), 15 s since the last move
                     (9 Dec: 0.8 and 10 s made the ladder hunt, up to 9 round trips L0<->L1)
  latency guard      if premium TTFT p90 over the last 15 s > --slo-ms, step down one
                     rung and do not step up again for 15 s (premium users come first)

OUTPUT (in --out-dir)
  ctrl_log.csv       one row per second: time, phase, price, cut, target W, power per
                     GPU, rung, held requests, action
  ctrl_requests.csv  one row per request (same columns as jade_loadgen)
  ctrl_meta.json     policy, rate, P_base, parameters, phase times
  root_commands.csv  every nvidia-smi call (from jade_e3.Root)

RUN (normally via lambda_session.sh controller ...):
  python jade_controller.py --policy jade_capacity --proxy localhost:8300 \
      --model Qwen/Qwen2.5-1.5B-Instruct --trace ~/jade_data/AzureLLMInferenceTrace_conv.csv \
      --signal ~/jade/grid/ercot_hbhubavg_20260128_event.csv --rate 16 \
      --prefill-gpu 0 --decode-gpu 1 --out-dir run_dir
"""
import argparse
import asyncio
import collections
import csv
import json
import os
import random
import sys
import time

import aiohttp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from jade_loadgen import (Clock, REQ_COLS, RowSink, load_trace, make_specs,  # noqa: E402
                          one_request, pct, raise_fd_limit)
from jade_e3 import Root, control  # noqa: E402

POLICIES = ("uniform_cap", "shed_only", "jade_instant", "jade_capacity")

# Jade's ladder. Each rung says what the levers are set to when the ladder is at
# that rung or above; est_w = typical watts that rung removes (hysteresis only).
JADE_RUNGS = [
    ("decode_clock_1100", 60),
    ("decode_clock_810", 20),
    ("prefill_clock_1100", 40),
    ("prefill_clock_810", 10),
    ("defer_flex", 35),
    ("defer_flex_standard", 35),
    ("drain", 270),
]
SHED_RUNGS = [("reject_flex", 35), ("reject_flex_standard", 70), ("drain", 270)]


def jade_settings(level):
    """Lever settings at ladder level 0..7 (0 = nothing pulled)."""
    return {
        "decode_mhz": 810 if level >= 2 else 1100 if level >= 1 else None,
        "prefill_mhz": 810 if level >= 4 else 1100 if level >= 3 else None,
        "admission": ("drain" if level >= 7 else "defer_flex_standard" if level >= 6
                      else "defer_flex" if level >= 5 else "none"),
    }


def shed_settings(level):
    return {"decode_mhz": None, "prefill_mhz": None,
            "admission": ["none", "reject_flex", "reject_flex_standard", "drain"][level]}


ADMISSION_CMDS = {
    "none":                 {"shed": []},
    "reject_flex":          {"shed": ["flex"], "mode": "reject"},
    "reject_flex_standard": {"shed": ["flex", "standard"], "mode": "reject"},
    "defer_flex":           {"shed": ["flex"], "mode": "defer"},
    "defer_flex_standard":  {"shed": ["flex", "standard"], "mode": "defer"},
    "drain":                {"shed": ["premium", "standard", "flex"], "mode": "reject"},
}


def load_signal(path):
    with open(os.path.expanduser(path)) as f:
        return [float(r["lmp_usd_mwh"]) for r in csv.DictReader(f)]


def cut_frac(price, lo, hi, max_cut):
    return max_cut * min(1.0, max(0.0, (price - lo) / (hi - lo)))


# --------------------------------------------------------------------------- power
class NvmlPower:
    """Board power of the pair's two GPUs via NVML (the same library the sampler uses).
    nvmlDeviceGetPowerUsage returns milliwatts, averaged by the driver over ~1 s."""
    def __init__(self, gpus):
        import pynvml
        self.nv = pynvml
        pynvml.nvmlInit()
        self.h = [pynvml.nvmlDeviceGetHandleByIndex(g) for g in gpus]

    def read(self, ctrl):
        return [self.nv.nvmlDeviceGetPowerUsage(h) / 1000.0 for h in self.h]


class FakePower:
    """For the offline test only: power as a crude function of the lever state,
    with the magnitudes of the 9 Dec measurements at 16 req/s. Never used on a GPU box."""
    def read(self, ctrl):
        s = ctrl.settings
        pre, dec = 185.0, 210.0
        dec -= {None: 0, 1100: 60, 810: 80}[s["decode_mhz"]]
        pre -= {None: 0, 1100: 40, 810: 50}[s["prefill_mhz"]]
        adm = s["admission"]
        if adm in ("reject_flex", "defer_flex"):
            pre -= 35
        elif adm == "defer_flex_standard":
            pre -= 70
        elif adm == "reject_flex_standard":
            pre -= 70
        elif adm == "drain":
            pre, dec = 60.0, 60.0
        if ctrl.caps:                                   # a cap binds at its value
            pre, dec = min(pre, ctrl.caps[0]), min(dec, ctrl.caps[1])
        if ctrl.release_burst_until > time.perf_counter():
            pre = 400.0                                 # what an instant release does
        return [pre + random.uniform(-3, 3), dec + random.uniform(-3, 3)]


# --------------------------------------------------------------------------- controller
class Controller:
    def __init__(self, a, session, root, rows):
        self.a, self.session, self.root, self.rows = a, session, root, rows
        self.level = 0
        self.settings = {"decode_mhz": None, "prefill_mhz": None, "admission": "none"}
        self.caps = None                     # uniform_cap: [prefill_cap_w, decode_cap_w]
        self.last_move = -1e9
        self.over_since = None
        self.guard_until = -1e9
        self.release_burst_until = 0.0       # FakePower only
        self.rungs = SHED_RUNGS if a.policy == "shed_only" else JADE_RUNGS
        self.max_level = len(self.rungs)

    async def admission(self, name, note, ramp_s=0.0):
        body = dict(ADMISSION_CMDS[name], note=note)
        if ramp_s > 0:
            body["ramp_s"] = ramp_s
        await control(self.session, self.a.proxy, body)

    async def held(self):
        try:
            async with self.session.get(f"http://{self.a.proxy}/state",
                                        timeout=aiohttp.ClientTimeout(total=2)) as r:
                return (await r.json()).get("held", 0)
        except Exception:
            return -1

    async def apply(self, new, note, now):
        """Move the levers from self.settings to `new`, issuing only the changes."""
        old = self.settings
        DEFERS = ("defer_flex", "defer_flex_standard")
        leaving_defer = old["admission"] in DEFERS and new["admission"] not in DEFERS + ("drain",)
        if leaving_defer and self.a.policy == "jade_capacity" and self.a.capacity - self.a.rate < 0.5:
            return "hold_backlog"                  # no spare capacity: change nothing, keep deferring
        for pool in ("decode", "prefill"):
            k = f"{pool}_mhz"
            if new[k] != old[k]:
                if new[k] is None:
                    await self.root.smi(self.root.gpus[pool], "-rgc", note=note)
                else:
                    await self.root.smi(self.root.gpus[pool], "-lgc", f"{new[k]},{new[k]}", note=note)
        if new["admission"] != old["admission"]:
            ramp_s = 0.0
            narrowing = old["admission"] == "defer_flex_standard" and new["admission"] == "defer_flex"
            if (leaving_defer or narrowing) and self.a.policy == "jade_capacity":
                # Spread the backlog so that live load + backlog/ramp_s stays at capacity:
                # ramp_s = held / (capacity - rate). 9 Dec: 640 held at 16 req/s -> 80 s.
                held = await self.held()
                ramp_s = max(5.0, held / (self.a.capacity - self.a.rate)) if held > 0 else 0.0
            elif leaving_defer and self.a.policy == "jade_instant" and self.a.fake_power:
                self.release_burst_until = time.perf_counter() + 20
            await self.admission(new["admission"], note, ramp_s=ramp_s)
            if ramp_s:
                note += f" ramp {ramp_s:.0f}s"
        self.settings = new
        self.last_move = now
        return note

    def settings_at(self, level):
        return shed_settings(level) if self.a.policy == "shed_only" else jade_settings(level)

    async def set_level(self, level, now, why):
        new = self.settings_at(level)
        res = await self.apply(new, f"{self.a.policy} L{self.level}->L{level} {why}", now)
        if res == "hold_backlog":
            return "hold_backlog"
        self.level = level
        return res

    def premium_p90(self, now_wall):
        lo = now_wall - 15
        xs = [float(r["ttft_ms"]) for r in self.rows[-3000:]
              if r["tier"] == "premium" and r["ttft_ms"] and float(r["t_sched"]) >= lo]
        return pct(xs, 90) if len(xs) >= 5 else None

    async def step(self, now, now_wall, P, target, in_event):
        """One control decision. Returns a short action string ('' = no change)."""
        a = self.a
        if a.policy == "uniform_cap":
            if target is None or target >= P_INF:
                if self.caps is not None:
                    for g in self.root.gpus.values():
                        await self.root.smi(g, "-pl", str(self.root.default_w[g]), note="uniform_cap release")
                    self.caps = None
                    return "caps off"
                return ""
            each = max(a.min_cap_w, min(a.max_cap_w, int(target / 2)))
            if self.caps is None or abs(self.caps[0] - each) >= 5:
                for g in self.root.gpus.values():
                    await self.root.smi(g, "-pl", str(each), note=f"uniform_cap {each} W")
                self.caps = [each, each]
                return f"caps {each} W"
            return ""

        # Event over: release.
        if not in_event:
            if self.level == 0:
                return ""
            if a.policy in ("jade_instant", "shed_only"):
                return await self.set_level(0, now, "event over, instant release")
            if now - self.last_move >= a.release_dwell_s:      # jade_capacity: one rung at a time
                r = await self.set_level(self.level - 1, now, "event over, graceful release")
                return r if r != "hold_backlog" else "holding backlog (no headroom)"
            return ""

        # Latency guard: premium first.
        p90 = self.premium_p90(now_wall)
        if p90 is not None and p90 > a.slo_ms and self.level > 0 and now - self.last_move >= 5:
            self.guard_until = now + 15
            r = await self.set_level(self.level - 1, now, f"latency guard p90 {p90:.0f} ms")
            return r if r != "hold_backlog" else ""

        over = P > target + a.tol_w
        self.over_since = (self.over_since or now) if over else None
        if (over and now - self.over_since >= 3 and now - self.last_move >= 8
                and self.level < self.max_level and now >= self.guard_until):
            return await self.set_level(self.level + 1, now, f"P {P:.0f} > T {target:.0f}")
        if (self.level > 0 and now - self.last_move >= 15
                and P < target - 1.0 * self.rungs[self.level - 1][1]):
            r = await self.set_level(self.level - 1, now, f"P {P:.0f} << T {target:.0f}")
            return r if r != "hold_backlog" else ""
        return ""


P_INF = 1e9


async def main_async(a):
    rng = random.Random(a.seed)
    os.makedirs(a.out_dir, exist_ok=True)
    trace = load_trace(os.path.expanduser(a.trace))
    signal = load_signal(a.signal)
    ev_s = len(signal) * a.interval_s
    total_s = a.base_s + ev_s + a.post_s
    url = f"http://{a.proxy}/v1/completions"
    clk = Clock()
    rows = RowSink(os.path.join(a.out_dir, "ctrl_requests.csv"), REQ_COLS)
    root = Root(a.out_dir, {"prefill": a.prefill_gpu, "decode": a.decode_gpu}, )
    if a.fake_power:
        root.default_w = {a.prefill_gpu: 400, a.decode_gpu: 400}
        power = FakePower()
    else:
        await root.read_defaults()
        power = NvmlPower([a.prefill_gpu, a.decode_gpu])
    logf = open(os.path.join(a.out_dir, "ctrl_log.csv"), "w", newline="")
    log = csv.writer(logf)
    log.writerow(["t_wall", "t_rel_s", "phase", "price", "cut", "target_w", "p_prefill_w", "p_decode_w",
                  "p_pair_5s_w", "level", "decode_mhz", "prefill_mhz", "admission", "caps", "held", "action"])
    meta = dict(vars(a), signal_len=len(signal), event_s=ev_s, total_s=total_s)

    async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0)) as session:
        await root.reset("controller start")
        await control(session, a.proxy, {"shed": [], "mode": "reject", "note": f"ctrl {a.policy} start"})
        ctrl = Controller(a, session, root, rows)

        # Warm-up (discarded), then the whole run's arrivals, drawn up front (open loop).
        warm, _ = make_specs(1.0, 5.0, time.perf_counter(), rng, trace, a.tier_mix, a.max_prompt, a.max_out, 100, 20000)
        await asyncio.gather(*(one_request(session, url, a.model, s, clk, [], 60) for s in warm[:5]),
                             return_exceptions=True)
        t0 = time.perf_counter() + 2.0
        specs, _ = make_specs(a.rate, total_s, t0, rng, trace, a.tier_mix, a.max_prompt, a.max_out, 100, 20000)
        tasks = [asyncio.create_task(one_request(session, url, a.model, s, clk, rows, a.timeout_s)) for s in specs]
        meta.update(t0_wall=clk.wall(t0), event_start_wall=clk.wall(t0 + a.base_s),
                    event_end_wall=clk.wall(t0 + a.base_s + ev_s), end_wall=clk.wall(t0 + total_s),
                    n_requests=len(specs))
        print(f"[{a.policy}] {len(specs)} requests over {total_s:.0f} s; event {ev_s:.0f} s", flush=True)

        win = collections.deque(maxlen=5)
        base_samples, p_base = [], None
        try:
            await asyncio.sleep(max(0.0, t0 - time.perf_counter()))
            while True:
                now = time.perf_counter(); t = now - t0
                if t >= total_s:
                    break
                pw = power.read(ctrl); win.append(sum(pw)); P = sum(win) / len(win)
                if t < a.base_s:
                    phase, price, cut, target = "base", "", 0.0, None
                    if t >= a.base_s - 30:
                        base_samples.append(sum(pw))
                    action = ""
                else:
                    if p_base is None:
                        p_base = sum(base_samples) / max(1, len(base_samples))
                        meta["p_base_w"] = p_base
                        print(f"[{a.policy}] P_base {p_base:.1f} W", flush=True)
                    i = int((t - a.base_s) // a.interval_s)
                    in_event = i < len(signal)
                    phase = "event" if in_event else "post"
                    price = signal[i] if in_event else ""
                    cut = cut_frac(price, a.price_lo, a.price_hi, a.max_cut) if in_event else 0.0
                    target = p_base * (1 - cut) if cut > 0 else (P_INF if a.policy == "uniform_cap" else p_base)
                    action = await ctrl.step(now, clk.wall(now), P, target, in_event and cut > 0)
                held = await ctrl.held() if ctrl.settings["admission"] == "defer_flex" or "ramp" in (action or "") else 0
                s = ctrl.settings
                log.writerow([f"{clk.wall(now):.3f}", f"{t:.2f}", phase, price, f"{cut:.4f}",
                              "" if target in (None, P_INF) else f"{target:.1f}",
                              f"{pw[0]:.1f}", f"{pw[1]:.1f}", f"{P:.1f}", ctrl.level,
                              s["decode_mhz"] or "", s["prefill_mhz"] or "", s["admission"],
                              "" if not ctrl.caps else ctrl.caps[0], held, action or ""])
                logf.flush()
                if action:
                    print(f"[{a.policy}] t={t:6.1f}s {phase:5s} price={price!s:>6} cut={cut:.2f} "
                          f"P={P:.0f} T={'' if target in (None, P_INF) else round(target)} -> {action}", flush=True)
                await asyncio.sleep(max(0.0, 1.0 - (time.perf_counter() - now)))
            # Let in-flight requests finish, but not forever.
            done, pending = await asyncio.wait(tasks, timeout=a.tail_s)
            for p in pending:
                p.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
        finally:
            await root.reset("controller end (finally)")
            await control(session, a.proxy, {"shed": [], "note": f"ctrl {a.policy} end"})
            with open(os.path.join(a.out_dir, "ctrl_meta.json"), "w") as f:
                json.dump(meta, f, indent=1, default=str)
            rows.close(); logf.close()
    ok = sum(r["status"] == "ok" for r in rows)
    print(f"[{a.policy}] done: {ok}/{len(rows)} ok; wrote {a.out_dir}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--policy", required=True, choices=POLICIES)
    ap.add_argument("--proxy", required=True, help="host:port of the pair's Jade admission proxy")
    ap.add_argument("--model", required=True)
    ap.add_argument("--trace", required=True)
    ap.add_argument("--signal", required=True, help="grid/ercot_*.csv (timestamp_utc, lmp_usd_mwh)")
    ap.add_argument("--rate", type=float, default=16.0, help="steady load, req/s")
    ap.add_argument("--interval-s", type=float, default=15.0, help="seconds per 5-min market interval")
    ap.add_argument("--base-s", type=float, default=90.0)
    ap.add_argument("--post-s", type=float, default=360.0, help="after the signal: release and recovery (a capacity-sized ramp can take minutes)")
    ap.add_argument("--tail-s", type=float, default=120.0)
    ap.add_argument("--price-lo", type=float, default=200.0)
    ap.add_argument("--price-hi", type=float, default=1000.0)
    ap.add_argument("--max-cut", type=float, default=0.40)
    ap.add_argument("--capacity", type=float, default=24.0,
                    help="req/s the pair sustains (9 Dec: knee 24-32); jade_capacity sizes its ramp from it")
    ap.add_argument("--tol-w", type=float, default=5.0)
    ap.add_argument("--release-dwell-s", type=float, default=10.0)
    ap.add_argument("--slo-ms", type=float, default=2000.0, help="premium TTFT p90 guard")
    ap.add_argument("--min-cap-w", type=int, default=100, help="A100 SXM minimum power limit")
    ap.add_argument("--max-cap-w", type=int, default=400)
    ap.add_argument("--prefill-gpu", type=int, default=0)
    ap.add_argument("--decode-gpu", type=int, default=1)
    ap.add_argument("--tier-mix", type=float, nargs=3, default=[1, 1, 1])
    ap.add_argument("--max-prompt", type=int, default=4096)
    ap.add_argument("--max-out", type=int, default=512)
    ap.add_argument("--timeout-s", type=float, default=1500.0, help="client timeout; deferred requests can wait many minutes")
    ap.add_argument("--seed", type=int, default=4650)
    ap.add_argument("--fake-power", action="store_true", help="offline test only")
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    raise_fd_limit()
    asyncio.run(main_async(a))


if __name__ == "__main__":
    main()
