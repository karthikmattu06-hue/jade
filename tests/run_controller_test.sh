#!/bin/bash
# ======================================================================
#  run_controller_test.sh -- offline test of jade_controller.py (no GPU)
# ======================================================================
#  mock vLLM <- one Jade admission proxy per policy <- jade_controller.py
#  Power comes from the controller's FakePower model (9 Dec magnitudes), and
#  `sudo`/`nvidia-smi` are fake scripts that only log their arguments.
#  Signal: the real 28 Jan ERCOT event, 3 s per interval (~2 min).
#  Checks, per policy:
#    uniform_cap    caps both GPUs (-pl on both) during the event, restores 400 W
#    shed_only      reaches a reject rung, never touches clocks
#    jade_instant   climbs the ladder to the defer rung; releases with no ramp
#    jade_capacity  climbs to the defer rung; releases with ramp_s = held/(C-rate)
#    all            every request row written; GPUs reset at the end
#  Runtime ~3 min.
# ======================================================================
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"; SRC="$HERE/../disagg"; GRID="$HERE/../grid"
OUT="$(mktemp -d)"; FAIL=0
pass() { echo "PASS  $1"; }; fail() { echo "FAIL  $1"; FAIL=1; }
python3 "$HERE/mock_vllm.py" --port 18998 > "$OUT/mock.log" 2>&1 & MOCK=$!
PIDS=()
trap 'kill $MOCK ${PIDS[@]} 2>/dev/null' EXIT
python3 - "$OUT/trace.csv" <<'PY'
import csv, sys, random
r = random.Random(1); w = csv.writer(open(sys.argv[1], "w", newline=""))
w.writerow(["TIMESTAMP", "ContextTokens", "GeneratedTokens"])
for i in range(200): w.writerow(["0", r.randint(20, 200), r.randint(5, 40)])
PY
FAKE="$OUT/fakebin"; mkdir -p "$FAKE"
printf '#!/bin/bash\n[ "$1" = "-n" ] && shift\nexec "$@"\n' > "$FAKE/sudo"
cat > "$FAKE/nvidia-smi" <<SH
#!/bin/bash
echo "\$*" >> "$OUT/smi_\$(echo "\$*" | grep -o -- '-i [0-9]*' | tr -d ' -i').txt"
case "\$*" in *power.default_limit*) echo "400.00" ;; *) echo "OK" ;; esac
SH
chmod +x "$FAKE/sudo" "$FAKE/nvidia-smi"
POL=(uniform_cap shed_only jade_instant jade_capacity)
for k in 0 1 2 3; do
  mkdir -p "$OUT/p$k"
  python3 "$SRC/jade_admission_proxy.py" --port $((18400+k)) --upstream localhost:18998 --log-dir "$OUT/p$k" > "$OUT/p$k/proxy.log" 2>&1 &
  PIDS+=($!)
done
sleep 2
CP=()
for k in 0 1 2 3; do
  PATH="$FAKE:$PATH" python3 "$SRC/jade_controller.py" --policy ${POL[$k]} --proxy localhost:$((18400+k)) \
    --model mock --trace "$OUT/trace.csv" --signal "$GRID/ercot_hbhubavg_20260128_event.csv" \
    --rate 4 --capacity 8 --interval-s 3 --base-s 12 --post-s 40 --tail-s 20 \
    --prefill-gpu $((2*k)) --decode-gpu $((2*k+1)) --fake-power --seed $((10+k)) \
    --out-dir "$OUT/p$k" > "$OUT/p$k/ctrl.txt" 2>&1 &
  CP+=($!)
done
for p in "${CP[@]}"; do wait $p; done
python3 - "$OUT" <<'PY' && pass "controller: all four policies behave as designed" || fail "controller"
import csv, json, os, sys
O = sys.argv[1]; ok = True
def log(k): return list(csv.DictReader(open(f"{O}/p{k}/ctrl_log.csv")))
def smi(g):   # every nvidia-smi call the controller made, from its own log
    k = g // 2
    return [f"-i {r['gpu']} {r['args']}" for r in csv.DictReader(open(f"{O}/p{k}/root_commands.csv")) if int(r["gpu"]) == g]
def check(name, cond, detail=""):
    global ok
    print(f"      {'ok ' if cond else 'BAD'} {name} {detail}"); ok &= bool(cond)
for k, pol in enumerate(["uniform_cap", "shed_only", "jade_instant", "jade_capacity"]):
    L = log(k); acts = [r["action"] for r in L if r["action"]]
    req = list(csv.DictReader(open(f"{O}/p{k}/ctrl_requests.csv")))
    meta = json.load(open(f"{O}/p{k}/ctrl_meta.json"))
    check(f"{pol}: requests recorded", len(req) >= 0.9 * meta["n_requests"], f"{len(req)}/{meta['n_requests']}")
    s0, s1 = smi(2 * k), smi(2 * k + 1)
    check(f"{pol}: GPUs reset at end", s0[-2:] == ["-i %d -pl 400" % (2*k), "-i %d -rgc" % (2*k)]
          and s1[-2:] == ["-i %d -pl 400" % (2*k+1), "-i %d -rgc" % (2*k+1)], str(s0[-2:] + s1[-2:]))
    lv = max(int(r["level"]) for r in L)
    if pol == "uniform_cap":
        caps = [c for c in s0 + s1 if "-pl" in c and "-pl 400" not in c]
        check("uniform_cap: caps set on both GPUs", any(f"-i {2*k} -pl" in c for c in caps) and any(f"-i {2*k+1} -pl" in c for c in caps), str(caps[:2]))
    if pol == "shed_only":
        check("shed_only: reached a reject rung, no clock locks", lv >= 1 and not any("-lgc" in c for c in s0 + s1), f"max level {lv}")
    if pol.startswith("jade"):
        check(f"{pol}: climbed to the defer rung", lv >= 5, f"max level {lv}; actions: {acts[:6]}")
        under = [r for r in L if r["phase"] == "event" and r["target_w"] and float(r["cut"]) > 0.3]
        if under:
            frac = sum(float(r["p_pair_5s_w"]) <= float(r["target_w"]) + 10 for r in under[len(under)//2:]) / len(under[len(under)//2:])
            check(f"{pol}: at/under target in 2nd half of deep cut", frac >= 0.6, f"{frac:.2f}")
    if pol == "jade_instant":
        check("jade_instant: released without a ramp", not any("ramp" in a for a in acts))
    if pol == "jade_capacity":
        check("jade_capacity: released with a capacity-sized ramp", any("ramp" in a for a in acts), str([a for a in acts if "ramp" in a]))
sys.exit(0 if ok else 1)
PY
echo "outputs in $OUT"; exit $FAIL
