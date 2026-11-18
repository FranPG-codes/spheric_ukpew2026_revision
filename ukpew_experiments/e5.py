import json, subprocess, sys
OUT = "e5.jsonl"; TO = 60
Ns = [20, 30, 40, 50, 100, 200, 500, 1000]
with open(OUT, "w") as f: pass
for topo in ["1d", "random"]:
    for sim in ["spheric", "aer_mps", "ddsim"]:
        for seed in range(3):
            dead = False
            for N in Ns:
                kw = dict(sim=sim, N=N, alpha=0.2, topology=topo, seed=seed)
                if dead:
                    d = dict(kw, status="skipped(timeout at smaller N)")
                else:
                    try:
                        r = subprocess.run([sys.executable, "cmp.py", json.dumps(kw)], capture_output=True, text=True, timeout=TO)
                        d = json.loads(r.stdout.strip().splitlines()[-1])
                    except subprocess.TimeoutExpired:
                        d = dict(kw, status="timeout"); dead = True
                    except Exception as e:
                        d = dict(kw, status="error:" + type(e).__name__); dead = True
                with open(OUT, "a") as f: f.write(json.dumps(d) + "\n")
                print(topo, sim, seed, N, d["status"], round(d.get("time_s", -1), 3), d.get("size"), flush=True)
# fidelity checks (small N)
for N in [12, 16, 20]:
    for a in [0.2, 0.5, 1.0]:
        for seed in range(3):
            kw = dict(sim="fid", N=N, alpha=a, topology="random", seed=seed)
            r = subprocess.run([sys.executable, "cmp.py", json.dumps(kw)], capture_output=True, text=True, timeout=600)
            d = json.loads(r.stdout.strip().splitlines()[-1])
            with open(OUT, "a") as f: f.write(json.dumps(d) + "\n")
            print("fid", N, a, seed, d.get("fidelity"), flush=True)
print("ALL DONE", flush=True)
