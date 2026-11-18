import json, os, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
OUT = "results.jsonl"
jobs = []
def add(exp, **kw): jobs.append((exp, kw))
for a in [0.05,0.1,0.15,0.2,0.25,0.3,0.35,0.4,0.45]:
    for s in range(10): add("E12", N=1000, alpha=a, seed=s, tlimit=300)
for a in [0.1,0.15,0.2,0.25,0.3,0.35,0.4]:
    for s in range(5): add("E12", N=3000, alpha=a, seed=s, tlimit=300)
for N in [500,1000,2000,5000,10000]:
    for a in [0.1,0.2]:
        for s in range(3): add("E3", N=N, alpha=a, seed=s, rz_probe=50, tlimit=900)
for c in ["CZ","CH"]:
    for a in [0.1,0.2,0.3]:
        for s in range(5): add("E4", N=1000, alpha=a, ctrl=c, seed=s, tlimit=300)
for N in [1000,3000]:
    for s in range(3): add("E6", N=N, alpha=0.2, seed=s, inverse=True, tlimit=900)
done = set()
if os.path.exists(OUT):
    for l in open(OUT):
        d = json.loads(l); done.add(d["key"])
todo = [(e, kw) for e, kw in jobs if json.dumps([e, kw], sort_keys=True) not in done]
# larger jobs first
todo.sort(key=lambda j: -j[1]["N"])
print(len(jobs), "jobs,", len(todo), "pending", flush=True)
def work(j):
    e, kw = j
    key = json.dumps([e, kw], sort_keys=True)
    try:
        r = subprocess.run([sys.executable, "rp.py", json.dumps(kw)], capture_output=True, text=True, timeout=kw["tlimit"] + 600)
        d = json.loads(r.stdout.strip().splitlines()[-1])
    except Exception as ex:
        d = dict(kw, status="error:" + type(ex).__name__)
    d["exp"] = e; d["key"] = key
    with open(OUT, "a") as f: f.write(json.dumps(d) + "\n")
    print(e, kw.get("N"), kw.get("alpha"), kw.get("ctrl", "CX"), kw.get("seed"), d.get("status"), round(d.get("time_s", 0), 1), flush=True)
with ThreadPoolExecutor(1) as ex:
    list(ex.map(work, todo))
print("ALL DONE", flush=True)
