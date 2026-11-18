import json, collections, numpy as np, rp
R=[json.loads(l) for l in open('results.jsonl')]
def comps(N,pairs):
    parent=list(range(N))
    def f(x):
        while parent[x]!=x: parent[x]=parent[parent[x]]; x=parent[x]
        return x
    for a,b in pairs:
        ra,rb=f(a),f(b)
        if ra!=rb: parent[ra]=rb
    return list(collections.Counter(f(q) for q in range(N)).values())
def pred(N,a,s,ctrl='CX'):
    _,_,_,p=rp.make_circuit(N,a,ctrl,s)
    c=comps(N,p); return sum(2*(2**k-k-1) for k in c), max(c)
print("== E12 ==")
tab=collections.defaultdict(list); agree=collections.Counter(); entr=[]
for d in R:
    if d['exp']!='E12' and not (d['exp']=='E3' and d['N'] in (1000,3000)): continue
    if d['exp']!='E12': continue
    E,cm=pred(d['N'],d['alpha'],d['seed'])
    st=d['status']; st='oom' if st.startswith('error') else st
    tab[(d['N'],d['alpha'])].append((st,E,cm,d.get('time_s')))
    pok=E<=300000
    agree[(pok, st)]+=1
    if st=='ok': entr.append((E,d['entries'],cm,d['cmax_nf']))
for k in sorted(tab):
    v=tab[k]; c=collections.Counter(x[0] for x in v)
    print(k, dict(c), 'pred_ok', sum(x[1]<=300000 for x in v),'/',len(v), 'Cmax', sorted(x[2] for x in v), 'tmed_ok', np.median([x[3] for x in v if x[0]=='ok']) if c['ok'] else None)
print(agree)
e=np.array([(a,b) for a,b,_,_ in entr]); print('entries rel err max', np.max(np.abs(e[:,1]-e[:,0])/e[:,0]), 'cmax equal', all(x[2]==x[3] for x in entr), len(entr))
print("== E3 ==")
for d in sorted([d for d in R if d['exp']=='E3'], key=lambda d:(d['alpha'],d['N'],d['seed'])):
    print(d['alpha'],d['N'],d['seed'],d['status'],round(d['time_s'],1),'x',round(d['t_x_controlada'],1),'sw',round(d['t_intercambio'],1),'blk',round(d['t_bloque'],1),'suf',round(d['t_sufijo'],1),'rz',round(d.get('t_rz_probe_per_gate',0)*1e3,2),'ms E',d['entries'],'C',d['cmax_nf'],'rss',round(d['maxrss_mb']))
print("== E4 ==")
g=collections.defaultdict(list)
for d in R:
    if d['exp']=='E4' or (d['exp']=='E12' and d['N']==1000 and d['alpha'] in (0.1,0.2,0.3) and d['seed']<5):
        g[(d.get('ctrl','CX'),d['alpha'])].append(d)
for k in sorted(g):
    v=g[k]; print(k, collections.Counter(x['status'] for x in v), 'time med',round(np.median([x['time_s'] for x in v]),2), 'E med', np.median([x['entries'] for x in v]), 'C', [x['cmax_nf'] for x in v],[x['cmax_graph'] for x in v], 'paths', {p:int(np.sum([x['n_'+p] for x in v])) for p in rp.PATHS})
print("== E6 ==")
for d in R:
    if d['exp']=='E6': print(d['N'],d['seed'],d['status'],round(d['time_s'],1),d.get('inv_entries'),d.get('inv_max_amp_err_rad'),d.get('inv_max_phase_err_rad'),d['cmax_nf'])
