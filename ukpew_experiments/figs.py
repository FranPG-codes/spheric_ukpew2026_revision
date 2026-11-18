import json, collections, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
import rp
B,O,A='#2a78d6','#eb6834','#1baf7a'; INK='#333333'; GRID='#e4e4e0'
plt.rcParams.update({'font.size':8,'axes.edgecolor':'#888','axes.linewidth':0.6,'xtick.color':INK,'ytick.color':INK,
  'axes.labelcolor':INK,'legend.frameon':False,'lines.linewidth':1.5,'font.family':'serif'})
R=[json.loads(l) for l in open('results.jsonl')]; mc=json.load(open('mc.json'))
def comps(N,pairs):
    parent=list(range(N))
    def f(x):
        while parent[x]!=x: parent[x]=parent[parent[x]]; x=parent[x]
        return x
    for a,b in pairs:
        ra,rb=f(a),f(b)
        if ra!=rb: parent[ra]=rb
    return list(collections.Counter(f(q) for q in range(N)).values())
# ---- Fig feasibility + entries
fig,ax=plt.subplots(1,2,figsize=(6.3,2.4))
for N,c,m in ((1000,B,'o'),(3000,O,'s')):
    xs=sorted(float(k.split('_')[2]) for k in mc if k.startswith(f'curve_{N}_'))
    ax[0].plot(xs,[mc[f'curve_{N}_{x}'] for x in xs],color=c,lw=1.2,label=f'model, $N={N}$')
    g=collections.defaultdict(list)
    for d in R:
        if d['exp']=='E12' and d['N']==N: g[d['alpha']].append(d['status']=='ok')
    a=sorted(g); ax[0].plot(a,[np.mean(g[x]) for x in a],m,color=c,ms=4.5,mfc='white',mew=1.2,label=f'measured, $N={N}$')
ax[0].set_xlabel(r'$\alpha=M/N$'); ax[0].set_ylabel('fraction of circuits completed')
ax[0].axvline(0.2,color='#999',lw=0.6,ls=':'); ax[0].set_ylim(-0.03,1.05)
ax[0].legend(fontsize=6.5,loc='lower left'); ax[0].set_title('(a) feasibility frontier',fontsize=8)
for N,c,m in ((1000,B,'o'),(3000,O,'s')):
    P=[];M=[]
    for d in R:
        if d['exp']=='E12' and d['N']==N and d['status']=='ok':
            _,_,_,p=rp.make_circuit(N,d['alpha'],'CX',d['seed'])
            P.append(sum(2*(2**k-k-1) for k in comps(N,p))); M.append(d['entries'])
    ax[1].loglog(P,M,m,color=c,ms=4,mfc='white',mew=1.1,label=f'$N={N}$')
lim=[1e2,5e5]; ax[1].plot(lim,lim,color='#999',lw=0.8,zorder=0,label='$y=x$')
ax[1].set_xlabel('predicted entries, Eq. (5)'); ax[1].set_ylabel('measured NF entries $E$')
ax[1].legend(fontsize=6.5); ax[1].set_title('(b) memory model (completed runs)',fontsize=8)
for a in ax: a.grid(color=GRID,lw=0.5); a.set_axisbelow(True)
fig.tight_layout(); fig.savefig('fig_model.pdf'); fig.savefig('fig_model.png',dpi=150)
# ---- Fig scaling
fig,ax=plt.subplots(1,2,figsize=(6.3,2.4))
for al,c,m in ((0.1,B,'o'),(0.2,O,'s')):
    g=collections.defaultdict(list)
    for d in R:
        if d['exp']=='E3' and d['alpha']==al: g[d['N']].append(d)
    Ns=sorted(g); T=[np.median([x['time_s'] for x in g[n]]) for n in Ns]
    lo=[T[i]-min(x['time_s'] for x in g[n]) for i,n in enumerate(Ns)]; hi=[max(x['time_s'] for x in g[n])-T[i] for i,n in enumerate(Ns)]
    ax[0].errorbar(Ns,T,yerr=[lo,hi],fmt=m+'-',color=c,ms=4,mfc='white',mew=1.1,capsize=2,lw=1.3,label=fr'total, $\alpha={al}$')
    S=[np.median([x['t_intercambio'] for x in g[n]]) for n in Ns]
    ax[0].plot(Ns,S,m+'--',color=c,ms=3,lw=1,alpha=0.8,label=fr'backward CNOT, $\alpha={al}$')
    Z=[np.median([x['t_rz_probe_per_gate'] for x in g[n]])*1e3 for n in Ns]
    ax[1].plot(Ns,Z,m+'-',color=c,ms=4,mfc='white',mew=1.1,label=fr'$\alpha={al}$')
n=np.array([500,10000]); ax[0].plot(n,0.6*(n/500)**2,color='#999',lw=0.8,ls=':',label='$\\propto N^2$')
ax[1].plot(n,1.0*(n/500),color='#999',lw=0.8,ls=':',label='$\\propto N$')
for a in ax: a.set_xscale('log'); a.set_yscale('log'); a.set_xlabel('qubits $N$'); a.grid(color=GRID,lw=0.5,which='major'); a.set_axisbelow(True)
ax[0].set_ylabel('time (s)'); ax[1].set_ylabel('ms per $R_z$ gate')
ax[0].legend(fontsize=6,loc='upper left'); ax[1].legend(fontsize=6.5,loc='upper left')
ax[0].set_title('(a) circuit time',fontsize=8); ax[1].set_title('(b) bookkeeping cost per gate',fontsize=8)
fig.tight_layout(); fig.savefig('fig_scaling.pdf'); fig.savefig('fig_scaling.png',dpi=150)
# fit exponents
for al in (0.1,0.2):
    g=collections.defaultdict(list)
    for d in R:
        if d['exp']=='E3' and d['alpha']==al: g[d['N']].append(d)
    Ns=np.array(sorted(g)); T=np.array([np.median([x['time_s'] for x in g[n]]) for n in Ns])
    sel=Ns>=1000; print(al,'slope N>=1000', np.polyfit(np.log(Ns[sel]),np.log(T[sel]),1)[0], 'all',np.polyfit(np.log(Ns),np.log(T),1)[0])
    sw=np.array([np.median([x['t_intercambio']/x['time_s'] for x in g[n]]) for n in Ns]); print(' swap share',dict(zip(Ns,sw.round(2))))
    Z=np.array([np.median([x['t_rz_probe_per_gate'] for x in g[n]]) for n in Ns]); print(' rz slope',np.polyfit(np.log(Ns),np.log(Z),1)[0], Z*1e3)
    print(' rss', [max(x['maxrss_mb'] for x in g[n]) for n in Ns])
