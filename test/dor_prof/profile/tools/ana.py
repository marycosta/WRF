import csv,sys,collections,re
def kn(n):
  n=n.replace('(anonymous namespace)::','')
  if n.startswith('void '): n=n[5:]
  return n.split('(')[0]
d=sys.argv[1]; rsl=sys.argv[2]
st=[float(l.split()[-3]) for l in open(rsl) if 'Timing for main' in l]
K=[(int(r['Start_Timestamp']),int(r['End_Timestamp']),kn(r['Kernel_Name'])) for r in csv.DictReader(open(d+'/r_kernel_trace.csv'))]
A=[(int(r['Start_Timestamp']),int(r['End_Timestamp']),r['Function']) for r in csv.DictReader(open(d+'/r_hip_api_trace.csv'))]
M=[(int(r['Start_Timestamp']),int(r['End_Timestamp']),r['Direction']) for r in csv.DictReader(open(d+'/r_memory_copy_trace.csv'))]
K.sort(); end=max(e for s,e,n in K)
full=sum(st); w2=sum(st[1:])
for label,t0 in (('steps1-40',end-full*1e9),('steps2-40',end-w2*1e9)):
  k=[x for x in K if x[0]>=t0]; a=[x for x in A if x[0]>=t0]; m=[x for x in M if x[0]>=t0]
  win=(end-t0)/1e9
  # busy union
  busy=0;cs=ce=None
  for s,e,n in sorted(k+[(s,e,'c') for s,e,_ in m]):
    if ce is None or s>ce:
      if ce: busy+=ce-cs
      cs,ce=s,e
    else: ce=max(ce,e)
  busy+=ce-cs
  ksum=sum(e-s for s,e,n in k)/1e9
  print(f"== {label}: window {win:.3f}s  kernels {len(k)} ({len(k)/ (40 if label[5]=='1' else 39):.0f}/step) ksum {ksum:.3f}s  GPU busy(kern+copy union) {busy/1e9:.3f}s idle {1-busy/1e9/win:.1%}")
  c=collections.defaultdict(lambda:[0,0.0])
  for s,e,dr in m: c[dr][0]+=1;c[dr][1]+=(e-s)/1e9
  print(" copies:",{x:(v[0],round(v[1],3)) for x,v in c.items()})
  ap=collections.defaultdict(lambda:[0,0.0])
  for s,e,f in a: ap[f][0]+=1;ap[f][1]+=(e-s)/1e9
  print(" HIP API top by time:")
  for f,v in sorted(ap.items(),key=lambda x:-x[1][1])[:14]: print(f"   {f:32s} n={v[0]:7d} t={v[1]:.3f}s avg={v[1]/v[0]*1e6:.1f}us")
  kp=collections.defaultdict(lambda:[0,0.0])
  for s,e,n in k: kp[n][0]+=1;kp[n][1]+=(e-s)/1e9
  if label=='steps2-40':
    print(" top25 kernels by time:")
    for f,v in sorted(kp.items(),key=lambda x:-x[1][1])[:25]: print(f"   {f:40s} n={v[0]:6d} t={v[1]*1e3:8.1f}ms avg={v[1]/v[0]*1e6:7.1f}us")
    print(" top25 by count:")
    for f,v in sorted(kp.items(),key=lambda x:-x[1][0])[:25]: print(f"   {f:40s} n={v[0]:6d} t={v[1]*1e3:8.1f}ms avg={v[1]/v[0]*1e6:7.1f}us")
    durs=sorted(e-s for s,e,n in k); print(" kernel dur median %.1fus, <10us frac %.0f%%"%(durs[len(durs)//2]/1e3, 100*sum(x<10000 for x in durs)/len(durs)))
    # gaps: idle gaps between consecutive GPU ops
    ev=sorted([(s,e) for s,e,n in k]+[(s,e) for s,e,_ in m]); g=[];ce=ev[0][1]
    for s,e in ev[1:]:
      if s>ce: g.append(s-ce)
      ce=max(ce,e)
    g.sort(); tot=sum(g)
    for lo,hi in ((0,20e3),(20e3,100e3),(100e3,1e6),(1e6,1e12)): print(f"   gaps {lo/1e3:g}-{hi/1e3:g}us: n={sum(lo<=x<hi for x in g)} t={sum(x for x in g if lo<=x<hi)/1e9:.3f}s")
print("step times:", ' '.join(f"{x:.3f}" for x in st))
