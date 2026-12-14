# attribute host HIP API time (memcpy/sync) to the preceding kernel launch name (context), steps 2-40
import csv,sys,collections
d=sys.argv[1]; st=[float(l.split()[-3]) for l in open(sys.argv[2]) if 'Timing for main' in l]
def kn(n):
  n=n.replace('(anonymous namespace)::','')
  if n.startswith('void '): n=n[5:]
  return n.split('(')[0].split('<')[0]
kc={}; end=0
for r in csv.DictReader(open(d+'/r_kernel_trace.csv')): kc[r['Correlation_Id']]=kn(r['Kernel_Name']); end=max(end,int(r['End_Timestamp']))
t0=end-int(sum(st[1:])*1e9)
A=sorted((int(r['Start_Timestamp']),int(r['End_Timestamp']),r['Function'],r['Correlation_Id']) for r in csv.DictReader(open(d+'/r_hip_api_trace.csv')))
last='?'; agg=collections.defaultdict(lambda:[0,0.0]); gapagg=collections.defaultdict(lambda:[0,0.0]); prev_end=None; prevf_ctx='?'
for s,e,f,c in A:
  if s<t0: last=kc.get(c,last) if f=='hipLaunchKernel' else last; prev_end=e; continue
  if prev_end is not None:
    g=s-prev_end
    if g>0: gapagg[(prevf_ctx,f)][0]+=1; gapagg[(prevf_ctx,f)][1]+=g/1e9
  if f=='hipLaunchKernel': last=kc.get(c,last)
  elif f.startswith('hipMemcpy') or 'Synchronize' in f:
    agg[(last,f)][0]+=1; agg[(last,f)][1]+=(e-s)/1e9
  prev_end=e; prevf_ctx=last
print("host HIP memcpy/sync time by preceding-kernel context (top 25):")
for k,v in sorted(agg.items(),key=lambda x:-x[1][1])[:25]: print(f"  {k[0]:28s} {k[1]:22s} n={v[0]:6d} t={v[1]:.3f}s")
print("host time between HIP API calls (Fortran/MPI), by last-launched-kernel context and next call (top 30):")
for k,v in sorted(gapagg.items(),key=lambda x:-x[1][1])[:30]: print(f"  after {k[0]:28s} before {k[1]:22s} n={v[0]:6d} t={v[1]:.3f}s")
print("total gap", sum(v[1] for v in gapagg.values()))
