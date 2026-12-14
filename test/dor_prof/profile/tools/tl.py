# timeline attribution (1us bins) over steps 2-40, per rank; also per-step for rad vs non-rad
import csv,sys,numpy as np
d=sys.argv[1]; rsl=sys.argv[2]
st=[float(l.split()[-3]) for l in open(rsl) if 'Timing for main' in l]
def rd(f,kind):
  out=[]
  for r in csv.DictReader(open(d+'/'+f)): out.append((int(r['Start_Timestamp']),int(r['End_Timestamp']),r.get(kind,'')))
  return out
K=rd('r_kernel_trace.csv','Kernel_Name'); A=rd('r_hip_api_trace.csv','Function'); M=rd('r_memory_copy_trace.csv','Direction')
end=max(e for s,e,_ in K); t0=end-int(sum(st[1:])*1e9); n=(end-t0)//1000+1
def mask(ev,flt=lambda x:True):
  m=np.zeros(n,bool)
  for s,e,x in ev:
    if e<t0 or not flt(x): continue
    a=max(0,(s-t0)//1000); b=min(n,(e-t0)//1000+1); m[a:b]=True
  return m
gk=mask(K); gc=mask(M); gpu=gk|gc
mc=mask(A,lambda f:f.startswith('hipMemcpy')); sy=mask(A,lambda f:'Synchronize' in f); la=mask(A,lambda f:f=='hipLaunchKernel'); oth=mask(A,lambda f:not(f.startswith('hipMemcpy') or 'Synchronize' in f or f=='hipLaunchKernel'))
api=mc|sy|la|oth
T=n/1e6
cats=[('GPU kernel busy',gk),('GPU copy only',gc&~gk),
 ('GPU idle, host in hipMemcpy*',~gpu&mc),('GPU idle, host in *Synchronize',~gpu&sy&~mc),('GPU idle, host in hipLaunchKernel',~gpu&la&~mc&~sy),('GPU idle, host other HIP API',~gpu&oth&~mc&~sy&~la),('GPU idle, host outside HIP (Fortran/MPI)',~gpu&~api)]
print(f"window steps2-40 {T:.3f}s")
for c,m in cats: print(f"  {c:42s} {m.sum()/1e6:7.3f}s {m.sum()/n:6.1%}")
print(f"  [host in hipMemcpy* total incl. overlap {mc.sum()/1e6:.3f}s; GPU busy while host in memcpy {(mc&gpu).sum()/1e6:.3f}s]")
# per step: rad steps 11,21,31 (1-based)
bounds=np.cumsum([0]+st[1:]); 
for lab,idx in (('rad',[10,20,30]),('nonrad',[i for i in range(1,40) if i not in (10,20,30)])):
  tot={c:0 for c,_ in cats}; tt=0
  for i in idx:
    a=int(bounds[i-1]*1e6); b=int(bounds[i]*1e6); tt+=b-a
    for c,m in cats: tot[c]+=m[a:b].sum()
  print(f" {lab} steps n={len(idx)} avg {tt/len(idx)/1e3:.1f} ms:", '; '.join(f"{c.split(',')[-1].strip()} {v/len(idx)/1e3:.1f}" for c,v in tot.items()))
