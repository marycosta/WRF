#!/usr/bin/env python3
"""Per-routine CPU vs GPU table from wrf_timers.*.txt (gpu/timers.hip) + rsl timing lines.
Usage: ana_cmp.py [cmpdir]. Times = mean over ranks of exclusive seconds per 1h run (40 steps).
Runs used: run_cpu8_tim{1,2}, run_cpu56_tim{1,2}, run_gpu_tim{1,2} (min of reps per routine)."""
import glob, os, re, sys, collections
C = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__))

def load(run):
    files = sorted(glob.glob(os.path.join(C, run, 'wrf_timers.*.txt')))
    acc = collections.defaultdict(lambda: [0, 0.0, 0.0])
    for f in files:
        for l in open(f):
            if l.startswith('#'): continue
            n, c, i, e = l.split()
            a = acc[n]; a[0] += int(c); a[1] += float(i); a[2] += float(e)
    nr = len(files)
    return {k: (v[0] / nr, v[1] / nr, v[2] / nr) for k, v in acc.items()}, nr

def rsl(run):
    f = os.path.join(C, run, 'rsl.error.0000')
    if not os.path.exists(f): return {}
    main, wr, proc = [], 0.0, 0.0
    for l in open(f):
        m = re.search(r'Timing for (main|Writing|processing)\b.*?:\s+([\d.]+) elapsed', l)
        if not m: continue
        if m.group(1) == 'main': main.append(float(m.group(2)))
        elif m.group(1) == 'Writing': wr += float(m.group(2))
        else: proc += float(m.group(2))
    return dict(main=sum(main), step1=main[0] if main else 0, rest=sum(main[1:]), nsteps=len(main),
                write=wr, init_read=proc)

CAT = [
 ('dyn: advection', r'^advect_'),
 ('dyn: small_step/advance_*', r'^(small_step_|advance_|calc_p_rho$|calc_coef_w|sumflux|calc_mu_uv|calc_alt|calc_php|calc_ww_cp|calc_cq|calc_p_rho_phi|ww_split|calc_mut_new)'),
 ('dyn: diffusion (hdiff/km/vdiff)', r'(diffusion|deform|_km$|diff_metrics)'),
 ('dyn: rk_update/addtend', r'^(rk_update|rk_addtend|q_diabatic|update_th_phy)'),
 ('dyn: bc (phys+spec bdy)', r'(bc[23]d$|bdy|set_w_surface|zero_grad)'),
 ('dyn: other kernels', r'^(couple_momentum|calculate_full|zero_tend|pg_buoy_w|diagnose_w|horizontal_pressure_gradient|coriolis|rhs_ph|w_damp|curvature|rk_rayleigh|mass_weight|set_tend|perturbation_coriolis|theta_relax|held_suarez|bound_)'),
 ('phys: wsm6', r'^wsm6'),
 ('phys: rrtmg_lw core', r'^rrtmg_lw_core'), ('phys: rrtmg_lw mcica', r'^rrtmg_lw_mcica'),
 ('phys: rrtmg_sw core', r'^rrtmg_sw_core'), ('phys: rrtmg_sw mcica', r'^rrtmg_sw_mcica'),
 ('phys: rrtmg host column prep (lw+sw)', r'^ra_rrtmg_(lw|sw)_total'),
 ('phys: ysu (+uv prep)', r'^(ysu|pbl_uv_prep)'), ('phys: sfclayrev (+uv prep)', r'^(sfclayrev|sfc_uv_prep)'),
 ('phys: noah', r'^noah'), ('phys: gwdo', r'^gwdo'),
 ('phys: phy_prep/tend/moist prep', r'^(phy_prep|calculate_phy_tend|conv_t_tendf|moist_physics)'),
 ('MPI/halo exchange', r'^halo_exch'), ('halo pack (host)', r'^halo_pack'),
 ('host glue: radiation_driver', r'^radiation_driver$'), ('host glue: surface_driver', r'^surface_driver$'),
 ('host glue: pbl_driver', r'^pbl_driver$'), ('host glue: microphysics_driver', r'^microphysics_driver$'),
 ('host glue: first_rk_step_part1/2', r'^first_rk_step_part'), ('host glue: rk_tendency', r'^rk_tendency$'),
 ('host glue: solve_em rest', r'^solve_em$'),
]
def cat(n):
    for c, p in CAT:
        if re.search(p, n): return c
    return 'other: ' + n

def table(runs):
    data = {}
    for k, rr in runs.items():
        best = None
        per = []
        for r in rr:
            if os.path.isdir(os.path.join(C, r)):
                d, nr = load(r); per.append((d, rsl(r)))
        data[k] = per
    cats = collections.OrderedDict((c, {}) for c, _ in CAT)
    names = collections.defaultdict(dict)
    tot = {}
    for k, per in data.items():
        # per-category min over reps
        cv = collections.defaultdict(list); nv = collections.defaultdict(list)
        for d, r in per:
            cc = collections.defaultdict(float)
            for n, (calls, inc, exc) in d.items():
                cc[cat(n)] += exc; nv[n].append((exc, calls))
            for c in set(cc) | set(cats): cv[c].append(cc.get(c, 0.0))
        for c, v in cv.items(): cats.setdefault(c, {})[k] = min(v)
        for n, v in nv.items(): names[n][k] = min(v)
        tot[k] = dict(solve=min(d.get('solve_em', (0, 0, 0))[1] for d, _ in per),
                      main=min(r.get('main', 0) for _, r in per), rest=min(r.get('rest', 0) for _, r in per),
                      step1=min(r.get('step1', 0) for _, r in per), write=min(r.get('write', 0) for _, r in per),
                      init=min(r.get('init_read', 0) for _, r in per))
    return cats, names, tot

if __name__ == '__main__':
    timed = {'CPU8': ['run_cpu8_tim1', 'run_cpu8_tim2'], 'CPU56': ['run_cpu56_tim1', 'run_cpu56_tim2'],
             'GPU8': ['run_gpu_tim1', 'run_gpu_tim2']}
    cats, names, tot = table(timed)
    K = list(timed)
    print('Per-category exclusive time, mean over ranks, min of 2 reps, 1h Dorian (40 steps) [s]')
    print('%-38s %8s %8s %8s %9s %9s %7s %7s' % ('category', *K, 'GPU/C8x', 'GPU/C56x', '%C56', '%GPU'))
    s = {k: sum(v.get(k, 0) for v in cats.values()) for k in K}
    for c, v in cats.items():
        if all(v.get(k, 0) < 1e-4 for k in K): continue
        a, b, g = (v.get(k, 0) for k in K)
        sp = lambda x: ('%9.2f' % (x / g)) if g > 1e-6 else '      inf'
        print('%-38s %8.3f %8.3f %8.3f %s %s %6.1f%% %6.1f%%' % (c[:38], a, b, g, sp(a), sp(b), 100 * b / s['CPU56'], 100 * g / s['GPU8']))
    print('%-38s %8.3f %8.3f %8.3f %9.2f %9.2f' % ('SUM timed (= solve_em incl)', s['CPU8'], s['CPU56'], s['GPU8'], s['CPU8'] / s['GPU8'], s['CPU56'] / s['GPU8']))
    print()
    for k in K: print(k, 'rsl rank0:', {a: round(b, 3) for a, b in tot[k].items()})
    print('\nPer-routine (exclusive s, calls/rank) top by CPU56:')
    print('%-30s %10s %10s %10s %8s %8s %8s' % ('name', *K, 'C8/G', 'C56/G', 'callsG'))
    for n, v in sorted(names.items(), key=lambda x: -x[1].get('CPU56', (0, 0))[0]):
        a, b, g = (v.get(k, (0, 0))[0] for k in K)
        if max(a, b, g) < 2e-3: continue
        print('%-30s %10.4f %10.4f %10.4f %8.2f %8.2f %8d' % (n, a, b, g, a / g if g else 0, b / g if g else 0, v.get('GPU8', (0, 0))[1]))
    print('\nUntimed overhead check (sum Timing for main, rank0, s):')
    for r in sorted(glob.glob(os.path.join(C, 'run_*'))):
        x = rsl(os.path.basename(r))
        if x: print('  %-16s main %7.3f step1 %6.3f steps2-40 %7.3f write %6.3f init(read) %6.3f' % (os.path.basename(r), x['main'], x['step1'], x['rest'], x['write'], x['init_read']))
