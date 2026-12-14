// scalar_bdy.hip -- per-RK-step scalar update and lateral-boundary tendency kernels:
// dyn_em/module_em.F (rk_update_scalar_pd, q_diabatic_add, q_diabatic_subtr),
// share/module_bc.F (relax_bdytend_core, spec_bdytend, flow_dep_bdy),
// dyn_em/module_bc_em.F (mass_weight).
#include "wrf_gpu_protos.h"

#define SB_THREAD_IJ(is, ie, js, je)                    \
  int i = (is) + blockIdx.x * blockDim.x + threadIdx.x; \
  int j = (js) + blockIdx.y * blockDim.y + threadIdx.y; \
  if (i > (ie) || j > (je)) return;
#define SB_LAUNCH(kern, is, ie, js, je, ...)                                                    \
  do {                                                                                        \
    if ((ie) >= (is) && (je) >= (js)) {                                                       \
      hipLaunchKernelGGL(kern, wrf_grid2d(is, ie, js, je), wrf_block2d(), 0, wrf_gpu_stream(), \
                         __VA_ARGS__);                                                        \
      WRF_KERNEL_POST();                                                                      \
    }                                                                                         \
  } while (0)

// generic 3D index for arrays with their own bounds (i fastest)
struct SbIdx {
  int is, ks, js, ni, nk;
  __host__ __device__ SbIdx(int is_, int ie_, int ks_, int ke_, int js_)
      : is(is_), ks(ks_), js(js_), ni(ie_ - is_ + 1), nk(ke_ - ks_ + 1) {}
  __host__ __device__ inline long operator()(int i, int k, int j) const {
    return (long)(i - is) + (long)(k - ks) * ni + (long)(j - js) * ni * nk;
  }
};

// ---------------------------------------------------------------------------------------
// rk_update_scalar_pd: scalar = ((c1*muold+c2)*scalar + dt*tend)/(c1*munew+c2); sc_tend <- 0
// ---------------------------------------------------------------------------------------
__global__ void k_rk_update_scalar_pd(float *scalar, float *sc_tend, const float *c1,
                                      const float *c2, const float *mu_old, const float *mu_new,
                                      const float *mu_base, float dt, int scs, int sce, wrf_dims d,
                                      int ie, int je, int ke, int k_end_spc) {
  SB_THREAD_IJ(d.its, ie, d.jts, je)
  Idx3 x3(d);
  const long ij = Idx2(d)(i, j);
  const long n3 = (long)x3.ni * x3.nk * (d.jme - d.jms + 1);
  const float muold = mu_old[ij] + mu_base[ij];
  const float munew = mu_new[ij] + mu_base[ij];
  for (int im = scs; im <= sce; ++im) {
    float *s = scalar + (long)(im - scs) * n3;
    float *t = sc_tend + (long)(im - scs) * n3;
    for (int k = d.kts; k <= ke; ++k) {
      long ik = x3(i, k, j);
      float tend = 0.f;
      if (k <= k_end_spc) {
        tend = tend + t[ik];
        t[ik] = 0.f;
      }
      s[ik] = ((K1(c1, k, d) * muold + K1(c2, k, d)) * s[ik] + dt * tend) /
              (K1(c1, k, d) * munew + K1(c2, k, d));
    }
  }
}

void rk_update_scalar_pd_hip(const int *scs, const int *sce, float *scalar, float *sc_tend,
                             const float *c1, const float *c2, const float *mu_old,
                             const float *mu_new, const float *mu_base, const int *rk_step,
                             const float *dt, const int *spec_zone, const int *cfl,
                             const wrf_dims *dp) {
  const wrf_dims d = *dp;
  // (the nested/specified i/j_start/_end of the Fortran are not used by this routine)
  int ie = std::min(d.ite, d.ide - 1), je = std::min(d.jte, d.jde - 1), ke = std::min(d.kte, d.kde - 1);
  SB_LAUNCH(k_rk_update_scalar_pd, d.its, ie, d.jts, je, DEV(float, scalar), DEV(float, sc_tend),
            DEV(const float, c1), DEV(const float, c2), DEV(const float, mu_old),
            DEV(const float, mu_new), DEV(const float, mu_base), *dt, *scs, *sce, d, ie, je, ke,
            d.kte - 1);
}

// ---------------------------------------------------------------------------------------
// q_diabatic_add / q_diabatic_subtr (only the P_QV and P_QC species)
// ---------------------------------------------------------------------------------------
__global__ void k_q_diabatic(float *sc, const float *mut, const float *c1, const float *c2,
                             const float *qv_d, const float *qc_d, float dt, int scs, int sce,
                             int p_qv, int p_qc, int add, wrf_dims d, int ie, int je) {
  SB_THREAD_IJ(d.its, ie, d.jts, je)
  Idx3 x3(d);
  const long ij = Idx2(d)(i, j);
  const long n3 = (long)x3.ni * x3.nk * (d.jme - d.jms + 1);
  for (int im = scs; im <= sce; ++im) {
    float *s = sc + (long)(im - scs) * n3;
    for (int q = 0; q < 2; ++q) {
      if (im != (q == 0 ? p_qv : p_qc)) continue;
      const float *qd = (q == 0) ? qv_d : qc_d;
      for (int k = d.kts; k <= d.kte - 1; ++k) {
        long ik = x3(i, k, j);
        if (add)
          s[ik] = s[ik] + qd[ik] * (K1(c1, k, d) * mut[ij] + K1(c2, k, d));
        else
          s[ik] = s[ik] - dt * qd[ik];
      }
    }
  }
}

void q_diabatic_add_hip(const int *scs, const int *sce, const float *dt, const float *mut,
                        const float *c1, const float *c2, const float *qv_diabatic,
                        const float *qc_diabatic, float *scalar_tends, const int *cxi,
                        const wrf_dims *dp) {
  const wrf_dims d = *dp;
  int ie = std::min(d.ite, d.ide - 1), je = std::min(d.jte, d.jde - 1);
  SB_LAUNCH(k_q_diabatic, d.its, ie, d.jts, je, DEV(float, scalar_tends), DEV(const float, mut),
            DEV(const float, c1), DEV(const float, c2), DEV(const float, qv_diabatic),
            DEV(const float, qc_diabatic), *dt, *scs, *sce, cxi[Q_DIABATIC_ADD_X_P_QV],
            cxi[Q_DIABATIC_ADD_X_P_QC], 1, d, ie, je);
}

void q_diabatic_subtr_hip(const int *scs, const int *sce, const float *dt,
                          const float *qv_diabatic, const float *qc_diabatic, float *scalar,
                          const int *cxi, const wrf_dims *dp) {
  const wrf_dims d = *dp;
  int ie = std::min(d.ite, d.ide - 1), je = std::min(d.jte, d.jde - 1);
  SB_LAUNCH(k_q_diabatic, d.its, ie, d.jts, je, DEV(float, scalar), (const float *)nullptr,
            (const float *)nullptr, (const float *)nullptr, DEV(const float, qv_diabatic),
            DEV(const float, qc_diabatic), *dt, *scs, *sce, cxi[Q_DIABATIC_SUBTR_X_P_QV],
            cxi[Q_DIABATIC_SUBTR_X_P_QC], 0, d, ie, je);
}

// ---------------------------------------------------------------------------------------
// Lateral boundary zone geometry (module_bc.F): strips S, N, W, E in Fortran order.
// lo/hi = inner/outer distance range: spec zone uses [0, sz-1], relax zone [sz, rz-1].
// ---------------------------------------------------------------------------------------
struct SbGeom {
  int ibs, ibe, itf, jbs, jbe, jtf, ktf, its, jts, kts, periodic_x;
  int zin, zout;  // strip covers boundary distances zin .. zout-1
};

__host__ inline void sb_bounds(const wrf_dims &d, int var, bool kte_vars, SbGeom &g) {
  char v = (char)var;
  if (v >= 'A' && v <= 'Z') v = v - 'A' + 'a';
  g.ibs = d.ids; g.ibe = d.ide - 1; g.itf = std::min(d.ite, d.ide - 1);
  g.jbs = d.jds; g.jbe = d.jde - 1; g.jtf = std::min(d.jte, d.jde - 1);
  g.ktf = d.kde - 1;
  if (v == 'u') { g.ibe = d.ide; g.itf = std::min(d.ite, d.ide); }
  if (v == 'v') { g.jbe = d.jde; g.jtf = std::min(d.jte, d.jde); }
  if (kte_vars && (v == 'm' || v == 'h')) g.ktf = d.kte;
  g.its = d.its; g.jts = d.jts; g.kts = d.kts;
}

enum { SB_S = 0, SB_N = 1, SB_W = 2, SB_E = 3 };

// is (i,j) in strip r? returns b_dist (>=0) or -1
__device__ inline int sb_in(const SbGeom &g, int r, int i, int j) {
  switch (r) {
    case SB_S:
      if (g.jts - g.jbs < g.zout && j >= std::max(g.jts, g.jbs + g.zin) &&
          j <= std::min(g.jtf, g.jbs + g.zout - 1)) {
        int bd = j - g.jbs, bl = g.periodic_x ? 0 : bd;
        if (i >= std::max(g.its, bl + g.ibs) && i <= std::min(g.itf, g.ibe - bl)) return bd;
      }
      return -1;
    case SB_N:
      if (g.jbe - g.jtf < g.zout && j >= std::max(g.jts, g.jbe - g.zout + 1) &&
          j <= std::min(g.jtf, g.jbe - g.zin)) {
        int bd = g.jbe - j, bl = g.periodic_x ? 0 : bd;
        if (i >= std::max(g.its, bl + g.ibs) && i <= std::min(g.itf, g.ibe - bl)) return bd;
      }
      return -1;
    case SB_W:
      if (!g.periodic_x && g.its - g.ibs < g.zout && i >= std::max(g.its, g.ibs + g.zin) &&
          i <= std::min(g.itf, g.ibs + g.zout - 1)) {
        int bd = i - g.ibs;
        if (j >= std::max(g.jts, bd + g.jbs + 1) && j <= std::min(g.jtf, g.jbe - bd - 1)) return bd;
      }
      return -1;
    default:
      if (!g.periodic_x && g.ibe - g.itf < g.zout && i >= std::max(g.its, g.ibe - g.zout + 1) &&
          i <= std::min(g.itf, g.ibe - g.zin)) {
        int bd = g.ibe - i;
        if (j >= std::max(g.jts, bd + g.jbs + 1) && j <= std::min(g.jtf, g.jbe - bd - 1)) return bd;
      }
      return -1;
  }
}

// boundary arrays: x-strips (jms:jme, kds:kde, w), y-strips (ims:ime, kds:kde, w); b is 1-based
struct SbBdy {
  int ims, jms, kds, ni, nj, nk;
  __device__ inline long y(int i, int k, int b) const {
    return (long)(i - ims) + (long)(k - kds) * ni + (long)(b - 1) * ni * nk;
  }
  __device__ inline long x(int j, int k, int b) const {
    return (long)(j - jms) + (long)(k - kds) * nj + (long)(b - 1) * nj * nk;
  }
};
__host__ inline SbBdy sb_bdy(const wrf_dims &d) {
  SbBdy B;
  B.ims = d.ims; B.jms = d.jms; B.kds = d.kds;
  B.ni = d.ime - d.ims + 1; B.nj = d.jme - d.jms + 1; B.nk = d.kde - d.kds + 1;
  return B;
}

struct BdyArrs {
  const float *xs, *xe, *ys, *ye, *txs, *txe, *tys, *tye;
};

// ---------------------------------------------------------------------------------------
// relax_bdytend_core: relaxation-zone nudging tendency
// ---------------------------------------------------------------------------------------
__global__ void k_relax_bdytend(const float *field, float *ftend, BdyArrs A, const float *fcx,
                                const float *gcx, float dtbc, SbGeom g, SbBdy B, SbIdx xf,
                                wrf_dims d) {
  SB_THREAD_IJ(g.its, g.itf, g.jts, g.jtf)
  Idx3 x3(d);
  for (int r = SB_S; r <= SB_E; ++r) {
    int bd = sb_in(g, r, i, j);
    if (bd < 0) continue;
    const float fc = fcx[bd], gc = gcx[bd];  // fcx(b_dist+1)
    for (int k = g.kts; k <= g.ktf; ++k) {
      float f0, f1, f2, f3, f4;
      if (r == SB_S || r == SB_N) {
        const float *bv = (r == SB_S) ? A.ys : A.ye, *bt = (r == SB_S) ? A.tys : A.tye;
        int im1 = std::max(i - 1, g.ibs), ip1 = std::min(i + 1, g.ibe);
        int jin = (r == SB_S) ? j - 1 : j + 1, jout = (r == SB_S) ? j + 1 : j - 1;
        f0 = bv[B.y(i, k, bd + 1)] + dtbc * bt[B.y(i, k, bd + 1)] - field[xf(i, k, j)];
        f1 = bv[B.y(im1, k, bd + 1)] + dtbc * bt[B.y(im1, k, bd + 1)] - field[xf(im1, k, j)];
        f2 = bv[B.y(ip1, k, bd + 1)] + dtbc * bt[B.y(ip1, k, bd + 1)] - field[xf(ip1, k, j)];
        f3 = bv[B.y(i, k, bd)] + dtbc * bt[B.y(i, k, bd)] - field[xf(i, k, jin)];
        f4 = bv[B.y(i, k, bd + 2)] + dtbc * bt[B.y(i, k, bd + 2)] - field[xf(i, k, jout)];
      } else {
        const float *bv = (r == SB_W) ? A.xs : A.xe, *bt = (r == SB_W) ? A.txs : A.txe;
        int iin = (r == SB_W) ? i - 1 : i + 1, iout = (r == SB_W) ? i + 1 : i - 1;
        f0 = bv[B.x(j, k, bd + 1)] + dtbc * bt[B.x(j, k, bd + 1)] - field[xf(i, k, j)];
        f1 = bv[B.x(j - 1, k, bd + 1)] + dtbc * bt[B.x(j - 1, k, bd + 1)] - field[xf(i, k, j - 1)];
        f2 = bv[B.x(j + 1, k, bd + 1)] + dtbc * bt[B.x(j + 1, k, bd + 1)] - field[xf(i, k, j + 1)];
        f3 = bv[B.x(j, k, bd)] + dtbc * bt[B.x(j, k, bd)] - field[xf(iin, k, j)];
        f4 = bv[B.x(j, k, bd + 2)] + dtbc * bt[B.x(j, k, bd + 2)] - field[xf(iout, k, j)];
      }
      long ik = x3(i, k, j);
      ftend[ik] = ftend[ik] + fc * f0 - gc * (f1 + f2 + f3 + f4 - 4.f * f0);
    }
  }
}

void relax_bdytend_core_hip(const float *field, float *field_tend, const float *field_bdy_xs,
                            const float *field_bdy_xe, const float *field_bdy_ys,
                            const float *field_bdy_ye, const float *field_bdy_tend_xs,
                            const float *field_bdy_tend_xe, const float *field_bdy_tend_ys,
                            const float *field_bdy_tend_ye, const int *variable_in,
                            const int *spec_bdy_width, const int *spec_zone,
                            const int *relax_zone, const float *dtbc, const float *fcx,
                            const float *gcx, const int *ips, const int *ipe, const int *jps,
                            const int *jpe, const int *kps, const int *kpe, const int *ixs,
                            const int *ixe, const int *jxs, const int *jxe, const int *kxs,
                            const int *kxe, const int *cfl, const wrf_dims *dp) {
  const wrf_dims d = *dp;
  SbGeom g;
  sb_bounds(d, *variable_in, true, g);
  g.periodic_x = cfl[RELAX_BDYTEND_CORE_PERIODIC_X];
  g.zin = *spec_zone;
  g.zout = *relax_zone;
  BdyArrs A = {DEV(const float, field_bdy_xs),      DEV(const float, field_bdy_xe),
               DEV(const float, field_bdy_ys),      DEV(const float, field_bdy_ye),
               DEV(const float, field_bdy_tend_xs), DEV(const float, field_bdy_tend_xe),
               DEV(const float, field_bdy_tend_ys), DEV(const float, field_bdy_tend_ye)};
  SbIdx xf(*ixs, *ixe, *kxs, *kxe, *jxs);
  SB_LAUNCH(k_relax_bdytend, g.its, g.itf, g.jts, g.jtf, DEV(const float, field),
            DEV(float, field_tend), A, DEV(const float, fcx), DEV(const float, gcx), *dtbc, g,
            sb_bdy(d), xf, d);
}

// ---------------------------------------------------------------------------------------
// spec_bdytend: specified-zone tendency = boundary tendency
// ---------------------------------------------------------------------------------------
__global__ void k_spec_bdytend(float *ftend, BdyArrs A, SbGeom g, SbBdy B, wrf_dims d) {
  SB_THREAD_IJ(g.its, g.itf, g.jts, g.jtf)
  Idx3 x3(d);
  for (int r = SB_S; r <= SB_E; ++r) {
    int bd = sb_in(g, r, i, j);
    if (bd < 0) continue;
    for (int k = g.kts; k <= g.ktf; ++k) {
      float v;
      if (r == SB_S) v = A.tys[B.y(i, k, bd + 1)];
      else if (r == SB_N) v = A.tye[B.y(i, k, bd + 1)];
      else if (r == SB_W) v = A.txs[B.x(j, k, bd + 1)];
      else v = A.txe[B.x(j, k, bd + 1)];
      ftend[x3(i, k, j)] = v;
    }
  }
}

void spec_bdytend_hip(float *field_tend, const float *field_bdy_xs, const float *field_bdy_xe,
                      const float *field_bdy_ys, const float *field_bdy_ye,
                      const float *field_bdy_tend_xs, const float *field_bdy_tend_xe,
                      const float *field_bdy_tend_ys, const float *field_bdy_tend_ye,
                      const int *variable_in, const int *spec_bdy_width, const int *spec_zone,
                      const int *ips, const int *ipe, const int *jps, const int *jpe,
                      const int *kps, const int *kpe, const int *cfl, const wrf_dims *dp) {
  const wrf_dims d = *dp;
  SbGeom g;
  sb_bounds(d, *variable_in, true, g);
  g.periodic_x = cfl[SPEC_BDYTEND_PERIODIC_X];
  g.zin = 0;
  g.zout = *spec_zone;
  BdyArrs A = {nullptr, nullptr, nullptr, nullptr,
               DEV(const float, field_bdy_tend_xs), DEV(const float, field_bdy_tend_xe),
               DEV(const float, field_bdy_tend_ys), DEV(const float, field_bdy_tend_ye)};
  SB_LAUNCH(k_spec_bdytend, g.its, g.itf, g.jts, g.jtf, DEV(float, field_tend), A, g, sb_bdy(d), d);
}

// ---------------------------------------------------------------------------------------
// flow_dep_bdy: inflow -> 0, outflow -> zero gradient from the first interior row/column.
// Sources are never inside a strip, so there is no read/write race.
// ---------------------------------------------------------------------------------------
__global__ void k_flow_dep_bdy(float *field, const float *u, const float *v, SbGeom g, int sz,
                               wrf_dims d) {
  SB_THREAD_IJ(g.its, g.itf, g.jts, g.jtf)
  Idx3 x3(d);
  for (int r = SB_S; r <= SB_E; ++r) {
    int bd = sb_in(g, r, i, j);
    if (bd < 0) continue;
    for (int k = g.kts; k <= g.ktf; ++k) {
      long ik = x3(i, k, j);
      float val;
      if (r == SB_S || r == SB_N) {
        int ii = std::min(std::max(i, g.ibs + sz), g.ibe - sz);
        if (g.periodic_x) ii = i;
        bool out = (r == SB_S) ? (v[ik] < 0.f) : (v[x3(i, k, j + 1)] > 0.f);
        int js = (r == SB_S) ? g.jbs + sz : g.jbe - sz;
        val = out ? field[x3(ii, k, js)] : 0.f;
      } else {
        int jj = std::min(std::max(j, g.jbs + sz), g.jbe - sz);
        bool out = (r == SB_W) ? (u[ik] < 0.f) : (u[x3(i + 1, k, j)] > 0.f);
        int is = (r == SB_W) ? g.ibs + sz : g.ibe - sz;
        val = out ? field[x3(is, k, jj)] : 0.f;
      }
      field[ik] = val;
    }
  }
}

void flow_dep_bdy_hip(float *field, const float *u, const float *v, const int *spec_zone,
                      const int *ips, const int *ipe, const int *jps, const int *jpe,
                      const int *kps, const int *kpe, const int *cfl, const wrf_dims *dp) {
  const wrf_dims d = *dp;
  SbGeom g;
  sb_bounds(d, 't', false, g);  // flow_dep_bdy: mass-point bounds, ktf = kde-1
  g.periodic_x = cfl[FLOW_DEP_BDY_PERIODIC_X];
  g.zin = 0;
  g.zout = *spec_zone;
  SB_LAUNCH(k_flow_dep_bdy, g.its, g.itf, g.jts, g.jtf, DEV(float, field), DEV(const float, u),
            DEV(const float, v), g, *spec_zone, d);
}

// ---------------------------------------------------------------------------------------
// mass_weight: rfield = field*(c1*mut+c2) over the given tile range (rfield has own bounds)
// ---------------------------------------------------------------------------------------
__global__ void k_mass_weight(const float *field, const float *mut, float *rfield,
                              const float *c1, const float *c2, SbIdx xr, wrf_dims d) {
  SB_THREAD_IJ(d.its, d.ite, d.jts, d.jte)
  Idx3 x3(d);
  const float m = mut[Idx2(d)(i, j)];
  for (int k = d.kts; k <= d.kte; ++k)
    rfield[xr(i, k, j)] = field[x3(i, k, j)] * (K1(c1, k, d) * m + K1(c2, k, d));
}

void mass_weight_hip(const float *field, const float *mut, float *rfield, const float *c1,
                     const float *c2, const int *irs, const int *ire, const int *jrs,
                     const int *jre, const int *krs, const int *kre, const wrf_dims *dp) {
  const wrf_dims d = *dp;
  SbIdx xr(*irs, *ire, *krs, *kre, *jrs);
  SB_LAUNCH(k_mass_weight, d.its, d.ite, d.jts, d.jte, DEV(const float, field),
            DEV(const float, mut), DEV(float, rfield), DEV(const float, c1), DEV(const float, c2),
            xr, d);
}

// ---------------------------------------------------------------------------------------
// rk_update_scalar (non-pd advection): scalar_2 = ((c1*muold+c2)*scalar_1 + dt*tend)/(c1*munew+c2)
// with tend = advect_tend*msfty (interior, outside the spec zone) + sc_tend. On rk_step 1,
// scalar_1 <- scalar_2 first. The CORDEX advh_t/advz_t accumulation is not ported (gpu_if).
// ---------------------------------------------------------------------------------------
__global__ void k_rk_update_scalar(float *s1, float *s2, const float *sc_tend, const float *adv,
                                   const float *msfty, const float *c1, const float *c2,
                                   const float *mu_old, const float *mu_new, const float *mu_base,
                                   float dt, int first, int scs, int sce, wrf_dims d, int ie, int je,
                                   int ke, int is_in, int ie_in, int js_in, int je_in, int ke_in) {
  SB_THREAD_IJ(d.its, ie, d.jts, je)
  Idx3 x3(d);
  const long ij = Idx2(d)(i, j);
  const long n3 = (long)x3.ni * x3.nk * (d.jme - d.jms + 1);
  const float muold = mu_old[ij] + mu_base[ij];
  const float munew = mu_new[ij] + mu_base[ij];
  const bool inner = i >= is_in && i <= ie_in && j >= js_in && j <= je_in;
  for (int im = scs; im <= sce; ++im) {
    float *a1 = s1 + (long)(im - scs) * n3;
    float *a2 = s2 + (long)(im - scs) * n3;
    const float *t = sc_tend + (long)(im - scs) * n3;
    for (int k = d.kts; k <= ke; ++k) {
      long ik = x3(i, k, j);
      float tend = 0.f;
      if (inner && k <= ke_in) tend = adv[ik] * msfty[ij];
      tend = tend + t[ik];
      if (first) a1[ik] = a2[ik];
      a2[ik] = ((K1(c1, k, d) * muold + K1(c2, k, d)) * a1[ik] + dt * tend) /
               (K1(c1, k, d) * munew + K1(c2, k, d));
    }
  }
}

void rk_update_scalar_hip(const int *scs, const int *sce, float *scalar_1, float *scalar_2,
                          const float *sc_tend, float *advh_t, float *advz_t,
                          const float *advect_tend, const float *h_tendency,
                          const float *z_tendency, const float *msftx, const float *msfty,
                          const float *c1, const float *c2, const float *mu_old,
                          const float *mu_new, const float *mu_base, const int *rk_step,
                          const float *dt, const int *spec_zone, const int *tenddec,
                          const int *cfl, const wrf_dims *dp) {
  const wrf_dims d = *dp;
  const int nested = cfl[RK_UPDATE_SCALAR_NESTED], specified = cfl[RK_UPDATE_SCALAR_SPECIFIED];
  const int periodic_x = cfl[RK_UPDATE_SCALAR_PERIODIC_X];
  int ie = std::min(d.ite, d.ide - 1), je = std::min(d.jte, d.jde - 1), ke = std::min(d.kte, d.kde - 1);
  int is_in = d.its, ie_in = ie, js_in = d.jts, je_in = je, ke_in = d.kte - 1;
  if (nested || specified) {
    if (!periodic_x) {
      is_in = std::max(d.its, d.ids + *spec_zone);
      ie_in = std::min(d.ite, d.ide - *spec_zone - 1);
    }
    js_in = std::max(d.jts, d.jds + *spec_zone);
    je_in = std::min(d.jte, d.jde - *spec_zone - 1);
    ke_in = std::min(d.kte, d.kde - 1);
  }
  // sc_tend is added over kts..kte-1 (the _spc range); ke = min(kte,kde-1) bounds the update.
  // (The Fortran adds sc_tend only for k<=kte-1; kte==kde in WRF, so ke == kte-1.)
  SB_LAUNCH(k_rk_update_scalar, d.its, ie, d.jts, je, DEV(float, scalar_1), DEV(float, scalar_2),
            DEV(const float, sc_tend), DEV(const float, advect_tend), DEV(const float, msfty),
            DEV(const float, c1), DEV(const float, c2), DEV(const float, mu_old),
            DEV(const float, mu_new), DEV(const float, mu_base), *dt, *rk_step == 1 ? 1 : 0, *scs,
            *sce, d, ie, je, ke, is_in, ie_in, js_in, je_in, ke_in);
}

// ---------------------------------------------------------------------------------------
// spec_bdy_final (share/module_bc.F): specified zone <- coupled boundary value at the end of
// the step, field = msf*(bdy + dtbc*bdy_tend)/(c1*mu+c2). Strips in Fortran order (later wins).
// ---------------------------------------------------------------------------------------
__global__ void k_spec_bdy_final(float *field, const float *mu, const float *c1, const float *c2,
                                 const float *msf, BdyArrs A, float dtbc, int msfcouple,
                                 int mucouple, SbGeom g, SbBdy B, wrf_dims d) {
  SB_THREAD_IJ(g.its, g.itf, g.jts, g.jtf)
  Idx3 x3(d);
  const long ij = Idx2(d)(i, j);
  for (int r = SB_S; r <= SB_E; ++r) {
    int bd = sb_in(g, r, i, j);
    if (bd < 0) continue;
    for (int k = g.kts; k <= g.ktf; ++k) {
      float bfield;
      if (r == SB_S) bfield = A.ys[B.y(i, k, bd + 1)] + dtbc * A.tys[B.y(i, k, bd + 1)];
      else if (r == SB_N) bfield = A.ye[B.y(i, k, bd + 1)] + dtbc * A.tye[B.y(i, k, bd + 1)];
      else if (r == SB_W) bfield = A.xs[B.x(j, k, bd + 1)] + dtbc * A.txs[B.x(j, k, bd + 1)];
      else bfield = A.xe[B.x(j, k, bd + 1)] + dtbc * A.txe[B.x(j, k, bd + 1)];
      const float xmsf = msfcouple ? msf[ij] : 1.f;
      const float xmu = mucouple ? (K1(c1, k, d) * mu[ij] + K1(c2, k, d)) : 1.f;
      field[x3(i, k, j)] = xmsf * bfield / xmu;
    }
  }
}

void spec_bdy_final_hip(float *field, const float *mu, const float *c1, const float *c2,
                        const float *msf, const float *field_bdy_xs, const float *field_bdy_xe,
                        const float *field_bdy_ys, const float *field_bdy_ye,
                        const float *field_bdy_tend_xs, const float *field_bdy_tend_xe,
                        const float *field_bdy_tend_ys, const float *field_bdy_tend_ye,
                        const int *variable_in, const int *spec_bdy_width, const int *spec_zone,
                        const float *dtbc, const int *ips, const int *ipe, const int *jps,
                        const int *jpe, const int *kps, const int *kpe, const int *cfl,
                        const wrf_dims *dp) {
  const wrf_dims d = *dp;
  char v = (char)*variable_in;
  if (v >= 'A' && v <= 'Z') v = v - 'A' + 'a';
  SbGeom g;
  sb_bounds(d, v, false, g);
  if (v == 'm' || v == 'h' || v == 'w') g.ktf = d.kde;
  g.periodic_x = cfl[SPEC_BDY_FINAL_PERIODIC_X];
  g.zin = 0;
  g.zout = *spec_zone;
  const int msfcouple = (v == 'u' || v == 'v' || v == 'w');
  const int mucouple = (v != 'm');
  BdyArrs A = {DEV(const float, field_bdy_xs),      DEV(const float, field_bdy_xe),
               DEV(const float, field_bdy_ys),      DEV(const float, field_bdy_ye),
               DEV(const float, field_bdy_tend_xs), DEV(const float, field_bdy_tend_xe),
               DEV(const float, field_bdy_tend_ys), DEV(const float, field_bdy_tend_ye)};
  SB_LAUNCH(k_spec_bdy_final, g.its, g.itf, g.jts, g.jtf, DEV(float, field), DEV(const float, mu),
            DEV(const float, c1), DEV(const float, c2), DEV(const float, msf), A, *dtbc,
            msfcouple, mucouple, g, sb_bdy(d), d);
}
