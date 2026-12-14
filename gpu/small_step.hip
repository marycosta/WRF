// small_step.hip -- acoustic (small) time step kernels, ports of dyn_em/module_small_step_em.F
#include "wrf_gpu_protos.h"

// ---------------------------------------------------------------------------------------
// calc_p_rho: one thread per (i,j) column; the hydrostatic branch integrates ph upward in k.
// ---------------------------------------------------------------------------------------
__global__ void k_calc_p_rho(float *al, float *p, float *ph, const float *alt,
                             const float *t_2, const float *t_1, const float *c2a,
                             float *pm1, const float *mu, const float *mut,
                             const float *c1h, const float *c2h, const float *c3h,
                             const float *rdnw, const float *dnw, float t0, float smdiv,
                             int non_hydrostatic, int step, wrf_dims d, int i_start,
                             int i_end, int j_start, int j_end, int k_start, int k_end) {
  int i = i_start + blockIdx.x * blockDim.x + threadIdx.x;
  int j = j_start + blockIdx.y * blockDim.y + threadIdx.y;
  if (i > i_end || j > j_end) return;
  Idx3 x3(d);
  Idx2 x2(d);
  const float mu_ij = mu[x2(i, j)], mut_ij = mut[x2(i, j)];

  if (non_hydrostatic) {
    for (int k = k_start; k <= k_end; ++k) {
      long ik = x3(i, k, j);
      float c1 = K1(c1h, k, d), c2 = K1(c2h, k, d);
      float alv = -1.f / (c1 * mut_ij + c2) *
                  (alt[ik] * (c1 * mu_ij) + K1(rdnw, k, d) * (ph[x3(i, k + 1, j)] - ph[ik]));
      al[ik] = alv;
      p[ik] = c2a[ik] * (alt[ik] * (t_2[ik] - (c1 * mu_ij) * t_1[ik]) /
                             ((c1 * mut_ij + c2) * (t0 + t_1[ik])) -
                         alv);
    }
  } else {
    for (int k = k_start; k <= k_end; ++k) {
      long ik = x3(i, k, j);
      float c1 = K1(c1h, k, d), c2 = K1(c2h, k, d);
      float pv = mu_ij * K1(c3h, k, d);
      p[ik] = pv;
      float alv = alt[ik] * (t_2[ik] - (c1 * mu_ij) * t_1[ik]) /
                      ((c1 * mut_ij + c2) * (t0 + t_1[ik])) -
                  pv / c2a[ik];
      al[ik] = alv;
      ph[x3(i, k + 1, j)] =
          ph[ik] - K1(dnw, k, d) * ((c1 * mut_ij + c2) * alv + (c1 * mu_ij) * alt[ik]);
    }
  }
  // divergence damping setup
  for (int k = k_start; k <= k_end; ++k) {
    long ik = x3(i, k, j);
    if (step == 0) {
      pm1[ik] = p[ik];
    } else {
      float ptmp = p[ik];
      p[ik] = p[ik] + smdiv * (p[ik] - pm1[ik]);
      pm1[ik] = ptmp;
    }
  }
}

void calc_p_rho_hip(float *al, float *p, float *ph, const float *alt, const float *t_2,
                    const float *t_1, const float *c2a, float *pm1, const float *mu,
                    const float *mut, const float *c1h, const float *c2h, const float *c1f,
                    const float *c2f, const float *c3h, const float *c4h, const float *c3f,
                    const float *c4f, const float *znu, const float *t0, const float *rdnw,
                    const float *dnw, const float *smdiv, const int *non_hydrostatic,
                    const int *step, const wrf_dims *dp) {
  const wrf_dims d = *dp;
  int i_start = d.its, i_end = std::min(d.ite, d.ide - 1);
  int j_start = d.jts, j_end = std::min(d.jte, d.jde - 1);
  int k_start = d.kts, k_end = std::min(d.kte, d.kde - 1);
  if (i_end < i_start || j_end < j_start) return;
  hipLaunchKernelGGL(k_calc_p_rho, wrf_grid2d(i_start, i_end, j_start, j_end),
                     wrf_block2d(), 0, wrf_gpu_stream(), DEV(float, al), DEV(float, p),
                     DEV(float, ph), DEV(const float, alt), DEV(const float, t_2),
                     DEV(const float, t_1), DEV(const float, c2a), DEV(float, pm1),
                     DEV(const float, mu), DEV(const float, mut), DEV(const float, c1h),
                     DEV(const float, c2h), DEV(const float, c3h), DEV(const float, rdnw),
                     DEV(const float, dnw), *t0, *smdiv, *non_hydrostatic, *step, d,
                     i_start, i_end, j_start, j_end, k_start, k_end);
  WRF_KERNEL_POST();
}

// ---------------------------------------------------------------------------------------
// calc_coef_w: tridiagonal coefficients for the implicit w/ph solve; one thread per column.
// ---------------------------------------------------------------------------------------
__global__ void k_calc_coef_w(float *a, float *alpha, float *gamma, const float *mut,
                              const float *c1h, const float *c2h, const float *c1f,
                              const float *c2f, const float *cqw, const float *rdn,
                              const float *rdnw, const float *c2a, float cof, int lid_flag,
                              wrf_dims d, int i_start, int i_end, int j_start, int j_end) {
  int i = i_start + blockIdx.x * blockDim.x + threadIdx.x;
  int j = j_start + blockIdx.y * blockDim.y + threadIdx.y;
  if (i > i_end || j > j_end) return;
  Idx3 x3(d);
  const float m = mut[Idx2(d)(i, j)];
  const int kde = d.kde;
#define MUH(k) (K1(c1h, k, d) * m + K1(c2h, k, d))
#define MUF(k) (K1(c1f, k, d) * m + K1(c2f, k, d))
  {
    int k = kde - 1;
    float r = K1(rdnw, kde - 1, d);
    a[x3(i, 2, j)] = 0.f;
    a[x3(i, kde, j)] = -2.f * cof * (r * r) * c2a[x3(i, kde - 1, j)] * (float)lid_flag /
                       (MUH(k) * MUF(k));
    gamma[x3(i, 1, j)] = 0.f;
  }
  for (int kk = 3; kk <= kde - 1; ++kk) {
    int k = kk - 1;
    a[x3(i, kk, j)] = -cqw[x3(i, kk, j)] * cof * K1(rdn, kk, d) * K1(rdnw, kk - 1, d) *
                      c2a[x3(i, kk - 1, j)] / (MUH(k) * MUF(k));
  }
  float gam_km1 = gamma[x3(i, 1, j)];
  for (int k = 2; k <= kde - 1; ++k) {
    long ik = x3(i, k, j);
    float b = 1.f + cqw[ik] * cof * K1(rdn, k, d) *
                        (K1(rdnw, k, d) * c2a[ik] / (MUH(k) * MUF(k)) +
                         K1(rdnw, k - 1, d) * c2a[x3(i, k - 1, j)] / (MUH(k - 1) * MUF(k)));
    float c = -cqw[ik] * cof * K1(rdn, k, d) * K1(rdnw, k, d) * c2a[ik] /
              (MUH(k) * MUF(k + 1));
    float al = 1.f / (b - a[ik] * gam_km1);
    alpha[ik] = al;
    gam_km1 = c * al;
    gamma[ik] = gam_km1;
  }
  {
    int k = kde;
    float r = K1(rdnw, kde - 1, d);
    float b = 1.f + 2.f * cof * (r * r) * c2a[x3(i, kde - 1, j)] / (MUH(k - 1) * MUF(k));
    float al = 1.f / (b - a[x3(i, kde, j)] * gam_km1);
    alpha[x3(i, kde, j)] = al;
    gamma[x3(i, kde, j)] = 0.f * al;
  }
#undef MUH
#undef MUF
}

void calc_coef_w_hip(float *a, float *alpha, float *gamma, const float *mut, const float *c1h,
                     const float *c2h, const float *c1f, const float *c2f, const float *c3h,
                     const float *c4h, const float *c3f, const float *c4f, const float *cqw,
                     const float *rdn, const float *rdnw, const float *c2a, const float *dts,
                     const float *g, const float *epssm, const int *top_lid,
                     const wrf_dims *dp) {
  const wrf_dims d = *dp;
  int i_start = d.its, i_end = std::min(d.ite, d.ide - 1);
  int j_start = d.jts, j_end = std::min(d.jte, d.jde - 1);
  if (i_end < i_start || j_end < j_start) return;
  float x = .5f * (*dts) * (*g) * (1.f + *epssm);
  float cof = x * x;
  int lid_flag = (*top_lid) ? 0 : 1;
  hipLaunchKernelGGL(k_calc_coef_w, wrf_grid2d(i_start, i_end, j_start, j_end), wrf_block2d(),
                     0, wrf_gpu_stream(), DEV(float, a), DEV(float, alpha), DEV(float, gamma),
                     DEV(const float, mut), DEV(const float, c1h), DEV(const float, c2h),
                     DEV(const float, c1f), DEV(const float, c2f), DEV(const float, cqw),
                     DEV(const float, rdn), DEV(const float, rdnw), DEV(const float, c2a), cof,
                     lid_flag, d, i_start, i_end, j_start, j_end);
  WRF_KERNEL_POST();
}

// ---------------------------------------------------------------------------------------
// advance_uv: forward step of u and v in the acoustic loop (pressure gradient, nonhydrostatic
// dpn term, external-mode divergence damping). One thread per column; the u and v kernels
// share pgrad_column(), parameterized by the linear offset of the upstream neighbour
// (i-1 for u, j-1 for v).
// ---------------------------------------------------------------------------------------
struct UVArgs {
  const float *ru_tend, *rv_tend, *p, *pb, *ph, *php, *alt, *al, *mu, *muu, *cqu, *muv, *cqv,
      *mudf, *c1h, *c2h, *msfux, *msfuy, *msfvx, *msfvx_inv, *msfvy, *fnm, *fnp, *rdnw;
  float rdx, rdy, dts, cf1, cf2, cf3, emdiv;
  int non_hydrostatic, top_lid;
};

// dpn(k) on the face between the point and its neighbour (o3 = linear offset to neighbour)
__device__ inline float dpn_at(const UVArgs &A, const Idx3 &x3, const wrf_dims &d, int i, int j,
                               int k, long o3) {
  const float *p = A.p;
  const int kde = d.kde;
  if (k == 1) {
    long i1 = x3(i, 1, j), i2 = x3(i, 2, j), i3 = x3(i, 3, j);
    return .5f * (A.cf1 * (p[i1] + p[i1 - o3]) + A.cf2 * (p[i2] + p[i2 - o3]) +
                  A.cf3 * (p[i3] + p[i3 - o3]));
  }
  if (k == kde) {
    if (!A.top_lid) return 0.f;
    long i1 = x3(i, kde - 1, j), i2 = x3(i, kde - 2, j), i3 = x3(i, kde - 3, j);
    return .5f * (A.cf1 * (p[i1 - o3] + p[i1]) + A.cf2 * (p[i2 - o3] + p[i2]) +
                  A.cf3 * (p[i3 - o3] + p[i3]));
  }
  long ik = x3(i, k, j), ikm = x3(i, k - 1, j);
  return .5f * (K1(A.fnm, k, d) * (p[ik] + p[ik - o3]) + K1(A.fnp, k, d) * (p[ikm] + p[ikm - o3]));
}

// u (is_v=0) or v (is_v=1) pressure-gradient update of one column
__device__ inline void pgrad_column(const UVArgs &A, const wrf_dims &d, float *vel,
                                    const float *cq, int i, int j, int k_start, int k_end,
                                    int is_v) {
  Idx3 x3(d);
  Idx2 x2(d);
  const long o3 = is_v ? (long)x3.ni * x3.nk : 1;  // offset to (i,k,j-1) or (i-1,k,j)
  const long o2 = is_v ? (long)x2.ni : 1;
  const long ij = x2(i, j);
  float mudf_xy, msfr, rd, mucoup_ij;
  if (!is_v) {
    float dx = 1.f / A.rdx;
    mudf_xy = -A.emdiv * dx * (A.mudf[ij] - A.mudf[ij - o2]) / A.msfuy[ij];
    msfr = A.msfux[ij] / A.msfuy[ij];
    rd = A.rdx;
    mucoup_ij = A.muu[ij];
  } else {
    float dy = 1.f / A.rdy;
    mudf_xy = -A.emdiv * dy * (A.mudf[ij] - A.mudf[ij - o2]) * A.msfvx_inv[ij];
    msfr = A.msfvy[ij] / A.msfvx[ij];
    rd = A.rdy;
    mucoup_ij = A.muv[ij];
  }
  const float mu_ij = A.mu[ij], mu_n = A.mu[ij - o2];
  float dpn_lo = A.non_hydrostatic ? dpn_at(A, x3, d, i, j, k_start, o3) : 0.f;
  for (int k = k_start; k <= k_end; ++k) {
    long ik = x3(i, k, j), ikp = x3(i, k + 1, j);
    float c1 = K1(A.c1h, k, d), c2 = K1(A.c2h, k, d);
    float dpxy = msfr * .5f * rd * (c1 * mucoup_ij + c2) *
                 (((A.ph[ikp] - A.ph[ikp - o3]) + (A.ph[ik] - A.ph[ik - o3])) +
                  (A.alt[ik] + A.alt[ik - o3]) * (A.p[ik] - A.p[ik - o3]) +
                  (A.al[ik] + A.al[ik - o3]) * (A.pb[ik] - A.pb[ik - o3]));
    if (A.non_hydrostatic) {
      float dpn_hi = dpn_at(A, x3, d, i, j, k + 1, o3);
      dpxy = dpxy + msfr * rd * (A.php[ik] - A.php[ik - o3]) *
                        (K1(A.rdnw, k, d) * (dpn_hi - dpn_lo) - .5f * ((c1 * mu_n) + (c1 * mu_ij)));
      dpn_lo = dpn_hi;
    }
    vel[ik] = vel[ik] - A.dts * cq[ik] * dpxy + (c1 * mudf_xy);
  }
}

__global__ void k_advance_u(UVArgs A, float *u, wrf_dims d, int i_lo, int i_hi, int j_start,
                            int j_end, int k_start, int k_end, int i_tend_s, int i_tend_e,
                            int i_up_s, int i_up_e) {
  int i = i_lo + blockIdx.x * blockDim.x + threadIdx.x;
  int j = j_start + blockIdx.y * blockDim.y + threadIdx.y;
  if (i > i_hi || j > j_end) return;
  Idx3 x3(d);
  if (i >= i_tend_s && i <= i_tend_e)
    for (int k = k_start; k <= k_end; ++k) {
      long ik = x3(i, k, j);
      u[ik] = u[ik] + A.dts * A.ru_tend[ik];
    }
  if (i >= i_up_s && i <= i_up_e) pgrad_column(A, d, u, A.cqu, i, j, k_start, k_end, 0);
}

__global__ void k_advance_v(UVArgs A, float *v, wrf_dims d, int i_start, int i_end,
                            int j_lo, int j_hi, int k_start, int k_end, int j_vp_s,
                            int j_vp_e) {
  int i = i_start + blockIdx.x * blockDim.x + threadIdx.x;
  int j = j_lo + blockIdx.y * blockDim.y + threadIdx.y;
  if (i > i_end || j > j_hi) return;
  Idx3 x3(d);
  for (int k = k_start; k <= k_end; ++k) {
    long ik = x3(i, k, j);
    v[ik] = v[ik] + A.dts * A.rv_tend[ik];
  }
  if (j >= j_vp_s && j <= j_vp_e) pgrad_column(A, d, v, A.cqv, i, j, k_start, k_end, 1);
}

__global__ void k_zero_v_row(float *v, wrf_dims d, int jrow, int i_start, int i_end,
                             int k_start, int k_end) {
  int i = i_start + blockIdx.x * blockDim.x + threadIdx.x;
  if (i > i_end) return;
  Idx3 x3(d);
  for (int k = k_start; k <= k_end; ++k) v[x3(i, k, jrow)] = 0.f;
}

void advance_uv_hip(float *u, const float *ru_tend, float *v, const float *rv_tend,
                    const float *p, const float *pb, const float *ph, const float *php,
                    const float *alt, const float *al, const float *mu, const float *muu,
                    const float *cqu, const float *muv, const float *cqv, const float *mudf,
                    const float *c1h, const float *c2h, const float *c1f, const float *c2f,
                    const float *c3h, const float *c4h, const float *c3f, const float *c4f,
                    const float *msfux, const float *msfuy, const float *msfvx,
                    const float *msfvx_inv, const float *msfvy, const float *rdx,
                    const float *rdy, const float *dts, const float *cf1, const float *cf2,
                    const float *cf3, const float *fnm, const float *fnp, const float *emdiv,
                    const float *rdnw, const int *spec_zone, const int *non_hydrostatic,
                    const int *top_lid, const int *cfl, const wrf_dims *dp) {
  const wrf_dims d = *dp;
  const int sz = *spec_zone;
#define CF(x) (cfl[ADVANCE_UV_##x] != 0)
  // ---- index bounds, exactly as in advance_uv_cpu ----
  int i_start, i_end, j_start, j_end, k_start, k_end, i_endu, j_endv;
  if (CF(NESTED) || CF(SPECIFIED)) {
    i_start = std::max(d.its, d.ids + sz);
    i_end = std::min(d.ite, d.ide - sz - 1);
    j_start = std::max(d.jts, d.jds + sz);
    j_end = std::min(d.jte, d.jde - sz - 1);
    k_start = d.kts;
    k_end = std::min(d.kte, d.kde - 1);
    i_endu = std::min(d.ite, d.ide - sz);
    j_endv = std::min(d.jte, d.jde - sz);
    if (CF(PERIODIC_X)) {
      i_start = d.its;
      i_end = std::min(d.ite, d.ide - 1);
      i_endu = d.ite;
    }
  } else {
    i_start = d.its;
    i_end = std::min(d.ite, d.ide - 1);
    j_start = d.jts;
    j_end = std::min(d.jte, d.jde - 1);
    k_start = d.kts;
    k_end = d.kte - 1;
    i_endu = d.ite;
    j_endv = d.jte;
  }
  int i_start_up = i_start, i_end_up = i_endu;
  int j_start_vp = j_start, j_end_vp = j_endv;
  if ((CF(OPEN_XS) || CF(SYMMETRIC_XS)) && d.its == d.ids) i_start_up++;
  if ((CF(OPEN_XE) || CF(SYMMETRIC_XE)) && d.ite == d.ide) i_end_up--;
  if ((CF(OPEN_YS) || CF(SYMMETRIC_YS) || CF(POLAR)) && d.jts == d.jds) j_start_vp++;
  if ((CF(OPEN_YE) || CF(SYMMETRIC_YE) || CF(POLAR)) && d.jte == d.jde) j_end_vp--;
  int i_start_u_tend = i_start, i_end_u_tend = i_endu;
  int j_start_v_tend = j_start, j_end_v_tend = j_endv;
  if (CF(SYMMETRIC_XS) && d.its == d.ids) i_start_u_tend++;
  if (CF(SYMMETRIC_XE) && d.ite == d.ide) i_end_u_tend--;
  if (CF(SYMMETRIC_YS) && d.jts == d.jds) j_start_v_tend++;
  if (CF(SYMMETRIC_YE) && d.jte == d.jde) j_end_v_tend--;

  UVArgs A;
  A.ru_tend = DEV(const float, ru_tend);
  A.rv_tend = DEV(const float, rv_tend);
  A.p = DEV(const float, p);
  A.pb = DEV(const float, pb);
  A.ph = DEV(const float, ph);
  A.php = DEV(const float, php);
  A.alt = DEV(const float, alt);
  A.al = DEV(const float, al);
  A.mu = DEV(const float, mu);
  A.muu = DEV(const float, muu);
  A.cqu = DEV(const float, cqu);
  A.muv = DEV(const float, muv);
  A.cqv = DEV(const float, cqv);
  A.mudf = DEV(const float, mudf);
  A.c1h = DEV(const float, c1h);
  A.c2h = DEV(const float, c2h);
  A.msfux = DEV(const float, msfux);
  A.msfuy = DEV(const float, msfuy);
  A.msfvx = DEV(const float, msfvx);
  A.msfvx_inv = DEV(const float, msfvx_inv);
  A.msfvy = DEV(const float, msfvy);
  A.fnm = DEV(const float, fnm);
  A.fnp = DEV(const float, fnp);
  A.rdnw = DEV(const float, rdnw);
  A.rdx = *rdx;
  A.rdy = *rdy;
  A.dts = *dts;
  A.cf1 = *cf1;
  A.cf2 = *cf2;
  A.cf3 = *cf3;
  A.emdiv = *emdiv;
  A.non_hydrostatic = *non_hydrostatic;
  A.top_lid = *top_lid;
  hipStream_t s = wrf_gpu_stream();
  float *du = DEV(float, u), *dv = DEV(float, v);

  int i_lo = std::min(i_start_u_tend, i_start_up), i_hi = std::max(i_end_u_tend, i_end_up);
  if (i_hi >= i_lo && j_end >= j_start) {
    hipLaunchKernelGGL(k_advance_u, wrf_grid2d(i_lo, i_hi, j_start, j_end), wrf_block2d(), 0, s,
                       A, du, d, i_lo, i_hi, j_start, j_end, k_start, k_end, i_start_u_tend,
                       i_end_u_tend, i_start_up, i_end_up);
    WRF_KERNEL_POST();
  }
  if (i_end >= i_start && j_end_v_tend >= j_start_v_tend) {
    hipLaunchKernelGGL(k_advance_v, wrf_grid2d(i_start, i_end, j_start_v_tend, j_end_v_tend),
                       wrf_block2d(), 0, s, A, dv, d, i_start, i_end, j_start_v_tend,
                       j_end_v_tend, k_start, k_end, j_start_vp, j_end_vp);
    WRF_KERNEL_POST();
  }
  if (CF(POLAR) && i_end >= i_start) {
    dim3 g((i_end - i_start + 1 + 255) / 256), b(256);
    if (d.jts == d.jds)
      hipLaunchKernelGGL(k_zero_v_row, g, b, 0, s, dv, d, d.jds, i_start, i_end, k_start, k_end);
    if (d.jte == d.jde)
      hipLaunchKernelGGL(k_zero_v_row, g, b, 0, s, dv, d, d.jde, i_start, i_end, k_start, k_end);
    WRF_KERNEL_POST();
  }
#undef CF
}

// ---------------------------------------------------------------------------------------
// advance_mu_t: column mass (mu), omega (ww) and theta (t) in the acoustic loop.
// The four j-loops of the Fortran fuse into one column kernel: every neighbour value read
// (u, v, u_1, v_1, t_1, muu, muv, ...) is an input; only the own column is modified.
// dvdxi(k) is recomputed in the ww recurrence instead of stored (same expression -> same bits).
// ---------------------------------------------------------------------------------------
struct MuTArgs {
  const float *u, *u_1, *v, *v_1, *mut, *muu, *muv, *c1h, *c2h, *t_1, *ft, *mu_tend, *dnw,
      *fnm, *fnp, *rdnw, *msfuy, *msfvx_inv, *msftx, *msfty;
  float *ww, *ww_1, *mu, *muave, *muts, *mudf, *t, *t_ave;
  float rdx, rdy, dts, epssm;
};

__device__ inline float mut_dvdxi(const MuTArgs &A, const Idx3 &x3, const Idx2 &x2,
                                  const wrf_dims &d, int i, int k, int j) {
  const float c1 = K1(A.c1h, k, d), c2 = K1(A.c2h, k, d);
  long ij = x2(i, j), ijp = x2(i, j + 1), ipj = x2(i + 1, j);
  long ik = x3(i, k, j), ikjp = x3(i, k, j + 1), ipk = x3(i + 1, k, j);
  return A.msftx[ij] * A.msfty[ij] *
         (A.rdy * ((A.v[ikjp] + (c1 * A.muv[ijp] + c2) * A.v_1[ikjp] * A.msfvx_inv[ijp]) -
                   (A.v[ik] + (c1 * A.muv[ij] + c2) * A.v_1[ik] * A.msfvx_inv[ij])) +
          A.rdx * ((A.u[ipk] + (c1 * A.muu[ipj] + c2) * A.u_1[ipk] / A.msfuy[ipj]) -
                   (A.u[ik] + (c1 * A.muu[ij] + c2) * A.u_1[ik] / A.msfuy[ij])));
}

__global__ void k_advance_mu_t(MuTArgs A, wrf_dims d, int i_start, int i_end, int j_start,
                               int j_end, int k_start, int k_end) {
  int i = i_start + blockIdx.x * blockDim.x + threadIdx.x;
  int j = j_start + blockIdx.y * blockDim.y + threadIdx.y;
  if (i > i_end || j > j_end) return;
  Idx3 x3(d);
  Idx2 x2(d);
  const long ij = x2(i, j);
  // column mass tendency
  float dmdt = 0.f;
  for (int k = k_start; k <= k_end; ++k) dmdt = dmdt + K1(A.dnw, k, d) * mut_dvdxi(A, x3, x2, d, i, k, j);
  const float mu_tend = A.mu_tend[ij];
  float muave = A.mu[ij];
  float mu = A.mu[ij] + A.dts * (dmdt + mu_tend);
  A.mu[ij] = mu;
  A.mudf[ij] = (dmdt + mu_tend);
  A.muts[ij] = A.mut[ij] + mu;
  A.muave[ij] = .5f * ((1.f + A.epssm) * mu + (1.f - A.epssm) * muave);
  // omega: upward recurrence on the un-differenced ww, then subtract ww_1
  const float msfty = A.msfty[ij];
  float wprev = A.ww[x3(i, 1, j)];
  for (int kk = 2; kk <= k_end; ++kk) {
    int k = kk - 1;
    float c1 = K1(A.c1h, k, d);
    float w = wprev - K1(A.dnw, kk - 1, d) *
                          ((c1 * dmdt) + mut_dvdxi(A, x3, x2, d, i, kk - 1, j) + (c1 * mu_tend)) /
                          msfty;
    A.ww[x3(i, kk - 1, j)] = wprev - A.ww_1[x3(i, kk - 1, j)];
    wprev = w;
  }
  if (k_end >= 1) A.ww[x3(i, k_end, j)] = wprev - A.ww_1[x3(i, k_end, j)];
  // theta: forcing, then flux-form advection with the *differenced* ww
  const float msftx = A.msftx[ij];
  float wdtn_lo = 0.f;  // wdtn(1) = 0
  for (int k = 1; k <= k_end; ++k) {
    long ik = x3(i, k, j);
    float tv = A.t[ik];
    A.t_ave[ik] = tv;
    tv = tv + msfty * A.dts * A.ft[ik];
    // wdtn(kde) = 0; otherwise ww*theta on the w level k+1 (k+1 <= kte <= kde)
    float wdtn_hi = (k + 1 == d.kde)
                        ? 0.f
                        : A.ww[x3(i, k + 1, j)] * (K1(A.fnm, k + 1, d) * A.t_1[x3(i, k + 1, j)] +
                                                   K1(A.fnp, k + 1, d) * A.t_1[ik]);
    long ikjp = x3(i, k, j + 1), ikjm = x3(i, k, j - 1), ipk = x3(i + 1, k, j), imk = x3(i - 1, k, j);
    tv = tv - A.dts * msfty *
                  (msftx * (.5f * A.rdy *
                                (A.v[ikjp] * (A.t_1[ikjp] + A.t_1[ik]) -
                                 A.v[ik] * (A.t_1[ik] + A.t_1[ikjm])) +
                            .5f * A.rdx *
                                (A.u[ipk] * (A.t_1[ipk] + A.t_1[ik]) -
                                 A.u[ik] * (A.t_1[ik] + A.t_1[imk]))) +
                   K1(A.rdnw, k, d) * (wdtn_hi - wdtn_lo));
    A.t[ik] = tv;
    wdtn_lo = wdtn_hi;
  }
}

void advance_mu_t_hip(float *ww, float *ww_1, const float *u, const float *u_1, const float *v,
                      const float *v_1, float *mu, const float *mut, float *muave, float *muts,
                      const float *muu, const float *muv, float *mudf, const float *c1h,
                      const float *c2h, const float *c1f, const float *c2f, const float *c3h,
                      const float *c4h, const float *c3f, const float *c4f, float *uam,
                      float *vam, float *wwam, float *t, const float *t_1, float *t_ave,
                      const float *ft, const float *mu_tend, const float *rdx, const float *rdy,
                      const float *dts, const float *epssm, const float *dnw, const float *fnm,
                      const float *fnp, const float *rdnw, const float *msfux,
                      const float *msfuy, const float *msfvx, const float *msfvx_inv,
                      const float *msfvy, const float *msftx, const float *msfty,
                      const int *step, const int *cfl, const wrf_dims *dp) {
  const wrf_dims d = *dp;
#define CF(x) (cfl[ADVANCE_MU_T_##x] != 0)
  int i_start = d.its, i_end = std::min(d.ite, d.ide - 1);
  int j_start = d.jts, j_end = std::min(d.jte, d.jde - 1);
  int k_start = d.kts, k_end = d.kte - 1;
  if (!CF(PERIODIC_X) && (CF(SPECIFIED) || CF(NESTED))) {
    i_start = std::max(d.its, d.ids + 1);
    i_end = std::min(d.ite, d.ide - 2);
  }
  if (CF(SPECIFIED) || CF(NESTED)) {
    j_start = std::max(d.jts, d.jds + 1);
    j_end = std::min(d.jte, d.jde - 2);
  }
#undef CF
  if (i_end < i_start || j_end < j_start) return;
  MuTArgs A;
  A.u = DEV(const float, u); A.u_1 = DEV(const float, u_1);
  A.v = DEV(const float, v); A.v_1 = DEV(const float, v_1);
  A.mut = DEV(const float, mut); A.muu = DEV(const float, muu); A.muv = DEV(const float, muv);
  A.c1h = DEV(const float, c1h); A.c2h = DEV(const float, c2h);
  A.t_1 = DEV(const float, t_1); A.ft = DEV(const float, ft);
  A.mu_tend = DEV(const float, mu_tend); A.dnw = DEV(const float, dnw);
  A.fnm = DEV(const float, fnm); A.fnp = DEV(const float, fnp); A.rdnw = DEV(const float, rdnw);
  A.msfuy = DEV(const float, msfuy); A.msfvx_inv = DEV(const float, msfvx_inv);
  A.msftx = DEV(const float, msftx); A.msfty = DEV(const float, msfty);
  A.ww = DEV(float, ww); A.ww_1 = DEV(float, ww_1); A.mu = DEV(float, mu);
  A.muave = DEV(float, muave); A.muts = DEV(float, muts); A.mudf = DEV(float, mudf);
  A.t = DEV(float, t); A.t_ave = DEV(float, t_ave);
  A.rdx = *rdx; A.rdy = *rdy; A.dts = *dts; A.epssm = *epssm;
  hipLaunchKernelGGL(k_advance_mu_t, wrf_grid2d(i_start, i_end, j_start, j_end), wrf_block2d(), 0,
                     wrf_gpu_stream(), A, d, i_start, i_end, j_start, j_end, k_start, k_end);
  WRF_KERNEL_POST();
}

// ---------------------------------------------------------------------------------------
// advance_w: implicit vertical acoustic step for w and ph (tridiagonal solve with the
// coefficients from calc_coef_w), optional implicit Rayleigh damping (damp_opt=3).
// One thread per column; the column array rhs(k) lives in scratch slot 0 with the (i,k,j)
// layout of a 3D field, so neighbouring threads access consecutive addresses.
// ---------------------------------------------------------------------------------------
struct WArgs {
  const float *rw_tend, *ww, *w_save, *u, *v, *mut, *muave, *muts, *c1h, *c2h, *c1f, *c2f,
      *t_2, *t_1, *ph_1, *phb, *ph_tend, *ht, *c2a, *cqw, *alt, *a, *alpha, *gamma, *fnm, *fnp,
      *rdnw, *rdn, *msftx, *msfty;
  float *w, *t_2ave, *ph, *rhs;
  float rdx, rdy, dts, t0, epssm, cf1, cf2, cf3, dampmag, hdepth;
  int top_lid, phi_adv_z, damp_opt;
};

__global__ void k_advance_w(WArgs A, wrf_dims d, int i_start, int i_end, int j_start, int j_end,
                            int k_end) {
  int i = i_start + blockIdx.x * blockDim.x + threadIdx.x;
  int j = j_start + blockIdx.y * blockDim.y + threadIdx.y;
  if (i > i_end || j > j_end) return;
  using wrfc::g;
  Idx3 x3(d);
  Idx2 x2(d);
  const long ij = x2(i, j);
  const float e = A.epssm, msfty = A.msfty[ij], msft_inv = 1.f / msfty, mut = A.mut[ij],
              muave = A.muave[ij], muts = A.muts[ij];
  float *rhs = A.rhs;
#define C1H(k) K1(A.c1h, k, d)
#define C2H(k) K1(A.c2h, k, d)
#define C1F(k) K1(A.c1f, k, d)
#define C2F(k) K1(A.c2f, k, d)
#define X(k) x3(i, k, j)
  rhs[X(1)] = 0.f;
  for (int k = 1; k <= k_end; ++k) {
    long ik = X(k);
    float t2a = .5f * ((1.f + e) * A.t_2[ik] + (1.f - e) * A.t_2ave[ik]);
    t2a = (t2a + (C1H(k) * muave) * A.t0) / ((C1H(k) * muts + C2H(k)) * (A.t0 + A.t_1[ik]));
    A.t_2ave[ik] = t2a;
    rhs[X(k + 1)] = A.dts * (A.ph_tend[X(k + 1)] + .5f * g * (1.f - e) * A.w[X(k + 1)]);
  }
  // vertical advection of geopotential: wdwn(k) depends on level k-1
  auto dphi = [&](int k) {  // (ph_1(k+1)-ph_1(k)+phb(k+1)-phb(k)), Fortran left-to-right order
    return A.ph_1[X(k + 1)] - A.ph_1[X(k)] + A.phb[X(k + 1)] - A.phb[X(k)];
  };
  if (A.phi_adv_z == 2) {
    float wdwn_lo = K1(A.rdnw, 1, d) * dphi(1);  // wdwn(2)
    for (int k = 2; k <= k_end; ++k) {
      float wdwn_hi = K1(A.rdnw, k, d) * dphi(k);  // wdwn(k+1)
      rhs[X(k)] = rhs[X(k)] - A.dts * A.ww[X(k)] * (K1(A.fnm, k, d) * wdwn_hi + K1(A.fnp, k, d) * wdwn_lo);
      wdwn_lo = wdwn_hi;
    }
  } else {
    float wdwn_lo = .5f * (A.ww[X(2)] + A.ww[X(1)]) * K1(A.rdnw, 1, d) * dphi(1);
    for (int k = 2; k <= k_end; ++k) {
      float wdwn_hi = .5f * (A.ww[X(k + 1)] + A.ww[X(k)]) * K1(A.rdnw, k, d) * dphi(k);
      rhs[X(k)] = rhs[X(k)] - A.dts * (K1(A.fnm, k, d) * wdwn_hi + K1(A.fnp, k, d) * wdwn_lo);
      wdwn_lo = wdwn_hi;
    }
  }
  for (int k = 2; k <= k_end + 1; ++k) {
    float r = A.ph[X(k)] + msfty * rhs[X(k)] / (C1F(k) * mut + C2F(k));
    if (A.top_lid && k == k_end + 1) r = 0.f;
    rhs[X(k)] = r;
  }
  // lower boundary w from terrain-following flow
  {
    const float cf1 = A.cf1, cf2 = A.cf2, cf3 = A.cf3;
    const float *u = A.u, *v = A.v, *ht = A.ht;
    A.w[X(1)] =
        msfty * .5f * A.rdy *
            ((ht[x2(i, j + 1)] - ht[ij]) *
                 (cf1 * v[x3(i, 1, j + 1)] + cf2 * v[x3(i, 2, j + 1)] + cf3 * v[x3(i, 3, j + 1)]) +
             (ht[ij] - ht[x2(i, j - 1)]) *
                 (cf1 * v[x3(i, 1, j)] + cf2 * v[x3(i, 2, j)] + cf3 * v[x3(i, 3, j)])) +
        A.msftx[ij] * .5f * A.rdx *
            ((ht[x2(i + 1, j)] - ht[ij]) *
                 (cf1 * u[x3(i + 1, 1, j)] + cf2 * u[x3(i + 1, 2, j)] + cf3 * u[x3(i + 1, 3, j)]) +
             (ht[ij] - ht[x2(i - 1, j)]) *
                 (cf1 * u[x3(i, 1, j)] + cf2 * u[x3(i, 2, j)] + cf3 * u[x3(i, 3, j)]));
  }
  for (int k = 2; k <= k_end; ++k) {
    long ik = X(k), ikm = X(k - 1), ikp = X(k + 1);
    float X1 = .5f * A.dts * g * K1(A.rdn, k, d) *
               (A.c2a[ik] * K1(A.rdnw, k, d) / (C1H(k) * mut + C2H(k)) *
                    ((1.f + e) * (rhs[ikp] - rhs[ik]) + (1.f - e) * (A.ph[ikp] - A.ph[ik])) -
                A.c2a[ikm] * K1(A.rdnw, k - 1, d) / (C1H(k - 1) * mut + C2H(k - 1)) *
                    ((1.f + e) * (rhs[ik] - rhs[ikm]) + (1.f - e) * (A.ph[ik] - A.ph[ikm])));
    float Y = K1(A.rdn, k, d) * (A.c2a[ik] * A.alt[ik] * A.t_2ave[ik] -
                                 A.c2a[ikm] * A.alt[ikm] * A.t_2ave[ikm]) -
              (C1F(k) * muave);
    A.w[ik] = A.w[ik] + A.dts * A.rw_tend[ik] + msft_inv * A.cqw[ik] * (+X1) +
              A.dts * g * msft_inv * Y;
  }
  {
    int k = k_end + 1;
    long ik = X(k), ikm = X(k - 1);
    float r = K1(A.rdnw, k - 1, d);
    float wk = A.w[ik] + A.dts * A.rw_tend[ik] +
               msft_inv * (-.5f * A.dts * g / (C1H(k - 1) * mut + C2H(k - 1)) * (r * r) * 2.f *
                               A.c2a[ikm] *
                               ((1.f + e) * (rhs[ik] - rhs[ikm]) + (1.f - e) * (A.ph[ik] - A.ph[ikm])) -
                           A.dts * g *
                               (2.f * r * A.c2a[ikm] * A.alt[ikm] * A.t_2ave[ikm] + (C1F(k) * muave)));
    if (A.top_lid) wk = 0.f;
    A.w[ik] = wk;
  }
  // tridiagonal solve: forward elimination, back substitution
  for (int k = 2; k <= k_end + 1; ++k)
    A.w[X(k)] = (A.w[X(k)] - A.a[X(k)] * A.w[X(k - 1)]) * A.alpha[X(k)];
  for (int k = k_end; k >= 2; --k) A.w[X(k)] = A.w[X(k)] - A.gamma[X(k)] * A.w[X(k + 1)];
  // implicit Rayleigh damping of w (damp_opt = 3)
  if (A.damp_opt == 3) {
    const float pi = 4.f * wrfm::atanf(1.f);
    const float htop = (A.ph_1[X(k_end + 1)] + A.phb[X(k_end + 1)]) / g;
    const float hbot = htop - A.hdepth;
    for (int k = k_end + 1; k >= 2; --k) {
      float hk = (A.ph_1[X(k)] + A.phb[X(k)]) / g;
      float dampwt = 0.f;
      if (hk >= hbot) {
        float sn = wrfm::sinf(0.5f * pi * (hk - hbot) / A.hdepth);
        dampwt = A.dampmag * sn * sn;
      }
      A.w[X(k)] = (A.w[X(k)] - dampwt * (C1F(k) * mut + C2F(k)) * A.w_save[X(k)]) / (1.f + dampwt);
    }
  }
  for (int k = k_end + 1; k >= 2; --k)
    A.ph[X(k)] = rhs[X(k)] + msfty * .5f * A.dts * g * (1.f + e) * A.w[X(k)] / (C1F(k) * muts + C2F(k));
#undef C1H
#undef C2H
#undef C1F
#undef C2F
#undef X
}

void advance_w_hip(float *w, const float *rw_tend, const float *ww, const float *w_save,
                   const float *u, const float *v, const float *mu1, const float *mut,
                   const float *muave, const float *muts, const float *c1h, const float *c2h,
                   const float *c1f, const float *c2f, const float *c3h, const float *c4h,
                   const float *c3f, const float *c4f, float *t_2ave, const float *t_2,
                   const float *t_1, float *ph, const float *ph_1, const float *phb,
                   const float *ph_tend, const float *ht, const float *c2a, const float *cqw,
                   const float *alt, const float *alb, const float *a, const float *alpha,
                   const float *gamma, const float *rdx, const float *rdy, const float *dts,
                   const float *t0, const float *epssm, const float *dnw, const float *fnm,
                   const float *fnp, const float *rdnw, const float *rdn, const float *cf1,
                   const float *cf2, const float *cf3, const float *msftx, const float *msfty,
                   const int *top_lid, const int *cfl, const int *cfi, const float *cfr,
                   const wrf_dims *dp) {
  const wrf_dims d = *dp;
  int i_start = d.its, i_end = std::min(d.ite, d.ide - 1);
  int j_start = d.jts, j_end = std::min(d.jte, d.jde - 1);
  int k_end = d.kte - 1;
  const bool spec_or_nest = cfl[ADVANCE_W_SPECIFIED] || cfl[ADVANCE_W_NESTED];
  if (!cfl[ADVANCE_W_PERIODIC_X] && spec_or_nest) {
    i_start = std::max(d.its, d.ids + 1);
    i_end = std::min(d.ite, d.ide - 2);
  }
  if (spec_or_nest) {
    j_start = std::max(d.jts, d.jds + 1);
    j_end = std::min(d.jte, d.jde - 2);
  }
  if (i_end < i_start || j_end < j_start) return;
  Idx3 x3(d);
  size_t n3 = (size_t)x3.ni * x3.nk * (d.jme - d.jms + 1);
  WArgs A;
  A.rw_tend = DEV(const float, rw_tend); A.ww = DEV(const float, ww);
  A.w_save = DEV(const float, w_save); A.u = DEV(const float, u); A.v = DEV(const float, v);
  A.mut = DEV(const float, mut); A.muave = DEV(const float, muave); A.muts = DEV(const float, muts);
  A.c1h = DEV(const float, c1h); A.c2h = DEV(const float, c2h);
  A.c1f = DEV(const float, c1f); A.c2f = DEV(const float, c2f);
  A.t_2 = DEV(const float, t_2); A.t_1 = DEV(const float, t_1);
  A.ph_1 = DEV(const float, ph_1); A.phb = DEV(const float, phb);
  A.ph_tend = DEV(const float, ph_tend); A.ht = DEV(const float, ht);
  A.c2a = DEV(const float, c2a); A.cqw = DEV(const float, cqw); A.alt = DEV(const float, alt);
  A.a = DEV(const float, a); A.alpha = DEV(const float, alpha); A.gamma = DEV(const float, gamma);
  A.fnm = DEV(const float, fnm); A.fnp = DEV(const float, fnp);
  A.rdnw = DEV(const float, rdnw); A.rdn = DEV(const float, rdn);
  A.msftx = DEV(const float, msftx); A.msfty = DEV(const float, msfty);
  A.w = DEV(float, w); A.t_2ave = DEV(float, t_2ave); A.ph = DEV(float, ph);
  A.rhs = (float *)wrf_gpu_scratch(0, n3 * sizeof(float));
  A.rdx = *rdx; A.rdy = *rdy; A.dts = *dts; A.t0 = *t0; A.epssm = *epssm;
  A.cf1 = *cf1; A.cf2 = *cf2; A.cf3 = *cf3;
  A.dampmag = *dts * cfr[ADVANCE_W_DAMPCOEF];
  A.hdepth = cfr[ADVANCE_W_ZDAMP];
  A.top_lid = *top_lid;
  A.phi_adv_z = cfi[ADVANCE_W_PHI_ADV_Z];
  A.damp_opt = cfi[ADVANCE_W_DAMP_OPT];
  hipLaunchKernelGGL(k_advance_w, wrf_grid2d(i_start, i_end, j_start, j_end), wrf_block2d(), 0,
                     wrf_gpu_stream(), A, d, i_start, i_end, j_start, j_end, k_end);
  WRF_KERNEL_POST();
}

// ---------------------------------------------------------------------------------------
// sumflux: time-averaged mass fluxes over the acoustic steps (for scalar advection).
// Pointwise; per-array ranges follow the Fortran (ru_m to ite, rv_m to jte, ww_m to kte).
// ---------------------------------------------------------------------------------------
__global__ void k_sumflux(const float *ru, const float *rv, const float *ww, const float *u_lin,
                          const float *v_lin, const float *ww_lin, const float *muu,
                          const float *muv, const float *c1h, const float *c2h, float *ru_m,
                          float *rv_m, float *ww_m, const float *msfuy, const float *msfvx_inv,
                          int iteration, int nsmall, wrf_dims d, int mini, int minj, int mink) {
  int i = d.its + blockIdx.x * blockDim.x + threadIdx.x;
  int j = d.jts + blockIdx.y * blockDim.y + threadIdx.y;
  if (i > d.ite || j > d.jte) return;
  Idx3 x3(d);
  Idx2 x2(d);
  const long ij = x2(i, j);
  const bool in_i = i <= mini, in_j = j <= minj;
  const float rn = (float)nsmall;
  for (int k = d.kts; k <= d.kte; ++k) {
    long ik = x3(i, k, j);
    const bool in_k = k <= mink;
    if (iteration == 1) {
      ru_m[ik] = 0.f;
      rv_m[ik] = 0.f;
      ww_m[ik] = 0.f;
    }
    const bool du = in_j && in_k;          // i = its..ite
    const bool dv = in_i && in_k;          // j = jts..jte
    const bool dw = in_i && in_j;          // k = kts..kte
    if (du) ru_m[ik] = ru_m[ik] + ru[ik];
    if (dv) rv_m[ik] = rv_m[ik] + rv[ik];
    if (dw) ww_m[ik] = ww_m[ik] + ww[ik];
    if (iteration == nsmall) {
      float c1 = K1(c1h, k, d), c2 = K1(c2h, k, d);
      if (du) ru_m[ik] = ru_m[ik] / rn + (c1 * muu[ij] + c2) * u_lin[ik] / msfuy[ij];
      if (dv) rv_m[ik] = rv_m[ik] / rn + (c1 * muv[ij] + c2) * v_lin[ik] * msfvx_inv[ij];
      if (dw) ww_m[ik] = ww_m[ik] / rn + ww_lin[ik];
    }
  }
}

void sumflux_hip(const float *ru, const float *rv, const float *ww, const float *u_lin,
                 const float *v_lin, const float *ww_lin, const float *muu, const float *muv,
                 const float *c1h, const float *c2h, const float *c1f, const float *c2f,
                 const float *c3h, const float *c4h, const float *c3f, const float *c4f,
                 float *ru_m, float *rv_m, float *ww_m, const float *epssm, const float *msfux,
                 const float *msfuy, const float *msfvx, const float *msfvx_inv,
                 const float *msfvy, const int *iteration, const int *number_of_small_timesteps,
                 const wrf_dims *dp) {
  const wrf_dims d = *dp;
  if (d.ite < d.its || d.jte < d.jts) return;
  int mini = std::min(d.ide - 1, d.ite), minj = std::min(d.jde - 1, d.jte),
      mink = std::min(d.kde - 1, d.kte);
  hipLaunchKernelGGL(k_sumflux, wrf_grid2d(d.its, d.ite, d.jts, d.jte), wrf_block2d(), 0,
                     wrf_gpu_stream(), DEV(const float, ru), DEV(const float, rv),
                     DEV(const float, ww), DEV(const float, u_lin), DEV(const float, v_lin),
                     DEV(const float, ww_lin), DEV(const float, muu), DEV(const float, muv),
                     DEV(const float, c1h), DEV(const float, c2h), DEV(float, ru_m),
                     DEV(float, rv_m), DEV(float, ww_m), DEV(const float, msfuy),
                     DEV(const float, msfvx_inv), *iteration, *number_of_small_timesteps, d, mini,
                     minj, mink);
  WRF_KERNEL_POST();
}

// ---------------------------------------------------------------------------------------
// small_step_prep: save the large-step state and convert prognostics to the perturbation
// (coupled, time-differenced) variables used in the acoustic loop. Pointwise per column; the
// thread grid covers the union of the mass, u- and v-staggered ranges.
// ---------------------------------------------------------------------------------------
struct PrepArgs {
  float *u_1, *u_2, *v_1, *v_2, *w_1, *w_2, *t_1, *t_2, *ph_1, *ph_2, *mu_1, *mu_2, *muus, *muvs,
      *muts, *mudf, *u_save, *v_save, *w_save, *t_save, *ph_save, *mu_save, *ww_save, *c2a;
  const float *mub, *muu, *muv, *mut, *c1h, *c2h, *c1f, *c2f, *ww, *pb, *p, *alt, *msfuy,
      *msfvx_inv, *msfty;
  int rk_step;
};

__global__ void k_small_step_prep(PrepArgs A, wrf_dims d, int i_start, int i_end, int i_endu,
                                  int j_start, int j_end, int j_endv, int k_start, int k_end) {
  int i = i_start + blockIdx.x * blockDim.x + threadIdx.x;
  int j = j_start + blockIdx.y * blockDim.y + threadIdx.y;
  if (i > i_endu || j > j_endv) return;  // i_endu >= i_end, j_endv >= j_end
  Idx3 x3(d);
  Idx2 x2(d);
  const long ij = x2(i, j);
  const bool m = (i <= i_end && j <= j_end);  // mass point
  const bool pu = (j <= j_end);               // u point (i up to i_endu)
  const bool pv = (i <= i_end);               // v point (j up to j_endv)
  const int kde = d.kde;
  const int kw_end = std::min(kde, d.kte);
  // ---- 2D column-mass variables (only own-point writes; neighbour reads are of mub/mu_1,
  //      which are not written in the branch that reads them) ----
  if (A.rk_step == 1) {
    if (m) {
      A.mu_1[ij] = A.mu_2[ij];
      A.ww_save[x3(i, kde, j)] = 0.f;
      A.ww_save[x3(i, 1, j)] = 0.f;
      A.mudf[ij] = 0.f;
    }
  }
  if (A.rk_step == 1) {
    if (m) A.muts[ij] = A.mub[ij] + A.mu_2[ij];
    if (pu) A.muus[ij] = A.muu[ij];
    if (pv) A.muvs[ij] = A.muv[ij];
    if (m) {
      A.mu_save[ij] = A.mu_2[ij];
      A.mu_2[ij] = 0.f;
    }
  } else {
    if (m) A.muts[ij] = A.mub[ij] + A.mu_1[ij];
    if (pu) A.muus[ij] = 0.5f * (A.mub[ij] + A.mu_1[ij] + A.mub[ij - 1] + A.mu_1[ij - 1]);
    if (pv) A.muvs[ij] = 0.5f * (A.mub[ij] + A.mu_1[ij] + A.mub[ij - x2.ni] + A.mu_1[ij - x2.ni]);
    if (m) {
      A.mu_save[ij] = A.mu_2[ij];
      A.mu_2[ij] = A.mu_1[ij] - A.mu_2[ij];
    }
  }
  if (m) {
    A.ww_save[x3(i, kde, j)] = 0.f;
    A.ww_save[x3(i, 1, j)] = 0.f;
  }
  // ---- 3D ----
  if (A.rk_step == 1) {
    for (int k = k_start; k <= k_end; ++k) {
      long ik = x3(i, k, j);
      if (pu) A.u_1[ik] = A.u_2[ik];
      if (pv) A.v_1[ik] = A.v_2[ik];
      if (m) A.t_1[ik] = A.t_2[ik];
    }
    if (m)
      for (int k = k_start; k <= kw_end; ++k) {
        long ik = x3(i, k, j);
        A.w_1[ik] = A.w_2[ik];
        A.ph_1[ik] = A.ph_2[ik];
      }
  }
  const float muts = m ? A.muts[ij] : 0.f, mut = m ? A.mut[ij] : 0.f;
  for (int k = k_start; k <= k_end; ++k) {
    long ik = x3(i, k, j);
    float c1 = K1(A.c1h, k, d), c2 = K1(A.c2h, k, d);
    if (m) A.c2a[ik] = wrfc::cpovcv * (A.pb[ik] + A.p[ik]) / A.alt[ik];
    if (pu) {
      float u2 = A.u_2[ik];
      A.u_save[ik] = u2;
      A.u_2[ik] = ((c1 * A.muus[ij] + c2) * A.u_1[ik] - (c1 * A.muu[ij] + c2) * u2) / A.msfuy[ij];
    }
    if (pv) {
      float v2 = A.v_2[ik];
      A.v_save[ik] = v2;
      A.v_2[ik] = ((c1 * A.muvs[ij] + c2) * A.v_1[ik] - (c1 * A.muv[ij] + c2) * v2) * A.msfvx_inv[ij];
    }
    if (m) {
      float t2 = A.t_2[ik];
      A.t_save[ik] = t2;
      A.t_2[ik] = (c1 * muts + c2) * A.t_1[ik] - (c1 * mut + c2) * t2;
    }
  }
  if (m) {
    for (int k = k_start; k <= kde; ++k) {
      long ik = x3(i, k, j);
      float c1 = K1(A.c1f, k, d), c2 = K1(A.c2f, k, d);
      float w2 = A.w_2[ik];
      A.w_save[ik] = w2;
      A.w_2[ik] = ((c1 * muts + c2) * A.w_1[ik] - (c1 * mut + c2) * w2) / A.msfty[ij];
      float p2 = A.ph_2[ik];
      A.ph_save[ik] = p2;
      A.ph_2[ik] = A.ph_1[ik] - p2;
    }
    for (int k = k_start; k <= kde; ++k) A.ww_save[x3(i, k, j)] = A.ww[x3(i, k, j)];
  }
}

void small_step_prep_hip(float *u_1, float *u_2, float *v_1, float *v_2, float *w_1, float *w_2,
                         float *t_1, float *t_2, float *ph_1, float *ph_2, const float *mub,
                         float *mu_1, float *mu_2, const float *muu, float *muus,
                         const float *muv, float *muvs, const float *mut, float *muts,
                         float *mudf, const float *c1h, const float *c2h, const float *c1f,
                         const float *c2f, const float *c3h, const float *c4h, const float *c3f,
                         const float *c4f, float *u_save, float *v_save, float *w_save,
                         float *t_save, float *ph_save, float *mu_save, const float *ww,
                         float *ww_save, float *c2a, const float *pb, const float *p,
                         const float *alt, const float *msfux, const float *msfuy,
                         const float *msfvx, const float *msfvx_inv, const float *msfvy,
                         const float *msftx, const float *msfty, const float *rdx,
                         const float *rdy, const int *rk_step, const wrf_dims *dp) {
  const wrf_dims d = *dp;
  int i_start = d.its, i_end = std::min(d.ite, d.ide - 1);
  int j_start = d.jts, j_end = std::min(d.jte, d.jde - 1);
  int k_start = d.kts, k_end = std::min(d.kte, d.kde - 1);
  int i_endu = d.ite, j_endv = d.jte;
  if (i_endu < i_start || j_endv < j_start) return;
  PrepArgs A;
  A.u_1 = DEV(float, u_1); A.u_2 = DEV(float, u_2); A.v_1 = DEV(float, v_1); A.v_2 = DEV(float, v_2);
  A.w_1 = DEV(float, w_1); A.w_2 = DEV(float, w_2); A.t_1 = DEV(float, t_1); A.t_2 = DEV(float, t_2);
  A.ph_1 = DEV(float, ph_1); A.ph_2 = DEV(float, ph_2);
  A.mu_1 = DEV(float, mu_1); A.mu_2 = DEV(float, mu_2);
  A.muus = DEV(float, muus); A.muvs = DEV(float, muvs); A.muts = DEV(float, muts);
  A.mudf = DEV(float, mudf);
  A.u_save = DEV(float, u_save); A.v_save = DEV(float, v_save); A.w_save = DEV(float, w_save);
  A.t_save = DEV(float, t_save); A.ph_save = DEV(float, ph_save); A.mu_save = DEV(float, mu_save);
  A.ww_save = DEV(float, ww_save); A.c2a = DEV(float, c2a);
  A.mub = DEV(const float, mub); A.muu = DEV(const float, muu); A.muv = DEV(const float, muv);
  A.mut = DEV(const float, mut); A.c1h = DEV(const float, c1h); A.c2h = DEV(const float, c2h);
  A.c1f = DEV(const float, c1f); A.c2f = DEV(const float, c2f); A.ww = DEV(const float, ww);
  A.pb = DEV(const float, pb); A.p = DEV(const float, p); A.alt = DEV(const float, alt);
  A.msfuy = DEV(const float, msfuy); A.msfvx_inv = DEV(const float, msfvx_inv);
  A.msfty = DEV(const float, msfty);
  A.rk_step = *rk_step;
  hipLaunchKernelGGL(k_small_step_prep, wrf_grid2d(i_start, i_endu, j_start, j_endv),
                     wrf_block2d(), 0, wrf_gpu_stream(), A, d, i_start, i_end, i_endu, j_start,
                     j_end, j_endv, k_start, k_end);
  WRF_KERNEL_POST();
}

// ---------------------------------------------------------------------------------------
// small_step_finish: recover the full prognostic variables after the acoustic loop.
// ---------------------------------------------------------------------------------------
struct FinishArgs {
  float *u_2, *v_2, *w_2, *t_2, *ph_2, *ww, *mu_2;
  const float *ww1, *mut, *muts, *muu, *muus, *muv, *muvs, *c1h, *c2h, *c1f, *c2f, *u_save,
      *v_save, *w_save, *t_save, *ph_save, *mu_save, *msfuy, *msfvx, *msfty, *h_diabatic;
  float dts_n;  // dts * number_of_small_timesteps
  int last_rk;  // rk_step >= rk_order
};

__global__ void k_small_step_finish(FinishArgs A, wrf_dims d, int i_start, int i_end, int i_endu,
                                    int j_start, int j_end, int j_endv) {
  int i = i_start + blockIdx.x * blockDim.x + threadIdx.x;
  int j = j_start + blockIdx.y * blockDim.y + threadIdx.y;
  if (i > i_endu || j > j_endv) return;
  Idx3 x3(d);
  Idx2 x2(d);
  const long ij = x2(i, j);
  const bool m = (i <= i_end && j <= j_end), pu = (j <= j_end), pv = (i <= i_end);
  for (int k = d.kds; k <= d.kde - 1; ++k) {
    long ik = x3(i, k, j);
    float c1 = K1(A.c1h, k, d), c2 = K1(A.c2h, k, d);
    if (pv)
      A.v_2[ik] = (A.msfvx[ij] * A.v_2[ik] + A.v_save[ik] * (c1 * A.muv[ij] + c2)) / (c1 * A.muvs[ij] + c2);
    if (pu)
      A.u_2[ik] = (A.msfuy[ij] * A.u_2[ik] + A.u_save[ik] * (c1 * A.muu[ij] + c2)) / (c1 * A.muus[ij] + c2);
  }
  if (!m) return;
  const float mut = A.mut[ij], muts = A.muts[ij];
  for (int k = d.kds; k <= d.kde; ++k) {
    long ik = x3(i, k, j);
    float c1 = K1(A.c1f, k, d), c2 = K1(A.c2f, k, d);
    A.w_2[ik] = (A.msfty[ij] * A.w_2[ik] + A.w_save[ik] * (c1 * mut + c2)) / (c1 * muts + c2);
    A.ph_2[ik] = A.ph_2[ik] + A.ph_save[ik];
    A.ww[ik] = A.ww[ik] + A.ww1[ik];
  }
  for (int k = d.kds; k <= d.kde - 1; ++k) {
    long ik = x3(i, k, j);
    float c1 = K1(A.c1h, k, d), c2 = K1(A.c2h, k, d);
    if (!A.last_rk)
      A.t_2[ik] = (A.t_2[ik] + A.t_save[ik] * (c1 * mut + c2)) / (c1 * muts + c2);
    else
      A.t_2[ik] = (A.t_2[ik] - A.dts_n * (c1 * mut + c2) * A.h_diabatic[ik] +
                   A.t_save[ik] * (c1 * mut + c2)) / (c1 * muts + c2);
  }
  A.mu_2[ij] = A.mu_2[ij] + A.mu_save[ij];
}

void small_step_finish_hip(float *u_2, const float *u_1, float *v_2, const float *v_1, float *w_2,
                           const float *w_1, float *t_2, const float *t_1, float *ph_2,
                           const float *ph_1, float *ww, const float *ww1, float *mu_2,
                           float *mu_1, float *mut, float *muts, float *muu, float *muus,
                           float *muv, float *muvs, const float *c1h, const float *c2h,
                           const float *c1f, const float *c2f, const float *c3h,
                           const float *c4h, const float *c3f, const float *c4f,
                           const float *u_save, const float *v_save, const float *w_save,
                           const float *t_save, const float *ph_save, float *mu_save,
                           const float *msfux, const float *msfuy, const float *msfvx,
                           const float *msfvy, const float *msftx, const float *msfty,
                           const float *h_diabatic, const int *number_of_small_timesteps,
                           const float *dts, const int *rk_step, const int *rk_order,
                           const wrf_dims *dp) {
  const wrf_dims d = *dp;
  int i_start = d.its, i_end = std::min(d.ite, d.ide - 1);
  int j_start = d.jts, j_end = std::min(d.jte, d.jde - 1);
  int i_endu = d.ite, j_endv = d.jte;
  if (i_endu < i_start || j_endv < j_start) return;
  FinishArgs A;
  A.u_2 = DEV(float, u_2); A.v_2 = DEV(float, v_2); A.w_2 = DEV(float, w_2);
  A.t_2 = DEV(float, t_2); A.ph_2 = DEV(float, ph_2); A.ww = DEV(float, ww);
  A.mu_2 = DEV(float, mu_2); A.ww1 = DEV(const float, ww1);
  A.mut = DEV(const float, mut); A.muts = DEV(const float, muts);
  A.muu = DEV(const float, muu); A.muus = DEV(const float, muus);
  A.muv = DEV(const float, muv); A.muvs = DEV(const float, muvs);
  A.c1h = DEV(const float, c1h); A.c2h = DEV(const float, c2h);
  A.c1f = DEV(const float, c1f); A.c2f = DEV(const float, c2f);
  A.u_save = DEV(const float, u_save); A.v_save = DEV(const float, v_save);
  A.w_save = DEV(const float, w_save); A.t_save = DEV(const float, t_save);
  A.ph_save = DEV(const float, ph_save); A.mu_save = DEV(const float, mu_save);
  A.msfuy = DEV(const float, msfuy); A.msfvx = DEV(const float, msfvx);
  A.msfty = DEV(const float, msfty); A.h_diabatic = DEV(const float, h_diabatic);
  A.dts_n = *dts * (float)(*number_of_small_timesteps);
  A.last_rk = (*rk_step < *rk_order) ? 0 : 1;
  hipLaunchKernelGGL(k_small_step_finish, wrf_grid2d(i_start, i_endu, j_start, j_endv),
                     wrf_block2d(), 0, wrf_gpu_stream(), A, d, i_start, i_end, i_endu, j_start,
                     j_end, j_endv);
  WRF_KERNEL_POST();
}
