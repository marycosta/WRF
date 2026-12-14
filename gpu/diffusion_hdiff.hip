// diffusion_hdiff.hip -- 2nd-order horizontal diffusion (diff_opt=2) from
// dyn_em/module_diffusion_em.F: horizontal_diffusion_u_2, _v_2, _w_2, horizontal_diffusion_s.
//
// Only the sfs_opt=0 / m_opt=0 path of the cal_titau_* helpers is ported (the dispatchers
// only send that case to the GPU), so nba_mij and tke are never read.  The titau / H
// temporaries are pointwise functions of the inputs, so each thread (one (i,j) column)
// recomputes the values it needs with the exact Fortran expressions; no scratch buffers.
// Operation order follows the Fortran (built with -ffp-contract=off) for bitwise agreement.
#include "wrf_gpu_protos.h"

#define HD_LAUNCH2D(kern, is, ie, js, je, ...)                                                  \
  do {                                                                                        \
    if ((ie) >= (is) && (je) >= (js)) {                                                       \
      hipLaunchKernelGGL(kern, wrf_grid2d(is, ie, js, je), wrf_block2d(), 0, wrf_gpu_stream(), \
                         __VA_ARGS__);                                                        \
      WRF_KERNEL_POST();                                                                      \
    }                                                                                         \
  } while (0)
#define HD_THREAD_IJ(is, ie, js, je)                             \
  int i = (is) + blockIdx.x * blockDim.x + threadIdx.x;          \
  int j = (js) + blockIdx.y * blockDim.y + threadIdx.y;          \
  if (i > (ie) || j > (je)) return;

namespace {
using wrfc::g;

struct HdBounds { int is, ie, js, je; };

// Loop bounds of the *_cpu routines. ish/jsh (mass-staggered in that direction):
// true => end at MIN(e,de-1), bc -> de-2;  false => end at e, bc -> de-1.
inline HdBounds hd_bounds(const int *cfl, const wrf_dims &d, bool ish, bool jsh) {
  const bool spec = cfl[0] || cfl[1];
  HdBounds b;
  b.is = d.its;
  b.ie = ish ? std::min(d.ite, d.ide - 1) : d.ite;
  b.js = d.jts;
  b.je = jsh ? std::min(d.jte, d.jde - 1) : d.jte;
  if (cfl[2] || spec) b.is = std::max(d.ids + 1, d.its);
  if (cfl[3] || spec) b.ie = std::min(ish ? d.ide - 2 : d.ide - 1, d.ite);
  if (cfl[4] || spec) b.js = std::max(d.jds + 1, d.jts);
  if (cfl[5] || spec) b.je = std::min(jsh ? d.jde - 2 : d.jde - 1, d.jte);
  if (cfl[6]) { b.is = d.its; b.ie = ish ? std::min(d.ite, d.ide - 1) : d.ite; }
  return b;
}

// ---- cal_titau helpers (sfs_opt=0, m_opt=0) ----
// titau_11_22_33 = - rho * xkx * defor
__device__ inline float t11(const float *rho, const float *xkx, const float *defor, long p) {
  return -(rho[p] * xkx[p] * defor[p]);
}
// titau_12_21 (averaged over i-1,j-1)
__device__ inline float t12(const float *rho, const float *xkx, const float *defor, long p,
                            long oi, long oj) {
  float rhoavg = 0.25f * (rho[p - oi] + rho[p] + rho[p - oi - oj] + rho[p - oj]);
  float xkxavg = rhoavg * 0.25f * (xkx[p - oi] + xkx[p] + xkx[p - oi - oj] + xkx[p - oj]);
  return -(xkxavg * defor[p]);
}
// titau_13_31 (x) / titau_23_32 (ydir); zero at kts and ktf+1
__device__ inline float t13(const float *rho, const float *xkx, const float *defor,
                            const float *fnm, const float *fnp, const Idx3 &x3, const wrf_dims &d,
                            int i, int k, int j, int ktf, bool ydir) {
  if (k == d.kts || k == ktf + 1) return 0.0f;
  const long p = x3(i, k, j), pk = x3(i, k - 1, j);
  const long oh = ydir ? (long)x3.ni * x3.nk : 1;
  const float fm = K1(fnm, k, d), fp = K1(fnp, k, d);
  float rhoavg, xkxavg;
  if (!ydir) {
    rhoavg = 0.5f * (fm * (rho[p - oh] + rho[p]) + fp * (rho[pk - oh] + rho[pk]));
    xkxavg = rhoavg * 0.5f * (fm * (xkx[p] + xkx[p - oh]) + fp * (xkx[pk] + xkx[pk - oh]));
  } else {
    rhoavg = 0.5f * (fm * (rho[p] + rho[p - oh]) + fp * (rho[pk] + rho[pk - oh]));
    xkxavg = rhoavg * 0.5f * (fm * (xkx[p] + xkx[p - oh]) + fp * (xkx[pk] + xkx[pk - oh]));
  }
  return -(xkxavg * defor[p]);
}

// =======================================================================================
// u
// =======================================================================================
__global__ void hdiff_u_k(float *tend, const float *d11, const float *d12, const float *msfux,
                          const float *msfuy, const float *xkmh, float rdx, float rdy,
                          const float *fnm, const float *fnp, const float *dnw, const float *zx,
                          const float *zy, const float *rdzw, const float *rho, wrf_dims d,
                          int is, int ie, int js, int je) {
  HD_THREAD_IJ(is, ie, js, je);
  const Idx3 x3(d); const Idx2 x2(d);
  const int ktf = min(d.kte, d.kde - 1);
  const long oj = (long)x3.ni * x3.nk;
  // titau1 = t11(defor11) at i-1,i; titau2 = t12(defor12) at j,j+1
  auto T1 = [&](int ii, int k) { return t11(rho, xkmh, d11, x3(ii, k, j)); };
  auto T2 = [&](int jj, int k) { return t12(rho, xkmh, d12, x3(i, k, jj), 1, oj); };
  auto avg1 = [&](int k) -> float {
    if (k == d.kts || k == ktf + 1) return 0.f;
    return 0.5f * (K1(fnm, k, d) * (T1(i - 1, k) + T1(i, k)) + K1(fnp, k, d) * (T1(i - 1, k - 1) + T1(i, k - 1)));
  };
  auto avg2 = [&](int k) -> float {
    if (k == d.kts || k == ktf + 1) return 0.f;
    return 0.5f * (K1(fnm, k, d) * (T2(j + 1, k) + T2(j, k)) + K1(fnp, k, d) * (T2(j + 1, k - 1) + T2(j, k - 1)));
  };
  const float mux = msfux[x2(i, j)], muy = msfuy[x2(i, j)];
  const float mrdx = mux * rdx, mrdy = muy * rdy;
  float a1 = avg1(d.kts), a2 = avg2(d.kts);
  for (int k = d.kts; k <= ktf; ++k) {
    const long p = x3(i, k, j);
    float zxu = 0.5f * (zx[p] + zx[x3(i, k + 1, j)]);
    float zyu = 0.125f * (zy[x3(i - 1, k, j)] + zy[p] + zy[x3(i - 1, k, j + 1)] + zy[x3(i, k, j + 1)] +
                          zy[x3(i - 1, k + 1, j)] + zy[x3(i, k + 1, j)] + zy[x3(i - 1, k + 1, j + 1)] +
                          zy[x3(i, k + 1, j + 1)]);
    float b1 = avg1(k + 1), b2 = avg2(k + 1);
    float tmpdz = (1.f / rdzw[p] + 1.f / rdzw[x3(i - 1, k, j)]) / 2.f;
    tend[p] = tend[p] + g * tmpdz / K1(dnw, k, d) *
                            (mrdx * (T1(i, k) - T1(i - 1, k)) + mrdy * (T2(j + 1, k) - T2(j, k)) -
                             mux * zxu * (b1 - a1) / tmpdz - muy * zyu * (b2 - a2) / tmpdz);
    a1 = b1; a2 = b2;
  }
}

// =======================================================================================
// v
// =======================================================================================
__global__ void hdiff_v_k(float *tend, const float *d12, const float *d22, const float *msfvx,
                          const float *msfvy, const float *xkmh, float rdx, float rdy,
                          const float *fnm, const float *fnp, const float *dnw, const float *zx,
                          const float *zy, const float *rdzw, const float *rho, wrf_dims d,
                          int is, int ie, int js, int je) {
  HD_THREAD_IJ(is, ie, js, je);
  const Idx3 x3(d); const Idx2 x2(d);
  const int ktf = min(d.kte, d.kde - 1);
  const long oj = (long)x3.ni * x3.nk;
  // titau1 = t12(defor12) at i,i+1; titau2 = t11(defor22) at j-1,j
  auto T1 = [&](int ii, int k) { return t12(rho, xkmh, d12, x3(ii, k, j), 1, oj); };
  auto T2 = [&](int jj, int k) { return t11(rho, xkmh, d22, x3(i, k, jj)); };
  auto avg1 = [&](int k) -> float {
    if (k == d.kts || k == ktf + 1) return 0.f;
    return 0.5f * (K1(fnm, k, d) * (T1(i + 1, k) + T1(i, k)) + K1(fnp, k, d) * (T1(i + 1, k - 1) + T1(i, k - 1)));
  };
  auto avg2 = [&](int k) -> float {
    if (k == d.kts || k == ktf + 1) return 0.f;
    return 0.5f * (K1(fnm, k, d) * (T2(j - 1, k) + T2(j, k)) + K1(fnp, k, d) * (T2(j - 1, k - 1) + T2(j, k - 1)));
  };
  const float mvx = msfvx[x2(i, j)], mvy = msfvy[x2(i, j)];
  const float mrdx = mvx * rdx, mrdy = mvy * rdy;
  float a1 = avg1(d.kts), a2 = avg2(d.kts);
  for (int k = d.kts; k <= ktf; ++k) {
    const long p = x3(i, k, j);
    float zxv = 0.125f * (zx[p] + zx[x3(i + 1, k, j)] + zx[x3(i, k, j - 1)] + zx[x3(i + 1, k, j - 1)] +
                          zx[x3(i, k + 1, j)] + zx[x3(i + 1, k + 1, j)] + zx[x3(i, k + 1, j - 1)] +
                          zx[x3(i + 1, k + 1, j - 1)]);
    float zyv = 0.5f * (zy[p] + zy[x3(i, k + 1, j)]);
    float b1 = avg1(k + 1), b2 = avg2(k + 1);
    float tmpdz = (1.f / rdzw[p] + 1.f / rdzw[x3(i, k, j - 1)]) / 2.f;
    tend[p] = tend[p] + g * tmpdz / K1(dnw, k, d) *
                            (mrdy * (T2(j, k) - T2(j - 1, k)) + mrdx * (T1(i + 1, k) - T1(i, k)) -
                             mvx * zxv * (b1 - a1) / tmpdz - mvy * zyv * (b2 - a2) / tmpdz);
    a1 = b1; a2 = b2;
  }
}

// =======================================================================================
// w
// =======================================================================================
__global__ void hdiff_w_k(float *tend, const float *d13, const float *d23, const float *msftx,
                          const float *msfty, const float *xkmv, float rdx, float rdy,
                          const float *fnm, const float *fnp, const float *dn, const float *zx,
                          const float *zy, const float *rdz, const float *rho, wrf_dims d,
                          int is, int ie, int js, int je) {
  HD_THREAD_IJ(is, ie, js, je);
  const Idx3 x3(d); const Idx2 x2(d);
  const int ktf = min(d.kte, d.kde - 1);
  // titau1 = titau31 at i,i+1; titau2 = titau32 at j,j+1
  auto T1 = [&](int ii, int k) { return t13(rho, xkmv, d13, fnm, fnp, x3, d, ii, k, j, ktf, false); };
  auto T2 = [&](int jj, int k) { return t13(rho, xkmv, d23, fnm, fnp, x3, d, i, k, jj, ktf, true); };
  auto avg1 = [&](int k) -> float {
    if (k == ktf + 1) return 0.f;
    return 0.25f * (T1(i + 1, k + 1) + T1(i, k + 1) + T1(i + 1, k) + T1(i, k));
  };
  auto avg2 = [&](int k) -> float {
    if (k == ktf + 1) return 0.f;
    return 0.25f * (T2(j + 1, k + 1) + T2(j, k + 1) + T2(j + 1, k) + T2(j, k));
  };
  const float mtx = msftx[x2(i, j)], mty = msfty[x2(i, j)];
  const float mrdx = mtx * rdx, mrdy = mty * rdy;
  float a1 = avg1(d.kts), a2 = avg2(d.kts);
  for (int k = d.kts + 1; k <= ktf; ++k) {
    const long p = x3(i, k, j);
    float zxw = 0.5f * (zx[p] + zx[x3(i + 1, k, j)]);
    float zyw = 0.5f * (zy[p] + zy[x3(i, k, j + 1)]);
    float b1 = avg1(k), b2 = avg2(k);
    const float rz = rdz[p];
    tend[p] = tend[p] + g / (K1(dn, k, d) * rz) *
                            (mrdx * (T1(i + 1, k) - T1(i, k)) + mrdy * (T2(j + 1, k) - T2(j, k)) -
                             mty * rz * (zxw * (b1 - a1) + zyw * (b2 - a2)));
    a1 = b1; a2 = b2;
  }
}

// =======================================================================================
// scalar
// =======================================================================================
struct SArgs {
  float *tend;
  const float *var, *msftx, *msfty, *msfux, *msfvy, *xkhh, *fnm, *fnp, *zx, *zy, *rdzw, *dnw,
      *dn, *rho;
  float rdx, rdy, cf1, cf2, cf3;
  int doing_tke;
};

// First-level average of var to w levels at the u (ydir=0) or v (ydir=1) point (i,k,j).
__device__ inline float s_havg(const SArgs &A, const Idx3 &x3, const wrf_dims &d, int i, int k,
                               int j, int ktf, bool ydir) {
  const float *var = A.var;
  const long o = ydir ? (long)x3.ni * x3.nk : 1;
  if (k == d.kts) {
    const long p1 = x3(i, 1, j), p2 = x3(i, 2, j), p3 = x3(i, 3, j);
    return 0.5f * (A.cf1 * var[p1] + A.cf2 * var[p2] + A.cf3 * var[p3] + A.cf1 * var[p1 - o] +
                   A.cf2 * var[p2 - o] + A.cf3 * var[p3 - o]);
  }
  if (k == ktf + 1) {
    const int k1 = d.kte - 1, k2 = d.kte - 2;
    const long p1 = x3(i, k1, j), p2 = x3(i, k2, j);
    const float dw = K1(A.dnw, k1, d), dd = K1(A.dn, k1, d);
    return 0.5f * (var[p1] + (var[p1] - var[p2]) * 0.5f * dw / dd + var[p1 - o] +
                   (var[p1 - o] - var[p2 - o]) * 0.5f * dw / dd);
  }
  const long p = x3(i, k, j), pk = x3(i, k - 1, j);
  return 0.5f * (K1(A.fnm, k, d) * (var[p - o] + var[p]) + K1(A.fnp, k, d) * (var[pk - o] + var[pk]));
}

// H1 (ydir=0) / H2 (ydir=1) at (i,k,j), kts<=k<=ktf
__device__ inline float s_h(const SArgs &A, const Idx3 &x3, const Idx2 &x2, const wrf_dims &d,
                            int i, int k, int j, int ktf, bool ydir) {
  const long o = ydir ? (long)x3.ni * x3.nk : 1;
  const long p = x3(i, k, j), pk1 = x3(i, k + 1, j);
  const float xkxavg = 0.5f * (A.xkhh[p - o] + A.xkhh[p]) * 0.5f * (A.rho[p - o] + A.rho[p]);
  const float tmpz = ydir ? 0.5f * (A.zy[p] + A.zy[pk1]) : 0.5f * (A.zx[p] + A.zx[pk1]);
  const float rdzx = 2.f / (1.f / A.rdzw[p] + 1.f / A.rdzw[p - o]);
  const float hp = s_havg(A, x3, d, i, k + 1, j, ktf, ydir), h0 = s_havg(A, x3, d, i, k, j, ktf, ydir);
  const float msf = ydir ? A.msfvy[x2(i, j)] : A.msfux[x2(i, j)];
  const float rd = ydir ? A.rdy : A.rdx;
  return -(msf * xkxavg * (rd * (A.var[p] - A.var[p - o]) - tmpz * (hp - h0) * rdzx));
}

__global__ void hdiff_s_k(SArgs A, wrf_dims d, int is, int ie, int js, int je) {
  HD_THREAD_IJ(is, ie, js, je);
  const Idx3 x3(d); const Idx2 x2(d);
  const int ktf = min(d.kte, d.kde - 1);
  auto H1 = [&](int ii, int k) { return s_h(A, x3, x2, d, ii, k, j, ktf, false); };
  auto H2 = [&](int jj, int k) { return s_h(A, x3, x2, d, i, k, jj, ktf, true); };
  auto avg1 = [&](int k) -> float {
    if (k == d.kts || k == ktf + 1) return 0.f;
    return 0.5f * (K1(A.fnm, k, d) * (H1(i + 1, k) + H1(i, k)) + K1(A.fnp, k, d) * (H1(i + 1, k - 1) + H1(i, k - 1)));
  };
  auto avg2 = [&](int k) -> float {
    if (k == d.kts || k == ktf + 1) return 0.f;
    return 0.5f * (K1(A.fnm, k, d) * (H2(j + 1, k) + H2(j, k)) + K1(A.fnp, k, d) * (H2(j + 1, k - 1) + H2(j, k - 1)));
  };
  const float mtx = A.msftx[x2(i, j)], mty = A.msfty[x2(i, j)];
  const float mrdx = mtx * A.rdx, mrdy = mty * A.rdy;
  float a1 = avg1(d.kts), a2 = avg2(d.kts);
  for (int k = d.kts; k <= ktf; ++k) {
    const long p = x3(i, k, j);
    const float zxm = 0.25f * (A.zx[p] + A.zx[x3(i + 1, k, j)] + A.zx[x3(i, k + 1, j)] + A.zx[x3(i + 1, k + 1, j)]);
    const float zym = 0.25f * (A.zy[p] + A.zy[x3(i, k, j + 1)] + A.zy[x3(i, k + 1, j)] + A.zy[x3(i, k + 1, j + 1)]);
    const float b1 = avg1(k + 1), b2 = avg2(k + 1);
    const float rw = A.rdzw[p];
    const float t0 = A.tend[p];
    float t = t0 + g / (K1(A.dnw, k, d) * rw) *
                       (mrdx * (H1(i + 1, k) - H1(i, k)) + mrdy * (H2(j + 1, k) - H2(j, k)) -
                        mtx * zxm * (b1 - a1) * rw - mty * zym * (b2 - a2) * rw);
    if (A.doing_tke) t = t0 + 2.f * (t - t0);
    A.tend[p] = t;
    a1 = b1; a2 = b2;
  }
}
}  // namespace

void horizontal_diffusion_u_2_hip(float *tendency, const float *defor11, const float *defor12, const float *div, float *nba_mij, const int *n_nba_mij, const float *tke, const float *msfux, const float *msfuy, const float *xkmh, const float *rdx, const float *rdy, const float *fnm, const float *fnp, const float *dnw, const float *zx, const float *zy, const float *rdzw, const float *rho, const int *cfl, const wrf_dims *d) {
  HdBounds b = hd_bounds(cfl, *d, false, true);
  HD_LAUNCH2D(hdiff_u_k, b.is, b.ie, b.js, b.je, DEV(float, tendency), DEV(const float, defor11),
              DEV(const float, defor12), DEV(const float, msfux), DEV(const float, msfuy),
              DEV(const float, xkmh), *rdx, *rdy, DEV(const float, fnm), DEV(const float, fnp),
              DEV(const float, dnw), DEV(const float, zx), DEV(const float, zy),
              DEV(const float, rdzw), DEV(const float, rho), *d, b.is, b.ie, b.js, b.je);
}

void horizontal_diffusion_v_2_hip(float *tendency, const float *defor12, const float *defor22, const float *div, float *nba_mij, const int *n_nba_mij, const float *tke, const float *msfvx, const float *msfvy, const float *xkmh, const float *rdx, const float *rdy, const float *fnm, const float *fnp, const float *dnw, const float *zx, const float *zy, const float *rdzw, const float *rho, const int *cfl, const wrf_dims *d) {
  HdBounds b = hd_bounds(cfl, *d, true, false);
  HD_LAUNCH2D(hdiff_v_k, b.is, b.ie, b.js, b.je, DEV(float, tendency), DEV(const float, defor12),
              DEV(const float, defor22), DEV(const float, msfvx), DEV(const float, msfvy),
              DEV(const float, xkmh), *rdx, *rdy, DEV(const float, fnm), DEV(const float, fnp),
              DEV(const float, dnw), DEV(const float, zx), DEV(const float, zy),
              DEV(const float, rdzw), DEV(const float, rho), *d, b.is, b.ie, b.js, b.je);
}

void horizontal_diffusion_w_2_hip(float *tendency, const float *defor13, const float *defor23, const float *div, float *nba_mij, const int *n_nba_mij, const float *tke, const float *msftx, const float *msfty, const float *xkmv, const float *rdx, const float *rdy, const float *fnm, const float *fnp, const float *dn, const float *zx, const float *zy, const float *rdz, const float *rho, const int *cfl, const wrf_dims *d) {
  HdBounds b = hd_bounds(cfl, *d, true, true);
  HD_LAUNCH2D(hdiff_w_k, b.is, b.ie, b.js, b.je, DEV(float, tendency), DEV(const float, defor13),
              DEV(const float, defor23), DEV(const float, msftx), DEV(const float, msfty),
              DEV(const float, xkmv), *rdx, *rdy, DEV(const float, fnm), DEV(const float, fnp),
              DEV(const float, dn), DEV(const float, zx), DEV(const float, zy),
              DEV(const float, rdz), DEV(const float, rho), *d, b.is, b.ie, b.js, b.je);
}

void horizontal_diffusion_s_hip(float *tendency, const float *var, const float *msftx, const float *msfty, const float *msfux, const float *msfuy, const float *msfvx, const float *msfvy, const float *xkhh, const float *rdx, const float *rdy, const float *fnm, const float *fnp, const float *cf1, const float *cf2, const float *cf3, const float *zx, const float *zy, const float *rdz, const float *rdzw, const float *dnw, const float *dn, const float *rho, const int *doing_tke, const int *cfl, const wrf_dims *d) {
  HdBounds b = hd_bounds(cfl, *d, true, true);
  SArgs A;
  A.tend = DEV(float, tendency);
  A.var = DEV(const float, var);
  A.msftx = DEV(const float, msftx); A.msfty = DEV(const float, msfty);
  A.msfux = DEV(const float, msfux); A.msfvy = DEV(const float, msfvy);
  A.xkhh = DEV(const float, xkhh);
  A.fnm = DEV(const float, fnm); A.fnp = DEV(const float, fnp);
  A.zx = DEV(const float, zx); A.zy = DEV(const float, zy);
  A.rdzw = DEV(const float, rdzw); A.dnw = DEV(const float, dnw); A.dn = DEV(const float, dn);
  A.rho = DEV(const float, rho);
  A.rdx = *rdx; A.rdy = *rdy; A.cf1 = *cf1; A.cf2 = *cf2; A.cf3 = *cf3;
  A.doing_tke = *doing_tke;
  HD_LAUNCH2D(hdiff_s_k, b.is, b.ie, b.js, b.je, A, *d, b.is, b.ie, b.js, b.je);
}
