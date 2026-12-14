// tend.hip -- large-step tendency ports from dyn_em/module_big_step_utilities_em.F:
// rhs_ph, w_damp (+ device CFL reductions), curvature, rk_rayleigh_damp.
#include "wrf_gpu_protos.h"
#include <cstring>

#define T_LAUNCH2D(kern, is, ie, js, je, ...)                                                   \
  do {                                                                                        \
    if ((ie) >= (is) && (je) >= (js)) {                                                       \
      hipLaunchKernelGGL(kern, wrf_grid2d(is, ie, js, je), wrf_block2d(), 0, wrf_gpu_stream(), \
                         __VA_ARGS__);                                                        \
      WRF_KERNEL_POST();                                                                      \
    }                                                                                         \
  } while (0)
#define T_THREAD_IJ(is, ie, js, je)                              \
  int i = (is) + blockIdx.x * blockDim.x + threadIdx.x;          \
  int j = (js) + blockIdx.y * blockDim.y + threadIdx.y;          \
  if (i > (ie) || j > (je)) return;

namespace {
constexpr float reradius = 1.f / 6370.0e03f;            // module_model_constants
constexpr float piconst = 3.1415926535897932384626433f;
constexpr float degrad = piconst / 180.f;
constexpr float w_alpha = 0.3f, w_beta = 1.0f;
__device__ inline float amin0(float a) { return (a < 0.f) ? a : 0.f; }  // amin1(a,0.)
__device__ inline float amax0(float a) { return (a > 0.f) ? a : 0.f; }  // amax1(a,0.)
}  // namespace

// =======================================================================================
// rhs_ph: geopotential RHS (vertical advection, gw term, horizontal advection of phi with
// the order-5/6 stencil and its boundary degradation, open-boundary upwind terms).
// =======================================================================================
struct PhArgs {
  float *ph_tend;
  const float *u, *v, *ww, *ph, *ph_old, *phb, *w, *mut, *muuf, *muvf, *c1f, *c2f, *fnm, *fnp,
      *rdnw, *msfux, *msfvy, *msftx, *msfty;
  float cfn, cfn1, rdx, rdy;
  int nonhydro, phi_adv_z, spec, open_xs, open_xe, open_ys, open_ye;
};

// Horizontal flux term subtracted from ph_tend at (i,k,j) for direction dir (0=x, 1=y),
// stencil order ord (6, 4 or 2), top level (k==kte) or interior.
__device__ inline float ph_flux(const PhArgs &A, const Idx3 &x3, const Idx2 &x2, const wrf_dims &d,
                                int i, int k, int j, int dir, int ord, bool top) {
  const long o3 = dir ? (long)x3.ni * x3.nk : 1, o2 = dir ? (long)x2.ni : 1;
  const float *vel = dir ? A.v : A.u, *mu = dir ? A.muvf : A.muuf, *msf = dir ? A.msfvy : A.msfux;
  const float rd = dir ? A.rdy : A.rdx;
  const long ij = x2(i, j), ik = x3(i, k, j), km1 = x3(i, k - 1, j) - ik, km2 = x3(i, k - 2, j) - ik;
  const float c1 = K1(A.c1f, k, d), c2 = K1(A.c2f, k, d);
  // coupled velocity at the face "plus" (offset +1) and the point itself (offset 0)
  auto acoef = [&](long n3, long n2) {
    if (top)
      return (c1 * mu[ij + n2] + c2) * (A.cfn * vel[ik + n3 + km1] + A.cfn1 * vel[ik + n3 + km2]) * msf[ij + n2];
    return (c1 * mu[ij + n2] + c2) * (vel[ik + n3] + vel[ik + n3 + km1]) * msf[ij + n2];
  };
  const float coef = (top ? 0.5f : 0.25f) * rd / A.msfty[ij];
  const float a1 = acoef(o3, o2), a0 = acoef(0, 0);
  const float *ph = A.ph, *phb = A.phb;
  if (ord == 2) {
    float d1 = phb[ik + o3] - phb[ik] + ph[ik + o3] - ph[ik];
    float d0 = phb[ik] - phb[ik - o3] + ph[ik] - ph[ik - o3];
    return coef * (a1 * d1 + a0 * d0);
  }
  if (ord == 4) {
    float s = 8.f * (ph[ik + o3] - ph[ik - o3]) - (ph[ik + 2 * o3] - ph[ik - 2 * o3]) +
              8.f * (phb[ik + o3] - phb[ik - o3]) - (phb[ik + 2 * o3] - phb[ik - 2 * o3]);
    return coef * ((a1 + a0) * (1.f / 12.f) * s);
  }
  float s = 45.f * (ph[ik + o3] - ph[ik - o3]) - 9.f * (ph[ik + 2 * o3] - ph[ik - 2 * o3]) +
            (ph[ik + 3 * o3] - ph[ik - 3 * o3]) + 45.f * (phb[ik + o3] - phb[ik - o3]) -
            9.f * (phb[ik + 2 * o3] - phb[ik - 2 * o3]) + (phb[ik + 3 * o3] - phb[ik - 3 * o3]);
  return coef * ((a1 + a0) * (1.f / 60.f) * s);
}

__device__ inline void ph_apply(const PhArgs &A, const Idx3 &x3, const Idx2 &x2, const wrf_dims &d,
                                int i, int j, int dir, int ord) {
  for (int k = 2; k <= d.kte - 1; ++k) {
    long ik = x3(i, k, j);
    A.ph_tend[ik] = A.ph_tend[ik] - ph_flux(A, x3, x2, d, i, k, j, dir, ord, false);
  }
  long ik = x3(i, d.kte, j);
  A.ph_tend[ik] = A.ph_tend[ik] - ph_flux(A, x3, x2, d, i, d.kte, j, dir, ord, true);
}

__global__ void k_rhs_ph(PhArgs A, wrf_dims d, int itf, int jtf) {
  T_THREAD_IJ(d.its, itf, d.jts, jtf)
  Idx3 x3(d);
  Idx2 x2(d);
  const long ij = x2(i, j);
  const int kte = d.kte, kde = d.kde;
  float *pt = A.ph_tend;
  // ---- vertical advection of phi (wdwn(k) uses level k-1) ----
  auto dphi = [&](int k) {
    return A.ph[x3(i, k, j)] - A.ph[x3(i, k - 1, j)] + A.phb[x3(i, k, j)] - A.phb[x3(i, k - 1, j)];
  };
  auto wdwn = [&](int k) {
    if (A.phi_adv_z == 2) return K1(A.rdnw, k - 1, d) * dphi(k);
    return .5f * (A.ww[x3(i, k, j)] + A.ww[x3(i, k - 1, j)]) * K1(A.rdnw, k - 1, d) * dphi(k);
  };
  if (kte >= 3) {
    float wlo = wdwn(2);
    for (int k = 2; k <= kte - 1; ++k) {
      float whi = wdwn(k + 1);
      long ik = x3(i, k, j);
      if (A.phi_adv_z == 2)
        pt[ik] = pt[ik] - A.ww[ik] * (K1(A.fnm, k, d) * whi + K1(A.fnp, k, d) * wlo);
      else
        pt[ik] = pt[ik] - (K1(A.fnm, k, d) * whi + K1(A.fnp, k, d) * wlo);
      wlo = whi;
    }
  }
  // ---- "gw" term ----
  if (A.nonhydro) {
    pt[x3(i, kde, j)] = 0.f;
    const float m = A.mut[ij], rms = A.msfty[ij];
    for (int k = 2; k <= kte; ++k) {
      long ik = x3(i, k, j);
      pt[ik] = pt[ik] + (K1(A.c1f, k, d) * m + K1(A.c2f, k, d)) * wrfc::g * A.w[ik] / rms;
    }
  }
  // ---- y direction (order <= 6 branch) ----
  const bool ys = A.open_ys || A.spec, ye = A.open_ye || A.spec;
  {
    int js6 = ys ? max(d.jts, d.jds + 3) : d.jts;
    int je6 = ye ? min(jtf, d.jde - 4) : jtf;
    if (j >= js6 && j <= je6) ph_apply(A, x3, x2, d, i, j, 1, 6);
    if (ys && d.jts <= d.jds + 2 && d.jds + 2 <= d.jte && j == d.jds + 2) ph_apply(A, x3, x2, d, i, j, 1, 4);
    if (ye && d.jts <= d.jde - 3 && d.jde - 3 <= d.jte && j == d.jde - 3) ph_apply(A, x3, x2, d, i, j, 1, 4);
    if (ys && d.jts <= d.jds + 1 && d.jds + 1 <= d.jte && j == d.jds + 1) ph_apply(A, x3, x2, d, i, j, 1, 2);
    if (ye && d.jts <= d.jde - 2 && d.jde - 2 <= d.jte && j == d.jde - 2) ph_apply(A, x3, x2, d, i, j, 1, 2);
  }
  // ---- x direction (note: 4th-order columns only for open_xs/xe, not specified) ----
  const bool xs = A.open_xs || A.spec, xe = A.open_xe || A.spec;
  {
    int is6 = xs ? max(d.its, d.ids + 3) : d.its;
    int ie6 = xe ? min(itf, d.ide - 4) : itf;
    if (i >= is6 && i <= ie6) ph_apply(A, x3, x2, d, i, j, 0, 6);
    if (A.open_xs && d.its <= d.ids + 2 && d.ids + 2 <= d.ite && i == d.ids + 2) ph_apply(A, x3, x2, d, i, j, 0, 4);
    if (A.open_xe && d.its <= d.ide - 3 && d.ide - 3 <= d.ite && i == d.ide - 3) ph_apply(A, x3, x2, d, i, j, 0, 4);
    if (xs && d.its <= d.ids + 1 && d.ids + 1 <= d.ite && i == d.ids + 1) ph_apply(A, x3, x2, d, i, j, 0, 2);
    if (xe && d.its <= d.ide - 2 && d.ide - 2 <= d.ite && i == d.ide - 2) ph_apply(A, x3, x2, d, i, j, 0, 2);
  }
  // ---- open-boundary upwind terms ----
  const float m = A.mut[ij];
  const long nj = (long)x3.ni * x3.nk;
  if (A.open_ys && d.jts == d.jds && j == d.jts) {
    for (int k = 2; k <= kde; ++k) {
      int kz = min(k, kde - 1);
      long iz = x3(i, kz, j), izm = x3(i, kz - 1, j), ik = x3(i, k, j);
      float vb = .5f * (K1(A.fnm, kz, d) * (A.v[iz + nj] + A.v[iz]) + K1(A.fnp, kz, d) * (A.v[izm + nj] + A.v[izm]));
      float vl = amin0(vb);
      pt[ik] = pt[ik] - A.rdy * (K1(A.c1f, k, d) * m + K1(A.c2f, k, d)) * (+vl * (A.ph_old[ik + nj] - A.ph_old[ik]));
    }
  }
  if (A.open_ye && d.jte == d.jde && j == d.jte - 1) {
    for (int k = 2; k <= kde; ++k) {
      int kz = min(k, kde - 1);
      long iz = x3(i, kz, j), izm = x3(i, kz - 1, j), ik = x3(i, k, j);
      float vb = .5f * (K1(A.fnm, kz, d) * (A.v[iz + nj] + A.v[iz]) + K1(A.fnp, kz, d) * (A.v[izm + nj] + A.v[izm]));
      float vr = amax0(vb);
      pt[ik] = pt[ik] - A.rdy * (K1(A.c1f, k, d) * m + K1(A.c2f, k, d)) * (+vr * (A.ph_old[ik] - A.ph_old[ik - nj]));
    }
  }
  const float mr = A.msftx[ij] / A.msfty[ij];
  if (A.open_xs && d.its == d.ids && i == d.its) {
    for (int k = 2; k <= kde; ++k) {
      int kz = k;  // also at k = kde (as in the Fortran)
      long iz = x3(i, kz, j), izm = x3(i, kz - 1, j), ik = x3(i, k, j);
      float ub = .5f * (K1(A.fnm, kz, d) * (A.u[iz + 1] + A.u[iz]) + K1(A.fnp, kz, d) * (A.u[izm + 1] + A.u[izm]));
      float ul = amin0(ub);
      pt[ik] = pt[ik] - mr * A.rdx * (K1(A.c1f, k, d) * m + K1(A.c2f, k, d)) * (+ul * (A.ph_old[ik + 1] - A.ph_old[ik]));
    }
  }
  if (A.open_xe && d.ite == d.ide && i == d.ite - 1) {
    for (int k = 2; k <= kde; ++k) {
      int kz = (k == kde) ? kde - 1 : k;
      long iz = x3(i, kz, j), izm = x3(i, kz - 1, j), ik = x3(i, k, j);
      float ub = .5f * (K1(A.fnm, kz, d) * (A.u[iz + 1] + A.u[iz]) + K1(A.fnp, kz, d) * (A.u[izm + 1] + A.u[izm]));
      float ur = amax0(ub);
      pt[ik] = pt[ik] - mr * A.rdx * (K1(A.c1f, k, d) * m + K1(A.c2f, k, d)) * (+ur * (A.ph_old[ik] - A.ph_old[ik - 1]));
    }
  }
}

void rhs_ph_hip(float *ph_tend, const float *u, const float *v, const float *ww, const float *ph,
                const float *ph_old, const float *phb, const float *w, const float *mut,
                const float *muuf, const float *muvf, const float *c1f, const float *c2f,
                const float *fnm, const float *fnp, const float *rdnw, const float *cfn,
                const float *cfn1, const float *rdx, const float *rdy, const float *msfux,
                const float *msfuy, const float *msfvx, const float *msfvx_inv,
                const float *msfvy, const float *msftx, const float *msfty,
                const int *non_hydrostatic, const int *cfl, const int *cfi, const wrf_dims *dp) {
  const wrf_dims d = *dp;
  PhArgs A;
  A.ph_tend = DEV(float, ph_tend);
  A.u = DEV(const float, u); A.v = DEV(const float, v); A.ww = DEV(const float, ww);
  A.ph = DEV(const float, ph); A.ph_old = DEV(const float, ph_old); A.phb = DEV(const float, phb);
  A.w = DEV(const float, w); A.mut = DEV(const float, mut);
  A.muuf = DEV(const float, muuf); A.muvf = DEV(const float, muvf);
  A.c1f = DEV(const float, c1f); A.c2f = DEV(const float, c2f);
  A.fnm = DEV(const float, fnm); A.fnp = DEV(const float, fnp); A.rdnw = DEV(const float, rdnw);
  A.msfux = DEV(const float, msfux); A.msfvy = DEV(const float, msfvy);
  A.msftx = DEV(const float, msftx); A.msfty = DEV(const float, msfty);
  A.cfn = *cfn; A.cfn1 = *cfn1; A.rdx = *rdx; A.rdy = *rdy;
  A.nonhydro = *non_hydrostatic;
  A.phi_adv_z = cfi[RHS_PH_PHI_ADV_Z];
  A.spec = cfl[RHS_PH_SPECIFIED] || cfl[RHS_PH_NESTED];
  A.open_xs = cfl[RHS_PH_OPEN_XS]; A.open_xe = cfl[RHS_PH_OPEN_XE];
  A.open_ys = cfl[RHS_PH_OPEN_YS]; A.open_ye = cfl[RHS_PH_OPEN_YE];
  int itf = std::min(d.ite, d.ide - 1), jtf = std::min(d.jte, d.jde - 1);
  T_LAUNCH2D(k_rhs_ph, d.its, itf, d.jts, jtf, A, d, itf, jtf);
}

// =======================================================================================
// w_damp: w-damping of rw_tend where the vertical Courant number exceeds w_damp_on, plus the
// CFL diagnostics (max vertical / horizontal CFL, count of v_cfl > 2, location of the max).
// The max location follows the Fortran's first-in-(j,k,i)-order rule via a packed 64-bit key.
// =======================================================================================
struct WdStats {
  unsigned long long vkey;  // (float bits of max vert_cfl) << 32 | (0xffffffff - order)
  unsigned int hbits;       // float bits of max horiz_cfl (non-negative)
  int some1;
};
struct WdArgs {
  float *rw_tend;
  const float *u, *v, *ww, *w, *mut, *c1f, *c2f, *rdnw, *msfux, *msfvy;
  float rdx, rdy, dt, w_damp_on, w_crit_cfl;
  int w_damping;
  WdStats *st;
};

__global__ void k_w_damp(WdArgs A, wrf_dims d, int itf, int jtf) {
  T_THREAD_IJ(d.its, itf, d.jts, jtf)
  Idx3 x3(d);
  const long ij = Idx2(d)(i, j);
  const float m = A.mut[ij], msfu = A.msfux[ij], msfv = A.msfvy[ij];
  const unsigned int ni = itf - d.its + 1, nk = d.kde - 2;
  unsigned long long best = 0ull;
  float hmax = 0.f;
  int cnt = 0;
  for (int k = 2; k <= d.kde - 1; ++k) {
    long ik = x3(i, k, j);
    const float X = K1(A.c1f, k, d) * m + K1(A.c2f, k, d);
    float vert_cfl = fabsf(A.ww[ik] / X * K1(A.rdnw, k, d) * A.dt);
    unsigned int order = ((unsigned)(j - d.jts) * nk + (unsigned)(k - 2)) * ni + (unsigned)(i - d.its);
    unsigned long long key = ((unsigned long long)__float_as_uint(vert_cfl) << 32) | (0xffffffffu - order);
    if (vert_cfl > 0.f && key > best) best = key;
    float h = fmaxf(fabsf(A.u[ik] * A.rdx * msfu * A.dt), fabsf(A.v[ik] * A.rdy * msfv * A.dt));
    if (h > hmax) hmax = h;
    if (vert_cfl > 2.f) ++cnt;
    if (vert_cfl > A.w_damp_on && A.w_damping == 1)
      A.rw_tend[ik] = A.rw_tend[ik] - copysignf(1.f, A.w[ik]) * w_alpha * (vert_cfl - A.w_crit_cfl) * X;
  }
  if (best) atomicMax(&A.st->vkey, best);
  if (hmax > 0.f) atomicMax(&A.st->hbits, __float_as_uint(hmax));
  if (cnt) atomicAdd(&A.st->some1, cnt);
}

namespace {
struct {
  int some1 = 0, maxi = 0, maxj = 0, maxk = 0;
  float maxdub = 0.f, max_vert_cfl = 0.f, maxdeta = 0.f;
} g_wd;
}  // namespace

extern "C" void w_damp_hip_stats(int *some1, int *maxi, int *maxj, int *maxk, float *maxdub,
                                 float *max_vert_cfl, float *maxdeta) {
  *some1 = g_wd.some1; *maxi = g_wd.maxi; *maxj = g_wd.maxj; *maxk = g_wd.maxk;
  *maxdub = g_wd.maxdub; *max_vert_cfl = g_wd.max_vert_cfl; *maxdeta = g_wd.maxdeta;
}

void w_damp_hip(float *rw_tend, float *max_vert_cfl, float *max_horiz_cfl, const float *u,
                const float *v, const float *ww, const float *w, const float *mut,
                const float *c1f, const float *c2f, const float *rdnw, const float *rdx,
                const float *rdy, const float *msfux, const float *msfuy, const float *msfvx,
                const float *msfvy, const float *dt, const int *cfi, const float *cfr,
                const wrf_dims *dp) {
  const wrf_dims d = *dp;
  int itf = std::min(d.ite, d.ide - 1), jtf = std::min(d.jte, d.jde - 1);
  WdArgs A;
  A.rw_tend = DEV(float, rw_tend);
  A.u = DEV(const float, u); A.v = DEV(const float, v); A.ww = DEV(const float, ww);
  A.w = DEV(const float, w); A.mut = DEV(const float, mut);
  A.c1f = DEV(const float, c1f); A.c2f = DEV(const float, c2f); A.rdnw = DEV(const float, rdnw);
  A.msfux = DEV(const float, msfux); A.msfvy = DEV(const float, msfvy);
  A.rdx = *rdx; A.rdy = *rdy; A.dt = *dt;
  A.w_crit_cfl = cfr[W_DAMP_W_CRIT_CFL];
  A.w_damp_on = (cfi[W_DAMP_ZADVECT_IMPLICIT] > 0) ? A.w_crit_cfl : w_beta;
  A.w_damping = cfi[W_DAMP_W_DAMPING];
  A.st = (WdStats *)wrf_gpu_scratch(16, sizeof(WdStats));
  hipStream_t s = wrf_gpu_stream();
  WRF_HIP_CHECK(hipMemsetAsync(A.st, 0, sizeof(WdStats), s));
  T_LAUNCH2D(k_w_damp, d.its, itf, d.jts, jtf, A, d, itf, jtf);
  WdStats h;
  WRF_HIP_CHECK(hipMemcpyAsync(&h, A.st, sizeof(WdStats), hipMemcpyDeviceToHost, s));
  WRF_HIP_CHECK(hipStreamSynchronize(s));
  g_wd = {};
  unsigned int vbits = (unsigned int)(h.vkey >> 32);
  float vmax, hmax;
  memcpy(&vmax, &vbits, sizeof(float));
  memcpy(&hmax, &h.hbits, sizeof(float));
  *max_vert_cfl = vmax;
  *max_horiz_cfl = hmax;
  g_wd.some1 = h.some1;
  g_wd.max_vert_cfl = vmax;
  if (h.vkey) {
    unsigned int ni = itf - d.its + 1, nk = d.kde - 2;
    unsigned int order = 0xffffffffu - (unsigned int)(h.vkey & 0xffffffffull);
    g_wd.maxi = d.its + (int)(order % ni);
    g_wd.maxk = 2 + (int)((order / ni) % nk);
    g_wd.maxj = d.jts + (int)(order / ni / nk);
    Idx3 x3(d);
    WRF_HIP_CHECK(hipMemcpy(&g_wd.maxdub, DEV(const float, w) + x3(g_wd.maxi, g_wd.maxk, g_wd.maxj),
                            sizeof(float), hipMemcpyDeviceToHost));
    g_wd.maxdeta = -1.f / rdnw[g_wd.maxk - d.kms];  // vertical coordinate: host copy is valid
  }
}

// =======================================================================================
// curvature: curvature tendencies. vxgm (a tile array in the Fortran, with edge copies) is
// recomputed on demand with the same edge-copy substitutions.
// =======================================================================================
struct CurvArgs {
  const float *ru, *rv, *rw, *u, *v, *msfux, *msfuy, *msfvx, *msfvy, *msftx, *msfty, *xlat, *fzm,
      *fzp;
  float *ru_tend, *rv_tend, *rw_tend;
  float rdx, rdy;
  int westc, eastc, southc, northc, latlon;
  int iu_s, iu_e, jv_s, jv_e;
};

__device__ inline float vx_raw(const CurvArgs &A, const Idx3 &x3, const Idx2 &x2, int i, int k, int j) {
  long ik = x3(i, k, j), ij = x2(i, j);
  return 0.5f * (A.u[ik] + A.u[ik + 1]) * (A.msfvx[ij + x2.ni] - A.msfvx[ij]) * A.rdy -
         0.5f * (A.v[ik] + A.v[ik + (long)x3.ni * x3.nk]) * (A.msfuy[ij + 1] - A.msfuy[ij]) * A.rdx;
}
__device__ inline float vx2(const CurvArgs &A, const Idx3 &x3, const Idx2 &x2, const wrf_dims &d,
                            int i, int k, int j) {
  if (j >= d.jts && j <= d.jte - 1) {
    if (A.eastc && i == d.ite) return vx_raw(A, x3, x2, d.ite - 1, k, j);
    if (A.westc && i == d.its - 1) return vx_raw(A, x3, x2, d.its, k, j);
  }
  return vx_raw(A, x3, x2, i, k, j);
}
__device__ inline float vxgm(const CurvArgs &A, const Idx3 &x3, const Idx2 &x2, const wrf_dims &d,
                             int i, int k, int j) {
  if (A.northc && j == d.jte) return vx2(A, x3, x2, d, i, k, d.jte - 1);
  if (A.southc && j == d.jts - 1) return vx2(A, x3, x2, d, i, k, d.jts);
  return vx2(A, x3, x2, d, i, k, j);
}

__global__ void k_curvature(CurvArgs A, wrf_dims d, int ktf) {
  T_THREAD_IJ(d.its, d.ite, d.jts, d.jte)
  Idx3 x3(d);
  Idx2 x2(d);
  const long ij = x2(i, j), nj3 = (long)x3.ni * x3.nk, nj2 = x2.ni;
  const int je_m = std::min(d.jde - 1, d.jte), ie_m = std::min(d.ite, d.ide - 1);
  if (j <= je_m && i >= A.iu_s && i <= A.iu_e) {
    for (int k = d.kts; k <= ktf; ++k) {
      long ik = x3(i, k, j), ikp = x3(i, k + 1, j);
      float rvs = A.rv[ik - 1 + nj3] + A.rv[ik + nj3] + A.rv[ik - 1] + A.rv[ik];
      float rws = A.rw[ikp - 1] + A.rw[ik - 1] + A.rw[ikp] + A.rw[ik];
      if (A.latlon)
        A.ru_tend[ik] = A.ru_tend[ik] + A.u[ik] * reradius *
                                            ((A.msfux[ij] / A.msfuy[ij]) * 0.25f * rvs * wrfm::tanf(A.xlat[ij] * degrad) -
                                             0.25f * rws);
      else
        A.ru_tend[ik] = A.ru_tend[ik] +
                        0.5f * (vxgm(A, x3, x2, d, i, k, j) + vxgm(A, x3, x2, d, i - 1, k, j)) * 0.25f * rvs -
                        A.u[ik] * reradius * 0.25f * rws;
    }
  }
  if (j >= A.jv_s && j <= A.jv_e && i <= ie_m) {
    const float ms = A.msfvy[ij] / A.msfvx[ij];
    for (int k = d.kts; k <= ktf; ++k) {
      long ik = x3(i, k, j), ikp = x3(i, k + 1, j);
      float rus = A.ru[ik] + A.ru[ik + 1] + A.ru[ik - nj3] + A.ru[ik + 1 - nj3];
      float rws = A.rw[ikp - nj3] + A.rw[ik - nj3] + A.rw[ikp] + A.rw[ik];
      if (A.latlon) {
        float us = A.u[ik] + A.u[ik + 1] + A.u[ik - nj3] + A.u[ik + 1 - nj3];
        A.rv_tend[ik] = A.rv_tend[ik] -
                        ms * reradius *
                            (0.25f * us * wrfm::tanf((A.xlat[ij] + A.xlat[ij - nj2]) * 0.5f * degrad) * 0.25f * rus +
                             A.v[ik] * 0.25f * rws);
      } else {
        A.rv_tend[ik] = A.rv_tend[ik] -
                        0.5f * (vxgm(A, x3, x2, d, i, k, j) + vxgm(A, x3, x2, d, i, k, j - 1)) * 0.25f * rus -
                        ms * A.v[ik] * reradius * 0.25f * rws;
      }
    }
  }
  if (j <= std::min(d.jte, d.jde - 1) && i <= ie_m) {
    const float mr = A.msftx[ij] / A.msfty[ij];
    for (int k = max(2, d.kts); k <= ktf; ++k) {
      long ik = x3(i, k, j), ikm = x3(i, k - 1, j);
      float fm = K1(A.fzm, k, d), fp = K1(A.fzp, k, d);
      A.rw_tend[ik] =
          A.rw_tend[ik] +
          reradius * (0.5f * (fm * (A.ru[ik] + A.ru[ik + 1]) + fp * (A.ru[ikm] + A.ru[ikm + 1])) * 0.5f *
                          (fm * (A.u[ik] + A.u[ik + 1]) + fp * (A.u[ikm] + A.u[ikm + 1])) +
                      mr * 0.5f * (fm * (A.rv[ik] + A.rv[ik + nj3]) + fp * (A.rv[ikm] + A.rv[ikm + nj3])) * 0.5f *
                          (fm * (A.v[ik] + A.v[ik + nj3]) + fp * (A.v[ikm] + A.v[ikm + nj3])));
    }
  }
}

void curvature_hip(const float *ru, const float *rv, const float *rw, const float *u, const float *v,
                   const float *w, float *ru_tend, float *rv_tend, float *rw_tend,
                   const float *msfux, const float *msfuy, const float *msfvx, const float *msfvy,
                   const float *msftx, const float *msfty, const float *xlat, const float *fzm,
                   const float *fzp, const float *rdx, const float *rdy, const int *cfl,
                   const int *cfi, const wrf_dims *dp) {
  const wrf_dims d = *dp;
#define CF(x) (cfl[CURVATURE_##x] != 0)
  const bool spec = CF(SPECIFIED) || CF(NESTED);
  CurvArgs A;
  A.ru = DEV(const float, ru); A.rv = DEV(const float, rv); A.rw = DEV(const float, rw);
  A.u = DEV(const float, u); A.v = DEV(const float, v);
  A.msfux = DEV(const float, msfux); A.msfuy = DEV(const float, msfuy);
  A.msfvx = DEV(const float, msfvx); A.msfvy = DEV(const float, msfvy);
  A.msftx = DEV(const float, msftx); A.msfty = DEV(const float, msfty);
  A.xlat = DEV(const float, xlat); A.fzm = DEV(const float, fzm); A.fzp = DEV(const float, fzp);
  A.ru_tend = DEV(float, ru_tend); A.rv_tend = DEV(float, rv_tend); A.rw_tend = DEV(float, rw_tend);
  A.rdx = *rdx; A.rdy = *rdy;
  A.westc = (CF(OPEN_XS) || (spec && !CF(PERIODIC_X)) || CF(NESTED)) && d.its == d.ids;
  A.eastc = (CF(OPEN_XE) || (spec && !CF(PERIODIC_X)) || CF(NESTED)) && d.ite == d.ide;
  A.southc = (CF(OPEN_YS) || spec || CF(NESTED) || CF(POLAR)) && d.jts == d.jds;
  A.northc = (CF(OPEN_YE) || spec || CF(NESTED) || CF(POLAR)) && d.jte == d.jde;
  A.latlon = (cfi[CURVATURE_MAP_PROJ] == 6) || CF(POLAR);
  A.iu_s = (CF(OPEN_XS) || spec || CF(NESTED)) ? std::max(d.ids + 1, d.its) : d.its;
  A.iu_e = (CF(OPEN_XE) || spec || CF(NESTED)) ? std::min(d.ide - 1, d.ite) : d.ite;
  if (CF(PERIODIC_X)) { A.iu_s = d.its; A.iu_e = d.ite; }
  A.jv_s = (CF(OPEN_YS) || spec || CF(NESTED) || CF(POLAR)) ? std::max(d.jds + 1, d.jts) : d.jts;
  A.jv_e = (CF(OPEN_YE) || spec || CF(NESTED) || CF(POLAR)) ? std::min(d.jde - 1, d.jte) : d.jte;
#undef CF
  T_LAUNCH2D(k_curvature, d.its, d.ite, d.jts, d.jte, A, d, std::min(d.kte, d.kde - 1));
}

// =======================================================================================
// rk_rayleigh_damp: Rayleigh damping toward the base state in the top zdamp metres
// (damp_opt = 2). z00 (a column array in the Fortran) is recomputed per level.
// =======================================================================================
struct RdArgs {
  float *ru_tendf, *rv_tendf, *rw_tendf, *t_tendf;
  const float *u, *v, *w, *t, *c1h, *c2h, *c1f, *c2f, *mut, *muu, *muv, *ph, *phb, *u_base, *v_base,
      *t_base, *z_base;
  float dampcoef, zdamp;
};

__device__ inline float rd_interp(const float *base, const float *zb, const wrf_dims &d, int ktf, float z) {
  int k2 = ktf;
  while (K1(zb, k2, d) > z) k2 = k2 - 1;
  if (k2 + 1 > ktf)
    return K1(base, k2, d) + (K1(base, k2, d) - K1(base, k2 - 1, d)) * (z - K1(zb, k2, d)) /
                                 (K1(zb, k2, d) - K1(zb, k2 - 1, d));
  return K1(base, k2, d) + (K1(base, k2 + 1, d) - K1(base, k2, d)) * (z - K1(zb, k2, d)) /
                               (K1(zb, k2 + 1, d) - K1(zb, k2, d));
}
__device__ inline float rd_dcoef(float ztop, float z, float zdamp) {
  const float pii = 2.0f * wrfm::asinf(1.0f);
  float dc = 1.0f - fminf(1.0f, (ztop - z) / zdamp);
  float s = wrfm::sinf(0.5f * pii * dc);
  return s * s;
}

// u (dir=0, neighbour i-1) or v (dir=1, neighbour j-1)
__device__ inline void rd_uv(const RdArgs &A, const Idx3 &x3, const Idx2 &x2, const wrf_dims &d, int i,
                             int j, int dir, int ktf) {
  using wrfc::g;
  const long o3 = dir ? (long)x3.ni * x3.nk : 1;
  const float *ph = A.ph, *phb = A.phb;
  const long kd = x3(i, d.kde, j);
  const float ztop = 0.5f * (phb[kd] + phb[kd - o3] + ph[kd] + ph[kd - o3]) / g;
  auto zf = [&](int k) {
    long a = x3(i, k, j), b = x3(i, k + 1, j);
    return 0.25f * (phb[a] + phb[b] + phb[a - o3] + phb[b - o3] + ph[a] + ph[b] + ph[a - o3] + ph[b - o3]) / g;
  };
  int k1 = ktf;
  float z = ztop;
  while (z >= (ztop - A.zdamp)) {
    z = zf(k1);
    k1 = k1 - 1;
  }
  k1 = k1 + 2;
  const long ij = x2(i, j);
  const float mc = dir ? A.muv[ij] : A.muu[ij];
  const float *vel = dir ? A.v : A.u, *base = dir ? A.v_base : A.u_base;
  float *tend = dir ? A.rv_tendf : A.ru_tendf;
  for (int k = k1; k <= ktf; ++k) {
    float z00 = zf(k);
    float v00 = rd_interp(base, A.z_base, d, ktf, z00);
    float dc = rd_dcoef(ztop, z00, A.zdamp);
    long ik = x3(i, k, j);
    tend[ik] = tend[ik] - (K1(A.c1h, k, d) * mc + K1(A.c2h, k, d)) * (dc * A.dampcoef) * (vel[ik] - v00);
  }
}

__global__ void k_rk_rayleigh_damp(RdArgs A, wrf_dims d, int ktf) {
  T_THREAD_IJ(d.its, std::min(d.ite, d.ide), d.jts, std::min(d.jte, d.jde))
  using wrfc::g;
  Idx3 x3(d);
  Idx2 x2(d);
  const bool im = i <= std::min(d.ite, d.ide - 1), jm = j <= std::min(d.jte, d.jde - 1);
  if (jm) rd_uv(A, x3, x2, d, i, j, 0, ktf);
  if (im) rd_uv(A, x3, x2, d, i, j, 1, ktf);
  if (!(im && jm)) return;
  const long ij = x2(i, j), kd = x3(i, d.kde, j);
  const float ztop = (A.phb[kd] + A.ph[kd]) / g;
  const float m = A.mut[ij];
  for (int k = d.kts; k <= std::min(d.kte, d.kde); ++k) {
    long ik = x3(i, k, j);
    float z = (A.phb[ik] + A.ph[ik]) / g;
    if (z >= (ztop - A.zdamp)) {
      float dc = rd_dcoef(ztop, z, A.zdamp);
      A.rw_tendf[ik] = A.rw_tendf[ik] - (K1(A.c1f, k, d) * m + K1(A.c2f, k, d)) * (dc * A.dampcoef) * A.w[ik];
    }
  }
  auto zt = [&](int k) {
    long a = x3(i, k, j), b = x3(i, k + 1, j);
    return 0.5f * (A.phb[a] + A.phb[b] + A.ph[a] + A.ph[b]) / g;
  };
  int k1 = ktf;
  float z = ztop;
  while (z >= (ztop - A.zdamp)) {
    z = zt(k1);
    k1 = k1 - 1;
  }
  k1 = k1 + 2;
  for (int k = k1; k <= ktf; ++k) {
    float z00 = zt(k);
    float t00 = rd_interp(A.t_base, A.z_base, d, ktf, z00);
    float dc = rd_dcoef(ztop, z00, A.zdamp);
    long ik = x3(i, k, j);
    A.t_tendf[ik] = A.t_tendf[ik] - (K1(A.c1h, k, d) * m + K1(A.c2h, k, d)) * (dc * A.dampcoef) * (A.t[ik] - t00);
  }
}

void rk_rayleigh_damp_hip(float *ru_tendf, float *rv_tendf, float *rw_tendf, float *t_tendf,
                          const float *u, const float *v, const float *w, const float *t,
                          const float *t_init, const float *c1h, const float *c2h,
                          const float *c1f, const float *c2f, const float *mut, const float *muu,
                          const float *muv, const float *ph, const float *phb,
                          const float *u_base, const float *v_base, const float *t_base,
                          const float *z_base, const float *dampcoef, const float *zdamp,
                          const wrf_dims *dp) {
  const wrf_dims d = *dp;
  RdArgs A;
  A.ru_tendf = DEV(float, ru_tendf); A.rv_tendf = DEV(float, rv_tendf);
  A.rw_tendf = DEV(float, rw_tendf); A.t_tendf = DEV(float, t_tendf);
  A.u = DEV(const float, u); A.v = DEV(const float, v); A.w = DEV(const float, w);
  A.t = DEV(const float, t);
  A.c1h = DEV(const float, c1h); A.c2h = DEV(const float, c2h);
  A.c1f = DEV(const float, c1f); A.c2f = DEV(const float, c2f);
  A.mut = DEV(const float, mut); A.muu = DEV(const float, muu); A.muv = DEV(const float, muv);
  A.ph = DEV(const float, ph); A.phb = DEV(const float, phb);
  A.u_base = DEV(const float, u_base); A.v_base = DEV(const float, v_base);
  A.t_base = DEV(const float, t_base); A.z_base = DEV(const float, z_base);
  A.dampcoef = *dampcoef; A.zdamp = *zdamp;
  T_LAUNCH2D(k_rk_rayleigh_damp, d.its, std::min(d.ite, d.ide), d.jts, std::min(d.jte, d.jde), A, d,
             std::min(d.kte, d.kde - 1));
}
