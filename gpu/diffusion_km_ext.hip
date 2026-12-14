// diffusion_km_ext.hip -- km_opt=2 (tke_km, 1.5-order TKE, isotropic 0/1) and km_opt=3 (smag_km,
// 3D Smagorinsky, isotropic 0/1) eddy-coefficient kernels; ports of dyn_em/module_diffusion_em.F.
// km_opt=5 (3DTKE blend) is NOT ported (dispatcher gpu_if keeps it on the host).
// One thread per (i,j) column, Fortran evaluation order kept (build with -ffp-contract=off);
// SQRT -> sqrtf, x**y -> wrfm::powf (double pow rounded once, like glibc powf).
//
// Launchers match the dispatchers that gpu/tools/gen_dispatch.py emits for the entries in
// gpu/dispatch_spec.py (config_flags = _DIFF_FLAGS order; config_ints/reals below).
#include "wrf_gpu.h"

namespace {
constexpr float kx_g = 9.81f;
constexpr float kx_r_d = 287.f;
constexpr float kx_cp = 7.f * kx_r_d / 2.f;
constexpr float kx_p1000mb = 100000.f;
constexpr float kx_rdcp = kx_r_d / kx_cp;
constexpr float kx_prandtl = 1.f / 3.0f;

// cfl[] order = _DIFF_FLAGS in gpu/dispatch_spec.py
enum { KX_SPECIFIED = 0, KX_NESTED, KX_OPEN_XS, KX_OPEN_XE, KX_OPEN_YS, KX_OPEN_YE, KX_PERIODIC_X };
// tke_km: config_ints = ['km_opt', 'isfflx', 'diff_opt', 'bl_pbl_physics'],
//         config_reals = ['c_k', 'tke_drag_coefficient', 'tke_heat_flux']
enum { TKX_KM_OPT = 0, TKX_ISFFLX, TKX_DIFF_OPT, TKX_BL_PBL_PHYSICS };
enum { TKX_C_K = 0, TKX_TKE_DRAG_COEFFICIENT, TKX_TKE_HEAT_FLUX };
// smag_km: config_reals = ['c_s']
enum { SMX_C_S = 0 };

struct Range { int is, ie, js, je; };
Range kx_range(const int *cfl, const wrf_dims &d) {
  Range r{d.its, std::min(d.ite, d.ide - 1), d.jts, std::min(d.jte, d.jde - 1)};
  const bool sn = cfl[KX_SPECIFIED] || cfl[KX_NESTED];
  if (cfl[KX_OPEN_XS] || sn) r.is = std::max(d.ids + 1, d.its);
  if (cfl[KX_OPEN_XE] || sn) r.ie = std::min(d.ide - 2, d.ite);
  if (cfl[KX_OPEN_YS] || sn) r.js = std::max(d.jds + 1, d.jts);
  if (cfl[KX_OPEN_YE] || sn) r.je = std::min(d.jde - 2, d.jte);
  if (cfl[KX_PERIODIC_X]) { r.is = d.its; r.ie = std::min(d.ite, d.ide - 1); }
  return r;
}

#define KX_THREAD_IJ(r)                                        \
  const int i = (r).is + blockIdx.x * blockDim.x + threadIdx.x; \
  const int j = (r).js + blockIdx.y * blockDim.y + threadIdx.y; \
  if (i > (r).ie || j > (r).je) return;

// ---------------------------------------------------------------------------------------
struct TkeArgs {
  float *xkmh, *xkmv, *xkhh, *xkhv;
  const float *bn2, *tke, *p8w, *t8w, *theta, *rdz, *rdzw, *msftx, *msfty;
  float dx, dy, dt, mub, c_k, tke_seed;
  int isotropic;
};

__global__ void tke_km_kernel(TkeArgs A, wrf_dims d, Range r) {
  KX_THREAD_IJ(r);
  const Idx3 x3(d);
  const Idx2 x2(d);
  const long ij = x2(i, j);
  const int kts = d.kts, ktf = std::min(d.kte, d.kde - 1);
  const float msx = A.msftx[ij], msy = A.msfty[ij];
  for (int k = kts; k <= ktf; ++k) {
    const long ik = x3(i, k, j);
    const float rdzw = A.rdzw[ik];
    const float tmp = sqrtf(std::max(A.tke[ik], A.tke_seed));
    if (A.isotropic == 0) {
      // dthrdn: interior, then k=kts, then k=ktf (last assignment wins, as in Fortran)
      float dthrdn;
      if (k == ktf) {
        float tmpdz = 1.0f / A.rdz[ik] + 0.5f / rdzw;
        long it = x3(i, d.kde, j);
        float thetatop = A.t8w[it] / wrfm::powf(A.p8w[it] / kx_p1000mb, kx_rdcp);
        dthrdn = (thetatop - A.theta[x3(i, k - 1, j)]) / tmpdz;
      } else if (k == kts) {
        float tmpdz = 1.0f / A.rdzw[x3(i, k + 1, j)] + 1.0f / rdzw;
        float thetasfc = A.t8w[ik] / wrfm::powf(A.p8w[ik] / kx_p1000mb, kx_rdcp);
        dthrdn = (A.theta[x3(i, k + 1, j)] - thetasfc) / tmpdz;
      } else {
        float tmpdz = 1.0f / A.rdz[x3(i, k + 1, j)] + 1.0f / A.rdz[ik];
        dthrdn = (A.theta[x3(i, k + 1, j)] - A.theta[x3(i, k - 1, j)]) / tmpdz;
      }
      const float mlen_h = sqrtf(A.dx / msx * A.dy / msy);
      const float deltas = 1.0f / rdzw;
      float mlen_v = deltas;
      if (dthrdn > 0.f) {
        float mlen_s = 0.76f * tmp / wrfm::powf(fabsf(kx_g / A.theta[ik] * dthrdn), 0.5f);
        mlen_v = std::min(mlen_v, mlen_s);
      }
      float kmh = std::max(A.c_k * tmp * mlen_h, 1.0E-6f * mlen_h * mlen_h);
      kmh = std::min(kmh, A.mub * mlen_h * mlen_h / A.dt);
      float kmv = std::max(A.c_k * tmp * mlen_v, 1.0E-6f * deltas * deltas);
      kmv = std::min(kmv, A.mub * deltas * deltas / A.dt);
      const float pr_inv_h = 1.f / kx_prandtl;
      const float pr_inv_v = 1.0f + 2.0f * mlen_v / deltas;
      A.xkmh[ik] = kmh; A.xkmv[ik] = kmv;
      A.xkhh[ik] = kmh * pr_inv_h; A.xkhv[ik] = kmv * pr_inv_v;
    } else {
      // calc_l_scale
      const float deltas = wrfm::powf(A.dx / msx * A.dy / msy / rdzw, 0.33333333f);
      float l = deltas;
      const float bn2 = A.bn2[ik];
      if (bn2 > 1.0e-6f) {
        float t2 = sqrtf(std::max(A.tke[ik], 1.0e-6f));
        l = 0.76f * t2 / sqrtf(bn2);
        l = std::min(l, deltas);
        l = std::max(l, 0.001f * deltas);
      }
      const float hlim = A.mub * A.dx / msx * A.dy / msy / A.dt;
      const float vlim = A.mub / rdzw / rdzw / A.dt;
      float kmh = A.c_k * tmp * l;
      kmh = std::min(hlim, kmh);
      float kmv = A.c_k * tmp * l;
      kmv = std::min(vlim, kmv);
      const float pr_inv = 1.0f + 2.0f * l / deltas;
      A.xkmh[ik] = kmh; A.xkmv[ik] = kmv;
      A.xkhh[ik] = std::min(hlim, kmh * pr_inv);
      A.xkhv[ik] = std::min(vlim, kmv * pr_inv);
    }
  }
}

// ---------------------------------------------------------------------------------------
struct Smag3Args {
  float *xkmh, *xkmv, *xkhh, *xkhv;
  const float *bn2, *d11, *d22, *d33, *d12, *d13, *d23, *rdzw, *msftx, *msfty;
  float dx, dy, dt, mub, c_s;
  int isotropic;
};

__global__ void smag_km_kernel(Smag3Args A, wrf_dims d, Range r) {
  KX_THREAD_IJ(r);
  const Idx3 x3(d);
  const Idx2 x2(d);
  const long ij = x2(i, j);
  const long oi = 1, ok = x3.ni, oj = (long)x3.ni * x3.nk;
  const int ktf = std::min(d.kte, d.kde - 1);
  const float pr = kx_prandtl, c_s = A.c_s;
  const float msx = A.msftx[ij], msy = A.msfty[ij];
  for (int k = d.kts; k <= ktf; ++k) {
    const long ik = x3(i, k, j);
    float def2 = 0.5f * (A.d11[ik] * A.d11[ik] + A.d22[ik] * A.d22[ik] + A.d33[ik] * A.d33[ik]);
    float tmp = 0.25f * (A.d12[ik] + A.d12[ik + oj] + A.d12[ik + oi] + A.d12[ik + oi + oj]);
    def2 = def2 + tmp * tmp;
    tmp = 0.25f * (A.d13[ik + ok] + A.d13[ik] + A.d13[ik + oi + ok] + A.d13[ik + oi]);
    def2 = def2 + tmp * tmp;
    tmp = 0.25f * (A.d23[ik + ok] + A.d23[ik] + A.d23[ik + ok + oj] + A.d23[ik + oj]);
    def2 = def2 + tmp * tmp;
    const float rdzw = A.rdzw[ik];
    tmp = std::max(0.f, def2 - A.bn2[ik] / pr);
    tmp = wrfm::powf(tmp, 0.5f);
    float kmh, kmv, khh, khv;
    if (A.isotropic == 0) {
      const float mlen_h = sqrtf(A.dx / msx * A.dy / msy);
      const float mlen_v = 1.f / rdzw;
      const float hl = A.mub * mlen_h * mlen_h / A.dt, vl = A.mub * mlen_v * mlen_v / A.dt;
      kmh = std::max(c_s * c_s * mlen_h * mlen_h * tmp, 1.0E-6f * mlen_h * mlen_h);
      kmh = std::min(kmh, hl);
      kmv = std::max(c_s * c_s * mlen_v * mlen_v * tmp, 1.0E-6f * mlen_v * mlen_v);
      kmv = std::min(kmv, vl);
      khh = std::min(kmh / pr, hl);
      khv = std::min(kmv / pr, vl);
    } else {
      const float deltas = wrfm::powf(A.dx / msx * A.dy / msy / rdzw, 0.33333333f);
      const float hl = A.mub * A.dx / msx * A.dy / msy / A.dt;
      const float vl = A.mub / rdzw / rdzw / A.dt;
      kmh = std::max(c_s * c_s * deltas * deltas * tmp, 1.0E-6f * deltas * deltas);
      kmh = std::min(kmh, hl);
      kmv = std::min(kmh, vl);
      khh = std::min(kmh / pr, hl);
      khv = std::min(kmv / pr, vl);
    }
    A.xkmh[ik] = kmh; A.xkmv[ik] = kmv; A.xkhh[ik] = khh; A.xkhv[ik] = khv;
  }
}
}  // namespace

extern "C" {
// tke_km(config_flags, xkmh, xkmv, xkhh, xkhv, bn2, tke, p8w, t8w, theta, rdz, rdzw, dx, dy, dt,
//        isotropic, mix_upper_bound, msftx, msfty, hpbl, dlk, xkmv_meso, defor11, defor22,
//        defor12, zx, zy, dims): km_opt=2 only (hpbl..zy, xkmv_meso unused)
void tke_km_hip(float *xkmh, float *xkmv, float *xkhh, float *xkhv, const float *bn2,
                const float *tke, const float *p8w, const float *t8w, const float *theta,
                const float *rdz, const float *rdzw, const float *dx, const float *dy,
                const float *dt, const int *isotropic, const float *mix_upper_bound,
                const float *msftx, const float *msfty, float *hpbl, const float *dlk,
                float *xkmv_meso, const float *defor11, const float *defor22,
                const float *defor12, const float *zx, const float *zy, const int *cfl,
                const int *cfi, const float *cfr, const wrf_dims *dp) {
  (void)hpbl; (void)dlk; (void)xkmv_meso; (void)defor11; (void)defor22; (void)defor12;
  (void)zx; (void)zy;
  const wrf_dims d = *dp;
  Range r = kx_range(cfl, d);
  if (r.ie < r.is || r.je < r.js) return;
  // tke_seed (host logic of tke_km; local epsilon = 1.e-10)
  float tke_seed = 0.f;
  const float eps = 1.e-10f, seed = 1.e-06f;
  if (cfi[TKX_ISFFLX] == 0) {
    if (cfi[TKX_DIFF_OPT] == 2 && cfi[TKX_BL_PBL_PHYSICS] == 0) {
      if (cfr[TKX_TKE_DRAG_COEFFICIENT] < eps && cfr[TKX_TKE_HEAT_FLUX] < eps) tke_seed = seed;
    } else {
      tke_seed = seed;
    }
  }
  TkeArgs A;
  A.xkmh = DEV(float, xkmh); A.xkmv = DEV(float, xkmv); A.xkhh = DEV(float, xkhh);
  A.xkhv = DEV(float, xkhv);
  A.bn2 = *isotropic != 0 ? DEV(const float, bn2) : nullptr;
  A.tke = DEV(const float, tke); A.theta = DEV(const float, theta);
  A.rdzw = DEV(const float, rdzw);
  A.msftx = DEV(const float, msftx); A.msfty = DEV(const float, msfty);
  if (*isotropic == 0) {
    A.p8w = DEV(const float, p8w); A.t8w = DEV(const float, t8w); A.rdz = DEV(const float, rdz);
  } else {
    A.p8w = A.t8w = A.rdz = nullptr;
  }
  A.dx = *dx; A.dy = *dy; A.dt = *dt; A.mub = *mix_upper_bound; A.c_k = cfr[TKX_C_K];
  A.tke_seed = tke_seed; A.isotropic = *isotropic;
  hipLaunchKernelGGL(tke_km_kernel, wrf_grid2d(r.is, r.ie, r.js, r.je), wrf_block2d(), 0,
                     wrf_gpu_stream(), A, d, r);
  WRF_KERNEL_POST();
}

// smag_km(config_flags, xkmh, xkmv, xkhh, xkhv, bn2, div, defor11, defor22, defor33, defor12,
//         defor13, defor23, rdzw, dx, dy, dt, isotropic, mix_upper_bound, msftx, msfty, dims)
void smag_km_hip(float *xkmh, float *xkmv, float *xkhh, float *xkhv, const float *bn2,
                 const float *div, const float *defor11, const float *defor22,
                 const float *defor33, const float *defor12, const float *defor13,
                 const float *defor23, const float *rdzw, const float *dx, const float *dy,
                 const float *dt, const int *isotropic, const float *mix_upper_bound,
                 const float *msftx, const float *msfty, const int *cfl, const float *cfr,
                 const wrf_dims *dp) {
  (void)div;
  const wrf_dims d = *dp;
  Range r = kx_range(cfl, d);
  if (r.ie < r.is || r.je < r.js) return;
  Smag3Args A;
  A.xkmh = DEV(float, xkmh); A.xkmv = DEV(float, xkmv); A.xkhh = DEV(float, xkhh);
  A.xkhv = DEV(float, xkhv); A.bn2 = DEV(const float, bn2);
  A.d11 = DEV(const float, defor11); A.d22 = DEV(const float, defor22);
  A.d33 = DEV(const float, defor33); A.d12 = DEV(const float, defor12);
  A.d13 = DEV(const float, defor13); A.d23 = DEV(const float, defor23);
  A.rdzw = DEV(const float, rdzw); A.msftx = DEV(const float, msftx);
  A.msfty = DEV(const float, msfty);
  A.dx = *dx; A.dy = *dy; A.dt = *dt; A.mub = *mix_upper_bound; A.c_s = cfr[SMX_C_S];
  A.isotropic = *isotropic;
  hipLaunchKernelGGL(smag_km_kernel, wrf_grid2d(r.is, r.ie, r.js, r.je), wrf_block2d(), 0,
                     wrf_gpu_stream(), A, d, r);
  WRF_KERNEL_POST();
}
}
