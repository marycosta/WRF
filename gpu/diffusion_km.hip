// diffusion_km.hip -- ports of calculate_N2 and smag2d_km (dyn_em/module_diffusion_em.F).
// One thread per (i,j) column. Fortran automatic arrays (qvs, tmp1, qctmp, tmp1sfc, def2) are
// recomputed in registers; no scratch slots used.
#include "wrf_gpu_protos.h"

#define KM_THREAD_IJ(is, ie, js, je)                             \
  int i = (is) + blockIdx.x * blockDim.x + threadIdx.x;          \
  int j = (js) + blockIdx.y * blockDim.y + threadIdx.y;          \
  if (i > (ie) || j > (je)) return;

namespace {
// share/module_model_constants.F (single-precision constant folding as gfortran)
constexpr float km_g = 9.81f;
constexpr float km_r_d = 287.f;
constexpr float km_cp = 7.f * km_r_d / 2.f;
constexpr float km_r_v = 461.6f;
constexpr float km_p1000mb = 100000.f;
constexpr float km_xlv = 2.5E6f;
constexpr float km_svp1 = 0.6112f, km_svp2 = 17.67f, km_svp3 = 29.65f, km_svpt0 = 273.15f;
constexpr float km_ep_2 = km_r_d / km_r_v;
constexpr float km_rdcp = km_r_d / km_cp;
constexpr float km_prandtl = 1.f / 3.0f;
constexpr int PARAM_FIRST_SCALAR = 2;
static_assert(km_g == wrfc::g && km_cp == wrfc::cp && km_r_v == wrfc::r_v, "constants");

struct BcRange { int is, ie, js, je; };
inline BcRange km_range(const int *cfl, const wrf_dims &d, int spec, int nest, int oxs, int oxe,
                        int oys, int oye, int perx) {
  BcRange r;
  r.is = d.its; r.ie = std::min(d.ite, d.ide - 1);
  r.js = d.jts; r.je = std::min(d.jte, d.jde - 1);
  bool sn = cfl[spec] || cfl[nest];
  if (cfl[oxs] || sn) r.is = std::max(d.ids + 1, d.its);
  if (cfl[oxe] || sn) r.ie = std::min(d.ide - 2, d.ite);
  if (cfl[oys] || sn) r.js = std::max(d.jds + 1, d.jts);
  if (cfl[oye] || sn) r.je = std::min(d.jde - 2, d.jte);
  if (cfl[perx]) { r.is = d.its; r.ie = std::min(d.ite, d.ide - 1); }
  return r;
}

struct N2Args {
  float *bn2;
  const float *moist, *theta, *t, *p, *p8w, *t8w, *dnw, *dn, *rdz, *rdzw;
  float cf1, cf2, cf3;
  int n_moist, p_qv, p_qc, p_qi;
  long msz;  // size of one species slab
};

__device__ inline float n2_qvs(const N2Args &A, long ik) {
  float tc = A.t[ik] - km_svpt0;
  float es = 1000.0f * km_svp1 * wrfm::expf(km_svp2 * tc / (A.t[ik] - km_svp3));
  return km_ep_2 * es / (A.p[ik] - es);
}
__device__ inline float n2_tmp1(const N2Args &A, long ik) {
  float s = 0.0f;
  for (int n = PARAM_FIRST_SCALAR; n <= A.n_moist; ++n)
    if (n == A.p_qv || n == A.p_qc || n == A.p_qi) s = s + A.moist[ik + (long)(n - 1) * A.msz];
  return s;
}

__global__ void calculate_n2_kernel(N2Args A, wrf_dims d, int is, int ie, int js, int je) {
  KM_THREAD_IJ(is, ie, js, je);
  const Idx3 x3(d);
  const int kts = d.kts, ktf = std::min(d.kte, d.kde - 1);
  const float qc_cr = 0.00001f;
  const long qv0 = (long)(A.p_qv - 1) * A.msz, qc0 = (long)(A.p_qc - 1) * A.msz;
  const bool hasqc = A.p_qc > PARAM_FIRST_SCALAR;
  const float *q = A.moist;
  const float *t = A.t, *th = A.theta;

  for (int k = kts + 1; k <= ktf - 1; ++k) {
    long ik = x3(i, k, j), kp = x3(i, k + 1, j), km = x3(i, k - 1, j);
    float tmpdz = 1.0f / A.rdz[ik] + 1.0f / A.rdz[kp];
    float qvs = n2_qvs(A, ik);
    float qct = hasqc ? q[ik + qc0] : 0.0f;
    float dtmp1 = n2_tmp1(A, kp) - n2_tmp1(A, km);
    if (q[ik + qv0] >= qvs || qct >= qc_cr) {
      float xlvqv = km_xlv * q[ik + qv0];
      float coefa = (1.0f + xlvqv / km_r_d / t[ik]) /
                    (1.0f + km_xlv * xlvqv / km_cp / km_r_v / t[ik] / t[ik]) / th[ik];
      float thetaep1 = th[kp] * (1.0f + km_xlv * n2_qvs(A, kp) / km_cp / t[kp]);
      float thetaem1 = th[km] * (1.0f + km_xlv * n2_qvs(A, km) / km_cp / t[km]);
      A.bn2[ik] = km_g * (coefa * (thetaep1 - thetaem1) / tmpdz - dtmp1 / tmpdz);
    } else {
      A.bn2[ik] = km_g * ((th[kp] - th[km]) / th[ik] / tmpdz +
                          1.61f * (q[kp + qv0] - q[km + qv0]) / tmpdz - dtmp1 / tmpdz);
    }
  }

  {
    const int k = kts;
    long ik = x3(i, k, j), kp = x3(i, k + 1, j);
    long i1 = x3(i, 1, j), i2 = x3(i, 2, j), i3 = x3(i, 3, j);
    float tmpdz = 1.0f / A.rdz[kp] + 0.5f / A.rdzw[ik];
    float thetasfc = A.t8w[ik] / wrfm::powf(A.p8w[ik] / km_p1000mb, km_rdcp);
    float qvs = n2_qvs(A, ik);
    float qct = hasqc ? q[ik + qc0] : 0.0f;
    // tmp1sfc
    float tsfc = 0.0f;
    for (int n = PARAM_FIRST_SCALAR; n <= A.n_moist; ++n)
      if (n == A.p_qv || n == A.p_qc || n == A.p_qi) {
        long o = (long)(n - 1) * A.msz;
        tsfc = tsfc + A.cf1 * q[i1 + o] + A.cf2 * q[i2 + o] + A.cf3 * q[i3 + o];
      }
    float dtmp1 = n2_tmp1(A, kp) - tsfc;
    if (q[ik + qv0] >= qvs || qct >= qc_cr) {
      float qvsfc = A.cf1 * n2_qvs(A, i1) + A.cf2 * n2_qvs(A, i2) + A.cf3 * n2_qvs(A, i3);
      float xlvqv = km_xlv * q[ik + qv0];
      float coefa = (1.0f + xlvqv / km_r_d / t[ik]) /
                    (1.0f + km_xlv * xlvqv / km_cp / km_r_v / t[ik] / t[ik]) / th[ik];
      float thetaep1 = th[kp] * (1.0f + km_xlv * n2_qvs(A, kp) / km_cp / t[kp]);
      float thetaesfc = thetasfc * (1.0f + km_xlv * qvsfc / km_cp / A.t8w[ik]);
      A.bn2[ik] = km_g * (coefa * (thetaep1 - thetaesfc) / tmpdz - dtmp1 / tmpdz);
    } else {
      float qvsfc = A.cf1 * q[i1 + qv0] + A.cf2 * q[i2 + qv0] + A.cf3 * q[i3 + qv0];
      tmpdz = 1.f / A.rdzw[ik];
      A.bn2[ik] = km_g * ((th[kp] - th[ik]) / th[ik] / tmpdz +
                          1.61f * (q[kp + qv0] - qvsfc) / tmpdz - dtmp1 / tmpdz);
    }
  }
  A.bn2[x3(i, ktf, j)] = A.bn2[x3(i, ktf - 1, j)];
}

struct SmagArgs {
  float *xkmh, *xkmv, *xkhh, *xkhv;
  const float *d11, *d22, *d12, *rdzw, *msftx, *msfty, *zx, *zy;
  float dx, dy, c_s;
  int diff_opt;
};

__global__ void smag2d_km_kernel(SmagArgs A, wrf_dims d, int is, int ie, int js, int je) {
  KM_THREAD_IJ(is, ie, js, je);
  const Idx3 x3(d);
  const Idx2 x2(d);
  const int ktf = std::min(d.kte, d.kde - 1);
  const long oi = 1, oj = (long)x3.ni * x3.nk, ok = x3.ni;
  const float pr = km_prandtl, c_s = A.c_s;
  const long ij = x2(i, j);
  for (int k = d.kts; k <= ktf; ++k) {
    long ik = x3(i, k, j);
    float a = A.d11[ik] - A.d22[ik];
    float def2 = 0.25f * (a * a);
    float tmp = 0.25f * (A.d12[ik] + A.d12[ik + oj] + A.d12[ik + oi] + A.d12[ik + oi + oj]);
    def2 = def2 + tmp * tmp;
    float mlen_h = sqrtf(A.dx / A.msftx[ij] * A.dy / A.msfty[ij]);
    tmp = sqrtf(def2);
    float km = c_s * c_s * mlen_h * mlen_h * tmp;
    float lim = 10.f * mlen_h;
    km = (lim < km) ? lim : km;  // min(xkmh, 10.*mlen_h)
    float kmv = km, khh = km / pr;
    if (A.diff_opt == 2) {
      float dxm = A.dx / A.msftx[ij];
      float dym = A.dy / A.msfty[ij];
      float tmpzx = (0.25f * (fabsf(A.zx[ik]) + fabsf(A.zx[ik + oi]) + fabsf(A.zx[ik + ok]) +
                              fabsf(A.zx[ik + oi + ok])) * A.rdzw[ik] * dxm);
      float tmpzy = (0.25f * (fabsf(A.zy[ik]) + fabsf(A.zy[ik + oj]) + fabsf(A.zy[ik + ok]) +
                              fabsf(A.zy[ik + oj + ok])) * A.rdzw[ik] * dym);
      float s = sqrtf(tmpzx * tmpzx + tmpzy * tmpzy);
      float alpha = (s > 1.0f) ? s : 1.0f;
      float r = 10.f / mlen_h;
      float def_limit = (r > 1.e-3f) ? r : 1.e-3f;
      if (tmp > def_limit) km = km / (alpha * alpha);
      else km = km / alpha;
      khh = km / pr;
      kmv = km;
    }
    A.xkmh[ik] = km; A.xkmv[ik] = kmv; A.xkhh[ik] = khh; A.xkhv[ik] = 0.f;
  }
}
}  // namespace

void calculate_n2_hip(float *bn2, float *moist, const float *theta, const float *t, const float *p, const float *p8w, const float *t8w, const float *dnw, const float *dn, const float *rdz, const float *rdzw, const int *n_moist, const float *cf1, const float *cf2, const float *cf3, const int *warm_rain, const int *cfl, const int *cxi, const wrf_dims *d) {
  (void)warm_rain;  // unused by the Fortran routine
  BcRange r = km_range(cfl, *d, CALCULATE_N2_SPECIFIED, CALCULATE_N2_NESTED, CALCULATE_N2_OPEN_XS,
                       CALCULATE_N2_OPEN_XE, CALCULATE_N2_OPEN_YS, CALCULATE_N2_OPEN_YE,
                       CALCULATE_N2_PERIODIC_X);
  if (r.ie < r.is || r.je < r.js) return;
  N2Args A;
  A.bn2 = DEV(float, bn2);
  A.moist = DEV(const float, moist);
  A.theta = DEV(const float, theta); A.t = DEV(const float, t); A.p = DEV(const float, p);
  A.p8w = DEV(const float, p8w); A.t8w = DEV(const float, t8w);
  A.dnw = DEV(const float, dnw); A.dn = DEV(const float, dn);
  A.rdz = DEV(const float, rdz); A.rdzw = DEV(const float, rdzw);
  A.cf1 = *cf1; A.cf2 = *cf2; A.cf3 = *cf3;
  A.n_moist = *n_moist;
  A.p_qv = cxi[CALCULATE_N2_X_P_QV]; A.p_qc = cxi[CALCULATE_N2_X_P_QC]; A.p_qi = cxi[CALCULATE_N2_X_P_QI];
  A.msz = (long)(d->ime - d->ims + 1) * (d->kme - d->kms + 1) * (d->jme - d->jms + 1);
  hipLaunchKernelGGL(calculate_n2_kernel, wrf_grid2d(r.is, r.ie, r.js, r.je), wrf_block2d(), 0,
                     wrf_gpu_stream(), A, *d, r.is, r.ie, r.js, r.je);
  WRF_KERNEL_POST();
}

void smag2d_km_hip(float *xkmh, float *xkmv, float *xkhh, float *xkhv, const float *defor11, const float *defor22, const float *defor12, const float *rdzw, const float *dx, const float *dy, const float *msftx, const float *msfty, const float *zx, const float *zy, const int *cfl, const int *cfi, const float *cfr, const wrf_dims *d) {
  BcRange r = km_range(cfl, *d, SMAG2D_KM_SPECIFIED, SMAG2D_KM_NESTED, SMAG2D_KM_OPEN_XS,
                       SMAG2D_KM_OPEN_XE, SMAG2D_KM_OPEN_YS, SMAG2D_KM_OPEN_YE, SMAG2D_KM_PERIODIC_X);
  if (r.ie < r.is || r.je < r.js) return;
  SmagArgs A;
  A.xkmh = DEV(float, xkmh); A.xkmv = DEV(float, xkmv); A.xkhh = DEV(float, xkhh); A.xkhv = DEV(float, xkhv);
  A.d11 = DEV(const float, defor11); A.d22 = DEV(const float, defor22); A.d12 = DEV(const float, defor12);
  A.rdzw = DEV(const float, rdzw); A.msftx = DEV(const float, msftx); A.msfty = DEV(const float, msfty);
  A.zx = DEV(const float, zx); A.zy = DEV(const float, zy);
  A.dx = *dx; A.dy = *dy; A.c_s = cfr[SMAG2D_KM_C_S]; A.diff_opt = cfi[SMAG2D_KM_DIFF_OPT];
  hipLaunchKernelGGL(smag2d_km_kernel, wrf_grid2d(r.is, r.ie, r.js, r.je), wrf_block2d(), 0,
                     wrf_gpu_stream(), A, *d, r.is, r.ie, r.js, r.je);
  WRF_KERNEL_POST();
}
