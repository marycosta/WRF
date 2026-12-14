// diffusion_metrics.hip -- ports from dyn_em/module_diffusion_em.F:
//   compute_diff_metrics  (z, rdz, rdzw, zx, zy)
//   cal_deform_and_div    (div, defor11..defor23; sfs_opt==0 only, nba_rij untouched)
// Expressions keep the Fortran operation order (library built with -ffp-contract=off).
// The Fortran temporaries (z_at_w, hat, hatavg, tmp1, mm) are recomputed per point, so no
// device scratch is used. Assumes kts == 1 and kte == kde (as the Fortran does implicitly).
#include "wrf_gpu_protos.h"
#include <algorithm>

namespace {

#define DM_THREAD_IJ(is, ie, js, je)                     \
  int i = (is) + blockIdx.x * blockDim.x + threadIdx.x;  \
  int j = (js) + blockIdx.y * blockDim.y + threadIdx.y;  \
  if (i > (ie) || j > (je)) return;

#define DM_LAUNCH2D(kern, is, ie, js, je, ...)                                                  \
  do {                                                                                        \
    if ((ie) >= (is) && (je) >= (js)) {                                                       \
      hipLaunchKernelGGL(kern, wrf_grid2d(is, ie, js, je), wrf_block2d(), 0, wrf_gpu_stream(), \
                         __VA_ARGS__);                                                        \
      WRF_KERNEL_POST();                                                                      \
    }                                                                                         \
  } while (0)

// =======================================================================================
// compute_diff_metrics
// =======================================================================================
struct MetArgs {
  const float *ph, *phb;
  float *z, *rdz, *rdzw, *zx, *zy;
  float rdx, rdy;
  int px, py;
};

__global__ void k_diff_metrics(MetArgs A, wrf_dims d) {
  DM_THREAD_IJ(d.its, d.ite, d.jts - 1, d.jte)
  const Idx3 x3(d);
  const float g = wrfc::g;
  const int ktf = min(d.kte, d.kde - 1);
  const int i_end = min(d.ite, d.ide - 1);
  const int j_end = min(d.jte, d.jde - 1);
  const float *ph = A.ph, *phb = A.phb;
  auto zw = [&](int k) { long p = x3(i, k, j); return (ph[p] + phb[p]) / g; };

  // rdzw / rdz: j = jts-1..jte, i = its..min(ite,ide-1)
  if (i <= i_end) {
    for (int k = 1; k <= ktf; ++k) A.rdzw[x3(i, k, j)] = 1.0f / (zw(k + 1) - zw(k));
    for (int k = 2; k <= ktf; ++k) A.rdz[x3(i, k, j)] = 2.0f / (zw(k + 1) - zw(k - 1));
    A.rdz[x3(i, 1, j)] = 2.f / (zw(2) - zw(1));
  }
  const long DJ = (long)x3.ni * x3.nk;
  auto dx = [&](int k) {
    long p = x3(i, k, j);
    float t = A.rdx * (phb[p] - phb[p - 1]) / g;
    return t + A.rdx * (ph[p] - ph[p - 1]) / g;
  };
  auto dy = [&](int k) {
    long p = x3(i, k, j);
    float t = A.rdy * (phb[p] - phb[p - DJ]) / g;
    return t + A.rdy * (ph[p] - ph[p - DJ]) / g;
  };
  // zx: j = jts..min(jte,jde-1)
  if (j >= d.jts && j <= j_end) {
    if (i >= max(d.ids + 1, d.its) && i <= i_end)
      for (int k = 1; k <= d.kte; ++k) A.zx[x3(i, k, j)] = dx(k);
    if ((i == d.ide && d.ite == d.ide) || (i == d.ids && d.its == d.ids))
      for (int k = 1; k <= ktf; ++k) A.zx[x3(i, k, j)] = A.px ? dx(k) : 0.0f;
  }
  // zy: i = its..min(ite,ide-1)
  if (i <= i_end) {
    if (j >= max(d.jds + 1, d.jts) && j <= j_end)
      for (int k = 1; k <= d.kte; ++k) A.zy[x3(i, k, j)] = dy(k);
    if ((j == d.jde && d.jte == d.jde) || (j == d.jds && d.jts == d.jds))
      for (int k = 1; k <= ktf; ++k) A.zy[x3(i, k, j)] = A.py ? dy(k) : 0.0f;
  }
  // z at p points
  if (j >= d.jts && j <= j_end && i <= i_end) {
    for (int k = 1; k <= ktf; ++k) {
      long p = x3(i, k, j), q = x3(i, k + 1, j);
      A.z[p] = 0.5f * (ph[p] + phb[p] + ph[q] + phb[q]) / g;
    }
  }
}

// =======================================================================================
// cal_deform_and_div
// =======================================================================================
struct DefArgs {
  const float *u, *v, *w, *u_base, *v_base, *msfux, *msfuy, *msfvx, *msfvy, *msftx, *msfty;
  const float *fnm, *fnp, *rdz, *rdzw, *zx, *zy;
  float *div, *d11, *d22, *d33, *d12, *d13, *d23;
  float rdx, rdy, cf1, cf2, cf3, cft1, cft2;
  int mix_full, polar;
  int is3, ie3, js3, je3;  // defor12 section ranges
  int is4, ie4, js4, je4;  // defor13 section ranges
  int is5, ie5, js5, je5;  // defor23 section ranges
};

// hatavg(k): average of hat at a point pair (h(k,0), h(k,1)) to w level k, with the Fortran
// special cases k==1 (cf1..cf3) and k==kte (cft1/cft2). kte_rev: the Fortran k==kte
// expression lists the second point first (defor12 v-part).
template <class H>
__device__ inline float havg_pair(const DefArgs &A, const wrf_dims &d, int k, H h, bool kte_rev) {
  const int kte = d.kte;
  if (k == 1)
    return 0.5f * (A.cf1 * h(1, 0) + A.cf2 * h(2, 0) + A.cf3 * h(3, 0) + A.cf1 * h(1, 1) +
                   A.cf2 * h(2, 1) + A.cf3 * h(3, 1));
  if (k == kte) {
    if (kte_rev)
      return 0.5f * (A.cft1 * (h(kte - 1, 1) + h(kte - 1, 0)) + A.cft2 * (h(kte - 2, 1) + h(kte - 2, 0)));
    return 0.5f * (A.cft1 * (h(kte - 1, 0) + h(kte - 1, 1)) + A.cft2 * (h(kte - 2, 0) + h(kte - 2, 1)));
  }
  return 0.5f * (K1(A.fnm, k, d) * (h(k, 0) + h(k, 1)) + K1(A.fnp, k, d) * (h(k - 1, 0) + h(k - 1, 1)));
}

__global__ void k_deform_main(DefArgs A, wrf_dims d) {
  DM_THREAD_IJ(d.its, d.ite, d.jts, d.jte)
  const Idx3 x3(d);
  const Idx2 x2(d);
  const int kts = d.kts, kte = d.kte;
  const int ktf = min(kte, d.kde - 1);
  const long DJ = (long)x3.ni * x3.nk, DK = x3.ni;
  const long DJ2 = x2.ni;
  const long ij = x2(i, j);

  // ---------------- defor11, defor22, defor33, div ----------------
  if (i <= min(d.ite, d.ide - 1) && j <= min(d.jte, d.jde - 1)) {
    const float mm = A.msftx[ij] * A.msfty[ij];
    auto hu = [&](int k, int s) { return A.u[x3(i + s, k, j)] / A.msfuy[ij + s]; };
    auto hv = [&](int k, int s) {
      int jj = j + s;
      if (A.polar && (jj == d.jds || jj == d.jde)) return 0.f;
      return A.v[x3(i, k, jj)] / A.msfvx[ij + s * DJ2];
    };
    for (int k = kts; k <= ktf; ++k) {
      const long p = x3(i, k, j);
      float tmpzx = 0.25f * (A.zx[p] + A.zx[p + 1] + A.zx[p + DK] + A.zx[p + 1 + DK]);
      float t = (havg_pair(A, d, k + 1, hu, false) - havg_pair(A, d, k, hu, false)) * tmpzx * A.rdzw[p];
      t = mm * (A.rdx * (hu(k, 1) - hu(k, 0)) - t);
      A.d11[p] = 2.0f * t;
      float dv = t;
      float tmpzy = 0.25f * (A.zy[p] + A.zy[p + DJ] + A.zy[p + DK] + A.zy[p + DJ + DK]);
      t = (havg_pair(A, d, k + 1, hv, false) - havg_pair(A, d, k, hv, false)) * tmpzy * A.rdzw[p];
      t = mm * (A.rdy * (hv(k, 1) - hv(k, 0)) - t);
      A.d22[p] = 2.0f * t;
      dv = dv + t;
      t = (A.w[p + DK] - A.w[p]) * A.rdzw[p];
      A.d33[p] = 2.0f * t;
      dv = dv + t;
      A.div[p] = dv;
    }
  }

  // ---------------- defor12 ----------------
  if (i >= A.is3 && i <= A.ie3 && j >= A.js3 && j <= A.je3) {
    const float mm = 0.25f * (A.msfux[ij - DJ2] + A.msfux[ij]) * (A.msfvy[ij - 1] + A.msfvy[ij]);
    auto hu = [&](int k, int s) {  // u/msfux at j-1 (s=0), j (s=1)
      int jj = j - 1 + s;
      return A.u[x3(i, k, jj)] / A.msfux[x2(i, jj)];
    };
    auto hv = [&](int k, int s) {  // v/msfvy at i-1 (s=0), i (s=1)
      int ii = i - 1 + s;
      return A.v[x3(ii, k, j)] / A.msfvy[x2(ii, j)];
    };
    for (int k = kts; k <= ktf; ++k) {
      const long p = x3(i, k, j);
      float tmpzy = 0.25f * (A.zy[p - 1] + A.zy[p] + A.zy[p - 1 + DK] + A.zy[p + DK]);
      float t = (havg_pair(A, d, k + 1, hu, false) - havg_pair(A, d, k, hu, false)) * 0.25f * tmpzy *
                (A.rdzw[p] + A.rdzw[p - 1] + A.rdzw[p - 1 - DJ] + A.rdzw[p - DJ]);
      float r = mm * (A.rdy * (hu(k, 1) - hu(k, 0)) - t);
      float tmpzx = 0.25f * (A.zx[p - DJ] + A.zx[p] + A.zx[p - DJ + DK] + A.zx[p + DK]);
      t = (havg_pair(A, d, k + 1, hv, true) - havg_pair(A, d, k, hv, true)) * 0.25f * tmpzx *
          (A.rdzw[p] + A.rdzw[p - DJ] + A.rdzw[p - 1 - DJ] + A.rdzw[p - 1]);
      A.d12[p] = r + mm * (A.rdx * (hv(k, 1) - hv(k, 0)) - t);
    }
  }

  // ---------------- defor13 ----------------
  if (i >= A.is4 && i <= A.ie4 && j >= A.js4 && j <= A.je4) {
    const float mm = A.msfux[ij] * A.msfuy[ij];
    auto hw = [&](int k, int ii) { return A.w[x3(ii, k, j)] / A.msfty[x2(ii, j)]; };
    auto havg = [&](int k) { return 0.25f * (hw(k, i) + hw(k + 1, i) + hw(k, i - 1) + hw(k + 1, i - 1)); };
    for (int k = kts + 1; k <= ktf; ++k) {
      const long p = x3(i, k, j);
      float t = (havg(k) - havg(k - 1)) * A.zx[p] * 0.5f * (A.rdz[p] + A.rdz[p - 1]);
      float r = mm * (A.rdx * (hw(k, i) - hw(k, i - 1)) - t);
      if (A.mix_full)
        t = (A.u[p] - A.u[p - DK]) * 0.5f * (A.rdz[p] + A.rdz[p - 1]);
      else
        t = (A.u[p] - K1(A.u_base, k, d) - A.u[p - DK] + K1(A.u_base, k - 1, d)) * 0.5f *
            (A.rdz[p] + A.rdz[p - 1]);
      A.d13[p] = r + t;
    }
    A.d13[x3(i, kts, j)] = 0.0f;
    A.d13[x3(i, ktf + 1, j)] = 0.0f;
  }

  // ---------------- defor23 ----------------
  if (i >= A.is5 && i <= A.ie5 && j >= A.js5 && j <= A.je5) {
    const float mm = A.msfvx[ij] * A.msfvy[ij];
    auto hw = [&](int k, int jj) { return A.w[x3(i, k, jj)] / A.msftx[x2(i, jj)]; };
    auto havg = [&](int k) { return 0.25f * (hw(k, j) + hw(k + 1, j) + hw(k, j - 1) + hw(k + 1, j - 1)); };
    for (int k = kts + 1; k <= ktf; ++k) {
      const long p = x3(i, k, j);
      float t = (havg(k) - havg(k - 1)) * A.zy[p] * 0.5f * (A.rdz[p] + A.rdz[p - DJ]);
      float r = mm * (A.rdy * (hw(k, j) - hw(k, j - 1)) - t);
      if (A.mix_full)
        t = (A.v[p] - A.v[p - DK]) * 0.5f * (A.rdz[p] + A.rdz[p - DJ]);
      else
        t = (A.v[p] - K1(A.v_base, k, d) - A.v[p - DK] + K1(A.v_base, k - 1, d)) * 0.5f *
            (A.rdz[p] + A.rdz[p - DJ]);
      A.d23[p] = r + t;
    }
    A.d23[x3(i, kts, j)] = 0.0f;
    A.d23[x3(i, ktf + 1, j)] = 0.0f;
  }
}

// Boundary replication a(dst) = a(src) over (n, k=kts..kte): dir 0 -> x (i fixed, n = j in
// jts..jte), dir 1 -> y (j fixed, n = i in its..ite). Up to three arrays (null = skip).
__global__ void k_deform_copy(float *a, float *b, float *c, int dir, int dst, int src, wrf_dims d) {
  int n0 = dir ? d.its : d.jts, n1 = dir ? d.ite : d.jte;
  DM_THREAD_IJ(n0, n1, d.kts, d.kte)
  const Idx3 x3(d);
  const int n = i, k = j;
  const long pd = dir ? x3(n, k, dst) : x3(dst, k, n);
  const long ps = dir ? x3(n, k, src) : x3(src, k, n);
  if (a) a[pd] = a[ps];
  if (b) b[pd] = b[ps];
  if (c) c[pd] = c[ps];
}

}  // namespace

void compute_diff_metrics_hip(const float *ph, const float *phb, float *z, float *rdz, float *rdzw, float *zx, float *zy, const float *rdx, const float *rdy, const int *cfl, const wrf_dims *d) {
  MetArgs A;
  A.ph = DEV(const float, ph);
  A.phb = DEV(const float, phb);
  A.z = DEV(float, z);
  A.rdz = DEV(float, rdz);
  A.rdzw = DEV(float, rdzw);
  A.zx = DEV(float, zx);
  A.zy = DEV(float, zy);
  A.rdx = *rdx;
  A.rdy = *rdy;
  A.px = cfl[COMPUTE_DIFF_METRICS_PERIODIC_X];
  A.py = cfl[COMPUTE_DIFF_METRICS_PERIODIC_Y];
  DM_LAUNCH2D(k_diff_metrics, d->its, d->ite, d->jts - 1, d->jte, A, *d);
}

void cal_deform_and_div_hip(const float *u, const float *v, const float *w, float *div, float *defor11, float *defor22, float *defor33, float *defor12, float *defor13, float *defor23, float *nba_rij, const int *n_nba_rij, const float *u_base, const float *v_base, const float *msfux, const float *msfuy, const float *msfvx, const float *msfvy, const float *msftx, const float *msfty, const float *rdx, const float *rdy, const float *dn, const float *dnw, const float *rdz, const float *rdzw, const float *fnm, const float *fnp, const float *cf1, const float *cf2, const float *cf3, const float *zx, const float *zy, const int *cfl, const wrf_dims *d) {
  (void)nba_rij;  // dispatched only for sfs_opt == 0
  (void)n_nba_rij;
  const wrf_dims &D = *d;
  DefArgs A;
  A.u = DEV(const float, u);
  A.v = DEV(const float, v);
  A.w = DEV(const float, w);
  A.u_base = DEV(const float, u_base);
  A.v_base = DEV(const float, v_base);
  A.msfux = DEV(const float, msfux);
  A.msfuy = DEV(const float, msfuy);
  A.msfvx = DEV(const float, msfvx);
  A.msfvy = DEV(const float, msfvy);
  A.msftx = DEV(const float, msftx);
  A.msfty = DEV(const float, msfty);
  A.fnm = DEV(const float, fnm);
  A.fnp = DEV(const float, fnp);
  A.rdz = DEV(const float, rdz);
  A.rdzw = DEV(const float, rdzw);
  A.zx = DEV(const float, zx);
  A.zy = DEV(const float, zy);
  A.div = DEV(float, div);
  A.d11 = DEV(float, defor11);
  A.d22 = DEV(float, defor22);
  A.d33 = DEV(float, defor33);
  A.d12 = DEV(float, defor12);
  A.d13 = DEV(float, defor13);
  A.d23 = DEV(float, defor23);
  A.rdx = *rdx;
  A.rdy = *rdy;
  A.cf1 = *cf1;
  A.cf2 = *cf2;
  A.cf3 = *cf3;
  {  // cft2 = - 0.5 * dnw(kte-1) / dn(kte-1)   (1D vertical constants, read on host)
    const int k = D.kte - 1;
    A.cft2 = -(0.5f * dnw[k - D.kms] / dn[k - D.kms]);
    A.cft1 = 1.0f - A.cft2;
  }
  const int nested = cfl[CAL_DEFORM_AND_DIV_NESTED];
  const int oxe = cfl[CAL_DEFORM_AND_DIV_OPEN_XE], oxs = cfl[CAL_DEFORM_AND_DIV_OPEN_XS];
  const int oye = cfl[CAL_DEFORM_AND_DIV_OPEN_YE], oys = cfl[CAL_DEFORM_AND_DIV_OPEN_YS];
  const int px = cfl[CAL_DEFORM_AND_DIV_PERIODIC_X], py = cfl[CAL_DEFORM_AND_DIV_PERIODIC_Y];
  const int spec = cfl[CAL_DEFORM_AND_DIV_SPECIFIED];
  A.mix_full = cfl[CAL_DEFORM_AND_DIV_MIX_FULL_FIELDS];
  A.polar = cfl[CAL_DEFORM_AND_DIV_POLAR];
  const bool bxs = oxs || spec || nested, bxe = oxe || spec || nested;
  const bool bys = oys || spec || nested, bye = oye || spec || nested;
  // defor12
  A.is3 = D.its; A.ie3 = D.ite; A.js3 = D.jts; A.je3 = D.jte;
  if (bxs) A.is3 = std::max(D.ids + 1, D.its);
  if (bxe) A.ie3 = std::min(D.ide - 1, D.ite);
  if (bys) A.js3 = std::max(D.jds + 1, D.jts);
  if (bye) A.je3 = std::min(D.jde - 1, D.jte);
  if (px) { A.is3 = D.its; A.ie3 = D.ite; }
  // defor13
  A.is4 = D.its; A.ie4 = std::min(D.ite, D.ide - 1); A.js4 = D.jts; A.je4 = std::min(D.jte, D.jde - 1);
  if (bxs) A.is4 = std::max(D.ids + 1, D.its);
  if (bys) A.js4 = std::max(D.jds + 1, D.jts);
  if (px) { A.is4 = D.its; A.ie4 = std::min(D.ite, D.ide); }
  if (py) A.je4 = std::min(D.jte, D.jde);
  // defor23
  A.is5 = D.its; A.ie5 = std::min(D.ite, D.ide - 1); A.js5 = D.jts; A.je5 = std::min(D.jte, D.jde - 1);
  if (bxs) A.is5 = std::max(D.ids + 1, D.its);
  if (bys) A.js5 = std::max(D.jds + 1, D.jts);
  if (py) A.je5 = std::min(D.jte, D.jde);
  if (px) { A.is5 = D.its; A.ie5 = std::min(D.ite, D.ide - 1); }

  DM_LAUNCH2D(k_deform_main, D.its, D.ite, D.jts, D.jte, A, D);

  // Boundary replication in the Fortran order (x-start, y-start, x-end, y-end); defor12 uses
  // the defor12 section ranges, defor13/defor23 the defor23 section ranges.
  const bool c12[4] = {!px && A.is3 == D.ids + 1, !py && A.js3 == D.jds + 1,
                       !px && A.ie3 == D.ide - 1, !py && A.je3 == D.jde - 1};
  const bool c3[4] = {!px && A.is5 == D.ids + 1, !py && A.js5 == D.jds + 1,
                      !px && A.ie5 == D.ide - 1, !py && A.je5 == D.jde - 1};
  const int dirs[4] = {0, 1, 0, 1};
  const int dsts[4] = {D.ids, D.jds, D.ide, D.jde};
  const int srcs[4] = {D.ids + 1, D.jds + 1, D.ide - 1, D.jde - 1};
  for (int s = 0; s < 4; ++s) {
    if (!c12[s] && !c3[s]) continue;
    const int n0 = dirs[s] ? D.its : D.jts, n1 = dirs[s] ? D.ite : D.jte;
    DM_LAUNCH2D(k_deform_copy, n0, n1, D.kts, D.kte, c12[s] ? A.d12 : nullptr,
                c3[s] ? A.d13 : nullptr, c3[s] ? A.d23 : nullptr, dirs[s], dsts[s], srcs[s], D);
  }
}
