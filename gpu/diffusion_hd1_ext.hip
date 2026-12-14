// diffusion_hd1_ext.hip -- diff_opt=1 horizontal diffusion on coordinate surfaces:
// port of horizontal_diffusion (dyn_em/module_big_step_utilities_em.F), names 'u','v','w' and
// scalars (anything else). One thread per (i,j) column, Fortran evaluation order kept
// (-ffp-contract=off). The dispatcher passes name as ICHAR(name).
#include "wrf_gpu.h"

namespace {
// cfl[] order = config_flags of the horizontal_diffusion entry in gpu/dispatch_spec.py
enum { HX_SPECIFIED = 0, HX_NESTED, HX_OPEN_XS, HX_OPEN_XE, HX_OPEN_YS, HX_OPEN_YE, HX_PERIODIC_X,
       HX_POLAR };

struct Hd1Args {
  const float *field, *mut, *c1, *c2, *msfux, *msfuy, *msfvx, *msfvx_inv, *msfvy, *msftx, *msfty,
      *xk;
  float *tend;
  float rdx, rdy;
  int name;  // 'u','v','w' or 0 (scalar)
};

__global__ void hd1_kernel(Hd1Args A, wrf_dims d, int is, int ie, int js, int je, int k0) {
  const int i = is + blockIdx.x * blockDim.x + threadIdx.x;
  const int j = js + blockIdx.y * blockDim.y + threadIdx.y;
  if (i > ie || j > je) return;
  const Idx3 x3(d);
  const Idx2 x2(d);
  const int ktf = std::min(d.kte, d.kde - 1);
  const float rdx = A.rdx, rdy = A.rdy;
  auto m2 = [&](const float *a, int ii, int jj) { return a[x2(ii, jj)]; };
  for (int k = k0; k <= ktf; ++k) {
    const float c1 = K1(A.c1, k, d), c2 = K1(A.c2, k, d);
    auto M = [&](int ii, int jj) { return c1 * A.mut[x2(ii, jj)] + c2; };
    auto K = [&](int ii, int kk, int jj) { return A.xk[x3(ii, kk, jj)]; };
    float mkrdxm, mkrdxp, mrdx, mkrdym, mkrdyp, mrdy;
    if (A.name == 'u') {
      mkrdxm = (m2(A.msftx, i - 1, j) / m2(A.msfty, i - 1, j)) * M(i - 1, j) * K(i - 1, k, j) * rdx;
      mkrdxp = (m2(A.msftx, i, j) / m2(A.msfty, i, j)) * M(i, j) * K(i, k, j) * rdx;
      mrdx = m2(A.msfux, i, j) * m2(A.msfuy, i, j) * rdx;
      mkrdym = ((m2(A.msfuy, i, j) + m2(A.msfuy, i, j - 1)) / (m2(A.msfux, i, j) + m2(A.msfux, i, j - 1))) *
               0.25f * (M(i, j) + M(i, j - 1) + M(i - 1, j - 1) + M(i - 1, j)) *
               0.25f * (K(i, k, j) + K(i, k, j - 1) + K(i - 1, k, j - 1) + K(i - 1, k, j)) * rdy;
      mkrdyp = ((m2(A.msfuy, i, j) + m2(A.msfuy, i, j + 1)) / (m2(A.msfux, i, j) + m2(A.msfux, i, j + 1))) *
               0.25f * (M(i, j) + M(i, j + 1) + M(i - 1, j + 1) + M(i - 1, j)) *
               0.25f * (K(i, k, j) + K(i, k, j + 1) + K(i - 1, k, j + 1) + K(i - 1, k, j)) * rdy;
      mrdy = m2(A.msfux, i, j) * m2(A.msfuy, i, j) * rdy;
    } else if (A.name == 'v') {
      mkrdxm = ((m2(A.msfvx, i, j) + m2(A.msfvx, i - 1, j)) / (m2(A.msfvy, i, j) + m2(A.msfvy, i - 1, j))) *
               0.25f * (M(i, j) + M(i, j - 1) + M(i - 1, j - 1) + M(i - 1, j)) *
               0.25f * (K(i, k, j) + K(i, k, j - 1) + K(i - 1, k, j - 1) + K(i - 1, k, j)) * rdx;
      mkrdxp = ((m2(A.msfvx, i, j) + m2(A.msfvx, i + 1, j)) / (m2(A.msfvy, i, j) + m2(A.msfvy, i + 1, j))) *
               0.25f * (M(i, j) + M(i, j - 1) + M(i + 1, j - 1) + M(i + 1, j)) *
               0.25f * (K(i, k, j) + K(i, k, j - 1) + K(i + 1, k, j - 1) + K(i + 1, k, j)) * rdx;
      mrdx = m2(A.msfvx, i, j) * m2(A.msfvy, i, j) * rdx;
      mkrdym = (m2(A.msfty, i, j - 1) / m2(A.msftx, i, j - 1)) * K(i, k, j - 1) * rdy;
      mkrdyp = (m2(A.msfty, i, j) / m2(A.msftx, i, j)) * K(i, k, j) * rdy;
      mrdy = m2(A.msfvx, i, j) * m2(A.msfvy, i, j) * rdy;
    } else if (A.name == 'w') {
      mkrdxm = (m2(A.msfux, i, j) / m2(A.msfuy, i, j)) *
               0.25f * (M(i, j) + M(i - 1, j) + M(i, j) + M(i - 1, j)) *
               0.25f * (K(i, k, j) + K(i - 1, k, j) + K(i, k - 1, j) + K(i - 1, k - 1, j)) * rdx;
      mkrdxp = (m2(A.msfux, i + 1, j) / m2(A.msfuy, i + 1, j)) *
               0.25f * (M(i + 1, j) + M(i, j) + M(i + 1, j) + M(i, j)) *
               0.25f * (K(i + 1, k, j) + K(i, k, j) + K(i + 1, k - 1, j) + K(i, k - 1, j)) * rdx;
      mrdx = m2(A.msftx, i, j) * m2(A.msfty, i, j) * rdx;
      mkrdym = (m2(A.msfvy, i, j) * m2(A.msfvx_inv, i, j)) *
               0.25f * (M(i, j) + M(i, j - 1) + M(i, j) + M(i, j - 1)) *
               0.25f * (K(i, k, j) + K(i, k, j - 1) + K(i, k - 1, j) + K(i, k - 1, j - 1)) * rdy;
      mkrdyp = (m2(A.msfvy, i, j + 1) * m2(A.msfvx_inv, i, j + 1)) *
               0.25f * (M(i, j + 1) + M(i, j) + M(i, j + 1) + M(i, j)) *
               0.25f * (K(i, k, j + 1) + K(i, k, j) + K(i, k - 1, j + 1) + K(i, k - 1, j)) * rdy;
      mrdy = m2(A.msftx, i, j) * m2(A.msfty, i, j) * rdy;
    } else {
      mkrdxm = (m2(A.msfux, i, j) / m2(A.msfuy, i, j)) * 0.5f * (K(i, k, j) + K(i - 1, k, j)) * 0.5f *
               (M(i, j) + M(i - 1, j)) * rdx;
      mkrdxp = (m2(A.msfux, i + 1, j) / m2(A.msfuy, i + 1, j)) * 0.5f * (K(i + 1, k, j) + K(i, k, j)) *
               0.5f * (M(i + 1, j) + M(i, j)) * rdx;
      mrdx = m2(A.msftx, i, j) * m2(A.msfty, i, j) * rdx;
      mkrdym = (m2(A.msfvy, i, j) * m2(A.msfvx_inv, i, j)) * 0.5f * (K(i, k, j) + K(i, k, j - 1)) * 0.5f *
               (M(i, j) + M(i, j - 1)) * rdy;
      mkrdyp = (m2(A.msfvy, i, j + 1) * m2(A.msfvx_inv, i, j + 1)) * 0.5f * (K(i, k, j + 1) + K(i, k, j)) *
               0.5f * (M(i, j + 1) + M(i, j)) * rdy;
      mrdy = m2(A.msftx, i, j) * m2(A.msfty, i, j) * rdy;
    }
    const long ik = x3(i, k, j);
    const float *f = A.field;
    const float fc = f[ik];
    A.tend[ik] = A.tend[ik] + (mrdx * (mkrdxp * (f[x3(i + 1, k, j)] - fc) - mkrdxm * (fc - f[x3(i - 1, k, j)])) +
                               mrdy * (mkrdyp * (f[x3(i, k, j + 1)] - fc) - mkrdym * (fc - f[x3(i, k, j - 1)])));
  }
}
}  // namespace

extern "C" void horizontal_diffusion_hip(const int *name, const float *field, float *tendency,
                                         const float *mut, const float *c1, const float *c2,
                                         const float *msfux, const float *msfuy,
                                         const float *msfvx, const float *msfvx_inv,
                                         const float *msfvy, const float *msftx,
                                         const float *msfty, const float *khdif,
                                         const float *xkmhd, const float *rdx, const float *rdy,
                                         const int *cfl, const wrf_dims *dp) {
  (void)khdif;
  const wrf_dims d = *dp;
  char nm = (char)*name;
  const bool spec = cfl[HX_SPECIFIED] || cfl[HX_NESTED];
  const bool oxs = cfl[HX_OPEN_XS] || spec, oxe = cfl[HX_OPEN_XE] || spec;
  const bool oys = cfl[HX_OPEN_YS] || spec, oye = cfl[HX_OPEN_YE] || spec;
  int is = d.its, ie, js = d.jts, je, k0 = d.kts;
  if (nm == 'u') {
    ie = d.ite; je = std::min(d.jte, d.jde - 1);
    if (oxs) is = std::max(d.ids + 1, d.its);
    if (oxe) ie = std::min(d.ide - 1, d.ite);
    if (oys) js = std::max(d.jds + 1, d.jts);
    if (oye) je = std::min(d.jde - 2, d.jte);
    if (cfl[HX_PERIODIC_X]) { is = d.its; ie = d.ite; }
  } else if (nm == 'v') {
    ie = std::min(d.ite, d.ide - 1); je = d.jte;
    if (oxs) is = std::max(d.ids + 1, d.its);
    if (oxe) ie = std::min(d.ide - 2, d.ite);
    if (oys) js = std::max(d.jds + 1, d.jts);
    if (oye) je = std::min(d.jde - 1, d.jte);
    if (cfl[HX_PERIODIC_X]) { is = d.its; ie = std::min(d.ite, d.ide - 1); }
    if (cfl[HX_POLAR]) { js = std::max(d.jds + 1, d.jts); je = std::min(d.jde - 1, d.jte); }
  } else {
    ie = std::min(d.ite, d.ide - 1); je = std::min(d.jte, d.jde - 1);
    if (oxs) is = std::max(d.ids + 1, d.its);
    if (oxe) ie = std::min(d.ide - 2, d.ite);
    if (oys) js = std::max(d.jds + 1, d.jts);
    if (oye) je = std::min(d.jde - 2, d.jte);
    if (cfl[HX_PERIODIC_X]) { is = d.its; ie = std::min(d.ite, d.ide - 1); }
    if (nm == 'w') k0 = d.kts + 1;
    else nm = 0;
  }
  if (ie < is || je < js) return;
  Hd1Args A;
  A.field = DEV(const float, field); A.tend = DEV(float, tendency); A.mut = DEV(const float, mut);
  A.c1 = DEV(const float, c1); A.c2 = DEV(const float, c2);
  A.msfux = DEV(const float, msfux); A.msfuy = DEV(const float, msfuy);
  A.msfvx = DEV(const float, msfvx); A.msfvx_inv = DEV(const float, msfvx_inv);
  A.msfvy = DEV(const float, msfvy); A.msftx = DEV(const float, msftx);
  A.msfty = DEV(const float, msfty); A.xk = DEV(const float, xkmhd);
  A.rdx = *rdx; A.rdy = *rdy; A.name = nm;
  hipLaunchKernelGGL(hd1_kernel, wrf_grid2d(is, ie, js, je), wrf_block2d(), 0, wrf_gpu_stream(), A,
                     d, is, ie, js, je, k0);
  WRF_KERNEL_POST();
}
