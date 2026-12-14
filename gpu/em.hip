// em.hip -- ports of dyn_em/module_em.F (rk_addtend_dry, ...)
#include "wrf_gpu_protos.h"

// ---------------------------------------------------------------------------------------
// rk_addtend_dry: add the (first-RK-step) physics/diffusion tendencies to the RK tendencies.
// Pointwise; u extends to ite, v to jte, w/ph to kte.
// ---------------------------------------------------------------------------------------
struct AddtendArgs {
  float *ru_tend, *rv_tend, *rw_tend, *ph_tend, *t_tend, *ru_tendf, *rv_tendf, *rw_tendf,
      *ph_tendf, *t_tendf, *mu_tend, *mu_tendf;
  const float *u_save, *v_save, *w_save, *ph_save, *t_save, *c1, *c2, *h_diabatic, *mut, *msfty,
      *msfuy, *msfvx, *msfvx_inv;
  int rk_step;
};

__global__ void k_rk_addtend_dry(AddtendArgs A, wrf_dims d, int ie_m, int je_m) {
  int i = d.its + blockIdx.x * blockDim.x + threadIdx.x;
  int j = d.jts + blockIdx.y * blockDim.y + threadIdx.y;
  if (i > d.ite || j > d.jte) return;
  Idx3 x3(d);
  const long ij = Idx2(d)(i, j);
  const bool pu = j <= je_m, pv = i <= ie_m, pm = pu && pv, rk1 = (A.rk_step == 1);
  for (int k = d.kts; k <= d.kte - 1; ++k) {
    long ik = x3(i, k, j);
    if (pu) {
      if (rk1) A.ru_tendf[ik] = A.ru_tendf[ik] + A.u_save[ik] * A.msfuy[ij];
      A.ru_tend[ik] = A.ru_tend[ik] + A.ru_tendf[ik] / A.msfuy[ij];
    }
    if (pv) {
      if (rk1) A.rv_tendf[ik] = A.rv_tendf[ik] + A.v_save[ik] * A.msfvx[ij];
      A.rv_tend[ik] = A.rv_tend[ik] + A.rv_tendf[ik] * A.msfvx_inv[ij];
    }
  }
  if (!pm) return;
  const float msfty = A.msfty[ij];
  for (int k = d.kts; k <= d.kte; ++k) {
    long ik = x3(i, k, j);
    if (rk1) A.rw_tendf[ik] = A.rw_tendf[ik] + A.w_save[ik] * msfty;
    A.rw_tend[ik] = A.rw_tend[ik] + A.rw_tendf[ik] / msfty;
    if (rk1) A.ph_tendf[ik] = A.ph_tendf[ik] + A.ph_save[ik];
    A.ph_tend[ik] = A.ph_tend[ik] + A.ph_tendf[ik] / msfty;
  }
  const float mut = A.mut[ij];
  for (int k = d.kts; k <= d.kte - 1; ++k) {
    long ik = x3(i, k, j);
    if (rk1) A.t_tendf[ik] = A.t_tendf[ik] + A.t_save[ik];
    A.t_tend[ik] = A.t_tend[ik] + A.t_tendf[ik] / msfty +
                   (K1(A.c1, k, d) * mut + K1(A.c2, k, d)) * A.h_diabatic[ik] / msfty;
  }
  A.mu_tend[ij] = A.mu_tend[ij] + A.mu_tendf[ij];
}

void rk_addtend_dry_hip(float *ru_tend, float *rv_tend, float *rw_tend, float *ph_tend,
                        float *t_tend, float *ru_tendf, float *rv_tendf, float *rw_tendf,
                        float *ph_tendf, float *t_tendf, const float *u_save, const float *v_save,
                        const float *w_save, const float *ph_save, const float *t_save,
                        float *mu_tend, float *mu_tendf, const int *rk_step, const float *c1,
                        const float *c2, const float *h_diabatic, const float *mut,
                        const float *msftx, const float *msfty, const float *msfux,
                        const float *msfuy, const float *msfvx, const float *msfvx_inv,
                        const float *msfvy, const int *ips, const int *ipe, const int *jps,
                        const int *jpe, const int *kps, const int *kpe, const wrf_dims *dp) {
  const wrf_dims d = *dp;
  if (d.ite < d.its || d.jte < d.jts) return;
  AddtendArgs A;
  A.ru_tend = DEV(float, ru_tend); A.rv_tend = DEV(float, rv_tend); A.rw_tend = DEV(float, rw_tend);
  A.ph_tend = DEV(float, ph_tend); A.t_tend = DEV(float, t_tend);
  A.ru_tendf = DEV(float, ru_tendf); A.rv_tendf = DEV(float, rv_tendf);
  A.rw_tendf = DEV(float, rw_tendf); A.ph_tendf = DEV(float, ph_tendf);
  A.t_tendf = DEV(float, t_tendf); A.mu_tend = DEV(float, mu_tend); A.mu_tendf = DEV(float, mu_tendf);
  A.u_save = DEV(const float, u_save); A.v_save = DEV(const float, v_save);
  A.w_save = DEV(const float, w_save); A.ph_save = DEV(const float, ph_save);
  A.t_save = DEV(const float, t_save); A.c1 = DEV(const float, c1); A.c2 = DEV(const float, c2);
  A.h_diabatic = DEV(const float, h_diabatic); A.mut = DEV(const float, mut);
  A.msfty = DEV(const float, msfty); A.msfuy = DEV(const float, msfuy);
  A.msfvx = DEV(const float, msfvx); A.msfvx_inv = DEV(const float, msfvx_inv);
  A.rk_step = *rk_step;
  hipLaunchKernelGGL(k_rk_addtend_dry, wrf_grid2d(d.its, d.ite, d.jts, d.jte), wrf_block2d(), 0,
                     wrf_gpu_stream(), A, d, std::min(d.ite, d.ide - 1), std::min(d.jte, d.jde - 1));
  WRF_KERNEL_POST();
}
