// physics_mp.hip -- microphysics ports (phys/module_mp_*.F)
#include "wrf_gpu_protos.h"

// ---------------------------------------------------------------------------------------
// Kessler warm-rain microphysics (phys/module_mp_kessler.F). One thread per column:
// split-explicit rain sedimentation (adaptive number of substeps), then autoconversion,
// accretion, saturation adjustment and rain evaporation. The column arrays prodk(k) and
// vt(k) live in scratch (slots 40, 41) with the (i,k,j) layout; the other column arrays
// (rhok, vtden, rdzw, rdzk, factor) are recomputed from the 3D inputs.
// Note the Fortran loops start at k=1 (it assumes kts=1); mirrored.
// ---------------------------------------------------------------------------------------
struct KesslerArgs {
  float *t, *qv, *qc, *qr, *rainnc, *rainncv, *prodk, *vt;
  const float *rho, *pii, *z, *dz8w;
  float dt, xlv, cp, ep2, svp1, svp2, svp3, svpt0, rhowater;
};

// Fortran NINT for the (positive) Courant-number argument: round half away from zero
__device__ inline int f_nint(float x) { return (int)lroundf(x); }
// Fortran DIM(a,b) = MAX(a-b, 0)
__device__ inline float f_dim(float a, float b) { return a > b ? a - b : 0.f; }

__global__ void k_kessler(KesslerArgs A, wrf_dims d) {
  int i = d.its + blockIdx.x * blockDim.x + threadIdx.x;
  int j = d.jts + blockIdx.y * blockDim.y + threadIdx.y;
  if (i > d.ite || j > d.jte) return;
  const float c1 = .001f, c2 = .001f, c3 = 2.2f, c4 = .875f;
  const float max_cr_sedimentation = 0.75f;
  Idx3 x3(d);
  const long ij = Idx2(d)(i, j);
  const int kte = d.kte;
  const float dt = A.dt;
  const float f5 = A.svp2 * (A.svpt0 - A.svp3) * A.xlv / A.cp;
#define X(k) x3(i, k, j)
  float *prodk = A.prodk, *vt = A.vt;
  const float rho1 = A.rho[X(1)];
  // ---- sedimentation ----
  float crmax = 0.f;
  for (int k = 1; k <= kte; ++k) {
    float rhok = A.rho[X(k)];
    prodk[X(k)] = A.qr[X(k)];
    float qrr = fmaxf(0.f, A.qr[X(k)] * 0.001f * rhok);
    float vtden = sqrtf(rho1 / rhok);
    vt[X(k)] = 36.34f * (wrfm::powf(qrr, 0.1364f)) * vtden;
    float rdzw = 1.f / A.dz8w[X(k)];
    crmax = fmaxf(vt[X(k)] * dt * rdzw, crmax);
  }
  auto rdzk = [&](int k) {
    return (k < kte) ? 1.f / (A.z[X(k + 1)] - A.z[X(k)]) : 1.f / (A.z[X(kte)] - A.z[X(kte - 1)]);
  };
  int nfall = max(1, f_nint(0.5f + crmax / max_cr_sedimentation));
  float dtfall = dt / (float)nfall;
  float time_sediment = dt;
  while (nfall > 0) {
    time_sediment = time_sediment - dtfall;
    {
      int k = 1;
      float ppt = A.rho[X(k)] * prodk[X(k)] * vt[X(k)] * dtfall / A.rhowater;
      A.rainncv[ij] = ppt * 1000.f;
      A.rainnc[ij] = A.rainnc[ij] + ppt * 1000.f;
    }
    for (int k = d.kts; k <= kte - 1; ++k) {
      float rhok = A.rho[X(k)];
      float factor = dtfall * rdzk(k) / rhok;
      prodk[X(k)] = prodk[X(k)] - factor * (rhok * prodk[X(k)] * vt[X(k)] -
                                            A.rho[X(k + 1)] * prodk[X(k + 1)] * vt[X(k + 1)]);
    }
    {
      int k = kte;
      float factor = dtfall * rdzk(kte);
      prodk[X(k)] = prodk[X(k)] - factor * prodk[X(k)] * vt[X(k)];
    }
    if (nfall > 1) {
      nfall = nfall - 1;
      crmax = 0.f;
      for (int k = d.kts; k <= kte; ++k) {
        float rhok = A.rho[X(k)];
        float qrr = fmaxf(0.f, prodk[X(k)] * 0.001f * rhok);
        float vtden = sqrtf(rho1 / rhok);
        vt[X(k)] = 36.34f * (wrfm::powf(qrr, 0.1364f)) * vtden;
        float rdzw = 1.f / A.dz8w[X(k)];
        crmax = fmaxf(vt[X(k)] * time_sediment * rdzw, crmax);
      }
      int nfall_new = max(1, f_nint(0.5f + crmax / max_cr_sedimentation));
      if (nfall_new != nfall) {
        nfall = nfall_new;
        dtfall = time_sediment / nfall;
      }
    } else {
      nfall = 0;  // prod(k) = prodk(k)
    }
  }
  // ---- autoconversion, accretion, saturation adjustment, evaporation ----
  for (int k = d.kts; k <= kte; ++k) {
    long ik = X(k);
    float qr = A.qr[ik], qc = A.qc[ik], qv = A.qv[ik];
    const float rho = A.rho[ik], pii = A.pii[ik];
    float factorn = 1.0f / (1.f + c3 * dt * wrfm::powf(fmaxf(0.f, qr), c4));
    float qrprod = qc * (1.0f - factorn) + factorn * c1 * dt * fmaxf(qc - c2, 0.f);
    float rcgs = 0.001f * rho;
    qc = fmaxf(qc - qrprod, 0.f);
    qr = (qr + prodk[ik] - qr);
    qr = fmaxf(qr + qrprod, 0.f);
    float temp = pii * A.t[ik];
    float pressure = 1.000e+05f * (wrfm::powf(pii, 1004.f / 287.f));
    float gam = 2.5e+06f / (1004.f * pii);
    float es = 1000.f * A.svp1 * wrfm::expf(A.svp2 * (temp - A.svpt0) / (temp - A.svp3));
    float qvs = A.ep2 * es / (pressure - es);
    float tm = temp - A.svp3;
    float prod = (qv - qvs) / (1.f + pressure / (pressure - es) * qvs * f5 / (tm * tm));
    float ern = fminf(fminf(dt * (((1.6f + 124.9f * wrfm::powf(rcgs * qr, .2046f)) *
                                   wrfm::powf(rcgs * qr, .525f)) /
                                  (2.55e8f / (pressure * qvs) + 5.4e5f)) *
                                (f_dim(qvs, qv) / (rcgs * qvs)),
                            fmaxf(-prod - qc, 0.f)),
                      qr);
    float product = fmaxf(prod, -qc);
    A.t[ik] = A.t[ik] + gam * (product - ern);
    A.qv[ik] = fmaxf(qv - product + ern, 0.f);
    A.qc[ik] = qc + product;
    A.qr[ik] = qr - ern;
  }
#undef X
}

void kessler_hip(float *t, float *qv, float *qc, float *qr, const float *rho, const float *pii,
                 const float *dt_in, const float *z, const float *xlv, const float *cp,
                 const float *ep2, const float *svp1, const float *svp2, const float *svp3,
                 const float *svpt0, const float *rhowater, const float *dz8w, float *rainnc,
                 float *rainncv, const wrf_dims *dp) {
  const wrf_dims d = *dp;
  if (d.ite < d.its || d.jte < d.jts) return;
  if (d.kts != 1) {
    fprintf(stderr, "kessler_hip: kts=%d, the Fortran assumes kts=1\n", d.kts);
    abort();
  }
  Idx3 x3(d);
  size_t n3 = (size_t)x3.ni * x3.nk * (d.jme - d.jms + 1);
  KesslerArgs A;
  A.t = DEV(float, t); A.qv = DEV(float, qv); A.qc = DEV(float, qc); A.qr = DEV(float, qr);
  A.rainnc = DEV(float, rainnc); A.rainncv = DEV(float, rainncv);
  A.rho = DEV(const float, rho); A.pii = DEV(const float, pii);
  A.z = DEV(const float, z); A.dz8w = DEV(const float, dz8w);
  A.prodk = (float *)wrf_gpu_scratch(40, n3 * sizeof(float));
  A.vt = (float *)wrf_gpu_scratch(41, n3 * sizeof(float));
  A.dt = *dt_in; A.xlv = *xlv; A.cp = *cp; A.ep2 = *ep2; A.svp1 = *svp1; A.svp2 = *svp2;
  A.svp3 = *svp3; A.svpt0 = *svpt0; A.rhowater = *rhowater;
  hipLaunchKernelGGL(k_kessler, wrf_grid2d(d.its, d.ite, d.jts, d.jte), wrf_block2d(), 0,
                     wrf_gpu_stream(), A, d);
  WRF_KERNEL_POST();
}
