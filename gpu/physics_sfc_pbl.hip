// physics_sfc_pbl.hip -- surface layer, land surface and PBL ports:
//   sfclayrev (phys/module_sf_sfclayrev.F + physics_mmm/sf_sfclayrev.F90, revised MM5 sfclay)
//   slab      (phys/module_sf_slab.F, 5-layer thermal diffusion LSM)
//   ysu       (phys/module_bl_ysu.F + physics_mmm/bl_ysu.F90, YSU PBL)
// kind_phys is REAL(4) in single-precision WRF builds (ccpp_kind_types), so all of this is float.
#include "wrf_gpu_protos.h"
#include <cmath>

// ======================================================================================
// sfclayrev
// ======================================================================================
// Stability-function lookup tables (sf_sfclayrev_init). Built on the host with the same
// float libm calls gfortran makes (logf, powf, atanf; x**2. -> x*x; constants folded in
// single precision), then uploaded once.
namespace sfcl {
static float *d_tab = nullptr;  // 4 x 1001: psim_stab, psih_stab, psim_unstab, psih_unstab
static float h_tab[4][1001];

static float psim_stable_full_h(float zolf) {
  return -6.1f * logf(zolf + powf(1.f + powf(zolf, 2.5f), 1.f / 2.5f));
}
static float psih_stable_full_h(float zolf) {
  return -5.3f * logf(zolf + powf(1.f + powf(zolf, 1.1f), 1.f / 1.1f));
}
static float psim_unstable_full_h(float zolf) {
  const float s3 = sqrtf(3.f), at1 = atanf(1.f);
  float x = powf(1.f - 16.f * zolf, .25f);
  float psimk = 2.f * logf(0.5f * (1.f + x)) + logf(0.5f * (1.f + x * x)) - 2.f * atanf(x) + 2.f * at1;
  float ym = powf(1.f - 10.f * zolf, 0.33f);
  float psimc = (3.f / 2.f) * logf((ym * ym + ym + 1.f) / 3.f) - s3 * atanf((2.f * ym + 1.f) / s3) +
                4.f * at1 / s3;
  return (psimk + zolf * zolf * (psimc)) / (1.f + zolf * zolf);
}
static float psih_unstable_full_h(float zolf) {
  const float s3 = sqrtf(3.f), at1 = atanf(1.f);
  float y = powf(1.f - 16.f * zolf, .5f);
  float psihk = 2.f * logf((1.f + y) / 2.f);
  float yh = powf(1.f - 34.f * zolf, 0.33f);
  float psihc = (3.f / 2.f) * logf((yh * yh + yh + 1.f) / 3.f) - s3 * atanf((2.f * yh + 1.f) / s3) +
                4.f * at1 / s3;
  return (psihk + zolf * zolf * (psihc)) / (1.f + zolf * zolf);
}
static const float *tables() {
  if (!d_tab) {
    for (int n = 0; n <= 1000; ++n) {
      float zolf = (float)n * 0.01f;
      h_tab[0][n] = psim_stable_full_h(zolf);
      h_tab[1][n] = psih_stable_full_h(zolf);
      zolf = -(float)n * 0.01f;
      h_tab[2][n] = psim_unstable_full_h(zolf);
      h_tab[3][n] = psih_unstable_full_h(zolf);
    }
    WRF_HIP_CHECK(hipMalloc(&d_tab, sizeof(h_tab)));
    WRF_HIP_CHECK(hipMemcpy(d_tab, h_tab, sizeof(h_tab), hipMemcpyHostToDevice));
  }
  return d_tab;
}

// device versions of the "full" functions (used beyond the table range)
__device__ inline float psim_stable_full(float zolf) {
  return -6.1f * wrfm::logf(zolf + wrfm::powf(1.f + wrfm::powf(zolf, 2.5f), 1.f / 2.5f));
}
__device__ inline float psih_stable_full(float zolf) {
  return -5.3f * wrfm::logf(zolf + wrfm::powf(1.f + wrfm::powf(zolf, 1.1f), 1.f / 1.1f));
}
__device__ inline float psim_unstable_full(float zolf) {
  const float s3 = sqrtf(3.f), at1 = wrfm::atanf(1.f);
  float x = wrfm::powf(1.f - 16.f * zolf, .25f);
  float psimk = 2.f * wrfm::logf(0.5f * (1.f + x)) + wrfm::logf(0.5f * (1.f + x * x)) -
                2.f * wrfm::atanf(x) + 2.f * at1;
  float ym = wrfm::powf(1.f - 10.f * zolf, 0.33f);
  float psimc = (3.f / 2.f) * wrfm::logf((ym * ym + ym + 1.f) / 3.f) -
                s3 * wrfm::atanf((2.f * ym + 1.f) / s3) + 4.f * at1 / s3;
  return (psimk + zolf * zolf * (psimc)) / (1.f + zolf * zolf);
}
__device__ inline float psih_unstable_full(float zolf) {
  const float s3 = sqrtf(3.f), at1 = wrfm::atanf(1.f);
  float y = wrfm::powf(1.f - 16.f * zolf, .5f);
  float psihk = 2.f * wrfm::logf((1.f + y) / 2.f);
  float yh = wrfm::powf(1.f - 34.f * zolf, 0.33f);
  float psihc = (3.f / 2.f) * wrfm::logf((yh * yh + yh + 1.f) / 3.f) -
                s3 * wrfm::atanf((2.f * yh + 1.f) / s3) + 4.f * at1 / s3;
  return (psihk + zolf * zolf * (psihc)) / (1.f + zolf * zolf);
}

struct Psi {
  const float *t;  // device tables
  __device__ float lookup(int which, float a, float full) const {
    // a = +zolf*100 (stable) or -zolf*100 (unstable); int() truncates toward zero
    int nzol = (int)a;
    float rzol = a - (float)nzol;
    const float *tb = t + which * 1001;
    if (nzol + 1 < 1000) return tb[nzol] + rzol * (tb[nzol + 1] - tb[nzol]);
    return full;
  }
  __device__ float m_st(float z) const {
    int n = (int)(z * 100.f);
    return (n + 1 < 1000) ? lookup(0, z * 100.f, 0.f) : psim_stable_full(z);
  }
  __device__ float h_st(float z) const {
    int n = (int)(z * 100.f);
    return (n + 1 < 1000) ? lookup(1, z * 100.f, 0.f) : psih_stable_full(z);
  }
  __device__ float m_un(float z) const {
    int n = (int)(-z * 100.f);
    return (n + 1 < 1000) ? lookup(2, -z * 100.f, 0.f) : psim_unstable_full(z);
  }
  __device__ float h_un(float z) const {
    int n = (int)(-z * 100.f);
    return (n + 1 < 1000) ? lookup(3, -z * 100.f, 0.f) : psih_unstable_full(z);
  }
};

// zolri2 modifies its first argument (Fortran INTENT(INOUT))
__device__ inline float zolri2(float &zol2, float ri2, float z, float z0, const Psi &P) {
  if (zol2 * ri2 < 0.f) zol2 = 0.f;
  float zol20 = zol2 * z0 / z;
  float zol3 = zol2 + zol20;
  float psix2, psih2;
  if (ri2 < 0.f) {
    psix2 = wrfm::logf((z + z0) / z0) - (P.m_un(zol3) - P.m_un(zol20));
    psih2 = wrfm::logf((z + z0) / z0) - (P.h_un(zol3) - P.h_un(zol20));
  } else {
    psix2 = wrfm::logf((z + z0) / z0) - (P.m_st(zol3) - P.m_st(zol20));
    psih2 = wrfm::logf((z + z0) / z0) - (P.h_st(zol3) - P.h_st(zol20));
  }
  return zol2 * psih2 / (psix2 * psix2) - ri2;
}

// secant iteration; the Fortran result is undefined if it returns before the first update
// (fx1 == fx2 on entry): we return 0 there.
__device__ inline float zolri(float ri, float z, float z0, const Psi &P) {
  float x1, x2, res = 0.f;
  if (ri < 0.f) { x1 = -5.f; x2 = 0.f; } else { x1 = 0.f; x2 = 5.f; }
  float fx1 = zolri2(x1, ri, z, z0, P);
  float fx2 = zolri2(x2, ri, z, z0, P);
  int iter = 0;
  while (fabsf(x1 - x2) > 0.01f) {
    if (iter == 10) return res;
    if (fx1 == fx2) return res;
    if (fabsf(fx2) < fabsf(fx1)) {
      x1 = x1 - fx1 / (fx2 - fx1) * (x2 - x1);
      fx1 = zolri2(x1, ri, z, z0, P);
      res = x1;
    } else {
      x2 = x2 - fx2 / (fx2 - fx1) * (x2 - x1);
      fx2 = zolri2(x2, ri, z, z0, P);
      res = x2;
    }
    iter = iter + 1;
  }
  return res;
}

__device__ inline float depth_dependent_z0(float water_depth, float z0, float ust) {
  float effective_depth;
  if (water_depth < 10.0f) effective_depth = 10.0f;
  else if (water_depth > 100.0f) effective_depth = 100.0f;
  else effective_depth = water_depth;
  float depth_b = 1.f / 30.0f * wrfm::logf(1260.0f / effective_depth);
  float r = wrfm::expf((2.7f * ust - 1.8f / depth_b) / (ust + 0.17f / depth_b));
  return fminf(r, 0.1f);
}

struct SfclArgs {
  const float *u3d, *v3d, *t3d, *qv3d, *p3d, *dz8w, *psfc, *pblh, *mavail, *xland, *tsk, *dx,
      *lakemask, *water_depth;
  float *chs, *chs2, *cqs2, *cpm, *znt, *ust, *zol, *mol, *regime, *psim, *psih, *fm, *fh, *hfx,
      *qfx, *lh, *flhc, *flqc, *qgh, *qsfc, *rmol, *u10, *v10, *th2, *t2, *q2, *gz1oz0, *wspd, *br,
      *ustm, *ck, *cka, *cd, *cda;
  float cp, g, rovcp, r, xlv, svp1, svp2, svp3, svpt0, ep1, ep2, karman, p1000mb;
  int isfflx, shalwater_z0, scm_force_flux, has_isftcflx, isftcflx, has_iz0tlnd, iz0tlnd,
      has_scm;
  Psi P;
};

// psih-type triple for a roughness length zr: (psih, psih10, psih2) given zol, za
__device__ inline void psih3(const Psi &P, float zol, float za, float zr, float &ph, float &ph10,
                             float &ph2) {
  float zolzz = zol * (za + zr) / za;
  float zol10 = zol * (10.f + zr) / za;
  float zol2 = zol * (2.f + zr) / za;
  float zol0 = zol * zr / za;
  if (zol > 0.f) {
    ph = P.h_st(zolzz) - P.h_st(zol0);
    ph10 = P.h_st(zol10) - P.h_st(zol0);
    ph2 = P.h_st(zol2) - P.h_st(zol0);
  } else if (zol == 0.f) {
    ph = 0.f; ph10 = 0.f; ph2 = 0.f;
  } else {
    ph = P.h_un(zolzz) - P.h_un(zol0);
    ph10 = P.h_un(zol10) - P.h_un(zol0);
    ph2 = P.h_un(zol2) - P.h_un(zol0);
  }
}

__global__ void k_sfclayrev(SfclArgs A, wrf_dims d) {
  int i = d.its + blockIdx.x * blockDim.x + threadIdx.x;
  int j = d.jts + blockIdx.y * blockDim.y + threadIdx.y;
  if (i > d.ite || j > d.jte) return;
  const Psi &P = A.P;
  const long ij = Idx2(d)(i, j);
  const long ik = Idx3(d)(i, d.kts, j);
  const float vconvc = 1.f, czo = 0.0185f, ozo = 1.59e-5f;
  const float xka = 2.4e-5f, prt = 1.f, salinity_factor = 0.98f;
  const float cp = A.cp, g = A.g, karman = A.karman, ep1 = A.ep1, ep2 = A.ep2;
  // pre_run: lowest level
  const float dz1d = A.dz8w[ik], ux = A.u3d[ik], vx = A.v3d[ik], qv1d = A.qv3d[ik],
              p1d = A.p3d[ik], t1d = A.t3d[ik];
  const float psfcpa = A.psfc[ij], tsk = A.tsk[ij], xland = A.xland[ij];
  float znt = A.znt[ij], ust = A.ust[ij], qsfc = A.qsfc[ij], hfx = A.hfx[ij], qfx = A.qfx[ij];
  float mol = A.mol[ij], zol = A.zol[ij];
  float cf = 0.f;
  float psfc = psfcpa / 1000.f;
  float tgdsa = tsk;
  float thgb = tsk * wrfm::powf(A.p1000mb / psfcpa, A.rovcp);
  float pl = p1d / 1000.f;
  float scr3 = t1d;
  float thcon = wrfm::powf(A.p1000mb * 0.001f / pl, A.rovcp);
  float thx = scr3 * thcon;
  float qx = qv1d;
  float tvcon = (1.f + ep1 * qx);
  float thvx = thx * tvcon;
  float scr4 = scr3 * tvcon;
  float flhc = 0.f, flqc = 0.f;
  float e1 = A.svp1 * wrfm::expf(A.svp2 * (tgdsa - A.svpt0) / (tgdsa - A.svp3));
  if (xland > 1.5f && A.lakemask[ij] == 0.f) e1 = e1 * salinity_factor;
  if (xland > 1.5f || qsfc <= 0.0f) qsfc = ep2 * e1 / (psfc - e1);
  e1 = A.svp1 * wrfm::expf(A.svp2 * (t1d - A.svpt0) / (t1d - A.svp3));
  pl = p1d / 1000.f;
  float qgh = ep2 * e1 / (pl - e1);
  float cpm = cp * (1.f + 0.8f * qx);
  float zqklp1 = 0.f;
  float rhox = psfc * 1000.f / (A.r * scr4);
  float zqkl = dz1d + zqklp1;
  float za = 0.5f * (zqkl + zqklp1);
  float govrth = g / thx;
  float gz1oz0 = wrfm::logf((za + znt) / znt);
  float gz2oz0 = wrfm::logf((2.f + znt) / znt);
  float gz10oz0 = wrfm::logf((10.f + znt) / znt);
  float zl = ((xland - 1.5f) >= 0.f) ? znt : 0.01f;
  float wspd = sqrtf(ux * ux + vx * vx);
  float tskv = thgb * (1.f + ep1 * qsfc);
  float dthvdz = (thvx - tskv);
  float vconv;
  if (xland < 1.5f) {
    float fluxc = fmaxf(hfx / rhox / cp + ep1 * tskv * qfx / rhox, 0.f);
    vconv = vconvc * wrfm::powf(g / tgdsa * A.pblh[ij] * fluxc, .33f);
  } else {
    float dthvm = (-dthvdz >= 0.f) ? -dthvdz : 0.f;
    vconv = sqrtf(dthvm);
  }
  float vsgd = 0.32f * wrfm::powf(fmaxf(A.dx[ij] / 5000.f - 1.f, 0.f), .33f);
  wspd = sqrtf(wspd * wspd + vconv * vconv + vsgd * vsgd);
  wspd = fmaxf(wspd, 0.1f);
  float br = govrth * za * dthvdz / (wspd * wspd);
  if (mol < 0.f) br = fminf(br, 0.0f);
  float rmol = -govrth * dthvdz * za * karman;
  // ---- 320: stability regime ----
  if (br > 0.f) {
    zol = (br > 250.0f) ? zolri(250.0f, za, znt, P) : zolri(br, za, znt, P);
  }
  if (br < 0.f) {
    if (ust < 0.001f) {
      zol = br * gz1oz0;
    } else {
      zol = (br < -250.0f) ? zolri(-250.0f, za, znt, P) : zolri(br, za, znt, P);
    }
  }
  float zolzz = zol * (za + znt) / za;
  float zol10 = zol * (10.f + znt) / za;
  float zol2 = zol * (2.f + znt) / za;
  float zol0 = zol * znt / za;
  float zl2 = (2.f) / za * zol;
  float zl10 = (10.f) / za * zol;
  if ((xland - 1.5f) < 0.f) zl = (0.01f) / za * zol;
  else zl = zol0;
  float regime, psim, psih, psim10, psih10, psim2, psih2, pq, pq2, pq10;
  if (br < 0.f) {
    regime = 4.f;
    psim = P.m_un(zolzz) - P.m_un(zol0);
    psih = P.h_un(zolzz) - P.h_un(zol0);
    psim10 = P.m_un(zol10) - P.m_un(zol0);
    psih10 = P.h_un(zol10) - P.h_un(zol0);
    psim2 = P.m_un(zol2) - P.m_un(zol0);
    psih2 = P.h_un(zol2) - P.h_un(zol0);
    pq = P.h_un(zol) - P.h_un(zl);
    pq2 = P.h_un(zl2) - P.h_un(zl);
    pq10 = P.h_un(zl10) - P.h_un(zl);
    psih = fminf(psih, 0.9f * gz1oz0);
    psim = fminf(psim, 0.9f * gz1oz0);
    psih2 = fminf(psih2, 0.9f * gz2oz0);
    psim10 = fminf(psim10, 0.9f * gz10oz0);
    psih10 = fminf(psih10, 0.9f * gz10oz0);
    rmol = zol / za;
  } else if (br == 0.f) {
    regime = 3.f;
    psim = 0.0f; psih = psim; psim10 = 0.f; psih10 = psim10; psim2 = 0.f; psih2 = psim2;
    pq = psih; pq2 = psih2; pq10 = 0.f;
    zol = 0.f;
    rmol = zol / za;
  } else {
    regime = 1.f;
    psim = P.m_st(zolzz) - P.m_st(zol0);
    psih = P.h_st(zolzz) - P.h_st(zol0);
    psim10 = P.m_st(zol10) - P.m_st(zol0);
    psih10 = P.h_st(zol10) - P.h_st(zol0);
    psim2 = P.m_st(zol2) - P.m_st(zol0);
    psih2 = P.h_st(zol2) - P.h_st(zol0);
    pq = P.h_st(zol) - P.h_st(zl);
    pq2 = P.h_st(zl2) - P.h_st(zl);
    pq10 = P.h_st(zl10) - P.h_st(zl);
    rmol = zol / za;
  }
  // ---- 330 ----
  float dtg = thx - thgb;
  float psix = gz1oz0 - psim;
  float psix10 = gz10oz0 - psim10;
  float psit = gz1oz0 - psih;
  float psit2 = gz2oz0 - psih2;
  zl = ((xland - 1.5f) >= 0.f) ? znt : 0.01f;
  float psiq = wrfm::logf(karman * ust * za / xka + za / zl) - pq;
  float psiq2 = wrfm::logf(karman * ust * 2.f / xka + 2.f / zl) - pq2;
  float psiq10 = wrfm::logf(karman * ust * 10.f / xka + 10.f / zl) - pq10;
  float visc, restar, z0t, z0q;
  if ((xland - 1.5f) >= 0.f) {
    visc = (1.32f + 0.009f * (scr3 - 273.15f)) * 1.e-5f;
    restar = ust * znt / visc;
    z0t = (5.5e-5f) * (wrfm::powf(restar, -0.60f));
    z0t = fminf(z0t, 1.0e-4f);
    z0t = fmaxf(z0t, 2.0e-9f);
    z0q = z0t;
    psih3(P, zol, za, z0t, psih, psih10, psih2);
    psit = wrfm::logf((za + z0t) / z0t) - psih;
    psit2 = wrfm::logf((2.f + z0t) / z0t) - psih2;
    psih3(P, zol, za, z0q, psih, psih10, psih2);
    psiq = wrfm::logf((za + z0q) / z0q) - psih;
    psiq2 = wrfm::logf((2.f + z0q) / z0q) - psih2;
    psiq10 = wrfm::logf((10.f + z0q) / z0q) - psih10;
  }
  if (A.has_isftcflx) {
    if (A.isftcflx == 1 && (xland - 1.5f) >= 0.f) {
      z0q = 1.e-4f;
      psih3(P, zol, za, z0q, psih, psih10, psih2);
      psiq = wrfm::logf((za + z0q) / z0q) - psih;
      psit = psiq;
      psiq2 = wrfm::logf((2.f + z0q) / z0q) - psih2;
      psiq10 = wrfm::logf((10.f + z0q) / z0q) - psih10;
      psit2 = psiq2;
    }
    if (A.isftcflx == 2 && (xland - 1.5f) >= 0.f) {
      visc = (1.32f + 0.009f * (scr3 - 273.15f)) * 1.e-5f;
      restar = ust * znt / visc;
      float gz0ozt = 0.40f * (7.3f * sqrtf(sqrtf(restar)) * sqrtf(0.71f) - 5.f);
      z0t = znt / wrfm::expf(gz0ozt);
      psih3(P, zol, za, z0t, psih, psih10, psih2);
      psit = wrfm::logf((za + z0t) / z0t) - psih;
      psit2 = wrfm::logf((2.f + z0t) / z0t) - psih2;
      float gz0ozq = 0.40f * (7.3f * sqrtf(sqrtf(restar)) * sqrtf(0.60f) - 5.f);
      z0q = znt / wrfm::expf(gz0ozq);
      psih3(P, zol, za, z0q, psih, psih10, psih2);
      psiq = wrfm::logf((za + z0q) / z0q) - psih;
      psiq2 = wrfm::logf((2.f + z0q) / z0q) - psih2;
      psiq10 = wrfm::logf((10.f + z0q) / z0q) - psih10;
    }
  }
  cf = 0.f;  // kim_tofd = .false. (gpu_if)
  if (A.ck && A.cd && A.cka && A.cda) {
    A.ck[ij] = (karman / psix10) * (karman / psiq10);
    A.cka[ij] = (karman / psix) * (karman / psiq);
    A.cd[ij] = (karman / psix10) * (karman / psix10) + cf;
    A.cda[ij] = (karman / psix) * (karman / psix) + cf;
  }
  if (A.has_iz0tlnd) {
    if (A.iz0tlnd >= 1 && (xland - 1.5f) <= 0.f) {
      zl = znt;
      visc = (1.32f + 0.009f * (scr3 - 273.15f)) * 1.e-5f;
      restar = ust * zl / visc;
      float czil = 0.f;
      if (A.iz0tlnd == 1) czil = wrfm::powf(10.0f, (-0.40f * (zl / 0.07f)));
      else if (A.iz0tlnd == 2) czil = 0.1f;
      z0t = znt / wrfm::expf(czil * karman * sqrtf(restar));
      psih3(P, zol, za, z0t, psih, psih10, psih2);
      psiq = wrfm::logf((za + z0t) / z0t) - psih;
      psiq2 = wrfm::logf((2.f + z0t) / z0t) - psih2;
      psit = psiq;
      psit2 = psiq2;
    }
  }
  ust = 0.5f * ust + 0.5f * karman * wspd / psix;
  float wspdi = sqrtf(ux * ux + vx * vx);
  if (A.ustm) A.ustm[ij] = 0.5f * A.ustm[ij] + 0.5f * karman * wspdi / psix;
  float u10 = ux * psix10 / psix;
  float v10 = vx * psix10 / psix;
  float th2 = thgb + dtg * psit2 / psit;
  float q2 = qsfc + (qx - qsfc) * psiq2 / psiq;
  float t2 = th2 * wrfm::powf(psfcpa / A.p1000mb, A.rovcp);
  if ((xland - 1.5f) < 0.f) ust = fmaxf(ust, 0.001f);
  mol = karman * dtg / psit / prt;
  const float denomq = psiq, denomq2 = psiq2, denomt2 = psit2;
  float fm = psix, fh = psit;
  // ---- fluxes ----
  if (!(A.has_scm && A.scm_force_flux)) {
    qfx = 0.f;
    hfx = 0.f;
  }
  float lh = A.lh[ij];
  float chs = A.chs[ij], cqs2 = A.cqs2[ij], chs2 = A.chs2[ij];
  if (A.isfflx) {
    if ((xland - 1.5f) >= 0.f) {
      if (A.shalwater_z0) {
        znt = depth_dependent_z0(A.water_depth[ij], znt, ust);
      } else {
        znt = czo * ust * ust / g + 0.11f * 1.5e-5f / ust;
        znt = fminf(znt, 2.85e-3f);
      }
      if (A.has_isftcflx) {
        if (A.isftcflx != 0) {
          float zw = fminf(wrfm::powf(ust / 1.06f, (0.3f)), 1.0f);
          float zn1 = 0.011f * ust * ust / g + ozo;
          float zn2 = 10.f * wrfm::expf(-9.5f * wrfm::powf(ust, (-.3333f))) +
                      0.11f * 1.5e-5f / fmaxf(ust, 0.01f);
          znt = (1.0f - zw) * zn1 + zw * zn2;
          znt = fminf(znt, 2.85e-3f);
          znt = fmaxf(znt, 1.27e-7f);
        }
      }
    }
    flqc = rhox * A.mavail[ij] * ust * karman / denomq;
    float dtthx = fabsf(thx - thgb);
    if (dtthx > 1.e-5f) flhc = cpm * rhox * ust * mol / (thx - thgb);
    else flhc = 0.f;
    if (!(A.has_scm && A.scm_force_flux)) {
      qfx = flqc * (qsfc - qx);
      lh = A.xlv * qfx;
      if (xland - 1.5f > 0.f) hfx = flhc * (thgb - thx);
      else if (xland - 1.5f < 0.f) hfx = flhc * (thgb - thx);
    }
    chs = ust * karman / denomq;
    cqs2 = ust * karman / denomq2;
    chs2 = ust * karman / denomt2;
  }
  // write back
  A.lh[ij] = lh; A.u10[ij] = u10; A.v10[ij] = v10; A.th2[ij] = th2; A.t2[ij] = t2; A.q2[ij] = q2;
  A.regime[ij] = regime; A.hfx[ij] = hfx; A.qfx[ij] = qfx; A.qsfc[ij] = qsfc; A.mol[ij] = mol;
  A.rmol[ij] = rmol; A.gz1oz0[ij] = gz1oz0; A.wspd[ij] = wspd; A.br[ij] = br; A.psim[ij] = psim;
  A.psih[ij] = psih; A.fm[ij] = fm; A.fh[ij] = fh; A.znt[ij] = znt; A.zol[ij] = zol; A.ust[ij] = ust;
  A.cpm[ij] = cpm; A.chs2[ij] = chs2; A.cqs2[ij] = cqs2; A.chs[ij] = chs; A.flhc[ij] = flhc;
  A.flqc[ij] = flqc; A.qgh[ij] = qgh;
}
}  // namespace sfcl

void sfclayrev_hip(const float *u3d, const float *v3d, const float *t3d, const float *qv3d,
                   const float *p3d, const float *dz8w, const float *cp, const float *g,
                   const float *rovcp, const float *r, const float *xlv, const float *psfc,
                   float *chs, float *chs2, float *cqs2, float *cpm, float *znt, float *ust,
                   const float *pblh, const float *mavail, float *zol, float *mol, float *regime,
                   float *psim, float *psih, float *fm, float *fh, const float *xland, float *hfx,
                   float *qfx, float *lh, const float *tsk, float *flhc, float *flqc, float *qgh,
                   float *qsfc, float *rmol, float *u10, float *v10, float *th2, float *t2,
                   float *q2, float *gz1oz0, float *wspd, float *br, const int *isfflx,
                   const float *dx, const float *svp1, const float *svp2, const float *svp3,
                   const float *svpt0, const float *ep1, const float *ep2, const float *karman,
                   const float *p1000mb, const float *lakemask, const int *kim_tofd,
                   const float *tofd_factor, const float *var2d, float *ustm, float *ck,
                   float *cka, float *cd, float *cda, const int *isftcflx, const int *iz0tlnd,
                   const int *shalwater_z0, const float *water_depth, const int *scm_force_flux,
                   int *errmsg, int *errflg, const wrf_dims *dp) {
  const wrf_dims d = *dp;
  *errflg = 0;
  if (d.ite < d.its || d.jte < d.jts) return;
  sfcl::SfclArgs A;
  A.u3d = DEV(const float, u3d); A.v3d = DEV(const float, v3d); A.t3d = DEV(const float, t3d);
  A.qv3d = DEV(const float, qv3d); A.p3d = DEV(const float, p3d); A.dz8w = DEV(const float, dz8w);
  A.psfc = DEV(const float, psfc); A.pblh = DEV(const float, pblh);
  A.mavail = DEV(const float, mavail); A.xland = DEV(const float, xland);
  A.tsk = DEV(const float, tsk); A.dx = DEV(const float, dx);
  A.lakemask = DEV(const float, lakemask); A.water_depth = DEV(const float, water_depth);
  A.chs = DEV(float, chs); A.chs2 = DEV(float, chs2); A.cqs2 = DEV(float, cqs2);
  A.cpm = DEV(float, cpm); A.znt = DEV(float, znt); A.ust = DEV(float, ust);
  A.zol = DEV(float, zol); A.mol = DEV(float, mol); A.regime = DEV(float, regime);
  A.psim = DEV(float, psim); A.psih = DEV(float, psih); A.fm = DEV(float, fm); A.fh = DEV(float, fh);
  A.hfx = DEV(float, hfx); A.qfx = DEV(float, qfx); A.lh = DEV(float, lh);
  A.flhc = DEV(float, flhc); A.flqc = DEV(float, flqc); A.qgh = DEV(float, qgh);
  A.qsfc = DEV(float, qsfc); A.rmol = DEV(float, rmol); A.u10 = DEV(float, u10);
  A.v10 = DEV(float, v10); A.th2 = DEV(float, th2); A.t2 = DEV(float, t2); A.q2 = DEV(float, q2);
  A.gz1oz0 = DEV(float, gz1oz0); A.wspd = DEV(float, wspd); A.br = DEV(float, br);
  // optional outputs: absent arguments arrive as NULL (DEV(NULL) == NULL)
  A.ustm = ustm ? DEV(float, ustm) : nullptr;
  bool all_c = ck && cka && cd && cda;
  A.ck = all_c ? DEV(float, ck) : nullptr; A.cka = all_c ? DEV(float, cka) : nullptr;
  A.cd = all_c ? DEV(float, cd) : nullptr; A.cda = all_c ? DEV(float, cda) : nullptr;
  A.cp = *cp; A.g = *g; A.rovcp = *rovcp; A.r = *r; A.xlv = *xlv; A.svp1 = *svp1; A.svp2 = *svp2;
  A.svp3 = *svp3; A.svpt0 = *svpt0; A.ep1 = *ep1; A.ep2 = *ep2; A.karman = *karman;
  A.p1000mb = *p1000mb;
  A.isfflx = (*isfflx == 1);
  A.shalwater_z0 = (*shalwater_z0 == 1);
  // the WRF-level routine converts scm_force_flux unconditionally (it is always passed)
  A.has_scm = 1;
  A.scm_force_flux = scm_force_flux ? (*scm_force_flux == 1) : 0;
  A.has_isftcflx = isftcflx != nullptr; A.isftcflx = isftcflx ? *isftcflx : 0;
  A.has_iz0tlnd = iz0tlnd != nullptr; A.iz0tlnd = iz0tlnd ? *iz0tlnd : 0;
  A.P.t = sfcl::tables();
  hipLaunchKernelGGL(sfcl::k_sfclayrev, wrf_grid2d(d.its, d.ite, d.jts, d.jte), wrf_block2d(), 0,
                     wrf_gpu_stream(), A, d);
  WRF_KERNEL_POST();
}

// ======================================================================================
// slab: 5-layer thermal diffusion land surface (SLAB + SLAB1D). One thread per point.
// The Fortran's row-wise XLDCOL shortcut (skip the land code if the whole row is water)
// does not change results: water points skip the land code individually as well.
// ======================================================================================
struct SlabArgs {
  const float *t3d, *qv3d, *p3d, *psfc, *xland, *tmn, *gsw, *glw, *thc, *snowc, *emiss, *mavail,
      *zs, *dzs;
  float *flhc, *flqc, *hfx, *qfx, *lh, *tsk, *qsfc, *chklowq, *capg, *tslb;
  float deltsm, rovcp, xlv, svp1, svp2, svp3, svpt0, ep2, eomeg, stbolt, p1000mb;
  int ifsnow, nsl, radswtch, nsoil;
  float rnsoil;
};

__global__ void k_slab(SlabArgs A, wrf_dims d) {
  int i = d.its + blockIdx.x * blockDim.x + threadIdx.x;
  int j = d.jts + blockIdx.y * blockDim.y + threadIdx.y;
  if (i > d.ite || j > d.jte) return;
  const float DIFSL = 5.e-7f;
  const long ij = Idx2(d)(i, j);
  const long ik1 = Idx3(d)(i, 1, j);
  const int ni = d.ime - d.ims + 1;
  // TSLB(ims:ime, 1:nsl, jms:jme)
  auto TS = [&](int l) -> float & {
    return A.tslb[(long)(i - d.ims) + (long)(l - 1) * ni + (long)(j - d.jms) * ni * A.nsl];
  };
  const float psfcpa = A.psfc[ij];
  const float psfc = psfcpa / 1000.f;
  const float pl = A.p3d[ik1] / 1000.f;
  const float scr3 = A.t3d[ik1];
  const float thcon = wrfm::powf(A.p1000mb * 0.001f / pl, A.rovcp);
  const float thx = scr3 * thcon;
  const float qx = A.qv3d[ik1];
  float capg = 3.298E6f * A.thc[ij];
  if (A.nsl > 1) capg = 5.9114E7f * A.thc[ij];
  A.capg[ij] = capg;
  const float xland = A.xland[ij];
  const bool land = !((xland - 1.5f) >= 0.f);  // XLD1 = 1
  float hfx = A.hfx[ij], qfx = A.qfx[ij], lh = A.lh[ij], tsk = A.tsk[ij];
  const float flhc = A.flhc[ij], flqc = A.flqc[ij];
  if (land) {
    const float tg0 = tsk;
    float t2 = tg0 * tg0;
    float upflux = (float)A.radswtch * A.stbolt * (t2 * t2);
    float xinet = A.emiss[ij] * (A.glw[ij] - upflux);
    float rnet = A.gsw[ij] + xinet;
    float hm = 1.18f * A.eomeg * (tg0 - A.tmn[ij]);
    float esg = A.svp1 * wrfm::expf(A.svp2 * (tg0 - A.svpt0) / (tg0 - A.svp3));
    float qsg = A.ep2 * esg / (psfc - esg);
    float thg = tsk * wrfm::powf(100.f / psfc, A.rovcp);
    hfx = flhc * (thg - thx);
    qfx = flqc * (qsg - qx);
    lh = qfx * A.xlv;
    float qs = hfx + qfx * A.xlv;
    float dthgdt;
    if (A.nsl == 1) dthgdt = (rnet - qs) / capg - hm;
    else dthgdt = 0.f;
    if (A.nsl > 1) {
      const float rnsoil = A.rnsoil;
      float flux_l = 0.f;  // FLUX(I,L) of the current L
      for (int itsoil = 1; itsoil <= A.nsoil; ++itsoil) {
        for (int l = 1; l <= A.nsl - 1; ++l) {
          if (l == 1 && itsoil > 1) {
            float ps1 = wrfm::powf(psfcpa / A.p1000mb, A.rovcp);
            float ps = psfc;
            float t1 = TS(1);
            float thg2 = t1 / ps1;
            float esg2 = A.svp1 * wrfm::expf(A.svp2 * (t1 - A.svpt0) / (t1 - A.svp3));
            float qsg2 = A.ep2 * esg2 / (ps - esg2);
            float hfxt = flhc * (thg2 - thx);
            float qfxt = flqc * (qsg2 - qx);
            qs = hfxt + qfxt * A.xlv;
            hfx = hfx + hfxt;
            qfx = qfx + qfxt;
          }
          if (l == 1) flux_l = rnet - qs;  // FLUX(I,1)
          float flux_lp1 = -DIFSL * capg * (TS(l + 1) - TS(l)) / (A.zs[l] - A.zs[l - 1]);
          float dtsdt = -(flux_lp1 - flux_l) / (A.dzs[l - 1] * capg);
          TS(l) = TS(l) + dtsdt * A.deltsm * rnsoil;
          if (A.ifsnow == 1 && l == 1) {
            if (A.snowc[ij] > 0.f && TS(1) > 273.16f) TS(1) = 273.16f;
          }
          if (l == 1) dthgdt = dthgdt + rnsoil * dtsdt;
          if (itsoil == A.nsoil && l == 1) {
            hfx = hfx * rnsoil;
            qfx = qfx * rnsoil;
            lh = qfx * A.xlv;
          }
          flux_l = flux_lp1;
        }
      }
    }
    tsk = tg0 + A.deltsm * dthgdt;
    if (A.ifsnow != 0) {
      if (A.snowc[ij] > 0.f && tsk > 273.16f) tsk = 273.16f;
    }
  }
  A.hfx[ij] = hfx; A.qfx[ij] = qfx; A.lh[ij] = lh; A.tsk[ij] = tsk;
  if (flqc != 0.f) A.qsfc[ij] = qx + qfx / flqc;
  else A.qsfc[ij] = qx;
  A.chklowq[ij] = A.mavail[ij];
}

void slab_hip(const float *t3d, const float *qv3d, const float *p3d, float *flhc, float *flqc,
              const float *psfc, const float *xland, const float *tmn, float *hfx, float *qfx,
              float *lh, float *tsk, float *qsfc, float *chklowq, const float *gsw,
              const float *glw, float *capg, const float *thc, const float *snowc,
              const float *emiss, const float *mavail, const float *deltsm, const float *rovcp,
              const float *xlv, const float *dtmin, const int *ifsnow, const float *svp1,
              const float *svp2, const float *svp3, const float *svpt0, const float *ep2,
              const float *karman, const float *eomeg, const float *stbolt, float *tslb,
              const float *zs, const float *dzs, const int *num_soil_layers,
              const int *radiation, const float *p1000mb, const wrf_dims *dp) {
  const wrf_dims d = *dp;
  if (d.ite < d.its || d.jte < d.jts) return;
  const float DIFSL = 5.e-7f, SOILFAC = 1.25f;
  SlabArgs A;
  A.t3d = DEV(const float, t3d); A.qv3d = DEV(const float, qv3d); A.p3d = DEV(const float, p3d);
  A.psfc = DEV(const float, psfc); A.xland = DEV(const float, xland); A.tmn = DEV(const float, tmn);
  A.gsw = DEV(const float, gsw); A.glw = DEV(const float, glw); A.thc = DEV(const float, thc);
  A.snowc = DEV(const float, snowc); A.emiss = DEV(const float, emiss);
  A.mavail = DEV(const float, mavail); A.zs = DEV(const float, zs); A.dzs = DEV(const float, dzs);
  A.flhc = DEV(float, flhc); A.flqc = DEV(float, flqc); A.hfx = DEV(float, hfx);
  A.qfx = DEV(float, qfx); A.lh = DEV(float, lh); A.tsk = DEV(float, tsk); A.qsfc = DEV(float, qsfc);
  A.chklowq = DEV(float, chklowq); A.capg = DEV(float, capg); A.tslb = DEV(float, tslb);
  A.deltsm = *deltsm; A.rovcp = *rovcp; A.xlv = *xlv; A.svp1 = *svp1; A.svp2 = *svp2;
  A.svp3 = *svp3; A.svpt0 = *svpt0; A.ep2 = *ep2; A.eomeg = *eomeg; A.stbolt = *stbolt;
  A.p1000mb = *p1000mb; A.ifsnow = *ifsnow; A.nsl = *num_soil_layers;
  A.radswtch = *radiation ? 1 : 0;
  A.nsoil = 1;
  A.rnsoil = 1.f;
  if (A.nsl > 1) {  // host copy of dzs (an input; the host value is current)
    A.nsoil = 1 + (int)(SOILFAC * 4.f * DIFSL / dzs[0] * A.deltsm / dzs[0]);
    A.rnsoil = 1.f / (float)A.nsoil;
  }
  hipLaunchKernelGGL(k_slab, wrf_grid2d(d.its, d.ite, d.jts, d.jte), wrf_block2d(), 0,
                     wrf_gpu_stream(), A, d);
  WRF_KERNEL_POST();
}

// ======================================================================================
// ysu: YSU PBL (WRF-level ysu + physics_mmm bl_ysu_run, NEED_B4B_DURING_CCPP_TESTING=1 in
// both files: ttnp = theta-tend*pi, then rthblten = ttnp/pi). One thread per column.
// GPU path only for flag_bep = .false. and ysu_topdown_pblmix /= 1 (gpu_if): all BEP terms are then exact identities
// (a_*=0, b_*=0, sfk=vlk=1, bepswitch=0) and are omitted. nmix = 0.
// Column work arrays: one scratch buffer (slot 48) holding NYA (i,k,j)-layout arrays.
// physics_mmm uses kts = kms = 1 internally; the WRF memory layout has kms = 1 as well.
// ======================================================================================
namespace ysu {
enum { THX, THVX, THLIX, ZQ, ZA, DZA, DEL, XKZH, XKZM, XKZQ, XKZHL, XKZML, ZFACENT, ENTFAC,
       F1, F2, R1, R2, AL, AD, AD1, CU, AU, AUL, TKE, NYA };

struct Args {
  const float *u3d, *v3d, *t3d, *qv3d, *qc3d, *qi3d, *p3d, *p3di, *pi3d, *dz8w, *psfc, *znt, *ust,
      *psim, *psih, *xland, *hfx, *qfx, *wspd, *br, *uoce, *voce, *rthraten, *ctopo, *ctopo2;
  float *rublten, *rvblten, *rthblten, *rqvblten, *rqcblten, *rqiblten, *hpbl, *exch_h, *exch_m,
      *wstar, *delta, *u10, *v10;
  int *kpbl2d;
  float *work;
  long n3;
  float cp, g, rd, xlv, rv, ep1, ep2, karman, dt, rovcp;
  int f_qc, f_qi, topdown, kte;
};

// tridin_ysu: cl(k) of the Fortran (dims kts+1:kte+1) is al(k-1) here
template <class C>
__device__ inline void tridin(C &c, int alA, int cmA, int cuA, int rA, int fA, int n) {
  float fk = 1.f / c(cmA, 1);
  c(AUL, 1) = fk * c(cuA, 1);
  c(fA, 1) = fk * c(rA, 1);
  for (int k = 2; k <= n - 1; ++k) {
    fk = 1.f / (c(cmA, k) - c(alA, k - 1) * c(AUL, k - 1));
    c(AUL, k) = fk * c(cuA, k);
    c(fA, k) = fk * (c(rA, k) - c(alA, k - 1) * c(fA, k - 1));
  }
  fk = 1.f / (c(cmA, n) - c(alA, n - 1) * c(AUL, n - 1));
  c(fA, n) = fk * (c(rA, n) - c(alA, n - 1) * c(fA, n - 1));
  for (int k = n - 1; k >= 1; --k) c(fA, k) = c(fA, k) - c(AUL, k) * c(fA, k + 1);
}

__device__ inline float get_pblh(int kte, const float *thv, const float *qke, const float *zw,
                                 long st, float landsea, int ib) {
  // arrays indexed via (k-1)*st + ib ; zw has kte+1 levels; dz(k) = zw(k+1)-zw(k)
#define THV(k) thv[(long)((k)-1) * st + ib]
#define QKE(k) qke[(long)((k)-1) * st + ib]
#define ZW(k) zw[(long)((k)-1) * st + ib]
#define DZ(k) (ZW((k) + 1) - ZW(k))
  const float sbl_lim = 200.f, sbl_damp = 400.f;
  int k = 2, kthv = 1, ktke = 1;
  float maxqke = 0.f, minthv = 9.e9f;
  while (ZW(k) <= 500.f) {
    float qtke = fmaxf(QKE(k), 0.f);
    if (maxqke < qtke) { maxqke = qtke; ktke = k; }
    if (minthv > THV(k)) { minthv = THV(k); kthv = k; }
    k = k + 1;
  }
  float tkeeps = maxqke / 40.f;
  tkeeps = fmaxf(tkeeps, 0.025f);
  tkeeps = fminf(tkeeps, 0.25f);
  float delt_thv = ((landsea - 1.5f) >= 0.f) ? 0.75f : 1.5f;
  float zi = 0.f;
  k = kthv + 1;
  while (zi == 0.f) {
    if (THV(k) >= (minthv + delt_thv))
      zi = ZW(k) - DZ(k - 1) * fminf((THV(k) - (minthv + delt_thv)) / fmaxf(THV(k) - THV(k - 1), 1e-6f), 1.0f);
    k = k + 1;
    if (k == kte - 1) zi = ZW(2);
  }
  float pblh_tke = 0.f;
  k = ktke + 1;
  while (pblh_tke == 0.f) {
    float qtke = fmaxf(QKE(k) / 2.f, 0.f);
    float qtkem1 = fmaxf(QKE(k - 1) / 2.f, 0.f);
    if (qtke <= tkeeps) {
      pblh_tke = ZW(k) - DZ(k - 1) * fminf((tkeeps - qtke) / fmaxf(qtkem1 - qtke, 1e-6f), 1.0f);
      pblh_tke = fmaxf(pblh_tke, ZW(2));
    }
    k = k + 1;
    if (k == kte - 1) pblh_tke = ZW(2);
  }
  float wt = .5f * (float)::tanh((double)((zi - sbl_lim) / sbl_damp)) + .5f;
  return pblh_tke * (1.f - wt) + zi * wt;
#undef THV
#undef QKE
#undef ZW
#undef DZ
}

__global__ void k_ysu(Args A, wrf_dims d) {
  int i = d.its + blockIdx.x * blockDim.x + threadIdx.x;
  int j = d.jts + blockIdx.y * blockDim.y + threadIdx.y;
  if (i > d.ite || j > d.jte) return;
  // ---- constants (bl_ysu_run) ----
  const float xkzminm = 0.1f, xkzminh = 0.01f, xkzmax = 1000.f, rimin = -100.f;
  const float rlam = 30.f, prmin = 0.25f, prmax = 4.f, brcr_ub = 0.0f, brcr_sb = 0.25f, cori = 1.e-4f;
  const float afac = 6.8f, bfac = 6.8f, phifac = 8.f, sfcfrac = 0.1f;
  const float d1 = 0.02f, d2 = 0.05f, d3 = 0.001f, h1 = 0.33333335f, h2 = 0.6666667f;
  const float zfmin = 1.e-8f, aphi5 = 5.f, aphi16 = 16.f, tmin = 1.e-2f, gamcrt = 3.f, gamcrq = 2.e-3f;
  const float rcl = 1.0f;
  Idx3 x3(d);
  Idx2 x2(d);
  const long ij = x2(i, j);
  const long st = (long)x3.ni;   // k stride
  const long ib = x3(i, 1, j);   // (i,1,j)
  float *W = A.work;
  const long n3 = A.n3;
  auto c = [&](int a, int k) -> float & { return W[(long)a * n3 + ib + (long)(k - 1) * st]; };
#define IN(arr, k) A.arr[ib + (long)((k)-1) * st]
  const int kte = A.kte, klpbl = kte;
  const float cp = A.cp, g = A.g, rd = A.rd, xlv = A.xlv, ep1 = A.ep1, karman = A.karman;
  const float cont = cp / g, conq = xlv / g, conw = 1.f / g;
  (void)conq;
  const float conwrc = conw * sqrtf(rcl);
  (void)conwrc;
  const float conpr = bfac * karman * sfcfrac;
  auto qcxl = [&](int k) { return A.f_qc ? IN(qc3d, k) : 0.f; };
  auto qixl = [&](int k) { return A.f_qi ? IN(qi3d, k) : 0.f; };
  for (int k = 1; k <= kte; ++k) {
    float tx = IN(t3d, k), pi = IN(pi3d, k);
    c(THX, k) = tx / pi;
    c(THLIX, k) = (tx - xlv * qcxl(k) / cp - 2.834E6f * qixl(k) / cp) / pi;
  }
  for (int k = 1; k <= kte; ++k) {
    float tvcon = (1.f + ep1 * IN(qv3d, k));
    c(THVX, k) = c(THX, k) * tvcon;
  }
  const float uoxl = A.uoce ? A.uoce[ij] : 0.f, voxl = A.voce ? A.voce[ij] : 0.f;
  float rhox, govrth;
  {
    float tvcon = (1.f + ep1 * IN(qv3d, 1));
    rhox = A.psfc[ij] / (rd * IN(t3d, 1) * tvcon);
    govrth = g / c(THX, 1);
  }
  c(ZQ, 1) = 0.f;
  for (int k = 1; k <= kte; ++k) c(ZQ, k + 1) = IN(dz8w, k) + c(ZQ, k);
  auto rhox2 = [&](int k) {
    float tvcon = (1.f + ep1 * IN(qv3d, k));
    return IN(p3d, k) / (rd * IN(t3d, k) * tvcon);
  };
  for (int k = 1; k <= kte; ++k) {
    c(ZA, k) = 0.5f * (c(ZQ, k) + c(ZQ, k + 1));
    c(DEL, k) = IN(p3di, k) - IN(p3di, k + 1);
  }
  c(DZA, 1) = c(ZA, 1);
  for (int k = 2; k <= kte; ++k) c(DZA, k) = c(ZA, k) - c(ZA, k - 1);
  for (int k = 1; k <= kte; ++k) {
    IN(exch_h, k) = 0.f;
    IN(exch_m, k) = 0.f;
    c(XKZH, k) = 0.f; c(XKZHL, k) = 0.f; c(XKZM, k) = 0.f; c(XKZML, k) = 0.f; c(XKZQ, k) = 0.f;
  }
  const float u1 = IN(u3d, 1), v1 = IN(v3d, 1);
  const float wspd1 = sqrtf((u1 - uoxl) * (u1 - uoxl) + (v1 - voxl) * (v1 - voxl)) + 1.e-9f;
  const float dtstep = A.dt, dt2 = 2.f * dtstep, rdt = 1.f / dt2;
  float bfxpbl = 0.f, hfxpbl = 0.f, qfxpbl = 0.f, ufxpbl = 0.f, vfxpbl = 0.f, hgamu = 0.f,
        hgamv = 0.f, delta = 0.f, wstar3_2 = 0.f;
  float hgamt = 0.f, hgamq = 0.f, wscale = 0.f, we = 0.f;
  int kpbl = 1;
  float hpbl = c(ZQ, 1);
  const float zl1 = c(ZA, 1);
  float thermal = c(THVX, 1), thermalli = c(THLIX, 1);
  bool pblflg = true, sfcflg = true;
  const float hfx = A.hfx[ij], qfx = A.qfx[ij], br = A.br[ij], ust = A.ust[ij];
  const float thx1 = c(THX, 1), thvx1 = c(THVX, 1);
  const float sflux = hfx / rhox / cp + qfx / rhox * ep1 * thx1;
  if (br > 0.0f) sfcflg = false;
  bool stable = false;
  float brup = br, brdn = 0.f, brcr = brcr_ub;
  auto spdk2 = [&](int k) {
    float u = IN(u3d, k), v = IN(v3d, k);
    return fmaxf(u * u + v * v, 1.f);
  };
  auto brup_k = [&](int k) { return (c(THVX, k) - thermal) * (g * c(ZA, k) / thvx1) / spdk2(k); };
  auto hpbl_from_kpbl = [&]() {
    int k = kpbl;
    float brint;
    if (brdn >= brcr) brint = 0.f;
    else if (brup <= brcr) brint = 1.f;
    else brint = (brcr - brdn) / (brup - brdn);
    hpbl = c(ZA, k - 1) + brint * (c(ZA, k) - c(ZA, k - 1));
    if (hpbl < c(ZQ, 2)) kpbl = 1;
    if (kpbl <= 1) pblflg = false;
  };
  for (int k = 2; k <= klpbl; ++k)
    if (!stable) { brdn = brup; brup = brup_k(k); kpbl = k; stable = brup > brcr; }
  hpbl_from_kpbl();
  float zol1, phim, phih, wstar, wstar3;
  {
    float fm = A.psim[ij], fh = A.psih[ij];
    zol1 = fmaxf(br * fm * fm / fh, rimin);
    if (sfcflg) zol1 = fminf(zol1, -zfmin);
    else zol1 = fmaxf(zol1, zfmin);
    float hol1 = zol1 * hpbl / zl1 * sfcfrac;
    if (sfcflg) {
      phim = wrfm::powf(1.f - aphi16 * hol1, -1.f / 4.f);
      phih = wrfm::powf(1.f - aphi16 * hol1, -1.f / 2.f);
      float bfx0 = fmaxf(sflux, 0.f);
      wstar3 = (govrth * bfx0 * hpbl);
      wstar = wrfm::powf(wstar3, h1);
    } else {
      phim = (1.f + aphi5 * hol1);
      phih = phim;
      wstar = 0.f;
      wstar3 = 0.f;
    }
  }
  const float ust3 = wrfm::powf(ust, 3.f);
  wscale = wrfm::powf(ust3 + phifac * karman * wstar3 * 0.5f, h1);
  wscale = fminf(wscale, ust * aphi16);
  wscale = fmaxf(wscale, ust / aphi5);
  const float wspd = A.wspd[ij];
  if (sfcflg && sflux > 0.0f) {
    float gamfac = bfac / rhox / wscale;
    hgamt = fminf(gamfac * hfx / cp, gamcrt);
    hgamq = fminf(gamfac * qfx, gamcrq);
    float vpert = (hgamt + ep1 * thx1 * hgamq) / bfac * afac;
    thermal = thermal + fmaxf(vpert, 0.f) * fminf(zl1 / (sfcfrac * hpbl), 1.0f);
    thermalli = thermalli + fmaxf(vpert, 0.f) * fminf(zl1 / (sfcfrac * hpbl), 1.0f);
    hgamt = fmaxf(hgamt, 0.0f);
    hgamq = fmaxf(hgamq, 0.0f);
    float brint = -15.9f * ust * ust / wspd * wstar3 / (wrfm::powf(wscale, 4.f));
    hgamu = brint * u1;
    hgamv = brint * v1;
  } else {
    pblflg = false;
  }
  if (pblflg) { kpbl = 1; hpbl = c(ZQ, 1); }
  if (pblflg) { stable = false; brup = br; brcr = brcr_ub; }
  for (int k = 2; k <= klpbl; ++k)
    if (!stable && pblflg) { brdn = brup; brup = brup_k(k); kpbl = k; stable = brup > brcr; }
  if (A.topdown) {
    int kpblold = kpbl;
    bool definebrup = false;
    for (int k = kpblold; k <= kte - 1; ++k) {
      float bruptmp = (c(THLIX, k) - thermalli) * (g * c(ZA, k) / c(THLIX, 1)) / spdk2(k);
      stable = bruptmp >= brcr;
      if (definebrup) { kpbl = k; brup = bruptmp; definebrup = false; }
      if (!stable) { brdn = bruptmp; definebrup = true; pblflg = true; }
    }
  }
  if (pblflg) hpbl_from_kpbl();
  if ((!sfcflg) && hpbl < c(ZQ, 2)) { brup = br; stable = false; }
  else stable = true;
  const float xland = A.xland[ij];
  float brcr_sbro = 0.f;
  if ((!stable) && ((xland - 1.5f) >= 0.f)) {
    float wspd10 = A.u10[ij] * A.u10[ij] + A.v10[ij] * A.v10[ij];
    wspd10 = sqrtf(wspd10);
    float ross = wspd10 / (cori * A.znt[ij]);
    brcr_sbro = fminf(0.16f * wrfm::powf(1.e-7f * ross, -0.18f), .3f);
  }
  if (!stable) brcr = ((xland - 1.5f) >= 0.f) ? brcr_sbro : brcr_sb;
  for (int k = 2; k <= klpbl; ++k)
    if (!stable) { brdn = brup; brup = brup_k(k); kpbl = k; stable = brup > brcr; }
  if ((!sfcflg) && hpbl < c(ZQ, 2)) hpbl_from_kpbl();
  // ---- entrainment ----
  bool cloudflg = false;
  float wm2 = 0.f, prpbl = 0.f;
  if (pblflg) {
    int k = kpbl - 1;
    float wm3 = wstar3 + 5.f * ust3;
    wm2 = wrfm::powf(wm3, h2);
    bfxpbl = -0.15f * thvx1 / g * wm3 / hpbl;
    float dthvx = fmaxf(c(THVX, k + 1) - c(THVX, k), tmin);
    we = fmaxf(bfxpbl / dthvx, -sqrtf(wm2));
    // cloud-top entrainment (ysu_topdown_pblmix=1), bl_ysu.F90 lines 840-899
    if (A.topdown && (qcxl(k) + qixl(k)) > 0.01e-3f && kpbl >= 2) {
      cloudflg = true;
      const float p1 = IN(p3di, k + 1), qt = IN(qv3d, k) + qcxl(k);
      float templ = c(THLIX, k) * wrfm::powf(p1 / 100000.f, A.rovcp);
      float rvls = 100.f * 6.112f * wrfm::expf(17.67f * (templ - 273.16f) / (templ - 29.65f)) * (A.ep2 / p1);
      float temps = templ + (qt - rvls) / (cp / xlv + A.ep2 * xlv * rvls / (rd * (templ * templ)));
      rvls = 100.f * 6.112f * wrfm::expf(17.67f * (temps - 273.15f) / (temps - 29.65f)) * (A.ep2 / p1);
      float rcldb = fmaxf(qt - rvls, 0.f);
      float dthv2 = (c(THLIX, k + 2) + c(THX, k + 2) * ep1 * (IN(qv3d, k + 2) + qcxl(k + 2))) -
                    (c(THLIX, k) + c(THX, k) * ep1 * qt);
      dthv2 = fmaxf(dthv2, 0.1f);
      float tmp1 = xlv / cp * rcldb / (IN(pi3d, k) * dthv2);
      float ent_eff = fminf(0.2f * 8.f * tmp1, 0.4f);
      float radsum = 0.f;
      for (int kk = 1; kk <= kpbl - 1; ++kk) {
        float radflux = A.rthraten[ib + (long)(kk - 1) * st] * IN(pi3d, kk);
        radflux = radflux * cp / g * (IN(p3di, kk) - IN(p3di, kk + 1));
        if (radflux < 0.0f) radsum = fabsf(radflux) + radsum;
      }
      radsum = fmaxf(radsum, 0.0f);
      // recompute entrainment from surface thermals
      float bfx0 = fmaxf(sflux, 0.0f);
      wm3 = (govrth * bfx0 * hpbl) + 5.f * ust3;
      wm2 = wrfm::powf(wm3, h2);
      bfxpbl = -0.15f * thvx1 / g * wm3 / hpbl;
      dthvx = fmaxf(c(THVX, k + 1) - c(THVX, k), tmin);
      we = fmaxf(bfxpbl / dthvx, -sqrtf(wm2));
      // entrainment from PBL-top thermals
      bfx0 = fmaxf(radsum / rhox2(k) / cp, 0.f);
      wm3 = (g / c(THVX, k) * bfx0 * hpbl);
      wm2 = wm2 + wrfm::powf(wm3, h2);
      bfxpbl = -ent_eff * bfx0;
      dthvx = fmaxf(c(THVX, k + 1) - c(THVX, k), 0.1f);
      we = we + fmaxf(bfxpbl / dthvx, -sqrtf(wrfm::powf(wm3, h2)));
      // wstar3_2 and recomputed velocity scale / gammas
      wstar3_2 = (g / c(THVX, k) * bfx0 * hpbl);
      wscale = wrfm::powf(ust3 + phifac * karman * (wstar3 + wstar3_2) * 0.5f, h1);
      wscale = fminf(wscale, ust * aphi16);
      wscale = fmaxf(wscale, ust / aphi5);
      float gamfac = bfac / rhox / wscale;
      hgamt = fminf(gamfac * hfx / cp, gamcrt);
      hgamq = fminf(gamfac * qfx, gamcrq);
      gamfac = bfac / rhox2(k) / wscale;
      float hgamt2 = fminf(gamfac * radsum / cp, gamcrt);
      hgamt = fmaxf(hgamt, 0.0f) + fmaxf(hgamt2, 0.0f);
      float brint = -15.9f * ust * ust / wspd * (wstar3 + wstar3_2) / (wrfm::powf(wscale, 4.f));
      hgamu = brint * u1;
      hgamv = brint * v1;
    }
    prpbl = 1.0f;
    float dthx = fmaxf(c(THX, k + 1) - c(THX, k), tmin);
    float dqx = fminf(IN(qv3d, k + 1) - IN(qv3d, k), 0.0f);
    hfxpbl = we * dthx;
    qfxpbl = we * dqx;
    float dux = IN(u3d, k + 1) - IN(u3d, k);
    float dvx = IN(v3d, k + 1) - IN(v3d, k);
    if (dux > tmin) ufxpbl = fmaxf(prpbl * we * dux, -ust * ust);
    else if (dux < -tmin) ufxpbl = fminf(prpbl * we * dux, ust * ust);
    else ufxpbl = 0.0f;
    if (dvx > tmin) vfxpbl = fmaxf(prpbl * we * dvx, -ust * ust);
    else if (dvx < -tmin) vfxpbl = fminf(prpbl * we * dvx, ust * ust);
    else vfxpbl = 0.0f;
    float delb = govrth * d3 * hpbl;
    delta = fminf(d1 * hpbl + d2 * wm2 / delb, 100.f);
  }
  for (int k = 1; k <= klpbl; ++k) {
    if (pblflg && k >= kpbl) {
      float e = (c(ZQ, k + 1) - hpbl) / delta;
      c(ENTFAC, k) = e * e;
    } else {
      c(ENTFAC, k) = 1.e30f;
    }
  }
  for (int k = 1; k <= klpbl; ++k) {
    if (k < kpbl) {
      float zq1 = c(ZQ, k + 1);
      float zfac = fminf(fmaxf((1.f - (zq1 - zl1) / (hpbl - zl1)), zfmin), 1.f);
      c(ZFACENT, k) = wrfm::powf(1.f - zfac, 3.f);
      float wscalek = wrfm::powf(ust3 + phifac * karman * wstar3 * (1.f - zfac), h1);
      float wscalek2 = wrfm::powf(phifac * karman * wstar3_2 * (zfac), h1);
      float prfac, prfac2, prnumfac;
      if (sfcflg) {
        prfac = conpr;
        prfac2 = 15.9f * (wstar3 + wstar3_2) / ust3 / (1.f + 4.f * karman * (wstar3 + wstar3_2) / ust3);
        float mx = fmaxf(zq1 - sfcfrac * hpbl, 0.f);
        prnumfac = -3.f * (mx * mx) / (hpbl * hpbl);
      } else {
        prfac = 0.f;
        prfac2 = 0.f;
        prnumfac = 0.f;
        float phim8z = 1.f + aphi5 * zol1 * zq1 / zl1;
        wscalek = ust / phim8z;
        wscalek = fmaxf(wscalek, 0.001f);
      }
      float prnum0 = (phih / phim + prfac);
      prnum0 = fmaxf(fminf(prnum0, prmax), prmin);
      float omz = (1.f - zfac);
      float xkzm = wscalek * karman * zq1 * (zfac * zfac) + wscalek2 * karman * (hpbl - zq1) * (omz * omz);
      if (k == kpbl - 1 && cloudflg && we < 0.0f) xkzm = 0.0f;
      float prnum = 1.f + (prnum0 - 1.f) * wrfm::expf(prnumfac);
      float xkzq = xkzm / prnum;  // * zfac**(pfac_q-pfac) == * 1 (gfortran folds x**0.)
      prnum0 = prnum0 / (1.f + prfac2 * karman * sfcfrac);
      prnum = 1.f + (prnum0 - 1.f) * wrfm::expf(prnumfac);
      float xkzh = xkzm / prnum;
      xkzm = xkzm + xkzminm;
      xkzh = xkzh + xkzminh;
      xkzq = xkzq + xkzminh;
      c(XKZM, k) = fminf(xkzm, xkzmax);
      c(XKZH, k) = fminf(xkzh, xkzmax);
      c(XKZQ, k) = fminf(xkzq, xkzmax);
    }
  }
  for (int k = 1; k <= kte - 1; ++k) {
    if (k >= kpbl) {
      float du = IN(u3d, k + 1) - IN(u3d, k), dv = IN(v3d, k + 1) - IN(v3d, k);
      float dzak = c(DZA, k + 1);
      float ss = (du * du + dv * dv) / (dzak * dzak) + 1.e-9f;
      float govrthv = g / (0.5f * (c(THVX, k + 1) + c(THVX, k)));
      float ri = govrthv * (c(THVX, k + 1) - c(THVX, k)) / (ss * dzak);
      if ((qcxl(k) + qixl(k)) > 0.01e-3f && (qcxl(k + 1) + qixl(k + 1)) > 0.01e-3f) {
        float qmean = 0.5f * (IN(qv3d, k) + IN(qv3d, k + 1));
        float tmean = 0.5f * (IN(t3d, k) + IN(t3d, k + 1));
        float alph = xlv * qmean / rd / tmean;
        float chi = xlv * xlv * qmean / cp / A.rv / tmean / tmean;
        ri = (1.f + alph) * (ri - g * g / ss / tmean / cp * ((chi - alph) / (1.f + chi)));
      }
      float zk = karman * c(ZQ, k + 1);
      float rlamdz = fminf(fmaxf(0.1f * dzak, rlam), 300.f);
      rlamdz = fminf(dzak, rlamdz);
      float t = zk * rlamdz / (rlamdz + zk);
      float rl2 = t * t;
      float dk = rl2 * sqrtf(ss);
      float xkzm, xkzh;
      if (ri < 0.f) {
        ri = fmaxf(ri, rimin);
        float sri = sqrtf(-ri);
        xkzm = dk * (1.f + 8.f * (-ri) / (1.f + 1.746f * sri));
        xkzh = dk * (1.f + 8.f * (-ri) / (1.f + 1.286f * sri));
      } else {
        float b = (1.f + 5.f * ri);
        xkzh = dk / (b * b);
        float prnum = 1.0f + 2.1f * ri;
        prnum = fminf(prnum, prmax);
        xkzm = xkzh * prnum;
      }
      xkzm = xkzm + xkzminm;
      xkzh = xkzh + xkzminh;
      xkzm = fminf(xkzm, xkzmax);
      xkzh = fminf(xkzh, xkzmax);
      c(XKZM, k) = xkzm; c(XKZH, k) = xkzh; c(XKZML, k) = xkzm; c(XKZHL, k) = xkzh;
    }
  }
  // ---- heat ----
  for (int k = 1; k <= kte; ++k) { c(AU, k) = 0.f; c(AL, k) = 0.f; c(AD, k) = 0.f; c(F1, k) = 0.f; }
  c(AD, 1) = 1.f;
  c(F1, 1) = thx1 - 300.f + hfx / cont / c(DEL, 1) * dt2;
  for (int k = 1; k <= kte - 1; ++k) {
    float dtodsd = dt2 / c(DEL, k), dtodsu = dt2 / c(DEL, k + 1);
    float dsig = IN(p3d, k) - IN(p3d, k + 1);
    float rdz = 1.f / c(DZA, k + 1);
    float tem1 = dsig * c(XKZH, k) * rdz;
    if (pblflg && k < kpbl) {
      float dsdzt = tem1 * (-hgamt / hpbl - hfxpbl * c(ZFACENT, k) / c(XKZH, k));
      c(F1, k) = c(F1, k) + dtodsd * dsdzt;
      c(F1, k + 1) = c(THX, k + 1) - 300.f - dtodsu * dsdzt;
    } else if (pblflg && k >= kpbl && c(ENTFAC, k) < 4.6f) {
      float x = -we * c(DZA, kpbl) * wrfm::expf(-c(ENTFAC, k));
      x = sqrtf(x * c(XKZHL, k));
      x = fmaxf(x, xkzminh);
      c(XKZH, k) = fminf(x, xkzmax);
      c(F1, k + 1) = c(THX, k + 1) - 300.f;
    } else {
      c(F1, k + 1) = c(THX, k + 1) - 300.f;
    }
    tem1 = dsig * c(XKZH, k) * rdz;
    float dsdz2 = tem1 * rdz;
    c(AU, k) = -dtodsd * dsdz2;
    c(AL, k) = -dtodsu * dsdz2;
    c(AD, k) = c(AD, k) - c(AU, k);
    c(AD, k + 1) = 1.f - c(AL, k);
    IN(exch_h, k + 1) = c(XKZH, k);
  }
  for (int k = 1; k <= kte; ++k) { c(CU, k) = c(AU, k); c(R1, k) = c(F1, k); }
  tridin(c, AL, AD, CU, R1, F1, kte);
  for (int k = kte; k >= 1; --k) {
    float pi = IN(pi3d, k);
    float ttend = (c(F1, k) - c(THX, k) + 300.f) * rdt * pi;
    IN(rthblten, k) = ttend / pi;
  }
  for (int k = 1; k <= kte - 1; ++k)
    if (k >= kpbl) c(XKZQ, k) = c(XKZH, k);
  // ---- moisture ----
  for (int k = 1; k <= kte; ++k) { c(AU, k) = 0.f; c(AL, k) = 0.f; c(AD, k) = 0.f; c(F1, k) = 0.f; c(R1, k) = 0.f; }
  c(AD, 1) = 1.f;
  c(F1, 1) = IN(qv3d, 1) + qfx * g / c(DEL, 1) * dt2;
  for (int k = 1; k <= kte - 1; ++k) {
    float dtodsd = dt2 / c(DEL, k), dtodsu = dt2 / c(DEL, k + 1);
    float dsig = IN(p3d, k) - IN(p3d, k + 1);
    float rdz = 1.f / c(DZA, k + 1);
    float tem1 = dsig * c(XKZQ, k) * rdz;
    if (pblflg && k < kpbl) {
      float dsdzq = tem1 * (-qfxpbl * c(ZFACENT, k) / c(XKZQ, k));
      c(F1, k) = c(F1, k) + dtodsd * dsdzq;
      c(F1, k + 1) = IN(qv3d, k + 1) - dtodsu * dsdzq;
    } else if (pblflg && k >= kpbl && c(ENTFAC, k) < 4.6f) {
      float x = -we * c(DZA, kpbl) * wrfm::expf(-c(ENTFAC, k));
      x = sqrtf(x * c(XKZHL, k));
      x = fmaxf(x, xkzminh);
      c(XKZQ, k) = fminf(x, xkzmax);
      c(F1, k + 1) = IN(qv3d, k + 1);
    } else {
      c(F1, k + 1) = IN(qv3d, k + 1);
    }
    tem1 = dsig * c(XKZQ, k) * rdz;
    float dsdz2 = tem1 * rdz;
    c(AU, k) = -dtodsd * dsdz2;
    c(AL, k) = -dtodsu * dsdz2;
    c(AD, k) = c(AD, k) - c(AU, k);
    c(AD, k + 1) = 1.f - c(AL, k);
  }
  for (int k = 1; k <= kte; ++k) { c(CU, k) = c(AU, k); c(R1, k) = c(F1, k); }
  tridin(c, AL, AD, CU, R1, F1, kte);  // adv == ad (a_q = 0)
  for (int k = kte; k >= 1; --k) IN(rqvblten, k) = (c(F1, k) - IN(qv3d, k)) * rdt;
  if (A.f_qc) {
    for (int k = 1; k <= kte; ++k) { c(F1, k) = qcxl(k); c(R1, k) = c(F1, k); }
    tridin(c, AL, AD, CU, R1, F1, kte);
    for (int k = kte; k >= 1; --k) IN(rqcblten, k) = (c(F1, k) - qcxl(k)) * rdt;
  }
  if (A.f_qi) {
    for (int k = 1; k <= kte; ++k) { c(F1, k) = qixl(k); c(R1, k) = c(F1, k); }
    tridin(c, AL, AD, CU, R1, F1, kte);
    for (int k = kte; k >= 1; --k) IN(rqiblten, k) = (c(F1, k) - qixl(k)) * rdt;
  }
  // ---- momentum ----
  for (int k = 1; k <= kte; ++k) { c(AU, k) = 0.f; c(AL, k) = 0.f; c(AD, k) = 0.f; c(F1, k) = 0.f; c(F2, k) = 0.f; }
  for (int k = 1; k <= kte - 1; ++k) {
    float dzak = c(DZA, k + 1);
    float du = IN(u3d, k + 1) - IN(u3d, k), dv = IN(v3d, k + 1) - IN(v3d, k);
    float shear = c(XKZM, k) * ((-hgamu / hpbl + du / dzak) * du / dzak +
                                (-hgamv / hpbl + dv / dzak) * dv / dzak);
    float buoy = c(XKZH, k) * g * (1.0f / c(THX, k)) * (-hgamt / hpbl + (c(THX, k + 1) - c(THX, k)) / dzak);
    float zk = karman * c(ZQ, k + 1);
    float rlamdz;
    if (k >= kpbl) {
      rlamdz = fminf(fmaxf(0.1f * dzak, rlam), 300.f);
      rlamdz = fminf(dzak, rlamdz);
    } else {
      rlamdz = 150.0f;
    }
    float el = zk * rlamdz / (rlamdz + zk);
    float tke = 16.6f * el * (shear - buoy);
    c(TKE, k) = (tke <= 0.f) ? 0.0f : wrfm::powf(tke, 0.66f);
  }
  const float pblh_ysu = get_pblh(kte, &W[(long)THVX * n3], &W[(long)TKE * n3], &W[(long)ZQ * n3],
                                  st, xland, (int)ib);
  float vconv;
  if (xland < 1.5f) {
    float fluxc = fmaxf(sflux, 0.0f);
    vconv = 1.f * wrfm::powf(g / thvx1 * pblh_ysu * fluxc, .33f);
  } else {
    vconv = 0.f;
  }
  {
    float r = wspd1 / wspd;
    float fric = ust * ust / wspd1 * rhox * g / c(DEL, 1) * dt2 * (r * r);
    if (A.ctopo) {
      float vconvnew = 0.9f * vconv + 1.5f * (fmaxf((pblh_ysu - 500.f) / 1000.0f, 0.0f));
      float vconvlim = fminf(vconvnew, 1.0f);
      c(AD, 1) = 1.f + fric * vconvlim + A.ctopo[ij] * fric * (1.f - vconvlim);
    } else {
      c(AD, 1) = 1.f + fric;
    }
    c(F1, 1) = u1 + uoxl * (ust * ust) * rhox * g / c(DEL, 1) * dt2 / wspd1 * (r * r);
    c(F2, 1) = v1 + voxl * (ust * ust) * rhox * g / c(DEL, 1) * dt2 / wspd1 * (r * r);
  }
  for (int k = 1; k <= kte - 1; ++k) {
    float dtodsd = dt2 / c(DEL, k), dtodsu = dt2 / c(DEL, k + 1);
    float dsig = IN(p3d, k) - IN(p3d, k + 1);
    float rdz = 1.f / c(DZA, k + 1);
    float tem1 = dsig * c(XKZM, k) * rdz;
    if (pblflg && k < kpbl) {
      float dsdzu = tem1 * (-hgamu / hpbl - ufxpbl * c(ZFACENT, k) / c(XKZM, k));
      float dsdzv = tem1 * (-hgamv / hpbl - vfxpbl * c(ZFACENT, k) / c(XKZM, k));
      c(F1, k) = c(F1, k) + dtodsd * dsdzu;
      c(F1, k + 1) = IN(u3d, k + 1) - dtodsu * dsdzu;
      c(F2, k) = c(F2, k) + dtodsd * dsdzv;
      c(F2, k + 1) = IN(v3d, k + 1) - dtodsu * dsdzv;
    } else if (pblflg && k >= kpbl && c(ENTFAC, k) < 4.6f) {
      float x = prpbl * c(XKZH, k);
      x = sqrtf(x * c(XKZML, k));
      x = fmaxf(x, xkzminm);
      c(XKZM, k) = fminf(x, xkzmax);
      c(F1, k + 1) = IN(u3d, k + 1);
      c(F2, k + 1) = IN(v3d, k + 1);
    } else {
      c(F1, k + 1) = IN(u3d, k + 1);
      c(F2, k + 1) = IN(v3d, k + 1);
    }
    tem1 = dsig * c(XKZM, k) * rdz;
    float dsdz2 = tem1 * rdz;
    c(AU, k) = -dtodsd * dsdz2;
    c(AL, k) = -dtodsu * dsdz2;
    c(AD, k) = c(AD, k) - c(AU, k);
    c(AD, k + 1) = 1.f - c(AL, k);
    IN(exch_m, k + 1) = c(XKZM, k);
  }
  for (int k = 1; k <= kte; ++k) {
    c(AD1, k) = c(AD, k);
    c(CU, k) = c(AU, k); c(R1, k) = c(F1, k); c(R2, k) = c(F2, k);
  }
  // tridi2n(cl=al, cm=ad, cm1=ad1, cu, r1, r2, au, f1, f2)
  {
    const int n = kte;
    float fk = 1.f / c(AD, 1);
    c(AU, 1) = fk * c(CU, 1);
    c(F1, 1) = fk * c(R1, 1);
    fk = 1.f / c(AD1, 1);
    c(F2, 1) = fk * c(R2, 1);
    for (int k = 2; k <= n - 1; ++k) {
      fk = 1.f / (c(AD, k) - c(AL, k - 1) * c(AU, k - 1));
      c(AU, k) = fk * c(CU, k);
      c(F1, k) = fk * (c(R1, k) - c(AL, k - 1) * c(F1, k - 1));
    }
    for (int k = 2; k <= n - 1; ++k) {
      fk = 1.f / (c(AD1, k) - c(AL, k - 1) * c(AU, k - 1));
      c(F2, k) = fk * (c(R2, k) - c(AL, k - 1) * c(F2, k - 1));
    }
    fk = 1.f / (c(AD, n) - c(AL, n - 1) * c(AU, n - 1));
    c(F1, n) = fk * (c(R1, n) - c(AL, n - 1) * c(F1, n - 1));
    fk = 1.f / (c(AD1, n) - c(AL, n - 1) * c(AU, n - 1));
    c(F2, n) = fk * (c(R2, n) - c(AL, n - 1) * c(F2, n - 1));
    for (int k = n - 1; k >= 1; --k) c(F1, k) = c(F1, k) - c(AU, k) * c(F1, k + 1);
    for (int k = n - 1; k >= 1; --k) c(F2, k) = c(F2, k) - c(AU, k) * c(F2, k + 1);
  }
  for (int k = kte; k >= 1; --k) {
    IN(rublten, k) = (c(F1, k) - IN(u3d, k)) * rdt;
    IN(rvblten, k) = (c(F2, k) - IN(v3d, k)) * rdt;
  }
  if (A.ctopo && A.ctopo2) {
    float c2 = A.ctopo2[ij];
    A.u10[ij] = c2 * A.u10[ij] + (1.f - c2) * u1;
    A.v10[ij] = c2 * A.v10[ij] + (1.f - c2) * v1;
  }
  A.kpbl2d[ij] = kpbl;
  A.hpbl[ij] = hpbl;
  A.wstar[ij] = wstar;
  A.delta[ij] = delta;
#undef IN
}
}  // namespace ysu

void ysu_hip(const float *u3d, const float *v3d, const float *t3d, const float *qv3d,
             const float *qc3d, const float *qi3d, const float *p3d, const float *p3di,
             const float *pi3d, float *rublten, float *rvblten, float *rthblten, float *rqvblten,
             float *rqcblten, float *rqiblten, const int *flag_qc, const int *flag_qi,
             const float *cp, const float *g, const float *rovcp, const float *rd,
             const float *rovg, const float *ep1, const float *ep2, const float *karman,
             const float *xlv, const float *rv, const float *dz8w, const float *psfc,
             const float *znt, const float *ust, float *hpbl, const float *psim,
             const float *psih, const float *xland, const float *hfx, const float *qfx,
             const float *wspd, const float *br, const float *dt, int *kpbl2d, float *exch_h,
             float *exch_m, float *wstar, float *delta, float *u10, float *v10,
             const float *uoce, const float *voce, const float *rthraten,
             const int *ysu_topdown_pblmix, const float *ctopo, const float *ctopo2,
             const int *idiff, const int *flag_bep, const float *frc_urb2d,
             const float *a_u_bep, const float *a_v_bep, const float *a_t_bep,
             const float *a_q_bep, const float *a_e_bep, const float *b_u_bep,
             const float *b_v_bep, const float *b_t_bep, const float *b_q_bep,
             const float *b_e_bep, const float *dlg_bep, const float *dl_u_bep,
             const float *sf_bep, const float *vl_bep, int *errmsg, int *errflg,
             const wrf_dims *dp) {
  const wrf_dims d = *dp;
  *errflg = 0;
  if (d.ite < d.its || d.jte < d.jts) return;
  if (d.kts != 1 || d.kms != 1 || d.kme < d.kte + 1) {
    fprintf(stderr, "ysu_hip: needs kts=kms=1 and kme>=kte+1 (kts=%d kms=%d kme=%d kte=%d)\n",
            d.kts, d.kms, d.kme, d.kte);
    abort();
  }
  Idx3 x3(d);
  ysu::Args A;
  A.n3 = (long)x3.ni * x3.nk * (d.jme - d.jms + 1);
  A.work = (float *)wrf_gpu_scratch(48, (size_t)ysu::NYA * A.n3 * sizeof(float));
  A.u3d = DEV(const float, u3d); A.v3d = DEV(const float, v3d); A.t3d = DEV(const float, t3d);
  A.qv3d = DEV(const float, qv3d); A.qc3d = DEV(const float, qc3d); A.qi3d = DEV(const float, qi3d);
  A.p3d = DEV(const float, p3d); A.p3di = DEV(const float, p3di); A.pi3d = DEV(const float, pi3d);
  A.dz8w = DEV(const float, dz8w); A.psfc = DEV(const float, psfc); A.znt = DEV(const float, znt);
  A.ust = DEV(const float, ust); A.psim = DEV(const float, psim); A.psih = DEV(const float, psih);
  A.xland = DEV(const float, xland); A.hfx = DEV(const float, hfx); A.qfx = DEV(const float, qfx);
  A.wspd = DEV(const float, wspd); A.br = DEV(const float, br);
  A.uoce = uoce ? DEV(const float, uoce) : nullptr;
  A.voce = voce ? DEV(const float, voce) : nullptr;
  if (!A.uoce || !A.voce) { A.uoce = nullptr; A.voce = nullptr; }   // present(uox).and.present(vox)
  A.rthraten = DEV(const float, rthraten);
  A.ctopo = ctopo ? DEV(const float, ctopo) : nullptr;
  A.ctopo2 = ctopo2 ? DEV(const float, ctopo2) : nullptr;
  A.rublten = DEV(float, rublten); A.rvblten = DEV(float, rvblten);
  A.rthblten = DEV(float, rthblten); A.rqvblten = DEV(float, rqvblten);
  A.rqcblten = DEV(float, rqcblten); A.rqiblten = DEV(float, rqiblten);
  A.hpbl = DEV(float, hpbl); A.exch_h = DEV(float, exch_h); A.exch_m = DEV(float, exch_m);
  A.wstar = DEV(float, wstar); A.delta = DEV(float, delta);
  A.u10 = DEV(float, u10); A.v10 = DEV(float, v10);
  A.kpbl2d = DEV(int, kpbl2d);
  A.cp = *cp; A.g = *g; A.rd = *rd; A.xlv = *xlv; A.rv = *rv; A.ep1 = *ep1; A.ep2 = *ep2;
  A.karman = *karman; A.dt = *dt; A.rovcp = *rovcp;
  A.f_qc = *flag_qc; A.f_qi = *flag_qi; A.topdown = (*ysu_topdown_pblmix == 1); A.kte = d.kte;
  hipLaunchKernelGGL(ysu::k_ysu, wrf_grid2d(d.its, d.ite, d.jts, d.jte), wrf_block2d(), 0,
                     wrf_gpu_stream(), A, d);
  WRF_KERNEL_POST();
}

// ======================================================================================
// gwdo: orographic gravity-wave drag (gwd_opt=1): module_bl_gwdo wrapper + physics_mmm
// bl_gwdo_run. One thread per column. lcap = kte, so the lcap < kte branch is dead.
// Column work arrays: one scratch buffer (slot 49) of NGW (i,k,j)-layout arrays.
// ======================================================================================
namespace gwd {
enum { U1, V1, VTJ, VTK, RHO, DEL, USQJ, BNV2, VELCO, TAUP, TAUD, DTFAC, TAUFB, NGW };

struct Args {
  const float *u3d, *v3d, *t3d, *qv3d, *p3d, *p3di, *pi3d, *z, *var2d, *oc12d, *oa1, *oa2, *oa3,
      *oa4, *ol1, *ol2, *ol3, *ol4, *elvmax, *sina, *cosa, *dx;
  float *rublten, *rvblten, *dtaux3d, *dtauy3d, *dusfcg, *dvsfcg;
  float *work;
  long n3;
  float g, cp, rd, fv, pi, deltim, dx_factor;
  int if_nonhyd, kte;
};

__device__ inline float atan2_d(float y, float x) { return (float)::atan2((double)y, (double)x); }

__global__ void k_gwdo(Args A, wrf_dims d) {
  int i = d.its + blockIdx.x * blockDim.x + threadIdx.x;
  int j = d.jts + blockIdx.y * blockDim.y + threadIdx.y;
  if (i > d.ite || j > d.jte) return;
  const int kgwdmin = 2, mdir = 8;
  const float qmin = 1.0e-30f, ric = 0.25f, velmin = 1.f, rimin = -100.f, bnv2min = 1.0e-5f;
  const float efacmin = 0.f, efacmax = 10.f, frc = 1.0f, frmax = 10.f, ce = 0.8f, cg = 1.f;
  const float hmt_min = 50.f, oc_min = 1.f, oc_max = 10.f, olmin = 1.0e-5f, odmin = 0.1f;
  const float odmax = 10.f, pcutoff = 7.5e2f, pcutoff_den = 0.01f;
  const int nwdir[8] = {6, 7, 5, 8, 2, 3, 1, 4};
  Idx3 x3(d);
  Idx2 x2(d);
  const long ij = x2(i, j);
  const long st = (long)x3.ni;
  const long ib = x3(i, 1, j);
  float *W = A.work;
  const long n3 = A.n3;
  auto c = [&](int a, int k) -> float & { return W[(long)a * n3 + ib + (long)(k - 1) * st]; };
#define GIN(arr, k) A.arr[ib + (long)((k)-1) * st]
  const int kte = A.kte;
  const float g_ = A.g, cp_ = A.cp, rd_ = A.rd, fv_ = A.fv, pi_ = A.pi, deltim = A.deltim;
  const float fdir = mdir / (2.0f * pi_);
  const int kgwdmax = kte / 2;
  const float delx = A.dx[ij], dely = A.dx[ij];
  const float area = delx * dely;
  float dxy4[4], dxy4p[4];
  dxy4[0] = delx; dxy4[1] = dely;
  dxy4[2] = sqrtf(delx * delx + dely * dely); dxy4[3] = dxy4[2];
  dxy4p[0] = dxy4[1]; dxy4p[1] = dxy4[0]; dxy4p[2] = dxy4[3]; dxy4p[3] = dxy4[2];
  const float dx_eff = A.dx_factor * (delx + dely) * 0.5f;
  const float cosa = A.cosa[ij], sina = A.sina[ij], var = A.var2d[ij], omax = A.elvmax[ij];
  for (int k = 1; k <= kte + 1; ++k) { c(TAUP, k) = 0.f; c(TAUFB, k) = 0.f; }
  for (int k = 1; k <= kte; ++k) {
    c(USQJ, k) = 0.f; c(BNV2, k) = 0.f; c(TAUD, k) = 0.f; c(DTFAC, k) = 1.0f;
    float vtj = GIN(t3d, k) * (1.f + fv_ * GIN(qv3d, k));
    c(VTJ, k) = vtj;
    c(VTK, k) = vtj / GIN(pi3d, k);
    c(RHO, k) = 1.f / rd_ * GIN(p3d, k) / vtj;
    c(DEL, k) = GIN(p3di, k) - GIN(p3di, k + 1);
    float up = GIN(u3d, k), vp = GIN(v3d, k);
    c(U1, k) = up * cosa - vp * sina;
    c(V1, k) = up * sina + vp * cosa;
  }
  const float zref = 2.f * var;
  int kref = 0, komax = 0, kbomax = 0;
  {
    bool f1 = true, f2 = true, f3 = true;
    const float zl1 = GIN(z, 1);
    for (int k = 2; k <= kte; ++k) {
      float zl = GIN(z, k);
      if (f1 && zl - zl1 >= zref) { kref = k + 1; f1 = false; }
      if (f2 && zl >= omax) { komax = k + 1; f2 = false; }
      if (f3 && zl >= (omax + zref)) { kbomax = k + 1; f3 = false; }
    }
  }
  kref = max(min(kref, kgwdmax), kgwdmin);
  komax = max(komax, kref);
  const float delks = 1.0f / (GIN(p3di, 1) - GIN(p3di, kref));
  const float delks1 = 1.0f / (GIN(p3d, 1) - GIN(p3d, kref));
  float ubar = 0.f, vbar = 0.f, rhobar = 0.f;
  for (int k = 1; k <= kgwdmax; ++k)
    if (k < kref) {
      float rcsks = c(DEL, k) * delks;
      float rdelks = c(DEL, k) * delks;
      ubar = ubar + rcsks * c(U1, k);
      vbar = vbar + rcsks * c(V1, k);
      rhobar = rhobar + rdelks * c(RHO, k);
    }
  const float oa4[4] = {A.oa1[ij], A.oa2[ij], A.oa3[ij], A.oa4[ij]};
  const float ol4[4] = {A.ol1[ij], A.ol2[ij], A.ol3[ij], A.ol4[ij]};
  const float wdir = atan2_d(ubar, vbar) + pi_;
  const int idir = (int)(lroundf(fdir * wdir) % mdir) + 1;
  const int nwd = nwdir[idir - 1];
  const int m = (nwd - 1) % 4;
  const float oa = (float)(1 - 2 * ((nwd - 1) / 4)) * oa4[m];
  const float ol = fmaxf(ol4[m], olmin);
  const float oc = fminf(fmaxf(A.oc12d[ij], oc_min), oc_max);
  const float ol4p[4] = {ol4[1], ol4[0], ol4[3], ol4[2]};
  const float olp = fmaxf(ol4p[m], olmin);
  float od = olp / ol;
  od = fminf(od, odmax);
  od = fmaxf(od, odmin);
  const float dxy = dxy4[m], dxyp = dxy4p[m];
  for (int k = 1; k <= kte - 1; ++k) {
    float ti = 2.0f / (GIN(t3d, k) + GIN(t3d, k + 1));
    float rdz = 1.f / (GIN(z, k + 1) - GIN(z, k));
    float tem1 = c(U1, k) - c(U1, k + 1);
    float tem2 = c(V1, k) - c(V1, k + 1);
    float dw2 = tem1 * tem1 + tem2 * tem2;
    float shr2 = fmaxf(dw2, velmin) * rdz * rdz;
    float bvf2 = g_ * (g_ / cp_ + rdz * (c(VTJ, k + 1) - c(VTJ, k))) * ti;
    c(USQJ, k) = fmaxf(bvf2 / shr2, rimin);
    c(BNV2, k) = 2.0f * g_ * rdz * (c(VTK, k + 1) - c(VTK, k)) / (c(VTK, k + 1) + c(VTK, k));
  }
  const float ulow = fmaxf(sqrtf(ubar * ubar + vbar * vbar), 1.0f);
  const float rulow = 1.f / ulow;
  for (int k = 1; k <= kte - 1; ++k) {
    float v = 0.5f * ((c(U1, k) + c(U1, k + 1)) * ubar + (c(V1, k) + c(V1, k + 1)) * vbar);
    v = v * rulow;
    if ((v < velmin) && (v > 0.f)) v = velmin;
    c(VELCO, k) = v;
  }
  bool ldrag = omax <= hmt_min;
  ldrag = ldrag || var <= 0.f;
  ldrag = ldrag || c(VELCO, 1) <= 0.f;
  ldrag = ldrag || ulow == 1.0f;
  for (int k = kgwdmin; k <= kgwdmax; ++k)
    if (k < kref) ldrag = ldrag || c(VELCO, k) <= 0.f || c(BNV2, k) < 0.f;
  {
    float wtkbj = (GIN(p3d, 1) - GIN(p3d, 2)) * delks1;
    c(BNV2, 1) = wtkbj * c(BNV2, 1);
    c(USQJ, 1) = wtkbj * c(USQJ, 1);
  }
  for (int k = kgwdmin; k <= kgwdmax; ++k)
    if (k < kref) {
      float rdelks = (GIN(p3d, k) - GIN(p3d, k + 1)) * delks1;
      c(BNV2, 1) = c(BNV2, 1) + c(BNV2, k) * rdelks;
      c(USQJ, 1) = c(USQJ, 1) + c(USQJ, k) * rdelks;
    }
  ldrag = ldrag || c(BNV2, 1) <= 0.f;
  for (int k = kgwdmin; k <= kgwdmax; ++k)
    if (k < kref) c(USQJ, k) = c(USQJ, 1);
  float bnv = 0.f, fr = 0.f, xn = 0.f, yn = 0.f, coefm = 0.f, taub = 0.f;
  if (!ldrag) {
    bnv = sqrtf(c(BNV2, 1));
    fr = bnv * rulow * var * od;
    fr = fminf(fr, frmax);
    xn = ubar * rulow;
    yn = vbar * rulow;
  }
  if (!ldrag) {
    float efac = wrfm::powf(oa + 2.f, ce * fr / frc);
    efac = fminf(fmaxf(efac, efacmin), efacmax);
    coefm = wrfm::powf(1.f + ol, oa + 1.f);
    float xlinv = coefm / dx_eff;
    float tem = fr * fr * oc;
    float gfac = tem / (tem + cg);
    taub = rhobar * efac * xlinv * gfac * ulow * ulow * ulow / bnv;
    if (A.if_nonhyd) {
      tem = fr * fr;
      float nhd_effect = -9.f / 8.f * tem + wrfm::expf(-2.f / fr) *
                         (-5.f / 4.f / tem - 0.5f / fr + 5.f / 4.f + 9.f / 4.f * fr + 9.f / 8.f * tem);
      taub = taub * (1.f + nhd_effect);
    }
  } else {
    taub = 0.f; xn = 0.f; yn = 0.f;
  }
  for (int k = 1; k <= kgwdmax; ++k)
    if (k <= kref) c(TAUP, k) = taub;
  bool icrilv = false;
  float brvf = 0.f;
  for (int k = kgwdmin; k <= kte - 1; ++k) {
    int kp1 = k + 1;
    if (k >= kref) {
      icrilv = icrilv || (c(USQJ, k) < ric) || (c(VELCO, k) <= 0.f);
      brvf = fmaxf(c(BNV2, k), bnv2min);
      brvf = sqrtf(brvf);
    }
    if (k >= kref && (!ldrag)) {
      if (!icrilv && c(TAUP, k) > 0.f) {
        float temv = 1.0f / c(VELCO, k);
        float tem1 = coefm / dxy * (c(RHO, kp1) + c(RHO, k)) * brvf * c(VELCO, k) * 0.5f;
        float hd = sqrtf(c(TAUP, k) / tem1);
        float fro = brvf * hd * temv;
        float tem2 = sqrtf(c(USQJ, k));
        float tem = 1.f + tem2 * fro;
        float rim = c(USQJ, k) * (1.f - fro) / (tem * tem);
        if (rim <= ric) {
          float temc = 2.0f + 1.0f / tem2;
          hd = c(VELCO, k) * (2.f * sqrtf(temc) - temc) / brvf;
          c(TAUP, kp1) = tem1 * hd * hd;
        } else {
          c(TAUP, kp1) = c(TAUP, k);
        }
      }
    }
  }
  if (!ldrag) {
    int kblk = 0;
    float fbdpe = 0.f, fbdke = 0.f, zblk = 0.f;
    for (int k = kte; k >= kgwdmin; --k) {
      if (kblk == 0 && k <= kbomax) {
        fbdpe = fbdpe + c(BNV2, k) * (GIN(z, komax) - GIN(z, k)) * c(DEL, k) / g_ / c(RHO, k);
        fbdke = 0.5f * (c(U1, k) * c(U1, k) + c(V1, k) * c(V1, k));
        if (fbdpe >= fbdke && k <= komax) {
          kblk = k;
          zblk = GIN(z, kblk) - GIN(z, 1);
        }
      }
    }
    if (kblk != 0) {
      float fbdcd = fmaxf(2.0f - 1.0f / od, 0.f);
      c(TAUFB, 1) = 0.5f * rhobar * coefm / area * fbdcd * dxyp * olp * zblk * (ulow * ulow);
      float tautem = c(TAUFB, 1) / (float)(kblk - 1);
      for (int k = 2; k <= kblk; ++k) c(TAUFB, k) = c(TAUFB, k - 1) - tautem;
      for (int k = 1; k <= kte + 1; ++k) c(TAUP, k) = c(TAUP, k) + c(TAUFB, k);
    }
  }
  for (int k = 1; k <= kte; ++k) c(TAUD, k) = 1.f * (c(TAUP, k + 1) - c(TAUP, k)) * g_ / c(DEL, k);
  for (int k = 1; k <= kgwdmax - 1; ++k)
    if (fabsf(c(TAUD, k)) >= qmin)
      c(DTFAC, k) = fminf(c(DTFAC, k), fabsf(c(VELCO, k) / (deltim * c(TAUD, k))));
  for (int k = kgwdmax; k <= kte - 1; ++k)
    if (fabsf(c(TAUD, k)) >= qmin && GIN(p3d, k) <= pcutoff) {
      float denfac = fminf(c(RHO, k) / pcutoff_den, 1.f);
      c(DTFAC, k) = fminf(c(DTFAC, k), denfac * fabsf(c(VELCO, k) / (deltim * c(TAUD, k))));
    }
  c(DTFAC, kte) = c(DTFAC, kte - 1);
  float dusfc = 0.f, dvsfc = 0.f;
  for (int k = 1; k <= kte; ++k) {
    float taud = c(TAUD, k) * c(DTFAC, k);
    float dtaux = taud * xn;
    float dtauy = taud * yn;
    dusfc = dusfc + dtaux * c(DEL, k);
    dvsfc = dvsfc + dtauy * c(DEL, k);
    GIN(rublten, k) = GIN(rublten, k) + dtaux * cosa + dtauy * sina;
    GIN(rvblten, k) = GIN(rvblten, k) - dtaux * sina + dtauy * cosa;
    GIN(dtaux3d, k) = dtaux * cosa + dtauy * sina;
    GIN(dtauy3d, k) = -dtaux * sina + dtauy * cosa;
  }
  dusfc = (-1.f / g_) * dusfc;
  dvsfc = (-1.f / g_) * dvsfc;
  A.dusfcg[ij] = dusfc * cosa + dvsfc * sina;
  A.dvsfcg[ij] = -dusfc * sina + dvsfc * cosa;
#undef GIN
}
}  // namespace gwd

void gwdo_hip(const float *u3d, const float *v3d, const float *t3d, const float *qv3d,
              const float *p3d, const float *p3di, const float *pi3d, const float *z,
              float *rublten, float *rvblten, float *dtaux3d, float *dtauy3d, float *dusfcg,
              float *dvsfcg, const float *var2d, const float *oc12d, const float *oa2d1,
              const float *oa2d2, const float *oa2d3, const float *oa2d4, const float *ol2d1,
              const float *ol2d2, const float *ol2d3, const float *ol2d4, const float *elvmax,
              const float *sina, const float *cosa, const float *znu, const float *znw,
              const float *p_top, const float *cp, const float *g, const float *rd,
              const float *rv, const float *ep1, const float *pi, const float *dt,
              const float *dx, const int *kpbl2d, const int *itimestep, const float *dx_factor,
              const int *if_nonhyd, int *errmsg, int *errflg, const wrf_dims *dp) {
  (void)znu; (void)znw; (void)p_top; (void)rv; (void)kpbl2d; (void)itimestep; (void)errmsg;
  const wrf_dims d = *dp;
  *errflg = 0;
  if (d.ite < d.its || d.jte < d.jts) return;
  if (d.kts != 1 || d.kms != 1 || d.kme < d.kte + 1 || d.kte < 4) {
    fprintf(stderr, "gwdo_hip: needs kts=kms=1, kme>=kte+1, kte>=4 (kts=%d kms=%d kme=%d kte=%d)\n",
            d.kts, d.kms, d.kme, d.kte);
    abort();
  }
  Idx3 x3(d);
  gwd::Args A;
  A.n3 = (long)x3.ni * x3.nk * (d.jme - d.jms + 1);
  A.work = (float *)wrf_gpu_scratch(49, (size_t)gwd::NGW * A.n3 * sizeof(float));
  A.u3d = DEV(const float, u3d); A.v3d = DEV(const float, v3d); A.t3d = DEV(const float, t3d);
  A.qv3d = DEV(const float, qv3d); A.p3d = DEV(const float, p3d); A.p3di = DEV(const float, p3di);
  A.pi3d = DEV(const float, pi3d); A.z = DEV(const float, z);
  A.var2d = DEV(const float, var2d); A.oc12d = DEV(const float, oc12d);
  A.oa1 = DEV(const float, oa2d1); A.oa2 = DEV(const float, oa2d2);
  A.oa3 = DEV(const float, oa2d3); A.oa4 = DEV(const float, oa2d4);
  A.ol1 = DEV(const float, ol2d1); A.ol2 = DEV(const float, ol2d2);
  A.ol3 = DEV(const float, ol2d3); A.ol4 = DEV(const float, ol2d4);
  A.elvmax = DEV(const float, elvmax); A.sina = DEV(const float, sina);
  A.cosa = DEV(const float, cosa); A.dx = DEV(const float, dx);
  A.rublten = DEV(float, rublten); A.rvblten = DEV(float, rvblten);
  A.dtaux3d = DEV(float, dtaux3d); A.dtauy3d = DEV(float, dtauy3d);
  A.dusfcg = DEV(float, dusfcg); A.dvsfcg = DEV(float, dvsfcg);
  A.g = *g; A.cp = *cp; A.rd = *rd; A.fv = *ep1; A.pi = *pi; A.deltim = *dt;
  A.dx_factor = *dx_factor; A.if_nonhyd = *if_nonhyd; A.kte = d.kte;
  hipLaunchKernelGGL(gwd::k_gwdo, wrf_grid2d(d.its, d.ite, d.jts, d.jte), wrf_block2d(), 0,
                     wrf_gpu_stream(), A, d);
  WRF_KERNEL_POST();
}
