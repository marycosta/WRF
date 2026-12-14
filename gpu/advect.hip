// advect.hip -- ports of dyn_em/module_advect_em.F: advect_u, advect_v, advect_w,
// advect_scalar, advect_scalar_pd for h_order==5, v_order==3 (other orders and polar=.true.
// stay on the CPU through the dispatcher's gpu_if condition).
//
// Non-PD routines: one thread per (i,j) column of the tile. The Fortran flux arrays
// (fqx(i,k) reused per j, fqy(i,k,jp0/jp1) rotated per j, vflux(i,k)) are replaced by
// recomputing each face flux where it is needed, with the same branch selection
// ("last write wins") as the Fortran loops, so every tendency point receives the same
// terms in the same order -> bitwise identical results with -ffp-contract=off.
// advect_scalar_pd: flux kernel -> limiter scale kernel -> face scaling kernel -> tendency
// kernel, with the 3D flux arrays in device scratch (slots 8..14).
#include "wrf_gpu_protos.h"

namespace {

// ---------------------------------------------------------------------------------------
// flux statement functions (non-pd: divide by 12.0/60.0; pd: multiply by 7./12. etc.)
// sgn = sign(1,time_step)*sign(1.,ua), exactly +-1
// ---------------------------------------------------------------------------------------
__device__ inline float sg(int sts, float ua) { return (float)sts * copysignf(1.f, ua); }

__device__ inline float f4(float qm2, float qm1, float qi, float qp1) {
  return (7.f * (qi + qm1) - (qp1 + qm2)) / 12.0f;
}
__device__ inline float f3(float qm2, float qm1, float qi, float qp1, float ua, int sts) {
  return f4(qm2, qm1, qi, qp1) + sg(sts, ua) * ((qp1 - qm2) - 3.f * (qi - qm1)) / 12.0f;
}
__device__ inline float f6(float qm3, float qm2, float qm1, float qi, float qp1, float qp2) {
  return (37.f * (qi + qm1) - 8.f * (qp1 + qm2) + (qp2 + qm3)) / 60.0f;
}
__device__ inline float f5(float qm3, float qm2, float qm1, float qi, float qp1, float qp2,
                           float ua, int sts) {
  return f6(qm3, qm2, qm1, qi, qp1, qp2) -
         sg(sts, ua) * ((qp2 - qm3) - 5.f * (qp1 - qm2) + 10.f * (qi - qm1)) / 60.0f;
}
// advect_scalar_pd versions
__device__ inline float f4p(float qm2, float qm1, float qi, float qp1) {
  return (7.f / 12.f) * (qi + qm1) - (1.f / 12.f) * (qp1 + qm2);
}
__device__ inline float f3p(float qm2, float qm1, float qi, float qp1, float ua, int sts) {
  return f4p(qm2, qm1, qi, qp1) + sg(sts, ua) * (1.f / 12.f) * ((qp1 - qm2) - 3.f * (qi - qm1));
}
__device__ inline float f6p(float qm3, float qm2, float qm1, float qi, float qp1, float qp2) {
  return (37.f / 60.f) * (qi + qm1) - (2.f / 15.f) * (qp1 + qm2) + (1.f / 60.f) * (qp2 + qm3);
}
__device__ inline float f5p(float qm3, float qm2, float qm1, float qi, float qp1, float qp2,
                            float ua, int sts) {
  return f6p(qm3, qm2, qm1, qi, qp1, qp2) -
         sg(sts, ua) * (1.f / 60.f) * ((qp2 - qm3) - 5.f * (qp1 - qm2) + 10.f * (qi - qm1));
}
__device__ inline float fup(float qm1, float qi, float cr) {
  return 0.5f * fminf(1.0f, (cr + fabsf(cr))) * qm1 + 0.5f * fmaxf(-1.0f, (cr - fabsf(cr))) * qi;
}

constexpr float CB = 25.f;  // module_model_constants: cb

// config_flags members used by the advection routines
struct Cfg {
  int px, py, sxs, sxe, sys, sye, oxs, oxe, oys, oye, spec;  // spec = specified .or. nested
};

// common arrays/scalars
struct Adv {
  const float *q, *q_old, *ru, *rv, *rom, *c1, *c2, *mut, *msfux, *msfuy, *msfvx, *msfvy, *msftx,
      *msfty, *fzm, *fzp, *rdz;
  float *tend;
  float rdx, rdy;
  int sts;  // sign(1,time_step)
  Cfg c;
  wrf_dims d;
  int ktf;
};

#define Q(i, k, j) A.q[x3(i, k, j)]
#define QO(i, k, j) A.q_old[x3(i, k, j)]
#define RU(i, k, j) A.ru[x3(i, k, j)]
#define RV(i, k, j) A.rv[x3(i, k, j)]
#define ROM(i, k, j) A.rom[x3(i, k, j)]
#define M2(a, i, j) A.a[x2(i, j)]
#define KK(a, k) A.a[(k) - A.d.kms]

// =======================================================================================
// advect_u
// =======================================================================================
struct UPar {
  int dxs, dxe;
  // y pass
  int iys, iye, js, je, jsf, jef;
  // x pass
  int ixs, ixe, ixsf, ixef, jxs, jxe;
  // open y block
  int ioys, ioye, imin, imax;
  // vertical
  int ivs, ive, jvs, jve;
};

__device__ bool u_fy_branch(const Adv &A, const UPar &P, int i, int k, int j, float &f) {
  Idx3 x3(A.d);
  const wrf_dims &d = A.d;
  if (j >= P.jsf && j <= P.jef) {
    float vel = 0.5f * (RV(i, k, j) + RV(i - 1, k, j));
    f = vel * f5(Q(i, k, j - 3), Q(i, k, j - 2), Q(i, k, j - 1), Q(i, k, j), Q(i, k, j + 1),
                 Q(i, k, j + 2), vel, A.sts);
  } else if (j == d.jds + 1 || (j != d.jds + 2 && j == d.jde - 1)) {
    f = 0.25f * (RV(i, k, j) + RV(i - 1, k, j)) * (Q(i, k, j) + Q(i, k, j - 1));
  } else if (j == d.jds + 2 || j == d.jde - 2) {
    float vel = 0.5f * (RV(i, k, j) + RV(i - 1, k, j));
    f = vel * f3(Q(i, k, j - 2), Q(i, k, j - 1), Q(i, k, j), Q(i, k, j + 1), vel, A.sts);
  } else {
    return false;
  }
  return true;
}
// value fqy(i,k,jp1) has when the Fortran y loop is at j (holes keep the j-2 value)
__device__ float u_fy(const Adv &A, const UPar &P, int i, int k, int j) {
  float f;
  for (int jj = j; jj >= P.js; jj -= 2)
    if (u_fy_branch(A, P, i, k, jj, f)) return f;
  return 0.f;
}
__device__ float u_fx(const Adv &A, const UPar &P, int i, int k, int j) {
  Idx3 x3(A.d);
  const wrf_dims &d = A.d;
  if (P.dxe && i == d.ide && P.ixe == d.ide - 1) {
    float ub = Q(i, k, j);
    if (A.c.spec && Q(i - 1, k, j) > 0.f) ub = Q(i - 1, k, j);
    return 0.25f * (RU(i, k, j) + RU(i - 1, k, j)) * (Q(i - 1, k, j) + ub);
  }
  if ((P.dxe && i == d.ide - 1) || (P.dxs && i == d.ids + 2)) {
    float vel = 0.5f * (RU(i, k, j) + RU(i - 1, k, j));
    return vel * f3(Q(i - 2, k, j), Q(i - 1, k, j), Q(i, k, j), Q(i + 1, k, j), vel, A.sts);
  }
  if (P.dxs && i == d.ids + 1 && P.ixs == d.ids + 1) {
    float ub = Q(i - 1, k, j);
    if (A.c.spec && Q(i, k, j) < 0.f) ub = Q(i, k, j);
    return 0.25f * (RU(i, k, j) + RU(i - 1, k, j)) * (Q(i, k, j) + ub);
  }
  if (i >= P.ixsf && i <= P.ixef) {
    float vel = 0.5f * (RU(i, k, j) + RU(i - 1, k, j));
    return vel * f5(Q(i - 3, k, j), Q(i - 2, k, j), Q(i - 1, k, j), Q(i, k, j), Q(i + 1, k, j),
                    Q(i + 2, k, j), vel, A.sts);
  }
  return 0.f;
}
__device__ float u_vf(const Adv &A, int i, int k, int j) {
  Idx3 x3(A.d);
  const wrf_dims &d = A.d;
  const int kts = d.kts, ktf = A.ktf;
  if (k == ktf || k == kts + 1)
    return 0.5f * (ROM(i, k, j) + ROM(i - 1, k, j)) *
           (KK(fzm, k) * Q(i, k, j) + KK(fzp, k) * Q(i, k - 1, j));
  if (k >= kts + 2 && k <= ktf - 1) {
    float vel = 0.5f * (ROM(i - 1, k, j) + ROM(i, k, j));
    return vel * f3(Q(i, k - 2, j), Q(i, k - 1, j), Q(i, k, j), Q(i, k + 1, j), -vel, A.sts);
  }
  return 0.f;  // kts, kte
}

__global__ void k_advect_u(Adv A, UPar P) {
  const wrf_dims &d = A.d;
  int i = d.its + blockIdx.x * blockDim.x + threadIdx.x;
  int j = d.jts + blockIdx.y * blockDim.y + threadIdx.y;
  if (i > d.ite || j > d.jte) return;
  Idx3 x3(d);
  Idx2 x2(d);
  const bool ty = (i >= P.iys && i <= P.iye && j >= P.js && j <= P.je);
  const bool tx = (i >= P.ixs && i <= P.ixe && j >= P.jxs && j <= P.jxe);
  const int jtf = std::min(d.jte, d.jde - 1);
  const bool oxs = A.c.oxs && d.its == d.ids && i == d.its && j <= jtf;
  const bool oxe = A.c.oxe && d.ite == d.ide && i == d.ite && j <= jtf;
  const bool oyi = (i >= P.ioys && i <= P.ioye);
  const bool oys = A.c.oys && d.jts == d.jds && j == d.jts && oyi;
  const bool oye = A.c.oye && d.jte == d.jde && j == d.jte - 1 && oyi;
  const bool tv = (i >= P.ivs && i <= P.ive && j >= P.jvs && j <= P.jve);
  if (!(ty || tx || oxs || oxe || oys || oye || tv)) return;
  const int ip = std::min(P.imax, i), im = std::max(P.imin, i - 1);
  for (int k = d.kts; k <= A.ktf; ++k) {
    long ik = x3(i, k, j);
    float t = A.tend[ik];
    if (ty) {
      float mrdy = M2(msfux, i, j) * A.rdy;
      t = t - mrdy * (u_fy(A, P, i, k, j + 1) - u_fy(A, P, i, k, j));
    }
    if (tx) {
      float mrdx = M2(msfux, i, j) * A.rdx;
      t = t - mrdx * (u_fx(A, P, i + 1, k, j) - u_fx(A, P, i, k, j));
    }
    if (oxs) {
      float ub = fminf(RU(i, k, j) - CB * (KK(c1, k) * M2(mut, i, j) + KK(c2, k)), 0.f);
      t = t - A.rdx * ub * (QO(i + 1, k, j) - QO(i, k, j));
    }
    if (oxe) {
      float ub = fmaxf(RU(i, k, j) + CB * (KK(c1, k) * M2(mut, i - 1, j) + KK(c2, k)), 0.f);
      t = t - A.rdx * ub * (QO(i, k, j) - QO(i - 1, k, j));
    }
    if (oys) {
      float mrdy = M2(msfux, i, j) * A.rdy;
      float vw = 0.5f * (RV(ip, k, j) + RV(im, k, j));
      float vb = fminf(vw, 0.f);
      float dvm = RV(ip, k, j + 1) - RV(ip, k, j);
      float dvp = RV(im, k, j + 1) - RV(im, k, j);
      t = t - mrdy * (vb * (QO(i, k, j + 1) - QO(i, k, j)) + 0.5f * Q(i, k, j) * (dvm + dvp));
    }
    if (oye) {  // row jte-1, velocities at jte
      int jt = d.jte;
      float mrdy = M2(msfux, i, j) * A.rdy;
      float vw = 0.5f * (RV(ip, k, jt) + RV(im, k, jt));
      float vb = fmaxf(vw, 0.f);
      float dvm = RV(ip, k, jt) - RV(ip, k, jt - 1);
      float dvp = RV(im, k, jt) - RV(im, k, jt - 1);
      t = t - mrdy * (vb * (QO(i, k, j) - QO(i, k, j - 1)) + 0.5f * Q(i, k, j) * (dvm + dvp));
    }
    if (tv) t = t - KK(rdz, k) * (u_vf(A, i, k + 1, j) - u_vf(A, i, k, j));
    A.tend[ik] = t;
  }
}

// =======================================================================================
// advect_v
// =======================================================================================
struct VPar {
  int dxs, dxe;
  int iys, iye, js, je, jsf, jef;              // y pass
  int ixs, ixe, ixsf, ixef, jxs, jxe;          // x pass
  int jox_s, jox_e, jmin, jmax;                // open x block
  int ivs, ive, jvs, jve;                      // vertical
};

__device__ bool v_fy_branch(const Adv &A, const VPar &P, int i, int k, int j, float &f) {
  Idx3 x3(A.d);
  const wrf_dims &d = A.d;
  if (j >= P.jsf && j <= P.jef) {
    float vel = 0.5f * (RV(i, k, j) + RV(i, k, j - 1));
    f = vel * f5(Q(i, k, j - 3), Q(i, k, j - 2), Q(i, k, j - 1), Q(i, k, j), Q(i, k, j + 1),
                 Q(i, k, j + 2), vel, A.sts);
  } else if (j == d.jds + 1) {
    float vb = Q(i, k, j - 1);
    if (A.c.spec && Q(i, k, j) < 0.f) vb = Q(i, k, j);
    f = 0.25f * (RV(i, k, j) + RV(i, k, j - 1)) * (Q(i, k, j) + vb);
  } else if (j == d.jds + 2) {
    float vel = 0.5f * (RV(i, k, j) + RV(i, k, j - 1));
    f = vel * f3(Q(i, k, j - 2), Q(i, k, j - 1), Q(i, k, j), Q(i, k, j + 1), vel, A.sts);
  } else if (j == d.jde) {
    float vb = Q(i, k, j);
    if (A.c.spec && Q(i, k, j - 1) > 0.f) vb = Q(i, k, j - 1);
    f = 0.25f * (RV(i, k, j) + RV(i, k, j - 1)) * (vb + Q(i, k, j - 1));
  } else if (j == d.jde - 1) {
    float vel = 0.5f * (RV(i, k, j) + RV(i, k, j - 1));
    f = vel * f3(Q(i, k, j - 2), Q(i, k, j - 1), Q(i, k, j), Q(i, k, j + 1), vel, A.sts);
  } else {
    return false;
  }
  return true;
}
__device__ float v_fy(const Adv &A, const VPar &P, int i, int k, int j) {
  float f;
  for (int jj = j; jj >= P.js; jj -= 2)
    if (v_fy_branch(A, P, i, k, jj, f)) return f;
  return 0.f;
}
__device__ float v_fx(const Adv &A, const VPar &P, int i, int k, int j) {
  Idx3 x3(A.d);
  const wrf_dims &d = A.d;
  if (P.dxe && i >= P.ixef + 1 && i <= P.ixe + 1) {
    if (i == d.ide - 2) {  // the i==ide-1 test comes first in Fortran, but they are exclusive
      float vel = 0.5f * (RU(i, k, j) + RU(i, k, j - 1));
      return vel * f3(Q(i - 2, k, j), Q(i - 1, k, j), Q(i, k, j), Q(i + 1, k, j), vel, A.sts);
    }
    if (i == d.ide - 1) {
      int ie1 = P.ixe + 1;
      return 0.25f * (RU(ie1, k, j) + RU(ie1, k, j - 1)) * (Q(ie1, k, j) + Q(P.ixe, k, j));
    }
  }
  if (P.dxs && i >= P.ixs && i <= P.ixsf - 1) {
    if (i == d.ids + 2) {
      float vel = 0.5f * (RU(i, k, j) + RU(i, k, j - 1));
      return vel * f3(Q(i - 2, k, j), Q(i - 1, k, j), Q(i, k, j), Q(i + 1, k, j), vel, A.sts);
    }
    if (i == d.ids + 1)
      return 0.25f * (RU(i, k, j) + RU(i, k, j - 1)) * (Q(i, k, j) + Q(i - 1, k, j));
  }
  if (i >= P.ixsf && i <= P.ixef) {
    float vel = 0.5f * (RU(i, k, j) + RU(i, k, j - 1));
    return vel * f5(Q(i - 3, k, j), Q(i - 2, k, j), Q(i - 1, k, j), Q(i, k, j), Q(i + 1, k, j),
                    Q(i + 2, k, j), vel, A.sts);
  }
  return 0.f;
}
__device__ float v_vf(const Adv &A, int i, int k, int j) {
  Idx3 x3(A.d);
  const int kts = A.d.kts, ktf = A.ktf;
  if (k == ktf || k == kts + 1)
    return 0.5f * (ROM(i, k, j) + ROM(i, k, j - 1)) *
           (KK(fzm, k) * Q(i, k, j) + KK(fzp, k) * Q(i, k - 1, j));
  if (k >= kts + 2 && k <= ktf - 1) {
    float vel = 0.5f * (ROM(i, k, j) + ROM(i, k, j - 1));
    return vel * f3(Q(i, k - 2, j), Q(i, k - 1, j), Q(i, k, j), Q(i, k + 1, j), -vel, A.sts);
  }
  return 0.f;
}

__global__ void k_advect_v(Adv A, VPar P) {
  const wrf_dims &d = A.d;
  int i = d.its + blockIdx.x * blockDim.x + threadIdx.x;
  int j = d.jts + blockIdx.y * blockDim.y + threadIdx.y;
  if (i > d.ite || j > d.jte) return;
  Idx3 x3(d);
  Idx2 x2(d);
  const int itf = std::min(d.ite, d.ide - 1);
  const bool ty = (i >= P.iys && i <= P.iye && j >= P.js && j <= P.je);
  const bool tx = (i >= P.ixs && i <= P.ixe && j >= P.jxs && j <= P.jxe);
  const bool oys = A.c.oys && d.jts == d.jds && j == d.jts && i <= itf;
  const bool oye = A.c.oye && d.jte == d.jde && j == d.jte && i <= itf;
  const bool oxj = (j >= P.jox_s && j <= P.jox_e);
  const bool oxs = A.c.oxs && d.its == d.ids && i == d.its && oxj;
  const bool oxe = A.c.oxe && d.ite == d.ide && i == d.ite - 1 && oxj;
  const bool tv = (i >= P.ivs && i <= P.ive && j >= P.jvs && j <= P.jve);
  if (!(ty || tx || oys || oye || oxs || oxe || tv)) return;
  const int jp = std::min(P.jmax, j), jm = std::max(P.jmin, j - 1);
  for (int k = d.kts; k <= A.ktf; ++k) {
    long ik = x3(i, k, j);
    float t = A.tend[ik];
    if (ty) {
      float mrdy = M2(msfvy, i, j) * A.rdy;
      t = t - mrdy * (v_fy(A, P, i, k, j + 1) - v_fy(A, P, i, k, j));
    }
    if (tx) {
      float mrdx = M2(msfvy, i, j) * A.rdx;
      t = t - mrdx * (v_fx(A, P, i + 1, k, j) - v_fx(A, P, i, k, j));
    }
    if (oys) {
      float vb = fminf(RV(i, k, j) - CB * (KK(c1, k) * M2(mut, i, j) + KK(c2, k)), 0.f);
      t = t - A.rdy * vb * (QO(i, k, j + 1) - QO(i, k, j));
    }
    if (oye) {
      float vb = fmaxf(RV(i, k, j) + CB * (KK(c1, k) * M2(mut, i, j - 1) + KK(c2, k)), 0.f);
      t = t - A.rdy * vb * (QO(i, k, j) - QO(i, k, j - 1));
    }
    if (oxs) {
      float mrdx = M2(msfvy, i, j) * A.rdx;
      float uw = 0.5f * (RU(i, k, jp) + RU(i, k, jm));
      float ub = fminf(uw, 0.f);
      float dup = RU(i + 1, k, jp) - RU(i, k, jp);
      float dum = RU(i + 1, k, jm) - RU(i, k, jm);
      t = t - mrdx * (ub * (QO(i + 1, k, j) - QO(i, k, j)) + 0.5f * Q(i, k, j) * (dup + dum));
    }
    if (oxe) {  // column ite-1, velocities at ite
      int it = d.ite;
      float mrdx = M2(msfvy, i, j) * A.rdx;
      float uw = 0.5f * (RU(it, k, jp) + RU(it, k, jm));
      float ub = fmaxf(uw, 0.f);
      float dup = RU(it, k, jp) - RU(it - 1, k, jp);
      float dum = RU(it, k, jm) - RU(it - 1, k, jm);
      t = t - mrdx * (ub * (QO(i, k, j) - QO(i - 1, k, j)) + 0.5f * Q(i, k, j) * (dup + dum));
    }
    if (tv)
      t = t - (M2(msfvy, i, j) / M2(msfvx, i, j)) * KK(rdz, k) *
                  (v_vf(A, i, k + 1, j) - v_vf(A, i, k, j));
    A.tend[ik] = t;
  }
}

// =======================================================================================
// advect_scalar (W=false) and advect_w (W=true): same horizontal structure, w is on full
// levels (k = kts+1..ktf+1) with interpolated mass fluxes.
// =======================================================================================
struct SPar {
  int dxs, dxe;
  int iys, iye, js, je, jsf, jef;      // y pass
  int ixs, ixe, ixsf, ixef, jxs, jxe;  // x pass
};

template <bool W> __device__ inline float s_velx(const Adv &A, const Idx3 &x3, int i, int k, int j) {
  if (!W) return RU(i, k, j);
  if (k == A.ktf + 1)
    return (2.f - KK(fzm, k - 1)) * RU(i, k - 1, j) - KK(fzp, k - 1) * RU(i, k - 2, j);
  return KK(fzm, k) * RU(i, k, j) + KK(fzp, k) * RU(i, k - 1, j);
}
template <bool W> __device__ inline float s_vely(const Adv &A, const Idx3 &x3, int i, int k, int j) {
  if (!W) return RV(i, k, j);
  if (k == A.ktf + 1)
    return (2.f - KK(fzm, k - 1)) * RV(i, k - 1, j) - KK(fzp, k - 1) * RV(i, k - 2, j);
  return KK(fzm, k) * RV(i, k, j) + KK(fzp, k) * RV(i, k - 1, j);
}

template <bool W>
__device__ bool s_fy_branch(const Adv &A, const SPar &P, int i, int k, int j, float &f) {
  Idx3 x3(A.d);
  const wrf_dims &d = A.d;
  if (j >= P.jsf && j <= P.jef) {
    float vel = s_vely<W>(A, x3, i, k, j);
    f = vel * f5(Q(i, k, j - 3), Q(i, k, j - 2), Q(i, k, j - 1), Q(i, k, j), Q(i, k, j + 1),
                 Q(i, k, j + 2), vel, A.sts);
  } else if (j == d.jds + 1 || (j != d.jds + 2 && j == d.jde - 1)) {  // Fortran branch order
    f = 0.5f * s_vely<W>(A, x3, i, k, j) * (Q(i, k, j) + Q(i, k, j - 1));
  } else if (j == d.jds + 2 || j == d.jde - 2) {
    float vel = s_vely<W>(A, x3, i, k, j);
    f = vel * f3(Q(i, k, j - 2), Q(i, k, j - 1), Q(i, k, j), Q(i, k, j + 1), vel, A.sts);
  } else {
    return false;
  }
  return true;
}
template <bool W> __device__ float s_fy(const Adv &A, const SPar &P, int i, int k, int j) {
  float f;
  for (int jj = j; jj >= P.js; jj -= 2)
    if (s_fy_branch<W>(A, P, i, k, jj, f)) return f;
  return 0.f;
}
template <bool W> __device__ float s_fx(const Adv &A, const SPar &P, int i, int k, int j) {
  Idx3 x3(A.d);
  const wrf_dims &d = A.d;
  if (P.dxe && i >= P.ixef + 1 && i <= P.ixe + 1) {
    if (i == d.ide - 2) {
      float vel = s_velx<W>(A, x3, i, k, j);
      return vel * f3(Q(i - 2, k, j), Q(i - 1, k, j), Q(i, k, j), Q(i + 1, k, j), vel, A.sts);
    }
    if (i == d.ide - 1) return 0.5f * s_velx<W>(A, x3, i, k, j) * (Q(i, k, j) + Q(i - 1, k, j));
  }
  if (P.dxs && i >= P.ixs && i <= P.ixsf - 1) {
    if (i == d.ids + 2) {
      float vel = s_velx<W>(A, x3, i, k, j);
      return vel * f3(Q(i - 2, k, j), Q(i - 1, k, j), Q(i, k, j), Q(i + 1, k, j), vel, A.sts);
    }
    if (i == d.ids + 1) return 0.5f * s_velx<W>(A, x3, i, k, j) * (Q(i, k, j) + Q(i - 1, k, j));
  }
  if (i >= P.ixsf && i <= P.ixef) {
    float vel = s_velx<W>(A, x3, i, k, j);
    return vel * f5(Q(i - 3, k, j), Q(i - 2, k, j), Q(i - 1, k, j), Q(i, k, j), Q(i + 1, k, j),
                    Q(i + 2, k, j), vel, A.sts);
  }
  return 0.f;
}
// vertical fluxes: scalar on w levels k=kts+1..ktf; w on mass levels
__device__ float sc_vf(const Adv &A, int i, int k, int j) {
  Idx3 x3(A.d);
  const int kts = A.d.kts, ktf = A.ktf;
  if (k == ktf || k == kts + 1)
    return ROM(i, k, j) * (KK(fzm, k) * Q(i, k, j) + KK(fzp, k) * Q(i, k - 1, j));
  if (k >= kts + 2 && k <= ktf - 1) {
    float vel = ROM(i, k, j);
    return vel * f3(Q(i, k - 2, j), Q(i, k - 1, j), Q(i, k, j), Q(i, k + 1, j), -vel, A.sts);
  }
  return 0.f;
}
__device__ float w_vf(const Adv &A, int i, int k, int j) {
  Idx3 x3(A.d);
  const int kts = A.d.kts, ktf = A.ktf;
  if (k == ktf + 1 || k == kts + 1)
    return 0.25f * (ROM(i, k, j) + ROM(i, k - 1, j)) * (Q(i, k, j) + Q(i, k - 1, j));
  if (k >= kts + 2 && k <= ktf) {
    float vel = 0.5f * (ROM(i, k, j) + ROM(i, k - 1, j));
    return vel * f3(Q(i, k - 2, j), Q(i, k - 1, j), Q(i, k, j), Q(i, k + 1, j), -vel, A.sts);
  }
  return 0.f;
}

// open-boundary inflow terms: scalar (W=false) and w (W=true)
template <bool W>
__device__ inline float s_open_x(const Adv &A, const Idx3 &x3, int is, int k, int j, bool west,
                                 int i_end) {
  // west: point its, faces its/its+1; east: point i_end (=ide-1), faces ite-1/ite
  const wrf_dims &d = A.d;
  float uw, du;
  if (!W) {
    if (west) {
      uw = 0.5f * (RU(d.its, k, j) + RU(d.its + 1, k, j));
      du = RU(d.its + 1, k, j) - RU(d.its, k, j);
    } else {
      uw = 0.5f * (RU(d.ite - 1, k, j) + RU(d.ite, k, j));
      du = RU(d.ite, k, j) - RU(d.ite - 1, k, j);
    }
  } else {
    int a = west ? d.its : d.ite - 1, b = west ? d.its + 1 : d.ite;
    if (k <= A.ktf) {
      uw = 0.5f * (KK(fzm, k) * (RU(a, k, j) + RU(b, k, j)) + KK(fzp, k) * (RU(a, k - 1, j) + RU(b, k - 1, j)));
      du = KK(fzm, k) * (RU(b, k, j) - RU(a, k, j)) + KK(fzp, k) * (RU(b, k - 1, j) - RU(a, k - 1, j));
    } else {
      uw = 0.5f * ((2.f - KK(fzm, k - 1)) * (RU(a, k - 1, j) + RU(b, k - 1, j)) -
                   KK(fzp, k - 1) * (RU(a, k - 2, j) + RU(b, k - 2, j)));
      du = (2.f - KK(fzm, k - 1)) * (RU(b, k - 1, j) - RU(a, k - 1, j)) -
           KK(fzp, k - 1) * (RU(b, k - 2, j) - RU(a, k - 2, j));
    }
  }
  if (west) {
    float ub = fminf(uw, 0.f);
    return A.rdx * (ub * (QO(is + 1, k, j) - QO(is, k, j)) + Q(is, k, j) * du);
  } else {
    float ub = fmaxf(uw, 0.f);
    return A.rdx * (ub * (QO(i_end, k, j) - QO(i_end - 1, k, j)) + Q(i_end, k, j) * du);
  }
}
template <bool W>
__device__ inline float s_open_y(const Adv &A, const Idx3 &x3, int i, int k, bool south,
                                 int j_end) {
  const wrf_dims &d = A.d;
  int a = south ? d.jts : d.jte - 1, b = south ? d.jts + 1 : d.jte;
  float vw, dv;
  if (!W) {
    vw = 0.5f * (RV(i, k, a) + RV(i, k, b));
    dv = RV(i, k, b) - RV(i, k, a);
  } else if (k <= A.ktf) {
    vw = 0.5f * (KK(fzm, k) * (RV(i, k, a) + RV(i, k, b)) + KK(fzp, k) * (RV(i, k - 1, a) + RV(i, k - 1, b)));
    dv = KK(fzm, k) * (RV(i, k, b) - RV(i, k, a)) + KK(fzp, k) * (RV(i, k - 1, b) - RV(i, k - 1, a));
  } else {
    vw = 0.5f * ((2.f - KK(fzm, k - 1)) * (RV(i, k - 1, a) + RV(i, k - 1, b)) -
                 KK(fzp, k - 1) * (RV(i, k - 2, a) + RV(i, k - 2, b)));
    dv = (2.f - KK(fzm, k - 1)) * (RV(i, k - 1, b) - RV(i, k - 1, a)) -
         KK(fzp, k - 1) * (RV(i, k - 2, b) - RV(i, k - 2, a));
  }
  if (south) {
    float vb = fminf(vw, 0.f);
    return A.rdy * (vb * (QO(i, k, d.jts + 1) - QO(i, k, d.jts)) + Q(i, k, d.jts) * dv);
  } else {
    float vb = fmaxf(vw, 0.f);
    return A.rdy * (vb * (QO(i, k, j_end) - QO(i, k, j_end - 1)) + Q(i, k, j_end) * dv);
  }
}

template <bool W> __global__ void k_advect_s(Adv A, SPar P) {
  const wrf_dims &d = A.d;
  int i = d.its + blockIdx.x * blockDim.x + threadIdx.x;
  int j = d.jts + blockIdx.y * blockDim.y + threadIdx.y;
  const int itf = std::min(d.ite, d.ide - 1), jtf = std::min(d.jte, d.jde - 1);
  if (i > itf || j > jtf) return;  // every term of these routines is on mass columns
  Idx3 x3(d);
  Idx2 x2(d);
  const bool ty = (i >= P.iys && i <= P.iye && j >= P.js && j <= P.je);
  const bool tx = (i >= P.ixs && i <= P.ixe && j >= P.jxs && j <= P.jxe);
  const bool oxs = A.c.oxs && d.its == d.ids && i == d.its;
  const bool oxe = A.c.oxe && d.ite == d.ide && i == itf;
  const bool oys = A.c.oys && d.jts == d.jds && j == d.jts;
  const bool oye = A.c.oye && d.jte == d.jde && j == jtf;
  const int kh0 = W ? d.kts + 1 : d.kts, kh1 = W ? A.ktf + 1 : A.ktf;
  for (int k = (W ? d.kts + 1 : d.kts); k <= kh1; ++k) {
    long ik = x3(i, k, j);
    float t = A.tend[ik];
    const bool kh = k >= kh0;
    if (ty && kh) {
      float mrdy = M2(msftx, i, j) * A.rdy;
      t = t - mrdy * (s_fy<W>(A, P, i, k, j + 1) - s_fy<W>(A, P, i, k, j));
    }
    if (tx && kh) {
      float mrdx = M2(msftx, i, j) * A.rdx;
      t = t - mrdx * (s_fx<W>(A, P, i + 1, k, j) - s_fx<W>(A, P, i, k, j));
    }
    if (oxs) t = t - s_open_x<W>(A, x3, i, k, j, true, itf);
    if (oxe) t = t - s_open_x<W>(A, x3, i, k, j, false, itf);
    if (oys) t = t - s_open_y<W>(A, x3, i, k, true, jtf);
    if (oye) t = t - s_open_y<W>(A, x3, i, k, false, jtf);
    if (!W) {
      t = t - KK(rdz, k) * (sc_vf(A, i, k + 1, j) - sc_vf(A, i, k, j));
    } else if (k <= A.ktf) {
      t = t - KK(rdz, k) * (w_vf(A, i, k + 1, j) - w_vf(A, i, k, j));
    } else {
      t = t + 2.f * KK(rdz, k - 1) * (w_vf(A, i, k, j));
    }
    A.tend[ik] = t;
  }
}

// ---------------------------------------------------------------------------------------
// host helpers
// ---------------------------------------------------------------------------------------
Cfg make_cfg(const int *cfl) {
  // order must match the config_flags list of the advect_* specs
  Cfg c;
  c.px = cfl[0]; c.py = cfl[1]; c.sxs = cfl[2]; c.sxe = cfl[3]; c.sys = cfl[4]; c.sye = cfl[5];
  c.oxs = cfl[6]; c.oxe = cfl[7]; c.oys = cfl[8]; c.oye = cfl[9];
  c.spec = (cfl[10] || cfl[11]) ? 1 : 0;
  return c;
}

Adv make_adv(const float *q, const float *q_old, float *tend, const float *ru, const float *rv,
             const float *rom, const float *c1, const float *c2, const float *mut,
             const int *time_step, const float *msfux, const float *msfuy, const float *msfvx,
             const float *msfvy, const float *msftx, const float *msfty, const float *fzm,
             const float *fzp, const float *rdx, const float *rdy, const float *rdz,
             const int *cfl, const wrf_dims *dp) {
  Adv A;
  A.q = DEV(const float, q); A.q_old = DEV(const float, q_old); A.tend = DEV(float, tend);
  A.ru = DEV(const float, ru); A.rv = DEV(const float, rv); A.rom = DEV(const float, rom);
  A.c1 = DEV(const float, c1); A.c2 = DEV(const float, c2); A.mut = DEV(const float, mut);
  A.msfux = DEV(const float, msfux); A.msfuy = DEV(const float, msfuy);
  A.msfvx = DEV(const float, msfvx); A.msfvy = DEV(const float, msfvy);
  A.msftx = DEV(const float, msftx); A.msfty = DEV(const float, msfty);
  A.fzm = DEV(const float, fzm); A.fzp = DEV(const float, fzp); A.rdz = DEV(const float, rdz);
  A.rdx = *rdx; A.rdy = *rdy;
  A.sts = (*time_step >= 0) ? 1 : -1;
  A.c = make_cfg(cfl);
  A.d = *dp;
  A.ktf = std::min(A.d.kte, A.d.kde - 1);
  return A;
}

void launch_tile(void (*kern)(Adv, UPar), const Adv &A, const UPar &P) {
  hipLaunchKernelGGL(kern, wrf_grid2d(A.d.its, A.d.ite, A.d.jts, A.d.jte), wrf_block2d(), 0,
                     wrf_gpu_stream(), A, P);
  WRF_KERNEL_POST();
}

}  // namespace

// =======================================================================================
// launchers
// =======================================================================================
void advect_u_hip(const float *u, const float *u_old, float *tendency, const float *ru,
                  const float *rv, const float *rom, const float *c1, const float *c2,
                  const float *mut, const int *time_step, const float *msfux, const float *msfuy,
                  const float *msfvx, const float *msfvy, const float *msftx, const float *msfty,
                  const float *fzm, const float *fzp, const float *rdx, const float *rdy,
                  const float *rdzw, const int *cfl, const wrf_dims *dp) {
  Adv A = make_adv(u, u_old, tendency, ru, rv, rom, c1, c2, mut, time_step, msfux, msfuy, msfvx,
                   msfvy, msftx, msfty, fzm, fzp, rdx, rdy, rdzw, cfl, dp);
  const wrf_dims &d = A.d;
  const Cfg &c = A.c;
  UPar P;
  bool dxs = !(c.px || c.sxs || d.its > d.ids + 3), dxe = !(c.px || c.sxe || d.ite < d.ide - 2);
  bool dys = !(c.py || c.sys || d.jts > d.jds + 3), dye = !(c.py || c.sye || d.jte < d.jde - 4);
  P.dxs = dxs; P.dxe = dxe;
  // y pass
  P.iys = d.its; P.iye = d.ite;
  if (c.oxs || c.spec) P.iys = std::max(d.ids + 1, d.its);
  if (c.oxe || c.spec) P.iye = std::min(d.ide - 1, d.ite);
  if (c.px) { P.iys = d.its; P.iye = d.ite; }
  P.js = d.jts; P.je = std::min(d.jte, d.jde - 1);
  P.jsf = P.js; P.jef = P.je + 1;
  if (dys) { P.js = std::max(d.jts, d.jds + 1); P.jsf = d.jds + 3; }
  if (dye) { P.je = std::min(d.jte, d.jde - 2); P.jef = d.jde - 3; }
  // x pass
  P.ixs = d.its; P.ixe = d.ite; P.jxs = d.jts; P.jxe = std::min(d.jte, d.jde - 1);
  P.ixsf = P.ixs; P.ixef = P.ixe + 1;
  if (dxs) { P.ixs = std::max(d.ids + 1, d.its); P.ixsf = d.ids + 3; }
  if (dxe) { P.ixe = std::min(d.ide - 1, d.ite); P.ixef = d.ide - 2; }
  // open y block
  P.ioys = d.its; P.ioye = std::min(d.ite, d.ide); P.imin = d.ids; P.imax = d.ide - 1;
  if (c.oxs) P.ioys = std::max(d.ids + 1, d.its);
  if (c.oxe) P.ioye = std::min(d.ite, d.ide - 1);
  // vertical (note: the Fortran uses open_ys/open_ye here)
  P.ivs = d.its; P.ive = d.ite; P.jvs = d.jts; P.jve = std::min(d.jte, d.jde - 1);
  if (c.oys || c.spec) P.ivs = std::max(d.ids + 1, d.its);
  if (c.oye || c.spec) P.ive = std::min(d.ide - 1, d.ite);
  if (c.px) { P.ivs = d.its; P.ive = d.ite; }
  if (d.ite < d.its || d.jte < d.jts) return;
  launch_tile(k_advect_u, A, P);
}

void advect_v_hip(const float *v, const float *v_old, float *tendency, const float *ru,
                  const float *rv, const float *rom, const float *c1, const float *c2,
                  const float *mut, const int *time_step, const float *msfux, const float *msfuy,
                  const float *msfvx, const float *msfvy, const float *msftx, const float *msfty,
                  const float *fzm, const float *fzp, const float *rdx, const float *rdy,
                  const float *rdzw, const int *cfl, const wrf_dims *dp) {
  Adv A = make_adv(v, v_old, tendency, ru, rv, rom, c1, c2, mut, time_step, msfux, msfuy, msfvx,
                   msfvy, msftx, msfty, fzm, fzp, rdx, rdy, rdzw, cfl, dp);
  const wrf_dims &d = A.d;
  const Cfg &c = A.c;
  VPar P;
  bool dxs = !(c.px || c.sxs || d.its > d.ids + 3), dxe = !(c.px || c.sxe || d.ite < d.ide - 3);
  bool dys = !(c.py || c.sys || d.jts > d.jds + 3), dye = !(c.py || c.sye || d.jte < d.jde - 3);
  P.dxs = dxs; P.dxe = dxe;
  // y pass
  P.iys = d.its; P.iye = std::min(d.ite, d.ide - 1);
  P.js = d.jts; P.je = d.jte; P.jsf = P.js; P.jef = P.je + 1;
  if (dys) { P.js = std::max(d.jts, d.jds + 1); P.jsf = d.jds + 3; }
  if (dye) { P.je = std::min(d.jte, d.jde - 1); P.jef = d.jde - 2; }
  // x pass
  P.ixs = d.its; P.ixe = std::min(d.ite, d.ide - 1); P.jxs = d.jts; P.jxe = d.jte;
  if (c.oys || c.spec) P.jxs = std::max(d.jds + 1, d.jts);
  if (c.oye || c.spec) P.jxe = std::min(d.jde - 1, d.jte);
  P.ixsf = P.ixs; P.ixef = P.ixe + 1;
  if (dxs) { P.ixs = std::max(d.ids + 1, d.its); P.ixsf = std::min(P.ixs + 2, d.ids + 3); }
  if (dxe) { P.ixe = std::min(d.ide - 2, d.ite); P.ixef = d.ide - 3; }
  // open x block
  P.jox_s = d.jts; P.jox_e = std::min(d.jte, d.jde); P.jmin = d.jds; P.jmax = d.jde - 1;
  if (c.oys) P.jox_s = std::max(d.jds + 1, d.jts);
  if (c.oye) P.jox_e = std::min(d.jte, d.jde - 1);
  // vertical
  P.ivs = d.its; P.ive = std::min(d.ite, d.ide - 1); P.jvs = d.jts; P.jve = d.jte;
  // no vertical v tendencies on the N/S boundary rows
  if (c.oys || c.spec) P.jvs = std::max(d.jds + 1, d.jts);
  if (c.oye || c.spec) P.jve = std::min(d.jde - 1, d.jte);
  if (d.ite < d.its || d.jte < d.jts) return;
  hipLaunchKernelGGL(k_advect_v, wrf_grid2d(d.its, d.ite, d.jts, d.jte), wrf_block2d(), 0,
                     wrf_gpu_stream(), A, P);
  WRF_KERNEL_POST();
}

namespace {
SPar make_spar(const Adv &A) {
  const wrf_dims &d = A.d;
  const Cfg &c = A.c;
  SPar P;
  bool dxs = !(c.px || c.sxs || d.its > d.ids + 3), dxe = !(c.px || c.sxe || d.ite < d.ide - 3);
  bool dys = !(c.py || c.sys || d.jts > d.jds + 3), dye = !(c.py || c.sye || d.jte < d.jde - 4);
  P.dxs = dxs; P.dxe = dxe;
  P.iys = d.its; P.iye = std::min(d.ite, d.ide - 1);
  P.js = d.jts; P.je = std::min(d.jte, d.jde - 1); P.jsf = P.js; P.jef = P.je + 1;
  if (dys) { P.js = std::max(d.jts, d.jds + 1); P.jsf = d.jds + 3; }
  if (dye) { P.je = std::min(d.jte, d.jde - 2); P.jef = d.jde - 3; }
  P.ixs = d.its; P.ixe = std::min(d.ite, d.ide - 1); P.jxs = d.jts; P.jxe = std::min(d.jte, d.jde - 1);
  P.ixsf = P.ixs; P.ixef = P.ixe + 1;
  if (dxs) { P.ixs = std::max(d.ids + 1, d.its); P.ixsf = std::min(P.ixs + 2, d.ids + 3); }
  if (dxe) { P.ixe = std::min(d.ide - 2, d.ite); P.ixef = d.ide - 3; }
  return P;
}
}  // namespace

void advect_scalar_hip(const float *field, const float *field_old, float *tendency,
                       const float *ru, const float *rv, const float *rom, const float *c1,
                       const float *c2, const float *mut, const int *time_step,
                       const float *msfux, const float *msfuy, const float *msfvx,
                       const float *msfvy, const float *msftx, const float *msfty,
                       const float *fzm, const float *fzp, const float *rdx, const float *rdy,
                       const float *rdzw, const int *cfl, const wrf_dims *dp) {
  Adv A = make_adv(field, field_old, tendency, ru, rv, rom, c1, c2, mut, time_step, msfux, msfuy,
                   msfvx, msfvy, msftx, msfty, fzm, fzp, rdx, rdy, rdzw, cfl, dp);
  SPar P = make_spar(A);
  const wrf_dims &d = A.d;
  int itf = std::min(d.ite, d.ide - 1), jtf = std::min(d.jte, d.jde - 1);
  if (itf < d.its || jtf < d.jts) return;
  hipLaunchKernelGGL(k_advect_s<false>, wrf_grid2d(d.its, itf, d.jts, jtf), wrf_block2d(), 0,
                     wrf_gpu_stream(), A, P);
  WRF_KERNEL_POST();
}

void advect_w_hip(const float *w, const float *w_old, float *tendency, const float *ru,
                  const float *rv, const float *rom, const float *c1, const float *c2,
                  const float *mut, const int *time_step, const float *msfux, const float *msfuy,
                  const float *msfvx, const float *msfvy, const float *msftx, const float *msfty,
                  const float *fzm, const float *fzp, const float *rdx, const float *rdy,
                  const float *rdzu, const int *cfl, const wrf_dims *dp) {
  Adv A = make_adv(w, w_old, tendency, ru, rv, rom, c1, c2, mut, time_step, msfux, msfuy, msfvx,
                   msfvy, msftx, msfty, fzm, fzp, rdx, rdy, rdzu, cfl, dp);
  SPar P = make_spar(A);
  const wrf_dims &d = A.d;
  int itf = std::min(d.ite, d.ide - 1), jtf = std::min(d.jte, d.jde - 1);
  if (itf < d.its || jtf < d.jts) return;
  hipLaunchKernelGGL(k_advect_s<true>, wrf_grid2d(d.its, itf, d.jts, jtf), wrf_block2d(), 0,
                     wrf_gpu_stream(), A, P);
  WRF_KERNEL_POST();
}

// =======================================================================================
// advect_scalar_pd (positive-definite flux limiter)
// =======================================================================================
namespace {
struct PD {
  Adv A;
  const float *mub, *mu_old;
  float *fqx, *fqy, *fqz, *fqxl, *fqyl, *fqzl, *scl, *h_tend, *z_tend;
  float dt;
  int tenddec;
  int dxs, dxe, dys, dye;
  // flux ranges
  int yis, yie, yjs, yje, yjsf, yjef;              // y fluxes: j = yjs..yje+1
  int xis, xie, xisf, xief, xjs, xje;              // x fluxes
  int zis, zie, zjs, zje;                          // z fluxes
  int lis, lie, ljs, lje;                          // limiter cells
  int txs, txe, tys, tye;                          // tendency x i-range, y j-range
};

#define FQ(a, i, k, j) P.a[x3(i, k, j)]

__global__ void k_pd_flux(PD P, int i0, int i1, int j0, int j1) {
  const Adv &A = P.A;
  const wrf_dims &d = A.d;
  int i = i0 + blockIdx.x * blockDim.x + threadIdx.x;
  int j = j0 + blockIdx.y * blockDim.y + threadIdx.y;
  if (i > i1 || j > j1) return;
  Idx3 x3(d);
  Idx2 x2(d);
  const int kts = d.kts, ktf = A.ktf, sts = A.sts;
  const float dt = P.dt;
  // ---- y fluxes at (i,j), j = yjs..yje+1 ----
  if (i >= P.yis && i <= P.yie && j >= P.yjs && j <= P.yje + 1) {
    int br = 0;  // 1 full, 2 second order, 3 third order
    if (j >= P.yjsf && j <= P.yjef) br = 1;
    else if (j == d.jds + 1) br = 2;
    else if (j == d.jds + 2) br = 3;
    else if (j == d.jde - 1) br = 2;
    else if (j == d.jde - 2) br = 3;
    if (br)
      for (int k = kts; k <= ktf; ++k) {
        float dy = 2.f / (M2(msftx, i, j) + M2(msftx, i, j - 1)) / A.rdy;
        float mu = 0.5f * ((KK(c1, k) * M2(mut, i, j) + KK(c2, k)) + (KK(c1, k) * M2(mut, i, j - 1) + KK(c2, k)));
        float vel = RV(i, k, j);
        float cr = vel * dt / dy / mu;
        float fl = mu * (dy / dt) * fup(QO(i, k, j - 1), QO(i, k, j), cr);
        float f;
        if (br == 1)
          f = vel * f5p(Q(i, k, j - 3), Q(i, k, j - 2), Q(i, k, j - 1), Q(i, k, j), Q(i, k, j + 1), Q(i, k, j + 2), vel, sts);
        else if (br == 2)
          f = 0.5f * RV(i, k, j) * (Q(i, k, j) + Q(i, k, j - 1));
        else
          f = vel * f3p(Q(i, k, j - 2), Q(i, k, j - 1), Q(i, k, j), Q(i, k, j + 1), vel, sts);
        FQ(fqyl, i, k, j) = fl;
        FQ(fqy, i, k, j) = f - fl;
      }
  }
  // ---- x fluxes at (i,j) ----
  if (j >= P.xjs && j <= P.xje) {
    int br = 0;
    bool second_s = false;
    if (P.dxe && i >= P.xief + 1 && i <= P.xie + 1 && (i == d.ide - 1 || i == d.ide - 2))
      br = (i == d.ide - 2) ? 3 : 2;
    else if (P.dxs && i >= P.xis && i <= P.xisf - 1 && (i == d.ids + 1 || i == d.ids + 2)) {
      br = (i == d.ids + 2) ? 3 : 2;
      second_s = (br == 2);
    } else if (i >= P.xisf && i <= P.xief)
      br = 1;
    if (br)
      for (int k = kts; k <= ktf; ++k) {
        float dx = 2.f / (M2(msfty, i, j) + M2(msfty, i - 1, j)) / A.rdx;
        float mu = 0.5f * ((KK(c1, k) * M2(mut, i, j) + KK(c2, k)) + (KK(c1, k) * M2(mut, i - 1, j) + KK(c2, k)));
        float vel, cr;
        if (second_s) {  // Fortran quirk: vel = ru/mu ; cr = vel*dt/dx
          vel = RU(i, k, j) / mu;
          cr = vel * dt / dx;
        } else {
          vel = RU(i, k, j);
          cr = vel * dt / dx / mu;
        }
        float fl = mu * (dx / dt) * fup(QO(i - 1, k, j), QO(i, k, j), cr);
        float f;
        if (br == 1)
          f = vel * f5p(Q(i - 3, k, j), Q(i - 2, k, j), Q(i - 1, k, j), Q(i, k, j), Q(i + 1, k, j), Q(i + 2, k, j), vel, sts);
        else if (br == 2)
          f = 0.5f * (RU(i, k, j)) * (Q(i, k, j) + Q(i - 1, k, j));
        else
          f = vel * f3p(Q(i - 2, k, j), Q(i - 1, k, j), Q(i, k, j), Q(i + 1, k, j), vel, sts);
        FQ(fqxl, i, k, j) = fl;
        FQ(fqx, i, k, j) = f - fl;
      }
  }
  // ---- z fluxes (vertical order 3) ----
  if (i >= P.zis && i <= P.zie && j >= P.zjs && j <= P.zje) {
    FQ(fqz, i, 1, j) = 0.f;
    FQ(fqzl, i, 1, j) = 0.f;
    FQ(fqz, i, d.kde, j) = 0.f;
    FQ(fqzl, i, d.kde, j) = 0.f;
    for (int k = kts + 1; k <= ktf; ++k) {
      float dz = 2.f / (KK(rdz, k) + KK(rdz, k - 1));
      float mu = 0.5f * ((KK(c1, k) * M2(mut, i, j) + KK(c2, k)) + (KK(c1, k) * M2(mut, i, j) + KK(c2, k)));
      float vel = ROM(i, k, j);
      float cr = vel * dt / dz / mu;
      float fl = mu * (dz / dt) * fup(QO(i, k - 1, j), QO(i, k, j), cr);
      float f;
      if (k == kts + 1 || k == ktf)
        f = ROM(i, k, j) * (KK(fzm, k) * Q(i, k, j) + KK(fzp, k) * Q(i, k - 1, j));
      else
        f = vel * f3p(Q(i, k - 2, j), Q(i, k - 1, j), Q(i, k, j), Q(i, k + 1, j), -vel, sts);
      FQ(fqzl, i, k, j) = fl;
      FQ(fqz, i, k, j) = f - fl;
    }
  }
}

// limiter: scale factor per cell (-1 = not limited)
__global__ void k_pd_scale(PD P) {
  const Adv &A = P.A;
  const wrf_dims &d = A.d;
  int i = P.lis + blockIdx.x * blockDim.x + threadIdx.x;
  int j = P.ljs + blockIdx.y * blockDim.y + threadIdx.y;
  if (i > P.lie || j > P.lje) return;
  Idx3 x3(d);
  Idx2 x2(d);
  const float dt = P.dt;
  const float msftx = M2(msftx, i, j), msfty = M2(msfty, i, j);
  for (int k = d.kts; k <= A.ktf; ++k) {
    float ph_low = ((KK(c1, k) * P.mub[x2(i, j)] + KK(c2, k)) + (KK(c1, k) * P.mu_old[x2(i, j)])) * QO(i, k, j) -
                   dt * (msftx * msfty * (A.rdx * (FQ(fqxl, i + 1, k, j) - FQ(fqxl, i, k, j)) +
                                          A.rdy * (FQ(fqyl, i, k, j + 1) - FQ(fqyl, i, k, j))) +
                         msfty * KK(rdz, k) * (FQ(fqzl, i, k + 1, j) - FQ(fqzl, i, k, j)));
    float flux_out = dt * ((msftx * msfty) * (A.rdx * (fmaxf(0.f, FQ(fqx, i + 1, k, j)) - fminf(0.f, FQ(fqx, i, k, j))) +
                                              A.rdy * (fmaxf(0.f, FQ(fqy, i, k, j + 1)) - fminf(0.f, FQ(fqy, i, k, j)))) +
                           msfty * KK(rdz, k) * (fminf(0.f, FQ(fqz, i, k + 1, j)) - fmaxf(0.f, FQ(fqz, i, k, j))));
    float s = -1.f;
    if (flux_out > ph_low) s = fmaxf(0.f, ph_low / (flux_out + 1.e-20f));
    FQ(scl, i, k, j) = s;
  }
}

// Scale each face by the scale of the cell it flows out of. In the Fortran sequential loop a
// face is only ever rescaled by that (upstream) cell: positive x/y faces by the cell at i-1/j-1,
// negative ones by the cell at i/j (z: negative by k-1, positive by k); scaling never flips
// the sign, so the order of the loop does not matter.
__device__ inline bool in_lim(const PD &P, int i, int k, int j) {
  return i >= P.lis && i <= P.lie && j >= P.ljs && j <= P.lje && k >= P.A.d.kts && k <= P.A.ktf;
}
__global__ void k_pd_apply(PD P) {
  const Adv &A = P.A;
  const wrf_dims &d = A.d;
  int i = P.lis + blockIdx.x * blockDim.x + threadIdx.x;
  int j = P.ljs + blockIdx.y * blockDim.y + threadIdx.y;
  if (i > P.lie + 1 || j > P.lje + 1) return;
  Idx3 x3(d);
  for (int k = d.kts; k <= A.ktf + 1; ++k) {
    // x face i (between cells i-1 and i), cells' k,j range
    if (j <= P.lje && k <= A.ktf) {
      float f = FQ(fqx, i, k, j);
      int ci = (f > 0.f) ? i - 1 : (f < 0.f ? i : -99999);
      if (ci != -99999 && in_lim(P, ci, k, j)) {
        float s = FQ(scl, ci, k, j);
        if (s >= 0.f) FQ(fqx, i, k, j) = s * f;
      }
    }
    if (i <= P.lie && k <= A.ktf) {
      float f = FQ(fqy, i, k, j);
      int cj = (f > 0.f) ? j - 1 : (f < 0.f ? j : -99999);
      if (cj != -99999 && in_lim(P, i, k, cj)) {
        float s = FQ(scl, i, k, cj);
        if (s >= 0.f) FQ(fqy, i, k, j) = s * f;
      }
    }
    if (i <= P.lie && j <= P.lje) {
      float f = FQ(fqz, i, k, j);
      int ck = (f < 0.f) ? k - 1 : (f > 0.f ? k : -99999);
      if (ck != -99999 && in_lim(P, i, ck, j)) {
        float s = FQ(scl, i, ck, j);
        if (s >= 0.f) FQ(fqz, i, k, j) = s * f;
      }
    }
  }
}

__global__ void k_pd_tend(PD P) {
  const Adv &A = P.A;
  const wrf_dims &d = A.d;
  int i = d.its + blockIdx.x * blockDim.x + threadIdx.x;
  int j = d.jts + blockIdx.y * blockDim.y + threadIdx.y;
  const int itf = std::min(d.ite, d.ide - 1), jtf = std::min(d.jte, d.jde - 1);
  if (i > itf || j > jtf) return;
  Idx3 x3(d);
  Idx2 x2(d);
  const bool oxs = A.c.oxs && d.its == d.ids && i == d.its;
  const bool oxe = A.c.oxe && d.ite == d.ide && i == itf;
  const bool oys = A.c.oys && d.jts == d.jds && j == d.jts;
  const bool oye = A.c.oye && d.jte == d.jde && j == jtf;
  const bool tx = i >= P.txs && i <= P.txe;
  const bool ty = j >= P.tys && j <= P.tye;
  const float msftx = M2(msftx, i, j);
  for (int k = d.kts; k <= A.ktf; ++k) {
    long ik = x3(i, k, j);
    float t = A.tend[ik];
    if (oxs) t = t - s_open_x<false>(A, x3, i, k, j, true, itf);
    if (oxe) t = t - s_open_x<false>(A, x3, i, k, j, false, itf);
    if (oys) t = t - s_open_y<false>(A, x3, i, k, true, jtf);
    if (oye) t = t - s_open_y<false>(A, x3, i, k, false, jtf);
    float zt = KK(rdz, k) * (FQ(fqz, i, k + 1, j) - FQ(fqz, i, k, j) + FQ(fqzl, i, k + 1, j) - FQ(fqzl, i, k, j));
    t = t - zt;
    if (P.tenddec) P.z_tend[ik] = 0.f - zt;
    float ht = 0.f;
    if (tx) {
      float xt = msftx * (A.rdx * (FQ(fqx, i + 1, k, j) - FQ(fqx, i, k, j) + FQ(fqxl, i + 1, k, j) - FQ(fqxl, i, k, j)));
      t = t - xt;
      ht = 0.f - xt;
    }
    if (ty) {
      float yt = msftx * (A.rdy * (FQ(fqy, i, k, j + 1) - FQ(fqy, i, k, j) + FQ(fqyl, i, k, j + 1) - FQ(fqyl, i, k, j)));
      t = t - yt;
      if (P.tenddec) {
        // h_tendency(y) = h_tendency(after x pass) - yt; outside the x range the Fortran
        // starts from whatever h_tendency held (input value), see k_pd_tend launch
        float h0 = tx ? ht : P.h_tend[ik];
        P.h_tend[ik] = h0 - yt;
      }
    }
    if (P.tenddec && tx && !ty) P.h_tend[ik] = ht;
    A.tend[ik] = t;
  }
}
}  // namespace

void advect_scalar_pd_hip(const float *field, const float *field_old, float *tendency,
                          float *h_tendency, float *z_tendency, const float *ru, const float *rv,
                          const float *rom, const float *c1, const float *c2, const float *mut,
                          const float *mub, const float *mu_old, const int *time_step,
                          const int *tenddec, const float *msfux, const float *msfuy,
                          const float *msfvx, const float *msfvy, const float *msftx,
                          const float *msfty, const float *fzm, const float *fzp,
                          const float *rdx, const float *rdy, const float *rdzw, const float *dt,
                          const int *cfl, const wrf_dims *dp) {
  PD P;
  P.A = make_adv(field, field_old, tendency, ru, rv, rom, c1, c2, mut, time_step, msfux, msfuy,
                 msfvx, msfvy, msftx, msfty, fzm, fzp, rdx, rdy, rdzw, cfl, dp);
  const wrf_dims &d = P.A.d;
  const Cfg &c = P.A.c;
  if (d.its - 4 < d.ims || d.ite + 4 > d.ime || d.jts - 4 < d.jms || d.jte + 4 > d.jme) {
    fprintf(stderr, "advect_scalar_pd_hip: memory halo too small\n");
    abort();
  }
  P.mub = DEV(const float, mub);
  P.mu_old = DEV(const float, mu_old);
  P.h_tend = DEV(float, h_tendency);
  P.z_tend = DEV(float, z_tendency);
  P.dt = *dt;
  P.tenddec = *tenddec;
  Idx3 x3(d);
  size_t n3 = (size_t)x3.ni * x3.nk * (d.jme - d.jms + 1) * sizeof(float);
  float **bufs[7] = {&P.fqx, &P.fqy, &P.fqz, &P.fqxl, &P.fqyl, &P.fqzl, &P.scl};
  for (int n = 0; n < 7; ++n) *bufs[n] = (float *)wrf_gpu_scratch(8 + n, n3);
  P.dxs = !(c.px || c.sxs || d.its > d.ids + 3);
  P.dxe = !(c.px || c.sxe || d.ite < d.ide - 4);
  P.dys = !(c.py || c.sys || d.jts > d.jds + 3);
  P.dye = !(c.py || c.sye || d.jte < d.jde - 4);
  const int itf = std::min(d.ite, d.ide - 1), jtf = std::min(d.jte, d.jde - 1);
  // y fluxes
  P.yis = d.its - 1; P.yie = itf + 1; P.yjs = d.jts - 1; P.yje = jtf + 1;
  P.yjsf = P.yjs; P.yjef = P.yje + 1;
  if (P.dxs) P.yis = std::max(d.its - 1, d.ids);
  if (P.dxe) P.yie = std::min(d.ite + 1, d.ide - 1);
  if (P.dys) { P.yjs = std::max(d.jts - 1, d.jds + 1); P.yjsf = d.jds + 3; }
  if (P.dye) { P.yje = std::min(d.jte + 1, d.jde - 2); P.yjef = d.jde - 3; }
  // x fluxes
  P.xis = d.its - 1; P.xie = itf + 1; P.xisf = P.xis; P.xief = P.xie + 1;
  P.xjs = d.jts - 1; P.xje = jtf + 1;
  if (P.dys) P.xjs = std::max(d.jts - 1, d.jds);
  if (P.dye) P.xje = std::min(d.jte + 1, d.jde - 1);
  if (P.dxs) { P.xis = std::max(d.ids + 1, d.its - 1); P.xisf = d.ids + 3; }
  if (P.dxe) { P.xie = std::min(d.ide - 2, d.ite + 1); P.xief = d.ide - 3; }
  // z fluxes
  P.zis = d.its - 1; P.zie = itf + 1; P.zjs = d.jts - 1; P.zje = jtf + 1;
  if (P.dxs) P.zis = std::max(d.its - 1, d.ids);
  if (P.dxe) P.zie = std::min(d.ite + 1, d.ide - 1);
  if (P.dys) P.zjs = std::max(d.jts - 1, d.jds);
  if (P.dye) P.zje = std::min(d.jte + 1, d.jde - 1);
  // limiter
  P.lis = P.zis; P.lie = P.zie; P.ljs = P.zjs; P.lje = P.zje;
  if (c.spec) {
    if (P.dxs) P.lis = std::max(d.its - 1, d.ids + 1);
    if (P.dxe) P.lie = std::min(d.ite + 1, d.ide - 2);
    if (P.dys) P.ljs = std::max(d.jts - 1, d.jds + 1);
    if (P.dye) P.lje = std::min(d.jte + 1, d.jde - 2);
  }
  if (c.oxs && P.dxs) P.lis = std::max(d.its - 1, d.ids + 1);
  if (c.oxe && P.dxe) P.lie = std::min(d.ite + 1, d.ide - 2);
  if (c.oys && P.dys) P.ljs = std::max(d.jts - 1, d.jds + 1);
  if (c.oye && P.dye) P.lje = std::min(d.jte + 1, d.jde - 2);
  // tendency ranges
  P.txs = d.its; P.txe = itf; P.tys = d.jts; P.tye = jtf;
  if (P.dxs) P.txs = std::max(d.its, d.ids + 1);
  if (P.dxe) P.txe = std::min(d.ite, d.ide - 2);
  if (P.dys) P.tys = std::max(d.jts, d.jds + 1);
  if (P.dye) P.tye = std::min(d.jte, d.jde - 2);
  if (itf < d.its || jtf < d.jts) return;
  hipStream_t s = wrf_gpu_stream();
  int i0 = d.its - 1, i1 = itf + 2, j0 = d.jts - 1, j1 = jtf + 2;
  hipLaunchKernelGGL(k_pd_flux, wrf_grid2d(i0, i1, j0, j1), wrf_block2d(), 0, s, P, i0, i1, j0, j1);
  WRF_KERNEL_POST();
  if (P.lie >= P.lis && P.lje >= P.ljs) {
    hipLaunchKernelGGL(k_pd_scale, wrf_grid2d(P.lis, P.lie, P.ljs, P.lje), wrf_block2d(), 0, s, P);
    WRF_KERNEL_POST();
    hipLaunchKernelGGL(k_pd_apply, wrf_grid2d(P.lis, P.lie + 1, P.ljs, P.lje + 1), wrf_block2d(), 0, s, P);
    WRF_KERNEL_POST();
  }
  hipLaunchKernelGGL(k_pd_tend, wrf_grid2d(d.its, itf, d.jts, jtf), wrf_block2d(), 0, s, P);
  WRF_KERNEL_POST();
}
