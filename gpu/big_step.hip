// big_step.hip -- ports of dyn_em/module_big_step_utilities_em.F used by rk_step_prep
// (couple_momentum, calc_mu_uv, calc_alt, calc_php, calculate_full, calc_ww_cp, calc_cq).
#include "wrf_gpu_protos.h"

#define WRF_PARAM_FIRST_SCALAR 2  // frame/module_state_description.F

// launch helper: inclusive (i,j) range, one thread per column
#define LAUNCH2D(kern, is, ie, js, je, ...)                                                     \
  do {                                                                                        \
    if ((ie) >= (is) && (je) >= (js)) {                                                       \
      hipLaunchKernelGGL(kern, wrf_grid2d(is, ie, js, je), wrf_block2d(), 0, wrf_gpu_stream(), \
                         __VA_ARGS__);                                                        \
      WRF_KERNEL_POST();                                                                      \
    }                                                                                         \
  } while (0)
#define THREAD_IJ(is, ie, js, je)                                \
  int i = (is) + blockIdx.x * blockDim.x + threadIdx.x;          \
  int j = (js) + blockIdx.y * blockDim.y + threadIdx.y;          \
  if (i > (ie) || j > (je)) return;

// ---------------------------------------------------------------------------------------
// couple_momentum: ru = u*mu_u/msf, rv = v*mu_v/msf, rw = w*mu_t/msf (staggered ranges)
// ---------------------------------------------------------------------------------------
__global__ void k_couple_momentum(const float *muu, float *ru, const float *u, const float *msfu,
                                  const float *muv, float *rv, const float *v,
                                  const float *msfv_inv, const float *mut, float *rw,
                                  const float *w, const float *msft, const float *c1h,
                                  const float *c2h, const float *c1f, const float *c2f, wrf_dims d,
                                  int ie_mass, int je_mass, int ktf) {
  THREAD_IJ(d.its, d.ite, d.jts, d.jte)
  Idx3 x3(d);
  const long ij = Idx2(d)(i, j);
  const bool pu = j <= je_mass, pv = i <= ie_mass, pm = pu && pv;
  for (int k = d.kts; k <= ktf; ++k) {
    long ik = x3(i, k, j);
    float c1 = K1(c1h, k, d), c2 = K1(c2h, k, d);
    if (pu) ru[ik] = u[ik] * (c1 * muu[ij] + c2) / msfu[ij];
    if (pv) rv[ik] = v[ik] * (c1 * muv[ij] + c2) * msfv_inv[ij];
  }
  if (pm)
    for (int k = d.kts; k <= d.kte; ++k) {
      long ik = x3(i, k, j);
      rw[ik] = w[ik] * (K1(c1f, k, d) * mut[ij] + K1(c2f, k, d)) / msft[ij];
    }
}

void couple_momentum_hip(const float *muu, float *ru, const float *u, const float *msfu,
                         const float *muv, float *rv, const float *v, const float *msfv,
                         const float *msfv_inv, const float *mut, float *rw, const float *w,
                         const float *msft, const float *c1h, const float *c2h, const float *c1f,
                         const float *c2f, const wrf_dims *dp) {
  const wrf_dims d = *dp;
  LAUNCH2D(k_couple_momentum, d.its, d.ite, d.jts, d.jte, DEV(const float, muu), DEV(float, ru),
           DEV(const float, u), DEV(const float, msfu), DEV(const float, muv), DEV(float, rv),
           DEV(const float, v), DEV(const float, msfv_inv), DEV(const float, mut), DEV(float, rw),
           DEV(const float, w), DEV(const float, msft), DEV(const float, c1h),
           DEV(const float, c2h), DEV(const float, c1f), DEV(const float, c2f), d,
           std::min(d.ite, d.ide - 1), std::min(d.jte, d.jde - 1), std::min(d.kte, d.kde - 1));
}

// ---------------------------------------------------------------------------------------
// calc_mu_uv: column mass on u and v points, with the one-sided forms at domain edges.
// ---------------------------------------------------------------------------------------
__global__ void k_calc_mu_uv(const float *mu, const float *mub, float *muu, float *muv, wrf_dims d,
                             int px, int py, int ie_mass, int je_mass) {
  THREAD_IJ(d.its, d.ite, d.jts, d.jte)
  Idx2 x2(d);
  const long ij = x2(i, j);
  if (j <= je_mass) {  // muu: i = its..ite
    const bool w_edge = (d.its == d.ids) && i == d.its;
    const bool e_edge = (d.ite == d.ide) && i == d.ite;
    float v;
    if (e_edge) {  // east edge (applied after the west one in the Fortran)
      int im = px ? d.ite : d.ite - 1;
      v = 0.5f * (mu[x2(i - 1, j)] + mu[x2(im, j)] + mub[x2(i - 1, j)] + mub[x2(im, j)]);
    } else if (w_edge) {
      int im = px ? d.its - 1 : d.its;
      v = 0.5f * (mu[ij] + mu[x2(im, j)] + mub[ij] + mub[x2(im, j)]);
    } else {
      v = 0.5f * (mu[ij] + mu[ij - 1] + mub[ij] + mub[ij - 1]);
    }
    muu[ij] = v;
  }
  if (i <= ie_mass) {  // muv: j = jts..jte
    const bool s_edge = (d.jts == d.jds) && j == d.jts;
    const bool n_edge = (d.jte == d.jde) && j == d.jte;
    float v;
    if (n_edge) {
      int jm = py ? d.jte : d.jte - 1;
      v = 0.5f * (mu[x2(i, j - 1)] + mu[x2(i, jm)] + mub[x2(i, j - 1)] + mub[x2(i, jm)]);
    } else if (s_edge) {
      int jm = py ? d.jts - 1 : d.jts;
      v = 0.5f * (mu[ij] + mu[x2(i, jm)] + mub[ij] + mub[x2(i, jm)]);
    } else {
      v = 0.5f * (mu[ij] + mu[x2(i, j - 1)] + mub[ij] + mub[x2(i, j - 1)]);
    }
    muv[ij] = v;
  }
}

void calc_mu_uv_hip(const float *mu, const float *mub, float *muu, float *muv, const int *cfl,
                    const wrf_dims *dp) {
  const wrf_dims d = *dp;
  LAUNCH2D(k_calc_mu_uv, d.its, d.ite, d.jts, d.jte, DEV(const float, mu), DEV(const float, mub),
           DEV(float, muu), DEV(float, muv), d, cfl[CALC_MU_UV_PERIODIC_X],
           cfl[CALC_MU_UV_PERIODIC_Y], std::min(d.ite, d.ide - 1), std::min(d.jte, d.jde - 1));
}

// ---------------------------------------------------------------------------------------
// calc_alt, calc_php, calculate_full: pointwise
// ---------------------------------------------------------------------------------------
__global__ void k_calc_alt(float *alt, const float *al, const float *alb, wrf_dims d, int ie,
                           int je, int ke) {
  THREAD_IJ(d.its, ie, d.jts, je)
  Idx3 x3(d);
  for (int k = d.kts; k <= ke; ++k) {
    long ik = x3(i, k, j);
    alt[ik] = al[ik] + alb[ik];
  }
}
void calc_alt_hip(float *alt, const float *al, const float *alb, const wrf_dims *dp) {
  const wrf_dims d = *dp;
  int ie = std::min(d.ite, d.ide - 1), je = std::min(d.jte, d.jde - 1), ke = std::min(d.kte, d.kde - 1);
  LAUNCH2D(k_calc_alt, d.its, ie, d.jts, je, DEV(float, alt), DEV(const float, al),
           DEV(const float, alb), d, ie, je, ke);
}

__global__ void k_calc_php(float *php, const float *ph, const float *phb, wrf_dims d, int ie,
                           int je, int ke) {
  THREAD_IJ(d.its, ie, d.jts, je)
  Idx3 x3(d);
  for (int k = d.kts; k <= ke; ++k) {
    long ik = x3(i, k, j), ikp = x3(i, k + 1, j);
    php[ik] = 0.5f * (phb[ik] + phb[ikp] + ph[ik] + ph[ikp]);
  }
}
void calc_php_hip(float *php, const float *ph, const float *phb, const wrf_dims *dp) {
  const wrf_dims d = *dp;
  int ie = std::min(d.ite, d.ide - 1), je = std::min(d.jte, d.jde - 1), ke = std::min(d.kte, d.kde - 1);
  LAUNCH2D(k_calc_php, d.its, ie, d.jts, je, DEV(float, php), DEV(const float, ph),
           DEV(const float, phb), d, ie, je, ke);
}

__global__ void k_calculate_full(float *rf, const float *rfb, const float *rfp, wrf_dims d,
                                 int is, int ie, int js, int je, int ke) {
  THREAD_IJ(is, ie, js, je)
  Idx3 x3(d);
  for (int k = d.kts; k <= ke; ++k) {
    long ik = x3(i, k, j);
    rf[ik] = rfb[ik] + rfp[ik];
  }
}
void calculate_full_hip(float *rfield, const float *rfieldb, const float *rfieldp,
                        const wrf_dims *dp) {
  const wrf_dims d = *dp;
  int ie = std::min(d.ite, d.ide - 1), je = std::min(d.jte, d.jde - 1), ke = std::min(d.kte, d.kde - 1);
  LAUNCH2D(k_calculate_full, d.its - 1, ie, d.jts - 1, je, DEV(float, rfield),
           DEV(const float, rfieldb), DEV(const float, rfieldp), d, d.its - 1, ie, d.jts - 1, je, ke);
}

// ---------------------------------------------------------------------------------------
// calc_ww_cp: coupled vertical mass flux from the horizontal divergence (column integral).
// muu/muv are recomputed from mup+mub (the Fortran's tile-local arrays).
// ---------------------------------------------------------------------------------------
struct WwArgs {
  const float *u, *v, *mup, *mub, *c1h, *c2h, *msftx, *msfuy, *msfvx_inv, *dnw;
  float *ww;
  float rdx, rdy;
};

__device__ inline float ww_muu(const WwArgs &A, const Idx2 &x2, int i, int j) {
  return 0.5f * (A.mup[x2(i, j)] + A.mub[x2(i, j)] + A.mup[x2(i - 1, j)] + A.mub[x2(i - 1, j)]);
}
__device__ inline float ww_muv(const WwArgs &A, const Idx2 &x2, int i, int j) {
  return 0.5f * (A.mup[x2(i, j)] + A.mub[x2(i, j)] + A.mup[x2(i, j - 1)] + A.mub[x2(i, j - 1)]);
}
__device__ inline float ww_divv(const WwArgs &A, const Idx3 &x3, const Idx2 &x2, const wrf_dims &d,
                                int i, int k, int j, float muu_i, float muu_ip, float muv_j,
                                float muv_jp) {
  const float c1 = K1(A.c1h, k, d), c2 = K1(A.c2h, k, d);
  return A.msftx[x2(i, j)] * K1(A.dnw, k, d) *
         (A.rdx * ((c1 * muu_ip + c2) * A.u[x3(i + 1, k, j)] / A.msfuy[x2(i + 1, j)] -
                   (c1 * muu_i + c2) * A.u[x3(i, k, j)] / A.msfuy[x2(i, j)]) +
          A.rdy * ((c1 * muv_jp + c2) * A.v[x3(i, k, j + 1)] * A.msfvx_inv[x2(i, j + 1)] -
                   (c1 * muv_j + c2) * A.v[x3(i, k, j)] * A.msfvx_inv[x2(i, j)]));
}

__global__ void k_calc_ww_cp(WwArgs A, wrf_dims d, int itf, int jtf, int ktf) {
  THREAD_IJ(d.its, d.ite, d.jts, jtf)
  Idx3 x3(d);
  Idx2 x2(d);
  A.ww[x3(i, 1, j)] = 0.f;
  A.ww[x3(i, d.kte, j)] = 0.f;
  if (i > itf) return;
  const float muu_i = ww_muu(A, x2, i, j), muu_ip = ww_muu(A, x2, i + 1, j);
  const float muv_j = ww_muv(A, x2, i, j), muv_jp = ww_muv(A, x2, i, j + 1);
  float dmdt = 0.f;
  for (int k = d.kts; k <= ktf; ++k) dmdt = dmdt + ww_divv(A, x3, x2, d, i, k, j, muu_i, muu_ip, muv_j, muv_jp);
  float wprev = A.ww[x3(i, 1, j)];
  for (int k = 2; k <= ktf; ++k) {
    float w = wprev - K1(A.dnw, k - 1, d) * K1(A.c1h, k - 1, d) * dmdt -
              ww_divv(A, x3, x2, d, i, k - 1, j, muu_i, muu_ip, muv_j, muv_jp);
    A.ww[x3(i, k, j)] = w;
    wprev = w;
  }
}

void calc_ww_cp_hip(const float *u, const float *v, const float *mup, const float *mub,
                    const float *c1h, const float *c2h, float *ww, const float *rdx,
                    const float *rdy, const float *msftx, const float *msfty, const float *msfux,
                    const float *msfuy, const float *msfvx, const float *msfvx_inv,
                    const float *msfvy, const float *dnw, const wrf_dims *dp) {
  const wrf_dims d = *dp;
  WwArgs A;
  A.u = DEV(const float, u); A.v = DEV(const float, v);
  A.mup = DEV(const float, mup); A.mub = DEV(const float, mub);
  A.c1h = DEV(const float, c1h); A.c2h = DEV(const float, c2h);
  A.msftx = DEV(const float, msftx); A.msfuy = DEV(const float, msfuy);
  A.msfvx_inv = DEV(const float, msfvx_inv); A.dnw = DEV(const float, dnw);
  A.ww = DEV(float, ww);
  A.rdx = *rdx; A.rdy = *rdy;
  int jtf = std::min(d.jte, d.jde - 1), ktf = std::min(d.kte, d.kde - 1), itf = std::min(d.ite, d.ide - 1);
  LAUNCH2D(k_calc_ww_cp, d.its, d.ite, d.jts, jtf, A, d, itf, jtf, ktf);
}

// ---------------------------------------------------------------------------------------
// calc_cq: moisture coefficients cqu, cqv, cqw from the sum of moist species.
// ---------------------------------------------------------------------------------------
__global__ void k_calc_cq(const float *moist, float *cqu, float *cqv, float *cqw, int n_moist,
                          wrf_dims d, int ie_mass, int je_mass, int ktf) {
  THREAD_IJ(d.its, d.ite, d.jts, d.jte)
  Idx3 x3(d);
  const long n3 = (long)x3.ni * x3.nk * (d.jme - d.jms + 1);
  const bool pu = j <= je_mass, pv = i <= ie_mass, pm = pu && pv;
  const bool have_q = n_moist >= WRF_PARAM_FIRST_SCALAR;
  for (int k = d.kts; k <= ktf; ++k) {
    long ik = x3(i, k, j);
    if (pu) {
      float q = 0.f;
      if (have_q)
        for (int s = WRF_PARAM_FIRST_SCALAR; s <= n_moist; ++s) {
          const float *m = moist + (s - 1) * n3;
          q = q + m[ik] + m[ik - 1];
        }
      cqu[ik] = have_q ? 1.f / (1.f + 0.5f * q) : 1.f;
    }
    if (pv) {
      float q = 0.f;
      if (have_q)
        for (int s = WRF_PARAM_FIRST_SCALAR; s <= n_moist; ++s) {
          const float *m = moist + (s - 1) * n3;
          q = q + m[ik] + m[ik - (long)x3.ni * x3.nk];
        }
      cqv[ik] = have_q ? 1.f / (1.f + 0.5f * q) : 1.f;
    }
    if (pm && k >= d.kts + 1) {
      float q = 0.f;
      if (have_q)
        for (int s = WRF_PARAM_FIRST_SCALAR; s <= n_moist; ++s) {
          const float *m = moist + (s - 1) * n3;
          q = q + m[ik] + m[ik - x3.ni];
        }
      cqw[ik] = have_q ? 0.5f * q : 0.f;
    }
  }
}

void calc_cq_hip(const float *moist, float *cqu, float *cqv, float *cqw, const int *n_moist,
                 const wrf_dims *dp) {
  const wrf_dims d = *dp;
  LAUNCH2D(k_calc_cq, d.its, d.ite, d.jts, d.jte, DEV(const float, moist), DEV(float, cqu),
           DEV(float, cqv), DEV(float, cqw), *n_moist, d, std::min(d.ite, d.ide - 1),
           std::min(d.jte, d.jde - 1), std::min(d.kte, d.kde - 1));
}

// ---------------------------------------------------------------------------------------
// calc_p_rho_phi: diagnose perturbation inverse density (al), pressure (p) and, for the
// hydrostatic option, geopotential (ph). One thread per column. VPOW (vspow) in the
// Fortran is y**x -> powf here (device powf may differ from glibc by ~1 ulp).
// ---------------------------------------------------------------------------------------
struct PRPArgs {
  const float *moist, *alb, *mu, *muts, *c1, *c2, *c3h, *c4h, *c3f, *c4f, *pb, *t, *dnw, *rdnw,
      *rdn;
  float *al, *ph, *phb, *p;
  float p0, t0, ptop;
  int n_moist, hypso, nonhydro, theta_m, p_qv;
};

__global__ void k_calc_p_rho_phi(PRPArgs A, wrf_dims d, int itf, int jtf, int ktf) {
  int i = d.its + blockIdx.x * blockDim.x + threadIdx.x;
  int j = d.jts + blockIdx.y * blockDim.y + threadIdx.y;
  if (i > itf || j > jtf) return;
  using namespace wrfc;
  Idx3 x3(d);
  const long ij = Idx2(d)(i, j);
  const long n3 = (long)x3.ni * x3.nk * (d.jme - d.jms + 1);
  const float mu = A.mu[ij], muts = A.muts[ij];
  const bool have_q = A.n_moist >= WRF_PARAM_FIRST_SCALAR;
  const float *qv = A.moist + (long)(A.p_qv - 1) * n3;
#define C1(k) K1(A.c1, k, d)
#define C2(k) K1(A.c2, k, d)
  if (A.nonhydro) {
    for (int k = d.kts; k <= ktf; ++k) {
      long ik = x3(i, k, j), ikp = x3(i, k + 1, j);
      if (A.hypso == 1) {
        A.al[ik] = -1.f / (C1(k) * muts + C2(k)) *
                   (A.alb[ik] * (C1(k) * mu) + K1(A.rdnw, k, d) * (A.ph[ikp] - A.ph[ik]));
      } else {
        float pfu = K1(A.c3f, k + 1, d) * muts + K1(A.c4f, k + 1, d) + A.ptop;
        float pfd = K1(A.c3f, k, d) * muts + K1(A.c4f, k, d) + A.ptop;
        float phm = K1(A.c3h, k, d) * muts + K1(A.c4h, k, d) + A.ptop;
        A.al[ik] = (A.ph[ikp] - A.ph[ik] + A.phb[ikp] - A.phb[ik]) / phm / wrfm::logf(pfd / pfu) - A.alb[ik];
      }
      float alv = A.al[ik];
      if (have_q) {
        float temp;
        if (A.theta_m == 1)
          temp = (r_d * (A.t0 + A.t[ik])) / (A.p0 * (alv + A.alb[ik]));
        else {
          float qvf = 1.f + rvovrd * qv[ik];
          temp = (r_d * (A.t0 + A.t[ik]) * qvf) / (A.p0 * (alv + A.alb[ik]));
        }
        float pw = wrfm::powf(temp, cpovcv);
        A.p[ik] = pw * A.p0 - A.pb[ik];
      } else {
        A.p[ik] = A.p0 * wrfm::powf((r_d * (A.t0 + A.t[ik])) / (A.p0 * (alv + A.alb[ik])), cpovcv) - A.pb[ik];
      }
    }
  } else {
    // hydrostatic: integrate p downward from the top layer
    for (int k = ktf; k >= d.kts; --k) {
      long ik = x3(i, k, j);
      float qtot = 0.f;
      if (have_q)
        for (int s = WRF_PARAM_FIRST_SCALAR; s <= A.n_moist; ++s) {
          const float *m = A.moist + (long)(s - 1) * n3;
          qtot = (k == ktf) ? qtot + m[ik] : qtot + 0.5f * (m[ik] + m[x3(i, k + 1, j)]);
        }
      const float qf2 = 1.f, qf1 = qtot * qf2;
      float pv;
      if (k == ktf)
        pv = -0.5f * ((C1(k) * mu) + qf1 * (C1(k) * muts + C2(k))) / K1(A.rdnw, k, d) / qf2;
      else
        pv = A.p[x3(i, k + 1, j)] - ((C1(k) * mu) + qf1 * (C1(k) * muts + C2(k))) / qf2 / K1(A.rdn, k + 1, d);
      A.p[ik] = pv;
      float pf = wrfm::powf((pv + A.pb[ik]) / p1000mb, cvpm);
      if (have_q && A.theta_m != 1) {
        float qvf = 1.f + rvovrd * qv[ik];
        A.al[ik] = (r_d / p1000mb) * (A.t[ik] + A.t0) * qvf * pf - A.alb[ik];
      } else {
        A.al[ik] = (r_d / p1000mb) * (A.t[ik] + A.t0) * pf - A.alb[ik];
      }
    }
    if (A.hypso == 1) {
      for (int kk = 2; kk <= ktf + 1; ++kk) {
        int k = kk - 1;
        long ik = x3(i, k, j);
        A.ph[x3(i, k + 1, j)] =
            A.ph[ik] - (K1(A.dnw, k, d)) * (((C1(k) * muts + C2(k))) * A.al[ik] + (C1(k) * mu) * A.alb[ik]);
      }
    } else {
      A.ph[x3(i, d.kts, j)] = A.phb[x3(i, d.kts, j)];
      for (int k = d.kts + 1; k <= ktf + 1; ++k) {
        long ikm = x3(i, k - 1, j);
        float pfu = K1(A.c3f, k, d) * muts + K1(A.c4f, k, d) + A.ptop;
        float pfd = K1(A.c3f, k - 1, d) * muts + K1(A.c4f, k - 1, d) + A.ptop;
        float phm = K1(A.c3h, k - 1, d) * muts + K1(A.c4h, k - 1, d) + A.ptop;
        A.ph[x3(i, k, j)] = A.ph[ikm] + (A.al[ikm] + A.alb[ikm]) * phm * wrfm::logf(pfd / pfu);
      }
      for (int k = d.kts; k <= ktf + 1; ++k) {
        long ik = x3(i, k, j);
        A.ph[ik] = A.ph[ik] - A.phb[ik];
      }
    }
  }
#undef C1
#undef C2
}

void calc_p_rho_phi_hip(const float *moist, const int *n_moist, const int *hypsometric_opt,
                        float *al, const float *alb, const float *mu, const float *muts,
                        const float *c1, const float *c2, const float *c3h, const float *c4h,
                        const float *c3f, const float *c4f, float *ph, float *phb, float *p,
                        const float *pb, const float *t, const float *p0, const float *t0,
                        const float *ptop, const float *znu, const float *znw, const float *dnw,
                        const float *rdnw, const float *rdn, const int *non_hydrostatic,
                        const int *use_theta_m, const int *cxi, const wrf_dims *dp) {
  const wrf_dims d = *dp;
  if (*hypsometric_opt != 1 && *hypsometric_opt != 2) {
    fprintf(stderr, "calc_p_rho_phi: hypsometric_opt should be 1 or 2\n");
    abort();
  }
  int itf = std::min(d.ite, d.ide - 1), jtf = std::min(d.jte, d.jde - 1), ktf = std::min(d.kte, d.kde - 1);
  PRPArgs A;
  A.moist = DEV(const float, moist); A.alb = DEV(const float, alb);
  A.mu = DEV(const float, mu); A.muts = DEV(const float, muts);
  A.c1 = DEV(const float, c1); A.c2 = DEV(const float, c2);
  A.c3h = DEV(const float, c3h); A.c4h = DEV(const float, c4h);
  A.c3f = DEV(const float, c3f); A.c4f = DEV(const float, c4f);
  A.pb = DEV(const float, pb); A.t = DEV(const float, t); A.dnw = DEV(const float, dnw);
  A.rdnw = DEV(const float, rdnw); A.rdn = DEV(const float, rdn);
  A.al = DEV(float, al); A.ph = DEV(float, ph); A.phb = DEV(float, phb); A.p = DEV(float, p);
  A.p0 = *p0; A.t0 = *t0; A.ptop = *ptop;
  A.n_moist = *n_moist; A.hypso = *hypsometric_opt; A.nonhydro = *non_hydrostatic;
  A.theta_m = *use_theta_m; A.p_qv = cxi[CALC_P_RHO_PHI_X_P_QV];
  LAUNCH2D(k_calc_p_rho_phi, d.its, itf, d.jts, jtf, A, d, itf, jtf, ktf);
}

// ---------------------------------------------------------------------------------------
// zero_tend / zero_tend2d: zero the whole tile
// ---------------------------------------------------------------------------------------
__global__ void k_zero_tend(float *t, wrf_dims d, int k0, int k1) {
  THREAD_IJ(d.its, d.ite, d.jts, d.jte)
  Idx3 x3(d);
  for (int k = k0; k <= k1; ++k) t[x3(i, k, j)] = 0.f;
}
void zero_tend_hip(float *tendency, const wrf_dims *dp) {
  const wrf_dims d = *dp;
  LAUNCH2D(k_zero_tend, d.its, d.ite, d.jts, d.jte, DEV(float, tendency), d, d.kts, d.kte);
}
void zero_tend2d_hip(float *tendency, const wrf_dims *dp) {
  wrf_dims d = *dp;
  d.kms = d.kme = d.kts = d.kte = 1;  // 2D array: (ims:ime, jms:jme)
  LAUNCH2D(k_zero_tend, d.its, d.ite, d.jts, d.jte, DEV(float, tendency), d, 1, 1);
}

// ---------------------------------------------------------------------------------------
// pg_buoy_w: vertical pressure gradient + buoyancy in the w tendency; cqw <- 1/(1+cqw).
// The top level (k=kde) uses the original cqw(kde-1), before the k loop overwrites it.
// ---------------------------------------------------------------------------------------
__global__ void k_pg_buoy_w(float *rw_tend, const float *p, float *cqw, const float *muf,
                            const float *mubf, const float *c1f, const float *c2f,
                            const float *rdnw, const float *rdn, float g, const float *msfty,
                            wrf_dims d, int itf, int jtf) {
  THREAD_IJ(d.its, itf, d.jts, jtf)
  Idx3 x3(d);
  const long ij = Idx2(d)(i, j);
  const float rmsf = 1.f / msfty[ij], mf = muf[ij], mbf = mubf[ij];
  {
    int k = d.kde;
    long ik = x3(i, k, j), ikm = x3(i, k - 1, j);
    float cq1 = 1.f / (1.f + cqw[ikm]);
    float cq2 = cqw[ikm] * cq1;
    rw_tend[ik] = rw_tend[ik] + rmsf * g *
                                    (cq1 * 2.f * K1(rdnw, k - 1, d) * (-p[ikm]) - (K1(c1f, k, d) * mf) -
                                     cq2 * (K1(c1f, k, d) * mbf + K1(c2f, k, d)));
  }
  for (int k = 2; k <= d.kde - 1; ++k) {
    long ik = x3(i, k, j), ikm = x3(i, k - 1, j);
    float cq1 = 1.f / (1.f + cqw[ik]);
    float cq2 = cqw[ik] * cq1;
    cqw[ik] = cq1;
    rw_tend[ik] = rw_tend[ik] + rmsf * g *
                                    (cq1 * K1(rdn, k, d) * (p[ik] - p[ikm]) - (K1(c1f, k, d) * mf) -
                                     cq2 * (K1(c1f, k, d) * mbf + K1(c2f, k, d)));
  }
}
void pg_buoy_w_hip(float *rw_tend, const float *p, float *cqw, const float *muf, const float *mubf,
                   const float *c1f, const float *c2f, const float *rdnw, const float *rdn,
                   const float *g, const float *msftx, const float *msfty, const wrf_dims *dp) {
  const wrf_dims d = *dp;
  int itf = std::min(d.ite, d.ide - 1), jtf = std::min(d.jte, d.jde - 1);
  LAUNCH2D(k_pg_buoy_w, d.its, itf, d.jts, jtf, DEV(float, rw_tend), DEV(const float, p),
           DEV(float, cqw), DEV(const float, muf), DEV(const float, mubf), DEV(const float, c1f),
           DEV(const float, c2f), DEV(const float, rdnw), DEV(const float, rdn), *g,
           DEV(const float, msfty), d, itf, jtf);
}

// ---------------------------------------------------------------------------------------
// diagnose_w: w from the geopotential change (and the lower boundary from terrain flow)
// ---------------------------------------------------------------------------------------
__global__ void k_diagnose_w(const float *ph_tend, const float *ph_new, const float *ph_old,
                             float *w, const float *mut, const float *c1f, const float *c2f,
                             float dt, const float *u, const float *v, const float *ht, float cf1,
                             float cf2, float cf3, float rdx, float rdy, const float *msftx,
                             const float *msfty, wrf_dims d, int itf, int jtf) {
  THREAD_IJ(d.its, itf, d.jts, jtf)
  Idx3 x3(d);
  Idx2 x2(d);
  const long ij = x2(i, j);
  const float ms = msfty[ij];
  w[x3(i, 1, j)] =
      ms * .5f * rdy *
          ((ht[x2(i, j + 1)] - ht[ij]) *
               (cf1 * v[x3(i, 1, j + 1)] + cf2 * v[x3(i, 2, j + 1)] + cf3 * v[x3(i, 3, j + 1)]) +
           (ht[ij] - ht[x2(i, j - 1)]) * (cf1 * v[x3(i, 1, j)] + cf2 * v[x3(i, 2, j)] + cf3 * v[x3(i, 3, j)])) +
      msftx[ij] * .5f * rdx *
          ((ht[x2(i + 1, j)] - ht[ij]) *
               (cf1 * u[x3(i + 1, 1, j)] + cf2 * u[x3(i + 1, 2, j)] + cf3 * u[x3(i + 1, 3, j)]) +
           (ht[ij] - ht[x2(i - 1, j)]) * (cf1 * u[x3(i, 1, j)] + cf2 * u[x3(i, 2, j)] + cf3 * u[x3(i, 3, j)]));
  const float m = mut[ij];
  for (int k = 2; k <= d.kte; ++k) {
    long ik = x3(i, k, j);
    w[ik] = ms * ((ph_new[ik] - ph_old[ik]) / dt - ph_tend[ik] / (K1(c1f, k, d) * m + K1(c2f, k, d))) / wrfc::g;
  }
}
void diagnose_w_hip(const float *ph_tend, const float *ph_new, const float *ph_old, float *w,
                    const float *mut, const float *c1f, const float *c2f, const float *dt,
                    const float *u, const float *v, const float *ht, const float *cf1,
                    const float *cf2, const float *cf3, const float *rdx, const float *rdy,
                    const float *msftx, const float *msfty, const wrf_dims *dp) {
  const wrf_dims d = *dp;
  int itf = std::min(d.ite, d.ide - 1), jtf = std::min(d.jte, d.jde - 1);
  LAUNCH2D(k_diagnose_w, d.its, itf, d.jts, jtf, DEV(const float, ph_tend), DEV(const float, ph_new),
           DEV(const float, ph_old), DEV(float, w), DEV(const float, mut), DEV(const float, c1f),
           DEV(const float, c2f), *dt, DEV(const float, u), DEV(const float, v), DEV(const float, ht),
           *cf1, *cf2, *cf3, *rdx, *rdy, DEV(const float, msftx), DEV(const float, msfty), d, itf, jtf);
}

// ---------------------------------------------------------------------------------------
// horizontal_pressure_gradient: pressure-gradient tendencies of ru/rv (large step).
// Like advance_uv's PG but note the Fortran grouping (a - b + c - d) = ((a-b)+c)-d for the
// geopotential term, and the two-term top-lid dpn with cfn/cfn1.
// ---------------------------------------------------------------------------------------
struct HPGArgs {
  const float *ph, *alt, *p, *pb, *al, *php, *cqu, *cqv, *muu, *muv, *mu, *c1h, *c2h, *fnm, *fnp,
      *rdnw, *msfux, *msfuy, *msfvx, *msfvy;
  float cf1, cf2, cf3, cfn, cfn1, rdx, rdy;
  int nonhydro, top_lid;
};

__device__ inline float hpg_dpn(const HPGArgs &A, const Idx3 &x3, const wrf_dims &d, int i, int j,
                                int k, long o3) {
  const float *p = A.p;
  if (k == 1) {
    long i1 = x3(i, 1, j), i2 = x3(i, 2, j), i3 = x3(i, 3, j);
    return .5f * (A.cf1 * (p[i1 - o3] + p[i1]) + A.cf2 * (p[i2 - o3] + p[i2]) + A.cf3 * (p[i3 - o3] + p[i3]));
  }
  if (k == d.kde) {
    if (!A.top_lid) return 0.f;
    long i1 = x3(i, d.kde - 1, j), i2 = x3(i, d.kde - 2, j);
    return .5f * (A.cfn * (p[i1 - o3] + p[i1]) + A.cfn1 * (p[i2 - o3] + p[i2]));
  }
  long ik = x3(i, k, j), ikm = x3(i, k - 1, j);
  return .5f * (K1(A.fnm, k, d) * (p[ik - o3] + p[ik]) + K1(A.fnp, k, d) * (p[ikm - o3] + p[ikm]));
}

// is_v = 0: ru_tend (neighbour i-1); is_v = 1: rv_tend (neighbour j-1)
__global__ void k_hpg(HPGArgs A, float *tend, wrf_dims d, int is, int ie, int js, int je, int ktf,
                      int is_v) {
  THREAD_IJ(is, ie, js, je)
  Idx3 x3(d);
  Idx2 x2(d);
  const long ij = x2(i, j);
  const long o3 = is_v ? (long)x3.ni * x3.nk : 1, o2 = is_v ? (long)x2.ni : 1;
  const float msfr = is_v ? A.msfvy[ij] / A.msfvx[ij] : A.msfux[ij] / A.msfuy[ij];
  const float rd = is_v ? A.rdy : A.rdx;
  const float mc = is_v ? A.muv[ij] : A.muu[ij];
  const float *cq = is_v ? A.cqv : A.cqu;
  const float mu_n = A.mu[ij - o2], mu_c = A.mu[ij];
  float dpn_lo = A.nonhydro ? hpg_dpn(A, x3, d, i, j, 1, o3) : 0.f;
  for (int k = 1; k <= ktf; ++k) {
    long ik = x3(i, k, j), ikp = x3(i, k + 1, j);
    float c1 = K1(A.c1h, k, d);
    float dp = msfr * .5f * rd * (c1 * mc + K1(A.c2h, k, d)) *
               ((A.ph[ikp] - A.ph[ikp - o3] + A.ph[ik] - A.ph[ik - o3]) +
                (A.alt[ik] + A.alt[ik - o3]) * (A.p[ik] - A.p[ik - o3]) +
                (A.al[ik] + A.al[ik - o3]) * (A.pb[ik] - A.pb[ik - o3]));
    if (A.nonhydro) {
      float dpn_hi = hpg_dpn(A, x3, d, i, j, k + 1, o3);
      dp = dp + msfr * rd * (A.php[ik] - A.php[ik - o3]) *
                    (K1(A.rdnw, k, d) * (dpn_hi - dpn_lo) - .5f * ((c1 * mu_n) + (c1 * mu_c)));
      dpn_lo = dpn_hi;
      tend[ik] = tend[ik] - cq[ik] * dp;
    } else {
      tend[ik] = tend[ik] - dp;
    }
  }
}

void horizontal_pressure_gradient_hip(float *ru_tend, float *rv_tend, const float *ph,
                                      const float *alt, const float *p, const float *pb,
                                      const float *al, const float *php, const float *cqu,
                                      const float *cqv, const float *muu, const float *muv,
                                      const float *mu, const float *c1h, const float *c2h,
                                      const float *fnm, const float *fnp, const float *rdnw,
                                      const float *cf1, const float *cf2, const float *cf3,
                                      const float *cfn, const float *cfn1, const float *rdx,
                                      const float *rdy, const float *msfux, const float *msfuy,
                                      const float *msfvx, const float *msfvy, const float *msftx,
                                      const float *msfty, const int *non_hydrostatic,
                                      const int *top_lid, const int *cfl, const wrf_dims *dp) {
  const wrf_dims d = *dp;
#define CF(x) (cfl[HORIZONTAL_PRESSURE_GRADIENT_##x] != 0)
  const bool specified = CF(SPECIFIED) || CF(NESTED);
  HPGArgs A;
  A.ph = DEV(const float, ph); A.alt = DEV(const float, alt); A.p = DEV(const float, p);
  A.pb = DEV(const float, pb); A.al = DEV(const float, al); A.php = DEV(const float, php);
  A.cqu = DEV(const float, cqu); A.cqv = DEV(const float, cqv);
  A.muu = DEV(const float, muu); A.muv = DEV(const float, muv); A.mu = DEV(const float, mu);
  A.c1h = DEV(const float, c1h); A.c2h = DEV(const float, c2h);
  A.fnm = DEV(const float, fnm); A.fnp = DEV(const float, fnp); A.rdnw = DEV(const float, rdnw);
  A.msfux = DEV(const float, msfux); A.msfuy = DEV(const float, msfuy);
  A.msfvx = DEV(const float, msfvx); A.msfvy = DEV(const float, msfvy);
  A.cf1 = *cf1; A.cf2 = *cf2; A.cf3 = *cf3; A.cfn = *cfn; A.cfn1 = *cfn1;
  A.rdx = *rdx; A.rdy = *rdy; A.nonhydro = *non_hydrostatic; A.top_lid = *top_lid;
  const int ktf = std::min(d.kte, d.kde - 1);
  // rv_tend
  {
    int itf = std::min(d.ite, d.ide - 1), jtf = d.jte, is = d.its, js = d.jts;
    if ((CF(OPEN_YS) || specified || CF(NESTED) || CF(POLAR)) && d.jts == d.jds) js = d.jts + 1;
    if ((CF(OPEN_YE) || specified || CF(NESTED) || CF(POLAR)) && d.jte == d.jde) jtf = jtf - 1;
    LAUNCH2D(k_hpg, is, itf, js, jtf, A, DEV(float, rv_tend), d, is, itf, js, jtf, ktf, 1);
  }
  // ru_tend
  {
    int itf = d.ite, jtf = std::min(d.jte, d.jde - 1), is = d.its, js = d.jts;
    if ((CF(OPEN_XS) || specified || CF(NESTED)) && d.its == d.ids) is = d.its + 1;
    if ((CF(OPEN_XE) || specified || CF(NESTED)) && d.ite == d.ide) itf = itf - 1;
    if (CF(PERIODIC_X)) { is = d.its; itf = d.ite; }
    LAUNCH2D(k_hpg, is, itf, js, jtf, A, DEV(float, ru_tend), d, is, itf, js, jtf, ktf, 0);
  }
#undef CF
}

// ---------------------------------------------------------------------------------------
// coriolis: Coriolis tendencies of ru, rv, rw (pointwise; ranges as in the Fortran)
// ---------------------------------------------------------------------------------------
struct CorArgs {
  const float *ru, *rv, *rw, *msftx, *msfty, *msfux, *msfuy, *msfvx, *msfvy, *f, *e, *sina, *cosa,
      *fzm, *fzp;
  float *ru_tend, *rv_tend, *rw_tend;
};

__global__ void k_coriolis(CorArgs A, wrf_dims d, int u_is, int u_ie, int v_js, int v_je, int ktf) {
  THREAD_IJ(d.its, d.ite, d.jts, d.jte)
  Idx3 x3(d);
  Idx2 x2(d);
  const long ij = x2(i, j), nj3 = (long)x3.ni * x3.nk, nj2 = x2.ni;
  const int je_m = std::min(d.jte, d.jde - 1), ie_m = std::min(d.ide - 1, d.ite);
  if (j <= je_m && i >= u_is && i <= u_ie) {
    const float a1 = (A.msfux[ij] / A.msfuy[ij]) * 0.5f * (A.f[ij] + A.f[ij - 1]);
    const float b1 = 0.5f * (A.e[ij] + A.e[ij - 1]) * 0.5f * (A.cosa[ij] + A.cosa[ij - 1]);
    for (int k = d.kts; k <= ktf; ++k) {
      long ik = x3(i, k, j), ikp = x3(i, k + 1, j);
      A.ru_tend[ik] = A.ru_tend[ik] +
                      a1 * 0.25f * (A.rv[ik - 1 + nj3] + A.rv[ik + nj3] + A.rv[ik - 1] + A.rv[ik]) -
                      b1 * 0.25f * (A.rw[ikp - 1] + A.rw[ik - 1] + A.rw[ikp] + A.rw[ik]);
    }
  }
  if (j >= v_js && j <= v_je && i <= ie_m) {
    const float ms = A.msfvy[ij] / A.msfvx[ij];
    const float a2 = ms * 0.5f * (A.f[ij] + A.f[ij - nj2]);
    const float b2 = ms * 0.5f * (A.e[ij] + A.e[ij - nj2]) * 0.5f * (A.sina[ij] + A.sina[ij - nj2]);
    for (int k = d.kts; k <= ktf; ++k) {
      long ik = x3(i, k, j), ikp = x3(i, k + 1, j);
      A.rv_tend[ik] = A.rv_tend[ik] -
                      a2 * 0.25f * (A.ru[ik] + A.ru[ik + 1] + A.ru[ik - nj3] + A.ru[ik + 1 - nj3]) +
                      b2 * 0.25f * (A.rw[ikp - nj3] + A.rw[ik - nj3] + A.rw[ikp] + A.rw[ik]);
    }
  }
  if (j <= je_m && i <= ie_m) {
    const float e = A.e[ij], ca = A.cosa[ij], sa = A.sina[ij], mr = A.msftx[ij] / A.msfty[ij];
    for (int k = d.kts + 1; k <= ktf; ++k) {
      long ik = x3(i, k, j), ikm = x3(i, k - 1, j);
      float fm = K1(A.fzm, k, d), fp = K1(A.fzp, k, d);
      A.rw_tend[ik] = A.rw_tend[ik] +
                      e * (ca * 0.5f * (fm * (A.ru[ik] + A.ru[ik + 1]) + fp * (A.ru[ikm] + A.ru[ikm + 1])) -
                           mr * sa * 0.5f * (fm * (A.rv[ik] + A.rv[ik + nj3]) + fp * (A.rv[ikm] + A.rv[ikm + nj3])));
    }
  }
}

void coriolis_hip(const float *ru, const float *rv, const float *rw, float *ru_tend, float *rv_tend,
                  float *rw_tend, const float *msftx, const float *msfty, const float *msfux,
                  const float *msfuy, const float *msfvx, const float *msfvy, const float *f,
                  const float *e, const float *sina, const float *cosa, const float *fzm,
                  const float *fzp, const int *cfl, const wrf_dims *dp) {
  const wrf_dims d = *dp;
#define CF(x) (cfl[CORIOLIS_##x] != 0)
  const bool specified = CF(SPECIFIED) || CF(NESTED);
  int u_is = d.its, u_ie = d.ite;
  if (CF(OPEN_XS) || specified || CF(NESTED)) u_is = std::max(d.ids + 1, d.its);
  if (CF(OPEN_XE) || specified || CF(NESTED)) u_ie = std::min(d.ide - 1, d.ite);
  if (CF(PERIODIC_X)) { u_is = d.its; u_ie = d.ite; }
  int v_js = d.jts, v_je = d.jte;
  if (CF(OPEN_YS) || specified || CF(NESTED) || CF(POLAR)) v_js = std::max(d.jds + 1, d.jts);
  if (CF(OPEN_YE) || specified || CF(NESTED) || CF(POLAR)) v_je = std::min(d.jde - 1, d.jte);
#undef CF
  CorArgs A;
  A.ru = DEV(const float, ru); A.rv = DEV(const float, rv); A.rw = DEV(const float, rw);
  A.msftx = DEV(const float, msftx); A.msfty = DEV(const float, msfty);
  A.msfux = DEV(const float, msfux); A.msfuy = DEV(const float, msfuy);
  A.msfvx = DEV(const float, msfvx); A.msfvy = DEV(const float, msfvy);
  A.f = DEV(const float, f); A.e = DEV(const float, e);
  A.sina = DEV(const float, sina); A.cosa = DEV(const float, cosa);
  A.fzm = DEV(const float, fzm); A.fzp = DEV(const float, fzp);
  A.ru_tend = DEV(float, ru_tend); A.rv_tend = DEV(float, rv_tend); A.rw_tend = DEV(float, rw_tend);
  LAUNCH2D(k_coriolis, d.its, d.ite, d.jts, d.jte, A, d, u_is, u_ie, v_js, v_je, std::min(d.kte, d.kde - 1));
}

// ---------------------------------------------------------------------------------------
// calc_mu_uv_1: as calc_mu_uv but from mu alone (no base state)
// ---------------------------------------------------------------------------------------
__global__ void k_calc_mu_uv_1(const float *mu, float *muu, float *muv, wrf_dims d, int px, int py,
                               int ie_mass, int je_mass) {
  THREAD_IJ(d.its, d.ite, d.jts, d.jte)
  Idx2 x2(d);
  const long ij = x2(i, j);
  if (j <= je_mass) {
    const bool w_edge = (d.its == d.ids) && i == d.its;
    const bool e_edge = (d.ite == d.ide) && i == d.ite;
    float v;
    if (e_edge) {
      int im = px ? d.ite : d.ite - 1;
      v = 0.5f * (mu[x2(i - 1, j)] + mu[x2(im, j)]);
    } else if (w_edge) {
      int im = px ? d.its - 1 : d.its;
      v = 0.5f * (mu[ij] + mu[x2(im, j)]);
    } else {
      v = 0.5f * (mu[ij] + mu[ij - 1]);
    }
    muu[ij] = v;
  }
  if (i <= ie_mass) {
    const bool s_edge = (d.jts == d.jds) && j == d.jts;
    const bool n_edge = (d.jte == d.jde) && j == d.jte;
    float v;
    if (n_edge) {
      int jm = py ? d.jte : d.jte - 1;
      v = 0.5f * (mu[x2(i, j - 1)] + mu[x2(i, jm)]);
    } else if (s_edge) {
      int jm = py ? d.jts - 1 : d.jts;
      v = 0.5f * (mu[ij] + mu[x2(i, jm)]);
    } else {
      v = 0.5f * (mu[ij] + mu[x2(i, j - 1)]);
    }
    muv[ij] = v;
  }
}

void calc_mu_uv_1_hip(const float *mu, float *muu, float *muv, const int *cfl, const wrf_dims *dp) {
  const wrf_dims d = *dp;
  LAUNCH2D(k_calc_mu_uv_1, d.its, d.ite, d.jts, d.jte, DEV(const float, mu), DEV(float, muu),
           DEV(float, muv), d, cfl[CALC_MU_UV_1_PERIODIC_X], cfl[CALC_MU_UV_1_PERIODIC_Y],
           std::min(d.ite, d.ide - 1), std::min(d.jte, d.jde - 1));
}

// ---------------------------------------------------------------------------------------
// ww_split, explicit (non-IEVA) branch only: wwE = ww, wwI = 0 on its-1..ite+1 (dispatcher gpu_if)
// ---------------------------------------------------------------------------------------
__global__ void k_ww_split(float *wwe, float *wwi, const float *ww, wrf_dims d, int is, int ie,
                           int js, int je) {
  THREAD_IJ(is, ie, js, je)
  Idx3 x3(d);
  for (int k = d.kts; k <= d.kte; ++k) {
    long ik = x3(i, k, j);
    wwe[ik] = ww[ik];
    wwi[ik] = 0.f;
  }
}

void ww_split_hip(float *wwe, float *wwi, const float *u, const float *v, const float *ww,
                  const float *mut, const float *rdnw, const float *msfty, const float *c1f,
                  const float *c2f, const float *rdx, const float *rdy, const float *msfux,
                  const float *msfuy, const float *msfvx, const float *msfvy, const float *dt,
                  const int *rk_step, const wrf_dims *dp) {
  const wrf_dims d = *dp;
  LAUNCH2D(k_ww_split, d.its - 1, std::min(d.ite, d.ide - 1) + 1, d.jts - 1,
           std::min(d.jte, d.jde - 1) + 1, DEV(float, wwe), DEV(float, wwi), DEV(const float, ww), d,
           d.its - 1, std::min(d.ite, d.ide - 1) + 1, d.jts - 1, std::min(d.jte, d.jde - 1) + 1);
}
