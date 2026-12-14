// phys_tend.hip -- first_rk_step_part2 physics-tendency kernels:
//   calculate_phy_tend (dyn_em/module_em.F; radiation + PBL couplings only, see gpu_if in the spec)
//   add_a2a, add_a2a_ph, add_a2c_u, add_a2c_v (phys/module_physics_addtendc.F, used by update_phy_ten)
//   conv_t_tendf_to_moist (dyn_em/module_big_step_utilities_em.F)
#include "wrf_gpu_protos.h"

#define WRF_PARAM_FIRST_SCALAR 2  // frame/module_state_description.F

#define PT_LAUNCH2D(kern, is, ie, js, je, ...)                                                  \
  do {                                                                                        \
    if ((ie) >= (is) && (je) >= (js)) {                                                       \
      hipLaunchKernelGGL(kern, wrf_grid2d(is, ie, js, je), wrf_block2d(), 0, wrf_gpu_stream(), \
                         __VA_ARGS__);                                                        \
      WRF_KERNEL_POST();                                                                      \
    }                                                                                         \
  } while (0)
#define PT_THREAD_IJ(is, ie, js, je)                             \
  int i = (is) + blockIdx.x * blockDim.x + threadIdx.x;          \
  int j = (js) + blockIdx.y * blockDim.y + threadIdx.y;          \
  if (i > (ie) || j > (je)) return;

// ---------------------------------------------------------------------------------------
// calculate_phy_tend: couple physics tendencies with column mass, R = (c1(k)*mut+c2(k))*R
// ---------------------------------------------------------------------------------------
struct CPTArgs {
  const float *c1, *c2, *mut;
  float *r[7];  // rthraten | rublten rvblten rthblten rqvblten rqcblten rqiblten
  int nr0, nr1;  // range of r[] to scale
};
__global__ void k_calculate_phy_tend(CPTArgs A, wrf_dims d, int itf, int jtf, int ktf) {
  PT_THREAD_IJ(d.its, itf, d.jts, jtf)
  Idx3 x3(d);
  Idx2 x2(d);
  const float mu = A.mut[x2(i, j)];
  for (int k = d.kts; k <= ktf; ++k) {
    const float f = K1(A.c1, k, d) * mu + K1(A.c2, k, d);
    const long ik = x3(i, k, j);
    for (int n = A.nr0; n <= A.nr1; ++n)
      if (A.r[n]) A.r[n][ik] = f * A.r[n][ik];
  }
}

void calculate_phy_tend_hip(const float *c1, const float *c2, const float *mut, const float *muu,
                            const float *muv, const float *pi3d, float *rthraten, float *rublten,
                            float *rvblten, float *rthblten, float *rqvblten, float *rqcblten,
                            float *rqiblten, float *rucuten, float *rvcuten, float *rthcuten,
                            float *rqvcuten, float *rqccuten, float *rqrcuten, float *rqicuten,
                            float *rqscuten, float *rushten, float *rvshten, float *rthshten,
                            float *rqvshten, float *rqcshten, float *rqrshten, float *rqishten,
                            float *rqsshten, float *rqgshten, float *rundgdten, float *rvndgdten,
                            float *rthndgdten, float *rqvndgdten, float *rmundgdten,
                            float *ruiauten, float *rviauten, float *rthiauten, float *rqviauten,
                            float *rqciauten, float *rqriauten, float *rqiiauten, float *rqsiauten,
                            float *rqgiauten, float *rmuiauten, float *rphiauten,
                            const float *u_iau, const float *v_iau, const float *t_iau,
                            const float *ph_iau, const float *mu_iau, const float *qv_iau,
                            const float *qc_iau, const float *qr_iau, const float *qi_iau,
                            const float *qs_iau, const float *qg_iau, const int *itimestep,
                            float *scalar, float *scalar_tend, const int *num_scalar,
                            float *tracer, float *tracer_tend, const int *num_tracer,
                            const int *cfi, const int *cxi, const wrf_dims *dp) {
  // cumulus, shallow cumulus, FDDA, IAU, scalar/tracer couplings are excluded by gpu_if
  const wrf_dims d = *dp;
  const bool ra = cfi[CALCULATE_PHY_TEND_RA_LW_PHYSICS] > 0 || cfi[CALCULATE_PHY_TEND_RA_SW_PHYSICS] > 0;
  const bool bl = cfi[CALCULATE_PHY_TEND_BL_PBL_PHYSICS] > 0;
  if (!ra && !bl) return;
  CPTArgs A;
  A.c1 = DEV(const float, c1);
  A.c2 = DEV(const float, c2);
  A.mut = DEV(const float, mut);
  for (int n = 0; n < 7; ++n) A.r[n] = nullptr;
  if (ra) A.r[0] = DEV(float, rthraten);
  if (bl) {
    A.r[1] = DEV(float, rublten);
    A.r[2] = DEV(float, rvblten);
    A.r[3] = DEV(float, rthblten);
    if (cxi[CALCULATE_PHY_TEND_X_P_QV] >= WRF_PARAM_FIRST_SCALAR) A.r[4] = DEV(float, rqvblten);
    if (cxi[CALCULATE_PHY_TEND_X_P_QC] >= WRF_PARAM_FIRST_SCALAR) A.r[5] = DEV(float, rqcblten);
    if (cxi[CALCULATE_PHY_TEND_X_P_QI] >= WRF_PARAM_FIRST_SCALAR) A.r[6] = DEV(float, rqiblten);
  }
  A.nr0 = ra ? 0 : 1;
  A.nr1 = bl ? 6 : 0;
  const int itf = std::min(d.ite, d.ide - 1), jtf = std::min(d.jte, d.jde - 1),
            ktf = std::min(d.kte, d.kde - 1);
  PT_LAUNCH2D(k_calculate_phy_tend, d.its, itf, d.jts, jtf, A, d, itf, jtf, ktf);
}

// ---------------------------------------------------------------------------------------
// add_a2a / add_a2a_ph / add_a2c_u / add_a2c_v: lvar += rvar (mass point) or its average
// to the u / v point. stag: 0 a2a, 1 a2c_u, 2 a2c_v.
// ---------------------------------------------------------------------------------------
__global__ void k_add_a2x(float *lvar, const float *rvar, wrf_dims d, int is, int ie, int js,
                          int je, int ks, int ke, int stag) {
  PT_THREAD_IJ(is, ie, js, je)
  Idx3 x3(d);
  const long sj = (long)x3.ni * x3.nk;
  for (int k = ks; k <= ke; ++k) {
    const long ik = x3(i, k, j);
    if (stag == 0)
      lvar[ik] = lvar[ik] + rvar[ik];
    else if (stag == 1)
      lvar[ik] = lvar[ik] + 0.5f * (rvar[ik] + rvar[ik - 1]);
    else
      lvar[ik] = lvar[ik] + 0.5f * (rvar[ik] + rvar[ik - sj]);
  }
}

// kind: 0 add_a2a, 1 add_a2a_ph, 2 add_a2c_u, 3 add_a2c_v (ranges as in the Fortran)
static void add_a2x(float *lvar, const float *rvar, const int *cfl, const wrf_dims *dp, int kind) {
  const wrf_dims d = *dp;
  // cfl order identical for the four routines: specified, nested, periodic_x
  const bool spec = cfl[ADD_A2A_SPECIFIED] || cfl[ADD_A2A_NESTED], perx = cfl[ADD_A2A_PERIODIC_X];
  int is = d.its, ie, js = d.jts, je;
  int ks = d.kts, ke = std::min(d.kte, d.kde - 1);
  ie = (kind == 2) ? d.ite : std::min(d.ite, d.ide - 1);
  je = (kind == 3) ? d.jte : std::min(d.jte, d.jde - 1);
  if (spec) {
    is = std::max(d.ids + 1, d.its);
    ie = (kind == 2) ? std::min(d.ide - 1, d.ite) : std::min(d.ide - 2, d.ite);
    js = std::max(d.jds + 1, d.jts);
    je = (kind == 3) ? std::min(d.jde - 1, d.jte) : std::min(d.jde - 2, d.jte);
  }
  if (perx) {
    is = d.its;
    ie = (kind == 2) ? d.ite : std::min(d.ite, d.ide - 1);
  }
  if (kind == 1 || kind == 3) ke = d.kte;
  const int stag = kind == 2 ? 1 : (kind == 3 ? 2 : 0);
  PT_LAUNCH2D(k_add_a2x, is, ie, js, je, DEV(float, lvar), DEV(const float, rvar), d, is, ie, js,
              je, ks, ke, stag);
}
void add_a2a_hip(float *lvar, const float *rvar, const int *cfl, const wrf_dims *d) {
  add_a2x(lvar, rvar, cfl, d, 0);
}
void add_a2a_ph_hip(float *lvar, const float *rvar, const int *cfl, const wrf_dims *d) {
  add_a2x(lvar, rvar, cfl, d, 1);
}
void add_a2c_u_hip(float *lvar, const float *rvar, const int *cfl, const wrf_dims *d) {
  add_a2x(lvar, rvar, cfl, d, 2);
}
void add_a2c_v_hip(float *lvar, const float *rvar, const int *cfl, const wrf_dims *d) {
  add_a2x(lvar, rvar, cfl, d, 3);
}

// ---------------------------------------------------------------------------------------
// conv_t_tendf_to_moist: dry theta tendency -> moist theta (use_theta_m=1)
// ---------------------------------------------------------------------------------------
__global__ void k_conv_t_tendf_to_moist(const float *t_1, const float *qv, float *t_tendf,
                                        const float *qv_tend, wrf_dims d, int itf, int jtf) {
  PT_THREAD_IJ(d.its, itf, d.jts, jtf)
  Idx3 x3(d);
  const float rvrd = wrfc::r_v / wrfc::r_d;
  for (int k = d.kts; k <= d.kte - 1; ++k) {
    const long ik = x3(i, k, j);
    const float q = qv[ik];
    t_tendf[ik] = (1.f + rvrd * q) * t_tendf[ik] +
                  rvrd * (t_1[ik] + wrfc::t0) / (1.f + rvrd * q) * qv_tend[ik];
  }
}
void conv_t_tendf_to_moist_hip(const float *t_1, const float *moist_old, float *t_tendf,
                               const float *moist_tend, const wrf_dims *dp) {
  const wrf_dims d = *dp;
  const int itf = std::min(d.ite, d.ide - 1), jtf = std::min(d.jte, d.jde - 1);
  PT_LAUNCH2D(k_conv_t_tendf_to_moist, d.its, itf, d.jts, jtf, DEV(const float, t_1),
              DEV(const float, moist_old), DEV(float, t_tendf), DEV(const float, moist_tend), d,
              itf, jtf);
}

// ---------------------------------------------------------------------------------------
// moist_physics_prep_em / moist_physics_finish_em (dyn_em/module_big_step_utilities_em.F):
// the pointwise glue around microphysics_driver in solve_em. One thread per column; the
// expressions keep the Fortran evaluation order (built with -ffp-contract=off).
// ---------------------------------------------------------------------------------------
struct MPPArgs {
  const float *t_new, *al, *alb, *p, *pb, *ph, *phb, *qv, *qc, *fzm, *fzp;
  float *rho, *p8w, *th_phy, *pii, *pf, *z, *z_at_w, *dz8w, *h_diabatic, *qv_diabatic,
      *qc_diabatic;
  float t0, p0;
  int theta_m;
};
__global__ void k_moist_physics_prep_em(MPPArgs A, wrf_dims d, int ie, int je, int ke) {
  PT_THREAD_IJ(d.its, ie, d.jts, je)
  Idx3 x3(d);
  const float rvrd = wrfc::r_v / wrfc::r_d;
  constexpr float rcp = wrfc::r_d / wrfc::cp;
  for (int k = d.kts; k <= d.kte; ++k) {
    const long ik = x3(i, k, j);
    A.z_at_w[ik] = (A.ph[ik] + A.phb[ik]) / wrfc::g;
  }
  for (int k = d.kts; k <= d.kte - 1; ++k)
    A.dz8w[x3(i, k, j)] = A.z_at_w[x3(i, k + 1, j)] - A.z_at_w[x3(i, k, j)];
  A.dz8w[x3(i, d.kte, j)] = 0.f;
  for (int k = d.kts; k <= ke; ++k) {
    const long ik = x3(i, k, j);
    float th;
    if (A.theta_m)
      th = (A.t_new[ik] + A.t0) / (1.f + rvrd * A.qv[ik]);
    else
      th = A.t_new[ik] + A.t0;
    A.th_phy[ik] = th;
    A.h_diabatic[ik] = th;
    A.qv_diabatic[ik] = A.qv[ik];
    A.qc_diabatic[ik] = A.qc[ik];
    A.rho[ik] = 1.f / (A.al[ik] + A.alb[ik]);
    A.pii[ik] = wrfm::powf((A.p[ik] + A.pb[ik]) / A.p0, rcp);
    A.z[ik] = 0.5f * (A.z_at_w[ik] + A.z_at_w[x3(i, k + 1, j)]);
    A.pf[ik] = A.p[ik] + A.pb[ik];
  }
  for (int k = 2; k <= ke; ++k) {
    const long ik = x3(i, k, j);
    A.p8w[ik] = K1(A.fzm, k, d) * A.pf[ik] + K1(A.fzp, k, d) * A.pf[x3(i, k - 1, j)];
  }
  {
    float z0 = A.z_at_w[x3(i, 1, j)], z1 = A.z[x3(i, 1, j)], z2 = A.z[x3(i, 2, j)];
    float w1 = (z0 - z2) / (z1 - z2), w2 = 1.f - w1;
    A.p8w[x3(i, 1, j)] = w1 * A.pf[x3(i, 1, j)] + w2 * A.pf[x3(i, 2, j)];
    z0 = A.z_at_w[x3(i, d.kte, j)];
    z1 = A.z[x3(i, ke, j)];
    z2 = A.z[x3(i, ke - 1, j)];
    w1 = (z0 - z2) / (z1 - z2);
    w2 = 1.f - w1;
    A.p8w[x3(i, d.kde, j)] = wrfm::expf(w1 * wrfm::logf(A.pf[x3(i, d.kde - 1, j)]) +
                                        w2 * wrfm::logf(A.pf[x3(i, d.kde - 2, j)]));
  }
}
void moist_physics_prep_em_hip(float *t_new, float *t_old, const float *t0, float *rho,
                               const float *al, const float *alb, const float *p, float *p8w,
                               const float *p0, const float *pb, const float *ph,
                               const float *phb, float *th_phy, float *pii, float *pf, float *z,
                               float *z_at_w, float *dz8w, const float *dt, float *h_diabatic,
                               const float *qv, float *qv_diabatic, const float *qc,
                               float *qc_diabatic, const float *fzm, const float *fzp,
                               const int *cfi, const int *cxi, const wrf_dims *dp) {
  (void)t_old; (void)dt;
  const wrf_dims d = *dp;
  const int ie = std::min(d.ite, d.ide - 1), je = std::min(d.jte, d.jde - 1);
  const int ke = std::min(d.kte, d.kde - 1);
  MPPArgs A;
  A.t_new = DEV(const float, t_new); A.al = DEV(const float, al); A.alb = DEV(const float, alb);
  A.p = DEV(const float, p); A.pb = DEV(const float, pb); A.ph = DEV(const float, ph);
  A.phb = DEV(const float, phb); A.qv = DEV(const float, qv); A.qc = DEV(const float, qc);
  A.fzm = DEV(const float, fzm); A.fzp = DEV(const float, fzp);
  A.rho = DEV(float, rho); A.p8w = DEV(float, p8w); A.th_phy = DEV(float, th_phy);
  A.pii = DEV(float, pii); A.pf = DEV(float, pf); A.z = DEV(float, z);
  A.z_at_w = DEV(float, z_at_w); A.dz8w = DEV(float, dz8w);
  A.h_diabatic = DEV(float, h_diabatic); A.qv_diabatic = DEV(float, qv_diabatic);
  A.qc_diabatic = DEV(float, qc_diabatic);
  A.t0 = *t0; A.p0 = *p0;
  A.theta_m = cfi[MOIST_PHYSICS_PREP_EM_USE_THETA_M] == 1 &&
              cxi[MOIST_PHYSICS_PREP_EM_X_P_QV] >= WRF_PARAM_FIRST_SCALAR;
  PT_LAUNCH2D(k_moist_physics_prep_em, d.its, ie, d.jts, je, A, d, ie, je, ke);
}

struct MPFArgs {
  float *t_new, *h_diabatic, *qv_diabatic, *qc_diabatic, *th_phy_m_t0;
  const float *th_phy, *qv, *qc;
  float t0, dt, lim;
  int theta_m, heating;
};
__global__ void k_moist_physics_finish_em(MPFArgs A, wrf_dims d, int ie, int je, int ke) {
  PT_THREAD_IJ(d.its, ie, d.jts, je)
  Idx3 x3(d);
  const float rvrd = wrfc::r_v / wrfc::r_d;
  for (int k = d.kts; k <= ke; ++k) {
    const long ik = x3(i, k, j);
    if (!A.heating) {
      A.h_diabatic[ik] = 0.f;
      A.qv_diabatic[ik] = 0.f;
      A.qc_diabatic[ik] = 0.f;
      continue;
    }
    float mpten = A.th_phy[ik] - A.h_diabatic[ik];
    const float qvten = A.qv[ik] - A.qv_diabatic[ik];
    const float qcten = A.qc[ik] - A.qc_diabatic[ik];
    mpten = fminf(A.lim * A.dt, mpten);
    mpten = fmaxf(-A.lim * A.dt, mpten);
    if (A.theta_m) {
      const float tn = A.h_diabatic[ik] * (1.f + rvrd * A.qv_diabatic[ik]) +
                       mpten * (1.f + rvrd * A.qv[ik]) + rvrd * qvten * A.th_phy[ik] - A.t0;
      A.t_new[ik] = tn;
      A.th_phy_m_t0[ik] = (tn + A.t0) / (1.f + rvrd * A.qv[ik]) - A.t0;
      A.h_diabatic[ik] = (mpten * (1.f + rvrd * A.qv[ik]) + rvrd * qvten * A.th_phy[ik]) / A.dt;
    } else {
      const float tn = A.t_new[ik] + mpten;
      A.t_new[ik] = tn;
      A.th_phy_m_t0[ik] = tn;
      A.h_diabatic[ik] = mpten / A.dt;
    }
    A.qv_diabatic[ik] = qvten / A.dt;
    A.qc_diabatic[ik] = qcten / A.dt;
  }
}
void moist_physics_finish_em_hip(float *t_new, float *t_old, const float *t0, float *mut,
                                 float *th_phy, float *h_diabatic, const float *dt,
                                 const float *qv, float *qv_diabatic, const float *qc,
                                 float *qc_diabatic, float *th_phy_m_t0, const int *cfi,
                                 const float *cfr, const int *cxi, const wrf_dims *dp) {
  (void)t_old; (void)mut;
  const wrf_dims d = *dp;
  const int ie = std::min(d.ite, d.ide - 1), je = std::min(d.jte, d.jde - 1);
  const int ke = std::min(d.kte, d.kde - 1);
  MPFArgs A;
  A.t_new = DEV(float, t_new); A.h_diabatic = DEV(float, h_diabatic);
  A.qv_diabatic = DEV(float, qv_diabatic); A.qc_diabatic = DEV(float, qc_diabatic);
  A.th_phy_m_t0 = DEV(float, th_phy_m_t0); A.th_phy = DEV(const float, th_phy);
  A.qv = DEV(const float, qv); A.qc = DEV(const float, qc);
  A.t0 = *t0; A.dt = *dt; A.lim = cfr[MOIST_PHYSICS_FINISH_EM_MP_TEND_LIM];
  A.theta_m = cfi[MOIST_PHYSICS_FINISH_EM_USE_THETA_M] == 1 &&
              cxi[MOIST_PHYSICS_FINISH_EM_X_P_QV] >= WRF_PARAM_FIRST_SCALAR;
  A.heating = cfi[MOIST_PHYSICS_FINISH_EM_NO_MP_HEATING] == 0;
  PT_LAUNCH2D(k_moist_physics_finish_em, d.its, ie, d.jts, je, A, d, ie, je, ke);
}


// ---------------------------------------------------------------------------------------
// phy_prep (dyn_em/module_big_step_utilities_em.F): diagnostics for the physics drivers in
// first_rk_step_part1. One thread per column, Fortran evaluation order kept.
// ---------------------------------------------------------------------------------------
struct PPArgs {
  const float *mut, *c1h, *c2h, *u, *v, *p, *pb, *alt, *ph, *phb, *t, *moist, *dnw, *fzm, *fzp;
  float *rho, *th_phy, *th_phy_m_t0, *p_phy, *pi_phy, *u_phy, *v_phy, *p8w, *t_phy, *t8w, *z,
      *z_at_w, *dz8w, *p_hyd, *p_hyd_w;
  float p_top;
  int theta_m, n_moist, p_qv;
};
__global__ void k_phy_prep(PPArgs A, wrf_dims d, int ie, int je, int ke) {
  PT_THREAD_IJ(d.its, ie, d.jts, je)
  Idx3 x3(d);
  const long n3 = (long)(d.ime - d.ims + 1) * (d.kme - d.kms + 1) * (d.jme - d.jms + 1);
  const float *qv = A.moist + (long)(A.p_qv - 1) * n3;
  constexpr float rcp = wrfc::r_d / wrfc::cp;
  const float rvrd = wrfc::r_v / wrfc::r_d;
  for (int k = d.kts; k <= ke; ++k) {
    const long ik = x3(i, k, j);
    float th;
    if (A.theta_m)
      th = (A.t[ik] + wrfc::t0) / (1.f + rvrd * qv[ik]);
    else
      th = A.t[ik] + wrfc::t0;
    A.th_phy[ik] = th;
    A.th_phy_m_t0[ik] = th - wrfc::t0;
    const float pp = A.p[ik] + A.pb[ik];
    A.p_phy[ik] = pp;
    const float pi = wrfm::powf(pp / wrfc::p1000mb, rcp);
    A.pi_phy[ik] = pi;
    A.t_phy[ik] = th * pi;
    A.rho[ik] = 1.f / A.alt[ik] * (1.f + qv[ik]);
    A.u_phy[ik] = 0.5f * (A.u[ik] + A.u[x3(i + 1, k, j)]);
    A.v_phy[ik] = 0.5f * (A.v[ik] + A.v[x3(i, k, j + 1)]);
  }
  for (int k = d.kts; k <= d.kte; ++k) {
    const long ik = x3(i, k, j);
    A.z_at_w[ik] = (A.phb[ik] + A.ph[ik]) / wrfc::g;
  }
  for (int k = d.kts; k <= d.kte - 1; ++k)
    A.dz8w[x3(i, k, j)] = A.z_at_w[x3(i, k + 1, j)] - A.z_at_w[x3(i, k, j)];
  A.dz8w[x3(i, d.kte, j)] = 0.f;
  for (int k = d.kts; k <= ke; ++k)
    A.z[x3(i, k, j)] = 0.5f * (A.z_at_w[x3(i, k, j)] + A.z_at_w[x3(i, k + 1, j)]);
  for (int k = 2; k <= ke; ++k) {
    const long ik = x3(i, k, j), km = x3(i, k - 1, j);
    A.p8w[ik] = K1(A.fzm, k, d) * A.p_phy[ik] + K1(A.fzp, k, d) * A.p_phy[km];
    A.t8w[ik] = K1(A.fzm, k, d) * A.t_phy[ik] + K1(A.fzp, k, d) * A.t_phy[km];
  }
  {
    const long k1 = x3(i, 1, j), k2 = x3(i, 2, j);
    float z0 = A.z_at_w[k1], z1 = A.z[k1], z2 = A.z[k2];
    float w1 = (z0 - z2) / (z1 - z2), w2 = 1.f - w1;
    A.p8w[k1] = w1 * A.p_phy[k1] + w2 * A.p_phy[k2];
    A.t8w[k1] = w1 * A.t_phy[k1] + w2 * A.t_phy[k2];
    z0 = A.z_at_w[x3(i, d.kte, j)];
    z1 = A.z[x3(i, ke, j)];
    z2 = A.z[x3(i, ke - 1, j)];
    w1 = (z0 - z2) / (z1 - z2);
    w2 = 1.f - w1;
    const long a = x3(i, d.kde - 1, j), b = x3(i, d.kde - 2, j);
    A.p8w[x3(i, d.kde, j)] =
        wrfm::expf(w1 * wrfm::logf(A.p_phy[a]) + w2 * wrfm::logf(A.p_phy[b]));
    A.t8w[x3(i, d.kde, j)] = w1 * A.t_phy[a] + w2 * A.t_phy[b];
  }
  const float mu = A.mut[(i - d.ims) + (long)(j - d.jms) * (d.ime - d.ims + 1)];
  A.p_hyd_w[x3(i, d.kte, j)] = A.p_top;
  for (int k = d.kte - 1; k >= d.kts; --k) {
    const long ik = x3(i, k, j);
    float qtot = 0.f;
    for (int n = WRF_PARAM_FIRST_SCALAR; n <= A.n_moist; ++n) qtot = qtot + A.moist[(n - 1) * n3 + ik];
    A.p_hyd_w[ik] = A.p_hyd_w[x3(i, k + 1, j)] -
                    (1.f + qtot) * (K1(A.c1h, k, d) * mu + K1(A.c2h, k, d)) * K1(A.dnw, k, d);
  }
  for (int k = d.kts; k <= ke; ++k) {
    const long ik = x3(i, k, j);
    A.p_hyd[ik] = 0.5f * (A.p_hyd_w[ik] + A.p_hyd_w[x3(i, k + 1, j)]);
  }
}
void phy_prep_hip(const float *mut, const float *muu, const float *muv, const float *c1h,
                  const float *c2h, const float *c1f, const float *c2f, const float *u,
                  const float *v, const float *p, const float *pb, const float *alt,
                  const float *ph, const float *phb, const float *t, const float *moist,
                  const int *n_moist, float *rho, float *th_phy, float *th_phy_m_t0,
                  float *p_phy, float *pi_phy, float *u_phy, float *v_phy, float *p8w,
                  float *t_phy, float *t8w, float *z, float *z_at_w, float *dz8w, float *p_hyd,
                  float *p_hyd_w, const float *dnw, const float *fzm, const float *fzp,
                  const float *znw, const float *p_top, const int *cfi, const int *cxi,
                  const wrf_dims *dp) {
  (void)muu; (void)muv; (void)c1f; (void)c2f; (void)znw;
  const wrf_dims d = *dp;
  const int ie = std::min(d.ite, d.ide - 1), je = std::min(d.jte, d.jde - 1);
  const int ke = std::min(d.kte, d.kde - 1);
  PPArgs A;
  A.mut = DEV(const float, mut); A.c1h = DEV(const float, c1h); A.c2h = DEV(const float, c2h);
  A.u = DEV(const float, u); A.v = DEV(const float, v); A.p = DEV(const float, p);
  A.pb = DEV(const float, pb); A.alt = DEV(const float, alt); A.ph = DEV(const float, ph);
  A.phb = DEV(const float, phb); A.t = DEV(const float, t); A.moist = DEV(const float, moist);
  A.dnw = DEV(const float, dnw); A.fzm = DEV(const float, fzm); A.fzp = DEV(const float, fzp);
  A.rho = DEV(float, rho); A.th_phy = DEV(float, th_phy); A.th_phy_m_t0 = DEV(float, th_phy_m_t0);
  A.p_phy = DEV(float, p_phy); A.pi_phy = DEV(float, pi_phy); A.u_phy = DEV(float, u_phy);
  A.v_phy = DEV(float, v_phy); A.p8w = DEV(float, p8w); A.t_phy = DEV(float, t_phy);
  A.t8w = DEV(float, t8w); A.z = DEV(float, z); A.z_at_w = DEV(float, z_at_w);
  A.dz8w = DEV(float, dz8w); A.p_hyd = DEV(float, p_hyd); A.p_hyd_w = DEV(float, p_hyd_w);
  A.p_top = *p_top;
  A.n_moist = *n_moist;
  A.p_qv = cxi[PHY_PREP_X_P_QV];
  A.theta_m = cfi[PHY_PREP_USE_THETA_M] == 1 && A.p_qv >= WRF_PARAM_FIRST_SCALAR;
  PT_LAUNCH2D(k_phy_prep, d.its, ie, d.jts, je, A, d, ie, je, ke);
}
// ---------------------------------------------------------------------------------------
// phy_prep_part2 (dyn_em/module_big_step_utilities_em.F): R = R/(c1(k)*mut+c2(k)) for the
// radiation and PBL tendencies (the inverse of calculate_phy_tend)
// ---------------------------------------------------------------------------------------
struct PPP2Args {
  const float *c1, *c2, *mut;
  float *r[7];  // rthraten | rublten rvblten rthblten rqvblten rqcblten rqiblten (nullable)
};
__global__ void k_phy_prep_part2(PPP2Args A, wrf_dims d, int itf, int jtf, int ktf) {
  PT_THREAD_IJ(d.its, itf, d.jts, jtf)
  Idx3 x3(d);
  Idx2 x2(d);
  const float mu = A.mut[x2(i, j)];
  for (int k = d.kts; k <= ktf; ++k) {
    const long ik = x3(i, k, j);
    for (int n = 0; n < 7; ++n)
      if (A.r[n]) A.r[n][ik] = A.r[n][ik] / (K1(A.c1, k, d) * mu + K1(A.c2, k, d));
  }
}
void phy_prep_part2_hip(const float *mut, const float *, const float *, const float *c1h,
                        const float *c2h, const float *, const float *, float *rthraten,
                        float *rthblten, float *rublten, float *rvblten, float *rqvblten,
                        float *rqcblten, float *rqiblten, float *, float *, float *, float *,
                        float *, float *, float *, float *, float *, float *, float *, float *,
                        float *, float *, float *, float *, float *, float *, float *, float *,
                        float *, float *, float *, float *, float *, const float *, float *,
                        const float *, const int *cfi, const int *cxi, const wrf_dims *dp) {
  const wrf_dims d = *dp;
  const int itf = std::min(d.ite, d.ide - 1), jtf = std::min(d.jte, d.jde - 1);
  const int ktf = std::min(d.kte, d.kde - 1);
  const bool ra = cfi[PHY_PREP_PART2_RA_LW_PHYSICS] > 0 || cfi[PHY_PREP_PART2_RA_SW_PHYSICS] > 0;
  const bool pbl = cfi[PHY_PREP_PART2_BL_PBL_PHYSICS] > 0;
  if (!ra && !pbl) return;
  PPP2Args A;
  A.c1 = DEV(const float, c1h); A.c2 = DEV(const float, c2h); A.mut = DEV(const float, mut);
  for (int n = 0; n < 7; ++n) A.r[n] = nullptr;
  if (ra) A.r[0] = DEV(float, rthraten);
  if (pbl) {
    // Fortran order per point: rublten, rvblten, rthblten, then qv/qc/qi (independent fields)
    A.r[1] = DEV(float, rublten); A.r[2] = DEV(float, rvblten); A.r[3] = DEV(float, rthblten);
    if (cxi[PHY_PREP_PART2_X_P_QV] >= WRF_PARAM_FIRST_SCALAR) A.r[4] = DEV(float, rqvblten);
    if (cxi[PHY_PREP_PART2_X_P_QC] >= WRF_PARAM_FIRST_SCALAR) A.r[5] = DEV(float, rqcblten);
    if (cxi[PHY_PREP_PART2_X_P_QI] >= WRF_PARAM_FIRST_SCALAR) A.r[6] = DEV(float, rqiblten);
  }
  PT_LAUNCH2D(k_phy_prep_part2, d.its, itf, d.jts, jtf, A, d, itf, jtf, ktf);
}
// ---------------------------------------------------------------------------------------
// Driver glue before the surface layer (sfc_uv_prep, phys/module_sf_sfclayrev.F) and YSU
// (pbl_uv_prep, phys/module_bl_ysu.F): u/v + frame motion (- surface currents at kts),
// PSFC = p8w(kts) and (PBL) zeroing of the PBL tendencies over kts..min(kte+1,kde).
// Loops over its..ite / jts..jte as passed (the drivers pass the clipped tile bounds).
// ---------------------------------------------------------------------------------------
struct UVPrepArgs {
  const float *u_phy, *v_phy, *p8w, *uoce, *voce;
  float *u_tmp, *v_tmp, *psfc;
  float *ten[6];  // rthblten rublten rvblten rqvblten rqcblten rqiblten (nullable)
  float uf, vf;
  int psfc_k;  // level of p8w taken as PSFC
};
__global__ void k_uv_prep(UVPrepArgs A, wrf_dims d) {
  PT_THREAD_IJ(d.its, d.ite, d.jts, d.jte)
  Idx3 x3(d);
  Idx2 x2(d);
  for (int k = d.kts; k <= d.kte; ++k) {
    const long ik = x3(i, k, j);
    A.v_tmp[ik] = A.v_phy[ik] + A.vf;
    A.u_tmp[ik] = A.u_phy[ik] + A.uf;
  }
  if (A.uoce) {
    const long ik = x3(i, d.kts, j);
    A.u_tmp[ik] = A.u_tmp[ik] - A.uoce[x2(i, j)];
    A.v_tmp[ik] = A.v_tmp[ik] - A.voce[x2(i, j)];
  }
  A.psfc[x2(i, j)] = A.p8w[x3(i, A.psfc_k, j)];
  const int kz = std::min(d.kte + 1, d.kde);
  for (int n = 0; n < 6; ++n)
    if (A.ten[n])
      for (int k = d.kts; k <= kz; ++k) A.ten[n][x3(i, k, j)] = 0.f;
}
void sfc_uv_prep_hip(const float *u_phy, const float *v_phy, const float *p8w, const float *uoce,
                     const float *voce, float *u_phytmp, float *v_phytmp, float *psfc,
                     const float *u_frame, const float *v_frame, const wrf_dims *dp) {
  const wrf_dims d = *dp;
  UVPrepArgs A = {};
  A.u_phy = DEV(const float, u_phy); A.v_phy = DEV(const float, v_phy);
  A.p8w = DEV(const float, p8w); A.uoce = DEV(const float, uoce); A.voce = DEV(const float, voce);
  A.u_tmp = DEV(float, u_phytmp); A.v_tmp = DEV(float, v_phytmp); A.psfc = DEV(float, psfc);
  A.uf = *u_frame; A.vf = *v_frame; A.psfc_k = d.kts;
  PT_LAUNCH2D(k_uv_prep, d.its, d.ite, d.jts, d.jte, A, d);
}
void pbl_uv_prep_hip(const float *u_phy, const float *v_phy, const float *p8w, float *u_phytmp,
                     float *v_phytmp, float *psfc, float *rthblten, float *rublten,
                     float *rvblten, float *rqvblten, float *rqcblten, float *rqiblten,
                     const float *u_frame, const float *v_frame, const int *flag_qi,
                     const wrf_dims *dp) {
  const wrf_dims d = *dp;
  UVPrepArgs A = {};
  A.u_phy = DEV(const float, u_phy); A.v_phy = DEV(const float, v_phy);
  A.p8w = DEV(const float, p8w);
  A.u_tmp = DEV(float, u_phytmp); A.v_tmp = DEV(float, v_phytmp); A.psfc = DEV(float, psfc);
  A.ten[0] = DEV(float, rthblten); A.ten[1] = DEV(float, rublten); A.ten[2] = DEV(float, rvblten);
  A.ten[3] = DEV(float, rqvblten); A.ten[4] = DEV(float, rqcblten);
  if (*flag_qi) A.ten[5] = DEV(float, rqiblten);
  A.uf = *u_frame; A.vf = *v_frame; A.psfc_k = d.kms;
  PT_LAUNCH2D(k_uv_prep, d.its, d.ite, d.jts, d.jte, A, d);
}
// ---------------------------------------------------------------------------------------
// update_th_phy_m_t0 (dyn_em/module_em.F): diagnostics_driver update_phys_fields on the device.
// ---------------------------------------------------------------------------------------
__global__ void k_upd_thm(float *thm, const float *t2, const float *qv, int use_tm, wrf_dims d,
                          int ie, int je) {
  PT_THREAD_IJ(d.its, ie, d.jts, je)
  Idx3 x3(d);
  const float c = 461.6f / 287.f;  // R_v/R_d as folded by gfortran (single precision)
  for (int k = d.kts; k <= d.kde - 1; ++k) {
    const long ik = x3(i, k, j);
    thm[ik] = use_tm == 1 ? (t2[ik] + 300.f) / (1.f + c * qv[ik]) - 300.f : t2[ik];
  }
}
void update_th_phy_m_t0_hip(const int *use_theta_m, float *th_phy_m_t0, const float *t_2,
                            const float *qv, const wrf_dims *dp) {
  const wrf_dims d = *dp;
  const int ie = std::min(d.ite, d.ide - 1), je = std::min(d.jte, d.jde - 1);
  PT_LAUNCH2D(k_upd_thm, d.its, ie, d.jts, je, DEV(float, th_phy_m_t0), DEV(const float, t_2),
              DEV(const float, qv), *use_theta_m, d, ie, je);
}
