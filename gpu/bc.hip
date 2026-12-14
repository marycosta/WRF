// bc.hip -- lateral boundary kernels: ports of share/module_bc.F (spec_bdyupdate,
// zero_grad_bdy) and dyn_em/module_bc_em.F (spec_bdyupdate_ph).
#include "wrf_gpu_protos.h"
#include <cstring>

// Geometry of the specified-zone strips shared by the spec_* / zero_grad routines.
// Strips (Fortran order): south, north, west, east. The x-strips exclude corners that belong
// to the y-strips (b_dist logic), so in practice a point is in at most one strip; the
// membership mask is still applied in Fortran order to be exact if they ever overlap.
struct BdyGeom {
  int ibs, ibe, itf, jbs, jbe, jtf, ktf, sz, periodic_x, its, jts, kts;
};

enum { BDY_S = 1, BDY_N = 2, BDY_W = 4, BDY_E = 8 };

__host__ inline BdyGeom bdy_geom(const wrf_dims &d, int var, int spec_zone, int periodic_x,
                                 char kfull_a, char kfull_b) {
  // variable code: Fortran passes ICHAR of 'u','v','m','h','w', ... (upper case accepted)
  char v = (char)var;
  if (v >= 'A' && v <= 'Z') v = v - 'A' + 'a';
  BdyGeom g;
  g.ibs = d.ids;
  g.ibe = d.ide - 1;
  g.itf = std::min(d.ite, d.ide - 1);
  g.jbs = d.jds;
  g.jbe = d.jde - 1;
  g.jtf = std::min(d.jte, d.jde - 1);
  g.ktf = d.kde - 1;
  if (v == 'u') {
    g.ibe = d.ide;
    g.itf = std::min(d.ite, d.ide);
  }
  if (v == 'v') {
    g.jbe = d.jde;
    g.jtf = std::min(d.jte, d.jde);
  }
  if (v == kfull_a || v == kfull_b) g.ktf = (kfull_a == 'w') ? d.kde : d.kte;
  g.sz = spec_zone;
  g.periodic_x = periodic_x;
  g.its = d.its;
  g.jts = d.jts;
  g.kts = d.kts;
  return g;
}

__device__ inline int bdy_mask(const BdyGeom &g, int i, int j) {
  int m = 0;
  if (g.jts - g.jbs < g.sz && j >= g.jts && j <= std::min(g.jtf, g.jbs + g.sz - 1)) {
    int bl = g.periodic_x ? 0 : j - g.jbs;
    if (i >= std::max(g.its, bl + g.ibs) && i <= std::min(g.itf, g.ibe - bl)) m |= BDY_S;
  }
  if (g.jbe - g.jtf < g.sz && j >= std::max(g.jts, g.jbe - g.sz + 1) && j <= g.jtf) {
    int bl = g.periodic_x ? 0 : g.jbe - j;
    if (i >= std::max(g.its, bl + g.ibs) && i <= std::min(g.itf, g.ibe - bl)) m |= BDY_N;
  }
  if (!g.periodic_x) {
    if (g.its - g.ibs < g.sz && i >= g.its && i <= std::min(g.itf, g.ibs + g.sz - 1)) {
      int bd = i - g.ibs;
      if (j >= std::max(g.jts, bd + g.jbs + 1) && j <= std::min(g.jtf, g.jbe - bd - 1)) m |= BDY_W;
    }
    if (g.ibe - g.itf < g.sz && i >= std::max(g.its, g.ibe - g.sz + 1) && i <= g.itf) {
      int bd = g.ibe - i;
      if (j >= std::max(g.jts, bd + g.jbs + 1) && j <= std::min(g.jtf, g.jbe - bd - 1)) m |= BDY_E;
    }
  }
  return m;
}

static inline void bdy_launch_dims(const BdyGeom &g, dim3 &grid, dim3 &block) {
  grid = wrf_grid2d(g.its, g.itf, g.jts, g.jtf);
  block = wrf_block2d();
}

// ---------------------------------------------------------------------------------------
__global__ void k_spec_bdyupdate(float *field, const float *tend, float dt, BdyGeom g, wrf_dims d) {
  int i = g.its + blockIdx.x * blockDim.x + threadIdx.x;
  int j = g.jts + blockIdx.y * blockDim.y + threadIdx.y;
  if (i > g.itf || j > g.jtf) return;
  int m = bdy_mask(g, i, j);
  if (!m) return;
  int n = __popc(m);
  Idx3 x3(d);
  for (int k = g.kts; k <= g.ktf; ++k) {
    long ik = x3(i, k, j);
    float f = field[ik];
    for (int r = 0; r < n; ++r) f = f + dt * tend[ik];
    field[ik] = f;
  }
}

void spec_bdyupdate_hip(float *field, const float *field_tend, const float *dt,
                        const int *variable_in, const int *spec_zone, const int *ips,
                        const int *ipe, const int *jps, const int *jpe, const int *kps,
                        const int *kpe, const int *cfl, const wrf_dims *dp) {
  const wrf_dims d = *dp;
  BdyGeom g = bdy_geom(d, *variable_in, *spec_zone, cfl[SPEC_BDYUPDATE_PERIODIC_X], 'm', 'h');
  if (g.itf < g.its || g.jtf < g.jts) return;
  dim3 grid, block;
  bdy_launch_dims(g, grid, block);
  hipLaunchKernelGGL(k_spec_bdyupdate, grid, block, 0, wrf_gpu_stream(), DEV(float, field),
                     DEV(const float, field_tend), *dt, g, d);
  WRF_KERNEL_POST();
}

// ---------------------------------------------------------------------------------------
// zero_grad_bdy: copy the first interior row/column into the specified zone. Source points
// (at distance spec_zone) are never inside a strip, so there is no read/write race.
__global__ void k_zero_grad_bdy(float *field, BdyGeom g, wrf_dims d) {
  int i = g.its + blockIdx.x * blockDim.x + threadIdx.x;
  int j = g.jts + blockIdx.y * blockDim.y + threadIdx.y;
  if (i > g.itf || j > g.jtf) return;
  int m = bdy_mask(g, i, j);
  if (!m) return;
  Idx3 x3(d);
  // last strip in Fortran order wins
  int si, sj;
  if (m & BDY_E) {
    sj = std::min(std::max(j, g.jbs + g.sz), g.jbe - g.sz);
    si = g.ibe - g.sz;
  } else if (m & BDY_W) {
    sj = std::min(std::max(j, g.jbs + g.sz), g.jbe - g.sz);
    si = g.ibs + g.sz;
  } else {
    si = g.periodic_x ? i : std::min(std::max(i, g.ibs + g.sz), g.ibe - g.sz);
    sj = (m & BDY_N) ? g.jbe - g.sz : g.jbs + g.sz;
  }
  for (int k = g.kts; k <= g.ktf; ++k) field[x3(i, k, j)] = field[x3(si, k, sj)];
}

void zero_grad_bdy_hip(float *field, const int *variable_in, const int *spec_zone,
                       const int *ips, const int *ipe, const int *jps, const int *jpe,
                       const int *kps, const int *kpe, const int *cfl, const wrf_dims *dp) {
  const wrf_dims d = *dp;
  BdyGeom g = bdy_geom(d, *variable_in, *spec_zone, cfl[ZERO_GRAD_BDY_PERIODIC_X], 'w', 'w');
  if (g.itf < g.its || g.jtf < g.jts) return;
  dim3 grid, block;
  bdy_launch_dims(g, grid, block);
  hipLaunchKernelGGL(k_zero_grad_bdy, grid, block, 0, wrf_gpu_stream(), DEV(float, field), g, d);
  WRF_KERNEL_POST();
}

// ---------------------------------------------------------------------------------------
__global__ void k_spec_bdyupdate_ph(const float *ph_save, float *field, const float *tend,
                                    const float *mu_tend, const float *muts, const float *c1,
                                    const float *c2, float dt, BdyGeom g, wrf_dims d) {
  int i = g.its + blockIdx.x * blockDim.x + threadIdx.x;
  int j = g.jts + blockIdx.y * blockDim.y + threadIdx.y;
  if (i > g.itf || j > g.jtf) return;
  int m = bdy_mask(g, i, j);
  if (!m) return;
  int n = __popc(m);
  Idx3 x3(d);
  long ij = Idx2(d)(i, j);
  const float mts = muts[ij];
  const float mu_old = mts - dt * mu_tend[ij];
  for (int k = g.kts; k <= g.ktf; ++k) {
    long ik = x3(i, k, j);
    float a = K1(c1, k, d) * mu_old + K1(c2, k, d);
    float b = K1(c1, k, d) * mts + K1(c2, k, d);
    float f = field[ik];
    for (int r = 0; r < n; ++r) f = f * a / b + dt * tend[ik] / b + ph_save[ik] * (a / b - 1.f);
    field[ik] = f;
  }
}

void spec_bdyupdate_ph_hip(const float *ph_save, float *field, const float *field_tend,
                           const float *mu_tend, const float *muts, const float *c1,
                           const float *c2, const float *dt, const int *variable_in,
                           const int *spec_zone, const int *ips, const int *ipe, const int *jps,
                           const int *jpe, const int *kps, const int *kpe, const int *cfl,
                           const wrf_dims *dp) {
  const wrf_dims d = *dp;
  BdyGeom g = bdy_geom(d, *variable_in, *spec_zone, cfl[SPEC_BDYUPDATE_PH_PERIODIC_X], 'm', 'h');
  if (g.itf < g.its || g.jtf < g.jts) return;
  dim3 grid, block;
  bdy_launch_dims(g, grid, block);
  hipLaunchKernelGGL(k_spec_bdyupdate_ph, grid, block, 0, wrf_gpu_stream(),
                     DEV(const float, ph_save), DEV(float, field), DEV(const float, field_tend),
                     DEV(const float, mu_tend), DEV(const float, muts), DEV(const float, c1),
                     DEV(const float, c2), *dt, g, d);
  WRF_KERNEL_POST();
}

// ---------------------------------------------------------------------------------------
// set_physical_bc2d / set_physical_bc3d: open/specified/nested/polar boundary-zone copies only
// (the periodic and symmetric branches stay on the host: dispatcher gpu_if). X copies first,
// then Y copies over i_start..i_end, which include the halo columns written by the X pass.
// ---------------------------------------------------------------------------------------
struct PbcGeom {
  int nk, ks;      // k range (3D) or nk=1 (2D)
  long si, sk, sj; // strides
  long base;       // offset of (0,ks,0) relative to (ims,kms,jms)
  int ims, jms;
  __device__ inline long at(int i, int k, int j) const {
    return (long)(i - ims) * si + (long)(k) * sk + (long)(j - jms) * sj;
  }
};
__global__ void k_pbc_x(float *dat, PbcGeom g, int j0, int j1, int ks, int ke, int ids, int ide,
                        int do_xs, int do_xe, int ustag) {
  int j = j0 + blockIdx.x * blockDim.x + threadIdx.x;
  int k = ks + blockIdx.y;
  if (j > j1 || k > ke) return;
  if (do_xs) {
    float v = dat[g.at(ids, k, j)];
    dat[g.at(ids - 1, k, j)] = v;
    dat[g.at(ids - 2, k, j)] = v;
    dat[g.at(ids - 3, k, j)] = v;
  }
  if (do_xe) {
    if (!ustag) {
      float v = dat[g.at(ide - 1, k, j)];
      dat[g.at(ide, k, j)] = v;
      dat[g.at(ide + 1, k, j)] = v;
      dat[g.at(ide + 2, k, j)] = v;
    } else {
      float v = dat[g.at(ide, k, j)];
      dat[g.at(ide + 1, k, j)] = v;
      dat[g.at(ide + 2, k, j)] = v;
      dat[g.at(ide + 3, k, j)] = v;
    }
  }
}
__global__ void k_pbc_y(float *dat, PbcGeom g, int i0, int i1, int ks, int ke, int jds, int jde,
                        int do_ys, int do_ye, int vstag) {
  int i = i0 + blockIdx.x * blockDim.x + threadIdx.x;
  int k = ks + blockIdx.y;
  if (i > i1 || k > ke) return;
  if (do_ys) {
    float v = dat[g.at(i, k, jds)];
    dat[g.at(i, k, jds - 1)] = v;
    dat[g.at(i, k, jds - 2)] = v;
    dat[g.at(i, k, jds - 3)] = v;
  }
  if (do_ye) {
    if (!vstag) {
      float v = dat[g.at(i, k, jde - 1)];
      dat[g.at(i, k, jde)] = v;
      dat[g.at(i, k, jde + 1)] = v;
      dat[g.at(i, k, jde + 2)] = v;
    } else {
      float v = dat[g.at(i, k, jde)];
      dat[g.at(i, k, jde + 1)] = v;
      dat[g.at(i, k, jde + 2)] = v;
      dat[g.at(i, k, jde + 3)] = v;
    }
  }
}

static void pbc_run(float *dat_h, int var, bool is3d, const int *cfl, int open_xs, int open_xe,
                    int open_ys, int open_ye, int specified, int nested, int polar,
                    const wrf_dims &d) {
  const int bdyzone = 4;
  char v = (char)var;
  if (v >= 'A' && v <= 'Z') v = v - 'A' + 'a';
  bool copy = is3d ? (strchr("uvwtdexyfrp", v) != nullptr) : (strchr("uvwtxyrp", v) != nullptr);
  if (!copy || v == 0) return;
  int istag = -1, jstag = -1, k_end = is3d ? std::max(1, std::min(d.kde - 1, d.kte)) : 1;
  if (v == 'u' || v == 'x') istag = 0;
  if (v == 'v' || v == 'y') jstag = 0;
  if (v == 'd') istag = jstag = 0;
  if (v == 'e') { istag = 0; if (is3d) k_end = std::min(d.kde, d.kte); }
  if (v == 'f') { jstag = 0; if (is3d) k_end = std::min(d.kde, d.kte); }
  if (is3d && v == 'w') k_end = std::min(d.kde, d.kte);
  PbcGeom g;
  g.ims = d.ims; g.jms = d.jms; g.si = 1;
  int ks, ke;
  if (is3d) {
    g.sk = d.ime - d.ims + 1; g.sj = g.sk * (d.kme - d.kms + 1);
    ks = d.kts - d.kms; ke = k_end - d.kms;   // k stored relative to kms
  } else {
    g.sk = 0; g.sj = d.ime - d.ims + 1; ks = 0; ke = 0;
  }
  float *dat = DEV(float, dat_h);
  hipStream_t s = wrf_gpu_stream();
  int oxs = (open_xs || specified || nested) && d.its == d.ids;
  int oxe = (open_xe || specified || nested) && d.ite == d.ide;
  bool ust = (v == 'u' || v == 'x');
  if (oxs || oxe) {
    // the xs and xe loops have the same j range except 3D u/x at xe
    auto launch = [&](int j0, int j1, int xs, int xe) {
      if (j1 < j0 || !(xs || xe)) return;
      dim3 grid((j1 - j0 + 64) / 64, ke - ks + 1);
      hipLaunchKernelGGL(k_pbc_x, grid, dim3(64), 0, s, dat, g, j0, j1, ks, ke, d.ids, d.ide, xs, xe,
                         ust ? 1 : 0);
      WRF_KERNEL_POST();
    };
    int j0, j1;
    if (is3d) { j0 = d.jts - bdyzone; j1 = std::min(d.jte, d.jde + jstag) + bdyzone; }
    else { j0 = std::max(d.jds, d.jts - 1); j1 = std::min(d.jte + 1, d.jde + jstag); }
    if (is3d && ust && oxe) {
      launch(j0, j1, oxs, 0);
      launch(std::max(d.jds, d.jts - 1) - bdyzone, std::min(d.jte + 1, d.jde + jstag) + bdyzone, 0, 1);
    } else {
      launch(j0, j1, oxs, oxe);
    }
  }
  int i0 = std::max(d.ids, d.its - 1), i1 = std::min(d.ite + 1, d.ide + istag);
  if (d.its == d.ids) i0 = d.ims;
  if (d.ite == d.ide) i1 = d.ime;
  int oys = (open_ys || polar || specified || nested) && d.jts == d.jds;
  int oye = (open_ye || polar || specified || nested) && d.jte == d.jde;
  if ((oys || oye) && i1 >= i0) {
    dim3 grid((i1 - i0 + 64) / 64, ke - ks + 1);
    hipLaunchKernelGGL(k_pbc_y, grid, dim3(64), 0, s, dat, g, i0, i1, ks, ke, d.jds, d.jde, oys, oye,
                       (v == 'v' || v == 'y') ? 1 : 0);
    WRF_KERNEL_POST();
  }
}

void set_physical_bc2d_hip(float *dat, const int *variable_in, const int *ips, const int *ipe,
                           const int *jps, const int *jpe, const int *cfl, const wrf_dims *dp) {
  pbc_run(dat, *variable_in, false, cfl, cfl[SET_PHYSICAL_BC2D_OPEN_XS], cfl[SET_PHYSICAL_BC2D_OPEN_XE],
          cfl[SET_PHYSICAL_BC2D_OPEN_YS], cfl[SET_PHYSICAL_BC2D_OPEN_YE],
          cfl[SET_PHYSICAL_BC2D_SPECIFIED], cfl[SET_PHYSICAL_BC2D_NESTED],
          cfl[SET_PHYSICAL_BC2D_POLAR], *dp);
}
void set_physical_bc3d_hip(float *dat, const int *variable_in, const int *ips, const int *ipe,
                           const int *jps, const int *jpe, const int *kps, const int *kpe,
                           const int *cfl, const wrf_dims *dp) {
  pbc_run(dat, *variable_in, true, cfl, cfl[SET_PHYSICAL_BC3D_OPEN_XS], cfl[SET_PHYSICAL_BC3D_OPEN_XE],
          cfl[SET_PHYSICAL_BC3D_OPEN_YS], cfl[SET_PHYSICAL_BC3D_OPEN_YE],
          cfl[SET_PHYSICAL_BC3D_SPECIFIED], cfl[SET_PHYSICAL_BC3D_NESTED],
          cfl[SET_PHYSICAL_BC3D_POLAR], *dp);
}

// ---------------------------------------------------------------------------------------
// set_w_surface (dyn_em/module_bc_em.F): w(i,1,j) from terrain slope and the u/v
// extrapolated to the surface (Fortran evaluation order kept)
// ---------------------------------------------------------------------------------------
__global__ void k_set_w_surface(float *w, const float *ht, const float *u, const float *v,
                                const float *msftx, const float *msfty, float cf1, float cf2,
                                float cf3, float rdx, float rdy, int im1l, int ip1l, int jm1l,
                                int jp1l, int ie, int je, wrf_dims d) {
  int i = d.its + blockIdx.x * blockDim.x + threadIdx.x;
  int j = d.jts + blockIdx.y * blockDim.y + threadIdx.y;
  if (i > ie || j > je) return;
  Idx3 x3(d);
  Idx2 x2(d);
  const int jm1 = std::max(j - 1, jm1l), jp1 = std::min(j + 1, jp1l);
  const int im1 = std::max(i - 1, im1l), ip1 = std::min(i + 1, ip1l);
  const float vj1 = cf1 * v[x3(i, 1, j + 1)] + cf2 * v[x3(i, 2, j + 1)] + cf3 * v[x3(i, 3, j + 1)];
  const float vj = cf1 * v[x3(i, 1, j)] + cf2 * v[x3(i, 2, j)] + cf3 * v[x3(i, 3, j)];
  const float ui1 = cf1 * u[x3(i + 1, 1, j)] + cf2 * u[x3(i + 1, 2, j)] + cf3 * u[x3(i + 1, 3, j)];
  const float ui = cf1 * u[x3(i, 1, j)] + cf2 * u[x3(i, 2, j)] + cf3 * u[x3(i, 3, j)];
  const float h = ht[x2(i, j)];
  w[x3(i, 1, j)] = msfty[x2(i, j)] * .5f * rdy *
                       ((ht[x2(i, jp1)] - h) * vj1 + (h - ht[x2(i, jm1)]) * vj) +
                   msftx[x2(i, j)] * .5f * rdx *
                       ((ht[x2(ip1, j)] - h) * ui1 + (h - ht[x2(im1, j)]) * ui);
}

void set_w_surface_hip(const float *znw, const int *fill_w_flag, float *w, const float *ht,
                       const float *u, const float *v, const float *cf1, const float *cf2,
                       const float *cf3, const float *rdx, const float *rdy, const float *msftx,
                       const float *msfty, const int *cfl, const wrf_dims *dp) {
  (void)znw; (void)fill_w_flag;
  const wrf_dims d = *dp;
  int jm1l = d.jds, jp1l = d.jde - 1, im1l = d.ids, ip1l = d.ide - 1;
  if (cfl[SET_W_SURFACE_PERIODIC_X]) { im1l = d.ids - 1; ip1l = d.ide; }
  if (cfl[SET_W_SURFACE_PERIODIC_Y]) { jm1l = d.jds - 1; jp1l = d.jde; }
  const int ie = std::min(d.ite, d.ide - 1), je = std::min(d.jte, d.jde - 1);
  if (ie < d.its || je < d.jts) return;
  hipLaunchKernelGGL(k_set_w_surface, wrf_grid2d(d.its, ie, d.jts, je), wrf_block2d(), 0,
                     wrf_gpu_stream(), DEV(float, w), DEV(const float, ht), DEV(const float, u),
                     DEV(const float, v), DEV(const float, msftx), DEV(const float, msfty), *cf1,
                     *cf2, *cf3, *rdx, *rdy, im1l, ip1l, jm1l, jp1l, ie, je, d);
  WRF_KERNEL_POST();
}
