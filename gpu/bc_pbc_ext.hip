// bc_pbc_ext.hip -- full port of set_physical_bc2d / set_physical_bc3d (share/module_bc.F):
// periodic, symmetric, open/specified/nested/polar and (2D) periodic corner fills.
//
// Every Fortran loop nest of the routine is an assignment over a rectangular destination box
//   dat(i,k,j) = [-] dat(ai*i+bi, k, aj*j+bj)      (ai,aj in {-1,0,1})
// whose source points never lie in its own destination box (except the self-assignment
// u(ids) = -u(ids) of the 2D symmetric 'u' branch, which a single thread handles). The nests
// are launched one after the other on the same stream in Fortran order, so later nests see
// halo points written by earlier ones (Y pass over i_start:i_end, corner fills), exactly as on
// the CPU. Copies/negations only: bitwise identical to the Fortran.
//
// Integration launchers (set_physical_bc2d_full_hip / set_physical_bc3d_full_hip) take cfl[] in
// PBC_* order below = config_flags order of the dispatch_spec entry (_PBC_FLAGS in gpu/dispatch_spec.py).
// Build with -DWRF_PBC_EXT_STANDALONE to get only the device-pointer core (unit tests).
#include "wrf_gpu.h"
#include <cstring>
#include <cstdlib>
#include <algorithm>

enum {
  PBC_OPEN_XS = 0, PBC_OPEN_XE, PBC_OPEN_YS, PBC_OPEN_YE, PBC_SPECIFIED, PBC_NESTED, PBC_POLAR,
  PBC_PERIODIC_X, PBC_PERIODIC_Y, PBC_SYMMETRIC_XS, PBC_SYMMETRIC_XE, PBC_SYMMETRIC_YS,
  PBC_SYMMETRIC_YE, PBC_NFLAGS
};

struct PbcNest {
  int i0, i1, j0, j1, k0, k1;  // destination box (k relative to kms; 0 for 2D)
  int ai, bi, aj, bj;          // source index = a*dst + b
  int neg;
};
struct PbcLayout {
  int ims, jms;
  long sk, sj;
};

__global__ void k_pbc_nest(float *dat, PbcNest n, PbcLayout L) {
  int i = n.i0 + blockIdx.x * blockDim.x + threadIdx.x;
  int j = n.j0 + blockIdx.y * blockDim.y + threadIdx.y;
  int k = n.k0 + blockIdx.z;
  if (i > n.i1 || j > n.j1) return;
  int is = n.ai * i + n.bi, js = n.aj * j + n.bj;
  float v = dat[(long)(is - L.ims) + (long)k * L.sk + (long)(js - L.jms) * L.sj];
  dat[(long)(i - L.ims) + (long)k * L.sk + (long)(j - L.jms) * L.sj] = n.neg ? -v : v;
}

static void pbc_launch1(float *dat, PbcNest n, const PbcLayout &L, hipStream_t s) {
  if (n.i1 < n.i0 || n.j1 < n.j0 || n.k1 < n.k0) return;
  dim3 block(64, 4);
  dim3 grid((n.i1 - n.i0 + 64) / 64, (n.j1 - n.j0 + 4) / 4, n.k1 - n.k0 + 1);
  hipLaunchKernelGGL(k_pbc_nest, grid, block, 0, s, dat, n, L);
  WRF_HIP_CHECK(hipGetLastError());
}

// Deferred, batched nests (default; WRF_GPU_PBC_NOBATCH=1: one launch per nest, in order).
// Nests are queued across calls (all fields) and launched together by the wrf_gpu_stream()
// hook before any other stream use. A nest that touches (reads or writes) a point of the same
// field written by a queued nest, or writes a point a queued nest reads, flushes the queue
// first, so the result equals in-order execution (copies/negations: bitwise identical).
#ifndef WRF_PBC_EXT_STANDALONE
extern "C" void (*wrf_gpu_stream_hook_pbc)();
#endif
const int kPbcMax = 24;
struct PbcItem { float *dat; PbcNest n; PbcLayout L; };
struct PbcSet { PbcItem it[kPbcMax]; int kz; };
__global__ void k_pbc_batch(PbcSet S) {
  const PbcItem &t = S.it[blockIdx.z / S.kz];
  const PbcNest &n = t.n;
  int j = n.j0 + blockIdx.y * blockDim.y + threadIdx.y;
  if (j > n.j1) return;
  for (int k = n.k0 + (int)(blockIdx.z % S.kz); k <= n.k1; k += S.kz)
    for (int i = n.i0 + blockIdx.x * blockDim.x + threadIdx.x; i <= n.i1; i += gridDim.x * blockDim.x) {
      int is = n.ai * i + n.bi, js = n.aj * j + n.bj;
      float v = t.dat[(long)(is - t.L.ims) + (long)k * t.L.sk + (long)(js - t.L.jms) * t.L.sj];
      t.dat[(long)(i - t.L.ims) + (long)k * t.L.sk + (long)(j - t.L.jms) * t.L.sj] = n.neg ? -v : v;
    }
}
struct Rect { int i0, i1, j0, j1; };
static Rect src_rect(const PbcNest &n) {
  int a = n.ai * n.i0 + n.bi, b = n.ai * n.i1 + n.bi, c = n.aj * n.j0 + n.bj, d = n.aj * n.j1 + n.bj;
  return Rect{std::min(a, b), std::max(a, b), std::min(c, d), std::max(c, d)};
}
static bool overlap(const Rect &x, const Rect &y) {
  return x.i0 <= y.i1 && y.i0 <= x.i1 && x.j0 <= y.j1 && y.j0 <= x.j1;
}
static PbcSet g_pbc;
static int g_pbc_cnt = 0;
static hipStream_t g_pbc_stream;
static void pbc_flush() {
#ifndef WRF_PBC_EXT_STANDALONE
  wrf_gpu_stream_hook_pbc = nullptr;
#endif
  if (g_pbc_cnt == 0) return;
  if (g_pbc_cnt == 1) {
    pbc_launch1(g_pbc.it[0].dat, g_pbc.it[0].n, g_pbc.it[0].L, g_pbc_stream);
  } else {
    int ni = 1, nj = 1, nk = 1;
    for (int b = 0; b < g_pbc_cnt; ++b) {
      nk = std::max(nk, g_pbc.it[b].n.k1 - g_pbc.it[b].n.k0 + 1);
      ni = std::max(ni, g_pbc.it[b].n.i1 - g_pbc.it[b].n.i0 + 1);
      nj = std::max(nj, g_pbc.it[b].n.j1 - g_pbc.it[b].n.j0 + 1);
    }
    dim3 block(64, 4);
    g_pbc.kz = std::min(nk, 16);
    dim3 grid((ni + 63) / 64, (nj + 3) / 4, g_pbc_cnt * g_pbc.kz);
    hipLaunchKernelGGL(k_pbc_batch, grid, block, 0, g_pbc_stream, g_pbc);
    WRF_HIP_CHECK(hipGetLastError());
  }
  g_pbc_cnt = 0;
}
static void pbc_add(float *dat, const PbcNest &n, const PbcLayout &L, hipStream_t s) {
  if (n.i1 < n.i0 || n.j1 < n.j0 || n.k1 < n.k0) return;
  static int nobatch = -1;
  if (nobatch < 0) nobatch = getenv("WRF_GPU_PBC_NOBATCH") != nullptr;
#ifdef WRF_PBC_EXT_STANDALONE
  nobatch = 1;
#endif
  if (nobatch) { pbc_launch1(dat, n, L, s); return; }
  if (g_pbc_cnt && s != g_pbc_stream) pbc_flush();
  Rect dn{n.i0, n.i1, n.j0, n.j1}, sn = src_rect(n);
  bool conflict = g_pbc_cnt == kPbcMax;
  for (int b = 0; b < g_pbc_cnt && !conflict; ++b) {
    const PbcItem &o = g_pbc.it[b];
    if (o.dat != dat) continue;   // different fields (distinct device mirrors) never alias
    Rect dob{o.n.i0, o.n.i1, o.n.j0, o.n.j1}, so = src_rect(o.n);
    conflict = overlap(sn, dob) || overlap(dn, dob) || overlap(dn, so);
  }
  if (conflict) pbc_flush();
  g_pbc.it[g_pbc_cnt++] = PbcItem{dat, n, L};
  g_pbc_stream = s;
#ifndef WRF_PBC_EXT_STANDALONE
  wrf_gpu_stream_hook_pbc = pbc_flush;
#endif
}
struct PbcBatch {
  float *dat; const PbcLayout &L; hipStream_t s;
  PbcBatch(float *d, const PbcLayout &l, hipStream_t st) : dat(d), L(l), s(st) {}
  void add(const PbcNest &n) { pbc_add(dat, n, L, s); }
};

// Core: dat is a device pointer to dat(ims:ime[,kms:kme],jms:jme).
extern "C" void pbc_full_dev(float *dat, int var, int is3d, const int *cfl, int ips, int ipe,
                             int jps, int jpe, const wrf_dims *dp, hipStream_t s) {
  const wrf_dims d = *dp;
  const int bz = 4;
  char v = (char)var;
  if (v >= 'A' && v <= 'Z') v = v - 'A' + 'a';
  const bool copy = v != 0 && (is3d ? strchr("uvwtdexyfrp", v) : strchr("uvwtxyrp", v));
  int istag = -1, jstag = -1;
  int k_end = is3d ? std::max(1, std::min(d.kde - 1, d.kte)) : 1;
  if (v == 'u' || v == 'x') istag = 0;
  if (v == 'v' || v == 'y') jstag = 0;
  if (v == 'd') istag = jstag = 0;
  if (v == 'e') { istag = 0; if (is3d) k_end = std::min(d.kde, d.kte); }
  if (v == 'f') { jstag = 0; if (is3d) k_end = std::min(d.kde, d.kte); }
  if (is3d && v == 'w') k_end = std::min(d.kde, d.kte);
  PbcLayout L;
  L.ims = d.ims; L.jms = d.jms;
  int k0, k1;
  if (is3d) {
    L.sk = d.ime - d.ims + 1; L.sj = L.sk * (d.kme - d.kms + 1);
    k0 = d.kts - d.kms; k1 = k_end - d.kms;
  } else {
    L.sk = 0; L.sj = d.ime - d.ims + 1; k0 = k1 = 0;
  }
  PbcBatch B(dat, L, s);
  const int ids = d.ids, ide = d.ide, jds = d.jds, jde = d.jde;
  const int its = d.its, ite = d.ite, jts = d.jts, jte = d.jte;
  auto F = [&](int f) { return cfl[f] != 0; };
  // x nest: i box [i0,i1], src i = ai*i+bi, rows [j0,j1]
  auto X = [&](int i0, int i1, int ai, int bi, int j0, int j1, int neg) {
    B.add(PbcNest{i0, i1, j0, j1, k0, k1, ai, bi, 1, 0, neg});
  };
  const int jx0 = std::max(jds, jts - 1), jx1 = std::min(jte + 1, jde + jstag);
  const bool ux = (v == 'u' || v == 'x');
  const int nu = (v == 'u');
  if (F(PBC_PERIODIC_X)) {
    if (ids == ips && ide == ipe) {
      if (its == ids) X(ids - bz, ids - 1, 1, ide - ids, jx0, jx1, 0);
      if (ite == ide) X(ide, ide + bz + istag, 1, ids - ide, jx0, jx1, 0);
    }
  } else {
    if (F(PBC_SYMMETRIC_XS) && its == ids) {
      bool plain = is3d ? (istag == -1) : !ux;
      if (plain) X(ids - bz, ids - 1, -1, 2 * ids - 1, jx0, jx1, 0);
      else if (is3d) X(ids - bz, ids - 1, -1, 2 * ids, jx0, jx1, nu);
      else X(ids - (bz - 1), ids, -1, 2 * ids, jx0, jx1, nu);
    }
    if (F(PBC_SYMMETRIC_XE) && ite == ide) {
      bool plain = is3d ? (istag == -1) : !ux;
      if (plain) X(ide, ide + bz - 1, -1, 2 * ide - 1, jx0, jx1, 0);
      else if (is3d) X(ide + 1, ide + bz, -1, 2 * ide, jx0, jx1, nu);
      else X(ide, ide + bz - 1, -1, 2 * ide, jx0, jx1, nu);
    }
    if ((F(PBC_OPEN_XS) || F(PBC_SPECIFIED) || F(PBC_NESTED)) && its == ids && copy) {
      if (is3d) X(ids - 3, ids - 1, 0, ids, jts - bz, std::min(jte, jde + jstag) + bz, 0);
      else X(ids - 3, ids - 1, 0, ids, jx0, jx1, 0);
    }
    if ((F(PBC_OPEN_XE) || F(PBC_SPECIFIED) || F(PBC_NESTED)) && ite == ide && copy) {
      if (!ux) {
        if (is3d) X(ide, ide + 2, 0, ide - 1, jts - bz, std::min(jte, jde + jstag) + bz, 0);
        else X(ide, ide + 2, 0, ide - 1, jx0, jx1, 0);
      } else {
        if (is3d) X(ide + 1, ide + 3, 0, ide, jx0 - bz, jx1 + bz, 0);
        else X(ide + 1, ide + 3, 0, ide, jx0, jx1, 0);
      }
    }
  }
  int i_start = std::max(ids, its - 1), i_end = std::min(ite + 1, ide + istag);
  if (its == ids) i_start = d.ims;
  if (ite == ide) i_end = d.ime;
  auto Y = [&](int j0, int j1, int aj, int bj, int neg) {
    B.add(PbcNest{i_start, i_end, j0, j1, k0, k1, 1, 0, aj, bj, neg});
  };
  const bool vy = (v == 'v' || v == 'y');
  const int nv = (v == 'v');
  if (F(PBC_PERIODIC_Y)) {
    if (jds == jps && jde == jpe) {
      if (jts == jds) Y(jds - bz, jds - 1, 1, jde - jds, 0);
      if (jte == jde) Y(jde, jde + bz + jstag, 1, jds - jde, 0);
    }
  } else {
    if (F(PBC_SYMMETRIC_YS) && jts == jds) {
      bool plain = is3d ? (jstag == -1) : !vy;
      if (plain) Y(jds - bz, jds - 1, -1, 2 * jds - 1, 0);
      else Y(jds - bz, jds - 1, -1, 2 * jds, nv);
    }
    if (F(PBC_SYMMETRIC_YE) && jte == jde) {
      bool plain = is3d ? (jstag == -1) : !vy;
      if (plain) Y(jde, jde + bz - 1, -1, 2 * jde - 1, 0);
      else Y(jde + 1, jde + bz, -1, 2 * jde, nv);
    }
    if ((F(PBC_OPEN_YS) || F(PBC_POLAR) || F(PBC_SPECIFIED) || F(PBC_NESTED)) && jts == jds && copy)
      Y(jds - 3, jds - 1, 0, jds, 0);
    if ((F(PBC_OPEN_YE) || F(PBC_POLAR) || F(PBC_SPECIFIED) || F(PBC_NESTED)) && jte == jde && copy) {
      if (!vy) Y(jde, jde + 2, 0, jde - 1, 0);
      else Y(jde + 1, jde + 3, 0, jde, 0);
    }
  }
  // 2D only: periodic corner fills
  if (!is3d && F(PBC_PERIODIC_X) && F(PBC_PERIODIC_Y) && ids == ips && ide == ipe &&
      jds == jps && jde == jpe) {
    auto C = [&](int i0, int i1, int bi, int j0, int j1, int bj) {
      B.add(PbcNest{i0, i1, j0, j1, 0, 0, 1, bi, 1, bj, 0});
    };
    const int di = ide - ids, dj = jde - jds;
    if (its == ids && jts == jds) C(ids - bz, ids - 1, di, jds - bz, jds - 1, dj);
    if (ite == ide && jts == jds) C(ide + 1 + istag, ide + bz + istag, -di, jds - bz, jds - 1, dj);
    if (ite == ide && jte == jde) C(ide + 1 + istag, ide + bz + istag, -di, jde + 1 + jstag, jde + bz + jstag, -dj);
    if (its == ids && jte == jde) C(ids - bz, ids - 1, di, jde + 1 + jstag, jde + bz + jstag, -dj);
  }
}

#ifndef WRF_PBC_EXT_STANDALONE
extern "C" {
void set_physical_bc2d_full_hip(float *dat, const int *variable_in, const int *ips,
                                const int *ipe, const int *jps, const int *jpe, const int *cfl,
                                const wrf_dims *dp) {
  pbc_full_dev(DEV(float, dat), *variable_in, 0, cfl, *ips, *ipe, *jps, *jpe, dp,
               wrf_gpu_stream());
  WRF_KERNEL_POST();
}
void set_physical_bc3d_full_hip(float *dat, const int *variable_in, const int *ips,
                                const int *ipe, const int *jps, const int *jpe, const int *kps,
                                const int *kpe, const int *cfl, const wrf_dims *dp) {
  (void)kps; (void)kpe;
  pbc_full_dev(DEV(float, dat), *variable_in, 1, cfl, *ips, *ipe, *jps, *jpe, dp,
               wrf_gpu_stream());
  WRF_KERNEL_POST();
}
}
#endif
