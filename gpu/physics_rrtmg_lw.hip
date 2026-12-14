// physics_rrtmg_lw.hip -- RRTMG longwave (phys/module_ra_rrtmg_lw.F, ra_lw_physics=4) on the GPU.
//
// The column physics (inatm, cldprmc, setcoef, taumol/taugb1-16, rtrnmc) is translated
// statement by statement from the Fortran by gpu/tools/f2hip.py into rrtmg_lw_gen.inc;
// regenerate with gpu/tools/gen_rrtmg.sh after editing the Fortran. One thread per column:
// the thread runs the body of rrtmg_lw's "do iplon = 1, ncol" loop for its column.
// McICA sub-columns (random cloud overlap) stay on the host: rrtmg_lw receives them as input,
// so the GPU result uses exactly the same random numbers as the CPU.
//
// Column-local work arrays (taug, fracs, ... about 3*nlay*140 floats per column) live in a
// scratch buffer interleaved across the columns of a chunk (element stride = chunk size), so
// neighbouring threads touch neighbouring addresses. Columns are processed in chunks so the
// scratch stays below ~1 GB.
//
// The k-distribution tables are read and reduced on the host by rrtmg_lw_ini; f2hip_lw_up_*
// (called from the Fortran upload list rrtmg_lw_upload*.inc) copies each to the device once.
#include "wrf_gpu.h"
#include "rrtmg_lw_gen.inc"

using namespace lw_gen;

// Table pointers are set from a one-thread kernel (table_symbol on the device yields the
// device address of g_<mod>_<var>), not with hipMemcpyToSymbol, which does not resolve these
// namespace-scope symbols in the Fortran-linked executables.
__global__ void k_set_table(int id, void *d) { *(void **)table_symbol(id) = d; }

extern "C" void f2hip_lw_upload_c(int id, const void *host, long bytes) {
  if (id < 0 || id >= n_tables) {
    fprintf(stderr, "f2hip_lw_upload: bad table id %d\n", id);
    abort();
  }
  void *d = nullptr;
  WRF_HIP_CHECK(hipMalloc(&d, bytes));
  WRF_HIP_CHECK(hipMemcpy(d, host, bytes, hipMemcpyHostToDevice));
  hipLaunchKernelGGL(k_set_table, dim3(1), dim3(1), 0, 0, id, d);
  WRF_HIP_CHECK(hipDeviceSynchronize());
}

template <class T, int R> static FA<T, R> fa(T *p, const int *ext) {
  FA<T, R> a;
  a.p = p; a.st = 1;
  for (int k = 0; k < R; ++k) { a.lb[k] = 1; a.ex[k] = ext[k]; }
  return a;
}

struct LwArgs {
  int ncol, nlay, icld, inflglw, iceflglw, liqflglw, calc_clean;
  FA<float, 2> play, plev, tlay, tlev, h2o, o3, co2, ch4, n2o, o2, cfc11, cfc12, cfc22, ccl4, emis;
  FA<float, 1> tsfc;
  FA<float, 3> cldf, tauc, ciwp, clwp, cswp, tauaer;
  FA<float, 2> reic, relq, resn, uflx, dflx, hr, uflxc, dflxc, hrc, uflxcln, dflxcln;
};

__global__ void k_rrtmg_lw(LwArgs A, int c0, int nchunk, float *scratch) {
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= nchunk) return;
  const int col = c0 + t + 1;  // Fortran column index iplon
  Scr S{scratch + t, (long)nchunk};
  int icld = A.icld;
  lw_rrtmg_lw(A.ncol, A.nlay, icld, A.play, A.plev, A.tlay, A.tlev, A.tsfc, A.h2o, A.o3, A.co2,
              A.ch4, A.n2o, A.o2, A.cfc11, A.cfc12, A.cfc22, A.ccl4, A.emis, A.inflglw, A.iceflglw,
              A.liqflglw, A.cldf, A.tauc, A.ciwp, A.clwp, A.cswp, A.reic, A.relq, A.resn, A.tauaer,
              A.uflx, A.dflx, A.hr, A.uflxc, A.dflxc, A.hrc, A.uflxcln, A.dflxcln, A.calc_clean,
              col, S);
}

// ---------------------------------------------------------------------------------------------
// g-point-parallel version (default; WRF_RRTMG_SERIAL=1 selects k_rrtmg_lw above).
// One block per column, one thread per g-point (ngptlw = 140):
//   1. thread 0: inatm (its g-point zero-fill/copies and cldprmc: one g-point per thread;
//      setcoef: one layer per thread) and rtrnmc's secdiff;
//   2. taumol, one (band, layer) pair per work item (lw_taumol_band, gen_rrtmg_band.py);
//      threads over layers: rtrnmc's icldlyr;
//   3. every thread: taut and rtrnmc's radiative transfer for its g-point. Instead of adding
//      its radiances into urad/drad/clrurad/clrdrad it stores them per (level, g-point);
//   4. one thread per level: the band sums in the CPU's g order (same additions as rtrnmc,
//      including the "clear = total" copies, which equal the same sums since icldlyr does not
//      depend on the g-point), then the flux / heating-rate epilogue.
// Bitwise identical to the one-thread-per-column kernel.
#include "rrtmg_lw_band.inc"
namespace {
constexpr int NG_LW = 140;
__host__ __device__ inline long lw_par_per_col(long nl) {
  return 64 + scratch_per_col(nl) + 4 * (nl + 2) * NG_LW + 64;
}
__host__ __device__ inline long lw_par_per_g(long nl) { return 8 * (nl + 2); }
// Views used to keep (g-point, layer) work arrays g-point-fastest (coalesced across a block):
// tv0(a, j): v(i, *) = a(j, i) -- the second index is ignored (ex[0] = 0), so generated code
//   indexing v(lev, iw) reads/writes this thread's g-point j of a g-point-fastest array.
template <class T> __device__ inline FA<T, 2> tv0(FA<T, 2> a, int j) {
  FA<T, 2> v; v.p = &a(j, a.lb[1]); v.lb[0] = a.lb[1]; v.lb[1] = 1; v.ex[0] = 0; v.ex[1] = 1;
  v.st = (long)a.ex[0] * a.st; return v; }
// lpin(a, lay): v(lay, g) = a(g, lay) for the one layer a taumol band worker handles.
template <class T> __device__ inline FA<T, 2> lpin(FA<T, 2> a, int lay) {
  FA<T, 2> v; v.p = &a(a.lb[0], lay); v.lb[0] = lay; v.lb[1] = a.lb[0]; v.ex[0] = 1; v.ex[1] = 1;
  v.st = a.st; return v; }
}  // namespace

__global__ __launch_bounds__(NG_LW) void k_rrtmg_lw_p1(LwArgs A, int c0, float *cscr, long per_col,
                                                        float *gscr, long per_g) {
  const int tid = threadIdx.x;
  const int iplon = c0 + blockIdx.x + 1;
  const int nlay = A.nlay;
  const int nlayers = nlay;
  float *const hdr_ = cscr + (long)blockIdx.x * per_col;  // per-column scalars
  Scr S{hdr_ + 64, 1};
  FA<float,1> pavel = S.alloc<float,1>({1},{((nlay + 1))-(1)+1});
  FA<float,1> tavel = S.alloc<float,1>({1},{((nlay + 1))-(1)+1});
  FA<float,1> pz = S.alloc<float,1>({0},{((nlay + 1))-(0)+1});
  FA<float,1> tz = S.alloc<float,1>({0},{((nlay + 1))-(0)+1});
  FA<float,1> coldry = S.alloc<float,1>({1},{((nlay + 1))-(1)+1});
  FA<float,1> wbrodl = S.alloc<float,1>({1},{((nlay + 1))-(1)+1});
  FA<float,2> wkl = S.alloc<float,2>({1,1},{((38))-(1)+1,((nlay + 1))-(1)+1});
  FA<float,2> wx = S.alloc<float,2>({1,1},{((4))-(1)+1,((nlay + 1))-(1)+1});
  FA<float,1> semiss = S.alloc<float,1>({1},{((16))-(1)+1});
  FA<float,2> fracs = S.alloc<float,2>({1,1},{((140))-(1)+1,((nlay + 1))-(1)+1});  // (g, layer)
  FA<float,2> taug = S.alloc<float,2>({1,1},{((140))-(1)+1,((nlay + 1))-(1)+1});  // (g, layer)
  FA<float,2> taut = S.alloc<float,2>({1,1},{((nlay + 1))-(1)+1,((140))-(1)+1});
  FA<float,2> taua = S.alloc<float,2>({1,1},{((nlay + 1))-(1)+1,((16))-(1)+1});
  FA<int,1> jp = S.alloc<int,1>({1},{((nlay + 1))-(1)+1});
  FA<int,1> jt = S.alloc<int,1>({1},{((nlay + 1))-(1)+1});
  FA<int,1> jt1 = S.alloc<int,1>({1},{((nlay + 1))-(1)+1});
  FA<float,2> planklay = S.alloc<float,2>({1,1},{((nlay + 1))-(1)+1,((16))-(1)+1});
  FA<float,2> planklev = S.alloc<float,2>({0,1},{((nlay + 1))-(0)+1,((16))-(1)+1});
  FA<float,1> plankbnd = S.alloc<float,1>({1},{((16))-(1)+1});
  FA<float,1> colh2o = S.alloc<float,1>({1},{((nlay + 1))-(1)+1});
  FA<float,1> colco2 = S.alloc<float,1>({1},{((nlay + 1))-(1)+1});
  FA<float,1> colo3 = S.alloc<float,1>({1},{((nlay + 1))-(1)+1});
  FA<float,1> coln2o = S.alloc<float,1>({1},{((nlay + 1))-(1)+1});
  FA<float,1> colco = S.alloc<float,1>({1},{((nlay + 1))-(1)+1});
  FA<float,1> colch4 = S.alloc<float,1>({1},{((nlay + 1))-(1)+1});
  FA<float,1> colo2 = S.alloc<float,1>({1},{((nlay + 1))-(1)+1});
  FA<float,1> colbrd = S.alloc<float,1>({1},{((nlay + 1))-(1)+1});
  FA<int,1> indself = S.alloc<int,1>({1},{((nlay + 1))-(1)+1});
  FA<int,1> indfor = S.alloc<int,1>({1},{((nlay + 1))-(1)+1});
  FA<float,1> selffac = S.alloc<float,1>({1},{((nlay + 1))-(1)+1});
  FA<float,1> selffrac = S.alloc<float,1>({1},{((nlay + 1))-(1)+1});
  FA<float,1> forfac = S.alloc<float,1>({1},{((nlay + 1))-(1)+1});
  FA<float,1> forfrac = S.alloc<float,1>({1},{((nlay + 1))-(1)+1});
  FA<int,1> indminor = S.alloc<int,1>({1},{((nlay + 1))-(1)+1});
  FA<float,1> minorfrac = S.alloc<float,1>({1},{((nlay + 1))-(1)+1});
  FA<float,1> scaleminor = S.alloc<float,1>({1},{((nlay + 1))-(1)+1});
  FA<float,1> scaleminorn2 = S.alloc<float,1>({1},{((nlay + 1))-(1)+1});
  FA<float,1> fac00 = S.alloc<float,1>({1},{((nlay + 1))-(1)+1});
  FA<float,1> fac01 = S.alloc<float,1>({1},{((nlay + 1))-(1)+1});
  FA<float,1> fac10 = S.alloc<float,1>({1},{((nlay + 1))-(1)+1});
  FA<float,1> fac11 = S.alloc<float,1>({1},{((nlay + 1))-(1)+1});
  FA<float,1> rat_h2oco2 = S.alloc<float,1>({1},{((nlay + 1))-(1)+1});
  FA<float,1> rat_h2oco2_1 = S.alloc<float,1>({1},{((nlay + 1))-(1)+1});
  FA<float,1> rat_h2oo3 = S.alloc<float,1>({1},{((nlay + 1))-(1)+1});
  FA<float,1> rat_h2oo3_1 = S.alloc<float,1>({1},{((nlay + 1))-(1)+1});
  FA<float,1> rat_h2on2o = S.alloc<float,1>({1},{((nlay + 1))-(1)+1});
  FA<float,1> rat_h2on2o_1 = S.alloc<float,1>({1},{((nlay + 1))-(1)+1});
  FA<float,1> rat_h2och4 = S.alloc<float,1>({1},{((nlay + 1))-(1)+1});
  FA<float,1> rat_h2och4_1 = S.alloc<float,1>({1},{((nlay + 1))-(1)+1});
  FA<float,1> rat_n2oco2 = S.alloc<float,1>({1},{((nlay + 1))-(1)+1});
  FA<float,1> rat_n2oco2_1 = S.alloc<float,1>({1},{((nlay + 1))-(1)+1});
  FA<float,1> rat_o3co2 = S.alloc<float,1>({1},{((nlay + 1))-(1)+1});
  FA<float,1> rat_o3co2_1 = S.alloc<float,1>({1},{((nlay + 1))-(1)+1});
  FA<float,2> cldfmc = S.alloc<float,2>({1,1},{((140))-(1)+1,((nlay + 1))-(1)+1});
  FA<float,2> ciwpmc = S.alloc<float,2>({1,1},{((140))-(1)+1,((nlay + 1))-(1)+1});
  FA<float,2> clwpmc = S.alloc<float,2>({1,1},{((140))-(1)+1,((nlay + 1))-(1)+1});
  FA<float,2> cswpmc = S.alloc<float,2>({1,1},{((140))-(1)+1,((nlay + 1))-(1)+1});
  FA<float,1> relqmc = S.alloc<float,1>({1},{((nlay + 1))-(1)+1});
  FA<float,1> reicmc = S.alloc<float,1>({1},{((nlay + 1))-(1)+1});
  FA<float,1> resnmc = S.alloc<float,1>({1},{((nlay + 1))-(1)+1});
  FA<float,2> taucmc = S.alloc<float,2>({1,1},{((140))-(1)+1,((nlay + 1))-(1)+1});
  FA<float,1> totuflux = S.alloc<float,1>({0},{((nlay + 1))-(0)+1});
  FA<float,1> totdflux = S.alloc<float,1>({0},{((nlay + 1))-(0)+1});
  FA<float,1> fnet = S.alloc<float,1>({0},{((nlay + 1))-(0)+1});
  FA<float,1> htr = S.alloc<float,1>({0},{((nlay + 1))-(0)+1});
  FA<float,1> totuclfl = S.alloc<float,1>({0},{((nlay + 1))-(0)+1});
  FA<float,1> totdclfl = S.alloc<float,1>({0},{((nlay + 1))-(0)+1});
  FA<float,1> fnetc = S.alloc<float,1>({0},{((nlay + 1))-(0)+1});
  FA<float,1> htrc = S.alloc<float,1>({0},{((nlay + 1))-(0)+1});
  FA<float,1> totuclnlfl = S.alloc<float,1>({0},{((nlay + 1))-(0)+1});
  FA<float,1> totdclnlfl = S.alloc<float,1>({0},{((nlay + 1))-(0)+1});
  FA<float,1> fnetcln = S.alloc<float,1>({0},{((nlay + 1))-(0)+1});
  FA<float,1> htrcln = S.alloc<float,1>({0},{((nlay + 1))-(0)+1});
  // per-(g-point, level) radiances of rtrnmc (levels 0..nlayers; g-point fastest, so the
  // per-g-point writes coalesce and each level thread of the sums walks contiguous memory)
  FA<float,2> gdrad = S.alloc<float,2>({1,0},{NG_LW, nlayers + 1});
  FA<float,2> gcdrad = S.alloc<float,2>({1,0},{NG_LW, nlayers + 1});
  FA<float,2> gurad = S.alloc<float,2>({1,0},{NG_LW, nlayers + 1});
  FA<float,2> gcurad = S.alloc<float,2>({1,0},{NG_LW, nlayers + 1});
  Scr Sc = S;
  __shared__ int s_laytrop, s_inflag, s_iceflag, s_liqflag, s_icld;
  __shared__ float s_pwvcm, s_tbound;
  __shared__ float s_secdiff[17];
  __shared__ int s_icldlyr[256];
  if (nlayers >= 256) __builtin_trap();
  if (tid == 0) {
    if (S.p - hdr_ > per_col) __builtin_trap();
    int icld = A.icld;
    const int iaer = 10;
    int nlayers_o = 0, inflag = 0, iceflag = 0, liqflag = 0;
    float tbound = 0, pwvcm = 0;
    lw_inatm_g(iplon, nlay, icld, iaer, A.play, A.plev, A.tlay, A.tlev, A.tsfc, A.h2o, A.o3, A.co2, A.ch4, A.n2o, A.o2, A.cfc11, A.cfc12, A.cfc22, A.ccl4, A.emis, A.inflglw, A.iceflglw, A.liqflglw, A.cldf, A.tauc, A.ciwp, A.clwp, A.cswp, A.reic, A.relq, A.resn, A.tauaer, nlayers_o, pavel, pz, tavel, tz, tbound, semiss, coldry, wkl, wbrodl, wx, pwvcm, inflag, iceflag, liqflag, cldfmc, taucmc, ciwpmc, clwpmc, cswpmc, reicmc, relqmc, resnmc, taua, 1, 0, Sc);  // g-point copies below
    s_inflag = inflag; s_iceflag = iceflag; s_liqflag = liqflag; s_icld = icld; s_tbound = tbound;
    s_pwvcm = pwvcm;
    s_laytrop = 0;
  }
  __syncthreads();
  {  // inatm g-point copies + cldprmc, one g-point per thread
    const int ig = tid + 1;
    int ncbands = 0;
    for (int l = 1; l <= nlay + 1; l += 1) {  // inatm zero-fill of g-point ig
      cldfmc(ig,l) = 0.0f;
      taucmc(ig,l) = 0.0f;
      ciwpmc(ig,l) = 0.0f;
      clwpmc(ig,l) = 0.0f;
      cswpmc(ig,l) = 0.0f;
    }
    if ((s_icld >= 1)) {
      for (int l = 1; l <= nlayers; l += 1) {
        cldfmc(ig,l) = A.cldf(ig,iplon,l);
        taucmc(ig,l) = A.tauc(ig,iplon,l);
        ciwpmc(ig,l) = A.ciwp(ig,iplon,l);
        clwpmc(ig,l) = A.clwp(ig,iplon,l);
        cswpmc(ig,l) = A.cswp(ig,iplon,l);
      }
    }
    lw_cldprmc_g(nlayers, s_inflag, s_iceflag, s_liqflag, cldfmc, ciwpmc, clwpmc, cswpmc, reicmc, relqmc, resnmc, ncbands, taucmc, ig, ig, Sc);
  }
  for (int lay = tid + 1; lay <= nlayers; lay += NG_LW) {  // setcoef, one layer per call
    const int istart = 1;
    const float tbound = s_tbound;
    int laytrop = 0;
    lw_setcoef_g(nlayers, istart, pavel, tavel, tz, tbound, semiss, coldry, wkl, wbrodl, laytrop, jp, jt, jt1, planklay, planklev, plankbnd, colh2o, colco2, colo3, coln2o, colco, colch4, colo2, colbrd, fac00, fac01, fac10, fac11, rat_h2oco2, rat_h2oco2_1, rat_h2oo3, rat_h2oo3_1, rat_h2on2o, rat_h2on2o_1, rat_h2och4, rat_h2och4_1, rat_n2oco2, rat_n2oco2_1, rat_o3co2, rat_o3co2_1, selffac, selffrac, indself, forfac, forfrac, indfor, minorfrac, scaleminor, scaleminorn2, indminor, lay, lay, Sc);
    if (laytrop) atomicAdd(&s_laytrop, laytrop);
  }
  __syncthreads();
  if (tid == 0) {
    ((int *)hdr_)[0] = s_laytrop;
    ((float *)hdr_)[1] = s_pwvcm;
  }
}

__global__ __launch_bounds__(NG_LW) void k_rrtmg_lw_p2(LwArgs A, int c0, float *cscr, long per_col,
                                                        float *gscr, long per_g) {
  const int tid = threadIdx.x;
  const int iplon = c0 + blockIdx.x + 1;
  const int nlay = A.nlay;
  const int nlayers = nlay;
  float *const hdr_ = cscr + (long)blockIdx.x * per_col;  // per-column scalars
  Scr S{hdr_ + 64, 1};
  FA<float,1> pavel = S.alloc<float,1>({1},{((nlay + 1))-(1)+1});
  FA<float,1> tavel = S.alloc<float,1>({1},{((nlay + 1))-(1)+1});
  FA<float,1> pz = S.alloc<float,1>({0},{((nlay + 1))-(0)+1});
  FA<float,1> tz = S.alloc<float,1>({0},{((nlay + 1))-(0)+1});
  FA<float,1> coldry = S.alloc<float,1>({1},{((nlay + 1))-(1)+1});
  FA<float,1> wbrodl = S.alloc<float,1>({1},{((nlay + 1))-(1)+1});
  FA<float,2> wkl = S.alloc<float,2>({1,1},{((38))-(1)+1,((nlay + 1))-(1)+1});
  FA<float,2> wx = S.alloc<float,2>({1,1},{((4))-(1)+1,((nlay + 1))-(1)+1});
  FA<float,1> semiss = S.alloc<float,1>({1},{((16))-(1)+1});
  FA<float,2> fracs = S.alloc<float,2>({1,1},{((140))-(1)+1,((nlay + 1))-(1)+1});  // (g, layer)
  FA<float,2> taug = S.alloc<float,2>({1,1},{((140))-(1)+1,((nlay + 1))-(1)+1});  // (g, layer)
  FA<float,2> taut = S.alloc<float,2>({1,1},{((nlay + 1))-(1)+1,((140))-(1)+1});
  FA<float,2> taua = S.alloc<float,2>({1,1},{((nlay + 1))-(1)+1,((16))-(1)+1});
  FA<int,1> jp = S.alloc<int,1>({1},{((nlay + 1))-(1)+1});
  FA<int,1> jt = S.alloc<int,1>({1},{((nlay + 1))-(1)+1});
  FA<int,1> jt1 = S.alloc<int,1>({1},{((nlay + 1))-(1)+1});
  FA<float,2> planklay = S.alloc<float,2>({1,1},{((nlay + 1))-(1)+1,((16))-(1)+1});
  FA<float,2> planklev = S.alloc<float,2>({0,1},{((nlay + 1))-(0)+1,((16))-(1)+1});
  FA<float,1> plankbnd = S.alloc<float,1>({1},{((16))-(1)+1});
  FA<float,1> colh2o = S.alloc<float,1>({1},{((nlay + 1))-(1)+1});
  FA<float,1> colco2 = S.alloc<float,1>({1},{((nlay + 1))-(1)+1});
  FA<float,1> colo3 = S.alloc<float,1>({1},{((nlay + 1))-(1)+1});
  FA<float,1> coln2o = S.alloc<float,1>({1},{((nlay + 1))-(1)+1});
  FA<float,1> colco = S.alloc<float,1>({1},{((nlay + 1))-(1)+1});
  FA<float,1> colch4 = S.alloc<float,1>({1},{((nlay + 1))-(1)+1});
  FA<float,1> colo2 = S.alloc<float,1>({1},{((nlay + 1))-(1)+1});
  FA<float,1> colbrd = S.alloc<float,1>({1},{((nlay + 1))-(1)+1});
  FA<int,1> indself = S.alloc<int,1>({1},{((nlay + 1))-(1)+1});
  FA<int,1> indfor = S.alloc<int,1>({1},{((nlay + 1))-(1)+1});
  FA<float,1> selffac = S.alloc<float,1>({1},{((nlay + 1))-(1)+1});
  FA<float,1> selffrac = S.alloc<float,1>({1},{((nlay + 1))-(1)+1});
  FA<float,1> forfac = S.alloc<float,1>({1},{((nlay + 1))-(1)+1});
  FA<float,1> forfrac = S.alloc<float,1>({1},{((nlay + 1))-(1)+1});
  FA<int,1> indminor = S.alloc<int,1>({1},{((nlay + 1))-(1)+1});
  FA<float,1> minorfrac = S.alloc<float,1>({1},{((nlay + 1))-(1)+1});
  FA<float,1> scaleminor = S.alloc<float,1>({1},{((nlay + 1))-(1)+1});
  FA<float,1> scaleminorn2 = S.alloc<float,1>({1},{((nlay + 1))-(1)+1});
  FA<float,1> fac00 = S.alloc<float,1>({1},{((nlay + 1))-(1)+1});
  FA<float,1> fac01 = S.alloc<float,1>({1},{((nlay + 1))-(1)+1});
  FA<float,1> fac10 = S.alloc<float,1>({1},{((nlay + 1))-(1)+1});
  FA<float,1> fac11 = S.alloc<float,1>({1},{((nlay + 1))-(1)+1});
  FA<float,1> rat_h2oco2 = S.alloc<float,1>({1},{((nlay + 1))-(1)+1});
  FA<float,1> rat_h2oco2_1 = S.alloc<float,1>({1},{((nlay + 1))-(1)+1});
  FA<float,1> rat_h2oo3 = S.alloc<float,1>({1},{((nlay + 1))-(1)+1});
  FA<float,1> rat_h2oo3_1 = S.alloc<float,1>({1},{((nlay + 1))-(1)+1});
  FA<float,1> rat_h2on2o = S.alloc<float,1>({1},{((nlay + 1))-(1)+1});
  FA<float,1> rat_h2on2o_1 = S.alloc<float,1>({1},{((nlay + 1))-(1)+1});
  FA<float,1> rat_h2och4 = S.alloc<float,1>({1},{((nlay + 1))-(1)+1});
  FA<float,1> rat_h2och4_1 = S.alloc<float,1>({1},{((nlay + 1))-(1)+1});
  FA<float,1> rat_n2oco2 = S.alloc<float,1>({1},{((nlay + 1))-(1)+1});
  FA<float,1> rat_n2oco2_1 = S.alloc<float,1>({1},{((nlay + 1))-(1)+1});
  FA<float,1> rat_o3co2 = S.alloc<float,1>({1},{((nlay + 1))-(1)+1});
  FA<float,1> rat_o3co2_1 = S.alloc<float,1>({1},{((nlay + 1))-(1)+1});
  FA<float,2> cldfmc = S.alloc<float,2>({1,1},{((140))-(1)+1,((nlay + 1))-(1)+1});
  FA<float,2> ciwpmc = S.alloc<float,2>({1,1},{((140))-(1)+1,((nlay + 1))-(1)+1});
  FA<float,2> clwpmc = S.alloc<float,2>({1,1},{((140))-(1)+1,((nlay + 1))-(1)+1});
  FA<float,2> cswpmc = S.alloc<float,2>({1,1},{((140))-(1)+1,((nlay + 1))-(1)+1});
  FA<float,1> relqmc = S.alloc<float,1>({1},{((nlay + 1))-(1)+1});
  FA<float,1> reicmc = S.alloc<float,1>({1},{((nlay + 1))-(1)+1});
  FA<float,1> resnmc = S.alloc<float,1>({1},{((nlay + 1))-(1)+1});
  FA<float,2> taucmc = S.alloc<float,2>({1,1},{((140))-(1)+1,((nlay + 1))-(1)+1});
  FA<float,1> totuflux = S.alloc<float,1>({0},{((nlay + 1))-(0)+1});
  FA<float,1> totdflux = S.alloc<float,1>({0},{((nlay + 1))-(0)+1});
  FA<float,1> fnet = S.alloc<float,1>({0},{((nlay + 1))-(0)+1});
  FA<float,1> htr = S.alloc<float,1>({0},{((nlay + 1))-(0)+1});
  FA<float,1> totuclfl = S.alloc<float,1>({0},{((nlay + 1))-(0)+1});
  FA<float,1> totdclfl = S.alloc<float,1>({0},{((nlay + 1))-(0)+1});
  FA<float,1> fnetc = S.alloc<float,1>({0},{((nlay + 1))-(0)+1});
  FA<float,1> htrc = S.alloc<float,1>({0},{((nlay + 1))-(0)+1});
  FA<float,1> totuclnlfl = S.alloc<float,1>({0},{((nlay + 1))-(0)+1});
  FA<float,1> totdclnlfl = S.alloc<float,1>({0},{((nlay + 1))-(0)+1});
  FA<float,1> fnetcln = S.alloc<float,1>({0},{((nlay + 1))-(0)+1});
  FA<float,1> htrcln = S.alloc<float,1>({0},{((nlay + 1))-(0)+1});
  // per-(g-point, level) radiances of rtrnmc (levels 0..nlayers; g-point fastest, so the
  // per-g-point writes coalesce and each level thread of the sums walks contiguous memory)
  FA<float,2> gdrad = S.alloc<float,2>({1,0},{NG_LW, nlayers + 1});
  FA<float,2> gcdrad = S.alloc<float,2>({1,0},{NG_LW, nlayers + 1});
  FA<float,2> gurad = S.alloc<float,2>({1,0},{NG_LW, nlayers + 1});
  FA<float,2> gcurad = S.alloc<float,2>({1,0},{NG_LW, nlayers + 1});
  Scr Sc = S;
  const int laytrop = ((const int *)hdr_)[0];
  for (int w = tid; w < 16 * nlayers; w += NG_LW) {
    const int lay = w % nlayers + 1;
    lw_taumol_band(nlayers, pavel, wx, coldry, laytrop, jp, jt, jt1, planklay, planklev, plankbnd, colh2o, colco2, colo3, coln2o, colco, colch4, colo2, colbrd, fac00, fac01, fac10, fac11, rat_h2oco2, rat_h2oco2_1, rat_h2oo3, rat_h2oo3_1, rat_h2on2o, rat_h2on2o_1, rat_h2och4, rat_h2och4_1, rat_n2oco2, rat_n2oco2_1, rat_o3co2, rat_o3co2_1, selffac, selffrac, indself, forfac, forfrac, indfor, minorfrac, scaleminor, scaleminorn2, indminor, lpin(fracs, lay), lpin(taug, lay), 1 + w / nlayers, lay, lay, Sc);
  }
}

__global__ __launch_bounds__(NG_LW) void k_rrtmg_lw_p3(LwArgs A, int c0, float *cscr, long per_col,
                                                        float *gscr, long per_g) {
  const int tid = threadIdx.x;
  const int iplon = c0 + blockIdx.x + 1;
  const int nlay = A.nlay;
  const int nlayers = nlay;
  float *const hdr_ = cscr + (long)blockIdx.x * per_col;  // per-column scalars
  Scr S{hdr_ + 64, 1};
  FA<float,1> pavel = S.alloc<float,1>({1},{((nlay + 1))-(1)+1});
  FA<float,1> tavel = S.alloc<float,1>({1},{((nlay + 1))-(1)+1});
  FA<float,1> pz = S.alloc<float,1>({0},{((nlay + 1))-(0)+1});
  FA<float,1> tz = S.alloc<float,1>({0},{((nlay + 1))-(0)+1});
  FA<float,1> coldry = S.alloc<float,1>({1},{((nlay + 1))-(1)+1});
  FA<float,1> wbrodl = S.alloc<float,1>({1},{((nlay + 1))-(1)+1});
  FA<float,2> wkl = S.alloc<float,2>({1,1},{((38))-(1)+1,((nlay + 1))-(1)+1});
  FA<float,2> wx = S.alloc<float,2>({1,1},{((4))-(1)+1,((nlay + 1))-(1)+1});
  FA<float,1> semiss = S.alloc<float,1>({1},{((16))-(1)+1});
  FA<float,2> fracs = S.alloc<float,2>({1,1},{((140))-(1)+1,((nlay + 1))-(1)+1});  // (g, layer)
  FA<float,2> taug = S.alloc<float,2>({1,1},{((140))-(1)+1,((nlay + 1))-(1)+1});  // (g, layer)
  FA<float,2> taut = S.alloc<float,2>({1,1},{((nlay + 1))-(1)+1,((140))-(1)+1});
  FA<float,2> taua = S.alloc<float,2>({1,1},{((nlay + 1))-(1)+1,((16))-(1)+1});
  FA<int,1> jp = S.alloc<int,1>({1},{((nlay + 1))-(1)+1});
  FA<int,1> jt = S.alloc<int,1>({1},{((nlay + 1))-(1)+1});
  FA<int,1> jt1 = S.alloc<int,1>({1},{((nlay + 1))-(1)+1});
  FA<float,2> planklay = S.alloc<float,2>({1,1},{((nlay + 1))-(1)+1,((16))-(1)+1});
  FA<float,2> planklev = S.alloc<float,2>({0,1},{((nlay + 1))-(0)+1,((16))-(1)+1});
  FA<float,1> plankbnd = S.alloc<float,1>({1},{((16))-(1)+1});
  FA<float,1> colh2o = S.alloc<float,1>({1},{((nlay + 1))-(1)+1});
  FA<float,1> colco2 = S.alloc<float,1>({1},{((nlay + 1))-(1)+1});
  FA<float,1> colo3 = S.alloc<float,1>({1},{((nlay + 1))-(1)+1});
  FA<float,1> coln2o = S.alloc<float,1>({1},{((nlay + 1))-(1)+1});
  FA<float,1> colco = S.alloc<float,1>({1},{((nlay + 1))-(1)+1});
  FA<float,1> colch4 = S.alloc<float,1>({1},{((nlay + 1))-(1)+1});
  FA<float,1> colo2 = S.alloc<float,1>({1},{((nlay + 1))-(1)+1});
  FA<float,1> colbrd = S.alloc<float,1>({1},{((nlay + 1))-(1)+1});
  FA<int,1> indself = S.alloc<int,1>({1},{((nlay + 1))-(1)+1});
  FA<int,1> indfor = S.alloc<int,1>({1},{((nlay + 1))-(1)+1});
  FA<float,1> selffac = S.alloc<float,1>({1},{((nlay + 1))-(1)+1});
  FA<float,1> selffrac = S.alloc<float,1>({1},{((nlay + 1))-(1)+1});
  FA<float,1> forfac = S.alloc<float,1>({1},{((nlay + 1))-(1)+1});
  FA<float,1> forfrac = S.alloc<float,1>({1},{((nlay + 1))-(1)+1});
  FA<int,1> indminor = S.alloc<int,1>({1},{((nlay + 1))-(1)+1});
  FA<float,1> minorfrac = S.alloc<float,1>({1},{((nlay + 1))-(1)+1});
  FA<float,1> scaleminor = S.alloc<float,1>({1},{((nlay + 1))-(1)+1});
  FA<float,1> scaleminorn2 = S.alloc<float,1>({1},{((nlay + 1))-(1)+1});
  FA<float,1> fac00 = S.alloc<float,1>({1},{((nlay + 1))-(1)+1});
  FA<float,1> fac01 = S.alloc<float,1>({1},{((nlay + 1))-(1)+1});
  FA<float,1> fac10 = S.alloc<float,1>({1},{((nlay + 1))-(1)+1});
  FA<float,1> fac11 = S.alloc<float,1>({1},{((nlay + 1))-(1)+1});
  FA<float,1> rat_h2oco2 = S.alloc<float,1>({1},{((nlay + 1))-(1)+1});
  FA<float,1> rat_h2oco2_1 = S.alloc<float,1>({1},{((nlay + 1))-(1)+1});
  FA<float,1> rat_h2oo3 = S.alloc<float,1>({1},{((nlay + 1))-(1)+1});
  FA<float,1> rat_h2oo3_1 = S.alloc<float,1>({1},{((nlay + 1))-(1)+1});
  FA<float,1> rat_h2on2o = S.alloc<float,1>({1},{((nlay + 1))-(1)+1});
  FA<float,1> rat_h2on2o_1 = S.alloc<float,1>({1},{((nlay + 1))-(1)+1});
  FA<float,1> rat_h2och4 = S.alloc<float,1>({1},{((nlay + 1))-(1)+1});
  FA<float,1> rat_h2och4_1 = S.alloc<float,1>({1},{((nlay + 1))-(1)+1});
  FA<float,1> rat_n2oco2 = S.alloc<float,1>({1},{((nlay + 1))-(1)+1});
  FA<float,1> rat_n2oco2_1 = S.alloc<float,1>({1},{((nlay + 1))-(1)+1});
  FA<float,1> rat_o3co2 = S.alloc<float,1>({1},{((nlay + 1))-(1)+1});
  FA<float,1> rat_o3co2_1 = S.alloc<float,1>({1},{((nlay + 1))-(1)+1});
  FA<float,2> cldfmc = S.alloc<float,2>({1,1},{((140))-(1)+1,((nlay + 1))-(1)+1});
  FA<float,2> ciwpmc = S.alloc<float,2>({1,1},{((140))-(1)+1,((nlay + 1))-(1)+1});
  FA<float,2> clwpmc = S.alloc<float,2>({1,1},{((140))-(1)+1,((nlay + 1))-(1)+1});
  FA<float,2> cswpmc = S.alloc<float,2>({1,1},{((140))-(1)+1,((nlay + 1))-(1)+1});
  FA<float,1> relqmc = S.alloc<float,1>({1},{((nlay + 1))-(1)+1});
  FA<float,1> reicmc = S.alloc<float,1>({1},{((nlay + 1))-(1)+1});
  FA<float,1> resnmc = S.alloc<float,1>({1},{((nlay + 1))-(1)+1});
  FA<float,2> taucmc = S.alloc<float,2>({1,1},{((140))-(1)+1,((nlay + 1))-(1)+1});
  FA<float,1> totuflux = S.alloc<float,1>({0},{((nlay + 1))-(0)+1});
  FA<float,1> totdflux = S.alloc<float,1>({0},{((nlay + 1))-(0)+1});
  FA<float,1> fnet = S.alloc<float,1>({0},{((nlay + 1))-(0)+1});
  FA<float,1> htr = S.alloc<float,1>({0},{((nlay + 1))-(0)+1});
  FA<float,1> totuclfl = S.alloc<float,1>({0},{((nlay + 1))-(0)+1});
  FA<float,1> totdclfl = S.alloc<float,1>({0},{((nlay + 1))-(0)+1});
  FA<float,1> fnetc = S.alloc<float,1>({0},{((nlay + 1))-(0)+1});
  FA<float,1> htrc = S.alloc<float,1>({0},{((nlay + 1))-(0)+1});
  FA<float,1> totuclnlfl = S.alloc<float,1>({0},{((nlay + 1))-(0)+1});
  FA<float,1> totdclnlfl = S.alloc<float,1>({0},{((nlay + 1))-(0)+1});
  FA<float,1> fnetcln = S.alloc<float,1>({0},{((nlay + 1))-(0)+1});
  FA<float,1> htrcln = S.alloc<float,1>({0},{((nlay + 1))-(0)+1});
  // per-(g-point, level) radiances of rtrnmc (levels 0..nlayers; g-point fastest, so the
  // per-g-point writes coalesce and each level thread of the sums walks contiguous memory)
  FA<float,2> gdrad = S.alloc<float,2>({1,0},{NG_LW, nlayers + 1});
  FA<float,2> gcdrad = S.alloc<float,2>({1,0},{NG_LW, nlayers + 1});
  FA<float,2> gurad = S.alloc<float,2>({1,0},{NG_LW, nlayers + 1});
  FA<float,2> gcurad = S.alloc<float,2>({1,0},{NG_LW, nlayers + 1});
  Scr Sc = S;
  __shared__ float s_secdiff[17];
  __shared__ int s_icldlyr[256];
  if (tid == 0) {
    const float pwvcm = ((const float *)hdr_)[1];
    // rtrnmc: secdiff
    for (int ibnd = 1; ibnd <= (16); ibnd += 1) {
      float sd;
      if ((((ibnd == 1) || (ibnd == 4)) || (ibnd >= 10))) {
        sd = 1.66f;
      } else {
        sd = (FA_rrtmg_lw_rtrnmc_a0()(ibnd) + (FA_rrtmg_lw_rtrnmc_a1()(ibnd) * wrfm::expf((FA_rrtmg_lw_rtrnmc_a2()(ibnd) * pwvcm))));
        if ((sd > 1.80f)) {
          sd = 1.80f;
        }
        if ((sd < 1.50f)) {
          sd = 1.50f;
        }
      }
      s_secdiff[ibnd] = sd;
    }
  }
  for (int lay = tid + 1; lay <= nlayers; lay += NG_LW) {
    int c = 0;
    for (int ig = 1; ig <= (140); ig += 1)
      if ((cldfmc(ig,lay) == 1.0f)) c = 1;
    s_icldlyr[lay] = c;
  }
  __syncthreads();
  // ---- per g-point: taut (iaer = 10) and rtrnmc radiative transfer ----
  {
    const int igc = tid + 1;
    const int iband = FA_rrlw_wvn_ngb()(igc);
    Scr G{gscr + (long)blockIdx.x * NG_LW * per_g + tid, (long)NG_LW};
    float *const gbase = G.p;
    // taut(:, igc) kept per thread (interleaved across the block: coalesced); the body reads it
    // as taut(lev, igc) through a view whose g-point index is pinned to igc
    FA<float,1> tautg = G.alloc<float,1>({1},{(nlayers)-(1)+1});
    for (int k = 1; k <= nlayers; k += 1) {
      tautg(k) = (taug(igc,k) + taua(k,FA_rrlw_wvn_ngb()(igc)));
    }
    FA<float,2> taut; taut.p = tautg.p; taut.lb[0] = 1; taut.lb[1] = igc; taut.ex[0] = 1;
    taut.ex[1] = 1; taut.st = tautg.st;
    FA<float,1> atot = G.alloc<float,1>({1},{(nlayers)-(1)+1});
    FA<float,1> atrans = G.alloc<float,1>({1},{(nlayers)-(1)+1});
    FA<float,1> bbugas = G.alloc<float,1>({1},{(nlayers)-(1)+1});
    FA<float,1> bbutot = G.alloc<float,1>({1},{(nlayers)-(1)+1});
    FA<float,1> odcld = G.alloc<float,1>({1},{(nlayers)-(1)+1});
    FA<float,1> efclfrac = G.alloc<float,1>({1},{(nlayers)-(1)+1});
    if ((G.p - gbase) / NG_LW > per_g) __builtin_trap();
    FA<float,1> dinc{&gdrad(igc,0), {0}, {nlayers + 1}, NG_LW};
    FA<float,1> cdinc{&gcdrad(igc,0), {0}, {nlayers + 1}, NG_LW};
    FA<float,1> uinc{&gurad(igc,0), {0}, {nlayers + 1}, NG_LW};
    FA<float,1> cuinc{&gcurad(igc,0), {0}, {nlayers + 1}, NG_LW};
    float *const secdiff_p = s_secdiff;
    auto secdiff = [secdiff_p](int ib) -> float { return secdiff_p[ib]; };
    auto icldlyr = [](int lay) -> int { return s_icldlyr[lay]; };
    for (int lay = 1; lay <= nlayers; lay += 1) {
      if ((cldfmc(igc,lay) == 1.0f)) {
        const int ib = FA_rrlw_wvn_ngb()(igc);
        odcld(lay) = (secdiff(ib) * taucmc(igc,lay));
        const float transcld = wrfm::expf((-odcld(lay)));
        const float abscld = (1.0f - transcld);
        efclfrac(lay) = (abscld * cldfmc(igc,lay));
      } else {
        odcld(lay) = 0.0f;
        efclfrac(lay) = 0.0f;
      }
    }
    float radld = 0, radclrd = 0, plfrac = 0, blay = 0, dplankup = 0, dplankdn = 0, odepth = 0,
          odtot = 0, odepth_rec = 0, odtot_rec = 0, gassrc = 0, tblind = 0, tfactot = 0, bbd = 0,
          bbdtot = 0, tfacgas = 0, transc = 0, tausfac = 0, rad0 = 0, reflect = 0, radlu = 0,
          radclru = 0;
    int lev = 0, iclddn = 0, ittot = 0, itgas = 0, itr = 0;
    radld = 0.0f;
    radclrd = 0.0f;
    iclddn = 0;
    for (lev = nlayers; lev >= 1; lev += (-1)) {
      plfrac = fracs(igc,lev);
      blay = planklay(lev,iband);
      dplankup = (planklev(lev,iband) - blay);
      dplankdn = (planklev((lev - 1),iband) - blay);
      odepth = (secdiff(iband) * taut(lev,igc));
      if ((odepth < 0.0f)) {
        odepth = 0.0f;
      }
      if ((icldlyr(lev) == 1)) {
        iclddn = 1;
        odtot = (odepth + odcld(lev));
        if ((odtot < 0.06f)) {
          atrans(lev) = (odepth - ((0.5f * odepth) * odepth));
          odepth_rec = ((*g_rrtmg_lw_rtrnmc_rec_6) * odepth);
          gassrc = ((plfrac * ((blay + (dplankdn * odepth_rec)))) * atrans(lev));
          atot(lev) = (odtot - ((0.5f * odtot) * odtot));
          odtot_rec = ((*g_rrtmg_lw_rtrnmc_rec_6) * odtot);
          bbdtot = (plfrac * ((blay + (dplankdn * odtot_rec))));
          bbd = (plfrac * ((blay + (dplankdn * odepth_rec))));
          radld = (((radld - (radld * ((atrans(lev) + (efclfrac(lev) * ((1.0f - atrans(lev)))))))) + gassrc) + (cldfmc(igc,lev) * (((bbdtot * atot(lev)) - gassrc))));
          dinc((lev - 1)) = radld;
          bbugas(lev) = (plfrac * ((blay + (dplankup * odepth_rec))));
          bbutot(lev) = (plfrac * ((blay + (dplankup * odtot_rec))));
        } else if ((odepth <= 0.06f)) {
          atrans(lev) = (odepth - ((0.5f * odepth) * odepth));
          odepth_rec = ((*g_rrtmg_lw_rtrnmc_rec_6) * odepth);
          gassrc = ((plfrac * ((blay + (dplankdn * odepth_rec)))) * atrans(lev));
          odtot = (odepth + odcld(lev));
          tblind = (odtot / (((*g_rrlw_tbl_bpade) + odtot)));
          ittot = (((10000.0f) * tblind) + 0.5f);
          tfactot = FA_rrlw_tbl_tfn_tbl()(ittot);
          bbdtot = (plfrac * ((blay + (tfactot * dplankdn))));
          bbd = (plfrac * ((blay + (dplankdn * odepth_rec))));
          atot(lev) = (1.0f - FA_rrlw_tbl_exp_tbl()(ittot));
          radld = (((radld - (radld * ((atrans(lev) + (efclfrac(lev) * ((1.0f - atrans(lev)))))))) + gassrc) + (cldfmc(igc,lev) * (((bbdtot * atot(lev)) - gassrc))));
          dinc((lev - 1)) = radld;
          bbugas(lev) = (plfrac * ((blay + (dplankup * odepth_rec))));
          bbutot(lev) = (plfrac * ((blay + (tfactot * dplankup))));
        } else {
          tblind = (odepth / (((*g_rrlw_tbl_bpade) + odepth)));
          itgas = (((10000.0f) * tblind) + 0.5f);
          odepth = FA_rrlw_tbl_tau_tbl()(itgas);
          atrans(lev) = (1.0f - FA_rrlw_tbl_exp_tbl()(itgas));
          tfacgas = FA_rrlw_tbl_tfn_tbl()(itgas);
          gassrc = ((atrans(lev) * plfrac) * ((blay + (tfacgas * dplankdn))));
          odtot = (odepth + odcld(lev));
          tblind = (odtot / (((*g_rrlw_tbl_bpade) + odtot)));
          ittot = (((10000.0f) * tblind) + 0.5f);
          tfactot = FA_rrlw_tbl_tfn_tbl()(ittot);
          bbdtot = (plfrac * ((blay + (tfactot * dplankdn))));
          bbd = (plfrac * ((blay + (tfacgas * dplankdn))));
          atot(lev) = (1.0f - FA_rrlw_tbl_exp_tbl()(ittot));
          radld = (((radld - (radld * ((atrans(lev) + (efclfrac(lev) * ((1.0f - atrans(lev)))))))) + gassrc) + (cldfmc(igc,lev) * (((bbdtot * atot(lev)) - gassrc))));
          dinc((lev - 1)) = radld;
          bbugas(lev) = (plfrac * ((blay + (tfacgas * dplankup))));
          bbutot(lev) = (plfrac * ((blay + (tfactot * dplankup))));
        }
      } else {
        if ((odepth <= 0.06f)) {
          atrans(lev) = (odepth - ((0.5f * odepth) * odepth));
          odepth = ((*g_rrtmg_lw_rtrnmc_rec_6) * odepth);
          bbd = (plfrac * ((blay + (dplankdn * odepth))));
          bbugas(lev) = (plfrac * ((blay + (dplankup * odepth))));
        } else {
          tblind = (odepth / (((*g_rrlw_tbl_bpade) + odepth)));
          itr = (((10000.0f) * tblind) + 0.5f);
          transc = FA_rrlw_tbl_exp_tbl()(itr);
          atrans(lev) = (1.0f - transc);
          tausfac = FA_rrlw_tbl_tfn_tbl()(itr);
          bbd = (plfrac * ((blay + (tausfac * dplankdn))));
          bbugas(lev) = (plfrac * ((blay + (tausfac * dplankup))));
        }
        radld = (radld + (((bbd - radld)) * atrans(lev)));
        dinc((lev - 1)) = radld;
      }
      if ((iclddn == 1)) {
        radclrd = (radclrd + (((bbd - radclrd)) * atrans(lev)));
        cdinc((lev - 1)) = radclrd;
      } else {
        radclrd = radld;
        cdinc((lev - 1)) = radclrd;
      }
    }
    rad0 = (fracs(igc,1) * plankbnd(iband));
    reflect = (1.0f - semiss(iband));
    radlu = (rad0 + (reflect * radld));
    radclru = (rad0 + (reflect * radclrd));
    uinc(0) = radlu;
    cuinc(0) = radclru;
    for (lev = 1; lev <= nlayers; lev += 1) {
      if ((icldlyr(lev) == 1)) {
        gassrc = (bbugas(lev) * atrans(lev));
        radlu = (((radlu - (radlu * ((atrans(lev) + (efclfrac(lev) * ((1.0f - atrans(lev)))))))) + gassrc) + (cldfmc(igc,lev) * (((bbutot(lev) * atot(lev)) - gassrc))));
        uinc(lev) = radlu;
      } else {
        radlu = (radlu + (((bbugas(lev) - radlu)) * atrans(lev)));
        uinc(lev) = radlu;
      }
      if ((iclddn == 1)) {
        radclru = (radclru + (((bbugas(lev) - radclru)) * atrans(lev)));
        cuinc(lev) = radclru;
      } else {
        radclru = radlu;
        cuinc(lev) = radclru;
      }
    }
  }
  __syncthreads();
  // ---- rtrnmc band sums (CPU g order) and flux / heating-rate epilogue, one thread per level ----
  for (int lev = tid; lev <= nlayers; lev += NG_LW) {
    float tu = 0.0f, td = 0.0f, tuc = 0.0f, tdc = 0.0f;
    int ig = 1;
    for (int iband = 1; iband <= 16; iband += 1) {
      float urad = 0.0f, drad = 0.0f, clrurad = 0.0f, clrdrad = 0.0f;
      for (; ig <= FA_rrlw_wvn_ngs()(iband); ig += 1) {
        if (lev < nlayers) {
          drad = (drad + gdrad(ig,lev));
          clrdrad = (clrdrad + gcdrad(ig,lev));
        }
        urad = (urad + gurad(ig,lev));
        clrurad = (clrurad + gcurad(ig,lev));
      }
      const float uflux = (urad * (*g_rrtmg_lw_rtrnmc_wtdiff));
      const float dflux = (drad * (*g_rrtmg_lw_rtrnmc_wtdiff));
      tu = (tu + (uflux * FA_rrlw_wvn_delwave()(iband)));
      td = (td + (dflux * FA_rrlw_wvn_delwave()(iband)));
      const float uclfl = (clrurad * (*g_rrtmg_lw_rtrnmc_wtdiff));
      const float dclfl = (clrdrad * (*g_rrtmg_lw_rtrnmc_wtdiff));
      tuc = (tuc + (uclfl * FA_rrlw_wvn_delwave()(iband)));
      tdc = (tdc + (dclfl * FA_rrlw_wvn_delwave()(iband)));
    }
    totuflux(lev) = (tu * (*g_rrlw_con_fluxfac));
    totdflux(lev) = (td * (*g_rrlw_con_fluxfac));
    fnet(lev) = (totuflux(lev) - totdflux(lev));
    totuclfl(lev) = (tuc * (*g_rrlw_con_fluxfac));
    totdclfl(lev) = (tdc * (*g_rrlw_con_fluxfac));
    fnetc(lev) = (totuclfl(lev) - totdclfl(lev));
    const int k = lev;
    A.uflx(iplon,(k + 1)) = totuflux(k);
    A.dflx(iplon,(k + 1)) = totdflux(k);
    A.uflxc(iplon,(k + 1)) = totuclfl(k);
    A.dflxc(iplon,(k + 1)) = totdclfl(k);
    A.uflxcln(iplon,(k + 1)) = 0.0f;
    A.dflxcln(iplon,(k + 1)) = 0.0f;
  }
  __syncthreads();
  for (int l = tid; l <= nlayers - 1; l += NG_LW) {
    const int lev = l + 1;
    A.hr(iplon,(l + 1)) = (((*g_rrlw_con_heatfac) * ((fnet(l) - fnet(lev)))) / ((pz(l) - pz(lev))));
    A.hrc(iplon,(l + 1)) = (((*g_rrlw_con_heatfac) * ((fnetc(l) - fnetc(lev)))) / ((pz(l) - pz(lev))));
  }
}

// ext arrays: extents of each Fortran array (SIZE(x,1..rank)), packed in argument order.
extern "C" void rrtmg_lw_hip(const int *ncol, const int *nlay, const int *icld, const float *play,
                             const float *plev, const float *tlay, const float *tlev,
                             const float *tsfc, const float *h2ovmr, const float *o3vmr,
                             const float *co2vmr, const float *ch4vmr, const float *n2ovmr,
                             const float *o2vmr, const float *cfc11vmr, const float *cfc12vmr,
                             const float *cfc22vmr, const float *ccl4vmr, const float *emis,
                             const int *inflglw, const int *iceflglw, const int *liqflglw,
                             const float *cldfmcl, const float *taucmcl, const float *ciwpmcl,
                             const float *clwpmcl, const float *cswpmcl, const float *reicmcl,
                             const float *relqmcl, const float *resnmcl, const float *tauaer,
                             float *uflx, float *dflx, float *hr, float *uflxc, float *dflxc,
                             float *hrc, float *uflxcln, float *dflxcln,
                             const int *calc_clean_atm_diag, const int *ext) {
  LwArgs A;
  A.ncol = *ncol; A.nlay = *nlay; A.icld = *icld;
  A.inflglw = *inflglw; A.iceflglw = *iceflglw; A.liqflglw = *liqflglw;
  A.calc_clean = *calc_clean_atm_diag;
  if (A.ncol < 1) return;
  const int *e = ext;
#define F2(dst, src) do { dst = fa<float, 2>(DEV(float, src), e); e += 2; } while (0)
#define F1(dst, src) do { dst = fa<float, 1>(DEV(float, src), e); e += 1; } while (0)
#define F3(dst, src) do { dst = fa<float, 3>(DEV(float, src), e); e += 3; } while (0)
  F2(A.play, play); F2(A.plev, plev); F2(A.tlay, tlay); F2(A.tlev, tlev); F1(A.tsfc, tsfc);
  F2(A.h2o, h2ovmr); F2(A.o3, o3vmr); F2(A.co2, co2vmr); F2(A.ch4, ch4vmr); F2(A.n2o, n2ovmr);
  F2(A.o2, o2vmr); F2(A.cfc11, cfc11vmr); F2(A.cfc12, cfc12vmr); F2(A.cfc22, cfc22vmr);
  F2(A.ccl4, ccl4vmr); F2(A.emis, emis);
  F3(A.cldf, cldfmcl); F3(A.tauc, taucmcl); F3(A.ciwp, ciwpmcl); F3(A.clwp, clwpmcl);
  F3(A.cswp, cswpmcl); F2(A.reic, reicmcl); F2(A.relq, relqmcl); F2(A.resn, resnmcl);
  F3(A.tauaer, tauaer);
  F2(A.uflx, uflx); F2(A.dflx, dflx); F2(A.hr, hr); F2(A.uflxc, uflxc); F2(A.dflxc, dflxc);
  F2(A.hrc, hrc); F2(A.uflxcln, uflxcln); F2(A.dflxcln, dflxcln);
#undef F1
#undef F2
#undef F3
  static const bool serial = getenv("WRF_RRTMG_SERIAL") != nullptr;
  static const bool timing = getenv("WRF_RRTMG_TIME") != nullptr;
  hipEvent_t ev0, ev1;
  if (timing) { hipEventCreate(&ev0); hipEventCreate(&ev1); hipEventRecord(ev0, wrf_gpu_stream()); }
  if (serial) {
    const long max_bytes = 1L << 30;
    const long per_col = scratch_per_col(A.nlay);
    int chunk = (int)std::min<long>(A.ncol, std::max<long>(256, max_bytes / (per_col * 4)));
    float *scr = (float *)wrf_gpu_scratch(45, (size_t)per_col * chunk * sizeof(float));
    for (int c0 = 0; c0 < A.ncol; c0 += chunk) {
      int n = std::min(chunk, A.ncol - c0);
      hipLaunchKernelGGL(k_rrtmg_lw, dim3((n + 63) / 64), dim3(64), 0, wrf_gpu_stream(), A, c0, n, scr);
      WRF_KERNEL_POST();
    }
  } else {
    const long max_bytes = 4L << 30;
    const long per_col = lw_par_per_col(A.nlay), per_g = lw_par_per_g(A.nlay);
    const long per_blk = per_col + NG_LW * per_g;
    int chunk = (int)std::min<long>(A.ncol, std::max<long>(64, max_bytes / (per_blk * 4)));
    float *cs = (float *)wrf_gpu_scratch(45, (size_t)per_col * chunk * sizeof(float));
    float *gs = (float *)wrf_gpu_scratch(51, (size_t)NG_LW * per_g * chunk * sizeof(float));
    for (int c0 = 0; c0 < A.ncol; c0 += chunk) {
      int n = std::min(chunk, A.ncol - c0);
      hipLaunchKernelGGL(k_rrtmg_lw_p1, dim3(n), dim3(NG_LW), 0, wrf_gpu_stream(), A, c0, cs, per_col, gs, per_g);
      WRF_KERNEL_POST();
      hipLaunchKernelGGL(k_rrtmg_lw_p2, dim3(n), dim3(NG_LW), 0, wrf_gpu_stream(), A, c0, cs, per_col, gs, per_g);
      WRF_KERNEL_POST();
      hipLaunchKernelGGL(k_rrtmg_lw_p3, dim3(n), dim3(NG_LW), 0, wrf_gpu_stream(), A, c0, cs, per_col, gs, per_g);
      WRF_KERNEL_POST();
    }
  }
  if (timing) {
    hipEventRecord(ev1, wrf_gpu_stream()); hipEventSynchronize(ev1);
    float ms = 0; hipEventElapsedTime(&ms, ev0, ev1);
    fprintf(stderr, "WRF_RRTMG_TIME lw %s ncol=%d nlay=%d %.3f ms\n", serial ? "serial" : "gpar", A.ncol, A.nlay, ms);
    hipEventDestroy(ev0); hipEventDestroy(ev1);
  }
}
