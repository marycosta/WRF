// mcica.hip -- McICA stochastic cloud generator for RRTMG LW and SW on the GPU:
// generate_stochastic_clouds (module_ra_rrtmg_lw.F) / generate_stochastic_clouds_sw
// (module_ra_rrtmg_sw.F) with the kissvec generator (irng = 0, the only setting WRF uses).
// One thread per column; the column's sub-column loop is sequential, exactly as kissvec walks
// its per-column seeds on the CPU, so the random streams -- and hence the sub-columns -- are
// bitwise identical to the host. Only plain float multiplies/adds and integer arithmetic are
// involved (no transcendentals), except exp() for the overlap parameter alpha in the
// exponential(-random) overlaps icld = 4, 5 (double-evaluated, correctly rounded).
//
// Layouts (Fortran, column-major): play/cld/clwp/ciwp/cswp/hgt (ncol,nlay); decorr (ncol);
// tauc/ssac/asmc/fsfc (nband,ncol,nlay); outputs (nsub,ncol,nlay); nmap(nsub) = band index
// (1-based) of each g-point (LW: ngb; SW: ngb - ngb(1) + 1).
// Scratch: CDF lives in cld_stoch, CDF2 (icld = 4, 5) in clwp_stoch until the final pass.
#include "wrf_gpu.h"
#include <cstdio>

namespace mcica {
struct Args {
  int ncol, nlay, nsub, nband, icld, changeseed, sw;
  const float *play, *cld, *clwp, *ciwp, *cswp, *hgt, *decorr, *tauc, *ssac, *asmc, *fsfc;
  const int *nmap;
  float *cld_s, *clwp_s, *ciwp_s, *cswp_s, *tauc_s, *ssac_s, *asmc_s, *fsfc_s;
};

struct Kiss {
  unsigned s1, s2, s3, s4;
  __device__ inline float next() {
    s1 = 69069u * s1 + 1327217885u;
    unsigned t = s2;
    t = t ^ (t << 13);
    t = t ^ (t >> 17);
    t = t ^ (t << 5);
    s2 = t;
    s3 = 18000u * (s3 & 65535u) + (s3 >> 16);
    s4 = 30903u * (s4 & 65535u) + (s4 >> 16);
    int kiss = (int)(s1 + s2 + (s3 << 16) + s4);
    return __fadd_rn(__fmul_rn((float)kiss, 2.328306e-10f), 0.5f);
  }
};

__device__ inline unsigned seed_of(float play_hpa) {
  float pmid = play_hpa * 1.e2f;
  float fr = pmid - (float)(int)pmid;
  return (unsigned)(int)(fr * 1000000000.f);
}

__global__ void k_mcica(Args A) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= A.ncol) return;
  const int ncol = A.ncol, nlay = A.nlay, nsub = A.nsub;
  auto c2 = [&](int l) { return (long)i + (long)(l - 1) * ncol; };                       // (i,l)
  auto c3 = [&](int s, int l) { return (long)(s - 1) + (long)nsub * c2(l); };          // (s,i,l)
  auto cb = [&](int n, int l, int nb) { return (long)(n - 1) + (long)nb * c2(l); };    // (n,i,l)
  const float cldmin = 1.0e-20f;
  auto cldf = [&](int l) { float v = A.cld[c2(l)]; return v < cldmin ? 0.f : v; };
  float *CDF = A.cld_s, *CDF2 = A.clwp_s;
  Kiss r;
  r.s1 = seed_of(A.play[c2(1)]);
  r.s2 = seed_of(A.play[c2(2)]);
  r.s3 = seed_of(A.play[c2(3)]);
  r.s4 = seed_of(A.play[c2(4)]);
  for (int n = 1; n <= A.changeseed; ++n) (void)r.next();
  const int ov = A.icld;
  if (ov == 1 || ov == 2) {
    for (int s = 1; s <= nsub; ++s)
      for (int l = 1; l <= nlay; ++l) CDF[c3(s, l)] = r.next();
    if (ov == 2)
      for (int l = 2; l <= nlay; ++l) {
        const float cm = cldf(l - 1);
        for (int s = 1; s <= nsub; ++s) {
          if (CDF[c3(s, l - 1)] > 1.f - cm) CDF[c3(s, l)] = CDF[c3(s, l - 1)];
          else CDF[c3(s, l)] = CDF[c3(s, l)] * (1.f - cm);
        }
      }
  } else if (ov == 3) {
    for (int s = 1; s <= nsub; ++s) {
      float x = r.next();
      for (int l = 1; l <= nlay; ++l) CDF[c3(s, l)] = x;
    }
  } else if (ov == 4 || ov == 5) {
    for (int s = 1; s <= nsub; ++s)
      for (int l = 1; l <= nlay; ++l) {
        CDF[c3(s, l)] = r.next();
        CDF2[c3(s, l)] = r.next();
      }
    const float zo_inv = 1.f / A.decorr[i];
    for (int l = 2; l <= nlay; ++l) {
      float alpha = wrfm::expf(-(A.hgt[c2(l)] - A.hgt[c2(l - 1)]) * zo_inv);
      if (ov == 5 && cldf(l) == 0.0f && cldf(l - 1) > 0.0f) alpha = 0.0f;
      for (int s = 1; s <= nsub; ++s)
        if (CDF2[c3(s, l)] < alpha) CDF[c3(s, l)] = CDF[c3(s, l - 1)];
    }
  } else {
    return;
  }
  for (int l = 1; l <= nlay; ++l) {
    const float cl = cldf(l);
    for (int s = 1; s <= nsub; ++s) {
      const long e = c3(s, l);
      if (CDF[e] >= 1.f - cl) {
        const long b = cb(A.nmap[s - 1], l, A.nband);
        A.cld_s[e] = 1.f;
        A.clwp_s[e] = A.clwp[c2(l)];
        A.ciwp_s[e] = A.ciwp[c2(l)];
        A.cswp_s[e] = A.cswp[c2(l)];
        A.tauc_s[e] = A.tauc[b];
        if (A.sw) { A.ssac_s[e] = A.ssac[b]; A.asmc_s[e] = A.asmc[b]; A.fsfc_s[e] = A.fsfc[b]; }
      } else {
        A.cld_s[e] = 0.f;
        A.clwp_s[e] = 0.f;
        A.ciwp_s[e] = 0.f;
        A.cswp_s[e] = 0.f;
        A.tauc_s[e] = 0.f;
        if (A.sw) { A.ssac_s[e] = 1.f; A.asmc_s[e] = 0.f; A.fsfc_s[e] = 0.f; }
      }
    }
  }
}
}  // namespace mcica

// sw = 0: LW (ssac/asmc/fsfc and their outputs unused, may be null). Pointers are host
// addresses of arrays already mirrored on the device (gpu_in_r / gpu_map_r).
extern "C" void mcica_hip(const int *ncol, const int *nlay, const int *nsub, const int *nband,
                          const int *icld, const int *changeseed, const int *sw,
                          const float *play, const float *cld, const float *clwp,
                          const float *ciwp, const float *cswp, const float *hgt,
                          const float *decorr, const float *tauc, const float *ssac,
                          const float *asmc, const float *fsfc, const int *nmap, float *cld_s,
                          float *clwp_s, float *ciwp_s, float *cswp_s, float *tauc_s,
                          float *ssac_s, float *asmc_s, float *fsfc_s) {
  if (*ncol < 1 || *icld < 1 || *icld > 5) return;
  if (*nlay < 4) { fprintf(stderr, "mcica_hip: kissvec seeds need nlay >= 4\n"); abort(); }
  mcica::Args A;
  A.ncol = *ncol; A.nlay = *nlay; A.nsub = *nsub; A.nband = *nband; A.icld = *icld;
  A.changeseed = *changeseed; A.sw = *sw;
  A.play = DEV(const float, play); A.cld = DEV(const float, cld);
  A.clwp = DEV(const float, clwp); A.ciwp = DEV(const float, ciwp);
  A.cswp = DEV(const float, cswp); A.hgt = DEV(const float, hgt);
  A.decorr = DEV(const float, decorr); A.tauc = DEV(const float, tauc);
  A.nmap = DEV(const int, nmap);
  A.cld_s = DEV(float, cld_s); A.clwp_s = DEV(float, clwp_s); A.ciwp_s = DEV(float, ciwp_s);
  A.cswp_s = DEV(float, cswp_s); A.tauc_s = DEV(float, tauc_s);
  if (A.sw) {
    A.ssac = DEV(const float, ssac); A.asmc = DEV(const float, asmc);
    A.fsfc = DEV(const float, fsfc);
    A.ssac_s = DEV(float, ssac_s); A.asmc_s = DEV(float, asmc_s); A.fsfc_s = DEV(float, fsfc_s);
  } else {
    A.ssac = A.asmc = A.fsfc = nullptr; A.ssac_s = A.asmc_s = A.fsfc_s = nullptr;
  }
  const int nt = 64;
  hipLaunchKernelGGL(mcica::k_mcica, dim3((A.ncol + nt - 1) / nt), dim3(nt), 0,
                     wrf_gpu_stream(), A);
  WRF_KERNEL_POST();
}
