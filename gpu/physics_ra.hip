// physics_ra.hip -- radiation ports (phys/module_ra_*.F)
#include "wrf_gpu_protos.h"

// ---------------------------------------------------------------------------------------
// Dudhia shortwave (phys/module_ra_sw.F: SWRAD + SWPARA, without the optional slope_rad
// path, which SWRAD never passes). One thread per column. The Fortran copies the column
// into top-down 1D arrays (K=1 at the model top, NK = kme-1-K+kms) and integrates the
// downward flux from the top; here the same top-down loop reads the 3D arrays directly and
// adds each layer's heating to RTHRATEN at its level as soon as it is known.
// OPTIONAL arguments arrive as NULL when absent.
// ---------------------------------------------------------------------------------------
__constant__ float c_albtab[20] = {0.f,  0.f,  0.f,  0.f,  69.f, 58.f, 40.f, 15.f, 90.f, 80.f,
                                   70.f, 60.f, 94.f, 90.f, 82.f, 78.f, 96.f, 92.f, 85.f, 80.f};
__constant__ float c_abstab[20] = {0.f, 0.f, 0.f, 0.f,  0.f, 2.5f, 4.f,  5.f,  0.f, 2.6f,
                                   7.f, 10.f, 0.f, 3.3f, 10.f, 14.f, 0.f, 3.7f, 10.f, 15.f};
__constant__ float c_xmuval[4] = {0.f, 0.2f, 0.5f, 1.0f};

struct SWArgs {
  float *rthraten, *gsw;
  const float *albedo, *t3d, *qv3d, *qc3d, *qr3d, *qi3d, *qs3d, *qg3d, *p3d, *pi3d, *dz8w,
      *pm25d, *pm25w, *coszen, *obscur;
  float r, cp, solcon, cssca;
  int icloud, warm_rain, f_qv, f_qc, f_qr, f_qi, f_qs, f_qg;
};

__global__ void k_swrad(SWArgs A, wrf_dims d) {
  int i = d.its + blockIdx.x * blockDim.x + threadIdx.x;
  int j = d.jts + blockIdx.y * blockDim.y + threadIdx.y;
  if (i > d.ite || j > d.jte) return;
  Idx3 x3(d);
  const long ij = Idx2(d)(i, j);
  const float bext340 = 5.E-6f, bexth2o = 5.E-6f;
  const float soltop = A.solcon * (1.f - A.obscur[ij]);
  const float csza = A.coszen[ij];
  const bool sun = !(csza <= 1.E-9f) && !(soltop <= 1.E-9f);
  float gsw0 = 0.0f;
  const float xmu = csza;
  const float sdown1 = soltop * xmu;
  float sdk = sdown1;  // SDOWN(K)
  float ww = 0.f, uv = 0.f, oldalb = 0.f, oldabc = 0.f, totabs = 0.f, dsca = 0.f, dabs = 0.f,
        dscld = 0.f, dabsa = 0.f;
  for (int K = d.kts; K <= d.kte; ++K) {
    const int NK = d.kme - 1 - K + d.kms;
    const long ik = x3(i, NK, j);
    float tten = 0.f;
    if (sun) {
      const float T = A.t3d[ik], P = A.p3d[ik], DZ = A.dz8w[ik];
      // column moisture, as SWRAD builds QV1D..QG1D
      float qv = 0.f, qc = 0.f, qr = 0.f, qi = 0.f, qs = 0.f, qg = 0.f;
      if (A.f_qv && A.qv3d) qv = fmaxf(0.f, A.qv3d[ik]);
      if (A.f_qc && A.qc3d) qc = fmaxf(0.f, A.qc3d[ik]);
      if (A.f_qr && A.qr3d) qr = fmaxf(0.f, A.qr3d[ik]);
      if (A.f_qi && A.qi3d) {
        qi = fmaxf(0.f, A.qi3d[ik]);
      } else if (!A.warm_rain) {
        if (T < 273.15f) {
          qi = qc;
          qc = 0.f;
          qs = qr;
          qr = 0.f;
        }
      }
      if (A.f_qs && A.qs3d) qs = fmaxf(0.f, A.qs3d[ik]);
      if (A.f_qg && A.qg3d) qg = fmaxf(0.f, A.qg3d[ik]);
      const float aer_dry = (A.pm25d && A.pm25w) ? A.pm25d[ik] : 0.f;
      const float aer_water = (A.pm25d && A.pm25w) ? A.pm25w[ik] : 0.f;
      // SWPARA layer K
      const float ro = P / (A.r * T);
      const float xwvp = ro * qv * DZ * 1000.f;
      const float xatp = ro * DZ;
      const float xlwp = (A.icloud == 0)
                             ? 0.f
                             : ro * 1000.f * DZ * (qc + 0.1f * qi + 0.05f * qr + 0.02f * qs + 0.05f * qg);
      ww = ww + xlwp;
      uv = uv + xwvp;
      const float wgm = ww / xmu;
      const float ugcm = uv * 0.0001f / xmu;
      const float oldabs = totabs;
      totabs = 2.9f * ugcm / (wrfm::powf(1.f + 141.5f * ugcm, 0.635f) + 5.925f * ugcm);
      const float beta = 0.4f * (1.0f - xmu) + 0.1f;
      float xsca = (A.cssca * xatp + beta * aer_dry * bext340 * DZ + beta * aer_water * bexth2o * DZ) / xmu;
      float xabs = (totabs - oldabs) * (sdown1 - dscld - dsca - dabsa) / sdk;
      float xabsa = 0.f;
      if (xabs < 0.f) xabs = 0.f;
      float alw = (float)::log10((double)(wgm + 1.f));
      if (alw > 3.999f) alw = 3.999f;
      int iil = 0, iu = 0;
      float xi = 0.f;
      for (int ii = 1; ii <= 3; ++ii) {
        if (xmu > c_xmuval[ii - 1]) {
          iil = ii;
          iu = ii + 1;
          xi = (xmu - c_xmuval[ii - 1]) / (c_xmuval[ii] - c_xmuval[ii - 1]) + (float)iil;
        }
      }
      const int jjl = (int)alw + 1;
      const int ju = jjl + 1;
      const float yj = alw + 1.f;
#define TAB(t, a, b) t[((a)-1) + ((b)-1) * 4]
      const float den = (float)((iu - iil) * (ju - jjl));
      const float alba = (TAB(c_albtab, iu, ju) * (xi - iil) * (yj - jjl) +
                          TAB(c_albtab, iil, ju) * (iu - xi) * (yj - jjl) +
                          TAB(c_albtab, iu, jjl) * (xi - iil) * (ju - yj) +
                          TAB(c_albtab, iil, jjl) * (iu - xi) * (ju - yj)) / den;
      const float absc = (TAB(c_abstab, iu, ju) * (xi - iil) * (yj - jjl) +
                          TAB(c_abstab, iil, ju) * (iu - xi) * (yj - jjl) +
                          TAB(c_abstab, iu, jjl) * (xi - iil) * (ju - yj) +
                          TAB(c_abstab, iil, jjl) * (iu - xi) * (ju - yj)) / den;
#undef TAB
      float xalb = (alba - oldalb) * (sdown1 - dsca - dabs) / sdk;
      float xabsc = (absc - oldabc) * (sdown1 - dsca - dabs) / sdk;
      if (xalb < 0.f) xalb = 0.f;
      if (xabsc < 0.f) xabsc = 0.f;
      dscld = dscld + (xalb + xabsc) * sdk * 0.01f;
      dsca = dsca + xsca * sdk;
      dabs = dabs + xabs * sdk;
      dabsa = dabsa + xabsa * sdk;
      oldalb = alba;
      oldabc = absc;
      float trans0 = 100.f - xalb - xabsc - xabs * 100.f - xsca * 100.f;
      if (trans0 < 1.f) {
        float ff = 99.f / (xalb + xabsc + xabs * 100.f + xsca * 100.f);
        xalb = xalb * ff;
        xabsc = xabsc * ff;
        xabs = xabs * ff;
        xsca = xsca * ff;
        trans0 = 1.f;
      }
      const float sdk1 = fmaxf(1.E-9f, sdk * trans0 * 0.01f);
      tten = sdk * (xabsc + xabs * 100.f + xabsa * 100.f) * 0.01f / (ro * A.cp * DZ);
      sdk = sdk1;
    }
    A.rthraten[ik] = A.rthraten[ik] + tten / A.pi3d[ik];
  }
  if (sun) gsw0 = (1.f - A.albedo[ij]) * sdk;
  A.gsw[ij] = gsw0;
}

void swrad_hip(const float *dt, float *rthraten, float *gsw, const float *xlat, const float *xlong,
               const float *albedo, const float *rho_phy, const float *t3d, const float *qv3d,
               const float *qc3d, const float *qr3d, const float *qi3d, const float *qs3d,
               const float *qg3d, const float *p3d, const float *pi3d, const float *dz8w,
               const float *gmt, const float *r, const float *cp, const float *g,
               const int *julday, const int *ghg_input, const float *xtime, const float *declin,
               const float *solcon, const int *f_qv, const int *f_qc, const int *f_qr,
               const int *f_qi, const int *f_qs, const int *f_qg, const float *pm2_5_dry,
               const float *pm2_5_water, const float *pm2_5_dry_ec, const float *radfrq,
               const int *icloud, const float *degrad, const int *warm_rain, const float *coszen,
               const float *julian, const float *obscur, const float *cxr, const wrf_dims *dp) {
  const wrf_dims d = *dp;
  if (d.ite < d.its || d.jte < d.jts) return;
  SWArgs A;
  A.rthraten = DEV(float, rthraten); A.gsw = DEV(float, gsw);
  A.albedo = DEV(const float, albedo); A.t3d = DEV(const float, t3d);
  A.qv3d = DEV(const float, qv3d); A.qc3d = DEV(const float, qc3d);
  A.qr3d = DEV(const float, qr3d); A.qi3d = DEV(const float, qi3d);
  A.qs3d = DEV(const float, qs3d); A.qg3d = DEV(const float, qg3d);
  A.p3d = DEV(const float, p3d); A.pi3d = DEV(const float, pi3d); A.dz8w = DEV(const float, dz8w);
  A.pm25d = DEV(const float, pm2_5_dry); A.pm25w = DEV(const float, pm2_5_water);
  A.coszen = DEV(const float, coszen); A.obscur = DEV(const float, obscur);
  A.r = *r; A.cp = *cp; A.solcon = *solcon; A.cssca = cxr[SWRAD_XR_CSSCA];
  A.icloud = *icloud; A.warm_rain = *warm_rain;
  // absent OPTIONAL logicals behave as .FALSE.
  A.f_qv = f_qv ? *f_qv : 0; A.f_qc = f_qc ? *f_qc : 0; A.f_qr = f_qr ? *f_qr : 0;
  A.f_qi = f_qi ? *f_qi : 0; A.f_qs = f_qs ? *f_qs : 0; A.f_qg = f_qg ? *f_qg : 0;
  hipLaunchKernelGGL(k_swrad, wrf_grid2d(d.its, d.ite, d.jts, d.jte), wrf_block2d(), 0,
                     wrf_gpu_stream(), A, d);
  WRF_KERNEL_POST();
}
