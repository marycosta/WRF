// physics_wsm6.hip -- WSM6 microphysics (phys/module_mp_wsm6.F wsm6_main ->
// phys/physics_mmm/mp_wsm6.F90 mp_wsm6_run + mp_wsm6_effectRad.F90), one thread per column.
//
// Faithful transcription of the Fortran, statement order and association preserved (build with
// -ffp-contract=off). The many (i,k) work arrays of mp_wsm6_run only couple points of the same
// column through the two semi-Lagrangian sedimentation routines (nislfv_rain_plm/_plm6); all the
// other loops are pointwise, so they are fused per level with scalars. Column arrays that must
// survive across loops live in scratch slot 44 with layout [array][level][column] (coalesced).
// Not ported (host fallback through gpu_if): the radar reflectivity diagnostic (refl10cm_wsm6),
// and the WRF_CHEM rainprod/evapprod path (wsm6 then never calls wsm6_main).
#include "wrf_gpu_protos.h"

namespace {

// module parameters of mp_wsm6.F90
constexpr float dtcldcr = 120.f, n0r = 8.e6f, avtr = 841.9f, bvtr = 0.8f, xncr = 3.e8f,
                bvts = .41f, dicon = 11.9f, dimax = 500.e-6f, pfrz1 = 100.f, pfrz2 = 0.66f,
                qcrmin = 1.e-9f, dens = 100.0f, qs0 = 6.e-4f, n0smax = 1.e11f, n0s = 2.e6f,
                alpha = .12f;

struct WC {  // saved module variables (set by mp_wsm6_init), see _WSM6_XR in dispatch_spec.py
  float qc0, qck1, g6pbr, pvtr, pacrr, precr1, precr2, roqimax, pvts, precs1, precs2, pidn0r,
      pidn0s, pidnc, pacrc, n0g, bvtg, pvtg, pacrg, precg1, precg2, pidn0g, xlv1, pi, rslopermax,
      rslopesmax, rslopegmax, rsloperbmax, rslopesbmax, rslopegbmax, rsloper2max, rslopes2max,
      rslopeg2max, rsloper3max, rslopes3max, rslopeg3max;
};

// column scratch arrays
enum {
  A_T, A_XL, A_CPM, A_QS1, A_QS2, A_RH1, A_RH2, A_WORKR, A_WORKA, A_DQ1, A_DQ2, A_DQ3, A_WORK1C,
  A_DQI, A_RSR, A_RS3R,
  // nislfv work
  A_WW, A_WD, A_WA, A_WAS, A_QN, A_QR, A_QR2, A_WI, A_ZI, A_ZA, A_DZA, A_QA, A_QA2, A_QMI, A_QPI,
  A_N
};

struct Wsm6Args {
  float *th, *q, *qc, *qr, *qi, *qs, *qg, *rain, *rainncv, *snow, *snowncv, *graupel,
      *graupelncv, *sr, *re_cloud, *re_ice, *re_snow, *S;
  const float *den, *pii, *p, *delz;
  float delt, cpd, cpv, rv, t0c, ep2, qmin, xls, xlv0, xlf0, den0, denr, cliq, cice, psat;
  float re_qc_bg, re_qi_bg, re_qs_bg, re_qc_max, re_qi_max, re_qs_max;
  int do_microp_re, ncol, km;
  WC c;
};

// 1-based column array view: a(kk), kk = 1..km+1
struct Col {
  float *p;
  int s;
  __device__ float &operator()(int kk) const { return p[(long)(kk - 1) * s]; }
};

// slope_rain / slope_snow / slope_graup for one point (mp_wsm6.F90)
struct Slope {
  float rs, rsb, rs2, rs3, vt;
};
__device__ inline Slope slope_r(const WC &c, float q, float den, float denfac) {
  Slope o;
  if (q <= qcrmin) {
    o.rs = c.rslopermax; o.rsb = c.rsloperbmax; o.rs2 = c.rsloper2max; o.rs3 = c.rsloper3max;
  } else {
    o.rs = 1.f / sqrtf(sqrtf(c.pidn0r / (q * den)));
    o.rsb = wrfm::powf(o.rs, bvtr);
    o.rs2 = o.rs * o.rs;
    o.rs3 = o.rs2 * o.rs;
  }
  o.vt = c.pvtr * o.rsb * denfac;
  if (q <= 0.0f) o.vt = 0.0f;
  return o;
}
__device__ inline Slope slope_s(const WC &c, float q, float den, float denfac, float t) {
  Slope o;
  const float supcol = 273.15f - t;  // slope_* use a local t0c = 273.15
  const float n0sfac = fmaxf(fminf(wrfm::expf(alpha * supcol), n0smax / n0s), 1.f);
  if (q <= qcrmin) {
    o.rs = c.rslopesmax; o.rsb = c.rslopesbmax; o.rs2 = c.rslopes2max; o.rs3 = c.rslopes3max;
  } else {
    o.rs = 1.f / sqrtf(sqrtf(c.pidn0s * n0sfac / (q * den)));
    o.rsb = wrfm::powf(o.rs, bvts);
    o.rs2 = o.rs * o.rs;
    o.rs3 = o.rs2 * o.rs;
  }
  o.vt = c.pvts * o.rsb * denfac;
  if (q <= 0.0f) o.vt = 0.0f;
  return o;
}
__device__ inline Slope slope_g(const WC &c, float q, float den, float denfac) {
  Slope o;
  if (q <= qcrmin) {
    o.rs = c.rslopegmax; o.rsb = c.rslopegbmax; o.rs2 = c.rslopeg2max; o.rs3 = c.rslopeg3max;
  } else {
    o.rs = 1.f / sqrtf(sqrtf(c.pidn0g / (q * den)));
    o.rsb = wrfm::powf(o.rs, c.bvtg);
    o.rs2 = o.rs * o.rs;
    o.rs3 = o.rs2 * o.rs;
  }
  o.vt = c.pvtg * o.rsb * denfac;
  if (q <= 0.0f) o.vt = 0.0f;
  return o;
}

// Column accessors for the 3D inputs: level kk (1-based) <-> Fortran k = kts+kk-1
struct Column {
  const Idx3 &x3;
  int i, j, kts;
  __device__ long operator()(int kk) const { return x3(i, kts + kk - 1, j); }
};

// nislfv_rain_plm (nsp=1) and nislfv_rain_plm6 (nsp=2) for one column.
// kind: 0 rain (iter=1), 1 ice (iter=0), 2 snow+graupel (iter=1).
// wwl: terminal velocity (input only), rql/rql2: den*q (in/out), precip1/2: out.
__device__ void nislfv(const Wsm6Args &A, const Col *C, const Column &X, int kind, Col wwl,
                       Col rql, Col rql2, float dt, float &precip1, float &precip2) {
  const int km = A.km;
  const WC &c = A.c;
  const int nsp = (kind == 2) ? 2 : 1;
  const int iter = (kind == 1) ? 0 : 1;
  const Col &ww = C[A_WW], &wd = C[A_WD], &wa = C[A_WA], &was = C[A_WAS], &qn = C[A_QN],
            &qr = C[A_QR], &qr2 = C[A_QR2], &wi = C[A_WI], &zi = C[A_ZI], &za = C[A_ZA],
            &dza = C[A_DZA], &qa = C[A_QA], &qa2 = C[A_QA2], &qmi = C[A_QMI], &qpi = C[A_QPI];
  const Col &tk = C[A_T];
  auto dz = [&](int kk) { return A.delz[X(kk)]; };
  auto den = [&](int kk) { return A.den[X(kk)]; };
  auto denfac = [&](int kk) { return sqrtf((1.f / A.den[X(kk)]) * A.den0); };
  precip1 = 0.0f;
  precip2 = 0.0f;
  float allold = 0.0f;
  for (int kk = 1; kk <= km; ++kk) {
    allold = allold + rql(kk);
    if (nsp == 2) allold = allold + rql2(kk);
  }
  if (allold <= 0.0f) return;
  zi(1) = 0.0f;
  for (int kk = 1; kk <= km; ++kk) zi(kk + 1) = zi(kk) + dz(kk);
  for (int kk = 1; kk <= km; ++kk) {
    ww(kk) = wwl(kk);
    wd(kk) = ww(kk);
  }
  int n = 1;
  for (;;) {
    wi(1) = ww(1);
    wi(km + 1) = ww(km);
    for (int kk = 2; kk <= km; ++kk)
      wi(kk) = (ww(kk) * dz(kk - 1) + ww(kk - 1) * dz(kk)) / (dz(kk - 1) + dz(kk));
    const float fa1 = 9.f / 16.f, fa2 = 1.f / 16.f;
    wi(1) = ww(1);
    wi(2) = 0.5f * (ww(2) + ww(1));
    for (int kk = 3; kk <= km - 1; ++kk)
      wi(kk) = fa1 * (ww(kk) + ww(kk - 1)) - fa2 * (ww(kk + 1) + ww(kk - 2));
    wi(km) = 0.5f * (ww(km) + ww(km - 1));
    wi(km + 1) = ww(km);
    for (int kk = 2; kk <= km; ++kk)
      if (ww(kk) == 0.0f) wi(kk) = ww(kk - 1);
    const float con1 = 0.05f;
    for (int kk = km; kk >= 1; --kk) {
      const float decfl = (wi(kk + 1) - wi(kk)) * dt / dz(kk);
      if (decfl > con1) wi(kk) = wi(kk + 1) - con1 * dz(kk) / dt;
    }
    for (int kk = 1; kk <= km + 1; ++kk) za(kk) = zi(kk) - wi(kk) * dt;
    for (int kk = 1; kk <= km; ++kk) dza(kk) = za(kk + 1) - za(kk);
    dza(km + 1) = zi(km + 1) - za(km + 1);
    for (int kk = 1; kk <= km; ++kk) {
      qa(kk) = rql(kk) * dz(kk) / dza(kk);
      if (nsp == 2) qa2(kk) = rql2(kk) * dz(kk) / dza(kk);
      qr(kk) = qa(kk) / den(kk);
      if (nsp == 2) qr2(kk) = qa2(kk) / den(kk);
    }
    qa(km + 1) = 0.0f;
    if (nsp == 2) qa2(km + 1) = 0.0f;
    if (n <= iter) {
      for (int kk = 1; kk <= km; ++kk) {
        if (kind == 0) {
          wa(kk) = slope_r(c, qr(kk), den(kk), denfac(kk)).vt;
        } else {
          float w1 = slope_s(c, qr(kk), den(kk), denfac(kk), tk(kk)).vt;
          const float w2 = slope_g(c, qr2(kk), den(kk), denfac(kk)).vt;
          const float tmp = fmaxf((qr(kk) + qr2(kk)), 1.E-15f);
          if (tmp > 1.e-15f)
            w1 = (w1 * qr(kk) + w2 * qr2(kk)) / tmp;
          else
            w1 = 0.f;
          wa(kk) = w1;
        }
      }
      if (n >= 2)
        for (int kk = 1; kk <= km; ++kk) wa(kk) = 0.5f * (wa(kk) + was(kk));
      for (int kk = 1; kk <= km; ++kk) ww(kk) = 0.5f * (wd(kk) + wa(kk));
      for (int kk = 1; kk <= km; ++kk) was(kk) = wa(kk);
      n = n + 1;
      continue;
    }
    break;
  }
  for (int ist = 1; ist <= nsp; ++ist) {
    if (ist == 2)
      for (int kk = 1; kk <= km + 1; ++kk) qa(kk) = qa2(kk);
    float precip = 0.f;
    for (int kk = 2; kk <= km; ++kk) {
      const float dip = (qa(kk + 1) - qa(kk)) / (dza(kk + 1) + dza(kk));
      const float dim = (qa(kk) - qa(kk - 1)) / (dza(kk - 1) + dza(kk));
      if (dip * dim <= 0.0f) {
        qmi(kk) = qa(kk);
        qpi(kk) = qa(kk);
      } else {
        qpi(kk) = qa(kk) + 0.5f * (dip + dim) * dza(kk);
        qmi(kk) = 2.0f * qa(kk) - qpi(kk);
        if (qpi(kk) < 0.0f || qmi(kk) < 0.0f) {
          qpi(kk) = qa(kk);
          qmi(kk) = qa(kk);
        }
      }
    }
    qpi(1) = qa(1);
    qmi(1) = qa(1);
    qmi(km + 1) = qa(km + 1);
    qpi(km + 1) = qa(km + 1);
    for (int kk = 1; kk <= km; ++kk) qn(kk) = 0.0f;
    int kb = 1, kt = 1;
    for (int kk = 1; kk <= km; ++kk) {
      kb = max(kb - 1, 1);
      kt = max(kt - 1, 1);
      if (zi(kk) >= za(km + 1)) break;
      for (int m = kb; m <= km; ++m)
        if (zi(kk) <= za(m + 1)) {
          kb = m;
          break;
        }
      for (int m = kt; m <= km; ++m)
        if (zi(kk + 1) <= za(m)) {
          kt = m;
          break;
        }
      kt = kt - 1;
      if (kt == kb) {
        const float tl = (zi(kk) - za(kb)) / dza(kb);
        const float th_ = (zi(kk + 1) - za(kb)) / dza(kb);
        const float tl2 = tl * tl, th2 = th_ * th_;
        const float qqd = 0.5f * (qpi(kb) - qmi(kb));
        const float qqh = qqd * th2 + qmi(kb) * th_;
        const float qql = qqd * tl2 + qmi(kb) * tl;
        qn(kk) = (qqh - qql) / (th_ - tl);
      } else if (kt > kb) {
        const float tl = (zi(kk) - za(kb)) / dza(kb);
        const float tl2 = tl * tl;
        float qqd = 0.5f * (qpi(kb) - qmi(kb));
        const float qql = qqd * tl2 + qmi(kb) * tl;
        const float dql = qa(kb) - qql;
        float zsum = (1.f - tl) * dza(kb);
        float qsum = dql * dza(kb);
        if (kt - kb > 1)
          for (int m = kb + 1; m <= kt - 1; ++m) {
            zsum = zsum + dza(m);
            qsum = qsum + qa(m) * dza(m);
          }
        const float th_ = (zi(kk + 1) - za(kt)) / dza(kt);
        const float th2 = th_ * th_;
        qqd = 0.5f * (qpi(kt) - qmi(kt));
        const float dqh = qqd * th2 + qmi(kt) * th_;
        zsum = zsum + th_ * dza(kt);
        qsum = qsum + dqh * dza(kt);
        qn(kk) = qsum / zsum;
      }
    }
    for (int kk = 1; kk <= km; ++kk) {
      if (za(kk) < 0.0f && za(kk + 1) < 0.0f) {
        precip = precip + qa(kk) * dza(kk);
        continue;
      } else if (za(kk) < 0.0f && za(kk + 1) >= 0.0f) {
        precip = precip + qa(kk) * (0.0f - za(kk));
        break;
      }
      break;
    }
    const Col &out = (ist == 1) ? rql : rql2;
    for (int kk = 1; kk <= km; ++kk) out(kk) = qn(kk);
    if (ist == 1)
      precip1 = precip;
    else
      precip2 = precip;
  }
}

__global__ void k_wsm6(Wsm6Args A, wrf_dims d) {
  const int i = d.its + blockIdx.x * blockDim.x + threadIdx.x;
  const int j = d.jts + blockIdx.y * blockDim.y + threadIdx.y;
  if (i > d.ite || j > d.jte) return;
  const WC &c = A.c;
  Idx3 x3(d);
  const long ij = Idx2(d)(i, j);
  const int col = (i - d.its) + (j - d.jts) * (d.ite - d.its + 1);
  const int km = A.km;
  Col C[A_N];
  for (int a = 0; a < A_N; ++a) C[a] = Col{A.S + ((long)a * (km + 1)) * A.ncol + col, A.ncol};
  const Column X{x3, i, j, d.kts};
  const Col &T = C[A_T], &XL = C[A_XL], &CPM = C[A_CPM], &QS1 = C[A_QS1], &QS2 = C[A_QS2],
            &RH1 = C[A_RH1], &RH2 = C[A_RH2], &WORKR = C[A_WORKR], &WORKA = C[A_WORKA],
            &DQ1 = C[A_DQ1], &DQ2 = C[A_DQ2], &DQ3 = C[A_DQ3], &WORK1C = C[A_WORK1C],
            &DQI = C[A_DQI], &RSR = C[A_RSR], &RS3R = C[A_RS3R];
  const float qmin = A.qmin, t0c = A.t0c, rv = A.rv, pi = c.pi, xls = A.xls, den0 = A.den0;
  const float cpd = A.cpd, cpv = A.cpv, xlv0 = A.xlv0, denr = A.denr, cliq = A.cliq;

  // statement functions of mp_wsm6_run
  auto diffus = [&](float x, float y) { return 8.794e-5f * wrfm::expf(wrfm::logf(x) * (1.81f)) / y; };
  auto viscos = [&](float x, float y) { return 1.496e-6f * (x * sqrtf(x)) / (x + 120.f) / y; };
  auto xka = [&](float x, float y) { return 1.414e3f * viscos(x, y) * y; };
  auto diffac = [&](float a, float b, float cc, float dd, float e) {
    return dd * a * a / (xka(cc, dd) * rv * cc * cc) + 1.f / (e * diffus(cc, b));
  };
  auto venfac = [&](float a, float b, float cc) {
    return wrfm::expf(wrfm::logf((viscos(b, cc) / diffus(b, a))) * ((.3333333f))) /
           sqrtf(viscos(b, cc)) * sqrtf(sqrtf(den0 / cc));
  };
  auto conden = [&](float a, float b, float cc, float dd, float e) {
    return (fmaxf(b, qmin) - cc) / (1.f + dd * dd / (rv * e) * cc / (a * a));
  };
  auto denfac_of = [&](float den) { return sqrtf((1.f / den) * den0); };

  // ---- wsm6 wrapper copy-in (t = th*pii) and mp_wsm6_run setup ----
  for (int kk = 1; kk <= km; ++kk) {
    const long ik = X(kk);
    T(kk) = A.th[ik] * A.pii[ik];
  }
  for (int kk = 1; kk <= km; ++kk) {
    const long ik = X(kk);
    A.qc[ik] = fmaxf(A.qc[ik], 0.0f);
    A.qr[ik] = fmaxf(A.qr[ik], 0.0f);
    A.qi[ik] = fmaxf(A.qi[ik], 0.0f);
    A.qs[ik] = fmaxf(A.qs[ik], 0.0f);
    A.qg[ik] = fmaxf(A.qg[ik], 0.0f);
  }
  for (int kk = 1; kk <= km; ++kk) {
    const float qq = A.q[X(kk)];
    CPM(kk) = cpd * (1.f - fmaxf(qq, qmin)) + fmaxf(qq, qmin) * cpv;
    XL(kk) = xlv0 - c.xlv1 * (T(kk) - t0c);
  }
  const bool has_snow = A.snow && A.snowncv, has_graupel = A.graupel && A.graupelncv;
  float rain = A.rain[ij], rainncv = 0.f, sr = 0.f;
  float snow = has_snow ? A.snow[ij] : 0.f, snowncv = 0.f;
  float graupel = has_graupel ? A.graupel[ij] : 0.f, graupelncv = 0.f;
  float tstepsnow = 0.f, tstepgraup = 0.f;
  const float delt = A.delt;
  const int loops = max((int)lroundf(delt / dtcldcr), 1);
  float dtcld = delt / (float)loops;
  if (delt <= dtcldcr) dtcld = delt;
  // fpvs constants
  const float hsub = xls, hvap = xlv0, cvap = cpv, ttp = t0c + 0.01f;
  const float dldt = cvap - cliq, xa = -dldt / rv, xb = xa + hvap / (rv * ttp);
  const float dldti = cvap - A.cice, xai = -dldti / rv, xbi = xai + hsub / (rv * ttp);
  const float psat = A.psat, ep2 = A.ep2;
  const float dz1 = A.delz[X(1)];

  for (int loop = 1; loop <= loops; ++loop) {
    // saturation (at the beginning of the minor step)
    for (int kk = 1; kk <= km; ++kk) {
      const long ik = X(kk);
      const float t = T(kk), p = A.p[ik], qq = A.q[ik];
      float tr = ttp / t;
      float q1 = psat * wrfm::expf(wrfm::logf(tr) * (xa)) * wrfm::expf(xb * (1.f - tr));
      q1 = fminf(q1, 0.99f * p);
      q1 = ep2 * q1 / (p - q1);
      q1 = fmaxf(q1, qmin);
      QS1(kk) = q1;
      RH1(kk) = fmaxf(qq / q1, qmin);
      tr = ttp / t;
      float q2;
      if (t < ttp)
        q2 = psat * wrfm::expf(wrfm::logf(tr) * (xai)) * wrfm::expf(xbi * (1.f - tr));
      else
        q2 = psat * wrfm::expf(wrfm::logf(tr) * (xa)) * wrfm::expf(xb * (1.f - tr));
      q2 = fminf(q2, 0.99f * p);
      q2 = ep2 * q2 / (p - q2);
      q2 = fmaxf(q2, qmin);
      QS2(kk) = q2;
      RH2(kk) = fmaxf(qq / q2, qmin);
    }
    // fall speeds and sedimentation of rain, snow+graupel
    for (int kk = km; kk >= 1; --kk) {
      const long ik = X(kk);
      const float den = A.den[ik], df = denfac_of(den), t = T(kk);
      const float qr = A.qr[ik], qs = A.qs[ik], qg = A.qg[ik];
      const float v1 = slope_r(c, qr, den, df).vt, v2 = slope_s(c, qs, den, df, t).vt,
                  v3 = slope_g(c, qg, den, df).vt;
      WORKR(kk) = v1;
      const float qsum = fmaxf((qs + qg), 1.E-15f);
      if (qsum > 1.e-15f)
        WORKA(kk) = (v2 * qs + v3 * qg) / qsum;
      else
        WORKA(kk) = 0.f;
      DQ1(kk) = den * qr;
      DQ2(kk) = den * qs;
      DQ3(kk) = den * qg;
      if (qr <= 0.0f) WORKR(kk) = 0.0f;
    }
    float delqrs1, delqrs2, delqrs3, dummy;
    nislfv(A, C, X, 0, WORKR, DQ1, DQ1, dtcld, delqrs1, dummy);
    nislfv(A, C, X, 2, WORKA, DQ2, DQ3, dtcld, delqrs2, delqrs3);
    for (int kk = 1; kk <= km; ++kk) {
      const long ik = X(kk);
      const float den = A.den[ik];
      A.qr[ik] = fmaxf(DQ1(kk) / den, 0.f);
      A.qs[ik] = fmaxf(DQ2(kk) / den, 0.f);
      A.qg[ik] = fmaxf(DQ3(kk) / den, 0.f);
    }
    const float fall1 = delqrs1 / dz1 / dtcld, fall2 = delqrs2 / dz1 / dtcld,
                fall3 = delqrs3 / dz1 / dtcld;
    // melting of snow and graupel (slopes from the post-sedimentation state)
    for (int kk = km; kk >= 1; --kk) {
      const long ik = X(kk);
      const float den = A.den[ik], df = denfac_of(den), p = A.p[ik];
      float t = T(kk), qr = A.qr[ik], qs = A.qs[ik], qg = A.qg[ik];
      const Slope sr_ = slope_r(c, qr, den, df), ss = slope_s(c, qs, den, df, t),
                  sg = slope_g(c, qg, den, df);
      RSR(kk) = sr_.rs;
      RS3R(kk) = sr_.rs3;
      const float supcol = t0c - t;
      const float n0sfac = fmaxf(fminf(wrfm::expf(alpha * supcol), n0smax / n0s), 1.f);
      if (t > t0c) {
        const float xlf = A.xlf0;
        const float work2 = venfac(p, t, den);
        if (qs > 0.f) {
          const float coeres = ss.rs2 * sqrtf(ss.rs * ss.rsb);
          float psmlt = xka(t, den) / xlf * (t0c - t) * pi / 2.f * n0sfac *
                        (c.precs1 * ss.rs2 + c.precs2 * work2 * coeres) / den;
          psmlt = fminf(fmaxf(psmlt * dtcld / 1.f, -qs / 1.f), 0.f);  // mstep = 1
          qs = qs + psmlt;
          qr = qr - psmlt;
          t = t + xlf / CPM(kk) * psmlt;
        }
        if (qg > 0.f) {
          const float coeres = sg.rs2 * sqrtf(sg.rs * sg.rsb);
          float pgmlt = xka(t, den) / xlf * (t0c - t) *
                        (c.precg1 * sg.rs2 + c.precg2 * work2 * coeres) / den;
          pgmlt = fminf(fmaxf(pgmlt * dtcld / 1.f, -qg / 1.f), 0.f);
          qg = qg + pgmlt;
          qr = qr - pgmlt;
          t = t + xlf / CPM(kk) * pgmlt;
        }
      }
      T(kk) = t;
      A.qr[ik] = qr;
      A.qs[ik] = qs;
      A.qg[ik] = qg;
    }
    // fallout of cloud ice
    for (int kk = km; kk >= 1; --kk) {
      const long ik = X(kk);
      const float den = A.den[ik], qi = A.qi[ik];
      if (qi <= 0.f) {
        WORK1C(kk) = 0.f;
      } else {
        float temp = (den * fmaxf(qi, qmin));  // xni at the start of the minor step
        temp = sqrtf(sqrtf(temp * temp * temp));
        const float xni = fminf(fmaxf(5.38e7f * temp, 1.e3f), 1.e6f);
        const float xmi = den * qi / xni;
        const float diameter = fmaxf(fminf(dicon * sqrtf(xmi), dimax), 1.e-25f);
        WORK1C(kk) = 1.49e4f * wrfm::expf(wrfm::logf(diameter) * (1.31f));
      }
      DQI(kk) = den * qi;
    }
    float delqi;
    nislfv(A, C, X, 1, WORK1C, DQI, DQI, dtcld, delqi, dummy);
    for (int kk = 1; kk <= km; ++kk) {
      const long ik = X(kk);
      A.qi[ik] = fmaxf(DQI(kk) / A.den[ik], 0.f);
    }
    const float fallc = delqi / dz1 / dtcld;
    // surface precipitation
    {
      const float fallsum = fall1 + fall2 + fall3 + fallc;
      const float fallsum_qsi = fall2 + fallc;
      const float fallsum_qg = fall3;
      if (fallsum > 0.f) {
        rainncv = fallsum * dz1 / denr * dtcld * 1000.f + rainncv;
        rain = fallsum * dz1 / denr * dtcld * 1000.f + rain;
      }
      if (fallsum_qsi > 0.f) {
        tstepsnow = fallsum_qsi * dz1 / denr * dtcld * 1000.f + tstepsnow;
        snowncv = fallsum_qsi * dz1 / denr * dtcld * 1000.f + snowncv;
        snow = fallsum_qsi * dz1 / denr * dtcld * 1000.f + snow;
      }
      if (fallsum_qg > 0.f) {
        tstepgraup = fallsum_qg * dz1 / denr * dtcld * 1000.f + tstepgraup;
        graupelncv = fallsum_qg * dz1 / denr * dtcld * 1000.f + graupelncv;
        graupel = fallsum_qg * dz1 / denr * dtcld * 1000.f + graupel;
      }
      // mp_wsm6_run always receives snowncv (the wrapper's local copy)
      if (fallsum > 0.f) sr = (snowncv + graupelncv) / (rainncv + 1.e-12f);
    }
    // instantaneous melting of ice, homogeneous/heterogeneous freezing, rain freezing
    for (int kk = 1; kk <= km; ++kk) {
      const long ik = X(kk);
      const float den = A.den[ik], cpm = CPM(kk);
      float t = T(kk), qc = A.qc[ik], qi = A.qi[ik], qr = A.qr[ik], qg = A.qg[ik];
      const float supcol = t0c - t;
      float xlf = xls - XL(kk);
      if (supcol < 0.f) xlf = A.xlf0;
      if (supcol < 0.f && qi > 0.f) {
        qc = qc + qi;
        t = t - xlf / cpm * qi;
        qi = 0.f;
      }
      if (supcol > 40.f && qc > 0.f) {
        qi = qi + qc;
        t = t + xlf / cpm * qc;
        qc = 0.f;
      }
      if (supcol > 0.f && qc > qmin) {
        const float supcolt = fminf(supcol, 50.f);
        const float pfrzdtc =
            fminf(pfrz1 * (wrfm::expf(pfrz2 * supcolt) - 1.f) * den / denr / xncr * qc * qc * dtcld, qc);
        qi = qi + pfrzdtc;
        t = t + xlf / cpm * pfrzdtc;
        qc = qc - pfrzdtc;
      }
      if (supcol > 0.f && qr > 0.f) {
        float temp = RS3R(kk);
        temp = temp * temp * RSR(kk);
        const float supcolt = fminf(supcol, 50.f);
        const float pfrzdtr = fminf(20.f * (pi * pi) * pfrz1 * n0r * denr / den *
                                        (wrfm::expf(pfrz2 * supcolt) - 1.f) * temp * dtcld,
                                    qr);
        qg = qg + pfrzdtr;
        t = t + xlf / cpm * pfrzdtr;
        qr = qr - pfrzdtr;
      }
      T(kk) = t;
      A.qc[ik] = qc;
      A.qi[ik] = qi;
      A.qr[ik] = qr;
      A.qg[ik] = qg;
    }
    // warm and cold processes, mass conservation, update, condensation, padding (pointwise)
    for (int kk = 1; kk <= km; ++kk) {
      const long ik = X(kk);
      const float den = A.den[ik], p = A.p[ik], df = denfac_of(den), xl = XL(kk), cpm = CPM(kk);
      const float qsat1 = QS1(kk), qsat2 = QS2(kk), rh1 = RH1(kk), rh2 = RH2(kk);
      float t = T(kk), q = A.q[ik], qc = A.qc[ik], qi = A.qi[ik], qr = A.qr[ik], qs = A.qs[ik],
            qg = A.qg[ik];
      const Slope R = slope_r(c, qr, den, df), Sn = slope_s(c, qs, den, df, t),
                  G = slope_g(c, qg, den, df);
      const float work1_1 = diffac(xl, p, t, den, qsat1);
      const float work1_2 = diffac(xls, p, t, den, qsat2);
      const float work2 = venfac(p, t, den);
      float prevp = 0.f, psdep = 0.f, pgdep = 0.f, praut = 0.f, psaut = 0.f, pgaut = 0.f,
            pracw = 0.f, praci = 0.f, piacr = 0.f, psaci = 0.f, psacw = 0.f, pracs = 0.f,
            psacr = 0.f, pgacw = 0.f, paacw = 0.f, pgaci = 0.f, pgacr = 0.f, pgacs = 0.f,
            pigen = 0.f, pidep = 0.f, pseml = 0.f, pgeml = 0.f, psevp = 0.f, pgevp = 0.f;
      // warm rain
      {
        const float supsat = fmaxf(q, qmin) - qsat1;
        const float satdt = supsat / dtcld;
        if (qc > c.qc0) {
          praut = c.qck1 * wrfm::powf(qc, (7.f / 3.f));
          praut = fminf(praut, qc / dtcld);
        }
        if (qr > qcrmin && qc > qmin)
          pracw = fminf(c.pacrr * R.rs3 * R.rsb * qc * df, qc / dtcld);
        if (qr > 0.f) {
          const float coeres = R.rs2 * sqrtf(R.rs * R.rsb);
          prevp = (rh1 - 1.f) * (c.precr1 * R.rs2 + c.precr2 * work2 * coeres) / work1_1;
          if (prevp < 0.f) {
            prevp = fmaxf(prevp, -qr / dtcld);
            prevp = fmaxf(prevp, satdt / 2.f);
          } else {
            prevp = fminf(prevp, satdt / 2.f);
          }
        }
      }
      // cold rain
      const float supcol = t0c - t;
      {
        const float n0sfac = fmaxf(fminf(wrfm::expf(alpha * supcol), n0smax / n0s), 1.f);
        const float supsat = fmaxf(q, qmin) - qsat2;
        const float satdt = supsat / dtcld;
        int ifsat = 0;
        float temp = (den * fmaxf(qi, qmin));
        temp = sqrtf(sqrtf(temp * temp * temp));
        const float xni = fminf(fmaxf(5.38e7f * temp, 1.e3f), 1.e6f);
        const float eacrs = wrfm::expf(0.07f * (-supcol));
        const float xmi = den * qi / xni;
        const float diameter = fminf(dicon * sqrtf(xmi), dimax);
        const float vt2i = 1.49e4f * wrfm::powf(diameter, 1.31f);
        const float vt2r = c.pvtr * R.rsb * df;
        const float vt2s = c.pvts * Sn.rsb * df;
        const float vt2g = c.pvtg * G.rsb * df;
        const float qsum = fmaxf((qs + qg), 1.E-15f);
        float vt2ave;
        if (qsum > 1.e-15f)
          vt2ave = (vt2s * qs + vt2g * qg) / (qsum);
        else
          vt2ave = 0.f;
        float m, acrfac;
        if (supcol > 0.f && qi > qmin) {
          if (qr > qcrmin) {
            acrfac = 2.f * R.rs3 + 2.f * diameter * R.rs2 + diameter * diameter * R.rs;
            praci = pi * qi * n0r * fabsf(vt2r - vt2i) * acrfac / 4.f;
            m = fminf(fmaxf(0.0f, qr / qi), 1.f);
            praci = praci * (m * m);
            praci = fminf(praci, qi / dtcld);
            piacr = (pi * pi) * avtr * n0r * denr * xni * df * c.g6pbr * R.rs3 * R.rs3 * R.rsb / 24.f / den;
            m = fminf(fmaxf(0.0f, qi / qr), 1.f);
            piacr = piacr * (m * m);
            piacr = fminf(piacr, qr / dtcld);
          }
          if (qs > qcrmin) {
            acrfac = 2.f * Sn.rs3 + 2.f * diameter * Sn.rs2 + diameter * diameter * Sn.rs;
            psaci = pi * qi * eacrs * n0s * n0sfac * fabsf(vt2ave - vt2i) * acrfac / 4.f;
            psaci = fminf(psaci, qi / dtcld);
          }
          if (qg > qcrmin) {
            const float egi = wrfm::expf(0.07f * (-supcol));
            acrfac = 2.f * G.rs3 + 2.f * diameter * G.rs2 + diameter * diameter * G.rs;
            pgaci = pi * egi * qi * c.n0g * fabsf(vt2ave - vt2i) * acrfac / 4.f;
            pgaci = fminf(pgaci, qi / dtcld);
          }
        }
        if (qs > qcrmin && qc > qmin) {
          m = fminf(fmaxf(0.0f, qs / qc), 1.f);
          psacw = fminf(c.pacrc * n0sfac * Sn.rs3 * Sn.rsb * (m * m) * qc * df, qc / dtcld);
        }
        if (qg > qcrmin && qc > qmin) {
          m = fminf(fmaxf(0.0f, qg / qc), 1.f);
          pgacw = fminf(c.pacrg * G.rs3 * G.rsb * (m * m) * qc * df, qc / dtcld);
        }
        if (qsum > 1.e-15f) paacw = (qs * psacw + qg * pgacw) / (qsum);
        if (qs > qcrmin && qr > qcrmin) {
          if (supcol > 0.f) {
            acrfac = 5.f * Sn.rs3 * Sn.rs3 * R.rs + 2.f * Sn.rs3 * Sn.rs2 * R.rs2 +
                     .5f * Sn.rs2 * Sn.rs2 * R.rs3;
            pracs = (pi * pi) * n0r * n0s * n0sfac * fabsf(vt2r - vt2ave) * (dens / den) * acrfac;
            m = fminf(fmaxf(0.0f, qr / qs), 1.f);
            pracs = pracs * (m * m);
            pracs = fminf(pracs, qs / dtcld);
          }
          acrfac = 5.f * R.rs3 * R.rs3 * Sn.rs + 2.f * R.rs3 * R.rs2 * Sn.rs2 +
                   .5f * R.rs2 * R.rs2 * Sn.rs3;
          psacr = (pi * pi) * n0r * n0s * n0sfac * fabsf(vt2ave - vt2r) * (denr / den) * acrfac;
          m = fminf(fmaxf(0.0f, qs / qr), 1.f);
          psacr = psacr * (m * m);
          psacr = fminf(psacr, qr / dtcld);
        }
        if (qg > qcrmin && qr > qcrmin) {
          acrfac = 5.f * R.rs3 * R.rs3 * G.rs + 2.f * R.rs3 * R.rs2 * G.rs2 +
                   .5f * R.rs2 * R.rs2 * G.rs3;
          pgacr = (pi * pi) * n0r * c.n0g * fabsf(vt2ave - vt2r) * (denr / den) * acrfac;
          m = fminf(fmaxf(0.0f, qg / qr), 1.f);
          pgacr = pgacr * (m * m);
          pgacr = fminf(pgacr, qr / dtcld);
        }
        if (qg > qcrmin && qs > qcrmin) pgacs = 0.f;
        if (supcol <= 0.f) {
          const float xlf = A.xlf0;
          if (qs > 0.f) pseml = fminf(fmaxf(cliq * supcol * (paacw + psacr) / xlf, -qs / dtcld), 0.f);
          if (qg > 0.f) pgeml = fminf(fmaxf(cliq * supcol * (paacw + pgacr) / xlf, -qg / dtcld), 0.f);
        }
        if (supcol > 0.f) {
          float supice;
          if (qi > 0.f && ifsat != 1) {
            pidep = 4.f * diameter * xni * (rh2 - 1.f) / work1_2;
            supice = satdt - prevp;
            if (pidep < 0.f) {
              pidep = fmaxf(fmaxf(pidep, satdt / 2.f), supice);
              pidep = fmaxf(pidep, -qi / dtcld);
            } else {
              pidep = fminf(fminf(pidep, satdt / 2.f), supice);
            }
            if (fabsf(prevp + pidep) >= fabsf(satdt)) ifsat = 1;
          }
          if (qs > 0.f && ifsat != 1) {
            const float coeres = Sn.rs2 * sqrtf(Sn.rs * Sn.rsb);
            psdep = (rh2 - 1.f) * n0sfac * (c.precs1 * Sn.rs2 + c.precs2 * work2 * coeres) / work1_2;
            supice = satdt - prevp - pidep;
            if (psdep < 0.f) {
              psdep = fmaxf(psdep, -qs / dtcld);
              psdep = fmaxf(fmaxf(psdep, satdt / 2.f), supice);
            } else {
              psdep = fminf(fminf(psdep, satdt / 2.f), supice);
            }
            if (fabsf(prevp + pidep + psdep) >= fabsf(satdt)) ifsat = 1;
          }
          if (qg > 0.f && ifsat != 1) {
            const float coeres = G.rs2 * sqrtf(G.rs * G.rsb);
            pgdep = (rh2 - 1.f) * (c.precg1 * G.rs2 + c.precg2 * work2 * coeres) / work1_2;
            supice = satdt - prevp - pidep - psdep;
            if (pgdep < 0.f) {
              pgdep = fmaxf(pgdep, -qg / dtcld);
              pgdep = fmaxf(fmaxf(pgdep, satdt / 2.f), supice);
            } else {
              pgdep = fminf(fminf(pgdep, satdt / 2.f), supice);
            }
            if (fabsf(prevp + pidep + psdep + pgdep) >= fabsf(satdt)) ifsat = 1;
          }
          if (supsat > 0.f && ifsat != 1) {
            supice = satdt - prevp - pidep - psdep - pgdep;
            const float xni0 = 1.e3f * wrfm::expf(0.1f * supcol);
            const float roqi0 = 4.92e-11f * wrfm::powf(xni0, 1.33f);
            pigen = fmaxf(0.f, (roqi0 / den - fmaxf(qi, 0.f)) / dtcld);
            pigen = fminf(fminf(pigen, satdt), supice);
          }
          if (qi > 0.f) {
            const float qimax = c.roqimax / den;
            psaut = fmaxf(0.f, (qi - qimax) / dtcld);
          }
          if (qs > 0.f) {
            const float alpha2 = 1.e-3f * wrfm::expf(0.09f * (-supcol));
            pgaut = fminf(fmaxf(0.f, alpha2 * (qs - qs0)), qs / dtcld);
          }
        }
        if (supcol < 0.f) {
          if (qs > 0.f && rh1 < 1.f) {
            const float coeres = Sn.rs2 * sqrtf(Sn.rs * Sn.rsb);
            psevp = (rh1 - 1.f) * n0sfac * (c.precs1 * Sn.rs2 + c.precs2 * work2 * coeres) / work1_1;
            psevp = fminf(fmaxf(psevp, -qs / dtcld), 0.f);
          }
          if (qg > 0.f && rh1 < 1.f) {
            const float coeres = G.rs2 * sqrtf(G.rs * G.rsb);
            pgevp = (rh1 - 1.f) * (c.precg1 * G.rs2 + c.precg2 * work2 * coeres) / work1_1;
            pgevp = fminf(fmaxf(pgevp, -qg / dtcld), 0.f);
          }
        }
      }
      // mass conservation and update
      {
        float delta2 = 0.f, delta3 = 0.f, value, source, factor;
        if (qr < 1.e-4f && qs < 1.e-4f) delta2 = 1.f;
        if (qr < 1.e-4f) delta3 = 1.f;
        if (t <= t0c) {
          value = fmaxf(qmin, qc);
          source = (praut + pracw + paacw + paacw) * dtcld;
          if (source > value) {
            factor = value / source;
            praut = praut * factor; pracw = pracw * factor; paacw = paacw * factor;
          }
          value = fmaxf(qmin, qi);
          source = (psaut - pigen - pidep + praci + psaci + pgaci) * dtcld;
          if (source > value) {
            factor = value / source;
            psaut = psaut * factor; pigen = pigen * factor; pidep = pidep * factor;
            praci = praci * factor; psaci = psaci * factor; pgaci = pgaci * factor;
          }
          value = fmaxf(qmin, qr);
          source = (-praut - prevp - pracw + piacr + psacr + pgacr) * dtcld;
          if (source > value) {
            factor = value / source;
            praut = praut * factor; prevp = prevp * factor; pracw = pracw * factor;
            piacr = piacr * factor; psacr = psacr * factor; pgacr = pgacr * factor;
          }
          value = fmaxf(qmin, qs);
          source = -(psdep + psaut - pgaut + paacw + piacr * delta3 + praci * delta3 -
                     pracs * (1.f - delta2) + psacr * delta2 + psaci - pgacs) * dtcld;
          if (source > value) {
            factor = value / source;
            psdep = psdep * factor; psaut = psaut * factor; pgaut = pgaut * factor;
            paacw = paacw * factor; piacr = piacr * factor; praci = praci * factor;
            psaci = psaci * factor; pracs = pracs * factor; psacr = psacr * factor;
            pgacs = pgacs * factor;
          }
          value = fmaxf(qmin, qg);
          source = -(pgdep + pgaut + piacr * (1.f - delta3) + praci * (1.f - delta3) +
                     psacr * (1.f - delta2) + pracs * (1.f - delta2) + pgaci + paacw + pgacr +
                     pgacs) * dtcld;
          if (source > value) {
            factor = value / source;
            pgdep = pgdep * factor; pgaut = pgaut * factor; piacr = piacr * factor;
            praci = praci * factor; psacr = psacr * factor; pracs = pracs * factor;
            paacw = paacw * factor; pgaci = pgaci * factor; pgacr = pgacr * factor;
            pgacs = pgacs * factor;
          }
          const float w2 = -(prevp + psdep + pgdep + pigen + pidep);
          q = q + w2 * dtcld;
          qc = fmaxf(qc - (praut + pracw + paacw + paacw) * dtcld, 0.f);
          qr = fmaxf(qr + (praut + pracw + prevp - piacr - pgacr - psacr) * dtcld, 0.f);
          qi = fmaxf(qi - (psaut + praci + psaci + pgaci - pigen - pidep) * dtcld, 0.f);
          qs = fmaxf(qs + (psdep + psaut + paacw - pgaut + piacr * delta3 + praci * delta3 +
                           psaci - pgacs - pracs * (1.f - delta2) + psacr * delta2) * dtcld,
                     0.f);
          qg = fmaxf(qg + (pgdep + pgaut + piacr * (1.f - delta3) + praci * (1.f - delta3) +
                           psacr * (1.f - delta2) + pracs * (1.f - delta2) + pgaci + paacw +
                           pgacr + pgacs) * dtcld,
                     0.f);
          const float xlf = xls - xl;
          const float xlwork2 = -xls * (psdep + pgdep + pidep + pigen) - xl * prevp -
                                xlf * (piacr + paacw + paacw + pgacr + psacr);
          t = t - xlwork2 / cpm * dtcld;
        } else {
          value = fmaxf(qmin, qc);
          source = (praut + pracw + paacw + paacw) * dtcld;
          if (source > value) {
            factor = value / source;
            praut = praut * factor; pracw = pracw * factor; paacw = paacw * factor;
          }
          value = fmaxf(qmin, qr);
          source = (-paacw - praut + pseml + pgeml - pracw - paacw - prevp) * dtcld;
          if (source > value) {
            factor = value / source;
            praut = praut * factor; prevp = prevp * factor; pracw = pracw * factor;
            paacw = paacw * factor; pseml = pseml * factor; pgeml = pgeml * factor;
          }
          value = fmaxf(qcrmin, qs);
          source = (pgacs - pseml - psevp) * dtcld;
          if (source > value) {
            factor = value / source;
            pgacs = pgacs * factor; psevp = psevp * factor; pseml = pseml * factor;
          }
          value = fmaxf(qcrmin, qg);
          source = -(pgacs + pgevp + pgeml) * dtcld;
          if (source > value) {
            factor = value / source;
            pgacs = pgacs * factor; pgevp = pgevp * factor; pgeml = pgeml * factor;
          }
          const float w2 = -(prevp + psevp + pgevp);
          q = q + w2 * dtcld;
          qc = fmaxf(qc - (praut + pracw + paacw + paacw) * dtcld, 0.f);
          qr = fmaxf(qr + (praut + pracw + prevp + paacw + paacw - pseml - pgeml) * dtcld, 0.f);
          qs = fmaxf(qs + (psevp - pgacs + pseml) * dtcld, 0.f);
          qg = fmaxf(qg + (pgacs + pgevp + pgeml) * dtcld, 0.f);
          const float xlf = xls - xl;
          const float xlwork2 = -xl * (prevp + psevp + pgevp) - xlf * (pseml + pgeml);
          t = t - xlwork2 / cpm * dtcld;
        }
      }
      // saturation after the update and condensation/evaporation of cloud water
      {
        const float tr = ttp / t;
        float q1 = psat * wrfm::expf(wrfm::logf(tr) * (xa)) * wrfm::expf(xb * (1.f - tr));
        q1 = fminf(q1, 0.99f * p);
        q1 = ep2 * q1 / (p - q1);
        q1 = fmaxf(q1, qmin);
        const float w1 = conden(t, q, q1, xl, cpm);
        float pcond = fminf(fmaxf(w1 / dtcld, 0.f), fmaxf(q, 0.f) / dtcld);
        if (qc > 0.f && w1 < 0.f) pcond = fmaxf(w1, -qc) / dtcld;
        q = q - pcond * dtcld;
        qc = fmaxf(qc + pcond * dtcld, 0.f);
        t = t + pcond * xl / cpm * dtcld;
      }
      if (qc <= qmin) qc = 0.0f;
      if (qi <= qmin) qi = 0.0f;
      T(kk) = t;
      A.q[ik] = q;
      A.qc[ik] = qc;
      A.qi[ik] = qi;
      A.qr[ik] = qr;
      A.qs[ik] = qs;
      A.qg[ik] = qg;
    }
  }  // minor loops

  // ---- wsm6 wrapper copy-out ----
  A.rain[ij] = rain;
  A.rainncv[ij] = rainncv;
  A.sr[ij] = sr;
  for (int kk = 1; kk <= km; ++kk) {
    const long ik = X(kk);
    A.th[ik] = T(kk) / A.pii[ik];
  }
  if (has_snow) {
    A.snow[ij] = snow;
    A.snowncv[ij] = snowncv;
  }
  if (has_graupel) {
    A.graupel[ij] = graupel;
    A.graupelncv[ij] = graupelncv;
  }

  // ---- mp_wsm6_effectRad_run (t recomputed from th, as in the wrapper) ----
  if (A.do_microp_re) {
    const float R1 = 1.E-12f, R2 = 1.E-6f, obmr = 1.0f / 3.0f, nc0 = 3.E8f;
    for (int kk = 1; kk <= km; ++kk) {
      const long ik = X(kk);
      const float rho = A.den[ik], t = A.th[ik] * A.pii[ik];
      const float qc = A.qc[ik], qi = A.qi[ik], qs = A.qs[ik];
      float re_qc = A.re_qc_bg, re_qi = A.re_qi_bg, re_qs = A.re_qs_bg;
      const float rqc = fmaxf(R1, qc * rho);
      const float rqi = fmaxf(R1, qi * rho);
      float temp = (rho * fmaxf(qi, qmin));
      temp = sqrtf(sqrtf(temp * temp * temp));
      const float ni = fminf(fmaxf(5.38e7f * temp, 1.e3f), 1.e6f);
      const float rni = fmaxf(R2, ni * rho);
      const float rqs = fmaxf(R1, qs * rho);
      if (rqc > R1) {
        const float lamdac = wrfm::powf(c.pidnc * nc0 / rqc, obmr);
        re_qc = fmaxf(2.51E-6f, fminf(1.5f * (1.0f / lamdac), A.re_qc_max));
      }
      if (rqi > R1 && rni > R2) {
        const float diai = 11.9f * sqrtf(rqi / ni);
        re_qi = fmaxf(10.01E-6f, fminf(0.75f * 0.163f * diai, A.re_qi_max));
      }
      if (rqs > R1) {
        const float supcol = t0c - t;
        const float n0sfac = fmaxf(fminf(wrfm::expf(alpha * supcol), n0smax / n0s), 1.f);
        const float lamdas = sqrtf(sqrtf(c.pidn0s * n0sfac / rqs));
        re_qs = fmaxf(25.E-6f, fminf(0.5f * (1.f / lamdas), A.re_qs_max));
      }
      A.re_cloud[ik] = fmaxf(A.re_qc_bg, fminf(re_qc, A.re_qc_max));
      A.re_ice[ik] = fmaxf(A.re_qi_bg, fminf(re_qi, A.re_qi_max));
      A.re_snow[ik] = fmaxf(A.re_qs_bg, fminf(re_qs, A.re_qs_max));
    }
  }
}

}  // namespace

void wsm6_main_hip(float *th, float *q, float *qc, float *qr, float *qi, float *qs, float *qg,
                   const float *den, const float *pii, const float *p, const float *delz,
                   const float *delt, const float *g, const float *cpd, const float *cpv,
                   const float *rd, const float *rv, const float *t0c, const float *ep1,
                   const float *ep2, const float *qmin, const float *xls, const float *xlv0,
                   const float *xlf0, const float *den0, const float *denr, const float *cliq,
                   const float *cice, const float *psat, float *rain, float *rainncv, float *snow,
                   float *snowncv, float *graupel, float *graupelncv, float *sr, float *refl_10cm,
                   const int *diagflag, const int *do_radar_ref, const int *has_reqc,
                   const int *has_reqi, const int *has_reqs, const float *re_qc_bg,
                   const float *re_qi_bg, const float *re_qs_bg, const float *re_qc_max,
                   const float *re_qi_max, const float *re_qs_max, float *re_cloud, float *re_ice,
                   float *re_snow, int *errmsg, int *errflg, const float *cxr, const wrf_dims *dp) {
  const wrf_dims d = *dp;
  if (d.ite < d.its || d.jte < d.jts || d.kte < d.kts) return;
  Wsm6Args A;
  A.th = DEV(float, th); A.q = DEV(float, q); A.qc = DEV(float, qc); A.qr = DEV(float, qr);
  A.qi = DEV(float, qi); A.qs = DEV(float, qs); A.qg = DEV(float, qg);
  A.den = DEV(const float, den); A.pii = DEV(const float, pii); A.p = DEV(const float, p);
  A.delz = DEV(const float, delz);
  A.rain = DEV(float, rain); A.rainncv = DEV(float, rainncv); A.sr = DEV(float, sr);
  A.snow = DEV(float, snow); A.snowncv = DEV(float, snowncv);          // NULL if absent
  A.graupel = DEV(float, graupel); A.graupelncv = DEV(float, graupelncv);
  A.re_cloud = DEV(float, re_cloud); A.re_ice = DEV(float, re_ice); A.re_snow = DEV(float, re_snow);
  A.delt = *delt; A.cpd = *cpd; A.cpv = *cpv; A.rv = *rv; A.t0c = *t0c; A.ep2 = *ep2;
  A.qmin = *qmin; A.xls = *xls; A.xlv0 = *xlv0; A.xlf0 = *xlf0; A.den0 = *den0; A.denr = *denr;
  A.cliq = *cliq; A.cice = *cice; A.psat = *psat;
  A.re_qc_bg = *re_qc_bg; A.re_qi_bg = *re_qi_bg; A.re_qs_bg = *re_qs_bg;
  A.re_qc_max = *re_qc_max; A.re_qi_max = *re_qi_max; A.re_qs_max = *re_qs_max;
  A.do_microp_re = (*has_reqc == 1 && *has_reqi == 1 && *has_reqs == 1);
  float *cw = &A.c.qc0;  // WC is a plain sequence of floats in _WSM6_XR order
  for (int n = 0; n <= WSM6_MAIN_XR_RSLOPEG3MAX; ++n) cw[n] = cxr[n];
  A.km = d.kte - d.kts + 1;
  A.ncol = (d.ite - d.its + 1) * (d.jte - d.jts + 1);
  A.S = (float *)wrf_gpu_scratch(44, (size_t)A_N * (A.km + 1) * A.ncol * sizeof(float));
  hipLaunchKernelGGL(k_wsm6, wrf_grid2d(d.its, d.ite, d.jts, d.jte), wrf_block2d(), 0,
                     wrf_gpu_stream(), A, d);
  WRF_KERNEL_POST();
}
