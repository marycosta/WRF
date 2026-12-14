// HIP port of the Noah LSM (sf_surface_physics = 2): phys/module_sf_noahdrv.F noah_lsm_tile
// (the non-urban, non-FASDAS, non-UA_PHYS path of lsm) and phys/module_sf_noahlsm.F SFLX with
// all the subroutines it calls on that path. One thread per (i,j) point.
//
// Restrictions (enforced by gpu_if in gpu/dispatch_spec.py, else the host runs):
//   num_soil_layers == 4, no glacial points (ICE == -1 -> SFLX_GLACIAL stays on the CPU).
// Omitted relative to the Fortran: FATAL_ERROR checks (snow density > 1, table bounds,
// NROOT > NSOIL), the FRH2O diagnostic PRINT, WRF_HYDRO and FASDAS terms (fasdas = 0),
// UA_PHYS branches (UA_PHYS = .false.).
// Parameter tables: noahtbl, packed by noah_gpu_fill_tbl (layout NT_* below).
// Arithmetic follows the Fortran statement by statement (same association, float), with
// x**2. -> x*x and x**n (integer n) -> products as gfortran does; other real powers, exp,
// log and log10 are evaluated in double and rounded (wrfm::), so the CPU/GPU differences are
// libm rounding differences only.
#include "wrf_gpu_protos.h"
#include <cmath>

namespace noah {

constexpr int NS = 4;  // num_soil_layers
constexpr int NLUS = 50, NSLTYPE = 30, NSLOPE = 30;
// packed table layout (must match noah_gpu_fill_tbl)
enum VegT { V_NROOT, V_SNUP, V_RS, V_RGL, V_HS, V_EMISSMIN, V_EMISSMAX, V_LAIMIN, V_LAIMAX,
            V_Z0MIN, V_Z0MAX, V_ALBMIN, V_ALBMAX, V_ZTOPV, V_ZBOTV, NVEG };
enum SoilT { S_BB, S_DRYSMC, S_F11, S_MAXSMC, S_REFSMC, S_SATPSI, S_SATDK, S_SATDW, S_WLTSMC,
             S_QTZ, NSOILT };
enum Scal { C_CSOIL, C_ZBOT, C_SALP, C_SBETA, C_REFDK, C_FRZK, C_FXEXP, C_REFKDT, C_CZIL,
            C_LVCOEF, C_TOPT, C_CMCMAX, C_CFACTR, C_RSMAX, C_BARE, C_LCZ1, NSCAL = C_LCZ1 + 11 };
constexpr int OFF_SOIL = NVEG * NLUS, OFF_SLOPE = OFF_SOIL + NSOILT * NSLTYPE,
              OFF_SCAL = OFF_SLOPE + NSLOPE, NTBL = OFF_SCAL + NSCAL;

// module_sf_noahlsm / module_model_constants
constexpr float RD = 287.04f, SIGMA = 5.67E-8f, CPH2O = 4.218E+3f, CPICE = 2.106E+3f,
                LSUBF = 3.335E+5f, EMISSI_S = 0.95f;
constexpr float CP = 7.f * 287.f / 2.f, R_D = 287.f, XLV = 2.5E6f, XLF = 3.50E5f,
                RHOWATER = 1000.f, STBOLT = 5.67051E-8f;

__device__ inline float flog10(float x) { return (float)::log10((double)x); }
__device__ inline float fmaxf_(float a, float b) { return a > b ? a : b; }  // Fortran MAX
__device__ inline float fminf_(float a, float b) { return a < b ? a : b; }

struct Tbl {
  const float *t;
  __device__ float veg(int which, int v) const { return t[which * NLUS + v - 1]; }
  __device__ float soil(int which, int s) const { return t[OFF_SOIL + which * NSLTYPE + s - 1]; }
  __device__ float slope(int s) const { return t[OFF_SLOPE + s - 1]; }
  __device__ float sc(int which) const { return t[OFF_SCAL + which]; }
};

// ---------------------------------------------------------------- small routines
__device__ void ALCALC(float ALB, float SNOALB, float EMBRD, float SHDFAC, float SHDMIN,
                       float SNCOVR, float TSNOW, float &ALBEDO, float &EMISSI, float DT,
                       bool SNOWNG, float &SNOTIME1, float LVCOEF) {
  const float SNACCA = 0.94f, SNACCB = 0.58f;
  ALBEDO = ALB + SNCOVR * (SNOALB - ALB);
  EMISSI = EMBRD + SNCOVR * (EMISSI_S - EMBRD);
  float SNOALB1 = SNOALB + LVCOEF * (0.85f - SNOALB);
  float SNOALB2 = SNOALB1;
  if (SNOWNG) {
    SNOTIME1 = 0.f;
  } else {
    SNOTIME1 = SNOTIME1 + DT;
    SNOALB2 = SNOALB1 * (wrfm::powf(SNACCA, wrfm::powf(SNOTIME1 / 86400.0f, SNACCB)));
  }
  SNOALB2 = fmaxf_(SNOALB2, ALB);
  ALBEDO = ALB + SNCOVR * (SNOALB2 - ALB);
  if (ALBEDO > SNOALB2) ALBEDO = SNOALB2;
}

__device__ void CANRES(float SOLAR, float CH, float SFCTMP, float Q2, float SFCPRS,
                       const float *SMC, const float *ZSOIL, float SMCWLT, float SMCREF,
                       float RSMIN, float &RC, float &PC, int NROOT, float Q2SAT, float DQSDT2,
                       float TOPT, float RSMAX, float RGL, float HS, float XLAI, float EMISSI) {
  const float SLV = 2.501000E6f;
  float PART[NS];
  float RCSOIL = 0.f;
  float FF = 0.55f * 2.0f * SOLAR / (RGL * XLAI);
  float RCS = (FF + RSMIN / RSMAX) / (1.0f + FF);
  RCS = fmaxf_(RCS, 0.0001f);
  float tt = TOPT - SFCTMP;
  float RCT = 1.0f - 0.0016f * (tt * tt);
  RCT = fmaxf_(RCT, 0.0001f);
  float RCQ = 1.0f / (1.0f + HS * (Q2SAT - Q2));
  RCQ = fmaxf_(RCQ, 0.01f);
  float GX = (SMC[0] - SMCWLT) / (SMCREF - SMCWLT);
  if (GX > 1.f) GX = 1.f;
  if (GX < 0.f) GX = 0.f;
  PART[0] = (ZSOIL[0] / ZSOIL[NROOT - 1]) * GX;
  for (int K = 2; K <= NROOT; ++K) {
    GX = (SMC[K - 1] - SMCWLT) / (SMCREF - SMCWLT);
    if (GX > 1.f) GX = 1.f;
    if (GX < 0.f) GX = 0.f;
    PART[K - 1] = ((ZSOIL[K - 1] - ZSOIL[K - 2]) / ZSOIL[NROOT - 1]) * GX;
  }
  for (int K = 1; K <= NROOT; ++K) RCSOIL = RCSOIL + PART[K - 1];
  RCSOIL = fmaxf_(RCSOIL, 0.0001f);
  RC = RSMIN / (XLAI * RCS * RCT * RCQ * RCSOIL);
  float RR = (4.f * EMISSI * SIGMA * RD / CP) * (wrfm::powf(SFCTMP, 4.f)) / (SFCPRS * CH) + 1.0f;
  float DELTA = (SLV / CP) * DQSDT2;
  PC = (RR + DELTA) / (RR * (1.f + RC * CH) + DELTA);
}

__device__ inline void CSNOW(float &SNCOND, float DSNOW) {
  const float UNIT = 0.11631f;
  float C = 0.328f * wrfm::powf(10.f, 2.25f * DSNOW);
  SNCOND = 2.0f * UNIT * C;
}

__device__ inline void DEVAP(float &EDIR, float ETP1, float SMC, float SHDFAC, float SMCMAX,
                             float SMCDRY, float FXEXP) {
  float FX;
  float SRATIO = (SMC - SMCDRY) / (SMCMAX - SMCDRY);
  if (SRATIO > 0.f) {
    FX = wrfm::powf(SRATIO, FXEXP);
    FX = fmaxf_(fminf_(FX, 1.f), 0.f);
  } else {
    FX = 0.f;
  }
  EDIR = FX * (1.0f - SHDFAC) * ETP1;
}

__device__ void TRANSP(float *ET, float ETP1, const float *SMC, float CMC, float SHDFAC,
                       float SMCWLT, float CMCMAX, float PC, float CFACTR, float SMCREF,
                       int NROOT, const float *RTDIS) {
  float GX[NS];
  for (int K = 0; K < NS; ++K) ET[K] = 0.f;
  float ETP1A;
  if (CMC != 0.0f) ETP1A = SHDFAC * PC * ETP1 * (1.0f - wrfm::powf(CMC / CMCMAX, CFACTR));
  else ETP1A = SHDFAC * PC * ETP1;
  float SGX = 0.0f;
  for (int I = 0; I < NROOT; ++I) {
    GX[I] = (SMC[I] - SMCWLT) / (SMCREF - SMCWLT);
    GX[I] = fmaxf_(fminf_(GX[I], 1.f), 0.f);
    SGX = SGX + GX[I];
  }
  SGX = SGX / (float)NROOT;
  float DENOM = 0.f;
  for (int I = 0; I < NROOT; ++I) {
    float RTX = RTDIS[I] + GX[I] - SGX;
    GX[I] = GX[I] * fmaxf_(RTX, 0.f);
    DENOM = DENOM + GX[I];
  }
  if (DENOM <= 0.0f) DENOM = 1.f;
  for (int I = 0; I < NROOT; ++I) ET[I] = ETP1A * GX[I] / DENOM;
}

__device__ void EVAPO(float &ETA1, const float *SMC, float CMC, float ETP1, float DT,
                      const float *SH2O, float SMCMAX, float PC, float SMCWLT, float SMCREF,
                      float SHDFAC, float CMCMAX, float SMCDRY, float CFACTR, float &EDIR,
                      float &EC, float *ET, float &ETT, int NROOT, const float *RTDIS,
                      float FXEXP) {
  EDIR = 0.f;
  EC = 0.f;
  ETT = 0.f;
  for (int K = 0; K < NS; ++K) ET[K] = 0.f;
  if (ETP1 > 0.0f) {
    if (SHDFAC < 1.f) DEVAP(EDIR, ETP1, SMC[0], SHDFAC, SMCMAX, SMCDRY, FXEXP);
    if (SHDFAC > 0.0f) {
      TRANSP(ET, ETP1, SH2O, CMC, SHDFAC, SMCWLT, CMCMAX, PC, CFACTR, SMCREF, NROOT, RTDIS);
      for (int K = 0; K < NS; ++K) ETT = ETT + ET[K];
      if (CMC > 0.0f) EC = SHDFAC * (wrfm::powf(CMC / CMCMAX, CFACTR)) * ETP1;
      else EC = 0.0f;
      float CMC2MS = CMC / DT;
      EC = fminf_(CMC2MS, EC);
    }
  }
  ETA1 = EDIR + ETT + EC;
}

__device__ inline float FAC2MIT(float SMCMAX) {
  float FLIMIT = 0.90f;
  if (SMCMAX == 0.395f) FLIMIT = 0.59f;
  else if ((SMCMAX == 0.434f) || (SMCMAX == 0.404f)) FLIMIT = 0.85f;
  else if ((SMCMAX == 0.465f) || (SMCMAX == 0.406f)) FLIMIT = 0.86f;
  else if ((SMCMAX == 0.476f) || (SMCMAX == 0.439f)) FLIMIT = 0.74f;
  else if ((SMCMAX == 0.200f) || (SMCMAX == 0.464f)) FLIMIT = 0.80f;
  return FLIMIT;
}

__device__ float FRH2O(float TKELV, float SMC, float SH2O, float SMCMAX, float BEXP, float PSIS) {
  const float CK = 8.0f, BLIM = 5.5f, ERROR = 0.005f, HLICE = 3.335E5f, GS = 9.81f,
              T0 = 273.15f;
  float FREE = 0.f;
  float BX = BEXP;
  if (BEXP > BLIM) BX = BLIM;
  int NLOG = 0, KCOUNT = 0;
  if (TKELV > (T0 - 1.E-3f)) {
    FREE = SMC;
  } else {
    float SWL = SMC - SH2O;
    if (SWL > (SMC - 0.02f)) SWL = SMC - 0.02f;
    if (SWL < 0.f) SWL = 0.f;
    while ((NLOG < 10) && (KCOUNT == 0)) {
      NLOG = NLOG + 1;
      float a = 1.f + CK * SWL;
      float DF = wrfm::logf((PSIS * GS / HLICE) * (a * a) *
                            wrfm::powf(SMCMAX / (SMC - SWL), BX)) -
                 wrfm::logf(-(TKELV - T0) / TKELV);
      float DENOM = 2.f * CK / (1.f + CK * SWL) + BX / (SMC - SWL);
      float SWLK = SWL - DF / DENOM;
      if (SWLK > (SMC - 0.02f)) SWLK = SMC - 0.02f;
      if (SWLK < 0.f) SWLK = 0.f;
      float DSWL = fabsf(SWLK - SWL);
      SWL = SWLK;
      if (DSWL <= ERROR) KCOUNT = KCOUNT + 1;
    }
    FREE = SMC - SWL;
    if (KCOUNT == 0) {  // (Fortran prints a diagnostic here)
      float FK = wrfm::powf((HLICE / (GS * (-PSIS))) * ((TKELV - T0) / TKELV), -(1.f / BX)) *
                 SMCMAX;
      if (FK < 0.02f) FK = 0.02f;
      FREE = fminf_(FK, SMC);
    }
  }
  return FREE;
}

__device__ inline float TBND(float TU, float TB, const float *ZSOIL, float ZBOT, int K) {
  float ZUP, ZB;
  if (K == 1) ZUP = 0.f;
  else ZUP = ZSOIL[K - 2];
  if (K == NS) ZB = 2.f * ZBOT - ZSOIL[K - 1];
  else ZB = ZSOIL[K];
  return TU + (TB - TU) * (ZUP - ZSOIL[K - 1]) / (ZUP - ZB);
}

__device__ float TDFCND(float SMC, float QZ, float SMCMAX, float SH2O, float BEXP, float PSISAT,
                        int SOILTYP, int OPT_THCND) {
  float DF;
  if (OPT_THCND == 1 || (OPT_THCND == 2 && (SOILTYP != 4 && SOILTYP != 3))) {
    float SATRATIO = SMC / SMCMAX;
    const float THKICE = 2.2f, THKW = 0.57f, THKO = 2.0f, THKQTZ = 7.7f;
    float THKS = (wrfm::powf(THKQTZ, QZ)) * (wrfm::powf(THKO, 1.f - QZ));
    float XUNFROZ = SH2O / SMC;
    float XU = XUNFROZ * SMCMAX;
    float THKSAT = wrfm::powf(THKS, 1.f - SMCMAX) * wrfm::powf(THKICE, SMCMAX - XU) *
                   wrfm::powf(THKW, XU);
    float GAMMD = (1.f - SMCMAX) * 2700.f;
    float THKDRY = (0.135f * GAMMD + 64.7f) / (2700.f - 0.947f * GAMMD);
    float AKEI = SATRATIO, AKEL;
    if (SATRATIO > 0.1f) AKEL = flog10(SATRATIO) + 1.0f;
    else AKEL = 0.0f;
    float AKE = ((SMC - SH2O) * AKEI + SH2O * AKEL) / SMC;
    DF = AKE * (THKSAT - THKDRY) + THKDRY;
  } else {
    float PSIF = PSISAT * 100.f * wrfm::powf(SMCMAX / (SMC), BEXP);
    float PF = flog10(fabsf(PSIF));
    if (PF <= 5.1f) DF = 420.f * wrfm::expf(-(PF + 2.7f));
    else DF = .1744f;
  }
  return DF;
}

__device__ float TMPAVG(float TUP, float TM, float TDN, const float *ZSOIL, int K) {
  const float T0 = 2.7315E2f;
  float DZ, TAVG, X0, XUP, XDN;
  if (K == 1) DZ = -ZSOIL[0];
  else DZ = ZSOIL[K - 2] - ZSOIL[K - 1];
  float DZH = DZ * 0.5f;
  if (TUP < T0) {
    if (TM < T0) {
      if (TDN < T0) {
        TAVG = (TUP + 2.0f * TM + TDN) / 4.0f;
      } else {
        X0 = (T0 - TM) * DZH / (TDN - TM);
        TAVG = 0.5f * (TUP * DZH + TM * (DZH + X0) + T0 * (2.f * DZH - X0)) / DZ;
      }
    } else {
      if (TDN < T0) {
        XUP = (T0 - TUP) * DZH / (TM - TUP);
        XDN = DZH - (T0 - TM) * DZH / (TDN - TM);
        TAVG = 0.5f * (TUP * XUP + T0 * (2.f * DZ - XUP - XDN) + TDN * XDN) / DZ;
      } else {
        XUP = (T0 - TUP) * DZH / (TM - TUP);
        TAVG = 0.5f * (TUP * XUP + T0 * (2.f * DZ - XUP)) / DZ;
      }
    }
  } else {
    if (TM < T0) {
      if (TDN < T0) {
        XUP = DZH - (T0 - TUP) * DZH / (TM - TUP);
        TAVG = 0.5f * (T0 * (DZ - XUP) + TM * (DZH + XUP) + TDN * DZH) / DZ;
      } else {
        XUP = DZH - (T0 - TUP) * DZH / (TM - TUP);
        XDN = (T0 - TM) * DZH / (TDN - TM);
        TAVG = 0.5f * (T0 * (2.f * DZ - XUP - XDN) + TM * (XUP + XDN)) / DZ;
      }
    } else {
      if (TDN < T0) {
        XDN = DZH - (T0 - TM) * DZH / (TDN - TM);
        TAVG = (T0 * (DZ - XDN) + 0.5f * (T0 + TDN) * XDN) / DZ;
      } else {
        TAVG = (TUP + 2.0f * TM + TDN) / 4.0f;
      }
    }
  }
  return TAVG;
}

__device__ float SNKSRC(float TAVG, float SMC, float &SH2O, const float *ZSOIL, float SMCMAX,
                        float PSISAT, float BEXP, float DT, int K, float QTOT) {
  const float DH2O = 1.0000E3f, HLICE = 3.3350E5f;
  float DZ;
  if (K == 1) DZ = -ZSOIL[0];
  else DZ = ZSOIL[K - 2] - ZSOIL[K - 1];
  float FREE = FRH2O(TAVG, SMC, SH2O, SMCMAX, BEXP, PSISAT);
  float XH2O = SH2O + QTOT * DT / (DH2O * HLICE * DZ);
  if (XH2O < SH2O && XH2O < FREE) {
    if (FREE > SH2O) XH2O = SH2O;
    else XH2O = FREE;
  }
  if (XH2O > SH2O && XH2O > FREE) {
    if (FREE < SH2O) XH2O = SH2O;
    else XH2O = FREE;
  }
  if (XH2O < 0.f) XH2O = 0.f;
  if (XH2O > SMC) XH2O = SMC;
  float TSNSR = -DH2O * HLICE * DZ * (XH2O - SH2O) / DT;
  SH2O = XH2O;
  return TSNSR;
}

// ROSR12(P,A,B,C,D,DELTA): C is modified (C(NSOIL)=0)
__device__ void ROSR12(float *P, const float *A, const float *B, float *C, const float *D,
                       float *DELTA) {
  C[NS - 1] = 0.0f;
  P[0] = -C[0] / B[0];
  DELTA[0] = D[0] / B[0];
  for (int K = 2; K <= NS; ++K) {
    P[K - 1] = -C[K - 1] * (1.0f / (B[K - 1] + A[K - 1] * P[K - 2]));
    DELTA[K - 1] = (D[K - 1] - A[K - 1] * DELTA[K - 2]) * (1.0f / (B[K - 1] + A[K - 1] * P[K - 2]));
  }
  P[NS - 1] = DELTA[NS - 1];
  for (int K = 2; K <= NS; ++K) {
    int KK = NS - K + 1;
    P[KK - 1] = P[KK - 1] * P[KK] + DELTA[KK - 1];
  }
}

__device__ void HRT(float *RHSTS, const float *STC, const float *SMC, float SMCMAX,
                    const float *ZSOIL, float YY, float ZZ1, float TBOT, float ZBOT,
                    float PSISAT, float *SH2O, float DT, float BEXP, int SOILTYP, int OPT_THCND,
                    float DF1, float QUARTZ, float CSOIL, float *AI, float *BI, float *CI,
                    int VEGTYP, int ISURBAN) {
  const float T0 = 273.15f, CAIR = 1004.0f, CICE = 2.106E6f, CH2O = 4.2E6f;
  float CSOIL_LOC = (VEGTYP == ISURBAN) ? 3.0E6f : CSOIL;
  float HCPCT = SH2O[0] * CH2O + (1.0f - SMCMAX) * CSOIL_LOC + (SMCMAX - SMC[0]) * CAIR +
                (SMC[0] - SH2O[0]) * CICE;
  float DDZ = 1.0f / (-0.5f * ZSOIL[1]);
  AI[0] = 0.0f;
  CI[0] = (DF1 * DDZ) / (ZSOIL[0] * HCPCT);
  BI[0] = -CI[0] + DF1 / (0.5f * ZSOIL[0] * ZSOIL[0] * HCPCT * ZZ1);
  float DTSDZ = (STC[0] - STC[1]) / (-0.5f * ZSOIL[1]);
  float SSOIL = DF1 * (STC[0] - YY) / (0.5f * ZSOIL[0] * ZZ1);
  float DENOM = (ZSOIL[0] * HCPCT);
  RHSTS[0] = (DF1 * DTSDZ - SSOIL) / DENOM;
  float QTOT = -1.0f * RHSTS[0] * DENOM;
  float SICE = SMC[0] - SH2O[0];
  // ITAVG = .TRUE.
  float TSURF = (YY + (ZZ1 - 1) * STC[0]) / ZZ1;
  float TBK = TBND(STC[0], STC[1], ZSOIL, ZBOT, 1);
  if ((SICE > 0.f) || (STC[0] < T0) || (TSURF < T0) || (TBK < T0)) {
    float TAVG = TMPAVG(TSURF, STC[0], TBK, ZSOIL, 1);
    float TSNSR = SNKSRC(TAVG, SMC[0], SH2O[0], ZSOIL, SMCMAX, PSISAT, BEXP, DT, 1, QTOT);
    RHSTS[0] = RHSTS[0] - TSNSR / DENOM;
  }
  float DDZ2 = 0.0f;
  float DF1K = DF1;
  float DF1N, DTSDZ2, TBK1;
  for (int K = 2; K <= NS; ++K) {
    const int k = K - 1;
    HCPCT = SH2O[k] * CH2O + (1.0f - SMCMAX) * CSOIL_LOC + (SMCMAX - SMC[k]) * CAIR +
            (SMC[k] - SH2O[k]) * CICE;
    if (K != NS) {
      DF1N = TDFCND(SMC[k], QUARTZ, SMCMAX, SH2O[k], BEXP, PSISAT, SOILTYP, OPT_THCND);
      if (VEGTYP == ISURBAN) DF1N = 3.24f;
      DENOM = 0.5f * (ZSOIL[k - 1] - ZSOIL[k + 1]);
      DTSDZ2 = (STC[k] - STC[k + 1]) / DENOM;
      DDZ2 = 2.f / (ZSOIL[k - 1] - ZSOIL[k + 1]);
      CI[k] = -DF1N * DDZ2 / ((ZSOIL[k - 1] - ZSOIL[k]) * HCPCT);
      TBK1 = TBND(STC[k], STC[k + 1], ZSOIL, ZBOT, K);
    } else {
      DF1N = TDFCND(SMC[k], QUARTZ, SMCMAX, SH2O[k], BEXP, PSISAT, SOILTYP, OPT_THCND);
      if (VEGTYP == ISURBAN) DF1N = 3.24f;
      DENOM = .5f * (ZSOIL[k - 1] + ZSOIL[k]) - ZBOT;
      DTSDZ2 = (STC[k] - TBOT) / DENOM;
      CI[k] = 0.f;
      TBK1 = TBND(STC[k], TBOT, ZSOIL, ZBOT, K);
    }
    DENOM = (ZSOIL[k] - ZSOIL[k - 1]) * HCPCT;
    RHSTS[k] = (DF1N * DTSDZ2 - DF1K * DTSDZ) / DENOM;
    QTOT = -1.0f * DENOM * RHSTS[k];
    SICE = SMC[k] - SH2O[k];
    float TAVG = TMPAVG(TBK, STC[k], TBK1, ZSOIL, K);
    if ((SICE > 0.f) || (STC[k] < T0) || (TBK < T0) || (TBK1 < T0)) {
      float TSNSR = SNKSRC(TAVG, SMC[k], SH2O[k], ZSOIL, SMCMAX, PSISAT, BEXP, DT, K, QTOT);
      RHSTS[k] = RHSTS[k] - TSNSR / DENOM;
    }
    AI[k] = -DF1K * DDZ / ((ZSOIL[k - 1] - ZSOIL[k]) * HCPCT);
    BI[k] = -(AI[k] + CI[k]);
    TBK = TBK1;
    DF1K = DF1N;
    DTSDZ = DTSDZ2;
    DDZ = DDZ2;
  }
}

__device__ void HSTEP(float *STCOUT, const float *STCIN, float *RHSTS, float DT, float *AI,
                      float *BI, float *CI) {
  float RHSTSin[NS], CIin[NS];
  for (int K = 0; K < NS; ++K) {
    RHSTS[K] = RHSTS[K] * DT;
    AI[K] = AI[K] * DT;
    BI[K] = 1.f + BI[K] * DT;
    CI[K] = CI[K] * DT;
  }
  for (int K = 0; K < NS; ++K) RHSTSin[K] = RHSTS[K];
  for (int K = 0; K < NS; ++K) CIin[K] = CI[K];
  ROSR12(CI, AI, BI, CIin, RHSTSin, RHSTS);
  for (int K = 0; K < NS; ++K) STCOUT[K] = STCIN[K] + CI[K];
}

__device__ void SHFLX(float &SSOIL, float *STC, const float *SMC, float SMCMAX, float &T1,
                      float DT, float YY, float ZZ1, const float *ZSOIL, float TBOT, float ZBOT,
                      float PSISAT, float *SH2O, float BEXP, float DF1, float QUARTZ,
                      float CSOIL, int VEGTYP, int ISURBAN, int SOILTYP, int OPT_THCND) {
  float AI[NS], BI[NS], CI[NS], STCF[NS], RHSTS[NS];
  HRT(RHSTS, STC, SMC, SMCMAX, ZSOIL, YY, ZZ1, TBOT, ZBOT, PSISAT, SH2O, DT, BEXP, SOILTYP,
      OPT_THCND, DF1, QUARTZ, CSOIL, AI, BI, CI, VEGTYP, ISURBAN);
  HSTEP(STCF, STC, RHSTS, DT, AI, BI, CI);
  for (int I = 0; I < NS; ++I) STC[I] = STCF[I];
  T1 = (YY + (ZZ1 - 1.0f) * STC[0]) / ZZ1;
  SSOIL = DF1 * (STC[0] - T1) / (0.5f * ZSOIL[0]);
}

__device__ void WDFCND(float &WDF, float &WCND, float SMC, float SMCMAX, float BEXP, float DKSAT,
                       float DWSAT, float SICEMAX) {
  float FACTR1 = 0.05f / SMCMAX;
  float FACTR2 = SMC / SMCMAX;
  FACTR1 = fminf_(FACTR1, FACTR2);
  float EXPON = BEXP + 2.0f;
  WDF = DWSAT * wrfm::powf(FACTR2, EXPON);
  if (SICEMAX > 0.0f) {
    float VKWGT = 1.f / (1.f + wrfm::powf(500.f * SICEMAX, 3.f));
    WDF = VKWGT * WDF + (1.f - VKWGT) * DWSAT * wrfm::powf(FACTR1, EXPON);
  }
  EXPON = (2.0f * BEXP) + 3.0f;
  WCND = DKSAT * wrfm::powf(FACTR2, EXPON);
}

__device__ void SRT(float *RHSTT, float EDIR, const float *ET, const float *SH2O,
                    const float *SH2OA, float PCPDRP, const float *ZSOIL, float DWSAT,
                    float DKSAT, float SMCMAX, float BEXP, float &RUNOFF1, float &RUNOFF2,
                    float DT, float SMCWLT, float SLOPE, float KDT, float FRZX,
                    const float *SICE, float *AI, float *BI, float *CI) {
  const int CVFRZ = 3;
  float DMAX[NS];
  float SICEMAX = 0.0f;
  for (int KS = 0; KS < NS; ++KS)
    if (SICE[KS] > SICEMAX) SICEMAX = SICE[KS];
  float PDDUM = PCPDRP;
  RUNOFF1 = 0.0f;
  float WDF, WCND, WDF2, WCND2;
  if (PCPDRP != 0.0f) {
    float DT1 = DT / 86400.f;
    float SMCAV = SMCMAX - SMCWLT;
    DMAX[0] = -ZSOIL[0] * SMCAV;
    float DICE = -ZSOIL[0] * SICE[0];
    DMAX[0] = DMAX[0] * (1.0f - (SH2OA[0] + SICE[0] - SMCWLT) / SMCAV);
    float DD = DMAX[0];
    for (int KS = 2; KS <= NS; ++KS) {
      const int k = KS - 1;
      DICE = DICE + (ZSOIL[k - 1] - ZSOIL[k]) * SICE[k];
      DMAX[k] = (ZSOIL[k - 1] - ZSOIL[k]) * SMCAV;
      DMAX[k] = DMAX[k] * (1.0f - (SH2OA[k] + SICE[k] - SMCWLT) / SMCAV);
      DD = DD + DMAX[k];
    }
    float VAL = (1.f - wrfm::expf(-KDT * DT1));
    float DDT = DD * VAL;
    float PX = PCPDRP * DT;
    if (PX < 0.0f) PX = 0.0f;
    float INFMAX = (PX * (DDT / (PX + DDT))) / DT;
    float FCR = 1.f;
    if (DICE > 1.E-2f) {
      float ACRT = (float)CVFRZ * FRZX / DICE;
      float SUM = 1.f;
      const int IALP1 = CVFRZ - 1;
      for (int J = 1; J <= IALP1; ++J) {
        int K = 1;
        for (int JJ = J + 1; JJ <= IALP1; ++JJ) K = K * JJ;
        const int e = CVFRZ - J;  // real**integer: gfortran powi -> products (e = 2 or 1)
        float p = (e == 2) ? ACRT * ACRT : ACRT;
        SUM = SUM + p / (float)K;
      }
      FCR = 1.f - wrfm::expf(-ACRT) * SUM;
    }
    INFMAX = INFMAX * FCR;
    float MXSMC = SH2OA[0];
    WDFCND(WDF, WCND, MXSMC, SMCMAX, BEXP, DKSAT, DWSAT, SICEMAX);
    INFMAX = fmaxf_(INFMAX, WCND);
    INFMAX = fminf_(INFMAX, PX / DT);
    if (PCPDRP > INFMAX) {
      RUNOFF1 = PCPDRP - INFMAX;
      PDDUM = INFMAX;
    }
  }
  float MXSMC = SH2OA[0];
  WDFCND(WDF, WCND, MXSMC, SMCMAX, BEXP, DKSAT, DWSAT, SICEMAX);
  float DDZ = 1.f / (-.5f * ZSOIL[1]);
  AI[0] = 0.0f;
  BI[0] = WDF * DDZ / (-ZSOIL[0]);
  CI[0] = -BI[0];
  float DSMDZ = (SH2O[0] - SH2O[1]) / (-.5f * ZSOIL[1]);
  RHSTT[0] = (WDF * DSMDZ + WCND - PDDUM + EDIR + ET[0]) / ZSOIL[0];
  float DDZ2 = 0.0f, DSMDZ2, SLOPX;
  for (int K = 2; K <= NS; ++K) {
    const int k = K - 1;
    float DENOM2 = (ZSOIL[k - 1] - ZSOIL[k]);
    if (K != NS) {
      SLOPX = 1.f;
      float MXSMC2 = SH2OA[k];
      WDFCND(WDF2, WCND2, MXSMC2, SMCMAX, BEXP, DKSAT, DWSAT, SICEMAX);
      float DENOM = (ZSOIL[k - 1] - ZSOIL[k + 1]);
      DSMDZ2 = (SH2O[k] - SH2O[k + 1]) / (DENOM * 0.5f);
      DDZ2 = 2.0f / DENOM;
      CI[k] = -WDF2 * DDZ2 / DENOM2;
    } else {
      SLOPX = SLOPE;
      WDFCND(WDF2, WCND2, SH2OA[NS - 1], SMCMAX, BEXP, DKSAT, DWSAT, SICEMAX);
      DSMDZ2 = 0.0f;
      CI[k] = 0.0f;
    }
    float NUMER = (WDF2 * DSMDZ2) + SLOPX * WCND2 - (WDF * DSMDZ) - WCND + ET[k];
    RHSTT[k] = NUMER / (-DENOM2);
    AI[k] = -WDF * DDZ / DENOM2;
    BI[k] = -(AI[k] + CI[k]);
    if (K == NS) RUNOFF2 = SLOPX * WCND2;
    if (K != NS) {
      WDF = WDF2;
      WCND = WCND2;
      DSMDZ = DSMDZ2;
      DDZ = DDZ2;
    }
  }
}

__device__ void SSTEP(float *SH2OOUT, const float *SH2OIN, float &CMC, float *RHSTT,
                      float RHSCT, float DT, float SMCMAX, float CMCMAX, float &RUNOFF3,
                      const float *ZSOIL, float *SMC, const float *SICE, float *AI, float *BI,
                      float *CI) {
  float RHSTTin[NS], CIin[NS];
  for (int K = 0; K < NS; ++K) {
    RHSTT[K] = RHSTT[K] * DT;
    AI[K] = AI[K] * DT;
    BI[K] = 1.f + BI[K] * DT;
    CI[K] = CI[K] * DT;
  }
  for (int K = 0; K < NS; ++K) RHSTTin[K] = RHSTT[K];
  for (int K = 0; K < NS; ++K) CIin[K] = CI[K];
  ROSR12(CI, AI, BI, CIin, RHSTTin, RHSTT);
  float WPLUS = 0.0f;
  RUNOFF3 = 0.f;
  float DDZ = -ZSOIL[0];
  for (int K = 1; K <= NS; ++K) {
    const int k = K - 1;
    if (K != 1) DDZ = ZSOIL[k - 1] - ZSOIL[k];
    SH2OOUT[k] = SH2OIN[k] + CI[k] + WPLUS / DDZ;
    float STOT = SH2OOUT[k] + SICE[k];
    if (STOT > SMCMAX) {
      if (K == 1) DDZ = -ZSOIL[0];
      else DDZ = -ZSOIL[k] + ZSOIL[k - 1];
      WPLUS = (STOT - SMCMAX) * DDZ;
    } else {
      WPLUS = 0.f;
    }
    SMC[k] = fmaxf_(fminf_(STOT, SMCMAX), 0.02f);
    SH2OOUT[k] = fmaxf_((SMC[k] - SICE[k]), 0.0f);
  }
  RUNOFF3 = WPLUS;
  CMC = CMC + DT * RHSCT;
  if (CMC < 1.E-20f) CMC = 0.0f;
  CMC = fminf_(CMC, CMCMAX);
}

__device__ void SMFLX(float *SMC, float &CMC, float DT, float PRCP1, const float *ZSOIL,
                      float *SH2O, float SLOPE, float KDT, float FRZFACT, float SMCMAX,
                      float BEXP, float SMCWLT, float DKSAT, float DWSAT, float SHDFAC,
                      float CMCMAX, float &RUNOFF1, float &RUNOFF2, float &RUNOFF3, float EDIR,
                      float EC, const float *ET, float &DRIP, float IRRIGATION_CHANNEL) {
  float AI[NS], BI[NS], CI[NS], RHSTT[NS], SICE[NS], SH2OA[NS], SH2OFG[NS], SH2OIN[NS];
  float DUMMY = 0.f;
  float RHSCT = SHDFAC * PRCP1 - EC;
  DRIP = 0.f;
  float TRHSCT = DT * RHSCT;
  float EXCESS = CMC + TRHSCT;
  if (EXCESS > CMCMAX) DRIP = EXCESS - CMCMAX;
  float PCPDRP = (1.f - SHDFAC) * PRCP1 + DRIP / DT;
  if (IRRIGATION_CHANNEL != 0.f) PCPDRP = PCPDRP + 0.001f * IRRIGATION_CHANNEL;
  for (int I = 0; I < NS; ++I) SICE[I] = SMC[I] - SH2O[I];
  float FAC2 = 0.0f;
  for (int I = 0; I < NS; ++I) FAC2 = fmaxf_(FAC2, SH2O[I] / SMCMAX);
  float FLIMIT = FAC2MIT(SMCMAX);
  if (((PCPDRP * DT) > (0.0001f * 1000.0f * (-ZSOIL[0]) * SMCMAX)) || (FAC2 > FLIMIT)) {
    SRT(RHSTT, EDIR, ET, SH2O, SH2O, PCPDRP, ZSOIL, DWSAT, DKSAT, SMCMAX, BEXP, RUNOFF1,
        RUNOFF2, DT, SMCWLT, SLOPE, KDT, FRZFACT, SICE, AI, BI, CI);
    SSTEP(SH2OFG, SH2O, DUMMY, RHSTT, RHSCT, DT, SMCMAX, CMCMAX, RUNOFF3, ZSOIL, SMC, SICE, AI,
          BI, CI);
    for (int K = 0; K < NS; ++K) SH2OA[K] = (SH2O[K] + SH2OFG[K]) * 0.5f;
    SRT(RHSTT, EDIR, ET, SH2O, SH2OA, PCPDRP, ZSOIL, DWSAT, DKSAT, SMCMAX, BEXP, RUNOFF1,
        RUNOFF2, DT, SMCWLT, SLOPE, KDT, FRZFACT, SICE, AI, BI, CI);
    for (int K = 0; K < NS; ++K) SH2OIN[K] = SH2O[K];
    SSTEP(SH2O, SH2OIN, CMC, RHSTT, RHSCT, DT, SMCMAX, CMCMAX, RUNOFF3, ZSOIL, SMC, SICE, AI,
          BI, CI);
  } else {
    SRT(RHSTT, EDIR, ET, SH2O, SH2O, PCPDRP, ZSOIL, DWSAT, DKSAT, SMCMAX, BEXP, RUNOFF1,
        RUNOFF2, DT, SMCWLT, SLOPE, KDT, FRZFACT, SICE, AI, BI, CI);
    for (int K = 0; K < NS; ++K) SH2OIN[K] = SH2O[K];
    SSTEP(SH2O, SH2OIN, CMC, RHSTT, RHSCT, DT, SMCMAX, CMCMAX, RUNOFF3, ZSOIL, SMC, SICE, AI,
          BI, CI);
  }
}

__device__ void PENMAN(float SFCTMP, float SFCPRS, float CH, float T2V, float TH2, float PRCP,
                       float FDOWN, float &T24, float SSOIL, float Q2, float Q2SAT, float &ETP,
                       float &RCH, float &EPSCA, float &RR, bool SNOWNG, bool FRZGRA,
                       float DQSDT2, float &FLX2, float EMISSI_IN, float SNCOVR, float AOASIS) {
  const float ELCP = 2.4888E+3f, LSUBC = 2.501000E+6f, CPL = 1004.6f, LSUBS = 2.83E+6f;
  float EMISSI = EMISSI_IN;
  float ELCP1 = (1.0f - SNCOVR) * ELCP + SNCOVR * ELCP * LSUBS / LSUBC;
  float LVS = (1.0f - SNCOVR) * LSUBC + SNCOVR * LSUBS;
  FLX2 = 0.0f;
  float DELTA = ELCP1 * DQSDT2;
  T24 = SFCTMP * SFCTMP * SFCTMP * SFCTMP;
  RR = EMISSI * T24 * 6.48E-8f / (SFCPRS * CH) + 1.0f;
  float RHO = SFCPRS / (RD * T2V);
  RCH = RHO * CPL * CH;
  if (!SNOWNG) {
    if (PRCP > 0.0f) RR = RR + CPH2O * PRCP / RCH;
  } else {
    RR = RR + CPICE * PRCP / RCH;
  }
  float FNET = FDOWN - EMISSI * SIGMA * T24 - SSOIL;
  if (FRZGRA) {
    FLX2 = -LSUBF * PRCP;
    FNET = FNET - FLX2;
  }
  float RAD = FNET / RCH + TH2 - SFCTMP;
  float A = ELCP1 * (Q2SAT - Q2);
  EPSCA = (A * RR + RAD * DELTA) / (DELTA + RR);
  if (EPSCA > 0.f) EPSCA = EPSCA * AOASIS;
  ETP = EPSCA * RCH / LVS;
}

// ---------------------------------------------------------------- NOPAC / SNOPAC
struct Prm {  // REDPRM outputs and other per-point constants
  float CFACTR, CMCMAX, RSMAX, TOPT, REFKDT, KDT, SBETA, RSMIN, RGL, HS, ZBOT, FRZX, PSISAT,
      SLOPE, SNUP, SALP, BEXP, DKSAT, DWSAT, SMCMAX, SMCWLT, SMCREF, SMCDRY, F1, QUARTZ, FXEXP,
      CZIL, LAIMIN, LAIMAX, EMISSMIN, EMISSMAX, ALBEDOMIN, ALBEDOMAX, Z0MIN, Z0MAX, CSOIL,
      LVCOEF, ZTOPV, ZBOTV;
  int NROOT;
  float RTDIS[NS];
};

__device__ void NOPAC(float ETP, float &ETA, float PRCP, float *SMC, const Prm &P, float &CMC,
                      float DT, float SHDFAC, float Q2, float &T1, float SFCTMP, float T24,
                      float TH2, float FDOWN, float EMISSI, float &SSOIL, float *STC,
                      float EPSCA, float PC, float RCH, float RR, float *SH2O,
                      const float *ZSOIL, float TBOT, float &RUNOFF1, float &RUNOFF2,
                      float &RUNOFF3, float &EDIR, float &EC, float *ET, float &ETT,
                      float &BETA, float &DRIP, float &DEW, float &FLX1, float &FLX3,
                      int VEGTYP, int ISURBAN, int SOILTYP, int OPT_THCND,
                      float IRRIGATION_CHANNEL) {
  float ET1[NS];
  float PRCP1 = PRCP * 0.001f;
  float ETP1 = ETP * 0.001f;
  DEW = 0.0f;
  EDIR = 0.f;
  float EDIR1 = 0.f, EC1 = 0.f;
  EC = 0.f;
  for (int K = 0; K < NS; ++K) {
    ET[K] = 0.f;
    ET1[K] = 0.f;
  }
  ETT = 0.f;
  float ETT1 = 0.f, ETA1;
  if (ETP > 0.0f) {
    EVAPO(ETA1, SMC, CMC, ETP1, DT, SH2O, P.SMCMAX, PC, P.SMCWLT, P.SMCREF, SHDFAC, P.CMCMAX,
          P.SMCDRY, P.CFACTR, EDIR1, EC1, ET1, ETT1, P.NROOT, P.RTDIS, P.FXEXP);
    SMFLX(SMC, CMC, DT, PRCP1, ZSOIL, SH2O, P.SLOPE, P.KDT, P.FRZX, P.SMCMAX, P.BEXP, P.SMCWLT,
          P.DKSAT, P.DWSAT, SHDFAC, P.CMCMAX, RUNOFF1, RUNOFF2, RUNOFF3, EDIR1, EC1, ET1, DRIP,
          IRRIGATION_CHANNEL);
    ETA = ETA1 * 1000.0f;
  } else {
    DEW = -ETP1;
    PRCP1 = PRCP1 + DEW;
    SMFLX(SMC, CMC, DT, PRCP1, ZSOIL, SH2O, P.SLOPE, P.KDT, P.FRZX, P.SMCMAX, P.BEXP, P.SMCWLT,
          P.DKSAT, P.DWSAT, SHDFAC, P.CMCMAX, RUNOFF1, RUNOFF2, RUNOFF3, EDIR1, EC1, ET1, DRIP,
          IRRIGATION_CHANNEL);
  }
  if (ETP <= 0.0f) {
    BETA = 0.0f;
    ETA = ETP;
    if (ETP < 0.0f) BETA = 1.0f;
  } else {
    BETA = ETA / ETP;
  }
  EDIR = EDIR1 * 1000.f;
  EC = EC1 * 1000.f;
  for (int K = 0; K < NS; ++K) ET[K] = ET1[K] * 1000.f;
  ETT = ETT1 * 1000.f;
  float DF1 = TDFCND(SMC[0], P.QUARTZ, P.SMCMAX, SH2O[0], P.BEXP, P.PSISAT, SOILTYP, OPT_THCND);
  if (VEGTYP == ISURBAN) DF1 = 3.24f;
  DF1 = DF1 * wrfm::expf(P.SBETA * SHDFAC);
  float YYNUM = FDOWN - EMISSI * SIGMA * T24;
  float YY = SFCTMP + (YYNUM / RCH + TH2 - SFCTMP - BETA * EPSCA) / RR;
  float ZZ1 = DF1 / (-0.5f * ZSOIL[0] * RCH * RR) + 1.0f;
  SHFLX(SSOIL, STC, SMC, P.SMCMAX, T1, DT, YY, ZZ1, ZSOIL, TBOT, P.ZBOT, P.PSISAT, SH2O, P.BEXP,
        DF1, P.QUARTZ, P.CSOIL, VEGTYP, ISURBAN, SOILTYP, OPT_THCND);
  FLX1 = CPH2O * PRCP * (T1 - SFCTMP);
  FLX3 = 0.0f;
}

__device__ void SNOWPACK(float ESD, float DTSEC, float &SNOWH, float &SNDENS, float TSNOW,
                         float TSOIL) {
  const float C1 = 0.01f, C2 = 21.0f;
  float SNOWHC = SNOWH * 100.f;
  float ESDC = ESD * 100.f;
  float DTHR = DTSEC / 3600.f;
  float TSNOWC = TSNOW - 273.15f;
  float TSOILC = TSOIL - 273.15f;
  float TAVGC = 0.5f * (TSNOWC + TSOILC);
  float ESDCX = (ESDC > 1.E-2f) ? ESDC : 1.E-2f;
  float BFAC = DTHR * C1 * wrfm::expf(0.08f * TAVGC - C2 * SNDENS);
  float PEXP = 0.f;
  for (int J = 4; J >= 1; --J) PEXP = (1.f + PEXP) * BFAC * ESDCX / (float)(J + 1);
  PEXP = PEXP + 1.f;
  float DSX = SNDENS * (PEXP);
  if (DSX > 0.40f) DSX = 0.40f;
  if (DSX < 0.05f) DSX = 0.05f;
  SNDENS = DSX;
  if (TSNOWC >= 0.f) {
    float DW = 0.13f * DTHR / 24.f;
    SNDENS = SNDENS * (1.f - DW) + DW;
    if (SNDENS >= 0.40f) SNDENS = 0.40f;
  }
  SNOWHC = ESDC / SNDENS;
  SNOWH = SNOWHC * 0.01f;
  (void)SNOWHC;
}

__device__ void SNOPAC(float &ETP, float &ETA, float PRCP, float PRCPF, bool SNOWNG, float *SMC,
                       const Prm &P, float &CMC, float DT, float DF1, float Q2, float &T1,
                       float SFCTMP, float T24, float TH2, float FDOWN, float &SSOIL, float *STC,
                       float EPSCA, float SFCPRS, float PC, float RCH, float RR, float &SNCOVR,
                       float &ESD, float &SNDENS, float &SNOWH, float *SH2O, const float *ZSOIL,
                       float TBOT, float SHDFAC, float &RUNOFF1, float &RUNOFF2, float &RUNOFF3,
                       float &EDIR, float &EC, float *ET, float &ETT, float &SNOMLT,
                       float &BETA, float &DRIP, float &DEW, float &FLX1, float &FLX2,
                       float &FLX3, float &ESNOW, float &ETNS, float EMISSI, float RIBB,
                       int ISURBAN, int VEGTYP, int SOILTYP, int OPT_THCND) {
  const float ESDMIN = 1.E-6f, LSUBC = 2.501000E+6f, LSUBS = 2.83E+6f, TFREEZ = 273.15f;
  float ET1[NS];
  DEW = 0.f;
  EDIR = 0.f;
  float EDIR1 = 0.f, EC1 = 0.f;
  EC = 0.f;
  for (int K = 0; K < NS; ++K) {
    ET[K] = 0.f;
    ET1[K] = 0.f;
  }
  ETT = 0.f;
  float ETT1 = 0.f;
  ETNS = 0.f;
  float ETNS1 = 0.f;
  ESNOW = 0.f;
  float ESNOW1 = 0.f, ESNOW2 = 0.f;
  float PRCP1 = PRCPF * 0.001f;
  BETA = 1.0f;
  float ETP1, ETANRG;
  if (ETP <= 0.0f) {
    if ((RIBB >= 0.1f) && (FDOWN > 150.0f)) {
      ETP = (fminf_(ETP * (1.0f - RIBB), 0.f) * SNCOVR / 0.980f + ETP * (0.980f - SNCOVR)) / 0.980f;
    }
    if (ETP == 0.f) BETA = 0.0f;
    ETP1 = ETP * 0.001f;
    DEW = -ETP1;
    ESNOW2 = ETP1 * DT;
    ETANRG = ETP * ((1.f - SNCOVR) * LSUBC + SNCOVR * LSUBS);
  } else {
    ETP1 = ETP * 0.001f;
    if (SNCOVR < 1.f) {
      EVAPO(ETNS1, SMC, CMC, ETP1, DT, SH2O, P.SMCMAX, PC, P.SMCWLT, P.SMCREF, SHDFAC,
            P.CMCMAX, P.SMCDRY, P.CFACTR, EDIR1, EC1, ET1, ETT1, P.NROOT, P.RTDIS, P.FXEXP);
      EDIR1 = EDIR1 * (1.f - SNCOVR);
      EC1 = EC1 * (1.f - SNCOVR);
      for (int K = 0; K < NS; ++K) ET1[K] = ET1[K] * (1.f - SNCOVR);
      ETT1 = ETT1 * (1.f - SNCOVR);
      ETNS1 = ETNS1 * (1.f - SNCOVR);
      EDIR = EDIR1 * 1000.f;
      EC = EC1 * 1000.f;
      for (int K = 0; K < NS; ++K) ET[K] = ET1[K] * 1000.f;
      ETT = ETT1 * 1000.f;
      ETNS = ETNS1 * 1000.f;
    }
    ESNOW = ETP * SNCOVR;
    ESNOW1 = ESNOW * 0.001f;
    ESNOW2 = ESNOW1 * DT;
    ETANRG = ESNOW * LSUBS + ETNS * LSUBC;
  }
  FLX1 = 0.0f;
  if (SNOWNG) {
    FLX1 = CPICE * PRCP * (T1 - SFCTMP);
  } else {
    if (PRCP > 0.0f) FLX1 = CPH2O * PRCP * (T1 - SFCTMP);
  }
  float DSOIL = -(0.5f * ZSOIL[0]);
  float DTOT = SNOWH + DSOIL;
  float DENOM = 1.0f + DF1 / (DTOT * RR * RCH);
  float T12A = ((FDOWN - FLX1 - FLX2 - EMISSI * SIGMA * T24) / RCH + TH2 - SFCTMP - ETANRG / RCH) / RR;
  float T12B = DF1 * STC[0] / (DTOT * RR * RCH);
  float T12 = (SFCTMP + T12A + T12B) / DENOM;
  float EX;
  if (T12 <= TFREEZ) {
    T1 = T12;
    SSOIL = DF1 * (T1 - STC[0]) / DTOT;
    ESD = fmaxf_(0.0f, ESD - ESNOW2);
    FLX3 = 0.0f;
    EX = 0.0f;
    SNOMLT = 0.0f;
  } else {
    float s2 = SNCOVR * SNCOVR;  // SNCOVR**SNOEXP, SNOEXP = 2.0
    T1 = TFREEZ * fmaxf_(0.01f, s2) + T12 * (1.0f - fmaxf_(0.01f, s2));
    BETA = 1.0f;
    SSOIL = DF1 * (T1 - STC[0]) / DTOT;
    if (ESD - ESNOW2 <= ESDMIN) {
      ESD = 0.0f;
      EX = 0.0f;
      SNOMLT = 0.0f;
      FLX3 = 0.0f;
    } else {
      ESD = ESD - ESNOW2;
      float SEH = RCH * (T1 - TH2);
      float T14 = T1 * T1;
      T14 = T14 * T14;
      FLX3 = FDOWN - FLX1 - FLX2 - EMISSI * SIGMA * T14 - SSOIL - SEH - ETANRG;
      if (FLX3 <= 0.0f) FLX3 = 0.0f;
      EX = FLX3 * 0.001f / LSUBF;
      SNOMLT = EX * DT;
      if (ESD - SNOMLT >= ESDMIN) {
        ESD = ESD - SNOMLT;
      } else {
        EX = ESD / DT;
        FLX3 = EX * 1000.0f * LSUBF;
        SNOMLT = ESD;
        ESD = 0.0f;
      }
    }
    PRCP1 = PRCP1 + EX;
  }
  SMFLX(SMC, CMC, DT, PRCP1, ZSOIL, SH2O, P.SLOPE, P.KDT, P.FRZX, P.SMCMAX, P.BEXP, P.SMCWLT,
        P.DKSAT, P.DWSAT, SHDFAC, P.CMCMAX, RUNOFF1, RUNOFF2, RUNOFF3, EDIR1, EC1, ET1, DRIP,
        0.f /* IRRIGATION_CHANNEL absent */);
  float ZZ1 = 1.0f;
  float YY = STC[0] - 0.5f * SSOIL * ZSOIL[0] * ZZ1 / DF1;
  float T11 = T1, SSOIL1;
  SHFLX(SSOIL1, STC, SMC, P.SMCMAX, T11, DT, YY, ZZ1, ZSOIL, TBOT, P.ZBOT, P.PSISAT, SH2O,
        P.BEXP, DF1, P.QUARTZ, P.CSOIL, VEGTYP, ISURBAN, SOILTYP, OPT_THCND);
  if (ESD > 0.f) {
    SNOWPACK(ESD, DT, SNOWH, SNDENS, T1, YY);
  } else {
    ESD = 0.f;
    SNOWH = 0.f;
    SNDENS = 0.f;
    SNCOVR = 0.f;
  }
}

// ---------------------------------------------------------------- SFLX
struct SflxOut {
  float EMBRD, ALBEDO, Z0, ETA, SHEAT, ETA_KINEMATIC, ETP, SSOIL, FLX1, FLX2, FLX3, SNOMLT,
      RUNOFF1, RUNOFF2, RUNOFF3, RC, SOILW, SOILM, Q1;
  float SMAV[NS];
};

__device__ void SFLX(const Tbl &T, float FFROZP, int ISURBAN, float DT, float NSLDPTH_unused,
                     const float *SLDPTH, float LWDN, float SOLDN, float SOLNET, float SFCPRS,
                     float PRCP, float SFCTMP, float Q2, float TH2, float Q2SAT, float DQSDT2,
                     int VEGTYP, int SOILTYP, int SLOPETYP, float &SHDFAC, float SHDMIN,
                     float SHDMAX, float &ALB, float SNOALB, float TBOT, float &Z0BRD,
                     float &EMISSI, float &CMC, float &T1, float *STC, float *SMC, float *SH2O,
                     float &SNOWH, float &SNEQV, float CH, float &SNCOVR, float &XLAI,
                     bool RDLAI2D, bool USEMONALB, float &SNOTIME1, float RIBB, int OPT_THCND,
                     float AOASIS, float IRRIGATION_CHANNEL, SflxOut &O) {
  const float TFREEZ = 273.15f, LVH2O = 2.501E+6f, LSUBS = 2.83E+6f, R = 287.04f;
  float ZSOIL[NS], ET[NS];
  Prm P;
  O.RUNOFF1 = 0.0f;
  O.RUNOFF2 = 0.0f;
  O.RUNOFF3 = 0.0f;
  O.SNOMLT = 0.0f;
  ZSOIL[0] = -SLDPTH[0];
  for (int KZ = 1; KZ < NS; ++KZ) ZSOIL[KZ] = -SLDPTH[KZ] + ZSOIL[KZ - 1];
  // ---- REDPRM
  P.CSOIL = T.sc(C_CSOIL);
  P.BEXP = T.soil(S_BB, SOILTYP);
  P.DKSAT = T.soil(S_SATDK, SOILTYP);
  P.DWSAT = T.soil(S_SATDW, SOILTYP);
  P.F1 = T.soil(S_F11, SOILTYP);
  P.PSISAT = T.soil(S_SATPSI, SOILTYP);
  P.QUARTZ = T.soil(S_QTZ, SOILTYP);
  P.SMCDRY = T.soil(S_DRYSMC, SOILTYP);
  P.SMCMAX = T.soil(S_MAXSMC, SOILTYP);
  P.SMCREF = T.soil(S_REFSMC, SOILTYP);
  P.SMCWLT = T.soil(S_WLTSMC, SOILTYP);
  P.ZBOT = T.sc(C_ZBOT);
  P.SALP = T.sc(C_SALP);
  P.SBETA = T.sc(C_SBETA);
  float REFDK = T.sc(C_REFDK);
  float FRZK = T.sc(C_FRZK);
  P.FXEXP = T.sc(C_FXEXP);
  P.REFKDT = T.sc(C_REFKDT);
  P.KDT = P.REFKDT * P.DKSAT / REFDK;
  P.CZIL = T.sc(C_CZIL);
  P.SLOPE = T.slope(SLOPETYP);
  P.LVCOEF = T.sc(C_LVCOEF);
  float FRZFACT = (P.SMCMAX / P.SMCREF) * (0.412f / 0.468f);
  P.FRZX = FRZK * FRZFACT;
  P.TOPT = T.sc(C_TOPT);
  P.CMCMAX = T.sc(C_CMCMAX);
  P.CFACTR = T.sc(C_CFACTR);
  P.RSMAX = T.sc(C_RSMAX);
  P.NROOT = (int)T.veg(V_NROOT, VEGTYP);
  P.SNUP = T.veg(V_SNUP, VEGTYP);
  P.RSMIN = T.veg(V_RS, VEGTYP);
  P.RGL = T.veg(V_RGL, VEGTYP);
  P.HS = T.veg(V_HS, VEGTYP);
  P.EMISSMIN = T.veg(V_EMISSMIN, VEGTYP);
  P.EMISSMAX = T.veg(V_EMISSMAX, VEGTYP);
  P.LAIMIN = T.veg(V_LAIMIN, VEGTYP);
  P.LAIMAX = T.veg(V_LAIMAX, VEGTYP);
  P.Z0MIN = T.veg(V_Z0MIN, VEGTYP);
  P.Z0MAX = T.veg(V_Z0MAX, VEGTYP);
  P.ALBEDOMIN = T.veg(V_ALBMIN, VEGTYP);
  P.ALBEDOMAX = T.veg(V_ALBMAX, VEGTYP);
  P.ZTOPV = T.veg(V_ZTOPV, VEGTYP);
  P.ZBOTV = T.veg(V_ZBOTV, VEGTYP);
  if (VEGTYP == (int)T.sc(C_BARE)) SHDFAC = 0.0f;
  for (int I = 0; I < NS; ++I) P.RTDIS[I] = 0.f;
  for (int I = 0; I < P.NROOT && I < NS; ++I) P.RTDIS[I] = -SLDPTH[I] / ZSOIL[P.NROOT - 1];
  // ---- end REDPRM
  if (VEGTYP == ISURBAN) {
    SHDFAC = 0.05f;
    P.RSMIN = 400.0f;
    P.SMCMAX = 0.45f;
    P.SMCREF = 0.42f;
    P.SMCWLT = 0.40f;
    P.SMCDRY = 0.40f;
  }
  float EMBRD;
  if (SHDFAC >= SHDMAX) {
    EMBRD = P.EMISSMAX;
    if (!RDLAI2D) XLAI = P.LAIMAX;
    if (!USEMONALB) ALB = P.ALBEDOMIN;
    Z0BRD = P.Z0MAX;
  } else if (SHDFAC <= SHDMIN) {
    EMBRD = P.EMISSMIN;
    if (!RDLAI2D) XLAI = P.LAIMIN;
    if (!USEMONALB) ALB = P.ALBEDOMAX;
    Z0BRD = P.Z0MIN;
  } else {
    if (SHDMAX > SHDMIN) {
      float IF_ = (SHDFAC - SHDMIN) / (SHDMAX - SHDMIN);
      IF_ = fminf_(IF_, 1.0f);
      IF_ = fmaxf_(IF_, 0.0f);
      EMBRD = ((1.0f - IF_) * P.EMISSMIN) + (IF_ * P.EMISSMAX);
      if (!RDLAI2D) XLAI = ((1.0f - IF_) * P.LAIMIN) + (IF_ * P.LAIMAX);
      if (!USEMONALB) ALB = ((1.0f - IF_) * P.ALBEDOMAX) + (IF_ * P.ALBEDOMIN);
      Z0BRD = ((1.0f - IF_) * P.Z0MIN) + (IF_ * P.Z0MAX);
    } else {
      EMBRD = 0.5f * P.EMISSMIN + 0.5f * P.EMISSMAX;
      if (!RDLAI2D) XLAI = 0.5f * P.LAIMIN + 0.5f * P.LAIMAX;
      if (!USEMONALB) ALB = 0.5f * P.ALBEDOMIN + 0.5f * P.ALBEDOMAX;
      Z0BRD = 0.5f * P.Z0MIN + 0.5f * P.Z0MAX;
    }
  }
  bool SNOWNG = false, FRZGRA = false;
  float SNDENS, SNCOND;
  if (SNEQV <= 1.E-7f) {
    SNEQV = 0.0f;
    SNDENS = 0.0f;
    SNOWH = 0.0f;
    SNCOND = 1.0f;
  } else {
    SNDENS = SNEQV / SNOWH;  // (Fortran: FATAL_ERROR if SNDENS > 1)
    CSNOW(SNCOND, SNDENS);
  }
  if (PRCP > 0.0f) {
    if (FFROZP > 0.5f) SNOWNG = true;
    else if (T1 <= TFREEZ) FRZGRA = true;
  }
  float PRCPF;
  if (SNOWNG || FRZGRA) {
    float SN_NEW = PRCP * DT * 0.001f;
    SNEQV = SNEQV + SN_NEW;
    PRCPF = 0.0f;
    // SNOW_NEW (SFCTMP, SN_NEW, SNOWH, SNDENS)
    {
      float SNOWHC = SNOWH * 100.f;
      float NEWSNC = SN_NEW * 100.f;
      float TEMPC = SFCTMP - 273.15f;
      float DSNEW;
      if (TEMPC <= -15.f) DSNEW = 0.05f;
      else DSNEW = 0.05f + 0.0017f * wrfm::powf(TEMPC + 15.f, 1.5f);
      float HNEWC = NEWSNC / DSNEW;
      if (SNOWHC + HNEWC < 1.0E-3f) SNDENS = fmaxf_(DSNEW, SNDENS);
      else SNDENS = (SNOWHC * SNDENS + HNEWC * DSNEW) / (SNOWHC + HNEWC);
      SNOWHC = SNOWHC + HNEWC;
      SNOWH = SNOWHC * 0.01f;
    }
    CSNOW(SNCOND, SNDENS);
  } else {
    PRCPF = PRCP;
  }
  float ALBEDO;
  if (SNEQV == 0.0f) {
    SNCOVR = 0.0f;
    ALBEDO = ALB;
    EMISSI = EMBRD;
  } else {
    // SNFRAC (non-UA)
    if (SNEQV < P.SNUP) {
      float RSNOW = SNEQV / P.SNUP;
      SNCOVR = 1.f - (wrfm::expf(-P.SALP * RSNOW) - RSNOW * wrfm::expf(-P.SALP));
    } else {
      SNCOVR = 1.0f;
    }
    SNCOVR = fminf_(SNCOVR, 0.98f);
    ALCALC(ALB, SNOALB, EMBRD, SHDFAC, SHDMIN, SNCOVR, T1, ALBEDO, EMISSI, DT, SNOWNG, SNOTIME1,
           P.LVCOEF);
  }
  float DF1 = TDFCND(SMC[0], P.QUARTZ, P.SMCMAX, SH2O[0], P.BEXP, P.PSISAT, SOILTYP, OPT_THCND);
  if (VEGTYP == ISURBAN) DF1 = 3.24f;
  DF1 = DF1 * wrfm::expf(P.SBETA * SHDFAC);
  if (SNCOVR > 0.97f) DF1 = SNCOND;
  float DSOIL = -(0.5f * ZSOIL[0]);
  float SSOIL;
  if (SNEQV == 0.f) {
    SSOIL = DF1 * (T1 - STC[0]) / DSOIL;
  } else {
    float DTOT = SNOWH + DSOIL;
    float FRCSNO = SNOWH / DTOT;
    float FRCSOI = DSOIL / DTOT;
    float DF1A = FRCSNO * SNCOND + FRCSOI * DF1;
    DF1 = DF1A * SNCOVR + DF1 * (1.0f - SNCOVR);
    SSOIL = DF1 * (T1 - STC[0]) / DTOT;
  }
  float Z0;
  if (SNCOVR > 0.f) {
    // SNOWZ0 (non-UA)
    const float Z0S = 0.001f;
    float BURIAL = 7.0f * Z0BRD - SNOWH;
    float Z0EFF;
    if (BURIAL <= 0.0007f) Z0EFF = Z0S;
    else Z0EFF = BURIAL / 7.0f;
    Z0 = (1.f - SNCOVR) * Z0BRD + SNCOVR * Z0EFF;
  } else {
    Z0 = Z0BRD;
  }
  float FDOWN = SOLNET + LWDN;
  float T2V = SFCTMP * (1.0f + 0.61f * Q2);
  float T24, ETP, RCH, EPSCA, RR, FLX2;
  PENMAN(SFCTMP, SFCPRS, CH, T2V, TH2, PRCP, FDOWN, T24, SSOIL, Q2, Q2SAT, ETP, RCH, EPSCA, RR,
         SNOWNG, FRZGRA, DQSDT2, FLX2, EMISSI, SNCOVR, AOASIS);
  float RC, PC = 0.f;  // PC is undefined in the Fortran when CANRES is skipped
  if ((SHDFAC > 0.f) && (XLAI > 0.f)) {
    CANRES(SOLDN, CH, SFCTMP, Q2, SFCPRS, SH2O, ZSOIL, P.SMCWLT, P.SMCREF, P.RSMIN, RC, PC,
           P.NROOT, Q2SAT, DQSDT2, P.TOPT, P.RSMAX, P.RGL, P.HS, XLAI, EMISSI);
  } else {
    RC = 0.0f;
  }
  float ESNOW = 0.0f, ETA, EDIR, EC, ETT, BETA, DRIP, DEW, FLX1, FLX3, ETA_KINEMATIC;
  if (SNEQV == 0.0f) {
    NOPAC(ETP, ETA, PRCP, SMC, P, CMC, DT, SHDFAC, Q2, T1, SFCTMP, T24, TH2, FDOWN, EMISSI,
          SSOIL, STC, EPSCA, PC, RCH, RR, SH2O, ZSOIL, TBOT, O.RUNOFF1, O.RUNOFF2, O.RUNOFF3,
          EDIR, EC, ET, ETT, BETA, DRIP, DEW, FLX1, FLX3, VEGTYP, ISURBAN, SOILTYP, OPT_THCND,
          IRRIGATION_CHANNEL);
    ETA_KINEMATIC = ETA;
  } else {
    float ETNS;
    SNOPAC(ETP, ETA, PRCP, PRCPF, SNOWNG, SMC, P, CMC, DT, DF1, Q2, T1, SFCTMP, T24, TH2,
           FDOWN, SSOIL, STC, EPSCA, SFCPRS, PC, RCH, RR, SNCOVR, SNEQV, SNDENS, SNOWH, SH2O,
           ZSOIL, TBOT, SHDFAC, O.RUNOFF1, O.RUNOFF2, O.RUNOFF3, EDIR, EC, ET, ETT, O.SNOMLT,
           BETA, DRIP, DEW, FLX1, FLX2, FLX3, ESNOW, ETNS, EMISSI, RIBB, ISURBAN, VEGTYP,
           SOILTYP, OPT_THCND);
    ETA_KINEMATIC = ESNOW + ETNS - 1000.0f * DEW;
  }
  O.Q1 = Q2 + ETA_KINEMATIC * CP / RCH;
  O.SHEAT = -(CH * CP * SFCPRS) / (R * T2V) * (TH2 - T1);
  EDIR = EDIR * LVH2O;
  EC = EC * LVH2O;
  ETT = ETT * LVH2O;
  ESNOW = ESNOW * LSUBS;
  ETP = ETP * ((1.f - SNCOVR) * LVH2O + SNCOVR * LSUBS);
  if (ETP > 0.f) ETA = EDIR + EC + ETT + ESNOW;
  else ETA = ETP;
  SSOIL = -1.0f * SSOIL;
  O.RUNOFF3 = O.RUNOFF3 / DT;
  O.RUNOFF2 = O.RUNOFF2 + O.RUNOFF3;
  float SOILM = -1.0f * SMC[0] * ZSOIL[0];
  for (int K = 1; K < NS; ++K) SOILM = SOILM + SMC[K] * (ZSOIL[K - 1] - ZSOIL[K]);
  float SOILWM = -1.0f * (P.SMCMAX - P.SMCWLT) * ZSOIL[0];
  float SOILWW = -1.0f * (SMC[0] - P.SMCWLT) * ZSOIL[0];
  for (int K = 0; K < NS; ++K) O.SMAV[K] = (SMC[K] - P.SMCWLT) / (P.SMCMAX - P.SMCWLT);
  if (P.NROOT >= 2) {
    for (int K = 2; K <= P.NROOT; ++K) {
      SOILWM = SOILWM + (P.SMCMAX - P.SMCWLT) * (ZSOIL[K - 2] - ZSOIL[K - 1]);
      SOILWW = SOILWW + (SMC[K - 1] - P.SMCWLT) * (ZSOIL[K - 2] - ZSOIL[K - 1]);
    }
  }
  float SOILW;
  if (SOILWM < 1.E-6f) {
    SOILWM = 0.0f;
    SOILW = 0.0f;
    SOILM = 0.0f;
  } else {
    SOILW = SOILWW / SOILWM;
  }
  O.EMBRD = EMBRD;
  O.ALBEDO = ALBEDO;
  O.Z0 = Z0;
  O.ETA = ETA;
  O.ETA_KINEMATIC = ETA_KINEMATIC;
  O.ETP = ETP;
  O.SSOIL = SSOIL;
  O.FLX1 = FLX1;
  O.FLX2 = FLX2;
  O.FLX3 = FLX3;
  O.RC = RC;
  O.SOILW = SOILW;
  O.SOILM = SOILM;
  (void)NSLDPTH_unused;
}

// ---------------------------------------------------------------- tile kernel
struct Args {
  const float *dz8w, *qv3d, *p8w3d, *t3d, *qgh, *swdown, *glw, *vegfra, *tmn, *xland, *xice,
      *embck, *rainbl, *chs, *cqs2, *sr, *qz0, *snoalb, *shdmin, *shdmax, *irr_chan, *tbl;
  const int *ivgtyp, *isltyp;
  float *tsk, *hfx, *qfx, *lh, *grdflx, *smstav, *smstot, *sfcrunoff, *udrunoff, *albedo,
      *albbck, *znt, *z0, *emiss, *snowc, *qsfc, *smois, *tslb, *snow, *canwat, *chs2,
      *chklowq, *lai, *sh2o, *snowh, *snotime, *acsnom, *acsnow, *snopcx, *potevp, *smcrel, *rib,
      *noahres, *flx4, *fvb, *fbur, *fgsn, *rc2, *xlai2;
  float dt, xice_threshold, dzs[NS];
  int isurban, isice, itimestep, myj, frpcpn, rdlai2d, usemonalb, opt_thcnd;
};

__global__ void k_noah(Args A, wrf_dims d) {
  const int i = d.its + blockIdx.x * blockDim.x + threadIdx.x;
  const int j = d.jts + blockIdx.y * blockDim.y + threadIdx.y;
  if (i > d.ite || j > d.jte) return;
  const long ij = Idx2(d)(i, j);
  const long ni = d.ime - d.ims + 1;
  auto s3 = [&](int ns) -> long { return (long)(i - d.ims) + (long)(ns - 1) * ni + (long)(j - d.jms) * ni * NS; };
  const Idx3 I3(d);
  const Tbl T{A.tbl};
  const float TRESH = .95E0f, A2 = 17.67f, A3 = 273.15f, A4 = 29.65f, ROW = 1.E3f;
  const float ELIW = XLF, ROWLIW = ROW * ELIW, CAPA = R_D / CP, A23M4 = A2 * (A3 - A4);
  const float DT = A.dt;
  const float FDTLIW = DT / ROWLIW;
  const float FDTW = DT / (XLV * RHOWATER);
  const int NSOIL = NS;
  const float xland = A.xland[ij], xice = A.xice[ij];

  if (A.itimestep == 1) {
    if ((xland - 1.5f) >= 0.f) {
      A.smstav[ij] = 1.0f;
      A.smstot[ij] = 1.0f;
      for (int ns = 1; ns <= NSOIL; ++ns) {
        A.smois[s3(ns)] = 1.0f;
        A.tslb[s3(ns)] = 273.16f;
        A.smcrel[s3(ns)] = 1.0f;
      }
    } else if (xice >= A.xice_threshold) {
      A.smstav[ij] = 1.0f;
      A.smstot[ij] = 1.0f;
      for (int ns = 1; ns <= NSOIL; ++ns) {
        A.smois[s3(ns)] = 1.0f;
        A.smcrel[s3(ns)] = 1.0f;
      }
    }
  }

  const long k1 = I3(i, 1, j), k2 = I3(i, 2, j);  // kts = 1
  const float PSFC = A.p8w3d[k1];
  const float SFCPRS = (A.p8w3d[k2] + A.p8w3d[k1]) * 0.5f;
  const float qv = A.qv3d[k1];
  const float Q2K = qv / (1.0f + qv);
  float Q2SAT = A.qgh[ij] / (1.0f + A.qgh[ij]);
  if ((A.myj) && (Q2K >= Q2SAT * TRESH) && Q2K < A.qz0[ij]) A.chklowq[ij] = 0.f;
  else A.chklowq[ij] = 1.f;
  if ((xland - 1.5f) >= 0.f) return;  // water point

  const float SFCTMP = A.t3d[k1];
  const float ZLVL = 0.5f * A.dz8w[k1];
  (void)ZLVL;
  const float APES = wrfm::powf(1.E5f / PSFC, CAPA);
  const float APELM = wrfm::powf(1.E5f / SFCPRS, CAPA);
  const float SFCTH2 = SFCTMP * APELM;
  const float TH2 = SFCTH2 / APES;
  float EMISSI = A.emiss[ij];
  const float LWDN = A.glw[ij] * EMISSI;
  const float SOLDN = A.swdown[ij];
  const float SOLNET = SOLDN * (1.f - A.albedo[ij]);
  const float PRCP = A.rainbl[ij] / DT;
  float IRRIGATION_CHANNEL = 0.f;
  if (A.irr_chan) {
    if (A.irr_chan[ij] != 0.f) IRRIGATION_CHANNEL = A.irr_chan[ij] / DT;
  }
  const int ivg = A.ivgtyp[ij];
  int VEGTYP = ivg;
  int SOILTYP = A.isltyp[ij];
  float SHDFAC = A.vegfra[ij] / 100.f;
  float T1 = A.tsk[ij];
  const float CHK = A.chs[ij];
  const float SHMIN = A.shdmin[ij] / 100.f;
  const float SHMAX = A.shdmax[ij] / 100.f;
  float SNEQV = A.snow[ij] * 0.001f;
  float SNOWHK = A.snowh[ij];
  float SNCOVR = A.snowc[ij];
  float FFROZP;
  if (A.frpcpn) FFROZP = A.sr[ij];
  else FFROZP = (SFCTMP <= 273.15f) ? 1.0f : 0.0f;

  int ICE;
  if (xice >= A.xice_threshold) ICE = 1;
  else if (VEGTYP == A.isice) ICE = -1;  // excluded by gpu_if
  else ICE = 0;
  float tq = SFCTMP - A4;
  float DQSDT2 = Q2SAT * A23M4 / (tq * tq);
  if (A.snow[ij] > 0.0f) {
    const float SFCTSNO = SFCTMP;
    const float E2SAT = 611.2f * wrfm::expf(6174.f * (1.f / 273.15f - 1.f / SFCTSNO));
    float Q2SATI = 0.622f * E2SAT / (SFCPRS - E2SAT);
    Q2SATI = Q2SATI / (1.0f + Q2SATI);
    const float snowc = A.snowc[ij];
    if (T1 > 273.14f) {
      Q2SAT = Q2SAT * (1.f - snowc) + Q2SATI * snowc;
      DQSDT2 = DQSDT2 * (1.f - snowc) + Q2SATI * 6174.f / (SFCTSNO * SFCTSNO) * snowc;
    } else {
      Q2SAT = Q2SATI;
      DQSDT2 = Q2SATI * 6174.f / (SFCTSNO * SFCTSNO);
    }
    if (T1 > 273.f && snowc > 0.f && A.swdown[ij] > 10.f) DQSDT2 = DQSDT2 * (1.f - snowc);
  }
  const float TBOT = A.tmn[ij];
  if (A.isurban == 1) {
    if (VEGTYP == 25) SHDFAC = 0.0000f;
    if (VEGTYP == 26) SHDFAC = 0.0000f;
    if (VEGTYP == 27) SHDFAC = 0.0000f;
  }
  if (SOILTYP == 14 && xice == 0.f) SOILTYP = 7;
  const float SNOALB1 = A.snoalb[ij];
  float CMC = A.canwat[ij] / 1000.f;
  float ALBBRD = A.albbck[ij];
  float Z0BRD = A.z0[ij];
  float SNOTIME1 = A.snotime[ij];
  const float RIBB = A.rib[ij];
  float SMC[NS], STC[NS], SWC[NS];
  for (int ns = 1; ns <= NSOIL; ++ns) {
    SMC[ns - 1] = A.smois[s3(ns)];
    STC[ns - 1] = A.tslb[s3(ns)];
    SWC[ns - 1] = A.sh2o[s3(ns)];
  }
  if ((SNEQV != 0.f && SNOWHK == 0.f) || (SNOWHK <= SNEQV)) SNOWHK = 5.f * SNEQV;
  // SF_URBAN_PHYSICS == 0: urban / LCZ categories -> ISURBAN
  {
    bool urb = (ivg == A.isurban);
    for (int l = 0; l < 11; ++l) urb = urb || (ivg == (int)T.sc(C_LCZ1 + l));
    if (urb) VEGTYP = A.isurban;
  }
  const float AOASIS = 1.0f;
  float XLAI = 0.f;
  if (A.rdlai2d) {
    if (SHDFAC > 0.0f && A.lai[ij] <= 0.0f) A.lai[ij] = 0.01f;
    XLAI = A.lai[ij];
  }
  if (ICE == 1) {
    for (int ns = 1; ns <= NSOIL; ++ns) A.sh2o[s3(ns)] = 1.0f;
    A.lai[ij] = 0.01f;
    return;
  }
  if (ICE != 0) return;  // glacial: never reached (gpu_if)

  SflxOut O;
  SFLX(T, FFROZP, A.isurban, DT, 0.f, A.dzs, LWDN, SOLDN, SOLNET, SFCPRS, PRCP, SFCTMP, Q2K,
       TH2, Q2SAT, DQSDT2, VEGTYP, SOILTYP, 1 /*SLOPETYP*/, SHDFAC, SHMIN, SHMAX, ALBBRD,
       SNOALB1, TBOT, Z0BRD, EMISSI, CMC, T1, STC, SMC, SWC, SNOWHK, SNEQV, CHK, SNCOVR, XLAI,
       A.rdlai2d != 0, A.usemonalb != 0, SNOTIME1, RIBB, A.opt_thcnd, AOASIS,
       IRRIGATION_CHANNEL, O);

  A.lai[ij] = XLAI;
  if (A.rc2 && A.xlai2) {
    A.rc2[ij] = O.RC;
    A.xlai2[ij] = XLAI;
  }
  A.canwat[ij] = CMC * 1000.f;
  A.snow[ij] = SNEQV * 1000.f;
  A.snowh[ij] = SNOWHK;
  A.albedo[ij] = O.ALBEDO;
  A.albbck[ij] = ALBBRD;
  A.z0[ij] = Z0BRD;
  A.emiss[ij] = EMISSI;
  A.znt[ij] = O.Z0;
  A.tsk[ij] = T1;
  A.hfx[ij] = O.SHEAT;
  A.potevp[ij] = A.potevp[ij] + O.ETP * FDTW;
  A.qfx[ij] = O.ETA_KINEMATIC;
  A.lh[ij] = O.ETA;
  A.grdflx[ij] = O.SSOIL;
  A.snowc[ij] = SNCOVR;
  A.chs2[ij] = A.cqs2[ij];
  A.snotime[ij] = SNOTIME1;
  A.qsfc[ij] = O.Q1 / (1.0f - O.Q1);
  for (int ns = 1; ns <= NSOIL; ++ns) {
    A.smois[s3(ns)] = SMC[ns - 1];
    A.tslb[s3(ns)] = STC[ns - 1];
    A.sh2o[s3(ns)] = SWC[ns - 1];
  }
  A.flx4[ij] = 0.f;
  A.fvb[ij] = 0.f;
  A.fbur[ij] = 0.f;
  A.fgsn[ij] = 0.f;
  const float t2 = T1 * T1;  // t1**4 (integer power)
  A.noahres[ij] = (SOLNET + LWDN) - O.SHEAT + O.SSOIL - O.ETA - (EMISSI * STBOLT * (t2 * t2)) -
                  O.FLX1 - O.FLX2 - O.FLX3;
  A.smstav[ij] = O.SOILW;
  A.smstot[ij] = O.SOILM * 1000.f;
  for (int ns = 1; ns <= NSOIL; ++ns) A.smcrel[s3(ns)] = O.SMAV[ns - 1];
  A.sfcrunoff[ij] = A.sfcrunoff[ij] + O.RUNOFF1 * DT * 1000.0f;
  A.udrunoff[ij] = A.udrunoff[ij] + O.RUNOFF2 * DT * 1000.0f;
  if (FFROZP > 0.5f) A.acsnow[ij] = A.acsnow[ij] + PRCP * DT;
  if (A.snow[ij] > 0.f) {
    A.acsnom[ij] = A.acsnom[ij] + O.SNOMLT * 1000.f;
    A.snopcx[ij] = A.snopcx[ij] - O.SNOMLT / FDTLIW;
  }
}

}  // namespace noah

void noah_lsm_tile_hip(const float *dz8w, const float *qv3d, const float *p8w3d, const float *t3d, float *tsk, float *hfx, float *qfx, float *lh, float *grdflx, const float *qgh, const float *swdown, const float *glw, float *smstav, float *smstot, float *sfcrunoff, float *udrunoff, const int *ivgtyp, const int *isltyp, const int *isurban, const int *isice, const float *vegfra, float *albedo, float *albbck, float *znt, float *z0, const float *tmn, const float *xland, const float *xice, float *emiss, const float *embck, float *snowc, float *qsfc, const float *rainbl, const int *num_soil_layers, const float *dt, const float *dzs, const int *itimestep, float *smois, float *tslb, float *snow, float *canwat, const float *chs, float *chs2, const float *cqs2, const float *sr, float *chklowq, float *lai, const float *qz0, const int *myj, const int *frpcpn, float *sh2o, float *snowh, const float *snoalb, const float *shdmin, const float *shdmax, float *snotime, float *acsnom, float *acsnow, float *snopcx, float *potevp, float *smcrel, const float *xice_threshold, const int *rdlai2d, const int *usemonalb, float *rib, float *noahres, const int *opt_thcnd, float *flx4_2d, float *fvb_2d, float *fbur_2d, float *fgsn_2d, const int *has_glacial, const float *noahtbl, const float *irr_chan, float *rc2, float *xlai2, const wrf_dims *dp) {
  using namespace noah;
  const wrf_dims d = *dp;
  if (d.ite < d.its || d.jte < d.jts) return;
  if (*num_soil_layers != NS || *has_glacial) {
    fprintf(stderr, "noah_lsm_tile_hip: unsupported case (gpu_if should have excluded it)\n");
    abort();
  }
  Args A;
  A.dz8w = DEV(const float, dz8w); A.qv3d = DEV(const float, qv3d);
  A.p8w3d = DEV(const float, p8w3d); A.t3d = DEV(const float, t3d);
  A.qgh = DEV(const float, qgh); A.swdown = DEV(const float, swdown); A.glw = DEV(const float, glw);
  A.vegfra = DEV(const float, vegfra); A.tmn = DEV(const float, tmn);
  A.xland = DEV(const float, xland); A.xice = DEV(const float, xice);
  A.embck = DEV(const float, embck); A.rainbl = DEV(const float, rainbl);
  A.chs = DEV(const float, chs); A.cqs2 = DEV(const float, cqs2); A.sr = DEV(const float, sr);
  A.qz0 = DEV(const float, qz0); A.snoalb = DEV(const float, snoalb);
  A.shdmin = DEV(const float, shdmin); A.shdmax = DEV(const float, shdmax);
  A.irr_chan = irr_chan ? DEV(const float, irr_chan) : nullptr;
  A.tbl = DEV(const float, noahtbl);
  A.ivgtyp = DEV(const int, ivgtyp); A.isltyp = DEV(const int, isltyp);
  A.tsk = DEV(float, tsk); A.hfx = DEV(float, hfx); A.qfx = DEV(float, qfx); A.lh = DEV(float, lh);
  A.grdflx = DEV(float, grdflx); A.smstav = DEV(float, smstav); A.smstot = DEV(float, smstot);
  A.sfcrunoff = DEV(float, sfcrunoff); A.udrunoff = DEV(float, udrunoff);
  A.albedo = DEV(float, albedo); A.albbck = DEV(float, albbck); A.znt = DEV(float, znt);
  A.z0 = DEV(float, z0); A.emiss = DEV(float, emiss); A.snowc = DEV(float, snowc);
  A.qsfc = DEV(float, qsfc); A.smois = DEV(float, smois); A.tslb = DEV(float, tslb);
  A.snow = DEV(float, snow); A.canwat = DEV(float, canwat); A.chs2 = DEV(float, chs2);
  A.chklowq = DEV(float, chklowq); A.lai = DEV(float, lai); A.sh2o = DEV(float, sh2o);
  A.snowh = DEV(float, snowh); A.snotime = DEV(float, snotime); A.acsnom = DEV(float, acsnom);
  A.acsnow = DEV(float, acsnow); A.snopcx = DEV(float, snopcx); A.potevp = DEV(float, potevp);
  A.smcrel = DEV(float, smcrel); A.rib = DEV(float, rib); A.noahres = DEV(float, noahres);
  A.flx4 = DEV(float, flx4_2d); A.fvb = DEV(float, fvb_2d); A.fbur = DEV(float, fbur_2d);
  A.fgsn = DEV(float, fgsn_2d);
  A.rc2 = rc2 ? DEV(float, rc2) : nullptr;
  A.xlai2 = xlai2 ? DEV(float, xlai2) : nullptr;
  A.dt = *dt; A.xice_threshold = *xice_threshold;
  for (int k = 0; k < NS; ++k) A.dzs[k] = dzs[k];  // host copy (input, current on the host)
  A.isurban = *isurban; A.isice = *isice; A.itimestep = *itimestep;
  A.myj = *myj; A.frpcpn = *frpcpn; A.rdlai2d = *rdlai2d; A.usemonalb = *usemonalb;
  A.opt_thcnd = *opt_thcnd;
  hipLaunchKernelGGL(k_noah, wrf_grid2d(d.its, d.ite, d.jts, d.jte), wrf_block2d(), 0,
                     wrf_gpu_stream(), A, d);
  WRF_KERNEL_POST();
}
