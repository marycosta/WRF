// wrf_gpu.h -- common definitions for WRF HIP kernels (AMD MI250X / gfx90a)
#pragma once
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <algorithm>

#define WRF_HIP_CHECK(call)                                                   \
  do {                                                                        \
    hipError_t err_ = (call);                                                 \
    if (err_ != hipSuccess) {                                                 \
      fprintf(stderr, "WRF_HIP error %s at %s:%d: %s\n", #call, __FILE__,     \
              __LINE__, hipGetErrorString(err_));                             \
      abort();                                                                \
    }                                                                         \
  } while (0)

// Must match TYPE(gpu_dims) in frame/module_gpu_state.F (BIND(C), same order)
struct wrf_dims {
  int ids, ide, jds, jde, kds, kde;
  int ims, ime, jms, jme, kms, kme;
  int its, ite, jts, jte, kts, kte;
};

// Fortran array a(ims:ime, kms:kme, jms:jme), i fastest
struct Idx3 {
  int ims, kms, jms, ni, nk;
  __host__ __device__ Idx3(const wrf_dims &d)
      : ims(d.ims), kms(d.kms), jms(d.jms), ni(d.ime - d.ims + 1),
        nk(d.kme - d.kms + 1) {}
  __host__ __device__ inline long operator()(int i, int k, int j) const {
    return (long)(i - ims) + (long)(k - kms) * ni + (long)(j - jms) * ni * nk;
  }
};
// Fortran array a(ims:ime, jms:jme)
struct Idx2 {
  int ims, jms, ni;
  __host__ __device__ Idx2(const wrf_dims &d)
      : ims(d.ims), jms(d.jms), ni(d.ime - d.ims + 1) {}
  __host__ __device__ inline long operator()(int i, int j) const {
    return (long)(i - ims) + (long)(j - jms) * ni;
  }
};
// Fortran array a(kms:kme)
#define K1(a, k, d) (a)[(k) - (d).kms]

// 2D launch over an inclusive (i,j) range: one thread per column
#define WRF_BLOCK_I 64
#define WRF_BLOCK_J 4
inline dim3 wrf_grid2d(int is, int ie, int js, int je) {
  int ni = ie - is + 1, nj = je - js + 1;
  if (ni < 1) ni = 1;
  if (nj < 1) nj = 1;
  return dim3((ni + WRF_BLOCK_I - 1) / WRF_BLOCK_I,
              (nj + WRF_BLOCK_J - 1) / WRF_BLOCK_J);
}
inline dim3 wrf_block2d() { return dim3(WRF_BLOCK_I, WRF_BLOCK_J); }

// WRF physical constants (share/module_model_constants.F), evaluated in single precision
namespace wrfc {
constexpr float g = 9.81f;
constexpr float r_d = 287.f;
constexpr float cp = 7.f * r_d / 2.f;
constexpr float r_v = 461.6f;
constexpr float cv = cp - r_d;
constexpr float rcv = r_d / cv;
constexpr float t0 = 300.f;
constexpr float p1000mb = 100000.f;
constexpr float cpovcv = cp / (cp - r_d);
constexpr float rvovrd = r_v / r_d;
constexpr float cvpm = -cv / cp;
}  // namespace wrfc

// Single-precision math evaluated in double and rounded once to float: this returns the
// correctly rounded result in practically all cases, which is what glibc's float libm (used
// by gfortran for REAL(4) LOG/SIN/**) also returns in almost all cases, so GPU and CPU agree
// bit-for-bit far more often than with the native device float functions (~1 ulp apart).
// MI250X has full-rate FP64, so the cost is small. -DWRF_HIP_FAST_MATH selects native float.
namespace wrfm {
#ifndef WRF_HIP_FAST_MATH
__device__ inline float powf(float x, float y) { return (float)::pow((double)x, (double)y); }
__device__ inline float logf(float x) { return (float)::log((double)x); }
__device__ inline float expf(float x) { return (float)::exp((double)x); }
__device__ inline float sinf(float x) { return (float)::sin((double)x); }
__device__ inline float cosf(float x) { return (float)::cos((double)x); }
__device__ inline float tanf(float x) { return (float)::tan((double)x); }
__device__ inline float atanf(float x) { return (float)::atan((double)x); }
__device__ inline float asinf(float x) { return (float)::asin((double)x); }
#else
__device__ inline float powf(float x, float y) { return ::powf(x, y); }
__device__ inline float logf(float x) { return ::logf(x); }
__device__ inline float expf(float x) { return ::expf(x); }
__device__ inline float sinf(float x) { return ::sinf(x); }
__device__ inline float cosf(float x) { return ::cosf(x); }
__device__ inline float tanf(float x) { return ::tanf(x); }
__device__ inline float atanf(float x) { return ::atanf(x); }
__device__ inline float asinf(float x) { return ::asinf(x); }
#endif
}  // namespace wrfm

extern "C" {
hipStream_t wrf_gpu_stream();
// cached device scratch buffer per slot (grown on demand, never shrunk)
void *wrf_gpu_scratch(int slot, size_t bytes);
void *wrf_gpu_dev_c(const void *host);  // device mirror of a host address (aborts if absent)
}
#define DEV(T, p) ((T *)wrf_gpu_dev_c((const void *)(p)))

#ifdef WRF_HIP_SYNC_DEBUG
#define WRF_KERNEL_POST()                                                     \
  do {                                                                        \
    WRF_HIP_CHECK(hipGetLastError());                                         \
    WRF_HIP_CHECK(hipStreamSynchronize(wrf_gpu_stream()));                    \
  } while (0)
#else
#define WRF_KERNEL_POST() WRF_HIP_CHECK(hipGetLastError())
#endif
