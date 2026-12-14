// Host-side runtime for the ext unit tests (replaces libwrfgpu.a): a minimal host->device
// mirror table so the real integration launchers (which use DEV()/wrf_gpu_stream()) run as-is.
//   ext_put(a, nbytes): allocate a mirror of host array a and upload it
//   ext_get(a, nbytes): download the mirror into a;  ext_free_all(): drop all mirrors
#include "wrf_gpu.h"
#include <map>
static std::map<const void *, void *> g_mirror;
extern "C" {
void (*wrf_gpu_stream_hook_pbc)() = nullptr;  // bc_pbc_ext.hip: deferred BC nests
hipStream_t wrf_gpu_stream() {
  if (wrf_gpu_stream_hook_pbc) { void (*h)() = wrf_gpu_stream_hook_pbc; wrf_gpu_stream_hook_pbc = nullptr; h(); }
  return 0;
}
void *wrf_gpu_dev_c(const void *host) {
  auto it = g_mirror.find(host);
  if (it == g_mirror.end()) { fprintf(stderr, "ext test: no device mirror for %p\n", host); abort(); }
  return it->second;
}
void *wrf_gpu_scratch(int, size_t) { abort(); }
void ext_put(const void *h, long nbytes) {
  wrf_gpu_stream();  // launch deferred work first
  void *d;
  WRF_HIP_CHECK(hipMalloc(&d, nbytes));
  WRF_HIP_CHECK(hipMemcpy(d, h, nbytes, hipMemcpyHostToDevice));
  g_mirror[h] = d;
}
void ext_get(void *h, long nbytes) {
  wrf_gpu_stream();  // launch deferred work first
  WRF_HIP_CHECK(hipDeviceSynchronize());
  WRF_HIP_CHECK(hipMemcpy(h, wrf_gpu_dev_c(h), nbytes, hipMemcpyDeviceToHost));
}
void ext_free_all() {
  wrf_gpu_stream();  // launch deferred work first
  WRF_HIP_CHECK(hipDeviceSynchronize());
  for (auto &p : g_mirror) WRF_HIP_CHECK(hipFree(p.second));
  g_mirror.clear();
}
void pbc_full_dev(float *, int, int, const int *, int, int, int, int, const wrf_dims *, hipStream_t);
// core path (device pointer API)
void pbc_test_run(float *h, long n, int var, int is3d, const int *cfl, int ips, int ipe, int jps,
                  int jpe, const wrf_dims *d) {
  float *dd;
  WRF_HIP_CHECK(hipMalloc(&dd, n * sizeof(float)));
  WRF_HIP_CHECK(hipMemcpy(dd, h, n * sizeof(float), hipMemcpyHostToDevice));
  pbc_full_dev(dd, var, is3d, cfl, ips, ipe, jps, jpe, d, 0);
  wrf_gpu_stream();  // launch deferred nests
  WRF_HIP_CHECK(hipDeviceSynchronize());
  WRF_HIP_CHECK(hipMemcpy(h, dd, n * sizeof(float), hipMemcpyDeviceToHost));
  WRF_HIP_CHECK(hipFree(dd));
}
}
