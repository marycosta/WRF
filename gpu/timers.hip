// timers.hip -- optional per-routine wall-clock timers (env WRF_GPU_TIMERS=1).
// Called from the generated dispatchers (gen_dispatch.py), a few hand-placed sites
// (radiation/physics drivers, solve_em) and RSL_LITE halo exchange/pack.
// Fortran: CALL wrf_tic() ... CALL wrf_toc('name')  (implicit interface; gfortran passes the
// hidden character length by value as size_t). Timers nest: each toc records inclusive and
// exclusive (minus nested timers) time. In WRF_GPU_MODE=resident the stream is synchronized
// before reading the clock, so the time includes the GPU work launched inside the region.
// Off: one predictable branch per call. Report: wrf_timers.<rank>.txt at process exit.
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <string>
#include <unordered_map>

extern "C" void wrf_gpu_sync_c();

namespace {
struct Acc { long calls = 0; double incl = 0, excl = 0; };
int g_state = -1;   // -1 uninit, 0 off, 1 on
int g_sync = 0;
int g_rank = 0;
const int kMax = 256;
double g_t0[kMax], g_child[kMax];
int g_depth = 0;
std::unordered_map<std::string, Acc> *g_acc = nullptr;

inline double now() {
  timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
  return ts.tv_sec + 1e-9 * ts.tv_nsec;
}

void report() {
  if (!g_acc) return;
  char fn[64]; snprintf(fn, sizeof fn, "wrf_timers.%04d.txt", g_rank);
  FILE *f = fopen(fn, "w");
  if (!f) return;
  fprintf(f, "# rank %d sync=%d depth_at_exit=%d\n# name calls incl_s excl_s\n", g_rank, g_sync, g_depth);
  for (auto &kv : *g_acc)
    fprintf(f, "%-36s %10ld %12.6f %12.6f\n", kv.first.c_str(), kv.second.calls, kv.second.incl, kv.second.excl);
  fclose(f);
}

void init() {
  const char *e = getenv("WRF_GPU_TIMERS");
  g_state = (e && e[0] == '1') ? 1 : 0;
  if (!g_state) return;
  const char *m = getenv("WRF_GPU_MODE");
  g_sync = (m && (!strcmp(m, "resident") || !strcmp(m, "RESIDENT"))) ? 1 : 0;
  const char *r = getenv("SLURM_PROCID");
  if (!r) r = getenv("PMI_RANK");
  g_rank = r ? atoi(r) : 0;
  g_acc = new std::unordered_map<std::string, Acc>();
  atexit(report);
}
}  // namespace

extern "C" {
int wrf_gpu_timers_on_c() { if (g_state < 0) init(); return g_state; }

void wrf_tic_() {
  if (g_state == 0) return;
  if (g_state < 0) { init(); if (!g_state) return; }
  if (g_depth >= kMax) { g_depth++; return; }
  if (g_sync) wrf_gpu_sync_c();
  g_child[g_depth] = 0;
  g_t0[g_depth++] = now();
}

void wrf_toc_(const char *name, size_t len) {
  if (g_state <= 0) return;
  if (g_depth <= 0) return;
  if (g_depth > kMax) { g_depth--; return; }
  if (g_sync) wrf_gpu_sync_c();
  double t = now() - g_t0[--g_depth];
  while (len > 0 && name[len - 1] == ' ') len--;
  Acc &a = (*g_acc)[std::string(name, len)];
  a.calls++; a.incl += t; a.excl += t - g_child[g_depth];
  if (g_depth > 0) g_child[g_depth - 1] += t;
}
// C callers (RSL_LITE)
void wrf_tic_c() { wrf_tic_(); }
void wrf_toc_c(const char *name) { wrf_toc_(name, strlen(name)); }
}
