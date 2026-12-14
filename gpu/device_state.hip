// device_state.hip -- host-address -> device-mirror table for WRF state ("present table")
//
// Each registered host array gets a device mirror of the same size. Lookups accept any
// address inside a registered range (e.g. moist(:,:,:,P_QV) or grid%u_2(ims,kms,jms)), so
// Fortran wrappers can pass c_loc() of a dummy argument and get the matching device pointer.
#include "wrf_gpu.h"
#include <cstring>
#include <execinfo.h>
#include <map>
#include <string>
#include <vector>

namespace {
struct Entry {
  size_t bytes;      // host extent copied to/from the device (<= req)
  size_t req = 0;    // bytes requested by the caller (= device allocation size)
  void *dev;
  std::string name;
  bool valid = false;  // device copy up to date with host (resident mode)
  bool dirty = false;  // device copy newer than host (resident mode)
  bool pinned = false; // known-live host array (e.g. grid%moist): sub-ranges map into it
  bool keep = false;   // survives host_sync_all flushes (host code there doesn't write it)
  // Cross-step residency (set by gpu_persist_r, never cleared): long-lived grid arrays.
  //  persist: stays device-valid across flushes and region ends (dirty data still downloaded);
  //           host code must not write it except through dispatchers / host_wrote.
  //  devonly: persist + dirty data is NOT downloaded by flushes (host never reads it outside
  //           dispatchers, which host_read explicitly, and I/O, which is hooked).
  bool persist = false;
  bool devonly = false;
};
int g_region_depth = 0;  // explicit residency regions (gpu_region_begin/end)
std::map<uintptr_t, Entry> g_table;  // keyed by host base address
hipStream_t g_stream = nullptr;
int g_device = -1;
size_t g_bytes = 0, g_peak = 0;
int g_verbose = 0;
// Copy statistics per site (WRF_GPU_STATS=1): d2h counted at the flush that caused them,
// h2d (acquire re-uploads) attributed to the most recent flush site.
struct SiteStat { size_t nd2h = 0, bd2h = 0, nh2d = 0, bh2d = 0, nflush = 0; };
std::map<std::string, SiteStat> g_stats;
// WRF_GPU_STATS=2: h2d re-uploads per (site, mirror name)
std::map<std::string, SiteStat> g_stats_name;
int g_stats_level = 0;
std::string g_site = "init";
bool g_stats_on = false;
int g_keep_check = 0;  // WRF_GPU_KEEP_CHECK=1: verify persistent mirrors on every acquire
const char *g_why = "?";
void *g_ra = nullptr;

// entry containing [p, p+bytes)
std::map<uintptr_t, Entry>::iterator find_containing(uintptr_t p, size_t bytes) {
  auto it = g_table.upper_bound(p);
  if (it == g_table.begin()) return g_table.end();
  --it;
  if (p >= it->first && p + bytes <= it->first + it->second.bytes) return it;
  return g_table.end();
}

// Real host extent of [host, host+bytes). WRF allocates arrays of inactive packages as
// (1,1,1) or (1,1,1,1) while kernels see them through explicit-shape dummies of full size;
// copying `bytes` would overrun the tiny heap block. Detect such blocks from the glibc chunk
// header, restricted to tiny non-mmapped chunks (<= 64 B), where a false match on an interior
// pointer would need the preceding 8 bytes to be a denormal pair. Returns the usable size.
size_t host_extent(uintptr_t host, size_t bytes) {
  if ((host & 15) != 0 || host < 0x100000 || host >= 0x7f0000000000ull) return bytes;
  size_t hdr = *(const size_t *)(host - 8);
  size_t csz = hdr & ~(size_t)7;
  if ((hdr & 2) || csz < 32 || csz > 64) return bytes;
  size_t usable = csz - 8;
  return usable < bytes ? usable : bytes;
}
// Debug (WRF_GPU_VERBOSE>=1): if host looks like the start of a glibc heap chunk, compare its
// usable size with the mirror size. Heuristic only (slices are not chunk starts).
void check_chunk(uintptr_t host, size_t bytes, const std::string &name, const char *what) {
  if (!g_verbose || (host & 15) != 0 || host < 0x100000 || host >= 0x7f0000000000ull) return;
  size_t hdr = *(const size_t *)(host - 8);
  size_t csz = hdr & ~(size_t)7;
  bool mm = hdr & 2;
  if (csz < 32 || csz > ((size_t)1 << 34)) return;  // not a chunk header
  size_t usable = csz - (mm ? 16 : 8);
  if (usable < bytes && usable + 4096 > csz && bytes - usable < (1u << 26))
    fprintf(stderr, "WRF_HIP: SIZE? %s %s %zu B at %p but heap chunk usable %zu B\n", what,
            name.c_str(), bytes, (void *)host, usable);
}
// Asynchronous variant: caller synchronizes the stream before the host reads the data.
void d2h_entry_async(uintptr_t host, Entry &e) {
  check_chunk(host, e.bytes, e.name, "d2h");
  if (g_verbose > 2) fprintf(stderr, "WRF_HIP: d2h %s %zu B at %p [%s @%s]\n", e.name.c_str(), e.bytes, (void *)host, g_why, g_site.c_str());
  WRF_HIP_CHECK(hipMemcpyAsync((void *)host, e.dev, e.bytes, hipMemcpyDeviceToHost, wrf_gpu_stream()));
  e.dirty = false;
  if (g_stats_on) { auto &st = g_stats[g_site]; st.nd2h++; st.bd2h += e.bytes; }
  if (g_stats_level > 1) { auto &st = g_stats_name[g_site + " " + e.name]; st.nd2h++; st.bd2h += e.bytes; }
}
void d2h_entry(uintptr_t host, Entry &e) {
  check_chunk(host, e.bytes, e.name, "d2h");
  if (g_verbose > 2) fprintf(stderr, "WRF_HIP: d2h %s %zu B at %p [%s @%s ra=%p]\n", e.name.c_str(), e.bytes, (void *)host, g_why, g_site.c_str(), g_ra);
  WRF_HIP_CHECK(hipMemcpyAsync((void *)host, e.dev, e.bytes, hipMemcpyDeviceToHost, wrf_gpu_stream()));
  WRF_HIP_CHECK(hipStreamSynchronize(wrf_gpu_stream()));
  e.dirty = false;
  if (g_stats_on) { auto &st = g_stats[g_site]; st.nd2h++; st.bd2h += e.bytes; }
  if (g_stats_level > 1) { auto &st = g_stats_name[g_site + " " + e.name]; st.nd2h++; st.bd2h += e.bytes; }
}

void free_entry(std::map<uintptr_t, Entry>::iterator it, bool download = true) {
  if (it->second.dirty) g_why = "free";
  if (download && it->second.dirty) d2h_entry(it->first, it->second);  // never drop device-only data
  // work queued on the (non-blocking) stream may still use the buffer
  WRF_HIP_CHECK(hipStreamSynchronize(wrf_gpu_stream()));
  WRF_HIP_CHECK(hipFree(it->second.dev));
  g_bytes -= it->second.req;
  g_table.erase(it);
}
// visit every entry overlapping [p, p+bytes)
template <class F> static void for_overlapping(uintptr_t p, size_t bytes, F f) {
  auto it = g_table.upper_bound(p);
  if (it != g_table.begin()) --it;
  for (; it != g_table.end() && it->first < p + bytes; ++it)
    if (it->first + it->second.bytes > p) f(it->first, it->second);
}

}  // namespace

extern "C" {

void (*wrf_gpu_stream_hook)() = nullptr;  // halo.hip: launch deferred halo kernels before any other stream use
void (*wrf_gpu_stream_hook_pbc)() = nullptr;  // bc_pbc_ext.hip: deferred BC nests (run first)
hipStream_t wrf_gpu_stream() {
  if (wrf_gpu_stream_hook_pbc) { void (*h)() = wrf_gpu_stream_hook_pbc; wrf_gpu_stream_hook_pbc = nullptr; h(); }
  if (wrf_gpu_stream_hook) { void (*h)() = wrf_gpu_stream_hook; wrf_gpu_stream_hook = nullptr; h(); }
  return g_stream;
}

static const int kScratchSlots = 64;
static void *g_scratch[kScratchSlots] = {nullptr};
static size_t g_scratch_cap[kScratchSlots] = {0};

void *wrf_gpu_scratch(int slot, size_t bytes) {
  if (slot < 0 || slot >= kScratchSlots) {
    fprintf(stderr, "WRF_HIP: bad scratch slot %d\n", slot);
    abort();
  }
  if (bytes > g_scratch_cap[slot]) {
    if (g_scratch[slot]) {
      WRF_HIP_CHECK(hipStreamSynchronize(wrf_gpu_stream()));  // previous users may still run
      WRF_HIP_CHECK(hipFree(g_scratch[slot]));
    }
    WRF_HIP_CHECK(hipMalloc(&g_scratch[slot], bytes));
    g_scratch_cap[slot] = bytes;
  }
  return g_scratch[slot];
}

// Select the GCD and create the stream. With --gpus-per-task=1 each rank sees one device.
void wrf_gpu_init_c(int mpi_rank) {
  if (wrf_gpu_stream()) return;
  int ndev = 0;
  WRF_HIP_CHECK(hipGetDeviceCount(&ndev));
  if (ndev < 1) {
    fprintf(stderr, "WRF_HIP: no GPU visible to rank %d\n", mpi_rank);
    abort();
  }
  int local = mpi_rank;
  if (const char *s = getenv("SLURM_LOCALID")) local = atoi(s);
  g_device = local % ndev;
  WRF_HIP_CHECK(hipSetDevice(g_device));
  WRF_HIP_CHECK(hipStreamCreateWithFlags(&g_stream, hipStreamNonBlocking));
  if (const char *v = getenv("WRF_GPU_VERBOSE")) g_verbose = atoi(v);
  g_stats_on = getenv("WRF_GPU_STATS") != nullptr;
  g_keep_check = getenv("WRF_GPU_KEEP_CHECK") ? atoi(getenv("WRF_GPU_KEEP_CHECK")) : 0;
  if (g_stats_on) g_stats_level = atoi(getenv("WRF_GPU_STATS")) > 1 ? 2 : 1;
  hipDeviceProp_t prop;
  WRF_HIP_CHECK(hipGetDeviceProperties(&prop, g_device));
  if (mpi_rank == 0 || g_verbose)
    fprintf(stderr, "WRF_HIP: rank %d -> device %d/%d (%s, %s)\n", mpi_rank,
            g_device, ndev, prop.name, prop.gcnArchName);
}

// Register host range [host, host+bytes). If an overlapping stale entry exists (e.g. a
// stack temporary that moved or was resized), it is replaced. Returns 1 if newly created.
int wrf_gpu_register_c(const void *host, size_t bytes, const char *name) {
  uintptr_t p = (uintptr_t)host;
  if (bytes == 0) return 0;
  // Only an identical range reuses a mirror. Any other overlap is replaced by an exact mirror:
  // reusing a *containing* mirror is unsafe because it may be a stale mirror of a larger,
  // deallocated array that a later (live) array partially overlaps and frees, leaving the
  // contained array without a mirror. Cost: slices like moist(:,:,:,n) alternating with the
  // whole 4D array re-allocate (free_entry downloads dirty data first, so it stays correct).
  // TODO(perf): slice-aware registration of the 4D scalar arrays.
  const size_t req = bytes;
  bytes = host_extent(p, bytes);
  if (bytes < req && g_verbose)
    fprintf(stderr, "WRF_HIP: %s at %p is a %zu B allocation (inactive package?): mirror %zu B, copies %zu B\n",
            name ? name : "?", host, bytes, req, bytes);
  auto it = find_containing(p, bytes);
  if (it != g_table.end() && it->first == p && it->second.req == req) return 0;
  // a sub-range of a pinned (known-live) array, e.g. moist(:,:,:,n), maps into it
  if (it != g_table.end() && it->second.pinned) return 0;
  auto lo = g_table.lower_bound(p);
  if (lo != g_table.begin()) {
    auto prev = std::prev(lo);
    if (prev->first + prev->second.bytes > p) lo = prev;
  }
  while (lo != g_table.end() && lo->first < p + bytes) {
    if (lo->second.pinned)  // a pin must cover a whole live array: partial overlap = wrong size
      fprintf(stderr, "WRF_HIP: ERROR %s (%zu B at %p) partially overlaps pinned %s (%zu B at %p)\n",
              name ? name : "?", bytes, host, lo->second.name.c_str(), lo->second.bytes,
              (void *)lo->first);
    if (g_verbose > 1 || lo->second.dirty)
      fprintf(stderr, "WRF_HIP: replacing %s mirror %s (%zu B at %p) by %s (%zu B at %p)\n",
              lo->second.dirty ? "DIRTY" : "stale", lo->second.name.c_str(), lo->second.bytes,
              (void *)lo->first, name ? name : "?", bytes, host);
    auto nx = std::next(lo);
    free_entry(lo);
    lo = nx;
  }
  check_chunk(p, bytes, name ? name : "?", "register");
  Entry e;
  e.bytes = bytes;
  e.req = req;
  e.name = name ? name : "?";
  WRF_HIP_CHECK(hipMalloc(&e.dev, req));
  g_table[p] = e;
  g_bytes += req;
  if (g_bytes > g_peak) g_peak = g_bytes;
  if (g_verbose > 1)
    fprintf(stderr, "WRF_HIP: register %-16s %10zu B at %p (total %.1f MB)\n",
            e.name.c_str(), bytes, host, g_bytes / 1048576.0);
  return 1;
}

void wrf_gpu_unregister_c(const void *host) {
  auto it = g_table.find((uintptr_t)host);
  if (it != g_table.end()) free_entry(it);
}

int wrf_gpu_present_c(const void *host, size_t bytes) {
  return find_containing((uintptr_t)host, bytes ? bytes : 1) != g_table.end();
}

void *wrf_gpu_dev_c(const void *host) {
  if (!host) return nullptr;  // absent OPTIONAL argument
  uintptr_t p = (uintptr_t)host;
  auto it = find_containing(p, 1);
  if (it == g_table.end()) {
    fprintf(stderr, "WRF_HIP: host address %p has no device mirror\n", host);
    abort();
  }
  return (char *)it->second.dev + (p - it->first);
}

// Copy [host, host+bytes) to/from its device mirror (sub-ranges allowed).
void wrf_gpu_h2d_c(const void *host, size_t bytes) {
  bytes = host_extent((uintptr_t)host, bytes);
  WRF_HIP_CHECK(hipMemcpyAsync(wrf_gpu_dev_c(host), host, bytes,
                               hipMemcpyHostToDevice, wrf_gpu_stream()));
}
void wrf_gpu_d2h_c(void *host, size_t bytes) {
  bytes = host_extent((uintptr_t)host, bytes);
  WRF_HIP_CHECK(hipMemcpyAsync(host, wrf_gpu_dev_c(host), bytes,
                               hipMemcpyDeviceToHost, wrf_gpu_stream()));
  WRF_HIP_CHECK(hipStreamSynchronize(wrf_gpu_stream()));
}
// Copy the device mirror of `host` into a different host buffer (used by shadow checks).
void wrf_gpu_d2h_into_c(const void *host, void *dst, size_t bytes) {
  WRF_HIP_CHECK(hipMemcpyAsync(dst, wrf_gpu_dev_c(host), bytes,
                               hipMemcpyDeviceToHost, wrf_gpu_stream()));
  WRF_HIP_CHECK(hipStreamSynchronize(wrf_gpu_stream()));
}

void wrf_gpu_sync_c() { WRF_HIP_CHECK(hipStreamSynchronize(wrf_gpu_stream())); }

void wrf_gpu_site_c(const char *site) { g_site = site; }
void wrf_gpu_report_c(int mpi_rank) {
  if (g_stats_on && mpi_rank == 0)
    for (auto &kv : g_stats)
      fprintf(stderr, "WRF_HIP: stats %-28s flush %6zu d2h %7zu %9.1f MB  h2d-after %7zu %9.1f MB\n",
              kv.first.c_str(), kv.second.nflush, kv.second.nd2h, kv.second.bd2h / 1048576.0,
              kv.second.nh2d, kv.second.bh2d / 1048576.0);
  if (g_stats_level > 1 && mpi_rank == 0)
    for (auto &kv : g_stats_name)
      if (kv.second.bh2d > 4 * 1048576 || kv.second.bd2h > 4 * 1048576)
        fprintf(stderr, "WRF_HIP: stats-name %-44s d2h %7zu %9.1f MB h2d %7zu %9.1f MB\n",
                kv.first.c_str(), kv.second.nd2h, kv.second.bd2h / 1048576.0, kv.second.nh2d,
                kv.second.bh2d / 1048576.0);
  if (mpi_rank == 0 || g_verbose)
    fprintf(stderr, "WRF_HIP: rank %d mirrors=%zu current=%.1f MB peak=%.1f MB\n",
            mpi_rank, g_table.size(), g_bytes / 1048576.0, g_peak / 1048576.0);
}

void wrf_gpu_finalize_c() {
  while (!g_table.empty()) free_entry(g_table.begin());
  for (int n = 0; n < kScratchSlots; ++n)
    if (g_scratch[n]) {
      WRF_HIP_CHECK(hipFree(g_scratch[n]));
      g_scratch[n] = nullptr;
      g_scratch_cap[n] = 0;
    }
  if (wrf_gpu_stream()) WRF_HIP_CHECK(hipStreamDestroy(wrf_gpu_stream()));
  g_stream = nullptr;
}


// ---------------------------------------------------------------------------------------
// Resident-mode coherence (valid/dirty per mirror). See frame/module_gpu_state.F.
// ---------------------------------------------------------------------------------------
// Ensure [host, host+bytes) has a valid device copy (upload if stale); mark dirty if written.
void wrf_gpu_acquire_c(const void *host, size_t bytes, const char *name, int write) {
  uintptr_t p = (uintptr_t)host;
  const size_t req = bytes;
  bytes = host_extent(p, bytes);
  auto it = find_containing(p, bytes);
  // Reuse only an exact mirror or a pinned (known-live) container. Any other container is a
  // stale mirror of a dead array (e.g. last step's solve_em temporaries): marking it dirty would
  // later write its whole range back over memory that now belongs to other allocations.
  if (it == g_table.end() || !((it->first == p && it->second.req == req) || it->second.pinned)) {
    wrf_gpu_register_c(host, req, name);  // replaces overlapping stale mirrors
    it = find_containing(p, bytes);
  }
  Entry &e = it->second;
  if (g_keep_check && e.valid && !e.dirty && (g_keep_check > 1 || e.persist || e.pinned)) {
    // debug: a persistent mirror must equal its host copy unless the device wrote it
    std::vector<char> buf(e.bytes);
    WRF_HIP_CHECK(hipMemcpyAsync(buf.data(), e.dev, e.bytes, hipMemcpyDeviceToHost, wrf_gpu_stream()));
    WRF_HIP_CHECK(hipStreamSynchronize(wrf_gpu_stream()));
    if (memcmp(buf.data(), (void *)it->first, e.bytes) != 0) {
      { size_t nd = 0, f0 = 0, fl = 0; const float *a = (const float *)buf.data(), *b = (const float *)it->first;
        for (size_t n = 0; n < e.bytes / 4; ++n) if (memcmp(a + n, b + n, 4)) { if (!nd) f0 = n; fl = n; ++nd; }
        if (getenv("WRF_GPU_KC_DETAIL"))
          fprintf(stderr, "WRF_HIP: KCDETAIL %s ndiff %zu first %zu last %zu dev %g host %g\n", e.name.c_str(), nd, f0, fl, a[f0], b[f0]); }
      fprintf(stderr, "WRF_HIP: ERROR %s mirror %s (%zu B at %p, acquired as %s): host "
              "changed it behind the device [site %s]\n", e.persist ? "persistent" : "valid", e.name.c_str(), e.bytes,
              (void *)it->first, name ? name : "?", g_site.c_str());
      e.valid = false;  // recover: re-upload
    }
  }
  // write == 2: the caller overwrites the array before reading it and the host copy holds no
  // data anyone needs (dying automatic temporaries, spec key 'overwrite'): skip the upload.
  // Only for an exact mirror: a pinned container also covers other, live sub-arrays.
  if (!e.valid && write == 2 && it->first == p && e.req == req) e.valid = true;
  if (!e.valid) {
    WRF_HIP_CHECK(hipMemcpyAsync(e.dev, (void *)it->first, e.bytes, hipMemcpyHostToDevice, wrf_gpu_stream()));
    e.valid = true;
    if (g_stats_on) { auto &st = g_stats[g_site]; st.nh2d++; st.bh2d += e.bytes; }
    if (g_stats_level > 1) { auto &st = g_stats_name[g_site + " " + e.name]; st.nh2d++; st.bh2d += e.bytes; }
  }
  if (write) e.dirty = true;
}

// Host is about to read [host, host+bytes): download device-newer data.
void wrf_gpu_host_read_c(const void *host, size_t bytes) {
  g_why = "host_read";
  if (g_verbose > 2) { void *bt[4]; int n = backtrace(bt, 4); g_ra = n > 2 ? bt[n - 1] : nullptr; }
  bool any = false;
  for_overlapping((uintptr_t)host, bytes, [&any](uintptr_t h, Entry &e) {
    if (e.dirty) { d2h_entry_async(h, e); any = true; }
  });
  if (any) WRF_HIP_CHECK(hipStreamSynchronize(wrf_gpu_stream()));
}

// A physics dispatcher's argument after its kernel (resident_post 'CALL gpu_release_args'):
// the host may read it (download device-newer data) and, if it is a driver temporary, write or
// free it. Non-persistent mirrors are invalidated (re-uploaded at the next use); persistent grid
// arrays and pinned containers (moist slices) stay device-valid.
static int g_poison = -1;  // WRF_GPU_DEVONLY_POISON=1: NaN-fill host copies of skipped devonly data
void wrf_gpu_release_c(const void *host, size_t bytes) {
  if (!host || bytes == 0) return;
  g_why = "release";
  bool any = false;
  if (g_poison < 0) g_poison = getenv("WRF_GPU_DEVONLY_POISON") ? 1 : 0;
  for_overlapping((uintptr_t)host, host_extent((uintptr_t)host, bytes), [&any](uintptr_t h, Entry &e) {
    if (e.devonly && e.valid) {  // device copy stays authoritative (as in flush_all)
      if (e.dirty && g_poison) memset((void *)h, 0xff, e.bytes);
      return;
    }
    if (e.dirty) { d2h_entry_async(h, e); any = true; }
    if (!e.persist && !e.pinned && !e.keep) e.valid = false;  // keep window: as in flush_all
  });
  if (any) WRF_HIP_CHECK(hipStreamSynchronize(wrf_gpu_stream()));
}

// Host has written [host, host+bytes): the device copy is stale.
void wrf_gpu_host_wrote_c(const void *host, size_t bytes) {
  for_overlapping((uintptr_t)host, bytes, [](uintptr_t h, Entry &e) {
    if (e.dirty)
    {
      fprintf(stderr, "WRF_HIP: warning: host wrote %s while device copy was dirty\n", e.name.c_str());
      if (getenv("WRF_GPU_ABORT_DIRTY")) abort();
    }
    e.valid = false;
    e.dirty = false;
  });
}

// End of residency: download everything device-newer, invalidate all device copies.
static void flush_all() {
  if (g_stats_on) g_stats[g_site].nflush++;
  if (g_poison < 0) g_poison = getenv("WRF_GPU_DEVONLY_POISON") ? 1 : 0;
  g_why = "flush";
  bool any = false;
  for (auto &kv : g_table) {
    Entry &e = kv.second;
    if (e.devonly && e.valid) {
      if (e.dirty && g_poison) memset((void *)kv.first, 0xff, e.bytes);
      continue;  // device copy stays authoritative
    }
    if (e.dirty) { d2h_entry_async(kv.first, e); any = true; }
    if (!e.keep && !e.persist && !e.pinned) e.valid = false;  // pinned: live 4D arrays (check mode verifies)
  }
  if (any) WRF_HIP_CHECK(hipStreamSynchronize(wrf_gpu_stream()));
}
// Compare host and device copies of clean, valid kept/persistent mirrors (debug check that
// host code did not write them behind our back); mismatches are reported and invalidated.
static void check_clean_mirrors(bool keep_only) {
  std::vector<char> buf;
  for (auto &kv : g_table) {
    Entry &e = kv.second;
    if (!(keep_only ? e.keep : e.persist) || !e.valid || e.dirty) continue;
    buf.resize(e.bytes);
    WRF_HIP_CHECK(hipMemcpyAsync(buf.data(), e.dev, e.bytes, hipMemcpyDeviceToHost, wrf_gpu_stream()));
    WRF_HIP_CHECK(hipStreamSynchronize(wrf_gpu_stream()));
    if (memcmp(buf.data(), (void *)kv.first, e.bytes) != 0) {
      size_t nd = 0;
      const float *a = (const float *)buf.data(), *b = (const float *)kv.first;
      for (size_t n = 0; n < e.bytes / 4; ++n) nd += a[n] != b[n];
      fprintf(stderr, "WRF_HIP: ERROR %s mirror %s (%zu B at %p): host changed %zu values "
              "behind the device [site %s]\n", keep_only ? "kept" : "persistent", e.name.c_str(),
              e.bytes, (void *)kv.first, nd, g_site.c_str());
      e.valid = false;  // recover: re-upload the host copy
    }
  }
}
// mode 1 = persist, 2 = devonly (see Entry). Only exact or pinned mirrors.
void wrf_gpu_persist_c(const void *host, size_t bytes, int mode) {
  uintptr_t p = (uintptr_t)host;
  auto it = find_containing(p, host_extent(p, bytes));
  if (it == g_table.end()) return;
  if (!((it->first == p && it->second.req == bytes) || it->second.pinned)) return;
  it->second.persist = true;
  static int no_devonly = -1;  // WRF_GPU_NO_DEVONLY=1: treat mode 2 as 1 (debug)
  if (no_devonly < 0) no_devonly = getenv("WRF_GPU_NO_DEVONLY") ? 1 : 0;
  if (mode == 2 && !no_devonly) it->second.devonly = true;
}
// Host I/O (output_wrf: history/restart) is about to read grid fields: download all
// device-newer data including devonly mirrors; mirrors stay valid.
void wrf_gpu_download_all_c() {
  g_why = "download_all";
  bool any = false;
  for (auto &kv : g_table)
    if (kv.second.dirty) { d2h_entry_async(kv.first, kv.second); any = true; }
  if (any) WRF_HIP_CHECK(hipStreamSynchronize(wrf_gpu_stream()));
}
// Debug (WRF_GPU_KEEP_CHECK=1): verify persistent mirrors at a point where host code may have run.
void wrf_gpu_persist_check_c(const char *site) {
  static int check = -1;
  if (check < 0) check = getenv("WRF_GPU_KEEP_CHECK") ? 1 : 0;
  if (!check) return;
  g_site = site;
  check_clean_mirrors(false);
}

// Keep window: the listed long-lived arrays stay device-valid across host_sync_all flushes
// (their dirty data is still downloaded, so the host can read them). Only for arrays that the
// host code between gpu_keep and gpu_unkeep_all does not write except through dispatchers
// (which report host writes). WRF_GPU_KEEP_CHECK=1 verifies that at unkeep time.
// Host code just applied the same update the device did (e.g. zeroing tendencies) to an
// exact mirror whose host copy was in sync before: device and host agree, nothing to download.
// WRF_GPU_KEEP_CHECK verifies the claim.
void wrf_gpu_clean_c(const void *host, size_t bytes) {
  uintptr_t p = (uintptr_t)host;
  auto it = g_table.find(p);
  if (it == g_table.end() || it->second.req != bytes) return;
  Entry &e = it->second;
  if (!e.valid || !e.dirty) return;
  if (g_keep_check) {
    std::vector<char> buf(e.bytes);
    WRF_HIP_CHECK(hipMemcpyAsync(buf.data(), e.dev, e.bytes, hipMemcpyDeviceToHost, wrf_gpu_stream()));
    WRF_HIP_CHECK(hipStreamSynchronize(wrf_gpu_stream()));
    if (memcmp(buf.data(), host, e.bytes) != 0) {
      fprintf(stderr, "WRF_HIP: ERROR clean %s: host and device differ [site %s]\n",
              e.name.c_str(), g_site.c_str());
      return;  // stays dirty: the flush downloads the device copy
    }
  }
  e.dirty = false;
}
void wrf_gpu_keep_c(const void *host, size_t bytes) {
  uintptr_t p = (uintptr_t)host;
  auto it = find_containing(p, host_extent(p, bytes));
  if (it == g_table.end()) return;  // not mirrored yet: nothing to keep
  if (!((it->first == p && it->second.req == bytes) || it->second.pinned)) return;
  it->second.keep = true;
}
// A caller automatic (solve_em temporary) whose host content is undefined at this point: give
// it a device mirror that counts as valid without uploading the (garbage) host copy. Host code
// that writes it before a kernel reads it must call host_wrote. With WRF_GPU_KEEP_CHECK the
// host copy is uploaded so that later unreported host writes are detected by the checks.
void wrf_gpu_fresh_c(const void *host, size_t bytes, const char *name) {
  if (g_region_depth == 0 || !host || bytes == 0) return;
  uintptr_t p = (uintptr_t)host;
  wrf_gpu_register_c(host, bytes, name);
  auto it = find_containing(p, host_extent(p, bytes));
  if (it == g_table.end() || it->first != p || it->second.req != bytes) return;
  Entry &e = it->second;
  if (e.valid) return;
  if (g_keep_check)
    WRF_HIP_CHECK(hipMemcpyAsync(e.dev, (void *)p, e.bytes, hipMemcpyHostToDevice, wrf_gpu_stream()));
  e.valid = true;
  e.dirty = false;
}
// Upload a sub-range of a valid mirror the host has just written (e.g. one species slice of a
// fresh 4D temporary). Asynchronous: the host range must stay unchanged until the next sync.
void wrf_gpu_upload_c(const void *host, size_t bytes) {
  if (g_region_depth == 0 || !host || bytes == 0) return;
  uintptr_t p = (uintptr_t)host;
  auto it = find_containing(p, bytes);
  if (it == g_table.end() || !it->second.valid) return;  // invalid: next acquire uploads all
  WRF_HIP_CHECK(hipMemcpyAsync((char *)it->second.dev + (p - it->first), host, bytes,
                               hipMemcpyHostToDevice, wrf_gpu_stream()));
  if (g_stats_on) { auto &st = g_stats[g_site]; st.nh2d++; st.bh2d += bytes; }
}
void wrf_gpu_unkeep_all_c() {
  static int check = -1;
  if (check < 0) check = getenv("WRF_GPU_KEEP_CHECK") ? 1 : 0;
  if (check) { check_clean_mirrors(true); check_clean_mirrors(false); }
  for (auto &kv : g_table) kv.second.keep = false;
}
// bit0: device copy valid, bit1: device copy dirty (newer than host); 0 if no mirror
int wrf_gpu_entry_state_c(const void *host) {
  auto it = find_containing((uintptr_t)host, 1);
  if (it == g_table.end()) return 0;
  return (it->second.valid ? 1 : 0) | (it->second.dirty ? 2 : 0);
}
void wrf_gpu_region_begin_c() { ++g_region_depth; }

// Pin a long-lived host array (whole 4D scalar arrays): any smaller mirrors inside it are
// absorbed (dirty data downloaded first) and later sub-range registrations reuse it.
void wrf_gpu_pin_c(const void *host, size_t bytes, const char *name) {
  wrf_gpu_register_c(host, bytes, name);
  auto it = find_containing((uintptr_t)host, bytes);
  if (it != g_table.end()) it->second.pinned = true;
}

// Host code that may touch any field (e.g. physics drivers taking the whole grid) is about
// to run inside a residency region: download all device-newer data, invalidate all mirrors.
void wrf_gpu_host_sync_all_c() { flush_all(); }
// Experiment/debug: WRF_GPU_SKIP_SYNC=site1,site2 skips those host_sync_all sites (dirty data
// stays on the device until a release/flush); with WRF_GPU_DEVONLY_POISON=1 the host copies of
// the skipped dirty mirrors are NaN-filled so host code reading them shows up as NaNs.
void wrf_gpu_host_sync_all_at_c(const char *site) {
  g_site = site;
  static std::string skip = getenv("WRF_GPU_SKIP_SYNC") ? "," + std::string(getenv("WRF_GPU_SKIP_SYNC")) + "," : "";
  if (!skip.empty() && skip.find("," + g_site + ",") != std::string::npos) {
    if (g_poison < 0) g_poison = getenv("WRF_GPU_DEVONLY_POISON") ? 1 : 0;
    if (g_poison)
      for (auto &kv : g_table)
        if (kv.second.valid && kv.second.dirty) memset((void *)kv.first, 0xff, kv.second.bytes);
    return;
  }
  flush_all();
}
void wrf_gpu_region_end_c() {
  if (g_region_depth > 0 && --g_region_depth == 0) {
    if (g_stats_on && g_site.rfind("region_end", 0) != 0) g_site = "region_end<" + g_site;
    flush_all();
    // pins are per outermost region (some pinned arrays are stack temporaries of solve_em)
    for (auto &kv : g_table) kv.second.pinned = kv.second.keep = false;
  }
}
// End of the RK-step region with deferred download: persistent (grid) mirrors that are
// device-dirty stay dirty and valid (downloaded later by a host_read, a flush, output
// (download_all) or input (invalidate_all)); everything else is flushed as in region_end.
// Only safe when the host code between here and the next flush does not read those arrays
// directly (WRF_GPU_DEVONLY_POISON=1 NaN-fills the deferred host copies to check this).
void wrf_gpu_region_end_defer_c() {
  if (g_region_depth > 0 && --g_region_depth == 0) {
    if (g_stats_on && g_site.rfind("region_end", 0) != 0) g_site = "region_end<" + g_site;
    if (g_stats_on) g_stats[g_site].nflush++;
    if (g_poison < 0) g_poison = getenv("WRF_GPU_DEVONLY_POISON") ? 1 : 0;
    g_why = "flush";
    bool any = false;
    for (auto &kv : g_table) {
      Entry &e = kv.second;
      // devonly mirrors and persistent mirrors whose (first-acquirer) name is in the allowlist
      // stay device-dirty; other persistent mirrors (small 2D fields the part1 host driver
      // glue reads) are downloaded. WRF_GPU_DEFER_NAMES overrides.
      static const std::string names = "," + std::string(getenv("WRF_GPU_DEFER_NAMES") ? getenv("WRF_GPU_DEFER_NAMES") :
          "moist,dat,tendency,w,h_diabatic,qv_diabatic,qc_diabatic,uam,vam,wwam,z,z_at_w,zy,dz8w,p8w,"
          "pi_phy,t8w,th_phy,th_phy_m_t0,rthraten,re_cloud,re_ice,re_snow") + ",";
      if (e.valid && (e.devonly || (e.persist && names.find("," + e.name + ",") != std::string::npos))) {
        if (e.dirty && g_poison) memset((void *)kv.first, 0xff, e.bytes);
        continue;
      }
      if (e.dirty) { d2h_entry_async(kv.first, e); any = true; }
      if (!e.keep && !e.persist && !e.pinned) e.valid = false;
    }
    if (any) WRF_HIP_CHECK(hipStreamSynchronize(wrf_gpu_stream()));
    for (auto &kv : g_table) kv.second.pinned = kv.second.keep = false;
  }
}
// A single resident-mode kernel call outside any region behaves as its own region.
void wrf_gpu_call_end_c() {
  if (g_region_depth == 0) { if (g_stats_on && g_site.rfind("callend", 0) != 0) g_site = "callend<" + g_site; flush_all(); }
}
// Host code rewrote grid fields wholesale (input_wrf: boundary / aux input): download any
// device-newer data, then invalidate every mirror including persistent ones.
void wrf_gpu_invalidate_all_c() {
  bool any = false;
  for (auto &kv : g_table) {
    Entry &e = kv.second;
    if (e.dirty) { d2h_entry_async(kv.first, e); any = true; }
    e.valid = false;
  }
  if (any) WRF_HIP_CHECK(hipStreamSynchronize(wrf_gpu_stream()));
}
int wrf_gpu_region_depth_c() { return g_region_depth; }

// A host temporary (automatic array) is about to die: download device-newer data and drop
// every mirror inside [host, host+bytes), so no later flush writes into freed memory and no
// later array at the same address reuses a stale "valid" mirror.
static void forget_impl(const void *host, size_t bytes, bool download);
void wrf_gpu_forget_c(const void *host, size_t bytes) { forget_impl(host, bytes, true); }
// As forget, but the host copy is dead too: device-newer data is discarded, not downloaded.
void wrf_gpu_drop_c(const void *host, size_t bytes) { forget_impl(host, bytes, false); }
static void forget_impl(const void *host, size_t bytes, bool download) {
  uintptr_t p = (uintptr_t)host;
  auto it = g_table.lower_bound(p);
  if (it != g_table.begin()) {
    auto pr = std::prev(it);
    if (pr->first + pr->second.bytes > p) it = pr;
  }
  while (it != g_table.end() && it->first < p + bytes) {
    auto nx = std::next(it);
    if (it->first >= p && it->first + it->second.bytes <= p + bytes) {
      free_entry(it, download);  // downloads first if dirty (forget)
    } else if (it->second.pinned || it->second.dirty) {
      fprintf(stderr, "WRF_HIP: ERROR forget [%p,+%zu) only partially covers live mirror %s\n", host,
              bytes, it->second.name.c_str());
    } else {
      free_entry(it);  // stale mirror of a dead array that overlaps the dying temporary
    }
    it = nx;
  }
}

}  // extern "C"
