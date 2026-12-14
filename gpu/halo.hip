// halo.hip -- device-side packing/unpacking of RSL_LITE halo boxes (resident mode).
// Called from the F_PACK/F_UNPACK wrappers in external/RSL_LITE/rsl_hip_hooks.h.
// WRF memory order XZY (=5): a packed box is the (i,k,j) sub-box in Fortran order.
// Indices arrive exactly as RSL_LITE passes them to F_PACK (0-based, all shifted alike).
#include "wrf_gpu.h"
#include <map>
#include <set>
#include <cstdlib>
#include <cstdio>
#include <vector>
#include <algorithm>

extern "C" int wrf_gpu_entry_state_c(const void *host);
extern "C" void wrf_gpu_host_read_c(const void *host, size_t bytes);
extern "C" void wrf_gpu_host_wrote_c(const void *host, size_t bytes);  // device_state.hip: bit0 valid, bit1 dirty

namespace {
struct Box {
  int js, je, ks, ke, is, ie, ims, ni, nk, jms, kms;
  int xyz, nj;  // xyz: memory order XYZ (i,j,k) and pack order k,j,i; else XZY (i,k,j) / j,k,i
  __host__ __device__ long n() const { return (long)(je - js + 1) * (ke - ks + 1) * (ie - is + 1); }
  __device__ long off(long p) const {
    int nbi = ie - is + 1;
    int i = is + p % nbi;
    if (xyz) {
      int nbj = je - js + 1;
      int j = js + (p / nbi) % nbj, k = ks + p / ((long)nbi * nbj);
      return (long)(i - ims) + (long)(j - jms) * ni + (long)(k - kms) * ni * nj;
    }
    int nbk = ke - ks + 1;
    int k = ks + (p / nbi) % nbk, j = js + p / ((long)nbi * nbk);
    return (long)(i - ims) + (long)(k - kms) * ni + (long)(j - jms) * ni * nk;
  }
};

template <class T>
__global__ void k_gather(const T *f, T *buf, Box b) {
  long p = blockIdx.x * (long)blockDim.x + threadIdx.x;
  if (p >= b.n()) return;
  buf[p] = f[b.off(p)];
}
template <class T>
__global__ void k_scatter(const T *buf, T *f, Box b) {
  long p = blockIdx.x * (long)blockDim.x + threadIdx.x;
  if (p >= b.n()) return;
  f[b.off(p)] = buf[p];
}

Box make_box(int js, int je, int ks, int ke, int is, int ie, int jms, int jme, int kms, int kme,
             int ims, int ime, int mo) {
  Box b{js, je, ks, ke, is, ie, ims, ime - ims + 1, kme - kms + 1, jms, kms, mo == 1, jme - jms + 1};
  return b;
}
const int kStageSlot = 63;

// Device mirrors of RSL_LITE per-neighbor message buffers (set by wrf_gpu_halo_buf_c from
// RSL_LITE_PACK). Packs gather into the mirror and only record the byte range; the ranges are
// copied to the host buffer in one go at the next exchange (wrf_gpu_halo_exch_c). Unpacks load
// the whole received buffer once per exchange and scatter from the mirror.
struct Stage {
  char *dev = nullptr;
  size_t cap = 0;
  std::vector<std::pair<size_t, size_t>> ranges;  // pending device->host [off, off+len)
  unsigned loaded = 0;                             // exchange generation loaded to the device
  std::vector<std::pair<size_t, size_t>> hranges;  // GPU-aware: host-packed ranges to upload
  unsigned hloaded = 0;                            // GPU-aware: generation downloaded to host
};
std::map<char *, Stage> g_stages;

// Modes (read once): legacy = pageable buffers, one kernel per box, host
// unpack always). Default: pinned RSL buffers + fused (batched) gather/scatter launches, host
// unpack skipped for device-dirty fields. WRF_GPU_HALO_NOFUSE=1: pinned but one kernel per box.
std::set<void *> g_pinned;
int g_mode_init = 0;
bool g_legacy = false, g_fuse = true;
// GPU-aware MPI (default; WRF_GPU_HALO_GPUAWARE=0 disables; needs MPICH_GPU_SUPPORT_ENABLED=1 + GTL): RSL_LITE_EXCH
// passes the device stage buffers to MPI; gathers also from valid (non-dirty) mirrors, host
// packed ranges are uploaded, received buffers are downloaded only when a host unpack needs them.
bool g_aware = false;
void init_mode() {
  if (g_mode_init) return;
  g_mode_init = 1;
  g_legacy = getenv("WRF_GPU_HALO_LEGACY") != nullptr;
  g_fuse = !g_legacy && getenv("WRF_GPU_HALO_NOFUSE") == nullptr;
  const char *a = getenv("WRF_GPU_HALO_GPUAWARE"), *m = getenv("MPICH_GPU_SUPPORT_ENABLED");
  bool want = !(a && a[0] == '0');   // default on; =0 disables
  bool gtl = m && m[0] == '1';
  g_aware = want && gtl && g_fuse;
  if (a && a[0] == '1' && !g_aware)
    fprintf(stderr, "WRF_GPU_HALO_GPUAWARE ignored (MPICH_GPU_SUPPORT_ENABLED=%s, fuse=%d)\n", m ? m : "unset", (int)g_fuse);
}

// Fused launches: descriptors passed by value as kernel arguments (no table upload).
struct Desc {
  const char *src;
  char *dst;
  Box b;
  int ts;     // 4 or 8
  int gath;   // 1: dst[p] = src[off(p)] (gather); 0: dst[off(p)] = src[p] (scatter)
};
const int kMaxDesc = 40;
struct DescSet { Desc d[kMaxDesc]; };
__global__ void k_halo_batch(DescSet s) {
  const Desc &d = s.d[blockIdx.y];
  long n = d.b.n();
  for (long p = blockIdx.x * (long)blockDim.x + threadIdx.x; p < n; p += (long)gridDim.x * blockDim.x) {
    long o = d.b.off(p);
    long si = d.gath ? o : p, di = d.gath ? p : o;
    if (d.ts == 8) ((unsigned long long *)d.dst)[di] = ((const unsigned long long *)d.src)[si];
    else ((unsigned int *)d.dst)[di] = ((const unsigned int *)d.src)[si];
  }
}
std::vector<Desc> g_pend;   // deferred boxes, launched in order (gathers and scatters never mixed
int g_pend_gath = -1;       // in one launch: kind change flushes first)
extern "C" void (*wrf_gpu_stream_hook)();
extern "C" hipStream_t wrf_gpu_stream();
void launch_pending();
void hook() { launch_pending(); }
void launch_pending() {
  if (g_pend.empty()) return;
  wrf_gpu_stream_hook = nullptr;
  hipStream_t s = wrf_gpu_stream();
  for (size_t a = 0; a < g_pend.size(); a += kMaxDesc) {
    size_t m = std::min((size_t)kMaxDesc, g_pend.size() - a);
    DescSet ds;
    long nmax = 0;
    for (size_t i = 0; i < m; ++i) { ds.d[i] = g_pend[a + i]; nmax = std::max(nmax, ds.d[i].b.n()); }
    unsigned gx = (unsigned)std::min<long>((nmax + 255) / 256, 64);
    hipLaunchKernelGGL(k_halo_batch, dim3(gx, (unsigned)m), dim3(256), 0, s, ds);
    WRF_HIP_CHECK(hipGetLastError());
  }
  g_pend.clear();
  g_pend_gath = -1;
}
void defer(const void *src, void *dst, const Box &b, int ts, int gath) {
  if (g_pend_gath != -1 && g_pend_gath != gath) launch_pending();
  g_pend.push_back(Desc{(const char *)src, (char *)dst, b, ts, gath});
  g_pend_gath = gath;
  wrf_gpu_stream_hook = hook;
}
char *g_cur = nullptr;
size_t g_cur_size = 0;
unsigned g_gen = 1;

void flush_stage(char *host, Stage &st) {
  if (st.ranges.empty()) return;
  std::sort(st.ranges.begin(), st.ranges.end());
  size_t a = st.ranges[0].first, b = st.ranges[0].second;
  auto put = [&](size_t x, size_t y) {
    WRF_HIP_CHECK(hipMemcpyAsync(host + x, st.dev + x, y - x, hipMemcpyDeviceToHost, wrf_gpu_stream()));
  };
  for (size_t n = 1; n < st.ranges.size(); ++n) {
    if (st.ranges[n].first <= b) b = std::max(b, st.ranges[n].second);
    else { put(a, b); a = st.ranges[n].first; b = st.ranges[n].second; }
  }
  put(a, b);
  st.ranges.clear();
}
// GPU-aware exchange start: upload host-packed ranges of all send stages
void upload_hranges() {
  for (auto &kv : g_stages) {
    Stage &st = kv.second;
    if (st.hranges.empty()) continue;
    std::sort(st.hranges.begin(), st.hranges.end());
    size_t a = st.hranges[0].first, b = st.hranges[0].second;
    auto put = [&](size_t x, size_t y) {
      WRF_HIP_CHECK(hipMemcpyAsync(st.dev + x, kv.first + x, y - x, hipMemcpyHostToDevice, wrf_gpu_stream()));
    };
    for (size_t n = 1; n < st.hranges.size(); ++n) {
      if (st.hranges[n].first <= b) b = std::max(b, st.hranges[n].second);
      else { put(a, b); a = st.hranges[n].first; b = st.hranges[n].second; }
    }
    put(a, b);
    st.hranges.clear();
  }
}
// GPU-aware: the host unpack of the current buffer needs the received message on the host
void need_host_msg(Stage *bs) {
  if (!g_aware || !bs || bs->loaded != g_gen || bs->hloaded == g_gen) return;
  launch_pending();
  WRF_HIP_CHECK(hipMemcpyAsync(g_cur, bs->dev, g_cur_size, hipMemcpyDeviceToHost, wrf_gpu_stream()));
  WRF_HIP_CHECK(hipStreamSynchronize(wrf_gpu_stream()));
  bs->hloaded = g_gen;
}
// Stage of the current RSL buffer if [p, p+len) lies inside it, else nullptr
Stage *cur_stage(const void *p, size_t len) {
  if (!g_cur || (const char *)p < g_cur || (const char *)p + len > g_cur + g_cur_size) return nullptr;
  return &g_stages[g_cur];
}
}  // namespace

extern "C" {

// RSL_LITE_PACK is about to pack into / unpack from the message buffer [p, p+size).
void wrf_gpu_halo_buf_c(char *p, int size) {
  g_cur = p;
  g_cur_size = size > 0 ? (size_t)size : 0;
  if (!p || g_cur_size == 0) { g_cur = nullptr; return; }
  Stage &st = g_stages[p];
  if (st.cap < g_cur_size) {
    launch_pending();
    flush_stage(p, st);
    WRF_HIP_CHECK(hipStreamSynchronize(wrf_gpu_stream()));
    if (st.dev) WRF_HIP_CHECK(hipFree(st.dev));
    WRF_HIP_CHECK(hipMalloc(&st.dev, g_cur_size));
    st.cap = g_cur_size;
    st.loaded = 0;
  }
}
// Start of an exchange: complete pending pack copies (MPI sends the host buffers) and make sure
// earlier unpack uploads are done before the receive buffers are overwritten.
void wrf_gpu_halo_exch_c() {
  launch_pending();
  init_mode();
  if (g_aware) upload_hranges();
  for (auto &kv : g_stages) flush_stage(kv.first, kv.second);
  WRF_HIP_CHECK(hipStreamSynchronize(wrf_gpu_stream()));
  ++g_gen;
  g_cur = nullptr;
}

// Returns 1 if the box was packed from the device (field mirror is device-dirty), else 0
// (caller packs on the host).
int wrf_gpu_halo_pack_c(int ts, const void *field, void *out, int mo, int js, int je, int ks,
                        int ke, int is, int ie, int jms, int jme, int kms, int kme, int ims,
                        int ime, int *curs) {
  init_mode();
  if (g_aware) {
    Box b = make_box(js, je, ks, ke, is, ie, jms, jme, kms, kme, ims, ime, mo);
    long n = b.n();
    if (n <= 0) return 0;
    Stage *bs = cur_stage(out, (size_t)n * ts);
    size_t off = (char *)out - g_cur;
    if (bs) {
      int st = wrf_gpu_entry_state_c(field);
      if ((st & 1) && (mo == 5 || mo == 1) && (ts == 4 || ts == 8)) {
        defer(wrf_gpu_dev_c(field), bs->dev + off, b, ts, 1);
        *curs = (int)n;
        return 1;
      }
      if (st & 2) wrf_gpu_host_read_c(field, 1);
      bs->hranges.push_back({off, off + (size_t)n * ts});   // host pack, uploaded at exchange
      return 0;
    }
    // not staged (should not happen): fall through to the normal path
  }
  if ((wrf_gpu_entry_state_c(field) & 2) == 0) return 0;
  if ((mo != 5 && mo != 1) || (ts != 4 && ts != 8)) {  // layout not handled on the device: host pack
    wrf_gpu_host_read_c(field, 1);         // downloads the (dirty) mirror containing field
    return 0;
  }
  Box b = make_box(js, je, ks, ke, is, ie, jms, jme, kms, kme, ims, ime, mo);
  long n = b.n();
  if (n <= 0) return 0;
  Stage *bs = cur_stage(out, (size_t)n * ts);
  void *stage = bs ? (void *)(bs->dev + ((char *)out - g_cur)) : wrf_gpu_scratch(kStageSlot, (size_t)n * ts);
  init_mode();
  if (bs && g_fuse) {
    defer(wrf_gpu_dev_c(field), stage, b, ts, 1);
    size_t off = (char *)out - g_cur;
    bs->ranges.push_back({off, off + (size_t)n * ts});
    *curs = (int)n;
    return 1;
  }
  dim3 g((n + 255) / 256), blk(256);
  if (ts == 4)
    hipLaunchKernelGGL(k_gather<unsigned int>, g, blk, 0, wrf_gpu_stream(),
                       (const unsigned int *)wrf_gpu_dev_c(field), (unsigned int *)stage, b);
  else
    hipLaunchKernelGGL(k_gather<unsigned long long>, g, blk, 0, wrf_gpu_stream(),
                       (const unsigned long long *)wrf_gpu_dev_c(field), (unsigned long long *)stage, b);
  WRF_HIP_CHECK(hipGetLastError());
  if (bs) {
    size_t off = (char *)out - g_cur;
    bs->ranges.push_back({off, off + (size_t)n * ts});
  } else {
    WRF_HIP_CHECK(hipMemcpyAsync(out, stage, (size_t)n * ts, hipMemcpyDeviceToHost, wrf_gpu_stream()));
    WRF_HIP_CHECK(hipStreamSynchronize(wrf_gpu_stream()));
  }
  *curs = (int)n;
  return 1;
}

// After the host unpack: if the field has a valid device mirror, update its halo box too.
void wrf_gpu_halo_unpack_c(int ts, const void *in, void *field, int mo, int js, int je, int ks,
                           int ke, int is, int ie, int jms, int jme, int kms, int kme, int ims,
                           int ime) {
  if ((wrf_gpu_entry_state_c(field) & 1) == 0) return;
  if ((mo != 5 && mo != 1) || (ts != 4 && ts != 8)) {  // host unpack only: device copy now stale
    wrf_gpu_host_wrote_c(field, 1);
    return;
  }
  Box b = make_box(js, je, ks, ke, is, ie, jms, jme, kms, kme, ims, ime, mo);
  long n = b.n();
  if (n <= 0) return;
  Stage *bs = cur_stage(in, (size_t)n * ts);
  void *stage;
  if (bs) {
    if (bs->loaded != g_gen) {   // (GPU-aware: received into bs->dev, loaded set at exchange)
      WRF_HIP_CHECK(hipMemcpyAsync(bs->dev, g_cur, g_cur_size, hipMemcpyHostToDevice, wrf_gpu_stream()));
      bs->loaded = g_gen;
    }
    stage = bs->dev + ((const char *)in - g_cur);
  } else {
    stage = wrf_gpu_scratch(kStageSlot, (size_t)n * ts);
    WRF_HIP_CHECK(hipMemcpyAsync(stage, in, (size_t)n * ts, hipMemcpyHostToDevice, wrf_gpu_stream()));
  }
  if (bs && g_fuse) {
    defer(stage, wrf_gpu_dev_c(field), b, ts, 0);
    return;
  }
  dim3 g((n + 255) / 256), blk(256);
  if (ts == 4)
    hipLaunchKernelGGL(k_scatter<unsigned int>, g, blk, 0, wrf_gpu_stream(), (const unsigned int *)stage,
                       (unsigned int *)wrf_gpu_dev_c(field), b);
  else
    hipLaunchKernelGGL(k_scatter<unsigned long long>, g, blk, 0, wrf_gpu_stream(),
                       (const unsigned long long *)stage, (unsigned long long *)wrf_gpu_dev_c(field), b);
  WRF_HIP_CHECK(hipGetLastError());
  // without a buffer mirror the host buffer is reused by the next unpack: wait for the copy
  if (!bs) WRF_HIP_CHECK(hipStreamSynchronize(wrf_gpu_stream()));
}

// Host unpack needed? 0 when the field mirror is device-dirty (host copy stale anyway; the
// download replaces it) and the box is staged; legacy mode always unpacks on the host.
int wrf_gpu_halo_host_unpack_c(const void *in, const void *field, int ts, int mo) {
  init_mode();
  Stage *bs = cur_stage(in, 1);
  if (g_legacy || (mo != 5 && mo != 1) || (ts != 4 && ts != 8) ||
      (wrf_gpu_entry_state_c(field) & 2) == 0 || !bs) {
    need_host_msg(bs);
    return 1;
  }
  return 0;
}

// GPU-aware MPI: buffer pointer to hand to MPI for RSL message buffer host[0..bytes) (cap = full
// buffer size). Returns the device stage (send: pending gathers launched, host-packed ranges
// uploaded; recv: allocated, marked loaded) or host when GPU-aware mode is off. Called after
// wrf_gpu_halo_exch_c (which synchronizes the stream).
int wrf_gpu_halo_aware_c(void) { init_mode(); return g_aware ? 1 : 0; }
void *wrf_gpu_halo_mpi_buf_c(char *host, int cap, int recv) {
  init_mode();
  if (!g_aware || !host || cap <= 0) return host;
  Stage &st = g_stages[host];
  if (recv) {
    if (st.cap < (size_t)cap) {
      if (st.dev) WRF_HIP_CHECK(hipFree(st.dev));
      WRF_HIP_CHECK(hipMalloc(&st.dev, cap));
      st.cap = cap;
    }
    st.loaded = g_gen;
    return st.dev;
  }
  if (!st.dev) return host;   // nothing was packed through the hooks
  return st.dev;
}


// RSL message buffers (buf_for_proc.c): pinned host memory so the staging copies are async.
void *wrf_gpu_rsl_alloc_c(size_t bytes) {
  init_mode();
  void *p = nullptr;
  if (!g_legacy && hipHostMalloc(&p, bytes, hipHostMallocDefault) == hipSuccess && p) {
    g_pinned.insert(p);
    return p;
  }
  (void)hipGetLastError();
  return malloc(bytes);
}
void wrf_gpu_rsl_free_c(void *p) {
  if (!p) return;
  launch_pending();
  WRF_HIP_CHECK(hipStreamSynchronize(wrf_gpu_stream()));  // pending copies from/to p
  auto it = g_stages.find((char *)p);
  if (it != g_stages.end()) {
    if (it->second.dev) WRF_HIP_CHECK(hipFree(it->second.dev));
    g_stages.erase(it);
  }
  if (g_cur == (char *)p) g_cur = nullptr;
  if (g_pinned.erase(p)) WRF_HIP_CHECK(hipHostFree(p));
  else free(p);
}

}  // extern "C"
