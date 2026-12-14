/* WRF HIP port: device-aware halo packing (included after rsl_lite.h when WRF_HIP is set).
   F_PACK: if the field's device mirror is newer than the host copy, the box is gathered on
   the GPU and only its bytes are copied into the MPI buffer. F_UNPACK: the host unpack runs
   as usual and, if the field has a valid device mirror, the box is also scattered there.
   Implemented in gpu/halo.hip. */
#ifdef WRF_HIP
extern int wrf_gpu_halo_pack_c(int ts, const void *field, void *out, int mo, int js, int je, int ks,
                               int ke, int is, int ie, int jms, int jme, int kms, int kme, int ims,
                               int ime, int *curs);
extern void wrf_gpu_halo_unpack_c(int ts, const void *in, void *field, int mo, int js, int je, int ks,
                                  int ke, int is, int ie, int jms, int jme, int kms, int kme, int ims,
                                  int ime);
#define WRF_HIP_PACK_ARGS int* mo, int* js, int* je, int* ks, int* ke, int* is, int* ie, int* jms, int* jme, int* kms, int* kme, int* ims, int* ime, int* curs
#define WRF_HIP_PACK_FWD mo, js, je, ks, ke, is, ie, jms, jme, kms, kme, ims, ime, curs
#define WRF_HIP_PACK_VAL *mo, *js, *je, *ks, *ke, *is, *ie, *jms, *jme, *kms, *kme, *ims, *ime
static void wrf_hip_pack_int (int *in, int *out, WRF_HIP_PACK_ARGS) {
  if (!wrf_gpu_halo_pack_c(4, in, out, WRF_HIP_PACK_VAL, curs)) F_PACK_INT(in, out, WRF_HIP_PACK_FWD); }
static void wrf_hip_pack_lint (long *in, long *out, WRF_HIP_PACK_ARGS) {
  if (!wrf_gpu_halo_pack_c(8, in, out, WRF_HIP_PACK_VAL, curs)) F_PACK_LINT(in, out, WRF_HIP_PACK_FWD); }
extern int wrf_gpu_halo_host_unpack_c(const void *in, const void *field, int ts, int mo);
#define WRF_HIP_BOXN ((*je-*js+1)*(*ke-*ks+1)*(*ie-*is+1))
static void wrf_hip_unpack_int (int *in, int *out, WRF_HIP_PACK_ARGS) {
  if (wrf_gpu_halo_host_unpack_c(in, out, 4, *mo)) F_UNPACK_INT(in, out, WRF_HIP_PACK_FWD); else *curs = WRF_HIP_BOXN; wrf_gpu_halo_unpack_c(4, in, out, WRF_HIP_PACK_VAL); }
static void wrf_hip_unpack_lint (long *in, long *out, WRF_HIP_PACK_ARGS) {
  if (wrf_gpu_halo_host_unpack_c(in, out, 8, *mo)) F_UNPACK_LINT(in, out, WRF_HIP_PACK_FWD); else *curs = WRF_HIP_BOXN; wrf_gpu_halo_unpack_c(8, in, out, WRF_HIP_PACK_VAL); }
#undef F_PACK_INT
#undef F_PACK_LINT
#undef F_UNPACK_INT
#undef F_UNPACK_LINT
#define F_PACK_INT wrf_hip_pack_int
#define F_PACK_LINT wrf_hip_pack_lint
#define F_UNPACK_INT wrf_hip_unpack_int
#define F_UNPACK_LINT wrf_hip_unpack_lint
#endif
