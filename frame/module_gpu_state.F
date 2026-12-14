!WRF:DRIVER_LAYER:UTIL
!
! module_gpu_state: Fortran side of the WRF HIP port (AMD MI250X).
!
! Modes (env WRF_GPU_MODE):
!   off       CPU only (default)
!   shadow    each enabled kernel: inputs copied host->device, HIP kernel and CPU code both
!             run, outputs compared; CPU result stays authoritative. For validation.
!   resident  HIP kernels only; state lives on the device (host synced only for I/O).
! Env WRF_GPU_KERNELS: comma-separated kernel names, or "all" (default "all").
! Env WRF_GPU_TOL: relative tolerance for shadow comparisons (default 1e-5).
!
! Arrays are passed as assumed-size a(*) plus an element count, so callers can hand in any
! explicit-shape dummy (or a section start, e.g. moist(ims,kms,jms,P_QV)) without copies.
!
MODULE module_gpu_state
#ifdef WRF_HIP
   USE, INTRINSIC :: iso_c_binding
   IMPLICIT NONE
   PRIVATE

   INTEGER, PARAMETER, PUBLIC :: GPU_OFF = 0, GPU_SHADOW = 1, GPU_RESIDENT = 2
   INTEGER, PUBLIC, SAVE :: wrf_gpu_mode = GPU_OFF

   ! must match struct wrf_dims in gpu/wrf_gpu.h
   TYPE, BIND(C), PUBLIC :: gpu_dims
      INTEGER(c_int) :: ids, ide, jds, jde, kds, kde
      INTEGER(c_int) :: ims, ime, jms, jme, kms, kme
      INTEGER(c_int) :: its, ite, jts, jte, kts, kte
   END TYPE gpu_dims

   PUBLIC :: wrf_gpu_init, wrf_gpu_finalize, gpu_kernel_on, gpu_dims_set
   ! type-specific (not generic): generic resolution would forbid rank-N actuals for a(*)
   PUBLIC :: gpu_map_r, gpu_map_i, gpu_in_r, gpu_in_i, gpu_out_r, gpu_out_i
   PUBLIC :: gpu_sync, gpu_check2, gpu_check3, gpu_check1, gpu_total_failures
   ! resident-mode coherence
   PUBLIC :: gpu_acquire_r, gpu_acquire_i, gpu_host_read_r, gpu_host_read_i
   PUBLIC :: gpu_host_wrote_r, gpu_host_wrote_i, gpu_region_begin, gpu_region_end, gpu_call_end
   PUBLIC :: gpu_clean_r
   PUBLIC :: gpu_host_read_c_ptr, gpu_host_wrote_c_ptr, gpu_pin_r, gpu_host_sync_all, gpu_site, gpu_drop_r
   PUBLIC :: gpu_forget_r, gpu_keep_r, gpu_unkeep_all, gpu_fresh_r, gpu_upload_r
   PUBLIC :: gpu_persist_r, gpu_persist_check, gpu_io_host_read, gpu_io_host_wrote, gpu_invalidate_all, gpu_release_r, gpu_release_i, gpu_download_all
   PUBLIC :: gpu_region_end_defer, gpu_defer_diag

   CHARACTER(LEN=2048), SAVE :: kernel_list = 'all'
   REAL, SAVE :: check_tol = 1.0e-5
   REAL, SAVE :: check_atol = 0.0     ! absolute tolerance (env WRF_GPU_ATOL)
   INTEGER, SAVE :: my_rank = 0

   ! per-kernel/field shadow statistics
   INTEGER, PARAMETER :: max_stats = 512
   INTEGER, SAVE :: nstats = 0
   CHARACTER(LEN=64), SAVE :: st_name(max_stats)
   INTEGER, SAVE :: st_calls(max_stats) = 0, st_fail(max_stats) = 0
   REAL, SAVE :: st_worst(max_stats) = 0.

   INTERFACE
      SUBROUTINE wrf_gpu_init_c(rank) BIND(C, NAME='wrf_gpu_init_c')
         IMPORT :: c_int
         INTEGER(c_int), VALUE :: rank
      END SUBROUTINE
      SUBROUTINE wrf_gpu_finalize_c() BIND(C, NAME='wrf_gpu_finalize_c')
      END SUBROUTINE
      SUBROUTINE wrf_gpu_report_c(rank) BIND(C, NAME='wrf_gpu_report_c')
         IMPORT :: c_int
         INTEGER(c_int), VALUE :: rank
      END SUBROUTINE
      INTEGER(c_int) FUNCTION wrf_gpu_register_c(h, nbytes, name) BIND(C, NAME='wrf_gpu_register_c')
         IMPORT :: c_ptr, c_size_t, c_int, c_char
         TYPE(c_ptr), VALUE :: h
         INTEGER(c_size_t), VALUE :: nbytes
         CHARACTER(KIND=c_char) :: name(*)
      END FUNCTION
      SUBROUTINE wrf_gpu_h2d_c(h, nbytes) BIND(C, NAME='wrf_gpu_h2d_c')
         IMPORT :: c_ptr, c_size_t
         TYPE(c_ptr), VALUE :: h
         INTEGER(c_size_t), VALUE :: nbytes
      END SUBROUTINE
      SUBROUTINE wrf_gpu_d2h_c(h, nbytes) BIND(C, NAME='wrf_gpu_d2h_c')
         IMPORT :: c_ptr, c_size_t
         TYPE(c_ptr), VALUE :: h
         INTEGER(c_size_t), VALUE :: nbytes
      END SUBROUTINE
      SUBROUTINE wrf_gpu_d2h_into_c(h, dst, nbytes) BIND(C, NAME='wrf_gpu_d2h_into_c')
         IMPORT :: c_ptr, c_size_t
         TYPE(c_ptr), VALUE :: h, dst
         INTEGER(c_size_t), VALUE :: nbytes
      END SUBROUTINE
      SUBROUTINE wrf_gpu_sync_c() BIND(C, NAME='wrf_gpu_sync_c')
      END SUBROUTINE
      SUBROUTINE wrf_gpu_acquire_c(h, nbytes, name, write) BIND(C, NAME='wrf_gpu_acquire_c')
         IMPORT :: c_ptr, c_size_t, c_int, c_char
         TYPE(c_ptr), VALUE :: h
         INTEGER(c_size_t), VALUE :: nbytes
         CHARACTER(KIND=c_char) :: name(*)
         INTEGER(c_int), VALUE :: write
      END SUBROUTINE
      SUBROUTINE wrf_gpu_host_read_c(h, nbytes) BIND(C, NAME='wrf_gpu_host_read_c')
         IMPORT :: c_ptr, c_size_t
         TYPE(c_ptr), VALUE :: h
         INTEGER(c_size_t), VALUE :: nbytes
      END SUBROUTINE
      SUBROUTINE wrf_gpu_release_c(h, nbytes) BIND(C, NAME='wrf_gpu_release_c')
         IMPORT :: c_ptr, c_size_t
         TYPE(c_ptr), VALUE :: h
         INTEGER(c_size_t), VALUE :: nbytes
      END SUBROUTINE
      SUBROUTINE wrf_gpu_host_wrote_c(h, nbytes) BIND(C, NAME='wrf_gpu_host_wrote_c')
         IMPORT :: c_ptr, c_size_t
         TYPE(c_ptr), VALUE :: h
         INTEGER(c_size_t), VALUE :: nbytes
      END SUBROUTINE
      SUBROUTINE wrf_gpu_region_begin_c() BIND(C, NAME='wrf_gpu_region_begin_c')
      END SUBROUTINE
      SUBROUTINE wrf_gpu_region_end_c() BIND(C, NAME='wrf_gpu_region_end_c')
      END SUBROUTINE
      SUBROUTINE wrf_gpu_call_end_c() BIND(C, NAME='wrf_gpu_call_end_c')
      END SUBROUTINE
      SUBROUTINE wrf_gpu_pin_c(h, nbytes, name) BIND(C, NAME='wrf_gpu_pin_c')
         IMPORT :: c_ptr, c_size_t, c_char
         TYPE(c_ptr), VALUE :: h
         INTEGER(c_size_t), VALUE :: nbytes
         CHARACTER(KIND=c_char) :: name(*)
      END SUBROUTINE
      SUBROUTINE wrf_gpu_host_sync_all_c() BIND(C, NAME='wrf_gpu_host_sync_all_c')
      END SUBROUTINE
   END INTERFACE

   ! set by solve_em while the RK-step region ends deferred: diagnostics_driver skips the host
   ! update_phys_fields (th_phy_m_t0 is updated on the device by update_th_phy_m_t0)
   LOGICAL, SAVE :: gpu_defer_diag = .FALSE.
CONTAINS
   SUBROUTINE gpu_region_end_defer
      INTERFACE
         SUBROUTINE wrf_gpu_region_end_defer_c() BIND(C, NAME='wrf_gpu_region_end_defer_c')
         END SUBROUTINE
      END INTERFACE
      CALL wrf_gpu_region_end_defer_c()
   END SUBROUTINE gpu_region_end_defer

   SUBROUTINE wrf_gpu_init(rank)
      INTEGER, INTENT(IN) :: rank
      CHARACTER(LEN=64) :: s
      INTEGER :: ln, st
      my_rank = rank
      CALL get_environment_variable('WRF_GPU_MODE', s, ln, st)
      IF (st == 0) THEN
         SELECT CASE (TRIM(s))
         CASE ('shadow', 'SHADOW');     wrf_gpu_mode = GPU_SHADOW
         CASE ('resident', 'RESIDENT'); wrf_gpu_mode = GPU_RESIDENT
         CASE DEFAULT;                  wrf_gpu_mode = GPU_OFF
         END SELECT
      END IF
      CALL get_environment_variable('WRF_GPU_KERNELS', kernel_list, ln, st)
      IF (st /= 0 .OR. ln == 0) kernel_list = 'all'
      CALL get_environment_variable('WRF_GPU_TOL', s, ln, st)
      IF (st == 0 .AND. ln > 0) READ (s, *) check_tol
      CALL get_environment_variable('WRF_GPU_ATOL', s, ln, st)
      IF (st == 0 .AND. ln > 0) READ (s, *) check_atol
      IF (wrf_gpu_mode /= GPU_OFF) CALL wrf_gpu_init_c(INT(rank, c_int))
      IF (rank == 0) THEN
         WRITE (0, '(A,I2,A,ES9.2,2A)') 'WRF_HIP: mode=', wrf_gpu_mode, ' tol=', check_tol, &
            ' kernels=', TRIM(kernel_list)
      END IF
   END SUBROUTINE wrf_gpu_init

   SUBROUTINE wrf_gpu_finalize
      INTEGER :: n
      IF (wrf_gpu_mode == GPU_OFF) RETURN
      IF (wrf_gpu_mode == GPU_SHADOW .AND. nstats > 0) THEN
         WRITE (0, '(A,I5)') 'WRF_HIP shadow summary, rank ', my_rank
         WRITE (0, '(A40,2A8,A12)') 'kernel:field', 'calls', 'fails', 'worst rel'
         DO n = 1, nstats
            WRITE (0, '(A40,2I8,ES12.3)') TRIM(st_name(n)), st_calls(n), st_fail(n), st_worst(n)
         END DO
      END IF
      CALL wrf_gpu_report_c(INT(my_rank, c_int))
      CALL wrf_gpu_finalize_c()
   END SUBROUTINE wrf_gpu_finalize

   LOGICAL FUNCTION gpu_kernel_on(name)
      CHARACTER(LEN=*), INTENT(IN) :: name
      gpu_kernel_on = .FALSE.
      IF (wrf_gpu_mode == GPU_OFF) RETURN
      IF (TRIM(kernel_list) == 'all') THEN
         gpu_kernel_on = .TRUE.
      ELSE
         gpu_kernel_on = INDEX(','//TRIM(kernel_list)//',', ','//TRIM(name)//',') > 0
      END IF
   END FUNCTION gpu_kernel_on

   SUBROUTINE gpu_dims_set(d, ids, ide, jds, jde, kds, kde, ims, ime, jms, jme, kms, kme, &
                           its, ite, jts, jte, kts, kte)
      TYPE(gpu_dims), INTENT(OUT) :: d
      INTEGER, INTENT(IN) :: ids, ide, jds, jde, kds, kde, ims, ime, jms, jme, kms, kme, &
                             its, ite, jts, jte, kts, kte
      d = gpu_dims(ids, ide, jds, jde, kds, kde, ims, ime, jms, jme, kms, kme, &
                   its, ite, jts, jte, kts, kte)
   END SUBROUTINE gpu_dims_set

   ! ---- register (if needed) / copy ------------------------------------------------------
   SUBROUTINE gpu_map_r(a, n, name)
      INTEGER, INTENT(IN) :: n
      REAL, TARGET :: a(*)
      CHARACTER(LEN=*), INTENT(IN) :: name
      INTEGER(c_int) :: created
      created = wrf_gpu_register_c(c_loc(a(1)), INT(n, c_size_t)*c_sizeof(a(1)), &
                                   TRIM(name)//c_null_char)
   END SUBROUTINE gpu_map_r
   SUBROUTINE gpu_map_i(a, n, name)
      INTEGER, INTENT(IN) :: n
      INTEGER, TARGET :: a(*)
      CHARACTER(LEN=*), INTENT(IN) :: name
      INTEGER(c_int) :: created
      created = wrf_gpu_register_c(c_loc(a(1)), INT(n, c_size_t)*c_sizeof(a(1)), &
                                   TRIM(name)//c_null_char)
   END SUBROUTINE gpu_map_i

   SUBROUTINE gpu_in_r(a, n, name)
      INTEGER, INTENT(IN) :: n
      REAL, TARGET :: a(*)
      CHARACTER(LEN=*), INTENT(IN) :: name
      CALL gpu_map_r(a, n, name)
      CALL wrf_gpu_h2d_c(c_loc(a(1)), INT(n, c_size_t)*c_sizeof(a(1)))
   END SUBROUTINE gpu_in_r
   SUBROUTINE gpu_in_i(a, n, name)
      INTEGER, INTENT(IN) :: n
      INTEGER, TARGET :: a(*)
      CHARACTER(LEN=*), INTENT(IN) :: name
      CALL gpu_map_i(a, n, name)
      CALL wrf_gpu_h2d_c(c_loc(a(1)), INT(n, c_size_t)*c_sizeof(a(1)))
   END SUBROUTINE gpu_in_i

   SUBROUTINE gpu_out_r(a, n)
      INTEGER, INTENT(IN) :: n
      REAL, TARGET :: a(*)
      CALL wrf_gpu_d2h_c(c_loc(a(1)), INT(n, c_size_t)*c_sizeof(a(1)))
   END SUBROUTINE gpu_out_r
   SUBROUTINE gpu_out_i(a, n)
      INTEGER, INTENT(IN) :: n
      INTEGER, TARGET :: a(*)
      CALL wrf_gpu_d2h_c(c_loc(a(1)), INT(n, c_size_t)*c_sizeof(a(1)))
   END SUBROUTINE gpu_out_i

   SUBROUTINE gpu_sync
      CALL wrf_gpu_sync_c()
   END SUBROUTINE gpu_sync

   ! ---- resident-mode coherence ------------------------------------------------------------
   ! acquire: make the device copy valid (upload if stale); write=1 marks it device-dirty.
   SUBROUTINE gpu_acquire_r(a, n, name, write)
      INTEGER, INTENT(IN) :: n, write
      REAL, TARGET :: a(*)
      CHARACTER(LEN=*), INTENT(IN) :: name
      CALL wrf_gpu_acquire_c(c_loc(a(1)), INT(n, c_size_t)*c_sizeof(a(1)), TRIM(name)//c_null_char, &
                             INT(write, c_int))
   END SUBROUTINE gpu_acquire_r
   SUBROUTINE gpu_acquire_i(a, n, name, write)
      INTEGER, INTENT(IN) :: n, write
      INTEGER, TARGET :: a(*)
      CHARACTER(LEN=*), INTENT(IN) :: name
      CALL wrf_gpu_acquire_c(c_loc(a(1)), INT(n, c_size_t)*c_sizeof(a(1)), TRIM(name)//c_null_char, &
                             INT(write, c_int))
   END SUBROUTINE gpu_acquire_i
   ! host_read: the host is about to read a(1:n); download device-newer data.
   SUBROUTINE gpu_host_read_r(a, n)
      INTEGER, INTENT(IN) :: n
      REAL, TARGET :: a(*)
      IF (wrf_gpu_mode /= GPU_RESIDENT) RETURN
      CALL wrf_gpu_host_read_c(c_loc(a(1)), INT(n, c_size_t)*c_sizeof(a(1)))
   END SUBROUTINE gpu_host_read_r
   SUBROUTINE gpu_host_read_i(a, n)
      INTEGER, INTENT(IN) :: n
      INTEGER, TARGET :: a(*)
      IF (wrf_gpu_mode /= GPU_RESIDENT) RETURN
      CALL wrf_gpu_host_read_c(c_loc(a(1)), INT(n, c_size_t)*c_sizeof(a(1)))
   END SUBROUTINE gpu_host_read_i
   ! host_wrote: the host has written a(1:n); the device copy is now stale.
   SUBROUTINE gpu_host_wrote_r(a, n)
      INTEGER, INTENT(IN) :: n
      REAL, TARGET :: a(*)
      IF (wrf_gpu_mode /= GPU_RESIDENT) RETURN
      CALL wrf_gpu_host_wrote_c(c_loc(a(1)), INT(n, c_size_t)*c_sizeof(a(1)))
   END SUBROUTINE gpu_host_wrote_r
   SUBROUTINE gpu_host_wrote_i(a, n)
      INTEGER, INTENT(IN) :: n
      INTEGER, TARGET :: a(*)
      IF (wrf_gpu_mode /= GPU_RESIDENT) RETURN
      CALL wrf_gpu_host_wrote_c(c_loc(a(1)), INT(n, c_size_t)*c_sizeof(a(1)))
   END SUBROUTINE gpu_host_wrote_i
   ! raw-pointer versions (used from C-like call sites, e.g. RSL_LITE wrappers)
   SUBROUTINE gpu_host_read_c_ptr(p, nbytes)
      TYPE(c_ptr), INTENT(IN) :: p
      INTEGER(c_size_t), INTENT(IN) :: nbytes
      IF (wrf_gpu_mode /= GPU_RESIDENT) RETURN
      CALL wrf_gpu_host_read_c(p, nbytes)
   END SUBROUTINE gpu_host_read_c_ptr
   SUBROUTINE gpu_host_wrote_c_ptr(p, nbytes)
      TYPE(c_ptr), INTENT(IN) :: p
      INTEGER(c_size_t), INTENT(IN) :: nbytes
      IF (wrf_gpu_mode /= GPU_RESIDENT) RETURN
      CALL wrf_gpu_host_wrote_c(p, nbytes)
   END SUBROUTINE gpu_host_wrote_c_ptr
   ! residency regions: device data stays authoritative between begin and end
   SUBROUTINE gpu_region_begin
      IF (wrf_gpu_mode /= GPU_RESIDENT) RETURN
      CALL wrf_gpu_region_begin_c()
   END SUBROUTINE gpu_region_begin
   SUBROUTINE gpu_region_end
      IF (wrf_gpu_mode /= GPU_RESIDENT) RETURN
      CALL wrf_gpu_region_end_c()
   END SUBROUTINE gpu_region_end
   SUBROUTINE gpu_call_end
      CALL wrf_gpu_call_end_c()
   END SUBROUTINE gpu_call_end
   ! pin a long-lived array (resident/shadow): sub-range registrations reuse its mirror
   SUBROUTINE gpu_pin_r(a, n, name)
      INTEGER, INTENT(IN) :: n
      REAL, TARGET :: a(*)
      CHARACTER(LEN=*), INTENT(IN) :: name
      IF (wrf_gpu_mode == GPU_OFF .OR. n < 1) RETURN
      CALL wrf_gpu_pin_c(c_loc(a(1)), INT(n, c_size_t)*c_sizeof(a(1)), TRIM(name)//c_null_char)
   END SUBROUTINE gpu_pin_r
   ! a host temporary (automatic array) passed to kernels is about to go out of scope
   SUBROUTINE gpu_forget_r(a, n)
      INTEGER, INTENT(IN) :: n
      REAL, TARGET :: a(*)
      INTERFACE
         SUBROUTINE wrf_gpu_forget_c(h, b) BIND(C, NAME='wrf_gpu_forget_c')
            IMPORT :: c_ptr, c_size_t
            TYPE(c_ptr), VALUE :: h
            INTEGER(c_size_t), VALUE :: b
         END SUBROUTINE
      END INTERFACE
      IF (wrf_gpu_mode == GPU_OFF .OR. n < 1) RETURN
      CALL wrf_gpu_forget_c(c_loc(a(1)), INT(n, c_size_t)*c_sizeof(a(1)))
   END SUBROUTINE gpu_forget_r
   ! a dying automatic whose contents nobody reads any more: drop mirrors without download
   SUBROUTINE gpu_drop_r(a, n)
      INTEGER, INTENT(IN) :: n
      REAL, TARGET :: a(*)
      INTERFACE
         SUBROUTINE wrf_gpu_drop_c(h, b) BIND(C, NAME='wrf_gpu_drop_c')
            IMPORT :: c_ptr, c_size_t
            TYPE(c_ptr), VALUE :: h
            INTEGER(c_size_t), VALUE :: b
         END SUBROUTINE
      END INTERFACE
      IF (wrf_gpu_mode == GPU_OFF .OR. n < 1) RETURN
      CALL wrf_gpu_drop_c(c_loc(a(1)), INT(n, c_size_t)*c_sizeof(a(1)))
   END SUBROUTINE gpu_drop_r
   ! keep window: a long-lived array that host code up to gpu_unkeep_all writes only through
   ! dispatchers stays device-valid across gpu_host_sync_all (WRF_GPU_KEEP_CHECK=1 verifies)
   ! solve_em automatic with undefined host content: device mirror valid without upload
   SUBROUTINE gpu_fresh_r(a, n, name)
      INTEGER, INTENT(IN) :: n
      REAL, TARGET :: a(*)
      CHARACTER(LEN=*), INTENT(IN) :: name
      INTERFACE
         SUBROUTINE wrf_gpu_fresh_c(h, b, s) BIND(C, NAME='wrf_gpu_fresh_c')
            IMPORT :: c_ptr, c_size_t, c_char
            TYPE(c_ptr), VALUE :: h
            INTEGER(c_size_t), VALUE :: b
            CHARACTER(KIND=c_char) :: s(*)
         END SUBROUTINE
      END INTERFACE
      IF (wrf_gpu_mode /= GPU_RESIDENT .OR. n < 1) RETURN
      CALL wrf_gpu_fresh_c(c_loc(a(1)), INT(n, c_size_t)*c_sizeof(a(1)), TRIM(name)//c_null_char)
   END SUBROUTINE gpu_fresh_r
   ! host wrote a sub-range of a valid mirror: upload just that range
   SUBROUTINE gpu_upload_r(a, n)
      INTEGER, INTENT(IN) :: n
      REAL, TARGET :: a(*)
      INTERFACE
         SUBROUTINE wrf_gpu_upload_c(h, b) BIND(C, NAME='wrf_gpu_upload_c')
            IMPORT :: c_ptr, c_size_t
            TYPE(c_ptr), VALUE :: h
            INTEGER(c_size_t), VALUE :: b
         END SUBROUTINE
      END INTERFACE
      IF (wrf_gpu_mode /= GPU_RESIDENT .OR. n < 1) RETURN
      CALL wrf_gpu_upload_c(c_loc(a(1)), INT(n, c_size_t)*c_sizeof(a(1)))
   END SUBROUTINE gpu_upload_r
   ! host applied the same update as the device to an in-sync exact mirror: clear dirty
   SUBROUTINE gpu_clean_r(a, n)
      INTEGER, INTENT(IN) :: n
      REAL, TARGET :: a(*)
      INTERFACE
         SUBROUTINE wrf_gpu_clean_c(h, b) BIND(C, NAME='wrf_gpu_clean_c')
            IMPORT :: c_ptr, c_size_t
            TYPE(c_ptr), VALUE :: h
            INTEGER(c_size_t), VALUE :: b
         END SUBROUTINE
      END INTERFACE
      IF (wrf_gpu_mode /= GPU_RESIDENT .OR. n < 1) RETURN
      CALL wrf_gpu_clean_c(c_loc(a(1)), INT(n, c_size_t)*c_sizeof(a(1)))
   END SUBROUTINE gpu_clean_r
   SUBROUTINE gpu_keep_r(a, n)
      INTEGER, INTENT(IN) :: n
      REAL, TARGET :: a(*)
      INTERFACE
         SUBROUTINE wrf_gpu_keep_c(h, b) BIND(C, NAME='wrf_gpu_keep_c')
            IMPORT :: c_ptr, c_size_t
            TYPE(c_ptr), VALUE :: h
            INTEGER(c_size_t), VALUE :: b
         END SUBROUTINE
      END INTERFACE
      IF (wrf_gpu_mode /= GPU_RESIDENT .OR. n < 1) RETURN
      CALL wrf_gpu_keep_c(c_loc(a(1)), INT(n, c_size_t)*c_sizeof(a(1)))
   END SUBROUTINE gpu_keep_r
   ! cross-step residency of a long-lived grid array (mode 1 persist, 2 devonly; see
   ! gpu/device_state.hip Entry). Call after the array has a mirror; flags are permanent.
   SUBROUTINE gpu_persist_r(a, n, mode)
      INTEGER, INTENT(IN) :: n, mode
      REAL, TARGET :: a(*)
      INTERFACE
         SUBROUTINE wrf_gpu_persist_c(h, b, m) BIND(C, NAME='wrf_gpu_persist_c')
            IMPORT :: c_ptr, c_size_t, c_int
            TYPE(c_ptr), VALUE :: h
            INTEGER(c_size_t), VALUE :: b
            INTEGER(c_int), VALUE :: m
         END SUBROUTINE
      END INTERFACE
      IF (wrf_gpu_mode /= GPU_RESIDENT .OR. n < 1) RETURN
      CALL wrf_gpu_persist_c(c_loc(a(1)), INT(n, c_size_t)*c_sizeof(a(1)), INT(mode, c_int))
   END SUBROUTINE gpu_persist_r
   ! WRF_GPU_KEEP_CHECK=1: verify host did not write persistent mirrors (no-op otherwise)
   SUBROUTINE gpu_persist_check(site)
      CHARACTER(LEN=*), INTENT(IN) :: site
      INTERFACE
         SUBROUTINE wrf_gpu_persist_check_c(s) BIND(C, NAME='wrf_gpu_persist_check_c')
            IMPORT :: c_char
            CHARACTER(KIND=c_char), DIMENSION(*) :: s
         END SUBROUTINE
      END INTERFACE
      IF (wrf_gpu_mode /= GPU_RESIDENT) RETURN
      CALL wrf_gpu_persist_check_c(TRIM(site)//c_null_char)
   END SUBROUTINE gpu_persist_check
   ! I/O layer hooks (frame/module_io.F): field about to be written / just read, by address
   SUBROUTINE gpu_io_host_read(addr, nbytes)
      INTEGER(8), INTENT(IN) :: addr, nbytes
      IF (wrf_gpu_mode /= GPU_RESIDENT .OR. nbytes < 1) RETURN
      CALL wrf_gpu_host_read_c(TRANSFER(addr, c_null_ptr), INT(nbytes, c_size_t))
   END SUBROUTINE gpu_io_host_read
   SUBROUTINE gpu_io_host_wrote(addr, nbytes)
      INTEGER(8), INTENT(IN) :: addr, nbytes
      IF (wrf_gpu_mode /= GPU_RESIDENT .OR. nbytes < 1) RETURN
      CALL wrf_gpu_host_wrote_c(TRANSFER(addr, c_null_ptr), INT(nbytes, c_size_t))
   END SUBROUTINE gpu_io_host_wrote
   ! host rewrote grid fields wholesale (input_wrf): invalidate all mirrors, persistent included
   ! physics dispatcher argument after the kernel: download if device-newer; invalidate unless
   ! persistent / pinned (driver temporaries may be written or freed by the host afterwards)
   SUBROUTINE gpu_release_r(a, n)
      INTEGER, INTENT(IN) :: n
      REAL, TARGET :: a(*)
      IF (wrf_gpu_mode /= GPU_RESIDENT .OR. n < 1) RETURN
      CALL wrf_gpu_release_c(c_loc(a(1)), INT(n, c_size_t)*c_sizeof(a(1)))
   END SUBROUTINE gpu_release_r
   SUBROUTINE gpu_release_i(a, n)
      INTEGER, INTENT(IN) :: n
      INTEGER, TARGET :: a(*)
      IF (wrf_gpu_mode /= GPU_RESIDENT .OR. n < 1) RETURN
      CALL wrf_gpu_release_c(c_loc(a(1)), INT(n, c_size_t)*c_sizeof(a(1)))
   END SUBROUTINE gpu_release_i
   ! host I/O reads grid fields: download all device-newer data (devonly too), keep mirrors
   SUBROUTINE gpu_download_all()
      INTERFACE
         SUBROUTINE wrf_gpu_download_all_c() BIND(C, NAME='wrf_gpu_download_all_c')
         END SUBROUTINE
      END INTERFACE
      IF (wrf_gpu_mode /= GPU_RESIDENT) RETURN
      CALL wrf_gpu_download_all_c()
   END SUBROUTINE gpu_download_all
   SUBROUTINE gpu_invalidate_all()
      INTERFACE
         SUBROUTINE wrf_gpu_invalidate_all_c() BIND(C, NAME='wrf_gpu_invalidate_all_c')
         END SUBROUTINE
      END INTERFACE
      IF (wrf_gpu_mode /= GPU_RESIDENT) RETURN
      CALL wrf_gpu_invalidate_all_c()
   END SUBROUTINE gpu_invalidate_all
   SUBROUTINE gpu_unkeep_all()
      INTERFACE
         SUBROUTINE wrf_gpu_unkeep_all_c() BIND(C, NAME='wrf_gpu_unkeep_all_c')
         END SUBROUTINE
      END INTERFACE
      IF (wrf_gpu_mode /= GPU_RESIDENT) RETURN
      CALL wrf_gpu_unkeep_all_c()
   END SUBROUTINE gpu_unkeep_all
   ! before host code that may touch any field inside a residency region
   SUBROUTINE gpu_host_sync_all(site)
      CHARACTER(LEN=*), INTENT(IN), OPTIONAL :: site
      INTERFACE
         SUBROUTINE wrf_gpu_host_sync_all_at_c(s) BIND(C, NAME='wrf_gpu_host_sync_all_at_c')
            IMPORT :: c_char
            CHARACTER(KIND=c_char), DIMENSION(*) :: s
         END SUBROUTINE
      END INTERFACE
      IF (wrf_gpu_mode /= GPU_RESIDENT) RETURN
      IF (PRESENT(site)) THEN
         CALL wrf_gpu_host_sync_all_at_c(TRIM(site)//c_null_char)
      ELSE
         CALL wrf_gpu_host_sync_all_c()
      END IF
   END SUBROUTINE gpu_host_sync_all
   ! label subsequent copies for WRF_GPU_STATS
   SUBROUTINE gpu_site(site)
      CHARACTER(LEN=*), INTENT(IN) :: site
      INTERFACE
         SUBROUTINE wrf_gpu_site_c(s) BIND(C, NAME='wrf_gpu_site_c')
            IMPORT :: c_char
            CHARACTER(KIND=c_char), DIMENSION(*) :: s
         END SUBROUTINE
      END INTERFACE
      IF (wrf_gpu_mode == GPU_OFF) RETURN
      CALL wrf_gpu_site_c(TRIM(site)//c_null_char)
   END SUBROUTINE gpu_site

   SUBROUTINE gpu_total_failures(n)
      INTEGER, INTENT(OUT) :: n
      n = SUM(st_fail(1:nstats))
   END SUBROUTINE gpu_total_failures

   ! ---- shadow comparison ----------------------------------------------------------------
   SUBROUTINE record(kname, fname, dmax, amax, nbad)
      CHARACTER(LEN=*), INTENT(IN) :: kname, fname
      REAL, INTENT(IN) :: dmax, amax   ! max |gpu-cpu|, max |cpu|
      INTEGER, INTENT(IN) :: nbad
      REAL :: rel
      CHARACTER(LEN=64) :: key
      INTEGER :: n, idx
      LOGICAL :: fail
      key = TRIM(kname)//':'//TRIM(fname)
      idx = 0
      DO n = 1, nstats
         IF (st_name(n) == key) THEN
            idx = n; EXIT
         END IF
      END DO
      IF (idx == 0 .AND. nstats < max_stats) THEN
         nstats = nstats + 1; idx = nstats; st_name(idx) = key
      END IF
      rel = dmax/MAX(amax, TINY(1.0))
      ! pass if within the relative OR the absolute tolerance
      fail = ((rel > check_tol) .AND. (dmax > check_atol)) .OR. (nbad > 0)
      IF (idx > 0) THEN
         st_calls(idx) = st_calls(idx) + 1
         st_worst(idx) = MAX(st_worst(idx), rel)
         IF (fail) st_fail(idx) = st_fail(idx) + 1
         IF (fail .AND. st_fail(idx) <= 5) WRITE (0, '(A,A,3(A,ES11.3),A,I8)') &
            'WRF_HIP MISMATCH ', TRIM(key), ' rel=', rel, ' maxdiff=', dmax, ' maxref=', amax, &
            ' nonfinite=', nbad
      END IF
   END SUBROUTINE record

   SUBROUTINE gpu_check3(kname, fname, a, ims, ime, kms, kme, jms, jme, is, ie, ks, ke, js, je)
      CHARACTER(LEN=*), INTENT(IN) :: kname, fname
      INTEGER, INTENT(IN) :: ims, ime, kms, kme, jms, jme, is, ie, ks, ke, js, je
      REAL, TARGET, INTENT(IN) :: a(ims:ime, kms:kme, jms:jme)
      REAL, ALLOCATABLE, TARGET :: g(:, :, :)
      REAL :: dmax, amax, dd
      INTEGER :: i, k, j, nbad, ib, kb, jb, id, kd, jd
      IF (ie < is .OR. ke < ks .OR. je < js) RETURN
      ALLOCATE (g(ims:ime, kms:kme, jms:jme))
      CALL wrf_gpu_d2h_into_c(c_loc(a(ims, kms, jms)), c_loc(g(ims, kms, jms)), &
                              INT(SIZE(a), c_size_t)*c_sizeof(a(ims, kms, jms)))
      dmax = 0.; amax = 0.; nbad = 0; ib = 0; kb = 0; jb = 0; id = is; kd = ks; jd = js
      DO j = js, je
         DO k = ks, ke
            DO i = is, ie
               IF (.NOT. (ABS(g(i, k, j)) <= HUGE(1.0))) THEN
                  ! non-finite on the GPU is an error only where the CPU value is finite
                  ! (identical NaN/Inf, e.g. untouched uninitialized points, is agreement)
                  IF (ABS(a(i, k, j)) <= HUGE(1.0)) THEN
                     IF (nbad == 0) THEN
                        ib = i; kb = k; jb = j
                     END IF
                     nbad = nbad + 1
                  END IF
               ELSE IF (.NOT. (ABS(a(i, k, j)) <= HUGE(1.0))) THEN
                  ! CPU non-finite but GPU finite: a real difference
                  IF (nbad == 0) THEN
                     ib = i; kb = k; jb = j
                  END IF
                  nbad = nbad + 1
               ELSE
                  dd = ABS(g(i, k, j) - a(i, k, j))
                  IF (dd > dmax) THEN
                     dmax = dd; id = i; kd = k; jd = j
                  END IF
               END IF
               IF (ABS(a(i, k, j)) <= HUGE(1.0)) amax = MAX(amax, ABS(a(i, k, j)))
            END DO
         END DO
      END DO
      IF (nbad > 0) WRITE (0, '(3A,3I6,A,ES12.4)') 'WRF_HIP nonfinite ', TRIM(kname)//':'//TRIM(fname), &
         ' first at (i,k,j)=', ib, kb, jb, ' cpu value=', a(ib, kb, jb)
      IF (dmax > check_atol .AND. dmax > check_tol*MAX(amax, TINY(1.0))) &
         WRITE (0, '(3A,3I6,2(A,ES14.6))') 'WRF_HIP maxdiff ', TRIM(kname)//':'//TRIM(fname), &
         ' at (i,k,j)=', id, kd, jd, ' cpu=', a(id, kd, jd), ' gpu=', g(id, kd, jd)
      DEALLOCATE (g)
      CALL record(kname, fname, dmax, amax, nbad)
   END SUBROUTINE gpu_check3

   SUBROUTINE gpu_check2(kname, fname, a, ims, ime, jms, jme, is, ie, js, je)
      CHARACTER(LEN=*), INTENT(IN) :: kname, fname
      INTEGER, INTENT(IN) :: ims, ime, jms, jme, is, ie, js, je
      REAL, TARGET, INTENT(IN) :: a(ims:ime, jms:jme)
      CALL gpu_check3(kname, fname, a, ims, ime, 1, 1, jms, jme, is, ie, 1, 1, js, je)
   END SUBROUTINE gpu_check2

   SUBROUTINE gpu_check1(kname, fname, a, ms, me, s, e)
      CHARACTER(LEN=*), INTENT(IN) :: kname, fname
      INTEGER, INTENT(IN) :: ms, me, s, e
      REAL, TARGET, INTENT(IN) :: a(ms:me)
      CALL gpu_check3(kname, fname, a, ms, me, 1, 1, 1, 1, s, e, 1, 1, 1, 1)
   END SUBROUTINE gpu_check1
#endif
END MODULE module_gpu_state
