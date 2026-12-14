MODULE ext_util
  USE iso_c_binding
  IMPLICIT NONE
  TYPE, BIND(C) :: wdims
    INTEGER(c_int) :: ids, ide, jds, jde, kds, kde, ims, ime, jms, jme, kms, kme, its, ite, jts, jte, kts, kte
  END TYPE
  INTERFACE
    SUBROUTINE pbc_test_run(dat, n, var, is3d, cfl, ips, ipe, jps, jpe, d) BIND(C, NAME='pbc_test_run')
      IMPORT
      REAL(c_float) :: dat(*)
      INTEGER(c_long), VALUE :: n
      INTEGER(c_int), VALUE :: var, is3d, ips, ipe, jps, jpe
      INTEGER(c_int) :: cfl(*)
      TYPE(wdims) :: d
    END SUBROUTINE
    SUBROUTINE ext_put(a, n) BIND(C, NAME='ext_put')
      IMPORT
      REAL(c_float) :: a(*)
      INTEGER(c_long), VALUE :: n
    END SUBROUTINE
    SUBROUTINE ext_get(a, n) BIND(C, NAME='ext_get')
      IMPORT
      REAL(c_float) :: a(*)
      INTEGER(c_long), VALUE :: n
    END SUBROUTINE
    SUBROUTINE ext_free_all() BIND(C, NAME='ext_free_all')
    END SUBROUTINE
  END INTERFACE
CONTAINS
  SUBROUTINE set_dims(d, ids,ide,jds,jde,kds,kde, ims,ime,jms,jme,kms,kme, its,ite,jts,jte,kts,kte)
    TYPE(wdims), INTENT(OUT) :: d
    INTEGER, INTENT(IN) :: ids,ide,jds,jde,kds,kde, ims,ime,jms,jme,kms,kme, its,ite,jts,jte,kts,kte
    d = wdims(ids,ide,jds,jde,kds,kde, ims,ime,jms,jme,kms,kme, its,ite,jts,jte,kts,kte)
  END SUBROUTINE
  ! max |a-b| / max(|a|,tiny) over points, and count of differing points
  SUBROUTINE cmp3(name, a, b, nfail, tol)
    CHARACTER(*), INTENT(IN) :: name
    REAL, INTENT(IN) :: a(:,:,:), b(:,:,:)
    INTEGER, INTENT(INOUT) :: nfail
    REAL, INTENT(IN) :: tol
    REAL :: rel, scale
    INTEGER :: nd
    scale = MAX(MAXVAL(ABS(a)), TINY(1.))
    rel = MAXVAL(ABS(a-b)) / scale
    nd = COUNT(a /= b)
    PRINT '(2a,es11.3,a,i9,a,i9)', '  ', name//' max rel diff (to max|cpu|)=', rel, '  ndiff=', nd, ' /', SIZE(a)
    IF (.NOT. (rel <= tol)) THEN
      PRINT *, '  FAIL ', name ; nfail = nfail + 1
    END IF
  END SUBROUTINE
END MODULE ext_util
