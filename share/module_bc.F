
!WRF:MODEL_LAYER:BOUNDARY
!

MODULE module_bc

   USE module_configure
   USE module_wrf_error
   USE module_model_constants
   IMPLICIT NONE

!   TYPE bcs
!
!     LOGICAL                     :: periodic_x
!     LOGICAL                     :: symmetric_xs
!     LOGICAL                     :: symmetric_xe
!     LOGICAL                     :: open_xs
!     LOGICAL                     :: open_xe
!     LOGICAL                     :: periodic_y
!     LOGICAL                     :: symmetric_ys
!     LOGICAL                     :: symmetric_ye
!     LOGICAL                     :: open_ys
!     LOGICAL                     :: open_ye
!     LOGICAL                     :: nested
!     LOGICAL                     :: specified
!     LOGICAL                     :: top_radiation
!
!   END TYPE bcs

!  set the bdyzone.  We are hardwiring this here and we'll
!  decide later where it should be set and stored

   INTEGER, PARAMETER            :: bdyzone = 4
   INTEGER, PARAMETER            :: bdyzone_x = bdyzone
   INTEGER, PARAMETER            :: bdyzone_y = bdyzone

   INTERFACE stuff_bdy
     MODULE PROCEDURE stuff_bdy_new , stuff_bdy_old
   END INTERFACE

   INTERFACE stuff_bdytend
     MODULE PROCEDURE stuff_bdytend_new , stuff_bdytend_old
   END INTERFACE

CONTAINS

  SUBROUTINE boundary_condition_check ( config_flags, bzone, error, gn )

!  this routine checks the boundary condition logicals
!  to make sure that the boundary conditions are not over
!  or under specified.  The routine also checks that the
!  boundary zone is sufficiently sized for the specified
!  boundary conditions

  IMPLICIT NONE

  TYPE( grid_config_rec_type ) config_flags

  INTEGER, INTENT(IN   ) :: bzone, gn
  INTEGER, INTENT(INOUT) :: error

! local variables

  INTEGER :: xs_bc, xe_bc, ys_bc, ye_bc, bzone_min
  INTEGER :: nprocx, nprocy

  CALL wrf_debug( 100 , ' checking boundary conditions for grid ' )

  error = 0
  xs_bc = 0
  xe_bc = 0
  ys_bc = 0
  ye_bc = 0

!  sum the number of conditions specified for each lateral boundary.
!  obviously, this number should be 1

  IF( config_flags%periodic_x ) THEN
    xs_bc = xs_bc+1
    xe_bc = xe_bc+1
  ENDIF

  IF( config_flags%periodic_y ) THEN
    ys_bc = ys_bc+1
    ye_bc = ye_bc+1
  ENDIF

  IF( config_flags%symmetric_xs ) xs_bc = xs_bc + 1
  IF( config_flags%symmetric_xe ) xe_bc = xe_bc + 1
  IF( config_flags%open_xs )      xs_bc = xs_bc + 1
  IF( config_flags%open_xe )      xe_bc = xe_bc + 1


  IF( config_flags%symmetric_ys ) ys_bc = ys_bc + 1
  IF( config_flags%symmetric_ye ) ye_bc = ye_bc + 1
  IF( config_flags%open_ys )      ys_bc = ys_bc + 1
  IF( config_flags%open_ye )      ye_bc = ye_bc + 1

  IF( config_flags%nested ) THEN
     xs_bc = xs_bc + 1
     xe_bc = xe_bc + 1
     ys_bc = ys_bc + 1
     ye_bc = ye_bc + 1
   ENDIF

  IF( config_flags%specified ) THEN
     IF( .NOT. config_flags%periodic_x)xs_bc = xs_bc + 1
     IF( .NOT. config_flags%periodic_x)xe_bc = xe_bc + 1
     ys_bc = ys_bc + 1
     ye_bc = ye_bc + 1
   ENDIF

  IF( config_flags%polar ) THEN
     ys_bc = ys_bc + 1
     ye_bc = ye_bc + 1
   ENDIF

!  check the number of conditions for each boundary

   IF( (xs_bc /= 1) .or. &
       (xe_bc /= 1) .or. &
       (ys_bc /= 1) .or. &
       (ye_bc /= 1)         ) THEN

     error = 1

     write( wrf_err_message ,*) ' *** Error in boundary condition specification '
     CALL wrf_message ( wrf_err_message )
     write( wrf_err_message ,*) ' boundary conditions at xs ', xs_bc
     CALL wrf_message ( wrf_err_message )
     write( wrf_err_message ,*) ' boundary conditions at xe ', xe_bc
     CALL wrf_message ( wrf_err_message )
     write( wrf_err_message ,*) ' boundary conditions at ys ', ys_bc
     CALL wrf_message ( wrf_err_message )
     write( wrf_err_message ,*) ' boundary conditions at ye ', ye_bc
     CALL wrf_message ( wrf_err_message )
     write( wrf_err_message ,*) ' boundary conditions logicals are '
     CALL wrf_message ( wrf_err_message )
     write( wrf_err_message ,*) ' periodic_x   ',config_flags%periodic_x
     CALL wrf_message ( wrf_err_message )
     write( wrf_err_message ,*) ' periodic_y   ',config_flags%periodic_y
     CALL wrf_message ( wrf_err_message )
     write( wrf_err_message ,*) ' symmetric_xs ',config_flags%symmetric_xs
     CALL wrf_message ( wrf_err_message )
     write( wrf_err_message ,*) ' symmetric_xe ',config_flags%symmetric_xe
     CALL wrf_message ( wrf_err_message )
     write( wrf_err_message ,*) ' symmetric_ys ',config_flags%symmetric_ys
     CALL wrf_message ( wrf_err_message )
     write( wrf_err_message ,*) ' symmetric_ye ',config_flags%symmetric_ye
     CALL wrf_message ( wrf_err_message )
     write( wrf_err_message ,*) ' open_xs      ',config_flags%open_xs
     CALL wrf_message ( wrf_err_message )
     write( wrf_err_message ,*) ' open_xe      ',config_flags%open_xe
     CALL wrf_message ( wrf_err_message )
     write( wrf_err_message ,*) ' open_ys      ',config_flags%open_ys
     CALL wrf_message ( wrf_err_message )
     write( wrf_err_message ,*) ' open_ye      ',config_flags%open_ye
     CALL wrf_message ( wrf_err_message )
     write( wrf_err_message ,*) ' polar        ',config_flags%polar
     CALL wrf_message ( wrf_err_message )
     write( wrf_err_message ,*) ' nested       ',config_flags%nested
     CALL wrf_message ( wrf_err_message )
     write( wrf_err_message ,*) ' specified    ',config_flags%specified
     CALL wrf_message ( wrf_err_message )
     CALL wrf_error_fatal( ' *** Error in boundary condition specification ' )

   ENDIF

!  now check to see if boundary zone size is sufficient.
!  we could have the necessary boundary zone size be returned
!  to the calling routine.

   IF( config_flags%periodic_x   .or. &
       config_flags%periodic_y   .or. &
       config_flags%symmetric_xs .or. &
       config_flags%symmetric_xe .or. &
       config_flags%symmetric_ys .or. &
       config_flags%symmetric_ye        )  THEN

       bzone_min = MAX( 1,                                  &
                        (config_flags%h_mom_adv_order+1)/2, &
                        (config_flags%h_sca_adv_order+1)/2 )

       IF( bzone < bzone_min) THEN  

         error = 2
         WRITE ( wrf_err_message , * ) ' boundary zone not large enough '
         CALL wrf_message ( wrf_err_message )
         WRITE ( wrf_err_message , * ) ' boundary zone specified      ',bzone
         CALL wrf_message ( wrf_err_message )
         WRITE ( wrf_err_message , * ) ' minimum boundary zone needed ',bzone_min
         CALL wrf_error_fatal ( wrf_err_message )

       ENDIF
   ENDIF

   CALL wrf_debug ( 100 , ' boundary conditions OK for grid ' )

   END subroutine boundary_condition_check

!--------------------------------------------------------------------------
!=== BEGIN GPU DISPATCH set_physical_bc2d (generated by gpu/tools/gen_dispatch.py; do not edit) ===
SUBROUTINE set_physical_bc2d (dat, variable_in, config_flags, ids, ide, jds, jde, ims, ime, &
     jms, jme, ips, ipe, jps, jpe, its, ite, jts, jte)
#ifdef WRF_HIP
  USE module_gpu_state
#endif
  IMPLICIT NONE
  INTEGER, INTENT(IN) :: ids
  INTEGER, INTENT(IN) :: ide
  INTEGER, INTENT(IN) :: jds
  INTEGER, INTENT(IN) :: jde
  INTEGER, INTENT(IN) :: ims
  INTEGER, INTENT(IN) :: ime
  INTEGER, INTENT(IN) :: jms
  INTEGER, INTENT(IN) :: jme
  INTEGER, INTENT(IN) :: ips
  INTEGER, INTENT(IN) :: ipe
  INTEGER, INTENT(IN) :: jps
  INTEGER, INTENT(IN) :: jpe
  INTEGER, INTENT(IN) :: its
  INTEGER, INTENT(IN) :: ite
  INTEGER, INTENT(IN) :: jts
  INTEGER, INTENT(IN) :: jte
  REAL, DIMENSION(ims:ime,jms:jme), INTENT(INOUT) :: dat
  CHARACTER, INTENT(IN) :: variable_in
  type(grid_config_rec_type) :: config_flags
#ifdef WRF_HIP
  INTERFACE
    SUBROUTINE set_physical_bc2d_full_hip (dat, variable_in, ips, ipe, jps, jpe, cfl, d) BIND(C, NAME='set_physical_bc2d_full_hip')
      IMPORT :: gpu_dims
      REAL :: dat(*)
      INTEGER :: variable_in
      INTEGER :: ips
      INTEGER :: ipe
      INTEGER :: jps
      INTEGER :: jpe
      INTEGER :: cfl(*)
      TYPE(gpu_dims) :: d
    END SUBROUTINE
  END INTERFACE
  TYPE(gpu_dims) :: d
  INTEGER :: ie, je, ke
  LOGICAL :: gon
  INTEGER :: cfl(13)
  CHARACTER(LEN=*), PARAMETER :: kn = 'set_physical_bc2d'
#ifdef WRF_HIP
  CALL wrf_tic()
#endif
  ie = MIN(ite,ide-1) ; je = MIN(jte,jde-1) ; ke = 1
  gon = gpu_kernel_on(kn)
  IF ( gon ) THEN
    CALL gpu_dims_set(d, ids,ide, jds,jde, 1,1, ims,ime, jms,jme, 1,1, &
                         its,ite, jts,jte, 1,1)
    cfl(1) = MERGE(1, 0, config_flags%open_xs)
    cfl(2) = MERGE(1, 0, config_flags%open_xe)
    cfl(3) = MERGE(1, 0, config_flags%open_ys)
    cfl(4) = MERGE(1, 0, config_flags%open_ye)
    cfl(5) = MERGE(1, 0, config_flags%specified)
    cfl(6) = MERGE(1, 0, config_flags%nested)
    cfl(7) = MERGE(1, 0, config_flags%polar)
    cfl(8) = MERGE(1, 0, config_flags%periodic_x)
    cfl(9) = MERGE(1, 0, config_flags%periodic_y)
    cfl(10) = MERGE(1, 0, config_flags%symmetric_xs)
    cfl(11) = MERGE(1, 0, config_flags%symmetric_xe)
    cfl(12) = MERGE(1, 0, config_flags%symmetric_ys)
    cfl(13) = MERGE(1, 0, config_flags%symmetric_ye)
    IF ( wrf_gpu_mode == GPU_SHADOW ) THEN
      CALL gpu_in_r(dat, SIZE(dat), 'dat')
    ELSE   ! resident: present-or-copyin, outputs become device-dirty
      CALL gpu_acquire_r(dat, SIZE(dat), 'dat', 1)
    END IF
    CALL set_physical_bc2d_full_hip(dat, ICHAR(variable_in), ips, ipe, jps, jpe, cfl, d)
    IF ( wrf_gpu_mode == GPU_RESIDENT ) THEN
      CALL gpu_call_end   ! flushes to host unless inside a residency region
      GO TO 9999
    END IF
    CALL gpu_sync   ! host inputs must not change before the async copies finish
  ELSE IF ( wrf_gpu_mode == GPU_RESIDENT ) THEN   ! kernel disabled: host fallback
    CALL gpu_site('fb_set_physical_bc2d')
    CALL gpu_host_read_r(dat, SIZE(dat))
    CALL set_physical_bc2d_cpu(dat, variable_in, config_flags, ids, ide, jds, jde, ims, &
         ime, jms, jme, ips, ipe, jps, jpe, its, ite, jts, jte)
    CALL gpu_host_wrote_r(dat, SIZE(dat))
    GO TO 9999
  END IF
#endif
  CALL set_physical_bc2d_cpu(dat, variable_in, config_flags, ids, ide, jds, jde, ims, ime, &
       jms, jme, ips, ipe, jps, jpe, its, ite, jts, jte)
#ifdef WRF_HIP
  IF ( gon .AND. wrf_gpu_mode == GPU_SHADOW ) THEN
  END IF
#endif
9999 CONTINUE
#ifdef WRF_HIP
  CALL wrf_toc('set_physical_bc2d')
#endif
END SUBROUTINE set_physical_bc2d
!=== END GPU DISPATCH set_physical_bc2d ===
   SUBROUTINE set_physical_bc2d_cpu( dat, variable_in,  &
                                 config_flags,           &
                                 ids,ide, jds,jde,   & ! domain dims
                                 ims,ime, jms,jme,   & ! memory dims
                                 ips,ipe, jps,jpe,   & ! patch  dims
                                 its,ite, jts,jte   )      

!  This subroutine sets the data in the boundary region, by direct
!  assignment if possible, for periodic and symmetric (wall)
!  boundary conditions.  Currently, we are only doing 1 variable
!  at a time - lots of overhead, so maybe this routine can be easily
!  inlined later or we could pass multiple variables -
!  would probably want a largestep and smallstep version.

!  15 Jan 99, Dave
!  Modified the incoming its,ite,jts,jte to truly be the tile size.
!  This required modifying the loop limits when the "istag" or "jstag"
!  is used, as this is only required at the end of the domain.

      IMPLICIT NONE

      INTEGER,      INTENT(IN   )    :: ids,ide, jds,jde
      INTEGER,      INTENT(IN   )    :: ims,ime, jms,jme
      INTEGER,      INTENT(IN   )    :: ips,ipe, jps,jpe
      INTEGER,      INTENT(IN   )    :: its,ite, jts,jte
      CHARACTER,    INTENT(IN   )    :: variable_in

      CHARACTER                      :: variable

      REAL,  DIMENSION( ims:ime , jms:jme ), INTENT(INOUT) :: dat
      TYPE( grid_config_rec_type ) config_flags

      INTEGER  :: i, j, istag, jstag, itime, istart, iend

      LOGICAL  :: debug, open_bc_copy

!------------

      debug = .false.

      open_bc_copy = .false.

      variable = variable_in
      IF ( variable_in .ge. 'A' .and. variable_in .le. 'Z' ) THEN
        variable = CHAR( ICHAR(variable_in) - ICHAR('A') + ICHAR('a') )
      ENDIF
      IF ((variable == 'u') .or. (variable == 'v') .or.  &
          (variable == 'w') .or. (variable == 't') .or.  &
          (variable == 'x') .or. (variable == 'y') .or.  &
          (variable == 'r') .or. (variable == 'p') ) open_bc_copy = .true.

!  begin, first set a staggering variable

      istag = -1
      jstag = -1

      IF ((variable == 'u') .or. (variable == 'x')) istag = 0
      IF ((variable == 'v') .or. (variable == 'y')) jstag = 0

      if(debug) then
        write(6,*) ' in bc2d, var is ',variable, istag, jstag
        write(6,*) ' b.cs are ',  &
      config_flags%periodic_x,  &
      config_flags%periodic_y
      end if
      
      IF ( variable == 'd' ) then  !JDM
         istag = 0
         jstag = 0
      ENDIF
      IF ( variable == 'e' ) then  !JDM
         istag = 0
      ENDIF
      IF ( variable == 'f' ) then  !JDM
         jstag = 0
      ENDIF

!  periodic conditions.
!  note, patch must cover full range in periodic dir, or else
!  its intra-patch communication that is handled elsewheres.
!  symmetry conditions can always be handled here, because no
!  outside patch communication is needed

      periodicity_x:  IF( ( config_flags%periodic_x ) ) THEN
        IF ( ( ids == ips ) .and.  ( ide == ipe ) ) THEN  ! test if east and west both on-processor
          IF ( its == ids ) THEN

            DO j = MAX(jds,jts-1), MIN(jte+1,jde+jstag)
            DO i = 0,-(bdyzone-1),-1
              dat(ids+i-1,j) = dat(ide+i-1,j)
            ENDDO
            ENDDO

          ENDIF

          IF ( ite == ide ) THEN

            DO j = MAX(jds,jts-1), MIN(jte+1,jde+jstag)
!!          DO i = 1 , bdyzone
            DO i = -istag , bdyzone
              dat(ide+i+istag,j) = dat(ids+i+istag,j)
            ENDDO
            ENDDO

          ENDIF
        ENDIF

      ELSE

        symmetry_xs: IF( ( config_flags%symmetric_xs ) .and.  &
                         ( its == ids )                  )  THEN

          IF ( (variable /= 'u') .and. (variable /= 'x') ) THEN

            DO j = MAX(jds,jts-1), MIN(jte+1,jde+jstag)
            DO i = 1, bdyzone
              dat(ids-i,j) = dat(ids+i-1,j) !  here, dat(0) = dat(1), etc
            ENDDO                             !  symmetry about dat(0.5) (u=0 pt)
            ENDDO

          ELSE

            IF( variable == 'u' ) THEN

              DO j = MAX(jds,jts-1), MIN(jte+1,jde+jstag)
              DO i = 0, bdyzone-1
                dat(ids-i,j) = - dat(ids+i,j) ! here, u(0) = - u(2), etc
              ENDDO                             !  normal b.c symmetry at u(1)
              ENDDO

            ELSE

              DO j = MAX(jds,jts-1), MIN(jte+1,jde+jstag)
              DO i = 0, bdyzone-1
                dat(ids-i,j) =   dat(ids+i,j) ! here, phi(0) = phi(2), etc
              ENDDO                             !  normal b.c symmetry at phi(1)
              ENDDO

            END IF

          ENDIF

        ENDIF symmetry_xs


!  now the symmetry boundary at xe

        symmetry_xe: IF( ( config_flags%symmetric_xe ) .and.  &
                         ( ite == ide )                  )  THEN

          IF ( (variable /= 'u') .and. (variable /= 'x') ) THEN

            DO j = MAX(jds,jts-1), MIN(jte+1,jde+jstag)
            DO i = 1, bdyzone
              dat(ide+i-1,j) = dat(ide-i,j)  !  sym. about dat(ide-0.5)
            ENDDO
            ENDDO

          ELSE

            IF (variable == 'u' ) THEN

              DO j = MAX(jds,jts-1), MIN(jte+1,jde+jstag)
              DO i = 0, bdyzone-1
                dat(ide+i,j) = - dat(ide-i,j)  ! u(ide+1) = - u(ide-1), etc.
              ENDDO
              ENDDO


            ELSE

              DO j = MAX(jds,jts-1), MIN(jte+1,jde+jstag)
              DO i = 0, bdyzone-1
                dat(ide+i,j) = dat(ide-i,j)  !  phi(ide+1) = phi(ide-1), etc.
              ENDDO
              ENDDO

            END IF

          END IF

        END IF symmetry_xe


!  set open b.c in X copy into boundary zone here.  WCS, 19 March 2000

        open_xs: IF( ( config_flags%open_xs   .or. &
                       config_flags%specified .or. &
                       config_flags%nested            ) .and.  &
                         ( its == ids ) .and. open_bc_copy  )  THEN

            DO j = MAX(jds,jts-1), MIN(jte+1,jde+jstag)
              dat(ids-1,j) = dat(ids,j) !  here, dat(0) = dat(1)
              dat(ids-2,j) = dat(ids,j)
              dat(ids-3,j) = dat(ids,j)
            ENDDO

        ENDIF open_xs


!  now the open boundary copy at xe

        open_xe: IF( ( config_flags%open_xe   .or. &
                       config_flags%specified .or. &
                       config_flags%nested            ) .and.  &
                          ( ite == ide ) .and. open_bc_copy  )  THEN

          IF ( variable /= 'u' .and. variable /= 'x') THEN

            DO j = MAX(jds,jts-1), MIN(jte+1,jde+jstag)
              dat(ide  ,j) = dat(ide-1,j)
              dat(ide+1,j) = dat(ide-1,j)
              dat(ide+2,j) = dat(ide-1,j)
            ENDDO

          ELSE

            DO j = MAX(jds,jts-1), MIN(jte+1,jde+jstag)
              dat(ide+1,j) = dat(ide,j)
              dat(ide+2,j) = dat(ide,j)
              dat(ide+3,j) = dat(ide,j)
            ENDDO

          END IF

        END IF open_xe

!  end open b.c in X copy into boundary zone addition.  WCS, 19 March 2000

      END IF periodicity_x

!  same procedure in y

!  Set the starting and ending loop indexes in the 'i' direction, so that
!  halo cells on the edge of the domain are also updated.  Begin with a default
!  start and end index for inner tiles, and then modify if the tile is on the
!  edge of the domain.  

        istart = MAX(ids, its-1)
        iend = MIN(ite+1, ide+istag)
        IF ( its .eq. ids) THEN
          istart = ims
        END IF
        IF ( ite .eq. ide) THEN
          iend = ime
        END IF

      periodicity_y:  IF( ( config_flags%periodic_y ) ) THEN
        IF ( ( jds == jps ) .and. ( jde == jpe ) )  THEN    ! test of both north and south on processor

          IF( jts == jds ) then

            DO j = 0, -(bdyzone-1), -1
              !DO i = MAX(ids,its-1), MIN(ite+1,ide+istag)
              DO i = istart, iend
                dat(i,jds+j-1) = dat(i,jde+j-1)
              ENDDO
            ENDDO

          END IF

          IF( jte == jde ) then

            DO j = -jstag, bdyzone
              !DO i = MAX(ids,its-1), MIN(ite+1,ide+istag)
              DO i = istart, iend
                dat(i,jde+j+jstag) = dat(i,jds+j+jstag)
              ENDDO
            ENDDO

          END IF

        END IF

      ELSE

        symmetry_ys: IF( ( config_flags%symmetric_ys ) .and.  &
                         ( jts == jds)                   )  THEN

          IF ( (variable /= 'v') .and. (variable /= 'y') ) THEN

            DO j = 1, bdyzone
              !DO i = MAX(ids,its-1), MIN(ite+1,ide+istag)
              DO i = istart, iend
                dat(i,jds-j) = dat(i,jds+j-1)
              ENDDO
            ENDDO

          ELSE

            IF (variable == 'v') THEN

              DO j = 1, bdyzone
                !DO i = MAX(ids,its-1), MIN(ite+1,ide+istag)
                DO i = istart, iend
                  dat(i,jds-j) = - dat(i,jds+j)
                ENDDO              
              ENDDO

            ELSE

              DO j = 1, bdyzone
                !DO i = MAX(ids,its-1), MIN(ite+1,ide+istag)
                DO i = istart, iend
                  dat(i,jds-j) = dat(i,jds+j)
                ENDDO              
              ENDDO

            END IF

          ENDIF

        ENDIF symmetry_ys

!  now the symmetry boundary at ye

        symmetry_ye: IF( ( config_flags%symmetric_ye ) .and.  &
                         ( jte == jde )                  )  THEN

          IF ( (variable /= 'v') .and. (variable /= 'y') ) THEN

            DO j = 1, bdyzone
              !DO i = MAX(ids,its-1), MIN(ite+1,ide+istag)
              DO i = istart, iend
                dat(i,jde+j-1) = dat(i,jde-j)
              ENDDO                               
            ENDDO

          ELSE

            IF (variable == 'v' ) THEN

              DO j = 1, bdyzone
                !DO i = MAX(ids,its-1), MIN(ite+1,ide+istag)
                DO i = istart, iend
                  dat(i,jde+j) = - dat(i,jde-j)    ! bugfix: changed jds on rhs to jde , JM 20020410
                ENDDO                               
              ENDDO

            ELSE

              DO j = 1, bdyzone
                !DO i = MAX(ids,its-1), MIN(ite+1,ide+istag)
                DO i = istart, iend
                  dat(i,jde+j) = dat(i,jde-j)
                ENDDO                               
              ENDDO

            END IF

          ENDIF

        END IF symmetry_ye

!  set open b.c in Y copy into boundary zone here.  WCS, 19 March 2000

        open_ys: IF( ( config_flags%open_ys   .or. &
                       config_flags%polar     .or. &
                       config_flags%specified .or. &
                       config_flags%nested            ) .and.  &
                         ( jts == jds) .and. open_bc_copy )  THEN

            !DO i = MAX(ids,its-1), MIN(ite+1,ide+istag)
            DO i = istart, iend
              dat(i,jds-1) = dat(i,jds)
              dat(i,jds-2) = dat(i,jds)
              dat(i,jds-3) = dat(i,jds)
            ENDDO

        ENDIF open_ys

!  now the open boundary copy at ye

        open_ye: IF( ( config_flags%open_ye   .or. &
                       config_flags%polar     .or. &
                       config_flags%specified .or. &
                       config_flags%nested            ) .and.  &
                         ( jte == jde ) .and. open_bc_copy )  THEN

          IF  (variable /= 'v' .and. variable /= 'y' ) THEN

            !DO i = MAX(ids,its-1), MIN(ite+1,ide+istag)
            DO i = istart, iend
              dat(i,jde  ) = dat(i,jde-1)
              dat(i,jde+1) = dat(i,jde-1)
              dat(i,jde+2) = dat(i,jde-1)
            ENDDO                               

          ELSE

            !DO i = MAX(ids,its-1), MIN(ite+1,ide+istag)
            DO i = istart, iend
              dat(i,jde+1) = dat(i,jde)
              dat(i,jde+2) = dat(i,jde)
              dat(i,jde+3) = dat(i,jde)
            ENDDO                               

          ENDIF

        END IF open_ye
      
!  end open b.c in Y copy into boundary zone addition.  WCS, 19 March 2000

      END IF periodicity_y

!  fix corners for doubly periodic domains

      IF ( config_flags%periodic_x .and. config_flags%periodic_y &
           .and. (ids == ips) .and. (ide == ipe)                 &
           .and. (jds == jps) .and. (jde == jpe)                   ) THEN

         IF ( (its == ids) .and. (jts == jds) ) THEN  ! lower left corner fill
           DO j = 0, -(bdyzone-1), -1
           DO i = 0, -(bdyzone-1), -1
             dat(ids+i-1,jds+j-1) = dat(ide+i-1,jde+j-1)
           ENDDO
           ENDDO
         END IF

         IF ( (ite == ide) .and. (jts == jds) ) THEN  ! lower right corner fill
           DO j = 0, -(bdyzone-1), -1
           DO i = 1, bdyzone
             dat(ide+i+istag,jds+j-1) = dat(ids+i+istag,jde+j-1)
           ENDDO
           ENDDO
         END IF

         IF ( (ite == ide) .and. (jte == jde) ) THEN  ! upper right corner fill
           DO j = 1, bdyzone
           DO i = 1, bdyzone
             dat(ide+i+istag,jde+j+jstag) = dat(ids+i+istag,jds+j+jstag)
           ENDDO
           ENDDO
         END IF

         IF ( (its == ids) .and. (jte == jde) ) THEN  ! upper left corner fill
           DO j = 1, bdyzone
           DO i = 0, -(bdyzone-1), -1
             dat(ids+i-1,jde+j+jstag) = dat(ide+i-1,jds+j+jstag)
           ENDDO
           ENDDO
         END IF

       END IF

   END SUBROUTINE set_physical_bc2d_cpu

!-----------------------------------

!=== BEGIN GPU DISPATCH set_physical_bc3d (generated by gpu/tools/gen_dispatch.py; do not edit) ===
SUBROUTINE set_physical_bc3d (dat, variable_in, config_flags, ids, ide, jds, jde, kds, kde, &
     ims, ime, jms, jme, kms, kme, ips, ipe, jps, jpe, kps, kpe, its, ite, jts, jte, kts, &
     kte)
#ifdef WRF_HIP
  USE module_gpu_state
#endif
  IMPLICIT NONE
  INTEGER, INTENT(IN) :: ids
  INTEGER, INTENT(IN) :: ide
  INTEGER, INTENT(IN) :: jds
  INTEGER, INTENT(IN) :: jde
  INTEGER, INTENT(IN) :: kds
  INTEGER, INTENT(IN) :: kde
  INTEGER, INTENT(IN) :: ims
  INTEGER, INTENT(IN) :: ime
  INTEGER, INTENT(IN) :: jms
  INTEGER, INTENT(IN) :: jme
  INTEGER, INTENT(IN) :: kms
  INTEGER, INTENT(IN) :: kme
  INTEGER, INTENT(IN) :: ips
  INTEGER, INTENT(IN) :: ipe
  INTEGER, INTENT(IN) :: jps
  INTEGER, INTENT(IN) :: jpe
  INTEGER, INTENT(IN) :: kps
  INTEGER, INTENT(IN) :: kpe
  INTEGER, INTENT(IN) :: its
  INTEGER, INTENT(IN) :: ite
  INTEGER, INTENT(IN) :: jts
  INTEGER, INTENT(IN) :: jte
  INTEGER, INTENT(IN) :: kts
  INTEGER, INTENT(IN) :: kte
  REAL, DIMENSION(ims:ime,kms:kme,jms:jme), INTENT(INOUT) :: dat
  CHARACTER, INTENT(IN) :: variable_in
  type(grid_config_rec_type) :: config_flags
#ifdef WRF_HIP
  INTERFACE
    SUBROUTINE set_physical_bc3d_full_hip (dat, variable_in, ips, ipe, jps, jpe, kps, kpe, &
     cfl, d) BIND(C, NAME='set_physical_bc3d_full_hip')
      IMPORT :: gpu_dims
      REAL :: dat(*)
      INTEGER :: variable_in
      INTEGER :: ips
      INTEGER :: ipe
      INTEGER :: jps
      INTEGER :: jpe
      INTEGER :: kps
      INTEGER :: kpe
      INTEGER :: cfl(*)
      TYPE(gpu_dims) :: d
    END SUBROUTINE
  END INTERFACE
  TYPE(gpu_dims) :: d
  INTEGER :: ie, je, ke
  LOGICAL :: gon
  INTEGER :: cfl(13)
  CHARACTER(LEN=*), PARAMETER :: kn = 'set_physical_bc3d'
#ifdef WRF_HIP
  CALL wrf_tic()
#endif
  ie = MIN(ite,ide-1) ; je = MIN(jte,jde-1) ; ke = MIN(kte,kde-1)
  gon = gpu_kernel_on(kn)
  IF ( gon ) THEN
    CALL gpu_dims_set(d, ids,ide, jds,jde, kds,kde, ims,ime, jms,jme, kms,kme, &
                         its,ite, jts,jte, kts,kte)
    cfl(1) = MERGE(1, 0, config_flags%open_xs)
    cfl(2) = MERGE(1, 0, config_flags%open_xe)
    cfl(3) = MERGE(1, 0, config_flags%open_ys)
    cfl(4) = MERGE(1, 0, config_flags%open_ye)
    cfl(5) = MERGE(1, 0, config_flags%specified)
    cfl(6) = MERGE(1, 0, config_flags%nested)
    cfl(7) = MERGE(1, 0, config_flags%polar)
    cfl(8) = MERGE(1, 0, config_flags%periodic_x)
    cfl(9) = MERGE(1, 0, config_flags%periodic_y)
    cfl(10) = MERGE(1, 0, config_flags%symmetric_xs)
    cfl(11) = MERGE(1, 0, config_flags%symmetric_xe)
    cfl(12) = MERGE(1, 0, config_flags%symmetric_ys)
    cfl(13) = MERGE(1, 0, config_flags%symmetric_ye)
    IF ( wrf_gpu_mode == GPU_SHADOW ) THEN
      CALL gpu_in_r(dat, SIZE(dat), 'dat')
    ELSE   ! resident: present-or-copyin, outputs become device-dirty
      CALL gpu_acquire_r(dat, SIZE(dat), 'dat', 1)
    END IF
    CALL set_physical_bc3d_full_hip(dat, ICHAR(variable_in), ips, ipe, jps, jpe, kps, kpe, &
         cfl, d)
    IF ( wrf_gpu_mode == GPU_RESIDENT ) THEN
      CALL gpu_call_end   ! flushes to host unless inside a residency region
      GO TO 9999
    END IF
    CALL gpu_sync   ! host inputs must not change before the async copies finish
  ELSE IF ( wrf_gpu_mode == GPU_RESIDENT ) THEN   ! kernel disabled: host fallback
    CALL gpu_site('fb_set_physical_bc3d')
    CALL gpu_host_read_r(dat, SIZE(dat))
    CALL set_physical_bc3d_cpu(dat, variable_in, config_flags, ids, ide, jds, jde, kds, &
         kde, ims, ime, jms, jme, kms, kme, ips, ipe, jps, jpe, kps, kpe, its, ite, jts, &
         jte, kts, kte)
    CALL gpu_host_wrote_r(dat, SIZE(dat))
    GO TO 9999
  END IF
#endif
  CALL set_physical_bc3d_cpu(dat, variable_in, config_flags, ids, ide, jds, jde, kds, kde, &
       ims, ime, jms, jme, kms, kme, ips, ipe, jps, jpe, kps, kpe, its, ite, jts, jte, kts, &
       kte)
#ifdef WRF_HIP
  IF ( gon .AND. wrf_gpu_mode == GPU_SHADOW ) THEN
  END IF
#endif
9999 CONTINUE
#ifdef WRF_HIP
  CALL wrf_toc('set_physical_bc3d')
#endif
END SUBROUTINE set_physical_bc3d
!=== END GPU DISPATCH set_physical_bc3d ===
   SUBROUTINE set_physical_bc3d_cpu( dat, variable_in,        &
                               config_flags,                   &
                               ids,ide, jds,jde, kds,kde,  & ! domain dims
                               ims,ime, jms,jme, kms,kme,  & ! memory dims
                               ips,ipe, jps,jpe, kps,kpe,  & ! patch  dims
                               its,ite, jts,jte, kts,kte )

!  This subroutine sets the data in the boundary region, by direct
!  assignment if possible, for periodic and symmetric (wall)
!  boundary conditions.  Currently, we are only doing 1 variable
!  at a time - lots of overhead, so maybe this routine can be easily
!  inlined later or we could pass multiple variables -
!  would probably want a largestep and smallstep version.

!  15 Jan 99, Dave
!  Modified the incoming its,ite,jts,jte to truly be the tile size.
!  This required modifying the loop limits when the "istag" or "jstag"
!  is used, as this is only required at the end of the domain.

      IMPLICIT NONE

      INTEGER,      INTENT(IN   )    :: ids,ide, jds,jde, kds,kde
      INTEGER,      INTENT(IN   )    :: ims,ime, jms,jme, kms,kme
      INTEGER,      INTENT(IN   )    :: ips,ipe, jps,jpe, kps,kpe
      INTEGER,      INTENT(IN   )    :: its,ite, jts,jte, kts,kte
      CHARACTER,    INTENT(IN   )    :: variable_in

      CHARACTER                      :: variable

      REAL,  DIMENSION( ims:ime , kms:kme , jms:jme ), INTENT(INOUT) :: dat
      TYPE( grid_config_rec_type ) config_flags

      INTEGER  :: i, j, k, istag, jstag, itime, k_end, &
                  i_start, i_end

      LOGICAL  :: debug, open_bc_copy

!------------

      debug = .false.

      open_bc_copy = .false.

      variable = variable_in
      IF ( variable_in .ge. 'A' .and. variable_in .le. 'Z' ) THEN
        variable = CHAR( ICHAR(variable_in) - ICHAR('A') + ICHAR('a') )
      ENDIF

      IF ((variable == 'u') .or. (variable == 'v') .or.     &
          (variable == 'w') .or. (variable == 't') .or.     &
          (variable == 'd') .or. (variable == 'e') .or. &
          (variable == 'x') .or. (variable == 'y') .or. &
          (variable == 'f') .or. (variable == 'r') .or. &
          (variable == 'p')                        ) open_bc_copy = .true.

!  begin, first set a staggering variable

      istag = -1
      jstag = -1
      k_end = max(1,min(kde-1,kte))


      IF ((variable == 'u') .or. (variable == 'x')) istag = 0
      IF ((variable == 'v') .or. (variable == 'y')) jstag = 0
      IF ((variable == 'd') .or. (variable == 'xy')) then
         istag = 0
         jstag = 0
      ENDIF
      IF ((variable == 'e') ) then
         istag = 0
         k_end = min(kde,kte)
      ENDIF

      IF ((variable == 'f') ) then
         jstag = 0
         k_end = min(kde,kte)
      ENDIF

      IF ( variable == 'w')  k_end = min(kde,kte)

!      k_end = kte

      if(debug) then
        write(6,*) ' in bc, var is ',variable, istag, jstag, kte, k_end
        write(6,*) ' b.cs are ',  &
      config_flags%periodic_x,  &
      config_flags%periodic_y
      end if
      


!  periodic conditions.
!  note, patch must cover full range in periodic dir, or else
!  its intra-patch communication that is handled elsewheres.
!  symmetry conditions can always be handled here, because no
!  outside patch communication is needed

      periodicity_x:  IF( ( config_flags%periodic_x ) ) THEN

        IF ( ( ids == ips ) .and. ( ide == ipe ) ) THEN  ! test if both east and west on-processor
          IF ( its == ids ) THEN

            DO j = MAX(jds,jts-1), MIN(jte+1,jde+jstag)
            DO k = kts, k_end
            DO i = 0,-(bdyzone-1),-1
              dat(ids+i-1,k,j) = dat(ide+i-1,k,j)
            ENDDO
            ENDDO
            ENDDO

          ENDIF


          IF ( ite == ide ) THEN

            DO j = MAX(jds,jts-1), MIN(jte+1,jde+jstag)
            DO k = kts, k_end
            DO i = -istag , bdyzone
              dat(ide+i+istag,k,j) = dat(ids+i+istag,k,j)
            ENDDO
            ENDDO
            ENDDO

          ENDIF

        ENDIF

      ELSE

        symmetry_xs: IF( ( config_flags%symmetric_xs ) .and.  &
                         ( its == ids )                  )  THEN

          IF ( istag == -1 ) THEN

            DO j = MAX(jds,jts-1), MIN(jte+1,jde+jstag)
            DO k = kts, k_end
            DO i = 1, bdyzone
              dat(ids-i,k,j) = dat(ids+i-1,k,j) !  here, dat(0) = dat(1), etc
            ENDDO                                 !  symmetry about dat(0.5) (u = 0 pt)
            ENDDO
            ENDDO

          ELSE

            IF ( variable == 'u' ) THEN

              DO j = MAX(jds,jts-1), MIN(jte+1,jde+jstag)
              DO k = kts, k_end
              DO i = 1, bdyzone
                dat(ids-i,k,j) = - dat(ids+i,k,j) ! here, u(0) = - u(2), etc
              ENDDO                                 !  normal b.c symmetry at u(1)
              ENDDO
              ENDDO

            ELSE

              DO j = MAX(jds,jts-1), MIN(jte+1,jde+jstag)
              DO k = kts, k_end
              DO i = 1, bdyzone
                dat(ids-i,k,j) = dat(ids+i,k,j) ! here, phi(0) = phi(2), etc
              ENDDO                               !  normal b.c symmetry at phi(1)
              ENDDO
              ENDDO

            END IF

          ENDIF

        ENDIF symmetry_xs


!  now the symmetry boundary at xe

        symmetry_xe: IF( ( config_flags%symmetric_xe ) .and.  &
                         ( ite == ide )                  )  THEN

          IF ( istag == -1 ) THEN

            DO j = MAX(jds,jts-1), MIN(jte+1,jde+jstag)
            DO k = kts, k_end
            DO i = 1, bdyzone
              dat(ide+i-1,k,j) = dat(ide-i,k,j)  !  sym. about dat(ide-0.5)
            ENDDO
            ENDDO
            ENDDO

          ELSE

            IF (variable == 'u') THEN

              DO j = MAX(jds,jts-1), MIN(jte+1,jde+jstag)
              DO k = kts, k_end
              DO i = 1, bdyzone
                dat(ide+i,k,j) = - dat(ide-i,k,j)  ! u(ide+1) = - u(ide-1), etc.
              ENDDO
              ENDDO
              ENDDO

            ELSE

              DO j = MAX(jds,jts-1), MIN(jte+1,jde+jstag)
              DO k = kts, k_end
              DO i = 1, bdyzone
                dat(ide+i,k,j) = dat(ide-i,k,j)  ! phi(ide+1) = - phi(ide-1), etc.
              ENDDO
              ENDDO
              ENDDO

             END IF

          END IF

        END IF symmetry_xe

!  set open b.c in X copy into boundary zone here.  WCS, 19 March 2000

        open_xs: IF( ( config_flags%open_xs   .or. &
                       config_flags%specified .or. &
                       config_flags%nested            ) .and.  &
                         ( its == ids ) .and. open_bc_copy  )  THEN

            DO j = jts-bdyzone, MIN(jte,jde+jstag)+bdyzone
#if defined(INTEL_ALIGN64)
!DEC$ ASSUME_ALIGNED dat:64
!DEC$ UNROLL(4)
!DEC$ IVDEP
#endif
            DO k = kts, k_end
              dat(ids-1,k,j) = dat(ids,k,j) !  here, dat(0) = dat(1), etc
              dat(ids-2,k,j) = dat(ids,k,j)
              dat(ids-3,k,j) = dat(ids,k,j)
            ENDDO
            ENDDO

        ENDIF open_xs


!  now the open_xe boundary copy

        open_xe: IF( ( config_flags%open_xe   .or. &
                       config_flags%specified .or. &
                       config_flags%nested            ) .and.  &
                         ( ite == ide ) .and. open_bc_copy )  THEN

          IF (variable /= 'u' .and. variable /= 'x' ) THEN

            DO j = jts-bdyzone, MIN(jte,jde+jstag)+bdyzone
#if defined(INTEL_ALIGN64)
!DEC$ ASSUME_ALIGNED dat:64
!DEC$ UNROLL(4)
!DEC$ IVDEP
#endif
            DO k = kts, k_end
              dat(ide  ,k,j) = dat(ide-1,k,j)
              dat(ide+1,k,j) = dat(ide-1,k,j)
              dat(ide+2,k,j) = dat(ide-1,k,j)
            ENDDO
            ENDDO

          ELSE

!!!!!!! I am not sure about this one!  JM 20020402
            DO j = MAX(jds,jts-1)-bdyzone, MIN(jte+1,jde+jstag)+bdyzone
            DO k = kts, k_end
              dat(ide+1,k,j) = dat(ide,k,j)
              dat(ide+2,k,j) = dat(ide,k,j)
              dat(ide+3,k,j) = dat(ide,k,j)
            ENDDO
            ENDDO

          END IF

        END IF open_xe

!  end open b.c in X copy into boundary zone addition.  WCS, 19 March 2000

      END IF periodicity_x

!  same procedure in y

!  Set the starting and ending loop indexes in the 'i' direction, so that
!  halo cells on the edge of the domain are also updated.  Begin with a default
!  start and end index for inner tiles, and then modify if the tile is on the
!  edge of the domain.

      i_start = MAX(ids, its-1)
      i_end = MIN(ite+1, ide+istag)
      IF ( its .eq. ids) THEN
        i_start = ims
      END IF
      IF ( ite .eq. ide) THEN
        i_end = ime
      END IF

      periodicity_y:  IF( ( config_flags%periodic_y ) ) THEN
        IF ( ( jds == jps ) .and. ( jde == jpe ) )  THEN      ! test if both north and south on processor
          IF( jts == jds ) then

            DO j = 0, -(bdyzone-1), -1
            DO k = kts, k_end
            DO i = i_start, i_end
              dat(i,k,jds+j-1) = dat(i,k,jde+j-1)
            ENDDO
            ENDDO
            ENDDO

          END IF

          IF( jte == jde ) then

            DO j = -jstag, bdyzone
            DO k = kts, k_end
            DO i = i_start, i_end
              dat(i,k,jde+j+jstag) = dat(i,k,jds+j+jstag)
            ENDDO
            ENDDO
            ENDDO

          END IF

        END IF

      ELSE

        symmetry_ys: IF( ( config_flags%symmetric_ys ) .and.  &
                         ( jts == jds)                   )  THEN

          IF ( jstag == -1 ) THEN

            DO j = 1, bdyzone
            DO k = kts, k_end
            DO i = i_start, i_end
              dat(i,k,jds-j) = dat(i,k,jds+j-1)
            ENDDO                               
            ENDDO
            ENDDO

          ELSE

            IF (variable == 'v') THEN

              DO j = 1, bdyzone
              DO k = kts, k_end
              DO i = i_start, i_end
                dat(i,k,jds-j) = - dat(i,k,jds+j)
              ENDDO              
              ENDDO
              ENDDO

            ELSE

              DO j = 1, bdyzone
              DO k = kts, k_end
              DO i = i_start, i_end
                dat(i,k,jds-j) = dat(i,k,jds+j)
              ENDDO              
              ENDDO
              ENDDO

            END IF

          ENDIF

        ENDIF symmetry_ys

!  now the symmetry boundary at ye

        symmetry_ye: IF( ( config_flags%symmetric_ye ) .and.  &
                         ( jte == jde )                  )  THEN

          IF ( jstag == -1 ) THEN

            DO j = 1, bdyzone
            DO k = kts, k_end
            DO i = i_start, i_end
              dat(i,k,jde+j-1) = dat(i,k,jde-j)
            ENDDO                               
            ENDDO
            ENDDO

          ELSE

            IF ( variable == 'v' ) THEN

              DO j = 1, bdyzone
              DO k = kts, k_end
              DO i = i_start, i_end
                dat(i,k,jde+j) = - dat(i,k,jde-j)
              ENDDO                               
              ENDDO
              ENDDO

            ELSE

              DO j = 1, bdyzone
              DO k = kts, k_end
              DO i = i_start, i_end
                dat(i,k,jde+j) = dat(i,k,jde-j)
              ENDDO                               
              ENDDO
              ENDDO

            END IF

          ENDIF

        END IF symmetry_ye
      
!  set open b.c in Y copy into boundary zone here.  WCS, 19 March 2000

        open_ys: IF( ( config_flags%open_ys   .or. &
                       config_flags%polar     .or. &
                       config_flags%specified .or. &
                       config_flags%nested            ) .and.  &
                         ( jts == jds) .and. open_bc_copy )  THEN

            DO k = kts, k_end
            DO i = i_start, i_end
              dat(i,k,jds-1) = dat(i,k,jds)
              dat(i,k,jds-2) = dat(i,k,jds)
              dat(i,k,jds-3) = dat(i,k,jds)
            ENDDO
            ENDDO

        ENDIF open_ys

!  now the open boundary copy at ye

        open_ye: IF( ( config_flags%open_ye   .or. &
                       config_flags%polar     .or. &
                       config_flags%specified .or. &
                       config_flags%nested            ) .and.  &
                         ( jte == jde ) .and. open_bc_copy )  THEN

          IF (variable /= 'v' .and. variable /= 'y' ) THEN

            DO k = kts, k_end
            DO i = i_start, i_end
              dat(i,k,jde  ) = dat(i,k,jde-1)
              dat(i,k,jde+1) = dat(i,k,jde-1)
              dat(i,k,jde+2) = dat(i,k,jde-1)
            ENDDO                               
            ENDDO

          ELSE

            DO k = kts, k_end
            DO i = i_start, i_end
              dat(i,k,jde+1) = dat(i,k,jde)
              dat(i,k,jde+2) = dat(i,k,jde)
              dat(i,k,jde+3) = dat(i,k,jde)
            ENDDO                               
            ENDDO

          ENDIF

      END IF open_ye

!  end open b.c in Y copy into boundary zone addition.  WCS, 19 March 2000

      END IF periodicity_y

   END SUBROUTINE set_physical_bc3d_cpu

   SUBROUTINE init_module_bc
   END SUBROUTINE init_module_bc

!------------------------------------------------------------------------

! a couple versions of this call to allow a smaller-than-memory dimensioned field (e.g. tile sized)
! to be passed in as the first argument.  Both of these call the _core version defined below.
   SUBROUTINE relax_bdytend   ( field, field_tend,                     &
                                field_bdy_xs, field_bdy_xe,            &
                                field_bdy_ys, field_bdy_ye,            &
                                field_bdy_tend_xs, field_bdy_tend_xe,  &
                                field_bdy_tend_ys, field_bdy_tend_ye,  &
                                variable_in, config_flags,             &
                                spec_bdy_width, spec_zone, relax_zone, &
                                dtbc, fcx, gcx,             &
                                ids,ide, jds,jde, kds,kde,  & ! domain dims
                                ims,ime, jms,jme, kms,kme,  & ! memory dims
                                ips,ipe, jps,jpe, kps,kpe,  & ! patch  dims
                                its,ite, jts,jte, kts,kte   &
                                )

      IMPLICIT NONE

      INTEGER,      INTENT(IN   )    :: ids,ide, jds,jde, kds,kde
      INTEGER,      INTENT(IN   )    :: ims,ime, jms,jme, kms,kme
      INTEGER,      INTENT(IN   )    :: ips,ipe, jps,jpe, kps,kpe
      INTEGER,      INTENT(IN   )    :: its,ite, jts,jte, kts,kte
      INTEGER,      INTENT(IN   )    :: spec_bdy_width, spec_zone, relax_zone
      REAL,         INTENT(IN   )    :: dtbc
      CHARACTER,    INTENT(IN   )    :: variable_in

      REAL,  DIMENSION( ims:ime , kms:kme , jms:jme ), INTENT(IN   ) :: field
      REAL,  DIMENSION( ims:ime , kms:kme , jms:jme ), INTENT(INOUT) :: field_tend
      REAL,  DIMENSION( jms:jme , kds:kde , spec_bdy_width ), INTENT(IN   ) :: field_bdy_xs, field_bdy_xe
      REAL,  DIMENSION( ims:ime , kds:kde , spec_bdy_width ), INTENT(IN   ) :: field_bdy_ys, field_bdy_ye
      REAL,  DIMENSION( jms:jme , kds:kde , spec_bdy_width ), INTENT(IN   ) :: field_bdy_tend_xs, field_bdy_tend_xe
      REAL,  DIMENSION( ims:ime , kds:kde , spec_bdy_width ), INTENT(IN   ) :: field_bdy_tend_ys, field_bdy_tend_ye
      REAL,  DIMENSION( spec_bdy_width ), INTENT(IN   ) :: fcx, gcx
      TYPE( grid_config_rec_type ) config_flags

      CALL relax_bdytend_core   ( field, field_tend,                     &
                                field_bdy_xs, field_bdy_xe,            &
                                field_bdy_ys, field_bdy_ye,            &
                                field_bdy_tend_xs, field_bdy_tend_xe,  &
                                field_bdy_tend_ys, field_bdy_tend_ye,  &
                                variable_in, config_flags,             &
                                spec_bdy_width, spec_zone, relax_zone, &
                                dtbc, fcx, gcx,             &
                                ids,ide, jds,jde, kds,kde,  & ! domain dims
                                ims,ime, jms,jme, kms,kme,  & ! memory dims
                                ips,ipe, jps,jpe, kps,kpe,  & ! patch  dims
                                its,ite, jts,jte, kts,kte,  & ! patch  dims
                                ims,ime, jms,jme, kms,kme )  ! dimension of the field argument
   END SUBROUTINE relax_bdytend

! version that allows tile-sized version of field. Note, caller should define the
! field to be -+1 of tile size in each dimension because routine is going off onto halo
! for example, see relax_bdytend in dyn_em/module_bc_em.F
   SUBROUTINE relax_bdytend_tile   ( field, field_tend,                     &
                                field_bdy_xs, field_bdy_xe,            &
                                field_bdy_ys, field_bdy_ye,            &
                                field_bdy_tend_xs, field_bdy_tend_xe,  &
                                field_bdy_tend_ys, field_bdy_tend_ye,  &
                                variable_in, config_flags,             &
                                spec_bdy_width, spec_zone, relax_zone, &
                                dtbc, fcx, gcx,             &
                                ids,ide, jds,jde, kds,kde,  & ! domain dims
                                ims,ime, jms,jme, kms,kme,  & ! memory dims
                                ips,ipe, jps,jpe, kps,kpe,  & ! patch  dims
                                its,ite, jts,jte, kts,kte,  &
                                iXs,iXe, jXs,jXe, kXs,kXe   &  ! dims of first argument
                                )

      INTEGER,      INTENT(IN   )    :: ids,ide, jds,jde, kds,kde
      INTEGER,      INTENT(IN   )    :: ims,ime, jms,jme, kms,kme
      INTEGER,      INTENT(IN   )    :: ips,ipe, jps,jpe, kps,kpe
      INTEGER,      INTENT(IN   )    :: its,ite, jts,jte, kts,kte
      INTEGER,      INTENT(IN   )    :: iXs,iXe, jXs,jXe, kXs,kXe
      INTEGER,      INTENT(IN   )    :: spec_bdy_width, spec_zone, relax_zone
      REAL,         INTENT(IN   )    :: dtbc
      CHARACTER,    INTENT(IN   )    :: variable_in

      REAL,  DIMENSION( iXs:iXe , kXs:kXe , jXs:jXe ), INTENT(IN   ) :: field
      REAL,  DIMENSION( ims:ime , kms:kme , jms:jme ), INTENT(INOUT) :: field_tend
      REAL,  DIMENSION( jms:jme , kds:kde , spec_bdy_width ), INTENT(IN   ) :: field_bdy_xs, field_bdy_xe
      REAL,  DIMENSION( ims:ime , kds:kde , spec_bdy_width ), INTENT(IN   ) :: field_bdy_ys, field_bdy_ye
      REAL,  DIMENSION( jms:jme , kds:kde , spec_bdy_width ), INTENT(IN   ) :: field_bdy_tend_xs, field_bdy_tend_xe
      REAL,  DIMENSION( ims:ime , kds:kde , spec_bdy_width ), INTENT(IN   ) :: field_bdy_tend_ys, field_bdy_tend_ye
      REAL,  DIMENSION( spec_bdy_width ), INTENT(IN   ) :: fcx, gcx
      TYPE( grid_config_rec_type ) config_flags

      CALL relax_bdytend_core   ( field, field_tend,                     &
                                field_bdy_xs, field_bdy_xe,            &
                                field_bdy_ys, field_bdy_ye,            &
                                field_bdy_tend_xs, field_bdy_tend_xe,  &
                                field_bdy_tend_ys, field_bdy_tend_ye,  &
                                variable_in, config_flags,             &
                                spec_bdy_width, spec_zone, relax_zone, &
                                dtbc, fcx, gcx,             &
                                ids,ide, jds,jde, kds,kde,  & ! domain dims
                                ims,ime, jms,jme, kms,kme,  & ! memory dims
                                ips,ipe, jps,jpe, kps,kpe,  & ! patch  dims
                                its,ite, jts,jte, kts,kte,  &
                                iXs,iXe, jXs,jXe, kXs,kXe )  ! dimension of the field argument
   END SUBROUTINE relax_bdytend_tile

!=== BEGIN GPU DISPATCH relax_bdytend_core (generated by gpu/tools/gen_dispatch.py; do not edit) ===
SUBROUTINE relax_bdytend_core (field, field_tend, field_bdy_xs, field_bdy_xe, field_bdy_ys, &
     field_bdy_ye, field_bdy_tend_xs, field_bdy_tend_xe, field_bdy_tend_ys, &
     field_bdy_tend_ye, variable_in, config_flags, spec_bdy_width, spec_zone, relax_zone, &
     dtbc, fcx, gcx, ids, ide, jds, jde, kds, kde, ims, ime, jms, jme, kms, kme, ips, ipe, &
     jps, jpe, kps, kpe, its, ite, jts, jte, kts, kte, ixs, ixe, jxs, jxe, kxs, kxe)
#ifdef WRF_HIP
  USE module_gpu_state
#endif
  IMPLICIT NONE
  INTEGER, INTENT(IN) :: spec_bdy_width
  INTEGER, INTENT(IN) :: spec_zone
  INTEGER, INTENT(IN) :: relax_zone
  INTEGER, INTENT(IN) :: ids
  INTEGER, INTENT(IN) :: ide
  INTEGER, INTENT(IN) :: jds
  INTEGER, INTENT(IN) :: jde
  INTEGER, INTENT(IN) :: kds
  INTEGER, INTENT(IN) :: kde
  INTEGER, INTENT(IN) :: ims
  INTEGER, INTENT(IN) :: ime
  INTEGER, INTENT(IN) :: jms
  INTEGER, INTENT(IN) :: jme
  INTEGER, INTENT(IN) :: kms
  INTEGER, INTENT(IN) :: kme
  INTEGER, INTENT(IN) :: ips
  INTEGER, INTENT(IN) :: ipe
  INTEGER, INTENT(IN) :: jps
  INTEGER, INTENT(IN) :: jpe
  INTEGER, INTENT(IN) :: kps
  INTEGER, INTENT(IN) :: kpe
  INTEGER, INTENT(IN) :: its
  INTEGER, INTENT(IN) :: ite
  INTEGER, INTENT(IN) :: jts
  INTEGER, INTENT(IN) :: jte
  INTEGER, INTENT(IN) :: kts
  INTEGER, INTENT(IN) :: kte
  INTEGER, INTENT(IN) :: ixs
  INTEGER, INTENT(IN) :: ixe
  INTEGER, INTENT(IN) :: jxs
  INTEGER, INTENT(IN) :: jxe
  INTEGER, INTENT(IN) :: kxs
  INTEGER, INTENT(IN) :: kxe
  REAL, DIMENSION(iXs:iXe,kXs:kXe,jXs:jXe), INTENT(IN) :: field
  REAL, DIMENSION(ims:ime,kms:kme,jms:jme), INTENT(INOUT) :: field_tend
  REAL, DIMENSION(jms:jme,kds:kde,spec_bdy_width), INTENT(IN) :: field_bdy_xs
  REAL, DIMENSION(jms:jme,kds:kde,spec_bdy_width), INTENT(IN) :: field_bdy_xe
  REAL, DIMENSION(ims:ime,kds:kde,spec_bdy_width), INTENT(IN) :: field_bdy_ys
  REAL, DIMENSION(ims:ime,kds:kde,spec_bdy_width), INTENT(IN) :: field_bdy_ye
  REAL, DIMENSION(jms:jme,kds:kde,spec_bdy_width), INTENT(IN) :: field_bdy_tend_xs
  REAL, DIMENSION(jms:jme,kds:kde,spec_bdy_width), INTENT(IN) :: field_bdy_tend_xe
  REAL, DIMENSION(ims:ime,kds:kde,spec_bdy_width), INTENT(IN) :: field_bdy_tend_ys
  REAL, DIMENSION(ims:ime,kds:kde,spec_bdy_width), INTENT(IN) :: field_bdy_tend_ye
  CHARACTER, INTENT(IN) :: variable_in
  type(grid_config_rec_type) :: config_flags
  REAL, INTENT(IN) :: dtbc
  REAL, DIMENSION(spec_bdy_width), INTENT(IN) :: fcx
  REAL, DIMENSION(spec_bdy_width), INTENT(IN) :: gcx
#ifdef WRF_HIP
  INTERFACE
    SUBROUTINE relax_bdytend_core_hip (field, field_tend, field_bdy_xs, field_bdy_xe, &
     field_bdy_ys, field_bdy_ye, field_bdy_tend_xs, field_bdy_tend_xe, field_bdy_tend_ys, &
     field_bdy_tend_ye, variable_in, spec_bdy_width, spec_zone, relax_zone, dtbc, fcx, gcx, &
     ips, ipe, jps, jpe, kps, kpe, ixs, ixe, jxs, jxe, kxs, kxe, cfl, d) BIND(C, NAME='relax_bdytend_core_hip')
      IMPORT :: gpu_dims
      REAL :: field(*)
      REAL :: field_tend(*)
      REAL :: field_bdy_xs(*)
      REAL :: field_bdy_xe(*)
      REAL :: field_bdy_ys(*)
      REAL :: field_bdy_ye(*)
      REAL :: field_bdy_tend_xs(*)
      REAL :: field_bdy_tend_xe(*)
      REAL :: field_bdy_tend_ys(*)
      REAL :: field_bdy_tend_ye(*)
      INTEGER :: variable_in
      INTEGER :: spec_bdy_width
      INTEGER :: spec_zone
      INTEGER :: relax_zone
      REAL :: dtbc
      REAL :: fcx(*)
      REAL :: gcx(*)
      INTEGER :: ips
      INTEGER :: ipe
      INTEGER :: jps
      INTEGER :: jpe
      INTEGER :: kps
      INTEGER :: kpe
      INTEGER :: ixs
      INTEGER :: ixe
      INTEGER :: jxs
      INTEGER :: jxe
      INTEGER :: kxs
      INTEGER :: kxe
      INTEGER :: cfl(*)
      TYPE(gpu_dims) :: d
    END SUBROUTINE
  END INTERFACE
  TYPE(gpu_dims) :: d
  INTEGER :: ie, je, ke
  LOGICAL :: gon
  INTEGER :: cfl(1)
  CHARACTER(LEN=*), PARAMETER :: kn = 'relax_bdytend_core'
#ifdef WRF_HIP
  CALL wrf_tic()
#endif
  ie = MIN(ite,ide-1) ; je = MIN(jte,jde-1) ; ke = MIN(kte,kde-1)
  gon = gpu_kernel_on(kn)
  IF ( gon ) THEN
    CALL gpu_dims_set(d, ids,ide, jds,jde, kds,kde, ims,ime, jms,jme, kms,kme, &
                         its,ite, jts,jte, kts,kte)
    cfl(1) = MERGE(1, 0, config_flags%periodic_x)
    IF ( wrf_gpu_mode == GPU_SHADOW ) THEN
      CALL gpu_in_r(field, SIZE(field), 'field')
      CALL gpu_in_r(field_tend, SIZE(field_tend), 'field_tend')
      CALL gpu_in_r(field_bdy_xs, SIZE(field_bdy_xs), 'field_bdy_xs')
      CALL gpu_in_r(field_bdy_xe, SIZE(field_bdy_xe), 'field_bdy_xe')
      CALL gpu_in_r(field_bdy_ys, SIZE(field_bdy_ys), 'field_bdy_ys')
      CALL gpu_in_r(field_bdy_ye, SIZE(field_bdy_ye), 'field_bdy_ye')
      CALL gpu_in_r(field_bdy_tend_xs, SIZE(field_bdy_tend_xs), 'field_bdy_tend_xs')
      CALL gpu_in_r(field_bdy_tend_xe, SIZE(field_bdy_tend_xe), 'field_bdy_tend_xe')
      CALL gpu_in_r(field_bdy_tend_ys, SIZE(field_bdy_tend_ys), 'field_bdy_tend_ys')
      CALL gpu_in_r(field_bdy_tend_ye, SIZE(field_bdy_tend_ye), 'field_bdy_tend_ye')
      CALL gpu_in_r(fcx, SIZE(fcx), 'fcx')
      CALL gpu_in_r(gcx, SIZE(gcx), 'gcx')
    ELSE   ! resident: present-or-copyin, outputs become device-dirty
      CALL gpu_acquire_r(field, SIZE(field), 'field', 0)
      CALL gpu_acquire_r(field_tend, SIZE(field_tend), 'field_tend', 1)
      CALL gpu_acquire_r(field_bdy_xs, SIZE(field_bdy_xs), 'field_bdy_xs', 0)
      CALL gpu_acquire_r(field_bdy_xe, SIZE(field_bdy_xe), 'field_bdy_xe', 0)
      CALL gpu_acquire_r(field_bdy_ys, SIZE(field_bdy_ys), 'field_bdy_ys', 0)
      CALL gpu_acquire_r(field_bdy_ye, SIZE(field_bdy_ye), 'field_bdy_ye', 0)
      CALL gpu_acquire_r(field_bdy_tend_xs, SIZE(field_bdy_tend_xs), 'field_bdy_tend_xs', 0)
      CALL gpu_acquire_r(field_bdy_tend_xe, SIZE(field_bdy_tend_xe), 'field_bdy_tend_xe', 0)
      CALL gpu_acquire_r(field_bdy_tend_ys, SIZE(field_bdy_tend_ys), 'field_bdy_tend_ys', 0)
      CALL gpu_acquire_r(field_bdy_tend_ye, SIZE(field_bdy_tend_ye), 'field_bdy_tend_ye', 0)
      CALL gpu_acquire_r(fcx, SIZE(fcx), 'fcx', 0)
      CALL gpu_acquire_r(gcx, SIZE(gcx), 'gcx', 0)
    END IF
    CALL relax_bdytend_core_hip(field, field_tend, field_bdy_xs, field_bdy_xe, &
         field_bdy_ys, field_bdy_ye, field_bdy_tend_xs, field_bdy_tend_xe, &
         field_bdy_tend_ys, field_bdy_tend_ye, ICHAR(variable_in), spec_bdy_width, &
         spec_zone, relax_zone, dtbc, fcx, gcx, ips, ipe, jps, jpe, kps, kpe, ixs, ixe, &
         jxs, jxe, kxs, kxe, cfl, d)
    IF ( wrf_gpu_mode == GPU_RESIDENT ) THEN
      CALL gpu_call_end   ! flushes to host unless inside a residency region
      GO TO 9999
    END IF
    CALL gpu_sync   ! host inputs must not change before the async copies finish
  ELSE IF ( wrf_gpu_mode == GPU_RESIDENT ) THEN   ! kernel disabled: host fallback
    CALL gpu_site('fb_relax_bdytend_core')
    CALL gpu_host_read_r(field, SIZE(field))
    CALL gpu_host_read_r(field_tend, SIZE(field_tend))
    CALL gpu_host_read_r(field_bdy_xs, SIZE(field_bdy_xs))
    CALL gpu_host_read_r(field_bdy_xe, SIZE(field_bdy_xe))
    CALL gpu_host_read_r(field_bdy_ys, SIZE(field_bdy_ys))
    CALL gpu_host_read_r(field_bdy_ye, SIZE(field_bdy_ye))
    CALL gpu_host_read_r(field_bdy_tend_xs, SIZE(field_bdy_tend_xs))
    CALL gpu_host_read_r(field_bdy_tend_xe, SIZE(field_bdy_tend_xe))
    CALL gpu_host_read_r(field_bdy_tend_ys, SIZE(field_bdy_tend_ys))
    CALL gpu_host_read_r(field_bdy_tend_ye, SIZE(field_bdy_tend_ye))
    CALL gpu_host_read_r(fcx, SIZE(fcx))
    CALL gpu_host_read_r(gcx, SIZE(gcx))
    CALL relax_bdytend_core_cpu(field, field_tend, field_bdy_xs, field_bdy_xe, &
         field_bdy_ys, field_bdy_ye, field_bdy_tend_xs, field_bdy_tend_xe, &
         field_bdy_tend_ys, field_bdy_tend_ye, variable_in, config_flags, spec_bdy_width, &
         spec_zone, relax_zone, dtbc, fcx, gcx, ids, ide, jds, jde, kds, kde, ims, ime, &
         jms, jme, kms, kme, ips, ipe, jps, jpe, kps, kpe, its, ite, jts, jte, kts, kte, &
         ixs, ixe, jxs, jxe, kxs, kxe)
    CALL gpu_host_wrote_r(field_tend, SIZE(field_tend))
    GO TO 9999
  END IF
#endif
  CALL relax_bdytend_core_cpu(field, field_tend, field_bdy_xs, field_bdy_xe, field_bdy_ys, &
       field_bdy_ye, field_bdy_tend_xs, field_bdy_tend_xe, field_bdy_tend_ys, &
       field_bdy_tend_ye, variable_in, config_flags, spec_bdy_width, spec_zone, relax_zone, &
       dtbc, fcx, gcx, ids, ide, jds, jde, kds, kde, ims, ime, jms, jme, kms, kme, ips, &
       ipe, jps, jpe, kps, kpe, its, ite, jts, jte, kts, kte, ixs, ixe, jxs, jxe, kxs, kxe)
#ifdef WRF_HIP
  IF ( gon .AND. wrf_gpu_mode == GPU_SHADOW ) THEN
    CALL gpu_check3(kn, 'field_tend', field_tend, ims,ime,kms,kme,jms,jme, its,ite, kts,kte, jts,jte)
  END IF
#endif
9999 CONTINUE
#ifdef WRF_HIP
  CALL wrf_toc('relax_bdytend_core')
#endif
END SUBROUTINE relax_bdytend_core
!=== END GPU DISPATCH relax_bdytend_core ===
   SUBROUTINE relax_bdytend_core_cpu   ( field, field_tend,                     &
                                field_bdy_xs, field_bdy_xe,            &
                                field_bdy_ys, field_bdy_ye,            &
                                field_bdy_tend_xs, field_bdy_tend_xe,  &
                                field_bdy_tend_ys, field_bdy_tend_ye,  &
                                variable_in, config_flags,             &
                                spec_bdy_width, spec_zone, relax_zone, &
                                dtbc, fcx, gcx,             &
                                ids,ide, jds,jde, kds,kde,  & ! domain dims
                                ims,ime, jms,jme, kms,kme,  & ! memory dims
                                ips,ipe, jps,jpe, kps,kpe,  & ! patch  dims
                                its,ite, jts,jte, kts,kte,  & ! patch  dims
                                iXs,iXe, jXs,jXe, kXs,kXe   & ! field (1st arg) dims; might be tile or patch
                                )

!  This subroutine adds the tendencies in the boundary relaxation region, for specified
!  boundary conditions.  
!  spec_bdy_width is only used to dimension the boundary arrays.
!  relax_zone is the inner edge of the boundary relaxation zone treated here.
!  spec_zone is the width of the outer specified b.c.s that are not changed here.
!  (JD July 2000)

      IMPLICIT NONE

      INTEGER,      INTENT(IN   )    :: ids,ide, jds,jde, kds,kde
      INTEGER,      INTENT(IN   )    :: ims,ime, jms,jme, kms,kme
      INTEGER,      INTENT(IN   )    :: ips,ipe, jps,jpe, kps,kpe
      INTEGER,      INTENT(IN   )    :: its,ite, jts,jte, kts,kte
      INTEGER,      INTENT(IN   )    :: iXs,iXe, jXs,jXe, kXs,kXe
      INTEGER,      INTENT(IN   )    :: spec_bdy_width, spec_zone, relax_zone
      REAL,         INTENT(IN   )    :: dtbc
      CHARACTER,    INTENT(IN   )    :: variable_in


      REAL,  DIMENSION( iXs:iXe , kXs:kXe , jXs:jXe ), INTENT(IN   ) :: field
      REAL,  DIMENSION( ims:ime , kms:kme , jms:jme ), INTENT(INOUT) :: field_tend
      REAL,  DIMENSION( jms:jme , kds:kde , spec_bdy_width ), INTENT(IN   ) :: field_bdy_xs, field_bdy_xe
      REAL,  DIMENSION( ims:ime , kds:kde , spec_bdy_width ), INTENT(IN   ) :: field_bdy_ys, field_bdy_ye
      REAL,  DIMENSION( jms:jme , kds:kde , spec_bdy_width ), INTENT(IN   ) :: field_bdy_tend_xs, field_bdy_tend_xe
      REAL,  DIMENSION( ims:ime , kds:kde , spec_bdy_width ), INTENT(IN   ) :: field_bdy_tend_ys, field_bdy_tend_ye
      REAL,  DIMENSION( spec_bdy_width ), INTENT(IN   ) :: fcx, gcx
      TYPE( grid_config_rec_type ) config_flags

      CHARACTER  :: variable
      INTEGER    :: i, j, k, ibs, ibe, jbs, jbe, itf, jtf, ktf, im1, ip1
      INTEGER    :: b_dist, b_limit
      REAL       :: fls0, fls1, fls2, fls3, fls4
      LOGICAL    :: periodic_x

      periodic_x = config_flags%periodic_x
      variable = variable_in

      IF (variable == 'U') variable = 'u'
      IF (variable == 'V') variable = 'v'
      IF (variable == 'M') variable = 'm'
      IF (variable == 'H') variable = 'h'

      ibs = ids
      ibe = ide-1
      itf = min(ite,ide-1)
      jbs = jds
      jbe = jde-1
      jtf = min(jte,jde-1)
      ktf = kde-1
      IF (variable == 'u') ibe = ide
      IF (variable == 'u') itf = min(ite,ide)
      IF (variable == 'v') jbe = jde
      IF (variable == 'v') jtf = min(jte,jde)
      IF (variable == 'm') ktf = kte
      IF (variable == 'h') ktf = kte


      IF (jts - jbs .lt. relax_zone) THEN
! Y-start boundary
        DO j = max(jts,jbs+spec_zone), min(jtf,jbs+relax_zone-1)
          b_dist = j - jbs
          b_limit = b_dist
          IF(periodic_x)b_limit = 0
          DO k = kts, ktf
            DO i = max(its,b_limit+ibs), min(itf,ibe-b_limit)
              im1 = max(i-1,ibs)
              ip1 = min(i+1,ibe)
              fls0 = field_bdy_ys(i, k, b_dist+1) &
                   + dtbc * field_bdy_tend_ys(i, k, b_dist+1) &
                   - field(i,k,j)
              fls1 = field_bdy_ys(im1, k, b_dist+1) &
                   + dtbc * field_bdy_tend_ys(im1, k, b_dist+1) &
                   - field(im1,k,j)
              fls2 = field_bdy_ys(ip1, k, b_dist+1) &
                   + dtbc * field_bdy_tend_ys(ip1, k, b_dist+1) &
                   - field(ip1,k,j)
              fls3 = field_bdy_ys(i, k, b_dist) &
                   + dtbc * field_bdy_tend_ys(i, k, b_dist) &
                   - field(i,k,j-1)
              fls4 = field_bdy_ys(i, k, b_dist+2) &
                   + dtbc * field_bdy_tend_ys(i, k, b_dist+2) &
                   - field(i,k,j+1)
              field_tend(i,k,j) = field_tend(i,k,j) &
                                + fcx(b_dist+1)*fls0 &
                                - gcx(b_dist+1)*(fls1+fls2+fls3+fls4-4.*fls0)
            ENDDO
          ENDDO
        ENDDO
      ENDIF

      IF (jbe - jtf .lt. relax_zone) THEN


! Y-end boundary
        DO j = max(jts,jbe-relax_zone+1), min(jtf,jbe-spec_zone)
          b_dist = jbe - j
          b_limit = b_dist
          IF(periodic_x)b_limit = 0


          DO k = kts, ktf
            DO i = max(its,b_limit+ibs), min(itf,ibe-b_limit)
              im1 = max(i-1,ibs)
              ip1 = min(i+1,ibe)
              fls0 = field_bdy_ye(i, k, b_dist+1) &
                   + dtbc * field_bdy_tend_ye(i, k, b_dist+1) &
                   - field(i,k,j)
              fls1 = field_bdy_ye(im1, k, b_dist+1) &
                   + dtbc * field_bdy_tend_ye(im1, k, b_dist+1) &
                   - field(im1,k,j)
              fls2 = field_bdy_ye(ip1, k, b_dist+1) &
                   + dtbc * field_bdy_tend_ye(ip1, k, b_dist+1) &
                   - field(ip1,k,j)
              fls3 = field_bdy_ye(i, k, b_dist) &
                   + dtbc * field_bdy_tend_ye(i, k, b_dist) &
                   - field(i,k,j+1)
              fls4 = field_bdy_ye(i, k, b_dist+2) &
                   + dtbc * field_bdy_tend_ye(i, k, b_dist+2) &
                   - field(i,k,j-1)
              field_tend(i,k,j) = field_tend(i,k,j) &
                                + fcx(b_dist+1)*fls0 &
                                - gcx(b_dist+1)*(fls1+fls2+fls3+fls4-4.*fls0)

            ENDDO
          ENDDO
        ENDDO
      ENDIF

    IF(.NOT.periodic_x)THEN
      IF (its - ibs .lt. relax_zone) THEN
! X-start boundary
        DO i = max(its,ibs+spec_zone), min(itf,ibs+relax_zone-1)
          b_dist = i - ibs
          DO k = kts, ktf
            DO j = max(jts,b_dist+jbs+1), min(jtf,jbe-b_dist-1)
              fls0 = field_bdy_xs(j, k, b_dist+1) &
                   + dtbc * field_bdy_tend_xs(j, k, b_dist+1) &
                   - field(i,k,j)
              fls1 = field_bdy_xs(j-1, k, b_dist+1) &
                   + dtbc * field_bdy_tend_xs(j-1, k, b_dist+1) &
                   - field(i,k,j-1)
              fls2 = field_bdy_xs(j+1, k, b_dist+1) &
                   + dtbc * field_bdy_tend_xs(j+1, k, b_dist+1) &
                   - field(i,k,j+1)
              fls3 = field_bdy_xs(j, k, b_dist) &
                   + dtbc * field_bdy_tend_xs(j, k, b_dist) &
                   - field(i-1,k,j)
              fls4 = field_bdy_xs(j, k, b_dist+2) &
                   + dtbc * field_bdy_tend_xs(j, k, b_dist+2) &
                   - field(i+1,k,j)
              field_tend(i,k,j) = field_tend(i,k,j) &
                                + fcx(b_dist+1)*fls0 &
                                - gcx(b_dist+1)*(fls1+fls2+fls3+fls4-4.*fls0)

            ENDDO
          ENDDO
        ENDDO
      ENDIF

      IF (ibe - itf .lt. relax_zone) THEN
! X-end boundary
        DO i = max(its,ibe-relax_zone+1), min(itf,ibe-spec_zone)
          b_dist = ibe - i
          DO k = kts, ktf
            DO j = max(jts,b_dist+jbs+1), min(jtf,jbe-b_dist-1)
              fls0 = field_bdy_xe(j, k, b_dist+1) &
                   + dtbc * field_bdy_tend_xe(j, k, b_dist+1) &
                   - field(i,k,j)
              fls1 = field_bdy_xe(j-1, k, b_dist+1) &
                   + dtbc * field_bdy_tend_xe(j-1, k, b_dist+1) &
                   - field(i,k,j-1)
              fls2 = field_bdy_xe(j+1, k, b_dist+1) &
                   + dtbc * field_bdy_tend_xe(j+1, k, b_dist+1) &
                   - field(i,k,j+1)
              fls3 = field_bdy_xe(j, k, b_dist) &
                   + dtbc * field_bdy_tend_xe(j, k, b_dist) &
                   - field(i+1,k,j)
              fls4 = field_bdy_xe(j, k, b_dist+2) &
                   + dtbc * field_bdy_tend_xe(j, k, b_dist+2) &
                   - field(i-1,k,j)
              field_tend(i,k,j) = field_tend(i,k,j) &
                                + fcx(b_dist+1)*fls0 &
                                - gcx(b_dist+1)*(fls1+fls2+fls3+fls4-4.*fls0)
            ENDDO
          ENDDO
        ENDDO
      ENDIF
    ENDIF



   END SUBROUTINE relax_bdytend_core_cpu
!------------------------------------------------------------------------

!=== BEGIN GPU DISPATCH spec_bdytend (generated by gpu/tools/gen_dispatch.py; do not edit) ===
SUBROUTINE spec_bdytend (field_tend, field_bdy_xs, field_bdy_xe, field_bdy_ys, &
     field_bdy_ye, field_bdy_tend_xs, field_bdy_tend_xe, field_bdy_tend_ys, &
     field_bdy_tend_ye, variable_in, config_flags, spec_bdy_width, spec_zone, ids, ide, &
     jds, jde, kds, kde, ims, ime, jms, jme, kms, kme, ips, ipe, jps, jpe, kps, kpe, its, &
     ite, jts, jte, kts, kte)
#ifdef WRF_HIP
  USE module_gpu_state
#endif
  IMPLICIT NONE
  INTEGER, INTENT(IN) :: spec_bdy_width
  INTEGER, INTENT(IN) :: spec_zone
  INTEGER, INTENT(IN) :: ids
  INTEGER, INTENT(IN) :: ide
  INTEGER, INTENT(IN) :: jds
  INTEGER, INTENT(IN) :: jde
  INTEGER, INTENT(IN) :: kds
  INTEGER, INTENT(IN) :: kde
  INTEGER, INTENT(IN) :: ims
  INTEGER, INTENT(IN) :: ime
  INTEGER, INTENT(IN) :: jms
  INTEGER, INTENT(IN) :: jme
  INTEGER, INTENT(IN) :: kms
  INTEGER, INTENT(IN) :: kme
  INTEGER, INTENT(IN) :: ips
  INTEGER, INTENT(IN) :: ipe
  INTEGER, INTENT(IN) :: jps
  INTEGER, INTENT(IN) :: jpe
  INTEGER, INTENT(IN) :: kps
  INTEGER, INTENT(IN) :: kpe
  INTEGER, INTENT(IN) :: its
  INTEGER, INTENT(IN) :: ite
  INTEGER, INTENT(IN) :: jts
  INTEGER, INTENT(IN) :: jte
  INTEGER, INTENT(IN) :: kts
  INTEGER, INTENT(IN) :: kte
  REAL, DIMENSION(ims:ime,kms:kme,jms:jme), INTENT(OUT) :: field_tend
  REAL, DIMENSION(jms:jme,kds:kde,spec_bdy_width), INTENT(IN) :: field_bdy_xs
  REAL, DIMENSION(jms:jme,kds:kde,spec_bdy_width), INTENT(IN) :: field_bdy_xe
  REAL, DIMENSION(ims:ime,kds:kde,spec_bdy_width), INTENT(IN) :: field_bdy_ys
  REAL, DIMENSION(ims:ime,kds:kde,spec_bdy_width), INTENT(IN) :: field_bdy_ye
  REAL, DIMENSION(jms:jme,kds:kde,spec_bdy_width), INTENT(IN) :: field_bdy_tend_xs
  REAL, DIMENSION(jms:jme,kds:kde,spec_bdy_width), INTENT(IN) :: field_bdy_tend_xe
  REAL, DIMENSION(ims:ime,kds:kde,spec_bdy_width), INTENT(IN) :: field_bdy_tend_ys
  REAL, DIMENSION(ims:ime,kds:kde,spec_bdy_width), INTENT(IN) :: field_bdy_tend_ye
  CHARACTER, INTENT(IN) :: variable_in
  type(grid_config_rec_type) :: config_flags
#ifdef WRF_HIP
  INTERFACE
    SUBROUTINE spec_bdytend_hip (field_tend, field_bdy_xs, field_bdy_xe, field_bdy_ys, &
     field_bdy_ye, field_bdy_tend_xs, field_bdy_tend_xe, field_bdy_tend_ys, &
     field_bdy_tend_ye, variable_in, spec_bdy_width, spec_zone, ips, ipe, jps, jpe, kps, &
     kpe, cfl, d) BIND(C, NAME='spec_bdytend_hip')
      IMPORT :: gpu_dims
      REAL :: field_tend(*)
      REAL :: field_bdy_xs(*)
      REAL :: field_bdy_xe(*)
      REAL :: field_bdy_ys(*)
      REAL :: field_bdy_ye(*)
      REAL :: field_bdy_tend_xs(*)
      REAL :: field_bdy_tend_xe(*)
      REAL :: field_bdy_tend_ys(*)
      REAL :: field_bdy_tend_ye(*)
      INTEGER :: variable_in
      INTEGER :: spec_bdy_width
      INTEGER :: spec_zone
      INTEGER :: ips
      INTEGER :: ipe
      INTEGER :: jps
      INTEGER :: jpe
      INTEGER :: kps
      INTEGER :: kpe
      INTEGER :: cfl(*)
      TYPE(gpu_dims) :: d
    END SUBROUTINE
  END INTERFACE
  TYPE(gpu_dims) :: d
  INTEGER :: ie, je, ke
  LOGICAL :: gon
  INTEGER :: cfl(1)
  CHARACTER(LEN=*), PARAMETER :: kn = 'spec_bdytend'
#ifdef WRF_HIP
  CALL wrf_tic()
#endif
  ie = MIN(ite,ide-1) ; je = MIN(jte,jde-1) ; ke = MIN(kte,kde-1)
  gon = gpu_kernel_on(kn)
  IF ( gon ) THEN
    CALL gpu_dims_set(d, ids,ide, jds,jde, kds,kde, ims,ime, jms,jme, kms,kme, &
                         its,ite, jts,jte, kts,kte)
    cfl(1) = MERGE(1, 0, config_flags%periodic_x)
    IF ( wrf_gpu_mode == GPU_SHADOW ) THEN
      CALL gpu_in_r(field_tend, SIZE(field_tend), 'field_tend')
      CALL gpu_in_r(field_bdy_xs, SIZE(field_bdy_xs), 'field_bdy_xs')
      CALL gpu_in_r(field_bdy_xe, SIZE(field_bdy_xe), 'field_bdy_xe')
      CALL gpu_in_r(field_bdy_ys, SIZE(field_bdy_ys), 'field_bdy_ys')
      CALL gpu_in_r(field_bdy_ye, SIZE(field_bdy_ye), 'field_bdy_ye')
      CALL gpu_in_r(field_bdy_tend_xs, SIZE(field_bdy_tend_xs), 'field_bdy_tend_xs')
      CALL gpu_in_r(field_bdy_tend_xe, SIZE(field_bdy_tend_xe), 'field_bdy_tend_xe')
      CALL gpu_in_r(field_bdy_tend_ys, SIZE(field_bdy_tend_ys), 'field_bdy_tend_ys')
      CALL gpu_in_r(field_bdy_tend_ye, SIZE(field_bdy_tend_ye), 'field_bdy_tend_ye')
    ELSE   ! resident: present-or-copyin, outputs become device-dirty
      CALL gpu_acquire_r(field_tend, SIZE(field_tend), 'field_tend', 1)
      CALL gpu_acquire_r(field_bdy_xs, SIZE(field_bdy_xs), 'field_bdy_xs', 0)
      CALL gpu_acquire_r(field_bdy_xe, SIZE(field_bdy_xe), 'field_bdy_xe', 0)
      CALL gpu_acquire_r(field_bdy_ys, SIZE(field_bdy_ys), 'field_bdy_ys', 0)
      CALL gpu_acquire_r(field_bdy_ye, SIZE(field_bdy_ye), 'field_bdy_ye', 0)
      CALL gpu_acquire_r(field_bdy_tend_xs, SIZE(field_bdy_tend_xs), 'field_bdy_tend_xs', 0)
      CALL gpu_acquire_r(field_bdy_tend_xe, SIZE(field_bdy_tend_xe), 'field_bdy_tend_xe', 0)
      CALL gpu_acquire_r(field_bdy_tend_ys, SIZE(field_bdy_tend_ys), 'field_bdy_tend_ys', 0)
      CALL gpu_acquire_r(field_bdy_tend_ye, SIZE(field_bdy_tend_ye), 'field_bdy_tend_ye', 0)
    END IF
    CALL spec_bdytend_hip(field_tend, field_bdy_xs, field_bdy_xe, field_bdy_ys, &
         field_bdy_ye, field_bdy_tend_xs, field_bdy_tend_xe, field_bdy_tend_ys, &
         field_bdy_tend_ye, ICHAR(variable_in), spec_bdy_width, spec_zone, ips, ipe, jps, &
         jpe, kps, kpe, cfl, d)
    IF ( wrf_gpu_mode == GPU_RESIDENT ) THEN
      CALL gpu_call_end   ! flushes to host unless inside a residency region
      GO TO 9999
    END IF
    CALL gpu_sync   ! host inputs must not change before the async copies finish
  ELSE IF ( wrf_gpu_mode == GPU_RESIDENT ) THEN   ! kernel disabled: host fallback
    CALL gpu_site('fb_spec_bdytend')
    CALL gpu_host_read_r(field_tend, SIZE(field_tend))
    CALL gpu_host_read_r(field_bdy_xs, SIZE(field_bdy_xs))
    CALL gpu_host_read_r(field_bdy_xe, SIZE(field_bdy_xe))
    CALL gpu_host_read_r(field_bdy_ys, SIZE(field_bdy_ys))
    CALL gpu_host_read_r(field_bdy_ye, SIZE(field_bdy_ye))
    CALL gpu_host_read_r(field_bdy_tend_xs, SIZE(field_bdy_tend_xs))
    CALL gpu_host_read_r(field_bdy_tend_xe, SIZE(field_bdy_tend_xe))
    CALL gpu_host_read_r(field_bdy_tend_ys, SIZE(field_bdy_tend_ys))
    CALL gpu_host_read_r(field_bdy_tend_ye, SIZE(field_bdy_tend_ye))
    CALL spec_bdytend_cpu(field_tend, field_bdy_xs, field_bdy_xe, field_bdy_ys, &
         field_bdy_ye, field_bdy_tend_xs, field_bdy_tend_xe, field_bdy_tend_ys, &
         field_bdy_tend_ye, variable_in, config_flags, spec_bdy_width, spec_zone, ids, ide, &
         jds, jde, kds, kde, ims, ime, jms, jme, kms, kme, ips, ipe, jps, jpe, kps, kpe, &
         its, ite, jts, jte, kts, kte)
    CALL gpu_host_wrote_r(field_tend, SIZE(field_tend))
    GO TO 9999
  END IF
#endif
  CALL spec_bdytend_cpu(field_tend, field_bdy_xs, field_bdy_xe, field_bdy_ys, field_bdy_ye, &
       field_bdy_tend_xs, field_bdy_tend_xe, field_bdy_tend_ys, field_bdy_tend_ye, &
       variable_in, config_flags, spec_bdy_width, spec_zone, ids, ide, jds, jde, kds, kde, &
       ims, ime, jms, jme, kms, kme, ips, ipe, jps, jpe, kps, kpe, its, ite, jts, jte, kts, &
       kte)
#ifdef WRF_HIP
  IF ( gon .AND. wrf_gpu_mode == GPU_SHADOW ) THEN
    CALL gpu_check3(kn, 'field_tend', field_tend, ims,ime,kms,kme,jms,jme, its,ite, kts,kte, jts,jte)
  END IF
#endif
9999 CONTINUE
#ifdef WRF_HIP
  CALL wrf_toc('spec_bdytend')
#endif
END SUBROUTINE spec_bdytend
!=== END GPU DISPATCH spec_bdytend ===
   SUBROUTINE spec_bdytend_cpu   ( field_tend,                           &
                               field_bdy_xs, field_bdy_xe,           &
                               field_bdy_ys, field_bdy_ye,           &
                               field_bdy_tend_xs, field_bdy_tend_xe, &
                               field_bdy_tend_ys, field_bdy_tend_ye, &
                               variable_in, config_flags, &
                               spec_bdy_width, spec_zone, &
                               ids,ide, jds,jde, kds,kde,  & ! domain dims
                               ims,ime, jms,jme, kms,kme,  & ! memory dims
                               ips,ipe, jps,jpe, kps,kpe,  & ! patch  dims
                               its,ite, jts,jte, kts,kte )

!  This subroutine sets the tendencies in the boundary specified region.
!  spec_bdy_width is only used to dimension the boundary arrays.
!  spec_zone is the width of the outer specified b.c.s that are set here.
!  (JD July 2000)

      IMPLICIT NONE

      INTEGER,      INTENT(IN   )    :: ids,ide, jds,jde, kds,kde
      INTEGER,      INTENT(IN   )    :: ims,ime, jms,jme, kms,kme
      INTEGER,      INTENT(IN   )    :: ips,ipe, jps,jpe, kps,kpe
      INTEGER,      INTENT(IN   )    :: its,ite, jts,jte, kts,kte
      INTEGER,      INTENT(IN   )    :: spec_bdy_width, spec_zone
      CHARACTER,    INTENT(IN   )    :: variable_in


      REAL,  DIMENSION( ims:ime , kms:kme , jms:jme ), INTENT(OUT  ) :: field_tend
      REAL,  DIMENSION( jms:jme , kds:kde , spec_bdy_width ), INTENT(IN   ) :: field_bdy_xs, field_bdy_xe
      REAL,  DIMENSION( ims:ime , kds:kde , spec_bdy_width ), INTENT(IN   ) :: field_bdy_ys, field_bdy_ye
      REAL,  DIMENSION( jms:jme , kds:kde , spec_bdy_width ), INTENT(IN   ) :: field_bdy_tend_xs, field_bdy_tend_xe
      REAL,  DIMENSION( ims:ime , kds:kde , spec_bdy_width ), INTENT(IN   ) :: field_bdy_tend_ys, field_bdy_tend_ye
      TYPE( grid_config_rec_type ) config_flags

      CHARACTER  :: variable
      INTEGER    :: i, j, k, ibs, ibe, jbs, jbe, itf, jtf, ktf
      INTEGER    :: b_dist, b_limit
      LOGICAL    :: periodic_x

      periodic_x = config_flags%periodic_x

      variable = variable_in

      IF (variable == 'U') variable = 'u'
      IF (variable == 'V') variable = 'v'
      IF (variable == 'M') variable = 'm'
      IF (variable == 'H') variable = 'h'

      ibs = ids
      ibe = ide-1
      itf = min(ite,ide-1)
      jbs = jds
      jbe = jde-1
      jtf = min(jte,jde-1)
      ktf = kde-1
      IF (variable == 'u') ibe = ide
      IF (variable == 'u') itf = min(ite,ide)
      IF (variable == 'v') jbe = jde
      IF (variable == 'v') jtf = min(jte,jde)
      IF (variable == 'm') ktf = kte
      IF (variable == 'h') ktf = kte

      IF (jts - jbs .lt. spec_zone) THEN
! Y-start boundary
        DO j = jts, min(jtf,jbs+spec_zone-1)
          b_dist = j - jbs
          b_limit = b_dist
          IF(periodic_x)b_limit = 0
          DO k = kts, ktf
            DO i = max(its,b_limit+ibs), min(itf,ibe-b_limit)
              field_tend(i,k,j) = field_bdy_tend_ys(i, k, b_dist+1)
            ENDDO
          ENDDO
        ENDDO
      ENDIF
      IF (jbe - jtf .lt. spec_zone) THEN


! Y-end boundary
        DO j = max(jts,jbe-spec_zone+1), jtf
          b_dist = jbe - j
          b_limit = b_dist
          IF(periodic_x)b_limit = 0


          DO k = kts, ktf
            DO i = max(its,b_limit+ibs), min(itf,ibe-b_limit)
              field_tend(i,k,j) = field_bdy_tend_ye(i, k, b_dist+1)
            ENDDO
          ENDDO
        ENDDO
      ENDIF

    IF(.NOT.periodic_x)THEN
      IF (its - ibs .lt. spec_zone) THEN
! X-start boundary
        DO i = its, min(itf,ibs+spec_zone-1)
          b_dist = i - ibs
          DO k = kts, ktf
            DO j = max(jts,b_dist+jbs+1), min(jtf,jbe-b_dist-1)
              field_tend(i,k,j) = field_bdy_tend_xs(j, k, b_dist+1)
            ENDDO
          ENDDO
        ENDDO
      ENDIF

      IF (ibe - itf .lt. spec_zone) THEN
! X-end boundary
        DO i = max(its,ibe-spec_zone+1), itf
          b_dist = ibe - i
          DO k = kts, ktf
            DO j = max(jts,b_dist+jbs+1), min(jtf,jbe-b_dist-1)
              field_tend(i,k,j) = field_bdy_tend_xe(j, k, b_dist+1)
            ENDDO
          ENDDO
        ENDDO
      ENDIF
    ENDIF

   END SUBROUTINE spec_bdytend_cpu
   
!------------------------------------------------------------------------
! KRS 9/13/2012: New subroutine spec_bdytend_perturb.
! Reads in field_tend_perturb from dyn_em/module_bc_em.F  
! field_tend_perturb=r*_tendf_stoch if perturb_bdy=1
! field_tend_perturb=User provided pattern if perturb_bdy=2
! User can fill array in this subroutine.   
! Adds perturbations to boundaries. Outputs field_tend (e.g. ru_tend).
! mu_2, mub, and msf* passed into subrountine couple variables.
!------------------------------------------------------------------------
   SUBROUTINE spec_bdytend_perturb   ( field_tend,                   &
                                       field_tend_perturb,           &
                                       mu_2, mub, c1, c2,            &
                                       variable_in,                  &
                                       msf, config_flags,            &
                                       spec_bdy_width, spec_zone,    &
                                       kme_stoch,                    & ! stoch  dims
                                       ids,ide, jds,jde, kds,kde,    & ! domain dims
                                       ims,ime, jms,jme, kms,kme,    & ! memory dims
                                       ips,ipe, jps,jpe, kps,kpe,    & ! patch  dims
                                       its,ite, jts,jte, kts,kte )

!  This subroutine sets the tendencies in the boundary specified region.
!  spec_bdy_width is only used to dimension the boundary arrays.
!  spec_zone is the width of the outer specified b.c.s that are set here.
!  (JD July 2000)

      IMPLICIT NONE

      INTEGER,      INTENT(IN   )    :: ids,ide, jds,jde, kds,kde
      INTEGER,      INTENT(IN   )    :: ims,ime, jms,jme, kms,kme, kme_stoch
      INTEGER,      INTENT(IN   )    :: ips,ipe, jps,jpe, kps,kpe
      INTEGER,      INTENT(IN   )    :: its,ite, jts,jte, kts,kte
      INTEGER,      INTENT(IN   )    :: spec_bdy_width, spec_zone
      CHARACTER,    INTENT(IN   )    :: variable_in


      REAL,  DIMENSION( ims:ime , kms:kme       , jms:jme ), INTENT(INOUT  ) :: field_tend
      REAL,  DIMENSION( ims:ime , kms:kme_stoch , jms:jme ), INTENT(IN   )   :: field_tend_perturb
      REAL,  DIMENSION( ims:ime ,                 jms:jme ), INTENT(IN   )   :: mu_2
      REAL,  DIMENSION( ims:ime ,                 jms:jme ), INTENT(IN   )   :: mub
      REAL,  DIMENSION( ims:ime ,                 jms:jme ), INTENT(IN   )   :: msf
      REAL,  DIMENSION(           kms:kme                 ), INTENT(IN   )   :: c1, c2
   
      TYPE( grid_config_rec_type ) config_flags

      CHARACTER  :: variable
      INTEGER    :: i, j, k, ibs, ibe, jbs, jbe, itf, jtf, ktf
      INTEGER    :: b_dist, b_limit
      LOGICAL    :: periodic_x

      periodic_x = config_flags%periodic_x

      variable = variable_in

      IF (variable == 'U') variable = 'u'
      IF (variable == 'V') variable = 'v'
      IF (variable == 'T') variable = 't'
      IF (variable == 'H') variable = 'h'

      ibs = ids
      ibe = ide-1
      itf = min(ite,ide-1)
      jbs = jds
      jbe = jde-1
      jtf = min(jte,jde-1)
      ktf = kde-1
      IF (variable == 'u') ibe = ide
      IF (variable == 'u') itf = min(ite,ide)
      IF (variable == 'v') jbe = jde
      IF (variable == 'v') jtf = min(jte,jde)
      IF (variable == 'h') ktf = kte

      IF (jts - jbs .lt. spec_zone) THEN

! Y-start boundary
        DO j = jts, min(jtf,jbs+spec_zone-1)
          b_dist = j - jbs
          b_limit = b_dist
          IF(periodic_x)b_limit = 0
          DO k = kts, ktf
            DO i = max(its,b_limit+ibs), min(itf,ibe-b_limit)
            IF (variable == 't') THEN
              field_tend(i,k,j) = field_tend(i,k,j) + &
                                  field_tend_perturb(i,min(k,kme_stoch),j) * &
                                  ((c1(k)*mu_2(i,j))+(c1(k)*mub(i,j)+c2(k)))
            ENDIF
            IF (variable == 'u') THEN
              field_tend(i,k,j) = field_tend(i,k,j) + &
                                  field_tend_perturb(i,min(k,kme_stoch),j) * &
                                  0.5*((c1(k)*mu_2(i,j))+(c1(k)*mu_2(i-1,j)) + (c1(k)*mub(i,j)+c2(k))+(c1(k)*mub(i-1,j)+c2(k))) / msf(i,j)
            ENDIF
            IF (variable == 'v') THEN
              field_tend(i,k,j) = field_tend(i,k,j) + &
                                  field_tend_perturb(i,min(k,kme_stoch),j) * &
                                  0.5*((c1(k)*mu_2(i,j))+(c1(k)*mu_2(i,j-1)) + (c1(k)*mub(i,j)+c2(k))+(c1(k)*mub(i,j-1)+c2(k))) / msf(i,j)
            ENDIF
            ENDDO
          ENDDO
        ENDDO
      ENDIF
      IF (jbe - jtf .lt. spec_zone) THEN


! Y-end boundary
        DO j = max(jts,jbe-spec_zone+1), jtf
          b_dist = jbe - j
          b_limit = b_dist
          IF(periodic_x)b_limit = 0
          DO k = kts, ktf
            DO i = max(its,b_limit+ibs), min(itf,ibe-b_limit)
            IF (variable == 't') THEN
              field_tend(i,k,j) = field_tend(i,k,j) + &
                                  field_tend_perturb(i,min(k,kme_stoch),j) * ((c1(k)*mu_2(i,j))+(c1(k)*mub(i,j)+c2(k)))
            ENDIF
            IF (variable == 'u') THEN
              field_tend(i,k,j) = field_tend(i,k,j) + &
                                  field_tend_perturb(i,min(k,kme_stoch),j) * 0.5*((c1(k)*mu_2(i,j))+(c1(k)*mu_2(i-1,j)) + (c1(k)*mub(i,j)+c2(k))+(c1(k)*mub(i-1,j)+c2(k))) / msf(i,j)
            ENDIF
            IF (variable == 'v') THEN
              field_tend(i,k,j) = field_tend(i,k,j) + &
                                  field_tend_perturb(i,min(k,kme_stoch),j) * 0.5*((c1(k)*mu_2(i,j))+(c1(k)*mu_2(i,j-1)) + (c1(k)*mub(i,j)+c2(k))+(c1(k)*mub(i,j-1)+c2(k))) / msf(i,j)
            ENDIF
     ENDDO
          ENDDO
        ENDDO
      ENDIF

    IF(.NOT.periodic_x)THEN
      IF (its - ibs .lt. spec_zone) THEN
! X-start boundary
        DO i = its, min(itf,ibs+spec_zone-1)
          b_dist = i - ibs
          DO k = kts, ktf
            DO j = max(jts,b_dist+jbs+1), min(jtf,jbe-b_dist-1)
            IF (variable == 't') THEN
              field_tend(i,k,j) = field_tend(i,k,j) + &
                                  field_tend_perturb(i,min(k,kme_stoch),j) * ((c1(k)*mu_2(i,j))+(c1(k)*mub(i,j)+c2(k)))
            ENDIF
            IF (variable == 'u') THEN
              field_tend(i,k,j) = field_tend(i,k,j) + &
                                  field_tend_perturb(i,min(k,kme_stoch),j) * 0.5*((c1(k)*mu_2(i,j))+(c1(k)*mu_2(i-1,j)) + (c1(k)*mub(i,j)+c2(k))+(c1(k)*mub(i-1,j)+c2(k))) / msf(i,j)
            ENDIF
            IF (variable == 'v') THEN
              field_tend(i,k,j) = field_tend(i,k,j) + &
                                  field_tend_perturb(i,min(k,kme_stoch),j) * 0.5*((c1(k)*mu_2(i,j))+(c1(k)*mu_2(i,j-1)) + (c1(k)*mub(i,j)+c2(k))+(c1(k)*mub(i,j-1)+c2(k))) / msf(i,j)
            ENDIF
            ENDDO
          ENDDO
        ENDDO
      ENDIF

      IF (ibe - itf .lt. spec_zone) THEN
! X-end boundary
        DO i = max(its,ibe-spec_zone+1), itf
          b_dist = ibe - i
          DO k = kts, ktf
            DO j = max(jts,b_dist+jbs+1), min(jtf,jbe-b_dist-1)
            IF (variable == 't') THEN
              field_tend(i,k,j) = field_tend(i,k,j) + &
                                  field_tend_perturb(i,min(k,kme_stoch),j) * ((c1(k)*mu_2(i,j))+(c1(k)*mub(i,j)+c2(k)))
            ENDIF
            IF (variable == 'u') THEN
              field_tend(i,k,j) = field_tend(i,k,j) + &
                                  field_tend_perturb(i,min(k,kme_stoch),j) * 0.5*((c1(k)*mu_2(i,j))+(c1(k)*mu_2(i-1,j)) + (c1(k)*mub(i,j)+c2(k))+(c1(k)*mub(i-1,j)+c2(k))) / msf(i,j)
            ENDIF
            IF (variable == 'v') THEN
              field_tend(i,k,j) = field_tend(i,k,j) + &
                                  field_tend_perturb(i,min(k,kme_stoch),j) * 0.5*((c1(k)*mu_2(i,j))+(c1(k)*mu_2(i,j-1)) + (c1(k)*mub(i,j)+c2(k))+(c1(k)*mub(i,j-1)+c2(k))) / msf(i,j)
            ENDIF
            ENDDO
          ENDDO
        ENDDO
      ENDIF
    ENDIF

   END SUBROUTINE spec_bdytend_perturb


!------------------------------------------------------------------------

   SUBROUTINE spec_bdytend_perturb_chem   ( field_bdy_tend_xs, field_bdy_tend_xe, &
                                            field_bdy_tend_ys, field_bdy_tend_ye, &
                                            field_scalar_perturb,         &
                                            variable_in,                &
                                            periodic_x,                 &
                                            spec_bdy_width, spec_zone,  &
                                            kme_stoch,                  &
                                            ids,ide, jds,jde, kds,kde,  &
                                            ims,ime, jms,jme, kms,kme,  &
                                            ips,ipe, jps,jpe, kps,kpe,  &
                                            its,ite, jts,jte, kts,kte )

      IMPLICIT NONE

      INTEGER,      INTENT(IN   )    :: ids,ide, jds,jde, kds,kde
      INTEGER,      INTENT(IN   )    :: ims,ime, jms,jme, kms,kme, kme_stoch
      INTEGER,      INTENT(IN   )    :: ips,ipe, jps,jpe, kps,kpe
      INTEGER,      INTENT(IN   )    :: its,ite, jts,jte, kts,kte
      INTEGER,      INTENT(IN   )    :: spec_bdy_width, spec_zone
      CHARACTER,    INTENT(IN   )    :: variable_in
      LOGICAL,      INTENT(IN   )    :: periodic_x

      REAL,  DIMENSION( ims:ime , kms:kme_stoch , jms:jme ) , INTENT(IN   ) :: field_scalar_perturb
      REAL,  DIMENSION( jms:jme , kds:kde , spec_bdy_width ), INTENT(INOUT) :: field_bdy_tend_xs, field_bdy_tend_xe
      REAL,  DIMENSION( ims:ime , kds:kde , spec_bdy_width ), INTENT(INOUT) :: field_bdy_tend_ys, field_bdy_tend_ye

      CHARACTER  :: variable
      INTEGER    :: i, j, k, ibs, ibe, jbs, jbe, itf, jtf, ktf
      INTEGER    :: b_dist, b_limit

      variable = variable_in
      IF (variable == 'C') variable = 'c'

      IF (variable /= 'c') THEN
          write( wrf_err_message ,*) ' *** Error in spec_bdytend_perturb_chem'
          CALL wrf_message ( wrf_err_message )
      ENDIF

      ibs = ids
      ibe = ide-1
      itf = min(ite,ide-1)
      jbs = jds
      jbe = jde-1
      jtf = min(jte,jde-1)
      ktf = kde-1
      !ktf = kte

      IF (jts - jbs .lt. spec_zone) THEN
! Y-start boundary
        DO j = jts, min(jtf,jbs+spec_zone-1)
           b_dist = j - jbs
           b_limit = b_dist
           IF(periodic_x)b_limit = 0
           DO k = kts, ktf
              DO i = max(its,b_limit+ibs), min(itf,ibe-b_limit)
                 field_bdy_tend_ys(i,k,b_dist+1) = field_bdy_tend_ys(i,k,b_dist+1) * &
                                                   (1.0 + field_scalar_perturb(i,min(k,kme_stoch),j))
              ENDDO
           ENDDO
        ENDDO
      ENDIF

      IF (jbe - jtf .lt. spec_zone) THEN
! Y-end boundary
        DO j = max(jts,jbe-spec_zone+1), jtf
           b_dist = jbe - j
           b_limit = b_dist
           IF(periodic_x)b_limit = 0
           DO k = kts, ktf
              DO i = max(its,b_limit+ibs), min(itf,ibe-b_limit)
                 field_bdy_tend_ye(i,k,b_dist+1) = field_bdy_tend_ye(i,k,b_dist+1) * &
                                                   (1.0 + field_scalar_perturb(i,min(k,kme_stoch),j))
              ENDDO
           ENDDO
        ENDDO
      ENDIF

    IF(.NOT.periodic_x)THEN

      IF (its - ibs .lt. spec_zone) THEN
! X-start boundary
        DO i = its, min(itf,ibs+spec_zone-1)
           b_dist = i - ibs
           DO k = kts, ktf
              DO j = max(jts,b_dist+jbs+1), min(jtf,jbe-b_dist-1)
                 field_bdy_tend_xs(j,k,b_dist+1) = field_bdy_tend_xs(j,k,b_dist+1) * &
                                                   (1.0 + field_scalar_perturb(i,min(k,kme_stoch),j))
              ENDDO
           ENDDO
        ENDDO
      ENDIF

      IF (ibe - itf .lt. spec_zone) THEN
! X-end boundary
        DO i = max(its,ibe-spec_zone+1), itf
           b_dist = ibe - i
           DO k = kts, ktf
             DO j = max(jts,b_dist+jbs+1), min(jtf,jbe-b_dist-1)
                 field_bdy_tend_xe(j,k,b_dist+1) = field_bdy_tend_xe(j,k,b_dist+1) * (1.0 + field_scalar_perturb(i,k,j))
              ENDDO
           ENDDO
        ENDDO
      ENDIF

    ENDIF  !  IF(.NOT.periodic_x)THEN

   END SUBROUTINE spec_bdytend_perturb_chem

!------------------------------------------------------------------------

   SUBROUTINE spec_bdyfield   ( field,                     &
                               field_bdy_xs, field_bdy_xe,           &
                               field_bdy_ys, field_bdy_ye,           &
                               variable_in, config_flags,  &
                               spec_bdy_width, spec_zone, &
                               ids,ide, jds,jde, kds,kde,  & ! domain dims
                               ims,ime, jms,jme, kms,kme,  & ! memory dims
                               ips,ipe, jps,jpe, kps,kpe,  & ! patch  dims
                               its,ite, jts,jte, kts,kte )

!  This subroutine sets the tendencies in the boundary specified region.
!  spec_bdy_width is only used to dimension the boundary arrays.
!  spec_zone is the width of the outer specified b.c.s that are set here.
!  (JD July 2000)

      IMPLICIT NONE

      INTEGER,      INTENT(IN   )    :: ids,ide, jds,jde, kds,kde
      INTEGER,      INTENT(IN   )    :: ims,ime, jms,jme, kms,kme
      INTEGER,      INTENT(IN   )    :: ips,ipe, jps,jpe, kps,kpe
      INTEGER,      INTENT(IN   )    :: its,ite, jts,jte, kts,kte
      INTEGER,      INTENT(IN   )    :: spec_bdy_width, spec_zone
      CHARACTER,    INTENT(IN   )    :: variable_in


      REAL,  DIMENSION( ims:ime , kms:kme , jms:jme ), INTENT(OUT  ) :: field
      REAL,  DIMENSION( jms:jme , kds:kde , spec_bdy_width ), INTENT(IN   ) :: field_bdy_xs, field_bdy_xe
      REAL,  DIMENSION( ims:ime , kds:kde , spec_bdy_width ), INTENT(IN   ) :: field_bdy_ys, field_bdy_ye
      TYPE( grid_config_rec_type ) config_flags

      CHARACTER  :: variable
      INTEGER    :: i, j, k, ibs, ibe, jbs, jbe, itf, jtf, ktf
      INTEGER    :: b_dist, b_limit
      LOGICAL    :: periodic_x

      periodic_x = config_flags%periodic_x

      variable = variable_in

      IF (variable == 'U') variable = 'u'
      IF (variable == 'V') variable = 'v'
      IF (variable == 'M') variable = 'm'
      IF (variable == 'H') variable = 'h'

      ibs = ids
      ibe = ide-1
      itf = min(ite,ide-1)
      jbs = jds
      jbe = jde-1
      jtf = min(jte,jde-1)
      ktf = kde-1
      IF (variable == 'u') ibe = ide
      IF (variable == 'u') itf = min(ite,ide)
      IF (variable == 'v') jbe = jde
      IF (variable == 'v') jtf = min(jte,jde)
      IF (variable == 'm') ktf = kte
      IF (variable == 'h') ktf = kte

      IF (jts - jbs .lt. spec_zone) THEN
! Y-start boundary
        DO j = jts, min(jtf,jbs+spec_zone-1)
          b_dist = j - jbs
          b_limit = b_dist
          IF(periodic_x)b_limit = 0
          DO k = kts, ktf
            DO i = max(its,b_limit+ibs), min(itf,ibe-b_limit)
              field(i,k,j) = field_bdy_ys(i, k, b_dist+1)
            ENDDO
          ENDDO
        ENDDO
      ENDIF
      IF (jbe - jtf .lt. spec_zone) THEN
! Y-end boundary
        DO j = max(jts,jbe-spec_zone+1), jtf
          b_dist = jbe - j
          b_limit = b_dist
          IF(periodic_x)b_limit = 0
          DO k = kts, ktf
            DO i = max(its,b_limit+ibs), min(itf,ibe-b_limit)
              field(i,k,j) = field_bdy_ye(i, k, b_dist+1)
            ENDDO
          ENDDO
        ENDDO
      ENDIF

    IF(.NOT.periodic_x)THEN
      IF (its - ibs .lt. spec_zone) THEN
! X-start boundary
        DO i = its, min(itf,ibs+spec_zone-1)
          b_dist = i - ibs
          DO k = kts, ktf
            DO j = max(jts,b_dist+jbs+1), min(jtf,jbe-b_dist-1)
              field(i,k,j) = field_bdy_xs(j, k, b_dist+1)
            ENDDO
          ENDDO
        ENDDO
      ENDIF

      IF (ibe - itf .lt. spec_zone) THEN
! X-end boundary
        DO i = max(its,ibe-spec_zone+1), itf
          b_dist = ibe - i
          DO k = kts, ktf
            DO j = max(jts,b_dist+jbs+1), min(jtf,jbe-b_dist-1)
              field(i,k,j) = field_bdy_xe(j, k, b_dist+1)
            ENDDO
          ENDDO
        ENDDO
      ENDIF
    ENDIF

   END SUBROUTINE spec_bdyfield
!------------------------------------------------------------------------

!=== BEGIN GPU DISPATCH spec_bdyupdate (generated by gpu/tools/gen_dispatch.py; do not edit) ===
SUBROUTINE spec_bdyupdate (field, field_tend, dt, variable_in, config_flags, spec_zone, &
     ids, ide, jds, jde, kds, kde, ims, ime, jms, jme, kms, kme, ips, ipe, jps, jpe, kps, &
     kpe, its, ite, jts, jte, kts, kte)
#ifdef WRF_HIP
  USE module_gpu_state
#endif
  IMPLICIT NONE
  INTEGER, INTENT(IN) :: spec_zone
  INTEGER, INTENT(IN) :: ids
  INTEGER, INTENT(IN) :: ide
  INTEGER, INTENT(IN) :: jds
  INTEGER, INTENT(IN) :: jde
  INTEGER, INTENT(IN) :: kds
  INTEGER, INTENT(IN) :: kde
  INTEGER, INTENT(IN) :: ims
  INTEGER, INTENT(IN) :: ime
  INTEGER, INTENT(IN) :: jms
  INTEGER, INTENT(IN) :: jme
  INTEGER, INTENT(IN) :: kms
  INTEGER, INTENT(IN) :: kme
  INTEGER, INTENT(IN) :: ips
  INTEGER, INTENT(IN) :: ipe
  INTEGER, INTENT(IN) :: jps
  INTEGER, INTENT(IN) :: jpe
  INTEGER, INTENT(IN) :: kps
  INTEGER, INTENT(IN) :: kpe
  INTEGER, INTENT(IN) :: its
  INTEGER, INTENT(IN) :: ite
  INTEGER, INTENT(IN) :: jts
  INTEGER, INTENT(IN) :: jte
  INTEGER, INTENT(IN) :: kts
  INTEGER, INTENT(IN) :: kte
  REAL, DIMENSION(ims:ime,kms:kme,jms:jme), INTENT(INOUT) :: field
  REAL, DIMENSION(ims:ime,kms:kme,jms:jme), INTENT(IN) :: field_tend
  REAL, INTENT(IN) :: dt
  CHARACTER, INTENT(IN) :: variable_in
  type(grid_config_rec_type) :: config_flags
#ifdef WRF_HIP
  INTERFACE
    SUBROUTINE spec_bdyupdate_hip (field, field_tend, dt, variable_in, spec_zone, ips, ipe, &
     jps, jpe, kps, kpe, cfl, d) BIND(C, NAME='spec_bdyupdate_hip')
      IMPORT :: gpu_dims
      REAL :: field(*)
      REAL :: field_tend(*)
      REAL :: dt
      INTEGER :: variable_in
      INTEGER :: spec_zone
      INTEGER :: ips
      INTEGER :: ipe
      INTEGER :: jps
      INTEGER :: jpe
      INTEGER :: kps
      INTEGER :: kpe
      INTEGER :: cfl(*)
      TYPE(gpu_dims) :: d
    END SUBROUTINE
  END INTERFACE
  TYPE(gpu_dims) :: d
  INTEGER :: ie, je, ke
  LOGICAL :: gon
  INTEGER :: cfl(1)
  CHARACTER(LEN=*), PARAMETER :: kn = 'spec_bdyupdate'
#ifdef WRF_HIP
  CALL wrf_tic()
#endif
  ie = MIN(ite,ide-1) ; je = MIN(jte,jde-1) ; ke = MIN(kte,kde-1)
  gon = gpu_kernel_on(kn)
  IF ( gon ) THEN
    CALL gpu_dims_set(d, ids,ide, jds,jde, kds,kde, ims,ime, jms,jme, kms,kme, &
                         its,ite, jts,jte, kts,kte)
    cfl(1) = MERGE(1, 0, config_flags%periodic_x)
    IF ( wrf_gpu_mode == GPU_SHADOW ) THEN
      CALL gpu_in_r(field, SIZE(field), 'field')
      CALL gpu_in_r(field_tend, SIZE(field_tend), 'field_tend')
    ELSE   ! resident: present-or-copyin, outputs become device-dirty
      CALL gpu_acquire_r(field, SIZE(field), 'field', 1)
      CALL gpu_acquire_r(field_tend, SIZE(field_tend), 'field_tend', 0)
    END IF
    CALL spec_bdyupdate_hip(field, field_tend, dt, ICHAR(variable_in), spec_zone, ips, ipe, &
         jps, jpe, kps, kpe, cfl, d)
    IF ( wrf_gpu_mode == GPU_RESIDENT ) THEN
      CALL gpu_call_end   ! flushes to host unless inside a residency region
      GO TO 9999
    END IF
    CALL gpu_sync   ! host inputs must not change before the async copies finish
  ELSE IF ( wrf_gpu_mode == GPU_RESIDENT ) THEN   ! kernel disabled: host fallback
    CALL gpu_site('fb_spec_bdyupdate')
    CALL gpu_host_read_r(field, SIZE(field))
    CALL gpu_host_read_r(field_tend, SIZE(field_tend))
    CALL spec_bdyupdate_cpu(field, field_tend, dt, variable_in, config_flags, spec_zone, &
         ids, ide, jds, jde, kds, kde, ims, ime, jms, jme, kms, kme, ips, ipe, jps, jpe, &
         kps, kpe, its, ite, jts, jte, kts, kte)
    CALL gpu_host_wrote_r(field, SIZE(field))
    GO TO 9999
  END IF
#endif
  CALL spec_bdyupdate_cpu(field, field_tend, dt, variable_in, config_flags, spec_zone, ids, &
       ide, jds, jde, kds, kde, ims, ime, jms, jme, kms, kme, ips, ipe, jps, jpe, kps, kpe, &
       its, ite, jts, jte, kts, kte)
#ifdef WRF_HIP
  IF ( gon .AND. wrf_gpu_mode == GPU_SHADOW ) THEN
    CALL gpu_check3(kn, 'field', field, ims,ime,kms,kme,jms,jme, its,ite, kts,kte, jts,jte)
  END IF
#endif
9999 CONTINUE
#ifdef WRF_HIP
  CALL wrf_toc('spec_bdyupdate')
#endif
END SUBROUTINE spec_bdyupdate
!=== END GPU DISPATCH spec_bdyupdate ===
   SUBROUTINE spec_bdyupdate_cpu(  field,      &
                               field_tend, dt,            &
                               variable_in, config_flags, &
                               spec_zone,                  &
                               ids,ide, jds,jde, kds,kde,  & ! domain dims
                               ims,ime, jms,jme, kms,kme,  & ! memory dims
                               ips,ipe, jps,jpe, kps,kpe,  & ! patch  dims
                               its,ite, jts,jte, kts,kte )

!  This subroutine adds the tendencies in the boundary specified region.
!  spec_zone is the width of the outer specified b.c.s that are set here.
!  (JD August 2000)

      IMPLICIT NONE

      INTEGER,      INTENT(IN   )    :: ids,ide, jds,jde, kds,kde
      INTEGER,      INTENT(IN   )    :: ims,ime, jms,jme, kms,kme
      INTEGER,      INTENT(IN   )    :: ips,ipe, jps,jpe, kps,kpe
      INTEGER,      INTENT(IN   )    :: its,ite, jts,jte, kts,kte
      INTEGER,      INTENT(IN   )    :: spec_zone
      CHARACTER,    INTENT(IN   )    :: variable_in
      REAL,         INTENT(IN   )    :: dt


      REAL,  DIMENSION( ims:ime , kms:kme , jms:jme ), INTENT(INOUT) :: field
      REAL,  DIMENSION( ims:ime , kms:kme , jms:jme ), INTENT(IN   ) :: field_tend
      TYPE( grid_config_rec_type ) config_flags

      CHARACTER  :: variable
      INTEGER    :: i, j, k, ibs, ibe, jbs, jbe, itf, jtf, ktf
      INTEGER    :: b_dist, b_limit
      LOGICAL    :: periodic_x

      periodic_x = config_flags%periodic_x

      variable = variable_in

      IF (variable == 'U') variable = 'u'
      IF (variable == 'V') variable = 'v'
      IF (variable == 'M') variable = 'm'
      IF (variable == 'H') variable = 'h'

      ibs = ids
      ibe = ide-1
      itf = min(ite,ide-1)
      jbs = jds
      jbe = jde-1
      jtf = min(jte,jde-1)
      ktf = kde-1
      IF (variable == 'u') ibe = ide
      IF (variable == 'u') itf = min(ite,ide)
      IF (variable == 'v') jbe = jde
      IF (variable == 'v') jtf = min(jte,jde)
      IF (variable == 'm') ktf = kte
      IF (variable == 'h') ktf = kte

      IF (jts - jbs .lt. spec_zone) THEN
! Y-start boundary
        DO j = jts, min(jtf,jbs+spec_zone-1)
          b_dist = j - jbs
          b_limit = b_dist
          IF(periodic_x)b_limit = 0
          DO k = kts, ktf
            DO i = max(its,b_limit+ibs), min(itf,ibe-b_limit)
              field(i,k,j) = field(i,k,j) + dt*field_tend(i,k,j)
            ENDDO
          ENDDO
        ENDDO
      ENDIF
      IF (jbe - jtf .lt. spec_zone) THEN
! Y-end boundary
        DO j = max(jts,jbe-spec_zone+1), jtf
          b_dist = jbe - j
          b_limit = b_dist
          IF(periodic_x)b_limit = 0
          DO k = kts, ktf
            DO i = max(its,b_limit+ibs), min(itf,ibe-b_limit)
              field(i,k,j) = field(i,k,j) + dt*field_tend(i,k,j)
            ENDDO
          ENDDO
        ENDDO
      ENDIF

    IF(.NOT.periodic_x)THEN
      IF (its - ibs .lt. spec_zone) THEN
! X-start boundary
        DO i = its, min(itf,ibs+spec_zone-1)
          b_dist = i - ibs
          DO k = kts, ktf
            DO j = max(jts,b_dist+jbs+1), min(jtf,jbe-b_dist-1)
              field(i,k,j) = field(i,k,j) + dt*field_tend(i,k,j)
            ENDDO
          ENDDO
        ENDDO
      ENDIF

      IF (ibe - itf .lt. spec_zone) THEN
! X-end boundary
        DO i = max(its,ibe-spec_zone+1), itf
          b_dist = ibe - i
          DO k = kts, ktf
            DO j = max(jts,b_dist+jbs+1), min(jtf,jbe-b_dist-1)
              field(i,k,j) = field(i,k,j) + dt*field_tend(i,k,j)
            ENDDO
          ENDDO
        ENDDO
      ENDIF
    ENDIF

   END SUBROUTINE spec_bdyupdate_cpu
!------------------------------------------------------------------------
!=== BEGIN GPU DISPATCH spec_bdy_final (generated by gpu/tools/gen_dispatch.py; do not edit) ===
SUBROUTINE spec_bdy_final (field, mu, c1, c2, msf, field_bdy_xs, field_bdy_xe, &
     field_bdy_ys, field_bdy_ye, field_bdy_tend_xs, field_bdy_tend_xe, field_bdy_tend_ys, &
     field_bdy_tend_ye, variable_in, config_flags, spec_bdy_width, spec_zone, dtbc, ids, &
     ide, jds, jde, kds, kde, ims, ime, jms, jme, kms, kme, ips, ipe, jps, jpe, kps, kpe, &
     its, ite, jts, jte, kts, kte)
#ifdef WRF_HIP
  USE module_gpu_state
#endif
  IMPLICIT NONE
  INTEGER, INTENT(IN) :: spec_bdy_width
  INTEGER, INTENT(IN) :: spec_zone
  INTEGER, INTENT(IN) :: ids
  INTEGER, INTENT(IN) :: ide
  INTEGER, INTENT(IN) :: jds
  INTEGER, INTENT(IN) :: jde
  INTEGER, INTENT(IN) :: kds
  INTEGER, INTENT(IN) :: kde
  INTEGER, INTENT(IN) :: ims
  INTEGER, INTENT(IN) :: ime
  INTEGER, INTENT(IN) :: jms
  INTEGER, INTENT(IN) :: jme
  INTEGER, INTENT(IN) :: kms
  INTEGER, INTENT(IN) :: kme
  INTEGER, INTENT(IN) :: ips
  INTEGER, INTENT(IN) :: ipe
  INTEGER, INTENT(IN) :: jps
  INTEGER, INTENT(IN) :: jpe
  INTEGER, INTENT(IN) :: kps
  INTEGER, INTENT(IN) :: kpe
  INTEGER, INTENT(IN) :: its
  INTEGER, INTENT(IN) :: ite
  INTEGER, INTENT(IN) :: jts
  INTEGER, INTENT(IN) :: jte
  INTEGER, INTENT(IN) :: kts
  INTEGER, INTENT(IN) :: kte
  REAL, DIMENSION(ims:ime,kms:kme,jms:jme), INTENT(INOUT) :: field
  REAL, DIMENSION(ims:ime,jms:jme), INTENT(IN) :: mu
  REAL, DIMENSION(kms:kme), INTENT(IN) :: c1
  REAL, DIMENSION(kms:kme), INTENT(IN) :: c2
  REAL, DIMENSION(ims:ime,jms:jme), INTENT(IN) :: msf
  REAL, DIMENSION(jms:jme,kds:kde,spec_bdy_width), INTENT(IN) :: field_bdy_xs
  REAL, DIMENSION(jms:jme,kds:kde,spec_bdy_width), INTENT(IN) :: field_bdy_xe
  REAL, DIMENSION(ims:ime,kds:kde,spec_bdy_width), INTENT(IN) :: field_bdy_ys
  REAL, DIMENSION(ims:ime,kds:kde,spec_bdy_width), INTENT(IN) :: field_bdy_ye
  REAL, DIMENSION(jms:jme,kds:kde,spec_bdy_width), INTENT(IN) :: field_bdy_tend_xs
  REAL, DIMENSION(jms:jme,kds:kde,spec_bdy_width), INTENT(IN) :: field_bdy_tend_xe
  REAL, DIMENSION(ims:ime,kds:kde,spec_bdy_width), INTENT(IN) :: field_bdy_tend_ys
  REAL, DIMENSION(ims:ime,kds:kde,spec_bdy_width), INTENT(IN) :: field_bdy_tend_ye
  CHARACTER, INTENT(IN) :: variable_in
  type(grid_config_rec_type) :: config_flags
  REAL, INTENT(IN) :: dtbc
#ifdef WRF_HIP
  INTERFACE
    SUBROUTINE spec_bdy_final_hip (field, mu, c1, c2, msf, field_bdy_xs, field_bdy_xe, &
     field_bdy_ys, field_bdy_ye, field_bdy_tend_xs, field_bdy_tend_xe, field_bdy_tend_ys, &
     field_bdy_tend_ye, variable_in, spec_bdy_width, spec_zone, dtbc, ips, ipe, jps, jpe, &
     kps, kpe, cfl, d) BIND(C, NAME='spec_bdy_final_hip')
      IMPORT :: gpu_dims
      REAL :: field(*)
      REAL :: mu(*)
      REAL :: c1(*)
      REAL :: c2(*)
      REAL :: msf(*)
      REAL :: field_bdy_xs(*)
      REAL :: field_bdy_xe(*)
      REAL :: field_bdy_ys(*)
      REAL :: field_bdy_ye(*)
      REAL :: field_bdy_tend_xs(*)
      REAL :: field_bdy_tend_xe(*)
      REAL :: field_bdy_tend_ys(*)
      REAL :: field_bdy_tend_ye(*)
      INTEGER :: variable_in
      INTEGER :: spec_bdy_width
      INTEGER :: spec_zone
      REAL :: dtbc
      INTEGER :: ips
      INTEGER :: ipe
      INTEGER :: jps
      INTEGER :: jpe
      INTEGER :: kps
      INTEGER :: kpe
      INTEGER :: cfl(*)
      TYPE(gpu_dims) :: d
    END SUBROUTINE
  END INTERFACE
  TYPE(gpu_dims) :: d
  INTEGER :: ie, je, ke
  LOGICAL :: gon
  INTEGER :: cfl(1)
  CHARACTER(LEN=*), PARAMETER :: kn = 'spec_bdy_final'
#ifdef WRF_HIP
  CALL wrf_tic()
#endif
  ie = MIN(ite,ide-1) ; je = MIN(jte,jde-1) ; ke = MIN(kte,kde-1)
  gon = gpu_kernel_on(kn)
  IF ( gon ) THEN
    CALL gpu_dims_set(d, ids,ide, jds,jde, kds,kde, ims,ime, jms,jme, kms,kme, &
                         its,ite, jts,jte, kts,kte)
    cfl(1) = MERGE(1, 0, config_flags%periodic_x)
    IF ( wrf_gpu_mode == GPU_SHADOW ) THEN
      CALL gpu_in_r(field, SIZE(field), 'field')
      CALL gpu_in_r(mu, SIZE(mu), 'mu')
      CALL gpu_in_r(c1, SIZE(c1), 'c1')
      CALL gpu_in_r(c2, SIZE(c2), 'c2')
      CALL gpu_in_r(msf, SIZE(msf), 'msf')
      CALL gpu_in_r(field_bdy_xs, SIZE(field_bdy_xs), 'field_bdy_xs')
      CALL gpu_in_r(field_bdy_xe, SIZE(field_bdy_xe), 'field_bdy_xe')
      CALL gpu_in_r(field_bdy_ys, SIZE(field_bdy_ys), 'field_bdy_ys')
      CALL gpu_in_r(field_bdy_ye, SIZE(field_bdy_ye), 'field_bdy_ye')
      CALL gpu_in_r(field_bdy_tend_xs, SIZE(field_bdy_tend_xs), 'field_bdy_tend_xs')
      CALL gpu_in_r(field_bdy_tend_xe, SIZE(field_bdy_tend_xe), 'field_bdy_tend_xe')
      CALL gpu_in_r(field_bdy_tend_ys, SIZE(field_bdy_tend_ys), 'field_bdy_tend_ys')
      CALL gpu_in_r(field_bdy_tend_ye, SIZE(field_bdy_tend_ye), 'field_bdy_tend_ye')
    ELSE   ! resident: present-or-copyin, outputs become device-dirty
      CALL gpu_acquire_r(field, SIZE(field), 'field', 1)
      CALL gpu_acquire_r(mu, SIZE(mu), 'mu', 0)
      CALL gpu_acquire_r(c1, SIZE(c1), 'c1', 0)
      CALL gpu_acquire_r(c2, SIZE(c2), 'c2', 0)
      CALL gpu_acquire_r(msf, SIZE(msf), 'msf', 0)
      CALL gpu_acquire_r(field_bdy_xs, SIZE(field_bdy_xs), 'field_bdy_xs', 0)
      CALL gpu_acquire_r(field_bdy_xe, SIZE(field_bdy_xe), 'field_bdy_xe', 0)
      CALL gpu_acquire_r(field_bdy_ys, SIZE(field_bdy_ys), 'field_bdy_ys', 0)
      CALL gpu_acquire_r(field_bdy_ye, SIZE(field_bdy_ye), 'field_bdy_ye', 0)
      CALL gpu_acquire_r(field_bdy_tend_xs, SIZE(field_bdy_tend_xs), 'field_bdy_tend_xs', 0)
      CALL gpu_acquire_r(field_bdy_tend_xe, SIZE(field_bdy_tend_xe), 'field_bdy_tend_xe', 0)
      CALL gpu_acquire_r(field_bdy_tend_ys, SIZE(field_bdy_tend_ys), 'field_bdy_tend_ys', 0)
      CALL gpu_acquire_r(field_bdy_tend_ye, SIZE(field_bdy_tend_ye), 'field_bdy_tend_ye', 0)
    END IF
    CALL spec_bdy_final_hip(field, mu, c1, c2, msf, field_bdy_xs, field_bdy_xe, &
         field_bdy_ys, field_bdy_ye, field_bdy_tend_xs, field_bdy_tend_xe, &
         field_bdy_tend_ys, field_bdy_tend_ye, ICHAR(variable_in), spec_bdy_width, &
         spec_zone, dtbc, ips, ipe, jps, jpe, kps, kpe, cfl, d)
    IF ( wrf_gpu_mode == GPU_RESIDENT ) THEN
      CALL gpu_call_end   ! flushes to host unless inside a residency region
      GO TO 9999
    END IF
    CALL gpu_sync   ! host inputs must not change before the async copies finish
  ELSE IF ( wrf_gpu_mode == GPU_RESIDENT ) THEN   ! kernel disabled: host fallback
    CALL gpu_site('fb_spec_bdy_final')
    CALL gpu_host_read_r(field, SIZE(field))
    CALL gpu_host_read_r(mu, SIZE(mu))
    CALL gpu_host_read_r(c1, SIZE(c1))
    CALL gpu_host_read_r(c2, SIZE(c2))
    CALL gpu_host_read_r(msf, SIZE(msf))
    CALL gpu_host_read_r(field_bdy_xs, SIZE(field_bdy_xs))
    CALL gpu_host_read_r(field_bdy_xe, SIZE(field_bdy_xe))
    CALL gpu_host_read_r(field_bdy_ys, SIZE(field_bdy_ys))
    CALL gpu_host_read_r(field_bdy_ye, SIZE(field_bdy_ye))
    CALL gpu_host_read_r(field_bdy_tend_xs, SIZE(field_bdy_tend_xs))
    CALL gpu_host_read_r(field_bdy_tend_xe, SIZE(field_bdy_tend_xe))
    CALL gpu_host_read_r(field_bdy_tend_ys, SIZE(field_bdy_tend_ys))
    CALL gpu_host_read_r(field_bdy_tend_ye, SIZE(field_bdy_tend_ye))
    CALL spec_bdy_final_cpu(field, mu, c1, c2, msf, field_bdy_xs, field_bdy_xe, &
         field_bdy_ys, field_bdy_ye, field_bdy_tend_xs, field_bdy_tend_xe, &
         field_bdy_tend_ys, field_bdy_tend_ye, variable_in, config_flags, spec_bdy_width, &
         spec_zone, dtbc, ids, ide, jds, jde, kds, kde, ims, ime, jms, jme, kms, kme, ips, &
         ipe, jps, jpe, kps, kpe, its, ite, jts, jte, kts, kte)
    CALL gpu_host_wrote_r(field, SIZE(field))
    GO TO 9999
  END IF
#endif
  CALL spec_bdy_final_cpu(field, mu, c1, c2, msf, field_bdy_xs, field_bdy_xe, field_bdy_ys, &
       field_bdy_ye, field_bdy_tend_xs, field_bdy_tend_xe, field_bdy_tend_ys, &
       field_bdy_tend_ye, variable_in, config_flags, spec_bdy_width, spec_zone, dtbc, ids, &
       ide, jds, jde, kds, kde, ims, ime, jms, jme, kms, kme, ips, ipe, jps, jpe, kps, kpe, &
       its, ite, jts, jte, kts, kte)
#ifdef WRF_HIP
  IF ( gon .AND. wrf_gpu_mode == GPU_SHADOW ) THEN
    CALL gpu_check3(kn, 'field', field, ims,ime,kms,kme,jms,jme, its,ite, kts,kte, jts,jte)
  END IF
#endif
9999 CONTINUE
#ifdef WRF_HIP
  CALL wrf_toc('spec_bdy_final')
#endif
END SUBROUTINE spec_bdy_final
!=== END GPU DISPATCH spec_bdy_final ===
   SUBROUTINE spec_bdy_final_cpu   ( field, mu, c1, c2, msf,               &
                                field_bdy_xs, field_bdy_xe,            &
                                field_bdy_ys, field_bdy_ye,            &
                                field_bdy_tend_xs, field_bdy_tend_xe,  &
                                field_bdy_tend_ys, field_bdy_tend_ye,  &
                                variable_in, config_flags,             &
                                spec_bdy_width, spec_zone,             &
                                dtbc,                       &
                                ids,ide, jds,jde, kds,kde,  & ! domain dims
                                ims,ime, jms,jme, kms,kme,  & ! memory dims
                                ips,ipe, jps,jpe, kps,kpe,  & ! patch  dims
                                its,ite, jts,jte, kts,kte   )

!  This subroutine forces the boundary to match the boundary file value for specified
!  boundary conditions. Added to avoid drift due to round-off error using just tendencies.
!  Boundary-file coupling is u,v,w:mu/msf  other fields:mu
!  Correctly  staggered mu and msf are passed in (as seen in small_step_finish)
!  spec_bdy_width is only used to dimension the boundary arrays.
!  relax_zone is the inner edge of the boundary relaxation zone treated here.
!  spec_zone is the width of the outer specified b.c.s that are not changed here.
!  (JD Jan 2015)

      IMPLICIT NONE

      INTEGER,      INTENT(IN   )    :: ids,ide, jds,jde, kds,kde
      INTEGER,      INTENT(IN   )    :: ims,ime, jms,jme, kms,kme
      INTEGER,      INTENT(IN   )    :: ips,ipe, jps,jpe, kps,kpe
      INTEGER,      INTENT(IN   )    :: its,ite, jts,jte, kts,kte
      INTEGER,      INTENT(IN   )    :: spec_bdy_width, spec_zone
      REAL,         INTENT(IN   )    :: dtbc
      CHARACTER,    INTENT(IN   )    :: variable_in


      REAL,  DIMENSION( ims:ime , kms:kme , jms:jme ), INTENT(INOUT) :: field
      REAL,  DIMENSION( ims:ime , jms:jme), INTENT(IN   ) :: mu, msf
      REAL,  DIMENSION( kms:kme ), INTENT(IN   ) :: c1, c2
      REAL,  DIMENSION( jms:jme , kds:kde , spec_bdy_width ), INTENT(IN   ) :: field_bdy_xs, field_bdy_xe
      REAL,  DIMENSION( ims:ime , kds:kde , spec_bdy_width ), INTENT(IN   ) :: field_bdy_ys, field_bdy_ye
      REAL,  DIMENSION( jms:jme , kds:kde , spec_bdy_width ), INTENT(IN   ) :: field_bdy_tend_xs, field_bdy_tend_xe
      REAL,  DIMENSION( ims:ime , kds:kde , spec_bdy_width ), INTENT(IN   ) :: field_bdy_tend_ys, field_bdy_tend_ye
      TYPE( grid_config_rec_type ) config_flags

      CHARACTER  :: variable
      INTEGER    :: i, j, k, ibs, ibe, jbs, jbe, itf, jtf, ktf, im1, ip1
      INTEGER    :: b_dist, b_limit
      REAL       :: bfield, xmsf, xmu
      LOGICAL    :: periodic_x, msfcouple, mucouple

      periodic_x = config_flags%periodic_x
      variable = variable_in

      IF (variable == 'U') variable = 'u'
      IF (variable == 'V') variable = 'v'
      IF (variable == 'W') variable = 'w'
      IF (variable == 'M') variable = 'm'
      IF (variable == 'T') variable = 't'
      IF (variable == 'H') variable = 'h'

      ibs = ids
      ibe = ide-1
      itf = min(ite,ide-1)
      jbs = jds
      jbe = jde-1
      jtf = min(jte,jde-1)
      ktf = kde-1
      IF (variable == 'u') ibe = ide
      IF (variable == 'u') itf = min(ite,ide)
      IF (variable == 'v') jbe = jde
      IF (variable == 'v') jtf = min(jte,jde)
      IF (variable == 'm') ktf = kde
      IF (variable == 'h') ktf = kde
      IF (variable == 'w') ktf = kde

      msfcouple = .false.
      mucouple = .true.
      IF (variable == 'u' .OR. variable == 'v' .OR. variable == 'w')msfcouple = .true.
      IF (variable == 'm' )mucouple = .false.
      xmsf = 1.
      xmu = 1.

      IF (jts - jbs .lt. spec_zone) THEN
! Y-start boundary
        DO j = jts, min(jtf,jbs+spec_zone-1)
          b_dist = j - jbs
          b_limit = b_dist
          IF(periodic_x)b_limit = 0
          DO k = kts, ktf
            DO i = max(its,b_limit+ibs), min(itf,ibe-b_limit)
              bfield = field_bdy_ys(i, k, b_dist+1) &
                   + dtbc * field_bdy_tend_ys(i, k, b_dist+1)
              if(msfcouple)xmsf = msf(i,j)
              if(mucouple)xmu = (c1(k)*mu(i,j)+c2(k))
              field(i,k,j) = xmsf*bfield/xmu
            ENDDO
          ENDDO
        ENDDO
      ENDIF

      IF (jbe - jtf .lt. spec_zone) THEN
! Y-end boundary
        DO j = max(jts,jbe-spec_zone+1), jtf
          b_dist = jbe - j
          b_limit = b_dist
          IF(periodic_x)b_limit = 0
          DO k = kts, ktf
            DO i = max(its,b_limit+ibs), min(itf,ibe-b_limit)
              bfield = field_bdy_ye(i, k, b_dist+1) &
                   + dtbc * field_bdy_tend_ye(i, k, b_dist+1)
              if(msfcouple)xmsf = msf(i,j)
              if(mucouple)xmu = (c1(k)*mu(i,j)+c2(k))
              field(i,k,j) = xmsf*bfield/xmu
            ENDDO
          ENDDO
        ENDDO
      ENDIF

    IF(.NOT.periodic_x)THEN
      IF (its - ibs .lt. spec_zone) THEN
! X-start boundary
        DO i = its, min(itf,ibs+spec_zone-1)
          b_dist = i - ibs
          DO k = kts, ktf
            DO j = max(jts,b_dist+jbs+1), min(jtf,jbe-b_dist-1)
              bfield = field_bdy_xs(j, k, b_dist+1) &
                   + dtbc * field_bdy_tend_xs(j, k, b_dist+1)
              if(msfcouple)xmsf = msf(i,j)
              if(mucouple)xmu = (c1(k)*mu(i,j)+c2(k))
              field(i,k,j) = xmsf*bfield/xmu
            ENDDO
          ENDDO
        ENDDO
      ENDIF

     IF (ibe - itf .lt. spec_zone) THEN
! X-end boundary
        DO i = max(its,ibe-spec_zone+1), itf
          b_dist = ibe - i
          DO k = kts, ktf
            DO j = max(jts,b_dist+jbs+1), min(jtf,jbe-b_dist-1)
              bfield = field_bdy_xe(j, k, b_dist+1) &
                   + dtbc * field_bdy_tend_xe(j, k, b_dist+1)
              if(msfcouple)xmsf = msf(i,j)
              if(mucouple)xmu = (c1(k)*mu(i,j)+c2(k))
              field(i,k,j) = xmsf*bfield/xmu
            ENDDO
          ENDDO
        ENDDO
      ENDIF
    ENDIF

   END SUBROUTINE spec_bdy_final_cpu
!------------------------------------------------------------------------

!=== BEGIN GPU DISPATCH zero_grad_bdy (generated by gpu/tools/gen_dispatch.py; do not edit) ===
SUBROUTINE zero_grad_bdy (field, variable_in, config_flags, spec_zone, ids, ide, jds, jde, &
     kds, kde, ims, ime, jms, jme, kms, kme, ips, ipe, jps, jpe, kps, kpe, its, ite, jts, &
     jte, kts, kte)
#ifdef WRF_HIP
  USE module_gpu_state
#endif
  IMPLICIT NONE
  INTEGER, INTENT(IN) :: spec_zone
  INTEGER, INTENT(IN) :: ids
  INTEGER, INTENT(IN) :: ide
  INTEGER, INTENT(IN) :: jds
  INTEGER, INTENT(IN) :: jde
  INTEGER, INTENT(IN) :: kds
  INTEGER, INTENT(IN) :: kde
  INTEGER, INTENT(IN) :: ims
  INTEGER, INTENT(IN) :: ime
  INTEGER, INTENT(IN) :: jms
  INTEGER, INTENT(IN) :: jme
  INTEGER, INTENT(IN) :: kms
  INTEGER, INTENT(IN) :: kme
  INTEGER, INTENT(IN) :: ips
  INTEGER, INTENT(IN) :: ipe
  INTEGER, INTENT(IN) :: jps
  INTEGER, INTENT(IN) :: jpe
  INTEGER, INTENT(IN) :: kps
  INTEGER, INTENT(IN) :: kpe
  INTEGER, INTENT(IN) :: its
  INTEGER, INTENT(IN) :: ite
  INTEGER, INTENT(IN) :: jts
  INTEGER, INTENT(IN) :: jte
  INTEGER, INTENT(IN) :: kts
  INTEGER, INTENT(IN) :: kte
  REAL, DIMENSION(ims:ime,kms:kme,jms:jme), INTENT(INOUT) :: field
  CHARACTER, INTENT(IN) :: variable_in
  type(grid_config_rec_type) :: config_flags
#ifdef WRF_HIP
  INTERFACE
    SUBROUTINE zero_grad_bdy_hip (field, variable_in, spec_zone, ips, ipe, jps, jpe, kps, &
     kpe, cfl, d) BIND(C, NAME='zero_grad_bdy_hip')
      IMPORT :: gpu_dims
      REAL :: field(*)
      INTEGER :: variable_in
      INTEGER :: spec_zone
      INTEGER :: ips
      INTEGER :: ipe
      INTEGER :: jps
      INTEGER :: jpe
      INTEGER :: kps
      INTEGER :: kpe
      INTEGER :: cfl(*)
      TYPE(gpu_dims) :: d
    END SUBROUTINE
  END INTERFACE
  TYPE(gpu_dims) :: d
  INTEGER :: ie, je, ke
  LOGICAL :: gon
  INTEGER :: cfl(1)
  CHARACTER(LEN=*), PARAMETER :: kn = 'zero_grad_bdy'
#ifdef WRF_HIP
  CALL wrf_tic()
#endif
  ie = MIN(ite,ide-1) ; je = MIN(jte,jde-1) ; ke = MIN(kte,kde-1)
  gon = gpu_kernel_on(kn)
  IF ( gon ) THEN
    CALL gpu_dims_set(d, ids,ide, jds,jde, kds,kde, ims,ime, jms,jme, kms,kme, &
                         its,ite, jts,jte, kts,kte)
    cfl(1) = MERGE(1, 0, config_flags%periodic_x)
    IF ( wrf_gpu_mode == GPU_SHADOW ) THEN
      CALL gpu_in_r(field, SIZE(field), 'field')
    ELSE   ! resident: present-or-copyin, outputs become device-dirty
      CALL gpu_acquire_r(field, SIZE(field), 'field', 1)
    END IF
    CALL zero_grad_bdy_hip(field, ICHAR(variable_in), spec_zone, ips, ipe, jps, jpe, kps, &
         kpe, cfl, d)
    IF ( wrf_gpu_mode == GPU_RESIDENT ) THEN
      CALL gpu_call_end   ! flushes to host unless inside a residency region
      GO TO 9999
    END IF
    CALL gpu_sync   ! host inputs must not change before the async copies finish
  ELSE IF ( wrf_gpu_mode == GPU_RESIDENT ) THEN   ! kernel disabled: host fallback
    CALL gpu_site('fb_zero_grad_bdy')
    CALL gpu_host_read_r(field, SIZE(field))
    CALL zero_grad_bdy_cpu(field, variable_in, config_flags, spec_zone, ids, ide, jds, jde, &
         kds, kde, ims, ime, jms, jme, kms, kme, ips, ipe, jps, jpe, kps, kpe, its, ite, &
         jts, jte, kts, kte)
    CALL gpu_host_wrote_r(field, SIZE(field))
    GO TO 9999
  END IF
#endif
  CALL zero_grad_bdy_cpu(field, variable_in, config_flags, spec_zone, ids, ide, jds, jde, &
       kds, kde, ims, ime, jms, jme, kms, kme, ips, ipe, jps, jpe, kps, kpe, its, ite, jts, &
       jte, kts, kte)
#ifdef WRF_HIP
  IF ( gon .AND. wrf_gpu_mode == GPU_SHADOW ) THEN
    CALL gpu_check3(kn, 'field', field, ims,ime,kms,kme,jms,jme, its,ite, kts,kte, jts,jte)
  END IF
#endif
9999 CONTINUE
#ifdef WRF_HIP
  CALL wrf_toc('zero_grad_bdy')
#endif
END SUBROUTINE zero_grad_bdy
!=== END GPU DISPATCH zero_grad_bdy ===
   SUBROUTINE zero_grad_bdy_cpu (  field,                     &
                               variable_in, config_flags, &
                               spec_zone,                  &
                               ids,ide, jds,jde, kds,kde,  & ! domain dims
                               ims,ime, jms,jme, kms,kme,  & ! memory dims
                               ips,ipe, jps,jpe, kps,kpe,  & ! patch  dims
                               its,ite, jts,jte, kts,kte )

!  This subroutine sets zero gradient conditions in the boundary specified region.
!  spec_zone is the width of the outer specified b.c.s that are set here.
!  (JD August 2000)

      IMPLICIT NONE

      INTEGER,      INTENT(IN   )    :: ids,ide, jds,jde, kds,kde
      INTEGER,      INTENT(IN   )    :: ims,ime, jms,jme, kms,kme
      INTEGER,      INTENT(IN   )    :: ips,ipe, jps,jpe, kps,kpe
      INTEGER,      INTENT(IN   )    :: its,ite, jts,jte, kts,kte
      INTEGER,      INTENT(IN   )    :: spec_zone
      CHARACTER,    INTENT(IN   )    :: variable_in


      REAL,  DIMENSION( ims:ime , kms:kme , jms:jme ), INTENT(INOUT) :: field
      TYPE( grid_config_rec_type ) config_flags

      CHARACTER  :: variable
      INTEGER    :: i, j, k, ibs, ibe, jbs, jbe, itf, jtf, ktf, i_inner, j_inner
      INTEGER    :: b_dist, b_limit
      LOGICAL    :: periodic_x

      periodic_x = config_flags%periodic_x

      variable = variable_in

      IF (variable == 'U') variable = 'u'
      IF (variable == 'V') variable = 'v'

      ibs = ids
      ibe = ide-1
      itf = min(ite,ide-1)
      jbs = jds
      jbe = jde-1
      jtf = min(jte,jde-1)
      ktf = kde-1
      IF (variable == 'u') ibe = ide
      IF (variable == 'u') itf = min(ite,ide)
      IF (variable == 'v') jbe = jde
      IF (variable == 'v') jtf = min(jte,jde)
      IF (variable == 'w') ktf = kde

      IF (jts - jbs .lt. spec_zone) THEN
! Y-start boundary
        DO j = jts, min(jtf,jbs+spec_zone-1)
          b_dist = j - jbs
          b_limit = b_dist
          IF(periodic_x)b_limit = 0
          DO k = kts, ktf
            DO i = max(its,b_limit+ibs), min(itf,ibe-b_limit)
              i_inner = max(i,ibs+spec_zone)
              i_inner = min(i_inner,ibe-spec_zone)
              IF(periodic_x)i_inner = i
              field(i,k,j) = field(i_inner,k,jbs+spec_zone)
            ENDDO
          ENDDO
        ENDDO
      ENDIF
      IF (jbe - jtf .lt. spec_zone) THEN
! Y-end boundary
        DO j = max(jts,jbe-spec_zone+1), jtf
          b_dist = jbe - j
          b_limit = b_dist
          IF(periodic_x)b_limit = 0
          DO k = kts, ktf
            DO i = max(its,b_limit+ibs), min(itf,ibe-b_limit)
              i_inner = max(i,ibs+spec_zone)
              i_inner = min(i_inner,ibe-spec_zone)
              IF(periodic_x)i_inner = i
              field(i,k,j) = field(i_inner,k,jbe-spec_zone)
            ENDDO
          ENDDO
        ENDDO
      ENDIF

    IF(.NOT.periodic_x)THEN
      IF (its - ibs .lt. spec_zone) THEN
! X-start boundary
        DO i = its, min(itf,ibs+spec_zone-1)
          b_dist = i - ibs
          DO k = kts, ktf
            DO j = max(jts,b_dist+jbs+1), min(jtf,jbe-b_dist-1)
              j_inner = max(j,jbs+spec_zone)
              j_inner = min(j_inner,jbe-spec_zone)
              field(i,k,j) = field(ibs+spec_zone,k,j_inner)
            ENDDO
          ENDDO
        ENDDO
      ENDIF

      IF (ibe - itf .lt. spec_zone) THEN
! X-end boundary
        DO i = max(its,ibe-spec_zone+1), itf
          b_dist = ibe - i
          DO k = kts, ktf
            DO j = max(jts,b_dist+jbs+1), min(jtf,jbe-b_dist-1)
              j_inner = max(j,jbs+spec_zone)
              j_inner = min(j_inner,jbe-spec_zone)
              field(i,k,j) = field(ibe-spec_zone,k,j_inner)
            ENDDO
          ENDDO
        ENDDO
      ENDIF
    ENDIF

   END SUBROUTINE zero_grad_bdy_cpu
!------------------------------------------------------------------------

!=== BEGIN GPU DISPATCH flow_dep_bdy (generated by gpu/tools/gen_dispatch.py; do not edit) ===
SUBROUTINE flow_dep_bdy (field, u, v, config_flags, spec_zone, ids, ide, jds, jde, kds, &
     kde, ims, ime, jms, jme, kms, kme, ips, ipe, jps, jpe, kps, kpe, its, ite, jts, jte, &
     kts, kte)
#ifdef WRF_HIP
  USE module_gpu_state
#endif
  IMPLICIT NONE
  INTEGER, INTENT(IN) :: spec_zone
  INTEGER, INTENT(IN) :: ids
  INTEGER, INTENT(IN) :: ide
  INTEGER, INTENT(IN) :: jds
  INTEGER, INTENT(IN) :: jde
  INTEGER, INTENT(IN) :: kds
  INTEGER, INTENT(IN) :: kde
  INTEGER, INTENT(IN) :: ims
  INTEGER, INTENT(IN) :: ime
  INTEGER, INTENT(IN) :: jms
  INTEGER, INTENT(IN) :: jme
  INTEGER, INTENT(IN) :: kms
  INTEGER, INTENT(IN) :: kme
  INTEGER, INTENT(IN) :: ips
  INTEGER, INTENT(IN) :: ipe
  INTEGER, INTENT(IN) :: jps
  INTEGER, INTENT(IN) :: jpe
  INTEGER, INTENT(IN) :: kps
  INTEGER, INTENT(IN) :: kpe
  INTEGER, INTENT(IN) :: its
  INTEGER, INTENT(IN) :: ite
  INTEGER, INTENT(IN) :: jts
  INTEGER, INTENT(IN) :: jte
  INTEGER, INTENT(IN) :: kts
  INTEGER, INTENT(IN) :: kte
  REAL, DIMENSION(ims:ime,kms:kme,jms:jme), INTENT(INOUT) :: field
  REAL, DIMENSION(ims:ime,kms:kme,jms:jme), INTENT(IN) :: u
  REAL, DIMENSION(ims:ime,kms:kme,jms:jme), INTENT(IN) :: v
  type(grid_config_rec_type) :: config_flags
#ifdef WRF_HIP
  INTERFACE
    SUBROUTINE flow_dep_bdy_hip (field, u, v, spec_zone, ips, ipe, jps, jpe, kps, kpe, cfl, &
     d) BIND(C, NAME='flow_dep_bdy_hip')
      IMPORT :: gpu_dims
      REAL :: field(*)
      REAL :: u(*)
      REAL :: v(*)
      INTEGER :: spec_zone
      INTEGER :: ips
      INTEGER :: ipe
      INTEGER :: jps
      INTEGER :: jpe
      INTEGER :: kps
      INTEGER :: kpe
      INTEGER :: cfl(*)
      TYPE(gpu_dims) :: d
    END SUBROUTINE
  END INTERFACE
  TYPE(gpu_dims) :: d
  INTEGER :: ie, je, ke
  LOGICAL :: gon
  INTEGER :: cfl(1)
  CHARACTER(LEN=*), PARAMETER :: kn = 'flow_dep_bdy'
#ifdef WRF_HIP
  CALL wrf_tic()
#endif
  ie = MIN(ite,ide-1) ; je = MIN(jte,jde-1) ; ke = MIN(kte,kde-1)
  gon = gpu_kernel_on(kn)
  IF ( gon ) THEN
    CALL gpu_dims_set(d, ids,ide, jds,jde, kds,kde, ims,ime, jms,jme, kms,kme, &
                         its,ite, jts,jte, kts,kte)
    cfl(1) = MERGE(1, 0, config_flags%periodic_x)
    IF ( wrf_gpu_mode == GPU_SHADOW ) THEN
      CALL gpu_in_r(field, SIZE(field), 'field')
      CALL gpu_in_r(u, SIZE(u), 'u')
      CALL gpu_in_r(v, SIZE(v), 'v')
    ELSE   ! resident: present-or-copyin, outputs become device-dirty
      CALL gpu_acquire_r(field, SIZE(field), 'field', 1)
      CALL gpu_acquire_r(u, SIZE(u), 'u', 0)
      CALL gpu_acquire_r(v, SIZE(v), 'v', 0)
    END IF
    CALL flow_dep_bdy_hip(field, u, v, spec_zone, ips, ipe, jps, jpe, kps, kpe, cfl, d)
    IF ( wrf_gpu_mode == GPU_RESIDENT ) THEN
      CALL gpu_call_end   ! flushes to host unless inside a residency region
      GO TO 9999
    END IF
    CALL gpu_sync   ! host inputs must not change before the async copies finish
  ELSE IF ( wrf_gpu_mode == GPU_RESIDENT ) THEN   ! kernel disabled: host fallback
    CALL gpu_site('fb_flow_dep_bdy')
    CALL gpu_host_read_r(field, SIZE(field))
    CALL gpu_host_read_r(u, SIZE(u))
    CALL gpu_host_read_r(v, SIZE(v))
    CALL flow_dep_bdy_cpu(field, u, v, config_flags, spec_zone, ids, ide, jds, jde, kds, &
         kde, ims, ime, jms, jme, kms, kme, ips, ipe, jps, jpe, kps, kpe, its, ite, jts, &
         jte, kts, kte)
    CALL gpu_host_wrote_r(field, SIZE(field))
    GO TO 9999
  END IF
#endif
  CALL flow_dep_bdy_cpu(field, u, v, config_flags, spec_zone, ids, ide, jds, jde, kds, kde, &
       ims, ime, jms, jme, kms, kme, ips, ipe, jps, jpe, kps, kpe, its, ite, jts, jte, kts, &
       kte)
#ifdef WRF_HIP
  IF ( gon .AND. wrf_gpu_mode == GPU_SHADOW ) THEN
    CALL gpu_check3(kn, 'field', field, ims,ime,kms,kme,jms,jme, its,ite, kts,kte, jts,jte)
  END IF
#endif
9999 CONTINUE
#ifdef WRF_HIP
  CALL wrf_toc('flow_dep_bdy')
#endif
END SUBROUTINE flow_dep_bdy
!=== END GPU DISPATCH flow_dep_bdy ===
   SUBROUTINE flow_dep_bdy_cpu  (  field,                     &
                               u, v, config_flags, &
                               spec_zone,                  &
                               ids,ide, jds,jde, kds,kde,  & ! domain dims
                               ims,ime, jms,jme, kms,kme,  & ! memory dims
                               ips,ipe, jps,jpe, kps,kpe,  & ! patch  dims
                               its,ite, jts,jte, kts,kte )

!  This subroutine sets zero gradient conditions for outflow and zero value
!  for inflow in the boundary specified region. Note that field must be unstaggered.
!  The velocities, u and v, will only be used to check their sign (coupled vels OK)
!  spec_zone is the width of the outer specified b.c.s that are set here.
!  (JD August 2000)

      IMPLICIT NONE

      INTEGER,      INTENT(IN   )    :: ids,ide, jds,jde, kds,kde
      INTEGER,      INTENT(IN   )    :: ims,ime, jms,jme, kms,kme
      INTEGER,      INTENT(IN   )    :: ips,ipe, jps,jpe, kps,kpe
      INTEGER,      INTENT(IN   )    :: its,ite, jts,jte, kts,kte
      INTEGER,      INTENT(IN   )    :: spec_zone


      REAL,  DIMENSION( ims:ime , kms:kme , jms:jme ), INTENT(INOUT) :: field
      REAL,  DIMENSION( ims:ime , kms:kme , jms:jme ), INTENT(IN   ) :: u
      REAL,  DIMENSION( ims:ime , kms:kme , jms:jme ), INTENT(IN   ) :: v
      TYPE( grid_config_rec_type ) config_flags

      INTEGER    :: i, j, k, ibs, ibe, jbs, jbe, itf, jtf, ktf, i_inner, j_inner
      INTEGER    :: b_dist, b_limit
      LOGICAL    :: periodic_x

      periodic_x = config_flags%periodic_x

      ibs = ids
      ibe = ide-1
      itf = min(ite,ide-1)
      jbs = jds
      jbe = jde-1
      jtf = min(jte,jde-1)
      ktf = kde-1

      IF (jts - jbs .lt. spec_zone) THEN
! Y-start boundary
        DO j = jts, min(jtf,jbs+spec_zone-1)
          b_dist = j - jbs
          b_limit = b_dist
          IF(periodic_x)b_limit = 0
          DO k = kts, ktf
            DO i = max(its,b_limit+ibs), min(itf,ibe-b_limit)
              i_inner = max(i,ibs+spec_zone)
              i_inner = min(i_inner,ibe-spec_zone)
              IF(periodic_x)i_inner = i
              IF(v(i,k,j) .lt. 0.)THEN
                field(i,k,j) = field(i_inner,k,jbs+spec_zone)
              ELSE
                field(i,k,j) = 0.
              ENDIF
            ENDDO
          ENDDO
        ENDDO
      ENDIF
      IF (jbe - jtf .lt. spec_zone) THEN
! Y-end boundary
        DO j = max(jts,jbe-spec_zone+1), jtf
          b_dist = jbe - j
          b_limit = b_dist
          IF(periodic_x)b_limit = 0
          DO k = kts, ktf
            DO i = max(its,b_limit+ibs), min(itf,ibe-b_limit)
              i_inner = max(i,ibs+spec_zone)
              i_inner = min(i_inner,ibe-spec_zone)
              IF(periodic_x)i_inner = i
              IF(v(i,k,j+1) .gt. 0.)THEN
                field(i,k,j) = field(i_inner,k,jbe-spec_zone)
              ELSE
                field(i,k,j) = 0.
              ENDIF
            ENDDO
          ENDDO
        ENDDO
      ENDIF

    IF(.NOT.periodic_x)THEN
      IF (its - ibs .lt. spec_zone) THEN
! X-start boundary
        DO i = its, min(itf,ibs+spec_zone-1)
          b_dist = i - ibs
          DO k = kts, ktf
            DO j = max(jts,b_dist+jbs+1), min(jtf,jbe-b_dist-1)
              j_inner = max(j,jbs+spec_zone)
              j_inner = min(j_inner,jbe-spec_zone)
              IF(u(i,k,j) .lt. 0.)THEN
                field(i,k,j) = field(ibs+spec_zone,k,j_inner)
              ELSE
                field(i,k,j) = 0.
              ENDIF
            ENDDO
          ENDDO
        ENDDO
      ENDIF

      IF (ibe - itf .lt. spec_zone) THEN
! X-end boundary
        DO i = max(its,ibe-spec_zone+1), itf
          b_dist = ibe - i
          DO k = kts, ktf
            DO j = max(jts,b_dist+jbs+1), min(jtf,jbe-b_dist-1)
              j_inner = max(j,jbs+spec_zone)
              j_inner = min(j_inner,jbe-spec_zone)
              IF(u(i+1,k,j) .gt. 0.)THEN
                field(i,k,j) = field(ibe-spec_zone,k,j_inner)
              ELSE
                field(i,k,j) = 0.
              ENDIF
            ENDDO
          ENDDO
        ENDDO
      ENDIF
    ENDIF

   END SUBROUTINE flow_dep_bdy_cpu

!------------------------------------------------------------------------------

!=== BEGIN GPU DISPATCH flow_dep_bdy_qnn (generated by gpu/tools/gen_dispatch.py; do not edit) ===
SUBROUTINE flow_dep_bdy_qnn (field, u, v, config_flags, spec_zone, ccn_conc, ids, ide, jds, &
     jde, kds, kde, ims, ime, jms, jme, kms, kme, ips, ipe, jps, jpe, kps, kpe, its, ite, &
     jts, jte, kts, kte)
#ifdef WRF_HIP
  USE module_gpu_state
#endif
  IMPLICIT NONE
  INTEGER, INTENT(IN) :: spec_zone
  INTEGER, INTENT(IN) :: ids
  INTEGER, INTENT(IN) :: ide
  INTEGER, INTENT(IN) :: jds
  INTEGER, INTENT(IN) :: jde
  INTEGER, INTENT(IN) :: kds
  INTEGER, INTENT(IN) :: kde
  INTEGER, INTENT(IN) :: ims
  INTEGER, INTENT(IN) :: ime
  INTEGER, INTENT(IN) :: jms
  INTEGER, INTENT(IN) :: jme
  INTEGER, INTENT(IN) :: kms
  INTEGER, INTENT(IN) :: kme
  INTEGER, INTENT(IN) :: ips
  INTEGER, INTENT(IN) :: ipe
  INTEGER, INTENT(IN) :: jps
  INTEGER, INTENT(IN) :: jpe
  INTEGER, INTENT(IN) :: kps
  INTEGER, INTENT(IN) :: kpe
  INTEGER, INTENT(IN) :: its
  INTEGER, INTENT(IN) :: ite
  INTEGER, INTENT(IN) :: jts
  INTEGER, INTENT(IN) :: jte
  INTEGER, INTENT(IN) :: kts
  INTEGER, INTENT(IN) :: kte
  REAL, DIMENSION(ims:ime,kms:kme,jms:jme), INTENT(INOUT) :: field
  REAL, DIMENSION(ims:ime,kms:kme,jms:jme), INTENT(IN) :: u
  REAL, DIMENSION(ims:ime,kms:kme,jms:jme), INTENT(IN) :: v
  type(grid_config_rec_type) :: config_flags
  REAL, INTENT(IN) :: ccn_conc
#ifdef WRF_HIP
  CALL wrf_tic()
#endif
#ifdef WRF_HIP
  IF ( wrf_gpu_mode == GPU_RESIDENT ) THEN
    CALL gpu_site('fb_flow_dep_bdy_qnn')
    CALL gpu_host_read_r(field, SIZE(field))
    CALL gpu_host_read_r(u, SIZE(u))
    CALL gpu_host_read_r(v, SIZE(v))
    CALL flow_dep_bdy_qnn_cpu(field, u, v, config_flags, spec_zone, ccn_conc, ids, ide, &
         jds, jde, kds, kde, ims, ime, jms, jme, kms, kme, ips, ipe, jps, jpe, kps, kpe, &
         its, ite, jts, jte, kts, kte)
    CALL gpu_host_wrote_r(field, SIZE(field))
    GO TO 9999
  END IF
#endif
  CALL flow_dep_bdy_qnn_cpu(field, u, v, config_flags, spec_zone, ccn_conc, ids, ide, jds, &
       jde, kds, kde, ims, ime, jms, jme, kms, kme, ips, ipe, jps, jpe, kps, kpe, its, ite, &
       jts, jte, kts, kte)
9999 CONTINUE
#ifdef WRF_HIP
  CALL wrf_toc('flow_dep_bdy_qnn')
#endif
END SUBROUTINE flow_dep_bdy_qnn
!=== END GPU DISPATCH flow_dep_bdy_qnn ===
   SUBROUTINE flow_dep_bdy_qnn_cpu  (  field,          &
                               u, v, config_flags, &
                               spec_zone,                  &
                               ccn_conc,                   & ! RAS
                               ids,ide, jds,jde, kds,kde,  & ! domain dims
                               ims,ime, jms,jme, kms,kme,  & ! memory dims
                               ips,ipe, jps,jpe, kps,kpe,  & ! patch  dims
                               its,ite, jts,jte, kts,kte )

!  This subroutine sets zero gradient conditions for outflow and zero value
!  for inflow in the boundary specified region. Note that field must be unstaggered.
!  The velocities, u and v, will only be used to check their sign (coupled vels OK)
!  spec_zone is the width of the outer specified b.c.s that are set here.
!  (JD August 2000)

      IMPLICIT NONE

      INTEGER,      INTENT(IN   )    :: ids,ide, jds,jde, kds,kde
      INTEGER,      INTENT(IN   )    :: ims,ime, jms,jme, kms,kme
      INTEGER,      INTENT(IN   )    :: ips,ipe, jps,jpe, kps,kpe
      INTEGER,      INTENT(IN   )    :: its,ite, jts,jte, kts,kte
      INTEGER,      INTENT(IN   )    :: spec_zone
      REAL,         INTENT(IN   )    :: ccn_conc ! RAS


      REAL,  DIMENSION( ims:ime , kms:kme , jms:jme ), INTENT(INOUT) :: field
      REAL,  DIMENSION( ims:ime , kms:kme , jms:jme ), INTENT(IN   ) :: u
      REAL,  DIMENSION( ims:ime , kms:kme , jms:jme ), INTENT(IN   ) :: v
      TYPE( grid_config_rec_type ) config_flags

      INTEGER    :: i, j, k, ibs, ibe, jbs, jbe, itf, jtf, ktf, i_inner, j_inner
      INTEGER    :: b_dist, b_limit
      LOGICAL    :: periodic_x

      periodic_x = config_flags%periodic_x

      ibs = ids
      ibe = ide-1
      itf = min(ite,ide-1)
      jbs = jds
      jbe = jde-1
      jtf = min(jte,jde-1)
      ktf = kde-1

      IF (jts - jbs .lt. spec_zone) THEN
! Y-start boundary
        DO j = jts, min(jtf,jbs+spec_zone-1)
          b_dist = j - jbs
          b_limit = b_dist
          IF(periodic_x)b_limit = 0
          DO k = kts, ktf
            DO i = max(its,b_limit+ibs), min(itf,ibe-b_limit)
              i_inner = max(i,ibs+spec_zone)
              i_inner = min(i_inner,ibe-spec_zone)
              IF(periodic_x)i_inner = i
              IF(v(i,k,j) .lt. 0.)THEN
                field(i,k,j) = field(i_inner,k,jbs+spec_zone)
              ELSE
                field(i,k,j) = ccn_conc ! RAS
              ENDIF
            ENDDO
          ENDDO
        ENDDO
      ENDIF   
      IF (jbe - jtf .lt. spec_zone) THEN
! Y-end boundary
        DO j = max(jts,jbe-spec_zone+1), jtf
          b_dist = jbe - j
          b_limit = b_dist
          IF(periodic_x)b_limit = 0
          DO k = kts, ktf
            DO i = max(its,b_limit+ibs), min(itf,ibe-b_limit)
              i_inner = max(i,ibs+spec_zone)
              i_inner = min(i_inner,ibe-spec_zone)
              IF(periodic_x)i_inner = i
              IF(v(i,k,j+1) .gt. 0.)THEN
                field(i,k,j) = field(i_inner,k,jbe-spec_zone)
              ELSE
                field(i,k,j) = ccn_conc ! RAS
              ENDIF
            ENDDO
          ENDDO
        ENDDO
      ENDIF

    IF(.NOT.periodic_x)THEN
      IF (its - ibs .lt. spec_zone) THEN
! X-start boundary
        DO i = its, min(itf,ibs+spec_zone-1)
          b_dist = i - ibs
          DO k = kts, ktf
            DO j = max(jts,b_dist+jbs+1), min(jtf,jbe-b_dist-1)
              j_inner = max(j,jbs+spec_zone)
              j_inner = min(j_inner,jbe-spec_zone)
              IF(u(i,k,j) .lt. 0.)THEN
                field(i,k,j) = field(ibs+spec_zone,k,j_inner)
              ELSE
                field(i,k,j) = ccn_conc ! RAS
              ENDIF
            ENDDO
          ENDDO
        ENDDO
      ENDIF

      IF (ibe - itf .lt. spec_zone) THEN
! X-end boundary
        DO i = max(its,ibe-spec_zone+1), itf
          b_dist = ibe - i
          DO k = kts, ktf
            DO j = max(jts,b_dist+jbs+1), min(jtf,jbe-b_dist-1)
              j_inner = max(j,jbs+spec_zone)
              j_inner = min(j_inner,jbe-spec_zone)
              IF(u(i+1,k,j) .gt. 0.)THEN
                field(i,k,j) = field(ibe-spec_zone,k,j_inner)
              ELSE
                field(i,k,j) = ccn_conc ! RAS
              ENDIF
            ENDDO
          ENDDO
        ENDDO
      ENDIF
    ENDIF

   END SUBROUTINE flow_dep_bdy_qnn_cpu

!-------------------------for ntu3m-------------------------------------------------
!=== BEGIN GPU DISPATCH flow_dep_bdy_fixed_inflow (generated by gpu/tools/gen_dispatch.py; do not edit) ===
SUBROUTINE flow_dep_bdy_fixed_inflow (field, u, v, config_flags, spec_zone, ids, ide, jds, &
     jde, kds, kde, ims, ime, jms, jme, kms, kme, ips, ipe, jps, jpe, kps, kpe, its, ite, &
     jts, jte, kts, kte)
#ifdef WRF_HIP
  USE module_gpu_state
#endif
  IMPLICIT NONE
  INTEGER, INTENT(IN) :: spec_zone
  INTEGER, INTENT(IN) :: ids
  INTEGER, INTENT(IN) :: ide
  INTEGER, INTENT(IN) :: jds
  INTEGER, INTENT(IN) :: jde
  INTEGER, INTENT(IN) :: kds
  INTEGER, INTENT(IN) :: kde
  INTEGER, INTENT(IN) :: ims
  INTEGER, INTENT(IN) :: ime
  INTEGER, INTENT(IN) :: jms
  INTEGER, INTENT(IN) :: jme
  INTEGER, INTENT(IN) :: kms
  INTEGER, INTENT(IN) :: kme
  INTEGER, INTENT(IN) :: ips
  INTEGER, INTENT(IN) :: ipe
  INTEGER, INTENT(IN) :: jps
  INTEGER, INTENT(IN) :: jpe
  INTEGER, INTENT(IN) :: kps
  INTEGER, INTENT(IN) :: kpe
  INTEGER, INTENT(IN) :: its
  INTEGER, INTENT(IN) :: ite
  INTEGER, INTENT(IN) :: jts
  INTEGER, INTENT(IN) :: jte
  INTEGER, INTENT(IN) :: kts
  INTEGER, INTENT(IN) :: kte
  REAL, DIMENSION(ims:ime,kms:kme,jms:jme), INTENT(INOUT) :: field
  REAL, DIMENSION(ims:ime,kms:kme,jms:jme), INTENT(IN) :: u
  REAL, DIMENSION(ims:ime,kms:kme,jms:jme), INTENT(IN) :: v
  type(grid_config_rec_type) :: config_flags
#ifdef WRF_HIP
  CALL wrf_tic()
#endif
#ifdef WRF_HIP
  IF ( wrf_gpu_mode == GPU_RESIDENT ) THEN
    CALL gpu_site('fb_flow_dep_bdy_fixed_inflow')
    CALL gpu_host_read_r(field, SIZE(field))
    CALL gpu_host_read_r(u, SIZE(u))
    CALL gpu_host_read_r(v, SIZE(v))
    CALL flow_dep_bdy_fixed_inflow_cpu(field, u, v, config_flags, spec_zone, ids, ide, jds, &
         jde, kds, kde, ims, ime, jms, jme, kms, kme, ips, ipe, jps, jpe, kps, kpe, its, &
         ite, jts, jte, kts, kte)
    CALL gpu_host_wrote_r(field, SIZE(field))
    GO TO 9999
  END IF
#endif
  CALL flow_dep_bdy_fixed_inflow_cpu(field, u, v, config_flags, spec_zone, ids, ide, jds, &
       jde, kds, kde, ims, ime, jms, jme, kms, kme, ips, ipe, jps, jpe, kps, kpe, its, ite, &
       jts, jte, kts, kte)
9999 CONTINUE
#ifdef WRF_HIP
  CALL wrf_toc('flow_dep_bdy_fixed_inflow')
#endif
END SUBROUTINE flow_dep_bdy_fixed_inflow
!=== END GPU DISPATCH flow_dep_bdy_fixed_inflow ===
   SUBROUTINE flow_dep_bdy_fixed_inflow_cpu(field,u,v,config_flags,        &
                               spec_zone,ids,ide,jds,jde,kds,kde,ims,  &
                               ime,jms,jme,kms,kme,ips,ipe,jps,jpe,kps,&
                               kpe,its,ite,jts,jte,kts,kte)
!-------------------------------------------------------------------------------
      IMPLICIT NONE
      INTEGER, INTENT(IN) :: ids,ide,jds,jde,kds,kde,ims,ime,jms,jme,  &
                             kms,kme,ips,ipe,jps,jpe,kps,kpe,its,ite,  &
                             jts,jte,kts,kte,spec_zone
      REAL, DIMENSION(ims:ime,kms:kme,jms:jme), INTENT(INOUT) :: field
      REAL, DIMENSION(ims:ime,kms:kme,jms:jme), INTENT(IN) :: u,v
      TYPE( grid_config_rec_type ) config_flags
      INTEGER :: i,j,k,ibs,ibe,jbs,jbe,itf,jtf,ktf,i_inner,j_inner,    &
                 b_dist,b_limit
      LOGICAL :: periodic_x

      periodic_x = config_flags%periodic_x
      ibs = ids
      ibe = ide-1
      itf = min(ite,ide-1)
      jbs = jds
      jbe = jde-1
      jtf = min(jte,jde-1)
      ktf = kde-1

      IF (jts - jbs .lt. spec_zone) THEN
! Y-start boundary
        DO j = jts, min(jtf,jbs+spec_zone-1)
          b_dist = j - jbs
          b_limit = b_dist
          IF (periodic_x) b_limit = 0
          DO k = kts, ktf
            DO i = max(its,b_limit+ibs),min(itf,ibe-b_limit)
              i_inner = max(i,ibs+spec_zone)
              i_inner = min(i_inner,ibe-spec_zone)
              IF (periodic_x) i_inner = i
              IF (v(i,k,j) .lt. 0.) THEN
                field(i,k,j) = field(i_inner,k,jbs+spec_zone)
              ELSE
                field(i,k,j) = field(i,k,j)
              ENDIF
            ENDDO
          ENDDO
        ENDDO
      ENDIF
      IF (jbe - jtf .lt. spec_zone) THEN
! Y-end boundary
        DO j = max(jts,jbe-spec_zone+1),jtf
          b_dist = jbe - j
          b_limit = b_dist
          IF (periodic_x) b_limit = 0
          DO k = kts,ktf
            DO i = max(its,b_limit+ibs),min(itf,ibe-b_limit)
              i_inner = max(i,ibs+spec_zone)
              i_inner = min(i_inner,ibe-spec_zone)
              IF (periodic_x) i_inner = i
              IF (v(i,k,j+1) .gt. 0.) THEN
                field(i,k,j) = field(i_inner,k,jbe-spec_zone)
              ELSE
                field(i,k,j) = field(i,k,j)
              ENDIF
            ENDDO
          ENDDO
        ENDDO
      ENDIF

      IF (.NOT.periodic_x) THEN
        IF (its - ibs .lt. spec_zone) THEN
! X-start boundary
          DO i = its, min(itf,ibs+spec_zone-1)
            b_dist = i - ibs
            DO k = kts, ktf
              DO j = max(jts,b_dist+jbs+1),min(jtf,jbe-b_dist-1)
                j_inner = max(j,jbs+spec_zone)
                j_inner = min(j_inner,jbe-spec_zone)
                IF (u(i,k,j) .lt. 0.) THEN
                  field(i,k,j) = field(ibs+spec_zone,k,j_inner)
                ELSE
                  field(i,k,j) = field(i,k,j)
                ENDIF
              ENDDO
            ENDDO
          ENDDO
        ENDIF
        IF (ibe - itf .lt. spec_zone) THEN
! X-end boundary
          DO i = max(its,ibe-spec_zone+1),itf
            b_dist = ibe - i
            DO k = kts, ktf
              DO j = max(jts,b_dist+jbs+1),min(jtf,jbe-b_dist-1)
                j_inner = max(j,jbs+spec_zone)
                j_inner = min(j_inner,jbe-spec_zone)
                IF (u(i+1,k,j) .gt. 0.) THEN
                  field(i,k,j) = field(ibe-spec_zone,k,j_inner)
                ELSE
                  field(i,k,j) = field(i,k,j)
                ENDIF
              ENDDO
            ENDDO
          ENDDO
        ENDIF
      ENDIF

   END SUBROUTINE flow_dep_bdy_fixed_inflow_cpu
!----------------------------for ntu3m--------------------------------------------

!------------------------------------------------------------------------------

 SUBROUTINE stuff_bdy_new ( data3d , space_bdy_xs, space_bdy_xe, space_bdy_ys, space_bdy_ye, &
                             char_stagger , &
                             spec_bdy_width , &
                             ids, ide, jds, jde, kds, kde , &
                             ims, ime, jms, jme, kms, kme , &
                             its, ite, jts, jte, kts, kte )

 !  This routine puts the data in the 3d arrays into the proper locations
 !  for the lateral boundary arrays.

    USE module_state_description
    
    IMPLICIT NONE

    INTEGER , INTENT(IN) :: ids, ide, jds, jde, kds, kde
    INTEGER , INTENT(IN) :: ims, ime, jms, jme, kms, kme
    INTEGER , INTENT(IN) :: its, ite, jts, jte, kts, kte
    INTEGER , INTENT(IN) :: spec_bdy_width
    REAL , DIMENSION(ims:ime,kms:kme,jms:jme) , INTENT(IN) :: data3d
    REAL , DIMENSION(jms:jme,kds:kde,spec_bdy_width) , INTENT(OUT) :: space_bdy_xs, space_bdy_xe
    REAL , DIMENSION(ims:ime,kds:kde,spec_bdy_width) , INTENT(OUT) :: space_bdy_ys, space_bdy_ye
    CHARACTER (LEN=1) , INTENT(IN) :: char_stagger

    INTEGER :: i , ii , j , jj , k

    !  There are four lateral boundary locations that are stored.

    !  X start boundary

    IF ( char_stagger .EQ. 'W' ) THEN
       DO j = MAX(jds,jts) , MIN(jde-1,jte)
       DO k = kds , kde
       DO i = MAX(ids,its) , MIN(ids + spec_bdy_width - 1,ite)
          space_bdy_xs(j,k,i) = data3d(i,k,j)
       END DO
       END DO
       END DO
    ELSE IF ( char_stagger .EQ. 'M' ) THEN
       DO j = MAX(jds,jts) , MIN(jde-1,jte)
       DO k = kds , kde
       DO i = MAX(ids,its) , MIN(ids + spec_bdy_width - 1,ite)
          space_bdy_xs(j,k,i) = data3d(i,k,j)
       END DO
       END DO
       END DO
    ELSE IF ( char_stagger .EQ. 'V' ) THEN
       DO j = MAX(jds,jts) , MIN(jde,jte)
       DO k = kds , kde - 1
       DO i = MAX(ids,its) , MIN(ids + spec_bdy_width - 1,ite)
          space_bdy_xs(j,k,i) = data3d(i,k,j)
       END DO
       END DO
       END DO
    ELSE
       DO j = MAX(jds,jts) , MIN(jde-1,jte)
       DO k = kds , kde - 1
       DO i = MAX(ids,its) , MIN(ids + spec_bdy_width - 1,ite)
          space_bdy_xs(j,k,i) = data3d(i,k,j)
       END DO
       END DO
       END DO
    END IF

    !  X end boundary

    IF      ( char_stagger .EQ. 'U' ) THEN
       DO j = MAX(jds,jts) , MIN(jde-1,jte)
       DO k = kds , kde - 1
       DO i = MIN(ide,ite) , MAX(ide - spec_bdy_width + 1,its) , -1
          ii = ide - i + 1
          space_bdy_xe(j,k,ii) = data3d(i,k,j)
       END DO
       END DO
       END DO
    ELSE IF ( char_stagger .EQ. 'V' ) THEN
       DO j = MAX(jds,jts) , MIN(jde,jte)
       DO k = kds , kde - 1
       DO i = MIN(ide - 1,ite) , MAX(ide - spec_bdy_width,its) , -1
          ii = ide - i
          space_bdy_xe(j,k,ii) = data3d(i,k,j)
       END DO
       END DO
       END DO
    ELSE IF ( char_stagger .EQ. 'W' ) THEN
       DO j = MAX(jds,jts) , MIN(jde-1,jte)
       DO k = kds , kde
       DO i = MIN(ide - 1,ite) , MAX(ide - spec_bdy_width,its) , -1
          ii = ide - i
          space_bdy_xe(j,k,ii) = data3d(i,k,j)
       END DO
       END DO
       END DO
    ELSE IF ( char_stagger .EQ. 'M' ) THEN
       DO j = MAX(jds,jts) , MIN(jde-1,jte)
       DO k = kds , kde
       DO i = MIN(ide - 1,ite) , MAX(ide - spec_bdy_width,its) , -1
          ii = ide - i
          space_bdy_xe(j,k,ii) = data3d(i,k,j)
       END DO
       END DO
       END DO
    ELSE
       DO j = MAX(jds,jts) , MIN(jde-1,jte)
       DO k = kds , kde - 1
       DO i = MIN(ide - 1,ite) , MAX(ide - spec_bdy_width,its) , -1
          ii = ide - i
          space_bdy_xe(j,k,ii) = data3d(i,k,j)
       END DO
       END DO
       END DO
    END IF

    !  Y start boundary

    IF ( char_stagger .EQ. 'W' ) THEN
       DO j = MAX(jds,jts) , MIN(jds + spec_bdy_width - 1,jte)
       DO k = kds , kde
       DO i = MAX(ids,its) , MIN(ide-1,ite)
          space_bdy_ys(i,k,j) = data3d(i,k,j)
       END DO
       END DO
       END DO
    ELSE IF ( char_stagger .EQ. 'M' ) THEN
       DO j = MAX(jds,jts) , MIN(jds + spec_bdy_width - 1,jte)
       DO k = kds , kde
       DO i = MAX(ids,its) , MIN(ide-1,ite)
          space_bdy_ys(i,k,j) = data3d(i,k,j)
       END DO
       END DO
       END DO
    ELSE IF ( char_stagger .EQ. 'U' ) THEN
       DO j = MAX(jds,jts) , MIN(jds + spec_bdy_width - 1,jte)
       DO k = kds , kde - 1
       DO i = MAX(ids,its) , MIN(ide,ite)
          space_bdy_ys(i,k,j) = data3d(i,k,j)
       END DO
       END DO
       END DO
    ELSE
       DO j = MAX(jds,jts) , MIN(jds + spec_bdy_width - 1,jte)
       DO k = kds , kde - 1
       DO i = MAX(ids,its) , MIN(ide-1,ite)
          space_bdy_ys(i,k,j) = data3d(i,k,j)
       END DO
       END DO
       END DO
    END IF

    !  Y end boundary

    IF      ( char_stagger .EQ. 'V' ) THEN
       DO j = MIN(jde,jte) , MAX(jde - spec_bdy_width + 1,jts) , -1
       DO k = kds , kde - 1
       DO i = MAX(ids,its) , MIN(ide-1,ite)
          jj = jde - j + 1
          space_bdy_ye(i,k,jj) = data3d(i,k,j)
       END DO
       END DO
       END DO
    ELSE IF ( char_stagger .EQ. 'U' ) THEN
       DO j = MIN(jde-1,jte) , MAX(jde - spec_bdy_width,jts) , -1
       DO k = kds , kde - 1
       DO i = MAX(ids,its) , MIN(ide,ite)
          jj = jde - j
          space_bdy_ye(i,k,jj) = data3d(i,k,j)
       END DO
       END DO
       END DO
    ELSE IF ( char_stagger .EQ. 'W' ) THEN
       DO j = MIN(jde-1,jte) , MAX(jde - spec_bdy_width,jts) , -1
       DO k = kds , kde
       DO i = MAX(ids,its) , MIN(ide-1,ite)
          jj = jde - j
          space_bdy_ye(i,k,jj) = data3d(i,k,j)
       END DO
       END DO
       END DO
    ELSE IF ( char_stagger .EQ. 'M' ) THEN
       DO j = MIN(jde-1,jte) , MAX(jde - spec_bdy_width,jts) , -1
       DO k = kds , kde
       DO i = MAX(ids,its) , MIN(ide-1,ite)
          jj = jde - j
          space_bdy_ye(i,k,jj) = data3d(i,k,j)
       END DO
       END DO
       END DO
    ELSE
       DO j = MIN(jde-1,jte) , MAX(jde - spec_bdy_width,jts) , -1
       DO k = kds , kde - 1
       DO i = MAX(ids,its) , MIN(ide-1,ite)
          jj = jde - j
          space_bdy_ye(i,k,jj) = data3d(i,k,j)
       END DO
       END DO
       END DO
    END IF
    
 END SUBROUTINE stuff_bdy_new

 SUBROUTINE stuff_bdytend_new ( data3dnew , data3dold , time_diff , &
                             space_bdy_xs, space_bdy_xe, space_bdy_ys, space_bdy_ye, &
                             char_stagger , &
                             spec_bdy_width , &
                             ids, ide, jds, jde, kds, kde , &
                             ims, ime, jms, jme, kms, kme , &
                             its, ite, jts, jte, kts, kte )

 !  This routine puts the tendency data into the proper locations
 !  for the lateral boundary arrays.

    USE module_state_description
    
    IMPLICIT NONE

    INTEGER , INTENT(IN) :: ids, ide, jds, jde, kds, kde
    INTEGER , INTENT(IN) :: ims, ime, jms, jme, kms, kme
    INTEGER , INTENT(IN) :: its, ite, jts, jte, kts, kte
    INTEGER , INTENT(IN) :: spec_bdy_width
    REAL , DIMENSION(ims:ime,kms:kme,jms:jme) , INTENT(IN) :: data3dnew , data3dold
    REAL , DIMENSION(jms:jme,kds:kde,spec_bdy_width) , INTENT(OUT) :: space_bdy_xs, space_bdy_xe
    REAL , DIMENSION(ims:ime,kds:kde,spec_bdy_width) , INTENT(OUT) :: space_bdy_ys, space_bdy_ye
    CHARACTER (LEN=1) , INTENT(IN) :: char_stagger
    REAL , INTENT(IN) :: time_diff ! seconds

    INTEGER :: i , ii , j , jj , k

#if 0
    !  Here is the easy way to zero out the boundary tendencies for
    !  time-dependent boundaries.

    space_bdy_xs = 0.
    space_bdy_xe = 0.
    space_bdy_ys = 0.
    space_bdy_ye = 0.
    return
#else
    !  There are four lateral boundary locations that are stored.

    !  X start boundary

    IF ( char_stagger .EQ. 'W' ) THEN
       DO j = MAX(jds,jts) , MIN(jde-1,jte)
       DO k = kds , kde
       DO i = MAX(ids,its) , MIN(ids + spec_bdy_width - 1,ite)
          space_bdy_xs(j,k,i) = ( data3dnew(i,k,j) - data3dold(i,k,j) ) / time_diff
       END DO
       END DO
       END DO
    ELSE IF ( char_stagger .EQ. 'M' ) THEN
       DO j = MAX(jds,jts) , MIN(jde-1,jte)
       DO k = kds , kde
       DO i = MAX(ids,its) , MIN(ids + spec_bdy_width - 1,ite)
          space_bdy_xs(j,k,i) = ( data3dnew(i,k,j) - data3dold(i,k,j) ) / time_diff
       END DO
       END DO
       END DO
    ELSE IF ( char_stagger .EQ. 'V' ) THEN
       DO j = MAX(jds,jts) , MIN(jde,jte)
       DO k = kds , kde - 1
       DO i = MAX(ids,its) , MIN(ids + spec_bdy_width - 1,ite)
          space_bdy_xs(j,k,i) = ( data3dnew(i,k,j) - data3dold(i,k,j) ) / time_diff
       END DO
       END DO
       END DO
    ELSE
       DO j = MAX(jds,jts) , MIN(jde-1,jte)
       DO k = kds , kde - 1
       DO i = MAX(ids,its) , MIN(ids + spec_bdy_width - 1,ite)
          space_bdy_xs(j,k,i) = ( data3dnew(i,k,j) - data3dold(i,k,j) ) / time_diff
       END DO
       END DO
       END DO
    END IF

    !  X end boundary

    IF      ( char_stagger .EQ. 'U' ) THEN
       DO j = MAX(jds,jts) , MIN(jde-1,jte)
       DO k = kds , kde - 1
       DO i = MIN(ide,ite) , MAX(ide - spec_bdy_width + 1,its) , -1
          ii = ide - i + 1
          space_bdy_xe(j,k,ii) = ( data3dnew(i,k,j) - data3dold(i,k,j) ) / time_diff
       END DO
       END DO
       END DO
    ELSE IF ( char_stagger .EQ. 'V' ) THEN
       DO j = MAX(jds,jts) , MIN(jde,jte)
       DO k = kds , kde - 1
       DO i = MIN(ide - 1,ite) , MAX(ide - spec_bdy_width,its) , -1
          ii = ide - i
          space_bdy_xe(j,k,ii) = ( data3dnew(i,k,j) - data3dold(i,k,j) ) / time_diff
       END DO
       END DO
       END DO
    ELSE IF ( char_stagger .EQ. 'W' ) THEN
       DO j = MAX(jds,jts) , MIN(jde-1,jte)
       DO k = kds , kde
       DO i = MIN(ide - 1,ite) , MAX(ide - spec_bdy_width,its) , -1
          ii = ide - i
          space_bdy_xe(j,k,ii) = ( data3dnew(i,k,j) - data3dold(i,k,j) ) / time_diff
       END DO
       END DO
       END DO
    ELSE IF ( char_stagger .EQ. 'M' ) THEN
       DO j = MAX(jds,jts) , MIN(jde-1,jte)
       DO k = kds , kde
       DO i = MIN(ide - 1,ite) , MAX(ide - spec_bdy_width,its) , -1
          ii = ide - i
          space_bdy_xe(j,k,ii) = ( data3dnew(i,k,j) - data3dold(i,k,j) ) / time_diff
       END DO
       END DO
       END DO
    ELSE
       DO j = MAX(jds,jts) , MIN(jde-1,jte)
       DO k = kds , kde - 1
       DO i = MIN(ide - 1,ite) , MAX(ide - spec_bdy_width,its) , -1
          ii = ide - i
          space_bdy_xe(j,k,ii) = ( data3dnew(i,k,j) - data3dold(i,k,j) ) / time_diff
       END DO
       END DO
       END DO
    END IF

    !  Y start boundary

    IF ( char_stagger .EQ. 'W' ) THEN
       DO j = MAX(jds,jts) , MIN(jds + spec_bdy_width - 1,jte)
       DO k = kds , kde
       DO i = MAX(ids,its) , MIN(ide-1,ite)
          space_bdy_ys(i,k,j) = ( data3dnew(i,k,j) - data3dold(i,k,j) ) / time_diff
       END DO
       END DO
       END DO
    ELSE IF ( char_stagger .EQ. 'M' ) THEN
       DO j = MAX(jds,jts) , MIN(jds + spec_bdy_width - 1,jte)
       DO k = kds , kde
       DO i = MAX(ids,its) , MIN(ide-1,ite)
          space_bdy_ys(i,k,j) = ( data3dnew(i,k,j) - data3dold(i,k,j) ) / time_diff
       END DO
       END DO
       END DO
    ELSE IF ( char_stagger .EQ. 'U' ) THEN
       DO j = MAX(jds,jts) , MIN(jds + spec_bdy_width - 1,jte)
       DO k = kds , kde - 1
       DO i = MAX(ids,its) , MIN(ide,ite)
          space_bdy_ys(i,k,j) = ( data3dnew(i,k,j) - data3dold(i,k,j) ) / time_diff
       END DO
       END DO
       END DO
    ELSE
       DO j = MAX(jds,jts) , MIN(jds + spec_bdy_width - 1,jte)
       DO k = kds , kde - 1
       DO i = MAX(ids,its) , MIN(ide-1,ite)
          space_bdy_ys(i,k,j) = ( data3dnew(i,k,j) - data3dold(i,k,j) ) / time_diff
       END DO
       END DO
       END DO
    END IF

    !  Y end boundary

    IF      ( char_stagger .EQ. 'V' ) THEN
       DO j = MIN(jde,jte) , MAX(jde - spec_bdy_width + 1,jts) , -1
       DO k = kds , kde - 1
       DO i = MAX(ids,its) , MIN(ide-1,ite)
          jj = jde - j + 1
          space_bdy_ye(i,k,jj) = ( data3dnew(i,k,j) - data3dold(i,k,j) ) / time_diff
       END DO
       END DO
       END DO
    ELSE IF ( char_stagger .EQ. 'U' ) THEN
       DO j = MIN(jde-1,jte) , MAX(jde - spec_bdy_width,jts) , -1
       DO k = kds , kde - 1
       DO i = MAX(ids,its) , MIN(ide,ite)
          jj = jde - j
          space_bdy_ye(i,k,jj) = ( data3dnew(i,k,j) - data3dold(i,k,j) ) / time_diff
       END DO
       END DO
       END DO
    ELSE IF ( char_stagger .EQ. 'W' ) THEN
       DO j = MIN(jde-1,jte) , MAX(jde - spec_bdy_width,jts) , -1
       DO k = kds , kde
       DO i = MAX(ids,its) , MIN(ide-1,ite)
          jj = jde - j
          space_bdy_ye(i,k,jj) = ( data3dnew(i,k,j) - data3dold(i,k,j) ) / time_diff
       END DO
       END DO
       END DO
    ELSE IF ( char_stagger .EQ. 'M' ) THEN
       DO j = MIN(jde-1,jte) , MAX(jde - spec_bdy_width,jts) , -1
       DO k = kds , kde
       DO i = MAX(ids,its) , MIN(ide-1,ite)
          jj = jde - j
          space_bdy_ye(i,k,jj) = ( data3dnew(i,k,j) - data3dold(i,k,j) ) / time_diff
       END DO
       END DO
       END DO
    ELSE
       DO j = MIN(jde-1,jte) , MAX(jde - spec_bdy_width,jts) , -1
       DO k = kds , kde - 1
       DO i = MAX(ids,its) , MIN(ide-1,ite)
          jj = jde - j
          space_bdy_ye(i,k,jj) = ( data3dnew(i,k,j) - data3dold(i,k,j) ) / time_diff
       END DO
       END DO
       END DO
    END IF
#endif
    
 END SUBROUTINE stuff_bdytend_new

!--- old versions for use with modules that use the old bdy data structures ---

 SUBROUTINE stuff_bdy_old ( data3d , space_bdy , char_stagger , &
                             ijds , ijde , spec_bdy_width , &
                             ids, ide, jds, jde, kds, kde , &
                             ims, ime, jms, jme, kms, kme , &
                             its, ite, jts, jte, kts, kte )

 !  This routine puts the data in the 3d arrays into the proper locations
 !  for the lateral boundary arrays.

    USE module_state_description
    
    IMPLICIT NONE

    INTEGER , INTENT(IN) :: ids, ide, jds, jde, kds, kde
    INTEGER , INTENT(IN) :: ims, ime, jms, jme, kms, kme
    INTEGER , INTENT(IN) :: its, ite, jts, jte, kts, kte
    INTEGER , INTENT(IN) :: ijds , ijde , spec_bdy_width
    REAL , DIMENSION(ims:ime,kms:kme,jms:jme) , INTENT(IN) :: data3d
    REAL , DIMENSION(ijds:ijde,kds:kde,spec_bdy_width,4) , INTENT(OUT) :: space_bdy
    CHARACTER (LEN=1) , INTENT(IN) :: char_stagger

    INTEGER :: i , ii , j , jj , k

    !  There are four lateral boundary locations that are stored.

    !  X start boundary

    IF ( char_stagger .EQ. 'W' ) THEN
       DO j = MAX(jds,jts) , MIN(jde-1,jte)
       DO k = kds , kde
       DO i = MAX(ids,its) , MIN(ids + spec_bdy_width - 1,ite)
          space_bdy(j,k,i,P_XSB) = data3d(i,k,j)
       END DO
       END DO
       END DO
    ELSE IF ( char_stagger .EQ. 'M' ) THEN
       DO j = MAX(jds,jts) , MIN(jde-1,jte)
       DO k = kds , kde
       DO i = MAX(ids,its) , MIN(ids + spec_bdy_width - 1,ite)
          space_bdy(j,k,i,P_XSB) = data3d(i,k,j)
       END DO
       END DO
       END DO
    ELSE IF ( char_stagger .EQ. 'V' ) THEN
       DO j = MAX(jds,jts) , MIN(jde,jte)
       DO k = kds , kde - 1
       DO i = MAX(ids,its) , MIN(ids + spec_bdy_width - 1,ite)
          space_bdy(j,k,i,P_XSB) = data3d(i,k,j)
       END DO
       END DO
       END DO
    ELSE
       DO j = MAX(jds,jts) , MIN(jde-1,jte)
       DO k = kds , kde - 1
       DO i = MAX(ids,its) , MIN(ids + spec_bdy_width - 1,ite)
          space_bdy(j,k,i,P_XSB) = data3d(i,k,j)
       END DO
       END DO
       END DO
    END IF

    !  X end boundary

    IF      ( char_stagger .EQ. 'U' ) THEN
       DO j = MAX(jds,jts) , MIN(jde-1,jte)
       DO k = kds , kde - 1
       DO i = MIN(ide,ite) , MAX(ide - spec_bdy_width + 1,its) , -1
          ii = ide - i + 1
          space_bdy(j,k,ii,P_XEB) = data3d(i,k,j)
       END DO
       END DO
       END DO
    ELSE IF ( char_stagger .EQ. 'V' ) THEN
       DO j = MAX(jds,jts) , MIN(jde,jte)
       DO k = kds , kde - 1
       DO i = MIN(ide - 1,ite) , MAX(ide - spec_bdy_width,its) , -1
          ii = ide - i
          space_bdy(j,k,ii,P_XEB) = data3d(i,k,j)
       END DO
       END DO
       END DO
    ELSE IF ( char_stagger .EQ. 'W' ) THEN
       DO j = MAX(jds,jts) , MIN(jde-1,jte)
       DO k = kds , kde
       DO i = MIN(ide - 1,ite) , MAX(ide - spec_bdy_width,its) , -1
          ii = ide - i
          space_bdy(j,k,ii,P_XEB) = data3d(i,k,j)
       END DO
       END DO
       END DO
    ELSE IF ( char_stagger .EQ. 'M' ) THEN
       DO j = MAX(jds,jts) , MIN(jde-1,jte)
       DO k = kds , kde
       DO i = MIN(ide - 1,ite) , MAX(ide - spec_bdy_width,its) , -1
          ii = ide - i
          space_bdy(j,k,ii,P_XEB) = data3d(i,k,j)
       END DO
       END DO
       END DO
    ELSE
       DO j = MAX(jds,jts) , MIN(jde-1,jte)
       DO k = kds , kde - 1
       DO i = MIN(ide - 1,ite) , MAX(ide - spec_bdy_width,its) , -1
          ii = ide - i
          space_bdy(j,k,ii,P_XEB) = data3d(i,k,j)
       END DO
       END DO
       END DO
    END IF

    !  Y start boundary

    IF ( char_stagger .EQ. 'W' ) THEN
       DO j = MAX(jds,jts) , MIN(jds + spec_bdy_width - 1,jte)
       DO k = kds , kde
       DO i = MAX(ids,its) , MIN(ide-1,ite)
          space_bdy(i,k,j,P_YSB) = data3d(i,k,j)
       END DO
       END DO
       END DO
    ELSE IF ( char_stagger .EQ. 'M' ) THEN
       DO j = MAX(jds,jts) , MIN(jds + spec_bdy_width - 1,jte)
       DO k = kds , kde
       DO i = MAX(ids,its) , MIN(ide-1,ite)
          space_bdy(i,k,j,P_YSB) = data3d(i,k,j)
       END DO
       END DO
       END DO
    ELSE IF ( char_stagger .EQ. 'U' ) THEN
       DO j = MAX(jds,jts) , MIN(jds + spec_bdy_width - 1,jte)
       DO k = kds , kde - 1
       DO i = MAX(ids,its) , MIN(ide,ite)
          space_bdy(i,k,j,P_YSB) = data3d(i,k,j)
       END DO
       END DO
       END DO
    ELSE
       DO j = MAX(jds,jts) , MIN(jds + spec_bdy_width - 1,jte)
       DO k = kds , kde - 1
       DO i = MAX(ids,its) , MIN(ide-1,ite)
          space_bdy(i,k,j,P_YSB) = data3d(i,k,j)
       END DO
       END DO
       END DO
    END IF

    !  Y end boundary

    IF      ( char_stagger .EQ. 'V' ) THEN
       DO j = MIN(jde,jte) , MAX(jde - spec_bdy_width + 1,jts) , -1
       DO k = kds , kde - 1
       DO i = MAX(ids,its) , MIN(ide-1,ite)
          jj = jde - j + 1
          space_bdy(i,k,jj,P_YEB) = data3d(i,k,j)
       END DO
       END DO
       END DO
    ELSE IF ( char_stagger .EQ. 'U' ) THEN
       DO j = MIN(jde-1,jte) , MAX(jde - spec_bdy_width,jts) , -1
       DO k = kds , kde - 1
       DO i = MAX(ids,its) , MIN(ide,ite)
          jj = jde - j
          space_bdy(i,k,jj,P_YEB) = data3d(i,k,j)
       END DO
       END DO
       END DO
    ELSE IF ( char_stagger .EQ. 'W' ) THEN
       DO j = MIN(jde-1,jte) , MAX(jde - spec_bdy_width,jts) , -1
       DO k = kds , kde
       DO i = MAX(ids,its) , MIN(ide-1,ite)
          jj = jde - j
          space_bdy(i,k,jj,P_YEB) = data3d(i,k,j)
       END DO
       END DO
       END DO
    ELSE IF ( char_stagger .EQ. 'M' ) THEN
       DO j = MIN(jde-1,jte) , MAX(jde - spec_bdy_width,jts) , -1
       DO k = kds , kde
       DO i = MAX(ids,its) , MIN(ide-1,ite)
          jj = jde - j
          space_bdy(i,k,jj,P_YEB) = data3d(i,k,j)
       END DO
       END DO
       END DO
    ELSE
       DO j = MIN(jde-1,jte) , MAX(jde - spec_bdy_width,jts) , -1
       DO k = kds , kde - 1
       DO i = MAX(ids,its) , MIN(ide-1,ite)
          jj = jde - j
          space_bdy(i,k,jj,P_YEB) = data3d(i,k,j)
       END DO
       END DO
       END DO
    END IF
    
 END SUBROUTINE stuff_bdy_old

 SUBROUTINE stuff_bdytend_old ( data3dnew , data3dold , time_diff , space_bdy , char_stagger , &
                             ijds , ijde , spec_bdy_width , &
                             ids, ide, jds, jde, kds, kde , &
                             ims, ime, jms, jme, kms, kme , &
                             its, ite, jts, jte, kts, kte )

 !  This routine puts the tendency data into the proper locations
 !  for the lateral boundary arrays.

    USE module_state_description
    
    IMPLICIT NONE

    INTEGER , INTENT(IN) :: ids, ide, jds, jde, kds, kde
    INTEGER , INTENT(IN) :: ims, ime, jms, jme, kms, kme
    INTEGER , INTENT(IN) :: its, ite, jts, jte, kts, kte
    INTEGER , INTENT(IN) :: ijds , ijde , spec_bdy_width
    REAL , DIMENSION(ims:ime,kms:kme,jms:jme) , INTENT(IN) :: data3dnew , data3dold
!    REAL , DIMENSION(:,:,:,:) , INTENT(OUT) :: space_bdy
    REAL , DIMENSION(ijds:ijde,kds:kde,spec_bdy_width,4) , INTENT(OUT) :: space_bdy
    CHARACTER (LEN=1) , INTENT(IN) :: char_stagger
    REAL , INTENT(IN) :: time_diff ! seconds

    INTEGER :: i , ii , j , jj , k

    !  There are four lateral boundary locations that are stored.

    !  X start boundary

    IF ( char_stagger .EQ. 'W' ) THEN
       DO j = MAX(jds,jts) , MIN(jde-1,jte)
       DO k = kds , kde
       DO i = MAX(ids,its) , MIN(ids + spec_bdy_width - 1,ite)
          space_bdy(j,k,i,P_XSB) = ( data3dnew(i,k,j) - data3dold(i,k,j) ) / time_diff
!         space_bdy(j,k,i,P_XSB) = 0. ! zeroout
       END DO
       END DO
       END DO
    ELSE IF ( char_stagger .EQ. 'M' ) THEN
       DO j = MAX(jds,jts) , MIN(jde-1,jte)
       DO k = kds , kde
       DO i = MAX(ids,its) , MIN(ids + spec_bdy_width - 1,ite)
          space_bdy(j,k,i,P_XSB) = ( data3dnew(i,k,j) - data3dold(i,k,j) ) / time_diff
!         space_bdy(j,k,i,P_XSB) = 0. ! zeroout
       END DO
       END DO
       END DO
    ELSE IF ( char_stagger .EQ. 'V' ) THEN
       DO j = MAX(jds,jts) , MIN(jde,jte)
       DO k = kds , kde - 1
       DO i = MAX(ids,its) , MIN(ids + spec_bdy_width - 1,ite)
          space_bdy(j,k,i,P_XSB) = ( data3dnew(i,k,j) - data3dold(i,k,j) ) / time_diff
!         space_bdy(j,k,i,P_XSB) = 0. ! zeroout
       END DO
       END DO
       END DO
    ELSE
       DO j = MAX(jds,jts) , MIN(jde-1,jte)
       DO k = kds , kde - 1
       DO i = MAX(ids,its) , MIN(ids + spec_bdy_width - 1,ite)
          space_bdy(j,k,i,P_XSB) = ( data3dnew(i,k,j) - data3dold(i,k,j) ) / time_diff
!         space_bdy(j,k,i,P_XSB) = 0. ! zeroout
       END DO
       END DO
       END DO
    END IF

    !  X end boundary

    IF      ( char_stagger .EQ. 'U' ) THEN
       DO j = MAX(jds,jts) , MIN(jde-1,jte)
       DO k = kds , kde - 1
       DO i = MIN(ide,ite) , MAX(ide - spec_bdy_width + 1,its) , -1
          ii = ide - i + 1
          space_bdy(j,k,ii,P_XEB) = ( data3dnew(i,k,j) - data3dold(i,k,j) ) / time_diff
!         space_bdy(j,k,ii,P_XEB) = 0. ! zeroout
       END DO
       END DO
       END DO
    ELSE IF ( char_stagger .EQ. 'V' ) THEN
       DO j = MAX(jds,jts) , MIN(jde,jte)
       DO k = kds , kde - 1
       DO i = MIN(ide - 1,ite) , MAX(ide - spec_bdy_width,its) , -1
          ii = ide - i
          space_bdy(j,k,ii,P_XEB) = ( data3dnew(i,k,j) - data3dold(i,k,j) ) / time_diff
!         space_bdy(j,k,ii,P_XEB) = 0. ! zeroout
       END DO
       END DO
       END DO
    ELSE IF ( char_stagger .EQ. 'W' ) THEN
       DO j = MAX(jds,jts) , MIN(jde-1,jte)
       DO k = kds , kde
       DO i = MIN(ide - 1,ite) , MAX(ide - spec_bdy_width,its) , -1
          ii = ide - i
          space_bdy(j,k,ii,P_XEB) = ( data3dnew(i,k,j) - data3dold(i,k,j) ) / time_diff
!         space_bdy(j,k,ii,P_XEB) = 0. ! zeroout
       END DO
       END DO
       END DO
    ELSE IF ( char_stagger .EQ. 'M' ) THEN
       DO j = MAX(jds,jts) , MIN(jde-1,jte)
       DO k = kds , kde
       DO i = MIN(ide - 1,ite) , MAX(ide - spec_bdy_width,its) , -1
          ii = ide - i
          space_bdy(j,k,ii,P_XEB) = ( data3dnew(i,k,j) - data3dold(i,k,j) ) / time_diff
!         space_bdy(j,k,ii,P_XEB) = 0. ! zeroout
       END DO
       END DO
       END DO
    ELSE
       DO j = MAX(jds,jts) , MIN(jde-1,jte)
       DO k = kds , kde - 1
       DO i = MIN(ide - 1,ite) , MAX(ide - spec_bdy_width,its) , -1
          ii = ide - i
          space_bdy(j,k,ii,P_XEB) = ( data3dnew(i,k,j) - data3dold(i,k,j) ) / time_diff
!         space_bdy(j,k,ii,P_XEB) = 0. ! zeroout
       END DO
       END DO
       END DO
    END IF

    !  Y start boundary

    IF ( char_stagger .EQ. 'W' ) THEN
       DO j = MAX(jds,jts) , MIN(jds + spec_bdy_width - 1,jte)
       DO k = kds , kde
       DO i = MAX(ids,its) , MIN(ide-1,ite)
          space_bdy(i,k,j,P_YSB) = ( data3dnew(i,k,j) - data3dold(i,k,j) ) / time_diff
!         space_bdy(i,k,j,P_YSB) = 0. ! zeroout
       END DO
       END DO
       END DO
    ELSE IF ( char_stagger .EQ. 'M' ) THEN
       DO j = MAX(jds,jts) , MIN(jds + spec_bdy_width - 1,jte)
       DO k = kds , kde
       DO i = MAX(ids,its) , MIN(ide-1,ite)
          space_bdy(i,k,j,P_YSB) = ( data3dnew(i,k,j) - data3dold(i,k,j) ) / time_diff
!         space_bdy(i,k,j,P_YSB) = 0. ! zeroout
       END DO
       END DO
       END DO
    ELSE IF ( char_stagger .EQ. 'U' ) THEN
       DO j = MAX(jds,jts) , MIN(jds + spec_bdy_width - 1,jte)
       DO k = kds , kde - 1
       DO i = MAX(ids,its) , MIN(ide,ite)
          space_bdy(i,k,j,P_YSB) = ( data3dnew(i,k,j) - data3dold(i,k,j) ) / time_diff
!         space_bdy(i,k,j,P_YSB) = 0. ! zeroout
       END DO
       END DO
       END DO
    ELSE
       DO j = MAX(jds,jts) , MIN(jds + spec_bdy_width - 1,jte)
       DO k = kds , kde - 1
       DO i = MAX(ids,its) , MIN(ide-1,ite)
          space_bdy(i,k,j,P_YSB) = ( data3dnew(i,k,j) - data3dold(i,k,j) ) / time_diff
!         space_bdy(i,k,j,P_YSB) = 0. ! zeroout
       END DO
       END DO
       END DO
    END IF

    !  Y end boundary

    IF      ( char_stagger .EQ. 'V' ) THEN
       DO j = MIN(jde,jte) , MAX(jde - spec_bdy_width + 1,jts) , -1
       DO k = kds , kde - 1
       DO i = MAX(ids,its) , MIN(ide-1,ite)
          jj = jde - j + 1
          space_bdy(i,k,jj,P_YEB) = ( data3dnew(i,k,j) - data3dold(i,k,j) ) / time_diff
!         space_bdy(i,k,jj,P_YEB) = 0. ! zeroout
       END DO
       END DO
       END DO
    ELSE IF ( char_stagger .EQ. 'U' ) THEN
       DO j = MIN(jde-1,jte) , MAX(jde - spec_bdy_width,jts) , -1
       DO k = kds , kde - 1
       DO i = MAX(ids,its) , MIN(ide,ite)
          jj = jde - j
          space_bdy(i,k,jj,P_YEB) = ( data3dnew(i,k,j) - data3dold(i,k,j) ) / time_diff
!         space_bdy(i,k,jj,P_YEB) = 0. ! zeroout
       END DO
       END DO
       END DO
    ELSE IF ( char_stagger .EQ. 'W' ) THEN
       DO j = MIN(jde-1,jte) , MAX(jde - spec_bdy_width,jts) , -1
       DO k = kds , kde
       DO i = MAX(ids,its) , MIN(ide-1,ite)
          jj = jde - j
          space_bdy(i,k,jj,P_YEB) = ( data3dnew(i,k,j) - data3dold(i,k,j) ) / time_diff
!         space_bdy(i,k,jj,P_YEB) = 0. ! zeroout
       END DO
       END DO
       END DO
    ELSE IF ( char_stagger .EQ. 'M' ) THEN
       DO j = MIN(jde-1,jte) , MAX(jde - spec_bdy_width,jts) , -1
       DO k = kds , kde
       DO i = MAX(ids,its) , MIN(ide-1,ite)
          jj = jde - j
          space_bdy(i,k,jj,P_YEB) = ( data3dnew(i,k,j) - data3dold(i,k,j) ) / time_diff
!         space_bdy(i,k,jj,P_YEB) = 0. ! zeroout
       END DO
       END DO
       END DO
    ELSE
       DO j = MIN(jde-1,jte) , MAX(jde - spec_bdy_width,jts) , -1
       DO k = kds , kde - 1
       DO i = MAX(ids,its) , MIN(ide-1,ite)
          jj = jde - j
          space_bdy(i,k,jj,P_YEB) = ( data3dnew(i,k,j) - data3dold(i,k,j) ) / time_diff
!         space_bdy(i,k,jj,P_YEB) = 0. ! zeroout
       END DO
       END DO
       END DO
    END IF
    
 END SUBROUTINE stuff_bdytend_old

 SUBROUTINE stuff_bdy_ijk ( data3d , space_bdy_xs, space_bdy_xe, &
                             space_bdy_ys, space_bdy_ye, &
                             char_stagger , spec_bdy_width, &
                             ids, ide, jds, jde, kds, kde , &
                             ims, ime, jms, jme, kms, kme , &
                             its, ite, jts, jte, kts, kte )

 !  This routine puts the data in the 3d arrays into the proper locations
 !  for the lateral boundary arrays.

    USE module_state_description
    
    IMPLICIT NONE

    INTEGER , INTENT(IN) :: ids, ide, jds, jde, kds, kde
    INTEGER , INTENT(IN) :: ims, ime, jms, jme, kms, kme
    INTEGER , INTENT(IN) :: its, ite, jts, jte, kts, kte
    INTEGER , INTENT(IN) :: spec_bdy_width
    REAL , DIMENSION(ims:ime,jms:jme,kms:kme) , INTENT(IN) :: data3d
!    REAL , DIMENSION(:,:,:,:) , INTENT(OUT) :: space_bdy
!    REAL , DIMENSION(ijds:ijde,kds:kde,spec_bdy_width,4,1) , INTENT(OUT) :: space_bdy
    REAL , DIMENSION(jms:jme,kds:kde,spec_bdy_width) , INTENT(OUT) :: space_bdy_xs, space_bdy_xe
    REAL , DIMENSION(ims:ime,kds:kde,spec_bdy_width) , INTENT(OUT) :: space_bdy_ys, space_bdy_ye
    CHARACTER (LEN=1) , INTENT(IN) :: char_stagger

    INTEGER :: i , ii , j , jj , k

    !  There are four lateral boundary locations that are stored.

    !  X start boundary

    IF ( char_stagger .EQ. 'W' ) THEN
       DO k = kds , kde
       DO j = MAX(jds,jts) , MIN(jde-1,jte)
       DO i = MAX(ids,its) , MIN(ids + spec_bdy_width - 1,ite)
          space_bdy_xs(j,k,i) = data3d(i,j,k)
       END DO
       END DO
       END DO
    ELSE IF ( char_stagger .EQ. 'M' ) THEN
       DO k = kds , kde
       DO j = MAX(jds,jts) , MIN(jde-1,jte)
       DO i = MAX(ids,its) , MIN(ids + spec_bdy_width - 1,ite)
          space_bdy_xs(j,k,i) = data3d(i,j,k)
       END DO
       END DO
       END DO
    ELSE IF ( char_stagger .EQ. 'V' ) THEN
       DO k = kds , kde - 1
       DO j = MAX(jds,jts) , MIN(jde,jte)
       DO i = MAX(ids,its) , MIN(ids + spec_bdy_width - 1,ite)
          space_bdy_xs(j,k,i) = data3d(i,j,k)
       END DO
       END DO
       END DO
    ELSE
       DO k = kds , kde - 1
       DO j = MAX(jds,jts) , MIN(jde-1,jte)
       DO i = MAX(ids,its) , MIN(ids + spec_bdy_width - 1,ite)
          space_bdy_xs(j,k,i) = data3d(i,j,k)
       END DO
       END DO
       END DO
    END IF

    !  X end boundary

    IF      ( char_stagger .EQ. 'U' ) THEN
       DO k = kds , kde - 1
       DO j = MAX(jds,jts) , MIN(jde-1,jte)
       DO i = MIN(ide,ite) , MAX(ide - spec_bdy_width + 1,its) , -1
          ii = ide - i + 1
          space_bdy_xe(j,k,ii) = data3d(i,j,k)
       END DO
       END DO
       END DO
    ELSE IF ( char_stagger .EQ. 'V' ) THEN
       DO k = kds , kde - 1
       DO j = MAX(jds,jts) , MIN(jde,jte)
       DO i = MIN(ide - 1,ite) , MAX(ide - spec_bdy_width,its) , -1
          ii = ide - i
          space_bdy_xe(j,k,ii) = data3d(i,j,k)
       END DO
       END DO
       END DO
    ELSE IF ( char_stagger .EQ. 'W' ) THEN
       DO k = kds , kde
       DO j = MAX(jds,jts) , MIN(jde-1,jte)
       DO i = MIN(ide - 1,ite) , MAX(ide - spec_bdy_width,its) , -1
          ii = ide - i
          space_bdy_xe(j,k,ii) = data3d(i,j,k)
       END DO
       END DO
       END DO
    ELSE IF ( char_stagger .EQ. 'M' ) THEN
       DO k = kds , kde
       DO j = MAX(jds,jts) , MIN(jde-1,jte)
       DO i = MIN(ide - 1,ite) , MAX(ide - spec_bdy_width,its) , -1
          ii = ide - i
          space_bdy_xe(j,k,ii) = data3d(i,j,k)
       END DO
       END DO
       END DO
    ELSE
       DO k = kds , kde - 1
       DO j = MAX(jds,jts) , MIN(jde-1,jte)
       DO i = MIN(ide - 1,ite) , MAX(ide - spec_bdy_width,its) , -1
          ii = ide - i
          space_bdy_xe(j,k,ii) = data3d(i,j,k)
       END DO
       END DO
       END DO
    END IF

    !  Y start boundary

    IF ( char_stagger .EQ. 'W' ) THEN
       DO k = kds , kde
       DO j = MAX(jds,jts) , MIN(jds + spec_bdy_width - 1,jte)
       DO i = MAX(ids,its) , MIN(ide-1,ite)
          space_bdy_ys(i,k,j) = data3d(i,j,k)
       END DO
       END DO
       END DO
    ELSE IF ( char_stagger .EQ. 'M' ) THEN
       DO k = kds , kde
       DO j = MAX(jds,jts) , MIN(jds + spec_bdy_width - 1,jte)
       DO i = MAX(ids,its) , MIN(ide-1,ite)
          space_bdy_ys(i,k,j) = data3d(i,j,k)
       END DO
       END DO
       END DO
    ELSE IF ( char_stagger .EQ. 'U' ) THEN
       DO k = kds , kde - 1
       DO j = MAX(jds,jts) , MIN(jds + spec_bdy_width - 1,jte)
       DO i = MAX(ids,its) , MIN(ide,ite)
          space_bdy_ys(i,k,j) = data3d(i,j,k)
       END DO
       END DO
       END DO
    ELSE
       DO k = kds , kde - 1
       DO j = MAX(jds,jts) , MIN(jds + spec_bdy_width - 1,jte)
       DO i = MAX(ids,its) , MIN(ide-1,ite)
          space_bdy_ys(i,k,j) = data3d(i,j,k)
       END DO
       END DO
       END DO
    END IF

    !  Y end boundary

    IF      ( char_stagger .EQ. 'V' ) THEN
       DO k = kds , kde - 1
       DO j = MIN(jde,jte) , MAX(jde - spec_bdy_width + 1,jts) , -1
       DO i = MAX(ids,its) , MIN(ide-1,ite)
          jj = jde - j + 1
          space_bdy_ye(i,k,jj) = data3d(i,j,k)
       END DO
       END DO
       END DO
    ELSE IF ( char_stagger .EQ. 'U' ) THEN
       DO k = kds , kde - 1
       DO j = MIN(jde-1,jte) , MAX(jde - spec_bdy_width,jts) , -1
       DO i = MAX(ids,its) , MIN(ide,ite)
          jj = jde - j
          space_bdy_ye(i,k,jj) = data3d(i,j,k)
       END DO
       END DO
       END DO
    ELSE IF ( char_stagger .EQ. 'W' ) THEN
       DO k = kds , kde
       DO j = MIN(jde-1,jte) , MAX(jde - spec_bdy_width,jts) , -1
       DO i = MAX(ids,its) , MIN(ide-1,ite)
          jj = jde - j
          space_bdy_ye(i,k,jj) = data3d(i,j,k)
       END DO
       END DO
       END DO
    ELSE IF ( char_stagger .EQ. 'M' ) THEN
       DO k = kds , kde
       DO j = MIN(jde-1,jte) , MAX(jde - spec_bdy_width,jts) , -1
       DO i = MAX(ids,its) , MIN(ide-1,ite)
          jj = jde - j
          space_bdy_ye(i,k,jj) = data3d(i,j,k)
       END DO
       END DO
       END DO
    ELSE
       DO k = kds , kde - 1
       DO j = MIN(jde-1,jte) , MAX(jde - spec_bdy_width,jts) , -1
       DO i = MAX(ids,its) , MIN(ide-1,ite)
          jj = jde - j
          space_bdy_ye(i,k,jj) = data3d(i,j,k)
!        if (K .eq. 54 .and. I .eq. 369) then
! write(0,*) 'N bound i,k,jj,P_YEB,data3d,space_bdy: ', i,k,jj,P_YEB,data3d(I,j,k),space_bdy(i,k,jj,P_YEB,1)
! endif

       END DO
       END DO
       END DO
    END IF
    
 END SUBROUTINE stuff_bdy_ijk

 SUBROUTINE stuff_bdytend_ijk ( data3dnew , data3dold , time_diff , &
                             space_bdy_xs, space_bdy_xe, space_bdy_ys, space_bdy_ye, &
                             char_stagger , &
                             spec_bdy_width , &
                             ids, ide, jds, jde, kds, kde , &
                             ims, ime, jms, jme, kms, kme , &
                             its, ite, jts, jte, kts, kte )

 !  This routine puts the tendency data into the proper locations
 !  for the lateral boundary arrays.

    USE module_state_description
    
    IMPLICIT NONE

    INTEGER , INTENT(IN) :: ids, ide, jds, jde, kds, kde
    INTEGER , INTENT(IN) :: ims, ime, jms, jme, kms, kme
    INTEGER , INTENT(IN) :: its, ite, jts, jte, kts, kte
    INTEGER , INTENT(IN) :: spec_bdy_width
!    REAL , DIMENSION(ims:ime,kms:kme,jms:jme) , INTENT(IN) :: data3dnew , data3dold
    REAL , DIMENSION(ims:ime,jms:jme,kms:kme) , INTENT(IN) :: data3dnew , data3dold
    REAL , DIMENSION(jms:jme,kds:kde,spec_bdy_width) , INTENT(OUT) :: space_bdy_xs, space_bdy_xe
    REAL , DIMENSION(ims:ime,kds:kde,spec_bdy_width) , INTENT(OUT) :: space_bdy_ys, space_bdy_ye

    CHARACTER (LEN=1) , INTENT(IN) :: char_stagger
    REAL , INTENT(IN) :: time_diff ! seconds

    INTEGER :: i , ii , j , jj , k

    !  There are four lateral boundary locations that are stored.

    !  X start boundary

    IF ( char_stagger .EQ. 'W' ) THEN
       DO k = kds , kde
       DO j = MAX(jds,jts) , MIN(jde-1,jte)
       DO i = MAX(ids,its) , MIN(ids + spec_bdy_width - 1,ite)
          space_bdy_xs(j,k,i) = ( data3dnew(i,j,k) - data3dold(i,j,k) ) / time_diff
       END DO
       END DO
       END DO
    ELSE IF ( char_stagger .EQ. 'M' ) THEN
       DO k = kds , kde
       DO j = MAX(jds,jts) , MIN(jde-1,jte)
       DO i = MAX(ids,its) , MIN(ids + spec_bdy_width - 1,ite)
          space_bdy_xs(j,k,i) = ( data3dnew(i,j,k) - data3dold(i,j,k) ) / time_diff
       END DO
       END DO
       END DO
    ELSE IF ( char_stagger .EQ. 'V' ) THEN
       DO k = kds , kde - 1
       DO j = MAX(jds,jts) , MIN(jde,jte)
       DO i = MAX(ids,its) , MIN(ids + spec_bdy_width - 1,ite)
          space_bdy_xs(j,k,i) = ( data3dnew(i,j,k) - data3dold(i,j,k) ) / time_diff
       END DO
       END DO
       END DO
    ELSE
       DO k = kds , kde - 1
       DO j = MAX(jds,jts) , MIN(jde-1,jte)
       DO i = MAX(ids,its) , MIN(ids + spec_bdy_width - 1,ite)
          space_bdy_xs(j,k,i) = ( data3dnew(i,j,k) - data3dold(i,j,k) ) / time_diff
       END DO
       END DO
       END DO
    END IF

    !  X end boundary

    IF      ( char_stagger .EQ. 'U' ) THEN
       DO k = kds , kde - 1
       DO j = MAX(jds,jts) , MIN(jde-1,jte)
       DO i = MIN(ide,ite) , MAX(ide - spec_bdy_width + 1,its) , -1
          ii = ide - i + 1
          space_bdy_xe(j,k,ii) = ( data3dnew(i,j,k) - data3dold(i,j,k) ) / time_diff
       END DO
       END DO
       END DO
    ELSE IF ( char_stagger .EQ. 'V' ) THEN
       DO k = kds , kde - 1
       DO j = MAX(jds,jts) , MIN(jde,jte)
       DO i = MIN(ide - 1,ite) , MAX(ide - spec_bdy_width,its) , -1
          ii = ide - i
          space_bdy_xe(j,k,ii) = ( data3dnew(i,j,k) - data3dold(i,j,k) ) / time_diff
       END DO
       END DO
       END DO
    ELSE IF ( char_stagger .EQ. 'W' ) THEN
       DO k = kds , kde
       DO j = MAX(jds,jts) , MIN(jde-1,jte)
       DO i = MIN(ide - 1,ite) , MAX(ide - spec_bdy_width,its) , -1
          ii = ide - i
          space_bdy_xe(j,k,ii) = ( data3dnew(i,j,k) - data3dold(i,j,k) ) / time_diff
       END DO
       END DO
       END DO
    ELSE IF ( char_stagger .EQ. 'M' ) THEN
       DO k = kds , kde
       DO j = MAX(jds,jts) , MIN(jde-1,jte)
       DO i = MIN(ide - 1,ite) , MAX(ide - spec_bdy_width,its) , -1
          ii = ide - i
          space_bdy_xe(j,k,ii) = ( data3dnew(i,j,k) - data3dold(i,j,k) ) / time_diff
       END DO
       END DO
       END DO
    ELSE
       DO k = kds , kde - 1
       DO j = MAX(jds,jts) , MIN(jde-1,jte)
       DO i = MIN(ide - 1,ite) , MAX(ide - spec_bdy_width,its) , -1
          ii = ide - i
          space_bdy_xe(j,k,ii) = ( data3dnew(i,j,k) - data3dold(i,j,k) ) / time_diff
       END DO
       END DO
       END DO
    END IF

    !  Y start boundary

    IF ( char_stagger .EQ. 'W' ) THEN
       DO k = kds , kde
       DO j = MAX(jds,jts) , MIN(jds + spec_bdy_width - 1,jte)
       DO i = MAX(ids,its) , MIN(ide-1,ite)
          space_bdy_ys(i,k,j) = ( data3dnew(i,j,k) - data3dold(i,j,k) ) / time_diff
       END DO
       END DO
       END DO
    ELSE IF ( char_stagger .EQ. 'M' ) THEN
       DO k = kds , kde
       DO j = MAX(jds,jts) , MIN(jds + spec_bdy_width - 1,jte)
       DO i = MAX(ids,its) , MIN(ide-1,ite)
          space_bdy_ys(i,k,j) = ( data3dnew(i,j,k) - data3dold(i,j,k) ) / time_diff
       END DO
       END DO
       END DO
    ELSE IF ( char_stagger .EQ. 'U' ) THEN
       DO k = kds , kde - 1
       DO j = MAX(jds,jts) , MIN(jds + spec_bdy_width - 1,jte)
       DO i = MAX(ids,its) , MIN(ide,ite)
          space_bdy_ys(i,k,j) = ( data3dnew(i,j,k) - data3dold(i,j,k) ) / time_diff
       END DO
       END DO
       END DO
    ELSE
       DO k = kds , kde - 1
       DO j = MAX(jds,jts) , MIN(jds + spec_bdy_width - 1,jte)
       DO i = MAX(ids,its) , MIN(ide-1,ite)
          space_bdy_ys(i,k,j) = ( data3dnew(i,j,k) - data3dold(i,j,k) ) / time_diff
       END DO
       END DO
       END DO
    END IF

    !  Y end boundary

    IF      ( char_stagger .EQ. 'V' ) THEN
       DO k = kds , kde - 1
       DO j = MIN(jde,jte) , MAX(jde - spec_bdy_width + 1,jts) , -1
       DO i = MAX(ids,its) , MIN(ide-1,ite)
          jj = jde - j + 1
          space_bdy_ye(i,k,jj) = ( data3dnew(i,j,k) - data3dold(i,j,k) ) / time_diff
       END DO
       END DO
       END DO
    ELSE IF ( char_stagger .EQ. 'U' ) THEN
       DO k = kds , kde - 1
       DO j = MIN(jde-1,jte) , MAX(jde - spec_bdy_width,jts) , -1
       DO i = MAX(ids,its) , MIN(ide,ite)
          jj = jde - j
          space_bdy_ye(i,k,jj) = ( data3dnew(i,j,k) - data3dold(i,j,k) ) / time_diff
       END DO
       END DO
       END DO
    ELSE IF ( char_stagger .EQ. 'W' ) THEN
       DO k = kds , kde
       DO j = MIN(jde-1,jte) , MAX(jde - spec_bdy_width,jts) , -1
       DO i = MAX(ids,its) , MIN(ide-1,ite)
          jj = jde - j
          space_bdy_ye(i,k,jj) = ( data3dnew(i,j,k) - data3dold(i,j,k) ) / time_diff
       END DO
       END DO
       END DO
    ELSE IF ( char_stagger .EQ. 'M' ) THEN
       DO k = kds , kde
       DO j = MIN(jde-1,jte) , MAX(jde - spec_bdy_width,jts) , -1
       DO i = MAX(ids,its) , MIN(ide-1,ite)
          jj = jde - j
          space_bdy_ye(i,k,jj) = ( data3dnew(i,j,k) - data3dold(i,j,k) ) / time_diff
       END DO
       END DO
       END DO
    ELSE
       DO k = kds , kde - 1
       DO j = MIN(jde-1,jte) , MAX(jde - spec_bdy_width,jts) , -1
       DO i = MAX(ids,its) , MIN(ide-1,ite)
          jj = jde - j
          space_bdy_ye(i,k,jj) = ( data3dnew(i,j,k) - data3dold(i,j,k) ) / time_diff
!        if (K .eq. 54 .and. I .eq. 369) then
! write(0,*) 'N bound i,k,jj,data3dnew,data3dold: ', i,k,jj,data3dnew(I,j,k),data3dold(i,j,k)
! endif
       END DO
       END DO
       END DO
    END IF
    
 END SUBROUTINE stuff_bdytend_ijk

#if ( WRFPLUS == 1 )
!------------------------------------------------------------------------

   SUBROUTINE couple_bdy ( field,      &
                           variable_in, config_flags, & 
                           spec_zone,  &
                           mu, msf,    &
                           ids,ide, jds,jde, kds,kde,  & ! domain dims
                           ims,ime, jms,jme, kms,kme,  & ! memory dims
                           ips,ipe, jps,jpe, kps,kpe,  & ! patch  dims
                           its,ite, jts,jte, kts,kte )

!  This subroutine adds the tendencies in the boundary specified region.
!  spec_zone is the width of the outer specified b.c.s that are set here.
!  (JD August 2000)

      IMPLICIT NONE

      INTEGER,      INTENT(IN   )    :: ids,ide, jds,jde, kds,kde
      INTEGER,      INTENT(IN   )    :: ims,ime, jms,jme, kms,kme
      INTEGER,      INTENT(IN   )    :: ips,ipe, jps,jpe, kps,kpe
      INTEGER,      INTENT(IN   )    :: its,ite, jts,jte, kts,kte
      INTEGER,      INTENT(IN   )    :: spec_zone
      CHARACTER,    INTENT(IN   )    :: variable_in
      REAL, DIMENSION( ims:ime , jms:jme ),    INTENT(IN   ) :: mu
      REAL, DIMENSION( ims:ime , jms:jme ),    INTENT(IN   ) :: msf
      REAL, DIMENSION( ims:ime , kms:kme , jms:jme ), INTENT(INOUT) :: field
      TYPE( grid_config_rec_type ) config_flags

      CHARACTER  :: variable
      INTEGER    :: i, j, k, ibs, ibe, jbs, jbe, itf, jtf, ktf
      INTEGER    :: b_dist, b_limit
      LOGICAL    :: periodic_x

      periodic_x = config_flags%periodic_x

      variable = variable_in

      IF (variable == 'U') variable = 'u'
      IF (variable == 'V') variable = 'v'
      IF (variable == 'T') variable = 't'
      IF (variable == 'H') variable = 'h'
      IF (variable == 'W') variable = 'w'

      ibs = ids
      ibe = ide-1
      itf = min(ite,ide-1)
      jbs = jds
      jbe = jde-1
      jtf = min(jte,jde-1)
      ktf = kde-1
      IF (variable == 'u') ibe = ide
      IF (variable == 'u') itf = min(ite,ide)
      IF (variable == 'v') jbe = jde
      IF (variable == 'v') jtf = min(jte,jde)
      IF (variable == 'h') ktf = kte
      IF (variable == 'w') ktf = kte

      IF (jts - jbs .lt. spec_zone) THEN
! Y-start boundary
        DO j = jts, min(jtf,jbs+spec_zone-1)
          b_dist = j - jbs
          b_limit = b_dist
          IF(periodic_x)b_limit = 0
          DO k = kts, ktf
            DO i = max(its,b_limit+ibs), min(itf,ibe-b_limit)
              if (variable == 't' .or. variable == 'h') then 
                 field(i,k,j) = field(i,k,j)*mu(i,j)
              else 
                 field(i,k,j) = field(i,k,j)*mu(i,j)/msf(i,j)
              end if
            ENDDO
          ENDDO
        ENDDO
      ENDIF 
      IF (jbe - jtf .lt. spec_zone) THEN 
! Y-end boundary 
        DO j = max(jts,jbe-spec_zone+1), jtf 
          b_dist = jbe - j 
          b_limit = b_dist
          IF(periodic_x)b_limit = 0
          DO k = kts, ktf 
            DO i = max(its,b_limit+ibs), min(itf,ibe-b_limit)
              if (variable == 't' .or. variable == 'h') then 
                 field(i,k,j) = field(i,k,j)*mu(i,j)
              else 
                 field(i,k,j) = field(i,k,j)*mu(i,j)/msf(i,j)
              end if
            ENDDO
          ENDDO
        ENDDO
      ENDIF 

    IF(.NOT.periodic_x)THEN
      IF (its - ibs .lt. spec_zone) THEN
! X-start boundary
        DO i = its, min(itf,ibs+spec_zone-1)
          b_dist = i - ibs
          DO k = kts, ktf
            DO j = max(jts,b_dist+jbs+1), min(jtf,jbe-b_dist-1)
              if (variable == 't' .or. variable == 'h') then 
                 field(i,k,j) = field(i,k,j)*mu(i,j)
              else 
                 field(i,k,j) = field(i,k,j)*mu(i,j)/msf(i,j)
              end if
            ENDDO
          ENDDO
        ENDDO
      ENDIF 

      IF (ibe - itf .lt. spec_zone) THEN
! X-end boundary
        DO i = max(its,ibe-spec_zone+1), itf
          b_dist = ibe - i
          DO k = kts, ktf
            DO j = max(jts,b_dist+jbs+1), min(jtf,jbe-b_dist-1)
              if (variable == 't' .or. variable == 'h') then 
                 field(i,k,j) = field(i,k,j)*mu(i,j)
              else 
                 field(i,k,j) = field(i,k,j)*mu(i,j)/msf(i,j)
              end if
            ENDDO
          ENDDO
        ENDDO
      ENDIF 
    ENDIF

   END SUBROUTINE couple_bdy

!------------------------------------------------------------------------

   SUBROUTINE uncouple_bdy ( field,      &
                             variable_in, config_flags, & 
                             spec_zone,  &
                             mu, msf,    &
                             ids,ide, jds,jde, kds,kde,  & ! domain dims
                             ims,ime, jms,jme, kms,kme,  & ! memory dims
                             ips,ipe, jps,jpe, kps,kpe,  & ! patch  dims
                             its,ite, jts,jte, kts,kte )

!  This subroutine adds the tendencies in the boundary specified region.
!  spec_zone is the width of the outer specified b.c.s that are set here.
!  (JD August 2000)

      IMPLICIT NONE

      INTEGER,      INTENT(IN   )    :: ids,ide, jds,jde, kds,kde
      INTEGER,      INTENT(IN   )    :: ims,ime, jms,jme, kms,kme
      INTEGER,      INTENT(IN   )    :: ips,ipe, jps,jpe, kps,kpe
      INTEGER,      INTENT(IN   )    :: its,ite, jts,jte, kts,kte
      INTEGER,      INTENT(IN   )    :: spec_zone
      CHARACTER,    INTENT(IN   )    :: variable_in
      REAL, DIMENSION( ims:ime , jms:jme ),    INTENT(IN   ) :: mu
      REAL, DIMENSION( ims:ime , jms:jme ),    INTENT(IN   ) :: msf
      REAL, DIMENSION( ims:ime , kms:kme , jms:jme ), INTENT(INOUT) :: field
      TYPE( grid_config_rec_type ) config_flags

      CHARACTER  :: variable
      INTEGER    :: i, j, k, ibs, ibe, jbs, jbe, itf, jtf, ktf
      INTEGER    :: b_dist, b_limit
      LOGICAL    :: periodic_x

      periodic_x = config_flags%periodic_x

      variable = variable_in

      IF (variable == 'U') variable = 'u'
      IF (variable == 'V') variable = 'v'
      IF (variable == 'T') variable = 't'
      IF (variable == 'H') variable = 'h'
      IF (variable == 'W') variable = 'w'

      ibs = ids
      ibe = ide-1
      itf = min(ite,ide-1)
      jbs = jds
      jbe = jde-1
      jtf = min(jte,jde-1)
      ktf = kde-1
      IF (variable == 'u') ibe = ide
      IF (variable == 'u') itf = min(ite,ide)
      IF (variable == 'v') jbe = jde
      IF (variable == 'v') jtf = min(jte,jde)
      IF (variable == 'h') ktf = kte
      IF (variable == 'w') ktf = kte

      IF (jts - jbs .lt. spec_zone) THEN
! Y-start boundary
        DO j = jts, min(jtf,jbs+spec_zone-1)
          b_dist = j - jbs
          b_limit = b_dist
          IF(periodic_x)b_limit = 0
          DO k = kts, ktf
            DO i = max(its,b_limit+ibs), min(itf,ibe-b_limit)
              if (variable == 't' .or. variable == 'h') then 
                 field(i,k,j) = field(i,k,j)/mu(i,j)
              else 
                 field(i,k,j) = field(i,k,j)/mu(i,j)*msf(i,j)
              end if
            ENDDO
          ENDDO
        ENDDO
      ENDIF 
      IF (jbe - jtf .lt. spec_zone) THEN 
! Y-end boundary 
        DO j = max(jts,jbe-spec_zone+1), jtf 
          b_dist = jbe - j 
          b_limit = b_dist
          IF(periodic_x)b_limit = 0
          DO k = kts, ktf 
            DO i = max(its,b_limit+ibs), min(itf,ibe-b_limit)
              if (variable == 't' .or. variable == 'h') then 
                 field(i,k,j) = field(i,k,j)/mu(i,j)
              else 
                 field(i,k,j) = field(i,k,j)/mu(i,j)*msf(i,j)
              end if
            ENDDO
          ENDDO
        ENDDO
      ENDIF 

    IF(.NOT.periodic_x)THEN
      IF (its - ibs .lt. spec_zone) THEN
! X-start boundary
        DO i = its, min(itf,ibs+spec_zone-1)
          b_dist = i - ibs
          DO k = kts, ktf
            DO j = max(jts,b_dist+jbs+1), min(jtf,jbe-b_dist-1)
              if (variable == 't' .or. variable == 'h') then 
                 field(i,k,j) = field(i,k,j)/mu(i,j)
              else 
                 field(i,k,j) = field(i,k,j)/mu(i,j)*msf(i,j)
              end if
            ENDDO
          ENDDO
        ENDDO
      ENDIF 

      IF (ibe - itf .lt. spec_zone) THEN
! X-end boundary
        DO i = max(its,ibe-spec_zone+1), itf
          b_dist = ibe - i
          DO k = kts, ktf
            DO j = max(jts,b_dist+jbs+1), min(jtf,jbe-b_dist-1)
              if (variable == 't' .or. variable == 'h') then 
                 field(i,k,j) = field(i,k,j)/mu(i,j)
              else 
                 field(i,k,j) = field(i,k,j)/mu(i,j)*msf(i,j)
              end if
            ENDDO
          ENDDO
        ENDDO
      ENDIF 
    ENDIF

   END SUBROUTINE uncouple_bdy

!---------------------------------------
 SUBROUTINE bdy_fields_halo (data3du, data3dv, data3dt, data3dph, data3dmu, &
                             data3dm, dir, xy, spec_bdy_width,              &
                             u_bxs,  u_bxe,  u_bys,  u_bye,                 &
                             v_bxs,  v_bxe,  v_bys,  v_bye,                 &
                             t_bxs,  t_bxe,  t_bys,  t_bye,                 &
                             ph_bxs, ph_bxe, ph_bys, ph_bye,                &
                             mu_bxs, mu_bxe, mu_bys, mu_bye,                &
                             moist_bxs, moist_bxe, moist_bys, moist_bye,    &
                             ids, ide, jds, jde, kds, kde ,                 &
                             ims, ime, jms, jme, kms, kme ,                 &
                             its, ite, jts, jte, kts, kte )

    USE module_state_description
       
    IMPLICIT NONE

    INTEGER , INTENT(IN) :: ids, ide, jds, jde, kds, kde
    INTEGER , INTENT(IN) :: ims, ime, jms, jme, kms, kme
    INTEGER , INTENT(IN) :: its, ite, jts, jte, kts, kte
    INTEGER , INTENT(IN) :: spec_bdy_width
    INTEGER , INTENT(IN) :: dir ! 0----pack ; 1----unpack
    INTEGER , INTENT(IN) :: xy  ! 0----X ; 1----Y
    REAL , DIMENSION(ims:ime,kms:kme,jms:jme) , INTENT(INOUT) :: data3du , data3dv, data3dt, &
                                                                 data3dph, data3dm
    REAL , DIMENSION(ims:ime,jms:jme) , INTENT(INOUT) :: data3dmu
    REAL , DIMENSION(jms:jme,kds:kde,spec_bdy_width) , INTENT(INOUT) :: u_bxs, u_bxe, v_bxs, v_bxe, &
                                                                        t_bxs, t_bxe, ph_bxs, ph_bxe, &
                                                                        moist_bxs, moist_bxe
    REAL , DIMENSION(jms:jme,1:1,spec_bdy_width) , INTENT(INOUT) :: mu_bxs, mu_bxe
    REAL , DIMENSION(ims:ime,kds:kde,spec_bdy_width) , INTENT(INOUT) :: u_bys, u_bye, v_bys, v_bye, &
                                                                        t_bys, t_bye, ph_bys, ph_bye, &
                                                                        moist_bys, moist_bye
    REAL , DIMENSION(ims:ime,1:1,spec_bdy_width) , INTENT(INOUT) :: mu_bys, mu_bye

   CALL bdy_fields_pack ( data3du, u_bxs, u_bxe, u_bys, u_bye,        &
                                    'U' , dir, xy, spec_bdy_width,    &
                                    ids, ide, jds, jde, kds, kde,     &
                                    ims, ime, jms, jme, kms, kme,     &
                                    its, ite, jts, jte, kts, kte      )

   CALL bdy_fields_pack ( data3dv, v_bxs, v_bxe, v_bys, v_bye,        &
                                    'V' , dir, xy, spec_bdy_width,    &
                                    ids, ide, jds, jde, kds, kde,     &
                                    ims, ime, jms, jme, kms, kme,     &
                                    its, ite, jts, jte, kts, kte      )

   CALL bdy_fields_pack ( data3dt , t_bxs, t_bxe, t_bys, t_bye,       &
                                    'T' , dir, xy, spec_bdy_width,    &
                                    ids, ide, jds, jde, kds, kde,     &
                                    ims, ime, jms, jme, kms, kme,     &
                                    its, ite, jts, jte, kts, kte      )
   
   CALL bdy_fields_pack ( data3dph , ph_bxs, ph_bxe, ph_bys, ph_bye,  &
                                    'W' , dir, xy, spec_bdy_width,    &
                                    ids, ide, jds, jde, kds, kde,     &
                                    ims, ime, jms, jme, kms, kme,     &
                                    its, ite, jts, jte, kts, kte      )

   CALL bdy_fields_pack ( data3dmu , mu_bxs, mu_bxe, mu_bys, mu_bye,  &
                                    'M' , dir, xy, spec_bdy_width  ,  &
                                    ids, ide, jds, jde, 1  , 1  ,     &
                                    ims, ime, jms, jme, 1  , 1  ,     &
                                    its, ite, jts, jte, 1  , 1        )

   CALL bdy_fields_pack ( data3dm , moist_bxs, moist_bxe, moist_bys, moist_bye,       &
                                    'T' , dir, xy, spec_bdy_width,    &
                                    ids, ide, jds, jde, kds, kde,     &
                                    ims, ime, jms, jme, kms, kme,     &
                                    its, ite, jts, jte, kts, kte      )


 END SUBROUTINE bdy_fields_halo

 SUBROUTINE bdy_fields_pack ( data3d , space_bdy_xs, space_bdy_xe, space_bdy_ys, space_bdy_ye, &
                             char_stagger , dir , xy ,&
                             spec_bdy_width , &         
                             ids, ide, jds, jde, kds, kde , &
                             ims, ime, jms, jme, kms, kme , &
                             its, ite, jts, jte, kts, kte )
                          
!-------------------------------------------------------------------------
!  Calculate the first guess at the end of the time window
!  Author: Xin Zhang, 10/7/2010
!-------------------------------------------------------------------------
      
    IMPLICIT NONE
      
    INTEGER , INTENT(IN) :: ids, ide, jds, jde, kds, kde
    INTEGER , INTENT(IN) :: ims, ime, jms, jme, kms, kme
    INTEGER , INTENT(IN) :: its, ite, jts, jte, kts, kte
    INTEGER , INTENT(IN) :: spec_bdy_width
    REAL , DIMENSION(ims:ime,kms:kme,jms:jme) , INTENT(INOUT) :: data3d
    REAL , DIMENSION(jms:jme,kds:kde,spec_bdy_width) , INTENT(INOUT) :: space_bdy_xs, space_bdy_xe
    REAL , DIMENSION(ims:ime,kds:kde,spec_bdy_width) , INTENT(INOUT) :: space_bdy_ys, space_bdy_ye
    CHARACTER (LEN=1) , INTENT(IN) :: char_stagger
    INTEGER , INTENT(IN) :: dir ! 0----pack ; 1----unpack
    INTEGER , INTENT(IN) :: xy  ! 0----X ; 1----Y
      
    INTEGER :: i , ii , j , jj , k
         
    !  There are four lateral boundary locations that are stored.
         
IF (dir == 0 ) THEN  ! ----Pack
   IF ( xy == 0 ) THEN  ! ----X 

    !  X start boundary
      
    IF ( char_stagger .EQ. 'W' ) THEN
       DO j = jms, jme
       DO k = kds , kde
       DO i = MAX(ids,its) , MIN(ids + spec_bdy_width - 1,ite)
          data3d(i,k,j) = space_bdy_xs(j,k,i)
          space_bdy_xs(j,k,i) = 0.0
       END DO
       END DO
       END DO
    ELSE IF ( char_stagger .EQ. 'M' ) THEN
       DO j = jms, jme
       DO k = kds , kde
       DO i = MAX(ids,its) , MIN(ids + spec_bdy_width - 1,ite)
          data3d(i,k,j) = space_bdy_xs(j,k,i)
          space_bdy_xs(j,k,i) = 0.0
       END DO
       END DO
       END DO
    ELSE IF ( char_stagger .EQ. 'V' ) THEN
       DO j = jms, jme
       DO k = kds , kde - 1
       DO i = MAX(ids,its) , MIN(ids + spec_bdy_width - 1,ite)
          data3d(i,k,j) = space_bdy_xs(j,k,i)
          space_bdy_xs(j,k,i) = 0.0
       END DO
       END DO
       END DO
    ELSE
       DO j = jms, jme
       DO k = kds , kde - 1
       DO i = MAX(ids,its) , MIN(ids + spec_bdy_width - 1,ite)
          data3d(i,k,j) = space_bdy_xs(j,k,i)
          space_bdy_xs(j,k,i) = 0.0
       END DO
       END DO
       END DO
    END IF

    !  X end boundary

    IF      ( char_stagger .EQ. 'U' ) THEN
       DO j = jms, jme
       DO k = kds , kde - 1
       DO i = MIN(ide,ite) , MAX(ide - spec_bdy_width + 1,its) , -1
          ii = ide - i + 1
          data3d(i,k,j) = space_bdy_xe(j,k,ii)
          space_bdy_xe(j,k,ii) = 0.0
       END DO
       END DO
       END DO
    ELSE IF ( char_stagger .EQ. 'V' ) THEN
       DO j = jms, jme
       DO k = kds , kde - 1
       DO i = MIN(ide - 1,ite) , MAX(ide - spec_bdy_width,its) , -1
          ii = ide - i
          data3d(i,k,j) = space_bdy_xe(j,k,ii)
          space_bdy_xe(j,k,ii) = 0.0
       END DO
       END DO
       END DO
    ELSE IF ( char_stagger .EQ. 'W' ) THEN
       DO j = jms, jme
       DO k = kds , kde
       DO i = MIN(ide - 1,ite) , MAX(ide - spec_bdy_width,its) , -1
          ii = ide - i
          data3d(i,k,j) = space_bdy_xe(j,k,ii)
          space_bdy_xe(j,k,ii) = 0.0
       END DO
       END DO
       END DO
    ELSE IF ( char_stagger .EQ. 'M' ) THEN
       DO j = jms, jme
       DO k = kds , kde
       DO i = MIN(ide - 1,ite) , MAX(ide - spec_bdy_width,its) , -1
          ii = ide - i
          data3d(i,k,j) = space_bdy_xe(j,k,ii)
          space_bdy_xe(j,k,ii) = 0.0
       END DO
       END DO
       END DO
    ELSE
       DO j = jms, jme
       DO k = kds , kde - 1
       DO i = MIN(ide - 1,ite) , MAX(ide - spec_bdy_width,its) , -1
          ii = ide - i
          data3d(i,k,j) = space_bdy_xe(j,k,ii)
          space_bdy_xe(j,k,ii) = 0.0
       END DO
       END DO
       END DO
    END IF
    
ELSE    !    Y 
    !  Y start boundary
    
    IF ( char_stagger .EQ. 'W' ) THEN
       DO j = MAX(jds,jts) , MIN(jds + spec_bdy_width - 1,jte)
       DO k = kds , kde
       DO i = ims, ime
          data3d(i,k,j) = space_bdy_ys(i,k,j)
          space_bdy_ys(i,k,j) = 0.0
       END DO
       END DO
       END DO 
    ELSE IF ( char_stagger .EQ. 'M' ) THEN
       DO j = MAX(jds,jts) , MIN(jds + spec_bdy_width - 1,jte)
       DO k = kds , kde
       DO i = ims, ime
          data3d(i,k,j) = space_bdy_ys(i,k,j)
          space_bdy_ys(i,k,j) = 0.0
       END DO
       END DO
       END DO 
    ELSE IF ( char_stagger .EQ. 'U' ) THEN
       DO j = MAX(jds,jts) , MIN(jds + spec_bdy_width - 1,jte)
       DO k = kds , kde - 1
       DO i = ims, ime
          data3d(i,k,j) = space_bdy_ys(i,k,j)
          space_bdy_ys(i,k,j) = 0.0
       END DO
       END DO
       END DO
    ELSE
       DO j = MAX(jds,jts) , MIN(jds + spec_bdy_width - 1,jte)
       DO k = kds , kde - 1
       DO i = ims, ime
          data3d(i,k,j) = space_bdy_ys(i,k,j)
          space_bdy_ys(i,k,j) = 0.0
       END DO
       END DO
       END DO
    END IF

    !  Y end boundary

    IF      ( char_stagger .EQ. 'V' ) THEN
       DO j = MIN(jde,jte) , MAX(jde - spec_bdy_width + 1,jts) , -1
       DO k = kds , kde - 1
       DO i = ims, ime
          jj = jde - j + 1
          data3d(i,k,j) = space_bdy_ye(i,k,jj)
          space_bdy_ye(i,k,jj) = 0.0
       END DO
       END DO
       END DO
    ELSE IF ( char_stagger .EQ. 'U' ) THEN
       DO j = MIN(jde-1,jte) , MAX(jde - spec_bdy_width,jts) , -1
       DO k = kds , kde - 1
       DO i = ims, ime
          jj = jde - j
          data3d(i,k,j) = space_bdy_ye(i,k,jj)
          space_bdy_ye(i,k,jj) = 0.0
       END DO
       END DO
       END DO
    ELSE IF ( char_stagger .EQ. 'W' ) THEN
       DO j = MIN(jde-1,jte) , MAX(jde - spec_bdy_width,jts) , -1
       DO k = kds , kde
       DO i = ims, ime
          jj = jde - j
          data3d(i,k,j) = space_bdy_ye(i,k,jj)
          space_bdy_ye(i,k,jj) = 0.0
       END DO
       END DO
       END DO
    ELSE IF ( char_stagger .EQ. 'M' ) THEN
       DO j = MIN(jde-1,jte) , MAX(jde - spec_bdy_width,jts) , -1
       DO k = kds , kde
       DO i = ims, ime
          jj = jde - j
          data3d(i,k,j) = space_bdy_ye(i,k,jj)
          space_bdy_ye(i,k,jj) = 0.0
       END DO
       END DO
       END DO
    ELSE
       DO j = MIN(jde-1,jte) , MAX(jde - spec_bdy_width,jts) , -1
       DO k = kds , kde - 1
       DO i = ims, ime
          jj = jde - j
          data3d(i,k,j) = space_bdy_ye(i,k,jj)
          space_bdy_ye(i,k,jj) = 0.0
       END DO
       END DO
       END DO
    END IF

   END IF
END IF

IF ( dir == 1 ) THEN  ! ---- Unpack
   IF ( xy == 0 ) THEN !----- X

    !  X start boundary
      
    IF ( char_stagger .EQ. 'W' ) THEN
       DO j = MAX(jds,jts) , MIN(jde-1,jte)
       DO k = kds , kde
       DO i = MAX(ids,its) , MIN(ids + spec_bdy_width - 1,ite)
          space_bdy_xs(j,k,i) = data3d(i,k,j)
       END DO
       END DO
       END DO
    ELSE IF ( char_stagger .EQ. 'M' ) THEN
       DO j = MAX(jds,jts) , MIN(jde-1,jte)
       DO k = kds , kde
       DO i = MAX(ids,its) , MIN(ids + spec_bdy_width - 1,ite)
          space_bdy_xs(j,k,i) = data3d(i,k,j)
       END DO
       END DO
       END DO
    ELSE IF ( char_stagger .EQ. 'V' ) THEN
       DO j = MAX(jds,jts) , MIN(jde,jte)
       DO k = kds , kde - 1
       DO i = MAX(ids,its) , MIN(ids + spec_bdy_width - 1,ite)
          space_bdy_xs(j,k,i) = data3d(i,k,j)
       END DO
       END DO
       END DO
    ELSE
       DO j = MAX(jds,jts) , MIN(jde-1,jte)
       DO k = kds , kde - 1
       DO i = MAX(ids,its) , MIN(ids + spec_bdy_width - 1,ite)
          space_bdy_xs(j,k,i) = data3d(i,k,j)
       END DO
       END DO
       END DO
    END IF

    !  X end boundary

    IF      ( char_stagger .EQ. 'U' ) THEN
       DO j = MAX(jds,jts) , MIN(jde-1,jte)
       DO k = kds , kde - 1
       DO i = MIN(ide,ite) , MAX(ide - spec_bdy_width + 1,its) , -1
          ii = ide - i + 1
          space_bdy_xe(j,k,ii) = data3d(i,k,j)
       END DO
       END DO
       END DO
    ELSE IF ( char_stagger .EQ. 'V' ) THEN
       DO j = MAX(jds,jts) , MIN(jde,jte)
       DO k = kds , kde - 1
       DO i = MIN(ide - 1,ite) , MAX(ide - spec_bdy_width,its) , -1
          ii = ide - i
          space_bdy_xe(j,k,ii) = data3d(i,k,j)
       END DO
       END DO
       END DO
    ELSE IF ( char_stagger .EQ. 'W' ) THEN
       DO j = MAX(jds,jts) , MIN(jde-1,jte)
       DO k = kds , kde
       DO i = MIN(ide - 1,ite) , MAX(ide - spec_bdy_width,its) , -1
          ii = ide - i
          space_bdy_xe(j,k,ii) = data3d(i,k,j)
       END DO
       END DO
       END DO
    ELSE IF ( char_stagger .EQ. 'M' ) THEN
       DO j = MAX(jds,jts) , MIN(jde-1,jte)
       DO k = kds , kde
       DO i = MIN(ide - 1,ite) , MAX(ide - spec_bdy_width,its) , -1
          ii = ide - i
          space_bdy_xe(j,k,ii) = data3d(i,k,j)
       END DO
       END DO
       END DO
    ELSE
       DO j = MAX(jds,jts) , MIN(jde-1,jte)
       DO k = kds , kde - 1
       DO i = MIN(ide - 1,ite) , MAX(ide - spec_bdy_width,its) , -1
          ii = ide - i
          space_bdy_xe(j,k,ii) = data3d(i,k,j)
       END DO
       END DO
       END DO
    END IF
    
ELSE   !  Y  
    !  Y start boundary
    
    IF ( char_stagger .EQ. 'W' ) THEN
       DO j = MAX(jds,jts) , MIN(jds + spec_bdy_width - 1,jte)
       DO k = kds , kde
       DO i = MAX(ids,its) , MIN(ide-1,ite)
          space_bdy_ys(i,k,j) = data3d(i,k,j)
       END DO
       END DO
       END DO 
    ELSE IF ( char_stagger .EQ. 'M' ) THEN
       DO j = MAX(jds,jts) , MIN(jds + spec_bdy_width - 1,jte)
       DO k = kds , kde
       DO i = MAX(ids,its) , MIN(ide-1,ite)
          space_bdy_ys(i,k,j) = data3d(i,k,j)
       END DO
       END DO
       END DO 
    ELSE IF ( char_stagger .EQ. 'U' ) THEN
       DO j = MAX(jds,jts) , MIN(jds + spec_bdy_width - 1,jte)
       DO k = kds , kde - 1
       DO i = MAX(ids,its) , MIN(ide,ite)
          space_bdy_ys(i,k,j) = data3d(i,k,j)
       END DO
       END DO
       END DO
    ELSE
       DO j = MAX(jds,jts) , MIN(jds + spec_bdy_width - 1,jte)
       DO k = kds , kde - 1
       DO i = MAX(ids,its) , MIN(ide-1,ite)
          space_bdy_ys(i,k,j) = data3d(i,k,j)
       END DO
       END DO
       END DO
    END IF

    !  Y end boundary

    IF      ( char_stagger .EQ. 'V' ) THEN
       DO j = MIN(jde,jte) , MAX(jde - spec_bdy_width + 1,jts) , -1
       DO k = kds , kde - 1
       DO i = MAX(ids,its) , MIN(ide-1,ite)
          jj = jde - j + 1
          space_bdy_ye(i,k,jj) = data3d(i,k,j)
       END DO
       END DO
       END DO
    ELSE IF ( char_stagger .EQ. 'U' ) THEN
       DO j = MIN(jde-1,jte) , MAX(jde - spec_bdy_width,jts) , -1
       DO k = kds , kde - 1
       DO i = MAX(ids,its) , MIN(ide,ite)
          jj = jde - j
          space_bdy_ye(i,k,jj) = data3d(i,k,j)
       END DO
       END DO
       END DO
    ELSE IF ( char_stagger .EQ. 'W' ) THEN
       DO j = MIN(jde-1,jte) , MAX(jde - spec_bdy_width,jts) , -1
       DO k = kds , kde
       DO i = MAX(ids,its) , MIN(ide-1,ite)
          jj = jde - j
          space_bdy_ye(i,k,jj) = data3d(i,k,j)
       END DO
       END DO
       END DO
    ELSE IF ( char_stagger .EQ. 'M' ) THEN
       DO j = MIN(jde-1,jte) , MAX(jde - spec_bdy_width,jts) , -1
       DO k = kds , kde
       DO i = MAX(ids,its) , MIN(ide-1,ite)
          jj = jde - j
          space_bdy_ye(i,k,jj) = data3d(i,k,j)
       END DO
       END DO
       END DO
    ELSE
       DO j = MIN(jde-1,jte) , MAX(jde - spec_bdy_width,jts) , -1
       DO k = kds , kde - 1
       DO i = MAX(ids,its) , MIN(ide-1,ite)
          jj = jde - j
          space_bdy_ye(i,k,jj) = data3d(i,k,j)
       END DO
       END DO
       END DO
    END IF

   END IF
END IF

 END SUBROUTINE bdy_fields_pack
!----------------------------------------
#endif

END MODULE module_bc

SUBROUTINE get_bdyzone_x ( bzx )
  USE module_bc
  IMPLICIT NONE
  INTEGER bzx
  bzx = bdyzone_x
END SUBROUTINE get_bdyzone_x

SUBROUTINE get_bdyzone_y ( bzy)
  USE module_bc
  IMPLICIT NONE
  INTEGER bzy
  bzy = bdyzone_y
END SUBROUTINE get_bdyzone_y

SUBROUTINE get_bdyzone ( bz)
  USE module_bc
  IMPLICIT NONE
  INTEGER bz
  bz = bdyzone
END SUBROUTINE get_bdyzone
