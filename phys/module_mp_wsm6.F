 module module_mp_wsm6
 use ccpp_kind_types,only: kind_phys

 use mp_wsm6,only: mp_wsm6_run,refl10cm_wsm6
#ifdef WRF_HIP
 use mp_wsm6,only: qc0,qck1,g6pbr,pvtr,pacrr,precr1,precr2,roqimax,pvts,precs1,precs2,      &
                   pidn0r,pidn0s,pidnc,pacrc,n0g,bvtg,pvtg,pacrg,precg1,precg2,pidn0g,     &
                   xlv1,pi,rslopermax,rslopesmax,rslopegmax,rsloperbmax,rslopesbmax,       &
                   rslopegbmax,rsloper2max,rslopes2max,rslopeg2max,rsloper3max,            &
                   rslopes3max,rslopeg3max
#endif
 use mp_wsm6_effectrad,only: mp_wsm6_effectRad_run


 implicit none
 private
 public:: wsm6


 contains


!=================================================================================================================
 subroutine wsm6(th,q,qc,qr,qi,qs,qg,den,pii,p,delz,                 &
                 delt,g,cpd,cpv,rd,rv,t0c,ep1,ep2,qmin,              &
                 xls,xlv0,xlf0,den0,denr,cliq,cice,psat,             &
                 rain,rainncv,snow,snowncv,graupel,graupelncv,sr,    &
                 refl_10cm,diagflag,do_radar_ref,                    &
                 has_reqc,has_reqi,has_reqs,                         &
                 re_qc_bg,re_qi_bg,re_qs_bg,                         &
                 re_qc_max,re_qi_max,re_qs_max,                      &
                 re_cloud,re_ice,re_snow,                            &
                 ids,ide,jds,jde,kds,kde,                            &
                 ims,ime,jms,jme,kms,kme,                            &
                 its,ite,jts,jte,kts,kte,                            &
                 errmsg,errflg                                       &
#if(WRF_CHEM == 1)
                 ,wetscav_on,evapprod,rainprod                       &
#endif
                )
#if(WRF_CHEM == 1)
!=================================================================================================================

!--- input arguments:
 logical,intent(in),optional:: diagflag

 integer,intent(in):: ids,ide,jds,jde,kds,kde, &
                      ims,ime,jms,jme,kms,kme, &
                      its,ite,jts,jte,kts,kte

 integer,intent(in):: has_reqc,has_reqi,has_reqs
 integer,intent(in),optional:: do_radar_ref

 real(kind=kind_phys),intent(in):: &
    delt,g,rd,rv,t0c,den0,cpd,cpv,ep1,ep2,qmin,xls,xlv0,xlf0, &
    cliq,cice,psat,denr

 real(kind=kind_phys),intent(in):: &
    re_qc_bg,re_qi_bg,re_qs_bg,re_qc_max,re_qi_max,re_qs_max

 real(kind=kind_phys),intent(in),dimension(ims:ime,kms:kme,jms:jme ):: &
    den, &
    pii, &
    p,   &
    delz

!inout arguments:
 real(kind=kind_phys),intent(inout),dimension(ims:ime,jms:jme):: &
    rain,rainncv,sr

 real(kind=kind_phys),intent(inout),dimension(ims:ime,jms:jme),optional:: &
    snow,snowncv

 real(kind=kind_phys),intent(inout),dimension(ims:ime,jms:jme),optional:: &
    graupel,graupelncv

 real(kind=kind_phys),intent(inout),dimension(ims:ime,kms:kme,jms:jme):: &
    th, &
    q,  &
    qc, &
    qi, &
    qr, &
    qs, &
    qg

 real(kind=kind_phys),intent(inout),dimension(ims:ime,kms:kme,jms:jme):: &
    re_cloud, &
    re_ice,   &
    re_snow

 real(kind=kind_phys),intent(inout),dimension(ims:ime,kms:kme,jms:jme),optional:: &
    refl_10cm

#if(WRF_CHEM == 1) 
 logical,intent(in):: wetscav_on
 real(kind=kind_phys),intent(inout),dimension(ims:ime,kms:kme,jms:jme ):: &
    rainprod,evapprod
 real(kind=kind_phys),dimension(its:ite,kts:kte):: rainprod_hv,evapprod_hv
#endif

!output arguments:
 character(len=*),intent(out):: errmsg
 integer,intent(out):: errflg

!local variables and arrays:
 logical:: do_microp_re
 integer:: i,j,k

 real(kind=kind_phys),dimension(kts:kte):: qv1d,t1d,p1d,qr1d,qs1d,qg1d,dBZ
 real(kind=kind_phys),dimension(kts:kte):: den1d,qc1d,qi1d,re_qc,re_qi,re_qs

 real(kind=kind_phys),dimension(its:ite):: rainncv_hv,rain_hv,sr_hv
 real(kind=kind_phys),dimension(its:ite):: snowncv_hv,snow_hv
 real(kind=kind_phys),dimension(its:ite):: graupelncv_hv,graupel_hv
 real(kind=kind_phys),dimension(its:ite,kts:kte):: t_hv,den_hv,p_hv,delz_hv
 real(kind=kind_phys),dimension(its:ite,kts:kte):: qv_hv,qc_hv,qi_hv,qr_hv,qs_hv,qg_hv
 real(kind=kind_phys),dimension(its:ite,kts:kte):: re_qc_hv,re_qi_hv,re_qs_hv

!-----------------------------------------------------------------------------------------------------------------

 do j = jts,jte

    do i = its,ite
       !input arguments:
       do k = kts,kte
          den_hv(i,k)  = den(i,k,j)
          p_hv(i,k)    = p(i,k,j)
          delz_hv(i,k) = delz(i,k,j)
       enddo

       !inout arguments:
       rain_hv(i) = rain(i,j)

       do k = kts,kte
          t_hv(i,k)  = th(i,k,j)*pii(i,k,j)
          qv_hv(i,k) = q(i,k,j)
          qc_hv(i,k) = qc(i,k,j)
          qi_hv(i,k) = qi(i,k,j)
          qr_hv(i,k) = qr(i,k,j)
          qs_hv(i,k) = qs(i,k,j)
          qg_hv(i,k) = qg(i,k,j)
       enddo
    enddo

    if(present(snow) .and. present(snowncv)) then
       do i = its,ite
          snow_hv(i) = snow(i,j)
       enddo
    endif
    if(present(graupel) .and. present(graupelncv)) then
       do i = its,ite
          graupel_hv(i) = graupel(i,j)
       enddo
    endif

!--- call to cloud microphysics scheme:
    call mp_wsm6_run(t=t_hv,q=qv_hv,qc=qc_hv,qi=qi_hv,qr=qr_hv,qs=qs_hv,qg=qg_hv, &
                 den=den_hv,p=p_hv,delz=delz_hv,delt=delt,g=g,cpd=cpd,cpv=cpv,    &
                 rd=rd,rv=rv,t0c=t0c,ep1=ep1,ep2=ep2,qmin=qmin,xls=xls,xlv0=xlv0, &
                 xlf0=xlf0,den0=den0,denr=denr,cliq=cliq,cice=cice,psat=psat,     &
                 rain=rain_hv,rainncv=rainncv_hv,sr=sr_hv,snow=snow_hv,           &
                 snowncv=snowncv_hv,graupel=graupel_hv,graupelncv=graupelncv_hv,  &
                 its=its,ite=ite,kts=kts,kte=kte,errmsg=errmsg,errflg=errflg      &
#if(WRF_CHEM == 1)
                 ,rainprod2d=rainprod_hv,evapprod2d=evapprod_hv                   &
#endif
                    )

    do i = its,ite
       !inout arguments:
       rain(i,j)    = rain_hv(i)
       rainncv(i,j) = rainncv_hv(i)
       sr(i,j)      = sr_hv(i)

       do k = kts,kte
          th(i,k,j) = t_hv(i,k)/pii(i,k,j)
          q(i,k,j)  = qv_hv(i,k)
          qc(i,k,j) = qc_hv(i,k)
          qi(i,k,j) = qi_hv(i,k)
          qr(i,k,j) = qr_hv(i,k)
          qs(i,k,j) = qs_hv(i,k)
          qg(i,k,j) = qg_hv(i,k)
       enddo
    enddo

    if(present(snow) .and. present(snowncv)) then
       do i = its,ite
          snow(i,j)    = snow_hv(i)
          snowncv(i,j) = snowncv_hv(i)
       enddo
    endif
    if(present(graupel) .and. present(graupelncv)) then
       do i = its,ite
          graupel(i,j)    = graupel_hv(i)
          graupelncv(i,j) = graupelncv_hv(i)
       enddo
    endif

#if(WRF_CHEM == 1)
    if(wetscav_on) then
       do k = kts,kte
          do i = its, ite
             rainprod(i,k,j) = rainprod_hv(i,k)
             evapprod(i,k,j) = evapprod_hv(i,k)
          enddo
        enddo
     else
       do k = kts,kte
          do i = its, ite
             rainprod(i,k,j) = 0.
             evapprod(i,k,j) = 0.
          enddo
        enddo
     endif
#endif

!--- call to computation of effective radii for cloud water, cloud ice, and snow:
     do_microp_re = .false.
     if(has_reqc == 1 .and. has_reqi == 1 .and. has_reqs == 1) do_microp_re = .true.

     do k = kts,kte
        do i = its,ite
           t_hv(i,k) = th(i,k,j)*pii(i,k,j)
           re_qc_hv(i,k) = re_cloud(i,k,j)
           re_qi_hv(i,k) = re_ice(i,k,j)
           re_qs_hv(i,k) = re_snow(i,k,j)
        enddo
     enddo

     call  mp_wsm6_effectRad_run(do_microp_re,t_hv,qc_hv,qi_hv,qs_hv,den_hv,qmin,t0c, &
                   re_qc_bg,re_qi_bg,re_qs_bg,re_qc_max,re_qi_max,re_qs_max,re_qc_hv, &
                   re_qi_hv,re_qs_hv,its,ite,kts,kte,errmsg,errflg)

     do k = kts,kte
        do i = its,ite
           re_cloud(i,k,j) = re_qc_hv(i,k)
           re_ice(i,k,j)   = re_qi_hv(i,k)
           re_snow(i,k,j)  = re_qs_hv(i,k)
        enddo
     enddo

     if (diagflag .and. do_radar_ref == 1) then
        do i=its,ite
           do k=kts,kte
              t1d(k)=th(i,k,j)*pii(i,k,j)
              p1d(k)=p(i,k,j)
              qv1d(k)=q(i,k,j)
              qr1d(k)=qr(i,k,j)
              qs1d(k)=qs(i,k,j)
              qg1d(k)=qg(i,k,j)
           enddo
           call refl10cm_wsm6 (qv1d,qr1d,qs1d,qg1d,t1d,p1d,dBZ,kts,kte)
           do k = kts, kte
              refl_10cm(i,k,j) = MAX(-35., dBZ(k))
           enddo
        enddo
     endif

 enddo

#else
!=================================================================================================================

!--- input arguments:
 logical,intent(in),optional:: diagflag

 integer,intent(in):: ids,ide,jds,jde,kds,kde, &
                      ims,ime,jms,jme,kms,kme, &
                      its,ite,jts,jte,kts,kte

 integer,intent(in):: has_reqc,has_reqi,has_reqs
 integer,intent(in),optional:: do_radar_ref

 real(kind=kind_phys),intent(in):: &
    delt,g,rd,rv,t0c,den0,cpd,cpv,ep1,ep2,qmin,xls,xlv0,xlf0, &
    cliq,cice,psat,denr

 real(kind=kind_phys),intent(in):: &
    re_qc_bg,re_qi_bg,re_qs_bg,re_qc_max,re_qi_max,re_qs_max

 real(kind=kind_phys),intent(in),dimension(ims:ime,kms:kme,jms:jme ):: &
    den, &
    pii, &
    p,   &
    delz

!inout arguments:
 real(kind=kind_phys),intent(inout),dimension(ims:ime,jms:jme):: &
    rain,rainncv,sr

 real(kind=kind_phys),intent(inout),dimension(ims:ime,jms:jme),optional:: &
    snow,snowncv

 real(kind=kind_phys),intent(inout),dimension(ims:ime,jms:jme),optional:: &
    graupel,graupelncv

 real(kind=kind_phys),intent(inout),dimension(ims:ime,kms:kme,jms:jme):: &
    th, &
    q,  &
    qc, &
    qi, &
    qr, &
    qs, &
    qg

 real(kind=kind_phys),intent(inout),dimension(ims:ime,kms:kme,jms:jme):: &
    re_cloud, &
    re_ice,   &
    re_snow

 real(kind=kind_phys),intent(inout),dimension(ims:ime,kms:kme,jms:jme),optional:: &
    refl_10cm

#if(WRF_CHEM == 1) 
 logical,intent(in):: wetscav_on
 real(kind=kind_phys),intent(inout),dimension(ims:ime,kms:kme,jms:jme ):: &
    rainprod,evapprod
 real(kind=kind_phys),dimension(its:ite,kts:kte):: rainprod_hv,evapprod_hv
#endif

!output arguments:
 character(len=*),intent(out):: errmsg
 integer,intent(out):: errflg

 call wsm6_main(th,q,qc,qr,qi,qs,qg,den,pii,p,delz,                 &
                delt,g,cpd,cpv,rd,rv,t0c,ep1,ep2,qmin,              &
                xls,xlv0,xlf0,den0,denr,cliq,cice,psat,             &
                rain,rainncv,snow,snowncv,graupel,graupelncv,sr,    &
                refl_10cm,diagflag,do_radar_ref,                    &
                has_reqc,has_reqi,has_reqs,                         &
                re_qc_bg,re_qi_bg,re_qs_bg,                         &
                re_qc_max,re_qi_max,re_qs_max,                      &
                re_cloud,re_ice,re_snow,                            &
                ids,ide,jds,jde,kds,kde,                            &
                ims,ime,jms,jme,kms,kme,                            &
                its,ite,jts,jte,kts,kte,                            &
                errmsg,errflg)
#endif
 end subroutine wsm6

!=================================================================================================================
!=== BEGIN GPU DISPATCH wsm6_main (generated by gpu/tools/gen_dispatch.py; do not edit) ===
SUBROUTINE wsm6_main (th, q, qc, qr, qi, qs, qg, den, pii, p, delz, delt, g, cpd, cpv, rd, &
     rv, t0c, ep1, ep2, qmin, xls, xlv0, xlf0, den0, denr, cliq, cice, psat, rain, rainncv, &
     snow, snowncv, graupel, graupelncv, sr, refl_10cm, diagflag, do_radar_ref, has_reqc, &
     has_reqi, has_reqs, re_qc_bg, re_qi_bg, re_qs_bg, re_qc_max, re_qi_max, re_qs_max, &
     re_cloud, re_ice, re_snow, ids, ide, jds, jde, kds, kde, ims, ime, jms, jme, kms, kme, &
     its, ite, jts, jte, kts, kte, errmsg, errflg)
#ifdef WRF_HIP
  USE module_gpu_state
#endif
  IMPLICIT NONE
  INTEGER, INTENT(IN), OPTIONAL :: do_radar_ref
  INTEGER, INTENT(IN) :: has_reqc
  INTEGER, INTENT(IN) :: has_reqi
  INTEGER, INTENT(IN) :: has_reqs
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
  INTEGER, INTENT(IN) :: its
  INTEGER, INTENT(IN) :: ite
  INTEGER, INTENT(IN) :: jts
  INTEGER, INTENT(IN) :: jte
  INTEGER, INTENT(IN) :: kts
  INTEGER, INTENT(IN) :: kte
  INTEGER, INTENT(OUT) :: errflg
  REAL(kind=kind_phys), DIMENSION(ims:ime,kms:kme,jms:jme), INTENT(INOUT) :: th
  REAL(kind=kind_phys), DIMENSION(ims:ime,kms:kme,jms:jme), INTENT(INOUT) :: q
  REAL(kind=kind_phys), DIMENSION(ims:ime,kms:kme,jms:jme), INTENT(INOUT) :: qc
  REAL(kind=kind_phys), DIMENSION(ims:ime,kms:kme,jms:jme), INTENT(INOUT) :: qr
  REAL(kind=kind_phys), DIMENSION(ims:ime,kms:kme,jms:jme), INTENT(INOUT) :: qi
  REAL(kind=kind_phys), DIMENSION(ims:ime,kms:kme,jms:jme), INTENT(INOUT) :: qs
  REAL(kind=kind_phys), DIMENSION(ims:ime,kms:kme,jms:jme), INTENT(INOUT) :: qg
  REAL(kind=kind_phys), DIMENSION(ims:ime,kms:kme,jms:jme), INTENT(IN) :: den
  REAL(kind=kind_phys), DIMENSION(ims:ime,kms:kme,jms:jme), INTENT(IN) :: pii
  REAL(kind=kind_phys), DIMENSION(ims:ime,kms:kme,jms:jme), INTENT(IN) :: p
  REAL(kind=kind_phys), DIMENSION(ims:ime,kms:kme,jms:jme), INTENT(IN) :: delz
  REAL(kind=kind_phys), INTENT(IN) :: delt
  REAL(kind=kind_phys), INTENT(IN) :: g
  REAL(kind=kind_phys), INTENT(IN) :: cpd
  REAL(kind=kind_phys), INTENT(IN) :: cpv
  REAL(kind=kind_phys), INTENT(IN) :: rd
  REAL(kind=kind_phys), INTENT(IN) :: rv
  REAL(kind=kind_phys), INTENT(IN) :: t0c
  REAL(kind=kind_phys), INTENT(IN) :: ep1
  REAL(kind=kind_phys), INTENT(IN) :: ep2
  REAL(kind=kind_phys), INTENT(IN) :: qmin
  REAL(kind=kind_phys), INTENT(IN) :: xls
  REAL(kind=kind_phys), INTENT(IN) :: xlv0
  REAL(kind=kind_phys), INTENT(IN) :: xlf0
  REAL(kind=kind_phys), INTENT(IN) :: den0
  REAL(kind=kind_phys), INTENT(IN) :: denr
  REAL(kind=kind_phys), INTENT(IN) :: cliq
  REAL(kind=kind_phys), INTENT(IN) :: cice
  REAL(kind=kind_phys), INTENT(IN) :: psat
  REAL(kind=kind_phys), DIMENSION(ims:ime,jms:jme), INTENT(INOUT) :: rain
  REAL(kind=kind_phys), DIMENSION(ims:ime,jms:jme), INTENT(INOUT) :: rainncv
  REAL(kind=kind_phys), DIMENSION(ims:ime,jms:jme), INTENT(INOUT), OPTIONAL :: snow
  REAL(kind=kind_phys), DIMENSION(ims:ime,jms:jme), INTENT(INOUT), OPTIONAL :: snowncv
  REAL(kind=kind_phys), DIMENSION(ims:ime,jms:jme), INTENT(INOUT), OPTIONAL :: graupel
  REAL(kind=kind_phys), DIMENSION(ims:ime,jms:jme), INTENT(INOUT), OPTIONAL :: graupelncv
  REAL(kind=kind_phys), DIMENSION(ims:ime,jms:jme), INTENT(INOUT) :: sr
  REAL(kind=kind_phys), DIMENSION(ims:ime,kms:kme,jms:jme), INTENT(INOUT), OPTIONAL :: refl_10cm
  LOGICAL, INTENT(IN), OPTIONAL :: diagflag
  REAL(kind=kind_phys), INTENT(IN) :: re_qc_bg
  REAL(kind=kind_phys), INTENT(IN) :: re_qi_bg
  REAL(kind=kind_phys), INTENT(IN) :: re_qs_bg
  REAL(kind=kind_phys), INTENT(IN) :: re_qc_max
  REAL(kind=kind_phys), INTENT(IN) :: re_qi_max
  REAL(kind=kind_phys), INTENT(IN) :: re_qs_max
  REAL(kind=kind_phys), DIMENSION(ims:ime,kms:kme,jms:jme), INTENT(INOUT) :: re_cloud
  REAL(kind=kind_phys), DIMENSION(ims:ime,kms:kme,jms:jme), INTENT(INOUT) :: re_ice
  REAL(kind=kind_phys), DIMENSION(ims:ime,kms:kme,jms:jme), INTENT(INOUT) :: re_snow
  CHARACTER(len=*), INTENT(OUT) :: errmsg
#ifdef WRF_HIP
  INTERFACE
    SUBROUTINE wsm6_main_hip (th, q, qc, qr, qi, qs, qg, den, pii, p, delz, delt, g, cpd, &
     cpv, rd, rv, t0c, ep1, ep2, qmin, xls, xlv0, xlf0, den0, denr, cliq, cice, psat, rain, &
     rainncv, snow, snowncv, graupel, graupelncv, sr, refl_10cm, diagflag, do_radar_ref, &
     has_reqc, has_reqi, has_reqs, re_qc_bg, re_qi_bg, re_qs_bg, re_qc_max, re_qi_max, &
     re_qs_max, re_cloud, re_ice, re_snow, errmsg, errflg, cxr, d) BIND(C, NAME='wsm6_main_hip')
      IMPORT :: gpu_dims
      REAL :: th(*)
      REAL :: q(*)
      REAL :: qc(*)
      REAL :: qr(*)
      REAL :: qi(*)
      REAL :: qs(*)
      REAL :: qg(*)
      REAL :: den(*)
      REAL :: pii(*)
      REAL :: p(*)
      REAL :: delz(*)
      REAL :: delt
      REAL :: g
      REAL :: cpd
      REAL :: cpv
      REAL :: rd
      REAL :: rv
      REAL :: t0c
      REAL :: ep1
      REAL :: ep2
      REAL :: qmin
      REAL :: xls
      REAL :: xlv0
      REAL :: xlf0
      REAL :: den0
      REAL :: denr
      REAL :: cliq
      REAL :: cice
      REAL :: psat
      REAL :: rain(*)
      REAL :: rainncv(*)
      REAL, OPTIONAL :: snow(*)
      REAL, OPTIONAL :: snowncv(*)
      REAL, OPTIONAL :: graupel(*)
      REAL, OPTIONAL :: graupelncv(*)
      REAL :: sr(*)
      REAL, OPTIONAL :: refl_10cm(*)
      LOGICAL, OPTIONAL :: diagflag
      INTEGER, OPTIONAL :: do_radar_ref
      INTEGER :: has_reqc
      INTEGER :: has_reqi
      INTEGER :: has_reqs
      REAL :: re_qc_bg
      REAL :: re_qi_bg
      REAL :: re_qs_bg
      REAL :: re_qc_max
      REAL :: re_qi_max
      REAL :: re_qs_max
      REAL :: re_cloud(*)
      REAL :: re_ice(*)
      REAL :: re_snow(*)
      INTEGER :: errmsg
      INTEGER :: errflg
      REAL :: cxr(*)
      TYPE(gpu_dims) :: d
    END SUBROUTINE
  END INTERFACE
  TYPE(gpu_dims) :: d
  INTEGER :: ie, je, ke
  LOGICAL :: gon
  REAL :: cxr(36)
  CHARACTER(LEN=*), PARAMETER :: kn = 'wsm6_main'
#ifdef WRF_HIP
  CALL wrf_tic()
#endif
  ie = MIN(ite,ide-1) ; je = MIN(jte,jde-1) ; ke = MIN(kte,kde-1)
  gon = gpu_kernel_on(kn)
  IF ( gon ) gon = ( .NOT. (diagflag .AND. do_radar_ref == 1) )
  IF ( gon ) THEN
    CALL gpu_dims_set(d, ids,ide, jds,jde, kds,kde, ims,ime, jms,jme, kms,kme, &
                         its,ite, jts,jte, kts,kte)
    cxr(1) = qc0
    cxr(2) = qck1
    cxr(3) = g6pbr
    cxr(4) = pvtr
    cxr(5) = pacrr
    cxr(6) = precr1
    cxr(7) = precr2
    cxr(8) = roqimax
    cxr(9) = pvts
    cxr(10) = precs1
    cxr(11) = precs2
    cxr(12) = pidn0r
    cxr(13) = pidn0s
    cxr(14) = pidnc
    cxr(15) = pacrc
    cxr(16) = n0g
    cxr(17) = bvtg
    cxr(18) = pvtg
    cxr(19) = pacrg
    cxr(20) = precg1
    cxr(21) = precg2
    cxr(22) = pidn0g
    cxr(23) = xlv1
    cxr(24) = pi
    cxr(25) = rslopermax
    cxr(26) = rslopesmax
    cxr(27) = rslopegmax
    cxr(28) = rsloperbmax
    cxr(29) = rslopesbmax
    cxr(30) = rslopegbmax
    cxr(31) = rsloper2max
    cxr(32) = rslopes2max
    cxr(33) = rslopeg2max
    cxr(34) = rsloper3max
    cxr(35) = rslopes3max
    cxr(36) = rslopeg3max
    IF ( wrf_gpu_mode == GPU_SHADOW ) THEN
      CALL gpu_in_r(th, SIZE(th), 'th')
      CALL gpu_in_r(q, SIZE(q), 'q')
      CALL gpu_in_r(qc, SIZE(qc), 'qc')
      CALL gpu_in_r(qr, SIZE(qr), 'qr')
      CALL gpu_in_r(qi, SIZE(qi), 'qi')
      CALL gpu_in_r(qs, SIZE(qs), 'qs')
      CALL gpu_in_r(qg, SIZE(qg), 'qg')
      CALL gpu_in_r(den, SIZE(den), 'den')
      CALL gpu_in_r(pii, SIZE(pii), 'pii')
      CALL gpu_in_r(p, SIZE(p), 'p')
      CALL gpu_in_r(delz, SIZE(delz), 'delz')
      CALL gpu_in_r(rain, SIZE(rain), 'rain')
      CALL gpu_in_r(rainncv, SIZE(rainncv), 'rainncv')
      IF ( PRESENT(snow) ) CALL gpu_in_r(snow, SIZE(snow), 'snow')
      IF ( PRESENT(snowncv) ) CALL gpu_in_r(snowncv, SIZE(snowncv), 'snowncv')
      IF ( PRESENT(graupel) ) CALL gpu_in_r(graupel, SIZE(graupel), 'graupel')
      IF ( PRESENT(graupelncv) ) CALL gpu_in_r(graupelncv, SIZE(graupelncv), 'graupelncv')
      CALL gpu_in_r(sr, SIZE(sr), 'sr')
      IF ( PRESENT(refl_10cm) ) CALL gpu_in_r(refl_10cm, SIZE(refl_10cm), 'refl_10cm')
      CALL gpu_in_r(re_cloud, SIZE(re_cloud), 're_cloud')
      CALL gpu_in_r(re_ice, SIZE(re_ice), 're_ice')
      CALL gpu_in_r(re_snow, SIZE(re_snow), 're_snow')
    ELSE   ! resident: present-or-copyin, outputs become device-dirty
      CALL gpu_acquire_r(th, SIZE(th), 'th', 1)
      CALL gpu_acquire_r(q, SIZE(q), 'q', 1)
      CALL gpu_acquire_r(qc, SIZE(qc), 'qc', 1)
      CALL gpu_acquire_r(qr, SIZE(qr), 'qr', 1)
      CALL gpu_acquire_r(qi, SIZE(qi), 'qi', 1)
      CALL gpu_acquire_r(qs, SIZE(qs), 'qs', 1)
      CALL gpu_acquire_r(qg, SIZE(qg), 'qg', 1)
      CALL gpu_acquire_r(den, SIZE(den), 'den', 0)
      CALL gpu_acquire_r(pii, SIZE(pii), 'pii', 0)
      CALL gpu_acquire_r(p, SIZE(p), 'p', 0)
      CALL gpu_acquire_r(delz, SIZE(delz), 'delz', 0)
      CALL gpu_acquire_r(rain, SIZE(rain), 'rain', 1)
      CALL gpu_acquire_r(rainncv, SIZE(rainncv), 'rainncv', 1)
      IF ( PRESENT(snow) ) CALL gpu_acquire_r(snow, SIZE(snow), 'snow', 1)
      IF ( PRESENT(snowncv) ) CALL gpu_acquire_r(snowncv, SIZE(snowncv), 'snowncv', 1)
      IF ( PRESENT(graupel) ) CALL gpu_acquire_r(graupel, SIZE(graupel), 'graupel', 1)
      IF ( PRESENT(graupelncv) ) CALL gpu_acquire_r(graupelncv, SIZE(graupelncv), 'graupelncv', 1)
      CALL gpu_acquire_r(sr, SIZE(sr), 'sr', 1)
      IF ( PRESENT(refl_10cm) ) CALL gpu_acquire_r(refl_10cm, SIZE(refl_10cm), 'refl_10cm', 1)
      CALL gpu_acquire_r(re_cloud, SIZE(re_cloud), 're_cloud', 1)
      CALL gpu_acquire_r(re_ice, SIZE(re_ice), 're_ice', 1)
      CALL gpu_acquire_r(re_snow, SIZE(re_snow), 're_snow', 1)
    END IF
    CALL wsm6_main_hip(th, q, qc, qr, qi, qs, qg, den, pii, p, delz, delt, g, cpd, cpv, rd, &
         rv, t0c, ep1, ep2, qmin, xls, xlv0, xlf0, den0, denr, cliq, cice, psat, rain, &
         rainncv, snow, snowncv, graupel, graupelncv, sr, refl_10cm, diagflag, &
         do_radar_ref, has_reqc, has_reqi, has_reqs, re_qc_bg, re_qi_bg, re_qs_bg, &
         re_qc_max, re_qi_max, re_qs_max, re_cloud, re_ice, re_snow, ICHAR(errmsg), errflg, &
         cxr, d)
    IF ( wrf_gpu_mode == GPU_RESIDENT ) THEN
      errmsg = 'mp_wsm6_run OK'
      errflg = 0
      CALL gpu_call_end   ! flushes to host unless inside a residency region
      GO TO 9999
    END IF
    CALL gpu_sync   ! host inputs must not change before the async copies finish
  ELSE IF ( wrf_gpu_mode == GPU_RESIDENT ) THEN   ! kernel disabled: host fallback
    CALL gpu_site('fb_wsm6_main')
    CALL gpu_host_read_r(th, SIZE(th))
    CALL gpu_host_read_r(q, SIZE(q))
    CALL gpu_host_read_r(qc, SIZE(qc))
    CALL gpu_host_read_r(qr, SIZE(qr))
    CALL gpu_host_read_r(qi, SIZE(qi))
    CALL gpu_host_read_r(qs, SIZE(qs))
    CALL gpu_host_read_r(qg, SIZE(qg))
    CALL gpu_host_read_r(den, SIZE(den))
    CALL gpu_host_read_r(pii, SIZE(pii))
    CALL gpu_host_read_r(p, SIZE(p))
    CALL gpu_host_read_r(delz, SIZE(delz))
    CALL gpu_host_read_r(rain, SIZE(rain))
    CALL gpu_host_read_r(rainncv, SIZE(rainncv))
    IF ( PRESENT(snow) ) CALL gpu_host_read_r(snow, SIZE(snow))
    IF ( PRESENT(snowncv) ) CALL gpu_host_read_r(snowncv, SIZE(snowncv))
    IF ( PRESENT(graupel) ) CALL gpu_host_read_r(graupel, SIZE(graupel))
    IF ( PRESENT(graupelncv) ) CALL gpu_host_read_r(graupelncv, SIZE(graupelncv))
    CALL gpu_host_read_r(sr, SIZE(sr))
    IF ( PRESENT(refl_10cm) ) CALL gpu_host_read_r(refl_10cm, SIZE(refl_10cm))
    CALL gpu_host_read_r(re_cloud, SIZE(re_cloud))
    CALL gpu_host_read_r(re_ice, SIZE(re_ice))
    CALL gpu_host_read_r(re_snow, SIZE(re_snow))
    CALL wsm6_main_cpu(th, q, qc, qr, qi, qs, qg, den, pii, p, delz, delt, g, cpd, cpv, rd, &
         rv, t0c, ep1, ep2, qmin, xls, xlv0, xlf0, den0, denr, cliq, cice, psat, rain, &
         rainncv, snow, snowncv, graupel, graupelncv, sr, refl_10cm, diagflag, &
         do_radar_ref, has_reqc, has_reqi, has_reqs, re_qc_bg, re_qi_bg, re_qs_bg, &
         re_qc_max, re_qi_max, re_qs_max, re_cloud, re_ice, re_snow, ids, ide, jds, jde, &
         kds, kde, ims, ime, jms, jme, kms, kme, its, ite, jts, jte, kts, kte, errmsg, &
         errflg)
    CALL gpu_host_wrote_r(th, SIZE(th))
    CALL gpu_host_wrote_r(q, SIZE(q))
    CALL gpu_host_wrote_r(qc, SIZE(qc))
    CALL gpu_host_wrote_r(qr, SIZE(qr))
    CALL gpu_host_wrote_r(qi, SIZE(qi))
    CALL gpu_host_wrote_r(qs, SIZE(qs))
    CALL gpu_host_wrote_r(qg, SIZE(qg))
    CALL gpu_host_wrote_r(rain, SIZE(rain))
    CALL gpu_host_wrote_r(rainncv, SIZE(rainncv))
    IF ( PRESENT(snow) ) CALL gpu_host_wrote_r(snow, SIZE(snow))
    IF ( PRESENT(snowncv) ) CALL gpu_host_wrote_r(snowncv, SIZE(snowncv))
    IF ( PRESENT(graupel) ) CALL gpu_host_wrote_r(graupel, SIZE(graupel))
    IF ( PRESENT(graupelncv) ) CALL gpu_host_wrote_r(graupelncv, SIZE(graupelncv))
    CALL gpu_host_wrote_r(sr, SIZE(sr))
    IF ( PRESENT(refl_10cm) ) CALL gpu_host_wrote_r(refl_10cm, SIZE(refl_10cm))
    CALL gpu_host_wrote_r(re_cloud, SIZE(re_cloud))
    CALL gpu_host_wrote_r(re_ice, SIZE(re_ice))
    CALL gpu_host_wrote_r(re_snow, SIZE(re_snow))
    GO TO 9999
  END IF
#endif
  CALL wsm6_main_cpu(th, q, qc, qr, qi, qs, qg, den, pii, p, delz, delt, g, cpd, cpv, rd, &
       rv, t0c, ep1, ep2, qmin, xls, xlv0, xlf0, den0, denr, cliq, cice, psat, rain, &
       rainncv, snow, snowncv, graupel, graupelncv, sr, refl_10cm, diagflag, do_radar_ref, &
       has_reqc, has_reqi, has_reqs, re_qc_bg, re_qi_bg, re_qs_bg, re_qc_max, re_qi_max, &
       re_qs_max, re_cloud, re_ice, re_snow, ids, ide, jds, jde, kds, kde, ims, ime, jms, &
       jme, kms, kme, its, ite, jts, jte, kts, kte, errmsg, errflg)
#ifdef WRF_HIP
  IF ( gon .AND. wrf_gpu_mode == GPU_SHADOW ) THEN
    CALL gpu_check3(kn, 'th', th, ims,ime,kms,kme,jms,jme, its,ite, kts,kte, jts,jte)
    CALL gpu_check3(kn, 'q', q, ims,ime,kms,kme,jms,jme, its,ite, kts,kte, jts,jte)
    CALL gpu_check3(kn, 'qc', qc, ims,ime,kms,kme,jms,jme, its,ite, kts,kte, jts,jte)
    CALL gpu_check3(kn, 'qr', qr, ims,ime,kms,kme,jms,jme, its,ite, kts,kte, jts,jte)
    CALL gpu_check3(kn, 'qi', qi, ims,ime,kms,kme,jms,jme, its,ite, kts,kte, jts,jte)
    CALL gpu_check3(kn, 'qs', qs, ims,ime,kms,kme,jms,jme, its,ite, kts,kte, jts,jte)
    CALL gpu_check3(kn, 'qg', qg, ims,ime,kms,kme,jms,jme, its,ite, kts,kte, jts,jte)
    CALL gpu_check2(kn, 'rain', rain, ims,ime,jms,jme, its,ite, jts,jte)
    CALL gpu_check2(kn, 'rainncv', rainncv, ims,ime,jms,jme, its,ite, jts,jte)
    IF ( PRESENT(snow) ) THEN
      CALL gpu_check2(kn, 'snow', snow, ims,ime,jms,jme, its,ite, jts,jte)
    END IF
    IF ( PRESENT(snowncv) ) THEN
      CALL gpu_check2(kn, 'snowncv', snowncv, ims,ime,jms,jme, its,ite, jts,jte)
    END IF
    IF ( PRESENT(graupel) ) THEN
      CALL gpu_check2(kn, 'graupel', graupel, ims,ime,jms,jme, its,ite, jts,jte)
    END IF
    IF ( PRESENT(graupelncv) ) THEN
      CALL gpu_check2(kn, 'graupelncv', graupelncv, ims,ime,jms,jme, its,ite, jts,jte)
    END IF
    CALL gpu_check2(kn, 'sr', sr, ims,ime,jms,jme, its,ite, jts,jte)
    CALL gpu_check3(kn, 're_cloud', re_cloud, ims,ime,kms,kme,jms,jme, its,ite, kts,kte, jts,jte)
    CALL gpu_check3(kn, 're_ice', re_ice, ims,ime,kms,kme,jms,jme, its,ite, kts,kte, jts,jte)
    CALL gpu_check3(kn, 're_snow', re_snow, ims,ime,kms,kme,jms,jme, its,ite, kts,kte, jts,jte)
  END IF
#endif
9999 CONTINUE
#ifdef WRF_HIP
  CALL wrf_toc('wsm6_main')
#endif
END SUBROUTINE wsm6_main
!=== END GPU DISPATCH wsm6_main ===
 subroutine wsm6_main_cpu(th,q,qc,qr,qi,qs,qg,den,pii,p,delz,                 &
                 delt,g,cpd,cpv,rd,rv,t0c,ep1,ep2,qmin,              &
                 xls,xlv0,xlf0,den0,denr,cliq,cice,psat,             &
                 rain,rainncv,snow,snowncv,graupel,graupelncv,sr,    &
                 refl_10cm,diagflag,do_radar_ref,                    &
                 has_reqc,has_reqi,has_reqs,                         &
                 re_qc_bg,re_qi_bg,re_qs_bg,                         &
                 re_qc_max,re_qi_max,re_qs_max,                      &
                 re_cloud,re_ice,re_snow,                            &
                 ids,ide,jds,jde,kds,kde,                            &
                 ims,ime,jms,jme,kms,kme,                            &
                 its,ite,jts,jte,kts,kte,                            &
                 errmsg,errflg)
!=================================================================================================================

!--- input arguments:
 logical,intent(in),optional:: diagflag

 integer,intent(in):: ids,ide,jds,jde,kds,kde, &
                      ims,ime,jms,jme,kms,kme, &
                      its,ite,jts,jte,kts,kte

 integer,intent(in):: has_reqc,has_reqi,has_reqs
 integer,intent(in),optional:: do_radar_ref

 real(kind=kind_phys),intent(in):: &
    delt,g,rd,rv,t0c,den0,cpd,cpv,ep1,ep2,qmin,xls,xlv0,xlf0, &
    cliq,cice,psat,denr

 real(kind=kind_phys),intent(in):: &
    re_qc_bg,re_qi_bg,re_qs_bg,re_qc_max,re_qi_max,re_qs_max

 real(kind=kind_phys),intent(in),dimension(ims:ime,kms:kme,jms:jme ):: &
    den, &
    pii, &
    p,   &
    delz

!inout arguments:
 real(kind=kind_phys),intent(inout),dimension(ims:ime,jms:jme):: &
    rain,rainncv,sr

 real(kind=kind_phys),intent(inout),dimension(ims:ime,jms:jme),optional:: &
    snow,snowncv

 real(kind=kind_phys),intent(inout),dimension(ims:ime,jms:jme),optional:: &
    graupel,graupelncv

 real(kind=kind_phys),intent(inout),dimension(ims:ime,kms:kme,jms:jme):: &
    th, &
    q,  &
    qc, &
    qi, &
    qr, &
    qs, &
    qg

 real(kind=kind_phys),intent(inout),dimension(ims:ime,kms:kme,jms:jme):: &
    re_cloud, &
    re_ice,   &
    re_snow

 real(kind=kind_phys),intent(inout),dimension(ims:ime,kms:kme,jms:jme),optional:: &
    refl_10cm


!output arguments:
 character(len=*),intent(out):: errmsg
 integer,intent(out):: errflg

!local variables and arrays:
 logical:: do_microp_re
 integer:: i,j,k

 real(kind=kind_phys),dimension(kts:kte):: qv1d,t1d,p1d,qr1d,qs1d,qg1d,dBZ
 real(kind=kind_phys),dimension(kts:kte):: den1d,qc1d,qi1d,re_qc,re_qi,re_qs

 real(kind=kind_phys),dimension(its:ite):: rainncv_hv,rain_hv,sr_hv
 real(kind=kind_phys),dimension(its:ite):: snowncv_hv,snow_hv
 real(kind=kind_phys),dimension(its:ite):: graupelncv_hv,graupel_hv
 real(kind=kind_phys),dimension(its:ite,kts:kte):: t_hv,den_hv,p_hv,delz_hv
 real(kind=kind_phys),dimension(its:ite,kts:kte):: qv_hv,qc_hv,qi_hv,qr_hv,qs_hv,qg_hv
 real(kind=kind_phys),dimension(its:ite,kts:kte):: re_qc_hv,re_qi_hv,re_qs_hv

!-----------------------------------------------------------------------------------------------------------------

 do j = jts,jte

    do i = its,ite
       !input arguments:
       do k = kts,kte
          den_hv(i,k)  = den(i,k,j)
          p_hv(i,k)    = p(i,k,j)
          delz_hv(i,k) = delz(i,k,j)
       enddo

       !inout arguments:
       rain_hv(i) = rain(i,j)

       do k = kts,kte
          t_hv(i,k)  = th(i,k,j)*pii(i,k,j)
          qv_hv(i,k) = q(i,k,j)
          qc_hv(i,k) = qc(i,k,j)
          qi_hv(i,k) = qi(i,k,j)
          qr_hv(i,k) = qr(i,k,j)
          qs_hv(i,k) = qs(i,k,j)
          qg_hv(i,k) = qg(i,k,j)
       enddo
    enddo

    if(present(snow) .and. present(snowncv)) then
       do i = its,ite
          snow_hv(i) = snow(i,j)
       enddo
    endif
    if(present(graupel) .and. present(graupelncv)) then
       do i = its,ite
          graupel_hv(i) = graupel(i,j)
       enddo
    endif

!--- call to cloud microphysics scheme:
    call mp_wsm6_run(t=t_hv,q=qv_hv,qc=qc_hv,qi=qi_hv,qr=qr_hv,qs=qs_hv,qg=qg_hv, &
                 den=den_hv,p=p_hv,delz=delz_hv,delt=delt,g=g,cpd=cpd,cpv=cpv,    &
                 rd=rd,rv=rv,t0c=t0c,ep1=ep1,ep2=ep2,qmin=qmin,xls=xls,xlv0=xlv0, &
                 xlf0=xlf0,den0=den0,denr=denr,cliq=cliq,cice=cice,psat=psat,     &
                 rain=rain_hv,rainncv=rainncv_hv,sr=sr_hv,snow=snow_hv,           &
                 snowncv=snowncv_hv,graupel=graupel_hv,graupelncv=graupelncv_hv,  &
                 its=its,ite=ite,kts=kts,kte=kte,errmsg=errmsg,errflg=errflg      &
                    )

    do i = its,ite
       !inout arguments:
       rain(i,j)    = rain_hv(i)
       rainncv(i,j) = rainncv_hv(i)
       sr(i,j)      = sr_hv(i)

       do k = kts,kte
          th(i,k,j) = t_hv(i,k)/pii(i,k,j)
          q(i,k,j)  = qv_hv(i,k)
          qc(i,k,j) = qc_hv(i,k)
          qi(i,k,j) = qi_hv(i,k)
          qr(i,k,j) = qr_hv(i,k)
          qs(i,k,j) = qs_hv(i,k)
          qg(i,k,j) = qg_hv(i,k)
       enddo
    enddo

    if(present(snow) .and. present(snowncv)) then
       do i = its,ite
          snow(i,j)    = snow_hv(i)
          snowncv(i,j) = snowncv_hv(i)
       enddo
    endif
    if(present(graupel) .and. present(graupelncv)) then
       do i = its,ite
          graupel(i,j)    = graupel_hv(i)
          graupelncv(i,j) = graupelncv_hv(i)
       enddo
    endif


!--- call to computation of effective radii for cloud water, cloud ice, and snow:
     do_microp_re = .false.
     if(has_reqc == 1 .and. has_reqi == 1 .and. has_reqs == 1) do_microp_re = .true.

     do k = kts,kte
        do i = its,ite
           t_hv(i,k) = th(i,k,j)*pii(i,k,j)
           re_qc_hv(i,k) = re_cloud(i,k,j)
           re_qi_hv(i,k) = re_ice(i,k,j)
           re_qs_hv(i,k) = re_snow(i,k,j)
        enddo
     enddo

     call  mp_wsm6_effectRad_run(do_microp_re,t_hv,qc_hv,qi_hv,qs_hv,den_hv,qmin,t0c, &
                   re_qc_bg,re_qi_bg,re_qs_bg,re_qc_max,re_qi_max,re_qs_max,re_qc_hv, &
                   re_qi_hv,re_qs_hv,its,ite,kts,kte,errmsg,errflg)

     do k = kts,kte
        do i = its,ite
           re_cloud(i,k,j) = re_qc_hv(i,k)
           re_ice(i,k,j)   = re_qi_hv(i,k)
           re_snow(i,k,j)  = re_qs_hv(i,k)
        enddo
     enddo

     if (diagflag .and. do_radar_ref == 1) then
        do i=its,ite
           do k=kts,kte
              t1d(k)=th(i,k,j)*pii(i,k,j)
              p1d(k)=p(i,k,j)
              qv1d(k)=q(i,k,j)
              qr1d(k)=qr(i,k,j)
              qs1d(k)=qs(i,k,j)
              qg1d(k)=qg(i,k,j)
           enddo
           call refl10cm_wsm6 (qv1d,qr1d,qs1d,qg1d,t1d,p1d,dBZ,kts,kte)
           do k = kts, kte
              refl_10cm(i,k,j) = MAX(-35., dBZ(k))
           enddo
        enddo
     endif

 enddo

 end subroutine wsm6_main_cpu

!=================================================================================================================
 end module module_mp_wsm6
!=================================================================================================================
