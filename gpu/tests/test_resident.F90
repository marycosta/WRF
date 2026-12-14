! Resident-mode test of the coherence protocol (valid/dirty mirrors, residency regions,
! host-fallback dispatchers): one acoustic sequence (small_step_prep, calc_p_rho,
! calc_coef_w, nsmall x [advance_uv, advance_mu_t, advance_w, sumflux, calc_p_rho],
! small_step_finish) is run on the CPU (mode off) and inside a residency region
! (mode resident); the host arrays after the region flush must match.
! Run with WRF_GPU_MODE=resident; restrict WRF_GPU_KERNELS to mix GPU kernels and fallbacks.
program test_resident
  use module_configure
  use module_gpu_state
  use module_small_step_em
  implicit none
  integer, parameter :: ids=1, ide=40, jds=1, jde=36, kds=1, kde=30
  integer, parameter :: ims=ids-4, ime=ide+4, jms=jds-4, jme=jde+4, kms=kds, kme=kde
  integer, parameter :: its=ids, ite=ide, jts=jds, jte=jde, kts=kds, kte=kde
  integer, parameter :: n3 = 27, n2 = 14
  ! 3D state: index into s3(:,:,:,n)
  integer, parameter :: U1=1, U2=2, V1=3, V2=4, W1=5, W2=6, T1=7, T2=8, PH1=9, PH2=10, &
       USV=11, VSV=12, WSV=13, TSV=14, PHSV=15, WW=16, WWS=17, C2A=18, PB=19, P=20, ALT=21, &
       AL=22, PM1=23, RUM=24, RVM=25, WWM=26, TAVE=27
  integer, parameter :: MUB=1, MU1=2, MU2=3, MUU=4, MUUS=5, MUV=6, MUVS=7, MUT=8, MUTS=9, &
       MUDF=10, MUSV=11, MUAVE=12, MSF=13, MUTEND=14
  real, allocatable, target :: s3(:,:,:,:), s2(:,:,:), r3(:,:,:,:), r2(:,:,:), x3(:,:,:,:), x2(:,:,:)
  real, allocatable :: a(:,:,:), alpha(:,:,:), gamma(:,:,:), rutend(:,:,:), rvtend(:,:,:), &
       rwtend(:,:,:), phtend(:,:,:), ft(:,:,:), cqu(:,:,:), cqv(:,:,:), cqw(:,:,:), php(:,:,:), &
       phb(:,:,:), uam(:,:,:), vam(:,:,:), wwam(:,:,:), hdiab(:,:,:), ww1(:,:,:), t2ave(:,:,:)
  real, allocatable :: ht(:,:), one2(:,:)
  real, dimension(kms:kme) :: c1h, c2h, c1f, c2f, znu, rdnw, dnw, rdn, fnm, fnp
  type(grid_config_rec_type) :: cf
  integer :: k, pass, it, nsm, nfail, saved_mode
  real :: rel, worst

  call wrf_gpu_init(0)
  saved_mode = wrf_gpu_mode
  if (saved_mode /= GPU_RESIDENT) then
     print *, 'set WRF_GPU_MODE=resident' ; stop 2
  end if
  allocate(s3(ims:ime,kms:kme,jms:jme,n3), s2(ims:ime,jms:jme,n2))
  allocate(r3, mold=s3) ; allocate(r2, mold=s2) ; allocate(x3, mold=s3) ; allocate(x2, mold=s2)
  allocate(a(ims:ime,kms:kme,jms:jme))
  allocate(alpha, gamma, rutend, rvtend, rwtend, phtend, ft, cqu, cqv, cqw, php, phb, uam, vam, &
           wwam, hdiab, ww1, t2ave, mold=a)
  allocate(ht(ims:ime,jms:jme), one2(ims:ime,jms:jme))
  call random_seed(put=[(777+k, k=1,64)])
  do k = kms, kme
     znu(k) = 1. - (real(k)-.5)/real(kde-1)
     c1h(k) = znu(k)**1.5 ; c2h(k) = (1.-c1h(k))*9.5e4
     c1f(k) = (1. - real(k-1)/real(kde-1))**1.5 ; c2f(k) = (1.-c1f(k))*9.5e4
     dnw(k) = -1./real(kde-1) ; rdnw(k) = 1./dnw(k) ; rdn(k) = rdnw(k)
  end do
  fnm = .5 ; fnp = .5
  ! initial state (kept in x3/x2, copied into s3/s2 before each pass)
  call rnd3(x3(:,:,:,U1), 0., 20.) ; x3(:,:,:,U2) = x3(:,:,:,U1) + 0.1
  call rnd3(x3(:,:,:,V1), 0., 20.) ; x3(:,:,:,V2) = x3(:,:,:,V1) - 0.1
  call rnd3(x3(:,:,:,W1), 0., 1.)  ; x3(:,:,:,W2) = x3(:,:,:,W1)
  call rnd3(x3(:,:,:,T1), 10., 8.) ; x3(:,:,:,T2) = x3(:,:,:,T1)
  call rnd3(x3(:,:,:,PH1), 0., 50.) ; x3(:,:,:,PH2) = x3(:,:,:,PH1)
  x3(:,:,:,USV:PHSV) = 0. ; call rnd3(x3(:,:,:,WW), 0., .3) ; x3(:,:,:,WWS) = 0.
  x3(:,:,:,C2A) = 0. ; call rnd3(x3(:,:,:,PB), 5.e4, 4.e4) ; call rnd3(x3(:,:,:,P), 0., 30.)
  call rnd3(x3(:,:,:,ALT), 1., .3) ; x3(:,:,:,AL) = 0. ; x3(:,:,:,PM1) = 0.
  x3(:,:,:,RUM:WWM) = 0. ; x3(:,:,:,TAVE) = 0.
  call rnd2(x2(:,:,MUB), 9.e4, 3.e3) ; call rnd2(x2(:,:,MU1), 0., 100.) ; call rnd2(x2(:,:,MU2), 0., 100.)
  call rnd2(x2(:,:,MUU), 9.e4, 3.e3) ; call rnd2(x2(:,:,MUV), 9.e4, 3.e3) ; x2(:,:,MUUS) = 0.
  x2(:,:,MUVS) = 0. ; x2(:,:,MUT) = x2(:,:,MUB) + x2(:,:,MU2) ; x2(:,:,MUTS:MUAVE) = 0.
  call rnd2(x2(:,:,MSF), 1., .05) ; call rnd2(x2(:,:,MUTEND), 0., .5)
  call rnd3(rutend, 0., 1.e-2) ; call rnd3(rvtend, 0., 1.e-2) ; call rnd3(rwtend, 0., 1.e-2)
  call rnd3(phtend, 0., 1.) ; call rnd3(ft, 0., 1.e-3) ; call rnd3(cqu, 1., .01)
  call rnd3(cqv, 1., .01) ; call rnd3(cqw, 1., .01) ; call rnd3(php, 1.e4, 9.e3)
  do k = kms, kme
     phb(:,k,:) = 9.81*1.6e4*real(k-1)/real(kde-1)
  end do
  call rnd3(hdiab, 0., 1.e-3) ; call rnd2(ht, 300., 300.) ; one2 = 1.
  nsm = 3 ; cf%dampcoef = 0.2 ; cf%zdamp = 5000. ; cf%damp_opt = 3 ; cf%phi_adv_z = 1

  do pass = 1, 2
     s3 = x3 ; s2 = x2 ; a = 0. ; alpha = 0. ; gamma = 0. ; uam = 0. ; vam = 0. ; wwam = 0.
     ww1 = 0. ; t2ave = 0.
     if (pass == 1) then
        wrf_gpu_mode = GPU_OFF
     else
        wrf_gpu_mode = GPU_RESIDENT
        call gpu_region_begin
     end if
     call sequence()
     if (pass == 1) then
        r3 = s3 ; r2 = s2
     else
        call gpu_region_end
     end if
  end do
  ! compare host state after the region flush with the CPU reference
  worst = 0. ; nfail = 0
  do k = 1, n3
     rel = maxval(abs(s3(its:ite,:,jts:jte,k) - r3(its:ite,:,jts:jte,k))) / &
           max(maxval(abs(r3(its:ite,:,jts:jte,k))), tiny(1.))
     worst = max(worst, rel)
     if (rel > 1.e-5) then
        nfail = nfail + 1 ; print '(a,i3,a,es10.3)', ' 3D field ', k, ' rel diff ', rel
     end if
  end do
  do k = 1, n2
     rel = maxval(abs(s2(its:ite,jts:jte,k) - r2(its:ite,jts:jte,k))) / &
           max(maxval(abs(r2(its:ite,jts:jte,k))), tiny(1.))
     worst = max(worst, rel)
     if (rel > 1.e-5) then
        nfail = nfail + 1 ; print '(a,i3,a,es10.3)', ' 2D field ', k, ' rel diff ', rel
     end if
  end do
  print '(a,es10.3,a,i3)', ' resident vs CPU: worst rel diff ', worst, '  failing fields ', nfail
  call wrf_gpu_finalize
  if (nfail > 0) stop 1
contains
  subroutine sequence()
    integer :: rk
    rk = 2
    call small_step_prep(s3(:,:,:,U1), s3(:,:,:,U2), s3(:,:,:,V1), s3(:,:,:,V2), s3(:,:,:,W1), s3(:,:,:,W2), &
         s3(:,:,:,T1), s3(:,:,:,T2), s3(:,:,:,PH1), s3(:,:,:,PH2), s2(:,:,MUB), s2(:,:,MU1), s2(:,:,MU2), &
         s2(:,:,MUU), s2(:,:,MUUS), s2(:,:,MUV), s2(:,:,MUVS), s2(:,:,MUT), s2(:,:,MUTS), s2(:,:,MUDF), &
         c1h, c2h, c1f, c2f, c1h, c2h, c1f, c2f, &
         s3(:,:,:,USV), s3(:,:,:,VSV), s3(:,:,:,WSV), s3(:,:,:,TSV), s3(:,:,:,PHSV), s2(:,:,MUSV), &
         s3(:,:,:,WW), s3(:,:,:,WWS), s3(:,:,:,C2A), s3(:,:,:,PB), s3(:,:,:,P), s3(:,:,:,ALT), &
         s2(:,:,MSF), s2(:,:,MSF), s2(:,:,MSF), one2, s2(:,:,MSF), s2(:,:,MSF), s2(:,:,MSF), &
         1./2000., 1./2000., rk, ids,ide, jds,jde, kds,kde, ims,ime, jms,jme, kms,kme, its,ite, jts,jte, kts,kte)
    call calc_p_rho(s3(:,:,:,AL), s3(:,:,:,P), s3(:,:,:,PH2), s3(:,:,:,ALT), s3(:,:,:,T2), s3(:,:,:,TSV), &
         s3(:,:,:,C2A), s3(:,:,:,PM1), s2(:,:,MU2), s2(:,:,MUTS), c1h, c2h, c1f, c2f, c1h, c2h, c1f, c2f, &
         znu, 300., rdnw, dnw, 0.1, .true., 0, &
         ids,ide, jds,jde, kds,kde, ims,ime, jms,jme, kms,kme, its,ite, jts,jte, kts,kte)
    call calc_coef_w(a, alpha, gamma, s2(:,:,MUTS), c1h, c2h, c1f, c2f, c1h, c2h, c1f, c2f, cqw, &
         rdn, rdnw, s3(:,:,:,C2A), 2.0, 9.81, 0.1, .false., &
         ids,ide, jds,jde, kds,kde, ims,ime, jms,jme, kms,kme, its,ite, jts,jte, kts,kte)
    do it = 1, nsm
       call advance_uv(s3(:,:,:,U2), rutend, s3(:,:,:,V2), rvtend, s3(:,:,:,P), s3(:,:,:,PB), &
            s3(:,:,:,PH2), php, s3(:,:,:,ALT), s3(:,:,:,AL), s2(:,:,MU2), &
            s2(:,:,MUU), cqu, s2(:,:,MUV), cqv, s2(:,:,MUDF), c1h, c2h, c1f, c2f, c1h, c2h, c1f, c2f, &
            s2(:,:,MSF), s2(:,:,MSF), s2(:,:,MSF), one2, s2(:,:,MSF), 1./2000., 1./2000., 2.0, &
            1.5, -0.6, 0.1, fnm, fnp, 0.01, rdnw, cf, 1, .true., .false., &
            ids,ide, jds,jde, kds,kde, ims,ime, jms,jme, kms,kme, its,ite, jts,jte, kts,kte)
       call advance_mu_t(s3(:,:,:,WW), ww1, s3(:,:,:,U2), s3(:,:,:,USV), s3(:,:,:,V2), s3(:,:,:,VSV), &
            s2(:,:,MU2), s2(:,:,MUT), s2(:,:,MUAVE), s2(:,:,MUTS), s2(:,:,MUU), s2(:,:,MUV), s2(:,:,MUDF), &
            c1h, c2h, c1f, c2f, c1h, c2h, c1f, c2f, uam, vam, wwam, s3(:,:,:,T2), s3(:,:,:,TSV), &
            s3(:,:,:,TAVE), ft, s2(:,:,MUTEND), 1./2000., 1./2000., 2.0, 0.1, dnw, fnm, fnp, rdnw, &
            s2(:,:,MSF), s2(:,:,MSF), s2(:,:,MSF), one2, s2(:,:,MSF), s2(:,:,MSF), s2(:,:,MSF), it, cf, &
            ids,ide, jds,jde, kds,kde, ims,ime, jms,jme, kms,kme, its,ite, jts,jte, kts,kte)
       call advance_w(s3(:,:,:,W2), rwtend, s3(:,:,:,WW), s3(:,:,:,WSV), s3(:,:,:,U2), s3(:,:,:,V2), &
            s2(:,:,MU2), s2(:,:,MUT), s2(:,:,MUAVE), s2(:,:,MUTS), c1h, c2h, c1f, c2f, c1h, c2h, c1f, c2f, &
            t2ave, s3(:,:,:,T2), s3(:,:,:,TSV), s3(:,:,:,PH2), s3(:,:,:,PHSV), phb, phtend, ht, &
            s3(:,:,:,C2A), cqw, s3(:,:,:,ALT), s3(:,:,:,ALT), a, alpha, gamma, 1./2000., 1./2000., &
            2.0, 300., 0.1, dnw, fnm, fnp, rdnw, rdn, 1.5, -0.6, 0.1, s2(:,:,MSF), s2(:,:,MSF), cf, .false., &
            ids,ide, jds,jde, kds,kde, ims,ime, jms,jme, kms,kme, its,ite, jts,jte, kts,kte)
       call sumflux(s3(:,:,:,U2), s3(:,:,:,V2), s3(:,:,:,WW), s3(:,:,:,USV), s3(:,:,:,VSV), s3(:,:,:,WWS), &
            s2(:,:,MUU), s2(:,:,MUV), c1h, c2h, c1f, c2f, c1h, c2h, c1f, c2f, &
            s3(:,:,:,RUM), s3(:,:,:,RVM), s3(:,:,:,WWM), 0.1, &
            s2(:,:,MSF), s2(:,:,MSF), s2(:,:,MSF), one2, s2(:,:,MSF), it, nsm, &
            ids,ide, jds,jde, kds,kde, ims,ime, jms,jme, kms,kme, its,ite, jts,jte, kts,kte)
       call calc_p_rho(s3(:,:,:,AL), s3(:,:,:,P), s3(:,:,:,PH2), s3(:,:,:,ALT), s3(:,:,:,T2), &
            s3(:,:,:,TSV), s3(:,:,:,C2A), s3(:,:,:,PM1), s2(:,:,MU2), s2(:,:,MUTS), &
            c1h, c2h, c1f, c2f, c1h, c2h, c1f, c2f, znu, 300., rdnw, dnw, 0.1, .true., it, &
            ids,ide, jds,jde, kds,kde, ims,ime, jms,jme, kms,kme, its,ite, jts,jte, kts,kte)
    end do
    call small_step_finish(s3(:,:,:,U2), s3(:,:,:,U1), s3(:,:,:,V2), s3(:,:,:,V1), s3(:,:,:,W2), &
         s3(:,:,:,W1), s3(:,:,:,T2), s3(:,:,:,T1), s3(:,:,:,PH2), s3(:,:,:,PH1), s3(:,:,:,WW), ww1, &
         s2(:,:,MU2), s2(:,:,MU1), s2(:,:,MUT), s2(:,:,MUTS), s2(:,:,MUU), s2(:,:,MUUS), s2(:,:,MUV), &
         s2(:,:,MUVS), c1h, c2h, c1f, c2f, c1h, c2h, c1f, c2f, &
         s3(:,:,:,USV), s3(:,:,:,VSV), s3(:,:,:,WSV), s3(:,:,:,TSV), s3(:,:,:,PHSV), s2(:,:,MUSV), &
         s2(:,:,MSF), s2(:,:,MSF), s2(:,:,MSF), s2(:,:,MSF), s2(:,:,MSF), s2(:,:,MSF), hdiab, nsm, 2.0, rk, 3, &
         ids,ide, jds,jde, kds,kde, ims,ime, jms,jme, kms,kme, its,ite, jts,jte, kts,kte)
  end subroutine
  subroutine rnd3(x, base, amp)
    real, intent(out) :: x(ims:ime,kms:kme,jms:jme)
    real, intent(in) :: base, amp
    call random_number(x) ; x = base + amp*(2.*x-1.)
  end subroutine
  subroutine rnd2(x, base, amp)
    real, intent(out) :: x(ims:ime,jms:jme)
    real, intent(in) :: base, amp
    call random_number(x) ; x = base + amp*(2.*x-1.)
  end subroutine
end program
