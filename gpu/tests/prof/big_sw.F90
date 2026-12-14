! Unit test: RRTMG SW (rrtmg_sw) HIP kernel vs the CPU Fortran, on synthetic columns.
! Eight column types, each replicated NREP times (small temperature/cosz perturbations):
!   1 clear, cosz=0.6            2 liquid cloud (overcast, low)    3 ice cloud (overcast, high)
!   4 multi-layer partial cloud, McICA sub-columns from mcica_subcol_sw on the host (identical
!     random numbers for CPU and GPU)                5 high SZA (cosz=0.05)
!   6 night (cosz=0: rrtmg_sw must return zeros)     7 cold dry polar, bright surface (cosz=0.3)
!   8 warm moist tropical with snow + low liquid cloud (cosz=0.95)
! Part A: CPU rrtmg_sw vs GPU (resident path of rrtmg_sw_dispatch), per-case max diffs.
! Part B: the shadow path of rrtmg_sw_dispatch, counted by gpu_total_failures.
! Part C: McICA generator on the GPU (mcica_sw_dispatch) vs the per-column CPU mcica_subcol_sw
!   on random partial-cloud columns, icld = 1..5 (idcor = 1): exact-match counts, then the
!   shadow path of mcica_sw_dispatch + rrtmg_sw_dispatch(mcica_dev) end to end.
! Needs RRTMG_SW_DATA (big-endian) in the working directory.
program test_rrtmg_sw
  use module_gpu_state
  use module_ra_rrtmg_sw, only: rrtmg_swinit
  use rrtmg_sw_rad, only: rrtmg_sw
  use rrtmg_sw_gpu, only: rrtmg_sw_dispatch, mcica_sw_dispatch
  use rrtmg_lw_gpu, only: mcica_decorr
  use mcica_subcol_gen_sw, only: mcica_subcol_sw
  use parrrsw, only: nbndsw, ngptsw, naerec
  implicit none
  integer, parameter :: nlay = 49, ncase = 8, nrep = 313, ncol = ncase*nrep, nf = 13
  real, dimension(ncol, nlay) :: play, tlay, h2o, o3, co2, ch4, n2o, o2, reic, relq, resn
  real, dimension(ncol, nlay+1) :: plev, tlev
  real, dimension(ncol, nlay+1, nf) :: oc, og        ! the 13 compared outputs, CPU / GPU
  real, dimension(ncol, nlay+1) :: ucln, dcln
  real :: tsfc(ncol), asdir(ncol), asdif(ncol), aldir(ncol), aldif(ncol), cosz(ncol)
  real :: taua(ncol, nlay, nbndsw), ssaa(ncol, nlay, nbndsw), asma(ncol, nlay, nbndsw), &
          eca(ncol, nlay, naerec)
  real, dimension(ngptsw, ncol, nlay) :: cldf, tauc, ssac, asmc, fsfc, ciwp, clwp, cswp
  real, dimension(1, nlay) :: p1, h1, cf1, ci1, cl1, cs1, ri1, rl1, rs1, rio, rlo, rso
  real, dimension(nbndsw, 1, nlay) :: tc1, sc1, ac1, fc1
  real, dimension(ngptsw, 1, nlay) :: cfo, cio, clo, cso, tco, sco, aco, fco
  integer :: ic, k, icase, rep, icld, icld2, irng, nfail, nbad, nmis(5)
  real, dimension(ncol, nlay) :: pc, cfc, cic, clc, csc, hc, rr
  real, dimension(nbndsw, ncol, nlay) :: tcc, scc, acc_, fcc
  real :: decc(ncol), latc(ncol)
  real, dimension(ngptsw, ncol, nlay) :: rcf, rci, rcl, rcs, rtc, rsc, rac, rfc, &
       gcf, gci, gcl, gcs, gtc, gsc, gac, gfc
  real :: ps, ptop, z, tsurf, q0, dmax(nf), fmax(nf), rel, zbb, dird, difd
  character(len=9), parameter :: fname(nf) = [character(len=9) :: 'swuflx', 'swdflx', 'swhr', &
       'swuflxc', 'swdflxc', 'swhrc', 'sibvisdir', 'sibvisdif', 'sibnirdir', 'sibnirdif', &
       'swdkdir', 'swdkdif', 'swdkdirc']

  call wrf_gpu_init(0)
  if (wrf_gpu_mode /= GPU_SHADOW) stop 2
  call rrtmg_swinit(.true., 1, 2, 1, 2, 1, nlay, 1, 2, 1, 2, 1, nlay, 1, 1, 1, 1, 1, nlay-1)

  play = 0.; tlay = 0.; h2o = 0.; o3 = 0.; co2 = 0.; ch4 = 0.; n2o = 0.; o2 = 0.; reic = 0.
  relq = 0.; resn = 0.; plev = 0.; tlev = 0.; tsfc = 0.; asdir = 0.; asdif = 0.; aldir = 0.
  aldif = 0.; cosz = 0.; taua = 0.; ssaa = 0.; asma = 0.; eca = 0.; cldf = 0.; tauc = 0.
  ssac = 0.; asmc = 0.; fsfc = 0.; ciwp = 0.; clwp = 0.; cswp = 0.
  ps = 1000.; ptop = 50.
  do icase = 1, ncase
    do rep = 1, nrep
      ic = (icase-1)*nrep + rep
      select case (icase)
      case (7); tsurf = 245.; q0 = 1.e-3
      case (8); tsurf = 302.; q0 = 3.e-2
      case default; tsurf = 288.; q0 = 1.2e-2
      end select
      tsurf = tsurf + 0.01*(rep-1)
      do k = 1, nlay+1
        plev(ic, k) = ps - (ps-ptop)*real(k-1)/real(nlay)
        z = 7000.*log(ps/plev(ic, k))
        tlev(ic, k) = max(tsurf - 6.5e-3*z, 210.)
      end do
      do k = 1, nlay
        play(ic, k) = 0.5*(plev(ic, k) + plev(ic, k+1))
        tlay(ic, k) = 0.5*(tlev(ic, k) + tlev(ic, k+1))
        h2o(ic, k) = max(q0*(play(ic, k)/ps)**3, 4.e-6)
        o3(ic, k) = 6.e-8 + 7.e-6*exp(-((play(ic, k)-60.)/80.)**2)
        co2(ic, k) = 400.e-6; ch4(ic, k) = 1774.e-9; n2o(ic, k) = 319.e-9; o2(ic, k) = 0.209
        reic(ic, k) = 5.; relq(ic, k) = 5.; resn(ic, k) = 10.
      end do
      tsfc(ic) = tsurf + 1.
      asdir(ic) = 0.15; asdif(ic) = 0.15; aldir(ic) = 0.25; aldif(ic) = 0.25
      select case (icase)
      case (5); cosz(ic) = 0.05
      case (6); cosz(ic) = 0.
      case (7); cosz(ic) = 0.3; asdir(ic) = 0.8; asdif(ic) = 0.8; aldir(ic) = 0.6; aldif(ic) = 0.6
      case (8); cosz(ic) = 0.95
      case default; cosz(ic) = 0.6
      end select
      if (icase /= 6) cosz(ic) = cosz(ic) + 1.e-4*(rep-1)
      select case (icase)
      case (2, 6)
        cldf(:, ic, 5:8) = 1.; clwp(:, ic, 5:8) = 60.; relq(ic, 5:8) = 10.
      case (3)
        cldf(:, ic, 20:24) = 1.; ciwp(:, ic, 20:24) = 25.; reic(ic, 20:24) = 40.
      case (8)
        cldf(:, ic, 12:16) = 1.; cswp(:, ic, 12:16) = 30.; resn(ic, 12:16) = 300.
        clwp(:, ic, 3:6) = 80.; cldf(:, ic, 3:6) = 1.; relq(ic, 3:6) = 12.
      case (4)
        p1(1, :) = play(ic, :)
        do k = 1, nlay
          h1(1, k) = 7000.*log(ps/play(ic, k))
        end do
        cf1 = 0.; ci1 = 0.; cl1 = 0.; cs1 = 0.; tc1 = 0.; sc1 = 0.; ac1 = 0.; fc1 = 0.
        ri1(1, :) = 5.; rl1(1, :) = 5.; rs1(1, :) = 10.
        cf1(1, 4:7) = 0.6; cl1(1, 4:7) = 40.; rl1(1, 4:7) = 9.
        cf1(1, 18:23) = 0.4; ci1(1, 18:23) = 15.; ri1(1, 18:23) = 30.
        cf1(1, 26:28) = 0.8; ci1(1, 26:28) = 5.; ri1(1, 26:28) = 50.
        icld2 = 2; irng = 0
        call mcica_subcol_sw(1, 1, nlay, icld2, 1, irng, p1, cf1, ci1, cl1, cs1, ri1, rl1, rs1, &
             tc1, sc1, ac1, fc1, h1, 0, 180, 45., cfo, cio, clo, cso, rio, rlo, rso, tco, sco, aco, fco)
        cldf(:, ic, :) = cfo(:, 1, :); ciwp(:, ic, :) = cio(:, 1, :); clwp(:, ic, :) = clo(:, 1, :)
        cswp(:, ic, :) = cso(:, 1, :); tauc(:, ic, :) = tco(:, 1, :); ssac(:, ic, :) = sco(:, 1, :)
        asmc(:, ic, :) = aco(:, 1, :); fsfc(:, ic, :) = fco(:, 1, :)
        reic(ic, :) = rio(1, :); relq(ic, :) = rlo(1, :); resn(ic, :) = rso(1, :)
      end select
    end do
  end do

  ! ---- Part A
  oc = 0.; ucln = 0.; dcln = 0.; icld = 2
  call rrtmg_sw(ncol, nlay, icld, play, plev, tlay, tlev, tsfc, h2o, o3, co2, ch4, n2o, o2, &
       asdir, asdif, aldir, aldif, cosz, 1., 0, 1361., 2, 3, 1, cldf, tauc, ssac, asmc, fsfc, &
       ciwp, clwp, cswp, reic, relq, resn, taua, ssaa, asma, eca, oc(:,:,1), oc(:,:,2), &
       oc(:,1:nlay,3), oc(:,:,4), oc(:,:,5), oc(:,1:nlay,6), ucln, dcln, 0, oc(:,:,7), oc(:,:,8), &
       oc(:,:,9), oc(:,:,10), oc(:,:,11), oc(:,:,12), oc(:,:,13), 0, zbb, dird, difd)
  call gpu_run(og)
  nbad = 0
  write (*, '(A)') 'case  field      max|cpu-gpu|   max|cpu|     rel'
  do icase = 1, ncase
    do k = 1, nf
      dmax(k) = maxval(abs(oc((icase-1)*nrep+1:icase*nrep, :, k) - og((icase-1)*nrep+1:icase*nrep, :, k)))
      fmax(k) = maxval(abs(oc((icase-1)*nrep+1:icase*nrep, :, k)))
      rel = dmax(k)/max(fmax(k), tiny(1.))
      write (*, '(I4,2X,A9,3ES13.4)') icase, fname(k), dmax(k), fmax(k), rel
      if (rel > 1.e-4) nbad = nbad + 1
    end do
  end do
  write (*, '(A,2F10.3)') 'sanity: case1 TOA up, sfc down=', oc(1, nlay+1, 1), oc(1, 1, 2)
  write (*, '(A,ES12.4)') 'sanity: night max |flux|=', maxval(abs(oc(5*nrep+1:6*nrep, :, 1:2)))

  ! ---- Part B: shadow path
  call gpu_run(og, .true.)
  ! ---- Part C: McICA on the GPU
  call random_seed(put=[(555+k, k=1,64)])
  do ic = 1, ncol
    pc(ic, :) = play(ic, :) + 1.e-3*real(mod(ic*7919, 1000))     ! distinct kissvec seeds
    latc(ic) = -80. + 160.*real(ic-1)/real(ncol-1)
    do k = 1, nlay
      hc(ic, k) = 7000.*log(ps/pc(ic, k))
    end do
  end do
  call random_number(rr); cfc = merge(rr, 0., rr > 0.45)
  cfc(:, 1:2) = 0.; cfc(:, nlay) = 0.; cfc(1:ncol:5, :) = merge(1., cfc(1:ncol:5, :), cfc(1:ncol:5, :) > 0.)
  cfc(ncol, :) = 1.e-25
  call random_number(rr); clc = merge(80.*rr, 0., cfc > 0. .and. hc < 4000.)
  call random_number(rr); cic = merge(30.*rr, 0., cfc > 0. .and. hc > 5000.)
  call random_number(rr); csc = merge(20.*rr, 0., cfc > 0.)
  call random_number(tcc); tcc = 5.*tcc
  call random_number(scc); scc = 0.8 + 0.2*scc
  call random_number(acc_); acc_ = 0.7 + 0.2*acc_
  call random_number(fcc); fcc = 0.5*fcc
  nmis = 0
  write (*, '(A)') 'mcica icld  mismatches(cldf,ciwp,clwp,cswp,tauc,ssac,asmc,fsfc)'
  do icld2 = 1, 5
    do ic = 1, ncol
      decc(ic) = mcica_decorr(1, 200, latc(ic))
      p1(1, :) = pc(ic, :); h1(1, :) = hc(ic, :); cf1(1, :) = cfc(ic, :); ci1(1, :) = cic(ic, :)
      cl1(1, :) = clc(ic, :); cs1(1, :) = csc(ic, :)
      tc1(:, 1, :) = tcc(:, ic, :); sc1(:, 1, :) = scc(:, ic, :)
      ac1(:, 1, :) = acc_(:, ic, :); fc1(:, 1, :) = fcc(:, ic, :)
      ri1 = 20.; rl1 = 10.; rs1 = 100.; irng = 0
      call mcica_subcol_sw(1, 1, nlay, icld2, 1, irng, p1, cf1, ci1, cl1, cs1, ri1, rl1, rs1, &
           tc1, sc1, ac1, fc1, h1, 1, 200, latc(ic), cfo, cio, clo, cso, rio, rlo, rso, tco, &
           sco, aco, fco)
      rcf(:, ic, :) = cfo(:, 1, :); rci(:, ic, :) = cio(:, 1, :); rcl(:, ic, :) = clo(:, 1, :)
      rcs(:, ic, :) = cso(:, 1, :); rtc(:, ic, :) = tco(:, 1, :); rsc(:, ic, :) = sco(:, 1, :)
      rac(:, ic, :) = aco(:, 1, :); rfc(:, ic, :) = fco(:, 1, :)
    end do
    gcf = -1.; gci = -1.; gcl = -1.; gcs = -1.; gtc = -1.; gsc = -1.; gac = -1.; gfc = -1.
    wrf_gpu_mode = GPU_RESIDENT
    call mcica_sw_dispatch(ncol, nlay, icld2, 1, pc, cfc, cic, clc, csc, tcc, scc, acc_, fcc, &
         hc, decc, gcf, gci, gcl, gcs, gtc, gsc, gac, gfc)
    call dl(gcf); call dl(gci); call dl(gcl); call dl(gcs); call dl(gtc); call dl(gsc)
    call dl(gac); call dl(gfc)
    wrf_gpu_mode = GPU_SHADOW
    nmis(icld2) = count(gcf /= rcf) + count(gci /= rci) + count(gcl /= rcl) + count(gcs /= rcs) + &
         count(gtc /= rtc) + count(gsc /= rsc) + count(gac /= rac) + count(gfc /= rfc)
    write (*, '(I6,I5,8I8,A,F6.3)') icld2, icld2, count(gcf /= rcf), count(gci /= rci), &
         count(gcl /= rcl), count(gcs /= rcs), count(gtc /= rtc), count(gsc /= rsc), &
         count(gac /= rac), count(gfc /= rfc), '   cloudy frac ', real(count(rcf > 0.))/real(size(rcf))
    ! shadow path end to end (rrtmg_sw on the unperturbed play: pc only seeds kissvec)
    call mcica_sw_dispatch(ncol, nlay, icld2, 1, pc, cfc, cic, clc, csc, tcc, scc, acc_, fcc, &
         hc, decc, gcf, gci, gcl, gcs, gtc, gsc, gac, gfc)
    call sw_mcica_run(icld2)
  end do
  call gpu_total_failures(nfail)
  write (*, '(A,I0,A,I0,A,I0)') 'part A cases over 1e-4: ', nbad, '   shadow failures: ', nfail, &
       '   mcica mismatches: ', sum(nmis)
  if (nfail > 0 .or. nbad > 0 .or. sum(nmis) > 0) stop 1
  write (*, '(A)') 'test_rrtmg_sw PASS'
contains
  subroutine dl(a)
    real, intent(inout) :: a(:,:,:)
    call gpu_out_r(a, size(a)); call gpu_sync; call gpu_forget_r(a, size(a))
  end subroutine
  subroutine sw_mcica_run(ic2)
    integer, intent(in) :: ic2
    real, dimension(ncol, nlay+1) :: a1, a2, a4, a5, a7, a8, a9, a10, a11, a12, a13, c1, c2
    real, dimension(ncol, nlay) :: a3, a6
    a1 = 0.; a2 = 0.; a3 = 0.; a4 = 0.; a5 = 0.; a6 = 0.; a7 = 0.; a8 = 0.; a9 = 0.; a10 = 0.
    a11 = 0.; a12 = 0.; a13 = 0.; c1 = 0.; c2 = 0.
    icld = ic2; reic = 20.; relq = 10.; resn = 100.
    call rrtmg_sw_dispatch(ncol, nlay, icld, play, plev, tlay, tlev, tsfc, h2o, o3, co2, ch4, &
         n2o, o2, asdir, asdif, aldir, aldif, cosz, 1., 0, 1361., 2, 3, 1, gcf, gtc, gsc, gac, &
         gfc, gci, gcl, gcs, reic, relq, resn, taua, ssaa, asma, eca, a1, a2, a3, a4, a5, a6, &
         c1, c2, 0, a7, a8, a9, a10, a11, a12, a13, 0, mcica_dev=.true.)
  end subroutine
  subroutine gpu_run(o, shadow)
    real, intent(out) :: o(ncol, nlay+1, nf)
    logical, intent(in), optional :: shadow
    real, dimension(ncol, nlay+1) :: a1, a2, a4, a5, a7, a8, a9, a10, a11, a12, a13, c1, c2
    real, dimension(ncol, nlay) :: a3, a6
    a1 = 0.; a2 = 0.; a3 = 0.; a4 = 0.; a5 = 0.; a6 = 0.; a7 = 0.; a8 = 0.; a9 = 0.; a10 = 0.
    a11 = 0.; a12 = 0.; a13 = 0.; c1 = 0.; c2 = 0.
    if (.not. present(shadow)) wrf_gpu_mode = GPU_RESIDENT
    icld = 2
    call rrtmg_sw_dispatch(ncol, nlay, icld, play, plev, tlay, tlev, tsfc, h2o, o3, co2, ch4, &
         n2o, o2, asdir, asdif, aldir, aldif, cosz, 1., 0, 1361., 2, 3, 1, cldf, tauc, ssac, asmc, &
         fsfc, ciwp, clwp, cswp, reic, relq, resn, taua, ssaa, asma, eca, a1, a2, a3, a4, a5, a6, &
         c1, c2, 0, a7, a8, a9, a10, a11, a12, a13, 0)
    wrf_gpu_mode = GPU_SHADOW
    o = 0.
    o(:,:,1) = a1; o(:,:,2) = a2; o(:,1:nlay,3) = a3; o(:,:,4) = a4; o(:,:,5) = a5
    o(:,1:nlay,6) = a6; o(:,:,7) = a7; o(:,:,8) = a8; o(:,:,9) = a9; o(:,:,10) = a10
    o(:,:,11) = a11; o(:,:,12) = a12; o(:,:,13) = a13
  end subroutine
end program test_rrtmg_sw

logical function wrf_dm_on_monitor()
  wrf_dm_on_monitor = .true.
end function
subroutine wrf_dm_bcast_bytes(a, n)
  integer :: a, n
end subroutine
subroutine wrf_dm_bcast_real(a, n)
  real :: a(*)
  integer :: n
end subroutine
subroutine wrf_dm_bcast_integer(a, n)
  integer :: a(*), n
end subroutine
subroutine wrf_error_fatal(s)
  character(len=*) :: s
  print *, s
  stop 1
end subroutine
subroutine get_unused_unit(u)
  integer :: u
  u = 77
end subroutine
