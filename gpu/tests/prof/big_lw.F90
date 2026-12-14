! Unit test: RRTMG LW (rrtmg_lw) HIP kernel vs the CPU Fortran, on synthetic columns.
! Six column types, each replicated NREP times with small temperature perturbations so the
! launch spans several blocks:
!   1 clear mid-latitude   2 liquid cloud (overcast, low)   3 ice cloud (overcast, high)
!   4 multi-layer partial cloud, McICA sub-columns from the real generator (mcica_subcol_lw,
!     run on the host as in RRTMG_LWRAD, so CPU and GPU see identical random numbers)
!   5 cold dry polar column     6 warm moist tropical column with snow
! Part A: CPU rrtmg_lw vs GPU (resident path of rrtmg_lw_dispatch), per-case max diffs.
! Part B: the shadow path of rrtmg_lw_dispatch (GPU+CPU+gpu_check2), counted by gpu_total_failures.
! Part C: McICA generator on the GPU (mcica_lw_dispatch) vs the per-column CPU generator
!   (mcica_subcol_lw, as RRTMG_LWRAD calls it with the kernel off) on random partial-cloud
!   columns, overlaps icld = 1..5 (idcor = 1, varying latitude): exact-match counts, then the
!   shadow path of mcica_lw_dispatch + rrtmg_lw_dispatch(mcica_dev) end to end.
! Needs RRTMG_LW_DATA in the working directory.
program test_rrtmg_lw
  use module_gpu_state
  use module_ra_rrtmg_lw, only: rrtmg_lwinit
  use rrtmg_lw_rad, only: rrtmg_lw
  use rrtmg_lw_gpu, only: rrtmg_lw_dispatch, mcica_lw_dispatch, mcica_decorr
  use mcica_subcol_gen_lw, only: mcica_subcol_lw
  use parrrtm, only: nbndlw, ngptlw
  implicit none
  integer, parameter :: nlay = 49, ncase = 6, nrep = 417, ncol = ncase*nrep
  real, dimension(ncol, nlay) :: play, tlay, h2o, o3, co2, ch4, n2o, o2, c11, c12, c22, ccl4, &
       reic, relq, resn, hr, hrc, hr_g, hrc_g
  real, dimension(ncol, nlay+1) :: plev, tlev, uflx, dflx, uflxc, dflxc, ucln, dcln, &
       uflx_g, dflx_g, uflxc_g, dflxc_g, ucln_g, dcln_g
  real :: tsfc(ncol), emis(ncol, nbndlw), taua(ncol, nlay, nbndlw)
  real, dimension(ngptlw, ncol, nlay) :: cldf, tauc, ciwp, clwp, cswp
  ! single-column McICA work arrays
  real, dimension(1, nlay) :: p1, h1, cf1, ci1, cl1, cs1, ri1, rl1, rs1, rio, rlo, rso
  real :: tc1(nbndlw, 1, nlay), cfo(ngptlw, 1, nlay), cio(ngptlw, 1, nlay), clo(ngptlw, 1, nlay), &
          cso(ngptlw, 1, nlay), tco(ngptlw, 1, nlay)
  integer :: ic, k, icase, rep, icld, icld2, irng, nfail, nbad, nmis(5)
  ! Part C (McICA) arrays
  real, dimension(ncol, nlay) :: pc, cfc, cic, clc, csc, hc
  real :: tcc(nbndlw, ncol, nlay), decc(ncol), latc(ncol), rr(ncol, nlay)
  real, dimension(ngptlw, ncol, nlay) :: rcf, rci, rcl, rcs, rtc, gcf, gci, gcl, gcs, gtc
  real :: ps, ptop, z, tsurf, q0, dmax(8), fmax(8), rel
  character(len=8), parameter :: fname(8) = [character(len=8) :: 'uflx', 'dflx', 'hr', 'uflxc', &
                                             'dflxc', 'hrc', 'uflxcln', 'dflxcln']

  call wrf_gpu_init(0)
  if (wrf_gpu_mode /= GPU_SHADOW) stop 2
  call rrtmg_lwinit(5000., .true., 1, 2, 1, 2, 1, nlay+1, 1, 2, 1, 2, 1, nlay+1, 1, 1, 1, 1, 1, nlay)

  play = 0.; tlay = 0.; h2o = 0.; o3 = 0.; co2 = 0.; ch4 = 0.; n2o = 0.; o2 = 0.; c11 = 0.
  c12 = 0.; c22 = 0.; ccl4 = 0.; reic = 0.; relq = 0.; resn = 0.; plev = 0.; tlev = 0.
  tsfc = 0.; emis = 0.; taua = 0.; cldf = 0.; tauc = 0.; ciwp = 0.; clwp = 0.; cswp = 0.
  ps = 1000.; ptop = 50.
  do icase = 1, ncase
    do rep = 1, nrep
      ic = (icase-1)*nrep + rep
      select case (icase)
      case (5); tsurf = 245.; q0 = 1.e-3
      case (6); tsurf = 302.; q0 = 3.e-2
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
        c11(ic, k) = 0.251e-9; c12(ic, k) = 0.538e-9; c22(ic, k) = 0.169e-9; ccl4(ic, k) = 0.093e-9
        reic(ic, k) = 5.; relq(ic, k) = 5.; resn(ic, k) = 10.
      end do
      tsfc(ic) = tsurf + 1.
      emis(ic, :) = 0.98
      select case (icase)
      case (2)
        cldf(:, ic, 5:8) = 1.; clwp(:, ic, 5:8) = 60.; relq(ic, 5:8) = 10.
      case (3)
        cldf(:, ic, 20:24) = 1.; ciwp(:, ic, 20:24) = 25.; reic(ic, 20:24) = 40.
      case (6)
        cldf(:, ic, 12:16) = 1.; cswp(:, ic, 12:16) = 30.; resn(ic, 12:16) = 300.
        clwp(:, ic, 3:6) = 80.; cldf(:, ic, 3:6) = 1.; relq(ic, 3:6) = 12.
      case (4)   ! partial clouds through the McICA generator (maximum-random overlap)
        p1(1, :) = play(ic, :)
        do k = 1, nlay
          h1(1, k) = 7000.*log(ps/play(ic, k))
        end do
        cf1 = 0.; ci1 = 0.; cl1 = 0.; cs1 = 0.; tc1 = 0.
        ri1(1, :) = 5.; rl1(1, :) = 5.; rs1(1, :) = 10.
        cf1(1, 4:7) = 0.6; cl1(1, 4:7) = 40.; rl1(1, 4:7) = 9.
        cf1(1, 18:23) = 0.4; ci1(1, 18:23) = 15.; ri1(1, 18:23) = 30.
        cf1(1, 26:28) = 0.8; ci1(1, 26:28) = 5.; ri1(1, 26:28) = 50.
        icld2 = 2; irng = 0
        call mcica_subcol_lw(1, 1, nlay, icld2, 150, irng, p1, cf1, ci1, cl1, cs1, ri1, rl1, rs1, &
                             tc1, h1, 0, 180, 45., cfo, cio, clo, cso, rio, rlo, rso, tco)
        cldf(:, ic, :) = cfo(:, 1, :); ciwp(:, ic, :) = cio(:, 1, :); clwp(:, ic, :) = clo(:, 1, :)
        cswp(:, ic, :) = cso(:, 1, :); tauc(:, ic, :) = tco(:, 1, :)
        reic(ic, :) = rio(1, :); relq(ic, :) = rlo(1, :); resn(ic, :) = rso(1, :)
      end select
    end do
  end do

  ! ---- Part A: CPU reference, then the GPU via the resident path (GPU only, outputs downloaded)
  call zero_out()
  icld = 2
  call rrtmg_lw(ncol, nlay, icld, play, plev, tlay, tlev, tsfc, h2o, o3, co2, ch4, n2o, o2, &
       c11, c12, c22, ccl4, emis, 2, 3, 1, cldf, tauc, ciwp, clwp, cswp, reic, relq, resn, taua, &
       uflx, dflx, hr, uflxc, dflxc, hrc, ucln, dcln, 0)
  uflx_g = 0.; dflx_g = 0.; hr_g = 0.; uflxc_g = 0.; dflxc_g = 0.; hrc_g = 0.; ucln_g = 0.; dcln_g = 0.
  wrf_gpu_mode = GPU_RESIDENT
  icld = 2
  call rrtmg_lw_dispatch(ncol, nlay, icld, play, plev, tlay, tlev, tsfc, h2o, o3, co2, ch4, n2o, &
       o2, c11, c12, c22, ccl4, emis, 2, 3, 1, cldf, tauc, ciwp, clwp, cswp, reic, relq, resn, &
       taua, uflx_g, dflx_g, hr_g, uflxc_g, dflxc_g, hrc_g, ucln_g, dcln_g, 0)
  wrf_gpu_mode = GPU_SHADOW
  nbad = 0
  write (*, '(A)') 'case  field     max|cpu-gpu|   max|cpu|     rel'
  do icase = 1, ncase
    dmax = 0.; fmax = 0.
    do rep = 1, nrep
      ic = (icase-1)*nrep + rep
      call acc(1, uflx(ic, :), uflx_g(ic, :)); call acc(2, dflx(ic, :), dflx_g(ic, :))
      call acc(3, hr(ic, :), hr_g(ic, :)); call acc(4, uflxc(ic, :), uflxc_g(ic, :))
      call acc(5, dflxc(ic, :), dflxc_g(ic, :)); call acc(6, hrc(ic, :), hrc_g(ic, :))
    end do
    do k = 1, 6
      rel = dmax(k)/max(fmax(k), tiny(1.))
      write (*, '(I4,2X,A8,3ES13.4)') icase, fname(k), dmax(k), fmax(k), rel
      if (rel > 1.e-4) nbad = nbad + 1
    end do
  end do
  if (getenv_set('LW_DUMP')) then
    do k = 1, nlay+1
      write (*, '(A,I3,4ES14.6)') 'dump k', k, uflx(1,k), uflx_g(1,k), dflx(1,k), dflx_g(1,k)
    end do
  end if
  flush(6)
  write (*, '(A,F10.3,A,F10.3)') 'sanity: case1 OLR=', uflx(1, nlay+1), '  surface down=', dflx(1, 1)

  ! ---- Part B: shadow path of the dispatcher (GPU and CPU, compared by gpu_check2)
  call zero_out()
  icld = 2
  call rrtmg_lw_dispatch(ncol, nlay, icld, play, plev, tlay, tlev, tsfc, h2o, o3, co2, ch4, n2o, &
       o2, c11, c12, c22, ccl4, emis, 2, 3, 1, cldf, tauc, ciwp, clwp, cswp, reic, relq, resn, &
       taua, uflx, dflx, hr, uflxc, dflxc, hrc, ucln, dcln, 0)
  write (*,*) 'part B done'; flush(6)

  ! ---- Part C: McICA on the GPU
  call random_seed(put=[(777+k, k=1,64)])
  do ic = 1, ncol
    pc(ic, :) = play(ic, :) + 1.e-3*real(mod(ic*7919, 1000))     ! distinct kissvec seeds
    latc(ic) = -80. + 160.*real(ic-1)/real(ncol-1)
    do k = 1, nlay
      hc(ic, k) = 7000.*log(ps/pc(ic, k))
    end do
  end do
  call random_number(rr); cfc = merge(rr, 0., rr > 0.45)           ! partial clouds, gaps
  cfc(:, 1:2) = 0.; cfc(1:ncol:5, :) = merge(1., cfc(1:ncol:5, :), cfc(1:ncol:5, :) > 0.)
  cfc(ncol, :) = 1.e-25                                              ! below cldmin
  call random_number(rr); clc = merge(80.*rr, 0., cfc > 0. .and. hc < 4000.)
  call random_number(rr); cic = merge(30.*rr, 0., cfc > 0. .and. hc > 5000.)
  call random_number(rr); csc = merge(20.*rr, 0., cfc > 0.)
  call random_number(tcc); tcc = 5.*tcc
  nmis = 0
  write (*, '(A)') 'mcica icld  mismatches(cldf,ciwp,clwp,cswp,tauc)'
  do icld2 = 1, 5
    do ic = 1, ncol
      decc(ic) = mcica_decorr(1, 200, latc(ic))
      p1(1, :) = pc(ic, :); h1(1, :) = hc(ic, :); cf1(1, :) = cfc(ic, :); ci1(1, :) = cic(ic, :)
      cl1(1, :) = clc(ic, :); cs1(1, :) = csc(ic, :); tc1(:, 1, :) = tcc(:, ic, :)
      ri1 = 20.; rl1 = 10.; rs1 = 100.; irng = 0
      call mcica_subcol_lw(1, 1, nlay, icld2, 150, irng, p1, cf1, ci1, cl1, cs1, ri1, rl1, rs1, &
                           tc1, h1, 1, 200, latc(ic), cfo, cio, clo, cso, rio, rlo, rso, tco)
      rcf(:, ic, :) = cfo(:, 1, :); rci(:, ic, :) = cio(:, 1, :); rcl(:, ic, :) = clo(:, 1, :)
      rcs(:, ic, :) = cso(:, 1, :); rtc(:, ic, :) = tco(:, 1, :)
    end do
    gcf = -1.; gci = -1.; gcl = -1.; gcs = -1.; gtc = -1.
    wrf_gpu_mode = GPU_RESIDENT
    call mcica_lw_dispatch(ncol, nlay, icld2, 150, pc, cfc, cic, clc, csc, tcc, hc, decc, &
                           gcf, gci, gcl, gcs, gtc)
    call gpu_out_r(gcf, size(gcf)); call gpu_out_r(gci, size(gci)); call gpu_out_r(gcl, size(gcl))
    call gpu_out_r(gcs, size(gcs)); call gpu_out_r(gtc, size(gtc)); call gpu_sync
    call gpu_forget_r(gcf, size(gcf)); call gpu_forget_r(gci, size(gci))
    call gpu_forget_r(gcl, size(gcl)); call gpu_forget_r(gcs, size(gcs))
    call gpu_forget_r(gtc, size(gtc))
    wrf_gpu_mode = GPU_SHADOW
    write (*, '(I6,I5,5I9,A,F6.3)') icld2, icld2, count(gcf /= rcf), count(gci /= rci), &
         count(gcl /= rcl), count(gcs /= rcs), count(gtc /= rtc), '   cloudy frac ', &
         real(count(rcf > 0.))/real(size(rcf))
    nmis(icld2) = count(gcf /= rcf) + count(gci /= rci) + count(gcl /= rcl) + &
                  count(gcs /= rcs) + count(gtc /= rtc)
    ! shadow path end to end: generator (GPU + CPU check), then rrtmg_lw on the device sub-columns
    call mcica_lw_dispatch(ncol, nlay, icld2, 150, pc, cfc, cic, clc, csc, tcc, hc, decc, &
                           gcf, gci, gcl, gcs, gtc)
    call zero_out()
    icld = icld2; reic = 20.; relq = 10.; resn = 100.
    call rrtmg_lw_dispatch(ncol, nlay, icld, pc, plev, tlay, tlev, tsfc, h2o, o3, co2, ch4, n2o, &
         o2, c11, c12, c22, ccl4, emis, 2, 3, 1, gcf, gtc, gci, gcl, gcs, reic, relq, resn, &
         taua, uflx, dflx, hr, uflxc, dflxc, hrc, ucln, dcln, 0, mcica_dev=.true.)
  end do
  call gpu_total_failures(nfail)
  write (*, '(A,I0,A,I0,A,I0)') 'part A cases over 1e-4: ', nbad, '   shadow failures: ', nfail, &
       '   mcica mismatches: ', sum(nmis)
  if (nfail > 0 .or. nbad > 0 .or. sum(nmis) > 0) stop 1
  write (*, '(A)') 'test_rrtmg_lw PASS'
contains
  logical function getenv_set(n)
    character(len=*), intent(in) :: n
    integer :: l
    call get_environment_variable(n, length=l)
    getenv_set = l > 0
  end function
  subroutine zero_out()
    uflx = 0.; dflx = 0.; hr = 0.; uflxc = 0.; dflxc = 0.; hrc = 0.; ucln = 0.; dcln = 0.
  end subroutine
  subroutine acc(i, c, g)
    integer, intent(in) :: i
    real, intent(in) :: c(:), g(:)
    dmax(i) = max(dmax(i), maxval(abs(c-g)))
    fmax(i) = max(fmax(i), maxval(abs(c)))
  end subroutine
end program test_rrtmg_lw

! WRF framework stand-ins used by rrtmg_lwlookuptable / lw_kgbNN (single task)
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
