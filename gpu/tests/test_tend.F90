! Unit test for the large-step tendency ports (dyn_em/module_big_step_utilities_em.F):
! rhs_ph, w_damp, curvature, rk_rayleigh_damp. Shadow mode for all arrays; w_damp's device
! CFL reductions (max_vert_cfl, max_horiz_cfl, count, location) are checked in resident mode
! against values recomputed here.
program test_tend
  use module_configure
  use module_gpu_state
  use module_big_step_utilities_em
  implicit none
  interface
    subroutine w_damp_hip_stats(some1, maxi, maxj, maxk, maxdub, max_vert_cfl, maxdeta) &
               bind(c, name='w_damp_hip_stats')
      integer :: some1, maxi, maxj, maxk
      real :: maxdub, max_vert_cfl, maxdeta
    end subroutine
  end interface
  integer, parameter :: ids=1, ide=44, jds=1, jde=38, kds=1, kde=30
  integer :: ims, ime, jms, jme, kms, kme, its, ite, jts, jte, kts, kte
  integer :: ipatch, ibc, iz, inh, k, nfail, ilat, iord
  real, allocatable, dimension(:,:,:) :: u, v, w, ww, ph, ph_old, phb, ru, rv, rw, t, t_init, &
       pt, pt0, rut, rvt, rwt, ttf, rwa, rwb
  real, allocatable, dimension(:,:) :: mut, muu, muv, msf, msfi, xlat
  real, allocatable, dimension(:) :: c1h, c2h, c1f, c2f, fnm, fnp, rdnw, fzm, fzp, ub, vb, tb, zb
  type(grid_config_rec_type) :: cf
  real :: mvc_g, mhc_g, mvc_c, mhc_c, maxdub, maxcfl, maxdeta, vc, best
  integer :: some1, maxi, maxj, maxk, e_some1, e_i, e_j, e_k, i, j, saved
  logical :: ok_w

  call wrf_gpu_init(0)
  if (wrf_gpu_mode /= GPU_SHADOW) stop 2
  ok_w = .true.
  do ipatch = 1, 3
    select case (ipatch)
    case (1) ; its = ids ; ite = ide ; jts = jds ; jte = jde      ! whole domain
    case (2) ; its = 12  ; ite = 30  ; jts = 9   ; jte = 26       ! interior
    case (3) ; its = ids ; ite = 20  ; jts = jds ; jte = 17       ! south-west corner
    end select
    kts = kds ; kte = kde
    ims = its-5 ; ime = ite+5 ; jms = jts-5 ; jme = jte+5 ; kms = kds ; kme = kde
    if (allocated(u)) deallocate(u, v, w, ww, ph, ph_old, phb, ru, rv, rw, t, t_init, pt, pt0, rut, rvt, &
        rwt, ttf, rwa, rwb, mut, muu, muv, msf, msfi, xlat, c1h, c2h, c1f, c2f, fnm, fnp, rdnw, fzm, fzp, &
        ub, vb, tb, zb)
    allocate(u(ims:ime,kms:kme,jms:jme))
    allocate(v, w, ww, ph, ph_old, phb, ru, rv, rw, t, t_init, pt, pt0, rut, rvt, rwt, ttf, rwa, rwb, mold=u)
    v = 0. ; w = 0. ; ww = 0. ; ph = 0. ; ph_old = 0. ; phb = 0. ; ru = 0. ; rv = 0. ; rw = 0. ; t = 0. ; t_init = 0. ; pt = 0. ; pt0 = 0. ; rut = 0. ; rvt = 0. ; rwt = 0. ; ttf = 0. ; rwa = 0. ; rwb = 0.
    allocate(mut(ims:ime,jms:jme)) ; allocate(muu, muv, msf, msfi, xlat, mold=mut)
    mut = 0. ; muu = 0. ; muv = 0. ; msf = 0. ; msfi = 0. ; xlat = 0.
    allocate(c1h(kms:kme)) ; allocate(c2h, c1f, c2f, fnm, fnp, rdnw, fzm, fzp, ub, vb, tb, zb, mold=c1h)
    c1h = 0. ; c2h = 0. ; c1f = 0. ; c2f = 0. ; fnm = 0. ; fnp = 0. ; rdnw = 0. ; fzm = 0. ; fzp = 0. ; ub = 0. ; vb = 0. ; tb = 0. ; zb = 0.
    call rnd3(u, 0., 20.) ; call rnd3(v, 0., 20.) ; call rnd3(w, 0., 1.) ; call rnd3(ww, 0., 200.)
    call rnd3(ru, 0., 2.e6) ; call rnd3(rv, 0., 2.e6) ; call rnd3(rw, 0., 1.e5)
    call rnd3(ph, 0., 5.) ; call rnd3(ph_old, 0., 5.) ; call rnd3(t, 10., 8.) ; t_init = t
    do k = kms, kme
      phb(:,k,:) = 9.81*1.6e4*real(k-1)/real(kde-1)
      c1h(k) = (1.-(real(k)-.5)/real(kde-1))**1.5 ; c2h(k) = (1.-c1h(k))*9.5e4
      c1f(k) = (1.-real(k-1)/real(kde-1))**1.5 ; c2f(k) = (1.-c1f(k))*9.5e4
      rdnw(k) = -real(kde-1) ; fnm(k) = 0.5 ; fnp(k) = 0.5 ; fzm(k) = 0.5 ; fzp(k) = 0.5
      zb(k) = 1.6e4*(real(k)-.5)/real(kde-1)
      ub(k) = 10. + 0.001*zb(k) ; vb(k) = -5. + 0.0005*zb(k) ; tb(k) = 300. + 0.004*zb(k)
    end do
    ! a few strong vertical-velocity spikes so that v_cfl > 2 somewhere
    ww(its+3,5,jts+2) = 2000. ; ww(its+5,10,jts+4) = -2500.
    call rnd2(mut, 9.e4, 3.e3) ; call rnd2(muu, 9.e4, 3.e3) ; call rnd2(muv, 9.e4, 3.e3)
    call rnd2(msf, 1., .05) ; msfi = 1./msf ; call rnd2(xlat, 30., 30.)
    do ibc = 0, 3
      cf%open_xs = (ibc == 0) ; cf%open_xe = (ibc == 0)
      cf%open_ys = (ibc == 0 .or. ibc == 3) ; cf%open_ye = (ibc == 0 .or. ibc == 3)
      cf%specified = (ibc == 1 .or. ibc == 2) ; cf%periodic_x = (ibc >= 2)
      ! ---- rhs_ph: phi_adv_z 1/2 x nonhydro T/F x order 5 (GPU) / 3 (CPU fallback) ----
      do iord = 1, 2
      do iz = 1, 2
      do inh = 0, 1
        cf%h_sca_adv_order = merge(5, 3, iord == 1) ; cf%phi_adv_z = iz
        call rnd3(pt, 0., 1.)
        call rhs_ph(pt, u, v, ww, ph, ph_old, phb, w, mut, muu, muv, c1f, c2f, fnm, fnp, rdnw, &
                    1.4, -0.4, 1./3000., 1./3000., msf, msf, msf, msfi, msf, msf, msf, inh == 1, cf, &
                    ids,ide, jds,jde, kds,kde, ims,ime, jms,jme, kms,kme, its,ite, jts,jte, kts,kte)
      end do
      end do
      end do
      cf%h_sca_adv_order = 5
      ! ---- curvature: normal and lat-lon (map_proj 6) ----
      do ilat = 0, 1
        cf%map_proj = merge(6, 1, ilat == 1)
        call rnd3(rut, 0., 1.e-2) ; call rnd3(rvt, 0., 1.e-2) ; call rnd3(rwt, 0., 1.e-2)
        call curvature(ru, rv, rw, u, v, w, rut, rvt, rwt, cf, msf, msf, msf, msf, msf, msf, xlat, &
                       fzm, fzp, 1./3000., 1./3000., &
                       ids,ide, jds,jde, kds,kde, ims,ime, jms,jme, kms,kme, its,ite, jts,jte, kts,kte)
      end do
      cf%map_proj = 1
    end do
    cf%open_xs = .false. ; cf%open_xe = .false. ; cf%open_ys = .false. ; cf%open_ye = .false.
    cf%specified = .true. ; cf%periodic_x = .false.
    ! ---- w_damp (shadow): w_damping 0/1, zadvect_implicit 0/1 ----
    cf%w_crit_cfl = 1.2
    do iz = 0, 3
      cf%w_damping = mod(iz,2) ; cf%zadvect_implicit = iz/2
      call rnd3(rwa, 0., 1.e-2)
      call w_damp(rwa, mvc_g, mhc_g, u, v, ww, w, mut, c1f, c2f, rdnw, 1./3000., 1./3000., &
                  msf, msf, msf, msf, 20., cf, &
                  ids,ide, jds,jde, kds,kde, ims,ime, jms,jme, kms,kme, its,ite, jts,jte, kts,kte)
    end do
    ! ---- w_damp reductions: resident GPU path vs CPU path ----
    cf%w_damping = 1 ; cf%zadvect_implicit = 0
    call rnd3(rwa, 0., 1.e-2) ; rwb = rwa
    saved = wrf_gpu_mode
    wrf_gpu_mode = GPU_RESIDENT
    call w_damp(rwa, mvc_g, mhc_g, u, v, ww, w, mut, c1f, c2f, rdnw, 1./3000., 1./3000., &
                msf, msf, msf, msf, 20., cf, &
                ids,ide, jds,jde, kds,kde, ims,ime, jms,jme, kms,kme, its,ite, jts,jte, kts,kte)
    call w_damp_hip_stats(some1, maxi, maxj, maxk, maxdub, maxcfl, maxdeta)
    wrf_gpu_mode = GPU_OFF
    call w_damp(rwb, mvc_c, mhc_c, u, v, ww, w, mut, c1f, c2f, rdnw, 1./3000., 1./3000., &
                msf, msf, msf, msf, 20., cf, &
                ids,ide, jds,jde, kds,kde, ims,ime, jms,jme, kms,kme, its,ite, jts,jte, kts,kte)
    wrf_gpu_mode = saved
    ! expected count and first-max location (same formula and (j,k,i) loop order as w_damp)
    e_some1 = 0 ; best = 0. ; e_i = -1 ; e_j = -1 ; e_k = -1
    do j = jts, min(jte,jde-1)
      do k = 2, kde-1
        do i = its, min(ite,ide-1)
          vc = abs(ww(i,k,j)/(c1f(k)*mut(i,j)+c2f(k))*rdnw(k)*20.)
          if (vc > best) then
            best = vc ; e_i = i ; e_j = j ; e_k = k
          end if
          if (vc > 2.) e_some1 = e_some1 + 1
        end do
      end do
    end do
    print '(a,i2,a,2es14.6,a,2es14.6)', ' w_damp patch', ipatch, ' max_vert_cfl gpu/cpu', mvc_g, mvc_c, &
          '  max_horiz_cfl gpu/cpu', mhc_g, mhc_c
    print '(a,4i6,a,4i6)', '   gpu count,i,j,k', some1, maxi, maxj, maxk, '   expected', e_some1, e_i, e_j, e_k
    print '(a,2f9.3,a,2f9.3)', '   gpu maxdub,maxdeta', maxdub, maxdeta, '   expected', w(e_i,e_k,e_j), -1./rdnw(e_k)
    if (mvc_g /= mvc_c .or. mhc_g /= mhc_c .or. some1 /= e_some1 .or. maxi /= e_i .or. maxj /= e_j &
        .or. maxk /= e_k .or. maxdub /= w(e_i,e_k,e_j) .or. maxval(abs(rwa-rwb)) /= 0.) then
      print *, '   W_DAMP RESIDENT MISMATCH, max |rw diff| =', maxval(abs(rwa-rwb))
      ok_w = .false.
    end if
    ! ---- rk_rayleigh_damp ----
    call rnd3(rut, 0., 1.e-2) ; call rnd3(rvt, 0., 1.e-2) ; call rnd3(rwt, 0., 1.e-2) ; call rnd3(ttf, 0., 1.e-2)
    call rk_rayleigh_damp(rut, rvt, rwt, ttf, u, v, w, t, t_init, c1h, c2h, c1f, c2f, mut, muu, muv, &
                          ph, phb, ub, vb, tb, zb, 0.2, 5000., &
                          ids,ide, jds,jde, kds,kde, ims,ime, jms,jme, kms,kme, its,ite, jts,jte, kts,kte)
  end do
  call wrf_gpu_finalize
  call gpu_total_failures(nfail)
  if (.not. ok_w) nfail = nfail + 1
  if (nfail > 0) stop 1
contains
  subroutine rnd3(x, base, amp)
    real, intent(out) :: x(:,:,:)
    real, intent(in) :: base, amp
    call random_number(x) ; x = base + amp*(2.*x-1.)
  end subroutine
  subroutine rnd2(x, base, amp)
    real, intent(out) :: x(:,:)
    real, intent(in) :: base, amp
    call random_number(x) ; x = base + amp*(2.*x-1.)
  end subroutine
end program
