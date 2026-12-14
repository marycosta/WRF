  subroutine run_ysu()
    real, dimension(ims:ime,kms:kme,jms:jme) :: rub, rvb, rthb, rqvb, rqcb, rqib, exh, exm, rthr, bep3
    real, dimension(ims:ime,jms:jme) :: hpbl, wstar, delta, uoce, voce, ctopo, ctopo2, frc
    integer, dimension(ims:ime,jms:jme) :: kpbl
    integer :: it, td, k
    real, dimension(ims:ime,kms:kme,jms:jme) :: qcsave
    rub = 0. ; rvb = 0. ; rthb = 0. ; rqvb = 0. ; rqcb = 0. ; rqib = 0. ; exh = 0. ; exm = 0.
    call random_number(rthr) ; rthr = -2.e-5*rthr ; bep3 = 0.
    hpbl = 0. ; wstar = 0. ; delta = 0. ; uoce = 0. ; voce = 0. ; ctopo = 1. ; ctopo2 = 1. ; frc = 0.
    kpbl = 0
    qi3d = 0.
    qcsave = qc3d
    do it = 1, 4
      td = merge(1, 0, it >= 3)
      if (it == 3) then   ! stratocumulus-topped columns: cloud deck in lowest third, strong LW cooling at top
        call random_number(rthr) ; rthr = -2.e-5*rthr
        do k = kts, kte
          if (k >= 2 .and. k <= max(3, kte/3)) then
            qc3d(ims:ime:2,k,:) = 4.e-4   ! every other column cloudy
            rthr(:,k,:) = -3.e-4
          end if
        end do
      end if
      call ysu(u3d, v3d, t3d, qv3d, qc3d, qi3d, p3d, p8w, pi3d, rub, rvb, rthb, rqvb, rqcb, rqib, &
               .true., .true., 1004.5, 9.81, 287./1004.5, 287., 287./9.81, 0.608, 0.622, 0.4, 2.5e6, 461.6, &
               dz8w, psfc, znt, ust, hpbl, fm, fh, xland, hfx, qfx, wspd, br, merge(60., 15., it == 1), &
               kpbl, exh, exm, wstar, delta, u10, v10, uoce, voce, rthr, td, ctopo, ctopo2, &
               0, .false., frc, bep3, bep3, bep3, bep3, bep3, bep3, bep3, bep3, bep3, bep3, bep3, bep3, &
               bep3, bep3, ids,ide, jds,jde, kds,kde, ims,ime, jms,jme, kms,kme, &
               its,ite, jts,jte, kts,kte, errmsg, errflg)
      if (it == 2 .or. it == 4) print '(a,i2,a,i4,a,f8.1,a,i3)', ' ysu topdown=', td, ' patch', ip, &
           ': max hpbl ', maxval(hpbl(its:ite,jts:jte)), '  kpbl>1 ', count(kpbl(its:ite,jts:jte) > 1)
    end do
    qc3d = qcsave
    print '(a,i4,a,f8.1,a,i3,a,i3)', ' ysu patch', ip, ': max hpbl ', maxval(hpbl(its:ite,jts:jte)), &
         '  max kpbl ', maxval(kpbl(its:ite,jts:jte)), '  points with kpbl>1 ', count(kpbl(its:ite,jts:jte) > 1)
  end subroutine run_ysu
