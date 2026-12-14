! helpers shared by mcica_lw_dispatch / mcica_sw_dispatch (included in their contains)
        subroutine gin(a)
          real, intent(in), target, contiguous :: a(..)
          real, pointer :: p(:)
          call c_f_pointer(c_loc(a), p, [size(a)])
          call gpu_in_r(p, size(a), 'mcica_arg')
        end subroutine
        subroutine gmap(a)
          real, intent(in), target, contiguous :: a(..)
          real, pointer :: p(:)
          call c_f_pointer(c_loc(a), p, [size(a)])
          call gpu_map_r(p, size(a), 'mcica_out')
        end subroutine
        subroutine fg(a)
          real, intent(in), target, contiguous :: a(..)
          real, pointer :: p(:)
          call c_f_pointer(c_loc(a), p, [size(a)])
          call gpu_forget_r(p, size(a))
        end subroutine
        subroutine chk3(kn, nm, a)
          character(len=*), intent(in) :: kn, nm
          real, intent(in), target, contiguous :: a(:,:,:)
          real, pointer :: p(:,:)
          call c_f_pointer(c_loc(a), p, [size(a,1), size(a,2)*size(a,3)])
          call gpu_check2(kn, nm, p, 1, size(p,1), 1, size(p,2), 1, size(p,1), 1, size(p,2))
        end subroutine
