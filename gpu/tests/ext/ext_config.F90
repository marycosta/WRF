! Minimal stand-in for module_configure / module_model_constants used by the extracted
! reference routines (only the fields they read).
MODULE ext_config
  IMPLICIT NONE
  TYPE grid_config_rec_type
    LOGICAL :: periodic_x=.false., periodic_y=.false., symmetric_xs=.false., symmetric_xe=.false.
    LOGICAL :: symmetric_ys=.false., symmetric_ye=.false., open_xs=.false., open_xe=.false.
    LOGICAL :: open_ys=.false., open_ye=.false., specified=.false., nested=.false., polar=.false.
    LOGICAL :: mix_full_fields=.false.
    INTEGER :: km_opt=2, diff_opt=2, sfs_opt=0, m_opt=0, isfflx=0, bl_pbl_physics=0
    INTEGER :: mix_isotropic=0
    REAL :: c_s=0.25, c_k=0.15, mix_upper_bound=0.1, tke_upper_bound=1000., tke_drag_coefficient=0., tke_heat_flux=0.
    REAL :: khdif=0., kvdif=0.
  END TYPE grid_config_rec_type
END MODULE ext_config
