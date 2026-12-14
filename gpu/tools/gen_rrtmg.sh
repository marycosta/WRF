#!/bin/bash
# Regenerate the translated RRTMG device code from the Fortran (run from the WRF-hip root).
set -e
python3 gpu/tools/f2hip.py phys/module_ra_rrtmg_lw.F --defines EM_CORE=1 WRF_CHEM=0 HWRF=0 \
  --prefix lw --top rrtmg_lw --out gpu/rrtmg_lw_gen.inc --upload gpu/rrtmg_lw_upload.inc
python3 gpu/tools/f2hip.py phys/module_ra_rrtmg_sw.F --defines EM_CORE=1 WRF_CHEM=0 HWRF=0 \
  --prefix sw --top rrtmg_sw --out gpu/rrtmg_sw_gen.inc --upload gpu/rrtmg_sw_upload.inc
python3 gpu/tools/gen_rrtmg_band.py   # per-band / per-g-point / per-layer variants (rrtmg_*_band.inc)
