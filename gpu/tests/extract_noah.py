#!/usr/bin/env python3
"""Extract the Noah GPU pieces of phys/module_sf_noahdrv.F (module header USE of
module_sf_noahlsm, the packed-table data, noah_gpu_fill_tbl, the generated noah_lsm_tile
dispatcher and noah_lsm_tile_cpu) into module noah_test_drv, which compiles without the
urban/BEP/GFDL modules that module_sf_noahdrv USEs. Usage: extract_noah.py <in.F> <out.F>"""
import re, sys
src, out = sys.argv[1], sys.argv[2]
L = open(src).read().split('\n')
# USE module_sf_noahlsm ... (continuation lines)
u0 = next(i for i, l in enumerate(L) if re.match(r'^\s*USE module_sf_noahlsm,', l))
u1 = u0
while L[u1].rstrip().endswith('&'):
    u1 += 1
d0 = next(i for i, l in enumerate(L) if 'INTEGER, PARAMETER :: NOAH_GPU_NTBL' in l)
c0 = next(i for i, l in enumerate(L) if re.match(r'^\s*SUBROUTINE noah_gpu_fill_tbl', l))
c1 = next(i for i, l in enumerate(L) if re.match(r'^\s*END SUBROUTINE noah_lsm_tile_cpu', l))
with open(out, 'w') as f:
    f.write('MODULE noah_test_drv\n')
    f.write('\n'.join(L[u0:u1 + 1]) + '\n')
    f.write('  USE module_sf_noahlsm_glacial_only, only: sflx_glacial\n  use module_wrf_error\n')
    f.write('#define FATAL_ERROR(M) call wrf_error_fatal( M )\n')
    f.write('\n'.join(L[d0:d0 + 2]) + '\nCONTAINS\n')
    f.write('\n'.join(L[c0:c1 + 1]) + '\nEND MODULE noah_test_drv\n')
