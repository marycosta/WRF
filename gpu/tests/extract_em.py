#!/usr/bin/env python3
"""Extract selected routines (generated dispatcher + NAME_cpu) from dyn_em/module_em.F into a
small module (module_em_test) that compiles against the test stubs (module_em itself USEs
module_dm, module_domain, module_ieva_em, ...). Usage: extract_em.py <module_em.F> <out.F> names..."""
import re, sys
src, out, names = sys.argv[1], sys.argv[2], sys.argv[3:]
L = open(src).read().split('\n')
body = []
for n in names:
    b = '!=== BEGIN GPU DISPATCH %s ' % n
    i0 = next(i for i, l in enumerate(L) if l.startswith(b))
    i1 = next(i for i, l in enumerate(L) if l.startswith('!=== END GPU DISPATCH %s ' % n))
    body += L[i0:i1 + 1]
    c0 = next(i for i, l in enumerate(L) if re.match(r'^\s*SUBROUTINE\s+%s_cpu\s*\(' % n, l, re.I))
    c1 = next(i for i, l in enumerate(L) if i > c0 and re.match(r'^\s*END\s+SUBROUTINE\s+%s_cpu\b' % n, l, re.I))
    body += L[c0:c1 + 1]
with open(out, 'w') as f:
    f.write('MODULE module_em_test\n   USE module_configure, ONLY : grid_config_rec_type\n'
            '   USE module_state_description, ONLY : param_first_scalar, p_qv, p_qc, p_qr, p_qi, p_qs, p_qg\n'
            '   USE module_model_constants\nCONTAINS\n')
    if any('iau_coef' in l for l in body):   # IAU weight (module_em internal), never reached in tests
        body += ['REAL FUNCTION iau_coef(a, b, c)', '  REAL :: a, b', '  INTEGER :: c',
                 '  iau_coef = 0.', 'END FUNCTION iau_coef']
    f.write('\n'.join(body) + '\nEND MODULE module_em_test\n')
