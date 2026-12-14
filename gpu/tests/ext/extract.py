#!/usr/bin/env python3
"""extract.py SRC OUT MODNAME HEADERFILE routine... : copy SUBROUTINE blocks (by name, case-
insensitive) from a pristine WRF source into a test module (reference CPU implementation)."""
import re, sys
src, out, mod, hdr, *names = sys.argv[1:]
text = open(src).read().split('\n')
body = []
for n in names:
    beg = re.compile(r'^\s*(SUBROUTINE|(REAL\s+)?FUNCTION)\s+%s\s*\(' % n, re.I)
    end = re.compile(r'^\s*END\s+(SUBROUTINE\s+%s\b|FUNCTION\b)' % n, re.I)
    s = next(i for i, l in enumerate(text) if beg.match(l))
    e = next(i for i in range(s, len(text)) if end.match(text[i]))
    body += text[s:e + 1] + ['']
with open(out, 'w') as f:
    f.write('MODULE %s\n' % mod + open(hdr).read() + 'CONTAINS\n' + '\n'.join(body) +
            '\nEND MODULE %s\n' % mod)
