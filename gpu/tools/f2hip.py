#!/usr/bin/env python3
"""f2hip.py -- mechanical Fortran -> HIP device-code translator for column physics.

Written for RRTMG (phys/module_ra_rrtmg_lw.F, _sw.F): a restricted Fortran subset of
modules with table data, subroutines with explicit/assumed-shape dummies, DO/IF/GOTO,
scalar arithmetic and the usual intrinsics. Every translated subroutine becomes a
__device__ function; arrays are passed as FA<T,R> descriptors (pointer, lower bounds,
extents, element stride) so per-column scratch can be interleaved across threads
(stride = number of columns) and kernel arguments laid out as (ncol, ...) need no copy.
Module arrays (k-distribution tables etc.) become __device__ pointers filled once from the
host copies (see the generated upload list).

Usage: f2hip.py SOURCE.F --prefix lw --top rrtmg_lw_cpu --out gpu/rrtmg_lw_gen.inc \
         --fortran-upload gpu/rrtmg_lw_upload.inc --defines ...
"""
import re, sys, argparse, subprocess, math

# ----------------------------------------------------------------------------- source --
def preprocess(path, defines):
    cmd = ['/lib/cpp', '-P', '-nostdinc', '-traditional-cpp'] + ['-D' + d for d in defines] + [path]
    return subprocess.run(cmd, check=True, capture_output=True, text=True).stdout

def strip_comment(line):
    out, q = [], None
    for c in line:
        if q:
            out.append(c)
            if c == q: q = None
        elif c in "'\"":
            q = c; out.append(c)
        elif c == '!':
            break
        else:
            out.append(c)
    return ''.join(out).rstrip()

def logical_lines(text):
    """Join free-form continuations; returns list of (label, stmt) with original case."""
    res, buf = [], ''
    for raw in text.split('\n'):
        l = strip_comment(raw.replace('\t', ' '))
        if not l.strip():
            continue
        s = l.strip()
        if buf:
            if s.startswith('&'): s = s[1:]
            buf += ' ' + s
        else:
            buf = s
        if buf.endswith('&'):
            buf = buf[:-1]
            continue
        st = buf.strip(); buf = ''
        lab = None
        m = re.match(r'^(\d+)\s+(.*)$', st)
        if m: lab, st = m.group(1), m.group(2)
        # split ';' (not inside parens/strings) -- rare
        res.append((lab, st))
    return res

# -------------------------------------------------------------------------- tokens/expr --
TOK = re.compile(r"""
 (?P<num>(\d+\.(?!(and|or|not|eq|ne|lt|le|gt|ge|eqv|neqv|true|false)\.)\d*|\.\d+|\d+)([edED][+-]?\d+)?(_\w+)?)
|(?P<lop>\.(and|or|not|eq|ne|lt|le|gt|ge|eqv|neqv|true|false)\.)
|(?P<name>[A-Za-z_]\w*)
|(?P<op>\*\*|==|/=|<=|>=|//|[-+*/(),<>=:%])
|(?P<str>'[^']*'|"[^"]*")
|(?P<ws>\s+)
""", re.X | re.I)

def tokenize(s):
    toks, pos = [], 0
    while pos < len(s):
        m = TOK.match(s, pos)
        if not m: raise SyntaxError('bad token at %r' % s[pos:])
        pos = m.end()
        k = m.lastgroup
        if k == 'ws': continue
        v = m.group(k)
        if k == 'lop': v = v.lower()
        if k == 'name': v = v.lower()
        toks.append((k, v))
    toks.append(('end', None))
    return toks

class P:
    """Pratt parser producing tuples: ('num',txt,isreal) ('name',n) ('call',n,[args]) ('un',op,e) ('bin',op,a,b)
    ('range',lo,hi) for a(:)/a(1:n) subscripts."""
    BIN = {'.eqv.': 1, '.neqv.': 1, '.or.': 2, '.and.': 3,
           '.eq.': 5, '.ne.': 5, '.lt.': 5, '.le.': 5, '.gt.': 5, '.ge.': 5,
           '==': 5, '/=': 5, '<': 5, '<=': 5, '>': 5, '>=': 5,
           '+': 7, '-': 7, '*': 8, '/': 8, '**': 10}
    def __init__(self, s):
        self.t = tokenize(s); self.i = 0
    def peek(self): return self.t[self.i]
    def nxt(self):
        x = self.t[self.i]; self.i += 1; return x
    def expect(self, v):
        k, x = self.nxt()
        if x != v: raise SyntaxError('expected %s got %s' % (v, x))
    def parse(self, rbp=0):
        k, v = self.nxt()
        if k == 'num':
            left = ('num', v)
        elif k == 'lop' and v in ('.true.', '.false.'):
            left = ('bool', v == '.true.')
        elif k == 'lop' and v == '.not.':
            left = ('un', '!', self.parse(4))
        elif k == 'op' and v in '-+':
            left = ('un', v, self.parse(9))      # unary minus binds looser than **
        elif k == 'op' and v == '(':
            e = self.parse(); self.expect(')'); left = ('paren', e)
        elif k == 'name':
            if self.peek()[1] == '(':
                self.nxt(); args = []
                if self.peek()[1] != ')':
                    while True:
                        args.append(self.arg())
                        if self.peek()[1] == ',': self.nxt(); continue
                        break
                self.expect(')')
                left = ('call', v, args)
            else:
                left = ('name', v)
        elif k == 'str':
            left = ('str', v)
        else:
            raise SyntaxError('unexpected %s %s' % (k, v))
        while True:
            k, v = self.peek()
            if v not in self.BIN: break
            lbp = self.BIN[v]
            if lbp <= rbp and not (v == '**' and lbp == rbp): break
            if lbp <= rbp: break
            self.nxt()
            right = self.parse(lbp - 1 if v == '**' else lbp)
            left = ('bin', v, left, right)
        return left
    def arg(self):
        # keyword arg (kind=rb) or range
        if self.peek()[0] == 'name' and self.t[self.i + 1][1] == '=' :
            n = self.nxt()[1]; self.nxt(); e = self.parse(); return ('kw', n, e)
        if self.peek()[1] == ':':
            self.nxt()
            hi = None if self.peek()[1] in (',', ')') else self.parse()
            return ('range', None, hi)
        e = self.parse()
        if self.peek()[1] == ':':
            self.nxt()
            hi = None if self.peek()[1] in (',', ')') else self.parse()
            return ('range', e, hi)
        return e

def parse_expr(s):
    p = P(s); e = p.parse()
    if p.peek()[0] != 'end': raise SyntaxError('trailing tokens in %r' % s)
    return e

# --------------------------------------------------------------------------- symbols --
class Var:
    def __init__(self, name, typ, dims=None, intent=None, param=None, kind=None, scope=None):
        self.name, self.typ, self.dims, self.intent, self.param = name, typ, dims, intent, param
        self.scope = scope       # 'local' 'dummy' 'module:<m>'
        self.data = None         # list of values from DATA / (/ /) for module arrays
        self.equiv = None        # (base_name, offset_expr) for equivalence

def split_top(s, sep=','):
    out, d, cur, q = [], 0, '', None
    for c in s:
        if q:
            cur += c
            if c == q: q = None
            continue
        if c in "'\"": q = c; cur += c; continue
        if c in '([': d += 1
        elif c in ')]': d -= 1
        if c == sep and d == 0:
            out.append(cur); cur = ''
        else:
            cur += c
    if cur.strip(): out.append(cur)
    return [x.strip() for x in out]

DECL = re.compile(r'^(real|integer|logical|character|double\s+precision)\b\s*(\([^)]*\)|\*\d+)?\s*((?:,\s*[a-z]+\s*(?:\([^)]*\))?\s*)*)::\s*(.*)$', re.I)
DECL_OLD = re.compile(r'^(real|integer|logical)\b\s*(\([^)]*\)|\*\d+)?\s+([a-z_].*)$', re.I)

def parse_dims(s):
    return [d.strip() for d in split_top(s)]

def parse_decl(st):
    m = DECL.match(st)
    if m:
        typ, attrs, rest = m.group(1).lower(), (m.group(3) or ''), m.group(4)
    else:
        m = DECL_OLD.match(st)
        if not m: return None
        typ, attrs, rest = m.group(1).lower(), '', m.group(3)
    if typ.startswith('double'): typ = 'real'
    attrs = attrs.lower()
    intent = None
    mi = re.search(r'intent\s*\(\s*(in|out|inout)\s*\)', attrs)
    if mi: intent = mi.group(1)
    dimattr = None
    md = re.search(r'dimension\s*\((.*)\)', attrs)
    if md: dimattr = parse_dims(md.group(1))
    isparam = 'parameter' in attrs
    out = []
    for item in split_top(rest):
        init = None
        if '=' in item and not item.strip().startswith('('):
            # name(dims) = value  (beware '=>' not used here)
            nm, init = item.split('=', 1)
            init = init.strip()
        else:
            nm = item
        nm = nm.strip()
        mm = re.match(r'^([a-z_]\w*)\s*(\((.*)\))?\s*(\*\s*\d+)?$', nm, re.I)
        if not mm: continue
        name = mm.group(1).lower()
        dims = parse_dims(mm.group(3)) if mm.group(2) else dimattr
        out.append((name, typ, dims, intent, isparam, init))
    return out

class Routine:
    def __init__(self, name, args, module, parent=None):
        self.name, self.args, self.module, self.parent = name, args, module, parent
        self.vars = {}          # name -> Var
        self.uses = []          # (module, {local: remote} or None)
        self.body = []          # (label, stmt)
        self.contains = []

class Module:
    def __init__(self, name):
        self.name = name
        self.vars = {}
        self.uses = []
        self.routines = {}
        self.equivs = []

def parse_use(st):
    m = re.match(r'^use\s+(\w+)\s*(,\s*only\s*:\s*(.*))?$', st, re.I)
    mod = m.group(1).lower()
    if not m.group(2): return (mod, None)
    mp = {}
    for it in split_top(m.group(3)):
        if '=>' in it:
            a, b = it.split('=>'); mp[a.strip().lower()] = b.strip().lower()
        else:
            mp[it.strip().lower()] = it.strip().lower()
    return (mod, mp)

def parse_source(lines):
    mods = {}
    cur_mod, stack = None, []
    for lab, st in lines:
        low = st.lower()
        if re.match(r'^module\s+\w+\s*$', low) and not low.startswith('module procedure'):
            cur_mod = Module(low.split()[1]); mods[cur_mod.name] = cur_mod; continue
        if re.match(r'^end\s*module\b', low):
            cur_mod = None; continue
        m = re.match(r'^(recursive\s+)?subroutine\s+(\w+)\s*(\((.*)\))?\s*$', low)
        if m:
            args = [a.strip() for a in split_top(m.group(4) or '')] if m.group(4) is not None else []
            r = Routine(m.group(2), args, cur_mod.name if cur_mod else None, stack[-1] if stack else None)
            if stack: stack[-1].contains.append(r)
            elif cur_mod: cur_mod.routines[r.name] = r
            stack.append(r); continue
        if re.match(r'^end\s*subroutine\b', low) or (stack and low == 'end'):
            stack.pop(); continue
        mf = re.match(r'^(real|integer|logical)(\s*\([^)]*\))?\s+function\s+(\w+)\s*\((.*)\)\s*$', low)
        if mf and not stack and cur_mod is not None:
            # scalar module function: translated like a subroutine that returns its result
            r = Routine(mf.group(3), [a.strip() for a in split_top(mf.group(4))], cur_mod.name)
            r.functype = mf.group(1)
            r.vars[r.name] = Var(r.name, mf.group(1), None, None, None)
            cur_mod.routines[r.name] = r
            stack.append(r); continue
        if re.match(r'^(function|.*\bfunction\s+\w+\s*\()', low) and not stack and cur_mod is not None and 'end' not in low:
            # functions are not translated; skip their bodies
            stack.append(Routine('__func__', [], cur_mod.name)); continue
        if re.match(r'^end\s*function\b', low):
            stack.pop(); continue
        tgt = stack[-1] if stack else cur_mod
        if tgt is None: continue
        if low.startswith('use '):
            tgt.uses.append(parse_use(st)); continue
        if low in ('implicit none', 'save', 'contains', 'private', 'public') or low.startswith(('public ', 'private ', 'interface', 'end interface', 'module procedure', 'save ', 'external', 'type ', 'end type', 'character')):
            continue
        d = parse_decl(st)
        if d is not None and not re.match(r'^real\s*\(', low.split('::')[0] + '') or (d is not None and '::' in st):
            for name, typ, dims, intent, isparam, init in d:
                v = Var(name, typ, dims, intent, None)
                if isparam: v.param = init
                elif init is not None: v.data = ('init', init)
                tgt.vars[name] = v
            continue
        if low.startswith('data '):
            if isinstance(tgt, Module) or True:
                for m2 in re.finditer(r'(\w+)\s*/([^/]*)/', st[4:]):
                    nm = m2.group(1).lower()
                    if nm in tgt.vars:
                        tgt.vars[nm].data = ('data', m2.group(2))
            continue
        if low.startswith('equivalence'):
            if isinstance(tgt, Module):
                for a, b in re.findall(r'\(\s*([^,]+?\([^)]*\))\s*,\s*([^)]+?\([^)]*\))\s*\)', st[len('equivalence'):]):
                    tgt.equivs.append((a.strip().lower(), b.strip().lower()))
            continue
        if isinstance(tgt, Routine):
            tgt.body.append((lab, st))
        else:
            # module-level executable-looking stmt: array constructor assignment etc. ignore
            pass
    return mods

# --------------------------------------------------------------------------- codegen --
def is_real_lit(t):
    return bool(re.search(r'[.eEdD]', t.split('_')[0]))

def lit(t):
    base = t.split('_')[0].lower().replace('d', 'e')
    if not is_real_lit(base):
        return base
    if 'e' in base:
        mant, ex = base.split('e')
    else:
        mant, ex = base, None
    if mant.startswith('.'): mant = '0' + mant
    if mant.endswith('.'): mant += '0'
    if '.' not in mant: mant += '.0'
    return mant + ('e' + ex if ex is not None else '') + 'f'

CT = {'real': 'float', 'integer': 'int', 'logical': 'bool'}
# array element types: logical arrays are stored as 4-byte ints (the size of a Fortran default
# LOGICAL), so column-interleaved scratch (element stride = chunk size, in 4-byte slots) and
# uploaded module tables keep their layout (a 1-byte bool would make neighbouring columns overlap).
CTA = {'real': 'float', 'integer': 'int', 'logical': 'int'}

class Gen:
    def __init__(self, mods, prefix, colvar=None, top=None):
        self.mods, self.prefix, self.colvar, self.top = mods, prefix, colvar, top
        self.used = {}           # (mod, var) used module variables
        self.index = {}
        for m in mods.values():
            for r in m.routines.values():
                self.index[r.name] = r
        self.emitted = set()
        self.out = []
        self.sizefn = {}

    # ---------------- resolution ----------------
    def module_var(self, modname, name, seen=None):
        m = self.mods.get(modname)
        if m is None: return None
        if name in m.vars: return (modname, m.vars[name])
        seen = set() if seen is None else seen
        if modname in seen: return None
        seen.add(modname)
        for um, mp in m.uses:
            if mp is None:
                t = self.module_var(um, name, seen)
            elif name in mp:
                t = self.module_var(um, mp[name], seen)
            else:
                t = None
            if t: return t
        return None

    def resolve(self, r, name):
        x = r
        while x is not None:
            if name in x.vars:
                return ('var', x, x.vars[name])
            for um, mp in x.uses:
                t = self.module_var(um, name) if mp is None else (self.module_var(um, mp[name]) if name in mp else None)
                if t: return ('mod', t[0], t[1])
            x = x.parent
        if r is not None and r.module:
            t = self.module_var(r.module, name)
            if t: return ('mod', t[0], t[1])
        return None

    def vinfo(self, r, name):
        s = self.resolve(r, name)
        if s is None: return None, None
        return s, s[2]

    # ---------------- types ----------------
    def etype(self, e, r):
        k = e[0]
        if k == 'num': return 'real' if is_real_lit(e[1]) else 'integer'
        if k == 'bool': return 'logical'
        if k == 'paren': return self.etype(e[1], r)
        if k == 'un': return 'logical' if e[1] == '!' else self.etype(e[2], r)
        if k == 'bin':
            if e[1] in ('.and.', '.or.', '.eqv.', '.neqv.') or P.BIN.get(e[1]) == 5: return 'logical'
            a, b = self.etype(e[2], r), self.etype(e[3], r)
            return 'real' if 'real' in (a, b) else 'integer'
        if k == 'name':
            s, v = self.vinfo(r, e[1])
            return v.typ if v else 'real'
        if k == 'call':
            n = e[1]
            s, v = self.vinfo(r, n)
            if v is not None and v.dims: return v.typ
            if n in ('int', 'nint'): return 'integer'
            if n in ('real', 'float', 'exp', 'log', 'sqrt', 'log10', 'dble', 'aint', 'tanh', 'cos', 'sin', 'acos'): return 'real'
            ts = [self.etype(a, r) for a in e[2] if a[0] not in ('kw', 'range')]
            return 'real' if 'real' in ts else 'integer'
        return 'real'

    # ---------------- expressions ----------------
    def x(self, e, r):
        k = e[0]
        if k == 'num': return lit(e[1])
        if k == 'bool': return 'true' if e[1] else 'false'
        if k == 'paren': return '(' + self.x(e[1], r) + ')'
        if k == 'un': return '(' + e[1] + self.x(e[2], r) + ')'
        if k == 'bin':
            op = e[1]
            if op == '**':
                b = e[3]
                if b[0] == 'num' and not is_real_lit(b[1]):
                    return 'f_ipow<%d>(%s)' % (int(b[1]), self.x(e[2], r))
                return 'wrfm::powf((float)(%s),(float)(%s))' % (self.x(e[2], r), self.x(b, r))
            cop = {'.and.': '&&', '.or.': '||', '.eq.': '==', '.ne.': '!=', '.lt.': '<', '.le.': '<=',
                   '.gt.': '>', '.ge.': '>=', '/=': '!=', '.eqv.': '==', '.neqv.': '!='}.get(op, op)
            return '(%s %s %s)' % (self.x(e[2], r), cop, self.x(e[3], r))
        if k == 'name': return self.nameref(e[1], r)
        if k == 'call': return self.callx(e, r)
        if k == 'str': return '0'
        raise SyntaxError(repr(e))

    def nameref(self, n, r):
        s, v = self.vinfo(r, n)
        if v is None: raise NameError('unresolved %s in %s' % (n, r.name))
        if v.param is not None:
            if v.dims: raise NameError('parameter array %s' % n)
            scope = s[1] if s[0] == 'var' else None
            return '(' + self.x(parse_expr(v.param), scope if scope else self.modscope(s[1])) + ')'
        if s[0] == 'mod':
            self.used[(s[1], v.name)] = v
            if v.dims: return 'FA_%s_%s()' % (s[1], v.name)
            return '(*g_%s_%s)' % (s[1], v.name)
        return n

    def modscope(self, modname):
        r = Routine('__mod__', [], modname)
        return r

    def callx(self, e, r):
        n, args = e[1], e[2]
        s, v = self.vinfo(r, n)
        if v is not None and v.dims:
            if any(a[0] == 'range' for a in args): raise NotImplementedError('section %s in %s' % (n, r.name))
            A = ','.join(self.x(a, r) if self.etype(a, r) == 'integer' else '(int)(%s)' % self.x(a, r) for a in args)
            base = self.nameref(n, r)
            return '%s(%s)' % (base, A)
        pa = [a for a in args if a[0] != 'kw']
        A = [self.x(a, r) for a in pa]
        f = {'real': '((float)(%s))', 'float': '((float)(%s))', 'dble': '((float)(%s))', 'int': '((int)(%s))',
             'nint': 'f_nint(%s)', 'exp': 'wrfm::expf(%s)', 'log': 'wrfm::logf(%s)',
             'log10': '((float)::log10((double)(%s)))', 'sqrt': 'sqrtf(%s)', 'abs': 'f_abs(%s)',
             'aint': 'truncf(%s)', 'tanh': '((float)::tanh((double)(%s)))', 'cos': 'wrfm::cosf(%s)',
             'sin': 'wrfm::sinf(%s)', 'acos': '((float)::acos((double)(%s)))'}
        if n in f: return f[n] % A[0]
        if n == 'min': return 'f_min(%s)' % ','.join(A)
        if n == 'max': return 'f_max(%s)' % ','.join(A)
        if n == 'mod': return 'f_mod(%s,%s)' % (A[0], A[1])
        if n == 'sign': return 'f_sign(%s,%s)' % (A[0], A[1])
        fr = self.index.get(n)
        if fr is not None and getattr(fr, 'functype', None):
            self.need(fr)
            return '%s_%s(%s)' % (self.prefix, n, ', '.join(A + ['S']))
        raise NameError('unknown function %s in %s' % (n, r.name))

    # ---------------- declarations ----------------
    def dim_lo_hi(self, d):
        d = d.strip()
        if d in (':', '*'): return ('1', None)
        if ':' in d:
            lo, hi = d.split(':', 1)
            return (lo.strip() or '1', hi.strip() or None)
        return ('1', d)

    def size_expr(self, v, r):
        """element count of a local array as C expression of NL (nlay)."""
        tot = []
        for d in v.dims:
            lo, hi = self.dim_lo_hi(d)
            tot.append('((%s)-(%s)+1)' % (self.sx(hi, r), self.sx(lo, r)))
        return '*'.join(tot)

    def sx(self, s, r):
        """dimension expression: dummies nlay/nlayers -> NL, params folded."""
        e = parse_expr(s)
        def w(e):
            k = e[0]
            if k == 'name':
                sv, v = self.vinfo(r, e[1])
                if v is not None and v.param is not None:
                    return '(' + w(parse_expr(v.param)) + ')'
                return 'NL'
            if k == 'num': return lit(e[1])
            if k == 'paren': return '(' + w(e[1]) + ')'
            if k == 'un': return '(' + e[1] + w(e[2]) + ')'
            if k == 'bin': return '(%s %s %s)' % (w(e[2]), e[1], w(e[3]))
            raise SyntaxError('dim %s' % s)
        return w(e)

    def local_arrays(self, r):
        return [v for n, v in r.vars.items() if v.dims and v.param is None and n not in r.args]

    def local_scalars(self, r):
        return [v for n, v in r.vars.items() if not v.dims and v.param is None and n not in r.args and v.typ in CT]

    def fa_type(self, v):
        return 'FA<%s,%d>' % (CTA[v.typ], len(v.dims))

    def alloc_local(self, v, r, ind):
        los, exs = [], []
        for d in v.dims:
            lo, hi = self.dim_lo_hi(d)
            los.append(self.x(parse_expr(lo), r))
            exs.append('(%s)-(%s)+1' % (self.x(parse_expr(hi), r), self.x(parse_expr(lo), r)))
        R = len(v.dims)
        return '%s%s %s = S.alloc<%s,%d>({%s},{%s});' % (ind, self.fa_type(v), v.name, CTA[v.typ], R, ','.join(los), ','.join(exs))

    def rebind_dummy(self, v, r, ind):
        """apply the dummy's declared bounds to the incoming descriptor."""
        out = []
        for k, d in enumerate(v.dims):
            lo, hi = self.dim_lo_hi(d)
            if lo != '1' or d.strip().startswith(('0', '-')) or ':' in d:
                out.append('%s%s.lb[%d] = %s;' % (ind, v.name, k, self.x(parse_expr(lo), r)))
            if hi is not None and k < len(v.dims) - 1:
                out.append('%s%s.ex[%d] = (%s)-(%s)+1;' % (ind, v.name, k, self.x(parse_expr(hi), r), self.x(parse_expr(lo), r)))
            if hi is not None and k == len(v.dims) - 1:
                out.append('%s%s.ex[%d] = (%s)-(%s)+1;' % (ind, v.name, k, self.x(parse_expr(hi), r), self.x(parse_expr(lo), r)))
        return out

    # ---------------- statements ----------------
    def body(self, r, ind):
        out, depth = [], [ind]
        for lab, st in r.body:
            low = st.lower().strip()
            cur = depth[-1]
            if lab: out.append('%sL%s:;' % (cur, lab))
            m = re.match(r'^do\s+(\w+)\s*=\s*(.*)$', low)
            if m:
                var = m.group(1); parts = split_top(m.group(2))
                lo, hi = self.x(parse_expr(parts[0]), r), self.x(parse_expr(parts[1]), r)
                step = parts[2] if len(parts) > 2 else '1'
                if r.name == self.top and var == self.colvar:
                    lo, hi = 'COL', 'COL'
                neg = step.strip().startswith('-')
                out.append('%sfor (%s = %s; %s %s %s; %s += %s) {' % (cur, var, lo, var, '>=' if neg else '<=', hi, var, self.x(parse_expr(step), r)))
                depth.append(cur + '  '); continue
            if re.match(r'^end\s*do$', low):
                depth.pop(); out.append(depth[-1] + '}'); continue
            if re.match(r'^if\s*\(.*\)\s*then$', low):
                c, _ = self.split_if(st)
                out.append('%sif (%s) {' % (cur, self.x(parse_expr(c), r))); depth.append(cur + '  '); continue
            if re.match(r'^else\s*if\s*\(.*\)\s*then$', low):
                c, _ = self.split_if(st)
                depth.pop(); out.append('%s} else if (%s) {' % (depth[-1], self.x(parse_expr(c), r))); depth.append(depth[-1] + '  '); continue
            if low == 'else':
                depth.pop(); out.append('%s} else {' % depth[-1]); depth.append(depth[-1] + '  '); continue
            if re.match(r'^end\s*if$', low):
                depth.pop(); out.append(depth[-1] + '}'); continue
            if re.match(r'^if\s*\(', low):
                c, rest = self.split_if(st)
                out.append('%sif (%s) {' % (cur, self.x(parse_expr(c), r)))
                self.simple(r, rest, out, cur + '  ')
                out.append(cur + '}'); continue
            self.simple(r, st, out, cur)
        return out

    def split_if(self, st):
        s = st[st.index('('):]
        d = 0
        for j, c in enumerate(s):
            if c == '(': d += 1
            elif c == ')':
                d -= 1
                if d == 0: return s[1:j], s[j + 1:].strip()
        raise SyntaxError(st)

    def split_assign(self, st):
        d = 0
        for j, c in enumerate(st):
            if c == '(': d += 1
            elif c == ')': d -= 1
            elif c == '=' and d == 0 and st[j + 1:j + 2] not in ('=', '>') and st[j - 1:j] not in ('<', '>', '/', '='):
                return st[:j].strip(), st[j + 1:].strip()
        raise SyntaxError('not an assignment: ' + st)

    def simple(self, r, st, out, ind):
        low = st.lower().strip()
        if low == 'continue': return
        if low == 'return': out.append(ind + ('return %s;' % self.cur_func if getattr(self, 'cur_func', None) else 'return;')); return
        if low == 'exit': out.append(ind + 'break;'); return
        if low == 'cycle': out.append(ind + 'continue;'); return
        m = re.match(r'^go\s*to\s+(\d+)$', low)
        if m: out.append('%sgoto L%s;' % (ind, m.group(1))); return
        if low.startswith(('write', 'print', 'stop')) or re.match(r'^call\s+wrf_', low): return
        m = re.match(r'^call\s+(\w+)\s*(\((.*)\))?$', st, re.I)
        if m: self.callstmt(r, m.group(1).lower(), m.group(3) or '', out, ind); return
        lhs, rhs = self.split_assign(st)
        le = parse_expr(lhs)
        nm = le[1] if le[0] in ('name', 'call') else None
        s, v = self.vinfo(r, nm)
        if v is None and nm and (nm.startswith('hvr') or nm.startswith('hnam')): return
        if v is None: raise NameError('unresolved lhs %s in %s' % (nm, r.name))
        if v.dims and (le[0] == 'name' or any(a[0] == 'range' for a in le[2])):
            args = le[2] if le[0] == 'call' else [('range', None, None)] * len(v.dims)
            base = self.nameref(nm, r)
            loops, idx = [], []
            for k, a in enumerate(args):
                if a[0] == 'range':
                    L = self.x(a[1], r) if a[1] is not None else '%s.lb[%d]' % (base, k)
                    H = self.x(a[2], r) if a[2] is not None else '(%s.lb[%d]+%s.ex[%d]-1)' % (base, k, base, k)
                    loops.append(('_i%d' % k, L, H)); idx.append('_i%d' % k)
                else:
                    idx.append(self.x(a, r))
            R = self.x(parse_expr(rhs), r)
            cur = ind
            for iv, L, H in reversed(loops):
                out.append('%sfor (int %s = %s; %s <= %s; ++%s)' % (cur, iv, L, iv, H, iv)); cur += '  '
            out.append('%s%s(%s) = %s;' % (cur, base, ','.join(idx), R)); return
        out.append('%s%s = %s;' % (ind, self.x(le, r), self.x(parse_expr(rhs), r)))

    def find_callee(self, r, name):
        x = r
        while x is not None:
            for c in x.contains:
                if c.name == name: return c, True
            x = x.parent
        if name in self.index: return self.index[name], False
        raise NameError('unknown routine %s called from %s' % (name, r.name))

    def callstmt(self, r, name, argstr, out, ind):
        callee, contained = self.find_callee(r, name)
        if contained:
            out.append('%s%s(S);' % (ind, name)); return
        self.need(callee)
        args = split_top(argstr) if argstr.strip() else []
        ca = []
        for k, a in enumerate(args):
            dv = callee.vars[callee.args[k]]
            e = parse_expr(a)
            if dv.dims:
                if e[0] != 'name': raise NotImplementedError('array actual %s' % a)
                ca.append(self.nameref(e[1], r))
            else:
                ca.append(self.x(e, r))
        ca.append('S')
        out.append('%s%s_%s(%s);' % (ind, self.prefix, name, ', '.join(ca)))

    # ---------------- routines ----------------
    def need(self, r):
        if r.name in self.emitted: return
        self.emitted.add(r.name)
        self.routine(r)

    def signature(self, r):
        ps = []
        for a in r.args:
            v = r.vars[a]
            if v.dims:
                ps.append('%s %s' % (self.fa_type(v), a))
            else:
                ps.append('%s%s &%s' % ('const ' if v.intent == 'in' else '', CT[v.typ], a))
        if r.name == self.top: ps.append('const int COL')
        ps.append('Scr S')
        return ps

    def routine(self, r):
        code = []
        ft = getattr(r, 'functype', None)
        code.append('__device__ %s %s_%s(%s) {' % (CT[ft] if ft else 'void', self.prefix, r.name, ', '.join(self.signature(r))))
        self.cur_func = r.name if ft else None
        code += self.routine_inner(r, '  ')
        self.cur_func = None
        if ft: code.append('  return %s;' % r.name)
        code.append('}')
        self.out.append('\n'.join(code))

    def routine_inner(self, r, ind):
        code = []
        for a in r.args:
            v = r.vars[a]
            if v.dims: code += self.rebind_dummy(v, r, ind)
        for v in self.local_scalars(r):
            code.append('%s%s %s = %s;' % (ind, CT[v.typ], v.name, 'false' if v.typ == 'logical' else '0'))
            if v.data:
                kind, val = v.data
                code.append('%s%s = %s;' % (ind, v.name, self.x(parse_expr(val.strip()), r)))
        for v in self.local_arrays(r):
            code.append(self.alloc_local(v, r, ind))
        for c in r.contains:
            code.append('%sauto %s = [&](Scr S) {' % (ind, c.name))
            code += self.routine_inner(c, ind + '  ')
            code.append('%s};' % ind)
        code += self.body(r, ind)
        return code

    # ---------------- module data ----------------
    def module_decls(self):
        """device pointers + descriptor accessors for every used module variable."""
        lines, ups = [], []
        done = set()
        for (mod, name), v in sorted(self.used.items()):
            base, off = self.equiv_base(mod, name)
            gname = 'g_%s_%s' % (mod, base)
            if (mod, base) not in done:
                done.add((mod, base))
                bv = self.mods[mod].vars[base]
                lines.append('__device__ %s *%s;' % (CTA[bv.typ], gname))
                ups.append((mod, base, bv))
            if v.dims:
                los, exs = [], []
                for d in v.dims:
                    lo, hi = self.dim_lo_hi(d)
                    los.append(self.sx(lo, self.modscope(mod)))
                    exs.append('(%s)-(%s)+1' % (self.sx(hi, self.modscope(mod)), self.sx(lo, self.modscope(mod))))
                lines.append('__device__ inline FA<%s,%d> FA_%s_%s() { return FA<%s,%d>{%s%s, {%s}, {%s}, 1}; }' % (
                    CTA[v.typ], len(v.dims), mod, name, CTA[v.typ], len(v.dims), gname, (' + ' + off) if off else '',
                    ','.join(los), ','.join(exs)))
        return lines, ups

    def equiv_base(self, mod, name):
        for a, b in self.mods[mod].equivs:
            an = a.split('(')[0]; bn = b.split('(')[0]
            if an == name:
                # a(idx) == b(idx): base = b; offset = lin_b(idx_b) - lin_a(idx_a)
                return bn, '(%s) - (%s)' % (self.lin(mod, bn, b), self.lin(mod, an, a))
        return name, None

    def lin(self, mod, name, ref):
        v = self.mods[mod].vars[name]
        idx = split_top(ref[ref.index('(') + 1:-1])
        terms, mult = [], '1'
        for k, d in enumerate(v.dims):
            lo, hi = self.dim_lo_hi(d)
            ms = self.modscope(mod)
            terms.append('((%s)-(%s))*%s' % (idx[k], self.sx(lo, ms), mult))
            mult = '%s*((%s)-(%s)+1)' % (mult, self.sx(hi, ms), self.sx(lo, ms))
        return '+'.join(terms)

    def size_of(self, r, seen=None):
        """C expression for scratch elements needed by r (locals + max of callees), in NL."""
        parts = [self.size_expr(v, r) for v in self.local_arrays(r)]
        for c in r.contains:
            parts.append(self.size_of(c))
        sub = []
        for lab, st in r.body:
            m = re.match(r'^\s*(if\s*\(.*\)\s*)?call\s+(\w+)', st, re.I)
            if m and not m.group(2).lower().startswith('wrf_'):
                try:
                    c, contained = self.find_callee(r, m.group(2).lower())
                except NameError:
                    continue
                if not contained: sub.append(self.size_of(c))
        own = ' + '.join(parts) if parts else '0'
        if sub:
            own = '(%s) + f_max(%s)' % (own, ', '.join('(long)(%s)' % x for x in sub)) if len(sub) > 1 else '(%s) + (%s)' % (own, sub[0])
        return own

HEADER = r"""// GENERATED by gpu/tools/f2hip.py from %(src)s -- do not edit.
// Fortran routines translated statement by statement; arrays are FA descriptors
// (Fortran bounds, column-major, element stride st for column-interleaved scratch).
#include <cstddef>
#include <type_traits>
#ifndef F2HIP_RT
#define F2HIP_RT
template <class T, int R> struct FA {
  T *p; int lb[R]; int ex[R]; long st;
  __device__ __forceinline__ T &operator()(int i) const { return p[(long)(i - lb[0]) * st]; }
  __device__ __forceinline__ T &operator()(int i, int j) const {
    return p[((long)(i - lb[0]) + (long)(j - lb[1]) * ex[0]) * st]; }
  __device__ __forceinline__ T &operator()(int i, int j, int k) const {
    return p[((long)(i - lb[0]) + ((long)(j - lb[1]) + (long)(k - lb[2]) * ex[1]) * ex[0]) * st]; }
};
struct Scr {
  float *p; long st;   // p already offset to this thread's column; st = columns in the chunk
  template <class T, int R> __device__ __forceinline__ FA<T, R> alloc(const int (&lo)[R], const int (&ex)[R]) {
    FA<T, R> a; a.p = (T *)p; a.st = st; long n = 1;
    for (int k = 0; k < R; ++k) { a.lb[k] = lo[k]; a.ex[k] = ex[k]; n *= ex[k]; }
    p += n * st; return a; }
};
template <int N, class T> __device__ __forceinline__ T f_ipow(T x) {
  if constexpr (N == 0) return T(1);
  else if constexpr (N == 1) return x;
  else if constexpr (N == 2) return x * x;
  else if constexpr (N == 3) return x * x * x;
  else if constexpr (N == 4) { T y = x * x; return y * y; }
  else { T r = x; for (int i = 1; i < N; ++i) r *= x; return r; } }
template <class A, class B> __host__ __device__ __forceinline__ auto f_min(A a, B b) {
  using C = typename std::common_type<A, B>::type; return (C)a < (C)b ? (C)a : (C)b; }
template <class A, class B, class... R> __host__ __device__ __forceinline__ auto f_min(A a, B b, R... r) { return f_min(f_min(a, b), r...); }
template <class A, class B> __host__ __device__ __forceinline__ auto f_max(A a, B b) {
  using C = typename std::common_type<A, B>::type; return (C)a > (C)b ? (C)a : (C)b; }
template <class A, class B, class... R> __host__ __device__ __forceinline__ auto f_max(A a, B b, R... r) { return f_max(f_max(a, b), r...); }
__device__ __forceinline__ int f_nint(float x) { return (int)lroundf(x); }
__device__ __forceinline__ float f_abs(float x) { return fabsf(x); }
__device__ __forceinline__ int f_abs(int x) { return x < 0 ? -x : x; }
__device__ __forceinline__ int f_mod(int a, int b) { return a %% b; }
__device__ __forceinline__ float f_mod(float a, float b) { return fmodf(a, b); }
__device__ __forceinline__ float f_sign(float a, float b) { return b >= 0 ? fabsf(a) : -fabsf(a); }
#endif
"""

def main2():
    ap = argparse.ArgumentParser()
    ap.add_argument('src')
    ap.add_argument('--defines', nargs='*', default=[])
    ap.add_argument('--prefix', default='lw')
    ap.add_argument('--top', required=True)
    ap.add_argument('--colvar', default='iplon')
    ap.add_argument('--out', required=True)
    ap.add_argument('--upload', required=True, help='Fortran include with the table-upload calls')
    a = ap.parse_args()
    text = preprocess(a.src, a.defines)
    mods = parse_source(logical_lines(text))
    g = Gen(mods, a.prefix, a.colvar, a.top)
    top = g.index[a.top]
    g.need(top)
    decls, ups = g.module_decls()
    with open(a.out, 'w') as f:
        f.write(HEADER % {'src': a.src})
        f.write('namespace %s_gen {\n' % a.prefix)
        f.write('\n'.join(decls) + '\n\n')
        f.write('\n\n'.join(g.out) + '\n\n')
        f.write('// scratch elements per column needed by %s (NL = nlay)\n' % a.top)
        f.write('__host__ __device__ inline long scratch_per_col(long NL) { return %s; }\n' % g.size_of(top))
        # table upload ids
        f.write('static const int n_tables = %d;\n' % len(ups))
        f.write('__host__ __device__ inline void *table_symbol(int id) {\n  switch (id) {\n')
        for k, (mod, name, v) in enumerate(ups):
            f.write('  case %d: return (void *)&g_%s_%s;\n' % (k, mod, name))
        f.write('  }\n  return nullptr;\n}\n')
        f.write('}  // namespace %s_gen\n' % a.prefix)
    with open(a.upload, 'w') as f:
        f.write('! GENERATED by gpu/tools/f2hip.py: upload of the module tables used by %s\n' % a.top)
        bymod = {}
        for k, (mod, name, v) in enumerate(ups):
            bymod.setdefault(mod, []).append((k, name, v))
        for mod, lst in bymod.items():
            f.write('      USE %s, ONLY: %s\n' % (mod, ', '.join('t%d => %s' % (k, n) for k, n, v in lst)))
        f.write('      ! ---- executable part (include after the declarations) ----\n')
    with open(a.upload.replace('.inc', '_exec.inc'), 'w') as f:
        for k, (mod, name, v) in enumerate(ups):
            sfx = {'real': 'r', 'integer': 'i', 'logical': 'l'}[v.typ]
            if v.dims:
                f.write('      CALL f2hip_up_%s(%d, t%d, SIZE(t%d))\n' % (sfx, k, k, k))
            else:
                f.write('      CALL f2hip_up_%s(%d, (/ t%d /), 1)\n' % (sfx, k, k))
    print('translated %d routines, %d module tables' % (len(g.out), len(ups)))

if __name__ == '__main__':
    main2()
