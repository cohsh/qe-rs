#!/usr/bin/env python3
"""Compare LAPACK rotations, reflectors, small eigensystems and mixed products."""
from itertools import product
import random
import re

import oracle as harness
from validate_norms import norm_driver


ROUTINES = tuple(prefix + suffix for prefixes, suffixes in (
    ("sd", ("lae2", "las2", "lasv2", "lartgp", "lartgs")),
    ("sdcz", ("laev2", "larfg", "lartg", "lasr", "largv", "lartv", "lar2v")),
    ("cz", ("lacp2", "lacrm", "larcm")),
) for prefix in prefixes for suffix in suffixes)
WIDTH = harness.VECTOR_WIDTHS["orthogonal"]
INPUTS = 69
SOURCES = tuple("external/lapack/" + path + ".f" for path in (
    "INSTALL/slamch", "INSTALL/dlamch", "SRC/xerbla",
    *("BLAS/SRC/" + name for name in ("lsame", "sgemm", "dgemm", "snrm2", "dnrm2", "scnrm2", "dznrm2",
                                     "sscal", "dscal", "cscal", "zscal", "csscal", "zdscal")),
    *("SRC/" + p + suffix for p in "sd" for suffix in ("isnan", "laisnan", "lapy2", "lapy3")),
    *("SRC/" + p + "ladiv" for p in "sdcz"),
    *("SRC/" + routine for routine in ROUTINES),
))


def observe(r, c, kind):
    """Call every routine on fresh inputs and return all written and guard slots."""
    start = 10 if r == "s" else 16
    return f"""
  subroutine observe_{r}(v,out)
    integer, parameter :: rp = {kind}
    real(real64), intent(in) :: v({INPUTS})
    real(real64), intent(out) :: out({WIDTH//2})
    integer :: m,n,incx,incy,incc
    character :: side,pivot,direct,uplo
    real(rp) :: f,g,h,q(6),x(6),y(6),z(6),cs(6),sn(6),a(12),b(12),d(12),work(18),alpha,tau
    complex(rp) :: t(3),data(24),cx(6),cy(6),cz(6),ca(12),cb(12),cc(12),calpha,ctau
    m = int(v(1))
    n = int(v(2))
    incx = int(v(3))
    incy = int(v(4))
    incc = int(v(5))
    side = achar(int(v(6)))
    pivot = achar(int(v(7)))
    direct = achar(int(v(8)))
    uplo = achar(int(v(9)))
    t = cmplx(v({start}:{start+4}:2),v({start+1}:{start+5}:2),kind=rp)
    data = cmplx(v(22:68:2),v(23:69:2),kind=rp)
    f = real(t(1),rp)
    g = real(t(2),rp)
    h = real(t(3),rp)
    ca = data(:12)
    cb = data(13:)
    a = real(ca,rp)
    b = real(cb,rp)
    sn = b(7:)
    call {r}lae2(f,g,h,q(1),q(2))
    out(1:2) = q(:2)
    call {r}laev2(f,g,h,q(1),q(2),q(3),q(4))
    out(3:6) = q(:4)
    call {c}laev2(t(1),t(2),t(3),q(1),q(2),q(3),ctau)
    out(7:11) = [q(:3),real(ctau,rp),aimag(ctau)]
    call {r}las2(f,g,h,q(1),q(2))
    out(12:13) = q(:2)
    call {r}lasv2(f,g,h,q(1),q(2),q(3),q(4),q(5),q(6))
    out(14:19) = q
    call {r}lartg(f,g,q(1),q(2),q(3))
    out(20:22) = q(:3)
    call {r}lartgp(f,g,q(1),q(2),q(3))
    out(23:25) = q(:3)
    call {r}lartgs(f,g,abs(h),q(1),q(2))
    out(26:27) = q(:2)
    call {c}lartg(t(1),t(2),q(1),ctau,calpha)
    out(28:32) = [q(1),real(ctau,rp),aimag(ctau),real(calpha,rp),aimag(calpha)]
    alpha = f
    x = a(:6)
    call {r}larfg(n,alpha,x,incx,tau)
    out(33:40) = [alpha,tau,x]
    calpha = t(1)
    cx = ca(:6)
    call {c}larfg(n,calpha,cx,incx,ctau)
    out(41:56) = transfer(cmplx([calpha,ctau,cx],kind=real64),out,16)
    x = a(:6)
    y = a(7:)
    cs = b(:6)
    call {r}largv(n,x,incx,y,incy,cs,incc)
    out(57:74) = [x,y,cs]
    cx = ca(:6)
    cy = ca(7:)
    cs = b(:6)
    call {c}largv(n,cx,incx,cy,incy,cs,incc)
    out(75:98) = transfer(cmplx([cx,cy],kind=real64),out,24)
    out(99:104) = cs
    x = a(:6)
    y = a(7:)
    cs = b(:6)
    call {r}lartv(n,x,incx,y,incy,cs,sn,incc)
    out(105:116) = [x,y]
    cx = ca(:6)
    cy = ca(7:)
    call {c}lartv(n,cx,incx,cy,incy,cs,cb(7),incc)
    out(117:140) = transfer(cmplx([cx,cy],kind=real64),out,24)
    x = a(:6)
    y = a(7:)
    z = b(:6)
    call {r}lar2v(n,x,y,z,incx,cs,sn,incc)
    out(141:158) = [x,y,z]
    cx = ca(:6)
    cy = ca(7:)
    cz = cb(:6)
    call {c}lar2v(n,cx,cy,cz,incx,cs,cb(7),incc)
    out(159:194) = transfer(cmplx([cx,cy,cz],kind=real64),out,36)
    d = a
    call {r}lasr(side,pivot,direct,m,n,cs,sn,d,4)
    out(195:206) = d
    cc = ca
    call {c}lasr(side,pivot,direct,m,n,cs,sn,cc,4)
    out(207:230) = transfer(cmplx(cc,kind=real64),out,24)
    cc = cb
    call {c}lacp2(uplo,m,n,a,4,cc,4)
    out(231:254) = transfer(cmplx(cc,kind=real64),out,24)
    cc = cb
    work = -9
    call {c}lacrm(m,n,ca,4,b,4,cc,4,work)
    out(255:278) = transfer(cmplx(cc,kind=real64),out,24)
    out(279:296) = work
    cc = ca
    work = -9
    call {c}larcm(m,n,a,4,cb,4,cc,4,work)
    out(297:320) = transfer(cmplx(cc,kind=real64),out,24)
    out(321:338) = work
  end subroutine
"""


def corpus(seed, random_cases):
    rng = random.Random(seed)
    base = [0.25*(i-15) for i in range(48)]
    base[24], base[36] = 1.0, -0.0
    default = (-4, 3, 2, -1, 5, 0)

    def row(label, index, *, extent=(3, 3), strides=(2, 1, 2), modes="LVFU", scalars=default,
            double=None, data=base):
        values = (*extent, *strides, *map(ord, modes), *scalars, *(double or scalars), *data)
        if len(values) != INPUTS:
            raise ValueError("invalid LAPACK rotation input length")
        return f"{label}-{index}", label, tuple(map(harness.float_bits, values))

    for i, modes in enumerate(product("lR", "vTB", "Fb", "uLA")):
        for m, n in ((0, 3), (3, 0), (1, 1), (3, 2), (2, 3), (3, 3)):
            yield row("matrix", f"{i}-{m}-{n}", extent=(m, n), modes=modes)
    for i, scalars in enumerate((
            (-0.0, 0, 0, -0.0, 0, 0), (0, 0, -3, 4, 0, 0), (-3, 0, -0.0, 0, 3, 0),
            (4, 0, 0, 0, 4, 0), (3, 4, 3, -4, -3, 0), (0, -2, 0, 1, -3, -1),
            (5, -3, 2, 3, 1, 2), (1, 0, -2, 0, 5, 0), (1, 1, 2**80, 0, 4, 1),
            (1, 0, 2**-90, 0, 1, 0), (-1, 0, 2**-90, 0, 0.5, 0),
            (2**-90, 0, 1, 1, 1, 0), (2**-100, 0, 2**80, 1, 2**-100, 1))):
        yield row("branch", i, scalars=scalars, data=[-0.0, 0.0]*24)
    for i, (e, d) in enumerate(((-140, -1060), (-80, -800), (80, 700), (120, 1000))):
        def triple(power):
            x = 2.0**power
            return (-x, 2*x, 3*x, -x, 0, 0)
        # Separate exponent ranges keep the input finite in both kinds.
        data = [2.0**min(e, 0) * x for x in base]
        yield row("scale", i, scalars=triple(e), double=triple(d), data=data)
    for i in range(random_cases):
        values = [rng.uniform(-8, 8) for _ in range(54)]
        strides = tuple(rng.choice((1, 2)) for _ in range(3))
        yield row("random", i, scalars=values[:6], data=values[6:], strides=strides)


def main():
    args, source, compiler, env = harness.prepare(
        harness.comparison_parser(__doc__, seed=0x4C415254, random_cases=128), serial=True)
    files = ("src/lapack.rs", "src/blas.rs", "src/dense.rs", "src/precision.rs", "src/fortran/mod.rs",
             "tools/orthogonal_probe.rs",
             *(f"src/lapack/{f}.rs" for f in ("orthogonal", "aux_matrix", "complex_division", "lu", "norms")),
             *(f"src/blas/{f}.rs" for f in ("matrix", "matrix_in", "access", "rotations", "vector",
                                           "complex_vector", "complex_update")))
    driver = norm_driver(observe, INPUTS, WIDTH)
    calls = re.findall(r"^    call ([sdcz]l\w+)\(", driver, re.MULTILINE)
    if not harness.core.case_coverage(ROUTINES, calls)["complete"]:
        raise ValueError("incomplete orthogonal routine coverage")
    report = harness.metadata(compiler, env, __file__, files)
    report["comparison_tools_sha256"].update(harness.source_hashes(("tools/validate_norms.py",)))
    report.update(lapack_commit=harness.LAPACK_COMMIT, routines=ROUTINES,
                  acceptance="Exact words for all scalar results, arrays, stride gaps, padding and workspaces",
                  scope="Serial binary32 and binary64, finite inputs and positive vector strides")
    return harness.vector_batch(args, source, compiler, env, report, validator=__file__,
                                sources=SOURCES, driver=driver, cases=list(corpus(args.seed, args.random_cases)),
                                flags=("-std=legacy", "-ffree-line-length-none", "-fcheck=bounds", *harness.FP_FLAGS))


if __name__ == "__main__":
    harness.cli(main, "LAPACK orthogonal transformations")
