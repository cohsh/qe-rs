"""Build pinned LAPACKE C entry points with their original Fortran dependencies."""

import re

import oracle

PREFIXES = "scdz"
HEADERS = ("lapack.h", "lapacke.h", "lapacke_utils.h", "lapacke_mangling.h")
LAPACK = "external/lapack/"
LAPACKE = LAPACK + "LAPACKE/"


def cdriver(names, inputs, controls, observe):
    """Feed exactly the same raw words to the C and Rust entry points."""
    includes = "".join(f'#include "lapacke_{f}.c"\n' for f in names)
    bodies = []
    for p in PREFIXES:
        real = "float" if p in "sc" else "double"
        scalar = "lapack_complex_" + real if p in "cz" else real
        width = 2 if p in "cz" else 1
        bodies.append(f"""
static void observe_{p}(const double *v) {{
    typedef {scalar} scalar;
    typedef {real} real;
    _Static_assert(sizeof(scalar)=={width}*sizeof(real),"unexpected complex representation");
    const int components={width};
    {controls}
    {observe(p)}
}}
""")
    return includes + r"""
#include <inttypes.h>
#include <stdio.h>
#include <string.h>

static void put(double x) {
    uint64_t bits;
    memcpy(&bits, &x, sizeof(x));
    printf("%0*" PRIx64 " ", 16, bits);
}

#define LOAD(a,offset,len) do { \
    for (int j=0;j<(len);++j) { \
        real pair[2]={v[(offset)+2*j],v[(offset)+2*j+1]}; \
        memcpy(&(a)[j],pair,sizeof(scalar)); \
    } \
} while (0)
#define SAVE(a,len) do { \
    for (int j=0;j<(len);++j) { \
        real pair[2]; \
        memcpy(pair,&(a)[j],sizeof(scalar)); \
        for(int k=0;k<components;++k) put(pair[k]); \
    } \
} while (0)
""" + "".join(bodies) + f"""
int main(void) {{
    _Static_assert(sizeof(double)==8 && sizeof(lapack_int)==4,"expected LP64 LAPACK");
    double v[{inputs}];
    for (;;) {{
        for (int i=0;i<{inputs};++i) {{
            uint64_t bits;
            int got=scanf("%" SCNx64,&bits);
            if (got==EOF && !i && !ferror(stdin)) return 0;
            if (got!=1) return 2;
            memcpy(v+i,&bits,sizeof(bits));
        }}
        {" ".join(f"observe_{p}(v);" for p in PREFIXES)}
        putchar('\\n');
    }}
}}
"""


def gnu_character_abi(source, entry):
    """Pass the trailing size_t lengths required by GNU Fortran 8 and later.

    The pinned lapack.h omits lengths for single CHARACTER arguments. Bind
    the original routines to GNU declarations before including the unchanged
    LAPACKE implementation. The C compiler still checks every actual type.
    """
    header = oracle.pinned_blob(source, LAPACKE + "include/lapack.h").decode("utf-8")
    rows = ['#include "lapacke_utils.h"', '#include <stddef.h>',
            'extern lapack_logical gnu_lsame(char*,char*,size_t,size_t) __asm__("lsame_");',
            '#undef LAPACK_lsame', '#define LAPACK_lsame gnu_lsame']
    for symbol in entry:
        if not symbol.endswith("_work"):
            continue
        stem = symbol.removesuffix("_work")
        match = re.search(r"\bvoid\s+LAPACK_" + stem + r"\s*\(([^;]*)\)\s*;", header)
        if not match:
            raise ValueError(f"missing LAPACK declaration for {stem}")
        args = match[1]
        count = len(re.findall(r"\bchar\s+(?:const\s*)?\*", args))
        if count:
            lengths = ", size_t" * count
            actual = ", (size_t)1" * count
            rows.extend((f'extern void gnu_{stem}({args}{lengths}) __asm__("{stem}_");',
                         f'#undef LAPACK_{stem}',
                         f'#define LAPACK_{stem}(...) gnu_{stem}(__VA_ARGS__{actual})'))
    return "\n".join(rows) + "\n"


def mixed_build(compiler, work, files, env, options, executable):
    # GNU Fortran selects the C front end by suffix. The original C files are
    # included exactly once in the generated driver and see the pinned headers.
    (work / "driver.f90").rename(work / "driver.c")
    units = [f for f in files if f.endswith(".f")]
    oracle.compile_program(compiler, work, [*units, "driver.c"], env, options, executable)


def check(description, file, seed, routines, cases, inputs, controls, observe, *,
          utils=(), entry=(), blas=(), deps=(), install=(), helpers=(), probe_sources=()):
    args, source, compiler, env = oracle.prepare(
        oracle.comparison_parser(description, seed=seed, random_cases=96), serial=True, c_locale=True)
    files = [str(path.relative_to(oracle.PROJECT)) for path in sorted((oracle.PROJECT / "src").rglob("*.rs"))]
    files.extend((*probe_sources, "tools/paired_probe.rs", "tools/" + oracle.driver_id(file) + "_probe.rs"))
    report = oracle.metadata(compiler, env, file, files)
    report["comparison_tools_sha256"].update(oracle.source_hashes(("tools/lapacke.py", *helpers)))
    sources = [*(LAPACKE + "include/" + name for name in HEADERS),
               *(LAPACKE + "utils/lapacke_" + name + ".c" for name in ("lsame", *utils)),
               *(LAPACKE + "src/lapacke_" + name + ".c" for name in entry),
               *(LAPACK + "BLAS/SRC/" + name + ".f" for name in ("lsame", *blas)),
               *(LAPACK + "SRC/" + name + ".f" for name in deps),
               *(LAPACK + "INSTALL/" + name + ".f" for name in install)]
    report.update(lapack_commit=oracle.LAPACK_COMMIT, routines=routines,
                  acceptance="Every status and native component after widening, including all guards, bitwise",
                  scope="Pinned serial LP64 LAPACKE, both layouts, real and complex binary32 and binary64")
    driver = gnu_character_abi(source, entry) + cdriver(("lsame", *utils, *entry), inputs, controls, observe)
    calls = set(re.findall(r"\bLAPACKE_(\w+)\(", driver))
    if not set(routines) <= calls:
        raise ValueError(f"missing direct C calls {sorted(set(routines) - calls)}")
    return oracle.vector_batch(args, source, compiler, env, report, validator=file,
                               sources=sources, driver=driver, cases=list(cases(args.seed, args.random_cases)),
                               flags=(*oracle.FP_FLAGS, "-fno-strict-aliasing", "-fcheck=bounds"),
                               build=mixed_build)
