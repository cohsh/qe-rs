#!/usr/bin/env python3
"""Exercise LAPACK's QR family above the pinned block crossover."""
import math
import random

import oracle as harness
from validate_linear import expanded, native_data, uniform_block
from validate_reflector import FORMS, layout
from validate_unitary import FAMILY as ROUTINES, check_unitary, operations

# ILAENV returns NB=32 and NX=128 for both the factorization and generator.
# The application reserves an additional (NBMAX+1)*NBMAX values for T.
ORDER = 129
BLOCK = 32
LDA = ORDER + 1
BASIS = (0, BLOCK, ORDER - 1)
RHS = len(BASIS)
WORK = RHS * BLOCK + 65 * 64
MATRIX = ORDER * LDA
PRODUCT = ORDER * RHS
INPUTS = 6 + 2 * (MATRIX + PRODUCT)
NATIVE = 2*MATRIX + PRODUCT + ORDER + 3*WORK + 3
WIDTH = harness.VECTOR_WIDTHS["unitary_panels"]


def observe(p, scalar):
    z = scalar == "complex"
    count = 6 + NATIVE*(2 if z else 1)
    data = native_data(z, 7, MATRIX + PRODUCT)
    arrays = expanded(z, "[a,q,c,tau,w,query]", NATIVE)
    return f"""      integer :: m,n,k,mc,nc,form,nq,incv,info(6)
      character :: side,trans
      real(real64) :: result({count})
      {scalar}(rp) :: data({MATRIX+PRODUCT}),a({LDA},{ORDER}),q({LDA},{ORDER}),c({PRODUCT})
      {scalar}(rp) :: tau({ORDER}),w({WORK},3),query(3)
{layout(p, RHS)}
      data={data}
      a=reshape(data(1:{MATRIX}),shape(a))
      c=data({MATRIX+1}:)
      tau=-17
      w=-19
      select case(form)
{operations(p, LDA, "mc", WORK)}
      end select
      if (any(info/=0)) error stop 'blocked LAPACK call failed'
      result=[real(info,real64),{arrays}]""", count


def corpus(seed, _random_cases):
    """Four bounded records covering both orientations and multiplication sides."""
    rng = random.Random(seed)
    for form, (name, _) in enumerate(FORMS, 1):
        side = "L" if form in (1, 4) else "R"
        trans = int(form > 2)
        a = uniform_block(rng, 2*MATRIX, -0.0625, 0.0625)
        for j in range(ORDER):
            # Mixed signs, well-separated pivots and one guard row.
            a[2*j*(LDA+1)] += 2. if j % 2 == 0 else -2.
            guard = 2*(j*LDA + ORDER)
            a[guard:guard+2] = [-17., -0.]
        c = [0.] * (2*PRODUCT)
        for j, index in enumerate(BASIS):
            position = j*ORDER + index if side == "L" else index*RHS + j
            c[2*position] = 1.
        row = (form, ORDER, ORDER, ord(side), trans, RHS, *a, *c)
        yield f"blocked-{name}", name, tuple(map(harness.float_bits, row))


def invariants(record, controls):
    """Check normalized Q columns and signed action on three basis vectors."""
    left, adjoint = harness.bits_float(controls[3]) == ord("L"), bool(harness.bits_float(controls[4]))
    maximum = 0.
    start = 0
    for stride, precision in ((1, 24), (2, 24), (1, 53), (2, 53)):
        if any(record[start:start+6]):
            raise ValueError("nonzero LAPACK INFO")
        start += 6

        def value(position):
            offset = start + stride*position
            re = harness.bits_float(record[offset])
            im = harness.bits_float(record[offset+1]) if stride == 2 else 0.
            if not math.isfinite(re) or not math.isfinite(im):
                raise ValueError("nonfinite blocked observation")
            return complex(re, im)

        for j, required in enumerate((ORDER*BLOCK, ORDER*BLOCK, WORK)):
            if value(NATIVE-3+j) != required or value(NATIVE-3-(3-j)*WORK) != required:
                raise ValueError("unexpected blocked workspace requirement")
        columns = [[value(MATRIX+j*LDA+i) for i in range(ORDER)] for j in range(ORDER)]
        error = max(abs(math.fsum(abs(z)**2 for z in column)-1.) for column in columns)
        for r, index in enumerate(BASIS):
            for j in BASIS[:r]:
                overlap = sum(a.conjugate()*b for a, b in zip(columns[index], columns[j], strict=True))
                error = max(error, abs(overlap))
            for i in range(ORDER):
                component = columns[index][i] if left != adjoint else columns[i][index]
                if adjoint:
                    component = component.conjugate()
                c = value(2*MATRIX+(r*ORDER+i if left else i*RHS+r))
                error = max(error, abs(c-component))
        scaled = error / (ORDER * 2.**(1-precision))
        maximum = max(maximum, scaled)
        start += stride*NATIVE
    if start != len(record):
        raise ValueError("invalid blocked record")
    return maximum


def compare(cases, expected, actual):
    # The seed and six controls identify every large input in a diagnostic.
    keys = [(name, category, bits[:6]) for name, category, bits in cases]
    row = harness.compare_words(keys, expected, actual, "classification")
    maximum = 0.
    for (_, _, controls), reference, port in zip(keys, expected, actual, strict=True):
        for record in (reference,) if reference == port else (reference, port):
            scaled = invariants(record, controls)
            maximum = max(maximum, scaled)
            if scaled > 1:
                row["failures"] += 1
    row["max_basis_error_over_n_epsilon"] = maximum
    return row


def batch(args, source, compiler, env, report, **kwargs):
    report["acceptance"] += "; normalized columns, sampled orthogonality and signed basis action within n*epsilon"
    return harness.vector_batch(args, source, compiler, env, report, compare=compare, **kwargs)


def main():
    return check_unitary(__doc__, __file__, 0x50414E45, ROUTINES, observe, WIDTH,
                         "Four order-129 QR, QL, LQ and RQ cases with three basis vectors and full workspaces",
                         cases=corpus, inputs=INPUTS, batch=batch)


if __name__ == "__main__":
    harness.cli(main, "LAPACK blocked QR family")
