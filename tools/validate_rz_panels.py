#!/usr/bin/env python3
"""Compare blocked RZ on 129 by 132 trapezoids in all four precisions."""

import oracle
from validate_rz import PANELS as ROUTINES, validate


def main():
    return validate(__doc__,__file__,True)


if __name__=="__main__":
    oracle.cli(main,"RZ panels")
