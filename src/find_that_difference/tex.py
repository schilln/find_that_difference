from fractions import Fraction

import numpy as np

from .coefficients import get_max_order


def to_tex(
    derivative: int,
    order: int,
    js: np.ndarray,
    cs: np.ndarray,
    fraction: bool = True,
    limit_denominator: int | None = None,
    number_equations: bool = False,
) -> str:
    if not fraction:
        cs = np.round(cs, 3)

    max_order = get_max_order(derivative, order)
    s = rf"\begin{{alignat{'' if number_equations else '*'}}}{{{5 + max_order}}}"

    for k, (j, c) in enumerate(zip(js, cs)):
        if k != 0:
            s += r" \\"
        s += "\n  "

        cop = "+" if c >= 0 else "-"
        if fraction:
            cf = Fraction(abs(c))
            if limit_denominator is not None:
                cf = cf.limit_denominator(limit_denominator)
            else:
                cf = cf.limit_denominator()
            cc = rf"\frac{{{cf.numerator}}}{{{cf.denominator}}}"
        else:
            cc = abs(c)

        if j == 0:
            s += f"&{cop}& {cc} " r"&&&\phantom{{}={}} u_j"
            continue

        op = "+" if j >= 0 else "-"
        s += rf"&{cop}& {cc} &\bigg(u_{{j {op} {abs(j)}}} &&= u_j &"

        hh = "h" if abs(j) == 1 else f"({abs(j)} h)"

        for i in range(1, max_order + 2):
            op = "-" if j < 0 and i % 2 == 1 else "+"
            s += rf" &{op}{{}}& \frac{{{hh}^{i}}}{{{i}!}} u_j^{{({i})}}"

        s += r"\bigg)"

    s += "\n" rf"\end{{alignat{'' if number_equations else '*'}}}"

    return s
