"""Conversão de números, matrizes, polinômios e polos para LaTeX (vírgula decimal)."""
from __future__ import annotations

import numpy as np


def n(x, casas: int = 4) -> str:
    """Número com vírgula decimal, sem zeros sobrando."""
    x = float(np.real(x))
    if abs(x) < 5 * 10 ** (-(casas + 1)):
        x = 0.0
    s = f"{x:.{casas}f}".rstrip("0").rstrip(".")
    if s in ("-0", ""):
        s = "0"
    return s.replace(".", "{,}")


def mat(a, casas: int = 4) -> str:
    a = np.atleast_2d(np.asarray(a, dtype=float))
    corpo = r" \\ ".join(" & ".join(n(x, casas) for x in linha) for linha in a)
    return r"\begin{bmatrix} " + corpo + r" \end{bmatrix}"


def poli(coefs, var: str = "s", casas: int = 4) -> str:
    coefs = np.asarray(coefs, dtype=float)
    g = len(coefs) - 1
    termos = []
    for i, c in enumerate(coefs):
        e = g - i
        if abs(c) < 1e-12:
            continue
        a = abs(c)
        if e == 0:
            corpo = n(a, casas)
        else:
            coef = "" if abs(a - 1) < 1e-12 else n(a, casas)
            corpo = coef + (var if e == 1 else f"{var}^{{{e}}}")
        termos.append(("-" if c < 0 else "+", corpo))
    if not termos:
        return "0"
    s = ("-" if termos[0][0] == "-" else "") + termos[0][1]
    for sinal, corpo in termos[1:]:
        s += f" {sinal} {corpo}"
    return s


def polos(ps, casas: int = 4, tol: float = 1e-6) -> str:
    """-1 ± 0,1i,  -5,  -12  (cada par conjugado aparece uma vez)."""
    saida = []
    for p in sorted(np.asarray(ps, dtype=complex), key=lambda z: (round(z.real, 5), round(z.imag, 5))):
        if p.imag < -tol:
            continue
        if p.imag > tol:
            saida.append(f"{n(p.real, casas)} \\pm {n(p.imag, casas)}i")
        else:
            saida.append(n(p.real, casas))
    return r",\;\; ".join(saida)


def produto_polos(ps, var: str = "s", casas: int = 4) -> str:
    """(s + 5)(s + 12)… com os pares conjugados agrupados."""
    fat = []
    for p in sorted(np.asarray(ps, dtype=complex), key=lambda z: (round(z.real, 5), round(z.imag, 5))):
        if p.imag < -1e-6:
            continue
        if p.imag > 1e-6:
            fat.append(f"(({var} {'+' if -p.real >= 0 else '-'} {n(abs(p.real), casas)})^2 + {n(p.imag ** 2, casas)})")
        else:
            fat.append(f"({var} {'+' if -p.real >= 0 else '-'} {n(abs(p.real), casas)})")
    return "".join(fat)


def vetor_linha(v, casas: int = 4) -> str:
    return mat(np.asarray(v, dtype=float).reshape(1, -1), casas)
