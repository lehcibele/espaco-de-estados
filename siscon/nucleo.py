"""Leitura das entradas do usuário e utilitários numéricos básicos.

Convenções de entrada (iguais às da calculadora de controle):
  * matrizes: ``;`` ou Enter separam linhas, espaço separa elementos, vírgula decimal é aceita;
  * polos: ``-1±0,1i, -5, -12`` (``±`` abre um par conjugado; ``;`` ou ``, `` separam polos);
  * G(s): expressão (``s(s+3)``, ``(s+2)^2``) ou lista de coeficientes (maior potência primeiro).
"""
from __future__ import annotations

import re
from fractions import Fraction

import numpy as np
import sympy as sp
from sympy.parsing.sympy_parser import (
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)


class ErroEntrada(ValueError):
    """Entrada inválida: a mensagem já vem pronta para ser mostrada ao estudante."""


# --------------------------------------------------------------------------- números
def _numero(token: str) -> float:
    t = token.strip().replace("−", "-").replace(",", ".")
    try:
        return float(Fraction(t)) if "/" in t else float(t)
    except (ValueError, ZeroDivisionError):
        raise ErroEntrada(f"Número inválido: “{token}”.") from None


def limpar(x, tol: float = 1e-10):
    """Zera ruído numérico (|x| < tol) preservando o formato."""
    x = np.array(x, dtype=float)
    x[np.abs(x) < tol] = 0.0
    return x


# --------------------------------------------------------------------------- matrizes
def ler_matriz(txt: str, nome: str = "matriz") -> np.ndarray:
    txt = (txt or "").strip()
    if not txt:
        raise ErroEntrada(f"Informe a {nome}.")
    linhas = [l for l in re.split(r"[;\n]", txt) if l.strip()]
    dados = [[_numero(t) for t in l.split()] for l in linhas]
    if len({len(l) for l in dados}) != 1:
        raise ErroEntrada(f"As linhas da {nome} têm quantidades diferentes de elementos.")
    return np.array(dados, dtype=float)


def ler_quadrada(txt: str, nome: str = "A") -> np.ndarray:
    m = ler_matriz(txt, f"matriz {nome}")
    if m.shape[0] != m.shape[1]:
        raise ErroEntrada(f"A matriz {nome} deve ser quadrada (veio {m.shape[0]}×{m.shape[1]}).")
    return m


def ler_coluna(txt: str, n: int, nome: str = "B") -> np.ndarray:
    m = ler_matriz(txt, f"matriz {nome}")
    if m.shape[0] == 1 and n > 1:
        m = m.T
    if m.shape != (n, 1):
        raise ErroEntrada(f"{nome} deve ter {n} linha(s) e 1 coluna (veio {m.shape[0]}×{m.shape[1]}).")
    return m


def ler_linha(txt: str, n: int, nome: str = "C") -> np.ndarray:
    m = ler_matriz(txt, f"matriz {nome}")
    if m.shape[1] == 1 and n > 1:
        m = m.T
    if m.shape != (1, n):
        raise ErroEntrada(f"{nome} deve ter 1 linha e {n} coluna(s) (veio {m.shape[0]}×{m.shape[1]}).")
    return m


# --------------------------------------------------------------------------- polos
_RE_POLO = re.compile(r"^([+-]?\d*\.?\d+)(?:(±|[+-])(\d*\.?\d*)i)?$")


def ler_polos(txt: str, esperado: int | None = None) -> np.ndarray:
    """Lê ``-1±0,1i, -5, -12`` e devolve o vetor complexo de polos."""
    txt = (txt or "").strip().replace("−", "-").replace("j", "i")
    if not txt:
        raise ErroEntrada("Informe os polos desejados.")
    polos: list[complex] = []
    for tok in re.split(r";|,\s+|,(?=[+\-])", txt):
        t = tok.strip().replace(" ", "").replace(",", ".")
        if not t:
            continue
        m = _RE_POLO.match(t)
        if not m:
            raise ErroEntrada(f"Polo inválido: “{tok.strip()}”. Exemplos: -5   ou   -1±0,1i")
        a = float(m.group(1))
        if m.group(2) is None:
            polos.append(complex(a, 0.0))
            continue
        b = 1.0 if m.group(3) == "" else float(m.group(3))
        if m.group(2) == "±":
            polos += [complex(a, b), complex(a, -b)]
        else:
            polos.append(complex(a, b if m.group(2) == "+" else -b))
    if esperado is not None and len(polos) != esperado:
        raise ErroEntrada(
            f"Informe {esperado} polo(s): você informou {len(polos)}. Use ± para um par conjugado."
        )
    return np.array(polos, dtype=complex)


# --------------------------------------------------------------------------- polinômios
_S = sp.Symbol("s")
_TRANSF = standard_transformations + (implicit_multiplication_application,)


def ler_polinomio(txt: str, nome: str = "polinômio") -> np.ndarray:
    """Coeficientes (maior potência primeiro) de uma expressão em ``s`` ou de uma lista."""
    t = (txt or "").strip().replace("−", "-").replace("^", "**")
    if not t:
        raise ErroEntrada(f"Informe o {nome}.")
    if re.search(r"[sSzZ]", t):
        t = re.sub(r"[zZ]", "s", t).replace("S", "s")
        try:
            expr = parse_expr(t.replace(",", "."), local_dict={"s": _S}, transformations=_TRANSF)
            coefs = [float(c) for c in sp.Poly(sp.expand(expr), _S).all_coeffs()]
        except Exception:  # noqa: BLE001 - qualquer falha de parsing vira mensagem amigável
            raise ErroEntrada(f"Não consegui interpretar o {nome}: “{txt}”. Exemplo: s(s+3)") from None
    else:
        coefs = [_numero(x) for x in t.split()]
    coefs = np.array(coefs, dtype=float)
    nz = np.flatnonzero(np.abs(coefs) > 1e-14)
    if nz.size == 0:
        raise ErroEntrada(f"O {nome} não pode ser nulo.")
    return coefs[nz[0]:]


def polinomio_dos_polos(polos) -> np.ndarray:
    """Coeficientes reais de ∏(s − pᵢ)."""
    c = np.poly(np.asarray(polos, dtype=complex))
    return limpar(np.real(c), 1e-12)


def faddeev_leverrier(a: np.ndarray):
    """Polinômio característico det(sI − A) e os passos do algoritmo.

    M₁ = I;  cₖ = −tr(A·Mₖ)/k;  Mₖ₊₁ = A·Mₖ + cₖ·I.
    """
    n = a.shape[0]
    m = np.eye(n)
    coefs = [1.0]
    passos = []
    for k in range(1, n + 1):
        am = a @ m
        tr = float(np.trace(am))
        ck = -tr / k
        passos.append({"k": k, "M": m.copy(), "AM": am, "tr": tr, "c": ck})
        m = am + ck * np.eye(n)
        coefs.append(ck)
    return limpar(np.array(coefs)), passos


# --------------------------------------------------------------------------- polos numéricos
def limpar_polos(p, tol: float = 1e-4) -> np.ndarray:
    """Remove ruído de raízes múltiplas (parte imaginária espúria) e ordena para exibição."""
    p = np.array(p, dtype=complex)
    re_ = np.where(np.abs(p.real) < 1e-9, 0.0, p.real)
    im_ = np.where(np.abs(p.imag) < tol * (1 + np.abs(re_)), 0.0, p.imag)
    z = re_ + 1j * im_
    return np.array(sorted(z, key=lambda v: (round(v.real, 5), round(v.imag, 5))), dtype=complex)


def autovalores(a: np.ndarray) -> np.ndarray:
    return limpar_polos(np.linalg.eigvals(a))


def mesmos_polos(p, q, tol: float = 2e-3) -> bool:
    """Compara dois conjuntos de polos, sem depender da ordem."""
    p, q = list(np.asarray(p, dtype=complex)), list(np.asarray(q, dtype=complex))
    if len(p) != len(q):
        return False
    for z in p:
        if not q:
            return False
        j = int(np.argmin([abs(z - w) for w in q]))
        if abs(z - q[j]) > tol * (1 + abs(z)):
            return False
        q.pop(j)
    return True


def classificar_estabilidade(polos, discreto: bool) -> str:
    """'estavel', 'marginal' ou 'instavel'."""
    polos = np.asarray(polos, dtype=complex)
    folga = (1 - np.abs(polos)) if discreto else (-polos.real)
    if np.all(folga > 1e-9):
        return "estavel"
    if np.all(folga > -1e-9):
        return "marginal"
    return "instavel"
