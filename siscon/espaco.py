"""Espaço de estados SISO: formas canônicas, análise, Ackermann, observador, seguidor e simulação.

Convenção da disciplina (folha de fórmulas DCA-3701):
    u = K x,   K = −[0 … 0 1] U⁻¹ q_c(A),   malha fechada A + B K
    L = q_o(A) V⁻¹ [0 … 0 1]ᵀ,              erro do observador A − L C
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import signal
from scipy.linalg import expm

from .nucleo import (
    ErroEntrada,
    autovalores,
    classificar_estabilidade,
    faddeev_leverrier,
    limpar,
    polinomio_dos_polos,
)


@dataclass
class Sistema:
    a: np.ndarray
    b: np.ndarray | None
    c: np.ndarray | None
    discreto: bool = False

    @property
    def n(self) -> int:
        return self.a.shape[0]


# --------------------------------------------------------------------------- formas canônicas
def formas_canonicas(num: np.ndarray, den: np.ndarray) -> dict:
    """Forma canônica controlável e observável de G = N/D (folha de fórmulas)."""
    den = np.asarray(den, dtype=float)
    num = np.asarray(num, dtype=float)
    n = len(den) - 1
    if n < 1:
        raise ErroEntrada("O denominador precisa ter grau 1 ou maior.")
    if len(num) > n:
        raise ErroEntrada(
            "G deve ser estritamente própria: o grau do numerador precisa ser menor que o do denominador."
        )
    alfa = den[1:] / den[0]                                    # α₁ … αₙ
    beta = np.concatenate([np.zeros(n - len(num)), num]) / den[0]  # β₁ … βₙ

    ac = np.zeros((n, n))
    ac[np.arange(n - 1), np.arange(1, n)] = 1.0
    ac[-1, :] = -alfa[::-1]
    bc = np.zeros((n, 1)); bc[-1, 0] = 1.0
    cc = beta[::-1].reshape(1, n)

    ao = np.zeros((n, n))
    ao[np.arange(1, n), np.arange(n - 1)] = 1.0
    ao[:, -1] = -alfa[::-1]
    bo = beta[::-1].reshape(n, 1)
    co = np.zeros((1, n)); co[0, -1] = 1.0

    return {
        "n": n, "alfa": alfa, "beta": beta, "num": num / den[0], "den": den / den[0],
        "controlavel": Sistema(ac, bc, cc),
        "observavel": Sistema(ao, bo, co),
    }


def volta_para_G(s: Sistema) -> tuple[np.ndarray, np.ndarray]:
    """C(sI − A)⁻¹B de volta para coeficientes de N e D (conferência da forma canônica)."""
    num, den = signal.ss2tf(s.a, s.b, s.c, np.zeros((1, 1)))
    num = limpar(num[0], 1e-9)
    nz = np.flatnonzero(np.abs(num) > 1e-9)
    return (num[nz[0]:] if nz.size else np.array([0.0])), den


# --------------------------------------------------------------------------- discretização
def discretizar_soz(a: np.ndarray, b: np.ndarray, T: float) -> dict:
    """Segurador de ordem zero pela matriz aumentada: exp([[A T, B T],[0, 0]]) = [[G, H],[0, I]]."""
    n = a.shape[0]
    m = np.zeros((n + 1, n + 1))
    m[:n, :n] = a * T
    m[:n, n:] = b * T
    e = expm(m)
    return {"T": T, "M": m, "E": e, "G": limpar(e[:n, :n], 1e-12), "H": limpar(e[:n, n:], 1e-12)}


# --------------------------------------------------------------------------- análise
def caracteristico(a: np.ndarray, discreto: bool) -> dict:
    coefs, passos = faddeev_leverrier(a)
    polos = autovalores(a)
    return {"coefs": coefs, "passos": passos, "polos": polos,
            "estabilidade": classificar_estabilidade(polos, discreto)}


def controlabilidade(a: np.ndarray, b: np.ndarray) -> dict:
    n = a.shape[0]
    colunas = [b]
    for _ in range(1, n):
        colunas.append(a @ colunas[-1])
    u = limpar(np.hstack(colunas), 1e-12)
    posto = int(np.linalg.matrix_rank(u))
    completa = posto == n
    return {"colunas": colunas, "U": u, "det": float(np.linalg.det(u)), "posto": posto,
            "completa": completa, "inversa": limpar(np.linalg.inv(u), 1e-12) if completa else None}


def observabilidade(a: np.ndarray, c: np.ndarray) -> dict:
    n = a.shape[0]
    linhas = [c]
    for _ in range(1, n):
        linhas.append(linhas[-1] @ a)
    v = limpar(np.vstack(linhas), 1e-12)
    posto = int(np.linalg.matrix_rank(v))
    completa = posto == n
    return {"linhas": linhas, "V": v, "det": float(np.linalg.det(v)), "posto": posto,
            "completa": completa, "inversa": limpar(np.linalg.inv(v), 1e-12) if completa else None}


# --------------------------------------------------------------------------- Ackermann
def avaliar_polinomio_em_matriz(a: np.ndarray, coefs: np.ndarray) -> dict:
    """q(A) = Σ cₖ·A^(g−k), devolvendo cada parcela."""
    n = a.shape[0]
    g = len(coefs) - 1
    pot = [np.eye(n)]
    for _ in range(g):
        pot.append(pot[-1] @ a)
    termos = [{"c": float(c), "e": g - k, "P": pot[g - k], "parcela": float(c) * pot[g - k]}
              for k, c in enumerate(coefs)]
    total = limpar(sum(t["parcela"] for t in termos), 1e-10)
    return {"termos": termos, "total": total}


def alocar_realimentacao(a: np.ndarray, b: np.ndarray, polos) -> dict:
    n = a.shape[0]
    ctrl = controlabilidade(a, b)
    if not ctrl["completa"]:
        return {"viavel": False, "ctrl": ctrl,
                "motivo": "O par (A, B) não é controlável: a matriz U é singular e os polos não podem ser alocados livremente."}
    qc = polinomio_dos_polos(polos)
    aval = avaliar_polinomio_em_matriz(a, qc)
    sel = np.zeros((1, n)); sel[0, -1] = 1.0
    inter = limpar(sel @ ctrl["inversa"], 1e-12)
    k = limpar(-inter @ aval["total"], 1e-10)
    malha = a + b @ k
    return {"viavel": True, "ctrl": ctrl, "qc": qc, "aval": aval, "sel": sel, "inter": inter,
            "K": k, "malha": malha, "polos_obtidos": autovalores(malha),
            "polos_desejados": np.asarray(polos, dtype=complex)}


def alocar_observador(a: np.ndarray, c: np.ndarray, polos) -> dict:
    n = a.shape[0]
    obs = observabilidade(a, c)
    if not obs["completa"]:
        return {"viavel": False, "obs": obs,
                "motivo": "O par (A, C) não é observável: a matriz V é singular e os polos do observador não podem ser alocados livremente."}
    qo = polinomio_dos_polos(polos)
    aval = avaliar_polinomio_em_matriz(a, qo)
    sel = np.zeros((n, 1)); sel[-1, 0] = 1.0
    inter = limpar(obs["inversa"] @ sel, 1e-12)
    l = limpar(aval["total"] @ inter, 1e-10)
    erro = a - l @ c
    return {"viavel": True, "obs": obs, "qo": qo, "aval": aval, "sel": sel, "inter": inter,
            "L": l, "erro": erro, "polos_obtidos": autovalores(erro),
            "polos_desejados": np.asarray(polos, dtype=complex)}


# --------------------------------------------------------------------------- seguidor
def sistema_aumentado(s: Sistema) -> dict:
    """Integrador do erro: ξ' = r − y (contínuo) ou ξ(k+1) = ξ(k) + r − y(k) (discreto)."""
    n = s.n
    canto = 1.0 if s.discreto else 0.0
    aa = np.zeros((n + 1, n + 1))
    aa[:n, :n] = s.a
    aa[n, :n] = -s.c[0]
    aa[n, n] = canto
    ba = np.vstack([s.b, [[0.0]]])
    ref = np.zeros((n + 1, 1)); ref[n, 0] = 1.0
    ca = np.hstack([s.c, [[0.0]]])
    return {"A": aa, "B": ba, "ref": ref, "C": ca, "discreto": s.discreto}


def projetar_seguidor(s: Sistema, polos) -> dict:
    n = s.n
    aum = sistema_aumentado(s)
    if len(polos) != n + 1:
        raise ErroEntrada(
            f"O seguidor tem {n + 1} polos (planta de ordem {n} + o integrador do erro); você informou {len(polos)}."
        )
    aloc = alocar_realimentacao(aum["A"], aum["B"], polos)
    if not aloc["viavel"]:
        return {"viavel": False, "aumentado": aum, "aloc": aloc,
                "motivo": "O sistema aumentado não é controlável (a planta tem um zero em "
                          + ("z = 1" if s.discreto else "s = 0")
                          + "), então o seguidor com integrador não é possível."}
    kf = aloc["K"]
    malha = aloc["malha"]
    nucleo = (np.eye(n + 1) - malha) if s.discreto else (-malha)
    ganho = float((aum["C"] @ np.linalg.solve(nucleo, aum["ref"]))[0, 0])
    return {"viavel": True, "aumentado": aum, "aloc": aloc, "K": kf[:, :n], "kI": float(kf[0, n]),
            "Kf": kf, "malha": malha, "ganho_estatico": ganho,
            "polos_obtidos": aloc["polos_obtidos"], "polos_desejados": np.asarray(polos, dtype=complex)}


# --------------------------------------------------------------------------- simulação
def horizonte(polos, discreto: bool) -> float:
    """Tempo final (contínuo) ou número de amostras (discreto) que mostra o regime permanente."""
    p = np.asarray(polos, dtype=complex)
    if discreto:
        r = float(np.max(np.abs(p))) if p.size else 0.5
        if r >= 1:
            return 40
        return int(np.clip(np.ceil(6 / max(-np.log(max(r, 1e-3)), 0.05)), 15, 120))
    lenta = float(np.min(np.abs(p.real[np.abs(p.real) > 1e-9]))) if np.any(np.abs(p.real) > 1e-9) else 0.2
    return float(np.clip(10.0 / lenta, 2.0, 200.0))


def _simular_linear(a, b, c, x0, entrada, discreto, fim, T=1.0):
    """Resposta de x⁺ = A x + B r (ou ẋ) com saída y = C x; ``entrada`` é um escalar constante."""
    if discreto:
        n_amostras = int(fim)
        x = np.array(x0, dtype=float).reshape(-1, 1)
        xs, ys = [], []
        for _ in range(n_amostras + 1):
            xs.append(x.ravel()); ys.append((c @ x).ravel())
            x = a @ x + b * entrada
        return np.arange(n_amostras + 1) * T, np.array(ys), np.array(xs)
    t = np.linspace(0.0, fim, 900)
    sis = signal.StateSpace(a, b, c, np.zeros((c.shape[0], b.shape[1])))
    t, y, x = signal.lsim(sis, U=np.full_like(t, entrada), T=t, X0=np.array(x0, dtype=float).ravel())
    return t, np.atleast_2d(y.T).T if y.ndim == 1 else y, x


def metricas_degrau(t, y, ref=1.0) -> dict:
    y = np.asarray(y, dtype=float).ravel()
    yf = float(y[-1])
    sobre = None
    if abs(ref) > 1e-12:
        sg = 1.0 if ref > 0 else -1.0
        sobre = max(0.0, (float(np.max(y * sg)) - abs(ref)) / abs(ref) * 100.0)
    ts = None
    faixa = 0.02 * max(abs(ref), 1e-12)
    fora = np.flatnonzero(np.abs(y - ref) > faixa)
    if fora.size == 0:
        ts = float(t[0])
    elif fora[-1] + 1 < len(t):
        ts = float(t[fora[-1] + 1])
    return {"final": yf, "sobressinal": sobre, "ts": ts, "erro_final": float(ref - yf)}


def simular_seguidor(seg: dict, discreto: bool, T: float = 1.0, ref: float = 1.0) -> dict:
    aum, kf, malha = seg["aumentado"], seg["Kf"], seg["malha"]
    fim = horizonte(seg["polos_obtidos"], discreto)
    saidas = np.vstack([aum["C"], kf])  # y e u
    n = malha.shape[0]
    t, sa, xs = _simular_linear(malha, aum["ref"], saidas, np.zeros(n), ref, discreto, fim, T)
    y, u = sa[:, 0], sa[:, 1]
    return {"t": t, "y": y, "u": u, "x": xs, "ref": ref, "discreto": discreto,
            "metricas": metricas_degrau(t, y, ref)}


def simular_observador(s: Sistema, K, L, polos_erro, discreto: bool, T: float = 1.0) -> dict:
    """Erro de estimação e, havendo K, a dinâmica conjunta (x, e) com u = K x̂."""
    n = s.n
    e0 = np.ones(n)
    fim = horizonte(polos_erro, discreto)
    erro_a = s.a - L @ s.c
    t, e, _ = _simular_linear(erro_a, np.zeros((n, 1)), np.eye(n), e0, 0.0, discreto, fim, T)
    out = {"t": t, "e": e, "discreto": discreto}
    if K is not None:
        aj = np.block([[s.a + s.b @ K, -s.b @ K], [np.zeros((n, n)), erro_a]])
        x0 = np.concatenate([np.ones(n), e0])
        t2, xe, _ = _simular_linear(aj, np.zeros((2 * n, 1)), np.eye(2 * n), x0, 0.0, discreto,
                                    max(fim, horizonte(np.linalg.eigvals(s.a + s.b @ K), discreto)), T)
        out.update({"t_conj": t2, "x": xe[:, :n], "e_conj": xe[:, n:], "A_conj": aj,
                    "polos_conj": autovalores(aj)})
    return out
