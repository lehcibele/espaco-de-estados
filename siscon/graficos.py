"""Gráficos em matplotlib (backend Agg) no estilo visual do projeto."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

AZUL = "#0b5cad"
LARANJA = "#c2410c"
CINZA = "#6b7280"
VERDE = "#15803d"
GRADE = "#e5e7eb"
PALETA = ["#0b5cad", "#c2410c", "#15803d", "#7c3aed", "#b45309", "#0e7490"]

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9.5, "axes.edgecolor": "#9ca3af",
    "axes.titlesize": 10.5, "axes.titleweight": "bold", "axes.spines.top": False,
    "axes.spines.right": False, "figure.facecolor": "white", "axes.facecolor": "white",
})


def _estilo(ax, titulo=None, xlabel=None, ylabel=None):
    ax.grid(True, color=GRADE, lw=0.8)
    ax.set_axisbelow(True)
    if titulo:
        ax.set_title(titulo, loc="left")
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)


def plano_de_polos(planta, projeto=None, discreto=False, titulo=None, rotulo_projeto="Polos do projeto"):
    """Plano s (ou plano z com o círculo unitário): × planta, ● projeto."""
    planta = np.asarray(planta, dtype=complex)
    fig, ax = plt.subplots(figsize=(5.6, 3.9) if not discreto else (4.6, 4.2))
    todos = planta if projeto is None else np.concatenate([planta, np.asarray(projeto, dtype=complex)])
    if discreto:
        th = np.linspace(0, 2 * np.pi, 400)
        ax.plot(np.cos(th), np.sin(th), color=CINZA, lw=1.2, ls="--", label="Círculo unitário")
        lim = max(1.3, float(np.max(np.abs(todos))) * 1.15)
        ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_aspect("equal", adjustable="box")
    else:
        re_min, re_max = float(np.min(todos.real)), float(np.max(todos.real))
        folga = max(1.0, 0.12 * (re_max - re_min))
        ax.set_xlim(min(re_min - folga, -1.0), max(re_max + folga, 1.0))
        im = max(1.0, float(np.max(np.abs(todos.imag))) * 1.6)
        ax.set_ylim(-im, im)
    ax.axhline(0, color="#374151", lw=0.9); ax.axvline(0, color="#374151", lw=0.9)
    ax.scatter(planta.real, planta.imag, marker="x", s=80, color=CINZA, lw=2, label="Polos da planta", zorder=3)
    if projeto is not None:
        p = np.asarray(projeto, dtype=complex)
        ax.scatter(p.real, p.imag, marker="o", s=70, facecolor="white", edgecolor=LARANJA, lw=2,
                   label=rotulo_projeto, zorder=4)
    _estilo(ax, titulo or ("Plano z" if discreto else "Plano s"),
            "Re(z)" if discreto else "Re(s)", "Im(z)" if discreto else "Im(s)")
    ax.legend(loc="best", frameon=True, fontsize=8.5)
    fig.tight_layout()
    return fig


def _curva(ax, t, y, discreto, cor, rotulo=None):
    if discreto:
        ax.step(t, y, where="post", color=cor, lw=1.6, label=rotulo)
        ax.plot(t, y, "o", color=cor, ms=3)
    else:
        ax.plot(t, y, color=cor, lw=2, label=rotulo)


def resposta_degrau(sim: dict, titulo="Saída y(t) para o degrau r"):
    t, y, ref, disc = sim["t"], sim["y"], sim["ref"], sim["discreto"]
    fig, ax = plt.subplots(figsize=(6.2, 3.5))
    ax.axhspan(ref * 0.98, ref * 1.02, color="#dbeafe", alpha=0.7, label="Faixa de ±2 %")
    ax.axhline(ref, color=LARANJA, ls="--", lw=1.4, label="Referência r")
    _curva(ax, t, y, disc, AZUL, "Saída y")
    ts = sim["metricas"]["ts"]
    if ts is not None and ts > t[0]:
        ax.axvline(ts, color=VERDE, ls=":", lw=1.4, label=f"Acomodação ≈ {ts:.2f}".replace(".", ","))
    _estilo(ax, titulo, sim.get("xlabel", "tempo (s)"), "y")
    ax.legend(loc="lower right", fontsize=8.5)
    fig.tight_layout()
    return fig


def sinal_controle(sim: dict):
    fig, ax = plt.subplots(figsize=(6.2, 3.2))
    _curva(ax, sim["t"], sim["u"], sim["discreto"], VERDE)
    _estilo(ax, "Sinal de controle u", sim.get("xlabel", "tempo (s)"), "u")
    fig.tight_layout()
    return fig


def estados(sim: dict):
    x = sim["x"]
    fig, ax = plt.subplots(figsize=(6.2, 3.2))
    n = x.shape[1]
    for i in range(n):
        nome = f"x{i + 1}" if i < n - 1 else "ξ (integrador)"
        _curva(ax, sim["t"], x[:, i], sim["discreto"], PALETA[i % len(PALETA)], nome)
    _estilo(ax, "Estados da malha fechada", sim.get("xlabel", "tempo (s)"), "valor")
    ax.legend(fontsize=8.5, ncol=2)
    fig.tight_layout()
    return fig


def erro_observador(sim: dict):
    fig, ax = plt.subplots(figsize=(6.2, 3.3))
    e = sim["e"]
    for i in range(e.shape[1]):
        _curva(ax, sim["t"], e[:, i], sim["discreto"], PALETA[i % len(PALETA)], f"e{i + 1} = x{i + 1} − x̂{i + 1}")
    ax.axhline(0, color="#374151", lw=0.9)
    _estilo(ax, "Erro de estimação (começa em e(0) = 1)", sim.get("xlabel", "tempo (s)"), "erro")
    ax.legend(fontsize=8.5, ncol=2)
    fig.tight_layout()
    return fig


def dinamica_conjunta(sim: dict):
    n = sim["x"].shape[1]
    fig, ax = plt.subplots(figsize=(6.2, 3.3))
    for i in range(n):
        _curva(ax, sim["t_conj"], sim["x"][:, i], sim["discreto"], PALETA[i % len(PALETA)], f"x{i + 1}")
    ax.axhline(0, color="#374151", lw=0.9)
    _estilo(ax, "Estados da planta com u = K·x̂ (x(0) = 1, x̂(0) = 0)", sim.get("xlabel", "tempo (s)"), "x")
    ax.legend(fontsize=8.5, ncol=3)
    fig.tight_layout()
    return fig
