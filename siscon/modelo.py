"""Do formulário (spec) ao resultado numérico completo, sem nada de interface.

``spec`` é um dicionário com as chaves:
  dominio   'continuo' | 'discreto' | 'discretizar'
  periodo   texto, período de amostragem T (só em 'discretizar')
  fonte     'matrizes' | 'transferencia'
  A, B, C   textos das matrizes (fonte 'matrizes')
  num, den  textos de N(s) e D(s)  (fonte 'transferencia')
  forma     'controlavel' | 'observavel'  (forma canônica usada no projeto)
  objetivo  'analise' | 'realimentacao' | 'observador' | 'completo' | 'seguidor'
  polosK, polosL, polosS   textos dos polos desejados
"""
from __future__ import annotations

from . import espaco as E
from .nucleo import (
    ErroEntrada,
    ler_coluna,
    ler_linha,
    ler_polinomio,
    ler_polos,
    ler_quadrada,
    _numero,
)

OBJETIVOS = {
    "analise": "Análise (polos, estabilidade, controlabilidade, observabilidade)",
    "realimentacao": "Realimentação de estados K",
    "observador": "Observador de estados L",
    "completo": "Realimentação K + observador L",
    "seguidor": "Seguidor de referência para degrau",
}


def _xlabel(dominio: str) -> str:
    return "amostra k" if dominio == "discreto" else "tempo (s)"


def _montar_sistema(spec: dict) -> tuple[E.Sistema, dict]:
    extra: dict = {}
    if spec.get("fonte") == "transferencia":
        num = ler_polinomio(spec.get("num", ""), "numerador")
        den = ler_polinomio(spec.get("den", ""), "denominador")
        fc = E.formas_canonicas(num, den)
        forma = spec.get("forma", "controlavel")
        sis = fc[forma]
        extra["tf"] = {**fc, "forma": forma}
        extra["tf"]["volta"] = {k: E.volta_para_G(fc[k]) for k in ("controlavel", "observavel")}
        return E.Sistema(sis.a.copy(), sis.b.copy(), sis.c.copy()), extra

    a = ler_quadrada(spec.get("A", ""), "A")
    n = a.shape[0]
    b = ler_coluna(spec["B"], n, "B") if (spec.get("B") or "").strip() else None
    c = ler_linha(spec["C"], n, "C") if (spec.get("C") or "").strip() else None
    return E.Sistema(a, b, c), extra


def calcular(spec: dict) -> dict:
    """Resolve o problema inteiro. Levanta ``ErroEntrada`` com mensagem pronta para o estudante."""
    obj = spec.get("objetivo", "analise")
    dominio = spec.get("dominio", "continuo")
    orig, extra = _montar_sistema(spec)
    res: dict = {"spec": spec, "objetivo": obj, "dominio": dominio, "orig": orig, **extra, "T": 1.0}

    proj = orig
    if dominio == "discreto":
        orig.discreto = True
        proj = orig
    elif dominio == "discretizar":
        T = _numero(spec.get("periodo", "1"))
        if T <= 0:
            raise ErroEntrada("O período de amostragem T deve ser positivo.")
        if orig.b is None:
            raise ErroEntrada("Para discretizar, informe a matriz B.")
        d = E.discretizar_soz(orig.a, orig.b, T)
        res["disc"] = d
        res["T"] = T
        proj = E.Sistema(d["G"], d["H"], None if orig.c is None else orig.c.copy(), discreto=True)
    res["proj"] = proj
    disc = proj.discreto

    res["car"] = E.caracteristico(proj.a, disc)

    if obj in ("analise", "realimentacao", "completo") and proj.b is not None:
        res["ctrl"] = E.controlabilidade(proj.a, proj.b)
    if obj in ("analise", "observador", "completo") and proj.c is not None:
        res["obs"] = E.observabilidade(proj.a, proj.c)

    n = proj.n
    if obj in ("realimentacao", "completo"):
        if proj.b is None:
            raise ErroEntrada("Informe a matriz B.")
        res["K"] = E.alocar_realimentacao(proj.a, proj.b, ler_polos(spec.get("polosK"), n))
    if obj in ("observador", "completo"):
        if proj.c is None:
            raise ErroEntrada("Informe a matriz C.")
        res["L"] = E.alocar_observador(proj.a, proj.c, ler_polos(spec.get("polosL"), n))
    if obj == "seguidor":
        if proj.b is None or proj.c is None:
            raise ErroEntrada("O seguidor precisa de B e C.")
        res["seg"] = E.projetar_seguidor(proj, ler_polos(spec.get("polosS"), n + 1))
        if res["seg"]["viavel"]:
            res["sim_seg"] = E.simular_seguidor(res["seg"], disc, res["T"])
            res["sim_seg"]["xlabel"] = _xlabel(dominio)

    if res.get("L", {}).get("viavel"):
        k = res["K"]["K"] if res.get("K", {}).get("viavel") else None
        res["sim_obs"] = E.simular_observador(proj, k, res["L"]["L"], res["L"]["polos_obtidos"], disc, res["T"])
        res["sim_obs"]["xlabel"] = _xlabel(dominio)
    return res
