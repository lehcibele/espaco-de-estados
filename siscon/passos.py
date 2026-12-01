"""Interface da resolução passo a passo (a única camada que fala com o Streamlit)."""
from __future__ import annotations

import numpy as np
import streamlit as st

from . import graficos as G
from .formatacao import mat, n, poli, polos as fpolos, produto_polos, vetor_linha
from .nucleo import mesmos_polos

CTRL_GERAL = (
    r"\mathbf{A}=\begin{bmatrix}0&1&\cdots&0&0\\0&0&\cdots&0&0\\ \vdots&\vdots&\ddots&\vdots&\vdots\\0&0&\cdots&0&1\\"
    r"-\alpha_n&-\alpha_{n-1}&\cdots&-\alpha_2&-\alpha_1\end{bmatrix},\;"
    r"\mathbf{B}=\begin{bmatrix}0\\0\\ \vdots\\0\\1\end{bmatrix},\;"
    r"\mathbf{C}=\begin{bmatrix}\beta_n&\beta_{n-1}&\cdots&\beta_2&\beta_1\end{bmatrix}"
)
OBS_GERAL = (
    r"\mathbf{A}=\begin{bmatrix}0&\cdots&0&-\alpha_n\\1&\cdots&0&-\alpha_{n-1}\\ \vdots&\ddots&\vdots&\vdots\\"
    r"0&\cdots&1&-\alpha_1\end{bmatrix},\;"
    r"\mathbf{B}=\begin{bmatrix}\beta_n\\\beta_{n-1}\\ \vdots\\\beta_1\end{bmatrix},\;"
    r"\mathbf{C}=\begin{bmatrix}0&\cdots&0&1\end{bmatrix}"
)


class _Numeracao:
    def __init__(self):
        self.i = 0

    def __call__(self, titulo: str) -> str:
        self.i += 1
        return f"Passo {self.i} · {titulo}"


def eq(tex: str):
    st.latex(tex)


def ok(msg: str):
    st.success(msg, icon="✅")


def falha(msg: str):
    st.error(msg, icon="⚠️")


def fig(f):
    st.pyplot(f, clear_figure=True)


def veredito(positivo: bool, sim: str, nao: str):
    (ok if positivo else falha)(sim if positivo else nao)


# --------------------------------------------------------------------------- passo 1
def passo_sistema(res, num):
    orig, proj = res["orig"], res["proj"]
    dom = res["dominio"]
    var = "z" if orig.discreto else "s"
    with st.expander(num("Sistema em espaço de estados"), expanded=True):
        tf = res.get("tf")
        if tf:
            st.markdown(f"Dado $G({var}) = \\dfrac{{N({var})}}{{D({var})}}$, normalizo o denominador para ficar **mônico** e leio "
                        f"os coeficientes $\\alpha_i$ (do denominador) e $\\beta_i$ (do numerador, completado com zeros à esquerda).")
            eq(f"G({var}) = \\dfrac{{{poli(tf['num'], var)}}}{{{poli(tf['den'], var)}}}")
            eq(r"\boldsymbol{\alpha} = [\alpha_1\;\cdots\;\alpha_n] = " + vetor_linha(tf["alfa"])
               + r",\qquad \boldsymbol{\beta} = [\beta_1\;\cdots\;\beta_n] = " + vetor_linha(tf["beta"]))
            usada = tf["forma"]
            abas = st.tabs([("✔ " if usada == "controlavel" else "") + "Forma canônica controlável",
                            ("✔ " if usada == "observavel" else "") + "Forma canônica observável"])
            for aba, chave, geral in ((abas[0], "controlavel", CTRL_GERAL), (abas[1], "observavel", OBS_GERAL)):
                with aba:
                    st.markdown("Estrutura da folha de fórmulas:")
                    eq(geral)
                    s = tf[chave]
                    st.markdown("Substituindo $\\alpha_i$ e $\\beta_i$:")
                    eq(r"\mathbf{A} = " + mat(s.a) + r",\; \mathbf{B} = " + mat(s.b) + r",\; \mathbf{C} = " + mat(s.c))
                    nv, dv = tf["volta"][chave]
                    st.caption("Conferência: voltando para a função de transferência com C(sI − A)⁻¹B:")
                    eq(r"\mathbf{C}(s\mathbf{I}-\mathbf{A})^{-1}\mathbf{B} = \dfrac{" + poli(nv) + "}{" + poli(dv) + "}")
            st.info(f"Para o projeto uso a **forma canônica {'controlável' if usada == 'controlavel' else 'observável'}**.")
        else:
            eq(r"\mathbf{A} = " + mat(orig.a) + (r",\; \mathbf{B} = " + mat(orig.b) if orig.b is not None else "")
               + (r",\; \mathbf{C} = " + mat(orig.c) if orig.c is not None else ""))
        if dom == "discreto":
            st.caption("Sistema em tempo discreto: $\\mathbf{x}(k+1) = \\mathbf{G}\\mathbf{x}(k) + \\mathbf{H}u(k)$, "
                       "então $\\mathbf{A}$ e $\\mathbf{B}$ aqui são $\\mathbf{G}$ e $\\mathbf{H}$ e o critério de estabilidade é $|z|<1$.")


def passo_discretizacao(res, num):
    d = res["disc"]
    with st.expander(num(f"Discretização por segurador de ordem zero (T = {n(d['T'])} s)"), expanded=True):
        st.markdown("Monto a matriz aumentada e tiro a exponencial matricial, sem precisar inverter $\\mathbf{A}$:")
        eq(r"\exp\!\left(\begin{bmatrix}\mathbf{A}T & \mathbf{B}T\\ \mathbf{0} & 0\end{bmatrix}\right)="
           r"\begin{bmatrix}\mathbf{G} & \mathbf{H}\\ \mathbf{0} & 1\end{bmatrix},\qquad "
           r"\mathbf{G}=e^{\mathbf{A}T},\;\; \mathbf{H}=\left(\int_0^T e^{\mathbf{A}t}dt\right)\mathbf{B}")
        eq(r"\begin{bmatrix}\mathbf{A}T & \mathbf{B}T\\ \mathbf{0} & 0\end{bmatrix} = " + mat(d["M"]))
        eq(r"e^{(\cdot)} = " + mat(d["E"]))
        eq(r"\mathbf{G} = " + mat(d["G"]) + r",\qquad \mathbf{H} = " + mat(d["H"]))
        st.info("Daqui em diante o projeto é feito sobre o modelo discreto $(\\mathbf{G}, \\mathbf{H}, \\mathbf{C})$.")


# --------------------------------------------------------------------------- passo 2
def passo_caracteristico(res, num):
    proj, car = res["proj"], res["car"]
    disc = proj.discreto
    var = "z" if disc else "s"
    with st.expander(num("Polinômio característico e estabilidade"), expanded=True):
        st.markdown(f"$\\det({var}\\mathbf{{I}} - \\mathbf{{A}})$ pelo algoritmo de Faddeev-LeVerrier: "
                    "$\\mathbf{M}_1 = \\mathbf{I}$, $\\;c_k = -\\mathrm{tr}(\\mathbf{A}\\mathbf{M}_k)/k$, "
                    "$\\;\\mathbf{M}_{k+1} = \\mathbf{A}\\mathbf{M}_k + c_k\\mathbf{I}$.")
        if st.toggle("Mostrar as iterações do algoritmo", value=True, key="fl_car"):
            for p in car["passos"]:
                k = p["k"]
                eq(f"\\mathbf{{M}}_{{{k}}} = " + mat(p["M"]) + f",\\quad \\mathbf{{A}}\\mathbf{{M}}_{{{k}}} = " + mat(p["AM"])
                   + f",\\quad c_{{{k}}} = -\\dfrac{{{n(p['tr'])}}}{{{k}}} = {n(p['c'])}")
        eq(f"p({var}) = \\det({var}\\mathbf{{I}}-\\mathbf{{A}}) = {poli(car['coefs'], var)}")
        eq(f"\\text{{Polos: }}\\; {fpolos(car['polos'])}")
        crit = "todos os polos com parte real negativa" if not disc else "todos os polos dentro do círculo unitário, $|z|<1$"
        e = car["estabilidade"]
        if e == "estavel":
            ok(f"O sistema é **estável** ({crit}).")
        elif e == "marginal":
            st.warning("O sistema é **marginalmente estável**: há polo sobre o limite de estabilidade e nenhum além dele.", icon="⚠️")
        else:
            falha(f"O sistema é **instável** (há polo fora da região de estabilidade; critério: {crit}).")
        fig(G.plano_de_polos(car["polos"], None, disc, "Polos da planta"))


# --------------------------------------------------------------------------- passos 3 e 4
def passo_controlabilidade(res, num):
    proj, c = res["proj"], res["ctrl"]
    with st.expander(num("Controlabilidade"), expanded=True):
        eq(r"\mathbf{U} = \begin{bmatrix}\mathbf{B} & \mathbf{A}\mathbf{B} & \cdots & \mathbf{A}^{n-1}\mathbf{B}\end{bmatrix}")
        for k, col in enumerate(c["colunas"]):
            nome = r"\mathbf{B}" if k == 0 else (r"\mathbf{A}\mathbf{B}" if k == 1 else f"\\mathbf{{A}}^{{{k}}}\\mathbf{{B}}")
            eq(nome + " = " + mat(col))
        eq(r"\mathbf{U} = " + mat(c["U"]))
        eq(r"\det(\mathbf{U}) = " + n(c["det"]) + r",\qquad \mathrm{posto}(\mathbf{U}) = " + str(c["posto"]))
        veredito(c["completa"], f"O sistema é **controlável** (posto {c['posto']} = n = {proj.n}).",
                 f"O sistema **não é controlável** (posto {c['posto']} < n = {proj.n}).")
        if c["completa"]:
            eq(r"\mathbf{U}^{-1} = " + mat(c["inversa"]))


def passo_observabilidade(res, num):
    proj, o = res["proj"], res["obs"]
    with st.expander(num("Observabilidade"), expanded=True):
        eq(r"\mathbf{V} = \begin{bmatrix}\mathbf{C}\\ \mathbf{C}\mathbf{A}\\ \vdots\\ \mathbf{C}\mathbf{A}^{n-1}\end{bmatrix}")
        for k, lin in enumerate(o["linhas"]):
            nome = r"\mathbf{C}" if k == 0 else (r"\mathbf{C}\mathbf{A}" if k == 1 else f"\\mathbf{{C}}\\mathbf{{A}}^{{{k}}}")
            eq(nome + " = " + mat(lin))
        eq(r"\mathbf{V} = " + mat(o["V"]))
        eq(r"\det(\mathbf{V}) = " + n(o["det"]) + r",\qquad \mathrm{posto}(\mathbf{V}) = " + str(o["posto"]))
        veredito(o["completa"], f"O sistema é **observável** (posto {o['posto']} = n = {proj.n}).",
                 f"O sistema **não é observável** (posto {o['posto']} < n = {proj.n}).")
        if o["completa"]:
            eq(r"\mathbf{V}^{-1} = " + mat(o["inversa"]))


# --------------------------------------------------------------------------- Ackermann (K, L, seguidor)
def _mostrar_polinomio_desejado(polos_des, coefs, var, nome="q"):
    eq(f"{nome}({var}) = {produto_polos(polos_des, var)} = {poli(coefs, var)}")


def _mostrar_avaliacao(aval, _var, nome_q, key):
    """q(A) termo a termo e o total."""
    g = len(aval["termos"]) - 1
    termos = " + ".join(
        (f"{n(t['c'])}\\,\\mathbf{{A}}^{{{t['e']}}}" if t["e"] > 1 else (f"{n(t['c'])}\\,\\mathbf{{A}}" if t["e"] == 1 else f"{n(t['c'])}\\,\\mathbf{{I}}"))
        for t in aval["termos"]
    ).replace("+ -", "- ")
    eq(f"{nome_q}(\\mathbf{{A}}) = {termos}")
    if st.toggle("Mostrar cada potência de A e cada parcela", value=False, key=key):
        for t in aval["termos"]:
            sim = f"\\mathbf{{A}}^{{{t['e']}}}" if t["e"] > 1 else (r"\mathbf{A}" if t["e"] == 1 else r"\mathbf{I}")
            eq(f"{n(t['c'])}\\cdot {sim} = {n(t['c'])}\\cdot" + mat(t["P"]) + " = " + mat(t["parcela"]))
    eq(f"{nome_q}(\\mathbf{{A}}) = " + mat(aval["total"]))
    _ = g


def passo_realimentacao(res, num):
    proj, r = res["proj"], res["K"]
    disc = proj.discreto
    var = "z" if disc else "s"
    with st.expander(num("Realimentação de estados (Ackermann)"), expanded=True):
        if not r["viavel"]:
            falha(r["motivo"])
            return
        st.markdown("**1.** Polinômio característico desejado, a partir dos polos pedidos:")
        _mostrar_polinomio_desejado(r["polos_desejados"], r["qc"], var, "q_c")
        st.markdown("**2.** Avalio $q_c$ na matriz $\\mathbf{A}$:")
        _mostrar_avaliacao(r["aval"], "A", "q_c", "t_qc")
        st.markdown("**3.** Fórmula de Ackermann (convenção da disciplina, $u = \\mathbf{K}\\mathbf{x}$):")
        eq(r"\mathbf{K} = -\begin{bmatrix}0 & \cdots & 0 & 1\end{bmatrix}\mathbf{U}^{-1}q_c(\mathbf{A})")
        eq(r"\begin{bmatrix}0 & \cdots & 0 & 1\end{bmatrix}\mathbf{U}^{-1} = " + mat(r["inter"]))
        eq(r"\mathbf{K} = -" + mat(r["inter"]) + mat(r["aval"]["total"]) + " = " + mat(r["K"]))
        st.markdown("**4.** Conferência: polos de $\\mathbf{A} + \\mathbf{B}\\mathbf{K}$.")
        eq(r"\mathbf{A}+\mathbf{B}\mathbf{K} = " + mat(r["malha"]))
        eq(f"\\text{{polos obtidos: }}\\; {fpolos(r['polos_obtidos'])}\\qquad \\text{{desejados: }}\\; {fpolos(r['polos_desejados'])}")
        veredito(mesmos_polos(r["polos_obtidos"], r["polos_desejados"]),
                 "Os polos de malha fechada coincidem com os desejados.",
                 "Os polos obtidos diferem dos desejados — confira os dados.")
        st.caption("Na convenção $u = -\\mathbf{K}\\mathbf{x}$ (usada em boa parte da bibliografia), o ganho é "
                   "$-\\mathbf{K} = " + mat(-r["K"]).replace("{,}", "{,}") + "$.")
        fig(G.plano_de_polos(res["car"]["polos"], r["polos_obtidos"], disc, "Polos: planta × malha fechada",
                             "Malha fechada (A + BK)"))


def passo_observador(res, num):
    proj, r = res["proj"], res["L"]
    disc = proj.discreto
    var = "z" if disc else "s"
    with st.expander(num("Observador de estados"), expanded=True):
        if not r["viavel"]:
            falha(r["motivo"])
            return
        st.markdown("**1.** Polinômio característico desejado para o observador:")
        _mostrar_polinomio_desejado(r["polos_desejados"], r["qo"], var, "q_o")
        st.markdown("**2.** Avalio $q_o$ na matriz $\\mathbf{A}$:")
        _mostrar_avaliacao(r["aval"], "A", "q_o", "t_qo")
        st.markdown("**3.** Fórmula de Ackermann para o observador:")
        eq(r"\mathbf{L} = q_o(\mathbf{A})\,\mathbf{V}^{-1}\begin{bmatrix}0 & \cdots & 0 & 1\end{bmatrix}^{\mathsf{T}}")
        eq(r"\mathbf{V}^{-1}\begin{bmatrix}0\\ \vdots\\ 1\end{bmatrix} = " + mat(r["inter"]))
        eq(r"\mathbf{L} = " + mat(r["aval"]["total"]) + mat(r["inter"]) + " = " + mat(r["L"]))
        if disc:
            st.markdown("Observador: $\\hat{\\mathbf{x}}(k+1) = \\mathbf{G}\\hat{\\mathbf{x}}(k) + \\mathbf{H}u(k) + \\mathbf{L}\\,(y(k) - \\mathbf{C}\\hat{\\mathbf{x}}(k))$")
        else:
            st.markdown("Observador: $\\dot{\\hat{\\mathbf{x}}} = \\mathbf{A}\\hat{\\mathbf{x}} + \\mathbf{B}u + \\mathbf{L}\\,(y - \\mathbf{C}\\hat{\\mathbf{x}})$")
        st.markdown("**4.** Conferência: polos da dinâmica do erro, $\\mathbf{A} - \\mathbf{L}\\mathbf{C}$.")
        eq(r"\mathbf{A}-\mathbf{L}\mathbf{C} = " + mat(r["erro"]))
        eq(f"\\text{{polos obtidos: }}\\; {fpolos(r['polos_obtidos'])}\\qquad \\text{{desejados: }}\\; {fpolos(r['polos_desejados'])}")
        veredito(mesmos_polos(r["polos_obtidos"], r["polos_desejados"]),
                 "Os polos do erro coincidem com os desejados.",
                 "Os polos obtidos diferem dos desejados — confira os dados.")
        fig(G.plano_de_polos(res["car"]["polos"], r["polos_obtidos"], disc, "Polos: planta × observador",
                             "Observador (A − LC)"))


def passo_seguidor(res, num):
    proj, s = res["proj"], res["seg"]
    disc = proj.discreto
    var = "z" if disc else "s"
    aum = s["aumentado"]
    with st.expander(num("Seguidor de referência para degrau"), expanded=True):
        st.markdown("Para erro de regime nulo ao degrau, acrescento um **integrador do erro** "
                    + ("$\\xi(k+1) = \\xi(k) + r - y(k)$" if disc else "$\\dot{\\xi} = r - y$")
                    + " e projeto a realimentação sobre o sistema **aumentado** (ordem $n+1$):")
        if disc:
            eq(r"\begin{bmatrix}\mathbf{x}(k+1)\\ \xi(k+1)\end{bmatrix} = \begin{bmatrix}\mathbf{G} & \mathbf{0}\\ -\mathbf{C} & 1\end{bmatrix}"
               r"\begin{bmatrix}\mathbf{x}(k)\\ \xi(k)\end{bmatrix} + \begin{bmatrix}\mathbf{H}\\ 0\end{bmatrix}u(k) + \begin{bmatrix}\mathbf{0}\\ 1\end{bmatrix}r")
        else:
            eq(r"\begin{bmatrix}\dot{\mathbf{x}}\\ \dot{\xi}\end{bmatrix} = \begin{bmatrix}\mathbf{A} & \mathbf{0}\\ -\mathbf{C} & 0\end{bmatrix}"
               r"\begin{bmatrix}\mathbf{x}\\ \xi\end{bmatrix} + \begin{bmatrix}\mathbf{B}\\ 0\end{bmatrix}u + \begin{bmatrix}\mathbf{0}\\ 1\end{bmatrix}r")
        eq(r"\hat{\mathbf{A}} = " + mat(aum["A"]) + r",\quad \hat{\mathbf{B}} = " + mat(aum["B"]) + r",\quad \hat{\mathbf{C}} = " + mat(aum["C"]))
        aloc = s["aloc"]
        c = aloc["ctrl"]
        st.markdown("**Controlabilidade do sistema aumentado** (condição para o seguidor ser possível):")
        eq(r"\hat{\mathbf{U}} = " + mat(c["U"]) + r",\quad \det(\hat{\mathbf{U}}) = " + n(c["det"]))
        veredito(c["completa"], "O sistema aumentado é **controlável**: o seguidor é possível.",
                 "O sistema aumentado **não é controlável**: o seguidor não é possível com este integrador.")
        if not s["viavel"]:
            falha(s["motivo"])
            return
        st.markdown(f"Polos desejados do seguidor ({len(s['polos_desejados'])} polos, planta + integrador):")
        _mostrar_polinomio_desejado(s["polos_desejados"], aloc["qc"], var, r"\hat{q}_c")
        _mostrar_avaliacao(aloc["aval"], "A", r"\hat{q}_c", "t_qs")
        eq(r"\hat{\mathbf{U}}^{-1} = " + mat(c["inversa"]))
        eq(r"\hat{\mathbf{K}} = -\begin{bmatrix}0&\cdots&0&1\end{bmatrix}\hat{\mathbf{U}}^{-1}\hat{q}_c(\hat{\mathbf{A}}) = "
           + mat(s["Kf"]) + r" = \begin{bmatrix}\mathbf{K} & k_I\end{bmatrix}")
        eq(r"\mathbf{K} = " + mat(s["K"]) + r",\qquad k_I = " + n(s["kI"]))
        st.markdown("**Lei de controle** (convenção $u = \\hat{\\mathbf{K}}\\,[\\mathbf{x};\\,\\xi]$):")
        eq(("u(k) = " if disc else "u(t) = ") + r"\mathbf{K}\mathbf{x}" + ("(k)" if disc else "(t)") + " + k_I\\,\\xi" + ("(k)" if disc else "(t)"))
        st.markdown("**Conferência:** polos de $\\hat{\\mathbf{A}} + \\hat{\\mathbf{B}}\\hat{\\mathbf{K}}$.")
        eq(r"\hat{\mathbf{A}}+\hat{\mathbf{B}}\hat{\mathbf{K}} = " + mat(s["malha"]))
        eq(f"\\text{{polos obtidos: }}\\; {fpolos(s['polos_obtidos'])}\\qquad \\text{{desejados: }}\\; {fpolos(s['polos_desejados'])}")
        veredito(mesmos_polos(s["polos_obtidos"], s["polos_desejados"]),
                 "Os polos de malha fechada coincidem com os desejados.",
                 "Os polos obtidos diferem dos desejados — confira os dados.")
        eq(r"y_{\infty} = " + (r"\hat{\mathbf{C}}(\mathbf{I}-\hat{\mathbf{A}}_{cl})^{-1}\hat{\mathbf{E}}\,r" if disc
                               else r"-\hat{\mathbf{C}}\hat{\mathbf{A}}_{cl}^{-1}\hat{\mathbf{E}}\,r")
           + " = " + n(s["ganho_estatico"]) + r"\,r")
        veredito(abs(s["ganho_estatico"] - 1) < 1e-6, "Ganho estático igual a 1: erro de regime nulo para o degrau.",
                 "Ganho estático diferente de 1 — confira os dados.")
        fig(G.plano_de_polos(res["car"]["polos"], s["polos_obtidos"], disc, "Polos: planta × seguidor",
                             "Seguidor (Â + B̂K̂)"))


# --------------------------------------------------------------------------- verificação no tempo
def passo_verificacao(res, num):
    sim = res.get("sim_seg")
    so = res.get("sim_obs")
    if not sim and not so:
        return
    with st.expander(num("Verificação no tempo"), expanded=True):
        if sim:
            m = sim["metricas"]
            c1, c2, c3 = st.columns(3)
            c1.metric("Valor final de y", n(m["final"]).replace("{,}", ","))
            c2.metric("Sobressinal", "—" if m["sobressinal"] is None else n(m["sobressinal"], 2).replace("{,}", ",") + " %")
            c3.metric("Acomodação (2 %)", "—" if m["ts"] is None else n(m["ts"], 2).replace("{,}", ","))
            a, b = st.columns(2)
            with a:
                fig(G.resposta_degrau(sim))
            with b:
                fig(G.sinal_controle(sim))
            fig(G.estados(sim))
        if so:
            if sim:
                st.divider()
            st.markdown("**Observador:** o erro de estimação parte de $\\mathbf{e}(0) = \\mathbf{1}$ e deve cair a zero.")
            a, b = st.columns(2)
            with a:
                fig(G.erro_observador(so))
            if "x" in so:
                with b:
                    fig(G.dinamica_conjunta(so))
                st.markdown("Pelo **princípio da separação**, a dinâmica conjunta tem os polos de "
                            "$\\mathbf{A}+\\mathbf{B}\\mathbf{K}$ e de $\\mathbf{A}-\\mathbf{L}\\mathbf{C}$:")
                eq(f"{fpolos(so['polos_conj'])}")


# --------------------------------------------------------------------------- orquestração
def renderizar(res: dict):
    obj = res["objetivo"]
    num = _Numeracao()
    passo_sistema(res, num)
    if "disc" in res:
        passo_discretizacao(res, num)
    passo_caracteristico(res, num)
    if "ctrl" in res:
        passo_controlabilidade(res, num)
    if "obs" in res:
        passo_observabilidade(res, num)
    if "K" in res:
        passo_realimentacao(res, num)
    if "L" in res:
        passo_observador(res, num)
    if "seg" in res:
        passo_seguidor(res, num)
    passo_verificacao(res, num)
    _ = obj
