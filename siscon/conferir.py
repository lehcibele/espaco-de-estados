"""Aba “Conferir minha resposta”: o estudante digita o ganho que achou e o app verifica pelos polos."""
from __future__ import annotations

import numpy as np
import streamlit as st

from .formatacao import mat, polos as fpolos
from .nucleo import ErroEntrada, autovalores, ler_matriz, mesmos_polos


def _ler_vetor(txt: str, tamanho: int, nome: str) -> np.ndarray:
    m = ler_matriz(txt, nome)
    v = m.ravel()
    if v.size != tamanho:
        raise ErroEntrada(f"{nome} deve ter {tamanho} elemento(s) (veio {v.size}).")
    return v


def _verificar(titulo, polos_obtidos, polos_desejados, gabarito_tex, chave):
    ok = mesmos_polos(polos_obtidos, polos_desejados)
    st.markdown(f"Polos obtidos com a sua resposta: $\\;{fpolos(polos_obtidos)}$")
    st.markdown(f"Polos pedidos: $\\;{fpolos(polos_desejados)}$")
    if ok:
        st.success(f"{titulo}: **acertou!** Os polos de malha fechada são os pedidos.", icon="✅")
    else:
        st.error(f"{titulo}: **os polos não batem.** Revise a conta (confira o sinal da convenção e as potências de A).", icon="❌")
    if st.toggle("Mostrar o resultado da resolução", value=False, key=f"gab_{chave}"):
        st.latex(gabarito_tex)


def renderizar(res: dict):
    st.markdown("Digite o que você encontrou na sua resolução. A conferência é feita pelos **polos de malha fechada**, "
                "então vale qualquer método. Elementos separados por espaço, vírgula decimal aceita.")
    proj = res["proj"]
    n = proj.n
    feito = False
    try:
        if res.get("K", {}).get("viavel"):
            feito = True
            st.subheader("Realimentação de estados K")
            conv = st.radio("Convenção usada", ["u = Kx   (malha A + BK)", "u = −Kx   (malha A − BK)"], key="conv_k", horizontal=True)
            txt = st.text_input("Seu K (1×n)", key="resp_k", placeholder="ex.: 10 5 1")
            if txt.strip():
                k = _ler_vetor(txt, n, "K").reshape(1, n)
                k = k if conv.startswith("u = Kx") else -k
                _verificar("Realimentação", autovalores(proj.a + proj.b @ k), res["K"]["polos_desejados"],
                           r"\mathbf{K} = " + mat(res["K"]["K"]), "k")
        if res.get("L", {}).get("viavel"):
            feito = True
            st.subheader("Observador L")
            txt = st.text_input("Seu L (n elementos, coluna)", key="resp_l", placeholder="ex.: 12 3 4")
            if txt.strip():
                l = _ler_vetor(txt, n, "L").reshape(n, 1)
                _verificar("Observador", autovalores(proj.a - l @ proj.c), res["L"]["polos_desejados"],
                           r"\mathbf{L} = " + mat(res["L"]["L"]), "l")
        if res.get("seg", {}).get("viavel"):
            feito = True
            s = res["seg"]
            st.subheader("Seguidor de referência")
            conv = st.radio("Convenção usada", ["u = Kx + k_I ξ", "u = −Kx − k_I ξ"], key="conv_s", horizontal=True)
            c1, c2 = st.columns([3, 1])
            tk = c1.text_input("Seu K (1×n)", key="resp_sk", placeholder="ex.: -1 0")
            ti = c2.text_input("Seu k_I", key="resp_si", placeholder="ex.: 1")
            if tk.strip() and ti.strip():
                k = _ler_vetor(tk, n, "K")
                ki = _ler_vetor(ti, 1, "k_I")
                kf = np.concatenate([k, ki]).reshape(1, -1)
                kf = kf if conv.startswith("u = Kx") else -kf
                aum = s["aumentado"]
                _verificar("Seguidor", autovalores(aum["A"] + aum["B"] @ kf), s["polos_desejados"],
                           r"\mathbf{K} = " + mat(s["K"]) + r",\; k_I = " + mat([[s["kI"]]]), "s")
        if not feito:
            st.info("Este objetivo não tem ganho para conferir. Escolha um objetivo de projeto "
                    "(realimentação, observador ou seguidor) e confira sua resposta aqui.")
    except ErroEntrada as e:
        st.warning(str(e))
