"""SisCon · Espaço de estados — resolução passo a passo (DCA-3701, UFRN).

Rodar:  streamlit run app.py
"""
from __future__ import annotations

from pathlib import Path

import streamlit as st

from siscon import conferir, passos
from siscon.listas import LISTAS, NOVO
from siscon.modelo import OBJETIVOS, calcular
from siscon.nucleo import ErroEntrada

AUTOR = "Letícia Cibele Lima do Nascimento"
DISCIPLINA = "DCA-3701 · Projeto de Sistemas de Controle · 3ª unidade · DCA · UFRN"
RAIZ = Path(__file__).parent
TODAS = LISTAS + [NOVO]

st.set_page_config(page_title="Espaço de estados · passo a passo", page_icon="🎛️", layout="wide")

st.markdown(
    """
<style>
.block-container{max-width:1180px;padding-top:1.4rem}
.capa{border:1px solid #d6dde8;border-radius:14px;padding:1.1rem 1.4rem;background:linear-gradient(135deg,#f4f8fd,#fff);margin-bottom:1rem}
.capa .et{font-size:.78rem;letter-spacing:.06em;text-transform:uppercase;color:#0b5cad;font-weight:700;margin:0}
.capa h1{font-size:1.65rem;margin:.2rem 0 .3rem 0;padding:0}
.capa p{margin:0;color:#4b5563}
div[data-testid="stExpander"]{border-radius:12px;border:1px solid #d6dde8}
</style>
""",
    unsafe_allow_html=True,
)

CAMPOS = ["dominio", "periodo", "fonte", "A", "B", "C", "num", "den", "forma", "objetivo", "polosK", "polosL", "polosS"]


def carregar():
    """Copia a questão escolhida para os campos do formulário."""
    q = TODAS[st.session_state.f_lista]["questoes"][st.session_state.f_q]
    for c in CAMPOS:
        st.session_state[f"f_{c}"] = q["spec"][c]
        st.session_state[f"d_{c}"] = q["spec"][c]

def restaurar():
    ss = st.session_state
    for c in CAMPOS:
        if f"f_{c}" in ss:
            ss[f"d_{c}"] = ss[f"f_{c}"]
        elif f"d_{c}" in ss:
            ss[f"f_{c}"] = ss[f"d_{c}"]


def trocar_lista():
    st.session_state.f_q = 0
    carregar()


if "f_lista" not in st.session_state:
    st.session_state.f_lista = 0
    st.session_state.f_q = 0
    carregar()

restaurar()

# ------------------------------------------------------------------ cabeçalho
c_logo, c_txt = st.columns([1, 6], vertical_alignment="center")
with c_logo:
    st.image(str(RAIZ / "assets" / "ufrn.png"), width=110)
with c_txt:
    st.markdown(
        f'<div class="capa"><p class="et">{DISCIPLINA}</p>'
        "<h1>Espaço de estados: alocação de polos, observador e seguidor</h1>"
        f"<p>{AUTOR} · resolução completa, passo a passo, com gráficos.</p></div>",
        unsafe_allow_html=True,
    )

# ------------------------------------------------------------------ barra lateral
with st.sidebar:
    st.header("Questões")
    st.selectbox("Lista", range(len(TODAS)), format_func=lambda i: TODAS[i]["nome"], key="f_lista", on_change=trocar_lista)
    qs = TODAS[st.session_state.f_lista]["questoes"]
    st.radio("Questão", range(len(qs)), format_func=lambda i: qs[i]["nome"], key="f_q", on_change=carregar)
    st.caption("Escolher uma questão preenche o formulário. Você pode editar qualquer campo e a resolução se atualiza.")
    st.divider()
    st.markdown("**Como digitar**")
    st.markdown(
        "- Matrizes: `;` separa linhas, espaço separa elementos: `-4 3 0; -1 -4 -1; 0 0 -2`\n"
        "- G(s): expressão (`s(s+3)`) ou coeficientes (`1 3 7 5`)\n"
        "- Polos: `-1±0,1i, -5, -12` (o `±` faz o par conjugado)\n"
        "- O seguidor pede **n + 1** polos (planta + integrador)"
    )

# ------------------------------------------------------------------ enunciado
q = qs[st.session_state.f_q]
with st.container(border=True):
    st.markdown(f"**{TODAS[st.session_state.f_lista]['nome'].split('·')[0].strip()} · {q['nome']}**")
    for linha in q["enunciado"]:
        st.markdown(linha)

# ------------------------------------------------------------------ formulário
with st.container(border=True):
    st.subheader("Dados do problema")
    c1, c2, c3 = st.columns(3)
    c1.selectbox("Domínio", ["continuo", "discreto", "discretizar"], key="f_dominio",
                 format_func={"continuo": "Tempo contínuo", "discreto": "Tempo discreto (G, H)",
                              "discretizar": "Contínuo → discretizar com T"}.get)
    c2.selectbox("Informar por", ["matrizes", "transferencia"], key="f_fonte",
                 format_func={"matrizes": "Matrizes A, B e C", "transferencia": "Função de transferência G(s)"}.get)
    c3.selectbox("Objetivo", list(OBJETIVOS), key="f_objetivo", format_func=OBJETIVOS.get)

    if st.session_state.f_dominio == "discretizar":
        st.text_input("Período de amostragem T (s)", key="f_periodo")

    if st.session_state.f_fonte == "matrizes":
        st.text_input("Matriz A (linhas separadas por ;)", key="f_A")
        d1, d2 = st.columns(2)
        d1.text_input("Matriz B (coluna)", key="f_B")
        d2.text_input("Matriz C (linha)", key="f_C")
    else:
        d1, d2, d3 = st.columns([2, 2, 1.4])
        d1.text_input("Numerador N(s)", key="f_num", help="Coeficientes (maior potência primeiro) ou expressão.")
        d2.text_input("Denominador D(s)", key="f_den", help="Ex.: s(s+3)  ou  1 3 0")
        d3.selectbox("Forma canônica", ["controlavel", "observavel"], key="f_forma",
                     format_func={"controlavel": "Controlável", "observavel": "Observável"}.get)

    obj = st.session_state.f_objetivo
    p1, p2 = st.columns(2)
    if obj in ("realimentacao", "completo"):
        p1.text_input("Polos desejados de malha fechada (K)", key="f_polosK")
    if obj in ("observador", "completo"):
        p2.text_input("Polos desejados do observador (L)", key="f_polosL")
    if obj == "seguidor":
        p1.text_input("Polos desejados do seguidor (n + 1 polos)", key="f_polosS")

spec = {c: st.session_state[f"f_{c}"] for c in CAMPOS}

# ------------------------------------------------------------------ resultado
try:
    res = calcular(spec)
except ErroEntrada as e:
    st.warning(str(e), icon="✏️")
    st.stop()
except Exception as e:  # noqa: BLE001
    st.error(f"Não consegui resolver com estes dados ({type(e).__name__}: {e}).")
    st.stop()

aba_res, aba_conf = st.tabs(["📖 Resolução passo a passo", "✅ Conferir minha resposta"])
with aba_res:
    passos.renderizar(res)
with aba_conf:
    conferir.renderizar(res)

st.divider()
st.caption(f"{AUTOR} · {DISCIPLINA}")
