"""Listas pré-carregadas. Cada questão traz o enunciado (Markdown com LaTeX) e o ``spec`` do formulário."""
from __future__ import annotations

SIS1 = {"A": "-4 3 0; -1 -4 -1; 0 0 -2", "B": "0; 0; 3", "C": "1 0 0"}
G3 = {"num": "3 4 -2", "den": "1 3 7 5"}

_BASE = {"dominio": "continuo", "periodo": "1", "fonte": "matrizes", "forma": "controlavel",
         "A": "", "B": "", "C": "", "num": "", "den": "", "polosK": "", "polosL": "", "polosS": ""}


def _q(nome, enunciado, **spec):
    return {"nome": nome, "enunciado": enunciado, "spec": {**_BASE, **spec}}


LISTAS = [
    {
        "nome": "Lista 1 · 2º exercício da 3ª unidade (DCA-3701.0 · 2026.2)",
        "questoes": [
            _q(
                "Questão 1",
                [
                    r"Dado $G(s) = \dfrac{3s^2 + 4s - 2}{s^3 + 3s^2 + 7s + 5}$:",
                    "**a)** Encontre uma representação usando a forma canônica controlável.",
                    r"**b)** Se for possível, projete um seguidor de referência, para entradas do tipo degrau, "
                    r"tal que os polos do seguidor sejam $-1{,}0 \pm 0{,}1i$, $-5$ e $-12$.",
                ],
                fonte="transferencia", forma="controlavel", objetivo="seguidor", polosS="-1±0,1i, -5, -12", **G3,
            ),
            _q(
                "Questão 2",
                [
                    r"Dado o sistema $\dot{\mathbf{x}} = \begin{bmatrix} -6 & 1 & 0 \\ -11 & 0 & 1 \\ -6 & 0 & 0 \end{bmatrix}"
                    r"\mathbf{x} + \begin{bmatrix} 2 \\ 6 \\ 2 \end{bmatrix} u$, "
                    r"$y = \begin{bmatrix} 1 & 0 & 0 \end{bmatrix}\mathbf{x}$.",
                    r"Projete um controlador seguidor de referências do tipo degrau, tal que os polos de malha "
                    r"fechada do seguidor sejam $-1{,}0 \pm 0{,}1i$, $-5$ e $-12$.",
                ],
                A="-6 1 0; -11 0 1; -6 0 0", B="2; 6; 2", C="1 0 0", objetivo="seguidor",
                polosS="-1±0,1i, -5, -12",
            ),
            _q(
                "Questão 3",
                [
                    r"Dado o sistema $G(s) = \dfrac{2s + 1}{s(s + 3)}$:",
                    "**a)** Obtenha uma representação deste sistema na forma canônica controlável;",
                    "**b)** Projete seguidor de referência para entradas do tipo degrau, tal que todos os polos "
                    "de malha fechada se localizem em $-1$.",
                ],
                fonte="transferencia", forma="controlavel", num="2 1", den="s(s+3)", objetivo="seguidor",
                polosS="-1, -1, -1",
            ),
            _q(
                "Questão 4",
                [
                    r"Um dado sistema tem a função de transferência $G(s) = \dfrac{3}{s^2 + 2s - 4}$. Pede-se:",
                    "**a)** Obtenha uma representação deste sistema na forma canônica observável;",
                    "**b)** Projete um controlador seguidor de referência, tal que os polos de malha fechada "
                    "sejam $-2$, $-2$ e $-3$.",
                ],
                fonte="transferencia", forma="observavel", num="3", den="1 2 -4", objetivo="seguidor",
                polosS="-2, -2, -3",
            ),
        ],
    },
    {
        "nome": "Lista 2 · Exemplos da calculadora de controle",
        "questoes": [
            _q(
                "Análise do sistema",
                [
                    r"Para $\mathbf{A} = \begin{bmatrix} -4 & 3 & 0 \\ -1 & -4 & -1 \\ 0 & 0 & -2 \end{bmatrix}$, "
                    r"$\mathbf{B} = \begin{bmatrix} 0 \\ 0 \\ 3 \end{bmatrix}$ e "
                    r"$\mathbf{C} = \begin{bmatrix} 1 & 0 & 0 \end{bmatrix}$:",
                    "**a)** Encontre o polinômio característico e diga se o sistema é estável;",
                    "**b)** Calcule a matriz de controlabilidade e diga se o sistema é controlável;",
                    "**c)** Calcule a matriz de observabilidade e diga se o sistema é observável.",
                ],
                objetivo="analise", **SIS1,
            ),
            _q(
                "Realimentação de estados (Ackermann)",
                [
                    "Para o mesmo sistema, projete uma realimentação de estados $u(t) = \\mathbf{K}\\mathbf{x}(t)$ "
                    "tal que os polos de malha fechada sejam $s_{1,2} = -2 \\pm i$ e $s_3 = -10$.",
                ],
                objetivo="realimentacao", polosK="-2±1i, -10", **SIS1,
            ),
            _q(
                "Observador de estados",
                [
                    "Para o mesmo sistema, projete um observador de estados tal que seus polos sejam "
                    "$s_{1,2} = -1 \\pm i$ e $s_3 = -10$.",
                ],
                objetivo="observador", polosL="-1±1i, -10", **SIS1,
            ),
            _q(
                "Seguidor de referência (forma controlável de G)",
                [
                    r"Sistema na forma canônica controlável de $G(s)$ da questão 1 da lista 1, "
                    r"$\mathbf{A} = \begin{bmatrix} 0 & 1 & 0 \\ 0 & 0 & 1 \\ -5 & -7 & -3 \end{bmatrix}$, "
                    r"$\mathbf{B} = \begin{bmatrix} 0 \\ 0 \\ 1 \end{bmatrix}$, "
                    r"$\mathbf{C} = \begin{bmatrix} -2 & 4 & 3 \end{bmatrix}$. "
                    r"Projete o seguidor com polos $-1 \pm 0{,}1i$, $-5$ e $-12$.",
                ],
                A="0 1 0; 0 0 1; -5 -7 -3", B="0; 0; 1", C="-2 4 3", objetivo="seguidor",
                polosS="-1±0,1i, -5, -12",
            ),
            _q(
                "Discretização (G e H)",
                [
                    r"Discretize, por segurador de ordem zero com $T = 1$ s, o sistema "
                    r"$\mathbf{A} = \begin{bmatrix} 0 & 1 \\ 0 & -1 \end{bmatrix}$, "
                    r"$\mathbf{B} = \begin{bmatrix} 0 \\ 1 \end{bmatrix}$.",
                ],
                dominio="discretizar", periodo="1", A="0 1; 0 -1", B="0; 1", C="1 0", objetivo="analise",
            ),
            _q(
                "Forma canônica a partir de G(s)",
                [
                    r"Obtenha as formas canônicas controlável e observável de "
                    r"$G(s) = \dfrac{3s^2 + 4s - 2}{s^3 + 3s^2 + 7s + 5}$.",
                ],
                fonte="transferencia", forma="controlavel", objetivo="analise", **G3,
            ),
        ],
    },
]

NOVO = {"nome": "Novo problema (digite os seus dados)", "questoes": [
    _q("Dados próprios", ["Preencha o sistema e o objetivo no formulário e confira a resolução passo a passo."],
       A="0 1; -2 -3", B="0; 1", C="1 0", objetivo="analise"),
]}
