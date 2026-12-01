"""Testes: rodar com  python -m pytest -q  (ou  python tests/test_core.py)."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np
from siscon.listas import LISTAS
from siscon.modelo import calcular
from siscon.nucleo import ler_polos, ler_polinomio, mesmos_polos, ErroEntrada
from siscon import espaco as E


def test_polos_e_polinomios():
    assert np.allclose(sorted(ler_polos("-1±0,1i, -5, -12").real), [-12, -5, -1, -1])
    assert np.allclose(ler_polinomio("s(s+3)"), [1, 3, 0])
    assert np.allclose(ler_polinomio("(s+2)^2"), [1, 4, 4])
    assert np.allclose(ler_polinomio("3 4 -2"), [3, 4, -2])


def test_forma_canonica_da_lista():
    fc = E.formas_canonicas(np.array([3, 4, -2.]), np.array([1, 3, 7, 5.]))
    assert np.allclose(fc["controlavel"].c, [[-2, 4, 3]])
    assert np.allclose(fc["controlavel"].a[-1], [-5, -7, -3])
    for k in ("controlavel", "observavel"):
        num, den = E.volta_para_G(fc[k])
        assert np.allclose(num, [3, 4, -2]) and np.allclose(den, [1, 3, 7, 5])


def test_todas_as_questoes_fecham():
    for lista in LISTAS:
        for q in lista["questoes"]:
            r = calcular(q["spec"])
            for chave in ("K", "L", "seg"):
                if chave in r:
                    assert r[chave]["viavel"], (q["nome"], chave)
                    assert mesmos_polos(r[chave]["polos_obtidos"], r[chave]["polos_desejados"]), (q["nome"], chave)
            if "seg" in r:
                assert abs(r["seg"]["ganho_estatico"] - 1) < 1e-6
                m = r["sim_seg"]["metricas"]
                assert abs(m["erro_final"]) < 2e-2, (q["nome"], m)


def test_discretizacao_integrador():
    d = E.discretizar_soz(np.array([[0, 1], [0, 0.]]), np.array([[0], [1.]]), 1.0)
    assert np.allclose(d["G"], [[1, 1], [0, 1]]) and np.allclose(d["H"], [[0.5], [1]])


def test_nao_controlavel():
    r = E.alocar_realimentacao(np.array([[1, 0], [0, 2.]]), np.array([[1], [0.]]), [-1, -2])
    assert not r["viavel"]


if __name__ == "__main__":
    for nome, f in list(globals().items()):
        if nome.startswith("test_"):
            f(); print("ok", nome)
