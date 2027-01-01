"""Testes finitos do adaptador da onda; não são prova de um algoritmo geral."""

import copy
import json
import unittest
from pathlib import Path

import candidato_onda as onda


BASE = Path(__file__).resolve().parent
with (BASE / "casos_onda.json").open("r", encoding="utf-8") as fluxo:
    CASOS = json.load(fluxo)["casos"]
FORMULAS = {caso["nome"]: caso["formula"] for caso in CASOS}


class CoordenadasDaOnda(unittest.TestCase):
    def test_unidades_positiva_e_negativa(self):
        # n=1, a²=1/4: a massa total é 1+1/4=5/4.
        positiva = onda.leitura_da_onda(FORMULAS["unidade_positiva"])
        negativa = onda.leitura_da_onda(FORMULAS["unidade_negativa"])
        self.assertAlmostEqual(positiva[0], 4 / 5)
        self.assertAlmostEqual(negativa[0], 1 / 5)

    def test_denominador_zero_devolve_coordenada_zero(self):
        # Sem Nomes e com a=0, todas as duas amplitudes são zero.
        contradicao = [[(0, True)], [(0, False)]]
        self.assertEqual(onda.leitura_da_onda(contradicao, 0), [0.0])
        self.assertEqual(
            onda.ordem_com_altura(contradicao, 0),
            ([False], [0]),
        )

    def test_formula_da_media_tem_as_coordenadas_calculadas(self):
        # Há oito Nomes entre 32 palavras. Com a²=1/4, a massa total é 14.
        # As contagens 5,4,3,6,2 dão (contagem+(16-contagem)/4)/14.
        coordenadas = onda.leitura_da_onda(FORMULAS["formulaDaMedia"])
        esperadas = [31 / 56, 1 / 2, 25 / 56, 17 / 28, 11 / 28]
        for obtida, esperada in zip(coordenadas, esperadas):
            self.assertAlmostEqual(obtida, esperada)
        self.assertEqual(
            onda.ordem(FORMULAS["formulaDaMedia"]),
            ([False] * 5, [3, 0, 1, 2, 4]),
        )

    def test_formula_do_par_tem_leitura_constante(self):
        coordenadas = onda.leitura_da_onda(FORMULAS["formulaDoPar_m1"])
        self.assertEqual(coordenadas, [0.5, 0.5])
        self.assertEqual(
            onda.ordem(FORMULAS["formulaDoPar_m1"]),
            ([False, False], [0, 1]),
        )

    def test_casos_sem_variaveis(self):
        self.assertEqual(onda.ordem(FORMULAS["formula_vazia"]), ([], []))
        self.assertEqual(onda.ordem(FORMULAS["clausula_vazia"]), ([], []))
        self.assertEqual(
            onda.leitura_da_onda(FORMULAS["clausula_vazia"], 0),
            [],
        )


class ContratoDoAdaptador(unittest.TestCase):
    def test_nao_muta_a_formula(self):
        formula = [
            [[0, True], [2, False]],
            [[1, False]],
            [],
        ]
        original = copy.deepcopy(formula)
        onda.ordem(formula)
        self.assertEqual(formula, original)

    def test_saida_deterministica_e_desempate_pelo_indice(self):
        # Um Nome (11) e três palavras fora dos Nomes (00, 01, 10).
        # Ambas as coordenadas valem (1+1/4)/(1+3/4)=5/7.
        formula = [[(0, True)], [(1, True)]]
        esperado = ([False, False], [0, 1])
        self.assertEqual(onda.leitura_da_onda(formula), [5 / 7, 5 / 7])
        self.assertEqual(onda.ordem(formula), esperado)
        self.assertEqual(onda.ordem(formula), esperado)

    def test_limite_padrao_recusa_n_17_antes_da_enumeracao(self):
        formula = [[(indice, True)] for indice in range(17)]
        with self.assertRaisesRegex(ValueError, r"n=17.*limite_n=16"):
            onda.ordem(formula)

    def test_limite_configuravel_e_validado(self):
        formula = [[(0, True)]]
        with self.assertRaisesRegex(ValueError, r"n=1.*limite_n=0"):
            onda.ordem(formula, limite_n=0)
        self.assertEqual(onda.ordem(formula, limite_n=1), ([False], [0]))
        for limite in (-1, True, 1.5):
            with self.subTest(limite=limite), self.assertRaises(ValueError):
                onda.ordem(formula, limite_n=limite)


if __name__ == "__main__":
    unittest.main()
