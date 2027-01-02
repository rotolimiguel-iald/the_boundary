"""Testes de unidade da bancada; nenhum sucesso aqui é prova matemática geral."""

import itertools
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import bancada_ordem as bancada
import candidatos_exemplo


BASE = Path(__file__).resolve().parent
CANDIDATO_EXEMPLO = BASE / "candidatos_exemplo.py"
CASOS_EXEMPLO = BASE / "casos_exemplo.json"
FORMULA_ORDEM = [
    [(1, True), (1, False)],
    [(1, False)],
    [(0, True)],
]


def caso(nome, formula, **extras):
    return {"nome": nome, "formula": formula, **extras}


class SemanticaDosCortes(unittest.TestCase):
    def test_formula_vazia_e_clausula_vazia(self):
        self.assertTrue(bancada.verifica_na_fita([], []))
        self.assertTrue(bancada.verifica_na_fita([], [True, False]))
        self.assertFalse(bancada.verifica_na_fita([[]], []))
        self.assertFalse(bancada.verifica_na_fita([[], [(0, True)]], [True]))

    def test_unidades_positiva_e_negativa(self):
        self.assertTrue(bancada.verifica_na_fita([[(0, True)]], [True]))
        self.assertFalse(bancada.verifica_na_fita([[(0, True)]], [False]))
        self.assertTrue(bancada.verifica_na_fita([[(0, False)]], [False]))
        self.assertFalse(bancada.verifica_na_fita([[(0, False)]], [True]))

    def test_literal_fora_da_palavra_nunca_satisfaz(self):
        self.assertFalse(bancada.verifica_na_fita([[(0, True)]], []))
        self.assertFalse(bancada.verifica_na_fita([[(1, True)]], [True]))
        self.assertFalse(
            bancada.verifica_na_fita([[(0, False), (2, True)]], [True, False])
        )

    def test_inversao_e_prefixo_nao_estendem_nem_mutam(self):
        original = [False, False]
        resultado = bancada.inverte_as_primeiras(original, [1, 0, 9], 3)
        self.assertEqual(resultado, [True, True])
        self.assertEqual(original, [False, False])
        self.assertEqual(len(resultado), 2)
        self.assertEqual(bancada.inverte_as_primeiras(original, [1, 0, 9], 1), [False, True])

    def test_indices_repetidos_alternam_a_cada_ocorrencia(self):
        esperados = [[False], [True], [False], [True]]
        for k, esperado in enumerate(esperados):
            with self.subTest(k=k):
                self.assertEqual(bancada.inverte_as_primeiras([False], [0, 0, 0], k), esperado)

    def test_conferencia_inclui_corte_zero_e_corte_final(self):
        self.assertTrue(bancada.confere_os_cortes([[(0, False)]], [False], [0]))
        self.assertTrue(bancada.confere_os_cortes([[(0, True)]], [False], [0]))
        self.assertFalse(bancada.confere_os_cortes([[(0, True)]], [False], []))
        self.assertEqual(
            bancada.primeiro_corte_aceite([[(0, True)]], [False], [0]),
            (1, [True]),
        )

    def test_primeiro_aceite_com_indice_repetido(self):
        self.assertEqual(
            bancada.primeiro_corte_aceite([[(0, True)]], [False], [0, 0]),
            (1, [True]),
        )

    def test_k_fora_do_intervalo_e_rejeitado(self):
        for k in (-1, 2, True):
            with self.subTest(k=k), self.assertRaises(ValueError):
                bancada.inverte_as_primeiras([False], [0], k)


class ParesDiretosEClassificacao(unittest.TestCase):
    def test_testemunha_com_ordem_correta_e_fiel(self):
        resultado = bancada.avaliar_par(FORMULA_ORDEM, [False, False], [0, 1], sat=True)
        self.assertEqual(resultado["veredito"], bancada.FIEL)
        self.assertEqual(resultado["primeiro_k"], 1)
        self.assertEqual(resultado["palavra_aceite"], [True, False])
        self.assertTrue(resultado["sucesso"])

    def test_mesma_testemunha_com_ordem_errada_falha(self):
        resultado = bancada.avaliar_par(FORMULA_ORDEM, [False, False], [1, 0], sat=True)
        self.assertEqual(resultado["veredito"], bancada.FALHOU_SAT)
        self.assertFalse(resultado["aceite"])
        self.assertIsNone(resultado["primeiro_k"])
        self.assertFalse(resultado["sucesso"])

    def test_vacuidade_unsat_sem_aceite_indevido(self):
        formula = [[(0, True)], [(0, False)]]
        conferidos = 0
        for w in itertools.product((False, True), repeat=1):
            for tamanho in range(4):
                for sigma in itertools.product((0, 1), repeat=tamanho):
                    conferidos += 1
                    self.assertFalse(bancada.confere_os_cortes(formula, w, sigma))
        self.assertEqual(conferidos, 30)
        resultado = bancada.avaliar_par(formula, [False], [0, 0])
        self.assertEqual(resultado["veredito"], bancada.VACUO_UNSAT)
        self.assertEqual(resultado["sat"], False)
        self.assertTrue(resultado["sucesso"])

    def test_todos_os_ramos_do_veredito(self):
        esperados = [
            (True, True, bancada.FIEL),
            (False, True, bancada.FALHOU_SAT),
            (False, False, bancada.VACUO_UNSAT),
            (True, False, bancada.ACEITE_INDEVIDO),
            (True, None, bancada.ORACULO_LIMITE),
            (False, None, bancada.ORACULO_LIMITE),
        ]
        for aceite, sat, veredito in esperados:
            with self.subTest(aceite=aceite, sat=sat):
                self.assertEqual(bancada.classificar_veredito(aceite, sat), veredito)

    def test_limite_do_oraculo_e_fail_closed(self):
        formula = [[(i, True)] for i in range(17)]
        resultado = bancada.avaliar_par(
            formula, [False] * 17, list(range(17)), max_vars_oraculo=16
        )
        self.assertEqual(resultado["veredito"], bancada.ORACULO_LIMITE)
        self.assertIsNone(resultado["sat"])
        self.assertEqual(resultado["sat_origem"], "indisponivel_limite")
        self.assertIsNone(resultado["atribuicoes_testadas"])
        self.assertFalse(resultado["sucesso"])

    def test_oraculo_conta_indices_distintos_nao_o_indice_maximo(self):
        formula = [[(100, True)]]
        limitado = bancada.avaliar_par(formula, [], [], max_vars_oraculo=0)
        decidido = bancada.avaliar_par(formula, [], [], max_vars_oraculo=1)
        self.assertEqual(limitado["veredito"], bancada.ORACULO_LIMITE)
        self.assertEqual(decidido["sat"], True)
        self.assertEqual(decidido["atribuicoes_testadas"], 2)

    def test_sat_predeclarado_evita_completamente_o_oraculo(self):
        with mock.patch.object(
            bancada, "oraculo_sat_exaustivo", side_effect=AssertionError("oráculo chamado")
        ):
            fiel = bancada.avaliar_par([], [], [], sat=True)
            vacuo = bancada.avaliar_par([[]], [], [], sat=False)
        self.assertEqual(fiel["veredito"], bancada.FIEL)
        self.assertEqual(fiel["sat_origem"], "declarado")
        self.assertEqual(vacuo["veredito"], bancada.VACUO_UNSAT)
        self.assertEqual(vacuo["sat_origem"], "declarado")

    def test_oraculo_exaustivo_trata_zero_variaveis(self):
        vazia = bancada.avaliar_par([], [], [])
        clausula_vazia = bancada.avaliar_par([[]], [], [])
        self.assertEqual(vazia["sat"], True)
        self.assertEqual(vazia["atribuicoes_testadas"], 1)
        self.assertEqual(clausula_vazia["sat"], False)
        self.assertEqual(clausula_vazia["atribuicoes_testadas"], 1)

    def test_par_fora_da_palavra_falha_sem_estender(self):
        resultado = bancada.avaliar_par([[(0, True)]], [], [0], sat=True)
        self.assertEqual(resultado["veredito"], bancada.FALHOU_SAT)
        self.assertEqual(resultado["cortes_conferidos"], 2)
        self.assertEqual(resultado["w"], [])

    def test_validacao_de_par_direto(self):
        chamadas_invalidas = [
            lambda: bancada.avaliar_par([[(0, 1)]], [], []),
            lambda: bancada.avaliar_par([[(True, True)]], [], []),
            lambda: bancada.avaliar_par([[(0, True)]], [0], []),
            lambda: bancada.avaliar_par([[(0, True)]], [], [-1]),
            lambda: bancada.avaliar_par([], [], [], sat=1),
            lambda: bancada.avaliar_par([], [], [], max_vars_oraculo=-1),
        ]
        for chamada in chamadas_invalidas:
            with self.subTest(chamada=chamada), self.assertRaises(bancada.ErroEntrada):
                chamada()


class Candidatos(unittest.TestCase):
    def test_excecao_do_candidato_e_isolada(self):
        def quebra(_formula):
            raise RuntimeError("falha deliberada")

        resultado = bancada.avaliar_caso(caso("quebra", []), quebra)
        self.assertEqual(resultado["veredito"], bancada.ERRO_CANDIDATO)
        self.assertIn("falha deliberada", resultado["erro"])
        self.assertFalse(resultado["sucesso"])

    def test_system_exit_do_candidato_nao_derruba_a_bancada(self):
        def sai(_formula):
            raise SystemExit(7)

        resultado = bancada.avaliar_caso(caso("saida", []), sai)
        self.assertEqual(resultado["veredito"], bancada.ERRO_CANDIDATO)

    def test_retornos_invalidos_do_candidato(self):
        retornos = [
            None,
            [False],
            ([0], [0]),
            ([False], [-1]),
            ([False], [True]),
        ]
        for retorno in retornos:
            with self.subTest(retorno=retorno):
                resultado = bancada.avaliar_caso(
                    caso("retorno", [[(0, True)]]), lambda _formula, r=retorno: r
                )
                self.assertEqual(resultado["veredito"], bancada.ERRO_CANDIDATO)

    def test_candidato_local_usa_contagem_e_desempate_deterministico(self):
        w, sigma = candidatos_exemplo.ordem(FORMULA_ORDEM)
        self.assertEqual(w, [False, False])
        self.assertEqual(sigma, [1, 0])
        resultado = bancada.avaliar_caso(caso("local", FORMULA_ORDEM), candidatos_exemplo.ordem)
        self.assertEqual(resultado["veredito"], bancada.FALHOU_SAT)
        self.assertEqual(resultado["origem_par"], "candidato")

    def test_falhas_de_carregamento_do_candidato(self):
        with self.assertRaises(bancada.ErroCandidato):
            bancada.carregar_candidato(BASE / "candidato_inexistente.py")
        with tempfile.TemporaryDirectory(dir=BASE) as temporario:
            raiz = Path(temporario)
            sem_ordem = raiz / "sem_ordem.py"
            sem_ordem.write_text("valor = 1\n", encoding="utf-8")
            with self.assertRaises(bancada.ErroCandidato):
                bancada.carregar_candidato(sem_ordem)
            sintaxe = raiz / "sintaxe.py"
            sintaxe.write_text("def ordem(:\n", encoding="utf-8")
            with self.assertRaises(bancada.ErroCandidato):
                bancada.carregar_candidato(sintaxe)


class CarregamentoDeCasos(unittest.TestCase):
    def test_casos_de_exemplo_sao_validados(self):
        casos = bancada.carregar_casos(CASOS_EXEMPLO)
        self.assertEqual(len(casos), 11)
        self.assertEqual(len({item["nome"] for item in casos}), 11)
        php5 = next(item for item in casos if item["nome"] == "PHP_5_4")
        self.assertIs(php5["sat"], False)
        self.assertEqual(len(php5["formula"]), 45)

    def test_json_invalido_e_rejeitado(self):
        invalidos = [
            [],
            {"versao": 2, "casos": []},
            {"versao": True, "casos": []},
            {"versao": 1, "casos": [{"nome": "x", "formula": [], "extra": 1}]},
            {"versao": 1, "casos": [{"nome": "x", "formula": [], "w": []}]},
            {"versao": 1, "casos": [{"nome": "x", "formula": [], "sat": 1}]},
            {"versao": 1, "casos": [{"nome": "x", "formula": [[[-1, True]]]}]},
            {"versao": 1, "casos": [{"nome": "x", "formula": [[[True, True]]]}]},
            {"versao": 1, "casos": [{"nome": "x", "formula": [[[0]]]}]},
            {
                "versao": 1,
                "casos": [
                    {"nome": "x", "formula": []},
                    {"nome": "x", "formula": []},
                ],
            },
        ]
        with tempfile.TemporaryDirectory(dir=BASE) as temporario:
            caminho = Path(temporario) / "casos.json"
            for dados in invalidos:
                with self.subTest(dados=dados):
                    caminho.write_text(json.dumps(dados), encoding="utf-8")
                    with self.assertRaises(bancada.ErroEntrada):
                        bancada.carregar_casos(caminho)
            caminho.write_text("{não é JSON", encoding="utf-8")
            with self.assertRaises(bancada.ErroEntrada):
                bancada.carregar_casos(caminho)


class InterfaceDeLinhaDeComando(unittest.TestCase):
    def executar_cli(self, candidato, casos, saida, *extras):
        return subprocess.run(
            [
                sys.executable,
                str(BASE / "bancada_ordem.py"),
                str(candidato),
                str(casos),
                "--saida",
                str(saida),
                *extras,
            ],
            cwd=BASE,
            text=True,
            capture_output=True,
            timeout=30,
            check=False,
        )

    def gravar_casos(self, caminho, casos):
        caminho.write_text(
            json.dumps({"versao": 1, "casos": casos}), encoding="utf-8"
        )

    def test_cli_sucesso_com_formula_vazia(self):
        with tempfile.TemporaryDirectory(dir=BASE) as temporario:
            raiz = Path(temporario)
            casos = raiz / "casos.json"
            saida = raiz / "resultado.json"
            self.gravar_casos(casos, [{"nome": "vazia", "formula": []}])
            processo = self.executar_cli(CANDIDATO_EXEMPLO, casos, saida)
            self.assertEqual(processo.returncode, 0, processo.stderr)
            documento = json.loads(saida.read_text(encoding="utf-8"))
            self.assertEqual(documento["resumo"]["aprovados"], 1)
            self.assertEqual(documento["resumo"]["falhas"], 0)

    def test_cli_retorna_nao_zero_em_falha_sat(self):
        with tempfile.TemporaryDirectory(dir=BASE) as temporario:
            raiz = Path(temporario)
            casos = raiz / "casos.json"
            saida = raiz / "resultado.json"
            self.gravar_casos(casos, [{"nome": "errada", "formula": FORMULA_ORDEM}])
            processo = self.executar_cli(CANDIDATO_EXEMPLO, casos, saida)
            self.assertEqual(processo.returncode, 1, processo.stderr)
            documento = json.loads(saida.read_text(encoding="utf-8"))
            self.assertEqual(documento["resultados"][0]["veredito"], bancada.FALHOU_SAT)

    def test_cli_retorna_nao_zero_no_limite_do_oraculo(self):
        with tempfile.TemporaryDirectory(dir=BASE) as temporario:
            raiz = Path(temporario)
            casos = raiz / "casos.json"
            saida = raiz / "resultado.json"
            formula = [[[0, True]], [[1, True]]]
            self.gravar_casos(casos, [{"nome": "desconhecido", "formula": formula}])
            processo = self.executar_cli(
                CANDIDATO_EXEMPLO, casos, saida, "--max-vars-oraculo", "1"
            )
            self.assertEqual(processo.returncode, 1, processo.stderr)
            documento = json.loads(saida.read_text(encoding="utf-8"))
            self.assertEqual(documento["resultados"][0]["veredito"], bancada.ORACULO_LIMITE)

    def test_cli_retorna_nao_zero_em_erro_de_candidato(self):
        with tempfile.TemporaryDirectory(dir=BASE) as temporario:
            raiz = Path(temporario)
            casos = raiz / "casos.json"
            saida = raiz / "resultado.json"
            self.gravar_casos(casos, [])
            processo = self.executar_cli(raiz / "ausente.py", casos, saida)
            self.assertEqual(processo.returncode, 1)
            self.assertEqual(json.loads(saida.read_text(encoding="utf-8"))["veredito"], bancada.ERRO_CANDIDATO)

    def test_cli_retorna_dois_em_erro_de_entrada(self):
        with tempfile.TemporaryDirectory(dir=BASE) as temporario:
            raiz = Path(temporario)
            casos = raiz / "casos.json"
            saida = raiz / "resultado.json"
            casos.write_text("[]", encoding="utf-8")
            processo = self.executar_cli(CANDIDATO_EXEMPLO, casos, saida)
            self.assertEqual(processo.returncode, 2)
            self.assertEqual(json.loads(saida.read_text(encoding="utf-8"))["veredito"], bancada.ERRO_ENTRADA)

    def test_smoke_dos_exemplos_e_falhas_visiveis(self):
        with tempfile.TemporaryDirectory(dir=BASE) as temporario:
            saida = Path(temporario) / "resultado.json"
            processo = self.executar_cli(CANDIDATO_EXEMPLO, CASOS_EXEMPLO, saida)
            self.assertEqual(processo.returncode, 1, processo.stderr)
            documento = json.loads(saida.read_text(encoding="utf-8"))
            por_nome = {item["nome"]: item for item in documento["resultados"]}
            self.assertEqual(por_nome["ordem_errada_pela_heuristica"]["veredito"], bancada.FALHOU_SAT)
            self.assertEqual(por_nome["ordem_errada_pela_heuristica"]["origem_par"], "candidato")
            self.assertEqual(por_nome["literal_fora_da_palavra"]["veredito"], bancada.FALHOU_SAT)
            self.assertEqual(por_nome["clausula_vazia"]["veredito"], bancada.VACUO_UNSAT)
            self.assertEqual(por_nome["PHP_3_2"]["veredito"], bancada.VACUO_UNSAT)
            self.assertEqual(por_nome["PHP_3_2"]["atribuicoes_testadas"], 64)
            self.assertEqual(por_nome["PHP_5_4"]["veredito"], bancada.VACUO_UNSAT)
            self.assertEqual(por_nome["PHP_5_4"]["sat_origem"], "declarado")
            self.assertIsNone(por_nome["PHP_5_4"]["atribuicoes_testadas"])
            self.assertGreaterEqual(documento["resumo"]["falhas"], 2)
            self.assertEqual(
                documento["resumo"]["total"],
                documento["resumo"]["aprovados"] + documento["resumo"]["falhas"],
            )


if __name__ == "__main__":
    unittest.main()
