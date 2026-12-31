#!/usr/bin/env python3
"""Bancada finita e rigorosa para candidatos a ordens fiéis.

A conferência implementa exatamente a semântica de listas informada: fórmula
como lista de cláusulas, cláusula como lista de pares (índice, polaridade),
palavra como lista de booleanos e sigma como lista de índices naturais.

Um caso pode conter ``w`` e ``sigma`` para avaliar um par direto. Sem esses
campos, o par é produzido por ``ordem(formula)`` no módulo candidato. O campo
opcional ``sat`` é metadado confiável do caso; sem ele, usa-se um oráculo
exaustivo exponencial, limitado pelo número de variáveis efetivamente citadas.

Este programa testa pares finitos. Não estabelece algoritmo polinomial geral,
não prova P=NP e não constrói um habitante de ProdutorDaOrdemFiel.
"""

from __future__ import annotations

import argparse
import copy
import importlib.util
import itertools
import json
import sys
import time
from pathlib import Path
from typing import Any, Callable, Optional, Sequence


FIEL = "FIEL"
VACUO_UNSAT = "VACUO_UNSAT"
FALHOU_SAT = "FALHOU_SAT"
ACEITE_INDEVIDO = "ACEITE_INDEVIDO"
ERRO_CANDIDATO = "ERRO_CANDIDATO"
ORACULO_LIMITE = "ORACULO_LIMITE"
ERRO_ENTRADA = "ERRO_ENTRADA"

VEREDITOS = (
    FIEL,
    VACUO_UNSAT,
    FALHOU_SAT,
    ACEITE_INDEVIDO,
    ERRO_CANDIDATO,
    ORACULO_LIMITE,
)
VEREDITOS_SUCESSO = frozenset((FIEL, VACUO_UNSAT))

Formula = list[list[tuple[int, bool]]]
Ordem = Callable[[list], tuple[list[bool], list[int]]]


class ErroEntrada(ValueError):
    """JSON, fórmula ou par direto fora do formato validado."""


class ErroCandidato(RuntimeError):
    """Falha de importação, execução ou formato do candidato."""


def _eh_inteiro(valor: Any) -> bool:
    return isinstance(valor, int) and not isinstance(valor, bool)


def validar_formula(formula: Any) -> Formula:
    """Valida e normaliza uma fórmula sem alterar sua semântica."""
    if not isinstance(formula, list):
        raise ErroEntrada("formula deve ser uma lista de cláusulas")
    normalizada: Formula = []
    for numero_clausula, clausula in enumerate(formula):
        if not isinstance(clausula, list):
            raise ErroEntrada(f"cláusula {numero_clausula} deve ser uma lista")
        nova_clausula: list[tuple[int, bool]] = []
        for numero_literal, literal in enumerate(clausula):
            if not isinstance(literal, (list, tuple)) or len(literal) != 2:
                raise ErroEntrada(
                    f"literal {numero_clausula}/{numero_literal} deve ser [índice, polaridade]"
                )
            indice, polaridade = literal
            if not _eh_inteiro(indice) or indice < 0:
                raise ErroEntrada(
                    f"índice inválido no literal {numero_clausula}/{numero_literal}"
                )
            if not isinstance(polaridade, bool):
                raise ErroEntrada(
                    f"polaridade inválida no literal {numero_clausula}/{numero_literal}"
                )
            nova_clausula.append((indice, polaridade))
        normalizada.append(nova_clausula)
    return normalizada


def validar_palavra(w: Any) -> list[bool]:
    if not isinstance(w, list) or any(not isinstance(bit, bool) for bit in w):
        raise ErroEntrada("w deve ser uma lista contendo somente booleanos")
    return list(w)


def validar_sigma(sigma: Any) -> list[int]:
    if not isinstance(sigma, list) or any(
        not _eh_inteiro(indice) or indice < 0 for indice in sigma
    ):
        raise ErroEntrada("sigma deve ser uma lista de índices naturais")
    return list(sigma)


def verifica_na_fita(formula: Sequence[Sequence[Sequence[Any]]], bits: Sequence[bool]) -> bool:
    """Confere a disjunção de cada cláusula, sem estender a palavra."""
    return all(
        any(
            indice < len(bits) and bits[indice] == polaridade
            for indice, polaridade in clausula
        )
        for clausula in formula
    )


def inverte_as_primeiras(w: Sequence[bool], sigma: Sequence[int], k: int) -> list[bool]:
    """Aplica, da esquerda para a direita, os k primeiros flips de sigma."""
    if not _eh_inteiro(k) or not 0 <= k <= len(sigma):
        raise ValueError("k deve satisfazer 0 <= k <= len(sigma)")
    palavra = list(w)
    for indice in itertools.islice(sigma, k):
        if indice < len(palavra):
            palavra[indice] = not palavra[indice]
    return palavra


def primeiro_corte_aceite(
    formula: Sequence[Sequence[Sequence[Any]]],
    w: Sequence[bool],
    sigma: Sequence[int],
) -> Optional[tuple[int, list[bool]]]:
    """Retorna o primeiro (k, palavra) aceito, percorrendo k=0..len(sigma)."""
    for k in range(len(sigma) + 1):
        palavra = inverte_as_primeiras(w, sigma, k)
        if verifica_na_fita(formula, palavra):
            return k, palavra
    return None


def confere_os_cortes(
    formula: Sequence[Sequence[Sequence[Any]]],
    w: Sequence[bool],
    sigma: Sequence[int],
) -> bool:
    """Confere todos os cortes em ordem e para no primeiro aceite."""
    return primeiro_corte_aceite(formula, w, sigma) is not None


def contagens_da_formula(formula: Formula) -> dict[str, Optional[int]]:
    indices = {indice for clausula in formula for indice, _ in clausula}
    return {
        "variaveis": len(indices),
        "clausulas": len(formula),
        "literais": sum(len(clausula) for clausula in formula),
        "indice_maximo": max(indices) if indices else None,
    }


def _verifica_com_atribuicao(formula: Formula, atribuicao: dict[int, bool]) -> bool:
    # Todos os índices citados estão no dicionário; índices não citados são irrelevantes.
    return all(
        any(atribuicao[indice] == polaridade for indice, polaridade in clausula)
        for clausula in formula
    )


def oraculo_sat_exaustivo(
    formula: Formula, max_vars: int = 16
) -> tuple[Optional[bool], Optional[int]]:
    """Decide SAT por até 2^n atribuições; devolve (None, None) acima do limite.

    O resultado é evidência apenas para a fórmula finita examinada. A busca é
    exponencial no número n de índices distintos e não evidencia polinomialidade.
    """
    if not _eh_inteiro(max_vars) or max_vars < 0:
        raise ValueError("max_vars deve ser um inteiro não negativo")
    indices = sorted({indice for clausula in formula for indice, _ in clausula})
    if len(indices) > max_vars:
        return None, None
    testadas = 0
    for valores in itertools.product((False, True), repeat=len(indices)):
        testadas += 1
        atribuicao = dict(zip(indices, valores))
        if _verifica_com_atribuicao(formula, atribuicao):
            return True, testadas
    return False, testadas


def classificar_veredito(aceite: bool, sat: Optional[bool]) -> str:
    """Classifica sem transformar ausência de oráculo em sucesso."""
    if sat is None:
        return ORACULO_LIMITE
    if sat:
        return FIEL if aceite else FALHOU_SAT
    return ACEITE_INDEVIDO if aceite else VACUO_UNSAT


def _resolver_sat(
    formula: Formula, sat: Optional[bool], max_vars_oraculo: int
) -> tuple[Optional[bool], str, Optional[int]]:
    if sat is not None:
        return sat, "declarado", None
    valor, testadas = oraculo_sat_exaustivo(formula, max_vars_oraculo)
    if valor is None:
        return None, "indisponivel_limite", None
    return valor, "oraculo_exaustivo", testadas


def avaliar_par(
    formula: Any,
    w: Any,
    sigma: Any,
    *,
    sat: Optional[bool] = None,
    max_vars_oraculo: int = 16,
    nome: str = "par_direto",
    origem: str = "caso",
) -> dict[str, Any]:
    """API de par direto: valida, confere cortes e classifica um único caso."""
    inicio = time.perf_counter()
    formula_validada = validar_formula(formula)
    palavra = validar_palavra(w)
    ordem = validar_sigma(sigma)
    if sat is not None and not isinstance(sat, bool):
        raise ErroEntrada("sat, quando presente, deve ser booleano")
    if not _eh_inteiro(max_vars_oraculo) or max_vars_oraculo < 0:
        raise ErroEntrada("max_vars_oraculo deve ser um inteiro não negativo")

    aceite_info = primeiro_corte_aceite(formula_validada, palavra, ordem)
    aceite = aceite_info is not None
    primeiro_k = aceite_info[0] if aceite_info is not None else None
    palavra_aceite = aceite_info[1] if aceite_info is not None else None
    sat_resolvido, origem_sat, testadas = _resolver_sat(
        formula_validada, sat, max_vars_oraculo
    )
    veredito = classificar_veredito(aceite, sat_resolvido)
    duracao_ms = (time.perf_counter() - inicio) * 1000.0

    return {
        "nome": nome,
        "origem_par": origem,
        "veredito": veredito,
        "sucesso": veredito in VEREDITOS_SUCESSO,
        "sat": sat_resolvido,
        "sat_origem": origem_sat,
        "atribuicoes_testadas": testadas,
        "contagens": contagens_da_formula(formula_validada),
        "w": palavra,
        "sigma": ordem,
        "aceite": aceite,
        "primeiro_k": primeiro_k,
        "palavra_aceite": palavra_aceite,
        "cortes_conferidos": (primeiro_k + 1) if aceite else len(ordem) + 1,
        "duracao_candidato_ms": None,
        "duracao_avaliacao_ms": duracao_ms,
        "erro": None,
    }


def _erro_candidato(nome: str, inicio: float, exc: BaseException) -> dict[str, Any]:
    return {
        "nome": nome,
        "origem_par": "candidato",
        "veredito": ERRO_CANDIDATO,
        "sucesso": False,
        "sat": None,
        "sat_origem": "nao_consultado",
        "atribuicoes_testadas": None,
        "contagens": None,
        "w": None,
        "sigma": None,
        "aceite": False,
        "primeiro_k": None,
        "palavra_aceite": None,
        "cortes_conferidos": 0,
        "duracao_candidato_ms": (time.perf_counter() - inicio) * 1000.0,
        "duracao_avaliacao_ms": 0.0,
        "erro": f"{type(exc).__name__}: {exc}",
    }


def avaliar_caso(
    caso: dict[str, Any], ordem_candidato: Ordem, *, max_vars_oraculo: int = 16
) -> dict[str, Any]:
    """Avalia um caso já validado, isolando erros do candidato por caso."""
    nome = caso["nome"]
    if "w" in caso:
        return avaliar_par(
            caso["formula"],
            caso["w"],
            caso["sigma"],
            sat=caso.get("sat"),
            max_vars_oraculo=max_vars_oraculo,
            nome=nome,
            origem="caso",
        )

    inicio = time.perf_counter()
    try:
        par = ordem_candidato(copy.deepcopy(caso["formula"]))
        if not isinstance(par, (tuple, list)) or len(par) != 2:
            raise ErroCandidato("ordem(formula) deve retornar o par (w, sigma)")
        w, sigma = par
        # A validação do retorno faz parte do contrato do candidato.
        validar_palavra(w)
        validar_sigma(sigma)
    except BaseException as exc:  # inclui SystemExit sem derrubar a bancada
        return _erro_candidato(nome, inicio, exc)
    duracao_candidato_ms = (time.perf_counter() - inicio) * 1000.0
    try:
        resultado = avaliar_par(
            caso["formula"],
            w,
            sigma,
            sat=caso.get("sat"),
            max_vars_oraculo=max_vars_oraculo,
            nome=nome,
            origem="candidato",
        )
    except BaseException as exc:
        return _erro_candidato(nome, inicio, exc)
    resultado["duracao_candidato_ms"] = duracao_candidato_ms
    return resultado


def carregar_casos(caminho: str | Path) -> list[dict[str, Any]]:
    """Carrega JSON versionado e valida todos os casos antes da execução."""
    origem = Path(caminho)
    try:
        with origem.open("r", encoding="utf-8") as fluxo:
            dados = json.load(fluxo)
    except (OSError, json.JSONDecodeError) as exc:
        raise ErroEntrada(f"não foi possível ler os casos: {exc}") from exc
    if not isinstance(dados, dict) or set(dados) != {"versao", "casos"}:
        raise ErroEntrada("o JSON deve conter exatamente 'versao' e 'casos'")
    if not _eh_inteiro(dados["versao"]) or dados["versao"] != 1 or not isinstance(dados["casos"], list):
        raise ErroEntrada("versao deve ser o inteiro 1 e casos deve ser uma lista")

    casos: list[dict[str, Any]] = []
    nomes: set[str] = set()
    for posicao, bruto in enumerate(dados["casos"]):
        if not isinstance(bruto, dict):
            raise ErroEntrada(f"caso {posicao} deve ser um objeto")
        permitidos = {"nome", "formula", "sat", "w", "sigma"}
        if not set(bruto) <= permitidos or not {"nome", "formula"} <= set(bruto):
            raise ErroEntrada(f"caso {posicao} tem campos ausentes ou desconhecidos")
        nome = bruto["nome"]
        if not isinstance(nome, str) or not nome.strip() or nome in nomes:
            raise ErroEntrada(f"nome ausente, vazio ou repetido no caso {posicao}")
        if "sat" in bruto and not isinstance(bruto["sat"], bool):
            raise ErroEntrada(f"sat não booleano no caso '{nome}'")
        if ("w" in bruto) != ("sigma" in bruto):
            raise ErroEntrada(f"w e sigma devem aparecer juntos no caso '{nome}'")

        caso: dict[str, Any] = {
            "nome": nome,
            "formula": validar_formula(bruto["formula"]),
        }
        if "sat" in bruto:
            caso["sat"] = bruto["sat"]
        if "w" in bruto:
            try:
                caso["w"] = validar_palavra(bruto["w"])
                caso["sigma"] = validar_sigma(bruto["sigma"])
            except ErroEntrada as exc:
                raise ErroEntrada(f"par direto inválido no caso '{nome}': {exc}") from exc
        casos.append(caso)
        nomes.add(nome)
    return casos


def carregar_candidato(caminho: str | Path) -> Ordem:
    """Importa um arquivo Python e devolve sua função ordem validada."""
    origem = Path(caminho).resolve()
    if not origem.is_file():
        raise ErroCandidato(f"arquivo candidato inexistente: {origem}")
    # O nome depende do caminho e evita colisão com módulos da própria bancada.
    nome_modulo = f"_candidato_ordem_{abs(hash(str(origem))):x}"
    try:
        especificacao = importlib.util.spec_from_file_location(nome_modulo, origem)
        if especificacao is None or especificacao.loader is None:
            raise ErroCandidato("não foi possível criar o carregador do candidato")
        modulo = importlib.util.module_from_spec(especificacao)
        especificacao.loader.exec_module(modulo)
    except BaseException as exc:
        if isinstance(exc, ErroCandidato):
            raise
        raise ErroCandidato(f"falha ao importar candidato: {type(exc).__name__}: {exc}") from exc
    funcao = getattr(modulo, "ordem", None)
    if not callable(funcao):
        raise ErroCandidato("o módulo candidato não expõe ordem(formula) chamável")
    return funcao


def resumir(resultados: Sequence[dict[str, Any]]) -> dict[str, Any]:
    por_veredito = {veredito: 0 for veredito in VEREDITOS}
    for resultado in resultados:
        por_veredito[resultado["veredito"]] += 1
    aprovados = sum(por_veredito[v] for v in VEREDITOS_SUCESSO)
    total = len(resultados)
    return {
        "total": total,
        "aprovados": aprovados,
        "falhas": total - aprovados,
        "por_veredito": por_veredito,
        "sucesso": total == aprovados,
    }


def executar_bancada(
    caminho_candidato: str | Path,
    caminho_casos: str | Path,
    *,
    max_vars_oraculo: int = 16,
) -> dict[str, Any]:
    """Executa candidato/casos e devolve o documento JSON serializável."""
    if not _eh_inteiro(max_vars_oraculo) or max_vars_oraculo < 0:
        raise ErroEntrada("max_vars_oraculo deve ser um inteiro não negativo")
    casos = carregar_casos(caminho_casos)
    ordem_candidato = carregar_candidato(caminho_candidato)
    resultados = [
        avaliar_caso(caso, ordem_candidato, max_vars_oraculo=max_vars_oraculo)
        for caso in casos
    ]
    return {
        "versao": 1,
        "candidato": str(Path(caminho_candidato).resolve()),
        "arquivo_casos": str(Path(caminho_casos).resolve()),
        "oraculo": {
            "tipo": "SAT_exaustivo_limitado",
            "max_vars": max_vars_oraculo,
            "custo": "O(2^n * literais), n = número de índices distintos",
            "evidencia_polinomial": False,
            "sat_predeclarado_evita_enumeracao": True,
        },
        "resumo": resumir(resultados),
        "resultados": resultados,
    }


def escrever_json(caminho: str | Path, documento: dict[str, Any]) -> None:
    with Path(caminho).open("w", encoding="utf-8", newline="\n") as fluxo:
        json.dump(documento, fluxo, ensure_ascii=False, indent=2, allow_nan=False)
        fluxo.write("\n")


def construir_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Confere ordens finitas; o oráculo SAT ausente é exaustivo e exponencial."
    )
    parser.add_argument("candidato", help="arquivo Python que expõe ordem(formula)")
    parser.add_argument("casos", help="JSON versionado de casos validados")
    parser.add_argument(
        "-o", "--saida", default="resultado_ordem.json", help="caminho do JSON de resultado"
    )
    parser.add_argument(
        "--max-vars-oraculo",
        type=int,
        default=16,
        metavar="N",
        help="limite de variáveis para o oráculo exponencial (padrão: 16)",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = construir_parser().parse_args(argv)
    try:
        documento = executar_bancada(
            args.candidato, args.casos, max_vars_oraculo=args.max_vars_oraculo
        )
        escrever_json(args.saida, documento)
    except ErroCandidato as exc:
        documento = {"versao": 1, "veredito": ERRO_CANDIDATO, "erro": str(exc)}
        escrever_json(args.saida, documento)
        print(f"ERRO_CANDIDATO: {exc}", file=sys.stderr)
        return 1
    except (ErroEntrada, OSError, ValueError) as exc:
        documento = {"versao": 1, "veredito": ERRO_ENTRADA, "erro": str(exc)}
        try:
            escrever_json(args.saida, documento)
        except OSError:
            pass
        print(f"ERRO_ENTRADA: {exc}", file=sys.stderr)
        return 2

    resumo = documento["resumo"]
    contagens = ", ".join(
        f"{veredito}={quantidade}"
        for veredito, quantidade in resumo["por_veredito"].items()
        if quantidade
    )
    print(
        f"Casos: {resumo['total']}; aprovados: {resumo['aprovados']}; "
        f"falhas: {resumo['falhas']}. {contagens}"
    )
    print(f"Resultado JSON: {Path(args.saida).resolve()}")
    return 0 if resumo["sucesso"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
