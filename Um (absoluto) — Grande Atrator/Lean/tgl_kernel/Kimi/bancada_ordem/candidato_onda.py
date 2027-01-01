"""Adaptador finito da onda dos Nomes do PR47, separado do desenvolvimento Lean.

A palavra inicial é sempre toda falsa. A dimensão finita representada pela
fórmula é ``n = max(índice) + 1`` (ou zero para uma fórmula sem literais), e
as ``2**n`` palavras são enumeradas explicitamente. Em cada palavra, a onda
tem amplitude 1 quando o custo da CNF é zero e altura ``a`` nos demais casos.
A coordenada de ``i`` é a massa de amplitude ao quadrado nas palavras que
discordam da palavra inicial em ``i``, dividida pela massa total. Como na
divisão de Lean, denominador zero produz coordenada zero.

A ordenação usa somente coordenadas decrescentes, com desempate determinístico
pelo índice crescente. Não se afirma aqui equivalência com outro desempate Lean,
um algoritmo polinomial ou qualquer consequência de complexidade geral. O custo
é exponencial: tempo ``O(2**n * (n + número_de_literais))`` e espaço auxiliar
``O(n)``. Por isso, ``limite_n`` recusa entradas grandes antes da enumeração.
"""

from __future__ import annotations

import itertools
import math
from typing import Any, Sequence


ALTURA_PADRAO = 1 / 2
LIMITE_N_PADRAO = 16


def _dimensao(formula: Sequence[Sequence[Sequence[Any]]]) -> int:
    return max(
        (literal[0] + 1 for clausula in formula for literal in clausula),
        default=0,
    )


def _conferir_limite(n: int, limite_n: int) -> None:
    if (
        not isinstance(limite_n, int)
        or isinstance(limite_n, bool)
        or limite_n < 0
    ):
        raise ValueError("limite_n deve ser um inteiro não negativo")
    if n > limite_n:
        raise ValueError(
            f"n={n} excede limite_n={limite_n}; "
            "a enumeração explícita de 2^n atribuições foi recusada"
        )


def _custo_zero(
    formula: Sequence[Sequence[Sequence[Any]]], palavra: Sequence[bool]
) -> bool:
    """Confere se todas as cláusulas são satisfeitas, sem alterar a fórmula."""
    return all(
        any(palavra[indice] == polaridade for indice, polaridade in clausula)
        for clausula in formula
    )


def leitura_da_onda(
    formula: Sequence[Sequence[Sequence[Any]]],
    a: float = ALTURA_PADRAO,
    *,
    limite_n: int = LIMITE_N_PADRAO,
) -> list[float]:
    """Calcula ``leituraDaOnda`` na palavra inicial toda falsa.

    Esta função é pública para permitir a conferência numérica independente da
    ordenação. Nenhuma testemunha conhecida é recebida ou usada para escolher a
    palavra inicial ou a ordem.
    """
    n = _dimensao(formula)
    _conferir_limite(n, limite_n)
    try:
        altura = float(a)
    except (TypeError, ValueError) as exc:
        raise ValueError("a deve ser um número real finito") from exc
    if not math.isfinite(altura):
        raise ValueError("a deve ser um número real finito")

    massa_fora_dos_nomes = altura * altura
    massa_total = 0.0
    massas_discordantes = [0.0] * n

    # w = (False, ..., False); logo, discordar de w na letra i é ter bit True.
    for palavra in itertools.product((False, True), repeat=n):
        massa = (
            1.0 if _custo_zero(formula, palavra) else massa_fora_dos_nomes
        )
        massa_total += massa
        for indice, bit in enumerate(palavra):
            if bit:
                massas_discordantes[indice] += massa

    if massa_total == 0:
        return [0.0] * n
    return [massa / massa_total for massa in massas_discordantes]


def ordem_com_altura(
    formula: list[list[list[Any]]],
    a: float,
    *,
    limite_n: int = LIMITE_N_PADRAO,
) -> tuple[list[bool], list[int]]:
    """Produz ``(w, sigma)`` da fórmula, com altura explícita ``a``.

    ``sigma`` contém cada índice de ``0`` até ``n-1`` exatamente uma vez, em
    coordenada decrescente e, nos empates, índice crescente.
    """
    coordenadas = leitura_da_onda(formula, a, limite_n=limite_n)
    sigma = sorted(
        range(len(coordenadas)),
        key=lambda indice: (-coordenadas[indice], indice),
    )
    return [False] * len(coordenadas), sigma


def ordem(
    formula: list[list[list[Any]]],
    *,
    limite_n: int = LIMITE_N_PADRAO,
) -> tuple[list[bool], list[int]]:
    """Interface da bancada: altura fixa ``a = 1/2`` e palavra toda falsa."""
    return ordem_com_altura(formula, ALTURA_PADRAO, limite_n=limite_n)


__all__ = [
    "ALTURA_PADRAO",
    "LIMITE_N_PADRAO",
    "leitura_da_onda",
    "ordem",
    "ordem_com_altura",
]
