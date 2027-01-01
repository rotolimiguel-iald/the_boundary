#!/usr/bin/env python3
"""Diagnóstico finito e reproduzível da onda de PR47 em formulaDaMedia.

Reutiliza o verificador de ``bancada_ordem.py`` e a onda de
``candidato_onda.py``. A busca é deliberadamente limitada a 2**5 atribuições,
6 cortes do candidato e 5! permutações. Não é um algoritmo geral ou polinomial.
"""

from __future__ import annotations

from decimal import Decimal, localcontext
from fractions import Fraction
import itertools
import json
import math
from pathlib import Path
from typing import Any, Sequence

import bancada_ordem
import candidato_onda


FORMULA_PR47 = [
    [(0, True), (3, True)],
    [(2, False), (3, True)],
    [(1, True), (2, True), (3, False), (4, True)],
    [(0, False), (1, False), (3, False), (4, True)],
    [(3, True), (4, False)],
    [(0, True), (4, False)],
    [(2, False), (4, False)],
]
ALTURA = Fraction(1, 2)
PRECISAO_DECIMAL = 40


def texto_da_palavra(palavra: Sequence[bool]) -> str:
    """Converte a ordem de bits da lista diretamente para texto."""
    return "".join("1" if bit else "0" for bit in palavra)


def dados_da_fracao(valor: Fraction) -> dict[str, Any]:
    """Serializa um racional sem perder seu valor exato."""
    with localcontext() as contexto:
        contexto.prec = PRECISAO_DECIMAL
        decimal = format(Decimal(valor.numerator) / Decimal(valor.denominator), "f")
    return {
        "fraction": str(valor),
        "numerator": valor.numerator,
        "denominator": valor.denominator,
        "decimal": decimal,
        "decimal_context_precision": PRECISAO_DECIMAL,
    }


def indices_violados(
    formula: Sequence[Sequence[Sequence[Any]]], palavra: Sequence[bool]
) -> list[int]:
    """Usa o próprio verificador, cláusula por cláusula."""
    return [
        indice
        for indice, clausula in enumerate(formula)
        if not bancada_ordem.verifica_na_fita([clausula], palavra)
    ]


def registro_da_palavra(
    formula: Sequence[Sequence[Sequence[Any]]], palavra: Sequence[bool]
) -> dict[str, Any]:
    violados = indices_violados(formula, palavra)
    aceita = bancada_ordem.verifica_na_fita(formula, palavra)
    assert aceita == (not violados)
    return {
        "word": texto_da_palavra(palavra),
        "bits": list(palavra),
        "accepted": aceita,
        "violated_clause_indices": violados,
    }


def analisar_cortes(
    formula: Sequence[Sequence[Sequence[Any]]],
    w: Sequence[bool],
    sigma: Sequence[int],
) -> list[dict[str, Any]]:
    cortes = []
    for k in range(len(sigma) + 1):
        palavra = bancada_ordem.inverte_as_primeiras(w, sigma, k)
        cortes.append({"k": k, **registro_da_palavra(formula, palavra)})
    return cortes


def primeiro_aceite(
    formula: Sequence[Sequence[Sequence[Any]]],
    w: Sequence[bool],
    sigma: Sequence[int],
) -> tuple[int | None, str | None]:
    resultado = bancada_ordem.primeiro_corte_aceite(formula, w, sigma)
    if resultado is None:
        return None, None
    k, palavra = resultado
    return k, texto_da_palavra(palavra)


def construir_diagnostico() -> dict[str, Any]:
    formula = bancada_ordem.validar_formula(FORMULA_PR47)
    n = max(indice for clausula in formula for indice, _ in clausula) + 1

    # Toda decisão de Name abaixo vem do verificador reutilizado.
    atribuicoes = []
    for bits in itertools.product((False, True), repeat=n):
        registro = registro_da_palavra(formula, bits)
        registro["is_Name"] = registro["accepted"]
        atribuicoes.append(registro)
    names = [registro for registro in atribuicoes if registro["is_Name"]]
    name_words = [registro["word"] for registro in names]

    w_candidato, sigma_candidato = candidato_onda.ordem(formula)
    assert w_candidato == [False] * n
    w = w_candidato

    massa_name = Fraction(1)
    massa_nao_name = ALTURA * ALTURA
    massas = [
        massa_name if registro["is_Name"] else massa_nao_name
        for registro in atribuicoes
    ]
    massa_total = sum(massas, Fraction(0))
    contagens_ni = [
        sum(1 for registro in names if registro["bits"][i]) for i in range(n)
    ]

    coordenadas = []
    valores_exatos = []
    for i in range(n):
        discordantes = [
            (registro, massa)
            for registro, massa in zip(atribuicoes, massas)
            if registro["bits"][i] != w[i]
        ]
        massa_discordante = sum((massa for _, massa in discordantes), Fraction(0))
        valor = massa_discordante / massa_total if massa_total else Fraction(0)
        valores_exatos.append(valor)
        total_com_1 = sum(
            1 for registro in atribuicoes if registro["bits"][i]
        )
        names_com_1 = contagens_ni[i]
        coordenadas.append(
            {
                "index": i,
                "Ni": names_com_1,
                "all_assignments_with_1": total_com_1,
                "non_Names_with_1": total_com_1 - names_com_1,
                "discordant_mass": dados_da_fracao(massa_discordante),
                "exact_coordinate": dados_da_fracao(valor),
            }
        )

    # Confere a implementação de ponto flutuante contra os racionais exatos.
    coordenadas_float = candidato_onda.leitura_da_onda(formula, float(ALTURA))
    assert len(coordenadas_float) == n
    assert all(
        math.isclose(obtida, float(exata), rel_tol=1e-14, abs_tol=1e-15)
        for obtida, exata in zip(coordenadas_float, valores_exatos)
    )
    sigma_por_racionais = sorted(
        range(n), key=lambda i: (-valores_exatos[i], i)
    )
    assert sigma_candidato == sigma_por_racionais

    cortes_candidato = analisar_cortes(formula, w, sigma_candidato)
    k_candidato, testemunha_candidato = primeiro_aceite(formula, w, sigma_candidato)
    aceites_candidato = [corte for corte in cortes_candidato if corte["accepted"]]
    assert (k_candidato is None) == (not aceites_candidato)
    if aceites_candidato:
        assert k_candidato == aceites_candidato[0]["k"]
        assert testemunha_candidato == aceites_candidato[0]["word"]

    # itertools.permutations(range(n)) já percorre em ordem lexicográfica.
    permutacoes = []
    for sigma in itertools.permutations(range(n)):
        k, testemunha = primeiro_aceite(formula, w, sigma)
        permutacoes.append(
            {
                "sigma": list(sigma),
                "faithful": k is not None,
                "accepting_k": k,
                "witness": testemunha,
            }
        )
    fieis = [registro for registro in permutacoes if registro["faithful"]]
    primeiro_fiel = fieis[0] if fieis else None
    assert len(permutacoes) == math.factorial(n)
    assert len({tuple(registro["sigma"]) for registro in permutacoes}) == len(permutacoes)
    assert all(
        registro["faithful"]
        == any(
            corte["accepted"]
            for corte in analisar_cortes(formula, w, registro["sigma"])
        )
        for registro in permutacoes
    )

    sigma_reparo = list(range(n))
    cortes_reparo = analisar_cortes(formula, w, sigma_reparo)
    k_reparo, name_reparo = primeiro_aceite(formula, w, sigma_reparo)
    assert k_reparo is not None and name_reparo in name_words
    assert cortes_reparo[k_reparo]["accepted"]
    reparo = {
        "sigma": sigma_reparo,
        "faithful": True,
        "first_accepted_k": k_reparo,
        "Name": name_reparo,
        "witness_is_verified_Name": name_reparo in name_words,
        "accepted_cut": cortes_reparo[k_reparo],
    }

    # s é mínimo no sentido PR47 se seus bits 1 estiverem contidos em todo Name t.
    names_com_uns = [
        {
            "Name": registro["word"],
            "one_indices": [i for i, bit in enumerate(registro["bits"]) if bit],
            "hamming_weight": sum(registro["bits"]),
        }
        for registro in names
    ]
    intersecao = set(names_com_uns[0]["one_indices"]) if names_com_uns else set()
    for registro in names_com_uns:
        intersecao.intersection_update(registro["one_indices"])

    condicao_por_name = []
    for registro_s in names_com_uns:
        uns_s = set(registro_s["one_indices"])
        contraexemplo = next(
            (
                registro_t
                for registro_t in names_com_uns
                if not uns_s <= set(registro_t["one_indices"])
            ),
            None,
        )
        satisfaz = contraexemplo is None
        condicao_por_name.append(
            {
                "Name": registro_s["Name"],
                "one_indices": registro_s["one_indices"],
                "satisfies_minimum_Name_condition": satisfaz,
                "counterexample_Name": (
                    contraexemplo["Name"] if contraexemplo is not None else None
                ),
            }
        )
    qualificados = [
        registro["Name"]
        for registro in condicao_por_name
        if registro["satisfies_minimum_Name_condition"]
    ]
    # Todo Name qualificado precisa estar contido na interseção de todos os Names.
    assert all(
        set(next(r["one_indices"] for r in names_com_uns if r["Name"] == nome))
        <= intersecao
        for nome in qualificados
    )

    peso_minimo = min(registro["hamming_weight"] for registro in names_com_uns)
    names_peso_minimo = [
        registro for registro in names_com_uns
        if registro["hamming_weight"] == peso_minimo
    ]
    ordens_peso_minimo = []
    for registro in names_peso_minimo:
        uns = registro["one_indices"]
        sigma = uns + [i for i in range(n) if i not in uns]
        palavra_no_peso = bancada_ordem.inverte_as_primeiras(w, sigma, peso_minimo)
        assert texto_da_palavra(palavra_no_peso) == registro["Name"]
        assert bancada_ordem.verifica_na_fita(formula, palavra_no_peso)
        k, testemunha = primeiro_aceite(formula, w, sigma)
        assert k is not None
        ordens_peso_minimo.append(
            {
                "chosen_Name": registro["Name"],
                "one_indices": uns,
                "sigma_one_indices_first": sigma,
                "chosen_Name_reached_at_k": peso_minimo,
                "chosen_Name_accepted_at_that_cut": True,
                "faithful": True,
                "first_accepted_k": k,
                "first_witness": testemunha,
            }
        )

    # Conferências com os fatos exatos fornecidos para esta instância PR47.
    assert n == 5 and len(atribuicoes) == 32
    assert sorted(name_words) == sorted([
        "10000", "11000", "01010", "00110",
        "10110", "01110", "10011", "11011",
    ])
    assert contagens_ni == [5, 4, 3, 6, 2]
    assert len(names) == 8 and massa_total == 14
    assert valores_exatos == [Fraction(3 * ni + 16, 56) for ni in contagens_ni]
    assert sigma_candidato == [3, 0, 1, 2, 4]
    assert not aceites_candidato
    assert sigma_reparo == [0, 1, 2, 3, 4]
    assert not qualificados

    documento = {
        "schema_version": 1,
        "case": "PR47 formulaDaMedia wave candidate",
        "scope": {
            "variables": n,
            "assignments_enumerated": len(atribuicoes),
            "candidate_cuts_enumerated": len(cortes_candidato),
            "permutations_enumerated": len(permutacoes),
            "deterministic": True,
            "external_dependencies": False,
        },
        "input": {
            "formulaDaMedia": formula,
            "w": w,
            "w_word": texto_da_palavra(w),
            "a": dados_da_fracao(ALTURA),
            "Name_semantics": "accepted by bancada_ordem.verifica_na_fita",
            "list_bit_order": "character i is bit i; 0=false, 1=true",
        },
        "assignments": atribuicoes,
        "Names": {
            "count": len(names),
            "words_in_assignment_enumeration_order": name_words,
            "records": names_com_uns,
        },
        "wave": {
            "Name_mass": dados_da_fracao(massa_name),
            "non_Name_mass_a_squared": dados_da_fracao(massa_nao_name),
            "N": len(names),
            "Ni": contagens_ni,
            "total_mass": dados_da_fracao(massa_total),
            "coordinates": coordenadas,
            "candidate_sigma": sigma_candidato,
            "sorting_rule": "decreasing exact coordinate, then increasing index",
            "float_implementation_matches_exact": True,
        },
        "candidate_cuts": {
            "sigma": sigma_candidato,
            "faithful": bool(aceites_candidato),
            "accepted_cut_count": len(aceites_candidato),
            "first_accepted_k": k_candidato,
            "witness": testemunha_candidato,
            "cuts": cortes_candidato,
        },
        "permutations": {
            "lexicographic_order": True,
            "total": len(permutacoes),
            "faithful_count": len(fieis),
            "faithful_sigmas": [registro["sigma"] for registro in fieis],
            "first_faithful": primeiro_fiel,
            "all": permutacoes,
        },
        "repair": reparo,
        "minimum_Name_analysis": {
            "condition": (
                "Name s qualifies iff for every Name t, every 1-bit of s "
                "is also 1 in t"
            ),
            "intersection_of_all_Name_one_indices": sorted(intersecao),
            "exists_Name_satisfying_condition": bool(qualificados),
            "qualifying_Names": qualificados,
            "per_Name_checks": condicao_por_name,
            "minimum_hamming_weight": peso_minimo,
            "minimum_hamming_weight_Names": [
                registro["Name"] for registro in names_peso_minimo
            ],
            "one_indices_first_orders": ordens_peso_minimo,
            "every_minimum_hamming_choice_has_faithful_one_indices_first_order": all(
                registro["faithful"] for registro in ordens_peso_minimo
            ),
        },
        "explanations": {
            "why_sorting_the_average_fails_here": {
                "observed_accepted_cuts": len(aceites_candidato),
                "violated_clause_indices_by_k": {
                    str(corte["k"]): corte["violated_clause_indices"]
                    for corte in cortes_candidato
                },
                "reason": (
                    "Each coordinate aggregates squared wave mass over assignments "
                    "that differ at one index. Sorting those averages does not "
                    "ensure that a prefix of flips reaches any satisfying Name; "
                    "non-Names also contribute mass a^2. The six checked cuts "
                    "give a concrete finite counterexample for this candidate."
                ),
            },
            "why_the_repair_works_on_this_finite_instance": {
                "sigma": sigma_reparo,
                "accepted_k": k_reparo,
                "accepted_Name": name_reparo,
                "reason": (
                    "Flipping the listed prefix through k produces the displayed "
                    "word, and the reused verifier accepts every clause there. "
                    "One accepted cut is sufficient for this finite order to be faithful."
                ),
                "scope": "only this fixed five-variable formula and w=00000",
                "is_general_algorithm": False,
                "is_polynomial_algorithm": False,
            },
            "why_Name_computation_or_choice_still_requires_search": {
                "reason": (
                    "The verifier accepts or rejects a supplied word but does not "
                    "construct a Name. Here Names, their weights and the minimum-Name "
                    "condition were learned only after exhaustive assignment enumeration; "
                    "orders were then checked separately. Choosing a suitable Name or "
                    "order on new inputs still needs a search or a newly supplied "
                    "constructive algorithm."
                ),
                "assignment_search_bound": "2^n assignments",
                "exhaustive_order_search_bound": "n! permutations",
                "new_general_algorithm_supplied": False,
                "complexity_disclaimer": (
                    "This finite experiment claims neither a general polynomial "
                    "algorithm nor any resolution of P versus NP."
                ),
            },
        },
        "internal_assertions": "passed",
    }
    return documento


def imprimir_resumo(documento: dict[str, Any]) -> None:
    names = documento["Names"]
    onda = documento["wave"]
    candidato = documento["candidate_cuts"]
    permutacoes = documento["permutations"]
    reparo = documento["repair"]
    minimos = documento["minimum_Name_analysis"]

    print("PR47 formulaDaMedia: bounded deterministic diagnostic")
    print(f"Assignments: {len(documento['assignments'])}; Names: {names['count']}")
    print("Names: " + ", ".join(names["words_in_assignment_enumeration_order"]))
    print(f"Ni: {onda['Ni']}; N: {onda['N']}; total mass: {onda['total_mass']['fraction']}")
    print("Candidate sigma: " + str(candidato["sigma"]))
    print("Candidate cuts:")
    for corte in candidato["cuts"]:
        print(
            f"  k={corte['k']}: word={corte['word']}; "
            f"accepted={str(corte['accepted']).lower()}; "
            f"violated={corte['violated_clause_indices']}"
        )
    print(
        f"Faithful permutations: {permutacoes['faithful_count']}/{permutacoes['total']}"
    )
    primeiro = permutacoes["first_faithful"]
    print(
        "First faithful lexicographic: "
        f"sigma={primeiro['sigma']}; k={primeiro['accepting_k']}; "
        f"witness={primeiro['witness']}"
    )
    print(
        f"Repair: sigma={reparo['sigma']}; first accepted k={reparo['first_accepted_k']}; "
        f"Name={reparo['Name']}"
    )
    print(
        "Minimum-Name condition: "
        f"exists={str(minimos['exists_Name_satisfying_condition']).lower()}; "
        f"qualifying Names={minimos['qualifying_Names']}"
    )
    print(
        f"Minimum Hamming weight: {minimos['minimum_hamming_weight']}; "
        f"Names={minimos['minimum_hamming_weight_Names']}"
    )
    for registro in minimos["one_indices_first_orders"]:
        print(
            f"Minimum-Name one-indices-first order: chosen={registro['chosen_Name']}; "
            f"sigma={registro['sigma_one_indices_first']}; "
            f"faithful={str(registro['faithful']).lower()}; "
            f"first k={registro['first_accepted_k']}; "
            f"witness={registro['first_witness']}"
        )
    print("Internal assertions: passed")


def main() -> int:
    documento = construir_diagnostico()
    destino = Path(__file__).resolve().with_name("diagnostico_formula_media.json")
    with destino.open("w", encoding="utf-8", newline="\n") as fluxo:
        json.dump(documento, fluxo, ensure_ascii=False, indent=2, allow_nan=False)
        fluxo.write("\n")
    imprimir_resumo(documento)
    print(f"JSON: {destino}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
