#!/usr/bin/env python3
"""
polinomio_fita_corrigido.py — a bancada do Qwen (QWEN PR 1, commit cb254d6, 31/12/2026) com a
conferência REAL (a fórmula é lida) e as contas que o módulo Lean
`TGLExt/Fronteira418/QWEN/OPolinomioNaFitaDoQwen.lean` prova em teorema.

Fora do selo: é bancada (medida), não prova. Cada número daqui tem o teorema correspondente no módulo.

Erratas do script original (conferidas rodando-o sem mudança):
  1. `conferencia(fita, sigma, nome)` confere `sigma == fita XOR nome` com `sigma := fita XOR nome`:
     é sempre verdade e NÃO lê as cláusulas. Por isso os três transportes "acham" 0ⁿ em todo teste.
  2. No Teste 1, 00 não é Nome (viola x1 ∨ x2); o único Nome é 11.
  3. No Teste 2, os Nomes são as palavras com um 0 e um 1; 0000 e 1111 são exatamente as NÃO-Nomes.
  4. `mecanismo_beta(fita)` com fita = 0ⁿ divide 0 por 0 (NaN); com fita ≠ 0, `u @ fita = fita`
     (a fita é ponto fixo) e `u @ 0 = 0`: partindo de 0ⁿ nada se move. As cláusulas não entram.
"""

import itertools
import json
import math
import sys

BETA = 0.0120313  # betatgl = α·√e


def vale(lit, x):
    v = abs(lit) - 1
    return x[v] == 1 if lit > 0 else x[v] == 0


def custo(clausulas, x):
    """Número de cláusulas violadas (custoCNF do kernel)."""
    return sum(1 for C in clausulas if not any(vale(l, x) for l in C))


def e_nome(clausulas, x):
    return custo(clausulas, x) == 0


def palavras(n):
    return [tuple(b) for b in itertools.product([0, 1], repeat=n)]


def global_(clausulas, n, ordem=None):
    ordem = ordem or palavras(n)
    for i, x in enumerate(ordem, 1):
        if e_nome(clausulas, x):
            return x, i
    return None, len(ordem)


def local_(clausulas, n):
    x = (0,) * n
    avaliacoes = 1
    c = custo(clausulas, x)
    passos = 0
    while c > 0:
        melhor, cm = None, c
        for i in range(n):
            y = tuple(1 - b if j == i else b for j, b in enumerate(x))
            avaliacoes += 1
            cy = custo(clausulas, y)
            if cy < cm:
                melhor, cm = y, cy
        if melhor is None:
            return None, x, passos, avaliacoes  # mínimo local
        x, c, passos = melhor, cm, passos + 1
    return x, x, passos, avaliacoes


def mecanismo_no_vetor(u, v, beta=BETA):
    """((1−β)·1 + β·p_u) v, p_u = projetor na direção u (0 se u = 0)."""
    uu = sum(a * a for a in u)
    if uu == 0:
        return [(1 - beta) * b for b in v]
    c = sum(a * b for a, b in zip(u, v)) / uu
    return [(1 - beta) * b + beta * c * a for a, b in zip(u, v)]


def main():
    out = {}
    # Teste 1 do Qwen
    t1 = [[1, 2], [-1, 2], [1, -2]]
    nomes1 = [x for x in palavras(2) if e_nome(t1, x)]
    loc1 = local_(t1, 2)
    out["teste1"] = {
        "nomes": nomes1,
        "00_e_nome": e_nome(t1, (0, 0)),
        "custo_00_e_vizinhos": [custo(t1, (0, 0)), custo(t1, (1, 0)), custo(t1, (0, 1))],
        "local_acha": loc1[0],
        "local_parou_em": loc1[1],
        "global_acha": global_(t1, 2),
    }
    # Teste 2 do Qwen
    t2 = [[1, 2, 3, 4], [-1, -2, -3, -4]]
    nomes2 = [x for x in palavras(4) if e_nome(t2, x)]
    nao2 = [x for x in palavras(4) if not e_nome(t2, x)]
    out["teste2"] = {"n_nomes": len(nomes2), "nao_nomes": nao2,
                     "local": local_(t2, 4)[0], "global": global_(t2, 4)}
    # Global: Nome único na última palavra da ordem (n cláusulas unitárias)
    g = {}
    for n in range(1, 13):
        unit = [[i + 1] for i in range(n)]  # único Nome 1ⁿ, última na ordem lexicográfica
        g[n] = global_(unit, n)[1]
    out["global_nome_unico_avaliacoes"] = g
    # Marginal de uma lei invariante pelo complemento, na fórmula autocomplementar do Teste 2
    peso = {x: math.exp(-custo(t2, x) / BETA) for x in palavras(4)}
    Z = sum(peso.values())
    out["marginais_gibbs_teste2"] = [sum(w for x, w in peso.items() if x[i] == 1) / Z for i in range(4)]
    # Compressão do Qwen no vetor de bits
    out["mecanismo_fita_e_ponto_fixo"] = mecanismo_no_vetor([1, 0, 1], [1, 0, 1])
    out["mecanismo_no_zero"] = mecanismo_no_vetor([1, 0, 1], [0, 0, 0])
    # β adaptativo = um passo com β_eff = 1 − ∏(1−βᵢ)
    bs = [0.3, 0.1, 0.05, 0.2]
    prod = 1.0
    for b in bs:
        prod *= 1 - b
    out["beta_adaptativo"] = {"betas": bs, "beta_eff": 1 - prod}
    # Passos para suprimir 2^{-n}
    out["passos_para_2_menos_n"] = {n: math.ceil(n * math.log(2) / -math.log(1 - BETA)) for n in (4, 8, 16, 32)}
    # Tempo imaginário: fração do Nome e aceitação da pós-seleção (Nome único, n cláusulas unitárias)
    ti = {}
    for n in range(2, 13):
        unit = [[i + 1] for i in range(n)]
        tau = n * math.log(2)
        q = [math.exp(-tau * custo(unit, x)) for x in palavras(n)]
        fr = 1 / sum(q)
        ac = sum(q) / 2 ** n
        ti[n] = {"fracao_do_nome": fr, "aceitacao": ac, "cota_2_1_menos_n": 2 ** (1 - n)}
    out["tempo_imaginario_tau_nln2"] = ti
    # Decomposição em pares: 4 cláusulas cruzadas em x1, x3 (blocos {1,2}, {3,4})
    cruz = [[1, 3], [1, -3], [-1, 3], [-1, -3]]
    internas = {0: [C for C in cruz if all(abs(l) in (1, 2) for l in C)],
                1: [C for C in cruz if all(abs(l) in (3, 4) for l in C)]}
    out["decomposicao_pares"] = {"clausulas_internas": internas,
                                 "formula_tem_nome": any(e_nome(cruz, x) for x in palavras(4))}
    json.dump(out, sys.stdout, indent=1, default=str)
    print()


if __name__ == "__main__":
    main()
