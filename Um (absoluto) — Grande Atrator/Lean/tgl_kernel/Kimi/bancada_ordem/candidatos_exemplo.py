"""Candidato local propositalmente simples: heurística, não certificado geral."""


def ordem(formula):
    """Usa somente a fórmula; não recebe nem consulta testemunhas conhecidas.

    A palavra inicial é falsa e tem comprimento max(índice)+1. Cada índice
    citado aparece uma vez em sigma, por contagem decrescente de ocorrências;
    índices empatados são ordenados pelo próprio valor crescente.
    """
    contagem = {}
    maximo = -1
    for clausula in formula:
        for indice, _polaridade in clausula:
            contagem[indice] = contagem.get(indice, 0) + 1
            maximo = max(maximo, indice)
    w = [False] * (maximo + 1)
    sigma = sorted(contagem, key=lambda indice: (-contagem[indice], indice))
    return w, sigma
