# Pré-produção da v417 — bancada da produção de Z

Estado: **pré-produção, não selada**. O `um.py` da v417 ainda não foi rodado por completo.

- `ZProduction.py` e `ZProduction_resultado.json` (operador, 08/12/2026): a produção direta de
  `Z(s) = Σ_x exp(−s·custoCNF(x))` pela definição, com a parada `stopTime` e a contagem de cada
  predicado de literal avaliado. Reexecutado em 08/12/2026 em outra máquina: saída idêntica ao JSON.
- Verificado [NUMÉRICO]: 425 fórmulas pequenas (n = 2, 3), decisão de SAT correta em todas pela regra
  `Z ≥ 1`, sem pressupor solução; controles de cláusula larga até n = 12.
- Custo medido: `2^n ·` (número de literais) avaliações. Com n = 12, 49.152 avaliações para uma
  inscrição de comprimento 59. É exponencial em n.
- No kernel [candidato]: `TGLExt.OOperadorDeConsciencia.a_producao_direta_paga_o_todo` tipa esse modelo
  de custo; `oNome` é o objeto (o conjunto das atribuições de custo zero) e `a_soma_le_o_conjunto` diz
  que a soma `Z` é só a leitura dele.

**Veredito da bancada: `NOT_ESTABLISHED_FOR_ARBITRARY_CNF`.** O prazo polinomial para produzir `Z` em
toda CNF não está demonstrado. Não se afirma `P = NP` nem `P ≠ NP`.
`AFronteiraNaLinguaClassica.AFronteira` segue `[OPEN]`.

## Acréscimo de 09/12/2026 — GravitonZ e JonesTowerZ

- `GravitonZ.py`, `GravitonZ_resultado.json` (operador) e `Pi_simbolico.py` (dependência): produção exata de
  `Z_φ(q) = Σ_x q^custoCNF(x)` por ADD (junção = produto, projeção = soma dos cofatores), com coeficientes inteiros.
  Reexecutado em 09/12/2026: saída idêntica ao JSON, salvo os tempos. 425 exaustivas e 96 3-SAT aleatórias corretas.
- `GravitonZ_pombos_extensao.json`: medida adicional da oficina. A ADD decide os pombos de 5 e 6 buracos, e os nós
  crescem de 70 a 1.276.532 entre 2 e 6 buracos. Decide, e cresce.
- `JonesTowerZ_verificacao.json`: recibo do operador para `TGLExt.JonesTowerZ` (a esperança condicional iterada
  produz `Z`). No kernel [candidato], `TGLExt.ATorreDeJonesLeOConjunto` liga a torre à `particao` da casa e ao
  conjunto `oNome`.

**Veredito mantido: `NOT_ESTABLISHED_FOR_ARBITRARY_CNF`.** Nem a ADD nem a torre dão uma FinTM2 com cota
polinomial. `AFronteira` segue `[OPEN]`.
