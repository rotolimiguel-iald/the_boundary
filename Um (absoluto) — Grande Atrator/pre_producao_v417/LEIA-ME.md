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
