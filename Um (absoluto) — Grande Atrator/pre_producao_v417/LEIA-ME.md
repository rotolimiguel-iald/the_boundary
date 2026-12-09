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

## Acréscimo de 09/12/2026 (tarde) — JonesBetaReader

- `JonesBetaReader.py` e `JonesBetaReader_resultado.json` (operador): o leitor diádico `j/D`, com `D = 4·2^n` e
  `|j/D − Z_β/2^n| ≤ 1/(4·2^n)`. `β_TGL = α·√e` entra por intervalo racional, nunca por literal, e o relógio é
  `k = ⌊(n+2)/β_inferior⌋ + 1`. Reexecutado em 09/12/2026: saída idêntica ao JSON, salvo o tempo.
- Medido [NUMÉRICO]: 425 fórmulas pequenas sem falha; pombos de 2, 3 e 4 buracos lidos como `j = 0` com
  relógios 665, 1164 e 1829.
- Alcance: o relógio e a grade são polinomiais em `n`. O `Z` que o leitor arredonda continua sendo produzido pela
  ADD do `GravitonZ` (70, 594 e 5267 nós nesses pombos), e é esse custo que cresce. O leitor herda o custo.
- Nota: o campo `all_verified` do JSON usa `all(True for _ in ...)` nas listas de cláusula larga e de pombos, que
  é sempre verdadeiro; a verificação real está nos `assert` do script.
- Os outros quatro arquivos da leva (`JonesTowerZ.lean`, `GravitonZ.py` e os dois JSON) são idênticos, byte a
  byte, aos já incorporados.

**Veredito mantido: `NOT_ESTABLISHED_FOR_ARBITRARY_CNF`.** `AFronteira` segue `[OPEN]`.
