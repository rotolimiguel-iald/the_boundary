<!-- LEITURA · gerado por tools/custodia_g1/leitura_ia.py; não editar · selo v421 -->
# The statements of the kernel · os enunciados do kernel — part 220 of 224 · parte 220 de 224

Every declaration of every module: its docstring and its STATEMENT, with the proof elided (`:= …`). The kernel proves; here you read what it proves. Textual reading of the .lean sources (the audited list is the proof manifest). · Cada declaração com a docstring e o enunciado; a prova elidida.

- previous · anterior: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_219.md · next · seguinte: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_221.md · the guide · o guia: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/LEIA_PRIMEIRO.md

---

### `TGLExt.PomboBinarioNaFita` · v421 · 647 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/PomboBinarioNaFita.lean)

> # O princípio da casa dos pombos binário diretamente na fórmula crua
>
> Para cada `k`, esta construção escreve uma fórmula crua com `2^k + 1` pombos e
> `2^k` casas binárias.  Cada par de pombos e cada casa geram uma cláusula que
> proíbe os dois pombos de receberem exatamente os bits daquela casa.  A fórmula
> é, portanto, insatisfazível, e o bit clássico `decideSAT` vale `false`.
>
> ## O que se prova
>
> 1. `pomboCruo k` é insatisfazível e `decideSAT (pomboCruo k) = false` (`decideSAT_pomboCruo`).
> 2. Reconhecedores da forma canônica (busca, direto, com combustível, com orçamento global, por
>    estado numérico e uniforme): quando aceitam, a entrada é literalmente `pomboCruo k`, logo
>    `decideSAT f = false` (`decideSAT_de_pombo_reconhecido`, `decideSAT_de_pombo_direto`,
>    `decideSAT_de_pombo_com_fuel`, `decideSAT_de_pombo_global`, `decideSAT_de_pombo_numerico`,
>    `decideSAT_de_pombo_uniforme`).  São funções com orçamento de chamadas ou células, não
>    máquinas; o orçamento uniforme é polinomial por definição e mede chamadas e células;
>    a contagem em passos de uma máquina de fita não está aqui [OPEN].
> 3. Máquinas TM2 em tempo polinomial (`Turing.TM2ComputableInPolyTime`): o comparador de
>    cláusulas (`comparadorClausulas_computaEmTempoPolinomial`), a potência limitada
>    (`potenciaLimitada_computaEmTempoPolinomial`, relógio `32(X+1)²`), a casa numérica limitada
>    (`casaNumericaLimitada_computaEmTempoPolinomial`, relógio `128(X+1)³` no tamanho do quadro
>    unário, que contém o orçamento `B`: polinomial em `B`, não em `k`), adaptadores e o
>    decodificador total de `codificaSoFormula` (`decodificaSoFormulaTotal_computaEmTempoPolinomial`,
>    relógio `4X + 5`): devolve a fórmula se e só se a palavra é a sua codificação
>    (`decodificaSoFormulaTotal_canonico`, `decodificaSoFormulaTotal_eq_some`).  As máquinas
>    compostas saem de `comp_scratch`, e o polinômio delas é só de existência.
> 4. A iteração serializada (`passoPomboSerial`, com `2^k ≤ global`) é uma função com o estado
>    codificado; um aceite certifica a fórmula canônica (`passoPomboSerialInicial_sound`).
> 5. O programa TM2 do lado `p` da cláusula (`montaLadoPomboProgram`) roda inteiro (`montaLadoPombo_run`):
>    da configuração inicial com `codificaEntradaClausulaPombo e` até a configuração de parada `haltCfg`
>    (todas as pilhas, exceto a saída, vazias), em exatamente `montaLadoPomboSteps e` passos, com saída
>    `(codificaLadoClausulaPombo e.k e.p e.casa).reverse`.  As fases são carga, produto
>    (`montaLado_produto_eval`; `produtoMontaLadoSteps p k = p·(6k + 4) + (2k + 2)`, `produtoMontaLadoSteps_eq`),
>    emissão e limpeza, e `montaLadoPomboSteps e ≤ 64·(|codificaEntradaClausulaPombo e| + 1)³`
>    (`montaLadoPomboSteps_le`).  Daí `Turing.TM2ComputableInPolyTime` com a saída reversa
>    (`montaLadoPomboReverso_computaEmTempoPolinomial`, relógio `64(X+1)³`) e na ordem direta, por composição
>    com a reversão (`montaLadoClausulaPombo_computaEmTempoPolinomial`; a máquina composta é obtida por
>    `Classica …

**def** `TGLExt.PomboBinarioNaFita.casas`

> Todas as `2^k` casas binárias de comprimento `k`, como uma lista computável.

```lean
def casas : ℕ → List (List Bool)
  | 0 => [[]]
  | k + 1 =>
      (casas k).map (fun h => false :: h) ++
        (casas k).map (fun h => true :: h)
```

**theorem** `TGLExt.PomboBinarioNaFita.casas_completas` (proof elided · prova elidida)

> Toda lista de `k` bits ocorre entre as casas geradas.

```lean
theorem casas_completas : ∀ {k : ℕ} (h : List Bool), h.length = k → h ∈ casas k := …
```

**def** `TGLExt.PomboBinarioNaFita.clausulaCrua`

> A cláusula que impede os pombos `p` e `q` de ocuparem simultaneamente a casa `h`.

```lean
def clausulaCrua (k p q : ℕ) (h : List Bool) : List (ℕ × Bool) :=
  ((List.range k).map fun b => (p * k + b, !(h[b]?.getD false))) ++
    ((List.range k).map fun b => (q * k + b, !(h[b]?.getD false)))
```

**def** `TGLExt.PomboBinarioNaFita.pomboCruo`

> A fórmula crua do princípio da casa dos pombos, sem `Finset` nem conversões para listas.

```lean
def pomboCruo (k : ℕ) : FormulaCrua :=
  (List.range (2 ^ k + 1)).flatMap fun q =>
    (List.range q).flatMap fun p =>
      (casas k).map fun h => clausulaCrua k p q h
```

**theorem** `TGLExt.PomboBinarioNaFita.clausulaCrua_mem` (proof elided · prova elidida)

> Toda par ordenado `p < q < 2^k + 1` e toda casa fornecem uma cláusula da fórmula.

```lean
theorem clausulaCrua_mem {k p q : ℕ} {h : List Bool}
    (hpq : p < q) (hq : q < 2 ^ k + 1) (hh : h.length = k) :
    clausulaCrua k p q h ∈ pomboCruo k := …
```

**theorem** `TGLExt.PomboBinarioNaFita.clausulaCrua_nao_satisfeita` (proof elided · prova elidida)

> Se os blocos de bits de `p` e `q` coincidem pontualmente com `h`, nenhuma
> atribuição `x` satisfaz a cláusula correspondente.

```lean
theorem clausulaCrua_nao_satisfeita {k p q : ℕ} {h : List Bool} (x : ℕ → Bool)
    (hp : ∀ b : Fin k, x (p * k + b.val) = h[b.val]?.getD false)
    (hq : ∀ b : Fin k, x (q * k + b.val) = h[b.val]?.getD false) :
    ¬ ∃ l ∈ clausulaCrua k p q h, x l.1 = l.2 := …
```

**theorem** `TGLExt.PomboBinarioNaFita.o_pombo_cruo_nao_tem_nome` (proof elided · prova elidida)

> A fórmula crua da casa dos pombos não tem atribuição satisfazível.

```lean
theorem o_pombo_cruo_nao_tem_nome (k : ℕ) : ¬ SATcru (pomboCruo k) := …
```

**theorem** `TGLExt.PomboBinarioNaFita.decideSAT_pomboCruo` (proof elided · prova elidida)

> O bit SAT clássico da fórmula crua da casa dos pombos é `false`.

```lean
theorem decideSAT_pomboCruo (k : ℕ) : decideSAT (pomboCruo k) = false := …
```

**theorem** `TGLExt.PomboBinarioNaFita.satPomboCruoReconhecido` (proof elided · prova elidida)

> Forma nominal do mesmo veredito do bit; isto não afirma a existência de um reconhecedor TM2.

```lean
theorem satPomboCruoReconhecido (k : ℕ) : decideSAT (pomboCruo k) = false := …
```

**def** `TGLExt.PomboBinarioNaFita.reconhecePomboCruo`

> Reconhecedor canônico: procura um k, limitado pela fita, cuja fórmula gerada seja exatamente a entrada.
> Esta definição não vem acompanhada de cota polinomial para a busca e a regeneração.

```lean
def reconhecePomboCruo (f : FormulaCrua) : Option ℕ :=
  (List.range ((codificaSoFormula f).length + 1)).find? fun k => decide (pomboCruo k = f)
```

**theorem** `TGLExt.PomboBinarioNaFita.reconhecePomboCruo_eq` (proof elided · prova elidida)

> Todo k reconhecido certifica igualdade literal com a fórmula de entrada.

```lean
theorem reconhecePomboCruo_eq {f : FormulaCrua} {k : ℕ}
    (h : reconhecePomboCruo f = some k) : pomboCruo k = f := …
```

**theorem** `TGLExt.PomboBinarioNaFita.decideSAT_de_pombo_reconhecido` (proof elided · prova elidida)

> O atalho de cardinalidade é correto para toda entrada reconhecida.

```lean
theorem decideSAT_de_pombo_reconhecido {f : FormulaCrua} {k : ℕ}
    (h : reconhecePomboCruo f = some k) : decideSAT f = false := …
```

**def** `TGLExt.PomboBinarioNaFita.decideComColapsoPombo`

> Operação `noncomputable`: devolve `false` num BPHP canônico reconhecido e, nas demais entradas,
> o bit clássico `decideSAT`, sem máquina e sem cota.

```lean
noncomputable def decideComColapsoPombo (f : FormulaCrua) : Bool :=
  match reconhecePomboCruo f with
  | some _ => false
  | none => decideSAT f
```

**theorem** `TGLExt.PomboBinarioNaFita.decideComColapsoPombo_eq` (proof elided · prova elidida)

> O colapso não altera a resposta SAT de nenhuma fórmula.

```lean
theorem decideComColapsoPombo_eq (f : FormulaCrua) :
    decideComColapsoPombo f = decideSAT f := …
```

**theorem** `TGLExt.PomboBinarioNaFita.decideComColapsoPombo_correto` (proof elided · prova elidida)

> Correção semântica da operação, sem hipótese sobre a entrada; como é a igualdade com
> `decideSAT`, não é um decisor.

```lean
theorem decideComColapsoPombo_correto (f : FormulaCrua) :
    decideComColapsoPombo f = true ↔ SATcru f := …
```

**theorem** `TGLExt.PomboBinarioNaFita.comprimento_mem_flatten` (proof elided · prova elidida)

> Uma cláusula da fórmula não tem mais literais que a concatenação de todas.

```lean
theorem comprimento_mem_flatten {C : List (ℕ × Bool)} {f : FormulaCrua} (h : C ∈ f) :
    C.length ≤ f.flatten.length := …
```

**theorem** `TGLExt.PomboBinarioNaFita.k_le_fita_pomboCruo` (proof elided · prova elidida)

> A própria fita do BPHP tem tamanho pelo menos k, pela cláusula do par 0,1.

```lean
theorem k_le_fita_pomboCruo (k : ℕ) :
    k ≤ (codificaSoFormula (pomboCruo k)).length := …
```

**theorem** `TGLExt.PomboBinarioNaFita.reconhecePomboCruo_canonico` (proof elided · prova elidida)

> Completude canônica: a busca sempre encontra a entrada quando ela é pomboCruo k.

```lean
theorem reconhecePomboCruo_canonico (k : ℕ) :
    ∃ j, reconhecePomboCruo (pomboCruo k) = some j := …
```

**theorem** `TGLExt.PomboBinarioNaFita.clausulaCrua_length` (proof elided · prova elidida)

> Toda cláusula crua gerada tem exatamente 2k literais.

```lean
theorem clausulaCrua_length (k p q : ℕ) (h : List Bool) :
    (clausulaCrua k p q h).length = 2 * k := …
```

**theorem** `TGLExt.PomboBinarioNaFita.clausulaCrua_mem_length` (proof elided · prova elidida)

> Todo membro do BPHP cru tem comprimento 2k.

```lean
theorem clausulaCrua_mem_length {k : ℕ} {C : List (ℕ × Bool)}
    (hC : C ∈ pomboCruo k) : C.length = 2 * k := …
```

**theorem** `TGLExt.PomboBinarioNaFita.pomboCruo_tem_clausula` (proof elided · prova elidida)

> O BPHP cru sempre contém a cláusula do par 0,1.

```lean
theorem pomboCruo_tem_clausula (k : ℕ) :
    clausulaCrua k 0 1 (List.replicate k false) ∈ pomboCruo k := …
```

**def** `TGLExt.PomboBinarioNaFita.candidatoK`

> O valor proposto para k é lido diretamente da primeira cláusula, sem busca.

```lean
def candidatoK (f : FormulaCrua) : ℕ :=
  match f with
  | [] => 0
  | C :: _ => C.length / 2
```

**theorem** `TGLExt.PomboBinarioNaFita.candidatoK_pomboCruo` (proof elided · prova elidida)

> Na forma canônica, a primeira cláusula recupera exatamente k.

```lean
theorem candidatoK_pomboCruo (k : ℕ) : candidatoK (pomboCruo k) = k := …
```

**def** `TGLExt.PomboBinarioNaFita.reconhecePomboDireto`

> Reconhecedor direto: regenera somente o valor proposto lido na primeira cláusula.

```lean
def reconhecePomboDireto (f : FormulaCrua) : Bool :=
  decide (pomboCruo (candidatoK f) = f)
```

**theorem** `TGLExt.PomboBinarioNaFita.reconhecePomboDireto_eq` (proof elided · prova elidida)

> Correção do reconhecedor direto.

```lean
theorem reconhecePomboDireto_eq {f : FormulaCrua}
    (h : reconhecePomboDireto f = true) : pomboCruo (candidatoK f) = f := …
```

**theorem** `TGLExt.PomboBinarioNaFita.reconhecePomboDireto_canonico` (proof elided · prova elidida)

> Completude do reconhecedor direto na forma canônica.

```lean
theorem reconhecePomboDireto_canonico (k : ℕ) :
    reconhecePomboDireto (pomboCruo k) = true := …
```

**theorem** `TGLExt.PomboBinarioNaFita.decideSAT_de_pombo_direto` (proof elided · prova elidida)

> A entrada reconhecida diretamente tem bit SAT falso.

```lean
theorem decideSAT_de_pombo_direto {f : FormulaCrua}
    (h : reconhecePomboDireto f = true) : decideSAT f = false := …
```

**inductive** `TGLExt.PomboBinarioNaFita.ResultadoComparacaoPombo`

> Resultado interno de uma travessia: ou sobra uma entrada ainda não consumida,
> ou uma célula divergiu.  O esgotamento de combustível fica fora deste tipo, como
> `none`, para nunca ser confundido com reconhecimento.

```lean
inductive ResultadoComparacaoPombo where
  | avancou (restante : FormulaCrua)
  | divergencia
```

**def** `TGLExt.PomboBinarioNaFita.comparaCasasPombo`

> Percorre as casas de um par `(p,q)`, construindo apenas a cláusula da célula
> atual.  Uma casa esperada sem cláusula correspondente na entrada diverge.

```lean
def comparaCasasPombo : ℕ → ℕ → ℕ → ℕ → List (List Bool) → FormulaCrua →
    Option ResultadoComparacaoPombo
  | _, _, _, _, [], f => some (.avancou f)
  | _, _, _, _, _ :: _, [] => some .divergencia
  | 0, _, _, _, _ :: _, _ :: _ => none
  | fuel + 1, k, p, q, h :: hs, C :: f =>
      if C = clausulaCrua k p q h then
        comparaCasasPombo fuel k p q hs f
      else
        some .divergencia
```

**def** `TGLExt.PomboBinarioNaFita.comparaPsPombo`

> Percorre os pombos `p` de um `q` fixo, sem montar antecipadamente as
> cláusulas dos blocos de casas.

```lean
def comparaPsPombo : ℕ → ℕ → ℕ → List ℕ → FormulaCrua →
    Option ResultadoComparacaoPombo
  | _, _, _, [], f => some (.avancou f)
  | fuel, k, q, p :: ps, f =>
      match comparaCasasPombo fuel k p q (casas k) f with
      | none => none
      | some .divergencia => some .divergencia
      | some (.avancou restante) => comparaPsPombo fuel k q ps restante
```

**def** `TGLExt.PomboBinarioNaFita.comparaQsPombo`

> Percorre os pombos `q`, mantendo os três níveis da estrutura original.

```lean
def comparaQsPombo : ℕ → ℕ → List ℕ → FormulaCrua →
    Option ResultadoComparacaoPombo
  | _, _, [], f => some (.avancou f)
  | fuel, k, q :: qs, f =>
      match comparaPsPombo fuel k q (List.range q) f with
      | none => none
      | some .divergencia => some .divergencia
      | some (.avancou restante) => comparaQsPombo fuel k qs restante
```

**def** `TGLExt.PomboBinarioNaFita.comparaPomboStreaming`

> Compara incrementalmente uma entrada com o BPHP de parâmetro `k`.
> `some true` significa igualdade e consumo integral; `some false` significa
> divergência ou sobra de entrada; `none` significa combustível esgotado.

```lean
def comparaPomboStreaming (fuel k : ℕ) (f : FormulaCrua) : Option Bool :=
  match comparaQsPombo fuel k (List.range (2 ^ k + 1)) f with
  | none => none
  | some .divergencia => some false
  | some (.avancou restante) => some (decide (restante = []))
```

**theorem** `TGLExt.PomboBinarioNaFita.comparaCasasPombo_sound` (proof elided · prova elidida)

> Correção local da travessia de casas: o prefixo consumido é exatamente o
> bloco especificado pelas casas percorridas.

```lean
theorem comparaCasasPombo_sound {fuel k p q : ℕ} {hs : List (List Bool)}
    {f restante : FormulaCrua}
    (h : comparaCasasPombo fuel k p q hs f = some (.avancou restante)) :
    f = (hs.map fun h => clausulaCrua k p q h) ++ restante := …
```

**theorem** `TGLExt.PomboBinarioNaFita.comparaPsPombo_sound` (proof elided · prova elidida)

> Correção da travessia dos pombos `p`, conectando-a a `List.flatMap` apenas
> na especificação.

```lean
theorem comparaPsPombo_sound {fuel k q : ℕ} {ps : List ℕ} {f restante : FormulaCrua}
    (h : comparaPsPombo fuel k q ps f = some (.avancou restante)) :
    f = (ps.flatMap fun p => (casas k).map fun h => clausulaCrua k p q h) ++ restante := …
```

**theorem** `TGLExt.PomboBinarioNaFita.comparaQsPombo_sound` (proof elided · prova elidida)

> Correção da travessia externa, cuja especificação é a estrutura aninhada de
> `pomboCruo`.

```lean
theorem comparaQsPombo_sound {fuel k : ℕ} {qs : List ℕ} {f restante : FormulaCrua}
    (h : comparaQsPombo fuel k qs f = some (.avancou restante)) :
    f = (qs.flatMap fun q => (List.range q).flatMap fun p =>
      (casas k).map fun h => clausulaCrua k p q h) ++ restante := …
```

**theorem** `TGLExt.PomboBinarioNaFita.comparaPomboStreaming_correcao` (proof elided · prova elidida)

> Correção do comparador incremental: reconhecer com `some true` prova
> igualdade literal com a fórmula canônica.

```lean
theorem comparaPomboStreaming_correcao {fuel k : ℕ} {f : FormulaCrua}
    (h : comparaPomboStreaming fuel k f = some true) : pomboCruo k = f := …
```

**theorem** `TGLExt.PomboBinarioNaFita.comparaCasasPombo_completude` (proof elided · prova elidida)

> Completude de um bloco de casas quando o combustível comporta todas as suas
> comparações.

```lean
theorem comparaCasasPombo_completude (fuel k p q : ℕ) (hs : List (List Bool))
    (f : FormulaCrua) (hfuel : hs.length ≤ fuel) :
    comparaCasasPombo fuel k p q hs ((hs.map fun h => clausulaCrua k p q h) ++ f) =
      some (.avancou f) := …
```

**theorem** `TGLExt.PomboBinarioNaFita.comparaPsPombo_completude` (proof elided · prova elidida)

> Completude da travessia de `p`, usando o mesmo limite em cada bloco de casas.

```lean
theorem comparaPsPombo_completude {fuel k q : ℕ}
    (hfuel : (casas k).length ≤ fuel) (ps : List ℕ) (f : FormulaCrua) :
    comparaPsPombo fuel k q ps
      ((ps.flatMap fun p => (casas k).map fun h => clausulaCrua k p q h) ++ f) =
        some (.avancou f) := …
```

**theorem** `TGLExt.PomboBinarioNaFita.comparaQsPombo_completude` (proof elided · prova elidida)

> Completude da travessia externa para qualquer lista de controle `qs`.

```lean
theorem comparaQsPombo_completude {fuel k : ℕ}
    (hfuel : (casas k).length ≤ fuel) (qs : List ℕ) (f : FormulaCrua) :
    comparaQsPombo fuel k qs
      ((qs.flatMap fun q => (List.range q).flatMap fun p =>
        (casas k).map fun h => clausulaCrua k p q h) ++ f) = some (.avancou f) := …
```

**theorem** `TGLExt.PomboBinarioNaFita.casas_length` (proof elided · prova elidida)

> O número de casas é exatamente `2^k`.

```lean
theorem casas_length (k : ℕ) : (casas k).length = 2 ^ k := …
```

**def** `TGLExt.PomboBinarioNaFita.casaNumerica`

> Casa de índice i, produzida diretamente pela divisão binária, sem listar as demais.

```lean
def casaNumerica : ℕ → ℕ → List Bool
  | 0, _ => []
  | k + 1, i =>
      if i < 2 ^ k then false :: casaNumerica k i
      else true :: casaNumerica k (i - 2 ^ k)
```

**theorem** `TGLExt.PomboBinarioNaFita.casaNumerica_length` (proof elided · prova elidida)

> A casa por índice tem exatamente k bits, mesmo para índice fora da faixa canônica.

```lean
theorem casaNumerica_length (k i : ℕ) : (casaNumerica k i).length = k := …
```

**theorem** `TGLExt.PomboBinarioNaFita.range_dobro` (proof elided · prova elidida)

> A faixa de 2^(k+1) índices é a justaposição das duas metades de tamanho 2^k.

```lean
theorem range_dobro (k : ℕ) :
    List.range (2 ^ (k + 1)) =
      List.range (2 ^ k) ++ (List.range (2 ^ k)).map (fun i => i + 2 ^ k) := …
```

**theorem** `TGLExt.PomboBinarioNaFita.casas_eq_map_casaNumerica` (proof elided · prova elidida)

> A enumeração por índice é exatamente a ordem recursiva original das casas.

```lean
theorem casas_eq_map_casaNumerica (k : ℕ) :
    casas k = (List.range (2 ^ k)).map (casaNumerica k) := …
```

**def** `TGLExt.PomboBinarioNaFita.fuelPomboStreaming`

> Combustível canônico explícito: uma comparação por casa em cada bloco.

```lean
def fuelPomboStreaming (k : ℕ) : ℕ := 2 ^ k
```

**theorem** `TGLExt.PomboBinarioNaFita.comparaPomboStreaming_canonico` (proof elided · prova elidida)

> Completude canônica do comparador incremental, sem usar a fórmula gerada como
> parte do algoritmo de comparação.

```lean
theorem comparaPomboStreaming_canonico (k : ℕ) :
    comparaPomboStreaming (fuelPomboStreaming k) k (pomboCruo k) = some true := …
```

**def** `TGLExt.PomboBinarioNaFita.reconhecePomboComFuel`

> Reconhecedor com combustível: o valor proposto `k` continua sendo lido da primeira
> cláusula, mas a igualdade é verificada pela travessia incremental.

```lean
def reconhecePomboComFuel (fuel : ℕ) (f : FormulaCrua) : Option Bool :=
  comparaPomboStreaming fuel (candidatoK f) f
```

**theorem** `TGLExt.PomboBinarioNaFita.reconhecePomboComFuel_eq` (proof elided · prova elidida)

> Correção do reconhecedor com combustível.

```lean
theorem reconhecePomboComFuel_eq {fuel : ℕ} {f : FormulaCrua}
    (h : reconhecePomboComFuel fuel f = some true) : pomboCruo (candidatoK f) = f := …
```

**theorem** `TGLExt.PomboBinarioNaFita.reconhecePomboComFuel_canonico` (proof elided · prova elidida)

> Completude canônica do reconhecedor com combustível explícito.

```lean
theorem reconhecePomboComFuel_canonico (k : ℕ) :
    reconhecePomboComFuel (fuelPomboStreaming k) (pomboCruo k) = some true := …
```

**theorem** `TGLExt.PomboBinarioNaFita.decideSAT_de_pombo_com_fuel` (proof elided · prova elidida)

> Uma entrada reconhecida com `some true` tem bit SAT falso.

```lean
theorem decideSAT_de_pombo_com_fuel {fuel : ℕ} {f : FormulaCrua}
    (h : reconhecePomboComFuel fuel f = some true) : decideSAT f = false := …
```

**theorem** `TGLExt.PomboBinarioNaFita.blocoPs_length` (proof elided · prova elidida)

> O bloco associado a um `q` tem `q` pombos anteriores e `2^k` cláusulas por
> pombo.

```lean
theorem blocoPs_length (k q : ℕ) :
    ((List.range q).flatMap fun p =>
      (casas k).map fun h => clausulaCrua k p q h).length = q * 2 ^ k := …
```

**theorem** `TGLExt.PomboBinarioNaFita.pomboCruo_length` (proof elided · prova elidida)

> O número exato de cláusulas do BPHP cru: a soma dos `q` multiplicada pelo
> número de casas.

```lean
theorem pomboCruo_length (k : ℕ) :
    (pomboCruo k).length = (List.range (2 ^ k + 1)).sum * 2 ^ k := …
```

**theorem** `TGLExt.PomboBinarioNaFita.dois_sum_range_add` (proof elided · prova elidida)

> Identidade triangular usada para controlar a soma dos índices `q`.

```lean
theorem dois_sum_range_add (m : ℕ) : 2 * (List.range m).sum + m = m ^ 2 := …
```

**theorem** `TGLExt.PomboBinarioNaFita.flatten_length_uniforme` (proof elided · prova elidida)

> Se todas as cláusulas têm o mesmo comprimento, achatar multiplica esse
> comprimento pelo número de cláusulas.

```lean
theorem flatten_length_uniforme (f : FormulaCrua) (n : ℕ)
    (h : ∀ C ∈ f, C.length = n) : f.flatten.length = f.length * n := …
```

**theorem** `TGLExt.PomboBinarioNaFita.pomboCruo_flatten_length` (proof elided · prova elidida)

> O número exato de literais do BPHP cru.

```lean
theorem pomboCruo_flatten_length (k : ℕ) :
    (pomboCruo k).flatten.length = (pomboCruo k).length * (2 * k) := …
```

**theorem** `TGLExt.PomboBinarioNaFita.pomboCruo_length_le_fita` (proof elided · prova elidida)

> O número de cláusulas já está limitado pelo tamanho da fita codificada.

```lean
theorem pomboCruo_length_le_fita (k : ℕ) :
    (pomboCruo k).length ≤ (codificaSoFormula (pomboCruo k)).length := …
```

**theorem** `TGLExt.PomboBinarioNaFita.pomboCruo_flatten_le_fita` (proof elided · prova elidida)

> O número total de literais também está limitado pela fita codificada.

```lean
theorem pomboCruo_flatten_le_fita (k : ℕ) :
    (pomboCruo k).flatten.length ≤ (codificaSoFormula (pomboCruo k)).length := …
```

**theorem** `TGLExt.PomboBinarioNaFita.casas_length_le_fita` (proof elided · prova elidida)

> O número de casas é limitado pela fita: a soma triangular em
> `pomboCruo_length` contém pelo menos uma unidade.

```lean
theorem casas_length_le_fita (k : ℕ) :
    2 ^ k ≤ (codificaSoFormula (pomboCruo k)).length := …
```

**theorem** `TGLExt.PomboBinarioNaFita.fuelPomboStreaming_le_fita` (proof elided · prova elidida)

> O combustível canônico `2^k` é limitado pela fita da entrada.

```lean
theorem fuelPomboStreaming_le_fita (k : ℕ) :
    fuelPomboStreaming k ≤ (codificaSoFormula (pomboCruo k)).length := …
```

**def** `TGLExt.PomboBinarioNaFita.trabalhoPomboStreaming`

> Envelope aritmético parcial: literais que podem ser comparados e uma parcela
> para o laço exterior.  Isoladamente, não inclui as chamadas de células e de `p`
> nem é um contador da recursão; a extensão global abaixo cobra essas parcelas.

```lean
def trabalhoPomboStreaming (k : ℕ) : ℕ :=
  (pomboCruo k).length * (2 * k) + (2 ^ k + 1)
```

**theorem** `TGLExt.PomboBinarioNaFita.trabalhoPomboStreaming_le_fita_quadrado` (proof elided · prova elidida)

> O envelope de trabalho canônico é no máximo quadrático no tamanho da fita.

```lean
theorem trabalhoPomboStreaming_le_fita_quadrado (k : ℕ) :
    trabalhoPomboStreaming k ≤
      (codificaSoFormula (pomboCruo k)).length ^ 2 +
        2 * (codificaSoFormula (pomboCruo k)).length + 1 := …
```

**def** `TGLExt.PomboBinarioNaFita.custoCelulaPomboGlobal`

> Custo de uma chamada não vazia de casa e de sua cláusula.

```lean
def custoCelulaPomboGlobal (k : ℕ) : ℕ := 1 + 2 * k
```

**def** `TGLExt.PomboBinarioNaFita.custoCasasPomboGlobal`

> Custo exato de um bloco de casas aceito.

```lean
def custoCasasPomboGlobal (k : ℕ) : ℕ :=
  (casas k).length * custoCelulaPomboGlobal k
```

**def** `TGLExt.PomboBinarioNaFita.custoPsPomboGlobal`

> Custo exato das chamadas de `p` e de seus blocos de casas para um `q`.

```lean
def custoPsPomboGlobal (k q : ℕ) : ℕ :=
  q * (1 + custoCasasPomboGlobal k)
```

**def** `TGLExt.PomboBinarioNaFita.orcamentoPomboStreaming`

> Orçamento global exato suficiente para aceitar a forma canônica.

```lean
def orcamentoPomboStreaming (k : ℕ) : ℕ :=
  (List.range (2 ^ k + 1)).sum * (1 + custoCasasPomboGlobal k) + (2 ^ k + 1)
```

**def** `TGLExt.PomboBinarioNaFita.comparaCasasPomboGlobal`

> Travessia de casas com orçamento global estritamente decrescente.

```lean
def comparaCasasPomboGlobal (global fuel k p q : ℕ) (hs : List (List Bool))
    (f : FormulaCrua) : Option ResultadoComparacaoPombo :=
  match hs, f with
  | [], f => some (.avancou f)
  | _ :: _, [] => some .divergencia
  | h :: hs, C :: f =>
      if _hg : global < custoCelulaPomboGlobal k then
        none
      else
        match fuel with
        | 0 => none
        | fuel + 1 =>
            if C = clausulaCrua k p q h then
              comparaCasasPomboGlobal (global - custoCelulaPomboGlobal k)
                fuel k p q hs f
            else
              some .divergencia
```

**def** `TGLExt.PomboBinarioNaFita.comparaPsPomboGlobal`

> Travessia de `p`: após aceitar as casas, desconta seu custo exato antes de
> continuar no próximo `p`.

```lean
def comparaPsPomboGlobal (global fuel k q : ℕ) (ps : List ℕ) (f : FormulaCrua) :
    Option ResultadoComparacaoPombo :=
  match ps with
  | [] => some (.avancou f)
  | p :: ps =>
      match global with
      | 0 => none
      | g + 1 =>
          match comparaCasasPomboGlobal g fuel k p q (casas k) f with
          | none => none
          | some .divergencia => some .divergencia
          | some (.avancou restante) =>
              comparaPsPomboGlobal (g - custoCasasPomboGlobal k) fuel k q ps restante
```

**def** `TGLExt.PomboBinarioNaFita.comparaQsPomboGlobal`

> Travessia externa de `q`, também descontando o bloco aceito antes da
> continuação.

```lean
def comparaQsPomboGlobal (global fuel k : ℕ) (qs : List ℕ) (f : FormulaCrua) :
    Option ResultadoComparacaoPombo :=
  match qs with
  | [] => some (.avancou f)
  | q :: qs =>
      match global with
      | 0 => none
      | g + 1 =>
          match comparaPsPomboGlobal g fuel k q (List.range q) f with
          | none => none
          | some .divergencia => some .divergencia
          | some (.avancou restante) =>
              comparaQsPomboGlobal (g - custoPsPomboGlobal k q) fuel k qs restante
```

**def** `TGLExt.PomboBinarioNaFita.comparaPomboStreamingGlobal`

> Comparador com orçamento global e combustível local, sem alterar o comparador
> original.

```lean
def comparaPomboStreamingGlobal (global fuel k : ℕ) (f : FormulaCrua) : Option Bool :=
  match comparaQsPomboGlobal global fuel k (List.range (2 ^ k + 1)) f with
  | none => none
  | some .divergencia => some false
  | some (.avancou restante) => some (decide (restante = []))
```

**theorem** `TGLExt.PomboBinarioNaFita.comparaCasasPomboGlobal_para_local` (proof elided · prova elidida)

> Um aceite global de casas é também um aceite do comparador local.

```lean
theorem comparaCasasPomboGlobal_para_local {global fuel k p q : ℕ}
    {hs : List (List Bool)} {f restante : FormulaCrua}
    (h : comparaCasasPomboGlobal global fuel k p q hs f = some (.avancou restante)) :
    comparaCasasPombo fuel k p q hs f = some (.avancou restante) := …
```

**theorem** `TGLExt.PomboBinarioNaFita.comparaPsPomboGlobal_para_local` (proof elided · prova elidida)

> Um aceite global da travessia de `p` transporta para a versão local.

```lean
theorem comparaPsPomboGlobal_para_local {global fuel k q : ℕ} {ps : List ℕ}
    {f restante : FormulaCrua}
    (h : comparaPsPomboGlobal global fuel k q ps f = some (.avancou restante)) :
    comparaPsPombo fuel k q ps f = some (.avancou restante) := …
```

**theorem** `TGLExt.PomboBinarioNaFita.comparaQsPomboGlobal_para_local` (proof elided · prova elidida)

> Um aceite global da travessia externa transporta para a versão local.

```lean
theorem comparaQsPomboGlobal_para_local {global fuel k : ℕ} {qs : List ℕ}
    {f restante : FormulaCrua}
    (h : comparaQsPomboGlobal global fuel k qs f = some (.avancou restante)) :
    comparaQsPombo fuel k qs f = some (.avancou restante) := …
```

**theorem** `TGLExt.PomboBinarioNaFita.comparaPomboStreamingGlobal_correcao` (proof elided · prova elidida)

> Correção pública do comparador com orçamento global.

```lean
theorem comparaPomboStreamingGlobal_correcao {global fuel k : ℕ} {f : FormulaCrua}
    (h : comparaPomboStreamingGlobal global fuel k f = some true) : pomboCruo k = f := …
```

**theorem** `TGLExt.PomboBinarioNaFita.comparaCasasPomboGlobal_completude` (proof elided · prova elidida)

> Completude de casas com orçamento suficiente para todas as células do bloco.

```lean
theorem comparaCasasPomboGlobal_completude (global fuel k p q : ℕ)
    (hs : List (List Bool)) (f : FormulaCrua) (hfuel : hs.length ≤ fuel)
    (hglobal : hs.length * custoCelulaPomboGlobal k ≤ global) :
    comparaCasasPomboGlobal global fuel k p q hs
      ((hs.map fun h => clausulaCrua k p q h) ++ f) = some (.avancou f) := …
```

**theorem** `TGLExt.PomboBinarioNaFita.comparaPsPomboGlobal_completude` (proof elided · prova elidida)

> Completude de `p` descontando cada bloco de casas antes da continuação.

```lean
theorem comparaPsPomboGlobal_completude (global fuel k q : ℕ)
    (hfuel : (casas k).length ≤ fuel) (ps : List ℕ) (f : FormulaCrua)
    (hglobal : ps.length * (1 + custoCasasPomboGlobal k) ≤ global) :
    comparaPsPomboGlobal global fuel k q ps
      ((ps.flatMap fun p => (casas k).map fun h => clausulaCrua k p q h) ++ f) =
        some (.avancou f) := …
```

**theorem** `TGLExt.PomboBinarioNaFita.comparaQsPomboGlobal_completude` (proof elided · prova elidida)

> Completude externa: além dos blocos `p`, o orçamento inclui uma chamada por
> cada `q`.

```lean
theorem comparaQsPomboGlobal_completude (global fuel k : ℕ)
    (hfuel : (casas k).length ≤ fuel) (qs : List ℕ) (f : FormulaCrua)
    (hglobal : qs.length + (qs.map fun q => custoPsPomboGlobal k q).sum ≤ global) :
    comparaQsPomboGlobal global fuel k qs
      ((qs.flatMap fun q => (List.range q).flatMap fun p =>
        (casas k).map fun h => clausulaCrua k p q h) ++ f) = some (.avancou f) := …
```

**theorem** `TGLExt.PomboBinarioNaFita.comparaPomboStreamingGlobal_canonico` (proof elided · prova elidida)

> Completude canônica com o orçamento global explícito e o fuel local `2^k`.

```lean
theorem comparaPomboStreamingGlobal_canonico (k : ℕ) :
    comparaPomboStreamingGlobal (orcamentoPomboStreaming k) (fuelPomboStreaming k)
      k (pomboCruo k) = some true := …
```

**theorem** `TGLExt.PomboBinarioNaFita.sum_range_le_fita_pomboCruo` (proof elided · prova elidida)

> A soma dos índices `q` também é limitada pela fita canônica.

```lean
theorem sum_range_le_fita_pomboCruo (k : ℕ) :
    (List.range (2 ^ k + 1)).sum ≤ (codificaSoFormula (pomboCruo k)).length := …
```

**theorem** `TGLExt.PomboBinarioNaFita.orcamentoPomboStreaming_eq_trabalho` (proof elided · prova elidida)

> O orçamento global acrescenta ao envelope antigo as chamadas de células e de
> `p`: exatamente `|pomboCruo k| + S`.

```lean
theorem orcamentoPomboStreaming_eq_trabalho (k : ℕ) :
    orcamentoPomboStreaming k = trabalhoPomboStreaming k +
      ((pomboCruo k).length + (List.range (2 ^ k + 1)).sum) := …
```

**theorem** `TGLExt.PomboBinarioNaFita.orcamentoPomboStreaming_le_fita_quadrado` (proof elided · prova elidida)

> O orçamento cobrado pela execução canônica tem cota quadrática explícita na
> fita.  Isto não o identifica com todos os passos elementares de uma máquina.

```lean
theorem orcamentoPomboStreaming_le_fita_quadrado (k : ℕ) :
    orcamentoPomboStreaming k ≤
      (codificaSoFormula (pomboCruo k)).length ^ 2 +
        4 * (codificaSoFormula (pomboCruo k)).length + 1 := …
```

**def** `TGLExt.PomboBinarioNaFita.reconhecePomboGlobal`

> Reconhecedor global usando o valor proposto lido da primeira cláusula.

```lean
def reconhecePomboGlobal (global fuel : ℕ) (f : FormulaCrua) : Option Bool :=
  comparaPomboStreamingGlobal global fuel (candidatoK f) f
```

**theorem** `TGLExt.PomboBinarioNaFita.reconhecePomboGlobal_eq` (proof elided · prova elidida)

> Correção do reconhecedor global.

```lean
theorem reconhecePomboGlobal_eq {global fuel : ℕ} {f : FormulaCrua}
    (h : reconhecePomboGlobal global fuel f = some true) : pomboCruo (candidatoK f) = f := …
```

**theorem** `TGLExt.PomboBinarioNaFita.reconhecePomboGlobal_canonico` (proof elided · prova elidida)

> Completude canônica do reconhecedor global.

```lean
theorem reconhecePomboGlobal_canonico (k : ℕ) :
    reconhecePomboGlobal (orcamentoPomboStreaming k) (fuelPomboStreaming k)
      (pomboCruo k) = some true := …
```

**theorem** `TGLExt.PomboBinarioNaFita.decideSAT_de_pombo_global` (proof elided · prova elidida)

> Uma entrada reconhecida pelo comparador global tem bit SAT falso.

```lean
theorem decideSAT_de_pombo_global {global fuel : ℕ} {f : FormulaCrua}
    (h : reconhecePomboGlobal global fuel f = some true) : decideSAT f = false := …
```

**def** `TGLExt.PomboBinarioNaFita.proximoEstadoPomboNumerico`

> Próximo estado lexicográfico `(q,p,i)`, sem listas de controle.

```lean
def proximoEstadoPomboNumerico (k q p i : ℕ) : ℕ × ℕ × ℕ :=
  if i + 1 < 2 ^ k then
    (q, p, i + 1)
  else if p + 1 < q then
    (q, p + 1, 0)
  else
    (q + 1, 0, 0)
```

**def** `TGLExt.PomboBinarioNaFita.EstadoPomboNumericoValido`

> Invariante dos estados alcançáveis a partir de `(1,0,0)`.

```lean
def EstadoPomboNumericoValido (k q p i : ℕ) : Prop :=
  q ≤ 2 ^ k + 1 ∧ p < q ∧ i < 2 ^ k
```

**def** `TGLExt.PomboBinarioNaFita.comparaPomboNumericoEstado`

> Comparador interno por estado numérico.  Somente a cláusula da célula atual é
> construída; `none` significa orçamento insuficiente.

```lean
def comparaPomboNumericoEstado (global k q p i : ℕ) (f : FormulaCrua) :
    Option ResultadoComparacaoPombo :=
  if 2 ^ k + 1 ≤ q then
    some (.avancou f)
  else
    match f with
    | [] => some .divergencia
    | C :: f =>
        if _hg : global < custoCelulaPomboGlobal k then
          none
        else if C = clausulaCrua k p q (casaNumerica k i) then
          let e := proximoEstadoPomboNumerico k q p i
          comparaPomboNumericoEstado (global - custoCelulaPomboGlobal k)
            k e.1 e.2.1 e.2.2 f
        else
          some .divergencia
```

**def** `TGLExt.PomboBinarioNaFita.comparaPomboNumerico`

> Comparador numérico público; o reconhecimento final exige entrada vazia.

```lean
def comparaPomboNumerico (global k q p i : ℕ) (f : FormulaCrua) : Option Bool :=
  match comparaPomboNumericoEstado global k q p i f with
  | none => none
  | some .divergencia => some false
  | some (.avancou restante) => some (decide (restante = []))
```

**def** `TGLExt.PomboBinarioNaFita.somaIndicesPombo`

> Soma triangular por fórmula aritmética, sem alocar a lista de índices.

```lean
def somaIndicesPombo (k : ℕ) : ℕ := (2 ^ k + 1) * 2 ^ k / 2
```

**def** `TGLExt.PomboBinarioNaFita.orcamentoPomboNumerico`

> Orçamento numérico: uma cobrança `1+2*k` para cada uma das `S*2^k` células.

```lean
def orcamentoPomboNumerico (k : ℕ) : ℕ :=
  somaIndicesPombo k * 2 ^ k * custoCelulaPomboGlobal k
```

**def** `TGLExt.PomboBinarioNaFita.celulasCasasNumericas`

> Especificação das células de uma lista de índices de casas.

```lean
def celulasCasasNumericas (k p q : ℕ) (is : List ℕ) : FormulaCrua :=
  is.map fun j => clausulaCrua k p q (casaNumerica k j)
```

**def** `TGLExt.PomboBinarioNaFita.celulasPsNumericas`

> Especificação de uma lista de pombos `p` para um `q`.

```lean
def celulasPsNumericas (k q : ℕ) (ps : List ℕ) : FormulaCrua :=
  ps.flatMap fun p => celulasCasasNumericas k p q (List.range (2 ^ k))
```

**def** `TGLExt.PomboBinarioNaFita.celulasQsNumericas`

> Especificação de uma lista de pombos `q`.

```lean
def celulasQsNumericas (k : ℕ) (qs : List ℕ) : FormulaCrua :=
  qs.flatMap fun q => celulasPsNumericas k q (List.range q)
```

**def** `TGLExt.PomboBinarioNaFita.celulasPomboEstado`

> Sufixo especificado por um estado numérico: casas restantes, depois os demais
> `p` de `q`, depois todos os `q` subsequentes.

```lean
def celulasPomboEstado (k q p i : ℕ) : FormulaCrua :=
  if 2 ^ k + 1 ≤ q then
    []
  else
    celulasCasasNumericas k p q (List.range' i (2 ^ k - i)) ++
      celulasPsNumericas k q (List.range' (p + 1) (q - (p + 1))) ++
      celulasQsNumericas k (List.range' (q + 1) (2 ^ k + 1 - (q + 1)))
```

**theorem** `TGLExt.PomboBinarioNaFita.somaIndicesPombo_eq_sum` (proof elided · prova elidida)

> A fórmula fechada da soma triangular coincide com a soma de `List.range`.

```lean
theorem somaIndicesPombo_eq_sum (k : ℕ) :
    somaIndicesPombo k = (List.range (2 ^ k + 1)).sum := …
```

**theorem** `TGLExt.PomboBinarioNaFita.celulasQsNumericas_range` (proof elided · prova elidida)

> A especificação numérica de todos os `q` é a fórmula original.

```lean
theorem celulasQsNumericas_range (k : ℕ) :
    celulasQsNumericas k (List.range (2 ^ k + 1)) = pomboCruo k := …
```

**theorem** `TGLExt.PomboBinarioNaFita.estadoPomboNumericoValido_inicial` (proof elided · prova elidida)

> O estado inicial `(1,0,0)` satisfaz a invariante.

```lean
theorem estadoPomboNumericoValido_inicial (k : ℕ) :
    EstadoPomboNumericoValido k 1 0 0 := …
```

**theorem** `TGLExt.PomboBinarioNaFita.proximoEstadoPomboNumerico_valido` (proof elided · prova elidida)

> O próximo estado preserva a invariante quando ainda há uma célula em `q`.

```lean
theorem proximoEstadoPomboNumerico_valido {k q p i : ℕ}
    (h : EstadoPomboNumericoValido k q p i) (hq : q < 2 ^ k + 1) :
    EstadoPomboNumericoValido k (proximoEstadoPomboNumerico k q p i).1
      (proximoEstadoPomboNumerico k q p i).2.1
      (proximoEstadoPomboNumerico k q p i).2.2 := …
```

**theorem** `TGLExt.PomboBinarioNaFita.celulasPomboEstado_inicial` (proof elided · prova elidida)

> O sufixo do estado inicial é toda a fórmula canônica.

```lean
theorem celulasPomboEstado_inicial (k : ℕ) :
    celulasPomboEstado k 1 0 0 = pomboCruo k := …
```

**theorem** `TGLExt.PomboBinarioNaFita.celulasPomboEstado_transicao` (proof elided · prova elidida)

> Um passo numérico consome exatamente a cabeça do sufixo especificado.

```lean
theorem celulasPomboEstado_transicao {k q p i : ℕ}
    (hq : q < 2 ^ k + 1) (hp : p < q) (hi : i < 2 ^ k) :
    celulasPomboEstado k q p i = clausulaCrua k p q (casaNumerica k i) ::
      celulasPomboEstado k (proximoEstadoPomboNumerico k q p i).1
        (proximoEstadoPomboNumerico k q p i).2.1
        (proximoEstadoPomboNumerico k q p i).2.2 := …
```

**theorem** `TGLExt.PomboBinarioNaFita.comparaPomboNumericoEstado_sound` (proof elided · prova elidida)

> Correção de um estado válido: o aceite consome exatamente o sufixo que o
> estado numérico especifica.

```lean
theorem comparaPomboNumericoEstado_sound {global k q p i : ℕ} {f restante : FormulaCrua}
    (hvalid : EstadoPomboNumericoValido k q p i)
    (h : comparaPomboNumericoEstado global k q p i f = some (.avancou restante)) :
    f = celulasPomboEstado k q p i ++ restante := …
```

**theorem** `TGLExt.PomboBinarioNaFita.comparaPomboNumerico_correcao` (proof elided · prova elidida)

> Correção pública: um aceite a partir de `(1,0,0)` prova igualdade literal com
> `pomboCruo k`.

```lean
theorem comparaPomboNumerico_correcao {global k : ℕ} {f : FormulaCrua}
    (h : comparaPomboNumerico global k 1 0 0 f = some true) : pomboCruo k = f := …
```

**theorem** `TGLExt.PomboBinarioNaFita.comparaPomboNumericoEstado_completude` (proof elided · prova elidida)

> Completude de um estado válido com uma unidade de orçamento por chamada e
> `2*k` por cláusula restante.

```lean
theorem comparaPomboNumericoEstado_completude (global k q p i : ℕ)
    (hvalid : EstadoPomboNumericoValido k q p i) (f : FormulaCrua)
    (hglobal : (celulasPomboEstado k q p i).length * custoCelulaPomboGlobal k ≤ global) :
    comparaPomboNumericoEstado global k q p i (celulasPomboEstado k q p i ++ f) =
      some (.avancou f) := …
```

**theorem** `TGLExt.PomboBinarioNaFita.comparaPomboNumerico_canonico` (proof elided · prova elidida)

> Completude canônica do comparador puramente numérico.

```lean
theorem comparaPomboNumerico_canonico (k : ℕ) :
    comparaPomboNumerico (orcamentoPomboNumerico k) k 1 0 0 (pomboCruo k) =
      some true := …
```

**theorem** `TGLExt.PomboBinarioNaFita.orcamentoPomboNumerico_le_fita_quadrado` (proof elided · prova elidida)

> O orçamento numérico canônico tem cota quadrática explícita na fita, sem
> identificá-lo com tempo de TM2.

```lean
theorem orcamentoPomboNumerico_le_fita_quadrado (k : ℕ) :
    orcamentoPomboNumerico k ≤
      (codificaSoFormula (pomboCruo k)).length ^ 2 +
        2 * (codificaSoFormula (pomboCruo k)).length + 1 := …
```

**def** `TGLExt.PomboBinarioNaFita.reconhecePomboNumerico`

> Reconhecedor numérico: valor proposto da primeira cláusula e estado `(1,0,0)`.

```lean
def reconhecePomboNumerico (global : ℕ) (f : FormulaCrua) : Option Bool :=
  comparaPomboNumerico global (candidatoK f) 1 0 0 f
```

**theorem** `TGLExt.PomboBinarioNaFita.reconhecePomboNumerico_eq` (proof elided · prova elidida)

> Correção do reconhecedor numérico.

```lean
theorem reconhecePomboNumerico_eq {global : ℕ} {f : FormulaCrua}
    (h : reconhecePomboNumerico global f = some true) : pomboCruo (candidatoK f) = f := …
```

**theorem** `TGLExt.PomboBinarioNaFita.reconhecePomboNumerico_canonico` (proof elided · prova elidida)

> Completude canônica do reconhecedor numérico.

```lean
theorem reconhecePomboNumerico_canonico (k : ℕ) :
    reconhecePomboNumerico (orcamentoPomboNumerico k) (pomboCruo k) = some true := …
```

**theorem** `TGLExt.PomboBinarioNaFita.decideSAT_de_pombo_numerico` (proof elided · prova elidida)

> Uma entrada reconhecida numericamente tem bit SAT falso.

```lean
theorem decideSAT_de_pombo_numerico {global : ℕ} {f : FormulaCrua}
    (h : reconhecePomboNumerico global f = some true) : decideSAT f = false := …
```

**theorem** `TGLExt.PomboBinarioNaFita.comparaPomboNumericoEstado_monotono` (proof elided · prova elidida)

> Monotonicidade operacional do estado numérico, sem exigir invariante de
> estado: qualquer resultado não esgotado permanece o mesmo com mais orçamento.

```lean
theorem comparaPomboNumericoEstado_monotono {global global' k q p i : ℕ}
    {f : FormulaCrua} {r : ResultadoComparacaoPombo} (hg : global ≤ global')
    (h : comparaPomboNumericoEstado global k q p i f = some r) :
    comparaPomboNumericoEstado global' k q p i f = some r := …
```

**theorem** `TGLExt.PomboBinarioNaFita.comparaPomboNumerico_monotono` (proof elided · prova elidida)

> Monotonicidade do comparador numérico público.

```lean
theorem comparaPomboNumerico_monotono {global global' k q p i : ℕ}
    {f : FormulaCrua} {b : Bool} (hg : global ≤ global')
    (h : comparaPomboNumerico global k q p i f = some b) :
    comparaPomboNumerico global' k q p i f = some b := …
```

**def** `TGLExt.PomboBinarioNaFita.orcamentoUniformePombo`

> Orçamento uniforme explícito e polinomial no comprimento da fita.

```lean
def orcamentoUniformePombo (f : FormulaCrua) : ℕ :=
  (codificaSoFormula f).length ^ 2 + 2 * (codificaSoFormula f).length + 1
```

**def** `TGLExt.PomboBinarioNaFita.reconhecePomboUniforme`

> Reconhecedor numérico com o mesmo orçamento uniforme para toda entrada.

```lean
def reconhecePomboUniforme (f : FormulaCrua) : Option Bool :=
  reconhecePomboNumerico (orcamentoUniformePombo f) f
```

**theorem** `TGLExt.PomboBinarioNaFita.reconhecePomboUniforme_canonico` (proof elided · prova elidida)

> O orçamento uniforme cobre toda forma canônica.

```lean
theorem reconhecePomboUniforme_canonico (k : ℕ) :
    reconhecePomboUniforme (pomboCruo k) = some true := …
```

**theorem** `TGLExt.PomboBinarioNaFita.reconhecePomboUniforme_eq` (proof elided · prova elidida)

> Correção do reconhecedor com orçamento uniforme.

```lean
theorem reconhecePomboUniforme_eq {f : FormulaCrua}
    (h : reconhecePomboUniforme f = some true) : pomboCruo (candidatoK f) = f := …
```

**theorem** `TGLExt.PomboBinarioNaFita.decideSAT_de_pombo_uniforme` (proof elided · prova elidida)

> Uma entrada reconhecida com orçamento uniforme tem bit SAT falso.

```lean
theorem decideSAT_de_pombo_uniforme {f : FormulaCrua}
    (h : reconhecePomboUniforme f = some true) : decideSAT f = false := …
```

**def** `TGLExt.PomboBinarioNaFita.decideComPomboUniforme`

> Híbrido: o atalho canônico retorna `false`; qualquer outro resultado usa o
> fallback abstrato, sem afirmar que esse fallback seja polinomial.

```lean
noncomputable def decideComPomboUniforme (f : FormulaCrua) : Bool :=
  match reconhecePomboUniforme f with
  | some true => false
  | _ => decideSAT f
```

**theorem** `TGLExt.PomboBinarioNaFita.decideComPomboUniforme_eq` (proof elided · prova elidida)

> O híbrido preserva o veredito SAT em todas as entradas.

```lean
theorem decideComPomboUniforme_eq (f : FormulaCrua) :
    decideComPomboUniforme f = decideSAT f := …
```

**theorem** `TGLExt.PomboBinarioNaFita.decideComPomboUniforme_correto` (proof elided · prova elidida)

> Correção semântica completa do híbrido com fallback.

```lean
theorem decideComPomboUniforme_correto (f : FormulaCrua) :
    decideComPomboUniforme f = true ↔ SATcru f := …
```

**theorem** `TGLExt.PomboBinarioNaFita.decideComPomboUniforme_canonico` (proof elided · prova elidida)

> Na entrada canônica o ramo do atalho é efetivamente usado, sem consultar o
> fallback.

```lean
theorem decideComPomboUniforme_canonico (k : ℕ) :
    decideComPomboUniforme (pomboCruo k) = false := …
```

**theorem** `TGLExt.PomboBinarioNaFita.codificaClausula_injetiva` (proof elided · prova elidida)

> A codificação de cláusulas é injetiva, usando a codificação de fórmulas unitárias.

```lean
theorem codificaClausula_injetiva : Function.Injective codificaClausula := …
```

**theorem** `TGLExt.PomboBinarioNaFita.decide_codificaClausula` (proof elided · prova elidida)

> A igualdade das fitas de cláusulas é a igualdade das cláusulas.

```lean
theorem decide_codificaClausula (C D : List (ℕ × Bool)) :
    decide (codificaClausula C = codificaClausula D) = decide (C = D) := …
```

**def** `TGLExt.PomboBinarioNaFita.comparadorClausulas_computaEmTempoPolinomial`

> Comparador TM2 de duas cláusulas, herdando o relógio linear da máquina de listas.

```lean
noncomputable def comparadorClausulas_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime
      (fun p : List (ℕ × Bool) × List (ℕ × Bool) =>
        Fronteira418.parListas Simbolo (codificaClausula p.1) (codificaClausula p.2))
      (fun b : Bool => [b]) (fun p => decide (p.1 = p.2)) := by
  let base := Fronteira418.comparadorFita_TM2
  refine
    { tm := base.tm
      inputAlphabet := base.inputAlphabet
      outputAlphabet := base.outputAlphabet
      time := base.time
      outputsFun := ?_ }
  intro p
  rcases p with ⟨C, D⟩
  simpa only [decide_codificaClausula] using
    base.outputsFun (codificaClausula C, codificaClausula D)
```

**def** `TGLExt.PomboBinarioNaFita.potenciaLimitada`

> Potência de dois com corte B+1; nenhum valor maior que o orçamento é produzido.

```lean
def potenciaLimitada : ℕ → ℕ → ℕ
  | 0, _ => 1
  | k + 1, B => min (potenciaLimitada k B * 2) (B + 1)
```

**theorem** `TGLExt.PomboBinarioNaFita.potenciaLimitada_eq_min` (proof elided · prova elidida)

> Especificação exata da potência com corte.

```lean
theorem potenciaLimitada_eq_min (k B : ℕ) :
    potenciaLimitada k B = min (2 ^ k) (B + 1) := …
```

**theorem** `TGLExt.PomboBinarioNaFita.potenciaLimitada_le` (proof elided · prova elidida)

> A potência com corte nunca excede B+1.

```lean
theorem potenciaLimitada_le (k B : ℕ) : potenciaLimitada k B ≤ B + 1 := …
```

**theorem** `TGLExt.PomboBinarioNaFita.potenciaLimitada_eq_pow` (proof elided · prova elidida)

> Se a potência real cabe no orçamento, o corte não altera seu valor.

```lean
theorem potenciaLimitada_eq_pow {k B : ℕ} (h : 2 ^ k ≤ B) :
    potenciaLimitada k B = 2 ^ k := …
```

**inductive** `TGLExt.PomboBinarioNaFita.PotenciaLimitadaLabel`

> Controle finito da potência limitada sobre pares de listas unárias.

```lean
inductive PotenciaLimitadaLabel : Type
  | cargaK | incrementaK | inicia | cargaB | incrementaB
  | rodada | dobra | dobraUm | dobraDois | iniciaComparacao
  | compara | consomeBase | contaMin | contaMinDuplicata
  | dobraEsgotou | restauraBase | incrementaBase
  | saturado | limpaK | limpaDuplicata | limpaBaseFinal
  | emite | emiteUm | fim
  deriving DecidableEq, Fintype
```

**def** `TGLExt.PomboBinarioNaFita.potenciaLimitadaProgram`

> Programa com contadores `k`, `2*a`, `B`, acumulador em `work₁` e duplicata em
> `work₂`.  A saturação salta diretamente para a limpeza e emissão.

```lean
def potenciaLimitadaProgram : Program (Option Unit) Unit where …
```

**def** `TGLExt.PomboBinarioNaFita.potenciaLimitadaCfg`

> Configuração explícita de todos os buffers, trabalho, contadores e saída.

```lean
def potenciaLimitadaCfg (rotulo : PotenciaLimitadaLabel)
    (entrada : List (Option Unit))
    (acumulador duplicata restantes dobrado base : List Unit)
    (saida : List Unit := []) (buffer₁ buffer₂ : Option (Option Unit) := none)
    (teste : Bool := false) : BuilderCfg potenciaLimitadaProgram :=
  { initialCfg potenciaLimitadaProgram entrada with
    label := some rotulo
    buffer₁ := buffer₁
    buffer₂ := buffer₂
    test := teste
    output := saida
    work₁ := acumulador
    work₂ := duplicata
    counter₁ := restantes
    counter₂ := dobrado
    counter₃ := base }
```

**abbrev** `TGLExt.PomboBinarioNaFita.potenciaTick`

```lean
abbrev potenciaTick : Option (BuilderCfg potenciaLimitadaProgram) →
    Option (BuilderCfg potenciaLimitadaProgram) :=
  flip Option.bind (step potenciaLimitadaProgram)
```

**theorem** `TGLExt.PomboBinarioNaFita.potenciaLimitada_compor` (proof elided · prova elidida)

> Composição de duas equações de iteração, na ordem usada pelas fases.

```lean
private theorem potenciaLimitada_compor {α : Type} (F : Option α → Option α)
    {n m : ℕ} {x y z : Option α}
    (hxy : F^[n] x = y) (hyz : F^[m] y = z) : F^[m + n] x = z := …
```

**def** `TGLExt.PomboBinarioNaFita.potenciaLimitadaRestante`

> Resultado funcional das iterações restantes com saturação precoce.

```lean
def potenciaLimitadaRestante : ℕ → ℕ → ℕ → ℕ
  | 0, _, a => a
  | r + 1, B, a =>
      if 2 * a < B + 1 then potenciaLimitadaRestante r B (2 * a) else B + 1
```

**def** `TGLExt.PomboBinarioNaFita.potenciaLimitadaRodadaSteps`

> Relógio exato das iterações, incluindo limpeza e emissão.

```lean
def potenciaLimitadaRodadaSteps : ℕ → ℕ → ℕ → ℕ
  | 0, B, a => B + 2 * a + 4
  | r + 1, B, a =>
      if 2 * a < B + 1 then
        15 * a + 6 + potenciaLimitadaRodadaSteps r B (2 * a)
      else
        3 * a + r + 7 * (B + 1) + (2 * a - (B + 1) - 1) + 10
```

**theorem** `TGLExt.PomboBinarioNaFita.potencia_cargaK_eval` (proof elided · prova elidida)

> Carga de `k`: dois passos por unidade e um para o separador.

```lean
private theorem potencia_cargaK_eval (ks Bs : List Unit) (baseK : ℕ)
    (acumulador duplicata dobrado base : List Unit) (saida : List Unit)
    (buffer₁ buffer₂ : Option (Option Unit)) (teste : Bool) :
    potenciaTick^[2 * ks.length + 1]
      (some (potenciaLimitadaCfg .cargaK (Fronteira418.parListas Unit ks Bs)
        acumulador duplicata (List.replicate baseK ()) dobrado base saida
        buffer₁ buffer₂ teste)) =
      some (potenciaLimitadaCfg .inicia (Bs.map some) acumulador duplicata
        (List.replicate (baseK + ks.length) ()) dobrado base saida
        (some none) buffer₂ teste) := …
```

**theorem** `TGLExt.PomboBinarioNaFita.potencia_cargaB_eval` (proof elided · prova elidida)

> Carga de `B`, preservando o acumulador e o contador de iterações.

```lean
private theorem potencia_cargaB_eval (Bs : List Unit) (baseB : ℕ)
    (acumulador duplicata restantes dobrado : List Unit) (saida : List Unit)
    (buffer₁ buffer₂ : Option (Option Unit)) (teste : Bool) :
    potenciaTick^[2 * Bs.length + 1]
      (some (potenciaLimitadaCfg .cargaB (Bs.map some) acumulador duplicata
        restantes dobrado (List.replicate baseB ()) saida buffer₁ buffer₂ teste)) =
      some (potenciaLimitadaCfg .rodada [] acumulador duplicata restantes dobrado
        (List.replicate (baseB + Bs.length) ()) saida none buffer₂ teste) := …
```

**theorem** `TGLExt.PomboBinarioNaFita.potencia_dobra_eval` (proof elided · prova elidida)

> Duplicação destrutiva do acumulador no segundo contador.

```lean
private theorem potencia_dobra_eval (a baseD : ℕ)
    (duplicata restantes base : List Unit) (saida : List Unit)
    (buffer₁ buffer₂ : Option (Option Unit)) (teste : Bool) :
    potenciaTick^[3 * a + 1]
      (some (potenciaLimitadaCfg .dobra [] (List.replicate a ()) duplicata restantes
        (List.replicate baseD ()) base saida buffer₁ buffer₂ teste)) =
      some (potenciaLimitadaCfg .iniciaComparacao [] [] duplicata restantes
        (List.replicate (baseD + 2 * a) ()) base saida none buffer₂ teste) := …
```

**theorem** `TGLExt.PomboBinarioNaFita.potencia_restauraBase_eval` (proof elided · prova elidida)

> Restauração da base a partir da duplicata do valor que não saturou.

```lean
private theorem potencia_restauraBase_eval (d baseB : ℕ)
    (acumulador restantes dobrado : List Unit) (saida : List Unit)
    (buffer₁ buffer₂ : Option (Option Unit)) (teste : Bool) :
    potenciaTick^[2 * d + 1]
      (some (potenciaLimitadaCfg .restauraBase [] acumulador (List.replicate d ())
        restantes dobrado (List.replicate baseB ()) saida buffer₁ buffer₂ teste)) =
      some (potenciaLimitadaCfg .rodada [] acumulador [] restantes dobrado
        (List.replicate (baseB + d) ()) saida buffer₁ none teste) := …
```

**theorem** `TGLExt.PomboBinarioNaFita.potencia_saturado_eval` (proof elided · prova elidida)

> Drenagem do resíduo de duplicação no caminho saturado.

```lean
private theorem potencia_saturado_eval (d : ℕ)
    (acumulador duplicata restantes : List Unit) (saida : List Unit)
    (buffer₁ buffer₂ : Option (Option Unit)) (teste : Bool) :
    potenciaTick^[d + 1]
      (some (potenciaLimitadaCfg .saturado [] acumulador duplicata restantes
        (List.replicate d ()) [] saida buffer₁ buffer₂ teste)) =
      some (potenciaLimitadaCfg .limpaK [] acumulador duplicata restantes [] []
        saida buffer₁ buffer₂ false) := …
```

**theorem** `TGLExt.PomboBinarioNaFita.potencia_limpaK_eval` (proof elided · prova elidida)

> Drenagem das iterações restantes no caminho saturado.

```lean
private theorem potencia_limpaK_eval (r : ℕ)
    (acumulador duplicata : List Unit) (saida : List Unit)
    (buffer₁ buffer₂ : Option (Option Unit)) (teste : Bool) :
    potenciaTick^[r + 1]
      (some (potenciaLimitadaCfg .limpaK [] acumulador duplicata
        (List.replicate r ()) [] [] saida buffer₁ buffer₂ teste)) =
      some (potenciaLimitadaCfg .limpaDuplicata [] acumulador duplicata [] [] []
        saida buffer₁ buffer₂ false) := …
```

**theorem** `TGLExt.PomboBinarioNaFita.potencia_limpaDuplicata_eval` (proof elided · prova elidida)

> Drenagem da duplicata, preservando o acumulador saturado.

```lean
private theorem potencia_limpaDuplicata_eval (d : ℕ)
    (acumulador : List Unit) (saida : List Unit)
    (buffer₁ buffer₂ : Option (Option Unit)) (teste : Bool) :
    potenciaTick^[d + 1]
      (some (potenciaLimitadaCfg .limpaDuplicata [] acumulador (List.replicate d ())
        [] [] [] saida buffer₁ buffer₂ teste)) =
      some (potenciaLimitadaCfg .emite [] acumulador [] [] [] [] saida
        buffer₁ none teste) := …
```

**theorem** `TGLExt.PomboBinarioNaFita.potencia_limpaBaseFinal_eval` (proof elided · prova elidida)

> Drenagem da base quando as iterações terminam sem saturação precoce.

```lean
private theorem potencia_limpaBaseFinal_eval (B a : ℕ) (saida : List Unit)
    (buffer₁ buffer₂ : Option (Option Unit)) (teste : Bool) :
    potenciaTick^[B + 1]
      (some (potenciaLimitadaCfg .limpaBaseFinal [] (List.replicate a ()) [] [] []
        (List.replicate B ()) saida buffer₁ buffer₂ teste)) =
      some (potenciaLimitadaCfg .emite [] (List.replicate a ()) [] [] [] []
        saida buffer₁ buffer₂ false) := …
```

**theorem** `TGLExt.PomboBinarioNaFita.potencia_emite_eval` (proof elided · prova elidida)

> Emissão unária do acumulador: dois passos por unidade e um teste final.

```lean
private theorem potencia_emite_eval (a : ℕ) (saida : List Unit)
    (buffer₁ buffer₂ : Option (Option Unit)) (teste : Bool) :
    potenciaTick^[2 * a + 1]
      (some (potenciaLimitadaCfg .emite [] (List.replicate a ()) [] [] [] []
        saida buffer₁ buffer₂ teste)) =
      some (potenciaLimitadaCfg .fim [] [] [] [] [] []
        (List.replicate a () ++ saida) none buffer₂ teste) := …
```

**theorem** `TGLExt.PomboBinarioNaFita.potencia_compara_menor_eval` (proof elided · prova elidida)

> Comparação no caso não saturado: consome `2*a` pares e deixa a diferença
> necessária para restaurar exatamente `B`.

```lean
private theorem potencia_compara_menor_eval (D C : ℕ) (hDC : D < C) (t : ℕ)
    (restantes : List Unit) (saida : List Unit)
    (buffer₁ buffer₂ : Option (Option Unit)) (teste : Bool) :
    potenciaTick^[4 * D + 2]
      (some (potenciaLimitadaCfg .compara [] (List.replicate t ()) (List.replicate t ())
        restantes (List.replicate D ()) (List.replicate C ()) saida
        buffer₁ buffer₂ teste)) =
      some (potenciaLimitadaCfg .restauraBase [] (List.replicate (t + D) ())
        (List.replicate (t + D) ()) restantes [] (List.replicate (C - D - 1) ())
        saida buffer₁ buffer₂ true) := …
```

**theorem** `TGLExt.PomboBinarioNaFita.potencia_compara_saturado_eval` (proof elided · prova elidida)

> Comparação no caso saturado, inclusive `2*a = B+1`: o resultado é `B+1` e
> o resíduo de duplicação que ainda deve ser drenado é `2*a-(B+1)-1`.

```lean
private theorem potencia_compara_saturado_eval (D C : ℕ) (hCD : C ≤ D) (t : ℕ)
    (restantes : List Unit) (saida : List Unit)
    (buffer₁ buffer₂ : Option (Option Unit)) (teste : Bool) :
    potenciaTick^[4 * C + 2]
      (some (potenciaLimitadaCfg .compara [] (List.replicate t ()) (List.replicate t ())
        restantes (List.replicate D ()) (List.replicate C ()) saida
        buffer₁ buffer₂ teste)) =
      some (potenciaLimitadaCfg .saturado [] (List.replicate (t + C) ())
        (List.replicate (t + C) ()) restantes (List.replicate (D - C - 1) ()) []
        saida buffer₁ buffer₂ false) := …
```

**theorem** `TGLExt.PomboBinarioNaFita.potencia_rodadas_eval` (proof elided · prova elidida)

> Execução completa das iterações, com relógio exato e estado final limpo.

```lean
private theorem potencia_rodadas_eval (r B a : ℕ) (saida : List Unit)
    (buffer₁ buffer₂ : Option (Option Unit)) (teste : Bool) :
    potenciaTick^[potenciaLimitadaRodadaSteps r B a]
      (some (potenciaLimitadaCfg .rodada [] (List.replicate a ()) []
        (List.replicate r ()) [] (List.replicate B ()) saida
        buffer₁ buffer₂ teste)) =
      some (haltCfg potenciaLimitadaProgram
        (List.replicate (potenciaLimitadaRestante r B a) () ++ saida)) := …
```

**theorem** `TGLExt.PomboBinarioNaFita.potenciaLimitada_saturado_futuro` (proof elided · prova elidida)

> Uma vez atingido `B+1`, todas as potências limitadas futuras permanecem
> saturadas.

```lean
theorem potenciaLimitada_saturado_futuro (r s B : ℕ)
    (hs : potenciaLimitada s B = B + 1) : potenciaLimitada (r + s) B = B + 1 := …
```

**theorem** `TGLExt.PomboBinarioNaFita.potenciaLimitadaRestante_eq_potenciaLimitada` (proof elided · prova elidida)

> As iterações com saturação precoce coincidem com a iteração recursiva original,
> também quando começam de um valor já calculado.

```lean
theorem potenciaLimitadaRestante_eq_potenciaLimitada (r s B : ℕ) :
    potenciaLimitadaRestante r B (potenciaLimitada s B) = potenciaLimitada (r + s) B := …
```

**theorem** `TGLExt.PomboBinarioNaFita.potenciaLimitadaRestante_um` (proof elided · prova elidida)

> A saturação precoce a partir de um coincide exatamente com a potência
> limitada original.

```lean
theorem potenciaLimitadaRestante_um (k B : ℕ) :
    potenciaLimitadaRestante k B 1 = potenciaLimitada k B := …
```

**theorem** `TGLExt.PomboBinarioNaFita.potenciaLimitadaRodadaSteps_le` (proof elided · prova elidida)

> Cota uniforme das iterações enquanto o acumulador não excede `B+1`.

```lean
theorem potenciaLimitadaRodadaSteps_le (r B a : ℕ) (ha : a ≤ B + 1) :
    potenciaLimitadaRodadaSteps r B a ≤
      r * (15 * (B + 1) + 6) + (r + 12 * (B + 1) + 10) := …
```

**def** `TGLExt.PomboBinarioNaFita.potenciaLimitadaSteps`

> Relógio total da carga e das iterações.

```lean
def potenciaLimitadaSteps (k B : ℕ) : ℕ :=
  potenciaLimitadaRodadaSteps k B 1 + (2 * k + 2 * B + 3)
```

**theorem** `TGLExt.PomboBinarioNaFita.potenciaLimitadaSteps_le` (proof elided · prova elidida)

> Cota quadrática folgada do relógio total em `k+B`.

```lean
theorem potenciaLimitadaSteps_le (k B : ℕ) :
    potenciaLimitadaSteps k B ≤ 32 * (k + B + 2) ^ 2 := …
```

**def** `TGLExt.PomboBinarioNaFita.potenciaLimitada_run`

> Execução builder completa para o par unário `(ks,Bs)`.

```lean
def potenciaLimitada_run (ks Bs : List Unit) :
    EvalsToInTime (step potenciaLimitadaProgram)
      (initialCfg potenciaLimitadaProgram (Fronteira418.parListas Unit ks Bs))
      (some (haltCfg potenciaLimitadaProgram
        (List.replicate (potenciaLimitada ks.length Bs.length) ())))
      (potenciaLimitadaSteps ks.length Bs.length) := …
```

**def** `TGLExt.PomboBinarioNaFita.potenciaLimitada_computaEmTempoPolinomial`

> A potência limitada de dois números unários é computada por uma TM2 concreta,
> com saída `id` e relógio quadrático no comprimento do par codificado.

```lean
noncomputable def potenciaLimitada_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime
      (fun p : List Unit × List Unit => Fronteira418.parListas Unit p.1 p.2)
      id (fun p : List Unit × List Unit =>
        List.replicate (potenciaLimitada p.1.length p.2.length) ()) := …
```

**def** `TGLExt.PomboBinarioNaFita.casaPorPotencia`

> Recorrência da casa quando a potência atual `H=2^k` está disponível em
> unário.  A divisão por dois ocorre antes de cada bit.

```lean
def casaPorPotencia : ℕ → ℕ → ℕ → List Bool
  | 0, _, _ => []
  | k + 1, H, i =>
      let h := H / 2
      (if i < h then false else true) ::
        casaPorPotencia k h (if i < h then i else i - h)
```

**theorem** `TGLExt.PomboBinarioNaFita.casaPorPotencia_pow` (proof elided · prova elidida)

> Com a potência exata, a recorrência por halving é `casaNumerica`, inclusive
> para índices fora da faixa canônica.

```lean
theorem casaPorPotencia_pow (k i : ℕ) :
    casaPorPotencia k (2 ^ k) i = casaNumerica k i := …
```

**def** `TGLExt.PomboBinarioNaFita.casaNumericaLimitada`

> Casa com detector de orçamento.  A ordem dos argumentos é `k`, `B`, `i`;
> `none` nunca é interpretado como uma casa.

```lean
def casaNumericaLimitada (k B i : ℕ) : Option (List Bool) :=
  if potenciaLimitada k B = B + 1 then none else some (casaNumerica k i)
```

**theorem** `TGLExt.PomboBinarioNaFita.casaNumericaLimitada_some` (proof elided · prova elidida)

> Sem saturação, a casa é devolvida exatamente.

```lean
theorem casaNumericaLimitada_some {k B i : ℕ} (h : 2 ^ k ≤ B) :
    casaNumericaLimitada k B i = some (casaNumerica k i) := …
```

**theorem** `TGLExt.PomboBinarioNaFita.casaNumericaLimitada_none` (proof elided · prova elidida)

> Se `B < 2^k`, o detector produz `none`, inclusive para `B=0`.

```lean
theorem casaNumericaLimitada_none {k B i : ℕ} (h : B < 2 ^ k) :
    casaNumericaLimitada k B i = none := …
```

**theorem** `TGLExt.PomboBinarioNaFita.potenciaLimitada_eq_pow_of_ne_saturated` (proof elided · prova elidida)

> A ausência de saturação força a potência limitada a ser a potência exata.

```lean
theorem potenciaLimitada_eq_pow_of_ne_saturated {k B : ℕ}
    (h : potenciaLimitada k B ≠ B + 1) : potenciaLimitada k B = 2 ^ k := …
```

**def** `TGLExt.PomboBinarioNaFita.casaPorPotenciaResposta`

> Resposta operacional em função da potência já calculada.

```lean
def casaPorPotenciaResposta (k B H i : ℕ) : Option (List Bool) :=
  if H = B + 1 then none else some (casaPorPotencia k H i)
```

**theorem** `TGLExt.PomboBinarioNaFita.casaPorPotenciaResposta_potenciaLimitada` (proof elided · prova elidida)

> A resposta sobre `H=potenciaLimitada k B` é exatamente a casa limitada.

```lean
theorem casaPorPotenciaResposta_potenciaLimitada (k B i : ℕ) :
    casaPorPotenciaResposta k B (potenciaLimitada k B) i = casaNumericaLimitada k B i := …
```

**def** `TGLExt.PomboBinarioNaFita.entradaCasa`

> Entrada `(k,i,B)` em unário, com dois separadores.

```lean
def entradaCasa (ks is Bs : List Unit) : List (Option Unit) :=
  ks.map some ++ [none] ++ is.map some ++ [none] ++ Bs.map some
```

**def** `TGLExt.PomboBinarioNaFita.simboloCasa`

> Símbolo correspondente no alfabeto finito de frames unários.

```lean
def simboloCasa : Option Unit → UnaryFrameSym
  | some _ => .tick
  | none => .separator
```

**def** `TGLExt.PomboBinarioNaFita.entradaCasaFrame`

> A mesma entrada no alfabeto `UnaryFrameSym`, com o terminador final exigido
> por `encodeUnaryFrame`.

```lean
def entradaCasaFrame (ks is Bs : List Unit) : List UnaryFrameSym :=
  (entradaCasa ks is Bs).map simboloCasa ++ [UnaryFrameSym.separator]
```

**theorem** `TGLExt.PomboBinarioNaFita.entradaCasaFrame_eq` (proof elided · prova elidida)

> O codec de frames é a enumeração unária dos três campos.

```lean
theorem entradaCasaFrame_eq (ks is Bs : List Unit) :
    entradaCasaFrame ks is Bs =
      encodeUnaryFrame [ks.length, is.length, Bs.length] := …
```

**def** `TGLExt.PomboBinarioNaFita.codificaOpcaoBits`

> Código finito da saída: `none` e `some []` têm a mesma palavra, `[none]`; `some (b :: bits)` começa por `some b`.

```lean
def codificaOpcaoBits : Option (List Bool) → List (Option Bool)
  | none => [none]
  | some bits => bits.map some ++ [none]
```

**def** `TGLExt.PomboBinarioNaFita.codificaOpcaoBitsReversa`

> Forma produzida antes da reversão: `none` já está à frente da corrente
> reversa de bits.

```lean
def codificaOpcaoBitsReversa : Option (List Bool) → List (Option Bool)
  | none => [none]
  | some bits => [none] ++ bits.reverse.map some
```

**theorem** `TGLExt.PomboBinarioNaFita.reverse_codificaOpcaoBitsReversa` (proof elided · prova elidida)

> A reversão operacional produz o codec público da opção.

```lean
theorem reverse_codificaOpcaoBitsReversa (r : Option (List Bool)) :
    (codificaOpcaoBitsReversa r).reverse = codificaOpcaoBits r := …
```

**inductive** `TGLExt.PomboBinarioNaFita.CasaBitsLabel`

> Controle da máquina que recebe `H,k,i,B` em frames unários.

```lean
inductive CasaBitsLabel : Type
  | cargaH | incCargaH | cargaHDuplicata | cargaK | guardaK | cargaI | guardaI | cargaB | incCargaB
  | preparaDetector | detector | detectorConsomeB | detectorHZero
  | satLimpaOriginal | satLimpaCopia | satLimpaBase | satLimpaK | satLimpaI | satEmite
  | limpaBaseRestante | restauraH | incRestauraH
  | carregaK | incCarregaK | carregaI | incCarregaI
  | bitLoop | divideH | divideHSegundo | guardaQuocienteH
  | restauraQuocienteH | incRestauraQuocienteH
  | comparaI | consomeH | contaParI | contaParIDuplicata
  | iEsgotou | restauraIFalse | incIFalse
  | restauraHFalse | incHFalse
  | hEsgotou | restauraHTrue | incHTrue
  | emiteFalse | emiteTrue | limpaHFinal | limpaIFinal | termina | fim
  deriving DecidableEq, Fintype
```

**def** `TGLExt.PomboBinarioNaFita.casaBitsProgram`

> Detector e gerador de bits por potência unária.

```lean
def casaBitsProgram : Program UnaryFrameSym (Option Bool) where …
```

**def** `TGLExt.PomboBinarioNaFita.casaBitsCfg`

> Configuração completa da máquina de bits.

```lean
def casaBitsCfg (rotulo : CasaBitsLabel) (entrada : List UnaryFrameSym)
    (trabalho₁ trabalho₂ : List UnaryFrameSym)
    (contador₁ contador₂ contador₃ : List Unit) (saida : List (Option Bool) := [])
    (buffer₁ buffer₂ : Option UnaryFrameSym := none) (teste : Bool := false) :
    BuilderCfg casaBitsProgram :=
  { initialCfg casaBitsProgram entrada with
    label := some rotulo
    buffer₁ := buffer₁
    buffer₂ := buffer₂
    test := teste
    output := saida
    work₁ := trabalho₁
    work₂ := trabalho₂
    counter₁ := contador₁
    counter₂ := contador₂
    counter₃ := contador₃ }
```

**abbrev** `TGLExt.PomboBinarioNaFita.casaBitsTick`

```lean
abbrev casaBitsTick : Option (BuilderCfg casaBitsProgram) →
    Option (BuilderCfg casaBitsProgram) :=
  flip Option.bind (step casaBitsProgram)
```

**theorem** `TGLExt.PomboBinarioNaFita.casaBits_compor` (proof elided · prova elidida)

> Composição das equações de iteração da máquina de bits.

```lean
private theorem casaBits_compor {α : Type} (F : Option α → Option α)
    {n m : ℕ} {x y z : Option α}
    (hxy : F^[n] x = y) (hyz : F^[m] y = z) : F^[m + n] x = z := …
```

**def** `TGLExt.PomboBinarioNaFita.casaBitsSteps`

> Relógio exato dos bits após o detector, incluindo a limpeza final.

```lean
def casaBitsSteps : ℕ → ℕ → ℕ → ℕ
  | 0, H, i => H + i + 5
  | k + 1, H, i =>
      let h := H / 2
      if i < h then
        5 * h + H % 2 + 8 * i + 9 + casaBitsSteps k h i
      else
        12 * h + H % 2 + 7 + casaBitsSteps k h (i - h)
```

**theorem** `TGLExt.PomboBinarioNaFita.casa_cargaH_eval` (proof elided · prova elidida)

> Carga de `H` com duplicata no segundo contador.

```lean
private theorem casa_cargaH_eval (H base : ℕ) (R : List UnaryFrameSym)
    (saida : List (Option Bool)) (buffer₁ buffer₂ : Option UnaryFrameSym) (teste : Bool) :
    casaBitsTick^[3 * H + 1]
      (some (casaBitsCfg .cargaH (List.replicate H .tick ++ .separator :: R)
        [] [] (List.replicate base ()) (List.replicate base ()) [] saida
        buffer₁ buffer₂ teste)) =
      some (casaBitsCfg .cargaK R [] []
        (List.replicate (base + H) ()) (List.replicate (base + H) ()) [] saida
        (some .separator) buffer₂ teste) := …
```

**theorem** `TGLExt.PomboBinarioNaFita.casa_cargaK_eval` (proof elided · prova elidida)

> Carga do campo `k` em `work₁`.

```lean
private theorem casa_cargaK_eval (K base : ℕ) (R : List UnaryFrameSym)
    (contador₁ contador₂ : List Unit) (saida : List (Option Bool))
    (buffer₁ buffer₂ : Option UnaryFrameSym) (teste : Bool) :
    casaBitsTick^[2 * K + 1]
      (some (casaBitsCfg .cargaK (List.replicate K .tick ++ .separator :: R)
        (List.replicate base .tick) [] contador₁ contador₂ [] saida
        buffer₁ buffer₂ teste)) =
      some (casaBitsCfg .cargaI R (List.replicate (base + K) .tick) []
        contador₁ contador₂ [] saida (some .separator) buffer₂ teste) := …
```

**theorem** `TGLExt.PomboBinarioNaFita.casa_cargaI_eval` (proof elided · prova elidida)

> Carga do campo `i` em `work₂`.

```lean
private theorem casa_cargaI_eval (I base : ℕ) (R : List UnaryFrameSym)
    (trabalho₁ : List UnaryFrameSym) (contador₁ contador₂ : List Unit)
    (saida : List (Option Bool)) (buffer₁ buffer₂ : Option UnaryFrameSym) (teste : Bool) :
    casaBitsTick^[2 * I + 1]
      (some (casaBitsCfg .cargaI (List.replicate I .tick ++ .separator :: R)
        trabalho₁ (List.replicate base .tick) contador₁ contador₂ [] saida
        buffer₁ buffer₂ teste)) =
      some (casaBitsCfg .cargaB R trabalho₁ (List.replicate (base + I) .tick)
        contador₁ contador₂ [] saida (some .separator) buffer₂ teste) := …
```

**theorem** `TGLExt.PomboBinarioNaFita.casa_cargaB_eval` (proof elided · prova elidida)

> Carga do campo `B` no terceiro contador.

```lean
private theorem casa_cargaB_eval (B base : ℕ)
    (trabalho₁ trabalho₂ : List UnaryFrameSym) (contador₁ contador₂ : List Unit)
    (saida : List (Option Bool)) (buffer₁ buffer₂ : Option UnaryFrameSym) (teste : Bool) :
    casaBitsTick^[2 * B + 1]
      (some (casaBitsCfg .cargaB (List.replicate B .tick ++ [UnaryFrameSym.separator]) trabalho₁ trabalho₂
        contador₁ contador₂ (List.replicate base ()) saida buffer₁ buffer₂ teste)) =
      some (casaBitsCfg .preparaDetector [] trabalho₁ trabalho₂ contador₁ contador₂
        (List.replicate (base + B) ()) saida (some .separator) buffer₂ teste) := …
```

**theorem** `TGLExt.PomboBinarioNaFita.casa_detector_menor_eval` (proof elided · prova elidida)

> Detector no caso `H < B+1`; a cópia de `H` fica intacta.

```lean
private theorem casa_detector_menor_eval (H C : ℕ) (hHC : H < C)
    (copia : List Unit) (trabalho₁ trabalho₂ : List UnaryFrameSym)
    (saida : List (Option Bool)) (buffer₁ buffer₂ : Option UnaryFrameSym) (teste : Bool) :
    casaBitsTick^[2 * H + 2]
      (some (casaBitsCfg .detector [] trabalho₁ trabalho₂ (List.replicate H ())
        copia (List.replicate C ()) saida buffer₁ buffer₂ teste)) =
      some (casaBitsCfg .limpaBaseRestante [] trabalho₁ trabalho₂ [] copia
        (List.replicate (C - H - 1) ()) saida buffer₁ buffer₂ true) := …
```

**theorem** `TGLExt.PomboBinarioNaFita.casa_detector_saturado_eval` (proof elided · prova elidida)

> Detector no caso `B+1 ≤ H`, incluindo igualdade e entradas fora da
> invariante canônica.

```lean
private theorem casa_detector_saturado_eval (H C : ℕ) (hCH : C ≤ H)
    (copia : List Unit) (trabalho₁ trabalho₂ : List UnaryFrameSym)
    (saida : List (Option Bool)) (buffer₁ buffer₂ : Option UnaryFrameSym) (teste : Bool) :
    casaBitsTick^[2 * C + 2]
      (some (casaBitsCfg .detector [] trabalho₁ trabalho₂ (List.replicate H ())
        copia (List.replicate C ()) saida buffer₁ buffer₂ teste)) =
      some (casaBitsCfg .satLimpaOriginal [] trabalho₁ trabalho₂
        (List.replicate (H - C - 1) ()) copia [] saida buffer₁ buffer₂ false) := …
```

**theorem** `TGLExt.PomboBinarioNaFita.casa_satLimpaOriginal_eval` (proof elided · prova elidida)

> Drenagem do contador original no caminho saturado.

```lean
private theorem casa_satLimpaOriginal_eval (d H : ℕ)
    (trabalho₁ trabalho₂ : List UnaryFrameSym) (saida : List (Option Bool))
    (buffer₁ buffer₂ : Option UnaryFrameSym) (teste : Bool) :
    casaBitsTick^[d + 1]
      (some (casaBitsCfg .satLimpaOriginal [] trabalho₁ trabalho₂
        (List.replicate d ()) (List.replicate H ()) [] saida buffer₁ buffer₂ teste)) =
      some (casaBitsCfg .satLimpaCopia [] trabalho₁ trabalho₂ []
        (List.replicate H ()) [] saida buffer₁ buffer₂ false) := …
```

**theorem** `TGLExt.PomboBinarioNaFita.casa_satLimpaCopia_eval` (proof elided · prova elidida)

> Drenagem da cópia de `H` no caminho saturado.

```lean
private theorem casa_satLimpaCopia_eval (H K I : ℕ)
    (saida : List (Option Bool)) (buffer₁ buffer₂ : Option UnaryFrameSym) (teste : Bool) :
    casaBitsTick^[H + 1]
      (some (casaBitsCfg .satLimpaCopia [] (List.replicate K .tick)
        (List.replicate I .tick) [] (List.replicate H ()) [] saida
        buffer₁ buffer₂ teste)) =
      some (casaBitsCfg .satLimpaBase [] (List.replicate K .tick)
        (List.replicate I .tick) [] [] [] saida buffer₁ buffer₂ false) := …
```

**theorem** `TGLExt.PomboBinarioNaFita.casa_satLimpaBase_eval` (proof elided · prova elidida)

> Limpeza da base residual no caminho saturado.

```lean
private theorem casa_satLimpaBase_eval (d K I : ℕ)
    (saida : List (Option Bool)) (buffer₁ buffer₂ : Option UnaryFrameSym) (teste : Bool) :
    casaBitsTick^[d + 1]
      (some (casaBitsCfg .satLimpaBase [] (List.replicate K .tick)
        (List.replicate I .tick) [] [] (List.replicate d ()) saida
        buffer₁ buffer₂ teste)) =
      some (casaBitsCfg .satLimpaK [] (List.replicate K .tick)
        (List.replicate I .tick) [] [] [] saida buffer₁ buffer₂ false) := …
```

**theorem** `TGLExt.PomboBinarioNaFita.casa_satLimpaK_eval` (proof elided · prova elidida)

> Drenagem de `k` preservado em `work₁` no caminho saturado.

```lean
private theorem casa_satLimpaK_eval (K I : ℕ) (saida : List (Option Bool))
    (buffer₁ buffer₂ : Option UnaryFrameSym) (teste : Bool) :
    casaBitsTick^[K + 1]
      (some (casaBitsCfg .satLimpaK [] (List.replicate K .tick)
        (List.replicate I .tick) [] [] [] saida buffer₁ buffer₂ teste)) =
      some (casaBitsCfg .satLimpaI [] [] (List.replicate I .tick) [] [] []
        saida none buffer₂ teste) := …
```

**theorem** `TGLExt.PomboBinarioNaFita.casa_satLimpaI_eval` (proof elided · prova elidida)

> Drenagem de `i` preservado em `work₂` no caminho saturado.

```lean
private theorem casa_satLimpaI_eval (I : ℕ) (saida : List (Option Bool))
    (buffer₁ buffer₂ : Option UnaryFrameSym) (teste : Bool) :
    casaBitsTick^[I + 1]
      (some (casaBitsCfg .satLimpaI [] [] (List.replicate I .tick) [] [] []
        saida buffer₁ buffer₂ teste)) =
      some (casaBitsCfg .satEmite [] [] [] [] [] [] saida buffer₁ none teste) := …
```

**theorem** `TGLExt.PomboBinarioNaFita.casa_limpaBaseRestante_eval` (proof elided · prova elidida)

> Limpeza da diferença `B-H` no caminho não saturado.

```lean
private theorem casa_limpaBaseRestante_eval (d H : ℕ)
    (trabalho₁ trabalho₂ : List UnaryFrameSym) (saida : List (Option Bool))
    (buffer₁ buffer₂ : Option UnaryFrameSym) (teste : Bool) :
    casaBitsTick^[d + 1]
      (some (casaBitsCfg .limpaBaseRestante [] trabalho₁ trabalho₂ []
        (List.replicate H ()) (List.replicate d ()) saida buffer₁ buffer₂ teste)) =
      some (casaBitsCfg .restauraH [] trabalho₁ trabalho₂ []
        (List.replicate H ()) [] saida buffer₁ buffer₂ false) := …
```

**theorem** `TGLExt.PomboBinarioNaFita.casa_restauraH_eval` (proof elided · prova elidida)

