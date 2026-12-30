<!-- LEITURA · gerado por tools/custodia_g1/leitura_ia.py; não editar · selo v421 -->
# The statements of the kernel · os enunciados do kernel — part 198 of 224 · parte 198 de 224

Every declaration of every module: its docstring and its STATEMENT, with the proof elided (`:= …`). The kernel proves; here you read what it proves. Textual reading of the .lean sources (the audited list is the proof manifest). · Cada declaração com a docstring e o enunciado; a prova elidida.

- previous · anterior: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_197.md · next · seguinte: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_199.md · the guide · o guia: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/LEIA_PRIMEIRO.md

---

### `TGLExt.Fronteira418.ChainMortesSRelogio` · v421 · 17 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Fronteira418/ChainMortesSRelogio.lean)

> # Um relógio inferior para um prefixo concreto das mortes
>
> Em toda execução de `mortesTM` da configuração inicial até `cfgDepois (canonRaw n) (n+1) σ`:
> `2^n·(2(L − (n+1)) + 1) ≤ L(2L + 1) + relogioK·passos`, com `L = entradaL (canonRaw n)` e
> `relogioK = maxPushesPerStep mortesTM + 1` (`chain_cells_steps_bound`) [REAL]: uma cota para um prefixo desta
> máquina, contada pelas células da pilha `S`.

**def** `Chain418.MortesS.Relogio.relogioK`

> Constante positiva usada no denominador do relógio inferior.

```lean
noncomputable def relogioK : ℕ := maxPushesPerStep mortesTM + 1
```

**theorem** `Chain418.MortesS.Relogio.relogioK_pos` (proof elided · prova elidida)

```lean
theorem relogioK_pos : 0 < relogioK := …
```

**theorem** `Chain418.MortesS.Relogio.mortes_evalsTo_stk_len_le` (proof elided · prova elidida)

> Toda execução de `mortesTM` aumenta uma pilha no máximo linearmente.

```lean
theorem mortes_evalsTo_stk_len_le {a b : Cf} (k : K)
    (h : StateTransition.EvalsTo (Turing.TM2.step prog) a (some b)) :
    (b.stk k).length ≤ (a.stk k).length + maxPushesPerStep mortesTM * h.steps := …
```

**theorem** `Chain418.MortesS.Relogio.larguraInduzida_tape` (proof elided · prova elidida)

> Toda CNF da fita tem largura induzida no máximo seu número de letras.

```lean
theorem larguraInduzida_tape (f : List (List (ℕ × Bool))) :
    ALarguraInduzida.LarguraInduzida (cnf f) (codificaSoFormula f).length := …
```

**theorem** `Chain418.MortesS.Relogio.rodadas_le_bigM` (proof elided · prova elidida)

> A cota trivial das sombras ao longo das rodadas.

```lean
theorem rodadas_le_bigM (f : List (List (ℕ × Bool))) :
    let L := …
```

**theorem** `Chain418.MortesS.Relogio.inicial_length_le_formula` (proof elided · prova elidida)

> A lista inicial não tem mais vetores que a fórmula tem cláusulas.

```lean
theorem inicial_length_le_formula (L : ℕ) (f : List (List (ℕ × Bool))) :
    (inicial L f).length ≤ f.length := …
```

**theorem** `Chain418.MortesS.Relogio.inicial_length_le_tape` (proof elided · prova elidida)

> A lista inicial tem no máximo `L` vetores.

```lean
theorem inicial_length_le_tape (f : List (List (ℕ × Bool))) :
    (inicial (codificaSoFormula f).length f).length ≤ (codificaSoFormula f).length := …
```

**theorem** `Chain418.MortesS.Relogio.initial_cells_le` (proof elided · prova elidida)

> A pilha `S` inicial tem no máximo `L·(2L+1)` células.

```lean
theorem initial_cells_le (f : List (List (ℕ × Bool))) :
    let L := …
```

**abbrev** `Chain418.MortesS.Relogio.entradaL`

> Abreviatura do número de letras da representação na fita.

```lean
abbrev entradaL (f : List (List (ℕ × Bool))) := (codificaSoFormula f).length
```

**def** `Chain418.MortesS.Relogio.pilhasIniciais`

> As pilhas no início das rodadas.

```lean
def pilhasIniciais (f : List (List (ℕ × Bool))) : Pi :=
  { vazio with
    Z := List.replicate (entradaL f) Cel.z
    S := blocos (inicial (entradaL f) f) }
```

**def** `Chain418.MortesS.Relogio.pilhasDepois`

> As pilhas depois de `k` rodadas do prefixo.

```lean
def pilhasDepois (f : List (List (ℕ × Bool))) (k : ℕ) : Pi :=
  { pilhasIniciais f with
    Z := List.replicate (entradaL f - k) Cel.z
    S := blocos (rodada^[k] (inicial (entradaL f) f)) }
```

**def** `Chain418.MortesS.Relogio.cfgInicial`

> Configuração inicial das rodadas.

```lean
def cfgInicial (f : List (List (ℕ × Bool))) : Cf := cfg .rod r0 [] (pilhasIniciais f)
```

**def** `Chain418.MortesS.Relogio.cfgDepois`

> Configuração depois de `k` rodadas do prefixo.

```lean
def cfgDepois (f : List (List (ℕ × Bool))) (k : ℕ) (σ : Reg) : Cf :=
  cfg .rod σ [] (pilhasDepois f k)
```

**theorem** `Chain418.MortesS.Relogio.prefixo_rodadas` (proof elided · prova elidida)

> Execução concreta das primeiras `k` rodadas, com custo uniforme explícito.

```lean
theorem prefixo_rodadas (f : List (List (ℕ × Bool))) (M : ℕ)
    (hM : ∀ k ≤ entradaL f, (rodada^[k] (inicial (entradaL f) f)).length ≤ M) :
    ∀ k ≤ entradaL f, ∃ σ : Reg, Runs (k * cRod M M (2 * entradaL f))
      (cfgInicial f) (cfgDepois f k σ) := …
```

**theorem** `Chain418.MortesS.Relogio.chain_prefix_witness` (proof elided · prova elidida)

> Testemunha concreta da execução das primeiras `n+1` rodadas da cadeia.

```lean
theorem chain_prefix_witness (n : ℕ) :
    let f := …
```

**theorem** `Chain418.MortesS.Relogio.chain_cells_steps_bound` (proof elided · prova elidida)

> `2^n·(2(L − (n+1)) + 1) ≤ L(2L + 1) + relogioK·passos` para a execução `run` de `cfgInicial (canonRaw n)`
> até `cfgDepois (canonRaw n) (n+1) σ`, com `L = entradaL (canonRaw n)` [REAL].

```lean
theorem chain_cells_steps_bound (n : ℕ) {σ : Reg} {N : ℕ}
    (run : StateTransition.EvalsToInTime (Turing.TM2.step prog)
      (cfgInicial (canonRaw n)) (some (cfgDepois (canonRaw n) (n + 1) σ)) N) :
    2 ^ n * (2 * (entradaL (canonRaw n) - (n + 1)) + 1) ≤
      entradaL (canonRaw n) * (2 * entradaL (canonRaw n) + 1) +
        relogioK * run.toEvalsTo.steps := …
```

**theorem** `Chain418.MortesS.Relogio.chain_relogio_steps_lower` (proof elided · prova elidida)

> A mesma cota como fração, em ℝ: `(2^n·(2(L − (n+1)) + 1) − L(2L + 1))/relogioK ≤ passos`.

```lean
theorem chain_relogio_steps_lower (n : ℕ) {σ : Reg} {N : ℕ}
    (run : StateTransition.EvalsToInTime (Turing.TM2.step prog)
      (cfgInicial (canonRaw n)) (some (cfgDepois (canonRaw n) (n + 1) σ)) N) :
    (((2 ^ n * (2 * (entradaL (canonRaw n) - (n + 1)) + 1) : ℕ) : ℝ) -
        (entradaL (canonRaw n) * (2 * entradaL (canonRaw n) + 1) : ℕ)) /
      (relogioK) ≤ (run.toEvalsTo.steps : ℝ) := …
```

### `TGLExt.Fronteira418.ChainMortesSTamanho` · v421 · 10 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Fronteira418/ChainMortesSTamanho.lean)

> # Tamanho polinomial da cadeia canônica na fita
>
> `canonRaw n` é 3-CNF, com `2n + 2` cláusulas, e `entradaL (canonRaw n)`, o número de letras da fita, é no
> máximo `24(n+1)²` (`entradaL_canonRaw_le`) [REAL]: a entrada da cadeia canônica tem tamanho polinomial em `n`.

**def** `Chain418.MortesS.Tamanho.TresCNF`

> Uma fórmula crua é 3-CNF quando toda cláusula tem no máximo três literais.

```lean
def TresCNF (f : List (List (ℕ × Bool))) : Prop := ∀ C ∈ f, C.length ≤ 3
```

**theorem** `Chain418.MortesS.Tamanho.chain_clause_length_le_three` (proof elided · prova elidida)

> As cláusulas da cadeia original têm no máximo três literais.

```lean
theorem chain_clause_length_le_three {n : ℕ} {C : Chain418.Row}
    (hC : C ∈ Chain418.chain n) : C.length ≤ 3 := …
```

**theorem** `Chain418.MortesS.Tamanho.canonRawClause_length` (proof elided · prova elidida)

> A inversão canônica preserva o comprimento das cláusulas.

```lean
theorem canonRawClause_length (n : ℕ) (C : Chain418.Row) :
    (canonRawClause n C).length = C.length := …
```

**theorem** `Chain418.MortesS.Tamanho.canonRaw_tresCNF` (proof elided · prova elidida)

> A cadeia canônica crua é 3-CNF.

```lean
theorem canonRaw_tresCNF (n : ℕ) : TresCNF (canonRaw n) := …
```

**theorem** `Chain418.MortesS.Tamanho.chain_length` (proof elided · prova elidida)

> A cadeia original tem `2n+2` cláusulas.

```lean
theorem chain_length (n : ℕ) : (Chain418.chain n).length = 2 * n + 2 := …
```

**theorem** `Chain418.MortesS.Tamanho.canonRaw_length` (proof elided · prova elidida)

> A inversão canônica preserva o número de cláusulas.

```lean
theorem canonRaw_length (n : ℕ) : (canonRaw n).length = 2 * n + 2 := …
```

**theorem** `Chain418.MortesS.Tamanho.flatMap_length_le_mul` (proof elided · prova elidida)

> Comprimento de um `flatMap` limitado por item vezes número de itens.

```lean
theorem flatMap_length_le_mul {α β : Type} (g : α → List β) (B : ℕ) :
    ∀ (l : List α), (∀ a ∈ l, (g a).length ≤ B) → (l.flatMap g).length ≤ l.length * B := …
```

**theorem** `Chain418.MortesS.Tamanho.codificaClausula_length_le` (proof elided · prova elidida)

> Uma cláusula de até três literais custa no máximo `9n+4` símbolos.

```lean
theorem codificaClausula_length_le (n : ℕ) (C : Chain418.Row)
    (hlen : C.length ≤ 3) (hidx : ∀ q ∈ C, q.1 < Chain418.dim n) :
    (codificaClausula C).length ≤ 9 * n + 4 := …
```

**theorem** `Chain418.MortesS.Tamanho.canonRaw_flatMap_length_le` (proof elided · prova elidida)

> O custo de todas as cláusulas da cadeia canônica.

```lean
theorem canonRaw_flatMap_length_le (n : ℕ) :
    ((canonRaw n).flatMap codificaClausula).length ≤ (2 * n + 2) * (9 * n + 4) := …
```

**theorem** `Chain418.MortesS.Tamanho.entradaL_canonRaw_le` (proof elided · prova elidida)

> O comprimento da cadeia canônica na fita é no máximo quadrático.

```lean
theorem entradaL_canonRaw_le (n : ℕ) :
    entradaL (canonRaw n) ≤ 24 * (n + 1) ^ 2 := …
```

### `TGLExt.Fronteira418.OToqueDaFronteira` · v421 · 4 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Fronteira418/OToqueDaFronteira.lean)

> # O toque da fronteira: a observação inteira e o eco
>
> Leitura [ONTO]: a abertura angular é o passo da TGL; o toque é o
> `atoDaFronteira`; o eco recursivo é observar de novo depois de mais um ato.
>
> O que fica em teorema: a observação inteira já é estável no toque, e escrever um quando a
> identidade foi preservada decide exatamente a presença do Nome. Isto é uma afirmação sobre a
> observação, não uma TM2: a definição menciona o feixe, cuja avaliação direta soma 2^n pesos.

**def** `Fronteira418.OperadorDaFronteira.observacao`

> A observação inteira da fórmula no ato `k`.

```lean
noncomputable def observacao (c : TGLExt.TGLCoupling) (φ : CNF n) (k : ℕ) : ℕ :=
  ⌊feixe φ (passo c) k⌋₊
```

**theorem** `Fronteira418.OperadorDaFronteira.o_eco_e_idempotente_depois_do_toque` (proof elided · prova elidida)

> O eco não muda a observação inteira depois do toque.

```lean
theorem o_eco_e_idempotente_depois_do_toque (c : TGLExt.TGLCoupling) (φ : CNF n) {k : ℕ}
    (hk : atoDaFronteira n c ≤ k) :
    observacao c φ (k + 1) = observacao c φ k := …
```

**def** `Fronteira418.OperadorDaFronteira.escritaNoToque`

> No ponto de toque, a escrita é um exatamente quando a identidade preservou um Nome.

```lean
noncomputable def escritaNoToque (c : TGLExt.TGLCoupling) (φ : CNF n) : Bool := by
  classical
  exact decide (1 ≤ feixe φ (passo c) (atoDaFronteira n c))
```

**theorem** `Fronteira418.OperadorDaFronteira.a_escrita_no_toque_e_a_decisao` (proof elided · prova elidida)

> A escrita no toque lê as duas faces sem erro: um se, e somente se, a fórmula tem Nome.

```lean
theorem a_escrita_no_toque_e_a_decisao (c : TGLExt.TGLCoupling) (φ : CNF n) :
    escritaNoToque c φ = true ↔ SAT φ := …
```

### `TGLExt.Fronteira418.RRetornoIntegral` · v421 · 5 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Fronteira418/RRetornoIntegral.lean)

> # A fase de retorno coincide com o avaliador inteiro exato
>
> Com os parâmetros `1/2` e `log 2`: `stopTime n (1/2) (log 2) = charge n` e
> `decideRaw f = faseDeRetorno (1/2) (log 2) f` [REAL]; e `faseDeRetorno β δ f = true ↔ SATcru f` para
> `0 < β ≤ 1/2` e `0 < δ` [REAL]. São igualdades de funções; o custo do avaliador não está tipado aqui [OPEN].

**def** `Fronteira418.memoriaDoTempo`

> A memória temporal da fórmula: `Z(t) = Σ_x exp (-t·custo(x))`.

```lean
noncomputable def memoriaDoTempo (f : FormulaCrua) (t : ℝ) : ℝ :=
  particao (custoCNF (paraCNF f)) t
```

**def** `Fronteira418.faseDeRetorno`

> A fase de retorno: ler a memória no tempo de parada e escrever `1 ≤ Z`.

```lean
noncomputable def faseDeRetorno (β δ : ℝ) (f : FormulaCrua) : Bool :=
  decide (1 ≤ memoriaDoTempo f (stopTime (nomesDaFita f) β δ))
```

**theorem** `Fronteira418.faseDeRetorno_eq_sat` (proof elided · prova elidida)

> O bit do retorno é exatamente o sentido da fórmula.

```lean
theorem faseDeRetorno_eq_sat {β δ : ℝ}
    (hβ0 : 0 < β) (hβhalf : β ≤ 1 / 2) (hδ : 0 < δ) (f : FormulaCrua) :
    faseDeRetorno β δ f = true ↔ SATcru f := …
```

**theorem** `Fronteira418.stopTime_eq_carga_inteira` (proof elided · prova elidida)

> A carga inteira é o `stopTime` com `β = 1/2` e `δ = log 2`.

```lean
theorem stopTime_eq_carga_inteira (n : ℕ) :
    stopTime n (1 / 2 : ℝ) (Real.log 2) = GoalPNP.ExactReturnInteger.charge n := …
```

**theorem** `Fronteira418.decideRaw_eq_faseDeRetorno` (proof elided · prova elidida)

> `decideRaw f = faseDeRetorno (1/2) (log 2) f`: igualdade de `Bool`, com os dois lados iguais ao bit de
> `SATcru f`.

```lean
theorem decideRaw_eq_faseDeRetorno (f : FormulaCrua) :
    GoalPNP.IntegralJonesSweep.decideRaw f =
      faseDeRetorno (1 / 2 : ℝ) (Real.log 2) f := …
```

### `TGLExt.Fronteira418.ReconhecedorPostoUm` · v421 · 3 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Fronteira418/ReconhecedorPostoUm.lean)

> # O contrato do reconhecedor sob a promessa de posto até um
>
> A promessa usa a contagem de Nomes de `paraCNF`; o contrato computacional usa a mesma codificação de
> `AFronteira`. Provado: `AFronteira → ∃ R, ReconhecedorPostoUmNaFita R ∧ ReconhecePostoUm R`, com
> `R = decideSAT` [REAL].

**def** `Fronteira418.ReconhecePostoUm`

> A correção semântica de um reconhecedor sob a promessa de no máximo um Nome.

```lean
def ReconhecePostoUm (R : FormulaCrua → Bool) : Prop :=
  ∀ f, nomes (paraCNF f) ≤ 1 → (R f = true ↔ SATcru f)
```

**def** `Fronteira418.ReconhecedorPostoUmNaFita`

> `R` é computada por uma TM2 em tempo polinomial na codificação de `AFronteira`, em toda fórmula, sem a
> promessa `nomes (paraCNF f) ≤ 1`.

```lean
def ReconhecedorPostoUmNaFita (R : FormulaCrua → Bool) : Prop :=
  Nonempty (Turing.TM2ComputableInPolyTime codificaSoFormula codificaSaida R)
```

**theorem** `Fronteira418.a_fronteira_da_o_reconhecedor_posto_um` (proof elided · prova elidida)

> A fronteira fornece o reconhecedor, inclusive sem usar a promessa.

```lean
theorem a_fronteira_da_o_reconhecedor_posto_um (h : AFronteira) :
    ∃ R, ReconhecedorPostoUmNaFita R ∧ ReconhecePostoUm R := …
```

### `TGLExt.HornDadasAsPassadas` · v421 · 29 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/HornDadasAsPassadas.lean)

> # Horn na fita, dadas as cinco passadas
>
> A propagação da unidade (`TGLExt.ABaseDeHorn`) escrita como composição de máquinas de fita.
> Cinco enunciados nomeiam as máquinas que faltam, cada uma de uma só passada sobre a fita:
>
> * `PassadaDaUnidade`: da fita da fórmula à palavra da primeira unidade positiva.
> * `PassadaDaMarca`: da palavra da unidade, `sep` e a fita da fórmula à fórmula marcada.
> * `PassadaDoFiltro`: da fórmula marcada à fita de `propagaCom o f`.
> * `PassadaDaVazia`: da fita da fórmula ao bit `!(temVazia f)`.
> * `PassadaDaClasse`: da fita da fórmula ao bit `eHornBit f`.
>
> Dadas as passadas, prova-se:
>
> * `o_passo_tem_maquina`: `propaga` tem TM2 polinomial, com a fita da fórmula nas duas pontas.
> * `os_passos_tem_maquina`: `f ↦ propaga^[|fita f| + 1] f` tem TM2 polinomial.
> * ★ `horn_na_fita`: `DecideNaFitaEm EHorn`.
> * ★ `as_setas_o_pombo_e_horn_numa_so_maquina`: `DecideNaFitaEm` da soma das três classes.
>
> Sem hipótese:
>
> * `propaga_eq_propagaCom`, `propagaCom_none`, `propagaCom_some`.
> * ★ `fora_das_setas_do_pombo_e_de_horn_e_a_fronteira`: decidir na fita fora das três classes é
>   `AFronteira`.
> * `horn_tem_clausula_de_tres_lados`: há fórmula de Horn que não é das setas nem do pombo.
>
> A propagação da unidade decide Horn em tempo linear [KNOWN: Dowling e Gallier, 1984]. As cinco
> passadas não estão construídas aqui: são hipóteses nomeadas dos teoremas que as usam. Horn na
> fita é resultado de classe: não prova nem refuta `AFronteira`, que segue [OPEN].
> Sem sorry, sem axiom.

**def** `TGLExt.HornDadasAsPassadas.caiOLado`

> [DEF] O lado cai: a unidade é `i` e o lado é `(i, false)`.

```lean
def caiOLado : Option ℕ → ℕ × Bool → Bool
  | none, _ => false
  | some i, p => decide (p = (i, false))
```

**def** `TGLExt.HornDadasAsPassadas.caiAClausula`

> [DEF] A cláusula cai: a unidade é `i` e a cláusula tem o lado `(i, true)`.

```lean
def caiAClausula : Option ℕ → List (ℕ × Bool) → Bool
  | none, _ => false
  | some i, C => decide ((i, true) ∈ C)
```

**def** `TGLExt.HornDadasAsPassadas.propagaCom`

> [DEF] O passo com a unidade dada: saem as cláusulas que caem; das outras saem os lados que
>     caem.

```lean
def propagaCom (o : Option ℕ) (f : FormulaCrua) : FormulaCrua :=
  (f.filter (fun C => !(caiAClausula o C))).map (fun C => C.filter (fun p => !(caiOLado o p)))
```

**theorem** `TGLExt.HornDadasAsPassadas.propagaCom_none` (proof elided · prova elidida)

> Sem unidade, o passo é a identidade.

```lean
theorem propagaCom_none (f : FormulaCrua) : propagaCom none f = f := …
```

**theorem** `TGLExt.HornDadasAsPassadas.propagaCom_some` (proof elided · prova elidida)

> Com a unidade `i`, o passo é `fixa i`.

```lean
theorem propagaCom_some (i : ℕ) (f : FormulaCrua) : propagaCom (some i) f = fixa i f := …
```

**theorem** `TGLExt.HornDadasAsPassadas.propaga_eq_propagaCom` (proof elided · prova elidida)

> O passo da propagação é o passo com a primeira unidade da fórmula.

```lean
theorem propaga_eq_propagaCom (f : FormulaCrua) : propaga f = propagaCom (unidade f) f := …
```

**def** `TGLExt.HornDadasAsPassadas.palavraDaUnidade`

> [DEF] A palavra da unidade: `tick^i` para a unidade `i`; `um` quando não há unidade.

```lean
def palavraDaUnidade : Option ℕ → List Simbolo
  | none => [Simbolo.um]
  | some i => List.replicate i Simbolo.tick
```

**def** `TGLExt.HornDadasAsPassadas.fitaDaMarca`

> [DEF] A fita da marca: a palavra da unidade, `sep` e a fita da fórmula.

```lean
def fitaDaMarca (p : Option ℕ × FormulaCrua) : List Simbolo :=
  palavraDaUnidade p.1 ++ Simbolo.sep :: codificaSoFormula p.2
```

**def** `TGLExt.HornDadasAsPassadas.cabecaMarcada`

> [DEF] A cabeça marcada de um lado: `zero` se o lado cai; senão `litT` ou `litF`.

```lean
def cabecaMarcada (o : Option ℕ) (p : ℕ × Bool) : Simbolo :=
  if caiOLado o p then Simbolo.zero else if p.2 then Simbolo.litT else Simbolo.litF
```

**def** `TGLExt.HornDadasAsPassadas.ladoMarcado`

> [DEF] O lado marcado: a cabeça marcada e os `tick` da letra.

```lean
def ladoMarcado (o : Option ℕ) (p : ℕ × Bool) : List Simbolo :=
  cabecaMarcada o p :: List.replicate p.1 Simbolo.tick
```

**def** `TGLExt.HornDadasAsPassadas.fimMarcado`

> [DEF] O fim marcado de uma cláusula: `um` se a cláusula cai; senão `fimC`.

```lean
def fimMarcado (o : Option ℕ) (C : List (ℕ × Bool)) : Simbolo :=
  if caiAClausula o C then Simbolo.um else Simbolo.fimC
```

**def** `TGLExt.HornDadasAsPassadas.clausulaMarcada`

> [DEF] A cláusula marcada: o fim marcado na frente e os lados marcados de trás para a frente.

```lean
def clausulaMarcada (o : Option ℕ) (C : List (ℕ × Bool)) : List Simbolo :=
  fimMarcado o C :: C.reverse.flatMap (ladoMarcado o)
```

**def** `TGLExt.HornDadasAsPassadas.formulaMarcada`

> [DEF] A fórmula marcada: `sep`, `fimF` e as cláusulas marcadas de trás para a frente.

```lean
def formulaMarcada (p : Option ℕ × FormulaCrua) : List Simbolo :=
  Simbolo.sep :: Simbolo.fimF :: p.2.reverse.flatMap (clausulaMarcada p.1)
```

**def** `TGLExt.HornDadasAsPassadas.PassadaDaUnidade`

> [DEF] A passada da unidade: TM2 polinomial da fita da fórmula à palavra da primeira unidade
>     positiva.

```lean
def PassadaDaUnidade : Prop :=
  Nonempty (TM2ComputableInPolyTime codificaSoFormula id
    (fun f : FormulaCrua => palavraDaUnidade (unidade f)))
```

**def** `TGLExt.HornDadasAsPassadas.PassadaDaMarca`

> [DEF] A passada da marca: TM2 polinomial da fita da marca à fórmula marcada.

```lean
def PassadaDaMarca : Prop :=
  Nonempty (TM2ComputableInPolyTime fitaDaMarca id formulaMarcada)
```

**def** `TGLExt.HornDadasAsPassadas.PassadaDoFiltro`

> [DEF] A passada do filtro: TM2 polinomial da fórmula marcada à fita de `propagaCom o f`.

```lean
def PassadaDoFiltro : Prop :=
  Nonempty (TM2ComputableInPolyTime formulaMarcada codificaSoFormula
    (fun p : Option ℕ × FormulaCrua => propagaCom p.1 p.2))
```

**def** `TGLExt.HornDadasAsPassadas.PassadaDaVazia`

> [DEF] A passada da vazia: TM2 polinomial da fita da fórmula ao bit `!(temVazia f)`.

```lean
def PassadaDaVazia : Prop :=
  Nonempty (TM2ComputableInPolyTime codificaSoFormula codificaSaida
    (fun f : FormulaCrua => !(temVazia f)))
```

**def** `TGLExt.HornDadasAsPassadas.PassadaDaClasse`

> [DEF] A passada da classe: TM2 polinomial da fita da fórmula ao bit `eHornBit f`.

```lean
def PassadaDaClasse : Prop :=
  Nonempty (TM2ComputableInPolyTime codificaSoFormula codificaSaida eHornBit)
```

**theorem** `TGLExt.HornDadasAsPassadas.o_passo_tem_maquina` (proof elided · prova elidida)

> Dadas as três passadas do passo, `propaga` tem TM2 polinomial com a fita da fórmula nas duas
>     pontas.

```lean
theorem o_passo_tem_maquina (hU : PassadaDaUnidade) (hM : PassadaDaMarca)
    (hF : PassadaDoFiltro) :
    Nonempty (TM2ComputableInPolyTime codificaSoFormula codificaSoFormula propaga) := …
```

**theorem** `TGLExt.HornDadasAsPassadas.os_passos_tem_maquina` (proof elided · prova elidida)

> Dadas as três passadas do passo, `f ↦ propaga^[|fita f| + 1] f` tem TM2 polinomial.

```lean
theorem os_passos_tem_maquina (hU : PassadaDaUnidade) (hM : PassadaDaMarca)
    (hF : PassadaDoFiltro) :
    Nonempty (TM2ComputableInPolyTime codificaSoFormula codificaSoFormula
      (fun f : FormulaCrua => propaga^[(codificaSoFormula f).length + 1] f)) := …
```

**theorem** `TGLExt.HornDadasAsPassadas.o_decisor_de_horn_tem_maquina` (proof elided · prova elidida)

> Dadas as quatro passadas, o decisor de Horn com `|fita f| + 1` passos tem TM2 polinomial.

```lean
theorem o_decisor_de_horn_tem_maquina (hU : PassadaDaUnidade) (hM : PassadaDaMarca)
    (hF : PassadaDoFiltro) (hV : PassadaDaVazia) :
    Nonempty (TM2ComputableInPolyTime codificaSoFormula codificaSaida
      (fun f : FormulaCrua => decideHornCom ((codificaSoFormula f).length + 1) f)) := …
```

**theorem** `TGLExt.HornDadasAsPassadas.o_decisor_de_horn_acerta` (proof elided · prova elidida)

> O decisor de Horn com `|fita f| + 1` passos escreve o bit SAT em toda fórmula de Horn.

```lean
theorem o_decisor_de_horn_acerta {f : FormulaCrua} (hH : EHorn f) :
    decideHornCom ((codificaSoFormula f).length + 1) f = decideSAT f := …
```

**theorem** `TGLExt.HornDadasAsPassadas.horn_na_fita` (proof elided · prova elidida)

> ★ HORN NA FITA: dadas as quatro passadas, uma TM2 polinomial, recebendo só a fórmula, escreve
>     o bit SAT certo em toda fórmula de Horn.

```lean
theorem horn_na_fita (hU : PassadaDaUnidade) (hM : PassadaDaMarca) (hF : PassadaDoFiltro)
    (hV : PassadaDaVazia) : DecideNaFitaEm EHorn := …
```

**theorem** `TGLExt.HornDadasAsPassadas.as_setas_o_pombo_e_horn_numa_so_maquina` (proof elided · prova elidida)

> ★ AS SETAS, O POMBO E HORN NUMA SÓ MÁQUINA: dadas as cinco passadas, uma TM2 polinomial,
>     recebendo só a fórmula, escreve o bit SAT certo em toda fórmula das setas, do pombo canônico
>     ou de Horn.

```lean
theorem as_setas_o_pombo_e_horn_numa_so_maquina (hU : PassadaDaUnidade) (hM : PassadaDaMarca)
    (hF : PassadaDoFiltro) (hV : PassadaDaVazia) (hC : PassadaDaClasse) :
    DecideNaFitaEm (fun f => AsSetas f ∨ OPombo f ∨ EHorn f) := …
```

**def** `TGLExt.HornDadasAsPassadas.tautologiaForaDasTres`

> [DEF] A cláusula `x₀ ∨ x₁ ∨ ¬x₀`: tautológica, de três lados, com dois lados positivos.

```lean
def tautologiaForaDasTres : List (ℕ × Bool) := [(0, true), (1, true), (0, false)]
```

**theorem** `TGLExt.HornDadasAsPassadas.tautologiaForaDasTres_tautologica` (proof elided · prova elidida)

> A cláusula `x₀ ∨ x₁ ∨ ¬x₀` é tautológica.

```lean
theorem tautologiaForaDasTres_tautologica : Tautologica tautologiaForaDasTres := …
```

**theorem** `TGLExt.HornDadasAsPassadas.as_tres_classes_perdem_a_tautologia` (proof elided · prova elidida)

> Nenhuma fórmula começada por `x₀ ∨ x₁ ∨ ¬x₀` é das setas, do pombo canônico ou de Horn.

```lean
theorem as_tres_classes_perdem_a_tautologia (f : FormulaCrua) :
    ¬ (AsSetas (tautologiaForaDasTres :: f) ∨ OPombo (tautologiaForaDasTres :: f) ∨
      EHorn (tautologiaForaDasTres :: f)) := …
```

**theorem** `TGLExt.HornDadasAsPassadas.fora_das_setas_do_pombo_e_de_horn_e_a_fronteira` (proof elided · prova elidida)

> ★ FORA DAS SETAS, DO POMBO E DE HORN É A FRONTEIRA: uma TM2 polinomial que escreva o bit SAT
>     certo em toda fórmula fora das três classes existe se e só se `AFronteira`.

```lean
theorem fora_das_setas_do_pombo_e_de_horn_e_a_fronteira :
    AFronteiraForaDe (fun f => AsSetas f ∨ OPombo f ∨ EHorn f) ↔ AFronteira := …
```

**theorem** `TGLExt.HornDadasAsPassadas.horn_tem_clausula_de_tres_lados` (proof elided · prova elidida)

> Há fórmula de Horn que não é das setas nem do pombo canônico: `¬x₀ ∨ ¬x₁ ∨ ¬x₂`.

```lean
theorem horn_tem_clausula_de_tres_lados :
    EHorn [[(0, false), (1, false), (2, false)]] ∧
      ¬ AsSetas [[(0, false), (1, false), (2, false)]] ∧
      ¬ OPombo [[(0, false), (1, false), (2, false)]] := …
```

### `TGLExt.HornNaFita` · v421 · 3 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/HornNaFita.lean)

> # Horn decidido na fita
>
> As cinco passadas, cada uma com cota linear de passos, instanciam `o_passo_tem_maquina`,
> `horn_na_fita` e `as_setas_o_pombo_e_horn_numa_so_maquina` de `HornDadasAsPassadas`:
>
> * `o_passo_de_horn_tem_maquina`: o passo `propaga` tem TM2 de tempo polinomial sobre a fita da
>   fórmula.
> * `horn_na_maquina_padrao`: `DecideNaFitaEm EHorn`: uma TM2 de tempo polinomial, recebendo só a
>   fórmula, escreve o bit de SAT em toda fórmula de Horn.
> * `as_tres_classes_numa_so_maquina`: o mesmo para a união das cláusulas de até dois lados, do
>   pombo canônico e de Horn.
>
> [KNOWN: Dowling e Gallier, 1984: Horn é decidível em tempo linear.] É um resultado de classe:
> fora das três classes, decidir na fita é `AFronteira`
> (`fora_das_setas_do_pombo_e_de_horn_e_a_fronteira`), que segue [OPEN].

**theorem** `TGLExt.HornNaFita.o_passo_de_horn_tem_maquina` (proof elided · prova elidida)

> O passo de propagação tem uma TM2 polinomial sobre a fita canônica da fórmula.

```lean
theorem o_passo_de_horn_tem_maquina :
    Nonempty (TM2ComputableInPolyTime codificaSoFormula codificaSoFormula propaga) := …
```

**theorem** `TGLExt.HornNaFita.horn_na_maquina_padrao` (proof elided · prova elidida)

> Horn é decidido na fita por uma TM2 polinomial.

```lean
theorem horn_na_maquina_padrao : DecideNaFitaEm EHorn := …
```

**theorem** `TGLExt.HornNaFita.as_tres_classes_numa_so_maquina` (proof elided · prova elidida)

> As setas, o pombo canônico e Horn são decididos conjuntamente por uma TM2 polinomial.

```lean
theorem as_tres_classes_numa_so_maquina :
    DecideNaFitaEm (fun f => AsSetas f ∨ OPombo f ∨ EHorn f) := …
```

### `TGLExt.IteracaoComEstado` · v421 · 6 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/IteracaoComEstado.lean)

> # Iteração com estado, parada e combustível
>
> Especificação funcional mínima de um laço com estado, parada e combustível, sem a
> autorredução SAT.  Não é uma TM2: a ligação ao controlador `Fronteira418.machine` não está
> aqui [OPEN].  `none` diz só que o combustível acabou antes de `done` (não distingue laço
> infinito de combustível curto); o custo é funcional (`custo : σ → ℕ`); a contagem em
> passos de uma máquina de fita não está aqui [OPEN].

**inductive** `TGLExt.IteracaoComEstado.ResultadoRodada`

> Uma iteração devolve o estado final ou o estado que deve ser realimentado.

```lean
inductive ResultadoRodada (σ : Type) where
  | done : σ → ResultadoRodada σ
  | more : σ → ResultadoRodada σ
```

**def** `TGLExt.IteracaoComEstado.executaAte`

> Executa até encontrar `done`; esgotar o combustível produz `none`.

```lean
def executaAte {σ : Type} (rodada : σ → ResultadoRodada σ) : ℕ → σ → Option σ
  | 0, _ => none
  | fuel + 1, s =>
      match rodada s with
      | .done fim => some fim
      | .more proximo => executaAte rodada fuel proximo
```

**theorem** `TGLExt.IteracaoComEstado.executaAte_monotono` (proof elided · prova elidida)

> Mais combustível preserva qualquer execução que já terminou.

```lean
theorem executaAte_monotono {σ : Type} (rodada : σ → ResultadoRodada σ)
    {fuel fuel' : ℕ} {s fim : σ} (hg : fuel ≤ fuel')
    (h : executaAte rodada fuel s = some fim) : executaAte rodada fuel' s = some fim := …
```

**theorem** `TGLExt.IteracaoComEstado.executaAte_done` (proof elided · prova elidida)

> Uma iteração já pronta produz o estado atual sem consultar o restante do laço.

```lean
theorem executaAte_done {σ : Type} (rodada : σ → ResultadoRodada σ)
    (fuel : ℕ) (s fim : σ) (h : rodada s = .done fim) :
    executaAte rodada (fuel + 1) s = some fim := …
```

**def** `TGLExt.IteracaoComEstado.custoExecuta`

> Custo cobrado: uma unidade de inspeção mais o custo da iteração em cada estado.

```lean
def custoExecuta {σ : Type} (rodada : σ → ResultadoRodada σ) (custo : σ → ℕ) :
    ℕ → σ → ℕ
  | 0, _ => 1
  | fuel + 1, s =>
      match rodada s with
      | .done _ => custo s + 1
      | .more proximo => custo s + 1 + custoExecuta rodada custo fuel proximo
```

**theorem** `TGLExt.IteracaoComEstado.custoExecuta_le` (proof elided · prova elidida)

> Se todo estado custa no máximo `C` (hipótese uniforme `hC`), a execução inteira custa no
> máximo `(fuel+1)(C+1)`: linear no combustível dado.

```lean
theorem custoExecuta_le {σ : Type} (rodada : σ → ResultadoRodada σ) (custo : σ → ℕ)
    (C : ℕ) (hC : ∀ s, custo s ≤ C) : ∀ (fuel : ℕ) (s : σ),
      custoExecuta rodada custo fuel s ≤ (fuel + 1) * (C + 1) := …
```

### `TGLExt.OAtalhoDoPomboNaoMoveAFronteira` · v421 · 26 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OAtalhoDoPomboNaoMoveAFronteira.lean)

> # O atalho do pombo não move a fronteira
>
> O reconhecedor `reconhecePomboUniforme` de `TGLExt.PomboBinarioNaFita` lê `k` da primeira cláusula, compara a
> fita com o pombo binário cru `pomboCruo k` sob um orçamento quadrático e, se reconhece, escreve `false`; fora do
> atalho, `decideComPomboUniforme` devolve o bit abstrato `decideSAT`. O resto, o *fallback*, é medido por
> `AFronteiraForaDe S`: uma máquina TM2 polinomial em toda entrada, que acerta o bit SAT fora de `S`.
>
> Este módulo prova, sem hipótese, que esse resto é a fronteira inteira.
>
> * A **fuga** escreve à frente da fórmula a cláusula sempre verdadeira `x₀ ∨ ¬x₀ ∨ ¬x₀`: preserva o bit SAT
>   (`decideSAT_fuga`) e é uma máquina TM2 de um passo (`escritorDaFuga`).
> * `AFronteiraForaDe S`: uma máquina TM2 polinomial que acerta o bit SAT em toda fórmula fora de `S`.
> * ★ `a_fronteira_fora_do_atalho_por_fuga`: se uma redução polinomial que preserva SAT foge de `S`, então
>   `AFronteiraForaDe S ↔ AFronteira`.
> * ★ `nenhum_atalho_de_clausulas_pares_move_a_fronteira`: todo atalho que só aceita fórmulas de cláusulas de
>   comprimento par deixa a fronteira intacta (a fuga tem comprimento 3).
> * ★ `o_atalho_do_pombo_nao_move_a_fronteira`: o reconhecedor `reconhecePomboUniforme` é desse tipo (toda cláusula do
>   pombo tem `2k` literais).
> * ★ `nenhum_reconhecedor_das_variantes_do_pombo_move_a_fronteira`: o mesmo para todo atalho que só aceite
>   variantes do pombo: as cláusulas de `pomboCruo k` em qualquer ordem, cada literal levado por um mapa qualquer
>   `r : ℕ × Bool → ℕ × Bool` (o que inclui renomear letras e trocar polaridades) e os literais de cada cláusula
>   em qualquer ordem; a prova usa só que toda cláusula tem comprimento par.
>
> Leitura: para todo atalho `S` de cláusulas pares, `AFronteiraForaDe S ↔ AFronteira`; a correção e o orçamento
> do reconhecedor estão em `TGLExt.PomboBinarioNaFita`.
> Não é cota inferior de SAT; não prova nem refuta `AFronteira`. Estatuto da fronteira: [OPEN].

**def** `TGLExt.OAtalhoDoPomboNaoMoveAFronteira.clausulaDaFuga`

> [DEF] A cláusula da fuga, `x₀ ∨ ¬x₀ ∨ ¬x₀`: sempre verdadeira, de comprimento ímpar.

```lean
def clausulaDaFuga : List (ℕ × Bool) := [(0, true), (0, false), (0, false)]
```

**def** `TGLExt.OAtalhoDoPomboNaoMoveAFronteira.fuga`

> [DEF] A fuga: escrever a cláusula sempre verdadeira à frente da fórmula.

```lean
def fuga (f : FormulaCrua) : FormulaCrua := clausulaDaFuga :: f
```

**theorem** `TGLExt.OAtalhoDoPomboNaoMoveAFronteira.clausulaDaFuga_length` (proof elided · prova elidida)

```lean
theorem clausulaDaFuga_length : clausulaDaFuga.length = 3 := …
```

**theorem** `TGLExt.OAtalhoDoPomboNaoMoveAFronteira.satcru_fuga` (proof elided · prova elidida)

> A fuga não muda quem tem Nome.

```lean
theorem satcru_fuga (f : FormulaCrua) : SATcru (fuga f) ↔ SATcru f := …
```

**theorem** `TGLExt.OAtalhoDoPomboNaoMoveAFronteira.decideSAT_fuga` (proof elided · prova elidida)

> A fuga preserva o bit SAT.

```lean
theorem decideSAT_fuga (f : FormulaCrua) : decideSAT (fuga f) = decideSAT f := …
```

**theorem** `TGLExt.OAtalhoDoPomboNaoMoveAFronteira.codificaSoFormula_fuga` (proof elided · prova elidida)

> Na fita, a fuga é escrever quatro letras à frente.

```lean
theorem codificaSoFormula_fuga (f : FormulaCrua) :
    codificaSoFormula (fuga f) =
      Simbolo.litT :: Simbolo.litF :: Simbolo.litF :: Simbolo.fimC :: codificaSoFormula f := …
```

**def** `TGLExt.OAtalhoDoPomboNaoMoveAFronteira.maquinaDaFuga`

> Entrada e saída na mesma pilha; um comando empilha as quatro letras da cláusula da fuga.

```lean
def maquinaDaFuga : FinTM2 where
  K := Unit
  k₀ := ()
  k₁ := ()
  Γ := fun _ => Simbolo
  Γk₀Fin := inferInstanceAs (Fintype Simbolo)
  σ := Unit
  initialState := ()
  Λ := Unit
  main := ()
  m _ := .push () (fun _ => .fimC) (.push () (fun _ => .litF)
    (.push () (fun _ => .litF) (.push () (fun _ => .litT) .halt)))
```

**def** `TGLExt.OAtalhoDoPomboNaoMoveAFronteira.maquinaDaFuga_run`

```lean
def maquinaDaFuga_run (w : List Simbolo) :
    TM2OutputsInTime maquinaDaFuga w
      (some (.litT :: .litF :: .litF :: .fimC :: w)) 1 := by
  refine ⟨⟨1, ?_⟩, le_rfl⟩
  change some (TM2.stepAux (maquinaDaFuga.m ()) () (initList maquinaDaFuga w).stk) =
    some (haltList maquinaDaFuga (.litT :: .litF :: .litF :: .fimC :: w))
  apply congrArg some
  apply (TM2.Cfg.mk.injEq ..).mpr
  refine ⟨rfl, rfl, funext ?_⟩
  intro k
  cases k
  rfl
```

**def** `TGLExt.OAtalhoDoPomboNaoMoveAFronteira.escritorDaFuga`

> A fuga na fita, em tempo constante (um passo).

```lean
noncomputable def escritorDaFuga :
    TM2ComputableInPolyTime codificaSoFormula codificaSoFormula fuga where
  tm := maquinaDaFuga
  inputAlphabet := Equiv.refl _
  outputAlphabet := Equiv.refl _
  time := 1
  outputsFun := by
    intro f
    change TM2OutputsInTime maquinaDaFuga ((codificaSoFormula f).map id)
      (some ((Simbolo.litT :: .litF :: .litF :: .fimC :: codificaSoFormula f).map id)) _
    simp only [List.map_id_fun, Polynomial.eval_one]
    exact maquinaDaFuga_run (codificaSoFormula f)
```

**def** `TGLExt.OAtalhoDoPomboNaoMoveAFronteira.AFronteiraForaDe`

> [DEF] A fronteira fora do atalho `S`: uma máquina TM2 do Mathlib, polinomial, que escreve o bit SAT certo em
> toda fórmula fora de `S` (dentro de `S` pode escrever qualquer coisa: lá o atalho responde).

```lean
def AFronteiraForaDe (S : FormulaCrua → Prop) : Prop :=
  ∃ g : FormulaCrua → Bool, (∀ f, ¬ S f → g f = decideSAT f) ∧
    Nonempty (TM2ComputableInPolyTime codificaSoFormula codificaSaida g)
```

**theorem** `TGLExt.OAtalhoDoPomboNaoMoveAFronteira.a_fronteira_fora_de_qualquer_atalho` (proof elided · prova elidida)

> A fronteira inteira dá a fronteira fora de qualquer atalho.

```lean
theorem a_fronteira_fora_de_qualquer_atalho (S : FormulaCrua → Prop) :
    AFronteira → AFronteiraForaDe S := …
```

**theorem** `TGLExt.OAtalhoDoPomboNaoMoveAFronteira.a_fronteira_fora_do_atalho_por_fuga` (proof elided · prova elidida)

> ★ **A FUGA DEVOLVE A FRONTEIRA**: se uma redução TM2 polinomial que preserva o bit SAT nunca cai no atalho
> `S`, decidir fora de `S` já é decidir tudo: `AFronteiraForaDe S ↔ AFronteira`.

```lean
theorem a_fronteira_fora_do_atalho_por_fuga (S : FormulaCrua → Prop) (ρ : FormulaCrua → FormulaCrua)
    (hρ : TM2ComputableInPolyTime codificaSoFormula codificaSoFormula ρ)
    (hsat : ∀ f, decideSAT (ρ f) = decideSAT f) (hfora : ∀ f, ¬ S (ρ f)) :
    AFronteiraForaDe S ↔ AFronteira := …
```

**theorem** `TGLExt.OAtalhoDoPomboNaoMoveAFronteira.a_fronteira_fora_do_atalho` (proof elided · prova elidida)

> ★ Todo atalho que nunca aceita uma fórmula começada pela cláusula da fuga deixa a fronteira intacta.

```lean
theorem a_fronteira_fora_do_atalho (S : FormulaCrua → Prop) (hS : ∀ f, ¬ S (fuga f)) :
    AFronteiraForaDe S ↔ AFronteira := …
```

**def** `TGLExt.OAtalhoDoPomboNaoMoveAFronteira.AtalhoDeClausulasPares`

> [DEF] Um atalho de cláusulas pares: toda fórmula que ele aceita tem só cláusulas de comprimento par.

```lean
def AtalhoDeClausulasPares (S : FormulaCrua → Prop) : Prop :=
  ∀ f, S f → ∀ C ∈ f, C.length % 2 = 0
```

**theorem** `TGLExt.OAtalhoDoPomboNaoMoveAFronteira.a_fuga_escapa_das_clausulas_pares` (proof elided · prova elidida)

> A fuga escapa de todo atalho de cláusulas pares: a cláusula da fuga tem três literais.

```lean
theorem a_fuga_escapa_das_clausulas_pares {S : FormulaCrua → Prop}
    (hS : AtalhoDeClausulasPares S) (f : FormulaCrua) : ¬ S (fuga f) := …
```

**theorem** `TGLExt.OAtalhoDoPomboNaoMoveAFronteira.nenhum_atalho_de_clausulas_pares_move_a_fronteira` (proof elided · prova elidida)

> ★ **NENHUM ATALHO DE CLÁUSULAS PARES MOVE A FRONTEIRA.**

```lean
theorem nenhum_atalho_de_clausulas_pares_move_a_fronteira {S : FormulaCrua → Prop}
    (hS : AtalhoDeClausulasPares S) : AFronteiraForaDe S ↔ AFronteira := …
```

**theorem** `TGLExt.OAtalhoDoPomboNaoMoveAFronteira.AtalhoDeClausulasPares.uniao` (proof elided · prova elidida)

> A união de dois atalhos de cláusulas pares é um atalho de cláusulas pares: juntar famílias não muda nada.

```lean
theorem AtalhoDeClausulasPares.uniao {S T : FormulaCrua → Prop}
    (hS : AtalhoDeClausulasPares S) (hT : AtalhoDeClausulasPares T) :
    AtalhoDeClausulasPares (fun f => S f ∨ T f) := …
```

**theorem** `TGLExt.OAtalhoDoPomboNaoMoveAFronteira.o_atalho_do_pombo_tem_clausulas_pares` (proof elided · prova elidida)

> O atalho `reconhecePomboUniforme` só aceita o pombo cru, e toda cláusula do pombo tem `2k` literais.

```lean
theorem o_atalho_do_pombo_tem_clausulas_pares :
    AtalhoDeClausulasPares (fun f => reconhecePomboUniforme f = some true) := …
```

**theorem** `TGLExt.OAtalhoDoPomboNaoMoveAFronteira.o_atalho_do_pombo_nao_move_a_fronteira` (proof elided · prova elidida)

> ★ **O ATALHO DO POMBO NÃO MOVE A FRONTEIRA**: há uma máquina TM2 polinomial em toda
> entrada que acerta o bit SAT fora do que `reconhecePomboUniforme` aceita se e somente se `AFronteira`.

```lean
theorem o_atalho_do_pombo_nao_move_a_fronteira :
    AFronteiraForaDe (fun f => reconhecePomboUniforme f = some true) ↔ AFronteira := …
```

**theorem** `TGLExt.OAtalhoDoPomboNaoMoveAFronteira.o_atalho_nao_ve_o_pombo_com_fuga` (proof elided · prova elidida)

> O atalho não vê o pombo com a fuga à frente, que continua sem Nome: o *fallback* recebe pombos.

```lean
theorem o_atalho_nao_ve_o_pombo_com_fuga (k : ℕ) :
    reconhecePomboUniforme (fuga (pomboCruo k)) ≠ some true ∧
      decideSAT (fuga (pomboCruo k)) = false := …
```

**def** `TGLExt.OAtalhoDoPomboNaoMoveAFronteira.VarianteDoPombo`

> [DEF] Uma variante do pombo: as cláusulas de `pomboCruo k` em qualquer ordem, cada literal levado por um mapa
> qualquer `r` (renomeação das letras e troca de polaridades) e os literais de cada cláusula em qualquer ordem.

```lean
def VarianteDoPombo (f : FormulaCrua) : Prop :=
  ∃ (k : ℕ) (r : ℕ × Bool → ℕ × Bool) (g : FormulaCrua),
    g.Perm (pomboCruo k) ∧ List.Forall₂ (fun C D => C.Perm (D.map r)) f g
```

**theorem** `TGLExt.OAtalhoDoPomboNaoMoveAFronteira.forall₂_perm_map_id` (proof elided · prova elidida)

> Toda fórmula está, cláusula a cláusula, na relação da variante consigo mesma (mapa identidade).

```lean
theorem forall₂_perm_map_id (l : FormulaCrua) :
    List.Forall₂ (fun C D => C.Perm (D.map id)) l l := …
```

**theorem** `TGLExt.OAtalhoDoPomboNaoMoveAFronteira.pomboCruo_variante` (proof elided · prova elidida)

> O pombo cru é variante de si mesmo.

```lean
theorem pomboCruo_variante (k : ℕ) : VarianteDoPombo (pomboCruo k) := …
```

**theorem** `TGLExt.OAtalhoDoPomboNaoMoveAFronteira.existe_par_de_forall₂` (proof elided · prova elidida)

> Num `Forall₂`, todo membro da esquerda tem um par na direita.

```lean
theorem existe_par_de_forall₂ {α β : Type} {R : α → β → Prop} {l₁ : List α} {l₂ : List β}
    (h : List.Forall₂ R l₁ l₂) : ∀ a ∈ l₁, ∃ b ∈ l₂, R a b := …
```

**theorem** `TGLExt.OAtalhoDoPomboNaoMoveAFronteira.as_variantes_do_pombo_tem_clausulas_pares` (proof elided · prova elidida)

> Toda variante do pombo tem só cláusulas de comprimento `2k`.

```lean
theorem as_variantes_do_pombo_tem_clausulas_pares : AtalhoDeClausulasPares VarianteDoPombo := …
```

**theorem** `TGLExt.OAtalhoDoPomboNaoMoveAFronteira.nenhum_reconhecedor_das_variantes_do_pombo_move_a_fronteira` (proof elided · prova elidida)

> ★ **NENHUM RECONHECEDOR DAS VARIANTES DO POMBO MOVE A FRONTEIRA**: qualquer atalho que só aceite variantes do
> pombo (`VarianteDoPombo`: qualquer mapa dos literais, qualquer ordem) deixa para o *fallback* exatamente `AFronteira`.

```lean
theorem nenhum_reconhecedor_das_variantes_do_pombo_move_a_fronteira (S : FormulaCrua → Prop)
    (hS : ∀ f, S f → VarianteDoPombo f) : AFronteiraForaDe S ↔ AFronteira := …
```

### `TGLExt.OAtalhoNaFita` · v421 · 41 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OAtalhoNaFita.lean)

> # O atalho na fita: as setas e o pombo numa só máquina, e a parede da tautologia à frente
>
> O reconhecedor do pombo (`TGLExt.OReconhecedorDoPomboNaFita`) é uma TM2 de tempo polinomial que,
> recebendo só a fórmula, diz se ela é literalmente `pomboCruo k`. `TGLExt.OLacoDoPomboDadoOPasso`
> tem máquinas gerais: a escolha por um sinal (`a_escolha_tem_maquina`), a palavra constante
> (`a_constante_tem_maquina`), a concatenação de mesma entrada (`junta`) e as trocas entre bit e sinal
> (`corpoDoSinal`, `corpoDoBit`). Com elas este módulo prova, sem hipótese:
>
> ## Teoremas positivos
>
> * ★ `o_corte_na_fita`: dadas as TM2 polinomiais de `r`, `d₁` e `d₂` (entrada `codificaSoFormula`,
>   saída `codificaSaida`), a função `escolhePeloCorte r d₁ d₂` (`d₁` onde `r` aceita, `d₂` fora) tem TM2
>   polinomial. ★ `o_atalho_na_fita`: o mesmo com a resposta fixa `b` onde `r` aceita.
> * ★ `toda_familia_reconhecivel_soma`: as classes de fórmulas em que alguma TM2 polinomial escreve o
>   bit SAT certo (`DecideNaFitaEm`) ficam fechadas por somar uma família reconhecível na fita de
>   resposta fixa. ★ `o_pombo_soma_a_toda_classe`: o pombo canônico soma a toda classe decidida.
> * ★ `as_setas_e_o_pombo_numa_so_maquina`: uma só TM2 polinomial, `decideSetasEPombo`, escreve o bit
>   SAT certo em toda fórmula de cláusulas de até dois lados (a máquina das setas,
>   `TGLExt.AMaquinaDasSetas`) e em todo `pomboCruo k` (o reconhecedor do pombo).
>   ★ `a_soma_e_maior_que_as_partes`: há fórmula das setas que não é do pombo, e pombo que não é das
>   setas.
>
> ## Paredes
>
> * ★ `a_fronteira_se_cola_no_corte`: para todo corte `r` com TM2 polinomial,
>   `AFronteira ↔ DecideNaFitaEm {r = true} ∧ DecideNaFitaEm {r = false}`: a fronteira se reparte
>   em todo corte reconhecível, e as duas metades juntas são ela inteira.
> * ★ `todo_atalho_que_perde_uma_tautologia_nao_move_a_fronteira`: se o atalho `S` não aceita nenhuma
>   fórmula começada por uma cláusula tautológica fixa `T` (uma letra com os dois sinais), decidir
>   fora de `S` é `AFronteira`. A cláusula `T` à frente é uma TM2 polinomial (`junta` da constante
>   com a cópia da fita) e não muda o bit SAT. Contém a fuga de três lados de
>   `TGLExt.OAtalhoDoPomboNaoMoveAFronteira` e a fuga larga da escolha da ordem.
> * ★ `nenhum_atalho_que_perde_um_comprimento_move_a_fronteira`: se nenhuma fórmula aceita tem
>   cláusula de `n ≥ 2` lados, o resto é `AFronteira`.
> * ★ `fora_das_setas_e_do_pombo_e_a_fronteira`: decidir na fita fora das setas e do pombo é
>   exatamente `AFronteira` (nenhuma das duas famílias tem cláusula de três lados).
> * ★ `o_resto_do_atalho_e_a_fronteira`: o decisor com o atalho do pombo e um resto `g` com TM2
>   polinomial acerta toda fórmula se e só se `AFronteira`.
>
> Em síntese: a classe decidida na fita cresce por somas de famílias reconhecíveis de resposta fixa,
> sem hipótese a mais; decidir fora de toda soma que perde um comprimento de cláusula `n ≥ 2`
> equivale a `AFronteira`. Não é cota inferior de SAT; não prova nem refuta `AFronteira`: [OPEN].
> Sem sorry, se …

**theorem** `TGLExt.OAtalhoNaFita.bit_do_sinal` (proof elided · prova elidida)

> O bit do sinal de `c` é `c`.

```lean
theorem bit_do_sinal (c : Bool) : bitDoSinal (sinal c) = [c] := …
```

**theorem** `TGLExt.OAtalhoNaFita.o_sinal_de_uma_decisao` (proof elided · prova elidida)

> O bit de uma máquina de decisão, escrito como sinal da casa (`um` ou `zero`).

```lean
theorem o_sinal_de_uma_decisao {r : FormulaCrua → Bool}
    (R : TM2ComputableInPolyTime codificaSoFormula codificaSaida r) :
    Nonempty (TM2ComputableInPolyTime codificaSoFormula id (fun f => [sinal (r f)])) := …
```

**theorem** `TGLExt.OAtalhoNaFita.o_bit_da_escolha` (proof elided · prova elidida)

> Da escolha entre dois sinais de volta ao bit: `if r f then d₁ f else d₂ f`.

```lean
theorem o_bit_da_escolha {r d₁ d₂ : FormulaCrua → Bool}
    (SR : TM2ComputableInPolyTime codificaSoFormula id (fun f => [sinal (r f)]))
    (S₁ : TM2ComputableInPolyTime codificaSoFormula id (fun f => [sinal (d₁ f)]))
    (S₂ : TM2ComputableInPolyTime codificaSoFormula id (fun f => [sinal (d₂ f)])) :
    Nonempty (TM2ComputableInPolyTime codificaSoFormula codificaSaida
      (fun f => if r f then d₁ f else d₂ f)) := …
```

**def** `TGLExt.OAtalhoNaFita.escolhePeloCorte`

> [DEF] A escolha pelo corte `r`: `d₁` onde `r` aceita, `d₂` fora.

```lean
def escolhePeloCorte (r d₁ d₂ : FormulaCrua → Bool) (f : FormulaCrua) : Bool :=
  if r f then d₁ f else d₂ f
```

**def** `TGLExt.OAtalhoNaFita.comAtalho`

> [DEF] O decisor com atalho: a resposta fixa `b` onde o reconhecedor `r` aceita, o bit `g` fora.

```lean
def comAtalho (r : FormulaCrua → Bool) (b : Bool) (g : FormulaCrua → Bool) (f : FormulaCrua) : Bool :=
  if r f then b else g f
```

**theorem** `TGLExt.OAtalhoNaFita.o_corte_na_fita` (proof elided · prova elidida)

> ★ **O CORTE NA FITA**: três TM2 polinomiais com a fórmula na entrada (o corte `r` e os dois
> lados `d₁`, `d₂`) dão a TM2 polinomial de `escolhePeloCorte r d₁ d₂`.

```lean
theorem o_corte_na_fita {r d₁ d₂ : FormulaCrua → Bool}
    (R : TM2ComputableInPolyTime codificaSoFormula codificaSaida r)
    (D₁ : TM2ComputableInPolyTime codificaSoFormula codificaSaida d₁)
    (D₂ : TM2ComputableInPolyTime codificaSoFormula codificaSaida d₂) :
    Nonempty (TM2ComputableInPolyTime codificaSoFormula codificaSaida (escolhePeloCorte r d₁ d₂)) := …
```

**theorem** `TGLExt.OAtalhoNaFita.o_atalho_na_fita` (proof elided · prova elidida)

> ★ **O ATALHO NA FITA**: a TM2 polinomial de um reconhecedor `r` e a de um bit `g` dão a TM2
> polinomial de `comAtalho r b g`, sem hipótese a mais.

```lean
theorem o_atalho_na_fita {r g : FormulaCrua → Bool} (b : Bool)
    (R : TM2ComputableInPolyTime codificaSoFormula codificaSaida r)
    (G : TM2ComputableInPolyTime codificaSoFormula codificaSaida g) :
    Nonempty (TM2ComputableInPolyTime codificaSoFormula codificaSaida (comAtalho r b g)) := …
```

**theorem** `TGLExt.OAtalhoNaFita.comAtalho_acerta` (proof elided · prova elidida)

> Se `r` só aceita fórmulas cujo bit SAT é `b`, o decisor com atalho acerta onde `r` aceita e
> onde `g` acerta.

```lean
theorem comAtalho_acerta {r g : FormulaCrua → Bool} {b : Bool}
    (hr : ∀ f, r f = true → decideSAT f = b) (f : FormulaCrua)
    (h : r f = true ∨ g f = decideSAT f) : comAtalho r b g f = decideSAT f := …
```

**def** `TGLExt.OAtalhoNaFita.DecideNaFitaEm`

> [DEF] A classe `S` é decidida na fita: uma TM2 polinomial, recebendo só a fórmula, escreve o bit
> SAT certo em toda fórmula de `S` (fora de `S` pode escrever qualquer coisa).

```lean
def DecideNaFitaEm (S : FormulaCrua → Prop) : Prop :=
  ∃ d : FormulaCrua → Bool, Nonempty (TM2ComputableInPolyTime codificaSoFormula codificaSaida d) ∧
    ∀ f, S f → d f = decideSAT f
```

**theorem** `TGLExt.OAtalhoNaFita.decideNaFitaEm_complemento` (proof elided · prova elidida)

> Decidir na fita o complemento de um atalho é a fronteira fora dele.

```lean
theorem decideNaFitaEm_complemento (S : FormulaCrua → Prop) :
    DecideNaFitaEm (fun f => ¬ S f) ↔ AFronteiraForaDe S := …
```

**theorem** `TGLExt.OAtalhoNaFita.DecideNaFitaEm.mono` (proof elided · prova elidida)

> Uma classe menor que uma classe decidida na fita é decidida na fita.

```lean
theorem DecideNaFitaEm.mono {S T : FormulaCrua → Prop} (hST : ∀ f, S f → T f)
    (hT : DecideNaFitaEm T) : DecideNaFitaEm S := …
```

**theorem** `TGLExt.OAtalhoNaFita.a_fronteira_e_decidir_em_tudo` (proof elided · prova elidida)

> ★ Decidir na fita a classe de todas as fórmulas é `AFronteira`.

```lean
theorem a_fronteira_e_decidir_em_tudo : DecideNaFitaEm (fun _ => True) ↔ AFronteira := …
```

**theorem** `TGLExt.OAtalhoNaFita.toda_familia_reconhecivel_soma` (proof elided · prova elidida)

> ★ **TODA FAMÍLIA RECONHECÍVEL SOMA**: se `r` tem TM2 polinomial e só aceita fórmulas de bit SAT
> `b`, toda classe decidida na fita continua decidida quando se lhe soma o que `r` aceita.

```lean
theorem toda_familia_reconhecivel_soma {S : FormulaCrua → Prop} {r : FormulaCrua → Bool} {b : Bool}
    (R : TM2ComputableInPolyTime codificaSoFormula codificaSaida r)
    (hr : ∀ f, r f = true → decideSAT f = b) (hS : DecideNaFitaEm S) :
    DecideNaFitaEm (fun f => S f ∨ r f = true) := …
```

**theorem** `TGLExt.OAtalhoNaFita.a_fronteira_se_cola_no_corte` (proof elided · prova elidida)

> ★ **A FRONTEIRA SE COLA NO CORTE**: para todo corte `r` com TM2 polinomial, `AFronteira` vale se e
> só se as duas metades do corte são decididas na fita.

```lean
theorem a_fronteira_se_cola_no_corte {r : FormulaCrua → Bool}
    (R : TM2ComputableInPolyTime codificaSoFormula codificaSaida r) :
    AFronteira ↔
      (DecideNaFitaEm (fun f => r f = true) ∧ DecideNaFitaEm (fun f => r f = false)) := …
```

**def** `TGLExt.OAtalhoNaFita.OPombo`

> [DEF] O pombo canônico: a fórmula é literalmente `pomboCruo k` para algum `k`.

```lean
def OPombo (f : FormulaCrua) : Prop := ∃ k, pomboCruo k = f
```

**def** `TGLExt.OAtalhoNaFita.AsSetas`

> [DEF] As setas: toda cláusula tem até dois lados (o triângulo aberto, 2-SAT).

```lean
def AsSetas (f : FormulaCrua) : Prop := ∀ C ∈ f, C.length ≤ 2
```

**theorem** `TGLExt.OAtalhoNaFita.o_pombo_na_fita` (proof elided · prova elidida)

> O pombo canônico é decidido na fita: o atalho do reconhecedor sobre a classe vazia.

```lean
theorem o_pombo_na_fita : DecideNaFitaEm OPombo := …
```

**theorem** `TGLExt.OAtalhoNaFita.as_setas_na_fita` (proof elided · prova elidida)

> As setas são decididas na fita pela máquina das setas (`TGLExt.AMaquinaDasSetas`).

```lean
theorem as_setas_na_fita : DecideNaFitaEm AsSetas := …
```

**theorem** `TGLExt.OAtalhoNaFita.o_pombo_soma_a_toda_classe` (proof elided · prova elidida)

> ★ **O POMBO SOMA A TODA CLASSE**: toda classe decidida na fita continua decidida com o pombo
> canônico somado.

```lean
theorem o_pombo_soma_a_toda_classe {S : FormulaCrua → Prop} (hS : DecideNaFitaEm S) :
    DecideNaFitaEm (fun f => S f ∨ OPombo f) := …
```

**def** `TGLExt.OAtalhoNaFita.decideSetasEPombo`

> [DEF] O decisor das setas e do pombo: o reconhecedor do pombo na frente, a leitura das
> setas no resto.

```lean
def decideSetasEPombo : FormulaCrua → Bool :=
  comAtalho aceitaNoLaco false TGLExt.ALeituraDasSetas.leSetas
```

**theorem** `TGLExt.OAtalhoNaFita.a_maquina_das_setas_e_do_pombo` (proof elided · prova elidida)

> `decideSetasEPombo` tem TM2 de tempo polinomial com a fórmula na entrada.

```lean
theorem a_maquina_das_setas_e_do_pombo :
    Nonempty (TM2ComputableInPolyTime codificaSoFormula codificaSaida decideSetasEPombo) := …
```

**theorem** `TGLExt.OAtalhoNaFita.decideSetasEPombo_acerta` (proof elided · prova elidida)

> `decideSetasEPombo` escreve o bit SAT certo nas setas e no pombo.

```lean
theorem decideSetasEPombo_acerta (f : FormulaCrua) (h : AsSetas f ∨ OPombo f) :
    decideSetasEPombo f = decideSAT f := …
```

**theorem** `TGLExt.OAtalhoNaFita.as_setas_e_o_pombo_numa_so_maquina` (proof elided · prova elidida)

> ★ **AS SETAS E O POMBO NUMA SÓ MÁQUINA**: uma TM2 de tempo polinomial, recebendo só a fórmula,
> escreve o bit SAT certo em toda fórmula de até dois lados por cláusula e em todo `pomboCruo k`.

```lean
theorem as_setas_e_o_pombo_numa_so_maquina :
    ∃ d : FormulaCrua → Bool,
      Nonempty (TM2ComputableInPolyTime codificaSoFormula codificaSaida d) ∧
        ∀ f, AsSetas f ∨ OPombo f → d f = decideSAT f := …
```

**theorem** `TGLExt.OAtalhoNaFita.pomboCruo_ne_nil` (proof elided · prova elidida)

> O pombo nunca é a fórmula vazia.

```lean
theorem pomboCruo_ne_nil (k : ℕ) : pomboCruo k ≠ [] := …
```

**theorem** `TGLExt.OAtalhoNaFita.a_soma_e_maior_que_as_partes` (proof elided · prova elidida)

> ★ **A SOMA É MAIOR QUE AS PARTES**: a fórmula vazia é das setas, é satisfazível e não é do pombo;
> `pomboCruo 2` é do pombo e não é das setas (tem cláusula de quatro lados).

```lean
theorem a_soma_e_maior_que_as_partes :
    (AsSetas [] ∧ ¬ OPombo [] ∧ decideSAT [] = true) ∧ (OPombo (pomboCruo 2) ∧ ¬ AsSetas (pomboCruo 2)) := …
```

**def** `TGLExt.OAtalhoNaFita.Tautologica`

> [DEF] Uma cláusula tautológica: alguma letra aparece com os dois sinais.

```lean
def Tautologica (T : List (ℕ × Bool)) : Prop := ∃ v, (v, true) ∈ T ∧ (v, false) ∈ T
```

**theorem** `TGLExt.OAtalhoNaFita.satcru_tautologia` (proof elided · prova elidida)

> A tautologia à frente não muda a satisfatibilidade crua.

```lean
theorem satcru_tautologia {T : List (ℕ × Bool)} (hT : Tautologica T) (f : FormulaCrua) :
    SATcru (T :: f) ↔ SATcru f := …
```

**theorem** `TGLExt.OAtalhoNaFita.decideSAT_tautologia` (proof elided · prova elidida)

> A tautologia à frente não muda o bit SAT.

```lean
theorem decideSAT_tautologia {T : List (ℕ × Bool)} (hT : Tautologica T) (f : FormulaCrua) :
    decideSAT (T :: f) = decideSAT f := …
```

**theorem** `TGLExt.OAtalhoNaFita.codificaSoFormula_com_clausula` (proof elided · prova elidida)

> A fita da fórmula com a cláusula `T` à frente: a fita de `T` seguida da fita da fórmula.

```lean
theorem codificaSoFormula_com_clausula (T : List (ℕ × Bool)) (f : FormulaCrua) :
    codificaSoFormula (T :: f) = codificaClausula T ++ codificaSoFormula f := …
```

**theorem** `TGLExt.OAtalhoNaFita.a_clausula_a_frente_tem_maquina` (proof elided · prova elidida)

> A cláusula `T` à frente tem TM2 de tempo polinomial: a constante `codificaClausula T` junto com a
> cópia da fita.

```lean
theorem a_clausula_a_frente_tem_maquina (T : List (ℕ × Bool)) :
    Nonempty (TM2ComputableInPolyTime codificaSoFormula codificaSoFormula
      (fun f : FormulaCrua => T :: f)) := …
```

**theorem** `TGLExt.OAtalhoNaFita.todo_atalho_que_perde_uma_tautologia_nao_move_a_fronteira` (proof elided · prova elidida)

> ★ **TODO ATALHO QUE PERDE UMA TAUTOLOGIA NÃO MOVE A FRONTEIRA**: se o atalho `S` não aceita
> nenhuma fórmula começada pela cláusula tautológica `T`, decidir fora de `S` é `AFronteira`.

```lean
theorem todo_atalho_que_perde_uma_tautologia_nao_move_a_fronteira (S : FormulaCrua → Prop)
    (T : List (ℕ × Bool)) (hT : Tautologica T) (hS : ∀ f, ¬ S (T :: f)) :
    AFronteiraForaDe S ↔ AFronteira := …
```

**def** `TGLExt.OAtalhoNaFita.tautologiaDeLados`

> [DEF] A tautologia de `ℓ + 2` lados: `x₀ ∨ ¬x₀ ∨ … ∨ ¬x₀`.

```lean
def tautologiaDeLados (ℓ : ℕ) : List (ℕ × Bool) := (0, true) :: List.replicate (ℓ + 1) (0, false)
```

**theorem** `TGLExt.OAtalhoNaFita.tautologiaDeLados_tautologica` (proof elided · prova elidida)

```lean
theorem tautologiaDeLados_tautologica (ℓ : ℕ) : Tautologica (tautologiaDeLados ℓ) := …
```

**theorem** `TGLExt.OAtalhoNaFita.tautologiaDeLados_length` (proof elided · prova elidida)

```lean
theorem tautologiaDeLados_length (ℓ : ℕ) : (tautologiaDeLados ℓ).length = ℓ + 2 := …
```

**def** `TGLExt.OAtalhoNaFita.PerdeOComprimento`

> [DEF] O atalho perde o comprimento `n`: nenhuma fórmula que ele aceita tem cláusula de `n` lados.

```lean
def PerdeOComprimento (S : FormulaCrua → Prop) (n : ℕ) : Prop :=
  ∀ f, S f → ∀ C ∈ f, C.length ≠ n
```

**theorem** `TGLExt.OAtalhoNaFita.PerdeOComprimento.soma` (proof elided · prova elidida)

> A soma de dois atalhos que perdem o comprimento `n` também o perde.

```lean
theorem PerdeOComprimento.soma {S T : FormulaCrua → Prop} {n : ℕ} (hS : PerdeOComprimento S n)
    (hT : PerdeOComprimento T n) : PerdeOComprimento (fun f => S f ∨ T f) n := …
```

**theorem** `TGLExt.OAtalhoNaFita.nenhum_atalho_que_perde_um_comprimento_move_a_fronteira` (proof elided · prova elidida)

> ★ **NENHUM ATALHO QUE PERDE UM COMPRIMENTO MOVE A FRONTEIRA**: se nenhuma fórmula aceita tem
> cláusula de `n ≥ 2` lados, decidir fora do atalho é `AFronteira`.

```lean
theorem nenhum_atalho_que_perde_um_comprimento_move_a_fronteira {S : FormulaCrua → Prop} {n : ℕ}
    (hn : 2 ≤ n) (hS : PerdeOComprimento S n) : AFronteiraForaDe S ↔ AFronteira := …
```

**theorem** `TGLExt.OAtalhoNaFita.as_setas_perdem_tres` (proof elided · prova elidida)

> As setas perdem o comprimento três.

```lean
theorem as_setas_perdem_tres : PerdeOComprimento AsSetas 3 := …
```

**theorem** `TGLExt.OAtalhoNaFita.o_pombo_perde_os_impares` (proof elided · prova elidida)

> O pombo perde todo comprimento ímpar.

```lean
theorem o_pombo_perde_os_impares (n : ℕ) (hn : n % 2 = 1) : PerdeOComprimento OPombo n := …
```

**theorem** `TGLExt.OAtalhoNaFita.fora_das_setas_e_do_pombo_e_a_fronteira` (proof elided · prova elidida)

> ★ **FORA DAS SETAS E DO POMBO É A FRONTEIRA**: uma TM2 polinomial que escreva o bit SAT certo em
> toda fórmula que não é das setas nem do pombo existe se e só se `AFronteira`.

```lean
theorem fora_das_setas_e_do_pombo_e_a_fronteira :
    AFronteiraForaDe (fun f => AsSetas f ∨ OPombo f) ↔ AFronteira := …
```

**theorem** `TGLExt.OAtalhoNaFita.o_resto_do_atalho_e_a_fronteira` (proof elided · prova elidida)

> ★ **O RESTO DO ATALHO É A FRONTEIRA**: existe um resto `g` com TM2 polinomial tal que o decisor
> com o atalho do pombo na frente acerta toda fórmula se e só se `AFronteira`.

```lean
theorem o_resto_do_atalho_e_a_fronteira :
    (∃ g : FormulaCrua → Bool,
        Nonempty (TM2ComputableInPolyTime codificaSoFormula codificaSaida g) ∧
          ∀ f, comAtalho aceitaNoLaco false g f = decideSAT f) ↔ AFronteira := …
```

