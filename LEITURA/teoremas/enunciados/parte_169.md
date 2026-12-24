<!-- LEITURA · gerado por tools/custodia_g1/leitura_ia.py; não editar · selo v420 -->
# The statements of the kernel · os enunciados do kernel — part 169 of 180 · parte 169 de 180

Every declaration of every module: its docstring and its STATEMENT, with the proof elided (`:= …`). The kernel proves; here you read what it proves. Textual reading of the .lean sources (the audited list is the proof manifest). · Cada declaração com a docstring e o enunciado; a prova elidida.

- previous · anterior: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_168.md · next · seguinte: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_170.md · the guide · o guia: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/LEIA_PRIMEIRO.md

---

### `TGLExt.Fronteira418.NegativosResiduos` · v419 · 8 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Fronteira418/NegativosResiduos.lean)

> # Limpeza dos resíduos e reposição depois de emitir ou descartar

**def** `Fronteira418.limpaResiduoUSteps`

> Custo de drenar uma lista qualquer de resíduos de `u`.

```lean
def limpaResiduoUSteps (ru : List Unit) := ru.length + 1
```

**def** `Fronteira418.limpaResiduoU_run`

> Drenagem de `resU`, terminando na drenagem de `resV`.

```lean
def limpaResiduoU_run :
    ∀ (ru : List Unit) (cur : Option NegSym) (test same : Bool)
      (input : List NegSym) (output : List Simbolo)
      (u v rv cu cv base tmp tmp2 : List Unit),
      EvalsToInTime (Turing.TM2.step negM)
        (negCfg .limpaResiduoU cur test same input output u v ru rv cu cv base tmp tmp2)
        (some (negCfg .limpaResiduoV cur false same input output u v [] rv cu cv base tmp tmp2))
        (limpaResiduoUSteps ru) := …
```

**def** `Fronteira418.limpaResiduoVSteps`

> Custo de drenar uma lista qualquer de resíduos de `v`.

```lean
def limpaResiduoVSteps (rv : List Unit) := rv.length + 1
```

**def** `Fronteira418.limpaResiduoV_run`

> Drenagem de `resV`, terminando na reposição dos contadores.

```lean
def limpaResiduoV_run :
    ∀ (rv : List Unit) (cur : Option NegSym) (test same : Bool)
      (input : List NegSym) (output : List Simbolo)
      (u v ru cu cv base tmp tmp2 : List Unit),
      EvalsToInTime (Turing.TM2.step negM)
        (negCfg .limpaResiduoV cur test same input output u v ru rv cu cv base tmp tmp2)
        (some (negCfg .limpaCntU cur false same input output u v ru [] cu cv base tmp tmp2))
        (limpaResiduoVSteps rv) := …
```

**def** `Fronteira418.emissaoResetSteps`

> Tempo da emissão seguida da reposição, na ordem produzida por `trans`.

```lean
def emissaoResetSteps (u v qu qv b : ℕ) := resetSteps qu qv b + emiteNegSteps u v
```

**def** `Fronteira418.emissaoReset_run`

> O ramo afirmativo emite a cláusula e volta a esperar o próximo par.

```lean
def emissaoReset_run (u v qu qv b : ℕ) (cur : Option NegSym) (same : Bool)
    (input : List NegSym) (output : List Simbolo) (tmp2 : List Unit) :
    EvalsToInTime (Turing.TM2.step negM)
      (negCfg .emiteU0 cur false same input output (List.replicate u ()) (List.replicate v ())
        [] [] (List.replicate qu ()) (List.replicate qv ()) (List.replicate b ()) [] tmp2)
      (some (negCfg .esperaU cur false same input
        ((codificaClausula [(u, false), (v, false)]).reverse ++ output) [] [] [] []
        (List.replicate b ()) (List.replicate b ()) (List.replicate b ()) [] tmp2))
      (emissaoResetSteps u v qu qv b) := …
```

**def** `Fronteira418.descarteSteps`

> Tempo do descarte, das limpezas e da reposição, na ordem de `trans`.

```lean
def descarteSteps (u v qu qv : ℕ) (ru rv : List Unit) (b : ℕ) :=
  resetSteps qu qv b + (limpaResiduoVSteps rv +
    (limpaResiduoUSteps ru + ((v + 1) + (u + 1))))
```

**def** `Fronteira418.descarte_run`

> O ramo negativo não emite, limpa os excedentes e repõe os contadores.

```lean
def descarte_run (u v qu qv b : ℕ) (ru rv : List Unit) (cur : Option NegSym) (test same : Bool)
    (input : List NegSym) (output : List Simbolo) (tmp2 : List Unit) :
    EvalsToInTime (Turing.TM2.step negM)
      (negCfg .descartaU cur test same input output (List.replicate u ()) (List.replicate v ())
        ru rv (List.replicate qu ()) (List.replicate qv ()) (List.replicate b ()) [] tmp2)
      (some (negCfg .esperaU cur false same input output [] [] [] []
        (List.replicate b ()) (List.replicate b ()) (List.replicate b ()) [] tmp2))
      (descarteSteps u v qu qv ru rv b) := …
```

### `TGLExt.Fronteira418.NegativosTM2` · v419 · 16 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Fronteira418/NegativosTM2.lean)

> # Filtro modular dos pares negativos, como FinTM2 direta
>
> A entrada contém `b` marcas `setup`, um `inicio` e a corrente unária de pares.
> Os resíduos são destruídos pela comparação; os índices são destruídos pela
> emissão ou descarte. Cada par termina com uma reposição dos contadores. A saída
> é a reversa de trabalho, com `fimF` e `sep` já posicionados para a reversão.

**inductive** `Fronteira418.NegSym`

```lean
inductive NegSym : Type
  | setup | inicio | tick | sep
  deriving DecidableEq, Fintype
```

**inductive** `Fronteira418.NegK`

```lean
inductive NegK : Type
  | entrada | saida | curU | curV | resU | resV | cntU | cntV | base | tmp | tmp2
  deriving DecidableEq, Fintype
```

**def** `Fronteira418.NegΓ`

```lean
@[reducible] def NegΓ : NegK → Type
  | .entrada => NegSym
  | .saida => Simbolo
  | _ => Unit
```

**structure** `Fronteira418.Negσ`

```lean
structure Negσ : Type where
  cur : Option NegSym
  test : Bool
  same : Bool
  deriving DecidableEq, Fintype
```

**def** `Fronteira418.negInit`

```lean
def negInit : Negσ := ⟨none, false, false⟩
```

**def** `Fronteira418.negTest`

```lean
def negTest {α : Type} (s : Negσ) (o : Option α) : Negσ := { s with test := o.isSome }
```

**def** `Fronteira418.negInput`

```lean
def negInput (s : Negσ) (o : Option NegSym) : Negσ := { s with cur := o }
```

**def** `Fronteira418.negSame`

```lean
def negSame (s : Negσ) (o : Option Unit) : Negσ :=
  { s with same := s.test, test := o.isSome }
```

**inductive** `Fronteira418.NegLabel`

```lean
inductive NegLabel : Type
  | carga | incBase | limpaCntU | limpaCntV
  | copiaCntU | guardaTmpU | incCntU | restauraBaseU | incBaseU
  | copiaCntV | guardaTmpV | incCntV | restauraBaseV | incBaseV
  | esperaU | incCurU | esperaV | incCurV
  | modU (fase : ModTickLabel) | modV (fase : ModTickLabel)
  | cmpU | cmpV
  | emiteU0 | emiteU | emiteUTick | emiteV0 | emiteV | emiteVTick | emiteFim
  | descartaU | descartaV | limpaResiduoU | limpaResiduoV
  | finalF | finalSep | limpaFinalCntU | limpaFinalCntV | limpaFinalBase
  | fim | invalido
  deriving DecidableEq, Fintype
```

**def** `Fronteira418.negM`

> O programa modular completo.

```lean
def negM : NegLabel → Turing.TM2.Stmt NegΓ NegLabel Negσ
  | .carga =>
      .pop .entrada negInput
        (.branch (fun s => decide (s.cur = some .setup))
          (.goto (fun _ => .incBase))
          (.goto (fun _ => .limpaCntU)))
  | .incBase => .push .base (fun _ => ()) (.goto (fun _ => .carga))
  | .limpaCntU =>
      .pop .cntU negTest
        (.branch (fun s => s.test) (.goto (fun _ => .limpaCntU))
          (.goto (fun _ => .limpaCntV)))
  | .limpaCntV =>
      .pop .cntV negTest
        (.branch (fun s => s.test) (.goto (fun _ => .limpaCntV))
          (.goto (fun _ => .copiaCntU)))
  | .copiaCntU =>
      .pop .base negTest
        (.branch (fun s => s.test) (.goto (fun _ => .guardaTmpU))
          (.goto (fun _ => .restauraBaseU)))
  | .guardaTmpU => .push .tmp (fun _ => ()) (.goto (fun _ => .incCntU))
  | .incCntU => .push .cntU (fun _ => ()) (.goto (fun _ => .copiaCntU))
  | .restauraBaseU =>
      .pop .tmp negTest
        (.branch (fun s => s.test) (.goto (fun _ => .incBaseU))
          (.goto (fun _ => .copiaCntV)))
  | .incBaseU => .push .base (fun _ => ()) (.goto (fun _ => .restauraBaseU))
  | .copiaCntV =>
      .pop .base negTest
        (.branch (fun s => s.test) (.goto (fun _ => .guardaTmpV))
          (.goto (fun _ => .restauraBaseV)))
  | .guardaTmpV => .push .tmp (fun _ => ()) (.goto (fun _ => .incCntV))
  | .incCntV => .push .cntV (fun _ => ()) (.goto (fun _ => .copiaCntV))
  | .restauraBaseV =>
      .pop .tmp negTest
        (.branch (fun s => s.test) (.goto (fun _ => .incBaseV))
          (.goto (fun _ => .esperaU)))
  | .incBaseV => .push .base (fun _ => ()) (.goto (fun _ => .restauraBaseV))
  | .esperaU =>
      .pop .entrada negInput
        (.branch (fun s => decide (s.cur = some .tick))
          (.goto (fun _ => .incCurU))
          (.branch (fun s => decide (s.cur = some .sep))
            (.goto (fun _ => .esperaV)) (.goto (fun _ => .finalF))))
  | .incCurU => .push .curU (fun _ => ()) (.goto (fun _ => .modU .inicio))
  | .esperaV =>
      .pop .entrada negInput
        (.branch (fun s => decide (s.cur = some .tick))
          (.goto (fun _ => .incCurV))
          (.goto (fun _ => .cmpU)))
  | .incCurV => .push .curV (fun _ => ()) (.goto (fun _ => .modV .inicio))
  | .modU fase => modUStmt fase
  | .modV fase => modVStmt fase
  | .cmpU => .pop .resU negTest (.goto (fun _ => .cmpV))
  | .cmpV =>
      .pop .resV negSame
        (.branch (fun s => s.same)
          (.branch (fun s => s.test) (.goto (fun _ => .cmpU))
            (.goto (fun _ => .descartaU)))
          (.branch (fun s => s.test) (.goto (fun _ => .descartaU))
            (.goto (fun _ => .emiteU0))))
  | .emiteU0 => .push .saida (fun _ => .litF) (.goto (fun _ => .emiteU))
  | .emiteU =>
      .pop .curU negTest
        (.branch (fun s => s.test) (.goto (fun _ => .emiteUTick))
          (.goto (fun _ => .emiteV0)))
  | .emiteUTick => .push .saida (fun _ => .tick) (.goto (fun _ => .emiteU))
  | .emiteV0 => .push .saida (fun _ => .litF) (.goto (fun _ => .emiteV))
  | .emiteV =>
      .pop .curV negTest
        (.branch (fun s => s.test) (.goto (fun _ => .emiteVTick))
          (.goto (fun _ => .emiteFim)))
  | .emiteVTick => .push .saida (fun _ => .tick) (.goto (fun _ => .emiteV))
  | .emiteFim => .push .saida (fun _ => .fimC) (.goto (fun _ => .limpaCntU))
  | .descartaU =>
      .pop .curU negTest
        (.branch (fun s => s.test) (.goto (fun _ => .descartaU))
          (.goto (fun _ => .descartaV)))
  | .descartaV =>
      .pop .curV negTest
        (.branch (fun s => s.test) (.goto (fun _ => .descartaV))
          (.goto (fun _ => .limpaResiduoU)))
  | .limpaResiduoU =>
      .pop .resU negTest
        (.branch (fun s => s.test) (.goto (fun _ => .limpaResiduoU))
          (.goto (fun _ => .limpaResiduoV)))
  | .limpaResiduoV =>
      .pop .resV negTest
        (.branch (fun s => s.test) (.goto (fun _ => .limpaResiduoV))
          (.goto (fun _ => .limpaCntU)))
  | .finalF => .push .saida (fun _ => .fimF) (.goto (fun _ => .f …
```

**def** `Fronteira418.finTM2_Negativos`

```lean
@[reducible] def finTM2_Negativos : Turing.FinTM2 where
  K := NegK
  k₀ := .entrada
  k₁ := .saida
  Γ := NegΓ
  Λ := NegLabel
  main := .carga
  σ := Negσ
  initialState := negInit
  m := negM
  Γk₀Fin := inferInstanceAs (Fintype NegSym)
```

**def** `Fronteira418.negCfg`

> Configuração completa da máquina modular.

```lean
def negCfg (label : NegLabel) (cur : Option NegSym) (test same : Bool)
    (input : List NegSym) (output : List Simbolo)
    (u v ru rv cu cv base tmp tmp2 : List Unit) : Turing.TM2.Cfg NegΓ NegLabel Negσ where
  l := some label
  var := ⟨cur, test, same⟩
  stk := fun
    | .entrada => input
    | .saida => output
    | .curU => u
    | .curV => v
    | .resU => ru
    | .resV => rv
    | .cntU => cu
    | .cntV => cv
    | .base => base
    | .tmp => tmp
    | .tmp2 => tmp2
```

**abbrev** `Fronteira418.negTick`

```lean
abbrev negTick : Option (Turing.TM2.Cfg NegΓ NegLabel Negσ) →
    Option (Turing.TM2.Cfg NegΓ NegLabel Negσ) := flip Option.bind (Turing.TM2.step negM)
```

**lemma** `Fronteira418.update_neg_entrada` (proof elided · prova elidida)

```lean
private lemma update_neg_entrada (label : NegLabel) (cur : Option NegSym) (test same : Bool)
    (input input' : List NegSym) (output : List Simbolo)
    (u v ru rv cu cv base tmp tmp2 : List Unit) :
    Function.update (negCfg label cur test same input output u v ru rv cu cv base tmp tmp2).stk
      .entrada input' =
      (negCfg label cur test same input' output u v ru rv cu cv base tmp tmp2).stk := …
```

**lemma** `Fronteira418.update_neg_base` (proof elided · prova elidida)

```lean
private lemma update_neg_base (label : NegLabel) (cur : Option NegSym) (test same : Bool)
    (input : List NegSym) (output : List Simbolo)
    (u v ru rv cu cv base base' tmp tmp2 : List Unit) :
    Function.update (negCfg label cur test same input output u v ru rv cu cv base tmp tmp2).stk
      .base base' =
      (negCfg label cur test same input output u v ru rv cu cv base' tmp tmp2).stk := …
```

**theorem** `Fronteira418.neg_carga_eval` (proof elided · prova elidida)

> Carga do prefixo `setup^b ++ inicio` antes da reposição inicial.

```lean
theorem neg_carga_eval :
    ∀ (b : ℕ) (rest : List NegSym) (cur : Option NegSym) (test same : Bool)
      (output : List Simbolo) (u v ru rv cu cv base tmp tmp2 : List Unit),
      negTick^[2 * b + 1]
        (some (negCfg .carga cur test same
          (List.replicate b .setup ++ .inicio :: rest) output u v ru rv cu cv base tmp tmp2)) =
      some (negCfg .limpaCntU (some .inicio) test same rest output u v ru rv cu cv
        (List.replicate b () ++ base) tmp tmp2) := …
```

### `TGLExt.Fronteira418.NegativosValida` · v419 · 5 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Fronteira418/NegativosValida.lean)

> # A máquina modular no contrato polinomial, sobre entradas válidas

**def** `Fronteira418.ValidNegInput`

> Uma base positiva, ou uma corrente vazia quando a base é zero.

```lean
def ValidNegInput := { v : ℕ × List (ℕ × ℕ) // 0 < v.1 ∨ v.2 = [] }
```

**def** `Fronteira418.validNegEncoding`

> Fita intermediária calculada pelo enumerador e pelo gerador de prefixo.

```lean
def validNegEncoding (v : ValidNegInput) : List NegSym := entradaNeg v.1.1 v.1.2
```

**def** `Fronteira418.validNegSpec`

> Saída reversa correspondente à entrada válida.

```lean
def validNegSpec (v : ValidNegInput) : List Simbolo := negativosReversaSpec v.1.1 v.1.2
```

**theorem** `Fronteira418.neg_initList` (proof elided · prova elidida)

> A configuração inicial explícita usada nas provas é a `initList` do Mathlib.

```lean
theorem neg_initList (input : List NegSym) :
    Turing.initList finTM2_Negativos input =
      negCfg .carga none false false input [] [] [] [] [] [] [] [] [] [] := …
```

**def** `Fronteira418.negativosValid_TM2`

> O filtro modular habita o contrato de TM2 polinomial em entradas válidas.

```lean
noncomputable def negativosValid_TM2 :
    Turing.TM2ComputableInPolyTime validNegEncoding id validNegSpec where
  tm := finTM2_Negativos
  inputAlphabet := Equiv.refl NegSym
  outputAlphabet := Equiv.refl Simbolo
  time := negativosPoly
  outputsFun v := by
    let run := negativos_run v.1.1 v.1.2 v.2
    have hc := negativosSteps_le_valid v.1.1 v.1.2 v.2
    change Turing.TM2OutputsInTime finTM2_Negativos ((validNegEncoding v).map id)
      (some ((validNegSpec v).map id)) (negativosPoly.eval (validNegEncoding v).length)
    rw [List.map_id, List.map_id]
    change EvalsToInTime (Turing.TM2.step negM)
      (Turing.initList finTM2_Negativos (validNegEncoding v))
      (some (Turing.haltList finTM2_Negativos (validNegSpec v)))
      (negativosPoly.eval (validNegEncoding v).length)
    rw [neg_initList]
    exact { run with steps_le_m := run.steps_le_m.trans hc }
```

### `TGLExt.Fronteira418.NomePorIteracao` · v419 · 3 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Fronteira418/NomePorIteracao.lean)

> # O Nome produzido pelo laço e a projeção dos bits

**theorem** `Fronteira418.bits_iterate_reverse` (proof elided · prova elidida)

> A pilha final invertida é exatamente `oNome`, com o acumulador inicial.

```lean
theorem bits_iterate_reverse (σ : FormulaCrua → Bool) (n : ℕ)
    (f : FormulaCrua) (rev : List Bool) :
    ((passoParcial σ)^[n] (f, rev)).2 = (oNome σ n f).reverse ++ rev := …
```

**def** `Fronteira418.bitsDaEntrada`

> A projeção polinomial dos bits de uma entrada fórmula–testemunha.

```lean
noncomputable def bitsDaEntrada :
    Turing.TM2ComputableInPolyTime codificaEntrada id (fun p => codificaBits p.2) := by
  let B := boundedLoop_computableInPolyTime corpoSoBits
  exact
    { tm := B.tm
      inputAlphabet := B.inputAlphabet
      outputAlphabet := B.outputAlphabet
      time := B.time
      outputsFun := fun p => by
        simpa only [corpoSoBits, soBits_entrada, id_eq] using
          B.outputsFun (codificaEntrada p) }
```

**def** `Fronteira418.preparedOutputs`

> A carga, com sua configuração completa e seu relógio explícito.

```lean
noncomputable def preparedOutputs {γ : Type} [Fintype γ]
    (R : FinTM2) [Fintype (R.Γ R.k₁)]
    (fallback : γ) (readIn : γ → R.Γ R.k₀) (readOut : R.Γ R.k₁ → R.Γ R.k₀)
    (packed : List (Option (Sum γ (R.Γ R.k₁)))) :
    StateTransition.EvalsToInTime (machine R fallback readIn readOut).step
      (initList (machine R fallback readIn readOut) packed)
      (some (entryLoop R
        (List.replicate (ticks R packed) (some (Sum.inl fallback)))
        ((packed.filterMap id).map (readSymbol R readIn readOut))))
      (2 * packed.length + 2) := by
  refine ⟨⟨2 * packed.length + 2, prepared R fallback readIn readOut packed⟩, Nat.le_refl _⟩
```

### `TGLExt.Fronteira418.OCustoEAOrdemDasMortes` · v419 · 32 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Fronteira418/OCustoEAOrdemDasMortes.lean)

> # O custo e a ordem das mortes
>
> `ChainMortesSNaMaquina` mede, na fita, a sombra da cadeia `Chain418.chain n` com as letras em ordem
> invertida: depois das `n + 1` primeiras mortes há pelo menos `2^n` cláusulas
> (`chain_mortesS_naMaquina_lower`), e a rodada `n + 1` da máquina tem pelo menos `2^n` vetores
> (`chain_rodada_length_lower`). Aqui essa medida passa aos passos da máquina das mortes
> (`AMaquinaDasMortesNaFita.mortesTM`) no contrato `Turing.TM2OutputsInTime`, e a mesma fórmula é medida nas
> duas ordens das letras.
>
> **Derivado.**
>
> 0. `cadeiaEspelhada`: a cadeia com a letra `i` trocada por `dim n − 1 − i`. `a_espelhada_e_a_forma_crua`: é a
>    fórmula crua `canonRaw` de `ChainMortesSNaMaquina`. `as_operacoes_dobram`:
>    `2^n ≤ operacoes (cnf (cadeiaEspelhada n))`.
> 1. ★ `os_passos_da_espelhada`: se a máquina escreve a saída em `m` passos, então `2^n ≤ 3 m`.
> 2. `a_espelhada_tem_solucao`, `a_espelhada_decide_verdadeiro` (para `0 < n`);
>    `a_espelhada_tem_ate_tres_lados`; `o_comprimento_da_espelhada`: `L ≤ 20 (n + 1)²`.
> 3. ★★ `os_passos_passam_de_toda_potencia_na_largura_tres`: para todo expoente `c` há `n` tal que a máquina não
>    escreve a saída em `L^c` passos. ★★ `nenhum_polinomio_e_relogio_na_largura_tres`: não há polinômio `p` tal
>    que, em toda fórmula satisfazível de cláusulas de até três lados, a máquina das mortes escreva alguma saída
>    em `p(L)` passos.
> 4. `puraNaOrdem`: a menor letra de uma cláusula nunca é, com o sinal oposto, a menor letra de outra.
>    `a_sombra_so_encolhe`: nesse caso cada morte só apaga cláusulas.
>    ★ `na_ordem_pura_o_relogio_e_polinomial`: a máquina escreve `[decideSAT f]` em `400 (L + 1)⁶` passos.
> 5. `a_cadeia_e_pura_na_ordem` (para `0 < n`); `espelhar_duas_vezes`: a cadeia espelhada é a cadeia com as
>    letras renomeadas por uma involução. ★★★ `a_ordem_e_o_custo`: para todo expoente `c` há `n` tal que a
>    cadeia, nas letras originais, sai em `400 (L₀ + 1)⁶` passos, e a mesma cadeia com as letras em ordem
>    invertida, que tem solução, não sai em `L₁^c` passos.
>
> **Limite.** A máquina das mortes mata as letras na ordem da fita; a cota é desta máquina. Não é cota para
> outra máquina, nem diz que toda fórmula tem uma ordem boa: na casa dos pombos a resolução é exponencial em
> toda ordem (Haken, [KNOWN], fora do kernel). `AFronteira` segue [OPEN].
>
> Sem sorry, sem axioma novo.

**def** `Fronteira418.OCustoEAOrdem.espelhadaC`

> Uma cláusula crua com as letras em ordem invertida.

```lean
def espelhadaC (n : ℕ) (C : List (ℕ × Bool)) : List (ℕ × Bool) :=
  C.map (fun p => (Chain418.dim n - 1 - p.1, p.2))
```

**def** `Fronteira418.OCustoEAOrdem.cadeiaEspelhada`

> A cadeia com as letras em ordem invertida, como fórmula crua.

```lean
def cadeiaEspelhada (n : ℕ) : List (List (ℕ × Bool)) :=
  (Chain418.chain n).map (espelhadaC n)
```

**theorem** `Fronteira418.OCustoEAOrdem.a_espelhada_e_a_forma_crua` (proof elided · prova elidida)

> A cadeia espelhada é a fórmula crua `canonRaw` de `ChainMortesSNaMaquina`.

```lean
theorem a_espelhada_e_a_forma_crua (n : ℕ) : canonRaw n = cadeiaEspelhada n := …
```

**theorem** `Fronteira418.OCustoEAOrdem.espelhada_limitada` (proof elided · prova elidida)

> Os índices da cadeia espelhada são menores que `dim n`.

```lean
theorem espelhada_limitada (n : ℕ) :
    ∀ C ∈ cadeiaEspelhada n, ∀ q ∈ C, q.1 < Chain418.dim n := …
```

**theorem** `Fronteira418.OCustoEAOrdem.a_espelhada_tem_ate_tres_lados` (proof elided · prova elidida)

> A cadeia espelhada tem cláusulas de até três lados.

```lean
theorem a_espelhada_tem_ate_tres_lados (n : ℕ) : ∀ C ∈ cadeiaEspelhada n, C.length ≤ 3 := …
```

**theorem** `Fronteira418.OCustoEAOrdem.a_fita_acomoda` (proof elided · prova elidida)

> O comprimento da entrada na fita acomoda todas as letras da cadeia espelhada.

```lean
theorem a_fita_acomoda (n : ℕ) :
    Chain418.dim n ≤ (codificaSoFormula (cadeiaEspelhada n)).length := …
```

**theorem** `Fronteira418.OCustoEAOrdem.a_fita_passa_de_n` (proof elided · prova elidida)

> A fita tem mais que `n + 1` letras.

```lean
theorem a_fita_passa_de_n (n : ℕ) : n + 1 < (codificaSoFormula (cadeiaEspelhada n)).length := …
```

**theorem** `Fronteira418.OCustoEAOrdem.a_sombra_dobra_na_fita` (proof elided · prova elidida)

> Na CNF que a máquina das mortes lê da fita, depois das `n + 1` primeiras mortes a sombra da cadeia
> espelhada tem pelo menos `2^n` cláusulas.

```lean
theorem a_sombra_dobra_na_fita (n : ℕ) :
    2 ^ n ≤ (sombra (mortes
      ((List.finRange (codificaSoFormula (cadeiaEspelhada n)).length).take (n + 1))
      (cnf (cadeiaEspelhada n)))).card := …
```

**theorem** `Fronteira418.OCustoEAOrdem.parcela_le_soma`

```lean
theorem parcela_le_soma : ∀ (l : List ℕ) (x : ℕ), x ∈ l → x ≤ l.sum
  | [], _, h => by cases h
  | y :: l, x, h => by
    rw [List.sum_cons]
    rcases List.mem_cons.mp h with rfl | h
    · exact Nat.le_add_right _ _
    · exact (parcela_le_soma l x h).trans (Nat.le_add_left _ _)
```

**theorem** `Fronteira418.OCustoEAOrdem.as_operacoes_dobram` (proof elided · prova elidida)

> As operações da máquina das mortes na cadeia espelhada são pelo menos `2^n`.

```lean
theorem as_operacoes_dobram (n : ℕ) : 2 ^ n ≤ operacoes (cnf (cadeiaEspelhada n)) := …
```

**theorem** `Fronteira418.OCustoEAOrdem.a_rodada_da_espelhada` (proof elided · prova elidida)

> Na cadeia espelhada, a rodada `n + 1` da máquina das mortes tem pelo menos `2^n` vetores.

```lean
theorem a_rodada_da_espelhada (n : ℕ) :
    2 ^ n ≤ (rodada^[n + 1] (inicial (codificaSoFormula (cadeiaEspelhada n)).length
      (cadeiaEspelhada n))).length := …
```

**theorem** `Fronteira418.OCustoEAOrdem.os_passos_da_espelhada` (proof elided · prova elidida)

> ★ **OS PASSOS DA CADEIA ESPELHADA.** Se a máquina das mortes escreve a saída em `m` passos na cadeia
> espelhada, então `2^n ≤ 3 m`.

```lean
theorem os_passos_da_espelhada (n : ℕ) (o : Option (List Bool)) (m : ℕ)
    (h : Turing.TM2OutputsInTime mortesTM (codificaSoFormula (cadeiaEspelhada n)) o m) :
    2 ^ n ≤ 3 * m := …
```

**def** `Fronteira418.OCustoEAOrdem.aTestemunha`

> Uma solução da cadeia espelhada: a letra `0` e as letras depois de `n` verdadeiras.

```lean
def aTestemunha (n : ℕ) : List Bool :=
  (List.range (Chain418.dim n)).map fun j => decide (j = 0 ∨ n < j)
```

**theorem** `Fronteira418.OCustoEAOrdem.o_bit_da_testemunha` (proof elided · prova elidida)

```lean
theorem o_bit_da_testemunha (n j : ℕ) (hj : j < Chain418.dim n) :
    (aTestemunha n)[j]? = some (decide (j = 0 ∨ n < j)) := …
```

**theorem** `Fronteira418.OCustoEAOrdem.a_testemunha_cumpre` (proof elided · prova elidida)

```lean
theorem a_testemunha_cumpre (n : ℕ) (q : ℕ × Bool) (hq : q.1 < Chain418.dim n)
    (hb : q.2 = decide (Chain418.dim n - 1 - q.1 = 0 ∨ n < Chain418.dim n - 1 - q.1)) :
    ((aTestemunha n)[Chain418.dim n - 1 - q.1]? == some q.2) = true := …
```

**theorem** `Fronteira418.OCustoEAOrdem.a_espelhada_tem_solucao` (proof elided · prova elidida)

> A cadeia espelhada tem solução.

```lean
theorem a_espelhada_tem_solucao {n : ℕ} (hn : 0 < n) : satisfazivel (cadeiaEspelhada n) := …
```

**theorem** `Fronteira418.OCustoEAOrdem.a_espelhada_decide_verdadeiro` (proof elided · prova elidida)

> A resposta da cadeia espelhada é “tem solução”.

```lean
theorem a_espelhada_decide_verdadeiro {n : ℕ} (hn : 0 < n) :
    decideSAT (cadeiaEspelhada n) = true := …
```

**theorem** `Fronteira418.OCustoEAOrdem.comprimento_dos_pares` (proof elided · prova elidida)

```lean
theorem comprimento_dos_pares {α β : Type} (g h : α → β) :
    ∀ l : List α, (l.flatMap fun i => [g i, h i]).length = 2 * l.length
  | [] => rfl
  | a :: l => by
    have ih := …
```

**theorem** `Fronteira418.OCustoEAOrdem.quantas_clausulas` (proof elided · prova elidida)

```lean
theorem quantas_clausulas (n : ℕ) : (cadeiaEspelhada n).length = 2 * n + 2 := …
```

**theorem** `Fronteira418.OCustoEAOrdem.o_comprimento_da_espelhada` (proof elided · prova elidida)

> O comprimento da cadeia espelhada na fita é quadrático em `n`: `L ≤ 20 (n + 1)²`.

```lean
theorem o_comprimento_da_espelhada (n : ℕ) :
    (codificaSoFormula (cadeiaEspelhada n)).length ≤ 20 * (n + 1) ^ 2 := …
```

**theorem** `Fronteira418.OCustoEAOrdem.uma_potencia_de_dois_passa` (proof elided · prova elidida)

> Para todo expoente há `n` em que `2^n` passa de três vezes a potência da cota do comprimento.

```lean
theorem uma_potencia_de_dois_passa (c : ℕ) :
    ∃ n : ℕ, 0 < n ∧ 3 * (20 * (n + 1) ^ 2) ^ c < 2 ^ n := …
```

**theorem** `Fronteira418.OCustoEAOrdem.os_passos_passam_de_toda_potencia_na_largura_tres` (proof elided · prova elidida)

> ★★ **OS PASSOS PASSAM DE TODA POTÊNCIA NA LARGURA TRÊS.** Para todo expoente `c` há `n > 0` tal que, na
> cadeia espelhada (satisfazível, cláusulas de até três lados), a máquina das mortes não escreve a saída em
> `L^c` passos.

```lean
theorem os_passos_passam_de_toda_potencia_na_largura_tres (c : ℕ) :
    ∃ n : ℕ, 0 < n ∧ ∀ (o : Option (List Bool)) (m : ℕ),
      Turing.TM2OutputsInTime mortesTM (codificaSoFormula (cadeiaEspelhada n)) o m →
      (codificaSoFormula (cadeiaEspelhada n)).length ^ c < m := …
```

**theorem** `Fronteira418.OCustoEAOrdem.nenhum_polinomio_e_relogio_na_largura_tres` (proof elided · prova elidida)

> ★★ **NENHUM POLINÔMIO É RELÓGIO NA LARGURA TRÊS.** Não há polinômio `p` tal que, em toda fórmula
> satisfazível de cláusulas de até três lados, a máquina das mortes escreva alguma saída em `p(L)` passos.

```lean
theorem nenhum_polinomio_e_relogio_na_largura_tres (p : Polynomial ℕ) :
    ¬ ∀ f : List (List (ℕ × Bool)), (∀ C ∈ f, C.length ≤ 3) → decideSAT f = true →
      ∃ o : Option (List Bool), Nonempty (Turing.TM2OutputsInTime mortesTM (codificaSoFormula f) o
        (p.eval (codificaSoFormula f).length)) := …
```

**def** `Fronteira418.OCustoEAOrdem.puraNaOrdem`

> A fórmula crua é pura na ordem da fita: a menor letra de uma cláusula nunca é, com o sinal oposto, a
> menor letra de outra.

```lean
def puraNaOrdem (f : List (List (ℕ × Bool))) : Prop :=
  ∀ k : ℕ, ∀ C₁ ∈ f, ∀ C₂ ∈ f, (∀ q ∈ C₁, k ≤ q.1) → (∀ q ∈ C₂, k ≤ q.1) →
    (k, true) ∈ C₁ → (k, false) ∈ C₂ → False
```

**theorem** `Fronteira418.OCustoEAOrdem.a_sombra_so_encolhe` (proof elided · prova elidida)

> **A SOMBRA SÓ ENCOLHE.** Se a menor letra de uma cláusula nunca é, com o sinal oposto, a menor letra
> de outra, então depois de `k` mortes na ordem da fita a sombra é parte da sombra inicial, e as suas letras
> são todas de índice `k` ou maior.

```lean
theorem a_sombra_so_encolhe {L : ℕ} (S₀ : Finset (Finset (Fin L × Bool)))
    (H : ∀ (i : Fin L), ∀ c₁ ∈ S₀, ∀ c₂ ∈ S₀, (∀ p ∈ c₁, i ≤ p.1) → (∀ p ∈ c₂, i ≤ p.1) →
      (i, true) ∈ c₁ → (i, false) ∈ c₂ → False) :
    ∀ k, k ≤ L → mortesS ((List.finRange L).take k) S₀ ⊆ S₀ ∧
      ∀ c ∈ mortesS ((List.finRange L).take k) S₀, ∀ p ∈ c, k ≤ p.1.val := …
```

**theorem** `Fronteira418.OCustoEAOrdem.a_ordem_pura_na_sombra` (proof elided · prova elidida)

> A pureza da fórmula crua passa à sombra que a máquina lê.

```lean
theorem a_ordem_pura_na_sombra (f : List (List (ℕ × Bool))) (hp : puraNaOrdem f) {L : ℕ} (hL : 0 < L)
    (hf : ∀ C ∈ f, ∀ q ∈ C, q.1 < L) :
    ∀ (i : Fin L), ∀ c₁ ∈ sombra (comoCNF L hL f), ∀ c₂ ∈ sombra (comoCNF L hL f),
      (∀ p ∈ c₁, i ≤ p.1) → (∀ p ∈ c₂, i ≤ p.1) → (i, true) ∈ c₁ → (i, false) ∈ c₂ → False := …
```

**theorem** `Fronteira418.OCustoEAOrdem.na_ordem_pura_as_rodadas_nao_crescem` (proof elided · prova elidida)

> Numa fórmula pura na ordem da fita, nenhuma rodada da máquina tem mais vetores que as cláusulas da
> entrada.

```lean
theorem na_ordem_pura_as_rodadas_nao_crescem (f : List (List (ℕ × Bool))) (hp : puraNaOrdem f) :
    ∀ k ≤ (codificaSoFormula f).length,
      (rodada^[k] (inicial (codificaSoFormula f).length f)).length ≤ f.length := …
```

**theorem** `Fronteira418.OCustoEAOrdem.na_ordem_pura_o_relogio_e_polinomial` (proof elided · prova elidida)

> ★ **NA ORDEM PURA O RELÓGIO É POLINOMIAL.** Numa fórmula pura na ordem da fita, a máquina das mortes
> escreve `[decideSAT f]` em `400 (L + 1)⁶` passos.

```lean
theorem na_ordem_pura_o_relogio_e_polinomial (f : List (List (ℕ × Bool))) (hp : puraNaOrdem f) :
    Nonempty (Turing.TM2OutputsInTime mortesTM (codificaSoFormula f)
      (some (codificaSaida (decideSAT f))) (400 * ((codificaSoFormula f).length + 1) ^ 6)) := …
```

**theorem** `Fronteira418.OCustoEAOrdem.a_cadeia_e_pura_na_ordem` (proof elided · prova elidida)

> A cadeia, nas letras originais, é pura na ordem da fita.

```lean
theorem a_cadeia_e_pura_na_ordem {n : ℕ} (hn : 0 < n) : puraNaOrdem (Chain418.chain n) := …
```

**theorem** `Fronteira418.OCustoEAOrdem.na_ordem_original_a_cadeia_sai_em_tempo_polinomial` (proof elided · prova elidida)

> Nas letras originais, a máquina das mortes escreve a resposta da cadeia em `400 (L + 1)⁶` passos.

```lean
theorem na_ordem_original_a_cadeia_sai_em_tempo_polinomial {n : ℕ} (hn : 0 < n) :
    Nonempty (Turing.TM2OutputsInTime mortesTM (codificaSoFormula (Chain418.chain n))
      (some (codificaSaida true))
      (400 * ((codificaSoFormula (Chain418.chain n)).length + 1) ^ 6)) := …
```

**theorem** `Fronteira418.OCustoEAOrdem.espelhar_duas_vezes` (proof elided · prova elidida)

> Espelhar duas vezes devolve a cadeia: a cadeia espelhada é a cadeia com as letras renomeadas por uma
> involução.

```lean
theorem espelhar_duas_vezes (n : ℕ) :
    (cadeiaEspelhada n).map (espelhadaC n) = Chain418.chain n := …
```

**theorem** `Fronteira418.OCustoEAOrdem.a_ordem_e_o_custo` (proof elided · prova elidida)

> ★★★ **A ORDEM É O CUSTO.** Para todo expoente `c` há `n > 0` tal que: a cadeia, nas letras originais,
> sai em `400 (L₀ + 1)⁶` passos da máquina das mortes; e a mesma cadeia com as letras em ordem invertida, que
> tem solução, não sai em `L₁^c` passos.

```lean
theorem a_ordem_e_o_custo (c : ℕ) : ∃ n : ℕ, 0 < n ∧
    Nonempty (Turing.TM2OutputsInTime mortesTM (codificaSoFormula (Chain418.chain n))
      (some (codificaSaida true))
      (400 * ((codificaSoFormula (Chain418.chain n)).length + 1) ^ 6)) ∧
    decideSAT (cadeiaEspelhada n) = true ∧
    ∀ (o : Option (List Bool)) (m : ℕ),
      Turing.TM2OutputsInTime mortesTM (codificaSoFormula (cadeiaEspelhada n)) o m →
      (codificaSoFormula (cadeiaEspelhada n)).length ^ c < m := …
```

### `TGLExt.Fronteira418.OEspelhoNaFita` · v419 · 24 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Fronteira418/OEspelhoNaFita.lean)

> # O espelho na fita: a mesma fronteira, do outro lado
>
> O leitor do espelho e o espelho do código são os de `TGLExt.OCodigoEAMaquinaDeLeitura`
> (`leitorDoEspelho`, `espelhoDoCodigo`): o leitor do espelho lê a lista como “alguma cláusula, toda
> letra”; o espelho troca, em cada letra, a afirmada pela negada.
>
> O que este módulo prova:
>
> 1. A pergunta do outro lado, “o leitor do espelho aceita toda palavra que tem as letras do código”
>    (`aceitaTodaPalavra`), é o avesso da fronteira no código espelhado (`toda_palavra_sse_sem_nome`,
>    `a_tautologia_do_espelho`, `o_outro_lado_e_o_avesso`).
> 2. O espelho é uma máquina polinomial da fita na fita: troca `litT` por `litF` símbolo a símbolo
>    (`o_espelho_na_fita`, `espelhoNaFita`).
> 3. ★★ `a_tautologia_do_espelho_e_a_fronteira`: decidir na fita, com relógio polinomial, se o
>    leitor do espelho aceita toda palavra é o mesmo que `AFronteira`.
> 4. Parede: o critério para “alguma palavra é aceita pelo leitor do espelho” é escrito cláusula a
>    cláusula (`o_criterio_e_alguma_palavra_aceita`, por
>    `para_o_leitor_do_espelho_o_nome_esta_escrito`), mas a resposta dele não decide a fronteira:
>    há duas fórmulas com o critério verdadeiro no código espelhado e respostas opostas
>    (`o_criterio_nao_decide`).
>
> Estatuto: o espelho troca a pergunta “existe palavra aceita” pela pergunta “toda palavra é
> aceita” sem pagar nada, e por isso também não a barateia. `AFronteira` segue [OPEN].

**def** `Fronteira418.OEspelho.aceitaTodaPalavra`

> A pergunta do outro lado: o leitor do espelho aceita toda palavra que tem as letras do
> código.

```lean
noncomputable def aceitaTodaPalavra (g : List (List (ℕ × Bool))) : Bool :=
  decide (∀ bits : List Bool, (∀ C ∈ g, ∀ p ∈ C, p.1 < bits.length) →
    leitorDoEspelho g bits = true)
```

**theorem** `Fronteira418.OEspelho.as_letras_do_espelho` (proof elided · prova elidida)

> O espelho não muda os índices das letras, nos dois sentidos.

```lean
theorem as_letras_do_espelho (f : List (List (ℕ × Bool))) (m : ℕ) :
    (∀ C ∈ espelhoDoCodigo f, ∀ p ∈ C, p.1 < m) ↔ (∀ C ∈ f, ∀ p ∈ C, p.1 < m) := …
```

**theorem** `Fronteira418.OEspelho.toda_palavra_sse_sem_nome` (proof elided · prova elidida)

> ★ A fórmula não tem Nome se e só se, no código espelhado, o leitor do espelho aceita toda
> palavra que tem as letras.

```lean
theorem toda_palavra_sse_sem_nome (f : List (List (ℕ × Bool))) :
    (∀ bits : List Bool, (∀ C ∈ espelhoDoCodigo f, ∀ p ∈ C, p.1 < bits.length) →
        leitorDoEspelho (espelhoDoCodigo f) bits = true) ↔ decideSAT f = false := …
```

**theorem** `Fronteira418.OEspelho.a_tautologia_do_espelho` (proof elided · prova elidida)

> ★ **A TAUTOLOGIA DO ESPELHO.** No código espelhado, a pergunta do outro lado é o avesso da
> fronteira.

```lean
theorem a_tautologia_do_espelho (f : List (List (ℕ × Bool))) :
    aceitaTodaPalavra (espelhoDoCodigo f) = !decideSAT f := …
```

**theorem** `Fronteira418.OEspelho.o_outro_lado_e_o_avesso` (proof elided · prova elidida)

> Em todo código, a pergunta do outro lado é o avesso da fronteira no código espelhado.

```lean
theorem o_outro_lado_e_o_avesso (g : List (List (ℕ × Bool))) :
    aceitaTodaPalavra g = !decideSAT (espelhoDoCodigo g) := …
```

**def** `Fronteira418.OEspelho.trocaSinal`

> O espelho de um símbolo: troca a letra afirmada pela negada e deixa os outros.

```lean
def trocaSinal : Simbolo → Simbolo
  | .tick => .tick
  | .litT => .litF
  | .litF => .litT
  | .fimC => .fimC
  | .fimF => .fimF
  | .sep => .sep
  | .um => .um
  | .zero => .zero
```

**theorem** `Fronteira418.OEspelho.o_literal_no_espelho` (proof elided · prova elidida)

```lean
theorem o_literal_no_espelho (p : ℕ × Bool) :
    codificaLiteral (p.1, !p.2) = (codificaLiteral p).map trocaSinal := …
```

**theorem** `Fronteira418.OEspelho.as_letras_no_espelho` (proof elided · prova elidida)

```lean
theorem as_letras_no_espelho (C : List (ℕ × Bool)) :
    (C.map fun p : ℕ × Bool => (p.1, !p.2)).flatMap codificaLiteral =
      (C.flatMap codificaLiteral).map trocaSinal := …
```

**theorem** `Fronteira418.OEspelho.a_clausula_na_fita_do_espelho` (proof elided · prova elidida)

```lean
theorem a_clausula_na_fita_do_espelho (C : List (ℕ × Bool)) :
    codificaClausula (C.map fun p : ℕ × Bool => (p.1, !p.2)) =
      (codificaClausula C).map trocaSinal := …
```

**theorem** `Fronteira418.OEspelho.as_clausulas_no_espelho` (proof elided · prova elidida)

```lean
theorem as_clausulas_no_espelho (f : List (List (ℕ × Bool))) :
    (espelhoDoCodigo f).flatMap codificaClausula = (f.flatMap codificaClausula).map trocaSinal := …
```

**theorem** `Fronteira418.OEspelho.o_espelho_na_fita` (proof elided · prova elidida)

> ★ O espelho na fita é a troca do sinal, símbolo a símbolo.

```lean
theorem o_espelho_na_fita (f : List (List (ℕ × Bool))) :
    codificaSoFormula (espelhoDoCodigo f) = (codificaSoFormula f).map trocaSinal := …
```

**def** `Fronteira418.OEspelho.corpoEspelho`

> O corpo do laço do espelho: um símbolo por símbolo.

```lean
def corpoEspelho : LoopBody Simbolo Simbolo where
  emit s := [trocaSinal s]
  cost _ := 1
  emit_length_le_cost := by
    intro s
    simp
```

**theorem** `Fronteira418.OEspelho.o_corpo_e_a_troca` (proof elided · prova elidida)

```lean
theorem o_corpo_e_a_troca (l : List Simbolo) :
    l.flatMap corpoEspelho.emit = l.map trocaSinal := …
```

**def** `Fronteira418.OEspelho.trocaSaida`

> Troca a codificação da saída quando as palavras coincidem.

```lean
noncomputable def trocaSaida {α β β' Γ Δ : Type} {ea : α → List Γ} {eb : β → List Δ}
    {eb' : β' → List Δ} {f : α → β} {f' : α → β'}
    (C : Turing.TM2ComputableInPolyTime ea eb f) (h : ∀ a, eb (f a) = eb' (f' a)) :
    Turing.TM2ComputableInPolyTime ea eb' f' where
  tm := C.tm
  inputAlphabet := C.inputAlphabet
  outputAlphabet := C.outputAlphabet
  time := C.time
  outputsFun a := by
    rw [← h a]
    exact C.outputsFun a
```

**def** `Fronteira418.OEspelho.espelhoCru`

> O laço do espelho, lido sobre a fórmula.

```lean
noncomputable def espelhoCru :
    Turing.TM2ComputableInPolyTime codificaSoFormula
      (fun f => (codificaSoFormula f).flatMap corpoEspelho.emit) id :=
  let B := boundedLoop_computableInPolyTime corpoEspelho
  { tm := B.tm
    inputAlphabet := B.inputAlphabet
    outputAlphabet := B.outputAlphabet
    time := B.time
    outputsFun := fun f => B.outputsFun (codificaSoFormula f) }
```

**def** `Fronteira418.OEspelho.espelhoNaFita`

> ★ O espelho é uma máquina polinomial da fita na fita.

```lean
noncomputable def espelhoNaFita :
    Turing.TM2ComputableInPolyTime codificaSoFormula codificaSoFormula espelhoDoCodigo :=
  trocaSaida espelhoCru (fun f => by
    show (codificaSoFormula f).flatMap corpoEspelho.emit = codificaSoFormula (espelhoDoCodigo f)
    rw [o_corpo_e_a_troca, o_espelho_na_fita])
```

**theorem** `Fronteira418.OEspelho.o_decisor_responde_o_outro_lado` (proof elided · prova elidida)

> ★ Do decisor polinomial sai a máquina polinomial da pergunta do outro lado.

```lean
theorem o_decisor_responde_o_outro_lado
    (D : Turing.TM2ComputableInPolyTime codificaSoFormula codificaSaida decideSAT) :
    Nonempty (Turing.TM2ComputableInPolyTime codificaSoFormula codificaSaida aceitaTodaPalavra) := …
```

**theorem** `Fronteira418.OEspelho.o_outro_lado_decide` (proof elided · prova elidida)

> ★ Da máquina polinomial da pergunta do outro lado sai o decisor polinomial.

```lean
theorem o_outro_lado_decide
    (T : Turing.TM2ComputableInPolyTime codificaSoFormula codificaSaida aceitaTodaPalavra) :
    AFronteira := …
```

**theorem** `Fronteira418.OEspelho.a_tautologia_do_espelho_e_a_fronteira` (proof elided · prova elidida)

> ★★ **A TAUTOLOGIA DO ESPELHO É A FRONTEIRA.** Decidir na fita, com relógio polinomial, se o
> leitor do espelho aceita toda palavra é o mesmo que `AFronteira`.

```lean
theorem a_tautologia_do_espelho_e_a_fronteira :
    AFronteira ↔
      Nonempty (Turing.TM2ComputableInPolyTime codificaSoFormula codificaSaida aceitaTodaPalavra) := …
```

**def** `Fronteira418.OEspelho.criterioDoEspelho`

> O critério para “alguma palavra é aceita pelo leitor do espelho”: alguma cláusula sem a
> mesma letra afirmada e negada.

```lean
def criterioDoEspelho (g : List (List (ℕ × Bool))) : Prop :=
  ∃ C ∈ g, ∀ p ∈ C, ∀ q ∈ C, p.1 = q.1 → p.2 = q.2
```

**theorem** `Fronteira418.OEspelho.o_criterio_e_alguma_palavra_aceita` (proof elided · prova elidida)

> O critério vale se e só se o leitor do espelho aceita alguma palavra.

```lean
theorem o_criterio_e_alguma_palavra_aceita (g : List (List (ℕ × Bool))) :
    criterioDoEspelho g ↔ ∃ bits : List Bool, leitorDoEspelho g bits = true := …
```

**theorem** `Fronteira418.OEspelho.a_contradicao_nao_tem_nome` (proof elided · prova elidida)

> A fórmula `x₀ ∧ ¬x₀` não tem Nome.

```lean
theorem a_contradicao_nao_tem_nome : decideSAT [[(0, true)], [(0, false)]] = false := …
```

**theorem** `Fronteira418.OEspelho.a_letra_tem_nome` (proof elided · prova elidida)

> A fórmula `x₀` tem Nome.

```lean
theorem a_letra_tem_nome : decideSAT [[(0, true)]] = true := …
```

**theorem** `Fronteira418.OEspelho.o_criterio_nao_decide` (proof elided · prova elidida)

> ★ **PAREDE: O CRITÉRIO DO ESPELHO NÃO DECIDE.** O critério vale no código espelhado de `x₀`
> e no de `x₀ ∧ ¬x₀`, que têm respostas opostas; nenhuma leitura do critério dá a fronteira.

```lean
theorem o_criterio_nao_decide :
    criterioDoEspelho (espelhoDoCodigo [[(0, true)], [(0, false)]]) ∧
      criterioDoEspelho (espelhoDoCodigo [[(0, true)]]) ∧
      decideSAT [[(0, true)], [(0, false)]] ≠ decideSAT [[(0, true)]] ∧
      ¬ ∃ r : Prop → Bool, ∀ f, decideSAT f = r (criterioDoEspelho (espelhoDoCodigo f)) := …
```

### `TGLExt.Fronteira418.OFluxoEOLindblad` · v419 · 7 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Fronteira418/OFluxoEOLindblad.lean)

> # O fluxo da Lagrangiana é o passo sem salto do Lindblad da fronteira, e é o peso de Gibbs
>
> O fluxo de `QWEN.ConexaoKMSGKLS` (`v x ↦ (1 − β_TGL)^{L(x,0)} v x`) e o passo de `OPassoEOLindblad` (o passo
> sem salto de cada cláusula, com o salto `√β_TGL · K_C`) são o mesmo fluxo sobre os pesos das `2ⁿ`
> atribuições.
>
> * `★ a_lagrangiana_sem_multiplicadores_e_o_custo`: `L(x, 0) = custoCNF φ x`, o número de cláusulas violadas.
> * `★ o_fluxo_e_a_populacao_do_passo_sem_salto`: depois de `k` passos, o fluxo aplicado à diagonal de `ρ` é
>   a diagonal de `ρ` depois de `k` passos sem salto. O fluxo é a evolução das populações no ramo sem salto.
> * `★ o_fluxo_e_o_peso_de_gibbs`: partindo do vetor de uns, o peso de `x` depois de `k` passos é
>   `exp(−s · custoCNF φ x)` com `s = k · (−ln(1 − β_TGL))`. Cada passo soma `−ln(1 − β_TGL)` ao tempo pago.
> * `a_soma_do_fluxo_e_a_particao` e `a_soma_do_fluxo_e_o_traco`: a soma lida do fluxo é a partição da casa
>   nesse tempo pago, e é o traço do estado depois de `k` passos sem salto, partindo da identidade.
> * `★ no_fluxo_bastam_passos_lineares`: com `k > n · ln 2 / β_TGL`, a soma lida do fluxo decide toda fórmula
>   de `n` variáveis. É `OPassoEOFim.bastam_passos_lineares` dito no fluxo.
>
> O QUE ISTO DIZ E O QUE NÃO DIZ: o peso de Gibbs da fórmula e o ramo sem salto do Lindblad da fronteira são
> um fluxo só, sobre os `2ⁿ` pesos. O ramo sem salto não preserva o traço: a soma lida cai; o gerador
> completo devolve no salto o que o passo tirou
> (`OLindbladDaFronteiraEmH4.o_passo_sem_salto_e_o_que_o_salto_devolve`). Que o peso de Gibbs seja um estado
> KMS é o caso geral de `FiniteTomita`, não instanciado aqui. O fluxo age sobre os `2ⁿ` pesos de uma vez;
> contar passos não é contar letras de máquina. Nada aqui move `AFronteira` ([OPEN]). Sem sorry, sem axiom.

**theorem** `Fronteira418.OFluxoEOLindblad.violacao_eq_ite` (proof elided · prova elidida)

> A violação de uma cláusula vale `0` quando a atribuição a satisfaz e `1` quando a viola.

```lean
theorem violacao_eq_ite (C : Clausula n) (x : Fin n → Bool) :
    QWEN.violacao C x = if satisfeita C x then 0 else 1 := …
```

**theorem** `Fronteira418.OFluxoEOLindblad.a_lagrangiana_sem_multiplicadores_e_o_custo` (proof elided · prova elidida)

> ★ Sem multiplicadores, a Lagrangiana é o custo da fórmula: o número de cláusulas violadas.

```lean
theorem a_lagrangiana_sem_multiplicadores_e_o_custo (φ : QWEN.Formula n) (x : Fin n → Bool) :
    QWEN.lagrangiana φ x (fun _ => 0) = (custoCNF φ x : ℝ) := …
```

**theorem** `Fronteira418.OFluxoEOLindblad.o_fluxo_e_a_populacao_do_passo_sem_salto` (proof elided · prova elidida)

> ★ O fluxo é a população do ramo sem salto: depois de `k` passos, o fluxo aplicado à diagonal de `ρ` é
>     a diagonal de `ρ` depois de `k` passos sem salto do Lindblad da fronteira.

```lean
theorem o_fluxo_e_a_populacao_do_passo_sem_salto (c : TGLExt.TGLCoupling) (φ : QWEN.Formula n) (k : ℕ)
    (ρ : Matrix (Fin n → Bool) (Fin n → Bool) ℂ) (x : Fin n → Bool) :
    (QWEN.fluxo c φ)^[k] (fun y => ρ y y) x
      = ((TGLExt.OPassoEOLindblad.passoDaFormula (β_TGL c) φ)^[k] ρ) x x := …
```

**theorem** `Fronteira418.OFluxoEOLindblad.o_fluxo_e_o_peso_de_gibbs` (proof elided · prova elidida)

> ★ O fluxo é o peso de Gibbs: partindo do vetor de uns, o peso de `x` depois de `k` passos é
>     `exp(−s · custoCNF φ x)` no tempo pago `s = k · (−ln(1 − β_TGL))`.

```lean
theorem o_fluxo_e_o_peso_de_gibbs (c : TGLExt.TGLCoupling) (φ : QWEN.Formula n) (k : ℕ)
    (x : Fin n → Bool) :
    (QWEN.fluxo c φ)^[k] (fun _ => 1) x
      = ((Real.exp (-(((k : ℝ) * (-Real.log (1 - β_TGL c))) * (custoCNF φ x : ℝ))) : ℝ) : ℂ) := …
```

**theorem** `Fronteira418.OFluxoEOLindblad.a_soma_do_fluxo_e_a_particao` (proof elided · prova elidida)

> A soma lida do fluxo é a partição da casa no tempo pago `k · (−ln(1 − β_TGL))`.

```lean
theorem a_soma_do_fluxo_e_a_particao (c : TGLExt.TGLCoupling) (φ : QWEN.Formula n) (k : ℕ) :
    ∑ x : Fin n → Bool, (QWEN.fluxo c φ)^[k] (fun _ => 1) x
      = ((particao (custoCNF φ) ((k : ℝ) * (-Real.log (1 - β_TGL c))) : ℝ) : ℂ) := …
```

**theorem** `Fronteira418.OFluxoEOLindblad.a_soma_do_fluxo_e_o_traco` (proof elided · prova elidida)

> A soma lida do fluxo é o traço do estado depois de `k` passos sem salto, partindo da identidade.

```lean
theorem a_soma_do_fluxo_e_o_traco (c : TGLExt.TGLCoupling) (φ : QWEN.Formula n) (k : ℕ) :
    ∑ x : Fin n → Bool, (QWEN.fluxo c φ)^[k] (fun _ => 1) x
      = ((TGLExt.OPassoEOLindblad.passoDaFormula (β_TGL c) φ)^[k] 1).trace := …
```

**theorem** `Fronteira418.OFluxoEOLindblad.no_fluxo_bastam_passos_lineares` (proof elided · prova elidida)

> ★ No fluxo bastam passos lineares: com `k > n · ln 2 / β_TGL`, a soma lida do fluxo decide toda fórmula
>     de `n` variáveis.

```lean
theorem no_fluxo_bastam_passos_lineares (c : TGLExt.TGLCoupling) (n : ℕ) (k : ℕ)
    (hk : (n : ℝ) * Real.log 2 / β_TGL c < k) (φ : QWEN.Formula n) :
    SAT φ ↔ 1 ≤ (∑ x : Fin n → Bool, (QWEN.fluxo c φ)^[k] (fun _ => 1) x).re := …
```

### `TGLExt.Fronteira418.OOtimoEOPerfeito` · v419 · 47 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Fronteira418/OOtimoEOPerfeito.lean)

> # O ótimo e o perfeito: o decideSAT que se contenta com 98,8%
>
> Duas leituras de «otimizar até 98,8% e não buscar os 100%», cada uma com o que é teorema e o que é
> parede. A verificação é sempre a da fita, `verificaNaFita`.
>
> **Primeira leitura: a fração das cláusulas.** `satisfeitas f bs` conta as cláusulas de `f` que a
> leitura `bs` cumpre.
>
> * ★ `a_metade_e_garantida`: sem cláusula vazia, uma das duas leituras constantes (tudo verdadeiro,
>   tudo falso) cumpre ao menos metade das cláusulas. Não há busca.
> * parede `o_otimo_nao_e_o_nome`: para toda fração `a/b < 1` há fórmula sem Nome com uma leitura
>   que cumpre ao menos `a/b` das cláusulas. O bit «alguma leitura cumpre 98,8%» não é `decideSAT`.
> * ★★ `o_limiar_e_o_nome`: para `0 < a ≤ b`, a fórmula acolchoada `acolchoa a b f` (`a` cópias de
>   `f` e `(b − a)·m` cláusulas vazias, `m` o número de cláusulas de `f`; comprimento `b·m`) tem
>   leitura que cumpre ao menos `a/b` das suas cláusulas se e somente se `f` tem Nome.
>   ★ `o_bit_do_limiar_e_o_decideSAT`: o bit do limiar na fórmula acolchoada é `decideSAT f`.
>   Decidir se o ótimo chega a 98,8% é decidir o Nome.
> * [KNOWN], fora do kernel: em 3-SAT, garantir em tempo polinomial mais que 7/8 das cláusulas nas
>   fórmulas com Nome já é NP-difícil (Håstad, pelo teorema PCP). Garantir 98,8% fica além dessa
>   parede.
>
> **Segunda leitura: a probabilidade de acerto.** Um procedimento com moeda `A f r` propõe uma
> leitura para cada lance `r` de um tipo finito `R`; o lance acha quando a leitura passa na
> verificação da fita.
>
> * `sem_falso_positivo`: o que acha é Nome.
> * ★★ `a_repeticao_apaga_o_erro`: se, em toda fórmula com Nome, no máximo 12 de cada 1000 lances
>   não acham, então a resposta de `k` lances independentes (`repete`: acha em algum) erra em no
>   máximo uma fração `2^(−6k)` das sequências de lances, e nunca erra nas fórmulas sem Nome.
>   O 1,2% final custa `k` repetições.
> * parede `o_acerto_medio_depende_da_amostra`: a máquina constante `true` acerta 988 de 1000
>   fórmulas de uma amostra, e a constante `false` acerta 988 de 1000 de outra; nenhuma das duas lê a
>   fórmula, e as duas erram em alguma. Acerto médio, sem dizer em quais fórmulas, não é decisão.
> * [KNOWN], fora do kernel: um procedimento polinomial com moeda que ache o Nome com chance de ao
>   menos 98,8% em toda fórmula com Nome põe NP dentro de RP. Essa pergunta está aberta e não é
>   `AFronteira`, que pede máquina sem moeda.
>
> Limite: nenhuma máquina na fita é escrita aqui, nem para o limiar nem para a repetição; o
> acolchoamento é linear, mas a sua escrita na fita não está tipada. `AFronteira` segue [OPEN].
>
> Sem sorry, sem axioma novo.

**def** `Fronteira418.OOtimo.cumpre`

> A cláusula `C` cumprida pela leitura `bs`: a mesma conta de `verificaNaFita`.

```lean
def cumpre (bs : List Bool) (C : List (ℕ × Bool)) : Bool :=
  C.any fun p => (bs[p.1]? == some p.2)
```

**theorem** `Fronteira418.OOtimo.verificaNaFita_eq` (proof elided · prova elidida)

```lean
theorem verificaNaFita_eq (f : List (List (ℕ × Bool))) (bs : List Bool) :
    verificaNaFita f bs = f.all (cumpre bs) := …
```

**def** `Fronteira418.OOtimo.satisfeitas`

> Quantas cláusulas de `f` a leitura `bs` cumpre.

```lean
def satisfeitas (f : List (List (ℕ × Bool))) (bs : List Bool) : ℕ := f.countP (cumpre bs)
```

**theorem** `Fronteira418.OOtimo.satisfeitas_le` (proof elided · prova elidida)

```lean
theorem satisfeitas_le (f : List (List (ℕ × Bool))) (bs : List Bool) :
    satisfeitas f bs ≤ f.length := …
```

**theorem** `Fronteira418.OOtimo.tudo_cumprido` (proof elided · prova elidida)

> Todas as cláusulas cumpridas é a verificação da fita.

```lean
theorem tudo_cumprido (f : List (List (ℕ × Bool))) (bs : List Bool) :
    satisfeitas f bs = f.length ↔ verificaNaFita f bs = true := …
```

**theorem** `Fronteira418.OOtimo.satisfeitas_append` (proof elided · prova elidida)

```lean
theorem satisfeitas_append (f g : List (List (ℕ × Bool))) (bs : List Bool) :
    satisfeitas (f ++ g) bs = satisfeitas f bs + satisfeitas g bs := …
```

**def** `Fronteira418.OOtimo.alcance`

> Toda letra de `f` fica abaixo deste alcance.

```lean
def alcance (f : List (List (ℕ × Bool))) : ℕ := (f.flatten.map Prod.fst).foldr max 0 + 1
```

**theorem** `Fronteira418.OOtimo.le_foldr_max`

```lean
theorem le_foldr_max : ∀ (l : List ℕ) (x : ℕ), x ∈ l → x ≤ l.foldr max 0
  | [], _, h => by simp at h
  | a :: l, x, h => by
    rw [List.foldr_cons]
    rcases List.mem_cons.mp h with rfl | h
    · exact le_max_left _ _
    · exact le_trans (le_foldr_max l x h) (le_max_right _ _)
```

**theorem** `Fronteira418.OOtimo.letra_no_alcance` (proof elided · prova elidida)

```lean
theorem letra_no_alcance (f : List (List (ℕ × Bool))) (C : List (ℕ × Bool)) (hC : C ∈ f)
    (q : ℕ × Bool) (hq : q ∈ C) : q.1 < alcance f := …
```

**def** `Fronteira418.OOtimo.constante`

> A leitura constante `v`, longa o bastante para cobrir todas as letras de `f`.

```lean
def constante (f : List (List (ℕ × Bool))) (v : Bool) : List Bool := List.replicate (alcance f) v
```

**theorem** `Fronteira418.OOtimo.constante_le` (proof elided · prova elidida)

```lean
theorem constante_le (f : List (List (ℕ × Bool))) (v : Bool) (i : ℕ) (hi : i < alcance f) :
    (constante f v)[i]? = some v := …
```

**theorem** `Fronteira418.OOtimo.uma_das_constantes` (proof elided · prova elidida)

> Toda cláusula não vazia é cumprida por uma das duas leituras constantes.

```lean
theorem uma_das_constantes (f : List (List (ℕ × Bool))) (C : List (ℕ × Bool)) (hC : C ∈ f)
    (hne : C ≠ []) :
    cumpre (constante f true) C = true ∨ cumpre (constante f false) C = true := …
```

**theorem** `Fronteira418.OOtimo.soma_cobre` (proof elided · prova elidida)

```lean
theorem soma_cobre (f : List (List (ℕ × Bool))) (p q : List (ℕ × Bool) → Bool)
    (h : ∀ C ∈ f, p C = true ∨ q C = true) : f.length ≤ f.countP p + f.countP q := …
```

**theorem** `Fronteira418.OOtimo.a_metade_e_garantida` (proof elided · prova elidida)

> ★ **A METADE É GARANTIDA.** Sem cláusula vazia, uma das leituras constantes cumpre ao menos
> metade das cláusulas.

```lean
theorem a_metade_e_garantida (f : List (List (ℕ × Bool))) (hf : ∀ C ∈ f, C ≠ []) :
    f.length ≤ 2 * max (satisfeitas f (constante f true)) (satisfeitas f (constante f false)) := …
```

**def** `Fronteira418.OOtimo.quaseTudo`

> O contra-exemplo: `x₀`, `¬x₀` e `b` cópias de `x₀`.

```lean
def quaseTudo (b : ℕ) : List (List (ℕ × Bool)) :=
  [(0, true)] :: [(0, false)] :: List.replicate b [(0, true)]
```

**theorem** `Fronteira418.OOtimo.quaseTudo_sem_nome` (proof elided · prova elidida)

```lean
theorem quaseTudo_sem_nome (b : ℕ) : ¬ satisfazivel (quaseTudo b) := …
```

**theorem** `Fronteira418.OOtimo.quaseTudo_conta` (proof elided · prova elidida)

```lean
theorem quaseTudo_conta (b : ℕ) : satisfeitas (quaseTudo b) [true] = b + 1 := …
```

**theorem** `Fronteira418.OOtimo.quaseTudo_comprimento` (proof elided · prova elidida)

```lean
theorem quaseTudo_comprimento (b : ℕ) : (quaseTudo b).length = b + 2 := …
```

**theorem** `Fronteira418.OOtimo.o_otimo_nao_e_o_nome` (proof elided · prova elidida)

> Parede: **O ÓTIMO NÃO É O NOME.** Para toda fração `a/b < 1` há fórmula sem Nome e leitura
> que cumpre ao menos `a/b` das cláusulas.

```lean
theorem o_otimo_nao_e_o_nome (a b : ℕ) (hab : a < b) :
    ∃ f, ¬ satisfazivel f ∧ ∃ bs, a * f.length ≤ b * satisfeitas f bs := …
```

**theorem** `Fronteira418.OOtimo.o_otimo_de_noventa_e_oito_e_oito_nao_e_o_nome` (proof elided · prova elidida)

> A parede em 98,8%.

```lean
theorem o_otimo_de_noventa_e_oito_e_oito_nao_e_o_nome :
    ∃ f, ¬ satisfazivel f ∧ ∃ bs, 988 * f.length ≤ 1000 * satisfeitas f bs := …
```

**def** `Fronteira418.OOtimo.acolchoa`

> O acolchoamento: `a` cópias de `f` e `(b − a)·m` cláusulas vazias, `m` o número de cláusulas
> de `f`.

```lean
def acolchoa (a b : ℕ) (f : List (List (ℕ × Bool))) : List (List (ℕ × Bool)) :=
  (List.replicate a f).flatten ++ List.replicate ((b - a) * f.length) []
```

**theorem** `Fronteira418.OOtimo.satisfeitas_copias` (proof elided · prova elidida)

```lean
theorem satisfeitas_copias (a : ℕ) (f : List (List (ℕ × Bool))) (bs : List Bool) :
    satisfeitas (List.replicate a f).flatten bs = a * satisfeitas f bs := …
```

**theorem** `Fronteira418.OOtimo.comprimento_copias` (proof elided · prova elidida)

```lean
theorem comprimento_copias (a : ℕ) (f : List (List (ℕ × Bool))) :
    ((List.replicate a f).flatten).length = a * f.length := …
```

**theorem** `Fronteira418.OOtimo.satisfeitas_vazias` (proof elided · prova elidida)

```lean
theorem satisfeitas_vazias (n : ℕ) (bs : List Bool) :
    satisfeitas (List.replicate n ([] : List (ℕ × Bool))) bs = 0 := …
```

**theorem** `Fronteira418.OOtimo.satisfeitas_acolchoa` (proof elided · prova elidida)

```lean
theorem satisfeitas_acolchoa (a b : ℕ) (f : List (List (ℕ × Bool))) (bs : List Bool) :
    satisfeitas (acolchoa a b f) bs = a * satisfeitas f bs := …
```

**theorem** `Fronteira418.OOtimo.comprimento_acolchoa` (proof elided · prova elidida)

> O acolchoamento é linear: `b·m` cláusulas.

```lean
theorem comprimento_acolchoa (a b : ℕ) (hab : a ≤ b) (f : List (List (ℕ × Bool))) :
    (acolchoa a b f).length = b * f.length := …
```

**theorem** `Fronteira418.OOtimo.o_limiar_e_o_nome` (proof elided · prova elidida)

> ★★ **O LIMIAR É O NOME.** Para `0 < a ≤ b`, alguma leitura cumpre ao menos `a/b` das cláusulas
> da fórmula acolchoada se e somente se `f` tem Nome.

```lean
theorem o_limiar_e_o_nome (a b : ℕ) (ha : 0 < a) (hab : a ≤ b) (f : List (List (ℕ × Bool))) :
    satisfazivel f ↔ ∃ bs, a * (acolchoa a b f).length ≤ b * satisfeitas (acolchoa a b f) bs := …
```

**theorem** `Fronteira418.OOtimo.o_limiar_de_noventa_e_oito_e_oito` (proof elided · prova elidida)

> O limiar em 98,8%.

```lean
theorem o_limiar_de_noventa_e_oito_e_oito (f : List (List (ℕ × Bool))) :
    satisfazivel f ↔
      ∃ bs, 988 * (acolchoa 988 1000 f).length ≤ 1000 * satisfeitas (acolchoa 988 1000 f) bs := …
```

**theorem** `Fronteira418.OOtimo.o_bit_do_limiar_e_o_decideSAT` (proof elided · prova elidida)

> ★ **O BIT DO LIMIAR É O decideSAT.**

```lean
theorem o_bit_do_limiar_e_o_decideSAT (a b : ℕ) (ha : 0 < a) (hab : a ≤ b)
    (f : List (List (ℕ × Bool))) :
    decide (∃ bs, a * (acolchoa a b f).length ≤ b * satisfeitas (acolchoa a b f) bs) =
      decideSAT f := …
```

**def** `Fronteira418.OOtimo.acha`

> O lance `r` acha: a leitura proposta passa na verificação da fita.

```lean
def acha (A : List (List (ℕ × Bool)) → R → List Bool) (f : List (List (ℕ × Bool))) (r : R) : Bool :=
  verificaNaFita f (A f r)
```

**theorem** `Fronteira418.OOtimo.sem_falso_positivo` (proof elided · prova elidida)

> O que acha é Nome.

```lean
theorem sem_falso_positivo (A : List (List (ℕ × Bool)) → R → List Bool)
    (f : List (List (ℕ × Bool))) (r : R) (h : acha A f r = true) : satisfazivel f := …
```

**def** `Fronteira418.OOtimo.falhas`

> Os lances que não acham.

```lean
def falhas [Fintype R] (A : List (List (ℕ × Bool)) → R → List Bool)
    (f : List (List (ℕ × Bool))) : Finset R :=
  Finset.univ.filter fun r => acha A f r = false
```

**def** `Fronteira418.OOtimo.falhasEm`

> As sequências de `k` lances que não acham nenhuma vez.

```lean
def falhasEm [Fintype R] (k : ℕ) (A : List (List (ℕ × Bool)) → R → List Bool) (f : List (List (ℕ × Bool))) :
    Finset (Fin k → R) :=
  Fintype.piFinset fun _ => falhas A f
```

**theorem** `Fronteira418.OOtimo.mem_falhasEm` (proof elided · prova elidida)

```lean
theorem mem_falhasEm [Fintype R] (k : ℕ) (A : List (List (ℕ × Bool)) → R → List Bool)
    (f : List (List (ℕ × Bool))) (rs : Fin k → R) :
    rs ∈ falhasEm k A f ↔ ∀ i, acha A f (rs i) = false := …
```

**theorem** `Fronteira418.OOtimo.quantas_falhas` (proof elided · prova elidida)

```lean
theorem quantas_falhas [Fintype R] (k : ℕ) (A : List (List (ℕ × Bool)) → R → List Bool)
    (f : List (List (ℕ × Bool))) : (falhasEm k A f).card = (falhas A f).card ^ k := …
```

**def** `Fronteira418.OOtimo.repete`

> A resposta de `k` lances: acha em algum.

```lean
def repete (k : ℕ) (A : List (List (ℕ × Bool)) → R → List Bool) (f : List (List (ℕ × Bool)))
    (rs : Fin k → R) : Bool :=
  decide (∃ i, acha A f (rs i) = true)
```

**theorem** `Fronteira418.OOtimo.repete_erra_so_nas_falhas` (proof elided · prova elidida)

> A repetição só erra quando nenhum lance acha.

```lean
theorem repete_erra_so_nas_falhas [Fintype R] (k : ℕ) (A : List (List (ℕ × Bool)) → R → List Bool)
    (f : List (List (ℕ × Bool))) (rs : Fin k → R) (h : repete k A f rs ≠ decideSAT f) :
    rs ∈ falhasEm k A f := …
```

**theorem** `Fronteira418.OOtimo.sem_nome_nunca_erra` (proof elided · prova elidida)

> Sem Nome, a repetição nunca erra.

```lean
theorem sem_nome_nunca_erra (k : ℕ) (A : List (List (ℕ × Bool)) → R → List Bool)
    (f : List (List (ℕ × Bool))) (hs : ¬ satisfazivel f) (rs : Fin k → R) :
    repete k A f rs = decideSAT f := …
```

**theorem** `Fronteira418.OOtimo.as_falhas_se_multiplicam` (proof elided · prova elidida)

> As falhas de `k` lances, contadas: `(12/1000)^k`.

```lean
theorem as_falhas_se_multiplicam [Fintype R] (k : ℕ) (A : List (List (ℕ × Bool)) → R → List Bool)
    (f : List (List (ℕ × Bool))) (hA : 1000 * (falhas A f).card ≤ 12 * Fintype.card R) :
    1000 ^ k * (falhasEm k A f).card ≤ 12 ^ k * Fintype.card R ^ k := …
```

**theorem** `Fronteira418.OOtimo.as_falhas_caem` (proof elided · prova elidida)

> `(12/1000)^k ≤ 2^(−6k)`.

```lean
theorem as_falhas_caem [Fintype R] (k : ℕ) (A : List (List (ℕ × Bool)) → R → List Bool)
    (f : List (List (ℕ × Bool))) (hA : 1000 * (falhas A f).card ≤ 12 * Fintype.card R) :
    64 ^ k * (falhasEm k A f).card ≤ Fintype.card R ^ k := …
```

**theorem** `Fronteira418.OOtimo.a_repeticao_apaga_o_erro` (proof elided · prova elidida)

> ★★ **A REPETIÇÃO APAGA O ERRO.** Se, em toda fórmula com Nome, no máximo 12 de cada 1000
> lances não acham, a resposta de `k` lances erra em no máximo `|R|^k / 64^k` das sequências de
> lances (a fração `2^(−6k)`); nas fórmulas sem Nome não erra em nenhuma.

```lean
theorem a_repeticao_apaga_o_erro [Fintype R] (k : ℕ) (A : List (List (ℕ × Bool)) → R → List Bool)
    (f : List (List (ℕ × Bool)))
    (hA : satisfazivel f → 1000 * (falhas A f).card ≤ 12 * Fintype.card R) :
    64 ^ k * (Finset.univ.filter fun rs : Fin k → R => repete k A f rs ≠ decideSAT f).card ≤
      Fintype.card R ^ k := …
```

**def** `Fronteira418.OOtimo.amostraComNome`

> Uma amostra de 1000 fórmulas: 988 vazias (com Nome) e 12 com a cláusula vazia (sem Nome).

```lean
def amostraComNome : List (List (List (ℕ × Bool))) :=
  List.replicate 988 [] ++ List.replicate 12 [[]]
```

**def** `Fronteira418.OOtimo.amostraSemNome`

> A amostra espelhada: 988 sem Nome e 12 com Nome.

```lean
def amostraSemNome : List (List (List (ℕ × Bool))) :=
  List.replicate 988 [[]] ++ List.replicate 12 []
```

**theorem** `Fronteira418.OOtimo.comprimento_da_amostra` (proof elided · prova elidida)

```lean
theorem comprimento_da_amostra (n m : ℕ) (a b : List (List (ℕ × Bool))) :
    (List.replicate n a ++ List.replicate m b).length = n + m := …
```

**theorem** `Fronteira418.OOtimo.a_constante_verdadeira_acerta` (proof elided · prova elidida)

> A máquina constante `true` acerta as `n` fórmulas vazias e erra as `m` com a cláusula vazia.

```lean
theorem a_constante_verdadeira_acerta (n m : ℕ) :
    (List.replicate n ([] : List (List (ℕ × Bool))) ++ List.replicate m [[]]).countP
      (fun f => decideSAT f == true) = n := …
```

**theorem** `Fronteira418.OOtimo.a_constante_falsa_acerta` (proof elided · prova elidida)

> A máquina constante `false` acerta as `n` fórmulas com a cláusula vazia e erra as `m` vazias.

```lean
theorem a_constante_falsa_acerta (n m : ℕ) :
    (List.replicate n ([[]] : List (List (ℕ × Bool))) ++ List.replicate m []).countP
      (fun f => decideSAT f == false) = n := …
```

**theorem** `Fronteira418.OOtimo.o_acerto_medio_depende_da_amostra` (proof elided · prova elidida)

> Parede: **O ACERTO MÉDIO DEPENDE DA AMOSTRA.** A máquina constante `true` acerta 988 das 1000
> fórmulas da primeira amostra; a constante `false`, 988 das 1000 da segunda; e o bit muda entre
> `[]` e `[[]]`, de modo que nenhuma máquina constante é `decideSAT`.

```lean
theorem o_acerto_medio_depende_da_amostra :
    amostraComNome.length = 1000 ∧
      amostraComNome.countP (fun f => decideSAT f == true) = 988 ∧
      amostraSemNome.length = 1000 ∧
      amostraSemNome.countP (fun f => decideSAT f == false) = 988 ∧
      decideSAT [] ≠ decideSAT [[]] := …
```

### `TGLExt.Fronteira418.ParedeEstrela` · v419 · 4 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Fronteira418/ParedeEstrela.lean)

> # A estrela não preserva satisfação
>
> Contra-exemplo mínimo para qualquer uso de `estrela` como redução SAT-preservadora.

**def** `Fronteira418.unidadePositiva`

> Uma única cláusula positiva.

```lean
def unidadePositiva : List (List (ℕ × Bool)) := [[(0, true)]]
```

**theorem** `Fronteira418.unidadePositiva_nome` (proof elided · prova elidida)

> A fórmula unitária tem Nome.

```lean
theorem unidadePositiva_nome : satisfazivel unidadePositiva := …
```

**theorem** `Fronteira418.unidadePositiva_estrela_sem_nome` (proof elided · prova elidida)

> Sua estrela exige a variável nas duas polaridades, logo não tem Nome.

```lean
theorem unidadePositiva_estrela_sem_nome : ¬ satisfazivel (estrela unidadePositiva) := …
```

**theorem** `Fronteira418.estrela_nao_preserva_satisfacao` (proof elided · prova elidida)

> A operação não pode ser usada, sem outra prova, como redução que preserve SAT.

```lean
theorem estrela_nao_preserva_satisfacao :
    ∃ f : List (List (ℕ × Bool)), satisfazivel f ∧ ¬ satisfazivel (estrela f) := …
```

### `TGLExt.Fronteira418.ParedeEusounada` · v419 · 7 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Fronteira418/ParedeEusounada.lean)

> # Contra-exemplo ao enunciado universal de `eusounadaEresiduoZero`

**def** `Fronteira418.custoElementar`

> Custo booleano de uma cláusula, visto como real.

```lean
noncomputable def custoElementar {m : ℕ} (clauses : Fin m → List (ℕ × Bool))
    (j : Fin m) (x : List Bool) : ℝ :=
  (energia [clauses j] x : ℝ)
```

**def** `Fronteira418.lagrangeElementar`

> A forma exata da Lagrangeana fornecida.

```lean
noncomputable def lagrangeElementar {m : ℕ} (clauses : Fin m → List (ℕ × Bool))
    (x : List Bool) (lam : Fin m → ℝ) : ℝ :=
  ∑ j, custoElementar clauses j x * (1 + lam j * custoElementar clauses j x)
```

**structure** `Fronteira418.KKTElementar`

> As três condições KKT usadas nos anexos.

```lean
structure KKTElementar {m : ℕ} (clauses : Fin m → List (ℕ × Bool))
    (x : List Bool) (lam : Fin m → ℝ) : Prop where
  complementaridade : ∀ j, lam j * custoElementar clauses j x = 0
  viabilidadePrimal : ∀ j, 0 ≤ custoElementar clauses j x
  viabilidadeDual : ∀ j, 0 ≤ lam j
```

**theorem** `Fronteira418.kkt_da_unidade_violada` (proof elided · prova elidida)

> A unidade positiva, com `lam = 0` e a atribuição que a viola, é KKT.

```lean
theorem kkt_da_unidade_violada :
    KKTElementar (fun _ : Fin 1 => [(0, true)]) [false] (fun _ => 0) := …
```

**theorem** `Fronteira418.unidade_violada_lagrangiana` (proof elided · prova elidida)

> Essa solução KKT tem Lagrangeana `1`, não zero.

```lean
theorem unidade_violada_lagrangiana :
    lagrangeElementar (fun _ : Fin 1 => [(0, true)]) [false] (fun _ => 0) = 1 := …
```

**theorem** `Fronteira418.unidade_decideSAT_verdadeira` (proof elided · prova elidida)

> A fórmula, porém, é satisfatória.

```lean
theorem unidade_decideSAT_verdadeira : decideSAT unidadePositiva = true := …
```

**theorem** `Fronteira418.eusounada_universal_e_falso` (proof elided · prova elidida)

> Logo `L = 0 ↔ decideSAT = true` não vale para toda solução KKT.

```lean
theorem eusounada_universal_e_falso :
    ∃ (φ : List (List (ℕ × Bool))) (clauses : Fin 1 → List (ℕ × Bool))
      (x : List Bool) (lam : Fin 1 → ℝ),
      decideSAT φ = true ∧ KKTElementar clauses x lam ∧ lagrangeElementar clauses x lam ≠ 0 := …
```

### `TGLExt.Fronteira418.ParesUnariosCota` · v419 · 14 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Fronteira418/ParesUnariosCota.lean)

> # Cota cúbica e empacotamento do enumerador de pares

**theorem** `Fronteira418.parEmissaoSteps_eq` (proof elided · prova elidida)

> Forma aritmética simples do custo de um par.

```lean
theorem parEmissaoSteps_eq (u v : ℕ) : parEmissaoSteps u v = 3 * u + 3 * v + 7 := …
```

**theorem** `Fronteira418.innerSteps_le` (proof elided · prova elidida)

> Cota de uma linha quando `u` e todos os `v` são limitados por `N`.

```lean
theorem innerSteps_le (u start k N : ℕ) (hu : u ≤ N) (h : start + k ≤ N) :
    innerSteps u start k ≤ 1 + k * (6 * N + 8) := …
```

**theorem** `Fronteira418.outerSteps_le` (proof elided · prova elidida)

> Cota do laço externo com um teto comum para base e índice corrente.

```lean
theorem outerSteps_le (n start p N : ℕ) (hn : n ≤ N) (h : start + p ≤ N) :
    outerSteps n start p ≤
      2 * N + 4 + p * ((N + 2) + (1 + N * (6 * N + 8) + (5 * N + 2) + 1)) := …
```

**def** `Fronteira418.paresTotalSteps`

> Carga seguida do laço externo.

```lean
def paresTotalSteps (input : List Unit) : ℕ :=
  outerSteps input.length 0 input.length + (3 * input.length + 1)
```

**def** `Fronteira418.paresReversaOutput`

> Saída reversa antes da reversão final.

```lean
def paresReversaOutput (input : List Unit) : List UnaryFrameSym :=
  (blocoPares input.length 0 input.length).reverse
```

**def** `Fronteira418.paresTotal_run`

> Execução total, diretamente da configuração inicial do construtor.

```lean
def paresTotal_run (input : List Unit) :
    StateTransition.EvalsToInTime (step paresProgram) (initialCfg paresProgram input)
      (some (haltCfg paresProgram (paresReversaOutput input))) (paresTotalSteps input) := by
  let n := input.length
  have hload := pares_carga_eval input none none false [] [] [] [] [] []
  simp only [List.append_nil] at hload
  let h₁ := paresRun hload
  let h₂ := linhaExterna_run n 0 n false []
  let full := StateTransition.EvalsToInTime.trans (step paresProgram) _ _ _ _ _ h₁ h₂
  change StateTransition.EvalsToInTime (step paresProgram)
    (paresCfg .carga none none false input [] [] [] [] [] [])
    (some (haltCfg paresProgram (paresReversaOutput input))) (paresTotalSteps input)
  simpa [paresTotalSteps, paresReversaOutput, n] using full
```

**def** `Fronteira418.paresPoly`

> Envelope cúbico do programa completo.

```lean
noncomputable def paresPoly : Polynomial ℕ := 50 * (Polynomial.X + 1) ^ 3
```

**theorem** `Fronteira418.paresTotalSteps_le` (proof elided · prova elidida)

```lean
theorem paresTotalSteps_le (input : List Unit) :
    paresTotalSteps input ≤ paresPoly.eval input.length := …
```

**theorem** `Fronteira418.pares_builderOutputs` (proof elided · prova elidida)

> Execução independente do enumerador reverso.

```lean
theorem pares_builderOutputs :
    BuilderOutputs paresProgram paresReversaOutput paresTotalSteps := …
```

**theorem** `Fronteira418.pares_outputs` (proof elided · prova elidida)

```lean
theorem pares_outputs : Outputs paresProgram paresReversaOutput paresTotalSteps := …
```

**def** `Fronteira418.pares_polyBound`

```lean
noncomputable def pares_polyBound : PolyBound paresTotalSteps where
  polynomial := paresPoly
  bound := paresTotalSteps_le
```

**def** `Fronteira418.paresReversa_TM2`

> A corrente reversa dos pares, como TM2 polinomial.

```lean
noncomputable def paresReversa_TM2 :
    Turing.TM2ComputableInPolyTime id id paresReversaOutput :=
  ComputableInPolyTime paresProgram paresReversaOutput paresTotalSteps
    pares_outputs pares_polyBound
```

**def** `Fronteira418.paresUnariosOutput`

> Saída pública: todos os pares em ordem, sem a reversa de trabalho.

```lean
def paresUnariosOutput (input : List Unit) : List UnaryFrameSym :=
  blocoPares input.length 0 input.length
```

**def** `Fronteira418.paresUnarios_TM2`

> Reversão final e contrato polinomial do enumerador completo.

```lean
noncomputable def paresUnarios_TM2 :
    Turing.TM2ComputableInPolyTime id id paresUnariosOutput := by
  let composed := Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch
    paresReversa_TM2 (reverse_computableInPolyTime (Γ := UnaryFrameSym))
  change Turing.TM2ComputableInPolyTime id id
    (fun x => blocoPares x.length 0 x.length)
  simpa [Function.comp_def, paresReversaOutput] using Classical.choice composed
```

