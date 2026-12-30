<!-- LEITURA · gerado por tools/custodia_g1/leitura_ia.py; não editar · selo v421 -->
# The statements of the kernel · os enunciados do kernel — part 222 of 224 · parte 222 de 224

Every declaration of every module: its docstring and its STATEMENT, with the proof elided (`:= …`). The kernel proves; here you read what it proves. Textual reading of the .lean sources (the audited list is the proof manifest). · Cada declaração com a docstring e o enunciado; a prova elidida.

- previous · anterior: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_221.md · next · seguinte: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_223.md · the guide · o guia: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/LEIA_PRIMEIRO.md

---

private theorem ponteClausula_op_carga (label : UnaryTripleLoaderLabel)
    (hexit : label ≠ .ready) :
    ponteClausulaProgram.op (.carga label) =
      ponteClausulaRelabelOp PonteClausulaLabel.carga ((unaryTripleLoaderProgramFor UnaryFrameSym).op label) := …
```

**theorem** `TGLExt.PomboBinarioNaFita.ponteClausula_lift_step` (proof elided · prova elidida)

```lean
private theorem ponteClausula_lift_step
    (c : BuilderCfg (unaryTripleLoaderProgramFor UnaryFrameSym))
    (hexit : c.label ≠ some .ready) :
    step ponteClausulaProgram (ponteClausulaLiftCfg c) =
      Option.map ponteClausulaLiftCfg (step (unaryTripleLoaderProgramFor UnaryFrameSym) c) := …
```

**theorem** `TGLExt.PomboBinarioNaFita.ponteClausula_iterate_none` (proof elided · prova elidida)

```lean
private theorem ponteClausula_iterate_none {σ : Type} (f : σ → Option σ) : ∀ n : ℕ,
    (flip Option.bind f)^[n] none = none := …
```

**theorem** `TGLExt.PomboBinarioNaFita.ponteClausula_halt_no_return` (proof elided · prova elidida)

```lean
private theorem ponteClausula_halt_no_return
    (a b : BuilderCfg (unaryTripleLoaderProgramFor UnaryFrameSym))
    (ha : a.label = some .ready) (hb : b.label = some .ready) : ∀ n : ℕ,
    (flip Option.bind (step (unaryTripleLoaderProgramFor UnaryFrameSym)))^[n]
      (step (unaryTripleLoaderProgramFor UnaryFrameSym) a) ≠ some b := …
```

**theorem** `TGLExt.PomboBinarioNaFita.ponteClausula_lift_iterations` (proof elided · prova elidida)

```lean
private theorem ponteClausula_lift_iterations :
    ∀ n : ℕ, ∀ a b : BuilderCfg (unaryTripleLoaderProgramFor UnaryFrameSym),
      (flip Option.bind (step (unaryTripleLoaderProgramFor UnaryFrameSym)))^[n] (some a) = some b →
      b.label = some .ready →
      (flip Option.bind (step ponteClausulaProgram))^[n]
        (some (ponteClausulaLiftCfg a)) = some (ponteClausulaLiftCfg b) := …
```

**def** `TGLExt.PomboBinarioNaFita.ponteClausula_loader_run`

> O carregador é correto dentro do programa one-shot.

```lean
def ponteClausula_loader_run (k p q : ℕ) (tail : List UnaryFrameSym) :
    EvalsToInTime (step ponteClausulaProgram)
      (ponteClausulaLiftCfg (unaryTripleLoaderCfgFor .load₁ none
        (encodeUnaryFrame [k, p, q] ++ tail) [] [] [] [] [] []))
      (some (ponteClausulaLiftCfg (unaryTripleLoaderReadyCfgFor k p q tail [] [] [])))
      (unaryTripleLoaderSteps k p q) := by
  have sourceRun := unaryTripleLoader_runFor (Δ := UnaryFrameSym)
    k p q tail [] [] []
  refine ⟨⟨sourceRun.steps, ?_⟩, sourceRun.steps_le_m⟩
  exact ponteClausula_lift_iterations sourceRun.steps _ _ sourceRun.evals_in_steps rfl
```

**theorem** `TGLExt.PomboBinarioNaFita.ponteClausula_compor` (proof elided · prova elidida)

```lean
private theorem ponteClausula_compor {α : Type} (F : Option α → Option α)
    {n m : ℕ} {x y z : Option α}
    (hxy : F^[n] x = y) (hyz : F^[m] y = z) : F^[m + n] x = z := …
```

**def** `TGLExt.PomboBinarioNaFita.ponteClausula_evalOfIterate`

```lean
private def ponteClausula_evalOfIterate {P : Program UnaryFrameSym UnaryFrameSym}
    {a b : BuilderCfg P} {n : ℕ}
    (h : (flip Option.bind (step P))^[n] (some a) = some b) :
    EvalsToInTime (step P) a (some b) n :=
  ⟨⟨n, h⟩, le_rfl⟩
```

**theorem** `TGLExt.PomboBinarioNaFita.ponteClausula_replicate_cons` (proof elided · prova elidida)

```lean
private theorem ponteClausula_replicate_cons {α : Type} (n : ℕ) (a : α)
    (rest : List α) :
    List.replicate n a ++ a :: rest = a :: (List.replicate n a ++ rest) := …
```

**theorem** `TGLExt.PomboBinarioNaFita.ponteClausula_emiteK_eval` (proof elided · prova elidida)

```lean
private theorem ponteClausula_emiteK_eval (k : ℕ) (tail saida : List UnaryFrameSym)
    (c₂ c₃ : List Unit) (buffer₁ buffer₂ : Option UnaryFrameSym) (teste : Bool) :
    (flip Option.bind (step ponteClausulaProgram))^[2 * k + 2]
      (some (ponteClausulaCfg .emiteK tail saida [] [] (List.replicate k ()) c₂ c₃
        buffer₁ buffer₂ teste)) =
      some (ponteClausulaCfg .descartaP tail
        ((List.replicate k UnaryFrameSym.tick ++ [UnaryFrameSym.separator]).reverse ++ saida) [] [] [] c₂ c₃
        buffer₁ buffer₂ false) := …
```

**theorem** `TGLExt.PomboBinarioNaFita.ponteClausula_descartaP_eval` (proof elided · prova elidida)

```lean
private theorem ponteClausula_descartaP_eval (p : ℕ) (tail saida : List UnaryFrameSym)
    (c₃ : List Unit) (buffer₁ buffer₂ : Option UnaryFrameSym) (teste : Bool) :
    (flip Option.bind (step ponteClausulaProgram))^[p + 1]
      (some (ponteClausulaCfg .descartaP tail saida [] [] [] (List.replicate p ()) c₃
        buffer₁ buffer₂ teste)) =
      some (ponteClausulaCfg .emiteQ1 tail saida [] [] [] [] c₃
        buffer₁ buffer₂ false) := …
```

**theorem** `TGLExt.PomboBinarioNaFita.ponteClausula_emiteQ1_eval` (proof elided · prova elidida)

```lean
private theorem ponteClausula_emiteQ1_eval (q : ℕ) (tail saida trabalho : List UnaryFrameSym)
    (buffer₁ buffer₂ : Option UnaryFrameSym) (teste : Bool) :
    (flip Option.bind (step ponteClausulaProgram))^[3 * q + 1]
      (some (ponteClausulaCfg .emiteQ1 tail saida trabalho [] [] []
        (List.replicate q ()) buffer₁ buffer₂ teste)) =
      some (ponteClausulaCfg .separaQ1 tail
        (List.replicate q UnaryFrameSym.tick ++ saida)
        (List.replicate q UnaryFrameSym.tick ++ trabalho) [] [] [] [] buffer₁ buffer₂ false) := …
```

**theorem** `TGLExt.PomboBinarioNaFita.ponteClausula_restauraQ_eval` (proof elided · prova elidida)

```lean
private theorem ponteClausula_restauraQ_eval (q : ℕ) (tail saida : List UnaryFrameSym)
    (c₃ : List Unit) (buffer₁ buffer₂ : Option UnaryFrameSym) (teste : Bool) :
    (flip Option.bind (step ponteClausulaProgram))^[2 * q + 1]
      (some (ponteClausulaCfg .restauraQ tail saida (List.replicate q UnaryFrameSym.tick) []
        [] [] c₃ buffer₁ buffer₂ teste)) =
      some (ponteClausulaCfg .emiteQ2 tail saida [] [] [] []
        (List.replicate q () ++ c₃) none buffer₂ teste) := …
```

**theorem** `TGLExt.PomboBinarioNaFita.ponteClausula_emiteQ2_eval` (proof elided · prova elidida)

```lean
private theorem ponteClausula_emiteQ2_eval (q : ℕ) (tail saida : List UnaryFrameSym)
    (buffer₁ buffer₂ : Option UnaryFrameSym) (teste : Bool) :
    (flip Option.bind (step ponteClausulaProgram))^[2 * q + 1]
      (some (ponteClausulaCfg .emiteQ2 tail saida [] [] [] []
        (List.replicate q ()) buffer₁ buffer₂ teste)) =
      some (ponteClausulaCfg .separaQ2 tail (List.replicate q UnaryFrameSym.tick ++ saida)
        [] [] [] [] [] buffer₁ buffer₂ false) := …
```

**def** `TGLExt.PomboBinarioNaFita.ponteClausulaDuplaQSteps`

> Custo de emitir duas cópias de `q`, com backup e restauração.

```lean
def ponteClausulaDuplaQSteps (q : ℕ) : ℕ :=
  1 + (2 * q + 1 + (2 * q + 1 + (1 + (3 * q + 1))))
```

**theorem** `TGLExt.PomboBinarioNaFita.ponteClausula_duplaQ_eval` (proof elided · prova elidida)

```lean
private theorem ponteClausula_duplaQ_eval (q : ℕ) (tail saida : List UnaryFrameSym)
    (buffer₁ buffer₂ : Option UnaryFrameSym) (teste : Bool) :
    (flip Option.bind (step ponteClausulaProgram))^[ponteClausulaDuplaQSteps q]
      (some (ponteClausulaCfg .emiteQ1 tail saida [] [] [] []
        (List.replicate q ()) buffer₁ buffer₂ teste)) =
      some (ponteClausulaCfg .copiaCasa tail
        (((List.replicate q UnaryFrameSym.tick ++ [UnaryFrameSym.separator]) ++
          (List.replicate q UnaryFrameSym.tick ++ [UnaryFrameSym.separator])).reverse ++ saida)
        [] [] [] [] [] none buffer₂ false) := …
```

**theorem** `TGLExt.PomboBinarioNaFita.ponteClausula_copiaCasa_eval` (proof elided · prova elidida)

```lean
private theorem ponteClausula_copiaCasa_eval (casa saida : List UnaryFrameSym)
    (buffer₁ : Option UnaryFrameSym) :
    (flip Option.bind (step ponteClausulaProgram))^[2 * casa.length + 1]
      (some (ponteClausulaCfg .copiaCasa casa saida [] [] [] [] [] buffer₁ none false)) =
      some (ponteClausulaCfg .fim [] (casa.reverse ++ saida) [] [] [] [] [] none none false) := …
```

**def** `TGLExt.PomboBinarioNaFita.ponteClausulaSteps`

> Relógio público na ordem exata das fases compostas.

```lean
def ponteClausulaSteps (e : EntradaClausulaPombo) : ℕ :=
  1 + ((2 * (codificaCasaPombo e.casa).length + 1) +
    (ponteClausulaDuplaQSteps e.q + (e.p + 1 + (2 * e.k + 2 +
      (1 + unaryTripleLoaderSteps e.k e.p e.q)))))
```

**def** `TGLExt.PomboBinarioNaFita.ponteClausula_run`

> Execução pública completa da ponte, da entrada original à entrada adaptada
> reversa, com pilhas, contadores e buffers limpos.

```lean
def ponteClausula_run (e : EntradaClausulaPombo) :
    EvalsToInTime (step ponteClausulaProgram)
      (initialCfg ponteClausulaProgram (codificaEntradaClausulaPombo e))
      (some (haltCfg ponteClausulaProgram
        (codificaEntradaClausulaPombo (entradaClausulaLadoQ e)).reverse))
      (ponteClausulaSteps e) := …
```

**theorem** `TGLExt.PomboBinarioNaFita.ponteClausulaSteps_le` (proof elided · prova elidida)

> A ponte pública é linear no tamanho serializado.

```lean
theorem ponteClausulaSteps_le (e : EntradaClausulaPombo) :
    ponteClausulaSteps e ≤ 24 * ((codificaEntradaClausulaPombo e).length + 1) := …
```

**def** `TGLExt.PomboBinarioNaFita.ponteClausulaReverso_computaEmTempoPolinomial`

> Contrato da ponte com a saída reversa e relógio `24(X+1)`.

```lean
noncomputable def ponteClausulaReverso_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime codificaEntradaClausulaPombo id
      (fun e : EntradaClausulaPombo =>
        (codificaEntradaClausulaPombo (entradaClausulaLadoQ e)).reverse) := …
```

**theorem** `TGLExt.PomboBinarioNaFita.entradaClausulaLadoQ_idempotente` (proof elided · prova elidida)

> A adaptação `p := q` é idempotente, como exige a codificação da saída.

```lean
@[simp] theorem entradaClausulaLadoQ_idempotente (e : EntradaClausulaPombo) :
    entradaClausulaLadoQ (entradaClausulaLadoQ e) = entradaClausulaLadoQ e := …
```

**def** `TGLExt.PomboBinarioNaFita.adaptaEntradaClausulaLadoQ_computaEmTempoPolinomial`

> Adaptadora pública: a mesma entrada original produz a entrada adaptada,
> sem provas embutidas nem uma casa decodificada.

```lean
noncomputable def adaptaEntradaClausulaLadoQ_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime codificaEntradaClausulaPombo
      (fun e : EntradaClausulaPombo => codificaEntradaClausulaPombo (entradaClausulaLadoQ e))
      entradaClausulaLadoQ := by
  let composed := Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch
    ponteClausulaReverso_computaEmTempoPolinomial
    (reverse_computableInPolyTime (Γ := UnaryFrameSym))
  let M := Classical.choice composed
  exact
    { tm := M.tm
      inputAlphabet := M.inputAlphabet
      outputAlphabet := M.outputAlphabet
      time := M.time
      outputsFun := fun e => by
        have h := M.outputsFun e
        simpa [Function.comp_def] using h }
```

**def** `TGLExt.PomboBinarioNaFita.montaLadoClausulaPomboQOriginal_computaEmTempoPolinomial`

> Lado `q` alimentado pela entrada original, pela composição da adaptadora
> pública com o contrato que reutiliza o produtor do lado `p`.

```lean
noncomputable def montaLadoClausulaPomboQOriginal_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime codificaEntradaClausulaPombo id
      (fun e : EntradaClausulaPombo => codificaLadoClausulaPombo e.k e.q e.casa) := by
  let composed := Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch
    adaptaEntradaClausulaLadoQ_computaEmTempoPolinomial
    montaLadoClausulaPomboQ_computaEmTempoPolinomial
  let M := Classical.choice composed
  exact
    { tm := M.tm
      inputAlphabet := M.inputAlphabet
      outputAlphabet := M.outputAlphabet
      time := M.time
      outputsFun := fun e => by
        have h := M.outputsFun e
        simpa [Function.comp_def, entradaClausulaLadoQ] using h }
```

**def** `TGLExt.PomboBinarioNaFita.simboloClausulaPar`

> Código local dos oito símbolos em pares de frames ternários.

```lean
def simboloClausulaPar : Simbolo → UnaryFrameSym × UnaryFrameSym
  | .tick => (.tick, .tick)
  | .litT => (.tick, .separator)
  | .litF => (.tick, .frameEnd)
  | .fimC => (.separator, .tick)
  | .fimF => (.separator, .separator)
  | .sep => (.separator, .frameEnd)
  | .um => (.frameEnd, .tick)
  | .zero => (.frameEnd, .separator)
```

**def** `TGLExt.PomboBinarioNaFita.simboloClausulaDePar`

> Inversa à esquerda do código local.

```lean
def simboloClausulaDePar : UnaryFrameSym → UnaryFrameSym → Simbolo
  | .tick, .tick => .tick
  | .tick, .separator => .litT
  | .tick, .frameEnd => .litF
  | .separator, .tick => .fimC
  | .separator, .separator => .fimF
  | .separator, .frameEnd => .sep
  | .frameEnd, .tick => .um
  | _, _ => .zero
```

**theorem** `TGLExt.PomboBinarioNaFita.simboloClausulaDePar_par` (proof elided · prova elidida)

```lean
@[simp] theorem simboloClausulaDePar_par (s : Simbolo) :
    simboloClausulaDePar (simboloClausulaPar s).1 (simboloClausulaPar s).2 = s := …
```

**def** `TGLExt.PomboBinarioNaFita.fimCClausulaProgram`

> Programa mínimo para acrescentar `fimC` depois de drenar a entrada.

```lean
def fimCClausulaProgram : Program UnaryFrameSym Simbolo where
  Label := Unit ⊕ Unit ⊕ Unit
  main := .inl ()
  op
    | .inl () => .popInput (.inr (.inl ())) (fun _ => .inl ())
    | .inr (.inl ()) => .pushOutput .fimC (.inr (.inr ()))
    | .inr (.inr ()) => .halt
```

**def** `TGLExt.PomboBinarioNaFita.fimCClausulaCfg`

> Configuração do emissor de `fimC`, sem trabalho nem contadores.

```lean
def fimCClausulaCfg (rotulo : Unit ⊕ Unit ⊕ Unit)
    (entrada : List UnaryFrameSym) (saida : List Simbolo)
    (buffer : Option UnaryFrameSym := none) : BuilderCfg fimCClausulaProgram :=
  { initialCfg fimCClausulaProgram entrada with
    label := some rotulo
    buffer₁ := buffer
    output := saida }
```

**theorem** `TGLExt.PomboBinarioNaFita.fimCClausula_compor` (proof elided · prova elidida)

```lean
private theorem fimCClausula_compor {α : Type} (F : Option α → Option α)
    {n m : ℕ} {x y z : Option α}
    (hxy : F^[n] x = y) (hyz : F^[m] y = z) : F^[m + n] x = z := …
```

**theorem** `TGLExt.PomboBinarioNaFita.fimCClausula_drena_eval` (proof elided · prova elidida)

```lean
private theorem fimCClausula_drena_eval (entrada : List UnaryFrameSym)
    (saida : List Simbolo) (buffer : Option UnaryFrameSym) :
    (flip Option.bind (step fimCClausulaProgram))^[entrada.length + 1]
      (some (fimCClausulaCfg (.inl ()) entrada saida buffer)) =
      some (fimCClausulaCfg (.inr (.inl ())) [] saida none) := …
```

**def** `TGLExt.PomboBinarioNaFita.fimCClausulaSteps`

> Custo exato do pequeno pós-processador.

```lean
def fimCClausulaSteps (n : ℕ) : ℕ := 1 + (1 + (n + 1))
```

**def** `TGLExt.PomboBinarioNaFita.fimCClausula_run`

> Execução do emissor de `fimC`, com entrada e buffer limpos.

```lean
def fimCClausula_run (e : EntradaClausulaPombo) :
    EvalsToInTime (step fimCClausulaProgram)
      (initialCfg fimCClausulaProgram (codificaEntradaClausulaPombo e))
      (some (haltCfg fimCClausulaProgram [Simbolo.fimC]))
      (fimCClausulaSteps (codificaEntradaClausulaPombo e).length) := …
```

**def** `TGLExt.PomboBinarioNaFita.fimCClausula_computaEmTempoPolinomial`

> O pós-processador de `fimC` tem relógio linear.

```lean
noncomputable def fimCClausula_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime codificaEntradaClausulaPombo id
      (fun _ : EntradaClausulaPombo => [Simbolo.fimC]) := …
```

**def** `TGLExt.PomboBinarioNaFita.montaClausulaPombo_computaEmTempoPolinomial`

> Concatenação dos dois lados sobre a entrada original e do marcador final.

```lean
noncomputable def montaClausulaPombo_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime codificaEntradaClausulaPombo id
      (fun e : EntradaClausulaPombo => codificaClausula (clausulaCrua e.k e.p e.q e.casa)) := …
```

**def** `TGLExt.PomboBinarioNaFita.separaCabecaFormula`

> Separação funcional da primeira cláusula e da cauda.

```lean
def separaCabecaFormula : FormulaCrua → Option (List (ℕ × Bool) × FormulaCrua)
  | [] => none
  | C :: resto => some (C, resto)
```

**def** `TGLExt.PomboBinarioNaFita.codificaSeparacaoCabeca`

> Codec finito da resposta; os dois `none` separam e encerram os blocos da cabeça
> e da cauda.

```lean
def codificaSeparacaoCabeca : Option (List (ℕ × Bool) × FormulaCrua) → List (Option Simbolo)
  | none => [none]
  | some (C, resto) =>
      (codificaClausula C).map some ++ [none] ++
        (codificaSoFormula resto).map some ++ [none]
```

**inductive** `TGLExt.PomboBinarioNaFita.CabecaFormulaLabel`

> Controle da extração de cabeça e cauda.

```lean
inductive CabecaFormulaLabel : Type
  | cabeca | guardaCabeca (s : Simbolo) | fechaCabeca
  | vazio | emiteVazio
  | emiteResto | emiteRestoSimbolo (s : Simbolo) | marcaResto
  | restauraCabeca
  | emiteCabeca | emiteCabecaSimbolo (s : Simbolo) | marcaCabeca
  | fim | invalido
  deriving DecidableEq, Fintype
```

**def** `TGLExt.PomboBinarioNaFita.cabecaFormulaProgram`

> Programa direto; a saída nasce na ordem reversa, e a reversão verificada é composta em
> `separaCabecaFormula_computaEmTempoPolinomial`.

```lean
def cabecaFormulaProgram : Program Simbolo (Option Simbolo) where …
```

**def** `TGLExt.PomboBinarioNaFita.cabecaFormulaCfg`

> Configuração explícita; só `work₁` guarda a cabeça durante a extração.

```lean
def cabecaFormulaCfg (rotulo : CabecaFormulaLabel) (entrada : List Simbolo)
    (saida : List (Option Simbolo)) (trabalho : List Simbolo)
    (buffer : Option Simbolo := none) : BuilderCfg cabecaFormulaProgram :=
  { initialCfg cabecaFormulaProgram entrada with
    label := some rotulo
    buffer₁ := buffer
    output := saida
    work₁ := trabalho }
```

**theorem** `TGLExt.PomboBinarioNaFita.cabecaFormula_compor` (proof elided · prova elidida)

```lean
private theorem cabecaFormula_compor {α : Type} (F : Option α → Option α)
    {n m : ℕ} {x y z : Option α}
    (hxy : F^[n] x = y) (hyz : F^[m] y = z) : F^[m + n] x = z := …
```

**theorem** `TGLExt.PomboBinarioNaFita.cabecaFormula_cabeca_eval` (proof elided · prova elidida)

> Leitura da primeira cláusula até `fimC`, sem perdê-la.

```lean
private theorem cabecaFormula_cabeca_eval (xs rest : List Simbolo)
    (saida : List (Option Simbolo)) (trabalho : List Simbolo)
    (buffer : Option Simbolo) (hs : Simbolo.fimC ∉ xs)
    (hf : Simbolo.fimF ∉ xs) :
    (flip Option.bind (step cabecaFormulaProgram))^[2 * xs.length + 2]
      (some (cabecaFormulaCfg .cabeca (xs ++ .fimC :: rest) saida trabalho buffer)) =
      some (cabecaFormulaCfg .restauraCabeca rest saida
        ((xs ++ [Simbolo.fimC]).reverse ++ trabalho) (some Simbolo.fimC)) := …
```

**theorem** `TGLExt.PomboBinarioNaFita.cabecaFormula_restaura_eval` (proof elided · prova elidida)

> A restauração devolve a cabeça à entrada, na ordem original, e esvazia `work₁`.

```lean
private theorem cabecaFormula_restaura_eval (trabalho entrada : List Simbolo)
    (saida : List (Option Simbolo)) (buffer : Option Simbolo) :
    (flip Option.bind (step cabecaFormulaProgram))^[trabalho.length + 1]
      (some (cabecaFormulaCfg .restauraCabeca entrada saida trabalho buffer)) =
      some (cabecaFormulaCfg .emiteCabeca (trabalho.reverse ++ entrada) saida [] none) := …
```

**theorem** `TGLExt.PomboBinarioNaFita.cabecaFormula_emiteCabeca_eval` (proof elided · prova elidida)

> Emissão da cabeça restaurada; o próprio `fimC` devolve a cauda à fase seguinte.

```lean
private theorem cabecaFormula_emiteCabeca_eval (xs rest : List Simbolo)
    (saida : List (Option Simbolo)) (buffer : Option Simbolo)
    (hs : Simbolo.fimC ∉ xs) :
    (flip Option.bind (step cabecaFormulaProgram))^[2 * xs.length + 3]
      (some (cabecaFormulaCfg .emiteCabeca (xs ++ .fimC :: rest) saida [] buffer)) =
      some (cabecaFormulaCfg .emiteResto rest
        (none :: ((xs ++ [Simbolo.fimC]).map some).reverse ++ saida) []
        (some Simbolo.fimC)) := …
```

**theorem** `TGLExt.PomboBinarioNaFita.cabecaFormula_resto_eval` (proof elided · prova elidida)

> Emissão da cauda e de seu separador final.

```lean
private theorem cabecaFormula_resto_eval (rest : List Simbolo)
    (saida : List (Option Simbolo)) (buffer : Option Simbolo) :
    (flip Option.bind (step cabecaFormulaProgram))^[2 * rest.length + 2]
      (some (cabecaFormulaCfg .emiteResto rest saida [] buffer)) =
      some (cabecaFormulaCfg .fim []
        (none :: (rest.map some).reverse ++ saida) [] none) := …
```

**theorem** `TGLExt.PomboBinarioNaFita.cabecaFormula_vazio_eval` (proof elided · prova elidida)

> Drenagem do caso vazio, sem deixar símbolo no buffer.

```lean
private theorem cabecaFormula_vazio_eval (entrada : List Simbolo)
    (saida : List (Option Simbolo)) (buffer : Option Simbolo) :
    (flip Option.bind (step cabecaFormulaProgram))^[entrada.length + 1]
      (some (cabecaFormulaCfg .vazio entrada saida [] buffer)) =
      some (cabecaFormulaCfg .emiteVazio [] saida [] none) := …
```

**theorem** `TGLExt.PomboBinarioNaFita.corpoClausula_sem_terminadores` (proof elided · prova elidida)

> O corpo de uma cláusula canônica não contém terminadores.

```lean
private theorem corpoClausula_sem_terminadores (C : List (ℕ × Bool)) :
    Simbolo.fimC ∉ C.flatMap codificaLiteral ∧ Simbolo.fimF ∉ C.flatMap codificaLiteral := …
```

**theorem** `TGLExt.PomboBinarioNaFita.codificaSoFormula_cons` (proof elided · prova elidida)

> Decomposição exata da codificação canônica em primeira cláusula e cauda.

```lean
private theorem codificaSoFormula_cons (C : List (ℕ × Bool)) (resto : FormulaCrua) :
    codificaSoFormula (C :: resto) = codificaClausula C ++ codificaSoFormula resto := …
```

**def** `TGLExt.PomboBinarioNaFita.separaCabecaFormulaSteps`

> Número exato de passos da máquina direta, cuja saída nasce reversa.

```lean
def separaCabecaFormulaSteps : FormulaCrua → ℕ
  | [] => (codificaSoFormula []).length + 3
  | C :: resto =>
      5 * (codificaClausula C).length + 2 * (codificaSoFormula resto).length + 5
```

**def** `TGLExt.PomboBinarioNaFita.separaCabecaFormula_run`

> Execução completa, com todos os recursos auxiliares limpos antes de `halt`.

```lean
def separaCabecaFormula_run (f : FormulaCrua) :
    EvalsToInTime (step cabecaFormulaProgram)
      (initialCfg cabecaFormulaProgram (codificaSoFormula f))
      (some (haltCfg cabecaFormulaProgram
        (codificaSeparacaoCabeca (separaCabecaFormula f)).reverse))
      (separaCabecaFormulaSteps f) := …
```

**theorem** `TGLExt.PomboBinarioNaFita.separaCabecaFormulaSteps_le` (proof elided · prova elidida)

> Cota linear uniforme para os passos exatos, incluindo o caso vazio.

```lean
theorem separaCabecaFormulaSteps_le (f : FormulaCrua) :
    separaCabecaFormulaSteps f ≤ 5 * (codificaSoFormula f).length + 5 := …
```

**def** `TGLExt.PomboBinarioNaFita.separaCabecaFormulaReverso_computaEmTempoPolinomial`

> Contrato polinomial da máquina direta, antes da reversão da saída.

```lean
noncomputable def separaCabecaFormulaReverso_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime codificaSoFormula id
      (fun f : FormulaCrua => (codificaSeparacaoCabeca (separaCabecaFormula f)).reverse) := …
```

**def** `TGLExt.PomboBinarioNaFita.separaCabecaFormula_computaEmTempoPolinomial`

> Extração polinomial da primeira cláusula e da cauda, no codec final declarado.

```lean
noncomputable def separaCabecaFormula_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime codificaSoFormula id
      (fun f : FormulaCrua => codificaSeparacaoCabeca (separaCabecaFormula f)) := by
  let composed := Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch
    separaCabecaFormulaReverso_computaEmTempoPolinomial
    (reverse_computableInPolyTime (Γ := Option Simbolo))
  let M := Classical.choice composed
  refine
    { tm := M.tm
      inputAlphabet := M.inputAlphabet
      outputAlphabet := M.outputAlphabet
      time := M.time
      outputsFun := ?_ }
  intro f
  have h := M.outputsFun f
  simpa [Function.comp_def] using h
```

**def** `TGLExt.PomboBinarioNaFita.preparaComparacaoPombo`

> Preparação pura da comparação de uma célula.  A cabeça vem exclusivamente da
> fórmula do estado e a casa limitada nunca é substituída por uma casa padrão.

```lean
def preparaComparacaoPombo (s : EstadoPomboSerial) :
    Option (List Simbolo × List Simbolo) :=
  match s.status with
  | .pronto _ => none
  | .andando =>
      match separaCabecaFormula s.resto with
      | none => none
      | some (C, _) =>
          match casaNumericaLimitada s.k s.global s.i with
          | none => none
          | some casa =>
              some (codificaClausula C,
                codificaClausula (clausulaCrua s.k s.p s.q casa))
```

**def** `TGLExt.PomboBinarioNaFita.codificaPreparacaoComparacao`

> Codec finito da opção de duas fitas.  Os dois `none` finais delimitam os dois
> blocos; em particular, `none` e `some ([], [])` têm códigos distintos.

```lean
def codificaPreparacaoComparacao :
    Option (List Simbolo × List Simbolo) → List (Option Simbolo)
  | none => [none]
  | some (atual, esperada) =>
      atual.map some ++ [none] ++ esperada.map some ++ [none]
```

**def** `TGLExt.PomboBinarioNaFita.saidaPreparacaoComparacaoPombo`

> Palavra de saída da preparação da comparação, para a entrada `codificaPomboSerial`; a TM2
> que a produz é `preparaComparacaoPombo_computaEmTempoPolinomial`.

```lean
def saidaPreparacaoComparacaoPombo (s : EstadoPomboSerial) : List (Option Simbolo) :=
  codificaPreparacaoComparacao (preparaComparacaoPombo s)
```

**def** `TGLExt.PomboBinarioNaFita.decodificaBlocoComparacao`

> Leitura de um bloco terminado pelo primeiro `none`, devolvendo também o sufixo.

```lean
def decodificaBlocoComparacao :
    List (Option Simbolo) → Option (List Simbolo × List (Option Simbolo))
  | [] => none
  | none :: rest => some ([], rest)
  | some s :: rest =>
      (fun p => (s :: p.1, p.2)) <$> decodificaBlocoComparacao rest
```

**def** `TGLExt.PomboBinarioNaFita.decodificaPreparacaoComparacao`

> Decodificador total do codec da preparação; a palavra `[none]` representa
> somente a ausência de comparação.

```lean
def decodificaPreparacaoComparacao (w : List (Option Simbolo)) :
    Option (Option (List Simbolo × List Simbolo)) :=
  match decodificaBlocoComparacao w with
  | none => none
  | some (atual, rest) =>
      match rest with
      | [] => if atual = [] then some none else none
      | _ =>
          match decodificaBlocoComparacao rest with
          | none => none
          | some (esperada, resto) =>
              if resto = [] then some (some (atual, esperada)) else none
```

**theorem** `TGLExt.PomboBinarioNaFita.decodificaBlocoComparacao_prefixo` (proof elided · prova elidida)

> O leitor de bloco recupera exatamente o prefixo e não consome o sufixo.

```lean
theorem decodificaBlocoComparacao_prefixo (bloco : List Simbolo)
    (rest : List (Option Simbolo)) :
    decodificaBlocoComparacao (bloco.map some ++ none :: rest) = some (bloco, rest) := …
```

**theorem** `TGLExt.PomboBinarioNaFita.decodificaPreparacaoComparacao_codifica` (proof elided · prova elidida)

> Round-trip completo, incluindo fitas vazias e a distinção de `none`.

```lean
@[simp] theorem decodificaPreparacaoComparacao_codifica
    (r : Option (List Simbolo × List Simbolo)) :
    decodificaPreparacaoComparacao (codificaPreparacaoComparacao r) = some r := …
```

**theorem** `TGLExt.PomboBinarioNaFita.codificaPreparacaoComparacao_injective` (proof elided · prova elidida)

> O codec da preparação é injetivo em todas as palavras, não apenas em cláusulas.

```lean
theorem codificaPreparacaoComparacao_injective :
    Function.Injective codificaPreparacaoComparacao := …
```

**theorem** `TGLExt.PomboBinarioNaFita.preparaComparacaoPombo_andando` (proof elided · prova elidida)

> Com o estado andando, a fórmula restante `C :: rest` e orçamento suficiente
> (`2 ^ s.k ≤ s.global`), a preparação devolve a codificação de `C` e a da cláusula da casa ideal
> `casaNumerica s.k s.i`, determinada pelos campos da iteração.

```lean
theorem preparaComparacaoPombo_andando (s : EstadoPomboSerial)
    (C : List (ℕ × Bool)) (rest : FormulaCrua)
    (hs : s.status = .andando) (hr : s.resto = C :: rest)
    (hpow : 2 ^ s.k ≤ s.global) :
    preparaComparacaoPombo s = some (codificaClausula C,
      codificaClausula (clausulaCrua s.k s.p s.q (casaNumerica s.k s.i))) := …
```

**theorem** `TGLExt.PomboBinarioNaFita.saidaPreparacaoComparacaoPombo_andando` (proof elided · prova elidida)

> Forma literal da palavra de saída no caso apto; o contrato
> `TM2ComputableInPolyTime codificaPomboSerial id saidaPreparacaoComparacaoPombo` é habitado por
> `preparaComparacaoPombo_computaEmTempoPolinomial`.

```lean
theorem saidaPreparacaoComparacaoPombo_andando (s : EstadoPomboSerial)
    (C : List (ℕ × Bool)) (rest : FormulaCrua)
    (hs : s.status = .andando) (hr : s.resto = C :: rest)
    (hpow : 2 ^ s.k ≤ s.global) :
    saidaPreparacaoComparacaoPombo s =
      (codificaClausula C).map some ++ [none] ++
        (codificaClausula (clausulaCrua s.k s.p s.q (casaNumerica s.k s.i))).map some ++
        [none] := …
```

**theorem** `TGLExt.PomboBinarioNaFita.preparaComparacaoPombo_none_of_saturada` (proof elided · prova elidida)

> Saturação da casa bloqueia toda a preparação, mesmo quando a fórmula tem cabeça.

```lean
theorem preparaComparacaoPombo_none_of_saturada (s : EstadoPomboSerial)
    (hc : casaNumericaLimitada s.k s.global s.i = none) :
    preparaComparacaoPombo s = none := …
```

**theorem** `TGLExt.PomboBinarioNaFita.preparaComparacaoPombo_none_of_pronto` (proof elided · prova elidida)

> Um estado pronto nunca é reinterpretado como uma nova comparação.

```lean
theorem preparaComparacaoPombo_none_of_pronto (s : EstadoPomboSerial)
    (r : Option Bool) (hs : s.status = .pronto r) : preparaComparacaoPombo s = none := …
```

**theorem** `TGLExt.PomboBinarioNaFita.preparaComparacaoPombo_none_of_vazio` (proof elided · prova elidida)

> Uma fórmula restante vazia não fornece uma fita de cláusula atual.

```lean
theorem preparaComparacaoPombo_none_of_vazio (s : EstadoPomboSerial)
    (hs : s.status = .andando) (hr : s.resto = []) : preparaComparacaoPombo s = none := …
```

**theorem** `TGLExt.PomboBinarioNaFita.preparaComparacaoPombo_sound` (proof elided · prova elidida)

> Correção direcional sem hipótese de orçamento: qualquer par produzido contém
> uma cabeça real do estado e a cláusula da casa ideal; saturação não gera fita falsa.

```lean
theorem preparaComparacaoPombo_sound {s : EstadoPomboSerial}
    {fitas : List Simbolo × List Simbolo}
    (h : preparaComparacaoPombo s = some fitas) :
    ∃ C : List (ℕ × Bool), ∃ rest : FormulaCrua,
      s.status = .andando ∧ s.resto = C :: rest ∧
      fitas = (codificaClausula C,
        codificaClausula (clausulaCrua s.k s.p s.q (casaNumerica s.k s.i))) := …
```

**def** `TGLExt.PomboBinarioNaFita.contadoresPomboSerial`

> Os cinco campos numéricos na ordem material do estado serializado.

```lean
def contadoresPomboSerial (s : EstadoPomboSerial) : List ℕ :=
  [s.global, s.k, s.q, s.p, s.i]
```

**def** `TGLExt.PomboBinarioNaFita.contadorPombo`

> Valor de um contador; a restrição `Fin 5` torna o default inalcançável.

```lean
def contadorPombo (campo : Fin 5) (s : EstadoPomboSerial) : ℕ :=
  (contadoresPomboSerial s)[campo.val]?.getD 0
```

**def** `TGLExt.PomboBinarioNaFita.projetaContadorPombo`

> Projeção funcional de um contador, sem o seu separador.

```lean
def projetaContadorPombo (campo : Fin 5) (s : EstadoPomboSerial) : List Simbolo :=
  List.replicate (contadorPombo campo s) Simbolo.tick
```

**inductive** `TGLExt.PomboBinarioNaFita.ProjetaContadorLabel`

> Posição de controle: os cinco contadores e uma posição adicional para que o
> sucessor de `Fin 5` nunca precise dar a volta.

```lean
inductive ProjetaContadorLabel : Type
  | le (atual : Fin 6)
  | emiteTick
  | drena
  | fim
  | invalido
  deriving DecidableEq, Fintype
```

**def** `TGLExt.PomboBinarioNaFita.projetaContadorAlvo`

> O alvo de cinco campos embutido nas seis posições de controle.

```lean
def projetaContadorAlvo (alvo : Fin 5) : Fin 6 := Fin.castAdd 1 alvo
```

**def** `TGLExt.PomboBinarioNaFita.projetaContadorProgram`

> Programa genérico dos cinco contadores: pula prefixos, copia somente os ticks
> do alvo, drena fórmula/status e todo sufixo restante e então para.

```lean
def projetaContadorProgram (alvo : Fin 5) : Program Simbolo Simbolo where
  Label := ProjetaContadorLabel
  main := .le 0
  op
    | .le atual => .popInput .invalido fun
        | .tick => if atual = projetaContadorAlvo alvo then .emiteTick else .le atual
        | .sep => if atual = projetaContadorAlvo alvo then .drena else .le (atual + 1)
        | _ => .invalido
    | .emiteTick => .pushOutput .tick (.le (projetaContadorAlvo alvo))
    | .drena => .popInput .fim (fun _ => .drena)
    | .fim => .halt
    | .invalido => .halt
```

**def** `TGLExt.PomboBinarioNaFita.projetaContadorCfg`

> Configuração sem recursos auxiliares além do buffer de leitura.

```lean
def projetaContadorCfg (alvo : Fin 5) (rotulo : ProjetaContadorLabel)
    (entrada saida : List Simbolo) (buffer : Option Simbolo := none) :
    BuilderCfg (projetaContadorProgram alvo) :=
  { initialCfg (projetaContadorProgram alvo) entrada with
    label := some rotulo
    buffer₁ := buffer
    output := saida }
```

**theorem** `TGLExt.PomboBinarioNaFita.projetaContador_compor` (proof elided · prova elidida)

```lean
private theorem projetaContador_compor {α : Type} (F : Option α → Option α)
    {n m : ℕ} {x y z : Option α}
    (hxy : F^[n] x = y) (hyz : F^[m] y = z) : F^[m + n] x = z := …
```

**theorem** `TGLExt.PomboBinarioNaFita.projetaContador_pula_eval` (proof elided · prova elidida)

> Um contador anterior ao alvo é consumido por inteiro, inclusive o separador.

```lean
private theorem projetaContador_pula_eval (alvo : Fin 5) (atual : Fin 6)
    (h : atual ≠ projetaContadorAlvo alvo) (n : ℕ) (rest saida : List Simbolo)
    (buffer : Option Simbolo) :
    (flip Option.bind (step (projetaContadorProgram alvo)))^[n + 1]
      (some (projetaContadorCfg alvo (.le atual)
        (codificaContadorPombo n ++ rest) saida buffer)) =
      some (projetaContadorCfg alvo (.le (atual + 1)) rest saida (some Simbolo.sep)) := …
```

**theorem** `TGLExt.PomboBinarioNaFita.projetaContador_copia_eval` (proof elided · prova elidida)

> O contador alvo é copiado sem o separador; a saída nasce reversa.

```lean
private theorem projetaContador_copia_eval (alvo : Fin 5) (n : ℕ)
    (rest saida : List Simbolo) (buffer : Option Simbolo) :
    (flip Option.bind (step (projetaContadorProgram alvo)))^[2 * n + 1]
      (some (projetaContadorCfg alvo (.le (projetaContadorAlvo alvo))
        (codificaContadorPombo n ++ rest) saida buffer)) =
      some (projetaContadorCfg alvo .drena rest
        ((List.replicate n Simbolo.tick).reverse ++ saida) (some Simbolo.sep)) := …
```

**theorem** `TGLExt.PomboBinarioNaFita.projetaContador_drena_eval` (proof elided · prova elidida)

> O sufixo é totalmente drenado e o buffer termina limpo.

```lean
private theorem projetaContador_drena_eval (alvo : Fin 5)
    (rest saida : List Simbolo) (buffer : Option Simbolo) :
    (flip Option.bind (step (projetaContadorProgram alvo)))^[rest.length + 1]
      (some (projetaContadorCfg alvo .drena rest saida buffer)) =
      some (projetaContadorCfg alvo .fim [] saida none) := …
```

**theorem** `TGLExt.PomboBinarioNaFita.projetaContador_selecionado_eval` (proof elided · prova elidida)

> Da primeira leitura do contador alvo até `halt`, com saída já igual à projeção.

```lean
private theorem projetaContador_selecionado_eval (alvo : Fin 5) (n : ℕ)
    (rest : List Simbolo) (buffer : Option Simbolo) :
    (flip Option.bind (step (projetaContadorProgram alvo)))^[2 * n + rest.length + 3]
      (some (projetaContadorCfg alvo (.le (projetaContadorAlvo alvo))
        (codificaContadorPombo n ++ rest) [] buffer)) =
      some (haltCfg (projetaContadorProgram alvo) (List.replicate n Simbolo.tick)) := …
```

**def** `TGLExt.PomboBinarioNaFita.projetaContadorPomboSteps`

> Relógio exato: uma leitura por célula da fita, uma emissão adicional por tick
> selecionado e dois passos de drenagem final e parada.

```lean
def projetaContadorPomboSteps (campo : Fin 5) (s : EstadoPomboSerial) : ℕ :=
  (codificaPomboSerial s).length + contadorPombo campo s + 2
```

**theorem** `TGLExt.PomboBinarioNaFita.projetaContadorPombo_run_nonempty` (proof elided · prova elidida)

> Existência operacional da família finita; a análise de `Fin 5` ocorre em `Prop`.

```lean
theorem projetaContadorPombo_run_nonempty (campo : Fin 5) (s : EstadoPomboSerial) :
    Nonempty (EvalsToInTime (step (projetaContadorProgram campo))
      (initialCfg (projetaContadorProgram campo) (codificaPomboSerial s))
      (some (haltCfg (projetaContadorProgram campo) (projetaContadorPombo campo s)))
      (projetaContadorPomboSteps campo s)) := …
```

**def** `TGLExt.PomboBinarioNaFita.projetaContadorPombo_run`

> Execução operacional concreta extraída da análise finita acima.

```lean
noncomputable def projetaContadorPombo_run (campo : Fin 5) (s : EstadoPomboSerial) :
    EvalsToInTime (step (projetaContadorProgram campo))
      (initialCfg (projetaContadorProgram campo) (codificaPomboSerial s))
      (some (haltCfg (projetaContadorProgram campo) (projetaContadorPombo campo s)))
      (projetaContadorPomboSteps campo s) :=
  Classical.choice (projetaContadorPombo_run_nonempty campo s)
```

**theorem** `TGLExt.PomboBinarioNaFita.contadorPombo_le_codifica` (proof elided · prova elidida)

> O valor escolhido nunca excede o tamanho do estado que contém seus ticks.

```lean
theorem contadorPombo_le_codifica (campo : Fin 5) (s : EstadoPomboSerial) :
    contadorPombo campo s ≤ (codificaPomboSerial s).length := …
```

**theorem** `TGLExt.PomboBinarioNaFita.projetaContadorPomboSteps_le` (proof elided · prova elidida)

> Cota linear uniforme para a execução exata `N+n+2`.

```lean
theorem projetaContadorPomboSteps_le (campo : Fin 5) (s : EstadoPomboSerial) :
    projetaContadorPomboSteps campo s ≤ 2 * (codificaPomboSerial s).length + 2 := …
```

**def** `TGLExt.PomboBinarioNaFita.projetaContadorPombo_computaEmTempoPolinomial`

> Família de cinco projeções TM2 reais, com entrada serializada e saída `id`.

```lean
noncomputable def projetaContadorPombo_computaEmTempoPolinomial (campo : Fin 5) :
    Turing.TM2ComputableInPolyTime codificaPomboSerial id (projetaContadorPombo campo) := …
```

**def** `TGLExt.PomboBinarioNaFita.projetaFormulaPombo`

> Projeções funcionais restantes, sem decodificar a fórmula.

```lean
def projetaFormulaPombo (s : EstadoPomboSerial) : List Simbolo := codificaSoFormula s.resto
```

**def** `TGLExt.PomboBinarioNaFita.projetaStatusPombo`

```lean
def projetaStatusPombo (s : EstadoPomboSerial) : List Simbolo := codificaStatusPombo s.status
```

**inductive** `TGLExt.PomboBinarioNaFita.ProjetaCaudaLabel`

> Controle da projeção da cauda: cinco contadores, fórmula ou status.

```lean
inductive ProjetaCaudaLabel : Type
  | pulaContador (atual : Fin 6)
  | leFormula
  | emiteFormula (s : Simbolo)
  | drena
  | pulaFormula
  | leStatus
  | emiteStatus (s : Simbolo)
  | fim
  | invalido
  deriving DecidableEq, Fintype
```

**def** `TGLExt.PomboBinarioNaFita.projetaCaudaSep`

> Próxima fase após o separador de um contador; o quinto abre a cauda escolhida.

```lean
def projetaCaudaSep (alvo : Fin 2) (atual : Fin 6) : ProjetaCaudaLabel :=
  if atual = 4 then
    if alvo = 0 then .leFormula else .pulaFormula
  else
    .pulaContador (atual + 1)
```

**def** `TGLExt.PomboBinarioNaFita.projetaCaudaProgram`

> Programa direto das duas projeções; ambas as saídas nascem reversas.

```lean
def projetaCaudaProgram (alvo : Fin 2) : Program Simbolo Simbolo where
  Label := ProjetaCaudaLabel
  main := .pulaContador 0
  op
    | .pulaContador atual => .popInput .invalido fun
        | .tick => .pulaContador atual
        | .sep => projetaCaudaSep alvo atual
        | _ => .invalido
    | .leFormula => .popInput .invalido (fun s => .emiteFormula s)
    | .emiteFormula s => .pushOutput s (if s = .sep then .drena else .leFormula)
    | .drena => .popInput .fim (fun _ => .drena)
    | .pulaFormula => .popInput .invalido fun s => if s = .sep then .leStatus else .pulaFormula
    | .leStatus => .popInput .fim (fun s => .emiteStatus s)
    | .emiteStatus s => .pushOutput s .leStatus
    | .fim => .halt
    | .invalido => .halt
```

**def** `TGLExt.PomboBinarioNaFita.projetaCaudaCfg`

> Configuração da projeção da cauda, sem uso das pilhas de trabalho.

```lean
def projetaCaudaCfg (alvo : Fin 2) (rotulo : ProjetaCaudaLabel)
    (entrada saida : List Simbolo) (buffer : Option Simbolo := none) :
    BuilderCfg (projetaCaudaProgram alvo) :=
  { initialCfg (projetaCaudaProgram alvo) entrada with
    label := some rotulo
    buffer₁ := buffer
    output := saida }
```

**theorem** `TGLExt.PomboBinarioNaFita.projetaCauda_compor` (proof elided · prova elidida)

```lean
private theorem projetaCauda_compor {α : Type} (F : Option α → Option α)
    {n m : ℕ} {x y z : Option α}
    (hxy : F^[n] x = y) (hyz : F^[m] y = z) : F^[m + n] x = z := …
```

**theorem** `TGLExt.PomboBinarioNaFita.projetaCauda_pulaContador_eval` (proof elided · prova elidida)

> Um contador qualquer do prefixo é descartado em `n+1` passos.

```lean
private theorem projetaCauda_pulaContador_eval (alvo : Fin 2) (atual : Fin 6)
    (n : ℕ) (rest saida : List Simbolo) (buffer : Option Simbolo) :
    (flip Option.bind (step (projetaCaudaProgram alvo)))^[n + 1]
      (some (projetaCaudaCfg alvo (.pulaContador atual)
        (codificaContadorPombo n ++ rest) saida buffer)) =
      some (projetaCaudaCfg alvo (projetaCaudaSep alvo atual) rest saida
        (some Simbolo.sep)) := …
```

**theorem** `TGLExt.PomboBinarioNaFita.codificaClausula_sem_sep` (proof elided · prova elidida)

> O corpo de uma cláusula não contém o separador da fórmula/testemunha.

```lean
private theorem codificaClausula_sem_sep (C : List (ℕ × Bool)) :
    Simbolo.sep ∉ codificaClausula C := …
```

**theorem** `TGLExt.PomboBinarioNaFita.codificaFormula_sem_sep` (proof elided · prova elidida)

> O corpo `codificaFormula f` não contém `sep`; com `codificaSoFormula_eq_corpo_sep`, o
> primeiro `sep` após os contadores é o fim de `codificaSoFormula`.

```lean
private theorem codificaFormula_sem_sep (f : FormulaCrua) : Simbolo.sep ∉ codificaFormula f := …
```

**theorem** `TGLExt.PomboBinarioNaFita.codificaSoFormula_eq_corpo_sep` (proof elided · prova elidida)

> A testemunha vazia deixa apenas o separador depois do corpo da fórmula.

```lean
private theorem codificaSoFormula_eq_corpo_sep (f : FormulaCrua) :
    codificaSoFormula f = codificaFormula f ++ [Simbolo.sep] := …
```

**theorem** `TGLExt.PomboBinarioNaFita.projetaCauda_formula_eval` (proof elided · prova elidida)

> Cópia da fórmula inclusive `sep`, seguida da fase que drena o status.

```lean
private theorem projetaCauda_formula_eval (alvo : Fin 2) (xs status : List Simbolo)
    (saida : List Simbolo) (buffer : Option Simbolo) (hs : Simbolo.sep ∉ xs) :
    (flip Option.bind (step (projetaCaudaProgram alvo)))^[2 * xs.length + 2]
      (some (projetaCaudaCfg alvo .leFormula (xs ++ .sep :: status) saida buffer)) =
      some (projetaCaudaCfg alvo .drena status ((xs ++ [Simbolo.sep]).reverse ++ saida)
        (some Simbolo.sep)) := …
```

**theorem** `TGLExt.PomboBinarioNaFita.projetaCauda_drena_eval` (proof elided · prova elidida)

> Drenagem genérica do status depois da projeção da fórmula.

```lean
private theorem projetaCauda_drena_eval (alvo : Fin 2)
    (rest saida : List Simbolo) (buffer : Option Simbolo) :
    (flip Option.bind (step (projetaCaudaProgram alvo)))^[rest.length + 1]
      (some (projetaCaudaCfg alvo .drena rest saida buffer)) =
      some (projetaCaudaCfg alvo .fim [] saida none) := …
```

**theorem** `TGLExt.PomboBinarioNaFita.projetaCauda_pulaFormula_eval` (proof elided · prova elidida)

> Descarte da fórmula até seu primeiro `sep`, sem copiar nenhum símbolo.

```lean
private theorem projetaCauda_pulaFormula_eval (alvo : Fin 2) (xs status : List Simbolo)
    (saida : List Simbolo) (buffer : Option Simbolo) (hs : Simbolo.sep ∉ xs) :
    (flip Option.bind (step (projetaCaudaProgram alvo)))^[xs.length + 1]
      (some (projetaCaudaCfg alvo .pulaFormula (xs ++ .sep :: status) saida buffer)) =
      some (projetaCaudaCfg alvo .leStatus status saida (some Simbolo.sep)) := …
```

**theorem** `TGLExt.PomboBinarioNaFita.projetaCauda_status_eval` (proof elided · prova elidida)

> Cópia dos dois símbolos de status, em ordem reversa e com buffer final limpo.

```lean
private theorem projetaCauda_status_eval (alvo : Fin 2)
    (status saida : List Simbolo) (buffer : Option Simbolo) :
    (flip Option.bind (step (projetaCaudaProgram alvo)))^[2 * status.length + 1]
      (some (projetaCaudaCfg alvo .leStatus status saida buffer)) =
      some (projetaCaudaCfg alvo .fim [] (status.reverse ++ saida) none) := …
```

**def** `TGLExt.PomboBinarioNaFita.projetaCaudaPrefixoSteps`

> Número total de células nos cinco contadores, separadores incluídos.

```lean
def projetaCaudaPrefixoSteps (s : EstadoPomboSerial) : ℕ :=
  s.global + s.k + s.q + s.p + s.i + 5
```

**theorem** `TGLExt.PomboBinarioNaFita.projetaCauda_aposContadores_eval` (proof elided · prova elidida)

> Prefixo comum: da configuração inicial ao início de fórmula/status.

```lean
private theorem projetaCauda_aposContadores_eval (alvo : Fin 2) (s : EstadoPomboSerial) :
    (flip Option.bind (step (projetaCaudaProgram alvo)))^[projetaCaudaPrefixoSteps s]
      (some (initialCfg (projetaCaudaProgram alvo) (codificaPomboSerial s))) =
      some (projetaCaudaCfg alvo (projetaCaudaSep alvo 4)
        (codificaSoFormula s.resto ++ codificaStatusPombo s.status) [] (some Simbolo.sep)) := …
```

**def** `TGLExt.PomboBinarioNaFita.projetaFormulaPomboReversaSteps`

> Relógio exato da projeção direta da fórmula, com a saída reversa.

```lean
def projetaFormulaPomboReversaSteps (s : EstadoPomboSerial) : ℕ :=
  (codificaPomboSerial s).length + (codificaSoFormula s.resto).length + 2
```

**def** `TGLExt.PomboBinarioNaFita.projetaFormulaPomboReversa_run`

> Execução completa da fórmula, sem decodificação ou reconstrução.

```lean
def projetaFormulaPomboReversa_run (s : EstadoPomboSerial) :
    EvalsToInTime (step (projetaCaudaProgram 0))
      (initialCfg (projetaCaudaProgram 0) (codificaPomboSerial s))
      (some (haltCfg (projetaCaudaProgram 0) (projetaFormulaPombo s).reverse))
      (projetaFormulaPomboReversaSteps s) := …
```

**def** `TGLExt.PomboBinarioNaFita.projetaStatusPomboReversaSteps`

> Relógio exato da projeção direta do status, também com saída reversa.

```lean
def projetaStatusPomboReversaSteps (s : EstadoPomboSerial) : ℕ :=
  (codificaPomboSerial s).length + (codificaStatusPombo s.status).length + 2
```

**def** `TGLExt.PomboBinarioNaFita.projetaStatusPomboReversa_run`

> Execução completa do status: fórmula descartada até `sep` e cauda copiada.

```lean
def projetaStatusPomboReversa_run (s : EstadoPomboSerial) :
    EvalsToInTime (step (projetaCaudaProgram 1))
      (initialCfg (projetaCaudaProgram 1) (codificaPomboSerial s))
      (some (haltCfg (projetaCaudaProgram 1) (projetaStatusPombo s).reverse))
      (projetaStatusPomboReversaSteps s) := …
```

**theorem** `TGLExt.PomboBinarioNaFita.projetaFormulaPomboReversaSteps_le` (proof elided · prova elidida)

> O relógio da projeção da fórmula, de saída reversa, é linear: no máximo
> `2·|codificaPomboSerial s| + 2` passos.

```lean
theorem projetaFormulaPomboReversaSteps_le (s : EstadoPomboSerial) :
    projetaFormulaPomboReversaSteps s ≤ 2 * (codificaPomboSerial s).length + 2 := …
```

**theorem** `TGLExt.PomboBinarioNaFita.projetaStatusPomboReversaSteps_le` (proof elided · prova elidida)

> O relógio da projeção do status, de saída reversa, é linear: no máximo
> `2·|codificaPomboSerial s| + 2` passos.

```lean
theorem projetaStatusPomboReversaSteps_le (s : EstadoPomboSerial) :
    projetaStatusPomboReversaSteps s ≤ 2 * (codificaPomboSerial s).length + 2 := …
```

**def** `TGLExt.PomboBinarioNaFita.projetaFormulaPomboReversa_computaEmTempoPolinomial`

> Contrato da fórmula antes da reversão, com relógio linear explícito.

```lean
noncomputable def projetaFormulaPomboReversa_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime codificaPomboSerial id
      (fun s : EstadoPomboSerial => (projetaFormulaPombo s).reverse) := …
```

**def** `TGLExt.PomboBinarioNaFita.projetaFormulaPombo_computaEmTempoPolinomial`

> Projeção polinomial da fórmula, na ordem original de `codificaSoFormula`.

```lean
noncomputable def projetaFormulaPombo_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime codificaPomboSerial id projetaFormulaPombo := by
  let composed := Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch
    projetaFormulaPomboReversa_computaEmTempoPolinomial
    (reverse_computableInPolyTime (Γ := Simbolo))
  let M := Classical.choice composed
  refine
    { tm := M.tm
      inputAlphabet := M.inputAlphabet
      outputAlphabet := M.outputAlphabet
      time := M.time
      outputsFun := ?_ }
  intro s
  have h := M.outputsFun s
  simpa [Function.comp_def] using h
```

**def** `TGLExt.PomboBinarioNaFita.projetaStatusPomboReversa_computaEmTempoPolinomial`

> Contrato do status antes da reversão, com o mesmo envelope linear.

```lean
noncomputable def projetaStatusPomboReversa_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime codificaPomboSerial id
      (fun s : EstadoPomboSerial => (projetaStatusPombo s).reverse) := …
```

**def** `TGLExt.PomboBinarioNaFita.projetaStatusPombo_computaEmTempoPolinomial`

> Projeção polinomial dos dois símbolos de status, na ordem original.

```lean
noncomputable def projetaStatusPombo_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime codificaPomboSerial id projetaStatusPombo := by
  let composed := Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch
    projetaStatusPomboReversa_computaEmTempoPolinomial
    (reverse_computableInPolyTime (Γ := Simbolo))
  let M := Classical.choice composed
  refine
    { tm := M.tm
      inputAlphabet := M.inputAlphabet
      outputAlphabet := M.outputAlphabet
      time := M.time
      outputsFun := ?_ }
  intro s
  have h := M.outputsFun s
  simpa [Function.comp_def] using h
```

**def** `TGLExt.PomboBinarioNaFita.ticksParaFrameBody`

> Converte os ticks projetados do estado em ticks de `UnaryFrameSym`.

```lean
def ticksParaFrameBody : LoopBody Simbolo UnaryFrameSym where
  emit s := if s = Simbolo.tick then [UnaryFrameSym.tick] else []
  cost _ := 1
  emit_length_le_cost s := by
    split <;> simp
```

**theorem** `TGLExt.PomboBinarioNaFita.ticksParaFrame_replicate` (proof elided · prova elidida)

> A conversão preserva exatamente a repetição unária.

```lean
theorem ticksParaFrame_replicate (n : ℕ) :
    (List.replicate n Simbolo.tick).flatMap ticksParaFrameBody.emit =
      List.replicate n UnaryFrameSym.tick := …
```

**def** `TGLExt.PomboBinarioNaFita.contadorFramePombo`

> Campo numérico projetado diretamente no alfabeto de frames.

```lean
def contadorFramePombo (campo : Fin 5) (s : EstadoPomboSerial) : List UnaryFrameSym :=
  List.replicate (contadorPombo campo s) UnaryFrameSym.tick
```

**def** `TGLExt.PomboBinarioNaFita.projetaContadorFrame_computaEmTempoPolinomial`

> Composição de uma projeção verificada com a conversão local de ticks.

```lean
noncomputable def projetaContadorFrame_computaEmTempoPolinomial (campo : Fin 5) :
    Turing.TM2ComputableInPolyTime codificaPomboSerial id (contadorFramePombo campo) := by
  let composed := Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch
    (projetaContadorPombo_computaEmTempoPolinomial campo)
    (boundedLoop_computableInPolyTime ticksParaFrameBody)
  let M := Classical.choice composed
  refine
    { tm := M.tm
      inputAlphabet := M.inputAlphabet
      outputAlphabet := M.outputAlphabet
      time := M.time
      outputsFun := ?_ }
  intro s
  have h := M.outputsFun s
  simpa [Function.comp_def, contadorFramePombo, projetaContadorPombo,
    ticksParaFrame_replicate] using h
```

**inductive** `TGLExt.PomboBinarioNaFita.SepConstPomboLabel`

> Controle da máquina que drena a entrada e emite um separador.

```lean
inductive SepConstPomboLabel : Type
  | drena | emite | fim
  deriving DecidableEq, Fintype
```

**def** `TGLExt.PomboBinarioNaFita.sepConstPomboProgram`

> Separador constante sem depender de a entrada ser vazia.

```lean
def sepConstPomboProgram : Program Simbolo UnaryFrameSym where
  Label := SepConstPomboLabel
  main := .drena
  op
    | .drena => .popInput .emite (fun _ => .drena)
    | .emite => .pushOutput .separator .fim
    | .fim => .halt
```

**def** `TGLExt.PomboBinarioNaFita.sepConstPomboCfg`

> Configuração da máquina constante.

```lean
def sepConstPomboCfg (rotulo : SepConstPomboLabel) (entrada : List Simbolo)
    (saida : List UnaryFrameSym) (buffer : Option Simbolo := none) :
    BuilderCfg sepConstPomboProgram :=
  { initialCfg sepConstPomboProgram entrada with
    label := some rotulo
    buffer₁ := buffer
    output := saida }
```

**theorem** `TGLExt.PomboBinarioNaFita.sepConstPombo_compor` (proof elided · prova elidida)

```lean
private theorem sepConstPombo_compor {α : Type} (F : Option α → Option α)
    {n m : ℕ} {x y z : Option α}
    (hxy : F^[n] x = y) (hyz : F^[m] y = z) : F^[m + n] x = z := …
```

**theorem** `TGLExt.PomboBinarioNaFita.sepConstPombo_drena_eval` (proof elided · prova elidida)

```lean
private theorem sepConstPombo_drena_eval (entrada : List Simbolo)
    (saida : List UnaryFrameSym) (buffer : Option Simbolo) :
    (flip Option.bind (step sepConstPomboProgram))^[entrada.length + 1]
      (some (sepConstPomboCfg .drena entrada saida buffer)) =
      some (sepConstPomboCfg .emite [] saida none) := …
```

**def** `TGLExt.PomboBinarioNaFita.sepConstPomboSteps`

> Relógio exato da drenagem seguida da emissão constante.

```lean
def sepConstPomboSteps (s : EstadoPomboSerial) : ℕ := (codificaPomboSerial s).length + 3
```

**def** `TGLExt.PomboBinarioNaFita.sepConstPombo_run`

> Execução do separador constante com entrada e buffer limpos no final.

```lean
def sepConstPombo_run (s : EstadoPomboSerial) :
    EvalsToInTime (step sepConstPomboProgram)
      (initialCfg sepConstPomboProgram (codificaPomboSerial s))
      (some (haltCfg sepConstPomboProgram [UnaryFrameSym.separator]))
      (sepConstPomboSteps s) := …
```

**def** `TGLExt.PomboBinarioNaFita.sepConstPombo_computaEmTempoPolinomial`

> O separador constante tem relógio `X+3`.

```lean
noncomputable def sepConstPombo_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime codificaPomboSerial id
      (fun _ : EstadoPomboSerial => [UnaryFrameSym.separator]) := …
```

**def** `TGLExt.PomboBinarioNaFita.camposCasaPombo`

> Campos `(k,i,global)` exigidos pela casa sem testemunha.

```lean
def camposCasaPombo (s : EstadoPomboSerial) : List Unit × (List Unit × List Unit) :=
  (List.replicate s.k (), List.replicate s.i (), List.replicate s.global ())
```

**def** `TGLExt.PomboBinarioNaFita.entradaCasaPombo_computaEmTempoPolinomial`

> Concatenação real de `k`, `i` e `global`, cada um com seu separador.

```lean
noncomputable def entradaCasaPombo_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime codificaPomboSerial
      (fun p : List Unit × (List Unit × List Unit) =>
        entradaCasaFrame p.1 p.2.1 p.2.2)
      camposCasaPombo := …
```

**def** `TGLExt.PomboBinarioNaFita.casaNumericaLimitadaDeEstado_computaEmTempoPolinomial`

> Casa limitada diretamente sobre o estado serializado, com saturação preservada
> como `none` no codec `codificaOpcaoBits`.

```lean
noncomputable def casaNumericaLimitadaDeEstado_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime codificaPomboSerial codificaOpcaoBits
      (fun s : EstadoPomboSerial => casaNumericaLimitada s.k s.global s.i) := by
  let composed := Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch
    entradaCasaPombo_computaEmTempoPolinomial
    casaNumericaLimitada_semTestemunha_computaEmTempoPolinomial
  let M := Classical.choice composed
  refine
    { tm := M.tm
      inputAlphabet := M.inputAlphabet
      outputAlphabet := M.outputAlphabet
      time := M.time
      outputsFun := ?_ }
  intro s
  have h := M.outputsFun s
  simpa [Function.comp_def, camposCasaPombo] using h
```

**def** `TGLExt.PomboBinarioNaFita.opcaoBitsParaClausulaBody`

> Converte o codec da opção de bits em campos de uma cláusula; o `none` final
> é apenas delimitador e não acrescenta nenhum campo.

```lean
def opcaoBitsParaClausulaBody : LoopBody (Option Bool) UnaryFrameSym where
  emit
    | some false => [.separator]
    | some true => [.tick, .separator]
    | none => []
  cost
    | some _ => 2
    | none => 0
  emit_length_le_cost r := by
    cases r with
    | none => simp
    | some b => cases b <;> simp
```

**theorem** `TGLExt.PomboBinarioNaFita.opcaoBitsParaClausula_flatMap` (proof elided · prova elidida)

> A conversão dá exatamente `encodeUnaryFrame ((r.getD []).map valorBitClausula)`; de `none` sai
> o frame vazio.

```lean
theorem opcaoBitsParaClausula_flatMap (r : Option (List Bool)) :
    (codificaOpcaoBits r).flatMap opcaoBitsParaClausulaBody.emit =
      encodeUnaryFrame ((r.getD []).map valorBitClausula) := …
```

**def** `TGLExt.PomboBinarioNaFita.opcaoBitsParaClausula_computaEmTempoPolinomial`

> Conversão tipada da saída da casa para os campos de montagem.

```lean
noncomputable def opcaoBitsParaClausula_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime codificaOpcaoBits id
      (fun r : Option (List Bool) => encodeUnaryFrame ((r.getD []).map valorBitClausula)) := by
  let B := boundedLoop_computableInPolyTime opcaoBitsParaClausulaBody
  refine
    { tm := B.tm
      inputAlphabet := B.inputAlphabet
      outputAlphabet := B.outputAlphabet
      time := B.time
      outputsFun := ?_ }
  intro r
  have h := B.outputsFun (codificaOpcaoBits r)
  simpa [opcaoBitsParaClausula_flatMap] using h
```

**def** `TGLExt.PomboBinarioNaFita.entradaClausulaDeEstado`

> Entrada de montagem associada aos campos do estado; o `getD` dá a lista vazia quando a casa
> limitada satura, e o contrato da cláusula esperada, abaixo, só lê estados de casa disponível.

```lean
def entradaClausulaDeEstado (s : EstadoPomboSerial) : EntradaClausulaPombo :=
  ⟨s.k, s.p, s.q, (casaNumericaLimitada s.k s.global s.i).getD []⟩
```

**def** `TGLExt.PomboBinarioNaFita.entradaClausulaDeEstado_computaEmTempoPolinomial`

> TM2 de tempo polinomial que leva `codificaPomboSerial s` a
> `codificaEntradaClausulaPombo (entradaClausulaDeEstado s)`.

```lean
noncomputable def entradaClausulaDeEstado_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime codificaPomboSerial codificaEntradaClausulaPombo
      entradaClausulaDeEstado := …
```

**def** `TGLExt.PomboBinarioNaFita.EstadoCasaDisponivel`

> Estados para os quais a casa limitada não saturou.

```lean
def EstadoCasaDisponivel : Type :=
  {s : EstadoPomboSerial // casaNumericaLimitada s.k s.global s.i ≠ none}
```

**theorem** `TGLExt.PomboBinarioNaFita.casaDisponivel_getD` (proof elided · prova elidida)

> No domínio disponível, o valor transportado é exatamente a casa ideal.

```lean
theorem casaDisponivel_getD (s : EstadoCasaDisponivel) :
    (casaNumericaLimitada s.1.k s.1.global s.1.i).getD [] = casaNumerica s.1.k s.1.i := …
```

**def** `TGLExt.PomboBinarioNaFita.clausulaEsperadaDeEstado_computaEmTempoPolinomial`

> Produção polinomial da cláusula esperada sobre estados com casa disponível.
> A cabeça não é incluída neste contrato parcial e nenhum caso saturado é admitido.

```lean
noncomputable def clausulaEsperadaDeEstado_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime
      (fun s : EstadoCasaDisponivel => codificaPomboSerial s.1) id
      (fun s : EstadoCasaDisponivel =>
        codificaClausula (clausulaCrua s.1.k s.1.p s.1.q (casaNumerica s.1.k s.1.i))) := by
  let composed := Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch
    entradaClausulaDeEstado_computaEmTempoPolinomial
    montaClausulaPombo_computaEmTempoPolinomial
  let M := Classical.choice composed
  refine
    { tm := M.tm
      inputAlphabet := M.inputAlphabet
      outputAlphabet := M.outputAlphabet
      time := M.time
      outputsFun := ?_ }
  intro s
  have h := M.outputsFun s.1
  simpa [Function.comp_def, entradaClausulaDeEstado, casaDisponivel_getD] using h
```

**def** `TGLExt.PomboBinarioNaFita.cabecaCaudaFormulaDeEstado`

> Palavra da separação de cabeça e cauda aplicada a `s.resto`: `codificaSeparacaoCabeca (separaCabecaFormula s.resto)`.

```lean
def cabecaCaudaFormulaDeEstado (s : EstadoPomboSerial) : List (Option Simbolo) :=
  codificaSeparacaoCabeca (separaCabecaFormula s.resto)
```

**def** `TGLExt.PomboBinarioNaFita.projetaFormulaTipadaPombo_computaEmTempoPolinomial`

> TM2 polinomial, para todo estado `s`, que escreve `codificaSoFormula s.resto` a partir de `codificaPomboSerial s`
> (a projeção da fórmula restante, com a saída lida pelo codec `codificaSoFormula`).

```lean
noncomputable def projetaFormulaTipadaPombo_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime codificaPomboSerial codificaSoFormula
      (fun s : EstadoPomboSerial => s.resto) := by
  let P := projetaFormulaPombo_computaEmTempoPolinomial
  refine
    { tm := P.tm
      inputAlphabet := P.inputAlphabet
      outputAlphabet := P.outputAlphabet
      time := P.time
      outputsFun := ?_ }
  intro s
  have h := P.outputsFun s
  simpa [projetaFormulaPombo] using h
```

**def** `TGLExt.PomboBinarioNaFita.separaCabecaFormulaDeEstado_computaEmTempoPolinomial`

> TM2 polinomial, para todo estado `s`, que escreve `cabecaCaudaFormulaDeEstado s` a partir de `codificaPomboSerial s`
> (a projeção de `s.resto` seguida da separação de cabeça e cauda).

```lean
noncomputable def separaCabecaFormulaDeEstado_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime codificaPomboSerial id cabecaCaudaFormulaDeEstado := by
  let composed := Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch
    projetaFormulaTipadaPombo_computaEmTempoPolinomial
    separaCabecaFormula_computaEmTempoPolinomial
  let M := Classical.choice composed
  refine
    { tm := M.tm
      inputAlphabet := M.inputAlphabet
      outputAlphabet := M.outputAlphabet
      time := M.time
      outputsFun := ?_ }
  intro s
  have h := M.outputsFun s
  simpa [Function.comp_def, cabecaCaudaFormulaDeEstado] using h
```

**theorem** `TGLExt.PomboBinarioNaFita.cabecaCaudaFormulaDeEstado_cons` (proof elided · prova elidida)

> Se `s.resto = C :: rest`, a palavra é `codificaClausula C`, um `none`, `codificaSoFormula rest` e um `none` final
> (cada símbolo dentro de `some`, exceto os `none`).

```lean
theorem cabecaCaudaFormulaDeEstado_cons (s : EstadoPomboSerial)
    (C : List (ℕ × Bool)) (rest : FormulaCrua) (hr : s.resto = C :: rest) :
    cabecaCaudaFormulaDeEstado s =
      (codificaClausula C).map some ++ [none] ++
        (codificaSoFormula rest).map some ++ [none] := …
```

**def** `TGLExt.PomboBinarioNaFita.estadoPomboNaoSaturadoDe`

> Cópia de `s` com `global := 1` e `k := 0`; os demais campos, inclusive `i`, ficam como em `s`.

```lean
def estadoPomboNaoSaturadoDe (s : EstadoPomboSerial) : EstadoPomboSerial :=
  {s with global := 1, k := 0}
```

**theorem** `TGLExt.PomboBinarioNaFita.estadoPomboNaoSaturadoDe_disponivel` (proof elided · prova elidida)

> Para todo estado `s`, `casaNumericaLimitada` do estado com `global := 1` e `k := 0` não é `none`, qualquer que seja `i`.

```lean
theorem estadoPomboNaoSaturadoDe_disponivel (s : EstadoPomboSerial) :
    casaNumericaLimitada (estadoPomboNaoSaturadoDe s).k
      (estadoPomboNaoSaturadoDe s).global (estadoPomboNaoSaturadoDe s).i ≠ none := …
```

**def** `TGLExt.PomboBinarioNaFita.estadoOuPadrao`

> `s` se `2 ^ s.k ≤ s.global` (a casa limitada não é `none`); senão `estadoPomboNaoSaturadoDe s`.

```lean
def estadoOuPadrao (s : EstadoPomboSerial) : EstadoPomboSerial :=
  if 2 ^ s.k ≤ s.global then s else estadoPomboNaoSaturadoDe s
```

**def** `TGLExt.PomboBinarioNaFita.estadoOuPadraoDisponivel`

> O par de `estadoOuPadrao s` com a prova de que a casa limitada dele não é `none`.

```lean
def estadoOuPadraoDisponivel (s : EstadoPomboSerial) : EstadoCasaDisponivel :=
  ⟨estadoOuPadrao s, by
    by_cases h : 2 ^ s.k ≤ s.global
    · simp [estadoOuPadrao, h, casaNumericaLimitada_some h]
    · simpa [estadoOuPadrao, h] using estadoPomboNaoSaturadoDe_disponivel s⟩
```

**def** `TGLExt.PomboBinarioNaFita.primeiroSinal`

> Palavra de um símbolo: `vazio` se a entrada é vazia; senão `Simbolo.um` se `p` vale no primeiro elemento e
> `Simbolo.zero` se não.

```lean
def primeiroSinal {Γ : Type} (p : Γ → Bool) (vazio : Simbolo) : List Γ → List Simbolo
  | [] => [vazio]
  | a :: _ => [if p a then Simbolo.um else Simbolo.zero]
```

**inductive** `TGLExt.PomboBinarioNaFita.PrimeiroSinalLabel`

> Controle finito do detector e da drenagem do sufixo.

```lean
inductive PrimeiroSinalLabel : Type
  | inicio | emite (s : Simbolo) | drena | fim
  deriving DecidableEq, Fintype
```

**def** `TGLExt.PomboBinarioNaFita.primeiroSinalProgram`

> Programa genérico do detector.

```lean
def primeiroSinalProgram {Γ : Type} [Fintype Γ] (p : Γ → Bool) (vazio : Simbolo) :
    Program Γ Simbolo where
  Label := PrimeiroSinalLabel
  main := .inicio
  op
    | .inicio => .popInput (.emite vazio) (fun a => .emite (if p a then .um else .zero))
    | .emite s => .pushOutput s .drena
    | .drena => .popInput .fim (fun _ => .drena)
    | .fim => .halt
```

**def** `TGLExt.PomboBinarioNaFita.primeiroSinalCfg`

> Configuração do detector.

```lean
def primeiroSinalCfg {Γ : Type} [Fintype Γ] (p : Γ → Bool) (vazio : Simbolo)
    (rotulo : PrimeiroSinalLabel) (entrada : List Γ) (saida : List Simbolo)
    (buffer : Option Γ := none) : BuilderCfg (primeiroSinalProgram p vazio) :=
  { initialCfg (primeiroSinalProgram p vazio) entrada with
    label := some rotulo
    buffer₁ := buffer
    output := saida }
```

**theorem** `TGLExt.PomboBinarioNaFita.primeiroSinal_compor` (proof elided · prova elidida)

```lean
private theorem primeiroSinal_compor {α : Type} (F : Option α → Option α)
    {n m : ℕ} {x y z : Option α}
    (hxy : F^[n] x = y) (hyz : F^[m] y = z) : F^[m + n] x = z := …
```

**theorem** `TGLExt.PomboBinarioNaFita.primeiroSinal_drena_eval` (proof elided · prova elidida)

```lean
private theorem primeiroSinal_drena_eval {Γ : Type} [Fintype Γ]
    (p : Γ → Bool) (vazio : Simbolo) (entrada : List Γ) (saida : List Simbolo)
    (buffer : Option Γ) :
    (flip Option.bind (step (primeiroSinalProgram p vazio)))^[entrada.length + 1]
      (some (primeiroSinalCfg p vazio .drena entrada saida buffer)) =
      some (primeiroSinalCfg p vazio .fim [] saida none) := …
```

**def** `TGLExt.PomboBinarioNaFita.primeiroSinalSteps`

> A cota de passos do detector: 4 na entrada vazia; `rest.length + 4` em `a :: rest`.

```lean
def primeiroSinalSteps {Γ : Type} : List Γ → ℕ
  | [] => 4
  | _ :: rest => rest.length + 4
```

**def** `TGLExt.PomboBinarioNaFita.primeiroSinal_run`

> Para toda entrada, o programa do detector chega à configuração de parada com saída
> `primeiroSinal p vazio entrada` em no máximo `primeiroSinalSteps entrada` passos.

```lean
def primeiroSinal_run {Γ : Type} [Fintype Γ] (p : Γ → Bool) (vazio : Simbolo)
    (entrada : List Γ) :
    EvalsToInTime (step (primeiroSinalProgram p vazio))
      (initialCfg (primeiroSinalProgram p vazio) entrada)
      (some (haltCfg (primeiroSinalProgram p vazio) (primeiroSinal p vazio entrada)))
      (primeiroSinalSteps entrada) := …
```

**def** `TGLExt.PomboBinarioNaFita.primeiroSinal_computaEmTempoPolinomial`

> TM2 com cota de tempo `|entrada| + 4` que escreve `primeiroSinal p vazio entrada` para toda `entrada : List Γ`.

```lean
noncomputable def primeiroSinal_computaEmTempoPolinomial {Γ : Type} [Fintype Γ]
    (p : Γ → Bool) (vazio : Simbolo) :
    Turing.TM2ComputableInPolyTime id id (primeiroSinal p vazio) := …
```

**def** `TGLExt.PomboBinarioNaFita.casaPositivaSinal`

> `casaPositivaSinal r` é `[Simbolo.um]` se `codificaOpcaoBits r` começa por um bit
> (`r = some (b :: _)`) e `[Simbolo.zero]` se começa por `none` (`r = none` ou `r = some []`, que têm
> a mesma codificação). `contadorZeroSinal w` é `[Simbolo.um]` se `w` é vazia e `[Simbolo.zero]`
> senão. `contadorPositivoSinal w` é `[Simbolo.um]` se `w` não é vazia e `[Simbolo.zero]` se é vazia.

```lean
def casaPositivaSinal (r : Option (List Bool)) : List Simbolo :=
  primeiroSinal (fun a : Option Bool => a.isSome) Simbolo.zero (codificaOpcaoBits r)
```

**def** `TGLExt.PomboBinarioNaFita.contadorZeroSinal`

```lean
def contadorZeroSinal (w : List Simbolo) : List Simbolo :=
  primeiroSinal (fun _ : Simbolo => false) Simbolo.um w
```

**def** `TGLExt.PomboBinarioNaFita.contadorPositivoSinal`

```lean
def contadorPositivoSinal (w : List Simbolo) : List Simbolo :=
  primeiroSinal (fun _ : Simbolo => true) Simbolo.zero w
```

**def** `TGLExt.PomboBinarioNaFita.casaPositivaSinal_computaEmTempoPolinomial`

> TM2 polinomial que escreve `casaPositivaSinal r` a partir de `codificaOpcaoBits r`, para toda `r : Option (List Bool)`.

```lean
noncomputable def casaPositivaSinal_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime codificaOpcaoBits id casaPositivaSinal := by
  let P := primeiroSinal_computaEmTempoPolinomial
    (fun a : Option Bool => a.isSome) Simbolo.zero
  refine
    { tm := P.tm
      inputAlphabet := P.inputAlphabet
      outputAlphabet := P.outputAlphabet
      time := P.time
      outputsFun := ?_ }
  intro r
  exact P.outputsFun (codificaOpcaoBits r)
```

**def** `TGLExt.PomboBinarioNaFita.casaPositivaDeEstado_computaEmTempoPolinomial`

> TM2 polinomial, para todo estado `s`, que escreve `casaPositivaSinal (casaNumericaLimitada s.k s.global s.i)`.

```lean
noncomputable def casaPositivaDeEstado_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime codificaPomboSerial id
      (fun s => casaPositivaSinal (casaNumericaLimitada s.k s.global s.i)) := by
  let composed := Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch
    casaNumericaLimitadaDeEstado_computaEmTempoPolinomial
    casaPositivaSinal_computaEmTempoPolinomial
  exact Classical.choice composed
```

**def** `TGLExt.PomboBinarioNaFita.kZeroDeEstado_computaEmTempoPolinomial`

> TM2 de tempo polinomial que, em todo estado `s`, escreve
> `contadorZeroSinal (projetaContadorPombo 1 s)`: `[Simbolo.um]` se `s.k = 0` e `[Simbolo.zero]`
> senão.

```lean
noncomputable def kZeroDeEstado_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime codificaPomboSerial id
      (fun s => contadorZeroSinal (projetaContadorPombo 1 s)) := by
  let composed := Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch
    (projetaContadorPombo_computaEmTempoPolinomial 1)
    (primeiroSinal_computaEmTempoPolinomial (fun _ : Simbolo => false) Simbolo.um)
  exact Classical.choice composed
```

**def** `TGLExt.PomboBinarioNaFita.globalPositivoDeEstado_computaEmTempoPolinomial`

> TM2 polinomial, para todo estado `s`, que escreve `[Simbolo.um]` se `s.global > 0` e `[Simbolo.zero]` se `s.global = 0`
> (`contadorPositivoSinal (projetaContadorPombo 0 s)`).

```lean
noncomputable def globalPositivoDeEstado_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime codificaPomboSerial id
      (fun s => contadorPositivoSinal (projetaContadorPombo 0 s)) := by
  let composed := Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch
    (projetaContadorPombo_computaEmTempoPolinomial 0)
    (primeiroSinal_computaEmTempoPolinomial (fun _ : Simbolo => true) Simbolo.zero)
  exact Classical.choice composed
```

**def** `TGLExt.PomboBinarioNaFita.tresSinaisPombo`

> A concatenação de `casaPositivaSinal (casaNumericaLimitada s.k s.global s.i)`,
> `contadorZeroSinal (projetaContadorPombo 1 s)` e `contadorPositivoSinal (projetaContadorPombo 0 s)`:
> três símbolos.

```lean
def tresSinaisPombo (s : EstadoPomboSerial) : List Simbolo :=
  casaPositivaSinal (casaNumericaLimitada s.k s.global s.i) ++
    contadorZeroSinal (projetaContadorPombo 1 s) ++
    contadorPositivoSinal (projetaContadorPombo 0 s)
```

**def** `TGLExt.PomboBinarioNaFita.tresSinaisPombo_computaEmTempoPolinomial`

> TM2 polinomial, para todo estado `s`, que escreve `tresSinaisPombo s` a partir de `codificaPomboSerial s`, cada sinal
> calculado sobre a mesma entrada.

```lean
noncomputable def tresSinaisPombo_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime codificaPomboSerial id tresSinaisPombo := by
  let PZ := fixedPairSameInputConcat_computableInPolyTime
    simboloClausulaPar simboloClausulaDePar simboloClausulaDePar_par
    casaPositivaDeEstado_computaEmTempoPolinomial kZeroDeEstado_computaEmTempoPolinomial
  let PZG := fixedPairSameInputConcat_computableInPolyTime
    simboloClausulaPar simboloClausulaDePar simboloClausulaDePar_par
    PZ globalPositivoDeEstado_computaEmTempoPolinomial
  refine
    { tm := PZG.tm
      inputAlphabet := PZG.inputAlphabet
      outputAlphabet := PZG.outputAlphabet
      time := PZG.time
      outputsFun := ?_ }
  intro s
  exact PZG.outputsFun s
```

**def** `TGLExt.PomboBinarioNaFita.sinalPositivo`

> `true` em `Simbolo.um`; `false` em qualquer outro símbolo.

```lean
def sinalPositivo : Simbolo → Bool
  | .um => true
  | _ => false
```

**def** `TGLExt.PomboBinarioNaFita.disponibilidadeTres`

> Em `p :: z :: g :: _`: `[Simbolo.um]` se `p` é `um`, ou se `z` e `g` são `um`; senão
> `[Simbolo.zero]`. Em entrada com menos de três símbolos: `[Simbolo.zero]`.

```lean
def disponibilidadeTres : List Simbolo → List Simbolo
  | p :: z :: g :: _ =>
      [if sinalPositivo p || (sinalPositivo z && sinalPositivo g) then Simbolo.um
        else Simbolo.zero]
  | _ => [Simbolo.zero]
```

**inductive** `TGLExt.PomboBinarioNaFita.DisponibilidadeLabel`

> Controle do combinador de três sinais.

```lean
inductive DisponibilidadeLabel : Type
  | l0 | l1 (p : Simbolo) | l2 (p z : Simbolo) | emite (b : Bool) | drena | fim | invalido
  deriving DecidableEq, Fintype
```

**def** `TGLExt.PomboBinarioNaFita.disponibilidadeProgram`

> Programa do teste de três sinais.

```lean
def disponibilidadeProgram : Program Simbolo Simbolo where
  Label := DisponibilidadeLabel
  main := .l0
  op
    | .l0 => .popInput .invalido (fun p => .l1 p)
    | .l1 p => .popInput .invalido (fun z => .l2 p z)
    | .l2 p z => .popInput .invalido (fun g =>
        .emite (sinalPositivo p || (sinalPositivo z && sinalPositivo g)))
    | .emite b => .pushOutput (if b then .um else .zero) .drena
    | .drena => .popInput .fim (fun _ => .drena)
    | .fim => .halt
    | .invalido => .pushOutput .zero .fim
```

**def** `TGLExt.PomboBinarioNaFita.disponibilidadeTres_run`

> Para a entrada `[p, z, g]`, o programa chega à configuração de parada com saída `disponibilidadeTres [p, z, g]` em
> no máximo 6 passos.

```lean
def disponibilidadeTres_run (p z g : Simbolo) :
    EvalsToInTime (step disponibilidadeProgram)
      (initialCfg disponibilidadeProgram [p, z, g])
      (some (haltCfg disponibilidadeProgram (disponibilidadeTres [p, z, g]))) 6 := by
  exact ⟨⟨6, by rfl⟩, le_rfl⟩
```

**def** `TGLExt.PomboBinarioNaFita.disponibilidadeCfg`

> Configuração para a drenagem de sufixos do combinador.

```lean
def disponibilidadeCfg (rotulo : DisponibilidadeLabel) (entrada saida : List Simbolo)
    (buffer : Option Simbolo := none) : BuilderCfg disponibilidadeProgram :=
  { initialCfg disponibilidadeProgram entrada with
    label := some rotulo
    buffer₁ := buffer
    output := saida }
```

**theorem** `TGLExt.PomboBinarioNaFita.disponibilidade_drena_eval` (proof elided · prova elidida)

```lean
private theorem disponibilidade_drena_eval (entrada saida : List Simbolo)
    (buffer : Option Simbolo) :
    (flip Option.bind (step disponibilidadeProgram))^[entrada.length + 1]
      (some (disponibilidadeCfg .drena entrada saida buffer)) =
      some (disponibilidadeCfg .fim [] saida none) := …
```

**def** `TGLExt.PomboBinarioNaFita.disponibilidadeTres_run_suffix`

> Para a entrada `p :: z :: g :: rest`, o programa chega à configuração de parada com saída
> `disponibilidadeTres (p :: z :: g :: rest)` em no máximo `rest.length + 6` passos.

```lean
def disponibilidadeTres_run_suffix (p z g : Simbolo) (rest : List Simbolo) :
    EvalsToInTime (step disponibilidadeProgram)
      (initialCfg disponibilidadeProgram (p :: z :: g :: rest))
      (some (haltCfg disponibilidadeProgram (disponibilidadeTres (p :: z :: g :: rest))))
      (rest.length + 6) := …
```

**def** `TGLExt.PomboBinarioNaFita.disponibilidadeTresSteps`

> A cota de passos do teste: 3, 4 e 5 nas entradas de comprimento 0, 1 e 2; `rest.length + 6` em
> `_ :: _ :: _ :: rest`.

```lean
def disponibilidadeTresSteps : List Simbolo → ℕ
  | [] => 3
  | [_] => 4
  | [_, _] => 5
  | _ :: _ :: _ :: rest => rest.length + 6
```

**def** `TGLExt.PomboBinarioNaFita.disponibilidadeTres_run_all`

> Para toda entrada `entrada : List Simbolo`, de qualquer comprimento, o programa chega à configuração de parada
> com saída `disponibilidadeTres entrada` em no máximo `disponibilidadeTresSteps entrada` passos.

```lean
def disponibilidadeTres_run_all (entrada : List Simbolo) :
    EvalsToInTime (step disponibilidadeProgram)
      (initialCfg disponibilidadeProgram entrada)
      (some (haltCfg disponibilidadeProgram (disponibilidadeTres entrada)))
      (disponibilidadeTresSteps entrada) := by
  cases entrada with
  | nil => exact ⟨⟨3, by rfl⟩, le_rfl⟩
  | cons p rest =>
      cases rest with
      | nil => exact ⟨⟨4, by rfl⟩, le_rfl⟩
      | cons z rest =>
          cases rest with
          | nil => exact ⟨⟨5, by rfl⟩, le_rfl⟩
          | cons g rest => exact disponibilidadeTres_run_suffix p z g rest
```

**theorem** `TGLExt.PomboBinarioNaFita.disponibilidadeTresSteps_le` (proof elided · prova elidida)

> `disponibilidadeTresSteps entrada ≤ entrada.length + 6`.

```lean
theorem disponibilidadeTresSteps_le (entrada : List Simbolo) :
    disponibilidadeTresSteps entrada ≤ entrada.length + 6 := …
```

**def** `TGLExt.PomboBinarioNaFita.disponibilidadeTres_computaEmTempoPolinomial`

> TM2 com cota de tempo `|entrada| + 6` que escreve `disponibilidadeTres entrada` para toda `entrada : List Simbolo`.

```lean
noncomputable def disponibilidadeTres_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime id id disponibilidadeTres := …
```

**theorem** `TGLExt.PomboBinarioNaFita.casaNumericaLimitada_length_some` (proof elided · prova elidida)

> Toda casa devolvida sem saturação tem exatamente `k` bits.

```lean
theorem casaNumericaLimitada_length_some {k B i : ℕ} {casa : List Bool}
    (hc : casaNumericaLimitada k B i = some casa) : casa.length = k := …
```

