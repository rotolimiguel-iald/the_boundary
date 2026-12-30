<!-- LEITURA · gerado por tools/custodia_g1/leitura_ia.py; não editar · selo v421 -->
# The statements of the kernel · os enunciados do kernel — part 209 of 224 · parte 209 de 224

Every declaration of every module: its docstring and its STATEMENT, with the proof elided (`:= …`). The kernel proves; here you read what it proves. Textual reading of the .lean sources (the audited list is the proof manifest). · Cada declaração com a docstring e o enunciado; a prova elidida.

- previous · anterior: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_208.md · next · seguinte: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_210.md · the guide · o guia: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/LEIA_PRIMEIRO.md

---

    | .p0 => .popInput (.emite false) fun _ => .p1
    | .p1 => .popInput (.emite false) fun _ => .p2
    | .p2 => .popInput (.emite false) fun _ => .p3
    | .p3 => .popInput (.emite false) fun _ => .le
    | .le => .popInput (.emite false) fun s => .emite (ehSimboloVerdadeiro s)
    | .emite b => .pushOutput b .descarta
    | .descarta => .popInput .fim fun _ => .descarta
    | .fim => .halt
```

**def** `TGLExt.LeitorRespostaNaFita.cfg`

> Configuração do programa com entrada, saída e buffer explícitos.

```lean
noncomputable def cfg (rotulo : Rotulo) (entrada : List (TM2ProcuraCodigos.Simbolo CircuitSym))
    (saida : List Bool := []) (buffer : Option (TM2ProcuraCodigos.Simbolo CircuitSym) := none) :
    BuilderCfg programa :=
  { initialCfg programa entrada with
    label := some rotulo
    buffer₁ := buffer
    output := saida }
```

**theorem** `TGLExt.LeitorRespostaNaFita.comporLeitor` (proof elided · prova elidida)

```lean
private theorem comporLeitor {α : Type} (F : Option α → Option α) {n m : ℕ} {x y z : Option α}
    (hxy : F^[n] x = y) (hyz : F^[m] y = z) : F^[m + n] x = z := …
```

**theorem** `TGLExt.LeitorRespostaNaFita.descarta_eval` (proof elided · prova elidida)

> A drenagem consome a cauda e chega ao rótulo final.

```lean
private theorem descarta_eval (resto : List (TM2ProcuraCodigos.Simbolo CircuitSym))
    (saida : List Bool) (buffer : Option (TM2ProcuraCodigos.Simbolo CircuitSym)) :
    (flip Option.bind (step programa))^[resto.length + 1]
      (some (cfg .descarta resto saida buffer)) = some (cfg .fim [] saida) := …
```

**def** `TGLExt.LeitorRespostaNaFita.passosLeitor`

> Sete passos mais a drenagem da cauda; entradas curtas param ao esgotar a entrada.

```lean
def passosLeitor (xs : List (TM2ProcuraCodigos.Simbolo CircuitSym)) : ℕ :=
  match xs with
  | _ :: _ :: _ :: _ :: _ :: rest => rest.length + 8
  | _ => xs.length + 4
```

**def** `TGLExt.LeitorRespostaNaFita.leitorResposta_run`

> Toda entrada para com o bit especificado e o número explícito de passos.

```lean
def leitorResposta_run (xs : List (TM2ProcuraCodigos.Simbolo CircuitSym)) :
    EvalsToInTime (step programa) (initialCfg programa xs)
      (some (haltCfg programa [bitDaFitaResposta xs])) (passosLeitor xs) := …
```

**theorem** `TGLExt.LeitorRespostaNaFita.passosLeitor_le` (proof elided · prova elidida)

> O relógio do leitor é dominado pelo comprimento da entrada mais quatro.

```lean
theorem passosLeitor_le (xs : List (TM2ProcuraCodigos.Simbolo CircuitSym)) :
    passosLeitor xs ≤ xs.length + 5 := …
```

**def** `TGLExt.LeitorRespostaNaFita.leitorResposta_computaEmTempoPolinomial`

> O leitor físico da resposta é uma TM2 de tempo linear.

```lean
noncomputable def leitorResposta_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime id Turing.TM2Comp.boolEncoding bitDaFitaResposta := …
```

**def** `TGLExt.DecisorLacoNaFita.decisorLaco_computaEmTempoPolinomial`

> Laço completo seguido do leitor: uma única TM2 polinomial produz o bit do estado final.

```lean
noncomputable def decisorLaco_computaEmTempoPolinomial {n : ℕ} (M : MaquinaRodada n)
    [Fintype (M.tm.Γ M.tm.k₁)] :
    Turing.TM2ComputableInPolyTime
      (fun q : EstadoLacoValido n => pacoteLaco M q.1.1 q.1.2)
      Turing.TM2Comp.boolEncoding
      (fun q => bitDaFitaResposta (codigoRodada [] (executa q.1.1 q.1.2))) := by
  let total := Classical.choice
    (Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch
      (lacoCompleto_computaEmTempoPolinomial M) leitorResposta_computaEmTempoPolinomial)
  simpa only [Function.comp_def] using total
```

**theorem** `TGLExt.DecisorLacoNaFita.decisorLaco_funcao_dagResposta` (proof elided · prova elidida)

> Na travessia da resposta, a função da máquina composta é exatamente o decisor canônico.

```lean
theorem decisorLaco_funcao_dagResposta {n : ℕ} (M : MaquinaRodada n)
    [Fintype (M.tm.Γ M.tm.k₁)] (f : CNF n) :
    (fun q : EstadoLacoValido n =>
      bitDaFitaResposta (codigoRodada [] (executa q.1.1 q.1.2)))
      (estadoInicialPosfix (dagResposta f)) = decideDAGCanonica f := …
```

**def** `TGLExt.DecisorLacoNaFita.decisorLaco_outputs_dagResposta`

> Execução concreta da máquina composta na resposta: o bit emitido é o decisor canônico.

```lean
def decisorLaco_outputs_dagResposta {n : ℕ} (M : MaquinaRodada n)
    [Fintype (M.tm.Γ M.tm.k₁)] (f : CNF n) :
    let D := decisorLaco_computaEmTempoPolinomial M
    Turing.TM2OutputsInTime D.tm
      (List.map D.inputAlphabet.invFun (pacoteLaco M (posfix (dagResposta f)) ([], [])))
      (some (List.map D.outputAlphabet.invFun
        (Turing.TM2Comp.boolEncoding (decideDAGCanonica f))))
      (D.time.eval (pacoteLaco M (posfix (dagResposta f)) ([], [])).length) := by
  let D := decisorLaco_computaEmTempoPolinomial M
  have h := D.outputsFun (estadoInicialPosfix (dagResposta f))
  simpa only [estadoInicialPosfix, bitDaFitaResposta_dagResposta] using h
```

**theorem** `TGLExt.LacoLinearPosfixNaFita.avanca_vazio` (proof elided · prova elidida)

> Uma volta com programa vazio não altera o estado.

```lean
theorem avanca_vazio {n : ℕ} (s : List ℕ × List (No n)) : avanca ([], s) = ([], s) := …
```

**theorem** `TGLExt.LacoLinearPosfixNaFita.avanca_itera_vazio` (proof elided · prova elidida)

> Qualquer número de avanços preserva o estado de programa vazio.

```lean
theorem avanca_itera_vazio {n : ℕ} (k : ℕ) (s : List ℕ × List (No n)) :
    avanca^[k] ([], s) = ([], s) := …
```

**theorem** `TGLExt.LacoLinearPosfixNaFita.avanca_itera_ge_length` (proof elided · prova elidida)

> Todas as voltas além do comprimento do programa são inertes.

```lean
theorem avanca_itera_ge_length {n : ℕ} (p : List (Instrucao n))
    (s : List ℕ × List (No n)) (k : ℕ) (hk : p.length ≤ k) :
    avanca^[k] (p, s) = ([], executa p s) := …
```

**def** `TGLExt.LacoLinearPosfixNaFita.lacoExcedente_run`

> O laço pode receber combustível excedente sem mudar o resultado.

```lean
noncomputable def lacoExcedente_run {n : ℕ} (M : MaquinaRodada n)
    [Fintype (M.tm.Γ M.tm.k₁)] (k : ℕ) (p : List (Instrucao n))
    (s : List ℕ × List (No n)) (hk : p.length ≤ k + 1) :
    StateTransition.EvalsToInTime
      (Fronteira418.machine M.tm .separador M.inputAlphabet.invFun (readOutRodada M)).step
      (Fronteira418.entryLoop M.tm (combustivel M k)
        (List.map M.inputAlphabet.invFun (codigoRodada p s)))
      (some (Turing.haltList
        (Fronteira418.machine M.tm .separador M.inputAlphabet.invFun (readOutRodada M))
        (List.map M.outputAlphabet.invFun (codigoRodada [] (executa p s)))))
      (relogioLaco M k (p, s)) := by
  have run := laco_run M k (p, s)
  rw [avanca_itera_ge_length p s (k + 1) hk] at run
  exact run
```

**def** `TGLExt.LacoLinearPosfixNaFita.pacoteLacoLinear`

> Pacote alternativo: uma marca por símbolo da fita inicial, escrito pelo writer X.

```lean
def pacoteLacoLinear {n : ℕ} (M : MaquinaRodada n) (p : List (Instrucao n))
    (s : List ℕ × List (No n)) : List (Option (Sum (TM2ProcuraCodigos.Simbolo CircuitSym) (M.tm.Γ M.tm.k₁))) :=
  GoalPNP.PolynomialFuelInput.pack Polynomial.X ((codigoRodada p s).map Sum.inl)
```

**theorem** `TGLExt.LacoLinearPosfixNaFita.pacoteLacoLinear_ticks` (proof elided · prova elidida)

> O pacote linear tem exatamente o comprimento da fita inicial em marcas.

```lean
theorem pacoteLacoLinear_ticks {n : ℕ} (M : MaquinaRodada n) (p : List (Instrucao n))
    (s : List ℕ × List (No n)) :
    Fronteira418.ticks M.tm (pacoteLacoLinear M p s) = (codigoRodada p s).length := …
```

**theorem** `TGLExt.LacoLinearPosfixNaFita.pacoteLacoLinear_data` (proof elided · prova elidida)

> Os dados do pacote linear são a fita original marcada.

```lean
theorem pacoteLacoLinear_data {n : ℕ} (M : MaquinaRodada n) (p : List (Instrucao n))
    (s : List ℕ × List (No n)) :
    (pacoteLacoLinear M p s).filterMap id = (codigoRodada p s).map Sum.inl := …
```

**theorem** `TGLExt.LacoLinearPosfixNaFita.length_le_codigoRodada` (proof elided · prova elidida)

> Cada instrução ocupa ao menos um registro físico na fita inicial.

```lean
theorem length_le_codigoRodada {n : ℕ} (p : List (Instrucao n))
    (s : List ℕ × List (No n)) : p.length ≤ (codigoRodada p s).length := …
```

**def** `TGLExt.LacoLinearPosfixNaFita.lacoLinearPacote_run`

> Preparação do pacote linear seguida do laço com voltas excedentes.

```lean
noncomputable def lacoLinearPacote_run {n : ℕ} (M : MaquinaRodada n)
    [Fintype (M.tm.Γ M.tm.k₁)] (p : List (Instrucao n)) (s : List ℕ × List (No n)) :
    StateTransition.EvalsToInTime
      (Fronteira418.machine M.tm .separador M.inputAlphabet.invFun (readOutRodada M)).step
      (Turing.initList (Fronteira418.machine M.tm .separador M.inputAlphabet.invFun
        (readOutRodada M)) (pacoteLacoLinear M p s))
      (some (Turing.haltList
        (Fronteira418.machine M.tm .separador M.inputAlphabet.invFun (readOutRodada M))
        (List.map M.outputAlphabet.invFun (codigoRodada [] (executa p s)))))
      (relogioLaco M (codigoRodada p s).length (p, s) +
        (2 * (pacoteLacoLinear M p s).length + 2)) := …
```

**def** `TGLExt.LacoLinearPosfixNaFita.lacoLinear_computaEmTempoPolinomial`

> O laço linear inteiro é polinomial no pacote gerado pelo writer X.

```lean
noncomputable def lacoLinear_computaEmTempoPolinomial {n : ℕ} (M : MaquinaRodada n)
    [Fintype (M.tm.Γ M.tm.k₁)] :
    Turing.TM2ComputableInPolyTime
      (fun q : EstadoLacoValido n => pacoteLacoLinear M q.1.1 q.1.2) id
      (fun q => codigoRodada [] (executa q.1.1 q.1.2)) := …
```

**def** `TGLExt.PreparadorLinearPosfixNaFita.entradaMarcada`

> Marca cada símbolo da fita inicial como dado do pacote.

```lean
noncomputable def entradaMarcada {n : ℕ} (M : MaquinaRodada n)
    [Fintype (M.tm.Γ M.tm.k₁)] :
    Turing.TM2ComputableInPolyTime
      (fun q : EstadoLacoValido n => codigoRodada q.1.1 q.1.2) id
      (fun q => (codigoRodada q.1.1 q.1.2).map
        (Sum.inl : TM2ProcuraCodigos.Simbolo CircuitSym →
          Sum (TM2ProcuraCodigos.Simbolo CircuitSym) (M.tm.Γ M.tm.k₁))) := by
  let E := listMap_computableInPolyTime
    (Sum.inl : TM2ProcuraCodigos.Simbolo CircuitSym →
      Sum (TM2ProcuraCodigos.Simbolo CircuitSym) (M.tm.Γ M.tm.k₁))
  exact
    { tm := E.tm
      inputAlphabet := E.inputAlphabet
      outputAlphabet := E.outputAlphabet
      time := E.time
      outputsFun := fun q => by
        simpa only [id_eq] using E.outputsFun (codigoRodada q.1.1 q.1.2) }
```

**def** `TGLExt.PreparadorLinearPosfixNaFita.empacotadorLinear`

> A fita inicial é transformada no pacote linear pelo writer X verificado.

```lean
noncomputable def empacotadorLinear {n : ℕ} (M : MaquinaRodada n)
    [Fintype (M.tm.Γ M.tm.k₁)] :
    Turing.TM2ComputableInPolyTime
      (fun q : EstadoLacoValido n => codigoRodada q.1.1 q.1.2)
      (fun q : EstadoLacoValido n => pacoteLacoLinear M q.1.1 q.1.2) id := …
```

**def** `TGLExt.PreparadorLinearPosfixNaFita.decisorDesdeCodigo_computaEmTempoPolinomial`

> Preparador, laço e leitor: da fita inicial válida diretamente ao bit.

```lean
noncomputable def decisorDesdeCodigo_computaEmTempoPolinomial {n : ℕ} (M : MaquinaRodada n)
    [Fintype (M.tm.Γ M.tm.k₁)] :
    Turing.TM2ComputableInPolyTime
      (fun q : EstadoLacoValido n => codigoRodada q.1.1 q.1.2)
      Turing.TM2Comp.boolEncoding
      (fun q => bitDaFitaResposta (codigoRodada [] (executa q.1.1 q.1.2))) := by
  let preparado := empacotadorLinear M
  let executaLaco := Classical.choice
    (Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch preparado
      (lacoLinear_computaEmTempoPolinomial M))
  let total := Classical.choice
    (Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch executaLaco
      leitorResposta_computaEmTempoPolinomial)
  simpa only [Function.comp_def, id_eq] using total
```

**theorem** `TGLExt.PreparadorLinearPosfixNaFita.decisorDesdeCodigo_dagResposta` (proof elided · prova elidida)

> Na resposta constante, a máquina desde o código inicial calcula o decisor canônico.

```lean
theorem decisorDesdeCodigo_dagResposta {n : ℕ} (M : MaquinaRodada n)
    [Fintype (M.tm.Γ M.tm.k₁)] (f : TGLExt.TraducaoTuring.CNF n) :
    (fun q : EstadoLacoValido n =>
      bitDaFitaResposta (codigoRodada [] (executa q.1.1 q.1.2)))
      (estadoInicialPosfix (dagResposta f)) = decideDAGCanonica f := …
```

**inductive** `TGLExt.DagParaCodigoInicial.Rotulo`

> Controle do acréscimo de dois separadores ao fim da entrada.

```lean
inductive Rotulo where
  | copia | sep1 | sep2 | emite | emiteNo (s : TM2ProcuraCodigos.Simbolo CircuitSym) | fim
  deriving DecidableEq, Fintype
```

**def** `TGLExt.DagParaCodigoInicial.programa`

> Estaciona a entrada, escreve os separadores e restaura a entrada antes deles.

```lean
noncomputable def programa : Program (TM2ProcuraCodigos.Simbolo CircuitSym)
    (TM2ProcuraCodigos.Simbolo CircuitSym) where
  Label := Rotulo
  main := .copia
  op
    | .copia => .moveInputWork₁ .sep1 fun _ => .copia
    | .sep1 => .pushOutput .separador .sep2
    | .sep2 => .pushOutput .separador .emite
    | .emite => .popWork₁ .fim fun s => .emiteNo s
    | .emiteNo s => .pushOutput s .emite
    | .fim => .halt
```

**def** `TGLExt.DagParaCodigoInicial.cfg`

```lean
noncomputable def cfg (rotulo : Rotulo) (entrada : List (TM2ProcuraCodigos.Simbolo CircuitSym))
    (trabalho : List (TM2ProcuraCodigos.Simbolo CircuitSym) := [])
    (saida : List (TM2ProcuraCodigos.Simbolo CircuitSym) := [])
    (buffer : Option (TM2ProcuraCodigos.Simbolo CircuitSym) := none) : BuilderCfg programa :=
  { initialCfg programa entrada with
    label := some rotulo
    buffer₁ := buffer
    work₁ := trabalho
    output := saida }
```

**theorem** `TGLExt.DagParaCodigoInicial.copia_eval` (proof elided · prova elidida)

```lean
private theorem copia_eval (entrada trabalho saida : List (TM2ProcuraCodigos.Simbolo CircuitSym))
    (buffer : Option (TM2ProcuraCodigos.Simbolo CircuitSym)) :
    (flip Option.bind (step programa))^[entrada.length + 1]
      (some (cfg .copia entrada trabalho saida buffer)) =
    some (cfg .sep1 [] (entrada.reverse ++ trabalho) saida) := …
```

**theorem** `TGLExt.DagParaCodigoInicial.emite_eval` (proof elided · prova elidida)

```lean
private theorem emite_eval (trabalho saida : List (TM2ProcuraCodigos.Simbolo CircuitSym))
    (buffer : Option (TM2ProcuraCodigos.Simbolo CircuitSym)) :
    (flip Option.bind (step programa))^[2 * trabalho.length + 1]
      (some (cfg .emite [] trabalho saida buffer)) =
    some (cfg .fim [] [] (trabalho.reverse ++ saida)) := …
```

**theorem** `TGLExt.DagParaCodigoInicial.compor` (proof elided · prova elidida)

```lean
private theorem compor {α : Type} (F : Option α → Option α) {n m : ℕ} {x y z : Option α}
    (hxy : F^[n] x = y) (hyz : F^[m] y = z) : F^[m + n] x = z := …
```

**def** `TGLExt.DagParaCodigoInicial.sufixo_run`

> Execução exata do acréscimo dos dois separadores.

```lean
def sufixo_run (entrada : List (TM2ProcuraCodigos.Simbolo CircuitSym)) :
    EvalsToInTime (step programa) (initialCfg programa entrada)
      (some (haltCfg programa (entrada ++ [.separador, .separador])))
      (3 * entrada.length + 5) := …
```

**def** `TGLExt.DagParaCodigoInicial.sufixo_polyBound`

> Envelope linear do adaptador de DAG.

```lean
noncomputable def sufixo_polyBound :
    PolyBound (fun input : List (TM2ProcuraCodigos.Simbolo CircuitSym) => 3 * input.length + 5) where
  polynomial := 3 * Polynomial.X + 5
  bound input := by simp [Polynomial.eval_add, Polynomial.eval_mul, Polynomial.eval_X]
```

**def** `TGLExt.DagParaCodigoInicial.dagParaCodigo_computaEmTempoPolinomial`

> O DAG codificado vira o estado inicial válido esperado pelo decisor.

```lean
noncomputable def dagParaCodigo_computaEmTempoPolinomial (n : ℕ) :
    Turing.TM2ComputableInPolyTime encodeDagTabela
      (fun q : EstadoLacoValido n => codigoRodada q.1.1 q.1.2) estadoInicialPosfix := by
  let base : Turing.TM2ComputableInPolyTime id id
      (fun input : List (TM2ProcuraCodigos.Simbolo CircuitSym) =>
        input ++ [.separador, .separador]) :=
    ComputableInPolyTime programa _ _ (Outputs.of_builder_run (fun input => ⟨sufixo_run input⟩))
      sufixo_polyBound
  exact
    { tm := base.tm
      inputAlphabet := base.inputAlphabet
      outputAlphabet := base.outputAlphabet
      time := base.time
      outputsFun := fun d => by
        simpa [encodeDagTabela, estadoInicialPosfix, codigoRodada, codigoEstado,
          codigoPilha, TM2ProcuraCodigos.codigoTabela] using base.outputsFun (encodeDagTabela d) }
```

**def** `TGLExt.DagParaCodigoInicial.decisorDAG_computaEmTempoPolinomial`

> Um DAG codificado alimenta diretamente preparador, laço e leitor.

```lean
noncomputable def decisorDAG_computaEmTempoPolinomial {n : ℕ} (M : MaquinaRodada n)
    [Fintype (M.tm.Γ M.tm.k₁)] :
    Turing.TM2ComputableInPolyTime encodeDagTabela Turing.TM2Comp.boolEncoding
      (fun d : Dag n => bitDaFitaResposta (codigoRodada [] (executa (posfix d) ([], [])))) := by
  let total := Classical.choice
    (Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch
      (dagParaCodigo_computaEmTempoPolinomial n) (decisorDesdeCodigo_computaEmTempoPolinomial M))
  simpa only [Function.comp_def, estadoInicialPosfix] using total
```

**theorem** `TGLExt.DagParaCodigoInicial.decisorDAG_dagResposta` (proof elided · prova elidida)

> Na resposta constante, a máquina desde o DAG calcula exatamente o decisor canônico.

```lean
theorem decisorDAG_dagResposta {n : ℕ} (M : MaquinaRodada n)
    [Fintype (M.tm.Γ M.tm.k₁)] (f : TGLExt.TraducaoTuring.CNF n) :
    bitDaFitaResposta (codigoRodada [] (executa (posfix (dagResposta f)) ([], []))) =
      decideDAGCanonica f := …
```

**theorem** `TGLExt.FronteiraDoDagNaFita.decideDAGCanonica_paraCNF` (proof elided · prova elidida)

> O decisor do DAG, aplicado à CNF da fórmula crua, é exatamente decideSAT.

```lean
theorem decideDAGCanonica_paraCNF (f : FormulaCrua) :
    decideDAGCanonica (paraCNF f) = decideSAT f := …
```

**def** `TGLExt.FronteiraDoDagNaFita.FronteiraDoDag`

> A fronteira expressa diretamente pelo decisor canônico do DAG.

```lean
def FronteiraDoDag : Prop :=
  Nonempty (Turing.TM2ComputableInPolyTime codificaSoFormula codificaSaida
    (fun f => decideDAGCanonica (paraCNF f)))
```

**theorem** `TGLExt.FronteiraDoDagNaFita.fronteiraDoDag_e_fronteira` (proof elided · prova elidida)

> Essa forma é exatamente AFronteira, sem hipótese semântica adicional.

```lean
theorem fronteiraDoDag_e_fronteira : FronteiraDoDag ↔ AFronteira := …
```

**theorem** `TGLExt.FronteiraDoDagNaFita.fronteira_se_decisorDag` (proof elided · prova elidida)

> Fechar a cota desse decisor na entrada crua fecha AFronteira.

```lean
theorem fronteira_se_decisorDag
    (h : Nonempty (Turing.TM2ComputableInPolyTime codificaSoFormula codificaSaida
      (fun f => decideDAGCanonica (paraCNF f)))) : AFronteira := …
```

**abbrev** `TGLExt.ContratoUniformeDoDag.DagUniversal`

> DAG com sua aridade empacotada, sem impor uma aridade global à fórmula crua.

```lean
abbrev DagUniversal := Σ n, Dag n
```

**def** `TGLExt.ContratoUniformeDoDag.encodeDagUniversal`

> Codec físico comum ao pacote dependente.

```lean
def encodeDagUniversal (d : DagUniversal) : List (TM2ProcuraCodigos.Simbolo CircuitSym) :=
  encodeDagTabela d.2
```

**def** `TGLExt.ContratoUniformeDoDag.dagRespostaCrua`

> A resposta da fórmula crua, carregando explicitamente nomesDaFita f.

```lean
def dagRespostaCrua (f : FormulaCrua) : DagUniversal :=
  ⟨nomesDaFita f, dagResposta (paraCNF f)⟩
```

**def** `TGLExt.ContratoUniformeDoDag.bitDagUniversal`

> A leitura física da resposta sobre o pacote dependente.

```lean
def bitDagUniversal (d : DagUniversal) : Bool :=
  bitDaFitaResposta (codigoRodada [] (executa (posfix d.2) ([], [])))
```

**def** `TGLExt.ContratoUniformeDoDag.EscritorUniformeDaResposta`

> Premissa de preparação: a fórmula escreve sua resposta em tempo polinomial.

```lean
def EscritorUniformeDaResposta : Prop :=
  Nonempty (Turing.TM2ComputableInPolyTime codificaSoFormula encodeDagUniversal dagRespostaCrua)
```

**def** `TGLExt.ContratoUniformeDoDag.DecisorUniformeDoDag`

> Premissa de uniformização: uma única TM2 lê toda a família de aridades.

```lean
def DecisorUniformeDoDag : Prop :=
  Nonempty (Turing.TM2ComputableInPolyTime encodeDagUniversal
    Turing.TM2Comp.boolEncoding bitDagUniversal)
```

**theorem** `TGLExt.ContratoUniformeDoDag.bitDagUniversal_dagRespostaCrua` (proof elided · prova elidida)

> O leitor universal calcula o decisor canônico em cada resposta crua.

```lean
theorem bitDagUniversal_dagRespostaCrua (f : FormulaCrua) :
    bitDagUniversal (dagRespostaCrua f) = decideDAGCanonica (paraCNF f) := …
```

**theorem** `TGLExt.ContratoUniformeDoDag.fronteira_se_escritor_e_decisor_uniformes` (proof elided · prova elidida)

> Se a preparação e a leitura forem uniformes, sua composição fecha AFronteira.

```lean
theorem fronteira_se_escritor_e_decisor_uniformes
    (W : EscritorUniformeDaResposta) (D : DecisorUniformeDoDag) : AFronteira := …
```

**def** `TGLExt.RespostaZeroNaFita.respostaZero`

> A resposta final pode ser representada sem nenhuma variável, em aridade zero.

```lean
noncomputable def respostaZero (f : FormulaCrua) : Dag 0 :=
  if decideSAT f then .verdadeiro else .falso
```

**theorem** `TGLExt.RespostaZeroNaFita.bitDaFitaResposta_constanteZero` (proof elided · prova elidida)

> O leitor físico de uma constante em aridade zero devolve exatamente o seu bit.

```lean
theorem bitDaFitaResposta_constanteZero (b : Bool) :
    bitDaFitaResposta
      (codigoRodada []
        (executa (posfix (if b then (.verdadeiro : Dag 0) else .falso)) ([], []))) = b := …
```

**def** `TGLExt.RespostaZeroNaFita.EscritorDaRespostaZero`

> Escrever numa TM2, em tempo polinomial, o DAG constante da resposta da fórmula (aridade zero, sem tipos
> dependentes).

```lean
def EscritorDaRespostaZero : Prop :=
  Nonempty (Turing.TM2ComputableInPolyTime codificaSoFormula encodeDagTabela respostaZero)
```

**theorem** `TGLExt.RespostaZeroNaFita.fronteira_se_escritor_respostaZero` (proof elided · prova elidida)

> Um escritor polinomial da resposta constante fecha AFronteira pelo decisor fixo em zero.

```lean
theorem fronteira_se_escritor_respostaZero (W : EscritorDaRespostaZero) : AFronteira := …
```

**def** `TGLExt.RespostaZeroNaFita.dagConstanteZero`

> A constante booleana como DAG sem variáveis.

```lean
def dagConstanteZero (b : Bool) : Dag 0 := if b then .verdadeiro else .falso
```

**def** `TGLExt.RespostaZeroNaFita.fitaConstanteZero`

> Fita de tabela pós-fixada dessa constante.

```lean
def fitaConstanteZero (b : Bool) : List (TM2ProcuraCodigos.Simbolo CircuitSym) :=
  encodeDagTabela (dagConstanteZero b)
```

**inductive** `TGLExt.RespostaZeroNaFita.RotuloSaida`

> Controle da escrita da fita associada ao bit de entrada.

```lean
inductive RotuloSaida where
  | le | marca (b : Bool) | termina (b : Bool) | fim
  deriving DecidableEq, Fintype
```

**def** `TGLExt.RespostaZeroNaFita.programaSaida`

> Lê [b], escreve a marca correspondente e o terminador.

```lean
noncomputable def programaSaida : Program Bool (TM2ProcuraCodigos.Simbolo CircuitSym) where
  Label := RotuloSaida
  main := .le
  op
    | .le => .popInput (.marca false) fun b => .termina b
    | .termina b => .pushOutput .fimRegistro (.marca b)
    | .marca b => .pushOutput (.dado (if b then .constTrueMark else .constFalseMark)) .fim
    | .fim => .halt
```

**def** `TGLExt.RespostaZeroNaFita.saidaConstante_run`

> Execução exata em quatro passos para a entrada booleana codificada.

```lean
def saidaConstante_run (b : Bool) :
    EvalsToInTime (step programaSaida) (initialCfg programaSaida [b])
      (some (haltCfg programaSaida (fitaConstanteZero b))) 4 := by
  cases b <;> exact ⟨⟨_, by
    simp [Function.iterate_succ_apply, step, stepOp, programaSaida, initialCfg, haltCfg,
      flip, Option.bind, fitaConstanteZero, dagConstanteZero, encodeDagTabela,
      PosfixTabelaNaFita.encodePosfixTabela, posfix, encodeInstrucao,
      TM2ProcuraCodigos.codigoTabela, TM2ProcuraCodigos.codigoLinha]⟩, le_rfl⟩
```

**def** `TGLExt.RespostaZeroNaFita.boolParaFitaConstante_computaEmTempoPolinomial`

> A transformação do bit na fita da constante é polinomial.

```lean
noncomputable def boolParaFitaConstante_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime (fun b : Bool => [b]) id fitaConstanteZero := by
  let tempo : Polynomial ℕ := 4
  refine
    { tm := compile programaSaida
      inputAlphabet := Equiv.refl _
      outputAlphabet := Equiv.refl _
      time := tempo
      outputsFun := ?_ }
  intro b
  have h := compile_evalsToInTime programaSaida (saidaConstante_run b)
  simp only [compile, Equiv.refl, List.map_id]
  have hcompiled : Turing.TM2OutputsInTime (compile programaSaida) [b]
      (some (fitaConstanteZero b)) 4 := by
    unfold Turing.TM2OutputsInTime
    simp only [Option.map_some]
    rw [← encodeCfg_initialCfg, ← encodeCfg_haltCfg]
    exact h
  exact ⟨hcompiled.toEvalsTo, hcompiled.steps_le_m.trans (by simp [tempo])⟩
```

**theorem** `TGLExt.RespostaZeroNaFita.escritor_respostaZero_de_fronteira` (proof elided · prova elidida)

> AFronteira fornece o escritor da resposta constante, sem premissa adicional.

```lean
theorem escritor_respostaZero_de_fronteira (h : AFronteira) : EscritorDaRespostaZero := …
```

**theorem** `TGLExt.RespostaZeroNaFita.escritorRespostaZero_e_fronteira` (proof elided · prova elidida)

> O escritor polinomial da resposta constante é exatamente `AFronteira`.

```lean
theorem escritorRespostaZero_e_fronteira : EscritorDaRespostaZero ↔ AFronteira := …
```

**theorem** `TGLExt.CotaRealDaEliminacao.raizes_prefixo_limitadas` (proof elided · prova elidida)

> Em qualquer prefixo, há no máximo uma raiz inicial e uma por Nome da fita.

```lean
theorem raizes_prefixo_limitadas (f : FormulaCrua) (k : ℕ) :
    (iteraSuporteCompactado ((List.finRange (nomesDaFita f)).take k)
      (inicialSuporteCanonico (paraCNF f))).estado.raizes.length ≤ 1 + nomesDaFita f := …
```

**theorem** `TGLExt.CotaRealDaEliminacao.nomesDaFita_le_codigo` (proof elided · prova elidida)

> O número de Nomes da fita é dominado pelo comprimento da fórmula codificada.

```lean
theorem nomesDaFita_le_codigo (f : FormulaCrua) :
    nomesDaFita f ≤ (codificaSoFormula f).length := …
```

**def** `TGLExt.CotaRealDaEliminacao.CotaPolinomialDasTabelasNosPrefixos`

> Condição usada pelo relógio: somente tabelas, somente prefixos do decisor (refutada em
> `ACotaNosPrefixosNaoExiste`).

```lean
def CotaPolinomialDasTabelasNosPrefixos : Prop :=
  ∃ p : Polynomial ℕ, ∀ (f : FormulaCrua) (k : ℕ), k ≤ nomesDaFita f →
    (iteraSuporteCompactado ((List.finRange (nomesDaFita f)).take k)
      (inicialSuporteCanonico (paraCNF f))).estado.tabela.length ≤
      p.eval (codificaSoFormula f).length
```

**def** `TGLExt.CotaRealDaEliminacao.CotaPolinomialDosEstadosNosPrefixos`

> A condição com tabela e raízes, só nos prefixos que o decisor percorre (refutada em
> `ACotaNosPrefixosNaoExiste`).

```lean
def CotaPolinomialDosEstadosNosPrefixos : Prop :=
  ∃ p : Polynomial ℕ, ∀ (f : FormulaCrua) (k : ℕ), k ≤ nomesDaFita f →
    let s := (iteraSuporteCompactado ((List.finRange (nomesDaFita f)).take k)
      (inicialSuporteCanonico (paraCNF f))).estado
    s.tabela.length + s.raizes.length ≤ p.eval (codificaSoFormula f).length
```

**theorem** `TGLExt.CotaRealDaEliminacao.condicao_arbitraria_implica_prefixos` (proof elided · prova elidida)

> A condição sobre listas arbitrárias implica a condição nos prefixos.

```lean
theorem condicao_arbitraria_implica_prefixos
    (h : CotaPolinomialDosEstadosCompactadoCanonico) : CotaPolinomialDosEstadosNosPrefixos := …
```

**theorem** `TGLExt.CotaRealDaEliminacao.tabelas_implicam_estados` (proof elided · prova elidida)

> A cota das tabelas basta: as raízes acrescentam apenas X+1.

```lean
theorem tabelas_implicam_estados
    (h : CotaPolinomialDasTabelasNosPrefixos) : CotaPolinomialDosEstadosNosPrefixos := …
```

**theorem** `TGLExt.CotaRealDaEliminacao.estados_implicam_tabelas` (proof elided · prova elidida)

> A cota combinada implica imediatamente a cota só das tabelas.

```lean
theorem estados_implicam_tabelas
    (h : CotaPolinomialDosEstadosNosPrefixos) : CotaPolinomialDasTabelasNosPrefixos := …
```

**theorem** `TGLExt.CotaRealDaEliminacao.estados_prefixos_sse_tabelas` (proof elided · prova elidida)

> A condição nos prefixos, com raízes, se reduz exatamente ao crescimento das tabelas nos prefixos.

```lean
theorem estados_prefixos_sse_tabelas :
    CotaPolinomialDosEstadosNosPrefixos ↔ CotaPolinomialDasTabelasNosPrefixos := …
```

**theorem** `TGLExt.EnvelopeExponencialEliminacao.restringeAte_tamanho_tabela` (proof elided · prova elidida)

> Processar k nós antigos acrescenta no máximo k registros à base.

```lean
theorem restringeAte_tamanho_tabela {n : ℕ} (t : List (No n)) (v : Fin n) (b : Bool)
    (base : List (No n)) : ∀ k : ℕ,
      (restringeAte t v b base k).tabela.length ≤ base.length + k := …
```

**theorem** `TGLExt.EnvelopeExponencialEliminacao.internoOU_tamanho_tabela` (proof elided · prova elidida)

> O OU canônico acrescenta no máximo um registro, como qualquer interning.

```lean
theorem internoOU_tamanho_tabela {n : ℕ} (a b : ℕ) (t : List (No n)) :
    (internoOU a b t).1.length ≤ t.length + 1 := …
```

**theorem** `TGLExt.EnvelopeExponencialEliminacao.eliminaIDMemoCanonica_tamanho_tabela` (proof elided · prova elidida)

> A eliminação canônica inteira acrescenta no máximo 2|t|+1 registros.

```lean
theorem eliminaIDMemoCanonica_tamanho_tabela {n : ℕ} (t : List (No n)) (hv : ValidaID t)
    (v : Fin n) (i : ℕ) :
    (eliminaIDMemoCanonica t hv v i).1.length ≤ 3 * t.length + 1 := …
```

**theorem** `TGLExt.EnvelopeExponencialEliminacao.passoVariavelCanonico_cota_superior` (proof elided · prova elidida)

> Antes da compactação, o passo canônico é dominado por tabela e raízes de entrada.

```lean
theorem passoVariavelCanonico_cota_superior {n : ℕ} (s : EstadoPendente n)
    (hv : ValidaID s.tabela) (v : Fin n) :
    (passoVariavelCanonico s hv v).tabela.length ≤
      3 * (s.tabela.length + s.raizes.length + 1) + 1 := …
```

**theorem** `TGLExt.EnvelopeExponencialEliminacao.passoVariavelCanonicoCompactado_cota_superior` (proof elided · prova elidida)

> A compactação preserva a cota superior do passo canônico.

```lean
theorem passoVariavelCanonicoCompactado_cota_superior {n : ℕ} (s : EstadoPendente n)
    (hv : ValidaID s.tabela) (v : Fin n) :
    (passoVariavelCanonicoCompactado s hv v).tabela.length ≤
      3 * (s.tabela.length + s.raizes.length + 1) + 1 := …
```

**theorem** `TGLExt.EnvelopeExponencialEliminacao.envelope_itera` (proof elided · prova elidida)

> Envelope da iteração: N domina conjuntamente as raízes atuais e os nomes restantes.

```lean
theorem envelope_itera {n : ℕ} (N : ℕ) (vs : List (Fin n)) (s : EstadoValido n)
    (hN : s.estado.raizes.length + vs.length ≤ N) :
    (iteraSuporteCompactado vs s).estado.tabela.length + (3 * N + 7) ≤
      3 ^ vs.length * (s.estado.tabela.length + 3 * N + 7) := …
```

**theorem** `TGLExt.EnvelopeExponencialEliminacao.envelope_prefixo` (proof elided · prova elidida)

> Envelope exponencial explícito de cada prefixo usado pelo decisor.

```lean
theorem envelope_prefixo (f : FormulaCrua) (k : ℕ) (hk : k ≤ nomesDaFita f) :
    (iteraSuporteCompactado ((List.finRange (nomesDaFita f)).take k)
      (inicialSuporteCanonico (paraCNF f))).estado.tabela.length ≤
    3 ^ k *
      ((inicialSuporteCanonico (paraCNF f)).estado.tabela.length + 3 * (nomesDaFita f + 1) + 7) := …
```

**def** `TGLExt.IgualdadeOrdemBoa.parIgualdade`

> Um par de cláusulas que impõe x ↔ y.

```lean
def parIgualdade {n : ℕ} (x y : Fin n) : CNF n :=
  [[(⟨x, false⟩ : Literal n), ⟨y, true⟩],
   [(⟨x, true⟩ : Literal n), ⟨y, false⟩]]
```

**theorem** `TGLExt.IgualdadeOrdemBoa.elimina_par_igualdade` (proof elided · prova elidida)

> Na ordem local boa, eliminar x e depois y reduz o par inteiro a verdadeiro.

```lean
theorem elimina_par_igualdade {n : ℕ} (x y : Fin n) (hxy : x ≠ y) :
    eliminaCanon y (eliminaCanon x (dagFormula (parIgualdade x y))) = .verdadeiro := …
```

**theorem** `TGLExt.CompactacaoRaizVerdadeira.coletaDasRaizes_verdadeiro` (proof elided · prova elidida)

> A coleta de uma única raiz verdadeira não cresce.

```lean
theorem coletaDasRaizes_verdadeiro {n : ℕ} (origem : List (No n)) (hv : ValidaID origem)
    (r : ℕ) (hr : origem[r]? = some .verdadeiro) (hb : ∀ i ∈ [r], i < origem.length) :
    coletaDasRaizes origem hv [r] hb = [r] := …
```

**theorem** `TGLExt.CompactacaoRaizVerdadeira.ordenaVivos_singleton_length` (proof elided · prova elidida)

> Ordenar a única raiz válida produz exatamente uma entrada.

```lean
theorem ordenaVivos_singleton_length {n : ℕ} (origem : List (No n)) (r : ℕ)
    (hr : r < origem.length) : (ordenaVivos [r] origem).length = 1 := …
```

**theorem** `TGLExt.CompactacaoRaizVerdadeira.compactaPendenteOrdenado_tabela_verdadeiro` (proof elided · prova elidida)

> Uma única raiz apontando para verdadeiro compacta para uma tabela de tamanho um.

```lean
theorem compactaPendenteOrdenado_tabela_verdadeiro {n : ℕ} (s : EstadoPendente n)
    (hv : ValidaID s.tabela) (r : ℕ) (hrs : s.raizes = [r])
    (hroot : s.tabela[r]? = some .verdadeiro) :
    (compactaPendenteOrdenado s hv).tabela.length = 1 := …
```

**theorem** `TGLExt.IgualdadeOrdemBoa.raiz_unica_passo_se_nada_fora` (proof elided · prova elidida)

> Se nenhum fator fica fora da variável, o passo compactado preserva a unicidade da raiz.

```lean
theorem raiz_unica_passo_se_nada_fora {n : ℕ} (s : EstadoPendente n)
    (hv : ValidaID s.tabela) (v : Fin n) (r : ℕ) (hrs : s.raizes = [r])
    (hfora : foraComSuporte (suporteTabela s.tabela v) s.raizes = []) :
    ∃ r' : ℕ, (passoVariavelCanonicoCompactado s hv v).raizes = [r'] := …
```

**theorem** `TGLExt.IgualdadeOrdemBoa.fora_singleton_vazio_se_usa` (proof elided · prova elidida)

> Uma raiz válida que usa a variável não deixa nenhum fator fora dela.

```lean
theorem fora_singleton_vazio_se_usa {n : ℕ} (t : List (No n)) (hv : ValidaID t)
    (v : Fin n) (r : ℕ) (hr : r < t.length) (hu : usaVariavel t v r = true) :
    foraComSuporte (suporteTabela t v) [r] = [] := …
```

**theorem** `TGLExt.IgualdadeOrdemBoa.usaVariavel_inicial_par` (proof elided · prova elidida)

> Na raiz do par x↔y, a variável x ocorre de fato: há leituras diferentes ao atualizá-la.

```lean
theorem usaVariavel_inicial_par {n : ℕ} (x y : Fin n) (hxy : x ≠ y) :
    let r := …
```

**theorem** `TGLExt.IgualdadeOrdemBoa.raiz_unica_depois_de_x` (proof elided · prova elidida)

> Depois de eliminar x do par, o estado compactado tem uma única raiz.

```lean
theorem raiz_unica_depois_de_x {n : ℕ} (x y : Fin n) (hxy : x ≠ y) :
    let s0 := …
```

**theorem** `TGLExt.IgualdadeOrdemBoa.avalia_elimina_x_par` (proof elided · prova elidida)

> Depois de eliminar x, o resíduo já é semanticamente verdadeiro: escolher x=y basta.

```lean
theorem avalia_elimina_x_par {n : ℕ} (x y : Fin n) (z : Fin n → Bool) :
    avalia z (eliminaCanon x (dagFormula (parIgualdade x y))) = true := …
```

**theorem** `TGLExt.IgualdadeOrdemBoa.forma_do_residuo_depois_de_x` (proof elided · prova elidida)

> Depois de eliminar x, resta estruturalmente a disjunção das faces ¬y e y.

```lean
theorem forma_do_residuo_depois_de_x {n : ℕ} (x y : Fin n) (hxy : x ≠ y) :
    eliminaCanon x (dagFormula (parIgualdade x y)) =
      ouCanon (.letra ⟨y, false⟩) (.letra ⟨y, true⟩) := …
```

**theorem** `TGLExt.IgualdadeOrdemBoa.residuo_depois_de_x_e_ou` (proof elided · prova elidida)

> Como as duas folhas diferem, o resíduo é estruturalmente um OU com y nas duas faces.

```lean
theorem residuo_depois_de_x_e_ou {n : ℕ} (x y : Fin n) (hxy : x ≠ y) :
    eliminaCanon x (dagFormula (parIgualdade x y)) =
      .ou (.letra ⟨y, false⟩) (.letra ⟨y, true⟩) := …
```

**inductive** `TGLExt.AlcanceUsaVariavel.Alc`

> Alcance pelos filhos de nós E e OU na tabela por IDs.

```lean
inductive Alc {n : ℕ} (t : List (No n)) : ℕ → ℕ → Prop
  | refl (i : ℕ) : Alc t i i
  | e_esq {i a b j : ℕ} : t[i]? = some (No.e a b) → Alc t a j → Alc t i j
  | e_dir {i a b j : ℕ} : t[i]? = some (No.e a b) → Alc t b j → Alc t i j
  | ou_esq {i a b j : ℕ} : t[i]? = some (No.ou a b) → Alc t a j → Alc t i j
  | ou_dir {i a b j : ℕ} : t[i]? = some (No.ou a b) → Alc t b j → Alc t i j
```

**theorem** `TGLExt.AlcanceUsaVariavel.contemVarID_true_de_alc_folha` (proof elided · prova elidida)

> Se uma folha com v é alcançável, o suporte recursivo responde true com combustível suficiente.

```lean
theorem contemVarID_true_de_alc_folha {n : ℕ} (t : List (No n)) (hv : ValidaID t)
    {v : Fin n} {i j : ℕ} (hAlc : Alc t i j) {l : Literal n}
    (hj : t[j]? = some (.letra l)) (hl : l.var = v) :
    ∀ fuel : ℕ, i < fuel → contemVarID t v fuel i = true := …
```

**theorem** `TGLExt.AlcanceUsaVariavel.usaVariavel_true_de_alc_folha` (proof elided · prova elidida)

> A versão canônica: alcance de uma folha com v força usaVariavel=true.

```lean
theorem usaVariavel_true_de_alc_folha {n : ℕ} (t : List (No n)) (hv : ValidaID t)
    (v : Fin n) {i j : ℕ} (hi : i < t.length) (hAlc : Alc t i j)
    {l : Literal n} (hj : t[j]? = some (.letra l)) (hl : l.var = v) :
    usaVariavel t v i = true := …
```

**def** `TGLExt.RestricaoInternaCanonica.internoRestritoCanonico`

> Restringe um nó e já canonicaliza as operações internas, não apenas a raiz da eliminação.

```lean
def internoRestritoCanonico (v : Fin n) (b : Bool) (mapa : List ℕ)
    (no : No n) (t : List (No n)) : List (No n) × ℕ :=
  match no with
  | .e a c => internoE (mapa[a]?.getD 0) (mapa[c]?.getD 0) t
  | .ou a c => internoOU (mapa[a]?.getD 0) (mapa[c]?.getD 0) t
  | _ => internoNo (noRestritoCom v b mapa no) t
```

**def** `TGLExt.RestricaoInternaCanonica.passoRestricaoCanonico`

> Um passo da restrição com canonicalização de cada nó processado.

```lean
def passoRestricaoCanonico (t : List (No n)) (v : Fin n) (b : Bool) (k : ℕ)
    (s : EstadoRestricao n) : EstadoRestricao n :=
  let r := internoRestritoCanonico v b s.mapa (t[k]?.getD .falso) s.tabela
  { tabela := r.1, mapa := s.mapa ++ [r.2] }
```

**def** `TGLExt.RestricaoInternaCanonica.restringeAteCanonico`

> Processa o prefixo antigo usando a canonicalização interna.

```lean
def restringeAteCanonico (t : List (No n)) (v : Fin n) (b : Bool)
    (base : List (No n)) : ℕ → EstadoRestricao n
  | 0 => ⟨base, []⟩
  | k + 1 => passoRestricaoCanonico t v b k (restringeAteCanonico t v b base k)
```

**theorem** `TGLExt.RestricaoInternaCanonica.restringeAteCanonico_mapa_length` (proof elided · prova elidida)

> O mapa canônico continua tendo uma posição por nó antigo.

```lean
theorem restringeAteCanonico_mapa_length (t : List (No n)) (v : Fin n) (b : Bool)
    (base : List (No n)) :
    ∀ k : ℕ, (restringeAteCanonico t v b base k).mapa.length = k := …
```

**theorem** `TGLExt.RestricaoInternaCanonica.internoRestritoCanonico_propriedades` (proof elided · prova elidida)

> O nó restringido canônico produz validade, extensão e uma raiz válida.

```lean
theorem internoRestritoCanonico_propriedades (t : List (No n)) (hv : ValidaID t)
    (v : Fin n) (b : Bool) (base : List (No n)) (k : ℕ) (s : EstadoRestricao n)
    (hml : s.mapa.length = k) (hs : BomEstadoRestricao base s) :
    let r := …
```

**theorem** `TGLExt.RestricaoInternaCanonica.passoRestricaoCanonico_bom` (proof elided · prova elidida)

> A canonicalização interna preserva validade, extensão e os destinos já calculados.

```lean
theorem passoRestricaoCanonico_bom (t : List (No n)) (hv : ValidaID t) (v : Fin n) (b : Bool)
    (base : List (No n)) (k : ℕ) (s : EstadoRestricao n)
    (hml : s.mapa.length = k) (hs : BomEstadoRestricao base s) :
    BomEstadoRestricao base (passoRestricaoCanonico t v b k s) := …
```

**theorem** `TGLExt.RestricaoInternaCanonica.restringeAteCanonico_bom` (proof elided · prova elidida)

> Toda a restrição internamente canônica preserva a boa estrutura.

```lean
theorem restringeAteCanonico_bom (t : List (No n)) (hv : ValidaID t) (v : Fin n) (b : Bool)
    (base : List (No n)) (hb : ValidaID base) :
    ∀ k : ℕ, BomEstadoRestricao base (restringeAteCanonico t v b base k) := …
```

**theorem** `TGLExt.RestricaoInternaCanonica.avaliaID_restringeAteCanonico` (proof elided · prova elidida)

> Correção semântica da restrição canônica, com combustível maior que toda a tabela final.

```lean
theorem avaliaID_restringeAteCanonico (t : List (No n)) (hv : ValidaID t) (v : Fin n) (b : Bool)
    (base : List (No n)) (hb : ValidaID base) :
    ∀ (k : ℕ), k ≤ t.length → ∀ (i : ℕ) (x : Fin n → Bool) (f : ℕ),
      i < k → i < f → (restringeAteCanonico t v b base k).tabela.length < f →
      avaliaID (restringeAteCanonico t v b base k).tabela x f
        ((restringeAteCanonico t v b base k).mapa[i]?.getD 0) =
        avaliaID t (Function.update x v b) f i := …
```

**def** `TGLExt.RestricaoInternaCanonica.restringeIDMemoCanonico`

> Restrição canônica de um ID depois de processar toda a tabela antiga.

```lean
def restringeIDMemoCanonico (t : List (No n)) (_hv : ValidaID t) (v : Fin n) (b : Bool)
    (base : List (No n)) (i : ℕ) : List (No n) × ℕ :=
  let r := restringeAteCanonico t v b base t.length
  (r.tabela, r.mapa[i]?.getD 0)
```

**theorem** `TGLExt.RestricaoInternaCanonica.restringeIDMemoCanonico_propriedades` (proof elided · prova elidida)

> A restrição canônica memoizada produz tabela válida, extensão da base e raiz válida.

```lean
theorem restringeIDMemoCanonico_propriedades (t : List (No n)) (hv : ValidaID t)
    (v : Fin n) (b : Bool) (base : List (No n)) (hb : ValidaID base) (i : ℕ) (hi : i < t.length) :
    let r := …
```

**theorem** `TGLExt.RestricaoInternaCanonica.avaliaID_restringeIDMemoCanonico` (proof elided · prova elidida)

> A restrição canônica memoizada lê a tabela antiga após atualizar a letra.

```lean
theorem avaliaID_restringeIDMemoCanonico (t : List (No n)) (hv : ValidaID t)
    (v : Fin n) (b : Bool) (base : List (No n)) (hb : ValidaID base) (i : ℕ) (hi : i < t.length)
    (x : Fin n → Bool) (f : ℕ) (hif : i < f)
    (hfl : (restringeIDMemoCanonico t hv v b base i).1.length < f) :
    avaliaID (restringeIDMemoCanonico t hv v b base i).1 x f
      (restringeIDMemoCanonico t hv v b base i).2 =
      avaliaID t (Function.update x v b) f i := …
```

**def** `TGLExt.RestricaoInternaCanonica.eliminaIDMemoCanonicaInterna`

> Eliminação existencial com canonicalização em cada nó das duas restrições.

```lean
def eliminaIDMemoCanonicaInterna (t : List (No n)) (hv : ValidaID t) (v : Fin n) (i : ℕ) :
    List (No n) × ℕ :=
  let a := restringeIDMemoCanonico t hv v false t i
  let b := restringeIDMemoCanonico t hv v true a.1 i
  internoOU a.2 b.2 b.1
```

**theorem** `TGLExt.RestricaoInternaCanonica.eliminaIDMemoCanonicaInterna_propriedades` (proof elided · prova elidida)

> A eliminação internamente canônica preserva validade e todos os IDs antigos.

```lean
theorem eliminaIDMemoCanonicaInterna_propriedades (t : List (No n)) (hv : ValidaID t)
    (v : Fin n) (i : ℕ) (hi : i < t.length) :
    let r := …
```

**theorem** `TGLExt.RestricaoInternaCanonica.avaliaID_eliminaIDMemoCanonicaInterna` (proof elided · prova elidida)

> A eliminação internamente canônica lê a disjunção exata das duas faces.

```lean
theorem avaliaID_eliminaIDMemoCanonicaInterna (t : List (No n)) (hv : ValidaID t)
    (v : Fin n) (i : ℕ) (hi : i < t.length) (x : Fin n → Bool) (f : ℕ)
    (hif : i < f)
    (haf : (restringeIDMemoCanonico t hv v false t i).1.length < f)
    (hbf : (restringeIDMemoCanonico t hv v true
      (restringeIDMemoCanonico t hv v false t i).1 i).1.length < f)
    (hrf : (eliminaIDMemoCanonicaInterna t hv v i).2 < f) :
    avaliaID (eliminaIDMemoCanonicaInterna t hv v i).1 x f
      (eliminaIDMemoCanonicaInterna t hv v i).2 =
      ouOpcao (avaliaID t (Function.update x v false) f i)
        (avaliaID t (Function.update x v true) f i) := …
```

**theorem** `TGLExt.RestricaoInternaCanonica.avaliaID_eliminaIDMemoCanonicaInterna_existe` (proof elided · prova elidida)

> A leitura verdadeira da eliminação interna é exatamente o existencial booleano.

```lean
theorem avaliaID_eliminaIDMemoCanonicaInterna_existe (t : List (No n)) (hv : ValidaID t)
    (v : Fin n) (i : ℕ) (hi : i < t.length) (x : Fin n → Bool) (f : ℕ)
    (hif : i < f)
    (haf : (restringeIDMemoCanonico t hv v false t i).1.length < f)
    (hbf : (restringeIDMemoCanonico t hv v true
      (restringeIDMemoCanonico t hv v false t i).1 i).1.length < f)
    (hrf : (eliminaIDMemoCanonicaInterna t hv v i).2 < f) :
    avaliaID (eliminaIDMemoCanonicaInterna t hv v i).1 x f
      (eliminaIDMemoCanonicaInterna t hv v i).2 = some true ↔
      ∃ b, avaliaID t (Function.update x v b) f i = some true := …
```

**theorem** `TGLExt.RestricaoInternaCanonica.avaliaID_eliminaIDMemoCanonicaInterna_canonico` (proof elided · prova elidida)

> Forma canônica da eliminação interna, usando somente a tabela final como relógio.

```lean
theorem avaliaID_eliminaIDMemoCanonicaInterna_canonico (t : List (No n)) (hv : ValidaID t)
    (v : Fin n) (i : ℕ) (hi : i < t.length) (x : Fin n → Bool) :
    avaliaID (eliminaIDMemoCanonicaInterna t hv v i).1 x
      ((eliminaIDMemoCanonicaInterna t hv v i).1.length + 1)
      (eliminaIDMemoCanonicaInterna t hv v i).2 = some true ↔
      ∃ b, avaliaID t (Function.update x v b)
        ((eliminaIDMemoCanonicaInterna t hv v i).1.length + 1) i = some true := …
```

**def** `TGLExt.RestricaoInternaCanonica.passoVariavelCanonicoInterno`

> Passo de suporte usando a eliminação internamente canônica.

```lean
def passoVariavelCanonicoInterno (s : EstadoPendente n) (hv : ValidaID s.tabela) (v : Fin n) :
    EstadoPendente n := …
```

**theorem** `TGLExt.RestricaoInternaCanonica.passoVariavelCanonicoInterno_validaID` (proof elided · prova elidida)

> O passo com restrição interna canônica preserva a validade global.

```lean
theorem passoVariavelCanonicoInterno_validaID (s : EstadoPendente n) (hv : ValidaID s.tabela)
    (v : Fin n) : ValidaID (passoVariavelCanonicoInterno s hv v).tabela := …
```

**theorem** `TGLExt.RestricaoInternaCanonica.leituraPendente_passoVariavelCanonicoInterno` (proof elided · prova elidida)

> O passo interno realiza exatamente a eliminação existencial da variável.

```lean
theorem leituraPendente_passoVariavelCanonicoInterno (s : EstadoPendente n)
    (hv : ValidaID s.tabela) (v : Fin n) (x : Fin n → Bool) :
    leituraPendente (passoVariavelCanonicoInterno s hv v) x = true ↔
      ∃ b, leituraPendente s (Function.update x v b) = true := …
```

**def** `TGLExt.RestricaoInternaCanonica.passoVariavelCanonicoInternoCompactado`

> Passo interno seguido da compactação ordenada dos nós vivos.

```lean
def passoVariavelCanonicoInternoCompactado (s : EstadoPendente n) (hv : ValidaID s.tabela)
    (v : Fin n) : EstadoPendente n :=
  compactaPendenteOrdenado (passoVariavelCanonicoInterno s hv v)
    (passoVariavelCanonicoInterno_validaID s hv v)
```

**theorem** `TGLExt.RestricaoInternaCanonica.passoVariavelCanonicoInternoCompactado_validaID` (proof elided · prova elidida)

> O passo interno compactado preserva a validade global.

```lean
theorem passoVariavelCanonicoInternoCompactado_validaID (s : EstadoPendente n)
    (hv : ValidaID s.tabela) (v : Fin n) :
    ValidaID (passoVariavelCanonicoInternoCompactado s hv v).tabela := …
```

**theorem** `TGLExt.RestricaoInternaCanonica.leituraPendente_passoVariavelCanonicoInternoCompactado` (proof elided · prova elidida)

> A compactação depois do passo interno preserva a leitura existencial.

```lean
theorem leituraPendente_passoVariavelCanonicoInternoCompactado (s : EstadoPendente n)
    (hv : ValidaID s.tabela) (v : Fin n) (x : Fin n → Bool) :
    leituraPendente (passoVariavelCanonicoInternoCompactado s hv v) x = true ↔
      ∃ b, leituraPendente s (Function.update x v b) = true := …
```

**def** `TGLExt.RestricaoInternaCanonica.passoValidoCompactadoInterno`

> Passo interno compactado no estado que transporta validade.

```lean
def passoValidoCompactadoInterno (s : EstadoValido n) (v : Fin n) : EstadoValido n where
  estado := passoVariavelCanonicoInternoCompactado s.estado s.valida v
  valida := passoVariavelCanonicoInternoCompactado_validaID s.estado s.valida v
```

**theorem** `TGLExt.RestricaoInternaCanonica.passoValidoCompactadoInterno_estado` (proof elided · prova elidida)

```lean
@[simp] theorem passoValidoCompactadoInterno_estado (s : EstadoValido n) (v : Fin n) :
    (passoValidoCompactadoInterno s v).estado =
      passoVariavelCanonicoInternoCompactado s.estado s.valida v := …
```

**def** `TGLExt.RestricaoInternaCanonica.compactaValido`

> Compacta um estado válido sem alterar sua interface de prova.

```lean
def compactaValido {n : ℕ} (s : EstadoValido n) : EstadoValido n where
  estado := compactaPendenteOrdenado s.estado s.valida
  valida := compactaPendenteOrdenado_validaID s.estado s.valida
```

**theorem** `TGLExt.RestricaoInternaCanonica.compactaValido_estado` (proof elided · prova elidida)

```lean
@[simp] theorem compactaValido_estado {n : ℕ} (s : EstadoValido n) :
    (compactaValido s).estado = compactaPendenteOrdenado s.estado s.valida := …
```

**theorem** `TGLExt.RestricaoInternaCanonica.leituraPendente_compactaValido` (proof elided · prova elidida)

> A compactação de um estado válido preserva sua leitura conjunta.

```lean
theorem leituraPendente_compactaValido {n : ℕ} (s : EstadoValido n) (x : Fin n → Bool) :
    leituraPendente (compactaValido s).estado x = leituraPendente s.estado x := …
```

**def** `TGLExt.RestricaoInternaCanonica.inicialDagCanonico`

> Estado inicial canônico de um DAG arbitrário.

```lean
def inicialDagCanonico (d : Dag n) : EstadoValido n :=
  let r := internoDAGCanonica d []
  { estado :=
      { tabela := r.1
        raizes := [r.2]
        hb := by
          intro i hi
          have hie : i = r.2 := by simpa using hi
          subst i
          exact (internoDAGCanonica_propriedades d [] (by intro i no h; simp at h)).2.2 }
    valida := (internoDAGCanonica_propriedades d [] (by intro i no h; simp at h)).1 }
```

**theorem** `TGLExt.RestricaoInternaCanonica.leitura_inicialDagCanonico` (proof elided · prova elidida)

> A inicialização de um DAG lê exatamente esse DAG.

```lean
theorem leitura_inicialDagCanonico (d : Dag n) (x : Fin n → Bool) :
    leituraPendente (inicialDagCanonico d).estado x = true ↔ avalia x d = true := …
```

**theorem** `TGLExt.RestricaoInternaCanonica.inicialSuporteCanonico_e_inicialDag` (proof elided · prova elidida)

> A inicialização de CNF é a inicialização do seu DAG.

```lean
theorem inicialSuporteCanonico_e_inicialDag (f : CNF n) :
    inicialSuporteCanonico f = inicialDagCanonico (dagFormula f) := …
```

**def** `TGLExt.RestricaoInternaCanonica.inicialDagCanonicoCompactado`

> Inicialização limpa de um DAG arbitrário.

```lean
def inicialDagCanonicoCompactado (d : Dag n) : EstadoValido n :=
  compactaValido (inicialDagCanonico d)
```

**theorem** `TGLExt.RestricaoInternaCanonica.leitura_inicialDagCanonicoCompactado` (proof elided · prova elidida)

> A inicialização limpa de um DAG preserva sua leitura.

```lean
theorem leitura_inicialDagCanonicoCompactado (d : Dag n) (x : Fin n → Bool) :
    leituraPendente (inicialDagCanonicoCompactado d).estado x = true ↔ avalia x d = true := …
```

**def** `TGLExt.RestricaoInternaCanonica.inicialSuporteCanonicoCompactado`

> Inicialização canônica já na forma limpa, sem nós inalcançáveis.

```lean
def inicialSuporteCanonicoCompactado (f : CNF n) : EstadoValido n :=
  compactaValido (inicialSuporteCanonico f)
```

**theorem** `TGLExt.RestricaoInternaCanonica.leitura_inicialSuporteCanonicoCompactado` (proof elided · prova elidida)

> A inicialização canônica compactada lê exatamente a fórmula.

```lean
theorem leitura_inicialSuporteCanonicoCompactado (f : CNF n) (x : Fin n → Bool) :
    leituraPendente (inicialSuporteCanonicoCompactado f).estado x = true ↔
      avalia x (dagFormula f) = true := …
```

**theorem** `TGLExt.RestricaoInternaCanonica.inicialSuporteCanonicoCompactado_e_dag` (proof elided · prova elidida)

> As duas inicializações limpas coincidem na fórmula vista como DAG.

```lean
theorem inicialSuporteCanonicoCompactado_e_dag (f : CNF n) :
    inicialSuporteCanonicoCompactado f = inicialDagCanonicoCompactado (dagFormula f) := …
```

**def** `TGLExt.RestricaoInternaCanonica.iteraSuporteCompactadoInterno`

> Iteração com restrição interna canônica e compactação após cada variável.

```lean
def iteraSuporteCompactadoInterno : List (Fin n) → EstadoValido n → EstadoValido n
  | [], s => s
  | v :: vs, s => iteraSuporteCompactadoInterno vs (passoValidoCompactadoInterno s v)
```

**theorem** `TGLExt.RestricaoInternaCanonica.leitura_iteraSuporteCompactadoInterno` (proof elided · prova elidida)

> A iteração interna abre exatamente as variáveis da lista.

```lean
theorem leitura_iteraSuporteCompactadoInterno (vs : List (Fin n)) (s : EstadoValido n)
    (x : Fin n → Bool) :
    leituraPendente (iteraSuporteCompactadoInterno vs s).estado x = true ↔
      ∃ y, concordaFora vs x y ∧ leituraPendente s.estado y = true := …
```

**theorem** `TGLExt.RestricaoInternaCanonica.leitura_iteraSuporteCompactadoInterno_todas` (proof elided · prova elidida)

> Depois de todas as variáveis, a leitura interna não depende da palavra inicial.

```lean
theorem leitura_iteraSuporteCompactadoInterno_todas (s : EstadoValido n) (x : Fin n → Bool) :
    leituraPendente (iteraSuporteCompactadoInterno (List.finRange n) s).estado x = true ↔
      ∃ y, leituraPendente s.estado y = true := …
```

**def** `TGLExt.RestricaoInternaCanonica.decideSuporteCompactadoCanonicoInterno`

> Decisor SAT inteiramente canônico, inclusive dentro de cada restrição.

```lean
def decideSuporteCompactadoCanonicoInterno (f : CNF n) : Bool :=
  leituraPendente (iteraSuporteCompactadoInterno (List.finRange n)
    (inicialSuporteCanonico f)).estado (fun _ => false)
```

**theorem** `TGLExt.RestricaoInternaCanonica.decideSuporteCompactadoCanonicoInterno_e_sat` (proof elided · prova elidida)

> O decisor internamente canônico é exatamente SAT.

```lean
theorem decideSuporteCompactadoCanonicoInterno_e_sat (f : CNF n) :
    decideSuporteCompactadoCanonicoInterno f = true ↔ SAT f := …
```

**theorem** `TGLExt.RestricaoInternaCanonica.decideSuporteCompactadoCanonicoInterno_paraCNF` (proof elided · prova elidida)

> Na entrada crua, o decisor internamente canônico é `decideSAT`.

```lean
theorem decideSuporteCompactadoCanonicoInterno_paraCNF (f : FormulaCrua) :
    decideSuporteCompactadoCanonicoInterno (paraCNF f) = decideSAT f := …
```

**def** `TGLExt.RestricaoInternaCanonica.FronteiraDoCompactadoCanonicoInterno`

> A fronteira escrita para a variante com canonicalização interna.

```lean
def FronteiraDoCompactadoCanonicoInterno : Prop :=
  Nonempty (Turing.TM2ComputableInPolyTime codificaSoFormula codificaSaida
    (fun f => decideSuporteCompactadoCanonicoInterno (paraCNF f)))
```

**theorem** `TGLExt.RestricaoInternaCanonica.fronteiraDoCompactadoCanonicoInterno_e_fronteira` (proof elided · prova elidida)

> Existir uma TM2 polinomial para a variante interna é exatamente `AFronteira`.

```lean
theorem fronteiraDoCompactadoCanonicoInterno_e_fronteira :
    FronteiraDoCompactadoCanonicoInterno ↔ AFronteira := …
```

**def** `TGLExt.FormaIsomorfa.mapaNo`

> Renomeia os filhos de um nó, preservando sua operação e suas folhas.

```lean
def mapaNo (ρ : ℕ → ℕ) : No n → No n
  | .falso => .falso
  | .verdadeiro => .verdadeiro
  | .letra l => .letra l
  | .e a b => .e (ρ a) (ρ b)
  | .ou a b => .ou (ρ a) (ρ b)
```

**structure** `TGLExt.FormaIsomorfa.IsomorfismoIDs`

> Isomorfismo explícito entre tabelas por IDs e suas raízes.

```lean
structure IsomorfismoIDs (A B : EstadoPendente n) where
  para : ℕ → ℕ
  volta : ℕ → ℕ
  nos_para : ∀ i no, A.tabela[i]? = some no →
    B.tabela[para i]? = some (mapaNo para no)
  nos_volta : ∀ i no, B.tabela[i]? = some no →
    A.tabela[volta i]? = some (mapaNo volta no)
  para_volta : ∀ i, i < A.tabela.length → volta (para i) = i
  volta_para : ∀ i, i < B.tabela.length → para (volta i) = i
  raizes : B.raizes = A.raizes.map para
```

**theorem** `TGLExt.FormaIsomorfa.indice_valido_de_getElem` (proof elided · prova elidida)

> Um lookup com resultado força o ID a estar dentro da tabela.

```lean
theorem indice_valido_de_getElem {t : List (No n)} {i : ℕ} {no : No n}
    (h : t[i]? = some no) : i < t.length := …
```

**theorem** `TGLExt.FormaIsomorfa.tamanho_de_isomorfismo` (proof elided · prova elidida)

> IDs isomorfos têm exatamente o mesmo número de nomes.

```lean
theorem tamanho_de_isomorfismo {A B : EstadoPendente n} (e : IsomorfismoIDs A B) :
    A.tabela.length = B.tabela.length := …
```

**theorem** `TGLExt.FormaIsomorfa.mapaNo_comp` (proof elided · prova elidida)

> Renomeações compostas agem nos nós pela composição.

```lean
theorem mapaNo_comp (ρ σ : ℕ → ℕ) (no : No n) :
    mapaNo σ (mapaNo ρ no) = mapaNo (fun i => σ (ρ i)) no := …
```

**def** `TGLExt.FormaIsomorfa.IsomorfismoIDs.refl`

> O isomorfismo de identidade.

```lean
def IsomorfismoIDs.refl (A : EstadoPendente n) : IsomorfismoIDs A A where
  para := id
  volta := id
  nos_para := by
    intro i no h
    cases no <;> simpa [mapaNo] using h
  nos_volta := by
    intro i no h
    cases no <;> simpa [mapaNo] using h
  para_volta := by intro i hi; rfl
  volta_para := by intro i hi; rfl
  raizes := by simp
```

**theorem** `TGLExt.FormaIsomorfa.mapa_volta_para` (proof elided · prova elidida)

> Reverter as raízes usa a inversa somente nos IDs válidos.

```lean
theorem mapa_volta_para {A B : EstadoPendente n} (e : IsomorfismoIDs A B)
    (l : List ℕ) (hl : ∀ i ∈ l, i < A.tabela.length) :
    (l.map e.para).map e.volta = l := …
```

**def** `TGLExt.FormaIsomorfa.IsomorfismoIDs.symm`

> O inverso de um isomorfismo de IDs.

```lean
def IsomorfismoIDs.symm {A B : EstadoPendente n} (e : IsomorfismoIDs A B) :
    IsomorfismoIDs B A where
  para := e.volta
  volta := e.para
  nos_para := e.nos_volta
  nos_volta := e.nos_para
  para_volta := e.volta_para
  volta_para := e.para_volta
  raizes := by
    rw [e.raizes]
    exact (mapa_volta_para e A.raizes A.hb).symm
```

**def** `TGLExt.FormaIsomorfa.IsomorfismoIDs.comp`

> Composição de isomorfismos de IDs.

```lean
def IsomorfismoIDs.comp {A B C : EstadoPendente n} (e : IsomorfismoIDs A B)
    (f : IsomorfismoIDs B C) : IsomorfismoIDs A C where …
```

**theorem** `TGLExt.FormaIsomorfa.avaliaID_isomorfismo` (proof elided · prova elidida)

> Um isomorfismo preserva a avaliação de todo ID válido.

```lean
theorem avaliaID_isomorfismo {A B : EstadoPendente n} (e : IsomorfismoIDs A B)
    (hvA : ValidaID A.tabela) (x : Fin n → Bool) :
    ∀ (f i : ℕ), i < A.tabela.length → i < f →
      avaliaID B.tabela x f (e.para i) = avaliaID A.tabela x f i := …
```

**theorem** `TGLExt.FormaIsomorfa.avaliaPendente_isomorfismo` (proof elided · prova elidida)

> Um isomorfismo preserva a avaliação conjunta das raízes com o mesmo combustível.

```lean
theorem avaliaPendente_isomorfismo {A B : EstadoPendente n} (e : IsomorfismoIDs A B)
    (hvA : ValidaID A.tabela) (x : Fin n → Bool) (f : ℕ)
    (hf : ∀ i ∈ A.raizes, i < f) :
    avaliaPendente f B x = avaliaPendente f A x := …
```

**theorem** `TGLExt.FormaIsomorfa.leituraPendente_isomorfismo` (proof elided · prova elidida)

> Estados isomorfos têm exatamente a mesma leitura padrão.

```lean
theorem leituraPendente_isomorfismo {A B : EstadoPendente n} (e : IsomorfismoIDs A B)
    (hvA : ValidaID A.tabela) (x : Fin n → Bool) :
    leituraPendente B x = leituraPendente A x := …
```

**theorem** `TGLExt.FormaIsomorfaExtensao.para_valido` (proof elided · prova elidida)

> O mapa de ida de um isomorfismo leva IDs válidos em IDs válidos.

```lean
theorem para_valido {A B : EstadoPendente n} (e : IsomorfismoIDs A B)
    {i : ℕ} (hi : i < A.tabela.length) : e.para i < B.tabela.length := …
```

**theorem** `TGLExt.FormaIsomorfaExtensao.volta_valido` (proof elided · prova elidida)

> O mapa de volta também preserva validade.

```lean
theorem volta_valido {A B : EstadoPendente n} (e : IsomorfismoIDs A B)
    {i : ℕ} (hi : i < B.tabela.length) : e.volta i < A.tabela.length := …
```

**theorem** `TGLExt.FormaIsomorfaExtensao.filhosID_mono` (proof elided · prova elidida)

> A condição sobre filhos é monotônica no limite do pai.

```lean
theorem filhosID_mono {no : No n} {a b : ℕ} (h : filhosID no a) (hab : a ≤ b) :
    filhosID no b := …
```

**theorem** `TGLExt.FormaIsomorfaExtensao.mapaNo_update` (proof elided · prova elidida)

> Atualizar a renomeação no novo ID não altera nenhum nó antigo.

```lean
theorem mapaNo_update (ρ : ℕ → ℕ) (a b : ℕ) (no : No n) (hno : filhosID no a) :
    mapaNo (Function.update ρ a b) no = mapaNo ρ no := …
```

**theorem** `TGLExt.FormaIsomorfaExtensao.mapaNo_update_volta` (proof elided · prova elidida)

> A volta atualizada desfaz a ida também nos filhos de um nó acrescentado.

```lean
theorem mapaNo_update_volta {A B : EstadoPendente n} (e : IsomorfismoIDs A B)
    (no : No n) (hno : filhosID no A.tabela.length) :
    mapaNo (Function.update e.volta B.tabela.length A.tabela.length) (mapaNo e.para no) = no := …
```

**theorem** `TGLExt.FormaIsomorfaExtensao.mapa_update_validos` (proof elided · prova elidida)

> Uma lista de IDs antigos não vê a atualização reservada ao novo ID.

```lean
theorem mapa_update_validos (ρ : ℕ → ℕ) (a b : ℕ) (l : List ℕ)
    (hl : ∀ i ∈ l, i < a) : l.map (Function.update ρ a b) = l.map ρ := …
```

**def** `TGLExt.FormaIsomorfaExtensao.acrescentaEstado`

> Acrescenta um nó sem alterar as raízes de um estado pendente.

```lean
def acrescentaEstado (A : EstadoPendente n) (no : No n) : EstadoPendente n where
  tabela := A.tabela ++ [no]
  raizes := A.raizes
  hb := by
    intro i hi
    have h := A.hb i hi
    simp only [List.length_append, List.length_singleton]
    omega
```

**def** `TGLExt.FormaIsomorfaExtensao.acrescentaIsomorfismo`

> Estende um isomorfismo acrescentando o mesmo nó, módulo a renomeação, dos dois lados.

```lean
def acrescentaIsomorfismo {A B : EstadoPendente n} (e : IsomorfismoIDs A B)
    (hvA : ValidaID A.tabela) (hvB : ValidaID B.tabela)
    (no : No n) (hno : filhosID no A.tabela.length) :
    IsomorfismoIDs (acrescentaEstado A no)
      (acrescentaEstado B (mapaNo e.para no)) where …
```

**theorem** `TGLExt.FormaIsomorfaExtensao.nao_mem_de_procuraNone` (proof elided · prova elidida)

> Se a procura falha, o nó não pertence à lista.

```lean
theorem nao_mem_de_procuraNone (no : No n) (t : List (No n))
    (h : procuraNo no t = none) : no ∉ t := …
```

**theorem** `TGLExt.FormaIsomorfaExtensao.procuraNo_unico` (proof elided · prova elidida)

> Numa lista sem duplicatas, a procura retorna exatamente a posição do nó encontrado.

```lean
theorem procuraNo_unico (t : List (No n)) (ht : t.Nodup) {i : ℕ} {no : No n}
    (hi : t[i]? = some no) : procuraNo no t = some i := …
```

**theorem** `TGLExt.FormaIsomorfaExtensao.nodup_snoc` (proof elided · prova elidida)

> Acrescentar um item ausente preserva Nodup.

```lean
theorem nodup_snoc (t : List (No n)) (ht : t.Nodup) {no : No n} (hn : no ∉ t) :
    (t ++ [no]).Nodup := …
```

**theorem** `TGLExt.FormaIsomorfaExtensao.internoNo_nodup` (proof elided · prova elidida)

> O interning preserva Nodup.

```lean
theorem internoNo_nodup (no : No n) (t : List (No n)) (ht : t.Nodup) :
    (internoNo no t).1.Nodup := …
```

**theorem** `TGLExt.FormaIsomorfaExtensao.mapaNo_volta_para` (proof elided · prova elidida)

> A volta de um isomorfismo desfaz a ida em qualquer nó com filhos válidos.

```lean
theorem mapaNo_volta_para {A B : EstadoPendente n} (e : IsomorfismoIDs A B)
    (no : No n) (hno : filhosID no A.tabela.length) :
    mapaNo e.volta (mapaNo e.para no) = no := …
```

**def** `TGLExt.FormaIsomorfaExtensao.estadoInternoNo`

> Estado obtido por um interning, mantendo as raízes do estado de partida.

```lean
def estadoInternoNo (A : EstadoPendente n) (no : No n) : EstadoPendente n :=
  let r := internoNo no A.tabela
  { tabela := r.1
    raizes := A.raizes
    hb := by
      intro i hi
      have h := A.hb i hi
      exact lt_of_lt_of_le h (extensao_length (internoNo_extensao no A.tabela)) }
```

**def** `TGLExt.FormaIsomorfaExtensao.internoNoIsomorfismo`

> O interning de um nó respeita isomorfismo, inclusive na escolha da raiz devolvida.

```lean
def internoNoIsomorfismo {A B : EstadoPendente n} (e : IsomorfismoIDs A B)
    (hvA : ValidaID A.tabela) (hvB : ValidaID B.tabela)
    (_ndA : A.tabela.Nodup) (ndB : B.tabela.Nodup)
    (no : No n) (hno : filhosID no A.tabela.length) :
    IsomorfismoIDs (estadoInternoNo A no)
      (estadoInternoNo B (mapaNo e.para no)) := …
```

**theorem** `TGLExt.FormaIsomorfaExtensao.falso_no_para` (proof elided · prova elidida)

> A presença de falso é invariante pelo mapa de ida de um isomorfismo.

```lean
theorem falso_no_para {A B : EstadoPendente n} (e : IsomorfismoIDs A B)
    {i : ℕ} (hi : i < A.tabela.length) :
    B.tabela[e.para i]? = some No.falso ↔ A.tabela[i]? = some No.falso := …
```

**theorem** `TGLExt.FormaIsomorfaExtensao.verdadeiro_no_para` (proof elided · prova elidida)

> A presença de verdadeiro é invariante pelo mapa de ida.

```lean
theorem verdadeiro_no_para {A B : EstadoPendente n} (e : IsomorfismoIDs A B)
    {i : ℕ} (hi : i < A.tabela.length) :
    B.tabela[e.para i]? = some No.verdadeiro ↔ A.tabela[i]? = some No.verdadeiro := …
```

**theorem** `TGLExt.FormaIsomorfaExtensao.internoE_extensao` (proof elided · prova elidida)

> internoE sempre estende a tabela, mesmo quando devolve um filho.

```lean
theorem internoE_extensao (t : List (No n)) (a b : ℕ) : Extensao t (internoE a b t).1 := …
```

**theorem** `TGLExt.FormaIsomorfaExtensao.internoOU_extensao` (proof elided · prova elidida)

> internoOU sempre estende a tabela, mesmo quando devolve um filho.

```lean
theorem internoOU_extensao (t : List (No n)) (a b : ℕ) : Extensao t (internoOU a b t).1 := …
```

**def** `TGLExt.FormaIsomorfaExtensao.estadoInternoE`

> Estado produzido por internoE, mantendo as raízes.

```lean
def estadoInternoE (A : EstadoPendente n) (a b : ℕ) : EstadoPendente n :=
  let r := internoE a b A.tabela
  { tabela := r.1
    raizes := A.raizes
    hb := by
      intro i hi
      have h := A.hb i hi
      exact lt_of_lt_of_le h (extensao_length (internoE_extensao A.tabela a b)) }
```

**def** `TGLExt.FormaIsomorfaExtensao.estadoInternoOU`

> Estado produzido por internoOU, mantendo as raízes.

```lean
def estadoInternoOU (A : EstadoPendente n) (a b : ℕ) : EstadoPendente n :=
  let r := internoOU a b A.tabela
  { tabela := r.1
    raizes := A.raizes
    hb := by
      intro i hi
      have h := A.hb i hi
      exact lt_of_lt_of_le h (extensao_length (internoOU_extensao A.tabela a b)) }
```

**def** `TGLExt.FormaIsomorfaExtensao.internoEIsomorfismo`

> internoE respeita isomorfismo em todas as suas regras de simplificação.

```lean
def internoEIsomorfismo {A B : EstadoPendente n} (e : IsomorfismoIDs A B)
    (hvA : ValidaID A.tabela) (hvB : ValidaID B.tabela)
    (ndA : A.tabela.Nodup) (ndB : B.tabela.Nodup)
    {a b : ℕ} (ha : a < A.tabela.length) (hb : b < A.tabela.length) :
    IsomorfismoIDs (estadoInternoE A a b)
      (estadoInternoE B (e.para a) (e.para b)) := …
```

**def** `TGLExt.FormaIsomorfaExtensao.internoOUIsomorfismo`

> internoOU respeita isomorfismo em todas as suas regras de simplificação.

```lean
def internoOUIsomorfismo {A B : EstadoPendente n} (e : IsomorfismoIDs A B)
    (hvA : ValidaID A.tabela) (hvB : ValidaID B.tabela)
    (ndA : A.tabela.Nodup) (ndB : B.tabela.Nodup)
    {a b : ℕ} (ha : a < A.tabela.length) (hb : b < A.tabela.length) :
    IsomorfismoIDs (estadoInternoOU A a b)
      (estadoInternoOU B (e.para a) (e.para b)) := …
```

**def** `TGLExt.CotaInicialLimpa.pesoCNF`

> Número total de literais de uma CNF.

```lean
def pesoCNF (f : CNF n) : ℕ := (f.map List.length).sum
```

**theorem** `TGLExt.CotaInicialLimpa.tamanho_dagClausula` (proof elided · prova elidida)

> A cláusula como DAG tem 2 por literal mais o nó vazio.

```lean
theorem tamanho_dagClausula (c : Clausula n) :
    tamanho (dagClausula c) = 2 * c.length + 1 := …
```

**theorem** `TGLExt.CotaInicialLimpa.tamanho_dagFormula` (proof elided · prova elidida)

> O DAG da fórmula é linear no número de cláusulas e de literais.

```lean
theorem tamanho_dagFormula (f : CNF n) :
    tamanho (dagFormula f) = 2 * pesoCNF f + 2 * f.length + 1 := …
```

**def** `TGLExt.CotaInicialLimpa.igualdadesEm`

> A família de 2k cláusulas que impõe X i ↔ Y i.

```lean
def igualdadesEm {k n : ℕ} (X Y : Fin k → Fin n) : CNF n :=
  (List.finRange k).flatMap fun i => parIgualdade (X i) (Y i)
```

**theorem** `TGLExt.CotaInicialLimpa.igualdadesEm_length` (proof elided · prova elidida)

> A fórmula das igualdades tem 2k cláusulas.

```lean
theorem igualdadesEm_length {k n : ℕ} (X Y : Fin k → Fin n) :
    (igualdadesEm X Y).length = 2 * k := …
```

**theorem** `TGLExt.CotaInicialLimpa.igualdadesEm_peso` (proof elided · prova elidida)

> A fórmula das igualdades tem 4k literais.

```lean
theorem igualdadesEm_peso {k n : ℕ} (X Y : Fin k → Fin n) :
    pesoCNF (igualdadesEm X Y) = 4 * k := …
```

**theorem** `TGLExt.CotaInicialLimpa.tabela_inicial_igualdades` (proof elided · prova elidida)

> A inicialização limpa das igualdades tem no máximo 12k+1 nós, para posições arbitrárias.

```lean
theorem tabela_inicial_igualdades {k n : ℕ} (X Y : Fin k → Fin n) :
    (inicialSuporteCanonicoCompactado (igualdadesEm X Y)).estado.tabela.length ≤ 12 * k + 1 := …
```

**theorem** `TGLExt.RecorrenciaParDAG.eCanon_falso_l` (proof elided · prova elidida)

```lean
theorem eCanon_falso_l (b : Dag n) : eCanon .falso b = .falso := …
```

**theorem** `TGLExt.RecorrenciaParDAG.eCanon_falso_r` (proof elided · prova elidida)

```lean
theorem eCanon_falso_r (a : Dag n) : eCanon a .falso = .falso := …
```

**theorem** `TGLExt.RecorrenciaParDAG.eCanon_verd_l` (proof elided · prova elidida)

```lean
theorem eCanon_verd_l (b : Dag n) : eCanon .verdadeiro b = b := …
```

**theorem** `TGLExt.RecorrenciaParDAG.eCanon_verd_r` (proof elided · prova elidida)

```lean
theorem eCanon_verd_r (a : Dag n) : eCanon a .verdadeiro = a := …
```

**theorem** `TGLExt.RecorrenciaParDAG.eCanon_self` (proof elided · prova elidida)

```lean
theorem eCanon_self (a : Dag n) : eCanon a a = a := …
```

**theorem** `TGLExt.RecorrenciaParDAG.ouCanon_verd_l` (proof elided · prova elidida)

```lean
theorem ouCanon_verd_l (b : Dag n) : ouCanon .verdadeiro b = .verdadeiro := …
```

**theorem** `TGLExt.RecorrenciaParDAG.ouCanon_verd_r` (proof elided · prova elidida)

```lean
theorem ouCanon_verd_r (a : Dag n) : ouCanon a .verdadeiro = .verdadeiro := …
```

**theorem** `TGLExt.RecorrenciaParDAG.ouCanon_falso_l` (proof elided · prova elidida)

```lean
theorem ouCanon_falso_l (b : Dag n) : ouCanon .falso b = b := …
```

**theorem** `TGLExt.RecorrenciaParDAG.ouCanon_falso_r` (proof elided · prova elidida)

```lean
theorem ouCanon_falso_r (a : Dag n) : ouCanon a .falso = a := …
```

**theorem** `TGLExt.RecorrenciaParDAG.ouCanon_self` (proof elided · prova elidida)

```lean
theorem ouCanon_self (a : Dag n) : ouCanon a a = a := …
```

**theorem** `TGLExt.RecorrenciaParDAG.eCanon_ne` (proof elided · prova elidida)

```lean
theorem eCanon_ne (a b : Dag n) (ha0 : a ≠ .falso) (ha1 : a ≠ .verdadeiro)
    (hb0 : b ≠ .falso) (hb1 : b ≠ .verdadeiro) (hab : a ≠ b) : eCanon a b = .e a b := …
```

**theorem** `TGLExt.RecorrenciaParDAG.ouCanon_ne` (proof elided · prova elidida)

```lean
theorem ouCanon_ne (a b : Dag n) (ha0 : a ≠ .falso) (ha1 : a ≠ .verdadeiro)
    (hb0 : b ≠ .falso) (hb1 : b ≠ .verdadeiro) (hab : a ≠ b) : ouCanon a b = .ou a b := …
```

**theorem** `TGLExt.RecorrenciaParDAG.canon_restringe_eCanon` (proof elided · prova elidida)

> Canonização depois de restringir comuta com eCanon.

```lean
theorem canon_restringe_eCanon (i : Fin n) (b : Bool) (A B : Dag n) :
    canon (restringe i b (eCanon A B)) =
      eCanon (canon (restringe i b A)) (canon (restringe i b B)) := …
```

**theorem** `TGLExt.RecorrenciaParDAG.canon_restringe_ouCanon` (proof elided · prova elidida)

> Canonização depois de restringir comuta com ouCanon.

```lean
theorem canon_restringe_ouCanon (i : Fin n) (b : Bool) (A B : Dag n) :
    canon (restringe i b (ouCanon A B)) =
      ouCanon (canon (restringe i b A)) (canon (restringe i b B)) := …
```

**theorem** `TGLExt.RecorrenciaParDAG.canon_restringe_canon` (proof elided · prova elidida)

> Restringir depois de canonicalizar não muda o resultado canonicalizado.

```lean
theorem canon_restringe_canon (i : Fin n) (b : Bool) (d : Dag n) :
    canon (restringe i b (canon d)) = canon (restringe i b d) := …
```

**def** `TGLExt.RecorrenciaParDAG.SemVarDag`

> Ausência sintática de uma variável num DAG.

```lean
def SemVarDag (v : Fin n) : Dag n → Prop
  | .falso => True
  | .verdadeiro => True
  | .letra l => l.var ≠ v
  | .e a b => SemVarDag v a ∧ SemVarDag v b
  | .ou a b => SemVarDag v a ∧ SemVarDag v b
```

**theorem** `TGLExt.RecorrenciaParDAG.restringe_de_semVarDag` (proof elided · prova elidida)

> Restringir uma variável ausente não altera o DAG.

```lean
theorem restringe_de_semVarDag (v : Fin n) (b : Bool) (d : Dag n) :
    SemVarDag v d → restringe v b d = d := …
```

**def** `TGLExt.RecorrenciaParDAG.SemVarCNF`

> Ausência de uma variável numa CNF.

```lean
def SemVarCNF (v : Fin n) (f : CNF n) : Prop :=
  ∀ c ∈ f, ∀ l ∈ c, l.var ≠ v
```

**theorem** `TGLExt.RecorrenciaParDAG.semVarDag_dagClausula` (proof elided · prova elidida)

> A ausência na cláusula passa ao seu DAG.

```lean
theorem semVarDag_dagClausula (v : Fin n) (c : Clausula n) :
    (∀ l ∈ c, l.var ≠ v) → SemVarDag v (dagClausula c) := …
```

**theorem** `TGLExt.RecorrenciaParDAG.semVarDag_dagFormula` (proof elided · prova elidida)

> A ausência na fórmula passa ao seu DAG.

```lean
theorem semVarDag_dagFormula (v : Fin n) (f : CNF n) :
    SemVarCNF v f → SemVarDag v (dagFormula f) := …
```

**theorem** `TGLExt.RecorrenciaParDAG.restringe_de_semVarCNF` (proof elided · prova elidida)

> Restringir uma variável ausente da CNF não altera o DAG da fórmula.

```lean
theorem restringe_de_semVarCNF (v : Fin n) (b : Bool) (f : CNF n) (h : SemVarCNF v f) :
    restringe v b (dagFormula f) = dagFormula f := …
```

**theorem** `TGLExt.RecorrenciaParDAG.elimina_x_par_com_resto` (proof elided · prova elidida)

> Após eliminar x, o par inicial deixa as duas faces de y acompanhadas do restante canônico.

```lean
theorem elimina_x_par_com_resto (x y : Fin n) (R : CNF n) (hxy : x ≠ y)
    (hx : SemVarCNF x R) :
    eliminaCanon x (dagFormula (parIgualdade x y ++ R)) =
      ouCanon (eCanon (.letra ⟨y, false⟩) (canon (dagFormula R)))
        (eCanon (.letra ⟨y, true⟩) (canon (dagFormula R))) := …
```

**theorem** `TGLExt.RecorrenciaParDAG.elimina_xy_par_com_resto` (proof elided · prova elidida)

> Eliminar x e depois y remove o par e devolve exatamente o restante canônico.

```lean
theorem elimina_xy_par_com_resto (x y : Fin n) (R : CNF n) (hxy : x ≠ y)
    (hx : SemVarCNF x R) (hy : SemVarCNF y R) :
    eliminaCanon y (eliminaCanon x (dagFormula (parIgualdade x y ++ R))) =
      canon (dagFormula R) := …
```

**theorem** `TGLExt.NodupCanonica.internoE_nodup` (proof elided · prova elidida)

> internoE preserva Nodup.

```lean
theorem internoE_nodup (t : List (No n)) (a b : ℕ) (ht : t.Nodup) :
    (internoE a b t).1.Nodup := …
```

**theorem** `TGLExt.NodupCanonica.internoOU_nodup` (proof elided · prova elidida)

> internoOU preserva Nodup.

```lean
theorem internoOU_nodup (t : List (No n)) (a b : ℕ) (ht : t.Nodup) :
    (internoOU a b t).1.Nodup := …
```

**theorem** `TGLExt.NodupCanonica.internoDAGCanonica_nodup` (proof elided · prova elidida)

> O interning canônico de um DAG preserva Nodup.

```lean
theorem internoDAGCanonica_nodup (d : Dag n) :
    ∀ (t : List (No n)), t.Nodup → (internoDAGCanonica d t).1.Nodup := …
```

**theorem** `TGLExt.NodupCanonica.juntaIDsCanonica_nodup` (proof elided · prova elidida)

> A junção canônica de IDs preserva Nodup.

```lean
theorem juntaIDsCanonica_nodup (t : List (No n)) (ht : t.Nodup) :
    ∀ is : List ℕ, (juntaIDsCanonica t is).1.Nodup := …
```

**theorem** `TGLExt.NodupCanonica.internoRestritoCanonico_nodup` (proof elided · prova elidida)

> Cada nó da restrição interna preserva Nodup.

```lean
theorem internoRestritoCanonico_nodup (v : Fin n) (b : Bool) (mapa : List ℕ)
    (no : No n) (t : List (No n)) (ht : t.Nodup) :
    (internoRestritoCanonico v b mapa no t).1.Nodup := …
```

**theorem** `TGLExt.NodupCanonica.restringeAteCanonico_nodup` (proof elided · prova elidida)

> Toda a restrição interna por prefixos preserva Nodup.

```lean
theorem restringeAteCanonico_nodup (t : List (No n)) (v : Fin n) (b : Bool)
    (base : List (No n)) (hb : base.Nodup) :
    ∀ k : ℕ, (restringeAteCanonico t v b base k).tabela.Nodup := …
```

**theorem** `TGLExt.NodupCanonica.restringeIDMemoCanonico_nodup` (proof elided · prova elidida)

> A restrição canônica completa de um ID preserva Nodup.

```lean
theorem restringeIDMemoCanonico_nodup (t : List (No n)) (hv : ValidaID t)
    (v : Fin n) (b : Bool) (base : List (No n)) (i : ℕ)
    (hb : base.Nodup) : (restringeIDMemoCanonico t hv v b base i).1.Nodup := …
```

**theorem** `TGLExt.NodupCanonica.eliminaIDMemoCanonicaInterna_nodup` (proof elided · prova elidida)

> A eliminação internamente canônica preserva Nodup.

```lean
theorem eliminaIDMemoCanonicaInterna_nodup (t : List (No n)) (hv : ValidaID t)
    (v : Fin n) (i : ℕ) (ht : t.Nodup) :
    (eliminaIDMemoCanonicaInterna t hv v i).1.Nodup := …
```

**theorem** `TGLExt.NodupCanonica.inicialDagCanonico_nodup` (proof elided · prova elidida)

> A inicialização canônica de um DAG não tem nós duplicados.

```lean
theorem inicialDagCanonico_nodup (d : Dag n) :
    (inicialDagCanonico d).estado.tabela.Nodup := …
```

**theorem** `TGLExt.NodupCanonica.passoVariavelCanonicoInterno_nodup` (proof elided · prova elidida)

> O passo interno, antes da compactação, preserva Nodup.

```lean
theorem passoVariavelCanonicoInterno_nodup (s : EstadoPendente n) (hv : ValidaID s.tabela)
    (v : Fin n) (hs : s.tabela.Nodup) :
    (passoVariavelCanonicoInterno s hv v).tabela.Nodup := …
```

