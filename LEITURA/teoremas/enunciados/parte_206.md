<!-- LEITURA · gerado por tools/custodia_g1/leitura_ia.py; não editar · selo v421 -->
# The statements of the kernel · os enunciados do kernel — part 206 of 224 · parte 206 de 224

Every declaration of every module: its docstring and its STATEMENT, with the proof elided (`:= …`). The kernel proves; here you read what it proves. Textual reading of the .lean sources (the audited list is the proof manifest). · Cada declaração com a docstring e o enunciado; a prova elidida.

- previous · anterior: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_205.md · next · seguinte: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_207.md · the guide · o guia: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/LEIA_PRIMEIRO.md

---

      reserva xs ys saida indice) := …
```

**theorem** `TGLExt.TM2ProcuraCodigos.limpaCandidato_eval` (proof elided · prova elidida)

```lean
private theorem limpaCandidato_eval {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (xs ys : List (Simbolo Γ)) (memoria : Memoria Γ)
    (entrada consulta reserva : List (Simbolo Γ)) (saida : List Bool) (indice : List (Simbolo Γ)) :
    (flip Option.bind (maquina Γ).step)^[ys.length + 1]
      (some (cfg .limpaCandidato memoria entrada consulta reserva xs ys saida indice)) =
    some (cfg .restauraConsulta { memoria with direita := none } entrada consulta
      reserva xs [] saida indice) := …
```

**theorem** `TGLExt.TM2ProcuraCodigos.incrementa_eval` (proof elided · prova elidida)

> O incremento acrescenta uma única marca unária e devolve a máquina à próxima linha.

```lean
private theorem incrementa_eval {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (memoria : Memoria Γ) (entrada consulta reserva cursor candidato : List (Simbolo Γ))
    (saida : List Bool) (indice : List (Simbolo Γ)) :
    (flip Option.bind (maquina Γ).step)
      (some (cfg .incrementa memoria entrada consulta reserva cursor candidato saida indice)) =
    some (cfg .novaLinha memoria entrada consulta reserva cursor candidato saida
      (.fimRegistro :: indice)) := …
```

**theorem** `TGLExt.TM2ProcuraCodigos.umaIteracao` (proof elided · prova elidida)

```lean
private theorem umaIteracao {α : Type} (F : Option α → Option α) {x y : Option α}
    (h : F x = y) : F^[1] x = y := …
```

**theorem** `TGLExt.TM2ProcuraCodigos.compor` (proof elided · prova elidida)

```lean
private theorem compor {α : Type} (F : Option α → Option α) {n m : ℕ} {x y z : Option α}
    (hxy : F^[n] x = y) (hyz : F^[m] y = z) : F^[m + n] x = z := …
```

**theorem** `TGLExt.TM2ProcuraCodigos.codigoLinha_injective` (proof elided · prova elidida)

> O payload preserva a igualdade dos registros originais.

```lean
theorem codigoLinha_injective {Γ : Type} : Function.Injective (@codigoLinha Γ) := …
```

**theorem** `TGLExt.TM2ProcuraCodigos.novaLinha_nao_vazia` (proof elided · prova elidida)

```lean
private theorem novaLinha_nao_vazia {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (entrada consulta reserva cursor candidato : List (Simbolo Γ)) (memoria : Memoria Γ)
    (saida : List Bool) (indice : List (Simbolo Γ)) (h : entrada ≠ []) :
    (flip Option.bind (maquina Γ).step)
      (some (cfg .novaLinha memoria entrada consulta reserva cursor candidato saida indice)) =
    some (cfg .copiaCursor { memoria with esquerda := entrada.head? } entrada consulta
      reserva cursor candidato saida indice) := …
```

**theorem** `TGLExt.TM2ProcuraCodigos.tentativa_diferente_eval` (proof elided · prova elidida)

> Uma linha diferente é consumida e a máquina volta à próxima linha com o índice acrescido.

```lean
private theorem tentativa_diferente_eval {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (q linha : List Γ) (hdif : q ≠ linha) (resto : List (Simbolo Γ)) (memoria : Memoria Γ)
    (saida : List Bool) (indice : List (Simbolo Γ)) :
    ∃ n,
      (flip Option.bind (maquina Γ).step)^[n]
        (some (cfg .novaLinha memoria (codigoLinha linha ++ .fimRegistro :: resto)
          (codigoLinha q) [] [] [] saida indice)) =
      some (cfg .novaLinha ⟨none, none⟩ resto (codigoLinha q) [] [] [] saida
        (.fimRegistro :: indice)) ∧
      n ≤ 3 * q.length + 4 * linha.length + 9 := …
```

**theorem** `TGLExt.TM2ProcuraCodigos.limpaEntradaEncontrado_eval` (proof elided · prova elidida)

```lean
private theorem limpaEntradaEncontrado_eval {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (entrada reserva : List (Simbolo Γ)) (memoria : Memoria Γ)
    (saida : List Bool) (indice : List (Simbolo Γ)) :
    (flip Option.bind (maquina Γ).step)^[entrada.length + 1]
      (some (cfg .limpaEntradaEncontrado memoria entrada [] reserva [] [] saida indice)) =
    some (cfg .limpaReservaEncontrado { memoria with esquerda := none } [] [] reserva [] [] saida indice) := …
```

**theorem** `TGLExt.TM2ProcuraCodigos.limpaReservaEncontrado_eval` (proof elided · prova elidida)

```lean
private theorem limpaReservaEncontrado_eval {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (reserva : List (Simbolo Γ)) (memoria : Memoria Γ) (saida : List Bool) (indice : List (Simbolo Γ)) :
    (flip Option.bind (maquina Γ).step)^[reserva.length + 1]
      (some (cfg .limpaReservaEncontrado memoria [] [] reserva [] [] saida indice)) =
    some (cfg .emiteIndice { memoria with esquerda := none } [] [] [] [] [] saida indice) := …
```

**theorem** `TGLExt.TM2ProcuraCodigos.emiteIndice_eval` (proof elided · prova elidida)

```lean
private theorem emiteIndice_eval {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (indice : List (Simbolo Γ)) (memoria : Memoria Γ) (saida : List Bool) :
    (flip Option.bind (maquina Γ).step)^[indice.length + 1]
      (some (cfg .emiteIndice memoria [] [] [] [] [] saida indice)) =
    some (cfg .emitePresente { memoria with esquerda := none } [] [] [] [] []
      (List.replicate indice.length false ++ saida) []) := …
```

**theorem** `TGLExt.TM2ProcuraCodigos.emitePresente_eval` (proof elided · prova elidida)

```lean
private theorem emitePresente_eval {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (indice : List (Simbolo Γ)) (memoria : Memoria Γ) (saida : List Bool) :
    (flip Option.bind (maquina Γ).step)
      (some (cfg .emitePresente memoria [] [] [] [] []
        (List.replicate indice.length false ++ saida) [])) =
    some (cfg .fim memoria [] [] [] [] []
      (true :: (List.replicate indice.length false ++ saida)) []) := …
```

**theorem** `TGLExt.TM2ProcuraCodigos.fim_eval` (proof elided · prova elidida)

```lean
private theorem fim_eval {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (memoria : Memoria Γ) (saida : List Bool) :
    (flip Option.bind (maquina Γ).step) (some (cfg .fim memoria [] [] [] [] [] saida [])) =
    some (Turing.haltList (maquina Γ) saida) := …
```

**theorem** `TGLExt.TM2ProcuraCodigos.finalizaPresente_eval` (proof elided · prova elidida)

> Presença: limpa tudo e produz `true` seguido de um zero por marca do índice.

```lean
private theorem finalizaPresente_eval {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (resto reserva indice : List (Simbolo Γ)) :
    (flip Option.bind (maquina Γ).step)^[resto.length + reserva.length + indice.length + 5]
      (some (cfg .limpaEntradaEncontrado ⟨none, none⟩ resto [] reserva [] [] [] indice)) =
    some (Turing.haltList (maquina Γ) (true :: List.replicate indice.length false)) := …
```

**theorem** `TGLExt.TM2ProcuraCodigos.novaLinha_vazia` (proof elided · prova elidida)

```lean
private theorem novaLinha_vazia {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (consulta : List (Simbolo Γ)) (memoria : Memoria Γ) (indice : List (Simbolo Γ)) :
    (flip Option.bind (maquina Γ).step)
      (some (cfg .novaLinha memoria [] consulta [] [] [] [] indice)) =
    some (cfg .limpaConsultaAusente { memoria with esquerda := none } [] consulta [] [] [] [] indice) := …
```

**theorem** `TGLExt.TM2ProcuraCodigos.limpaConsultaAusente_eval` (proof elided · prova elidida)

```lean
private theorem limpaConsultaAusente_eval {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (consulta : List (Simbolo Γ)) (memoria : Memoria Γ) (indice : List (Simbolo Γ)) :
    (flip Option.bind (maquina Γ).step)^[consulta.length + 1]
      (some (cfg .limpaConsultaAusente memoria [] consulta [] [] [] [] indice)) =
    some (cfg .limpaIndiceAusente { memoria with esquerda := none } [] [] [] [] [] [] indice) := …
```

**theorem** `TGLExt.TM2ProcuraCodigos.limpaIndiceAusente_eval` (proof elided · prova elidida)

```lean
private theorem limpaIndiceAusente_eval {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (indice : List (Simbolo Γ)) (memoria : Memoria Γ) :
    (flip Option.bind (maquina Γ).step)^[indice.length + 1]
      (some (cfg .limpaIndiceAusente memoria [] [] [] [] [] [] indice)) =
    some (cfg .respondeAusente { memoria with esquerda := none } [] [] [] [] [] [] []) := …
```

**theorem** `TGLExt.TM2ProcuraCodigos.respondeAusente_eval` (proof elided · prova elidida)

```lean
private theorem respondeAusente_eval {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (memoria : Memoria Γ) :
    (flip Option.bind (maquina Γ).step)
      (some (cfg .respondeAusente memoria [] [] [] [] [] [] [])) =
    some (cfg .fim memoria [] [] [] [] [] [false] []) := …
```

**theorem** `TGLExt.TM2ProcuraCodigos.finalizaAusente_eval` (proof elided · prova elidida)

> Ausência: a tabela vazia termina em `[false]`, sem reter consulta ou índice.

```lean
private theorem finalizaAusente_eval {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (consulta indice : List (Simbolo Γ)) (memoria : Memoria Γ) :
    (flip Option.bind (maquina Γ).step)^[consulta.length + indice.length + 5]
      (some (cfg .novaLinha memoria [] consulta [] [] [] [] indice)) =
    some (Turing.haltList (maquina Γ) [false]) := …
```

**theorem** `TGLExt.TM2ProcuraCodigos.compor_com_cota` (proof elided · prova elidida)

```lean
private theorem compor_com_cota {α : Type} (F : Option α → Option α) {n m b : ℕ}
    {x y z : Option α} (hxy : F^[n] x = y) (hyz : F^[m] y = z) (hb : m + n ≤ b) :
    ∃ k, F^[k] x = z ∧ k ≤ b := …
```

**def** `TGLExt.TM2ProcuraCodigos.primeiroIndice`

> Especificação funcional da primeira ocorrência.

```lean
def primeiroIndice {Γ : Type} [DecidableEq Γ] (q : List Γ) : List (List Γ) → Option ℕ
  | [] => none
  | a :: as => if a = q then some 0 else (primeiroIndice q as).map fun i => i + 1
```

**def** `TGLExt.TM2ProcuraCodigos.codigoTabela`

> Registros consecutivos da tabela.

```lean
def codigoTabela {Γ : Type} (linhas : List (List Γ)) : List (Simbolo Γ) :=
  linhas.flatMap fun linha => codigoLinha linha ++ [.fimRegistro]
```

**def** `TGLExt.TM2ProcuraCodigos.codigoResposta`

> Resposta da procura: ausência ou índice em unário após `true`.

```lean
def codigoResposta : Option ℕ → List Bool
  | none => [false]
  | some i => true :: List.replicate i false
```

**def** `TGLExt.TM2ProcuraCodigos.medidaBusca`

> Medida que não cresce quando uma linha divergente é substituída pela cauda e offset+1.

```lean
def medidaBusca {Γ : Type} (q : List Γ) (offset : ℕ) (linhas : List (List Γ)) : ℕ :=
  q.length + offset + (codigoTabela linhas).length + linhas.length + 1
```

**theorem** `TGLExt.TM2ProcuraCodigos.map_sucessor_offset` (proof elided · prova elidida)

```lean
private theorem map_sucessor_offset (r : Option ℕ) (offset : ℕ) :
    (r.map fun i => i + 1).map (fun i => i + offset) =
      r.map fun i => i + (offset + 1) := …
```

**theorem** `TGLExt.TM2ProcuraCodigos.buscaDesde_eval` (proof elided · prova elidida)

> A máquina calcula a primeira ocorrência com qualquer offset inicial, em tempo quadrático.

```lean
private theorem buscaDesde_eval {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (q : List Γ) (linhas : List (List Γ)) (offset : ℕ) (memoria : Memoria Γ) :
    ∃ n,
      (flip Option.bind (maquina Γ).step)^[n]
        (some (cfg .novaLinha memoria (codigoTabela linhas) (codigoLinha q) [] [] [] []
          (List.replicate offset .fimRegistro))) =
      some (Turing.haltList (maquina Γ)
        (codigoResposta ((primeiroIndice q linhas).map fun i => i + offset))) ∧
      n ≤ 100 * (medidaBusca q offset linhas) ^ 2 := …
```

**def** `TGLExt.TM2ProcuraCodigos.entradaBusca`

> Entrada completa: consulta invertida, seu fim, separador e registros da tabela.

```lean
def entradaBusca {Γ : Type} (q : List Γ) (linhas : List (List Γ)) : List (Simbolo Γ) :=
  codigoLinha q.reverse ++ .fimRegistro :: .separador :: codigoTabela linhas
```

**theorem** `TGLExt.TM2ProcuraCodigos.inicio_cons` (proof elided · prova elidida)

```lean
private theorem inicio_cons {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (a : Γ) (q : List Γ) (resto acumulada : List (Simbolo Γ)) (memoria : Memoria Γ) :
    (flip Option.bind (maquina Γ).step)
      (some (cfg .inicio memoria (.dado a :: (codigoLinha q ++ .fimRegistro :: resto))
        acumulada [] [] [] [] [])) =
    some (cfg .inicio { memoria with esquerda := some (.dado a) }
      (codigoLinha q ++ .fimRegistro :: resto) (.dado a :: acumulada) [] [] [] [] []) := …
```

**theorem** `TGLExt.TM2ProcuraCodigos.inicio_eval` (proof elided · prova elidida)

```lean
private theorem inicio_eval {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (q : List Γ) (resto acumulada : List (Simbolo Γ)) (memoria : Memoria Γ) :
    (flip Option.bind (maquina Γ).step)^[q.length + 1]
      (some (cfg .inicio memoria (codigoLinha q ++ .fimRegistro :: resto)
        acumulada [] [] [] [] [])) =
    some (cfg .separador { memoria with esquerda := some .fimRegistro } resto
      ((codigoLinha q).reverse ++ acumulada) [] [] [] [] []) := …
```

**theorem** `TGLExt.TM2ProcuraCodigos.separador_eval` (proof elided · prova elidida)

```lean
private theorem separador_eval {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (tabela consulta : List (Simbolo Γ)) (memoria : Memoria Γ) :
    (flip Option.bind (maquina Γ).step)
      (some (cfg .separador memoria (.separador :: tabela) consulta [] [] [] [] [])) =
    some (cfg .novaLinha { memoria with esquerda := some .separador } tabela
      consulta [] [] [] [] []) := …
```

**theorem** `TGLExt.TM2ProcuraCodigos.init_cfg` (proof elided · prova elidida)

```lean
private theorem init_cfg {Γ : Type} [Fintype Γ] [DecidableEq Γ] (entrada : List (Simbolo Γ)) :
    some (Turing.initList (maquina Γ) entrada) =
      some (cfg .inicio ⟨none, none⟩ entrada [] [] [] [] [] []) := …
```

**theorem** `TGLExt.TM2ProcuraCodigos.codigoTabela_length_ge` (proof elided · prova elidida)

```lean
private theorem codigoTabela_length_ge {Γ : Type} (linhas : List (List Γ)) :
    linhas.length ≤ (codigoTabela linhas).length := …
```

**theorem** `TGLExt.TM2ProcuraCodigos.buscaCompleta_eval` (proof elided · prova elidida)

> Da entrada inicial à resposta, com offset zero e polinômio no tamanho da entrada.

```lean
private theorem buscaCompleta_eval {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (q : List Γ) (linhas : List (List Γ)) :
    ∃ n,
      (flip Option.bind (maquina Γ).step)^[n]
        (some (Turing.initList (maquina Γ) (entradaBusca q linhas))) =
      some (Turing.haltList (maquina Γ) (codigoResposta (primeiroIndice q linhas))) ∧
      n ≤ 500 * ((entradaBusca q linhas).length + 1) ^ 2 := …
```

**def** `TGLExt.TM2ProcuraCodigos.primeiroIndice_computaEmTempoPolinomial`

> A procura estrutural genérica é computável em tempo polinomial por esta FinTM2.

```lean
noncomputable def primeiroIndice_computaEmTempoPolinomial
    (Γ : Type) [Fintype Γ] [DecidableEq Γ] :
    Turing.TM2ComputableInPolyTime
      (fun p : List Γ × List (List Γ) => entradaBusca p.1 p.2)
      codigoResposta (fun p : List Γ × List (List Γ) => primeiroIndice p.1 p.2) where
  tm := maquina Γ
  inputAlphabet := Equiv.refl _
  outputAlphabet := Equiv.refl Bool
  time := 500 * (Polynomial.X + 1) ^ 2
  outputsFun
    | (q, linhas) => by
        let h := buscaCompleta_eval q linhas
        let n := Classical.choose h
        have hn := (Classical.choose_spec h).1
        have hb := (Classical.choose_spec h).2
        simp only [maquina, Equiv.refl]
        simp only [List.map_id]
        refine ⟨⟨n, hn⟩, ?_⟩
        simpa [n, Polynomial.eval_mul, Polynomial.eval_add, Polynomial.eval_X,
          Polynomial.eval_pow] using hb
```

**theorem** `TGLExt.ProcuraNoNaFita.primeiroIndiceCodigos_encodeNo` (proof elided · prova elidida)

> A procura da máquina genérica coincide com `procuraNo` depois do codec.

```lean
theorem primeiroIndiceCodigos_encodeNo {n : ℕ} (no : No n) (t : List (No n)) :
    TM2ProcuraCodigos.primeiroIndice (TM2ProcuraNo.encodeNo no) (t.map TM2ProcuraNo.encodeNo) =
      procuraNo no t := …
```

**theorem** `TGLExt.ProcuraNoNaFita.codigoResposta_e_encodeOptionNat` (proof elided · prova elidida)

> As duas codificações de resposta são literalmente a mesma fita.

```lean
theorem codigoResposta_e_encodeOptionNat (r : Option ℕ) :
    TM2ProcuraCodigos.codigoResposta r = TM2ProcuraNo.encodeOptionNat r := …
```

**def** `TGLExt.ProcuraNoNaFita.procuraNo_computaEmTempoPolinomial`

> `procuraNo` tem uma FinTM2 concreta com relógio polinomial.

```lean
noncomputable def procuraNo_computaEmTempoPolinomial (n : ℕ) :
    Turing.TM2ComputableInPolyTime
      (fun p : No n × List (No n) =>
        TM2ProcuraCodigos.entradaBusca (TM2ProcuraNo.encodeNo p.1)
          (p.2.map TM2ProcuraNo.encodeNo))
      TM2ProcuraCodigos.codigoResposta (fun p => procuraNo p.1 p.2) := by
  let g := TM2ProcuraCodigos.primeiroIndice_computaEmTempoPolinomial CircuitSym
  refine
    { tm := g.tm
      inputAlphabet := g.inputAlphabet
      outputAlphabet := g.outputAlphabet
      time := g.time
      outputsFun := ?_ }
  intro p
  have h := g.outputsFun (TM2ProcuraNo.encodeNo p.1, p.2.map TM2ProcuraNo.encodeNo)
  simpa only [primeiroIndiceCodigos_encodeNo] using h
```

**inductive** `TGLExt.TM2CopiaTabela.Rotulo`

> Controle da extração da tabela após consulta e separador.

```lean
inductive Rotulo (Γ : Type) [Fintype Γ] where
  | consulta | separador | copia | emite | emiteNo (s : Simbolo Γ) | halt
  deriving DecidableEq, Fintype
```

**def** `TGLExt.TM2CopiaTabela.programa`

> Programa que descarta a consulta e copia a tabela para a saída.

```lean
noncomputable def programa (Γ : Type) [Fintype Γ] [DecidableEq Γ] :
    Program (Simbolo Γ) (Simbolo Γ) where
  Label := Rotulo Γ
  main := .consulta
  op
    | .consulta => .popInput .halt fun s =>
        if s = .fimRegistro then .separador else .consulta
    | .separador => .popInput .halt fun s =>
        if s = .separador then .copia else .halt
    | .copia => .moveInputWork₁ .emite fun _ => .copia
    | .emite => .popWork₁ .halt fun s => .emiteNo s
    | .emiteNo s => .pushOutput s .emite
    | .halt => .halt
```

**def** `TGLExt.TM2CopiaTabela.cfg`

> Configuração da cópia, com pilha de trabalho e buffer explícitos.

```lean
noncomputable def cfg {Γ : Type} [Fintype Γ] [DecidableEq Γ] (rotulo : Rotulo Γ)
    (entrada : List (Simbolo Γ)) (trabalho : List (Simbolo Γ) := [])
    (saida : List (Simbolo Γ) := []) (buffer : Option (Simbolo Γ) := none) :
    BuilderCfg (programa Γ) :=
  { initialCfg (programa Γ) entrada with
    label := some rotulo
    buffer₁ := buffer
    work₁ := trabalho
    output := saida }
```

**theorem** `TGLExt.TM2CopiaTabela.consulta_eval` (proof elided · prova elidida)

```lean
private theorem consulta_eval {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (q : List Γ) (resto trabalho : List (Simbolo Γ)) (saida : List (Simbolo Γ))
    (buffer : Option (Simbolo Γ)) :
    (flip Option.bind (step (programa Γ)))^[q.length + 1]
      (some (cfg .consulta (codigoLinha q ++ .fimRegistro :: resto) trabalho saida buffer)) =
    some (cfg .separador resto trabalho saida (some .fimRegistro)) := …
```

**theorem** `TGLExt.TM2CopiaTabela.separador_eval` (proof elided · prova elidida)

```lean
private theorem separador_eval {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (tabela trabalho : List (Simbolo Γ)) (saida : List (Simbolo Γ))
    (buffer : Option (Simbolo Γ)) :
    (flip Option.bind (step (programa Γ)))
      (some (cfg .separador (.separador :: tabela) trabalho saida buffer)) =
    some (cfg .copia tabela trabalho saida (some .separador)) := …
```

**theorem** `TGLExt.TM2CopiaTabela.copia_eval` (proof elided · prova elidida)

```lean
private theorem copia_eval {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (tabela trabalho : List (Simbolo Γ)) (saida : List (Simbolo Γ))
    (buffer : Option (Simbolo Γ)) :
    (flip Option.bind (step (programa Γ)))^[tabela.length + 1]
      (some (cfg .copia tabela trabalho saida buffer)) =
    some (cfg .emite [] (tabela.reverse ++ trabalho) saida) := …
```

**theorem** `TGLExt.TM2CopiaTabela.emite_eval` (proof elided · prova elidida)

```lean
private theorem emite_eval {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (trabalho : List (Simbolo Γ)) (saida : List (Simbolo Γ))
    (buffer : Option (Simbolo Γ)) :
    (flip Option.bind (step (programa Γ)))^[2 * trabalho.length + 2]
      (some (cfg .emite [] trabalho saida buffer)) =
    some (haltCfg (programa Γ) (trabalho.reverse ++ saida)) := …
```

**theorem** `TGLExt.TM2CopiaTabela.compor` (proof elided · prova elidida)

```lean
private theorem compor {α : Type} (F : Option α → Option α) {n m : ℕ} {x y z : Option α}
    (hxy : F^[n] x = y) (hyz : F^[m] y = z) : F^[m + n] x = z := …
```

**theorem** `TGLExt.TM2CopiaTabela.umaIteracao` (proof elided · prova elidida)

```lean
private theorem umaIteracao {α : Type} (F : Option α → Option α) {x y : Option α}
    (h : F x = y) : F^[1] x = y := …
```

**def** `TGLExt.TM2CopiaTabela.copiaTabela_run`

> Execução completa da extração da tabela na semântica independente.

```lean
def copiaTabela_run {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (q : List Γ) (linhas : List (List Γ)) :
    EvalsToInTime (step (programa Γ)) (initialCfg (programa Γ) (entradaBusca q linhas))
      (some (haltCfg (programa Γ) (codigoTabela linhas)))
      (q.length + 3 * (codigoTabela linhas).length + 5) := …
```

**def** `TGLExt.TM2CopiaTabela.copiaTabela_computaEmTempoPolinomial`

> A cópia compilada produz exatamente a tabela, em tempo linear.

```lean
noncomputable def copiaTabela_computaEmTempoPolinomial (Γ : Type) [Fintype Γ] [DecidableEq Γ] :
    Turing.TM2ComputableInPolyTime (fun p : List Γ × List (List Γ) => entradaBusca p.1 p.2)
      id (fun p => codigoTabela p.2) := …
```

**def** `TGLExt.TM2SameInputQuad.encodeCircuito`

> Os nove símbolos de circuito recebem códigos distintos em dois símbolos unários.

```lean
def encodeCircuito : CircuitSym → UnaryFrameSym × UnaryFrameSym
  | .inputMark => (.tick, .tick)
  | .constFalseMark => (.tick, .separator)
  | .constTrueMark => (.tick, .frameEnd)
  | .notMark => (.separator, .tick)
  | .andMark => (.separator, .separator)
  | .orMark => (.separator, .frameEnd)
  | .outputMark => (.frameEnd, .tick)
  | .argMark => (.frameEnd, .separator)
  | .endMark => (.frameEnd, .frameEnd)
```

**def** `TGLExt.TM2SameInputQuad.decodeCircuito`

> Decodificador com um valor arbitrário fora dos nove códigos válidos.

```lean
def decodeCircuito : UnaryFrameSym → UnaryFrameSym → CircuitSym
  | .tick, .tick => .inputMark
  | .tick, .separator => .constFalseMark
  | .tick, .frameEnd => .constTrueMark
  | .separator, .tick => .notMark
  | .separator, .separator => .andMark
  | .separator, .frameEnd => .orMark
  | .frameEnd, .tick => .outputMark
  | .frameEnd, .separator => .argMark
  | .frameEnd, .frameEnd => .endMark
```

**theorem** `TGLExt.TM2SameInputQuad.decodeCircuito_encodeCircuito` (proof elided · prova elidida)

> O codec de circuito é inversível à esquerda.

```lean
theorem decodeCircuito_encodeCircuito (s : CircuitSym) :
    decodeCircuito (encodeCircuito s).1 (encodeCircuito s).2 = s := …
```

**def** `TGLExt.TM2SameInputQuad.quadEncode`

> Codificação em quatro símbolos, por duas expansões fixas sucessivas.

```lean
def quadEncode {Ω : Type} (encode : Ω → CircuitSym × CircuitSym) (input : List Ω) :
    List UnaryFrameSym :=
  fixedPairEncode encodeCircuito (fixedPairEncode encode input)
```

**def** `TGLExt.TM2SameInputQuad.quadDecode`

> Decodificação em quatro símbolos, na ordem inversa.

```lean
def quadDecode {Ω : Type} (decode : CircuitSym → CircuitSym → Ω)
    (input : List UnaryFrameSym) : List Ω :=
  fixedPairDecode decode (fixedPairDecode decodeCircuito input)
```

**theorem** `TGLExt.TM2SameInputQuad.quadEncode_append` (proof elided · prova elidida)

```lean
@[simp] theorem quadEncode_append {Ω : Type} (encode : Ω → CircuitSym × CircuitSym)
    (left right : List Ω) :
    quadEncode encode (left ++ right) = quadEncode encode left ++ quadEncode encode right := …
```

**theorem** `TGLExt.TM2SameInputQuad.quadDecode_quadEncode` (proof elided · prova elidida)

> O codec quádruplo recupera exatamente a palavra original.

```lean
theorem quadDecode_quadEncode {Ω : Type} (encode : Ω → CircuitSym × CircuitSym)
    (decode : CircuitSym → CircuitSym → Ω)
    (hleft : ∀ s, decode (encode s).1 (encode s).2 = s) (input : List Ω) :
    quadDecode decode (quadEncode encode input) = input := …
```

**def** `TGLExt.TM2SameInputQuad.sameInputQuad_computableInPolyTime`

> Duas saídas sobre a mesma entrada podem ser concatenadas usando o codec quádruplo.

```lean
noncomputable def sameInputQuad_computableInPolyTime
    {α Γ Ω : Type} [Fintype Γ] [Fintype Ω] {inputEncoding : α → List Γ}
    (encode : Ω → CircuitSym × CircuitSym) (decode : CircuitSym → CircuitSym → Ω)
    (hleft : ∀ s, decode (encode s).1 (encode s).2 = s)
    {left right : α → List Ω}
    (M₁ : Turing.TM2ComputableInPolyTime inputEncoding id left)
    (M₂ : Turing.TM2ComputableInPolyTime inputEncoding id right) :
    Turing.TM2ComputableInPolyTime inputEncoding id
      (fun input => left input ++ right input) := …
```

**def** `TGLExt.TabelaMaisResposta.encodeSimbolo`

> Código de um símbolo da procura em dois símbolos de circuito.

```lean
def encodeSimbolo : TM2ProcuraCodigos.Simbolo CircuitSym → CircuitSym × CircuitSym
  | .dado c => (.inputMark, c)
  | .fimRegistro => (.notMark, .notMark)
  | .separador => (.outputMark, .outputMark)
```

**def** `TGLExt.TabelaMaisResposta.decodeSimbolo`

> Decodificador com valor arbitrário fora dos códigos usados.

```lean
def decodeSimbolo : CircuitSym → CircuitSym → TM2ProcuraCodigos.Simbolo CircuitSym
  | .inputMark, c => .dado c
  | .notMark, .notMark => .fimRegistro
  | .outputMark, .outputMark => .separador
  | _, _ => .dado .constFalseMark
```

**theorem** `TGLExt.TabelaMaisResposta.decodeSimbolo_encodeSimbolo` (proof elided · prova elidida)

> O codec dos símbolos da procura é inversível à esquerda.

```lean
theorem decodeSimbolo_encodeSimbolo (s : TM2ProcuraCodigos.Simbolo CircuitSym) :
    decodeSimbolo (encodeSimbolo s).1 (encodeSimbolo s).2 = s := …
```

**def** `TGLExt.TabelaMaisResposta.boolEmSimbolo`

> Um bit da resposta vira um payload booleano no alfabeto da procura.

```lean
def boolEmSimbolo (b : Bool) : TM2ProcuraCodigos.Simbolo CircuitSym :=
  .dado (if b then .constTrueMark else .constFalseMark)
```

**def** `TGLExt.TabelaMaisResposta.tabelaMaisResposta_computaEmTempoPolinomial`

> A cópia da tabela e a resposta da procura são produzidas juntas, em tempo polinomial.

```lean
noncomputable def tabelaMaisResposta_computaEmTempoPolinomial (n : ℕ) :
    Turing.TM2ComputableInPolyTime
      (fun p : No n × List (No n) =>
        TM2ProcuraCodigos.entradaBusca (TM2ProcuraNo.encodeNo p.1)
          (p.2.map TM2ProcuraNo.encodeNo))
      id
      (fun p : No n × List (No n) =>
        TM2ProcuraCodigos.codigoTabela (p.2.map TM2ProcuraNo.encodeNo) ++
          (TM2ProcuraCodigos.codigoResposta (procuraNo p.1 p.2)).map boolEmSimbolo) := …
```

**def** `TGLExt.TM2CopiaConsulta.codigoConsulta`

> Consulta original, seguida do terminador de registro.

```lean
def codigoConsulta {Γ : Type} (q : List Γ) : List (Simbolo Γ) :=
  codigoLinha q ++ [.fimRegistro]
```

**inductive** `TGLExt.TM2CopiaConsulta.Rotulo`

```lean
inductive Rotulo (Γ : Type) [Fintype Γ] where
  | inicio | le | emiteNo (s : Simbolo Γ) | descarta | halt
  deriving DecidableEq, Fintype
```

**def** `TGLExt.TM2CopiaConsulta.programa`

```lean
noncomputable def programa (Γ : Type) [Fintype Γ] [DecidableEq Γ] :
    Program (Simbolo Γ) (Simbolo Γ) where
  Label := Rotulo Γ
  main := .inicio
  op
    | .inicio => .pushOutput .fimRegistro .le
    | .le => .popInput .halt fun s =>
        if s = .fimRegistro then .descarta else .emiteNo s
    | .emiteNo s => .pushOutput s .le
    | .descarta => .popInput .halt fun _ => .descarta
    | .halt => .halt
```

**def** `TGLExt.TM2CopiaConsulta.cfg`

```lean
noncomputable def cfg {Γ : Type} [Fintype Γ] [DecidableEq Γ] (rotulo : Rotulo Γ)
    (entrada : List (Simbolo Γ)) (saida : List (Simbolo Γ) := [])
    (buffer : Option (Simbolo Γ) := none) : BuilderCfg (programa Γ) :=
  { initialCfg (programa Γ) entrada with
    label := some rotulo
    buffer₁ := buffer
    output := saida }
```

**theorem** `TGLExt.TM2CopiaConsulta.le_eval` (proof elided · prova elidida)

```lean
private theorem le_eval {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (q : List Γ) (resto saida : List (Simbolo Γ)) (buffer : Option (Simbolo Γ)) :
    (flip Option.bind (step (programa Γ)))^[2 * q.length + 1]
      (some (cfg .le (codigoLinha q ++ .fimRegistro :: resto) saida buffer)) =
    some (cfg .descarta resto ((codigoLinha q).reverse ++ saida) (some .fimRegistro)) := …
```

**theorem** `TGLExt.TM2CopiaConsulta.descarta_eval` (proof elided · prova elidida)

```lean
private theorem descarta_eval {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (resto saida : List (Simbolo Γ)) (buffer : Option (Simbolo Γ)) :
    (flip Option.bind (step (programa Γ)))^[resto.length + 2]
      (some (cfg .descarta resto saida buffer)) =
    some (haltCfg (programa Γ) saida) := …
```

**theorem** `TGLExt.TM2CopiaConsulta.umaIteracao` (proof elided · prova elidida)

```lean
private theorem umaIteracao {α : Type} (F : Option α → Option α) {x y : Option α}
    (h : F x = y) : F^[1] x = y := …
```

**theorem** `TGLExt.TM2CopiaConsulta.compor` (proof elided · prova elidida)

```lean
private theorem compor {α : Type} (F : Option α → Option α) {n m : ℕ} {x y z : Option α}
    (hxy : F^[n] x = y) (hyz : F^[m] y = z) : F^[m + n] x = z := …
```

**def** `TGLExt.TM2CopiaConsulta.copiaConsulta_run`

```lean
def copiaConsulta_run {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (q : List Γ) (linhas : List (List Γ)) :
    EvalsToInTime (step (programa Γ)) (initialCfg (programa Γ) (entradaBusca q linhas))
      (some (haltCfg (programa Γ) (codigoConsulta q)))
      (2 * q.length + (codigoTabela linhas).length + 5) := …
```

**def** `TGLExt.TM2CopiaConsulta.copiaConsulta_computaEmTempoPolinomial`

```lean
noncomputable def copiaConsulta_computaEmTempoPolinomial (Γ : Type) [Fintype Γ] [DecidableEq Γ] :
    Turing.TM2ComputableInPolyTime (fun p : List Γ × List (List Γ) => entradaBusca p.1 p.2)
      id (fun p => codigoConsulta p.1) := …
```

**def** `TGLExt.boolBit`

> Bits genéricos no alfabeto da procura, sem depender de CircuitSym.

```lean
def boolBit {Γ : Type} (b : Bool) : TM2ProcuraCodigos.Simbolo Γ :=
  if b then .separador else .fimRegistro
```

**inductive** `TGLExt.ConsultaTabelaResposta.RotuloPrefixo`

> Controle da cópia seguida do prefixo `separador`.

```lean
inductive RotuloPrefixo (Γ : Type) [Fintype Γ] where
  | copia | emite | emiteNo (s : TM2ProcuraCodigos.Simbolo Γ) | prefixo | halt
  deriving DecidableEq, Fintype
```

**def** `TGLExt.ConsultaTabelaResposta.programaPrefixo`

```lean
noncomputable def programaPrefixo (Γ : Type) [Fintype Γ] [DecidableEq Γ] :
    Program (TM2ProcuraCodigos.Simbolo Γ) (TM2ProcuraCodigos.Simbolo Γ) where
  Label := RotuloPrefixo Γ
  main := .copia
  op
    | .copia => .moveInputWork₁ .emite fun _ => .copia
    | .emite => .popWork₁ .prefixo fun s => .emiteNo s
    | .emiteNo s => .pushOutput s .emite
    | .prefixo => .pushOutput .separador .halt
    | .halt => .halt
```

**def** `TGLExt.ConsultaTabelaResposta.cfgPrefixo`

```lean
noncomputable def cfgPrefixo {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (rotulo : RotuloPrefixo Γ) (entrada : List (TM2ProcuraCodigos.Simbolo Γ))
    (trabalho : List (TM2ProcuraCodigos.Simbolo Γ) := [])
    (saida : List (TM2ProcuraCodigos.Simbolo Γ) := [])
    (buffer : Option (TM2ProcuraCodigos.Simbolo Γ) := none) : BuilderCfg (programaPrefixo Γ) :=
  { initialCfg (programaPrefixo Γ) entrada with
    label := some rotulo
    buffer₁ := buffer
    work₁ := trabalho
    output := saida }
```

**theorem** `TGLExt.ConsultaTabelaResposta.copiaPrefixo_eval` (proof elided · prova elidida)

```lean
private theorem copiaPrefixo_eval {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (entrada trabalho : List (TM2ProcuraCodigos.Simbolo Γ))
    (saida : List (TM2ProcuraCodigos.Simbolo Γ))
    (buffer : Option (TM2ProcuraCodigos.Simbolo Γ)) :
    (flip Option.bind (step (programaPrefixo Γ)))^[entrada.length + 1]
      (some (cfgPrefixo .copia entrada trabalho saida buffer)) =
    some (cfgPrefixo .emite [] (entrada.reverse ++ trabalho) saida) := …
```

**theorem** `TGLExt.ConsultaTabelaResposta.emitePrefixo_eval` (proof elided · prova elidida)

```lean
private theorem emitePrefixo_eval {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (trabalho : List (TM2ProcuraCodigos.Simbolo Γ))
    (saida : List (TM2ProcuraCodigos.Simbolo Γ))
    (buffer : Option (TM2ProcuraCodigos.Simbolo Γ)) :
    (flip Option.bind (step (programaPrefixo Γ)))^[2 * trabalho.length + 1]
      (some (cfgPrefixo .emite [] trabalho saida buffer)) =
    some (cfgPrefixo .prefixo [] [] (trabalho.reverse ++ saida)) := …
```

**theorem** `TGLExt.ConsultaTabelaResposta.prefixo_eval` (proof elided · prova elidida)

```lean
private theorem prefixo_eval {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (saida : List (TM2ProcuraCodigos.Simbolo Γ)) :
    (flip Option.bind (step (programaPrefixo Γ)))^[2]
      (some (cfgPrefixo .prefixo [] [] saida)) =
    some (haltCfg (programaPrefixo Γ) (.separador :: saida)) := …
```

**theorem** `TGLExt.ConsultaTabelaResposta.comporPrefixo` (proof elided · prova elidida)

```lean
private theorem comporPrefixo {α : Type} (F : Option α → Option α) {n m : ℕ}
    {x y z : Option α} (hxy : F^[n] x = y) (hyz : F^[m] y = z) : F^[m + n] x = z := …
```

**def** `TGLExt.ConsultaTabelaResposta.prefixo_run`

> Execução exata de `separador :: entrada`.

```lean
def prefixo_run {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (entrada : List (TM2ProcuraCodigos.Simbolo Γ)) :
    EvalsToInTime (step (programaPrefixo Γ)) (initialCfg (programaPrefixo Γ) entrada)
      (some (haltCfg (programaPrefixo Γ) (.separador :: entrada)))
      (3 * entrada.length + 4) := …
```

**theorem** `TGLExt.ConsultaTabelaResposta.prefixo_builderOutputs` (proof elided · prova elidida)

> Contrato de saída do prefixo na semântica independente.

```lean
theorem prefixo_builderOutputs {Γ : Type} [Fintype Γ] [DecidableEq Γ] :
    BuilderOutputs (programaPrefixo Γ)
      (fun input => .separador :: input) (fun input => 3 * input.length + 4) := …
```

**def** `TGLExt.ConsultaTabelaResposta.prefixo_polyBound`

> Envelope linear do prefixo.

```lean
noncomputable def prefixo_polyBound {Γ : Type} [Fintype Γ] [DecidableEq Γ] :
    PolyBound (fun input : List (TM2ProcuraCodigos.Simbolo Γ) => 3 * input.length + 4) where
  polynomial := 3 * Polynomial.X + 4
  bound input := by simp [Polynomial.eval_add, Polynomial.eval_mul, Polynomial.eval_X]
```

**def** `TGLExt.ConsultaTabelaResposta.prefixoSeparador_computaEmTempoPolinomial`

> Prefixo `separador` como TM2 linear, pelo empacotamento verificado de PolyBuilder.

```lean
noncomputable def prefixoSeparador_computaEmTempoPolinomial
    (Γ : Type) [Fintype Γ] [DecidableEq Γ] :
    Turing.TM2ComputableInPolyTime id id
      (fun input : List (TM2ProcuraCodigos.Simbolo Γ) => .separador :: input) :=
  ComputableInPolyTime (programaPrefixo Γ) (fun input => .separador :: input)
    (fun input => 3 * input.length + 4)
    (Outputs.of_builder_run prefixo_builderOutputs) prefixo_polyBound
```

**def** `TGLExt.ConsultaTabelaResposta.consultaTabelaResposta_computaEmTempoPolinomial`

> Consulta, tabela e resposta prefixada pelo separador são computadas juntas.

```lean
noncomputable def consultaTabelaResposta_computaEmTempoPolinomial (n : ℕ) :
    Turing.TM2ComputableInPolyTime
      (fun p : No n × List (No n) =>
        TM2ProcuraCodigos.entradaBusca (TM2ProcuraNo.encodeNo p.1)
          (p.2.map TM2ProcuraNo.encodeNo)) id
      (fun p : No n × List (No n) =>
        TM2CopiaConsulta.codigoConsulta (TM2ProcuraNo.encodeNo p.1) ++
          (TM2ProcuraCodigos.codigoTabela (p.2.map TM2ProcuraNo.encodeNo) ++
            (.separador ::
              (TM2ProcuraCodigos.codigoResposta (procuraNo p.1 p.2)).map
                TGLExt.boolBit))) := …
```

**inductive** `TGLExt.InternoNaFita.Rotulo`

> Controle da transdução consulta-tabela-resposta → resultado do interning.

```lean
inductive Rotulo (Γ : Type) [Fintype Γ] where
  | leConsulta | consultaNo (s : TM2ProcuraCodigos.Simbolo Γ)
  | leTabela | tabelaNo (s : TM2ProcuraCodigos.Simbolo Γ) | incrementaTabela
  | leResposta | limpaContador | leZeros | incResposta
  | emiteZerosAusente | emiteZeroAusente | emiteZerosPresente | emiteZeroPresente
  | emiteTrueAusente | emiteTruePresente | descartaConsulta | emiteFimConsulta
  | emiteConsulta | emiteConsultaNo (s : TM2ProcuraCodigos.Simbolo Γ)
  | emiteTabela | emiteTabelaNo (s : TM2ProcuraCodigos.Simbolo Γ)
  | fim
  deriving DecidableEq, Fintype
```

**def** `TGLExt.InternoNaFita.programa`

> Programa da transdução final. O contador guarda o número de linhas ou o índice lido.

```lean
noncomputable def programa (Γ : Type) [Fintype Γ] [DecidableEq Γ] :
    Program (TM2ProcuraCodigos.Simbolo Γ) (TM2ProcuraCodigos.Simbolo Γ) where …
```

**def** `TGLExt.InternoNaFita.cfg`

> Configuração com as duas pilhas, a saída e o contador unário explícitos.

```lean
noncomputable def cfg {Γ : Type} [Fintype Γ] [DecidableEq Γ] (rotulo : Rotulo Γ)
    (entrada : List (TM2ProcuraCodigos.Simbolo Γ))
    (consulta tabela : List (TM2ProcuraCodigos.Simbolo Γ) := [])
    (saida : List (TM2ProcuraCodigos.Simbolo Γ) := [])
    (contador : List Unit := []) (buffer : Option (TM2ProcuraCodigos.Simbolo Γ) := none)
    (teste : Bool := false) (bufferDois : Option (TM2ProcuraCodigos.Simbolo Γ) := none) :
    BuilderCfg (programa Γ) :=
  { initialCfg (programa Γ) entrada with
    label := some rotulo
    buffer₁ := buffer
    buffer₂ := bufferDois
    test := teste
    work₁ := consulta
    work₂ := tabela
    output := saida
    counter₁ := contador }
```

**theorem** `TGLExt.InternoNaFita.leConsulta_eval` (proof elided · prova elidida)

> A leitura da consulta termina no começo da tabela, com a consulta invertida.

```lean
private theorem leConsulta_eval {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (q : List Γ) (resto consulta tabela saida : List (TM2ProcuraCodigos.Simbolo Γ))
    (contador : List Unit) (buffer : Option (TM2ProcuraCodigos.Simbolo Γ)) :
    (flip Option.bind (step (programa Γ)))^[2 * q.length + 1]
      (some (cfg .leConsulta (TM2ProcuraCodigos.codigoLinha q ++ .fimRegistro :: resto)
        consulta tabela saida contador buffer)) =
    some (cfg .leTabela resto ((TM2ProcuraCodigos.codigoLinha q).reverse ++ consulta)
      tabela saida contador (some .fimRegistro)) := …
```

**theorem** `TGLExt.InternoNaFita.compor` (proof elided · prova elidida)

```lean
private theorem compor {α : Type} (F : Option α → Option α) {n m : ℕ} {x y z : Option α}
    (hxy : F^[n] x = y) (hyz : F^[m] y = z) : F^[m + n] x = z := …
```

**theorem** `TGLExt.InternoNaFita.leTabelaLinha_eval` (proof elided · prova elidida)

> Uma linha da tabela é transferida, com seu terminador, e contada uma vez.

```lean
private theorem leTabelaLinha_eval {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (linha : List Γ) (resto consulta tabela saida : List (TM2ProcuraCodigos.Simbolo Γ))
    (contador : List Unit) (buffer : Option (TM2ProcuraCodigos.Simbolo Γ)) :
    (flip Option.bind (step (programa Γ)))^[2 * linha.length + 3]
      (some (cfg .leTabela (TM2ProcuraCodigos.codigoLinha linha ++ .fimRegistro :: resto)
        consulta tabela saida contador buffer)) =
    some (cfg .leTabela resto consulta
      (.fimRegistro :: (TM2ProcuraCodigos.codigoLinha linha).reverse ++ tabela)
      saida (() :: contador) (some .fimRegistro)) := …
```

**theorem** `TGLExt.InternoNaFita.leTabela_eval` (proof elided · prova elidida)

> A leitura da tabela conta seus registros e termina no primeiro símbolo da resposta.

```lean
private theorem leTabela_eval {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (linhas : List (List Γ)) (resposta consulta tabela saida : List (TM2ProcuraCodigos.Simbolo Γ))
    (contador : List Unit) (buffer : Option (TM2ProcuraCodigos.Simbolo Γ)) :
    (flip Option.bind (step (programa Γ)))^[
        2 * (TM2ProcuraCodigos.codigoTabela linhas).length + linhas.length + 1]
      (some (cfg .leTabela (TM2ProcuraCodigos.codigoTabela linhas ++ .separador :: resposta)
        consulta tabela saida contador buffer)) =
    some (cfg .leResposta resposta consulta
      ((TM2ProcuraCodigos.codigoTabela linhas).reverse ++ tabela) saida
      (List.replicate linhas.length () ++ contador) (some .separador)) := …
```

**theorem** `TGLExt.InternoNaFita.leResposta_ausente` (proof elided · prova elidida)

```lean
private theorem leResposta_ausente {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (consulta tabela saida : List (TM2ProcuraCodigos.Simbolo Γ))
    (contador : List Unit) (buffer : Option (TM2ProcuraCodigos.Simbolo Γ)) (teste : Bool) :
    (flip Option.bind (step (programa Γ)))
      (some (cfg .leResposta [boolBit false] consulta tabela saida contador buffer teste)) =
    some (cfg .emiteZerosAusente [] consulta tabela saida contador
      (some (boolBit false)) teste) := …
```

**theorem** `TGLExt.InternoNaFita.leResposta_presente` (proof elided · prova elidida)

```lean
private theorem leResposta_presente {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (i : ℕ) (consulta tabela saida : List (TM2ProcuraCodigos.Simbolo Γ))
    (contador : List Unit) (buffer : Option (TM2ProcuraCodigos.Simbolo Γ)) (teste : Bool) :
    (flip Option.bind (step (programa Γ)))
      (some (cfg .leResposta (boolBit true :: List.replicate i (boolBit false))
        consulta tabela saida contador buffer teste)) =
    some (cfg .limpaContador (List.replicate i (boolBit false)) consulta tabela saida contador
      (some (boolBit true)) teste) := …
```

**theorem** `TGLExt.InternoNaFita.limpaContador_eval` (proof elided · prova elidida)

> A presença descarta o antigo número de linhas antes de ler o índice.

```lean
private theorem limpaContador_eval {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (contador : List Unit) (entrada consulta tabela saida : List (TM2ProcuraCodigos.Simbolo Γ))
    (buffer : Option (TM2ProcuraCodigos.Simbolo Γ)) (teste : Bool) :
    (flip Option.bind (step (programa Γ)))^[contador.length + 1]
      (some (cfg .limpaContador entrada consulta tabela saida contador buffer teste)) =
    some (cfg .leZeros entrada consulta tabela saida [] buffer false) := …
```

**theorem** `TGLExt.InternoNaFita.leZeros_eval` (proof elided · prova elidida)

> Cada zero da resposta acrescenta uma unidade ao contador.

```lean
private theorem leZeros_eval {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (i : ℕ) (consulta tabela saida : List (TM2ProcuraCodigos.Simbolo Γ))
    (contador : List Unit) (buffer : Option (TM2ProcuraCodigos.Simbolo Γ)) (teste : Bool) :
    (flip Option.bind (step (programa Γ)))^[2 * i + 1]
      (some (cfg .leZeros (List.replicate i (boolBit false)) consulta tabela saida contador buffer teste)) =
    some (cfg .emiteZerosPresente [] consulta tabela saida
      (List.replicate i () ++ contador) none teste) := …
```

**theorem** `TGLExt.InternoNaFita.replicate_cons_append` (proof elided · prova elidida)

```lean
private theorem replicate_cons_append {α : Type} (a : α) (i : ℕ) (xs : List α) :
    List.replicate i a ++ a :: xs = a :: (List.replicate i a ++ xs) := …
```

**theorem** `TGLExt.InternoNaFita.emiteZeros_eval` (proof elided · prova elidida)

> Drenar o contador produz exatamente os zeros da resposta presente.

```lean
private theorem emiteZeros_eval {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (presente : Bool) (i : ℕ) (consulta tabela saida : List (TM2ProcuraCodigos.Simbolo Γ))
    (buffer : Option (TM2ProcuraCodigos.Simbolo Γ)) (teste : Bool) :
    (flip Option.bind (step (programa Γ)))^[2 * i + 1]
      (some (cfg (if presente then .emiteZerosPresente else .emiteZerosAusente) []
        consulta tabela saida (List.replicate i ()) buffer teste)) =
    some (cfg (if presente then .emiteTruePresente else .emiteTrueAusente) []
      consulta tabela (List.replicate i (boolBit false) ++ saida) [] buffer false) := …
```

**theorem** `TGLExt.InternoNaFita.emiteTrueAusente_eval` (proof elided · prova elidida)

```lean
private theorem emiteTrueAusente_eval {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (consulta tabela saida : List (TM2ProcuraCodigos.Simbolo Γ))
    (buffer : Option (TM2ProcuraCodigos.Simbolo Γ)) (teste : Bool) :
    (flip Option.bind (step (programa Γ)))
      (some (cfg .emiteTrueAusente [] consulta tabela saida [] buffer teste)) =
    some (cfg .emiteFimConsulta [] consulta tabela (boolBit true :: saida) [] buffer teste) := …
```

**theorem** `TGLExt.InternoNaFita.emiteTruePresente_eval` (proof elided · prova elidida)

```lean
private theorem emiteTruePresente_eval {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (consulta tabela saida : List (TM2ProcuraCodigos.Simbolo Γ))
    (buffer : Option (TM2ProcuraCodigos.Simbolo Γ)) (teste : Bool) :
    (flip Option.bind (step (programa Γ)))
      (some (cfg .emiteTruePresente [] consulta tabela saida [] buffer teste)) =
    some (cfg .descartaConsulta [] consulta tabela (boolBit true :: saida) [] buffer teste) := …
```

**theorem** `TGLExt.InternoNaFita.descartaConsulta_eval` (proof elided · prova elidida)

> No ramo presente, a consulta não é emitida: ela é integralmente descartada.

```lean
private theorem descartaConsulta_eval {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (consulta tabela saida : List (TM2ProcuraCodigos.Simbolo Γ))
    (buffer bufferDois : Option (TM2ProcuraCodigos.Simbolo Γ)) (teste : Bool) :
    (flip Option.bind (step (programa Γ)))^[consulta.length + 1]
      (some (cfg .descartaConsulta [] consulta tabela saida [] buffer teste bufferDois)) =
    some (cfg .emiteTabela [] [] tabela saida [] none teste bufferDois) := …
```

**theorem** `TGLExt.InternoNaFita.emiteFimConsulta_eval` (proof elided · prova elidida)

```lean
private theorem emiteFimConsulta_eval {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (consulta tabela saida : List (TM2ProcuraCodigos.Simbolo Γ))
    (buffer : Option (TM2ProcuraCodigos.Simbolo Γ)) (teste : Bool) :
    (flip Option.bind (step (programa Γ)))
      (some (cfg .emiteFimConsulta [] consulta tabela saida [] buffer teste)) =
    some (cfg .emiteConsulta [] consulta tabela (.fimRegistro :: saida) [] buffer teste) := …
```

**theorem** `TGLExt.InternoNaFita.emiteConsulta_eval` (proof elided · prova elidida)

> A consulta guardada invertida é devolvida à saída na ordem original.

```lean
private theorem emiteConsulta_eval {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (consulta tabela saida : List (TM2ProcuraCodigos.Simbolo Γ))
    (buffer : Option (TM2ProcuraCodigos.Simbolo Γ)) (teste : Bool) :
    (flip Option.bind (step (programa Γ)))^[2 * consulta.length + 1]
      (some (cfg .emiteConsulta [] consulta tabela saida [] buffer teste)) =
    some (cfg .emiteTabela [] [] tabela (consulta.reverse ++ saida) [] none teste) := …
```

**theorem** `TGLExt.InternoNaFita.emiteTabela_eval` (proof elided · prova elidida)

> A tabela preservada na segunda pilha é emitida sem alteração.

```lean
private theorem emiteTabela_eval {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (tabela saida : List (TM2ProcuraCodigos.Simbolo Γ))
    (buffer bufferDois : Option (TM2ProcuraCodigos.Simbolo Γ)) (teste : Bool) :
    (flip Option.bind (step (programa Γ)))^[2 * tabela.length + 1]
      (some (cfg .emiteTabela [] [] tabela saida [] buffer teste bufferDois)) =
    some (cfg .fim [] [] [] (tabela.reverse ++ saida) [] buffer teste) := …
```

**theorem** `TGLExt.InternoNaFita.fim_eval` (proof elided · prova elidida)

```lean
private theorem fim_eval {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (saida : List (TM2ProcuraCodigos.Simbolo Γ))
    (buffer : Option (TM2ProcuraCodigos.Simbolo Γ)) (teste : Bool) :
    (flip Option.bind (step (programa Γ)))
      (some (cfg .fim [] [] [] saida [] buffer teste)) =
    some (haltCfg (programa Γ) saida) := …
```

**theorem** `TGLExt.InternoNaFita.umaEtapa` (proof elided · prova elidida)

```lean
private theorem umaEtapa {α : Type} (F : Option α → Option α) {x y : Option α}
    (h : F x = y) : F^[1] x = y := …
```

**theorem** `TGLExt.InternoNaFita.respostaAusente_eval` (proof elided · prova elidida)

> Caminho completo da ausência: acrescenta a consulta e devolve o antigo número de linhas.

```lean
private theorem respostaAusente_eval {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (linhas : List (List Γ)) (consulta tabela : List (TM2ProcuraCodigos.Simbolo Γ))
    (buffer : Option (TM2ProcuraCodigos.Simbolo Γ)) (teste : Bool) :
    (flip Option.bind (step (programa Γ)))^[
        2 * linhas.length + 2 * consulta.length + 2 * tabela.length + 7]
      (some (cfg .leResposta [boolBit false] consulta tabela []
        (List.replicate linhas.length ()) buffer teste)) =
    some (haltCfg (programa Γ)
      (tabela.reverse ++ consulta.reverse ++ .fimRegistro :: boolBit true ::
        List.replicate linhas.length (boolBit false))) := …
```

**theorem** `TGLExt.InternoNaFita.respostaPresente_eval` (proof elided · prova elidida)

> Caminho completo da presença: conserva a tabela e devolve o índice lido.

```lean
private theorem respostaPresente_eval {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (linhas : List (List Γ)) (i : ℕ) (consulta tabela : List (TM2ProcuraCodigos.Simbolo Γ))
    (buffer : Option (TM2ProcuraCodigos.Simbolo Γ)) (teste : Bool) :
    (flip Option.bind (step (programa Γ)))^[
        linhas.length + 4 * i + consulta.length + 2 * tabela.length + 8]
      (some (cfg .leResposta (boolBit true :: List.replicate i (boolBit false))
        consulta tabela [] (List.replicate linhas.length ()) buffer teste)) =
    some (haltCfg (programa Γ)
      (tabela.reverse ++ boolBit true :: List.replicate i (boolBit false))) := …
```

**def** `TGLExt.InternoNaFita.entradaInterno`

> Entrada da transdução: consulta, tabela e resposta já produzidas juntas.

```lean
def entradaInterno {Γ : Type} (q : List Γ) (linhas : List (List Γ)) (r : Option ℕ) :
    List (TM2ProcuraCodigos.Simbolo Γ) :=
  TM2CopiaConsulta.codigoConsulta q ++
    (TM2ProcuraCodigos.codigoTabela linhas ++
      (.separador :: (TM2ProcuraCodigos.codigoResposta r).map TGLExt.boolBit))
```

**def** `TGLExt.InternoNaFita.saidaInterno`

> Saída: se o nome é novo, sua linha é acrescentada; o índice sempre vem depois.

```lean
def saidaInterno {Γ : Type} (q : List Γ) (linhas : List (List Γ)) : Option ℕ →
    List (TM2ProcuraCodigos.Simbolo Γ)
  | none =>
      TM2ProcuraCodigos.codigoTabela (linhas ++ [q]) ++
        (TM2ProcuraCodigos.codigoResposta (some linhas.length)).map TGLExt.boolBit
  | some i =>
      TM2ProcuraCodigos.codigoTabela linhas ++
        (TM2ProcuraCodigos.codigoResposta (some i)).map TGLExt.boolBit
```

**def** `TGLExt.InternoNaFita.passosInterno`

> Custos exatos dos dois caminhos, incluindo a limpeza das pilhas.

```lean
def passosInterno {Γ : Type} (q : List Γ) (linhas : List (List Γ)) : Option ℕ → ℕ
  | none => 4 * q.length + 4 * (TM2ProcuraCodigos.codigoTabela linhas).length +
      3 * linhas.length + 9
  | some i => 3 * q.length + 4 * (TM2ProcuraCodigos.codigoTabela linhas).length +
      2 * linhas.length + 4 * i + 10
```

**def** `TGLExt.InternoNaFita.interno_run`

> Execução completa do interning desde a fita produzida pela procura.

```lean
def interno_run {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (q : List Γ) (linhas : List (List Γ)) (r : Option ℕ) :
    EvalsToInTime (step (programa Γ)) (initialCfg (programa Γ) (entradaInterno q linhas r))
      (some (haltCfg (programa Γ) (saidaInterno q linhas r))) (passosInterno q linhas r) := …
```

**theorem** `TGLExt.InternoNaFita.tabela_length_ge` (proof elided · prova elidida)

```lean
private theorem tabela_length_ge {Γ : Type} (linhas : List (List Γ)) :
    linhas.length ≤ (TM2ProcuraCodigos.codigoTabela linhas).length := …
```

**def** `TGLExt.InternoNaFita.internoAux_computaEmTempoPolinomial`

> A transdução final tem relógio linear no comprimento da fita.

```lean
noncomputable def internoAux_computaEmTempoPolinomial (Γ : Type) [Fintype Γ] [DecidableEq Γ] :
    Turing.TM2ComputableInPolyTime
      (fun p : List Γ × (List (List Γ) × Option ℕ) => entradaInterno p.1 p.2.1 p.2.2) id
      (fun p : List Γ × (List (List Γ) × Option ℕ) => saidaInterno p.1 p.2.1 p.2.2) := …
```

**def** `TGLExt.InternoNaFita.codigoResultadoInterno`

> Codificação do par `(tabela resultante, índice)` devolvido por `internoNo`.

```lean
def codigoResultadoInterno {n : ℕ} (r : List (No n) × ℕ) :
    List (TM2ProcuraCodigos.Simbolo CircuitSym) :=
  TM2ProcuraCodigos.codigoTabela (r.1.map TM2ProcuraNo.encodeNo) ++
    (TM2ProcuraCodigos.codigoResposta (some r.2)).map TGLExt.boolBit
```

**theorem** `TGLExt.InternoNaFita.saidaInterno_internoNo` (proof elided · prova elidida)

> A saída da fita coincide com o interning funcional nos dois casos.

```lean
theorem saidaInterno_internoNo {n : ℕ} (no : No n) (t : List (No n)) :
    saidaInterno (TM2ProcuraNo.encodeNo no) (t.map TM2ProcuraNo.encodeNo) (procuraNo no t) =
      codigoResultadoInterno (internoNo no t) := …
```

**def** `TGLExt.InternoNaFita.internoNo_computaEmTempoPolinomial`

> `internoNo` inteiro: procura, preserva ou acrescenta a linha e escreve o índice.

```lean
noncomputable def internoNo_computaEmTempoPolinomial (n : ℕ) :
    Turing.TM2ComputableInPolyTime
      (fun p : No n × List (No n) =>
        TM2ProcuraCodigos.entradaBusca (TM2ProcuraNo.encodeNo p.1)
          (p.2.map TM2ProcuraNo.encodeNo)) id
      (fun p : No n × List (No n) => codigoResultadoInterno (internoNo p.1 p.2)) := …
```

**inductive** `TGLExt.PreparaBinarioNaFita.Rotulo`

> Controle do preparador de um nó `E` ou `OU` a partir de dois IDs e uma tabela.

```lean
inductive Rotulo where
  | carrega | tabela | tabelaNo (s : TM2ProcuraCodigos.Simbolo CircuitSym)
  | separador | fimConsulta | carregaB | carregaBNo (s : TM2ProcuraCodigos.Simbolo CircuitSym)
  | carregaA | tag | emiteA | emiteANo (s : TM2ProcuraCodigos.Simbolo CircuitSym)
  | emiteB | emiteBNo (s : TM2ProcuraCodigos.Simbolo CircuitSym) | fim
  deriving DecidableEq, Fintype
```

**def** `TGLExt.PreparaBinarioNaFita.programa`

> As duas reversões dos IDs e da tabela são feitas explicitamente nas pilhas.

```lean
noncomputable def programa (conjuncao : Bool) :
    Program (TM2ProcuraCodigos.Simbolo CircuitSym) (TM2ProcuraCodigos.Simbolo CircuitSym) where …
```

**def** `TGLExt.PreparaBinarioNaFita.cfg`

> Configuração com entrada, duas pilhas, saída e dois buffers explícitos.

```lean
noncomputable def cfg (conjuncao : Bool) (rotulo : Rotulo)
    (entrada : List (TM2ProcuraCodigos.Simbolo CircuitSym))
    (trabalhoA trabalhoB : List (TM2ProcuraCodigos.Simbolo CircuitSym) := [])
    (saida : List (TM2ProcuraCodigos.Simbolo CircuitSym) := [])
    (bufferA bufferB : Option (TM2ProcuraCodigos.Simbolo CircuitSym) := none) :
    BuilderCfg (programa conjuncao) :=
  { initialCfg (programa conjuncao) entrada with
    label := some rotulo
    buffer₁ := bufferA
    buffer₂ := bufferB
    work₁ := trabalhoA
    work₂ := trabalhoB
    output := saida }
```

**def** `TGLExt.PreparaBinarioNaFita.entradaPrepara`

> Entrada: `encNat a`, marca, `encNat b`, separador e tabela.

```lean
def entradaPrepara (a b : ℕ) (linhas : List (List CircuitSym)) :
    List (TM2ProcuraCodigos.Simbolo CircuitSym) :=
  TM2ProcuraCodigos.codigoLinha (encNat a) ++ .fimRegistro ::
    (TM2ProcuraCodigos.codigoLinha (encNat b) ++ .separador ::
      TM2ProcuraCodigos.codigoTabela linhas)
```

**def** `TGLExt.PreparaBinarioNaFita.passosPrepara`

> Custo exato previsto, em função dos dois IDs e do tamanho da tabela.

```lean
def passosPrepara (a b : ℕ) (linhas : List (List CircuitSym)) : ℕ :=
  4 * a + 5 * b + 3 * (TM2ProcuraCodigos.codigoTabela linhas).length + 21
```

**theorem** `TGLExt.PreparaBinarioNaFita.carrega_eval` (proof elided · prova elidida)

> A carga inicial guarda a entrada invertida na primeira pilha.

```lean
private theorem carrega_eval (conjuncao : Bool)
    (entrada trabalhoA trabalhoB saida : List (TM2ProcuraCodigos.Simbolo CircuitSym))
    (bufferA bufferB : Option (TM2ProcuraCodigos.Simbolo CircuitSym)) :
    (flip Option.bind (step (programa conjuncao)))^[entrada.length + 1]
      (some (cfg conjuncao .carrega entrada trabalhoA trabalhoB saida bufferA bufferB)) =
    some (cfg conjuncao .tabela [] (entrada.reverse ++ trabalhoA) trabalhoB saida none bufferB) := …
```

**theorem** `TGLExt.PreparaBinarioNaFita.tabela_eval` (proof elided · prova elidida)

> Até o separador, a cauda da primeira pilha é emitida, invertendo-a na saída.

```lean
private theorem tabela_eval (conjuncao : Bool)
    (tabela resto trabalhoB saida : List (TM2ProcuraCodigos.Simbolo CircuitSym))
    (bufferA bufferB : Option (TM2ProcuraCodigos.Simbolo CircuitSym))
    (hsem : ∀ s ∈ tabela, s ≠ .separador) :
    (flip Option.bind (step (programa conjuncao)))^[2 * tabela.length + 1]
      (some (cfg conjuncao .tabela [] (tabela ++ .separador :: resto) trabalhoB saida
        bufferA bufferB)) =
    some (cfg conjuncao .separador [] resto trabalhoB (tabela.reverse ++ saida)
      (some .separador) bufferB) := …
```

**theorem** `TGLExt.PreparaBinarioNaFita.separador_eval` (proof elided · prova elidida)

```lean
private theorem separador_eval (conjuncao : Bool)
    (resto trabalhoB saida : List (TM2ProcuraCodigos.Simbolo CircuitSym))
    (bufferA bufferB : Option (TM2ProcuraCodigos.Simbolo CircuitSym)) :
    (flip Option.bind (step (programa conjuncao)))
      (some (cfg conjuncao .separador [] resto trabalhoB saida bufferA bufferB)) =
    some (cfg conjuncao .fimConsulta [] resto trabalhoB (.separador :: saida) bufferA bufferB) := …
```

**theorem** `TGLExt.PreparaBinarioNaFita.fimConsulta_eval` (proof elided · prova elidida)

```lean
private theorem fimConsulta_eval (conjuncao : Bool)
    (resto trabalhoB saida : List (TM2ProcuraCodigos.Simbolo CircuitSym))
    (bufferA bufferB : Option (TM2ProcuraCodigos.Simbolo CircuitSym)) :
    (flip Option.bind (step (programa conjuncao)))
      (some (cfg conjuncao .fimConsulta [] resto trabalhoB saida bufferA bufferB)) =
    some (cfg conjuncao .carregaB [] resto trabalhoB (.fimRegistro :: saida) bufferA bufferB) := …
```

**theorem** `TGLExt.PreparaBinarioNaFita.carregaB_eval` (proof elided · prova elidida)

> O segundo ID é transferido até sua marca inicial, sem copiar essa marca.

```lean
private theorem carregaB_eval (conjuncao : Bool) (bloco : List CircuitSym)
    (resto trabalhoB saida : List (TM2ProcuraCodigos.Simbolo CircuitSym))
    (bufferA bufferB : Option (TM2ProcuraCodigos.Simbolo CircuitSym)) :
    (flip Option.bind (step (programa conjuncao)))^[2 * bloco.length + 1]
      (some (cfg conjuncao .carregaB []
        (TM2ProcuraCodigos.codigoLinha bloco ++ .fimRegistro :: resto) trabalhoB saida
        bufferA bufferB)) =
    some (cfg conjuncao .carregaA [] resto
      ((TM2ProcuraCodigos.codigoLinha bloco).reverse ++ trabalhoB) saida
      (some .fimRegistro) bufferB) := …
```

**theorem** `TGLExt.PreparaBinarioNaFita.carregaA_eval` (proof elided · prova elidida)

> A primeira pilha vazia devolve o primeiro ID à entrada, na ordem original.

```lean
private theorem carregaA_eval (conjuncao : Bool)
    (entrada trabalhoA trabalhoB saida : List (TM2ProcuraCodigos.Simbolo CircuitSym))
    (bufferA bufferB : Option (TM2ProcuraCodigos.Simbolo CircuitSym)) :
    (flip Option.bind (step (programa conjuncao)))^[trabalhoA.length + 1]
      (some (cfg conjuncao .carregaA entrada trabalhoA trabalhoB saida bufferA bufferB)) =
    some (cfg conjuncao .tag (trabalhoA.reverse ++ entrada) [] trabalhoB saida none bufferB) := …
```

**theorem** `TGLExt.PreparaBinarioNaFita.tag_eval` (proof elided · prova elidida)

```lean
private theorem tag_eval (conjuncao : Bool)
    (entrada trabalhoB saida : List (TM2ProcuraCodigos.Simbolo CircuitSym))
    (bufferA bufferB : Option (TM2ProcuraCodigos.Simbolo CircuitSym)) :
    (flip Option.bind (step (programa conjuncao)))
      (some (cfg conjuncao .tag entrada [] trabalhoB saida bufferA bufferB)) =
    some (cfg conjuncao .emiteA entrada [] trabalhoB
      (.dado (if conjuncao then .andMark else .orMark) :: saida) bufferA bufferB) := …
```

**theorem** `TGLExt.PreparaBinarioNaFita.emiteA_eval` (proof elided · prova elidida)

> O primeiro ID é emitido da entrada, em ordem reversa na pilha de saída.

```lean
private theorem emiteA_eval (conjuncao : Bool)
    (entrada trabalhoB saida : List (TM2ProcuraCodigos.Simbolo CircuitSym))
    (bufferA bufferB : Option (TM2ProcuraCodigos.Simbolo CircuitSym)) :
    (flip Option.bind (step (programa conjuncao)))^[2 * entrada.length + 1]
      (some (cfg conjuncao .emiteA entrada [] trabalhoB saida bufferA bufferB)) =
    some (cfg conjuncao .emiteB [] [] trabalhoB (entrada.reverse ++ saida) none bufferB) := …
```

**theorem** `TGLExt.PreparaBinarioNaFita.emiteB_eval` (proof elided · prova elidida)

> O segundo ID é emitido da segunda pilha e termina com os buffers vazios.

```lean
private theorem emiteB_eval (conjuncao : Bool)
    (trabalhoB saida : List (TM2ProcuraCodigos.Simbolo CircuitSym))
    (bufferA bufferB : Option (TM2ProcuraCodigos.Simbolo CircuitSym)) :
    (flip Option.bind (step (programa conjuncao)))^[2 * trabalhoB.length + 1]
      (some (cfg conjuncao .emiteB [] [] trabalhoB saida bufferA bufferB)) =
    some (cfg conjuncao .fim [] [] [] (trabalhoB.reverse ++ saida) bufferA none) := …
```

**theorem** `TGLExt.PreparaBinarioNaFita.fim_eval` (proof elided · prova elidida)

```lean
private theorem fim_eval (conjuncao : Bool) (saida : List (TM2ProcuraCodigos.Simbolo CircuitSym)) :
    (flip Option.bind (step (programa conjuncao)))
      (some (cfg conjuncao .fim [] [] [] saida)) =
    some (haltCfg (programa conjuncao) saida) := …
```

**theorem** `TGLExt.PreparaBinarioNaFita.codigoTabela_semSeparador` (proof elided · prova elidida)

```lean
private theorem codigoTabela_semSeparador (linhas : List (List CircuitSym)) :
    ∀ s ∈ TM2ProcuraCodigos.codigoTabela linhas, s ≠ .separador := …
```

**theorem** `TGLExt.PreparaBinarioNaFita.compor` (proof elided · prova elidida)

```lean
private theorem compor {α : Type} (F : Option α → Option α) {n m : ℕ} {x y z : Option α}
    (hxy : F^[n] x = y) (hyz : F^[m] y = z) : F^[m + n] x = z := …
```

**theorem** `TGLExt.PreparaBinarioNaFita.umaEtapa` (proof elided · prova elidida)

```lean
private theorem umaEtapa {α : Type} (F : Option α → Option α) {x y : Option α}
    (h : F x = y) : F^[1] x = y := …
```

**theorem** `TGLExt.PreparaBinarioNaFita.encodeNo_operador` (proof elided · prova elidida)

```lean
private theorem encodeNo_operador {n : ℕ} (conjuncao : Bool) (a b : ℕ) :
    TM2ProcuraNo.encodeNo (if conjuncao then No.e (n := n) a b else No.ou (n := n) a b) =
      (if conjuncao then CircuitSym.andMark else CircuitSym.orMark) :: (encNat a ++ encNat b) := …
```

**def** `TGLExt.PreparaBinarioNaFita.prepara_run`

> Execução completa do preparador, do formato binário à entrada de `internoNo`.

```lean
def prepara_run {n : ℕ} (conjuncao : Bool) (a b : ℕ) (linhas : List (List CircuitSym)) :
    EvalsToInTime (step (programa conjuncao))
      (initialCfg (programa conjuncao) (entradaPrepara a b linhas))
      (some (haltCfg (programa conjuncao)
        (TM2ProcuraCodigos.entradaBusca
          (TM2ProcuraNo.encodeNo (if conjuncao then No.e (n := n) a b else No.ou (n := n) a b)) linhas)))
      (passosPrepara a b linhas) := …
```

**def** `TGLExt.PreparaBinarioNaFita.preparaFixo_computaEmTempoPolinomial`

> O preparador de um operador fixo tem uma TM2 polinomial com saída tipada.

```lean
noncomputable def preparaFixo_computaEmTempoPolinomial (n : ℕ) (conjuncao : Bool) :
    Turing.TM2ComputableInPolyTime
      (fun p : ℕ × (ℕ × List (No n)) =>
        entradaPrepara p.1 p.2.1 (p.2.2.map TM2ProcuraNo.encodeNo))
      (fun q : No n × List (No n) =>
        TM2ProcuraCodigos.entradaBusca (TM2ProcuraNo.encodeNo q.1)
          (q.2.map TM2ProcuraNo.encodeNo))
      (fun p : ℕ × (ℕ × List (No n)) =>
        (if conjuncao then No.e p.1 p.2.1 else No.ou p.1 p.2.1, p.2.2)) := …
```

**def** `TGLExt.PreparaBinarioNaFita.internoBinarioFixo`

> A operação binária não canônica: prepara o nó e executa o interning.

```lean
def internoBinarioFixo {n : ℕ} (conjuncao : Bool) (a b : ℕ) (t : List (No n)) :
    List (No n) × ℕ :=
  internoNo (if conjuncao then No.e a b else No.ou a b) t
```

**def** `TGLExt.PreparaBinarioNaFita.internoBinarioFixo_computaEmTempoPolinomial`

> Preparador e interning formam uma única operação TM2 polinomial.

```lean
noncomputable def internoBinarioFixo_computaEmTempoPolinomial (n : ℕ) (conjuncao : Bool) :
    Turing.TM2ComputableInPolyTime
      (fun p : ℕ × (ℕ × List (No n)) =>
        entradaPrepara p.1 p.2.1 (p.2.2.map TM2ProcuraNo.encodeNo)) id
      (fun p : ℕ × (ℕ × List (No n)) =>
        InternoNaFita.codigoResultadoInterno (internoBinarioFixo conjuncao p.1 p.2.1 p.2.2)) := by
  let prepara := preparaFixo_computaEmTempoPolinomial n conjuncao
  let intern := InternoNaFita.internoNo_computaEmTempoPolinomial n
  let total := Classical.choice
    (Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch prepara intern)
  simpa only [Function.comp_def, internoBinarioFixo] using total
```

**abbrev** `TGLExt.IdsIguaisNaFita.Sym`

```lean
abbrev Sym := TM2ProcuraCodigos.Simbolo CircuitSym
```

**inductive** `TGLExt.IdsIguaisNaFita.Rotulo`

> Controle da comparação de dois números unários terminados.

```lean
inductive Rotulo where
  | leA | aNo (s : Sym) | leB | bNo (s : Sym)
  | compara | zeroA | restA | drenaA | drenaB
  | emite (b : Bool) | limpa | fim
  deriving DecidableEq, Fintype
```

**def** `TGLExt.IdsIguaisNaFita.programa`

> Conta os argumentos dos dois IDs, compara os contadores e limpa todo o estado.

```lean
noncomputable def programa : Program Sym Bool where
  Label := Rotulo
  main := .leA
  op
    | .leA => .popInput .fim fun s => if s = .fimRegistro then .leB else .aNo s
    | .aNo s => if s = .dado .argMark then .inc₁ .leA else .jump .leA
    | .leB => .popInput .fim fun s => if s = .separador then .compara else .bNo s
    | .bNo s => if s = .dado .argMark then .inc₂ .leB else .jump .leB
    | .compara => .dec₁ .zeroA .restA
    | .zeroA => .dec₂ (.emite true) .drenaB
    | .restA => .dec₂ .drenaA .compara
    | .drenaA => .dec₁ (.emite false) .drenaA
    | .drenaB => .dec₂ (.emite false) .drenaB
    | .emite b => .pushOutput b .limpa
    | .limpa => .popInput .fim fun _ => .limpa
    | .fim => .halt
```

**def** `TGLExt.IdsIguaisNaFita.cfg`

> Configuração com os dois contadores unários e a saída booleana.

```lean
noncomputable def cfg (rotulo : Rotulo) (entrada : List Sym) (saida : List Bool := [])
    (contadorA contadorB : List Unit := []) (buffer : Option Sym := none)
    (teste : Bool := false) : BuilderCfg programa :=
  { initialCfg programa entrada with
    label := some rotulo
    buffer₁ := buffer
    test := teste
    output := saida
    counter₁ := contadorA
    counter₂ := contadorB }
```

**theorem** `TGLExt.IdsIguaisNaFita.compor` (proof elided · prova elidida)

```lean
private theorem compor {α : Type} (F : Option α → Option α) {n m : ℕ} {x y z : Option α}
    (hxy : F^[n] x = y) (hyz : F^[m] y = z) : F^[m + n] x = z := …
```

**theorem** `TGLExt.IdsIguaisNaFita.limpa_eval` (proof elided · prova elidida)

> A limpeza da entrada não altera a resposta nem os contadores vazios.

```lean
private theorem limpa_eval (R : List Sym) (saida : List Bool) (buffer : Option Sym) :
    (flip Option.bind (step programa))^[R.length + 1]
      (some (cfg .limpa R saida [] [] buffer)) =
    some (cfg .fim [] saida [] []) := …
```

**theorem** `TGLExt.IdsIguaisNaFita.termina_eval` (proof elided · prova elidida)

> Emissão, limpeza e parada custam |R|+3 passos.

```lean
private theorem termina_eval (b : Bool) (R : List Sym) (buffer : Option Sym) :
    (flip Option.bind (step programa))^[R.length + 3]
      (some (cfg (.emite b) R [] [] [] buffer)) =
    some (haltCfg programa [b]) := …
```

**theorem** `TGLExt.IdsIguaisNaFita.drenaA_eval` (proof elided · prova elidida)

> Drenar o primeiro contador termina em falso.

```lean
private theorem drenaA_eval (a : ℕ) (R : List Sym) (buffer : Option Sym) (teste : Bool) :
    (flip Option.bind (step programa))^[a + 1]
      (some (cfg .drenaA R [] (List.replicate a ()) [] buffer teste)) =
    some (cfg (.emite false) R [] [] [] buffer) := …
```

**theorem** `TGLExt.IdsIguaisNaFita.drenaB_eval` (proof elided · prova elidida)

> Drenar o segundo contador termina em falso.

```lean
private theorem drenaB_eval (b : ℕ) (R : List Sym) (buffer : Option Sym) (teste : Bool) :
    (flip Option.bind (step programa))^[b + 1]
      (some (cfg .drenaB R [] [] (List.replicate b ()) buffer teste)) =
    some (cfg (.emite false) R [] [] [] buffer) := …
```

**theorem** `TGLExt.IdsIguaisNaFita.compara_eval` (proof elided · prova elidida)

> A comparação com drenagem custa exatamente a+b+2 e deixa os contadores vazios.

```lean
private theorem compara_eval (a b : ℕ) (R : List Sym) (buffer : Option Sym) (teste : Bool) :
    (flip Option.bind (step programa))^[a + b + 2]
      (some (cfg .compara R [] (List.replicate a ()) (List.replicate b ()) buffer teste)) =
    some (cfg (.emite (decide (a = b))) R [] [] [] buffer) := …
```

**theorem** `TGLExt.IdsIguaisNaFita.carregaA_eval` (proof elided · prova elidida)

> A carga do primeiro ID acrescenta a unidades ao contador, em 2a+3 passos.

```lean
private theorem carregaA_eval (a base : ℕ) (B : List Sym) (buffer : Option Sym) :
    (flip Option.bind (step programa))^[2 * a + 3]
      (some (cfg .leA
        (TM2ProcuraCodigos.codigoLinha (encNat a) ++ .fimRegistro :: B)
        [] (List.replicate base ()) [] buffer)) =
    some (cfg .leB B [] (List.replicate (base + a) ()) [] (some .fimRegistro)) := …
```

**theorem** `TGLExt.IdsIguaisNaFita.carregaB_eval` (proof elided · prova elidida)

> A carga do segundo ID acrescenta b unidades ao segundo contador, em 2b+3 passos.

```lean
private theorem carregaB_eval (b base a : ℕ) (R : List Sym) (buffer : Option Sym) :
    (flip Option.bind (step programa))^[2 * b + 3]
      (some (cfg .leB (TM2ProcuraCodigos.codigoLinha (encNat b) ++ .separador :: R)
        [] (List.replicate a ()) (List.replicate base ()) buffer)) =
    some (cfg .compara R [] (List.replicate a ()) (List.replicate (base + b) ())
      (some .separador)) := …
```

**def** `TGLExt.IdsIguaisNaFita.idsIguais_run`

> Execução completa do comparador sobre a entrada binária já usada pelo interning.

```lean
def idsIguais_run (a b : ℕ) (linhas : List (List CircuitSym)) :
    EvalsToInTime (step programa) (initialCfg programa (entradaPrepara a b linhas))
      (some (haltCfg programa [decide (a = b)]))
      (3 * a + 3 * b + (TM2ProcuraCodigos.codigoTabela linhas).length + 11) := …
```

**def** `TGLExt.IdsIguaisNaFita.idsIguais_computaEmTempoPolinomial`

> A igualdade dos dois IDs é computável em tempo linear no tamanho da entrada.

```lean
noncomputable def idsIguais_computaEmTempoPolinomial (n : ℕ) :
    Turing.TM2ComputableInPolyTime
      (fun p : ℕ × (ℕ × List (No n)) =>
        entradaPrepara p.1 p.2.1 (p.2.2.map TM2ProcuraNo.encodeNo))
      Turing.TM2Comp.boolEncoding (fun p => decide (p.1 = p.2.1)) := …
```

**abbrev** `TGLExt.GuardaNoIndiceNaFita.Sym`

```lean
abbrev Sym := TM2ProcuraCodigos.Simbolo CircuitSym
```

**def** `TGLExt.GuardaNoIndiceNaFita.guardaNoIndice`

> Resposta funcional: examina a primeira letra do registro no índice escolhido.

```lean
def guardaNoIndice {n : ℕ} (segundo : Bool) (alvo : CircuitSym)
    (a b : ℕ) (t : List (No n)) : Bool :=
  let i := if segundo then b else a
  match t[i]? with
  | some no => decide ((TM2ProcuraNo.encodeNo no).head? = some alvo)
  | none => false
```

**inductive** `TGLExt.GuardaNoIndiceNaFita.Rotulo`

> Controle da seleção de um registro e da comparação de sua primeira letra.

```lean
inductive Rotulo where
  | leA | aNo (s : Sym) | leB | bNo (s : Sym)
  | registro | pulo | puloNo (s : Sym) | primeiro
  | emite (b : Bool) | drena | limpa | fim
  deriving DecidableEq, Fintype
```

**def** `TGLExt.GuardaNoIndiceNaFita.programa`

> Conta somente o ID escolhido, seleciona um registro e emite a guarda booleana.

```lean
noncomputable def programa (segundo : Bool) (alvo : CircuitSym) : Program Sym Bool where …
```

**def** `TGLExt.GuardaNoIndiceNaFita.cfg`

> Configuração com o único contador e todos os campos relevantes explícitos.

```lean
noncomputable def cfg (segundo : Bool) (alvo : CircuitSym) (rotulo : Rotulo)
    (entrada : List Sym) (saida : List Bool := []) (contador : List Unit := [])
    (buffer : Option Sym := none) (teste : Bool := false) : BuilderCfg (programa segundo alvo) :=
  { initialCfg (programa segundo alvo) entrada with
    label := some rotulo
    buffer₁ := buffer
    test := teste
    output := saida
    counter₁ := contador }
```

**theorem** `TGLExt.GuardaNoIndiceNaFita.compor` (proof elided · prova elidida)

```lean
private theorem compor {α : Type} (F : Option α → Option α) {n m : ℕ} {x y z : Option α}
    (hxy : F^[n] x = y) (hyz : F^[m] y = z) : F^[m + n] x = z := …
```

**theorem** `TGLExt.GuardaNoIndiceNaFita.carregaA_eval` (proof elided · prova elidida)

> A carga do primeiro ID conta seus argumentos somente quando ele é o escolhido.

```lean
private theorem carregaA_eval (segundo : Bool) (alvo : CircuitSym)
    (a base : ℕ) (B : List Sym) (buffer : Option Sym) :
    (flip Option.bind (step (programa segundo alvo)))^[2 * a + 3]
      (some (cfg segundo alvo .leA
        (TM2ProcuraCodigos.codigoLinha (encNat a) ++ .fimRegistro :: B)
        [] (List.replicate base ()) buffer)) =
    some (cfg segundo alvo .leB B []
      (if segundo then List.replicate base () else List.replicate (base + a) ())
      (some .fimRegistro)) := …
```

**theorem** `TGLExt.GuardaNoIndiceNaFita.carregaB_eval` (proof elided · prova elidida)

> A carga do segundo ID conta seus argumentos somente quando ele é o escolhido.

```lean
private theorem carregaB_eval (segundo : Bool) (alvo : CircuitSym)
    (b base : ℕ) (R : List Sym) (buffer : Option Sym) :
    (flip Option.bind (step (programa segundo alvo)))^[2 * b + 3]
      (some (cfg segundo alvo .leB
        (TM2ProcuraCodigos.codigoLinha (encNat b) ++ .separador :: R)
        [] (List.replicate base ()) buffer)) =
    some (cfg segundo alvo .registro R []
      (if segundo then List.replicate (base + b) () else List.replicate base ())
      (some .separador)) := …
```

**theorem** `TGLExt.GuardaNoIndiceNaFita.carregaIds_eval` (proof elided · prova elidida)

> As duas cargas deixam no contador exatamente o índice escolhido.

```lean
private theorem carregaIds_eval (segundo : Bool) (alvo : CircuitSym)
    (a b : ℕ) (R : List Sym) (buffer : Option Sym) :
    (flip Option.bind (step (programa segundo alvo)))^[(2 * b + 3) + (2 * a + 3)]
      (some (cfg segundo alvo .leA
        (TM2ProcuraCodigos.codigoLinha (encNat a) ++ .fimRegistro ::
          (TM2ProcuraCodigos.codigoLinha (encNat b) ++ .separador :: R)) [] [] buffer)) =
    some (cfg segundo alvo .registro R []
      (List.replicate (if segundo then b else a) ()) (some .separador)) := …
```

**theorem** `TGLExt.GuardaNoIndiceNaFita.pulo_eval` (proof elided · prova elidida)

> Pular uma linha custa dois passos por letra e um pelo fim do registro.

```lean
private theorem pulo_eval (segundo : Bool) (alvo : CircuitSym)
    (linha : List CircuitSym) (R : List Sym) (contador : List Unit)
    (buffer : Option Sym) (teste : Bool) :
    (flip Option.bind (step (programa segundo alvo)))^[2 * linha.length + 1]
      (some (cfg segundo alvo .pulo
        (TM2ProcuraCodigos.codigoLinha linha ++ .fimRegistro :: R) [] contador buffer teste)) =
    some (cfg segundo alvo .registro R [] contador (some .fimRegistro) teste) := …
```

**theorem** `TGLExt.GuardaNoIndiceNaFita.drena_eval` (proof elided · prova elidida)

> Drenar o contador restante preserva a resposta e zera o campo de teste.

```lean
private theorem drena_eval (segundo : Bool) (alvo : CircuitSym)
    (i : ℕ) (R : List Sym) (saida : List Bool) (buffer : Option Sym) (teste : Bool) :
    (flip Option.bind (step (programa segundo alvo)))^[i + 1]
      (some (cfg segundo alvo .drena R saida (List.replicate i ()) buffer teste)) =
    some (cfg segundo alvo .limpa R saida [] buffer) := …
```

**def** `TGLExt.GuardaNoIndiceNaFita.bitSelecao`

> O bit funcional calculado pela recursão de seleção sobre registros codificados.

```lean
def bitSelecao (alvo : CircuitSym) : ℕ → List (List CircuitSym) → Bool
  | _, [] => false
  | 0, linha :: _ => decide (linha.head? = some alvo)
  | i + 1, _ :: linhas => bitSelecao alvo i linhas
```

**def** `TGLExt.GuardaNoIndiceNaFita.restoSelecao`

> A entrada ainda não consumida quando a seleção chega à limpeza.

```lean
def restoSelecao : ℕ → List (List CircuitSym) → List Sym
  | _, [] => []
  | 0, linha :: linhas =>
      (TM2ProcuraCodigos.codigoLinha linha ++ .fimRegistro ::
        TM2ProcuraCodigos.codigoTabela linhas).tail
  | i + 1, _ :: linhas => restoSelecao i linhas
```

**def** `TGLExt.GuardaNoIndiceNaFita.bufferSelecao`

> O buffer deixado pela seleção é a primeira letra do registro atual, se houver.

```lean
def bufferSelecao : ℕ → List (List CircuitSym) → Option Sym
  | _, [] => none
  | 0, linha :: linhas =>
      (TM2ProcuraCodigos.codigoLinha linha ++ .fimRegistro ::
        TM2ProcuraCodigos.codigoTabela linhas).head?
  | i + 1, _ :: linhas => bufferSelecao i linhas
```

**def** `TGLExt.GuardaNoIndiceNaFita.passosSelecao`

> Custo exato da seleção, incluindo emissão e drenagem, até `limpa`.

```lean
def passosSelecao : ℕ → List (List CircuitSym) → ℕ
  | 0, _ => 4
  | i + 1, [] => i + 4
  | i + 1, linha :: linhas => 2 * linha.length + 2 + passosSelecao i linhas
```

**theorem** `TGLExt.GuardaNoIndiceNaFita.selecao_eval` (proof elided · prova elidida)

> A seleção termina com contadores vazios e com o resto e o bit especificados.

```lean
private theorem selecao_eval (segundo : Bool) (alvo : CircuitSym)
    (i : ℕ) (linhas : List (List CircuitSym)) (buffer : Option Sym) (teste : Bool) :
    (flip Option.bind (step (programa segundo alvo)))^[passosSelecao i linhas]
      (some (cfg segundo alvo .registro (TM2ProcuraCodigos.codigoTabela linhas) []
        (List.replicate i ()) buffer teste)) =
    some (cfg segundo alvo .limpa (restoSelecao i linhas) [bitSelecao alvo i linhas]
      [] (bufferSelecao i linhas)) := …
```

**theorem** `TGLExt.GuardaNoIndiceNaFita.limpa_eval` (proof elided · prova elidida)

> A limpeza consome o sufixo sem alterar a resposta ou os contadores vazios.

```lean
