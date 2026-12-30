import TGLExt.SinalFimPombos

set_option autoImplicit false

/-!
# Os três contadores seguintes na fita

Um seletor binário tipado é composto em árvore.  Se `a` representa `i+1<2^k` e
`b` representa `p+1<q`, os contadores são `a ? q : (b ? q : q+1)`,
`a ? p : (b ? p+1 : 0)` e `a ? i+1 : 0`.
-/

namespace TGLExt.ContadoresSeguintes

open StateTransition
open TGLExt.PonteCookLevin TGLExt.APonteAoTM2 TGLExt.AFronteiraNaLinguaClassica
open TGLExt.PomboBinarioNaFita TGLExt.OLacoDoPomboDadoOPasso
open TGLExt.SubtracaoUnaria TGLExt.SinalFimPombos
open CLRS.Chapter34.Turing.PolyBuilder

/-- Codec físico de um contador, com incremento opcional à esquerda. -/
def fitaContadorAjustado (campo : Fin 5) (incrementa : Bool) (s : EstadoPomboSerial) :
    List Simbolo :=
  ((if incrementa then [Simbolo.tick] else []) ++ projetaContadorPombo campo s) ++
    [Simbolo.sep]

/-- Valor tipado do contador ajustado. -/
def contadorAjustado (campo : Fin 5) (incrementa : Bool) (s : EstadoPomboSerial) : ℕ :=
  contadorPombo campo s + if incrementa then 1 else 0

/-- A fita ajustada codifica exatamente o valor ajustado. -/
theorem fitaContadorAjustado_eq (campo : Fin 5) (incrementa : Bool)
    (s : EstadoPomboSerial) :
    fitaContadorAjustado campo incrementa s =
      codificaContadorPombo (contadorAjustado campo incrementa s) := by
  cases incrementa <;>
    simp [fitaContadorAjustado, contadorAjustado, codificaContadorPombo,
      projetaContadorPombo, List.replicate_succ]

/-- TM2 do contador ajustado, com entrada no estado original. -/
noncomputable def contadorAjustado_computaEmTempoPolinomial (campo : Fin 5)
    (incrementa : Bool) : Turing.TM2ComputableInPolyTime codificaPomboSerial id
      (fun s => codificaContadorPombo (contadorAjustado campo incrementa s)) := by
  let KT := Classical.choice (a_constante_tem_maquina
    idFitaEstado_computaEmTempoPolinomial (if incrementa then [Simbolo.tick] else []))
  let KS := Classical.choice (a_constante_tem_maquina
    idFitaEstado_computaEmTempoPolinomial [Simbolo.sep])
  let TC := fixedPairSameInputConcat_computableInPolyTime
    simboloClausulaPar simboloClausulaDePar simboloClausulaDePar_par KT
    (projetaContadorPombo_computaEmTempoPolinomial campo)
  let E := fixedPairSameInputConcat_computableInPolyTime
    simboloClausulaPar simboloClausulaDePar simboloClausulaDePar_par TC KS
  exact trocaSaida E (fun s => fitaContadorAjustado_eq campo incrementa s)

/-- Escolha binária entre dois números naturais. -/
def selecionaContador (b : Bool) (m n : ℕ) : ℕ := if b then m else n

/-- Entrada tipada do seletor: sinal e dois contadores, cada um com `sep`. -/
def entradaEscolhaContador (x : Bool × ℕ × ℕ) : List Simbolo :=
  [sinal x.1] ++ codificaContadorPombo x.2.1 ++ codificaContadorPombo x.2.2

/-- Controle do seletor binário. -/
inductive EscolhaLabel : Type
  | inicio | copia | emite (s : Simbolo) | pula | drena | fim | invalido
  deriving DecidableEq, Fintype

/-- O ramo verdadeiro copia o primeiro contador; o falso pula o primeiro e copia o segundo. -/
def escolhaContadorProgram : Program Simbolo Simbolo where
  Label := EscolhaLabel
  main := .inicio
  op
    | .inicio => .popInput .invalido (fun s => if s = Simbolo.um then .copia else .pula)
    | .copia => .popInput .invalido (fun s => .emite s)
    | .emite s => .pushOutput s (if s = Simbolo.sep then .drena else .copia)
    | .pula => .popInput .invalido (fun s => if s = Simbolo.sep then .copia else .pula)
    | .drena => .popInput .fim (fun _ => .drena)
    | .fim => .halt
    | .invalido => .halt

/-- Configuração sem recursos auxiliares. -/
def escolhaContadorCfg (rotulo : EscolhaLabel) (entrada saida : List Simbolo)
    (buffer : Option Simbolo := none) : BuilderCfg escolhaContadorProgram :=
  { initialCfg escolhaContadorProgram entrada with
    label := some rotulo
    buffer₁ := buffer
    output := saida }

private theorem escolhaContador_compor {α : Type} (F : Option α → Option α)
    {n m : ℕ} {x y z : Option α}
    (hxy : F^[n] x = y) (hyz : F^[m] y = z) : F^[m + n] x = z := by
  rw [Function.iterate_add_apply, hxy, hyz]

/-- Cópia reversa de um contador inteiro, incluindo seu separador. -/
private theorem escolha_copiaContador_eval (n : ℕ) (rest saida : List Simbolo)
    (buffer : Option Simbolo) :
    (flip Option.bind (step escolhaContadorProgram))^[2 * n + 2]
      (some (escolhaContadorCfg .copia (codificaContadorPombo n ++ rest) saida buffer)) =
      some (escolhaContadorCfg .drena rest
        ((codificaContadorPombo n).reverse ++ saida) (some Simbolo.sep)) := by
  induction n generalizing saida buffer with
  | zero => rfl
  | succ n ih =>
      rw [show 2 * (n + 1) + 2 = (2 * n + 2) + 2 by omega]
      have h2 : (flip Option.bind (step escolhaContadorProgram))^[2]
          (some (escolhaContadorCfg .copia (codificaContadorPombo (n + 1) ++ rest)
            saida buffer)) =
          some (escolhaContadorCfg .copia (codificaContadorPombo n ++ rest)
            (Simbolo.tick :: saida) (some Simbolo.tick)) := by
        simp [codificaContadorPombo, List.replicate_succ, List.append_assoc,
          escolhaContadorCfg, escolhaContadorProgram, initialCfg, step, stepOp, flip]
      have h := escolhaContador_compor (flip Option.bind (step escolhaContadorProgram))
        h2 (ih (Simbolo.tick :: saida) (some Simbolo.tick))
      simpa [codificaContadorPombo, List.replicate_succ, List.reverse_cons,
        List.append_assoc] using h

/-- Descarte de um contador inteiro antes de copiar a alternativa. -/
private theorem escolha_pulaContador_eval (n : ℕ) (rest saida : List Simbolo)
    (buffer : Option Simbolo) :
    (flip Option.bind (step escolhaContadorProgram))^[n + 1]
      (some (escolhaContadorCfg .pula (codificaContadorPombo n ++ rest) saida buffer)) =
      some (escolhaContadorCfg .copia rest saida (some Simbolo.sep)) := by
  induction n generalizing buffer with
  | zero => rfl
  | succ n ih =>
      rw [show n + 1 + 1 = (n + 1) + 1 by omega]
      have h1 : (flip Option.bind (step escolhaContadorProgram))^[1]
          (some (escolhaContadorCfg .pula (codificaContadorPombo (n + 1) ++ rest)
            saida buffer)) =
          some (escolhaContadorCfg .pula (codificaContadorPombo n ++ rest)
            saida (some Simbolo.tick)) := by
        simp [codificaContadorPombo, List.replicate_succ, List.append_assoc,
          escolhaContadorCfg, escolhaContadorProgram, initialCfg, step, stepOp, flip]
      exact escolhaContador_compor (flip Option.bind (step escolhaContadorProgram))
        h1 (ih (some Simbolo.tick))

/-- Drenagem do contador não escolhido. -/
private theorem escolha_drena_eval (entrada saida : List Simbolo) (buffer : Option Simbolo) :
    (flip Option.bind (step escolhaContadorProgram))^[entrada.length + 1]
      (some (escolhaContadorCfg .drena entrada saida buffer)) =
      some (escolhaContadorCfg .fim [] saida none) := by
  induction entrada generalizing buffer with
  | nil => rfl
  | cons a entrada ih =>
      rw [List.length_cons, show entrada.length + 1 + 1 =
        (entrada.length + 1) + 1 by omega]
      have h1 : (flip Option.bind (step escolhaContadorProgram))^[1]
          (some (escolhaContadorCfg .drena (a :: entrada) saida buffer)) =
          some (escolhaContadorCfg .drena entrada saida (some a)) := by rfl
      exact escolhaContador_compor (flip Option.bind (step escolhaContadorProgram))
        h1 (ih (some a))

/-- Relógio exato da seleção reversa. -/
def escolhaContadorSteps (x : Bool × ℕ × ℕ) : ℕ :=
  if x.1 then 2 * x.2.1 + x.2.2 + 6 else x.2.1 + 2 * x.2.2 + 6

/-- Execução do seletor para toda entrada tipada. -/
def escolhaContadorReversa_run (x : Bool × ℕ × ℕ) :
    EvalsToInTime (step escolhaContadorProgram)
      (initialCfg escolhaContadorProgram (entradaEscolhaContador x))
      (some (haltCfg escolhaContadorProgram
        (codificaContadorPombo (selecionaContador x.1 x.2.1 x.2.2)).reverse))
      (escolhaContadorSteps x) := by
  rcases x with ⟨b, m, n⟩
  cases b with
  | true =>
      have hI : (flip Option.bind (step escolhaContadorProgram))^[1]
          (some (initialCfg escolhaContadorProgram
            (entradaEscolhaContador (true, m, n)))) =
          some (escolhaContadorCfg .copia
            (codificaContadorPombo m ++ codificaContadorPombo n) [] (some Simbolo.um)) := by rfl
      have hC := escolha_copiaContador_eval m (codificaContadorPombo n) [] (some Simbolo.um)
      simp only [List.append_nil] at hC
      have hD := escolha_drena_eval (codificaContadorPombo n)
        (codificaContadorPombo m).reverse (some Simbolo.sep)
      have hZ : (flip Option.bind (step escolhaContadorProgram))^[1]
          (some (escolhaContadorCfg .fim [] (codificaContadorPombo m).reverse none)) =
          some (haltCfg escolhaContadorProgram (codificaContadorPombo m).reverse) := by rfl
      have h := escolhaContador_compor (flip Option.bind (step escolhaContadorProgram))
        (escolhaContador_compor (flip Option.bind (step escolhaContadorProgram))
          (escolhaContador_compor (flip Option.bind (step escolhaContadorProgram)) hI hC) hD) hZ
      have hclock : 1 + ((codificaContadorPombo n).length + 1 + (2 * m + 2 + 1)) =
          2 * m + n + 6 := by
        simp [codificaContadorPombo]
        omega
      rw [hclock] at h
      exact ⟨⟨2 * m + n + 6, h⟩, le_rfl⟩
  | false =>
      have hI : (flip Option.bind (step escolhaContadorProgram))^[1]
          (some (initialCfg escolhaContadorProgram
            (entradaEscolhaContador (false, m, n)))) =
          some (escolhaContadorCfg .pula
            (codificaContadorPombo m ++ codificaContadorPombo n) [] (some Simbolo.zero)) := by rfl
      have hP := escolha_pulaContador_eval m (codificaContadorPombo n) [] (some Simbolo.zero)
      have hC := escolha_copiaContador_eval n [] [] (some Simbolo.sep)
      simp only [List.append_nil] at hC
      have hD := escolha_drena_eval [] (codificaContadorPombo n).reverse (some Simbolo.sep)
      have hZ : (flip Option.bind (step escolhaContadorProgram))^[1]
          (some (escolhaContadorCfg .fim [] (codificaContadorPombo n).reverse none)) =
          some (haltCfg escolhaContadorProgram (codificaContadorPombo n).reverse) := by rfl
      have h := escolhaContador_compor (flip Option.bind (step escolhaContadorProgram))
        (escolhaContador_compor (flip Option.bind (step escolhaContadorProgram))
          (escolhaContador_compor (flip Option.bind (step escolhaContadorProgram))
            (escolhaContador_compor (flip Option.bind (step escolhaContadorProgram)) hI hP) hC) hD) hZ
      have hclock : 1 + (([] : List Simbolo).length + 1 + (2 * n + 2 + (m + 1 + 1))) =
          m + 2 * n + 6 := by
        simp only [List.length_nil]
        omega
      rw [hclock] at h
      exact ⟨⟨m + 2 * n + 6, h⟩, le_rfl⟩

/-- Cota linear do seletor no tamanho de sua entrada tipada. -/
theorem escolhaContadorSteps_le (x : Bool × ℕ × ℕ) :
    escolhaContadorSteps x ≤ 2 * (entradaEscolhaContador x).length := by
  rcases x with ⟨b, m, n⟩
  cases b <;>
    simp [escolhaContadorSteps, entradaEscolhaContador, codificaContadorPombo,
      List.length_append] <;> omega

/-- Seletor binário polinomial, antes da reversão. -/
noncomputable def escolhaContadorReversa_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime entradaEscolhaContador id
      (fun x => (codificaContadorPombo (selecionaContador x.1 x.2.1 x.2.2)).reverse) := by
  let tempo : Polynomial ℕ := 2 * Polynomial.X
  refine
    { tm := compile escolhaContadorProgram
      inputAlphabet := Equiv.refl _
      outputAlphabet := Equiv.refl _
      time := tempo
      outputsFun := ?_ }
  intro x
  have h := compile_evalsToInTime escolhaContadorProgram (escolhaContadorReversa_run x)
  simp only [compile, Equiv.refl, List.map_id]
  have hcompiled : Turing.TM2OutputsInTime (compile escolhaContadorProgram)
      (entradaEscolhaContador x)
      (some (codificaContadorPombo (selecionaContador x.1 x.2.1 x.2.2)).reverse)
      (escolhaContadorSteps x) := by
    unfold Turing.TM2OutputsInTime
    simp only [Option.map_some]
    rw [← encodeCfg_initialCfg, ← encodeCfg_haltCfg]
    exact h
  refine ⟨hcompiled.toEvalsTo, hcompiled.steps_le_m.trans ?_⟩
  simpa [tempo, Polynomial.eval_mul, Polynomial.eval_ofNat, Polynomial.eval_X] using
    escolhaContadorSteps_le x

/-- Seletor binário em ordem canônica. -/
noncomputable def escolhaContador_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime entradaEscolhaContador id
      (fun x => codificaContadorPombo (selecionaContador x.1 x.2.1 x.2.2)) := by
  let composed := Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch
    escolhaContadorReversa_computaEmTempoPolinomial
    (reverse_computableInPolyTime (Γ := Simbolo))
  let M := Classical.choice composed
  refine
    { tm := M.tm
      inputAlphabet := M.inputAlphabet
      outputAlphabet := M.outputAlphabet
      time := M.time
      outputsFun := ?_ }
  intro x
  have h := M.outputsFun x
  simpa [Function.comp_def] using h

/-- Dadas as máquinas do sinal e das duas alternativas, a escolha sobre a mesma entrada. -/
noncomputable def compSelecaoContador {α : Type} {ea : α → List Simbolo}
    (a : α → Bool) (m n : α → ℕ)
    (A : Turing.TM2ComputableInPolyTime ea id (fun x => [sinal (a x)]))
    (M : Turing.TM2ComputableInPolyTime ea id (fun x => codificaContadorPombo (m x)))
    (N : Turing.TM2ComputableInPolyTime ea id (fun x => codificaContadorPombo (n x))) :
    Turing.TM2ComputableInPolyTime ea id
      (fun x => codificaContadorPombo (selecionaContador (a x) (m x) (n x))) := by
  let AM := fixedPairSameInputConcat_computableInPolyTime
    simboloClausulaPar simboloClausulaDePar simboloClausulaDePar_par A M
  let AMN := fixedPairSameInputConcat_computableInPolyTime
    simboloClausulaPar simboloClausulaDePar simboloClausulaDePar_par AM N
  let E : Turing.TM2ComputableInPolyTime ea entradaEscolhaContador
      (fun x => (a x, m x, n x)) := by
    refine
      { tm := AMN.tm
        inputAlphabet := AMN.inputAlphabet
        outputAlphabet := AMN.outputAlphabet
        time := AMN.time
        outputsFun := ?_ }
    intro x
    exact AMN.outputsFun x
  exact Classical.choice (Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch E
    escolhaContador_computaEmTempoPolinomial)

/-- Primeiro sinal: `i+1 < 2^k`. -/
def sinalA (s : EstadoPomboSerial) : Bool := decide (s.i + 1 < 2 ^ s.k)

/-- Segundo sinal: `p+1 < q`. -/
def sinalB (s : EstadoPomboSerial) : Bool := decide (s.p + 1 < s.q)

/-- Estado auxiliar para obter `2^k ≤ i+1` pela disponibilidade já compilada. -/
def estadoAuxiliarI (s : EstadoPomboSerial) : EstadoPomboSerial :=
  ⟨s.i + 1, s.k, 0, 0, 0, [], .andando⟩

/-- Fita do estado auxiliar de `i+1`. -/
def fitaEstadoAuxiliarI (s : EstadoPomboSerial) : List Simbolo :=
  ((codificaContadorPombo (contadorAjustado 4 true s) ++
    codificaContadorPombo (contadorAjustado 1 false s))) ++ palavraFixaAuxiliar

/-- O codec do estado auxiliar tem exatamente a fita montada. -/
theorem fita_estadoAuxiliarI (s : EstadoPomboSerial) :
    fitaEstadoAuxiliarI s = codificaPomboSerial (estadoAuxiliarI s) := by
  simp [fitaEstadoAuxiliarI, estadoAuxiliarI, contadorAjustado, codificaPomboSerial,
    codificaContadorPombo, codificaSoFormula, codificaEntrada, codificaFormula,
    codificaBits, codificaStatusPombo, contadorPombo, contadoresPomboSerial,
    palavraFixaAuxiliar, List.append_assoc]

/-- Negação local de um sinal `zero/um`. -/
def negaSinalBody : LoopBody Simbolo Simbolo where
  emit s := [if s = Simbolo.um then Simbolo.zero else Simbolo.um]
  cost _ := 1
  emit_length_le_cost _ := by simp

/-- Negação de uma palavra de sinais. -/
def negaSinal (w : List Simbolo) : List Simbolo := w.flatMap negaSinalBody.emit

/-- A disponibilidade negada do estado auxiliar é exatamente o sinal `a`. -/
theorem negaSinal_estadoAuxiliarI (s : EstadoPomboSerial) :
    negaSinal (disponibilidadePombo (estadoAuxiliarI s)) = [sinal (sinalA s)] := by
  rw [disponibilidadePombo_eq_sinal]
  by_cases h : 2 ^ s.k ≤ s.i + 1
  · have hn : ¬ s.i + 1 < 2 ^ s.k := by omega
    simp [negaSinal, negaSinalBody, sinalA, estadoAuxiliarI, sinal, h, hn]
  · have hn : s.i + 1 < 2 ^ s.k := by omega
    simp [negaSinal, negaSinalBody, sinalA, estadoAuxiliarI, sinal, h, hn]

/-- Máquina do estado auxiliar de `i+1`. -/
noncomputable def estadoAuxiliarI_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime codificaPomboSerial codificaPomboSerial estadoAuxiliarI := by
  let CI := contadorAjustado_computaEmTempoPolinomial 4 true
  let CK := contadorAjustado_computaEmTempoPolinomial 1 false
  let KR := Classical.choice (a_constante_tem_maquina
    idFitaEstado_computaEmTempoPolinomial palavraFixaAuxiliar)
  let CIK := fixedPairSameInputConcat_computableInPolyTime
    simboloClausulaPar simboloClausulaDePar simboloClausulaDePar_par CI CK
  let E := fixedPairSameInputConcat_computableInPolyTime
    simboloClausulaPar simboloClausulaDePar simboloClausulaDePar_par CIK KR
  let M : Turing.TM2ComputableInPolyTime codificaPomboSerial id fitaEstadoAuxiliarI := E
  refine
    { tm := M.tm
      inputAlphabet := M.inputAlphabet
      outputAlphabet := M.outputAlphabet
      time := M.time
      outputsFun := ?_ }
  intro s
  have h := M.outputsFun s
  rw [fita_estadoAuxiliarI] at h
  exact h

/-- Máquina do sinal `a`, por disponibilidade e negação local. -/
noncomputable def sinalA_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime codificaPomboSerial id (fun s => [sinal (sinalA s)]) := by
  let C0 := Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch
    estadoAuxiliarI_computaEmTempoPolinomial disponibilidadePombo_computaEmTempoPolinomial
  let C1 := Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch (Classical.choice C0)
    (boundedLoop_computableInPolyTime negaSinalBody)
  let C := Classical.choice C1
  exact trocaSaida C (fun s => by
    simp only [Function.comp_apply, id_eq]
    exact negaSinal_estadoAuxiliarI s)

/-- Entrada da subtração `q-(p+1)`: o contador `p+1` já fornece o `sep`. -/
def entradaSinalB (s : EstadoPomboSerial) : List Simbolo :=
  codificaContadorPombo (contadorAjustado 3 true s) ++ projetaContadorPombo 2 s

/-- A subtração usada pelo segundo sinal. -/
theorem subtraiUnaria_entradaSinalB (s : EstadoPomboSerial) :
    subtraiUnaria (entradaSinalB s) =
      List.replicate (s.q - (s.p + 1)) Simbolo.tick := by
  simpa [entradaSinalB, contadorAjustado, codificaContadorPombo, projetaContadorPombo,
    contadorPombo, contadoresPomboSerial, List.append_assoc] using
      subtraiUnaria_canonica (s.p + 1) s.q

/-- Não vacuidade de `q-(p+1)` equivale a `p+1<q`. -/
theorem detectorSinalB (s : EstadoPomboSerial) :
    primeiroSinal (fun _ : Simbolo => true) Simbolo.zero
      (List.replicate (s.q - (s.p + 1)) Simbolo.tick) = [sinal (sinalB s)] := by
  cases hd : s.q - (s.p + 1) with
  | zero =>
      have h : ¬ s.p + 1 < s.q := by omega
      simp [primeiroSinal, sinal, sinalB, h]
  | succ d =>
      have h : s.p + 1 < s.q := by omega
      simp [primeiroSinal, sinal, sinalB, h, List.replicate_succ]

/-- Máquina do sinal `b`, pela subtração comum e seu detector de não vacuidade. -/
noncomputable def sinalB_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime codificaPomboSerial id (fun s => [sinal (sinalB s)]) := by
  let CP := contadorAjustado_computaEmTempoPolinomial 3 true
  let E := fixedPairSameInputConcat_computableInPolyTime
    simboloClausulaPar simboloClausulaDePar simboloClausulaDePar_par CP
    (projetaContadorPombo_computaEmTempoPolinomial 2)
  let C0 := Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch E
    subtraiUnaria_computaEmTempoPolinomial
  let C1 := Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch (Classical.choice C0)
    (primeiroSinal_computaEmTempoPolinomial (fun _ : Simbolo => true) Simbolo.zero)
  let C := Classical.choice C1
  exact trocaSaida C (fun s => by
    simp only [Function.comp_apply, id_eq]
    change primeiroSinal (fun _ : Simbolo => true) Simbolo.zero
      (subtraiUnaria (entradaSinalB s)) = [sinal (sinalB s)]
    rw [subtraiUnaria_entradaSinalB]
    exact detectorSinalB s)

/-- Palavra do primeiro contador seguinte. -/
def contadorQSeguinte (s : EstadoPomboSerial) : List Simbolo :=
  codificaContadorPombo (selecionaContador (sinalA s) (contadorAjustado 2 false s)
    (selecionaContador (sinalB s) (contadorAjustado 2 false s) (contadorAjustado 2 true s)))

/-- Palavra do segundo contador seguinte. -/
def contadorPSeguinte (s : EstadoPomboSerial) : List Simbolo :=
  codificaContadorPombo (selecionaContador (sinalA s) (contadorAjustado 3 false s)
    (selecionaContador (sinalB s) (contadorAjustado 3 true s) 0))

/-- Palavra do terceiro contador seguinte. -/
def contadorISeguinte (s : EstadoPomboSerial) : List Simbolo :=
  codificaContadorPombo (selecionaContador (sinalA s) (contadorAjustado 4 true s) 0)

/-- TM2 do primeiro contador seguinte. -/
noncomputable def contadorQSeguinte_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime codificaPomboSerial id contadorQSeguinte := by
  let K0 := contadorAjustado_computaEmTempoPolinomial 2 false
  let K1 := contadorAjustado_computaEmTempoPolinomial 2 true
  let I := compSelecaoContador sinalB (contadorAjustado 2 false) (contadorAjustado 2 true)
    sinalB_computaEmTempoPolinomial K0 K1
  exact compSelecaoContador sinalA (contadorAjustado 2 false)
    (fun s => selecionaContador (sinalB s) (contadorAjustado 2 false s)
      (contadorAjustado 2 true s)) sinalA_computaEmTempoPolinomial K0 I

/-- TM2 do segundo contador seguinte. -/
noncomputable def contadorPSeguinte_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime codificaPomboSerial id contadorPSeguinte := by
  let K0 := contadorAjustado_computaEmTempoPolinomial 3 false
  let K1 := contadorAjustado_computaEmTempoPolinomial 3 true
  let Z := Classical.choice (a_constante_tem_maquina
    idFitaEstado_computaEmTempoPolinomial [Simbolo.sep])
  let I := compSelecaoContador sinalB (contadorAjustado 3 true) (fun _ => 0)
    sinalB_computaEmTempoPolinomial K1 Z
  exact compSelecaoContador sinalA (contadorAjustado 3 false)
    (fun s => selecionaContador (sinalB s) (contadorAjustado 3 true s) 0)
    sinalA_computaEmTempoPolinomial K0 I

/-- TM2 do terceiro contador seguinte. -/
noncomputable def contadorISeguinte_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime codificaPomboSerial id contadorISeguinte := by
  let K := contadorAjustado_computaEmTempoPolinomial 4 true
  let Z := Classical.choice (a_constante_tem_maquina
    idFitaEstado_computaEmTempoPolinomial [Simbolo.sep])
  exact compSelecaoContador sinalA (contadorAjustado 4 true) (fun _ => 0)
    sinalA_computaEmTempoPolinomial K Z

/-- A montagem dos três contadores é literalmente `contadoresSeguintes`. -/
theorem contadoresSeguintes_eq_montagem (s : EstadoPomboSerial) :
    ((contadorQSeguinte s ++ contadorPSeguinte s) ++ contadorISeguinte s) =
      TGLExt.OLacoDoPomboDadoOPasso.contadoresSeguintes s := by
  by_cases ha : s.i + 1 < 2 ^ s.k <;> by_cases hb : s.p + 1 < s.q <;>
    simp [contadorQSeguinte, contadorPSeguinte, contadorISeguinte, sinalA, sinalB,
      selecionaContador, contadorAjustado, contadoresSeguintes, proximoEstadoPomboNumerico,
      contadorPombo, contadoresPomboSerial, ha, hb, List.append_assoc]

/-- TM2 de tempo polinomial de `codificaPomboSerial s` a `contadoresSeguintes s`: os três
contadores de `proximoEstadoPomboNumerico`. -/
noncomputable def contadoresSeguintes_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime codificaPomboSerial id
      TGLExt.OLacoDoPomboDadoOPasso.contadoresSeguintes := by
  let QP := fixedPairSameInputConcat_computableInPolyTime
    simboloClausulaPar simboloClausulaDePar simboloClausulaDePar_par
    contadorQSeguinte_computaEmTempoPolinomial contadorPSeguinte_computaEmTempoPolinomial
  let QPI := fixedPairSameInputConcat_computableInPolyTime
    simboloClausulaPar simboloClausulaDePar simboloClausulaDePar_par QP
    contadorISeguinte_computaEmTempoPolinomial
  exact trocaSaida QPI contadoresSeguintes_eq_montagem

end TGLExt.ContadoresSeguintes
