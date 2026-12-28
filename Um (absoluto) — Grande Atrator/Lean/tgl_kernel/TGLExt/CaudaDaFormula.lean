import TGLExt.OLacoDoPomboDadoOPasso

set_option autoImplicit false

/-!
# A cauda da fórmula na fita

`corta` leva a fita `codificaSoFormula f` a `codificaSoFormula f.tail` (`corta_codificaSoFormula`):
uma palavra iniciada por `fimF` é copiada; nas outras, descarta-se até o primeiro `fimC`,
inclusive, e copia-se o sufixo. A máquina direta devolve a palavra reversa em no máximo
`2·|entrada| + 2` passos (`cortaSteps_le`), e a composição com a inversão dá `corta` em tempo
polinomial (`corta_computaEmTempoPolinomial`). Com a projeção da fórmula do estado, é a TM2 de
tempo polinomial `codificaPomboSerial s ↦ codificaSoFormula s.resto.tail`
(`caudaDaFormula_computaEmTempoPolinomial`).
-/

namespace TGLExt.CaudaDaFormula

open StateTransition
open TGLExt.PonteCookLevin TGLExt.APonteAoTM2 TGLExt.AFronteiraNaLinguaClassica
open TGLExt.PomboBinarioNaFita TGLExt.OLacoDoPomboDadoOPasso
open CLRS.Chapter34.Turing.PolyBuilder

/-- Sufixo posterior ao primeiro `fimC`; sem terminador, o resultado é vazio. -/
def depoisDoFimC : List Simbolo → List Simbolo
  | [] => []
  | .fimC :: rest => rest
  | _ :: rest => depoisDoFimC rest

/-- Corte total da primeira cláusula, preservando uma entrada iniciada por `fimF`. -/
def corta : List Simbolo → List Simbolo
  | [] => []
  | .fimF :: rest => .fimF :: rest
  | .fimC :: rest => rest
  | _ :: rest => depoisDoFimC rest

/-- Controle finito do corte; não há dados variáveis no controle. -/
inductive CortaLabel : Type
  | inicio | emiteFimF | descarta | copia | emite (s : Simbolo) | fim
  deriving DecidableEq, Fintype

/-- Programa reverso: descarte custa um passo por símbolo e cópia custa dois. -/
def cortaProgram : Program Simbolo Simbolo where
  Label := CortaLabel
  main := .inicio
  op
    | .inicio => .popInput .fim fun
        | .fimF => .emiteFimF
        | .fimC => .copia
        | _ => .descarta
    | .emiteFimF => .pushOutput .fimF .copia
    | .descarta => .popInput .fim fun
        | .fimC => .copia
        | _ => .descarta
    | .copia => .popInput .fim (fun s => .emite s)
    | .emite s => .pushOutput s .copia
    | .fim => .halt

/-- Configuração sem trabalho nem contadores auxiliares. -/
def cortaCfg (rotulo : CortaLabel) (entrada saida : List Simbolo)
    (buffer : Option Simbolo := none) : BuilderCfg cortaProgram :=
  { initialCfg cortaProgram entrada with
    label := some rotulo
    buffer₁ := buffer
    output := saida }

private theorem corta_compor {α : Type} (F : Option α → Option α)
    {n m : ℕ} {x y z : Option α}
    (hxy : F^[n] x = y) (hyz : F^[m] y = z) : F^[m + n] x = z := by
  rw [Function.iterate_add_apply, hxy, hyz]

/-- Cópia reversa de um sufixo, terminando com entrada e buffer limpos. -/
private theorem corta_copia_eval (entrada saida : List Simbolo) (buffer : Option Simbolo) :
    (flip Option.bind (step cortaProgram))^[2 * entrada.length + 1]
      (some (cortaCfg .copia entrada saida buffer)) =
      some (cortaCfg .fim [] (entrada.reverse ++ saida) none) := by
  induction entrada generalizing saida buffer with
  | nil => rfl
  | cons a entrada ih =>
      rw [List.length_cons, show 2 * (entrada.length + 1) + 1 =
        (2 * entrada.length + 1) + 2 by omega]
      have h2 : (flip Option.bind (step cortaProgram))^[2]
          (some (cortaCfg .copia (a :: entrada) saida buffer)) =
          some (cortaCfg .copia entrada (a :: saida) (some a)) := by rfl
      have h := corta_compor (flip Option.bind (step cortaProgram))
        h2 (ih (a :: saida) (some a))
      simpa [List.reverse_cons, List.append_assoc] using h

/-- Passos da drenagem até `fimC`, incluindo cópia, limpeza e parada. -/
def depoisDoFimCSteps : List Simbolo → ℕ
  | [] => 2
  | .fimC :: rest => 2 * rest.length + 3
  | _ :: rest => depoisDoFimCSteps rest + 1

/-- Execução da drenagem em qualquer palavra, mesmo sem `fimC`. -/
def depoisDoFimC_run (entrada saida : List Simbolo) (buffer : Option Simbolo) :
    EvalsToInTime (step cortaProgram)
      (cortaCfg .descarta entrada saida buffer)
      (some (haltCfg cortaProgram ((depoisDoFimC entrada).reverse ++ saida)))
      (depoisDoFimCSteps entrada) := by
  induction entrada generalizing saida buffer with
  | nil => exact ⟨⟨2, by rfl⟩, le_rfl⟩
  | cons a rest ih =>
      by_cases ha : a = Simbolo.fimC
      · subst a
        have h1 : (flip Option.bind (step cortaProgram))^[1]
            (some (cortaCfg .descarta (Simbolo.fimC :: rest) saida buffer)) =
            some (cortaCfg .copia rest saida (some Simbolo.fimC)) := by rfl
        have hC := corta_copia_eval rest saida (some Simbolo.fimC)
        have hZ : (flip Option.bind (step cortaProgram))^[1]
            (some (cortaCfg .fim [] (rest.reverse ++ saida) none)) =
            some (haltCfg cortaProgram (rest.reverse ++ saida)) := by rfl
        have h := corta_compor (flip Option.bind (step cortaProgram))
          (corta_compor (flip Option.bind (step cortaProgram)) h1 hC) hZ
        have hclock : 1 + (2 * rest.length + 1 + 1) = 2 * rest.length + 3 := by omega
        rw [hclock] at h
        refine ⟨⟨2 * rest.length + 3, ?_⟩, le_rfl⟩
        simpa [depoisDoFimC] using h
      · have h1 : (flip Option.bind (step cortaProgram))^[1]
            (some (cortaCfg .descarta (a :: rest) saida buffer)) =
            some (cortaCfg .descarta rest saida (some a)) := by
          simp [cortaCfg, cortaProgram, initialCfg, step, stepOp, flip]
        have h1E : EvalsToInTime (step cortaProgram)
            (cortaCfg .descarta (a :: rest) saida buffer)
            (some (cortaCfg .descarta rest saida (some a))) 1 := ⟨⟨1, h1⟩, le_rfl⟩
        have hout : depoisDoFimC (a :: rest) = depoisDoFimC rest := by
          cases a <;> simp_all [depoisDoFimC]
        have hsteps : depoisDoFimCSteps (a :: rest) = depoisDoFimCSteps rest + 1 := by
          cases a <;> simp_all [depoisDoFimCSteps]
        rw [hout, hsteps]
        exact EvalsToInTime.trans (step cortaProgram) _ _ _ _ _ h1E (ih saida (some a))

/-- Passos exatos do corte reverso em toda palavra. -/
def cortaSteps : List Simbolo → ℕ
  | [] => 2
  | .fimF :: rest => 2 * rest.length + 4
  | .fimC :: rest => 2 * rest.length + 3
  | _ :: rest => depoisDoFimCSteps rest + 1

/-- Execução completa do corte, com saída reversa e recursos limpos. -/
def cortaReversa_run (entrada : List Simbolo) :
    EvalsToInTime (step cortaProgram)
      (initialCfg cortaProgram entrada)
      (some (haltCfg cortaProgram (corta entrada).reverse))
      (cortaSteps entrada) := by
  cases entrada with
  | nil => exact ⟨⟨2, by rfl⟩, le_rfl⟩
  | cons a rest =>
      by_cases haF : a = Simbolo.fimF
      · subst a
        have h2 : (flip Option.bind (step cortaProgram))^[2]
            (some (initialCfg cortaProgram (Simbolo.fimF :: rest))) =
            some (cortaCfg .copia rest [Simbolo.fimF] (some Simbolo.fimF)) := by rfl
        have hC := corta_copia_eval rest [Simbolo.fimF] (some Simbolo.fimF)
        have hZ : (flip Option.bind (step cortaProgram))^[1]
            (some (cortaCfg .fim [] (rest.reverse ++ [Simbolo.fimF]) none)) =
            some (haltCfg cortaProgram (rest.reverse ++ [Simbolo.fimF])) := by rfl
        have h := corta_compor (flip Option.bind (step cortaProgram))
          (corta_compor (flip Option.bind (step cortaProgram)) h2 hC) hZ
        have hclock : 1 + (2 * rest.length + 1 + 2) = 2 * rest.length + 4 := by omega
        rw [hclock] at h
        refine ⟨⟨2 * rest.length + 4, ?_⟩, le_rfl⟩
        simpa [corta] using h
      · by_cases haC : a = Simbolo.fimC
        · subst a
          have h1 : (flip Option.bind (step cortaProgram))^[1]
              (some (initialCfg cortaProgram (Simbolo.fimC :: rest))) =
              some (cortaCfg .copia rest [] (some Simbolo.fimC)) := by rfl
          have hC := corta_copia_eval rest [] (some Simbolo.fimC)
          simp only [List.append_nil] at hC
          have hZ : (flip Option.bind (step cortaProgram))^[1]
              (some (cortaCfg .fim [] rest.reverse none)) =
              some (haltCfg cortaProgram rest.reverse) := by rfl
          have h := corta_compor (flip Option.bind (step cortaProgram))
            (corta_compor (flip Option.bind (step cortaProgram)) h1 hC) hZ
          have hclock : 1 + (2 * rest.length + 1 + 1) = 2 * rest.length + 3 := by omega
          rw [hclock] at h
          refine ⟨⟨2 * rest.length + 3, ?_⟩, le_rfl⟩
          simpa [corta] using h
        · have h1 : (flip Option.bind (step cortaProgram))^[1]
              (some (initialCfg cortaProgram (a :: rest))) =
              some (cortaCfg .descarta rest [] (some a)) := by
            simp [cortaCfg, cortaProgram, initialCfg, step, stepOp, flip]
          have h1E : EvalsToInTime (step cortaProgram)
              (initialCfg cortaProgram (a :: rest))
              (some (cortaCfg .descarta rest [] (some a))) 1 := ⟨⟨1, h1⟩, le_rfl⟩
          have h := EvalsToInTime.trans (step cortaProgram) _ _ _ _ _
            h1E (depoisDoFimC_run rest [] (some a))
          have hsteps : cortaSteps (a :: rest) = depoisDoFimCSteps rest + 1 := by
            cases a <;> simp_all [cortaSteps]
          rw [hsteps]
          simpa [corta] using h

/-- Cota linear da drenagem. -/
theorem depoisDoFimCSteps_le (entrada : List Simbolo) :
    depoisDoFimCSteps entrada ≤ 2 * entrada.length + 2 := by
  induction entrada with
  | nil => simp [depoisDoFimCSteps]
  | cons a rest ih =>
      by_cases ha : a = Simbolo.fimC
      · subst a
        simp [depoisDoFimCSteps]
      · simp only [depoisDoFimCSteps, List.length_cons]
        omega

/-- Cota linear uniforme do corte em qualquer palavra. -/
theorem cortaSteps_le (entrada : List Simbolo) :
    cortaSteps entrada ≤ 2 * entrada.length + 2 := by
  cases entrada with
  | nil => simp [cortaSteps]
  | cons a rest =>
      by_cases haF : a = Simbolo.fimF
      · subst a
        simp [cortaSteps]
        omega
      · by_cases haC : a = Simbolo.fimC
        · subst a
          simp [cortaSteps]
        · have h := depoisDoFimCSteps_le rest
          simp only [cortaSteps, List.length_cons]
          omega

/-- O corpo de uma cláusula não contém `fimC`. -/
theorem fimC_fora_do_corpo (C : List (ℕ × Bool)) :
    Simbolo.fimC ∉ C.flatMap codificaLiteral := by
  induction C with
  | nil => simp
  | cons p C ih =>
      rcases p with ⟨i, b⟩
      cases b <;> simp [codificaLiteral] at ih ⊢

/-- O corpo de uma cláusula não contém `fimF`. -/
theorem fimF_fora_do_corpo (C : List (ℕ × Bool)) :
    Simbolo.fimF ∉ C.flatMap codificaLiteral := by
  induction C with
  | nil => simp
  | cons p C ih =>
      rcases p with ⟨i, b⟩
      cases b <;> simp [codificaLiteral] at ih ⊢

/-- Drenagem de um corpo sem terminadores, seguida do primeiro `fimC`. -/
theorem depoisDoFimC_corpo (xs rest : List Simbolo) (h : Simbolo.fimC ∉ xs) :
    depoisDoFimC (xs ++ Simbolo.fimC :: rest) = rest := by
  induction xs with
  | nil => rfl
  | cons a xs ih =>
      have ha : a ≠ Simbolo.fimC := by
        intro ha
        apply h
        simp [ha]
      have htail : Simbolo.fimC ∉ xs := by
        intro hmem
        apply h
        simp [hmem]
      simp [depoisDoFimC, ih htail]

/-- Corte de um corpo sem terminadores, incluindo os casos de corpo vazio. -/
theorem corta_corpo (xs rest : List Simbolo)
    (hC : Simbolo.fimC ∉ xs) (hF : Simbolo.fimF ∉ xs) :
    corta (xs ++ Simbolo.fimC :: rest) = rest := by
  cases xs with
  | nil => rfl
  | cons a xs =>
      have haC : a ≠ Simbolo.fimC := by
        intro ha
        apply hC
        simp [ha]
      have haF : a ≠ Simbolo.fimF := by
        intro ha
        apply hF
        simp [ha]
      have htail : Simbolo.fimC ∉ xs := by
        intro hmem
        apply hC
        simp [hmem]
      simpa [corta, haF, haC] using depoisDoFimC_corpo xs rest htail

/-- O corte da fita canônica é exatamente a codificação da cauda. -/
theorem corta_codificaSoFormula (f : FormulaCrua) :
    corta (codificaSoFormula f) = codificaSoFormula f.tail := by
  cases f with
  | nil => rfl
  | cons C rest =>
      have h := corta_corpo (C.flatMap codificaLiteral) (codificaSoFormula rest)
        (fimC_fora_do_corpo C) (fimF_fora_do_corpo C)
      simpa [codificaSoFormula, codificaEntrada, codificaFormula, codificaBits,
        codificaClausula, List.append_assoc] using h

/-- Máquina reversa polinomial do corte, com relógio `2N+2`. -/
noncomputable def cortaReversa_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime id id (fun w => (corta w).reverse) := by
  let tempo : Polynomial ℕ := 2 * Polynomial.X + 2
  refine
    { tm := compile cortaProgram
      inputAlphabet := Equiv.refl _
      outputAlphabet := Equiv.refl _
      time := tempo
      outputsFun := ?_ }
  intro entrada
  have h := compile_evalsToInTime cortaProgram (cortaReversa_run entrada)
  simp only [compile, Equiv.refl, List.map_id]
  have hcompiled : Turing.TM2OutputsInTime (compile cortaProgram)
      entrada (some (corta entrada).reverse) (cortaSteps entrada) := by
    unfold Turing.TM2OutputsInTime
    simp only [Option.map_some]
    rw [← encodeCfg_initialCfg, ← encodeCfg_haltCfg]
    exact h
  refine ⟨hcompiled.toEvalsTo, hcompiled.steps_le_m.trans ?_⟩
  simpa [tempo, Polynomial.eval_add, Polynomial.eval_mul, Polynomial.eval_ofNat,
    Polynomial.eval_X] using cortaSteps_le entrada

/-- O corte em ordem canônica, com o mesmo relógio polinomial da composição. -/
noncomputable def corta_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime id id corta := by
  let composed := Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch
    cortaReversa_computaEmTempoPolinomial (reverse_computableInPolyTime (Γ := Simbolo))
  let M := Classical.choice composed
  refine
    { tm := M.tm
      inputAlphabet := M.inputAlphabet
      outputAlphabet := M.outputAlphabet
      time := M.time
      outputsFun := ?_ }
  intro entrada
  have h := M.outputsFun entrada
  simpa [Function.comp_def] using h

/-- TM2 de tempo polinomial de `codificaPomboSerial s` a `codificaSoFormula s.resto.tail`: a
projeção da fórmula do estado seguida do corte da primeira cláusula. -/
noncomputable def caudaDaFormula_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime TGLExt.PomboBinarioNaFita.codificaPomboSerial id
      TGLExt.OLacoDoPomboDadoOPasso.caudaDaFormula := by
  let composed := Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch
    projetaFormulaPombo_computaEmTempoPolinomial corta_computaEmTempoPolinomial
  let M := Classical.choice composed
  refine
    { tm := M.tm
      inputAlphabet := M.inputAlphabet
      outputAlphabet := M.outputAlphabet
      time := M.time
      outputsFun := ?_ }
  intro s
  have h := M.outputsFun s
  simpa [Function.comp_def, projetaFormulaPombo, caudaDaFormula,
    corta_codificaSoFormula] using h

end TGLExt.CaudaDaFormula
