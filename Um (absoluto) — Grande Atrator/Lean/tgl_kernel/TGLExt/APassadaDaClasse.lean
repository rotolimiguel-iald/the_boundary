import TGLExt.HornDadasAsPassadas

set_option autoImplicit false

/-!
# A passada da classe de Horn

A máquina conta os marcadores `litT` de cada cláusula, saturando a contagem em dois. O primeiro
marcador muda o estado de zero para um; ao atingir dois, toda a entrada restante é drenada e a
saída é `false`. O terminador `fimC` zera a contagem. Se `fimF` aparece antes de uma cláusula com
dois positivos, a máquina drena o separador e emite `true`.

Prova-se `classe_run`: da fita de `f`, a máquina para com `[eHornBit f]` na saída em no
máximo `|codificaSoFormula f| + 4` passos; daí `a_passada_da_classe : PassadaDaClasse`.
-/

namespace TGLExt.APassadaDaClasse

open Turing
open CLRS.Chapter34.Turing.PolyBuilder
open StateTransition
open TGLExt.PonteCookLevin TGLExt.APonteAoTM2 TGLExt.AFronteiraNaLinguaClassica
open TGLExt.ABaseDeHorn TGLExt.HornDadasAsPassadas

/-- A contagem tem três estados e satura em dois. -/
private def proximaContagem (n : Fin 3) : Fin 3 :=
  if n = 0 then 1 else 2

/-- Resultado da varredura a partir de uma contagem já acumulada na cláusula atual. -/
private def classeAux (n : Fin 3) : List Simbolo → Bool
  | [] => true
  | .litT :: rest =>
      if proximaContagem n = 2 then false else classeAux (proximaContagem n) rest
  | .fimC :: rest => classeAux 0 rest
  | .fimF :: _ => true
  | _ :: rest => classeAux n rest

/-- Resultado da varredura começando sem positivos na cláusula atual. -/
private def classeNaFita (entrada : List Simbolo) : Bool := classeAux 0 entrada

/-- Controle finito com três estados de contagem, drenagem e emissão booleana. -/
inductive ClasseLabel : Type
  | le (n : Fin 3) | drena (b : Bool) | emite (b : Bool) | fim
  deriving DecidableEq, Fintype

/-- Programa sem trabalho: um segundo `litT` na mesma cláusula inicia a rejeição. -/
def classeProgram : Program Simbolo Bool where
  Label := ClasseLabel
  main := .le 0
  op
    | .le n => .popInput (.drena true) fun
        | .litT =>
            let m := proximaContagem n
            if m = 2 then .drena false else .le m
        | .fimC => .le 0
        | .fimF => .drena true
        | _ => .le n
    | .drena b => .popInput (.emite b) (fun _ => .drena b)
    | .emite b => .pushOutput b .fim
    | .fim => .halt

/-- Configuração sem recursos auxiliares, com entrada, saída e buffer explícitos. -/
def classeCfg (rotulo : ClasseLabel) (entrada : List Simbolo) (saida : List Bool)
    (buffer : Option Simbolo := none) : BuilderCfg classeProgram :=
  { initialCfg classeProgram entrada with
    label := some rotulo
    buffer₁ := buffer
    output := saida }

private theorem classe_compor {α : Type} (F : Option α → Option α)
    {n m : ℕ} {x y z : Option α}
    (hxy : F^[n] x = y) (hyz : F^[m] y = z) : F^[m + n] x = z := by
  rw [Function.iterate_add_apply, hxy, hyz]

/-- A drenagem consome toda a entrada e termina com o buffer limpo. -/
private theorem classe_drena_eval (b : Bool) (entrada : List Simbolo) (saida : List Bool)
    (buffer : Option Simbolo) :
    (flip Option.bind (step classeProgram))^[entrada.length + 1]
      (some (classeCfg (.drena b) entrada saida buffer)) =
      some (classeCfg (.emite b) [] saida none) := by
  induction entrada generalizing buffer with
  | nil => rfl
  | cons a entrada ih =>
      rw [List.length_cons, show entrada.length + 1 + 1 =
        (entrada.length + 1) + 1 by omega]
      have h1 : (flip Option.bind (step classeProgram))^[1]
          (some (classeCfg (.drena b) (a :: entrada) saida buffer)) =
          some (classeCfg (.drena b) entrada saida (some a)) := by rfl
      exact classe_compor (flip Option.bind (step classeProgram)) h1 (ih (some a))

/-- Drenagem, emissão e parada custam o comprimento do resto mais três passos. -/
private theorem classe_drena_halt_eval (b : Bool) (entrada : List Simbolo) (saida : List Bool)
    (buffer : Option Simbolo) :
    (flip Option.bind (step classeProgram))^[entrada.length + 3]
      (some (classeCfg (.drena b) entrada saida buffer)) =
      some (haltCfg classeProgram (b :: saida)) := by
  have hD := classe_drena_eval b entrada saida buffer
  have hZ : (flip Option.bind (step classeProgram))^[2]
      (some (classeCfg (.emite b) [] saida none)) =
      some (haltCfg classeProgram (b :: saida)) := by rfl
  have h := classe_compor (flip Option.bind (step classeProgram)) hD hZ
  have hclock : 2 + (entrada.length + 1) = entrada.length + 3 := by omega
  rw [hclock] at h
  exact h

/-- Execução total em no máximo `|entrada|+4` passos, com entrada e buffer limpos na parada. -/
private def classeAux_run (n : Fin 3) (entrada : List Simbolo) (saida : List Bool)
    (buffer : Option Simbolo) :
    EvalsToInTime (step classeProgram)
      (classeCfg (.le n) entrada saida buffer)
      (some (haltCfg classeProgram (classeAux n entrada :: saida)))
      (entrada.length + 4) := by
  induction entrada generalizing n saida buffer with
  | nil => exact ⟨⟨4, by rfl⟩, le_rfl⟩
  | cons a rest ih =>
      cases a with
      | litT =>
          by_cases hn : proximaContagem n = 2
          · have h1 : (flip Option.bind (step classeProgram))^[1]
                (some (classeCfg (.le n) (Simbolo.litT :: rest) saida buffer)) =
                some (classeCfg (.drena false) rest saida (some Simbolo.litT)) := by
              simp [classeCfg, classeProgram, initialCfg, step, stepOp, flip, hn]
            have hD := classe_drena_halt_eval false rest saida (some Simbolo.litT)
            have h := classe_compor (flip Option.bind (step classeProgram)) h1 hD
            have hclock : rest.length + 3 + 1 = rest.length + 4 := by omega
            rw [hclock] at h
            refine ⟨⟨rest.length + 4, ?_⟩, ?_⟩
            · simpa [classeAux, hn] using h
            · simp only [List.length_cons]
              omega
          · have h1 : (flip Option.bind (step classeProgram))^[1]
                (some (classeCfg (.le n) (Simbolo.litT :: rest) saida buffer)) =
                some (classeCfg (.le (proximaContagem n)) rest saida (some Simbolo.litT)) := by
              simp [classeCfg, classeProgram, initialCfg, step, stepOp, flip, hn]
            have h1E : EvalsToInTime (step classeProgram)
                (classeCfg (.le n) (Simbolo.litT :: rest) saida buffer)
                (some (classeCfg (.le (proximaContagem n)) rest saida (some Simbolo.litT))) 1 :=
              ⟨⟨1, h1⟩, le_rfl⟩
            have h := EvalsToInTime.trans (step classeProgram) _ _ _ _ _
              h1E (ih (proximaContagem n) saida (some Simbolo.litT))
            refine ⟨⟨h.steps, ?_⟩, ?_⟩
            · simpa [classeAux, hn] using h.evals_in_steps
            · apply h.steps_le_m.trans
              simp only [List.length_cons]
              omega
      | fimC =>
          have h1 : (flip Option.bind (step classeProgram))^[1]
              (some (classeCfg (.le n) (Simbolo.fimC :: rest) saida buffer)) =
              some (classeCfg (.le 0) rest saida (some Simbolo.fimC)) := by rfl
          have h1E : EvalsToInTime (step classeProgram)
              (classeCfg (.le n) (Simbolo.fimC :: rest) saida buffer)
              (some (classeCfg (.le 0) rest saida (some Simbolo.fimC))) 1 := ⟨⟨1, h1⟩, le_rfl⟩
          have h := EvalsToInTime.trans (step classeProgram) _ _ _ _ _
            h1E (ih 0 saida (some Simbolo.fimC))
          refine ⟨⟨h.steps, ?_⟩, ?_⟩
          · simpa [classeAux] using h.evals_in_steps
          · apply h.steps_le_m.trans
            simp only [List.length_cons]
            omega
      | fimF =>
          have h1 : (flip Option.bind (step classeProgram))^[1]
              (some (classeCfg (.le n) (Simbolo.fimF :: rest) saida buffer)) =
              some (classeCfg (.drena true) rest saida (some Simbolo.fimF)) := by rfl
          have hD := classe_drena_halt_eval true rest saida (some Simbolo.fimF)
          have h := classe_compor (flip Option.bind (step classeProgram)) h1 hD
          have hclock : rest.length + 3 + 1 = rest.length + 4 := by omega
          rw [hclock] at h
          refine ⟨⟨rest.length + 4, ?_⟩, ?_⟩
          · simpa [classeAux] using h
          · simp only [List.length_cons]
            omega
      | zero =>
          have h1 : (flip Option.bind (step classeProgram))^[1]
              (some (classeCfg (.le n) (Simbolo.zero :: rest) saida buffer)) =
              some (classeCfg (.le n) rest saida (some Simbolo.zero)) := by rfl
          have h1E : EvalsToInTime (step classeProgram)
              (classeCfg (.le n) (Simbolo.zero :: rest) saida buffer)
              (some (classeCfg (.le n) rest saida (some Simbolo.zero))) 1 := ⟨⟨1, h1⟩, le_rfl⟩
          have h := EvalsToInTime.trans (step classeProgram) _ _ _ _ _
            h1E (ih n saida (some Simbolo.zero))
          refine ⟨⟨h.steps, ?_⟩, ?_⟩
          · simpa [classeAux] using h.evals_in_steps
          · apply h.steps_le_m.trans
            simp only [List.length_cons]
            omega
      | um =>
          have h1 : (flip Option.bind (step classeProgram))^[1]
              (some (classeCfg (.le n) (Simbolo.um :: rest) saida buffer)) =
              some (classeCfg (.le n) rest saida (some Simbolo.um)) := by rfl
          have h1E : EvalsToInTime (step classeProgram)
              (classeCfg (.le n) (Simbolo.um :: rest) saida buffer)
              (some (classeCfg (.le n) rest saida (some Simbolo.um))) 1 := ⟨⟨1, h1⟩, le_rfl⟩
          have h := EvalsToInTime.trans (step classeProgram) _ _ _ _ _
            h1E (ih n saida (some Simbolo.um))
          refine ⟨⟨h.steps, ?_⟩, ?_⟩
          · simpa [classeAux] using h.evals_in_steps
          · apply h.steps_le_m.trans
            simp only [List.length_cons]
            omega
      | tick =>
          have h1 : (flip Option.bind (step classeProgram))^[1]
              (some (classeCfg (.le n) (Simbolo.tick :: rest) saida buffer)) =
              some (classeCfg (.le n) rest saida (some Simbolo.tick)) := by rfl
          have h1E : EvalsToInTime (step classeProgram)
              (classeCfg (.le n) (Simbolo.tick :: rest) saida buffer)
              (some (classeCfg (.le n) rest saida (some Simbolo.tick))) 1 := ⟨⟨1, h1⟩, le_rfl⟩
          have h := EvalsToInTime.trans (step classeProgram) _ _ _ _ _
            h1E (ih n saida (some Simbolo.tick))
          refine ⟨⟨h.steps, ?_⟩, ?_⟩
          · simpa [classeAux] using h.evals_in_steps
          · apply h.steps_le_m.trans
            simp only [List.length_cons]
            omega
      | litF =>
          have h1 : (flip Option.bind (step classeProgram))^[1]
              (some (classeCfg (.le n) (Simbolo.litF :: rest) saida buffer)) =
              some (classeCfg (.le n) rest saida (some Simbolo.litF)) := by rfl
          have h1E : EvalsToInTime (step classeProgram)
              (classeCfg (.le n) (Simbolo.litF :: rest) saida buffer)
              (some (classeCfg (.le n) rest saida (some Simbolo.litF))) 1 := ⟨⟨1, h1⟩, le_rfl⟩
          have h := EvalsToInTime.trans (step classeProgram) _ _ _ _ _
            h1E (ih n saida (some Simbolo.litF))
          refine ⟨⟨h.steps, ?_⟩, ?_⟩
          · simpa [classeAux] using h.evals_in_steps
          · apply h.steps_le_m.trans
            simp only [List.length_cons]
            omega
      | sep =>
          have h1 : (flip Option.bind (step classeProgram))^[1]
              (some (classeCfg (.le n) (Simbolo.sep :: rest) saida buffer)) =
              some (classeCfg (.le n) rest saida (some Simbolo.sep)) := by rfl
          have h1E : EvalsToInTime (step classeProgram)
              (classeCfg (.le n) (Simbolo.sep :: rest) saida buffer)
              (some (classeCfg (.le n) rest saida (some Simbolo.sep))) 1 := ⟨⟨1, h1⟩, le_rfl⟩
          have h := EvalsToInTime.trans (step classeProgram) _ _ _ _ _
            h1E (ih n saida (some Simbolo.sep))
          refine ⟨⟨h.steps, ?_⟩, ?_⟩
          · simpa [classeAux] using h.evals_in_steps
          · apply h.steps_le_m.trans
            simp only [List.length_cons]
            omega

/-- Os ticks de um índice não alteram a contagem. -/
private theorem classeAux_ticks (n : Fin 3) (i : ℕ) (rest : List Simbolo) :
    classeAux n (List.replicate i Simbolo.tick ++ rest) = classeAux n rest := by
  induction i with
  | zero => rfl
  | succ i ih => simpa [List.replicate_succ, classeAux] using ih

/-- Depois de um positivo, outro positivo no corpo rejeita; sem positivos, `fimC` zera a conta. -/
private theorem classeAux_um_corpo (C : List (ℕ × Bool)) (rest : List Simbolo) :
    classeAux 1 (C.flatMap codificaLiteral ++ Simbolo.fimC :: rest) =
      if (positivos C).length = 0 then classeAux 0 rest else false := by
  induction C with
  | nil => rfl
  | cons p C ih =>
      rcases p with ⟨i, b⟩
      cases b with
      | false =>
          have hpos : positivos ((i, false) :: C) = positivos C := by
            simp [positivos, List.filter]
          have hL : classeAux 1
              (((i, false) :: C).flatMap codificaLiteral ++ Simbolo.fimC :: rest) =
              classeAux 1 (C.flatMap codificaLiteral ++ Simbolo.fimC :: rest) := by
            simp [List.flatMap_cons, codificaLiteral, List.append_assoc, classeAux,
              classeAux_ticks]
          rw [hL, hpos]
          exact ih
      | true =>
          simp [List.flatMap_cons, codificaLiteral, List.append_assoc, positivos, classeAux,
            proximaContagem]

/-- A varredura de uma cláusula aceita exatamente quando ela tem no máximo um positivo. -/
private theorem classeAux_zero_corpo (C : List (ℕ × Bool)) (rest : List Simbolo) :
    classeAux 0 (C.flatMap codificaLiteral ++ Simbolo.fimC :: rest) =
      if (positivos C).length ≤ 1 then classeAux 0 rest else false := by
  induction C with
  | nil => rfl
  | cons p C ih =>
      rcases p with ⟨i, b⟩
      cases b with
      | false =>
          have hpos : positivos ((i, false) :: C) = positivos C := by
            simp [positivos, List.filter]
          have hL : classeAux 0
              (((i, false) :: C).flatMap codificaLiteral ++ Simbolo.fimC :: rest) =
              classeAux 0 (C.flatMap codificaLiteral ++ Simbolo.fimC :: rest) := by
            simp [List.flatMap_cons, codificaLiteral, List.append_assoc, classeAux,
              classeAux_ticks]
          rw [hL, hpos]
          exact ih
      | true =>
          have hL : classeAux 0
              (((i, true) :: C).flatMap codificaLiteral ++ Simbolo.fimC :: rest) =
              if (positivos C).length = 0 then classeAux 0 rest else false := by
            simpa [List.flatMap_cons, codificaLiteral, List.append_assoc, classeAux,
              proximaContagem, classeAux_ticks] using classeAux_um_corpo C rest
          have hpos : (positivos ((i, true) :: C)).length = (positivos C).length + 1 := by
            simp [positivos, List.filter]
          rw [hL]
          by_cases h0 : (positivos C).length = 0
          · rw [if_pos h0]
            have hle : (positivos ((i, true) :: C)).length ≤ 1 := by omega
            rw [if_pos hle]
          · rw [if_neg h0]
            have hle : ¬ (positivos ((i, true) :: C)).length ≤ 1 := by omega
            rw [if_neg hle]

/-- A fita de uma fórmula não vazia é a primeira cláusula seguida da fita da cauda. -/
private theorem fita_cons (C : List (ℕ × Bool)) (f : FormulaCrua) :
    codificaSoFormula (C :: f) = codificaClausula C ++ codificaSoFormula f := by
  rw [fita_da_formula, fita_da_formula]
  simp [List.append_assoc]

/-- Na fita canônica, a varredura calcula exatamente o bit da classe de Horn. -/
private theorem classeNaFita_codifica (f : FormulaCrua) :
    classeNaFita (codificaSoFormula f) = eHornBit f := by
  induction f with
  | nil => rfl
  | cons C rest ih =>
      rw [fita_cons]
      have hfita : codificaClausula C ++ codificaSoFormula rest =
          C.flatMap codificaLiteral ++ Simbolo.fimC :: codificaSoFormula rest := by
        simp [codificaClausula, List.append_assoc]
      unfold classeNaFita
      rw [hfita, classeAux_zero_corpo]
      by_cases hC : (positivos C).length ≤ 1
      · rw [if_pos hC]
        have ih' : classeAux 0 (codificaSoFormula rest) = eHornBit rest := by
          simpa [classeNaFita] using ih
        rw [ih']
        simp [eHornBit, hC]
      · rw [if_neg hC]
        simp [eHornBit, hC]

/-- Execução da passada em toda fórmula tipada, com cota linear `N+4`. -/
def classe_run (f : FormulaCrua) :
    EvalsToInTime (step classeProgram)
      (initialCfg classeProgram (codificaSoFormula f))
      (some (haltCfg classeProgram [eHornBit f]))
      ((codificaSoFormula f).length + 4) := by
  have h := classeAux_run 0 (codificaSoFormula f) [] none
  have hc : classeAux 0 (codificaSoFormula f) = eHornBit f := by
    simpa [classeNaFita] using classeNaFita_codifica f
  rw [hc] at h
  exact h

/-- A passada da classe tem TM2 de tempo polinomial, com relógio `N+4`. -/
noncomputable def classe_computaEmTempoPolinomial :
    TM2ComputableInPolyTime codificaSoFormula codificaSaida eHornBit := by
  let tempo : Polynomial ℕ := Polynomial.X + 4
  refine
    { tm := compile classeProgram
      inputAlphabet := Equiv.refl _
      outputAlphabet := Equiv.refl _
      time := tempo
      outputsFun := ?_ }
  intro f
  have h := compile_evalsToInTime classeProgram (classe_run f)
  simp only [compile, Equiv.refl, List.map_id]
  have hcompiled : Turing.TM2OutputsInTime (compile classeProgram)
      (codificaSoFormula f) (some (codificaSaida (eHornBit f)))
      ((codificaSoFormula f).length + 4) := by
    unfold Turing.TM2OutputsInTime
    simp only [Option.map_some]
    rw [← encodeCfg_initialCfg, ← encodeCfg_haltCfg]
    simpa [codificaSaida] using h
  refine ⟨hcompiled.toEvalsTo, hcompiled.steps_le_m.trans ?_⟩
  simp [tempo, Polynomial.eval_add, Polynomial.eval_ofNat, Polynomial.eval_X]

/-- A passada da fita da fórmula ao bit `eHornBit f` existe. -/
theorem a_passada_da_classe : PassadaDaClasse :=
  ⟨classe_computaEmTempoPolinomial⟩

end TGLExt.APassadaDaClasse
