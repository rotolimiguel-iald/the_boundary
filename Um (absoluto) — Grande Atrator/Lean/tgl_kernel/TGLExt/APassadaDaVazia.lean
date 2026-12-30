import TGLExt.HornDadasAsPassadas

set_option autoImplicit false

/-!
# A passada da cláusula vazia

Uma máquina de controle finito percorre a fita da fórmula. No começo de uma cláusula, `fimC`
indica uma cláusula vazia; dentro dela, `fimC` apenas inicia a cláusula seguinte. Ao encontrar
uma vazia, a máquina drena a entrada e emite `false`. Se encontra `fimF` antes disso, drena o
separador e emite `true`.

Prova-se `vazia_run`: da fita de `f`, a máquina para com `[!(temVazia f)]` na saída em no
máximo `|codificaSoFormula f| + 3` passos; daí `a_passada_da_vazia : PassadaDaVazia`.
-/

namespace TGLExt.APassadaDaVazia

open Turing
open CLRS.Chapter34.Turing.PolyBuilder
open StateTransition
open TGLExt.PonteCookLevin TGLExt.APonteAoTM2 TGLExt.AFronteiraNaLinguaClassica
open TGLExt.ABaseDeHorn TGLExt.HornDadasAsPassadas

/-- Controle da varredura, da drenagem e da emissão do bit. -/
inductive VaziaLabel : Type
  | inicio | dentro | drena (b : Bool) | emite (b : Bool) | fim
  deriving DecidableEq, Fintype

/-- Programa sem trabalho: somente os dois estados de varredura distinguem as cláusulas. -/
def vaziaProgram : Program Simbolo Bool where
  Label := VaziaLabel
  main := .inicio
  op
    | .inicio => .popInput (.drena true) fun
        | .fimC => .drena false
        | .fimF => .drena true
        | _ => .dentro
    | .dentro => .popInput (.drena true) fun
        | .fimC => .inicio
        | .fimF => .drena true
        | _ => .dentro
    | .drena b => .popInput (.emite b) (fun _ => .drena b)
    | .emite b => .pushOutput b .fim
    | .fim => .halt

/-- Configuração com entrada, saída e buffer explícitos e sem recursos auxiliares. -/
def vaziaCfg (rotulo : VaziaLabel) (entrada : List Simbolo) (saida : List Bool)
    (buffer : Option Simbolo := none) : BuilderCfg vaziaProgram :=
  { initialCfg vaziaProgram entrada with
    label := some rotulo
    buffer₁ := buffer
    output := saida }

private theorem vazia_compor {α : Type} (F : Option α → Option α)
    {n m : ℕ} {x y z : Option α}
    (hxy : F^[n] x = y) (hyz : F^[m] y = z) : F^[m + n] x = z := by
  rw [Function.iterate_add_apply, hxy, hyz]

/-- A drenagem consome toda a entrada e termina com o buffer limpo. -/
private theorem vazia_drena_eval (b : Bool) (entrada : List Simbolo) (saida : List Bool)
    (buffer : Option Simbolo) :
    (flip Option.bind (step vaziaProgram))^[entrada.length + 1]
      (some (vaziaCfg (.drena b) entrada saida buffer)) =
      some (vaziaCfg (.emite b) [] saida none) := by
  induction entrada generalizing buffer with
  | nil => rfl
  | cons a entrada ih =>
      rw [List.length_cons, show entrada.length + 1 + 1 =
        (entrada.length + 1) + 1 by omega]
      have h1 : (flip Option.bind (step vaziaProgram))^[1]
          (some (vaziaCfg (.drena b) (a :: entrada) saida buffer)) =
          some (vaziaCfg (.drena b) entrada saida (some a)) := by rfl
      exact vazia_compor (flip Option.bind (step vaziaProgram)) h1 (ih (some a))

/-- Drenagem, emissão e parada custam o comprimento do resto mais três passos. -/
private theorem vazia_drena_halt_eval (b : Bool) (entrada : List Simbolo) (saida : List Bool)
    (buffer : Option Simbolo) :
    (flip Option.bind (step vaziaProgram))^[entrada.length + 3]
      (some (vaziaCfg (.drena b) entrada saida buffer)) =
      some (haltCfg vaziaProgram (b :: saida)) := by
  have hD := vazia_drena_eval b entrada saida buffer
  have hZ : (flip Option.bind (step vaziaProgram))^[2]
      (some (vaziaCfg (.emite b) [] saida none)) =
      some (haltCfg vaziaProgram (b :: saida)) := by rfl
  have h := vazia_compor (flip Option.bind (step vaziaProgram)) hD hZ
  have hclock : 2 + (entrada.length + 1) = entrada.length + 3 := by omega
  rw [hclock] at h
  exact h

/-- O corpo codificado de uma cláusula não contém `fimC`. -/
private theorem fimC_fora_do_corpo (C : List (ℕ × Bool)) :
    Simbolo.fimC ∉ C.flatMap codificaLiteral := by
  induction C with
  | nil => simp
  | cons p C ih =>
      rcases p with ⟨i, b⟩
      cases b <;> simp [codificaLiteral] at ih ⊢

/-- O corpo codificado de uma cláusula não contém `fimF`. -/
private theorem fimF_fora_do_corpo (C : List (ℕ × Bool)) :
    Simbolo.fimF ∉ C.flatMap codificaLiteral := by
  induction C with
  | nil => simp
  | cons p C ih =>
      rcases p with ⟨i, b⟩
      cases b <;> simp [codificaLiteral] at ih ⊢

/-- A fita de uma fórmula não vazia é a primeira cláusula seguida da fita da cauda. -/
private theorem fita_cons (C : List (ℕ × Bool)) (f : FormulaCrua) :
    codificaSoFormula (C :: f) = codificaClausula C ++ codificaSoFormula f := by
  rw [fita_da_formula, fita_da_formula]
  simp [List.append_assoc]

/-- A travessia de um corpo sem terminadores leva ao começo da fórmula seguinte. -/
private theorem vazia_depois_eval (xs rest : List Simbolo) (saida : List Bool)
    (buffer : Option Simbolo) (n : ℕ) (resultado : List Bool)
    (hC : Simbolo.fimC ∉ xs) (hF : Simbolo.fimF ∉ xs)
    (hrest : (flip Option.bind (step vaziaProgram))^[n]
      (some (vaziaCfg .inicio rest saida (some Simbolo.fimC))) =
      some (haltCfg vaziaProgram resultado)) :
    (flip Option.bind (step vaziaProgram))^[xs.length + 1 + n]
      (some (vaziaCfg .dentro (xs ++ Simbolo.fimC :: rest) saida buffer)) =
      some (haltCfg vaziaProgram resultado) := by
  induction xs generalizing buffer with
  | nil =>
      have h1 : (flip Option.bind (step vaziaProgram))^[1]
          (some (vaziaCfg .dentro (Simbolo.fimC :: rest) saida buffer)) =
          some (vaziaCfg .inicio rest saida (some Simbolo.fimC)) := by rfl
      have h := vazia_compor (flip Option.bind (step vaziaProgram)) h1 hrest
      have hclock : n + 1 = ([] : List Simbolo).length + 1 + n := by
        simp only [List.length_nil, Nat.zero_add]
        omega
      rw [hclock] at h
      exact h
  | cons a xs ih =>
      have haC : a ≠ Simbolo.fimC := by
        intro ha
        apply hC
        simp [ha]
      have haF : a ≠ Simbolo.fimF := by
        intro ha
        apply hF
        simp [ha]
      have htailC : Simbolo.fimC ∉ xs := by
        intro hmem
        apply hC
        simp [hmem]
      have htailF : Simbolo.fimF ∉ xs := by
        intro hmem
        apply hF
        simp [hmem]
      have h1 : (flip Option.bind (step vaziaProgram))^[1]
          (some (vaziaCfg .dentro ((a :: xs) ++ Simbolo.fimC :: rest) saida buffer)) =
          some (vaziaCfg .dentro (xs ++ Simbolo.fimC :: rest) saida (some a)) := by
        simp [vaziaCfg, vaziaProgram, initialCfg, step, stepOp, flip]
      have h := vazia_compor (flip Option.bind (step vaziaProgram)) h1
        (ih (some a) htailC htailF)
      have hclock : (xs.length + 1 + n) + 1 = (a :: xs).length + 1 + n := by
        simp only [List.length_cons]
        omega
      rw [hclock] at h
      exact h

/-- Execução exata desde o começo de qualquer fórmula, com qualquer buffer inicial. -/
private theorem vazia_comeco_eval (f : FormulaCrua) (buffer : Option Simbolo) :
    (flip Option.bind (step vaziaProgram))^[(codificaSoFormula f).length + 3]
      (some (vaziaCfg .inicio (codificaSoFormula f) [] buffer)) =
      some (haltCfg vaziaProgram [!(temVazia f)]) := by
  induction f generalizing buffer with
  | nil =>
      rw [fita_da_formula]
      rfl
  | cons C rest ih =>
      rw [fita_cons]
      cases C with
      | nil =>
          have h1 : (flip Option.bind (step vaziaProgram))^[1]
              (some (vaziaCfg .inicio (codificaClausula [] ++ codificaSoFormula rest) [] buffer)) =
              some (vaziaCfg (.drena false) (codificaSoFormula rest) [] (some Simbolo.fimC)) := by
            rfl
          have hD := vazia_drena_halt_eval false (codificaSoFormula rest) []
            (some Simbolo.fimC)
          have h := vazia_compor (flip Option.bind (step vaziaProgram)) h1 hD
          have hclock : (codificaSoFormula rest).length + 3 + 1 =
              (codificaClausula [] ++ codificaSoFormula rest).length + 3 := by
            simp [codificaClausula]
          rw [hclock] at h
          simpa [temVazia] using h
      | cons p C =>
          rcases p with ⟨i, b⟩
          let a : Simbolo := if b then Simbolo.litT else Simbolo.litF
          let xs : List Simbolo := List.replicate i Simbolo.tick ++ C.flatMap codificaLiteral
          have hclause : codificaClausula ((i, b) :: C) = a :: xs ++ [Simbolo.fimC] := by
            cases b <;> simp [a, xs, codificaClausula, codificaLiteral, List.append_assoc]
          have h1 : (flip Option.bind (step vaziaProgram))^[1]
              (some (vaziaCfg .inicio
                (codificaClausula ((i, b) :: C) ++ codificaSoFormula rest) [] buffer)) =
              some (vaziaCfg .dentro (xs ++ Simbolo.fimC :: codificaSoFormula rest) []
                (some a)) := by
            rw [hclause]
            simp only [List.cons_append, List.append_assoc]
            cases b <;> rfl
          have hxsC : Simbolo.fimC ∉ xs := by
            intro hmem
            rcases List.mem_append.mp hmem with ht | hb
            · simp at ht
            · exact fimC_fora_do_corpo C hb
          have hxsF : Simbolo.fimF ∉ xs := by
            intro hmem
            rcases List.mem_append.mp hmem with ht | hb
            · simp at ht
            · exact fimF_fora_do_corpo C hb
          have hrest := ih (some Simbolo.fimC)
          have hB := vazia_depois_eval xs (codificaSoFormula rest) [] (some a)
            ((codificaSoFormula rest).length + 3) [!(temVazia rest)] hxsC hxsF hrest
          have h := vazia_compor (flip Option.bind (step vaziaProgram)) h1 hB
          have hclock : (xs.length + 1 + ((codificaSoFormula rest).length + 3)) + 1 =
              (codificaClausula ((i, b) :: C) ++ codificaSoFormula rest).length + 3 := by
            rw [hclause]
            simp only [List.length_append, List.length_cons, List.length_nil]
            omega
          rw [hclock] at h
          simpa [temVazia] using h

/-- Execução da passada em toda fórmula tipada, com cota linear exata. -/
def vazia_run (f : FormulaCrua) :
    EvalsToInTime (step vaziaProgram)
      (initialCfg vaziaProgram (codificaSoFormula f))
      (some (haltCfg vaziaProgram [!(temVazia f)]))
      ((codificaSoFormula f).length + 3) := by
  exact ⟨⟨(codificaSoFormula f).length + 3, vazia_comeco_eval f none⟩, le_rfl⟩

/-- A passada da vazia tem TM2 de tempo polinomial, com relógio `N+3`. -/
noncomputable def vazia_computaEmTempoPolinomial :
    TM2ComputableInPolyTime codificaSoFormula codificaSaida
      (fun f : FormulaCrua => !(temVazia f)) := by
  let tempo : Polynomial ℕ := Polynomial.X + 3
  refine
    { tm := compile vaziaProgram
      inputAlphabet := Equiv.refl _
      outputAlphabet := Equiv.refl _
      time := tempo
      outputsFun := ?_ }
  intro f
  have h := compile_evalsToInTime vaziaProgram (vazia_run f)
  simp only [compile, Equiv.refl, List.map_id]
  have hcompiled : Turing.TM2OutputsInTime (compile vaziaProgram)
      (codificaSoFormula f) (some (codificaSaida (!(temVazia f))))
      ((codificaSoFormula f).length + 3) := by
    unfold Turing.TM2OutputsInTime
    simp only [Option.map_some]
    rw [← encodeCfg_initialCfg, ← encodeCfg_haltCfg]
    simpa [codificaSaida] using h
  refine ⟨hcompiled.toEvalsTo, hcompiled.steps_le_m.trans ?_⟩
  simp [tempo, Polynomial.eval_add, Polynomial.eval_ofNat, Polynomial.eval_X]

/-- A passada da fita da fórmula ao bit `!(temVazia f)` existe. -/
theorem a_passada_da_vazia : PassadaDaVazia :=
  ⟨vazia_computaEmTempoPolinomial⟩

end TGLExt.APassadaDaVazia
