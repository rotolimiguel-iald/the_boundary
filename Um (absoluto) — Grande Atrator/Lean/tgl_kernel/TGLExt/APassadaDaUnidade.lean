import TGLExt.HornDadasAsPassadas

set_option autoImplicit false

/-!
# A passada da primeira unidade positiva

No começo de uma cláusula, `litT` inicia a contagem dos ticks do índice em `counter₁`. Se o
primeiro símbolo depois dos ticks for `fimC`, a cláusula é exatamente uma unidade positiva: o
contador é convertido em ticks na saída e a entrada restante é drenada. Nos demais casos o
contador é esvaziado e a cláusula é descartada até `fimC`. Em `fimF`, sem unidade anterior, a
máquina emite `um` e drena o separador.

Prova-se `unidade_run`: da fita de `f`, a máquina para com `palavraDaUnidade (unidade f)` na
saída em no máximo `4 · |codificaSoFormula f|` passos; daí
`a_passada_da_unidade : PassadaDaUnidade`.
-/

namespace TGLExt.APassadaDaUnidade

open Turing
open CLRS.Chapter34.Turing.PolyBuilder
open StateTransition
open TGLExt.PonteCookLevin TGLExt.APonteAoTM2 TGLExt.AFronteiraNaLinguaClassica
open TGLExt.ABaseDeHorn TGLExt.HornDadasAsPassadas

/-- Controle da varredura, da contagem unária e da emissão da palavra da unidade. -/
inductive UnidadeLabel : Type
  | inicio | ticks | incrementa | pula | limpa
  | emiteTicks | emiteTick | emiteUm | drena | fim
  deriving DecidableEq, Fintype

/-- Programa com um único contador e sem fitas de trabalho. -/
def unidadeProgram : Program Simbolo Simbolo where
  Label := UnidadeLabel
  main := .inicio
  op
    | .inicio => .popInput .emiteUm fun
        | .litT => .ticks
        | .fimC => .inicio
        | .fimF => .emiteUm
        | _ => .pula
    | .ticks => .popInput .limpa fun
        | .tick => .incrementa
        | .fimC => .emiteTicks
        | _ => .limpa
    | .incrementa => .inc₁ .ticks
    | .pula => .popInput .emiteUm fun
        | .fimC => .inicio
        | .fimF => .emiteUm
        | _ => .pula
    | .limpa => .dec₁ .pula .limpa
    | .emiteTicks => .dec₁ .drena .emiteTick
    | .emiteTick => .pushOutput .tick .emiteTicks
    | .emiteUm => .pushOutput .um .drena
    | .drena => .popInput .fim (fun _ => .drena)
    | .fim => .halt

/-- Configuração com o primeiro contador explícito e todos os demais recursos vazios. -/
def unidadeCfg (rotulo : UnidadeLabel) (entrada saida : List Simbolo)
    (contador : List Unit) (buffer : Option Simbolo := none) (teste : Bool := false) :
    BuilderCfg unidadeProgram :=
  { initialCfg unidadeProgram entrada with
    label := some rotulo
    buffer₁ := buffer
    test := teste
    output := saida
    counter₁ := contador }

private theorem unidade_compor {α : Type} (F : Option α → Option α)
    {n m : ℕ} {x y z : Option α}
    (hxy : F^[n] x = y) (hyz : F^[m] y = z) : F^[m + n] x = z := by
  rw [Function.iterate_add_apply, hxy, hyz]

/-- Uma equação de iteração fornece uma execução com o mesmo relógio. -/
private def unidade_evals {c d : BuilderCfg unidadeProgram} {n : ℕ}
    (h : (flip Option.bind (step unidadeProgram))^[n] (some c) = some d) :
    EvalsToInTime (step unidadeProgram) c (some d) n :=
  ⟨⟨n, h⟩, le_rfl⟩

/-- Acrescentar uma unidade ao fim de um bloco unário dá o bloco sucessor. -/
private theorem replicate_mais_um {α : Type} (n : ℕ) (a : α) (rest : List α) :
    List.replicate n a ++ a :: rest = List.replicate (n + 1) a ++ rest := by
  simp [List.replicate_succ', List.append_assoc]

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

/-- Contar `i` ticks e ler `fimC` deixa `i` unidades no contador. -/
private theorem unidade_conta_fimC_eval (i : ℕ) (rest saida : List Simbolo)
    (contador : List Unit) (buffer : Option Simbolo) :
    (flip Option.bind (step unidadeProgram))^[2 * i + 1]
      (some (unidadeCfg .ticks (List.replicate i Simbolo.tick ++ Simbolo.fimC :: rest)
        saida contador buffer)) =
      some (unidadeCfg .emiteTicks rest saida (List.replicate i () ++ contador)
        (some Simbolo.fimC)) := by
  induction i generalizing contador buffer with
  | zero => rfl
  | succ i ih =>
      have h2 : (flip Option.bind (step unidadeProgram))^[2]
          (some (unidadeCfg .ticks
            (List.replicate (i + 1) Simbolo.tick ++ Simbolo.fimC :: rest)
            saida contador buffer)) =
          some (unidadeCfg .ticks (List.replicate i Simbolo.tick ++ Simbolo.fimC :: rest)
            saida (() :: contador) (some Simbolo.tick)) := by
        simp only [List.replicate_succ, List.cons_append]
        rfl
      have h := unidade_compor (flip Option.bind (step unidadeProgram))
        h2 (ih (() :: contador) (some Simbolo.tick))
      have hclock : (2 * i + 1) + 2 = 2 * (i + 1) + 1 := by omega
      rw [hclock] at h
      rw [replicate_mais_um] at h
      exact h

/-- Contar `i` ticks e ler um símbolo diferente de `tick` e `fimC` inicia a limpeza. -/
private theorem unidade_conta_outro_eval (i : ℕ) (a : Simbolo) (rest saida : List Simbolo)
    (contador : List Unit) (buffer : Option Simbolo)
    (haTick : a ≠ Simbolo.tick) (haC : a ≠ Simbolo.fimC) :
    (flip Option.bind (step unidadeProgram))^[2 * i + 1]
      (some (unidadeCfg .ticks (List.replicate i Simbolo.tick ++ a :: rest)
        saida contador buffer)) =
      some (unidadeCfg .limpa rest saida (List.replicate i () ++ contador) (some a)) := by
  induction i generalizing contador buffer with
  | zero =>
      cases a <;> simp_all [unidadeCfg, unidadeProgram, initialCfg, step, stepOp, flip]
  | succ i ih =>
      have h2 : (flip Option.bind (step unidadeProgram))^[2]
          (some (unidadeCfg .ticks (List.replicate (i + 1) Simbolo.tick ++ a :: rest)
            saida contador buffer)) =
          some (unidadeCfg .ticks (List.replicate i Simbolo.tick ++ a :: rest)
            saida (() :: contador) (some Simbolo.tick)) := by
        simp only [List.replicate_succ, List.cons_append]
        rfl
      have h := unidade_compor (flip Option.bind (step unidadeProgram))
        h2 (ih (() :: contador) (some Simbolo.tick))
      have hclock : (2 * i + 1) + 2 = 2 * (i + 1) + 1 := by omega
      rw [hclock] at h
      rw [replicate_mais_um] at h
      exact h

/-- O contador é emitido como ticks e fica vazio antes da drenagem. -/
private theorem unidade_emite_ticks_eval (i : ℕ) (rest saida : List Simbolo)
    (buffer : Option Simbolo) (teste : Bool := false) :
    (flip Option.bind (step unidadeProgram))^[2 * i + 1]
      (some (unidadeCfg .emiteTicks rest saida (List.replicate i ()) buffer teste)) =
      some (unidadeCfg .drena rest (List.replicate i Simbolo.tick ++ saida) [] buffer) := by
  induction i generalizing saida teste with
  | zero => rfl
  | succ i ih =>
      have h2 : (flip Option.bind (step unidadeProgram))^[2]
          (some (unidadeCfg .emiteTicks rest saida (List.replicate (i + 1) ()) buffer teste)) =
          some (unidadeCfg .emiteTicks rest (Simbolo.tick :: saida)
            (List.replicate i ()) buffer true) := by
        simp only [List.replicate_succ]
        rfl
      have h := unidade_compor (flip Option.bind (step unidadeProgram)) h2
        (ih (Simbolo.tick :: saida) true)
      have hclock : (2 * i + 1) + 2 = 2 * (i + 1) + 1 := by omega
      rw [hclock] at h
      rw [replicate_mais_um] at h
      exact h

/-- A limpeza esvazia o contador sem consumir a entrada. -/
private theorem unidade_limpa_eval (i : ℕ) (entrada saida : List Simbolo)
    (buffer : Option Simbolo) (teste : Bool := false) :
    (flip Option.bind (step unidadeProgram))^[i + 1]
      (some (unidadeCfg .limpa entrada saida (List.replicate i ()) buffer teste)) =
      some (unidadeCfg .pula entrada saida [] buffer) := by
  induction i generalizing teste with
  | zero => rfl
  | succ i ih =>
      have h1 : (flip Option.bind (step unidadeProgram))^[1]
          (some (unidadeCfg .limpa entrada saida (List.replicate (i + 1) ()) buffer teste)) =
          some (unidadeCfg .limpa entrada saida (List.replicate i ()) buffer true) := by
        simp only [List.replicate_succ]
        rfl
      exact unidade_compor (flip Option.bind (step unidadeProgram)) h1 (ih true)

/-- O salto de um corpo sem terminadores para no primeiro `fimC` e retorna ao começo. -/
private theorem unidade_pula_corpo_eval (xs rest saida : List Simbolo)
    (buffer : Option Simbolo) (hC : Simbolo.fimC ∉ xs) (hF : Simbolo.fimF ∉ xs) :
    (flip Option.bind (step unidadeProgram))^[xs.length + 1]
      (some (unidadeCfg .pula (xs ++ Simbolo.fimC :: rest) saida [] buffer)) =
      some (unidadeCfg .inicio rest saida [] (some Simbolo.fimC)) := by
  induction xs generalizing buffer with
  | nil => rfl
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
      have h1 : (flip Option.bind (step unidadeProgram))^[1]
          (some (unidadeCfg .pula ((a :: xs) ++ Simbolo.fimC :: rest) saida [] buffer)) =
          some (unidadeCfg .pula (xs ++ Simbolo.fimC :: rest) saida [] (some a)) := by
        simp [unidadeCfg, unidadeProgram, initialCfg, step, stepOp, flip]
      have h := unidade_compor (flip Option.bind (step unidadeProgram)) h1
        (ih (some a) htailC htailF)
      have hclock : (xs.length + 1) + 1 = (a :: xs).length + 1 := by
        simp only [List.length_cons]
      rw [hclock] at h
      exact h

/-- Limpar `i` unidades e pular um corpo devolve o começo da fórmula seguinte. -/
private theorem unidade_limpa_pula_corpo_eval (i : ℕ) (xs rest saida : List Simbolo)
    (buffer : Option Simbolo) (hC : Simbolo.fimC ∉ xs) (hF : Simbolo.fimF ∉ xs) :
    (flip Option.bind (step unidadeProgram))^[(xs.length + 1) + (i + 1)]
      (some (unidadeCfg .limpa (xs ++ Simbolo.fimC :: rest) saida
        (List.replicate i ()) buffer)) =
      some (unidadeCfg .inicio rest saida [] (some Simbolo.fimC)) := by
  have hL := unidade_limpa_eval i (xs ++ Simbolo.fimC :: rest) saida buffer
  have hP := unidade_pula_corpo_eval xs rest saida buffer hC hF
  exact unidade_compor (flip Option.bind (step unidadeProgram)) hL hP

/-- A drenagem consome toda a entrada, limpa o buffer e para com o contador vazio. -/
private theorem unidade_drena_halt_eval (entrada saida : List Simbolo)
    (buffer : Option Simbolo) :
    (flip Option.bind (step unidadeProgram))^[entrada.length + 2]
      (some (unidadeCfg .drena entrada saida [] buffer)) =
      some (haltCfg unidadeProgram saida) := by
  induction entrada generalizing buffer with
  | nil => rfl
  | cons a rest ih =>
      have h1 : (flip Option.bind (step unidadeProgram))^[1]
          (some (unidadeCfg .drena (a :: rest) saida [] buffer)) =
          some (unidadeCfg .drena rest saida [] (some a)) := by rfl
      have h := unidade_compor (flip Option.bind (step unidadeProgram)) h1 (ih (some a))
      have hclock : (rest.length + 2) + 1 = (a :: rest).length + 2 := by
        simp only [List.length_cons]
      rw [hclock] at h
      exact h

/-- Execução desde o começo de qualquer fórmula, com contador inicial vazio e cota `4N`. -/
private def unidade_comeco_run (f : FormulaCrua) (buffer : Option Simbolo) :
    EvalsToInTime (step unidadeProgram)
      (unidadeCfg .inicio (codificaSoFormula f) [] [] buffer)
      (some (haltCfg unidadeProgram (palavraDaUnidade (unidade f))))
      (4 * (codificaSoFormula f).length) := by
  induction f generalizing buffer with
  | nil =>
      rw [fita_da_formula]
      have h1 : (flip Option.bind (step unidadeProgram))^[1]
          (some (unidadeCfg .inicio [Simbolo.fimF, Simbolo.sep] [] [] buffer)) =
          some (unidadeCfg .emiteUm [Simbolo.sep] [] [] (some Simbolo.fimF)) := by rfl
      have hU : (flip Option.bind (step unidadeProgram))^[1]
          (some (unidadeCfg .emiteUm [Simbolo.sep] [] [] (some Simbolo.fimF))) =
          some (unidadeCfg .drena [Simbolo.sep] [Simbolo.um] [] (some Simbolo.fimF)) := by rfl
      have hD := unidade_drena_halt_eval [Simbolo.sep] [Simbolo.um] (some Simbolo.fimF)
      have h := unidade_compor (flip Option.bind (step unidadeProgram))
        (unidade_compor (flip Option.bind (step unidadeProgram)) h1 hU) hD
      have hclock : ([Simbolo.sep].length + 2) + (1 + 1) = 5 := by rfl
      rw [hclock] at h
      refine ⟨⟨5, ?_⟩, ?_⟩
      · simpa [unidade, palavraDaUnidade] using h
      · simp only [List.flatMap_nil, List.nil_append, List.length_cons, List.length_nil]
        omega
  | cons C rest ih =>
      rw [fita_cons]
      cases C with
      | nil =>
          have h1 : (flip Option.bind (step unidadeProgram))^[1]
              (some (unidadeCfg .inicio (codificaClausula [] ++ codificaSoFormula rest)
                [] [] buffer)) =
              some (unidadeCfg .inicio (codificaSoFormula rest) [] [] (some Simbolo.fimC)) := by
            rfl
          have h := EvalsToInTime.trans (step unidadeProgram) _ _ _ _ _
            (unidade_evals h1) (ih (some Simbolo.fimC))
          refine ⟨⟨h.steps, ?_⟩, ?_⟩
          · simpa [unidade, unidadeDe] using h.evals_in_steps
          · apply h.steps_le_m.trans
            simp only [codificaClausula, List.flatMap_nil, List.nil_append, List.length_append,
              List.length_cons, List.length_nil]
            omega
      | cons p C =>
          rcases p with ⟨i, b⟩
          cases b with
          | false =>
              let xs : List Simbolo := List.replicate i Simbolo.tick ++ C.flatMap codificaLiteral
              have hclause : codificaClausula ((i, false) :: C) =
                  Simbolo.litF :: xs ++ [Simbolo.fimC] := by
                simp [xs, codificaClausula, codificaLiteral, List.append_assoc]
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
              have h1 : (flip Option.bind (step unidadeProgram))^[1]
                  (some (unidadeCfg .inicio
                    (codificaClausula ((i, false) :: C) ++ codificaSoFormula rest) [] [] buffer)) =
                  some (unidadeCfg .pula (xs ++ Simbolo.fimC :: codificaSoFormula rest)
                    [] [] (some Simbolo.litF)) := by
                rw [hclause]
                simp only [List.cons_append, List.append_assoc]
                rfl
              have hP := unidade_pula_corpo_eval xs (codificaSoFormula rest) []
                (some Simbolo.litF) hxsC hxsF
              have hPrefix := unidade_compor (flip Option.bind (step unidadeProgram)) h1 hP
              have h := EvalsToInTime.trans (step unidadeProgram) _ _ _ _ _
                (unidade_evals hPrefix) (ih (some Simbolo.fimC))
              refine ⟨⟨h.steps, ?_⟩, ?_⟩
              · simpa [unidade, unidadeDe] using h.evals_in_steps
              · apply h.steps_le_m.trans
                rw [hclause]
                simp only [List.length_append, List.length_cons, List.length_nil]
                omega
          | true =>
              cases C with
              | nil =>
                  have hclause : codificaClausula [(i, true)] =
                      Simbolo.litT :: List.replicate i Simbolo.tick ++ [Simbolo.fimC] := by
                    simp [codificaClausula, codificaLiteral]
                  have h1 : (flip Option.bind (step unidadeProgram))^[1]
                      (some (unidadeCfg .inicio
                        (codificaClausula [(i, true)] ++ codificaSoFormula rest) [] [] buffer)) =
                      some (unidadeCfg .ticks
                        (List.replicate i Simbolo.tick ++ Simbolo.fimC :: codificaSoFormula rest)
                        [] [] (some Simbolo.litT)) := by
                    rw [hclause]
                    simp only [List.cons_append, List.append_assoc]
                    rfl
                  have hT := unidade_conta_fimC_eval i (codificaSoFormula rest) [] []
                    (some Simbolo.litT)
                  simp only [List.append_nil] at hT
                  have hE := unidade_emite_ticks_eval i (codificaSoFormula rest) []
                    (some Simbolo.fimC)
                  simp only [List.append_nil] at hE
                  have hD := unidade_drena_halt_eval (codificaSoFormula rest)
                    (List.replicate i Simbolo.tick) (some Simbolo.fimC)
                  have h01 := unidade_compor (flip Option.bind (step unidadeProgram)) h1 hT
                  have h02 := unidade_compor (flip Option.bind (step unidadeProgram)) h01 hE
                  have h := unidade_compor (flip Option.bind (step unidadeProgram)) h02 hD
                  have hclock : ((codificaSoFormula rest).length + 2) +
                      ((2 * i + 1) + ((2 * i + 1) + 1)) =
                      4 * i + (codificaSoFormula rest).length + 5 := by omega
                  rw [hclock] at h
                  have hbound : 4 * i + (codificaSoFormula rest).length + 5 ≤
                      4 * (codificaClausula [(i, true)] ++ codificaSoFormula rest).length := by
                    rw [hclause]
                    simp only [List.length_append, List.length_cons, List.length_replicate,
                      List.length_nil]
                    omega
                  refine ⟨⟨4 * i + (codificaSoFormula rest).length + 5, ?_⟩, ?_⟩
                  · simpa [unidade, unidadeDe, palavraDaUnidade] using h
                  · exact hbound
              | cons p C =>
                  rcases p with ⟨j, b⟩
                  let a : Simbolo := if b then Simbolo.litT else Simbolo.litF
                  let xs : List Simbolo := List.replicate j Simbolo.tick ++ C.flatMap codificaLiteral
                  have haTick : a ≠ Simbolo.tick := by
                    cases b <;> simp [a]
                  have haC : a ≠ Simbolo.fimC := by
                    cases b <;> simp [a]
                  have hclause : codificaClausula ((i, true) :: (j, b) :: C) =
                      Simbolo.litT :: List.replicate i Simbolo.tick ++ a :: xs ++ [Simbolo.fimC] := by
                    cases b <;>
                      simp [a, xs, codificaClausula, codificaLiteral, List.append_assoc]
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
                  have h1 : (flip Option.bind (step unidadeProgram))^[1]
                      (some (unidadeCfg .inicio
                        (codificaClausula ((i, true) :: (j, b) :: C) ++ codificaSoFormula rest)
                        [] [] buffer)) =
                      some (unidadeCfg .ticks
                        (List.replicate i Simbolo.tick ++ a ::
                          (xs ++ Simbolo.fimC :: codificaSoFormula rest))
                        [] [] (some Simbolo.litT)) := by
                    rw [hclause]
                    simp only [List.cons_append, List.append_assoc]
                    rfl
                  have hT := unidade_conta_outro_eval i a
                    (xs ++ Simbolo.fimC :: codificaSoFormula rest) [] [] (some Simbolo.litT)
                    haTick haC
                  simp only [List.append_nil] at hT
                  have hLP := unidade_limpa_pula_corpo_eval i xs (codificaSoFormula rest) []
                    (some a) hxsC hxsF
                  have h01 := unidade_compor (flip Option.bind (step unidadeProgram)) h1 hT
                  have hPrefix := unidade_compor (flip Option.bind (step unidadeProgram)) h01 hLP
                  have h := EvalsToInTime.trans (step unidadeProgram) _ _ _ _ _
                    (unidade_evals hPrefix) (ih (some Simbolo.fimC))
                  refine ⟨⟨h.steps, ?_⟩, ?_⟩
                  · simpa [unidade, unidadeDe] using h.evals_in_steps
                  · apply h.steps_le_m.trans
                    rw [hclause]
                    simp only [List.length_append, List.length_cons, List.length_replicate,
                      List.length_nil]
                    omega

/-- Execução da passada em toda fórmula tipada, com contador e buffer limpos na parada. -/
def unidade_run (f : FormulaCrua) :
    EvalsToInTime (step unidadeProgram)
      (initialCfg unidadeProgram (codificaSoFormula f))
      (some (haltCfg unidadeProgram (palavraDaUnidade (unidade f))))
      (4 * (codificaSoFormula f).length) := by
  exact unidade_comeco_run f none

/-- A passada da unidade tem TM2 de tempo polinomial, com relógio `4N`. -/
noncomputable def unidade_computaEmTempoPolinomial :
    TM2ComputableInPolyTime codificaSoFormula id
      (fun f : FormulaCrua => palavraDaUnidade (unidade f)) := by
  let tempo : Polynomial ℕ := 4 * Polynomial.X
  refine
    { tm := compile unidadeProgram
      inputAlphabet := Equiv.refl _
      outputAlphabet := Equiv.refl _
      time := tempo
      outputsFun := ?_ }
  intro f
  have h := compile_evalsToInTime unidadeProgram (unidade_run f)
  simp only [compile, Equiv.refl, List.map_id]
  have hcompiled : Turing.TM2OutputsInTime (compile unidadeProgram)
      (codificaSoFormula f) (some (palavraDaUnidade (unidade f)))
      (4 * (codificaSoFormula f).length) := by
    unfold Turing.TM2OutputsInTime
    simp only [Option.map_some]
    rw [← encodeCfg_initialCfg, ← encodeCfg_haltCfg]
    exact h
  refine ⟨hcompiled.toEvalsTo, hcompiled.steps_le_m.trans ?_⟩
  simp [tempo, Polynomial.eval_mul, Polynomial.eval_ofNat, Polynomial.eval_X]

/-- A passada da fita da fórmula à palavra da primeira unidade positiva existe. -/
theorem a_passada_da_unidade : PassadaDaUnidade :=
  ⟨unidade_computaEmTempoPolinomial⟩

end TGLExt.APassadaDaUnidade
