import TGLExt.OLacoDoPomboDadoOPasso

set_option autoImplicit false

/-!
# O valor proposto de `k` na fita

`contadorPropostoNaFita` leva a fita `codificaSoFormula f` a `contadorProposto f`
(`contadorPropostoNaFita_codifica`), o contador, com o separador, da metade do comprimento da
primeira cláusula, e zero na fórmula vazia: uma marca a cada dois marcadores `litT`/`litF` antes
do primeiro `fimC` ou `fimF`, sem contar as marcas dos índices, e depois o separador. A máquina
direta devolve a palavra reversa em no máximo `2·|entrada| + 4` passos, e a composição com a
inversão dá a TM2 de tempo polinomial `codificaSoFormula f ↦ contadorProposto f`
(`contadorProposto_computaEmTempoPolinomial`).
-/

namespace TGLExt.ContadorProposto

open StateTransition
open TGLExt.PonteCookLevin TGLExt.APonteAoTM2 TGLExt.AFronteiraNaLinguaClassica
open TGLExt.PomboBinarioNaFita TGLExt.OLacoDoPomboDadoOPasso
open CLRS.Chapter34.Turing.PolyBuilder

/-- Os únicos símbolos que representam um literal da cláusula. -/
def ehMarcador : Simbolo → Bool
  | .litT | .litF => true
  | _ => false

/-- Terminadores que encerram a contagem da primeira cláusula. -/
def ehTerminador : Simbolo → Bool
  | .fimC | .fimF => true
  | _ => false

/-- Ticks emitidos pelos marcadores; a paridade registra um marcador pendente. -/
def contaMarcadores (paridade : Bool) : List Simbolo → List Simbolo
  | [] => []
  | a :: rest =>
      if ehMarcador a then
        if paridade then Simbolo.tick :: contaMarcadores false rest
        else contaMarcadores true rest
      else if ehTerminador a then [] else contaMarcadores paridade rest

/-- O contador na fita, em toda palavra: as marcas de `contaMarcadores false` e o separador. -/
def contadorPropostoNaFita (entrada : List Simbolo) : List Simbolo :=
  contaMarcadores false entrada ++ [Simbolo.sep]

/-- Controle finito: apenas a paridade é armazenada. -/
inductive ContadorLabel : Type
  | le (paridade : Bool) | emiteTick | drena | emiteSep | fim
  deriving DecidableEq, Fintype

/-- Programa reverso: cada marcador par emite um tick; o resto é drenado. -/
def contadorProgram : Program Simbolo Simbolo where
  Label := ContadorLabel
  main := .le false
  op
    | .le paridade => .popInput .emiteSep fun s =>
        if ehMarcador s then
          if paridade then .emiteTick else .le true
        else if ehTerminador s then .drena else .le paridade
    | .emiteTick => .pushOutput .tick (.le false)
    | .drena => .popInput .emiteSep (fun _ => .drena)
    | .emiteSep => .pushOutput .sep .fim
    | .fim => .halt

/-- Configuração sem trabalho nem contadores auxiliares. -/
def contadorCfg (rotulo : ContadorLabel) (entrada saida : List Simbolo)
    (buffer : Option Simbolo := none) : BuilderCfg contadorProgram :=
  { initialCfg contadorProgram entrada with
    label := some rotulo
    buffer₁ := buffer
    output := saida }

private theorem contador_compor {α : Type} (F : Option α → Option α)
    {n m : ℕ} {x y z : Option α}
    (hxy : F^[n] x = y) (hyz : F^[m] y = z) : F^[m + n] x = z := by
  rw [Function.iterate_add_apply, hxy, hyz]

/-- Drenagem completa depois do terminador, com buffer limpo. -/
private theorem contador_drena_eval (entrada saida : List Simbolo) (buffer : Option Simbolo) :
    (flip Option.bind (step contadorProgram))^[entrada.length + 1]
      (some (contadorCfg .drena entrada saida buffer)) =
      some (contadorCfg .emiteSep [] saida none) := by
  induction entrada generalizing buffer with
  | nil => rfl
  | cons a entrada ih =>
      rw [List.length_cons, show entrada.length + 1 + 1 =
        (entrada.length + 1) + 1 by omega]
      have h1 : (flip Option.bind (step contadorProgram))^[1]
          (some (contadorCfg .drena (a :: entrada) saida buffer)) =
          some (contadorCfg .drena entrada saida (some a)) := by rfl
      exact contador_compor (flip Option.bind (step contadorProgram)) h1 (ih (some a))

/-- Execução da contagem em toda palavra, com cota linear folgada. -/
def contaMarcadores_run (paridade : Bool) (entrada saida : List Simbolo)
    (buffer : Option Simbolo) :
    EvalsToInTime (step contadorProgram)
      (contadorCfg (.le paridade) entrada saida buffer)
      (some (haltCfg contadorProgram
        (Simbolo.sep :: (contaMarcadores paridade entrada).reverse ++ saida)))
      (2 * entrada.length + 4) := by
  induction entrada generalizing paridade saida buffer with
  | nil =>
      refine ⟨⟨3, by rfl⟩, ?_⟩
      simp
  | cons a rest ih =>
      by_cases hm : ehMarcador a
      · cases paridade with
        | false =>
            have h1 : (flip Option.bind (step contadorProgram))^[1]
                (some (contadorCfg (.le false) (a :: rest) saida buffer)) =
                some (contadorCfg (.le true) rest saida (some a)) := by
              simp [contadorCfg, contadorProgram, initialCfg, step, stepOp, flip, hm]
            have h1E : EvalsToInTime (step contadorProgram)
                (contadorCfg (.le false) (a :: rest) saida buffer)
                (some (contadorCfg (.le true) rest saida (some a))) 1 := ⟨⟨1, h1⟩, le_rfl⟩
            have h := EvalsToInTime.trans (step contadorProgram) _ _ _ _ _
              h1E (ih true saida (some a))
            refine ⟨⟨h.steps, ?_⟩, ?_⟩
            · simpa [contaMarcadores, hm] using h.evals_in_steps
            · apply h.steps_le_m.trans
              simp only [List.length_cons]
              omega
        | true =>
            have h2 : (flip Option.bind (step contadorProgram))^[2]
                (some (contadorCfg (.le true) (a :: rest) saida buffer)) =
                some (contadorCfg (.le false) rest (Simbolo.tick :: saida) (some a)) := by
              simp [contadorCfg, contadorProgram, initialCfg, step, stepOp, flip, hm,
                Function.iterate_succ_apply]
            have h2E : EvalsToInTime (step contadorProgram)
                (contadorCfg (.le true) (a :: rest) saida buffer)
                (some (contadorCfg (.le false) rest (Simbolo.tick :: saida) (some a))) 2 :=
              ⟨⟨2, h2⟩, le_rfl⟩
            have h := EvalsToInTime.trans (step contadorProgram) _ _ _ _ _
              h2E (ih false (Simbolo.tick :: saida) (some a))
            refine ⟨⟨h.steps, ?_⟩, ?_⟩
            · simpa [contaMarcadores, hm, List.reverse_append, List.append_assoc] using
                h.evals_in_steps
            · apply h.steps_le_m.trans
              simp only [List.length_cons]
              omega
      · by_cases ht : ehTerminador a
        · have h1 : (flip Option.bind (step contadorProgram))^[1]
              (some (contadorCfg (.le paridade) (a :: rest) saida buffer)) =
              some (contadorCfg .drena rest saida (some a)) := by
            simp [contadorCfg, contadorProgram, initialCfg, step, stepOp, flip, hm, ht]
          have hD := contador_drena_eval rest saida (some a)
          have hS : (flip Option.bind (step contadorProgram))^[1]
              (some (contadorCfg .emiteSep [] saida none)) =
              some (contadorCfg .fim [] (Simbolo.sep :: saida) none) := by rfl
          have hZ : (flip Option.bind (step contadorProgram))^[1]
              (some (contadorCfg .fim [] (Simbolo.sep :: saida) none)) =
              some (haltCfg contadorProgram (Simbolo.sep :: saida)) := by rfl
          have h := contador_compor (flip Option.bind (step contadorProgram))
            (contador_compor (flip Option.bind (step contadorProgram))
              (contador_compor (flip Option.bind (step contadorProgram)) h1 hD) hS) hZ
          have hclock : 1 + (1 + (rest.length + 1 + 1)) = rest.length + 4 := by omega
          rw [hclock] at h
          refine ⟨⟨rest.length + 4, ?_⟩, ?_⟩
          · simpa [contaMarcadores, hm, ht] using h
          · simp only [List.length_cons]
            omega
        · have h1 : (flip Option.bind (step contadorProgram))^[1]
              (some (contadorCfg (.le paridade) (a :: rest) saida buffer)) =
              some (contadorCfg (.le paridade) rest saida (some a)) := by
            simp [contadorCfg, contadorProgram, initialCfg, step, stepOp, flip, hm, ht]
          have h1E : EvalsToInTime (step contadorProgram)
              (contadorCfg (.le paridade) (a :: rest) saida buffer)
              (some (contadorCfg (.le paridade) rest saida (some a))) 1 := ⟨⟨1, h1⟩, le_rfl⟩
          have h := EvalsToInTime.trans (step contadorProgram) _ _ _ _ _
            h1E (ih paridade saida (some a))
          refine ⟨⟨h.steps, ?_⟩, ?_⟩
          · simpa [contaMarcadores, hm, ht] using h.evals_in_steps
          · apply h.steps_le_m.trans
            simp only [List.length_cons]
            omega

/-- Ticks numéricos de índices não alteram a contagem nem a paridade. -/
theorem contaMarcadores_ticks (n : ℕ) (paridade : Bool) (rest : List Simbolo) :
    contaMarcadores paridade (List.replicate n Simbolo.tick ++ rest) =
      contaMarcadores paridade rest := by
  induction n with
  | zero => rfl
  | succ n ih =>
      simpa [List.replicate_succ, contaMarcadores, ehMarcador, ehTerminador] using ih

/-- Contagem de uma cláusula codificada, com qualquer paridade inicial. -/
theorem contaMarcadores_corpo (C : List (ℕ × Bool)) (paridade : Bool) (rest : List Simbolo) :
    contaMarcadores paridade (C.flatMap codificaLiteral ++ Simbolo.fimC :: rest) =
      List.replicate ((C.length + if paridade then 1 else 0) / 2) Simbolo.tick := by
  induction C generalizing paridade with
  | nil => cases paridade <;> rfl
  | cons p C ih =>
      rcases p with ⟨n, b⟩
      cases paridade with
      | false =>
          cases b <;>
            simp [codificaLiteral, contaMarcadores, ehMarcador,
              contaMarcadores_ticks, ih]
      | true =>
          have hdiv : (C.length + 1 + 1) / 2 = C.length / 2 + 1 := by omega
          cases b <;>
            simp [codificaLiteral, contaMarcadores, ehMarcador,
              contaMarcadores_ticks, ih, List.replicate_succ, hdiv]

/-- A contagem na fita canônica é exatamente o contador proposto. -/
theorem contadorPropostoNaFita_codifica (f : FormulaCrua) :
    contadorPropostoNaFita (codificaSoFormula f) = contadorProposto f := by
  cases f with
  | nil => rfl
  | cons C rest =>
      have h := congrArg (fun w => w ++ [Simbolo.sep])
        (contaMarcadores_corpo C false (codificaSoFormula rest))
      simpa [contadorPropostoNaFita, contadorProposto, candidatoK, codificaSoFormula,
        codificaEntrada, codificaFormula, codificaBits, codificaClausula,
        codificaContadorPombo, List.append_assoc] using h

/-- Execução reversa da saída já separada, no codec de fórmulas. -/
def contadorPropostoNaFitaReversa_run (entrada : List Simbolo) :
    EvalsToInTime (step contadorProgram)
      (initialCfg contadorProgram entrada)
      (some (haltCfg contadorProgram (contadorPropostoNaFita entrada).reverse))
      (2 * entrada.length + 4) := by
  simpa [contadorPropostoNaFita, contadorCfg, initialCfg, contadorProgram,
    List.reverse_append] using contaMarcadores_run false entrada [] none

/-- Máquina reversa polinomial do contador, com relógio `2N+4`. -/
noncomputable def contadorPropostoNaFitaReversa_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime id id
      (fun w => (contadorPropostoNaFita w).reverse) := by
  let tempo : Polynomial ℕ := 2 * Polynomial.X + 4
  refine
    { tm := compile contadorProgram
      inputAlphabet := Equiv.refl _
      outputAlphabet := Equiv.refl _
      time := tempo
      outputsFun := ?_ }
  intro entrada
  have h := compile_evalsToInTime contadorProgram (contadorPropostoNaFitaReversa_run entrada)
  simp only [compile, Equiv.refl, List.map_id]
  have hcompiled : Turing.TM2OutputsInTime (compile contadorProgram)
      entrada (some (contadorPropostoNaFita entrada).reverse) (2 * entrada.length + 4) := by
    unfold Turing.TM2OutputsInTime
    simp only [Option.map_some]
    rw [← encodeCfg_initialCfg, ← encodeCfg_haltCfg]
    exact h
  refine ⟨hcompiled.toEvalsTo, hcompiled.steps_le_m.trans ?_⟩
  simp [tempo, Polynomial.eval_add, Polynomial.eval_mul, Polynomial.eval_ofNat,
    Polynomial.eval_X]

/-- O contador na fita em ordem canônica. -/
noncomputable def contadorPropostoNaFita_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime id id contadorPropostoNaFita := by
  let composed := Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch
    contadorPropostoNaFitaReversa_computaEmTempoPolinomial
    (reverse_computableInPolyTime (Γ := Simbolo))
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

/-- TM2 de tempo polinomial de `codificaSoFormula f` a `contadorProposto f`: o contador, com o
separador, da metade do comprimento da primeira cláusula. -/
noncomputable def contadorProposto_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime codificaSoFormula id
      TGLExt.OLacoDoPomboDadoOPasso.contadorProposto := by
  let M := contadorPropostoNaFita_computaEmTempoPolinomial
  refine
    { tm := M.tm
      inputAlphabet := M.inputAlphabet
      outputAlphabet := M.outputAlphabet
      time := M.time
      outputsFun := ?_ }
  intro f
  have h := M.outputsFun (codificaSoFormula f)
  rw [contadorPropostoNaFita_codifica] at h
  exact h

end TGLExt.ContadorProposto
