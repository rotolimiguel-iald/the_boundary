import TGLExt.HornDadasAsPassadas

set_option autoImplicit false

/-!
# A passada do filtro marcado

A entrada contém as cláusulas e os lados em ordem reversa. A saída começa com `sep` e `fimF`.
Um bloco marcado `um` é descartado. Em um bloco `fimC`, o terminador é emitido; cada lado marcado
`zero` é omitido e cada lado restante tem seus ticks emitidos antes da cabeça. Como `pushOutput`
acrescenta à esquerda, a saída final já é a fita canônica da fórmula filtrada.

Prova-se `filtro_run`: de `formulaMarcada (o, f)`, a máquina para com a fita de
`propagaCom o f` na saída em no máximo `3 · |formulaMarcada (o, f)| + 4` passos; daí
`a_passada_do_filtro : PassadaDoFiltro`.
-/

namespace TGLExt.APassadaDoFiltro

open Turing
open CLRS.Chapter34.Turing.PolyBuilder
open StateTransition
open TGLExt.PonteCookLevin TGLExt.APonteAoTM2 TGLExt.AFronteiraNaLinguaClassica
open TGLExt.ABaseDeHorn TGLExt.HornDadasAsPassadas

/-- Controle finito; apenas cabeças e símbolos já lidos aparecem nos rótulos. -/
inductive FiltroLabel : Type
  | empurraSep | empurraFimF | inicio | emiteFimC
  | ticks (cabeca : Simbolo) | emiteTick (cabeca : Simbolo)
  | emiteCabeca (cabeca proximo : Simbolo) | emiteCabecaFinal (cabeca : Simbolo)
  | pendente (proximo : Simbolo) | pulaZero | descarta | fim
  deriving DecidableEq, Fintype

/-- O símbolo já lido determina a próxima fase sem devolver nada à entrada. -/
private def despacha : Simbolo → FiltroLabel
  | .zero => .pulaZero
  | .um => .descarta
  | .litT => .ticks .litT
  | .litF => .ticks .litF
  | .fimC => .emiteFimC
  | _ => .inicio

/-- Programa reversor do filtro, sem trabalho e sem contadores. -/
def filtroProgram : Program Simbolo Simbolo where
  Label := FiltroLabel
  main := .empurraSep
  op
    | .empurraSep => .pushOutput .sep .empurraFimF
    | .empurraFimF => .pushOutput .fimF .inicio
    | .inicio => .popInput .fim (fun s => despacha s)
    | .emiteFimC => .pushOutput .fimC .inicio
    | .ticks cabeca => .popInput (.emiteCabecaFinal cabeca) fun
        | .tick => .emiteTick cabeca
        | s => .emiteCabeca cabeca s
    | .emiteTick cabeca => .pushOutput .tick (.ticks cabeca)
    | .emiteCabeca cabeca proximo => .pushOutput cabeca (.pendente proximo)
    | .emiteCabecaFinal cabeca => .pushOutput cabeca .fim
    | .pendente proximo => .jump (despacha proximo)
    | .pulaZero => .popInput .fim fun
        | .tick => .pulaZero
        | s => despacha s
    | .descarta => .popInput .fim fun
        | .fimC => .emiteFimC
        | _ => .descarta
    | .fim => .halt

/-- Configuração sem trabalho nem contadores, com entrada, saída e buffer explícitos. -/
def filtroCfg (rotulo : FiltroLabel) (entrada saida : List Simbolo)
    (buffer : Option Simbolo := none) : BuilderCfg filtroProgram :=
  { initialCfg filtroProgram entrada with
    label := some rotulo
    buffer₁ := buffer
    output := saida }

private theorem filtro_compor {α : Type} (F : Option α → Option α)
    {n m : ℕ} {x y z : Option α}
    (hxy : F^[n] x = y) (hyz : F^[m] y = z) : F^[m + n] x = z := by
  rw [Function.iterate_add_apply, hxy, hyz]

private def filtro_evals {c d : BuilderCfg filtroProgram} {n : ℕ}
    (h : (flip Option.bind (step filtroProgram))^[n] (some c) = some d) :
    EvalsToInTime (step filtroProgram) c (some d) n :=
  ⟨⟨n, h⟩, le_rfl⟩

/-! As quatro fases funcionais acompanham exatamente as quatro fases do controle. -/
mutual
  private def filtroInicio : List Simbolo → List Simbolo → List Simbolo
    | [], saida => saida
    | s :: rest, saida =>
        match s with
        | .zero => filtroZero rest saida
        | .um => filtroDescarta rest saida
        | .litT => filtroTicks .litT rest saida
        | .litF => filtroTicks .litF rest saida
        | .fimC => filtroInicio rest (Simbolo.fimC :: saida)
        | _ => filtroInicio rest saida

  private def filtroTicks (cabeca : Simbolo) : List Simbolo → List Simbolo → List Simbolo
    | [], saida => cabeca :: saida
    | s :: rest, saida =>
        match s with
        | .tick => filtroTicks cabeca rest (Simbolo.tick :: saida)
        | .zero => filtroZero rest (cabeca :: saida)
        | .um => filtroDescarta rest (cabeca :: saida)
        | .litT => filtroTicks .litT rest (cabeca :: saida)
        | .litF => filtroTicks .litF rest (cabeca :: saida)
        | .fimC => filtroInicio rest (Simbolo.fimC :: cabeca :: saida)
        | _ => filtroInicio rest (cabeca :: saida)

  private def filtroZero : List Simbolo → List Simbolo → List Simbolo
    | [], saida => saida
    | s :: rest, saida =>
        match s with
        | .tick => filtroZero rest saida
        | .zero => filtroZero rest saida
        | .um => filtroDescarta rest saida
        | .litT => filtroTicks .litT rest saida
        | .litF => filtroTicks .litF rest saida
        | .fimC => filtroInicio rest (Simbolo.fimC :: saida)
        | _ => filtroInicio rest saida

  private def filtroDescarta : List Simbolo → List Simbolo → List Simbolo
    | [], saida => saida
    | s :: rest, saida =>
        match s with
        | .fimC => filtroInicio rest (Simbolo.fimC :: saida)
        | _ => filtroDescarta rest saida
end

attribute [simp] filtroInicio filtroTicks filtroZero filtroDescarta

/-- A função total da máquina, incluindo os dois símbolos iniciais da saída. -/
private def filtroNaFita (entrada : List Simbolo) : List Simbolo :=
  filtroInicio entrada [Simbolo.fimF, Simbolo.sep]

/-! Execução total das fases; cada chamada recursiva consome um símbolo da entrada. -/
mutual
  private def filtroInicio_run (entrada saida : List Simbolo) (buffer : Option Simbolo) :
      EvalsToInTime (step filtroProgram)
        (filtroCfg .inicio entrada saida buffer)
        (some (haltCfg filtroProgram (filtroInicio entrada saida)))
        (3 * entrada.length + 2) := by
    cases entrada with
    | nil => exact ⟨⟨2, by simp [Function.iterate_succ_apply, filtroCfg, filtroProgram, initialCfg, step, stepOp, flip, haltCfg]⟩, le_rfl⟩
    | cons s rest =>
        cases s with
        | zero =>
            have h1 : (flip Option.bind (step filtroProgram))^[1]
                (some (filtroCfg .inicio (Simbolo.zero :: rest) saida buffer)) =
                some (filtroCfg .pulaZero rest saida (some Simbolo.zero)) := by rfl
            have h := EvalsToInTime.trans (step filtroProgram) _ _ _ _ _
              (filtro_evals h1) (filtroZero_run rest saida (some Simbolo.zero))
            refine ⟨⟨h.steps, by simpa using h.evals_in_steps⟩, ?_⟩
            apply h.steps_le_m.trans
            simp only [List.length_cons]
            omega
        | um =>
            have h1 : (flip Option.bind (step filtroProgram))^[1]
                (some (filtroCfg .inicio (Simbolo.um :: rest) saida buffer)) =
                some (filtroCfg .descarta rest saida (some Simbolo.um)) := by rfl
            have h := EvalsToInTime.trans (step filtroProgram) _ _ _ _ _
              (filtro_evals h1) (filtroDescarta_run rest saida (some Simbolo.um))
            refine ⟨⟨h.steps, by simpa using h.evals_in_steps⟩, ?_⟩
            apply h.steps_le_m.trans
            simp only [List.length_cons]
            omega
        | tick =>
            have h1 : (flip Option.bind (step filtroProgram))^[1]
                (some (filtroCfg .inicio (Simbolo.tick :: rest) saida buffer)) =
                some (filtroCfg .inicio rest saida (some Simbolo.tick)) := by rfl
            have h := EvalsToInTime.trans (step filtroProgram) _ _ _ _ _
              (filtro_evals h1) (filtroInicio_run rest saida (some Simbolo.tick))
            refine ⟨⟨h.steps, by simpa using h.evals_in_steps⟩, ?_⟩
            apply h.steps_le_m.trans
            simp only [List.length_cons]
            omega
        | litT =>
            have h1 : (flip Option.bind (step filtroProgram))^[1]
                (some (filtroCfg .inicio (Simbolo.litT :: rest) saida buffer)) =
                some (filtroCfg (.ticks Simbolo.litT) rest saida (some Simbolo.litT)) := by rfl
            have h := EvalsToInTime.trans (step filtroProgram) _ _ _ _ _
              (filtro_evals h1) (filtroTicks_run Simbolo.litT rest saida (some Simbolo.litT))
            refine ⟨⟨h.steps, by simpa using h.evals_in_steps⟩, ?_⟩
            apply h.steps_le_m.trans
            simp only [List.length_cons]
            omega
        | litF =>
            have h1 : (flip Option.bind (step filtroProgram))^[1]
                (some (filtroCfg .inicio (Simbolo.litF :: rest) saida buffer)) =
                some (filtroCfg (.ticks Simbolo.litF) rest saida (some Simbolo.litF)) := by rfl
            have h := EvalsToInTime.trans (step filtroProgram) _ _ _ _ _
              (filtro_evals h1) (filtroTicks_run Simbolo.litF rest saida (some Simbolo.litF))
            refine ⟨⟨h.steps, by simpa using h.evals_in_steps⟩, ?_⟩
            apply h.steps_le_m.trans
            simp only [List.length_cons]
            omega
        | fimC =>
            have h2 : (flip Option.bind (step filtroProgram))^[2]
                (some (filtroCfg .inicio (Simbolo.fimC :: rest) saida buffer)) =
                some (filtroCfg .inicio rest (Simbolo.fimC :: saida) (some Simbolo.fimC)) := by rfl
            have h := EvalsToInTime.trans (step filtroProgram) _ _ _ _ _
              (filtro_evals h2) (filtroInicio_run rest (Simbolo.fimC :: saida) (some Simbolo.fimC))
            refine ⟨⟨h.steps, by simpa using h.evals_in_steps⟩, ?_⟩
            apply h.steps_le_m.trans
            simp only [List.length_cons]
            omega
        | fimF =>
            have h1 : (flip Option.bind (step filtroProgram))^[1]
                (some (filtroCfg .inicio (Simbolo.fimF :: rest) saida buffer)) =
                some (filtroCfg .inicio rest saida (some Simbolo.fimF)) := by rfl
            have h := EvalsToInTime.trans (step filtroProgram) _ _ _ _ _
              (filtro_evals h1) (filtroInicio_run rest saida (some Simbolo.fimF))
            refine ⟨⟨h.steps, by simpa using h.evals_in_steps⟩, ?_⟩
            apply h.steps_le_m.trans
            simp only [List.length_cons]
            omega
        | sep =>
            have h1 : (flip Option.bind (step filtroProgram))^[1]
                (some (filtroCfg .inicio (Simbolo.sep :: rest) saida buffer)) =
                some (filtroCfg .inicio rest saida (some Simbolo.sep)) := by rfl
            have h := EvalsToInTime.trans (step filtroProgram) _ _ _ _ _
              (filtro_evals h1) (filtroInicio_run rest saida (some Simbolo.sep))
            refine ⟨⟨h.steps, by simpa using h.evals_in_steps⟩, ?_⟩
            apply h.steps_le_m.trans
            simp only [List.length_cons]
            omega
  termination_by structural entrada

  private def filtroTicks_run (cabeca : Simbolo) (entrada saida : List Simbolo)
      (buffer : Option Simbolo) :
      EvalsToInTime (step filtroProgram)
        (filtroCfg (.ticks cabeca) entrada saida buffer)
        (some (haltCfg filtroProgram (filtroTicks cabeca entrada saida)))
        (3 * entrada.length + 4) := by
    cases entrada with
    | nil => exact ⟨⟨3, by simp [Function.iterate_succ_apply, filtroCfg, filtroProgram, initialCfg, step, stepOp, flip, haltCfg]⟩, by simp⟩
    | cons s rest =>
        cases s with
        | zero =>
            have h3 : (flip Option.bind (step filtroProgram))^[3]
                (some (filtroCfg (.ticks cabeca) (Simbolo.zero :: rest) saida buffer)) =
                some (filtroCfg .pulaZero rest (cabeca :: saida) (some Simbolo.zero)) := by rfl
            have h := EvalsToInTime.trans (step filtroProgram) _ _ _ _ _
              (filtro_evals h3) (filtroZero_run rest (cabeca :: saida) (some Simbolo.zero))
            refine ⟨⟨h.steps, by simpa using h.evals_in_steps⟩, ?_⟩
            apply h.steps_le_m.trans
            simp only [List.length_cons]
            omega
        | um =>
            have h3 : (flip Option.bind (step filtroProgram))^[3]
                (some (filtroCfg (.ticks cabeca) (Simbolo.um :: rest) saida buffer)) =
                some (filtroCfg .descarta rest (cabeca :: saida) (some Simbolo.um)) := by rfl
            have h := EvalsToInTime.trans (step filtroProgram) _ _ _ _ _
              (filtro_evals h3) (filtroDescarta_run rest (cabeca :: saida) (some Simbolo.um))
            refine ⟨⟨h.steps, by simpa using h.evals_in_steps⟩, ?_⟩
            apply h.steps_le_m.trans
            simp only [List.length_cons]
            omega
        | tick =>
            have h2 : (flip Option.bind (step filtroProgram))^[2]
                (some (filtroCfg (.ticks cabeca) (Simbolo.tick :: rest) saida buffer)) =
                some (filtroCfg (.ticks cabeca) rest (Simbolo.tick :: saida)
                  (some Simbolo.tick)) := by rfl
            have h := EvalsToInTime.trans (step filtroProgram) _ _ _ _ _
              (filtro_evals h2)
              (filtroTicks_run cabeca rest (Simbolo.tick :: saida) (some Simbolo.tick))
            refine ⟨⟨h.steps, by simpa using h.evals_in_steps⟩, ?_⟩
            apply h.steps_le_m.trans
            simp only [List.length_cons]
            omega
        | litT =>
            have h3 : (flip Option.bind (step filtroProgram))^[3]
                (some (filtroCfg (.ticks cabeca) (Simbolo.litT :: rest) saida buffer)) =
                some (filtroCfg (.ticks Simbolo.litT) rest (cabeca :: saida)
                  (some Simbolo.litT)) := by rfl
            have h := EvalsToInTime.trans (step filtroProgram) _ _ _ _ _
              (filtro_evals h3)
              (filtroTicks_run Simbolo.litT rest (cabeca :: saida) (some Simbolo.litT))
            refine ⟨⟨h.steps, by simpa using h.evals_in_steps⟩, ?_⟩
            apply h.steps_le_m.trans
            simp only [List.length_cons]
            omega
        | litF =>
            have h3 : (flip Option.bind (step filtroProgram))^[3]
                (some (filtroCfg (.ticks cabeca) (Simbolo.litF :: rest) saida buffer)) =
                some (filtroCfg (.ticks Simbolo.litF) rest (cabeca :: saida)
                  (some Simbolo.litF)) := by rfl
            have h := EvalsToInTime.trans (step filtroProgram) _ _ _ _ _
              (filtro_evals h3)
              (filtroTicks_run Simbolo.litF rest (cabeca :: saida) (some Simbolo.litF))
            refine ⟨⟨h.steps, by simpa using h.evals_in_steps⟩, ?_⟩
            apply h.steps_le_m.trans
            simp only [List.length_cons]
            omega
        | fimC =>
            have h4 : (flip Option.bind (step filtroProgram))^[4]
                (some (filtroCfg (.ticks cabeca) (Simbolo.fimC :: rest) saida buffer)) =
                some (filtroCfg .inicio rest (Simbolo.fimC :: cabeca :: saida)
                  (some Simbolo.fimC)) := by rfl
            have h := EvalsToInTime.trans (step filtroProgram) _ _ _ _ _
              (filtro_evals h4)
              (filtroInicio_run rest (Simbolo.fimC :: cabeca :: saida) (some Simbolo.fimC))
            refine ⟨⟨h.steps, by simpa using h.evals_in_steps⟩, ?_⟩
            apply h.steps_le_m.trans
            simp only [List.length_cons]
            omega
        | fimF =>
            have h3 : (flip Option.bind (step filtroProgram))^[3]
                (some (filtroCfg (.ticks cabeca) (Simbolo.fimF :: rest) saida buffer)) =
                some (filtroCfg .inicio rest (cabeca :: saida) (some Simbolo.fimF)) := by rfl
            have h := EvalsToInTime.trans (step filtroProgram) _ _ _ _ _
              (filtro_evals h3) (filtroInicio_run rest (cabeca :: saida) (some Simbolo.fimF))
            refine ⟨⟨h.steps, by simpa using h.evals_in_steps⟩, ?_⟩
            apply h.steps_le_m.trans
            simp only [List.length_cons]
            omega
        | sep =>
            have h3 : (flip Option.bind (step filtroProgram))^[3]
                (some (filtroCfg (.ticks cabeca) (Simbolo.sep :: rest) saida buffer)) =
                some (filtroCfg .inicio rest (cabeca :: saida) (some Simbolo.sep)) := by rfl
            have h := EvalsToInTime.trans (step filtroProgram) _ _ _ _ _
              (filtro_evals h3) (filtroInicio_run rest (cabeca :: saida) (some Simbolo.sep))
            refine ⟨⟨h.steps, by simpa using h.evals_in_steps⟩, ?_⟩
            apply h.steps_le_m.trans
            simp only [List.length_cons]
            omega
  termination_by structural entrada

  private def filtroZero_run (entrada saida : List Simbolo) (buffer : Option Simbolo) :
      EvalsToInTime (step filtroProgram)
        (filtroCfg .pulaZero entrada saida buffer)
        (some (haltCfg filtroProgram (filtroZero entrada saida)))
        (3 * entrada.length + 2) := by
    cases entrada with
    | nil => exact ⟨⟨2, by simp [Function.iterate_succ_apply, filtroCfg, filtroProgram, initialCfg, step, stepOp, flip, haltCfg]⟩, le_rfl⟩
    | cons s rest =>
        cases s with
        | zero =>
            have h1 : (flip Option.bind (step filtroProgram))^[1]
                (some (filtroCfg .pulaZero (Simbolo.zero :: rest) saida buffer)) =
                some (filtroCfg .pulaZero rest saida (some Simbolo.zero)) := by rfl
            have h := EvalsToInTime.trans (step filtroProgram) _ _ _ _ _
              (filtro_evals h1) (filtroZero_run rest saida (some Simbolo.zero))
            refine ⟨⟨h.steps, by simpa using h.evals_in_steps⟩, ?_⟩
            apply h.steps_le_m.trans
            simp only [List.length_cons]
            omega
        | um =>
            have h1 : (flip Option.bind (step filtroProgram))^[1]
                (some (filtroCfg .pulaZero (Simbolo.um :: rest) saida buffer)) =
                some (filtroCfg .descarta rest saida (some Simbolo.um)) := by rfl
            have h := EvalsToInTime.trans (step filtroProgram) _ _ _ _ _
              (filtro_evals h1) (filtroDescarta_run rest saida (some Simbolo.um))
            refine ⟨⟨h.steps, by simpa using h.evals_in_steps⟩, ?_⟩
            apply h.steps_le_m.trans
            simp only [List.length_cons]
            omega
        | tick =>
            have h1 : (flip Option.bind (step filtroProgram))^[1]
                (some (filtroCfg .pulaZero (Simbolo.tick :: rest) saida buffer)) =
                some (filtroCfg .pulaZero rest saida (some Simbolo.tick)) := by rfl
            have h := EvalsToInTime.trans (step filtroProgram) _ _ _ _ _
              (filtro_evals h1) (filtroZero_run rest saida (some Simbolo.tick))
            refine ⟨⟨h.steps, by simpa using h.evals_in_steps⟩, ?_⟩
            apply h.steps_le_m.trans
            simp only [List.length_cons]
            omega
        | litT =>
            have h1 : (flip Option.bind (step filtroProgram))^[1]
                (some (filtroCfg .pulaZero (Simbolo.litT :: rest) saida buffer)) =
                some (filtroCfg (.ticks Simbolo.litT) rest saida (some Simbolo.litT)) := by rfl
            have h := EvalsToInTime.trans (step filtroProgram) _ _ _ _ _
              (filtro_evals h1) (filtroTicks_run Simbolo.litT rest saida (some Simbolo.litT))
            refine ⟨⟨h.steps, by simpa using h.evals_in_steps⟩, ?_⟩
            apply h.steps_le_m.trans
            simp only [List.length_cons]
            omega
        | litF =>
            have h1 : (flip Option.bind (step filtroProgram))^[1]
                (some (filtroCfg .pulaZero (Simbolo.litF :: rest) saida buffer)) =
                some (filtroCfg (.ticks Simbolo.litF) rest saida (some Simbolo.litF)) := by rfl
            have h := EvalsToInTime.trans (step filtroProgram) _ _ _ _ _
              (filtro_evals h1) (filtroTicks_run Simbolo.litF rest saida (some Simbolo.litF))
            refine ⟨⟨h.steps, by simpa using h.evals_in_steps⟩, ?_⟩
            apply h.steps_le_m.trans
            simp only [List.length_cons]
            omega
        | fimC =>
            have h2 : (flip Option.bind (step filtroProgram))^[2]
                (some (filtroCfg .pulaZero (Simbolo.fimC :: rest) saida buffer)) =
                some (filtroCfg .inicio rest (Simbolo.fimC :: saida) (some Simbolo.fimC)) := by rfl
            have h := EvalsToInTime.trans (step filtroProgram) _ _ _ _ _
              (filtro_evals h2) (filtroInicio_run rest (Simbolo.fimC :: saida) (some Simbolo.fimC))
            refine ⟨⟨h.steps, by simpa using h.evals_in_steps⟩, ?_⟩
            apply h.steps_le_m.trans
            simp only [List.length_cons]
            omega
        | fimF =>
            have h1 : (flip Option.bind (step filtroProgram))^[1]
                (some (filtroCfg .pulaZero (Simbolo.fimF :: rest) saida buffer)) =
                some (filtroCfg .inicio rest saida (some Simbolo.fimF)) := by rfl
            have h := EvalsToInTime.trans (step filtroProgram) _ _ _ _ _
              (filtro_evals h1) (filtroInicio_run rest saida (some Simbolo.fimF))
            refine ⟨⟨h.steps, by simpa using h.evals_in_steps⟩, ?_⟩
            apply h.steps_le_m.trans
            simp only [List.length_cons]
            omega
        | sep =>
            have h1 : (flip Option.bind (step filtroProgram))^[1]
                (some (filtroCfg .pulaZero (Simbolo.sep :: rest) saida buffer)) =
                some (filtroCfg .inicio rest saida (some Simbolo.sep)) := by rfl
            have h := EvalsToInTime.trans (step filtroProgram) _ _ _ _ _
              (filtro_evals h1) (filtroInicio_run rest saida (some Simbolo.sep))
            refine ⟨⟨h.steps, by simpa using h.evals_in_steps⟩, ?_⟩
            apply h.steps_le_m.trans
            simp only [List.length_cons]
            omega
  termination_by structural entrada

  private def filtroDescarta_run (entrada saida : List Simbolo) (buffer : Option Simbolo) :
      EvalsToInTime (step filtroProgram)
        (filtroCfg .descarta entrada saida buffer)
        (some (haltCfg filtroProgram (filtroDescarta entrada saida)))
        (3 * entrada.length + 2) := by
    cases entrada with
    | nil => exact ⟨⟨2, by simp [Function.iterate_succ_apply, filtroCfg, filtroProgram, initialCfg, step, stepOp, flip, haltCfg]⟩, le_rfl⟩
    | cons s rest =>
        cases s with
        | fimC =>
            have h2 : (flip Option.bind (step filtroProgram))^[2]
                (some (filtroCfg .descarta (Simbolo.fimC :: rest) saida buffer)) =
                some (filtroCfg .inicio rest (Simbolo.fimC :: saida) (some Simbolo.fimC)) := by rfl
            have h := EvalsToInTime.trans (step filtroProgram) _ _ _ _ _
              (filtro_evals h2) (filtroInicio_run rest (Simbolo.fimC :: saida) (some Simbolo.fimC))
            refine ⟨⟨h.steps, by simpa using h.evals_in_steps⟩, ?_⟩
            apply h.steps_le_m.trans
            simp only [List.length_cons]
            omega
        | zero =>
            have h1 : (flip Option.bind (step filtroProgram))^[1]
                (some (filtroCfg .descarta (Simbolo.zero :: rest) saida buffer)) =
                some (filtroCfg .descarta rest saida (some Simbolo.zero)) := by rfl
            have h := EvalsToInTime.trans (step filtroProgram) _ _ _ _ _
              (filtro_evals h1) (filtroDescarta_run rest saida (some Simbolo.zero))
            refine ⟨⟨h.steps, by simpa using h.evals_in_steps⟩, ?_⟩
            apply h.steps_le_m.trans
            simp only [List.length_cons]
            omega
        | um =>
            have h1 : (flip Option.bind (step filtroProgram))^[1]
                (some (filtroCfg .descarta (Simbolo.um :: rest) saida buffer)) =
                some (filtroCfg .descarta rest saida (some Simbolo.um)) := by rfl
            have h := EvalsToInTime.trans (step filtroProgram) _ _ _ _ _
              (filtro_evals h1) (filtroDescarta_run rest saida (some Simbolo.um))
            refine ⟨⟨h.steps, by simpa using h.evals_in_steps⟩, ?_⟩
            apply h.steps_le_m.trans
            simp only [List.length_cons]
            omega
        | tick =>
            have h1 : (flip Option.bind (step filtroProgram))^[1]
                (some (filtroCfg .descarta (Simbolo.tick :: rest) saida buffer)) =
                some (filtroCfg .descarta rest saida (some Simbolo.tick)) := by rfl
            have h := EvalsToInTime.trans (step filtroProgram) _ _ _ _ _
              (filtro_evals h1) (filtroDescarta_run rest saida (some Simbolo.tick))
            refine ⟨⟨h.steps, by simpa using h.evals_in_steps⟩, ?_⟩
            apply h.steps_le_m.trans
            simp only [List.length_cons]
            omega
        | litT =>
            have h1 : (flip Option.bind (step filtroProgram))^[1]
                (some (filtroCfg .descarta (Simbolo.litT :: rest) saida buffer)) =
                some (filtroCfg .descarta rest saida (some Simbolo.litT)) := by rfl
            have h := EvalsToInTime.trans (step filtroProgram) _ _ _ _ _
              (filtro_evals h1) (filtroDescarta_run rest saida (some Simbolo.litT))
            refine ⟨⟨h.steps, by simpa using h.evals_in_steps⟩, ?_⟩
            apply h.steps_le_m.trans
            simp only [List.length_cons]
            omega
        | litF =>
            have h1 : (flip Option.bind (step filtroProgram))^[1]
                (some (filtroCfg .descarta (Simbolo.litF :: rest) saida buffer)) =
                some (filtroCfg .descarta rest saida (some Simbolo.litF)) := by rfl
            have h := EvalsToInTime.trans (step filtroProgram) _ _ _ _ _
              (filtro_evals h1) (filtroDescarta_run rest saida (some Simbolo.litF))
            refine ⟨⟨h.steps, by simpa using h.evals_in_steps⟩, ?_⟩
            apply h.steps_le_m.trans
            simp only [List.length_cons]
            omega
        | fimF =>
            have h1 : (flip Option.bind (step filtroProgram))^[1]
                (some (filtroCfg .descarta (Simbolo.fimF :: rest) saida buffer)) =
                some (filtroCfg .descarta rest saida (some Simbolo.fimF)) := by rfl
            have h := EvalsToInTime.trans (step filtroProgram) _ _ _ _ _
              (filtro_evals h1) (filtroDescarta_run rest saida (some Simbolo.fimF))
            refine ⟨⟨h.steps, by simpa using h.evals_in_steps⟩, ?_⟩
            apply h.steps_le_m.trans
            simp only [List.length_cons]
            omega
        | sep =>
            have h1 : (flip Option.bind (step filtroProgram))^[1]
                (some (filtroCfg .descarta (Simbolo.sep :: rest) saida buffer)) =
                some (filtroCfg .descarta rest saida (some Simbolo.sep)) := by rfl
            have h := EvalsToInTime.trans (step filtroProgram) _ _ _ _ _
              (filtro_evals h1) (filtroDescarta_run rest saida (some Simbolo.sep))
            refine ⟨⟨h.steps, by simpa using h.evals_in_steps⟩, ?_⟩
            apply h.steps_le_m.trans
            simp only [List.length_cons]
            omega
  termination_by structural entrada
end

/-- Execução total da função da fita, com cota linear `3N+4`. -/
private def filtroNaFita_run (entrada : List Simbolo) :
    EvalsToInTime (step filtroProgram)
      (initialCfg filtroProgram entrada)
      (some (haltCfg filtroProgram (filtroNaFita entrada)))
      (3 * entrada.length + 4) := by
  have h2 : (flip Option.bind (step filtroProgram))^[2]
      (some (initialCfg filtroProgram entrada)) =
      some (filtroCfg .inicio entrada [Simbolo.fimF, Simbolo.sep] none) := by rfl
  have h := EvalsToInTime.trans (step filtroProgram) _ _ _ _ _
    (filtro_evals h2) (filtroInicio_run entrada [Simbolo.fimF, Simbolo.sep] none)
  exact ⟨⟨h.steps, by simpa [filtroNaFita] using h.evals_in_steps⟩,
    by simpa using h.steps_le_m⟩

/-- Um lado omitido tem codificação vazia; outro lado conserva sua codificação canônica. -/
private def codificaLadoFiltrado (o : Option ℕ) (p : ℕ × Bool) : List Simbolo :=
  if caiOLado o p then [] else codificaLiteral p

/-- Uma cláusula que cai tem codificação vazia; outra tem seus lados filtrados. -/
private def codificaClausulaFiltrada (o : Option ℕ) (C : List (ℕ × Bool)) : List Simbolo :=
  if caiAClausula o C then []
  else codificaClausula (C.filter (fun p => !(caiOLado o p)))

/-- A cabeça da continuação não é um tick. -/
private def CabecaNaoTick : List Simbolo → Prop
  | [] => True
  | s :: _ => s ≠ Simbolo.tick

/-- A continuação está vazia ou começa por um marcador de bloco. -/
private def CabecaBloco : List Simbolo → Prop
  | [] => True
  | s :: _ => s = Simbolo.fimC ∨ s = Simbolo.um

private theorem cabecaBloco_naoTick (rest : List Simbolo) (h : CabecaBloco rest) :
    CabecaNaoTick rest := by
  cases rest with
  | nil => trivial
  | cons s rest =>
      cases s <;> simp_all [CabecaBloco, CabecaNaoTick]

/-- Após ticks, a fase de cabeça emite a cabeça e retoma a continuação. -/
private theorem filtroTicks_replicate (cabeca : Simbolo) (i : ℕ) (rest saida : List Simbolo)
    (h : CabecaNaoTick rest) :
    filtroTicks cabeca (List.replicate i Simbolo.tick ++ rest) saida =
      filtroInicio rest (cabeca :: List.replicate i Simbolo.tick ++ saida) := by
  induction i generalizing saida with
  | zero =>
      cases rest with
      | nil => simp [filtroTicks, filtroInicio]
      | cons s rest =>
          cases s <;> simp_all [CabecaNaoTick, filtroTicks, filtroInicio]
  | succ i ih =>
      calc
        filtroTicks cabeca (List.replicate (i + 1) Simbolo.tick ++ rest) saida =
            filtroTicks cabeca (List.replicate i Simbolo.tick ++ rest)
              (Simbolo.tick :: saida) := by
              simp [List.replicate_succ, filtroTicks]
        _ = filtroInicio rest
              (cabeca :: List.replicate i Simbolo.tick ++ Simbolo.tick :: saida) := ih _
        _ = filtroInicio rest
              (cabeca :: List.replicate (i + 1) Simbolo.tick ++ saida) := by
            simp [List.replicate_succ', List.append_assoc]

/-- Após os ticks de `zero`, nada é emitido e a continuação é retomada. -/
private theorem filtroZero_replicate (i : ℕ) (rest saida : List Simbolo)
    (h : CabecaNaoTick rest) :
    filtroZero (List.replicate i Simbolo.tick ++ rest) saida = filtroInicio rest saida := by
  induction i with
  | zero =>
      cases rest with
      | nil => simp [filtroZero, filtroInicio]
      | cons s rest =>
          cases s <;> simp_all [CabecaNaoTick, filtroZero, filtroInicio]
  | succ i ih =>
      calc
        filtroZero (List.replicate (i + 1) Simbolo.tick ++ rest) saida =
            filtroZero (List.replicate i Simbolo.tick ++ rest) saida := by
              simp [List.replicate_succ, filtroZero]
        _ = filtroInicio rest saida := ih

/-- Um lado marcado acrescenta exatamente sua codificação filtrada à saída. -/
private theorem filtro_lado (o : Option ℕ) (p : ℕ × Bool) (rest saida : List Simbolo)
    (h : CabecaNaoTick rest) :
    filtroInicio (ladoMarcado o p ++ rest) saida =
      filtroInicio rest (codificaLadoFiltrado o p ++ saida) := by
  rcases p with ⟨i, b⟩
  by_cases hl : caiOLado o (i, b)
  · simpa [ladoMarcado, cabecaMarcada, codificaLadoFiltrado, hl, filtroInicio,
      List.append_assoc] using filtroZero_replicate i rest saida h
  · cases b with
    | false =>
        simpa [ladoMarcado, cabecaMarcada, codificaLadoFiltrado, codificaLiteral, hl,
          filtroInicio, List.append_assoc] using
          filtroTicks_replicate Simbolo.litF i rest saida h
    | true =>
        simpa [ladoMarcado, cabecaMarcada, codificaLadoFiltrado, codificaLiteral, hl,
          filtroInicio, List.append_assoc] using
          filtroTicks_replicate Simbolo.litT i rest saida h

/-- Uma lista de lados seguida de blocos nunca começa por tick. -/
private theorem cabecaNaoTick_lados (o : Option ℕ) (lados : List (ℕ × Bool))
    (rest : List Simbolo) (h : CabecaBloco rest) :
    CabecaNaoTick (lados.flatMap (ladoMarcado o) ++ rest) := by
  cases lados with
  | nil => exact cabecaBloco_naoTick rest h
  | cons p lados =>
      rcases p with ⟨i, b⟩
      by_cases hl : caiOLado o (i, b) <;> cases b <;>
        simp [CabecaNaoTick, ladoMarcado, cabecaMarcada, hl]

/-- Processar lados em uma ordem acrescenta suas codificações na ordem reversa. -/
private theorem filtro_lados (o : Option ℕ) (lados : List (ℕ × Bool))
    (rest saida : List Simbolo) (h : CabecaBloco rest) :
    filtroInicio (lados.flatMap (ladoMarcado o) ++ rest) saida =
      filtroInicio rest (lados.reverse.flatMap (codificaLadoFiltrado o) ++ saida) := by
  induction lados generalizing saida with
  | nil => rfl
  | cons p lados ih =>
      have hnext := cabecaNaoTick_lados o lados rest h
      calc
        filtroInicio ((p :: lados).flatMap (ladoMarcado o) ++ rest) saida =
            filtroInicio (lados.flatMap (ladoMarcado o) ++ rest)
              (codificaLadoFiltrado o p ++ saida) := by
              simpa [List.append_assoc] using
                filtro_lado o p (lados.flatMap (ladoMarcado o) ++ rest) saida hnext
        _ = filtroInicio rest
              (lados.reverse.flatMap (codificaLadoFiltrado o) ++
                (codificaLadoFiltrado o p ++ saida)) := ih _
        _ = filtroInicio rest
              ((p :: lados).reverse.flatMap (codificaLadoFiltrado o) ++ saida) := by
              simp [List.reverse_cons, List.append_assoc]

/-- Um lado marcado não contém `fimC`. -/
private theorem fimC_fora_ladoMarcado (o : Option ℕ) (p : ℕ × Bool) :
    Simbolo.fimC ∉ ladoMarcado o p := by
  rcases p with ⟨i, b⟩
  by_cases hl : caiOLado o (i, b) <;> cases b <;>
    simp [ladoMarcado, cabecaMarcada, hl]

/-- Uma lista de lados marcados não contém `fimC`. -/
private theorem fimC_fora_lados (o : Option ℕ) (lados : List (ℕ × Bool)) :
    Simbolo.fimC ∉ lados.flatMap (ladoMarcado o) := by
  induction lados with
  | nil => simp
  | cons p lados ih =>
      intro hmem
      rcases List.mem_append.mp hmem with hp | hps
      · exact fimC_fora_ladoMarcado o p hp
      · exact ih hps

/-- Na fronteira de um bloco descartado, `descarta` e `inicio` coincidem. -/
private theorem filtroDescarta_resto (rest saida : List Simbolo) (h : CabecaBloco rest) :
    filtroDescarta rest saida = filtroInicio rest saida := by
  cases rest with
  | nil => simp [filtroDescarta, filtroInicio]
  | cons s rest =>
      cases s <;> simp_all [CabecaBloco, filtroDescarta, filtroInicio]

/-- Descartar uma palavra sem `fimC` leva à continuação da fórmula. -/
private theorem filtroDescarta_semFimC (xs rest saida : List Simbolo)
    (hC : Simbolo.fimC ∉ xs) (hrest : filtroDescarta rest saida = filtroInicio rest saida) :
    filtroDescarta (xs ++ rest) saida = filtroInicio rest saida := by
  induction xs with
  | nil => exact hrest
  | cons a xs ih =>
      have ha : a ≠ Simbolo.fimC := by
        intro ha
        apply hC
        simp [ha]
      have htail : Simbolo.fimC ∉ xs := by
        intro hmem
        apply hC
        simp [hmem]
      calc
        filtroDescarta ((a :: xs) ++ rest) saida = filtroDescarta (xs ++ rest) saida := by
          cases a <;> simp_all [filtroDescarta]
        _ = filtroInicio rest saida := ih htail

/-- O corpo filtrado pela máquina é o corpo filtrado pela definição de `propagaCom`. -/
private theorem codificaCorpoFiltrado (o : Option ℕ) (C : List (ℕ × Bool)) :
    C.flatMap (codificaLadoFiltrado o) =
      (C.filter (fun p => !(caiOLado o p))).flatMap codificaLiteral := by
  induction C with
  | nil => rfl
  | cons p C ih =>
      by_cases hp : caiOLado o p <;>
        simp [codificaLadoFiltrado, hp, List.filter, ih]

/-- Um bloco marcado acrescenta exatamente sua cláusula filtrada à saída. -/
private theorem filtro_clausula (o : Option ℕ) (C : List (ℕ × Bool))
    (rest saida : List Simbolo) (h : CabecaBloco rest) :
    filtroInicio (clausulaMarcada o C ++ rest) saida =
      filtroInicio rest (codificaClausulaFiltrada o C ++ saida) := by
  by_cases hdrop : caiAClausula o C
  · have hD := filtroDescarta_semFimC (C.reverse.flatMap (ladoMarcado o)) rest saida
      (fimC_fora_lados o C.reverse) (filtroDescarta_resto rest saida h)
    simpa [clausulaMarcada, fimMarcado, codificaClausulaFiltrada, hdrop, filtroInicio,
      List.append_assoc] using hD
  · have hL := filtro_lados o C.reverse rest (Simbolo.fimC :: saida) h
    simpa [clausulaMarcada, fimMarcado, codificaClausulaFiltrada, codificaClausula,
      codificaCorpoFiltrado, hdrop, filtroInicio, List.append_assoc] using hL

/-- Uma sequência reversa de blocos tem uma continuação vazia ou marcada. -/
private theorem cabecaBloco_blocos (o : Option ℕ) (f : FormulaCrua) :
    CabecaBloco (f.reverse.flatMap (clausulaMarcada o)) := by
  cases f.reverse with
  | nil => trivial
  | cons C rest =>
      by_cases hdrop : caiAClausula o C <;>
        simp [CabecaBloco, clausulaMarcada, fimMarcado, hdrop]

/-- A varredura dos blocos produz a fórmula filtrada antes da saída já acumulada. -/
private theorem filtro_formula (o : Option ℕ) (f : FormulaCrua) (saida : List Simbolo) :
    filtroInicio (f.reverse.flatMap (clausulaMarcada o)) saida =
      f.flatMap (codificaClausulaFiltrada o) ++ saida := by
  induction f using List.reverseRecOn generalizing saida with
  | nil => simp [filtroInicio]
  | append_singleton f C ih =>
      calc
        filtroInicio ((f ++ [C]).reverse.flatMap (clausulaMarcada o)) saida =
            filtroInicio (clausulaMarcada o C ++ f.reverse.flatMap (clausulaMarcada o)) saida := by
              simp [List.reverse_append]
        _ = filtroInicio (f.reverse.flatMap (clausulaMarcada o))
              (codificaClausulaFiltrada o C ++ saida) :=
              filtro_clausula o C _ saida (cabecaBloco_blocos o f)
        _ = f.flatMap (codificaClausulaFiltrada o) ++
              (codificaClausulaFiltrada o C ++ saida) := ih _
        _ = (f ++ [C]).flatMap (codificaClausulaFiltrada o) ++ saida := by
              simp [List.append_assoc]

/-- A codificação por blocos coincide com a codificação de `propagaCom`. -/
private theorem flatMap_codificaClausulaFiltrada (o : Option ℕ) (f : FormulaCrua) :
    f.flatMap (codificaClausulaFiltrada o) = (propagaCom o f).flatMap codificaClausula := by
  induction f with
  | nil => rfl
  | cons C rest ih =>
      by_cases hdrop : caiAClausula o C <;>
        simp [propagaCom, codificaClausulaFiltrada, hdrop, List.filter, ih]

/-- Na entrada marcada canônica, a função da máquina é a fita da fórmula filtrada. -/
private theorem filtroNaFita_canonica (p : Option ℕ × FormulaCrua) :
    filtroNaFita (formulaMarcada p) = codificaSoFormula (propagaCom p.1 p.2) := by
  rcases p with ⟨o, f⟩
  rw [fita_da_formula]
  have h := filtro_formula o f [Simbolo.fimF, Simbolo.sep]
  simpa [filtroNaFita, formulaMarcada, filtroInicio, flatMap_codificaClausulaFiltrada] using h

/-- Execução da passada em todo par tipado, com recursos limpos e cota linear. -/
def filtro_run (p : Option ℕ × FormulaCrua) :
    EvalsToInTime (step filtroProgram)
      (initialCfg filtroProgram (formulaMarcada p))
      (some (haltCfg filtroProgram (codificaSoFormula (propagaCom p.1 p.2))))
      (3 * (formulaMarcada p).length + 4) := by
  have h := filtroNaFita_run (formulaMarcada p)
  rw [filtroNaFita_canonica] at h
  exact h

/-- A passada do filtro tem TM2 de tempo polinomial, com relógio `3N+4`. -/
noncomputable def filtro_computaEmTempoPolinomial :
    TM2ComputableInPolyTime formulaMarcada codificaSoFormula
      (fun p : Option ℕ × FormulaCrua => propagaCom p.1 p.2) := by
  let tempo : Polynomial ℕ := 3 * Polynomial.X + 4
  refine
    { tm := compile filtroProgram
      inputAlphabet := Equiv.refl _
      outputAlphabet := Equiv.refl _
      time := tempo
      outputsFun := ?_ }
  intro p
  have h := compile_evalsToInTime filtroProgram (filtro_run p)
  simp only [compile, Equiv.refl, List.map_id]
  have hcompiled : Turing.TM2OutputsInTime (compile filtroProgram)
      (formulaMarcada p) (some (codificaSoFormula (propagaCom p.1 p.2)))
      (3 * (formulaMarcada p).length + 4) := by
    unfold Turing.TM2OutputsInTime
    simp only [Option.map_some]
    rw [← encodeCfg_initialCfg, ← encodeCfg_haltCfg]
    exact h
  refine ⟨hcompiled.toEvalsTo, hcompiled.steps_le_m.trans ?_⟩
  simp [tempo, Polynomial.eval_add, Polynomial.eval_mul, Polynomial.eval_ofNat, Polynomial.eval_X]

/-- A passada da fórmula marcada à fita de `propagaCom o f` existe. -/
theorem a_passada_do_filtro : PassadaDoFiltro :=
  ⟨filtro_computaEmTempoPolinomial⟩

end TGLExt.APassadaDoFiltro
