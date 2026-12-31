import TGLExt.Kimi.AConferenciaDosCortesNaFita
import TGLExt.Kimi.AInversaoDeBitNaFita
import TGLExt.AMaquinaVerificaHabitante
import TGLExt.CLRSLean.Chapter_34.Section_34_4_NP_Completeness_Proofs.PolyBuilder.ListMap
import TGLExt.CLRSLean.Chapter_34.Section_34_4_NP_Completeness_Proofs.PolyBuilder.Reverse

set_option autoImplicit false

/-!
# A conferência dos cortes, uma inversão por rodada

O estado é a guarda seguida da entrada da conferência `(f, v, τ)`: a palavra corrente `v` e as
letras `τ` que ainda faltam inverter. Uma rodada confere `(f, v)`, faz a disjunção com a guarda,
inverte em `v` a primeira letra de `τ` e a retira de `τ`. Depois de `t` rodadas a partir de
`(false, f, w, σ)`, a guarda é a disjunção das `t` primeiras conferências e `v` é o corte `t`
(`iterado_passoIncremental`).

A rodada é montada com três filtros de estado finito sobre `Simbolo` (§0, a varredura com estado
de `UnaryFrameStatefulMap` da CLRS-Lean, no alfabeto da fita), a verificadora
(`AMaquinaVerifica.a_verificadora_em_tempo_polinomial`), a inversão pontual
(`inversaoPontual_computaEmTempoPolinomial`) e a concatenação de mesma entrada. O laço selado
(`iterado_computaEmTempoPolinomial`) repete a rodada `|codigo| + 1` vezes.

* `a_conferencia_dos_cortes_na_fita : ConferenciaDosCortesNaFita`.
* `a_ordem_fiel_na_fita_e_a_fronteira_sem_condicao : OrdemFielNaFita ↔ AFronteira`.
-/

noncomputable section

open StateTransition

namespace TGLExt.AConferenciaIncremental

open CLRS.Chapter34.Turing.PolyBuilder TGLExt.APonteAoTM2

/-! ## 0. A varredura com estado no alfabeto da fita -/

/-- Finite-control specification of a streaming filter-map. -/
structure MapaComEstadoSpec (Mode : Type) where
  initial : Mode
  action : Mode → Simbolo → Option Simbolo × Mode

/-- Pure semantics from an arbitrary current finite-control mode. -/
def reescreveComEstadoDe {Mode : Type}
    (spec : MapaComEstadoSpec Mode) :
    Mode → List Simbolo → List Simbolo
  | _, [] => []
  | mode, symbol :: rest =>
      let result := spec.action mode symbol
      match result.1 with
      | none => reescreveComEstadoDe spec result.2 rest
      | some emitted => emitted ::
          reescreveComEstadoDe spec result.2 rest

/-- Pure semantics from the specified initial mode. -/
def reescreveComEstado {Mode : Type}
    (spec : MapaComEstadoSpec Mode)
    (input : List Simbolo) : List Simbolo :=
  reescreveComEstadoDe spec spec.initial input

/-- Fixed controller labels.  `emit` and `skip` make every input symbol cost
exactly two transitions, independent of the chosen action. -/
inductive MapaComEstadoLabel (Mode : Type)
  | scan (mode : Mode)
  | emit (mode : Mode) (symbol : Simbolo)
  | skip (mode : Mode)
  | finish
deriving DecidableEq, Fintype

def mapaComEstadoTarget {Mode : Type}
    (spec : MapaComEstadoSpec Mode)
    (mode : Mode) (symbol : Simbolo) :
    MapaComEstadoLabel Mode :=
  match spec.action mode symbol with
  | (none, nextMode) => .skip nextMode
  | (some emitted, nextMode) => .emit nextMode emitted

/-- Reverse-output program implementing an arbitrary fixed specification. -/
def mapaComEstadoRevProgram {Mode : Type}
    [DecidableEq Mode] [Fintype Mode]
    (spec : MapaComEstadoSpec Mode) :
    Program Simbolo Simbolo where
  Label := MapaComEstadoLabel Mode
  main := .scan spec.initial
  op
    | .scan mode => .popInput .finish fun symbol =>
        mapaComEstadoTarget spec mode symbol
    | .emit mode symbol => .pushOutput symbol (.scan mode)
    | .skip mode => .jump (.scan mode)
    | .finish => .halt

private def mapaComEstadoCfg {Mode : Type}
    [DecidableEq Mode] [Fintype Mode]
    (spec : MapaComEstadoSpec Mode)
    (label : MapaComEstadoLabel Mode)
    (buffer : Option Simbolo) (input output : List Simbolo) :
    BuilderCfg (mapaComEstadoRevProgram spec) :=
  { label := some label
    buffer₁ := buffer
    buffer₂ := none
    test := false
    input := input
    output := output
    work₁ := []
    work₂ := []
    counter₁ := []
    counter₂ := []
    counter₃ := [] }

private def mapaComEstadoLoopCfg {Mode : Type}
    [DecidableEq Mode] [Fintype Mode]
    (spec : MapaComEstadoSpec Mode)
    (mode : Mode) (buffer : Option Simbolo)
    (input output : List Simbolo) :
    BuilderCfg (mapaComEstadoRevProgram spec) :=
  mapaComEstadoCfg spec (.scan mode) buffer input output

private theorem mapaComEstado_phase_eval {Mode : Type}
    [DecidableEq Mode] [Fintype Mode]
    (spec : MapaComEstadoSpec Mode)
    (mode : Mode) (buffer : Option Simbolo)
    (input output : List Simbolo) :
    (flip Option.bind
      (step (mapaComEstadoRevProgram spec)))^[
        2 * input.length + 1]
      (some (mapaComEstadoLoopCfg
        spec mode buffer input output)) =
      some (mapaComEstadoCfg spec .finish none []
        ((reescreveComEstadoDe spec mode input).reverse ++
          output)) := by
  induction input generalizing mode buffer output with
  | nil => rfl
  | cons symbol rest ih =>
      rw [show 2 * (symbol :: rest).length + 1 =
          (2 * rest.length + 1) + 1 + 1 by simp; omega,
        Function.iterate_succ_apply, Function.iterate_succ_apply]
      rcases haction : spec.action mode symbol with
        ⟨emitted, nextMode⟩
      cases emitted with
      | none =>
          have htarget : mapaComEstadoTarget spec mode symbol =
              .skip nextMode := by
            simp [mapaComEstadoTarget, haction]
          have hfirst :
              step (mapaComEstadoRevProgram spec)
                  (mapaComEstadoLoopCfg spec mode buffer
                    (symbol :: rest) output) =
                some (mapaComEstadoCfg spec
                  (.skip nextMode) (some symbol) rest output) := by
            change some (mapaComEstadoCfg spec
              (mapaComEstadoTarget spec mode symbol)
              (some symbol) rest output) = _
            rw [htarget]
          have hsecond :
              step (mapaComEstadoRevProgram spec)
                  (mapaComEstadoCfg spec
                    (.skip nextMode) (some symbol) rest output) =
                some (mapaComEstadoLoopCfg spec nextMode
                  (some symbol) rest output) := by
            rfl
          have hinner :
              flip Option.bind
                  (step (mapaComEstadoRevProgram spec))
                  (some (mapaComEstadoLoopCfg spec mode buffer
                    (symbol :: rest) output)) =
                some (mapaComEstadoCfg spec
                  (.skip nextMode) (some symbol) rest output) := by
            change step (mapaComEstadoRevProgram spec)
              (mapaComEstadoLoopCfg spec mode buffer
                (symbol :: rest) output) = _
            exact hfirst
          have htwo :
              flip Option.bind
                  (step (mapaComEstadoRevProgram spec))
                (flip Option.bind
                  (step (mapaComEstadoRevProgram spec))
                  (some (mapaComEstadoLoopCfg spec mode buffer
                    (symbol :: rest) output))) =
                some (mapaComEstadoLoopCfg spec nextMode
                  (some symbol) rest output) := by
            rw [hinner]
            change step (mapaComEstadoRevProgram spec)
              (mapaComEstadoCfg spec (.skip nextMode)
                (some symbol) rest output) = _
            exact hsecond
          rw [htwo]
          simpa [reescreveComEstadoDe, haction] using
            ih nextMode (some symbol) output
      | some emitted =>
          have htarget : mapaComEstadoTarget spec mode symbol =
              .emit nextMode emitted := by
            simp [mapaComEstadoTarget, haction]
          have hfirst :
              step (mapaComEstadoRevProgram spec)
                  (mapaComEstadoLoopCfg spec mode buffer
                    (symbol :: rest) output) =
                some (mapaComEstadoCfg spec
                  (.emit nextMode emitted) (some symbol) rest output) := by
            change some (mapaComEstadoCfg spec
              (mapaComEstadoTarget spec mode symbol)
              (some symbol) rest output) = _
            rw [htarget]
          have hsecond :
              step (mapaComEstadoRevProgram spec)
                  (mapaComEstadoCfg spec
                    (.emit nextMode emitted) (some symbol) rest output) =
                some (mapaComEstadoLoopCfg spec nextMode
                  (some symbol) rest (emitted :: output)) := by
            rfl
          have hinner :
              flip Option.bind
                  (step (mapaComEstadoRevProgram spec))
                  (some (mapaComEstadoLoopCfg spec mode buffer
                    (symbol :: rest) output)) =
                some (mapaComEstadoCfg spec
                  (.emit nextMode emitted) (some symbol) rest output) := by
            change step (mapaComEstadoRevProgram spec)
              (mapaComEstadoLoopCfg spec mode buffer
                (symbol :: rest) output) = _
            exact hfirst
          have htwo :
              flip Option.bind
                  (step (mapaComEstadoRevProgram spec))
                (flip Option.bind
                  (step (mapaComEstadoRevProgram spec))
                  (some (mapaComEstadoLoopCfg spec mode buffer
                    (symbol :: rest) output))) =
                some (mapaComEstadoLoopCfg spec nextMode
                  (some symbol) rest (emitted :: output)) := by
            rw [hinner]
            change step (mapaComEstadoRevProgram spec)
              (mapaComEstadoCfg spec
                (.emit nextMode emitted) (some symbol) rest output) = _
            exact hsecond
          rw [htwo]
          simpa [reescreveComEstadoDe, haction,
            List.reverse_cons, List.append_assoc] using
            ih nextMode (some symbol) (emitted :: output)

/-- Exact linear transition count, including the final halt. -/
def mapaComEstadoSteps (input : List Simbolo) : Nat :=
  2 * input.length + 2

/-- The reverse-output controller implements the pure stateful rewrite. -/
def mapaComEstadoRev_run {Mode : Type}
    [DecidableEq Mode] [Fintype Mode]
    (spec : MapaComEstadoSpec Mode)
    (input : List Simbolo) :
    EvalsToInTime
      (step (mapaComEstadoRevProgram spec))
      (initialCfg (mapaComEstadoRevProgram spec) input)
      (some (haltCfg (mapaComEstadoRevProgram spec)
        (reescreveComEstado spec input).reverse))
      (mapaComEstadoSteps input) := by
  let beforeHalt := mapaComEstadoCfg spec .finish none []
    (reescreveComEstado spec input).reverse
  have hphase := mapaComEstado_phase_eval spec spec.initial none
    input []
  have hphaseRun : EvalsToInTime
      (step (mapaComEstadoRevProgram spec))
      (initialCfg (mapaComEstadoRevProgram spec) input)
      (some beforeHalt) (2 * input.length + 1) := by
    refine ⟨⟨2 * input.length + 1, ?_⟩, le_rfl⟩
    simpa [beforeHalt, initialCfg, mapaComEstadoLoopCfg,
      mapaComEstadoCfg, reescreveComEstado,
      mapaComEstadoRevProgram] using hphase
  have hhalt : EvalsToInTime
      (step (mapaComEstadoRevProgram spec))
      beforeHalt
      (some (haltCfg (mapaComEstadoRevProgram spec)
        (reescreveComEstado spec input).reverse)) 1 :=
    ⟨⟨1, rfl⟩, le_rfl⟩
  let full := EvalsToInTime.trans
    (step (mapaComEstadoRevProgram spec))
    (2 * input.length + 1) 1 _ beforeHalt _ hphaseRun hhalt
  convert full using 1
  simp [mapaComEstadoSteps]
  omega

/-- Reversed stateful rewrite in linear polynomial time. -/
noncomputable def mapaComEstadoRev_computableInPolyTime
    {Mode : Type} [DecidableEq Mode] [Fintype Mode]
    (spec : MapaComEstadoSpec Mode) :
    _root_.Turing.TM2ComputableInPolyTime id id
      (fun input : List Simbolo =>
        (reescreveComEstado spec input).reverse) where
  tm := compile (mapaComEstadoRevProgram spec)
  inputAlphabet := Equiv.refl _
  outputAlphabet := Equiv.refl _
  time := 2 * Polynomial.X + 2
  outputsFun := fun input => by
    have builderRun := mapaComEstadoRev_run spec input
    have compiledRun := compile_evalsToInTime
      (mapaComEstadoRevProgram spec) builderRun
    have machineRun : _root_.StateTransition.EvalsToInTime
        (compile (mapaComEstadoRevProgram spec)).step
        (_root_.Turing.initList
          (compile (mapaComEstadoRevProgram spec)) input)
        (some (_root_.Turing.haltList
          (compile (mapaComEstadoRevProgram spec))
          (reescreveComEstado spec input).reverse))
        (mapaComEstadoSteps input) := by
      simpa only [encodeCfg_initialCfg, encodeCfg_haltCfg] using compiledRun
    have htime : mapaComEstadoSteps input ≤
        (2 * Polynomial.X + 2).eval input.length := by
      simp [mapaComEstadoSteps]
    have boundedRun : _root_.StateTransition.EvalsToInTime
        (compile (mapaComEstadoRevProgram spec)).step
        (_root_.Turing.initList
          (compile (mapaComEstadoRevProgram spec)) input)
        (some (_root_.Turing.haltList
          (compile (mapaComEstadoRevProgram spec))
          (reescreveComEstado spec input).reverse))
        ((2 * Polynomial.X + 2).eval input.length) :=
      ⟨machineRun.toEvalsTo, machineRun.steps_le_m.trans htime⟩
    simpa [_root_.Turing.TM2OutputsInTime, compile] using boundedRun

/-- Forward stateful rewrite in linear polynomial time. -/
noncomputable def mapaComEstado_computableInPolyTime
    {Mode : Type} [DecidableEq Mode] [Fintype Mode]
    (spec : MapaComEstadoSpec Mode) :
    _root_.Turing.TM2ComputableInPolyTime id id
      (reescreveComEstado spec) := by
  let composed :=
    _root_.Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch
      (mapaComEstadoRev_computableInPolyTime spec)
      (reverse_computableInPolyTime (Γ := Simbolo))
  simpa [Function.comp_def] using Classical.choice composed




open Turing TGLExt.PonteCookLevin TGLExt.AFronteiraNaLinguaClassica TGLExt.AOrdemFielNaFita
open Fronteira418

/-! ## 1. A varredura, por trechos -/

theorem reescreve_pula {Mode : Type} (spec : MapaComEstadoSpec Mode) (m : Mode)
    (L R : List Simbolo) (h : ∀ x ∈ L, spec.action m x = (none, m)) :
    reescreveComEstadoDe spec m (L ++ R) = reescreveComEstadoDe spec m R := by
  induction L with
  | nil => rfl
  | cons x L ih =>
    have hx := h x (by simp)
    rw [List.cons_append, reescreveComEstadoDe]
    simp only [hx]
    exact ih (fun y hy => h y (by simp [hy]))

theorem reescreve_copia {Mode : Type} (spec : MapaComEstadoSpec Mode) (m : Mode)
    (L R : List Simbolo) (h : ∀ x ∈ L, spec.action m x = (some x, m)) :
    reescreveComEstadoDe spec m (L ++ R) = L ++ reescreveComEstadoDe spec m R := by
  induction L with
  | nil => rfl
  | cons x L ih =>
    have hx := h x (by simp)
    rw [List.cons_append, reescreveComEstadoDe]
    simp only [hx, List.cons_append]
    rw [ih (fun y hy => h y (by simp [hy]))]

theorem reescreve_um {Mode : Type} (spec : MapaComEstadoSpec Mode) (m m' : Mode)
    (x : Simbolo) (R : List Simbolo) (h : spec.action m x = (none, m')) :
    reescreveComEstadoDe spec m (x :: R) = reescreveComEstadoDe spec m' R := by
  rw [reescreveComEstadoDe]
  simp only [h]

theorem reescreve_emite {Mode : Type} (spec : MapaComEstadoSpec Mode) (m m' : Mode)
    (x e : Simbolo) (R : List Simbolo) (h : spec.action m x = (some e, m')) :
    reescreveComEstadoDe spec m (x :: R) = e :: reescreveComEstadoDe spec m' R := by
  rw [reescreveComEstadoDe]
  simp only [h]

/-! ## 2. O estado e a rodada -/

/-- O estado: a guarda e a entrada da conferência `(f, v, τ)`. -/
abbrev EstadoIncremental := Bool × EntradaConferencia

/-- A guarda, seguida da entrada da conferência. -/
def codificaIncremental (s : EstadoIncremental) : List Simbolo :=
  bitParaSimbolo s.1 :: codificaConferencia s.2

/-- O corpo da fórmula na fita: as cláusulas e o terminador `fimF`. -/
def corpoDaFormula (f : FormulaCrua) : List Simbolo :=
  f.flatMap codificaClausula ++ [Simbolo.fimF]

/-- A primeira letra que falta inverter (zero quando não falta nenhuma). -/
def cabeca : List ℕ → ℕ
  | [] => 0
  | i :: _ => i

/-- A palavra depois de inverter a primeira letra que falta. -/
def palavraSeguinte (v : List Bool) : List ℕ → List Bool
  | [] => v
  | i :: _ => inverteEm [i] 0 v

/-- A rodada: confere `(f, v)`, acumula na guarda, inverte a primeira letra de `τ` e a retira. -/
def passoIncremental (s : EstadoIncremental) : EstadoIncremental :=
  (s.1 || verificaNaFita s.2.1 s.2.2.1, (s.2.1, palavraSeguinte s.2.2.1 s.2.2.2, s.2.2.2.tail))

theorem codificaEntrada_em_partes (f : FormulaCrua) (v : List Bool) :
    codificaEntrada (f, v) = corpoDaFormula f ++ Simbolo.sep :: codificaBits v := by
  simp [codificaEntrada, codificaFormula, corpoDaFormula]

theorem codificaIncremental_em_partes (a : Bool) (f : FormulaCrua) (v : List Bool) (τ : List ℕ) :
    codificaIncremental (a, (f, v, τ)) = bitParaSimbolo a ::
      (codificaIndices τ ++ Simbolo.fimC :: (corpoDaFormula f ++ Simbolo.sep :: codificaBits v)) := by
  rw [codificaIncremental, codificaConferencia_em_partes]
  simp [codificaSoFormula, codificaEntrada, codificaFormula, codificaBits, corpoDaFormula]

theorem take_succ_de_drop (σ : List ℕ) (t i : ℕ) (r : List ℕ) (h : σ.drop t = i :: r) :
    σ.take (t + 1) = σ.take t ++ [i] := by
  have hget : σ[t]? = some i := by rw [← List.head?_drop, h]; rfl
  rw [List.take_add_one, hget]
  rfl

/-- Depois de `t` rodadas a partir de `(false, f, w, σ)`: a guarda é a disjunção das `t` primeiras
conferências, a palavra é o corte `t` e faltam as letras de `σ` a partir da posição `t`. -/
theorem iterado_passoIncremental (p : EntradaConferencia) (t : ℕ) :
    passoIncremental^[t] (false, p) =
      (respostaDaConferenciaAte p t, (p.1, palavraDoCorte p t, p.2.2.drop t)) := by
  obtain ⟨f, w, σ⟩ := p
  induction t with
  | zero => simp [respostaDaConferenciaAte, palavraDoCorte, inverteAsPrimeiras_zero]
  | succ t ih =>
    rw [Function.iterate_succ_apply', ih]
    simp only [passoIncremental]
    refine Prod.ext ?_ (Prod.ext rfl (Prod.ext ?_ ?_))
    · simp [respostaDaConferenciaAte, List.range_succ, List.any_append]
    · show palavraSeguinte (palavraDoCorte (f, w, σ) t) (σ.drop t) =
        palavraDoCorte (f, w, σ) (t + 1)
      cases hd : σ.drop t with
      | nil =>
        have hl : σ.length ≤ t := List.drop_eq_nil_iff.mp hd
        simp only [palavraSeguinte]
        rw [palavraDoCorte_ge (f, w, σ) (show σ.length ≤ t from hl),
          palavraDoCorte_ge (f, w, σ) (show σ.length ≤ t + 1 by omega)]
      | cons i r =>
        simp only [palavraSeguinte, palavraDoCorte, inverteAsPrimeiras]
        rw [take_succ_de_drop σ t i r hd, List.foldl_append]
        rfl
    · show (σ.drop t).tail = σ.drop (t + 1)
      rw [List.tail_drop]

/-- Depois de `|codigo| + 1` rodadas, a guarda é a conferência dos cortes. -/
theorem a_guarda_final (p : EntradaConferencia) :
    (passoIncremental^[(codificaIncremental (false, p)).length + 1] (false, p)).1 =
      confereOsCortes p.1 p.2.1 p.2.2 := by
  rw [iterado_passoIncremental]
  apply respostaDaConferenciaAte_de_numero_maior
  have h := codificaConferencia_length_inferior p
  simp only [codificaIncremental, List.length_cons]
  omega

/-! ## 3. Os símbolos de cada trecho -/

theorem simbolos_dos_indices (τ : List ℕ) (x : Simbolo) (hx : x ∈ codificaIndices τ) :
    x = Simbolo.litT ∨ x = Simbolo.tick := by
  simp only [codificaIndices, List.mem_flatMap, codificaLiteral, if_true, List.mem_cons,
    List.mem_replicate] at hx
  obtain ⟨_, _, h | ⟨_, h⟩⟩ := hx
  · exact Or.inl h
  · exact Or.inr h

theorem simbolos_dos_bits (v : List Bool) (x : Simbolo) (hx : x ∈ codificaBits v) :
    x = Simbolo.um ∨ x = Simbolo.zero := by
  simp only [codificaBits, List.mem_map] at hx
  obtain ⟨b, -, rfl⟩ := hx
  cases b
  · exact Or.inr rfl
  · exact Or.inl rfl

theorem simbolos_do_corpo (f : FormulaCrua) (x : Simbolo) (hx : x ∈ corpoDaFormula f) :
    x ≠ Simbolo.sep := by
  rintro rfl
  simp only [corpoDaFormula, List.mem_append, List.mem_flatMap, codificaClausula,
    List.mem_cons, List.not_mem_nil, or_false] at hx
  rcases hx with ⟨C, -, ⟨p, -, h⟩ | h⟩ | h
  · obtain ⟨i, b⟩ := p
    rw [codificaLiteral_eq, List.mem_cons, List.mem_replicate] at h
    rcases h with h | ⟨_, h⟩
    · cases b <;> exact Simbolo.noConfusion h
    · exact Simbolo.noConfusion h
  · exact Simbolo.noConfusion h
  · exact Simbolo.noConfusion h

theorem codificaIndices_cons' (i : ℕ) (τ : List ℕ) :
    codificaIndices (i :: τ) = Simbolo.litT :: (List.replicate i Simbolo.tick ++ codificaIndices τ) :=
  codificaIndices_cons i τ

/-! ## 4. O filtro da conferência: `(f, v)` -/

inductive ModoP1 where
  | inicio | letras | copia
  deriving DecidableEq, Fintype

def acaoP1 : ModoP1 → Simbolo → Option Simbolo × ModoP1
  | .inicio, _ => (none, .letras)
  | .letras, .fimC => (none, .copia)
  | .letras, _ => (none, .letras)
  | .copia, x => (some x, .copia)

/-- Apaga a guarda e as letras que faltam; copia a fórmula e a palavra. -/
def specP1 : MapaComEstadoSpec ModoP1 := ⟨.inicio, acaoP1⟩

theorem p1_correto (s : EstadoIncremental) :
    reescreveComEstado specP1 (codificaIncremental s) = codificaEntrada (s.2.1, s.2.2.1) := by
  obtain ⟨a, f, v, τ⟩ := s
  rw [codificaIncremental_em_partes, codificaEntrada_em_partes]
  show reescreveComEstadoDe specP1 .inicio _ = _
  rw [reescreve_um specP1 .inicio .letras _ _ rfl,
    reescreve_pula specP1 .letras _ _ (fun x hx => by
      rcases simbolos_dos_indices τ x hx with rfl | rfl <;> rfl),
    reescreve_um specP1 .letras .copia _ _ rfl,
    ← List.append_nil (corpoDaFormula f ++ Simbolo.sep :: codificaBits v),
    reescreve_copia specP1 .copia _ _ (fun x _ => rfl)]
  rfl

/-! ## 5. O filtro da inversão: `tick^i ++ v` com `i` a primeira letra que falta -/

inductive ModoP2 where
  | inicio | primeiro | ticks | pula | bits
  deriving DecidableEq, Fintype

def acaoP2 : ModoP2 → Simbolo → Option Simbolo × ModoP2
  | .inicio, _ => (none, .primeiro)
  | .primeiro, .litT => (none, .ticks)
  | .primeiro, .sep => (none, .bits)
  | .primeiro, _ => (none, .pula)
  | .ticks, .tick => (some .tick, .ticks)
  | .ticks, .sep => (none, .bits)
  | .ticks, _ => (none, .pula)
  | .pula, .sep => (none, .bits)
  | .pula, _ => (none, .pula)
  | .bits, x => (some x, .bits)

/-- Copia os `tick` da primeira letra que falta e a palavra; apaga o resto. -/
def specP2 : MapaComEstadoSpec ModoP2 := ⟨.inicio, acaoP2⟩

theorem p2_pula (L B : List Simbolo) (hL : ∀ x ∈ L, x ≠ Simbolo.sep) :
    reescreveComEstadoDe specP2 .pula (L ++ Simbolo.sep :: B) = B := by
  rw [reescreve_pula specP2 .pula _ _ (fun x hx => by
      have := hL x hx
      cases x <;> first | rfl | exact absurd rfl this),
    reescreve_um specP2 .pula .bits _ _ rfl, ← List.append_nil B,
    reescreve_copia specP2 .bits _ _ (fun x _ => rfl)]
  rfl

theorem p2_correto (s : EstadoIncremental) :
    reescreveComEstado specP2 (codificaIncremental s) =
      List.replicate (cabeca s.2.2.2) Simbolo.tick ++ codificaBits s.2.2.1 := by
  obtain ⟨a, f, v, τ⟩ := s
  rw [codificaIncremental_em_partes]
  show reescreveComEstadoDe specP2 .inicio _ = _
  rw [reescreve_um specP2 .inicio .primeiro _ _ rfl]
  cases τ with
  | nil =>
    show reescreveComEstadoDe specP2 .primeiro
      (Simbolo.fimC :: (corpoDaFormula f ++ Simbolo.sep :: codificaBits v)) = _
    rw [reescreve_um specP2 .primeiro .pula _ _ rfl, p2_pula _ _ (simbolos_do_corpo f)]
    rfl
  | cons i τ =>
    rw [codificaIndices_cons', List.cons_append, reescreve_um specP2 .primeiro .ticks _ _ rfl,
      List.append_assoc, reescreve_copia specP2 .ticks _ _ (fun x hx => by
        rw [(List.mem_replicate.mp hx).2]; rfl)]
    show List.replicate i Simbolo.tick ++ _ = List.replicate i Simbolo.tick ++ codificaBits v
    congr 1
    cases τ with
    | nil =>
      show reescreveComEstadoDe specP2 .ticks
        (Simbolo.fimC :: (corpoDaFormula f ++ Simbolo.sep :: codificaBits v)) = _
      rw [reescreve_um specP2 .ticks .pula _ _ rfl, p2_pula _ _ (simbolos_do_corpo f)]
    | cons j τ =>
      rw [codificaIndices_cons', List.cons_append, reescreve_um specP2 .ticks .pula _ _ rfl,
        show List.replicate j Simbolo.tick ++ codificaIndices τ ++
            Simbolo.fimC :: (corpoDaFormula f ++ Simbolo.sep :: codificaBits v) =
          (List.replicate j Simbolo.tick ++ codificaIndices τ ++ Simbolo.fimC :: corpoDaFormula f) ++
            Simbolo.sep :: codificaBits v by simp,
        p2_pula _ _ (fun x hx => by
          simp only [List.mem_append, List.mem_replicate, List.mem_cons] at hx
          rcases hx with (⟨_, rfl⟩ | hx) | rfl | hx
          · exact Simbolo.noConfusion
          · rcases simbolos_dos_indices τ x hx with rfl | rfl <;> exact Simbolo.noConfusion
          · exact Simbolo.noConfusion
          · exact simbolos_do_corpo f x hx)]

/-! ## 6. O filtro da recolha: a guarda nova, as letras restantes e a palavra seguinte -/

inductive ModoR where
  | le | guarda (b : Bool) | primeiro | pulaPrimeiro | letras
  | formula (vazio : Bool) | antigos (vazio : Bool) | novos (vazio : Bool)
  deriving DecidableEq, Fintype

def acaoR : ModoR → Simbolo → Option Simbolo × ModoR
  | .le, x => (none, .guarda (x == .um))
  | .guarda b, x => (some (bitParaSimbolo ((x == .um) || b)), .primeiro)
  | .primeiro, .litT => (none, .pulaPrimeiro)
  | .primeiro, x => (some x, .formula true)
  | .pulaPrimeiro, .tick => (none, .pulaPrimeiro)
  | .pulaPrimeiro, .litT => (some .litT, .letras)
  | .pulaPrimeiro, x => (some x, .formula false)
  | .letras, .fimC => (some .fimC, .formula false)
  | .letras, x => (some x, .letras)
  | .formula vz, .sep => (some .sep, .antigos vz)
  | .formula vz, x => (some x, .formula vz)
  | .antigos vz, .sep => (none, .novos vz)
  | .antigos vz, x => (if vz then some x else none, .antigos vz)
  | .novos vz, x => (if vz then none else some x, .novos vz)

/-- Lê o bit da verificadora e a guarda, escreve a disjunção, retira a primeira letra que falta,
copia a fórmula e fica com a palavra antiga (sem letra) ou com a invertida (com letra). -/
def specR : MapaComEstadoSpec ModoR := ⟨.le, acaoR⟩

theorem r_novos (vz : Bool) (B : List Simbolo) :
    reescreveComEstadoDe specR (.novos vz) B = if vz then [] else B := by
  cases vz
  · rw [← List.append_nil B, reescreve_copia specR (.novos false) _ _ (fun x _ => rfl)]
    rfl
  · rw [← List.append_nil B, reescreve_pula specR (.novos true) _ _ (fun x _ => rfl)]
    rfl

theorem r_antigos (vz : Bool) (v w : List Bool) :
    reescreveComEstadoDe specR (.antigos vz) (codificaBits v ++ Simbolo.sep :: codificaBits w) =
      if vz then codificaBits v else codificaBits w := by
  cases vz
  · rw [reescreve_pula specR (.antigos false) _ _ (fun x hx => by
        rcases simbolos_dos_bits v x hx with rfl | rfl <;> rfl),
      reescreve_um specR (.antigos false) (.novos false) _ _ rfl, r_novos]
    rfl
  · rw [reescreve_copia specR (.antigos true) _ _ (fun x hx => by
        rcases simbolos_dos_bits v x hx with rfl | rfl <;> rfl),
      reescreve_um specR (.antigos true) (.novos true) _ _ rfl, r_novos]
    simp

theorem r_formula (vz : Bool) (f : FormulaCrua) (v w : List Bool) :
    reescreveComEstadoDe specR (.formula vz)
        (corpoDaFormula f ++ Simbolo.sep :: (codificaBits v ++ Simbolo.sep :: codificaBits w)) =
      corpoDaFormula f ++ Simbolo.sep :: (if vz then codificaBits v else codificaBits w) := by
  rw [reescreve_copia specR (.formula vz) _ _ (fun x hx => by
      have := simbolos_do_corpo f x hx
      cases x <;> first | rfl | exact absurd rfl this),
    reescreve_emite specR (.formula vz) (.antigos vz) _ _ _ rfl, r_antigos]

theorem r_letras (L R : List Simbolo) (hL : ∀ x ∈ L, x = Simbolo.litT ∨ x = Simbolo.tick) :
    reescreveComEstadoDe specR .letras (L ++ Simbolo.fimC :: R) =
      L ++ Simbolo.fimC :: reescreveComEstadoDe specR (.formula false) R := by
  rw [reescreve_copia specR .letras _ _ (fun x hx => by
      rcases hL x hx with rfl | rfl <;> rfl),
    reescreve_emite specR .letras (.formula false) _ _ _ rfl]

theorem r_correto (s : EstadoIncremental) :
    reescreveComEstado specR (([bitParaSimbolo (verificaNaFita s.2.1 s.2.2.1)] ++
        codificaIncremental s) ++
        Simbolo.sep :: codificaBits (inverteEm [cabeca s.2.2.2] 0 s.2.2.1)) =
      codificaIncremental (passoIncremental s) := by
  obtain ⟨a, f, v, τ⟩ := s
  simp only [passoIncremental]
  rw [codificaIncremental_em_partes, codificaIncremental_em_partes]
  simp only [List.cons_append, List.nil_append, List.append_assoc]
  show reescreveComEstadoDe specR .le _ = _
  rw [reescreve_um specR .le (.guarda (verificaNaFita f v)) _ _
      (by cases verificaNaFita f v <;> rfl),
    reescreve_emite specR (.guarda (verificaNaFita f v)) .primeiro _ (bitParaSimbolo
      (a || verificaNaFita f v)) _ (by cases a <;> cases verificaNaFita f v <;> rfl)]
  congr 1
  cases τ with
  | nil =>
    show reescreveComEstadoDe specR .primeiro (Simbolo.fimC :: _) = _
    rw [reescreve_emite specR .primeiro (.formula true) _ _ _ rfl, r_formula]
    rfl
  | cons i τ =>
    rw [codificaIndices_cons', List.cons_append, reescreve_um specR .primeiro .pulaPrimeiro _ _ rfl,
      List.append_assoc, reescreve_pula specR .pulaPrimeiro _ _ (fun x hx => by
        rw [(List.mem_replicate.mp hx).2]; rfl)]
    cases τ with
    | nil =>
      show reescreveComEstadoDe specR .pulaPrimeiro (Simbolo.fimC :: _) = _
      rw [reescreve_emite specR .pulaPrimeiro (.formula false) _ _ _ rfl, r_formula]
      rfl
    | cons j τ =>
      rw [codificaIndices_cons', List.cons_append,
        reescreve_emite specR .pulaPrimeiro .letras _ _ _ rfl,
        r_letras _ _ (fun x hx => by
          rcases List.mem_append.mp hx with hx | hx
          · exact Or.inr (List.mem_replicate.mp hx).2
          · exact simbolos_dos_indices τ x hx),
        r_formula]
      simp [codificaIndices_cons', palavraSeguinte, cabeca]

/-! ## 7. O filtro da guarda -/

inductive ModoG where
  | inicio | resto
  deriving DecidableEq, Fintype

def acaoG : ModoG → Simbolo → Option Simbolo × ModoG
  | .inicio, x => (some x, .resto)
  | .resto, _ => (none, .resto)

/-- Copia o primeiro símbolo e apaga o resto. -/
def specG : MapaComEstadoSpec ModoG := ⟨.inicio, acaoG⟩

/-- O bit de um símbolo: `um` é verdadeiro. -/
def simboloParaBit (x : Simbolo) : Bool := x == Simbolo.um

theorem g_correto (s : EstadoIncremental) :
    (reescreveComEstado specG (codificaIncremental s)).map simboloParaBit = [s.1] := by
  obtain ⟨a, p⟩ := s
  show (reescreveComEstadoDe specG .inicio (bitParaSimbolo a :: codificaConferencia p)).map _ = _
  rw [reescreve_emite specG .inicio .resto _ _ _ rfl, ← List.append_nil (codificaConferencia p),
    reescreve_pula specG .resto _ _ (fun x _ => rfl)]
  cases a <;> rfl

/-! ## 8. As máquinas -/

/-- A varredura de uma especificação, como TM2 de tempo polinomial. -/
noncomputable def mapa {Mode : Type} [DecidableEq Mode] [Fintype Mode]
    (spec : MapaComEstadoSpec Mode) :
    TM2ComputableInPolyTime (id : List Simbolo → List Simbolo) id (reescreveComEstado spec) :=
  mapaComEstado_computableInPolyTime spec

/-- Uma TM2 sobre palavras, lida através de uma codificação de entrada. -/
noncomputable def naEntrada {S : Type} (e : S → List Simbolo) {g : List Simbolo → List Simbolo}
    (C : TM2ComputableInPolyTime (id : List Simbolo → List Simbolo) id g) :
    TM2ComputableInPolyTime e id (fun s => g (e s)) :=
  Classical.choice (TM2Comp.TM2ComputableInPolyTime.comp_scratch (identidadeComoPalavra e) C)

/-- Um prefixo fixo à frente da palavra. -/
noncomputable def prefixo (u : List Simbolo) :
    TM2ComputableInPolyTime (id : List Simbolo → List Simbolo) id (fun L => u ++ L) where
  tm := TGLExt.AEscolhaDaOrdemNaoMoveAFronteira.maquinaDoPrefixo u
  inputAlphabet := Equiv.refl _
  outputAlphabet := Equiv.refl _
  time := 1
  outputsFun L := by
    have h := TGLExt.AEscolhaDaOrdemNaoMoveAFronteira.maquinaDoPrefixo_run u L
    change TM2OutputsInTime (TGLExt.AEscolhaDaOrdemNaoMoveAFronteira.maquinaDoPrefixo u)
      (List.map id L) (some (List.map id (u ++ L))) _
    simpa only [List.map_id_fun, id_eq, Polynomial.eval_one] using h

/-- A verificadora, com a saída em lista. -/
noncomputable def verificadoraEmLista :
    TM2ComputableInPolyTime codificaEntrada id
      (fun p : FormulaCrua × List Bool => [verificaNaFita p.1 p.2]) :=
  trocaSaida (Classical.choice TGLExt.AMaquinaVerifica.a_verificadora_em_tempo_polinomial)
    (fun _ => rfl)

/-- Do estado ao símbolo do bit da conferência de `(f, v)`. -/
noncomputable def maquinaDaVerificacao :
    TM2ComputableInPolyTime codificaIncremental id
      (fun s : EstadoIncremental => [bitParaSimbolo (verificaNaFita s.2.1 s.2.2.1)]) := by
  let A : TM2ComputableInPolyTime codificaIncremental codificaEntrada
      (fun s : EstadoIncremental => (s.2.1, s.2.2.1)) :=
    trocaSaida (naEntrada codificaIncremental (mapa specP1)) (fun s => p1_correto s)
  let B := Classical.choice (TM2Comp.TM2ComputableInPolyTime.comp_scratch A verificadoraEmLista)
  let C := Classical.choice (TM2Comp.TM2ComputableInPolyTime.comp_scratch B
    (listMap_computableInPolyTime bitParaSimbolo))
  exact trocaSaida C (fun _ => rfl)

/-- Do estado à palavra com a primeira letra que falta invertida, depois de `sep`. -/
noncomputable def maquinaDaInversao :
    TM2ComputableInPolyTime codificaIncremental id
      (fun s : EstadoIncremental =>
        Simbolo.sep :: codificaBits (inverteEm [cabeca s.2.2.2] 0 s.2.2.1)) := by
  let A : TM2ComputableInPolyTime codificaIncremental
      (fun p : ℕ × List Bool => List.replicate p.1 Simbolo.tick ++ codificaBits p.2)
      (fun s : EstadoIncremental => (cabeca s.2.2.2, s.2.2.1)) :=
    trocaSaida (naEntrada codificaIncremental (mapa specP2)) (fun s => p2_correto s)
  let B := Classical.choice (TM2Comp.TM2ComputableInPolyTime.comp_scratch A
    inversaoPontual_computaEmTempoPolinomial)
  let C := Classical.choice (TM2Comp.TM2ComputableInPolyTime.comp_scratch B
    (prefixo [Simbolo.sep]))
  exact trocaSaida C (fun _ => rfl)

/-- ★ A rodada da conferência é TM2 de tempo polinomial, com o estado na entrada e na saída. -/
noncomputable def maquinaDoPassoIncremental :
    TM2ComputableInPolyTime codificaIncremental codificaIncremental passoIncremental := by
  let J := junta (junta maquinaDaVerificacao (identidadeComoPalavra codificaIncremental))
    maquinaDaInversao
  let C := Classical.choice (TM2Comp.TM2ComputableInPolyTime.comp_scratch J (mapa specR))
  exact trocaSaida C (fun s => r_correto s)

/-- A guarda inicial falsa à frente da entrada da conferência. -/
noncomputable def inicializador :
    TM2ComputableInPolyTime codificaConferencia codificaIncremental
      (fun p : EntradaConferencia => ((false, p) : EstadoIncremental)) :=
  trocaSaida (naEntrada codificaConferencia (prefixo [Simbolo.zero])) (fun _ => rfl)

/-- A leitura da guarda. -/
noncomputable def leituraDaGuarda :
    TM2ComputableInPolyTime codificaIncremental codificaSaida
      (fun s : EstadoIncremental => s.1) := by
  let C := Classical.choice (TM2Comp.TM2ComputableInPolyTime.comp_scratch
    (naEntrada codificaIncremental (mapa specG)) (listMap_computableInPolyTime simboloParaBit))
  exact trocaSaida C (fun s => g_correto s)

theorem inverteEm_length (S : List ℕ) (i : ℕ) (w : List Bool) :
    (inverteEm S i w).length = w.length := by
  induction w generalizing i with
  | nil => rfl
  | cons b w ih => simp [inverteEm, ih]

theorem codificaIndices_length_tail (τ : List ℕ) :
    (codificaIndices τ.tail).length ≤ (codificaIndices τ).length := by
  cases τ with
  | nil => exact le_rfl
  | cons i τ =>
    rw [codificaIndices_cons']
    simp only [List.tail_cons, List.length_cons, List.length_append, List.length_replicate]
    omega

/-- A rodada não aumenta o estado. -/
theorem passoIncremental_nao_cresce (s : EstadoIncremental) :
    (codificaIncremental (passoIncremental s)).length ≤ (codificaIncremental s).length + 0 := by
  obtain ⟨a, f, v, τ⟩ := s
  simp only [passoIncremental]
  rw [codificaIncremental_em_partes, codificaIncremental_em_partes]
  have h1 := codificaIndices_length_tail τ
  have h2 : (palavraSeguinte v τ).length = v.length := by
    cases τ with
    | nil => rfl
    | cons i τ => exact inverteEm_length _ _ _
  simp only [List.length_cons, List.length_append, codificaBits, List.length_map, h2]
  omega

/-! ## 9. A conferência dos cortes na fita -/

/-- ★★ A conferência dos `|σ| + 1` cortes é TM2 de tempo polinomial. -/
theorem a_conferencia_dos_cortes_na_fita : ConferenciaDosCortesNaFita := by
  obtain ⟨L⟩ := TGLExt.ARealimentacaoDaRodada.iterado_computaEmTempoPolinomial
    maquinaDoPassoIncremental Simbolo.sep 0 passoIncremental_nao_cresce
  obtain ⟨C₁⟩ := TM2Comp.TM2ComputableInPolyTime.comp_scratch inicializador L
  obtain ⟨C₂⟩ := TM2Comp.TM2ComputableInPolyTime.comp_scratch C₁ leituraDaGuarda
  refine ⟨trocaSaida C₂ (fun p => ?_)⟩
  simp only [Function.comp_apply]
  rw [a_guarda_final]

/-- ★★★ Sem condição: escrever a ordem fiel na fita equivale a `AFronteira`. -/
theorem a_ordem_fiel_na_fita_e_a_fronteira_sem_condicao : OrdemFielNaFita ↔ AFronteira :=
  a_ordem_fiel_na_fita_e_a_fronteira a_conferencia_dos_cortes_na_fita

/-- Sem condição: escrever a ordem fiel na fita equivale a escrever o Nome na fita. -/
theorem a_ordem_fiel_na_fita_e_o_nome_na_fita_sem_condicao : OrdemFielNaFita ↔ NomeNaFita :=
  a_ordem_fiel_na_fita_e_o_nome_na_fita a_conferencia_dos_cortes_na_fita

#print axioms iterado_passoIncremental
#print axioms a_guarda_final
#print axioms p1_correto
#print axioms p2_correto
#print axioms r_correto
#print axioms g_correto
#print axioms maquinaDoPassoIncremental
#print axioms passoIncremental_nao_cresce
#print axioms a_conferencia_dos_cortes_na_fita
#print axioms a_ordem_fiel_na_fita_e_a_fronteira_sem_condicao
#print axioms a_ordem_fiel_na_fita_e_o_nome_na_fita_sem_condicao

end TGLExt.AConferenciaIncremental
