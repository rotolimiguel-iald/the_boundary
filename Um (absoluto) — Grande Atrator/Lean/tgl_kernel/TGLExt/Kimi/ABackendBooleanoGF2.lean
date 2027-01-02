import TGLExt.Kimi.AMaquinaDoDecisorGF2
import TGLExt.FiniteReturnScan
import TGLExt.OLacoDoPomboDadoOPasso

set_option autoImplicit false
set_option maxHeartbeats 1600000

/-!
# Backend Booleano GF(2)

O pacote intermediário contém os pivôs anotados, um terminador e o espectro original.  O leitor de
controle finito, indexado pela dimensão, monta o ponto candidato a partir das posições anotadas e
confere cada equação original.  Nenhuma consistência é inferida da lista de pivôs isoladamente.
-/

namespace TGLExt.Kimi.ABackendBooleanoGF2

open scoped BigOperators
open Turing StateTransition
open TGLExt TGLExt.TraducaoTuring TGLExt.APonteAoTM2
open TGLExt.AMaquinaDoEscalonado TGLExt.ACorrecaoDaEscalonadora
open TGLExt.OSolverGF2 TGLExt.OSolverGF2_Parte3 TGLExt.OSolverGF2_Parte4
open TGLExt.AMorteEARessurreicao
open TGLExt.Kimi.AEspectroDaFormulaAfim
open TGLExt.Kimi.AMaquinaDoDecisorGF2
open CLRS.Chapter34.Turing.PolyBuilder
open GoalPNP.FiniteReturnScan

/-- Código de dois símbolos ternários para o alfabeto da escalonadora. -/
def paraParE : SimboloE → UnaryFrameSym × UnaryFrameSym
  | .b0 => (.tick, .tick)
  | .b1 => (.tick, .separator)
  | .v0 => (.tick, .frameEnd)
  | .v1 => (.separator, .tick)
  | .sep => (.separator, .separator)
  | .fim => (.separator, .frameEnd)
  | .tick => (.frameEnd, .tick)

def deParE : UnaryFrameSym → UnaryFrameSym → SimboloE
  | .tick, .tick => .b0
  | .tick, .separator => .b1
  | .tick, .frameEnd => .v0
  | .separator, .tick => .v1
  | .separator, .separator => .sep
  | .separator, .frameEnd => .fim
  | .frameEnd, .tick => .tick
  | _, _ => .b0

theorem deParE_paraParE (s : SimboloE) : deParE (paraParE s).1 (paraParE s).2 = s := by
  cases s <;> rfl

/-- Concatenação de duas máquinas com a mesma entrada no alfabeto `SimboloE`. -/
noncomputable def juntaE {α : Type} {ea : α → List SimboloE} {X Y : α → List SimboloE}
    (MX : TM2ComputableInPolyTime ea id X) (MY : TM2ComputableInPolyTime ea id Y) :
    TM2ComputableInPolyTime ea id (fun a => X a ++ Y a) :=
  fixedPairSameInputConcat_computableInPolyTime paraParE deParE deParE_paraParE MX MY

/-- Os sete símbolos são injetados no alfabeto compartilhado do leitor já disponível. -/
def eParaSimbolo : SimboloE → Simbolo
  | .b0 => .zero
  | .b1 => .um
  | .v0 => .litF
  | .v1 => .litT
  | .sep => .sep
  | .fim => .fimF
  | .tick => .tick

def simboloParaE : Simbolo → SimboloE
  | .zero => .b0
  | .um => .b1
  | .litF => .v0
  | .litT => .v1
  | .sep => .sep
  | .fimF => .fim
  | .tick => .tick
  | .fimC => .b0

theorem simboloParaE_eParaSimbolo (s : SimboloE) : simboloParaE (eParaSimbolo s) = s := by
  cases s <;> rfl

/-- Empilha uma palavra fixa e para; todo o bloco é um único passo de `stepAux`. -/
def empilhaE (w : List SimboloE) :
    Turing.TM2.Stmt (fun _ : Unit => SimboloE) Bool (Option SimboloE) :=
  w.foldr (fun x q => Turing.TM2.Stmt.push () (fun _ => x) q) Turing.TM2.Stmt.halt

/-- Máquina de palavra constante: drena a entrada e só então escreve a resposta. -/
def maquinaConstanteE (w : List SimboloE) : Turing.FinTM2 where
  K := Unit
  k₀ := ()
  k₁ := ()
  Γ := fun _ => SimboloE
  Λ := Bool
  main := false
  σ := Option SimboloE
  initialState := none
  m
    | false => Turing.TM2.Stmt.pop () (fun _ x => x)
        (Turing.TM2.Stmt.branch Option.isSome
          (Turing.TM2.Stmt.goto fun _ => false) (Turing.TM2.Stmt.goto fun _ => true))
    | true => empilhaE w.reverse

def cfgConstanteE (w : List SimboloE) (l : Option Bool) (v : Option SimboloE)
    (fita : List SimboloE) : (maquinaConstanteE w).Cfg :=
  ⟨l, v, fun _ => fita⟩

theorem init_maquinaConstanteE (w input : List SimboloE) :
    Turing.initList (maquinaConstanteE w) input = cfgConstanteE w (some false) none input := by
  apply (Turing.TM2.Cfg.mk.injEq ..).mpr
  exact ⟨rfl, rfl, rfl⟩

theorem halt_maquinaConstanteE (w : List SimboloE) :
    Turing.haltList (maquinaConstanteE w) w = cfgConstanteE w none none w := by
  apply (Turing.TM2.Cfg.mk.injEq ..).mpr
  exact ⟨rfl, rfl, rfl⟩

theorem stepConstanteE_cons (w : List SimboloE) (v : Option SimboloE)
    (x : SimboloE) (input : List SimboloE) :
    (maquinaConstanteE w).step (cfgConstanteE w (some false) v (x :: input)) =
      some (cfgConstanteE w (some false) (some x) input) := rfl

theorem stepConstanteE_vazio (w : List SimboloE) (v : Option SimboloE) :
    (maquinaConstanteE w).step (cfgConstanteE w (some false) v []) =
      some (cfgConstanteE w (some true) none []) := rfl

theorem stepAux_empilhaE (w : List SimboloE) (v : Option SimboloE)
    (S : Unit → List SimboloE) :
    Turing.TM2.stepAux (empilhaE w) v S =
      ⟨none, v, fun _ => w.reverse ++ S ()⟩ := by
  induction w generalizing S with
  | nil => rfl
  | cons x w ih =>
      change Turing.TM2.stepAux (empilhaE w) v
        (Function.update S () (x :: S ())) = _
      have hS : Function.update S () (x :: S ()) = (fun _ => x :: S ()) := by
        funext u
        cases u
        rfl
      rw [hS, ih]
      apply (Turing.TM2.Cfg.mk.injEq ..).mpr
      refine ⟨rfl, rfl, funext ?_⟩
      intro u
      cases u
      simp [List.reverse_cons, List.append_assoc]

theorem stepConstanteE_final (w : List SimboloE) :
    (maquinaConstanteE w).step (cfgConstanteE w (some true) none []) =
      some (cfgConstanteE w none none w) := by
  change some (Turing.TM2.stepAux (empilhaE w.reverse) none (fun _ => [])) = _
  rw [stepAux_empilhaE]
  apply congrArg some
  apply (Turing.TM2.Cfg.mk.injEq ..).mpr
  refine ⟨rfl, rfl, funext ?_⟩
  intro u
  cases u
  simp

theorem correr_drenoConstanteE (w input : List SimboloE) (v : Option SimboloE) :
    correrE (maquinaConstanteE w) (cfgConstanteE w (some false) v input)
      (input.length + 1) = some (cfgConstanteE w (some true) none []) := by
  induction input generalizing v with
  | nil =>
      rw [correrE, stepConstanteE_vazio]
      rfl
  | cons x input ih =>
      rw [List.length_cons, correrE, stepConstanteE_cons]
      simpa [Nat.add_assoc] using ih (some x)

theorem correr_maquinaConstanteE (w input : List SimboloE) :
    correrE (maquinaConstanteE w) (Turing.initList (maquinaConstanteE w) input)
      (input.length + 2) = some (Turing.haltList (maquinaConstanteE w) w) := by
  rw [init_maquinaConstanteE, halt_maquinaConstanteE]
  have hd := correr_drenoConstanteE w input none
  have hf : correrE (maquinaConstanteE w) (cfgConstanteE w (some true) none []) 1 =
      some (cfgConstanteE w none none w) := by
    rw [correrE, stepConstanteE_final]
    rfl
  have hc := correrE_comp (maquinaConstanteE w) (input.length + 1) 1 _ _ _ hd hf
  simpa using hc

/-- Uma palavra fixa é calculada em tempo `|entrada| + 2`. -/
noncomputable def constante_computaEmTempoPolinomial (w : List SimboloE) :
    TM2ComputableInPolyTime (id : List SimboloE → List SimboloE) id (fun _ => w) where
  tm := maquinaConstanteE w
  inputAlphabet := Equiv.refl _
  outputAlphabet := Equiv.refl _
  time := Polynomial.X + 2
  outputsFun input := by
    have h := correrE_comoExecucaoLimitada (maquinaConstanteE w) (input.length + 2)
      (Turing.initList (maquinaConstanteE w) input)
      (Turing.haltList (maquinaConstanteE w) w) (correr_maquinaConstanteE w input)
    change TM2OutputsInTime (maquinaConstanteE w) (input.map id) (some (w.map id)) _
    simpa only [Turing.TM2OutputsInTime, List.map_id, Polynomial.eval_add,
      Polynomial.eval_X, Polynomial.eval_ofNat, id_eq, Option.map_some] using h

/-- Uma célula `fim`, calculada por uma TM2 com a entrada espectral dada. -/
noncomputable def maquinaDoFim :
    TM2ComputableInPolyTime codificaEntradaEspectral id (fun _ => [SimboloE.fim]) := by
  let I := Fronteira418.identidadeComoPalavra codificaEntradaEspectral
  let C := Classical.choice (TM2Comp.TM2ComputableInPolyTime.comp_scratch I
    (constante_computaEmTempoPolinomial [SimboloE.fim]))
  exact TGLExt.AOrdemFielNaFita.trocaSaida C (fun _ => rfl)

/-- O pacote físico conserva os pivôs e a entrada original, separados pelo primeiro `fim`. -/
def pacoteBackend (q : EntradaEspectral) : List SimboloE :=
  pivotsDaEntrada q ++ [SimboloE.fim] ++ codificaEntradaEspectral q

noncomputable def maquinaDoPacoteBackend :
    TM2ComputableInPolyTime codificaEntradaEspectral id pacoteBackend := by
  let I := Fronteira418.identidadeComoPalavra codificaEntradaEspectral
  let SI := juntaE maquinaDoFim I
  let J := juntaE escalonadora_computaEmTempoPolinomial SI
  exact TGLExt.AOrdemFielNaFita.trocaSaida J (fun _ => by simp [pacoteBackend, List.append_assoc])

/-- Entrada do leitor: espectro original e palavra de pivôs, nessa ordem no tipo e na fita inversa. -/
abbrev EntradaBackend (n : ℕ) := Espectro2 n × List SimboloE

def codificaEntradaBackend {n : ℕ} (p : EntradaBackend n) : List SimboloE :=
  p.2 ++ [SimboloE.fim] ++ codificaEspectro p.1

/-- O pacote produzido pela primeira máquina é a codificação do par esperado pelo leitor. -/
theorem pacoteBackend_eq_codificaEntradaBackend (q : EntradaEspectral) :
    pacoteBackend q = codificaEntradaBackend (q.2, pivotsDaEntrada q) := rfl

/-- Fases do único percurso: primeiro os pivôs anotados, depois as equações originais. -/
inductive FaseGF2 where
  | valorPivo | mascaraPivo | posicaoPivo | mascaraOriginal | separadorOriginal | final | erro
  deriving DecidableEq, Fintype

/-- O estado é finito para cada dimensão: o candidato está no registro, não apenas em pivôs. -/
structure EstadoGF2 (n : ℕ) where
  fase : FaseGF2
  candidato : Fin n → Bool
  valor : Bool
  pos : Fin (n + 1)
  paridade : ZMod 2
  ok : Bool
  deriving Fintype

def zeroPos (n : ℕ) : Fin (n + 1) := ⟨0, Nat.zero_lt_succ n⟩

def sucLimitado {n : ℕ} (i : Fin (n + 1)) : Fin (n + 1) :=
  ⟨min n (i.val + 1), by omega⟩

@[simp] theorem sucLimitado_val {n : ℕ} (i : Fin (n + 1)) (hi : i.val < n) :
    (sucLimitado i).val = i.val + 1 := by
  simp [sucLimitado, min_eq_right (by omega : i.val + 1 ≤ n)]

/-- Escrita do valor de um pivô na coordenada anotada; fora da dimensão não altera o ponto. -/
def escreveCandidato {n : ℕ} (x : Fin n → Bool) (k : ℕ) (b : Bool) : Fin n → Bool :=
  if h : k < n then Function.update x ⟨k, h⟩ b else x

def fechaPivo {n : ℕ} (s : EstadoGF2 n) (k : ℕ) : EstadoGF2 n :=
  { s with
    fase := .valorPivo
    candidato := escreveCandidato s.candidato k s.valor
    pos := zeroPos n }

def passoGF2 {n : ℕ} (s : EstadoGF2 n) (x : SimboloE) : EstadoGF2 n :=
  match s.fase, x with
  | .valorPivo, .v0 => { s with fase := .mascaraPivo, valor := false, pos := zeroPos n }
  | .valorPivo, .v1 => { s with fase := .mascaraPivo, valor := true, pos := zeroPos n }
  | .valorPivo, .fim =>
      { s with fase := .mascaraOriginal, pos := zeroPos n, paridade := 0 }
  | .mascaraPivo, .b0 =>
      if s.pos.val < n then { s with pos := sucLimitado s.pos } else { s with fase := .erro }
  | .mascaraPivo, .b1 =>
      if s.pos.val < n then { s with pos := sucLimitado s.pos } else { s with fase := .erro }
  | .mascaraPivo, .tick =>
      if s.pos.val = n then
        { s with fase := .posicaoPivo, pos := sucLimitado (zeroPos n) }
      else { s with fase := .erro }
  | .mascaraPivo, .sep =>
      if s.pos.val = n then fechaPivo s 0 else { s with fase := .erro }
  | .posicaoPivo, .tick => { s with pos := sucLimitado s.pos }
  | .posicaoPivo, .sep => fechaPivo s s.pos.val
  | .mascaraOriginal, .b0 =>
      if s.pos.val < n then
        { s with pos := sucLimitado s.pos }
      else { s with fase := .erro }
  | .mascaraOriginal, .b1 =>
      if h : s.pos.val < n then
        { s with
          pos := sucLimitado s.pos
          paridade := s.paridade + (if s.candidato ⟨s.pos.val, h⟩ then 1 else 0) }
      else { s with fase := .erro }
  | .mascaraOriginal, .v0 =>
      if s.pos.val = n then
        { s with fase := .separadorOriginal, ok := s.ok && decide (s.paridade = 0) }
      else { s with fase := .erro }
  | .mascaraOriginal, .v1 =>
      if s.pos.val = n then
        { s with fase := .separadorOriginal, ok := s.ok && decide (s.paridade = 1) }
      else { s with fase := .erro }
  | .mascaraOriginal, .fim => { s with fase := .final }
  | .separadorOriginal, .sep =>
      { s with fase := .mascaraOriginal, pos := zeroPos n, paridade := 0 }
  | .final, _ => s
  | .erro, _ => s
  | _, _ => { s with fase := .erro }

def estadoInicialGF2 (n : ℕ) : EstadoGF2 n where
  fase := .valorPivo
  candidato := fun _ => false
  valor := false
  pos := zeroPos n
  paridade := 0
  ok := true

def vereditoGF2 {n : ℕ} (s : EstadoGF2 n) : Option Bool :=
  some (decide (s.fase = .final) && s.ok)

def leitorGF2 (n : ℕ) : Reader (EstadoGF2 n) Bool where
  start := estadoInicialGF2 n
  advance s x := passoGF2 s (simboloParaE x)
  verdict := vereditoGF2

/-- O bit calculado pelo percurso; na entrada canônica provaremos que é `decideGF2`. -/
def decideBackend {n : ℕ} (p : EntradaBackend n) : Bool :=
  ((leitorGF2 n).read ((codificaEntradaBackend p).map eParaSimbolo)).getD false

theorem read_leitorGF2 (n : ℕ) (p : EntradaBackend n) :
    (leitorGF2 n).read ((codificaEntradaBackend p).map eParaSimbolo) = some (decideBackend p) := by
  simp only [Reader.read, decideBackend, leitorGF2, vereditoGF2, Option.getD_some]

/-- A leitora finita existente fornece uma TM2 linear para o backend Booleano. -/
noncomputable def backendBooleano_computaEmTempoPolinomial (n : ℕ) :
    TM2ComputableInPolyTime
      (fun p : EntradaBackend n => (codificaEntradaBackend p).map eParaSimbolo)
      TM2Comp.boolEncoding (decideBackend) := by
  let R := (leitorGF2 n).onEncoding
    (fun p : EntradaBackend n => (codificaEntradaBackend p).map eParaSimbolo)
    (fun p => some (decideBackend p)) (read_leitorGF2 n)
  exact TGLExt.AOrdemFielNaFita.trocaSaida R (fun p => by cases decideBackend p <;> rfl)

/-! ## O candidato lido das posições anotadas -/

def CompatíveisAnotados {n : ℕ}
    (R : List ((Fin n → Bool) × ZMod 2 × Fin n)) : Prop :=
  ∀ t ∈ R, ∀ u ∈ R, t.2.2 = u.2.2 → decide (t.2.1 = 1) = decide (u.2.1 = 1)

def candidatoDeAnotados {n : ℕ}
    (R : List ((Fin n → Bool) × ZMod 2 × Fin n)) : Fin n → Bool :=
  R.foldl (fun x t => escreveCandidato x t.2.2.val (decide (t.2.1 = 1))) (fun _ => false)

theorem compatíveis_de_bemFormados {n : ℕ}
    (R : List ((Fin n → Bool) × ZMod 2 × Fin n)) (hR : BemFormados R) :
    CompatíveisAnotados R := by
  intro t ht u hu htu
  have hbt := hR.2 t ht
  have hbu := hR.2 u hu
  have htm : (t.1, t.2.1) ∈ semAnotacoes R := List.mem_map.mpr ⟨t, ht, rfl⟩
  have hum : (u.1, u.2.1) ∈ semAnotacoes R := List.mem_map.mpr ⟨u, hu, rfl⟩
  have heq := hR.1.2.1 (t.1, t.2.1) htm (u.1, u.2.1) hum t.2.2 hbt (by
    rw [hbu, htu])
  exact congrArg (fun p => decide (p.2 = 1)) heq

theorem candidatoFold_apply {n : ℕ}
    (R : List ((Fin n → Bool) × ZMod 2 × Fin n)) (hcomp : CompatíveisAnotados R)
    (x : Fin n → Bool) (j : Fin n) :
    (R.foldl (fun y t => escreveCandidato y t.2.2.val (decide (t.2.1 = 1))) x) j =
      match R.find? (fun t => decide (t.2.2 = j)) with
      | none => x j
      | some t => decide (t.2.1 = 1) := by
  induction R generalizing x with
  | nil => rfl
  | cons t R ih =>
      have hcompR : CompatíveisAnotados R := by
        intro a ha b hb hab
        exact hcomp a (by simp [ha]) b (by simp [hb]) hab
      simp only [List.foldl_cons]
      rw [ih hcompR]
      by_cases ht : t.2.2 = j
      · rw [List.find?_cons_of_pos (by simp [ht])]
        cases hf : R.find? (fun u => decide (u.2.2 = j)) with
        | none =>
            simp [escreveCandidato, ht]
        | some u =>
            have hu : u ∈ R := List.mem_of_find?_eq_some hf
            have huj : u.2.2 = t.2.2 := by
              have hp := List.find?_some hf
              simp only [decide_eq_true_eq] at hp
              exact hp.trans ht.symm
            exact (hcomp t (by simp) u (by simp [hu]) huj.symm).symm
      · rw [List.find?_cons_of_neg (by simp [ht])]
        simp [escreveCandidato, Ne.symm ht]

theorem find_semAnotacoes {n : ℕ}
    (R : List ((Fin n → Bool) × ZMod 2 × Fin n))
    (hpos : ∀ t ∈ R, bitPivo t.1 = some t.2.2) (j : Fin n) :
    (semAnotacoes R).find? (fun p => decide (bitPivo p.1 = some j)) =
      (R.find? (fun t => decide (t.2.2 = j))).map (fun t => (t.1, t.2.1)) := by
  induction R with
  | nil => rfl
  | cons t R ih =>
      have ht := hpos t (by simp)
      have htail : ∀ u ∈ R, bitPivo u.1 = some u.2.2 := fun u hu => hpos u (by simp [hu])
      simp only [semAnotacoes, List.map_cons]
      by_cases htj : t.2.2 = j
      · rw [List.find?_cons_of_pos (by simp [ht, htj]),
          List.find?_cons_of_pos (by simp [htj])]
        rfl
      · rw [List.find?_cons_of_neg (by simp [ht, htj]),
          List.find?_cons_of_neg (by simp [htj])]
        exact ih htail

theorem candidatoDeAnotados_eq_pontoConstruido {n : ℕ}
    (R : List ((Fin n → Bool) × ZMod 2 × Fin n)) (hR : BemFormados R) :
    candidatoDeAnotados R = pontoConstruido (semAnotacoes R) := by
  funext j
  unfold candidatoDeAnotados pontoConstruido
  rw [candidatoFold_apply R (compatíveis_de_bemFormados R hR), find_semAnotacoes R hR.2]
  cases R.find? (fun t => decide (t.2.2 = j)) <;> rfl

/-- O candidato físico da palavra da escalonadora é exatamente a ressurreição construtiva. -/
theorem candidato_da_escalonadora {n : ℕ} (S : Espectro2 n) :
    candidatoDeAnotados (processaAnotado S []) = ressurreicaoConstrutiva S := by
  rw [candidatoDeAnotados_eq_pontoConstruido _
    (BemFormados_processaAnotado S [] BemFormados_nil), semAnotacoes_processaAnotado]
  rfl

/-! ## O percurso exato dos pivôs -/

theorem fold_map_leitorGF2 {n : ℕ} (w : List SimboloE) (s : EstadoGF2 n) :
    (w.map eParaSimbolo).foldl (leitorGF2 n).advance s = w.foldl passoGF2 s := by
  induction w generalizing s with
  | nil => rfl
  | cons x w ih =>
      simp only [List.map_cons, List.foldl_cons, leitorGF2, simboloParaE_eParaSimbolo]
      exact ih _

theorem fold_mascaraPivo {n : ℕ} (bits : List Bool) (s : EstadoGF2 n)
    (hf : s.fase = .mascaraPivo) (hb : s.pos.val + bits.length ≤ n) :
    ∃ p : Fin (n + 1), p.val = s.pos.val + bits.length ∧
      (bits.map simboloDeBit).foldl passoGF2 s = { s with pos := p } := by
  induction bits generalizing s with
  | nil => exact ⟨s.pos, rfl, rfl⟩
  | cons b bits ih =>
      have hlt : s.pos.val < n := by simp only [List.length_cons] at hb; omega
      have hstep : passoGF2 s (simboloDeBit b) = { s with pos := sucLimitado s.pos } := by
        cases b <;> simp [simboloDeBit, passoGF2, hf, hlt]
      rw [List.map_cons, List.foldl_cons, hstep]
      have hb' : (sucLimitado s.pos).val + bits.length ≤ n := by
        rw [sucLimitado_val s.pos hlt]
        simp only [List.length_cons] at hb
        omega
      obtain ⟨p, hp, hfold⟩ := ih { s with pos := sucLimitado s.pos } (by simp [hf]) hb'
      refine ⟨p, ?_, ?_⟩
      · rw [hp, sucLimitado_val s.pos hlt]
        simp only [List.length_cons]
        omega
      · simpa using hfold

theorem fold_posicaoPivo_ticks {n : ℕ} (k : ℕ) (s : EstadoGF2 n)
    (hf : s.fase = .posicaoPivo) (hb : s.pos.val + k ≤ n) :
    ∃ p : Fin (n + 1), p.val = s.pos.val + k ∧
      (List.replicate k SimboloE.tick).foldl passoGF2 s = { s with pos := p } := by
  induction k generalizing s with
  | zero => exact ⟨s.pos, rfl, rfl⟩
  | succ k ih =>
      have hlt : s.pos.val < n := by omega
      have hstep : passoGF2 s SimboloE.tick = { s with pos := sucLimitado s.pos } := by
        simp [passoGF2, hf]
      rw [List.replicate_succ, List.foldl_cons, hstep]
      have hb' : (sucLimitado s.pos).val + k ≤ n := by
        rw [sucLimitado_val s.pos hlt]
        omega
      obtain ⟨p, hp, hfold⟩ := ih { s with pos := sucLimitado s.pos } (by simp [hf]) hb'
      refine ⟨p, ?_, ?_⟩
      · rw [hp, sucLimitado_val s.pos hlt]
        omega
      · simpa using hfold

theorem fold_ticks_sep {n : ℕ} (k : ℕ) (hk : k < n) (s : EstadoGF2 n)
    (hf : s.fase = .mascaraPivo) (hn : s.pos.val = n) :
    ((List.replicate k SimboloE.tick) ++ [SimboloE.sep]).foldl passoGF2 s = fechaPivo s k := by
  cases k with
  | zero => simp [passoGF2, hf, hn]
  | succ k =>
      have hstep : passoGF2 s SimboloE.tick =
          { s with fase := .posicaoPivo, pos := sucLimitado (zeroPos n) } := by
        simp [passoGF2, hf, hn]
      rw [List.replicate_succ, List.cons_append, List.foldl_cons, hstep]
      have hzero : (zeroPos n).val < n := by simp [zeroPos]; omega
      have hone : (sucLimitado (zeroPos n)).val = 1 := by
        rw [sucLimitado_val _ hzero]
        rfl
      have hb : (sucLimitado (zeroPos n)).val + k ≤ n := by rw [hone]; omega
      obtain ⟨p, hp, hfold⟩ := fold_posicaoPivo_ticks k
        ({ s with fase := .posicaoPivo, pos := sucLimitado (zeroPos n) }) rfl hb
      rw [List.foldl_append, hfold]
      simp [passoGF2, fechaPivo, hp, hone, Nat.add_comm]

theorem fold_encodePivo {n : ℕ} (t : (Fin n → Bool) × ZMod 2 × Fin n)
    (s : EstadoGF2 n) (hf : s.fase = .valorPivo) :
    (encodePivo t).foldl passoGF2 s =
      { s with
        fase := .valorPivo
        candidato := escreveCandidato s.candidato t.2.2.val (decide (t.2.1 = 1))
        valor := decide (t.2.1 = 1)
        pos := zeroPos n } := by
  have hvalor : passoGF2 s (simboloDeValor (t.2.1 = 1)) =
      { s with fase := .mascaraPivo, valor := decide (t.2.1 = 1), pos := zeroPos n } := by
    by_cases h : t.2.1 = 1 <;> simp [simboloDeValor, h, passoGF2, hf]
  simp only [encodePivo, pivNaPilha, List.cons_append]
  rw [List.foldl_cons, hvalor]
  rw [List.append_assoc, List.foldl_append]
  obtain ⟨p, hp, hfold⟩ := fold_mascaraPivo (List.ofFn t.1)
    ({ s with fase := .mascaraPivo, valor := decide (t.2.1 = 1), pos := zeroPos n }) rfl
      (by simp [zeroPos])
  rw [codificaMascara_eq_map_ofFn, hfold]
  have hpn : p.val = n := by simpa [zeroPos] using hp
  have hnext := fold_ticks_sep t.2.2.val t.2.2.isLt
    ({ s with fase := .mascaraPivo, valor := decide (t.2.1 = 1), pos := p }) rfl hpn
  change ((List.replicate t.2.2.val SimboloE.tick) ++ [SimboloE.sep]).foldl passoGF2
    ({ s with fase := .mascaraPivo, valor := decide (t.2.1 = 1), pos := p }) = _
  rw [hnext]
  rfl

theorem fold_pivosAnotados {n : ℕ}
    (R : List ((Fin n → Bool) × ZMod 2 × Fin n)) (s : EstadoGF2 n)
    (hf : s.fase = .valorPivo) :
    ((R.flatMap encodePivo).foldl passoGF2 s).fase = .valorPivo ∧
      ((R.flatMap encodePivo).foldl passoGF2 s).candidato =
        R.foldl (fun x t => escreveCandidato x t.2.2.val (decide (t.2.1 = 1))) s.candidato := by
  induction R generalizing s with
  | nil => exact ⟨hf, rfl⟩
  | cons t R ih =>
      rw [List.flatMap_cons, List.foldl_append, fold_encodePivo t s hf]
      exact ih _ rfl

/-- Depois do primeiro terminador, o registro contém exatamente o candidato dos pivôs. -/
theorem candidato_apos_pacote {n : ℕ}
    (R : List ((Fin n → Bool) × ZMod 2 × Fin n)) :
    (((R.flatMap encodePivo) ++ [SimboloE.fim]).foldl passoGF2 (estadoInicialGF2 n)).candidato =
      candidatoDeAnotados R := by
  rw [List.foldl_append]
  have h := fold_pivosAnotados R (estadoInicialGF2 n) rfl
  simp only [List.foldl_cons, List.foldl_nil]
  rw [show passoGF2 ((R.flatMap encodePivo).foldl passoGF2 (estadoInicialGF2 n)) SimboloE.fim =
      { (R.flatMap encodePivo).foldl passoGF2 (estadoInicialGF2 n) with
        fase := .mascaraOriginal, pos := zeroPos n, paridade := 0 } from by
    simp [passoGF2, h.1]]
  exact h.2

/-! ## A conferência contra o espectro original -/

def bitEm {n : ℕ} (x : Fin n → Bool) (k : ℕ) : Bool :=
  if h : k < n then x ⟨k, h⟩ else false

def somatorioGF2 (x : ℕ → Bool) (k : ℕ) : List Bool → ZMod 2
  | [] => 0
  | b :: bits => (if b && x k then 1 else 0) + somatorioGF2 x (k + 1) bits

theorem somatorioGF2_ofFn (n : ℕ) (x : ℕ → Bool) (k : ℕ) (a : Fin n → Bool) :
    somatorioGF2 x k (List.ofFn a) =
      ∑ i : Fin n, (if a i && x (k + i.val) then (1 : ZMod 2) else 0) := by
  induction n generalizing k with
  | zero => rfl
  | succ n ih =>
      rw [List.ofFn_succ, Fin.sum_univ_succ]
      simp only [somatorioGF2, Fin.val_zero, Nat.add_zero]
      rw [ih (k + 1) (fun i => a i.succ)]
      congr 1
      apply Finset.sum_congr rfl
      intro i _
      simp only [Fin.val_succ]
      rw [show k + 1 + i.val = k + (i.val + 1) by omega]
      rfl

theorem somatorioGF2_eq_paridade2 {n : ℕ} (x : Fin n → Bool) (a : Fin n → Bool) :
    somatorioGF2 (bitEm x) 0 (List.ofFn a) = paridade2 x a := by
  rw [somatorioGF2_ofFn]
  unfold paridade2
  apply Finset.sum_congr rfl
  intro i _
  simp [bitEm, i.isLt]

theorem ok_fold_pivosAnotados {n : ℕ}
    (R : List ((Fin n → Bool) × ZMod 2 × Fin n)) (s : EstadoGF2 n)
    (hf : s.fase = .valorPivo) :
    ((R.flatMap encodePivo).foldl passoGF2 s).ok = s.ok := by
  induction R generalizing s with
  | nil => rfl
  | cons t R ih =>
      rw [List.flatMap_cons, List.foldl_append, fold_encodePivo t s hf]
      exact ih _ rfl

theorem campos_apos_pacote {n : ℕ}
    (R : List ((Fin n → Bool) × ZMod 2 × Fin n)) :
    let s := ((R.flatMap encodePivo) ++ [SimboloE.fim]).foldl passoGF2 (estadoInicialGF2 n)
    s.fase = .mascaraOriginal ∧ s.candidato = candidatoDeAnotados R ∧
      s.pos = zeroPos n ∧ s.paridade = 0 ∧ s.ok = true := by
  intro s
  have h := fold_pivosAnotados R (estadoInicialGF2 n) rfl
  have hstep : passoGF2 ((R.flatMap encodePivo).foldl passoGF2 (estadoInicialGF2 n))
      SimboloE.fim =
      { (R.flatMap encodePivo).foldl passoGF2 (estadoInicialGF2 n) with
        fase := .mascaraOriginal, pos := zeroPos n, paridade := 0 } := by
    simp [passoGF2, h.1]
  have hs : s = { (R.flatMap encodePivo).foldl passoGF2 (estadoInicialGF2 n) with
      fase := .mascaraOriginal, pos := zeroPos n, paridade := 0 } := by
    simp only [s, List.foldl_append, List.foldl_cons, List.foldl_nil, hstep]
  rw [hs]
  exact ⟨rfl, h.2, rfl, rfl, ok_fold_pivosAnotados R (estadoInicialGF2 n) rfl⟩

theorem fold_mascaraOriginal {n : ℕ} (bits : List Bool) (s : EstadoGF2 n)
    (hf : s.fase = .mascaraOriginal) (hb : s.pos.val + bits.length ≤ n) :
    ∃ p : Fin (n + 1), p.val = s.pos.val + bits.length ∧
      (bits.map simboloDeBit).foldl passoGF2 s =
        { s with
          pos := p
          paridade := s.paridade + somatorioGF2 (bitEm s.candidato) s.pos.val bits } := by
  induction bits generalizing s with
  | nil => exact ⟨s.pos, rfl, by simp [somatorioGF2]⟩
  | cons b bits ih =>
      have hlt : s.pos.val < n := by simp only [List.length_cons] at hb; omega
      have hstep : passoGF2 s (simboloDeBit b) =
          { s with
            pos := sucLimitado s.pos
            paridade := s.paridade + (if b && bitEm s.candidato s.pos.val then 1 else 0) } := by
        cases b <;> simp [simboloDeBit, passoGF2, hf, hlt, bitEm]
      rw [List.map_cons, List.foldl_cons, hstep]
      have hb' : (sucLimitado s.pos).val + bits.length ≤ n := by
        rw [sucLimitado_val s.pos hlt]
        simp only [List.length_cons] at hb
        omega
      obtain ⟨p, hp, hfold⟩ := ih
        ({ s with
          pos := sucLimitado s.pos
          paridade := s.paridade + (if b && bitEm s.candidato s.pos.val then 1 else 0) })
        (by simp [hf]) hb'
      refine ⟨p, ?_, ?_⟩
      · rw [hp, sucLimitado_val s.pos hlt]
        simp only [List.length_cons]
        omega
      · rw [hfold]
        simp only [somatorioGF2]
        congr 1
        simp only [sucLimitado_val s.pos hlt]
        rw [add_assoc]

theorem fold_codificaEquacao {n : ℕ} (e : (Fin n → Bool) × ZMod 2)
    (s : EstadoGF2 n) (hf : s.fase = .mascaraOriginal)
    (hp : s.pos = zeroPos n) (hz : s.paridade = 0) :
    (codificaEquacao e).foldl passoGF2 s =
      { s with
        fase := .mascaraOriginal
        pos := zeroPos n
        paridade := 0
        ok := s.ok && decide (paridade2 s.candidato e.1 = e.2) } := by
  rw [codificaEquacao, List.foldl_append]
  obtain ⟨p, hpval, hfold⟩ := fold_mascaraOriginal (List.ofFn e.1) s hf (by simp [hp, zeroPos])
  rw [codificaMascara_eq_map_ofFn, hfold]
  have hpn : p.val = n := by
    rw [hpval, hp]
    simp [zeroPos]
  rw [hp, hz]
  have hpar : somatorioGF2 (bitEm s.candidato) 0 (List.ofFn e.1) =
      paridade2 s.candidato e.1 := by
    simpa [zeroPos] using somatorioGF2_eq_paridade2 s.candidato e.1
  change ([simboloDeValor (e.2 = 1), SimboloE.sep]).foldl passoGF2
    ({ s with pos := p, paridade := (0 + somatorioGF2 (bitEm s.candidato) (zeroPos n).val
      (List.ofFn e.1)) }) = _
  by_cases hv : e.2 = 1
  · simp [simboloDeValor, hv, passoGF2, hf, hpn, hpar, zeroPos]
  · have hv0 : e.2 = 0 := (zmod2_exaustivo e.2).resolve_right hv
    simp [simboloDeValor, hv0, passoGF2, hf, hpn, hpar, zeroPos]

theorem fold_espectroOriginal {n : ℕ} (S : Espectro2 n) (s : EstadoGF2 n)
    (hf : s.fase = .mascaraOriginal) (hp : s.pos = zeroPos n) (hz : s.paridade = 0) :
    let t := (S.flatMap codificaEquacao ++ [SimboloE.fim]).foldl passoGF2 s
    t.fase = .final ∧ t.candidato = s.candidato ∧
      t.ok = (s.ok && serveEspectro2 s.candidato S) := by
  induction S generalizing s with
  | nil => simp [passoGF2, hf, serveEspectro2]
  | cons e S ih =>
      rw [List.flatMap_cons, List.append_assoc, List.foldl_append]
      rw [fold_codificaEquacao e s hf hp hz]
      have h := ih
        ({ s with
          fase := .mascaraOriginal
          pos := zeroPos n
          paridade := 0
          ok := s.ok && decide (paridade2 s.candidato e.1 = e.2) }) rfl rfl rfl
      obtain ⟨hfinal, hcand, hok⟩ := h
      refine ⟨hfinal, hcand, ?_⟩
      rw [hok]
      have heq : decide (paridade2 s.candidato e.1 = e.2) =
          (paridade2 s.candidato e.1 == e.2) := by
        apply Bool.eq_iff_iff.mpr
        simp
      rw [heq]
      simp [serveEspectro2, Bool.and_assoc]

/-- Na entrada canônica, o backend calcula o bit funcional `decideGF2`. -/
theorem decideBackend_canonico {n : ℕ} (S : Espectro2 n) :
    decideBackend (S, palavraDosPivots S) = decideGF2 S := by
  unfold decideBackend Reader.read
  rw [fold_map_leitorGF2]
  change ((vereditoGF2 ((codificaEntradaBackend (S, palavraDosPivots S)).foldl passoGF2
    (estadoInicialGF2 n))).getD false) = _
  rw [codificaEntradaBackend, codificaEspectro, List.foldl_append]
  simp only [palavraDosPivots]
  have hpack := campos_apos_pacote (processaAnotado S [])
  obtain ⟨hf, hcand, hp, hz, hok⟩ := hpack
  have hspec := fold_espectroOriginal S
    (((processaAnotado S []).flatMap encodePivo ++ [SimboloE.fim]).foldl passoGF2
      (estadoInicialGF2 n)) hf hp hz
  obtain ⟨hfinal, hcandFinal, hokFinal⟩ := hspec
  have htok : (((processaAnotado S []).flatMap encodePivo ++ [SimboloE.fim]).foldl passoGF2
        (estadoInicialGF2 n) |> (S.flatMap codificaEquacao ++ [SimboloE.fim]).foldl passoGF2).ok =
      serveEspectro2 (ressurreicaoConstrutiva S) S := by
    rw [hokFinal, hok]
    simp only [Bool.true_and]
    rw [hcand, candidato_da_escalonadora]
  unfold vereditoGF2
  rw [hfinal]
  simp only [decide_true, Bool.true_and, Option.getD_some]
  simpa [decideGF2] using htok

/-! ## Composição da escalonadora com a leitora Booleana -/

/-- A mesma máquina do pacote, vista em uma dimensão fixa. -/
noncomputable def pacoteBackend_dim (n : ℕ) :
    TM2ComputableInPolyTime (codificaEspectro : Espectro2 n → List SimboloE) id
      (fun S => pacoteBackend ⟨n, S⟩) where
  tm := maquinaDoPacoteBackend.tm
  inputAlphabet := maquinaDoPacoteBackend.inputAlphabet
  outputAlphabet := maquinaDoPacoteBackend.outputAlphabet
  time := maquinaDoPacoteBackend.time
  outputsFun S := by
    simpa [codificaEntradaEspectral] using maquinaDoPacoteBackend.outputsFun ⟨n, S⟩

/-- A entrada tipada do backend, já transportada ao alfabeto do leitor finito. -/
noncomputable def entradaDoBackend_dim (n : ℕ) :
    TM2ComputableInPolyTime (codificaEspectro : Espectro2 n → List SimboloE)
      (fun p : EntradaBackend n => (codificaEntradaBackend p).map eParaSimbolo)
      (fun S => (S, pivotsDaEntrada ⟨n, S⟩)) := by
  let P := pacoteBackend_dim n
  let PM := Classical.choice (TM2Comp.TM2ComputableInPolyTime.comp_scratch P
    (listMap_computableInPolyTime eParaSimbolo))
  exact TGLExt.AOrdemFielNaFita.trocaSaida PM (fun _ => rfl)

/-- Para cada dimensão, uma TM2 polinomial real vai de `codificaEspectro S` a `decideGF2 S`. -/
noncomputable def decisorGF2_computaEmTempoPolinomial (n : ℕ) :
    TM2ComputableInPolyTime (codificaEspectro : Espectro2 n → List SimboloE)
      TM2Comp.boolEncoding decideGF2 := by
  let E := entradaDoBackend_dim n
  let C := Classical.choice (TM2Comp.TM2ComputableInPolyTime.comp_scratch E
    (backendBooleano_computaEmTempoPolinomial n))
  exact TGLExt.AOrdemFielNaFita.trocaSaida C (fun S => by
    exact congrArg TM2Comp.boolEncoding (decideBackend_canonico S))

/-- O adaptador uniforme restante, enunciado sem afirmá-lo: uma única TM2 para a entrada dependente. -/
def AdaptadorUniformeDoBackendGF2 : Prop :=
  Nonempty (TM2ComputableInPolyTime codificaEntradaEspectral TM2Comp.boolEncoding
    (fun q : EntradaEspectral => decideGF2 q.2))

#print axioms maquinaDoPacoteBackend
#print axioms decideBackend_canonico
#print axioms decisorGF2_computaEmTempoPolinomial

end TGLExt.Kimi.ABackendBooleanoGF2
