import TGLExt.Kimi.AAdaptadorUniformeGF2

set_option autoImplicit false
set_option maxHeartbeats 1600000

/-!
# A executora serial do backend GF(2)

O estado não contém `Fin n`: o candidato é uma lista de bits, a posição é um natural serializado em
unário e o resto do pacote permanece na fita.  Assim a dimensão não aparece no controle da máquina.
-/

namespace TGLExt.Kimi.AExecutoraSerialGF2

open scoped BigOperators
open Turing StateTransition
open TGLExt TGLExt.TraducaoTuring TGLExt.APonteAoTM2
open TGLExt.AMaquinaDoEscalonado TGLExt.ACorrecaoDaEscalonadora
open TGLExt.OSolverGF2 TGLExt.OSolverGF2_Parte4
open TGLExt.AMorteEARessurreicao
open TGLExt.Kimi.AEspectroDaFormulaAfim
open TGLExt.Kimi.AMaquinaDoDecisorGF2
open TGLExt.Kimi.ABackendBooleanoGF2
open TGLExt.Kimi.AAdaptadorUniformeGF2
open CLRS.Chapter34.Turing.PolyBuilder

/-- Fase no alfabeto da fita; as sete fases usam os sete símbolos disponíveis. -/
def faseParaE : FaseGF2 → SimboloE
  | .valorPivo => .v0
  | .mascaraPivo => .b0
  | .posicaoPivo => .tick
  | .mascaraOriginal => .b1
  | .separadorOriginal => .sep
  | .final => .fim
  | .erro => .v1

def faseDeE : SimboloE → FaseGF2
  | .v0 => .valorPivo
  | .b0 => .mascaraPivo
  | .tick => .posicaoPivo
  | .b1 => .mascaraOriginal
  | .sep => .separadorOriginal
  | .fim => .final
  | .v1 => .erro

theorem faseDeE_faseParaE (f : FaseGF2) : faseDeE (faseParaE f) = f := by
  cases f <;> rfl

/-- Estado cru completo; todos os dados variáveis têm uma representação como palavra. -/
structure EstadoSerialGF2 where
  fase : FaseGF2
  candidato : List Bool
  valor : Bool
  pos : ℕ
  paridade : ZMod 2
  ok : Bool
  restantes : List SimboloE

def bitDeZ (z : ZMod 2) : Bool := decide (z = 1)

/-- Os campos fixos vêm primeiro; candidato, posição e resto são campos delimitados na fita. -/
def codificaSerial (s : EstadoSerialGF2) : List SimboloE :=
  [faseParaE s.fase, simboloDeBit s.valor, simboloDeBit (bitDeZ s.paridade),
    simboloDeBit s.ok, SimboloE.sep] ++
    (s.candidato.map simboloDeBit) ++ [SimboloE.sep] ++
    List.replicate s.pos SimboloE.tick ++ [SimboloE.sep] ++ s.restantes

def estadoSerialInicial (w : List SimboloE) : EstadoSerialGF2 where
  fase := .valorPivo
  candidato := []
  valor := false
  pos := 0
  paridade := 0
  ok := true
  restantes := w

/-- Durante a primeira máscara, a palavra é estendida por falsos até a dimensão necessária. -/
def garanteCandidato (w : List Bool) (k : ℕ) : List Bool :=
  if k < w.length then w else w ++ [false]

def fechaPivoSerial (s : EstadoSerialGF2) : EstadoSerialGF2 :=
  { s with
    fase := .valorPivo
    candidato := s.candidato.set s.pos s.valor
    pos := 0 }

/-- Passo de fase sobre um símbolo já retirado do campo de entrada. -/
def passoSerialSimbolo (s : EstadoSerialGF2) (x : SimboloE) : EstadoSerialGF2 :=
  match s.fase, x with
  | .valorPivo, .v0 => { s with fase := .mascaraPivo, valor := false, pos := 0 }
  | .valorPivo, .v1 => { s with fase := .mascaraPivo, valor := true, pos := 0 }
  | .valorPivo, .fim => { s with fase := .mascaraOriginal, pos := 0, paridade := 0 }
  | .mascaraPivo, .b0 | .mascaraPivo, .b1 =>
      { s with candidato := garanteCandidato s.candidato s.pos, pos := s.pos + 1 }
  | .mascaraPivo, .tick => { s with fase := .posicaoPivo, pos := 1 }
  | .mascaraPivo, .sep =>
      { s with fase := .valorPivo, candidato := s.candidato.set 0 s.valor, pos := 0 }
  | .posicaoPivo, .tick => { s with pos := s.pos + 1 }
  | .posicaoPivo, .sep => fechaPivoSerial s
  | .mascaraOriginal, .b0 => { s with pos := s.pos + 1 }
  | .mascaraOriginal, .b1 =>
      { s with
        pos := s.pos + 1
        paridade := s.paridade + (if s.candidato[s.pos]?.getD false then 1 else 0) }
  | .mascaraOriginal, .v0 =>
      { s with fase := .separadorOriginal, ok := s.ok && decide (s.paridade = 0) }
  | .mascaraOriginal, .v1 =>
      { s with fase := .separadorOriginal, ok := s.ok && decide (s.paridade = 1) }
  | .mascaraOriginal, .fim => { s with fase := .final }
  | .separadorOriginal, .sep => { s with fase := .mascaraOriginal, pos := 0, paridade := 0 }
  | .final, _ => s
  | .erro, _ => s
  | _, _ => { s with fase := .erro }

/-- Um passo consome a cabeça do resto; com o resto vazio, é a identidade. -/
def passoSerial (s : EstadoSerialGF2) : EstadoSerialGF2 :=
  match s.restantes with
  | [] => s
  | x :: rest => passoSerialSimbolo { s with restantes := rest } x

@[simp] theorem restantes_passoSerialSimbolo (s : EstadoSerialGF2) (x : SimboloE) :
    (passoSerialSimbolo s x).restantes = s.restantes := by
  cases hf : s.fase <;> cases x <;> simp [passoSerialSimbolo, fechaPivoSerial, hf]

@[simp] theorem restantes_passoSerial (s : EstadoSerialGF2) :
    (passoSerial s).restantes = s.restantes.tail := by
  cases hr : s.restantes <;> simp [passoSerial, hr]

theorem restantes_iteradoSerial (s : EstadoSerialGF2) (t : ℕ) :
    (passoSerial^[t] s).restantes = s.restantes.drop t := by
  induction t generalizing s with
  | zero => rfl
  | succ t ih =>
      rw [Function.iterate_succ_apply, ih, restantes_passoSerial]
      generalize s.restantes = w
      cases w <;> simp [List.drop]

theorem iteradoSerial_esgotado (s : EstadoSerialGF2) (t : ℕ) (ht : s.restantes.length ≤ t) :
    (passoSerial^[t] s).restantes = [] := by
  rw [restantes_iteradoSerial]
  exact List.drop_eq_nil_iff.mpr ht

@[simp] theorem garanteCandidato_length_le (w : List Bool) (k : ℕ) :
    (garanteCandidato w k).length ≤ w.length + 1 := by
  unfold garanteCandidato
  split <;> simp

theorem pos_passoSerialSimbolo_le (s : EstadoSerialGF2) (x : SimboloE) :
    (passoSerialSimbolo s x).pos ≤ s.pos + 1 := by
  cases hf : s.fase <;> cases x <;> simp [passoSerialSimbolo, fechaPivoSerial, hf]

theorem candidato_passoSerialSimbolo_le (s : EstadoSerialGF2) (x : SimboloE) :
    (passoSerialSimbolo s x).candidato.length ≤ s.candidato.length + 1 := by
  cases hf : s.fase <;> cases x <;>
    simp [passoSerialSimbolo, fechaPivoSerial, hf]

/-- O comprimento cresce no máximo uma célula por símbolo consumido. -/
theorem codificaSerial_passo_le (s : EstadoSerialGF2) :
    (codificaSerial (passoSerial s)).length ≤ (codificaSerial s).length + 1 := by
  cases hr : s.restantes with
  | nil => simp [passoSerial, hr]
  | cons x rest =>
      let s' : EstadoSerialGF2 := { s with restantes := rest }
      have hp := pos_passoSerialSimbolo_le s' x
      have hc := candidato_passoSerialSimbolo_le s' x
      have hrest : (passoSerialSimbolo s' x).restantes.length = rest.length :=
        congrArg List.length (restantes_passoSerialSimbolo s' x)
      have hstep : passoSerial s = passoSerialSimbolo s' x := by simp [passoSerial, hr, s']
      rw [hstep]
      simp only [codificaSerial, List.length_append, List.length_cons, List.length_nil,
        List.length_map, List.length_replicate]
      simp only [hr, List.length_cons]
      dsimp only [s'] at hp hc hrest ⊢
      omega

theorem iteradoSerial_vazio (s : EstadoSerialGF2) (hr : s.restantes = []) (t : ℕ) :
    passoSerial^[t] s = s := by
  induction t with
  | zero => rfl
  | succ t ih =>
      rw [Function.iterate_succ_apply]
      have hp : passoSerial s = s := by simp [passoSerial, hr]
      rw [hp]
      exact ih

/-- Execução de todo o resto como uma dobra pura, independente do combustível excedente. -/
theorem iteradoSerial_eq_fold (s : EstadoSerialGF2) (w : List SimboloE)
    (t : ℕ) (hr : s.restantes = w) (ht : w.length ≤ t) :
    passoSerial^[t] s = w.foldl passoSerialSimbolo { s with restantes := [] } := by
  induction w generalizing s t with
  | nil =>
      have hrnil : s.restantes = [] := hr
      rw [iteradoSerial_vazio s hrnil]
      simp only [List.foldl_nil]
      rw [← hr]
  | cons x w ih =>
      cases t with
      | zero => simp at ht
      | succ t =>
          rw [Function.iterate_succ_apply]
          have hstep : passoSerial s = passoSerialSimbolo { s with restantes := w } x := by
            simp [passoSerial, hr]
          rw [hstep]
          have ht' : w.length ≤ t := by simp only [List.length_cons] at ht; omega
          have hrec := ih (passoSerialSimbolo { s with restantes := w } x) t (by simp) ht'
          rw [hrec, List.foldl_cons]
          apply congrArg (fun z => w.foldl passoSerialSimbolo z)
          cases hf : s.fase <;> cases x <;>
            simp [passoSerialSimbolo, fechaPivoSerial]

theorem restantes_le_codificaSerial (s : EstadoSerialGF2) :
    s.restantes.length ≤ (codificaSerial s).length := by
  simp [codificaSerial]
  omega

/-- O combustível do laço genérico é suficiente para consumir todo o pacote. -/
theorem iteradoSerial_no_relogio (w : List SimboloE) :
    passoSerial^[(codificaSerial (estadoSerialInicial w)).length + 1]
        (estadoSerialInicial w) =
      w.foldl passoSerialSimbolo { estadoSerialInicial w with restantes := [] } := by
  apply iteradoSerial_eq_fold _ w _ rfl
  exact (restantes_le_codificaSerial (estadoSerialInicial w)).trans (by omega)

/-- Ponto total representado por uma lista, com zero fora do segmento escrito. -/
def pontoDaLista (w : List Bool) (k : ℕ) : Bool := w[k]?.getD false

theorem fold_mascaraSerial (bits : List Bool) (s : EstadoSerialGF2)
    (hf : s.fase = .mascaraPivo) (hp : s.pos ≤ s.candidato.length) :
    (bits.map simboloDeBit).foldl passoSerialSimbolo s =
      { s with
        candidato := s.candidato ++
          List.replicate (s.pos + bits.length - s.candidato.length) false
        pos := s.pos + bits.length } := by
  induction bits generalizing s with
  | nil => simp [Nat.sub_eq_zero_of_le hp]
  | cons b bits ih =>
      have hstep : passoSerialSimbolo s (simboloDeBit b) =
          { s with candidato := garanteCandidato s.candidato s.pos, pos := s.pos + 1 } := by
        cases b <;> simp [simboloDeBit, passoSerialSimbolo, hf]
      rw [List.map_cons, List.foldl_cons, hstep]
      by_cases hlt : s.pos < s.candidato.length
      · have hg : garanteCandidato s.candidato s.pos = s.candidato := by
          simp [garanteCandidato, hlt]
        have hp' : s.pos + 1 ≤ (garanteCandidato s.candidato s.pos).length := by
          simp [garanteCandidato, hlt]
        have hrec := ih
          ({ s with candidato := garanteCandidato s.candidato s.pos, pos := s.pos + 1 })
          (by simp [hf]) hp'
        rw [hrec]
        simp only [hg] at hp' ⊢
        congr 1
        · congr 2
          simp only [List.length_cons]
          omega
        · simp only [List.length_cons]
          omega
      · have hpeq : s.pos = s.candidato.length := Nat.le_antisymm hp (Nat.le_of_not_gt hlt)
        have hg : garanteCandidato s.candidato s.pos = s.candidato ++ [false] := by
          simp [garanteCandidato, hlt]
        have hp' : s.pos + 1 ≤ (garanteCandidato s.candidato s.pos).length := by
          simpa [garanteCandidato, hlt] using hp
        have hrec := ih
          ({ s with candidato := garanteCandidato s.candidato s.pos, pos := s.pos + 1 })
          (by simp [hf]) hp'
        rw [hrec]
        simp only [hg, List.length_append, List.length_cons, List.length_nil]
        rw [hpeq]
        rw [show s.candidato.length + 1 + bits.length -
          (s.candidato.length + 1) = bits.length by omega]
        rw [show s.candidato.length + (bits.length + 1) - s.candidato.length =
          bits.length + 1 by omega]
        simp [List.replicate_succ', List.append_assoc]
        constructor
        · rw [← List.replicate_succ, ← List.replicate_succ']
        · omega

theorem fold_posicaoSerial_ticks (k : ℕ) (s : EstadoSerialGF2)
    (hf : s.fase = .posicaoPivo) :
    (List.replicate k SimboloE.tick).foldl passoSerialSimbolo s =
      { s with pos := s.pos + k } := by
  induction k generalizing s with
  | zero => rfl
  | succ k ih =>
      rw [List.replicate_succ, List.foldl_cons]
      have hstep : passoSerialSimbolo s SimboloE.tick = { s with pos := s.pos + 1 } := by
        simp [passoSerialSimbolo, hf]
      rw [hstep, ih { s with pos := s.pos + 1 } (by simp [hf])]
      congr 1
      dsimp only
      omega

theorem fold_ticksSepSerial (k : ℕ) (s : EstadoSerialGF2)
    (hf : s.fase = .mascaraPivo) :
    ((List.replicate k SimboloE.tick) ++ [SimboloE.sep]).foldl passoSerialSimbolo s =
      { s with
        fase := .valorPivo
        candidato := s.candidato.set k s.valor
        pos := 0 } := by
  cases k with
  | zero => simp [passoSerialSimbolo, hf]
  | succ k =>
      rw [List.replicate_succ, List.cons_append, List.foldl_cons]
      have hstep : passoSerialSimbolo s SimboloE.tick =
          { s with fase := .posicaoPivo, pos := 1 } := by simp [passoSerialSimbolo, hf]
      rw [hstep, List.foldl_append,
        fold_posicaoSerial_ticks k { s with fase := .posicaoPivo, pos := 1 } rfl]
      simp [passoSerialSimbolo, fechaPivoSerial]
      rw [Nat.add_comm 1 k]

theorem fold_encodePivoSerial {n : ℕ} (t : (Fin n → Bool) × ZMod 2 × Fin n)
    (s : EstadoSerialGF2) (hf : s.fase = .valorPivo) :
    (encodePivo t).foldl passoSerialSimbolo s =
      { s with
        fase := .valorPivo
        candidato := (s.candidato ++
          List.replicate (n - s.candidato.length) false).set t.2.2.val (decide (t.2.1 = 1))
        valor := decide (t.2.1 = 1)
        pos := 0 } := by
  have hvalor : passoSerialSimbolo s (simboloDeValor (t.2.1 = 1)) =
      { s with fase := .mascaraPivo, valor := decide (t.2.1 = 1), pos := 0 } := by
    by_cases h : t.2.1 = 1 <;> simp [simboloDeValor, h, passoSerialSimbolo, hf]
  simp only [encodePivo, pivNaPilha, List.cons_append]
  rw [List.foldl_cons, hvalor, List.append_assoc, List.foldl_append]
  rw [codificaMascara_eq_map_ofFn]
  have hmask := fold_mascaraSerial (List.ofFn t.1)
    ({ s with fase := .mascaraPivo, valor := decide (t.2.1 = 1), pos := 0 }) rfl (by simp)
  rw [hmask]
  simp only [List.length_ofFn, Nat.zero_add]
  change ((List.replicate t.2.2.val SimboloE.tick) ++ [SimboloE.sep]).foldl passoSerialSimbolo
    ({ s with
      fase := .mascaraPivo
      candidato := s.candidato ++ List.replicate (n - s.candidato.length) false
      valor := decide (t.2.1 = 1)
      pos := n }) = _
  rw [fold_ticksSepSerial _ _ rfl]

theorem pontoDaLista_padding (w : List Bool) (r k : ℕ) :
    pontoDaLista (w ++ List.replicate r false) k = pontoDaLista w k := by
  unfold pontoDaLista
  by_cases hk : k < w.length
  · rw [List.getElem?_append_left hk]
  · rw [List.getElem?_append_right (Nat.le_of_not_gt hk)]
    simp [List.getElem?_replicate]
    rw [List.getElem?_eq_none (by omega : w.length ≤ k)]
    split <;> rfl

theorem pontoDaLista_set (w : List Bool) (k : ℕ) (b : Bool) (j : ℕ)
    (hk : k < w.length) :
    pontoDaLista (w.set k b) j = if k = j then b else pontoDaLista w j := by
  unfold pontoDaLista
  rw [List.getElem?_set]
  by_cases hkj : k = j
  · subst j
    simp [hk]
  · simp [hkj]

/-- Um pivô anotado é uma atualização do ponto total representado pela lista. -/
theorem pontoDaLista_encodePivo {n : ℕ} (t : (Fin n → Bool) × ZMod 2 × Fin n)
    (s : EstadoSerialGF2) (hf : s.fase = .valorPivo) (j : Fin n) :
    pontoDaLista ((encodePivo t).foldl passoSerialSimbolo s).candidato j.val =
      Function.update (pontoDaLista s.candidato) t.2.2 (decide (t.2.1 = 1)) j := by
  rw [fold_encodePivoSerial t s hf]
  have hlen : t.2.2.val <
      (s.candidato ++ List.replicate (n - s.candidato.length) false).length := by
    simp only [List.length_append, List.length_replicate]
    have ht := t.2.2.isLt
    omega
  rw [pontoDaLista_set _ _ _ _ hlen, pontoDaLista_padding]
  by_cases hj : t.2.2 = j
  · subst j
    simp
  · have hjv : t.2.2.val ≠ j.val := fun h => hj (Fin.ext h)
    simp only [hjv, if_false]
    rw [Function.update_of_ne (Ne.symm hjv)]

theorem fase_pivosSerial {n : ℕ}
    (R : List ((Fin n → Bool) × ZMod 2 × Fin n)) (s : EstadoSerialGF2)
    (hf : s.fase = .valorPivo) :
    ((R.flatMap encodePivo).foldl passoSerialSimbolo s).fase = .valorPivo := by
  induction R generalizing s with
  | nil => exact hf
  | cons t R ih =>
      rw [List.flatMap_cons, List.foldl_append, fold_encodePivoSerial t s hf]
      exact ih _ rfl

/-- A lista inteira realiza a dobra de `escreveCandidato` sobre qualquer ponto representado. -/
theorem pontoDaLista_pivos {n : ℕ}
    (R : List ((Fin n → Bool) × ZMod 2 × Fin n)) (s : EstadoSerialGF2)
    (hf : s.fase = .valorPivo) (x : Fin n → Bool)
    (hx : ∀ j, pontoDaLista s.candidato j.val = x j) (j : Fin n) :
    pontoDaLista ((R.flatMap encodePivo).foldl passoSerialSimbolo s).candidato j.val =
      (R.foldl (fun y t => escreveCandidato y t.2.2.val (decide (t.2.1 = 1))) x) j := by
  induction R generalizing s x j with
  | nil => exact hx j
  | cons t R ih =>
      rw [List.flatMap_cons, List.foldl_append]
      have hx' : ∀ k : Fin n,
          pontoDaLista ((encodePivo t).foldl passoSerialSimbolo s).candidato k.val =
            (Function.update x t.2.2 (decide (t.2.1 = 1))) k := by
        intro k
        rw [pontoDaLista_encodePivo t s hf]
        by_cases htk : t.2.2 = k
        · subst k
          simp
        · have htkv : t.2.2.val ≠ k.val := fun h => htk (Fin.ext h)
          rw [Function.update_of_ne (Ne.symm htkv), Function.update_of_ne (Ne.symm htk)]
          exact hx k
      have hrec := ih ((encodePivo t).foldl passoSerialSimbolo s)
        (by rw [fold_encodePivoSerial t s hf])
        (escreveCandidato x t.2.2.val (decide (t.2.1 = 1))) (by
          intro k
          rw [hx']
          simp [escreveCandidato]) j
      exact hrec

theorem ok_pivosSerial {n : ℕ}
    (R : List ((Fin n → Bool) × ZMod 2 × Fin n)) (s : EstadoSerialGF2)
    (hf : s.fase = .valorPivo) :
    ((R.flatMap encodePivo).foldl passoSerialSimbolo s).ok = s.ok := by
  induction R generalizing s with
  | nil => rfl
  | cons t R ih =>
      rw [List.flatMap_cons, List.foldl_append, fold_encodePivoSerial t s hf]
      exact ih _ rfl

/-- O primeiro terminador fixa a fase original sem alterar o ponto acumulado. -/
theorem campos_apos_pacoteSerial {n : ℕ}
    (R : List ((Fin n → Bool) × ZMod 2 × Fin n)) :
    let s := ((R.flatMap encodePivo) ++ [SimboloE.fim]).foldl passoSerialSimbolo
      (estadoSerialInicial [])
    s.fase = .mascaraOriginal ∧ s.pos = 0 ∧ s.paridade = 0 ∧ s.ok = true ∧
      (∀ j : Fin n, pontoDaLista s.candidato j.val = candidatoDeAnotados R j) := by
  intro s
  have hf := fase_pivosSerial R (estadoSerialInicial []) rfl
  have hstep : passoSerialSimbolo ((R.flatMap encodePivo).foldl passoSerialSimbolo
      (estadoSerialInicial [])) SimboloE.fim =
      { (R.flatMap encodePivo).foldl passoSerialSimbolo (estadoSerialInicial []) with
        fase := .mascaraOriginal, pos := 0, paridade := 0 } := by
    simp [passoSerialSimbolo, hf]
  have hs : s = { (R.flatMap encodePivo).foldl passoSerialSimbolo (estadoSerialInicial []) with
      fase := .mascaraOriginal, pos := 0, paridade := 0 } := by
    simp only [s, List.foldl_append, List.foldl_cons, List.foldl_nil, hstep]
  rw [hs]
  refine ⟨rfl, rfl, rfl, ok_pivosSerial R (estadoSerialInicial []) rfl, ?_⟩
  intro j
  exact pontoDaLista_pivos R (estadoSerialInicial []) rfl (fun _ => false)
    (fun k => rfl) j

theorem fold_mascaraOriginalSerial (bits : List Bool) (s : EstadoSerialGF2)
    (hf : s.fase = .mascaraOriginal) :
    (bits.map simboloDeBit).foldl passoSerialSimbolo s =
      { s with
        pos := s.pos + bits.length
        paridade := s.paridade + somatorioGF2 (pontoDaLista s.candidato) s.pos bits } := by
  induction bits generalizing s with
  | nil => simp [somatorioGF2]
  | cons b bits ih =>
      have hstep : passoSerialSimbolo s (simboloDeBit b) =
          { s with
            pos := s.pos + 1
            paridade := s.paridade +
              (if b && pontoDaLista s.candidato s.pos then 1 else 0) } := by
        cases b <;> simp [simboloDeBit, passoSerialSimbolo, hf, pontoDaLista]
      rw [List.map_cons, List.foldl_cons, hstep]
      rw [ih ({ s with
        pos := s.pos + 1
        paridade := s.paridade + (if b && pontoDaLista s.candidato s.pos then 1 else 0) })
        (by simp [hf])]
      simp only [somatorioGF2]
      congr 1
      · simp only [List.length_cons]
        omega
      · rw [add_assoc]

theorem fold_codificaEquacaoSerial {n : ℕ} (e : (Fin n → Bool) × ZMod 2)
    (s : EstadoSerialGF2) (hf : s.fase = .mascaraOriginal)
    (hp : s.pos = 0) (hz : s.paridade = 0) :
    (codificaEquacao e).foldl passoSerialSimbolo s =
      { s with
        fase := .mascaraOriginal
        pos := 0
        paridade := 0
        ok := s.ok && decide
          (paridade2 (fun i => pontoDaLista s.candidato i.val) e.1 = e.2) } := by
  rw [codificaEquacao, List.foldl_append]
  rw [codificaMascara_eq_map_ofFn, fold_mascaraOriginalSerial _ s hf]
  have hpar : somatorioGF2 (pontoDaLista s.candidato) 0 (List.ofFn e.1) =
      paridade2 (fun i => pontoDaLista s.candidato i.val) e.1 := by
    rw [somatorioGF2_ofFn]
    unfold paridade2
    simp
  rw [hp, hz]
  simp only [Nat.zero_add]
  change ([simboloDeValor (e.2 = 1), SimboloE.sep]).foldl passoSerialSimbolo
    ({ s with
      pos := (List.ofFn e.1).length
      paridade := (0 + somatorioGF2 (pontoDaLista s.candidato) 0 (List.ofFn e.1)) }) = _
  by_cases hv : e.2 = 1
  · simp [simboloDeValor, hv, passoSerialSimbolo, hf, hpar]
  · have hv0 : e.2 = 0 := (zmod2_exaustivo e.2).resolve_right hv
    simp [simboloDeValor, hv0, passoSerialSimbolo, hf, hpar]

theorem fold_espectroOriginalSerial {n : ℕ} (S : Espectro2 n) (s : EstadoSerialGF2)
    (hf : s.fase = .mascaraOriginal) (hp : s.pos = 0) (hz : s.paridade = 0) :
    let t := (S.flatMap codificaEquacao ++ [SimboloE.fim]).foldl passoSerialSimbolo s
    t.fase = .final ∧ t.candidato = s.candidato ∧
      t.ok = (s.ok && serveEspectro2 (fun i => pontoDaLista s.candidato i.val) S) := by
  induction S generalizing s with
  | nil => simp [passoSerialSimbolo, hf, serveEspectro2]
  | cons e S ih =>
      rw [List.flatMap_cons, List.append_assoc, List.foldl_append]
      rw [fold_codificaEquacaoSerial e s hf hp hz]
      obtain ⟨hfinal, hcand, hok⟩ := ih
        ({ s with
          fase := .mascaraOriginal
          pos := 0
          paridade := 0
          ok := s.ok && decide
            (paridade2 (fun i => pontoDaLista s.candidato i.val) e.1 = e.2) }) rfl rfl rfl
      refine ⟨hfinal, hcand, ?_⟩
      rw [hok]
      have heq : decide (paridade2 (fun i => pontoDaLista s.candidato i.val) e.1 = e.2) =
          (paridade2 (fun i => pontoDaLista s.candidato i.val) e.1 == e.2) := by
        apply Bool.eq_iff_iff.mpr
        simp
      rw [heq]
      simp [serveEspectro2, Bool.and_assoc]

/-- Veredito lido dos campos fixos do estado serial. -/
def vereditoSerial (s : EstadoSerialGF2) : Bool := decide (s.fase = .final) && s.ok

/-- A execução serial completa do pacote canônico calcula `decideGF2`. -/
theorem vereditoSerial_no_relogio (q : EntradaEspectral) :
    vereditoSerial (passoSerial^[(codificaSerial
      (estadoSerialInicial (pacoteBackend q))).length + 1]
      (estadoSerialInicial (pacoteBackend q))) = decideGF2 q.2 := by
  obtain ⟨n, S⟩ := q
  rw [iteradoSerial_no_relogio]
  change vereditoSerial (((palavraDosPivots S ++ [SimboloE.fim]) ++
    codificaEspectro S).foldl passoSerialSimbolo (estadoSerialInicial [])) = _
  rw [codificaEspectro, List.foldl_append]
  have hpack := campos_apos_pacoteSerial (processaAnotado S [])
  obtain ⟨hf, hp, hz, hok, hcand⟩ := hpack
  have hspec := fold_espectroOriginalSerial S
    (((processaAnotado S []).flatMap encodePivo ++ [SimboloE.fim]).foldl passoSerialSimbolo
      (estadoSerialInicial [])) hf hp hz
  obtain ⟨hfinal, hcandFinal, hokFinal⟩ := hspec
  have htok : (((processaAnotado S []).flatMap encodePivo ++ [SimboloE.fim]).foldl
      passoSerialSimbolo (estadoSerialInicial []) |> (S.flatMap codificaEquacao ++
        [SimboloE.fim]).foldl passoSerialSimbolo).ok =
      serveEspectro2 (ressurreicaoConstrutiva S) S := by
    rw [hokFinal, hok]
    simp only [Bool.true_and]
    apply congrArg (fun x => serveEspectro2 x S)
    funext j
    exact (hcand j).trans (congrFun (candidato_da_escalonadora S) j)
  simp only [palavraDosPivots]
  unfold vereditoSerial
  rw [hfinal]
  simp only [decide_true, Bool.true_and]
  simpa [decideGF2] using htok

#print axioms codificaSerial_passo_le
#print axioms iteradoSerial_no_relogio
#print axioms vereditoSerial_no_relogio

end TGLExt.Kimi.AExecutoraSerialGF2
