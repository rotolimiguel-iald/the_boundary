import TGLExt.Kimi.AConsultaPontualGF2
import TGLExt.Fronteira418.SelecaoEntreMaquinas

set_option autoImplicit false
set_option maxHeartbeats 1600000

/-!
# Escrita pontual de um candidato na fita

A entrada é `bit-alvo / posição unária / candidato`.  A leitura já provada consulta o bit antigo; duas
seleções Booleanas decidem se a inversão pontual existente deve ser executada.  A saída é `List.set`.
-/

namespace TGLExt.Kimi.AEscritaPontualGF2

open Turing StateTransition
open TGLExt TGLExt.APonteAoTM2 TGLExt.PonteCookLevin
open TGLExt.AOrdemFielNaFita TGLExt.AConferenciaIncremental
open TGLExt.Kimi.ABackendBooleanoGF2 TGLExt.Kimi.AConsultaPontualGF2
open CLRS.Chapter34.Turing.PolyBuilder
open Fronteira418

/-- Entrada com o valor novo antes da posição e do candidato. -/
def entradaEscrita (q : Bool × ℕ × List Bool) : List Simbolo :=
  [bitParaSimbolo q.1] ++ List.replicate q.2.1 Simbolo.tick ++ codificaBits q.2.2

inductive ModoConsultaEscrita where
  | alvo | corpo
  deriving DecidableEq, Fintype

def specConsultaEscrita : MapaComEstadoSpec ModoConsultaEscrita where
  initial := .alvo
  action
    | .alvo, _ => (none, .corpo)
    | .corpo, x => (some x, .corpo)

theorem consultaEscrita_correto (q : Bool × ℕ × List Bool) :
    reescreveComEstado specConsultaEscrita (entradaEscrita q) =
      List.replicate q.2.1 Simbolo.tick ++ codificaBits q.2.2 := by
  rw [entradaEscrita]
  show reescreveComEstadoDe specConsultaEscrita .alvo _ = _
  simp only [List.cons_append, List.nil_append]
  rw [reescreve_um specConsultaEscrita .alvo .corpo _ _ rfl]
  simpa [reescreveComEstadoDe, List.append_assoc] using
    (reescreve_copia specConsultaEscrita .corpo
      (List.replicate q.2.1 Simbolo.tick ++ codificaBits q.2.2) []
      (fun _ _ => rfl))

/-- Retira o alvo e a posição, deixando somente o candidato. -/
inductive ModoCandidatoEscrita where
  | alvo | posicao | bits
  deriving DecidableEq, Fintype

def specCandidatoEscrita : MapaComEstadoSpec ModoCandidatoEscrita where
  initial := .alvo
  action
    | .alvo, _ => (none, .posicao)
    | .posicao, .tick => (none, .posicao)
    | .posicao, .zero => (some .zero, .bits)
    | .posicao, .um => (some .um, .bits)
    | .posicao, _ => (none, .bits)
    | .bits, x => (some x, .bits)

theorem candidatoEscrita_correto (q : Bool × ℕ × List Bool) :
    reescreveComEstado specCandidatoEscrita (entradaEscrita q) = codificaBits q.2.2 := by
  rw [entradaEscrita]
  show reescreveComEstadoDe specCandidatoEscrita .alvo _ = _
  simp only [List.cons_append, List.nil_append]
  rw [reescreve_um specCandidatoEscrita .alvo .posicao _ _ rfl]
  rw [reescreve_pula specCandidatoEscrita .posicao (List.replicate q.2.1 Simbolo.tick) _
    (fun x hx => by rw [(List.mem_replicate.mp hx).2]; rfl)]
  cases q.2.2 with
  | nil => rfl
  | cons b w =>
      cases b
      · change reescreveComEstadoDe specCandidatoEscrita .posicao
          (Simbolo.zero :: codificaBits w) = Simbolo.zero :: codificaBits w
        rw [reescreve_emite specCandidatoEscrita .posicao .bits .zero .zero _ rfl]
        simpa [reescreveComEstadoDe] using
          (reescreve_copia specCandidatoEscrita .bits (codificaBits w) []
            (fun _ _ => rfl))
      · change reescreveComEstadoDe specCandidatoEscrita .posicao
          (Simbolo.um :: codificaBits w) = Simbolo.um :: codificaBits w
        rw [reescreve_emite specCandidatoEscrita .posicao .bits .um .um _ rfl]
        simpa [reescreveComEstadoDe] using
          (reescreve_copia specCandidatoEscrita .bits (codificaBits w) []
            (fun _ _ => rfl))

/-- A posição e o candidato, sem o valor novo, para as duas operações prontas. -/
noncomputable def maquinaConsultaEscrita :
    TM2ComputableInPolyTime entradaEscrita id
      (fun q => List.replicate q.2.1 Simbolo.tick ++ codificaBits q.2.2) :=
  trocaSaida (naEntrada entradaEscrita (mapa specConsultaEscrita)) consultaEscrita_correto

/-- O candidato sozinho, sem os campos de controle. -/
noncomputable def maquinaCandidatoEscrita :
    TM2ComputableInPolyTime entradaEscrita id (fun q => codificaBits q.2.2) :=
  trocaSaida (naEntrada entradaEscrita (mapa specCandidatoEscrita)) candidatoEscrita_correto

/-- O bit antigo na posição indicada. -/
noncomputable def maquinaBitAntigo :
    TM2ComputableInPolyTime entradaEscrita TM2Comp.boolEncoding
      (fun q => q.2.2[q.2.1]?.getD false) := by
  let A : TM2ComputableInPolyTime entradaEscrita
      (fun p : ℕ × List Bool => List.replicate p.1 Simbolo.tick ++ codificaBits p.2)
      (fun q => (q.2.1, q.2.2)) :=
    trocaSaida maquinaConsultaEscrita (fun _ => rfl)
  let C := Classical.choice (TM2Comp.TM2ComputableInPolyTime.comp_scratch
    A consultaBooleana_computaEmTempoPolinomial)
  simpa [Function.comp_def] using C

inductive ModoAlvoEscrita where
  | inicio | ignora
  deriving DecidableEq, Fintype

def specAlvoEscrita : MapaComEstadoSpec ModoAlvoEscrita where
  initial := .inicio
  action
    | .inicio, x => (some x, .ignora)
    | .ignora, _ => (none, .ignora)

theorem alvoEscrita_correto (q : Bool × ℕ × List Bool) :
    (reescreveComEstado specAlvoEscrita (entradaEscrita q)).map simboloParaBit =
      TM2Comp.boolEncoding q.1 := by
  rw [entradaEscrita]
  change (reescreveComEstadoDe specAlvoEscrita .inicio _).map _ = _
  simp only [List.cons_append, List.nil_append]
  rw [reescreve_emite specAlvoEscrita .inicio .ignora _ _ _ rfl]
  rw [← List.append_nil (List.replicate q.2.1 Simbolo.tick ++ codificaBits q.2.2),
    reescreve_pula specAlvoEscrita .ignora _ [] (fun _ _ => rfl)]
  cases q.1 <;> rfl

/-- O bit novo lido do primeiro símbolo. -/
noncomputable def maquinaBitNovo :
    TM2ComputableInPolyTime entradaEscrita TM2Comp.boolEncoding Prod.fst := by
  let C := Classical.choice (TM2Comp.TM2ComputableInPolyTime.comp_scratch
    (naEntrada entradaEscrita (mapa specAlvoEscrita))
    (listMap_computableInPolyTime simboloParaBit))
  exact trocaSaida C alvoEscrita_correto

/-- A inversão pronta, aplicada somente à posição e ao candidato. -/
noncomputable def maquinaInversaoEscrita :
    TM2ComputableInPolyTime entradaEscrita id
      (fun q => codificaBits (inverteEm [q.2.1] 0 q.2.2)) := by
  let A : TM2ComputableInPolyTime entradaEscrita
      (fun p : ℕ × List Bool => List.replicate p.1 Simbolo.tick ++ codificaBits p.2)
      (fun q => (q.2.1, q.2.2)) :=
    trocaSaida maquinaConsultaEscrita (fun _ => rfl)
  let C := Classical.choice (TM2Comp.TM2ComputableInPolyTime.comp_scratch
    A inversaoPontual_computaEmTempoPolinomial)
  simpa [Function.comp_def] using C

/-- Seleção aninhada: inverte exatamente quando os dois bits diferem. -/
noncomputable def maquinaEscolheInversao :
    TM2ComputableInPolyTime entradaEscrita id
      (fun q => if q.2.2[q.2.1]?.getD false != q.1 then
        codificaBits (inverteEm [q.2.1] 0 q.2.2) else codificaBits q.2.2) := by
  let D := Fronteira418.selecaoEntreMaquinas maquinaBitNovo maquinaCandidatoEscrita
    maquinaInversaoEscrita encodeSimbolo decodeSimbolo decode_encodeSimbolo
  let E := Fronteira418.selecaoEntreMaquinas maquinaBitNovo maquinaInversaoEscrita
    maquinaCandidatoEscrita encodeSimbolo decodeSimbolo decode_encodeSimbolo
  let A := Fronteira418.selecaoEntreMaquinas maquinaBitAntigo D E
    encodeSimbolo decodeSimbolo decode_encodeSimbolo
  exact trocaSaida A (fun q => by
    cases q.1 <;> cases q.2.2[q.2.1]?.getD false <;> simp)

/-- A inversão condicional implementa `List.set`, inclusive fora do alcance. -/
theorem inverteEm_eq_set (i j : ℕ) (w : List Bool) (b : Bool)
    (h : w[i]?.getD false != b) :
    inverteEm [j + i] j w = w.set i b := by
  induction i generalizing j w with
  | zero =>
      cases w with
      | nil => rfl
      | cons a w =>
          rw [inverteEm, List.set]
          simp only [Nat.add_zero, List.mem_cons_self, if_true]
          rw [inverteEm_indice_ja_passado j (j + 1) (by omega) w]
          cases a <;> cases b <;> simp_all
  | succ i ih =>
      cases w with
      | nil => rfl
      | cons a w =>
          rw [inverteEm, List.set]
          have hnot : j ∉ [j + (i + 1)] := by simp
          simp only [hnot, if_false, List.cons.injEq]
          refine ⟨trivial, ?_⟩
          simpa only [Nat.add_assoc, Nat.add_comm, Nat.add_left_comm] using
            ih (j + 1) w (by simpa using h)

/-- A máquina de escrita pontual, com saída no alfabeto da fita. -/
noncomputable def escritaPontual_computaEmTempoPolinomial :
    TM2ComputableInPolyTime entradaEscrita id
      (fun q => codificaBits (q.2.2.set q.2.1 q.1)) := by
  let C := maquinaEscolheInversao
  exact trocaSaida C (fun q => by
    simp only [id_eq]
    by_cases h : q.2.2[q.2.1]?.getD false != q.1
    · rw [if_pos h]
      simpa using congrArg codificaBits (inverteEm_eq_set q.2.1 0 q.2.2 q.1 h)
    · rw [if_neg h]
      have hold : q.2.2[q.2.1]?.getD false = q.1 := by
        generalize q.2.2[q.2.1]?.getD false = old at h ⊢
        generalize q.1 = new at h ⊢
        cases old <;> cases new <;> simp_all
      apply congrArg codificaBits
      apply List.ext_getElem
      · simp
      · intro i hi₁ hi₂
        rw [List.getElem_set]
        by_cases hi : q.2.1 = i
        · subst i
          simpa [List.getElem?_eq_getElem hi₁] using hold
        · simp [hi])

#print axioms inverteEm_eq_set
#print axioms maquinaEscolheInversao
#print axioms escritaPontual_computaEmTempoPolinomial

end TGLExt.Kimi.AEscritaPontualGF2
