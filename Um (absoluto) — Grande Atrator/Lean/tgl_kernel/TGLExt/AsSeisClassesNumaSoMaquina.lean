import TGLExt.Kimi.AFechoSerialClasseAfimGF2
import TGLExt.OSinalEAsClassesDeSchaefer
import TGLExt.AConferenciaIncremental

set_option autoImplicit false

/-!
# As seis classes de Schaefer, o pombo e o Horn renomeável numa só máquina

`D f := SeisClassesDeSchaefer f ∨ OPombo f ∨ HornRenomeavel f`.

* A classe afim é decidida na fita: `Kimi.AFechoSerialClasseAfimGF2.eaFimNaFitaSerial`.
* As setas são reconhecidas na fita por uma varredura de estado finito que conta os marcadores de
  lado de cada cláusula até três (`o_reconhecedor_das_setas_tem_maquina`).
* Soma pelo corte: `EAfim`, depois as setas, o pombo, o Horn renomeável, as 1-válidas e as
  0-válidas (Horn e Horn dual cabem no Horn renomeável).

Resultados:

* `as_seis_classes_o_pombo_e_o_horn_renomeavel_numa_so_maquina : DecideNaFitaEm D`.
* `a_maquina_e_a_parede_na_mesma_classe :
    DecideNaFitaEm D ∧ (AFronteiraForaDe D ↔ AFronteira)`.
* `a_classe_afim_acrescenta`: `exemploAfim` é afim e fica fora de
  `(AsSetas ∨ OPombo ∨ HornRenomeavel) ∨ UmValida ∨ ZeroValida`.
-/

noncomputable section

namespace TGLExt.AsSeisClassesNumaSoMaquina

open Turing
open CLRS.Chapter34.Turing.PolyBuilder
open TGLExt.PonteCookLevin TGLExt.APonteAoTM2 TGLExt.AFronteiraNaLinguaClassica
open TGLExt.OAtalhoDoPomboNaoMoveAFronteira TGLExt.OAtalhoNaFita
open TGLExt.ABaseDeHorn TGLExt.AOperacaoEOSinal TGLExt.OCriterioDoSinal TGLExt.OSinalNaFita
open TGLExt.AConferenciaIncremental TGLExt.OSinalEAsClassesDeSchaefer

/-! ## 1. O reconhecedor das setas -/

/-- O bit das setas: toda cláusula tem até dois lados. -/
def setasBit (f : FormulaCrua) : Bool := f.all (fun C => decide (C.length ≤ 2))

theorem setasBit_eq_true (f : FormulaCrua) : setasBit f = true ↔ AsSetas f := by
  simp [setasBit, AsSetas]

/-- O controle finito: zero, um ou dois lados na cláusula corrente, ou uma cláusula com três. -/
inductive ModoDasSetas where
  | zero | um | dois | mau
  deriving DecidableEq, Fintype

/-- Um lado a mais. -/
def conta : ModoDasSetas → ModoDasSetas
  | .zero => .um
  | .um => .dois
  | .dois => .mau
  | .mau => .mau

/-- O fim da cláusula. -/
def fecha : ModoDasSetas → ModoDasSetas
  | .mau => .mau
  | _ => .zero

/-- A ação: conta os marcadores de lado, fecha a cláusula em `fimC`, escreve o bit em `fimF`. -/
def acaoDasSetas : ModoDasSetas → Simbolo → Option Simbolo × ModoDasSetas
  | m, .litT => (none, conta m)
  | m, .litF => (none, conta m)
  | m, .fimC => (none, fecha m)
  | .mau, .fimF => (some Simbolo.zero, .mau)
  | m, .fimF => (some Simbolo.um, m)
  | m, _ => (none, m)

/-- A varredura das setas. -/
def specDasSetas : MapaComEstadoSpec ModoDasSetas := ⟨.zero, acaoDasSetas⟩

theorem conta_mau (n : ℕ) : conta^[n] ModoDasSetas.mau = .mau := by
  induction n with
  | zero => rfl
  | succ n ih => rw [Function.iterate_succ_apply]; exact ih

theorem fecha_conta (n : ℕ) :
    fecha (conta^[n] ModoDasSetas.zero) = if n ≤ 2 then .zero else .mau := by
  match n with
  | 0 => rfl
  | 1 => rfl
  | 2 => rfl
  | k + 3 =>
    rw [Function.iterate_add_apply, if_neg (by omega)]
    show fecha (conta^[k] ModoDasSetas.mau) = _
    rw [conta_mau]
    rfl

theorem le_lado (m : ModoDasSetas) (p : ℕ × Bool) (R : List Simbolo) :
    reescreveComEstadoDe specDasSetas m (codificaLiteral p ++ R) =
      reescreveComEstadoDe specDasSetas (conta m) R := by
  obtain ⟨i, b⟩ := p
  unfold codificaLiteral
  rw [List.cons_append]
  rw [reescreve_um specDasSetas m (conta m) _ _ (by cases b <;> rfl)]
  exact reescreve_pula specDasSetas (conta m) _ R
    (fun x hx => by rw [List.eq_of_mem_replicate hx]; rfl)

theorem le_lados (m : ModoDasSetas) (C : List (ℕ × Bool)) (R : List Simbolo) :
    reescreveComEstadoDe specDasSetas m (C.flatMap codificaLiteral ++ R) =
      reescreveComEstadoDe specDasSetas (conta^[C.length] m) R := by
  induction C generalizing m with
  | nil => rfl
  | cons p C ih =>
    rw [List.flatMap_cons, List.append_assoc, le_lado, ih, List.length_cons,
      Function.iterate_succ_apply]

theorem le_clausula_zero (C : List (ℕ × Bool)) (R : List Simbolo) :
    reescreveComEstadoDe specDasSetas .zero (codificaClausula C ++ R) =
      reescreveComEstadoDe specDasSetas (if C.length ≤ 2 then .zero else .mau) R := by
  unfold codificaClausula
  rw [List.append_assoc, le_lados, List.singleton_append,
    reescreve_um specDasSetas _ (fecha _) Simbolo.fimC R rfl, fecha_conta]

theorem le_clausula_mau (C : List (ℕ × Bool)) (R : List Simbolo) :
    reescreveComEstadoDe specDasSetas .mau (codificaClausula C ++ R) =
      reescreveComEstadoDe specDasSetas .mau R := by
  unfold codificaClausula
  rw [List.append_assoc, le_lados, conta_mau, List.singleton_append,
    reescreve_um specDasSetas _ .mau Simbolo.fimC R rfl]

theorem le_clausulas_mau (f : FormulaCrua) (R : List Simbolo) :
    reescreveComEstadoDe specDasSetas .mau (f.flatMap codificaClausula ++ R) =
      reescreveComEstadoDe specDasSetas .mau R := by
  induction f with
  | nil => rfl
  | cons C f ih => rw [List.flatMap_cons, List.append_assoc, le_clausula_mau, ih]

/-- O modo depois das cláusulas. -/
def modoDasSetas (f : FormulaCrua) : ModoDasSetas := if setasBit f then .zero else .mau

theorem le_clausulas_zero (f : FormulaCrua) (R : List Simbolo) :
    reescreveComEstadoDe specDasSetas .zero (f.flatMap codificaClausula ++ R) =
      reescreveComEstadoDe specDasSetas (modoDasSetas f) R := by
  induction f with
  | nil => rfl
  | cons C f ih =>
    rw [List.flatMap_cons, List.append_assoc, le_clausula_zero]
    by_cases hC : C.length ≤ 2
    · rw [if_pos hC, ih]
      simp [modoDasSetas, setasBit, hC]
    · rw [if_neg hC, le_clausulas_mau]
      simp [modoDasSetas, setasBit, hC]

theorem a_varredura_das_setas (f : FormulaCrua) :
    (reescreveComEstado specDasSetas (codificaSoFormula f)).map simboloParaBit =
      codificaSaida (setasBit f) := by
  show (reescreveComEstadoDe specDasSetas .zero
    (codificaFormula f ++ [Simbolo.sep] ++ codificaBits [])).map simboloParaBit = _
  rw [codificaFormula, List.append_assoc, List.append_assoc, le_clausulas_zero]
  unfold modoDasSetas
  cases setasBit f <;> rfl

/-- O reconhecedor das setas como TM2 de tempo polinomial. -/
noncomputable def oReconhecedorDasSetas :
    TM2ComputableInPolyTime codificaSoFormula codificaSaida setasBit := by
  let C := Classical.choice (TM2Comp.TM2ComputableInPolyTime.comp_scratch
    (naEntrada codificaSoFormula (mapa specDasSetas))
    (listMap_computableInPolyTime simboloParaBit))
  exact TGLExt.AOrdemFielNaFita.trocaSaida C (fun f => a_varredura_das_setas f)

/-- ★ O RECONHECEDOR DAS SETAS TEM MÁQUINA. -/
theorem o_reconhecedor_das_setas_tem_maquina :
    Nonempty (TM2ComputableInPolyTime codificaSoFormula codificaSaida setasBit) :=
  ⟨oReconhecedorDasSetas⟩

/-! ## 2. Uma só máquina -/

/-- [DEF] A classe da parede: as seis classes de Schaefer, o pombo canônico e o Horn
    renomeável. -/
def AClasseDaParede (f : FormulaCrua) : Prop :=
  TGLExt.AsClassesDeSchaefer.SeisClassesDeSchaefer f ∨ OPombo f ∨ HornRenomeavel f

/-- ★★ AS SEIS CLASSES DE SCHAEFER, O POMBO E O HORN RENOMEÁVEL NUMA SÓ MÁQUINA: uma só TM2
    polinomial, recebendo só a fórmula, escreve o bit SAT certo em toda fórmula das setas, de Horn,
    de Horn dual, 1-válida, 0-válida, afim, do pombo canônico ou Horn renomeável. -/
theorem as_seis_classes_o_pombo_e_o_horn_renomeavel_numa_so_maquina :
    DecideNaFitaEm AClasseDaParede := by
  have h1 := TGLExt.AsClassesDeSchaefer.a_soma_pelo_corte oReconhecedorDasSetas setasBit_eq_true
    as_setas_na_fita TGLExt.Kimi.AFechoSerialClasseAfimGF2.eaFimNaFitaSerial
  have h2 := o_pombo_soma_a_toda_classe h1
  obtain ⟨R⟩ := TGLExt.OSinalDadasAsPassadas.o_bit_do_horn_renomeavel_tem_maquina
    TGLExt.APassadaDosDoisADois.a_passada_dos_dois_a_dois
  have h3 := TGLExt.AsClassesDeSchaefer.a_soma_pelo_corte R
    TGLExt.OSinalDadasAsPassadas.bitDoHornRenomeavel_eq_true o_horn_renomeavel_na_maquina_padrao h2
  refine DecideNaFitaEm.mono (fun f hf => ?_) (TGLExt.AsClassesDeSchaefer.as_validas_na_fita h3)
  obtain ⟨hH, hD, _⟩ := os_tres_cabem_no_horn_renomeavel
  unfold AClasseDaParede TGLExt.AsClassesDeSchaefer.SeisClassesDeSchaefer
    TGLExt.AsClassesDeSchaefer.CincoClassesDeSchaefer at hf
  rcases hf with (((hs | hh | hd | hu | hz) | ha) | hp | hr)
  · exact Or.inl (Or.inl (Or.inl (Or.inr hs)))
  · exact Or.inl (Or.inr (hH f hh))
  · exact Or.inl (Or.inr (hD f ((os_dois_horn_duais f).1 hd)))
  · exact Or.inr (Or.inl hu)
  · exact Or.inr (Or.inr hz)
  · exact Or.inl (Or.inl (Or.inl (Or.inl ha)))
  · exact Or.inl (Or.inl (Or.inr hp))
  · exact Or.inl (Or.inr hr)

/-- ★★★ A MÁQUINA E A PAREDE NA MESMA CLASSE: uma só TM2 polinomial decide `AClasseDaParede`, e
    uma TM2 polinomial que escreva o bit SAT certo em toda fórmula fora de `AClasseDaParede` existe
    se e só se `AFronteira`. -/
theorem a_maquina_e_a_parede_na_mesma_classe :
    DecideNaFitaEm AClasseDaParede ∧ (AFronteiraForaDe AClasseDaParede ↔ AFronteira) :=
  ⟨as_seis_classes_o_pombo_e_o_horn_renomeavel_numa_so_maquina,
    fora_das_seis_do_pombo_e_do_horn_renomeavel_e_a_fronteira⟩

/-- Decidir na fita o complemento de `AClasseDaParede` é `AFronteira`. -/
theorem o_resto_da_classe_da_parede_e_a_fronteira :
    DecideNaFitaEm (fun f => ¬ AClasseDaParede f) ↔ AFronteira :=
  (decideNaFitaEm_complemento _).trans fora_das_seis_do_pombo_e_do_horn_renomeavel_e_a_fronteira

/-! ## 3. A classe afim acrescenta -/

/-- [DEF] `(x₀ ∨ x₁ ∨ ¬x₀ ∨ ¬x₁ ∨ ¬x₁) ∧ x₀ ∧ ¬x₁`. -/
def exemploAfim : FormulaCrua :=
  [TGLExt.AsClassesDeSchaefer.tautologiaDeSchaefer, [(0, true)], [(1, false)]]

/-- ★ A CLASSE AFIM ACRESCENTA: `exemploAfim` é afim e não é das setas, do pombo canônico, Horn
    renomeável, 1-válida nem 0-válida. -/
theorem a_classe_afim_acrescenta :
    TGLExt.AsClassesDeSchaefer.EAfim exemploAfim ∧
      ¬ ((AsSetas exemploAfim ∨ OPombo exemploAfim ∨ HornRenomeavel exemploAfim) ∨
        TGLExt.AsClassesDeSchaefer.UmValida exemploAfim ∨
        TGLExt.AsClassesDeSchaefer.ZeroValida exemploAfim) := by
  have hT : TGLExt.AsClassesDeSchaefer.tautologiaDeSchaefer ∈ exemploAfim := by simp [exemploAfim]
  have hU : [(0, true)] ∈ exemploAfim := by simp [exemploAfim]
  have hN : [(1, false)] ∈ exemploAfim := by simp [exemploAfim]
  refine ⟨?_, ?_⟩
  · intro C hC
    simp only [exemploAfim, List.mem_cons, List.not_mem_nil, or_false] at hC
    rcases hC with rfl | rfl | rfl
    · exact Or.inl ⟨0, by simp [TGLExt.AsClassesDeSchaefer.tautologiaDeSchaefer],
        by simp [TGLExt.AsClassesDeSchaefer.tautologiaDeSchaefer]⟩
    · exact Or.inr ⟨(0, true), by simp⟩
    · exact Or.inr ⟨(1, false), by simp⟩
  · rintro ((hs | hp | ⟨x, hx⟩) | hu | hz)
    · have := hs _ hT
      simp [TGLExt.AsClassesDeSchaefer.tautologiaDeSchaefer] at this
    · exact o_pombo_perde_os_impares 5 (by norm_num) _ hp _ hT rfl
    · have h1 := hx [(1, false), (1, false)]
        (by simp [doisADois, doisADoisDe, exemploAfim,
          TGLExt.AsClassesDeSchaefer.tautologiaDeSchaefer])
      have h2 := hx [(0, true), (1, true)]
        (by simp [doisADois, doisADoisDe, exemploAfim,
          TGLExt.AsClassesDeSchaefer.tautologiaDeSchaefer])
      have h3 := hx [(1, true), (0, false)]
        (by simp [doisADois, doisADoisDe, exemploAfim,
          TGLExt.AsClassesDeSchaefer.tautologiaDeSchaefer])
      clear hx
      simp_all
    · exact hu _ hN (by decide)
    · exact hz _ hU (by decide)

end TGLExt.AsSeisClassesNumaSoMaquina
