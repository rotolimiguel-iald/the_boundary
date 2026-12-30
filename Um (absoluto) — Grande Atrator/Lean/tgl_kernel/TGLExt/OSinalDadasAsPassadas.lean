import TGLExt.AOperacaoEOSinal
import TGLExt.Fronteira418.AsSetasComOsNomes

set_option autoImplicit false

/-!
# O sinal na fita, dadas as passadas

O Horn renomeável e as cláusulas de um sinal só (`TGLExt.AOperacaoEOSinal`) escritos como
composição de máquinas de fita. Três enunciados nomeiam as máquinas que faltam:

* `PassadaDoInverso`: da fita da fórmula à fita de `inverte f`.
* `PassadaDosDoisADois`: da fita da fórmula à fita de uma fórmula de até dois lados com o mesmo
  sentido de `doisADois f`.
* `PassadaDeUmSinal`: da fita da fórmula à fita de uma fórmula com o mesmo sentido que, quando a
  entrada tem até três lados por cláusula, tem até três lados de um sinal só por cláusula.

Dadas a TM2 polinomial de `propaga`, as passadas e `OPassoNosDoisSinaisDecide`, prova-se:

* `o_passo_nos_dois_sinais_tem_maquina`, `os_passos_nos_dois_sinais_tem_maquina`: `propagaD` e
  `f ↦ propagaD^[|fita f| + 1] f` têm TM2 polinomial.
* ★ `o_horn_renomeavel_na_fita`: `DecideNaFitaEm HornRenomeavel`.
* ★ `as_setas_o_pombo_e_o_horn_renomeavel_numa_so_maquina`: `DecideNaFitaEm` da soma das três
  classes.
* ★ `tres_lados_de_um_sinal_e_a_fronteira`: decidir na fita as fórmulas de até três lados de um
  sinal só por cláusula é `AFronteira`.

Sem hipótese:

* `o_inverso_nao_muda_o_comprimento_da_fita`, `o_passo_duplo_nao_alonga_a_fita`.
* ★ `fora_das_setas_do_pombo_e_do_horn_renomeavel_e_a_fronteira`: decidir na fita fora das três
  classes é `AFronteira`.

O critério dos lados dois a dois [KNOWN: Lewis, 1978]; a refutação por unidades [KNOWN: Henschen
e Wos, 1974]; as cláusulas de três lados de um sinal só [KNOWN: Schaefer, 1978; Garey e Johnson,
1979]. As passadas não estão construídas aqui: são hipóteses nomeadas dos teoremas que as usam.
São resultados de classe e uma face equivalente: não provam nem refutam `AFronteira`, que segue
[OPEN].
Sem sorry, sem axiom.
-/

namespace TGLExt.OSinalDadasAsPassadas

open Turing
open TGLExt.PonteCookLevin TGLExt.APonteAoTM2 TGLExt.AFronteiraNaLinguaClassica
open TGLExt.PomboBinarioNaFita TGLExt.OLacoDoPomboDadoOPasso
open TGLExt.OAtalhoDoPomboNaoMoveAFronteira TGLExt.OAtalhoNaFita
open TGLExt.ABaseDeHorn TGLExt.HornDadasAsPassadas TGLExt.AOperacaoEOSinal

/-! ## 1. O inverso e a fita -/

/-- Os lados da fórmula invertida são os lados da fórmula com o sinal trocado. -/
theorem inverte_flatten (f : FormulaCrua) :
    (inverte f).flatten = f.flatten.map (fun p => (p.1, !p.2)) := by
  induction f with
  | nil => rfl
  | cons C f ih =>
    simp only [inverte, List.map_cons, List.flatten_cons, List.map_append] at ih ⊢
    rw [ih]

/-- Inverter os sinais não muda o comprimento da fita. -/
theorem o_inverso_nao_muda_o_comprimento_da_fita (f : FormulaCrua) :
    (codificaSoFormula (inverte f)).length = (codificaSoFormula f).length := by
  rw [comprimento_da_fita, comprimento_da_fita, inverte_flatten]
  simp [inverte, List.map_map, Function.comp_def]

/-- O passo nos dois sinais não alonga a fita. -/
theorem o_passo_duplo_nao_alonga_a_fita (f : FormulaCrua) :
    (codificaSoFormula (propagaD f)).length ≤ (codificaSoFormula f).length := by
  unfold propagaD
  rw [o_inverso_nao_muda_o_comprimento_da_fita]
  refine le_trans (o_passo_nao_alonga_a_fita _) ?_
  rw [o_inverso_nao_muda_o_comprimento_da_fita]
  exact o_passo_nao_alonga_a_fita f

/-- Fórmulas com o mesmo sentido têm o mesmo bit SAT. -/
theorem decideSAT_do_mesmo_sentido {a b : FormulaCrua} (h : SATcru a ↔ SATcru b) :
    decideSAT a = decideSAT b :=
  Bool.eq_iff_iff.mpr (by rw [decideSAT_eq_true_iff, decideSAT_eq_true_iff]; exact h)

/-! ## 2. As três passadas -/

/-- [DEF] A passada do inverso: TM2 polinomial da fita da fórmula à fita de `inverte f`. -/
def PassadaDoInverso : Prop :=
  Nonempty (TM2ComputableInPolyTime codificaSoFormula codificaSoFormula inverte)

/-- [DEF] A passada dos lados dois a dois: TM2 polinomial da fita da fórmula à fita de uma fórmula
    de até dois lados com o mesmo sentido de `doisADois f`. -/
def PassadaDosDoisADois : Prop :=
  ∃ g : FormulaCrua → FormulaCrua,
    Nonempty (TM2ComputableInPolyTime codificaSoFormula codificaSoFormula g) ∧
      (∀ f, AsSetas (g f)) ∧ ∀ f, SATcru (g f) ↔ SATcru (doisADois f)

/-- [DEF] A passada de um sinal só: TM2 polinomial da fita da fórmula à fita de uma fórmula com o
    mesmo sentido; se a entrada tem até três lados por cláusula, a saída tem até três lados de um
    sinal só por cláusula. -/
def PassadaDeUmSinal : Prop :=
  ∃ g : FormulaCrua → FormulaCrua,
    Nonempty (TM2ComputableInPolyTime codificaSoFormula codificaSoFormula g) ∧
      (∀ f, (∀ C ∈ f, C.length ≤ 3) → TresLadosDeUmSinal (g f)) ∧ ∀ f, SATcru (g f) ↔ SATcru f

/-- [DEF] O bit do Horn renomeável: o bit SAT dos lados dois a dois. -/
noncomputable def bitDoHornRenomeavel (f : FormulaCrua) : Bool := decideSAT (doisADois f)

/-- `bitDoHornRenomeavel f = true` exatamente quando `HornRenomeavel f`. -/
theorem bitDoHornRenomeavel_eq_true (f : FormulaCrua) :
    bitDoHornRenomeavel f = true ↔ HornRenomeavel f :=
  decideSAT_eq_true_iff _

/-! ## 3. Das passadas à máquina do Horn renomeável -/

/-- Dadas a TM2 de `propaga` e a passada do inverso, `propagaD` tem TM2 polinomial com a fita da
    fórmula nas duas pontas. -/
theorem o_passo_nos_dois_sinais_tem_maquina
    (hP : Nonempty (TM2ComputableInPolyTime codificaSoFormula codificaSoFormula propaga))
    (hI : PassadaDoInverso) :
    Nonempty (TM2ComputableInPolyTime codificaSoFormula codificaSoFormula propagaD) := by
  obtain ⟨P⟩ := hP
  obtain ⟨I⟩ := hI
  obtain ⟨C₁⟩ := TM2Comp.TM2ComputableInPolyTime.comp_scratch P I
  obtain ⟨C₂⟩ := TM2Comp.TM2ComputableInPolyTime.comp_scratch C₁ P
  obtain ⟨C₃⟩ := TM2Comp.TM2ComputableInPolyTime.comp_scratch C₂ I
  exact ⟨trocaSaida C₃ (fun _ => rfl)⟩

/-- Dadas a TM2 de `propaga` e a passada do inverso, `f ↦ propagaD^[|fita f| + 1] f` tem TM2
    polinomial. -/
theorem os_passos_nos_dois_sinais_tem_maquina
    (hP : Nonempty (TM2ComputableInPolyTime codificaSoFormula codificaSoFormula propaga))
    (hI : PassadaDoInverso) :
    Nonempty (TM2ComputableInPolyTime codificaSoFormula codificaSoFormula
      (fun f : FormulaCrua => propagaD^[(codificaSoFormula f).length + 1] f)) := by
  obtain ⟨R⟩ := o_passo_nos_dois_sinais_tem_maquina hP hI
  exact TGLExt.ARealimentacaoDaRodada.iterado_computaEmTempoPolinomial R Simbolo.sep 0
    (fun f => by simpa using o_passo_duplo_nao_alonga_a_fita f)

/-- Com a passada da vazia, o decisor nos dois sinais com `|fita f| + 1` passos tem TM2
    polinomial. -/
theorem o_decisor_nos_dois_sinais_tem_maquina
    (hP : Nonempty (TM2ComputableInPolyTime codificaSoFormula codificaSoFormula propaga))
    (hI : PassadaDoInverso) (hV : PassadaDaVazia) :
    Nonempty (TM2ComputableInPolyTime codificaSoFormula codificaSaida
      (fun f : FormulaCrua => decideNosDoisSinaisCom ((codificaSoFormula f).length + 1) f)) := by
  obtain ⟨L⟩ := os_passos_nos_dois_sinais_tem_maquina hP hI
  obtain ⟨V⟩ := hV
  obtain ⟨C⟩ := TM2Comp.TM2ComputableInPolyTime.comp_scratch L V
  exact ⟨trocaSaida C (fun _ => rfl)⟩

/-- Dado `OPassoNosDoisSinaisDecide`, o decisor com `|fita f| + 1` passos escreve o bit SAT em toda
    fórmula Horn renomeável. -/
theorem o_decisor_nos_dois_sinais_acerta (hN : OPassoNosDoisSinaisDecide) {f : FormulaCrua}
    (h : HornRenomeavel f) :
    decideNosDoisSinaisCom ((codificaSoFormula f).length + 1) f = decideSAT f :=
  hN f h _ (by have := clausulas_cabem_na_fita f; omega)

/-- ★ O HORN RENOMEÁVEL NA FITA: dadas a TM2 de `propaga`, as passadas do inverso e da vazia e
    `OPassoNosDoisSinaisDecide`, uma TM2 polinomial, recebendo só a fórmula, escreve o bit SAT
    certo em toda fórmula Horn renomeável. -/
theorem o_horn_renomeavel_na_fita (hN : OPassoNosDoisSinaisDecide)
    (hP : Nonempty (TM2ComputableInPolyTime codificaSoFormula codificaSoFormula propaga))
    (hI : PassadaDoInverso) (hV : PassadaDaVazia) : DecideNaFitaEm HornRenomeavel := by
  obtain ⟨D⟩ := o_decisor_nos_dois_sinais_tem_maquina hP hI hV
  exact ⟨_, ⟨D⟩, fun _ h => o_decisor_nos_dois_sinais_acerta hN h⟩

/-- Dada a passada dos lados dois a dois, o bit do Horn renomeável tem TM2 polinomial. -/
theorem o_bit_do_horn_renomeavel_tem_maquina (hD : PassadaDosDoisADois) :
    Nonempty (TM2ComputableInPolyTime codificaSoFormula codificaSaida bitDoHornRenomeavel) := by
  obtain ⟨g, ⟨G⟩, hg2, hgs⟩ := hD
  obtain ⟨SP⟩ := a_maquina_das_setas_e_do_pombo
  obtain ⟨C⟩ := TM2Comp.TM2ComputableInPolyTime.comp_scratch G SP
  refine ⟨trocaSaida C (fun f => ?_)⟩
  rw [Function.comp_apply, decideSetasEPombo_acerta (g f) (Or.inl (hg2 f)),
    bitDoHornRenomeavel, decideSAT_do_mesmo_sentido (hgs f)]

/-- ★ AS SETAS, O POMBO E O HORN RENOMEÁVEL NUMA SÓ MÁQUINA: dadas as passadas e
    `OPassoNosDoisSinaisDecide`, uma TM2 polinomial, recebendo só a fórmula, escreve o bit SAT
    certo em toda fórmula das setas, do pombo canônico ou Horn renomeável. -/
theorem as_setas_o_pombo_e_o_horn_renomeavel_numa_so_maquina (hN : OPassoNosDoisSinaisDecide)
    (hP : Nonempty (TM2ComputableInPolyTime codificaSoFormula codificaSoFormula propaga))
    (hI : PassadaDoInverso) (hV : PassadaDaVazia) (hD : PassadaDosDoisADois) :
    DecideNaFitaEm (fun f => AsSetas f ∨ OPombo f ∨ HornRenomeavel f) := by
  obtain ⟨D⟩ := o_decisor_nos_dois_sinais_tem_maquina hP hI hV
  obtain ⟨R⟩ := o_bit_do_horn_renomeavel_tem_maquina hD
  obtain ⟨SP⟩ := a_maquina_das_setas_e_do_pombo
  obtain ⟨E⟩ := o_corte_na_fita R D SP
  refine ⟨_, ⟨E⟩, fun f hf => ?_⟩
  unfold escolhePeloCorte
  by_cases hH : bitDoHornRenomeavel f = true
  · rw [if_pos hH]
    exact o_decisor_nos_dois_sinais_acerta hN ((bitDoHornRenomeavel_eq_true f).mp hH)
  · rw [if_neg hH]
    rcases hf with h | h | h
    · exact decideSetasEPombo_acerta f (Or.inl h)
    · exact decideSetasEPombo_acerta f (Or.inr h)
    · exact absurd ((bitDoHornRenomeavel_eq_true f).mpr h) hH

/-! ## 4. O muro fora das três classes -/

/-- [DEF] A cláusula `x₀ ∨ ¬x₀ ∨ x₀ ∨ ¬x₀ ∨ x₀`: tautológica, de cinco lados. -/
def tautologiaForaDoSinal : List (ℕ × Bool) :=
  [(0, true), (0, false), (0, true), (0, false), (0, true)]

/-- A cláusula `x₀ ∨ ¬x₀ ∨ x₀ ∨ ¬x₀ ∨ x₀` é tautológica. -/
theorem tautologiaForaDoSinal_tautologica : Tautologica tautologiaForaDoSinal :=
  ⟨0, by simp [tautologiaForaDoSinal], by simp [tautologiaForaDoSinal]⟩

/-- Nenhuma fórmula começada por essa cláusula é das setas, do pombo canônico ou Horn renomeável:
    os lados dela dois a dois pedem a letra `0` verdadeira e falsa. -/
theorem as_tres_classes_perdem_a_tautologia_do_sinal (f : FormulaCrua) :
    ¬ (AsSetas (tautologiaForaDoSinal :: f) ∨ OPombo (tautologiaForaDoSinal :: f) ∨
      HornRenomeavel (tautologiaForaDoSinal :: f)) := by
  rintro (h | h | h)
  · have h5 := h tautologiaForaDoSinal List.mem_cons_self
    simp [tautologiaForaDoSinal] at h5
  · exact o_pombo_perde_os_impares 5 (by norm_num) _ h tautologiaForaDoSinal
      List.mem_cons_self rfl
  · obtain ⟨x, hx⟩ := h
    have h1 := hx [(0, true), (0, true)]
      (by simp [doisADois, doisADoisDe, tautologiaForaDoSinal])
    have h2 := hx [(0, false), (0, false)]
      (by simp [doisADois, doisADoisDe, tautologiaForaDoSinal])
    simp at h1 h2
    simp [h1] at h2

/-- ★ FORA DAS SETAS, DO POMBO E DO HORN RENOMEÁVEL É A FRONTEIRA: uma TM2 polinomial que escreva
    o bit SAT certo em toda fórmula fora das três classes existe se e só se `AFronteira`. -/
theorem fora_das_setas_do_pombo_e_do_horn_renomeavel_e_a_fronteira :
    AFronteiraForaDe (fun f => AsSetas f ∨ OPombo f ∨ HornRenomeavel f) ↔ AFronteira :=
  todo_atalho_que_perde_uma_tautologia_nao_move_a_fronteira _ tautologiaForaDoSinal
    tautologiaForaDoSinal_tautologica as_tres_classes_perdem_a_tautologia_do_sinal

/-! ## 5. Um sinal só por cláusula -/

/-- ★ TRÊS LADOS DE UM SINAL SÓ É A FRONTEIRA: dada a passada de um sinal só, uma TM2 polinomial
    que escreva o bit SAT certo em toda fórmula de cláusulas de até três lados de um sinal só
    existe se e só se `AFronteira`. -/
theorem tres_lados_de_um_sinal_e_a_fronteira (hS : PassadaDeUmSinal) :
    DecideNaFitaEm TresLadosDeUmSinal ↔ AFronteira := by
  constructor
  · rintro ⟨d, ⟨D⟩, hd⟩
    obtain ⟨g, ⟨G⟩, hw, hs⟩ := hS
    obtain ⟨C⟩ := TM2Comp.TM2ComputableInPolyTime.comp_scratch G D
    refine Fronteira418.SetasComNomes.ler_as_setas_com_os_nomes_e_a_fronteira.mpr
      ⟨fun f => d (g f), ⟨trocaSaida C (fun _ => rfl)⟩, fun f h3 => ?_⟩
    show d (g f) = decideSAT f
    rw [hd (g f) (hw f h3), decideSAT_do_mesmo_sentido (hs f)]
  · intro h
    exact ⟨decideSAT, h, fun _ _ => rfl⟩

end TGLExt.OSinalDadasAsPassadas
