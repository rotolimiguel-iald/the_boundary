import TGLExt.ABaseDeHorn
import TGLExt.OAtalhoNaFita

set_option autoImplicit false

/-!
# Horn na fita, dadas as cinco passadas

A propagação da unidade (`TGLExt.ABaseDeHorn`) escrita como composição de máquinas de fita.
Cinco enunciados nomeiam as máquinas que faltam, cada uma de uma só passada sobre a fita:

* `PassadaDaUnidade`: da fita da fórmula à palavra da primeira unidade positiva.
* `PassadaDaMarca`: da palavra da unidade, `sep` e a fita da fórmula à fórmula marcada.
* `PassadaDoFiltro`: da fórmula marcada à fita de `propagaCom o f`.
* `PassadaDaVazia`: da fita da fórmula ao bit `!(temVazia f)`.
* `PassadaDaClasse`: da fita da fórmula ao bit `eHornBit f`.

Dadas as passadas, prova-se:

* `o_passo_tem_maquina`: `propaga` tem TM2 polinomial, com a fita da fórmula nas duas pontas.
* `os_passos_tem_maquina`: `f ↦ propaga^[|fita f| + 1] f` tem TM2 polinomial.
* ★ `horn_na_fita`: `DecideNaFitaEm EHorn`.
* ★ `as_setas_o_pombo_e_horn_numa_so_maquina`: `DecideNaFitaEm` da soma das três classes.

Sem hipótese:

* `propaga_eq_propagaCom`, `propagaCom_none`, `propagaCom_some`.
* ★ `fora_das_setas_do_pombo_e_de_horn_e_a_fronteira`: decidir na fita fora das três classes é
  `AFronteira`.
* `horn_tem_clausula_de_tres_lados`: há fórmula de Horn que não é das setas nem do pombo.

A propagação da unidade decide Horn em tempo linear [KNOWN: Dowling e Gallier, 1984]. As cinco
passadas não estão construídas aqui: são hipóteses nomeadas dos teoremas que as usam. Horn na
fita é resultado de classe: não prova nem refuta `AFronteira`, que segue [OPEN].
Sem sorry, sem axiom.
-/

namespace TGLExt.HornDadasAsPassadas

open Turing
open TGLExt.PonteCookLevin TGLExt.APonteAoTM2 TGLExt.AFronteiraNaLinguaClassica
open TGLExt.PomboBinarioNaFita TGLExt.OLacoDoPomboDadoOPasso
open TGLExt.OAtalhoDoPomboNaoMoveAFronteira TGLExt.OAtalhoNaFita
open TGLExt.ABaseDeHorn

/-! ## 1. O passo com a unidade dada -/

/-- [DEF] O lado cai: a unidade é `i` e o lado é `(i, false)`. -/
def caiOLado : Option ℕ → ℕ × Bool → Bool
  | none, _ => false
  | some i, p => decide (p = (i, false))

/-- [DEF] A cláusula cai: a unidade é `i` e a cláusula tem o lado `(i, true)`. -/
def caiAClausula : Option ℕ → List (ℕ × Bool) → Bool
  | none, _ => false
  | some i, C => decide ((i, true) ∈ C)

/-- [DEF] O passo com a unidade dada: saem as cláusulas que caem; das outras saem os lados que
    caem. -/
def propagaCom (o : Option ℕ) (f : FormulaCrua) : FormulaCrua :=
  (f.filter (fun C => !(caiAClausula o C))).map (fun C => C.filter (fun p => !(caiOLado o p)))

/-- Sem unidade, o passo é a identidade. -/
theorem propagaCom_none (f : FormulaCrua) : propagaCom none f = f := by
  simp [propagaCom, caiOLado, caiAClausula]

/-- Com a unidade `i`, o passo é `fixa i`. -/
theorem propagaCom_some (i : ℕ) (f : FormulaCrua) : propagaCom (some i) f = fixa i f := by
  simp [propagaCom, caiOLado, caiAClausula, fixa]

/-- O passo da propagação é o passo com a primeira unidade da fórmula. -/
theorem propaga_eq_propagaCom (f : FormulaCrua) : propaga f = propagaCom (unidade f) f := by
  unfold propaga
  cases unidade f with
  | none => exact (propagaCom_none f).symm
  | some i => exact (propagaCom_some i f).symm

/-! ## 2. As palavras das passadas -/

/-- [DEF] A palavra da unidade: `tick^i` para a unidade `i`; `um` quando não há unidade. -/
def palavraDaUnidade : Option ℕ → List Simbolo
  | none => [Simbolo.um]
  | some i => List.replicate i Simbolo.tick

/-- [DEF] A fita da marca: a palavra da unidade, `sep` e a fita da fórmula. -/
def fitaDaMarca (p : Option ℕ × FormulaCrua) : List Simbolo :=
  palavraDaUnidade p.1 ++ Simbolo.sep :: codificaSoFormula p.2

/-- [DEF] A cabeça marcada de um lado: `zero` se o lado cai; senão `litT` ou `litF`. -/
def cabecaMarcada (o : Option ℕ) (p : ℕ × Bool) : Simbolo :=
  if caiOLado o p then Simbolo.zero else if p.2 then Simbolo.litT else Simbolo.litF

/-- [DEF] O lado marcado: a cabeça marcada e os `tick` da letra. -/
def ladoMarcado (o : Option ℕ) (p : ℕ × Bool) : List Simbolo :=
  cabecaMarcada o p :: List.replicate p.1 Simbolo.tick

/-- [DEF] O fim marcado de uma cláusula: `um` se a cláusula cai; senão `fimC`. -/
def fimMarcado (o : Option ℕ) (C : List (ℕ × Bool)) : Simbolo :=
  if caiAClausula o C then Simbolo.um else Simbolo.fimC

/-- [DEF] A cláusula marcada: o fim marcado na frente e os lados marcados de trás para a frente. -/
def clausulaMarcada (o : Option ℕ) (C : List (ℕ × Bool)) : List Simbolo :=
  fimMarcado o C :: C.reverse.flatMap (ladoMarcado o)

/-- [DEF] A fórmula marcada: `sep`, `fimF` e as cláusulas marcadas de trás para a frente. -/
def formulaMarcada (p : Option ℕ × FormulaCrua) : List Simbolo :=
  Simbolo.sep :: Simbolo.fimF :: p.2.reverse.flatMap (clausulaMarcada p.1)

/-! ## 3. As cinco passadas -/

/-- [DEF] A passada da unidade: TM2 polinomial da fita da fórmula à palavra da primeira unidade
    positiva. -/
def PassadaDaUnidade : Prop :=
  Nonempty (TM2ComputableInPolyTime codificaSoFormula id
    (fun f : FormulaCrua => palavraDaUnidade (unidade f)))

/-- [DEF] A passada da marca: TM2 polinomial da fita da marca à fórmula marcada. -/
def PassadaDaMarca : Prop :=
  Nonempty (TM2ComputableInPolyTime fitaDaMarca id formulaMarcada)

/-- [DEF] A passada do filtro: TM2 polinomial da fórmula marcada à fita de `propagaCom o f`. -/
def PassadaDoFiltro : Prop :=
  Nonempty (TM2ComputableInPolyTime formulaMarcada codificaSoFormula
    (fun p : Option ℕ × FormulaCrua => propagaCom p.1 p.2))

/-- [DEF] A passada da vazia: TM2 polinomial da fita da fórmula ao bit `!(temVazia f)`. -/
def PassadaDaVazia : Prop :=
  Nonempty (TM2ComputableInPolyTime codificaSoFormula codificaSaida
    (fun f : FormulaCrua => !(temVazia f)))

/-- [DEF] A passada da classe: TM2 polinomial da fita da fórmula ao bit `eHornBit f`. -/
def PassadaDaClasse : Prop :=
  Nonempty (TM2ComputableInPolyTime codificaSoFormula codificaSaida eHornBit)

/-! ## 4. Das passadas à máquina de Horn -/

/-- Dadas as três passadas do passo, `propaga` tem TM2 polinomial com a fita da fórmula nas duas
    pontas. -/
theorem o_passo_tem_maquina (hU : PassadaDaUnidade) (hM : PassadaDaMarca)
    (hF : PassadaDoFiltro) :
    Nonempty (TM2ComputableInPolyTime codificaSoFormula codificaSoFormula propaga) := by
  obtain ⟨U⟩ := hU
  obtain ⟨M⟩ := hM
  obtain ⟨F⟩ := hF
  obtain ⟨W⟩ := a_constante_tem_maquina idFitaFormula [Simbolo.sep]
  let X : TM2ComputableInPolyTime codificaSoFormula fitaDaMarca
      (fun f : FormulaCrua => (unidade f, f)) :=
    trocaSaida (junta U (junta W idFitaFormula)) (fun f => by simp [fitaDaMarca])
  obtain ⟨C₁⟩ := TM2Comp.TM2ComputableInPolyTime.comp_scratch X M
  let C₁' : TM2ComputableInPolyTime codificaSoFormula formulaMarcada
      (fun f : FormulaCrua => (unidade f, f)) := trocaSaida C₁ (fun _ => rfl)
  obtain ⟨C₂⟩ := TM2Comp.TM2ComputableInPolyTime.comp_scratch C₁' F
  exact ⟨trocaSaida C₂ (fun f => by simp [propaga_eq_propagaCom])⟩

/-- Dadas as três passadas do passo, `f ↦ propaga^[|fita f| + 1] f` tem TM2 polinomial. -/
theorem os_passos_tem_maquina (hU : PassadaDaUnidade) (hM : PassadaDaMarca)
    (hF : PassadaDoFiltro) :
    Nonempty (TM2ComputableInPolyTime codificaSoFormula codificaSoFormula
      (fun f : FormulaCrua => propaga^[(codificaSoFormula f).length + 1] f)) := by
  obtain ⟨R⟩ := o_passo_tem_maquina hU hM hF
  exact TGLExt.ARealimentacaoDaRodada.iterado_computaEmTempoPolinomial R Simbolo.sep 0
    (fun f => by simpa using o_passo_nao_alonga_a_fita f)

/-- Dadas as quatro passadas, o decisor de Horn com `|fita f| + 1` passos tem TM2 polinomial. -/
theorem o_decisor_de_horn_tem_maquina (hU : PassadaDaUnidade) (hM : PassadaDaMarca)
    (hF : PassadaDoFiltro) (hV : PassadaDaVazia) :
    Nonempty (TM2ComputableInPolyTime codificaSoFormula codificaSaida
      (fun f : FormulaCrua => decideHornCom ((codificaSoFormula f).length + 1) f)) := by
  obtain ⟨L⟩ := os_passos_tem_maquina hU hM hF
  obtain ⟨V⟩ := hV
  obtain ⟨C⟩ := TM2Comp.TM2ComputableInPolyTime.comp_scratch L V
  exact ⟨trocaSaida C (fun _ => rfl)⟩

/-- O decisor de Horn com `|fita f| + 1` passos escreve o bit SAT em toda fórmula de Horn. -/
theorem o_decisor_de_horn_acerta {f : FormulaCrua} (hH : EHorn f) :
    decideHornCom ((codificaSoFormula f).length + 1) f = decideSAT f :=
  a_propagacao_decide_horn hH (by have := clausulas_cabem_na_fita f; omega)

/-- ★ HORN NA FITA: dadas as quatro passadas, uma TM2 polinomial, recebendo só a fórmula, escreve
    o bit SAT certo em toda fórmula de Horn. -/
theorem horn_na_fita (hU : PassadaDaUnidade) (hM : PassadaDaMarca) (hF : PassadaDoFiltro)
    (hV : PassadaDaVazia) : DecideNaFitaEm EHorn := by
  obtain ⟨D⟩ := o_decisor_de_horn_tem_maquina hU hM hF hV
  exact ⟨_, ⟨D⟩, fun _ hH => o_decisor_de_horn_acerta hH⟩

/-- ★ AS SETAS, O POMBO E HORN NUMA SÓ MÁQUINA: dadas as cinco passadas, uma TM2 polinomial,
    recebendo só a fórmula, escreve o bit SAT certo em toda fórmula das setas, do pombo canônico
    ou de Horn. -/
theorem as_setas_o_pombo_e_horn_numa_so_maquina (hU : PassadaDaUnidade) (hM : PassadaDaMarca)
    (hF : PassadaDoFiltro) (hV : PassadaDaVazia) (hC : PassadaDaClasse) :
    DecideNaFitaEm (fun f => AsSetas f ∨ OPombo f ∨ EHorn f) := by
  obtain ⟨D⟩ := o_decisor_de_horn_tem_maquina hU hM hF hV
  obtain ⟨R⟩ := hC
  obtain ⟨SP⟩ := a_maquina_das_setas_e_do_pombo
  obtain ⟨E⟩ := o_corte_na_fita R D SP
  refine ⟨_, ⟨E⟩, fun f hf => ?_⟩
  unfold escolhePeloCorte
  by_cases hH : eHornBit f = true
  · rw [if_pos hH]
    exact o_decisor_de_horn_acerta ((eHornBit_eq_true f).mp hH)
  · rw [if_neg hH]
    rcases hf with h | h | h
    · exact decideSetasEPombo_acerta f (Or.inl h)
    · exact decideSetasEPombo_acerta f (Or.inr h)
    · exact absurd ((eHornBit_eq_true f).mpr h) hH

/-! ## 5. O muro fora das três classes -/

/-- [DEF] A cláusula `x₀ ∨ x₁ ∨ ¬x₀`: tautológica, de três lados, com dois lados positivos. -/
def tautologiaForaDasTres : List (ℕ × Bool) := [(0, true), (1, true), (0, false)]

/-- A cláusula `x₀ ∨ x₁ ∨ ¬x₀` é tautológica. -/
theorem tautologiaForaDasTres_tautologica : Tautologica tautologiaForaDasTres :=
  ⟨0, by simp [tautologiaForaDasTres], by simp [tautologiaForaDasTres]⟩

/-- Nenhuma fórmula começada por `x₀ ∨ x₁ ∨ ¬x₀` é das setas, do pombo canônico ou de Horn. -/
theorem as_tres_classes_perdem_a_tautologia (f : FormulaCrua) :
    ¬ (AsSetas (tautologiaForaDasTres :: f) ∨ OPombo (tautologiaForaDasTres :: f) ∨
      EHorn (tautologiaForaDasTres :: f)) := by
  rintro (h | h | h)
  · have h3 := h tautologiaForaDasTres List.mem_cons_self
    simp [tautologiaForaDasTres] at h3
  · exact o_pombo_perde_os_impares 3 (by norm_num) _ h tautologiaForaDasTres
      List.mem_cons_self rfl
  · have h2 := h tautologiaForaDasTres List.mem_cons_self
    simp [tautologiaForaDasTres, positivos] at h2

/-- ★ FORA DAS SETAS, DO POMBO E DE HORN É A FRONTEIRA: uma TM2 polinomial que escreva o bit SAT
    certo em toda fórmula fora das três classes existe se e só se `AFronteira`. -/
theorem fora_das_setas_do_pombo_e_de_horn_e_a_fronteira :
    AFronteiraForaDe (fun f => AsSetas f ∨ OPombo f ∨ EHorn f) ↔ AFronteira :=
  todo_atalho_que_perde_uma_tautologia_nao_move_a_fronteira _ tautologiaForaDasTres
    tautologiaForaDasTres_tautologica as_tres_classes_perdem_a_tautologia

/-- Há fórmula de Horn que não é das setas nem do pombo canônico: `¬x₀ ∨ ¬x₁ ∨ ¬x₂`. -/
theorem horn_tem_clausula_de_tres_lados :
    EHorn [[(0, false), (1, false), (2, false)]] ∧
      ¬ AsSetas [[(0, false), (1, false), (2, false)]] ∧
      ¬ OPombo [[(0, false), (1, false), (2, false)]] := by
  refine ⟨?_, ?_, ?_⟩
  · intro C hC
    rw [List.mem_singleton.mp hC]
    simp [positivos]
  · intro h
    have h3 := h _ (List.mem_singleton.mpr rfl)
    simp at h3
  · intro h
    exact o_pombo_perde_os_impares 3 (by norm_num) _ h _ (List.mem_singleton.mpr rfl) rfl

end TGLExt.HornDadasAsPassadas
