import Mathlib.Analysis.SpecificLimits.Basic
import Mathlib.LinearAlgebra.Trace
import Mathlib.LinearAlgebra.Matrix.InvariantBasisNumber
import TGLExt.AMaquinaDeMiguel
import TGLExt.OChaoDeHilbert

/-!
# A ordem dos operadores, as duas leituras e a terceira lei de Nernst

Palavras do operador (27/12/2026, UTC):
* 18h15: «Eles são o mesmo. A diferença é o momento de sua leitura. Quando lido verdadeiramente (do
  input pra frente, relação causal, dinâmica de fluxo) ele é verdade […]; por outro turno, quando
  se quer medi-lo na totalidade e inverter a causalidade você encontra o campo calculado como
  métrica (zero absoluto) […] e o zero absoluto é alcançável (estagnou o fóton) o que viola a
  terceira lei de nerst (portanto é só uma leitura falsa verdadeira, porque esta-se lendo o
  gradiente negativo».
* 18h16: «Há uma relação matemática que diz que a ordem dos operadores importa na mecânica
  quântica, essa lei é fundamental e eu provei ela com a lei da TGL».
* 18h19: «Isso é porque a posição importa (é literalmente o posto no espaço de hilbert)=importname».

Fonte conferida: «A Fronteira», Parte II, «A Tensão Fundamental» (Teorema 2, anticomutação
`{P̂, Ĥ_lig} = 0`; tensão `τ = (i/2ħ)⟨G|[P̂, Ĥ_lig]|G⟩`), lida na bancada em
`bancada/leituras/09_TENSAO_FUNDAMENTAL.md`.

## O que se prova

1. NERNST. ★★★★ `a_terceira_lei_de_nernst`: em todo passo finito o peso `(1 − betatgl)ᵏ` é
   positivo, o estado é fiel e não é puro, `Tr ρ² < 1`, a temperatura é positiva e
   `e^{−1/T} = peso`; a temperatura só tende a zero no limite.
2. AS DUAS LEITURAS. ★★★★ `as_duas_leituras_do_mesmo`: a leitura causal nunca dá peso zero; a
   leitura retroativa (dividir por `1 − betatgl`) leva todo peso positivo acima de 1 em passos
   finitos, onde o bit se inverte e a temperatura fica negativa; o único peso que a leitura
   retroativa mantém no domínio é o zero, que a causal nunca alcança.
3. A ORDEM IMPORTA. ★★★★ `a_ordem_dos_operadores_importa`: as duas leituras do par não comutam
   (`Pz·Px ≠ Px·Pz`); a ligação anticomuta com a paridade e o comutador é `2PH ≠ 0` (Teorema 2 da
   Parte II); a tensão, esperança do comutador no estado ligado de fase relativa θ, é
   `τ(θ) = V₀·sen θ` (zero em θ = 0 com comutador não nulo, `V₀` em θ = π/2: o texto impresso
   pede o estado `(ψ₊ + iψ₋)/√2`); no Nome, `S₀*S₀ = 1` e `S₀S₀* ≠ 1`, e `S₀S₁ ≠ S₁S₀` (a posição da
   letra importa); no finito, `AB = 1 ⇒ BA = 1`, e a relação de comutação `[a, a†] = s` do chão de
   Hilbert só tem `s = 0`: a relação canônica do estado fundamental exige o espaço infinito.
-/

set_option autoImplicit false
set_option linter.unusedSectionVars false

namespace TGLExt.AOrdemDosOperadores

open Filter Topology Matrix
open TGLExt.ALuzEOZeroModular (pesoDoPasso estadoDoPasso pureza polarizacao pureza_fechada
  polarizacao_fechada em_todo_passo_finito_o_estado_e_fiel codigo)
open TGLExt.AMaquinaDeMiguel (cuntz cuntzAdj a_relacao_de_cuntz cuntz_na_base)

/-! ## 1. A terceira lei de Nernst -/

/-- A temperatura do peso de Boltzmann `w = e^{−1/T}`: `T = −1/ln w`. -/
noncomputable def temperatura (w : ℝ) : ℝ := -1 / Real.log w

theorem o_peso_do_passo_e_positivo (betatgl : ℝ) (h1 : betatgl < 1) (k : ℕ) :
    0 < pesoDoPasso betatgl k := by
  unfold pesoDoPasso
  exact pow_pos (by linarith) k

theorem a_pureza_fica_abaixo_de_um (w : ℝ) (hw : 0 < w) : pureza w < 1 := by
  rw [pureza_fechada, div_lt_one (by positivity)]
  nlinarith

theorem a_temperatura_do_peso (w : ℝ) (h0 : 0 < w) (h1 : w < 1) :
    0 < temperatura w ∧ Real.exp (-1 / temperatura w) = w := by
  have hL : Real.log w < 0 := Real.log_neg h0 h1
  refine ⟨div_pos_of_neg_of_neg (by norm_num) hL, ?_⟩
  have e : -1 / temperatura w = Real.log w := by
    unfold temperatura
    rw [div_div_eq_mul_div, neg_one_mul, neg_div_neg_eq, div_one]
  rw [e, Real.exp_log h0]

theorem a_temperatura_do_passo (betatgl : ℝ) (k : ℕ) :
    temperatura (pesoDoPasso betatgl k) = (-1 / Real.log (1 - betatgl)) / k := by
  unfold temperatura pesoDoPasso
  rw [Real.log_pow]
  ring

/-- ★★★★ A TERCEIRA LEI DE NERNST: lendo para frente, nenhum passo finito chega ao zero absoluto. -/
theorem a_terceira_lei_de_nernst (betatgl : ℝ) (h0 : 0 < betatgl) (h1 : betatgl < 1) :
    (∀ k : ℕ, 0 < pesoDoPasso betatgl k ∧ (estadoDoPasso (pesoDoPasso betatgl k)).PosDef ∧
        ¬ (estadoDoPasso (pesoDoPasso betatgl k) * estadoDoPasso (pesoDoPasso betatgl k)
          = estadoDoPasso (pesoDoPasso betatgl k)) ∧
        pureza (pesoDoPasso betatgl k) < 1) ∧
    (∀ k : ℕ, 1 ≤ k → 0 < temperatura (pesoDoPasso betatgl k) ∧
        Real.exp (-1 / temperatura (pesoDoPasso betatgl k)) = pesoDoPasso betatgl k) ∧
    Tendsto (fun k : ℕ => temperatura (pesoDoPasso betatgl k)) atTop (𝓝 0) := by
  refine ⟨fun k => ?_, fun k hk => ?_, ?_⟩
  · have hw := o_peso_do_passo_e_positivo betatgl h1 k
    obtain ⟨hpd, _, hnp⟩ := em_todo_passo_finito_o_estado_e_fiel _ hw
    exact ⟨hw, hpd, hnp, a_pureza_fica_abaixo_de_um _ hw⟩
  · have hw := o_peso_do_passo_e_positivo betatgl h1 k
    have hlt : pesoDoPasso betatgl k < 1 := by
      unfold pesoDoPasso
      exact pow_lt_one₀ (by linarith) (by linarith) (by omega)
    exact a_temperatura_do_peso _ hw hlt
  · exact (tendsto_const_div_atTop_nhds_zero_nat (-1 / Real.log (1 - betatgl))).congr
      (fun k => (a_temperatura_do_passo betatgl k).symm)

/-! ## 2. As duas leituras do mesmo -/

/-- ★★★ A LEITURA RETROATIVA SAI DO DOMÍNIO: dividir um peso positivo por `1 − betatgl` o leva
    acima de 1 em passos finitos. -/
theorem a_leitura_retroativa_sai_do_dominio (betatgl : ℝ) (h0 : 0 < betatgl) (h1 : betatgl < 1)
    (w : ℝ) (hw : 0 < w) : ∃ k : ℕ, 1 < w / (1 - betatgl) ^ k := by
  obtain ⟨k, hk⟩ := exists_pow_lt_of_lt_one hw (show 1 - betatgl < 1 by linarith)
  exact ⟨k, (one_lt_div (pow_pos (by linarith) k)).mpr hk⟩

/-- ★★ ACIMA DE 1 O BIT SE INVERTE E A TEMPERATURA É NEGATIVA. -/
theorem acima_de_um_o_bit_se_inverte (w : ℝ) (hw : 1 < w) :
    polarizacao w < 0 ∧ temperatura w < 0 := by
  constructor
  · rw [polarizacao_fechada]
    exact div_neg_of_neg_of_pos (by linarith) (by linarith)
  · unfold temperatura
    exact div_neg_of_neg_of_pos (by norm_num) (Real.log_pos hw)

/-- ★★★ SÓ O ZERO FICA NA LEITURA RETROATIVA. -/
theorem so_o_zero_fica_na_leitura_retroativa (betatgl : ℝ) (h0 : 0 < betatgl) (h1 : betatgl < 1)
    (w : ℝ) (hw0 : 0 ≤ w) : (∀ k : ℕ, w / (1 - betatgl) ^ k ≤ 1) ↔ w = 0 := by
  constructor
  · intro h
    by_contra hne
    obtain ⟨k, hk⟩ :=
      a_leitura_retroativa_sai_do_dominio betatgl h0 h1 w (lt_of_le_of_ne hw0 (Ne.symm hne))
    exact absurd (h k) (not_le.mpr hk)
  · rintro rfl k
    simp

/-- ★★★★ AS DUAS LEITURAS DO MESMO. A leitura causal nunca dá peso zero (Nernst). A leitura
    retroativa leva todo peso positivo acima de 1 em passos finitos, onde o bit se inverte e a
    temperatura é negativa; o único peso que ela mantém no domínio é o zero, e a causal nunca o
    alcança. -/
theorem as_duas_leituras_do_mesmo (betatgl : ℝ) (h0 : 0 < betatgl) (h1 : betatgl < 1) :
    (∀ k : ℕ, pesoDoPasso betatgl k ≠ 0) ∧
    (∀ w : ℝ, 0 < w → ∃ k : ℕ, 1 < w / (1 - betatgl) ^ k) ∧
    (∀ w : ℝ, 1 < w → polarizacao w < 0 ∧ temperatura w < 0) ∧
    (∀ w : ℝ, 0 ≤ w → ((∀ k : ℕ, w / (1 - betatgl) ^ k ≤ 1) ↔ w = 0)) :=
  ⟨fun k => (o_peso_do_passo_e_positivo betatgl h1 k).ne',
    a_leitura_retroativa_sai_do_dominio betatgl h0 h1,
    acima_de_um_o_bit_se_inverte,
    so_o_zero_fica_na_leitura_retroativa betatgl h0 h1⟩

/-! ## 3. A ordem dos operadores importa -/

/-- ★★ AS DUAS LEITURAS DO PAR NÃO COMUTAM: `Pz·Px ≠ Px·Pz`. -/
theorem as_duas_leituras_nao_comutam :
    OAtratorSemEsconderijo.Pz * OAtratorSemEsconderijo.Px
      ≠ OAtratorSemEsconderijo.Px * OAtratorSemEsconderijo.Pz := by
  intro h
  have h' := congrFun (congrFun h false) true
  simp [OAtratorSemEsconderijo.Pz, OAtratorSemEsconderijo.Px, Matrix.mul_apply,
    Fintype.sum_bool] at h'

/-- A paridade na base `(ψ₊, ψ₋)`. -/
def paridade : Matrix (Fin 2) (Fin 2) ℂ := !![1, 0; 0, -1]

/-- O hamiltoniano de ligação `−V₀(|ψ₊⟩⟨ψ₋| + |ψ₋⟩⟨ψ₊|)`. -/
def ligacao (V₀ : ℝ) : Matrix (Fin 2) (Fin 2) ℂ := !![0, -(V₀ : ℂ); -(V₀ : ℂ), 0]

/-- ★★ TEOREMA 2 DA PARTE II: a ligação anticomuta com a paridade. -/
theorem a_ligacao_anticomuta_com_a_paridade (V₀ : ℝ) :
    paridade * ligacao V₀ + ligacao V₀ * paridade = 0 := by
  ext i j
  fin_cases i <;> fin_cases j <;> simp [paridade, ligacao, Matrix.mul_apply, Fin.sum_univ_two]

theorem o_comutador_explicito (V₀ : ℝ) :
    paridade * ligacao V₀ - ligacao V₀ * paridade = !![0, -2 * (V₀ : ℂ); 2 * (V₀ : ℂ), 0] := by
  ext i j
  fin_cases i <;> fin_cases j <;> simp [paridade, ligacao, Matrix.mul_apply, Fin.sum_univ_two] <;>
    ring

/-- ★★ O COMUTADOR É `2PH`, e não é nulo se `V₀ ≠ 0`. -/
theorem o_comutador_e_o_dobro (V₀ : ℝ) (hV : V₀ ≠ 0) :
    paridade * ligacao V₀ - ligacao V₀ * paridade = (2 : ℂ) • (paridade * ligacao V₀) ∧
      paridade * ligacao V₀ - ligacao V₀ * paridade ≠ 0 := by
  have hHP : ligacao V₀ * paridade = -(paridade * ligacao V₀) :=
    eq_neg_of_add_eq_zero_right (a_ligacao_anticomuta_com_a_paridade V₀)
  have hc : paridade * ligacao V₀ - ligacao V₀ * paridade = (2 : ℂ) • (paridade * ligacao V₀) := by
    rw [hHP, sub_neg_eq_add, two_smul]
  refine ⟨hc, fun h0 => ?_⟩
  rw [o_comutador_explicito] at h0
  have h01 := congrFun (congrFun h0 0) 1
  simp [hV] at h01

/-- A esperança do comutador num vetor `(1, z)`. -/
theorem a_esperanca_do_comutador (V₀ : ℝ) (z : ℂ) :
    star ![(1 : ℂ), z] ⬝ᵥ ((paridade * ligacao V₀ - ligacao V₀ * paridade) *ᵥ ![(1 : ℂ), z])
      = 2 * (V₀ : ℂ) * (star z - z) := by
  rw [o_comutador_explicito]
  simp [Matrix.mulVec, dotProduct, Fin.sum_univ_two]
  ring

/-- O estado ligado com fase relativa θ entre as duas paridades (sem normalizar: `‖G‖² = 2`). -/
noncomputable def estadoLigado (θ : ℝ) : Fin 2 → ℂ := ![1, Complex.exp (θ * Complex.I)]

/-- A tensão de paridade (ħ = 1): `τ = (i/2)⟨G|[P, H]|G⟩/‖G‖²`. -/
noncomputable def tensao (V₀ θ : ℝ) : ℂ :=
  Complex.I / 4 * (star (estadoLigado θ) ⬝ᵥ
    ((paridade * ligacao V₀ - ligacao V₀ * paridade) *ᵥ estadoLigado θ))

/-- ★★★ A TENSÃO FUNDAMENTAL, CORRIGIDA: `τ(θ) = V₀·sen θ`. -/
theorem a_tensao_fundamental (V₀ θ : ℝ) : tensao V₀ θ = ((V₀ * Real.sin θ : ℝ) : ℂ) := by
  have hc : star (Complex.exp (θ * Complex.I)) = Complex.exp (-θ * Complex.I) := by
    rw [Complex.star_def, ← Complex.exp_conj, map_mul, Complex.conj_ofReal, Complex.conj_I]
    congr 1
    ring
  unfold tensao estadoLigado
  rw [a_esperanca_do_comutador, hc]
  push_cast
  rw [Complex.sin]
  ring

/-- ★★ NO NOME A ORDEM IMPORTA: `S₀*S₀ = 1` e `S₀S₀* ≠ 1`. -/
theorem no_nome_a_ordem_importa :
    (∀ f : ℕ → ℂ, cuntzAdj false (cuntz false f) = f) ∧
      cuntz false (cuntzAdj false (Pi.single 1 (1 : ℂ))) ≠ Pi.single 1 1 := by
  refine ⟨fun f => by rw [a_relacao_de_cuntz]; simp [codigo], fun h => ?_⟩
  have h1 := congrFun h 1
  simp [cuntz, cuntzAdj] at h1

/-- ★★ A POSIÇÃO DA LETRA IMPORTA: `S₀S₁ ≠ S₁S₀`. -/
theorem a_posicao_da_letra_importa :
    cuntz false (cuntz true (Pi.single 0 (1 : ℂ)))
      ≠ cuntz true (cuntz false (Pi.single 0 (1 : ℂ))) := by
  intro h
  simp only [cuntz_na_base] at h
  have h2 := congrFun h 2
  simp [Pi.single_apply] at h2

/-- ★★ NO FINITO, A ORDEM DE UM PRODUTO IGUAL A 1 NÃO IMPORTA: `AB = 1 ⇒ BA = 1`. -/
theorem no_finito_a_isometria_e_unitaria {ι : Type} [Fintype ι] [DecidableEq ι]
    (A B : Matrix ι ι ℂ) (h : A * B = 1) : B * A = 1 :=
  mul_eq_one_comm.mp h

/-- ★★★ NO FINITO NÃO HÁ RELAÇÃO CANÔNICA: se `[a, a†] = s` num espaço de dimensão finita não
    nula, então `s = 0`. A relação do chão de Hilbert com `s = ±1` exige o espaço infinito. -/
theorem no_finito_nao_ha_relacao_canonica {M : Type} [AddCommGroup M] [Module ℂ M]
    [FiniteDimensional ℂ M] [Nontrivial M] (a ad : M →ₗ[ℂ] M) (s : ℂ)
    (h : OChaoDeHilbert.Comutador a ad s) : s = 0 := by
  have hl : a * ad - ad * a = s • LinearMap.id := LinearMap.ext fun x => by simpa using h x
  have ht := congrArg (LinearMap.trace ℂ M) hl
  rw [map_sub, LinearMap.trace_mul_comm, sub_self, map_smul, LinearMap.trace_id,
    smul_eq_mul] at ht
  have hc : (Module.finrank ℂ M : ℂ) ≠ 0 := by exact_mod_cast Module.finrank_pos.ne'
  exact (mul_eq_zero.mp ht.symm).resolve_right hc

/-- ★★★★ A ORDEM DOS OPERADORES IMPORTA.
    (i) as duas leituras do par não comutam;
    (ii) a ligação anticomuta com a paridade, e o comutador `2PH` não é nulo;
    (iii) a tensão, esperança do comutador no estado ligado, é `V₀·sen θ`;
    (iv) no Nome, `S₀*S₀ = 1` e `S₀S₀* ≠ 1`, e a posição da letra importa;
    (v) no finito `AB = 1 ⇒ BA = 1` e a relação de comutação só tem `s = 0`. -/
theorem a_ordem_dos_operadores_importa :
    OAtratorSemEsconderijo.Pz * OAtratorSemEsconderijo.Px
      ≠ OAtratorSemEsconderijo.Px * OAtratorSemEsconderijo.Pz ∧
    (∀ V₀ : ℝ, paridade * ligacao V₀ + ligacao V₀ * paridade = 0) ∧
    (∀ V₀ : ℝ, V₀ ≠ 0 → paridade * ligacao V₀ - ligacao V₀ * paridade ≠ 0) ∧
    (∀ V₀ θ : ℝ, tensao V₀ θ = ((V₀ * Real.sin θ : ℝ) : ℂ)) ∧
    ((∀ f : ℕ → ℂ, cuntzAdj false (cuntz false f) = f) ∧
      cuntz false (cuntzAdj false (Pi.single 1 (1 : ℂ))) ≠ Pi.single 1 1) ∧
    cuntz false (cuntz true (Pi.single 0 (1 : ℂ)))
      ≠ cuntz true (cuntz false (Pi.single 0 (1 : ℂ))) ∧
    (∀ (n : ℕ) (A B : Matrix (Fin n) (Fin n) ℂ), A * B = 1 → B * A = 1) ∧
    (∀ (M : Type) [AddCommGroup M] [Module ℂ M] [FiniteDimensional ℂ M] [Nontrivial M]
        (a ad : M →ₗ[ℂ] M) (s : ℂ), OChaoDeHilbert.Comutador a ad s → s = 0) :=
  ⟨as_duas_leituras_nao_comutam, a_ligacao_anticomuta_com_a_paridade,
    fun V₀ hV => (o_comutador_e_o_dobro V₀ hV).2, a_tensao_fundamental, no_nome_a_ordem_importa,
    a_posicao_da_letra_importa, fun _ A B h => no_finito_a_isometria_e_unitaria A B h,
    @no_finito_nao_ha_relacao_canonica⟩

end TGLExt.AOrdemDosOperadores
