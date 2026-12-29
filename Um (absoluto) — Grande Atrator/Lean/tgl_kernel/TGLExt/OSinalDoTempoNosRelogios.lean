import TGLExt.OsRelogiosInteirosDoVacuo

set_option autoImplicit false
set_option linter.unusedSectionVars false

/-!
# O sinal do tempo no espaço dos relógios: a parede que resta ao transporte   [TGLExt — v421]

Em `AConexaoSaiDosEstados` a regra de transporte sai da família de estados mais UM dado: a forma `B` no espaço dos relógios.
O próprio estado oferece uma, a covariância `C_{ab} = Re ω(P_a P_b)`. Aqui se mede quanto ela resolve, em qualquer tipo.

* ★★★ `covariancia_no_relogio`, `covariancia_definida`: `c·C·c = ω(K(c)*K(c))`, definida positiva se o estado é fiel.
* ★★★★ `a_metrica_do_estado_e_positiva`, `so_com_o_estado_nao_ha_luz`: a métrica lida só pelo estado é positiva, sem luz.
* ★★★★★ `o_sinal_do_tempo_nao_vem_do_estado` (PAREDE): a covariância, em qualquer escala, nunca dá a métrica de uma tétrada.
* ★★★★★ `uma_perna_de_tempo_basta`: escolhida uma perna `τ`, `B_τ = 2(Cτ)(Cτ)ᵀ − C` é de Lorentz; e há luz
  (`com_a_perna_de_tempo_ha_luz`).

## Estatuto

A parede do transporte fica reduzida a isto: qual relógio é o tempo, e qual família de estados é a do mundo. A primeira
pergunta é respondida em `OTempoNaoEUmRelogio` (na álgebra, nenhum) e `OSinalDoTempoSaiDoFluxo` (nos deslocamentos, o fluxo
modular das cunhas dá a perna do tempo e a forma com os dois sinais). A segunda segue [OPEN]. `AFronteira` não se move. Sem
sorry, sem axioma além do trio.
-/

namespace TGLExt.OSinalDoTempoNosRelogios

open Matrix ChatgptAudit
open TGLExt.AConexaoSaiDosEstados
open OCocicloEmTodoTipo OEstadoPerturbadoPeloRelogio ATorcaoEACurvaturaEmTodoTipo

noncomputable section

variable {A : Type*} [CStarAlgebra A] {F : Fluxo A} {ι : Type} [Fintype ι] (L : Pernas F ι) (ω : A →L[ℂ] ℂ)

/-! ## 1. A forma que o estado dá aos relógios -/

/-- [DEF] A COVARIÂNCIA DO ESTADO nos relógios: `C_{ab} = Re ω(P_a P_b)`. -/
def covariancia : Matrix ι ι ℝ := fun a b => (ω (L.P a * L.P b)).re

variable {ω}

theorem real_de_positivo (hp : Positivo ω) (x : A) : (ω (star x * x)).im = 0 ∧ 0 ≤ (ω (star x * x)).re := by
  have h := Complex.le_def.mp (hp x)
  exact ⟨h.2.symm, h.1⟩

/-- A covariância é simétrica. -/
theorem covariancia_simetrica (hp : Positivo ω) : (covariancia L ω)ᵀ = covariancia L ω := by
  ext a b
  have h := (real_de_positivo hp (L.P a + Complex.I • L.P b)).1
  have ha := (real_de_positivo hp (L.P a)).1
  have hb := (real_de_positivo hp (L.P b)).1
  rw [(L.rel a).auto.star_eq] at ha
  rw [(L.rel b).auto.star_eq] at hb
  have e : star (L.P a + Complex.I • L.P b) * (L.P a + Complex.I • L.P b) =
      L.P a * L.P a + L.P b * L.P b + Complex.I • (L.P a * L.P b) - Complex.I • (L.P b * L.P a) := by
    rw [star_add, star_smul, (L.rel a).auto.star_eq, (L.rel b).auto.star_eq, Complex.star_def, Complex.conj_I]
    simp only [add_mul, mul_add, smul_mul_assoc, mul_smul_comm]
    match_scalars <;> simp
  rw [e, map_sub, map_add, map_add, map_smul, map_smul] at h
  simp only [Complex.sub_im, Complex.add_im, smul_eq_mul, Complex.mul_im, Complex.I_re, Complex.I_im, zero_mul,
    one_mul, zero_add, ha, hb] at h
  show (ω (L.P b * L.P a)).re = (ω (L.P a * L.P b)).re
  linarith

/-- ★★★ `c·C·c = ω(K(c)*K(c))`: a covariância é a norma do relógio no vetor do estado. -/
theorem covariancia_no_relogio (c : ι → ℝ) :
    c ⬝ᵥ (covariancia L ω *ᵥ c) = (ω (star (L.relogio c) * L.relogio c)).re := by
  rw [(L.e_relogio c).auto.star_eq, L.relogio_apply, Finset.sum_mul_sum, map_sum, Complex.re_sum]
  refine Finset.sum_congr rfl fun a _ => ?_
  rw [map_sum, Complex.re_sum, Matrix.mulVec, dotProduct, Finset.mul_sum]
  refine Finset.sum_congr rfl fun b _ => ?_
  rw [smul_mul_smul_comm, ← Complex.coe_smul, map_smul, smul_eq_mul, Complex.re_ofReal_mul]
  unfold covariancia
  ring

theorem covariancia_nao_negativa (hp : Positivo ω) (c : ι → ℝ) : 0 ≤ c ⬝ᵥ (covariancia L ω *ᵥ c) := by
  rw [covariancia_no_relogio]; exact (real_de_positivo hp _).2

/-- ★★★ A covariância de um estado fiel é definida positiva nos relógios. -/
theorem covariancia_definida (hp : Positivo ω) (hf : Fiel ω) {c : ι → ℝ} (hc : c ≠ 0) :
    0 < c ⬝ᵥ (covariancia L ω *ᵥ c) := by
  refine lt_of_le_of_ne (covariancia_nao_negativa L hp c) fun h => hc ?_
  rw [covariancia_no_relogio] at h
  exact L.relogio_eq_zero.mp (hf _ (Complex.ext h.symm (real_de_positivo hp _).1))

/-! ## 2. Com a covariância, a regra é a do próprio estado e a métrica é positiva -/

variable [DecidableEq ι] {X : Coordinate4 → ι → ℝ}

theorem metrica_no_vetor (B : Matrix ι ι ℝ) (x v : Coordinate4) :
    v ⬝ᵥ (metrica B X x *ᵥ v) = (tangente X x *ᵥ v) ⬝ᵥ (B *ᵥ (tangente X x *ᵥ v)) := by
  unfold metrica
  rw [← Matrix.mulVec_mulVec, ← Matrix.mulVec_mulVec, Matrix.dotProduct_mulVec, Matrix.vecMul_transpose]

/-- ★★★★ A MÉTRICA LIDA SÓ PELO ESTADO É POSITIVA: `g(v,v) = ω(K(Jv)*K(Jv)) ≥ 0`. -/
theorem a_metrica_do_estado_e_positiva (hp : Positivo ω) (x v : Coordinate4) :
    0 ≤ v ⬝ᵥ (metrica (covariancia L ω) X x *ᵥ v) := by
  rw [metrica_no_vetor]; exact covariancia_nao_negativa L hp _

/-- ★★★★ SÓ COM O ESTADO NÃO HÁ LUZ: se a métrica é não degenerada, nenhum vetor não nulo tem `g(v,v) = 0`. -/
theorem so_com_o_estado_nao_ha_luz (hp : Positivo ω) (hf : Fiel ω) {G : Tensor4} {x : Coordinate4}
    (hG : G * metrica (covariancia L ω) X x = 1) {v : Coordinate4} (hv : v ≠ 0) :
    0 < v ⬝ᵥ (metrica (covariancia L ω) X x *ᵥ v) := by
  rw [metrica_no_vetor]
  refine covariancia_definida L hp hf fun h => hv ?_
  have h1 : metrica (covariancia L ω) X x *ᵥ v = 0 := by
    unfold metrica
    rw [← Matrix.mulVec_mulVec, h, Matrix.mulVec_zero]
  rw [← Matrix.one_mulVec v, ← hG, ← Matrix.mulVec_mulVec, h1, Matrix.mulVec_zero]

theorem metrica_escala (r : ℝ) (B : Matrix ι ι ℝ) (x v : Coordinate4) :
    v ⬝ᵥ (metrica (r • B) X x *ᵥ v) = r * (v ⬝ᵥ (metrica B X x *ᵥ v)) := by
  rw [metrica_no_vetor, metrica_no_vetor, Matrix.smul_mulVec, dotProduct_smul, smul_eq_mul]

/-- A métrica da tétrada na direção `D e_a` é o sinal `η_a`. -/
theorem moldura_na_direcao (E D : TensorField4) (x : Coordinate4) (hED : E x * D x = 1) (a : Fin 4) :
    (D x *ᵥ Pi.single a 1) ⬝ᵥ (frameMetricField E x *ᵥ (D x *ᵥ Pi.single a 1)) = eta4 a a := by
  unfold frameMetricField
  rw [← Matrix.mulVec_mulVec, ← Matrix.mulVec_mulVec, Matrix.mulVec_mulVec _ (E x) (D x), hED, Matrix.one_mulVec,
    Matrix.dotProduct_mulVec, Matrix.vecMul_transpose, Matrix.mulVec_mulVec, hED, Matrix.one_mulVec]
  simp

/-- ★★★★★ **PAREDE: O SINAL DO TEMPO NÃO VEM DO ESTADO.** Nenhuma família de relógios, lida pela covariância de um estado
positivo (em qualquer escala `r`, positiva ou negativa), dá a métrica de Lorentz de uma tétrada. O dado que falta à regra de
transporte é exatamente a forma com os dois sinais no espaço dos relógios. -/
theorem o_sinal_do_tempo_nao_vem_do_estado (hp : Positivo ω) (r : ℝ) (E D : TensorField4) (x : Coordinate4)
    (hED : E x * D x = 1) : metrica (r • covariancia L ω) X x ≠ frameMetricField E x := by
  intro h
  have h1 := fun a => moldura_na_direcao E D x hED a
  rw [← h] at h1
  have h2 := h1 0
  have h3 := h1 1
  rw [metrica_escala] at h2 h3
  have p0 := a_metrica_do_estado_e_positiva (X := X) L hp x (D x *ᵥ Pi.single 0 1)
  have p1 := a_metrica_do_estado_e_positiva (X := X) L hp x (D x *ᵥ Pi.single 1 1)
  have e0 : eta4 0 0 = 1 := by simp [eta4]
  have e1 : eta4 1 1 = -1 := by simp [eta4]
  rw [e0] at h2
  rw [e1] at h3
  rcases le_total 0 r with hr | hr
  · linarith [mul_nonneg hr p1]
  · linarith [mul_nonpos_of_nonpos_of_nonneg hr p0]

/-! ## 3. O dado que falta é uma só perna: a do tempo -/

variable (ω) in
/-- [DEF] A FORMA COM TEMPO: `B_τ = 2·(Cτ)(Cτ)ᵀ − C`, a covariância do estado com o sinal trocado fora da perna `τ`. -/
def formaComTempo (τ : ι → ℝ) : Matrix ι ι ℝ :=
  (2:ℝ) • Matrix.vecMulVec (covariancia L ω *ᵥ τ) (covariancia L ω *ᵥ τ) - covariancia L ω

theorem formaComTempo_simetrica (hp : Positivo ω) (τ : ι → ℝ) : (formaComTempo L ω τ)ᵀ = formaComTempo L ω τ := by
  unfold formaComTempo
  rw [Matrix.transpose_sub, Matrix.transpose_smul, Matrix.transpose_vecMulVec, covariancia_simetrica L hp]

theorem formaComTempo_no_relogio (τ c : ι → ℝ) :
    c ⬝ᵥ (formaComTempo L ω τ *ᵥ c) =
      2 * (c ⬝ᵥ (covariancia L ω *ᵥ τ)) ^ 2 - c ⬝ᵥ (covariancia L ω *ᵥ c) := by
  unfold formaComTempo
  rw [Matrix.sub_mulVec, dotProduct_sub, Matrix.smul_mulVec, dotProduct_smul, Matrix.vecMulVec_mulVec,
    dotProduct_smul, dotProduct_comm (covariancia L ω *ᵥ τ) c]
  simp only [MulOpposite.smul_eq_mul_unop, MulOpposite.unop_op, smul_eq_mul]
  ring

/-- ★★★★★ **UMA PERNA DE TEMPO BASTA.** Escolhida uma perna `τ` de norma 1 no estado, a forma `B_τ` é de Lorentz: vale `1` em
`τ` e é estritamente negativa em toda perna não nula ortogonal a `τ`. O estado dá os tamanhos; falta só dizer qual relógio
é o tempo. -/
theorem uma_perna_de_tempo_basta (hp : Positivo ω) (hf : Fiel ω) {τ : ι → ℝ}
    (hτ : τ ⬝ᵥ (covariancia L ω *ᵥ τ) = 1) :
    τ ⬝ᵥ (formaComTempo L ω τ *ᵥ τ) = 1 ∧
    ∀ c : ι → ℝ, c ⬝ᵥ (covariancia L ω *ᵥ τ) = 0 → c ≠ 0 → c ⬝ᵥ (formaComTempo L ω τ *ᵥ c) < 0 := by
  refine ⟨by rw [formaComTempo_no_relogio, hτ]; norm_num, fun c h0 hc => ?_⟩
  rw [formaComTempo_no_relogio, h0]
  have := covariancia_definida L hp hf hc
  linarith

/-- ★★★★ E HÁ LUZ: com a perna de tempo, toda perna espacial de norma 1 dá um relógio nulo `τ + c`. -/
theorem com_a_perna_de_tempo_ha_luz (hp : Positivo ω) {τ c : ι → ℝ} (hτ : τ ⬝ᵥ (covariancia L ω *ᵥ τ) = 1)
    (h0 : c ⬝ᵥ (covariancia L ω *ᵥ τ) = 0) (h1 : c ⬝ᵥ (covariancia L ω *ᵥ c) = 1) :
    (τ + c) ⬝ᵥ (formaComTempo L ω τ *ᵥ (τ + c)) = 0 := by
  have h2 : τ ⬝ᵥ (covariancia L ω *ᵥ c) = 0 := by
    rw [Matrix.dotProduct_mulVec, ← Matrix.mulVec_transpose, covariancia_simetrica L hp, dotProduct_comm]; exact h0
  rw [formaComTempo_no_relogio, add_dotProduct, hτ, h0, Matrix.mulVec_add, add_dotProduct, dotProduct_add,
    dotProduct_add, hτ, h0, h1, h2]
  norm_num

end

end TGLExt.OSinalDoTempoNosRelogios
