import TGLExt.OCalculoDoCalibre
import TGLExt.OVacuoSeparadorDeCuntz

/-!
# A conjugação modular `J` na GNS de Cuntz e `J M J ⊆ M′`

Constrói-se, sem hipótese, uma conjugação antiunitária `J` na representação GNS do estado KMS de
Cuntz (a igualdade `S̄ = J Δ^{1/2}` está em `OTomitaDeCuntz`; que `J` seja a conjugação modular do
par `(M, Ω)` vem da unicidade da decomposição polar [KNOWN]):

  `J (S_μ S_ν* Ω) = √2^{|μ|−|ν|} · S_ν S_μ* Ω`.

## O que se prova

1. `jF` nas combinações finitas (antilinear) e a identidade ★★★ `ipF (J p) (J q) = ipF q p`
   (`ipF_jF`). O peso `√2^{|μ|−|ν|}` é exatamente o que a relação KMS pede:
   `ω(x y*) = 2^{−(|α|−|β|)} ω(y* x)` (`gram_troca`).
2. ★★★★ `J` É UMA INVOLUÇÃO ANTIUNITÁRIA que fixa o vácuo (`o_J_de_tomita_de_cuntz`):
   `⟨Ju, Jw⟩ = ⟨w, u⟩`, `J² = 1`, `JΩ = Ω`, `J(cu) = c̄ Ju`.
3. `J f(N) J = f̄(−N)` (`J_diag`): `J` troca os autoespaços `H_k ↔ H_{−k}` do calibre
   (`J_P`) e comuta com o grupo de calibre (`J_U`).
4. `R_b = J S_b J` age como multiplicação à direita por `√2·S_b*`:
   `R_b (S_μ S_ν* Ω) = √2 · S_μ S_{bν}* Ω` (`R_vec`), e comuta com `S_c` e `S_c*`.
5. ★★★★ `J M J ⊆ M′` (`J_M_J_no_comutante`): a inclusão, para este `J` [REAL], obtida no par
   concreto pela troca de bicomutantes; com `J` lido como a conjugação modular, é a do teorema de
   Tomita; a igualdade `J M J = M′` não está aqui [OPEN].
-/

set_option autoImplicit false
set_option linter.unusedSectionVars false

namespace TGLExt.OConjugacaoModularDeCuntz

open TGLExt.OTipoIIIDeCuntz TGLExt.OFechoDeVonNeumann
open TGLExt.OEstadoKMSDeCuntz hiding diag
open TGLExt.OGNSDeCuntz hiding P
open TGLExt.OFatorDeCuntz TGLExt.OCalculoDoCalibre
open TGLExt.OVacuoSeparadorDeCuntz
open scoped InnerProductSpace ComplexOrder
open UniformSpace

/-! ## 1. O peso e a troca -/

/-- A troca `S_μ S_ν* ↦ S_ν S_μ*` (o adjunto do monômio). -/
def troca (m : Mono) : Mono := (m.2, m.1)

theorem lag_troca (m : Mono) : lag (troca m) = -lag m := by
  simp only [lag, troca]
  ring

theorem troca_troca (m : Mono) : troca (troca m) = m := rfl

/-- O peso `√2^{|μ|−|ν|}`. -/
noncomputable def peso (m : Mono) : ℝ := Real.sqrt 2 ^ (lag m)

theorem sqrt2_ne : Real.sqrt 2 ≠ 0 := by positivity

theorem peso_pos (m : Mono) : 0 < peso m := zpow_pos (by positivity) _

theorem peso_troca (m : Mono) : peso m * peso (troca m) = 1 := by
  rw [peso, peso, lag_troca, zpow_neg, mul_inv_cancel₀ (zpow_ne_zero _ sqrt2_ne)]

theorem peso_quadrado (m : Mono) : peso m * peso m = (2 : ℝ) ^ (lag m) := by
  rw [peso, ← mul_zpow, Real.mul_self_sqrt (by norm_num)]

theorem peso_vacuo : peso ([], []) = 1 := by
  simp [peso, lag]

/-- ★★★ A relação KMS em forma de Gram: `2^{|α|}·ω(x y*) = 2^{|β|}·ω(y* x)` para
    `y = S_α S_β*`. -/
theorem gram_troca (x y : Mono) :
    (2 : ℂ) ^ y.1.length * gram (troca x) (troca y) = (2 : ℂ) ^ y.2.length * gram y x := by
  have h := kms_nos_monomios x (troca y)
  have h' := congrArg (fun r : ℝ => (r : ℂ)) h
  simp only [Complex.ofReal_mul, Complex.ofReal_pow, Complex.ofReal_ofNat] at h'
  exact h'

theorem pesos_gram (x y : Mono) :
    ((peso x : ℝ) : ℂ) * ((peso y : ℝ) : ℂ) * gram (troca x) (troca y) = gram y x := by
  by_cases hg : gram y x = 0
  · have h := gram_troca x y
    rw [hg, mul_zero] at h
    have h2 : gram (troca x) (troca y) = 0 :=
      (mul_eq_zero.mp h).resolve_left (pow_ne_zero _ two_ne_zero)
    rw [h2, mul_zero, hg]
  · have hl : lag y = lag x := gram_lag hg
    have hw : ((peso x : ℝ) : ℂ) * ((peso y : ℝ) : ℂ) = (((2 : ℝ) ^ (lag y) : ℝ) : ℂ) := by
      have hp : peso y = peso x := by rw [peso, peso, hl]
      rw [← Complex.ofReal_mul, hp, peso_quadrado, hl]
    rw [hw]
    have h := gram_troca x y
    have e : (2 : ℂ) ^ y.1.length = (((2 : ℝ) ^ (lag y) : ℝ) : ℂ) * (2 : ℂ) ^ y.2.length := by
      have : (2 : ℝ) ^ (lag y) * (2 : ℝ) ^ y.2.length = (2 : ℝ) ^ y.1.length := by
        rw [lag, ← zpow_natCast, ← zpow_add₀ two_ne_zero, ← zpow_natCast]
        congr 1
        ring
      have h3 := congrArg (fun r : ℝ => (r : ℂ)) this
      simp only [Complex.ofReal_mul, Complex.ofReal_pow, Complex.ofReal_ofNat] at h3
      exact h3.symm
    rw [e] at h
    exact mul_left_cancel₀ (pow_ne_zero y.2.length (two_ne_zero : (2 : ℂ) ≠ 0))
      (by linear_combination h)

/-! ## 2. `J` nas combinações finitas -/

/-- `J` nas combinações finitas: `Σ cₘ eₘ ↦ Σ c̄ₘ √2^{lag m} e_{troca m}`. -/
noncomputable def jF : (Mono →₀ ℂ) →ₛₗ[starRingEnd ℂ] (Mono →₀ ℂ) where
  toFun c := c.sum fun m a => Finsupp.single (troca m) (star a * ((peso m : ℝ) : ℂ))
  map_add' c d := by
    apply Finsupp.sum_add_index'
    · intro m
      simp
    · intro m a1 a2
      rw [star_add, add_mul, Finsupp.single_add]
  map_smul' r c := by
    rw [Finsupp.sum_smul_index']
    · rw [Finsupp.smul_sum]
      refine Finsupp.sum_congr fun m _ => ?_
      rw [Finsupp.smul_single, smul_eq_mul, star_mul', starRingEnd_apply, mul_assoc, smul_eq_mul]
    · intro m
      simp

theorem jF_single (m : Mono) (a : ℂ) :
    jF (Finsupp.single m a) = Finsupp.single (troca m) (star a * ((peso m : ℝ) : ℂ)) := by
  show (Finsupp.single m a).sum
    (fun m a => Finsupp.single (troca m) (star a * ((peso m : ℝ) : ℂ))) = _
  rw [Finsupp.sum_single_index]
  simp

/-- ★★★ `⟨J p, J q⟩ = ⟨q, p⟩`. -/
theorem ipF_jF (p q : Mono →₀ ℂ) : ipF (jF p) (jF q) = ipF q p := by
  induction p using Finsupp.induction_linear with
  | zero => rw [map_zero, ipF_zero_left, ipF_zero_right]
  | add p p' hp hp' => rw [map_add, ipF_add_left, ipF_add_right, hp, hp']
  | single x a =>
    induction q using Finsupp.induction_linear with
    | zero => rw [map_zero, ipF_zero_right, ipF_zero_left]
    | add q q' hq hq' => rw [map_add, ipF_add_right, ipF_add_left, hq, hq']
    | single y b =>
      rw [jF_single, jF_single, ipF_single, ipF_single, ← pesos_gram x y]
      simp only [star_mul', Complex.star_def, Complex.conj_ofReal, Complex.conj_conj]
      ring

theorem jF_jF (p : Mono →₀ ℂ) : jF (jF p) = p := by
  induction p using Finsupp.induction_linear with
  | zero => rw [map_zero, map_zero]
  | add p p' hp hp' => rw [map_add, map_add, hp, hp']
  | single m a =>
    rw [jF_single, jF_single, troca_troca, star_mul', star_star, Complex.star_def,
      Complex.conj_ofReal, mul_assoc, ← Complex.ofReal_mul, peso_troca, Complex.ofReal_one,
      mul_one]

/-- `J f(N) = f̄(−N) J` nas combinações finitas. -/
theorem jF_diagF (f : ℤ → ℂ) (p : Mono →₀ ℂ) :
    jF (diagF f p) = diagF (fun j => star (f (-j))) (jF p) := by
  induction p using Finsupp.induction_linear with
  | zero => rw [map_zero, map_zero, map_zero]
  | add p p' hp hp' => simp only [map_add, hp, hp']
  | single m a =>
    rw [diagF_single, jF_single, jF_single, diagF_single, lag_troca, neg_neg, star_mul']
    ring_nf

/-! ## 3. `J` no espaço de Hilbert -/

noncomputable def jL : PreGNS →ₛₗ[starRingEnd ℂ] PreGNS :=
  toPre.toLinearMap.comp (jF.comp toPre.symm.toLinearMap)

theorem norm_jL (p : PreGNS) : ‖jL p‖ = ‖p‖ := by
  have h : ⟪jL p, jL p⟫_ℂ = ⟪p, p⟫_ℂ := by
    show ipF (jF p) (jF p) = ipF p p
    rw [ipF_jF]
  rw [norm_eq_sqrt_re_inner (𝕜 := ℂ), norm_eq_sqrt_re_inner (𝕜 := ℂ), h]

noncomputable def jC : PreGNS →SL[starRingEnd ℂ] PreGNS :=
  jL.mkContinuous 1 (fun p => le_of_eq (by rw [norm_jL, one_mul]))

/-- ★ A CONJUGAÇÃO MODULAR `J` (antilinear) no espaço de Hilbert GNS. -/
noncomputable def J : HGNS →SL[starRingEnd ℂ] HGNS := jC.completion

theorem J_emb (p : Mono →₀ ℂ) : J (emb p) = emb (jF p) := by
  unfold J emb
  rw [ContinuousLinearMap.completion_apply_coe]
  rfl

/-- `J (S_μ S_ν* Ω) = √2^{|μ|−|ν|} · S_ν S_μ* Ω`. -/
theorem J_vec (m : Mono) : J (vec m) = ((peso m : ℝ) : ℂ) • vec (troca m) := by
  rw [vec, J_emb, jF_single, star_one, one_mul, vec, ← emb_smul, Finsupp.smul_single_one]

theorem J_smul (c : ℂ) (u : HGNS) : J (c • u) = starRingEnd ℂ c • J u :=
  ContinuousLinearMap.map_smulₛₗ J c u

/-- ★★★ `J` é antiunitário: `⟨Ju, Jw⟩ = ⟨w, u⟩`. -/
theorem inner_J (u w : HGNS) : ⟪J u, J w⟫_ℂ = ⟪w, u⟫_ℂ := by
  induction u, w using Completion.induction_on₂ with
  | hp =>
    apply isClosed_eq
    · exact Continuous.inner (J.continuous.comp continuous_fst) (J.continuous.comp continuous_snd)
    · exact Continuous.inner continuous_snd continuous_fst
  | ih p q =>
    show ⟪J (emb p), J (emb q)⟫_ℂ = ⟪emb q, emb p⟫_ℂ
    rw [J_emb, J_emb, inner_emb, inner_emb, ipF_jF]

/-- ★★★ `J² = 1`. -/
theorem J_J (u : HGNS) : J (J u) = u := by
  refine denso (fun u => J (J u) = u) ?_ (fun p => ?_) u
  · exact isClosed_eq (J.continuous.comp J.continuous) continuous_id
  · show J (J (emb p)) = emb p
    rw [J_emb, J_emb, jF_jF]

/-- ★★ `JΩ = Ω`. -/
theorem J_vacuo : J vacuo = vacuo := by
  rw [vacuo, J_vec, peso_vacuo]
  simp [troca]

theorem inner_J_esq (a b : HGNS) : ⟪J a, b⟫_ℂ = ⟪J b, a⟫_ℂ := by
  conv_lhs => rw [← J_J b]
  rw [inner_J]

theorem norm_J (u : HGNS) : ‖J u‖ = ‖u‖ := by
  rw [norm_eq_sqrt_re_inner (𝕜 := ℂ), norm_eq_sqrt_re_inner (𝕜 := ℂ), inner_J]

/-- `J f(N) = f̄(−N) J`. -/
theorem J_diag {f : ℤ → ℂ} (hf : Limitada f) (u : HGNS) :
    J (diag f u) = diag (fun j => star (f (-j))) (J u) := by
  have hf' : Limitada (fun j => star (f (-j))) := by
    obtain ⟨C, hC⟩ := hf
    exact ⟨C, fun j => by rw [norm_star]; exact hC (-j)⟩
  refine denso (fun u => J (diag f u) = diag (fun j => star (f (-j))) (J u)) ?_ (fun p => ?_) u
  · exact isClosed_eq (J.continuous.comp (diag f).continuous)
      ((diag _).continuous.comp J.continuous)
  · show J (diag f (emb p)) = diag (fun j => star (f (-j))) (J (emb p))
    rw [diag_emb hf, J_emb, J_emb, diag_emb hf', jF_diagF]

/-- ★★★ `J` troca os autoespaços: `J P_k = P_{−k} J`. -/
theorem J_P (k : ℤ) (u : HGNS) : J (P k u) = P (-k) (J u) := by
  rw [P, J_diag (limitada_ind k), P]
  congr 2
  funext j
  simp only [ind]
  by_cases h : j = -k
  · have h' : -j = k := by omega
    rw [if_pos h, if_pos h', star_one]
  · have h' : ¬ -j = k := by omega
    rw [if_neg h, if_neg h', star_zero]

theorem calF_conj (t : ℝ) (j : ℤ) : star (calF t (-j)) = calF t j := by
  unfold calF
  rw [Complex.star_def, ← Complex.exp_conj]
  congr 1
  simp only [map_mul, Complex.conj_ofReal, Complex.conj_I]
  push_cast
  ring

/-- ★★★ `J` comuta com o calibre: `J U_t = U_t J`. -/
theorem J_U (t : ℝ) (u : HGNS) : J (U t u) = U t (J u) := by
  rw [U_eq_diag, J_diag (limitada_calF t)]
  simp only [calF_conj]

/-! ## 4. `J S_b J` está no comutante -/

/-- A conjugação `x ↦ J x J`, um operador linear. -/
noncomputable def conjJ (x : HGNS →L[ℂ] HGNS) : HGNS →L[ℂ] HGNS := J.comp (x.comp J)

theorem conjJ_apply (x : HGNS →L[ℂ] HGNS) (u : HGNS) : conjJ x u = J (x (J u)) := rfl

theorem conjJ_conjJ (x : HGNS →L[ℂ] HGNS) : conjJ (conjJ x) = x := by
  ext u
  rw [conjJ_apply, conjJ_apply, J_J, J_J]

theorem conjJ_mul (x y : HGNS →L[ℂ] HGNS) : conjJ (x * y) = conjJ x * conjJ y := by
  ext u
  show J (x (y (J u))) = J (x (J (J (y (J u)))))
  rw [J_J]

theorem star_conjJ (x : HGNS →L[ℂ] HGNS) : star (conjJ x) = conjJ (star x) := by
  rw [ContinuousLinearMap.star_eq_adjoint, eq_comm, ContinuousLinearMap.eq_adjoint_iff]
  intro u w
  rw [conjJ_apply, conjJ_apply, inner_J_esq, ContinuousLinearMap.star_eq_adjoint,
    ContinuousLinearMap.adjoint_inner_right, ← inner_J (J u) (x (J w)), J_J]

/-- `R_b = J S_b J`. -/
noncomputable def R (b : Bool) : HGNS →L[ℂ] HGNS := conjJ (S b)

theorem peso_par (b : Bool) (μ ν : List Bool) :
    peso (μ, ν) * peso (b :: ν, μ) = Real.sqrt 2 := by
  rw [peso, peso, ← zpow_add₀ sqrt2_ne]
  conv_rhs => rw [← zpow_one (Real.sqrt 2)]
  congr 1
  simp only [lag, List.length_cons]
  push_cast
  ring

/-- ★★★ `R_b (S_μ S_ν* Ω) = √2 · S_μ S_{bν}* Ω`: multiplicação à direita por `√2 S_b*`. -/
theorem R_vec (b : Bool) (μ ν : List Bool) :
    R b (vec (μ, ν)) = ((Real.sqrt 2 : ℝ) : ℂ) • vec (μ, b :: ν) := by
  rw [R, conjJ_apply, J_vec, map_smul]
  show J (((peso (μ, ν) : ℝ) : ℂ) • S b (vec (ν, μ))) = _
  rw [S_vec, J_smul, J_vec, smul_smul, Complex.conj_ofReal, ← Complex.ofReal_mul, peso_par]
  rfl

theorem Sstar_vec_cons (c d : Bool) (μ ν : List Bool) :
    star (S c) (vec (d :: μ, ν)) = if c = d then vec (μ, ν) else 0 := by
  rw [← S_vec d μ ν]
  show (star (S c) * S d) (vec (μ, ν)) = _
  rw [cuntz_iso]
  split_ifs <;> rfl

theorem R_comuta_S (b c : Bool) : S c * R b = R b * S c :=
  ext_vec fun m => by
    obtain ⟨μ, ν⟩ := m
    show S c (R b (vec (μ, ν))) = R b (S c (vec (μ, ν)))
    rw [R_vec, map_smul, S_vec, S_vec, R_vec]

theorem R_comuta_Sstar (b c : Bool) : star (S c) * R b = R b * star (S c) :=
  ext_vec fun m => by
    obtain ⟨μ, ν⟩ := m
    show star (S c) (R b (vec (μ, ν))) = R b (star (S c) (vec (μ, ν)))
    cases μ with
    | nil =>
      rw [R_vec, map_smul, star_S_vec, star_S_vec, R_vec]
      rfl
    | cons d μ =>
      rw [R_vec, map_smul, Sstar_vec_cons, Sstar_vec_cons]
      split_ifs
      · rw [R_vec]
      · rw [map_zero, smul_zero]

theorem comutante_eq :
    (M.commutant : Set (HGNS →L[ℂ] HGNS)) = (comutante geradores : Set (HGNS →L[ℂ] HGNS)) := by
  rw [VonNeumannAlgebra.coe_commutant, ← comutante_do_fecho geradores, coe_comutante,
    StarMemClass.star_coe_eq, Set.union_self]
  rfl

/-- ★★★ `J S_b J ∈ M′`. -/
theorem R_no_comutante (b : Bool) : R b ∈ M.commutant := by
  rw [← SetLike.mem_coe, comutante_eq, mem_comutante_iff]
  exact fun c => ⟨R_comuta_S b c, R_comuta_Sstar b c⟩

/-- O conjunto `{R₀, R₁}`. -/
abbrev geradoresR : Set (HGNS →L[ℂ] HGNS) := {R false, R true}

theorem conjJ_R (b : Bool) : conjJ (R b) = S b := conjJ_conjJ (S b)

theorem conjJ_comutanteR {z : HGNS →L[ℂ] HGNS}
    (hz : z ∈ (comutante geradoresR : Set (HGNS →L[ℂ] HGNS))) :
    conjJ z ∈ (comutante geradores : Set (HGNS →L[ℂ] HGNS)) := by
  rw [coe_comutante, Set.mem_centralizer_iff] at hz
  rw [mem_comutante_iff]
  intro b
  have h1 : R b * z = z * R b := hz (R b) (Or.inl (by cases b <;> simp))
  have h2 : star (R b) * z = z * star (R b) :=
    hz (star (R b)) (Or.inr (by rw [Set.mem_star, star_star]; cases b <;> simp))
  constructor
  · rw [← conjJ_R b, ← conjJ_mul, h1, conjJ_mul]
  · rw [← conjJ_R b, star_conjJ, ← conjJ_mul, h2, conjJ_mul]

/-- ★★★★ `J M J ⊆ M′` (metade do teorema de Tomita, no par concreto). -/
theorem J_M_J_no_comutante {x : HGNS →L[ℂ] HGNS} (hx : x ∈ M) : conjJ x ∈ M.commutant := by
  have hle : fecho geradoresR ≤ M.commutant := by
    apply fecho_minimo
    rintro _ (rfl | rfl)
    · exact R_no_comutante false
    · exact R_no_comutante true
  apply hle
  show conjJ x ∈ (fecho geradoresR : Set (HGNS →L[ℂ] HGNS))
  rw [coe_fecho, ← coe_comutante, Set.mem_centralizer_iff]
  intro z hz
  have hc := (mem_M_iff.mp hx) _ (conjJ_comutanteR hz)
  calc z * conjJ x = conjJ (conjJ z) * conjJ x := by rw [conjJ_conjJ]
    _ = conjJ (conjJ z * x) := by rw [conjJ_mul]
    _ = conjJ (x * conjJ z) := by rw [hc]
    _ = conjJ x * z := by rw [conjJ_mul, conjJ_conjJ]

/-- ★★★★ A CONJUGAÇÃO MODULAR DE CUNTZ: `J` é involução antiunitária, fixa `Ω`, troca os
    autoespaços do calibre, comuta com o calibre, e `J M J ⊆ M′`. -/
theorem o_J_de_tomita_de_cuntz :
    (∀ u w : HGNS, ⟪J u, J w⟫_ℂ = ⟪w, u⟫_ℂ) ∧ (∀ u, J (J u) = u) ∧ J vacuo = vacuo ∧
    (∀ (k : ℤ) (u : HGNS), J (P k u) = P (-k) (J u)) ∧
    (∀ (t : ℝ) (u : HGNS), J (U t u) = U t (J u)) ∧
    (∀ x ∈ M, conjJ x ∈ M.commutant) :=
  ⟨inner_J, J_J, J_vacuo, J_P, J_U, fun _ hx => J_M_J_no_comutante hx⟩

end TGLExt.OConjugacaoModularDeCuntz
