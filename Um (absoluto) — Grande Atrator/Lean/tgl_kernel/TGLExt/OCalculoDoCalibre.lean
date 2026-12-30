import Mathlib.Analysis.Normed.Algebra.Spectrum
import TGLExt.OFatorDeCuntz

/-!
# O cálculo funcional do número de calibre na GNS de Cuntz

O grupo de calibre `U_t` (`OFatorDeCuntz`) é `2^{itN}`, onde `N` é o número de calibre:
`N (S_μ S_ν* Ω) = (|μ| − |ν|)·S_μ S_ν* Ω`. O operador `N` não é tipado: `f(N)` designa o operador
diagonal nos monômios, com desnível `|μ| − |ν| ∈ ℤ`, e TODA função limitada `f : ℤ → ℂ` dá um
operador limitado `f(N)` [REAL]. É um cálculo funcional diagonal limitado, construído nos monômios; o
teorema espectral de um operador ilimitado não está aqui [OPEN].

## O que se prova

1. `diagF f`: `S_μS_ν* ↦ f(|μ|−|ν|)·S_μS_ν*` nas combinações finitas, com adjunto
   `diagF (f̄)` (`ipF_diagF`, porque `ω(x*y) ≠ 0` força o mesmo desnível) e a cota
   `‖f(N) p‖ ≤ C‖p‖` se `|f| ≤ C` (`ipF_diagF_le` e `norma_diagL`, pela raiz de `C² − |f|²`).
2. ★★★ `diag f = f(N)` no espaço de Hilbert, para `f` limitada: `f(N)(S_μS_ν*Ω) =
   f(|μ|−|ν|)·S_μS_ν*Ω` (`diag_vec`), `‖f(N)‖ ≤ sup|f|` (`norma_diag`), multiplicativo
   (`diag_mul`), aditivo, `f(N)* = f̄(N)` (`star_diag`), `1(N) = 1`.
3. O CALIBRE É `2^{itN}` (`U_eq_diag`).
4. As projeções espectrais `P_k = 1_{{k}}(N)`: idempotentes, autoadjuntas, ortogonais duas a
   duas (`P_ortogonal`), `P_k f(N) = f(k) P_k`, e um vetor é determinado pelas suas
   componentes (`ext_componentes`).
5. ★★★★ PARA `f` LIMITADA, O ESPECTRO DE `f(N)` É O FECHO DA IMAGEM DE `f` (`o_espectro_de_f_de_N`):
   `σ(f(N)) = closure (f(ℤ))`. Cada `f(k)` é autovalor (o autoespaço `H_k` não é nulo) e, fora
   do fecho, `(λ − f)⁻¹` é limitada e dá o inverso.
-/

set_option autoImplicit false
set_option linter.unusedSectionVars false

namespace TGLExt.OCalculoDoCalibre

open TGLExt.OTipoIIIDeCuntz TGLExt.OEstadoKMSDeCuntz TGLExt.OFechoDeVonNeumann
open TGLExt.OGNSDeCuntz TGLExt.OFatorDeCuntz
open scoped InnerProductSpace ComplexOrder
open UniformSpace

/-! ## 1. Nas combinações finitas -/

/-- `f(N)` nas combinações finitas. -/
noncomputable def diagF (f : ℤ → ℂ) : (Mono →₀ ℂ) →ₗ[ℂ] (Mono →₀ ℂ) :=
  Finsupp.linearCombination ℂ (fun m => Finsupp.single m (f (lag m)))

theorem diagF_single (f : ℤ → ℂ) (m : Mono) (a : ℂ) :
    diagF f (Finsupp.single m a) = Finsupp.single m (a * f (lag m)) := by
  rw [diagF, Finsupp.linearCombination_single, Finsupp.smul_single, smul_eq_mul]

theorem diagF_add (f g : ℤ → ℂ) : diagF (f + g) = diagF f + diagF g := by
  apply Finsupp.lhom_ext
  intro m a
  simp only [LinearMap.add_apply, diagF_single, Pi.add_apply, mul_add, Finsupp.single_add]

theorem diagF_const (c : ℂ) : diagF (fun _ => c) = c • LinearMap.id := by
  apply Finsupp.lhom_ext
  intro m a
  rw [diagF_single, LinearMap.smul_apply, LinearMap.id_apply, Finsupp.smul_single, smul_eq_mul,
    mul_comm]

theorem diagF_mul (f g : ℤ → ℂ) : diagF (f * g) = diagF f ∘ₗ diagF g := by
  apply Finsupp.lhom_ext
  intro m a
  rw [LinearMap.comp_apply, diagF_single, diagF_single, diagF_single, Pi.mul_apply, mul_assoc,
    mul_comm (g (lag m))]

theorem ipF_zero_left (d : Mono →₀ ℂ) : ipF 0 d = 0 := by
  simp [ipF]

theorem ipF_zero_right (c : Mono →₀ ℂ) : ipF c 0 = 0 := by
  simp [ipF]

/-- O adjunto de `f(N)` é `f̄(N)`. -/
theorem ipF_diagF (f : ℤ → ℂ) (p q : Mono →₀ ℂ) :
    ipF (diagF f p) q = ipF p (diagF (fun k => star (f k)) q) := by
  induction p using Finsupp.induction_linear with
  | zero => rw [map_zero, ipF_zero_left, ipF_zero_left]
  | add p p' hp hp' => rw [map_add, ipF_add_left, ipF_add_left, hp, hp']
  | single x a =>
    induction q using Finsupp.induction_linear with
    | zero => rw [map_zero, ipF_zero_right, ipF_zero_right]
    | add q q' hq hq' => rw [map_add, ipF_add_right, ipF_add_right, hq, hq']
    | single y b =>
      rw [diagF_single, diagF_single, ipF_single, ipF_single]
      by_cases hg : gram x y = 0
      · rw [hg, mul_zero, mul_zero]
      · rw [gram_lag hg, star_mul']
        ring

theorem ipF_smul_right (r : ℂ) (c d : Mono →₀ ℂ) : ipF c (r • d) = r * ipF c d := by
  rw [← ipF_conj c (r • d), ipF_smul_left, map_mul, ipF_conj, starRingEnd_apply, star_star]

/-- A cota: se `|f| ≤ C`, então `⟨f(N)p, f(N)p⟩ ≤ C²⟨p, p⟩`. -/
theorem ipF_diagF_le (f : ℤ → ℂ) (C : ℝ) (hC : ∀ k, ‖f k‖ ≤ C) (p : Mono →₀ ℂ) :
    (ipF (diagF f p) (diagF f p)).re ≤ C ^ 2 * (ipF p p).re := by
  set g : ℤ → ℂ := fun k => ((Real.sqrt (C ^ 2 - ‖f k‖ ^ 2) : ℝ) : ℂ) with hg
  have hfg : (fun k => star (f k)) * f + (fun k => star (g k)) * g = fun _ => ((C ^ 2 : ℝ) : ℂ) := by
    funext k
    have h0 : 0 ≤ C ^ 2 - ‖f k‖ ^ 2 := by
      have := hC k
      have := norm_nonneg (f k)
      nlinarith
    simp only [Pi.add_apply, Pi.mul_apply, hg]
    rw [show star (((Real.sqrt (C ^ 2 - ‖f k‖ ^ 2) : ℝ) : ℂ)) =
        ((Real.sqrt (C ^ 2 - ‖f k‖ ^ 2) : ℝ) : ℂ) from Complex.conj_ofReal _,
      ← Complex.ofReal_mul, Real.mul_self_sqrt h0, show star (f k) * f k = ((‖f k‖ ^ 2 : ℝ) : ℂ) by
        rw [← starRingEnd_apply, Complex.conj_mul']; push_cast; ring]
    push_cast
    ring
  have e1 : ipF (diagF f p) (diagF f p) = ipF p (diagF ((fun k => star (f k)) * f) p) := by
    rw [ipF_diagF, diagF_mul, LinearMap.comp_apply]
  have e2 : ipF (diagF g p) (diagF g p) = ipF p (diagF ((fun k => star (g k)) * g) p) := by
    rw [ipF_diagF, diagF_mul, LinearMap.comp_apply]
  have e3 : ipF (diagF f p) (diagF f p) + ipF (diagF g p) (diagF g p) =
      ((C ^ 2 : ℝ) : ℂ) * ipF p p := by
    rw [e1, e2, ← ipF_add_right, ← LinearMap.add_apply, ← diagF_add, hfg, diagF_const,
      LinearMap.smul_apply, LinearMap.id_apply, ipF_smul_right]
  have hpos : 0 ≤ (ipF (diagF g p) (diagF g p)).re :=
    (RCLike.nonneg_iff.mp (ipF_nonneg _)).1
  have := congrArg Complex.re e3
  rw [Complex.add_re, Complex.re_ofReal_mul] at this
  linarith

/-! ## 2. No espaço de Hilbert -/

noncomputable def diagL (f : ℤ → ℂ) : PreGNS →ₗ[ℂ] PreGNS :=
  toPre.toLinearMap ∘ₗ diagF f ∘ₗ toPre.symm.toLinearMap

theorem norma_diagL (f : ℤ → ℂ) (C : ℝ) (hC : ∀ k, ‖f k‖ ≤ C) (hC0 : 0 ≤ C) (p : PreGNS) :
    ‖diagL f p‖ ≤ C * ‖p‖ := by
  have h : (⟪diagL f p, diagL f p⟫_ℂ).re ≤ C ^ 2 * (⟪p, p⟫_ℂ).re := ipF_diagF_le f C hC p
  have h1 : ‖diagL f p‖ ^ 2 ≤ (C * ‖p‖) ^ 2 := by
    rw [mul_pow, @norm_sq_eq_re_inner ℂ, @norm_sq_eq_re_inner ℂ]
    exact h
  have := norm_nonneg (diagL f p)
  have := mul_nonneg hC0 (norm_nonneg p)
  nlinarith

/-- `f` limitada. -/
def Limitada (f : ℤ → ℂ) : Prop := ∃ C : ℝ, ∀ k, ‖f k‖ ≤ C

theorem limitada_cota {f : ℤ → ℂ} (h : Limitada f) : ∃ C : ℝ, 0 ≤ C ∧ ∀ k, ‖f k‖ ≤ C := by
  obtain ⟨C, hC⟩ := h
  exact ⟨max C 0, le_max_right _ _, fun k => (hC k).trans (le_max_left _ _)⟩

noncomputable def diagC (f : ℤ → ℂ) (h : Limitada f) : PreGNS →L[ℂ] PreGNS :=
  (diagL f).mkContinuous (limitada_cota h).choose
    (norma_diagL f _ (limitada_cota h).choose_spec.2 (limitada_cota h).choose_spec.1)

open scoped Classical in
/-- ★ `f(N)`, para `f` limitada (e `0` se `f` não é limitada). -/
noncomputable def diag (f : ℤ → ℂ) : HGNS →L[ℂ] HGNS :=
  if h : Limitada f then (diagC f h).completion else 0

theorem diag_emb {f : ℤ → ℂ} (hf : Limitada f) (p : Mono →₀ ℂ) :
    diag f (emb p) = emb (diagF f p) := by
  unfold diag emb
  rw [dif_pos hf, ContinuousLinearMap.completion_apply_coe]
  rfl

/-- ★★★ `f(N) (S_μS_ν*Ω) = f(|μ|−|ν|)·S_μS_ν*Ω`. -/
theorem diag_vec {f : ℤ → ℂ} (hf : Limitada f) (m : Mono) :
    diag f (vec m) = f (lag m) • vec m := by
  rw [vec, diag_emb hf, diagF_single, one_mul, ← emb_smul, Finsupp.smul_single_one]

/-- ★★★ `‖f(N)‖ ≤ C` se `|f| ≤ C`. -/
theorem norma_diag {f : ℤ → ℂ} {C : ℝ} (hC : ∀ k, ‖f k‖ ≤ C) (hC0 : 0 ≤ C) :
    ‖diag f‖ ≤ C := by
  have hf : Limitada f := ⟨C, hC⟩
  refine ContinuousLinearMap.opNorm_le_bound _ hC0 fun u => ?_
  refine denso (fun u => ‖diag f u‖ ≤ C * ‖u‖) ?_ (fun p => ?_) u
  · exact isClosed_le (by fun_prop) (by fun_prop)
  · show ‖diag f (emb p)‖ ≤ C * ‖emb p‖
    rw [diag_emb hf]
    unfold emb
    rw [Completion.norm_coe, Completion.norm_coe]
    exact norma_diagL f C hC hC0 (pre p)

theorem limitada_mul {f g : ℤ → ℂ} (hf : Limitada f) (hg : Limitada g) : Limitada (f * g) := by
  obtain ⟨C, hC0, hC⟩ := limitada_cota hf
  obtain ⟨D, hD0, hD⟩ := limitada_cota hg
  exact ⟨C * D, fun k => by
    rw [Pi.mul_apply, norm_mul]
    exact mul_le_mul (hC k) (hD k) (norm_nonneg _) hC0⟩

theorem limitada_add {f g : ℤ → ℂ} (hf : Limitada f) (hg : Limitada g) : Limitada (f + g) := by
  obtain ⟨C, hC⟩ := hf
  obtain ⟨D, hD⟩ := hg
  exact ⟨C + D, fun k => (norm_add_le _ _).trans (add_le_add (hC k) (hD k))⟩

theorem limitada_const (c : ℂ) : Limitada (fun _ => c) := ⟨‖c‖, fun _ => le_rfl⟩

theorem limitada_star {f : ℤ → ℂ} (hf : Limitada f) : Limitada (fun k => star (f k)) := by
  obtain ⟨C, hC⟩ := hf
  exact ⟨C, fun k => by rw [norm_star]; exact hC k⟩

/-- ★★★ `f(N) g(N) = (fg)(N)`. -/
theorem diag_mul {f g : ℤ → ℂ} (hf : Limitada f) (hg : Limitada g) :
    diag f * diag g = diag (f * g) :=
  ext_vec fun m => by
    show diag f (diag g (vec m)) = diag (f * g) (vec m)
    rw [diag_vec hg, map_smul, diag_vec hf, diag_vec (limitada_mul hf hg), smul_smul,
      Pi.mul_apply, mul_comm]

theorem diag_add {f g : ℤ → ℂ} (hf : Limitada f) (hg : Limitada g) :
    diag f + diag g = diag (f + g) :=
  ext_vec fun m => by
    show diag f (vec m) + diag g (vec m) = diag (f + g) (vec m)
    rw [diag_vec hf, diag_vec hg, diag_vec (limitada_add hf hg), Pi.add_apply, add_smul]

/-- `c(N) = c·1`. -/
theorem diag_const (c : ℂ) : diag (fun _ => c) = c • (1 : HGNS →L[ℂ] HGNS) :=
  ext_vec fun m => by
    rw [diag_vec (limitada_const c)]
    rfl

theorem diag_um : diag (fun _ => (1 : ℂ)) = 1 := by
  rw [diag_const, one_smul]

/-- ★★★ `f(N)* = f̄(N)`. -/
theorem star_diag {f : ℤ → ℂ} (hf : Limitada f) :
    star (diag f) = diag (fun k => star (f k)) := by
  rw [ContinuousLinearMap.star_eq_adjoint, eq_comm, ContinuousLinearMap.eq_adjoint_iff]
  intro u w
  induction u, w using Completion.induction_on₂ with
  | hp => apply isClosed_eq <;> fun_prop
  | ih p q =>
    show ⟪diag (fun k => star (f k)) (emb p), emb q⟫_ℂ = ⟪emb p, diag f (emb q)⟫_ℂ
    rw [diag_emb (limitada_star hf), diag_emb hf, inner_emb, inner_emb, ipF_diagF]
    simp only [star_star]

/-- O produto interno passa o `f(N)` para o outro lado como `f̄(N)`. -/
theorem inner_diag {f : ℤ → ℂ} (hf : Limitada f) (u w : HGNS) :
    ⟪diag f u, w⟫_ℂ = ⟪u, diag (fun k => star (f k)) w⟫_ℂ := by
  rw [← star_diag hf, ContinuousLinearMap.star_eq_adjoint,
    ContinuousLinearMap.adjoint_inner_right]

/-! ## 3. O calibre é `2^{itN}` -/

/-- A função `k ↦ 2^{itk} = e^{itk ln 2}`. -/
noncomputable def calF (t : ℝ) (k : ℤ) : ℂ :=
  Complex.exp (((t * (k : ℝ) * Real.log 2 : ℝ) : ℂ) * Complex.I)

theorem limitada_calF (t : ℝ) : Limitada (calF t) :=
  ⟨1, fun _ => le_of_eq (Complex.norm_exp_ofReal_mul_I _)⟩

/-- ★★★ O CALIBRE É `2^{itN}`. -/
theorem U_eq_diag (t : ℝ) : U t = diag (calF t) :=
  ext_vec fun m => by
    rw [U_vec, diag_vec (limitada_calF t)]
    rfl

/-! ## 4. As projeções espectrais `P_k` -/

/-- O indicador de `{k}`. -/
noncomputable def ind (k : ℤ) (j : ℤ) : ℂ := if j = k then 1 else 0

theorem limitada_ind (k : ℤ) : Limitada (ind k) :=
  ⟨1, fun j => by unfold ind; split_ifs <;> simp⟩

/-- ★ A projeção espectral `P_k = 1_{{k}}(N)` sobre o autoespaço `H_k`. -/
noncomputable def P (k : ℤ) : HGNS →L[ℂ] HGNS := diag (ind k)

theorem P_vec (k : ℤ) (m : Mono) : P k (vec m) = if lag m = k then vec m else 0 := by
  rw [P, diag_vec (limitada_ind k), ind]
  split_ifs <;> simp

theorem P_vec_mesmo (m : Mono) : P (lag m) (vec m) = vec m := by
  rw [P_vec, if_pos rfl]

theorem P_idem (k : ℤ) : P k * P k = P k := by
  rw [P, diag_mul (limitada_ind k) (limitada_ind k)]
  congr 1
  funext j
  simp only [Pi.mul_apply, ind]
  split_ifs <;> simp

theorem P_ortogonal {j k : ℤ} (h : j ≠ k) : P j * P k = 0 := by
  rw [P, P, diag_mul (limitada_ind j) (limitada_ind k)]
  have e : ind j * ind k = fun _ => (0 : ℂ) := by
    funext i
    simp only [Pi.mul_apply, ind]
    split_ifs with h1 h2
    · exact absurd (h1.symm.trans h2) h
    all_goals simp
  rw [e, diag_const, zero_smul]

theorem star_P (k : ℤ) : star (P k) = P k := by
  rw [P, star_diag (limitada_ind k)]
  congr 1
  funext j
  simp only [ind]
  split_ifs <;> simp

theorem inner_P (k : ℤ) (u w : HGNS) : ⟪P k u, w⟫_ℂ = ⟪u, P k w⟫_ℂ := by
  rw [← star_P k, ContinuousLinearMap.star_eq_adjoint, ContinuousLinearMap.adjoint_inner_right,
    ← ContinuousLinearMap.star_eq_adjoint, star_P]

/-- ★★★ UM VETOR É DETERMINADO PELAS SUAS COMPONENTES `P_k u`. -/
theorem ext_componentes {u u' : HGNS} (h : ∀ k, P k u = P k u') : u = u' := by
  apply ext_vec_inner
  intro x
  rw [← P_vec_mesmo x, inner_P, inner_P, h]

/-- `P_k f(N) = f(k) P_k`. -/
theorem P_diag (k : ℤ) {f : ℤ → ℂ} (hf : Limitada f) : P k * diag f = f k • P k :=
  ext_vec fun m => by
    show P k (diag f (vec m)) = f k • P k (vec m)
    rw [diag_vec hf, map_smul, P_vec]
    split_ifs with h
    · rw [h]
    · simp

theorem P_diag_apply (k : ℤ) {f : ℤ → ℂ} (hf : Limitada f) (u : HGNS) :
    P k (diag f u) = f k • P k u := by
  have := congrArg (fun T : HGNS →L[ℂ] HGNS => T u) (P_diag k hf)
  exact this

/-- O autoespaço `H_k` não é nulo. -/
theorem P_nao_nulo (k : ℤ) : ∃ m : Mono, lag m = k ∧ vec m ≠ 0 ∧ P k (vec m) = vec m := by
  obtain ⟨m, hm⟩ := existe_lag k
  exact ⟨m, hm, vec_ne_zero m, by rw [← hm, P_vec_mesmo]⟩

/-! ## 5. O espectro de `f(N)` -/

theorem algebraMap_eq (c : ℂ) :
    algebraMap ℂ (HGNS →L[ℂ] HGNS) c = diag (fun _ => c) := by
  rw [Algebra.algebraMap_eq_smul_one, diag_const]

/-- Cada `f(k)` é autovalor de `f(N)`. -/
theorem autovalor {f : ℤ → ℂ} (hf : Limitada f) (k : ℤ) :
    ∃ ξ : HGNS, ξ ≠ 0 ∧ diag f ξ = f k • ξ := by
  obtain ⟨m, hm, hne, _⟩ := P_nao_nulo k
  exact ⟨vec m, hne, by rw [diag_vec hf, hm]⟩

theorem imagem_no_espectro {f : ℤ → ℂ} (hf : Limitada f) (k : ℤ) :
    f k ∈ spectrum ℂ (diag f) := by
  rw [spectrum.mem_iff]
  rintro ⟨w, hw⟩
  obtain ⟨ξ, hξ, he⟩ := autovalor hf k
  have h0 : w.val ξ = 0 := by
    rw [hw, sub_apply, Algebra.algebraMap_eq_smul_one, smul_apply, one_apply_eq_self, he,
      sub_self]
  apply hξ
  calc ξ = (w.inv * w.val) ξ := by rw [w.inv_val, one_apply_eq_self]
    _ = w.inv (w.val ξ) := rfl
    _ = 0 := by rw [h0, map_zero]

/-- ★★★★ Para `f` limitada, `σ(f(N)) = closure (f(ℤ))` [REAL]. -/
theorem o_espectro_de_f_de_N {f : ℤ → ℂ} (hf : Limitada f) :
    spectrum ℂ (diag f) = closure (Set.range f) := by
  apply le_antisymm
  · intro c hc
    by_contra hcl
    rw [Metric.mem_closure_iff] at hcl
    push Not at hcl
    obtain ⟨ε, hε, hδ⟩ := hcl
    have hd : ∀ k, ε ≤ ‖c - f k‖ := fun k => by
      rw [← dist_eq_norm]
      exact hδ (f k) ⟨k, rfl⟩
    have hne : ∀ k, c - f k ≠ 0 := fun k h => by
      have := hd k
      rw [h, norm_zero] at this
      linarith
    set g : ℤ → ℂ := fun k => (c - f k)⁻¹ with hg
    have hgl : Limitada g := ⟨ε⁻¹, fun k => by
      rw [hg, norm_inv]
      exact inv_anti₀ hε (hd k)⟩
    have hcf : Limitada (fun k => c - f k) := by
      obtain ⟨C, hC⟩ := hf
      exact ⟨‖c‖ + C, fun k => (norm_sub_le _ _).trans (add_le_add le_rfl (hC k))⟩
    have e1 : algebraMap ℂ (HGNS →L[ℂ] HGNS) c - diag f = diag (fun k => c - f k) := by
      rw [algebraMap_eq]
      exact ext_vec fun m => by
        rw [sub_apply, diag_vec (limitada_const c), diag_vec hf, diag_vec hcf, sub_smul]
    apply (spectrum.mem_iff.mp hc)
    rw [e1]
    refine ⟨⟨diag (fun k => c - f k), diag g, ?_, ?_⟩, rfl⟩
    · rw [diag_mul hcf hgl]
      convert diag_um using 2
      funext k
      simp only [Pi.mul_apply, hg]
      exact mul_inv_cancel₀ (hne k)
    · rw [diag_mul hgl hcf]
      convert diag_um using 2
      funext k
      simp only [Pi.mul_apply, hg]
      exact inv_mul_cancel₀ (hne k)
  · apply closure_minimal _ (spectrum.isClosed (𝕜 := ℂ) (diag f))
    rintro _ ⟨k, rfl⟩
    exact imagem_no_espectro hf k

end TGLExt.OCalculoDoCalibre
