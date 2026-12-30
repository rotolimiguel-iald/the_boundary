import Mathlib.Analysis.InnerProductSpace.Completion
import Mathlib.Topology.Algebra.LinearMapCompletion
import TGLExt.OEstadoKMSDeCuntz
import TGLExt.OFechoDeVonNeumann

/-!
# A representação GNS do estado KMS de Cuntz e o seu fecho de von Neumann

Aqui se constrói, sem axioma novo, o espaço de Hilbert da representação GNS do
estado KMS `ω(S_μ S_ν*) = [μ = ν]·2^{−|μ|}` (`OTipoIIIDeCuntz`, `OEstadoKMSDeCuntz`), as
isometrias de Cuntz nele, o vetor cíclico, e a álgebra de von Neumann que elas geram
(`OFechoDeVonNeumann`).

## O que se prova

1. O PRÉ-GNS: combinações finitas de monômios com `⟨x, y⟩ = ω(x* y)` (`gram`), forma hermitiana
   (`gram_simetrico`, pelo núcleo do `OEstadoKMSDeCuntz`) e positiva (`ipF_nonneg`, pela
   positividade `o_estado_kms_e_positivo`).
2. O ESPAÇO DE HILBERT `HGNS`: o completamento (Hilbert, completo) do pré-GNS.
3. AS ISOMETRIAS DE CUNTZ `S_b`: `S_b (μ, ν) = (bμ, ν)`, estendidas ao completamento;
   `S_b* S_c = [b = c]` (`cuntz_iso`) e `S₀S₀* + S₁S₁* = 1` (`cuntz_soma`): a representação é da
   álgebra de Cuntz `O₂`, não da de Toeplitz. O passo que fecha a soma é o vetor nulo
   `(∅, β) − (0, β0) − (1, β1)` (`vec_nulo`).
4. OS MONÔMIOS `S_μ S_ν*` agem como o produto do `OTipoIIIDeCuntz` (`opM_mul`), com adjunto
   `(S_μ S_ν*)* = S_ν S_μ*` (`star_opM`).
5. O ESTADO É VETORIAL E O VÁCUO É CÍCLICO: `⟨Ω, S_μ S_ν* Ω⟩ = ω(S_μ S_ν*)`
   (`o_estado_e_vetorial`) e o subespaço gerado por `S_μ S_ν* Ω` é denso (`o_vacuo_e_ciclico`).
6. A ⋆-ÁLGEBRA DE CUNTZ `algCuntz` (o gerado linear dos monômios) e o FECHO `M`, a álgebra de
   von Neumann gerada por `S₀, S₁`: `fecho algCuntz = M` (`o_fecho_da_algebra_de_cuntz`).

★★★★ `a_representacao_gns_de_cuntz` junta tudo.

## Parede

O fato de `M` ser fator e o grupo de calibre, com espectro pontual `{2ᵏ}`, estão em `OFatorDeCuntz`;
a ação do calibre nos autoespaços do operador modular está em `OTomitaDeCuntz`, e o invariante
`S(M)` de Connes segue [OPEN] (parede de `OTomitaDeCuntz`).
-/

set_option autoImplicit false
set_option linter.unusedSectionVars false

namespace TGLExt.OGNSDeCuntz

open TGLExt.OTipoIIIDeCuntz TGLExt.OEstadoKMSDeCuntz TGLExt.OFechoDeVonNeumann
open scoped InnerProductSpace ComplexOrder
open UniformSpace

/-! ## 1. O núcleo de Gram `ω(x* y)` -/

/-- `gram x y = ω(x* y)`, com `x = S_μ S_ν*` e `x* = S_ν S_μ*`. -/
noncomputable def gram (x y : Mono) : ℂ := ((estadoKMS (produto (x.2, x.1) y) : ℝ) : ℂ)

theorem nucleo_simetrico (x y : Mono) : nucleo x y = nucleo y x := by
  funext w
  unfold nucleo
  by_cases h : age x w = age y w ∧ age x w ≠ none
  · have h' : age y w = age x w ∧ age y w ≠ none := ⟨h.1.symm, fun e => h.2 (h.1.trans e)⟩
    rw [if_pos h, if_pos h']
  · have h' : ¬(age y w = age x w ∧ age y w ≠ none) :=
      fun h' => h ⟨h'.1.symm, fun e => h'.2 (h'.1.trans e)⟩
    rw [if_neg h, if_neg h']

theorem gram_simetrico (x y : Mono) : gram x y = gram y x := by
  unfold gram
  rw [kms_e_media x y (x.1.length + y.2.length + y.1.length + x.2.length) (by omega),
    kms_e_media y x (x.1.length + y.2.length + y.1.length + x.2.length) (by omega),
    nucleo_simetrico]

theorem gram_conj (x y : Mono) : starRingEnd ℂ (gram x y) = gram x y := Complex.conj_ofReal _

/-- A forma `⟨c, d⟩ = Σ c̄ₓ d_y ω(x* y)`. -/
noncomputable def ipF (c d : Mono →₀ ℂ) : ℂ :=
  c.sum fun x a => d.sum fun y b => star a * b * gram x y

theorem soma_fin (s : Finset Mono) (G : Mono → ℂ) :
    ∑ x ∈ s, G x = ∑ i : Fin s.card, G (s.equivFin.symm i) := by
  rw [← Finset.sum_coe_sort s G]
  exact (Equiv.sum_comp s.equivFin.symm (fun x : s => G x)).symm

/-- A forma é positiva: é a positividade do estado KMS. -/
theorem ipF_nonneg (c : Mono →₀ ℂ) : 0 ≤ ipF c c := by
  have h := o_estado_kms_e_positivo
    (fun i : Fin c.support.card => (c.support.equivFin.symm i : Mono))
    (fun i => c (c.support.equivFin.symm i))
  have e : ipF c c = ∑ x ∈ c.support, ∑ y ∈ c.support, star (c x) * c y * gram x y := rfl
  have e2 : ∑ x ∈ c.support, ∑ y ∈ c.support, star (c x) * c y * gram x y =
      ∑ i : Fin c.support.card, ∑ j : Fin c.support.card,
        star (c (c.support.equivFin.symm i)) * c (c.support.equivFin.symm j) *
          gram (c.support.equivFin.symm i) (c.support.equivFin.symm j) := by
    rw [soma_fin]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [soma_fin]
  rw [e, e2]
  exact h

theorem ipF_add_left (c c' d : Mono →₀ ℂ) : ipF (c + c') d = ipF c d + ipF c' d := by
  unfold ipF
  apply Finsupp.sum_add_index'
  · intro x
    simp
  · intro x a1 a2
    simp only [star_add, add_mul, Finsupp.sum_add]

theorem ipF_smul_left (r : ℂ) (c d : Mono →₀ ℂ) : ipF (r • c) d = star r * ipF c d := by
  unfold ipF
  rw [Finsupp.sum_smul_index']
  · simp only [Finsupp.sum, Finset.mul_sum, smul_eq_mul, star_mul']
    refine Finset.sum_congr rfl fun x _ => Finset.sum_congr rfl fun y _ => ?_
    ring
  · intro x
    simp

theorem ipF_conj (c d : Mono →₀ ℂ) : starRingEnd ℂ (ipF d c) = ipF c d := by
  simp only [ipF, Finsupp.sum, map_sum, map_mul, gram_conj]
  conv_lhs => rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun x _ => Finset.sum_congr rfl fun y _ => ?_
  rw [gram_simetrico y x]
  simp only [starRingEnd_apply, star_star]
  ring

/-! ## 2. O pré-GNS e o espaço de Hilbert -/

/-- O pré-GNS: combinações finitas de monômios `S_μ S_ν*`. -/
def PreGNS : Type := Mono →₀ ℂ

noncomputable instance : AddCommGroup PreGNS := inferInstanceAs (AddCommGroup (Mono →₀ ℂ))
noncomputable instance : Module ℂ PreGNS := inferInstanceAs (Module ℂ (Mono →₀ ℂ))

/-- O produto interno semidefinido do pré-GNS. -/
noncomputable abbrev nucleoGNS : PreInnerProductSpace.Core ℂ PreGNS where
  inner c d := ipF c d
  conj_inner_symm c d := ipF_conj c d
  re_inner_nonneg c := (RCLike.nonneg_iff.mp (ipF_nonneg c)).1
  add_left c c' d := ipF_add_left c c' d
  smul_left c d r := by
    show ipF (r • c) d = starRingEnd ℂ r * ipF c d
    rw [starRingEnd_apply]
    exact ipF_smul_left r c d

noncomputable instance : SeminormedAddCommGroup PreGNS :=
  InnerProductSpace.Core.toSeminormedAddCommGroup (c := nucleoGNS)
noncomputable instance : InnerProductSpace ℂ PreGNS := InnerProductSpace.ofCore nucleoGNS

/-- ★ O ESPAÇO DE HILBERT DA REPRESENTAÇÃO GNS do estado KMS. -/
abbrev HGNS : Type := Completion PreGNS

/-- Vista de uma combinação finita no pré-GNS. -/
def pre (p : Mono →₀ ℂ) : PreGNS := p

/-- A imagem de uma combinação finita no espaço de Hilbert. -/
noncomputable def emb (p : Mono →₀ ℂ) : HGNS := ((pre p : PreGNS) : HGNS)

/-- O vetor do monômio `x`. -/
noncomputable def vec (x : Mono) : HGNS := emb (Finsupp.single x 1)

theorem inner_emb (p q : Mono →₀ ℂ) : ⟪emb p, emb q⟫_ℂ = ipF p q :=
  Completion.inner_coe (pre p) (pre q)

theorem emb_add (p q : Mono →₀ ℂ) : emb (p + q) = emb p + emb q :=
  Completion.coe_add (pre p) (pre q)

theorem emb_smul (a : ℂ) (p : Mono →₀ ℂ) : emb (a • p) = a • emb p :=
  Completion.coe_smul a (pre p)

theorem emb_zero : emb 0 = 0 :=
  Completion.coe_zero

theorem emb_eq_soma (p : Mono →₀ ℂ) : emb p = p.sum fun x a => a • vec x := by
  induction p using Finsupp.induction_linear with
  | zero => rw [emb_zero, Finsupp.sum_zero_index]
  | add f g hf hg =>
    rw [emb_add, hf, hg, Finsupp.sum_add_index']
    · intro x
      exact zero_smul ℂ _
    · intro x a1 a2
      exact add_smul _ _ _
  | single x a =>
    rw [Finsupp.sum_single_index]
    · rw [vec, ← emb_smul, Finsupp.smul_single_one]
    · exact zero_smul ℂ _

/-- Densidade: uma propriedade fechada que vale nas combinações finitas vale em tudo. -/
theorem denso (P : HGNS → Prop) (hP : IsClosed {u | P u}) (h : ∀ p, P (emb p)) (u : HGNS) :
    P u := by
  induction u using Completion.induction_on with
  | hp => exact hP
  | ih p => exact h p

/-- Dois operadores iguais nos monômios são iguais. -/
theorem ext_vec {T U : HGNS →L[ℂ] HGNS} (h : ∀ x, T (vec x) = U (vec x)) : T = U := by
  ext u
  refine denso (fun u => T u = U u) (isClosed_eq T.continuous U.continuous) (fun p => ?_) u
  rw [emb_eq_soma]
  simp only [Finsupp.sum, map_sum, map_smul, h]

/-- Dois vetores com os mesmos produtos com os monômios são iguais. -/
theorem ext_inner_vec {u u' : HGNS} (h : ∀ x, ⟪u, vec x⟫_ℂ = ⟪u', vec x⟫_ℂ) : u = u' := by
  apply ext_inner_right ℂ
  intro w
  refine denso (fun w => ⟪u, w⟫_ℂ = ⟪u', w⟫_ℂ) (isClosed_eq (by fun_prop) (by fun_prop))
    (fun p => ?_) w
  rw [emb_eq_soma]
  simp only [Finsupp.sum, inner_sum, inner_smul_right, h]

theorem ipF_single (x y : Mono) (a b : ℂ) :
    ipF (Finsupp.single x a) (Finsupp.single y b) = star a * b * gram x y := by
  unfold ipF
  rw [Finsupp.sum_single_index, Finsupp.sum_single_index]
  all_goals simp

theorem inner_vec (x y : Mono) : ⟪vec x, vec y⟫_ℂ = gram x y := by
  rw [vec, vec, inner_emb, ipF_single, star_one, one_mul, one_mul]

/-! ## 3. As isometrias de Cuntz -/

theorem ipF_mapDomain (f g : Mono → Mono) (c d : Mono →₀ ℂ) :
    ipF (Finsupp.mapDomain f c) (Finsupp.mapDomain g d) =
      c.sum fun x a => d.sum fun y b => star a * b * gram (f x) (g y) := by
  unfold ipF
  rw [Finsupp.sum_mapDomain_index]
  · refine Finsupp.sum_congr fun x _ => ?_
    rw [Finsupp.sum_mapDomain_index]
    · intro y
      simp
    · intro y b1 b2
      simp only [mul_add, add_mul]
  · intro x
    simp
  · intro x a1 a2
    simp only [star_add, add_mul, Finsupp.sum_add]

theorem produto_cons (μ ν α β : List Bool) (b c : Bool) :
    produto (μ, b :: ν) (c :: α, β) = if b = c then produto (μ, ν) (α, β) else none := by
  by_cases h : b = c
  · subst h
    simp [produto, contr]
  · simp [produto, contr, h]

theorem gram_esq (x1 x2 y1 y2 : List Bool) (b c : Bool) :
    gram (b :: x1, x2) (c :: y1, y2) = if b = c then gram (x1, x2) (y1, y2) else 0 := by
  simp only [gram]
  rw [produto_cons]
  by_cases h : b = c
  · rw [if_pos h, if_pos h]
  · rw [if_neg h, if_neg h]
    simp [estadoKMS]

/-- `S_b` nas combinações finitas: `(μ, ν) ↦ (bμ, ν)`. -/
noncomputable def esqF (b : Bool) : (Mono →₀ ℂ) →ₗ[ℂ] (Mono →₀ ℂ) :=
  Finsupp.lmapDomain ℂ ℂ (fun x : Mono => ((b :: x.1, x.2) : Mono))

theorem ipF_esq (b c : Bool) (p q : Mono →₀ ℂ) :
    ipF (esqF b p) (esqF c q) = if b = c then ipF p q else 0 := by
  simp only [esqF, Finsupp.lmapDomain_apply]
  rw [ipF_mapDomain]
  by_cases h : b = c
  · subst h
    simp [gram_esq, ipF]
  · simp [gram_esq, h]

/-- A identificação das combinações finitas com o pré-GNS. -/
noncomputable def toPre : (Mono →₀ ℂ) ≃ₗ[ℂ] PreGNS := LinearEquiv.refl ℂ _

noncomputable def esqL (b : Bool) : PreGNS →ₗ[ℂ] PreGNS :=
  toPre.toLinearMap ∘ₗ esqF b ∘ₗ toPre.symm.toLinearMap

theorem norm_esq (b : Bool) (p : PreGNS) : ‖esqL b p‖ = ‖p‖ := by
  have h : ⟪esqL b p, esqL b p⟫_ℂ = ⟪p, p⟫_ℂ := by
    show ipF (esqF b p) (esqF b p) = ipF p p
    rw [ipF_esq, if_pos rfl]
  rw [norm_eq_sqrt_re_inner (𝕜 := ℂ), norm_eq_sqrt_re_inner (𝕜 := ℂ), h]

noncomputable def esqC (b : Bool) : PreGNS →L[ℂ] PreGNS :=
  (esqL b).mkContinuous 1 (fun p => le_of_eq (by rw [norm_esq, one_mul]))

/-- ★ A ISOMETRIA DE CUNTZ `S_b` no espaço de Hilbert. -/
noncomputable def S (b : Bool) : HGNS →L[ℂ] HGNS := (esqC b).completion

theorem S_emb (b : Bool) (p : Mono →₀ ℂ) : S b (emb p) = emb (esqF b p) := by
  unfold S emb
  rw [ContinuousLinearMap.completion_apply_coe]
  rfl

theorem S_vec (c : Bool) (α β : List Bool) : S c (vec (α, β)) = vec (c :: α, β) := by
  rw [vec, S_emb, vec]
  congr 1
  simp [esqF, Finsupp.lmapDomain_apply, Finsupp.mapDomain_single]

theorem inner_S (b c : Bool) (u w : HGNS) :
    ⟪S b u, S c w⟫_ℂ = if b = c then ⟪u, w⟫_ℂ else 0 := by
  induction u, w using Completion.induction_on₂ with
  | hp =>
    by_cases h : b = c
    · simp only [if_pos h]
      apply isClosed_eq <;> fun_prop
    · simp only [if_neg h]
      apply isClosed_eq <;> fun_prop
  | ih p q =>
    show ⟪S b (emb p), S c (emb q)⟫_ℂ = if b = c then ⟪emb p, emb q⟫_ℂ else 0
    rw [S_emb, S_emb, inner_emb, inner_emb, ipF_esq]

/-- ★★★ `S_b* S_c = [b = c]`. -/
theorem cuntz_iso (b c : Bool) : star (S b) * S c = if b = c then 1 else 0 := by
  ext u
  apply ext_inner_left ℂ
  intro w
  rw [ContinuousLinearMap.star_eq_adjoint]
  show ⟪w, ContinuousLinearMap.adjoint (S b) (S c u)⟫_ℂ =
    ⟪w, (if b = c then (1 : HGNS →L[ℂ] HGNS) else 0) u⟫_ℂ
  rw [ContinuousLinearMap.adjoint_inner_right, inner_S]
  by_cases h : b = c
  · rw [if_pos h, if_pos h]
    rfl
  · rw [if_neg h, if_neg h]
    simp

/-- A soma `S₀S₀* + S₁S₁*`. -/
noncomputable def P : HGNS →L[ℂ] HGNS := S false * star (S false) + S true * star (S true)

theorem P_S (c : Bool) : P * S c = S c := by
  unfold P
  rw [add_mul, mul_assoc, mul_assoc, cuntz_iso, cuntz_iso]
  cases c <;> simp

theorem P_S_apply (c : Bool) (v : HGNS) : P (S c v) = S c v := by
  show (P * S c) v = S c v
  rw [P_S]

theorem pot_cons (n : ℕ) : (2 : ℝ) ^ (-((n + 1 : ℕ) : ℤ)) = (2 : ℝ) ^ (-(n : ℤ)) / 2 := by
  rw [zpow_neg, zpow_neg, zpow_natCast, zpow_natCast, pow_succ, mul_inv, div_eq_mul_inv]

theorem kms_diag (μ : List Bool) : estadoKMS (some (μ, μ)) = (2 : ℝ) ^ (-(μ.length : ℤ)) := by
  simp [estadoKMS]

theorem kms_snoc (β : List Bool) (b : Bool) :
    estadoKMS (some (β ++ [b], β ++ [b])) = (2 : ℝ) ^ (-(β.length : ℤ)) / 2 := by
  rw [kms_diag, List.length_append, List.length_singleton, pot_cons]

theorem g_aa (β : List Bool) : gram ([], β) ([], β) = (((2 : ℝ) ^ (-(β.length : ℤ)) : ℝ) : ℂ) := by
  simp only [gram]
  rw [show produto (β, []) ([], β) = some (β, β) by simp [produto, contr], kms_diag]

theorem g_ap (β : List Bool) (b : Bool) :
    gram ([], β) ([b], β ++ [b]) = (((2 : ℝ) ^ (-(β.length : ℤ)) / 2 : ℝ) : ℂ) := by
  simp only [gram]
  rw [show produto (β, []) ([b], β ++ [b]) = some (β ++ [b], β ++ [b]) by simp [produto, contr],
    kms_snoc]

theorem g_pa (β : List Bool) (b : Bool) :
    gram ([b], β ++ [b]) ([], β) = (((2 : ℝ) ^ (-(β.length : ℤ)) / 2 : ℝ) : ℂ) := by
  simp only [gram]
  rw [show produto (β ++ [b], [b]) ([], β) = some (β ++ [b], β ++ [b]) by simp [produto, contr],
    kms_snoc]

theorem g_pp (β : List Bool) (b : Bool) :
    gram ([b], β ++ [b]) ([b], β ++ [b]) = (((2 : ℝ) ^ (-(β.length : ℤ)) / 2 : ℝ) : ℂ) := by
  simp only [gram]
  rw [show produto (β ++ [b], [b]) ([b], β ++ [b]) = some (β ++ [b], β ++ [b]) by
    simp [produto, contr], kms_snoc]

theorem g_pq (β : List Bool) {b c : Bool} (h : b ≠ c) :
    gram ([b], β ++ [b]) ([c], β ++ [c]) = 0 := by
  simp only [gram]
  rw [show produto (β ++ [b], [b]) ([c], β ++ [c]) = none by simp [produto, contr, h]]
  simp [estadoKMS]

/-- ★★★ O VETOR NULO: `(∅, β) = (0, β0) + (1, β1)` no espaço de Hilbert. -/
theorem vec_nulo (β : List Bool) :
    vec ([], β) = vec ([false], β ++ [false]) + vec ([true], β ++ [true]) := by
  rw [← sub_eq_zero, ← inner_self_eq_zero (𝕜 := ℂ)]
  simp only [inner_sub_left, inner_sub_right, inner_add_left, inner_add_right, inner_vec,
    g_aa, g_ap, g_pa, g_pp, g_pq β (show false ≠ true by decide),
    g_pq β (show true ≠ false by decide)]
  push_cast
  ring

theorem P_vec (x : Mono) : P (vec x) = vec x := by
  obtain ⟨μ, β⟩ := x
  cases μ with
  | nil =>
    rw [vec_nulo, map_add, ← S_vec false [] (β ++ [false]), ← S_vec true [] (β ++ [true]),
      P_S_apply, P_S_apply]
  | cons c α =>
    rw [← S_vec c α β, P_S_apply]

/-- ★★★ `S₀S₀* + S₁S₁* = 1`. -/
theorem cuntz_soma : S false * star (S false) + S true * star (S true) = 1 :=
  ext_vec fun x => P_vec x

/-! ## 4. Os monômios `S_μ S_ν*` -/

/-- `S_μ = S_{μ₁} ⋯ S_{μₖ}`. -/
noncomputable def Sw : List Bool → (HGNS →L[ℂ] HGNS)
  | [] => 1
  | b :: μ => S b * Sw μ

theorem Sw_append (μ ν : List Bool) : Sw (μ ++ ν) = Sw μ * Sw ν := by
  induction μ with
  | nil => simp [Sw]
  | cons b μ ih => simp [Sw, ih, mul_assoc]

theorem Sw_vec (μ α β : List Bool) : Sw μ (vec (α, β)) = vec (μ ++ α, β) := by
  induction μ with
  | nil => simp [Sw]
  | cons b μ ih =>
    show S b (Sw μ (vec (α, β))) = vec ((b :: μ) ++ α, β)
    simp only [ih, S_vec, List.cons_append]

theorem gram_snoc (β y1 y2 : List Bool) (b : Bool) :
    gram ([], β) (b :: y1, y2) = gram ([], β ++ [b]) (y1, y2) := by
  simp [gram, produto, contr]

theorem star_S_vec (b : Bool) (β : List Bool) : star (S b) (vec ([], β)) = vec ([], β ++ [b]) := by
  apply ext_inner_vec
  rintro ⟨y1, y2⟩
  rw [ContinuousLinearMap.star_eq_adjoint, ContinuousLinearMap.adjoint_inner_left, S_vec,
    inner_vec, inner_vec, gram_snoc]

theorem star_Sw_vec (ν β : List Bool) : star (Sw ν) (vec ([], β)) = vec ([], β ++ ν) := by
  induction ν generalizing β with
  | nil => simp [Sw]
  | cons b ν ih =>
    show (star (S b * Sw ν)) (vec ([], β)) = vec ([], β ++ b :: ν)
    rw [star_mul]
    show star (Sw ν) (star (S b) (vec ([], β))) = _
    rw [star_S_vec, ih]
    simp

/-- O operador do monômio `(μ, ν)`: `S_μ S_ν*`. -/
noncomputable def opM (m : Mono) : HGNS →L[ℂ] HGNS := Sw m.1 * star (Sw m.2)

/-- O operador de `Option Mono` (o zero para `none`). -/
noncomputable def opO : Option Mono → (HGNS →L[ℂ] HGNS)
  | some m => opM m
  | none => 0

/-- O operador de `contr`: `S_t`, `S_t*` ou `0`. -/
noncomputable def opC : Option (List Bool ⊕ List Bool) → (HGNS →L[ℂ] HGNS)
  | some (Sum.inl t) => Sw t
  | some (Sum.inr t) => star (Sw t)
  | none => 0

theorem star_Sw_mul_Sw (ν α : List Bool) : star (Sw ν) * Sw α = opC (contr ν α) := by
  induction ν generalizing α with
  | nil => simp [Sw, contr, opC]
  | cons b ν ih =>
    cases α with
    | nil => simp [Sw, contr, opC]
    | cons c α =>
      have hc : star (S b) * S c = if b = c then 1 else 0 := cuntz_iso b c
      calc star (Sw (b :: ν)) * Sw (c :: α) = star (Sw ν) * (star (S b) * S c) * Sw α := by
            simp only [Sw, star_mul, mul_assoc]
        _ = opC (contr (b :: ν) (c :: α)) := by
            rw [hc]
            by_cases h : b = c
            · rw [if_pos h, mul_one, ih]
              simp [contr, h]
            · rw [if_neg h, mul_zero, zero_mul]
              simp [contr, h, opC]

/-- ★★★ OS MONÔMIOS MULTIPLICAM COMO O PRODUTO DE CUNTZ: `opM x * opM y = op(x·y)`. -/
theorem opM_mul (x y : Mono) : opM x * opM y = opO (produto x y) := by
  obtain ⟨μ, ν⟩ := x
  obtain ⟨α, β⟩ := y
  have e : opM (μ, ν) * opM (α, β) = Sw μ * (star (Sw ν) * Sw α) * star (Sw β) := by
    simp only [opM, mul_assoc]
  rw [e, star_Sw_mul_Sw]
  rcases h : contr ν α with _ | (t | t)
  · rw [produto_de_none h]
    simp [opC, opO]
  · rw [produto_de_inl h]
    show Sw μ * Sw t * star (Sw β) = Sw (μ ++ t) * star (Sw β)
    rw [Sw_append]
  · rw [produto_de_inr h]
    show Sw μ * star (Sw t) * star (Sw β) = Sw μ * star (Sw (β ++ t))
    rw [Sw_append, star_mul, mul_assoc]

theorem star_opM (m : Mono) : star (opM m) = opM (m.2, m.1) := by
  simp only [opM, star_mul, star_star]

theorem opM_um : opM ([], []) = 1 := by
  simp [opM, Sw]

theorem opM_S (b : Bool) : opM ([b], []) = S b := by
  simp [opM, Sw]

/-! ## 5. O vácuo: estado vetorial e cíclico -/

/-- O vetor cíclico `Ω`, imagem de `1 = S_∅ S_∅*`. -/
noncomputable def vacuo : HGNS := vec ([], [])

theorem opM_vacuo (m : Mono) : opM m vacuo = vec m := by
  obtain ⟨μ, ν⟩ := m
  show Sw μ (star (Sw ν) (vec ([], []))) = vec (μ, ν)
  rw [star_Sw_vec, List.nil_append, Sw_vec, List.append_nil]

theorem inner_vacuo_vec (m : Mono) : ⟪vacuo, vec m⟫_ℂ = ((estadoKMS (some m) : ℝ) : ℂ) := by
  rw [vacuo, inner_vec]
  simp only [gram]
  rw [produto_um_esq]

/-- ★★★ O ESTADO É VETORIAL: `⟨Ω, op(o) Ω⟩ = ω(o)`. -/
theorem o_estado_e_vetorial (o : Option Mono) :
    ⟪vacuo, opO o vacuo⟫_ℂ = ((estadoKMS o : ℝ) : ℂ) := by
  rcases o with _ | m
  · simp [opO, estadoKMS]
  · show ⟪vacuo, opM m vacuo⟫_ℂ = _
    rw [opM_vacuo, inner_vacuo_vec]

theorem estado_do_produto (x y : Mono) :
    ⟪vacuo, opM x (opM y vacuo)⟫_ℂ = ((estadoKMS (produto x y) : ℝ) : ℂ) := by
  show ⟪vacuo, (opM x * opM y) vacuo⟫_ℂ = _
  rw [opM_mul, o_estado_e_vetorial]

/-- ★★★ O VÁCUO É CÍCLICO: os vetores `S_μ S_ν* Ω` geram um subespaço denso. -/
theorem o_vacuo_e_ciclico :
    Dense (Submodule.span ℂ (Set.range fun m : Mono => opM m vacuo) : Set HGNS) := by
  have hd : DenseRange ((↑) : PreGNS → HGNS) := Completion.denseRange_coe
  refine Dense.mono ?_ hd
  rintro _ ⟨p, rfl⟩
  rw [SetLike.mem_coe]
  show emb p ∈ _
  rw [emb_eq_soma, Finsupp.sum]
  exact Submodule.sum_mem _ fun x _ =>
    Submodule.smul_mem _ _ (Submodule.subset_span ⟨x, opM_vacuo x⟩)

/-! ## 6. A ⋆-álgebra de Cuntz e o seu fecho de von Neumann -/

/-- A ⋆-álgebra gerada pelos monômios `S_μ S_ν*`. -/
noncomputable def algCuntz : StarSubalgebra ℂ (HGNS →L[ℂ] HGNS) where
  carrier := (Submodule.span ℂ (Set.range opM) : Set (HGNS →L[ℂ] HGNS))
  mul_mem' {a b} ha hb := by
    show a * b ∈ Submodule.span ℂ (Set.range opM)
    have h := Submodule.mul_mem_mul (M := Submodule.span ℂ (Set.range opM))
      (N := Submodule.span ℂ (Set.range opM)) ha hb
    rw [Submodule.span_mul_span] at h
    refine Submodule.span_le.mpr ?_ h
    rintro _ ⟨_, ⟨x, rfl⟩, _, ⟨y, rfl⟩, rfl⟩
    show opM x * opM y ∈ Submodule.span ℂ (Set.range opM)
    rw [opM_mul]
    cases produto x y with
    | none => exact Submodule.zero_mem _
    | some m => exact Submodule.subset_span ⟨m, rfl⟩
  one_mem' := Submodule.subset_span ⟨([], []), opM_um⟩
  add_mem' {a b} ha hb := Submodule.add_mem (Submodule.span ℂ (Set.range opM)) ha hb
  zero_mem' := Submodule.zero_mem (Submodule.span ℂ (Set.range opM))
  algebraMap_mem' r := by
    rw [Algebra.algebraMap_eq_smul_one]
    exact Submodule.smul_mem (Submodule.span ℂ (Set.range opM)) r
      (Submodule.subset_span ⟨([], []), opM_um⟩)
  star_mem' {a} ha := by
    have ha' : a ∈ Submodule.span ℂ (Set.range opM) := ha
    clear ha
    show star a ∈ Submodule.span ℂ (Set.range opM)
    induction ha' using Submodule.span_induction with
    | mem x hx =>
      obtain ⟨m, rfl⟩ := hx
      rw [star_opM]
      exact Submodule.subset_span ⟨_, rfl⟩
    | zero => rw [star_zero]; exact Submodule.zero_mem _
    | add x y _ _ hx hy => rw [star_add]; exact Submodule.add_mem _ hx hy
    | smul c x _ hx => rw [star_smul]; exact Submodule.smul_mem _ _ hx

theorem opM_mem_alg (m : Mono) : opM m ∈ algCuntz := Submodule.subset_span ⟨m, rfl⟩

/-- `M`: a álgebra de von Neumann gerada pelas isometrias de Cuntz. -/
noncomputable def M : VonNeumannAlgebra HGNS := fecho ({S false, S true} : Set (HGNS →L[ℂ] HGNS))

theorem S_mem (b : Bool) : S b ∈ M := by
  have h : S b ∈ ({S false, S true} : Set (HGNS →L[ℂ] HGNS)) := by cases b <;> simp
  exact subset_fecho _ h

theorem Sw_mem (μ : List Bool) : Sw μ ∈ M := by
  induction μ with
  | nil => exact one_mem _
  | cons b μ ih => exact mul_mem (S_mem b) ih

theorem opM_mem (m : Mono) : opM m ∈ M := mul_mem (Sw_mem _) (star_mem (Sw_mem _))

theorem alg_le_M {a : HGNS →L[ℂ] HGNS} (ha : a ∈ algCuntz) : a ∈ M := by
  have ha' : a ∈ Submodule.span ℂ (Set.range opM) := ha
  clear ha
  induction ha' using Submodule.span_induction with
  | mem x hx =>
    obtain ⟨m, rfl⟩ := hx
    exact opM_mem m
  | zero => exact zero_mem _
  | add x y _ _ hx hy => exact add_mem hx hy
  | smul c x _ hx => exact M.toStarSubalgebra.smul_mem hx c

/-- ★★★ O fecho da ⋆-álgebra de Cuntz é `M`. -/
theorem o_fecho_da_algebra_de_cuntz :
    fecho (algCuntz : Set (HGNS →L[ℂ] HGNS)) = M := by
  apply le_antisymm
  · exact fecho_minimo _ M fun a ha => alg_le_M ha
  · apply fecho_minimo
    intro a ha
    apply subset_fecho
    rcases ha with rfl | rfl
    · rw [← opM_S]
      exact opM_mem_alg _
    · rw [← opM_S]
      exact opM_mem_alg _

/-- ★★★★ A REPRESENTAÇÃO GNS DE CUNTZ: no espaço de Hilbert `HGNS`, `S₀, S₁` são isometrias de
    Cuntz (`S_b* S_c = [b = c]`, `S₀S₀* + S₁S₁* = 1`), o estado KMS é o estado vetorial do
    vácuo, o vácuo é cíclico, e `M`, o fecho de von Neumann de `{S₀, S₁}`, é o fecho da
    ⋆-álgebra de Cuntz. -/
theorem a_representacao_gns_de_cuntz :
    (∀ b c : Bool, star (S b) * S c = if b = c then 1 else 0) ∧
    S false * star (S false) + S true * star (S true) = 1 ∧
    (∀ o : Option Mono, ⟪vacuo, opO o vacuo⟫_ℂ = ((estadoKMS o : ℝ) : ℂ)) ∧
    (∀ x y : Mono, opM x * opM y = opO (produto x y)) ∧
    Dense (Submodule.span ℂ (Set.range fun m : Mono => opM m vacuo) : Set HGNS) ∧
    fecho (algCuntz : Set (HGNS →L[ℂ] HGNS)) = M :=
  ⟨cuntz_iso, cuntz_soma, o_estado_e_vetorial, opM_mul, o_vacuo_e_ciclico,
    o_fecho_da_algebra_de_cuntz⟩

end TGLExt.OGNSDeCuntz
