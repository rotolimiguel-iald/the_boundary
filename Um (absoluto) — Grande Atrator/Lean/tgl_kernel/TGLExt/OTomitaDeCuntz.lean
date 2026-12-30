import TGLExt.OConjugacaoModularDeCuntz

/-!
# O operador de Tomita na GNS de Cuntz: `S̄ = J Δ^{1/2}`, `U_{−t}` nos autoespaços de `Δ`,
# `Sp(Δ) = {0} ∪ {2ᵏ}` e `λ = 1/2`

Com o vácuo
separador (`OVacuoSeparadorDeCuntz`), o cálculo funcional do calibre (`OCalculoDoCalibre`) e a
conjugação `J` (`OConjugacaoModularDeCuntz`), aqui se monta o operador modular do par `(M, Ω)`
SEM o teorema espectral ilimitado: `Δ` é dado pela sua transformada limitada

  `T = (1 + Δ)^{−1/2} = t(N)`,  `B = Δ^{1/2}(1 + Δ)^{−1/2} = b(N)`,
  `t_k = (1 + 2^{−k})^{−1/2}`,  `b_k = 2^{−k/2} t_k`,  `t² + b² = 1`,

e o gráfico de `Δ^{1/2}` é `{(Tη, Bη) : η ∈ H}`. É a forma de von Neumann de dar um operador
autoadjunto positivo ilimitado por dois operadores limitados que comutam.

## O que se prova

1. ★★★★ O FECHO DO OPERADOR DE TOMITA (`o_fecho_do_operador_de_tomita`): o fecho do gráfico de
   `S : xΩ ↦ x*Ω` (`x` na ⋆-álgebra de Cuntz) é exatamente o gráfico de `J Δ^{1/2}`,
   `{(Tη, J Bη)}`, isto é, `S̄ = J Δ^{1/2}`, com `J` e o gráfico de `Δ^{1/2}` explícitos [REAL]; a
   unicidade da decomposição polar é [KNOWN] e não é tipada aqui.
2. ★★★★ O MESMO VALE COM `x ∈ M` (`o_operador_de_tomita_de_M`): para todo `x` no fecho de von
   Neumann, `(xΩ, x*Ω)` está no gráfico de `J Δ^{1/2}`; o fecho do operador de Tomita de
   `(M, Ω)` é o mesmo. Usa o bicomutante (aproximação fraca) e a identidade de componentes
   `P_{−k}(x*Ω) = J(2^{−k/2} P_k xΩ)`.
3. ★★★★ O GRUPO MODULAR É O CALIBRE (`o_grupo_modular_e_o_calibre`): os autoespaços `H_k` do
   calibre são autoespaços de `Δ` com autovalor `2^{−k}`, e `U_{−t} ξ = (2^{−k})^{it} ξ` neles
   [REAL]; lê-se `Δ^{it} = U_{−t}` (`Δ^{it}` não é definido à parte). E `U_{−t}` é o ÚNICO operador limitado com essa ação
   (`o_grupo_modular_e_unico`). `Δ^{1/2}` é simétrico e positivo no gráfico.
4. ★★★★ O ESPECTRO MODULAR (`o_espectro_modular_de_cuntz`): com `Sp(Δ)` definido pelo resolvente
   `(1 + Δ)^{−1} = T²` (`espectroModular`), `Sp(Δ) = {0} ∪ {2ᵏ : k ∈ ℤ}` [REAL]; a equivalência com o
   espectro de `Δ` como operador ilimitado é [KNOWN].
5. ★★★★ `λ = 1/2` (`o_lambda_e_meio`): o único `0 < q < 1` com `Sp(Δ) ∖ {0} = {qᵏ}` é `1/2`.

## Parede

O invariante de Connes `S(M) = ⋂_φ Sp(Δ_φ)` percorre TODOS os estados normais fiéis `φ` de `M`; o
operador de Tomita é tipado aqui para `ω`, cujo `Δ_ω` o calibre diagonaliza. A igualdade
`S(M) = Sp(Δ_ω)`, que usa o cociclo de Radon–Nikodym `(Dφ : Dω)_t` e a fatorialidade do
centralizador, é [KNOWN: Connes, 1973, cap. 3]. `HipoteseDeConnes S` é a igualdade
`S = espectroModular` para um conjunto `S`; o invariante `S(M)`, o tipo III_½ de `M` e a igualdade
`J M J = M′` não são tipados aqui [OPEN]. Em `OCentralizadorDeCuntz`, o centralizador de `ω` é um
fator e o espectro de Connes é `Γ(σ^ω) = ℤ·ln 2` [REAL], e a igualdade se reduz ao teorema geral
de Connes, que liga `S(M)` a `Γ` em todo fator de tipo III (`HipoteseDeConnesGeral`) [KNOWN].
-/

set_option autoImplicit false
set_option linter.unusedSectionVars false

namespace TGLExt.OTomitaDeCuntz

open TGLExt.OTipoIIIDeCuntz TGLExt.OFechoDeVonNeumann
open TGLExt.OEstadoKMSDeCuntz hiding diag
open TGLExt.OGNSDeCuntz hiding P
open TGLExt.OFatorDeCuntz TGLExt.OCalculoDoCalibre
open TGLExt.OVacuoSeparadorDeCuntz TGLExt.OConjugacaoModularDeCuntz
open scoped InnerProductSpace ComplexOrder
open UniformSpace

/-! ## 1. Os autovalores e a transformada limitada -/

/-- `d_k = 2^{−k/2}`: o autovalor de `Δ^{1/2}` no autoespaço `H_k` do calibre. -/
noncomputable def dR (k : ℤ) : ℝ := Real.sqrt 2 ^ (-k)

theorem dR_pos (k : ℤ) : 0 < dR k := zpow_pos (by positivity) _

theorem dR_quadrado (k : ℤ) : dR k * dR k = (2 : ℝ) ^ (-k) := by
  rw [dR, ← mul_zpow, Real.mul_self_sqrt (by norm_num)]

theorem peso_dR (m : Mono) : peso m * dR (lag m) = 1 := by
  rw [peso, dR, zpow_neg, mul_inv_cancel₀ (zpow_ne_zero _ sqrt2_ne)]

/-- `t_k = (1 + d_k²)^{−1/2}`. -/
noncomputable def tR (k : ℤ) : ℝ := (Real.sqrt (1 + dR k * dR k))⁻¹

/-- `b_k = d_k t_k`. -/
noncomputable def bR (k : ℤ) : ℝ := dR k * tR k

theorem um_mais_pos (k : ℤ) : 0 < 1 + dR k * dR k := by
  have := dR_pos k
  positivity

theorem tR_pos (k : ℤ) : 0 < tR k := inv_pos.mpr (Real.sqrt_pos.mpr (um_mais_pos k))

theorem bR_pos (k : ℤ) : 0 < bR k := mul_pos (dR_pos k) (tR_pos k)

theorem tR_sq (k : ℤ) : tR k * tR k * (1 + dR k * dR k) = 1 := by
  rw [tR, ← mul_inv, Real.mul_self_sqrt (um_mais_pos k).le, inv_mul_cancel₀ (um_mais_pos k).ne']

theorem tR_bR (k : ℤ) : tR k * tR k + bR k * bR k = 1 := by
  have := tR_sq k
  rw [bR]
  linear_combination this

theorem tR_le (k : ℤ) : tR k ≤ 1 := by
  have h := tR_bR k
  have := tR_pos k
  have := bR_pos k
  nlinarith

theorem bR_le (k : ℤ) : bR k ≤ 1 := by
  have h := tR_bR k
  have := tR_pos k
  have := bR_pos k
  nlinarith

/-- `t(t + b d) = 1`. -/
theorem escalar_T (k : ℤ) : tR k * (tR k + bR k * dR k) = 1 := by
  have := tR_sq k
  rw [bR]
  linear_combination this

/-- `b(t + b d) = d`. -/
theorem escalar_B (k : ℤ) : bR k * (tR k + bR k * dR k) = dR k := by
  have := tR_sq k
  rw [bR]
  linear_combination dR k * this

theorem limitada_real {f : ℤ → ℝ} (h0 : ∀ k, 0 ≤ f k) (h1 : ∀ k, f k ≤ 1) :
    Limitada (fun k => ((f k : ℝ) : ℂ)) :=
  ⟨1, fun k => by rw [Complex.norm_of_nonneg (h0 k)]; exact h1 k⟩

theorem limT : Limitada (fun k => ((tR k : ℝ) : ℂ)) :=
  limitada_real (fun k => (tR_pos k).le) tR_le

theorem limB : Limitada (fun k => ((bR k : ℝ) : ℂ)) :=
  limitada_real (fun k => (bR_pos k).le) bR_le

/-- ★ `T = (1 + Δ)^{−1/2}`. -/
noncomputable def T : HGNS →L[ℂ] HGNS := diag (fun k => ((tR k : ℝ) : ℂ))

/-- ★ `B = Δ^{1/2}(1 + Δ)^{−1/2}`. -/
noncomputable def B : HGNS →L[ℂ] HGNS := diag (fun k => ((bR k : ℝ) : ℂ))

theorem T_vec (m : Mono) : T (vec m) = ((tR (lag m) : ℝ) : ℂ) • vec m := diag_vec limT m

theorem B_vec (m : Mono) : B (vec m) = ((bR (lag m) : ℝ) : ℂ) • vec m := diag_vec limB m

theorem P_T (k : ℤ) (u : HGNS) : P k (T u) = ((tR k : ℝ) : ℂ) • P k u := P_diag_apply k limT u

theorem P_B (k : ℤ) (u : HGNS) : P k (B u) = ((bR k : ℝ) : ℂ) • P k u := P_diag_apply k limB u

/-- `T² + B² = 1`. -/
theorem TT_BB : T * T + B * B = 1 := by
  rw [T, B, diag_mul limT limT, diag_mul limB limB, diag_add (limitada_mul limT limT)
    (limitada_mul limB limB), ← diag_um]
  congr 1
  funext k
  simp only [Pi.add_apply, Pi.mul_apply]
  rw [← Complex.ofReal_mul, ← Complex.ofReal_mul, ← Complex.ofReal_add, tR_bR, Complex.ofReal_one]

theorem TT_BB_apply (u : HGNS) : T (T u) + B (B u) = u := by
  have := congrArg (fun X : HGNS →L[ℂ] HGNS => X u) TT_BB
  exact this

theorem T_comuta_B : T * B = B * T := by
  rw [T, B, diag_mul limT limB, diag_mul limB limT, mul_comm]

theorem inner_T (u w : HGNS) : ⟪T u, w⟫_ℂ = ⟪u, T w⟫_ℂ := by
  rw [T, inner_diag limT]
  simp only [Complex.star_def, Complex.conj_ofReal]

theorem inner_B (u w : HGNS) : ⟪B u, w⟫_ℂ = ⟪u, B w⟫_ℂ := by
  rw [B, inner_diag limB]
  simp only [Complex.star_def, Complex.conj_ofReal]

/-- `T` é injetivo: o gráfico de `Δ^{1/2}` é gráfico de um operador. -/
theorem T_injetivo {η η' : HGNS} (h : T η = T η') : η = η' := by
  apply ext_componentes
  intro k
  have hk := congrArg (P k) h
  rw [P_T, P_T] at hk
  exact smul_right_injective HGNS (Complex.ofReal_ne_zero.mpr (tR_pos k).ne') hk

/-! ## 2. Os gráficos -/

/-- O gráfico de `Δ^{1/2}`: `{(Tη, Bη)}`. -/
def grafoDelta : Set (HGNS × HGNS) := Set.range fun η => (T η, B η)

/-- O gráfico de `J Δ^{1/2}`: `{(Tη, J Bη)}`. -/
def grafoJDelta : Set (HGNS × HGNS) := Set.range fun η => (T η, J (B η))

/-- O gráfico do operador de Tomita `xΩ ↦ x*Ω`, com `x` em `A`. -/
def grafoTomita (A : Set (HGNS →L[ℂ] HGNS)) : Set (HGNS × HGNS) :=
  {p | ∃ x ∈ A, p = (x vacuo, star x vacuo)}

/-- `Δ^{1/2}` é simétrico no gráfico: `⟨Tη, Bη'⟩ = ⟨Bη, Tη'⟩`. -/
theorem Delta_meia_simetrica (η η' : HGNS) : ⟪T η, B η'⟫_ℂ = ⟪B η, T η'⟫_ℂ := by
  rw [inner_T, inner_B]
  show ⟪η, (T * B) η'⟫_ℂ = ⟪η, (B * T) η'⟫_ℂ
  rw [T_comuta_B]

/-- `Δ^{1/2}` é positivo no gráfico: `⟨Tη, Bη⟩ ≥ 0`. -/
theorem Delta_meia_positiva (η : HGNS) : 0 ≤ ⟪T η, B η⟫_ℂ := by
  set g : ℤ → ℂ := fun k => ((Real.sqrt (tR k * bR k) : ℝ) : ℂ) with hg
  have hgl : Limitada g := limitada_real (fun k => Real.sqrt_nonneg _) (fun k => by
    rw [Real.sqrt_le_one]
    have := tR_le k
    have := bR_le k
    have := tR_pos k
    have := bR_pos k
    nlinarith)
  have e : T * B = diag g * diag g := by
    rw [T, B, diag_mul limT limB, diag_mul hgl hgl]
    congr 1
    funext k
    simp only [Pi.mul_apply, hg]
    rw [← Complex.ofReal_mul, ← Complex.ofReal_mul,
      Real.mul_self_sqrt (mul_pos (tR_pos k) (bR_pos k)).le]
  have hgs : ∀ u w : HGNS, ⟪diag g u, w⟫_ℂ = ⟪u, diag g w⟫_ℂ := fun u w => by
    rw [inner_diag hgl]
    simp only [hg, Complex.star_def, Complex.conj_ofReal]
  rw [inner_T]
  show 0 ≤ ⟪η, (T * B) η⟫_ℂ
  rw [e]
  show 0 ≤ ⟪η, diag g (diag g η)⟫_ℂ
  rw [← hgs]
  exact RCLike.nonneg_iff.mpr ⟨inner_self_nonneg, inner_self_im _⟩

/-! ## 3. O fecho do operador de Tomita é `J Δ^{1/2}` -/

/-- Cada `(xΩ, x*Ω)`, `x` na ⋆-álgebra de Cuntz, está no gráfico de `J Δ^{1/2}`. -/
theorem tomita_alg {x : HGNS →L[ℂ] HGNS} (hx : x ∈ algCuntz) :
    ∃ η : HGNS, T η = x vacuo ∧ J (B η) = star x vacuo := by
  have hx' : x ∈ Submodule.span ℂ (Set.range opM) := hx
  clear hx
  induction hx' using Submodule.span_induction with
  | mem y hy =>
    obtain ⟨m, rfl⟩ := hy
    refine ⟨((tR (lag m))⁻¹ : ℂ) • vec m, ?_, ?_⟩
    · rw [map_smul, T_vec, smul_smul, inv_mul_cancel₀
        (Complex.ofReal_ne_zero.mpr (tR_pos _).ne'), one_smul, opM_vacuo]
    · rw [star_opM, opM_vacuo, map_smul, B_vec, smul_smul, J_smul, J_vec, smul_smul]
      have e : starRingEnd ℂ (((tR (lag m) : ℝ) : ℂ)⁻¹ * ((bR (lag m) : ℝ) : ℂ)) *
          ((peso m : ℝ) : ℂ) = 1 := by
        have hi := inv_mul_cancel₀ (Complex.ofReal_ne_zero.mpr (tR_pos (lag m)).ne')
        have hp : ((peso m : ℝ) : ℂ) * ((dR (lag m) : ℝ) : ℂ) = 1 := by
          rw [← Complex.ofReal_mul, peso_dR, Complex.ofReal_one]
        rw [map_mul, map_inv₀, Complex.conj_ofReal, Complex.conj_ofReal, bR, Complex.ofReal_mul]
        linear_combination (((dR (lag m) : ℝ) : ℂ) * ((peso m : ℝ) : ℂ)) * hi + hp
      rw [e, one_smul]
      rfl
  | zero => exact ⟨0, by simp, by simp⟩
  | add y z _ _ hy hz =>
    obtain ⟨η, h1, h2⟩ := hy
    obtain ⟨η', h1', h2'⟩ := hz
    exact ⟨η + η', by rw [map_add, h1, h1', add_apply],
      by rw [map_add, map_add, h2, h2', star_add, add_apply]⟩
  | smul c y _ hy =>
    obtain ⟨η, h1, h2⟩ := hy
    refine ⟨c • η, by rw [map_smul, h1, smul_apply], ?_⟩
    rw [map_smul, J_smul, h2, star_smul, smul_apply]
    rfl

/-- `Ψ(ξ, ζ) = Tξ + B Jζ` inverte `η ↦ (Tη, J Bη)`. -/
theorem psi_phi (η : HGNS) : T (T η) + B (J (J (B η))) = η := by
  rw [J_J, TT_BB_apply]

theorem phi_continua : Continuous (fun η : HGNS => (T η, J (B η))) :=
  T.continuous.prodMk (J.continuous.comp B.continuous)

/-- ★★★ O gráfico de `J Δ^{1/2}` é fechado. -/
theorem grafoJDelta_fechado : IsClosed grafoJDelta := by
  have e : grafoJDelta = {p : HGNS × HGNS |
      (T (T p.1 + B (J p.2)), J (B (T p.1 + B (J p.2)))) = p} := by
    ext p
    constructor
    · rintro ⟨η, rfl⟩
      show (T (T (T η) + B (J (J (B η)))), J (B (T (T η) + B (J (J (B η)))))) = (T η, J (B η))
      rw [psi_phi]
    · intro hp
      exact ⟨_, hp⟩
  rw [e]
  apply isClosed_eq _ continuous_id
  have hψ : Continuous (fun p : HGNS × HGNS => T p.1 + B (J p.2)) :=
    (T.continuous.comp continuous_fst).add (B.continuous.comp (J.continuous.comp continuous_snd))
  exact phi_continua.comp hψ

theorem emb_denso : Dense (Set.range emb) := fun u =>
  denso (fun u => u ∈ closure (Set.range emb)) isClosed_closure
    (fun p => subset_closure ⟨p, rfl⟩) u

/-- A imagem de uma combinação finita está no gráfico de Tomita. -/
theorem grafo_emb (q : Mono →₀ ℂ) :
    (T (emb q), J (B (emb q))) ∈ grafoTomita (algCuntz : Set (HGNS →L[ℂ] HGNS)) := by
  induction q using Finsupp.induction_linear with
  | zero => exact ⟨0, zero_mem _, by simp [emb_zero]⟩
  | add q q' hq hq' =>
    obtain ⟨x, hx, ex⟩ := hq
    obtain ⟨x', hx', ex'⟩ := hq'
    refine ⟨x + x', add_mem hx hx', ?_⟩
    simp only [Prod.mk.injEq] at ex ex' ⊢
    rw [emb_add, map_add, map_add, map_add, ex.1, ex'.1, ex.2, ex'.2, star_add, add_apply,
      add_apply]
    exact ⟨rfl, rfl⟩
  | single m a =>
    refine ⟨(a * ((tR (lag m) : ℝ) : ℂ)) • opM m,
      algCuntz.toSubalgebra.toSubmodule.smul_mem _ (opM_mem_alg m), ?_⟩
    have ev : emb (Finsupp.single m a) = a • vec m := by
      rw [vec, ← emb_smul, Finsupp.smul_single_one]
    rw [ev, map_smul, T_vec, map_smul, B_vec, smul_smul, smul_smul, J_smul, J_vec, smul_smul,
      star_smul, smul_apply, smul_apply, opM_vacuo, star_opM, opM_vacuo]
    congr 2
    have hp : ((peso m : ℝ) : ℂ) * ((dR (lag m) : ℝ) : ℂ) = 1 := by
      rw [← Complex.ofReal_mul, peso_dR, Complex.ofReal_one]
    rw [Complex.star_def, map_mul, map_mul, Complex.conj_ofReal, Complex.conj_ofReal, bR,
      Complex.ofReal_mul]
    linear_combination (starRingEnd ℂ a * ((tR (lag m) : ℝ) : ℂ)) * hp

/-- ★★★★ O FECHO DO OPERADOR DE TOMITA É `J Δ^{1/2}`: o fecho do gráfico de `xΩ ↦ x*Ω`
    (`x` na ⋆-álgebra de Cuntz) é o gráfico de `J Δ^{1/2}`. -/
theorem o_fecho_do_operador_de_tomita :
    closure (grafoTomita (algCuntz : Set (HGNS →L[ℂ] HGNS))) = grafoJDelta := by
  apply le_antisymm
  · apply closure_minimal _ grafoJDelta_fechado
    rintro _ ⟨x, hx, rfl⟩
    obtain ⟨η, h1, h2⟩ := tomita_alg hx
    exact ⟨η, Prod.ext h1 h2⟩
  · rintro _ ⟨η, rfl⟩
    have hη : η ∈ closure (Set.range emb) := by
      rw [emb_denso.closure_eq]
      exact Set.mem_univ η
    have h := image_closure_subset_closure_image phi_continua ⟨η, hη, rfl⟩
    refine closure_mono ?_ h
    rintro _ ⟨_, ⟨q, rfl⟩, rfl⟩
    exact grafo_emb q

/-! ## 4. O operador de Tomita de `(M, Ω)` -/

/-- A identidade de componentes na ⋆-álgebra: `P_{−k}(x*Ω) = J(d_k P_k xΩ)`. -/
theorem componente_alg {y : HGNS →L[ℂ] HGNS} (hy : y ∈ algCuntz) (k : ℤ) :
    P (-k) (star y vacuo) = J (((dR k : ℝ) : ℂ) • P k (y vacuo)) := by
  obtain ⟨η, h1, h2⟩ := tomita_alg hy
  rw [← h1, ← h2, ← J_P, P_B, P_T, smul_smul, ← Complex.ofReal_mul, bR]

/-- O defeito fraco da identidade de componentes. -/
noncomputable def defeito (k : ℤ) (v : HGNS) (x : HGNS →L[ℂ] HGNS) : ℂ :=
  ⟪vacuo, x (P (-k) v)⟫_ℂ - ((dR k : ℝ) : ℂ) * ⟪P k (J v), x vacuo⟫_ℂ

theorem defeito_alg {y : HGNS →L[ℂ] HGNS} (hy : y ∈ algCuntz) (k : ℤ) (v : HGNS) :
    defeito k v y = 0 := by
  unfold defeito
  have e1 : ⟪vacuo, y (P (-k) v)⟫_ℂ = ⟪P (-k) (star y vacuo), v⟫_ℂ := by
    rw [inner_P, ContinuousLinearMap.star_eq_adjoint, ContinuousLinearMap.adjoint_inner_left]
  rw [e1, componente_alg hy, inner_J_esq, inner_smul_right, inner_P]
  ring

/-- ★★★ O defeito some em todo o fecho `M` (aproximação fraca do bicomutante). -/
theorem defeito_M {x : HGNS →L[ℂ] HGNS} (hx : x ∈ M) (k : ℤ) (v : HGNS) : defeito k v x = 0 := by
  rw [← o_fecho_da_algebra_de_cuntz] at hx
  have hF := (o_teorema_do_bicomutante algCuntz x).2.mp hx
  apply zero_de_eps
  intro ε hε
  set d : ℂ := ((dR k : ℝ) : ℂ) with hd
  obtain ⟨c, hc0, hcA⟩ : ∃ c : ℝ, 0 < c ∧ 1 + ‖d‖ < c :=
    ⟨1 + ‖d‖ + 1, by positivity, by linarith⟩
  obtain ⟨a, ha, hav⟩ := hF 2 ![P (-k) v, vacuo] ![vacuo, P k (J v)] (ε / c) (div_pos hε hc0)
  have h0 := hav 0
  have h1 := hav 1
  simp only [Matrix.cons_val_zero, Matrix.cons_val_one] at h0 h1
  have hDa : defeito k v a = 0 := defeito_alg ha k v
  have e : defeito k v x =
      -⟪vacuo, a (P (-k) v) - x (P (-k) v)⟫_ℂ + d * ⟪P k (J v), a vacuo - x vacuo⟫_ℂ := by
    unfold defeito at hDa ⊢
    simp only [inner_sub_right]
    linear_combination hDa
  rw [e]
  calc ‖-⟪vacuo, a (P (-k) v) - x (P (-k) v)⟫_ℂ + d * ⟪P k (J v), a vacuo - x vacuo⟫_ℂ‖
      ≤ ‖⟪vacuo, a (P (-k) v) - x (P (-k) v)⟫_ℂ‖ +
        ‖d‖ * ‖⟪P k (J v), a vacuo - x vacuo⟫_ℂ‖ := by
        refine (norm_add_le _ _).trans (le_of_eq ?_)
        rw [norm_neg, norm_mul]
    _ ≤ (ε / c) + ‖d‖ * (ε / c) :=
        add_le_add h0.le (mul_le_mul_of_nonneg_left h1.le (norm_nonneg _))
    _ = (1 + ‖d‖) * (ε / c) := by ring
    _ < c * (ε / c) := mul_lt_mul_of_pos_right hcA (div_pos hε hc0)
    _ = ε := mul_div_cancel₀ ε hc0.ne'

/-- ★★★ A identidade de componentes em `M`: `P_{−k}(x*Ω) = J(d_k P_k xΩ)`. -/
theorem componente_M {x : HGNS →L[ℂ] HGNS} (hx : x ∈ M) (k : ℤ) :
    P (-k) (star x vacuo) = J (((dR k : ℝ) : ℂ) • P k (x vacuo)) := by
  apply ext_inner_right ℂ
  intro v
  have hD := defeito_M hx k v
  unfold defeito at hD
  rw [inner_P, ContinuousLinearMap.star_eq_adjoint, ContinuousLinearMap.adjoint_inner_left,
    inner_J_esq, inner_smul_right, ← inner_P]
  linear_combination hD

theorem componente_J {x : HGNS →L[ℂ] HGNS} (hx : x ∈ M) (k : ℤ) :
    P k (J (star x vacuo)) = ((dR k : ℝ) : ℂ) • P k (x vacuo) := by
  have h := J_P (-k) (star x vacuo)
  rw [neg_neg] at h
  rw [← h, componente_M hx, J_J]

/-- ★★★★ O OPERADOR DE TOMITA DE `(M, Ω)` ESTÁ EM `J Δ^{1/2}`: para todo `x ∈ M`, existe `η`
    com `Tη = xΩ` e `J Bη = x*Ω`. -/
theorem tomita_M {x : HGNS →L[ℂ] HGNS} (hx : x ∈ M) :
    ∃ η : HGNS, T η = x vacuo ∧ J (B η) = star x vacuo := by
  set η := T (x vacuo) + B (J (star x vacuo)) with hη
  have hPη : ∀ k, P k η = ((tR k + bR k * dR k : ℝ) : ℂ) • P k (x vacuo) := by
    intro k
    rw [hη, map_add, P_T, P_B, componente_J hx, smul_smul, ← add_smul, ← Complex.ofReal_mul,
      ← Complex.ofReal_add]
  refine ⟨η, ?_, ?_⟩
  · apply ext_componentes
    intro k
    rw [P_T, hPη, smul_smul, ← Complex.ofReal_mul, escalar_T, Complex.ofReal_one, one_smul]
  · apply ext_componentes
    intro j
    have key : ∀ k, P k (B η) = ((dR k : ℝ) : ℂ) • P k (x vacuo) := by
      intro k
      rw [P_B, hPη, smul_smul, ← Complex.ofReal_mul, escalar_B]
    have h1 := J_P (-j) (B η)
    rw [neg_neg] at h1
    rw [← h1, key, ← componente_M hx (-j), neg_neg]

/-- ★★★★ O fecho do operador de Tomita de `(M, Ω)` é o mesmo `J Δ^{1/2}`. -/
theorem o_operador_de_tomita_de_M :
    closure (grafoTomita (M : Set (HGNS →L[ℂ] HGNS))) = grafoJDelta := by
  apply le_antisymm
  · apply closure_minimal _ grafoJDelta_fechado
    rintro _ ⟨x, hx, rfl⟩
    obtain ⟨η, h1, h2⟩ := tomita_M hx
    exact ⟨η, Prod.ext h1 h2⟩
  · rw [← o_fecho_do_operador_de_tomita]
    apply closure_mono
    rintro _ ⟨x, hx, rfl⟩
    exact ⟨x, alg_le_M hx, rfl⟩

/-! ## 5. O grupo modular é o calibre -/

theorem diag_comuta_P {f : ℤ → ℂ} (hf : Limitada f) (k : ℤ) : diag f * P k = P k * diag f := by
  rw [P, diag_mul hf (limitada_ind k), diag_mul (limitada_ind k) hf, mul_comm]

/-- Num autoespaço `H_k`, `f(N)` age como `f(k)`. -/
theorem diag_autoespaco {f : ℤ → ℂ} (hf : Limitada f) {k : ℤ} {ξ : HGNS} (hξ : P k ξ = ξ) :
    diag f ξ = f k • ξ := by
  calc diag f ξ = diag f (P k ξ) := by rw [hξ]
    _ = (P k * diag f) ξ := by rw [← diag_comuta_P hf k]; rfl
    _ = f k • ξ := by rw [P_diag k hf, smul_apply, hξ]

/-- ★★★ Os autoespaços do calibre são autoespaços de `Δ^{1/2}`: `(ξ, d_k ξ)` está no gráfico. -/
theorem autovetor_Delta {k : ℤ} {ξ : HGNS} (hξ : P k ξ = ξ) :
    (ξ, ((dR k : ℝ) : ℂ) • ξ) ∈ grafoDelta := by
  refine ⟨((tR k : ℝ) : ℂ)⁻¹ • ξ, ?_⟩
  have ht : ((tR k : ℝ) : ℂ) ≠ 0 := Complex.ofReal_ne_zero.mpr (tR_pos k).ne'
  show (T (((tR k : ℝ) : ℂ)⁻¹ • ξ), B (((tR k : ℝ) : ℂ)⁻¹ • ξ)) = (ξ, ((dR k : ℝ) : ℂ) • ξ)
  rw [map_smul, map_smul, T, B, diag_autoespaco limT hξ, diag_autoespaco limB hξ, smul_smul,
    smul_smul, inv_mul_cancel₀ ht, one_smul, bR, Complex.ofReal_mul, mul_comm (((dR k : ℝ) : ℂ)),
    ← mul_assoc, inv_mul_cancel₀ ht, one_mul]

theorem log_dR (k : ℤ) : Real.log (dR k * dR k) = -(k : ℝ) * Real.log 2 := by
  rw [dR_quadrado, Real.log_zpow]
  push_cast
  ring

/-- ★★★★ O GRUPO MODULAR É O CALIBRE: em cada autoespaço `H_k` (autovalor `2^{−k}` de `Δ`),
    `U_{−t} ξ = (2^{−k})^{it} ξ` [REAL]. Lê-se `Δ^{it} = U_{−t}`; `Δ^{it}` não é definido à parte. -/
theorem o_grupo_modular_e_o_calibre {k : ℤ} {ξ : HGNS} (hξ : P k ξ = ξ) (t : ℝ) :
    (ξ, ((dR k : ℝ) : ℂ) • ξ) ∈ grafoDelta ∧
    U (-t) ξ = Complex.exp (((t * Real.log (dR k * dR k) : ℝ) : ℂ) * Complex.I) • ξ := by
  refine ⟨autovetor_Delta hξ, ?_⟩
  rw [U_eq_diag, diag_autoespaco (limitada_calF (-t)) hξ, calF, log_dR]
  congr 3
  ring_nf

/-- ★★★★ `U_{−t}` É O ÚNICO operador limitado que age como `(2^{−k})^{it}` em cada `H_k`. -/
theorem o_grupo_modular_e_unico (t : ℝ) (V : HGNS →L[ℂ] HGNS)
    (hV : ∀ (k : ℤ) (ξ : HGNS), P k ξ = ξ →
      V ξ = Complex.exp (((t * Real.log (dR k * dR k) : ℝ) : ℂ) * Complex.I) • ξ) :
    V = U (-t) :=
  ext_vec fun m => by
    rw [hV (lag m) (vec m) (P_vec_mesmo m), (o_grupo_modular_e_o_calibre (P_vec_mesmo m) t).2]

/-! ## 6. O espectro modular -/

/-- `r_k = (1 + 2^{−k})^{−1}`, os autovalores do resolvente `(1 + Δ)^{−1}`. -/
noncomputable def rR (k : ℤ) : ℝ := (1 + (2 : ℝ) ^ (-k))⁻¹

theorem dois_pos (k : ℤ) : 0 < (2 : ℝ) ^ k := zpow_pos two_pos k

theorem rR_pos (k : ℤ) : 0 < rR k := inv_pos.mpr (by have := dois_pos (-k); linarith)

theorem rR_le (k : ℤ) : rR k ≤ (2 : ℝ) ^ k := by
  have h := dois_pos (-k)
  calc rR k ≤ ((2 : ℝ) ^ (-k))⁻¹ := inv_anti₀ h (by linarith)
    _ = (2 : ℝ) ^ k := by rw [zpow_neg, inv_inv]

theorem um_menos_rR (k : ℤ) : 0 ≤ 1 - rR k ∧ 1 - rR k ≤ (2 : ℝ) ^ (-k) := by
  have h := dois_pos (-k)
  have h1 : (1 + (2 : ℝ) ^ (-k)) * rR k = 1 := mul_inv_cancel₀ (by linarith)
  have hr := rR_pos k
  have hr1 : rR k ≤ 1 := inv_le_one_of_one_le₀ (by linarith)
  constructor
  · linarith
  · nlinarith

theorem metade_pow (n : ℕ) : (2 : ℝ) ^ (-(n : ℤ)) = (1 / 2 : ℝ) ^ n := by
  rw [zpow_neg, zpow_natCast, one_div, inv_pow]

/-- O resolvente `(1 + Δ)^{−1} = T²`. -/
theorem resolvente_eq : T * T = diag (fun k => ((rR k : ℝ) : ℂ)) := by
  rw [T, diag_mul limT limT]
  congr 1
  funext k
  simp only [Pi.mul_apply]
  rw [← Complex.ofReal_mul]
  congr 1
  rw [rR, ← dR_quadrado]
  exact eq_inv_of_mul_eq_one_left (tR_sq k)

theorem limR : Limitada (fun k => ((rR k : ℝ) : ℂ)) :=
  limitada_real (fun k => (rR_pos k).le) (fun k => by have := um_menos_rR k; linarith [this.1])

/-- O fecho dos autovalores do resolvente: `{r_k} ∪ {0, 1}`. -/
theorem fecho_r :
    closure (Set.range (fun k => ((rR k : ℝ) : ℂ))) =
      Set.range (fun k => ((rR k : ℝ) : ℂ)) ∪ {0, 1} := by
  apply le_antisymm
  · intro w hw
    by_contra hcon
    simp only [Set.mem_union, Set.mem_insert_iff, Set.mem_singleton_iff, not_or] at hcon
    obtain ⟨hnr, h0, h1⟩ := hcon
    have ha : 0 < ‖w‖ := norm_pos_iff.mpr h0
    have hb : 0 < ‖w - 1‖ := norm_pos_iff.mpr (sub_ne_zero.mpr h1)
    obtain ⟨n₁, hn₁⟩ := exists_pow_lt_of_lt_one (half_pos ha) (by norm_num : (1 / 2 : ℝ) < 1)
    obtain ⟨n₂, hn₂⟩ := exists_pow_lt_of_lt_one (half_pos hb) (by norm_num : (1 / 2 : ℝ) < 1)
    obtain ⟨k₀, hk₀, hmin⟩ := (Finset.Icc (-(n₁ : ℤ)) n₂).exists_min_image
      (fun k => ‖w - ((rR k : ℝ) : ℂ)‖) ⟨0, by simp⟩
    have hδ₀ : 0 < ‖w - ((rR k₀ : ℝ) : ℂ)‖ :=
      norm_pos_iff.mpr (sub_ne_zero.mpr fun h => hnr ⟨k₀, h.symm⟩)
    set δ := min (min (‖w‖ / 2) (‖w - 1‖ / 2)) ‖w - ((rR k₀ : ℝ) : ℂ)‖ with hδdef
    have hδ : 0 < δ := lt_min (lt_min (half_pos ha) (half_pos hb)) hδ₀
    have hall : ∀ k, δ ≤ ‖w - ((rR k : ℝ) : ℂ)‖ := by
      intro k
      by_cases hk1 : k ≤ -(n₁ : ℤ)
      · have hr : ‖((rR k : ℝ) : ℂ)‖ < ‖w‖ / 2 := by
          rw [Complex.norm_of_nonneg (rR_pos k).le]
          calc rR k ≤ (2 : ℝ) ^ k := rR_le k
            _ ≤ (2 : ℝ) ^ (-(n₁ : ℤ)) := zpow_le_zpow_right₀ (by norm_num) hk1
            _ = (1 / 2 : ℝ) ^ n₁ := metade_pow n₁
            _ < ‖w‖ / 2 := hn₁
        have := norm_sub_norm_le w ((rR k : ℝ) : ℂ)
        calc δ ≤ ‖w‖ / 2 := (min_le_left _ _).trans (min_le_left _ _)
          _ ≤ ‖w - ((rR k : ℝ) : ℂ)‖ := by linarith
      by_cases hk2 : (n₂ : ℤ) ≤ k
      · have hr : ‖((rR k : ℝ) : ℂ) - 1‖ < ‖w - 1‖ / 2 := by
          rw [show ((rR k : ℝ) : ℂ) - 1 = ((rR k - 1 : ℝ) : ℂ) by push_cast; ring,
            Complex.norm_real, Real.norm_eq_abs, abs_sub_comm,
            abs_of_nonneg (um_menos_rR k).1]
          calc 1 - rR k ≤ (2 : ℝ) ^ (-k) := (um_menos_rR k).2
            _ ≤ (2 : ℝ) ^ (-(n₂ : ℤ)) := zpow_le_zpow_right₀ (by norm_num) (by omega)
            _ = (1 / 2 : ℝ) ^ n₂ := metade_pow n₂
            _ < ‖w - 1‖ / 2 := hn₂
        have e : w - ((rR k : ℝ) : ℂ) = (w - 1) - (((rR k : ℝ) : ℂ) - 1) := by ring
        have := norm_sub_norm_le (w - 1) (((rR k : ℝ) : ℂ) - 1)
        calc δ ≤ ‖w - 1‖ / 2 := (min_le_left _ _).trans (min_le_right _ _)
          _ ≤ ‖w - ((rR k : ℝ) : ℂ)‖ := by rw [e]; linarith
      · have hmem : k ∈ Finset.Icc (-(n₁ : ℤ)) n₂ := Finset.mem_Icc.mpr ⟨by omega, by omega⟩
        exact (min_le_right _ _).trans (hmin k hmem)
    obtain ⟨_, ⟨k, rfl⟩, hk⟩ := Metric.mem_closure_iff.mp hw δ hδ
    rw [dist_eq_norm] at hk
    exact absurd (hall k) (not_le.mpr hk)
  · apply Set.union_subset subset_closure
    intro w hw
    simp only [Set.mem_insert_iff, Set.mem_singleton_iff] at hw
    rw [Metric.mem_closure_iff]
    intro ε hε
    obtain ⟨n, hn⟩ := exists_pow_lt_of_lt_one hε (by norm_num : (1 / 2 : ℝ) < 1)
    rcases hw with rfl | rfl
    · refine ⟨((rR (-(n : ℤ)) : ℝ) : ℂ), ⟨_, rfl⟩, ?_⟩
      rw [dist_eq_norm, zero_sub, norm_neg, Complex.norm_of_nonneg (rR_pos _).le]
      calc rR (-(n : ℤ)) ≤ (2 : ℝ) ^ (-(n : ℤ)) := rR_le _
        _ = (1 / 2 : ℝ) ^ n := metade_pow n
        _ < ε := hn
    · refine ⟨((rR (n : ℤ)) : ℂ), ⟨_, rfl⟩, ?_⟩
      rw [dist_eq_norm, show (1 : ℂ) - ((rR n : ℝ) : ℂ) = ((1 - rR n : ℝ) : ℂ) by push_cast; ring,
        Complex.norm_of_nonneg (um_menos_rR n).1]
      calc 1 - rR n ≤ (2 : ℝ) ^ (-(n : ℤ)) := (um_menos_rR n).2
        _ = (1 / 2 : ℝ) ^ n := metade_pow n
        _ < ε := hn

/-- ★ Definição de `Sp(Δ)` pelo resolvente: `{z ≠ −1 : (1 + z)^{−1} ∈ σ(T²)}`, com
    `T² = (1 + Δ)^{−1}`. A equivalência com o espectro de `Δ` como operador ilimitado é [KNOWN]. -/
def espectroModular : Set ℂ := {z | z ≠ -1 ∧ (1 + z)⁻¹ ∈ spectrum ℂ (T * T)}

/-- As potências `2ᵏ` como números complexos. -/
noncomputable def potDois (k : ℤ) : ℂ := (((2 : ℝ) ^ k : ℝ) : ℂ)

/-- ★★★★ O ESPECTRO MODULAR DE CUNTZ: `Sp(Δ) = {0} ∪ {2ᵏ : k ∈ ℤ}`. -/
theorem o_espectro_modular_de_cuntz : espectroModular = {0} ∪ Set.range potDois := by
  ext z
  simp only [espectroModular, Set.mem_setOf_eq, resolvente_eq, o_espectro_de_f_de_N limR,
    fecho_r, Set.mem_union, Set.mem_insert_iff, Set.mem_singleton_iff, Set.mem_range]
  constructor
  · rintro ⟨hz, ⟨k, hk⟩ | h0 | h1⟩
    · right
      refine ⟨-k, ?_⟩
      have h1z : (1 + z) = ((1 + (2 : ℝ) ^ (-k) : ℝ) : ℂ) := by
        rw [rR, Complex.ofReal_inv] at hk
        exact inv_injective hk.symm
      unfold potDois
      push_cast at h1z ⊢
      linear_combination -h1z
    · exact absurd (inv_eq_zero.mp h0) (fun h => hz (by linear_combination h))
    · left
      have := inv_eq_one.mp h1
      linear_combination this
  · rintro (rfl | ⟨k, rfl⟩)
    · refine ⟨by norm_num, Or.inr (Or.inr (by norm_num))⟩
    · have hp := dois_pos k
      refine ⟨fun h => ?_, Or.inl ⟨-k, ?_⟩⟩
      · have := congrArg Complex.re h
        simp only [potDois, Complex.ofReal_re, Complex.neg_re, Complex.one_re] at this
        linarith
      · rw [rR, neg_neg, potDois, Complex.ofReal_inv]
        push_cast
        ring

theorem potDois_ne (k : ℤ) : potDois k ≠ 0 :=
  Complex.ofReal_ne_zero.mpr (dois_pos k).ne'

theorem espectro_sem_zero : espectroModular \ {0} = Set.range potDois := by
  rw [o_espectro_modular_de_cuntz]
  ext z
  simp only [Set.mem_sdiff, Set.mem_union, Set.mem_singleton_iff, Set.mem_range]
  constructor
  · rintro ⟨h | h, hz⟩
    · exact absurd h hz
    · exact h
  · rintro ⟨k, rfl⟩
    exact ⟨Or.inr ⟨k, rfl⟩, potDois_ne k⟩

/-- ★★★★ `λ = 1/2`: o único `0 < q < 1` com `Sp(Δ) ∖ {0} = {qᵏ}` é `q = 1/2`; e `1/2` serve. -/
theorem o_lambda_e_meio (q : ℝ) (hq0 : 0 < q) (hq1 : q < 1) :
    espectroModular \ {0} = Set.range (fun k : ℤ => ((q ^ k : ℝ) : ℂ)) ↔ q = 1 / 2 := by
  rw [espectro_sem_zero]
  constructor
  · intro h
    apply o_invariante_lambda q hq1
    rw [← potencias_de_dois]
    ext x
    constructor
    · rintro ⟨k, rfl⟩
      have hm : ((q ^ k : ℝ) : ℂ) ∈ Set.range potDois := by rw [h]; exact ⟨k, rfl⟩
      obtain ⟨j, hj⟩ := hm
      exact ⟨j, Complex.ofReal_injective hj⟩
    · rintro ⟨k, rfl⟩
      have hm : potDois k ∈ Set.range (fun k : ℤ => ((q ^ k : ℝ) : ℂ)) := by
        rw [← h]; exact ⟨k, rfl⟩
      obtain ⟨j, hj⟩ := hm
      exact ⟨j, Complex.ofReal_injective hj⟩
  · rintro rfl
    ext z
    simp only [Set.mem_range, potDois]
    constructor
    · rintro ⟨k, rfl⟩
      exact ⟨-k, by rw [one_div, inv_zpow', neg_neg]⟩
    · rintro ⟨k, rfl⟩
      exact ⟨-k, by rw [one_div, inv_zpow']⟩

/-! ## 7. A parede de Connes -/

/-- A igualdade `S = espectroModular`, para um conjunto `S ⊆ ℂ`. Leitura: `S = S(M)`, com
    `S(M) = Sp(Δ_ω)` quando o centralizador de `ω` é fator [KNOWN: Connes, 1973, cap. 3], o que
    `o_centralizador_e_fator` (em `OCentralizadorDeCuntz`) dá para este `ω`, e com `Δ_ω` igual ao `Δ`
    daqui pela unicidade da decomposição polar [KNOWN]; `S(M) = ⋂_φ Sp(Δ_φ)` percorre todos os
    estados normais fiéis `φ` de `M` e não é tipado aqui [OPEN]; a inclusão `S(M) ⊆ Sp(Δ_ω)` vem da
    definição (o vácuo é separador, `ω` é normal e fiel) [KNOWN]. -/
def HipoteseDeConnes (S : Set ℂ) : Prop := S = espectroModular

/-- Para um conjunto `S ⊆ ℂ` com `S = espectroModular`: `S = {0} ∪ {2ᵏ}` e, para `q ∈ (0, 1)`,
    `S ∖ {0} = {qᵏ} ⇔ q = 1/2` [REAL]. O invariante `S(M)` e o tipo III não são tipados aqui [OPEN]. -/
theorem o_tipo_III_meio_dado_connes (S : Set ℂ) (hS : HipoteseDeConnes S) :
    S = {0} ∪ Set.range potDois ∧
    ∀ q : ℝ, 0 < q → q < 1 →
      (S \ {0} = Set.range (fun k : ℤ => ((q ^ k : ℝ) : ℂ)) ↔ q = 1 / 2) := by
  rw [hS]
  exact ⟨o_espectro_modular_de_cuntz, o_lambda_e_meio⟩

/-- ★★★★ O operador de Tomita de `(M, Ω)` na GNS de Cuntz, em dimensão infinita [REAL]:
    (i) o vácuo é separador para `M`;
    (ii) `J` é involução antiunitária, `JΩ = Ω`, e `J M J ⊆ M′`;
    (iii) o fecho do operador de Tomita (na ⋆-álgebra e em `M`) é `J Δ^{1/2}`, com `Δ^{1/2}` dado
         pela transformada limitada `(T, B)`, `T² + B² = 1`;
    (iv) em cada autoespaço do calibre `U_{−t}` age como `(2^{−k})^{it}` (lê-se `Δ^{it} = U_{−t}`);
    (v) `Sp(Δ) = {0} ∪ {2ᵏ}` e `λ = 1/2`. -/
theorem o_tomita_de_cuntz :
    (∀ X ∈ M, X vacuo = 0 → X = 0) ∧
    (∀ u w : HGNS, ⟪J u, J w⟫_ℂ = ⟪w, u⟫_ℂ) ∧ (∀ u, J (J u) = u) ∧ J vacuo = vacuo ∧
    (∀ x ∈ M, conjJ x ∈ M.commutant) ∧
    T * T + B * B = 1 ∧
    closure (grafoTomita (algCuntz : Set (HGNS →L[ℂ] HGNS))) = grafoJDelta ∧
    closure (grafoTomita (M : Set (HGNS →L[ℂ] HGNS))) = grafoJDelta ∧
    (∀ (k : ℤ) (ξ : HGNS) (t : ℝ), P k ξ = ξ →
      U (-t) ξ = Complex.exp (((t * Real.log (dR k * dR k) : ℝ) : ℂ) * Complex.I) • ξ) ∧
    espectroModular = {0} ∪ Set.range potDois ∧
    (∀ q : ℝ, 0 < q → q < 1 →
      (espectroModular \ {0} = Set.range (fun k : ℤ => ((q ^ k : ℝ) : ℂ)) ↔ q = 1 / 2)) :=
  ⟨fun _ hX h0 => o_vacuo_e_separador hX h0, inner_J, J_J, J_vacuo,
    fun _ hx => J_M_J_no_comutante hx, TT_BB, o_fecho_do_operador_de_tomita,
    o_operador_de_tomita_de_M, fun _ _ t hξ => (o_grupo_modular_e_o_calibre hξ t).2,
    o_espectro_modular_de_cuntz, o_lambda_e_meio⟩

end TGLExt.OTomitaDeCuntz
