import TGLExt.AFronteiraEODominio
import TGLExt.OGrupoModularPeloResolvente
import TGLExt.OInvarianteDeConnesDeCuntz

/-!
# A parede do cociclo lida no domínio: o invariante de Connes de Cuntz pelos resolventes

Sobre `AFronteiraEODominio`, `OGrupoModularPeloResolvente` e `OInvarianteDeConnesDeCuntz`.
`R_ψ = (1 + Δ_ψ)⁻¹` é o resolvente do estado `ψ = ⟨ξ, ·ξ⟩` de `M`, `ξ` cíclico e separador.

## O que se prova SEM CONDIÇÃO

1. ★★★★ `o_espectro_do_resolvente_do_vacuo`: `σ(R_ω) = {0} ∪ {(1 + z)⁻¹ : z ∈ {0} ∪ {2ᵏ}}`,
   isto é `{0, 1} ∪ {1/(1 + 2ᵏ)}`: o espectro modular do vácuo lido num operador LIMITADO.
2. ★★★★ `o_grupo_modular_de_cada_estado_de_cuntz`: para todo `ξ` cíclico e separador há uma
   família unitária `U_t`, com `U_0 = 1` e `U_{s+t} = U_s U_t`, fortemente contínua, que comuta
   com `R_ψ`; o enunciado não diz qual, e a família constante `U_t = 1` também o cumpre. A prova
   usa `U_t = grupoModular` (`Δ_ψ^{it}`), que cumpre `U_t (g(R)η) = h_t(R)η` (`o_grupo_na_janela`).
3. ★★★ `o_resolvente_no_vacuo` e `o_resolvente_fora_do_vacuo`: `1/(1 + 2ᵏ) ∈ σ(R_ψ)` no vácuo e
   nos vetores `w u k Ω`, com `k ∈ M` auto-adjunto tal que `k S_{μ₀} = c S_{μ₀}` (`c ≠ 0` real),
   `u ∈ M` unitário e `w ∈ M′` isometria.

## A parede, em teorema

`HipoteseDoResolvente`: para todo estado fiel `ψ` e todo `k`, `1/(1 + 2ᵏ) ∈ σ(R_ψ)`, uma
afirmação sobre o espectro de um operador LIMITADO (o da Mathlib).
* ★★★★ `o_cociclo_da_o_resolvente`: `HipoteseDoCociclo` implica `HipoteseDoResolvente`;
* ★★★★ `a_parede_no_resolvente_e_exata`: `HipoteseDoResolvente ⟺ S(M) = {0} ∪ {2ᵏ}`;
* ★★★★ `o_tipo_III_meio_dado_o_resolvente`: com ela, `S(M) = {0} ∪ {2ᵏ}` e `λ = 1/2`.

[OPEN]: `HipoteseDoResolvente` e `HipoteseDoCociclo` não são provadas. A rota da literatura pede o
teorema de Tomita para cada `ψ` (`U_t M U_t* = M`) e o cociclo de Connes `(Dψ : Dω)_t ∈ M` (via a
matriz 2×2; Connes 1973), que transporta os pontos `2ᵏ` de `Sp(Δ_ω)` para `Sp(Δ_ψ)`.
-/

set_option autoImplicit false
set_option linter.unusedSectionVars false

namespace TGLExt.ACotaDoCocicloNoResolvente

open TGLExt.OTipoIIIDeCuntz TGLExt.OFechoDeVonNeumann
open TGLExt.OEstadoKMSDeCuntz hiding diag
open TGLExt.OGNSDeCuntz hiding P P_vec
open TGLExt.OFatorDeCuntz TGLExt.OCalculoDoCalibre
open TGLExt.OVacuoSeparadorDeCuntz TGLExt.OConjugacaoModularDeCuntz TGLExt.OTomitaDeCuntz
open TGLExt.OCentralizadorDeCuntz TGLExt.OTomitaDeCadaEstado TGLExt.OInvarianteDeConnesDeCuntz
open TGLExt.AFronteiraEODominio TGLExt.OGrupoModularPeloResolvente
open scoped InnerProductSpace
open Filter Topology

/-- A leitura do espectro modular no resolvente: `z ↦ (1 + z)⁻¹`. -/
noncomputable def leitura (z : ℂ) : ℂ := (1 + z)⁻¹

theorem potDois_ne (k : ℤ) : potDois k ≠ -1 := by
  intro h
  have h1 := congrArg Complex.re h
  rw [potDois, Complex.ofReal_re, Complex.neg_re, Complex.one_re] at h1
  have : (0 : ℝ) < (2 : ℝ) ^ k := zpow_pos (by norm_num) k
  linarith

theorem zero_ne : (0 : ℂ) ≠ -1 := by norm_num

/-! ## 1. O espectro do resolvente do vácuo -/

/-- `1/(1 + 2ⁿ) → 0`. -/
theorem leitura_tende_a_zero :
    Tendsto (fun n : ℕ => leitura (potDois n)) atTop (𝓝 0) := by
  have e : (fun n : ℕ => leitura (potDois n)) = fun n : ℕ => (((1 + (2 : ℝ) ^ n)⁻¹ : ℝ) : ℂ) := by
    funext n
    simp [leitura, potDois]
  rw [e]
  have hr : Tendsto (fun n : ℕ => (1 + (2 : ℝ) ^ n)⁻¹) atTop (𝓝 0) :=
    tendsto_inv_atTop_zero.comp
      (tendsto_atTop_add_const_left _ _ (tendsto_pow_atTop_atTop_of_one_lt one_lt_two))
  have := (Complex.continuous_ofReal.tendsto 0).comp hr
  rw [Complex.ofReal_zero] at this
  exact this

/-- ★★★★ O ESPECTRO DO RESOLVENTE DO VÁCUO: `σ(R_ω) = {0} ∪ {(1 + z)⁻¹ : z ∈ {0} ∪ {2ᵏ}}`. -/
theorem o_espectro_do_resolvente_do_vacuo :
    spectrum ℂ (resolvente M vacuo) = {0} ∪ leitura '' ({0} ∪ Set.range potDois) := by
  ext μ
  constructor
  · intro hμ
    by_cases h0 : μ = 0
    · exact Or.inl h0
    · right
      have h1 := (o_espectro_do_resolvente M vacuo h0).mp hμ
      rw [o_espectro_do_vacuo] at h1
      refine ⟨μ⁻¹ - 1, h1, ?_⟩
      rw [leitura, add_sub_cancel, inv_inv]
  · rintro (h0 | ⟨z, hz, rfl⟩)
    · rw [Set.mem_singleton_iff] at h0
      subst h0
      refine (spectrum.isClosed (𝕜 := ℂ) (resolvente M vacuo)).mem_of_tendsto
        leitura_tende_a_zero (Eventually.of_forall fun n => ?_)
      have hz : potDois n ∈ espectroDe M vacuo := by
        rw [o_espectro_do_vacuo]
        exact Or.inr ⟨n, rfl⟩
      exact ((o_espectro_pelo_resolvente M vacuo _).mp hz).2
    · have hz' : z ∈ espectroDe M vacuo := by rw [o_espectro_do_vacuo]; exact hz
      exact ((o_espectro_pelo_resolvente M vacuo z).mp hz').2

/-- ★★★ `1/(1 + 2ᵏ) ∈ σ(R_ω)`. -/
theorem o_resolvente_no_vacuo (k : ℤ) : leitura (potDois k) ∈ spectrum ℂ (resolvente M vacuo) := by
  rw [o_espectro_do_resolvente_do_vacuo]
  exact Or.inr ⟨potDois k, Or.inr ⟨k, rfl⟩, rfl⟩

/-- ★★★ `1/(1 + 2ᵏ) ∈ σ(R_ψ)` para `ξ = w u k Ω`, `ψ = ω(k u* · u k)`, com `k ∈ M` auto-adjunto,
    `k S_{μ₀} = c S_{μ₀}` (`c ≠ 0` real), `u ∈ M` unitário e `w ∈ M′` isometria. -/
theorem o_resolvente_fora_do_vacuo {k u w : HGNS →L[ℂ] HGNS} (hk : k ∈ M) (hks : star k = k)
    {μ0 : List Bool} {c : ℝ} (hc : c ≠ 0) (hkμ : k * Sw μ0 = (c : ℂ) • Sw μ0)
    (hu : u ∈ M) (hu1 : star u * u = 1) (hu2 : u * star u = 1)
    (hw : w ∈ M.commutant) (hw1 : star w * w = 1) (j : ℤ) :
    leitura (potDois j) ∈ spectrum ℂ (resolvente M (w (u (k vacuo)))) := by
  have h := (a_parede_fora_do_vacuo hk hks hc hkμ hu hu1 hu2 hw hw1).2 (Or.inr ⟨j, rfl⟩)
  exact ((o_espectro_pelo_resolvente M _ _).mp h).2

/-! ## 2. O grupo modular de cada estado fiel de Cuntz -/

/-- ★★★★ Para todo `ξ` cíclico e separador de `M` há uma família `U_t` unitária, com `U_0 = 1`,
    `U_{s+t} = U_s U_t`, `U_t* = U_{−t}`, fortemente contínua, que comuta com o resolvente. A
    testemunha da prova é `grupoModular` (`Δ_ψ^{it}`, ver `o_grupo_na_janela`); o enunciado não
    inclui essa identidade, e a família constante `U_t = 1` também o satisfaz. -/
theorem o_grupo_modular_de_cada_estado_de_cuntz {ξ : HGNS} (hc : Ciclico M ξ)
    (hs : Separador M ξ) :
    ∃ U : ℝ → (HGNS →L[ℂ] HGNS),
      U 0 = 1 ∧ (∀ s t, U (s + t) = U s * U t) ∧
      (∀ t, star (U t) * U t = 1 ∧ star (U t) = U (-t) ∧ U t * star (U t) = 1) ∧
      (∀ v, Continuous fun t : ℝ => U t v) ∧
      (∀ t, resolvente M ξ * U t = U t * resolvente M ξ) :=
  ⟨grupoModular hc hs, o_grupo_no_zero hc hs, a_lei_do_grupo hc hs, o_grupo_e_unitario hc hs,
    continuidade_forte hc hs, o_grupo_comuta_com_o_resolvente hc hs⟩

/-! ## 3. A parede no resolvente -/

/-- [OPEN] PAREDE (no domínio), hipótese não provada: todo estado normal fiel `ψ = ⟨ξ, ·ξ⟩` de `M` tem `1/(1 + 2ᵏ)` no
    espectro do seu resolvente LIMITADO `R_ψ = (1 + Δ_ψ)⁻¹`, para todo `k ∈ ℤ`. -/
def HipoteseDoResolvente : Prop :=
  ∀ ξ : HGNS, Ciclico M ξ → Separador M ξ → ∀ k : ℤ,
    leitura (potDois k) ∈ spectrum ℂ (resolvente M ξ)

/-- ★★★★ O COCICLO DÁ O RESOLVENTE: a `HipoteseDoCociclo` (auto-operadores) implica a
    `HipoteseDoResolvente` (espectro limitado). -/
theorem o_cociclo_da_o_resolvente (h : HipoteseDoCociclo) : HipoteseDoResolvente := by
  intro ξ hc hs k
  have h1 : potDois k ∈ espectroDe M ξ := o_criterio_dos_autooperadores M (h ξ hc hs k)
  exact ((o_espectro_pelo_resolvente M ξ _).mp h1).2

/-- ★★★★ A PAREDE NO RESOLVENTE É EXATA: ela vale se e só se `S(M) = {0} ∪ {2ᵏ}`. -/
theorem a_parede_no_resolvente_e_exata :
    HipoteseDoResolvente ↔ invarianteS M = {0} ∪ Set.range potDois := by
  constructor
  · intro h
    apply le_antisymm o_invariante_de_connes_de_cuntz.2.2
    rintro z (h0 | ⟨k, rfl⟩)
    · rw [Set.mem_singleton_iff] at h0
      subst h0
      exact o_invariante_de_connes_de_cuntz.1
    · intro ξ hc hs
      exact (o_espectro_pelo_resolvente M ξ _).mpr ⟨potDois_ne k, h ξ hc hs k⟩
  · intro h ξ hc hs k
    have hk : potDois k ∈ invarianteS M := by rw [h]; exact Or.inr ⟨k, rfl⟩
    exact ((o_espectro_pelo_resolvente M ξ _).mp (hk ξ hc hs)).2

/-- ★★★★ O TIPO III_½ DADO O RESOLVENTE: com a `HipoteseDoResolvente`, `S(M) = {0} ∪ {2ᵏ}` e
    o único `λ ∈ (0, 1)` com `S(M) ∖ {0} = {λᵏ}` é `1/2`. -/
theorem o_tipo_III_meio_dado_o_resolvente (h : HipoteseDoResolvente) :
    invarianteS M = {0} ∪ Set.range potDois ∧
    ∀ q : ℝ, 0 < q → q < 1 →
      (invarianteS M \ {0} = Set.range (fun k : ℤ => ((q ^ k : ℝ) : ℂ)) ↔ q = 1 / 2) := by
  have hS := a_parede_no_resolvente_e_exata.mp h
  refine ⟨hS, fun q hq0 hq1 => ?_⟩
  rw [hS, ← o_espectro_modular_de_cuntz]
  exact o_lambda_e_meio q hq0 hq1

/-! ## 4. Resumo -/

/-- ★★★★ A PAREDE DO COCICLO NO DOMÍNIO:
    (i) `σ(R_ω) = {0} ∪ {(1 + z)⁻¹ : z ∈ Sp(Δ_ω)}` para o vácuo;
    (ii) `z ∈ S(M)` se e só se, para todo `ξ` cíclico e separador, `z ≠ −1` e
    `(1 + z)⁻¹ ∈ σ(R_ψ)`;
    (iii) para todo `ξ` cíclico e separador há um grupo unitário fortemente contínuo a um
    parâmetro que comuta com `R_ψ` (a prova usa `grupoModular`);
    (iv) `HipoteseDoCociclo → HipoteseDoResolvente`, e
    `HipoteseDoResolvente ⟺ S(M) = {0} ∪ {2ᵏ}`. -/
theorem a_cota_do_cociclo_no_resolvente :
    spectrum ℂ (resolvente M vacuo) = {0} ∪ leitura '' ({0} ∪ Set.range potDois) ∧
    invarianteS M = {z | ∀ ξ : HGNS, Ciclico M ξ → Separador M ξ →
      z ≠ -1 ∧ (1 + z)⁻¹ ∈ spectrum ℂ (resolvente M ξ)} ∧
    (∀ ξ : HGNS, Ciclico M ξ → Separador M ξ → ∃ U : ℝ → (HGNS →L[ℂ] HGNS),
      U 0 = 1 ∧ (∀ s t, U (s + t) = U s * U t) ∧
      (∀ t, star (U t) * U t = 1 ∧ star (U t) = U (-t) ∧ U t * star (U t) = 1) ∧
      (∀ v, Continuous fun t : ℝ => U t v) ∧
      (∀ t, resolvente M ξ * U t = U t * resolvente M ξ)) ∧
    (HipoteseDoCociclo → HipoteseDoResolvente) ∧
    (HipoteseDoResolvente ↔ invarianteS M = {0} ∪ Set.range potDois) :=
  ⟨o_espectro_do_resolvente_do_vacuo, o_invariante_pelos_resolventes M,
    fun _ hc hs => o_grupo_modular_de_cada_estado_de_cuntz hc hs, o_cociclo_da_o_resolvente,
    a_parede_no_resolvente_e_exata⟩

end TGLExt.ACotaDoCocicloNoResolvente
