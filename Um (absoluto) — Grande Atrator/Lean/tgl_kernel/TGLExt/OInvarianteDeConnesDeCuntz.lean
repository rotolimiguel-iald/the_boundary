import TGLExt.OCentralizadorDeCuntz
import TGLExt.OTomitaDeCadaEstado

/-!
# O invariante de Connes de Cuntz, INTRÍNSECO: `S(M) = ⋂_ψ Sp(Δ_ψ)`; `0, 1 ∈ S(M)`,
# `S(M) ⊆ {0} ∪ {2ᵏ}`, e a parede do cociclo

Sobre `OCentralizadorDeCuntz` e `OTomitaDeCadaEstado`. `S(M)` é o conjunto
`invarianteS M = ⋂ Sp(Δ_ψ)`, sobre os estados `ψ = ⟨ξ, ·ξ⟩` com `ξ` cíclico e separador, cada um
com o seu operador modular `Δ_ψ = S_ψ* S̄_ψ`. O vácuo é cíclico e separador, logo `M` está em
forma padrão e esses são todos os estados normais fiéis de `M` [KNOWN: Haagerup, 1975].

## O que se prova SEM CONDIÇÃO

1. ★★★★ `o_espectro_do_vacuo`: o operador modular intrínseco do vácuo tem
   `Sp(Δ_ω) = {0} ∪ {2ᵏ}`: o resolvente `R = c·T²(c − T²)⁻¹` sai do resolvente de `T²` (o de
   `OTomitaDeCuntz`), e os monômios `S_μS_ν*Ω` são autovetores (`autovetor_vacuo`).
2. ★★★★ `zero_em_todo_estado`: para TODO estado fiel `ψ`, `0 ∈ Sp(Δ_ψ)`. As isometrias de
   Cuntz dão palavras `μ` com `‖S_μ*ξ‖² ≤ 2^{−n}‖ξ‖²` (`palavra_pequena`) e `‖S_μξ‖ = ‖ξ‖`.
   Logo `0 ∈ S(M)`. Como `M` é fator, isso é o tipo III (não semifinito) pela
   classificação de Connes [KNOWN: Connes, 1973]; o tipo III não é tipado no kernel [OPEN].
3. ★★★★ `o_invariante_de_connes_de_cuntz`: `0 ∈ S(M)`, `1 ∈ S(M)` e `S(M) ⊆ {0} ∪ {2ᵏ}`.
4. ★★★★ `se_e_III_lambda_entao_lambda_e_potencia_de_meio`: se `S(M) ∖ {0} = {qᵏ}` com
   `0 < q < 1` (tipo III_q), então `q = (1/2)ⁿ` para algum `n ≥ 1`. Pelo item 3, `S(M)` não é `[0, ∞)` (não é III_1); um III_λ com
   `λ ∈ (0, 1)` tem `λ ∈ {1/2, 1/4, 1/8, …}`; o caso III_0 não é excluído sem condição.

## A parede, em teorema

`HipoteseDoCociclo`: todo estado normal fiel `ψ` tem, para cada `k`, auto-operadores aproximados
de razão `2ᵏ` (`AutooperadorAproximado`), uma afirmação sobre `M` e `ψ`, sem operador ilimitado.
Na literatura, `2ᵏ ∈ Sp(Δ_ψ)` para todo estado normal fiel vem do cociclo de Radon–Nikodym
`(Dψ : Dω)_t` [KNOWN: Connes, 1973]; o cociclo pede `Δ_ψ^{it}` (teorema de Stone e cálculo
funcional ilimitado, fora da Mathlib), e a hipótese não é demonstrada aqui [OPEN].
* ★★★ `o_cociclo_no_vacuo`: ela VALE para `ψ = ω` (auto-operadores exatos `S_μS_ν*`).
* ★★★★ `a_parede_fora_do_vacuo`: ela VALE também em toda a família `ψ = ω(k u* · u k)`, com
  `k ∈ M` auto-adjunto e diagonal (`k S_{μ₀} = c S_{μ₀}`, `c ≠ 0` real), `u ∈ M` unitário, e em todo vetor
  `w u k Ω` com `w ∈ M′` isometria: o auto-operador anda pelo estado, pela órbita unitária e
  pelos operadores que comutam com ele (`OTomitaDeCadaEstado`, seção 7). Para os estados fiéis
  que não se escrevem assim, a propriedade fica [OPEN].
* ★★★★ `o_tipo_III_meio_dado_o_cociclo`: com ela, `S(M) = {0} ∪ {2ᵏ}` e `λ = 1/2`.
* `hipotese_de_connes_do_cociclo`: ela dá `HipoteseDeConnes (S(M))` e `HipoteseDeConnesGeral (S(M))`.
-/

set_option autoImplicit false
set_option linter.unusedSectionVars false

namespace TGLExt.OInvarianteDeConnesDeCuntz

open TGLExt.OTipoIIIDeCuntz TGLExt.OFechoDeVonNeumann
open TGLExt.OEstadoKMSDeCuntz hiding diag
open TGLExt.OGNSDeCuntz hiding P P_vec
open TGLExt.OFatorDeCuntz TGLExt.OCalculoDoCalibre
open TGLExt.OVacuoSeparadorDeCuntz TGLExt.OConjugacaoModularDeCuntz TGLExt.OTomitaDeCuntz
open TGLExt.OCentralizadorDeCuntz TGLExt.OTomitaDeCadaEstado
open scoped InnerProductSpace ComplexOrder

/-! ## 1. O vácuo no quadro geral -/

theorem vacuo_ne : vacuo ≠ 0 := vec_ne_zero ([], [])

theorem separador_vacuo : Separador M vacuo := fun _ hx h0 => o_vacuo_e_separador hx h0

theorem ciclico_vacuo : Ciclico M vacuo := by
  intro η h
  apply ext_inner_vec
  intro m
  rw [inner_zero_left, ← opM_vacuo]
  exact h (opM m) (opM_mem m)

theorem grafoS_vacuo : grafoS M vacuo = grafoTomita (M : Set (HGNS →L[ℂ] HGNS)) := by
  ext p
  constructor
  · rintro ⟨x, hx, rfl⟩
    exact ⟨x, hx, rfl⟩
  · rintro ⟨x, hx, rfl⟩
    exact ⟨x, hx, rfl⟩

/-- O fecho do operador de Tomita do vácuo é `J Δ^{1/2}` (de `OTomitaDeCuntz`). -/
theorem fecho_vacuo : closure (grafoS M vacuo) = grafoJDelta := by
  rw [grafoS_vacuo, o_operador_de_tomita_de_M]

theorem inner_J_dir (a b : HGNS) : ⟪a, J b⟫_ℂ = ⟪b, J a⟫_ℂ := by
  rw [← inner_conj_symm a (J b), inner_J_esq, inner_conj_symm]

/-! ## 2. Os autovetores do vácuo -/

theorem peso_troca_dR (m : Mono) : peso (troca m) = dR (lag m) := by
  rw [peso, lag_troca]
  rfl

/-- `(S_ν S_μ* Ω, 2^{−|μ|+|ν|} S_μ S_ν* Ω)` está no gráfico do adjunto `S*` do vácuo. -/
theorem adjunto_vacuo (m : Mono) :
    (vec (troca m), (((2 : ℝ) ^ (-lag m) : ℝ) : ℂ) • vec m) ∈ grafoAdj M vacuo := by
  intro y hy
  obtain ⟨η0, h1, h2⟩ := tomita_M hy
  show ⟪star y vacuo, vec (troca m)⟫_ℂ = ⟪(((2 : ℝ) ^ (-lag m) : ℝ) : ℂ) • vec m, y vacuo⟫_ℂ
  have key : peso (troca m) * bR (lag m) = (2 : ℝ) ^ (-lag m) * tR (lag m) := by
    rw [peso_troca_dR, bR, ← mul_assoc, dR_quadrado]
  have key' : ((peso (troca m) : ℝ) : ℂ) * ((bR (lag m) : ℝ) : ℂ) =
      (((2 : ℝ) ^ (-lag m) : ℝ) : ℂ) * ((tR (lag m) : ℝ) : ℂ) := by
    rw [← Complex.ofReal_mul, ← Complex.ofReal_mul, key]
  have eL : ⟪J (B η0), vec (troca m)⟫_ℂ =
      ((peso (troca m) : ℝ) : ℂ) * ((bR (lag m) : ℝ) : ℂ) * ⟪vec m, η0⟫_ℂ := by
    rw [inner_J_esq, J_vec, troca_troca, inner_smul_left, ← inner_B, B_vec, inner_smul_left]
    simp only [Complex.conj_ofReal]
    ring
  have eR : ⟪(((2 : ℝ) ^ (-lag m) : ℝ) : ℂ) • vec m, T η0⟫_ℂ =
      (((2 : ℝ) ^ (-lag m) : ℝ) : ℂ) * ((tR (lag m) : ℝ) : ℂ) * ⟪vec m, η0⟫_ℂ := by
    rw [inner_smul_left, ← inner_T, T_vec, inner_smul_left]
    simp only [Complex.conj_ofReal]
    ring
  rw [← h2, ← h1, eL, eR, key']


/-- ★★★ `S_μS_ν*Ω` é autovetor do operador modular intrínseco do vácuo, com autovalor
    `2^{−(|μ|−|ν|)}`. -/
theorem autovetor_vacuo (m : Mono) :
    (vec m, (((2 : ℝ) ^ (-lag m) : ℝ) : ℂ) • vec m) ∈ grafoModular M vacuo := by
  refine ⟨vec (troca m), subset_closure ⟨opM m, opM_mem m, ?_⟩, adjunto_vacuo m⟩
  rw [opM_vacuo, star_opM, opM_vacuo]
  rfl

/-! ## 3. O adjunto do vácuo determina `Δ` -/

/-- Se `(J B η₁, ζ)` está no gráfico de `S*` do vácuo, então `T ζ = B² η₁`. -/
theorem adjunto_caracteriza {η1 ζ : HGNS} (h : (J (B η1), ζ) ∈ grafoAdj M vacuo) :
    T ζ = B (B η1) := by
  apply ext_inner_vec
  intro m
  have hm : ⟪star (opM m) vacuo, J (B η1)⟫_ℂ = ⟪ζ, opM m vacuo⟫_ℂ := h (opM m) (opM_mem m)
  rw [star_opM, opM_vacuo, opM_vacuo] at hm
  change ⟪vec (troca m), J (B η1)⟫_ℂ = ⟪ζ, vec m⟫_ℂ at hm
  rw [inner_J_dir, J_vec, troca_troca, inner_smul_right, inner_B, B_vec, inner_smul_right] at hm
  rw [inner_T, T_vec, inner_smul_right, ← hm, inner_B, B_vec, inner_smul_right, inner_B, B_vec,
    inner_smul_right, peso_troca_dR]
  simp only [bR, Complex.ofReal_mul]
  ring

/-! ## 4. O resolvente do vácuo -/

/-- Um `G` que inverte `B² − z T²` e comuta com `T` dá o resolvente `R = T² G` de `Δ_ω`. -/
theorem resolvente_de {z : ℂ} (G : HGNS →L[ℂ] HGNS) (hGT : G * T = T * G)
    (hG : (B * B - z • (T * T)) * G = 1) (hG' : G * (B * B - z • (T * T)) = 1) :
    Resolvente M vacuo z := by
  have hTB : ∀ u, B (B (T u)) = T (B (B u)) := fun u => by
    have h1 : ∀ w, B (T w) = T (B w) := fun w =>
      (congrArg (fun X : HGNS →L[ℂ] HGNS => X w) T_comuta_B).symm
    rw [h1, h1]
  refine ⟨T * T * G, fun v => ?_, fun p hp => ?_⟩
  · refine ⟨J (B (T (G v))), ?_, ?_⟩
    · rw [fecho_vacuo]
      exact ⟨T (G v), rfl⟩
    · intro y hy
      obtain ⟨η0, h1, h2⟩ := tomita_M hy
      show ⟪star y vacuo, J (B (T (G v)))⟫_ℂ = ⟪z • (T * T * G) v + v, y vacuo⟫_ℂ
      rw [← h2, ← h1, inner_J, ← inner_B, ← inner_T]
      congr 1
      have hv : B (B (G v)) - z • T (T (G v)) = v :=
        congrArg (fun X : HGNS →L[ℂ] HGNS => X v) hG
      rw [hTB]
      congr 1
      exact sub_eq_iff_eq_add'.mp hv
  · obtain ⟨θ, hp1, hp2⟩ := hp
    rw [fecho_vacuo] at hp1
    obtain ⟨η1, he⟩ := hp1
    have hp1' : p.1 = T η1 := (congrArg Prod.fst he).symm
    have hθ : θ = J (B η1) := (congrArg Prod.snd he).symm
    rw [hθ] at hp2
    have hTz : T p.2 = B (B η1) := adjunto_caracteriza hp2
    have hGTv : ∀ u, T (G u) = G (T u) := fun u =>
      (congrArg (fun X : HGNS →L[ℂ] HGNS => X u) hGT).symm
    have hv' : G (B (B (T η1)) - z • T (T (T η1))) = T η1 :=
      congrArg (fun X : HGNS →L[ℂ] HGNS => X (T η1)) hG'
    rw [hp1']
    show T (T (G (p.2 - z • T η1))) = T η1
    rw [hGTv, hGTv, map_sub, map_sub, map_smul, map_smul, hTz, ← hTB]
    exact hv'

/-- `B² = 1 − T²`. -/
theorem BB_eq : B * B = 1 - T * T := eq_sub_of_add_eq' TT_BB

/-- ★★★★ O RESOLVENTE DO VÁCUO: fora de `{0} ∪ {2ᵏ}`, `Δ_ω` tem resolvente limitado. -/
theorem resolvente_vacuo {z : ℂ} (hz : z ∉ ({0} ∪ Set.range potDois : Set ℂ)) :
    Resolvente M vacuo z := by
  by_cases h1 : z = -1
  · subst h1
    have e : B * B - (-1 : ℂ) • (T * T) = 1 := by
      rw [neg_smul, one_smul, sub_neg_eq_add, add_comm, TT_BB]
    exact resolvente_de 1 (by rw [one_mul, mul_one]) (by rw [e, mul_one]) (by rw [e, mul_one])
  · have h1z : (1 + z) ≠ 0 := fun h => h1 (by linear_combination h)
    set c : ℂ := (1 + z)⁻¹ with hc
    have hns : c ∉ spectrum ℂ (T * T) := by
      intro hs
      apply hz
      rw [← o_espectro_modular_de_cuntz]
      exact ⟨h1, hs⟩
    have hu : IsUnit (algebraMap ℂ (HGNS →L[ℂ] HGNS) c - T * T) := spectrum.notMem_iff.mp hns
    set V := algebraMap ℂ (HGNS →L[ℂ] HGNS) c - T * T with hV
    set W : HGNS →L[ℂ] HGNS := ↑hu.unit⁻¹ with hW
    have hVW : V * W = 1 := hu.mul_val_inv
    have hWV : W * V = 1 := hu.val_inv_mul
    have hTV : T * V = V * T := by
      rw [hV, mul_sub, sub_mul, Algebra.algebraMap_eq_smul_one, mul_smul_comm, smul_mul_assoc,
        mul_one, one_mul, mul_assoc]
    have hTW : W * T = T * W := by
      calc W * T = W * T * (V * W) := by rw [hVW, mul_one]
        _ = W * (T * V) * W := by simp only [mul_assoc]
        _ = W * (V * T) * W := by rw [hTV]
        _ = (W * V) * T * W := by simp only [mul_assoc]
        _ = T * W := by rw [hWV, one_mul]
    have hBz : B * B - z • (T * T) = (1 + z) • V := by
      rw [BB_eq, hV, Algebra.algebraMap_eq_smul_one, smul_sub, smul_smul, hc,
        mul_inv_cancel₀ h1z, one_smul, add_smul, one_smul]
      abel
    refine resolvente_de (c • W) ?_ ?_ ?_
    · rw [smul_mul_assoc, hTW, mul_smul_comm]
    · rw [hBz, smul_mul_smul_comm, hc, mul_inv_cancel₀ h1z, one_smul, hVW]
    · rw [hBz, smul_mul_smul_comm, hc, inv_mul_cancel₀ h1z, one_smul, hWV]

/-! ## 5. O zero em todo estado fiel -/

/-- `‖S₀*w‖² + ‖S₁*w‖² = ‖w‖²` (a relação de Cuntz). -/
theorem soma_das_letras (w : HGNS) :
    ‖star (S false) w‖ ^ 2 + ‖star (S true) w‖ ^ 2 = ‖w‖ ^ 2 := by
  have h1 : ⟪w, (S false * star (S false) + S true * star (S true)) w⟫_ℂ = ⟪w, w⟫_ℂ :=
    congrArg (fun X : HGNS →L[ℂ] HGNS => ⟪w, X w⟫_ℂ) cuntz_soma
  rw [add_apply, inner_add_right] at h1
  have h2 := congrArg (fun z : ℂ => RCLike.re z) h1
  simp only [map_add] at h2
  have e : ∀ b : Bool, RCLike.re ⟪w, (S b * star (S b)) w⟫_ℂ = ‖star (S b) w‖ ^ 2 := fun b => by
    rw [show (S b * star (S b)) w = S b (star (S b) w) from rfl, ← inner_star_esq,
      inner_self_eq_norm_sq]
  rw [e, e, inner_self_eq_norm_sq] at h2
  exact h2

/-- ★★★ PALAVRAS PEQUENAS: para todo `ξ` e todo `n` há uma palavra `μ` com
    `‖S_μ*ξ‖² ≤ 2^{−n}‖ξ‖²`. -/
theorem palavra_pequena (ξ : HGNS) (n : ℕ) :
    ∃ μ : List Bool, ‖star (Sw μ) ξ‖ ^ 2 ≤ (1 / 2 : ℝ) ^ n * ‖ξ‖ ^ 2 := by
  induction n with
  | zero => exact ⟨[], by simp [Sw]⟩
  | succ n ih =>
    obtain ⟨μ, hμ⟩ := ih
    have hs := soma_das_letras (star (Sw μ) ξ)
    have e : ∀ b : Bool, star (Sw (μ ++ [b])) ξ = star (S b) (star (Sw μ) ξ) := fun b => by
      rw [Sw_append, star_mul]
      simp [Sw]
    have hp : (1 / 2 : ℝ) ^ (n + 1) * ‖ξ‖ ^ 2 = (1 / 2) * ((1 / 2 : ℝ) ^ n * ‖ξ‖ ^ 2) := by ring
    by_cases h0 : ‖star (S false) (star (Sw μ) ξ)‖ ^ 2 ≤ ‖star (Sw μ) ξ‖ ^ 2 / 2
    · refine ⟨μ ++ [false], ?_⟩
      rw [e, hp]
      linarith
    · refine ⟨μ ++ [true], ?_⟩
      rw [e, hp]
      push Not at h0
      linarith

theorem isometria_palavra (μ : List Bool) (ξ : HGNS) : ‖Sw μ ξ‖ ^ 2 = ‖ξ‖ ^ 2 := by
  have e : star (Sw μ) (Sw μ ξ) = ξ := by
    have h := iso_comp μ μ rfl
    rw [if_pos rfl] at h
    exact congrArg (fun X : HGNS →L[ℂ] HGNS => X ξ) h
  rw [← inner_self_eq_norm_sq (𝕜 := ℂ) (Sw μ ξ), ← inner_self_eq_norm_sq (𝕜 := ℂ) ξ,
    ← inner_star_dir (Sw μ) ξ (Sw μ ξ), e]

/-- ★★★★ O ZERO EM TODO ESTADO FIEL: para todo `ξ ≠ 0`, `0 ∈ Sp(Δ_ψ)`. -/
theorem zero_em_todo_estado {ξ : HGNS} (hξ : ξ ≠ 0) : (0 : ℂ) ∈ espectroDe M ξ := by
  apply zero_no_espectro M
  intro C
  have hpos : 0 < ‖ξ‖ ^ 2 := pow_pos (norm_pos_iff.mpr hξ) 2
  obtain ⟨D, hD⟩ : ∃ D : ℝ, D = max C 0 := ⟨_, rfl⟩
  have hD0 : 0 ≤ D := by rw [hD]; exact le_max_right _ _
  have hCD : C ≤ D := by rw [hD]; exact le_max_left _ _
  obtain ⟨n, hn⟩ := exists_pow_lt_of_lt_one (div_pos one_pos (by linarith) : (0 : ℝ) < 1 / (D + 1))
    (by norm_num : (1 / 2 : ℝ) < 1)
  obtain ⟨μ, hμ⟩ := palavra_pequena ξ n
  refine ⟨Sw μ, Sw_mem μ, ?_⟩
  rw [isometria_palavra]
  have hDn : D * (1 / 2 : ℝ) ^ n < 1 := by
    have h' : D * (1 / 2 : ℝ) ^ n ≤ D * (1 / (D + 1)) :=
      mul_le_mul_of_nonneg_left hn.le hD0
    have h'' : D * (1 / (D + 1)) < 1 := by
      rw [mul_one_div, div_lt_one (by linarith)]
      linarith
    linarith
  calc C * ‖star (Sw μ) ξ‖ ^ 2 ≤ D * ‖star (Sw μ) ξ‖ ^ 2 :=
        mul_le_mul_of_nonneg_right hCD (sq_nonneg _)
    _ ≤ D * ((1 / 2 : ℝ) ^ n * ‖ξ‖ ^ 2) := mul_le_mul_of_nonneg_left hμ hD0
    _ = (D * (1 / 2 : ℝ) ^ n) * ‖ξ‖ ^ 2 := by ring
    _ < 1 * ‖ξ‖ ^ 2 := mul_lt_mul_of_pos_right hDn hpos
    _ = ‖ξ‖ ^ 2 := one_mul _

/-! ## 6. O espectro do vácuo e o invariante de Connes -/

/-- ★★★★ O ESPECTRO DO OPERADOR MODULAR INTRÍNSECO DO VÁCUO: `Sp(Δ_ω) = {0} ∪ {2ᵏ}`. -/
theorem o_espectro_do_vacuo : espectroDe M vacuo = {0} ∪ Set.range potDois := by
  ext z
  constructor
  · intro hz
    by_contra hn
    exact hz (resolvente_vacuo hn)
  · rintro (h0 | ⟨k, rfl⟩)
    · rw [Set.mem_singleton_iff] at h0
      subst h0
      exact zero_em_todo_estado vacuo_ne
    · obtain ⟨m, hm, hne, -⟩ := P_nao_nulo (-k)
      have h := autovetor_vacuo m
      rw [hm, neg_neg] at h
      exact autovetor_no_espectro M h hne

/-- ★★★★ O INVARIANTE DE CONNES DE CUNTZ, SEM CONDIÇÃO: `0 ∈ S(M)`, `1 ∈ S(M)` e
    `S(M) ⊆ {0} ∪ {2ᵏ}`. -/
theorem o_invariante_de_connes_de_cuntz :
    (0 : ℂ) ∈ invarianteS M ∧ (1 : ℂ) ∈ invarianteS M ∧
    invarianteS M ⊆ {0} ∪ Set.range potDois := by
  refine ⟨fun ξ _ hs => zero_em_todo_estado (nao_nulo M hs vacuo_ne),
    fun ξ _ hs => um_no_espectro M (nao_nulo M hs vacuo_ne), ?_⟩
  intro z hz
  rw [← o_espectro_do_vacuo]
  exact hz vacuo ciclico_vacuo separador_vacuo

/-- ★★★★ SE `M` É DO TIPO III_λ, ENTÃO `λ = (1/2)ⁿ`, `n ≥ 1`: de `S(M) ∖ {0} = {qᵏ}` com
    `0 < q < 1` sai `q = (1/2)ⁿ` (sem condição). -/
theorem se_e_III_lambda_entao_lambda_e_potencia_de_meio (q : ℝ) (hq0 : 0 < q) (hq1 : q < 1)
    (h : invarianteS M \ {0} = Set.range (fun k : ℤ => ((q ^ k : ℝ) : ℂ))) :
    ∃ n : ℕ, 0 < n ∧ q = (1 / 2 : ℝ) ^ n := by
  have hq : ((q : ℝ) : ℂ) ∈ invarianteS M \ {0} := by
    rw [h]
    exact ⟨1, by simp⟩
  obtain ⟨hS, -⟩ := hq
  rcases o_invariante_de_connes_de_cuntz.2.2 hS with h0 | ⟨j, hj⟩
  · rw [Set.mem_singleton_iff, Complex.ofReal_eq_zero] at h0
    exact absurd h0 hq0.ne'
  · have hj' : (2 : ℝ) ^ j = q := Complex.ofReal_injective hj
    have hjneg : j < 0 := by
      by_contra hc
      push Not at hc
      have : (1 : ℝ) ≤ (2 : ℝ) ^ j := one_le_zpow₀ (by norm_num) hc
      linarith
    obtain ⟨n, rfl⟩ : ∃ n : ℕ, j = -(n : ℤ) := ⟨(-j).toNat, by omega⟩
    refine ⟨n, by omega, ?_⟩
    rw [← hj', zpow_neg, zpow_natCast, one_div, inv_pow]

/-! ## 7. A parede do cociclo -/

/-- PAREDE (o cociclo de Connes). Todo estado normal fiel `ψ = ⟨ξ, ·ξ⟩` de `M` tem, para cada
    `k ∈ ℤ` e cada `ε > 0`, um auto-operador aproximado de razão `2ᵏ`. Na literatura, o cociclo de Radon–Nikodym
    `(Dψ : Dω)_t` dá `Γ(σ^ψ) = Γ(σ^ω)`, e `Γ ⊆ log Sp(Δ_ψ)` [KNOWN: Connes, 1973, cap. 3]; o
    cociclo pede `Δ_ψ^{it}` para `Δ_ψ` ilimitado, e aqui a propriedade é hipótese [OPEN]. -/
def HipoteseDoCociclo : Prop :=
  ∀ ξ : HGNS, Ciclico M ξ → Separador M ξ → ∀ k : ℤ, ∀ ε : ℝ, 0 < ε →
    ∃ x, AutooperadorAproximado M ξ ((2 : ℝ) ^ k) ε x

/-- ★★★ A PAREDE VALE NO VÁCUO: `S_μS_ν*/‖S_μS_ν*Ω‖` é auto-operador exato de razão `2ᵏ`,
    `k = |ν| − |μ|`. -/
theorem o_cociclo_no_vacuo (k : ℤ) (ε : ℝ) (hε : 0 < ε) :
    ∃ x, AutooperadorAproximado M vacuo ((2 : ℝ) ^ k) ε x := by
  obtain ⟨m, hm, hne, -⟩ := P_nao_nulo (-k)
  have hpos : 0 < ‖vec m‖ := norm_pos_iff.mpr hne
  refine ⟨((‖vec m‖⁻¹ : ℝ) : ℂ) • opM m, autooperador_exato M
    (M.toStarSubalgebra.smul_mem (opM_mem m) ((‖vec m‖⁻¹ : ℝ) : ℂ)) ?_ ?_ hε.le⟩
  · show ‖((‖vec m‖⁻¹ : ℝ) : ℂ) • opM m vacuo‖ = 1
    rw [opM_vacuo, norm_smul, Complex.norm_real, Real.norm_eq_abs,
      abs_of_pos (inv_pos.mpr hpos), inv_mul_cancel₀ hpos.ne']
  · have h := adj_smul_real M (adjunto_vacuo m) ‖vec m‖⁻¹
    rw [hm, neg_neg] at h
    have e1 : star (((‖vec m‖⁻¹ : ℝ) : ℂ) • opM m) vacuo = ((‖vec m‖⁻¹ : ℝ) : ℂ) • vec (troca m) := by
      rw [star_smul, Complex.star_def, Complex.conj_ofReal, star_opM]
      show ((‖vec m‖⁻¹ : ℝ) : ℂ) • opM (troca m) vacuo = _
      rw [opM_vacuo]
    have e2 : (((‖vec m‖⁻¹ : ℝ) : ℂ) • opM m) vacuo = ((‖vec m‖⁻¹ : ℝ) : ℂ) • vec m := by
      show ((‖vec m‖⁻¹ : ℝ) : ℂ) • opM m vacuo = _
      rw [opM_vacuo]
    rw [e1, e2, smul_comm]
    exact h

/-! ## 8. A parede fora do vácuo: estados diagonais e órbita unitária -/

theorem lag_prefixo (μ0 : List Bool) (m : Mono) :
    lag ((μ0 ++ m.1, μ0 ++ m.2) : Mono) = lag m := by
  simp only [lag, List.length_append]
  omega

theorem opM_prefixo (μ0 : List Bool) (m : Mono) :
    opM ((μ0 ++ m.1, μ0 ++ m.2) : Mono) = Sw μ0 * opM m * star (Sw μ0) := by
  show Sw (μ0 ++ m.1) * star (Sw (μ0 ++ m.2)) = Sw μ0 * (Sw m.1 * star (Sw m.2)) * star (Sw μ0)
  rw [Sw_append, Sw_append, star_mul]
  simp only [mul_assoc]

/-- ★★★★ A PAREDE VALE NOS ESTADOS DIAGONAIS: se `k ∈ M` é auto-adjunto e age como o escalar real
    `c ≠ 0` na imagem de uma palavra `S_{μ₀}` (`k S_{μ₀} = c S_{μ₀}`; por exemplo
    `k = Σ_{|μ|=n} c_μ S_μS_μ*` com `c_μ` reais não nulos), o estado `ψ = ⟨kΩ, · kΩ⟩ = ω(k · k)` tem,
    para toda razão `2ʲ` e todo erro `ε > 0`, um auto-operador aproximado; a testemunha é
    `S_{μ₀α}S_{μ₀β}*` normalizado, que comuta com `k`. -/
theorem o_cociclo_nos_estados_diagonais {k : HGNS →L[ℂ] HGNS} (hk : k ∈ M) (hks : star k = k)
    {μ0 : List Bool} {c : ℝ} (hc : c ≠ 0) (hkμ : k * Sw μ0 = (c : ℂ) • Sw μ0)
    (j : ℤ) (ε : ℝ) (hε : 0 < ε) :
    ∃ x, AutooperadorAproximado M (k vacuo) ((2 : ℝ) ^ j) ε x := by
  obtain ⟨m, hm, -, -⟩ := P_nao_nulo (-j)
  have hkμ' : star (Sw μ0) * k = (c : ℂ) • star (Sw μ0) := by
    have e := congrArg star hkμ
    rwa [star_mul, hks, star_smul, Complex.star_def, Complex.conj_ofReal] at e
  have hkx : k * opM ((μ0 ++ m.1, μ0 ++ m.2) : Mono) =
      (c : ℂ) • opM ((μ0 ++ m.1, μ0 ++ m.2) : Mono) := by
    rw [opM_prefixo]
    calc k * (Sw μ0 * opM m * star (Sw μ0)) = (k * Sw μ0) * opM m * star (Sw μ0) := by
          simp only [mul_assoc]
      _ = (c : ℂ) • (Sw μ0 * opM m * star (Sw μ0)) := by
          rw [hkμ, smul_mul_assoc, smul_mul_assoc]
  have hxk : opM ((μ0 ++ m.1, μ0 ++ m.2) : Mono) * k =
      (c : ℂ) • opM ((μ0 ++ m.1, μ0 ++ m.2) : Mono) := by
    rw [opM_prefixo]
    calc Sw μ0 * opM m * star (Sw μ0) * k = Sw μ0 * opM m * (star (Sw μ0) * k) := by
          simp only [mul_assoc]
      _ = (c : ℂ) • (Sw μ0 * opM m * star (Sw μ0)) := by
          rw [hkμ', mul_smul_comm]
  have hcomm : k * opM ((μ0 ++ m.1, μ0 ++ m.2) : Mono) =
      opM ((μ0 ++ m.1, μ0 ++ m.2) : Mono) * k := by rw [hkx, hxk]
  have hadj := adjunto_vacuo ((μ0 ++ m.1, μ0 ++ m.2) : Mono)
  rw [lag_prefixo, hm, neg_neg] at hadj
  have hadj' : (star (opM ((μ0 ++ m.1, μ0 ++ m.2) : Mono)) vacuo,
      (((2 : ℝ) ^ j : ℝ) : ℂ) • opM ((μ0 ++ m.1, μ0 ++ m.2) : Mono) vacuo) ∈ grafoAdj M vacuo := by
    rw [star_opM, opM_vacuo, opM_vacuo]
    exact hadj
  have h2 := adjunto_pela_densidade M hk hks hcomm hadj'
  have hne : opM ((μ0 ++ m.1, μ0 ++ m.2) : Mono) (k vacuo) ≠ 0 := by
    have e : opM ((μ0 ++ m.1, μ0 ++ m.2) : Mono) (k vacuo) =
        (c : ℂ) • vec ((μ0 ++ m.1, μ0 ++ m.2) : Mono) := by
      rw [← opM_vacuo]
      exact congrArg (fun T : HGNS →L[ℂ] HGNS => T vacuo) hxk
    rw [e]
    exact smul_ne_zero (Complex.ofReal_ne_zero.mpr hc) (vec_ne_zero _)
  exact ⟨_, autooperador_normalizado M (opM_mem _) h2 hne hε.le⟩

/-- ★★★★ A PAREDE DO COCICLO FORA DO VÁCUO: para `k ∈ M` diagonal como acima, `u ∈ M` unitário e
    `w ∈ M′` isometria, o estado de `ξ = w u k Ω`, isto é `ψ = ω(k u* · u k)`, tem, para toda razão `2ʲ` e
    todo erro `ε > 0`, um auto-operador aproximado (o de `kΩ`, levado por `x ↦ u x u*`); logo
    `{0} ∪ {2ᵏ} ⊆ Sp(Δ_ψ)` para todos esses estados. -/
theorem a_parede_fora_do_vacuo {k u w : HGNS →L[ℂ] HGNS} (hk : k ∈ M) (hks : star k = k)
    {μ0 : List Bool} {c : ℝ} (hc : c ≠ 0) (hkμ : k * Sw μ0 = (c : ℂ) • Sw μ0)
    (hu : u ∈ M) (hu1 : star u * u = 1) (hu2 : u * star u = 1)
    (hw : w ∈ M.commutant) (hw1 : star w * w = 1) :
    (∀ j : ℤ, ∀ ε : ℝ, 0 < ε →
      ∃ x, AutooperadorAproximado M (w (u (k vacuo))) ((2 : ℝ) ^ j) ε x) ∧
    {0} ∪ Set.range potDois ⊆ espectroDe M (w (u (k vacuo))) := by
  have hA : ∀ j : ℤ, ∀ ε : ℝ, 0 < ε →
      ∃ x, AutooperadorAproximado M (w (u (k vacuo))) ((2 : ℝ) ^ j) ε x := by
    intro j ε hε
    obtain ⟨x, hx⟩ := o_cociclo_nos_estados_diagonais hk hks hc hkμ j ε hε
    exact ⟨_, autooperador_pelo_comutante M hw hw1 (autooperador_transportado M hu hu1 hu2 hx)⟩
  have hkv : k vacuo ≠ 0 := by
    intro h0
    have hk0 : k = 0 := separador_vacuo k hk h0
    have hc' : (c : ℂ) ≠ 0 := Complex.ofReal_ne_zero.mpr hc
    have hS : Sw μ0 = 0 := by
      have e : Sw μ0 = (c : ℂ)⁻¹ • ((c : ℂ) • Sw μ0) := by
        rw [smul_smul, inv_mul_cancel₀ hc', one_smul]
      rw [e, ← hkμ, hk0, zero_mul, smul_zero]
    have h3 := isometria_palavra μ0 vacuo
    rw [hS, zero_apply, norm_zero] at h3
    have h4 : ‖vacuo‖ ^ 2 = 0 := by linarith
    exact vacuo_ne (norm_eq_zero.mp ((pow_eq_zero_iff two_ne_zero).mp h4))
  have hxi : w (u (k vacuo)) ≠ 0 := by
    intro h0
    apply hkv
    have n1 := norma_da_isometria hw1 (u (k vacuo))
    have n2 := norma_da_isometria hu1 (k vacuo)
    rw [h0, norm_zero] at n1
    rw [← norm_eq_zero, ← n2, ← n1]
  refine ⟨hA, ?_⟩
  rintro z (h0 | ⟨j, rfl⟩)
  · rw [Set.mem_singleton_iff] at h0
    subst h0
    exact zero_em_todo_estado hxi
  · exact o_criterio_dos_autooperadores M (hA j)

/-! ## 9. O tipo III_½ dado o cociclo -/

/-- ★★★★ O TIPO III_½ DADO O COCICLO: com a `HipoteseDoCociclo`, o invariante INTRÍNSECO é
    `S(M) = {0} ∪ {2ᵏ}`, e o único `λ ∈ (0, 1)` com `S(M) ∖ {0} = {λᵏ}` é `1/2`. -/
theorem o_tipo_III_meio_dado_o_cociclo (h : HipoteseDoCociclo) :
    invarianteS M = {0} ∪ Set.range potDois ∧
    ∀ q : ℝ, 0 < q → q < 1 →
      (invarianteS M \ {0} = Set.range (fun k : ℤ => ((q ^ k : ℝ) : ℂ)) ↔ q = 1 / 2) := by
  have hS : invarianteS M = {0} ∪ Set.range potDois := by
    apply le_antisymm o_invariante_de_connes_de_cuntz.2.2
    rintro z (h0 | ⟨k, rfl⟩)
    · rw [Set.mem_singleton_iff] at h0
      subst h0
      exact o_invariante_de_connes_de_cuntz.1
    · intro ξ hc hs
      exact o_criterio_dos_autooperadores M (h ξ hc hs k)
  refine ⟨hS, fun q hq0 hq1 => ?_⟩
  rw [hS, ← o_espectro_modular_de_cuntz]
  exact o_lambda_e_meio q hq0 hq1

/-- `HipoteseDoCociclo` dá `HipoteseDeConnes` e `HipoteseDeConnesGeral` para o `S(M)` intrínseco. -/
theorem hipotese_de_connes_do_cociclo (h : HipoteseDoCociclo) :
    HipoteseDeConnes (invarianteS M) ∧ HipoteseDeConnesGeral (invarianteS M) := by
  have hS := (o_tipo_III_meio_dado_o_cociclo h).1
  refine ⟨?_, ?_⟩
  · unfold HipoteseDeConnes
    rw [hS, o_espectro_modular_de_cuntz]
  · unfold HipoteseDeConnesGeral
    rw [hS, o_invariante_e_o_espectro_modular, o_espectro_modular_de_cuntz]

/-- ★★★★ O INVARIANTE DE CONNES DE CUNTZ, NO QUE FECHA E NA PAREDE:
    (i) `Sp(Δ_ω) = {0} ∪ {2ᵏ}` para o operador modular intrínseco do vácuo;
    (ii) `0 ∈ Sp(Δ_ξ)` para todo `ξ ≠ 0`, em particular em todo estado fiel;
    (iii) `0, 1 ∈ S(M) ⊆ {0} ∪ {2ᵏ}`;
    (iv) tipo III_q ⇒ `q = (1/2)ⁿ`, `n ≥ 1`;
    (v) a parede do cociclo vale no vácuo, e com ela `S(M) = {0} ∪ {2ᵏ}`. -/
theorem o_invariante_de_cuntz :
    espectroDe M vacuo = {0} ∪ Set.range potDois ∧
    (∀ ξ : HGNS, ξ ≠ 0 → (0 : ℂ) ∈ espectroDe M ξ) ∧
    ((0 : ℂ) ∈ invarianteS M ∧ (1 : ℂ) ∈ invarianteS M ∧
      invarianteS M ⊆ {0} ∪ Set.range potDois) ∧
    (∀ q : ℝ, 0 < q → q < 1 →
      invarianteS M \ {0} = Set.range (fun k : ℤ => ((q ^ k : ℝ) : ℂ)) →
      ∃ n : ℕ, 0 < n ∧ q = (1 / 2 : ℝ) ^ n) ∧
    (∀ k : ℤ, ∀ ε : ℝ, 0 < ε → ∃ x, AutooperadorAproximado M vacuo ((2 : ℝ) ^ k) ε x) ∧
    (HipoteseDoCociclo → invarianteS M = {0} ∪ Set.range potDois) :=
  ⟨o_espectro_do_vacuo, fun _ hξ => zero_em_todo_estado hξ, o_invariante_de_connes_de_cuntz,
    se_e_III_lambda_entao_lambda_e_potencia_de_meio, o_cociclo_no_vacuo,
    fun h => (o_tipo_III_meio_dado_o_cociclo h).1⟩

end TGLExt.OInvarianteDeConnesDeCuntz
