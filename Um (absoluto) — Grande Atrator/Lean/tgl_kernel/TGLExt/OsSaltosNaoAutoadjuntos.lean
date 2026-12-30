import TGLExt.OConvergenciaDeFrigerio
import TGLExt.AConvergenciaSemEsconderijo

/-!
# Os saltos não autoadjuntos: o balanço dos cortes decide o centro

`AConvergenciaSemEsconderijo` pede `Lᴴ = L`. Este módulo diz, em teorema, o que vale sem isso.

* `balanco L = ∑ₖ (L k · (L k)ᴴ − (L k)ᴴ · L k)`, e ★ `lind_da_identidade`: `lind H L 1 = balanco L`
  (o balanço é o que o gerador faz com a identidade).
* ★★★ `a_energia_do_gerador_geral`: com `H = Hᴴ`, para TODO salto,
  `Re tr(Xᴴ · lind X) = −½ ∑ₖ ‖[L k, X]‖² + ½ Re tr(Xᴴ X · balanco L)`.
  `AEnergiaDoGerador` é o caso `balanco = 0`; a correção é exatamente o termo do balanço.
* ★★★★ `com_balanco_nulo_toda_solucao_tende_ao_centro`: com `H = Hᴴ`, saltos QUAISQUER de balanço
  nulo (por exemplo normais, `L Lᴴ = Lᴴ L`) e sem esconderijo, toda solução tende a
  `(tr σ(0)/n)·1`. ★ `as_dez_folhas_sao_o_caso_autoadjunto`: o enunciado de
  `AConvergenciaSemEsconderijo` sai daqui.
* ★★ `o_limite_de_uma_solucao_e_estacionario`: se uma solução converge, o limite é estacionário.
* ★★★ `se_tudo_vai_ao_centro_o_balanco_e_nulo` e ★★★★
  `a_convergencia_ao_centro_sse_balanco_nulo_e_sem_esconderijo`: toda solução tende ao centro
  ⇔ balanço nulo ∧ sem esconderijo (com `H = Hᴴ`). Fora do balanço nulo, nem toda solução tende
  ao centro.
* PAREDE ★★★ `sem_estado_fiel_o_comutante_nao_basta`: em `Fin 3`, com os dois saltos `|0⟩⟨2|` e
  `|1⟩⟨2|`, não há esconderijo e há dois estacionários de traço um diferentes (dois chãos).
  Sem estado fiel, o critério do comutante não dá atrator único.
* PAREDE ★★ `no_decaimento_a_energia_do_gerador_e_positiva`: no decaimento `|0⟩⟨1|`, em
  `X = diag(3/4, 1/4)`, `Re tr(Xᴴ lind X) = 1/8 > 0`: a identidade de `AEnergiaDoGerador` falha
  nesse ponto, e o seu lado esquerdo é positivo. `OConvergenciaDeFrigerio` usa a norma pesada.

Dimensão finita. `AFronteira` não é tocada. Sem sorry, sem axiom.
-/

set_option autoImplicit false
set_option linter.unusedSectionVars false

namespace TGLExt.OsSaltosNaoAutoadjuntos

open Matrix Filter Topology
open TGLExt.OSemigrupoDeLindbladDaFronteira TGLExt.OAtratorSemEsconderijo
open TGLExt.ABaseDaConvergencia TGLExt.ANormaPesadaDoEstadoFiel TGLExt.OConvergenciaDeFrigerio
open scoped ComplexOrder

variable {ι : Type*} [Fintype ι] [DecidableEq ι] {m : ℕ}

/-! ## 1. O balanço dos cortes -/

/-- O balanço dos saltos: `∑ₖ (L k · (L k)ᴴ − (L k)ᴴ · L k)`. -/
noncomputable def balanco (L : Fin m → Matrix ι ι ℂ) : Matrix ι ι ℂ :=
  ∑ k, (L k * (L k)ᴴ - (L k)ᴴ * L k)

/-- ★ O gerador na identidade é o balanço. -/
theorem lind_da_identidade (H : Matrix ι ι ℂ) (L : Fin m → Matrix ι ι ℂ) :
    lind H L 1 = balanco L := by
  unfold lind balanco
  simp only [Matrix.mul_one, Matrix.one_mul, sub_self, smul_zero, zero_add]
  refine Finset.sum_congr rfl (fun k _ => ?_)
  unfold geradorDe
  simp only [Matrix.mul_one, Matrix.one_mul]
  module

/-- Saltos normais (em particular autoadjuntos) têm balanço nulo. -/
theorem os_saltos_normais_tem_balanco_nulo (L : Fin m → Matrix ι ι ℂ)
    (hN : ∀ k, L k * (L k)ᴴ = (L k)ᴴ * L k) : balanco L = 0 := by
  unfold balanco
  exact Finset.sum_eq_zero (fun k _ => sub_eq_zero.mpr (hN k))

theorem os_saltos_autoadjuntos_tem_balanco_nulo (L : Fin m → Matrix ι ι ℂ)
    (hL : ∀ k, (L k)ᴴ = L k) : balanco L = 0 :=
  os_saltos_normais_tem_balanco_nulo L (fun k => by rw [hL k])

/-! ## 2. A energia do gerador para todo salto -/

/-- ★★★ A ENERGIA DO GERADOR, PARA TODO SALTO:
    `Re tr(Xᴴ · lind X) = −½ ∑ₖ ‖[L k, X]‖² + ½ Re tr(Xᴴ X · balanco L)`. -/
theorem a_energia_do_gerador_geral (H : Matrix ι ι ℂ) (hH : Hᴴ = H) (L : Fin m → Matrix ι ι ℂ)
    (X : Matrix ι ι ℂ) :
    (trace (Xᴴ * lind H L X)).re = -(1 / 2 : ℝ) * ∑ k, normaHS (L k * X - X * L k)
      + (1 / 2 : ℝ) * (trace (Xᴴ * X * balanco L)).re := by
  have hreal1 : (trace (Xᴴ * (H * X))).im = 0 := by
    apply Complex.conj_eq_iff_im.mp
    rw [← Complex.star_def, ← Matrix.trace_conjTranspose]
    simp only [conjTranspose_mul, conjTranspose_conjTranspose, hH, Matrix.mul_assoc]
  have hreal2 : (trace (Xᴴ * (X * H))).im = 0 := by
    apply Complex.conj_eq_iff_im.mp
    rw [← Complex.star_def, ← Matrix.trace_conjTranspose]
    simp only [conjTranspose_mul, conjTranspose_conjTranspose, hH]
    simpa only [Matrix.mul_assoc] using (Matrix.trace_mul_comm (Xᴴ * X) H).symm
  have hHam : (trace (Xᴴ * ((-Complex.I) • (H * X - X * H)))).re = 0 := by
    simp only [Matrix.mul_smul, Matrix.mul_sub, Matrix.trace_smul, Matrix.trace_sub,
      smul_eq_mul, Complex.mul_re, Complex.sub_re, Complex.sub_im, Complex.neg_re,
      Complex.neg_im, Complex.I_re, Complex.I_im, hreal1, hreal2]
    ring
  have hjump : ∀ k, (trace (Xᴴ * geradorDe (L k) X)).re
      = -(1 / 2 : ℝ) * normaHS (L k * X - X * L k)
        + (1 / 2 : ℝ) * (trace (Xᴴ * X * (L k * (L k)ᴴ - (L k)ᴴ * L k))).re := by
    intro k
    set A := L k
    have eA : trace (Aᴴ * Xᴴ * A * X) = trace (Xᴴ * A * X * Aᴴ) := by
      rw [show Aᴴ * Xᴴ * A * X = Aᴴ * (Xᴴ * A * X) by simp only [Matrix.mul_assoc],
        Matrix.trace_mul_comm]
    have eD : trace (Aᴴ * Xᴴ * X * A) = trace (Xᴴ * X * (A * Aᴴ)) := by
      rw [show Aᴴ * Xᴴ * X * A = Aᴴ * (Xᴴ * X * A) by simp only [Matrix.mul_assoc],
        Matrix.trace_mul_comm]
      simp only [Matrix.mul_assoc]
    have eE : trace (Xᴴ * Aᴴ * X * A) = star (trace (Xᴴ * A * X * Aᴴ)) := by
      rw [← Matrix.trace_conjTranspose]
      simp only [conjTranspose_mul, conjTranspose_conjTranspose, Matrix.mul_assoc]
      rw [Matrix.trace_mul_comm A]
      simp only [Matrix.mul_assoc]
    have hN : ((normaHS (A * X - X * A) : ℝ) : ℂ)
        = trace (Xᴴ * Aᴴ * A * X) - trace (Xᴴ * Aᴴ * X * A) - trace (Aᴴ * Xᴴ * A * X)
          + trace (Aᴴ * Xᴴ * X * A) := by
      rw [normaHS_eq_traco_adjunto]
      simp only [conjTranspose_sub, conjTranspose_mul, Matrix.sub_mul, Matrix.mul_sub,
        Matrix.trace_sub, Matrix.mul_assoc]
      ring
    have hG : trace (Xᴴ * geradorDe A X)
        = trace (Xᴴ * A * X * Aᴴ) - (1 / 2 : ℂ) * trace (Xᴴ * Aᴴ * A * X)
          - (1 / 2 : ℂ) * trace (Xᴴ * X * (Aᴴ * A)) := by
      unfold geradorDe
      simp only [Matrix.mul_sub, Matrix.mul_smul, Matrix.mul_add, Matrix.trace_sub,
        Matrix.trace_smul, Matrix.trace_add, smul_eq_mul, Matrix.mul_assoc]
      ring
    have hre : (normaHS (A * X - X * A) : ℝ)
        = (trace (Xᴴ * Aᴴ * A * X) - trace (Xᴴ * Aᴴ * X * A) - trace (Aᴴ * Xᴴ * A * X)
          + trace (Aᴴ * Xᴴ * X * A)).re := by
      rw [← hN, Complex.ofReal_re]
    rw [hG, hre, eA, eD, eE, Matrix.mul_sub, Matrix.trace_sub]
    simp only [Complex.sub_re, Complex.add_re, Complex.mul_re, Complex.star_def, Complex.conj_re]
    norm_num
    ring
  unfold lind
  rw [Matrix.mul_add, Matrix.trace_add, Matrix.mul_sum, Matrix.trace_sum, Complex.add_re, hHam,
    zero_add, Complex.re_sum]
  simp only [hjump]
  rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum]
  unfold balanco
  rw [Matrix.mul_sum, Matrix.trace_sum, Complex.re_sum]

/-! ## 3. Com balanço nulo, o centro atrai -/

/-- O centro `(1/n)·1`. -/
noncomputable def centro (ι : Type*) [Fintype ι] [DecidableEq ι] : Matrix ι ι ℂ :=
  ((Fintype.card ι : ℂ)⁻¹) • (1 : Matrix ι ι ℂ)

theorem o_centro_e_fiel [Nonempty ι] : (centro ι).PosDef := by
  have h : centro ι = Matrix.diagonal (fun _ => ((Fintype.card ι : ℂ)⁻¹)) := by
    ext i j
    by_cases hij : i = j <;> simp [centro, hij]
  rw [h, Matrix.posDef_diagonal_iff]
  intro _
  have hpos : (0 : ℝ) < ((Fintype.card ι : ℝ))⁻¹ := inv_pos.mpr (Nat.cast_pos.mpr Fintype.card_pos)
  have e : ((Fintype.card ι : ℂ))⁻¹ = (((Fintype.card ι : ℝ))⁻¹ : ℝ) := by push_cast; rfl
  rw [e]
  exact Complex.zero_lt_real.mpr hpos

theorem o_traco_do_centro [Nonempty ι] : trace (centro ι) = 1 := by
  have hn : (Fintype.card ι : ℂ) ≠ 0 := Nat.cast_ne_zero.mpr Fintype.card_ne_zero
  rw [centro, Matrix.trace_smul, Matrix.trace_one, smul_eq_mul, inv_mul_cancel₀ hn]

theorem o_centro_e_estacionario_sse_balanco_nulo [Nonempty ι] (H : Matrix ι ι ℂ)
    (L : Fin m → Matrix ι ι ℂ) : lind H L (centro ι) = 0 ↔ balanco L = 0 := by
  have hn : (Fintype.card ι : ℂ)⁻¹ ≠ 0 := inv_ne_zero (Nat.cast_ne_zero.mpr Fintype.card_ne_zero)
  have h : lind H L (centro ι) = ((Fintype.card ι : ℂ)⁻¹) • balanco L := by
    rw [centro, ← lindL_apply, map_smul, lindL_apply, lind_da_identidade]
  rw [h]
  exact smul_eq_zero.trans (or_iff_right hn)

/-- ★★★★ COM BALANÇO NULO, TODA SOLUÇÃO TENDE AO CENTRO: `H = Hᴴ`, saltos quaisquer com
    `∑ₖ (L k (L k)ᴴ − (L k)ᴴ L k) = 0`, sem esconderijo ⇒ `σ(t) → (tr σ(0)/n)·1`. -/
theorem com_balanco_nulo_toda_solucao_tende_ao_centro (H : Matrix ι ι ℂ) (hH : Hᴴ = H)
    (L : Fin m → Matrix ι ι ℂ) (hB : balanco L = 0) (hS : SemEsconderijo H L)
    (σ : ℝ → Matrix ι ι ℂ) (hσ : Solucao H L σ) (p q : ι) :
    Tendsto (fun t => σ t p q) atTop
      (𝓝 (((trace (σ 0) / (Fintype.card ι : ℂ)) • (1 : Matrix ι ι ℂ)) p q)) := by
  haveI : Nonempty ι := ⟨p⟩
  have h := frigerio_spohn H hH L hS (centro ι) o_centro_e_fiel o_traco_do_centro
    ((o_centro_e_estacionario_sse_balanco_nulo H L).mpr hB) σ hσ p q
  rwa [centro, smul_smul, ← div_eq_mul_inv] at h

/-- ★ O caso autoadjunto: com `Lᴴ = L` o balanço é nulo, e sai o enunciado de
    `AConvergenciaSemEsconderijo`. -/
theorem as_dez_folhas_sao_o_caso_autoadjunto (H : Matrix ι ι ℂ) (hH : Hᴴ = H)
    (L : Fin m → Matrix ι ι ℂ) (hL : ∀ k, (L k)ᴴ = L k) (hS : SemEsconderijo H L)
    (σ : ℝ → Matrix ι ι ℂ) (hσ : Solucao H L σ) (p q : ι) :
    Tendsto (fun t => σ t p q) atTop
      (𝓝 (((trace (σ 0) / (Fintype.card ι : ℂ)) • (1 : Matrix ι ι ℂ)) p q)) :=
  com_balanco_nulo_toda_solucao_tende_ao_centro H hH L
    (os_saltos_autoadjuntos_tem_balanco_nulo L hL) hS σ hσ p q

/-- O mesmo enunciado, por `AConvergenciaSemEsconderijo`: as duas rotas dão o mesmo fim. -/
theorem as_duas_rotas_coincidem (H : Matrix ι ι ℂ) (hH : Hᴴ = H)
    (L : Fin m → Matrix ι ι ℂ) (hL : ∀ k, (L k)ᴴ = L k) (hS : SemEsconderijo H L)
    (σ : ℝ → Matrix ι ι ℂ) (hσ : Solucao H L σ) (p q : ι) :
    Tendsto (fun t => σ t p q) atTop
      (𝓝 (((trace (σ 0) / (Fintype.card ι : ℂ)) • (1 : Matrix ι ι ℂ)) p q)) :=
  TGLExt.AConvergenciaSemEsconderijo.sem_esconderijo_toda_solucao_tende_ao_centro
    H hH L hL hS σ hσ p q

/-! ## 4. O limite é estacionário; a recíproca -/

/-- ★★ Se uma solução converge (entrada a entrada), o limite é estacionário. -/
theorem o_limite_de_uma_solucao_e_estacionario (H : Matrix ι ι ℂ) (L : Fin m → Matrix ι ι ℂ)
    (σ : ℝ → Matrix ι ι ℂ) (hσ : Solucao H L σ) (W : Matrix ι ι ℂ)
    (hW : ∀ p q, Tendsto (fun t => σ t p q) atTop (𝓝 (W p q))) : lind H L W = 0 := by
  obtain ⟨z, hz0, hzd, -⟩ := TGLExt.ACosturaDaEquacaoMestra.a_equacao_mestra_e_bem_posta H L W
  let x' : ℕ → ℝ → Matrix ι ι ℂ := fun j r => σ ((j : ℝ) + r)
  have hx' : ∀ j s, 0 ≤ s → ∀ p q, HasDerivAt (fun r => x' j r p q)
      (lindL H L (x' j s) p q) s := by
    intro j s hs p q
    have h := hσ ((j : ℝ) + s) (add_nonneg (Nat.cast_nonneg _) hs) p q
    simpa only [x', lindL_apply] using h.comp_const_add (j : ℝ) s
  have hz' : ∀ s, 0 ≤ s → ∀ p q, HasDerivAt (fun r => z r p q) (lindL H L (z s) p q) s := by
    intro s _ p q
    simpa only [lindL_apply] using hzd s p q
  have htime : ∀ s : ℝ, Tendsto (fun j : ℕ => (j : ℝ) + s) atTop atTop :=
    fun s => tendsto_atTop_add_const_right _ _ tendsto_natCast_atTop_atTop
  have h0' : ∀ p q, Tendsto (fun j => x' j 0 p q) atTop (𝓝 (z 0 p q)) := by
    intro p q
    have h := (hW p q).comp (htime 0)
    simp only [Function.comp_def, add_zero] at h
    simpa only [x', add_zero, hz0] using h
  have hzW : ∀ s, 0 ≤ s → ∀ p q, z s p q = W p q := by
    intro s hs p q
    exact tendsto_nhds_unique
      (as_solucoes_acompanham_os_inicios atTop (lindL H L) x' z hx' hz' h0' s hs p q)
      ((hW p q).comp (htime s))
  ext p q
  have hd : HasDerivAt (fun r => z r p q - W p q) (lind H L (z 0) p q) 0 := by
    simpa using (hzd 0 p q).sub_const (W p q)
  have h := derivada_nula_onde_e_zero _ _ 0 le_rfl
    (fun r hr => by rw [hzW r hr p q, sub_self]) hd
  rwa [hz0] at h

/-- ★★★ Se toda solução tende ao centro, o balanço é nulo (para todo `H` e todos os saltos). -/
theorem se_tudo_vai_ao_centro_o_balanco_e_nulo [Nonempty ι] (H : Matrix ι ι ℂ)
    (L : Fin m → Matrix ι ι ℂ)
    (hconv : ∀ σ : ℝ → Matrix ι ι ℂ, Solucao H L σ → ∀ p q, Tendsto (fun t => σ t p q) atTop
      (𝓝 (((trace (σ 0) / (Fintype.card ι : ℂ)) • (1 : Matrix ι ι ℂ)) p q))) :
    balanco L = 0 := by
  obtain ⟨σ, h0, hd, -⟩ := TGLExt.ACosturaDaEquacaoMestra.a_equacao_mestra_e_bem_posta H L 1
  have hσ : Solucao H L σ := fun s _ p q => hd s p q
  have hn : (Fintype.card ι : ℂ) ≠ 0 := Nat.cast_ne_zero.mpr Fintype.card_ne_zero
  have hlim : ∀ p q, Tendsto (fun t => σ t p q) atTop (𝓝 ((1 : Matrix ι ι ℂ) p q)) := by
    intro p q
    have h := hconv σ hσ p q
    rwa [h0, Matrix.trace_one, div_self hn, one_smul] at h
  rw [← lind_da_identidade H L]
  exact o_limite_de_uma_solucao_e_estacionario H L σ hσ 1 hlim

/-- ★★★★ TODA SOLUÇÃO TENDE AO CENTRO ⇔ BALANÇO NULO E SEM ESCONDERIJO (`H = Hᴴ`, saltos
    quaisquer). -/
theorem a_convergencia_ao_centro_sse_balanco_nulo_e_sem_esconderijo [Nonempty ι]
    (H : Matrix ι ι ℂ) (hH : Hᴴ = H) (L : Fin m → Matrix ι ι ℂ) :
    (∀ σ : ℝ → Matrix ι ι ℂ, Solucao H L σ → ∀ p q, Tendsto (fun t => σ t p q) atTop
      (𝓝 (((trace (σ 0) / (Fintype.card ι : ℂ)) • (1 : Matrix ι ι ℂ)) p q))) ↔
      (balanco L = 0 ∧ SemEsconderijo H L) := by
  constructor
  · intro hconv
    have hB := se_tudo_vai_ao_centro_o_balanco_e_nulo H L hconv
    refine ⟨hB, (com_estado_fiel_converge_sse_sem_esconderijo H hH L (centro ι) o_centro_e_fiel
      o_traco_do_centro ((o_centro_e_estacionario_sse_balanco_nulo H L).mpr hB)).mp ?_⟩
    intro σ hσ p q
    have h := hconv σ hσ p q
    rwa [centro, smul_smul, ← div_eq_mul_inv]
  · rintro ⟨hB, hS⟩ σ hσ p q
    exact com_balanco_nulo_toda_solucao_tende_ao_centro H hH L hB hS σ hσ p q

/-! ## 5. PAREDE: sem estado fiel, o comutante não basta -/

/-- Os dois saltos para os dois chãos, em `Fin 3`: `|0⟩⟨2|` e `|1⟩⟨2|`. -/
noncomputable def doisChaos : Fin 2 → Matrix (Fin 3) (Fin 3) ℂ :=
  ![Matrix.single 0 2 1, Matrix.single 1 2 1]

theorem doisChaos_sem_esconderijo : SemEsconderijo (0 : Matrix (Fin 3) (Fin 3) ℂ) doisChaos := by
  intro X hX
  obtain ⟨-, hL⟩ := hX
  obtain ⟨hA, hAa⟩ := hL 0
  obtain ⟨hB, hBa⟩ := hL 1
  have e : ∀ (Y Z : Matrix (Fin 3) (Fin 3) ℂ), Y = Z → ∀ a b, Y a b = Z a b :=
    fun Y Z h a b => by rw [h]
  have hA' := e _ _ hA
  have hAa' := e _ _ hAa
  have hB' := e _ _ hB
  have hBa' := e _ _ hBa
  simp only [doisChaos, Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.mul_apply,
    Fin.sum_univ_three, Matrix.conjTranspose_apply, Matrix.single_apply] at hA' hAa' hB' hBa'
  have f00 : X 0 0 = X 2 2 := by have h := hA' 0 2; simp at h; linear_combination h
  have f10 : X 1 0 = 0 := by have h := hA' 1 2; simp at h; linear_combination h
  have f20 : X 2 0 = 0 := by have h := hA' 2 2; simp at h; linear_combination h
  have f21 : X 2 1 = 0 := by have h := hA' 0 1; simp at h; linear_combination -h
  have f11 : X 1 1 = X 2 2 := by have h := hB' 1 2; simp at h; linear_combination h
  have f01 : X 0 1 = 0 := by have h := hB' 0 2; simp at h; linear_combination h
  have f02 : X 0 2 = 0 := by have h := hAa' 0 0; simp at h; linear_combination h
  have f12 : X 1 2 = 0 := by have h := hAa' 1 0; simp at h; linear_combination h
  refine ⟨X 0 0, ?_⟩
  ext a b
  fin_cases a <;> fin_cases b <;>
    simp [f00, f10, f20, f21, f11, f01, f02, f12]

theorem doisChaos_estacionario (i : Fin 3) (hi : i ≠ 2) :
    lind 0 doisChaos (Matrix.single i i (1 : ℂ)) = 0 := by
  ext a b
  fin_cases i
  · simp [lind, geradorDe, doisChaos, Fin.sum_univ_two]
  · simp [lind, geradorDe, doisChaos, Fin.sum_univ_two]
  · exact absurd rfl hi

/-- ★★★ PAREDE: sem estado fiel, o critério do comutante não dá atrator único. Em `Fin 3`, com os
    saltos `|0⟩⟨2|` e `|1⟩⟨2|`, não há esconderijo, e `|0⟩⟨0|` e `|1⟩⟨1|` são estacionários de traço
    um e diferentes: nenhuma matriz atrai todas as soluções de traço um. -/
theorem sem_estado_fiel_o_comutante_nao_basta :
    SemEsconderijo (0 : Matrix (Fin 3) (Fin 3) ℂ) doisChaos ∧
      lind 0 doisChaos (Matrix.single 0 0 1) = 0 ∧ lind 0 doisChaos (Matrix.single 1 1 1) = 0 ∧
      trace (Matrix.single (0 : Fin 3) 0 (1 : ℂ)) = 1 ∧
      trace (Matrix.single (1 : Fin 3) 1 (1 : ℂ)) = 1 ∧
      (Matrix.single 0 0 1 : Matrix (Fin 3) (Fin 3) ℂ) ≠ Matrix.single 1 1 1 ∧
      ¬ ∃ W : Matrix (Fin 3) (Fin 3) ℂ, ∀ σ : ℝ → Matrix (Fin 3) (Fin 3) ℂ,
        Solucao 0 doisChaos σ → trace (σ 0) = 1 → ∀ p q,
          Tendsto (fun t => σ t p q) atTop (𝓝 (W p q)) := by
  have h0 := doisChaos_estacionario 0 (by decide)
  have h1 := doisChaos_estacionario 1 (by decide)
  have hne : (Matrix.single 0 0 1 : Matrix (Fin 3) (Fin 3) ℂ) ≠ Matrix.single 1 1 1 := by
    intro h
    have := congrFun (congrFun h 0) 0
    simp at this
  refine ⟨doisChaos_sem_esconderijo, h0, h1, by simp, by simp, hne, ?_⟩
  rintro ⟨W, hW⟩
  have constante : ∀ i : Fin 3, i ≠ 2 → Matrix.single i i (1 : ℂ) = W := by
    intro i hi
    have hsol : Solucao 0 doisChaos (fun _ => Matrix.single i i (1 : ℂ)) := by
      intro s _ p q
      rw [doisChaos_estacionario i hi]
      simpa using hasDerivAt_const s (Matrix.single i i (1 : ℂ) p q)
    ext p q
    exact tendsto_nhds_unique tendsto_const_nhds (hW _ hsol (by simp) p q)
  exact hne ((constante 0 (by decide)).trans (constante 1 (by decide)).symm)

/-! ## 6. PAREDE: no decaimento a norma de Hilbert–Schmidt cresce -/

/-- O decaimento `|0⟩⟨1|` em `Fin 2`. -/
noncomputable def decaimento : Fin 1 → Matrix (Fin 2) (Fin 2) ℂ := ![Matrix.single 0 1 1]

/-- ★★ PAREDE: no decaimento, em `X = diag(3/4, 1/4)`, `Re tr(Xᴴ · lind X) = 1/8 > 0`, e a
    identidade de `AEnergiaDoGerador`, `Re tr(Xᴴ · lind X) = −½ ∑ₖ ‖[L k, X]‖²`, falha nesse
    ponto. -/
theorem no_decaimento_a_energia_do_gerador_e_positiva :
    (trace ((Matrix.diagonal ![(3 / 4 : ℂ), 1 / 4])ᴴ *
      lind 0 decaimento (Matrix.diagonal ![(3 / 4 : ℂ), 1 / 4]))).re = 1 / 8 ∧
    ¬ ((trace ((Matrix.diagonal ![(3 / 4 : ℂ), 1 / 4])ᴴ *
      lind 0 decaimento (Matrix.diagonal ![(3 / 4 : ℂ), 1 / 4]))).re
        = -(1 / 2 : ℝ) * ∑ k, normaHS (decaimento k * Matrix.diagonal ![(3 / 4 : ℂ), 1 / 4]
          - Matrix.diagonal ![(3 / 4 : ℂ), 1 / 4] * decaimento k)) := by
  have hval : (trace ((Matrix.diagonal ![(3 / 4 : ℂ), 1 / 4])ᴴ *
      lind 0 decaimento (Matrix.diagonal ![(3 / 4 : ℂ), 1 / 4]))).re = 1 / 8 := by
    simp [lind, geradorDe, decaimento, Matrix.trace, Matrix.mul_apply, Fin.sum_univ_two,
      Matrix.single_apply, Matrix.diagonal_apply, map_ofNat, Complex.div_ofNat_re]
    norm_num
  refine ⟨hval, fun h => ?_⟩
  rw [hval] at h
  have hnn : 0 ≤ ∑ k, normaHS (decaimento k * Matrix.diagonal ![(3 / 4 : ℂ), 1 / 4]
      - Matrix.diagonal ![(3 / 4 : ℂ), 1 / 4] * decaimento k) :=
    Finset.sum_nonneg (fun k _ => normaHS_nonneg _)
  linarith

end TGLExt.OsSaltosNaoAutoadjuntos
