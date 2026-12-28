/-
# A CLASSIFICAÇÃO KMS DE BOST–CONNES

O que `OSistemaDeBostConnes` deixou como parede, e `OPositividadeDeBostConnes` preparou:
a classificação dos estados KMS. Aqui se tipa o que é teorema e se desenha a parede onde ela
está, com a hipótese que falta isolada.

1. **O produto é a composição** (`o_produto_e_a_composicao`): a regra do gcd que define
   `produto` é exatamente a composição das ações na base. É isto que faz de `produto` o produto
   da álgebra — e não uma fórmula escolhida para dar certo.

2. **Unicidade na escala** (★★★★ `o_estado_kms_e_unico_na_escala`): um funcional invariante
   pelo fluxo `σ_t(μ_m μ_n*) = (m/n)^{it} μ_m μ_n*`, que cumpre a condição KMS nos geradores e
   vale 1 na unidade, está determinado em TODO monômio da escala, e é exatamente o estado
   `ω(μ_m μ_n*) = [m = n]·n^{-β}`. A invariância mata o fora da diagonal (a fase `(m/n)^{it}`
   não é 1 quando `m ≠ n`), e a KMS no gerador `μ_n` fixa a diagonal em `n^{-β}`.

3. **A parede da quebra** (★★★★ `a_quebra_nao_se_ve_na_escala`): isso vale para TODO β. Como em
   Bost–Connes a quebra de simetria é acima de β = 1 (lá os estados KMS_β extremos formam um
   espaço homogêneo principal sobre `Ẑ*`), a conclusão em teorema é que a quebra NÃO se vê nos
   monômios da escala: ela vive inteiramente na parte comutativa `e(r)`, `r ∈ ℚ/ℤ`, do produto
   cruzado `C*(ℚ/ℤ) ⋊ ℕ^×`. A hipótese que falta está isolada: a álgebra precisa conter os
   caracteres `e(r)`; o produto cruzado não está tipado.

4. **Galois no nível n** (★★★ `a_simetria_do_nivel_n_e_galois`, `o_carater_sobe_na_potencia`):
   no nível `n` a simetria é `Gal(ℚ(ζ_n)/ℚ) ≅ (ZMod n)ˣ` (Mathlib), e a ação nos caracteres é
   subir à potência `k` — isto é, multiplicar o índice por `k`. O limite inverso `Ẑ*`, que é o
   grupo de Galois de `ℚ^ab/ℚ` e o que permuta os estados extremos, NÃO está tipado: cada nível
   está, a torre não.
-/
import Mathlib.NumberTheory.Cyclotomic.Gal
import TGLExt.OPositividadeDeBostConnes

namespace TGLExt.AClassificacaoKMSDeBostConnes

open TGLExt.OPositividadeDeBostConnes

noncomputable section

/-! ## 1. O produto é a composição das ações -/

/-- Cancelamento à esquerda na divisibilidade. -/
theorem mul_dvd_mul_esq {a b c : ℕ} (ha : 0 < a) : a * b ∣ a * c ↔ b ∣ c := by
  constructor
  · rintro ⟨i, hi⟩
    exact ⟨i, Nat.eq_of_mul_eq_mul_left ha (by rw [hi]; ring)⟩
  · rintro ⟨i, rfl⟩
    exact ⟨i, by ring⟩

/-- ★★★★ O PRODUTO É A COMPOSIÇÃO: `(μ_m μ_n*)(μ_a μ_b*)` age na base como `μ_a μ_b*` seguido
    de `μ_m μ_n*`. A regra do gcd não é ansatz: é a composição. -/
theorem o_produto_e_a_composicao {x y : Mono} (hx2 : 0 < x.2) (hy2 : 0 < y.2) (k : ℕ) :
    age (produto x y) k = (age y k).bind (fun v => age x v) := by
  set d := Nat.gcd x.2 y.1 with hdef
  have hdpos : 0 < d := by rw [hdef]; exact gcd_pos hx2
  have hdn : d ∣ x.2 := by rw [hdef]; exact Nat.gcd_dvd_left x.2 y.1
  have hda : d ∣ y.1 := by rw [hdef]; exact Nat.gcd_dvd_right x.2 y.1
  have hcop : Nat.Coprime (x.2 / d) (y.1 / d) := by
    rw [hdef]; exact Nat.coprime_div_gcd_div_gcd (gcd_pos hx2)
  have hNpos : 0 < x.2 / d := Nat.div_pos (Nat.le_of_dvd hx2 hdn) hdpos
  by_cases hdy : y.2 ∣ k
  · obtain ⟨j, rfl⟩ := hdy
    have hdy' : y.2 ∣ y.2 * j := ⟨j, rfl⟩
    have h1 : age y (y.2 * j) = some (y.1 * j) := by
      simp only [age, if_pos hdy', Nat.mul_div_cancel_left j hy2]
    rw [h1, Option.some_bind]
    have hc1 : (y.2 * (x.2 / d) ∣ y.2 * j) ↔ ((x.2 / d) ∣ j) := mul_dvd_mul_esq hy2
    have hc2 : (x.2 ∣ y.1 * j) ↔ ((x.2 / d) ∣ j) := by
      constructor
      · intro h
        have h1' : d * (x.2 / d) ∣ d * (y.1 / d * j) := by
          rw [Nat.mul_div_cancel' hdn, ← mul_assoc, Nat.mul_div_cancel' hda]
          exact h
        exact hcop.dvd_of_dvd_mul_left ((mul_dvd_mul_esq hdpos).mp h1')
      · rintro ⟨i, rfl⟩
        refine ⟨y.1 / d * i, ?_⟩
        calc y.1 * (x.2 / d * i) = d * (y.1 / d) * (x.2 / d * i) := by
              rw [Nat.mul_div_cancel' hda]
          _ = d * (x.2 / d) * (y.1 / d * i) := by ring
          _ = x.2 * (y.1 / d * i) := by rw [Nat.mul_div_cancel' hdn]
    by_cases hN : (x.2 / d) ∣ j
    · obtain ⟨i, rfl⟩ := hN
      have hval : y.1 * (x.2 / d * i) = x.2 * (y.1 / d * i) := by
        calc y.1 * (x.2 / d * i) = d * (y.1 / d) * (x.2 / d * i) := by
              rw [Nat.mul_div_cancel' hda]
          _ = d * (x.2 / d) * (y.1 / d * i) := by ring
          _ = x.2 * (y.1 / d * i) := by rw [Nat.mul_div_cancel' hdn]
      have hq1 : y.2 * (x.2 / d * i) / (y.2 * (x.2 / d)) = i := by
        rw [show y.2 * (x.2 / d * i) = y.2 * (x.2 / d) * i from by ring,
          Nat.mul_div_cancel_left i (Nat.mul_pos hy2 hNpos)]
      have hq2 : y.1 * (x.2 / d * i) / x.2 = y.1 / d * i := by
        rw [hval, Nat.mul_div_cancel_left _ hx2]
      simp only [age, produto, ← hdef]
      rw [if_pos (hc1.mpr ⟨i, rfl⟩), if_pos (hc2.mpr ⟨i, rfl⟩), hq1, hq2]
      congr 1
      ring
    · simp only [age, produto, ← hdef]
      rw [if_neg (fun hc => hN (hc1.mp hc)), if_neg (fun hc => hN (hc2.mp hc))]
  · have h1 : age y k = none := by simp only [age, if_neg hdy]
    rw [h1, Option.none_bind]
    simp only [age, produto, ← hdef]
    exact if_neg (fun hc => hdy (dvd_trans ⟨x.2 / d, rfl⟩ hc))

/-! ## 2. O fluxo, a fase e a unicidade na escala -/

/-- A fase do fluxo modular no monômio: `σ_t(μ_m μ_n*) = (m/n)^{it} μ_m μ_n*`. -/
def fase (x : Mono) (t : ℝ) : ℂ :=
  Complex.exp (Complex.I * ((t * Real.log ((x.1 : ℝ) / (x.2 : ℝ)) : ℝ) : ℂ))

/-- O funcional é invariante pelo fluxo: a fase não muda o valor. -/
def Invariante (φ : Mono → ℂ) : Prop := ∀ (x : Mono) (t : ℝ), fase x t * φ x = φ x

/-- A condição KMS nos geradores da escala, escrita com o produto dos monômios: a troca de
    `μ_n` com `μ_n*` paga `n^{-β}`. -/
def KMS (β : ℝ) (φ : Mono → ℂ) : Prop :=
  ∀ n : ℕ, 0 < n →
    φ (produto ((n, 1) : Mono) ((1, n) : Mono))
      = ((peso β n : ℝ) : ℂ) * φ (produto ((1, n) : Mono) ((n, 1) : Mono))

/-- Os dois produtos do gerador: `μ_n μ_n*` é o monômio diagonal `(n, n)`, e `μ_n* μ_n` é a
    unidade — a isometria da escala. -/
theorem o_produto_do_gerador {n : ℕ} (hn : 0 < n) :
    produto ((n, 1) : Mono) ((1, n) : Mono) = (n, n)
      ∧ produto ((1, n) : Mono) ((n, 1) : Mono) = (1, 1) := by
  constructor
  · simp [produto]
  · simp [produto, Nat.div_self hn]

/-- Fora da diagonal a fase não é 1: há sempre um tempo que move o monômio. -/
theorem a_fase_nao_e_um {x : Mono} (hx1 : 0 < x.1) (hx2 : 0 < x.2) (hne : x.1 ≠ x.2) :
    ∃ t : ℝ, fase x t ≠ 1 := by
  have hx1r : (0 : ℝ) < (x.1 : ℝ) := by exact_mod_cast hx1
  have hx2r : (0 : ℝ) < (x.2 : ℝ) := by exact_mod_cast hx2
  have hx2ne : ((x.2 : ℝ)) ≠ 0 := ne_of_gt hx2r
  have hq : (x.1 : ℝ) / (x.2 : ℝ) ≠ 1 := by
    intro hc
    have hcast : (x.1 : ℝ) = (x.2 : ℝ) := by
      field_simp at hc
      exact hc
    exact hne (Nat.cast_injective hcast)
  have hL : Real.log ((x.1 : ℝ) / (x.2 : ℝ)) ≠ 0 := fun hc =>
    hq (Real.eq_one_of_pos_of_log_eq_zero (div_pos hx1r hx2r) hc)
  refine ⟨Real.pi / Real.log ((x.1 : ℝ) / (x.2 : ℝ)), ?_⟩
  have hmul : Real.pi / Real.log ((x.1 : ℝ) / (x.2 : ℝ))
      * Real.log ((x.1 : ℝ) / (x.2 : ℝ)) = Real.pi := by field_simp
  simp only [fase]
  rw [hmul, show Complex.I * ((Real.pi : ℝ) : ℂ) = ((Real.pi : ℝ) : ℂ) * Complex.I from by ring,
    Complex.exp_pi_mul_I]
  norm_num

/-- A invariância mata tudo que está fora da diagonal. -/
theorem o_fora_da_diagonal_e_zero {φ : Mono → ℂ} (hinv : Invariante φ) {x : Mono}
    (hx1 : 0 < x.1) (hx2 : 0 < x.2) (hne : x.1 ≠ x.2) : φ x = 0 := by
  obtain ⟨t, ht⟩ := a_fase_nao_e_um hx1 hx2 hne
  have h : (fase x t - 1) * φ x = 0 := by
    rw [sub_mul, one_mul, hinv x t, sub_self]
  rcases mul_eq_zero.mp h with h1 | h2
  · exact absurd (sub_eq_zero.mp h1) ht
  · exact h2

/-- A KMS no gerador fixa a diagonal: `ω(μ_n μ_n*) = n^{-β}`. -/
theorem a_diagonal_e_o_peso {β : ℝ} {φ : Mono → ℂ} (hkms : KMS β φ) (h1 : φ (1, 1) = 1)
    {n : ℕ} (hn : 0 < n) : φ (n, n) = ((peso β n : ℝ) : ℂ) := by
  have h := hkms n hn
  rw [(o_produto_do_gerador hn).1, (o_produto_do_gerador hn).2, h1, mul_one] at h
  exact h

/-- ★★★★ O ESTADO KMS É ÚNICO NA ESCALA: invariância pelo fluxo + KMS nos geradores + calibre
    `φ(1) = 1` determinam φ em TODO monômio da escala, e o valor é exatamente o estado
    `ω(μ_m μ_n*) = [m = n]·n^{-β}`. Vale para todo β. -/
theorem o_estado_kms_e_unico_na_escala {β : ℝ} {φ : Mono → ℂ} (hinv : Invariante φ)
    (hkms : KMS β φ) (h1 : φ (1, 1) = 1) {x : Mono} (hx1 : 0 < x.1) (hx2 : 0 < x.2) :
    φ x = ((estado β x : ℝ) : ℂ) := by
  obtain ⟨m, n⟩ := x
  by_cases hd : m = n
  · subst hd
    rw [a_diagonal_e_o_peso hkms h1 hx1]
    simp only [estado]
    rw [if_pos rfl]
  · rw [o_fora_da_diagonal_e_zero hinv hx1 hx2 hd]
    simp only [estado]
    rw [if_neg hd, Complex.ofReal_zero]

/-! ## 3. A parede: onde a quebra de simetria pode morar -/

/-- ★★★★ A QUEBRA NÃO SE VÊ NA ESCALA: dois funcionais KMS quaisquer, no mesmo β e com o mesmo
    calibre, coincidem em TODO monômio da escala. Em Bost–Connes a quebra de simetria acontece
    acima de β = 1 (os estados extremos formam um espaço homogêneo principal sobre `Ẑ*`): este
    teorema diz, então, que a quebra vive inteiramente na parte comutativa `e(r)` do produto
    cruzado — a escala não a vê. A hipótese que falta para passar daqui é exatamente essa: a
    álgebra precisa conter os caracteres `e(r)`, `r ∈ ℚ/ℤ`. -/
theorem a_quebra_nao_se_ve_na_escala {β : ℝ} {φ ψ : Mono → ℂ} (hiφ : Invariante φ)
    (hkφ : KMS β φ) (h1φ : φ (1, 1) = 1) (hiψ : Invariante ψ) (hkψ : KMS β ψ)
    (h1ψ : ψ (1, 1) = 1) : ∀ x : Mono, 0 < x.1 → 0 < x.2 → φ x = ψ x := by
  intro x hx1 hx2
  rw [o_estado_kms_e_unico_na_escala hiφ hkφ h1φ hx1 hx2,
    o_estado_kms_e_unico_na_escala hiψ hkψ h1ψ hx1 hx2]

/-- O estado da escala é o estado de `OPositividadeDeBostConnes`: a unicidade acima entrega
    aquele mesmo funcional, cuja positividade já é teorema. -/
theorem o_unico_e_o_positivo {β : ℝ} {φ : Mono → ℂ} (hinv : Invariante φ) (hkms : KMS β φ)
    (h1 : φ (1, 1) = 1) {x : Mono} (hx1 : 0 < x.1) (hx2 : 0 < x.2) :
    φ x = ((estado β x : ℝ) : ℂ) ∧ (x.1 = x.2 → φ x = ((peso β x.1 : ℝ) : ℂ)) := by
  refine ⟨o_estado_kms_e_unico_na_escala hinv hkms h1 hx1 hx2, fun hd => ?_⟩
  rw [o_estado_kms_e_unico_na_escala hinv hkms h1 hx1 hx2]
  simp only [estado]
  rw [if_pos hd]

/-! ## 4. A simetria do nível n: Galois nos caracteres -/

/-- O caráter `e(a/n)` do nível `n`. -/
def carater (n a : ℕ) : ℂ := Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((a : ℂ) / (n : ℂ)))

/-- A ação do nível `n`: subir o caráter à potência `k` é multiplicar o índice por `k`. É a
    ação de Galois `ζ ↦ ζ^k` escrita nos índices. -/
theorem o_carater_sobe_na_potencia (n a k : ℕ) : carater n (k * a) = (carater n a) ^ k := by
  induction k with
  | zero => simp [carater]
  | succ k ih =>
      have h : carater n ((k + 1) * a) = carater n (k * a) * carater n a := by
        simp only [carater, ← Complex.exp_add]
        congr 1
        push_cast
        ring
      rw [h, ih, pow_succ]

/-- A ação das unidades de `ZMod n` nos índices dos caracteres. -/
def acao (n : ℕ) (k : (ZMod n)ˣ) (a : ZMod n) : ZMod n := (k : ZMod n) * a

theorem a_acao_compoe (n : ℕ) (k l : (ZMod n)ˣ) (a : ZMod n) :
    acao n (k * l) a = acao n k (acao n l a) := by
  simp only [acao, Units.val_mul, mul_assoc]

theorem a_acao_da_unidade (n : ℕ) (a : ZMod n) : acao n 1 a = a := by
  simp only [acao, Units.val_one, one_mul]

/-- A ação é fiel: a única simetria que fixa todos os caracteres é a identidade. -/
theorem a_acao_e_fiel (n : ℕ) {k : (ZMod n)ˣ} (h : ∀ a, acao n k a = a) : k = 1 := by
  have h1 := h 1
  simp only [acao, mul_one] at h1
  refine Units.ext ?_
  simpa using h1

/-- A ação é transitiva nas unidades: qualquer caráter de índice inversível vai em qualquer
    outro. É a órbita que, na torre inteira, permuta os estados extremos. -/
theorem a_acao_e_transitiva (n : ℕ) (a b : (ZMod n)ˣ) :
    ∃ k : (ZMod n)ˣ, acao n k (a : ZMod n) = (b : ZMod n) := by
  refine ⟨b * a⁻¹, ?_⟩
  have hba : (b * a⁻¹) * a = b := by group
  calc acao n (b * a⁻¹) (a : ZMod n) = (((b * a⁻¹) * a : (ZMod n)ˣ) : ZMod n) := by
        simp only [acao, Units.val_mul]
    _ = (b : ZMod n) := by rw [hba]

/-- ★★★ A SIMETRIA DO NÍVEL n É GALOIS: `Gal(ℚ(ζ_n)/ℚ) ≅ (ZMod n)ˣ`. Este é o grupo que age nos
    caracteres `e(a/n)` acima. O limite inverso `Ẑ* = Gal(ℚ^ab/ℚ)`, que permuta os estados KMS
    extremos de Bost–Connes, NÃO está tipado: cada nível está, a torre não. -/
theorem a_simetria_do_nivel_n_e_galois (n : ℕ) [NeZero n] :
    Nonempty ((CyclotomicField n ℚ ≃ₐ[ℚ] CyclotomicField n ℚ) ≃* (ZMod n)ˣ) := by
  haveI : NeZero ((n : ℕ) : ℚ) := ⟨Nat.cast_ne_zero.mpr (NeZero.ne n)⟩
  exact ⟨IsCyclotomicExtension.autEquivPow (CyclotomicField n ℚ)
    (Polynomial.cyclotomic.irreducible_rat (NeZero.pos n))⟩

/-! ## A classificação, reunida -/

/-- ★★★★ A CLASSIFICAÇÃO KMS DE BOST–CONNES, no que é teorema: o produto é a composição; o
    estado KMS é único em toda a escala (e é o estado positivo do módulo anterior); dois
    quaisquer coincidem na escala, de modo que a quebra de simetria só pode morar na parte
    comutativa; e a simetria de cada nível é Galois. -/
theorem a_classificacao_kms_de_bost_connes {β : ℝ} {φ ψ : Mono → ℂ} (hiφ : Invariante φ)
    (hkφ : KMS β φ) (h1φ : φ (1, 1) = 1) (hiψ : Invariante ψ) (hkψ : KMS β ψ)
    (h1ψ : ψ (1, 1) = 1) :
    (∀ x y : Mono, 0 < x.2 → 0 < y.2 → ∀ k : ℕ,
        age (produto x y) k = (age y k).bind (fun v => age x v))
    ∧ (∀ x : Mono, 0 < x.1 → 0 < x.2 → φ x = ((estado β x : ℝ) : ℂ))
    ∧ (∀ x : Mono, 0 < x.1 → 0 < x.2 → φ x = ψ x)
    ∧ (∀ n : ℕ, ∀ _ : NeZero n,
        Nonempty ((CyclotomicField n ℚ ≃ₐ[ℚ] CyclotomicField n ℚ) ≃* (ZMod n)ˣ)) :=
  ⟨fun x y hx2 hy2 k => o_produto_e_a_composicao hx2 hy2 k,
    fun x hx1 hx2 => o_estado_kms_e_unico_na_escala hiφ hkφ h1φ hx1 hx2,
    a_quebra_nao_se_ve_na_escala hiφ hkφ h1φ hiψ hkψ h1ψ,
    fun n hn => @a_simetria_do_nivel_n_e_galois n hn⟩

end

end TGLExt.AClassificacaoKMSDeBostConnes
