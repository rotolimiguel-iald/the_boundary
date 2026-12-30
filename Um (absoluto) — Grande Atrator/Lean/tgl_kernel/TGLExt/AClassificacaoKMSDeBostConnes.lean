/-
# A escala de Bost–Connes: a composição, a unicidade sob a invariância, a relação KMS e o valor 1 na unidade, e Galois em cada nível

Na escala de Bost–Connes (os monômios `μ_m μ_n*`, sem a parte comutativa `e(r)`), sobre o produto e o
funcional de `OPositividadeDeBostConnes`. A classificação KMS de Bost–Connes [KNOWN: Bost e Connes,
1995] não é tipada aqui [OPEN]; o que é teorema:

1. **O produto é a composição** (`o_produto_e_a_composicao`): a regra do gcd que define `produto`
   coincide com a composição das ações `age` nos índices da base [REAL]. Operadores num espaço de
   Hilbert não são tipados [OPEN].

2. **Unicidade na escala** (★★★★ `o_estado_kms_e_unico_na_escala`): uma função `φ` nos monômios,
   invariante pela fase `(m/n)^{it}` (`Invariante`), com a relação KMS nos pares de geradores
   `φ(μ_n μ_n*) = n^{-β}·φ(μ_n* μ_n)` (`KMS`) e `φ(1, 1) = 1`, vale `[m = n]·n^{-β}` em todo monômio de
   índices positivos, para todo β [REAL]. A invariância mata o fora da diagonal (a fase `(m/n)^{it}`
   não é 1 quando `m ≠ n`), e a relação no gerador `μ_n` fixa a diagonal em `n^{-β}`. A invariância é
   hipótese (num estado KMS ela é teorema [KNOWN]); a positividade de `φ` não entra.

3. **A quebra não se vê na escala** (★★★★ `a_quebra_nao_se_ve_na_escala`): duas funções com essas
   hipóteses, no mesmo β, coincidem em todo monômio de índices positivos [REAL]. Para `β > 1`, os
   estados KMS_β extremos de Bost–Connes formam um espaço homogêneo principal sobre `Ẑ*` [KNOWN: Bost
   e Connes, 1995]; pelo teorema, aplicado às restrições desses estados à escala (que cumprem as
   hipóteses [KNOWN]), eles só podem diferir em elementos que envolvem os caracteres `e(r)`,
   `r ∈ ℚ/ℤ`. Aqui os caracteres `e(r)` não entram; em `OsCaracteresDeBostConnes` eles estão na
   representação canônica da escala, em coeficientes de matriz. O produto cruzado `C*(ℚ/ℤ) ⋊ ℕ^×` não
   está tipado [OPEN].

4. **Galois no nível n** (★★★ `a_simetria_do_nivel_n_e_galois`, `o_carater_sobe_na_potencia`):
   para toda extensão ciclotômica `L` de nível `n` sobre `ℚ`, `Gal(L/ℚ) ≃* (ZMod n)ˣ` (Mathlib,
   `autEquivPow`) [REAL]; subir o caráter `e(a/n)` à potência `k` é multiplicar o índice por `k` [REAL]; a ação de `(ZMod n)ˣ` nos índices é fiel e transitiva nas
   unidades [REAL]. A ligação entre o isomorfismo de Galois e essa ação não é enunciada; o limite
   inverso `Ẑ* ≅ Gal(ℚ^ab/ℚ)` [KNOWN] não está tipado [OPEN].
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

/-- ★★★★ O PRODUTO É A COMPOSIÇÃO: nos índices da base (`age`), `(μ_m μ_n*)(μ_a μ_b*)` age como
    `μ_a μ_b*` seguido de `μ_m μ_n*` [REAL]. -/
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
    rw [h1]
    show age (produto x y) (y.2 * j) = age x (y.1 * j)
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
    rw [h1]
    show age (produto x y) k = none
    simp only [age, produto, ← hdef]
    exact if_neg (fun hc => hdy (dvd_trans ⟨x.2 / d, rfl⟩ hc))

/-! ## 2. O fluxo, a fase e a unicidade na escala -/

/-- A fase no monômio, por definição: `fase (m, n) t = (m/n)^{it}`. Leitura [KNOWN]: a dinâmica de
    Bost–Connes, `σ_t(μ_m μ_n*) = (m/n)^{it} μ_m μ_n*`. -/
def fase (x : Mono) (t : ℝ) : ℂ :=
  Complex.exp (Complex.I * ((t * Real.log ((x.1 : ℝ) / (x.2 : ℝ)) : ℝ) : ℂ))

/-- Predicado: a fase não muda o valor de `φ`. -/
def Invariante (φ : Mono → ℂ) : Prop := ∀ (x : Mono) (t : ℝ), fase x t * φ x = φ x

/-- Predicado: a relação KMS nos pares de geradores, escrita com o produto dos monômios: a troca de
    `μ_n` com `μ_n*` paga `n^{-β}`. A condição KMS completa não é este predicado. -/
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

/-- ★★★★ UNICIDADE NA ESCALA: para todo β, as hipóteses `Invariante φ`, `KMS β φ` e `φ(1, 1) = 1`
    dão `φ(μ_m μ_n*) = [m = n]·n^{-β}` em todo monômio de índices positivos [REAL]; `φ` é uma função
    nos monômios, e a positividade não é hipótese. -/
theorem o_estado_kms_e_unico_na_escala {β : ℝ} {φ : Mono → ℂ} (hinv : Invariante φ)
    (hkms : KMS β φ) (h1 : φ (1, 1) = 1) {x : Mono} (hx1 : 0 < x.1) (hx2 : 0 < x.2) :
    φ x = ((estado β x : ℝ) : ℂ) := by
  obtain ⟨m, n⟩ := x
  by_cases hd : m = n
  · subst hd
    rw [a_diagonal_e_o_peso hkms h1 hx1]
    simp [estado]
  · rw [o_fora_da_diagonal_e_zero hinv hx1 hx2 hd]
    simp only [estado]
    rw [if_neg hd, Complex.ofReal_zero]

/-! ## 3. A parede: onde a quebra de simetria pode morar -/

/-- ★★★★ A QUEBRA NÃO SE VÊ NA ESCALA: duas funções com as hipóteses `Invariante`, `KMS β` e valor
    1 em `(1, 1)`, no mesmo β, coincidem em todo monômio de índices positivos [REAL]. Leitura [KNOWN:
    Bost e Connes, 1995]: para `β > 1` os estados KMS_β extremos formam um espaço homogêneo principal
    sobre `Ẑ*`; pelo teorema, só podem diferir em elementos que envolvem os caracteres `e(r)`,
    `r ∈ ℚ/ℤ`, que aqui não entram; em `AQuebraDeSimetriaDeBostConnes`, para `β > 1`, imersões
    diferentes de ℚ/ℤ nas raízes da unidade dão estados de Gibbs KMS_β diferentes. -/
theorem a_quebra_nao_se_ve_na_escala {β : ℝ} {φ ψ : Mono → ℂ} (hiφ : Invariante φ)
    (hkφ : KMS β φ) (h1φ : φ (1, 1) = 1) (hiψ : Invariante ψ) (hkψ : KMS β ψ)
    (h1ψ : ψ (1, 1) = 1) : ∀ x : Mono, 0 < x.1 → 0 < x.2 → φ x = ψ x := by
  intro x hx1 hx2
  rw [o_estado_kms_e_unico_na_escala hiφ hkφ h1φ hx1 hx2,
    o_estado_kms_e_unico_na_escala hiψ hkψ h1ψ hx1 hx2]

/-- A função determinada acima é `estado β` de `OPositividadeDeBostConnes`, cuja positividade nos
    monômios é teorema lá para `β > 1`. -/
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

/-- Subir o caráter `e(a/n)` à potência `k` é multiplicar o índice por `k` [REAL]. Leitura [KNOWN]:
    a ação de Galois `ζ ↦ ζ^k` escrita nos índices. -/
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

/-- A ação é transitiva nas unidades: qualquer índice inversível vai em qualquer outro [REAL].
    Leitura [KNOWN]: na torre inteira (`Ẑ*`, não tipada), é a órbita que permuta os estados extremos. -/
theorem a_acao_e_transitiva (n : ℕ) (a b : (ZMod n)ˣ) :
    ∃ k : (ZMod n)ˣ, acao n k (a : ZMod n) = (b : ZMod n) := by
  refine ⟨b * a⁻¹, ?_⟩
  have hba : (b * a⁻¹) * a = b := by group
  calc acao n (b * a⁻¹) (a : ZMod n) = (((b * a⁻¹) * a : (ZMod n)ˣ) : ZMod n) := by
        simp only [acao, Units.val_mul]
    _ = (b : ZMod n) := by rw [hba]

/-- ★★★ A SIMETRIA DO NÍVEL n É GALOIS: para toda extensão ciclotômica `L` de nível `n`
    sobre `ℚ`, `Gal(L/ℚ) ≃* (ZMod n)ˣ` (Mathlib) [REAL]; `ℚ(ζ_n)` é uma delas [KNOWN]. Leitura [KNOWN]: é o grupo que age nos caracteres `e(a/n)`; a ligação com `acao` não é enunciada. O limite
    inverso `Ẑ* = Gal(ℚ^ab/ℚ)` não está tipado [OPEN]: cada nível está, a torre não. -/
theorem a_simetria_do_nivel_n_e_galois (n : ℕ) [NeZero n] (L : Type) [Field L] [Algebra ℚ L]
    [IsCyclotomicExtension {n} ℚ L] : Nonempty ((L ≃ₐ[ℚ] L) ≃* (ZMod n)ˣ) :=
  ⟨IsCyclotomicExtension.autEquivPow L
    (Polynomial.cyclotomic.irreducible_rat (Nat.pos_of_ne_zero (NeZero.ne n)))⟩

/-! ## A classificação, reunida -/

/-- ★★★★ Reunião, na escala [REAL]: o produto é a composição das ações nos índices; sob `Invariante`,
    `KMS β` e valor 1 em `(1, 1)`, a função é `estado β` em todo monômio de índices positivos, e duas
    delas coincidem. A simetria de cada nível ciclotômico está em `a_simetria_do_nivel_n_e_galois`. A
    classificação KMS de Bost–Connes na álgebra inteira [KNOWN: Bost e Connes, 1995] não é tipada aqui
    [OPEN]. -/
theorem a_classificacao_kms_de_bost_connes {β : ℝ} {φ ψ : Mono → ℂ} (hiφ : Invariante φ)
    (hkφ : KMS β φ) (h1φ : φ (1, 1) = 1) (hiψ : Invariante ψ) (hkψ : KMS β ψ)
    (h1ψ : ψ (1, 1) = 1) :
    (∀ x y : Mono, 0 < x.2 → 0 < y.2 → ∀ k : ℕ,
        age (produto x y) k = (age y k).bind (fun v => age x v))
    ∧ (∀ x : Mono, 0 < x.1 → 0 < x.2 → φ x = ((estado β x : ℝ) : ℂ))
    ∧ (∀ x : Mono, 0 < x.1 → 0 < x.2 → φ x = ψ x) :=
  ⟨fun _ _ hx2 hy2 k => o_produto_e_a_composicao hx2 hy2 k,
    fun _ hx1 hx2 => o_estado_kms_e_unico_na_escala hiφ hkφ h1φ hx1 hx2,
    a_quebra_nao_se_ve_na_escala hiφ hkφ h1φ hiψ hkψ h1ψ⟩

end

end TGLExt.AClassificacaoKMSDeBostConnes
