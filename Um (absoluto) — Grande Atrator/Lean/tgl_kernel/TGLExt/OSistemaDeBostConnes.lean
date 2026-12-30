import Mathlib.NumberTheory.EulerProduct.DirichletLSeries
import Mathlib.NumberTheory.SumPrimeReciprocals
import TGLExt.AFitaEARessonancia

/-!
# A aritmética de Bost–Connes: os pesos `n^{−β}`, os primos e o limiar em β = 1

Usa `AFitaEARessonancia` (a escada de razão 1/2). O sistema de Bost–Connes [KNOWN: Bost e Connes, 1995] não é
formalizado aqui: tipam-se uma família abstrata com parte das suas relações, o peso que a condição KMS dá quando
é tomada como hipótese, a fatoração de `n^{−β}` pelos primos, os limiares de somabilidade e o produto de Euler.
Aqui `β` é o inverso da temperatura, um parâmetro real.

A Mathlib não tem o sistema de Bost–Connes (nem produtos cruzados de C*-álgebras, nem estados KMS).
Tem, e aqui se usa: o produto de Euler da zeta (`riemannZeta_eulerProduct_tprod`), o limiar da
`p`-série (`Real.summable_nat_rpow_inv`), o limiar da série sobre os primos
(`Nat.Primes.summable_rpow`) e a divergência da soma dos inversos dos primos
(`Nat.Primes.not_summable_one_div`).

## O que se prova

1. UMA FAMÍLIA ABSTRATA num anel, com parte das relações de Bost–Connes: `muAdj n * mu n = 1` e
   `mu m * mu n = mu (m * n)` para `m, n ≥ 1` (`muAdj` não é suposto adjunto). ★★★ `o_um_e_a_unidade`: `μ₁ = 1`.
2. O PESO DO ALCANCE. ★★★★ `o_peso_do_alcance`: para `ω` linear com `ω 1 = 1`, se
   `ω (muAdj n * (c • mu n)) = ω (mu n * muAdj n)` (a condição KMS no gerador `n`, tomada como hipótese),
   então `ω (mu n * muAdj n) = c`; a escolha `c = n^{−β}` é a da dinâmica de escala [KNOWN, não tipada]. ★★★
   `o_peso_nao_e_tracial`: para `n ≥ 2` e `β > 0`, nenhum `ω` tracial satisfaz essa condição com `c = n^{−β}`.
3. A FATORAÇÃO DOS PESOS. ★★★★ `os_primos_geram_as_frequencias`: para `n ≠ 0`, `n^{−β}` é o produto dos
   `p^{−β}` sobre a lista dos fatores primos de `n`. Leitura [ONTO]: `log p` como as frequências que geram as
   demais. ★★★ `o_peso_e_multiplicativo`.
4. O LIMIAR EM β = 1. ★★★ `a_particao_converge_so_acima_de_um`: `Σ n^{−β}` converge ⇔ `β > 1`.
   ★★★★ `a_transicao_esta_nos_primos`: `Σ_p p^{−β}` converge ⇔ `β > 1`, o mesmo limiar de somabilidade.
   ★★★ `em_beta_um_os_primos_divergem` (`β = 1`: a soma dos inversos dos primos diverge).
   ★★★ `nao_ha_gibbs_abaixo_de_um`: em `β ≤ 1`, nenhum `Z` real é soma de `Σ n^{−β}`; os estados KMS não
   entram no enunciado.
5. ACIMA DE 1, A PARTIÇÃO É A ZETA. ★★★★ `a_particao_e_a_zeta_e_o_produto_de_euler`: para `β > 1`,
   `ζ(β) = Σ 1/n^β` e `ζ(β) = ∏'_p (1 − p^{−β})⁻¹` (Mathlib). Os primos entram pelo
   produto de Euler da série `Σ n^{−β}`.
6. O ELO COM O NOME. ★★★★ `o_elo_com_o_nome`: `peso 1 2 = 1/2 = e^{−log 2}`; a escada `{(1/2)ᵏ}` é a
   imagem dos monômios de Cuntz, e `1/2` é a única razão abaixo de 1 que a dá (como em
   `OEstadoKMSDeCuntz.o_invariante_lambda`). Leitura [ONTO]: esse `1/2` como o peso do alcance de `μ₂` em
   `β = 1` e como o `λ` do Nome, que na dinâmica de calibre de Cuntz aparece em `β = log 2`
   (`OTipoIIIDeCuntz.kms_so_em_log_dois`, fora deste enunciado).

★★★★ `o_sistema_de_bost_connes` junta tudo.

## Parede (o que NÃO está tipado)

* A classificação KMS do sistema [KNOWN: Bost e Connes, 1995]: para `0 < β ≤ 1` há um único estado
  KMS; acima de `β = 1` a simetria se quebra, e os estados KMS_β extremos formam um espaço homogêneo
  principal sobre `Ẑ*`, com a ação de `Gal(ℚ^ab/ℚ)`. O que está aqui é a aritmética que a
  classificação lê (limiar, partição, produto de Euler, peso do alcance). Em
  `AClassificacaoKMSDeBostConnes`, a unicidade nos monômios da escala, sob a invariância, a relação
  KMS nos geradores e o valor 1 na unidade, e a quebra que não se vê nesses monômios são teorema
  [REAL]; a decomposição extremal e a ação de `Ẑ*` seguem fora, por pedirem o produto cruzado
  [OPEN].
* O produto cruzado `C*(ℚ/ℤ) ⋊ ℕ^×` e a parte comutativa `e(r)`, `r ∈ ℚ/ℤ`, com a relação
  `μ_n e(r) μ_n* = (1/n)·Σ_{ns = r} e(s)`: a Mathlib não tem produtos cruzados, e não se constrói
  aqui. Tipada está a família abstrata (`muAdj n * mu n = 1`, `mu m * mu n = mu (m * n)`).
* A positividade do funcional diagonal nos monômios (para `β > 1`) está em `OPositividadeDeBostConnes`,
  e a unicidade na escala, sob a invariância, a relação KMS nos geradores e o valor 1 na unidade,
  em `AClassificacaoKMSDeBostConnes`; para Cuntz, o estado KMS está em `OEstadoKMSDeCuntz`.
-/

set_option autoImplicit false

namespace TGLExt.OSistemaDeBostConnes

noncomputable section

/-! ## 1. Uma família abstrata com parte das relações de Bost–Connes -/

/-- Família abstrata num anel: `muAdj n * mu n = 1` e `mu m * mu n = mu (m * n)` para índices `≥ 1` (parte das
relações de Bost–Connes, sem estrela). -/
structure FamiliaDeBostConnes (A : Type) [Ring A] where
  mu : ℕ → A
  muAdj : ℕ → A
  iso : ∀ n, 1 ≤ n → muAdj n * mu n = 1
  mult : ∀ m n, 1 ≤ m → 1 ≤ n → mu m * mu n = mu (m * n)

namespace FamiliaDeBostConnes

variable {A : Type} [Ring A] (F : FamiliaDeBostConnes A)

/-- ★★★ A ESCALA 1 É A UNIDADE: `μ₁ = 1`. -/
theorem o_um_e_a_unidade : F.mu 1 = 1 := by
  have h : F.mu 1 * F.mu 1 = F.mu 1 := by
    have := F.mult 1 1 le_rfl le_rfl
    simpa using this
  calc F.mu 1 = 1 * F.mu 1 := (one_mul _).symm
    _ = F.muAdj 1 * F.mu 1 * F.mu 1 := by rw [F.iso 1 le_rfl]
    _ = F.muAdj 1 * (F.mu 1 * F.mu 1) := by rw [mul_assoc]
    _ = F.muAdj 1 * F.mu 1 := by rw [h]
    _ = 1 := F.iso 1 le_rfl

end FamiliaDeBostConnes

/-! ## 2. O peso do alcance -/

/-- ★★★★ O PESO DO ALCANCE: para `ω` linear com `ω 1 = 1`, se `ω (muAdj n * (c • mu n)) = ω (mu n * muAdj n)`
    (a condição KMS no gerador `n`, como hipótese), então `ω (mu n * muAdj n) = c`. A escolha `c = n^{−β}` é a
    da dinâmica `σ_t(μ_n) = n^{it}·μ_n` [KNOWN, não tipada]. -/
theorem o_peso_do_alcance {A : Type} [Ring A] [Algebra ℂ A] (F : FamiliaDeBostConnes A)
    (ω : A →ₗ[ℂ] ℂ) (h1 : ω 1 = 1) {n : ℕ} (hn : 1 ≤ n) (c : ℂ)
    (hkms : ω (F.muAdj n * (c • F.mu n)) = ω (F.mu n * F.muAdj n)) :
    ω (F.mu n * F.muAdj n) = c := by
  rw [← hkms, mul_smul_comm, F.iso n hn, map_smul, h1, smul_eq_mul, mul_one]

/-- O peso da escala `n` em `β`: `n^{−β}`. -/
def peso (β : ℝ) (n : ℕ) : ℝ := (n : ℝ) ^ (-β)

/-- ★★★ O PESO É MULTIPLICATIVO: `(mn)^{−β} = m^{−β}·n^{−β}`. -/
theorem o_peso_e_multiplicativo (β : ℝ) (m n : ℕ) : peso β (m * n) = peso β m * peso β n := by
  simp only [peso, Nat.cast_mul]
  exact Real.mul_rpow (by positivity) (by positivity)

/-- O peso é menor que 1 acima da unidade, para `β > 0`. -/
theorem o_peso_e_menor_que_um {β : ℝ} (hβ : 0 < β) {n : ℕ} (hn : 2 ≤ n) : peso β n < 1 := by
  have h1 : (1 : ℝ) < (n : ℝ) := by
    have : (1 : ℕ) < n := by omega
    exact_mod_cast this
  exact Real.rpow_lt_one_of_one_lt_of_neg h1 (neg_neg_iff_pos.mpr hβ)

/-- ★★★ O PESO NÃO É TRACIAL: para `n ≥ 2` e `β > 0`, nenhum funcional tracial normalizado
    satisfaz a condição KMS da escala (o traço daria 1, e o peso é menor que 1). -/
theorem o_peso_nao_e_tracial {A : Type} [Ring A] [Algebra ℂ A] (F : FamiliaDeBostConnes A)
    (ω : A →ₗ[ℂ] ℂ) (h1 : ω 1 = 1) {n : ℕ} (hn : 2 ≤ n) {β : ℝ} (hβ : 0 < β)
    (htr : ∀ x y : A, ω (x * y) = ω (y * x))
    (hkms : ω (F.muAdj n * (((peso β n : ℝ) : ℂ) • F.mu n)) = ω (F.mu n * F.muAdj n)) :
    False := by
  have h := o_peso_do_alcance F ω h1 (show 1 ≤ n by omega) _ hkms
  rw [htr (F.mu n) (F.muAdj n), F.iso n (show 1 ≤ n by omega), h1] at h
  have hr : peso β n = 1 := by
    have := h.symm
    exact_mod_cast this
  have hlt := o_peso_e_menor_que_um hβ hn
  rw [hr] at hlt
  exact lt_irrefl 1 hlt

/-! ## 3. A fatoração dos pesos -/

/-- O peso de um produto de positivos é o produto dos pesos. -/
theorem peso_da_lista (β : ℝ) : ∀ l : List ℕ, (∀ p ∈ l, 0 < p) →
    ((l.prod : ℕ) : ℝ) ^ (-β) = (l.map (fun p : ℕ => (p : ℝ) ^ (-β))).prod := by
  intro l
  induction l with
  | nil => intro _; simp
  | cons p l ih =>
    intro hpos
    have hl : ∀ q ∈ l, 0 < q := fun q hq => hpos q (List.mem_cons_of_mem p hq)
    simp only [List.prod_cons, List.map_cons, Nat.cast_mul]
    rw [Real.mul_rpow (by positivity) (by positivity), ih hl]

/-- ★★★★ A FATORAÇÃO DOS PESOS: para `n ≠ 0`, `n^{−β}` é o produto dos `p^{−β}` sobre a lista dos fatores
    primos de `n`. Leitura [ONTO]: `log p` como as frequências que geram as demais. -/
theorem os_primos_geram_as_frequencias (β : ℝ) {n : ℕ} (hn : n ≠ 0) :
    peso β n = (n.primeFactorsList.map (fun p : ℕ => (p : ℝ) ^ (-β))).prod := by
  simp only [peso]
  conv_lhs => rw [← Nat.prod_primeFactorsList hn]
  exact peso_da_lista β _ fun p hp => (Nat.prime_of_mem_primeFactorsList hp).pos

/-! ## 4. O limiar em β = 1 -/

/-- ★★★ A FUNÇÃO DE PARTIÇÃO: `Σ n^{−β}` converge ⇔ `β > 1`. -/
theorem a_particao_converge_so_acima_de_um (β : ℝ) :
    Summable (fun n : ℕ => (((n : ℝ)) ^ β)⁻¹) ↔ 1 < β :=
  Real.summable_nat_rpow_inv

/-- ★★★★ O MESMO LIMIAR NOS PRIMOS: `Σ_p p^{−β}` converge ⇔ `β > 1`, o limiar de somabilidade de
    `Σ n^{−β}`. -/
theorem a_transicao_esta_nos_primos (β : ℝ) :
    Summable (fun p : Nat.Primes => (p : ℝ) ^ (-β)) ↔ 1 < β := by
  rw [Nat.Primes.summable_rpow]
  constructor
  · intro h
    linarith
  · intro h
    linarith

/-- ★★★ EM β = 1 A SOMA DOS INVERSOS DOS PRIMOS DIVERGE. -/
theorem em_beta_um_os_primos_divergem :
    ¬ Summable (fun p : Nat.Primes => (p : ℝ) ^ (-(1 : ℝ))) := by
  rw [a_transicao_esta_nos_primos]
  norm_num

/-- ★★★ SEM NORMALIZAÇÃO ABAIXO DE 1: em `β ≤ 1`, nenhum `Z` real é soma de `Σ n^{−β}`; os estados KMS não
    entram no enunciado. -/
theorem nao_ha_gibbs_abaixo_de_um {β : ℝ} (hβ : β ≤ 1) :
    ¬ ∃ Z : ℝ, HasSum (fun n : ℕ => (((n : ℝ)) ^ β)⁻¹) Z := by
  rintro ⟨Z, hZ⟩
  have : (1 : ℝ) < β := (a_particao_converge_so_acima_de_um β).mp ⟨Z, hZ⟩
  linarith

/-! ## 5. Acima de 1, a partição é a zeta -/

/-- ★★★★ A PARTIÇÃO É A ZETA E OS PRIMOS ENTRAM PELO PRODUTO DE EULER: para `β > 1`,
    `ζ(β) = Σ 1/n^β` e `ζ(β) = ∏'_p (1 − p^{−β})⁻¹`. -/
theorem a_particao_e_a_zeta_e_o_produto_de_euler {β : ℝ} (hβ : 1 < β) :
    riemannZeta (β : ℂ) = ∑' n : ℕ, 1 / (n : ℂ) ^ (β : ℂ) ∧
    ∏' p : Nat.Primes, (1 - (p : ℂ) ^ (-(β : ℂ)))⁻¹ = riemannZeta (β : ℂ) := by
  have hs : 1 < ((β : ℂ)).re := by simpa using hβ
  exact ⟨zeta_eq_tsum_one_div_nat_cpow hs, riemannZeta_eulerProduct_tprod hs⟩

/-! ## 6. O elo com o Nome -/

/-- ★★★★ O ELO COM O NOME: `peso 1 2 = 1/2 = e^{−log 2}`; a escada `{(1/2)ᵏ}` é a imagem dos monômios de
    Cuntz, e `1/2` é a única razão abaixo de 1 que a dá. Leitura [ONTO]: esse `1/2` como o peso do alcance de
    `μ₂` em `β = 1` e como o `λ` do Nome, que na dinâmica de calibre de Cuntz aparece em `β = log 2`. -/
theorem o_elo_com_o_nome :
    peso 1 2 = 1 / 2 ∧
    Real.exp (-Real.log 2) = 1 / 2 ∧
    TGLExt.AFitaEARessonancia.escada (1 / 2) =
      Set.range (fun m : TGLExt.OTipoIIIDeCuntz.Mono =>
        ((1 : ℝ) / 2) ^ ((m.1.length : ℤ) - m.2.length)) ∧
    (∀ μ : ℝ, μ < 1 → TGLExt.AFitaEARessonancia.escada μ
      = TGLExt.AFitaEARessonancia.escada (1 / 2) → μ = 1 / 2) := by
  refine ⟨?_, ?_, TGLExt.AFitaEARessonancia.a_escada_de_cuntz,
    TGLExt.AFitaEARessonancia.so_a_meia_escada_e_a_do_nome⟩
  · rw [peso, Real.rpow_neg_one]
    norm_num
  · rw [Real.exp_neg, Real.exp_log (by norm_num : (0 : ℝ) < 2)]
    norm_num

/-! ## 7. A síntese -/

/-- ★★★★ A ARITMÉTICA DE BOST–CONNES (o sistema não é formalizado).
    (i) a escala 1 é a unidade e o peso é multiplicativo: `(mn)^{−β} = m^{−β}·n^{−β}`;
    (ii) com a condição KMS no gerador `n` como hipótese, `ω (mu n * muAdj n) = c`;
    (iii) `n^{−β}` é o produto dos `p^{−β}` da fatoração;
    (iv) `Σ n^{−β}` converge ⇔ `β > 1`, e `Σ_p p^{−β}` tem o MESMO limiar;
    (v) em `β ≤ 1`, nenhum `Z` real é soma de `Σ n^{−β}`;
    (vi) acima de 1, `ζ(β) = Σ 1/n^β` e `ζ(β) = ∏'_p (1 − p^{−β})⁻¹`;
    (vii) `peso 1 2 = 1/2`. -/
theorem o_sistema_de_bost_connes :
    (∀ (A : Type) [Ring A] (F : FamiliaDeBostConnes A), F.mu 1 = 1) ∧
    (∀ (β : ℝ) (m n : ℕ), peso β (m * n) = peso β m * peso β n) ∧
    (∀ (A : Type) [Ring A] [Algebra ℂ A] (F : FamiliaDeBostConnes A) (ω : A →ₗ[ℂ] ℂ) (n : ℕ)
        (c : ℂ), ω 1 = 1 → 1 ≤ n →
        ω (F.muAdj n * (c • F.mu n)) = ω (F.mu n * F.muAdj n) →
        ω (F.mu n * F.muAdj n) = c) ∧
    (∀ (β : ℝ) (n : ℕ), n ≠ 0 →
        peso β n = (n.primeFactorsList.map (fun p : ℕ => (p : ℝ) ^ (-β))).prod) ∧
    (∀ β : ℝ, Summable (fun n : ℕ => (((n : ℝ)) ^ β)⁻¹) ↔ 1 < β) ∧
    (∀ β : ℝ, Summable (fun p : Nat.Primes => (p : ℝ) ^ (-β)) ↔ 1 < β) ∧
    (∀ β : ℝ, β ≤ 1 → ¬ ∃ Z : ℝ, HasSum (fun n : ℕ => (((n : ℝ)) ^ β)⁻¹) Z) ∧
    (∀ β : ℝ, 1 < β → riemannZeta (β : ℂ) = ∑' n : ℕ, 1 / (n : ℂ) ^ (β : ℂ) ∧
        ∏' p : Nat.Primes, (1 - (p : ℂ) ^ (-(β : ℂ)))⁻¹ = riemannZeta (β : ℂ)) ∧
    peso 1 2 = 1 / 2 := by
  refine ⟨fun _ _ F => F.o_um_e_a_unidade, o_peso_e_multiplicativo,
    ?_, fun β n hn => os_primos_geram_as_frequencias β hn,
    a_particao_converge_so_acima_de_um, a_transicao_esta_nos_primos,
    fun _ hβ => nao_ha_gibbs_abaixo_de_um hβ,
    fun _ hβ => a_particao_e_a_zeta_e_o_produto_de_euler hβ, o_elo_com_o_nome.1⟩
  intro A _ _ F ω n c h1 hn hkms
  exact o_peso_do_alcance F ω h1 hn c hkms

end

end TGLExt.OSistemaDeBostConnes
