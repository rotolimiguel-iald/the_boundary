import Mathlib.NumberTheory.EulerProduct.DirichletLSeries
import Mathlib.NumberTheory.SumPrimeReciprocals
import TGLExt.AFitaEARessonancia

/-!
# O sistema de Bost–Connes: os primos como frequências KMS e a transição em β = 1

Continuação de `AFitaEARessonancia` (a parede do produto de Euler: os primos não são polos do
espectro modular, são frequências). Aqui se tipa o que É teorema no lugar daquela leitura: o
sistema de Bost–Connes — as isometrias `μ_n` que escalam a fita por `n`, a dinâmica `σ_t(μ_n) =
n^{it}·μ_n`, o peso KMS `n^{−β}` do alcance de `μ_n`, a função de partição `Σ n^{−β}` e a transição
de fase em `β = 1`. E o elo com o Nome: o `λ = 1/2` de Cuntz é o peso de `μ₂` em `β = 1`.

A Mathlib não tem o sistema de Bost–Connes (nem produtos cruzados de C*-álgebras, nem estados KMS).
Tem, e aqui se usa: o produto de Euler da zeta (`riemannZeta_eulerProduct_tprod`), o limiar da
`p`-série (`Real.summable_nat_rpow_inv`), o limiar da série sobre os primos
(`Nat.Primes.summable_rpow`) e a divergência da soma dos inversos dos primos
(`Nat.Primes.not_summable_one_div`).

## O que se prova

1. A FAMÍLIA DE BOST–CONNES em qualquer anel: `μ_n* μ_n = 1` (isometrias) e `μ_m μ_n = μ_{mn}`
   (a escala compõe). ★★★ `o_um_e_a_unidade`: `μ₁ = 1`.
2. O PESO DO ALCANCE. ★★★★ `o_peso_do_alcance`: com `σ_{iβ}(μ_n) = c·μ_n`, a condição KMS no
   gerador `n` dá `ω(μ_n μ_n*) = c`; na dinâmica de escala `c = n^{−β}`. ★★★
   `o_peso_nao_e_tracial`: para `n ≥ 2` e `β > 0` esse peso não é tracial (o traço daria 1).
3. OS PRIMOS GERAM AS FREQUÊNCIAS. ★★★★ `os_primos_geram_as_frequencias`: `n^{−β}` é o produto dos
   `p^{−β}` sobre a fatoração de `n`. As frequências do sistema são geradas, multiplicativamente,
   pelas dos primos — é nisso que «os primos são as frequências» é teorema (e não em polos).
   ★★★ `o_peso_e_multiplicativo`.
4. A TRANSIÇÃO EM β = 1. ★★★ `a_particao_converge_so_acima_de_um`: `Σ n^{−β}` converge ⇔ `β > 1`.
   ★★★★ `a_transicao_esta_nos_primos`: a soma SÓ sobre os primos tem exatamente o mesmo limiar —
   quem decide a transição são as frequências dos primos. ★★★ `em_beta_um_os_primos_divergem`
   (`β = 1`: até a soma dos inversos dos primos diverge). ★★★ `nao_ha_gibbs_abaixo_de_um`: em
   `β ≤ 1` não existe constante de normalização (nenhum `Z` com `HasSum`), logo não há peso de
   Gibbs sobre a órbita.
5. ACIMA DE 1, A PARTIÇÃO É A ZETA. ★★★★ `a_particao_e_a_zeta_e_o_produto_de_euler`: para `β > 1`,
   `ζ(β) = Σ 1/n^β` e `ζ(β) = ∏'_p (1 − p^{−β})⁻¹` (Mathlib). É assim que os primos entram: pelo
   produto de Euler da função de partição, não como polos.
6. O ELO COM O NOME. ★★★★ `o_elo_com_o_nome`: o peso do alcance de `μ₂` em `β = 1` é `1/2`, que é
   `e^{−log 2}` — o mesmo `λ` do Nome, que na dinâmica de calibre de Cuntz aparece em `β = log 2`
   (`OTipoIIIDeCuntz.kms_so_em_log_dois`); e a escada `{(1/2)ᵏ}` é o espectro modular do Nome, com
   `1/2` como única razão abaixo de 1 que a dá (`OEstadoKMSDeCuntz.o_invariante_lambda`).

★★★★ `o_sistema_de_bost_connes` junta tudo.

## Parede (o que NÃO está tipado)

* A classificação KMS do sistema: em Bost–Connes o estado KMS é único para `0 < β ≤ 1`, e é
  ACIMA de `β = 1` que há quebra espontânea de simetria (os estados KMS_β extremos formam um
  espaço homogêneo principal sobre `Ẑ*`, com a ação de `Gal(ℚ^ab/ℚ)`). O que está aqui é a
  aritmética que a classificação lê (limiar, partição, produto de Euler, peso do alcance). A
  parte da classificação que é teorema está em `AClassificacaoKMSDeBostConnes` (único na escala,
  e a quebra não se vê nos monômios da escala); a decomposição extremal e a ação de `Ẑ*` seguem
  fora, por pedirem o produto cruzado.
* O produto cruzado `C*(ℚ/ℤ) ⋊ ℕ^×` e a parte comutativa `e(r)`, `r ∈ ℚ/ℤ`, com a relação
  `μ_n e(r) μ_n* = (1/n)·Σ_{ns = r} e(s)`: a Mathlib não tem produtos cruzados, e não se constrói
  aqui. Tipada está a parte isométrica (`μ_n* μ_n = 1`, `μ_m μ_n = μ_{mn}`), que é onde vive a
  frequência.
* A positividade do estado KMS de Bost–Connes (para Cuntz ela está em `OEstadoKMSDeCuntz`).
-/

set_option autoImplicit false

namespace TGLExt.OSistemaDeBostConnes

noncomputable section

/-! ## 1. A família de Bost–Connes -/

/-- As isometrias da escala: `μ_n* μ_n = 1` e `μ_m μ_n = μ_{mn}` (a escala compõe). -/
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

/-- ★★★★ O PESO DO ALCANCE: com `σ_{iβ}(μ_n) = c·μ_n`, a condição KMS no gerador `n` força
    `ω(μ_n μ_n*) = c`. Na dinâmica de escala (`σ_t(μ_n) = n^{it}·μ_n`) isso é `n^{−β}`. -/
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

/-! ## 3. Os primos geram as frequências -/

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

/-- ★★★★ OS PRIMOS GERAM AS FREQUÊNCIAS: `n^{−β}` é o produto dos `p^{−β}` sobre a fatoração de
    `n`. As frequências do sistema são geradas, multiplicativamente, pelas dos primos — é isto que
    é teorema em «os primos são as frequências», e não um polo em `s = p`. -/
theorem os_primos_geram_as_frequencias (β : ℝ) {n : ℕ} (hn : n ≠ 0) :
    peso β n = (n.primeFactorsList.map (fun p : ℕ => (p : ℝ) ^ (-β))).prod := by
  simp only [peso]
  conv_lhs => rw [← Nat.prod_primeFactorsList hn]
  exact peso_da_lista β _ fun p hp => (Nat.prime_of_mem_primeFactorsList hp).pos

/-! ## 4. A transição em β = 1 -/

/-- ★★★ A FUNÇÃO DE PARTIÇÃO: `Σ n^{−β}` converge ⇔ `β > 1`. -/
theorem a_particao_converge_so_acima_de_um (β : ℝ) :
    Summable (fun n : ℕ => (((n : ℝ)) ^ β)⁻¹) ↔ 1 < β :=
  Real.summable_nat_rpow_inv

/-- ★★★★ A TRANSIÇÃO ESTÁ NOS PRIMOS: a soma só sobre os primos tem exatamente o mesmo limiar
    `β = 1` da função de partição inteira. Quem decide a transição são as frequências dos primos. -/
theorem a_transicao_esta_nos_primos (β : ℝ) :
    Summable (fun p : Nat.Primes => (p : ℝ) ^ (-β)) ↔ 1 < β := by
  rw [Nat.Primes.summable_rpow]
  constructor
  · intro h
    linarith
  · intro h
    linarith

/-- ★★★ EM β = 1 ATÉ OS PRIMOS DIVERGEM. -/
theorem em_beta_um_os_primos_divergem :
    ¬ Summable (fun p : Nat.Primes => (p : ℝ) ^ (-(1 : ℝ))) := by
  rw [a_transicao_esta_nos_primos]
  norm_num

/-- ★★★ ABAIXO DE 1 NÃO HÁ GIBBS: em `β ≤ 1` não existe constante de normalização para os pesos
    da órbita, logo não há peso de Gibbs (a parede abaixo da transição). -/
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

/-- ★★★★ O ELO COM O NOME: o peso do alcance de `μ₂` em `β = 1` é `1/2` — que é `e^{−log 2}`, o
    mesmo `λ` do Nome, que na dinâmica de calibre de Cuntz aparece em `β = log 2`; a escada
    `{(1/2)ᵏ}` é o espectro modular do Nome, e `1/2` é a única razão abaixo de 1 que a dá. -/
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

/-- ★★★★ O SISTEMA DE BOST–CONNES.
    (i) a escala 1 é a unidade e o peso é multiplicativo: `(mn)^{−β} = m^{−β}·n^{−β}`;
    (ii) a condição KMS no gerador `n` dá `ω(μ_n μ_n*) = c` (na escala, `c = n^{−β}`);
    (iii) `n^{−β}` é o produto dos `p^{−β}` da fatoração: os primos geram as frequências;
    (iv) a partição converge ⇔ `β > 1`, e a soma só sobre os primos tem o MESMO limiar;
    (v) em `β ≤ 1` não há constante de normalização (sem Gibbs); em `β = 1` até os primos divergem;
    (vi) acima de 1 a partição é `ζ(β)` e `ζ(β) = ∏'_p (1 − p^{−β})⁻¹`;
    (vii) em `β = 1` o peso de `μ₂` é `1/2`: o `λ` do Nome. -/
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
