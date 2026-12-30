/-
# A PAREDE ABAIXO DE UM EM BOST–CONNES

Sobre `AQuebraDeSimetriaDeBostConnes` (`EstadoKMS`; para `β > 1` os estados de Gibbs das imersões
são estados KMS_β distintos). Para `0 < β ≤ 1` o estado KMS_β de Bost–Connes é único [KNOWN: Bost e
Connes, 1995]; aqui essa unicidade é provada dada a hipótese ergódica, e a hipótese é teorema em
`TGLExt.AErgodicidadeDeBostConnes`. O que se prova:

1. **Todo estado KMS é o seu caráter** (para todo β):
   * `o_fora_da_diagonal` (pela invariância e `a_fase_nao_e_um`), ★★★ `a_diagonal`
     (`φ(μ_n e(r) μ_n*) = n^{−β} φ(e(r))`, pela KMS em `μ_n`) e ★★★ `o_estado_e_o_carater`: o estado
     é determinado pela função `f(r) = φ(e(r))`;
   * ★★★★ `a_relacao_nos_caracteres`: `f` cumpre a relação de Bost–Connes
     `n^{−β} f(r) = (1/n) Σ_{j<n} f((r + j)/n)` (porque o estado respeita a relação que vale em
     toda representação, `a_relacao_de_bost_connes`).

2. ★★★★ **A unicidade das soluções Galois-invariantes** (`a_unicidade_galois_invariante`, para
   TODO β): se `f` e `g` cumprem a relação, dependem só do denominador (invariância de Galois) e
   coincidem em 0, então `f = g`. Indução forte no denominador: escolhido um primo `p ∣ d`, as
   `p` soluções de `p s ≡ p r` têm denominador que divide `d`, uma delas é `r`, e `p r` tem
   denominador menor. Daí ★★★★ `a_unicidade_dos_estados_invariantes`: dois estados KMS_β
   Galois-invariantes coincidem em todo monômio de índices positivos.

3. ★★★★ **Abaixo de 1 o vácuo some** (`nao_ha_parte_de_gibbs_abaixo_de_um`): em todo estado
   KMS_β, o valor no projetor `Q_T = ∏_{p∈T} (1 − μ_p μ_p*)`, expandido em monômios
   (`valorNoVacuo`), é `∏_{p∈T} (1 − p^{−β})` (★★★ `o_estado_no_vacuo`), e para `0 < β ≤ 1` há
   conjuntos finitos `T` de primos que o tornam menor que qualquer `ε > 0` (a soma de `p^{−β}` sobre
   os primos diverge, `Nat.Primes.summable_rpow`). O enunciado é sobre esses valores; a unicidade do
   estado não sai dele.

4. **A PAREDE** (`HipoteseErgodica β`: todo estado KMS_β é Galois-invariante — o conteúdo da
   ergodicidade da ação da escala nos adeles finitos, Bost–Connes 1995 / Neshveyev 2002):
   * ★★★★ `a_unicidade_dada_a_ergodicidade`: com a hipótese, há no máximo um estado KMS_β
     nos monômios de índices positivos;
   * ★★★★ `a_ergodicidade_falha_acima_de_um`: a hipótese é FALSA para `β > 1` (o estado de Gibbs
     padrão não é Galois-invariante). A hipótese só pode valer para `β ≤ 1`.

A hipótese é provada para `0 < β ≤ 1` em `TGLExt.AErgodicidadeDeBostConnes`. [OPEN]: a existência
do estado nesse intervalo pela fórmula explícita `f(r) = n^{−β} ∏_{p ∣ n} (1 − p^{β−1})/(1 − p^{−1})`, com `n`
o denominador de `r` [KNOWN: Bost e Connes, 1995].
-/
import TGLExt.AQuebraDeSimetriaDeBostConnes

namespace TGLExt.AParedeAbaixoDeUmDeBostConnes

open TGLExt.OsCaracteresDeBostConnes TGLExt.AQuebraDeSimetriaDeBostConnes
open TGLExt.OPositividadeDeBostConnes (peso peso_mul peso_um peso_nonneg)
open Real Complex
open scoped ComplexOrder

noncomputable section

/-! ## 1. Todo estado KMS é o seu caráter -/

/-- Fora da diagonal o estado KMS é zero: a invariância pelo fluxo e uma fase que não é 1. -/
theorem o_fora_da_diagonal {β : ℝ} {φ : Monomio → ℂ} (hφ : EstadoKMS β φ) {x : Monomio}
    (hm : 0 < x.m) (hn : 0 < x.n) (hne : x.m ≠ x.n) : φ x = 0 := by
  obtain ⟨t, ht⟩ := TGLExt.AClassificacaoKMSDeBostConnes.a_fase_nao_e_um
    (x := ((x.m, x.n) : TGLExt.OPositividadeDeBostConnes.Mono)) hm hn hne
  have h : (TGLExt.AClassificacaoKMSDeBostConnes.fase (x.m, x.n) t - 1) * φ x = 0 := by
    rw [sub_mul, one_mul, hφ.invariante x hn t, sub_self]
  rcases mul_eq_zero.mp h with h1 | h2
  · exact absurd (sub_eq_zero.mp h1) ht
  · exact h2

/-- ★★★ A DIAGONAL: `φ(μ_n e(r) μ_n*) = n^{−β} φ(e(r))`, pela KMS em `μ_n` aplicada a
    `e(r) μ_n*`. -/
theorem a_diagonal {β : ℝ} {φ : Monomio → ℂ} (hφ : EstadoKMS β φ) {n : ℕ} (hn : 0 < n)
    (r : ℚ) : φ ⟨n, r, n⟩ = ((peso β n : ℝ) : ℂ) * φ (car r) := by
  have h := hφ.kms_mu n hn ⟨1, r, n⟩ hn
  have h1 : produto (μ n) ⟨1, r, n⟩ = ⟨n, r, n⟩ := by
    simp [produto, μ]
  have h2 : produto ⟨1, r, n⟩ (μ n) = car r := by
    simp [produto, μ, car, Nat.div_self hn]
  rw [h1, h2] at h
  exact h

/-- ★★★ O ESTADO É O SEU CARÁTER: `φ(μ_m e(r) μ_n*) = [m = n] n^{−β} φ(e(r))`. -/
theorem o_estado_e_o_carater {β : ℝ} {φ : Monomio → ℂ} (hφ : EstadoKMS β φ) {x : Monomio}
    (hm : 0 < x.m) (hn : 0 < x.n) :
    φ x = if x.m = x.n then ((peso β x.n : ℝ) : ℂ) * φ (car x.r) else 0 := by
  by_cases h : x.m = x.n
  · rw [if_pos h]
    obtain ⟨m, r, n⟩ := x
    have h' : m = n := h
    have hn' : 0 < n := hn
    subst h'
    exact a_diagonal hφ hn' r
  · rw [if_neg h]
    exact o_fora_da_diagonal hφ hm hn h

/-- ★★★★ A RELAÇÃO NOS CARACTERES: `n^{−β} f(r) = (1/n) Σ_{j<n} f((r + j)/n)`, com
    `f(r) = φ(e(r))`. O estado respeita a relação de Bost–Connes, que vale em toda
    representação. -/
theorem a_relacao_nos_caracteres {β : ℝ} {φ : Monomio → ℂ} (hφ : EstadoKMS β φ) {n : ℕ}
    (hn : 0 < n) (r : ℚ) :
    ((peso β n : ℝ) : ℂ) * φ (car r)
      = ∑ j ∈ Finset.range n, (1 / (n : ℂ)) * φ (car ((r + j) / n)) := by
  rw [← a_diagonal hφ hn r]
  have key := hφ.respeita (n + 1)
    (Fin.cons (1 : ℂ) (fun _ => -(1 / (n : ℂ))))
    (Fin.cons (⟨n, r, n⟩ : Monomio) (fun j : Fin n => car ((r + ((j : ℕ) : ℚ)) / n)))
    (fun e t k => by
      rw [Fin.sum_univ_succ]
      simp only [Fin.cons_zero, Fin.cons_succ]
      rw [one_mul, a_relacao_de_bost_connes e hn r t k,
        Fin.sum_univ_eq_sum_range
          (fun j : ℕ => -(1 / (n : ℂ)) * coef e.toCarater (car ((r + j) / n)) t k) n,
        ← Finset.sum_add_distrib]
      refine Finset.sum_eq_zero (fun j _ => ?_)
      rw [show car ((r + j) / n) = ⟨1, (r + j) / n, 1⟩ from rfl]
      ring)
  rw [Fin.sum_univ_succ] at key
  simp only [Fin.cons_zero, Fin.cons_succ] at key
  rw [one_mul, Fin.sum_univ_eq_sum_range
    (fun j : ℕ => -(1 / (n : ℂ)) * φ (car ((r + j) / n))) n] at key
  have hneg : ∑ j ∈ Finset.range n, -(1 / (n : ℂ)) * φ (car ((r + j) / n))
      = -∑ j ∈ Finset.range n, (1 / (n : ℂ)) * φ (car ((r + j) / n)) := by
    rw [← Finset.sum_neg_distrib]
    exact Finset.sum_congr rfl (fun j _ => by ring)
  rw [hneg] at key
  linear_combination key

/-! ## 2. A unicidade das soluções Galois-invariantes -/

/-- A função só depende do denominador: é invariante pela ação de Galois `r ↦ u r`,
    `u ∈ Ẑ*` (que preserva o denominador e é transitiva em cada denominador). -/
def InvarianteDeGalois (f : ℚ → ℂ) : Prop := ∀ r s : ℚ, r.den = s.den → f r = f s

/-- A relação de Bost–Connes nos caracteres. -/
def RelacaoBC (β : ℝ) (f : ℚ → ℂ) : Prop :=
  ∀ n : ℕ, 0 < n → ∀ r : ℚ,
    ((peso β n : ℝ) : ℂ) * f r = ∑ j ∈ Finset.range n, (1 / (n : ℂ)) * f ((r + j) / n)

/-- Se `q · M` é inteiro, o denominador de `q` divide `M`. -/
theorem den_dvd_de_inteiro {q : ℚ} {M : ℕ} (hM : 0 < M) {z : ℤ} (h : q * M = z) :
    q.den ∣ M := by
  have hM' : ((M : ℤ) : ℚ) ≠ 0 := by
    rw [Int.cast_natCast]
    exact Nat.cast_ne_zero.mpr hM.ne'
  have hq : q = (z : ℚ) / ((M : ℤ) : ℚ) := (eq_div_iff hM').mpr (by rw [Int.cast_natCast]; exact h)
  have h2 := Rat.den_dvd z M
  rw [Rat.divInt_eq_div, ← hq] at h2
  exact Int.natCast_dvd_natCast.mp h2

/-- ★★★★ A UNICIDADE DAS SOLUÇÕES GALOIS-INVARIANTES, para todo β: duas soluções da relação de
    Bost–Connes que só dependem do denominador e coincidem em 0 são iguais. -/
theorem a_unicidade_galois_invariante {β : ℝ} {f g : ℚ → ℂ} (hf : RelacaoBC β f)
    (hg : RelacaoBC β g) (hfi : InvarianteDeGalois f) (hgi : InvarianteDeGalois g)
    (h0 : f 0 = g 0) : ∀ r : ℚ, f r = g r := by
  suffices H : ∀ d : ℕ, ∀ r : ℚ, r.den = d → f r = g r from fun r => H r.den r rfl
  intro d
  refine Nat.strong_induction_on d ?_
  intro d ih r hr
  by_cases hd1 : d = 1
  · have h0' : r.den = (0 : ℚ).den := by rw [hr, hd1, Rat.den_zero]
    rw [hfi r 0 h0', hgi r 0 h0', h0]
  · have hdpos : 0 < d := by
      rw [← hr]
      exact r.den_pos
    obtain ⟨p, hp, hpd⟩ := Nat.exists_prime_and_dvd hd1
    obtain ⟨d', hd'⟩ := hpd
    have hp2 : 2 ≤ p := hp.two_le
    have hd'pos : 0 < d' := by
      rcases Nat.eq_zero_or_pos d' with h | h
      · rw [h, Nat.mul_zero] at hd'
        omega
      · exact h
    have hpq : (p : ℚ) ≠ 0 := Nat.cast_ne_zero.mpr hp.ne_zero
    have hrd : r * (d : ℚ) = r.num := by
      rw [← hr]
      exact Rat.mul_den_eq_num r
    -- o denominador de `p r` é menor
    have htden : ((p : ℚ) * r).den < d := by
      have h1 : (p : ℚ) * r * (d' : ℚ) = ((r.num : ℤ) : ℚ) := by
        rw [← hrd, hd', Nat.cast_mul]
        ring
      have h3 := Nat.le_of_dvd hd'pos (den_dvd_de_inteiro hd'pos h1)
      have h4 : d' < d := by
        rw [hd']
        nlinarith
      omega
    -- as soluções de `p s ≡ p r` têm denominador que divide `d`
    have hsden : ∀ j : ℕ, ((((p : ℚ) * r + j) / p)).den ∣ d := by
      intro j
      refine den_dvd_de_inteiro hdpos (z := r.num + ((j * d' : ℕ) : ℤ)) ?_
      have e1 : (d : ℚ) = (p : ℚ) * d' := by rw [hd', Nat.cast_mul]
      rw [Int.cast_add, ← hrd, e1]
      push_cast
      rw [div_mul_eq_mul_div, div_eq_iff hpq]
      ring
    have hs0 : ((p : ℚ) * r + ((0 : ℕ) : ℚ)) / p = r := by
      rw [Nat.cast_zero, add_zero, mul_div_cancel_left₀ r hpq]
    -- a separação da soma: a classe de denominador `d` e o resto
    have hsplit : ∀ u : ℚ → ℂ, InvarianteDeGalois u →
        ∑ j ∈ Finset.range p, (1 / (p : ℂ)) * u (((p : ℚ) * r + j) / p)
          = (∑ j ∈ Finset.range p, (1 / (p : ℂ))
              * (if ((((p : ℚ) * r + j) / p)).den = d then (1 : ℂ) else 0)) * u r
            + ∑ j ∈ Finset.range p, (1 / (p : ℂ))
              * (if ((((p : ℚ) * r + j) / p)).den = d then (0 : ℂ)
                else u (((p : ℚ) * r + j) / p)) := by
      intro u hu
      rw [Finset.sum_mul, ← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl (fun j _ => ?_)
      by_cases hj : ((((p : ℚ) * r + j) / p)).den = d
      · rw [if_pos hj, if_pos hj, hu _ r (hj.trans hr.symm)]
        ring
      · rw [if_neg hj, if_neg hj]
        ring
    have hE : ∑ j ∈ Finset.range p, (1 / (p : ℂ))
          * (if ((((p : ℚ) * r + j) / p)).den = d then (0 : ℂ) else f (((p : ℚ) * r + j) / p))
        = ∑ j ∈ Finset.range p, (1 / (p : ℂ))
          * (if ((((p : ℚ) * r + j) / p)).den = d then (0 : ℂ)
            else g (((p : ℚ) * r + j) / p)) := by
      refine Finset.sum_congr rfl (fun j _ => ?_)
      by_cases hj : ((((p : ℚ) * r + j) / p)).den = d
      · rw [if_pos hj, if_pos hj]
      · rw [if_neg hj, if_neg hj,
          ih _ (lt_of_le_of_ne (Nat.le_of_dvd hdpos (hsden j)) hj) _ rfl]
    have hD : (∑ j ∈ Finset.range p, (1 / (p : ℂ))
        * (if ((((p : ℚ) * r + j) / p)).den = d then (1 : ℂ) else 0)) ≠ 0 := by
      rw [← Finset.mul_sum, Finset.sum_boole]
      refine mul_ne_zero (one_div_ne_zero (Nat.cast_ne_zero.mpr hp.ne_zero)) ?_
      refine Nat.cast_ne_zero.mpr (Finset.card_ne_zero_of_mem (a := 0) ?_)
      refine Finset.mem_filter.mpr ⟨Finset.mem_range.mpr hp.pos, ?_⟩
      rw [hs0, hr]
    have hft : f ((p : ℚ) * r) = g ((p : ℚ) * r) := ih _ htden _ rfl
    have hF := hf p hp.pos ((p : ℚ) * r)
    have hG := hg p hp.pos ((p : ℚ) * r)
    rw [hsplit f hfi, hft, hE] at hF
    rw [hsplit g hgi] at hG
    exact mul_left_cancel₀ hD (add_right_cancel (hF.symm.trans hG))

/-- ★★★★ DOIS ESTADOS KMS_β GALOIS-INVARIANTES SÃO IGUAIS (em todo monômio com `m, n > 0`),
    para todo β. -/
theorem a_unicidade_dos_estados_invariantes {β : ℝ} {φ ψ : Monomio → ℂ} (hφ : EstadoKMS β φ)
    (hψ : EstadoKMS β ψ) (hφi : InvarianteDeGalois (fun r => φ (car r)))
    (hψi : InvarianteDeGalois (fun r => ψ (car r))) {x : Monomio} (hm : 0 < x.m)
    (hn : 0 < x.n) : φ x = ψ x := by
  have hf : ∀ r, φ (car r) = ψ (car r) :=
    a_unicidade_galois_invariante (fun n hn r => a_relacao_nos_caracteres hφ hn r)
      (fun n hn r => a_relacao_nos_caracteres hψ hn r) hφi hψi
      (hφ.normalizado.trans hψ.normalizado.symm)
  rw [o_estado_e_o_carater hφ hm hn, o_estado_e_o_carater hψ hm hn, hf]

/-! ## 3. Abaixo de 1 o vácuo some -/

/-- O valor do estado no projetor `Q_T = ∏_{p∈T} (1 − μ_p μ_p*)`, expandido nos monômios
    `μ_n μ_n*` com `n` o produto de cada parte de T. -/
def valorNoVacuo (φ : Monomio → ℂ) (T : Finset Nat.Primes) : ℂ :=
  ∑ S ∈ T.powerset, (-1 : ℂ) ^ S.card * φ ⟨∏ p ∈ S, (p : ℕ), 0, ∏ p ∈ S, (p : ℕ)⟩

theorem peso_do_produto (β : ℝ) (S : Finset Nat.Primes) :
    peso β (∏ p ∈ S, (p : ℕ)) = ∏ p ∈ S, peso β (p : ℕ) := by
  induction S using Finset.induction_on with
  | empty => simp [peso_um]
  | insert a S ha ih => rw [Finset.prod_insert ha, Finset.prod_insert ha, peso_mul, ih]

/-- ★★★ O ESTADO NO VÁCUO: em todo estado KMS_β, `φ(Q_T) = ∏_{p∈T} (1 − p^{−β})`. -/
theorem o_estado_no_vacuo {β : ℝ} {φ : Monomio → ℂ} (hφ : EstadoKMS β φ) (T : Finset Nat.Primes) :
    valorNoVacuo φ T = ((∏ p ∈ T, (1 - peso β (p : ℕ)) : ℝ) : ℂ) := by
  have hS : ∀ S ∈ T.powerset,
      (-1 : ℂ) ^ S.card * φ ⟨∏ p ∈ S, (p : ℕ), 0, ∏ p ∈ S, (p : ℕ)⟩
        = (∏ p ∈ S, -((peso β (p : ℕ) : ℝ) : ℂ)) * ∏ p ∈ T \ S, (1 : ℂ) := by
    intro S _
    have hpos : 0 < ∏ p ∈ S, (p : ℕ) := Finset.prod_pos (fun p _ => p.prop.pos)
    rw [a_diagonal hφ hpos 0, hφ.normalizado, mul_one, Finset.prod_const_one, mul_one,
      Finset.prod_neg, peso_do_produto, Complex.ofReal_prod]
  rw [valorNoVacuo, Finset.sum_congr rfl hS, ← Finset.prod_add, Complex.ofReal_prod]
  exact Finset.prod_congr rfl (fun p _ => by rw [Complex.ofReal_sub, Complex.ofReal_one]; ring)

theorem um_menos_peso_nonneg {β : ℝ} (hβ : 0 < β) (p : Nat.Primes) : 0 ≤ 1 - peso β (p : ℕ) := by
  have h1 : (1 : ℝ) ≤ ((p : ℕ) : ℝ) := by exact_mod_cast p.prop.one_lt.le
  have h2 : peso β (p : ℕ) ≤ 1 := Real.rpow_le_one_of_one_le_of_nonpos h1 (by linarith)
  linarith

/-- Para `0 < β ≤ 1` o produto `∏_{p∈T} (1 − p^{−β})` fica tão pequeno quanto se queira: a soma de
    `p^{−β}` sobre os primos diverge, e `1 − a ≤ e^{−a}`. -/
theorem o_vacuo_some_abaixo_de_um {β : ℝ} (hβ : 0 < β) (hβ1 : β ≤ 1) {ε : ℝ} (hε : 0 < ε) :
    ∃ T : Finset Nat.Primes, ∏ p ∈ T, (1 - peso β (p : ℕ)) < ε := by
  have hns : ¬ Summable (fun p : Nat.Primes => peso β (p : ℕ)) := by
    intro h
    have h' : Summable (fun p : Nat.Primes => ((p : ℕ) : ℝ) ^ (-β)) := h
    rw [Nat.Primes.summable_rpow] at h'
    linarith
  obtain ⟨T, hT⟩ : ∃ T : Finset Nat.Primes, -Real.log ε < ∑ p ∈ T, peso β (p : ℕ) := by
    by_contra hcon
    push Not at hcon
    exact hns (summable_of_sum_le (fun p => peso_nonneg β (p : ℕ)) hcon)
  refine ⟨T, lt_of_le_of_lt (Finset.prod_le_prod (g := fun p : Nat.Primes => Real.exp (-peso β (p : ℕ)))
    (fun p _ => um_menos_peso_nonneg hβ p) (fun p _ => ?_)) ?_⟩
  · show 1 - peso β (p : ℕ) ≤ Real.exp (-peso β (p : ℕ))
    linarith [Real.add_one_le_exp (-peso β (p : ℕ))]
  · show ∏ p ∈ T, Real.exp (-peso β (p : ℕ)) < ε
    rw [← Real.exp_sum, Finset.sum_neg_distrib]
    calc Real.exp (-∑ p ∈ T, peso β (p : ℕ)) < Real.exp (Real.log ε) :=
          Real.exp_lt_exp.mpr (by linarith)
      _ = ε := Real.exp_log hε

/-- ★★★★ NÃO HÁ PARTE DE GIBBS ABAIXO DE 1: em todo estado KMS_β com 0 < β ≤ 1, o projetor
    `Q_T` tem valor tão pequeno quanto se queira. (Para `β > 1`, o produto sobre todos os
    primos é `1/ζ(β) > 0` [KNOWN: Euler, 1737].) -/
theorem nao_ha_parte_de_gibbs_abaixo_de_um {β : ℝ} {φ : Monomio → ℂ} (hφ : EstadoKMS β φ)
    (hβ : 0 < β) (hβ1 : β ≤ 1) {ε : ℝ} (hε : 0 < ε) :
    ∃ T : Finset Nat.Primes, ‖valorNoVacuo φ T‖ < ε := by
  obtain ⟨T, hT⟩ := o_vacuo_some_abaixo_de_um hβ hβ1 hε
  refine ⟨T, ?_⟩
  have h0 : 0 ≤ ∏ p ∈ T, (1 - peso β (p : ℕ)) :=
    Finset.prod_nonneg (fun p _ => um_menos_peso_nonneg hβ p)
  rw [o_estado_no_vacuo hφ T, Complex.norm_real, Real.norm_of_nonneg h0]
  exact hT

/-! ## 4. A parede -/

/-- A PAREDE, como hipótese: todo estado KMS_β é Galois-invariante. Para `0 < β ≤ 1` é o conteúdo da
    ergodicidade da ação da escala ℚ*₊ nos adeles finitos [KNOWN: Bost e Connes, 1995; Neshveyev,
    2002]; é teorema em `TGLExt.AErgodicidadeDeBostConnes`. -/
def HipoteseErgodica (β : ℝ) : Prop :=
  ∀ φ : Monomio → ℂ, EstadoKMS β φ → InvarianteDeGalois (fun r => φ (car r))

/-- ★★★★ A UNICIDADE DADA A ERGODICIDADE: com a hipótese, dois estados KMS_β coincidem
    em todo monômio de índices positivos. -/
theorem a_unicidade_dada_a_ergodicidade {β : ℝ} (H : HipoteseErgodica β) {φ ψ : Monomio → ℂ}
    (hφ : EstadoKMS β φ) (hψ : EstadoKMS β ψ) {x : Monomio} (hm : 0 < x.m) (hn : 0 < x.n) :
    φ x = ψ x :=
  a_unicidade_dos_estados_invariantes hφ hψ (H φ hφ) (H ψ hψ) hm hn

/-- O estado de Gibbs da conjugada é o da imersão lido em `−r`. -/
theorem gibbs_da_conjugada (β : ℝ) (e : Imersao) (r : ℚ) :
    AQuebraDeSimetriaDeBostConnes.gibbs β e.conjugada (car r)
      = AQuebraDeSimetriaDeBostConnes.gibbs β e (car (-r)) := by
  have hc : ∀ s : ℚ, e.conjugada.χ s = e.χ (-s) := fun _ => rfl
  unfold AQuebraDeSimetriaDeBostConnes.gibbs car
  congr 1
  refine tsum_congr (fun k => ?_)
  rw [coef_car, coef_car, if_pos rfl, if_pos rfl, neg_mul, hc]

/-- ★★★★ A HIPÓTESE ERGÓDICA FALHA ACIMA DE 1: o estado de Gibbs padrão é KMS_β e não é
    Galois-invariante — se fosse, coincidiria com o da conjugada. A hipótese só pode valer
    para `β ≤ 1`. -/
theorem a_ergodicidade_falha_acima_de_um {β : ℝ} (hβ : 1 < β) : ¬ HipoteseErgodica β := by
  intro H
  have hi := H _ (o_estado_de_gibbs_e_kms hβ padrao)
  apply a_padrao_nao_e_a_conjugada
  refine os_estados_de_gibbs_determinam_a_imersao hβ (fun r => ?_) _
  rw [gibbs_da_conjugada]
  exact hi r (-r) (Rat.neg_den r).symm

end

end TGLExt.AParedeAbaixoDeUmDeBostConnes
