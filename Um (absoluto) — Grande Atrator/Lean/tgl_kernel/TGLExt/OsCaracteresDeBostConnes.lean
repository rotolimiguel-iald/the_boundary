/-
# OS CARACTERES DE BOST–CONNES

`AClassificacaoKMSDeBostConnes` deixou a parede escrita: a unicidade do estado KMS vale em toda a
escala `μ_m μ_n*` e para todo β, de modo que a quebra de simetria de Bost–Connes (acima de β = 1)
só pode morar na parte comutativa `e(r)`, `r ∈ ℚ/ℤ`, que não estava tipada. Aqui ela entra.

O caminho é o mesmo dos módulos anteriores — a representação canônica na escala — agora com os
caracteres. O caráter `e(r)` age em `ε_k` como `χ(r)^k`, onde `χ : ℚ/ℤ → ℂ` é uma IMERSÃO de ℚ/ℤ
nas raízes da unidade. O monômio `μ_m e(r) μ_n*` leva `ε_k` em `χ(r·(k/n))·ε_{m·(k/n)}` quando
`n ∣ k`, e em zero quando não (`coef`, o coeficiente de matriz).

1. **As relações de Bost–Connes** — tudo nos coeficientes, para toda imersão:
   * ★★★★ `o_produto_e_a_composicao`: o produto dos monômios `(μ_m e(r) μ_n*)(μ_a e(s) μ_b*) =
     μ_{m a'} e(a' r + n' s) μ_{b n'}*` (com `d = gcd(n, a)`, `a' = a/d`, `n' = n/d`) é a
     composição dos operadores; o produto não é ansatz.
   * ★★★ `o_adjunto`: `(μ_m e(r) μ_n*)* = μ_n e(−r) μ_m*` é o adjunto.
   * ★★★★ `a_relacao_de_bost_connes`: `μ_n e(r) μ_n* = (1/n) Σ_{j<n} e((r + j)/n)` — a relação que
     amarra a escala aos caracteres. Passa pela soma das raízes (`a_soma_das_raizes`).
   * as relações de apresentação nos monômios: `e(r)e(s) = e(r+s)`, `e(r)* = e(−r)`,
     `μ_n* μ_n = 1`, `μ_n* e(r) μ_n = e(n r)`.

2. **A relação força a imersão** (★★★★ `a_relacao_forca_a_fidelidade`): para um caráter
   qualquer de ℚ/ℤ, se a relação de Bost–Connes vale na representação, o caráter é fiel. Isto é:
   a álgebra só se representa assim por uma IMERSÃO de ℚ/ℤ nas raízes da unidade — e as imersões
   formam um torsor do grupo de Galois `Ẑ* = Aut(ℚ/ℤ)`. A simetria de Galois entra por força.

3. **O índice do nível N** (`o_indice`): numa imersão, `χ(1/N)` é raiz primitiva N-ésima
   (`primitiva`), logo `χ(1/N) = ζ_N^u` com `u` primo com N: é a classe da imersão em `(ℤ/N)ˣ`.
   A imersão padrão `e^{2πir}` tem índice 1; a conjugada tem índice `N − 1`; elas diferem
   (`a_padrao_nao_e_a_conjugada`).

4. **O projetor da classe** (★★★ `o_projetor_da_classe`): a combinação de caracteres
   `(1/N) Σ_a ζ^{−ab} e(a/N)` age em `ε_k` como o indicador de `u k ≡ b (mod N)`. É por ele que,
   no módulo seguinte, os estados de Gibbs das imersões se separam.
-/
import Mathlib.RingTheory.RootsOfUnity.Complex
import Mathlib.Algebra.Field.GeomSum

namespace TGLExt.OsCaracteresDeBostConnes

open Real Complex

noncomputable section

/-! ## 1. Caracteres e imersões de ℚ/ℤ -/

/-- Um caráter de ℚ/ℤ: multiplicativo e trivial em 1 (logo em ℤ). -/
structure Carater where
  χ : ℚ → ℂ
  mul : ∀ r s : ℚ, χ (r + s) = χ r * χ s
  um : χ 1 = 1

/-- Uma imersão de ℚ/ℤ nas raízes da unidade: um caráter fiel, `χ r = 1` só quando `r ∈ ℤ`. -/
structure Imersao extends Carater where
  fiel : ∀ r : ℚ, χ r = 1 → ∃ m : ℤ, r = m

namespace Carater

variable (c : Carater)

theorem zero : c.χ 0 = 1 := by
  have h := c.mul 0 1
  rw [zero_add, c.um, mul_one] at h
  exact h.symm

theorem neg (r : ℚ) : c.χ (-r) = (c.χ r)⁻¹ := by
  have h1 := c.mul r (-r)
  rw [add_neg_cancel, c.zero] at h1
  exact eq_inv_of_mul_eq_one_right h1.symm

theorem nsmul (n : ℕ) (r : ℚ) : c.χ (n * r) = c.χ r ^ n := by
  induction n with
  | zero => simp [c.zero]
  | succ n ih => rw [Nat.cast_succ, add_mul, one_mul, c.mul, ih, pow_succ]

theorem natCast (n : ℕ) : c.χ n = 1 := by
  have h := c.nsmul n 1
  rw [mul_one, c.um, one_pow] at h
  exact h

theorem intCast (m : ℤ) : c.χ (m : ℚ) = 1 := by
  rcases Int.eq_nat_or_neg m with ⟨n, h | h⟩ <;> subst h
  · rw [Int.cast_natCast]
    exact c.natCast n
  · rw [Int.cast_neg, Int.cast_natCast, c.neg, c.natCast n, inv_one]

/-- O caráter só vê ℚ módulo ℤ. -/
theorem add_int (r : ℚ) (m : ℤ) : c.χ (r + m) = c.χ r := by
  rw [c.mul, c.intCast, mul_one]

theorem pow_den (r : ℚ) : c.χ r ^ r.den = 1 := by
  rw [← c.nsmul, mul_comm, Rat.mul_den_eq_num, c.intCast]

/-- Os valores do caráter são raízes da unidade: norma 1. -/
theorem norm_eq_one (r : ℚ) : ‖c.χ r‖ = 1 := by
  have h2 : ‖c.χ r‖ ^ r.den = 1 := by rw [← norm_pow, c.pow_den, norm_one]
  exact (pow_eq_one_iff_of_nonneg (norm_nonneg _) r.den_ne_zero).mp h2

/-- O conjugado do caráter é o caráter do oposto. -/
theorem star_eq (r : ℚ) : star (c.χ r) = c.χ (-r) := by
  rw [c.neg]
  have h : c.χ r * star (c.χ r) = 1 := by
    rw [Complex.star_def, Complex.mul_conj, Complex.normSq_eq_norm_sq, c.norm_eq_one]
    norm_num
  exact eq_inv_of_mul_eq_one_right h

end Carater

namespace Imersao

variable (e : Imersao)

/-- No nível N, `χ(1/N)` é raiz primitiva N-ésima da unidade. -/
theorem primitiva {N : ℕ} (hN : N ≠ 0) : IsPrimitiveRoot (e.χ (1 / (N : ℚ))) N := by
  have hNq : (N : ℚ) ≠ 0 := Nat.cast_ne_zero.mpr hN
  refine ⟨?_, fun l hl => ?_⟩
  · rw [← e.toCarater.nsmul, mul_one_div_cancel hNq, e.um]
  · rw [← e.toCarater.nsmul] at hl
    obtain ⟨m, hm⟩ := e.fiel _ hl
    have h1 : (l : ℚ) = m * N := by
      rw [← hm, mul_assoc, one_div_mul_cancel hNq, mul_one]
    have h2 : (l : ℤ) = N * m := by
      rw [mul_comm]
      exact_mod_cast h1
    exact Int.natCast_dvd_natCast.mp ⟨m, h2⟩

/-- ★★★ O ÍNDICE DO NÍVEL N: `χ(1/N) = ζ_N^u` com `u < N` primo com N. É a classe da imersão em
    `(ℤ/N)ˣ` — o nível N do grupo de Galois. -/
theorem o_indice {N : ℕ} (hN : N ≠ 0) :
    ∃ u < N, u.Coprime N ∧ Complex.exp (2 * π * I / N) ^ u = e.χ (1 / (N : ℚ)) := by
  haveI : NeZero N := ⟨hN⟩
  have hz := Complex.isPrimitiveRoot_exp N hN
  obtain ⟨u, hu, hpow⟩ := hz.eq_pow_of_pow_eq_one (e.primitiva hN).pow_eq_one
  refine ⟨u, hu, ?_, hpow⟩
  have h := e.primitiva hN
  rw [← hpow] at h
  exact (hz.pow_iff_coprime (Nat.pos_of_ne_zero hN) u).mp h

/-- A imersão conjugada `r ↦ χ(−r)`: o elemento `−1` de `Ẑ*` (a conjugação complexa). -/
def conjugada : Imersao where
  χ r := e.χ (-r)
  mul r s := by
    show e.χ (-(r + s)) = e.χ (-r) * e.χ (-s)
    rw [neg_add, e.mul]
  um := by
    show e.χ (-1) = 1
    rw [e.toCarater.neg, e.um, inv_one]
  fiel r h := by
    obtain ⟨m, hm⟩ := e.fiel _ h
    exact ⟨-m, by push_cast; linarith⟩

end Imersao

/-- A imersão padrão: `χ(r) = e^{2πir}`. -/
def padrao : Imersao where
  χ r := Complex.exp (2 * π * I * r)
  mul r s := by simp only [Rat.cast_add, mul_add, Complex.exp_add]
  um := by simp only [Rat.cast_one, mul_one, Complex.exp_two_pi_mul_I]
  fiel r h := by
    obtain ⟨m, hm⟩ := Complex.exp_eq_one_iff.mp h
    refine ⟨m, ?_⟩
    have h2 : ((r : ℚ) : ℂ) = ((m : ℚ) : ℂ) := by
      push_cast
      apply mul_left_cancel₀ two_pi_I_ne_zero
      rw [hm]
      ring
    exact_mod_cast h2

theorem padrao_nivel (N : ℕ) :
    padrao.χ (1 / (N : ℚ)) = Complex.exp (2 * π * I / N) ^ 1 := by
  show Complex.exp (2 * π * I * ((1 / (N : ℚ) : ℚ) : ℂ)) = _
  rw [pow_one]
  congr 1
  push_cast
  ring

theorem conjugada_nivel {N : ℕ} (hN : N ≠ 0) :
    padrao.conjugada.χ (1 / (N : ℚ)) = Complex.exp (2 * π * I / N) ^ (N - 1) := by
  have hz := Complex.isPrimitiveRoot_exp N hN
  have h1 : Complex.exp (2 * π * I / N) ^ (N - 1) * Complex.exp (2 * π * I / N) = 1 := by
    rw [← pow_succ, Nat.sub_add_cancel (Nat.one_le_iff_ne_zero.mpr hN), hz.pow_eq_one]
  rw [eq_inv_of_mul_eq_one_left h1]
  show Complex.exp (2 * π * I * ((-(1 / (N : ℚ)) : ℚ) : ℂ)) = _
  rw [← Complex.exp_neg]
  congr 1
  push_cast
  ring

/-- A imersão padrão e a conjugada são imersões DIFERENTES: no nível 3 os índices são 1 e 2. -/
theorem a_padrao_nao_e_a_conjugada :
    padrao.χ (1 / ((3 : ℕ) : ℚ)) ≠ padrao.conjugada.χ (1 / ((3 : ℕ) : ℚ)) := by
  intro h
  have h3 : (3 : ℕ) ≠ 0 := by norm_num
  have hz := Complex.isPrimitiveRoot_exp 3 h3
  rw [padrao_nivel 3, conjugada_nivel h3] at h
  have h13 := hz.pow_inj (by norm_num : (1 : ℕ) < 3) (by norm_num : 3 - 1 < 3) h
  norm_num at h13

/-! ## 2. Os monômios e a representação na escala -/

/-- Um monômio `μ_m e(r) μ_n*`. -/
structure Monomio where
  m : ℕ
  r : ℚ
  n : ℕ

/-- O coeficiente de matriz `⟨ε_t, μ_m e(r) μ_n* ε_k⟩`: vale `χ(r·(k/n))` quando `n ∣ k` e
    `t = m·(k/n)`, e zero no resto. -/
def coef (c : Carater) (x : Monomio) (t k : ℕ) : ℂ :=
  if x.n ∣ k ∧ x.m * (k / x.n) = t then c.χ (x.r * ((k / x.n : ℕ) : ℚ)) else 0

/-- A isometria `μ_n`. -/
def μ (n : ℕ) : Monomio := ⟨n, 0, 1⟩

/-- O adjunto `μ_n*`. -/
def μstar (n : ℕ) : Monomio := ⟨1, 0, n⟩

/-- O caráter `e(r)`. -/
def car (r : ℚ) : Monomio := ⟨1, r, 1⟩

/-- O adjunto: `(μ_m e(r) μ_n*)* = μ_n e(−r) μ_m*`. -/
def adjunto (x : Monomio) : Monomio := ⟨x.n, -x.r, x.m⟩

/-- O produto: com `d = gcd(n, a)`, `(μ_m e(r) μ_n*)(μ_a e(s) μ_b*) = μ_{m·(a/d)} e((a/d)·r +
    (n/d)·s) μ_{b·(n/d)}*`. -/
def produto (x y : Monomio) : Monomio :=
  ⟨x.m * (y.m / Nat.gcd x.n y.m),
    ((y.m / Nat.gcd x.n y.m : ℕ) : ℚ) * x.r + ((x.n / Nat.gcd x.n y.m : ℕ) : ℚ) * y.r,
    y.n * (x.n / Nat.gcd x.n y.m)⟩

theorem coef_de (c : Carater) (x : Monomio) (t k j : ℕ) (hk : k = x.n * j) (hn : 0 < x.n) :
    coef c x t k = if x.m * j = t then c.χ (x.r * (j : ℚ)) else 0 := by
  subst hk
  have h1 : x.n ∣ x.n * j := ⟨j, rfl⟩
  have h2 : x.n * j / x.n = j := Nat.mul_div_cancel_left j hn
  simp only [coef, h1, h2, true_and]

theorem coef_fora (c : Carater) (x : Monomio) (t k : ℕ) (hk : ¬ x.n ∣ k) : coef c x t k = 0 := by
  simp only [coef, hk, false_and, if_false]

/-- O caráter é diagonal: `e(s) ε_k = χ(s k) ε_k`. -/
theorem coef_car (c : Carater) (s : ℚ) (t k : ℕ) :
    coef c ⟨1, s, 1⟩ t k = if k = t then c.χ (s * k) else 0 := by
  simp only [coef, Nat.div_one, one_mul, one_dvd, true_and]

/-! ## 3. O produto é a composição; o adjunto é o adjunto -/

/-- ★★★★ O PRODUTO É A COMPOSIÇÃO: o coeficiente do produto é o coeficiente de `x` depois de
    `y` — a coluna de `y` tem uma entrada só, em `y.m·(k/y.n)`, com peso `χ(y.r·(k/y.n))`. -/
theorem o_produto_e_a_composicao (c : Carater) {x y : Monomio} (hx : 0 < x.n) (hy : 0 < y.n)
    (t k : ℕ) :
    coef c (produto x y) t k
      = if y.n ∣ k then coef c x t (y.m * (k / y.n)) * c.χ (y.r * ((k / y.n : ℕ) : ℚ))
        else 0 := by
  set d := Nat.gcd x.n y.m
  have hdpos : 0 < d := Nat.gcd_pos_of_pos_left _ hx
  have hdn : d ∣ x.n := Nat.gcd_dvd_left x.n y.m
  have hda : d ∣ y.m := Nat.gcd_dvd_right x.n y.m
  have hcop : Nat.Coprime (x.n / d) (y.m / d) := Nat.coprime_div_gcd_div_gcd hdpos
  have hNpos : 0 < x.n / d := Nat.div_pos (Nat.le_of_dvd hx hdn) hdpos
  have hPn : (produto x y).n = y.n * (x.n / d) := rfl
  have hPm : (produto x y).m = x.m * (y.m / d) := rfl
  have hPr : (produto x y).r = ((y.m / d : ℕ) : ℚ) * x.r + ((x.n / d : ℕ) : ℚ) * y.r := rfl
  have hPpos : 0 < (produto x y).n := by rw [hPn]; exact Nat.mul_pos hy hNpos
  by_cases hdy : y.n ∣ k
  · obtain ⟨j, rfl⟩ := hdy
    have hdj : y.n ∣ y.n * j := ⟨j, rfl⟩
    rw [if_pos hdj, Nat.mul_div_cancel_left j hy]
    by_cases hN : (x.n / d) ∣ j
    · obtain ⟨i, rfl⟩ := hN
      have hval : y.m * (x.n / d * i) = x.n * (y.m / d * i) := by
        calc y.m * (x.n / d * i) = d * (y.m / d) * (x.n / d * i) := by
              rw [Nat.mul_div_cancel' hda]
          _ = d * (x.n / d) * (y.m / d * i) := by ring
          _ = x.n * (y.m / d * i) := by rw [Nat.mul_div_cancel' hdn]
      have hk : y.n * (x.n / d * i) = (produto x y).n * i := by rw [hPn]; ring
      rw [coef_de c (produto x y) t (y.n * (x.n / d * i)) i hk hPpos,
        coef_de c x t (y.m * (x.n / d * i)) (y.m / d * i) hval hx, hPm, hPr]
      by_cases ht : x.m * (y.m / d * i) = t
      · have ht' : x.m * (y.m / d) * i = t := by rw [← ht]; ring
        rw [if_pos ht', if_pos ht, ← c.mul]
        congr 1
        push_cast
        ring
      · have ht' : ¬ x.m * (y.m / d) * i = t := fun h => ht (by rw [← h]; ring)
        rw [if_neg ht', if_neg ht, zero_mul]
    · have h1 : ¬ (produto x y).n ∣ y.n * j := by
        intro h
        rw [hPn] at h
        exact hN ((Nat.mul_dvd_mul_iff_left hy).mp h)
      have h2 : ¬ x.n ∣ y.m * j := by
        intro h
        have h1' : d * (x.n / d) ∣ d * (y.m / d * j) := by
          rw [Nat.mul_div_cancel' hdn, ← mul_assoc, Nat.mul_div_cancel' hda]
          exact h
        exact hN (hcop.dvd_of_dvd_mul_left ((Nat.mul_dvd_mul_iff_left hdpos).mp h1'))
      rw [coef_fora c (produto x y) t _ h1, coef_fora c x t _ h2, zero_mul]
  · rw [if_neg hdy]
    have hdv : y.n ∣ (produto x y).n := ⟨x.n / d, hPn⟩
    exact coef_fora c _ t k (fun h => hdy (dvd_trans hdv h))

/-- ★★★ O ADJUNTO É O ADJUNTO: `⟨ε_k, x* ε_t⟩ = conj ⟨ε_t, x ε_k⟩`. -/
theorem o_adjunto (c : Carater) {x : Monomio} (hm : 0 < x.m) (hn : 0 < x.n) (t k : ℕ) :
    coef c (adjunto x) k t = star (coef c x t k) := by
  have hm' : 0 < (adjunto x).n := hm
  by_cases hk : x.n ∣ k
  · obtain ⟨j, rfl⟩ := hk
    rw [coef_de c x t (x.n * j) j rfl hn]
    by_cases ht : x.m * j = t
    · subst ht
      rw [if_pos rfl, coef_de c (adjunto x) (x.n * j) (x.m * j) j rfl hm']
      show (if x.n * j = x.n * j then c.χ (-x.r * (j : ℚ)) else 0) = star (c.χ (x.r * (j : ℚ)))
      rw [if_pos rfl, c.star_eq, neg_mul]
    · rw [if_neg ht, star_zero]
      by_cases ht' : x.m ∣ t
      · obtain ⟨i, rfl⟩ := ht'
        rw [coef_de c (adjunto x) (x.n * j) (x.m * i) i rfl hm']
        show (if x.n * i = x.n * j then c.χ (-x.r * (i : ℚ)) else 0) = 0
        rw [if_neg]
        intro h
        exact ht (by rw [Nat.eq_of_mul_eq_mul_left hn h])
      · exact coef_fora c (adjunto x) _ _ ht'
  · rw [coef_fora c x t k hk, star_zero]
    by_cases ht' : x.m ∣ t
    · obtain ⟨i, rfl⟩ := ht'
      rw [coef_de c (adjunto x) k (x.m * i) i rfl hm']
      show (if x.n * i = k then c.χ (-x.r * (i : ℚ)) else 0) = 0
      rw [if_neg]
      intro h
      exact hk ⟨i, h.symm⟩
    · exact coef_fora c (adjunto x) _ _ ht'

/-! ## 4. As relações de apresentação nos monômios -/

/-- `e(r) e(s) = e(r + s)`. -/
theorem os_caracteres_compoem (r s : ℚ) : produto (car r) (car s) = car (r + s) := by
  simp [produto, car]

/-- `e(r)* = e(−r)`. -/
theorem o_adjunto_do_carater (r : ℚ) : adjunto (car r) = car (-r) := rfl

/-- `μ_n* μ_n = 1`: a isometria da escala. -/
theorem a_isometria {n : ℕ} (hn : 0 < n) : produto (μstar n) (μ n) = car 0 := by
  simp [produto, μstar, μ, car, Nat.div_self hn]

/-- `μ_n* e(r) μ_n = e(n·r)`: a escala multiplica o caráter. -/
theorem a_escala_multiplica_o_carater {n : ℕ} (hn : 0 < n) (r : ℚ) :
    produto (μstar n) (produto (car r) (μ n)) = car (n * r) := by
  simp [produto, μstar, μ, car, Nat.div_self hn]

/-! ## 5. A relação de Bost–Connes -/

/-- A soma das raízes: `Σ_{j<n} ω^{j k} = n` se `n ∣ k` e `0` se não, para ω primitiva. -/
theorem a_soma_das_raizes {ω : ℂ} {n : ℕ} (hω : IsPrimitiveRoot ω n) (k : ℕ) :
    ∑ j ∈ Finset.range n, ω ^ (j * k) = if n ∣ k then (n : ℂ) else 0 := by
  have h1 : ∀ j : ℕ, ω ^ (j * k) = (ω ^ k) ^ j := fun j => by rw [← pow_mul, mul_comm]
  simp only [h1]
  by_cases hk : n ∣ k
  · rw [if_pos hk, (hω.pow_eq_one_iff_dvd k).mpr hk]
    simp
  · rw [if_neg hk]
    have hne : ω ^ k ≠ 1 := fun h => hk ((hω.pow_eq_one_iff_dvd k).mp h)
    have hpow : (ω ^ k) ^ n = 1 := by
      rw [← pow_mul, mul_comm, pow_mul, hω.pow_eq_one, one_pow]
    rw [geom_sum_eq hne n, hpow, sub_self, zero_div]

/-- ★★★★ A RELAÇÃO DE BOST–CONNES: `μ_n e(r) μ_n* = (1/n) Σ_{j<n} e((r + j)/n)`, coeficiente
    a coeficiente, para toda imersão. É a relação que amarra a escala aos caracteres. -/
theorem a_relacao_de_bost_connes (e : Imersao) {n : ℕ} (hn : 0 < n) (r : ℚ) (t k : ℕ) :
    coef e.toCarater ⟨n, r, n⟩ t k
      = ∑ j ∈ Finset.range n, (1 / (n : ℂ)) * coef e.toCarater ⟨1, (r + j) / n, 1⟩ t k := by
  have hnq : (n : ℚ) ≠ 0 := Nat.cast_ne_zero.mpr hn.ne'
  have hnc : (n : ℂ) ≠ 0 := Nat.cast_ne_zero.mpr hn.ne'
  simp only [coef_car]
  by_cases ht : k = t
  · subst t
    simp only [if_true]
    have hsplit : ∀ j : ℕ, e.χ ((r + j) / n * k)
        = e.χ (r * k / n) * (e.χ (1 / (n : ℚ))) ^ (j * k) := by
      intro j
      rw [← e.toCarater.nsmul, ← e.mul]
      congr 1
      push_cast
      ring
    simp only [hsplit]
    rw [← Finset.mul_sum, ← Finset.mul_sum, a_soma_das_raizes (e.primitiva hn.ne') k]
    by_cases hk : n ∣ k
    · obtain ⟨j, rfl⟩ := hk
      have hdj : n ∣ n * j := ⟨j, rfl⟩
      rw [if_pos hdj, coef_de e.toCarater ⟨n, r, n⟩ (n * j) (n * j) j rfl hn]
      show (if n * j = n * j then e.χ (r * (j : ℚ)) else 0) = _
      rw [if_pos rfl, show r * ((n * j : ℕ) : ℚ) / n = r * j by
        rw [Nat.cast_mul, mul_div_assoc, mul_div_cancel_left₀ _ hnq]]
      rw [mul_comm (e.χ (r * (j : ℚ))) (n : ℂ), ← mul_assoc, one_div_mul_cancel hnc, one_mul]
    · rw [if_neg hk, mul_zero, mul_zero]
      exact coef_fora _ _ _ _ hk
  · simp only [if_neg ht, mul_zero, Finset.sum_const_zero]
    simp only [coef]
    rw [if_neg]
    rintro ⟨hd, h2⟩
    exact ht (by rw [← h2]; exact (Nat.mul_div_cancel' hd).symm)

/-- ★★★★ A RELAÇÃO FORÇA A IMERSÃO: se um caráter qualquer de ℚ/ℤ cumpre a relação de
    Bost–Connes (basta no coeficiente `(1, 1)`, com `r = 0`), ele é fiel — é uma imersão de ℚ/ℤ
    nas raízes da unidade. A álgebra só se representa na escala por uma imersão, e as imersões
    são um torsor de `Ẑ* = Aut(ℚ/ℤ)`: a simetria de Galois entra por força. -/
theorem a_relacao_forca_a_fidelidade (c : Carater)
    (h : ∀ n : ℕ, 0 < n → coef c ⟨n, 0, n⟩ 1 1
      = ∑ j ∈ Finset.range n, (1 / (n : ℂ)) * coef c ⟨1, (0 + j) / n, 1⟩ 1 1) :
    ∀ r : ℚ, c.χ r = 1 → ∃ m : ℤ, r = m := by
  intro r hr
  have hden : (r.den : ℚ) ≠ 0 := Nat.cast_ne_zero.mpr r.den_ne_zero
  have hdenc : (r.den : ℂ) ≠ 0 := Nat.cast_ne_zero.mpr r.den_ne_zero
  have hpN : c.χ (1 / (r.den : ℚ)) ^ r.den = 1 := by
    rw [← c.nsmul, mul_one_div_cancel hden, c.um]
  have hpA : c.χ (1 / (r.den : ℚ)) ^ r.num.natAbs = 1 := by
    rw [← c.nsmul]
    rcases Int.natAbs_eq r.num with h | h
    · have e1 : r = ((r.num.natAbs : ℕ) : ℚ) * (1 / (r.den : ℚ)) := by
        conv_lhs => rw [← Rat.num_div_den r]
        rw [mul_one_div]
        congr 1
        exact (congrArg (Int.cast : ℤ → ℚ) h).trans (Int.cast_natCast _)
      rw [← e1, hr]
    · have e1 : -r = ((r.num.natAbs : ℕ) : ℚ) * (1 / (r.den : ℚ)) := by
        conv_lhs => rw [← Rat.num_div_den r]
        rw [mul_one_div, ← neg_div]
        congr 1
        have h' : (r.num : ℚ) = -((r.num.natAbs : ℕ) : ℚ) := by
          have h2 := congrArg (Int.cast : ℤ → ℚ) h
          rwa [Int.cast_neg, Int.cast_natCast] at h2
        linarith
      rw [← e1, c.neg, hr, inv_one]
  have hω : c.χ (1 / (r.den : ℚ)) = 1 := by
    have h2 := pow_gcd_eq_one.mpr ⟨hpA, hpN⟩
    rwa [Nat.Coprime.gcd_eq_one r.reduced, pow_one] at h2
  have h1 := h r.den r.den_pos
  have hj : ∀ j : ℕ, coef c ⟨1, (0 + j) / r.den, 1⟩ 1 1 = 1 := by
    intro j
    rw [coef_car, if_pos rfl, Nat.cast_one, mul_one, zero_add, ← mul_one_div, c.nsmul, hω,
      one_pow]
  simp only [hj, mul_one, Finset.sum_const, Finset.card_range, nsmul_eq_mul] at h1
  rw [mul_one_div_cancel hdenc] at h1
  have hd1 : r.den ∣ 1 := by
    by_contra hnd
    rw [coef_fora c ⟨r.den, 0, r.den⟩ 1 1 hnd] at h1
    exact zero_ne_one h1
  exact ⟨r.num, (Rat.coe_int_num_of_den_eq_one (Nat.dvd_one.mp hd1)).symm⟩

/-- A imersão cumpre a relação no coeficiente `(1, 1)`: a recíproca de
    `a_relacao_forca_a_fidelidade`. -/
theorem a_imersao_cumpre_a_relacao (e : Imersao) :
    ∀ n : ℕ, 0 < n → coef e.toCarater ⟨n, 0, n⟩ 1 1
      = ∑ j ∈ Finset.range n, (1 / (n : ℂ)) * coef e.toCarater ⟨1, (0 + j) / n, 1⟩ 1 1 :=
  fun _ hn => a_relacao_de_bost_connes e hn 0 1 1

/-! ## 6. O projetor da classe de resíduo -/

/-- O coeficiente do projetor da classe `b` no nível `N`: `(1/N)·ζ_N^{a·(N − b)}` (isto é,
    `ζ_N^{−ab}`, escrito com expoente natural). -/
def coefProjetor (N b a : ℕ) : ℂ := (1 / (N : ℂ)) * Complex.exp (2 * π * I / N) ^ (a * (N - b))

/-- ★★★ O PROJETOR DA CLASSE MORA NA ÁLGEBRA DOS CARACTERES: numa imersão de índice `u` no nível
    `N`, a combinação `Σ_a coefProjetor·e(a/N)` age em `ε_k` como o indicador de
    `N ∣ (N − b) + u k` — isto é, de `u k ≡ b (mod N)`. -/
theorem o_projetor_da_classe (e : Imersao) {N : ℕ} (hN : 0 < N) {u : ℕ}
    (hu : Complex.exp (2 * π * I / N) ^ u = e.χ (1 / (N : ℚ))) (b t k : ℕ) :
    ∑ a ∈ Finset.range N, coefProjetor N b a * coef e.toCarater ⟨1, (a : ℚ) / N, 1⟩ t k
      = if k = t ∧ N ∣ (N - b) + u * k then 1 else 0 := by
  have hNc : (N : ℂ) ≠ 0 := Nat.cast_ne_zero.mpr hN.ne'
  have hz := Complex.isPrimitiveRoot_exp N hN.ne'
  simp only [coef_car]
  by_cases ht : k = t
  · subst t
    simp only [if_true, true_and]
    set D := N - b with hD
    have hterm : ∀ a : ℕ, coefProjetor N b a * e.χ ((a : ℚ) / N * k)
        = (1 / (N : ℂ)) * Complex.exp (2 * π * I / N) ^ (a * (D + u * k)) := by
      intro a
      have h1 : e.χ ((a : ℚ) / N * k) = e.χ (((a * k : ℕ) : ℚ) * (1 / (N : ℚ))) := by
        congr 1
        push_cast
        ring
      rw [h1, e.toCarater.nsmul, ← hu, coefProjetor, ← hD]
      ring
    simp only [hterm]
    rw [← Finset.mul_sum, a_soma_das_raizes hz (D + u * k)]
    by_cases hk : N ∣ D + u * k
    · rw [if_pos hk, if_pos hk, one_div_mul_cancel hNc]
    · rw [if_neg hk, if_neg hk, mul_zero]
  · have hnt : ¬ (k = t ∧ N ∣ (N - b) + u * k) := fun h => ht h.1
    simp only [if_neg ht, mul_zero, Finset.sum_const_zero]
    rw [if_neg hnt]

end

end TGLExt.OsCaracteresDeBostConnes
