/-
# A QUEBRA DE SIMETRIA DE BOST–CONNES

Sobre `OsCaracteresDeBostConnes` (os caracteres `e(r)` e a representação na escala) e
`AClassificacaoKMSDeBostConnes` (a fase do fluxo; a positividade usa `forma_de_gram`). Para `β > 1`
cada imersão `χ` de ℚ/ℤ nas raízes da unidade dá um estado de Gibbs KMS_β, e imersões diferentes
dão estados diferentes: a simetria de Galois `Ẑ* = Aut(ℚ/ℤ)` se QUEBRA.

1. **O estado de Gibbs de uma imersão** (`gibbs β e x = Tr(e^{−βH} π_e(x))/ζ(β)`, com
   `H ε_k = log k · ε_k`):
   * ★★★ `gibbs_explicito`: `φ_{β,e}(μ_m e(r) μ_n*) = [m = n] · n^{−β} · F_e(r)`, com
     `F_e(r) = Σ_j j^{−β} χ(r j)/ζ(β)` (`valor`);
   * ★★★ é um ESTADO KMS_β no sentido de `EstadoKMS`, lido nos monômios (`o_estado_de_gibbs_e_kms`):
     normalizado, invariante pelo fluxo, KMS nos três geradores (`μ_n`, `μ_n*`, `e(s)`), POSITIVO em
     toda combinação de monômios de índices positivos
     (★★★★ `o_estado_de_gibbs_e_positivo`, pela forma de Gram de `OPositividadeDeBostConnes`) e
     respeita toda relação linear que vale nas representações (`gibbs_respeita` — em particular a
     relação de Bost–Connes).

2. **Os estados separam as imersões**:
   * ★★★ `o_estado_no_projetor`: no projetor da classe, o estado vale a MASSA da classe
     `Σ_{u k ≡ b} k^{−β}/ζ(β)` (para `b ≤ N`);
   * ★★★★ `a_classe_um_pesa_mais`: a classe de `1 (mod N)` pesa estritamente mais que qualquer
     outra (termo a termo: `1 + N i < c + N i`);
   * ★★★★ `os_estados_separam_os_indices`: imersões com índices diferentes no nível N têm estados
     diferentes já num caráter `e(a/N)`;
   * ★★★★ `os_estados_de_gibbs_determinam_a_imersao`: o estado determina a imersão — o mapa
     `χ ↦ φ_{β,χ}` é INJETIVO.

3. **A quebra** (★★★★ `a_quebra_de_simetria_acima_de_um`): para β > 1 a imersão padrão e a
   conjugada (o elemento `−1` de Ẑ*, a conjugação complexa) dão estados KMS_β DIFERENTES.

4. **Indexados por Galois**:
   * ★★★ `o_torsor_de_galois`: duas imersões diferem, no nível N, por uma ÚNICA unidade `v` de
     `(ℤ/N)ˣ`; ★★★ `os_niveis_sao_compativeis`: as unidades dos níveis são compatíveis (`M ∣ N` ⇒
     `v_N ≡ v_M (mod M)`) — um elemento do limite projetivo `Ẑ* = lim (ℤ/N)ˣ`;
   * ★★★ `a_galois_age_nos_estados`: a mesma unidade age nos estados: `φ_{β,e'}(e(a/N)) =
     φ_{β,e}(e(v a/N))`.

[OPEN]: que os estados `gibbs β e` sejam extremais e que sejam todos os estados KMS_β extremais
para `β > 1` [KNOWN: Bost e Connes, 1995].
-/
import TGLExt.OsCaracteresDeBostConnes
import TGLExt.AClassificacaoKMSDeBostConnes

namespace TGLExt.AQuebraDeSimetriaDeBostConnes

open TGLExt.OsCaracteresDeBostConnes
open TGLExt.OPositividadeDeBostConnes (peso particao peso_somavel particao_pos peso_zero peso_um
  peso_nonneg peso_mul peso_eq_inv forma_de_gram)
open Real Complex
open scoped ComplexOrder

noncomputable section

/-! ## 1. O estado de Gibbs de uma imersão -/

/-- O estado de Gibbs da imersão `e`: `Tr(e^{−βH} π_e(x))/ζ(β)` — a soma da diagonal da
    representação na escala, com peso `k^{−β}`. -/
def gibbs (β : ℝ) (e : Imersao) (x : Monomio) : ℂ :=
  (∑' k : ℕ, ((peso β k : ℝ) : ℂ) * coef e.toCarater x k k) / ((particao β : ℝ) : ℂ)

/-- O valor nos caracteres: `F_e(r) = Σ_j j^{−β} χ(r j)/ζ(β)`. -/
def valor (β : ℝ) (e : Imersao) (r : ℚ) : ℂ :=
  (∑' j : ℕ, ((peso β j : ℝ) : ℂ) * e.χ (r * j)) / ((particao β : ℝ) : ℂ)

theorem norm_coef_le (c : Carater) (x : Monomio) (t k : ℕ) : ‖coef c x t k‖ ≤ 1 := by
  unfold coef
  split_ifs
  · exact (c.norm_eq_one _).le
  · rw [norm_zero]
    exact zero_le_one

/-- Toda sequência limitada por 1, pesada por `k^{−β}`, é somável acima de 1. -/
theorem somavel_com_peso {β : ℝ} (hβ : 1 < β) {f : ℕ → ℂ} (hf : ∀ k, ‖f k‖ ≤ 1) :
    Summable (fun k : ℕ => ((peso β k : ℝ) : ℂ) * f k) := by
  refine Summable.of_norm_bounded (peso_somavel hβ) (fun k => ?_)
  rw [norm_mul, Complex.norm_real, Real.norm_of_nonneg (peso_nonneg β k)]
  exact mul_le_of_le_one_right (peso_nonneg β k) (hf k)

/-- ★★★ O ESTADO DE GIBBS, EXPLÍCITO: `φ(μ_m e(r) μ_n*) = [m = n] · n^{−β} · F_e(r)`. -/
theorem gibbs_explicito {β : ℝ} (hβ : 0 < β) (e : Imersao) (x : Monomio) (hn : 0 < x.n) :
    gibbs β e x = if x.m = x.n then ((peso β x.n : ℝ) : ℂ) * valor β e x.r else 0 := by
  have hinj : Function.Injective (fun j : ℕ => x.n * j) :=
    fun a b h => Nat.eq_of_mul_eq_mul_left hn h
  have hsup : Function.support (fun k : ℕ => ((peso β k : ℝ) : ℂ) * coef e.toCarater x k k)
      ⊆ Set.range (fun j : ℕ => x.n * j) := by
    intro k hk
    rw [Function.mem_support] at hk
    by_cases hd : x.n ∣ k
    · obtain ⟨j, hj⟩ := hd
      exact Set.mem_range.mpr ⟨j, hj.symm⟩
    · exfalso
      apply hk
      rw [coef_fora _ x k k hd, mul_zero]
  have key : (∑' k : ℕ, ((peso β k : ℝ) : ℂ) * coef e.toCarater x k k)
      = ∑' j : ℕ, ((peso β (x.n * j) : ℝ) : ℂ) * coef e.toCarater x (x.n * j) (x.n * j) :=
    (hinj.tsum_eq hsup).symm
  unfold gibbs
  rw [key]
  by_cases hmn : x.m = x.n
  · rw [if_pos hmn]
    have hterm : ∀ j : ℕ,
        ((peso β (x.n * j) : ℝ) : ℂ) * coef e.toCarater x (x.n * j) (x.n * j)
          = ((peso β x.n : ℝ) : ℂ) * (((peso β j : ℝ) : ℂ) * e.χ (x.r * j)) := by
      intro j
      rw [coef_de _ x _ _ j rfl hn, if_pos (show x.m * j = x.n * j by rw [hmn]), peso_mul,
        Complex.ofReal_mul, mul_assoc]
    rw [tsum_congr hterm, tsum_mul_left, valor, mul_div_assoc]
  · rw [if_neg hmn]
    have hterm : ∀ j : ℕ,
        ((peso β (x.n * j) : ℝ) : ℂ) * coef e.toCarater x (x.n * j) (x.n * j) = 0 := by
      intro j
      rw [coef_de _ x _ _ j rfl hn]
      rcases Nat.eq_zero_or_pos j with hj | hj
      · subst hj
        rw [Nat.mul_zero, peso_zero hβ, Complex.ofReal_zero, zero_mul]
      · have hne : x.m * j ≠ x.n * j := fun h => hmn (Nat.eq_of_mul_eq_mul_right hj h)
        rw [if_neg hne, mul_zero]
    rw [tsum_congr hterm, tsum_zero, zero_div]

/-- A mesma fórmula, nos campos. -/
theorem gibbs_mk {β : ℝ} (hβ : 0 < β) (e : Imersao) {m : ℕ} {r : ℚ} {n : ℕ} (hn : 0 < n) :
    gibbs β e ⟨m, r, n⟩ = if m = n then ((peso β n : ℝ) : ℂ) * valor β e r else 0 :=
  gibbs_explicito hβ e ⟨m, r, n⟩ hn

/-- Fora da diagonal o estado é zero. -/
theorem gibbs_fora {β : ℝ} (hβ : 0 < β) (e : Imersao) {x : Monomio} (hn : 0 < x.n)
    (h : x.m ≠ x.n) : gibbs β e x = 0 := by
  rw [gibbs_explicito hβ e x hn, if_neg h]

/-- Nos caracteres o estado é `F_e`. -/
theorem gibbs_no_carater {β : ℝ} (hβ : 0 < β) (e : Imersao) (r : ℚ) :
    gibbs β e (car r) = valor β e r := by
  rw [show car r = ⟨1, r, 1⟩ from rfl, gibbs_mk hβ e Nat.one_pos, if_pos rfl, peso_um,
    Complex.ofReal_one, one_mul]

/-- O estado é normalizado: `φ(1) = 1` (o denominador é a partição `Σ_k k^{−β}`). -/
theorem gibbs_normalizado {β : ℝ} (hβ : 1 < β) (e : Imersao) : gibbs β e (car 0) = 1 := by
  have hβ0 : 0 < β := by linarith
  rw [gibbs_no_carater hβ0 e 0, valor]
  have h : ∀ j : ℕ, ((peso β j : ℝ) : ℂ) * e.χ (0 * j) = ((peso β j : ℝ) : ℂ) := fun j => by
    rw [zero_mul, e.toCarater.zero, mul_one]
  rw [tsum_congr h, ← Complex.ofReal_tsum]
  exact div_self (Complex.ofReal_ne_zero.mpr (particao_pos hβ).ne')

/-! ## 2. Os produtos com os geradores -/

theorem produto_mu_esq (a : ℕ) (x : Monomio) : produto (μ a) x = ⟨a * x.m, x.r, x.n⟩ := by
  simp [produto, μ]

theorem produto_mu_dir (a : ℕ) (x : Monomio) :
    produto x (μ a) = ⟨x.m * (a / Nat.gcd x.n a), ((a / Nat.gcd x.n a : ℕ) : ℚ) * x.r,
      x.n / Nat.gcd x.n a⟩ := by
  simp [produto, μ]

theorem produto_mustar_esq (a : ℕ) (x : Monomio) :
    produto (μstar a) x = ⟨x.m / Nat.gcd a x.m, ((a / Nat.gcd a x.m : ℕ) : ℚ) * x.r,
      x.n * (a / Nat.gcd a x.m)⟩ := by
  simp [produto, μstar]

theorem produto_mustar_dir (a : ℕ) (x : Monomio) : produto x (μstar a) = ⟨x.m, x.r, a * x.n⟩ := by
  simp [produto, μstar]

theorem produto_car_esq (s : ℚ) (x : Monomio) :
    produto (car s) x = ⟨x.m, (x.m : ℚ) * s + x.r, x.n⟩ := by
  simp [produto, car]

theorem produto_car_dir (s : ℚ) (x : Monomio) :
    produto x (car s) = ⟨x.m, x.r + (x.n : ℚ) * s, x.n⟩ := by
  simp [produto, car]

/-! ## 3. A condição KMS nos geradores -/

/-- ★★★ KMS em `μ_a`: `φ(μ_a x) = a^{−β} φ(x μ_a)`. -/
theorem gibbs_kms_mu {β : ℝ} (hβ : 0 < β) (e : Imersao) {a : ℕ} (ha : 0 < a) (x : Monomio)
    (hn : 0 < x.n) :
    gibbs β e (produto (μ a) x) = ((peso β a : ℝ) : ℂ) * gibbs β e (produto x (μ a)) := by
  by_cases h : a * x.m = x.n
  · have hd' : Nat.gcd x.n a = a := by
      rw [← h]
      exact Nat.gcd_mul_right_left x.m a
    have hm : 0 < x.m := by
      rcases Nat.eq_zero_or_pos x.m with h0 | h0
      · rw [h0, Nat.mul_zero] at h
        omega
      · exact h0
    have hP : produto x (μ a) = ⟨x.m, x.r, x.m⟩ := by
      rw [produto_mu_dir, hd', Nat.div_self ha, ← h, Nat.mul_div_cancel_left x.m ha]
      simp
    rw [produto_mu_esq, hP, gibbs_mk hβ e hn, gibbs_mk hβ e hm, if_pos h, if_pos rfl, ← h,
      peso_mul, Complex.ofReal_mul, mul_assoc]
  · have hdpos : 0 < Nat.gcd x.n a := Nat.gcd_pos_of_pos_left a hn
    have hdn : Nat.gcd x.n a ∣ x.n := Nat.gcd_dvd_left x.n a
    have hda : Nat.gcd x.n a ∣ a := Nat.gcd_dvd_right x.n a
    have hnd : 0 < x.n / Nat.gcd x.n a := Nat.div_pos_iff.mpr ⟨hdpos, Nat.le_of_dvd hn hdn⟩
    have h' : ¬ x.m * (a / Nat.gcd x.n a) = x.n / Nat.gcd x.n a := by
      intro h'
      apply h
      have h3 : x.m * (a / Nat.gcd x.n a) * Nat.gcd x.n a
          = x.n / Nat.gcd x.n a * Nat.gcd x.n a := by
        rw [h']
      rw [Nat.mul_assoc, Nat.div_mul_cancel hda, Nat.div_mul_cancel hdn] at h3
      rw [Nat.mul_comm, h3]
    rw [produto_mu_esq, produto_mu_dir, gibbs_mk hβ e hn, gibbs_mk hβ e hnd, if_neg h, if_neg h',
      mul_zero]

/-- ★★★ KMS em `μ_a*`: `φ(x μ_a*) = a^{−β} φ(μ_a* x)`. -/
theorem gibbs_kms_mustar {β : ℝ} (hβ : 0 < β) (e : Imersao) {a : ℕ} (ha : 0 < a) (x : Monomio)
    (hn : 0 < x.n) :
    gibbs β e (produto x (μstar a)) = ((peso β a : ℝ) : ℂ) * gibbs β e (produto (μstar a) x) := by
  have han : 0 < a * x.n := Nat.mul_pos ha hn
  by_cases h : x.m = a * x.n
  · have hd' : Nat.gcd a x.m = a := by
      rw [h]
      exact Nat.gcd_mul_right_right x.n a
    have hP : produto (μstar a) x = ⟨x.n, x.r, x.n⟩ := by
      rw [produto_mustar_esq, hd', Nat.div_self ha, h, Nat.mul_div_cancel_left x.n ha]
      simp
    rw [produto_mustar_dir, hP, gibbs_mk hβ e han, gibbs_mk hβ e hn, if_pos h, if_pos rfl,
      peso_mul, Complex.ofReal_mul, mul_assoc]
  · have hdpos : 0 < Nat.gcd a x.m := Nat.gcd_pos_of_pos_left x.m ha
    have hda : Nat.gcd a x.m ∣ a := Nat.gcd_dvd_left a x.m
    have hdm : Nat.gcd a x.m ∣ x.m := Nat.gcd_dvd_right a x.m
    have had : 0 < a / Nat.gcd a x.m := Nat.div_pos_iff.mpr ⟨hdpos, Nat.le_of_dvd ha hda⟩
    have h' : ¬ x.m / Nat.gcd a x.m = x.n * (a / Nat.gcd a x.m) := by
      intro h'
      apply h
      have h3 : x.m / Nat.gcd a x.m * Nat.gcd a x.m
          = x.n * (a / Nat.gcd a x.m) * Nat.gcd a x.m := by
        rw [h']
      rw [Nat.div_mul_cancel hdm, Nat.mul_assoc, Nat.div_mul_cancel hda] at h3
      rw [h3, Nat.mul_comm]
    rw [produto_mustar_esq, produto_mustar_dir, gibbs_mk hβ e han,
      gibbs_mk hβ e (Nat.mul_pos hn had), if_neg h, if_neg h', mul_zero]

/-- ★★★ KMS nos caracteres: `φ(e(s) x) = φ(x e(s))` — os caracteres são fixos pelo fluxo. -/
theorem gibbs_kms_car {β : ℝ} (hβ : 0 < β) (e : Imersao) (s : ℚ) (x : Monomio) (hn : 0 < x.n) :
    gibbs β e (produto (car s) x) = gibbs β e (produto x (car s)) := by
  rw [produto_car_esq, produto_car_dir, gibbs_mk hβ e hn, gibbs_mk hβ e hn]
  by_cases h : x.m = x.n
  · rw [if_pos h, if_pos h, h, add_comm]
  · rw [if_neg h, if_neg h]

/-- O estado é invariante pelo fluxo `σ_t(μ_m e(r) μ_n*) = (m/n)^{it} μ_m e(r) μ_n*`. -/
theorem gibbs_invariante {β : ℝ} (hβ : 0 < β) (e : Imersao) (x : Monomio) (hn : 0 < x.n)
    (t : ℝ) :
    TGLExt.AClassificacaoKMSDeBostConnes.fase (x.m, x.n) t * gibbs β e x = gibbs β e x := by
  by_cases hmn : x.m = x.n
  · have h1 : TGLExt.AClassificacaoKMSDeBostConnes.fase (x.m, x.n) t = 1 := by
      simp only [TGLExt.AClassificacaoKMSDeBostConnes.fase]
      rw [hmn, div_self (Nat.cast_ne_zero.mpr hn.ne' : (x.n : ℝ) ≠ 0), Real.log_one, mul_zero,
        Complex.ofReal_zero, mul_zero, Complex.exp_zero]
    rw [h1, one_mul]
  · rw [gibbs_fora hβ e hn hmn, mul_zero]

/-! ## 4. A positividade -/

/-- Onde o monômio leva `ε_k` (ou `none`, se o mata). -/
def alvo (x : Monomio) (k : ℕ) : Option ℕ := if x.n ∣ k then some (x.m * (k / x.n)) else none

/-- Com que amplitude o monômio leva `ε_k` ao seu alvo. -/
def amplitude (c : Carater) (x : Monomio) (k : ℕ) : ℂ :=
  if x.n ∣ k then c.χ (x.r * ((k / x.n : ℕ) : ℚ)) else 0

/-- O núcleo de Gram: 1 quando os dois monômios levam `ε_k` ao mesmo vetor. -/
def nucleoG (x y : Monomio) (k : ℕ) : ℝ :=
  if alvo x k = alvo y k ∧ alvo x k ≠ none then 1 else 0

/-- A diagonal do produto `x* y` é o produto interno `⟨x ε_k, y ε_k⟩`. -/
theorem a_diagonal_do_produto (c : Carater) {x y : Monomio} (hm : 0 < x.m) (hn : 0 < x.n)
    (hy : 0 < y.n) (k : ℕ) :
    coef c (produto (adjunto x) y) k k
      = star (amplitude c x k) * amplitude c y k * ((nucleoG x y k : ℝ) : ℂ) := by
  rw [o_produto_e_a_composicao c (show 0 < (adjunto x).n from hm) hy]
  by_cases hyk : y.n ∣ k
  · have hay : amplitude c y k = c.χ (y.r * ((k / y.n : ℕ) : ℚ)) := if_pos hyk
    have hty : alvo y k = some (y.m * (k / y.n)) := if_pos hyk
    rw [if_pos hyk, o_adjunto c hm hn, hay]
    by_cases hxk : x.n ∣ k
    · have hax : amplitude c x k = c.χ (x.r * ((k / x.n : ℕ) : ℚ)) := if_pos hxk
      have htx : alvo x k = some (x.m * (k / x.n)) := if_pos hxk
      by_cases hts : x.m * (k / x.n) = y.m * (k / y.n)
      · have hc : coef c x (y.m * (k / y.n)) k = c.χ (x.r * ((k / x.n : ℕ) : ℚ)) :=
          if_pos (show x.n ∣ k ∧ x.m * (k / x.n) = y.m * (k / y.n) from ⟨hxk, hts⟩)
        have hK : nucleoG x y k = 1 := by
          simp [nucleoG, htx, hty, hts]
        rw [hc, hax, hK, Complex.ofReal_one, mul_one]
      · have hc : coef c x (y.m * (k / y.n)) k = 0 :=
          if_neg (show ¬ (x.n ∣ k ∧ x.m * (k / x.n) = y.m * (k / y.n)) from fun h => hts h.2)
        have hK : nucleoG x y k = 0 := by
          simp [nucleoG, htx, hty, hts]
        rw [hc, hK, star_zero, zero_mul, Complex.ofReal_zero, mul_zero]
    · have hc : coef c x (y.m * (k / y.n)) k = 0 := coef_fora c x _ k hxk
      have htx : alvo x k = none := if_neg hxk
      have hK : nucleoG x y k = 0 := by
        simp [nucleoG, htx]
      rw [hc, hK, star_zero, zero_mul, Complex.ofReal_zero, mul_zero]
  · have hay : amplitude c y k = 0 := if_neg hyk
    rw [if_neg hyk, hay, mul_zero, zero_mul]

theorem norm_amplitude_le (c : Carater) (x : Monomio) (k : ℕ) : ‖amplitude c x k‖ ≤ 1 := by
  unfold amplitude
  split_ifs
  · exact (c.norm_eq_one _).le
  · rw [norm_zero]
    exact zero_le_one

theorem norm_star_amplitude_le (c : Carater) (x : Monomio) (k : ℕ) :
    ‖star (amplitude c x k)‖ ≤ 1 := by
  unfold amplitude
  split_ifs
  · rw [c.star_eq]
    exact (c.norm_eq_one _).le
  · rw [star_zero, norm_zero]
    exact zero_le_one

theorem norm_nucleoG_le (x y : Monomio) (k : ℕ) : ‖((nucleoG x y k : ℝ) : ℂ)‖ ≤ 1 := by
  unfold nucleoG
  split_ifs <;> simp

/-- O termo da soma de Gibbs de `x* y`. -/
def termo (β : ℝ) (c : Carater) (x y : Monomio) (k : ℕ) : ℂ :=
  ((peso β k : ℝ) : ℂ) * (star (amplitude c x k) * amplitude c y k * ((nucleoG x y k : ℝ) : ℂ))

theorem termo_somavel {β : ℝ} (hβ : 1 < β) (c : Carater) (x y : Monomio) :
    Summable (termo β c x y) := by
  show Summable (fun k : ℕ => ((peso β k : ℝ) : ℂ)
    * (star (amplitude c x k) * amplitude c y k * ((nucleoG x y k : ℝ) : ℂ)))
  refine somavel_com_peso hβ (fun k => ?_)
  rw [norm_mul, norm_mul]
  exact mul_le_one₀ (mul_le_one₀ (norm_star_amplitude_le c x k) (norm_nonneg _)
    (norm_amplitude_le c y k)) (norm_nonneg _) (norm_nucleoG_le x y k)

/-- ★★★★ O ESTADO DE GIBBS É POSITIVO: para toda combinação `Σ c_i x_i` de monômios de índices positivos,
    `φ((Σ c_i x_i)* (Σ c_j x_j)) ≥ 0`. Em cada `ε_k` a soma é um quadrado de Gram
    (`forma_de_gram`), e o peso `k^{−β}` é positivo. -/
theorem o_estado_de_gibbs_e_positivo {β : ℝ} (hβ : 1 < β) (e : Imersao) {N : ℕ}
    (x : Fin N → Monomio) (hm : ∀ i, 0 < (x i).m) (hn : ∀ i, 0 < (x i).n) (c : Fin N → ℂ) :
    0 ≤ ∑ i, ∑ j, star (c i) * c j * gibbs β e (produto (adjunto (x i)) (x j)) := by
  have hZ0 : (0 : ℂ) ≤ (((particao β)⁻¹ : ℝ) : ℂ) :=
    Complex.zero_le_real.mpr (inv_nonneg.mpr (particao_pos hβ).le)
  have hT : ∀ i j, Summable (termo β e.toCarater (x i) (x j)) :=
    fun i j => termo_somavel hβ e.toCarater (x i) (x j)
  have hval : ∀ i j, star (c i) * c j * gibbs β e (produto (adjunto (x i)) (x j))
      = (∑' k, star (c i) * c j * termo β e.toCarater (x i) (x j) k)
        * (((particao β)⁻¹ : ℝ) : ℂ) := by
    intro i j
    have hS : (∑' k : ℕ, ((peso β k : ℝ) : ℂ)
        * coef e.toCarater (produto (adjunto (x i)) (x j)) k k)
        = ∑' k, termo β e.toCarater (x i) (x j) k :=
      tsum_congr (fun k => by
        rw [termo, a_diagonal_do_produto e.toCarater (hm i) (hn i) (hn j)])
    rw [gibbs, hS, div_eq_mul_inv, ← Complex.ofReal_inv, tsum_mul_left, ← mul_assoc]
  have hswap : ∑ i, ∑ j, ∑' k, star (c i) * c j * termo β e.toCarater (x i) (x j) k
      = ∑' k, ∑ i, ∑ j, star (c i) * c j * termo β e.toCarater (x i) (x j) k := by
    rw [Summable.tsum_finsetSum (fun i _ =>
      summable_sum (fun j _ => (hT i j).mul_left (star (c i) * c j)))]
    refine Finset.sum_congr rfl (fun i _ => ?_)
    rw [Summable.tsum_finsetSum (fun j _ => (hT i j).mul_left (star (c i) * c j))]
  simp only [hval, ← Finset.sum_mul]
  rw [hswap]
  refine mul_nonneg (tsum_nonneg (fun k => ?_)) hZ0
  have hk : ∑ i, ∑ j, star (c i) * c j * termo β e.toCarater (x i) (x j) k
      = ((peso β k : ℝ) : ℂ) * ∑ i, ∑ j, star (c i * amplitude e.toCarater (x i) k)
          * (c j * amplitude e.toCarater (x j) k) * ((nucleoG (x i) (x j) k : ℝ) : ℂ) := by
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl (fun i _ => ?_)
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl (fun j _ => ?_)
    rw [termo, star_mul']
    ring
  rw [hk]
  exact mul_nonneg (Complex.zero_le_real.mpr (peso_nonneg β k))
    (forma_de_gram (fun i => alvo (x i) k) (fun i => c i * amplitude e.toCarater (x i) k)
      (fun i j => nucleoG (x i) (x j) k) (fun i j => rfl))

/-! ## 5. As relações lineares -/

/-- O funcional respeita toda relação linear entre monômios que vale em TODAS as representações
    das imersões (em particular a relação de Bost–Connes, `a_relacao_de_bost_connes`). -/
def Respeita (φ : Monomio → ℂ) : Prop :=
  ∀ (N : ℕ) (a : Fin N → ℂ) (x : Fin N → Monomio),
    (∀ (e : Imersao) (t k : ℕ), ∑ i, a i * coef e.toCarater (x i) t k = 0) →
      ∑ i, a i * φ (x i) = 0

/-- O estado de Gibbs respeita as relações: é a soma de uma diagonal. -/
theorem gibbs_respeita {β : ℝ} (hβ : 1 < β) (e : Imersao) : Respeita (gibbs β e) := by
  intro N a x h
  have hs : ∀ i, Summable (fun k : ℕ => a i * (((peso β k : ℝ) : ℂ) * coef e.toCarater (x i) k k)) :=
    fun i => (somavel_com_peso hβ (fun k => norm_coef_le _ _ _ _)).mul_left (a i)
  have h0 : ∀ k : ℕ, ∑ i, a i * (((peso β k : ℝ) : ℂ) * coef e.toCarater (x i) k k) = 0 := by
    intro k
    have h1 : ∑ i, a i * (((peso β k : ℝ) : ℂ) * coef e.toCarater (x i) k k)
        = ((peso β k : ℝ) : ℂ) * ∑ i, a i * coef e.toCarater (x i) k k := by
      rw [Finset.mul_sum]
      exact Finset.sum_congr rfl (fun i _ => by ring)
    rw [h1, h e k k, mul_zero]
  simp only [gibbs, mul_div_assoc', ← tsum_mul_left]
  rw [← Finset.sum_div, ← Summable.tsum_finsetSum (fun i _ => hs i), tsum_congr h0, tsum_zero,
    zero_div]

/-! ## 6. O estado KMS -/

/-- Um ESTADO KMS_β da álgebra de Bost–Connes, lido nos monômios: normalizado, invariante pelo
    fluxo, KMS nos três geradores, positivo e respeitando as relações das representações. -/
structure EstadoKMS (β : ℝ) (φ : Monomio → ℂ) : Prop where
  normalizado : φ (car 0) = 1
  invariante : ∀ x : Monomio, 0 < x.n → ∀ t : ℝ,
    TGLExt.AClassificacaoKMSDeBostConnes.fase (x.m, x.n) t * φ x = φ x
  kms_mu : ∀ a : ℕ, 0 < a → ∀ x : Monomio, 0 < x.n →
    φ (produto (μ a) x) = ((peso β a : ℝ) : ℂ) * φ (produto x (μ a))
  kms_mustar : ∀ a : ℕ, 0 < a → ∀ x : Monomio, 0 < x.n →
    φ (produto x (μstar a)) = ((peso β a : ℝ) : ℂ) * φ (produto (μstar a) x)
  kms_car : ∀ (s : ℚ) (x : Monomio), 0 < x.n → φ (produto (car s) x) = φ (produto x (car s))
  positivo : ∀ (N : ℕ) (x : Fin N → Monomio), (∀ i, 0 < (x i).m) → (∀ i, 0 < (x i).n) →
    ∀ c : Fin N → ℂ, 0 ≤ ∑ i, ∑ j, star (c i) * c j * φ (produto (adjunto (x i)) (x j))
  respeita : Respeita φ

/-- ★★★ O ESTADO DE GIBBS DE TODA IMERSÃO É UM ESTADO KMS_β, para β > 1. -/
theorem o_estado_de_gibbs_e_kms {β : ℝ} (hβ : 1 < β) (e : Imersao) :
    EstadoKMS β (gibbs β e) :=
  have hβ0 : 0 < β := by linarith
  { normalizado := gibbs_normalizado hβ e
    invariante := fun x hn t => gibbs_invariante hβ0 e x hn t
    kms_mu := fun _ ha x hn => gibbs_kms_mu hβ0 e ha x hn
    kms_mustar := fun _ ha x hn => gibbs_kms_mustar hβ0 e ha x hn
    kms_car := fun s x hn => gibbs_kms_car hβ0 e s x hn
    positivo := fun _ x hm hn c => o_estado_de_gibbs_e_positivo hβ e x hm hn c
    respeita := gibbs_respeita hβ e }

/-! ## 7. O estado no projetor da classe -/

/-- A massa da classe `{k : N ∣ (N − b) + u k}`; para `b ≤ N`, é a classe `u k ≡ b (mod N)`. -/
def massa (β : ℝ) (N b u : ℕ) : ℝ := ∑' k : ℕ, if N ∣ (N - b) + u * k then peso β k else 0

/-- ★★★ O ESTADO NO PROJETOR DA CLASSE vale a massa da classe sobre a zeta. -/
theorem o_estado_no_projetor {β : ℝ} (hβ : 1 < β) (e : Imersao) {N : ℕ} (hN : 0 < N) {u : ℕ}
    (hu : Complex.exp (2 * π * I / N) ^ u = e.χ (1 / (N : ℚ))) (b : ℕ) :
    ∑ a ∈ Finset.range N, coefProjetor N b a * gibbs β e (car ((a : ℚ) / N))
      = ((massa β N b u : ℝ) : ℂ) / ((particao β : ℝ) : ℂ) := by
  have hC : ∀ a : ℕ, Summable
      (fun k : ℕ => coefProjetor N b a
        * (((peso β k : ℝ) : ℂ) * coef e.toCarater (car ((a : ℚ) / N)) k k)) :=
    fun a => (somavel_com_peso hβ (fun k => norm_coef_le _ _ _ _)).mul_left _
  simp only [gibbs, mul_div_assoc', ← tsum_mul_left]
  rw [← Finset.sum_div, ← Summable.tsum_finsetSum (fun a _ => hC a), massa, Complex.ofReal_tsum]
  congr 1
  refine tsum_congr (fun k => ?_)
  have h := o_projetor_da_classe e hN hu b k k
  have h2 : ∀ a ∈ Finset.range N, coefProjetor N b a
        * (((peso β k : ℝ) : ℂ) * coef e.toCarater (car ((a : ℚ) / N)) k k)
      = ((peso β k : ℝ) : ℂ) * (coefProjetor N b a
        * coef e.toCarater ⟨1, (a : ℚ) / N, 1⟩ k k) := fun a _ => by
    rw [show car ((a : ℚ) / N) = ⟨1, (a : ℚ) / N, 1⟩ from rfl]
    ring
  rw [Finset.sum_congr rfl h2, ← Finset.mul_sum, h]
  by_cases hd : N ∣ (N - b) + u * k
  · rw [if_pos (show k = k ∧ N ∣ (N - b) + u * k from ⟨rfl, hd⟩), if_pos hd, mul_one]
  · rw [if_neg (show ¬ (k = k ∧ N ∣ (N - b) + u * k) from fun h' => hd h'.2), if_neg hd,
      mul_zero, Complex.ofReal_zero]

/-! ## 8. As classes de resíduo -/

/-- A massa da classe de resíduo `c ∈ ℤ/N`: `Σ_{k ≡ c} k^{−β}`. -/
def classe (β : ℝ) (N : ℕ) (c : ZMod N) : ℝ := ∑' k : ℕ, if (k : ZMod N) = c then peso β k else 0

/-- A condição do projetor é a congruência `u k ≡ b (mod N)`. -/
theorem a_condicao_e_congruencia {N b u k : ℕ} (hb : b ≤ N) :
    N ∣ (N - b) + u * k ↔ ((u * k : ℕ) : ZMod N) = (b : ZMod N) := by
  rw [← ZMod.natCast_eq_zero_iff, Nat.cast_add, Nat.cast_sub hb, ZMod.natCast_self, zero_sub,
    neg_add_eq_zero, eq_comm]

/-- Numa unidade `u`, a classe `u k ≡ u` é a classe `k ≡ 1`. -/
theorem a_classe_da_unidade {N u : ℕ} (hc : u.Coprime N) (k : ℕ) :
    ((u * k : ℕ) : ZMod N) = (u : ZMod N) ↔ (k : ZMod N) = 1 := by
  have hU := ZMod.coe_unitOfCoprime u hc
  rw [Nat.cast_mul, ← hU, ← Units.eq_inv_mul_iff_mul_eq, Units.inv_mul]

/-- Numa unidade `u₂`, a classe `u₂ k ≡ u₁` é a classe `k ≡ u₂⁻¹ u₁`. -/
theorem a_classe_relativa {N u₁ u₂ : ℕ} (hc₂ : u₂.Coprime N) (k : ℕ) :
    ((u₂ * k : ℕ) : ZMod N) = (u₁ : ZMod N)
      ↔ (k : ZMod N) = ((ZMod.unitOfCoprime u₂ hc₂)⁻¹ : (ZMod N)ˣ) * (u₁ : ZMod N) := by
  rw [Units.eq_inv_mul_iff_mul_eq, ZMod.coe_unitOfCoprime, Nat.cast_mul]

theorem massa_eq_classe {β : ℝ} {N b u : ℕ} {c : ZMod N}
    (h : ∀ k : ℕ, N ∣ (N - b) + u * k ↔ (k : ZMod N) = c) : massa β N b u = classe β N c := by
  unfold massa classe
  exact tsum_congr (fun k => if_congr (h k) rfl rfl)

/-- Toda solução não nula de `k ≡ c (mod N)`, com `c ≤ N`, está na progressão `c + N i`. -/
theorem a_progressao_cobre {N c k : ℕ} (h2 : c ≤ N) (hk : k ≠ 0)
    (hmod : k % N = c % N) : ∃ i : ℕ, c + N * i = k := by
  rcases Nat.lt_or_ge c N with hlt | hge
  · rw [Nat.mod_eq_of_lt hlt] at hmod
    exact ⟨k / N, by rw [← hmod]; exact Nat.mod_add_div k N⟩
  · have hcN : c = N := le_antisymm h2 hge
    rw [hcN, Nat.mod_self] at hmod
    have hdiv : N * (k / N) = k := Nat.mul_div_cancel' (Nat.dvd_of_mod_eq_zero hmod)
    have hq : k / N ≠ 0 := by
      intro h0
      rw [h0, Nat.mul_zero] at hdiv
      exact hk hdiv.symm
    obtain ⟨q, hq'⟩ := Nat.exists_eq_add_one_of_ne_zero hq
    refine ⟨q, ?_⟩
    rw [hcN, ← hdiv, hq', Nat.mul_add, Nat.mul_one, Nat.add_comm]

/-- A massa da classe de `c` (com `1 ≤ c ≤ N`) é a soma sobre a progressão `c + N i`. -/
theorem a_classe_e_a_progressao {β : ℝ} (hβ : 0 < β) {N : ℕ} (hN : 0 < N) {c : ℕ}
    (h2 : c ≤ N) : classe β N (c : ZMod N) = ∑' i : ℕ, peso β (c + N * i) := by
  have hinj : Function.Injective (fun i : ℕ => c + N * i) :=
    fun a b h => Nat.eq_of_mul_eq_mul_left hN (Nat.add_left_cancel h)
  have hsup : Function.support (fun k : ℕ => if (k : ZMod N) = (c : ZMod N) then peso β k else 0)
      ⊆ Set.range (fun i : ℕ => c + N * i) := by
    intro k hk
    rw [Function.mem_support] at hk
    have hkc : (k : ZMod N) = (c : ZMod N) := by
      by_contra h
      exact hk (if_neg h)
    have hk0 : k ≠ 0 := by
      intro h0
      apply hk
      rw [if_pos hkc, h0, peso_zero hβ]
    exact Set.mem_range.mpr
      (a_progressao_cobre h2 hk0 ((ZMod.natCast_eq_natCast_iff' k c N).mp hkc))
  rw [classe, ← hinj.tsum_eq hsup]
  refine tsum_congr (fun i => ?_)
  have h : ((c + N * i : ℕ) : ZMod N) = (c : ZMod N) := by
    rw [Nat.cast_add, Nat.cast_mul, ZMod.natCast_self, zero_mul, add_zero]
  exact if_pos h

/-- Para `β > 0`, o peso é estritamente decrescente nos índices positivos. -/
theorem peso_estrito {β : ℝ} (hβ : 0 < β) {a b : ℕ} (ha : 0 < a) (hab : a < b) :
    peso β b < peso β a := by
  rw [peso_eq_inv, peso_eq_inv]
  have ha' : (0 : ℝ) < a := Nat.cast_pos.mpr ha
  have hb' : (0 : ℝ) < b := Nat.cast_pos.mpr (lt_trans ha hab)
  have hab' : (a : ℝ) < b := Nat.cast_lt.mpr hab
  exact (inv_lt_inv₀ (Real.rpow_pos_of_pos hb' β) (Real.rpow_pos_of_pos ha' β)).mpr
    (Real.rpow_lt_rpow ha'.le hab' hβ)

/-- ★★★★ A CLASSE DE 1 PESA MAIS: para `N > 1` e `c ≢ 1 (mod N)`, a massa da classe de `c` é
    estritamente menor que a da classe de 1 — termo a termo, `(c + N i)^{−β} < (1 + N i)^{−β}`. -/
theorem a_classe_um_pesa_mais {β : ℝ} (hβ : 1 < β) {N : ℕ} (hN : 1 < N) {c : ZMod N}
    (hc : c ≠ 1) : classe β N c < classe β N 1 := by
  have hβ0 : 0 < β := by linarith
  have hN0 : 0 < N := by omega
  haveI : NeZero N := ⟨by omega⟩
  obtain ⟨c', h1, h2, hcc⟩ : ∃ c' : ℕ, 2 ≤ c' ∧ c' ≤ N ∧ (c' : ZMod N) = c := by
    by_cases h0 : c.val = 0
    · refine ⟨N, by omega, le_refl N, ?_⟩
      rw [ZMod.natCast_self]
      exact ((ZMod.val_eq_zero c).mp h0).symm
    · refine ⟨c.val, ?_, (ZMod.val_lt c).le, ZMod.natCast_zmod_val c⟩
      have hv1 : c.val ≠ 1 := by
        intro h
        apply hc
        rw [← ZMod.natCast_zmod_val c, h, Nat.cast_one]
      omega
  have hone : ((1 : ℕ) : ZMod N) = 1 := Nat.cast_one
  rw [← hcc, ← hone, a_classe_e_a_progressao hβ0 hN0 h2,
    a_classe_e_a_progressao hβ0 hN0 (by omega : 1 ≤ N)]
  have hs : ∀ c'' : ℕ, Summable (fun i : ℕ => peso β (c'' + N * i)) := fun c'' =>
    (peso_somavel hβ).comp_injective (i := fun i : ℕ => c'' + N * i)
      (fun a b h => Nat.eq_of_mul_eq_mul_left hN0 (Nat.add_left_cancel h))
  exact Summable.tsum_lt_tsum (i := 0)
    (fun i => (peso_estrito hβ0 (a := 1 + N * i) (b := c' + N * i) (by omega) (by omega)).le)
    (peso_estrito hβ0 (a := 1 + N * 0) (b := c' + N * 0) (by omega) (by omega)) (hs c') (hs 1)

/-! ## 9. Os estados separam as imersões -/

/-- ★★★★ OS ESTADOS SEPARAM OS ÍNDICES: se duas imersões têm índices diferentes no nível
    `N > 1`, os seus estados de Gibbs diferem num caráter `e(a/N)`. No projetor da classe do
    índice da primeira, a primeira pesa a classe de 1 e a segunda uma classe `≢ 1`. -/
theorem os_estados_separam_os_indices {β : ℝ} (hβ : 1 < β) {e₁ e₂ : Imersao} {N : ℕ}
    (hN : 1 < N) {u₁ u₂ : ℕ} (hu₁ : u₁ < N) (hu₂ : u₂ < N) (hc₁ : u₁.Coprime N)
    (hc₂ : u₂.Coprime N) (h₁ : Complex.exp (2 * π * I / N) ^ u₁ = e₁.χ (1 / (N : ℚ)))
    (h₂ : Complex.exp (2 * π * I / N) ^ u₂ = e₂.χ (1 / (N : ℚ))) (hne : u₁ ≠ u₂) :
    ∃ a < N, gibbs β e₁ (car ((a : ℚ) / N)) ≠ gibbs β e₂ (car ((a : ℚ) / N)) := by
  have hN0 : 0 < N := by omega
  by_contra hall
  push Not at hall
  have hsum : ∑ a ∈ Finset.range N, coefProjetor N u₁ a * gibbs β e₁ (car ((a : ℚ) / N))
      = ∑ a ∈ Finset.range N, coefProjetor N u₁ a * gibbs β e₂ (car ((a : ℚ) / N)) :=
    Finset.sum_congr rfl (fun a ha => by rw [hall a (Finset.mem_range.mp ha)])
  rw [o_estado_no_projetor hβ e₁ hN0 h₁ u₁, o_estado_no_projetor hβ e₂ hN0 h₂ u₁] at hsum
  have hZ : ((particao β : ℝ) : ℂ) ≠ 0 := Complex.ofReal_ne_zero.mpr (particao_pos hβ).ne'
  have hm : massa β N u₁ u₁ = massa β N u₁ u₂ :=
    Complex.ofReal_inj.mp ((div_left_inj' hZ).mp hsum)
  have hm1 : massa β N u₁ u₁ = classe β N 1 :=
    massa_eq_classe (fun k => (a_condicao_e_congruencia hu₁.le).trans (a_classe_da_unidade hc₁ k))
  have hm2 : massa β N u₁ u₂
      = classe β N (((ZMod.unitOfCoprime u₂ hc₂)⁻¹ : (ZMod N)ˣ) * (u₁ : ZMod N)) :=
    massa_eq_classe (fun k => (a_condicao_e_congruencia hu₁.le).trans (a_classe_relativa hc₂ k))
  have hc : ((ZMod.unitOfCoprime u₂ hc₂)⁻¹ : (ZMod N)ˣ) * (u₁ : ZMod N) ≠ 1 := by
    intro h
    have h' := (Units.eq_inv_mul_iff_mul_eq _).mp h.symm
    rw [mul_one, ZMod.coe_unitOfCoprime] at h'
    have h3 := (ZMod.natCast_eq_natCast_iff' u₂ u₁ N).mp h'
    rw [Nat.mod_eq_of_lt hu₂, Nat.mod_eq_of_lt hu₁] at h3
    exact hne h3.symm
  rw [hm1, hm2] at hm
  exact (a_classe_um_pesa_mais hβ hN hc).ne' hm

/-- Dois caracteres que coincidem em todo `1/N` coincidem em todo ℚ. -/
theorem igual_pelos_niveis (c₁ c₂ : Carater)
    (h : ∀ N : ℕ, 0 < N → c₁.χ (1 / (N : ℚ)) = c₂.χ (1 / (N : ℚ))) (r : ℚ) :
    c₁.χ r = c₂.χ r := by
  have hs := h r.den r.den_pos
  have hr : r = (r.num : ℚ) * (1 / (r.den : ℚ)) := by
    rw [mul_one_div, Rat.num_div_den]
  rcases Int.natAbs_eq r.num with h1 | h1
  · have e1 : r = ((r.num.natAbs : ℕ) : ℚ) * (1 / (r.den : ℚ)) := by
      conv_lhs => rw [hr]
      congr 1
      exact (congrArg (Int.cast : ℤ → ℚ) h1).trans (Int.cast_natCast _)
    rw [e1, c₁.nsmul, c₂.nsmul, hs]
  · have e1 : r = -(((r.num.natAbs : ℕ) : ℚ) * (1 / (r.den : ℚ))) := by
      conv_lhs => rw [hr]
      rw [← neg_mul]
      congr 1
      have h2 := congrArg (Int.cast : ℤ → ℚ) h1
      rwa [Int.cast_neg, Int.cast_natCast] at h2
    rw [e1, c₁.neg, c₂.neg, c₁.nsmul, c₂.nsmul, hs]

/-- ★★★★ O ESTADO DETERMINA A IMERSÃO: acima de 1, se os estados de Gibbs de duas imersões
    coincidem nos caracteres, as imersões são a mesma. O mapa `χ ↦ φ_{β,χ}` é injetivo. -/
theorem os_estados_de_gibbs_determinam_a_imersao {β : ℝ} (hβ : 1 < β) {e₁ e₂ : Imersao}
    (h : ∀ r : ℚ, gibbs β e₁ (car r) = gibbs β e₂ (car r)) : ∀ r : ℚ, e₁.χ r = e₂.χ r := by
  apply igual_pelos_niveis e₁.toCarater e₂.toCarater
  intro N hN
  rcases Nat.lt_or_ge 1 N with h1 | h1
  · obtain ⟨u₁, hu₁, hc₁, hp₁⟩ := e₁.o_indice (by omega : N ≠ 0)
    obtain ⟨u₂, hu₂, hc₂, hp₂⟩ := e₂.o_indice (by omega : N ≠ 0)
    by_cases hne : u₁ = u₂
    · rw [← hp₁, ← hp₂, hne]
    · obtain ⟨a, _, ha⟩ := os_estados_separam_os_indices hβ h1 hu₁ hu₂ hc₁ hc₂ hp₁ hp₂ hne
      exact absurd (h _) ha
  · have hN1 : N = 1 := by omega
    subst hN1
    rw [Nat.cast_one, div_one, e₁.um, e₂.um]

/-! ## 10. A quebra de simetria -/

/-- ★★★★ A QUEBRA DE SIMETRIA ACIMA DE β = 1: a imersão padrão `e^{2πir}` e a conjugada (o
    elemento `−1` de Ẑ*) dão estados KMS_β diferentes. -/
theorem a_quebra_de_simetria_acima_de_um {β : ℝ} (hβ : 1 < β) :
    gibbs β padrao ≠ gibbs β padrao.conjugada := by
  intro h
  exact a_padrao_nao_e_a_conjugada
    (os_estados_de_gibbs_determinam_a_imersao hβ (fun r => congrFun h (car r)) _)

/-- Os dois estados são KMS_β e são diferentes: há mais de um estado KMS_β acima de 1. -/
theorem ha_dois_estados_kms_acima_de_um {β : ℝ} (hβ : 1 < β) :
    ∃ φ ψ : Monomio → ℂ, EstadoKMS β φ ∧ EstadoKMS β ψ ∧ φ ≠ ψ :=
  ⟨gibbs β padrao, gibbs β padrao.conjugada, o_estado_de_gibbs_e_kms hβ padrao,
    o_estado_de_gibbs_e_kms hβ padrao.conjugada, a_quebra_de_simetria_acima_de_um hβ⟩

/-! ## 11. Indexados por Galois -/

/-- ★★★ O TORSOR DE GALOIS NO NÍVEL N: duas imersões diferem, no nível N, por uma ÚNICA
    unidade `v` de `(ℤ/N)ˣ`: `χ'(1/N) = χ(1/N)^v`. -/
theorem o_torsor_de_galois (e e' : Imersao) {N : ℕ} (hN : N ≠ 0) :
    ∃ v < N, v.Coprime N ∧ e'.χ (1 / (N : ℚ)) = e.χ (1 / (N : ℚ)) ^ v ∧
      ∀ w < N, e'.χ (1 / (N : ℚ)) = e.χ (1 / (N : ℚ)) ^ w → w = v := by
  haveI : NeZero N := ⟨hN⟩
  have hz := e.primitiva hN
  obtain ⟨v, hv, hpow⟩ := hz.eq_pow_of_pow_eq_one (e'.primitiva hN).pow_eq_one
  refine ⟨v, hv, ?_, hpow.symm, fun w hw h => ?_⟩
  · have h := e'.primitiva hN
    rw [← hpow] at h
    exact (hz.pow_iff_coprime (Nat.pos_of_ne_zero hN) v).mp h
  · exact hz.pow_inj hw hv (h.symm.trans hpow.symm)

/-- ★★★ OS NÍVEIS SÃO COMPATÍVEIS: se `M ∣ N`, a unidade do nível N reduz à do nível M. A
    família das unidades é um elemento de `Ẑ* = lim (ℤ/N)ˣ`. -/
theorem os_niveis_sao_compativeis (e e' : Imersao) {M q v w : ℕ} (hM : M ≠ 0) (hq : q ≠ 0)
    (hv : e'.χ (1 / ((M * q : ℕ) : ℚ)) = e.χ (1 / ((M * q : ℕ) : ℚ)) ^ v)
    (hw : e'.χ (1 / (M : ℚ)) = e.χ (1 / (M : ℚ)) ^ w) : v % M = w % M := by
  have hz := e.primitiva hM
  have hqq : (q : ℚ) ≠ 0 := Nat.cast_ne_zero.mpr hq
  have h1 : ∀ c : Carater, c.χ (1 / (M : ℚ)) = c.χ (1 / ((M * q : ℕ) : ℚ)) ^ q := fun c => by
    rw [← c.nsmul]
    congr 1
    rw [Nat.cast_mul, mul_one_div, mul_comm (M : ℚ), ← div_div, div_self hqq]
  have h2 : e.χ (1 / (M : ℚ)) ^ v = e.χ (1 / (M : ℚ)) ^ w := by
    rw [← hw, h1 e'.toCarater, hv, h1 e.toCarater, ← pow_mul, ← pow_mul, mul_comm v q]
  have hred : ∀ n : ℕ, e.χ (1 / (M : ℚ)) ^ n = e.χ (1 / (M : ℚ)) ^ (n % M) := fun n => by
    conv_lhs => rw [← Nat.mod_add_div n M]
    rw [pow_add, pow_mul, hz.pow_eq_one, one_pow, mul_one]
  rw [hred v, hred w] at h2
  exact hz.pow_inj (Nat.mod_lt _ (Nat.pos_of_ne_zero hM)) (Nat.mod_lt _ (Nat.pos_of_ne_zero hM)) h2

/-- ★★★ A AÇÃO DE GALOIS NOS ESTADOS: se `χ'(1/N) = χ(1/N)^v`, o estado de `χ'` no caráter
    `e(a/N)` é o estado de `χ` em `e(v a/N)`. -/
theorem a_galois_age_nos_estados (β : ℝ) (e e' : Imersao) {N v : ℕ}
    (hv : e'.χ (1 / (N : ℚ)) = e.χ (1 / (N : ℚ)) ^ v) (a : ℕ) :
    gibbs β e' (car ((a : ℚ) / N)) = gibbs β e (car (((v * a : ℕ) : ℚ) / N)) := by
  simp only [gibbs, car, coef_car, if_true]
  congr 1
  refine tsum_congr (fun k => ?_)
  congr 1
  have h1 : (a : ℚ) / N * k = ((a * k : ℕ) : ℚ) * (1 / (N : ℚ)) := by
    push_cast
    ring
  have h2 : ((v * a : ℕ) : ℚ) / N * k = ((v * (a * k) : ℕ) : ℚ) * (1 / (N : ℚ)) := by
    push_cast
    ring
  rw [h1, h2, e'.toCarater.nsmul, hv, e.toCarater.nsmul, ← pow_mul]

end

end TGLExt.AQuebraDeSimetriaDeBostConnes
