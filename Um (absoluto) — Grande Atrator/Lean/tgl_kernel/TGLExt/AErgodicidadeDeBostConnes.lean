/-
# A ERGODICIDADE DE BOST–CONNES ABAIXO DE UM

Em `AParedeAbaixoDeUmDeBostConnes`, a unicidade do estado KMS_β para `β ≤ 1` segue de uma
hipótese nomeada, `HipoteseErgodica β` (todo estado KMS_β é Galois-invariante: o conteúdo da
ergodicidade da escala nos adeles finitos [KNOWN: Bost–Connes, 1995; Neshveyev, 2002]). Este
módulo prova a hipótese para `0 < β ≤ 1`, só com o que o estado é (positivo, KMS, respeita as
relações) e com o teorema de Dirichlet da Mathlib.

## A rota (Neshveyev, finita, por caracteres de Dirichlet)

1. **Periodicidade e positividade nos caracteres** (`periodico`, `positivo_nos_caracteres`).
2. **A medida espectral no nível `M`** (`medida`): a transformada de Fourier do estado em
   `(1/M)ℤ/ℤ`. ★★★ `a_medida_e_positiva` (Bochner finito, pela positividade do estado) e
   ★★★ `a_inversao`.
3. ★★★★ `a_relacao_espectral`: a relação de Bost–Connes, lida no espectro, diz que `μ_d μ_d*`
   é o projetor sobre as frequências múltiplas de `d`:
   `d^{−β} φ(e(d x/M)) = Σ_ξ medida(ξ) ψ(xξ) [d ∣ ξ]`.
4. ★★★★ `a_cota_do_vacuo_torcido` (para TODO β): com `Q_F = ∏_{p∈F}(1 − μ_p μ_p*)`,
   `|φ(e(r) Q_F)| ≤ φ(Q_F) = ∏_{p∈F}(1 − p^{−β})`. No espectro `Q_F` é a janela
   `∏_{p∈F}(1 − [p ∣ ξ]) ∈ {0,1}` (inclusão–exclusão, `a_inclusao_exclusao`).
5. ★★★ `os_primos_da_classe_divergem`: `Σ_{p ≡ a (mod q)} 1/p = ∞` para `a` invertível, tirado
   da cota inferior da série L da classe perto de `s = 1` (`LSeries_residueClass_lower_bound`,
   Mathlib) — a forma de Dirichlet que a prova pede.
6. ★★★★ `a_cota_de_galois` (para todo β): para o coeficiente de Galois
   `Ĝ(χ) = Σ_u χ(u⁻¹) φ(e(u/N))` e primos `F` primos com `N`,
   `‖∏_{p∈F}(1 − χ(p) p^{−β})‖·‖Ĝ(χ)‖ ≤ φ(N) ∏_{p∈F}(1 − p^{−β})`.
7. ★★★★ `a_parte_de_galois_some` (`0 < β ≤ 1`, `χ ≠ 1`): escolhidos os primos da classe `a`
   com `χ(a) ≠ 1`, cada fator ganha `(1 − t)(1 + c t) ≤ ‖1 − χ(a) t‖` (`c = 1 − Re χ(a) > 0`),
   e `∏(1 + c t_p) ≥ 1 + c Σ t_p` cresce sem limite (passo 5, `t_p = p^{−β} ≥ 1/p`): `Ĝ(χ) = 0`.
8. ★★★★ `constante_nas_unidades` (ortogonalidade dos caracteres de Dirichlet) e
   ★★★★★ `a_hipotese_ergodica_vale_abaixo_de_um`: para `0 < β ≤ 1`, `HipoteseErgodica β`.

## O que isso fecha

* ★★★★★ `o_estado_kms_e_unico_abaixo_de_um`: para `0 < β ≤ 1`, dois estados KMS_β de
  Bost–Connes coincidem em todo monômio de índices positivos [KNOWN: Bost–Connes, 1995], sem
  hipótese além de `EstadoKMS`.
* ★★★★★ `a_ergodicidade_vale_exatamente_ate_um`: para `β > 0`, a hipótese ergódica vale SE E
  SOMENTE SE `β ≤ 1` (acima de 1 ela falha, `a_ergodicidade_falha_acima_de_um`). A transição
  de fase de Bost–Connes, na sua forma ergódica, é teorema dos dois lados.

Onde está o `β ≤ 1`: só no passo 7, para que `Σ p^{−β}` divirja na classe. Acima de 1 a soma
converge, o produto `∏(1 + c t_p)` fica limitado e a cota não força `Ĝ(χ) = 0` — é a quebra de
simetria de `AQuebraDeSimetriaDeBostConnes`.

[OPEN]: a existência do estado KMS_β para `0 < β ≤ 1`, pela fórmula explícita
`f(a/n) = n^{−β} ∏_{p ∣ n} (1 − p^{β−1})/(1 − p^{−1})` (a unicidade não precisa dela).
`AFronteira` não é tocada: [OPEN]. Sem sorry, sem axiom.
-/
import TGLExt.AParedeAbaixoDeUmDeBostConnes
import Mathlib.NumberTheory.LSeries.PrimesInAP
import Mathlib.NumberTheory.DirichletCharacter.Orthogonality
import Mathlib.NumberTheory.DirichletCharacter.Bounds
import Mathlib.Analysis.SpecialFunctions.Complex.CircleAddChar
import Mathlib.NumberTheory.LegendreSymbol.AddCharacter

namespace TGLExt.AErgodicidadeDeBostConnes

open TGLExt.OsCaracteresDeBostConnes TGLExt.AQuebraDeSimetriaDeBostConnes
open TGLExt.AParedeAbaixoDeUmDeBostConnes
open TGLExt.OPositividadeDeBostConnes (peso peso_mul peso_um peso_nonneg)
open Real Complex
open scoped ComplexOrder

noncomputable section

/-! ## 1. Periodicidade e positividade nos caracteres -/

/-- `e(r + z) = e(r)` em toda representação; o estado respeita. -/
theorem periodico {β : ℝ} {φ : Monomio → ℂ} (hφ : EstadoKMS β φ) (r : ℚ) (z : ℤ) :
    φ (car (r + z)) = φ (car r) := by
  have h := hφ.respeita 2 ![1, -1] ![car (r + z), car r] (fun e t k => by
    rw [Fin.sum_univ_two]
    simp only [Matrix.cons_val_zero, Matrix.cons_val_one]
    rw [show car (r + z) = ⟨1, r + z, 1⟩ from rfl, show car r = ⟨1, r, 1⟩ from rfl,
      coef_car, coef_car]
    split_ifs
    · rw [show (r + z) * (k : ℚ) = r * k + ((z * k : ℤ) : ℚ) by push_cast; ring,
        e.toCarater.add_int]
      ring
    · ring)
  rw [Fin.sum_univ_two] at h
  simp only [Matrix.cons_val_zero, Matrix.cons_val_one] at h
  linear_combination h

/-- A positividade lida só nos caracteres, com índice finito qualquer. -/
theorem positivo_nos_caracteres {β : ℝ} {φ : Monomio → ℂ} (hφ : EstadoKMS β φ) {ι : Type*}
    [Fintype ι] (s : ι → ℚ) (c : ι → ℂ) :
    0 ≤ ∑ i, ∑ j, star (c i) * c j * φ (car (s j - s i)) := by
  set e := Fintype.equivFin ι
  have h := hφ.positivo (Fintype.card ι) (fun i => car (s (e.symm i))) (fun _ => one_pos)
    (fun _ => one_pos) (fun i => c (e.symm i))
  simp only [o_adjunto_do_carater, os_caracteres_compoem, neg_add_eq_sub] at h
  rw [← e.symm.sum_comp]
  simpa only [← e.symm.sum_comp] using h

/-! ## 2. O nível `M`: a medida espectral do estado -/

section Nivel

variable {M : ℕ} [NeZero M]

/-- O ponto de `ZMod M` lido em `ℚ/ℤ`: `x ↦ x/M`. -/
def ponto (x : ZMod M) : ℚ := (x.val : ℚ) / M

/-- O estado lido no nível `M`. -/
def gM (φ : Monomio → ℂ) (x : ZMod M) : ℂ := φ (car (ponto x))

/-- O caráter aditivo padrão de `ZMod M`. -/
abbrev ψ : AddChar (ZMod M) ℂ := ZMod.stdAddChar

theorem ponto_intCast (a : ℤ) : ∃ z : ℤ, ponto (a : ZMod M) = (a : ℚ) / M + z := by
  refine ⟨-(a / (M : ℤ)), ?_⟩
  have hM : (M : ℚ) ≠ 0 := Nat.cast_ne_zero.mpr (NeZero.ne M)
  have h1 : (((a : ZMod M).val : ℤ) : ℚ) = ((a % (M : ℤ) : ℤ) : ℚ) := by
    rw [ZMod.val_intCast]
  have h2 : ((a % (M : ℤ) : ℤ) : ℚ) = (a : ℚ) - (M : ℚ) * ((a / (M : ℤ) : ℤ) : ℚ) := by
    have := Int.emod_add_mul_ediv a M
    rw [eq_sub_iff_add_eq]
    exact_mod_cast this
  unfold ponto
  rw [show ((a : ZMod M).val : ℚ) = (((a : ZMod M).val : ℤ) : ℚ) by push_cast; rfl, h1, h2]
  field_simp
  push_cast
  ring

/-- O estado num ponto inteiro sobre `M` é o estado no ponto de `ZMod M`. -/
theorem g_de_inteiro {β : ℝ} {φ : Monomio → ℂ} (hφ : EstadoKMS β φ) (a : ℤ) :
    φ (car ((a : ℚ) / M)) = gM φ (a : ZMod M) := by
  obtain ⟨z, hz⟩ := ponto_intCast (M := M) a
  unfold gM
  rw [hz, periodico hφ]

theorem gM_sub {β : ℝ} {φ : Monomio → ℂ} (hφ : EstadoKMS β φ) (x y : ZMod M) :
    gM φ (y - x) = φ (car (ponto y - ponto x)) := by
  have h := g_de_inteiro hφ (M := M) ((y.val : ℤ) - (x.val : ℤ))
  have hc : (((y.val : ℤ) - (x.val : ℤ) : ℤ) : ZMod M) = y - x := by
    push_cast
    rw [ZMod.natCast_zmod_val, ZMod.natCast_zmod_val]
  rw [hc] at h
  rw [← h]
  unfold ponto
  congr 2
  push_cast
  ring

/-- A medida espectral do estado no nível `M` (a transformada de Fourier de `gM`). -/
def medida (φ : Monomio → ℂ) (ξ : ZMod M) : ℂ :=
  (1 / (M : ℂ)) * ∑ x, gM φ x * ψ (-(x * ξ))

theorem card_zmod : (Fintype.card (ZMod M) : ℂ) = M := by
  rw [ZMod.card]

/-- ★★★ BOCHNER NO NÍVEL `M`: a medida espectral é real e não negativa. -/
theorem a_medida_e_positiva {β : ℝ} {φ : Monomio → ℂ} (hφ : EstadoKMS β φ) (ξ : ZMod M) :
    0 ≤ medida φ ξ := by
  have hpos := positivo_nos_caracteres hφ (ponto (M := M)) (fun y => ψ (-(y * ξ)))
  have hterm : ∀ x y : ZMod M, star (ψ (-(x * ξ))) * ψ (-(y * ξ)) * φ (car (ponto y - ponto x))
      = ψ (-((y - x) * ξ)) * gM φ (y - x) := by
    intro x y
    rw [gM_sub hφ, AddChar.map_neg_eq_conj, Complex.star_def, Complex.conj_conj,
      ← AddChar.map_add_eq_mul]
    congr 2
    ring
  simp only [hterm] at hpos
  have hinner : ∀ x : ZMod M, ∑ y, ψ (-((y - x) * ξ)) * gM φ (y - x)
      = ∑ z, ψ (-(z * ξ)) * gM φ z := fun x =>
    Fintype.sum_equiv (Equiv.subRight x) _ _ (fun y => rfl)
  simp only [hinner, Finset.sum_const, Finset.card_univ] at hpos
  have heq : Fintype.card (ZMod M) • ∑ z, ψ (-(z * ξ)) * gM φ z
      = ((M : ℂ) * M) * medida φ ξ := by
    rw [nsmul_eq_mul, card_zmod, medida]
    have hM : (M : ℂ) ≠ 0 := Nat.cast_ne_zero.mpr (NeZero.ne M)
    field_simp
    exact Finset.sum_congr rfl (fun z _ => mul_comm _ _)
  rw [heq] at hpos
  have hMM : (0 : ℂ) < (M : ℂ) * M := by
    have : (0 : ℝ) < (M : ℝ) * M := by
      have := Nat.pos_of_neZero M
      positivity
    exact_mod_cast this
  rw [Complex.le_def] at hpos ⊢
  have hr : (((M : ℂ) * M)).re = (M : ℝ) * M := by simp
  have hi : (((M : ℂ) * M)).im = 0 := by simp
  have hMr : (0 : ℝ) < (M : ℝ) * M := by
    have := Nat.pos_of_neZero M
    positivity
  simp only [Complex.mul_re, Complex.mul_im, hr, hi, zero_mul, sub_zero, add_zero,
    Complex.zero_re, Complex.zero_im] at hpos
  constructor
  · exact nonneg_of_mul_nonneg_right (by linarith [hpos.1]) hMr
  · have := hpos.2
    have h2 : (M : ℝ) * M * (medida φ ξ).im = 0 := by linarith
    exact (by simpa [hMr.ne'] using h2 : (medida φ ξ).im = 0).symm

/-- ★★★ A INVERSÃO: `gM x = Σ_ξ medida(ξ) ψ(x ξ)`. -/
theorem a_inversao (φ : Monomio → ℂ) (x : ZMod M) :
    gM φ x = ∑ ξ, medida φ ξ * ψ (x * ξ) := by
  have hM : (M : ℂ) ≠ 0 := Nat.cast_ne_zero.mpr (NeZero.ne M)
  simp only [medida, Finset.mul_sum, Finset.sum_mul]
  rw [Finset.sum_comm]
  have h : ∀ y : ZMod M, ∑ ξ, 1 / (M : ℂ) * (gM φ y * ψ (-(y * ξ))) * ψ (x * ξ)
      = 1 / (M : ℂ) * gM φ y * ∑ ξ, ψ (ξ * (x - y)) := by
    intro y
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl (fun ξ _ => ?_)
    rw [show ξ * (x - y) = -(y * ξ) + x * ξ by ring, AddChar.map_add_eq_mul]
    ring
  simp only [h, AddChar.sum_mulShift _ (ZMod.isPrimitive_stdAddChar M)]
  rw [Finset.sum_eq_single x]
  · rw [sub_self, if_pos rfl, ZMod.card]
    field_simp
  · intro y _ hy
    rw [if_neg (sub_ne_zero.mpr (Ne.symm hy))]
    simp
  · intro h
    exact absurd (Finset.mem_univ x) h

/-- A soma sobre o subgrupo de ordem `d`: `Σ_{j<d} ψ(j e ξ) = d·[d ∣ ξ]` (com `M = d e`). -/
theorem a_soma_no_subgrupo {d e : ℕ} (hM : M = d * e) (ξ : ZMod M) :
    ∑ j ∈ Finset.range d, ψ (((j * e : ℕ) : ZMod M) * ξ)
      = if d ∣ ξ.val then (d : ℂ) else 0 := by
  have he : 0 < e := by
    rcases Nat.eq_zero_or_pos e with h | h
    · exact absurd (by rw [hM, h, Nat.mul_zero]) (NeZero.ne M)
    · exact h
  set z := ψ ((e : ZMod M) * ξ) with hz
  have hpow : ∀ j : ℕ, ψ (((j * e : ℕ) : ZMod M) * ξ) = z ^ j := by
    intro j
    rw [hz, ← AddChar.map_nsmul_eq_pow, nsmul_eq_mul]
    congr 1
    push_cast
    ring
  simp only [hpow]
  have hzero : (e : ZMod M) * ξ = 0 ↔ d ∣ ξ.val := by
    rw [← ZMod.natCast_zmod_val ξ, ← Nat.cast_mul, ZMod.natCast_eq_zero_iff, ZMod.val_natCast,
      Nat.mod_eq_of_lt (ZMod.val_lt ξ)]
    suffices H : ∀ v : ℕ, M ∣ e * v ↔ d ∣ v from H ξ.val
    intro v
    rw [hM, mul_comm d e]
    exact Nat.mul_dvd_mul_iff_left he
  by_cases hdv : d ∣ ξ.val
  · rw [if_pos hdv]
    have : z = 1 := by rw [hz, hzero.mpr hdv, AddChar.map_zero_eq_one]
    simp [this]
  · rw [if_neg hdv]
    have hz1 : z ≠ 1 := by
      intro h1
      apply hdv
      apply hzero.mp
      have : ψ ((e : ZMod M) * ξ) = ψ (0 : ZMod M) := by
        rw [← hz, h1, AddChar.map_zero_eq_one]
      exact ZMod.injective_stdAddChar this
    have hzd : z ^ d = 1 := by
      rw [hz, ← AddChar.map_nsmul_eq_pow, nsmul_eq_mul, ← mul_assoc, ← Nat.cast_mul, ← hM,
        ZMod.natCast_self, zero_mul, AddChar.map_zero_eq_one]
    rw [geom_sum_eq hz1, hzd, sub_self, zero_div]

/-- ★★★★ A RELAÇÃO DE BOST–CONNES NA MEDIDA: para `d ∣ M`,
    `d^{−β} φ(e(d·x/M)) = Σ_ξ medida(ξ) ψ(x ξ) [d ∣ ξ]`. A escala `μ_d μ_d*` é, no espectro, o
    projetor sobre os múltiplos de `d`. -/
theorem a_relacao_espectral {β : ℝ} {φ : Monomio → ℂ} (hφ : EstadoKMS β φ) {d e : ℕ}
    (hd : 0 < d) (hM : M = d * e) (x : ZMod M) :
    ((peso β d : ℝ) : ℂ) * φ (car (d * ponto x))
      = ∑ ξ, medida φ ξ * ψ (x * ξ) * (if d ∣ ξ.val then (1 : ℂ) else 0) := by
  have hdq : (d : ℚ) ≠ 0 := Nat.cast_ne_zero.mpr hd.ne'
  have hMq : (M : ℚ) ≠ 0 := Nat.cast_ne_zero.mpr (NeZero.ne M)
  rw [a_relacao_nos_caracteres hφ hd]
  have hpt : ∀ j : ℕ, φ (car (((d : ℚ) * ponto x + j) / d))
      = gM φ (x + ((j * e : ℕ) : ZMod M)) := by
    intro j
    have h := g_de_inteiro hφ (M := M) ((x.val : ℤ) + ((j * e : ℕ) : ℤ))
    have hc : (((x.val : ℤ) + ((j * e : ℕ) : ℤ) : ℤ) : ZMod M) = x + ((j * e : ℕ) : ZMod M) := by
      push_cast
      rw [ZMod.natCast_zmod_val]
    rw [hc] at h
    rw [← h]
    congr 2
    unfold ponto
    have hMq' : (M : ℚ) = (d : ℚ) * e := by exact_mod_cast hM
    rw [hMq']
    have heq : (e : ℚ) ≠ 0 := by
      intro h0
      apply hMq
      rw [hMq', h0, mul_zero]
    push_cast
    field_simp
  simp only [hpt, a_inversao φ (x + _)]
  have hsplit : ∀ (j : ℕ) (ξ : ZMod M), ψ ((x + ((j * e : ℕ) : ZMod M)) * ξ)
      = ψ (x * ξ) * ψ (((j * e : ℕ) : ZMod M) * ξ) := by
    intro j ξ
    rw [add_mul, AddChar.map_add_eq_mul]
  simp only [hsplit, Finset.mul_sum]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl (fun ξ _ => ?_)
  have hsum := a_soma_no_subgrupo hM ξ
  calc ∑ j ∈ Finset.range d, 1 / (d : ℂ) * (medida φ ξ * (ψ (x * ξ) * ψ (((j * e : ℕ) : ZMod M) * ξ)))
      = 1 / (d : ℂ) * medida φ ξ * ψ (x * ξ)
          * ∑ j ∈ Finset.range d, ψ (((j * e : ℕ) : ZMod M) * ξ) := by
        rw [Finset.mul_sum]
        refine Finset.sum_congr rfl (fun j _ => by ring)
    _ = medida φ ξ * ψ (x * ξ) * (if d ∣ ξ.val then (1 : ℂ) else 0) := by
        rw [hsum]
        have hdc : (d : ℂ) ≠ 0 := Nat.cast_ne_zero.mpr hd.ne'
        split_ifs
        · field_simp
        · ring

end Nivel

/-! ## 3. A inclusão–exclusão e a cota do vácuo torcido -/

/-- O produto dos primos de `S`. -/
def nS (S : Finset Nat.Primes) : ℕ := ∏ p ∈ S, (p : ℕ)

theorem nS_pos (S : Finset Nat.Primes) : 0 < nS S := Finset.prod_pos (fun p _ => p.prop.pos)

theorem nS_dvd {S T : Finset Nat.Primes} (h : S ⊆ T) : nS S ∣ nS T :=
  Finset.prod_dvd_prod_of_subset S T _ h

/-- `∏_{p∈S} [p ∣ v] = [∏ S ∣ v]` para primos distintos. -/
theorem prod_indicador (S : Finset Nat.Primes) (v : ℕ) :
    (∏ p ∈ S, if (p : ℕ) ∣ v then (1 : ℂ) else 0) = if nS S ∣ v then (1 : ℂ) else 0 := by
  rw [Finset.prod_ite_zero, Finset.prod_const_one]
  congr 1
  apply propext
  constructor
  · intro h
    have hm : nS S = ∏ p ∈ S.map ⟨Subtype.val, Subtype.val_injective⟩, p := by
      rw [nS, Finset.prod_map]
      rfl
    rw [hm]
    refine Finset.prod_primes_dvd v (fun a ha => ?_) (fun a ha => ?_)
    · obtain ⟨p, _, rfl⟩ := Finset.mem_map.mp ha
      exact p.prop.prime
    · obtain ⟨p, hp, rfl⟩ := Finset.mem_map.mp ha
      exact h p hp
  · intro h p hp
    exact dvd_trans (Finset.dvd_prod_of_mem _ hp) h

/-- A expansão `∏_{p∈F} (1 − a_p) = Σ_{S⊆F} (−1)^{|S|} ∏_{p∈S} a_p`. -/
theorem prod_um_menos (F : Finset Nat.Primes) (a : Nat.Primes → ℂ) :
    ∏ p ∈ F, (1 - a p) = ∑ S ∈ F.powerset, (-1 : ℂ) ^ S.card * ∏ p ∈ S, a p := by
  have h := Finset.prod_add (fun p => -a p) (fun _ => (1 : ℂ)) F
  simp only [Finset.prod_const_one, mul_one, Finset.prod_neg] at h
  rw [← h]
  exact Finset.prod_congr rfl (fun p _ => by ring)

/-- O peso do projetor `Q_F` numa frequência: `∏_{p∈F} (1 − [p ∣ v]) ∈ {0, 1}`. -/
def janela (F : Finset Nat.Primes) (v : ℕ) : ℝ := ∏ p ∈ F, if (p : ℕ) ∣ v then 0 else 1

theorem janela_nonneg (F : Finset Nat.Primes) (v : ℕ) : 0 ≤ janela F v :=
  Finset.prod_nonneg (fun p _ => by split_ifs <;> norm_num)

theorem janela_le_um (F : Finset Nat.Primes) (v : ℕ) : janela F v ≤ 1 :=
  Finset.prod_le_one (fun p _ => by split_ifs <;> norm_num) (fun p _ => by split_ifs <;> norm_num)

theorem a_inclusao_exclusao (F : Finset Nat.Primes) (v : ℕ) :
    ∑ S ∈ F.powerset, (-1 : ℂ) ^ S.card * (if nS S ∣ v then (1 : ℂ) else 0)
      = ((janela F v : ℝ) : ℂ) := by
  simp only [← prod_indicador, ← prod_um_menos, janela, Complex.ofReal_prod]
  refine Finset.prod_congr rfl (fun p _ => ?_)
  split_ifs <;> simp

/-- O valor do projetor do vácuo torcido: `A_F(r) = Σ_{S⊆F} (−1)^{|S|} n_S^{−β} φ(e(n_S r))`,
    que é `φ(e(r) Q_F)` com `Q_F = ∏_{p∈F}(1 − μ_p μ_p*)`. -/
def vacuoTorcido (β : ℝ) (φ : Monomio → ℂ) (F : Finset Nat.Primes) (r : ℚ) : ℂ :=
  ∑ S ∈ F.powerset, (-1 : ℂ) ^ S.card * ((peso β (nS S) : ℝ) : ℂ) * φ (car ((nS S : ℚ) * r))

theorem o_vacuo_nao_torcido {β : ℝ} {φ : Monomio → ℂ} (hφ : EstadoKMS β φ)
    (F : Finset Nat.Primes) :
    vacuoTorcido β φ F 0 = ((∏ p ∈ F, (1 - peso β (p : ℕ)) : ℝ) : ℂ) := by
  unfold vacuoTorcido
  have h1 : ∀ S ∈ F.powerset, (-1 : ℂ) ^ S.card * ((peso β (nS S) : ℝ) : ℂ)
      * φ (car ((nS S : ℚ) * 0)) = (-1 : ℂ) ^ S.card * ∏ p ∈ S, ((peso β (p : ℕ) : ℝ) : ℂ) := by
    intro S _
    rw [mul_zero, hφ.normalizado, mul_one, nS, peso_do_produto, Complex.ofReal_prod]
  rw [Finset.sum_congr rfl h1, ← prod_um_menos, Complex.ofReal_prod]
  exact Finset.prod_congr rfl (fun p _ => by push_cast; ring)

section Nivel2

variable {M : ℕ} [NeZero M]

theorem o_vacuo_torcido_na_medida {β : ℝ} {φ : Monomio → ℂ} (hφ : EstadoKMS β φ)
    (F : Finset Nat.Primes) (hF : nS F ∣ M) (x : ZMod M) :
    vacuoTorcido β φ F (ponto x)
      = ∑ ξ, medida φ ξ * ψ (x * ξ) * ((janela F ξ.val : ℝ) : ℂ) := by
  unfold vacuoTorcido
  have hS : ∀ S ∈ F.powerset, (-1 : ℂ) ^ S.card * ((peso β (nS S) : ℝ) : ℂ)
      * φ (car ((nS S : ℚ) * ponto x))
      = ∑ ξ, medida φ ξ * ψ (x * ξ) * ((-1 : ℂ) ^ S.card * (if nS S ∣ ξ.val then 1 else 0)) := by
    intro S hS
    obtain ⟨e, he⟩ := dvd_trans (nS_dvd (Finset.mem_powerset.mp hS)) hF
    rw [mul_assoc, a_relacao_espectral hφ (nS_pos S) he x, Finset.mul_sum]
    exact Finset.sum_congr rfl (fun ξ _ => by ring)
  rw [Finset.sum_congr rfl hS, Finset.sum_comm]
  refine Finset.sum_congr rfl (fun ξ _ => ?_)
  rw [← Finset.mul_sum, a_inclusao_exclusao]

/-- A medida espectral como número real. -/
theorem medida_real {β : ℝ} {φ : Monomio → ℂ} (hφ : EstadoKMS β φ) (ξ : ZMod M) :
    medida φ ξ = (((medida φ ξ).re : ℝ) : ℂ) ∧ 0 ≤ (medida φ ξ).re := by
  have h := a_medida_e_positiva hφ ξ
  rw [Complex.le_def] at h
  exact ⟨Complex.ext (by simp) (by simp [← h.2]), h.1⟩

/-- ★★★★ A COTA NO NÍVEL `M`: `‖A_F(x/M)‖ ≤ A_F(0)`. -/
theorem a_cota_no_nivel {β : ℝ} {φ : Monomio → ℂ} (hφ : EstadoKMS β φ) (F : Finset Nat.Primes)
    (hF : nS F ∣ M) (x : ZMod M) :
    ‖vacuoTorcido β φ F (ponto x)‖ ≤ ∏ p ∈ F, (1 - peso β (p : ℕ)) := by
  have h0 := o_vacuo_torcido_na_medida hφ F hF (0 : ZMod M)
  have hp0 : ponto (0 : ZMod M) = 0 := by simp [ponto]
  rw [hp0, o_vacuo_nao_torcido hφ] at h0
  rw [o_vacuo_torcido_na_medida hφ F hF x]
  have hval : (∏ p ∈ F, (1 - peso β (p : ℕ)) : ℝ)
      = ∑ ξ : ZMod M, (medida φ ξ).re * janela F ξ.val := by
    have h1 : ∀ ξ : ZMod M, medida φ ξ * ψ ((0 : ZMod M) * ξ) * ((janela F ξ.val : ℝ) : ℂ)
        = (((medida φ ξ).re * janela F ξ.val : ℝ) : ℂ) := by
      intro ξ
      rw [zero_mul, AddChar.map_zero_eq_one, mul_one, (medida_real hφ ξ).1]
      push_cast
      simp
    simp only [h1] at h0
    exact_mod_cast h0
  rw [hval]
  refine (norm_sum_le _ _).trans (le_of_eq (Finset.sum_congr rfl (fun ξ _ => ?_)))
  rw [norm_mul, norm_mul, (medida_real hφ ξ).1, Complex.norm_real, Complex.norm_real,
    Real.norm_of_nonneg (medida_real hφ ξ).2, Real.norm_of_nonneg (janela_nonneg F _)]
  have hψ : ‖ψ (x * ξ)‖ = 1 := by
    rw [ZMod.stdAddChar_apply]
    exact Circle.norm_coe _
  rw [hψ, mul_one]
  simp

end Nivel2

/-- ★★★★ A COTA DO VÁCUO TORCIDO, para todo β e todo `r`:
    `‖Σ_{S⊆F} (−1)^{|S|} n_S^{−β} φ(e(n_S r))‖ ≤ ∏_{p∈F} (1 − p^{−β})`, isto é,
    `|φ(e(r) Q_F)| ≤ φ(Q_F)`. -/
theorem a_cota_do_vacuo_torcido {β : ℝ} {φ : Monomio → ℂ} (hφ : EstadoKMS β φ)
    (F : Finset Nat.Primes) (r : ℚ) :
    ‖vacuoTorcido β φ F r‖ ≤ ∏ p ∈ F, (1 - peso β (p : ℕ)) := by
  set M := r.den * nS F with hMdef
  haveI : NeZero M := ⟨(Nat.mul_pos r.den_pos (nS_pos F)).ne'⟩
  have hF : nS F ∣ M := Dvd.intro_left _ rfl
  set x : ZMod M := ((r.num * (nS F : ℤ) : ℤ) : ZMod M)
  obtain ⟨z, hz⟩ := ponto_intCast (M := M) (r.num * (nS F : ℤ))
  have hr : ((r.num * (nS F : ℤ) : ℤ) : ℚ) / (M : ℚ) = r := by
    rw [hMdef]
    have hn : (nS F : ℚ) ≠ 0 := Nat.cast_ne_zero.mpr (nS_pos F).ne'
    have hd : (r.den : ℚ) ≠ 0 := Nat.cast_ne_zero.mpr r.den_pos.ne'
    push_cast
    rw [mul_div_mul_right _ _ hn, Rat.num_div_den]
  rw [hr] at hz
  have hvt : vacuoTorcido β φ F r = vacuoTorcido β φ F (ponto x) := by
    unfold vacuoTorcido
    refine Finset.sum_congr rfl (fun S _ => ?_)
    rw [hz, mul_add, show ((nS S : ℚ) * (z : ℚ)) = (((nS S : ℤ) * z : ℤ) : ℚ) by push_cast; ring,
      periodico hφ]
  rw [hvt]
  exact a_cota_no_nivel hφ F hF x

/-! ## 4. Os primos de uma classe divergem (Dirichlet na forma `Σ 1/p = ∞`) -/

section Dirichlet

open Filter Topology ArithmeticFunction


/-- ★★★ OS PRIMOS DE UMA CLASSE INVERTÍVEL DIVERGEM: `Σ_{p ≡ a (mod q)} 1/p = ∞`. Da cota
    inferior da série L da classe (Dirichlet, na Mathlib) perto de `s = 1`: se a soma de `1/p`
    convergisse, a cauda além de `P` seria pequena, e `log p / p^{1+η} ≤ (1/η)(1/p)` daria
    `c₀/η − C ≤ A + B + cauda/η`, impossível para `η` pequeno. -/
theorem os_primos_da_classe_divergem {q : ℕ} [NeZero q] {a : ZMod q} (ha : IsUnit a) :
    ¬ Summable (fun n : ℕ => if n.Prime ∧ (n : ZMod q) = a then (1 : ℝ) / n else 0) := by
  intro hS
  set S : ℕ → ℝ := fun n => if n.Prime ∧ (n : ZMod q) = a then (1 : ℝ) / n else 0 with hSdef
  have hS0 : ∀ n, 0 ≤ S n := fun n => by
    simp only [hSdef]; split_ifs <;> positivity
  obtain ⟨C, hC⟩ := vonMangoldt.LSeries_residueClass_lower_bound ha
  set c0 : ℝ := (q.totient : ℝ)⁻¹ with hc0def
  have hc0 : 0 < c0 := inv_pos.mpr (Nat.cast_pos.mpr (Nat.totient_pos.mpr (Nat.pos_of_neZero q)))
  -- a parte dos não primos
  set g2 : ℕ → ℝ := fun n => (if n.Prime then 0 else vonMangoldt.residueClass a n) / n with hg2
  have hB : Summable g2 := vonMangoldt.summable_residueClass_non_primes_div a
  have hg2nn : ∀ n, 0 ≤ g2 n := fun n => by
    simp only [hg2]
    split_ifs
    · simp
    · exact div_nonneg (vonMangoldt.residueClass_nonneg a n) (Nat.cast_nonneg n)
  -- a cauda
  obtain ⟨P, hP1, hP⟩ : ∃ P : ℕ, 1 ≤ P ∧ ∑' k, S (k + P) < c0 / 2 := by
    have ht := tendsto_sum_nat_add S
    have hev := (ht.eventually (gt_mem_nhds (half_pos hc0))).and (eventually_ge_atTop 1)
    obtain ⟨P, hP⟩ := hev.exists
    exact ⟨P, hP.2, hP.1⟩
  set S' : ℕ → ℝ := fun n => if P ≤ n then S n else 0 with hS'def
  have hS'nn : ∀ n, 0 ≤ S' n := fun n => by
    simp only [hS'def]; split_ifs
    · exact hS0 n
    · exact le_rfl
  have hS'sum : Summable S' :=
    Summable.of_nonneg_of_le hS'nn (fun n => by
      simp only [hS'def]; split_ifs
      · exact le_rfl
      · exact hS0 n) hS
  have hT : ∑' n, S' n = ∑' k, S (k + P) := by
    rw [← hS'sum.sum_add_tsum_nat_add P]
    have h1 : ∑ i ∈ Finset.range P, S' i = 0 :=
      Finset.sum_eq_zero (fun i hi => by
        simp only [hS'def, if_neg (not_le.mpr (Finset.mem_range.mp hi))])
    rw [h1, zero_add]
    exact tsum_congr (fun k => by simp only [hS'def, if_pos (Nat.le_add_left P k)])
  set T : ℝ := ∑' n, S' n with hTdef
  have hT0 : 0 ≤ T := tsum_nonneg hS'nn
  -- a parte finita
  set g1 : ℕ → ℝ := fun n => if n < P then vonMangoldt n / n else 0 with hg1
  have hA : Summable g1 := summable_of_ne_finset_zero (s := Finset.range P) (fun n hn => by
    simp only [hg1, if_neg (fun h => hn (Finset.mem_range.mpr h))])
  have hg1nn : ∀ n, 0 ≤ g1 n := fun n => by
    simp only [hg1]; split_ifs
    · exact div_nonneg vonMangoldt_nonneg (Nat.cast_nonneg n)
    · exact le_rfl
  set A : ℝ := ∑' n, g1 n
  set B : ℝ := ∑' n, g2 n
  -- a escolha de η
  set K : ℝ := |A + B + C| + 1 with hK
  have hKpos : 0 < K := by positivity
  set η : ℝ := min 1 (c0 / (2 * K)) with hη
  have hηpos : 0 < η := lt_min one_pos (div_pos hc0 (by positivity))
  have hη1 : η ≤ 1 := min_le_left _ _
  have hηK : η ≤ c0 / (2 * K) := min_le_right _ _
  -- a cota termo a termo
  have hterm : ∀ n : ℕ, vonMangoldt.residueClass a n / (n : ℝ) ^ (1 + η)
      ≤ g1 n + g2 n + (1 / η) * S' n := by
    intro n
    have hR0 := vonMangoldt.residueClass_nonneg a n
    rcases Nat.eq_zero_or_pos n with rfl | hn
    · simp only [vonMangoldt.residueClass_apply_zero, zero_div]
      have := hg1nn 0; have := hg2nn 0; have := hS'nn 0
      positivity
    have hn1 : (1 : ℝ) ≤ n := by exact_mod_cast hn
    have hnpos : (0 : ℝ) < n := by exact_mod_cast hn
    have hpow : (n : ℝ) ≤ (n : ℝ) ^ (1 + η) := by
      conv_lhs => rw [← Real.rpow_one (n : ℝ)]
      exact Real.rpow_le_rpow_of_exponent_le hn1 (by linarith)
    have hle : vonMangoldt.residueClass a n / (n : ℝ) ^ (1 + η)
        ≤ vonMangoldt.residueClass a n / n :=
      div_le_div_of_nonneg_left hR0 hnpos hpow
    have h3 : 0 ≤ (1 / η) * S' n := mul_nonneg (by positivity) (hS'nn n)
    by_cases hnP : n < P
    · have : vonMangoldt.residueClass a n / n ≤ g1 n := by
        simp only [hg1, if_pos hnP]
        exact div_le_div_of_nonneg_right (vonMangoldt.residueClass_le a n) (Nat.cast_nonneg n)
      linarith [hg2nn n]
    · have hPn : P ≤ n := not_lt.mp hnP
      have hg1z : g1 n = 0 := by simp only [hg1, if_neg hnP]
      by_cases hp : n.Prime
      · by_cases hcl : (n : ZMod q) = a
        · -- primo da classe: log n / n^(1+η) ≤ 1/(η n)
          have hR : vonMangoldt.residueClass a n = Real.log n := by
            simp [vonMangoldt.residueClass, hcl, vonMangoldt_apply_prime hp]
          have hS'n : S' n = 1 / n := by
            simp only [hS'def, if_pos hPn, hSdef, if_pos (And.intro hp hcl)]
          have hlog : Real.log n ≤ (n : ℝ) ^ η / η := by
            have h1 : Real.log ((n : ℝ) ^ η) ≤ (n : ℝ) ^ η - 1 :=
              Real.log_le_sub_one_of_pos (Real.rpow_pos_of_pos hnpos η)
            rw [Real.log_rpow hnpos] at h1
            rw [le_div_iff₀ hηpos]
            linarith
          have hsplit : (n : ℝ) ^ (1 + η) = n * (n : ℝ) ^ η := by
            rw [Real.rpow_add hnpos, Real.rpow_one]
          have hnη : 0 < (n : ℝ) ^ η := Real.rpow_pos_of_pos hnpos η
          have : vonMangoldt.residueClass a n / (n : ℝ) ^ (1 + η) ≤ (1 / η) * S' n := by
            rw [hR, hS'n, hsplit, div_le_iff₀ (mul_pos hnpos hnη)]
            calc Real.log n ≤ (n : ℝ) ^ η / η := hlog
              _ = 1 / η * (1 / n) * (n * (n : ℝ) ^ η) := by field_simp
          linarith [hg2nn n]
        · have hR : vonMangoldt.residueClass a n = 0 := by
            simp [vonMangoldt.residueClass, hcl]
          rw [hR, zero_div]
          linarith [hg1nn n, hg2nn n]
      · have : vonMangoldt.residueClass a n / n = g2 n := by simp only [hg2, if_neg hp]
        linarith
  have hfnn : ∀ n : ℕ, 0 ≤ vonMangoldt.residueClass a n / (n : ℝ) ^ (1 + η) := fun n =>
    div_nonneg (vonMangoldt.residueClass_nonneg a n) (Real.rpow_nonneg (Nat.cast_nonneg n) _)
  have hgsum : Summable (fun n => g1 n + g2 n + (1 / η) * S' n) :=
    (hA.add hB).add (hS'sum.mul_left _)
  have hfsum := Summable.of_nonneg_of_le hfnn hterm hgsum
  have hup : ∑' n, vonMangoldt.residueClass a n / (n : ℝ) ^ (1 + η) ≤ A + B + T / η := by
    calc ∑' n, vonMangoldt.residueClass a n / (n : ℝ) ^ (1 + η)
        ≤ ∑' n, (g1 n + g2 n + (1 / η) * S' n) := hfsum.tsum_le_tsum hterm hgsum
      _ = A + B + T / η := by
        rw [(hA.add hB).tsum_add (hS'sum.mul_left _), hA.tsum_add hB, tsum_mul_left]
        ring
  have hlow := hC (x := 1 + η) ⟨by linarith, by linarith⟩
  rw [show (1 + η) - 1 = η by ring] at hlow
  -- c0/η − C ≤ A + B + T/η, com T < c0/2
  have hTlt : T < c0 / 2 := hT ▸ hP
  have key : c0 - C * η ≤ (A + B) * η + T := by
    have h := le_trans hlow hup
    have h' : (c0 / η - C) * η ≤ (A + B + T / η) * η := mul_le_mul_of_nonneg_right h hηpos.le
    have e1 : (c0 / η - C) * η = c0 - C * η := by field_simp
    have e2 : (A + B + T / η) * η = (A + B) * η + T := by field_simp
    linarith
  have hbound : (A + B + C) * η ≤ K * η - η := by
    have := le_abs_self (A + B + C)
    nlinarith
  have hKη : K * η ≤ c0 / 2 := by
    calc K * η ≤ K * (c0 / (2 * K)) := mul_le_mul_of_nonneg_left hηK hKpos.le
      _ = c0 / 2 := by field_simp
  linarith

end Dirichlet

/-! ## 5. A parte de Galois some abaixo de 1 -/

section Galois

variable {N : ℕ} [NeZero N]

/-- O coeficiente de Fourier de Galois do estado no denominador `N`, para um caráter de
    Dirichlet `χ`: `Ĝ(χ) = Σ_{u ∈ (ℤ/N)ˣ} χ(u⁻¹) φ(e(u/N))`. -/
def coefGalois (φ : Monomio → ℂ) (χ : DirichletCharacter ℂ N) : ℂ :=
  ∑ u : (ZMod N)ˣ, χ ((u⁻¹ : (ZMod N)ˣ) : ZMod N) * gM φ (u : ZMod N)

theorem a_torcao (φ : Monomio → ℂ) (χ : DirichletCharacter ℂ N) (w : (ZMod N)ˣ) :
    ∑ u : (ZMod N)ˣ, χ ((u⁻¹ : (ZMod N)ˣ) : ZMod N) * gM φ ((w : ZMod N) * (u : ZMod N))
      = χ (w : ZMod N) * coefGalois φ χ := by
  unfold coefGalois
  rw [← Equiv.sum_comp (Equiv.mulLeft w)
    (fun u : (ZMod N)ˣ => χ ((u⁻¹ : (ZMod N)ˣ) : ZMod N) * gM φ (u : ZMod N)), Finset.mul_sum]
  refine Finset.sum_congr rfl (fun u _ => ?_)
  have h1 : χ ((w⁻¹ : (ZMod N)ˣ) : ZMod N) * χ (w : ZMod N) = 1 := by
    rw [← map_mul, ← Units.val_mul, inv_mul_cancel, Units.val_one, map_one]
  have h2 : ((((Equiv.mulLeft w) u)⁻¹ : (ZMod N)ˣ) : ZMod N)
      = ((u⁻¹ : (ZMod N)ˣ) : ZMod N) * ((w⁻¹ : (ZMod N)ˣ) : ZMod N) := by
    rw [Equiv.coe_mulLeft, mul_inv_rev, Units.val_mul]
  have h3 : (((Equiv.mulLeft w) u : (ZMod N)ˣ) : ZMod N) = (w : ZMod N) * (u : ZMod N) := by
    rw [Equiv.coe_mulLeft, Units.val_mul]
  rw [h2, h3, map_mul]
  linear_combination (-(χ ((u⁻¹ : (ZMod N)ˣ) : ZMod N) * gM φ ((w : ZMod N) * (u : ZMod N)))) * h1

/-- O vácuo torcido no ponto `u/N` é a combinação das translações de Galois. -/
theorem o_vacuo_torcido_em_galois {β : ℝ} {φ : Monomio → ℂ} (hφ : EstadoKMS β φ)
    (F : Finset Nat.Primes) (u : ZMod N) :
    vacuoTorcido β φ F (ponto u)
      = ∑ S ∈ F.powerset, (-1 : ℂ) ^ S.card * ((peso β (nS S) : ℝ) : ℂ)
          * gM φ ((nS S : ZMod N) * u) := by
  unfold vacuoTorcido
  refine Finset.sum_congr rfl (fun S _ => ?_)
  congr 1
  have h := g_de_inteiro hφ (M := N) ((nS S : ℤ) * (u.val : ℤ))
  have hc : (((nS S : ℤ) * (u.val : ℤ) : ℤ) : ZMod N) = (nS S : ZMod N) * u := by
    push_cast
    rw [ZMod.natCast_zmod_val]
  rw [hc] at h
  rw [← h]
  unfold ponto
  congr 2
  push_cast
  ring

/-- ★★★★ A COTA DE GALOIS, para todo β: para primos `F` primos com `N`,
    `‖∏_{p∈F} (1 − χ(p) p^{−β})‖ · ‖Ĝ(χ)‖ ≤ φ(N) ∏_{p∈F} (1 − p^{−β})`. -/
theorem a_cota_de_galois {β : ℝ} {φ : Monomio → ℂ} (hφ : EstadoKMS β φ)
    (χ : DirichletCharacter ℂ N) (F : Finset Nat.Primes) (hF : ∀ p ∈ F, Nat.Coprime p N) :
    ‖∏ p ∈ F, (1 - ((peso β (p : ℕ) : ℝ) : ℂ) * χ (p : ZMod N))‖ * ‖coefGalois φ χ‖
      ≤ N.totient * ∏ p ∈ F, (1 - peso β (p : ℕ)) := by
  have hunit : ∀ S ∈ F.powerset, IsUnit ((nS S : ℕ) : ZMod N) := by
    intro S hS
    rw [ZMod.isUnit_iff_coprime]
    exact Nat.Coprime.prod_left (fun p hp => hF p (Finset.mem_powerset.mp hS hp))
  have hsum : ∑ u : (ZMod N)ˣ, χ ((u⁻¹ : (ZMod N)ˣ) : ZMod N) * vacuoTorcido β φ F (ponto (u : ZMod N))
      = (∏ p ∈ F, (1 - ((peso β (p : ℕ) : ℝ) : ℂ) * χ (p : ZMod N))) * coefGalois φ χ := by
    simp only [o_vacuo_torcido_em_galois hφ, Finset.mul_sum]
    rw [Finset.sum_comm, prod_um_menos, Finset.sum_mul]
    refine Finset.sum_congr rfl (fun S hS => ?_)
    have h := a_torcao φ χ (hunit S hS).unit
    rw [IsUnit.unit_spec] at h
    calc ∑ u : (ZMod N)ˣ, χ ((u⁻¹ : (ZMod N)ˣ) : ZMod N) * ((-1 : ℂ) ^ S.card
          * ((peso β (nS S) : ℝ) : ℂ) * gM φ ((nS S : ZMod N) * (u : ZMod N)))
        = (-1 : ℂ) ^ S.card * ((peso β (nS S) : ℝ) : ℂ)
          * ∑ u : (ZMod N)ˣ, χ ((u⁻¹ : (ZMod N)ˣ) : ZMod N) * gM φ ((nS S : ZMod N) * (u : ZMod N)) := by
          rw [Finset.mul_sum]
          exact Finset.sum_congr rfl (fun u _ => by ring)
      _ = (-1 : ℂ) ^ S.card * ((peso β (nS S) : ℝ) : ℂ) * (χ (nS S : ZMod N) * coefGalois φ χ) := by
          rw [h]
      _ = (-1 : ℂ) ^ S.card * (∏ p ∈ S, ((peso β (p : ℕ) : ℝ) : ℂ) * χ (p : ZMod N))
          * coefGalois φ χ := by
          rw [Finset.prod_mul_distrib, nS, peso_do_produto, Complex.ofReal_prod, Nat.cast_prod,
            map_prod]
          ring
  rw [← norm_mul, ← hsum]
  calc ‖∑ u : (ZMod N)ˣ, χ ((u⁻¹ : (ZMod N)ˣ) : ZMod N) * vacuoTorcido β φ F (ponto (u : ZMod N))‖
      ≤ ∑ u : (ZMod N)ˣ, ‖χ ((u⁻¹ : (ZMod N)ˣ) : ZMod N) * vacuoTorcido β φ F (ponto (u : ZMod N))‖ :=
        norm_sum_le _ _
    _ ≤ ∑ _u : (ZMod N)ˣ, ∏ p ∈ F, (1 - peso β (p : ℕ)) := by
        refine Finset.sum_le_sum (fun u _ => ?_)
        rw [norm_mul]
        calc ‖χ ((u⁻¹ : (ZMod N)ˣ) : ZMod N)‖ * ‖vacuoTorcido β φ F (ponto (u : ZMod N))‖
            ≤ 1 * ∏ p ∈ F, (1 - peso β (p : ℕ)) :=
              mul_le_mul (χ.norm_le_one _) (a_cota_do_vacuo_torcido hφ F _) (norm_nonneg _)
                zero_le_one
          _ = ∏ p ∈ F, (1 - peso β (p : ℕ)) := one_mul _
    _ = N.totient * ∏ p ∈ F, (1 - peso β (p : ℕ)) := by
        rw [Finset.sum_const, Finset.card_univ, ZMod.card_units_eq_totient, nsmul_eq_mul]

end Galois

/-! ## 6. Abaixo de 1 a parte de Galois some, e a hipótese ergódica é teorema -/

/-- Uma desigualdade de um fator: `(1 − t)(1 + c t) ≤ ‖1 − ζ t‖` com `c = 1 − Re ζ`,
    `0 ≤ t ≤ 1`, `‖ζ‖ ≤ 1`. -/
theorem um_fator {ζ : ℂ} (hζ : ‖ζ‖ ≤ 1) {t : ℝ} (ht0 : 0 ≤ t) :
    (1 - t) * (1 + (1 - ζ.re) * t) ≤ ‖1 - (t : ℂ) * ζ‖ := by
  have hre : ζ.re ≤ 1 := (Complex.re_le_norm ζ).trans hζ
  have h1 : 1 - t * ζ.re ≤ ‖1 - (t : ℂ) * ζ‖ := by
    have := Complex.re_le_norm (1 - (t : ℂ) * ζ)
    simpa [Complex.sub_re, Complex.mul_re] using this
  have hc : 0 ≤ 1 - ζ.re := by linarith
  nlinarith [mul_nonneg hc (mul_nonneg ht0 ht0)]

/-- `∏ (1 + c t_p) ≥ 1 + c Σ t_p`. -/
theorem prod_um_mais_ge {ι : Type*} (F : Finset ι) (x : ι → ℝ) (hx : ∀ i ∈ F, 0 ≤ x i) :
    1 + ∑ i ∈ F, x i ≤ ∏ i ∈ F, (1 + x i) := by
  classical
  induction F using Finset.induction_on with
  | empty => simp
  | insert a F ha ih =>
    rw [Finset.sum_insert ha, Finset.prod_insert ha]
    have hF := ih (fun i hi => hx i (Finset.mem_insert_of_mem hi))
    have hxa := hx a (Finset.mem_insert_self a F)
    have hS : 0 ≤ ∑ i ∈ F, x i := Finset.sum_nonneg (fun i hi => hx i (Finset.mem_insert_of_mem hi))
    nlinarith

theorem peso_ge_inv {β : ℝ} (hβ1 : β ≤ 1) (p : Nat.Primes) :
    1 / ((p : ℕ) : ℝ) ≤ peso β (p : ℕ) := by
  have hp1 : (1 : ℝ) ≤ ((p : ℕ) : ℝ) := by exact_mod_cast p.prop.one_lt.le
  have h : ((p : ℕ) : ℝ) ^ (-1 : ℝ) ≤ ((p : ℕ) : ℝ) ^ (-β) :=
    Real.rpow_le_rpow_of_exponent_le hp1 (by linarith)
  rw [Real.rpow_neg_one] at h
  rw [one_div]
  exact h

theorem peso_lt_um {β : ℝ} (hβ : 0 < β) (p : Nat.Primes) : peso β (p : ℕ) < 1 := by
  have hp1 : (1 : ℝ) < ((p : ℕ) : ℝ) := by exact_mod_cast p.prop.one_lt
  exact Real.rpow_lt_one_of_one_lt_of_neg hp1 (by linarith)

section Final

variable {N : ℕ} [NeZero N]

/-- Os primos da classe `a` (mod `N`), com `a` invertível, têm `Σ p^{−β}` ilimitada para
    `β ≤ 1`. -/
theorem a_classe_e_ilimitada {β : ℝ} (hβ1 : β ≤ 1) {a : ZMod N} (ha : IsUnit a) (K : ℝ) :
    ∃ F : Finset Nat.Primes, (∀ p ∈ F, ((p : ℕ) : ZMod N) = a) ∧ K < ∑ p ∈ F, peso β (p : ℕ) := by
  set h : Nat.Primes → ℝ := fun p => if ((p : ℕ) : ZMod N) = a then 1 / ((p : ℕ) : ℝ) else 0
  have hns : ¬ Summable h := by
    intro hs
    apply os_primos_da_classe_divergem ha
    have hinj : Function.Injective (Subtype.val : Nat.Primes → ℕ) := Subtype.val_injective
    refine (hinj.summable_iff (fun n hn => ?_)).mp ?_
    · have hnp : ¬ n.Prime := fun hp => hn ⟨⟨n, hp⟩, rfl⟩
      simp [hnp]
    · refine hs.congr (fun p => ?_)
      simp only [Function.comp, h, p.prop, true_and]
  have hnn : ∀ p, 0 ≤ h p := fun p => by simp only [h]; split_ifs <;> positivity
  obtain ⟨F0, hF0⟩ : ∃ F0 : Finset Nat.Primes, K < ∑ p ∈ F0, h p := by
    by_contra hcon
    push Not at hcon
    exact hns (summable_of_sum_le hnn hcon)
  refine ⟨F0.filter (fun p : Nat.Primes => ((p : ℕ) : ZMod N) = a), fun p hp => (Finset.mem_filter.mp hp).2, ?_⟩
  calc K < ∑ p ∈ F0, h p := hF0
    _ = ∑ p ∈ F0.filter (fun p : Nat.Primes => ((p : ℕ) : ZMod N) = a), 1 / ((p : ℕ) : ℝ) := by
        rw [Finset.sum_filter]
    _ ≤ ∑ p ∈ F0.filter (fun p : Nat.Primes => ((p : ℕ) : ZMod N) = a), peso β (p : ℕ) :=
        Finset.sum_le_sum (fun p _ => peso_ge_inv hβ1 p)

/-- ★★★★ A PARTE DE GALOIS SOME ABAIXO DE 1: para `0 < β ≤ 1` e todo caráter de Dirichlet
    `χ ≠ 1`, `Ĝ(χ) = 0`. -/
theorem a_parte_de_galois_some {β : ℝ} (hβ : 0 < β) (hβ1 : β ≤ 1) {φ : Monomio → ℂ}
    (hφ : EstadoKMS β φ) (χ : DirichletCharacter ℂ N) (hχ : χ ≠ 1) : coefGalois φ χ = 0 := by
  obtain ⟨a, ha⟩ := MulChar.ne_one_iff.mp hχ
  set ζ := χ (a : ZMod N) with hζdef
  have hζ : ‖ζ‖ ≤ 1 := χ.norm_le_one _
  set c := 1 - ζ.re with hcdef
  have hc : 0 < c := by
    have hre : ζ.re ≤ 1 := (Complex.re_le_norm ζ).trans hζ
    rcases hre.lt_or_eq with h | h
    · linarith
    · exfalso
      apply ha
      have hn2 : ‖ζ‖ ^ 2 = ζ.re ^ 2 + ζ.im ^ 2 := by
        rw [Complex.sq_norm, Complex.normSq_apply]; ring
      have him : ζ.im = 0 := by
        have : ‖ζ‖ ^ 2 ≤ 1 := by
          have := norm_nonneg ζ
          nlinarith
        nlinarith
      exact Complex.ext (by simpa using h) (by simpa using him)
  by_contra hG
  have hGpos : 0 < ‖coefGalois φ χ‖ := norm_pos_iff.mpr hG
  obtain ⟨F, hFa, hFK⟩ := a_classe_e_ilimitada (N := N) hβ1 a.isUnit
    ((N.totient : ℝ) / (‖coefGalois φ χ‖ * c))
  have hcop : ∀ p ∈ F, Nat.Coprime p N := by
    intro p hp
    rw [← ZMod.isUnit_iff_coprime, hFa p hp]
    exact a.isUnit
  have hbound := a_cota_de_galois hφ χ F hcop
  have hχp : ∀ p ∈ F, χ ((p : ℕ) : ZMod N) = ζ := fun p hp => by rw [hFa p hp]
  have hV : 0 < ∏ p ∈ F, (1 - peso β (p : ℕ)) :=
    Finset.prod_pos (fun p _ => by linarith [peso_lt_um hβ p])
  -- ∏(1 − t)·∏(1 + c t) ≤ ‖∏(1 − χ(p) t)‖
  have hlow : (∏ p ∈ F, (1 - peso β (p : ℕ))) * ∏ p ∈ F, (1 + c * peso β (p : ℕ))
      ≤ ‖∏ p ∈ F, (1 - ((peso β (p : ℕ) : ℝ) : ℂ) * χ (p : ZMod N))‖ := by
    rw [← Finset.prod_mul_distrib, Complex.norm_prod]
    refine Finset.prod_le_prod (fun p _ => ?_) (fun p hp => ?_)
    · have := peso_lt_um hβ p
      have := peso_nonneg β (p : ℕ)
      have : 0 ≤ 1 + c * peso β (p : ℕ) := by positivity
      nlinarith
    · rw [hχp p hp]
      exact um_fator hζ (peso_nonneg β _)
  have hprod := prod_um_mais_ge F (fun p => c * peso β (p : ℕ))
    (fun p _ => mul_nonneg hc.le (peso_nonneg β _))
  rw [← Finset.mul_sum] at hprod
  -- ‖Ĝ‖ · ∏(1 + c t) ≤ φ(N)
  have hkey : ‖coefGalois φ χ‖ * ∏ p ∈ F, (1 + c * peso β (p : ℕ)) ≤ N.totient := by
    have h1 : (∏ p ∈ F, (1 - peso β (p : ℕ))) * (‖coefGalois φ χ‖
        * ∏ p ∈ F, (1 + c * peso β (p : ℕ)))
        ≤ (∏ p ∈ F, (1 - peso β (p : ℕ))) * N.totient := by
      calc (∏ p ∈ F, (1 - peso β (p : ℕ))) * (‖coefGalois φ χ‖
            * ∏ p ∈ F, (1 + c * peso β (p : ℕ)))
          = ((∏ p ∈ F, (1 - peso β (p : ℕ))) * ∏ p ∈ F, (1 + c * peso β (p : ℕ)))
            * ‖coefGalois φ χ‖ := by ring
        _ ≤ ‖∏ p ∈ F, (1 - ((peso β (p : ℕ) : ℝ) : ℂ) * χ (p : ZMod N))‖
            * ‖coefGalois φ χ‖ := mul_le_mul_of_nonneg_right hlow (norm_nonneg _)
        _ ≤ N.totient * ∏ p ∈ F, (1 - peso β (p : ℕ)) := hbound
        _ = (∏ p ∈ F, (1 - peso β (p : ℕ))) * N.totient := mul_comm _ _
    exact le_of_mul_le_mul_left h1 hV
  have hgt : (N.totient : ℝ) < ‖coefGalois φ χ‖ * ∏ p ∈ F, (1 + c * peso β (p : ℕ)) := by
    have hcG : 0 < ‖coefGalois φ χ‖ * c := mul_pos hGpos hc
    have h2 : (N.totient : ℝ) < ‖coefGalois φ χ‖ * c * ∑ p ∈ F, peso β (p : ℕ) := by
      rw [div_lt_iff₀' hcG] at hFK
      exact hFK
    have h3 : ‖coefGalois φ χ‖ * c * ∑ p ∈ F, peso β (p : ℕ)
        ≤ ‖coefGalois φ χ‖ * (1 + c * ∑ p ∈ F, peso β (p : ℕ)) := by nlinarith
    calc (N.totient : ℝ) < ‖coefGalois φ χ‖ * (1 + c * ∑ p ∈ F, peso β (p : ℕ)) := by linarith
      _ ≤ ‖coefGalois φ χ‖ * ∏ p ∈ F, (1 + c * peso β (p : ℕ)) :=
          mul_le_mul_of_nonneg_left hprod (norm_nonneg _)
  linarith

/-- ★★★★ O ESTADO É CONSTANTE NAS CLASSES INVERTÍVEIS: para `0 < β ≤ 1`,
    `φ(e(u/N)) = φ(e(1/N))` para toda unidade `u` de `ℤ/N`. -/
theorem constante_nas_unidades {β : ℝ} (hβ : 0 < β) (hβ1 : β ≤ 1) {φ : Monomio → ℂ}
    (hφ : EstadoKMS β φ) (u : (ZMod N)ˣ) : gM φ (u : ZMod N) = gM φ (1 : ZMod N) := by
  have key : ∀ v : (ZMod N)ˣ, (N.totient : ℂ) * gM φ (v : ZMod N) = coefGalois φ (1 : DirichletCharacter ℂ N) := by
    intro v
    have h1 : ∑ χ : DirichletCharacter ℂ N, χ (v : ZMod N) * coefGalois φ χ = coefGalois φ (1 : DirichletCharacter ℂ N) := by
      rw [Finset.sum_eq_single (1 : DirichletCharacter ℂ N)]
      · rw [MulChar.one_apply_coe, one_mul]
      · intro χ _ hχ
        rw [a_parte_de_galois_some hβ hβ1 hφ χ hχ, mul_zero]
      · intro h
        exact absurd (Finset.mem_univ _) h
    rw [← h1]
    unfold coefGalois
    simp only [Finset.mul_sum]
    rw [Finset.sum_comm]
    have h2 : ∀ w : (ZMod N)ˣ, ∑ χ : DirichletCharacter ℂ N,
        χ (v : ZMod N) * (χ ((w⁻¹ : (ZMod N)ˣ) : ZMod N) * gM φ (w : ZMod N))
        = (if (w : ZMod N) = (v : ZMod N) then (N.totient : ℂ) else 0) * gM φ (w : ZMod N) := by
      intro w
      rw [← DirichletCharacter.sum_char_inv_mul_char_eq ℂ w.isUnit (v : ZMod N), Finset.sum_mul]
      refine Finset.sum_congr rfl (fun χ _ => ?_)
      rw [ZMod.inv_coe_unit]
      ring
    simp only [h2]
    rw [Finset.sum_eq_single v]
    · rw [if_pos rfl]
    · intro w _ hw
      rw [if_neg (fun h => hw (Units.ext h)), zero_mul]
    · intro h
      exact absurd (Finset.mem_univ _) h
  have hT : (N.totient : ℂ) ≠ 0 :=
    Nat.cast_ne_zero.mpr (Nat.totient_pos.mpr (Nat.pos_of_neZero N)).ne'
  have hu := key u
  have h1 := key 1
  rw [Units.val_one] at h1
  exact mul_left_cancel₀ hT (hu.trans h1.symm)

end Final

/-- ★★★★★ A HIPÓTESE ERGÓDICA É TEOREMA ABAIXO DE 1: para `0 < β ≤ 1`, todo estado KMS_β de
    Bost–Connes é Galois-invariante: `HipoteseErgodica β` de `AParedeAbaixoDeUmDeBostConnes`. -/
theorem a_hipotese_ergodica_vale_abaixo_de_um {β : ℝ} (hβ : 0 < β) (hβ1 : β ≤ 1) :
    HipoteseErgodica β := by
  intro φ hφ r s hrs
  have key : ∀ q : ℚ, φ (car q) = φ (car ((1 : ℚ) / q.den)) := by
    intro q
    haveI : NeZero q.den := ⟨q.den_pos.ne'⟩
    have hq : φ (car q) = gM φ ((q.num : ℤ) : ZMod q.den) := by
      rw [← g_de_inteiro hφ, Rat.num_div_den]
    have h1 : φ (car ((1 : ℚ) / q.den)) = gM φ (1 : ZMod q.den) := by
      have := g_de_inteiro hφ (M := q.den) 1
      rw [Int.cast_one, Int.cast_one] at this
      exact this
    have hunit : IsUnit ((q.num : ℤ) : ZMod q.den) := by
      have hc : IsUnit ((q.num.natAbs : ℕ) : ZMod q.den) :=
        (ZMod.isUnit_iff_coprime _ _).mpr q.reduced
      rcases Int.natAbs_eq q.num with h | h
      · rw [h, Int.cast_natCast]; exact hc
      · rw [h, Int.cast_neg, Int.cast_natCast]; exact hc.neg
    rw [hq, h1, ← hunit.unit_spec, constante_nas_unidades hβ hβ1 hφ]
  show φ (car r) = φ (car s)
  rw [key r, key s, hrs]

/-- ★★★★★ O ESTADO KMS_β É ÚNICO ABAIXO DE 1 [KNOWN: Bost–Connes, 1995]: para `0 < β ≤ 1`, dois
    estados KMS_β coincidem em todo monômio de índices positivos. -/
theorem o_estado_kms_e_unico_abaixo_de_um {β : ℝ} (hβ : 0 < β) (hβ1 : β ≤ 1)
    {φ ψ : Monomio → ℂ} (hφ : EstadoKMS β φ) (hψ : EstadoKMS β ψ) {x : Monomio}
    (hm : 0 < x.m) (hn : 0 < x.n) : φ x = ψ x :=
  a_unicidade_dada_a_ergodicidade (a_hipotese_ergodica_vale_abaixo_de_um hβ hβ1) hφ hψ hm hn

/-- ★★★★★ A TRANSIÇÃO DE FASE DE BOST–CONNES NA ERGODICIDADE: para `β > 0`, todo estado KMS_β
    é Galois-invariante se e somente se `β ≤ 1`. -/
theorem a_ergodicidade_vale_exatamente_ate_um {β : ℝ} (hβ : 0 < β) :
    HipoteseErgodica β ↔ β ≤ 1 := by
  constructor
  · intro H
    by_contra h
    exact a_ergodicidade_falha_acima_de_um (not_le.mp h) H
  · exact a_hipotese_ergodica_vale_abaixo_de_um hβ

end

end TGLExt.AErgodicidadeDeBostConnes
