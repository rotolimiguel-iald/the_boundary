import TGLExt.AFronteiraEAEsferaDeBloch
import TGLExt.ATorcaoNaLuz

set_option autoImplicit false
set_option linter.unusedSectionVars false

/-!
# Fora do qubit, o papel da esfera é do spin, e a torção morde o spin (v421, candidato, 30/12/2026)

Fala do operador (30/12/2026): «O papel da esfera é do spin (da torção)», em resposta à parede
`fora_do_qubit_a_borda_nao_e_so_de_nomes` de `AFronteiraEAEsferaDeBloch`.

**Teoremas.**

1. ★★★★ A casca dos Nomes em `n` níveis: `o_nome_tem_pureza_um` (`‖|v⟩⟨v|‖² = 1`, Hilbert–Schmidt);
   `a_distancia_ao_um_absoluto` (`‖ρ − 1/n‖² = ‖ρ‖² − 1/n` para traço 1); `os_nomes_estao_na_casca`
   (todo Nome a distância `√(1 − 1/n)` do Um absoluto); `o_um_absoluto_e_o_minimo_da_pureza`;
   `no_qubit_a_casca_e_a_esfera` (`‖ρ(r)‖² = (1 + |r|²)/2`).
2. ★★★★ A esfera do spin: `coerente N v` (spin `j = N/2` em `N + 1` níveis,
   `c_k = √C(N,k)·a^{N−k}·b^k`). `o_produto_dos_coerentes` (`⟨c(v), c(w)⟩ = ⟨v, w⟩^N`);
   `o_coerente_e_nome`; `a_esfera_mora_no_spin` (`|⟨c(v), c(w)⟩|² = ((1 + r·r′)/2)^N`: a geometria
   da esfera de Bloch elevada a `2j`); `a_fase_nao_muda_o_nome_do_spin`; `o_giro_e_o_peso` (girar
   a esfera por `θ` dá ao nível `k` a fase `e^{iθm}`, `m = j − k`);
   `os_polos_sao_os_pesos_extremos`.
3. ★★★★ A torção (selado `ATorcaoNaLuz`): `a_torcao_nao_morde_o_spin_sozinho`,
   `a_torcao_morde_o_par` (`x^a(A·S) − S^a(A·x)`), `no_repouso_a_torcao_tracial_e_radial` (com `A`
   temporal e observador parado, a mordida é `−A₀·S`: muda o raio do spin, não a direção).

**Paredes, em teorema.**

* ★★★★ `na_casca_de_tres_ha_o_que_nao_e_estado`: `diag(−⅓, ⅔, ⅔)` tem traço 1 e está na casca,
  mas lê `−⅓` no primeiro nível: a casca não é toda de estados.
* ★★★★ `na_borda_de_tres_ha_o_que_nao_e_nome`: `diag(½, ½, 0)` tem pureza `½`, nunca é Nome.
* ★★★★ `o_nivel_do_meio_nao_e_spin`: em três níveis (spin 1), o nível `m = 0` é Nome e não é
  ponto da esfera do spin: a esfera do spin é parte dos Nomes, não todos.

`AFronteira` segue [OPEN] e não se move com este módulo.
-/

namespace TGLExt.OSpinEAEsferaForaDoQubit

open ComplexConjugate
open TGLExt.AFaseEOEstadoFundamental (projetor projetor_apply fase fase_add)
open TGLExt.OUmAbsolutoEONome (leitura leitura_um amplitude)
open TGLExt.AFronteiraEAEsferaDeBloch (bx bY bz estado)

/-! ## 1. A casca dos Nomes em `n` níveis -/

section Casca

variable {n : Type*} [Fintype n] [DecidableEq n]

/-- O quadrado de Hilbert–Schmidt `Σᵢⱼ |Aᵢⱼ|²` (a pureza, para `A` hermitiana). -/
noncomputable def hs (A : Matrix n n ℂ) : ℝ := ∑ i, ∑ j, Complex.normSq (A i j)

theorem norma_do_nome (v : n → ℂ) (hv : leitura v 1 = 1) : ∑ i, Complex.normSq (v i) = 1 := by
  rw [leitura_um] at hv
  have h : ((∑ i, Complex.normSq (v i) : ℝ) : ℂ) = 1 := by
    push_cast
    rw [← hv]
    exact Finset.sum_congr rfl fun i _ => Complex.normSq_eq_conj_mul_self
  exact_mod_cast h

/-- ★★★★ O NOME TEM PUREZA UM: `‖|v⟩⟨v|‖² = 1`. -/
theorem o_nome_tem_pureza_um (v : n → ℂ) (hv : leitura v 1 = 1) : hs (projetor v) = 1 := by
  unfold hs
  simp only [projetor_apply, Complex.normSq_mul, Complex.normSq_conj]
  rw [← Finset.sum_mul_sum, norma_do_nome v hv, one_mul]

theorem o_traco_do_nome (v : n → ℂ) (hv : leitura v 1 = 1) : (projetor v).trace.re = 1 := by
  simp only [Matrix.trace, Matrix.diag, projetor_apply, Complex.re_sum, Complex.mul_conj,
    Complex.ofReal_re]
  exact norma_do_nome v hv

/-- ★★★★ A DISTÂNCIA AO UM ABSOLUTO: para traço (real) 1, `‖ρ − (1/n)·1‖² = ‖ρ‖² − 1/n`. -/
theorem a_distancia_ao_um_absoluto [Nonempty n] (A : Matrix n n ℂ) (hA : A.trace.re = 1) :
    hs (A - ((1 / (Fintype.card n : ℝ) : ℝ) : ℂ) • (1 : Matrix n n ℂ)) =
      hs A - 1 / (Fintype.card n : ℝ) := by
  set c : ℝ := 1 / (Fintype.card n : ℝ) with hc
  have hN : (Fintype.card n : ℝ) ≠ 0 := by exact_mod_cast Fintype.card_ne_zero
  have key : ∀ i j, Complex.normSq ((A - (c : ℂ) • (1 : Matrix n n ℂ)) i j) =
      Complex.normSq (A i j) - if i = j then 2 * c * (A i j).re - c ^ 2 else 0 := by
    intro i j
    by_cases h : i = j
    · subst h
      simp only [Matrix.sub_apply, Matrix.smul_apply, Matrix.one_apply_eq, smul_eq_mul, mul_one,
        Complex.normSq_apply, Complex.sub_re, Complex.sub_im, Complex.ofReal_re,
        Complex.ofReal_im, if_true]
      ring
    · simp [Matrix.sub_apply, Matrix.one_apply_ne h, h]
  have htr : ∑ i, (A i i).re = 1 := by rw [← hA, Matrix.trace, Complex.re_sum]; rfl
  unfold hs
  simp_rw [key, Finset.sum_sub_distrib, Finset.sum_ite_eq, Finset.mem_univ, if_true]
  rw [Finset.sum_sub_distrib, ← Finset.mul_sum, htr, Finset.sum_const, Finset.card_univ,
    nsmul_eq_mul, hc]
  field_simp
  ring

/-- ★★★★ OS NOMES ESTÃO NA CASCA: todo Nome está a distância² `1 − 1/n` do Um absoluto. -/
theorem os_nomes_estao_na_casca [Nonempty n] (v : n → ℂ) (hv : leitura v 1 = 1) :
    hs (projetor v - ((1 / (Fintype.card n : ℝ) : ℝ) : ℂ) • (1 : Matrix n n ℂ)) =
      1 - 1 / (Fintype.card n : ℝ) := by
  rw [a_distancia_ao_um_absoluto _ (o_traco_do_nome v hv), o_nome_tem_pureza_um v hv]

theorem hs_eq_zero (B : Matrix n n ℂ) : hs B = 0 ↔ B = 0 := by
  unfold hs
  rw [Finset.sum_eq_zero_iff_of_nonneg fun i _ =>
    Finset.sum_nonneg fun j _ => Complex.normSq_nonneg _]
  constructor
  · intro h
    ext i j
    have hi := h i (Finset.mem_univ _)
    rw [Finset.sum_eq_zero_iff_of_nonneg fun j _ => Complex.normSq_nonneg _] at hi
    exact Complex.normSq_eq_zero.mp (hi j (Finset.mem_univ _))
  · rintro rfl i _
    simp

/-- ★★★★ O UM ABSOLUTO É O MÍNIMO DA PUREZA: `‖ρ‖² ≥ 1/n`, e só `(1/n)·1` a atinge. -/
theorem o_um_absoluto_e_o_minimo_da_pureza [Nonempty n] (A : Matrix n n ℂ) (hA : A.trace.re = 1) :
    1 / (Fintype.card n : ℝ) ≤ hs A ∧
    (hs A = 1 / (Fintype.card n : ℝ) ↔
      A = ((1 / (Fintype.card n : ℝ) : ℝ) : ℂ) • (1 : Matrix n n ℂ)) := by
  have hd := a_distancia_ao_um_absoluto A hA
  have h0 : 0 ≤ hs (A - ((1 / (Fintype.card n : ℝ) : ℝ) : ℂ) • (1 : Matrix n n ℂ)) :=
    Finset.sum_nonneg fun i _ => Finset.sum_nonneg fun j _ => Complex.normSq_nonneg _
  refine ⟨by linarith, ?_⟩
  rw [← sub_eq_zero (a := A), ← hs_eq_zero, hd, sub_eq_zero]

end Casca

/-- ★★★★ NO QUBIT A CASCA É A ESFERA: `‖ρ(r)‖² = (1 + |r|²)/2`. -/
theorem no_qubit_a_casca_e_a_esfera (x y z : ℝ) :
    hs (estado x y z) = (1 + (x ^ 2 + y ^ 2 + z ^ 2)) / 2 := by
  simp only [hs, Fin.sum_univ_two, estado, Matrix.of_apply, Matrix.cons_val', Matrix.cons_val_zero,
    Matrix.cons_val_one, Matrix.empty_val', Matrix.cons_val_fin_one,
    Complex.normSq_apply, Complex.ofReal_re, Complex.ofReal_im, Complex.div_re, Complex.div_im,
    Complex.add_re, Complex.add_im, Complex.sub_re, Complex.sub_im, Complex.mul_re,
    Complex.mul_im, Complex.I_re, Complex.I_im]
  norm_num
  ring

/-! ## 2. As paredes em três níveis -/

/-- PAREDE. NA CASCA DE TRÊS HÁ O QUE NÃO É ESTADO: `diag(−⅓, ⅔, ⅔)` tem traço 1, está a
distância² `⅔ = 1 − ⅓` do Um absoluto, e lê `−⅓` no primeiro nível. -/
theorem na_casca_de_tres_ha_o_que_nao_e_estado :
    (Matrix.diagonal ![((-1 / 3 : ℝ) : ℂ), ((2 / 3 : ℝ) : ℂ), ((2 / 3 : ℝ) : ℂ)]).trace.re = 1 ∧
    hs (Matrix.diagonal ![((-1 / 3 : ℝ) : ℂ), ((2 / 3 : ℝ) : ℂ), ((2 / 3 : ℝ) : ℂ)] -
      ((1 / (Fintype.card (Fin 3) : ℝ) : ℝ) : ℂ) • (1 : Matrix (Fin 3) (Fin 3) ℂ)) =
        1 - 1 / (Fintype.card (Fin 3) : ℝ) ∧
    leitura ![1, 0, 0]
      (Matrix.diagonal ![((-1 / 3 : ℝ) : ℂ), ((2 / 3 : ℝ) : ℂ), ((2 / 3 : ℝ) : ℂ)]) =
        ((-1 / 3 : ℝ) : ℂ) := by
  have htr : (Matrix.diagonal
      ![((-1 / 3 : ℝ) : ℂ), ((2 / 3 : ℝ) : ℂ), ((2 / 3 : ℝ) : ℂ)]).trace.re = 1 := by
    simp [Matrix.trace, Fin.sum_univ_three]
    norm_num
  refine ⟨htr, ?_, ?_⟩
  · rw [a_distancia_ao_um_absoluto _ htr]
    simp [hs, Fin.sum_univ_three, Matrix.diagonal_apply, Complex.normSq_apply]
    norm_num
  · simp [leitura, Fin.sum_univ_three, Matrix.diagonal_apply]

/-- PAREDE. NA BORDA DE TRÊS HÁ O QUE NÃO É NOME: `diag(½, ½, 0)` tem determinante 0 e pureza `½`;
nenhum Nome é ele. -/
theorem na_borda_de_tres_ha_o_que_nao_e_nome :
    (Matrix.diagonal ![((1 / 2 : ℝ) : ℂ), ((1 / 2 : ℝ) : ℂ), 0]).det = 0 ∧
    hs (Matrix.diagonal ![((1 / 2 : ℝ) : ℂ), ((1 / 2 : ℝ) : ℂ), 0]) = 1 / 2 ∧
    ∀ v : Fin 3 → ℂ, leitura v 1 = 1 →
      projetor v ≠ Matrix.diagonal ![((1 / 2 : ℝ) : ℂ), ((1 / 2 : ℝ) : ℂ), 0] := by
  have hh : hs (Matrix.diagonal ![((1 / 2 : ℝ) : ℂ), ((1 / 2 : ℝ) : ℂ), 0]) = 1 / 2 := by
    simp [hs, Fin.sum_univ_three, Matrix.diagonal_apply, Complex.normSq_apply]
    norm_num
  refine ⟨by simp [Matrix.det_diagonal, Fin.prod_univ_three], hh, fun v hv he => ?_⟩
  have := o_nome_tem_pureza_um v hv
  rw [he, hh] at this
  norm_num at this

/-! ## 3. A esfera do spin -/

/-- O estado coerente de spin `j = N/2` em `N + 1` níveis: `c_k = √C(N,k)·a^{N−k}·b^k`. -/
noncomputable def coerente (N : ℕ) (v : Fin 2 → ℂ) : Fin (N + 1) → ℂ :=
  fun k => (Real.sqrt (N.choose k) : ℂ) * v 0 ^ (N - (k : ℕ)) * v 1 ^ (k : ℕ)

/-- ★★★★ O PRODUTO DOS COERENTES: `⟨c(v), c(w)⟩ = ⟨v, w⟩^N`. -/
theorem o_produto_dos_coerentes (N : ℕ) (v w : Fin 2 → ℂ) :
    amplitude (coerente N v) (coerente N w) = amplitude v w ^ N := by
  unfold amplitude coerente
  rw [Fin.sum_univ_two, add_comm (conj (v 0) * w 0), add_pow, Finset.sum_range]
  refine Finset.sum_congr rfl fun k _ => ?_
  have hs : ((Real.sqrt (N.choose k) : ℝ) : ℂ) * ((Real.sqrt (N.choose k) : ℝ) : ℂ) =
      ((N.choose k : ℕ) : ℂ) := by
    rw [← Complex.ofReal_mul, Real.mul_self_sqrt (Nat.cast_nonneg _)]
    push_cast
    rfl
  simp only [map_mul, map_pow, Complex.conj_ofReal]
  linear_combination (conj (v 0) ^ (N - (k : ℕ)) * conj (v 1) ^ (k : ℕ) * w 0 ^ (N - (k : ℕ)) *
    w 1 ^ (k : ℕ)) * hs

/-- ★★★★ O COERENTE É NOME. -/
theorem o_coerente_e_nome (N : ℕ) (v : Fin 2 → ℂ) (hv : amplitude v v = 1) :
    amplitude (coerente N v) (coerente N v) = 1 := by
  rw [o_produto_dos_coerentes, hv, one_pow]

theorem quadrado_da_amplitude (v w : Fin 2 → ℂ) :
    Complex.normSq (amplitude v w) =
      ((Complex.normSq (v 0) + Complex.normSq (v 1)) * (Complex.normSq (w 0) + Complex.normSq (w 1))
        + (bx v * bx w + bY v * bY w + bz v * bz w)) / 2 := by
  simp only [amplitude, Fin.sum_univ_two, bx, bY, bz, Complex.normSq_apply, Complex.mul_re,
    Complex.mul_im, Complex.add_re, Complex.add_im, Complex.conj_re, Complex.conj_im]
  ring

/-- ★★★★ A ESFERA MORA NO SPIN: para `v, w` unitários de `ℂ²`,
`|⟨c(v), c(w)⟩|² = ((1 + r·r′)/2)^N`: a geometria da esfera de Bloch elevada a `2j = N`. -/
theorem a_esfera_mora_no_spin (N : ℕ) (v w : Fin 2 → ℂ)
    (hv : Complex.normSq (v 0) + Complex.normSq (v 1) = 1)
    (hw : Complex.normSq (w 0) + Complex.normSq (w 1) = 1) :
    Complex.normSq (amplitude (coerente N v) (coerente N w)) =
      ((1 + (bx v * bx w + bY v * bY w + bz v * bz w)) / 2) ^ N := by
  rw [o_produto_dos_coerentes, map_pow, quadrado_da_amplitude, hv, hw, one_mul]

/-- ★★★★ A FASE NÃO MUDA O NOME DO SPIN: com `c·c̄ = 1`, `c(c·v)` e `c(v)` dão o mesmo Nome. -/
theorem a_fase_nao_muda_o_nome_do_spin (N : ℕ) (v : Fin 2 → ℂ) (c : ℂ) (hc : c * conj c = 1) :
    projetor (coerente N (c • v)) = projetor (coerente N v) := by
  have hk : ∀ k : Fin (N + 1), coerente N (c • v) k = c ^ N * coerente N v k := by
    intro k
    have hle : (k : ℕ) ≤ N := Nat.lt_succ_iff.mp k.isLt
    simp only [coerente, Pi.smul_apply, smul_eq_mul, mul_pow]
    rw [show c ^ N = c ^ (N - (k : ℕ)) * c ^ (k : ℕ) by rw [← pow_add, Nat.sub_add_cancel hle]]
    ring
  ext i j
  simp only [projetor_apply, hk, map_mul, map_pow]
  rw [show c ^ N * coerente N v i * (conj c ^ N * conj (coerente N v j)) =
    (c * conj c) ^ N * (coerente N v i * conj (coerente N v j)) by ring, hc, one_pow, one_mul]

/-- O giro da esfera por `θ` em torno do eixo dos polos. -/
noncomputable def giro (θ : ℝ) (v : Fin 2 → ℂ) : Fin 2 → ℂ :=
  ![fase (θ / 2) * v 0, fase (-(θ / 2)) * v 1]

/-- O peso do nível `k` no spin `j = N/2`: `m = j − k`. -/
noncomputable def peso (N : ℕ) (k : ℕ) : ℝ := (N : ℝ) / 2 - k

theorem fase_pow (x : ℝ) (m : ℕ) : fase x ^ m = fase (m * x) := by
  unfold fase
  rw [← Complex.exp_nat_mul]
  push_cast
  ring_nf

/-- ★★★★ O GIRO É O PESO: girar a esfera por `θ` dá ao nível `k` a fase `e^{iθm}`, `m = j − k`. -/
theorem o_giro_e_o_peso (N : ℕ) (θ : ℝ) (v : Fin 2 → ℂ) (k : Fin (N + 1)) :
    coerente N (giro θ v) k = fase (θ * peso N k) * coerente N v k := by
  have hle : (k : ℕ) ≤ N := Nat.lt_succ_iff.mp k.isLt
  simp only [coerente, giro, Matrix.cons_val_zero, Matrix.cons_val_one, mul_pow, fase_pow]
  have hf : fase (θ * peso N k) =
      fase (((N - (k : ℕ) : ℕ) : ℝ) * (θ / 2)) * fase (((k : ℕ) : ℝ) * -(θ / 2)) := by
    rw [← fase_add, peso, Nat.cast_sub hle]
    congr 1
    ring
  rw [hf]
  ring

/-- ★★★★ OS POLOS SÃO OS PESOS EXTREMOS: o polo norte `(1, 0)` vai no nível de peso `+j`, o polo
sul `(0, 1)` no de peso `−j`. -/
theorem os_polos_sao_os_pesos_extremos (N : ℕ) :
    coerente N ![1, 0] = Pi.single 0 1 ∧ coerente N ![0, 1] = Pi.single (Fin.last N) 1 ∧
    peso N 0 = (N : ℝ) / 2 ∧ peso N N = -((N : ℝ) / 2) := by
  refine ⟨?_, ?_, by simp [peso], by simp only [peso]; ring⟩
  · funext k
    by_cases hk : k = 0
    · subst hk
      simp [coerente]
    · have hk' : (k : ℕ) ≠ 0 := fun h => hk (Fin.ext h)
      simp [coerente, hk, zero_pow hk']
  · funext k
    by_cases hk : k = Fin.last N
    · subst hk
      simp [coerente]
    · have hk' : N - (k : ℕ) ≠ 0 := by
        have : (k : ℕ) < N := Fin.val_lt_last hk
        omega
      simp [coerente, hk, zero_pow hk']

/-- PAREDE. O NÍVEL DO MEIO NÃO É SPIN: em três níveis (spin 1), o Nome `m = 0` não é, por fase
nenhuma, ponto da esfera do spin. -/
theorem o_nivel_do_meio_nao_e_spin (v : Fin 2 → ℂ) (c : ℂ) (hc : c ≠ 0) :
    coerente 2 v ≠ c • ![0, 1, 0] := by
  intro h
  have h0 := congrFun h 0
  have h1 := congrFun h 1
  simp [coerente] at h0 h1
  rw [h0] at h1
  simp at h1
  exact hc h1.symm

/-! ## 4. A torção morde o spin (selado `ATorcaoNaLuz`) -/

open TGLExt.ATorcaoNaLuz TGLExt.TracialTorsion in
/-- ★★★★ A TORÇÃO NÃO MORDE O SPIN SOZINHO: `Σ T^a_{bc} S^b S^c = 0`. -/
theorem a_torcao_nao_morde_o_spin_sozinho (A S : Fin 4 → ℝ) (a : Fin 4) :
    ∑ b, ∑ c, torsion A a b c * (S b * S c) = 0 :=
  a_torcao_nao_entra_na_trajetoria A S a

open TGLExt.ATorcaoNaLuz TGLExt.TracialTorsion in
/-- ★★★★ A TORÇÃO MORDE O PAR: `Σ T^a_{bc} x^b S^c = x^a (A·S) − S^a (A·x)`. -/
theorem a_torcao_morde_o_par (A x S : Fin 4 → ℝ) (a : Fin 4) :
    ∑ b, ∑ c, torsion A a b c * (x b * S c) = x a * pareia A S - S a * pareia A x :=
  no_spin_a_torcao_entra A x S a

open TGLExt.ATorcaoNaLuz TGLExt.TracialTorsion in
/-- ★★★★ NO REPOUSO, A TORÇÃO TRACIAL É RADIAL: com o observador parado `x = (1,0,0,0)`, o traço
temporal `A = (A₀,0,0,0)` e o spin espacial `S = (0, r)`, a mordida é `−A₀·S`: muda o raio do
spin, não a sua direção na esfera. -/
theorem no_repouso_a_torcao_tracial_e_radial (A₀ r₁ r₂ r₃ : ℝ) (a : Fin 4) :
    ∑ b, ∑ c, torsion ![A₀, 0, 0, 0] a b c * ((![1, 0, 0, 0] : Fin 4 → ℝ) b *
      (![0, r₁, r₂, r₃] : Fin 4 → ℝ) c) = -A₀ * (![0, r₁, r₂, r₃] : Fin 4 → ℝ) a := by
  rw [no_spin_a_torcao_entra]
  fin_cases a <;> simp [pareia, Fin.sum_univ_four] <;> ring

/-- ★★★★ SÍNTESE: FORA DO QUBIT, O PAPEL DA ESFERA É DO SPIN, E A TORÇÃO MORDE O SPIN. Em `n`
níveis os Nomes estão na casca de raio² `1 − 1/n` em volta do Um absoluto, mas a casca não é toda
de estados e a borda não é toda de Nomes; a esfera sobrevive como a esfera do spin `j`, com a
geometria de Bloch elevada a `2j` e os pesos `m` no giro; o nível do meio não é dela; e a torção
tracial não morde o spin sozinho, morde o par, e no repouso só muda o raio. -/
theorem o_papel_da_esfera_e_do_spin :
    (∀ (n : Type) [Fintype n] [DecidableEq n] [Nonempty n] (v : n → ℂ), leitura v 1 = 1 →
      hs (projetor v - ((1 / (Fintype.card n : ℝ) : ℝ) : ℂ) • (1 : Matrix n n ℂ)) =
        1 - 1 / (Fintype.card n : ℝ)) ∧
    (∀ (N : ℕ) (v w : Fin 2 → ℂ), Complex.normSq (v 0) + Complex.normSq (v 1) = 1 →
      Complex.normSq (w 0) + Complex.normSq (w 1) = 1 →
      Complex.normSq (amplitude (coerente N v) (coerente N w)) =
        ((1 + (bx v * bx w + bY v * bY w + bz v * bz w)) / 2) ^ N) ∧
    (∀ (N : ℕ) (θ : ℝ) (v : Fin 2 → ℂ) (k : Fin (N + 1)),
      coerente N (giro θ v) k = fase (θ * peso N k) * coerente N v k) ∧
    (∀ (v : Fin 2 → ℂ) (c : ℂ), c ≠ 0 → coerente 2 v ≠ c • ![0, 1, 0]) ∧
    (∀ (A S : Fin 4 → ℝ) (a : Fin 4),
      ∑ b, ∑ c, TGLExt.TracialTorsion.torsion A a b c * (S b * S c) = 0) ∧
    (∀ (A₀ r₁ r₂ r₃ : ℝ) (a : Fin 4),
      ∑ b, ∑ c, TGLExt.TracialTorsion.torsion ![A₀, 0, 0, 0] a b c *
        ((![1, 0, 0, 0] : Fin 4 → ℝ) b * (![0, r₁, r₂, r₃] : Fin 4 → ℝ) c) =
          -A₀ * (![0, r₁, r₂, r₃] : Fin 4 → ℝ) a) :=
  ⟨fun _ _ _ _ v hv => os_nomes_estao_na_casca v hv, a_esfera_mora_no_spin, o_giro_e_o_peso,
    o_nivel_do_meio_nao_e_spin, a_torcao_nao_morde_o_spin_sozinho,
    no_repouso_a_torcao_tracial_e_radial⟩

end TGLExt.OSpinEAEsferaForaDoQubit
