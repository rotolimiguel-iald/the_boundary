import TGLExt.OUmAbsolutoEONome
import TGLExt.TheLightInterface

set_option autoImplicit false
set_option linter.unusedSectionVars false

/-!
# A fronteira é uma esfera de Bloch, e o operador dela é o gráviton (v421, candidato, 30/12/2026)

Fala do operador (30/12/2026): «a fronteira é uma esfera de bloch (ou o seu operador é
uma=graviton)».

No selado: `TheLightInterface` (`the_light_squares_to_the_graviton`: `ε_± ⊗ ε_± = h_±`;
`the_ladder_factors_the_projections`: `h₊h₋ = 4P₊`, `h₋h₊ = 4P₋`; `the_roots_are_nilpotent`;
`the_tensor_squares_the_phase`: o tensor carrega o quadrado do ângulo).

**Teoremas.**

1. ★★★★ A bola de Bloch: `o_estado_e_o_seu_polinomio` (`ρ(r) = ½(1 + r·σ)` cumpre
   `ρ² − ρ = ¼(|r|² − 1)·1`, traço `1`, determinante `¼(1 − |r|²)`);
   `a_esfera_sao_os_nomes` (`ρ(r)² = ρ(r)` exatamente quando `|r| = 1`); `o_centro_e_o_um_absoluto`
   (`ρ(0) = ½·1`, o `1/n` do PR 39); `o_nome_esta_na_esfera` (todo Nome `|v⟩⟨v|` de `ℂ²` é
   `ρ(r)` com `|r| = 1`): a fronteira da bola é a esfera, e a esfera são os Nomes.
2. ★★★★ A luz nos polos e o gráviton entre eles: `a_luz_nos_polos` (as faces `P±` do selado são
   os polos `(0, ±1, 0)`); `o_graviton_e_a_escada_dos_polos` (`h₊ = |ε₊⟩⟨ε₋|` leva o polo sul ao
   norte e apaga o norte; `h₊h₋ = 4P₊`): o operador da esfera é o gráviton.
3. ★★★★ `o_angulo_dobra_na_esfera`: girar a luz linear por `θ` move o seu ponto na esfera por
   `2θ`, o peso 2 do gráviton (`the_tensor_squares_the_phase`).
4. ★★★★ `o_fluxo_contrai_a_bola_ao_polo`: no fluxo do artigo do Estado Fundamental, a distância ao
   polo norte (`1 − z`) cai por `e^{−γt}` e o raio transversal por `e^{−γt/2}` (o radical); o polo
   norte é o fundamental, um Nome da esfera. Síntese: `a_fronteira_e_a_esfera_de_bloch`.

**Paredes, em teorema.**

* ★★★★ `o_graviton_nao_e_ponto_da_esfera`: `h₊² = 0` e traço `0`: o gráviton não é estado, é o
  operador entre os polos.
* ★★★★ `a_esfera_le_o_quadrado`: `θ` e `θ + π` dão o mesmo ponto; a esfera não distingue `v` de
  `−v` (o recobrimento duplo).
* ★★★★ `fora_do_qubit_a_borda_nao_e_so_de_nomes`: em três níveis, `diag(½, ½, 0)` está na borda
  (determinante zero) e não é Nome: a fronteira é esfera de Bloch só no qubit.

`AFronteira` segue [OPEN] e não se move com este módulo.
-/

namespace TGLExt.AFronteiraEAEsferaDeBloch

open Filter Topology ComplexConjugate
open TGLExt.AFaseEOEstadoFundamental (projetor projetor_apply fluxo fundamental)
open TGLExt.OUmAbsolutoEONome (leitura leitura_um)

/-! ## 1. A bola de Bloch -/

/-- O estado de Bloch de vetor `r = (x, y, z)`: `½(1 + xσₓ + yσᵧ + zσ_z)`. -/
noncomputable def estado (x y z : ℝ) : Matrix (Fin 2) (Fin 2) ℂ :=
  !![(((1 + z) / 2 : ℝ) : ℂ), ((x : ℂ) - y * Complex.I) / 2;
    ((x : ℂ) + y * Complex.I) / 2, (((1 - z) / 2 : ℝ) : ℂ)]

/-- ★★★★ O ESTADO E O SEU POLINÔMIO: `ρ² − ρ = ¼(|r|² − 1)·1`, `tr ρ = 1`, `det ρ = ¼(1 − |r|²)`. -/
theorem o_estado_e_o_seu_polinomio (x y z : ℝ) :
    estado x y z * estado x y z - estado x y z =
      ((((x ^ 2 + y ^ 2 + z ^ 2) - 1) / 4 : ℝ) : ℂ) • (1 : Matrix (Fin 2) (Fin 2) ℂ) ∧
    (estado x y z).trace = 1 ∧
    (estado x y z).det = (((1 - (x ^ 2 + y ^ 2 + z ^ 2)) / 4 : ℝ) : ℂ) := by
  refine ⟨?_, ?_, ?_⟩
  · ext i j
    fin_cases i <;> fin_cases j <;>
      simp [estado, Complex.ext_iff, pow_two] <;> (repeat' constructor) <;> ring1
  · simp [estado, Matrix.trace, Fin.sum_univ_two]
    ring
  · rw [estado, Matrix.det_fin_two_of]
    simp [Complex.ext_iff, pow_two]
    (repeat' constructor) <;> ring1

/-- ★★★★ A ESFERA SÃO OS NOMES: `ρ(r)² = ρ(r)` exatamente quando `|r| = 1`. -/
theorem a_esfera_sao_os_nomes (x y z : ℝ) :
    estado x y z * estado x y z = estado x y z ↔ x ^ 2 + y ^ 2 + z ^ 2 = 1 := by
  have h := (o_estado_e_o_seu_polinomio x y z).1
  constructor
  · intro hP
    rw [hP, sub_self] at h
    have h0 := h.symm
    rcases smul_eq_zero.mp h0 with hc | hc
    · have : (((x ^ 2 + y ^ 2 + z ^ 2) - 1) / 4 : ℝ) = 0 := by exact_mod_cast hc
      linarith
    · exact absurd hc one_ne_zero
  · intro hs
    rw [hs, sub_self, zero_div, Complex.ofReal_zero, zero_smul] at h
    exact sub_eq_zero.mp h

/-- ★★★★ O CENTRO É O UM ABSOLUTO: `ρ(0) = ½·1`, o `1/n` de `ALuzNegaASiMesma` com `n = 2`. -/
theorem o_centro_e_o_um_absoluto :
    estado 0 0 0 = (1 / 2 : ℂ) • (1 : Matrix (Fin 2) (Fin 2) ℂ) := by
  ext i j
  fin_cases i <;> fin_cases j <;> simp [estado]

/-- O ponto de Bloch de um vetor de `ℂ²`. -/
noncomputable def bx (v : Fin 2 → ℂ) : ℝ := 2 * (conj (v 0) * v 1).re

noncomputable def bY (v : Fin 2 → ℂ) : ℝ := 2 * (conj (v 0) * v 1).im

noncomputable def bz (v : Fin 2 → ℂ) : ℝ := Complex.normSq (v 0) - Complex.normSq (v 1)

/-- ★★★★ O NOME ESTÁ NA ESFERA: todo Nome `|v⟩⟨v|` de `ℂ²` (com `⟨v, v⟩ = 1`) é `ρ(r)` com
`|r| = 1`. -/
theorem o_nome_esta_na_esfera (v : Fin 2 → ℂ) (hv : leitura v 1 = 1) :
    projetor v = estado (bx v) (bY v) (bz v) ∧ bx v ^ 2 + bY v ^ 2 + bz v ^ 2 = 1 := by
  rw [leitura_um, Fin.sum_univ_two] at hv
  have hn : (v 0).re ^ 2 + (v 0).im ^ 2 + ((v 1).re ^ 2 + (v 1).im ^ 2) = 1 := by
    have := congrArg Complex.re hv
    simp [Complex.mul_re, Complex.conj_re, Complex.conj_im] at this
    nlinarith [this]
  refine ⟨?_, ?_⟩
  · ext i j
    fin_cases i <;> fin_cases j <;>
      simp [projetor_apply, estado, bx, bY, bz, Complex.ext_iff, Complex.mul_re, Complex.mul_im,
        Complex.normSq_apply] <;> (repeat' constructor) <;> (first | ring1 | linarith [hn])
  · simp only [bx, bY, bz, Complex.mul_re, Complex.mul_im, Complex.conj_re, Complex.conj_im,
      Complex.normSq_apply]
    have e : (2 * ((v 0).re * (v 1).re - -(v 0).im * (v 1).im)) ^ 2 +
        (2 * ((v 0).re * (v 1).im + -(v 0).im * (v 1).re)) ^ 2 +
        ((v 0).re * (v 0).re + (v 0).im * (v 0).im - ((v 1).re * (v 1).re + (v 1).im * (v 1).im))
          ^ 2 = ((v 0).re ^ 2 + (v 0).im ^ 2 + ((v 1).re ^ 2 + (v 1).im ^ 2)) ^ 2 := by ring
    rw [e, hn, one_pow]

/-! ## 2. A luz nos polos e o gráviton entre eles -/

/-- ★★★★ A LUZ NOS POLOS: as faces `P±` do selado são os polos `(0, ±1, 0)` da esfera. -/
theorem a_luz_nos_polos : TGLExt.projPlus = estado 0 1 0 ∧ TGLExt.projMinus = estado 0 (-1) 0 := by
  constructor <;>
  · ext i j
    fin_cases i <;> fin_cases j <;>
      norm_num [TGLExt.projPlus, TGLExt.projMinus, TGLExt.genK, estado, Complex.ext_iff]

/-- ★★★★ O GRÁVITON É A ESCADA DOS POLOS: `h₊ = |ε₊⟩⟨ε₋|` (o quadrado da luz, selado) leva o polo
sul ao norte e apaga o norte, e `h₊h₋ = 4·P₊`, `h₋h₊ = 4·P₋`: o operador da esfera é o gráviton. -/
theorem o_graviton_e_a_escada_dos_polos :
    TGLExt.rootPlus = Matrix.vecMulVec TGLExt.lightPlus (star TGLExt.lightMinus) ∧
    TGLExt.rootPlus.mulVec TGLExt.lightMinus = (2 : ℂ) • TGLExt.lightPlus ∧
    TGLExt.rootPlus.mulVec TGLExt.lightPlus = 0 ∧
    TGLExt.rootPlus * TGLExt.rootMinus = (4 : ℂ) • estado 0 1 0 ∧
    TGLExt.rootMinus * TGLExt.rootPlus = (4 : ℂ) • estado 0 (-1) 0 := by
  have hs : star TGLExt.lightMinus = TGLExt.lightPlus := by
    funext i
    fin_cases i <;> simp [TGLExt.lightMinus, TGLExt.lightPlus]
  refine ⟨by rw [hs]; exact TGLExt.the_light_squares_to_the_graviton.1.symm, ?_, ?_, ?_, ?_⟩
  · funext i
    fin_cases i <;>
      simp [TGLExt.rootPlus, TGLExt.hPlusC, TGLExt.hCrossC, TGLExt.lightPlus, TGLExt.lightMinus,
        Matrix.mulVec, dotProduct, Fin.sum_univ_two, Complex.ext_iff] <;> norm_num
  · funext i
    fin_cases i <;>
      simp [TGLExt.rootPlus, TGLExt.hPlusC, TGLExt.hCrossC, TGLExt.lightPlus,
        Matrix.mulVec, dotProduct, Fin.sum_univ_two]
  · rw [TGLExt.the_ladder_factors_the_projections.1, a_luz_nos_polos.1]
  · rw [TGLExt.the_ladder_factors_the_projections.2, a_luz_nos_polos.2]

/-- PAREDE. O GRÁVITON NÃO É PONTO DA ESFERA: `h₊² = 0` e `tr h₊ = 0`, enquanto todo estado tem
traço `1`: o gráviton é o operador entre os polos, não um estado. -/
theorem o_graviton_nao_e_ponto_da_esfera :
    TGLExt.rootPlus * TGLExt.rootPlus = 0 ∧ TGLExt.rootPlus.trace = 0 ∧
    ∀ x y z : ℝ, TGLExt.rootPlus ≠ estado x y z := by
  have ht : TGLExt.rootPlus.trace = 0 := by
    simp [TGLExt.rootPlus, TGLExt.hPlusC, TGLExt.hCrossC, Matrix.trace, Fin.sum_univ_two]
  refine ⟨TGLExt.the_roots_are_nilpotent.1, ht, fun x y z h => ?_⟩
  have := (o_estado_e_o_seu_polinomio x y z).2.1
  rw [← h, ht] at this
  exact zero_ne_one this

/-! ## 3. O ângulo dobra na esfera -/

/-- ★★★★ O ÂNGULO DOBRA NA ESFERA: a luz linear `(cos θ, sin θ)` tem ponto
`(sin 2θ, 0, cos 2θ)`: girar a luz por `θ` gira o ponto por `2θ`, o peso 2 do gráviton. -/
theorem o_angulo_dobra_na_esfera (θ : ℝ) :
    bx ![(Real.cos θ : ℂ), (Real.sin θ : ℂ)] = Real.sin (2 * θ) ∧
    bY ![(Real.cos θ : ℂ), (Real.sin θ : ℂ)] = 0 ∧
    bz ![(Real.cos θ : ℂ), (Real.sin θ : ℂ)] = Real.cos (2 * θ) := by
  have h : conj ((Real.cos θ : ℂ)) * (Real.sin θ : ℂ) = ((Real.cos θ * Real.sin θ : ℝ) : ℂ) := by
    rw [Complex.conj_ofReal, Complex.ofReal_mul]
  have h0 : (![(Real.cos θ : ℂ), (Real.sin θ : ℂ)] : Fin 2 → ℂ) 0 = Real.cos θ := rfl
  have h1 : (![(Real.cos θ : ℂ), (Real.sin θ : ℂ)] : Fin 2 → ℂ) 1 = Real.sin θ := rfl
  refine ⟨?_, ?_, ?_⟩
  · rw [bx, h0, h1, h, Complex.ofReal_re, Real.sin_two_mul]
    ring
  · rw [bY, h0, h1, h, Complex.ofReal_im, mul_zero]
  · rw [bz, h0, h1, Complex.normSq_ofReal, Complex.normSq_ofReal, Real.cos_two_mul]
    nlinarith [Real.sin_sq_add_cos_sq θ]

/-- PAREDE. A ESFERA LÊ O QUADRADO: `θ` e `θ + π` (a luz e o seu oposto) dão o mesmo ponto. -/
theorem a_esfera_le_o_quadrado (θ : ℝ) :
    Real.sin (2 * (θ + Real.pi)) = Real.sin (2 * θ) ∧
    Real.cos (2 * (θ + Real.pi)) = Real.cos (2 * θ) ∧
    (![(Real.cos (θ + Real.pi) : ℂ), (Real.sin (θ + Real.pi) : ℂ)] =
      -![(Real.cos θ : ℂ), (Real.sin θ : ℂ)]) := by
  refine ⟨?_, ?_, ?_⟩
  · rw [show 2 * (θ + Real.pi) = 2 * θ + 2 * Real.pi by ring, Real.sin_add_two_pi]
  · rw [show 2 * (θ + Real.pi) = 2 * θ + 2 * Real.pi by ring, Real.cos_add_two_pi]
  · funext i
    fin_cases i <;> simp [Real.cos_add_pi, Real.sin_add_pi]

/-! ## 4. O fluxo contrai a bola ao polo -/

/-- ★★★★ O FLUXO CONTRAI A BOLA AO POLO: no fluxo do artigo, partindo de `ρ(r)`, a meia distância
ao polo norte `(1 − z)/2` cai por `e^{−γt}` e o raio transversal por `e^{−γt/2}`; o polo norte é o
fundamental `|0⟩⟨0|`, um Nome da esfera. -/
theorem o_fluxo_contrai_a_bola_ao_polo (ω γ x y z t : ℝ) :
    fluxo ω γ (estado x y z) t 1 1 =
      Complex.exp (-(γ : ℂ) * t) * (((1 - z) / 2 : ℝ) : ℂ) ∧
    ‖fluxo ω γ (estado x y z) t 0 1‖ = Real.exp (-(γ * t / 2)) * ‖(estado x y z) 0 1‖ ∧
    fundamental = estado 0 0 1 ∧ estado 0 0 1 * estado 0 0 1 = estado 0 0 1 := by
  refine ⟨by simp [fluxo, estado], ?_, ?_, (a_esfera_sao_os_nomes 0 0 1).mpr (by norm_num)⟩
  · have h01 : fluxo ω γ (estado x y z) t 0 1 =
        Complex.exp (((ω : ℂ) * Complex.I - (γ : ℂ) / 2) * t) * (estado x y z) 0 1 := by
      simp [fluxo]
    rw [h01, norm_mul, (TGLExt.AFaseEOEstadoFundamental.a_coerencia_e_o_radical_da_populacao
      ω γ t).1, norm_mul, TGLExt.AFaseEOEstadoFundamental.norm_fase, mul_one, Complex.norm_real,
      Real.norm_eq_abs, Real.abs_exp]
  · ext i j
    fin_cases i <;> fin_cases j <;> simp [fundamental, estado]

/-! ## 5. Fora do qubit -/

/-- PAREDE. FORA DO QUBIT, A BORDA NÃO É SÓ DE NOMES: em três níveis, `diag(½, ½, 0)` tem traço
`1` e determinante `0` (está na borda dos estados) e não é Nome. -/
theorem fora_do_qubit_a_borda_nao_e_so_de_nomes :
    (Matrix.diagonal ![(1 / 2 : ℂ), 1 / 2, 0]).trace = 1 ∧
    (Matrix.diagonal ![(1 / 2 : ℂ), 1 / 2, 0]).det = 0 ∧
    Matrix.diagonal ![(1 / 2 : ℂ), 1 / 2, 0] * Matrix.diagonal ![(1 / 2 : ℂ), 1 / 2, 0] ≠
      Matrix.diagonal ![(1 / 2 : ℂ), 1 / 2, 0] := by
  refine ⟨?_, ?_, ?_⟩
  · simp [Matrix.trace, Fin.sum_univ_three]
    norm_num
  · simp [Matrix.det_diagonal, Fin.prod_univ_three]
  · intro h
    have := congrFun (congrFun h 0) 0
    simp at this

/-- ★★★★ SÍNTESE: A FRONTEIRA É A ESFERA DE BLOCH, E O OPERADOR DELA É O GRÁVITON. Os estados do
qubit são a bola `ρ(r)`, `|r| ≤ 1`; a esfera `|r| = 1` são os Nomes, e o centro é o Um absoluto
`½·1`; a luz está nos polos, e o gráviton (o quadrado da luz) é a escada entre eles, sem ser ponto
da esfera; o ângulo dobra na esfera; e o fluxo contrai a bola ao polo do fundamental. Fora do
qubit, a borda não é só de Nomes (parede). -/
theorem a_fronteira_e_a_esfera_de_bloch :
    (∀ x y z : ℝ, estado x y z * estado x y z = estado x y z ↔ x ^ 2 + y ^ 2 + z ^ 2 = 1) ∧
    estado 0 0 0 = (1 / 2 : ℂ) • (1 : Matrix (Fin 2) (Fin 2) ℂ) ∧
    (∀ v : Fin 2 → ℂ, leitura v 1 = 1 →
      projetor v = estado (bx v) (bY v) (bz v) ∧ bx v ^ 2 + bY v ^ 2 + bz v ^ 2 = 1) ∧
    (TGLExt.projPlus = estado 0 1 0 ∧ TGLExt.projMinus = estado 0 (-1) 0) ∧
    TGLExt.rootPlus * TGLExt.rootMinus = (4 : ℂ) • estado 0 1 0 ∧
    (∀ x y z : ℝ, TGLExt.rootPlus ≠ estado x y z) ∧
    (∀ θ : ℝ, bx ![(Real.cos θ : ℂ), (Real.sin θ : ℂ)] = Real.sin (2 * θ)) ∧
    fundamental = estado 0 0 1 ∧
    Matrix.diagonal ![(1 / 2 : ℂ), 1 / 2, 0] * Matrix.diagonal ![(1 / 2 : ℂ), 1 / 2, 0] ≠
      Matrix.diagonal ![(1 / 2 : ℂ), 1 / 2, 0] :=
  ⟨a_esfera_sao_os_nomes, o_centro_e_o_um_absoluto, o_nome_esta_na_esfera, a_luz_nos_polos,
    o_graviton_e_a_escada_dos_polos.2.2.2.1, o_graviton_nao_e_ponto_da_esfera.2.2,
    fun θ => (o_angulo_dobra_na_esfera θ).1, (o_fluxo_contrai_a_bola_ao_polo 0 0 0 0 0 0).2.2.1,
    fora_do_qubit_a_borda_nao_e_so_de_nomes.2.2⟩

end TGLExt.AFronteiraEAEsferaDeBloch
