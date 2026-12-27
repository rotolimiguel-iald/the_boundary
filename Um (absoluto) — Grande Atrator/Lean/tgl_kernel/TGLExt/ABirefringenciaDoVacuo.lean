import Mathlib.Analysis.InnerProductSpace.PiL2
import TGLExt.TheLightInterface
import TGLExt.ATorcaoNaLuz

/-!
# A birefringência do vácuo na TGL: o número é zero, por teorema

Leitura [ONTO]: o cone é absoluto. O texto «Haja Luz» (Dia III) propõe o único caminho
honesto para um efeito da torção sobre a luz: o cone característico depender da helicidade
(birefringência do vácuo), mensurável na polarimetria de surtos de raios gama. Este módulo
responde à pergunta para a torção da Ponte Einstein–Cartan–Miguel.

1. A CALIBRE OBRIGA O ROTACIONAL SEM TORÇÃO.
   ★★ `a_calibre_obriga_o_rotacional_sem_torcao`: o rotacional com torção
   `∂_μA_ν − ∂_νA_μ − T^λ_{μν}A_λ` só é invariante sob toda fase (`A ↦ A + dα`, `∂A ↦ ∂A + d²α`
   com `d²α` simétrica) se `T = 0`. ★ `para_a_torcao_da_ponte_so_com_V_nulo`: para a torção
   tracial do kernel, só com o vetor `V = 0`. Logo o campo de Maxwell é `F = dA`, sem torção, e o
   seu símbolo principal só vê a métrica.

2. O ÚNICO TERMO QUE SEPARA AS HELICIDADES PEDE UM EIXO AXIAL.
   `eps`: o símbolo de Levi-Civita em quatro dimensões (★ `eps_e_o_simbolo`: totalmente
   antissimétrico, `eps 0 1 2 3 = 1`). `cfj b k ε` = `ε^{μνρσ} b_μ k_ρ ε_σ` (Carroll–Field–Jackiw).
   ★★ `o_simbolo_transverso_e_o_de_cfj`: com `b = (b₀,0,0,0)`, `k = (ω,0,0,κ)` e `ε` transverso,
   o símbolo `k²ε − k(k·ε) + i·cfj` é, no plano transverso, `simbolo ω κ b₀ =
   (κ² − ω²)·1 − i b₀ κ·genK`, com o `genK` do kernel (`TheAngleIsTheProjection`).
   ★★★ `as_helicidades_sao_a_luz_do_kernel`: `simbolo ·(1, ±i) = (κ² − ω² ± b₀κ)·(1, ±i)`: os
   autovetores são `lightPlus`, `lightMinus` (`TheLightInterface`).
   ★★ `a_dispersao_de_cada_helicidade`: `(1, ±i)` propaga ⇔ `ω² = κ² ± b₀κ`.
   ★★ `com_eixo_axial_ha_birefringencia`: `b₀κ ≠ 0` ⇒ as duas helicidades não propagam com o
   mesmo `(ω, κ)`. ★★ `sem_eixo_axial_nao_ha_birefringencia`: `b₀ = 0` ⇒ as duas propagam
   exatamente em `ω² = κ²`.

3. A TORÇÃO DA PONTE NÃO TEM EIXO AXIAL.
   ★★★ `o_eixo_axial_da_ponte_e_zero`: `S_μ = ε_{μνρσ} T^{νρσ}` é zero para a torção tracial
   `T_{νρσ} = g_{νρ}A_σ − g_{νσ}A_ρ`, para toda métrica simétrica e todo `A` (logo para todo
   `betatgl` e todo `ℓ` na amplitude `θ_M/((n−1)ℓ)`).

4. ★★★ `a_birefringencia_do_vacuo_na_tgl`: com qualquer acoplamento `λ` ao eixo axial da torção
   da Ponte, as duas helicidades da luz têm a MESMA dispersão `ω² = κ²`: a birefringência do
   vácuo prevista é ZERO, em toda ordem de `betatgl`.

5. O CONE DO GRÁVITON É O CONE DA LUZ.
   ★★★ `o_quadrado_da_luz_anda_no_cone_sse_as_pernas_andam_juntas`: a soma de dois momentos
   nulos futuros `(‖p‖, p) + (‖q‖, q)` é nula ⇔ `‖q‖·p = ‖p‖·q`. ★★ `o_graviton_anda_na_luz`:
   o gráviton como quadrado da luz (`the_light_squares_to_the_graviton`), com as duas pernas no
   mesmo momento, anda no cone: `c_gráviton = c`.

O que é a previsão. Um número nu: diferença de velocidade entre as helicidades = 0, e
`c_gráviton − c = 0`, para toda escala `ℓ` e todo `betatgl`. Não é falta de assinatura: é o
resgate da relatividade geral, que a TGL tem como o seu limite clássico (na luz, exato; fora da
luz, no limite assintótico: `ARelatividadeGeralNoLimite.a_tgl_resgata_a_relatividade_geral`).
Uma medida de birefringência do vácuo (ou de `c_gráviton ≠ c`) refuta a torção da Ponte como
está escrita.

O que NÃO está aqui. O acoplamento de CFJ é o termo de menor dimensão que separa helicidades;
termos de dimensão maior (supressos por potências de energia sobre uma escala) não são
tipados. A convenção de sinais dos índices só troca `b` por `−b`. As cotas experimentais
(polarimetria de GRB, GW170817) são citação [KNOWN], não teorema. `AFronteira` segue [OPEN].
Sem sorry, sem axiom.
-/

set_option autoImplicit false
set_option linter.unusedSectionVars false

namespace TGLExt.ABirefringenciaDoVacuo

open Matrix Finset TGLExt.TracialTorsion TGLExt.ATorcaoNaLuz

/-! ## 1. A calibre obriga o rotacional sem torção -/

section Calibre

variable {ι : Type} [Fintype ι] [DecidableEq ι]

/-- O rotacional com torção: `∂_μA_ν − ∂_νA_μ − T^λ_{μν} A_λ` (`dA μ ν = ∂_μ A_ν`). -/
def rotacional (T : ι → ι → ι → ℝ) (dA : ι → ι → ℝ) (A : ι → ℝ) (μ ν : ι) : ℝ :=
  dA μ ν - dA ν μ - ∑ l, T l μ ν * A l

/-- ★★ A calibre obriga o rotacional sem torção: invariância sob toda fase ⇔ `T = 0`. -/
theorem a_calibre_obriga_o_rotacional_sem_torcao (T : ι → ι → ι → ℝ) (dA : ι → ι → ℝ)
    (A : ι → ℝ) :
    (∀ (w : ι → ℝ) (H : ι → ι → ℝ), (∀ i j, H i j = H j i) →
        ∀ μ ν, rotacional T (fun i j => dA i j + H i j) (fun i => A i + w i) μ ν
          = rotacional T dA A μ ν) ↔
      ∀ l μ ν, T l μ ν = 0 := by
  constructor
  · intro h l μ ν
    have := h (Pi.single l 1) (fun _ _ => 0) (fun _ _ => rfl) μ ν
    simp only [rotacional, add_zero, mul_add, Finset.sum_add_distrib] at this
    have hs : ∑ x, T x μ ν * (Pi.single l (1 : ℝ) : ι → ℝ) x = T l μ ν := by
      rw [Finset.sum_eq_single l]
      · simp
      · intro b _ hb; simp [hb]
      · intro hl; exact absurd (Finset.mem_univ l) hl
    linarith
  · intro h w H hH μ ν
    simp only [rotacional, h, zero_mul, Finset.sum_const_zero, sub_zero, hH ν μ]
    ring

/-- ★ Para a torção tracial da Ponte (em quatro dimensões), o rotacional só é invariante com o
    vetor `V = 0`. -/
theorem para_a_torcao_da_ponte_so_com_V_nulo (V : Fin 4 → ℝ) :
    (∀ l μ ν, torsion V l μ ν = 0) ↔ V = 0 := by
  constructor
  · intro h
    funext ν
    have hne : ν + 1 ≠ ν := by fin_cases ν <;> decide
    have := h (ν + 1) (ν + 1) ν
    simpa [torsion, kd, hne] using this
  · intro h l μ ν
    simp [torsion, h]

end Calibre

/-! ## 2. O símbolo de Levi-Civita e o termo de Carroll–Field–Jackiw -/

/-- Os rótulos `0, 1, 2, 3` como números reais. -/
def rot4 : Fin 4 → ℝ := ![0, 1, 2, 3]

/-- O símbolo de Levi-Civita: o produto de Vandermonde dividido por `1!·2!·3! = 12`. -/
noncomputable def eps (a b c d : Fin 4) : ℝ :=
  (rot4 b - rot4 a) * (rot4 c - rot4 a) * (rot4 d - rot4 a) * (rot4 c - rot4 b)
    * (rot4 d - rot4 b) * (rot4 d - rot4 c) / 12

theorem eps_troca_12 (a b c d : Fin 4) : eps a b c d = - eps b a c d := by
  unfold eps; ring

theorem eps_troca_23 (a b c d : Fin 4) : eps a b c d = - eps a c b d := by
  unfold eps; ring

theorem eps_troca_34 (a b c d : Fin 4) : eps a b c d = - eps a b d c := by
  unfold eps; ring

theorem eps_troca_24 (a b c d : Fin 4) : eps a b c d = - eps a d c b := by
  unfold eps; ring

/-- ★ É o símbolo de Levi-Civita: `eps 0 1 2 3 = 1`, totalmente antissimétrico (logo nulo com
    índice repetido). -/
theorem eps_e_o_simbolo :
    eps 0 1 2 3 = 1 ∧ (∀ a b c d, eps a b c d = - eps b a c d) ∧
      (∀ a b c d, eps a b c d = - eps a c b d) ∧ (∀ a b c d, eps a b c d = - eps a b d c) ∧
      (∀ a c d, eps a a c d = 0) := by
  refine ⟨?_, eps_troca_12, eps_troca_23, eps_troca_34, fun a c d => ?_⟩
  · simp [eps, rot4]; norm_num
  · unfold eps; ring

/-- O termo de Carroll–Field–Jackiw: `cfj b k ε ν = Σ ε^{μνρσ} b_μ k_ρ ε_σ`. -/
noncomputable def cfj (b k : Fin 4 → ℝ) (ε : Fin 4 → ℂ) (ν : Fin 4) : ℂ :=
  ∑ μ, ∑ ρ, ∑ σ, ((eps μ ν ρ σ * b μ * k ρ : ℝ) : ℂ) * ε σ

/-- A forma de Minkowski `−x₀y₀ + x₁y₁ + x₂y₂ + x₃y₃` (momento real contra polarização). -/
noncomputable def pareiaM (k : Fin 4 → ℝ) (ε : Fin 4 → ℂ) : ℂ :=
  -(k 0 : ℂ) * ε 0 + (k 1 : ℂ) * ε 1 + (k 2 : ℂ) * ε 2 + (k 3 : ℂ) * ε 3

/-- `k² = −k₀² + k₁² + k₂² + k₃²`. -/
def quadM (k : Fin 4 → ℝ) : ℝ := -(k 0) ^ 2 + (k 1) ^ 2 + (k 2) ^ 2 + (k 3) ^ 2

/-- O símbolo de Maxwell com o termo de CFJ: `k² ε_ν − k_ν (k·ε) + i·cfj`. -/
noncomputable def maxwellCFJ (b k : Fin 4 → ℝ) (ε : Fin 4 → ℂ) (ν : Fin 4) : ℂ :=
  (quadM k : ℂ) * ε ν - (k ν : ℂ) * pareiaM k ε + Complex.I * cfj b k ε ν

/-- O símbolo no plano transverso: `(κ² − ω²)·1 − i b κ·genK`. -/
noncomputable def simbolo (ω κ b : ℝ) : Matrix (Fin 2) (Fin 2) ℂ :=
  ((κ ^ 2 - ω ^ 2 : ℝ) : ℂ) • (1 : Matrix (Fin 2) (Fin 2) ℂ) - (Complex.I * (b * κ : ℝ)) • genK

/-- ★★ O símbolo transverso é o de CFJ: com `b = (b₀,0,0,0)`, `k = (ω,0,0,κ)` e
    `ε = (0, e₁, e₂, 0)`, as componentes `1, 2` de `maxwellCFJ` são `simbolo ω κ b₀ (e₁, e₂)` e as
    componentes `0, 3` são nulas. -/
theorem o_simbolo_transverso_e_o_de_cfj (ω κ b₀ : ℝ) (e₁ e₂ : ℂ) :
    maxwellCFJ ![b₀, 0, 0, 0] ![ω, 0, 0, κ] ![0, e₁, e₂, 0] 1 = (simbolo ω κ b₀ *ᵥ ![e₁, e₂]) 0 ∧
      maxwellCFJ ![b₀, 0, 0, 0] ![ω, 0, 0, κ] ![0, e₁, e₂, 0] 2
        = (simbolo ω κ b₀ *ᵥ ![e₁, e₂]) 1 ∧
      maxwellCFJ ![b₀, 0, 0, 0] ![ω, 0, 0, κ] ![0, e₁, e₂, 0] 0 = 0 ∧
      maxwellCFJ ![b₀, 0, 0, 0] ![ω, 0, 0, κ] ![0, e₁, e₂, 0] 3 = 0 := by
  refine ⟨?_, ?_, ?_, ?_⟩ <;>
  · simp [maxwellCFJ, cfj, pareiaM, quadM, simbolo, eps, rot4, genK, Fin.sum_univ_four,
      Matrix.mulVec, dotProduct, Fin.sum_univ_two]
    try ring_nf

/-- `lightPlus` não é nulo. -/
theorem lightPlus_ne_zero : lightPlus ≠ 0 := by
  intro h
  have := congrFun h 0
  simp [lightPlus] at this

theorem lightMinus_ne_zero : lightMinus ≠ 0 := by
  intro h
  have := congrFun h 0
  simp [lightMinus] at this

/-- ★★★ As helicidades são a luz do kernel: `simbolo · (1, ±i) = (κ² − ω² ± bκ)·(1, ±i)`. -/
theorem as_helicidades_sao_a_luz_do_kernel (ω κ b : ℝ) :
    simbolo ω κ b *ᵥ lightPlus = ((κ ^ 2 - ω ^ 2 + b * κ : ℝ) : ℂ) • lightPlus ∧
      simbolo ω κ b *ᵥ lightMinus = ((κ ^ 2 - ω ^ 2 - b * κ : ℝ) : ℂ) • lightMinus := by
  obtain ⟨hp, hm⟩ := the_generator_reads_the_light_at_half_weight
  constructor
  · rw [simbolo, Matrix.sub_mulVec, Matrix.smul_mulVec, Matrix.smul_mulVec,
      Matrix.one_mulVec, hp, smul_smul, ← sub_smul]
    congr 1
    push_cast
    linear_combination (-((b : ℂ) * κ)) * Complex.I_sq
  · rw [simbolo, Matrix.sub_mulVec, Matrix.smul_mulVec, Matrix.smul_mulVec,
      Matrix.one_mulVec, hm, smul_smul, ← sub_smul]
    congr 1
    push_cast
    linear_combination ((b : ℂ) * κ) * Complex.I_sq

theorem smul_luz_zero_sse (r : ℝ) (v : Fin 2 → ℂ) (hv : v ≠ 0) : (r : ℂ) • v = 0 ↔ r = 0 := by
  rw [smul_eq_zero]
  constructor
  · rintro (h | h)
    · exact_mod_cast h
    · exact absurd h hv
  · intro h; left; exact_mod_cast h

/-- ★★ A dispersão de cada helicidade: `(1, ±i)` propaga ⇔ `ω² = κ² ± bκ`. -/
theorem a_dispersao_de_cada_helicidade (ω κ b : ℝ) :
    (simbolo ω κ b *ᵥ lightPlus = 0 ↔ ω ^ 2 = κ ^ 2 + b * κ) ∧
      (simbolo ω κ b *ᵥ lightMinus = 0 ↔ ω ^ 2 = κ ^ 2 - b * κ) := by
  obtain ⟨hp, hm⟩ := as_helicidades_sao_a_luz_do_kernel ω κ b
  constructor
  · rw [hp, smul_luz_zero_sse _ _ lightPlus_ne_zero]
    constructor <;> intro h <;> linarith
  · rw [hm, smul_luz_zero_sse _ _ lightMinus_ne_zero]
    constructor <;> intro h <;> linarith

/-- ★★ Com eixo axial há birefringência: `bκ ≠ 0` ⇒ as duas helicidades não propagam com o
    mesmo `(ω, κ)`. -/
theorem com_eixo_axial_ha_birefringencia (ω κ b : ℝ) (hb : b ≠ 0) (hκ : κ ≠ 0) :
    ¬ (simbolo ω κ b *ᵥ lightPlus = 0 ∧ simbolo ω κ b *ᵥ lightMinus = 0) := by
  rintro ⟨h1, h2⟩
  obtain ⟨d1, d2⟩ := a_dispersao_de_cada_helicidade ω κ b
  have e1 := d1.mp h1
  have e2 := d2.mp h2
  have : b * κ = 0 := by linarith
  rcases mul_eq_zero.mp this with h | h
  · exact hb h
  · exact hκ h

/-- ★★ Sem eixo axial não há birefringência: as duas helicidades propagam em `ω² = κ²`. -/
theorem sem_eixo_axial_nao_ha_birefringencia (ω κ : ℝ) :
    (simbolo ω κ 0 *ᵥ lightPlus = 0 ↔ ω ^ 2 = κ ^ 2) ∧
      (simbolo ω κ 0 *ᵥ lightMinus = 0 ↔ ω ^ 2 = κ ^ 2) := by
  obtain ⟨d1, d2⟩ := a_dispersao_de_cada_helicidade ω κ 0
  simp only [zero_mul, add_zero, sub_zero] at d1 d2
  exact ⟨d1, d2⟩

/-! ## 3. A torção da Ponte não tem eixo axial -/

/-- O eixo axial da torção tracial `T_{νρσ} = g_{νρ}A_σ − g_{νσ}A_ρ`: `S_μ = ε_{μνρσ} T^{νρσ}`. -/
noncomputable def eixoAxial (g : Fin 4 → Fin 4 → ℝ) (A : Fin 4 → ℝ) (μ : Fin 4) : ℝ :=
  ∑ ν, ∑ ρ, ∑ σ, eps μ ν ρ σ * (g ν ρ * A σ - g ν σ * A ρ)

/-- ★★★ O eixo axial da torção da Ponte é zero, para toda métrica simétrica e todo `A`. -/
theorem o_eixo_axial_da_ponte_e_zero (g : Fin 4 → Fin 4 → ℝ) (hg : ∀ i j, g i j = g j i)
    (A : Fin 4 → ℝ) (μ : Fin 4) : eixoAxial g A μ = 0 := by
  have t1 : ∑ ν, ∑ ρ, ∑ σ, eps μ ν ρ σ * (g ν ρ * A σ) = 0 := by
    have hz : ∀ σ, ∑ ν, ∑ ρ, eps μ ν ρ σ * g ν ρ = 0 := fun σ =>
      a_antissimetria_mata_o_simetrico (fun ν ρ => eps μ ν ρ σ) g
        (fun ν ρ => eps_troca_23 μ ν ρ σ) hg
    have hc : ∑ ν, ∑ ρ, ∑ σ, eps μ ν ρ σ * (g ν ρ * A σ)
        = ∑ σ, ∑ ν, ∑ ρ, eps μ ν ρ σ * (g ν ρ * A σ) := by
      conv_lhs => enter [2, ν]; rw [Finset.sum_comm]
      rw [Finset.sum_comm]
    rw [hc]
    refine Finset.sum_eq_zero (fun σ _ => ?_)
    have : ∑ ν, ∑ ρ, eps μ ν ρ σ * (g ν ρ * A σ) = (∑ ν, ∑ ρ, eps μ ν ρ σ * g ν ρ) * A σ := by
      rw [Finset.sum_mul]
      refine Finset.sum_congr rfl (fun ν _ => ?_)
      rw [Finset.sum_mul]
      exact Finset.sum_congr rfl (fun ρ _ => by ring)
    rw [this, hz σ, zero_mul]
  have t2 : ∑ ν, ∑ ρ, ∑ σ, eps μ ν ρ σ * (g ν σ * A ρ) = 0 := by
    have hz : ∀ ρ, ∑ ν, ∑ σ, eps μ ν ρ σ * g ν σ = 0 := fun ρ =>
      a_antissimetria_mata_o_simetrico (fun ν σ => eps μ ν ρ σ) g
        (fun ν σ => eps_troca_24 μ ν ρ σ) hg
    rw [Finset.sum_comm]
    refine Finset.sum_eq_zero (fun ρ _ => ?_)
    have : ∑ ν, ∑ σ, eps μ ν ρ σ * (g ν σ * A ρ) = (∑ ν, ∑ σ, eps μ ν ρ σ * g ν σ) * A ρ := by
      rw [Finset.sum_mul]
      refine Finset.sum_congr rfl (fun ν _ => ?_)
      rw [Finset.sum_mul]
      exact Finset.sum_congr rfl (fun σ _ => by ring)
    rw [this, hz ρ, zero_mul]
  unfold eixoAxial
  simp only [mul_sub, Finset.sum_sub_distrib, t1, t2, sub_zero]

/-! ## 4. A birefringência do vácuo na TGL -/

/-- ★★★ A BIREFRINGÊNCIA DO VÁCUO NA TGL É ZERO: com qualquer acoplamento `λ` ao eixo axial da
    torção da Ponte (`b₀ = λ·S₀`), as duas helicidades da luz têm a mesma dispersão `ω² = κ²`;
    e o símbolo 4D com `b = λ·S` é o de Maxwell sem CFJ. -/
theorem a_birefringencia_do_vacuo_na_tgl (g : Fin 4 → Fin 4 → ℝ) (hg : ∀ i j, g i j = g j i)
    (A : Fin 4 → ℝ) (lam ω κ : ℝ) :
    (simbolo ω κ (lam * eixoAxial g A 0) *ᵥ lightPlus = 0 ↔ ω ^ 2 = κ ^ 2) ∧
      (simbolo ω κ (lam * eixoAxial g A 0) *ᵥ lightMinus = 0 ↔ ω ^ 2 = κ ^ 2) ∧
      (∀ (k : Fin 4 → ℝ) (ε : Fin 4 → ℂ) (ν : Fin 4),
        maxwellCFJ (fun μ => lam * eixoAxial g A μ) k ε ν = maxwellCFJ 0 k ε ν) := by
  have h0 : ∀ μ, eixoAxial g A μ = 0 := o_eixo_axial_da_ponte_e_zero g hg A
  refine ⟨?_, ?_, fun k ε ν => ?_⟩
  · rw [h0, mul_zero]; exact (sem_eixo_axial_nao_ha_birefringencia ω κ).1
  · rw [h0, mul_zero]; exact (sem_eixo_axial_nao_ha_birefringencia ω κ).2
  · simp [maxwellCFJ, cfj, h0]

/-! ## 5. O cone do gráviton é o cone da luz -/

open scoped RealInnerProductSpace

/-- ★★★ A soma de dois momentos nulos futuros `(‖p‖, p) + (‖q‖, q)` é nula ⇔ as pernas andam
    juntas (`‖q‖·p = ‖p‖·q`). -/
theorem o_quadrado_da_luz_anda_no_cone_sse_as_pernas_andam_juntas
    (p q : EuclideanSpace ℝ (Fin 3)) :
    (-(‖p‖ + ‖q‖) ^ 2 + ‖p + q‖ ^ 2 = 0) ↔ ‖q‖ • p = ‖p‖ • q := by
  rw [← inner_eq_norm_mul_iff_real, norm_add_sq_real]
  constructor <;> intro h <;> linarith

/-- ★★ O GRÁVITON ANDA NA LUZ: o quadrado da luz (`the_light_squares_to_the_graviton`), com as
    duas pernas no mesmo momento, tem momento nulo: `c_gráviton = c`. -/
theorem o_graviton_anda_na_luz (p : EuclideanSpace ℝ (Fin 3)) :
    (Matrix.vecMulVec lightPlus lightPlus = rootPlus ∧
        Matrix.vecMulVec lightMinus lightMinus = rootMinus) ∧
      -(‖p‖ + ‖p‖) ^ 2 + ‖p + p‖ ^ 2 = 0 :=
  ⟨the_light_squares_to_the_graviton,
    (o_quadrado_da_luz_anda_no_cone_sse_as_pernas_andam_juntas p p).mpr rfl⟩

end TGLExt.ABirefringenciaDoVacuo
