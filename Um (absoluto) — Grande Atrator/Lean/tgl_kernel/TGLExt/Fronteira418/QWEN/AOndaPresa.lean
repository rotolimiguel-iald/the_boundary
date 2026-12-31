import TGLExt.Fronteira418.QWEN.ConexaoKMSGKLS
import TGLExt.Fronteira418.AtoDaFronteiraFechado
import Mathlib.Analysis.SpecialFunctions.Integrals.Basic
import Mathlib.Topology.Order.IntermediateValue

set_option autoImplicit false

/-!
# A onda presa: a solução da máquina, e Airy como a mesma onda vista perto da borda

Fala do operador (31/12/2026): «a solução da máquina se comporta como uma onda de Airy; é a onda presa,
não a de Airy, embora a de Airy seja o mesmo tipo vista perto da borda». O Qwen (PR 1 do repositório
QWEN, `TGL_OndaPresa.lean`) escreveu a mesma ideia com cinco `axiom` de conclusão `True`. Aqui ela é
tipada em teorema, nas duas metades.

## 1. A onda contínua: Airy é a onda presa vista na borda

`EquacaoDaOnda ε V E ψ`: `−ε² ψ'' + V ψ = E ψ`. `EquacaoDeAiry y`: `y'' = t y`. `Borda V E x₀`: `V x₀ = E`
(ponto de virada).

* ★ `airy_na_borda` e ★ `a_borda_linear_e_airy`: com o potencial da borda linear `E + a (x − x₀)` e
  `κ³ ε² = a`, as soluções da onda SÃO as de Airy reescaladas, `ψ(x) = y(κ (x − x₀))`, nos dois
  sentidos (`as_escalas_se_desfazem`); `existe_a_escala`: o `κ` existe para todo `a`.
* ★ `perto_da_borda_o_poco_e_linear`: em toda borda de um potencial derivável, `V − E` é a borda linear
  `V'(x₀) (x − x₀)` a menos de `o(x − x₀)`: o termo que sobra na borda é o de Airy.
* ★ `as_duas_bordas`: num poço confinante (contínuo, `V → +∞` dos dois lados), toda energia acima do
  fundo tem uma borda de cada lado. A onda presa mora entre duas bordas de Airy.
* A diferença (parede, «não a de Airy»): ★ `o_potencial_de_airy_nao_tem_poco` (o campo `tem_poco` do
  Qwen falha no potencial de Airy), `a_borda_de_airy_e_unica` (uma borda só, em toda energia),
  ★ `o_espectro_de_airy_nao_quantiza` (transladar a solução muda a energia por `a·c`: todo espectro de
  Airy invariante por translação é vazio ou a reta inteira; não há quantização).
* A onda presa exata, com quantização: no poço harmônico `V = x²`, ★ `o_estado_fundamental_do_poco_harmonico`
  (`e^{−x²/2ε}`, energia `ε`) e ★ `o_primeiro_excitado_do_poco_harmonico` (`x e^{−x²/2ε}`, energia `3ε`);
  ★ `a_integral_entre_as_bordas` (`∫_{−√E}^{√E} √(E − x²) dx = πE/2`) e ★ `bohr_sommerfeld_no_poco_harmonico`
  (a condição `∫ √(E − V) = (n + ½) π ε` dá `E = (2n + 1) ε`, que bate com os dois níveis exatos);
  `as_bordas_do_poco_harmonico_sao_de_airy` (em `±√E` a inclinação é `±2√E ≠ 0`).

## 2. A máquina: a solução dela é a onda presa

A máquina é o passo do gerador da TGL na fórmula, `v ↦ v + G v`, `G = betatgl (P − 1)`, com `P` o projetor
nos Nomes (`ConexaoKMSGKLS`). O potencial é a energia `H` (cláusulas violadas) e a energia lida é `E = 0`:
os Nomes são exatamente a borda `H = E`.

* ★ `a_solucao_da_maquina`: a parte nos Nomes fica (presa) e o resto é `(1 − betatgl)ᵏ (v − P v)`;
  ★ `a_cauda_cai_exatamente` (lei exata do decaimento), ★ `a_cauda_e_normalizavel` (a cauda é de quadrado
  somável: soma `‖v − Pv‖² / (1 − (1 − betatgl)²)`).
* ★ `a_parte_presa_e_o_nome`: há vetor não nulo preso pela máquina se e só se há Nome; sem Nome tudo é
  cauda (`sem_nome_tudo_e_cauda`).
* ★ `o_espectro_da_maquina` e `os_dois_niveis`: o espectro é discreto, `{1, 1 − betatgl}`, com o polinômio
  mínimo `(T − 1)(T − (1 − betatgl)) = 0`, em toda fórmula.
* ★ `longe_da_borda_cai_mais_rapido`: no fluxo da Lagrangiana, quanto mais cláusulas violadas (mais longe
  da borda), mais rápido cai o peso, como a onda presa na região proibida.
* ★ `a_borda_da_maquina`: a resolução de `n` bits é alcançada exatamente a partir do ato da fronteira,
  `⌊n ln 2 / (−ln(1 − betatgl))⌋₊ + 1` (linear em `n`).

## 3. Os cinco axiomas do Qwen

* `bohr_sommerfeld_quantization` → `bohr_sommerfeld_no_poco_harmonico` (exato no poço harmônico); num
  potencial qualquer a regra é assintótica, não identidade, e não está tipada.
* `exponential_decay` → `a_cauda_cai_exatamente` (máquina, exato) e `a_gaussiana_decai` (poço harmônico).
* `eco_finito_para_onda_presa` → `a_cauda_cai_exatamente` + `a_borda_da_maquina` (finito na resolução, com
  número de atos linear em `n`); PAREDE ★ `o_eco_so_fecha_no_nome`: `Tᵏ⁺¹ v = Tᵏ v` só quando `v` já está
  nos Nomes; a curva do Qwen (`∃ n, Tⁿ s = Tⁿ⁺¹ s`) não fecha antes de ter o Nome.
* `D_casa_polinomial_para_onda_presa` → PAREDE: o número de atos é linear (`a_borda_da_maquina`) e o
  espectro tem dois valores em TODA fórmula (`o_espectro_da_maquina`), então a discreção não distingue
  nada; os modos são os `2ⁿ` vetores da base (`os_modos_sao_as_palavras`); ler a parte presa na fita em
  prazo polinomial é `AFronteira` (★ `ler_a_onda_presa_na_fita_e_a_fronteira`).
* `decomposicao_funciona_para_onda_presa` → os modos são palavras, não sub-fórmulas
  (`os_modos_sao_as_palavras`); a decomposição verdadeira (por componentes) está em
  `OsTeoremasDaCasaDoQwen`.

Sem sorry, sem axioma novo. `AFronteira` segue [OPEN].
-/

namespace Fronteira418.QWEN.OndaPresa

open Filter Topology Asymptotics

/-! ## 1. A onda contínua -/

/-- Duas vezes derivável em toda a reta. -/
def DuasVezes (f : ℝ → ℝ) : Prop := Differentiable ℝ f ∧ Differentiable ℝ (deriv f)

/-- A equação da onda (Schrödinger estacionária): `−ε² ψ'' + V ψ = E ψ`. -/
def EquacaoDaOnda (ε : ℝ) (V : ℝ → ℝ) (E : ℝ) (ψ : ℝ → ℝ) : Prop :=
  DuasVezes ψ ∧ ∀ x, -(ε ^ 2) * deriv (deriv ψ) x + V x * ψ x = E * ψ x

/-- A equação de Airy: `y'' = t y`. -/
def EquacaoDeAiry (y : ℝ → ℝ) : Prop :=
  DuasVezes y ∧ ∀ t, deriv (deriv y) t = t * y t

/-- A borda (ponto de virada) da energia `E`: `V x₀ = E`. -/
def Borda (V : ℝ → ℝ) (E x₀ : ℝ) : Prop := V x₀ = E

/-- O potencial da borda linear: `E + a (x − x₀)`, borda em `x₀`, inclinação `a`. -/
def potencialLinear (E a x₀ : ℝ) (x : ℝ) : ℝ := E + a * (x - x₀)

/-- A troca de escala: `x ↦ y(κ (x − x₀))`. -/
def escala (κ x₀ : ℝ) (y : ℝ → ℝ) (x : ℝ) : ℝ := y (κ * (x - x₀))

theorem hasDerivAt_afim (κ x₀ x : ℝ) : HasDerivAt (fun x : ℝ => κ * (x - x₀)) κ x := by
  simpa using ((hasDerivAt_id x).sub_const x₀).const_mul κ

theorem differentiable_afim (κ x₀ : ℝ) : Differentiable ℝ (fun x : ℝ => κ * (x - x₀)) :=
  fun x => (hasDerivAt_afim κ x₀ x).differentiableAt

theorem deriv_escala {y : ℝ → ℝ} (hy : Differentiable ℝ y) (κ x₀ : ℝ) :
    deriv (escala κ x₀ y) = fun x => κ * deriv y (κ * (x - x₀)) := by
  funext x
  have h := (hy (κ * (x - x₀))).hasDerivAt.comp x (hasDerivAt_afim κ x₀ x)
  exact h.deriv.trans (mul_comm _ _)

theorem duasVezes_escala {y : ℝ → ℝ} (hy : DuasVezes y) (κ x₀ : ℝ) : DuasVezes (escala κ x₀ y) := by
  refine ⟨?_, ?_⟩
  · show Differentiable ℝ (y ∘ fun x : ℝ => κ * (x - x₀))
    exact hy.1.comp (differentiable_afim κ x₀)
  · rw [deriv_escala hy.1]
    show Differentiable ℝ (fun x => κ * (deriv y ∘ fun x : ℝ => κ * (x - x₀)) x)
    exact (hy.2.comp (differentiable_afim κ x₀)).const_mul κ

theorem deriv2_escala {y : ℝ → ℝ} (hy : DuasVezes y) (κ x₀ : ℝ) :
    deriv (deriv (escala κ x₀ y)) = fun x => κ ^ 2 * deriv (deriv y) (κ * (x - x₀)) := by
  rw [deriv_escala hy.1]
  funext x
  have h := ((hy.2 (κ * (x - x₀))).hasDerivAt.comp x (hasDerivAt_afim κ x₀ x)).const_mul κ
  exact h.deriv.trans (by ring)

/-- ★ **Airy na borda.** Se `y` resolve Airy e `κ³ ε² = a`, então `ψ(x) = y(κ (x − x₀))` resolve a equação da
onda com o potencial da borda linear `E + a (x − x₀)`, na energia `E`. -/
theorem airy_na_borda {ε a κ E x₀ : ℝ} (hκ : κ ^ 3 * ε ^ 2 = a) {y : ℝ → ℝ} (hy : EquacaoDeAiry y) :
    EquacaoDaOnda ε (potencialLinear E a x₀) E (escala κ x₀ y) := by
  refine ⟨duasVezes_escala hy.1 κ x₀, fun x => ?_⟩
  rw [deriv2_escala hy.1 κ x₀]
  simp only [potencialLinear, escala]
  rw [hy.2 (κ * (x - x₀)), ← hκ]
  ring

/-- ★ **A borda linear é Airy (volta).** Toda solução da onda na borda linear, reescalada por
`t ↦ ψ(κ⁻¹ (t + κ x₀))`, resolve Airy. -/
theorem a_borda_linear_e_airy {ε a κ E x₀ : ℝ} (hε : ε ≠ 0) (hκ0 : κ ≠ 0) (hκ : κ ^ 3 * ε ^ 2 = a)
    {ψ : ℝ → ℝ} (hψ : EquacaoDaOnda ε (potencialLinear E a x₀) E ψ) :
    EquacaoDeAiry (escala κ⁻¹ (-(κ * x₀)) ψ) := by
  refine ⟨duasVezes_escala hψ.1 _ _, fun t => ?_⟩
  rw [deriv2_escala hψ.1]
  have h := hψ.2 (κ⁻¹ * (t - -(κ * x₀)))
  simp only [potencialLinear] at h
  simp only [escala]
  have hX : κ⁻¹ * (t - -(κ * x₀)) - x₀ = κ⁻¹ * t := by
    linear_combination x₀ * inv_mul_cancel₀ hκ0
  have e1 : a * (κ⁻¹ * (t - -(κ * x₀)) - x₀) = ε ^ 2 * κ ^ 2 * t := by
    rw [hX, ← hκ]
    linear_combination (ε ^ 2 * κ ^ 2 * t) * mul_inv_cancel₀ hκ0
  have hD : ε ^ 2 * deriv (deriv ψ) (κ⁻¹ * (t - -(κ * x₀))) =
      ε ^ 2 * (κ ^ 2 * t * ψ (κ⁻¹ * (t - -(κ * x₀)))) := by
    linear_combination -h + ψ (κ⁻¹ * (t - -(κ * x₀))) * e1
  have hD' := mul_left_cancel₀ (pow_ne_zero 2 hε) hD
  rw [hD']
  linear_combination (κ⁻¹ * κ + 1) * (t * ψ (κ⁻¹ * (t - -(κ * x₀)))) * inv_mul_cancel₀ hκ0

/-- As duas trocas de escala se desfazem: a correspondência entre as ondas da borda linear e as de
Airy é uma bijeção. -/
theorem as_escalas_se_desfazem {κ x₀ : ℝ} (hκ0 : κ ≠ 0) (ψ y : ℝ → ℝ) :
    escala κ x₀ (escala κ⁻¹ (-(κ * x₀)) ψ) = ψ ∧ escala κ⁻¹ (-(κ * x₀)) (escala κ x₀ y) = y := by
  constructor
  · funext x
    simp only [escala]
    congr 1
    linear_combination x * inv_mul_cancel₀ hκ0
  · funext t
    simp only [escala]
    congr 1
    linear_combination (t + κ * x₀) * mul_inv_cancel₀ hκ0

/-- O `κ` com `κ³ = r` existe para todo real `r` (raiz cúbica real). -/
theorem existe_a_raiz_cubica (r : ℝ) : ∃ κ : ℝ, κ ^ 3 = r := by
  rcases le_or_gt 0 r with h | h
  · exact ⟨r ^ ((3 : ℕ)⁻¹ : ℝ), Real.rpow_inv_natCast_pow h (by norm_num)⟩
  · refine ⟨-((-r) ^ ((3 : ℕ)⁻¹ : ℝ)), ?_⟩
    rw [neg_pow, Real.rpow_inv_natCast_pow (x := -r) (n := 3) (by linarith) (by norm_num)]
    norm_num

/-- A escala de Airy existe para toda inclinação: `κ³ ε² = a`, com `κ ≠ 0` quando `a ≠ 0`. -/
theorem existe_a_escala {ε : ℝ} (hε : ε ≠ 0) (a : ℝ) : ∃ κ : ℝ, κ ^ 3 * ε ^ 2 = a ∧ (a ≠ 0 → κ ≠ 0) := by
  obtain ⟨κ, hκ⟩ := existe_a_raiz_cubica (a / ε ^ 2)
  refine ⟨κ, ?_, ?_⟩
  · rw [hκ]
    exact div_mul_cancel₀ a (pow_ne_zero 2 hε)
  · rintro ha rfl
    apply ha
    have h0 : a / ε ^ 2 = 0 := by rw [← hκ]; ring
    rcases div_eq_zero_iff.mp h0 with h1 | h1
    · exact h1
    · exact absurd h1 (pow_ne_zero 2 hε)

/-- ★ **Perto da borda o poço é linear.** Em toda borda `V x₀ = E` de um potencial derivável em `x₀`,
`V − E = V'(x₀) (x − x₀) + o(x − x₀)`: o que sobra, na borda, é o potencial de Airy. -/
theorem perto_da_borda_o_poco_e_linear {V : ℝ → ℝ} {E x₀ a : ℝ} (hb : Borda V E x₀)
    (hV : HasDerivAt V a x₀) :
    (fun x => (V x - E) - a * (x - x₀)) =o[𝓝 x₀] (fun x => x - x₀) := by
  have h := hasDerivAt_iff_isLittleO.mp hV
  have heq : (fun x' => V x' - V x₀ - (x' - x₀) • a) = (fun x => (V x - E) - a * (x - x₀)) := by
    funext x
    rw [show V x₀ = E from hb, smul_eq_mul]
    ring
  rw [heq] at h
  exact h

/-- O poço confinante: `V` contínuo e `V → +∞` dos dois lados. -/
def PocoConfinante (V : ℝ → ℝ) : Prop :=
  Continuous V ∧ Tendsto V atBot atTop ∧ Tendsto V atTop atTop

/-- ★ **As duas bordas.** Num poço confinante, toda energia acima de um valor do potencial tem uma borda
de cada lado desse ponto. -/
theorem as_duas_bordas {V : ℝ → ℝ} (hV : PocoConfinante V) {xm E : ℝ} (hE : V xm < E) :
    ∃ x₁ x₂, x₁ < xm ∧ xm < x₂ ∧ Borda V E x₁ ∧ Borda V E x₂ := by
  obtain ⟨b, hb1, hb2⟩ :=
    ((hV.2.2.eventually (eventually_gt_atTop E)).and (eventually_gt_atTop xm)).exists
  obtain ⟨a, ha1, ha2⟩ :=
    ((hV.2.1.eventually (eventually_gt_atTop E)).and (eventually_lt_atBot xm)).exists
  obtain ⟨x₂, hx₂, hVx₂⟩ := intermediate_value_Icc hb2.le hV.1.continuousOn ⟨hE.le, hb1.le⟩
  obtain ⟨x₁, hx₁, hVx₁⟩ := intermediate_value_Icc' ha2.le hV.1.continuousOn ⟨hE.le, ha1.le⟩
  refine ⟨x₁, x₂, lt_of_le_of_ne hx₁.2 ?_, lt_of_le_of_ne hx₂.1 ?_, hVx₁, hVx₂⟩
  · intro h
    rw [h] at hVx₁
    linarith
  · intro h
    rw [← h] at hVx₂
    linarith

/-- ★ **Parede: o potencial de Airy não tem poço.** O campo `tem_poco` do Qwen (`∃ x₀, ∀ x, V x ≥ V x₀`)
falha na borda linear com inclinação não nula. -/
theorem o_potencial_de_airy_nao_tem_poco {E a x₀ : ℝ} (ha : a ≠ 0) :
    ¬ ∃ xm, ∀ x, potencialLinear E a x₀ xm ≤ potencialLinear E a x₀ x := by
  rintro ⟨xm, h⟩
  have h1 := h (xm - a)
  simp only [potencialLinear] at h1
  have h2 : 0 < a ^ 2 := lt_of_le_of_ne (sq_nonneg a) (Ne.symm (pow_ne_zero 2 ha))
  nlinarith

/-- A borda de Airy é única em toda energia: o potencial linear tem uma borda só. -/
theorem a_borda_de_airy_e_unica {E a x₀ : ℝ} (ha : a ≠ 0) (E' : ℝ) :
    ∃! x, Borda (potencialLinear E a x₀) E' x := by
  refine ⟨x₀ + (E' - E) / a, ?_, ?_⟩
  · show E + a * (x₀ + (E' - E) / a - x₀) = E'
    rw [add_sub_cancel_left, mul_div_cancel₀ _ ha]
    ring
  · intro y hy
    have hy' : E + a * (y - x₀) = E' := hy
    have h1 : y - x₀ = (E' - E) / a := by
      rw [eq_div_iff ha]
      linear_combination hy'
    linarith

/-- O espectro do potencial de Airy `a x` com uma propriedade `Q` das ondas: as energias com onda que
cumpre `Q`. -/
def EspectroDeAiry (ε a : ℝ) (Q : (ℝ → ℝ) → Prop) : Set ℝ :=
  {E | ∃ ψ, Q ψ ∧ EquacaoDaOnda ε (fun x => a * x) E ψ}

/-- Transladar uma onda de Airy por `c` muda a energia por `a·c`. -/
theorem a_translacao_muda_a_energia {ε a E : ℝ} {ψ : ℝ → ℝ}
    (hψ : EquacaoDaOnda ε (fun x => a * x) E ψ) (c : ℝ) :
    EquacaoDaOnda ε (fun x => a * x) (E + a * c) (escala 1 c ψ) := by
  refine ⟨duasVezes_escala hψ.1 1 c, fun x => ?_⟩
  rw [deriv2_escala hψ.1]
  have h : -(ε ^ 2) * deriv (deriv ψ) (1 * (x - c)) + a * (1 * (x - c)) * ψ (1 * (x - c)) =
      E * ψ (1 * (x - c)) := hψ.2 (1 * (x - c))
  simp only [escala]
  linear_combination h

/-- ★ **Parede: Airy não quantiza.** Para toda propriedade `Q` invariante por translação (não nula, de
quadrado integrável, limitada…), o espectro de Airy com `Q` é vazio ou é a reta inteira: nunca um
conjunto discreto de níveis. -/
theorem o_espectro_de_airy_nao_quantiza {ε a : ℝ} (ha : a ≠ 0) (Q : (ℝ → ℝ) → Prop)
    (hQ : ∀ ψ c, Q ψ → Q (escala 1 c ψ)) (h : (EspectroDeAiry ε a Q).Nonempty) :
    EspectroDeAiry ε a Q = Set.univ := by
  obtain ⟨E, ψ, hQψ, hψ⟩ := h
  refine Set.eq_univ_of_forall fun E' => ?_
  refine ⟨escala 1 ((E' - E) / a) ψ, hQ ψ _ hQψ, ?_⟩
  have h1 := a_translacao_muda_a_energia hψ ((E' - E) / a)
  have hE' : E + a * ((E' - E) / a) = E' := by
    rw [mul_div_cancel₀ _ ha]
    ring
  rw [hE'] at h1
  exact h1

/-! ### A onda presa exata: o poço harmônico -/

/-- A gaussiana `e^{−x²/2ε}`. -/
noncomputable def gaussiana (ε x : ℝ) : ℝ := Real.exp (-(x ^ 2) / (2 * ε))

/-- O primeiro excitado `x e^{−x²/2ε}`. -/
noncomputable def primeiroExcitado (ε x : ℝ) : ℝ := x * gaussiana ε x

theorem hasDerivAt_quadrado (x : ℝ) : HasDerivAt (fun x : ℝ => x ^ 2) (2 * x) x := by
  simpa using hasDerivAt_pow 2 x

theorem hasDerivAt_gaussiana (ε x : ℝ) :
    HasDerivAt (gaussiana ε) (-(x / ε) * gaussiana ε x) x := by
  have h1 : HasDerivAt (fun x : ℝ => -(x ^ 2) / (2 * ε)) (-(x / ε)) x := by
    refine (((hasDerivAt_quadrado x).fun_neg).div_const (2 * ε)).congr_deriv ?_
    rw [neg_div, mul_div_mul_left x ε two_ne_zero]
  refine h1.exp.congr_deriv ?_
  simp only [gaussiana]
  ring

theorem deriv_gaussiana (ε : ℝ) :
    deriv (gaussiana ε) = fun x => -(x / ε) * gaussiana ε x :=
  funext fun x => (hasDerivAt_gaussiana ε x).deriv

theorem hasDerivAt_deriv_gaussiana (ε x : ℝ) :
    HasDerivAt (deriv (gaussiana ε)) (-(1 / ε) * gaussiana ε x + (x / ε) ^ 2 * gaussiana ε x) x := by
  rw [deriv_gaussiana ε]
  have hA : HasDerivAt (fun x : ℝ => -(x / ε)) (-(1 / ε)) x :=
    ((hasDerivAt_id' x).div_const ε).fun_neg
  refine (hA.mul (hasDerivAt_gaussiana ε x)).congr_deriv ?_
  ring

/-- ★ **O estado fundamental do poço harmônico.** `e^{−x²/2ε}` resolve `−ε² ψ'' + x² ψ = ε ψ`. -/
theorem o_estado_fundamental_do_poco_harmonico {ε : ℝ} (hε : 0 < ε) :
    EquacaoDaOnda ε (fun x => x ^ 2) ε (gaussiana ε) := by
  have hε0 : ε ≠ 0 := hε.ne'
  refine ⟨⟨fun x => (hasDerivAt_gaussiana ε x).differentiableAt,
    fun x => (hasDerivAt_deriv_gaussiana ε x).differentiableAt⟩, fun x => ?_⟩
  show -(ε ^ 2) * deriv (deriv (gaussiana ε)) x + x ^ 2 * gaussiana ε x = ε * gaussiana ε x
  rw [(hasDerivAt_deriv_gaussiana ε x).deriv]
  linear_combination (ε * gaussiana ε x - x ^ 2 * gaussiana ε x * (ε * ε⁻¹ + 1)) *
    mul_inv_cancel₀ hε0

theorem hasDerivAt_primeiroExcitado (ε x : ℝ) :
    HasDerivAt (primeiroExcitado ε) ((1 - x ^ 2 / ε) * gaussiana ε x) x := by
  refine ((hasDerivAt_id' x).mul (hasDerivAt_gaussiana ε x)).congr_deriv ?_
  ring

theorem deriv_primeiroExcitado (ε : ℝ) :
    deriv (primeiroExcitado ε) = fun x => (1 - x ^ 2 / ε) * gaussiana ε x :=
  funext fun x => (hasDerivAt_primeiroExcitado ε x).deriv

theorem hasDerivAt_deriv_primeiroExcitado (ε x : ℝ) :
    HasDerivAt (deriv (primeiroExcitado ε)) ((-(3 * x / ε) + x ^ 3 / ε ^ 2) * gaussiana ε x) x := by
  rw [deriv_primeiroExcitado ε]
  have hA : HasDerivAt (fun x : ℝ => 1 - x ^ 2 / ε) (-(2 * x / ε)) x :=
    ((hasDerivAt_quadrado x).div_const ε).const_sub 1
  refine (hA.mul (hasDerivAt_gaussiana ε x)).congr_deriv ?_
  ring

/-- ★ **O primeiro excitado do poço harmônico.** `x e^{−x²/2ε}` resolve `−ε² ψ'' + x² ψ = 3ε ψ`. -/
theorem o_primeiro_excitado_do_poco_harmonico {ε : ℝ} (hε : 0 < ε) :
    EquacaoDaOnda ε (fun x => x ^ 2) (3 * ε) (primeiroExcitado ε) := by
  have hε0 : ε ≠ 0 := hε.ne'
  refine ⟨⟨fun x => (hasDerivAt_primeiroExcitado ε x).differentiableAt,
    fun x => (hasDerivAt_deriv_primeiroExcitado ε x).differentiableAt⟩, fun x => ?_⟩
  show -(ε ^ 2) * deriv (deriv (primeiroExcitado ε)) x + x ^ 2 * primeiroExcitado ε x =
    3 * ε * primeiroExcitado ε x
  rw [(hasDerivAt_deriv_primeiroExcitado ε x).deriv]
  simp only [primeiroExcitado]
  linear_combination (3 * ε * x * gaussiana ε x - x ^ 3 * gaussiana ε x * (ε * ε⁻¹ + 1)) *
    mul_inv_cancel₀ hε0

/-- A gaussiana decai: fora de `[−R, R]` ela fica abaixo de `e^{−R|x|/2ε}`. -/
theorem a_gaussiana_decai {ε R : ℝ} (hε : 0 < ε) {x : ℝ} (hx : R ≤ |x|) :
    gaussiana ε x ≤ Real.exp (-(R * |x|) / (2 * ε)) := by
  unfold gaussiana
  apply Real.exp_le_exp.mpr
  have h2 : 0 < 2 * ε := by linarith
  have h3 : R * |x| ≤ x ^ 2 := by
    rw [← sq_abs]
    nlinarith [abs_nonneg x]
  rw [div_le_div_iff_of_pos_right h2]
  linarith

/-- As duas bordas do poço harmônico na energia `E > 0` são `±√E`, e a inclinação lá é `±2√E ≠ 0`: perto
de cada uma, a onda presa é Airy (`airy_na_borda`, `a_borda_linear_e_airy`). -/
theorem as_bordas_do_poco_harmonico_sao_de_airy {E : ℝ} (hE : 0 < E) :
    Borda (fun x => x ^ 2) E (Real.sqrt E) ∧ Borda (fun x => x ^ 2) E (-Real.sqrt E) ∧
      HasDerivAt (fun x : ℝ => x ^ 2) (2 * Real.sqrt E) (Real.sqrt E) ∧
      HasDerivAt (fun x : ℝ => x ^ 2) (2 * -Real.sqrt E) (-Real.sqrt E) ∧
      2 * Real.sqrt E ≠ 0 := by
  have hs := Real.sqrt_pos.mpr hE
  refine ⟨Real.sq_sqrt hE.le, ?_, hasDerivAt_quadrado _, hasDerivAt_quadrado _,
    mul_ne_zero two_ne_zero hs.ne'⟩
  show (-Real.sqrt E) ^ 2 = E
  rw [neg_sq, Real.sq_sqrt hE.le]

/-- ★ A integral de Bohr–Sommerfeld entre as bordas do poço harmônico: `∫_{−√E}^{√E} √(E − x²) dx = πE/2`. -/
theorem a_integral_entre_as_bordas {E : ℝ} (hE : 0 < E) :
    ∫ x in (-Real.sqrt E)..(Real.sqrt E), Real.sqrt (E - x ^ 2) = Real.pi * E / 2 := by
  have hs : Real.sqrt E ≠ 0 := (Real.sqrt_pos.mpr hE).ne'
  have h1 := intervalIntegral.integral_comp_mul_left (fun x => Real.sqrt (E - x ^ 2)) hs
    (a := -1) (b := 1)
  simp only [mul_neg, mul_one, smul_eq_mul] at h1
  have hpt : ∀ x : ℝ, Real.sqrt (E - (Real.sqrt E * x) ^ 2) = Real.sqrt E * Real.sqrt (1 - x ^ 2) := by
    intro x
    rw [mul_pow, Real.sq_sqrt hE.le, ← Real.sqrt_mul hE.le]
    congr 1
    ring
  have h2 : ∫ x in (-1 : ℝ)..1, Real.sqrt (E - (Real.sqrt E * x) ^ 2) = Real.sqrt E * (Real.pi / 2) := by
    simp_rw [hpt]
    rw [intervalIntegral.integral_const_mul, integral_sqrt_one_sub_sq]
  rw [h2] at h1
  calc ∫ x in (-Real.sqrt E)..(Real.sqrt E), Real.sqrt (E - x ^ 2)
      = Real.sqrt E * ((Real.sqrt E)⁻¹ * ∫ x in (-Real.sqrt E)..(Real.sqrt E), Real.sqrt (E - x ^ 2)) := by
        rw [← mul_assoc, mul_inv_cancel₀ hs, one_mul]
    _ = Real.sqrt E * (Real.sqrt E * (Real.pi / 2)) := by rw [← h1]
    _ = Real.pi * E / 2 := by
        rw [← mul_assoc, Real.mul_self_sqrt hE.le]
        ring

/-- ★ **Bohr–Sommerfeld no poço harmônico.** A condição `∫ √(E − V) = (n + ½) π ε` entre as bordas vale
se e só se `E = (2n + 1) ε`: com `n = 0` e `n = 1` são os dois níveis exatos
(`o_estado_fundamental_do_poco_harmonico`, `o_primeiro_excitado_do_poco_harmonico`). -/
theorem bohr_sommerfeld_no_poco_harmonico {ε E : ℝ} (hE : 0 < E) (n : ℕ) :
    (∫ x in (-Real.sqrt E)..(Real.sqrt E), Real.sqrt (E - x ^ 2)) = ((n : ℝ) + 1 / 2) * Real.pi * ε ↔
      E = (2 * n + 1) * ε := by
  rw [a_integral_entre_as_bordas hE]
  have hπ : Real.pi ≠ 0 := Real.pi_ne_zero
  constructor
  · intro h
    have h' : Real.pi * (E - (2 * n + 1) * ε) = 0 := by linear_combination 2 * h
    rcases mul_eq_zero.mp h' with h0 | h0
    · exact absurd h0 hπ
    · linarith
  · intro h
    rw [h]
    ring

/-! ## 2. A máquina: a solução dela é a onda presa -/

section Maquina

open TGLExt.TraducaoTuring

variable {n : ℕ}

/-- ★ **A solução da máquina.** Em todo ato `k`, a parte nos Nomes fica (é a parte presa) e o resto é a cauda
`(1 − betatgl)ᵏ (v − P v)`. -/
theorem a_solucao_da_maquina (c : TGLExt.TGLCoupling) (φ : Formula n) (v : espacoHilbert n) (k : ℕ) :
    projetorNomes φ ((passo c φ)^[k] v) = projetorNomes φ v ∧
      (passo c φ)^[k] v - projetorNomes φ v =
        (((1 - β_TGL c) ^ k : ℝ) : ℂ) • (v - projetorNomes φ v) := by
  constructor
  · funext x
    rw [passo_iterado]
    by_cases h : lagrangiana φ x (fun _ => 0) = 0
    · simp only [projetorNomes_pos φ _ x h, Pi.add_apply, Pi.smul_apply, Pi.sub_apply, smul_eq_mul,
        sub_self, mul_zero, add_zero]
    · simp only [projetorNomes_neg φ _ x h]
  · rw [passo_iterado, add_sub_cancel_left]

/-- ★ **A lei exata do decaimento**: a distância à parte presa cai como `(1 − betatgl)ᵏ`. -/
theorem a_cauda_cai_exatamente (c : TGLExt.TGLCoupling) (φ : Formula n) (v : espacoHilbert n)
    (x : Fin n → Bool) (k : ℕ) :
    ‖(passo c φ)^[k] v x - projetorNomes φ v x‖ = (1 - β_TGL c) ^ k * ‖v x - projetorNomes φ v x‖ := by
  have hr0 : 0 ≤ 1 - β_TGL c := by linarith [β_TGL_lt_one c]
  rw [passo_iterado]
  simp only [Pi.add_apply, Pi.smul_apply, Pi.sub_apply, smul_eq_mul, add_sub_cancel_left, norm_mul,
    Complex.norm_real, Real.norm_eq_abs, abs_pow, abs_of_nonneg hr0]

/-- ★ **A cauda é normalizável**: a soma dos quadrados das distâncias à parte presa, em todos os atos, é
`‖v − P v‖² / (1 − (1 − betatgl)²)`. -/
theorem a_cauda_e_normalizavel (c : TGLExt.TGLCoupling) (φ : Formula n) (v : espacoHilbert n)
    (x : Fin n → Bool) :
    HasSum (fun k : ℕ => ‖(passo c φ)^[k] v x - projetorNomes φ v x‖ ^ 2)
      (‖v x - projetorNomes φ v x‖ ^ 2 * (1 - (1 - β_TGL c) ^ 2)⁻¹) := by
  have hr1 : (1 - β_TGL c) ^ 2 < 1 := by nlinarith [β_TGL_pos c, β_TGL_lt_one c]
  have hg := (hasSum_geometric_of_lt_one (sq_nonneg (1 - β_TGL c)) hr1).mul_left
    (‖v x - projetorNomes φ v x‖ ^ 2)
  have hfun : (fun k : ℕ => ‖(passo c φ)^[k] v x - projetorNomes φ v x‖ ^ 2) =
      fun k : ℕ => ‖v x - projetorNomes φ v x‖ ^ 2 * ((1 - β_TGL c) ^ 2) ^ k := by
    funext k
    rw [a_cauda_cai_exatamente]
    generalize 1 - β_TGL c = r
    ring
  rw [hfun]
  exact hg

/-- ★ **A parte presa é o Nome.** Há vetor não nulo que a máquina guarda se e só se há Nome. -/
theorem a_parte_presa_e_o_nome (c : TGLExt.TGLCoupling) (φ : Formula n) :
    (∃ w : espacoHilbert n, w ≠ 0 ∧ passo c φ w = w) ↔ ∃ x, lagrangiana φ x (fun _ => 0) = 0 := by
  constructor
  · rintro ⟨w, hw, h⟩
    have hG : geradorTGL c φ w = 0 := by
      funext y
      have hy := congrFun h y
      simp only [passo, Pi.add_apply] at hy
      simp only [Pi.zero_apply]
      linear_combination hy
    have hP := (gerador_anula_so_os_nomes c φ w).mp hG
    obtain ⟨x, hx⟩ := Function.ne_iff.mp hw
    refine ⟨x, ?_⟩
    by_contra hn
    have h1 := congrFun hP x
    rw [projetorNomes_neg φ w x hn] at h1
    exact hx h1.symm
  · rintro ⟨x, hx⟩
    refine ⟨baseComputacional x, ?_, ?_⟩
    · intro h0
      have h1 := congrFun h0 x
      simp [baseComputacional] at h1
    · have h := a_base_e_autovetor c φ x
      rw [if_pos hx, zero_smul] at h
      show baseComputacional x + geradorTGL c φ (baseComputacional x) = baseComputacional x
      rw [h, add_zero]

/-- Sem Nome não há parte presa: tudo é cauda, `Tᵏ v = (1 − betatgl)ᵏ v`. -/
theorem sem_nome_tudo_e_cauda (c : TGLExt.TGLCoupling) (φ : Formula n)
    (h : ∀ x, lagrangiana φ x (fun _ => 0) ≠ 0) (v : espacoHilbert n) (k : ℕ) :
    (passo c φ)^[k] v = (((1 - β_TGL c) ^ k : ℝ) : ℂ) • v := by
  have hP : projetorNomes φ v = 0 := by
    funext x
    exact projetorNomes_neg φ v x (h x)
  rw [passo_iterado, hP, sub_zero, zero_add]

/-- ★ **O espectro da máquina é discreto**: todo autovalor é `1` (e há Nome) ou `1 − betatgl` (e há palavra
que não é Nome). -/
theorem o_espectro_da_maquina (c : TGLExt.TGLCoupling) (φ : Formula n) (w : espacoHilbert n) (μ : ℂ)
    (hw : w ≠ 0) (h : passo c φ w = μ • w) :
    (μ = 1 ∧ ∃ x, lagrangiana φ x (fun _ => 0) = 0) ∨
      (μ = 1 - (β_TGL c : ℂ) ∧ ∃ x, lagrangiana φ x (fun _ => 0) ≠ 0) := by
  have hG : geradorTGL c φ w = (μ - 1) • w := by
    funext y
    have hy := congrFun h y
    simp only [passo, Pi.add_apply, Pi.smul_apply, smul_eq_mul] at hy ⊢
    linear_combination hy
  rcases os_autovalores_do_gerador c φ w (μ - 1) hw hG with ⟨h1, hx⟩ | ⟨h1, hx⟩
  · exact Or.inl ⟨by linear_combination h1, hx⟩
  · exact Or.inr ⟨by linear_combination h1, hx⟩

/-- Os dois níveis: `T² = (2 − betatgl) T − (1 − betatgl)`, isto é, `(T − 1)(T − (1 − betatgl)) = 0`. -/
theorem os_dois_niveis (c : TGLExt.TGLCoupling) (φ : Formula n) (v : espacoHilbert n) :
    passo c φ (passo c φ v) =
      ((2 - β_TGL c : ℝ) : ℂ) • passo c φ v - ((1 - β_TGL c : ℝ) : ℂ) • v := by
  funext x
  by_cases h : lagrangiana φ x (fun _ => 0) = 0
  · simp only [passo, geradorTGL, Pi.add_apply, Pi.sub_apply, Pi.smul_apply, smul_eq_mul,
      projetorNomes_pos φ _ x h]
    push_cast
    ring
  · simp only [passo, geradorTGL, Pi.add_apply, Pi.sub_apply, Pi.smul_apply, smul_eq_mul,
      projetorNomes_neg φ _ x h]
    push_cast
    ring

/-- Os modos da máquina são as `2ⁿ` palavras: cada vetor da base é autovetor do passo, com autovalor `1`
no Nome e `1 − betatgl` fora dele. -/
theorem os_modos_sao_as_palavras (c : TGLExt.TGLCoupling) (φ : Formula n) (x : Fin n → Bool) :
    passo c φ (baseComputacional x) =
      (if lagrangiana φ x (fun _ => 0) = 0 then (1 : ℂ) else 1 - (β_TGL c : ℂ)) •
        baseComputacional x := by
  have h := a_base_e_autovetor c φ x
  show baseComputacional x + geradorTGL c φ (baseComputacional x) = _
  rw [h]
  by_cases hx : lagrangiana φ x (fun _ => 0) = 0
  · rw [if_pos hx, if_pos hx, zero_smul, add_zero, one_smul]
  · rw [if_neg hx, if_neg hx, sub_smul, one_smul, neg_smul, sub_eq_add_neg]

/-- ★ **Longe da borda cai mais rápido.** No fluxo da Lagrangiana, o peso de `k` atos numa palavra com mais
cláusulas violadas (mais longe da borda `H = 0`) é menor. -/
theorem longe_da_borda_cai_mais_rapido (c : TGLExt.TGLCoupling) (φ : Formula n) (x y : Fin n → Bool)
    (h : lagrangiana φ x (fun _ => 0) ≤ lagrangiana φ y (fun _ => 0)) (k : ℕ) :
    ((1 - β_TGL c) ^ lagrangiana φ y (fun _ => 0)) ^ k ≤
      ((1 - β_TGL c) ^ lagrangiana φ x (fun _ => 0)) ^ k := by
  have h0 : 0 < 1 - β_TGL c := by linarith [β_TGL_lt_one c]
  have h1 : 1 - β_TGL c ≤ 1 := by linarith [β_TGL_pos c]
  exact pow_le_pow_left₀ (Real.rpow_nonneg h0.le _) (Real.rpow_le_rpow_of_exponent_ge h0 h1 h) k

/-- ★ **A borda da máquina.** A resolução de `n` bits (o referencial) vale no ato `k` se e só se `k` passou do
ato da fronteira, e esse ato é `⌊n ln 2 / (−ln(1 − betatgl))⌋₊ + 1`: linear em `n`. -/
theorem a_borda_da_maquina (n : ℕ) (c : TGLExt.TGLCoupling) (k : ℕ) :
    (Fronteira418.OperadorDaFronteira.Referencial n (Fronteira418.OperadorDaFronteira.passo c) k ↔
        Fronteira418.OperadorDaFronteira.atoDaFronteira n c ≤ k) ∧
      Fronteira418.OperadorDaFronteira.atoDaFronteira n c =
        ⌊((n : ℝ) * Real.log 2) / (-Real.log (Fronteira418.OperadorDaFronteira.passo c))⌋₊ + 1 :=
  ⟨Fronteira418.OperadorDaFronteira.o_referencial_sse (n := n) c k,
    Fronteira418.OperadorDaFronteira.o_ato_da_fronteira_fechado n c⟩

/-- ★ **Parede: o eco só fecha no Nome.** `Tᵏ⁺¹ v = Tᵏ v` se e só se `v` já está nos Nomes. A curva do Qwen
(`∃ n, Tⁿ s = Tⁿ⁺¹ s`) não fecha antes de se ter o Nome. -/
theorem o_eco_so_fecha_no_nome (c : TGLExt.TGLCoupling) (φ : Formula n) (v : espacoHilbert n) (k : ℕ) :
    (passo c φ)^[k + 1] v = (passo c φ)^[k] v ↔ projetorNomes φ v = v := by
  rw [passo_iterado, passo_iterado]
  constructor
  · intro h
    have hr : ((1 - β_TGL c) ^ (k + 1) : ℝ) ≠ (1 - β_TGL c) ^ k := by
      intro he
      rw [pow_succ] at he
      have hk : (1 - β_TGL c) ^ k ≠ 0 := pow_ne_zero _ (by linarith [β_TGL_lt_one c])
      have h1 := mul_left_cancel₀ hk (he.trans (mul_one _).symm)
      linarith [β_TGL_pos c]
    funext x
    have hx := congrFun h x
    simp only [Pi.add_apply, Pi.smul_apply, Pi.sub_apply, smul_eq_mul] at hx
    have h2 : ((((1 - β_TGL c) ^ (k + 1) : ℝ) : ℂ) - (((1 - β_TGL c) ^ k : ℝ) : ℂ)) *
        (v x - projetorNomes φ v x) = 0 := by
      linear_combination hx
    rcases mul_eq_zero.mp h2 with h0 | h0
    · exact absurd (Complex.ofReal_injective (sub_eq_zero.mp h0)) hr
    · exact (sub_eq_zero.mp h0).symm
  · intro h
    rw [h]
    simp

/-- ★ **Parede: ler a onda presa na fita é a fronteira.** A parte presa existe se e só se a Lagrangiana tem
zero (`a_parte_presa_e_o_nome`); escrever esse bit na fita, lendo só a fórmula, em prazo polinomial, é
`AFronteira`. -/
theorem ler_a_onda_presa_na_fita_e_a_fronteira :
    Nonempty (Turing.TM2ComputableInPolyTime TGLExt.AFronteiraNaLinguaClassica.codificaSoFormula
      TGLExt.APonteAoTM2.codificaSaida zeroDaLagrangiana) ↔
      TGLExt.AFronteiraNaLinguaClassica.AFronteira :=
  a_lagrangiana_na_fita_e_a_fronteira

end Maquina

end Fronteira418.QWEN.OndaPresa
