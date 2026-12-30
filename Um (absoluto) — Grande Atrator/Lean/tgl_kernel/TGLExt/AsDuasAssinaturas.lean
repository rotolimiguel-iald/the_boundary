import TGLExt.ALagrangianaCompletaEmH4

set_option autoImplicit false

/-!
# As duas assinaturas escrevem o mesmo setor do campo de fronteira

`TGLExt.ALagrangianaCompletaEmH4` escreve a métrica de Minkowski como `eta = diag(−1, 1, 1, 1)` e o
termo cinético de `Ψ` com sinal `−`. Aqui `etaMais = diag(1, −1, −1, −1)`, com a mesma moldura `e`:

* `etaMais_eq_neg_eta`: `etaMais = −eta`.
* `gInvMais_eq_neg`: `gInvMais q μ ν = −gInv q μ ν`.
* `um_indice_levantado_troca_o_sinal`: `∑ μ ν, gInvMais q μ ν · T μ ν = −∑ μ ν, gInv q μ ν · T μ ν`.
* `dois_indices_levantados_nao_trocam`: `quadradoMais q T = quadrado q T`.
* ★ `o_cinetico_nas_duas_assinaturas`: o termo cinético de `Ψ` com sinal `+` e `etaMais` é o
  termo com sinal `−` e `eta`.
* ★ `o_campo_nas_duas_assinaturas`: `LCampoMais a q = LCampo a q`.

`raizG q = |det e|⁻¹` não usa a métrica de Minkowski e é a mesma nas duas escritas.
O escalar de Ricci `q.R` é dado do ponto: este módulo não o toca. Com o mesmo tensor de Riemann,
o escalar de Ricci troca de sinal quando a métrica troca de sinal [KNOWN]; o sinal do setor
gravitacional em cada assinatura fica com essa convenção. Sem sorry, sem axiom.
-/

namespace TGLExt.AsDuasAssinaturas

open Matrix
open TGLExt.ALagrangianaCompletaEmH4

variable {N d : ℕ}

/-- [DEF] A métrica de Minkowski `(+, −, −, −)`. -/
def etaMais : Matrix (Fin 4) (Fin 4) ℝ := diagonal ![1, -1, -1, -1]

/-- `etaMais = −eta`. -/
theorem etaMais_eq_neg_eta : etaMais = -eta := by
  unfold etaMais eta
  rw [diagonal_neg]
  refine congrArg diagonal ?_
  ext i
  fin_cases i <;> simp

/-- [DEF] A métrica inversa `g₊^{μν} = e^μ_a η₊^{ab} e^ν_b`, com a mesma moldura. -/
def gInvMais (q : Campos N d) (μ ν : Fin 4) : ℝ := ∑ a, q.e μ a * etaMais a a * q.e ν a

/-- Com a mesma moldura, `gInvMais q μ ν = −gInv q μ ν`. -/
theorem gInvMais_eq_neg (q : Campos N d) (μ ν : Fin 4) : gInvMais q μ ν = -gInv q μ ν := by
  unfold gInvMais gInv
  rw [etaMais_eq_neg_eta, ← Finset.sum_neg_distrib]
  refine Finset.sum_congr rfl fun a _ => ?_
  simp only [Matrix.neg_apply]
  ring

/-- Uma contração com um índice levantado troca de sinal com a assinatura. -/
theorem um_indice_levantado_troca_o_sinal (q : Campos N d) (T : Fin 4 → Fin 4 → ℝ) :
    ∑ μ, ∑ ν, gInvMais q μ ν * T μ ν = -∑ μ, ∑ ν, gInv q μ ν * T μ ν := by
  simp only [gInvMais_eq_neg, neg_mul, Finset.sum_neg_distrib]

/-- [DEF] `T_{μν} T^{μν}` com a métrica inversa `gInvMais`. -/
def quadradoMais (q : Campos N d) (T : Fin 4 → Fin 4 → ℝ) : ℝ :=
  ∑ μ, ∑ ν, ∑ μ', ∑ ν', gInvMais q μ μ' * gInvMais q ν ν' * T μ ν * T μ' ν'

/-- Uma contração com dois índices levantados é a mesma nas duas assinaturas. -/
theorem dois_indices_levantados_nao_trocam (q : Campos N d) (T : Fin 4 → Fin 4 → ℝ) :
    quadradoMais q T = quadrado q T := by
  unfold quadradoMais quadrado
  simp only [gInvMais_eq_neg, neg_mul_neg]

/-- ★ O termo cinético de `Ψ` com sinal `+` em `(+, −, −, −)` é o termo com sinal `−` em
    `(−, +, +, +)`. -/
theorem o_cinetico_nas_duas_assinaturas (q : Campos N d) :
    ∑ μ, ∑ ν, gInvMais q μ ν * prod (q.dPsi μ) (q.dPsi ν)
      = -∑ μ, ∑ ν, gInv q μ ν * prod (q.dPsi μ) (q.dPsi ν) :=
  um_indice_levantado_troca_o_sinal q fun μ ν => prod (q.dPsi μ) (q.dPsi ν)

/-- [DEF] O setor do campo de fronteira em `(+, −, −, −)`:
    `−¼Φ² + g₊^{μν}Re⟨∇_μΨ, ∇_νΨ⟩ − m²|Ψ|² − betatgl·⟨Ψ, KΨ⟩`. -/
noncomputable def LCampoMais (a : Acao d) (q : Campos N d) : ℝ :=
  -(1 / 4) * quadradoMais q (Phi q) + ∑ μ, ∑ ν, gInvMais q μ ν * prod (q.dPsi μ) (q.dPsi ν)
    - a.mPsi ^ 2 * prod q.Psi q.Psi - a.betatgl * media a.K q.Psi

/-- ★ As duas escritas do setor do campo de fronteira são a mesma função dos campos. -/
theorem o_campo_nas_duas_assinaturas (a : Acao d) (q : Campos N d) :
    LCampoMais a q = LCampo a q := by
  unfold LCampoMais LCampo
  rw [dois_indices_levantados_nao_trocam, o_cinetico_nas_duas_assinaturas]
  ring

end TGLExt.AsDuasAssinaturas
