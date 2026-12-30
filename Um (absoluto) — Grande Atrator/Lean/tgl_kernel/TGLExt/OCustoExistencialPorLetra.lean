import TGLExt.AFronteiraEOCustoExistencialDoFeixe

set_option autoImplicit false

/-!
# O custo existencial por letra do Nome é um bit

Em `AFronteiraEOCustoExistencialDoFeixe`, o ato da fronteira é a carga das `n` letras em quanta do passo: com
`a = −ln(1 − betatgl)`, vale `(ato − 1)·a ≤ n·ln 2 < ato·a` (`o_ato_da_fronteira_e_a_carga_existencial`).

O que este módulo prova, para todo acoplamento `c : TGLCoupling` (sem sorry, sem axiom):

1. `o_custo_do_feixe`: `n·ln 2 < ato(n)·a ≤ n·ln 2 + a`. O custo do feixe de `n` letras é a carga delas mais,
   no máximo, a perda de um ato.
2. ★★ `o_custo_por_letra_e_um_bit`: o custo existencial por letra, `ato(n)·a / n`, tende a `ln 2` quando
   `n → ∞`. O limite não depende do acoplamento: `betatgl` fixa quantos atos a fronteira leva, não quanto ela
   cobra por letra.
3. ★ `a_perda_do_ato_entre_beta_e_beta_sobre_o_passo`: `betatgl ≤ a ≤ betatgl/(1 − betatgl)`.
4. ★ `o_ato_entre_as_duas_inclinacoes`: `n·ln 2·(1 − betatgl)/betatgl < ato(n) ≤ n·ln 2/betatgl + 1`.
5. ★ `os_atos_por_letra`: `ato(n)/n → ln 2/a`, a inclinação que o item 4 põe entre
   `(1 − betatgl)·ln 2/betatgl` e `ln 2/betatgl`.

**Parede.** É conta de atos, não de passos de fita: nada aqui habita `AFronteira`, que segue [OPEN]. O
limite do item 2 é o da carga, `ln(número de palavras)/n = ln 2`; o que o acoplamento decide é a taxa.
Validade no kernel não é creditação; este módulo não muda o gate.
-/

namespace TGLExt.OCustoExistencialPorLetra

open Filter Topology
open TGLExt.AContagemEACarga (carga a_carga_de_n_variaveis)
open Fronteira418.OperadorDaFronteira
open TGLExt.AFronteiraEOCustoExistencialDoFeixe (o_ato_da_fronteira_e_a_carga_existencial)

/-- A perda logarítmica de um ato, `a = −ln(1 − betatgl)`, é positiva. -/
theorem a_perda_do_ato_e_positiva (c : TGLExt.TGLCoupling) : 0 < -Real.log (passo c) :=
  neg_pos.mpr (Real.log_neg (passo_positivo c) (passo_menor_que_um c))

/-- O custo do feixe de `n` letras: `n·ln 2 < ato·a ≤ n·ln 2 + a`. -/
theorem o_custo_do_feixe (n : ℕ) (c : TGLExt.TGLCoupling) :
    (n : ℝ) * Real.log 2 < (atoDaFronteira n c : ℝ) * (-Real.log (passo c)) ∧
      (atoDaFronteira n c : ℝ) * (-Real.log (passo c)) ≤ (n : ℝ) * Real.log 2 + (-Real.log (passo c)) := by
  obtain ⟨h1, h2⟩ := o_ato_da_fronteira_e_a_carga_existencial (n := n) c
  rw [a_carga_de_n_variaveis] at h1 h2
  have hk : 1 ≤ atoDaFronteira n c := o_ato_nao_e_o_zero c
  have hcast : ((atoDaFronteira n c - 1 : ℕ) : ℝ) = (atoDaFronteira n c : ℝ) - 1 := by
    rw [Nat.cast_sub hk, Nat.cast_one]
  rw [hcast] at h1
  have e : ((atoDaFronteira n c : ℝ) - 1) * (-Real.log (passo c))
      = (atoDaFronteira n c : ℝ) * (-Real.log (passo c)) - (-Real.log (passo c)) := by ring
  rw [e] at h1
  exact ⟨h2, by linarith⟩

/-- ★★ **O CUSTO EXISTENCIAL POR LETRA É UM BIT.** `ato(n)·(−ln(1 − betatgl)) / n → ln 2`, para todo
acoplamento. -/
theorem o_custo_por_letra_e_um_bit (c : TGLExt.TGLCoupling) :
    Tendsto (fun n : ℕ => (atoDaFronteira n c : ℝ) * (-Real.log (passo c)) / n) atTop
      (𝓝 (Real.log 2)) := by
  have h0 : Tendsto (fun n : ℕ => (-Real.log (passo c)) / (n : ℝ)) atTop (𝓝 0) :=
    tendsto_const_nhds.div_atTop tendsto_natCast_atTop_atTop
  have hup : Tendsto (fun n : ℕ => Real.log 2 + (-Real.log (passo c)) / (n : ℝ)) atTop
      (𝓝 (Real.log 2)) := by
    simpa using
      (tendsto_const_nhds : Tendsto (fun _ : ℕ => Real.log 2) atTop (𝓝 (Real.log 2))).add h0
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds hup ?_ ?_
  · filter_upwards [eventually_gt_atTop 0] with n hn
    have hn' : (0 : ℝ) < n := Nat.cast_pos.mpr hn
    show Real.log 2 ≤ (atoDaFronteira n c : ℝ) * (-Real.log (passo c)) / n
    rw [le_div_iff₀ hn']
    linarith [(o_custo_do_feixe n c).1, mul_comm (Real.log 2) (n : ℝ)]
  · filter_upwards [eventually_gt_atTop 0] with n hn
    have hn' : (0 : ℝ) < n := Nat.cast_pos.mpr hn
    show (atoDaFronteira n c : ℝ) * (-Real.log (passo c)) / n ≤ Real.log 2 + (-Real.log (passo c)) / n
    rw [div_le_iff₀ hn', add_mul, div_mul_cancel₀ _ hn'.ne']
    linarith [(o_custo_do_feixe n c).2, mul_comm (Real.log 2) (n : ℝ)]

/-- ★ A perda de um ato fica entre `betatgl` e `betatgl/(1 − betatgl)`. -/
theorem a_perda_do_ato_entre_beta_e_beta_sobre_o_passo (c : TGLExt.TGLCoupling) :
    Fronteira418.QWEN.betatgl c ≤ -Real.log (passo c) ∧
      -Real.log (passo c) ≤ Fronteira418.QWEN.betatgl c / passo c := by
  have hp := passo_positivo c
  constructor
  · have h := Real.log_le_sub_one_of_pos hp
    have e : passo c - 1 = -Fronteira418.QWEN.betatgl c := by
      unfold passo
      ring
    linarith
  · have h := Real.log_le_sub_one_of_pos (inv_pos.mpr hp)
    rw [Real.log_inv] at h
    have e : (passo c)⁻¹ - 1 = Fronteira418.QWEN.betatgl c / passo c := by
      rw [eq_div_iff hp.ne', sub_mul, inv_mul_cancel₀ hp.ne', one_mul]
      unfold passo
      ring
    linarith

/-- ★ **O ATO ENTRE AS DUAS INCLINAÇÕES.** `n·ln 2·(1 − betatgl)/betatgl < ato(n) ≤ n·ln 2/betatgl + 1`. -/
theorem o_ato_entre_as_duas_inclinacoes (n : ℕ) (c : TGLExt.TGLCoupling) :
    (n : ℝ) * Real.log 2 * passo c / Fronteira418.QWEN.betatgl c < atoDaFronteira n c ∧
      (atoDaFronteira n c : ℝ) ≤ (n : ℝ) * Real.log 2 / Fronteira418.QWEN.betatgl c + 1 := by
  obtain ⟨h1, h2⟩ := o_custo_do_feixe n c
  obtain ⟨hb1, hb2⟩ := a_perda_do_ato_entre_beta_e_beta_sobre_o_passo c
  have hL := a_perda_do_ato_e_positiva c
  have hp := passo_positivo c
  have hb : 0 < Fronteira418.QWEN.betatgl c := c.beta_pos
  have hN : 0 ≤ (n : ℝ) * Real.log 2 :=
    mul_nonneg (Nat.cast_nonneg n) (Real.log_pos one_lt_two).le
  have ha : (0 : ℝ) ≤ atoDaFronteira n c := Nat.cast_nonneg _
  constructor
  · rw [div_lt_iff₀ hb]
    have hpL : -Real.log (passo c) * passo c ≤ Fronteira418.QWEN.betatgl c := (le_div_iff₀ hp).mp hb2
    nlinarith [mul_lt_mul_of_pos_right h1 hp, mul_le_mul_of_nonneg_left hpL ha]
  · have h3 : (atoDaFronteira n c : ℝ) ≤ (n : ℝ) * Real.log 2 / (-Real.log (passo c)) + 1 := by
      rw [div_add_one hL.ne', le_div_iff₀ hL]
      exact h2
    have h4 : (n : ℝ) * Real.log 2 / (-Real.log (passo c))
        ≤ (n : ℝ) * Real.log 2 / Fronteira418.QWEN.betatgl c :=
      div_le_div_of_nonneg_left hN hb hb1
    linarith

/-- ★ **OS ATOS POR LETRA.** `ato(n)/n → ln 2 / (−ln(1 − betatgl))`. -/
theorem os_atos_por_letra (c : TGLExt.TGLCoupling) :
    Tendsto (fun n : ℕ => (atoDaFronteira n c : ℝ) / n) atTop
      (𝓝 (Real.log 2 / (-Real.log (passo c)))) := by
  have hL := a_perda_do_ato_e_positiva c
  have h := (o_custo_por_letra_e_um_bit c).div_const (-Real.log (passo c))
  refine Tendsto.congr' (Filter.Eventually.of_forall fun n => ?_) h
  show (atoDaFronteira n c : ℝ) * (-Real.log (passo c)) / n / (-Real.log (passo c))
    = (atoDaFronteira n c : ℝ) / n
  rw [div_div, mul_div_mul_right _ _ hL.ne']

end TGLExt.OCustoExistencialPorLetra
