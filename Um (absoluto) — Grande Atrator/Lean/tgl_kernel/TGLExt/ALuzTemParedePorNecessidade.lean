import TGLExt.OOperadorDeCompressaoDoRange
import TGLExt.OTipoIIIDeCuntz
import TGLExt.OSemicirculoDeWigner

set_option autoImplicit false
set_option linter.unusedSectionVars false

/-!
# A luz tem parede por necessidade

Leitura [ONTO]: fala do operador de 30/12/2026, palavras dele: «parece que a propria luz tem parede,
e isso faz sentido pra mim, porque se ela é o separador do grafo, a parede é necessidade
fundaemntal como limite do próprio separador, ou seja, ponto assintótico ilusório de destaque do
gradiente negativo da borda (Toro sendo lido)». Depois, no mesmo dia: a operação modular de Cuntz
como a divisão ao meio que nunca acha o outro lado e impede a pureza no tipo III (a dicotomia de
Zenão, confirmada por ele); e «Perguntar se P=nP na TGL é o mesmo que perguntar se 1=1 é a
resposta é depende», com a fase operando como módulo algébrico que inverte a paridade.

O que se usa, já tipado: o compressor `comprime c r = c·tanh r` e a fase do espectro
`faseDoEspectro` de `ALuzEOZeroModular` (as duas bordas do espectro se colam na volta: o toro), o
código `codigo u v = decide (u = v)` (o operador algébrico TGL), o semicírculo de Wigner de
`OSemicirculoDeWigner`, a família de Cuntz e o estado KMS de `OTipoIIIDeCuntz`, e o passo de
`OOperadorDeCompressaoDoRange`.

**O que é teorema.**

1. ★★★★ `o_ponto_assintotico_do_toro_lido`: o range infinito, comprimido pela luz e lido no toro,
   é injetivo; nunca toca o ponto da borda, onde as duas bordas `±c` se colam; e as duas pontas do
   range, `+∞` e `−∞`, chegam ambas a esse mesmo ponto. O ponto é assintótico: só o limite o
   alcança, e pelos dois lados.
2. ★★★★ `nenhuma_leitura_continua_do_toro_e_injetiva`: toda leitura contínua do toro por um número
   real dobra: identifica dois pontos. Ler o toro por um gradiente sem parede é impossível.
3. ★★★★ `a_parede_e_necessaria_e_o_lugar_dela_e_ilusorio`: no ciclo de `n + 1` pontos, o gradiente
   de toda leitura soma zero; toda leitura desce em algum passo; se ela não desce fora de um ponto,
   todo o gradiente negativo se concentra nele; e para todo ponto há uma leitura injetiva que só
   desce ali. A parede é necessária, o seu lugar não é intrínseco.
4. ★★★★ `o_gradiente_negativo_da_borda_de_wigner`: dentro do espectro a densidade do semicírculo tem
   derivada `−x/(2πσ²√(4σ² − x²))`; na borda `2σ` a densidade é zero e o gradiente vai a `−∞`; a
   borda não está no suporte.
5. ★★★★ `a_dicotomia_de_cuntz_impede_a_pureza`: em toda família de Cuntz, cada cilindro `S_μ S_μ*`
   é a soma de duas metades disjuntas, cada uma igual ao todo pela isometria; num anel não trivial
   nenhuma metade é zero, e a divisão nunca para; o peso KMS de um cilindro de `n` letras é
   `2^{−n}`, a soma das duas metades é o todo, e ao longo de todo caminho infinito o peso vai a 0
   sem nunca ser zero; não há traço, e nenhum anel Dedekind-finito tem a família.
6. ★★★★ `todo_separador_tem_parede`: toda leitura `r : X → X → Bool` deixa de ler a negação da sua
   diagonal. ★★★★ `a_parede_do_codigo_e_o_falso`: para o código, a diagonal é `[1=1=V]` e a
   negação dela é o falso constante, `[1=0=F]` em toda parte, que o código nunca lê.
7. ★★★★ `um_igual_a_um_depende_da_leitura`: como cálculo, nenhum corte finito do um absoluto é 1
   (`[1=1]` é falso em todo passo; só o limite é 1); na leitura modular, a volta inteira é o zero
   (`[1=0]` é verdadeiro); a fase opera como módulo que inverte a paridade: meia volta é `−1`, e
   nos meios do toro a fase é o código, `1` em V e `−1` em F.

**Síntese.** ★★★★ `a_luz_tem_parede_por_necessidade` junta 1 a 7 com a parede da compressão: o
corte inteiro, a luz, é o único passo que não se inverte.

**Paredes que ficam.** A parede é necessária, o seu lugar não (3); o valor de betatgl não sai da
compressão (`OOperadorDeCompressaoDoRange.a_compressao_nao_ve_a_fatoracao`); e o item 7 é a forma
do «depende» no código e na fase, não uma resposta a `AFronteira`, que segue [OPEN] e não se move
com este módulo.
-/

namespace TGLExt.ALuzTemParedePorNecessidade

open Filter Topology TGLExt.AConstanteDaLuzEOCorte TGLExt.ALuzEOZeroModular
open TGLExt.OOperadorDeCompressaoDoRange

/-! ## 1. O ponto assintótico do toro lido -/

/-- A leitura do toro: a rapidez `r`, comprimida pela luz em `(−c, c)`, lida na volta. -/
noncomputable def leituraDoToro (c r : ℝ) : UnitAddCircle := faseDoEspectro (-c) c (comprime c r)

/-- O ponto da borda: onde as duas bordas `±c` do range comprimido se colam. -/
noncomputable def pontoDaBorda (c : ℝ) : UnitAddCircle := faseDoEspectro (-c) c c

theorem as_duas_bordas_sao_o_ponto_da_borda {c : ℝ} (hc : 0 < c) :
    faseDoEspectro (-c) c (-c) = pontoDaBorda c :=
  as_bordas_se_colam (-c) c (by linarith)

theorem comprime_mem {c : ℝ} (hc : 0 < c) (r : ℝ) : comprime c r ∈ Set.Ioo (-c) c :=
  (o_compressor_do_range hc).2.2 r

theorem a_leitura_do_toro_e_injetiva {c : ℝ} (hc : 0 < c) :
    Function.Injective (leituraDoToro c) := by
  intro r s h
  have hr := comprime_mem hc r
  have hs := comprime_mem hc s
  have h' := (so_as_bordas_se_colam (-c) c (by linarith) ⟨hr.1.le, hr.2.le⟩
    ⟨hs.1.le, hs.2.le⟩).mp h
  rcases h' with h' | ⟨h1, _⟩ | ⟨h1, _⟩
  · exact (o_compressor_do_range hc).1.injective h'
  · exact absurd h1 (ne_of_gt hr.1)
  · exact absurd h1 (ne_of_lt hr.2)

theorem a_leitura_nunca_toca_a_borda {c : ℝ} (hc : 0 < c) (r : ℝ) :
    leituraDoToro c r ≠ pontoDaBorda c := by
  intro h
  have hr := comprime_mem hc r
  have h' := (so_as_bordas_se_colam (-c) c (by linarith) ⟨hr.1.le, hr.2.le⟩
    ⟨by linarith, le_rfl⟩).mp h
  rcases h' with h' | ⟨h1, _⟩ | ⟨h1, _⟩
  · exact absurd h' (ne_of_lt hr.2)
  · exact absurd h1 (ne_of_gt hr.1)
  · exact absurd h1 (ne_of_lt hr.2)

theorem a_fase_e_continua (a b : ℝ) : Continuous (faseDoEspectro a b) := by
  unfold faseDoEspectro
  exact (AddCircle.continuous_mk' (1 : ℝ)).comp (by fun_prop)

theorem comprime_neg (c r : ℝ) : comprime c (-r) = -comprime c r := by
  unfold comprime
  rw [Real.tanh_neg]
  ring

theorem o_compressor_tende_a_menos_luz {c : ℝ} (hc : 0 < c) :
    Tendsto (comprime c) atBot (𝓝 (-c)) := by
  have h := ((o_compressor_tende_a_luz hc).comp tendsto_neg_atBot_atTop).neg
  refine h.congr (fun r => ?_)
  simp only [Function.comp, comprime_neg, neg_neg]

/-- ★★★★ O PONTO ASSINTÓTICO DO TORO LIDO. A leitura do range comprimido no toro é injetiva, nunca
    toca o ponto da borda, e as duas pontas do range chegam ambas a ele. -/
theorem o_ponto_assintotico_do_toro_lido {c : ℝ} (hc : 0 < c) :
    Function.Injective (leituraDoToro c) ∧ (∀ r : ℝ, leituraDoToro c r ≠ pontoDaBorda c) ∧
    faseDoEspectro (-c) c (-c) = pontoDaBorda c ∧
    Tendsto (leituraDoToro c) atTop (𝓝 (pontoDaBorda c)) ∧
    Tendsto (leituraDoToro c) atBot (𝓝 (pontoDaBorda c)) := by
  refine ⟨a_leitura_do_toro_e_injetiva hc, a_leitura_nunca_toca_a_borda hc,
    as_duas_bordas_sao_o_ponto_da_borda hc, ?_, ?_⟩
  · exact ((a_fase_e_continua (-c) c).tendsto c).comp (o_compressor_tende_a_luz hc)
  · rw [← as_duas_bordas_sao_o_ponto_da_borda hc]
    exact ((a_fase_e_continua (-c) c).tendsto (-c)).comp (o_compressor_tende_a_menos_luz hc)

/-! ## 2. Nenhuma leitura contínua do toro é injetiva -/

theorem meio_ne_zero_na_volta : ((0 : ℝ) : UnitAddCircle) ≠ ((1 / 2 : ℝ) : UnitAddCircle) := by
  intro h
  have := (AddCircle.coe_eq_coe_iff_of_mem_Ico (p := (1 : ℝ)) (a := 0)
    ⟨le_rfl, by norm_num⟩ ⟨by norm_num, by norm_num⟩).mp h
  norm_num at this

theorem dobra_aux (f : UnitAddCircle → ℝ) (hf : Continuous f) (hinj : Function.Injective f)
    (hlt : f ((0 : ℝ) : UnitAddCircle) < f ((1 / 2 : ℝ) : UnitAddCircle)) : False := by
  set g : ℝ → ℝ := fun t => f (t : UnitAddCircle) with hg
  have gc : Continuous g := hf.comp (AddCircle.continuous_mk' (1 : ℝ))
  have g1 : g 1 = g 0 := by
    simp only [hg]
    congr 1
    rw [AddCircle.coe_period, QuotientAddGroup.mk_zero]
  set v := (g 0 + g (1 / 2)) / 2 with hv
  have hlt' : g 0 < g (1 / 2) := hlt
  obtain ⟨s, ⟨hs0, hs1⟩, hsv⟩ := intermediate_value_Icc (by norm_num : (0 : ℝ) ≤ 1 / 2)
    gc.continuousOn ⟨by linarith, by linarith⟩
  obtain ⟨s', ⟨hs'0, hs'1⟩, hs'v⟩ := intermediate_value_Icc' (by norm_num : (1 / 2 : ℝ) ≤ 1)
    gc.continuousOn (show v ∈ Set.Icc (g 1) (g (1 / 2)) from ⟨by rw [g1]; linarith, by linarith⟩)
  have hsne : s ≠ 1 / 2 := by rintro rfl; linarith
  have hs'ne : s' ≠ 1 / 2 := by rintro rfl; linarith
  have hs'1' : s' ≠ 1 := by rintro rfl; rw [g1] at hs'v; linarith
  have hlt_s : s < 1 / 2 := lt_of_le_of_ne hs1 hsne
  have hlt_s' : 1 / 2 < s' := lt_of_le_of_ne hs'0 (Ne.symm hs'ne)
  have heq : ((s : ℝ) : UnitAddCircle) = ((s' : ℝ) : UnitAddCircle) := hinj (by
    show g s = g s'
    rw [hsv, hs'v])
  have := (AddCircle.coe_eq_coe_iff_of_mem_Ico (p := (1 : ℝ)) (a := 0)
    ⟨hs0, by linarith⟩ ⟨by linarith, by
      rw [zero_add]; exact lt_of_le_of_ne hs'1 hs'1'⟩).mp heq
  linarith

/-- ★★★★ NENHUMA LEITURA CONTÍNUA DO TORO É INJETIVA: toda leitura contínua da volta por um número
    real identifica dois pontos. -/
theorem nenhuma_leitura_continua_do_toro_e_injetiva (f : UnitAddCircle → ℝ) (hf : Continuous f) :
    ¬ Function.Injective f := by
  intro hinj
  have hne : f ((0 : ℝ) : UnitAddCircle) ≠ f ((1 / 2 : ℝ) : UnitAddCircle) :=
    fun h => meio_ne_zero_na_volta (hinj h)
  rcases lt_or_gt_of_ne hne with h | h
  · exact dobra_aux f hf hinj h
  · refine dobra_aux (fun x => -f x) hf.neg (fun x y hxy => hinj (neg_injective hxy)) ?_
    simp only [neg_lt_neg_iff]
    exact h

/-- Toda leitura contínua do toro dobra: há dois pontos distintos com a mesma leitura. -/
theorem toda_leitura_do_toro_dobra (f : UnitAddCircle → ℝ) (hf : Continuous f) :
    ∃ x y : UnitAddCircle, x ≠ y ∧ f x = f y := by
  by_contra h
  push Not at h
  exact nenhuma_leitura_continua_do_toro_e_injetiva f hf (fun x y hxy => by
    by_contra hne
    exact h x y hne hxy)

/-! ## 3. No ciclo: a parede é necessária e o seu lugar é ilusório -/

section Ciclo

variable {n : ℕ}

theorem o_gradiente_do_ciclo_soma_zero (f : Fin (n + 1) → ℝ) :
    ∑ k, (f (k + 1) - f k) = 0 := by
  rw [Finset.sum_sub_distrib, sub_eq_zero]
  exact Equiv.sum_comp (Equiv.addRight (1 : Fin (n + 1))) f

theorem toda_leitura_do_ciclo_desce (f : Fin (n + 1) → ℝ) : ∃ k, f (k + 1) ≤ f k := by
  by_contra h
  push Not at h
  have hpos : 0 < ∑ k, (f (k + 1) - f k) :=
    Finset.sum_pos (fun k _ => sub_pos.mpr (h k)) Finset.univ_nonempty
  rw [o_gradiente_do_ciclo_soma_zero] at hpos
  exact lt_irrefl _ hpos

theorem o_gradiente_negativo_se_concentra (f : Fin (n + 1) → ℝ) (p : Fin (n + 1))
    (h : ∀ k, k ≠ p → f k ≤ f (k + 1)) :
    f (p + 1) - f p = -∑ k ∈ Finset.univ.erase p, (f (k + 1) - f k) ∧ f (p + 1) - f p ≤ 0 := by
  have hs := o_gradiente_do_ciclo_soma_zero f
  rw [← Finset.add_sum_erase _ _ (Finset.mem_univ p)] at hs
  have hnn : 0 ≤ ∑ k ∈ Finset.univ.erase p, (f (k + 1) - f k) :=
    Finset.sum_nonneg (fun k hk => sub_nonneg.mpr (h k (Finset.ne_of_mem_erase hk)))
  constructor <;> linarith

theorem a_parede_pode_estar_em_qualquer_ponto (p : Fin (n + 1)) :
    ∃ f : Fin (n + 1) → ℝ, Function.Injective f ∧ ∀ k, k ≠ p → f k < f (k + 1) := by
  refine ⟨fun k => ((k - (p + 1)).val : ℝ), ?_, ?_⟩
  · intro k k' hk
    have hk' : ((k - (p + 1)).val : ℝ) = ((k' - (p + 1)).val : ℝ) := hk
    have h1 : (k - (p + 1)).val = (k' - (p + 1)).val := by exact_mod_cast hk'
    have h2 := Fin.val_injective h1
    exact sub_left_injective h2
  · intro k hk
    have hj : k - (p + 1) ≠ Fin.last n := by
      intro hj
      apply hk
      have h0 : k - (p + 1) + 1 = 0 := by rw [hj, Fin.last_add_one]
      have h0' : k - p = 0 := by
        have : k - (p + 1) + 1 = k - p := by abel
        rw [← this, h0]
      exact sub_eq_zero.mp h0'
    have hlt : k - (p + 1) < Fin.last n := Fin.lt_last_iff_ne_last.mpr hj
    have hval := Fin.val_add_one_of_lt hlt
    have hrw : k + 1 - (p + 1) = k - (p + 1) + 1 := by abel
    show ((k - (p + 1)).val : ℝ) < ((k + 1 - (p + 1)).val : ℝ)
    rw [hrw, hval]
    push_cast
    linarith

/-- ★★★★ A PAREDE É NECESSÁRIA E O LUGAR DELA É ILUSÓRIO. No ciclo de `n + 1` pontos: o gradiente
    de toda leitura soma zero; toda leitura desce em algum passo; se só desce num ponto, todo o
    gradiente negativo está nele; e para todo ponto há uma leitura injetiva que só desce ali. -/
theorem a_parede_e_necessaria_e_o_lugar_dela_e_ilusorio :
    (∀ f : Fin (n + 1) → ℝ, ∑ k, (f (k + 1) - f k) = 0) ∧
    (∀ f : Fin (n + 1) → ℝ, ∃ k, f (k + 1) ≤ f k) ∧
    (∀ (f : Fin (n + 1) → ℝ) (p : Fin (n + 1)), (∀ k, k ≠ p → f k ≤ f (k + 1)) →
      f (p + 1) - f p = -∑ k ∈ Finset.univ.erase p, (f (k + 1) - f k)) ∧
    (∀ p : Fin (n + 1), ∃ f : Fin (n + 1) → ℝ,
      Function.Injective f ∧ ∀ k, k ≠ p → f k < f (k + 1)) :=
  ⟨o_gradiente_do_ciclo_soma_zero, toda_leitura_do_ciclo_desce,
    fun f p h => (o_gradiente_negativo_se_concentra f p h).1, a_parede_pode_estar_em_qualquer_ponto⟩

end Ciclo

/-! ## 4. O gradiente negativo da borda de Wigner -/

section Wigner

open TGLExt.OSemicirculoDeWigner

theorem a_derivada_do_semicirculo {σ : ℝ} (hσ : 0 < σ) {x : ℝ}
    (hx : x ∈ Set.Ioo (-(2 * σ)) (2 * σ)) :
    HasDerivAt (semicirculo σ) (-x / (2 * Real.pi * σ ^ 2 * √(4 * σ ^ 2 - x ^ 2))) x := by
  have hpos : 0 < 4 * σ ^ 2 - x ^ 2 := by nlinarith [hx.1, hx.2]
  have hsq : 0 < √(4 * σ ^ 2 - x ^ 2) := Real.sqrt_pos.mpr hpos
  have hpi : 0 < 2 * Real.pi * σ ^ 2 := by positivity
  have h1 : HasDerivAt (fun y : ℝ => 4 * σ ^ 2 - y ^ 2) (-(2 * x)) x := by
    have := ((hasDerivAt_id x).pow 2).const_sub (4 * σ ^ 2)
    simpa using this
  have h2 := (h1.sqrt hpos.ne').div_const (2 * Real.pi * σ ^ 2)
  have e : -x / (2 * Real.pi * σ ^ 2 * √(4 * σ ^ 2 - x ^ 2))
      = -(2 * x) / (2 * √(4 * σ ^ 2 - x ^ 2)) / (2 * Real.pi * σ ^ 2) := by
    field_simp
  rw [e]
  exact h2

theorem a_raiz_da_borda_tende_a_zero_por_cima {σ : ℝ} (hσ : 0 < σ) :
    Tendsto (fun x : ℝ => √(4 * σ ^ 2 - x ^ 2)) (𝓝[<] (2 * σ)) (𝓝[>] 0) := by
  refine tendsto_nhdsWithin_iff.mpr ⟨?_, ?_⟩
  · have hc : Continuous (fun x : ℝ => √(4 * σ ^ 2 - x ^ 2)) := by fun_prop
    have h := (hc.tendsto (2 * σ)).mono_left (nhdsWithin_le_nhds (s := Set.Iio (2 * σ)))
    have h0 : √(4 * σ ^ 2 - (2 * σ) ^ 2) = 0 := by
      rw [show 4 * σ ^ 2 - (2 * σ) ^ 2 = 0 by ring, Real.sqrt_zero]
    rwa [h0] at h
  · filter_upwards [Ioo_mem_nhdsLT (show -(2 * σ) < 2 * σ by linarith)] with x hx
    exact Real.sqrt_pos.mpr (by nlinarith [hx.1, hx.2])

/-- O gradiente da densidade vai a `−∞` na borda de Wigner. -/
theorem o_gradiente_vai_a_menos_infinito {σ : ℝ} (hσ : 0 < σ) :
    Tendsto (fun x : ℝ => -x / (2 * Real.pi * σ ^ 2 * √(4 * σ ^ 2 - x ^ 2))) (𝓝[<] (2 * σ))
      atBot := by
  have hpi : 0 < 2 * Real.pi * σ ^ 2 := by positivity
  have hf : Tendsto (fun x : ℝ => -x / (2 * Real.pi * σ ^ 2)) (𝓝[<] (2 * σ))
      (𝓝 (-(2 * σ) / (2 * Real.pi * σ ^ 2))) := by
    have hc : Continuous (fun x : ℝ => -x / (2 * Real.pi * σ ^ 2)) := by fun_prop
    exact (hc.tendsto (2 * σ)).mono_left (nhdsWithin_le_nhds (s := Set.Iio (2 * σ)))
  have hC : -(2 * σ) / (2 * Real.pi * σ ^ 2) < 0 := div_neg_of_neg_of_pos (by linarith) hpi
  have hg : Tendsto (fun x : ℝ => (√(4 * σ ^ 2 - x ^ 2))⁻¹) (𝓝[<] (2 * σ)) atTop :=
    tendsto_inv_nhdsGT_zero.comp (a_raiz_da_borda_tende_a_zero_por_cima hσ)
  refine (hf.neg_mul_atTop hC hg).congr (fun x => ?_)
  simp only [div_eq_mul_inv, mul_inv]
  ring

/-- ★★★★ O GRADIENTE NEGATIVO DA BORDA DE WIGNER. A densidade do semicírculo, dentro do espectro,
    tem derivada `−x/(2πσ²√(4σ² − x²))`; na borda `2σ` a densidade é zero, a borda não está no
    suporte, e o gradiente vai a `−∞` ao se chegar nela por dentro. -/
theorem o_gradiente_negativo_da_borda_de_wigner {σ : ℝ} (hσ : 0 < σ) :
    (∀ x ∈ Set.Ioo (-(2 * σ)) (2 * σ),
      HasDerivAt (semicirculo σ) (-x / (2 * Real.pi * σ ^ 2 * √(4 * σ ^ 2 - x ^ 2))) x) ∧
    semicirculo σ (2 * σ) = 0 ∧ {x | 0 < semicirculo σ x} = Set.Ioo (-(2 * σ)) (2 * σ) ∧
    Tendsto (fun x : ℝ => -x / (2 * Real.pi * σ ^ 2 * √(4 * σ ^ 2 - x ^ 2))) (𝓝[<] (2 * σ))
      atBot :=
  ⟨fun _ hx => a_derivada_do_semicirculo hσ hx, (a_borda_de_wigner_e_dois_sigma σ hσ).2.2.1,
    o_suporte_e_a_borda σ hσ, o_gradiente_vai_a_menos_infinito hσ⟩

end Wigner

/-! ## 5. A dicotomia de Cuntz: a divisão ao meio que nunca para -/

section Cuntz

open TGLExt.OTipoIIIDeCuntz

variable {A : Type} [Ring A] (F : FamiliaDeCuntz A)

/-- A palavra `S_μ = S_{μ₀} S_{μ₁} ⋯`. -/
def palavra : List Bool → A
  | [] => 1
  | b :: μ => F.S b * palavra μ

/-- A adjunta da palavra, `S_μ* = ⋯ S_{μ₁}* S_{μ₀}*`. -/
def palavraAdj : List Bool → A
  | [] => 1
  | b :: μ => palavraAdj μ * F.Sa b

/-- O cilindro de `μ`: a projeção `S_μ S_μ*`, a parte do range que começa por `μ`. -/
def cilindro (μ : List Bool) : A := palavra F μ * palavraAdj F μ

theorem palavra_isometria (μ : List Bool) : palavraAdj F μ * palavra F μ = 1 := by
  induction μ with
  | nil => simp [palavra, palavraAdj]
  | cons b μ ih =>
    simp only [palavra, palavraAdj]
    rw [mul_assoc, ← mul_assoc (F.Sa b), F.isometria, one_mul, ih]

theorem palavra_append (μ ν : List Bool) : palavra F (μ ++ ν) = palavra F μ * palavra F ν := by
  induction μ with
  | nil => simp [palavra]
  | cons b μ ih => simp only [List.cons_append, palavra, ih, mul_assoc]

theorem palavraAdj_append (μ ν : List Bool) :
    palavraAdj F (μ ++ ν) = palavraAdj F ν * palavraAdj F μ := by
  induction μ with
  | nil => simp [palavraAdj]
  | cons b μ ih => simp only [List.cons_append, palavraAdj, ih, mul_assoc]

theorem cilindro_idem (μ : List Bool) : cilindro F μ * cilindro F μ = cilindro F μ := by
  unfold cilindro
  rw [mul_assoc, ← mul_assoc (palavraAdj F μ), palavra_isometria, one_mul]

theorem cilindro_metade (μ : List Bool) (b : Bool) :
    cilindro F (μ ++ [b]) = palavra F μ * (F.S b * F.Sa b) * palavraAdj F μ := by
  unfold cilindro
  rw [palavra_append, palavraAdj_append]
  simp only [palavra, palavraAdj, mul_one, one_mul, mul_assoc]

/-- ★★★ Cada cilindro é a soma das suas duas metades. -/
theorem o_cilindro_e_as_duas_metades (μ : List Bool) :
    cilindro F μ = cilindro F (μ ++ [false]) + cilindro F (μ ++ [true]) := by
  rw [cilindro_metade, cilindro_metade, ← add_mul, ← mul_add, F.soma, mul_one]
  rfl

/-- ★★★ As duas metades são disjuntas. -/
theorem as_metades_sao_disjuntas (μ : List Bool) :
    cilindro F (μ ++ [false]) * cilindro F (μ ++ [true]) = 0 := by
  rw [cilindro_metade, cilindro_metade]
  have h : F.Sa false * F.S true = 0 := by rw [F.rel]; simp
  calc palavra F μ * (F.S false * F.Sa false) * palavraAdj F μ *
        (palavra F μ * (F.S true * F.Sa true) * palavraAdj F μ)
      = palavra F μ * F.S false * (F.Sa false * (palavraAdj F μ * palavra F μ) * F.S true) *
          F.Sa true * palavraAdj F μ := by simp only [mul_assoc]
    _ = 0 := by rw [palavra_isometria, mul_one, h, mul_zero, zero_mul, zero_mul]

/-- ★★★ Cada metade é igual ao todo pela isometria: `S_{μb}* S_{μb} = 1`. Num anel não trivial
    nenhuma metade é zero. -/
theorem cada_metade_e_o_todo [Nontrivial A] (μ : List Bool) (b : Bool) :
    palavraAdj F (μ ++ [b]) * palavra F (μ ++ [b]) = 1 ∧ cilindro F (μ ++ [b]) ≠ 0 := by
  refine ⟨palavra_isometria F _, fun h0 => (one_ne_zero : (1 : A) ≠ 0) ?_⟩
  calc (1 : A) = palavraAdj F (μ ++ [b]) * palavra F (μ ++ [b]) *
        (palavraAdj F (μ ++ [b]) * palavra F (μ ++ [b])) := by rw [palavra_isometria, one_mul]
    _ = palavraAdj F (μ ++ [b]) * cilindro F (μ ++ [b]) * palavra F (μ ++ [b]) := by
        unfold cilindro; simp only [mul_assoc]
    _ = 0 := by rw [h0, mul_zero, zero_mul]

end Cuntz

/-- O peso KMS do cilindro de `μ`: `2^{−|μ|}`. -/
theorem o_peso_do_cilindro (μ : List Bool) :
    TGLExt.OTipoIIIDeCuntz.estadoKMS (some (μ, μ)) = (1 / 2 : ℝ) ^ μ.length := by
  simp [TGLExt.OTipoIIIDeCuntz.estadoKMS, zpow_neg, zpow_natCast]

/-- O prefixo de `n` letras de um caminho infinito. -/
def prefixo (x : ℕ → Bool) (n : ℕ) : List Bool := List.ofFn (fun i : Fin n => x i)

theorem prefixo_length (x : ℕ → Bool) (n : ℕ) : (prefixo x n).length = n := by
  simp [prefixo]

/-- ★★★★ A DICOTOMIA DE CUNTZ IMPEDE A PUREZA.
    (i) em toda família de Cuntz, cada cilindro é a soma de duas metades disjuntas, ambas leituras
    (idempotentes);
    (ii) cada metade é igual ao todo pela isometria e, num anel não trivial, não é zero: a divisão
    nunca para;
    (iii) o peso KMS do cilindro de `n` letras é `2^{−n}` e as duas metades somam o todo;
    (iv) ao longo de todo caminho infinito o peso é positivo e vai a 0: o outro lado nunca é
    alcançado;
    (v) não há traço na família, e nenhum anel Dedekind-finito a tem. -/
theorem a_dicotomia_de_cuntz_impede_a_pureza :
    (∀ (A : Type) [Ring A] (F : TGLExt.OTipoIIIDeCuntz.FamiliaDeCuntz A) (μ : List Bool),
      cilindro F μ = cilindro F (μ ++ [false]) + cilindro F (μ ++ [true]) ∧
      cilindro F (μ ++ [false]) * cilindro F (μ ++ [true]) = 0 ∧
      (∀ b, cilindro F (μ ++ [b]) * cilindro F (μ ++ [b]) = cilindro F (μ ++ [b]))) ∧
    (∀ (A : Type) [Ring A] [Nontrivial A] (F : TGLExt.OTipoIIIDeCuntz.FamiliaDeCuntz A)
      (μ : List Bool) (b : Bool), cilindro F (μ ++ [b]) ≠ 0) ∧
    (∀ μ : List Bool, TGLExt.OTipoIIIDeCuntz.estadoKMS (some (μ, μ)) = (1 / 2 : ℝ) ^ μ.length ∧
      TGLExt.OTipoIIIDeCuntz.estadoKMS (some (μ ++ [false], μ ++ [false])) +
        TGLExt.OTipoIIIDeCuntz.estadoKMS (some (μ ++ [true], μ ++ [true])) =
          TGLExt.OTipoIIIDeCuntz.estadoKMS (some (μ, μ))) ∧
    (∀ x : ℕ → Bool,
      (∀ n, 0 < TGLExt.OTipoIIIDeCuntz.estadoKMS (some (prefixo x n, prefixo x n))) ∧
      Tendsto (fun n => TGLExt.OTipoIIIDeCuntz.estadoKMS (some (prefixo x n, prefixo x n)))
        atTop (𝓝 0)) ∧
    (∀ (A : Type) [Ring A] (_ : TGLExt.OTipoIIIDeCuntz.FamiliaDeCuntz A) (τ : A →+ ℂ),
      (∀ x y, τ (x * y) = τ (y * x)) → τ 1 = 0) ∧
    (∀ (A : Type) [Ring A] [IsDedekindFiniteMonoid A]
      (_ : TGLExt.OTipoIIIDeCuntz.FamiliaDeCuntz A), (1 : A) = 0) := by
  refine ⟨fun A _ F μ => ⟨o_cilindro_e_as_duas_metades F μ, as_metades_sao_disjuntas F μ,
      fun b => cilindro_idem F _⟩,
    fun A _ _ F μ b => (cada_metade_e_o_todo F μ b).2, fun μ => ⟨o_peso_do_cilindro μ, ?_⟩,
    fun x => ⟨fun n => ?_, ?_⟩, fun A _ F τ hτ => TGLExt.OTipoIIIDeCuntz.sem_traco F τ hτ,
    fun A _ _ F => TGLExt.OTipoIIIDeCuntz.sem_representacao_finita F⟩
  · rw [o_peso_do_cilindro, o_peso_do_cilindro, o_peso_do_cilindro]
    simp only [List.length_append, List.length_singleton, pow_succ]
    ring
  · rw [o_peso_do_cilindro]
    exact pow_pos (by norm_num) _
  · have h : Tendsto (fun n : ℕ => (1 / 2 : ℝ) ^ n) atTop (𝓝 0) :=
      tendsto_pow_atTop_nhds_zero_of_lt_one (by norm_num) (by norm_num)
    refine h.congr (fun n => ?_)
    rw [o_peso_do_cilindro, prefixo_length]

/-! ## 6. Todo separador tem parede: a negação da sua diagonal -/

/-- ★★★★ TODO SEPARADOR TEM PAREDE: toda leitura `r : X → X → Bool` deixa de ler a negação da sua
    diagonal. -/
theorem todo_separador_tem_parede {X : Type*} (r : X → X → Bool) :
    ∀ x : X, r x ≠ fun y => !r y y := by
  intro x h
  have := congrFun h x
  cases hx : r x x <;> simp [hx] at this

/-- ★★★★ A PAREDE DO CÓDIGO É O FALSO: o código lê `[1=1=V]` na diagonal; a negação da diagonal é
    o falso constante, `[1=0=F]` em toda parte, e o código nunca o lê; cada leitura do código é um
    só ponto. -/
theorem a_parede_do_codigo_e_o_falso :
    (∀ u : Bool, codigo u u = true) ∧ (fun y : Bool => !codigo y y) = (fun _ => false) ∧
    (∀ u : Bool, codigo u ≠ fun _ => false) ∧ (∀ u v : Bool, codigo u v = true ↔ v = u) := by
  refine ⟨fun u => by simp [codigo], ?_, fun u h => ?_, fun u v => ?_⟩
  · funext y; simp [codigo]
  · have := congrFun h u; simp [codigo] at this
  · simp [codigo, eq_comm]

/-! ## 7. «1 = 1 depende»: o cálculo, a leitura modular e a fase -/

/-- ★★★★ UM IGUAL A UM DEPENDE DA LEITURA.
    (i) como cálculo, nenhum corte finito do um absoluto é 1: `[1=1]` é falso em todo passo, e só o
    limite é 1;
    (ii) na leitura modular, a volta inteira é o zero: `[1=0]` é verdadeiro;
    (iii) a fase opera como módulo que inverte a paridade: meia volta é `−1`, e nos meios do toro a
    fase entre os dois bits é `1` em V e `−1` em F. -/
theorem um_igual_a_um_depende_da_leitura {β : ℝ} (h0 : 0 < β) (h1 : β < 1) :
    (∀ k : ℕ, decide (corteRepetido β k = 1) = false) ∧
    Tendsto (corteRepetido β) atTop (𝓝 1) ∧
    ((1 : ℝ) : UnitAddCircle) = ((0 : ℝ) : UnitAddCircle) ∧
    (AddCircle.toCircle meiaVolta : ℂ) = -1 ∧
    (∀ u v : Bool, (AddCircle.toCircle (meia u - meia v) : ℂ) = if codigo u v then 1 else -1) := by
  refine ⟨fun k => decide_eq_false (o_inteiro_nao_se_alcanca h1 k).ne, ?_, ?_, ?_,
    o_operador_algebrico_e_a_fase_nos_meios⟩
  · have h : Tendsto (fun k : ℕ => (1 - β) ^ k) atTop (𝓝 0) :=
      tendsto_pow_atTop_nhds_zero_of_lt_one (by linarith) (by linarith)
    have h' := h.const_sub (1 : ℝ)
    rw [sub_zero] at h'
    exact h'.congr (fun k => rfl)
  · rw [AddCircle.coe_period (1 : ℝ)]
    simp
  · have := o_operador_algebrico_e_a_fase_nos_meios true false
    simpa [meia, codigo] using this

/-! ## 8. Síntese -/

/-- ★★★★ A LUZ TEM PAREDE POR NECESSIDADE.
    (i) o range comprimido pela luz, lido no toro, é injetivo, nunca toca o ponto da borda, e as
    duas pontas do range chegam a ele: o ponto é assintótico;
    (ii) nenhuma leitura contínua do toro por um número real é injetiva;
    (iii) no ciclo, toda leitura desce em algum passo, e a parede pode estar em qualquer ponto;
    (iv) na borda de Wigner a densidade é zero e o gradiente vai a `−∞`;
    (v) a dicotomia de Cuntz nunca para e o peso de todo caminho vai a 0;
    (vi) todo separador deixa de ler a negação da sua diagonal: no código, o falso constante;
    (vii) com uma leitura própria, o corte inteiro, a luz, é o único passo de `(0, 2)` que não se
    inverte. -/
theorem a_luz_tem_parede_por_necessidade {c σ : ℝ} (hc : 0 < c) (hσ : 0 < σ) :
    (Function.Injective (leituraDoToro c) ∧ (∀ r, leituraDoToro c r ≠ pontoDaBorda c) ∧
      Tendsto (leituraDoToro c) atTop (𝓝 (pontoDaBorda c)) ∧
      Tendsto (leituraDoToro c) atBot (𝓝 (pontoDaBorda c))) ∧
    (∀ f : UnitAddCircle → ℝ, Continuous f → ¬ Function.Injective f) ∧
    (∀ (n : ℕ) (f : Fin (n + 1) → ℝ), ∃ k, f (k + 1) ≤ f k) ∧
    (∀ (n : ℕ) (p : Fin (n + 1)), ∃ f : Fin (n + 1) → ℝ,
      Function.Injective f ∧ ∀ k, k ≠ p → f k < f (k + 1)) ∧
    (TGLExt.OSemicirculoDeWigner.semicirculo σ (2 * σ) = 0 ∧
      Tendsto (fun x : ℝ => -x / (2 * Real.pi * σ ^ 2 * √(4 * σ ^ 2 - x ^ 2))) (𝓝[<] (2 * σ))
        atBot) ∧
    (∀ (A : Type) [Ring A] [Nontrivial A] (F : TGLExt.OTipoIIIDeCuntz.FamiliaDeCuntz A)
      (μ : List Bool), cilindro F μ = cilindro F (μ ++ [false]) + cilindro F (μ ++ [true]) ∧
        cilindro F (μ ++ [false]) ≠ 0 ∧ cilindro F (μ ++ [true]) ≠ 0) ∧
    (∀ {X : Type} (r : X → X → Bool) (x : X), r x ≠ fun y => !r y y) ∧
    (∀ u : Bool, codigo u ≠ fun _ => false) ∧
    (∀ {B : Type} [Ring B] [Algebra ℝ B] (p : B), p * p = p → p ≠ 1 →
      ∀ β : ℝ, 0 < β → β < 2 → (¬ IsUnit (passo β p) ↔ β = 1)) := by
  obtain ⟨hi, hn, -, ht, hb⟩ := o_ponto_assintotico_do_toro_lido hc
  obtain ⟨-, hw0, -, hw⟩ := o_gradiente_negativo_da_borda_de_wigner hσ
  refine ⟨⟨hi, hn, ht, hb⟩, nenhuma_leitura_continua_do_toro_e_injetiva,
    fun n f => toda_leitura_do_ciclo_desce f, fun n p => a_parede_pode_estar_em_qualquer_ponto p,
    ⟨hw0, hw⟩, fun A _ _ F μ => ⟨o_cilindro_e_as_duas_metades F μ,
      (cada_metade_e_o_todo F μ false).2, (cada_metade_e_o_todo F μ true).2⟩,
    fun r x => todo_separador_tem_parede r x, a_parede_do_codigo_e_o_falso.2.2.1,
    fun p hp hp1 β h0 h2 => (a_luz_separa_as_paridades hp hp1).2.2.2.1 β h0 h2⟩

end TGLExt.ALuzTemParedePorNecessidade
