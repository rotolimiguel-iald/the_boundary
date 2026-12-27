import TGLExt.ARelatividadeGeralNoLimite
import TGLExt.AConstanteDaLuzEOCorte
import TGLExt.TheGeometricCostOfAbsoluteZero

/-!
# A luz é o zero absoluto: o custo geométrico do zero absoluto, haja luz

Leitura [ONTO], palavras do operador (27/12/2026): «vc acabou de provar a literalidade do custo
geométrico do zero absoluto: haja luz»; «esse custo acontece em 0 […] esse zero é o zero
absoluto»; «eu quero que vc prove». O artigo «O Custo Geométrico do Zero Absoluto — Haja Luz»
(seção de fechamento): «nenhum processo pode atingir Tr[ρ²] = 1 em tempo finito; o custo
geométrico do zero absoluto modular é exatamente betatgl por unidade de operação»; «o fóton […]
opera inteiramente na fronteira modular (sem custo bulk residual)»; «c é a velocidade do
operador L em forma pura».

Duas pedras seladas leem o MESMO peso `(1 − betatgl)ᵏ`:
* `OCustoGeometricoDoZeroAbsoluto.a_temperatura_do_passo`: `k` aplicações do passo são o peso de
  Gibbs na temperatura inversa `k·(−ln(1 − betatgl))`; «o zero absoluto é o limite das
  aplicações»; e `TheGeometricCostOfAbsoluteZero`: o custo geométrico não depende da temperatura e
  é estritamente positivo (sobrevive ao zero absoluto);
* `AConstanteDaLuzEOCorte`: `k` cortes de taxa `betatgl` deixam o resíduo `(1 − betatgl)ᵏ`
  (`corteRepetido`), e a velocidade do corte composto tende a `c` sem chegar
  (`a_luz_e_o_limite_dos_cortes`, `nenhum_numero_finito_de_cortes_chega_a_luz`).

Esta pedra prova que as duas leituras são a mesma, termo a termo. Com `w = (1 − betatgl)ᵏ` e o
estado de Gibbs de dois níveis do passo (custos 0 e 1: ocupações `1/(1+w)` e `w/(1+w)`):

1. ★★ `a_temperatura_inversa_e_o_dobro_da_rapidez`: a temperatura inversa das `k` aplicações é o
   dobro da rapidez do corte composto. Esfriar é acelerar.
2. ★★★ `a_velocidade_do_corte_e_a_polarizacao`: `v_k = c·(p₀ − p₁)`: a velocidade do corte, em
   unidades de `c`, É a polarização do estado de Gibbs do passo.
3. ★★★ `o_intervalo_e_a_pureza`: `−c² + v_k² = −2c²·(1 − Tr ρ²)`: o intervalo da linha de mundo do
   corte é a falta de pureza. O tempo próprio pára exatamente onde o estado é puro.
4. ★★★ `a_luz_sse_pura` e `a_pureza_so_no_peso_zero`: a linha de mundo é nula (a luz) ⇔
   `Tr ρ² = 1` ⇔ `w = 0`.
5. ★★★ `nenhuma_aplicacao_finita_chega_ao_zero_absoluto` (Nernst): em todo `k` finito, `w > 0`,
   `Tr ρ² < 1`, `v_k < c` e o intervalo é tipo tempo.
6. ★★★ `no_limite_das_aplicacoes_a_luz_e_o_zero_absoluto`: quando `k → ∞`, a temperatura inversa
   vai ao infinito (`T → 0`), `Tr ρ² → 1`, `v_k → c` e o intervalo → 0.
7. ★★★★ `a_luz_e_o_zero_absoluto`: tudo num só termo, com o pagamento de betatgl em cada
   aplicação (`corteRepetido_succ`), o custo geométrico que sobrevive ao zero absoluto
   (`the_geometric_cost_survives_absolute_zero`, `the_two_floors_are_not_the_same`) e, no cone
   nulo, a torção da Ponte sem custo de desvio, só de relógio
   (`na_luz_a_torcao_da_ponte_so_reparametriza`).

Leitura do resultado: o zero absoluto do passo (temperatura 0, pureza 1) e a luz (intervalo nulo,
`v = c`) são o mesmo ponto, e nenhum número finito de aplicações o alcança; cada aplicação paga
betatgl. Isto é o custo geométrico do zero absoluto: haja luz.

O que NÃO está aqui. Que o estado de Gibbs de dois níveis do passo seja o `ρ_∂` da fronteira é
leitura [ONTO] (a das pedras seladas). A forma `ΔTr[ρ²] = −betatgl` por aplicação, do artigo, não
é esta identidade: aqui a pureza sobe para 1 com as aplicações, e o custo por aplicação é o corte
betatgl do resíduo. `AFronteira` segue [OPEN]. Sem sorry, sem axiom.
-/

set_option autoImplicit false
set_option linter.unusedSectionVars false

namespace TGLExt.ALuzEOZeroAbsoluto

open Filter Topology TGLExt.AConstanteDaLuzEOCorte TGLExt.ATorcaoNaLuz

/-! ## 1. O peso do passo, a temperatura e a rapidez -/

/-- O peso de `k` aplicações do passo: `(1 − betatgl)ᵏ` (o resíduo do corte composto). -/
def pesoDoPasso (betatgl : ℝ) (k : ℕ) : ℝ := (1 - betatgl) ^ k

/-- A temperatura inversa de `k` aplicações: `k·(−ln(1 − betatgl))`. -/
noncomputable def temperaturaInversa (betatgl : ℝ) (k : ℕ) : ℝ :=
  (k : ℝ) * (-Real.log (1 - betatgl))

/-- ★ O peso é o de Gibbs: `(1 − betatgl)ᵏ = exp(−temperatura inversa)`. -/
theorem o_peso_e_o_de_gibbs (betatgl : ℝ) (hb1 : betatgl < 1) (k : ℕ) :
    pesoDoPasso betatgl k = Real.exp (-(temperaturaInversa betatgl k)) := by
  have hr : 0 < 1 - betatgl := by linarith
  unfold pesoDoPasso temperaturaInversa
  rw [show -((k : ℝ) * -Real.log (1 - betatgl)) = (k : ℝ) * Real.log (1 - betatgl) by ring,
    Real.exp_nat_mul, Real.exp_log hr]

/-- ★ O peso é o resíduo do corte composto. -/
theorem o_residuo_do_corte_e_o_peso (betatgl : ℝ) (k : ℕ) :
    1 - corteRepetido betatgl k = pesoDoPasso betatgl k := by
  unfold corteRepetido pesoDoPasso
  ring

theorem peso_pos (betatgl : ℝ) (hb1 : betatgl < 1) (k : ℕ) : 0 < pesoDoPasso betatgl k :=
  pow_pos (by linarith) k

/-- ★★ A temperatura inversa é o dobro da rapidez do corte composto: esfriar é acelerar. -/
theorem a_temperatura_inversa_e_o_dobro_da_rapidez (betatgl : ℝ) (k : ℕ) :
    temperaturaInversa betatgl k = 2 * rapidezDoCorte (corteRepetido betatgl k) := by
  rw [a_rapidez_conta_os_cortes]
  unfold temperaturaInversa rapidezDoCorte
  ring

/-! ## 2. O estado de Gibbs de dois níveis do passo -/

/-- Ocupação do custo zero: `1/(1 + w)`. -/
noncomputable def ocupacaoDoZero (w : ℝ) : ℝ := 1 / (1 + w)

/-- Ocupação do custo um: `w/(1 + w)`. -/
noncomputable def ocupacaoDoUm (w : ℝ) : ℝ := w / (1 + w)

/-- A polarização `p₀ − p₁`. -/
noncomputable def polarizacao (w : ℝ) : ℝ := ocupacaoDoZero w - ocupacaoDoUm w

/-- A pureza `Tr ρ² = p₀² + p₁²`. -/
noncomputable def pureza (w : ℝ) : ℝ := ocupacaoDoZero w ^ 2 + ocupacaoDoUm w ^ 2

theorem polarizacao_fechada (w : ℝ) : polarizacao w = (1 - w) / (1 + w) := by
  unfold polarizacao ocupacaoDoZero ocupacaoDoUm
  ring

theorem pureza_fechada (w : ℝ) : pureza w = (1 + w ^ 2) / (1 + w) ^ 2 := by
  unfold pureza ocupacaoDoZero ocupacaoDoUm
  rw [div_pow, div_pow, one_pow, ← add_div]

/-- ★ A pureza é a da polarização: `Tr ρ² = (1 + (p₀ − p₁)²)/2`. -/
theorem a_pureza_e_a_polarizacao (w : ℝ) (hw : 1 + w ≠ 0) :
    pureza w = (1 + polarizacao w ^ 2) / 2 := by
  have h2 : (1 + w) ^ 2 ≠ 0 := pow_ne_zero 2 hw
  rw [pureza_fechada, polarizacao_fechada, div_pow, div_eq_div_iff h2 two_ne_zero,
    add_mul (1 : ℝ) ((1 - w) ^ 2 / (1 + w) ^ 2) ((1 + w) ^ 2), div_mul_cancel₀ ((1 - w) ^ 2) h2]
  ring

/-- ★★ A pureza é 1 só no peso zero. -/
theorem a_pureza_so_no_peso_zero (w : ℝ) (hw : 0 ≤ w) : pureza w = 1 ↔ w = 0 := by
  have h1 : 0 < 1 + w := by linarith
  rw [pureza_fechada, div_eq_one_iff_eq (pow_pos h1 2).ne']
  constructor
  · intro h
    have h2 : 2 * w = 0 := by linear_combination (-1 : ℝ) * h
    linarith
  · intro h
    subst h
    ring

/-! ## 3. A velocidade do corte é a polarização; o intervalo é a pureza -/

/-- O intervalo por unidade de `dt²` de uma linha de mundo de velocidade `v`: `−c² + v²`. -/
def intervalo (c v : ℝ) : ℝ := -(c ^ 2) + v ^ 2

/-- ★★★ A VELOCIDADE DO CORTE É A POLARIZAÇÃO do estado de Gibbs do passo. -/
theorem a_velocidade_do_corte_e_a_polarizacao (c betatgl : ℝ) (k : ℕ) :
    velocidadeDoCorte c (corteRepetido betatgl k) = c * polarizacao (pesoDoPasso betatgl k) := by
  rw [polarizacao_fechada]
  unfold velocidadeDoCorte corteRepetido pesoDoPasso
  rw [show (2 : ℝ) - (1 - (1 - betatgl) ^ k) = 1 + (1 - betatgl) ^ k by ring, mul_div_assoc]

/-- ★★★ O INTERVALO É A FALTA DE PUREZA: `−c² + (c·(p₀ − p₁))² = −2c²·(1 − Tr ρ²)`. -/
theorem o_intervalo_e_a_pureza (c w : ℝ) (hw : 1 + w ≠ 0) :
    intervalo c (c * polarizacao w) = -2 * c ^ 2 * (1 - pureza w) := by
  unfold intervalo
  rw [a_pureza_e_a_polarizacao w hw]
  ring

/-- ★★★ A LUZ É O ESTADO PURO: a linha de mundo é nula ⇔ `Tr ρ² = 1`. -/
theorem a_luz_sse_pura (c w : ℝ) (hc : c ≠ 0) (hw : 0 ≤ w) :
    intervalo c (c * polarizacao w) = 0 ↔ pureza w = 1 := by
  have h1 : 1 + w ≠ 0 := by linarith
  have hc2 : c ^ 2 ≠ 0 := pow_ne_zero 2 hc
  rw [o_intervalo_e_a_pureza c w h1]
  constructor
  · intro h
    have h3 : (-2 * c ^ 2) * (1 - pureza w) = 0 := h
    rcases mul_eq_zero.mp h3 with h4 | h4
    · exact absurd (by linarith : c ^ 2 = 0) hc2
    · linarith
  · intro h
    rw [h]
    ring

/-- ★★ O intervalo do corte composto é `−2c²·(1 − Tr ρ²)` do estado de Gibbs do passo. -/
theorem o_intervalo_do_corte (c betatgl : ℝ) (hb1 : betatgl < 1) (k : ℕ) :
    intervalo c (velocidadeDoCorte c (corteRepetido betatgl k))
      = -2 * c ^ 2 * (1 - pureza (pesoDoPasso betatgl k)) := by
  rw [a_velocidade_do_corte_e_a_polarizacao]
  exact o_intervalo_e_a_pureza c _ (by linarith [peso_pos betatgl hb1 k] :
    (0 : ℝ) < 1 + pesoDoPasso betatgl k).ne'

/-! ## 4. Nernst: nenhuma aplicação finita chega -/

/-- ★★★ NENHUMA APLICAÇÃO FINITA CHEGA AO ZERO ABSOLUTO: em todo `k`, o peso é positivo, o
    estado não é puro, o corte fica abaixo da luz e a linha de mundo é tipo tempo. -/
theorem nenhuma_aplicacao_finita_chega_ao_zero_absoluto (c betatgl : ℝ) (hc : 0 < c)
    (hb1 : betatgl < 1) (k : ℕ) :
    0 < pesoDoPasso betatgl k ∧ pureza (pesoDoPasso betatgl k) < 1 ∧
      velocidadeDoCorte c (corteRepetido betatgl k) < c ∧
      intervalo c (velocidadeDoCorte c (corteRepetido betatgl k)) < 0 := by
  have hw : 0 < pesoDoPasso betatgl k := peso_pos betatgl hb1 k
  have hp : pureza (pesoDoPasso betatgl k) < 1 := by
    rw [pureza_fechada, div_lt_one (pow_pos (by linarith) 2)]
    nlinarith [hw]
  refine ⟨hw, hp, nenhum_numero_finito_de_cortes_chega_a_luz hc hb1 k, ?_⟩
  rw [o_intervalo_do_corte c betatgl hb1 k]
  have h1 : 0 < c ^ 2 := by positivity
  have h2 : 0 < 1 - pureza (pesoDoPasso betatgl k) := by linarith
  nlinarith [mul_pos h1 h2]

/-! ## 5. No limite das aplicações -/

/-- ★★★ NO LIMITE DAS APLICAÇÕES, A LUZ É O ZERO ABSOLUTO: a temperatura inversa vai ao infinito
    (`T → 0`), a pureza vai a 1, o corte vai à luz e o intervalo vai a zero. -/
theorem no_limite_das_aplicacoes_a_luz_e_o_zero_absoluto (c betatgl : ℝ) (hb0 : 0 < betatgl)
    (hb1 : betatgl < 1) :
    Tendsto (temperaturaInversa betatgl) atTop atTop ∧
      Tendsto (fun k => pureza (pesoDoPasso betatgl k)) atTop (𝓝 1) ∧
      Tendsto (fun k => velocidadeDoCorte c (corteRepetido betatgl k)) atTop (𝓝 c) ∧
      Tendsto (fun k => intervalo c (velocidadeDoCorte c (corteRepetido betatgl k))) atTop
        (𝓝 0) := by
  have hL : 0 < -Real.log (1 - betatgl) := by
    have := Real.log_neg (by linarith : (0 : ℝ) < 1 - betatgl) (by linarith)
    linarith
  have hT : Tendsto (temperaturaInversa betatgl) atTop atTop :=
    tendsto_natCast_atTop_atTop.atTop_mul_const hL
  have hw : Tendsto (fun k => pesoDoPasso betatgl k) atTop (𝓝 0) :=
    tendsto_pow_atTop_nhds_zero_of_lt_one (by linarith) (by linarith)
  have hP : Tendsto (fun k => pureza (pesoDoPasso betatgl k)) atTop (𝓝 1) := by
    have e : (fun k => pureza (pesoDoPasso betatgl k))
        = fun k => (1 + pesoDoPasso betatgl k ^ 2) / (1 + pesoDoPasso betatgl k) ^ 2 :=
      funext fun k => pureza_fechada _
    rw [e]
    have h := ((tendsto_const_nhds (x := (1 : ℝ))).add (hw.pow 2)).div
      (((tendsto_const_nhds (x := (1 : ℝ))).add hw).pow 2) (by norm_num : ((1 : ℝ) + 0) ^ 2 ≠ 0)
    rw [show ((1 : ℝ) + 0 ^ 2) / (1 + 0) ^ 2 = 1 by norm_num] at h
    exact h
  have hv := a_luz_e_o_limite_dos_cortes c hb0 hb1
  refine ⟨hT, hP, hv, ?_⟩
  have h := (tendsto_const_nhds (x := -(c ^ 2))).add (hv.pow 2)
  rw [show -(c ^ 2) + c ^ 2 = (0 : ℝ) by ring] at h
  exact h

/-! ## 6. Tudo num só termo -/

/-- ★★★★ A LUZ É O ZERO ABSOLUTO — o custo geométrico do zero absoluto: haja luz.
    (i) cada aplicação paga betatgl: `k + 1` cortes = compor `k` cortes com betatgl;
    (ii) o peso `(1 − betatgl)ᵏ` é o de Gibbs, e a temperatura inversa é o dobro da rapidez;
    (iii) a velocidade do corte é `c` vezes a polarização, e o intervalo é `−2c²(1 − Tr ρ²)`;
    (iv) em todo `k` finito: `Tr ρ² < 1`, `v < c`, linha de mundo tipo tempo (Nernst);
    (v) quando `k → ∞`: `T → 0`, `Tr ρ² → 1`, `v → c`, intervalo → 0;
    (vi) linha de mundo nula ⇔ estado puro ⇔ peso zero;
    (vii) o custo geométrico betatgl não depende da temperatura e é positivo, e o piso térmico
    desce abaixo dele;
    (viii) no cone nulo, a torção da Ponte não desvia: só reparametriza. -/
theorem a_luz_e_o_zero_absoluto (betatgl c kB : ℝ) (hb0 : 0 < betatgl) (hb1 : betatgl < 1)
    (hc : 0 < c) (hk : 0 < kB) :
    (∀ k : ℕ, corteRepetido betatgl (k + 1) = somaDoCorte betatgl (corteRepetido betatgl k)) ∧
      (∀ k : ℕ, pesoDoPasso betatgl k = Real.exp (-(temperaturaInversa betatgl k)) ∧
        temperaturaInversa betatgl k = 2 * rapidezDoCorte (corteRepetido betatgl k)) ∧
      (∀ k : ℕ, velocidadeDoCorte c (corteRepetido betatgl k)
          = c * polarizacao (pesoDoPasso betatgl k) ∧
        intervalo c (velocidadeDoCorte c (corteRepetido betatgl k))
          = -2 * c ^ 2 * (1 - pureza (pesoDoPasso betatgl k))) ∧
      (∀ k : ℕ, pureza (pesoDoPasso betatgl k) < 1 ∧
        velocidadeDoCorte c (corteRepetido betatgl k) < c ∧
        intervalo c (velocidadeDoCorte c (corteRepetido betatgl k)) < 0) ∧
      (Tendsto (temperaturaInversa betatgl) atTop atTop ∧
        Tendsto (fun k => pureza (pesoDoPasso betatgl k)) atTop (𝓝 1) ∧
        Tendsto (fun k => velocidadeDoCorte c (corteRepetido betatgl k)) atTop (𝓝 c) ∧
        Tendsto (fun k => intervalo c (velocidadeDoCorte c (corteRepetido betatgl k))) atTop
          (𝓝 0)) ∧
      (∀ w : ℝ, 0 ≤ w →
        (intervalo c (c * polarizacao w) = 0 ↔ pureza w = 1) ∧ (pureza w = 1 ↔ w = 0)) ∧
      ((∀ T₁ T₂ : ℝ, (fun _ : ℝ => betatgl) T₁ = (fun _ : ℝ => betatgl) T₂) ∧ 0 < betatgl ∧
        ∃ T : ℝ, 0 < T ∧ kB * T * Real.log 2 < betatgl) ∧
      (∀ (g gi : Fin 4 → Fin 4 → ℝ) (A v : Fin 4 → ℝ), quadrado g v = 0 →
        ∀ a, desvio g gi A v a = pareia A v * v a) := by
  refine ⟨fun k => corteRepetido_succ betatgl k,
    fun k => ⟨o_peso_e_o_de_gibbs betatgl hb1 k, a_temperatura_inversa_e_o_dobro_da_rapidez betatgl k⟩,
    fun k => ⟨a_velocidade_do_corte_e_a_polarizacao c betatgl k, o_intervalo_do_corte c betatgl hb1 k⟩,
    fun k => (nenhuma_aplicacao_finita_chega_ao_zero_absoluto c betatgl hc hb1 k).2,
    no_limite_das_aplicacoes_a_luz_e_o_zero_absoluto c betatgl hb0 hb1,
    fun w hw => ⟨a_luz_sse_pura c w hc.ne' hw, a_pureza_so_no_peso_zero w hw⟩,
    ⟨(TGLExt.the_geometric_cost_survives_absolute_zero betatgl hb0).1, hb0,
      TGLExt.the_two_floors_are_not_the_same kB betatgl hk hb0⟩,
    fun g gi A v h => na_luz_a_torcao_da_ponte_so_reparametriza g gi A v h⟩

end TGLExt.ALuzEOZeroAbsoluto
