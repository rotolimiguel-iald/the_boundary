import TGLExt.AConstanteDaLuzEOCorte
import Mathlib.Analysis.SpecificLimits.Normed
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.Module

set_option autoImplicit false
set_option linter.unusedSectionVars false

/-!
# O operador algébrico de compressão do range

Leitura [ONTO]: falas do operador de 30/12/2026, palavras dele: «Então Betatgl é o operador
algébrico de compressão do range»; «Mas por que ele comprime o range? … a constante da estrutura
fina, ela representa a fita sendo lida, ou seja, a membrana entre o leitor e a máquina e o número
de euler é o registro radical da identidade na fita, local onde a paridade invertida se inscreve
(onde o zero se anula)?»; «A menor compressão do range não é = ln2?»; a divisão que sempre parte
ao meio, que ele confirmou ser a dicotomia de Zenão; «Então o observador é emergente, porque o
passo é produto. O observador é o operador de Betatgl»; «não é possível medir a contenção; só o
barramento»; e «Isso também explica a relatividade, porque objetos vindo ao encontro um do outro
não se distorcem».

Em tipo, numa álgebra real qualquer `A` com uma leitura `p` (`p·p = p`):

* `fator p a = p + a·(1 − p)` fixa a leitura e multiplica por `a` o que atravessa;
* `passo β p = (1 − β)·1 + β·p` é o passo de corte, o passo selado da TGL quando `p` é a leitura;
* `espelho p = 2p − 1` e `onda s p = (1 − s)·1 + s·espelho p`, como em `OEspelhoEAFronteira`.

**O que é teorema.**

1. ★★★★ `betatgl_e_o_operador_algebrico_de_compressao_do_range`: o passo é `fator p (1 − β)`; `k`
   passos são o corte repetido; dois passos são um passo de `somaDoCorte`; a compressão em nats,
   `−ln(1 − β)`, soma e conta os passos; com `0 < β < 1` nenhum passo perde nada (o passo é
   inversível e o corte repetido fica abaixo de 1); só o corte inteiro, a luz, é a leitura num ato,
   e a leitura não se inverte.
2. ★★★★ `por_que_o_passo_comprime`: o passo é a onda entre a identidade e o espelho com peso
   `β/2`; a identidade não comprime, o espelho não comprime (é involução), e só a mistura comprime:
   o que atravessa encolhe por `|1 − β| < 1` exatamente quando `0 < β < 2`.
3. ★★★★ `a_luz_separa_as_paridades`: abaixo da luz (`β < 1`) o que atravessa guarda o sinal;
   acima (`1 < β < 2`) o sinal se inverte a cada passo, e ainda comprime; na luz o fator é zero e o
   passo é o único da faixa que não se inverte; em `β = 2` é o espelho.
4. ★★★ `o_que_alfa_e_raiz_de_e_fazem_no_passo`: `ln(α·√e) = ln α + 1/2`; o passo de `α·√e` é o
   de paridade direta exatamente quando `α < e^{−1/2}`, é a luz exatamente quando `α = e^{−1/2}`, e
   é de paridade invertida exatamente quando `e^{−1/2} < α < 2·e^{−1/2}`.
5. ★★★★ `a_menor_compressao_do_range`: entre as divisões do range por um inteiro `m ≥ 2`, a menor
   compressão é `ln 2`, só em `m = 2`; o corte que a faz é `β = 1/2`, o único com `ln 2`; betatgl,
   abaixo de `1/2`, comprime menos que `ln 2` por passo; `n` letras custam `n·ln 2`: `(1 − β)^k ≤
   2^{−n}` ⇔ `n·ln 2 ≤ k·(−ln(1 − β))`; no par consciente de `n` estados por lado, a compressão
   do range na metade de C3 é `ln n`, mínima, `ln 2`, só em `n = 2`.
6. ★★★★ `a_dicotomia_de_zenao_e_o_corte_do_nome`: o corte `1/2` repetido é a dicotomia de Zenão
   (`1/2 + 1/4 + …`); o resto se divide ao meio a cada passo, nunca é zero, e só o limite é 1; o
   fator `1/2` é o `λ` de Cuntz.

7. ★★★★ `a_contencao_nao_se_mede_so_o_barramento`: na leitura (a contenção) todo passo é o mesmo,
   nada nela mede `β`; no que atravessa (o barramento) o passo é `1 − β`, e o barramento mede `β`
   exatamente.
8. ★★★★ `o_observador_e_o_passo`: toda leitura feita do passo vê só o produto `a·b`, e o passo vê
   exatamente o produto; de dentro, `α` só se lê relativo ao `√e`: `a·√e = β ⇔ a = β·e^{−1/2}`.

9. ★★★★ `a_relatividade_no_barramento`: dois passos que se encontram são um só passo, a contenção
   não muda, o barramento composto é o produto dos barramentos, e em velocidades é a soma de
   Einstein já selada, abaixo da luz.
10. ★★★★ `o_barramento_inverte_as_posicoes`: o barramento é o retorno do eco da velocidade,
    `(c − v)/(c + v) = 1 − β`; trocar as posições (`v ↦ −v`) o inverte, `1/(1 − β)`; na
    composição a troca não muda nada (a soma do corte é simétrica); o espelho inverte o que
    atravessa e não toca a contenção.
11. ★★★★ `alfa_representa_a_compressao_do_fator_minimo` (fala de 30/12: «a representação
    algébrica da compressão do fator mínimo em ln2»): no interior `0 < α < e^{−1/2}`, os bits de um
    passo de `α·√e` (a compressão em unidades de `ln 2`) devolvem `α` exatamente,
    `α = e^{−1/2}·(1 − 2^{−b})`, e o ordenam sem perda; uma letra custa o teto de `1/b` passos; a
    letra é exata em `k` passos só para `α = e^{−1/2}·(1 − 2^{−1/k})`, que decresce em `k`; um passo
    é uma letra só em `α = e^{−1/2}/2`.

**Paredes, em teorema.**

* ★★★★ `a_compressao_nao_ve_a_fatoracao`: o passo vê exatamente `β` e só `β`: dois pares `(a, b)`
  dão o mesmo passo exatamente quando `a·b` é o mesmo, e todo `β` vem de infinitos pares. A
  leitura «α é a membrana entre o leitor e a máquina, √e o registro radical» não sai da compressão
  (o operador trocou «membrana» pela formulação do item 11, que é teorema com `√e` fixo). O que
  é de cada fator em teorema: `√e` acrescenta meia nat (selado
  `AEmergenciaDeBetatgl.a_radicalizacao_entropica`, refeito aqui), `α` carrega `c`
  (`AConstanteDaLuzEOCorte.a_luz_esta_dentro_de_betatgl`), e nada fixa o valor de `α`
  (`AEmergenciaDeBetatgl.a_formula_nao_fixa_o_valor`).
* ★★★★ `nao_ha_menor_compressao_por_corte`: entre os cortes `0 < β < 1` não há menor compressão:
  toda compressão `r > 0` é a de um corte. `ln 2` é o menor só entre as divisões inteiras.
* `fora_da_faixa_nao_converge`: com `|1 − β| ≥ 1` e `p ≠ 1`, o passo repetido não chega à leitura.
* ★★★★ `entre_duas_letras_inteiras_nao_ha_passo_inteiro`: nada no passo força uma letra a ser um
  número inteiro de passos; entre `e^{−1/2}·(1 − 2^{−1/(k+1)})` e `e^{−1/2}·(1 − 2^{−1/k})` nenhum
  número de passos fecha a letra exatamente.

`AFronteira` não se move com este módulo.
-/

namespace TGLExt.OOperadorDeCompressaoDoRange

open Filter Topology TGLExt.AConstanteDaLuzEOCorte

/-! ## 1. O fator do range, o passo, o espelho e a onda -/

section Algebra

variable {A : Type*} [Ring A] [Algebra ℝ A]

/-- O fator do range: fixa a leitura `p` e multiplica por `a` o que atravessa, `1 − p`. -/
def fator (p : A) (a : ℝ) : A := p + a • (1 - p)

/-- O passo de corte `β` com a leitura `p`: `(1 − β)·1 + β·p`. -/
def passo (β : ℝ) (p : A) : A := (1 - β) • (1 : A) + β • p

/-- O espelho da leitura: `2p − 1`. -/
def espelho (p : A) : A := (2 : ℝ) • p - 1

/-- A onda entre a identidade e o espelho: `(1 − s)·1 + s·espelho`. -/
def onda (s : ℝ) (p : A) : A := (1 - s) • (1 : A) + s • espelho p

theorem passo_eq_fator (β : ℝ) (p : A) : passo β p = fator p (1 - β) := by
  unfold passo fator
  module

theorem espelho_eq_fator (p : A) : espelho p = fator p (-1) := by
  unfold espelho fator
  module

theorem onda_eq_fator (s : ℝ) (p : A) : onda s p = fator p (1 - 2 * s) := by
  unfold onda espelho fator
  module

/-- O passo é a onda com o peso `β/2` no espelho (como no selado `o_passo_do_kernel_e_a_onda`). -/
theorem o_passo_e_a_onda (β : ℝ) (p : A) : passo β p = onda (β / 2) p := by
  rw [passo_eq_fator, onda_eq_fator]
  congr 1
  ring

theorem fator_um (p : A) : fator p 1 = 1 := by
  simp [fator]

theorem fator_zero (p : A) : fator p 0 = p := by
  simp [fator]

theorem passo_zero (p : A) : passo 0 p = 1 := by
  simp [passo]

/-- O corte inteiro é a leitura: a luz lê num ato. -/
theorem passo_um (p : A) : passo 1 p = p := by
  simp [passo]

theorem passo_dois (p : A) : passo 2 p = espelho p := by
  rw [passo_eq_fator, espelho_eq_fator]
  norm_num

variable {p : A}

theorem leitura_mul_resto (hp : p * p = p) : p * (1 - p) = 0 := by
  rw [mul_sub, mul_one, hp, sub_self]

theorem resto_mul_leitura (hp : p * p = p) : (1 - p) * p = 0 := by
  rw [sub_mul, one_mul, hp, sub_self]

theorem resto_mul_resto (hp : p * p = p) : (1 - p) * (1 - p) = 1 - p := by
  rw [sub_mul, one_mul, leitura_mul_resto hp, sub_zero]

/-- ★★★ Os fatores compõem multiplicando: o range é a reta dos fatores. -/
theorem fator_mul (hp : p * p = p) (a b : ℝ) : fator p a * fator p b = fator p (a * b) := by
  unfold fator
  rw [add_mul, mul_add, mul_add, hp, mul_smul_comm, leitura_mul_resto hp, smul_mul_assoc,
    resto_mul_leitura hp, smul_mul_assoc, mul_smul_comm, resto_mul_resto hp, smul_smul]
  simp only [smul_zero, add_zero, zero_add]

theorem fator_pow (hp : p * p = p) (a : ℝ) (k : ℕ) : fator p a ^ k = fator p (a ^ k) := by
  induction k with
  | zero => simp [fator_um]
  | succ k ih => rw [pow_succ, ih, fator_mul hp, pow_succ]

/-- ★★★ Dois passos são um passo de `somaDoCorte`. -/
theorem passo_mul (hp : p * p = p) (β γ : ℝ) :
    passo β p * passo γ p = passo (somaDoCorte β γ) p := by
  rw [passo_eq_fator, passo_eq_fator, passo_eq_fator, fator_mul hp, o_residuo_multiplica]

/-- ★★★ `k` passos são o corte repetido. -/
theorem passo_pow (hp : p * p = p) (β : ℝ) (k : ℕ) :
    passo β p ^ k = passo (corteRepetido β k) p := by
  rw [passo_eq_fator, passo_eq_fator, fator_pow hp]
  unfold corteRepetido
  rw [sub_sub_cancel]

/-- ★★★ O espelho é uma involução: não comprime nada. -/
theorem o_espelho_e_involucao (hp : p * p = p) : espelho p * espelho p = 1 := by
  rw [espelho_eq_fator, fator_mul hp]
  norm_num [fator_um]

/-- Fora do zero, o fator se inverte: nenhum passo de fator não nulo perde o que atravessa. -/
theorem fator_inverso (hp : p * p = p) {a : ℝ} (ha : a ≠ 0) :
    fator p a * fator p a⁻¹ = 1 ∧ fator p a⁻¹ * fator p a = 1 := by
  refine ⟨?_, ?_⟩
  · rw [fator_mul hp, mul_inv_cancel₀ ha, fator_um]
  · rw [fator_mul hp, inv_mul_cancel₀ ha, fator_um]

/-- Uma leitura própria não se inverte. -/
theorem a_leitura_nao_se_inverte (hp : p * p = p) (hp1 : p ≠ 1) : ¬ IsUnit p := by
  intro hu
  apply hp1
  have h : p * p = p * 1 := by rw [hp, mul_one]
  exact hu.mul_left_cancel h

/-- ★★★★ SÓ A LUZ NÃO SE INVERTE: com uma leitura própria, o passo de corte `β` é inversível
    exatamente quando `β ≠ 1`. -/
theorem so_a_luz_nao_se_inverte (hp : p * p = p) (hp1 : p ≠ 1) (β : ℝ) :
    IsUnit (passo β p) ↔ β ≠ 1 := by
  constructor
  · rintro hu rfl
    rw [passo_um] at hu
    exact a_leitura_nao_se_inverte hp hp1 hu
  · intro hβ
    have ha : (1 - β) ≠ 0 := sub_ne_zero.mpr (Ne.symm hβ)
    obtain ⟨h1, h2⟩ := fator_inverso hp ha
    rw [passo_eq_fator]
    exact ⟨⟨_, _, h1, h2⟩, rfl⟩

/-- O resto de uma leitura própria não é zero. -/
theorem resto_ne_zero (hp1 : p ≠ 1) : (1 : A) - p ≠ 0 := by
  intro h
  exact hp1 (sub_eq_zero.mp h).symm

/-- ★★★ O fator vê o seu número: com uma leitura própria, fatores iguais têm o mesmo número. -/
theorem o_fator_ve_o_numero (hp1 : p ≠ 1) {a b : ℝ} (h : fator p a = fator p b) : a = b := by
  unfold fator at h
  have h' : a • (1 - p) = b • (1 - p) := add_left_cancel h
  exact smul_left_injective ℝ (resto_ne_zero hp1) h'

/-- ★★★ O passo vê exatamente `β`. -/
theorem o_passo_ve_beta (hp1 : p ≠ 1) {β γ : ℝ} : passo β p = passo γ p ↔ β = γ := by
  constructor
  · intro h
    rw [passo_eq_fator, passo_eq_fator] at h
    have := o_fator_ve_o_numero hp1 h
    linarith
  · rintro rfl
    rfl

/-- ★★★★ PAREDE: A COMPRESSÃO NÃO VÊ A FATORAÇÃO. O passo de `a·b` só vê o produto: dois pares
    dão o mesmo passo exatamente quando o produto é o mesmo, e todo `β` vem de infinitos pares. -/
theorem a_compressao_nao_ve_a_fatoracao (hp1 : p ≠ 1) :
    (∀ a b a' b' : ℝ, passo (a * b) p = passo (a' * b') p ↔ a * b = a' * b') ∧
      ∀ β a : ℝ, a ≠ 0 → passo (a * (β / a)) p = passo β p := by
  refine ⟨fun a b a' b' => o_passo_ve_beta hp1, fun β a ha => ?_⟩
  rw [mul_div_cancel₀ β ha]

end Algebra

/-! ## 2. A compressão converge na leitura, e só na faixa -/

section Normado

variable {A : Type*} [NormedRing A] [NormedAlgebra ℝ A] {p : A}

theorem passo_pow_eq (hp : p * p = p) (β : ℝ) (k : ℕ) :
    passo β p ^ k = p + (1 - β) ^ k • (1 - p) := by
  rw [passo_eq_fator, fator_pow hp]
  rfl

/-- ★★★ Na faixa `|1 − β| < 1`, o passo repetido converge à leitura. -/
theorem o_passo_repetido_converge_a_leitura (hp : p * p = p) {β : ℝ} (hβ : |1 - β| < 1) :
    Tendsto (fun k : ℕ => passo β p ^ k) atTop (𝓝 p) := by
  have h0 : Tendsto (fun k : ℕ => (1 - β) ^ k) atTop (𝓝 0) :=
    tendsto_pow_atTop_nhds_zero_of_abs_lt_one hβ
  have h1 := (h0.smul_const (1 - p)).const_add p
  simp only [zero_smul, add_zero] at h1
  simpa only [passo_pow_eq hp] using h1

/-- ★★★ Fora da faixa, com uma leitura própria, o passo repetido não chega à leitura. -/
theorem fora_da_faixa_nao_converge (hp : p * p = p) (hp1 : p ≠ 1) {β : ℝ} (hβ : 1 ≤ |1 - β|) :
    ¬ Tendsto (fun k : ℕ => passo β p ^ k) atTop (𝓝 p) := by
  intro h
  have hq : 0 < ‖(1 : A) - p‖ := norm_pos_iff.mpr (resto_ne_zero hp1)
  have h2 : Tendsto (fun k : ℕ => ‖passo β p ^ k - p‖) atTop (𝓝 0) := by
    have := (h.sub_const p).norm
    simpa using this
  have hge : ∀ k : ℕ, ‖(1 : A) - p‖ ≤ ‖passo β p ^ k - p‖ := by
    intro k
    rw [passo_pow_eq hp, add_sub_cancel_left, norm_smul, norm_pow, Real.norm_eq_abs]
    have : 1 ≤ |1 - β| ^ k := one_le_pow₀ hβ
    nlinarith
  have hlim := ge_of_tendsto' h2 hge
  linarith

end Normado

/-! ## 3. Os regimes do passo: paridade direta, luz, paridade invertida, espelho -/

/-- O fator do que atravessa comprime exatamente na faixa `0 < β < 2`. -/
theorem a_faixa_da_compressao (β : ℝ) : |1 - β| < 1 ↔ 0 < β ∧ β < 2 := by
  rw [abs_lt]
  constructor
  · rintro ⟨h1, h2⟩
    exact ⟨by linarith, by linarith⟩
  · rintro ⟨h1, h2⟩
    exact ⟨by linarith, by linarith⟩

/-- Acima da luz o sinal do que atravessa se inverte a cada passo. -/
theorem a_paridade_invertida {β : ℝ} (hβ : 1 < β) (k : ℕ) :
    (1 - β) ^ (2 * k + 1) < 0 ∧ 0 < (1 - β) ^ (2 * k) := by
  have hn : 1 - β < 0 := by linarith
  refine ⟨Odd.pow_neg ⟨k, rfl⟩ hn, ?_⟩
  rw [pow_mul]
  exact pow_pos (by nlinarith) k

/-- ★★★★ A LUZ SEPARA AS PARIDADES. Abaixo da luz o fator é positivo (o sinal fica); acima ele é
    negativo (o sinal se inverte a cada passo) e ainda comprime até `β < 2`; na luz o fator é zero,
    e com uma leitura própria o passo da luz é o único da faixa que não se inverte; `β = 2` é o
    espelho, involução. -/
theorem a_luz_separa_as_paridades {A : Type*} [Ring A] [Algebra ℝ A] {p : A}
    (hp : p * p = p) (hp1 : p ≠ 1) :
    (∀ β : ℝ, 0 < 1 - β ↔ β < 1) ∧
    (∀ β : ℝ, 1 < β → β < 2 → 1 - β < 0 ∧ |1 - β| < 1) ∧
    (∀ β : ℝ, 1 - β = 0 ↔ β = 1) ∧
    (∀ β : ℝ, 0 < β → β < 2 → (¬ IsUnit (passo β p) ↔ β = 1)) ∧
    passo 1 p = p ∧ passo 2 p = espelho p ∧ espelho p * espelho p = 1 := by
  refine ⟨fun β => ⟨fun h => by linarith, fun h => by linarith⟩,
    fun β h1 h2 => ⟨by linarith, (a_faixa_da_compressao β).mpr ⟨by linarith, h2⟩⟩,
    fun β => sub_eq_zero.trans eq_comm, fun β _ _ => ?_, passo_um p, passo_dois p,
    o_espelho_e_involucao hp⟩
  rw [so_a_luz_nao_se_inverte hp hp1, not_not]

/-- ★★★★ POR QUE O PASSO COMPRIME. O passo é a onda entre a identidade e o espelho com peso `β/2`.
    A onda de peso `s` é o fator `1 − 2s`: em `s = 0` é a identidade e em `s = 1` é o espelho, e
    nenhuma das duas comprime (fator de módulo 1); em `s = 1/2` é a leitura, a luz; e o que
    atravessa     encolhe, `|1 − 2s| < 1`, exatamente quando `0 < s < 1`, isto é, só na mistura. -/
theorem por_que_o_passo_comprime {A : Type*} [Ring A] [Algebra ℝ A] {p : A} (hp : p * p = p) :
    (∀ β : ℝ, passo β p = onda (β / 2) p) ∧
    (∀ s : ℝ, onda s p = fator p (1 - 2 * s)) ∧
    onda 0 p = 1 ∧ onda 1 p = espelho p ∧ espelho p * espelho p = 1 ∧ onda (1 / 2) p = p ∧
    (∀ s : ℝ, |1 - 2 * s| < 1 ↔ 0 < s ∧ s < 1) := by
  refine ⟨fun β => o_passo_e_a_onda β p, fun s => onda_eq_fator s p, ?_, ?_,
    o_espelho_e_involucao hp, ?_, fun s => ?_⟩
  · rw [onda_eq_fator]; norm_num [fator_um]
  · rw [onda_eq_fator, espelho_eq_fator]; norm_num
  · rw [onda_eq_fator]; norm_num [fator_zero]
  · rw [abs_lt]
    constructor
    · rintro ⟨h1, h2⟩; exact ⟨by linarith, by linarith⟩
    · rintro ⟨h1, h2⟩; exact ⟨by linarith, by linarith⟩

/-! ## 4. A compressão em nats -/

/-- A compressão de um passo de corte, em nats: `−ln(1 − β)` (o dobro da rapidez do corte). -/
noncomputable def nats (β : ℝ) : ℝ := -Real.log (1 - β)

theorem nats_eq_rapidez (β : ℝ) : nats β = 2 * rapidezDoCorte β := by
  unfold nats rapidezDoCorte
  ring

theorem nats_soma {β γ : ℝ} (hβ : β < 1) (hγ : γ < 1) :
    nats (somaDoCorte β γ) = nats β + nats γ := by
  rw [nats_eq_rapidez, nats_eq_rapidez, nats_eq_rapidez, a_rapidez_soma hβ hγ]
  ring

theorem nats_conta (β : ℝ) (k : ℕ) : nats (corteRepetido β k) = k * nats β := by
  rw [nats_eq_rapidez, nats_eq_rapidez, a_rapidez_conta_os_cortes]
  ring

theorem nats_pos {β : ℝ} (h0 : 0 < β) (h1 : β < 1) : 0 < nats β := by
  unfold nats
  have : Real.log (1 - β) < 0 := Real.log_neg (by linarith) (by linarith)
  linarith

theorem nats_do_corte_da_compressao (r : ℝ) : nats (1 - Real.exp (-r)) = r := by
  unfold nats
  rw [sub_sub_cancel, Real.log_exp, neg_neg]

theorem nats_lt_nats {β γ : ℝ} (h : β < γ) (hγ : γ < 1) : nats β < nats γ := by
  unfold nats
  have := Real.log_lt_log (by linarith : (0 : ℝ) < 1 - γ) (by linarith : 1 - γ < 1 - β)
  linarith

theorem nats_meio : nats (1 / 2) = Real.log 2 := by
  unfold nats
  rw [show (1 : ℝ) - 1 / 2 = 2⁻¹ by norm_num, Real.log_inv, neg_neg]

theorem nats_eq_log_dois_sse {β : ℝ} (hβ : β < 1) : nats β = Real.log 2 ↔ β = 1 / 2 := by
  constructor
  · intro h
    have h' : Real.log (1 - β) = Real.log (1 / 2) := by
      rw [one_div, Real.log_inv]
      unfold nats at h
      linarith
    have := Real.log_injOn_pos (Set.mem_Ioi.mpr (by linarith : (0 : ℝ) < 1 - β))
      (Set.mem_Ioi.mpr (by norm_num : (0 : ℝ) < 1 / 2)) h'
    linarith
  · rintro rfl
    exact nats_meio

/-- ★★★★ PAREDE: ENTRE OS CORTES NÃO HÁ MENOR COMPRESSÃO. Toda compressão `r > 0` é a de um corte
    em `(0, 1)`, e nenhum corte comprime menos que todos. -/
theorem nao_ha_menor_compressao_por_corte :
    (∀ r : ℝ, 0 < r → ∃ β : ℝ, 0 < β ∧ β < 1 ∧ nats β = r) ∧
      ¬ ∃ β₀ : ℝ, 0 < β₀ ∧ β₀ < 1 ∧ ∀ β : ℝ, 0 < β → β < 1 → nats β₀ ≤ nats β := by
  have hex : ∀ r : ℝ, 0 < r → ∃ β : ℝ, 0 < β ∧ β < 1 ∧ nats β = r := by
    intro r hr
    refine ⟨1 - Real.exp (-r), ?_, ?_, nats_do_corte_da_compressao r⟩
    · have : Real.exp (-r) < 1 := by
        have h := Real.exp_lt_exp.mpr (show -r < 0 by linarith)
        rwa [Real.exp_zero] at h
      linarith
    · have := Real.exp_pos (-r)
      linarith
  refine ⟨hex, ?_⟩
  rintro ⟨β₀, h0, h1, hmin⟩
  obtain ⟨β, hb0, hb1, hb⟩ := hex (nats β₀ / 2) (by linarith [nats_pos h0 h1])
  have := hmin β hb0 hb1
  rw [hb] at this
  linarith [nats_pos h0 h1]

/-- O corte que divide o range pelo inteiro `m` comprime `ln m`. -/
theorem nats_da_divisao (m : ℕ) : nats (1 - 1 / (m : ℝ)) = Real.log m := by
  unfold nats
  rw [sub_sub_cancel, one_div, Real.log_inv, neg_neg]

/-- ★★★★ A MENOR COMPRESSÃO DO RANGE.
    (i) entre as divisões do range por um inteiro `m ≥ 2`, a compressão é `ln m ≥ ln 2`, com
    igualdade só em `m = 2`;
    (ii) o corte que divide ao meio é `β = 1/2`, e é o único corte com compressão `ln 2`;
    (iii) um corte abaixo de `1/2` (betatgl) comprime menos que `ln 2` por passo;
    (iv) `n` letras custam `n·ln 2`: `(1 − β)^k ≤ (1/2)^n` ⇔ `n·ln 2 ≤ k·nats β`;
    (v) no par de `n` estados por lado, na metade de C3 (`e^S = n` em `d = n²` níveis), a compressão
    do range `ln d − S` é `ln n`, mínima, `ln 2`, só em `n = 2`. -/
theorem a_menor_compressao_do_range :
    (∀ m : ℕ, 2 ≤ m → nats (1 - 1 / (m : ℝ)) = Real.log m ∧ Real.log 2 ≤ Real.log m ∧
      (Real.log m = Real.log 2 ↔ m = 2)) ∧
    (nats (1 / 2) = Real.log 2 ∧ ∀ β : ℝ, β < 1 → (nats β = Real.log 2 ↔ β = 1 / 2)) ∧
    (∀ β : ℝ, β < 1 / 2 → nats β < Real.log 2) ∧
    (∀ (β : ℝ) (n k : ℕ), 0 < β → β < 1 →
      ((1 - β) ^ k ≤ (1 / 2 : ℝ) ^ n ↔ n * Real.log 2 ≤ k * nats β)) ∧
    (∀ n : ℕ, 2 ≤ n → Real.log ((n : ℝ) ^ 2) - Real.log n = Real.log n ∧
      Real.log 2 ≤ Real.log n ∧ (Real.log n = Real.log 2 ↔ n = 2)) := by
  have hm : ∀ m : ℕ, 2 ≤ m → Real.log 2 ≤ Real.log m ∧ (Real.log m = Real.log 2 ↔ m = 2) := by
    intro m h2
    have hm2 : (2 : ℝ) ≤ m := by exact_mod_cast h2
    refine ⟨Real.log_le_log (by norm_num) hm2, ⟨fun h => ?_, fun h => by subst h; norm_num⟩⟩
    have := Real.log_injOn_pos (Set.mem_Ioi.mpr (by linarith : (0 : ℝ) < m))
      (Set.mem_Ioi.mpr (by norm_num : (0 : ℝ) < 2)) h
    exact_mod_cast this
  refine ⟨fun m h2 => ⟨nats_da_divisao m, hm m h2⟩,
    ⟨nats_meio, fun β hβ => nats_eq_log_dois_sse hβ⟩, fun β hβ => ?_, ?_, fun n h2 => ?_⟩
  · rw [← nats_meio]
    exact nats_lt_nats hβ (by norm_num)
  · intro β n k h0 h1
    have hpos : 0 < (1 - β) ^ k := pow_pos (by linarith) k
    have hpos' : 0 < (1 / 2 : ℝ) ^ n := pow_pos (by norm_num) n
    rw [← Real.log_le_log_iff hpos hpos', Real.log_pow, Real.log_pow]
    unfold nats
    rw [one_div, Real.log_inv]
    constructor
    · intro h; linarith
    · intro h; linarith
  · have hn : (0 : ℝ) < n := by exact_mod_cast (by omega : 0 < n)
    refine ⟨?_, hm n h2⟩
    rw [Real.log_pow]
    push_cast
    ring

/-! ## 5. A dicotomia de Zenão é o corte do Nome -/

/-- ★★★★ A DICOTOMIA DE ZENÃO É O CORTE DO NOME. O corte `1/2` repetido `n` vezes é
    `1/2 + 1/4 + … + 1/2ⁿ`; o que falta é `(1/2)ⁿ`, que se divide ao meio a cada passo e nunca é
    zero; o 1 só é o limite. O fator do resto é `1/2`, o `λ` de Cuntz, e a compressão de cada passo
    é `ln 2`. -/
theorem a_dicotomia_de_zenao_e_o_corte_do_nome :
    (∀ n : ℕ, corteRepetido (1 / 2) n = ∑ i ∈ Finset.range n, (1 / 2 : ℝ) ^ (i + 1)) ∧
    (∀ n : ℕ, 1 - corteRepetido (1 / 2) n = (1 / 2 : ℝ) ^ n) ∧
    (∀ n : ℕ, 1 - corteRepetido (1 / 2) (n + 1) = (1 / 2) * (1 - corteRepetido (1 / 2) n)) ∧
    (∀ n : ℕ, 0 < 1 - corteRepetido (1 / 2) n) ∧
    Tendsto (corteRepetido (1 / 2)) atTop (𝓝 1) ∧
    nats (1 / 2) = Real.log 2 := by
  have hresto : ∀ n : ℕ, 1 - corteRepetido (1 / 2) n = (1 / 2 : ℝ) ^ n := by
    intro n
    unfold corteRepetido
    norm_num
  refine ⟨fun n => ?_, hresto, fun n => ?_, fun n => ?_, ?_, nats_meio⟩
  · induction n with
    | zero => simp [corteRepetido]
    | succ n ih =>
      rw [Finset.sum_range_succ, ← ih]
      unfold corteRepetido
      ring
  · rw [hresto, hresto, pow_succ]
    ring
  · rw [hresto]
    exact pow_pos (by norm_num) n
  · have h : Tendsto (fun n : ℕ => (1 / 2 : ℝ) ^ n) atTop (𝓝 0) :=
      tendsto_pow_atTop_nhds_zero_of_lt_one (by norm_num) (by norm_num)
    have h' := h.const_sub (1 : ℝ)
    rw [sub_zero] at h'
    refine h'.congr (fun n => ?_)
    unfold corteRepetido
    norm_num

/-! ## 6. O que `α` e `√e` fazem no passo -/

theorem raiz_de_e (_ : True) : Real.sqrt (Real.exp 1) = Real.exp (1 / 2) := by
  have h : Real.exp 1 = Real.exp (1 / 2) * Real.exp (1 / 2) := by
    rw [← Real.exp_add]; norm_num
  rw [h, Real.sqrt_mul_self (Real.exp_pos _).le]

theorem meio_vezes_menos_meio : Real.exp (1 / 2) * Real.exp (-(1 / 2)) = 1 := by
  rw [← Real.exp_add]; norm_num

/-- ★★★ O QUE `α` E `√e` FAZEM NO PASSO.
    (i) `ln(α·√e) = ln α + 1/2`: o radical acrescenta meia nat;
    (ii) paridade direta (`α·√e < 1`) exatamente quando `α < e^{−1/2}`;
    (iii) a luz (`α·√e = 1`) exatamente quando `α = e^{−1/2}`;
    (iv) paridade invertida que ainda comprime (`1 < α·√e < 2`) exatamente quando
    `e^{−1/2} < α < 2·e^{−1/2}`;
    (v) o espelho (`α·√e = 2`) exatamente quando `α = 2·e^{−1/2}`. -/
theorem o_que_alfa_e_raiz_de_e_fazem_no_passo (α : ℝ) (hα : 0 < α) :
    Real.log (α * Real.sqrt (Real.exp 1)) = Real.log α + 1 / 2 ∧
    (α * Real.sqrt (Real.exp 1) < 1 ↔ α < Real.exp (-(1 / 2))) ∧
    (α * Real.sqrt (Real.exp 1) = 1 ↔ α = Real.exp (-(1 / 2))) ∧
    ((1 < α * Real.sqrt (Real.exp 1) ∧ α * Real.sqrt (Real.exp 1) < 2) ↔
      (Real.exp (-(1 / 2)) < α ∧ α < 2 * Real.exp (-(1 / 2)))) ∧
    (α * Real.sqrt (Real.exp 1) = 2 ↔ α = 2 * Real.exp (-(1 / 2))) := by
  rw [raiz_de_e trivial]
  have he := Real.exp_pos (1 / 2 : ℝ)
  have he' := Real.exp_pos (-(1 / 2) : ℝ)
  have k := meio_vezes_menos_meio
  refine ⟨?_, ⟨fun h => ?_, fun h => ?_⟩, ⟨fun h => ?_, fun h => ?_⟩,
    ⟨fun ⟨h1, h2⟩ => ⟨?_, ?_⟩, fun ⟨h1, h2⟩ => ⟨?_, ?_⟩⟩, ⟨fun h => ?_, fun h => ?_⟩⟩
  · rw [Real.log_mul hα.ne' he.ne', Real.log_exp]
  · nlinarith
  · nlinarith
  · have : α = α * (Real.exp (1 / 2) * Real.exp (-(1 / 2))) := by rw [k, mul_one]
    rw [this, ← mul_assoc, h, one_mul]
  · rw [h, mul_comm, k]
  · nlinarith
  · nlinarith
  · nlinarith
  · nlinarith
  · have : α = α * (Real.exp (1 / 2) * Real.exp (-(1 / 2))) := by rw [k, mul_one]
    rw [this, ← mul_assoc, h]
  · rw [h, mul_assoc, mul_comm (Real.exp (-(1 / 2))), k, mul_one]

/-! ## 7. O observador é o passo; a contenção não se mede, só o barramento -/

section Observador

variable {A : Type*} [Ring A] [Algebra ℝ A] {p : A}

/-- A contenção não vê o passo: na leitura, todo passo é o mesmo. -/
theorem a_contencao_nao_ve_o_passo (hp : p * p = p) (β : ℝ) : p * passo β p = p := by
  rw [passo_eq_fator]
  unfold fator
  rw [mul_add, hp, mul_smul_comm, leitura_mul_resto hp, smul_zero, add_zero]

/-- O barramento carrega o passo: o que atravessa sai multiplicado por `1 − β`. -/
theorem o_barramento_carrega_o_passo (hp : p * p = p) (β : ℝ) :
    (1 - p) * passo β p = (1 - β) • (1 - p) := by
  rw [passo_eq_fator]
  unfold fator
  rw [mul_add, resto_mul_leitura hp, zero_add, mul_smul_comm, resto_mul_resto hp]

/-- ★★★★ A CONTENÇÃO NÃO SE MEDE, SÓ O BARRAMENTO. Com uma leitura própria `p`:
    (i) na contenção (a leitura) todos os passos são o mesmo: nada nela mede `β`;
    (ii) no barramento (o que atravessa) o passo é `1 − β`;
    (iii) o barramento mede `β` exatamente: dois passos dão o mesmo barramento só se `β = γ`. -/
theorem a_contencao_nao_se_mede_so_o_barramento (hp : p * p = p) (hp1 : p ≠ 1) :
    (∀ β γ : ℝ, p * passo β p = p * passo γ p) ∧
    (∀ β : ℝ, (1 - p) * passo β p = (1 - β) • (1 - p)) ∧
    (∀ β γ : ℝ, (1 - p) * passo β p = (1 - p) * passo γ p ↔ β = γ) := by
  refine ⟨fun β γ => by rw [a_contencao_nao_ve_o_passo hp, a_contencao_nao_ve_o_passo hp],
    o_barramento_carrega_o_passo hp, fun β γ => ⟨fun h => ?_, fun h => by rw [h]⟩⟩
  rw [o_barramento_carrega_o_passo hp, o_barramento_carrega_o_passo hp] at h
  have := smul_left_injective ℝ (resto_ne_zero hp1) h
  linarith

/-- ★★★★ O OBSERVADOR É O PASSO, EMERGENTE DO PRODUTO. Com uma leitura própria `p`:
    (i) toda leitura `Φ` feita do passo vê só o produto `a·b`;
    (ii) o passo vê exatamente o produto;
    (iii) de dentro, o fator `α` só se lê relativo ao `√e`: `a·√e = β ⇔ a = β·e^{−1/2}`. -/
theorem o_observador_e_o_passo (hp1 : p ≠ 1) :
    (∀ {X : Type} (Φ : A → X) (a b a' b' : ℝ), a * b = a' * b' →
      Φ (passo (a * b) p) = Φ (passo (a' * b') p)) ∧
    (∀ β γ : ℝ, passo β p = passo γ p ↔ β = γ) ∧
    (∀ β a : ℝ, a * Real.sqrt (Real.exp 1) = β ↔ a = β * Real.exp (-(1 / 2))) := by
  refine ⟨fun Φ a b a' b' h => by rw [h], fun β γ => o_passo_ve_beta hp1, fun β a => ?_⟩
  rw [raiz_de_e trivial]
  have k := meio_vezes_menos_meio
  constructor
  · intro h
    rw [← h, mul_assoc, k, mul_one]
  · intro h
    rw [h, mul_assoc, mul_comm (Real.exp (-(1 / 2))), k, mul_one]

/-- ★★★★ A RELATIVIDADE NO BARRAMENTO. Dois passos que se compõem (dois objetos que se encontram):
    (i) a composição é um só passo, o da soma do corte, e na contenção nada muda;
    (ii) o barramento composto é o produto dos barramentos, `(1 − β)(1 − γ)`;
    (iii) em velocidades, o corte composto é a soma de Einstein (selado
    `o_corte_compoe_como_a_soma_de_einstein`) e fica abaixo da luz;
    (iv) em nats, as compressões somam. -/
theorem a_relatividade_no_barramento (hp : p * p = p) {c β γ : ℝ} (hc : 0 < c) (hβ : β < 1)
    (hγ : γ < 1) :
    passo β p * passo γ p = passo (somaDoCorte β γ) p ∧
    p * (passo β p * passo γ p) = p ∧
    (1 - p) * (passo β p * passo γ p) = ((1 - β) * (1 - γ)) • (1 - p) ∧
    velocidadeDoCorte c (somaDoCorte β γ)
      = somaDeEinstein c (velocidadeDoCorte c β) (velocidadeDoCorte c γ) ∧
    velocidadeDoCorte c (somaDoCorte β γ) < c ∧
    nats (somaDoCorte β γ) = nats β + nats γ := by
  have hs : somaDoCorte β γ < 1 := by
    have h1 := o_residuo_multiplica β γ
    have h2 : 0 < (1 - β) * (1 - γ) := mul_pos (by linarith) (by linarith)
    linarith
  refine ⟨passo_mul hp β γ, ?_, ?_, o_corte_compoe_como_a_soma_de_einstein hc.ne' hβ hγ,
    (a_velocidade_do_corte_fica_abaixo_da_luz hc hs).2, nats_soma hβ hγ⟩
  · rw [passo_mul hp, a_contencao_nao_ve_o_passo hp]
  · rw [passo_mul hp, o_barramento_carrega_o_passo hp, o_residuo_multiplica]

theorem a_contencao_nao_ve_o_fator (hp : p * p = p) (a : ℝ) : p * fator p a = p := by
  unfold fator
  rw [mul_add, hp, mul_smul_comm, leitura_mul_resto hp, smul_zero, add_zero]

/-- ★★★★ O BARRAMENTO INVERTE AS POSIÇÕES.
    (i) o barramento de um corte é o retorno do eco da sua velocidade: `(c − v)/(c + v) = 1 − β`;
    (ii) trocar as posições (`v ↦ −v`) inverte o barramento: `1/(1 − β)`;
    (iii) na composição, trocar quem vem ao encontro de quem não muda nada: a soma do corte é
    simétrica;
    (iv) o espelho inverte o que atravessa e não toca a contenção. -/
theorem o_barramento_inverte_as_posicoes (hp : p * p = p) {c β : ℝ} (hc : 0 < c) (hβ : β < 1) :
    retornoDoEco c (velocidadeDoCorte c β) = 1 - β ∧
    retornoDoEco c (-velocidadeDoCorte c β) = (1 - β)⁻¹ ∧
    (∀ γ : ℝ, somaDoCorte β γ = somaDoCorte γ β) ∧
    espelho p * passo β p = fator p (-(1 - β)) ∧ p * (espelho p * passo β p) = p := by
  have h1 : retornoDoEco c (velocidadeDoCorte c β) = 1 - β :=
    o_retorno_do_eco_e_o_residuo hc.ne' (by linarith)
  have hinv : retornoDoEco c (-velocidadeDoCorte c β) =
      (retornoDoEco c (velocidadeDoCorte c β))⁻¹ := by
    unfold retornoDoEco
    rw [inv_div, sub_neg_eq_add, ← sub_eq_add_neg]
  refine ⟨h1, by rw [hinv, h1], fun γ => somaDoCorte_comm β γ, ?_, ?_⟩
  · rw [espelho_eq_fator, passo_eq_fator, fator_mul hp, neg_one_mul]
  · rw [espelho_eq_fator, passo_eq_fator, fator_mul hp, a_contencao_nao_ve_o_fator hp]

end Observador

/-! ## 8. Síntese -/

/-- ★★★★ BETATGL É O OPERADOR ALGÉBRICO DE COMPRESSÃO DO RANGE. Numa álgebra real com uma leitura
    própria `p` e `0 < β < 1`:
    (i) o passo fixa a leitura e multiplica por `1 − β` o que atravessa;
    (ii) `k` passos são o corte repetido e dois passos compõem pela soma do corte;
    (iii) a compressão em nats soma, conta os passos e é positiva;
    (iv) nenhum passo perde nada: o passo é inversível e o corte repetido fica abaixo de 1;
    (v) o corte inteiro, a luz, é a leitura num ato, e não se inverte;
    (vi) o passo repetido converge à leitura (em álgebra normada, ver
    `o_passo_repetido_converge_a_leitura`). -/
theorem betatgl_e_o_operador_algebrico_de_compressao_do_range {A : Type*} [Ring A]
    [Algebra ℝ A] {p : A} (hp : p * p = p) (hp1 : p ≠ 1) {β : ℝ} (h0 : 0 < β) (h1 : β < 1) :
    passo β p = fator p (1 - β) ∧
    (∀ k : ℕ, passo β p ^ k = passo (corteRepetido β k) p) ∧
    (∀ γ : ℝ, passo β p * passo γ p = passo (somaDoCorte β γ) p) ∧
    (∀ γ : ℝ, γ < 1 → nats (somaDoCorte β γ) = nats β + nats γ) ∧
    (∀ k : ℕ, nats (corteRepetido β k) = k * nats β) ∧ 0 < nats β ∧
    IsUnit (passo β p) ∧ (∀ k : ℕ, corteRepetido β k < 1) ∧
    passo 1 p = p ∧ ¬ IsUnit (passo 1 p) := by
  refine ⟨passo_eq_fator β p, passo_pow hp β, passo_mul hp β, fun γ hγ => nats_soma h1 hγ,
    nats_conta β, nats_pos h0 h1, (so_a_luz_nao_se_inverte hp hp1 β).mpr h1.ne,
    o_inteiro_nao_se_alcanca h1, passo_um p, ?_⟩
  rw [so_a_luz_nao_se_inverte hp hp1, not_not]

/-! ## 9. `α` como a compressão do fator mínimo

Fala do operador (30/12/2026): «a expressão membrana … talvez não seja realmente a melhor
expressão. O que eu quis dizer é a representação algébrica da compressão do fator mínimo em ln2».
-/

/-- A compressão de um passo em bits: em unidades do fator mínimo `ln 2`. -/
noncomputable def bits (β : ℝ) : ℝ := nats β / Real.log 2

/-- O `α` que fecha uma letra (`ln 2`) em exatamente `k` passos: `e^{−1/2}·(1 − 2^{−1/k})`. -/
noncomputable def alfaDaLetra (k : ℕ) : ℝ :=
  Real.exp (-(1 / 2)) * (1 - (2 : ℝ) ^ (-(1 / (k : ℝ))))

theorem dois_elevado_a_menos_bits {β : ℝ} (hβ : β < 1) : (2 : ℝ) ^ (-bits β) = 1 - β := by
  rw [Real.rpow_def_of_pos (by norm_num)]
  unfold bits nats
  have hl : Real.log 2 ≠ 0 := (Real.log_pos one_lt_two).ne'
  rw [show Real.log 2 * -(-Real.log (1 - β) / Real.log 2) = Real.log (1 - β) by field_simp]
  exact Real.exp_log (by linarith)

theorem bits_pos {β : ℝ} (h0 : 0 < β) (h1 : β < 1) : 0 < bits β :=
  div_pos (nats_pos h0 h1) (Real.log_pos one_lt_two)

theorem bits_lt_bits {β γ : ℝ} (h : β < γ) (hγ : γ < 1) : bits β < bits γ :=
  (div_lt_div_iff_of_pos_right (Real.log_pos one_lt_two)).mpr (nats_lt_nats h hγ)

theorem bits_eq_um_sse {β : ℝ} (hβ : β < 1) : bits β = 1 ↔ β = 1 / 2 := by
  have hl : Real.log 2 ≠ 0 := (Real.log_pos one_lt_two).ne'
  rw [← nats_eq_log_dois_sse hβ]
  unfold bits
  rw [div_eq_one_iff_eq hl]

theorem alfa_vezes_raiz_lt_um {α : ℝ} (hα1 : α < Real.exp (-(1 / 2))) :
    α * Real.exp (1 / 2) < 1 := by
  have he := Real.exp_pos (1 / 2 : ℝ)
  have k := meio_vezes_menos_meio
  nlinarith

/-- ★★★★ `α` É A COMPRESSÃO DO FATOR MÍNIMO, LIDA RELATIVA A `√e`. No interior
(`0 < α < e^{−1/2}`), com `b` os bits de um passo de `α·√e`:
    (i) `α = e^{−1/2}·(1 − 2^{−b})`: os bits do passo devolvem `α` exatamente;
    (ii) `α < α'` exatamente quando o passo de `α` comprime menos bits: os bits veem `α` sem perda;
    (iii) um passo é um bit (o passo é a própria divisão ao meio) exatamente quando
    `α = e^{−1/2}/2`. -/
theorem alfa_e_a_compressao_do_fator_minimo {α α' : ℝ} (hα1 : α < Real.exp (-(1 / 2)))
    (hα1' : α' < Real.exp (-(1 / 2))) :
    α = Real.exp (-(1 / 2)) * (1 - (2 : ℝ) ^ (-bits (α * Real.exp (1 / 2)))) ∧
    (α < α' ↔ bits (α * Real.exp (1 / 2)) < bits (α' * Real.exp (1 / 2))) ∧
    (bits (α * Real.exp (1 / 2)) = 1 ↔ α = Real.exp (-(1 / 2)) / 2) := by
  have he := Real.exp_pos (1 / 2 : ℝ)
  have k := meio_vezes_menos_meio
  have hb := alfa_vezes_raiz_lt_um hα1
  have hb' := alfa_vezes_raiz_lt_um hα1'
  refine ⟨?_, ⟨fun h => ?_, fun h => ?_⟩, ?_⟩
  · rw [dois_elevado_a_menos_bits hb]
    linear_combination (-α) * k
  · exact bits_lt_bits (mul_lt_mul_of_pos_right h he) hb'
  · by_contra hc
    rcases (not_lt.mp hc).lt_or_eq with hlt | heq
    · exact lt_asymm h (bits_lt_bits (mul_lt_mul_of_pos_right hlt he) hb)
    · rw [heq] at h
      exact lt_irrefl _ h
  · rw [bits_eq_um_sse hb]
    constructor
    · intro h
      have : α = α * (Real.exp (1 / 2) * Real.exp (-(1 / 2))) := by rw [k, mul_one]
      rw [this, ← mul_assoc, h]
      ring
    · intro h
      rw [h]
      linear_combination (1 / 2 : ℝ) * k

/-- ★★★★ UMA LETRA EM `k` PASSOS. Com `0 < β < 1`, `k` passos comprimem uma letra (`(1 − β)^k ≤
1/2`) exatamente quando `k` é pelo menos o teto de `1/b`, com `b` os bits de um passo. -/
theorem uma_letra_em_k_passos {β : ℝ} (h0 : 0 < β) (h1 : β < 1) (k : ℕ) :
    (1 - β) ^ k ≤ 1 / 2 ↔ ⌈1 / bits β⌉₊ ≤ k := by
  have hq : 0 < 1 - β := by linarith
  have hb := bits_pos h0 h1
  have hl : 0 < Real.log 2 := Real.log_pos one_lt_two
  have e1 : (1 - β) ^ k ≤ 1 / 2 ↔ Real.log 2 ≤ k * nats β := by
    rw [← Real.log_le_log_iff (pow_pos hq k) (by norm_num), Real.log_pow,
      show (1 : ℝ) / 2 = (2 : ℝ)⁻¹ by norm_num, Real.log_inv]
    unfold nats
    constructor <;> intro h <;> linarith
  have e2 : ⌈1 / bits β⌉₊ ≤ k ↔ Real.log 2 ≤ k * nats β := by
    rw [Nat.ceil_le, div_le_iff₀ hb]
    unfold bits
    rw [mul_div_assoc', le_div_iff₀ hl, one_mul]
  rw [e1, e2]

theorem alfaDaLetra_nonneg (k : ℕ) : 0 ≤ alfaDaLetra k := by
  unfold alfaDaLetra
  have : (2 : ℝ) ^ (-(1 / (k : ℝ))) ≤ 1 :=
    Real.rpow_le_one_of_one_le_of_nonpos (by norm_num) (by
      have : (0 : ℝ) ≤ 1 / (k : ℝ) := by positivity
      linarith)
  exact mul_nonneg (Real.exp_pos _).le (by linarith)

theorem alfaDaLetra_um : alfaDaLetra 1 = Real.exp (-(1 / 2)) / 2 := by
  unfold alfaDaLetra
  rw [Nat.cast_one, div_one, Real.rpow_neg_one]
  ring

theorem alfaDaLetra_anti {j k : ℕ} (hj : 1 ≤ j) (hjk : j < k) :
    alfaDaLetra k < alfaDaLetra j := by
  unfold alfaDaLetra
  have hj' : (1 : ℝ) ≤ j := by exact_mod_cast hj
  have hjk' : (j : ℝ) < k := by exact_mod_cast hjk
  have : (2 : ℝ) ^ (-(1 / (j : ℝ))) < (2 : ℝ) ^ (-(1 / (k : ℝ))) := by
    apply Real.rpow_lt_rpow_of_exponent_lt (by norm_num)
    rw [neg_lt_neg_iff]
    exact one_div_lt_one_div_of_lt (by linarith) hjk'
  exact mul_lt_mul_of_pos_left (by linarith) (Real.exp_pos _)

/-- ★★★★ A LETRA EXATA. No interior, `k ≥ 1` passos de `α·√e` comprimem exatamente uma letra
(`(1 − α·√e)^k = 1/2`) exatamente quando `α = e^{−1/2}·(1 − 2^{−1/k})`. -/
theorem a_letra_exata_em_k_passos {α : ℝ} (hα1 : α < Real.exp (-(1 / 2)))
    {k : ℕ} (hk : 1 ≤ k) :
    (1 - α * Real.exp (1 / 2)) ^ k = 1 / 2 ↔ α = alfaDaLetra k := by
  have he := Real.exp_pos (1 / 2 : ℝ)
  have k' := meio_vezes_menos_meio
  have hb := alfa_vezes_raiz_lt_um hα1
  have hq0 : 0 ≤ 1 - α * Real.exp (1 / 2) := by linarith
  set r : ℝ := (2 : ℝ) ^ (-(1 / (k : ℝ))) with hr
  have hr0 : 0 ≤ r := Real.rpow_nonneg (by norm_num) _
  have hkr : r ^ k = 1 / 2 := by
    have hk0 : (k : ℝ) ≠ 0 := by
      have : (1 : ℝ) ≤ k := by exact_mod_cast hk
      linarith
    rw [hr, ← Real.rpow_natCast, ← Real.rpow_mul (by norm_num),
      show -(1 / (k : ℝ)) * (k : ℝ) = -1 by field_simp, Real.rpow_neg_one]
    norm_num
  have hiff : (1 - α * Real.exp (1 / 2)) ^ k = 1 / 2 ↔ 1 - α * Real.exp (1 / 2) = r := by
    rw [← pow_left_inj₀ hq0 hr0 (by omega : k ≠ 0), hkr]
  rw [hiff]
  unfold alfaDaLetra
  rw [← hr]
  constructor
  · intro h
    rw [← h]
    linear_combination (-α) * k'
  · intro h
    rw [h]
    linear_combination (r - 1) * k'

/-- PAREDE. Nada no passo força uma letra a ser um número inteiro de passos: entre duas letras
inteiras consecutivas, nenhum número de passos fecha a letra exatamente. -/
theorem entre_duas_letras_inteiras_nao_ha_passo_inteiro {α : ℝ} {k : ℕ} (hk : 1 ≤ k)
    (h1 : alfaDaLetra (k + 1) < α) (h2 : α < alfaDaLetra k) (hα1 : α < Real.exp (-(1 / 2))) :
    ∀ j : ℕ, (1 - α * Real.exp (1 / 2)) ^ j ≠ 1 / 2 := by
  intro j hj
  rcases Nat.eq_zero_or_pos j with rfl | hj0
  · norm_num at hj
  · have he := (a_letra_exata_em_k_passos hα1 hj0).mp hj
    rw [he] at h1 h2
    rcases lt_trichotomy j k with hlt | heq | hgt
    · exact lt_asymm h2 (alfaDaLetra_anti hj0 hlt)
    · rw [heq] at h2
      exact lt_irrefl _ h2
    · rcases (Nat.succ_le_of_lt hgt).lt_or_eq with hlt' | heq'
      · exact lt_asymm h1 (alfaDaLetra_anti (by omega) hlt')
      · rw [← heq'] at h1
        exact lt_irrefl _ h1

/-- ★★★★ SÍNTESE: `α` REPRESENTA A COMPRESSÃO DO FATOR MÍNIMO. No interior, os bits de um passo
de `α·√e` devolvem `α` e o ordenam sem perda; uma letra (`ln 2`) custa o teto de `1/b` passos; a
letra é exata em `k` passos só para `α = e^{−1/2}·(1 − 2^{−1/k})`, que decresce em `k`; um passo é
uma letra só em `α = e^{−1/2}/2` (o corte `1/2`, o `λ` de Cuntz); e, pela parede, nada no passo
força o número de passos por letra a ser inteiro. -/
theorem alfa_representa_a_compressao_do_fator_minimo {α : ℝ} (hα0 : 0 < α)
    (hα1 : α < Real.exp (-(1 / 2))) :
    α = Real.exp (-(1 / 2)) * (1 - (2 : ℝ) ^ (-bits (α * Real.exp (1 / 2)))) ∧
    (∀ k : ℕ, (1 - α * Real.exp (1 / 2)) ^ k ≤ 1 / 2 ↔
      ⌈1 / bits (α * Real.exp (1 / 2))⌉₊ ≤ k) ∧
    (∀ k : ℕ, 1 ≤ k → ((1 - α * Real.exp (1 / 2)) ^ k = 1 / 2 ↔ α = alfaDaLetra k)) ∧
    (∀ j k : ℕ, 1 ≤ j → j < k → alfaDaLetra k < alfaDaLetra j) ∧
    alfaDaLetra 1 = Real.exp (-(1 / 2)) / 2 := by
  have he := Real.exp_pos (1 / 2 : ℝ)
  refine ⟨(alfa_e_a_compressao_do_fator_minimo hα1 hα1).1,
    uma_letra_em_k_passos (mul_pos hα0 he) (alfa_vezes_raiz_lt_um hα1),
    fun k hk => a_letra_exata_em_k_passos hα1 hk,
    fun j k hj hjk => alfaDaLetra_anti hj hjk, alfaDaLetra_um⟩

end TGLExt.OOperadorDeCompressaoDoRange
