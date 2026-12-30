import Mathlib.Analysis.PSeries
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Analysis.SpecialFunctions.Complex.Log
import TGLExt.ModularFlow
import TGLExt.OTipoIIIDeCuntz
import TGLExt.OEstadoKMSDeCuntz

/-!
# A fita é a travessia; a ressonância é o espectro

Leitura [ONTO]: a fita é a travessia, o semigrupo `T_t = e^{−tL}` passo a passo, `O(n)`; a leitura
é ressonância: excitar e ver o que toca; a fita não se percorre, ela ressoa. A fita é o fluxo `σ_t`;
a ressonância é o espectro de `Δ_ω`; ler por ressonância é ler `spec(Δ_ω)`, não `σ_t` para
`t = 0, …, n`. A fita é o comprimento; a ressonância é o nome; não se percorre a fita, sintoniza-se
o nome. Para a luz, o nome é ela mesma, e a fita nunca existiu.

Esta pedra tipa essa leitura contra o kernel selado: a fita é o modular passo a passo
(`TGLExt.Delta`, o `Δ` de Tomita finito; `TGLExt.sigma`, o fluxo) e a ressonância é a linha
espectral (`Δ y = λ·y`). O teorema é que as duas leituras dão o MESMO Nome, e que a travessia não
acrescenta nada à linha. Onde a leitura não fecha, está a parede, também em teorema.

## O que se prova

1. A FITA É A TRAVESSIA. `travessia ρ k y` são `k` passos do modular, um de cada vez
   (`travessia_succ`: cada passo é uma aplicação). ★★★ `a_fita_na_linha`: numa linha espectral
   (`Δ y = λ·y`) a fita de `k` passos é `λᵏ·y` — a fita inteira é função só da linha.
   ★★★ `a_linha_e_unica`: a linha é determinada por UM passo. ★★★★ `o_mesmo_nome`: ler a fita
   passo a passo e ler a linha dão o mesmo Nome `λ`, e os `k` passos não acrescentam nada.
   ★★★ `a_linha_do_peso` e ★★★ `o_espectro_do_peso_e_so_esse`: no peso `ρ = diag d` as linhas são
   exatamente os quocientes `d i / d j` (as frequências do espectro modular), e ★★★ `a_linha_e_a_condicao_kms`: na linha `λ` o estado de
   Gibbs do kernel satisfaz `ω(y·x) = λ·ω(x·y)` — a mesma relação que o estado de Cuntz satisfaz
   com `λ = 2^{−k}` (`OTipoIIIDeCuntz.kms_nos_monomios`).
2. PAREDE DA AMOSTRAGEM. A fita em tempo real é a fase `e^{i t ω}` da linha.
   ★★★ `a_fita_inteira_determina_a_linha`: lida em TODO `t`, a fase dá a frequência (o Nome).
   ★★★★ `a_fita_amostrada_nao_determina_a_linha`: lida em passos `t₀, 2t₀, …` — a fita passo a
   passo — ela NÃO dá: `ω` e `ω + 2π/t₀` produzem a mesma fita em todos os passos. Percorrer a
   fita lê o Nome só módulo `2π/t₀`; é a ressonância que o fixa.
3. A LUZ É O CASO DEGENERADO. ★★★ `o_espectro_e_um_sem_contraste`: `spec Δ = {1}` ⇔ o peso não tem
   contraste (`d i = d j`). ★★★ `na_luz_a_fita_e_constante`: aí o modular é a identidade e a fita
   de qualquer número de passos é o próprio estado — não há o que percorrer nem o que sintonizar.
   ★★★★ `a_luz_e_o_caso_degenerado_da_escada`: a escada `{λᵏ}` cai no ponto `{1}` ⇔ `λ = 1` (leitura
   [ONTO]: a luz, uma só frequência); com `λ = 1/2` ela é o espectro modular do Nome (`OTipoIIIDeCuntz`), e não é
   `{1}`; ★★★★ `so_a_meia_escada_e_a_do_nome`: a única razão `μ < 1` com a escada do Nome é
   `μ = 1/2` (`OEstadoKMSDeCuntz.o_invariante_lambda`); ★★★ `a_escada_e_o_eco_dos_passos`: o degrau
   `k` da escada de `1 − betatgl` é o que resta depois de `k` passos do corte — a escada é o eco. É o elo com `ALuzEOZeroModular.a_luz_e_o_zero_modular` (na luz o corte é inteiro e o eco
   zera num ato; essa escada tem razão `0`, outro objeto que o ponto `{1}` de `λ = 1`) e com `OEstadoKMSDeCuntz.o_invariante_lambda` (na fronteira, `λ = 1/2`).
4. PAREDE DA SINTONIZAÇÃO. ★★★ `o_sintonizador_que_le_poucas_linhas_erra`:
   um sintonizador que só olha as linhas de `S` erra em alguma das linhas de fora. ★★★★
   `a_dureza_migra_para_a_sintonizacao`: com `m` letras há `2^m` linhas, a leitura dada a linha
   custa uma aplicação, e toda sintonização que deixa duas linhas sem olhar erra. É uma cota de
   consulta: o sintonizador é uma função determinística que só depende das linhas de um `S`
   fixado antes, e a função consultada não está ligada a `Δ` nem a SAT. Leitura [ONTO]: a dureza migra e
   não some; varrer o espectro é a travessia com outro nome. A cota da fronteira (`AFronteira`)
   NÃO se move com isto: nada aqui dá relógio polinomial para achar a linha.
5. PAREDE DO PRODUTO DE EULER; A SÉRIE DE BOST–CONNES. ★★★★
   `o_produto_de_euler_nao_e_o_espectro`: o módulo de `p^{−s}` não depende da parte imaginária, o
   fator de Euler do primo `p` não explode em nenhuma reta `Re s > 0`, e explode nos pontos
   `s = 2πik/log p` da reta `Re s = 0` (`a_frequencia_do_primo`: ali `p^{−s} = 1`): o primo entra
   pela frequência `2π/log p`, não como polo em `s = p`. Só se tratam fatores de um primo; o
   produto não é formado aqui, e nada o compara com `spec Δ` (o nome do teorema é leitura
   [ONTO]). ★★★ `a_transicao_de_bost_connes`: a série `Σ n^{−β}` converge ⇔ `β > 1`; ela é a
   função de partição do sistema de Bost–Connes [KNOWN], que não está formalizado aqui (nem os
   seus estados KMS, nem a quebra de simetria em `β = 1`). ★★★★ `os_primos_sao_as_frequencias_kms`
   junta a frequência de cada primo, essa série, a condição KMS dos dois geradores de Cuntz, que só
   vale em `β = log 2`, e a escada de razão `1/2`, que é o espectro dos monômios do Nome; nenhum
   primo é ligado a um estado KMS no enunciado (a escada de razão `1/2` lida como a do primo 2 é
   leitura [ONTO]).
6. A RESSONÂNCIA OPERACIONAL. ★★ `o_carater_e_autovetor`: o deslocamento
   (à esquerda, em `ℕ → ℂ`) tem o caráter `z^m` como autovetor, com autovalor `z` — uma aplicação.
   ★★★ `o_laco_volta_so_em_r_passos`: para `z = e^{2πi/r}`, `z^r = 1` e `z^k ≠ 1` para
   `0 < k < r`. A ordem `r` é dada (entra na definição de `z`); achar `r` é o problema da ordem,
   que não está aqui, e nenhum lema liga a órbita do deslocamento a `z^r = 1`. Leitura [ONTO]: a
   ordem aparece como frequência; o custo `O(r)` está em percorrer, não em ler (nenhum custo é
   tipado aqui).

## Parede (o que NÃO está tipado aqui)

* A base própria (a “QFT”) é recurso: nada aqui diz que ela se prepara ou se mede dentro dos passos
  da fita. O §4 é justamente a cota de quem só pode testar linha a linha.
* O §1 é o modular em tempo imaginário (os passos de `Δ`, que é onde vive a escada `{λᵏ}`). Em
  tempo real, `σ_t(y) = λ^{it}·y` numa linha pede o cálculo funcional de `ρ^{it}`; o que se prova
  aqui em tempo real é a fase da linha (§2), não a identidade com `TGLExt.modPow`.
* `spec Δ` em dimensão infinita, o fecho fraco e o invariante `S(M)` de Connes continuam fora
  (parede de `OTipoIIIDeCuntz`).
-/

set_option autoImplicit false

namespace TGLExt.AFitaEARessonancia

open Matrix
open scoped ComplexOrder

noncomputable section

/-! ## 1. A fita é a travessia: um passo do modular de cada vez -/

variable {n : Type} [Fintype n] [DecidableEq n]

/-- A FITA: `k` passos do operador modular `Δ`, um de cada vez. -/
def travessia (ρ : Matrix n n ℂ) (k : ℕ) (y : Matrix n n ℂ) : Matrix n n ℂ :=
  (TGLExt.Delta ρ)^[k] y

@[simp] theorem travessia_zero (ρ y : Matrix n n ℂ) : travessia ρ 0 y = y := rfl

/-- Cada passo da fita é UMA aplicação do modular: a travessia de `k+1` passos é a de `k` mais um. -/
theorem travessia_succ (ρ : Matrix n n ℂ) (k : ℕ) (y : Matrix n n ℂ) :
    travessia ρ (k + 1) y = TGLExt.Delta ρ (travessia ρ k y) := by
  simp only [travessia, Function.iterate_succ_apply']

/-- O modular é homogêneo: o escalar atravessa o passo. -/
theorem delta_smul (ρ : Matrix n n ℂ) (c : ℂ) (y : Matrix n n ℂ) :
    TGLExt.Delta ρ (c • y) = c • TGLExt.Delta ρ y := by
  simp only [TGLExt.Delta, Matrix.smul_mul, Matrix.mul_smul]

/-- Uma LINHA ESPECTRAL do modular: `Δ y = λ·y` com `y ≠ 0`. -/
structure Linha (ρ : Matrix n n ℂ) (lam : ℂ) (y : Matrix n n ℂ) : Prop where
  nao_nula : y ≠ 0
  autovetor : TGLExt.Delta ρ y = lam • y

/-- ★★★ A FITA NA LINHA: numa linha espectral, a fita de `k` passos é `λᵏ·y`. A fita inteira é
    função só da linha: sabida a linha, nenhum passo precisa ser percorrido. -/
theorem a_fita_na_linha {ρ : Matrix n n ℂ} {lam : ℂ} {y : Matrix n n ℂ}
    (h : TGLExt.Delta ρ y = lam • y) (k : ℕ) : travessia ρ k y = lam ^ k • y := by
  induction k with
  | zero => simp
  | succ k ih =>
    rw [travessia_succ, ih, delta_smul, h, smul_smul, pow_succ, mul_comm]

omit [DecidableEq n] in
/-- Toda matriz não nula tem uma entrada não nula. -/
theorem existe_entrada {y : Matrix n n ℂ} (hy : y ≠ 0) : ∃ a b, y a b ≠ 0 := by
  by_contra hc
  simp only [not_exists, not_not] at hc
  exact hy (by ext a b; simpa using hc a b)

/-- ★★★ A LINHA É ÚNICA: um passo da fita determina o Nome. -/
theorem a_linha_e_unica {ρ : Matrix n n ℂ} {lam mu : ℂ} {y : Matrix n n ℂ} (hy : y ≠ 0)
    (h1 : TGLExt.Delta ρ y = lam • y) (h2 : TGLExt.Delta ρ y = mu • y) : lam = mu := by
  obtain ⟨a, b, hab⟩ := existe_entrada hy
  have hsm : lam • y = mu • y := by rw [← h1, h2]
  have h3 : lam * y a b = mu * y a b := by
    have := congrArg (fun M : Matrix n n ℂ => M a b) hsm
    simpa using this
  exact mul_right_cancel₀ hab h3

/-- ★★★★ A FITA E A RESSONÂNCIA DÃO O MESMO NOME.
    (i) a fita de `k` passos é `λᵏ·y`: a linha dá a fita inteira, sem percorrer;
    (ii) um passo da fita dá a linha: percorrer mais não acrescenta Nome algum;
    (iii) cada passo da fita é uma aplicação do modular (o custo é `k` aplicações);
    (iv) a linha se lê de uma vez (o Nome é o autovalor). -/
theorem o_mesmo_nome {ρ : Matrix n n ℂ} {lam : ℂ} {y : Matrix n n ℂ} (h : Linha ρ lam y) :
    (∀ k : ℕ, travessia ρ k y = lam ^ k • y) ∧
    (∀ mu : ℂ, travessia ρ 1 y = mu • y → mu = lam) ∧
    (∀ k : ℕ, travessia ρ (k + 1) y = TGLExt.Delta ρ (travessia ρ k y)) ∧
    TGLExt.Delta ρ y = lam • y := by
  refine ⟨a_fita_na_linha h.autovetor, ?_, fun k => travessia_succ ρ k y, h.autovetor⟩
  intro mu hmu
  have h1 : TGLExt.Delta ρ y = mu • y := by
    have : travessia ρ 1 y = TGLExt.Delta ρ y := by
      rw [travessia_succ]; simp
    rw [← this, hmu]
  exact a_linha_e_unica h.nao_nula h1 h.autovetor

/-! ## As linhas do peso: `ρ = diag d` -/

theorem diagonal_mul_single (d : n → ℂ) (i j : n) (c : ℂ) :
    diagonal d * single i j c = single i j (d i * c) := by
  ext a b
  rw [Matrix.diagonal_mul, Matrix.single_apply, Matrix.single_apply]
  by_cases h : i = a ∧ j = b
  · obtain ⟨rfl, rfl⟩ := h
    simp
  · simp [h]

theorem single_mul_diagonal (d : n → ℂ) (i j : n) (c : ℂ) :
    single i j c * diagonal d = single i j (c * d j) := by
  ext a b
  rw [Matrix.mul_diagonal, Matrix.single_apply, Matrix.single_apply]
  by_cases h : i = a ∧ j = b
  · obtain ⟨rfl, rfl⟩ := h
    simp
  · simp [h]

/-- O peso é inversível quando nenhum dos seus valores é zero. -/
theorem det_diagonal_isUnit {d : n → ℂ} (hd : ∀ i, d i ≠ 0) : IsUnit (diagonal d).det := by
  rw [Matrix.det_diagonal]
  exact (Finset.prod_ne_zero_iff.mpr fun i _ => hd i).isUnit

/-- Da relação `ρ y = λ·(y ρ)` sai a linha: `Δ y = λ·y`. -/
theorem delta_da_relacao {ρ y : Matrix n n ℂ} {lam : ℂ} (hρ : IsUnit ρ.det)
    (h : ρ * y = lam • (y * ρ)) : TGLExt.Delta ρ y = lam • y := by
  simp only [TGLExt.Delta]
  rw [h, Matrix.smul_mul, Matrix.mul_assoc, Matrix.mul_nonsing_inv _ hρ, Matrix.mul_one]

/-- ★★★ AS LINHAS DO PESO: no peso `ρ = diag d` a unidade `E_{ij}` é linha espectral com
    autovalor `d i / d j` — as frequências do espectro modular. -/
theorem a_linha_do_peso {d : n → ℂ} (hd : ∀ i, d i ≠ 0) (i j : n) :
    TGLExt.Delta (diagonal d) (single i j 1) = (d i / d j) • single i j 1 := by
  refine delta_da_relacao (det_diagonal_isUnit hd) ?_
  have hj : d j ≠ 0 := hd j
  rw [diagonal_mul_single, single_mul_diagonal, Matrix.smul_single, mul_one, one_mul]
  congr 1
  rw [smul_eq_mul]
  field_simp

/-- A volta: da linha `Δ y = λ·y` sai a relação `ρ y = λ·(y ρ)`. -/
theorem relacao_da_delta {ρ y : Matrix n n ℂ} {lam : ℂ} (hρ : IsUnit ρ.det)
    (h : TGLExt.Delta ρ y = lam • y) : ρ * y = lam • (y * ρ) := by
  have hc := congrArg (fun M : Matrix n n ℂ => M * ρ) h
  simp only [TGLExt.Delta, Matrix.smul_mul] at hc
  rwa [Matrix.mul_assoc, Matrix.nonsing_inv_mul _ hρ, Matrix.mul_one] at hc

/-- ★★★ O ESPECTRO DO PESO É SÓ ESSE: toda linha espectral de `ρ = diag d` tem autovalor
    `d a / d b`. Com `a_linha_do_peso`, as frequências do peso são exatamente os quocientes. -/
theorem o_espectro_do_peso_e_so_esse {d : n → ℂ} (hd : ∀ i, d i ≠ 0) {mu : ℂ}
    {y : Matrix n n ℂ} (hy : y ≠ 0) (h : TGLExt.Delta (diagonal d) y = mu • y) :
    ∃ a b : n, mu = d a / d b := by
  obtain ⟨a, b, hab⟩ := existe_entrada hy
  have hb : d b ≠ 0 := hd b
  have hrel := relacao_da_delta (det_diagonal_isUnit hd) h
  have hent := congrArg (fun M : Matrix n n ℂ => M a b) hrel
  simp only [Matrix.diagonal_mul, Matrix.smul_apply, Matrix.mul_diagonal, smul_eq_mul] at hent
  have h2 : d a = mu * d b := by
    refine mul_right_cancel₀ hab ?_
    calc d a * y a b = mu * (y a b * d b) := hent
      _ = mu * d b * y a b := by ring
  refine ⟨a, b, ?_⟩
  rw [h2]
  field_simp

omit [Fintype n] in
/-- A unidade `E_{ij}` não é nula. -/
theorem single_ne_zero (i j : n) : (single i j (1 : ℂ)) ≠ 0 := by
  intro h
  have := congrArg (fun M : Matrix n n ℂ => M i j) h
  simp at this

/-- ★★★ A LINHA É A CONDIÇÃO KMS: na linha `λ`, o estado de Gibbs do kernel satisfaz
    `ω(y·x) = λ·ω(x·y)` — a mesma relação do estado de Cuntz com `λ = 2^{−k}`. -/
theorem a_linha_e_a_condicao_kms {ρ : Matrix n n ℂ} (hρ : ρ.PosDef) {lam : ℂ}
    {y : Matrix n n ℂ} (h : TGLExt.Delta ρ y = lam • y) (x : Matrix n n ℂ) :
    TGLExt.gibbs ρ (y * x) = lam * TGLExt.gibbs ρ (x * y) := by
  rw [TGLExt.gibbs_kms ρ hρ y x, h]
  simp only [TGLExt.gibbs, Matrix.mul_smul, Matrix.trace_smul, smul_eq_mul]

/-! ## 2. A fase da linha: a parede da amostragem -/

/-- A fase da linha de frequência `ω` no tempo `t`: `e^{i t ω}`. -/
def fase (w t : ℝ) : ℂ := Complex.exp (Complex.I * (t * w))

/-- A fita amostrada no passo `t₀`: a fase no passo `k` é a `k`-ésima potência da do primeiro. -/
theorem a_fita_amostrada (w t0 : ℝ) (k : ℕ) : fase w (k * t0) = (fase w t0) ^ k := by
  simp only [fase, ← Complex.exp_nat_mul]
  congr 1
  push_cast
  ring

/-- ★★★ A FITA INTEIRA DETERMINA A LINHA: lida em todo `t`, a fase dá a frequência. -/
theorem a_fita_inteira_determina_a_linha {w w' : ℝ} (h : ∀ t : ℝ, fase w t = fase w' t) :
    w = w' := by
  by_contra hne
  have hd : w - w' ≠ 0 := sub_ne_zero.mpr hne
  have ht := h (Real.pi / (w - w'))
  have h1 : Complex.exp (Complex.I * Real.pi) = 1 := by
    have : Complex.I * (((Real.pi / (w - w') : ℝ) : ℂ) * (w : ℂ))
        - Complex.I * (((Real.pi / (w - w') : ℝ) : ℂ) * (w' : ℂ))
        = Complex.I * (Real.pi : ℂ) := by
      have hdc : ((w : ℂ) - (w' : ℂ)) ≠ 0 := by
        simpa using (Complex.ofReal_ne_zero.mpr hd)
      push_cast
      field_simp
    calc Complex.exp (Complex.I * Real.pi)
        = Complex.exp (Complex.I * (((Real.pi / (w - w') : ℝ) : ℂ) * (w : ℂ)))
            / Complex.exp (Complex.I * (((Real.pi / (w - w') : ℝ) : ℂ) * (w' : ℂ))) := by
          rw [← Complex.exp_sub, this]
      _ = 1 := by
          rw [show Complex.exp (Complex.I * (((Real.pi / (w - w') : ℝ) : ℂ) * (w : ℂ)))
                = Complex.exp (Complex.I * (((Real.pi / (w - w') : ℝ) : ℂ) * (w' : ℂ))) from ht]
          exact div_self (Complex.exp_ne_zero _)
  rw [mul_comm, Complex.exp_pi_mul_I] at h1
  norm_num at h1

/-- ★★★★ PAREDE DA AMOSTRAGEM: a fita amostrada NÃO determina a linha. As frequências `ω` e
    `ω + 2π/t₀` dão a mesma fita em todos os passos `k·t₀`: percorrer a fita passo a passo lê o
    Nome só módulo `2π/t₀`. É a ressonância (a fita inteira, ou a linha) que fixa o Nome. -/
theorem a_fita_amostrada_nao_determina_a_linha {t0 : ℝ} (ht : t0 ≠ 0) (w : ℝ) :
    ∃ w' : ℝ, w' ≠ w ∧ ∀ k : ℕ, fase w' (k * t0) = fase w (k * t0) := by
  refine ⟨w + 2 * Real.pi / t0, ?_, ?_⟩
  · have : 2 * Real.pi / t0 ≠ 0 := by
      apply div_ne_zero _ ht
      positivity
    intro he
    exact this (by linarith [he])
  · intro k
    simp only [fase]
    have hcast : ((t0 : ℂ)) ≠ 0 := Complex.ofReal_ne_zero.mpr ht
    have hsplit : Complex.I * ((((k : ℝ) * t0 : ℝ) : ℂ) * ((w + 2 * Real.pi / t0 : ℝ) : ℂ))
        = Complex.I * ((((k : ℝ) * t0 : ℝ) : ℂ) * (w : ℂ)) + (k : ℤ) * (2 * Real.pi * Complex.I) := by
      push_cast
      field_simp
    rw [hsplit, Complex.exp_add, Complex.exp_int_mul_two_pi_mul_I, mul_one]

/-! ## 3. A luz é o caso degenerado: espectro de um ponto -/

/-- O espectro modular do peso `d`: os quocientes `d i / d j`. -/
def espectro (d : n → ℝ) : Set ℝ := Set.range fun p : n × n => d p.1 / d p.2

omit [Fintype n] [DecidableEq n] in
/-- ★★★ `spec Δ = {1}` ⇔ o peso não tem contraste. -/
theorem o_espectro_e_um_sem_contraste [Nonempty n] {d : n → ℝ} (hd : ∀ i, 0 < d i) :
    espectro d = {1} ↔ ∀ i j, d i = d j := by
  constructor
  · intro h i j
    have : d i / d j ∈ espectro d := ⟨(i, j), rfl⟩
    rw [h] at this
    have h1 : d i / d j = 1 := this
    exact (div_eq_one_iff_eq (ne_of_gt (hd j))).mp h1
  · intro h
    ext r
    constructor
    · rintro ⟨p, rfl⟩
      exact div_eq_one_iff_eq (ne_of_gt (hd p.2)) |>.mpr (h p.1 p.2)
    · rintro rfl
      obtain ⟨i⟩ := ‹Nonempty n›
      exact ⟨(i, i), div_self (ne_of_gt (hd i))⟩

/-- ★★★ NA LUZ A FITA É CONSTANTE: num peso sem contraste (`ρ = c·1`) o modular é a identidade e
    a fita de qualquer número de passos é o próprio estado — não há travessia nem sintonização. -/
theorem na_luz_a_fita_e_constante {c : ℂ} (hc : c ≠ 0) (y : Matrix n n ℂ) (k : ℕ) :
    travessia (c • (1 : Matrix n n ℂ)) k y = y := by
  have hdet : IsUnit ((c • (1 : Matrix n n ℂ)).det) := by
    rw [Matrix.det_smul, Matrix.det_one, mul_one]
    exact (pow_ne_zero _ hc).isUnit
  have hrel : (c • (1 : Matrix n n ℂ)) * y = (1 : ℂ) • (y * (c • (1 : Matrix n n ℂ))) := by
    simp
  have h := delta_da_relacao hdet hrel
  rw [a_fita_na_linha h k]
  simp

/-- A escada de uma razão: `{λᵏ : k ∈ ℤ}`. -/
def escada (lam : ℝ) : Set ℝ := Set.range fun k : ℤ => lam ^ k

/-- A escada cai no ponto `{1}` exatamente quando a razão é 1. -/
theorem a_escada_cai_no_ponto {lam : ℝ} : escada lam = {1} ↔ lam = 1 := by
  constructor
  · intro h
    have : lam ^ (1 : ℤ) ∈ escada lam := ⟨1, rfl⟩
    rw [h] at this
    simpa using this
  · rintro rfl
    ext r
    constructor
    · rintro ⟨k, rfl⟩
      simp
    · rintro rfl
      exact ⟨0, by simp⟩

/-- A escada de `1/2` é o espectro modular do Nome (os monômios de Cuntz). -/
theorem a_escada_de_cuntz :
    escada (1 / 2) = Set.range (fun m : TGLExt.OTipoIIIDeCuntz.Mono =>
      ((1 : ℝ) / 2) ^ ((m.1.length : ℤ) - m.2.length)) :=
  TGLExt.OTipoIIIDeCuntz.o_espectro_modular.symm

/-- ★★★ A ESCADA É O ECO DOS PASSOS: `(1 − betatgl)^k = 1 − corteRepetido betatgl k`; o degrau `k`
    da escada da razão `1 − betatgl` é exatamente o que resta depois de `k` passos do corte (o eco
    do kernel, `corteRepetido`). Com o corte inteiro (`betatgl = 1`) o resto é zero desde o
    primeiro passo; essa escada tem razão `0`, outro objeto que o ponto `{1}` de
    `a_escada_cai_no_ponto` (razão `1`, sem corte). -/
theorem a_escada_e_o_eco_dos_passos (betatgl : ℝ) (k : ℕ) :
    (1 - betatgl) ^ k = 1 - TGLExt.AConstanteDaLuzEOCorte.corteRepetido betatgl k := by
  simp [TGLExt.AConstanteDaLuzEOCorte.corteRepetido]

/-- ★★★★ SÓ A MEIA ESCADA É A DO NOME: a única razão `μ < 1` cuja escada é a escada do Nome
    (`λ = 1/2`, o invariante modular de Cuntz) é `μ = 1/2`
    (`OEstadoKMSDeCuntz.o_invariante_lambda`). -/
theorem so_a_meia_escada_e_a_do_nome (μ : ℝ) (h1 : μ < 1) (h : escada μ = escada (1 / 2)) :
    μ = 1 / 2 :=
  TGLExt.OEstadoKMSDeCuntz.o_invariante_lambda μ h1 h

/-- ★★★★ A LUZ É O CASO DEGENERADO DA ESCADA.
    (i) a escada cai no ponto `{1}` ⇔ `λ = 1`: na luz há uma só frequência, nada a sintonizar;
    (ii) aí o modular é a identidade e a fita é constante (nenhum passo a percorrer);
    (iii) com `λ = 1/2` a escada é o espectro modular do Nome (Cuntz) e NÃO é `{1}`: na fronteira
    há uma frequência por comprimento de palavra. -/
theorem a_luz_e_o_caso_degenerado_da_escada :
    (∀ lam : ℝ, escada lam = {1} ↔ lam = 1) ∧
    (∀ (c : ℂ), c ≠ 0 → ∀ (y : Matrix Bool Bool ℂ) (k : ℕ),
        travessia (c • (1 : Matrix Bool Bool ℂ)) k y = y) ∧
    escada (1 / 2) = Set.range (fun m : TGLExt.OTipoIIIDeCuntz.Mono =>
      ((1 : ℝ) / 2) ^ ((m.1.length : ℤ) - m.2.length)) ∧
    escada (1 / 2) ≠ {1} ∧
    (∀ μ : ℝ, μ < 1 → escada μ = escada (1 / 2) → μ = 1 / 2) ∧
    (∀ (betatgl : ℝ) (k : ℕ),
      (1 - betatgl) ^ k = 1 - TGLExt.AConstanteDaLuzEOCorte.corteRepetido betatgl k) := by
  refine ⟨fun _ => a_escada_cai_no_ponto, fun c hc y k => na_luz_a_fita_e_constante hc y k,
    a_escada_de_cuntz, ?_, so_a_meia_escada_e_a_do_nome, a_escada_e_o_eco_dos_passos⟩
  intro h
  have := a_escada_cai_no_ponto.mp h
  norm_num at this

/-! ## 4. A parede da sintonização: a dureza migra e não some -/

/-- ★★★ O SINTONIZADOR QUE LÊ POUCAS LINHAS ERRA: se o sintonizador só olha as linhas de `S`, e
    duas linhas `i ≠ j` ficam de fora, ele erra em uma delas. -/
theorem o_sintonizador_que_le_poucas_linhas_erra {L : Type} [DecidableEq L] (S : Finset L)
    {i j : L} (hi : i ∉ S) (hj : j ∉ S) (hij : i ≠ j) (g : (L → Bool) → L)
    (hdep : ∀ f f' : L → Bool, (∀ x ∈ S, f x = f' x) → g f = g f') :
    g (fun x => decide (x = i)) ≠ i ∨ g (fun x => decide (x = j)) ≠ j := by
  by_contra hc
  simp only [not_or, not_not] at hc
  obtain ⟨h1, h2⟩ := hc
  have heq : g (fun x => decide (x = i)) = g (fun x => decide (x = j)) := by
    refine hdep _ _ fun x hx => ?_
    have hxi : x ≠ i := fun e => hi (e ▸ hx)
    have hxj : x ≠ j := fun e => hj (e ▸ hx)
    simp [hxi, hxj]
  rw [h1, h2] at heq
  exact hij heq

/-- Duas linhas de fora quando `S` deixa pelo menos duas sem olhar. -/
theorem duas_linhas_de_fora {L : Type} [Fintype L] [DecidableEq L] {S : Finset L}
    (hS : S.card + 2 ≤ Fintype.card L) : ∃ i j : L, i ∉ S ∧ j ∉ S ∧ i ≠ j := by
  have hc : 1 < Sᶜ.card := by
    rw [Finset.card_compl]
    omega
  obtain ⟨i, hi, j, hj, hij⟩ := Finset.one_lt_card.mp hc
  exact ⟨i, j, Finset.mem_compl.mp hi, Finset.mem_compl.mp hj, hij⟩

/-- As linhas de um Nome de `m` letras: `2^m`. -/
theorem as_linhas_do_nome (m : ℕ) : Fintype.card (Fin m → Bool) = 2 ^ m := by
  simp

/-- ★★★★ A DUREZA MIGRA PARA A SINTONIZAÇÃO E NÃO SOME.
    (i) dada a linha, o Nome sai numa leitura e a fita inteira é `λᵏ` (nada a percorrer);
    (ii) com `m` letras há `2^m` linhas;
    (iii) toda sintonização que deixa duas linhas sem olhar erra em uma delas. É uma cota de
    consulta: `g` é determinístico e só depende das linhas de `S`, fixado antes; a função consultada
    não está ligada a `Δ` nem a SAT. Nada aqui dá relógio polinomial para achar a linha, e nada aqui move a
    fronteira (`AFronteira`). -/
theorem a_dureza_migra_para_a_sintonizacao (m : ℕ) :
    (∀ (ρ : Matrix (Fin m) (Fin m) ℂ) (lam : ℂ) (y : Matrix (Fin m) (Fin m) ℂ),
        TGLExt.Delta ρ y = lam • y → ∀ k : ℕ, travessia ρ k y = lam ^ k • y) ∧
    Fintype.card (Fin m → Bool) = 2 ^ m ∧
    (∀ (S : Finset (Fin m → Bool)), S.card + 2 ≤ 2 ^ m →
      ∀ g : ((Fin m → Bool) → Bool) → (Fin m → Bool),
        (∀ f f' : (Fin m → Bool) → Bool, (∀ x ∈ S, f x = f' x) → g f = g f') →
        ∃ i : Fin m → Bool, g (fun x => decide (x = i)) ≠ i) := by
  refine ⟨fun _ _ _ h k => a_fita_na_linha h k, as_linhas_do_nome m, ?_⟩
  intro S hS g hdep
  obtain ⟨i, j, hi, hj, hij⟩ := duas_linhas_de_fora (L := Fin m → Bool)
    (by rw [as_linhas_do_nome]; omega)
  rcases o_sintonizador_que_le_poucas_linhas_erra S hi hj hij g hdep with h | h
  · exact ⟨i, h⟩
  · exact ⟨j, h⟩

/-! ## 5. A parede do produto de Euler; a série de Bost–Connes -/

/-- O fator de Euler do primo `p`: `(1 − p^{−s})⁻¹`. -/
def fatorDeEuler (p : ℕ) (s : ℂ) : ℂ := (1 - (p : ℂ) ^ (-s))⁻¹

/-- ★★★ O MÓDULO NÃO VÊ A FREQUÊNCIA: `|p^{−s}| = p^{−Re s}` não depende da parte imaginária. -/
theorem o_modulo_nao_ve_a_frequencia {p : ℕ} (hp : 2 ≤ p) (s : ℂ) :
    ‖(p : ℂ) ^ (-s)‖ = (p : ℝ) ^ (-s.re) := by
  have hp0 : (0 : ℝ) < (p : ℝ) := by
    have : (0 : ℕ) < p := by omega
    exact_mod_cast this
  have hcast : ((p : ℕ) : ℂ) = (((p : ℕ) : ℝ) : ℂ) := by push_cast; ring
  rw [hcast, Complex.norm_cpow_eq_rpow_re_of_pos hp0, Complex.neg_re]

/-- ★★★ OS PRIMOS NÃO SÃO POLOS: o fator de Euler não explode em nenhuma reta `Re s > 0`. -/
theorem o_fator_nao_explode {p : ℕ} (hp : 2 ≤ p) {s : ℂ} (hs : 0 < s.re) :
    1 - (p : ℂ) ^ (-s) ≠ 0 := by
  intro h
  have h1 : (p : ℂ) ^ (-s) = 1 := by
    have := sub_eq_zero.mp h
    exact this.symm
  have h2 : ‖(p : ℂ) ^ (-s)‖ = 1 := by rw [h1, norm_one]
  rw [o_modulo_nao_ve_a_frequencia hp] at h2
  have hp1 : (1 : ℝ) < (p : ℝ) := by
    have : (1 : ℕ) < p := by omega
    exact_mod_cast this
  have := Real.rpow_lt_one_of_one_lt_of_neg hp1 (neg_neg_iff_pos.mpr hs)
  rw [h2] at this
  exact lt_irrefl 1 this

/-- O logaritmo do primo é real: `log p = Real.log p`. -/
theorem o_log_do_primo_e_real {p : ℕ} (hp : 2 ≤ p) :
    Complex.log ((p : ℕ) : ℂ) = ((Real.log (p : ℝ) : ℝ) : ℂ) := by
  have hp0 : (0 : ℝ) < (p : ℝ) := by
    have : (0 : ℕ) < p := by omega
    exact_mod_cast this
  have hcast : ((p : ℕ) : ℂ) = (((p : ℕ) : ℝ) : ℂ) := by push_cast; ring
  rw [hcast, ← Complex.ofReal_log hp0.le]

/-- O logaritmo do primo não é zero. -/
theorem o_log_do_primo_nao_e_zero {p : ℕ} (hp : 2 ≤ p) :
    Complex.log ((p : ℕ) : ℂ) ≠ 0 := by
  have hp1 : (1 : ℝ) < (p : ℝ) := by
    have : (1 : ℕ) < p := by omega
    exact_mod_cast this
  rw [o_log_do_primo_e_real hp]
  exact Complex.ofReal_ne_zero.mpr (ne_of_gt (Real.log_pos hp1))

/-- ★★★ A FREQUÊNCIA DO PRIMO: em `s = 2πik/log p`, `p^{−s} = 1`, e o fator de `p` explode ali —
    o primo entra como FREQUÊNCIA `2π/log p` (e `log p` é real, `o_log_do_primo_e_real`), não como
    polo em `s = p`. -/
theorem a_frequencia_do_primo {p : ℕ} (hp : 2 ≤ p) (k : ℤ) :
    (p : ℂ) ^ (-((2 * (Real.pi : ℂ) * (k : ℂ) / Complex.log ((p : ℕ) : ℂ)) * Complex.I)) = 1 := by
  have hne : ((p : ℕ) : ℂ) ≠ 0 := Nat.cast_ne_zero.mpr (show p ≠ 0 by omega)
  have hL : Complex.log ((p : ℕ) : ℂ) ≠ 0 := o_log_do_primo_nao_e_zero hp
  rw [Complex.cpow_def_of_ne_zero hne, Complex.exp_eq_one_iff]
  refine ⟨-k, ?_⟩
  have hcancel : Complex.log ((p : ℕ) : ℂ)
      * (2 * (Real.pi : ℂ) * (k : ℂ) / Complex.log ((p : ℕ) : ℂ))
      = 2 * (Real.pi : ℂ) * (k : ℂ) := by
    rw [mul_div_assoc']
    exact mul_div_cancel_left₀ _ hL
  calc Complex.log ((p : ℕ) : ℂ)
        * (-(2 * (Real.pi : ℂ) * (k : ℂ) / Complex.log ((p : ℕ) : ℂ) * Complex.I))
      = -(Complex.log ((p : ℕ) : ℂ)
          * (2 * (Real.pi : ℂ) * (k : ℂ) / Complex.log ((p : ℕ) : ℂ)) * Complex.I) := by ring
    _ = -(2 * (Real.pi : ℂ) * (k : ℂ) * Complex.I) := by rw [hcancel]
    _ = ((-k : ℤ) : ℂ) * (2 * (Real.pi : ℂ) * Complex.I) := by push_cast; ring

/-- ★★★ A SÉRIE DE BOST–CONNES: `Σ n^{−β}` converge ⇔ `β > 1`. É a função de partição do sistema de
    Bost–Connes [KNOWN], cuja transição de fase está em `β = 1`; o sistema não está formalizado
    aqui. -/
theorem a_transicao_de_bost_connes (β : ℝ) :
    Summable (fun k : ℕ => (((k : ℝ)) ^ β)⁻¹) ↔ 1 < β :=
  Real.summable_nat_rpow_inv

/-- ★★★★ O FATOR DE EULER DE UM PRIMO (leitura [ONTO]: o produto de Euler não é o espectro do
    modular; só fatores de um primo são tratados aqui, e nada os compara com `spec Δ`).
    (i) o módulo de `p^{−s}` não depende da parte imaginária;
    (ii) o fator de Euler do primo `p` não explode em nenhuma reta `Re s > 0`;
    (iii) em `s = 2πik/log p`, `p^{−s} = 1`: o fator explode nesses pontos da reta `Re s = 0`, e o
    primo entra como frequência `2π/log p`, não como polo em `s = p`. -/
theorem o_produto_de_euler_nao_e_o_espectro {p : ℕ} (hp : 2 ≤ p) :
    (∀ s : ℂ, ‖(p : ℂ) ^ (-s)‖ = (p : ℝ) ^ (-s.re)) ∧
    (∀ s : ℂ, 0 < s.re → 1 - (p : ℂ) ^ (-s) ≠ 0) ∧
    (∀ k : ℤ,
      (p : ℂ) ^ (-((2 * (Real.pi : ℂ) * (k : ℂ) / Complex.log ((p : ℕ) : ℂ)) * Complex.I)) = 1) ∧
    Complex.log ((p : ℕ) : ℂ) = ((Real.log (p : ℝ) : ℝ) : ℂ) :=
  ⟨fun s => o_modulo_nao_ve_a_frequencia hp s, fun _ hs => o_fator_nao_explode hp hs,
    fun k => a_frequencia_do_primo hp k, o_log_do_primo_e_real hp⟩

/-- ★★★★ OS PRIMOS SÃO AS FREQUÊNCIAS KMS (leitura [ONTO]; nenhum primo é ligado a um estado KMS
    no enunciado, que junta quatro fatos):
    (i) cada primo `p` dá a frequência `2πk/log p`, onde `p^{−s} = 1`;
    (ii) a série `Σ n^{−β}` converge ⇔ `β > 1` (a transição de Bost–Connes [KNOWN] está em `β = 1`);
    (iii) nos dois geradores do Nome a condição KMS só vale em `β = log 2`
    (`OTipoIIIDeCuntz.kms_so_em_log_dois`);
    (iv) a escada de razão `1/2` (lida como a do primo 2) é exatamente o espectro dos monômios do
    Nome. -/
theorem os_primos_sao_as_frequencias_kms :
    (∀ (p : ℕ), 2 ≤ p → ∀ k : ℤ,
      (p : ℂ) ^ (-((2 * (Real.pi : ℂ) * (k : ℂ) / Complex.log ((p : ℕ) : ℂ)) * Complex.I)) = 1) ∧
    (∀ β : ℝ, Summable (fun k : ℕ => (((k : ℝ)) ^ β)⁻¹) ↔ 1 < β) ∧
    (∀ (A : Type) [Ring A] [Algebra ℂ A] (F : TGLExt.OTipoIIIDeCuntz.FamiliaDeCuntz A)
        (ω : A →ₗ[ℂ] ℂ) (β : ℝ), ω 1 = 1 →
        (∀ b, ω (F.Sa b * ((Real.exp (-β) : ℂ) • F.S b)) = ω (F.S b * F.Sa b)) →
        β = Real.log 2) ∧
    escada (1 / 2) = Set.range (fun m : TGLExt.OTipoIIIDeCuntz.Mono =>
      ((1 : ℝ) / 2) ^ ((m.1.length : ℤ) - m.2.length)) := by
  refine ⟨fun p hp k => a_frequencia_do_primo hp k, a_transicao_de_bost_connes, ?_,
    a_escada_de_cuntz⟩
  intro A _ _ F ω β h1 hk
  exact (TGLExt.OTipoIIIDeCuntz.kms_so_em_log_dois F ω h1 β hk).2

/-! ## 6. A ressonância operacional: o deslocamento e a ordem -/

/-- O deslocamento na fita: `(S f)(m) = f(m+1)` (à esquerda, em `ℕ → ℂ`; não é cíclico). -/
def desloca (f : ℕ → ℂ) : ℕ → ℂ := fun m => f (m + 1)

/-- O caráter de frequência `z`: `χ_z(m) = zᵐ`. -/
def carater (z : ℂ) : ℕ → ℂ := fun m => z ^ m

/-- ★★ O CARÁTER É AUTOVETOR DO DESLOCAMENTO: uma aplicação dá a frequência. -/
theorem o_carater_e_autovetor (z : ℂ) : desloca (carater z) = z • carater z := by
  funext m
  simp only [desloca, carater, Pi.smul_apply, smul_eq_mul, pow_succ]
  ring

/-- ★★★ O LAÇO VOLTA SÓ EM `r` PASSOS: com `z = e^{2πi/r}`, `z^r = 1` e `z^k ≠ 1` para
    `0 < k < r`. A ordem `r` é dada na definição de `z`; nenhum custo é tipado aqui. -/
theorem o_laco_volta_so_em_r_passos {r : ℕ} (hr : 0 < r) :
    (Complex.exp (2 * Real.pi * Complex.I / r)) ^ r = 1 ∧
    ∀ k : ℕ, 0 < k → k < r → (Complex.exp (2 * Real.pi * Complex.I / r)) ^ k ≠ 1 := by
  have hrc : ((r : ℕ) : ℂ) ≠ 0 := Nat.cast_ne_zero.mpr (by omega)
  have hpi : (Real.pi : ℂ) ≠ 0 := Complex.ofReal_ne_zero.mpr Real.pi_ne_zero
  have h2pi : (2 : ℂ) * (Real.pi : ℂ) * Complex.I ≠ 0 :=
    mul_ne_zero (mul_ne_zero two_ne_zero hpi) Complex.I_ne_zero
  have hpot : ∀ k : ℕ, (Complex.exp (2 * Real.pi * Complex.I / r)) ^ k
      = Complex.exp (((k : ℂ) / (r : ℂ)) * (2 * (Real.pi : ℂ) * Complex.I)) := by
    intro k
    rw [← Complex.exp_nat_mul]
    congr 1
    ring
  constructor
  · rw [hpot r, Complex.exp_eq_one_iff]
    refine ⟨1, ?_⟩
    rw [div_self hrc]
    norm_num
  · intro k hk0 hkr hone
    rw [hpot k, Complex.exp_eq_one_iff] at hone
    obtain ⟨m, hm⟩ := hone
    have h1 : (k : ℂ) / (r : ℂ) = (m : ℂ) := mul_right_cancel₀ h2pi hm
    rw [div_eq_iff hrc] at h1
    have hkz : (k : ℤ) = m * (r : ℤ) := by exact_mod_cast h1
    have hdvd : ((r : ℤ)) ∣ (k : ℤ) := ⟨m, by rw [hkz]; ring⟩
    have hle : (r : ℤ) ≤ (k : ℤ) := Int.le_of_dvd (by exact_mod_cast hk0) hdvd
    omega

/-! ## 7. A síntese -/

/-- ★★★★ A FITA É A TRAVESSIA; A RESSONÂNCIA É O ESPECTRO.
    (i) numa linha espectral do modular a fita de `k` passos é `λᵏ·y`, e um passo já dá a linha:
    percorrer a fita e ler a linha dão o MESMO Nome, e a travessia não acrescenta nada;
    (ii) no peso `ρ = diag d` as linhas são `d i / d j`, e na linha `λ` o estado de Gibbs satisfaz
    `ω(y·x) = λ·ω(x·y)` — a condição KMS, a mesma do estado de Cuntz com `λ = 2^{−k}`;
    (iii) a fita lida em todo `t` dá a frequência, mas a fita AMOSTRADA não: `ω` e `ω + 2π/t₀`
    dão a mesma fita em todos os passos (parede da amostragem);
    (iv) a luz é o caso degenerado: escada `{λᵏ} = {1}` ⇔ `λ = 1`, e aí o modular é a identidade e
    a fita é constante — nada a percorrer, nada a sintonizar;
    (v) toda sintonização que deixa duas das `2^m` linhas sem olhar erra em uma delas (cota de
    consulta; leitura [ONTO]: a dureza migra e não some). -/
theorem a_fita_e_a_travessia_a_ressonancia_e_o_espectro :
    (∀ (n : Type) [Fintype n] [DecidableEq n] (ρ : Matrix n n ℂ) (lam : ℂ) (y : Matrix n n ℂ),
        Linha ρ lam y →
        (∀ k : ℕ, travessia ρ k y = lam ^ k • y) ∧
        (∀ mu : ℂ, travessia ρ 1 y = mu • y → mu = lam)) ∧
    (∀ (n : Type) [Fintype n] [DecidableEq n] (d : n → ℂ), (∀ i, d i ≠ 0) → ∀ i j : n,
        TGLExt.Delta (diagonal d) (single i j 1) = (d i / d j) • single i j 1) ∧
    (∀ (n : Type) [Fintype n] [DecidableEq n] (ρ : Matrix n n ℂ), ρ.PosDef →
        ∀ (lam : ℂ) (y : Matrix n n ℂ), TGLExt.Delta ρ y = lam • y → ∀ x : Matrix n n ℂ,
        TGLExt.gibbs ρ (y * x) = lam * TGLExt.gibbs ρ (x * y)) ∧
    (∀ w w' : ℝ, (∀ t : ℝ, fase w t = fase w' t) → w = w') ∧
    (∀ (t0 : ℝ), t0 ≠ 0 → ∀ w : ℝ, ∃ w' : ℝ, w' ≠ w ∧
        ∀ k : ℕ, fase w' (k * t0) = fase w (k * t0)) ∧
    (∀ lam : ℝ, escada lam = {1} ↔ lam = 1) ∧
    (∀ (c : ℂ), c ≠ 0 → ∀ (y : Matrix Bool Bool ℂ) (k : ℕ),
        travessia (c • (1 : Matrix Bool Bool ℂ)) k y = y) ∧
    (∀ (m : ℕ) (S : Finset (Fin m → Bool)), S.card + 2 ≤ 2 ^ m →
      ∀ g : ((Fin m → Bool) → Bool) → (Fin m → Bool),
        (∀ f f' : (Fin m → Bool) → Bool, (∀ x ∈ S, f x = f' x) → g f = g f') →
        ∃ i : Fin m → Bool, g (fun x => decide (x = i)) ≠ i) := by
  refine ⟨fun _ _ _ _ _ _ h => ⟨(o_mesmo_nome h).1, (o_mesmo_nome h).2.1⟩,
    fun _ _ _ _ hd i j => a_linha_do_peso hd i j,
    fun _ _ _ _ hρ _ _ h x => a_linha_e_a_condicao_kms hρ h x,
    fun _ _ h => a_fita_inteira_determina_a_linha h,
    fun _ ht w => a_fita_amostrada_nao_determina_a_linha ht w,
    fun _ => a_escada_cai_no_ponto,
    fun c hc y k => na_luz_a_fita_e_constante hc y k, ?_⟩
  intro m S hS g hdep
  exact (a_dureza_migra_para_a_sintonizacao m).2.2 S hS g hdep

end

end TGLExt.AFitaEARessonancia
