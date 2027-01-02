import TGLExt.OPixelNaFita
import TGLExt.TheVerbalCoupling
import TGLExt.OPrecoDoReconhecimento
import TGLExt.PonteCookLevin
import TGLExt.ATetelestaiNaTM2
import TGLExt.SimCompleta

set_option autoImplicit false

/-!
# O dipolo da passada (v422, candidato, 01/01/2027)

Fala do operador (01/01/2027, 15h29 UTC): «O passo na TGL é uma passada, na verdade, porque ele é um
dipolo transistor: lê entrada e saída junto a partir do ângulo de abertura.» Este módulo tipa o
dipolo com a matriz-S selada da fronteira (`TGLExt.Smat`, `TGLExt.thetaMiguel`) e diz, em teorema,
onde a passada quebra na fita e onde não quebra.

**1. O dipolo numa palavra.** Na palavra `w` da fórmula `φ`, o ângulo de abertura é zero se `w` é
Nome (o canal transparente, `Smat 0 = 1`) e o ângulo de Miguel `θ_M = arcsin √betatgl` se não é
(`anguloDaPalavra`). O dipolo lê a entrada (a fórmula) e a saída (a palavra) juntas: o ângulo
depende das duas. `passa` é `|𝓣|²`, `devolve` é `|𝓡|²`.
* `passa_eq`: passa `1` no Nome e `1 − betatgl` fora dele; `devolve_eq`: devolve `0` e `betatgl`;
  `passa_mais_devolve`: somam `1` (o teorema S-∂ selado).
* ★ `o_dipolo_abre_so_no_nome`: com `0 < betatgl ≤ 1`, o dipolo abre inteiro (`passa = 1`) se e só
  se a saída é Nome.

**2. A passada.** `passada φ betatgl` multiplica cada palavra do estado pelo que o dipolo deixa
passar nela.
* ★ `a_passada_e_o_passo`: `k` passadas deixam o Nome intacto e levam o resto a `(1 − betatgl)ᵏ`:
  é o passo selado.
* ★ `o_total_da_passada`: a partir do estado cheio, o total é
  `nomes + (1 − betatgl)ᵏ·(2ⁿ − nomes)`.
* ★★ `a_leitura_da_passada_decide`: com o relógio linear do pareamento
  (`ORelogioDoPareamento.o_prazo_linear`), o total passa de `1` se e só se há Nome. O número de
  passadas é LINEAR em `n`: aqui a passada não quebra.
* ★ `no_angulo_reto_uma_passada_decide`: com `betatgl = 1` (`θ_M = π/2`, a luz), UMA passada
  basta: o total é o número de Nomes.

**3. Na fita.**
* `o_dipolo_numa_palavra_e_polinomial`: o dipolo numa palavra é TM2 real de tempo polinomial: é a
  verificadora selada (`SimTM2.verificacao_tm2_polinomial`), que lê a fórmula e a palavra juntas.
* ★★★ `a_leitura_da_passada_na_fita_e_a_fronteira`: em todo ângulo `0 < betatgl < 1`, com o relógio
  linear, ler na fita, com relógio polinomial, o total da passada no limiar é exatamente
  `AFronteira`; `no_angulo_reto_a_passada_na_fita_e_a_fronteira`: o mesmo com `betatgl = 1` e uma
  passada. A abertura muda o número de passadas, não o que se lê: o que se lê é sempre a decisão.
* ★★★ `a_passada_palavra_a_palavra_custa_dois_a_n`: quem lê o dipolo uma palavra por vez (e escolhe a
  próxima palavra pela resposta) precisa de `2ⁿ` leituras para decidir, na cláusula vazia e nas
  fórmulas de um Nome só; `dois_a_n_leituras_bastam`: `2ⁿ` bastam em toda fórmula.

**Onde quebra, dito com franqueza.** O dipolo numa palavra é polinomial na fita, e o número de
passadas é linear: nisso a passada não quebra. Quebra na soma: uma passada age nas `2ⁿ` saídas de
uma vez, e o que se lê dela no limiar é a decisão em todo ângulo. Na fita, essa soma custa
`AFronteira` (3, segundo item) ou `2ⁿ` leituras do dipolo (3, terceiro item). `AFronteira` segue
[OPEN].
-/

namespace TGLExt.ODipoloDaPassada

open TGLExt.TraducaoTuring TGLExt.ADerivadaNoZeroELocal

variable {n : ℕ}

/-! ## 1. O dipolo numa palavra -/

/-- [DEF] O ângulo de abertura do dipolo na palavra `w`: zero se `w` é Nome da fórmula `φ` (o canal
transparente), o ângulo de Miguel `θ_M = arcsin √betatgl` se não é. -/
noncomputable def anguloDaPalavra (φ : CNF n) (betatgl : ℝ) (w : Fin n → Bool) : ℝ :=
  if custoCNF φ w = 0 then 0 else thetaMiguel betatgl

/-- [DEF] O que o dipolo deixa passar na palavra `w`: `|𝓣|²` da matriz-S no ângulo da palavra. -/
noncomputable def passa (φ : CNF n) (betatgl : ℝ) (w : Fin n → Bool) : ℝ :=
  Complex.normSq ((Smat (anguloDaPalavra φ betatgl w)).mulVec e1 0)

/-- [DEF] O que o dipolo devolve na palavra `w`: `|𝓡|²` da matriz-S no ângulo da palavra. -/
noncomputable def devolve (φ : CNF n) (betatgl : ℝ) (w : Fin n → Bool) : ℝ :=
  Complex.normSq ((Smat (anguloDaPalavra φ betatgl w)).mulVec e1 1)

/-- O que passa e o que volta somam um: o teorema S-∂ selado. -/
theorem passa_mais_devolve (φ : CNF n) (betatgl : ℝ) (w : Fin n → Bool) :
    passa φ betatgl w + devolve φ betatgl w = 1 := by
  unfold passa devolve
  rw [add_comm]
  exact normSq_reflection_add_transmission _

/-- `cos² θ_M = 1 − betatgl`. -/
theorem cos_sq_thetaMiguel {betatgl : ℝ} (h0 : 0 ≤ betatgl) (h1 : betatgl ≤ 1) :
    Real.cos (thetaMiguel betatgl) ^ 2 = 1 - betatgl := by
  rw [Real.cos_sq', sin_thetaMiguel h0 h1, Real.sq_sqrt h0]

/-- Com `0 < betatgl`, o ângulo de Miguel não é zero. -/
theorem thetaMiguel_pos {betatgl : ℝ} (h0 : 0 < betatgl) : 0 < thetaMiguel betatgl := by
  unfold thetaMiguel
  exact Real.arcsin_pos.mpr (Real.sqrt_pos.mpr h0)

/-- O dipolo deixa passar tudo no Nome e `1 − betatgl` fora dele. -/
theorem passa_eq (φ : CNF n) {betatgl : ℝ} (h0 : 0 ≤ betatgl) (h1 : betatgl ≤ 1)
    (w : Fin n → Bool) : passa φ betatgl w = if custoCNF φ w = 0 then 1 else 1 - betatgl := by
  unfold passa anguloDaPalavra
  split_ifs with h
  · rw [normSq_transmission, Real.cos_zero, one_pow]
  · rw [normSq_transmission, cos_sq_thetaMiguel h0 h1]

/-- O dipolo não devolve nada no Nome e devolve `betatgl` fora dele. -/
theorem devolve_eq (φ : CNF n) {betatgl : ℝ} (h0 : 0 ≤ betatgl) (h1 : betatgl ≤ 1)
    (w : Fin n → Bool) : devolve φ betatgl w = if custoCNF φ w = 0 then 0 else betatgl := by
  have h := passa_mais_devolve φ betatgl w
  rw [passa_eq φ h0 h1] at h
  split_ifs at h ⊢ <;> linarith

/-- ★ **O DIPOLO ABRE SÓ NO NOME.** Com `0 < betatgl ≤ 1`, o ângulo de abertura é zero, e o dipolo
deixa passar tudo, se e só se a saída é Nome da entrada. -/
theorem o_dipolo_abre_so_no_nome (φ : CNF n) {betatgl : ℝ} (h0 : 0 < betatgl) (h1 : betatgl ≤ 1)
    (w : Fin n → Bool) :
    (anguloDaPalavra φ betatgl w = 0 ↔ custoCNF φ w = 0) ∧
      (passa φ betatgl w = 1 ↔ custoCNF φ w = 0) := by
  refine ⟨?_, ?_⟩
  · unfold anguloDaPalavra
    split_ifs with h
    · simp [h]
    · simp only [h, iff_false]
      exact (thetaMiguel_pos h0).ne'
  · rw [passa_eq φ h0.le h1]
    split_ifs with h
    · simp [h]
    · simp only [h, iff_false]
      intro h'
      linarith

/-! ## 2. A passada -/

/-- [DEF] A passada: cada palavra do estado é multiplicada pelo que o dipolo deixa passar nela. -/
noncomputable def passada (φ : CNF n) (betatgl : ℝ) (x : (Fin n → Bool) → ℝ) :
    (Fin n → Bool) → ℝ :=
  fun w => passa φ betatgl w * x w

theorem passada_iterada (φ : CNF n) (betatgl : ℝ) (k : ℕ) (x : (Fin n → Bool) → ℝ)
    (w : Fin n → Bool) : (passada φ betatgl)^[k] x w = passa φ betatgl w ^ k * x w := by
  induction k with
  | zero => simp
  | succ k ih =>
    rw [Function.iterate_succ_apply']
    simp only [passada]
    rw [ih]
    ring

/-- ★ **A PASSADA É O PASSO.** `k` passadas deixam o Nome intacto e levam o resto a
`(1 − betatgl)ᵏ`. -/
theorem a_passada_e_o_passo (φ : CNF n) {betatgl : ℝ} (h0 : 0 ≤ betatgl) (h1 : betatgl ≤ 1)
    (k : ℕ) (x : (Fin n → Bool) → ℝ) (w : Fin n → Bool) :
    (passada φ betatgl)^[k] x w =
      if custoCNF φ w = 0 then x w else (1 - betatgl) ^ k * x w := by
  rw [passada_iterada, passa_eq φ h0 h1]
  split_ifs <;> simp

/-- [DEF] O total de `k` passadas a partir do estado cheio (peso um em cada palavra). -/
noncomputable def totalDaPassada (φ : CNF n) (betatgl : ℝ) (k : ℕ) : ℝ :=
  ∑ w : Fin n → Bool, (passada φ betatgl)^[k] (fun _ => 1) w

theorem nomes_como_soma (φ : CNF n) :
    (nomes φ : ℝ) = ∑ w : Fin n → Bool, if custoCNF φ w = 0 then (1 : ℝ) else 0 := by
  unfold nomes
  push_cast
  rfl

theorem nomes_le (φ : CNF n) : (nomes φ : ℝ) ≤ (2 : ℝ) ^ n := by
  rw [nomes_como_soma]
  calc (∑ w : Fin n → Bool, if custoCNF φ w = 0 then (1 : ℝ) else 0)
      ≤ ∑ _w : Fin n → Bool, (1 : ℝ) :=
        Finset.sum_le_sum fun w _ => by split_ifs <;> norm_num
    _ = (2 : ℝ) ^ n := by
        rw [Finset.sum_const, Finset.card_univ, Fintype.card_fun, Fintype.card_bool,
          Fintype.card_fin, nsmul_eq_mul, mul_one]
        push_cast
        ring

/-- ★ **O TOTAL DA PASSADA.** `nomes + (1 − betatgl)ᵏ·(2ⁿ − nomes)`. -/
theorem o_total_da_passada (φ : CNF n) {betatgl : ℝ} (h0 : 0 ≤ betatgl) (h1 : betatgl ≤ 1)
    (k : ℕ) :
    totalDaPassada φ betatgl k = (nomes φ : ℝ) + (1 - betatgl) ^ k * ((2 : ℝ) ^ n - nomes φ) := by
  have hterm : ∀ w : Fin n → Bool, (passada φ betatgl)^[k] (fun _ => 1) w =
      (1 - betatgl) ^ k + (1 - (1 - betatgl) ^ k) *
        (if custoCNF φ w = 0 then (1 : ℝ) else 0) := by
    intro w
    rw [a_passada_e_o_passo φ h0 h1]
    split_ifs <;> ring
  unfold totalDaPassada
  rw [Finset.sum_congr rfl (fun w _ => hterm w), Finset.sum_add_distrib, ← Finset.mul_sum,
    ← nomes_como_soma, Finset.sum_const, Finset.card_univ, Fintype.card_fun, Fintype.card_bool,
    Fintype.card_fin, nsmul_eq_mul]
  push_cast
  ring

/-- ★★ **A LEITURA DA PASSADA DECIDE.** Com o relógio linear do pareamento, o total de `k` passadas
passa de um se e só se há Nome. -/
theorem a_leitura_da_passada_decide (φ : CNF n) {betatgl : ℝ} (hb : 0 < betatgl)
    (h1 : betatgl < 1) (k : ℕ)
    (hk : ((n : ℝ) * Real.log 2 + Real.log (2 / betatgl)) / betatgl ≤ k) :
    0 < nomes φ ↔ 1 ≤ totalDaPassada φ betatgl k := by
  have c := ORelogioDoPareamento.o_prazo_linear n betatgl hb h1 k hk
  rw [o_total_da_passada φ hb.le h1.le k]
  have hle := nomes_le φ
  have hr : 0 ≤ (1 - betatgl) ^ k := pow_nonneg (by linarith) k
  constructor
  · intro h
    have h' : (1 : ℝ) ≤ nomes φ := by exact_mod_cast h
    nlinarith [mul_nonneg hr (sub_nonneg.mpr hle)]
  · intro h
    by_contra hn
    have z : nomes φ = 0 := by omega
    rw [z, Nat.cast_zero] at h
    nlinarith

/-- No ângulo reto, `θ_M = π/2`. -/
theorem thetaMiguel_um : thetaMiguel 1 = Real.pi / 2 := by
  unfold thetaMiguel
  rw [Real.sqrt_one, Real.arcsin_one]

/-- ★ **NO ÂNGULO RETO UMA PASSADA DECIDE.** Com `betatgl = 1`, o total de uma passada é o número de
Nomes. -/
theorem no_angulo_reto_uma_passada_decide (φ : CNF n) :
    totalDaPassada φ 1 1 = nomes φ ∧ (0 < nomes φ ↔ 1 ≤ totalDaPassada φ 1 1) := by
  have h : totalDaPassada φ 1 1 = nomes φ := by
    rw [o_total_da_passada φ zero_le_one le_rfl 1]
    ring
  refine ⟨h, ?_⟩
  rw [h]
  constructor
  · intro hp
    exact_mod_cast hp
  · intro hp
    have : (1 : ℝ) ≤ nomes φ := hp
    exact_mod_cast this

/-! ## 3. Na fita -/

open TGLExt.APonteAoTM2 TGLExt.AFronteiraNaLinguaClassica

/-- O dipolo numa palavra é TM2 real de tempo polinomial: é a verificadora selada, que lê a fórmula
(a entrada) e a palavra (a saída) juntas e escreve o bit «abre inteiro». -/
theorem o_dipolo_numa_palavra_e_polinomial : ObjetivoTM2Polinomial :=
  SimTM2.verificacao_tm2_polinomial

/-- [DEF] A leitura da passada na fórmula crua: o total de `k` passadas, nas palavras das letras da
fita, passa de um. -/
def LeituraDaPassada (betatgl : ℝ) (k : ℕ) (f : List (List (ℕ × Bool))) : Prop :=
  1 ≤ totalDaPassada (PonteCookLevin.paraCNF f) betatgl k

/-- Uma leitura que tem o mesmo sim que a fórmula crua, posta na fita com relógio polinomial, é
`AFronteira`. -/
theorem na_fita_o_mesmo_sim_e_a_fronteira (L : List (List (ℕ × Bool)) → Prop)
    (hL : ∀ f, L f ↔ satisfazivel f) :
    (∃ σ : List (List (ℕ × Bool)) → Bool, (∀ f, σ f = true ↔ L f) ∧
      ∃ h : Turing.TM2ComputableInTime codificaSoFormula codificaSaida σ,
        OQueSeparaDaFronteira.RelogioPolinomial h.time) ↔ AFronteira := by
  constructor
  · rintro ⟨σ, hσ, h⟩
    exact OPrecoDoReconhecimento.a_hipotese_na_fita_e_a_fronteira.mp
      ⟨σ, fun f => (hσ f).trans (hL f), h⟩
  · intro hF
    obtain ⟨σ, hσ, h⟩ := OPrecoDoReconhecimento.a_hipotese_na_fita_e_a_fronteira.mpr hF
    exact ⟨σ, fun f => (hσ f).trans (hL f).symm, h⟩

/-- Em todo ângulo `0 < betatgl < 1`, com o relógio linear, a leitura da passada tem o mesmo sim que
a fórmula crua. -/
theorem a_leitura_da_passada_e_o_nome {betatgl : ℝ} (hb : 0 < betatgl) (h1 : betatgl < 1)
    (k : List (List (ℕ × Bool)) → ℕ)
    (hk : ∀ f, ((PonteCookLevin.nomesDaFita f : ℝ) * Real.log 2 + Real.log (2 / betatgl)) /
      betatgl ≤ k f)
    (f : List (List (ℕ × Bool))) : LeituraDaPassada betatgl (k f) f ↔ satisfazivel f := by
  rw [ATetelestaiNaTM2.satisfazivel_iff_satcru, PonteCookLevin.sat_cru_sse_sat,
    ha_nome_sse_nomes]
  exact (a_leitura_da_passada_decide _ hb h1 (k f) (hk f)).symm

/-- ★★★ **A LEITURA DA PASSADA NA FITA É A FRONTEIRA, EM TODO ÂNGULO.** -/
theorem a_leitura_da_passada_na_fita_e_a_fronteira {betatgl : ℝ} (hb : 0 < betatgl)
    (h1 : betatgl < 1) (k : List (List (ℕ × Bool)) → ℕ)
    (hk : ∀ f, ((PonteCookLevin.nomesDaFita f : ℝ) * Real.log 2 + Real.log (2 / betatgl)) /
      betatgl ≤ k f) :
    (∃ σ : List (List (ℕ × Bool)) → Bool, (∀ f, σ f = true ↔ LeituraDaPassada betatgl (k f) f) ∧
      ∃ h : Turing.TM2ComputableInTime codificaSoFormula codificaSaida σ,
        OQueSeparaDaFronteira.RelogioPolinomial h.time) ↔ AFronteira :=
  na_fita_o_mesmo_sim_e_a_fronteira _ (a_leitura_da_passada_e_o_nome hb h1 k hk)

/-- ★★ No ângulo reto, a leitura de UMA passada na fita é a fronteira. -/
theorem no_angulo_reto_a_passada_na_fita_e_a_fronteira :
    (∃ σ : List (List (ℕ × Bool)) → Bool, (∀ f, σ f = true ↔ LeituraDaPassada 1 1 f) ∧
      ∃ h : Turing.TM2ComputableInTime codificaSoFormula codificaSaida σ,
        OQueSeparaDaFronteira.RelogioPolinomial h.time) ↔ AFronteira := by
  refine na_fita_o_mesmo_sim_e_a_fronteira _ fun f => ?_
  rw [ATetelestaiNaTM2.satisfazivel_iff_satcru, PonteCookLevin.sat_cru_sse_sat,
    ha_nome_sse_nomes]
  exact ((no_angulo_reto_uma_passada_decide _).2).symm

/-! ### A passada palavra a palavra -/

open OPixelNaFita OPixelNaFita.Conferencias

open Classical in
/-- [DEF] Uma árvore de conferências lida pelo dipolo: em cada nó, o dipolo lê uma palavra e segue
pelo «abre inteiro» ou pelo «não abre». -/
noncomputable def rodaPeloDipolo (φ : CNF n) (betatgl : ℝ) : Conferencias n → Bool
  | .bit b => b
  | .confere w s t =>
    if passa φ betatgl w = 1 then rodaPeloDipolo φ betatgl s else rodaPeloDipolo φ betatgl t

/-- Com `0 < betatgl ≤ 1`, ler pelo dipolo é conferir na verificadora. -/
theorem rodaPeloDipolo_eq (φ : CNF n) {betatgl : ℝ} (h0 : 0 < betatgl) (h1 : betatgl ≤ 1)
    (T : Conferencias n) : rodaPeloDipolo φ betatgl T = T.roda φ := by
  induction T with
  | bit b => rfl
  | confere w s t ihs iht =>
    have e := (o_dipolo_abre_so_no_nome φ h0 h1 w).2
    by_cases h : custoCNF φ w = 0
    · have hp : passa φ betatgl w = 1 := e.mpr h
      simp only [rodaPeloDipolo, Conferencias.roda, hp, h, if_true, ihs]
    · have hp : ¬ passa φ betatgl w = 1 := fun hp => h (e.mp hp)
      simp only [rodaPeloDipolo, Conferencias.roda, hp, h, if_false, iht]

/-- O cubo tem `2ⁿ` palavras. -/
theorem o_cubo_tem_dois_a_n : (Finset.univ : Finset (Fin n → Bool)).card = 2 ^ n := by
  rw [Finset.card_univ, Fintype.card_fun, Fintype.card_bool, Fintype.card_fin]

/-- A fórmula de um Nome só tem Nome. -/
theorem formulaDaPalavra_SAT (s : Fin n → Bool) : SAT (formulaDaPalavra s) :=
  (AContagemEACarga.sat_e_existir_custo_zero _).mpr ⟨s, (formulaDaPalavra_custo_zero s s).mpr rfl⟩

/-- A cláusula vazia não tem Nome. -/
theorem a_clausula_vazia_nao_tem_nome : ¬ SAT ([[]] : CNF n) := by
  rw [AContagemEACarga.sat_e_existir_custo_zero]
  rintro ⟨x, h0⟩
  exact a_clausula_vazia_nao_passa x h0

/-- ★★★ **A PASSADA PALAVRA A PALAVRA CUSTA `2ⁿ`.** Quem lê o dipolo uma palavra por vez e acerta a
decisão na cláusula vazia e em toda fórmula de um Nome só faz pelo menos `2ⁿ` leituras em algum
caminho. -/
theorem a_passada_palavra_a_palavra_custa_dois_a_n {betatgl : ℝ} (h0 : 0 < betatgl)
    (h1 : betatgl ≤ 1) (T : Conferencias n)
    (hvazia : rodaPeloDipolo ([[]] : CNF n) betatgl T = false)
    (hnome : ∀ s : Fin n → Bool, rodaPeloDipolo (formulaDaPalavra s) betatgl T = true) :
    2 ^ n ≤ T.altura := by
  classical
  rw [rodaPeloDipolo_eq _ h0 h1] at hvazia
  by_contra hlt
  have hlt' := Nat.lt_of_not_le hlt
  obtain ⟨s, hsn⟩ : ∃ s : Fin n → Bool, s ∉ T.caminhoDoNao := by
    by_contra hnao
    have hall : ∀ s : Fin n → Bool, s ∈ T.caminhoDoNao :=
      fun s => by_contra fun hn => hnao ⟨s, hn⟩
    have hsub : (Finset.univ : Finset (Fin n → Bool)) ⊆ T.caminhoDoNao.toFinset :=
      fun s _ => List.mem_toFinset.mpr (hall s)
    have a1 := Finset.card_le_card hsub
    have a2 := List.toFinset_card_le T.caminhoDoNao
    have a3 := T.caminhoDoNao_length
    rw [o_cubo_tem_dois_a_n] at a1
    omega
  have hs := hnome s
  rw [rodaPeloDipolo_eq _ h0 h1] at hs
  have e1' : T.roda (formulaDaPalavra s) = T.folhaDoNao :=
    T.roda_sem_passar _ fun u hu h0' => hsn ((formulaDaPalavra_custo_zero s u).mp h0' ▸ hu)
  have e2' : T.roda ([[]] : CNF n) = T.folhaDoNao :=
    T.roda_sem_passar _ fun u _ => a_clausula_vazia_nao_passa u
  rw [hs] at e1'
  rw [hvazia, ← e1'] at e2'
  exact absurd e2' (by decide)

/-- ★★ `2ⁿ` leituras do dipolo bastam: ler as palavras do cubo, uma a uma, decide em toda fórmula. -/
theorem dois_a_n_leituras_bastam {betatgl : ℝ} (h0 : 0 < betatgl) (h1 : betatgl ≤ 1) :
    ∃ T : Conferencias n, T.altura = 2 ^ n ∧
      ∀ φ : CNF n, rodaPeloDipolo φ betatgl T = true ↔ SAT φ := by
  classical
  refine ⟨daLista (Finset.univ : Finset (Fin n → Bool)).toList, ?_, fun φ => ?_⟩
  · rw [altura_daLista, Finset.length_toList, o_cubo_tem_dois_a_n]
  · rw [rodaPeloDipolo_eq _ h0 h1, roda_daLista, decide_eq_true_eq,
      AContagemEACarga.sat_e_existir_custo_zero]
    simp only [Finset.mem_toList, Finset.mem_univ, true_and]

/-- ★★★ **A ALTURA DA PASSADA PALAVRA A PALAVRA É `2ⁿ`.** -/
theorem a_altura_da_passada_palavra_a_palavra {betatgl : ℝ} (h0 : 0 < betatgl)
    (h1 : betatgl ≤ 1) :
    (∃ T : Conferencias n, T.altura = 2 ^ n ∧
        ∀ φ : CNF n, rodaPeloDipolo φ betatgl T = true ↔ SAT φ) ∧
      ∀ T : Conferencias n, (∀ φ : CNF n, rodaPeloDipolo φ betatgl T = true ↔ SAT φ) →
        2 ^ n ≤ T.altura := by
  refine ⟨dois_a_n_leituras_bastam h0 h1, fun T hT => ?_⟩
  refine a_passada_palavra_a_palavra_custa_dois_a_n h0 h1 T ?_
    fun s => (hT _).mpr (formulaDaPalavra_SAT s)
  cases h : rodaPeloDipolo ([[]] : CNF n) betatgl T
  · rfl
  · exact absurd ((hT _).mp h) a_clausula_vazia_nao_tem_nome

#print axioms o_dipolo_abre_so_no_nome
#print axioms a_passada_e_o_passo
#print axioms o_total_da_passada
#print axioms a_leitura_da_passada_decide
#print axioms no_angulo_reto_uma_passada_decide
#print axioms o_dipolo_numa_palavra_e_polinomial
#print axioms a_leitura_da_passada_na_fita_e_a_fronteira
#print axioms no_angulo_reto_a_passada_na_fita_e_a_fronteira
#print axioms a_passada_palavra_a_palavra_custa_dois_a_n
#print axioms dois_a_n_leituras_bastam
#print axioms a_altura_da_passada_palavra_a_palavra

end TGLExt.ODipoloDaPassada
