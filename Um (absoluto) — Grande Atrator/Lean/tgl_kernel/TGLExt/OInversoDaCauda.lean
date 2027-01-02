import TGLExt.AMediaDosNomes
import TGLExt.AJanelaDaCoordenada

set_option autoImplicit false

/-!
# O produtor como inverso da cauda (v422, candidato, 31/12/2026)

Fala do operador (31/12): «O que produz a ordem é o transporte, o inverso da cauda». A cauda é o que
o passo de betatgl deixa fora do fim: peso `1 − β` no estado e `β` no fim. O seu inverso tira o fim
e divide por `1 − β`. Este módulo diz o que esse inverso é e o que ele lê, no nível `CNF n`
(`TGLExt.TraducaoTuring`), sobre a média dos Nomes (`TGLExt.AMediaDosNomes`, PR 47).

**Teoremas.**

1. ★★★ `o_inverso_desfaz_a_cauda`, `a_cauda_desfaz_o_inverso`: o inverso da cauda existe como mapa
   (`β ≠ 1`) e guarda a massa. `a_cauda_e_canal`: a cauda leva pesos em pesos.
   ★★★★ `o_inverso_da_cauda_nao_e_canal`: com `0 < β < 1`, o inverso leva o estado concentrado num
   ponto a peso NEGATIVO em outro ponto onde o fim pesa. O transporte para trás não é canal.
2. ★★★ `o_inverso_da_cauda_na_onda`: na onda das palavras, o inverso é o passo de betatgl com
   `(1 − β)⁻¹` fora dos Nomes: `k` passos dão a altura `(1 − β)⁻ᵏ` fora dos Nomes.
   `o_inverso_desfaz_o_passo_na_onda`.
3. ★★★★ `a_leitura_e_a_media_com_sinal`: a leitura da onda de altura `a` (a fração do peso nas
   palavras que discordam de `w` em cada letra) é `c·média dos Nomes + d`, com `c > 0 ⇔ a² < 1`
   (para frente: os passos de betatgl) e `c < 0 ⇔ a² > 1` (para trás: o inverso da cauda).
   Para frente ela tem a ordem da média; para trás, a ordem invertida.
4. ★★★★ `o_inverso_da_cauda_e_cego_no_par`: no par complementar (`formulaDoPar`, Nomes = as duas
   palavras constantes) a leitura é `1/2` em toda letra, para toda altura `a`.
   `no_par_a_ordem_existe_e_a_onda_nao_a_le`: lá a ordem fiel existe (coordenada interior) e
   nenhuma leitura da onda é fiel.
5. ★★★★ `nem_para_frente_nem_para_tras`: na fórmula da média (cinco letras, oito Nomes) nenhuma
   leitura da onda é fiel, para frente, parada (`a² = 1`) ou para trás.
6. ★★★ `com_um_nome_minimo_a_onda_para_frente_e_fiel`: global, com um Nome que todos os outros
   contêm, a onda para frente é fiel. Local: nenhuma regra de janela fixa é
   (`TGLExt.AJanelaDaCoordenada.nenhuma_regra_de_janela_e_fiel`).
7. ★★★★★ `o_produtor_como_inverso_da_cauda`: o fecho.

**A parede.** O inverso da cauda é o mesmo transporte com o sinal trocado: ele lê a média dos Nomes
de trás para frente e não escolhe UM Nome. Onde os Nomes se espelham (o par) ele é cego; onde a
média não é a ordem, ele também não é. Global com Nome mínimo ele lê a ordem; local, nunca.
`AFronteira` segue [OPEN].
-/


namespace TGLExt.OInversoDaCauda

open TGLExt.TraducaoTuring TGLExt.AOrdemFielEOsCortes TGLExt.OComprimentoDaSelecaoDaTangente
open TGLExt.AMediaDosNomes TGLExt.AJanelaDaCoordenada

/-! ## 1. A cauda e o seu inverso: o inverso é mapa, não é canal -/

section Canal

variable {ι : Type*} [Fintype ι]

/-- [DEF] A cauda clássica: peso `1 − β` no estado `p` e peso `β` no fim `q`, com a massa de `p`. -/
def cauda (β : ℝ) (q p : ι → ℝ) : ι → ℝ := fun y => (1 - β) * p y + β * (∑ x, p x) * q y

/-- [DEF] O inverso da cauda: tira do estado o peso `β` do fim e divide por `1 − β`. -/
noncomputable def inversoDaCauda (β : ℝ) (q p : ι → ℝ) : ι → ℝ :=
  fun y => (p y - β * (∑ x, p x) * q y) / (1 - β)

variable {β : ℝ} {q : ι → ℝ}

/-- A cauda guarda a massa. -/
theorem a_cauda_guarda_a_massa (hq : ∑ x, q x = 1) (p : ι → ℝ) :
    ∑ y, cauda β q p y = ∑ y, p y := by
  unfold cauda
  rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum, hq]
  ring

/-- O inverso da cauda também guarda a massa. -/
theorem o_inverso_guarda_a_massa (hq : ∑ x, q x = 1) (hβ : β ≠ 1) (p : ι → ℝ) :
    ∑ y, inversoDaCauda β q p y = ∑ y, p y := by
  have h1 : (1 - β) ≠ 0 := sub_ne_zero.mpr (Ne.symm hβ)
  unfold inversoDaCauda
  rw [← Finset.sum_div, Finset.sum_sub_distrib, ← Finset.mul_sum, hq]
  field_simp

/-- O inverso desfaz a cauda. -/
theorem o_inverso_desfaz_a_cauda (hq : ∑ x, q x = 1) (hβ : β ≠ 1) (p : ι → ℝ) :
    inversoDaCauda β q (cauda β q p) = p := by
  have h1 : (1 - β) ≠ 0 := sub_ne_zero.mpr (Ne.symm hβ)
  funext y
  unfold inversoDaCauda
  rw [a_cauda_guarda_a_massa hq]
  unfold cauda
  field_simp
  ring

/-- A cauda desfaz o inverso: o inverso da cauda existe como mapa. -/
theorem a_cauda_desfaz_o_inverso (hq : ∑ x, q x = 1) (hβ : β ≠ 1) (p : ι → ℝ) :
    cauda β q (inversoDaCauda β q p) = p := by
  have h1 : (1 - β) ≠ 0 := sub_ne_zero.mpr (Ne.symm hβ)
  funext y
  unfold cauda
  rw [o_inverso_guarda_a_massa hq hβ]
  unfold inversoDaCauda
  field_simp
  ring

/-- A cauda é canal: leva pesos não negativos em pesos não negativos. -/
theorem a_cauda_e_canal (h0 : 0 ≤ β) (h1 : β ≤ 1) (hq0 : ∀ y, 0 ≤ q y) (p : ι → ℝ)
    (hp : ∀ y, 0 ≤ p y) (y : ι) : 0 ≤ cauda β q p y := by
  unfold cauda
  have hs : 0 ≤ ∑ x, p x := Finset.sum_nonneg (fun x _ => hp x)
  have := hq0 y
  have := hp y
  have : 0 ≤ 1 - β := by linarith
  positivity

/-- ★★★★ O INVERSO DA CAUDA NÃO É CANAL: com `0 < β < 1` e um ponto `y` onde o fim pesa, o
inverso da cauda leva o estado concentrado em outro ponto `x` a um peso negativo em `y`. -/
theorem o_inverso_da_cauda_nao_e_canal [DecidableEq ι] (h0 : 0 < β) (h1 : β < 1) (x y : ι)
    (hxy : x ≠ y) (hqy : 0 < q y) :
    (∀ z, 0 ≤ (fun z => if z = x then (1 : ℝ) else 0) z) ∧
      inversoDaCauda β q (fun z => if z = x then (1 : ℝ) else 0) y < 0 := by
  refine ⟨fun z => by dsimp only; split_ifs <;> norm_num, ?_⟩
  have hsum : ∑ z, (fun z => if z = x then (1 : ℝ) else 0) z = 1 := by simp
  have hy : (fun z => if z = x then (1 : ℝ) else 0) y = 0 := if_neg (Ne.symm hxy)
  unfold inversoDaCauda
  rw [hsum, hy]
  have hd : 0 < 1 - β := by linarith
  have hn : 0 < β * 1 * q y := by positivity
  rw [div_neg_iff]
  right
  exact ⟨by linarith, hd⟩

end Canal

/-! ## 2. O passo nos Nomes, a onda, e o inverso da cauda na onda -/

variable {n : ℕ}

/-- [DEF] O passo de betatgl na onda das palavras: `(1 − β)·ψ + β·P ψ`, com `P` a projeção nos
Nomes. Os Nomes ficam; o resto encolhe por `1 − β`. -/
noncomputable def passoNaOnda (β : ℝ) (φ : CNF n) (ψ : (Fin n → Bool) → ℝ) :
    (Fin n → Bool) → ℝ :=
  fun x => (1 - β) * ψ x + β * (if custoCNF φ x = 0 then ψ x else 0)

/-- [DEF] O inverso da cauda na onda: os Nomes ficam; o resto cresce por `1/(1 − β)`. -/
noncomputable def inversoNaOnda (β : ℝ) (φ : CNF n) (ψ : (Fin n → Bool) → ℝ) :
    (Fin n → Bool) → ℝ :=
  fun x => if custoCNF φ x = 0 then ψ x else ψ x / (1 - β)

/-- [DEF] A onda de altura `a` fora dos Nomes (altura `1` nos Nomes). -/
def ondaDosNomes (φ : CNF n) (a : ℝ) : (Fin n → Bool) → ℝ :=
  fun x => if custoCNF φ x = 0 then 1 else a

theorem passoNaOnda_da_onda (β : ℝ) (φ : CNF n) (a : ℝ) :
    passoNaOnda β φ (ondaDosNomes φ a) = ondaDosNomes φ ((1 - β) * a) := by
  funext x
  unfold passoNaOnda ondaDosNomes
  split_ifs <;> ring

/-- `k` passos a partir da onda plana dão a onda de altura `(1 − β)ᵏ` fora dos Nomes. -/
theorem os_passos_na_onda (β : ℝ) (φ : CNF n) (k : ℕ) :
    (passoNaOnda β φ)^[k] (fun _ => 1) = ondaDosNomes φ ((1 - β) ^ k) := by
  induction k with
  | zero =>
    funext x
    simp [ondaDosNomes]
  | succ k ih =>
    rw [Function.iterate_succ_apply', ih, passoNaOnda_da_onda, pow_succ, mul_comm]

theorem inversoNaOnda_da_onda {β : ℝ} (φ : CNF n) (a : ℝ) :
    inversoNaOnda β φ (ondaDosNomes φ a) = ondaDosNomes φ ((1 - β)⁻¹ * a) := by
  funext x
  unfold inversoNaOnda ondaDosNomes
  split_ifs
  · rfl
  · rw [div_eq_inv_mul]

/-- ★★★ O INVERSO DA CAUDA NA ONDA: `k` passos do inverso a partir da onda plana dão a onda de
altura `(1 − β)⁻ᵏ` fora dos Nomes. -/
theorem o_inverso_da_cauda_na_onda (β : ℝ) (φ : CNF n) (k : ℕ) :
    (inversoNaOnda β φ)^[k] (fun _ => 1) = ondaDosNomes φ ((1 - β)⁻¹ ^ k) := by
  induction k with
  | zero =>
    funext x
    simp [ondaDosNomes]
  | succ k ih =>
    rw [Function.iterate_succ_apply', ih, inversoNaOnda_da_onda, pow_succ, mul_comm]

/-- O inverso desfaz o passo na onda. -/
theorem o_inverso_desfaz_o_passo_na_onda {β : ℝ} (hβ : β ≠ 1) (φ : CNF n)
    (ψ : (Fin n → Bool) → ℝ) : inversoNaOnda β φ (passoNaOnda β φ ψ) = ψ := by
  have h1 : (1 - β) ≠ 0 := sub_ne_zero.mpr (Ne.symm hβ)
  funext x
  unfold inversoNaOnda passoNaOnda
  split_ifs
  · ring
  · field_simp
    ring

/-! ## 3. A leitura da onda é a média dos Nomes com sinal -/

/-- [DEF] A leitura da onda: em cada letra, a fração do peso (o quadrado da amplitude) que está
nas palavras que discordam de `w` nessa letra. -/
noncomputable def leituraDaOnda (φ : CNF n) (a : ℝ) (w : Fin n → Bool) (i : Fin n) : ℝ :=
  (∑ x ∈ Finset.univ.filter (fun x : Fin n → Bool => x i ≠ w i), ondaDosNomes φ a x ^ 2) /
    ∑ x, ondaDosNomes φ a x ^ 2

/-- As palavras que discordam de `w` numa letra são a metade de todas. -/
theorem a_metade_das_palavras (i : Fin n) (w : Fin n → Bool) :
    2 * (Finset.univ.filter (fun x : Fin n → Bool => x i ≠ w i)).card = 2 ^ n := by
  classical
  set A := Finset.univ.filter (fun x : Fin n → Bool => x i ≠ w i)
  set B := Finset.univ.filter (fun x : Fin n → Bool => ¬ (x i ≠ w i))
  have hsum : A.card + B.card = 2 ^ n := by
    rw [Finset.card_filter_add_card_filter_not]
    simp
  have hAB : A.card = B.card := by
    apply Finset.card_nbij' (fun x => Function.update x i (!x i))
      (fun x => Function.update x i (!x i))
    · intro x hx
      simp only [A, B, Finset.coe_filter, Finset.mem_univ, true_and, Set.mem_setOf_eq] at hx ⊢
      rw [Function.update_self]
      cases hxi : x i <;> cases hwi : w i <;> simp_all
    · intro x hx
      simp only [A, B, Finset.coe_filter, Finset.mem_univ, true_and, Set.mem_setOf_eq] at hx ⊢
      rw [Function.update_self]
      cases hxi : x i <;> cases hwi : w i <;> simp_all
    · intro x _
      funext j
      by_cases hj : j = i
      · subst hj; simp
      · simp [Function.update_of_ne hj]
    · intro x _
      funext j
      by_cases hj : j = i
      · subst hj; simp
      · simp [Function.update_of_ne hj]
  omega

theorem quadrado_da_onda (φ : CNF n) (a : ℝ) (x : Fin n → Bool) :
    ondaDosNomes φ a x ^ 2 = if custoCNF φ x = 0 then 1 else a ^ 2 := by
  unfold ondaDosNomes
  split_ifs <;> simp

theorem soma_da_onda (φ : CNF n) (a : ℝ) (S : Finset (Fin n → Bool)) :
    ∑ x ∈ S, ondaDosNomes φ a x ^ 2 =
      ((S.filter fun x => custoCNF φ x = 0).card : ℝ) +
        a ^ 2 * ((S.card : ℝ) - (S.filter fun x => custoCNF φ x = 0).card) := by
  simp only [quadrado_da_onda]
  rw [Finset.sum_ite, Finset.sum_const, Finset.sum_const, nsmul_eq_mul, nsmul_eq_mul, mul_one]
  have h := Finset.card_filter_add_card_filter_not (s := S)
    (fun x => custoCNF φ x = 0)
  have h' : ((S.filter fun x => ¬ custoCNF φ x = 0).card : ℝ) =
      (S.card : ℝ) - (S.filter fun x => custoCNF φ x = 0).card := by
    rw [← h]; push_cast; ring
  rw [h']
  ring

/-- ★★★ A LEITURA DA ONDA EM FORMA FECHADA: com `N` Nomes, `Nᵢ` deles discordando de `w` na letra
`i`, e `K` palavras discordando de `w` na letra `i` (`2K = 2ⁿ`),
`leitura = (Nᵢ + a²(K − Nᵢ)) / (N + a²(2K − N))`. -/
theorem a_leitura_em_forma_fechada (φ : CNF n) (a : ℝ) (w : Fin n → Bool) (i : Fin n) :
    leituraDaOnda φ a w i =
      ((((nomesDe φ).filter fun s => s i ≠ w i).card : ℝ) +
          a ^ 2 * ((Finset.univ.filter (fun x : Fin n → Bool => x i ≠ w i)).card -
            (((nomesDe φ).filter fun s => s i ≠ w i).card : ℝ))) /
        (((nomesDe φ).card : ℝ) +
          a ^ 2 * (2 * ((Finset.univ.filter (fun x : Fin n → Bool => x i ≠ w i)).card : ℝ) -
            (nomesDe φ).card)) := by
  unfold leituraDaOnda
  rw [soma_da_onda, soma_da_onda]
  have h1 : ((Finset.univ.filter (fun x : Fin n → Bool => x i ≠ w i)).filter
      fun x => custoCNF φ x = 0) = (nomesDe φ).filter fun s => s i ≠ w i := by
    ext x
    simp [nomesDe, and_comm]
  have h2 : (Finset.univ.filter fun x : Fin n → Bool => custoCNF φ x = 0) = nomesDe φ := rfl
  have h3 : ((Finset.univ : Finset (Fin n → Bool)).card : ℝ) =
      2 * ((Finset.univ.filter (fun x : Fin n → Bool => x i ≠ w i)).card : ℝ) := by
    have := a_metade_das_palavras i w
    rw [Finset.card_univ, Fintype.card_fun, Fintype.card_bool, Fintype.card_fin]
    exact_mod_cast this.symm
  rw [h1, h2, h3]

/-- A ordem fiel só vê a ordem da coordenada: uma mudança afim crescente não muda nada. -/
theorem ordemFiel_afim_crescente (φ : CNF n) (w : Fin n → Bool) (z : Fin n → ℝ) {c : ℝ}
    (hc : 0 < c) (d : ℝ) : OrdemFiel φ w (fun i => c * z i + d) ↔ OrdemFiel φ w z := by
  unfold OrdemFiel
  have key : ∀ i j, c * z j + d < c * z i + d ↔ z j < z i := fun i j => by
    rw [add_lt_add_iff_right, mul_lt_mul_iff_right₀ hc]
  simp only [key]

/-- Uma mudança afim decrescente inverte a ordem. -/
theorem ordemFiel_afim_decrescente (φ : CNF n) (w : Fin n → Bool) (z : Fin n → ℝ) {c : ℝ}
    (hc : c < 0) (d : ℝ) :
    OrdemFiel φ w (fun i => c * z i + d) ↔ OrdemFiel φ w (fun i => -z i) := by
  unfold OrdemFiel
  have key : ∀ i j, c * z j + d < c * z i + d ↔ -z j < -z i := fun i j => by
    rw [add_lt_add_iff_right, neg_lt_neg_iff]
    constructor
    · intro h; by_contra h'; push Not at h'; nlinarith
    · intro h; nlinarith
  simp only [key]

/-- A álgebra da leitura com sinal, separada das contagens. -/
theorem a_media_com_sinal_algebra {N K a : ℝ} {L M : Fin n → ℝ} (hN : 0 < N) (hNK : N ≤ 2 * K)
    (hL : ∀ i, L i = (M i + a ^ 2 * (K - M i)) / (N + a ^ 2 * (2 * K - N))) :
    ∃ c d : ℝ, (0 < c ↔ a ^ 2 < 1) ∧ (c < 0 ↔ 1 < a ^ 2) ∧
      L = fun i => c * (M i / N) + d := by
  have hD : 0 < N + a ^ 2 * (2 * K - N) := by
    have : 0 ≤ a ^ 2 * (2 * K - N) := mul_nonneg (sq_nonneg a) (by linarith)
    linarith
  refine ⟨N * (1 - a ^ 2) / (N + a ^ 2 * (2 * K - N)), a ^ 2 * K / (N + a ^ 2 * (2 * K - N)),
    ?_, ?_, ?_⟩
  · rw [div_pos_iff_of_pos_right hD]
    constructor
    · intro h; by_contra h'; push Not at h'; nlinarith
    · intro h; exact mul_pos hN (by linarith)
  · rw [div_neg_iff]
    constructor
    · rintro (⟨h1, h2⟩ | ⟨h1, h2⟩)
      · linarith
      · by_contra h'; push Not at h'; nlinarith
    · intro h; right; exact ⟨mul_neg_of_pos_of_neg hN (by linarith), hD⟩
  · funext i
    rw [hL i]
    field_simp
    ring

/-- ★★★★ A LEITURA DA ONDA É A MÉDIA DOS NOMES COM SINAL: com Nome, a leitura da onda de
altura `a` é `c·média + d`, com `c` do sinal de `1 − a²`. Para frente (`a² < 1`, os passos de
betatgl) ela tem a ordem da média; para trás (`a² > 1`, o inverso da cauda) a ordem invertida. -/
theorem a_leitura_e_a_media_com_sinal (φ : CNF n) (hs : SAT φ) (a : ℝ) (w : Fin n → Bool) :
    ∃ c d : ℝ, (0 < c ↔ a ^ 2 < 1) ∧ (c < 0 ↔ 1 < a ^ 2) ∧
      leituraDaOnda φ a w = fun i => c * mediaDosNomes φ w i + d := by
  obtain ⟨x0, hx0⟩ := hs
  have hN : 0 < ((nomesDe φ).card : ℝ) := by
    exact_mod_cast Finset.card_pos.mpr ⟨x0, (mem_nomesDe φ x0).mpr ((custoCNF_zero_sse _ _).mpr hx0)⟩
  -- `K` não depende da letra: `2K = 2ⁿ`.
  have hK : ∀ i, ((Finset.univ.filter (fun x : Fin n → Bool => x i ≠ w i)).card : ℝ) =
      (2 : ℝ) ^ n / 2 := by
    intro i
    have := a_metade_das_palavras i w
    have h' : (2 : ℝ) * ((Finset.univ.filter (fun x : Fin n → Bool => x i ≠ w i)).card : ℝ) =
        2 ^ n := by exact_mod_cast this
    linarith
  have hNK : ((nomesDe φ).card : ℝ) ≤ 2 * ((2 : ℝ) ^ n / 2) := by
    have h1 : (nomesDe φ).card ≤ (Finset.univ : Finset (Fin n → Bool)).card :=
      Finset.card_le_univ _
    have h2 : (Finset.univ : Finset (Fin n → Bool)).card = 2 ^ n := by
      rw [Finset.card_univ, Fintype.card_fun, Fintype.card_bool, Fintype.card_fin]
    rw [h2] at h1
    have h3 : ((nomesDe φ).card : ℝ) ≤ (2 : ℝ) ^ n := by exact_mod_cast h1
    linarith
  obtain ⟨c, d, hc1, hc2, hL⟩ := a_media_com_sinal_algebra (L := leituraDaOnda φ a w)
    (M := fun i => (((nomesDe φ).filter fun s => s i ≠ w i).card : ℝ)) hN hNK
    (fun i => by rw [a_leitura_em_forma_fechada, hK i])
  refine ⟨c, d, hc1, hc2, ?_⟩
  rw [hL]
  rfl

/-! ## 4. As paredes -/

/-- [DEF] O par complementar: todas as letras iguais à primeira. Os Nomes são as duas palavras
constantes. -/
def formulaDoPar (m : ℕ) : CNF (m + 1) :=
  (List.finRange (m + 1)).flatMap fun i =>
    [[(⟨0, false⟩ : Literal (m + 1)), ⟨i, true⟩], [⟨0, true⟩, ⟨i, false⟩]]

theorem os_nomes_do_par (m : ℕ) (s : Fin (m + 1) → Bool) :
    custoCNF (formulaDoPar m) s = 0 ↔ ∀ i, s i = s 0 := by
  rw [custoCNF_zero_sse]
  simp only [formulaDoPar, List.mem_flatMap, List.mem_finRange, true_and, List.mem_cons,
    List.not_mem_nil, or_false]
  constructor
  · intro h i
    have h1 := h _ ⟨i, Or.inl rfl⟩
    have h2 := h _ ⟨i, Or.inr rfl⟩
    simp only [satisfeita, Literal.vale, List.any_cons, List.any_nil, Bool.or_false] at h1 h2
    cases hs0 : s 0 <;> cases hsi : s i <;> simp_all
  · rintro h C ⟨i, rfl | rfl⟩ <;>
      simp only [satisfeita, Literal.vale, List.any_cons, List.any_nil, Bool.or_false, h i] <;>
      cases s 0 <;> rfl

theorem os_dois_nomes_do_par (m : ℕ) :
    nomesDe (formulaDoPar m) = {fun _ => false, fun _ => true} := by
  ext s
  rw [mem_nomesDe, os_nomes_do_par]
  simp only [Finset.mem_insert, Finset.mem_singleton]
  constructor
  · intro h
    cases hs0 : s 0
    · left; funext i; rw [h i, hs0]
    · right; funext i; rw [h i, hs0]
  · rintro (rfl | rfl) <;> intro i <;> rfl

theorem a_media_do_par (m : ℕ) (w : Fin (m + 1) → Bool) :
    mediaDosNomes (formulaDoPar m) w = fun _ => 1 / 2 := by
  funext i
  unfold mediaDosNomes
  rw [os_dois_nomes_do_par]
  have hne : (fun _ : Fin (m + 1) => false) ≠ (fun _ => true) := fun h => by
    simpa using congrFun h 0
  rw [Finset.card_pair hne]
  have h1 : (({fun _ => false, fun _ => true} : Finset (Fin (m + 1) → Bool)).filter
      fun s => s i ≠ w i).card = 1 := by
    cases hw : w i <;> simp [Finset.filter_insert, Finset.filter_singleton]
  rw [h1]
  norm_num

/-- ★★★★ O INVERSO DA CAUDA É CEGO NO PAR: no par complementar, a leitura da onda vale `1/2` em
toda letra, para toda altura `a`: para frente, para trás e na luz. -/
theorem o_inverso_da_cauda_e_cego_no_par (m : ℕ) (a : ℝ) (w : Fin (m + 1) → Bool) :
    leituraDaOnda (formulaDoPar m) a w = fun _ => 1 / 2 := by
  have hs : SAT (formulaDoPar m) :=
    ⟨fun _ => false, (custoCNF_zero_sse _ _).mp ((os_nomes_do_par m _).mpr (fun _ => rfl))⟩
  obtain ⟨c, d, -, -, h⟩ := a_leitura_e_a_media_com_sinal _ hs a w
  rw [a_media_do_par] at h
  -- a leitura é constante; o valor é `1/2` pela forma fechada
  funext i
  rw [a_leitura_em_forma_fechada, os_dois_nomes_do_par]
  have hne : (fun _ : Fin (m + 1) => false) ≠ (fun _ => true) := fun h => by
    simpa using congrFun h 0
  rw [Finset.card_pair hne]
  have h1 : (({fun _ => false, fun _ => true} : Finset (Fin (m + 1) → Bool)).filter
      fun s => s i ≠ w i).card = 1 := by
    cases hw : w i <;> simp [Finset.filter_insert, Finset.filter_singleton]
  rw [h1]
  have hK := a_metade_das_palavras i w
  have hK1 : (1 : ℝ) ≤ ((Finset.univ.filter (fun x : Fin (m + 1) → Bool => x i ≠ w i)).card : ℝ) := by
    have : 2 ≤ 2 * (Finset.univ.filter (fun x : Fin (m + 1) → Bool => x i ≠ w i)).card := by
      rw [hK, pow_succ]; have := Nat.one_le_two_pow (n := m); omega
    have : 1 ≤ (Finset.univ.filter (fun x : Fin (m + 1) → Bool => x i ≠ w i)).card := by omega
    exact_mod_cast this
  set K : ℝ := ((Finset.univ.filter (fun x : Fin (m + 1) → Bool => x i ≠ w i)).card : ℝ)
  have hpos : 0 < 1 + a ^ 2 * (K - 1) := by
    have : 0 ≤ a ^ 2 * (K - 1) := mul_nonneg (sq_nonneg a) (by linarith)
    linarith
  push_cast
  field_simp

/-- No par complementar, com `w` não constante, nenhuma coordenada constante é fiel. -/
theorem a_constante_nao_e_fiel_no_par (m : ℕ) (w : Fin (m + 1) → Bool) (i j : Fin (m + 1))
    (hij : w i ≠ w j) (c : ℝ) : ¬ OrdemFiel (formulaDoPar m) w (fun _ => c) := by
  intro h
  have hs : SAT (formulaDoPar m) :=
    ⟨fun _ => false, (custoCNF_zero_sse _ _).mp ((os_nomes_do_par m _).mpr (fun _ => rfl))⟩
  obtain ⟨s, hs0, hf⟩ := h hs
  have hc := (os_nomes_do_par m s).mp hs0
  -- `s` é constante; uma das letras `i`, `j` concorda e a outra discorda.
  by_cases hi : w i = s i
  · have hj : w j ≠ s j := by
      intro hj; apply hij; rw [hi, hj, hc i, hc j]
    exact lt_irrefl c (hf j i hj hi)
  · have hj : w j = s j := by
      cases hwi : w i <;> cases hwj : w j <;> cases hsi : s i <;> cases hsj : s j <;>
        simp_all [hc i, hc j]
    exact lt_irrefl c (hf i j hi hj)

/-- ★★★ NO PAR, A ORDEM EXISTE E A ONDA NÃO A LÊ: para `w` não constante, há coordenada interior
fiel (de um Nome), e nenhuma leitura da onda, para frente ou para trás, é fiel. -/
theorem no_par_a_ordem_existe_e_a_onda_nao_a_le (m : ℕ) (w : Fin (m + 1) → Bool)
    (i j : Fin (m + 1)) (hij : w i ≠ w j) :
    (∃ z, CoordenadaInterior z ∧ OrdemFiel (formulaDoPar m) w z) ∧
      ∀ a : ℝ, ¬ OrdemFiel (formulaDoPar m) w (leituraDaOnda (formulaDoPar m) a w) := by
  refine ⟨?_, fun a => ?_⟩
  · obtain ⟨z, hz, hf⟩ := toda_palavra_tem_coordenada_fiel (fun _ => false) w
    exact ⟨z, hz, fun _ => ⟨fun _ => false,
      (os_nomes_do_par m _).mpr (fun _ => rfl), hf⟩⟩
  · rw [o_inverso_da_cauda_e_cego_no_par]
    exact a_constante_nao_e_fiel_no_par m w i j hij _

/-- A média invertida também não é fiel na fórmula da média. -/
theorem a_media_invertida_nao_e_fiel :
    ¬ OrdemFiel formulaDaMedia (fun _ => false)
      (fun i => -mediaDosNomes formulaDaMedia (fun _ => false) i) := by
  intro h
  have hsat : SAT formulaDaMedia :=
    ⟨![true, false, false, false, false], (custoCNF_zero_sse _ _).mp (by decide)⟩
  obtain ⟨s, hs, hf⟩ := h hsat
  rw [a_media_da_formula] at hf
  have hm : s ∈ osOitoNomes := by
    rw [a_palavra_em_bits s] at hs ⊢
    exact (os_nomes_em_bits _ _ _ _ _).mp hs
  have nc : ∀ i j : Fin 5, contagem j ≤ contagem i →
      ¬ (-((contagem j : ℝ) / 8) < -((contagem i : ℝ) / 8)) := by
    intro i j hij
    rw [neg_lt_neg_iff, not_lt, div_le_div_iff_of_pos_right (by norm_num)]
    exact_mod_cast hij
  simp only [osOitoNomes, List.mem_cons, List.not_mem_nil, or_false] at hm
  rcases hm with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
  · exact nc 0 4 (by decide) (hf 0 4 (by decide) (by decide))
  · exact nc 0 4 (by decide) (hf 0 4 (by decide) (by decide))
  · exact nc 1 4 (by decide) (hf 1 4 (by decide) (by decide))
  · exact nc 2 4 (by decide) (hf 2 4 (by decide) (by decide))
  · exact nc 0 4 (by decide) (hf 0 4 (by decide) (by decide))
  · exact nc 1 4 (by decide) (hf 1 4 (by decide) (by decide))
  · exact nc 0 1 (by decide) (hf 0 1 (by decide) (by decide))
  · exact nc 0 2 (by decide) (hf 0 2 (by decide) (by decide))

/-- ★★★★★ NEM PARA FRENTE NEM PARA TRÁS: na fórmula da média, nenhuma leitura da onda é fiel, para
nenhuma altura `a`: nem os passos de betatgl (`a = (1 − β)ᵏ`), nem o inverso da cauda
(`a = (1 − β)⁻ᵏ`), nem a luz (`a = 0`). -/
theorem nem_para_frente_nem_para_tras (a : ℝ) :
    ¬ OrdemFiel formulaDaMedia (fun _ => false)
      (leituraDaOnda formulaDaMedia a (fun _ => false)) := by
  have hs : SAT formulaDaMedia :=
    ⟨![true, false, false, false, false], (custoCNF_zero_sse _ _).mp (by decide)⟩
  obtain ⟨c, d, hc1, hc2, h⟩ := a_leitura_e_a_media_com_sinal _ hs a (fun _ => false)
  rw [h]
  rcases lt_trichotomy (a ^ 2) 1 with ha | ha | ha
  · rw [ordemFiel_afim_crescente _ _ _ (hc1.mpr ha)]
    exact a_media_nao_e_fiel
  · have hc : c = 0 := by
      rcases lt_trichotomy c 0 with h' | h' | h'
      · linarith [hc2.mp h']
      · exact h'
      · linarith [hc1.mp h']
    subst hc
    simp only [zero_mul, zero_add]
    intro hf
    obtain ⟨s, hs0, hfs⟩ := hf hs
    have hm : s ∈ osOitoNomes := by
      rw [a_palavra_em_bits s] at hs0 ⊢
      exact (os_nomes_em_bits _ _ _ _ _).mp hs0
    simp only [osOitoNomes, List.mem_cons, List.not_mem_nil, or_false] at hm
    rcases hm with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
    · exact lt_irrefl d (hfs 0 2 (by decide) (by decide))
    · exact lt_irrefl d (hfs 0 2 (by decide) (by decide))
    · exact lt_irrefl d (hfs 1 2 (by decide) (by decide))
    · exact lt_irrefl d (hfs 2 4 (by decide) (by decide))
    · exact lt_irrefl d (hfs 2 4 (by decide) (by decide))
    · exact lt_irrefl d (hfs 2 4 (by decide) (by decide))
    · exact lt_irrefl d (hfs 0 1 (by decide) (by decide))
    · exact lt_irrefl d (hfs 0 2 (by decide) (by decide))
  · rw [ordemFiel_afim_decrescente _ _ _ (hc2.mpr ha)]
    exact a_media_invertida_nao_e_fiel

/-- ★★★ Com um Nome mínimo, a onda para frente é fiel: o transporte global lê a ordem quando há
um Nome que todos os outros contêm. -/
theorem com_um_nome_minimo_a_onda_para_frente_e_fiel (φ : CNF n) (w s : Fin n → Bool)
    (hs : custoCNF φ s = 0) (hmin : ∀ t, custoCNF φ t = 0 → ∀ i, w i ≠ s i → t i ≠ w i)
    {a : ℝ} (ha : a ^ 2 < 1) : OrdemFiel φ w (leituraDaOnda φ a w) := by
  have hsat : SAT φ := ⟨s, (custoCNF_zero_sse _ _).mp hs⟩
  obtain ⟨c, d, hc1, -, h⟩ := a_leitura_e_a_media_com_sinal φ hsat a w
  rw [h, ordemFiel_afim_crescente _ _ _ (hc1.mpr ha)]
  exact a_media_com_um_nome_minimo_e_fiel φ w s hs hmin

/-- ★★★★★ O PRODUTOR COMO INVERSO DA CAUDA, EM TEOREMA:
(i) o inverso da cauda existe como mapa e não é canal;
(ii) na onda, ele é o passo de betatgl com `(1 − β)⁻¹` fora dos Nomes;
(iii) a leitura da onda, para frente ou para trás, é a média dos Nomes com sinal;
(iv) no par complementar ela é cega (`1/2` em toda letra) e a ordem fiel existe;
(v) na fórmula da média nenhuma leitura da onda é fiel;
(vi) global com Nome mínimo, a onda para frente é fiel; local, nenhuma regra de janela fixa é. -/
theorem o_produtor_como_inverso_da_cauda :
    (∀ (β : ℝ), 0 < β → β < 1 → ∃ (q : Fin 2 → ℝ), (∀ y, 0 ≤ q y) ∧ ∑ y, q y = 1 ∧
      (∀ p : Fin 2 → ℝ, inversoDaCauda β q (cauda β q p) = p ∧
        cauda β q (inversoDaCauda β q p) = p) ∧
      ∃ p : Fin 2 → ℝ, (∀ y, 0 ≤ p y) ∧ inversoDaCauda β q p 1 < 0) ∧
    (∀ (n : ℕ) (β : ℝ) (φ : CNF n) (k : ℕ),
      (inversoNaOnda β φ)^[k] (fun _ => 1) = ondaDosNomes φ ((1 - β)⁻¹ ^ k)) ∧
    (∀ (n : ℕ) (φ : CNF n), SAT φ → ∀ (a : ℝ) (w : Fin n → Bool), ∃ c d : ℝ,
      (0 < c ↔ a ^ 2 < 1) ∧ (c < 0 ↔ 1 < a ^ 2) ∧
      leituraDaOnda φ a w = fun i => c * mediaDosNomes φ w i + d) ∧
    (∀ (m : ℕ) (a : ℝ) (w : Fin (m + 1) → Bool),
      leituraDaOnda (formulaDoPar m) a w = fun _ => 1 / 2) ∧
    (∀ a : ℝ, ¬ OrdemFiel formulaDaMedia (fun _ => false)
      (leituraDaOnda formulaDaMedia a (fun _ => false))) ∧
    (∀ r n : ℕ, 2 * r + 4 ≤ n → ∀ P : CNF n → (Fin n → Bool) × (Fin n → ℝ),
      RegraDeJanela r P → ∃ φ : CNF n, ¬ OrdemFiel φ (P φ).1 (P φ).2) := by
  refine ⟨fun β h0 h1 => ?_, fun _ β φ k => o_inverso_da_cauda_na_onda β φ k,
    fun _ φ hs a w => a_leitura_e_a_media_com_sinal φ hs a w,
    o_inverso_da_cauda_e_cego_no_par, nem_para_frente_nem_para_tras,
    fun r _ hn P hP => nenhuma_regra_de_janela_e_fiel r hn P hP⟩
  have hβ : β ≠ 1 := ne_of_lt h1
  refine ⟨fun _ => 1 / 2, fun _ => by norm_num, by simp,
    fun p => ⟨o_inverso_desfaz_a_cauda (by simp) hβ p,
      a_cauda_desfaz_o_inverso (by simp) hβ p⟩, ?_⟩
  obtain ⟨hp, hneg⟩ := o_inverso_da_cauda_nao_e_canal (q := fun _ : Fin 2 => (1 : ℝ) / 2) h0 h1
    0 1 (by decide) (by norm_num)
  exact ⟨_, hp, hneg⟩


#print axioms a_cauda_guarda_a_massa
#print axioms o_inverso_guarda_a_massa
#print axioms o_inverso_desfaz_a_cauda
#print axioms a_cauda_desfaz_o_inverso
#print axioms a_cauda_e_canal
#print axioms o_inverso_da_cauda_nao_e_canal
#print axioms passoNaOnda_da_onda
#print axioms os_passos_na_onda
#print axioms inversoNaOnda_da_onda
#print axioms o_inverso_da_cauda_na_onda
#print axioms o_inverso_desfaz_o_passo_na_onda
#print axioms a_metade_das_palavras
#print axioms quadrado_da_onda
#print axioms soma_da_onda
#print axioms a_leitura_em_forma_fechada
#print axioms ordemFiel_afim_crescente
#print axioms ordemFiel_afim_decrescente
#print axioms a_media_com_sinal_algebra
#print axioms a_leitura_e_a_media_com_sinal
#print axioms os_nomes_do_par
#print axioms os_dois_nomes_do_par
#print axioms a_media_do_par
#print axioms o_inverso_da_cauda_e_cego_no_par
#print axioms a_constante_nao_e_fiel_no_par
#print axioms no_par_a_ordem_existe_e_a_onda_nao_a_le
#print axioms a_media_invertida_nao_e_fiel
#print axioms nem_para_frente_nem_para_tras
#print axioms com_um_nome_minimo_a_onda_para_frente_e_fiel
#print axioms o_produtor_como_inverso_da_cauda

end TGLExt.OInversoDaCauda
