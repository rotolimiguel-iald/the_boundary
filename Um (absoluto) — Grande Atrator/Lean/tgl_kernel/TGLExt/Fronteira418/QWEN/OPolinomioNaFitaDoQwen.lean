import TGLExt.AConferenciaIncremental
import Mathlib.Order.PiLex
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Analysis.Real.Sqrt

set_option autoImplicit false

/-!
# O polinômio na fita do Qwen: o que é teorema, onde está a parede

Operador (02/01/2027): «absorva tudo» — o PR 1 do repositório QWEN. O que o PR 46 ainda não tinha é o
commit de 31/12/2026 20h52 UTC (`cb254d6`): `POLINOMIO_FITA_ANALISE.md` e `polinomio_fita.py`, a
pergunta «qual polinômio produz a ordem fiel `σ = w ⊕ Nome` sem já ter o Nome?», três transportes
testados (global, local, compressão `β`) e quatro ideias (ruído, `β` adaptativo, decomposição em
pares, tempo imaginário). Aqui cada afirmação vira teorema ou parede, sem axioma novo.

Antes, as erratas do script, conferidas rodando-o sem mudança (seção 1): a conferência dele compara
`σ` com `w ⊕ nome` depois de pôr `σ := w ⊕ nome`, logo passa sempre e não lê as cláusulas; os três
transportes «acham» `0ⁿ` em todos os testes; `00` não é Nome do Teste 1; os «Nomes esperados» `0000`
e `1111` do Teste 2 são exatamente as duas palavras que NÃO são Nome. A bancada corrigida, fora do
selo, está em `/mnt/project-files/v422_qwen_pr1_resto/polinomio_fita_corrigido.py`.

| afirmação do Qwen (31/12 20h52) | aqui |
|---|---|
| «✓ Encontrou [0 0]» nos três transportes | `o_transporte_do_script_devolve_a_primeira`, `os_nomes_do_teste_um` |
| «Nomes: 0000 e 1111» (Teste 2) | `os_nomes_do_teste_dois` (são as duas não-Nomes) |
| ordem fiel `σ = w ⊕ Nome` | `a_ordem_do_qwen_e_fiel`, `dizer_a_ordem_e_dizer_o_nome` |
| transporte global fiel, `O(2ⁿ)` | `o_transporte_global_paga_tudo` (toda ordem fixa), `um_nome_em_dois_a_n` |
| transporte local polinomial | `o_transporte_local_e_polinomial` (no máximo `m` passos) |
| transporte local preso | parede `o_transporte_local_para_fora_do_nome` (o próprio Teste 1) |
| compressão: autovalores `{1, 1−β}`, `(1−β)ᵏ` | `o_alcance_e_fixo`, `a_compressao_em_k_passos` |
| `k ≈ n·ln 2/β` passos | `a_cauda_abaixo_de_dois_a_menos_n` |
| o inverso da cauda não é CP | parede `o_inverso_da_cauda_nao_e_positivo` (versão clássica); `o_inverso_da_cauda` |
| cego com dois Nomes complementares, `μ = 0` | `a_marginal_simetrica_e_metade` (exatamente ½, não `½ ± e^{−1/β}`) |
| «quem quebra a simetria?» | parede `nenhuma_regra_simetrica_escolhe`; `a_convencao_escolhe` |
| «quem diz a primeira letra?» | `quem_confirma_a_primeira_letra_e_a_decisao` (o Nome na fita é a fronteira) |
| Ideia 1, ruído térmico | `um_nome_em_dois_a_n` (acerto `2⁻ⁿ` com Nome único), `a_marginal_simetrica_e_metade` |
| Ideia 2, `β(t)` adaptativo | `o_beta_adaptativo_e_um_so_passo` (toda agenda é um passo só) |
| Ideia 3, decomposição em pares | parede `os_blocos_dizem_sim_e_a_formula_nao_tem_nome` |
| Ideia 4, tempo imaginário `e^{−τH}` | `o_tempo_imaginario_seleciona` (`τ = n·ln 2`); parede `a_pos_selecao_paga_a_amplitude` |
| overlap `2^{−n/2}` | `a_sobreposicao_com_o_nome` |
| «qual polinômio?» | `o_polinomio_que_falta_e_a_fronteira` (`OrdemFielNaFita ↔ AFronteira`, sem condição) |

O que se vê, nas quatro línguas, em uma linha cada:
* TGL: a compressão move o ponto de leitura, não o alcance; quem escreve o alcance (os Nomes) é a
  fronteira.
* Linguística: dizer a ordem é dizer o Nome (`σ = w ⊕ Nome`); o verbo «achar» sem «já ter» é o
  verbo da fronteira.
* Teológica: a primeira letra é dita de graça (convenção); confirmá-la é obra, e a obra custa a
  decisão.
* Jurídica: o recibo do script era em branco (a conferência não lia a fórmula); com a conferência
  verdadeira, cada transporte tem seu teorema ou sua parede nos autos.

`AFronteira` não se move. Estatuto: [OPEN].
-/

namespace TGLExt.OPolinomioNaFitaDoQwen

open TGLExt.TraducaoTuring (Literal Clausula CNF satisfeita custoCNF custoCNF_zero_sse SAT)
open TGLExt.APonteAoTM2 (verificaNaFita)
open TGLExt.PonteCookLevin (FormulaCrua)
open TGLExt.AFronteiraNaLinguaClassica (satisfazivel AFronteira)
open TGLExt.AOrdemFielNaFita (inverteEm inverteAsPrimeiras inverteAsPrimeiras_sem_repeticao
  OrdemFielCrua OrdemFielNaFita NomeNaFita)

/-! ## 1. A conferência do script do Qwen não lê a fórmula -/

/-- [DEF] O «ou exclusivo» letra a letra do script (`np.logical_xor`). -/
def xorLetras (w v : List Bool) : List Bool := List.zipWith (fun a b => xor a b) w v

/-- [DEF] A conferência do script do Qwen: `σ == w ⊕ nome`. Não recebe a fórmula. -/
def conferenciaDoQwen (w σ nome : List Bool) : Bool := σ == xorLetras w nome

/-- A conferência do script sempre passa quando `σ := w ⊕ nome`, que é o que os três transportes
dele fazem antes de conferir. -/
theorem a_conferencia_do_qwen_sempre_passa (w nome : List Bool) :
    conferenciaDoQwen w (xorLetras w nome) nome = true := by
  simp [conferenciaDoQwen]

/-- [DEF] O transporte global do script: a primeira palavra da enumeração que passa na conferência
dele. -/
def transporteGlobalDoQwen (w : List Bool) (ordem : List (List Bool)) : Option (List Bool) :=
  ordem.find? fun nome => conferenciaDoQwen w (xorLetras w nome) nome

/-- ★ O transporte global do script devolve a primeira palavra da enumeração, qualquer que seja a
fórmula: é o `[0 0]` e o `[0 0 0 0]` que o script imprime com «✓». -/
theorem o_transporte_do_script_devolve_a_primeira (w : List Bool) (ordem : List (List Bool)) :
    transporteGlobalDoQwen w ordem = ordem.head? := by
  cases ordem with
  | nil => rfl
  | cons a t => simp [transporteGlobalDoQwen, a_conferencia_do_qwen_sempre_passa]

/-- [DEF] O Teste 1 do Qwen, `(x₁ ∨ x₂) ∧ (¬x₁ ∨ x₂) ∧ (x₁ ∨ ¬x₂)`, na fórmula crua. -/
def testeUm : FormulaCrua := [[(0, true), (1, true)], [(0, false), (1, true)], [(0, true), (1, false)]]

/-- [DEF] O Teste 2 do Qwen, `(x₁ ∨ x₂ ∨ x₃ ∨ x₄) ∧ (¬x₁ ∨ ¬x₂ ∨ ¬x₃ ∨ ¬x₄)`, na fórmula crua. -/
def testeDois : FormulaCrua :=
  [[(0, true), (1, true), (2, true), (3, true)], [(0, false), (1, false), (2, false), (3, false)]]

/-- No Teste 1, `00` (o que o script imprime) não é Nome; o único Nome de duas letras é `11`. -/
theorem os_nomes_do_teste_um : verificaNaFita testeUm [false, false] = false ∧
    ∀ bs : List Bool, bs.length = 2 → (verificaNaFita testeUm bs = true ↔ bs = [true, true]) := by
  refine ⟨rfl, fun bs hbs => ?_⟩
  match bs, hbs with
  | [a, b], _ => cases a <;> cases b <;> decide

/-- No Teste 2, os Nomes de quatro letras são as palavras com um `0` e um `1`: `0000` e `1111` (os
«Nomes esperados» do script) são exatamente as duas que NÃO são Nome. -/
theorem os_nomes_do_teste_dois : ∀ bs : List Bool, bs.length = 4 →
    (verificaNaFita testeDois bs = true ↔
      bs ≠ [false, false, false, false] ∧ bs ≠ [true, true, true, true]) := by
  intro bs hbs
  match bs, hbs with
  | [a, b, c, d], _ => cases a <;> cases b <;> cases c <;> cases d <;> decide

/-! ## 2. A ordem fiel do Qwen, `σ = w ⊕ Nome`, na língua da fita -/

/-- [DEF] As letras, a partir do índice `i`, em que `w` e `v` diferem: o suporte de `w ⊕ v`. -/
def diferencas : ℕ → List Bool → List Bool → List ℕ
  | i, a :: w, b :: v => if a = b then diferencas (i + 1) w v else i :: diferencas (i + 1) w v
  | _, _, _ => []

theorem diferencas_ge (i : ℕ) (w v : List Bool) : ∀ j ∈ diferencas i w v, i ≤ j := by
  induction w generalizing i v with
  | nil => simp [diferencas]
  | cons a w ih =>
    cases v with
    | nil => simp [diferencas]
    | cons b v =>
      intro j hj
      simp only [diferencas] at hj
      split_ifs at hj with hab
      · exact Nat.le_of_succ_le (ih (i + 1) v j hj)
      · rcases List.mem_cons.mp hj with h | h
        · exact h.symm ▸ le_rfl
        · exact Nat.le_of_succ_le (ih (i + 1) v j h)

theorem diferencas_nodup (i : ℕ) (w v : List Bool) : (diferencas i w v).Nodup := by
  induction w generalizing i v with
  | nil => simp [diferencas]
  | cons a w ih =>
    cases v with
    | nil => simp [diferencas]
    | cons b v =>
      simp only [diferencas]
      split_ifs with hab
      · exact ih (i + 1) v
      · refine List.nodup_cons.mpr ⟨fun h => ?_, ih (i + 1) v⟩
        have := diferencas_ge (i + 1) w v i h
        omega

/-- Inverter só enxerga as letras a partir do índice onde começa. -/
theorem inverteEm_congr (S T : List ℕ) (i : ℕ) (w : List Bool)
    (h : ∀ j, i ≤ j → (j ∈ S ↔ j ∈ T)) : inverteEm S i w = inverteEm T i w := by
  induction w generalizing i with
  | nil => rfl
  | cons b w ih =>
    simp only [inverteEm]
    rw [ih (i + 1) (fun j hj => h j (by omega))]
    by_cases hS : i ∈ S
    · rw [if_pos hS, if_pos ((h i le_rfl).mp hS)]
    · rw [if_neg hS, if_neg (fun hT => hS ((h i le_rfl).mpr hT))]

/-- ★ Dizer a ordem é dizer o Nome: inverter em `w` as letras de `w ⊕ v` dá `v`. -/
theorem dizer_a_ordem_e_dizer_o_nome (i : ℕ) (w v : List Bool) (h : w.length = v.length) :
    inverteEm (diferencas i w v) i w = v := by
  induction w generalizing i v with
  | nil =>
    cases v with
    | nil => rfl
    | cons b v => simp at h
  | cons a w ih =>
    cases v with
    | nil => simp at h
    | cons b v =>
      simp only [List.length_cons, Nat.add_right_cancel_iff] at h
      simp only [diferencas]
      split_ifs with hab
      · simp only [inverteEm]
        have hi : i ∉ diferencas (i + 1) w v := fun hm => by
          have := diferencas_ge (i + 1) w v i hm
          omega
        rw [if_neg hi, ih (i + 1) v h, hab]
      · simp only [inverteEm, List.mem_cons, true_or, if_true]
        rw [inverteEm_congr (i :: diferencas (i + 1) w v) (diferencas (i + 1) w v) (i + 1) w
          (fun j hj => by simp only [List.mem_cons]; constructor
                          · rintro (rfl | h')
                            · omega
                            · exact h'
                          · exact Or.inr), ih (i + 1) v h]
        cases a <;> cases b <;> simp_all

/-- ★★ A ordem do Qwen é fiel: se `N` é Nome e tem o comprimento de `w`, a lista das letras de
`w ⊕ N` é ordem fiel de `w` (o último corte é o próprio `N`). -/
theorem a_ordem_do_qwen_e_fiel (f : FormulaCrua) (w N : List Bool) (hN : verificaNaFita f N = true)
    (hlen : w.length = N.length) : OrdemFielCrua f w (diferencas 0 w N) := by
  intro _
  refine ⟨(diferencas 0 w N).length, le_rfl, ?_⟩
  rw [inverteAsPrimeiras_sem_repeticao w _ _ (by rw [List.take_length]; exact diferencas_nodup 0 w N),
    List.take_length, dizer_a_ordem_e_dizer_o_nome 0 w N hlen]
  exact hN

/-! ## 3. O transporte global: toda ordem fixa paga as `2ⁿ` palavras -/

/-- [DEF] A fórmula de `n` cláusulas unitárias cujo único Nome é `v`. -/
def unitarias {n : ℕ} (v : Fin n → Bool) : CNF n := List.ofFn fun i => [⟨i, v i⟩]

/-- O único Nome das cláusulas unitárias de `v` é `v`. -/
theorem o_nome_das_unitarias {n : ℕ} (v x : Fin n → Bool) :
    custoCNF (unitarias v) x = 0 ↔ x = v := by
  rw [custoCNF_zero_sse]
  constructor
  · intro h
    funext i
    have := h [⟨i, v i⟩] (List.mem_ofFn.mpr ⟨i, rfl⟩)
    simpa [satisfeita, TGLExt.TraducaoTuring.Literal.vale] using this
  · rintro rfl C hC
    obtain ⟨i, rfl⟩ := List.mem_ofFn.mp hC
    simp [satisfeita, TGLExt.TraducaoTuring.Literal.vale]

/-- Das `2ⁿ` palavras, exatamente uma é Nome das unitárias de `v`. -/
theorem um_nome_em_dois_a_n {n : ℕ} (v : Fin n → Bool) :
    (Finset.univ.filter fun x => custoCNF (unitarias v) x = 0).card = 1 ∧
      Fintype.card (Fin n → Bool) = 2 ^ n := by
  refine ⟨?_, by simp⟩
  rw [Finset.card_eq_one]
  exact ⟨v, by ext x; simp [o_nome_das_unitarias]⟩

/-- ★ O transporte global paga tudo: para TODA ordem fixa (sem repetição) de palavras, a fórmula de
cláusulas unitárias cujo Nome é a última palavra da ordem só é achada na última conferência. -/
theorem o_transporte_global_paga_tudo {n : ℕ} (ordem : List (Fin n → Bool)) (hne : ordem ≠ [])
    (hnd : ordem.Nodup) :
    ordem.findIdx (fun x => decide (custoCNF (unitarias (ordem.getLast hne)) x = 0)) =
      ordem.length - 1 := by
  have hlen : 0 < ordem.length := List.length_pos_iff.mpr hne
  rw [List.findIdx_eq (by omega)]
  refine ⟨?_, fun j hj => ?_⟩
  · simp [o_nome_das_unitarias, List.getLast_eq_getElem]
  · simp only [decide_eq_false_iff_not, o_nome_das_unitarias]
    intro h
    rw [List.getLast_eq_getElem] at h
    have := (List.Nodup.getElem_inj_iff hnd).mp h
    omega

/-! ## 4. O transporte local: polinomial e preso -/

/-- [DEF] Inverter a letra `i` da atribuição. -/
def vira {n : ℕ} (x : Fin n → Bool) (i : Fin n) : Fin n → Bool := Function.update x i (!x i)

/-- O custo nunca passa do número de cláusulas. -/
theorem custo_le_clausulas {n : ℕ} (φ : CNF n) (x : Fin n → Bool) : custoCNF φ x ≤ φ.length :=
  List.countP_le_length

/-- Uma corrida de custo estritamente decrescente dá no máximo tantos passos quanto o custo de
partida. -/
theorem a_descida_estrita_e_curta (c : ℕ → ℕ) (k : ℕ) (h : ∀ j < k, c (j + 1) < c j) : k ≤ c 0 := by
  have hk : ∀ m, m ≤ k → c m + m ≤ c 0 := by
    intro m
    induction m with
    | zero => intro _; simp
    | succ m ih =>
      intro hm
      have h1 := ih (by omega)
      have h2 := h m (by omega)
      omega
  have := hk k le_rfl
  omega

/-- ★ O transporte local é polinomial: toda corrida de inversões de uma letra com custo
estritamente menor tem no máximo `m` passos (`m` = número de cláusulas); cada passo confere `n`
vizinhos. -/
theorem o_transporte_local_e_polinomial {n : ℕ} (φ : CNF n) (x : ℕ → (Fin n → Bool)) (k : ℕ)
    (h : ∀ j < k, custoCNF φ (x (j + 1)) < custoCNF φ (x j)) : k ≤ φ.length :=
  le_trans (a_descida_estrita_e_curta (fun j => custoCNF φ (x j)) k h) (custo_le_clausulas φ (x 0))

/-- [DEF] O Teste 1 do Qwen sobre as duas primeiras letras de `n + 2`. -/
def testeUmEm (n : ℕ) : CNF (n + 2) :=
  [[⟨0, true⟩, ⟨1, true⟩], [⟨0, false⟩, ⟨1, true⟩], [⟨0, true⟩, ⟨1, false⟩]]

/-- ★ PAREDE do transporte local (o próprio Teste 1 do Qwen): a palavra zero é mínimo local
estrito fora do Nome — cada inversão de uma letra deixa o custo em `1` — e a palavra toda verdade
é Nome. O transporte local que parte de `0ⁿ` para sem achar. -/
theorem o_transporte_local_para_fora_do_nome (n : ℕ) :
    custoCNF (testeUmEm n) (fun _ => false) = 1 ∧
      (∀ i, custoCNF (testeUmEm n) (vira (fun _ => false) i) = 1) ∧
        custoCNF (testeUmEm n) (fun _ => true) = 0 := by
  refine ⟨by simp [custoCNF, testeUmEm, satisfeita, TGLExt.TraducaoTuring.Literal.vale],
    fun i => ?_, by simp [custoCNF, testeUmEm, satisfeita, TGLExt.TraducaoTuring.Literal.vale]⟩
  by_cases h0 : i = 0
  · subst h0
    simp [custoCNF, testeUmEm, satisfeita, TGLExt.TraducaoTuring.Literal.vale, vira]
  by_cases h1 : i = 1
  · subst h1
    simp [custoCNF, testeUmEm, satisfeita, TGLExt.TraducaoTuring.Literal.vale, vira]
  have h0' : (0 : Fin (n + 2)) ≠ i := fun h => h0 h.symm
  have h1' : (1 : Fin (n + 2)) ≠ i := fun h => h1 h.symm
  simp [custoCNF, testeUmEm, satisfeita, TGLExt.TraducaoTuring.Literal.vale, vira,
    Function.update_of_ne h0', Function.update_of_ne h1']

/-! ## 5. A compressão `(1 − β)·1 + β·p` -/

section Compressao

variable {A : Type*} [Ring A] [Algebra ℝ A]

/-- [DEF] A forma `a·1 + b·p`. -/
def forma (a b : ℝ) (p : A) : A := a • (1 : A) + b • p

/-- O produto de duas formas é forma: `(a·1 + b·p)(c·1 + d·p) = ac·1 + (ad + bc + bd)·p`. -/
theorem forma_mul (a b c d : ℝ) (p : A) (hp : p * p = p) :
    forma a b p * forma c d p = forma (a * c) (a * d + b * c + b * d) p := by
  simp only [forma, add_mul, mul_add, smul_mul_smul, one_mul, mul_one, hp, add_smul]
  abel

/-- [DEF] O passo do Qwen: `(1 − β)·1 + β·p`. -/
def passo (β : ℝ) (p : A) : A := forma (1 - β) β p

/-- ★ O alcance de `p` é fixo: `passo β p * p = p`. Com `p` o projetor na direção da fita, a fita
volta igual (`u @ fita = fita` no script). -/
theorem o_alcance_e_fixo (β : ℝ) (p : A) (hp : p * p = p) : passo β p * p = p := by
  have h := forma_mul (1 - β) β 0 1 p hp
  simp only [forma, zero_smul, zero_add, one_smul] at h
  simp only [passo, forma]
  rw [h]
  rw [show (1 - β) * 0 = (0 : ℝ) by ring, show (1 - β) * 1 + β * 0 + β * 1 = (1 : ℝ) by ring,
    zero_smul, zero_add, one_smul]

/-- ★★ O β adaptativo é um passo só: dois passos com `β` e `γ` são um passo com
`β_eff = 1 − (1 − β)(1 − γ)`. Qualquer agenda `β(t)` só move o ponto de leitura. -/
theorem o_beta_adaptativo_e_um_so_passo (β γ : ℝ) (p : A) (hp : p * p = p) :
    passo β p * passo γ p = passo (1 - (1 - β) * (1 - γ)) p := by
  simp only [passo]
  rw [forma_mul _ _ _ _ p hp]
  congr 1 <;> ring

/-- ★ A compressão em `k` passos: `passo β p ^ k = (1 − β)ᵏ·1 + (1 − (1 − β)ᵏ)·p`. -/
theorem a_compressao_em_k_passos (β : ℝ) (p : A) (hp : p * p = p) (k : ℕ) :
    passo β p ^ k = passo (1 - (1 - β) ^ k) p := by
  induction k with
  | zero => simp [passo, forma]
  | succ k ih =>
    rw [pow_succ, ih, o_beta_adaptativo_e_um_so_passo _ _ p hp]
    congr 1
    ring

/-- O inverso da cauda: para `β ≠ 1`, `passo β p` tem inverso `(1 − β)⁻¹·1 − β(1 − β)⁻¹·p`, com
peso negativo em `p`. -/
theorem o_inverso_da_cauda (β : ℝ) (hβ : β ≠ 1) (p : A) (hp : p * p = p) :
    passo β p * forma (1 - β)⁻¹ (-(β * (1 - β)⁻¹)) p = 1 := by
  have h1 : (1 - β) ≠ 0 := sub_ne_zero.mpr (Ne.symm hβ)
  simp only [passo]
  rw [forma_mul _ _ _ _ p hp]
  have e1 : (1 - β) * (1 - β)⁻¹ = 1 := mul_inv_cancel₀ h1
  have e2 : (1 - β) * -(β * (1 - β)⁻¹) + β * (1 - β)⁻¹ + β * -(β * (1 - β)⁻¹) = 0 := by
    field_simp
    ring
  rw [e1, e2]
  simp [forma]

end Compressao

/-- ★ O número de passos: com `n·ln 2 ≤ β·k`, a cauda `(1 − β)ᵏ` fica abaixo de `2⁻ⁿ`: o relógio do
passo é polinomial (`k ≈ n·ln 2/β ≈ 57,6·n` com `β = betatgl`). -/
theorem a_cauda_abaixo_de_dois_a_menos_n (β : ℝ) (hβ1 : β ≤ 1) (n k : ℕ)
    (hk : (n : ℝ) * Real.log 2 ≤ β * k) : (1 - β) ^ k ≤ ((2 : ℝ) ^ n)⁻¹ := by
  have h1 : (1 - β) ^ k ≤ Real.exp (-β) ^ k :=
    pow_le_pow_left₀ (by linarith) (by linarith [Real.add_one_le_exp (-β)]) k
  have h2 : Real.exp (-β) ^ k = Real.exp (-(β * k)) := by
    rw [← Real.exp_nat_mul]; ring_nf
  have h3 : Real.exp (-(β * k)) ≤ Real.exp (-((n : ℝ) * Real.log 2)) :=
    Real.exp_le_exp.mpr (by linarith)
  have h4 : Real.exp (-((n : ℝ) * Real.log 2)) = ((2 : ℝ) ^ n)⁻¹ := by
    rw [Real.exp_neg, ← Real.log_pow, Real.exp_log (by positivity)]
  linarith [h1, h2 ▸ h3, h4 ▸ h3]

/-- [DEF] A cauda clássica em duas palavras: `v ↦ (1 − β)·v + β·(Σ v)·δ₀` (a leitura em `0`). -/
noncomputable def caudaClassica (β : ℝ) (v : Fin 2 → ℝ) : Fin 2 → ℝ :=
  fun i => (1 - β) * v i + β * (v 0 + v 1) * (if i = 0 then 1 else 0)

/-- [DEF] O inverso dela. -/
noncomputable def caudaInversa (β : ℝ) (v : Fin 2 → ℝ) : Fin 2 → ℝ :=
  fun i => (v i - β * (v 0 + v 1) * (if i = 0 then 1 else 0)) / (1 - β)

/-- ★ PAREDE do inverso da cauda (a versão clássica do «Choi < 0»): o inverso existe e desfaz a
cauda, mas leva a palavra certa `δ₁` a um vetor com entrada negativa. Não é transporte de
probabilidade. -/
theorem o_inverso_da_cauda_nao_e_positivo (β : ℝ) (h0 : 0 < β) (h1 : β < 1) :
    (∀ v, caudaClassica β (caudaInversa β v) = v) ∧
      caudaInversa β (fun i => if i = 1 then 1 else 0) 0 < 0 := by
  have hne : (1 - β) ≠ 0 := by linarith
  refine ⟨fun v => ?_, ?_⟩
  · funext i
    fin_cases i
    · simp [caudaClassica, caudaInversa]
      field_simp
      ring
    · simp [caudaClassica, caudaInversa]
      field_simp
  · simp only [caudaInversa]
    simp
    apply div_neg_of_neg_of_pos <;> linarith

/-! ## 6. A simetria: quem diz a primeira letra -/

/-- [DEF] O complemento da palavra: toda letra invertida. -/
def complemento {n : ℕ} (x : Fin n → Bool) : Fin n → Bool := fun i => !x i

theorem complemento_involutivo {n : ℕ} : Function.Involutive (complemento (n := n)) := by
  intro x; funext i; simp [complemento]

/-- Nenhuma palavra de pelo menos uma letra é o próprio complemento. -/
theorem nenhuma_palavra_e_o_proprio_complemento {n : ℕ} (x : Fin (n + 1) → Bool) :
    complemento x ≠ x := by
  intro h
  have := congrFun h 0
  cases hx : x 0 <;> simp [complemento, hx] at this

/-- ★ PAREDE da regra simétrica: nenhuma regra que comuta com o complemento escolhe uma palavra de
um conjunto fechado pelo complemento (o par de Nomes complementares do Qwen). Toda regra que
escolhe quebra a simetria: a quebra é uma convenção. -/
theorem nenhuma_regra_simetrica_escolhe {n : ℕ} (R : Set (Fin (n + 1) → Bool) → (Fin (n + 1) → Bool))
    (hR : ∀ S, R (complemento '' S) = complemento (R S)) (S : Set (Fin (n + 1) → Bool))
    (hS : complemento '' S = S) : False := by
  have := hR S
  rw [hS] at this
  exact nenhuma_palavra_e_o_proprio_complemento (R S) this.symm

/-- ★ A convenção quebra de graça: todo conjunto não vazio de palavras tem uma escolha (a primeira
na ordem das palavras), sem custo de leitura do Nome. -/
theorem a_convencao_escolhe {n : ℕ} (S : Finset (Fin n → Bool)) (hS : S.Nonempty) :
    ∃ x ∈ S, ∀ y ∈ S, toLex x ≤ toLex y :=
  Finset.exists_min_image S (fun x => toLex x) hS

/-- ★★ O cego é exato: toda lei (peso) invariante pelo complemento tem marginal exatamente metade em
cada letra — a massa das palavras com a letra `i` verdadeira é a das palavras com ela falsa. A
coordenada `μᵢ = ln((1 − pᵢ)/pᵢ)` é zero, não `½ ± e^{−1/β}`. -/
theorem a_marginal_simetrica_e_metade {n : ℕ} (P : (Fin n → Bool) → ℝ)
    (hP : ∀ x, P (complemento x) = P x) (i : Fin n) :
    ∑ x, (if x i = true then P x else 0) = ∑ x, (if x i = false then P x else 0) := by
  let e : (Fin n → Bool) ≃ (Fin n → Bool) := complemento_involutivo.toPerm _
  rw [← e.sum_comp]
  apply Finset.sum_congr rfl
  intro x _
  simp only [e, Function.Involutive.coe_toPerm, complemento, hP]
  cases x i <;> simp

/-! ## 7. A decomposição em pares -/

/-- [DEF] As cláusulas internas do bloco `c` (rótulo de bloco `b`): as que só falam de letras do
bloco. -/
def internas {n : ℕ} (b : Fin n → ℕ) (c : ℕ) (φ : CNF n) : CNF n :=
  φ.filter fun C => C.all fun l => decide (b l.var = c)

/-- [DEF] As quatro cláusulas cruzadas em duas letras `i` e `j`. -/
def cruzadas {n : ℕ} (i j : Fin n) : CNF n :=
  [[⟨i, true⟩, ⟨j, true⟩], [⟨i, true⟩, ⟨j, false⟩], [⟨i, false⟩, ⟨j, true⟩], [⟨i, false⟩, ⟨j, false⟩]]

/-- ★ PAREDE da decomposição em blocos: se as letras `i` e `j` estão em blocos diferentes, as
quatro cláusulas cruzadas não deixam cláusula interna em bloco nenhum (todo bloco «diz sim»), e a
fórmula não tem Nome. A informação mora nas cláusulas que cruzam: juntar é onde está a fórmula. -/
theorem os_blocos_dizem_sim_e_a_formula_nao_tem_nome {n : ℕ} (b : Fin n → ℕ) (i j : Fin n)
    (hij : b i ≠ b j) : (∀ c, internas b c (cruzadas i j) = []) ∧ ¬ SAT (cruzadas i j) := by
  refine ⟨fun c => ?_, ?_⟩
  · by_cases hi : b i = c
    · have hj : b j ≠ c := fun h => hij (hi.trans h.symm)
      simp [internas, cruzadas, hj]
    · simp [internas, cruzadas, hi]
  · rintro ⟨x, hx⟩
    have h1 := hx [⟨i, true⟩, ⟨j, true⟩] (by simp [cruzadas])
    have h2 := hx [⟨i, true⟩, ⟨j, false⟩] (by simp [cruzadas])
    have h3 := hx [⟨i, false⟩, ⟨j, true⟩] (by simp [cruzadas])
    have h4 := hx [⟨i, false⟩, ⟨j, false⟩] (by simp [cruzadas])
    cases hxi : x i <;> cases hxj : x j <;>
      simp_all [satisfeita, TGLExt.TraducaoTuring.Literal.vale]

/-! ## 8. O tempo imaginário: o tempo é polinomial, o preço está na amplitude -/

/-- [DEF] O peso do tempo imaginário `e^{−τ H}` com `H` = custo da fórmula. -/
noncomputable def pesoImaginario {n : ℕ} (φ : CNF n) (τ : ℝ) (x : Fin n → Bool) : ℝ :=
  Real.exp (-(τ * custoCNF φ x))

/-- Nos Nomes o peso é `1`; fora deles, no máximo `e^{−τ}` (a lacuna do custo é `1`). -/
theorem peso_fora_do_nome {n : ℕ} (φ : CNF n) (τ : ℝ) (hτ : 0 ≤ τ) (x : Fin n → Bool)
    (hx : custoCNF φ x ≠ 0) : pesoImaginario φ τ x ≤ Real.exp (-τ) := by
  unfold pesoImaginario
  apply Real.exp_le_exp.mpr
  have : (1 : ℝ) ≤ custoCNF φ x := by exact_mod_cast Nat.one_le_iff_ne_zero.mpr hx
  nlinarith

theorem peso_no_nome {n : ℕ} (φ : CNF n) (τ : ℝ) (x : Fin n → Bool) (hx : custoCNF φ x = 0) :
    pesoImaginario φ τ x = 1 := by
  simp [pesoImaginario, hx]

/-- ★ O tempo imaginário seleciona em `τ = n·ln 2`: com um Nome e `τ ≥ n·ln 2`, a massa fora dos
Nomes não passa da massa nos Nomes (fração do Nome ≥ ½). -/
theorem o_tempo_imaginario_seleciona {n : ℕ} (φ : CNF n) (τ : ℝ) (hτ : (n : ℝ) * Real.log 2 ≤ τ)
    (hsat : ∃ x, custoCNF φ x = 0) :
    ∑ x ∈ Finset.univ.filter (fun x => custoCNF φ x ≠ 0), pesoImaginario φ τ x ≤
      ∑ x ∈ Finset.univ.filter (fun x => custoCNF φ x = 0), pesoImaginario φ τ x := by
  have hτ0 : 0 ≤ τ := le_trans (by positivity) hτ
  have hN : (1 : ℝ) ≤ ∑ x ∈ Finset.univ.filter (fun x => custoCNF φ x = 0), pesoImaginario φ τ x := by
    obtain ⟨x0, hx0⟩ := hsat
    rw [Finset.sum_congr rfl (fun x hx => peso_no_nome φ τ x (Finset.mem_filter.mp hx).2)]
    simp only [Finset.sum_const, nsmul_eq_mul, mul_one]
    exact_mod_cast Finset.card_pos.mpr ⟨x0, by simp [hx0]⟩
  have hF : ∑ x ∈ Finset.univ.filter (fun x => custoCNF φ x ≠ 0), pesoImaginario φ τ x ≤
      (2 ^ n : ℝ) * Real.exp (-τ) := by
    calc _ ≤ ∑ x ∈ Finset.univ.filter (fun x => custoCNF φ x ≠ 0), Real.exp (-τ) :=
          Finset.sum_le_sum fun x hx => peso_fora_do_nome φ τ hτ0 x (Finset.mem_filter.mp hx).2
      _ = ((Finset.univ.filter (fun x => custoCNF φ x ≠ 0)).card : ℝ) * Real.exp (-τ) := by
          rw [Finset.sum_const, nsmul_eq_mul]
      _ ≤ (2 ^ n : ℝ) * Real.exp (-τ) := by
          apply mul_le_mul_of_nonneg_right _ (Real.exp_pos _).le
          have := Finset.card_filter_le (Finset.univ : Finset (Fin n → Bool)) (fun x => custoCNF φ x ≠ 0)
          simp only [Finset.card_univ, Fintype.card_fun, Fintype.card_bool, Fintype.card_fin] at this
          exact_mod_cast this
  have h2 : (2 ^ n : ℝ) * Real.exp (-τ) ≤ 1 := by
    have : Real.exp (-τ) ≤ ((2 : ℝ) ^ n)⁻¹ := by
      rw [← Real.exp_log (by positivity : (0 : ℝ) < 2 ^ n), Real.log_pow, ← Real.exp_neg]
      exact Real.exp_le_exp.mpr (by linarith)
    calc (2 ^ n : ℝ) * Real.exp (-τ) ≤ 2 ^ n * ((2 : ℝ) ^ n)⁻¹ :=
          mul_le_mul_of_nonneg_left this (by positivity)
      _ = 1 := mul_inv_cancel₀ (by positivity)
  linarith

/-- ★★ PAREDE da pós-seleção: se a massa fora dos Nomes não passa da massa nos Nomes (o tempo
imaginário já selecionou) e todo peso está em `[0, 1]`, a aceitação `(Σ peso)/2ⁿ` da pós-seleção a
partir da palavra uniforme é no máximo `2·#Nomes/2ⁿ`: com Nome único, `2^{1−n}` — o esperado de
tentativas é pelo menos `2^{n−1}`. -/
theorem a_pos_selecao_paga_a_amplitude {n : ℕ} (φ : CNF n) (q : (Fin n → Bool) → ℝ)
    (hq1 : ∀ x, custoCNF φ x = 0 → q x = 1)
    (hsel : ∑ x ∈ Finset.univ.filter (fun x => custoCNF φ x ≠ 0), q x ≤
      ∑ x ∈ Finset.univ.filter (fun x => custoCNF φ x = 0), q x) :
    (∑ x, q x) / 2 ^ n ≤
      2 * ((Finset.univ.filter (fun x => custoCNF φ x = 0)).card : ℝ) / 2 ^ n := by
  have hN : ∑ x ∈ Finset.univ.filter (fun x => custoCNF φ x = 0), q x =
      ((Finset.univ.filter (fun x => custoCNF φ x = 0)).card : ℝ) := by
    rw [Finset.sum_congr rfl (fun x hx => hq1 x (Finset.mem_filter.mp hx).2)]
    simp
  have hsplit := Finset.sum_filter_add_sum_filter_not (Finset.univ : Finset (Fin n → Bool))
    (fun x => custoCNF φ x = 0) q
  apply div_le_div_of_nonneg_right _ (by positivity)
  rw [← hsplit]
  linarith

/-- A sobreposição da palavra uniforme com um Nome: amplitude `2^{−n/2}`, probabilidade `2^{−n}`. -/
theorem a_sobreposicao_com_o_nome (n : ℕ) :
    (1 / Real.sqrt (2 ^ n)) ^ 2 = ((2 : ℝ) ^ n)⁻¹ := by
  rw [div_pow, Real.sq_sqrt (by positivity)]
  simp

/-! ## 9. O polinômio que falta -/

/-- ★★ O polinômio que o Qwen procura é a fronteira: uma TM2 de tempo polinomial que escreve uma
ordem fiel só com a fórmula existe se e só se `AFronteira` (a conferência dos cortes já está selada
sem condição). -/
theorem o_polinomio_que_falta_e_a_fronteira : OrdemFielNaFita ↔ AFronteira :=
  TGLExt.AConferenciaIncremental.a_ordem_fiel_na_fita_e_a_fronteira_sem_condicao

/-- ★ Quem confirma a primeira letra é a decisão: escrever um Nome na fita é a fronteira (a
autorredução: com o decisor, cada letra escolhida por convenção é conferida). -/
theorem quem_confirma_a_primeira_letra_e_a_decisao : NomeNaFita ↔ AFronteira :=
  TGLExt.AOrdemFielNaFita.o_nome_na_fita_e_a_fronteira

#print axioms a_conferencia_do_qwen_sempre_passa
#print axioms o_transporte_do_script_devolve_a_primeira
#print axioms os_nomes_do_teste_um
#print axioms os_nomes_do_teste_dois
#print axioms dizer_a_ordem_e_dizer_o_nome
#print axioms a_ordem_do_qwen_e_fiel
#print axioms o_nome_das_unitarias
#print axioms um_nome_em_dois_a_n
#print axioms o_transporte_global_paga_tudo
#print axioms o_transporte_local_e_polinomial
#print axioms o_transporte_local_para_fora_do_nome
#print axioms o_alcance_e_fixo
#print axioms o_beta_adaptativo_e_um_so_passo
#print axioms a_compressao_em_k_passos
#print axioms o_inverso_da_cauda
#print axioms a_cauda_abaixo_de_dois_a_menos_n
#print axioms o_inverso_da_cauda_nao_e_positivo
#print axioms nenhuma_regra_simetrica_escolhe
#print axioms a_convencao_escolhe
#print axioms a_marginal_simetrica_e_metade
#print axioms os_blocos_dizem_sim_e_a_formula_nao_tem_nome
#print axioms o_tempo_imaginario_seleciona
#print axioms a_pos_selecao_paga_a_amplitude
#print axioms a_sobreposicao_com_o_nome
#print axioms o_polinomio_que_falta_e_a_fronteira
#print axioms quem_confirma_a_primeira_letra_e_a_decisao

end TGLExt.OPolinomioNaFitaDoQwen
