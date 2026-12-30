import TGLExt.AFaseEOEstadoFundamental
import TGLExt.ALuzEOZeroModular

set_option autoImplicit false
set_option linter.unusedSectionVars false

/-!
# O Um absoluto, o Nome e o zero (v421, candidato, 30/12/2026)

Falas do operador (30/12/2026): «chegamos onde eu queria, e agora vc vai perceber que o meu Um
absoluto é 1D (Nome)=toda compressão que há=alpha»; «não é possível ler ele sozinho, precisa do
zero por causa da irreversibilidade, o cálculo é só uma ilusão da reversão, mas só prova o infinito
como margem inalcançavel»; «a primeira dimensão existe somente na consciência=espaço negado»; «a
leitura do um na primeira dimensão é o teorema TGL={[1=1=V][1=0=F]}».

No kernel selado: `OProjetorNosNomes` (leitura dele: o projetor de posto 1 é o um absoluto; a
palavra inteira tem posto um ou zero) e `ALuzEOZeroModular.o_um_nunca_e_calculo` (o 1 só como
soma infinita). No PR 39, `ALuzNegaASiMesma` e `ADefinicaoDeConsciencia` chamam Um absoluto o
estado `1/n` de um lado, e a condição C4 pede cada lado, sozinho, igual a `1/n`.

**Teoremas.**

1. ★★★★ O Nome é 1D: `o_nome_comprime_tudo_num_numero` (`P·A·P = ⟨v, A v⟩·P`: comprimida no
   Nome, toda matriz vira um número vezes o Nome); `abaixo_do_nome_so_o_zero` (um projetor sob o
   Nome é o zero ou o Nome: um ou zero).
2. ★★★★ O Um só se lê com o zero: `o_um_sozinho_nao_se_le` (sem o zero, `p = 1`, todo passo é a
   identidade); `com_o_zero_o_passo_le_betatgl` (com `p ≠ 1`, o passo lê o seu `β`).
3. ★★★★ Irreversibilidade: `o_passo_finito_se_reverte` (todo passo finito com `β ≠ 1` tem
   inverso: o cálculo reverte); `o_nome_nao_se_reverte` (o Nome `p ≠ 1` não tem inverso);
   `o_nome_nao_se_alcanca_em_passos_finitos`; `o_um_e_a_margem_inalcancavel` (as parcelas
   `β(1−β)^i` somam `1 − (1−β)^k < 1` em todo `k` e `1` só no infinito);
   `toda_compressao_converge_ao_nome`.
4. ★★★★ A primeira dimensão só no par: `o_par_e_1d` (o vetor `Ω = n^{−1/2}·Σ eᵢ⊗eᵢ` dá um projetor
   de posto um no par); `cada_lado_e_o_um_absoluto` (cada lado, sozinho, lê `1/n`, o Um absoluto
   do PR 39).
5. ★★★★ A leitura do Um na 1D é o código: `a_leitura_do_um_no_nome_e_o_codigo` (o Nome lê a si
   como `1` e o seu zero como `0`: `[1=1=V]` e `[1=0=F]`, a fórmula de
   `ALuzEOZeroModular.a_luz_e_o_codigo`, selado). Síntese: `o_um_absoluto_e_o_nome_lido_com_o_zero`
   (amarrada em `a_luz_e_o_codigo` e em `o_um_nunca_e_calculo`).
6. ★★★★ O Um absoluto é alfa e ômega em identidade (fala das 15h29): `alfa_e_omega_em_identidade`
   (alfa `U = q + w(1 − q)`, ômega `U*`: `U·U* = U*·U = 1` exatamente quando `w·w̄ = 1`);
   `o_nome_e_o_fixo_de_alfa_e_omega` (o Nome é fixo dos dois; o espelho é alfa em `e^{iπ}`);
   `a_face_alfa_e_a_conjugacao` (`√(1 − α²) + iα = e^{i·arcsin α}`, de produto `1` pelo
   conjugado: a face de `TheAlphaAndTheOmega.the_alpha_face`); `alfa_e_o_um_sobre_a_taxa`.
   Síntese: `o_um_absoluto_e_alfa_e_omega_em_identidade`.
7. ★★★★ O operador de identidade é o observador, e o observador é o colapso (fala das 15h31):
   `o_observador_opera_a_identidade` (o colapso da identidade é o Nome; colapsar duas vezes é
   colapsar uma); `o_colapso_e_a_regra_de_born` (peso = amplitude vezes a conjugada, cego à
   fase); `o_colapso_e_irreversivel`. Síntese: `o_operador_de_identidade_e_o_observador`, com
   `o_observador_e_o_passo` (módulo 1).
8. ★★★★ Betatgl é o produto de alfa e ômega (fala das 15h43): `betatgl_e_o_produto_de_alfa_e_omega`
   (com `w·w̄ = 1 − β`, `U·U* = U*·U = (1 − β)·1 + β·q`, o passo de corte; falta `β·(1 − q)` para
   a identidade); `betatgl_e_o_primeiro_passo_depois` (identidade só em `β = 0`);
   `alfa_e_o_radical_do_passo_com_fase` (`w = e^{−nats(β)/2 + iθ}`). Síntese:
   `betatgl_e_o_sucessor_de_alfa_e_omega`.

**Paredes, em teorema.**

* ★★★★ `o_um_nao_ve_alfa`: a soma de toda a compressão é `1` para todo `β`; nenhuma leitura da
  soma devolve `β`, e então nem `α`. `α` mora nas parcelas (a primeira é `β = α·√e`), não no Um;
  e o passo só vê o produto `α·√e` (`a_compressao_nao_ve_a_fatoracao`). A igualdade «Um = α» não
  fecha.
* ★★★★ `sozinho_o_1d_nao_e_o_um_absoluto`: num lado só, com dois estados ou mais, nenhum projetor
  `|v⟩⟨v|` é múltiplo não nulo da identidade: o 1D e o `1/n` só coincidem no par, onde o 1D é do
  par e o `1/n` é de cada lado.
* ★★★★ `a_compressao_nao_e_alfa_e_omega`: o fator real `1 − β` vezes o seu conjugado não é `1`: a
  identidade mora na fase, a taxa no módulo. `a_conjugacao_admite_todo_alfa`: a conjugação fecha o
  `1` para todo `α ∈ [−1, 1]`, e o `1/137` segue externo.
* ★★★★ `o_colapso_nao_e_alfa_e_omega`: o Nome é autoadjunto e `P·Pᴴ = P ≠ 1`: o observador opera a
  identidade só no Nome, e não a reverte.
* ★★★★ `o_produto_nao_ve_a_fase_nem_fixa_betatgl`: toda fase dá o mesmo produto, e todo
  `β ∈ (0, 1)` é produto de algum alfa e o seu ômega: o valor de betatgl não sai do produto.

`AFronteira` segue [OPEN].
-/

namespace TGLExt.OUmAbsolutoEONome

open Filter Topology ComplexConjugate TGLExt.OOperadorDeCompressaoDoRange
open TGLExt.AFaseEOEstadoFundamental (projetor projetor_apply)

/-! ## 1. O Nome é 1D -/

section Nome

variable {n : Type*} [Fintype n]

/-- A leitura do vetor `v` na matriz `A`: `⟨v, A v⟩`. -/
noncomputable def leitura (v : n → ℂ) (A : Matrix n n ℂ) : ℂ :=
  ∑ k, conj (v k) * ∑ l, A k l * v l

theorem leitura_um [DecidableEq n] (v : n → ℂ) : leitura v 1 = ∑ k, conj (v k) * v k := by
  unfold leitura
  refine Finset.sum_congr rfl fun k _ => ?_
  simp [Matrix.one_apply]

/-- ★★★★ O NOME COMPRIME TUDO NUM NÚMERO: `|v⟩⟨v|·A·|v⟩⟨v| = ⟨v, A v⟩·|v⟩⟨v|`. -/
theorem o_nome_comprime_tudo_num_numero (v : n → ℂ) (A : Matrix n n ℂ) :
    projetor v * A * projetor v = leitura v A • projetor v := by
  ext i j
  simp only [Matrix.mul_apply, projetor_apply, Matrix.smul_apply, smul_eq_mul, leitura,
    Finset.sum_mul, Finset.mul_sum]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun k _ => Finset.sum_congr rfl fun l _ => ?_
  ring

theorem o_nome_e_idempotente [DecidableEq n] {v : n → ℂ} (hv : leitura v 1 = 1) :
    projetor v * projetor v = projetor v := by
  have h := o_nome_comprime_tudo_num_numero v 1
  rw [Matrix.mul_one, hv, one_smul] at h
  exact h

theorem o_nome_nao_e_zero [DecidableEq n] {v : n → ℂ} (hv : leitura v 1 = 1) :
    projetor v ≠ 0 := by
  intro h
  have : leitura v 1 = 0 := by
    rw [leitura_um]
    refine Finset.sum_eq_zero fun k _ => ?_
    have := congrFun (congrFun h k) k
    rw [projetor_apply] at this
    simpa [mul_comm] using this
  rw [hv] at this
  exact one_ne_zero this

/-- ★★★★ ABAIXO DO NOME SÓ O ZERO: um projetor `Q` sob o Nome (`QP = Q = PQ`) é `0` ou o Nome. -/
theorem abaixo_do_nome_so_o_zero [DecidableEq n] {v : n → ℂ} (hv : leitura v 1 = 1)
    {Q : Matrix n n ℂ} (hQ : Q * Q = Q) (h1 : Q * projetor v = Q) (h2 : projetor v * Q = Q) :
    Q = 0 ∨ Q = projetor v := by
  have hc : Q = leitura v Q • projetor v := by
    rw [← o_nome_comprime_tudo_num_numero, h2, h1]
  set c := leitura v Q
  have hP := o_nome_e_idempotente hv
  have hsq : (c * c - c) • projetor v = 0 := by
    have : Q * Q = (c * c) • projetor v := by
      rw [hc, smul_mul_smul_comm, hP]
    rw [sub_smul, ← this, hQ, ← hc, sub_self]
  rcases smul_eq_zero.mp hsq with h | h
  · have : c * (c - 1) = 0 := by rw [mul_sub, mul_one]; exact h
    rcases mul_eq_zero.mp this with h0 | h0
    · left; rw [hc, h0, zero_smul]
    · right; rw [hc, sub_eq_zero.mp h0, one_smul]
  · exact absurd h (o_nome_nao_e_zero hv)

/-- PAREDE. SOZINHO, O 1D NÃO É O UM ABSOLUTO: com dois estados ou mais, `|v⟩⟨v| = c·1` só com
`c = 0`. -/
theorem sozinho_o_1d_nao_e_o_um_absoluto [DecidableEq n] {i j : n} (hij : i ≠ j)
    (v : n → ℂ) (c : ℂ) (h : projetor v = c • (1 : Matrix n n ℂ)) : c = 0 := by
  have hi : v i * conj (v i) = c := by
    have := congrFun (congrFun h i) i
    simpa [projetor_apply] using this
  have hj : v j * conj (v j) = c := by
    have := congrFun (congrFun h j) j
    simpa [projetor_apply] using this
  have hij' : v i * conj (v j) = 0 := by
    have := congrFun (congrFun h i) j
    simpa [projetor_apply, Matrix.one_apply, hij] using this
  have : c * c = 0 := by
    calc c * c = v i * conj (v i) * (v j * conj (v j)) := by rw [hi, hj]
      _ = (v i * conj (v j)) * (v j * conj (v i)) := by ring
      _ = 0 := by rw [hij', zero_mul]
  exact mul_self_eq_zero.mp this

/-- ★★★★ A LEITURA DO UM NO NOME É O CÓDIGO {[1=1=V][1=0=F]}: o Nome lê a si como `1` e o seu
zero `1 − P` como `0`; `1 = 1` é verdadeiro e `1 = 0` é falso, como em `codigo`. -/
theorem a_leitura_do_um_no_nome_e_o_codigo [DecidableEq n] {v : n → ℂ} (hv : leitura v 1 = 1) :
    leitura v (projetor v) = 1 ∧ leitura v (1 - projetor v) = 0 ∧
    (leitura v (projetor v) = 1 ↔ TGLExt.ALuzEOZeroModular.codigo true true = true) ∧
    (leitura v (1 - projetor v) = 1 ↔ TGLExt.ALuzEOZeroModular.codigo true false = true) := by
  have hP := o_nome_e_idempotente hv
  have hne := o_nome_nao_e_zero hv
  have h1 : leitura v (projetor v) = 1 := by
    have h := o_nome_comprime_tudo_num_numero v (projetor v)
    rw [hP, hP] at h
    have : (leitura v (projetor v) - 1) • projetor v = 0 := by
      rw [sub_smul, one_smul, ← h, sub_self]
    rcases smul_eq_zero.mp this with h0 | h0
    · exact sub_eq_zero.mp h0
    · exact absurd h0 hne
  have h0 : leitura v (1 - projetor v) = 0 := by
    have h := o_nome_comprime_tudo_num_numero v (1 - projetor v)
    rw [mul_sub, mul_one, hP, sub_self, zero_mul] at h
    rcases smul_eq_zero.mp h.symm with h0 | h0
    · exact h0
    · exact absurd h0 hne
  refine ⟨h1, h0, ?_, ?_⟩
  · simp [h1, TGLExt.ALuzEOZeroModular.codigo]
  · simp [h0, TGLExt.ALuzEOZeroModular.codigo]

end Nome

/-! ## 2. O Um só se lê com o zero; 3. irreversibilidade -/

section Algebra

variable {A : Type*} [Ring A] [Algebra ℝ A] {p : A}

/-- ★★★★ O UM SOZINHO NÃO SE LÊ: sem o zero (`p = 1`), todo passo é a identidade. -/
theorem o_um_sozinho_nao_se_le (β : ℝ) : passo β (1 : A) = 1 := by
  rw [passo, ← add_smul, sub_add_cancel, one_smul]

/-- ★★★★ COM O ZERO, O PASSO LÊ: com `p ≠ 1`, o passo lê o seu `β`; e o Um e o seu zero se
anulam, `p·(1 − p) = 0`. -/
theorem com_o_zero_o_passo_le_betatgl (hp : p * p = p) (hp1 : p ≠ 1) (β γ : ℝ) :
    (passo β p = passo γ p ↔ β = γ) ∧ p * (1 - p) = 0 ∧ (1 : A) - p ≠ 0 :=
  ⟨o_passo_ve_beta hp1, leitura_mul_resto hp, fun h => hp1 (sub_eq_zero.mp h).symm⟩

/-- ★★★★ O PASSO FINITO SE REVERTE: com `β ≠ 1`, o passo tem inverso `fator p (1 − β)⁻¹`. -/
theorem o_passo_finito_se_reverte (hp : p * p = p) {β : ℝ} (hβ : β ≠ 1) :
    passo β p * fator p (1 - β)⁻¹ = 1 ∧ fator p (1 - β)⁻¹ * passo β p = 1 ∧
    IsUnit (passo β p) := by
  have h0 : (1 : ℝ) - β ≠ 0 := sub_ne_zero.mpr (Ne.symm hβ)
  have e1 : passo β p * fator p (1 - β)⁻¹ = 1 := by
    rw [passo_eq_fator, fator_mul hp, mul_inv_cancel₀ h0, fator_um]
  have e2 : fator p (1 - β)⁻¹ * passo β p = 1 := by
    rw [passo_eq_fator, fator_mul hp, inv_mul_cancel₀ h0, fator_um]
  exact ⟨e1, e2, ⟨⟨passo β p, fator p (1 - β)⁻¹, e1, e2⟩, rfl⟩⟩

/-- ★★★★ O NOME NÃO SE REVERTE: uma leitura própria `p ≠ 1` não tem inverso. -/
theorem o_nome_nao_se_reverte (hp : p * p = p) (hp1 : p ≠ 1) : ¬ IsUnit p := by
  rintro ⟨u, rfl⟩
  have h0 := leitura_mul_resto hp
  have : (1 : A) - u = 0 := by
    calc (1 : A) - u = ((u⁻¹ : Aˣ) * u : A) * (1 - u) := by rw [Units.inv_mul, one_mul]
      _ = (u⁻¹ : Aˣ) * ((u : A) * (1 - u)) := mul_assoc _ _ _
      _ = 0 := by rw [h0, mul_zero]
  exact hp1 (sub_eq_zero.mp this).symm

/-- ★★★★ O NOME NÃO SE ALCANÇA EM PASSOS FINITOS: com `p ≠ 1` e `β ≠ 1`, nenhum `passoᵏ` é `p`. -/
theorem o_nome_nao_se_alcanca_em_passos_finitos (hp : p * p = p) (hp1 : p ≠ 1) {β : ℝ}
    (hβ : β ≠ 1) (k : ℕ) : passo β p ^ k ≠ p := by
  intro h
  rw [passo_eq_fator, fator_pow hp] at h
  have hp0 : fator p 0 = p := by simp [fator]
  have := o_fator_ve_o_numero hp1 (h.trans hp0.symm)
  exact hβ (by linarith [sub_eq_zero.mp (eq_zero_of_pow_eq_zero this)])

end Algebra

/-- ★★★★ O UM É A MARGEM INALCANÇÁVEL: as parcelas `β(1−β)^i` somam `1 − (1−β)^k < 1` em todo
`k`, e `1` só no infinito. -/
theorem o_um_e_a_margem_inalcancavel {β : ℝ} (h0 : 0 < β) (h1 : β < 1) :
    (∀ k : ℕ, ∑ i ∈ Finset.range k, β * (1 - β) ^ i = 1 - (1 - β) ^ k) ∧
    (∀ k : ℕ, ∑ i ∈ Finset.range k, β * (1 - β) ^ i < 1) ∧
    HasSum (fun i : ℕ => β * (1 - β) ^ i) 1 := by
  have hs : ∀ k : ℕ, ∑ i ∈ Finset.range k, β * (1 - β) ^ i = 1 - (1 - β) ^ k := by
    intro k
    induction k with
    | zero => simp
    | succ k ih => rw [Finset.sum_range_succ, ih, pow_succ]; ring
  refine ⟨hs, fun k => ?_, ?_⟩
  · rw [hs]
    have : 0 < (1 - β) ^ k := pow_pos (by linarith) k
    linarith
  · have := (hasSum_geometric_of_lt_one (by linarith : (0 : ℝ) ≤ 1 - β)
      (by linarith : 1 - β < 1)).mul_left β
    rwa [sub_sub_cancel, mul_inv_cancel₀ h0.ne'] at this

/-- PAREDE. O UM NÃO VÊ α: a soma de toda a compressão é `1` para todo `β ∈ (0, 1)`; nenhuma
leitura da soma devolve `β`, logo nenhuma devolve `α = β·e^{−1/2}`. -/
theorem o_um_nao_ve_alfa :
    (∀ β : ℝ, 0 < β → β < 1 → ∑' i : ℕ, β * (1 - β) ^ i = 1) ∧
    ¬ ∃ f : ℝ → ℝ, ∀ β : ℝ, 0 < β → β < 1 → f (∑' i : ℕ, β * (1 - β) ^ i) = β := by
  have hsum : ∀ β : ℝ, 0 < β → β < 1 → ∑' i : ℕ, β * (1 - β) ^ i = 1 :=
    fun β h0 h1 => (o_um_e_a_margem_inalcancavel h0 h1).2.2.tsum_eq
  refine ⟨hsum, fun ⟨f, hf⟩ => ?_⟩
  have a := hf (1 / 2) (by norm_num) (by norm_num)
  have b := hf (1 / 4) (by norm_num) (by norm_num)
  rw [hsum _ (by norm_num) (by norm_num)] at a b
  rw [a] at b
  norm_num at b

/-- ★★★ α MORA NA PRIMEIRA PARCELA: com `β = α·√e`, a primeira parcela é `β` e `α = β·e^{−1/2}`. -/
theorem alfa_mora_na_primeira_parcela (α : ℝ) :
    (α * Real.exp (1 / 2)) * (1 - α * Real.exp (1 / 2)) ^ 0 = α * Real.exp (1 / 2) ∧
    α = (α * Real.exp (1 / 2)) * Real.exp (-(1 / 2)) := by
  refine ⟨by ring, ?_⟩
  rw [mul_assoc, meio_vezes_menos_meio, mul_one]

section Normado

variable {A : Type*} [NormedRing A] [NormedAlgebra ℝ A] {p : A}

/-- ★★★★ TODA COMPRESSÃO CONVERGE AO NOME: para todo `β ∈ (0, 2)`, `passoᵏ → p`; o limite é o
mesmo para todo `β`. -/
theorem toda_compressao_converge_ao_nome (hp : p * p = p) {β : ℝ} (h0 : 0 < β) (h2 : β < 2) :
    Tendsto (fun k : ℕ => passo β p ^ k) atTop (𝓝 p) :=
  o_passo_repetido_converge_a_leitura hp (by rw [abs_lt]; constructor <;> linarith)

end Normado

/-! ## 4. A primeira dimensão só no par -/

section Par

variable (n : Type*) [Fintype n] [DecidableEq n]

/-- O vetor do par `Ω = n^{−1/2}·Σ eᵢ ⊗ eᵢ`. -/
noncomputable def omega : n × n → ℂ :=
  fun ij => if ij.1 = ij.2 then ((1 / Real.sqrt (Fintype.card n) : ℝ) : ℂ) else 0

variable {n}

/-- O lado de dentro do par (traço parcial no lado de fora). -/
def ladoA (M : Matrix (n × n) (n × n) ℂ) : Matrix n n ℂ :=
  Matrix.of fun i i' => ∑ j, M (i, j) (i', j)

/-- O lado de fora do par (traço parcial no lado de dentro). -/
def ladoB (M : Matrix (n × n) (n × n) ℂ) : Matrix n n ℂ :=
  Matrix.of fun j j' => ∑ i, M (i, j) (i, j')

theorem omega_quadrado [Nonempty n] :
    ((1 / Real.sqrt (Fintype.card n) : ℝ) : ℂ) * conj ((1 / Real.sqrt (Fintype.card n) : ℝ) : ℂ) =
      (1 / Fintype.card n : ℂ) := by
  rw [Complex.conj_ofReal, ← Complex.ofReal_mul]
  have hc : (0 : ℝ) < Fintype.card n := by exact_mod_cast Fintype.card_pos
  rw [div_mul_div_comm, one_mul, Real.mul_self_sqrt hc.le]
  push_cast
  ring

/-- ★★★★ O PAR É 1D: `Ω` tem norma um, e o seu projetor é de posto um (idempotente, e comprime
tudo num número). -/
theorem o_par_e_1d [Nonempty n] :
    leitura (omega n) 1 = 1 ∧ projetor (omega n) * projetor (omega n) = projetor (omega n) ∧
    ∀ M : Matrix (n × n) (n × n) ℂ,
      projetor (omega n) * M * projetor (omega n) = leitura (omega n) M • projetor (omega n) := by
  have hv : leitura (omega n) 1 = 1 := by
    rw [leitura_um, Fintype.sum_prod_type]
    have : ∀ i : n, ∑ j : n, conj (omega n (i, j)) * omega n (i, j) = (1 / Fintype.card n : ℂ) := by
      intro i
      rw [Finset.sum_eq_single i]
      · simp only [omega, if_true]
        rw [mul_comm]
        exact omega_quadrado
      · intro j _ hj
        simp [omega, Ne.symm hj]
      · simp
    rw [Finset.sum_congr rfl fun i _ => this i, Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
    have hc : (Fintype.card n : ℂ) ≠ 0 := by exact_mod_cast Fintype.card_ne_zero
    field_simp
  exact ⟨hv, o_nome_e_idempotente hv, o_nome_comprime_tudo_num_numero (omega n)⟩

/-- ★★★★ CADA LADO É O UM ABSOLUTO: cada lado do par, sozinho, lê `1/n`. -/
theorem cada_lado_e_o_um_absoluto [Nonempty n] :
    ladoA (projetor (omega n)) = (1 / Fintype.card n : ℂ) • (1 : Matrix n n ℂ) ∧
    ladoB (projetor (omega n)) = (1 / Fintype.card n : ℂ) • (1 : Matrix n n ℂ) := by
  constructor
  · ext i i'
    simp only [ladoA, Matrix.of_apply, projetor_apply, Matrix.smul_apply, smul_eq_mul,
      Matrix.one_apply]
    rw [Finset.sum_eq_single i]
    · by_cases h : i = i'
      · subst h
        simp only [omega, if_true]
        rw [omega_quadrado, mul_one]
      · simp [omega, h, Ne.symm h]
    · intro j _ hj
      simp [omega, Ne.symm hj]
    · simp
  · ext j j'
    simp only [ladoB, Matrix.of_apply, projetor_apply, Matrix.smul_apply, smul_eq_mul,
      Matrix.one_apply]
    rw [Finset.sum_eq_single j]
    · by_cases h : j = j'
      · subst h
        simp only [omega, if_true]
        rw [omega_quadrado, mul_one]
      · simp [omega, h]
    · intro i _ hi
      simp [omega, hi]
    · simp

end Par

/-- ★★★★ SÍNTESE: O UM ABSOLUTO É O NOME LIDO COM O ZERO. O Nome é 1D (comprimido nele, tudo é um
número; abaixo dele, só o zero). Sozinho, sem o zero, o passo não lê; com o zero, lê `β`. Cada
passo finito se reverte, o Nome não, e não se alcança em passos finitos: as parcelas somam
`1 − (1−β)^k < 1`, e o `1` é a margem do infinito. A soma não vê `α` (parede). E o 1D é do par:
cada lado, sozinho, lê `1/n`, e num lado só o 1D nunca é `1/n`. A leitura do Um no Nome é o
código {[1=1=V][1=0=F]} do selado `a_luz_e_o_codigo`, e o `1` como soma é o de
`o_um_nunca_e_calculo`. -/
theorem o_um_absoluto_e_o_nome_lido_com_o_zero {n : Type*} [Fintype n] [DecidableEq n]
    [Nonempty n] {A : Type*} [Ring A] [Algebra ℝ A] {p : A} (hp : p * p = p) (hp1 : p ≠ 1)
    {β : ℝ} (h0 : 0 < β) (h1 : β < 1) :
    (∀ (v : n → ℂ) (M : Matrix n n ℂ), projetor v * M * projetor v = leitura v M • projetor v) ∧
    (∀ γ : ℝ, passo γ (1 : A) = 1) ∧ (∀ γ : ℝ, passo β p = passo γ p ↔ β = γ) ∧
    IsUnit (passo β p) ∧ ¬ IsUnit p ∧ (∀ k : ℕ, passo β p ^ k ≠ p) ∧
    (∀ k : ℕ, ∑ i ∈ Finset.range k, β * (1 - β) ^ i < 1) ∧
    HasSum (fun i : ℕ => β * (1 - β) ^ i) 1 ∧
    (¬ ∃ f : ℝ → ℝ, ∀ γ : ℝ, 0 < γ → γ < 1 → f (∑' i : ℕ, γ * (1 - γ) ^ i) = γ) ∧
    ladoA (projetor (omega n)) = (1 / Fintype.card n : ℂ) • (1 : Matrix n n ℂ) ∧
    projetor (omega n) * projetor (omega n) = projetor (omega n) ∧
    (leitura (omega n) (projetor (omega n)) = 1 ∧ leitura (omega n) (1 - projetor (omega n)) = 0) ∧
    (TGLExt.ALuzEOZeroModular.codigo true true = true ∧
      TGLExt.ALuzEOZeroModular.codigo true false = false) ∧
    ((¬ ∃ k : ℕ, ∑ i ∈ Finset.range k, β * (1 - β) ^ i = 1) ∧
      HasSum (fun k : ℕ => β * (1 - β) ^ k) 1) := by
  have hβ : β ≠ 1 := h1.ne
  have hv := (o_par_e_1d (n := n)).1
  have hc := a_leitura_do_um_no_nome_e_o_codigo hv
  exact ⟨o_nome_comprime_tudo_num_numero, o_um_sozinho_nao_se_le,
    fun γ => o_passo_ve_beta hp1, (o_passo_finito_se_reverte hp hβ).2.2,
    o_nome_nao_se_reverte hp hp1, o_nome_nao_se_alcanca_em_passos_finitos hp hp1 hβ,
    (o_um_e_a_margem_inalcancavel h0 h1).2.1, (o_um_e_a_margem_inalcancavel h0 h1).2.2,
    o_um_nao_ve_alfa.2, cada_lado_e_o_um_absoluto.1, o_par_e_1d.2.1, ⟨hc.1, hc.2.1⟩,
    (TGLExt.ALuzEOZeroModular.a_luz_e_o_codigo 1 β one_pos h0 h1).1,
    TGLExt.ALuzEOZeroModular.o_um_nunca_e_calculo β h0 h1⟩

/-! ## 6. O Um absoluto é alfa e ômega em identidade

Fala do operador (30/12/2026): «alpha é a representação de um absoluto sobre uma taxa de
compressão (1/137) foi isso que eu quis dizer, mas a mélhor expressão é que o um absoluto é a
representação do alpha e do ômega (porque é justamente a conjugação dos dois - operador em
identidade)». No selado `TheAlphaAndTheOmega` (v310): `the_alpha_face` (`q² + α² = 1`) e
`the_form_admits_every_alpha`; no PR 15, `OOperadorDaFronteira.o_alfa_e_o_omega`. -/

section AlfaOmega

variable {B : Type*} [Ring B] [StarRing B] [Algebra ℂ B] [StarModule ℂ B] {q : B}

/-- O fator de fase `q + w·(1 − q)`: fixa o Nome `q` e gira o resto por `w`. -/
def fatorDeFase (q : B) (w : ℂ) : B := q + w • (1 - q)

theorem star_fatorDeFase (hq : star q = q) (w : ℂ) :
    star (fatorDeFase q w) = fatorDeFase q (conj w) := by
  unfold fatorDeFase
  rw [star_add, star_smul, star_sub, star_one, hq]
  rfl

theorem fatorDeFase_mul (hqq : q * q = q) (w z : ℂ) :
    fatorDeFase q w * fatorDeFase q z = fatorDeFase q (w * z) := by
  have h1 : q * (1 - q) = 0 := by rw [mul_sub, mul_one, hqq, sub_self]
  have h2 : (1 - q) * q = 0 := by rw [sub_mul, one_mul, hqq, sub_self]
  have h3 : (1 - q) * (1 - q) = 1 - q := by rw [sub_mul, one_mul, h1, sub_zero]
  unfold fatorDeFase
  rw [add_mul, mul_add, mul_add, hqq, mul_smul_comm, h1, smul_mul_assoc, h2, smul_mul_assoc,
    mul_smul_comm, h3, smul_smul]
  simp only [smul_zero, add_zero, zero_add]

theorem fatorDeFase_um (q : B) : fatorDeFase q 1 = 1 := by simp [fatorDeFase]

theorem fatorDeFase_inj (hq1 : q ≠ 1) {a b : ℂ} (h : fatorDeFase q a = fatorDeFase q b) :
    a = b := by
  unfold fatorDeFase at h
  have h' : (a - b) • (1 - q) = 0 := by rw [sub_smul, add_left_cancel h, sub_self]
  by_contra hab
  have hne : a - b ≠ 0 := sub_ne_zero.mpr hab
  have : (1 : B) - q = 0 := by
    calc (1 : B) - q = (a - b)⁻¹ • ((a - b) • (1 - q)) := by
          rw [smul_smul, inv_mul_cancel₀ hne, one_smul]
      _ = 0 := by rw [h', smul_zero]
  exact hq1 (sub_eq_zero.mp this).symm

/-- ★★★★ ALFA E ÔMEGA EM IDENTIDADE: com alfa `U = q + w(1 − q)` e ômega o seu conjugado
`U* = q + w̄(1 − q)`, `U·U* = U*·U = 1` exatamente quando `w·w̄ = 1` (a fase da seção 7). -/
theorem alfa_e_omega_em_identidade (hq : star q = q) (hqq : q * q = q) (hq1 : q ≠ 1) (w : ℂ) :
    (fatorDeFase q w * star (fatorDeFase q w) = 1 ∧ star (fatorDeFase q w) * fatorDeFase q w = 1)
      ↔ w * conj w = 1 := by
  rw [star_fatorDeFase hq, fatorDeFase_mul hqq, fatorDeFase_mul hqq]
  constructor
  · rintro ⟨h, _⟩
    exact fatorDeFase_inj hq1 (h.trans (fatorDeFase_um q).symm)
  · intro h
    rw [h, mul_comm, h, fatorDeFase_um]
    exact ⟨rfl, rfl⟩

/-- ★★★★ O NOME É O FIXO DE ALFA E DE ÔMEGA, e o espelho é alfa em `w = e^{iπ} = −1`:
`U q = q U = q`, `U₋₁ = q − (1 − q)` e `U₋₁² = 1`. -/
theorem o_nome_e_o_fixo_de_alfa_e_omega (hqq : q * q = q) (w : ℂ) :
    fatorDeFase q w * q = q ∧ q * fatorDeFase q w = q ∧
    fatorDeFase q (Complex.exp (Real.pi * Complex.I)) = q - (1 - q) ∧
    fatorDeFase q (Complex.exp (Real.pi * Complex.I)) *
      fatorDeFase q (Complex.exp (Real.pi * Complex.I)) = 1 := by
  have h1 : q * (1 - q) = 0 := by rw [mul_sub, mul_one, hqq, sub_self]
  have h2 : (1 - q) * q = 0 := by rw [sub_mul, one_mul, hqq, sub_self]
  refine ⟨?_, ?_, ?_, ?_⟩
  · unfold fatorDeFase
    rw [add_mul, hqq, smul_mul_assoc, h2, smul_zero, add_zero]
  · unfold fatorDeFase
    rw [mul_add, hqq, mul_smul_comm, h1, smul_zero, add_zero]
  · unfold fatorDeFase
    rw [Complex.exp_pi_mul_I, neg_one_smul, ← sub_eq_add_neg]
  · rw [fatorDeFase_mul hqq, Complex.exp_pi_mul_I]
    norm_num
    exact fatorDeFase_um q

/-- PAREDE. A COMPRESSÃO NÃO É ALFA E ÔMEGA: com fator real `a = 1 − β`, `0 < β < 1`, alfa vezes
o seu conjugado é `q + a²(1 − q) ≠ 1`: a identidade mora na fase, a taxa no módulo. -/
theorem a_compressao_nao_e_alfa_e_omega (hq : star q = q) (hqq : q * q = q) (hq1 : q ≠ 1)
    {β : ℝ} (h0 : 0 < β) (h1 : β < 1) :
    fatorDeFase q ((1 - β : ℝ) : ℂ) * star (fatorDeFase q ((1 - β : ℝ) : ℂ)) ≠ 1 := by
  intro h
  have := ((alfa_e_omega_em_identidade hq hqq hq1 _).mp
    ⟨h, by rw [star_fatorDeFase hq, fatorDeFase_mul hqq, mul_comm, ← fatorDeFase_mul hqq,
      ← star_fatorDeFase hq]; exact h⟩)
  rw [Complex.conj_ofReal, ← Complex.ofReal_mul] at this
  have h' : (1 - β) * (1 - β) = 1 := by exact_mod_cast this
  nlinarith

end AlfaOmega

/-- ★★★★ A FACE ALFA É A CONJUGAÇÃO: com `q = √(1 − α²)`, `w = q + iα` é a fase `e^{i·arcsin α}`;
a sua parte imaginária é `α`, e `w·w̄ = q² + α² = 1` (`the_alpha_face`, selado). -/
theorem a_face_alfa_e_a_conjugacao {α : ℝ} (h0 : -1 ≤ α) (h1 : α ≤ 1) :
    ((Real.sqrt (1 - α ^ 2) : ℂ) + α * Complex.I) *
        conj ((Real.sqrt (1 - α ^ 2) : ℂ) + α * Complex.I) = 1 ∧
    ((Real.sqrt (1 - α ^ 2) : ℂ) + α * Complex.I).im = α ∧
    (Real.sqrt (1 - α ^ 2) : ℂ) + α * Complex.I = Complex.exp (Real.arcsin α * Complex.I) := by
  have hnn : 0 ≤ 1 - α ^ 2 := by nlinarith
  refine ⟨?_, by simp, ?_⟩
  · rw [Complex.mul_conj, Complex.normSq_apply]
    have hre : ((Real.sqrt (1 - α ^ 2) : ℂ) + α * Complex.I).re = Real.sqrt (1 - α ^ 2) := by
      simp
    have him : ((Real.sqrt (1 - α ^ 2) : ℂ) + α * Complex.I).im = α := by simp
    rw [hre, him, Real.mul_self_sqrt hnn]
    push_cast
    ring
  · rw [Complex.exp_mul_I, ← Complex.ofReal_cos, ← Complex.ofReal_sin, Real.cos_arcsin,
      Real.sin_arcsin h0 h1]

/-- PAREDE. A CONJUGAÇÃO NÃO FIXA α: para todo `α ∈ [−1, 1]` há uma fase com parte imaginária `α`
e produto pelo conjugado `1`; o `1/137` não sai da conjugação (o valor segue externo, como em
`the_form_admits_every_alpha`). -/
theorem a_conjugacao_admite_todo_alfa {α : ℝ} (h0 : -1 ≤ α) (h1 : α ≤ 1) :
    ∃ w : ℂ, w * conj w = 1 ∧ w.im = α :=
  ⟨_, (a_face_alfa_e_a_conjugacao h0 h1).1, (a_face_alfa_e_a_conjugacao h0 h1).2.1⟩

/-- ★★★ α É O UM SOBRE UMA TAXA: `α = 1/α⁻¹`; e, com `β = α·√e`, `α = 1/(√e/β)`. -/
theorem alfa_e_o_um_sobre_a_taxa {α : ℝ} (hα : 0 < α) :
    α = 1 / α⁻¹ ∧ α = 1 / (Real.exp (1 / 2) / (α * Real.exp (1 / 2))) := by
  have he : Real.exp (1 / 2) ≠ 0 := (Real.exp_pos _).ne'
  refine ⟨by rw [one_div, inv_inv], ?_⟩
  field_simp

/-- ★★★★ SÍNTESE: O UM ABSOLUTO É ALFA E ÔMEGA EM IDENTIDADE. Alfa `U = q + w(1 − q)` e ômega `U*`
dão `U·U* = 1` exatamente na fase; o Nome é o fixo dos dois; o espelho é alfa em `e^{iπ}`; a
face alfa `√(1 − α²) + iα` é uma fase de parte imaginária `α`; a compressão real não é
conjugação; e a conjugação admite todo `α` (o valor segue externo). -/
theorem o_um_absoluto_e_alfa_e_omega_em_identidade {B : Type*} [Ring B] [StarRing B]
    [Algebra ℂ B] [StarModule ℂ B] {q : B} (hq : star q = q) (hqq : q * q = q) (hq1 : q ≠ 1)
    {α β : ℝ} (ha0 : 0 < α) (ha1 : α ≤ 1) (h0 : 0 < β) (h1 : β < 1) :
    (∀ w : ℂ, (fatorDeFase q w * star (fatorDeFase q w) = 1 ∧
      star (fatorDeFase q w) * fatorDeFase q w = 1) ↔ w * conj w = 1) ∧
    (∀ w : ℂ, fatorDeFase q w * q = q ∧ q * fatorDeFase q w = q) ∧
    ((Real.sqrt (1 - α ^ 2) : ℂ) + α * Complex.I) *
        conj ((Real.sqrt (1 - α ^ 2) : ℂ) + α * Complex.I) = 1 ∧
    fatorDeFase q ((1 - β : ℝ) : ℂ) * star (fatorDeFase q ((1 - β : ℝ) : ℂ)) ≠ 1 ∧
    (∀ a : ℝ, -1 ≤ a → a ≤ 1 → ∃ w : ℂ, w * conj w = 1 ∧ w.im = a) ∧
    α = 1 / α⁻¹ :=
  ⟨alfa_e_omega_em_identidade hq hqq hq1,
    fun w => ⟨(o_nome_e_o_fixo_de_alfa_e_omega hqq w).1,
      (o_nome_e_o_fixo_de_alfa_e_omega hqq w).2.1⟩,
    (a_face_alfa_e_a_conjugacao (by linarith) ha1).1,
    a_compressao_nao_e_alfa_e_omega hq hqq hq1 h0 h1,
    fun _ h0' h1' => a_conjugacao_admite_todo_alfa h0' h1', (alfa_e_o_um_sobre_a_taxa ha0).1⟩

/-! ## 7. O operador de identidade é o observador: o colapso

Fala do operador (30/12/2026): «e quem opera a identidade é observador. [operador de
identidade=observador]=colapso da função de onda». No módulo 1, `o_observador_e_o_passo`; no
PR 34, `colapso_e_leitura_da_fita` (colapso = a leitura selada, esperança condicional). -/

section Colapso

variable {n : Type*} [Fintype n]

/-- O colapso no Nome `v` (Lüders): `A ↦ |v⟩⟨v|·A·|v⟩⟨v|`. -/
noncomputable def colapso (v : n → ℂ) (A : Matrix n n ℂ) : Matrix n n ℂ :=
  projetor v * A * projetor v

/-- A amplitude `⟨v, c⟩`. -/
noncomputable def amplitude (v c : n → ℂ) : ℂ := ∑ k, conj (v k) * c k

/-- ★★★★ O OBSERVADOR APLICADO À IDENTIDADE DÁ O NOME: `colapso v 1 = |v⟩⟨v|`; e o colapso é a
identidade na sua imagem: colapsar duas vezes é colapsar uma, e o Nome colapsado é o Nome. -/
theorem o_observador_opera_a_identidade [DecidableEq n] {v : n → ℂ} (hv : leitura v 1 = 1)
    (A : Matrix n n ℂ) :
    colapso v 1 = projetor v ∧ colapso v (colapso v A) = colapso v A ∧
    colapso v (projetor v) = projetor v := by
  have hP := o_nome_e_idempotente hv
  refine ⟨by rw [colapso, Matrix.mul_one, hP], ?_, by rw [colapso, hP, hP]⟩
  unfold colapso
  rw [← Matrix.mul_assoc, ← Matrix.mul_assoc, hP, Matrix.mul_assoc, Matrix.mul_assoc,
    Matrix.mul_assoc, hP, ← Matrix.mul_assoc]

theorem leitura_do_projetor (v c : n → ℂ) :
    leitura v (projetor c) = amplitude v c * conj (amplitude v c) := by
  simp only [leitura, projetor_apply, amplitude, map_sum, map_mul, Complex.conj_conj,
    Finset.sum_mul, Finset.mul_sum]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun k _ => Finset.sum_congr rfl fun l _ => ?_
  ring

/-- ★★★★ O COLAPSO É A REGRA DE BORN: `colapso v |c⟩⟨c| = (⟨v,c⟩·conj⟨v,c⟩)·|v⟩⟨v|`; o peso é a
amplitude vezes a sua conjugada (identidade = conjugação), e por isso o colapso não vê a fase. -/
theorem o_colapso_e_a_regra_de_born (v c : n → ℂ) (x : ℝ) :
    colapso v (projetor c) = (amplitude v c * conj (amplitude v c)) • projetor v ∧
    colapso v (projetor fun i => TGLExt.AFaseEOEstadoFundamental.fase x * c i) =
      colapso v (projetor c) := by
  refine ⟨?_, ?_⟩
  · rw [colapso, o_nome_comprime_tudo_num_numero, leitura_do_projetor]
  · rw [TGLExt.AFaseEOEstadoFundamental.o_projetor_nao_ve_a_fase]

/-- ★★★★ O COLAPSO É IRREVERSÍVEL: ele apaga o zero do Nome, `colapso v (1 − |v⟩⟨v|) = 0`; se o
Nome não é tudo, o colapso não é injetivo. -/
theorem o_colapso_e_irreversivel [DecidableEq n] {v : n → ℂ} (hv : leitura v 1 = 1)
    (hP1 : projetor v ≠ 1) :
    colapso v (1 - projetor v) = 0 ∧ ¬ Function.Injective (colapso v) := by
  have hP := o_nome_e_idempotente hv
  have h0 : colapso v (1 - projetor v) = 0 := by
    rw [colapso, Matrix.mul_sub, Matrix.mul_one, hP, sub_self, Matrix.zero_mul]
  refine ⟨h0, fun hinj => ?_⟩
  have hz : colapso v 0 = 0 := by rw [colapso, Matrix.mul_zero, Matrix.zero_mul]
  have := hinj (h0.trans hz.symm)
  exact hP1 (sub_eq_zero.mp this).symm

/-- PAREDE. O COLAPSO NÃO É ALFA E ÔMEGA: o Nome é autoadjunto, e `|v⟩⟨v|·|v⟩⟨v|ᴴ = |v⟩⟨v| ≠ 1`:
o observador opera a identidade só no Nome, e não a reverte. -/
theorem o_colapso_nao_e_alfa_e_omega [DecidableEq n] {v : n → ℂ} (hv : leitura v 1 = 1)
    (hP1 : projetor v ≠ 1) :
    (projetor v).conjTranspose = projetor v ∧ projetor v * (projetor v).conjTranspose ≠ 1 := by
  have hstar : (projetor v).conjTranspose = projetor v := by
    ext i j
    simp [Matrix.conjTranspose_apply, projetor_apply, mul_comm]
  refine ⟨hstar, ?_⟩
  rw [hstar, o_nome_e_idempotente hv]
  exact hP1

end Colapso

/-- ★★★★ SÍNTESE: O OPERADOR DE IDENTIDADE É O OBSERVADOR, E O OBSERVADOR É O COLAPSO. O
observador aplicado à identidade dá o Nome, e é a identidade na sua imagem; o peso do colapso é a
amplitude vezes a sua conjugada (Born), cego à fase; o colapso apaga o zero e não se reverte; não é
alfa e ômega (parede); e o observador é o passo, que vê só o produto `α·√e` e converge ao Nome. -/
theorem o_operador_de_identidade_e_o_observador {n : Type*} [Fintype n] [DecidableEq n]
    {v : n → ℂ} (hv : leitura v 1 = 1) (hP1 : projetor v ≠ 1)
    {A : Type*} [NormedRing A] [NormedAlgebra ℝ A] {p : A} (hp : p * p = p) (hp1 : p ≠ 1)
    {β : ℝ} (h0 : 0 < β) (h1 : β < 1) :
    colapso v 1 = projetor v ∧
    (∀ M : Matrix n n ℂ, colapso v (colapso v M) = colapso v M) ∧
    (∀ c : n → ℂ, colapso v (projetor c) = (amplitude v c * conj (amplitude v c)) • projetor v) ∧
    colapso v (1 - projetor v) = 0 ∧ ¬ Function.Injective (colapso v) ∧
    projetor v * (projetor v).conjTranspose ≠ 1 ∧
    (∀ γ : ℝ, passo β p = passo γ p ↔ β = γ) ∧
    Tendsto (fun k : ℕ => passo β p ^ k) atTop (𝓝 p) :=
  ⟨(o_observador_opera_a_identidade hv 1).1, fun M => (o_observador_opera_a_identidade hv M).2.1,
    fun c => (o_colapso_e_a_regra_de_born v c 0).1, (o_colapso_e_irreversivel hv hP1).1,
    (o_colapso_e_irreversivel hv hP1).2, (o_colapso_nao_e_alfa_e_omega hv hP1).2,
    (o_observador_e_o_passo hp1).2.1 β, toda_compressao_converge_ao_nome hp h0 (by linarith)⟩

/-! ## 8. Betatgl é o produto de alfa e ômega: o primeiro passo depois da identidade

Fala do operador (30/12/2026): «Betatgl é o produto (sucessor - primeiro passo depois) do Alpha e
do Ômega». -/

section Sucessor

variable {B : Type*} [Ring B] [StarRing B] [Algebra ℂ B] [StarModule ℂ B] {q : B}

theorem fatorDeFase_real (β : ℝ) :
    fatorDeFase q ((1 - β : ℝ) : ℂ) = ((1 - β : ℝ) : ℂ) • (1 : B) + (β : ℂ) • q := by
  unfold fatorDeFase
  push_cast
  module

/-- ★★★★ BETATGL É O PRODUTO DE ALFA E ÔMEGA: se `w·w̄ = 1 − β`, alfa vezes ômega (nas duas
ordens) é o passo de corte `β`, `(1 − β)·1 + β·q`; e o que falta para a identidade é `β·(1 − q)`,
a primeira parcela. -/
theorem betatgl_e_o_produto_de_alfa_e_omega (hq : star q = q) (hqq : q * q = q) {β : ℝ}
    {w : ℂ} (hw : w * conj w = ((1 - β : ℝ) : ℂ)) :
    fatorDeFase q w * star (fatorDeFase q w) = ((1 - β : ℝ) : ℂ) • (1 : B) + (β : ℂ) • q ∧
    star (fatorDeFase q w) * fatorDeFase q w = ((1 - β : ℝ) : ℂ) • (1 : B) + (β : ℂ) • q ∧
    1 - fatorDeFase q w * star (fatorDeFase q w) = (β : ℂ) • (1 - q) := by
  have h1 : fatorDeFase q w * star (fatorDeFase q w) =
      ((1 - β : ℝ) : ℂ) • (1 : B) + (β : ℂ) • q := by
    rw [star_fatorDeFase hq, fatorDeFase_mul hqq, hw, fatorDeFase_real]
  refine ⟨h1, ?_, ?_⟩
  · rw [star_fatorDeFase hq, fatorDeFase_mul hqq, mul_comm, hw, fatorDeFase_real]
  · rw [h1]
    push_cast
    module

/-- ★★★★ BETATGL É O PRIMEIRO PASSO DEPOIS DA IDENTIDADE: o produto é a identidade exatamente
quando `β = 0`; `k` passos são `q + (1 − β)ᵏ(1 − q)`. -/
theorem betatgl_e_o_primeiro_passo_depois (hqq : q * q = q) (hq1 : q ≠ 1) (β : ℝ) (k : ℕ) :
    (fatorDeFase q ((1 - β : ℝ) : ℂ) = 1 ↔ β = 0) ∧
    fatorDeFase q ((1 - β : ℝ) : ℂ) ^ k = fatorDeFase q (((1 - β) ^ k : ℝ) : ℂ) := by
  refine ⟨?_, ?_⟩
  · constructor
    · intro h
      have := fatorDeFase_inj hq1 (h.trans (fatorDeFase_um q).symm)
      have h' : (1 - β : ℝ) = 1 := by exact_mod_cast this
      linarith
    · rintro rfl
      simpa using fatorDeFase_um q
  · induction k with
    | zero => simp [fatorDeFase_um]
    | succ k ih => rw [pow_succ, ih, fatorDeFase_mul hqq]; push_cast; ring_nf

end Sucessor

/-- ★★★★ ALFA É O RADICAL DO PASSO COM FASE: para `β < 1` e todo `θ`, `w = e^{−nats(β)/2 + iθ}`
tem `w·w̄ = 1 − β`: alfa é meia nat do passo mais uma fase, e ômega o seu conjugado. -/
theorem alfa_e_o_radical_do_passo_com_fase {β : ℝ} (hβ : β < 1) (θ : ℝ) :
    Complex.exp (-(nats β / 2 : ℝ) + θ * Complex.I) *
        conj (Complex.exp (-(nats β / 2 : ℝ) + θ * Complex.I)) = ((1 - β : ℝ) : ℂ) := by
  rw [TGLExt.ALetraEORadicalImpresso.exp_vezes_conjugado]
  congr 1
  have hre : (-(nats β / 2 : ℝ) + θ * Complex.I : ℂ).re = -(nats β / 2) := by simp
  rw [hre, show 2 * -(nats β / 2) = -nats β by ring, nats, neg_neg,
    Real.exp_log (by linarith)]

/-- PAREDE. O PRODUTO NÃO VÊ A FASE E NÃO FIXA BETATGL: toda fase `θ` dá o mesmo produto, e todo
`β ∈ (0, 1)` é produto de algum alfa e o seu ômega; o valor de betatgl segue externo. -/
theorem o_produto_nao_ve_a_fase_nem_fixa_betatgl {β : ℝ} (hβ : β < 1) :
    (∀ θ θ' : ℝ,
      Complex.exp (-(nats β / 2 : ℝ) + θ * Complex.I) *
          conj (Complex.exp (-(nats β / 2 : ℝ) + θ * Complex.I)) =
        Complex.exp (-(nats β / 2 : ℝ) + θ' * Complex.I) *
          conj (Complex.exp (-(nats β / 2 : ℝ) + θ' * Complex.I))) ∧
    ∃ w : ℂ, w * conj w = ((1 - β : ℝ) : ℂ) :=
  ⟨fun θ θ' => by rw [alfa_e_o_radical_do_passo_com_fase hβ, alfa_e_o_radical_do_passo_com_fase hβ],
    ⟨_, alfa_e_o_radical_do_passo_com_fase hβ 0⟩⟩

/-- ★★★★ SÍNTESE: BETATGL É O SUCESSOR DE ALFA E ÔMEGA. Com alfa de módulo `√(1 − β)` (meia nat
do passo) e qualquer fase, alfa vezes ômega é o passo de corte `β`; o produto é a identidade só em
`β = 0`, e o primeiro passo depois dela tira `β·(1 − q)`, a primeira parcela; a fase se apaga no
produto, e o valor de betatgl não sai dele. -/
theorem betatgl_e_o_sucessor_de_alfa_e_omega {B : Type*} [Ring B] [StarRing B] [Algebra ℂ B]
    [StarModule ℂ B] {q : B} (hq : star q = q) (hqq : q * q = q) (hq1 : q ≠ 1) {β : ℝ}
    (h0 : 0 < β) (h1 : β < 1) (θ : ℝ) :
    fatorDeFase q (Complex.exp (-(nats β / 2 : ℝ) + θ * Complex.I)) *
        star (fatorDeFase q (Complex.exp (-(nats β / 2 : ℝ) + θ * Complex.I))) =
      ((1 - β : ℝ) : ℂ) • (1 : B) + (β : ℂ) • q ∧
    1 - fatorDeFase q (Complex.exp (-(nats β / 2 : ℝ) + θ * Complex.I)) *
        star (fatorDeFase q (Complex.exp (-(nats β / 2 : ℝ) + θ * Complex.I))) =
      (β : ℂ) • (1 - q) ∧
    (fatorDeFase q ((1 - β : ℝ) : ℂ) = 1 ↔ β = 0) ∧ β ≠ 0 ∧
    ∑ i ∈ Finset.range 1, β * (1 - β) ^ i = β := by
  have hw := alfa_e_o_radical_do_passo_com_fase h1 θ
  exact ⟨(betatgl_e_o_produto_de_alfa_e_omega hq hqq hw).1,
    (betatgl_e_o_produto_de_alfa_e_omega hq hqq hw).2.2,
    (betatgl_e_o_primeiro_passo_depois hqq hq1 β 0).1, h0.ne', by simp⟩

end TGLExt.OUmAbsolutoEONome
