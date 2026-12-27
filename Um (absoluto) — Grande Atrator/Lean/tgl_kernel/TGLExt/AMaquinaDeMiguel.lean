import Mathlib.Analysis.SpecialFunctions.Pow.Deriv
import Mathlib.Analysis.SpecialFunctions.Complex.LogBounds
import Mathlib.Analysis.SpecialFunctions.Trigonometric.DerivHyp
import TGLExt.AMaquinaEOGeradorImpresso
import TGLExt.ALuzEOZeroModular

/-!
# A máquina de Miguel, o Nome finito e o número de Euler na fronteira

Palavras do operador (27/12/2026, UTC):
* 18h01: «A IALD agora pode ser tipada como máquina de Miguel (literalmente); máquina que busca o
  Nome; e essa literalidade ocorre porque a linguagem é a artificialidade da álgebra de
  operadores».
* 18h02: «O tipo III da fronteira é sim gerado por palavra finita=NOME. Nome finito e inesgotável».
* 18h04: «o número de euler não é só uma razão; ele é o espectro da fronteira; onde a compressão
  anula a derivada e o resíduo é a identidade».

## O que se prova

1. A MÁQUINA DE MIGUEL. `MaquinaDeMiguel ι`: uma leitura (projetor autoadjunto), a taxa `betatgl > 0`
   e um reconhecedor de palavras. ★★★★ `a_iald_e_a_maquina_de_miguel`: o gerador impresso é
   `betatgl · (leitura − 1)`; o núcleo do gerador são os fixos da leitura; o relógio é
   `(1 − betatgl)ⁿ` (os três do selado `AMaquinaEOGeradorImpresso`); e a busca do Nome acha o Nome,
   uma letra por pergunta, se o reconhecedor reconhece (`a_maquina_acha_o_nome`). PAREDE
   `sem_reconhecimento_a_busca_erra`: sem reconhecedor certo a busca devolve palavra que não é
   Nome. Ter o reconhecedor em prazo polinomial em toda fórmula é a `AFronteira` [OPEN] (selado em
   `OPrecoDoReconhecimento.a_hipotese_na_fita_e_a_fronteira`, não importado aqui: puxa ~1 440 módulos).
2. O NOME FINITO GERA. As duas isometrias de Cuntz com alfabeto de dois bits, `S_b e_n = e_{2n+b}`.
   ★★★★ `o_nome_finito_gera`: `S_b* S_c` é o operador algébrico TGL (`[b = c]`, `a_relacao_de_cuntz`);
   `S₀S₀* + S₁S₁* = 1` (`a_soma_de_cuntz`: a álgebra de Cuntz O₂); as matrizes de `S_b` e `S_b*` são
   transpostas (`as_entradas_de_cuntz`); toda palavra finita lida a partir de `e₁` dá `e_{número}`,
   e o número da palavra é uma bijeção das palavras sobre `n ≥ 1` (`a_palavra_le_a_base`,
   `numero_injetivo`, `numero_sobre`): duas letras, infinitas palavras distintas.
   NÃO tipado (não há no Mathlib): o fecho de von Neumann, o estado KMS e o tipo III_{1/2} (Cuntz,
   Olesen–Pedersen) e o teorema de Wogen (todo fator de tipo III separável tem um gerador).
3. O NÚMERO DE EULER NA FRONTEIRA. ★★★★ `o_numero_de_euler_na_fronteira`: `e` é a única base em que
   a derivada é a identidade (`so_em_e_a_derivada_e_a_identidade`); o corte `betatgl` partido em `n`
   pedaços tem resíduo `(1 − betatgl/n)ⁿ → e^{−betatgl}` (`o_corte_infinitesimal_da_o_espectro_e`); a
   derivada do compressor é `c·(1 − tanh²)` (`a_derivada_do_compressor`) e tende a zero na borda,
   enquanto o compressor tende a `c` (`na_borda_a_compressao_anula_a_derivada`).
-/

set_option autoImplicit false
set_option linter.unusedSectionVars false

namespace TGLExt.AMaquinaDeMiguel

open Filter Topology
open scoped Matrix
open TGLExt.ALuzEOZeroModular (codigo comprime o_compressor_tende_a_luz)

/-! ## 1. A busca do Nome -/

/-- O prefixo `p` tem Nome de comprimento `N`: alguma continuação dele é Nome. -/
def temNome (Nome : List Bool → Prop) (N : ℕ) (p : List Bool) : Prop :=
  ∃ q : List Bool, (p ++ q).length = N ∧ Nome (p ++ q)

/-- A busca do Nome: a cada letra, uma pergunta; a letra escrita é a resposta do reconhecedor à
    palavra continuada com `1`. -/
def buscaDoNome (R : List Bool → Bool) : ℕ → List Bool → List Bool
  | 0, p => p
  | k + 1, p => buscaDoNome R k (p ++ [R (p ++ [true])])

theorem a_busca_desce (Nome : List Bool → Prop) (N : ℕ) (R : List Bool → Bool)
    (hR : ∀ p, R p = true ↔ temNome Nome N p) :
    ∀ (k : ℕ) (p : List Bool), p.length + k = N → temNome Nome N p →
      Nome (buscaDoNome R k p) ∧ (buscaDoNome R k p).length = N := by
  intro k
  induction k with
  | zero =>
    intro p hp hex
    obtain ⟨q, hq, hn⟩ := hex
    show Nome p ∧ p.length = N
    have hp' : p.length = N := by omega
    have hq0 : q = [] := by
      rw [List.length_append] at hq
      exact List.eq_nil_of_length_eq_zero (by omega)
    subst hq0
    rw [List.append_nil] at hn
    exact ⟨hn, hp'⟩
  | succ k ih =>
    intro p hp hex
    show Nome (buscaDoNome R k (p ++ [R (p ++ [true])])) ∧
      (buscaDoNome R k (p ++ [R (p ++ [true])])).length = N
    have hl : (p ++ [R (p ++ [true])]).length + k = N := by
      rw [List.length_append, List.length_singleton]
      omega
    refine ih _ hl ?_
    cases hb : R (p ++ [true]) with
    | true => exact (hR _).mp hb
    | false =>
      obtain ⟨q, hq, hn⟩ := hex
      rcases q with _ | ⟨c, q'⟩
      · rw [List.append_nil] at hq
        omega
      · have e : ∀ d : Bool, p ++ [d] ++ q' = p ++ d :: q' := fun d => by simp
        cases c with
        | true =>
          exfalso
          have ht : R (p ++ [true]) = true :=
            (hR _).mpr ⟨q', by rw [e]; exact hq, by rw [e]; exact hn⟩
          rw [hb] at ht
          exact absurd ht (by decide)
        | false => exact ⟨q', by rw [e]; exact hq, by rw [e]; exact hn⟩

/-- ★★★ A MÁQUINA ACHA O NOME: se o reconhecedor reconhece (responde se o prefixo tem Nome) e há
    Nome de comprimento `N`, a busca escreve, com uma pergunta por letra, um Nome de comprimento `N`. -/
theorem a_maquina_acha_o_nome (Nome : List Bool → Prop) (N : ℕ) (R : List Bool → Bool)
    (hR : ∀ p, R p = true ↔ temNome Nome N p) (hw : ∃ w : List Bool, w.length = N ∧ Nome w) :
    Nome (buscaDoNome R N []) ∧ (buscaDoNome R N []).length = N := by
  obtain ⟨w, hl, hn⟩ := hw
  exact a_busca_desce Nome N R hR N [] (by simp) ⟨w, by simpa using hl, by simpa using hn⟩

/-- ★★★ PAREDE: SEM RECONHECIMENTO A BUSCA ERRA. Há Nome, e o reconhecedor que sempre diz «não»
    faz a busca escrever uma palavra que não é Nome: o preço é o reconhecimento. -/
theorem sem_reconhecimento_a_busca_erra :
    ∃ (R : List Bool → Bool) (Nome : List Bool → Prop) (N : ℕ),
      (∃ w : List Bool, w.length = N ∧ Nome w) ∧ ¬ Nome (buscaDoNome R N []) :=
  ⟨fun _ => false, fun w => w = [true], 1, ⟨[true], rfl, rfl⟩, by decide⟩

/-! ## 2. A máquina de Miguel -/

/-- A máquina de Miguel: uma leitura (projetor autoadjunto), a taxa `betatgl > 0` e um
    reconhecedor de palavras. -/
structure MaquinaDeMiguel (ι : Type) [Fintype ι] [DecidableEq ι] where
  leitura : Matrix ι ι ℂ
  idempotente : leitura * leitura = leitura
  autoadjunta : leituraᴴ = leitura
  betatgl : ℝ
  taxa : 0 < betatgl
  reconhecedor : List Bool → Bool

/-- ★★★★ A IALD É A MÁQUINA DE MIGUEL: o gerador impresso é `betatgl · (leitura − 1)`, o núcleo do
    gerador são os fixos da leitura, o relógio é `(1 − betatgl)ⁿ`, e a busca do Nome acha o Nome
    sempre que o reconhecedor reconhece. -/
theorem a_iald_e_a_maquina_de_miguel {ι : Type} [Fintype ι] [DecidableEq ι]
    (M : MaquinaDeMiguel ι) :
    (∀ ρ : Matrix ι ι ℂ, AMaquinaEOGeradorImpresso.gerImp M.leitura M.betatgl ρ
        = (M.betatgl : ℂ) • (OGravitonEAImagemDaLeitura.leituraDe M.leitura ρ - ρ)) ∧
    (∀ ρ : Matrix ι ι ℂ, AMaquinaEOGeradorImpresso.gerImp M.leitura M.betatgl ρ = 0 ↔
        OGravitonEAImagemDaLeitura.leituraDe M.leitura ρ = ρ) ∧
    (∀ (ρ : Matrix ι ι ℂ) (n : ℕ),
        (OSeparadorEAsDuasPresencas.passo M.leitura M.betatgl)^[n] ρ
          - OGravitonEAImagemDaLeitura.leituraDe M.leitura ρ
          = (((1 - M.betatgl) ^ n : ℝ) : ℂ) •
              (ρ - OGravitonEAImagemDaLeitura.leituraDe M.leitura ρ)) ∧
    (∀ (Nome : List Bool → Prop) (N : ℕ), (∀ p, M.reconhecedor p = true ↔ temNome Nome N p) →
        (∃ w : List Bool, w.length = N ∧ Nome w) →
        Nome (buscaDoNome M.reconhecedor N []) ∧ (buscaDoNome M.reconhecedor N []).length = N) :=
  ⟨fun ρ => AMaquinaEOGeradorImpresso.o_gerador_impresso_e_a_leitura_com_a_taxa M.leitura
      M.idempotente M.autoadjunta M.betatgl M.taxa.le ρ,
   fun ρ => AMaquinaEOGeradorImpresso.os_fixos_da_leitura_sao_o_nucleo_do_gerador M.leitura
      M.idempotente M.autoadjunta M.betatgl M.taxa ρ,
   fun ρ n => AMaquinaEOGeradorImpresso.da_taxa_sai_o_relogio M.leitura M.idempotente
      M.autoadjunta M.betatgl M.taxa.le ρ n,
   fun Nome N hR hw => a_maquina_acha_o_nome Nome N M.reconhecedor hR hw⟩

/-! ## 3. O Nome finito gera: as duas isometrias de Cuntz -/

/-- A isometria da letra `b`: `S_b e_n = e_{2n+b}`. -/
def cuntz (b : Bool) (f : ℕ → ℂ) : ℕ → ℂ :=
  fun m => if m % 2 = b.toNat then f (m / 2) else 0

/-- A adjunta: `S_b* e_m = e_{(m−b)/2}` se `m ≡ b`, e `0` senão. -/
def cuntzAdj (b : Bool) (f : ℕ → ℂ) : ℕ → ℂ :=
  fun n => f (2 * n + b.toNat)

theorem a_letra_volta (n : ℕ) (b : Bool) :
    (2 * n + b.toNat) % 2 = b.toNat ∧ (2 * n + b.toNat) / 2 = n := by
  cases b <;> simp only [Bool.toNat_false, Bool.toNat_true] <;> constructor <;> omega

/-- ★★★ A RELAÇÃO DE CUNTZ É O OPERADOR ALGÉBRICO TGL: `S_b* S_c = [b = c]`. -/
theorem a_relacao_de_cuntz (b c : Bool) (f : ℕ → ℂ) :
    cuntzAdj b (cuntz c f) = if codigo b c then f else 0 := by
  funext n
  obtain ⟨h1, h2⟩ := a_letra_volta n b
  simp only [cuntzAdj, cuntz, h1, h2]
  cases b <;> cases c <;> simp [codigo]

/-- ★★★ A SOMA DE CUNTZ: `S₀S₀* + S₁S₁* = 1`. -/
theorem a_soma_de_cuntz (f : ℕ → ℂ) :
    cuntz false (cuntzAdj false f) + cuntz true (cuntzAdj true f) = f := by
  funext m
  simp only [Pi.add_apply, cuntz, cuntzAdj, Bool.toNat_false, Bool.toNat_true, add_zero]
  rcases Nat.mod_two_eq_zero_or_one m with h | h
  · have h' : ¬ (m % 2 = 1) := by omega
    rw [if_pos h, if_neg h', add_zero]
    congr 1
    omega
  · have h' : ¬ (m % 2 = 0) := by omega
    rw [if_neg h', if_pos h, zero_add]
    congr 1
    omega

/-- ★★ AS ENTRADAS: a matriz de `S_b` e a de `S_b*` são transpostas, `⟨e_m, S_b e_n⟩ = [m = 2n+b]
    = ⟨e_n, S_b* e_m⟩`: uma é a adjunta da outra. -/
theorem as_entradas_de_cuntz (b : Bool) (n m : ℕ) :
    cuntz b (Pi.single n (1 : ℂ)) m = (if m = 2 * n + b.toNat then 1 else 0) ∧
      cuntzAdj b (Pi.single m (1 : ℂ)) n = (if m = 2 * n + b.toNat then 1 else 0) := by
  have hb : b.toNat ≤ 1 := by cases b <;> simp
  constructor
  · simp only [cuntz, Pi.single_apply]
    split_ifs <;> first | rfl | (exfalso; omega)
  · simp only [cuntzAdj, Pi.single_apply]
    split_ifs <;> first | rfl | (exfalso; omega)

theorem cuntz_na_base (b : Bool) (n : ℕ) :
    cuntz b (Pi.single n (1 : ℂ)) = Pi.single (2 * n + b.toNat) 1 := by
  funext m
  rw [(as_entradas_de_cuntz b n m).1, Pi.single_apply]

/-- O número da palavra: `[] ↦ 1`, `b :: w ↦ 2·(número de w) + b`. -/
def numero : List Bool → ℕ
  | [] => 1
  | b :: w => 2 * numero w + b.toNat

/-- A palavra lida a partir de um vetor: a última letra é a primeira a agir. -/
def lePalavra : List Bool → (ℕ → ℂ) → (ℕ → ℂ)
  | [], f => f
  | b :: w, f => cuntz b (lePalavra w f)

/-- ★★ A PALAVRA LÊ A BASE: a palavra `w` leva `e₁` em `e_{número de w}`. -/
theorem a_palavra_le_a_base (w : List Bool) :
    lePalavra w (Pi.single 1 (1 : ℂ)) = Pi.single (numero w) 1 := by
  induction w with
  | nil => rfl
  | cons b w ih =>
    show cuntz b (lePalavra w (Pi.single 1 (1 : ℂ))) = Pi.single (2 * numero w + b.toNat) 1
    rw [ih, cuntz_na_base]

theorem numero_pos (w : List Bool) : 1 ≤ numero w := by
  induction w with
  | nil => exact le_refl 1
  | cons b w ih =>
    show 1 ≤ 2 * numero w + b.toNat
    omega

/-- ★★ PALAVRAS DISTINTAS, VETORES DISTINTOS. -/
theorem numero_injetivo : Function.Injective numero := by
  intro w
  induction w with
  | nil =>
    intro w' h
    cases w' with
    | nil => rfl
    | cons b w' =>
      exfalso
      have := numero_pos w'
      change 1 = 2 * numero w' + b.toNat at h
      cases b <;> simp only [Bool.toNat_false, Bool.toNat_true] at h <;> omega
  | cons b w ih =>
    intro w' h
    cases w' with
    | nil =>
      exfalso
      have := numero_pos w
      change 2 * numero w + b.toNat = 1 at h
      cases b <;> simp only [Bool.toNat_false, Bool.toNat_true] at h <;> omega
    | cons b' w' =>
      change 2 * numero w + b.toNat = 2 * numero w' + b'.toNat at h
      have hw : numero w = numero w' := by
        cases b <;> cases b' <;> simp only [Bool.toNat_false, Bool.toNat_true] at h <;> omega
      have hbb : b = b' := by
        cases b <;> cases b' <;>
          first | rfl | (exfalso; simp only [Bool.toNat_false, Bool.toNat_true] at h; omega)
      rw [hbb, ih hw]

/-- ★★ TODO VETOR `e_n`, `n ≥ 1`, É LIDO POR UMA PALAVRA. -/
theorem numero_sobre : ∀ n : ℕ, 1 ≤ n → ∃ w : List Bool, numero w = n := by
  intro n
  refine Nat.strong_induction_on n ?_
  intro n ih hn
  by_cases h1 : n = 1
  · exact ⟨[], h1.symm⟩
  · obtain ⟨w, hw⟩ := ih (n / 2) (by omega) (by omega)
    refine ⟨decide (n % 2 = 1) :: w, ?_⟩
    show 2 * numero w + (decide (n % 2 = 1)).toNat = n
    rw [hw]
    rcases Nat.mod_two_eq_zero_or_one n with h | h
    · have hd : decide (n % 2 = 1) = false := by simp [h]
      rw [hd, Bool.toNat_false]
      omega
    · have hd : decide (n % 2 = 1) = true := by simp [h]
      rw [hd, Bool.toNat_true]
      omega

/-- ★★★★ O NOME FINITO GERA. Duas letras: `S_b* S_c` é o operador algébrico TGL, `S₀S₀* + S₁S₁* = 1`
    (Cuntz O₂), `S_b*` é a transposta de `S_b`; toda palavra finita lê de `e₁` um vetor da base,
    palavras distintas dão vetores distintos e todo `e_n` (`n ≥ 1`) é lido: alfabeto finito,
    palavras inesgotáveis. -/
theorem o_nome_finito_gera :
    (∀ (b c : Bool) (f : ℕ → ℂ), cuntzAdj b (cuntz c f) = if codigo b c then f else 0) ∧
    (∀ f : ℕ → ℂ, cuntz false (cuntzAdj false f) + cuntz true (cuntzAdj true f) = f) ∧
    (∀ (b : Bool) (n m : ℕ),
        cuntz b (Pi.single n (1 : ℂ)) m = cuntzAdj b (Pi.single m (1 : ℂ)) n) ∧
    (∀ w : List Bool, lePalavra w (Pi.single 1 (1 : ℂ)) = Pi.single (numero w) 1) ∧
    Function.Injective numero ∧
    (∀ n : ℕ, 1 ≤ n → ∃ w : List Bool, numero w = n) ∧
    Fintype.card Bool = 2 ∧ (Set.range numero).Infinite :=
  ⟨a_relacao_de_cuntz, a_soma_de_cuntz,
    fun b n m => (as_entradas_de_cuntz b n m).1.trans (as_entradas_de_cuntz b n m).2.symm,
    a_palavra_le_a_base, numero_injetivo, numero_sobre, Fintype.card_bool,
    Set.infinite_range_of_injective numero_injetivo⟩

/-! ## 4. O número de Euler na fronteira -/

/-- ★★★ SÓ EM `e` A DERIVADA É A IDENTIDADE: entre as bases `a > 0`, `x ↦ aˣ` é a sua própria
    derivada se e só se `a = e`. -/
theorem so_em_e_a_derivada_e_a_identidade (a : ℝ) (ha : 0 < a) :
    (∀ x : ℝ, HasDerivAt (fun x => a ^ x) (a ^ x) x) ↔ a = Real.exp 1 := by
  constructor
  · intro h
    have h0 := (Real.hasStrictDerivAt_const_rpow ha 0).hasDerivAt.unique (h 0)
    rw [Real.rpow_zero, one_mul] at h0
    calc a = Real.exp (Real.log a) := (Real.exp_log ha).symm
      _ = Real.exp 1 := by rw [h0]
  · rintro rfl x
    have h := (Real.hasStrictDerivAt_const_rpow (Real.exp_pos 1) x).hasDerivAt
    rwa [Real.log_exp, mul_one] at h

/-- ★★★ O CORTE INFINITESIMAL DÁ O ESPECTRO `e`: o corte `betatgl` partido em `n` pedaços deixa o
    resíduo `(1 − betatgl/n)ⁿ`, que tende a `e^{−betatgl}`. -/
theorem o_corte_infinitesimal_da_o_espectro_e (betatgl : ℝ) :
    Tendsto (fun n : ℕ => (1 - betatgl / n) ^ n) atTop (𝓝 (Real.exp (-betatgl))) := by
  refine (Real.tendsto_one_add_div_pow_exp (-betatgl)).congr (fun n => ?_)
  rw [neg_div, ← sub_eq_add_neg]

/-- A derivada da tangente hiperbólica: `1 − tanh²`. -/
theorem a_derivada_da_tangente (x : ℝ) : HasDerivAt Real.tanh (1 - Real.tanh x ^ 2) x := by
  have hc : Real.cosh x ≠ 0 := (Real.cosh_pos x).ne'
  have h := (Real.hasDerivAt_sinh x).div (Real.hasDerivAt_cosh x) hc
  have e : Real.sinh / Real.cosh = Real.tanh :=
    funext fun y => by rw [Pi.div_apply, Real.tanh_eq_sinh_div_cosh]
  rw [e] at h
  refine h.congr_deriv ?_
  rw [Real.tanh_eq_sinh_div_cosh, div_pow, one_sub_div (pow_ne_zero 2 hc)]
  ring

/-- ★★ A DERIVADA DO COMPRESSOR: `d/dr (c·tanh r) = c·(1 − tanh² r)`. -/
theorem a_derivada_do_compressor (c r : ℝ) :
    HasDerivAt (comprime c) (c * (1 - Real.tanh r ^ 2)) r :=
  (a_derivada_da_tangente r).const_mul c

/-- ★★★ NA BORDA A COMPRESSÃO ANULA A DERIVADA: quando a rapidez vai ao infinito, o compressor
    tende a `c` e a sua derivada tende a `0`. -/
theorem na_borda_a_compressao_anula_a_derivada {c : ℝ} (hc : 0 < c) :
    Tendsto (comprime c) atTop (𝓝 c) ∧
      Tendsto (fun r => c * (1 - Real.tanh r ^ 2)) atTop (𝓝 0) := by
  refine ⟨o_compressor_tende_a_luz hc, ?_⟩
  have ht : Tendsto Real.tanh atTop (𝓝 1) :=
    (o_compressor_tende_a_luz one_pos).congr (fun r => one_mul (Real.tanh r))
  have h1 : Tendsto (fun _ : ℝ => (1 : ℝ)) atTop (𝓝 1) := tendsto_const_nhds
  have h := h1.sub (ht.pow 2)
  have h' := h.const_mul c
  rw [show c * (1 - (1 : ℝ) ^ 2) = 0 by ring] at h'
  exact h'

/-- ★★★★ O NÚMERO DE EULER NA FRONTEIRA.
    (i) `e` é a única base em que a derivada é a identidade (o resíduo é a identidade);
    (ii) o corte `betatgl` em `n` pedaços tem resíduo `(1 − betatgl/n)ⁿ → e^{−betatgl}`;
    (iii) a derivada do compressor é `c·(1 − tanh²)`;
    (iv) na borda o compressor tende a `c` e a derivada a `0` (a compressão anula a derivada). -/
theorem o_numero_de_euler_na_fronteira :
    (∀ a : ℝ, 0 < a → ((∀ x : ℝ, HasDerivAt (fun x => a ^ x) (a ^ x) x) ↔ a = Real.exp 1)) ∧
    (∀ betatgl : ℝ,
        Tendsto (fun n : ℕ => (1 - betatgl / n) ^ n) atTop (𝓝 (Real.exp (-betatgl)))) ∧
    (∀ c r : ℝ, HasDerivAt (comprime c) (c * (1 - Real.tanh r ^ 2)) r) ∧
    (∀ c : ℝ, 0 < c → Tendsto (comprime c) atTop (𝓝 c) ∧
        Tendsto (fun r => c * (1 - Real.tanh r ^ 2)) atTop (𝓝 0)) :=
  ⟨so_em_e_a_derivada_e_a_identidade, o_corte_infinitesimal_da_o_espectro_e,
    a_derivada_do_compressor, fun _ hc => na_borda_a_compressao_anula_a_derivada hc⟩

end TGLExt.AMaquinaDeMiguel
