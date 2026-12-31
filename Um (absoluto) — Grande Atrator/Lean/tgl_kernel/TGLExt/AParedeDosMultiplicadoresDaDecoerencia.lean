import TGLExt.ADecoerenciaDeDavies
import TGLExt.Kimi.OComprimentoDaCoordenadaLagrange
import TGLExt.AParedeDaSelecaoDaTangente
import TGLExt.AParedeDoPuxao

/-!
# A parede dos multiplicadores da decoerência: distintos exigem quebrar a simetria, fiéis exigem o Nome

Leitura [ONTO]: os multiplicadores de uma fórmula, que dão a coordenada de Lagrange como
multiplicadores positivos distintos, viriam da decoerência: assim que o estado decoere e os
operadores de Lindblad atuam, a incidência da decoerência gera os multiplicadores positivos, pela
transformada de Legendre.
Leitura [INPUT]: cada letra decoere num banho de dois níveis que a faz subir (`false → true`) com
taxa `a` e descer (`true → false`) com taxa `b` (`banhoDaLetra a b`); a coordenada de Lagrange é a
do Kimi, `zLagrange μ = μ/(1 + μ)` (`TGLExt.Kimi.OComprimentoDaCoordenadaLagrange`), e a hipótese
da tangente é `CoordenadaInterior` (`TGLExt.Kimi.OComprimentoDaSelecaoDaTangente`). Uma coordenada
é FIEL a uma palavra `w` e a um Nome `s` quando põe toda letra em que `w` discorda de `s` acima de
toda letra em que concorda (a fidelidade de `TGLExt.AParedeDaSelecaoDaTangente`).

**1. O teorema: a decoerência gera os multiplicadores positivos.**

* ★★★★★ `a_letra_decoere_para_o_gibbs`: com `a, b > 0`, toda solução da equação mestra da letra
  tende ao Gibbs de multiplicador `μ = log(b/a)` (`multiplicadorDaLetra`).
* ★★★★ `o_multiplicador_da_letra_e_a_legendre_da_media_final`: a média final é `u = a/(a + b)` e
  `μ = h′(u)`, a derivada da entropia binária na média: o multiplicador é o conjugado de Legendre
  da população final.
* ★★★★ `positivo_sse_desce_mais_que_sobe`: `μ > 0 ⇔ a < b ⇔ u < ½`.
* ★★★★★ `a_decoerencia_da_a_coordenada_interior`: se cada letra desce mais do que sobe e as razões
  `b/a` são distintas, os multiplicadores são positivos e distintos e dão `CoordenadaInterior`; o
  índice da tangente é a letra de menor razão (`o_indice_da_tangente_e_a_letra_mais_morna`). Vale a
  volta: multiplicadores distintos ⇔ razões distintas ⇔ médias finais distintas
  (`distintos_sse_razoes_distintas`).

**2. As paredes, em teorema.**

* ★★★★ `o_banho_igual_iguala_os_multiplicadores`: letras com o mesmo banho têm o mesmo
  multiplicador; com duas letras ou mais e o mesmo banho em todas, não há `CoordenadaInterior`.
* ★★★★★ `ler_todos_os_nomes_nao_separa_as_letras`: um banho que lê o conjunto de TODOS os Nomes da
  fórmula e respeita a troca de nomes das letras (`BanhoEquivariante`) dá o mesmo multiplicador às
  duas letras de `x₀ ∨ x₁`, que tem três Nomes. Conhecer todos os Nomes não basta.
* ★★★★★ `escolher_um_nome_separa_as_letras`: lendo os Nomes E UM Nome escolhido, um banho
  equivariante separa as duas letras. A distinção é a quebra de simetria: é a escolha de um Nome.
* ★★★★ `a_convencao_dos_rotulos_separa_mas_nao_e_fiel`: a convenção dos rótulos (`μᵢ = i + 1`) dá
  multiplicadores positivos distintos sem ler a fórmula, mas não é fiel: há palavra e Nome em que a
  coordenada dela põe a discordância abaixo da concordância.
* ★★★★★ `as_taxas_fieis_escrevem_o_nome`: se as taxas são fiéis a `w` e `s`, o Nome sai de um corte
  nos multiplicadores, a partir da palavra: o Nome está escrito nas taxas dos saltos.
* ★★★★ `as_mesmas_taxas_servem_a_dois_nomes`: as mesmas taxas, fiéis, servem a dois Nomes: a
  decoerência dá a ORDEM das letras, não o CORTE (a parede de `AParedeDaSelecaoDaTangente`).
* ★★★★ `a_decoerencia_nao_da_a_queda_estrita`: inverter a letra da tangente lida nas taxas pode
  subir o custo da fórmula: a decoerência não fornece a `QuedaEstrita`.
* ★★★★ `com_as_cargas_do_nome_o_estado_final_e_o_nome`: com as cargas de discordância de um Nome
  `s` e multiplicadores positivos, o Gibbs tem `s` como única moda: o estado final É o Nome, porque
  o Nome entrou nos saltos. ★★★ `sem_as_cargas_do_nome_a_moda_nao_ve_a_formula`: com as cargas do
  valor da letra, a moda é a palavra toda falsa, a mesma para toda fórmula, e ela não é Nome de `x₀`.
* ★★★★ `a_lagrangiana_e_o_expoente_do_gibbs` e `os_multiplicadores_das_clausulas_nao_movem_o_nome`:
  com as cargas das violações das cláusulas, o Gibbs da decoerência de multiplicadores `1 + μⱼ` é
  `e^{−L(x, μ)}/Z`, com `L` a Lagrangiana da TGL (`Fronteira418.QWEN`). Com Nome, para todo `μ ≥ 0`
  a moda é o Nome e só os Nomes empatam com ele: os multiplicadores mudam a nitidez, não o lugar.
* ★★★★★ `a_parede_da_decoerencia_na_fita`: decidir, numa máquina TM2 que lê só a fórmula, com
  relógio polinomial, se existe decoerência fiel a um Nome é exatamente a `AFronteira`.

`AFronteira` segue [OPEN]. O que esta rota acrescenta é onde a fronteira está nela: os
multiplicadores positivos saem da decoerência sem hipótese; distintos, só quebrando a simetria da
fórmula (escolhendo um Nome, ou por uma convenção que não é fiel); fiéis, só com o Nome nas taxas.
-/

set_option autoImplicit false
set_option linter.unusedSectionVars false

namespace TGLExt.AParedeDosMultiplicadoresDaDecoerencia

open Matrix Filter Topology
open TGLExt TGLExt.TraducaoTuring Cube418
open TGLExt.ABaseDaConvergencia TGLExt.ADecoerenciaDeDavies TGLExt.OsMultiplicadoresDeLegendre
open TGLExt.OComprimentoDaEmergenciaEliptica TGLExt.OComprimentoDaSelecaoDaTangente
open TGLExt.OComprimentoDaCoordenadaLagrange TGLExt.AParedeDaSelecaoDaTangente

/-! ## 1. Uma letra decoere -/

/-- O banho de uma letra: sobe (`false → true`) com taxa `a`, desce (`true → false`) com taxa `b`. -/
def banhoDaLetra (a b : ℝ) (x y : Bool) : ℝ :=
  if x = false ∧ y = true then a else if x = true ∧ y = false then b else 0

/-- O multiplicador da letra: `log(b/a)`. -/
noncomputable def multiplicadorDaLetra (a b : ℝ) : ℝ := Real.log (b / a)

/-- O Gibbs de uma letra de multiplicador `μ`. -/
noncomputable def gibbsDaLetra (μ : ℝ) : Bool → ℝ :=
  OsMultiplicadoresDeLegendre.gibbs (umaCarga cargaDaLetra) (escalar μ)

theorem o_banho_da_letra_e_nao_negativo {a b : ℝ} (ha : 0 < a) (hb : 0 < b) (x y : Bool) :
    0 ≤ banhoDaLetra a b x y := by
  unfold banhoDaLetra
  split_ifs <;> linarith

theorem o_banho_da_letra_abre_tudo {a b : ℝ} (ha : 0 < a) (hb : 0 < b) :
    TodasAbertas (banhoDaLetra a b) := by
  intro x y hxy
  cases x <;> cases y <;> simp_all [banhoDaLetra]

/-- ★★★ O banho da letra cumpre o balanço detalhado com o Gibbs de multiplicador `log(b/a)`. -/
theorem o_banho_da_letra_cumpre_o_balanco {a b : ℝ} (ha : 0 < a) (hb : 0 < b) :
    BalancoDetalhado (banhoDaLetra a b) (gibbsDaLetra (multiplicadorDaLetra a b)) := by
  unfold gibbsDaLetra
  rw [o_balanco_do_gibbs]
  have he : Real.exp (-(multiplicadorDaLetra a b)) = a / b := by
    unfold multiplicadorDaLetra
    rw [Real.exp_neg, Real.exp_log (div_pos hb ha), inv_div]
  intro x y
  unfold OsMultiplicadoresDeLegendre.peso
  simp only [expoente_escalar, cargaDaLetra]
  cases x <;> cases y <;> simp [banhoDaLetra, he] <;> field_simp

/-- ★★★★★ A LETRA DECOERE PARA O GIBBS: com `a, b > 0`, toda solução da equação mestra da letra
tende a `tr σ(0)` vezes o Gibbs de multiplicador `log(b/a)`. -/
theorem a_letra_decoere_para_o_gibbs (e : Bool → ℝ) {a b : ℝ} (ha : 0 < a) (hb : 0 < b)
    (σ : ℝ → Matrix Bool Bool ℂ) (hσ : Solucao (hamiltoniano e) (saltos (banhoDaLetra a b)) σ)
    (p q : Bool) :
    Tendsto (fun t => σ t p q) atTop
      (𝓝 ((trace (σ 0) • estadoDiagonal (gibbsDaLetra (multiplicadorDaLetra a b))) p q)) :=
  a_decoerencia_vai_ao_estado_de_balanco e (banhoDaLetra a b) (o_banho_da_letra_e_nao_negativo ha hb)
    (o_banho_da_letra_abre_tudo ha hb) _ (OsMultiplicadoresDeLegendre.gibbs_pos _ _)
    (OsMultiplicadoresDeLegendre.gibbs_soma_um _ _)
    (o_banho_da_letra_cumpre_o_balanco ha hb) σ hσ p q

/-- A média final da letra é `a/(a + b)`. -/
theorem a_media_final_da_letra {a b : ℝ} (ha : 0 < a) (hb : 0 < b) :
    mediaDaLetra (multiplicadorDaLetra a b) = a / (a + b) := by
  unfold mediaDaLetra multiplicadorDaLetra
  rw [Real.exp_log (div_pos hb ha)]
  field_simp

/-- ★★★★ O multiplicador da letra é o conjugado de Legendre da média final: `μ = h′(a/(a+b))`. -/
theorem o_multiplicador_da_letra_e_a_legendre_da_media_final {a b : ℝ} (ha : 0 < a) (hb : 0 < b) :
    multiplicadorDaLetra a b = multiplicadorDaMedia (a / (a + b)) ∧
    HasDerivAt Real.binEntropy (multiplicadorDaLetra a b) (a / (a + b)) := by
  have hu0 : 0 < a / (a + b) := div_pos ha (by linarith)
  have hu1 : a / (a + b) < 1 := by rw [div_lt_one (by linarith)]; linarith
  have h : multiplicadorDaLetra a b = multiplicadorDaMedia (a / (a + b)) := by
    rw [← a_media_final_da_letra ha hb, o_multiplicador_da_media]
  exact ⟨h, h ▸ o_multiplicador_e_a_derivada_da_entropia_binaria hu0 hu1⟩

/-- ★★★★ O multiplicador é positivo exatamente quando a letra desce mais do que sobe, isto é,
quando a média final fica abaixo do meio. -/
theorem positivo_sse_desce_mais_que_sobe {a b : ℝ} (ha : 0 < a) (hb : 0 < b) :
    (0 < multiplicadorDaLetra a b ↔ a < b) ∧ (a < b ↔ a / (a + b) < 1 / 2) := by
  constructor
  · unfold multiplicadorDaLetra
    rw [Real.log_pos_iff (div_pos hb ha).le, one_lt_div ha]
  · rw [div_lt_iff₀ (by linarith)]
    constructor <;> intro h <;> linarith

/-! ## 2. As letras: a coordenada de Lagrange vinda da decoerência -/

variable {n : ℕ}

/-- Os multiplicadores das letras, cada uma com o seu banho `(a i, b i)`. -/
noncomputable def multiplicadores (a b : Fin n → ℝ) : Fin n → ℝ :=
  fun i => multiplicadorDaLetra (a i) (b i)

/-- A coordenada de Lagrange lida nas taxas. -/
noncomputable def coordenadaDasTaxas (a b : Fin n → ℝ) : Fin n → ℝ :=
  fun i => zLagrange (multiplicadores a b i)

/-- O banho que desce mais do que sobe em toda letra. -/
def BanhoFrio (a b : Fin n → ℝ) : Prop := ∀ i, 0 < a i ∧ a i < b i

theorem multiplicadores_pos {a b : Fin n → ℝ} (h : BanhoFrio a b) (i : Fin n) :
    0 < multiplicadores a b i :=
  (positivo_sse_desce_mais_que_sobe (h i).1 (by linarith [(h i).1, (h i).2])).1.mpr (h i).2

/-- ★★★★ Multiplicadores distintos ⇔ razões `b/a` distintas ⇔ médias finais distintas. -/
theorem distintos_sse_razoes_distintas {a b : Fin n → ℝ} (h : BanhoFrio a b) :
    (Function.Injective (multiplicadores a b) ↔ Function.Injective fun i => b i / a i) ∧
    (Function.Injective (multiplicadores a b) ↔ Function.Injective fun i => a i / (a i + b i)) := by
  have hr : ∀ i, 0 < b i / a i := fun i => div_pos (by linarith [(h i).1, (h i).2]) (h i).1
  have h1 : Function.Injective (multiplicadores a b) ↔ Function.Injective fun i => b i / a i := by
    constructor
    · intro hi i j hij
      apply hi
      unfold multiplicadores multiplicadorDaLetra
      simp only [hij]
    · intro hi i j hij
      apply hi
      exact Real.log_injOn_pos (hr i) (hr j) hij
  refine ⟨h1, h1.trans ?_⟩
  -- a média final é `1/(1 + b/a)`, estritamente decrescente na razão
  have hm : ∀ i, a i / (a i + b i) = 1 / (1 + b i / a i) := by
    intro i
    have := (h i).1
    field_simp
  constructor
  · intro hi i j hij
    apply hi
    have hij' : a i / (a i + b i) = a j / (a j + b j) := hij
    rw [hm, hm] at hij'
    have hi' : 0 < 1 + b i / a i := by linarith [hr i]
    have hj' : 0 < 1 + b j / a j := by linarith [hr j]
    field_simp at hij'
    linarith
  · intro hi i j hij
    apply hi
    have hij' : b i / a i = b j / a j := hij
    show a i / (a i + b i) = a j / (a j + b j)
    rw [hm, hm, hij']

/-- ★★★★★ A DECOERÊNCIA DÁ A COORDENADA INTERIOR: banho frio em toda letra e razões distintas dão
multiplicadores positivos e distintos, e a coordenada de Lagrange lida nas taxas cumpre
`CoordenadaInterior`. -/
theorem a_decoerencia_da_a_coordenada_interior [NeZero n] {a b : Fin n → ℝ} (h : BanhoFrio a b)
    (hd : Function.Injective fun i => b i / a i) :
    CoordenadaInterior (coordenadaDasTaxas a b) :=
  coordenada_dos_multiplicadores (multiplicadores a b) (multiplicadores_pos h)
    ((distintos_sse_razoes_distintas h).1.mpr hd)

/-- ★★★★ O índice da tangente lido nas taxas é a letra de menor razão `b/a`: a mais morna, a de
média final mais perto do meio. -/
theorem o_indice_da_tangente_e_a_letra_mais_morna [NeZero n] {a b : Fin n → ℝ} (h : BanhoFrio a b)
    (hd : Function.Injective fun i => b i / a i) (j : Fin n) :
    b (indiceDaTangente (coordenadaDasTaxas a b) (a_decoerencia_da_a_coordenada_interior h hd)) /
      a (indiceDaTangente (coordenadaDasTaxas a b) (a_decoerencia_da_a_coordenada_interior h hd))
      ≤ b j / a j := by
  have hle := indiceDaTangente_e_menor_multiplicador (multiplicadores a b) (multiplicadores_pos h)
    ((distintos_sse_razoes_distintas h).1.mpr hd) j
  have hr : ∀ i, 0 < b i / a i := fun i => div_pos (by linarith [(h i).1, (h i).2]) (h i).1
  unfold multiplicadores multiplicadorDaLetra at hle
  exact (Real.log_le_log_iff (hr _) (hr j)).mp hle

/-! ## 3. Parede da simetria -/

/-- ★★★★ Letras com o mesmo banho têm o mesmo multiplicador; com o mesmo banho em toda letra e duas
letras ou mais, não há `CoordenadaInterior`. -/
theorem o_banho_igual_iguala_os_multiplicadores (a b : Fin n → ℝ) {i j : Fin n}
    (ha : a i = a j) (hb : b i = b j) : multiplicadores a b i = multiplicadores a b j ∧
    (i ≠ j → ¬ CoordenadaInterior (coordenadaDasTaxas a b)) := by
  have hm : multiplicadores a b i = multiplicadores a b j := by
    unfold multiplicadores
    rw [ha, hb]
  refine ⟨hm, fun hij hc => hij (hc.2 ?_)⟩
  unfold coordenadaDasTaxas
  rw [hm]

/-- Renomear uma palavra: a letra `σ i` passa a ter o valor que a letra `i` tinha. -/
def renomeiaPalavra (σ : Equiv.Perm (Fin n)) (x : Fin n → Bool) : Fin n → Bool :=
  fun j => x (σ.symm j)

/-- Renomear um conjunto de palavras. -/
def renomeiaConjunto (σ : Equiv.Perm (Fin n)) (S : Set (Fin n → Bool)) : Set (Fin n → Bool) :=
  renomeiaPalavra σ '' S

/-- Um banho que lê um conjunto de palavras (por exemplo, todos os Nomes de uma fórmula) e respeita
a troca de nomes das letras: renomear as letras no conjunto renomeia as taxas. -/
def BanhoEquivariante (B : Set (Fin n → Bool) → Fin n → ℝ × ℝ) : Prop :=
  ∀ (σ : Equiv.Perm (Fin n)) (S : Set (Fin n → Bool)) (i : Fin n),
    B (renomeiaConjunto σ S) (σ i) = B S i

/-- Um banho que lê os Nomes E um Nome escolhido, e respeita a troca de nomes das letras. -/
def BanhoEquivarianteComUmNome (B : Set (Fin n → Bool) → (Fin n → Bool) → Fin n → ℝ × ℝ) : Prop :=
  ∀ (σ : Equiv.Perm (Fin n)) (S : Set (Fin n → Bool)) (s : Fin n → Bool) (i : Fin n),
    B (renomeiaConjunto σ S) (renomeiaPalavra σ s) (σ i) = B S s i

/-- O conjunto dos Nomes de uma fórmula. -/
def nomesDe (φ : CNF n) : Set (Fin n → Bool) := {x | ∀ C ∈ φ, satisfeita C x = true}

/-- Um conjunto simétrico sob uma troca de letras recebe as mesmas taxas nas letras trocadas. -/
theorem um_conjunto_simetrico_iguala_as_taxas (B : Set (Fin n → Bool) → Fin n → ℝ × ℝ)
    (hB : BanhoEquivariante B) (σ : Equiv.Perm (Fin n)) (S : Set (Fin n → Bool))
    (hS : renomeiaConjunto σ S = S) (i : Fin n) : B S (σ i) = B S i := by
  have h := hB σ S i
  rwa [hS] at h

/-- A fórmula `x₀ ∨ x₁`. -/
def ouDasDuas : CNF 2 := [[⟨0, true⟩, ⟨1, true⟩]]

theorem nomes_de_ouDasDuas (x : Fin 2 → Bool) :
    x ∈ nomesDe ouDasDuas ↔ (x 0 = true ∨ x 1 = true) := by
  simp [nomesDe, ouDasDuas, satisfeita, Literal.vale]

/-- `x₀ ∨ x₁` tem três Nomes: a fórmula é satisfazível e não tem Nome único. -/
theorem ouDasDuas_tem_tres_nomes :
    ![true, false] ∈ nomesDe ouDasDuas ∧ ![false, true] ∈ nomesDe ouDasDuas ∧
    ![true, true] ∈ nomesDe ouDasDuas ∧ ![false, false] ∉ nomesDe ouDasDuas := by
  simp [nomes_de_ouDasDuas]

/-- Os Nomes de `x₀ ∨ x₁` são simétricos sob a troca das duas letras. -/
theorem os_nomes_de_ouDasDuas_sao_simetricos :
    renomeiaConjunto (Equiv.swap 0 1) (nomesDe ouDasDuas) = nomesDe ouDasDuas := by
  ext x
  constructor
  · rintro ⟨y, hy, rfl⟩
    rw [nomes_de_ouDasDuas] at hy ⊢
    simp only [renomeiaPalavra, Equiv.symm_swap, Equiv.swap_apply_left, Equiv.swap_apply_right]
    exact hy.symm
  · intro hx
    refine ⟨renomeiaPalavra (Equiv.swap 0 1) x, ?_, ?_⟩
    · rw [nomes_de_ouDasDuas] at hx ⊢
      simp only [renomeiaPalavra, Equiv.symm_swap, Equiv.swap_apply_left, Equiv.swap_apply_right]
      exact hx.symm
    · funext j
      simp [renomeiaPalavra]

/-- ★★★★★ LER TODOS OS NOMES NÃO SEPARA AS LETRAS: todo banho equivariante que lê o conjunto dos
Nomes de `x₀ ∨ x₁` dá às duas letras as mesmas taxas e o mesmo multiplicador; a coordenada de
Lagrange lida nessas taxas não é interior-injetiva. -/
theorem ler_todos_os_nomes_nao_separa_as_letras (B : Set (Fin 2 → Bool) → Fin 2 → ℝ × ℝ)
    (hB : BanhoEquivariante B) :
    B (nomesDe ouDasDuas) 0 = B (nomesDe ouDasDuas) 1 ∧
    ¬ CoordenadaInterior (coordenadaDasTaxas (fun i => (B (nomesDe ouDasDuas) i).1)
      (fun i => (B (nomesDe ouDasDuas) i).2)) := by
  have h := um_conjunto_simetrico_iguala_as_taxas B hB (Equiv.swap 0 1) (nomesDe ouDasDuas)
    os_nomes_de_ouDasDuas_sao_simetricos 0
  rw [Equiv.swap_apply_left] at h
  refine ⟨h.symm, ?_⟩
  exact (o_banho_igual_iguala_os_multiplicadores _ _ (i := 0) (j := 1)
    (by simp only [h]) (by simp only [h])).2 (by decide)

/-- O banho que lê um Nome escolhido: a letra verdadeira no Nome desce com taxa `3`, a falsa com `2`. -/
def banhoDoNomeEscolhido (_S : Set (Fin n → Bool)) (s : Fin n → Bool) (i : Fin n) : ℝ × ℝ :=
  (1, if s i then 3 else 2)

theorem o_banho_do_nome_escolhido_e_equivariante :
    BanhoEquivarianteComUmNome (banhoDoNomeEscolhido (n := n)) := by
  intro σ S s i
  simp [banhoDoNomeEscolhido, renomeiaPalavra]

/-- ★★★★★ ESCOLHER UM NOME SEPARA AS LETRAS: há um banho equivariante que lê os Nomes e um Nome
escolhido de `x₀ ∨ x₁` e dá multiplicadores positivos e distintos, logo `CoordenadaInterior`. -/
theorem escolher_um_nome_separa_as_letras :
    ∃ B : Set (Fin 2 → Bool) → (Fin 2 → Bool) → Fin 2 → ℝ × ℝ,
      BanhoEquivarianteComUmNome B ∧
      CoordenadaInterior (coordenadaDasTaxas (fun i => (B (nomesDe ouDasDuas) ![true, false] i).1)
        (fun i => (B (nomesDe ouDasDuas) ![true, false] i).2)) := by
  refine ⟨banhoDoNomeEscolhido, o_banho_do_nome_escolhido_e_equivariante, ?_⟩
  apply a_decoerencia_da_a_coordenada_interior
  · intro i
    fin_cases i <;> simp [banhoDoNomeEscolhido]
  · intro i j hij
    fin_cases i <;> fin_cases j <;> simp [banhoDoNomeEscolhido] at hij ⊢

/-! ## 4. A convenção dos rótulos e a fidelidade -/

/-- A coordenada `z` é fiel à palavra `w` e ao Nome `s`: toda discordância acima de toda
concordância. -/
def Fiel (w s : Fin n → Bool) (z : Fin n → ℝ) : Prop :=
  ∀ i j, w i ≠ s i → w j = s j → z j < z i

/-- A convenção dos rótulos: a letra `i` sobe com taxa `1` e desce com taxa `e^{i+1}`. -/
noncomputable def taxasDaConvencao : (Fin n → ℝ) × (Fin n → ℝ) :=
  (fun _ => 1, fun i => Real.exp ((i : ℝ) + 1))

theorem os_multiplicadores_da_convencao (i : Fin n) :
    multiplicadores taxasDaConvencao.1 taxasDaConvencao.2 i = (i : ℝ) + 1 := by
  simp [multiplicadores, multiplicadorDaLetra, taxasDaConvencao]

theorem a_convencao_e_fria : BanhoFrio (taxasDaConvencao (n := n)).1 taxasDaConvencao.2 := by
  intro i
  refine ⟨by simp [taxasDaConvencao], ?_⟩
  simp only [taxasDaConvencao]
  rw [← Real.exp_zero]
  exact Real.exp_lt_exp.mpr (by positivity)

/-- ★★★★ A CONVENÇÃO DOS RÓTULOS SEPARA, MAS NÃO É FIEL: para todo `n ≥ 1` ela dá
`CoordenadaInterior` sem ler fórmula nenhuma; e há palavra e Nome de duas letras em que a
coordenada dela não é fiel. -/
theorem a_convencao_dos_rotulos_separa_mas_nao_e_fiel :
    (∀ (m : ℕ) [NeZero m],
      CoordenadaInterior (coordenadaDasTaxas (taxasDaConvencao (n := m)).1 taxasDaConvencao.2)) ∧
    ∃ (w s : Fin 2 → Bool), s ∈ nomesDe ouDasDuas ∧
      ¬ Fiel w s (coordenadaDasTaxas (taxasDaConvencao (n := 2)).1 taxasDaConvencao.2) := by
  refine ⟨fun m _ => a_decoerencia_da_a_coordenada_interior a_convencao_e_fria ?_, ?_⟩
  · intro i j hij
    simp only [taxasDaConvencao, div_one] at hij
    have h := Real.exp_injective hij
    exact Fin.ext (by exact_mod_cast (add_right_cancel h))
  · refine ⟨![true, true], ![false, true], by simp [nomes_de_ouDasDuas], fun hf => ?_⟩
    have h := hf 0 1 (by decide) (by decide)
    unfold coordenadaDasTaxas at h
    rw [os_multiplicadores_da_convencao, os_multiplicadores_da_convencao] at h
    have h0 : (0 : ℝ) < ((0 : Fin 2) : ℝ) + 1 := by norm_num
    have hmono := zLagrange_estritamente_crescente_em h0
      (show (0 : ℝ) < ((1 : Fin 2) : ℝ) + 1 by norm_num)
      (show ((0 : Fin 2) : ℝ) + 1 < ((1 : Fin 2) : ℝ) + 1 by norm_num)
    linarith

/-! ## 5. Fidelidade é o Nome nas taxas -/

/-- ★★★★★ AS TAXAS FIÉIS ESCREVEM O NOME: se a coordenada lida nas taxas é fiel à palavra `w` e ao
Nome `s`, então o Nome sai de um corte nos multiplicadores, a partir da palavra. -/
theorem as_taxas_fieis_escrevem_o_nome (a b : Fin n → ℝ) (w s : Fin n → Bool)
    (hf : Fiel w s (coordenadaDasTaxas a b)) :
    ∃ t : ℝ, (fun i => if t < coordenadaDasTaxas a b i then !w i else w i) = s :=
  o_nome_sai_do_corte s w (coordenadaDasTaxas a b) hf

theorem zLagrange_um : zLagrange 1 = 1 / 2 := by norm_num [zLagrange]

theorem zLagrange_terco : zLagrange (1 / 3) = 1 / 4 := by norm_num [zLagrange]

/-- As taxas `(1, e)` e `(1, e^{1/3})` dão a coordenada `(1/2, 1/4)`. -/
theorem a_coordenada_das_taxas_do_par :
    coordenadaDasTaxas (fun _ : Fin 2 => (1 : ℝ)) ![Real.exp 1, Real.exp (1 / 3)] =
      ![1 / 2, 1 / 4] := by
  funext i
  fin_cases i
  · simp [coordenadaDasTaxas, multiplicadores, multiplicadorDaLetra, zLagrange_um]
  · simp [coordenadaDasTaxas, multiplicadores, multiplicadorDaLetra]
    norm_num [zLagrange]

/-- ★★★★ AS MESMAS TAXAS SERVEM A DOIS NOMES: as taxas `(1, e)` e `(1, e^{1/3})` são frias, de
razões distintas, e a coordenada lida nelas é fiel à mesma palavra e a dois Nomes diferentes. -/
theorem as_mesmas_taxas_servem_a_dois_nomes :
    ∃ (a b : Fin 2 → ℝ) (w s₁ s₂ : Fin 2 → Bool),
      BanhoFrio a b ∧ Function.Injective (fun i => b i / a i) ∧ s₁ ≠ s₂ ∧
      Fiel w s₁ (coordenadaDasTaxas a b) ∧ Fiel w s₂ (coordenadaDasTaxas a b) := by
  refine ⟨fun _ => 1, ![Real.exp 1, Real.exp (1 / 3)], fun _ => true, ![false, true],
    ![false, false], ?_, ?_, ?_, ?_, ?_⟩
  · intro i
    refine ⟨one_pos, ?_⟩
    fin_cases i
    · simp
    · simp
  · intro i j hij
    fin_cases i <;> fin_cases j
    · rfl
    · simp at hij
    · simp at hij
    · rfl
  · intro h
    have := congrFun h 1
    simp at this
  · rw [a_coordenada_das_taxas_do_par]
    intro i j hi hj
    fin_cases i <;> fin_cases j
    · exact absurd hj (by decide)
    · show (1 / 4 : ℝ) < 1 / 2
      norm_num
    · exact absurd hi (by decide)
    · exact absurd hi (by decide)
  · rw [a_coordenada_das_taxas_do_par]
    intro i j hi hj
    fin_cases i <;> fin_cases j <;> exact absurd hj (by decide)

/-- ★★★★ A DECOERÊNCIA NÃO DÁ A QUEDA ESTRITA: há fórmula, palavra e taxas frias de razões distintas
em que inverter a letra da tangente lida nas taxas sobe o custo de `1` para `2`. -/
theorem a_decoerencia_nao_da_a_queda_estrita :
    ∃ (φ : CNF 2) (w : Fin 2 → Bool) (a b : Fin 2 → ℝ) (h : BanhoFrio a b)
      (hd : Function.Injective fun i => b i / a i),
      custoCNF φ w = 1 ∧
      custoCNF φ (inverteLetra w (indiceDaTangente (coordenadaDasTaxas a b)
        (a_decoerencia_da_a_coordenada_interior h hd))) = 2 := by
  have hfrio : BanhoFrio (fun _ : Fin 2 => (1 : ℝ)) ![Real.exp (1 / 3), Real.exp 1] := by
    intro i
    refine ⟨one_pos, ?_⟩
    fin_cases i
    · simp
    · simp
  have hdist : Function.Injective
      (fun i => (![Real.exp (1 / 3), Real.exp 1] : Fin 2 → ℝ) i / (fun _ : Fin 2 => (1 : ℝ)) i) := by
    intro i j hij
    fin_cases i <;> fin_cases j
    · rfl
    · simp at hij
    · simp at hij
    · rfl
  have hz : coordenadaDasTaxas (fun _ : Fin 2 => (1 : ℝ)) ![Real.exp (1 / 3), Real.exp 1] =
      ![1 / 4, 1 / 2] := by
    funext i
    fin_cases i
    · simp [coordenadaDasTaxas, multiplicadores, multiplicadorDaLetra]
      norm_num [zLagrange]
    · simp [coordenadaDasTaxas, multiplicadores, multiplicadorDaLetra, zLagrange_um]
  refine ⟨[[⟨0, true⟩], [⟨1, true⟩]], ![true, false], _, _, hfrio, hdist, by decide, ?_⟩
  have hc : CoordenadaInterior (![1 / 4, 1 / 2] : Fin 2 → ℝ) :=
    par_interior (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
  have hidx : indiceDaTangente (coordenadaDasTaxas (fun _ : Fin 2 => (1 : ℝ))
      ![Real.exp (1 / 3), Real.exp 1]) (a_decoerencia_da_a_coordenada_interior hfrio hdist) = 0 := by
    have key : ∀ (z : Fin 2 → ℝ) (hz' : CoordenadaInterior z), z = ![1 / 4, 1 / 2] →
        indiceDaTangente z hz' = 0 := by
      intro z hz' hzeq
      subst hzeq
      exact indice_do_par' hz' (by norm_num)
    exact key _ _ hz
  rw [hidx]
  decide

/-! ## 6. O estado final e as cargas -/

/-- A carga de discordância de um Nome `s` na letra `i`. -/
def cargaDoNome (s : Fin n → Bool) (i : Fin n) (w : Fin n → Bool) : ℝ := if w i = s i then 0 else 1

/-- A carga do valor da letra `i` (não lê fórmula nem Nome). -/
def cargaDoValor (i : Fin n) (w : Fin n → Bool) : ℝ := if w i = true then 1 else 0

/-- ★★★★ COM AS CARGAS DO NOME O ESTADO FINAL É O NOME: com as cargas de discordância de `s` e
multiplicadores positivos, `s` é a única moda do Gibbs. -/
theorem com_as_cargas_do_nome_o_estado_final_e_o_nome (s : Fin n → Bool) (μ : Fin n → ℝ)
    (hμ : ∀ i, 0 < μ i) (w : Fin n → Bool) (hw : w ≠ s) :
    OsMultiplicadoresDeLegendre.gibbs (cargaDoNome s) μ w <
      OsMultiplicadoresDeLegendre.gibbs (cargaDoNome s) μ s := by
  have hs0 : OsMultiplicadoresDeLegendre.expoente (cargaDoNome s) μ s = 0 := by
    simp [OsMultiplicadoresDeLegendre.expoente, cargaDoNome]
  obtain ⟨i, hi⟩ : ∃ i, w i ≠ s i := by
    by_contra h
    push Not at h
    exact hw (funext h)
  have hpos : 0 < OsMultiplicadoresDeLegendre.expoente (cargaDoNome s) μ w := by
    unfold OsMultiplicadoresDeLegendre.expoente
    have hterm : ∀ j ∈ Finset.univ, 0 ≤ μ j * cargaDoNome s j w := by
      intro j _
      unfold cargaDoNome
      split_ifs
      · simp
      · simpa using (hμ j).le
    have hi' : 0 < μ i * cargaDoNome s i w := by simp [cargaDoNome, hi, hμ i]
    exact lt_of_lt_of_le hi' (Finset.single_le_sum hterm (Finset.mem_univ i))
  unfold OsMultiplicadoresDeLegendre.gibbs
  apply div_lt_div_of_pos_right _ (OsMultiplicadoresDeLegendre.particao_pos _ _)
  unfold OsMultiplicadoresDeLegendre.peso
  rw [hs0]
  exact Real.exp_lt_exp.mpr (by linarith)

/-- ★★★ SEM AS CARGAS DO NOME A MODA NÃO VÊ A FÓRMULA: com as cargas do valor da letra e
multiplicadores positivos, a única moda é a palavra toda falsa, a mesma para toda fórmula; para
`n ≥ 1` ela não é Nome da fórmula `x₀`. -/
theorem sem_as_cargas_do_nome_a_moda_nao_ve_a_formula [NeZero n] (μ : Fin n → ℝ)
    (hμ : ∀ i, 0 < μ i) :
    (∀ w : Fin n → Bool, w ≠ (fun _ => false) →
      OsMultiplicadoresDeLegendre.gibbs cargaDoValor μ w <
        OsMultiplicadoresDeLegendre.gibbs cargaDoValor μ (fun _ => false)) ∧
    (fun _ => false) ∉ nomesDe ([[⟨0, true⟩]] : CNF n) := by
  have hval : cargaDoValor (n := n) = cargaDoNome (fun _ => false) := by
    funext i w
    unfold cargaDoValor cargaDoNome
    cases w i <;> simp
  refine ⟨fun w hw => ?_, ?_⟩
  · rw [hval]
    exact com_as_cargas_do_nome_o_estado_final_e_o_nome _ μ hμ w hw
  · simp [nomesDe, satisfeita, Literal.vale]

/-! ## 7. A Lagrangiana da TGL é o expoente do Gibbs das cláusulas -/

section Lagrangiana

open Fronteira418.QWEN

/-- As cargas das cláusulas: a violação de cada cláusula da fórmula. -/
noncomputable def cargasDasClausulas (φ : CNF n) : Fin φ.length → (Fin n → Bool) → ℝ :=
  fun j x => custoClausula φ j x

/-- ★★★★ A LAGRANGIANA DA TGL É O EXPOENTE DO GIBBS DAS CLÁUSULAS: com as cargas das violações das
cláusulas e multiplicadores `1 + μⱼ`, o expoente do Gibbs é `L(x, μ) = Σⱼ cⱼ(x)(1 + μⱼ cⱼ(x))`. -/
theorem a_lagrangiana_e_o_expoente_do_gibbs (φ : CNF n) (μ : Fin φ.length → ℝ)
    (x : Fin n → Bool) :
    OsMultiplicadoresDeLegendre.expoente (cargasDasClausulas φ) (fun j => 1 + μ j) x = lagrangiana φ x μ := by
  unfold OsMultiplicadoresDeLegendre.expoente lagrangiana termo termoAbstrato cargasDasClausulas
  refine Finset.sum_congr rfl fun j _ => ?_
  rcases custoClausula_mem φ j x with h | h <;> rw [h] <;> ring

/-- ★★★★ OS MULTIPLICADORES DAS CLÁUSULAS NÃO MOVEM O NOME: se `s` é Nome, para todo `μ ≥ 0` o Gibbs
da Lagrangiana tem peso máximo em `s`, e uma palavra empata com `s` exatamente quando também é
Nome. A decoerência escolhe a nitidez (os multiplicadores), não o lugar da moda: o lugar é o Nome. -/
theorem os_multiplicadores_das_clausulas_nao_movem_o_nome (φ : CNF n) (μ : Fin φ.length → ℝ)
    (hμ : ∀ j, 0 ≤ μ j) (s : Fin n → Bool) (hs : ∀ C ∈ φ, satisfeita C s = true)
    (x : Fin n → Bool) :
    OsMultiplicadoresDeLegendre.gibbs (cargasDasClausulas φ) (fun j => 1 + μ j) x ≤
        OsMultiplicadoresDeLegendre.gibbs (cargasDasClausulas φ) (fun j => 1 + μ j) s ∧
      (OsMultiplicadoresDeLegendre.gibbs (cargasDasClausulas φ) (fun j => 1 + μ j) x =
          OsMultiplicadoresDeLegendre.gibbs (cargasDasClausulas φ) (fun j => 1 + μ j) s ↔
        ∀ C ∈ φ, satisfeita C x = true) := by
  have hZ := OsMultiplicadoresDeLegendre.particao_pos (cargasDasClausulas φ) (fun j => 1 + μ j)
  have hs0 : lagrangiana φ s μ = 0 := (lagrangiana_eq_zero_iff φ s μ hμ).mpr hs
  have hx0 := lagrangiana_nonneg φ x μ hμ
  have hpeso : ∀ y, OsMultiplicadoresDeLegendre.peso (cargasDasClausulas φ) (fun j => 1 + μ j) y =
      Real.exp (-(lagrangiana φ y μ)) := by
    intro y
    unfold OsMultiplicadoresDeLegendre.peso
    rw [a_lagrangiana_e_o_expoente_do_gibbs]
  unfold OsMultiplicadoresDeLegendre.gibbs
  rw [hpeso, hpeso, hs0, neg_zero]
  constructor
  · apply div_le_div_of_nonneg_right _ hZ.le
    exact Real.exp_le_exp.mpr (by linarith)
  · rw [div_left_inj' hZ.ne', Real.exp_eq_exp, neg_eq_zero]
    exact lagrangiana_eq_zero_iff φ x μ hμ

end Lagrangiana

/-! ## 8. Na fita -/

section Fita

open TGLExt.APonteAoTM2 TGLExt.AFronteiraNaLinguaClassica TGLExt.OQueSeparaDaFronteira
open TGLExt.PonteCookLevin TGLExt.AParedeDoPuxao

/-- Existe decoerência fiel a um Nome: um Nome, uma palavra e um banho frio, de razões distintas,
cuja coordenada é fiel à palavra e ao Nome. -/
def DecoerenciaFiel (φ : CNF n) : Prop :=
  ∃ (s w : Fin n → Bool) (a b : Fin n → ℝ), EhNome φ s ∧ BanhoFrio a b ∧
    Function.Injective (fun i => b i / a i) ∧ Fiel w s (coordenadaDasTaxas a b)

/-- ★★★★ Existir decoerência fiel a um Nome é a fórmula ter Nome. -/
theorem a_decoerencia_fiel_e_o_sat (φ : CNF n) : DecoerenciaFiel φ ↔ SAT φ := by
  constructor
  · rintro ⟨s, -, -, -, hs, -⟩
    exact ⟨s, hs⟩
  · rintro ⟨s, hs⟩
    refine ⟨s, s, taxasDaConvencao.1, taxasDaConvencao.2, hs, a_convencao_e_fria, ?_, ?_⟩
    · intro i j hij
      simp only [taxasDaConvencao, div_one] at hij
      have h := Real.exp_injective hij
      exact Fin.ext (by exact_mod_cast (add_right_cancel h))
    · intro i _ hi _
      exact absurd rfl hi

/-- Na fórmula crua da fita: existe decoerência fiel a um Nome. -/
def decoereFielNaFita (f : List (List (ℕ × Bool))) : Prop := DecoerenciaFiel (paraCNF f)

/-- ★★★★ Na fita, existir decoerência fiel a um Nome é a fórmula ser satisfazível. -/
theorem decoerencia_fiel_na_fita_e_satisfazivel (f : List (List (ℕ × Bool))) :
    decoereFielNaFita f ↔ satisfazivel f :=
  (a_decoerencia_fiel_e_o_sat _).trans
    ((sat_cru_sse_sat f).symm.trans (ATetelestaiNaTM2.satisfazivel_iff_satcru f).symm)

/-- ★★★★★ A PAREDE DA DECOERÊNCIA NA FITA: uma máquina TM2 que lê só a fórmula e diz, com relógio
polinomial, se existe decoerência fiel a um Nome é exatamente a `AFronteira`. -/
theorem a_parede_da_decoerencia_na_fita :
    (∃ σ : List (List (ℕ × Bool)) → Bool, (∀ f, σ f = true ↔ decoereFielNaFita f) ∧
      ∃ h : Turing.TM2ComputableInTime codificaSoFormula codificaSaida σ,
        RelogioPolinomial h.time) ↔ AFronteira := by
  simp_rw [decoerencia_fiel_na_fita_e_satisfazivel]
  exact AFronteiraComoClausulaVazia.o_seletor_na_fita_e_a_fronteira

end Fita

/-! ## 9. Síntese -/

/-- ★★★★★ SÍNTESE: A DECOERÊNCIA GERA OS MULTIPLICADORES; A DISTINÇÃO É A ESCOLHA DE UM NOME; A
FIDELIDADE É O NOME NAS TAXAS. Toda letra que desce mais do que sobe decoere para um Gibbs de
multiplicador positivo `μ = h′(u)`; razões distintas dão `CoordenadaInterior`; ler todos os Nomes de
`x₀ ∨ x₁` não separa as letras, escolher um separa; taxas fiéis escrevem o Nome; as mesmas taxas
servem a dois Nomes; e decidir na fita se há decoerência fiel é a `AFronteira`, que segue [OPEN]. -/
theorem a_parede_dos_multiplicadores_da_decoerencia :
    (∀ a b : ℝ, 0 < a → a < b →
      0 < multiplicadorDaLetra a b ∧
      HasDerivAt Real.binEntropy (multiplicadorDaLetra a b) (a / (a + b))) ∧
    (∀ (m : ℕ) [NeZero m] (a b : Fin m → ℝ), BanhoFrio a b →
      Function.Injective (fun i => b i / a i) → CoordenadaInterior (coordenadaDasTaxas a b)) ∧
    (∀ B : Set (Fin 2 → Bool) → Fin 2 → ℝ × ℝ, BanhoEquivariante B →
      B (nomesDe ouDasDuas) 0 = B (nomesDe ouDasDuas) 1) ∧
    (∃ B : Set (Fin 2 → Bool) → (Fin 2 → Bool) → Fin 2 → ℝ × ℝ,
      BanhoEquivarianteComUmNome B ∧
      CoordenadaInterior (coordenadaDasTaxas (fun i => (B (nomesDe ouDasDuas) ![true, false] i).1)
        (fun i => (B (nomesDe ouDasDuas) ![true, false] i).2))) ∧
    (∀ (m : ℕ) (a b : Fin m → ℝ) (w s : Fin m → Bool), Fiel w s (coordenadaDasTaxas a b) →
      ∃ t : ℝ, (fun i => if t < coordenadaDasTaxas a b i then !w i else w i) = s) ∧
    (∃ (a b : Fin 2 → ℝ) (w s₁ s₂ : Fin 2 → Bool),
      BanhoFrio a b ∧ Function.Injective (fun i => b i / a i) ∧ s₁ ≠ s₂ ∧
      Fiel w s₁ (coordenadaDasTaxas a b) ∧ Fiel w s₂ (coordenadaDasTaxas a b)) ∧
    ((∃ σ : List (List (ℕ × Bool)) → Bool, (∀ f, σ f = true ↔ decoereFielNaFita f) ∧
      ∃ h : Turing.TM2ComputableInTime AFronteiraNaLinguaClassica.codificaSoFormula
          APonteAoTM2.codificaSaida σ,
        OQueSeparaDaFronteira.RelogioPolinomial h.time) ↔ AFronteiraNaLinguaClassica.AFronteira) :=
  ⟨fun a b ha hab => ⟨(positivo_sse_desce_mais_que_sobe ha (by linarith)).1.mpr hab,
      (o_multiplicador_da_letra_e_a_legendre_da_media_final ha (by linarith)).2⟩,
    fun _ _ _ _ h hd => a_decoerencia_da_a_coordenada_interior h hd,
    fun B hB => (ler_todos_os_nomes_nao_separa_as_letras B hB).1,
    escolher_um_nome_separa_as_letras,
    fun _ a b w s hf => as_taxas_fieis_escrevem_o_nome a b w s hf,
    as_mesmas_taxas_servem_a_dois_nomes,
    a_parede_da_decoerencia_na_fita⟩

#print axioms a_letra_decoere_para_o_gibbs
#print axioms o_multiplicador_da_letra_e_a_legendre_da_media_final
#print axioms a_decoerencia_da_a_coordenada_interior
#print axioms ler_todos_os_nomes_nao_separa_as_letras
#print axioms escolher_um_nome_separa_as_letras
#print axioms a_convencao_dos_rotulos_separa_mas_nao_e_fiel
#print axioms as_taxas_fieis_escrevem_o_nome
#print axioms as_mesmas_taxas_servem_a_dois_nomes
#print axioms a_decoerencia_nao_da_a_queda_estrita
#print axioms com_as_cargas_do_nome_o_estado_final_e_o_nome
#print axioms os_multiplicadores_das_clausulas_nao_movem_o_nome
#print axioms a_parede_da_decoerencia_na_fita
#print axioms a_parede_dos_multiplicadores_da_decoerencia

end TGLExt.AParedeDosMultiplicadoresDaDecoerencia
