import TGLExt.AEscolhaDaOrdemNaoMoveAFronteira
import TGLExt.OSeparadorDoGrafo

set_option autoImplicit false

/-!
# Os teoremas da casa do Qwen: o que é teorema e onde está a parede

Operador (31/12/2026): «precisamos provar os teoremas do qwen tb».

O pacote do Qwen (PR 1 do repositório QWEN, módulos de 31/12) deixou como `axiom … : True` os passos da
rota «casa → eco → D_casa → decomposição → D_final → P = NP». Aqui cada um vira teorema sobre as
definições DELE (a máquina `maquinaT`, o eco `gerarEco`, `estaNaCasa`, `LerCurva`, `construirGrafo`,
`D_final`), escritas como ele as escreveu, ou vira parede em teorema. Sem axioma novo.

Codificação do Qwen (a da `maquinaT`): o literal `ℓ` fala da variável `ℓ / 2` com o valor `ℓ % 2 == 1`;
`numVars = (maior literal) + 1`. `traduzQwen` leva a fórmula dele à fórmula crua da fronteira.

| axioma do Qwen | aqui |
|---|---|
| `EstaNaCasa.estaNaCasa_eh_polinomial` | `o_eco_tem_tamanho_quadratico`; parede `o_eco_cresce_com_o_rotulo` |
| `EstaNaCasa.estaNaCasa_correto` | parede `a_casa_le_o_rotulo`, `estar_na_casa_nao_fala_de_sat` |
| `LerCurva.LerCurva_decide_SAT` | paredes `a_leitura_da_curva_do_qwen_nao_decide`, `nenhuma_leitura_do_eco_decide` |
| `LerCurva/CasaSemDiagonal.D_casa_eh_polinomial` | `dCasa_e_a_fita` (uma verificação da palavra tudo-verdade) |
| `LerCurva/CasaSemDiagonal.D_casa_decide_SAT` | `dCasa_iff`, `dCasa_e_correto_quando_diz_sim`; parede `o_contraexemplo_do_d_casa` |
| `Decomposicao.D_decomposicao_decide_SAT` | `a_decomposicao_preserva_o_veredito`, `as_pecas_preservam_o_veredito` |
| `Decomposicao.D_decomposicao_eh_polinomial` | parede `ligaTudo_so_se_parte_no_vazio` com `decideSAT_ligaTudo` |
| `Decomposicao_Completa` (`noLoops`, `sorry`) | `o_grafo_do_qwen_nao_tem_laco` |
| `Decomposicao_Completa` (`symmetric`, `sorry`) | parede `o_grafo_do_qwen_nao_e_simetrico` |
| `Integracao.D_final_*_quando_Casa` | `dFinal_sim_e_certo`; parede `o_decisor_final_erra_dentro_da_casa` |
| `PEqualsNP.selectorIsPolynomial`, `eliminationIsPolynomial` | `o_seletor_e_a_eliminacao` (selado: a largura é o preço) |
| `PEqualsNP.satInP_TGL` | `sat_em_p_e_a_fronteira`; parede `a_leitura_tudo_verdade_nao_e_o_decisor` |

O que se vê, nas quatro línguas, em uma linha cada:
* TGL: o eco da máquina do Qwen guarda só o NÚMERO de variáveis; o Nome não passa por ele.
* Linguística: `estaNaCasa` lê o rótulo (o nome das letras), não a frase.
* Teológica: a casa não se acha contando cômodos; quem lê só a planta não vê quem mora.
* Jurídica: o veredito do `D_casa` é válido quando diz «sim»; quando diz «não», falta prova.

`AFronteira` não se move: a rota do Qwen fica em `sat_em_p_e_a_fronteira`. Estatuto: [OPEN].
-/

namespace Fronteira418.QWEN.CasaDoQwen

open TGLExt.PonteCookLevin TGLExt.APonteAoTM2 TGLExt.AFronteiraNaLinguaClassica
open TGLExt.OSeparadorDoGrafo (usa usa_de_literal verifica_append verifica_mono lido_esta_na_fita
  sem_separador_o_sentido_e_produto o_bit_do_sentido_e_o_produto)

/-! ## 0. A língua do Qwen e a ponte para a fórmula crua -/

/-- [DEF] A fórmula do Qwen: cláusulas de literais codificados em `ℕ`. -/
abbrev FormulaQwen := List (List ℕ)

/-- [DEF] O literal do Qwen: `ℓ` é a variável `ℓ / 2` com o valor `ℓ % 2 == 1`. -/
def literalQwen (ℓ : ℕ) : ℕ × Bool := (ℓ / 2, ℓ % 2 == 1)

/-- [DEF] A fórmula do Qwen escrita na fita da fronteira. -/
def traduzQwen (f : FormulaQwen) : FormulaCrua := f.map fun C => C.map literalQwen

/-- [DEF] O maior literal (`0` se não há literal). -/
def maiorLiteral (f : FormulaQwen) : ℕ := f.flatten.foldr max 0

/-- [DEF] O `numVars` do Qwen: maior literal mais um. -/
def numVarsQwen (f : FormulaQwen) : ℕ := maiorLiteral f + 1

/-- [DEF] O tamanho da fórmula para o Qwen: cláusulas mais literais. -/
def tamanhoQwen (f : FormulaQwen) : ℕ := f.length + f.flatten.length

theorem le_maior_da_lista (l : List ℕ) (a : ℕ) (h : a ∈ l) : a ≤ l.foldr max 0 := by
  induction l with
  | nil => exact absurd h List.not_mem_nil
  | cons b t ih =>
    rw [List.foldr_cons]
    rcases List.mem_cons.mp h with hab | ht
    · rw [hab]
      exact le_max_left _ _
    · exact le_trans (ih ht) (le_max_right _ _)

theorem literal_lt_numVars (f : FormulaQwen) (C : List ℕ) (hC : C ∈ f) (ℓ : ℕ) (hℓ : ℓ ∈ C) :
    ℓ < numVarsQwen f :=
  Nat.lt_succ_of_le (le_maior_da_lista _ _ (List.mem_flatten.mpr ⟨C, hC, hℓ⟩))

theorem variavel_lt_numVars (f : FormulaQwen) (C : List ℕ) (hC : C ∈ f) (ℓ : ℕ) (hℓ : ℓ ∈ C) :
    ℓ / 2 < numVarsQwen f :=
  lt_of_le_of_lt (Nat.div_le_self ℓ 2) (literal_lt_numVars f C hC ℓ hℓ)

/-- Uma cláusula cumprida pela verificação da fita tem um literal lido. -/
theorem clausula_cumprida {F : FormulaCrua} {bs : List Bool} (h : verificaNaFita F bs = true)
    {C : List (ℕ × Bool)} (hC : C ∈ F) : ∃ p ∈ C, bs[p.1]? = some p.2 := by
  unfold verificaNaFita at h
  have h1 : (C.any fun p => (bs[p.1]? == some p.2)) = true := List.all_eq_true.mp h C hC
  obtain ⟨p, hp, hq⟩ := List.any_eq_true.mp h1
  exact ⟨p, hp, beq_iff_eq.mp hq⟩

theorem decideSAT_de_sat {F : FormulaCrua} (h : satisfazivel F) : decideSAT F = true := by
  classical
  unfold decideSAT
  simp only [decide_eq_true_eq]
  exact h

theorem decideSAT_de_insat {F : FormulaCrua} (h : ¬ satisfazivel F) : decideSAT F = false := by
  classical
  unfold decideSAT
  simp only [decide_eq_false_iff_not]
  exact h

/-! ## 1. A máquina `maquinaT` do Qwen e o eco: a curva é finita -/

/-- [DEF] A primeira variável ainda não atribuída (a busca `find` da `maquinaT`). -/
def proximaVar (N : ℕ) (s : List (ℕ × Bool)) : Option ℕ :=
  (List.range N).find? fun v => !((s.map Prod.fst).contains v)

/-- [DEF] As atribuições da `maquinaT`: atribui `true` à primeira variável livre; sem variável livre, para. -/
def maquinaDoQwen (N : ℕ) (s : List (ℕ × Bool)) : List (ℕ × Bool) :=
  match proximaVar N s with
  | none => s
  | some v => s ++ [(v, true)]

/-- [DEF] O estado depois de `k` atribuições: as `k` primeiras variáveis valem `true`. -/
def estadoQwen (k : ℕ) : List (ℕ × Bool) := (List.range k).map fun v => (v, true)

theorem fst_estadoQwen (k : ℕ) : (estadoQwen k).map Prod.fst = List.range k := by
  unfold estadoQwen
  rw [List.map_map]
  exact List.map_id'' (fun _ => rfl) _

theorem comprimento_estado (k : ℕ) : (estadoQwen k).length = k := by
  simp [estadoQwen]

theorem estadoQwen_succ (k : ℕ) : estadoQwen (k + 1) = estadoQwen k ++ [(k, true)] := by
  simp [estadoQwen, List.range_succ]

theorem proximaVar_estado (N k : ℕ) :
    proximaVar N (estadoQwen k) = if k < N then some k else none := by
  unfold proximaVar
  rw [fst_estadoQwen]
  by_cases h : k < N
  · rw [if_pos h, List.find?_range_eq_some]
    refine ⟨?_, List.mem_range.mpr h, ?_⟩
    · simp
    · intro j hj
      simp [hj]
  · rw [if_neg h, List.find?_range_eq_none]
    intro i hi
    have hik : i < k := by omega
    simp [hik]

theorem maquina_no_estado (N k : ℕ) :
    maquinaDoQwen N (estadoQwen k) = if k < N then estadoQwen (k + 1) else estadoQwen k := by
  unfold maquinaDoQwen
  by_cases h : k < N
  · rw [proximaVar_estado, if_pos h, if_pos h, estadoQwen_succ]
    all_goals rfl
  · rw [proximaVar_estado, if_neg h, if_neg h]
    all_goals rfl

/-- ★ **A órbita da máquina do Qwen**: depois de `k` passos, as `min k N` primeiras variáveis valem `true`. -/
theorem orbita_do_qwen (N k : ℕ) : (maquinaDoQwen N)^[k] [] = estadoQwen (min k N) := by
  induction k with
  | zero => simp [estadoQwen]
  | succ k ih =>
    rw [Function.iterate_succ_apply', ih, maquina_no_estado]
    by_cases h : min k N < N
    · rw [if_pos h]
      congr 1
      omega
    · rw [if_neg h]
      congr 1
      omega

/-- ★ **A curva do Qwen é finita** (o campo `finita` da `CasaSemDiagonal`): o ponto fixo chega em `N` passos. -/
theorem a_curva_do_qwen_e_finita (N : ℕ) :
    (maquinaDoQwen N)^[N] [] = (maquinaDoQwen N)^[N + 1] [] := by
  rw [orbita_do_qwen, orbita_do_qwen]
  congr 1
  omega

/-- …e não antes: até `N` cada passo acrescenta uma atribuição. -/
theorem o_ponto_fixo_e_o_primeiro (N k : ℕ) (hk : k < N) :
    (maquinaDoQwen N)^[k] [] ≠ (maquinaDoQwen N)^[k + 1] [] := by
  rw [orbita_do_qwen, orbita_do_qwen]
  intro h
  have hl := congrArg List.length h
  rw [comprimento_estado, comprimento_estado] at hl
  omega

/-- [DEF] O eco do Qwen (`gerarEco` = `curvaDescendente` até o ponto fixo): os estados `s₀, …, s_N`. -/
def ecoQwen (f : FormulaQwen) : List (List (ℕ × Bool)) :=
  (List.range (numVarsQwen f + 1)).map fun i => (maquinaDoQwen (numVarsQwen f))^[i] []

theorem comprimento_do_eco (f : FormulaQwen) : (ecoQwen f).length = numVarsQwen f + 1 := by
  simp [ecoQwen]

/-- O último estado do eco: todas as variáveis valem `true`. -/
theorem o_ultimo_do_eco (f : FormulaQwen) :
    (ecoQwen f).getLast? = some (estadoQwen (numVarsQwen f)) := by
  simp [ecoQwen, List.getLast?_range, orbita_do_qwen]

/-- ★ **O eco tem tamanho quadrático em `numVars`** (o `estaNaCasa_eh_polinomial` do Qwen, no tamanho):
`N + 1` estados, cada um com no máximo `N` atribuições. -/
theorem o_eco_tem_tamanho_quadratico (f : FormulaQwen) :
    (ecoQwen f).length = numVarsQwen f + 1 ∧ ∀ s ∈ ecoQwen f, s.length ≤ numVarsQwen f := by
  refine ⟨comprimento_do_eco f, ?_⟩
  intro s hs
  unfold ecoQwen at hs
  obtain ⟨i, _, rfl⟩ := List.mem_map.mp hs
  rw [orbita_do_qwen, comprimento_estado]
  exact Nat.min_le_right _ _

/-- ★ PAREDE (o eco só depende do número de variáveis): duas fórmulas com o mesmo `numVars` têm o mesmo eco. -/
theorem o_eco_so_depende_do_numero_de_variaveis (f g : FormulaQwen) (h : numVarsQwen f = numVarsQwen g) :
    ecoQwen f = ecoQwen g := by
  unfold ecoQwen
  rw [h]

/-- ★ PAREDE (o eco cresce com o rótulo, não com a fórmula): `[[ℓ]]` tem tamanho `2` e eco de `ℓ + 2`
estados. -/
theorem o_eco_cresce_com_o_rotulo (ℓ : ℕ) :
    tamanhoQwen [[ℓ]] = 2 ∧ (ecoQwen [[ℓ]]).length = ℓ + 2 := by
  refine ⟨by simp [tamanhoQwen], ?_⟩
  rw [comprimento_do_eco]
  show List.foldr max 0 (List.flatten [[ℓ]]) + 1 + 1 = ℓ + 2
  simp only [List.flatten_cons, List.flatten_nil, List.append_nil, List.foldr_cons, List.foldr_nil]
  omega

/-! ## 2. `LerCurva` do Qwen: as cláusulas cumpridas nunca crescem -/

/-- [DEF] O estado completo da `maquinaT`: atribuições e índices das cláusulas cumpridas. -/
structure EstadoQwen where
  atribuicoes : List (ℕ × Bool)
  satisfeitas : List ℕ

/-- [DEF] A leitura de um literal num estado, como a `maquinaT` a escreve. -/
def cumpreQwen (s : List (ℕ × Bool)) (ℓ : ℕ) : Bool :=
  s.any fun p => p.1 == ℓ / 2 && p.2 == (ℓ % 2 == 1)

/-- [DEF] A `maquinaT` inteira: atribui e FILTRA a lista das cumpridas que já existe. -/
def maquinaTQwen (f : FormulaQwen) (N : ℕ) (e : EstadoQwen) : EstadoQwen :=
  match proximaVar N e.atribuicoes with
  | none => e
  | some v =>
    { atribuicoes := e.atribuicoes ++ [(v, true)]
      satisfeitas := e.satisfeitas.filter fun i =>
        (f.getD i []).any fun ℓ => cumpreQwen (e.atribuicoes ++ [(v, true)]) ℓ }

/-- [DEF] `LerCurva` do Qwen: o último estado tem tantas cumpridas quantas cláusulas. -/
def lerCurvaQwen (f : FormulaQwen) (e : EstadoQwen) : Bool := e.satisfeitas.length == f.length

theorem as_atribuicoes_do_qwen (f : FormulaQwen) (N k : ℕ) :
    ((maquinaTQwen f N)^[k] ⟨[], []⟩).atribuicoes = (maquinaDoQwen N)^[k] [] := by
  induction k with
  | zero => rfl
  | succ k ih =>
    rw [Function.iterate_succ_apply', Function.iterate_succ_apply', ← ih]
    generalize (maquinaTQwen f N)^[k] ⟨[], []⟩ = e
    unfold maquinaTQwen maquinaDoQwen
    cases hp : proximaVar N e.atribuicoes <;> rfl

/-- ★ **As cumpridas do Qwen ficam vazias**: o filtro começa da lista vazia e filtra só o que já existe. -/
theorem as_cumpridas_do_qwen_ficam_vazias (f : FormulaQwen) (N k : ℕ) :
    ((maquinaTQwen f N)^[k] ⟨[], []⟩).satisfeitas = [] := by
  induction k with
  | zero => rfl
  | succ k ih =>
    rw [Function.iterate_succ_apply']
    generalize (maquinaTQwen f N)^[k] ⟨[], []⟩ = e at ih ⊢
    unfold maquinaTQwen
    cases hp : proximaVar N e.atribuicoes with
    | none => exact ih
    | some v =>
      show List.filter _ e.satisfeitas = []
      rw [ih, List.filter_nil]

/-- ★ PAREDE (`LerCurva_decide_SAT`): a `LerCurva` do Qwen, no último estado da máquina dele, só diz «sim»
para a fórmula sem cláusulas; `[[1]]` (`x₀`) é satisfazível e ela diz «não». -/
theorem a_leitura_da_curva_do_qwen_nao_decide (f : FormulaQwen) :
    lerCurvaQwen f ((maquinaTQwen f (numVarsQwen f))^[numVarsQwen f] ⟨[], []⟩) = (0 == f.length) ∧
    (lerCurvaQwen [[1]] ((maquinaTQwen [[1]] (numVarsQwen [[1]]))^[numVarsQwen [[1]]] ⟨[], []⟩) = false ∧
      satisfazivel (traduzQwen [[1]])) := by
  refine ⟨?_, ?_, [true], by decide⟩
  · unfold lerCurvaQwen
    rw [as_cumpridas_do_qwen_ficam_vazias]
    all_goals rfl
  · unfold lerCurvaQwen
    rw [as_cumpridas_do_qwen_ficam_vazias]
    all_goals rfl

/-- ★ PAREDE GERAL (nenhuma leitura do eco decide): o eco de `[[1]]` (`x₀`, satisfazível) e o de `[[0],[1]]`
(`¬x₀ ∧ x₀`, insatisfazível) são o mesmo. -/
theorem nenhuma_leitura_do_eco_decide (L : List (List (ℕ × Bool)) → Bool) :
    ¬ ∀ f : FormulaQwen, L (ecoQwen f) = decideSAT (traduzQwen f) := by
  intro hL
  have hsat : decideSAT (traduzQwen [[1]]) = true := decideSAT_de_sat ⟨[true], by decide⟩
  have hins : decideSAT (traduzQwen [[0], [1]]) = false := by
    apply decideSAT_de_insat
    rintro ⟨bs, h⟩
    have ht : traduzQwen [[0], [1]] = [[(0, false)], [(0, true)]] := by decide
    rw [ht] at h
    obtain ⟨p, hp, h1⟩ := clausula_cumprida h (C := [(0, false)]) (by simp)
    obtain ⟨q, hq, h2⟩ := clausula_cumprida h (C := [(0, true)]) (by simp)
    rw [List.mem_singleton] at hp hq
    subst hp
    subst hq
    have h1' : bs[0]? = some false := h1
    have h2' : bs[0]? = some true := h2
    rw [h1'] at h2'
    exact absurd (Option.some.inj h2') (by decide)
  have h1 := hL [[1]]
  have h2 := hL [[0], [1]]
  rw [o_eco_so_depende_do_numero_de_variaveis [[1]] [[0], [1]] (by decide), hsat] at h1
  rw [h1, hins] at h2
  exact Bool.noConfusion h2

/-! ## 3. O `D_casa`: lê a fórmula contra o último estado -/

/-- [DEF] O último estado cumpre a fórmula (a leitura das atribuições da `maquinaT`). -/
def satisfazQwen (f : FormulaQwen) (s : List (ℕ × Bool)) : Bool :=
  f.all fun C => C.any fun ℓ => cumpreQwen s ℓ

/-- [DEF] O `D_casa` do Qwen: a fórmula contra o último estado do eco. -/
def dCasa (f : FormulaQwen) : Bool :=
  ((ecoQwen f).getLast?.map (satisfazQwen f)).getD false

/-- [DEF] A classe em que o último estado cumpre: toda cláusula tem um literal ímpar (positivo). -/
def TodaClausulaTemPositivo (f : FormulaQwen) : Prop := ∀ C ∈ f, ∃ ℓ ∈ C, ℓ % 2 = 1

theorem dCasa_eq (f : FormulaQwen) : dCasa f = satisfazQwen f (estadoQwen (numVarsQwen f)) := by
  unfold dCasa
  rw [o_ultimo_do_eco]
  all_goals rfl

theorem cumpre_no_ultimo (N ℓ : ℕ) (hℓ : ℓ / 2 < N) :
    cumpreQwen (estadoQwen N) ℓ = (ℓ % 2 == 1) := by
  unfold cumpreQwen
  cases hb : (ℓ % 2 == 1) with
  | false =>
    rw [List.any_eq_false]
    intro p hp
    unfold estadoQwen at hp
    obtain ⟨v, _, rfl⟩ := List.mem_map.mp hp
    simp
  | true =>
    rw [List.any_eq_true]
    refine ⟨(ℓ / 2, true), ?_, by simp⟩
    unfold estadoQwen
    exact List.mem_map.mpr ⟨ℓ / 2, List.mem_range.mpr hℓ, rfl⟩

/-- ★ **O que o `D_casa` decide**: diz «sim» exatamente quando toda cláusula tem um literal positivo. -/
theorem dCasa_iff (f : FormulaQwen) : dCasa f = true ↔ TodaClausulaTemPositivo f := by
  rw [dCasa_eq]
  unfold satisfazQwen TodaClausulaTemPositivo
  rw [List.all_eq_true]
  constructor
  · intro h C hC
    have hC' : (C.any fun ℓ => cumpreQwen (estadoQwen (numVarsQwen f)) ℓ) = true := h C hC
    obtain ⟨ℓ, hℓ, h1⟩ := List.any_eq_true.mp hC'
    refine ⟨ℓ, hℓ, ?_⟩
    have h1' : cumpreQwen (estadoQwen (numVarsQwen f)) ℓ = true := h1
    rw [cumpre_no_ultimo _ _ (variavel_lt_numVars f C hC ℓ hℓ)] at h1'
    exact beq_iff_eq.mp h1'
  · intro h C hC
    obtain ⟨ℓ, hℓ, h1⟩ := h C hC
    refine List.any_eq_true.mpr ⟨ℓ, hℓ, ?_⟩
    show cumpreQwen (estadoQwen (numVarsQwen f)) ℓ = true
    rw [cumpre_no_ultimo _ _ (variavel_lt_numVars f C hC ℓ hℓ)]
    exact beq_iff_eq.mpr h1

theorem le_o_literal_na_fita (N ℓ : ℕ) (hℓ : ℓ / 2 < N) :
    ((List.replicate N true)[(literalQwen ℓ).1]? == some (literalQwen ℓ).2) = (ℓ % 2 == 1) := by
  have h : (List.replicate N true)[ℓ / 2]? = some true := by
    rw [List.getElem?_replicate, if_pos hℓ]
  show ((List.replicate N true)[ℓ / 2]? == some (ℓ % 2 == 1)) = (ℓ % 2 == 1)
  rw [h]
  cases hb : (ℓ % 2 == 1) <;> rfl

theorem fita_iff (f : FormulaQwen) :
    verificaNaFita (traduzQwen f) (List.replicate (numVarsQwen f) true) = true ↔
      TodaClausulaTemPositivo f := by
  unfold verificaNaFita traduzQwen TodaClausulaTemPositivo
  rw [List.all_eq_true]
  constructor
  · intro h C hC
    have h' : ((C.map literalQwen).any fun p =>
        ((List.replicate (numVarsQwen f) true)[p.1]? == some p.2)) = true :=
      h (C.map literalQwen) (List.mem_map.mpr ⟨C, hC, rfl⟩)
    obtain ⟨p, hp, h1⟩ := List.any_eq_true.mp h'
    obtain ⟨ℓ, hℓ, rfl⟩ := List.mem_map.mp hp
    refine ⟨ℓ, hℓ, ?_⟩
    have h2 : ((List.replicate (numVarsQwen f) true)[(literalQwen ℓ).1]? ==
        some (literalQwen ℓ).2) = true := h1
    rw [le_o_literal_na_fita _ _ (variavel_lt_numVars f C hC ℓ hℓ)] at h2
    exact beq_iff_eq.mp h2
  · intro h D hD
    obtain ⟨C, hC, rfl⟩ := List.mem_map.mp hD
    obtain ⟨ℓ, hℓ, h1⟩ := h C hC
    refine List.any_eq_true.mpr ⟨literalQwen ℓ, List.mem_map.mpr ⟨ℓ, hℓ, rfl⟩, ?_⟩
    show ((List.replicate (numVarsQwen f) true)[(literalQwen ℓ).1]? == some (literalQwen ℓ).2) = true
    rw [le_o_literal_na_fita _ _ (variavel_lt_numVars f C hC ℓ hℓ)]
    exact beq_iff_eq.mpr h1

/-- ★ **O `D_casa` é uma verificação na fita** (o `D_casa_eh_polinomial`): é a verificação da ponte com a
palavra tudo-verdade de comprimento `numVars`. -/
theorem dCasa_e_a_fita (f : FormulaQwen) :
    dCasa f = verificaNaFita (traduzQwen f) (List.replicate (numVarsQwen f) true) := by
  rw [Bool.eq_iff_iff, dCasa_iff, fita_iff]

/-- ★ **Quando o `D_casa` diz «sim», é verdade.** -/
theorem dCasa_e_correto_quando_diz_sim (f : FormulaQwen) (h : dCasa f = true) :
    satisfazivel (traduzQwen f) :=
  ⟨List.replicate (numVarsQwen f) true, by rw [← dCasa_e_a_fita]; exact h⟩

theorem dCasa_falso_de_clausula_negativa (f : FormulaQwen) (C : List ℕ) (hC : C ∈ f)
    (hneg : ∀ ℓ ∈ C, ℓ % 2 = 0) : dCasa f = false := by
  cases h : dCasa f with
  | false => rfl
  | true =>
    obtain ⟨ℓ, hℓ, h1⟩ := (dCasa_iff f).mp h C hC
    have h0 := hneg ℓ hℓ
    omega

/-- ★ PAREDE (`D_casa_decide_SAT`): `[[0]]` é `¬x₀`; é satisfazível e o `D_casa` diz «não». -/
theorem o_contraexemplo_do_d_casa : dCasa [[0]] = false ∧ satisfazivel (traduzQwen [[0]]) :=
  ⟨dCasa_falso_de_clausula_negativa _ [0] (by simp) (by simp), [false], by decide⟩

/-- ★ PAREDE: o `D_casa` não é o decisor de SAT. -/
theorem o_d_casa_nao_e_o_decisor : ¬ ∀ f : FormulaQwen, dCasa f = decideSAT (traduzQwen f) := by
  intro h
  have h1 := h [[0]]
  rw [o_contraexemplo_do_d_casa.1, decideSAT_de_sat o_contraexemplo_do_d_casa.2] at h1
  exact Bool.noConfusion h1

/-- Os exemplos do próprio Qwen (`TGL_Exemplos`), lidos na codificação da máquina dele. Os comentários dele
leem os literais de outro jeito: o «exemplo_unsat» é satisfazível e o «exemplo_trivial» não é. -/
theorem os_exemplos_do_qwen :
    (satisfazivel (traduzQwen [[0], [2]]) ∧ dCasa [[0], [2]] = false) ∧
    (satisfazivel (traduzQwen [[0], [2, 1], [4, 3]]) ∧ dCasa [[0], [2, 1], [4, 3]] = false) ∧
    (¬ satisfazivel (traduzQwen [[0], [1], [2]]) ∧ dCasa [[0], [1], [2]] = false) ∧
    (satisfazivel (traduzQwen [[0, 1], [2, 1], [0, 3]]) ∧ dCasa [[0, 1], [2, 1], [0, 3]] = true) := by
  refine ⟨⟨⟨[false, false], by decide⟩, dCasa_falso_de_clausula_negativa _ [0] (by simp) (by simp)⟩,
    ⟨⟨[false, false, false], by decide⟩, dCasa_falso_de_clausula_negativa _ [0] (by simp) (by simp)⟩,
    ⟨?_, dCasa_falso_de_clausula_negativa _ [0] (by simp) (by simp)⟩,
    ⟨⟨[true, true], by decide⟩, (dCasa_iff _).mpr (by unfold TodaClausulaTemPositivo; decide)⟩⟩
  rintro ⟨bs, h⟩
  have ht : traduzQwen [[0], [1], [2]] = [[(0, false)], [(0, true)], [(1, false)]] := by decide
  rw [ht] at h
  obtain ⟨p, hp, h1⟩ := clausula_cumprida h (C := [(0, false)]) (by simp)
  obtain ⟨q, hq, h2⟩ := clausula_cumprida h (C := [(0, true)]) (by simp)
  rw [List.mem_singleton] at hp hq
  subst hp
  subst hq
  have h1' : bs[0]? = some false := h1
  have h2' : bs[0]? = some true := h2
  rw [h1'] at h2'
  exact absurd (Option.some.inj h2') (by decide)

/-! ## 4. `estaNaCasa`: o critério lê o rótulo -/

/-- [DEF] O `estaNaCasa` do Qwen (`ecoCompacto`): o eco cabe em duas vezes o tamanho da fórmula. -/
def estaNaCasaQwen (f : FormulaQwen) : Bool := decide ((ecoQwen f).length ≤ 2 * tamanhoQwen f)

theorem estaNaCasa_eq (f : FormulaQwen) :
    estaNaCasaQwen f = decide (numVarsQwen f + 1 ≤ 2 * tamanhoQwen f) := by
  unfold estaNaCasaQwen
  rw [comprimento_do_eco]

/-- ★ PAREDE (`estaNaCasa_correto`): o critério lê o nome das letras. `[[0]]` e `[[100]]` são a mesma fórmula
a menos do nome da letra (um literal negativo, satisfazível); a primeira está na casa e a segunda não. A
fórmula vazia, satisfazível, também fica fora. -/
theorem a_casa_le_o_rotulo :
    estaNaCasaQwen [[0]] = true ∧ estaNaCasaQwen [[100]] = false ∧ estaNaCasaQwen [] = false ∧
      satisfazivel (traduzQwen [[100]]) := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · rw [estaNaCasa_eq]; decide
  · rw [estaNaCasa_eq]; decide
  · rw [estaNaCasa_eq]; decide
  · refine ⟨List.replicate 51 false, ?_⟩
    decide

/-- ★ PAREDE: estar na casa não fala de SAT. `[[1]]` (`x₀`) e `[[0],[1]]` (`¬x₀ ∧ x₀`) estão os dois na casa. -/
theorem estar_na_casa_nao_fala_de_sat :
    estaNaCasaQwen [[1]] = true ∧ estaNaCasaQwen [[0], [1]] = true ∧
      satisfazivel (traduzQwen [[1]]) ∧ ¬ satisfazivel (traduzQwen [[0], [1]]) := by
  refine ⟨by rw [estaNaCasa_eq]; decide, by rw [estaNaCasa_eq]; decide, ⟨[true], by decide⟩, ?_⟩
  rintro ⟨bs, h⟩
  have ht : traduzQwen [[0], [1]] = [[(0, false)], [(0, true)]] := by decide
  rw [ht] at h
  obtain ⟨p, hp, h1⟩ := clausula_cumprida h (C := [(0, false)]) (by simp)
  obtain ⟨q, hq, h2⟩ := clausula_cumprida h (C := [(0, true)]) (by simp)
  rw [List.mem_singleton] at hp hq
  subst hp
  subst hq
  have h1' : bs[0]? = some false := h1
  have h2' : bs[0]? = some true := h2
  rw [h1'] at h2'
  exact absurd (Option.some.inj h2') (by decide)

/-! ## 5. A decomposição: preserva o veredito, mas não encolhe -/

/-- [DEF] `B` não usa letra de `A`. -/
def SemLetraComum (A B : FormulaCrua) : Prop := ∀ C ∈ B, ∀ p ∈ C, usa A p.1 = false

/-- ★ **A decomposição preserva o veredito** (`D_decomposicao_decide_SAT`, selado em `OSeparadorDoGrafo`). -/
theorem a_decomposicao_preserva_o_veredito (A B : FormulaCrua) (h : SemLetraComum A B) :
    satisfazivel (A ++ B) ↔ satisfazivel A ∧ satisfazivel B :=
  sem_separador_o_sentido_e_produto A B h

/-- O bit da decomposição é o produto dos bits. -/
theorem o_bit_da_decomposicao (A B : FormulaCrua) (h : SemLetraComum A B) :
    decideSAT (A ++ B) = (decideSAT A && decideSAT B) :=
  o_bit_do_sentido_e_o_produto A B h

/-- ★ **Muitas peças**: peças duas a duas sem letra comum, o todo é satisfazível se e só se cada peça é. -/
theorem as_pecas_preservam_o_veredito (fs : List FormulaCrua) (h : fs.Pairwise SemLetraComum) :
    satisfazivel fs.flatten ↔ ∀ g ∈ fs, satisfazivel g := by
  induction fs with
  | nil =>
    constructor
    · intro _ g hg
      exact absurd hg List.not_mem_nil
    · intro _
      exact ⟨[], rfl⟩
  | cons g gs ih =>
    rw [List.pairwise_cons] at h
    have hdisj : SemLetraComum g gs.flatten := by
      show ∀ C ∈ gs.flatten, ∀ p ∈ C, usa g p.1 = false
      intro C hC p hp
      obtain ⟨k, hk, hCk⟩ := List.mem_flatten.mp hC
      exact h.1 k hk C hCk p hp
    rw [List.flatten_cons, a_decomposicao_preserva_o_veredito g gs.flatten hdisj, ih h.2,
      List.forall_mem_cons]

/-- [DEF] A cláusula que liga tudo: `x₀ ∨ ¬x₀ ∨ (todos os literais de f)`. -/
def clausulaQueLiga (f : FormulaCrua) : List (ℕ × Bool) := (0, true) :: (0, false) :: f.flatten

/-- [DEF] A fórmula com a cláusula que liga tudo à frente. -/
def ligaTudo (f : FormulaCrua) : FormulaCrua := clausulaQueLiga f :: f

theorem ligaTudo_preserva (f : FormulaCrua) : satisfazivel (ligaTudo f) ↔ satisfazivel f := by
  constructor
  · rintro ⟨bs, h⟩
    refine ⟨bs, ?_⟩
    have h' : verificaNaFita ([clausulaQueLiga f] ++ f) bs = true := h
    rw [verifica_append, Bool.and_eq_true] at h'
    exact h'.2
  · rintro ⟨bs, h⟩
    refine ⟨bs ++ [false], ?_⟩
    show verificaNaFita ([clausulaQueLiga f] ++ f) (bs ++ [false]) = true
    rw [verifica_append, Bool.and_eq_true]
    constructor
    · have hlen : 0 < (bs ++ [false]).length := by simp
      obtain ⟨b, hb⟩ : ∃ b, (bs ++ [false])[0]? = some b := ⟨_, List.getElem?_eq_getElem hlen⟩
      have hK : (0, b) ∈ clausulaQueLiga f := by
        cases b <;> simp [clausulaQueLiga]
      unfold verificaNaFita
      simp only [List.all_cons, List.all_nil, Bool.and_true]
      refine List.any_eq_true.mpr ⟨(0, b), hK, ?_⟩
      show ((bs ++ [false])[0]? == some b) = true
      simp [hb]
    · refine verifica_mono f bs (bs ++ [false]) (fun C _ p _ hp => ?_) h
      rw [List.getElem?_append_left (lido_esta_na_fita bs p.1 p.2 hp)]
      exact hp

theorem decideSAT_ligaTudo (f : FormulaCrua) : decideSAT (ligaTudo f) = decideSAT f := by
  by_cases hf : satisfazivel f
  · rw [decideSAT_de_sat hf, decideSAT_de_sat ((ligaTudo_preserva f).mpr hf)]
  · rw [decideSAT_de_insat hf, decideSAT_de_insat (fun h => hf ((ligaTudo_preserva f).mp h))]

/-- ★ PAREDE (`D_decomposicao_eh_polinomial`): toda fórmula tem uma irmã com o mesmo veredito
(`decideSAT_ligaTudo`) que só se parte em peças sem letra comum de um jeito trivial: um dos lados só tem
cláusulas vazias. A decomposição não encolhe o problema; a dificuldade inteira fica numa peça. -/
theorem ligaTudo_so_se_parte_no_vazio (f A B : FormulaCrua) (hperm : (A ++ B).Perm (ligaTudo f))
    (h : SemLetraComum A B) : (∀ C ∈ A, C = []) ∨ (∀ C ∈ B, C = []) := by
  have hK : clausulaQueLiga f ∈ A ++ B := hperm.symm.subset List.mem_cons_self
  have hlit : ∀ C ∈ A ++ B, ∀ p ∈ C, p ∈ clausulaQueLiga f := by
    intro C hC p hp
    have hC' : C ∈ clausulaQueLiga f :: f := hperm.subset hC
    rcases List.mem_cons.mp hC' with hCK | hCf
    · rw [← hCK]
      exact hp
    · unfold clausulaQueLiga
      exact List.mem_cons_of_mem _ (List.mem_cons_of_mem _ (List.mem_flatten.mpr ⟨C, hCf, hp⟩))
  rcases List.mem_append.mp hK with hKA | hKB
  · right
    intro C hC
    rcases C with _ | ⟨p, ps⟩
    · rfl
    · exfalso
      have hp : p ∈ p :: ps := List.mem_cons_self
      have hpK := hlit (p :: ps) (List.mem_append.mpr (Or.inr hC)) p hp
      have h1 : usa A p.1 = true := usa_de_literal A _ hKA p hpK
      rw [h (p :: ps) hC p hp] at h1
      exact Bool.noConfusion h1
  · left
    intro C hC
    rcases C with _ | ⟨p, ps⟩
    · rfl
    · exfalso
      have hp : p ∈ p :: ps := List.mem_cons_self
      have hpK := hlit (p :: ps) (List.mem_append.mpr (Or.inl hC)) p hp
      have h1 : usa A p.1 = true := usa_de_literal A (p :: ps) hC p hp
      rw [h _ hKB p hpK] at h1
      exact Bool.noConfusion h1

/-! ## 6. O grafo de `Decomposicao_Completa`: os dois `sorry` -/

/-- [DEF] As arestas do `construirGrafo` do Qwen: pares `(v₁, v₂)` com `v₁ < v₂` na mesma cláusula, sem
repetição. -/
def arestasQwen (f : FormulaQwen) : List (ℕ × ℕ) :=
  (f.flatMap fun c => c.flatMap fun v₁ => c.flatMap fun v₂ =>
    if v₁ < v₂ then [(v₁, v₂)] else []).eraseDups

theorem as_arestas_sobem (f : FormulaQwen) (i j : ℕ) (h : (i, j) ∈ arestasQwen f) : i < j := by
  unfold arestasQwen at h
  rw [List.mem_eraseDups] at h
  obtain ⟨c, _, h⟩ := List.mem_flatMap.mp h
  obtain ⟨v₁, _, h⟩ := List.mem_flatMap.mp h
  obtain ⟨v₂, _, h⟩ := List.mem_flatMap.mp h
  by_cases hv : v₁ < v₂
  · rw [if_pos hv, List.mem_singleton] at h
    rw [Prod.mk.injEq] at h
    rw [h.1, h.2]
    exact hv
  · rw [if_neg hv] at h
    exact absurd h List.not_mem_nil

/-- ★ O `sorry` de `noLoops` é teorema: o grafo do Qwen não tem laço. -/
theorem o_grafo_do_qwen_nao_tem_laco (f : FormulaQwen) (i j : ℕ) (h : (i, j) ∈ arestasQwen f) : i ≠ j :=
  Nat.ne_of_lt (as_arestas_sobem f i j h)

/-- ★ PAREDE: o `sorry` de `symmetric` é falso. Em `[[0, 1]]` há a aresta `(0, 1)` e não há `(1, 0)`. -/
theorem o_grafo_do_qwen_nao_e_simetrico :
    (0, 1) ∈ arestasQwen [[0, 1]] ∧ (1, 0) ∉ arestasQwen [[0, 1]] :=
  ⟨by decide, fun h => absurd (as_arestas_sobem _ 1 0 h) (by decide)⟩

/-! ## 7. A integração: `D_final` -/

/-- [DEF] O `D_final_completo` do Qwen com a peça inteira: `some (D_casa f)` na casa, `none` fora. -/
def dFinalQwen (f : FormulaQwen) : Option Bool := if estaNaCasaQwen f = true then some (dCasa f) else none

/-- ★ O «sim» do `D_final` é certo. -/
theorem dFinal_sim_e_certo (f : FormulaQwen) (h : dFinalQwen f = some true) :
    satisfazivel (traduzQwen f) := by
  unfold dFinalQwen at h
  by_cases hc : estaNaCasaQwen f = true
  · rw [if_pos hc] at h
    exact dCasa_e_correto_quando_diz_sim f (Option.some.inj h)
  · rw [if_neg hc] at h
    exact Option.noConfusion h

/-- ★ PAREDE (`D_final_correto_quando_Casa`): `[[0]]` está na casa, o `D_final` responde «insatisfazível», e
a fórmula é satisfazível. -/
theorem o_decisor_final_erra_dentro_da_casa :
    estaNaCasaQwen [[0]] = true ∧ dFinalQwen [[0]] = some false ∧ satisfazivel (traduzQwen [[0]]) := by
  have hc : estaNaCasaQwen [[0]] = true := a_casa_le_o_rotulo.1
  refine ⟨hc, ?_, o_contraexemplo_do_d_casa.2⟩
  unfold dFinalQwen
  rw [if_pos hc, o_contraexemplo_do_d_casa.1]

/-! ## 8. `P = NP` do Qwen: o seletor, a eliminação e a fronteira -/

/-- ★ **O seletor e a eliminação** (`selectorIsPolynomial`, `eliminationIsPolynomial`), selados em
`AEscolhaDaOrdemNaoMoveAFronteira.a_largura_e_o_preco`: toda fórmula tem janela `w` para algum `w`; para cada
`w` fixo a eliminação tem cota polinomial; e achar a ordem de janela `w` não move a fronteira. (Sem cota
uniforme na largura: `OCustoDaJanela.nao_ha_cota_polinomial_na_largura`.) -/
theorem o_seletor_e_a_eliminacao :
    (∀ f : FormulaCrua, ∃ w, TGLExt.AJanelaNaOrdemLida.ClasseDaJanela w f) ∧
    (∀ w, TGLExt.OsBlocosNaOrdemLida.CotaPolinomialPulando (TGLExt.AJanelaNaOrdemLida.ClasseDaJanela w)) ∧
    (∀ w, TGLExt.OAtalhoDoPomboNaoMoveAFronteira.AFronteiraForaDe
      (TGLExt.AEscolhaDaOrdemNaoMoveAFronteira.TemOrdemDeJanela w) ↔ AFronteira) :=
  ⟨TGLExt.AEscolhaDaOrdemNaoMoveAFronteira.a_largura_e_o_preco.1,
    TGLExt.AEscolhaDaOrdemNaoMoveAFronteira.a_largura_e_o_preco.2.1,
    TGLExt.AEscolhaDaOrdemNaoMoveAFronteira.a_largura_e_o_preco.2.2.2⟩

/-- `satInP_TGL` do Qwen, escrito na língua do kernel, é a fronteira. -/
theorem sat_em_p_e_a_fronteira :
    Nonempty (Turing.TM2ComputableInPolyTime codificaSoFormula codificaSaida decideSAT) ↔ AFronteira :=
  Iff.rfl

/-- [DEF] O `D_casa` na fórmula crua: a verificação da palavra tudo-verdade que cobre todas as letras. -/
def leituraTudoVerdade (F : FormulaCrua) : Bool :=
  verificaNaFita F (List.replicate ((F.flatten.map Prod.fst).foldr max 0 + 1) true)

/-- ★ PAREDE: a leitura tudo-verdade não é o bit SAT; uma máquina polinomial para ela não é testemunha de
`AFronteira`. -/
theorem a_leitura_tudo_verdade_nao_e_o_decisor : leituraTudoVerdade ≠ decideSAT := by
  intro h
  have h1 : leituraTudoVerdade [[(0, false)]] = false := by decide
  have h2 : decideSAT [[(0, false)]] = true := decideSAT_de_sat ⟨[false], by decide⟩
  rw [h] at h1
  rw [h1] at h2
  exact Bool.noConfusion h2

end Fronteira418.QWEN.CasaDoQwen
