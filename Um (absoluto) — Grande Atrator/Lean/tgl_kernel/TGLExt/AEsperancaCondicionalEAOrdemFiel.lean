import TGLExt.AOrdemFielEOsCortes

set_option autoImplicit false

/-!
# A esperança condicional e a ordem fiel

`espLivre p f L x` é a esperança de `f` com as letras da lista `L` livres, a letra `i` sorteada
com viés `p i`, e as demais lidas na palavra `x`:

  `espLivre p f [] x = f x`,
  `espLivre p f (i :: L) x = p i · espLivre p f L (x, i ↦ V) + (1 − p i) · espLivre p f L (x, i ↦ F)`.

* `a_torre`: a lei da torre, letra a letra.
* `o_caminho_baixo_nao_passa_da_esperanca`, `o_caminho_alto_nao_fica_abaixo_da_esperanca`: com
  `0 ≤ p i ≤ 1`, seguir em cada letra o ramo de menor (de maior) esperança condicional chega a uma
  palavra `y`, igual a `x` fora de `L`, com `f y ≤ espLivre p f L x` (com `espLivre p f L x ≤ f y`).
* `a_esperanca_condicional_carrega_o_nome`: com `0 < p i < 1`, a esperança condicional do
  indicador do Nome é positiva se e somente se a leitura de `x` fora de `L` se estende a um Nome.
* `ha_nome_sse_a_esperanca_e_positiva`: `SAT φ ↔ 0 < espLivre p (indicadorDoNome φ) (todas) x`.
* `o_caminho_da_esperanca_chega_ao_nome`, `a_ordem_fiel_e_a_esperanca_condicional`: havendo Nome,
  o caminho alto do indicador chega a um Nome, e a coordenada `z i = 0` onde `w` concorda com ele e
  `z i = 1` onde discorda é ordem fiel, para toda palavra `w`.
* `a_esperanca_do_custo_compoe_clausula_a_clausula`: a esperança condicional do custo é a soma,
  sobre as cláusulas, da esperança condicional da falha de cada uma.
* `abaixo_de_um_o_caminho_acha_o_nome`: se a esperança condicional do custo é menor que `1`, o
  caminho baixo do custo chega a um Nome.
* `no_vertice_a_esperanca_e_a_leitura`, `ha_nome_sse_algum_vies_fica_abaixo_de_um`:
  `SAT φ ↔ ∃ p, (∀ i, 0 ≤ p i ≤ 1) ∧ espLivre p custo (todas) x < 1`.

Pela definição, `espLivre p f L x` tem `2^|L|` folhas. A esperança do custo soma as cláusulas e só
carrega o Nome abaixo de `1`; a do indicador carrega o Nome sempre. Os teoremas são de funções:
nenhum fala de máquina de fita. `AFronteira` segue [OPEN].

Leitura [ONTO]: a ordem fiel na fita é a esperança condicional; é o objeto que carrega o Nome.
-/

namespace TGLExt.AEsperancaCondicionalEAOrdemFiel

open TGLExt TGLExt.TraducaoTuring
open TGLExt.AOrdemFielEOsCortes

variable {n : ℕ}

/-- A esperança de `f` com as letras de `L` livres, a letra `i` com viés `p i`, e as demais lidas
em `x`. -/
noncomputable def espLivre (p : Fin n → ℝ) (f : (Fin n → Bool) → ℝ) :
    List (Fin n) → (Fin n → Bool) → ℝ
  | [], x => f x
  | i :: L, x =>
      p i * espLivre p f L (Function.update x i true)
        + (1 - p i) * espLivre p f L (Function.update x i false)

theorem espLivre_nil (p : Fin n → ℝ) (f : (Fin n → Bool) → ℝ) (x : Fin n → Bool) :
    espLivre p f [] x = f x := by
  simp only [espLivre]

/-- A lei da torre, letra a letra. -/
theorem a_torre (p : Fin n → ℝ) (f : (Fin n → Bool) → ℝ) (i : Fin n) (L : List (Fin n))
    (x : Fin n → Bool) :
    espLivre p f (i :: L) x
      = p i * espLivre p f L (Function.update x i true)
        + (1 - p i) * espLivre p f L (Function.update x i false) := by
  simp only [espLivre]

theorem fora_da_lista {i : Fin n} {L : List (Fin n)} {x y : Fin n → Bool} {b : Bool}
    (hy : ∀ j, j ∉ L → y j = Function.update x i b j) :
    ∀ j, j ∉ i :: L → y j = x j := by
  intro j hj
  have hji : j ≠ i := fun h => hj (List.mem_cons.mpr (Or.inl h))
  have hjL : j ∉ L := fun h => hj (List.mem_cons.mpr (Or.inr h))
  rw [hy j hjL, Function.update_of_ne hji]

/-- O caminho que segue, em cada letra, o ramo de menor esperança condicional. -/
noncomputable def caminhoBaixo (p : Fin n → ℝ) (f : (Fin n → Bool) → ℝ) :
    List (Fin n) → (Fin n → Bool) → (Fin n → Bool)
  | [], x => x
  | i :: L, x =>
      if espLivre p f L (Function.update x i true) ≤ espLivre p f L (Function.update x i false)
      then caminhoBaixo p f L (Function.update x i true)
      else caminhoBaixo p f L (Function.update x i false)

/-- O caminho que segue, em cada letra, o ramo de maior esperança condicional. -/
noncomputable def caminhoAlto (p : Fin n → ℝ) (f : (Fin n → Bool) → ℝ) :
    List (Fin n) → (Fin n → Bool) → (Fin n → Bool)
  | [], x => x
  | i :: L, x =>
      if espLivre p f L (Function.update x i false) ≤ espLivre p f L (Function.update x i true)
      then caminhoAlto p f L (Function.update x i true)
      else caminhoAlto p f L (Function.update x i false)

/-- O caminho baixo chega a uma palavra que não passa da esperança e guarda o que foi lido. -/
theorem o_caminho_baixo_nao_passa_da_esperanca (p : Fin n → ℝ) (hp : ∀ i, 0 ≤ p i ∧ p i ≤ 1)
    (f : (Fin n → Bool) → ℝ) :
    ∀ (L : List (Fin n)) (x : Fin n → Bool),
      f (caminhoBaixo p f L x) ≤ espLivre p f L x ∧
        ∀ j, j ∉ L → caminhoBaixo p f L x j = x j := by
  intro L
  induction L with
  | nil =>
    intro x
    have h : caminhoBaixo p f [] x = x := by simp only [caminhoBaixo]
    exact ⟨le_of_eq (by rw [h, espLivre_nil]), fun j _ => by rw [h]⟩
  | cons i L ih =>
    intro x
    obtain ⟨hp0, hp1⟩ := hp i
    rw [a_torre]
    by_cases hle : espLivre p f L (Function.update x i true)
        ≤ espLivre p f L (Function.update x i false)
    · have hc : caminhoBaixo p f (i :: L) x = caminhoBaixo p f L (Function.update x i true) := by
        simp only [caminhoBaixo, if_pos hle]
      rw [hc]
      obtain ⟨h1, h2⟩ := ih (Function.update x i true)
      refine ⟨?_, fora_da_lista h2⟩
      nlinarith [mul_nonneg (sub_nonneg.mpr hp1) (sub_nonneg.mpr hle)]
    · have hc : caminhoBaixo p f (i :: L) x = caminhoBaixo p f L (Function.update x i false) := by
        simp only [caminhoBaixo, if_neg hle]
      rw [hc]
      obtain ⟨h1, h2⟩ := ih (Function.update x i false)
      refine ⟨?_, fora_da_lista h2⟩
      nlinarith [mul_nonneg hp0 (le_of_lt (sub_pos.mpr (not_le.mp hle)))]

/-- O caminho alto chega a uma palavra que não fica abaixo da esperança e guarda o que foi lido. -/
theorem o_caminho_alto_nao_fica_abaixo_da_esperanca (p : Fin n → ℝ)
    (hp : ∀ i, 0 ≤ p i ∧ p i ≤ 1) (f : (Fin n → Bool) → ℝ) :
    ∀ (L : List (Fin n)) (x : Fin n → Bool),
      espLivre p f L x ≤ f (caminhoAlto p f L x) ∧
        ∀ j, j ∉ L → caminhoAlto p f L x j = x j := by
  intro L
  induction L with
  | nil =>
    intro x
    have h : caminhoAlto p f [] x = x := by simp only [caminhoAlto]
    exact ⟨le_of_eq (by rw [espLivre_nil, h]), fun j _ => by rw [h]⟩
  | cons i L ih =>
    intro x
    obtain ⟨hp0, hp1⟩ := hp i
    rw [a_torre]
    by_cases hle : espLivre p f L (Function.update x i false)
        ≤ espLivre p f L (Function.update x i true)
    · have hc : caminhoAlto p f (i :: L) x = caminhoAlto p f L (Function.update x i true) := by
        simp only [caminhoAlto, if_pos hle]
      rw [hc]
      obtain ⟨h1, h2⟩ := ih (Function.update x i true)
      refine ⟨?_, fora_da_lista h2⟩
      nlinarith [mul_nonneg (sub_nonneg.mpr hp1) (sub_nonneg.mpr hle)]
    · have hc : caminhoAlto p f (i :: L) x = caminhoAlto p f L (Function.update x i false) := by
        simp only [caminhoAlto, if_neg hle]
      rw [hc]
      obtain ⟨h1, h2⟩ := ih (Function.update x i false)
      refine ⟨?_, fora_da_lista h2⟩
      nlinarith [mul_nonneg hp0 (le_of_lt (sub_pos.mpr (not_le.mp hle)))]

theorem a_esperanca_nao_e_negativa (p : Fin n → ℝ) (hp : ∀ i, 0 ≤ p i ∧ p i ≤ 1)
    (f : (Fin n → Bool) → ℝ) (hf : ∀ y, 0 ≤ f y) :
    ∀ (L : List (Fin n)) (x : Fin n → Bool), 0 ≤ espLivre p f L x := by
  intro L
  induction L with
  | nil =>
    intro x
    rw [espLivre_nil]
    exact hf x
  | cons i L ih =>
    intro x
    rw [a_torre]
    exact add_nonneg (mul_nonneg (hp i).1 (ih _)) (mul_nonneg (sub_nonneg.mpr (hp i).2) (ih _))

theorem a_esperanca_e_positiva_se_alguma_folha_e (p : Fin n → ℝ) (hp : ∀ i, 0 < p i ∧ p i < 1)
    (f : (Fin n → Bool) → ℝ) (hf : ∀ y, 0 ≤ f y) :
    ∀ (L : List (Fin n)) (x : Fin n → Bool),
      (∃ y : Fin n → Bool, (∀ j, j ∉ L → y j = x j) ∧ 0 < f y) → 0 < espLivre p f L x := by
  have hpw : ∀ i, 0 ≤ p i ∧ p i ≤ 1 := fun i => ⟨le_of_lt (hp i).1, le_of_lt (hp i).2⟩
  intro L
  induction L with
  | nil =>
    rintro x ⟨y, hy, hpos⟩
    have hyx : y = x := funext (fun j => hy j (by simp))
    rw [espLivre_nil, ← hyx]
    exact hpos
  | cons i L ih =>
    rintro x ⟨y, hy, hpos⟩
    have hrec : 0 < espLivre p f L (Function.update x i (y i)) := by
      refine ih _ ⟨y, ?_, hpos⟩
      intro j hjL
      by_cases hji : j = i
      · rw [hji]
        simp
      · rw [Function.update_of_ne hji]
        exact hy j (fun h => (List.mem_cons.mp h).elim hji hjL)
    rw [a_torre]
    cases hb : y i with
    | false =>
      rw [hb] at hrec
      exact add_pos_of_nonneg_of_pos
        (mul_nonneg (hpw i).1 (a_esperanca_nao_e_negativa p hpw f hf L _))
        (mul_pos (sub_pos.mpr (hp i).2) hrec)
    | true =>
      rw [hb] at hrec
      exact add_pos_of_pos_of_nonneg (mul_pos (hp i).1 hrec)
        (mul_nonneg (sub_nonneg.mpr (hpw i).2) (a_esperanca_nao_e_negativa p hpw f hf L _))

/-- O indicador do Nome: `1` nas palavras de custo zero, `0` nas demais. -/
noncomputable def indicadorDoNome (φ : CNF n) (y : Fin n → Bool) : ℝ :=
  if custoCNF φ y = 0 then 1 else 0

theorem indicadorDoNome_nao_negativo (φ : CNF n) (y : Fin n → Bool) :
    0 ≤ indicadorDoNome φ y := by
  unfold indicadorDoNome
  split_ifs <;> norm_num

theorem indicadorDoNome_positivo_sse (φ : CNF n) (y : Fin n → Bool) :
    0 < indicadorDoNome φ y ↔ custoCNF φ y = 0 := by
  unfold indicadorDoNome
  constructor
  · intro h
    by_contra hc
    rw [if_neg hc] at h
    exact lt_irrefl _ h
  · intro h
    rw [if_pos h]
    exact zero_lt_one

/-- A esperança condicional do indicador do Nome é positiva se e somente se o que foi lido se
estende a um Nome. -/
theorem a_esperanca_condicional_carrega_o_nome (p : Fin n → ℝ) (hp : ∀ i, 0 < p i ∧ p i < 1)
    (φ : CNF n) (L : List (Fin n)) (x : Fin n → Bool) :
    0 < espLivre p (indicadorDoNome φ) L x ↔
      ∃ y : Fin n → Bool, (∀ j, j ∉ L → y j = x j) ∧ custoCNF φ y = 0 := by
  have hpw : ∀ i, 0 ≤ p i ∧ p i ≤ 1 := fun i => ⟨le_of_lt (hp i).1, le_of_lt (hp i).2⟩
  constructor
  · intro h
    obtain ⟨h1, h2⟩ := o_caminho_alto_nao_fica_abaixo_da_esperanca p hpw (indicadorDoNome φ) L x
    exact ⟨caminhoAlto p (indicadorDoNome φ) L x, h2,
      (indicadorDoNome_positivo_sse φ _).mp (lt_of_lt_of_le h h1)⟩
  · rintro ⟨y, hy, h0⟩
    exact a_esperanca_e_positiva_se_alguma_folha_e p hp (indicadorDoNome φ)
      (indicadorDoNome_nao_negativo φ) L x ⟨y, hy, (indicadorDoNome_positivo_sse φ y).mpr h0⟩

theorem sat_sse_custo_zero (φ : CNF n) : SAT φ ↔ ∃ y : Fin n → Bool, custoCNF φ y = 0 := by
  unfold SAT
  constructor
  · rintro ⟨y, hy⟩
    exact ⟨y, (custoCNF_zero_sse φ y).mpr hy⟩
  · rintro ⟨y, hy⟩
    exact ⟨y, (custoCNF_zero_sse φ y).mp hy⟩

/-- Há Nome se e somente se a esperança do indicador, com todas as letras livres, é positiva. -/
theorem ha_nome_sse_a_esperanca_e_positiva (p : Fin n → ℝ) (hp : ∀ i, 0 < p i ∧ p i < 1)
    (φ : CNF n) (x : Fin n → Bool) :
    SAT φ ↔ 0 < espLivre p (indicadorDoNome φ) (List.finRange n) x := by
  rw [a_esperanca_condicional_carrega_o_nome p hp, sat_sse_custo_zero]
  constructor
  · rintro ⟨y, hy⟩
    exact ⟨y, fun j hj => absurd (List.mem_finRange j) hj, hy⟩
  · rintro ⟨y, -, hy⟩
    exact ⟨y, hy⟩

/-- A palavra a que chega o caminho alto do indicador do Nome, com todas as letras livres. -/
noncomputable def nomeDaEsperanca (p : Fin n → ℝ) (φ : CNF n) (x : Fin n → Bool) :
    Fin n → Bool :=
  caminhoAlto p (indicadorDoNome φ) (List.finRange n) x

/-- Havendo Nome, o caminho da esperança condicional chega a um Nome. -/
theorem o_caminho_da_esperanca_chega_ao_nome (p : Fin n → ℝ) (hp : ∀ i, 0 < p i ∧ p i < 1)
    (φ : CNF n) (x : Fin n → Bool) (h : SAT φ) :
    custoCNF φ (nomeDaEsperanca p φ x) = 0 := by
  have hpw : ∀ i, 0 ≤ p i ∧ p i ≤ 1 := fun i => ⟨le_of_lt (hp i).1, le_of_lt (hp i).2⟩
  have hpos := (ha_nome_sse_a_esperanca_e_positiva p hp φ x).mp h
  have hle := (o_caminho_alto_nao_fica_abaixo_da_esperanca p hpw (indicadorDoNome φ)
    (List.finRange n) x).1
  exact (indicadorDoNome_positivo_sse φ _).mp (lt_of_lt_of_le hpos hle)

/-- A ordem fiel dada pela esperança condicional: a coordenada vale `0` onde a palavra concorda
com o Nome do caminho e `1` onde discorda. -/
theorem a_ordem_fiel_e_a_esperanca_condicional (p : Fin n → ℝ) (hp : ∀ i, 0 < p i ∧ p i < 1)
    (φ : CNF n) (w : Fin n → Bool) :
    OrdemFiel φ w (fun i => if w i = nomeDaEsperanca p φ w i then 0 else 1) := by
  intro hs
  refine ⟨nomeDaEsperanca p φ w, o_caminho_da_esperanca_chega_ao_nome p hp φ w hs, ?_⟩
  intro i j hi hj
  have e1 : (if w j = nomeDaEsperanca p φ w j then (0 : ℝ) else 1) = 0 := if_pos hj
  have e2 : (if w i = nomeDaEsperanca p φ w i then (0 : ℝ) else 1) = 1 := if_neg hi
  show (if w j = nomeDaEsperanca p φ w j then (0 : ℝ) else 1)
      < (if w i = nomeDaEsperanca p φ w i then (0 : ℝ) else 1)
  rw [e1, e2]
  exact zero_lt_one

theorem a_esperanca_e_linear (p : Fin n → ℝ) (f g : (Fin n → Bool) → ℝ) (a b : ℝ) :
    ∀ (L : List (Fin n)) (x : Fin n → Bool),
      espLivre p (fun y => a * f y + b * g y) L x
        = a * espLivre p f L x + b * espLivre p g L x := by
  intro L
  induction L with
  | nil =>
    intro x
    simp only [espLivre]
  | cons i L ih =>
    intro x
    rw [a_torre, a_torre, a_torre, ih, ih]
    ring

theorem a_esperanca_de_zero (p : Fin n → ℝ) :
    ∀ (L : List (Fin n)) (x : Fin n → Bool), espLivre p (fun _ => 0) L x = 0 := by
  intro L
  induction L with
  | nil =>
    intro x
    simp only [espLivre]
  | cons i L ih =>
    intro x
    rw [a_torre, ih, ih]
    ring

theorem o_custo_soma_clausula_a_clausula (C : Clausula n) (φ : CNF n) (y : Fin n → Bool) :
    ((custoCNF (C :: φ) y : ℕ) : ℝ)
      = (custoCNF φ y : ℝ) + (if satisfeita C y = true then (0 : ℝ) else 1) := by
  rw [custoCNF_cons]
  by_cases h : satisfeita C y = true <;> simp [h]

/-- A esperança condicional do custo é a soma, sobre as cláusulas, da esperança condicional da
falha de cada uma. -/
theorem a_esperanca_do_custo_compoe_clausula_a_clausula (p : Fin n → ℝ) (L : List (Fin n))
    (x : Fin n → Bool) (φ : CNF n) :
    espLivre p (fun y => (custoCNF φ y : ℝ)) L x
      = (φ.map (fun C =>
          espLivre p (fun y => if satisfeita C y = true then (0 : ℝ) else 1) L x)).sum := by
  induction φ with
  | nil =>
    have h0 : (fun y : Fin n → Bool => ((custoCNF ([] : CNF n) y : ℕ) : ℝ)) = fun _ => 0 := by
      funext y
      simp [custoCNF]
    show espLivre p (fun y : Fin n → Bool => ((custoCNF ([] : CNF n) y : ℕ) : ℝ)) L x = 0
    rw [h0]
    exact a_esperanca_de_zero p L x
  | cons C φ ih =>
    have hfun : (fun y : Fin n → Bool => ((custoCNF (C :: φ) y : ℕ) : ℝ))
        = fun y => 1 * (custoCNF φ y : ℝ)
            + 1 * (if satisfeita C y = true then (0 : ℝ) else 1) := by
      funext y
      rw [o_custo_soma_clausula_a_clausula]
      ring
    rw [hfun, a_esperanca_e_linear, ih, List.map_cons, List.sum_cons]
    ring

/-- Se a esperança condicional do custo é menor que `1`, o caminho baixo chega a um Nome. -/
theorem abaixo_de_um_o_caminho_acha_o_nome (p : Fin n → ℝ) (hp : ∀ i, 0 ≤ p i ∧ p i ≤ 1)
    (φ : CNF n) (L : List (Fin n)) (x : Fin n → Bool)
    (h : espLivre p (fun y => (custoCNF φ y : ℝ)) L x < 1) :
    custoCNF φ (caminhoBaixo p (fun y => (custoCNF φ y : ℝ)) L x) = 0 := by
  have hle := (o_caminho_baixo_nao_passa_da_esperanca p hp (fun y => (custoCNF φ y : ℝ)) L x).1
  have hlt : ((custoCNF φ (caminhoBaixo p (fun y => (custoCNF φ y : ℝ)) L x) : ℕ) : ℝ) < 1 :=
    lt_of_le_of_lt hle h
  have hnat : custoCNF φ (caminhoBaixo p (fun y => (custoCNF φ y : ℝ)) L x) < 1 := by
    exact_mod_cast hlt
  omega

/-- Com o viés num vértice `s`, a esperança é a leitura da palavra que é `s` nas letras livres e
`x` nas demais. -/
theorem no_vertice_a_esperanca_e_a_leitura (s : Fin n → Bool) (f : (Fin n → Bool) → ℝ) :
    ∀ (L : List (Fin n)) (x : Fin n → Bool),
      espLivre (fun i => if s i = true then 1 else 0) f L x
        = f (fun j => if j ∈ L then s j else x j) := by
  intro L
  induction L with
  | nil =>
    intro x
    have hx : (fun j : Fin n => if j ∈ ([] : List (Fin n)) then s j else x j) = x := by
      funext j
      simp
    rw [espLivre_nil, hx]
  | cons i L ih =>
    intro x
    have hfun : ∀ b : Bool, s i = b →
        (fun j : Fin n => if j ∈ L then s j else Function.update x i b j)
          = (fun j : Fin n => if j ∈ i :: L then s j else x j) := by
      intro b hb
      funext j
      by_cases hji : j = i
      · rw [hji]
        by_cases hiL : i ∈ L
        · simp [hiL]
        · simp [hiL, hb]
      · by_cases hjL : j ∈ L
        · simp [hjL]
        · simp [hjL, hji]
    rw [a_torre, ih, ih]
    cases hs : s i with
    | false =>
      rw [← hfun false hs]
      simp
    | true =>
      rw [← hfun true hs]
      simp

/-- Há Nome se e somente se, para algum viés em `[0, 1]ⁿ`, a esperança do custo com todas as
letras livres é menor que `1`. -/
theorem ha_nome_sse_algum_vies_fica_abaixo_de_um (φ : CNF n) (x : Fin n → Bool) :
    SAT φ ↔ ∃ p : Fin n → ℝ, (∀ i, 0 ≤ p i ∧ p i ≤ 1) ∧
      espLivre p (fun y => (custoCNF φ y : ℝ)) (List.finRange n) x < 1 := by
  constructor
  · intro h
    obtain ⟨s, hs⟩ := (sat_sse_custo_zero φ).mp h
    refine ⟨fun i => if s i = true then 1 else 0, fun i => ?_, ?_⟩
    · by_cases hsi : s i = true <;> simp [hsi]
    · have hfun : (fun j : Fin n => if j ∈ List.finRange n then s j else x j) = s := by
        funext j
        simp [List.mem_finRange]
      rw [no_vertice_a_esperanca_e_a_leitura, hfun]
      show ((custoCNF φ s : ℕ) : ℝ) < 1
      rw [hs]
      norm_num
  · rintro ⟨p, hp, h⟩
    exact (sat_sse_custo_zero φ).mpr
      ⟨_, abaixo_de_um_o_caminho_acha_o_nome p hp φ (List.finRange n) x h⟩

/-- A esperança condicional carrega o Nome e dá a ordem fiel. -/
theorem o_objeto_que_carrega_o_nome (p : Fin n → ℝ) (hp : ∀ i, 0 < p i ∧ p i < 1)
    (φ : CNF n) (w : Fin n → Bool) :
    (SAT φ ↔ 0 < espLivre p (indicadorDoNome φ) (List.finRange n) w) ∧
      (SAT φ → custoCNF φ (nomeDaEsperanca p φ w) = 0) ∧
      OrdemFiel φ w (fun i => if w i = nomeDaEsperanca p φ w i then 0 else 1) :=
  ⟨ha_nome_sse_a_esperanca_e_positiva p hp φ w, o_caminho_da_esperanca_chega_ao_nome p hp φ w,
    a_ordem_fiel_e_a_esperanca_condicional p hp φ w⟩

end TGLExt.AEsperancaCondicionalEAOrdemFiel
