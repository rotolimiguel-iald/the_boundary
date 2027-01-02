import TGLExt.Kimi.AEsperancaDoPrimeiroMomento

set_option autoImplicit false

/-!
# A parede estacionária do viés em blocos de paridade

O custo é a esperança `espLivre` com todas as letras livres. A derivada de coordenada é calculada
pela diferença exata entre os valores `1` e `0`: a esperança é afim em cada coordenada, e essa
diferença é sua derivada genuína. O passo é a projeção coordenada a coordenada usada na bancada E3.

Os blocos seguem exatamente a convenção da bancada: `(¬xᵢ ∨ xⱼ)` e `(xᵢ ∨ ¬xⱼ)`, isto é,
igualdade (paridade par) entre as duas variáveis. Nada aqui afirma mínimo local, `P ≠ NP`,
convergência ou não convergência de outras dinâmicas, ou `AFronteira`.
-/

noncomputable section

namespace TGLExt.Kimi.AParedeDoViesNaParidade

open TGLExt TGLExt.TraducaoTuring
open TGLExt.AEsperancaCondicionalEAOrdemFiel
open TGLExt.Kimi.AEsperancaDoPrimeiroMomento

variable {n : ℕ}

/-- Esperança do número de cláusulas violadas, com todas as variáveis livres. -/
def custoMedio (p : Fin n → ℝ) (φ : CNF n) (x : Fin n → Bool) : ℝ :=
  espLivre p (fun y => (custoCNF φ y : ℝ)) (List.finRange n) x

/-- Diferença exata de uma função multilinear entre os dois vértices de uma coordenada. -/
def diferencaCoordenada (F : (Fin n → ℝ) → ℝ) (p : Fin n → ℝ) (i : Fin n) : ℝ :=
  F (Function.update p i 1) - F (Function.update p i 0)

/-- Uma coordenada fora da lista de letras livres não altera a esperança. -/
theorem espLivre_update_vies_fora (p : Fin n → ℝ) (f : (Fin n → Bool) → ℝ) (i : Fin n)
    (t : ℝ) : ∀ (L : List (Fin n)), i ∉ L → ∀ (x : Fin n → Bool),
      espLivre (Function.update p i t) f L x = espLivre p f L x := by
  intro L
  induction L with
  | nil => intro _ x; rfl
  | cons j L ih =>
      intro hi x
      have hji : j ≠ i := by
        intro h
        subst j
        exact hi List.mem_cons_self
      have hiL : i ∉ L := fun h => hi (List.mem_cons_of_mem j h)
      simp only [a_torre, Function.update_of_ne hji]
      rw [ih hiL, ih hiL]

/-- A diferença entre os vértices é a derivada genuína de qualquer coordenada livre. -/
theorem hasDerivAt_espLivre_diferencaCoordenada (p : Fin n → ℝ) (f : (Fin n → Bool) → ℝ)
    (i : Fin n) : ∀ (L : List (Fin n)), L.Nodup → i ∈ L → ∀ (x : Fin n → Bool),
      HasDerivAt (fun t => espLivre (Function.update p i t) f L x)
        (diferencaCoordenada (fun q => espLivre q f L x) p i) (p i) := by
  intro L
  induction L with
  | nil => simp
  | cons j L ih =>
      intro hL hi x
      obtain ⟨hjL, hLL⟩ := List.nodup_cons.mp hL
      by_cases hji : j = i
      · subst j
        have hiL : i ∉ L := hjL
        simp only [a_torre, Function.update_self, diferencaCoordenada]
        simp_rw [espLivre_update_vies_fora p f i _ L hiL]
        have h := ((hasDerivAt_id (p i)).mul_const
            (espLivre p f L (Function.update x i true))).add
          (((hasDerivAt_const (p i) (1 : ℝ)).sub (hasDerivAt_id (p i))).mul_const
            (espLivre p f L (Function.update x i false)))
        convert h using 1 <;>
          first | with_unfolding_all rfl | ring
      · have hiL : i ∈ L := by
          rcases List.mem_cons.mp hi with h | h
          · exact False.elim (hji h.symm)
          · exact h
        simp only [a_torre, Function.update_of_ne hji, diferencaCoordenada]
        have h := ((ih hLL hiL (Function.update x j true)).const_mul (p j)).add
          ((ih hLL hiL (Function.update x j false)).const_mul (1 - p j))
        convert h using 1 <;>
          first | with_unfolding_all rfl | (simp only [diferencaCoordenada]; ring)

/-- A ponte analítica para o custo esperado com todas as letras livres. -/
theorem a_diferenca_do_custo_e_a_derivada (p : Fin n → ℝ) (φ : CNF n)
    (x : Fin n → Bool) (i : Fin n) :
    HasDerivAt (fun t => custoMedio (Function.update p i t) φ x)
      (diferencaCoordenada (fun q => custoMedio q φ x) p i) (p i) := by
  exact hasDerivAt_espLivre_diferencaCoordenada p (fun y => (custoCNF φ y : ℝ)) i
    (List.finRange n) (List.nodup_finRange n) (List.mem_finRange i) x

/-- Com todas as letras livres, a fórmula do primeiro momento é o produto de todas as falhas. -/
theorem espLivre_clausula_todas_livres (p : Fin n → ℝ) (C : Clausula n)
    (hC : (C.map Literal.var).Nodup) (x : Fin n → Bool) :
    espLivre p (falhaDaClausula C) (List.finRange n) x =
      (C.map (probabilidadeDeFalha p)).prod := by
  rw [a_formula_da_falha_da_clausula p C hC (List.finRange n) (List.nodup_finRange n) x]
  simp [letraLidaSatisfaz, produtoDasFalhasLivres]

/-- O custo esperado é a soma dos produtos das falhas, cláusula a cláusula. -/
theorem custoMedio_como_soma_de_produtos (p : Fin n → ℝ) (φ : CNF n)
    (hφ : ∀ C ∈ φ, (C.map Literal.var).Nodup) (x : Fin n → Bool) :
    custoMedio p φ x = (φ.map (fun C => (C.map (probabilidadeDeFalha p)).prod)).sum := by
  unfold custoMedio
  rw [a_esperanca_do_custo_compoe_clausula_a_clausula]
  apply congrArg List.sum
  apply List.map_congr_left
  intro C hC
  exact espLivre_clausula_todas_livres p C (hφ C hC) x

/-- As duas cláusulas de igualdade entre `i` e `j`, na convenção exata da bancada. -/
def clausulasIgualdade {n : ℕ} (i j : Fin n) : CNF n :=
  [[⟨i, false⟩, ⟨j, true⟩], [⟨i, true⟩, ⟨j, false⟩]]

/-- Dois blocos disjuntos, nas variáveis `0,1` e `2,3`. -/
def formulaDoisBlocos : CNF 4 :=
  clausulasIgualdade 0 1 ++ clausulasIgualdade 2 3

/-- Três blocos disjuntos, nas variáveis `0,1`, `2,3` e `4,5`. -/
def formulaTresBlocos : CNF 6 :=
  clausulasIgualdade 0 1 ++ clausulasIgualdade 2 3 ++ clausulasIgualdade 4 5

/-- O conjunto finito dos Nomes de uma fórmula. -/
def nomes {n : ℕ} (φ : CNF n) : Finset (Fin n → Bool) :=
  Finset.univ.filter (fun y => custoCNF φ y = 0)

/-- O Nome em que todas as variáveis são falsas. -/
def nomeTudoFalso {n : ℕ} : Fin n → Bool := fun _ => false

/-- Expansão algébrica exata do custo de dois blocos, em qualquer viés. -/
theorem custoMedio_formulaDoisBlocos (p : Fin 4 → ℝ) (x : Fin 4 → Bool) :
    custoMedio p formulaDoisBlocos x =
      p 0 * (1 - p 1) + (1 - p 0) * p 1 +
        p 2 * (1 - p 3) + (1 - p 2) * p 3 := by
  rw [custoMedio_como_soma_de_produtos p formulaDoisBlocos (by decide) x]
  simp [formulaDoisBlocos, clausulasIgualdade, probabilidadeDeFalha]
  ring

/-- Expansão algébrica exata do custo de três blocos, em qualquer viés. -/
theorem custoMedio_formulaTresBlocos (p : Fin 6 → ℝ) (x : Fin 6 → Bool) :
    custoMedio p formulaTresBlocos x =
      p 0 * (1 - p 1) + (1 - p 0) * p 1 +
        p 2 * (1 - p 3) + (1 - p 2) * p 3 +
          p 4 * (1 - p 5) + (1 - p 4) * p 5 := by
  rw [custoMedio_como_soma_de_produtos p formulaTresBlocos (by decide) x]
  simp [formulaTresBlocos, clausulasIgualdade, probabilidadeDeFalha]
  ring

/-- Dois blocos têm exatamente quatro Nomes; o cálculo também exibe o Nome todo falso. -/
theorem quatro_nomes_dois_blocos : (nomes formulaDoisBlocos).card = 4 := by decide

/-- Três blocos têm exatamente oito Nomes. -/
theorem oito_nomes_tres_blocos : (nomes formulaTresBlocos).card = 8 := by decide

theorem sat_dois_blocos : SAT formulaDoisBlocos := by
  refine ⟨nomeTudoFalso, ?_⟩
  decide

theorem sat_tres_blocos : SAT formulaTresBlocos := by
  refine ⟨nomeTudoFalso, ?_⟩
  decide

/-- No viés uniforme, dois blocos têm custo exatamente um. -/
theorem custo_uniforme_dois_blocos (x : Fin 4 → Bool) :
    custoMedio viesUniforme formulaDoisBlocos x = 1 := by
  rw [custoMedio_formulaDoisBlocos]
  norm_num [viesUniforme]

/-- No viés uniforme, três blocos têm custo exatamente três meios. -/
theorem custo_uniforme_tres_blocos (x : Fin 6 → Bool) :
    custoMedio viesUniforme formulaTresBlocos x = 3 / 2 := by
  rw [custoMedio_formulaTresBlocos]
  norm_num [viesUniforme]

-- Testes computáveis dos Nomes e testes aritméticos dos valores uniformes.
example : (nomes formulaDoisBlocos).card = 4 := by decide
example : (nomes formulaTresBlocos).card = 8 := by decide
example : custoMedio viesUniforme formulaDoisBlocos nomeTudoFalso = 1 := by
  norm_num [custoMedio_formulaDoisBlocos, viesUniforme]
example : custoMedio viesUniforme formulaTresBlocos nomeTudoFalso = 3 / 2 := by
  norm_num [custoMedio_formulaTresBlocos, viesUniforme]

/-- Em dois blocos uniformes, toda diferença de coordenada é zero. -/
theorem diferenca_uniforme_dois_blocos (x : Fin 4 → Bool) (i : Fin 4) :
    diferencaCoordenada (fun p => custoMedio p formulaDoisBlocos x) viesUniforme i = 0 := by
  fin_cases i <;>
    norm_num [diferencaCoordenada, custoMedio_formulaDoisBlocos, viesUniforme, Function.update, Fin.ext_iff]

/-- Em três blocos uniformes, toda diferença de coordenada é zero. -/
theorem diferenca_uniforme_tres_blocos (x : Fin 6 → Bool) (i : Fin 6) :
    diferencaCoordenada (fun p => custoMedio p formulaTresBlocos x) viesUniforme i = 0 := by
  fin_cases i <;>
    norm_num [diferencaCoordenada, custoMedio_formulaTresBlocos, viesUniforme, Function.update, Fin.ext_iff]

/-- As derivadas genuínas de todos os quatro custos coordenados são zero no ponto uniforme. -/
theorem derivada_uniforme_dois_blocos (x : Fin 4 → Bool) (i : Fin 4) :
    HasDerivAt (fun t => custoMedio (Function.update viesUniforme i t) formulaDoisBlocos x)
      0 (1 / 2) := by
  have h := a_diferenca_do_custo_e_a_derivada (viesUniforme : Fin 4 → ℝ)
    formulaDoisBlocos x i
  rw [diferenca_uniforme_dois_blocos x i] at h
  simpa only [viesUniforme] using h

/-- As derivadas genuínas de todos os seis custos coordenados são zero no ponto uniforme. -/
theorem derivada_uniforme_tres_blocos (x : Fin 6 → Bool) (i : Fin 6) :
    HasDerivAt (fun t => custoMedio (Function.update viesUniforme i t) formulaTresBlocos x)
      0 (1 / 2) := by
  have h := a_diferenca_do_custo_e_a_derivada (viesUniforme : Fin 6 → ℝ)
    formulaTresBlocos x i
  rw [diferenca_uniforme_tres_blocos x i] at h
  simpa only [viesUniforme] using h

/-- A projeção ao intervalo `[0,1]`, na ordem `min 1 (max 0 z)` da bancada. -/
def recorte (z : ℝ) : ℝ := min 1 (max 0 z)

/-- O passo simultâneo de primeira ordem com o fator de viés `pᵢ(1-pᵢ)`. -/
def passoVies (η : ℝ) (p : Fin n → ℝ) (φ : CNF n) (x : Fin n → Bool) : Fin n → ℝ :=
  fun i => recorte (p i - η * p i * (1 - p i) *
    diferencaCoordenada (fun q => custoMedio q φ x) p i)

/-- Gradiente nulo e ponto na caixa fazem a projeção ser exatamente a identidade. -/
theorem passoVies_de_gradiente_zero (η : ℝ) (p : Fin n → ℝ) (φ : CNF n)
    (x : Fin n → Bool) (hp : ∀ i, 0 ≤ p i ∧ p i ≤ 1)
    (hg : ∀ i, diferencaCoordenada (fun q => custoMedio q φ x) p i = 0) :
    passoVies η p φ x = p := by
  funext i
  simp only [passoVies, hg i, mul_zero, sub_zero]
  change min 1 (max 0 (p i)) = p i
  rw [max_eq_right (hp i).1, min_eq_right (hp i).2]

/-- Em dois blocos, o passo uniforme é a identidade para todo tamanho de passo. -/
theorem passo_uniforme_dois_blocos (η : ℝ) (x : Fin 4 → Bool) :
    passoVies η viesUniforme formulaDoisBlocos x = viesUniforme := by
  apply passoVies_de_gradiente_zero
  · intro i
    constructor <;> norm_num [viesUniforme]
  · exact diferenca_uniforme_dois_blocos x

/-- Em três blocos, o passo uniforme é a identidade para todo tamanho de passo. -/
theorem passo_uniforme_tres_blocos (η : ℝ) (x : Fin 6 → Bool) :
    passoVies η viesUniforme formulaTresBlocos x = viesUniforme := by
  apply passoVies_de_gradiente_zero
  · intro i
    constructor <;> norm_num [viesUniforme]
  · exact diferenca_uniforme_tres_blocos x

/-- A órbita inteira de dois blocos permanece no viés uniforme. -/
theorem iterado_passo_uniforme_dois_blocos (η : ℝ) (x : Fin 4 → Bool) (k : ℕ) :
    (fun p => passoVies η p formulaDoisBlocos x)^[k] viesUniforme = viesUniforme := by
  induction k with
  | zero => rfl
  | succ k ih =>
      rw [Function.iterate_succ_apply', ih, passo_uniforme_dois_blocos]

/-- A órbita inteira de três blocos permanece no viés uniforme. -/
theorem iterado_passo_uniforme_tres_blocos (η : ℝ) (x : Fin 6 → Bool) (k : ℕ) :
    (fun p => passoVies η p formulaTresBlocos x)^[k] viesUniforme = viesUniforme := by
  induction k with
  | zero => rfl
  | succ k ih =>
      rw [Function.iterate_succ_apply', ih, passo_uniforme_tres_blocos]

/-- A dinâmica de dois blocos não entra em `F < 1`, em nenhum número de passos. -/
theorem nao_entra_abaixo_de_um_dois_blocos (η : ℝ) (_hη : 0 < η) (x : Fin 4 → Bool) (k : ℕ) :
    ¬ custoMedio ((fun p => passoVies η p formulaDoisBlocos x)^[k] viesUniforme)
      formulaDoisBlocos x < 1 := by
  rw [iterado_passo_uniforme_dois_blocos, custo_uniforme_dois_blocos]
  norm_num

/-- A dinâmica de três blocos não entra em `F < 1`, em nenhum número de passos. -/
theorem nao_entra_abaixo_de_um_tres_blocos (η : ℝ) (_hη : 0 < η) (x : Fin 6 → Bool) (k : ℕ) :
    ¬ custoMedio ((fun p => passoVies η p formulaTresBlocos x)^[k] viesUniforme)
      formulaTresBlocos x < 1 := by
  rw [iterado_passo_uniforme_tres_blocos, custo_uniforme_tres_blocos]
  norm_num

/-- Parede exata de dois blocos: SAT e quatro Nomes, custo um, derivadas nulas e órbita constante. -/
theorem a_parede_do_vies_na_paridade_dois (x : Fin 4 → Bool) :
    SAT formulaDoisBlocos ∧
      (nomes formulaDoisBlocos).card = 4 ∧
      custoMedio viesUniforme formulaDoisBlocos x = 1 ∧
      (∀ i, diferencaCoordenada (fun p => custoMedio p formulaDoisBlocos x) viesUniforme i = 0) ∧
      (∀ i, HasDerivAt
        (fun t => custoMedio (Function.update viesUniforme i t) formulaDoisBlocos x) 0 (1 / 2)) ∧
      ∀ η, 0 < η → ∀ k,
        custoMedio ((fun p => passoVies η p formulaDoisBlocos x)^[k] viesUniforme)
          formulaDoisBlocos x = 1 := by
  refine ⟨sat_dois_blocos, quatro_nomes_dois_blocos, custo_uniforme_dois_blocos x,
    diferenca_uniforme_dois_blocos x, derivada_uniforme_dois_blocos x, ?_⟩
  intro η _hη k
  rw [iterado_passo_uniforme_dois_blocos, custo_uniforme_dois_blocos]

/-- Parede exata de três blocos: SAT e oito Nomes, custo `3/2`, derivadas nulas e órbita constante. -/
theorem a_parede_do_vies_na_paridade_tres (x : Fin 6 → Bool) :
    SAT formulaTresBlocos ∧
      (nomes formulaTresBlocos).card = 8 ∧
      custoMedio viesUniforme formulaTresBlocos x = 3 / 2 ∧
      (∀ i, diferencaCoordenada (fun p => custoMedio p formulaTresBlocos x) viesUniforme i = 0) ∧
      (∀ i, HasDerivAt
        (fun t => custoMedio (Function.update viesUniforme i t) formulaTresBlocos x) 0 (1 / 2)) ∧
      ∀ η, 0 < η → ∀ k,
        custoMedio ((fun p => passoVies η p formulaTresBlocos x)^[k] viesUniforme)
          formulaTresBlocos x = 3 / 2 := by
  refine ⟨sat_tres_blocos, oito_nomes_tres_blocos, custo_uniforme_tres_blocos x,
    diferenca_uniforme_tres_blocos x, derivada_uniforme_tres_blocos x, ?_⟩
  intro η _hη k
  rw [iterado_passo_uniforme_tres_blocos, custo_uniforme_tres_blocos]

#print axioms a_diferenca_do_custo_e_a_derivada
#print axioms a_parede_do_vies_na_paridade_dois
#print axioms a_parede_do_vies_na_paridade_tres

end TGLExt.Kimi.AParedeDoViesNaParidade
