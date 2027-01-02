import TGLExt.OLeitorDoNomeProprio

set_option autoImplicit false

/-!
# A paridade do Nome único sobre GF(2)

Identidade puramente algébrica para CNF finitas. Nenhuma máquina, cota de tempo ou resolução de
`AFronteira` é introduzida.
-/

namespace TGLExt.Kimi.AParidadeDoNomeUnico

open scoped BigOperators
open TGLExt TGLExt.TraducaoTuring
open TGLExt.ADerivadaNoZeroELocal
open TGLExt.OLeitorDoNomeProprio TGLExt.ONomeProprioEAPlacaAjustada

variable {n : ℕ}

/-- O indicador do Nome em `GF(2)`. -/
def indicadorDoNomeGF2 (φ : CNF n) (y : Fin n → Bool) : ZMod 2 :=
  if custoCNF φ y = 0 then 1 else 0

/-- A falha de uma cláusula em `GF(2)`. -/
def falhaDaClausulaGF2 (C : Clausula n) (y : Fin n → Bool) : ZMod 2 :=
  if satisfeita C y = true then 0 else 1

/-- A soma, sobre todas as palavras Booleanas, do indicador do Nome em `GF(2)`. -/
def paridadeDoNome (φ : CNF n) : ZMod 2 :=
  ∑ y : Fin n → Bool, indicadorDoNomeGF2 φ y

/-- As cláusulas de `φ`, sem repetição. -/
noncomputable def clausulasDistintas (φ : CNF n) : Finset (Clausula n) := by
  classical
  exact φ.toFinset

theorem mem_clausulasDistintas (φ : CNF n) (C : Clausula n) :
    C ∈ clausulasDistintas φ ↔ C ∈ φ := by
  classical
  simp [clausulasDistintas]

/-- O produto sobre as cláusulas distintas de `1 + falha` em `GF(2)`. -/
noncomputable def produtoUmMaisFalha (φ : CNF n) (y : Fin n → Bool) : ZMod 2 :=
  ∏ C ∈ clausulasDistintas φ, (1 + falhaDaClausulaGF2 C y)

/-- A paridade é a redução módulo dois da contagem já definida de Nomes. -/
theorem paridadeDoNome_eq_cast_nomes (φ : CNF n) :
    paridadeDoNome φ = (nomes φ : ZMod 2) := by
  simp [paridadeDoNome, indicadorDoNomeGF2, nomes]

/-- Na classe prometida, a contagem de Nomes só pode ser zero ou um. -/
theorem nomes_eq_zero_ou_um (φ : CNF n) (h : nomes φ ≤ 1) :
    nomes φ = 0 ∨ nomes φ = 1 := by
  omega

/-- A paridade é um exatamente quando há um Nome, na classe de no máximo um Nome. -/
theorem a_paridade_e_um_sse_sat (φ : CNF n) (h : nomes φ ≤ 1) :
    paridadeDoNome φ = 1 ↔ SAT φ := by
  rw [paridadeDoNome_eq_cast_nomes, ha_nome_sse_nomes]
  rcases nomes_eq_zero_ou_um φ h with h0 | h1
  · simp [h0]
  · simp [h1]

/-- A paridade é zero exatamente quando não há Nome, na mesma classe. -/
theorem a_paridade_e_zero_sse_nao_sat (φ : CNF n) (h : nomes φ ≤ 1) :
    paridadeDoNome φ = 0 ↔ ¬ SAT φ := by
  rw [paridadeDoNome_eq_cast_nomes, ha_nome_sse_nomes]
  rcases nomes_eq_zero_ou_um φ h with h0 | h1
  · simp [h0]
  · simp [h1]

/-- As duas leituras do bit de paridade na classe de no máximo um Nome. -/
theorem a_paridade_do_nome_unico_decide_sat (φ : CNF n) (h : nomes φ ≤ 1) :
    (paridadeDoNome φ = 1 ↔ SAT φ) ∧ (paridadeDoNome φ = 0 ↔ ¬ SAT φ) :=
  ⟨a_paridade_e_um_sse_sat φ h, a_paridade_e_zero_sse_nao_sat φ h⟩

/-- Em cada palavra, o indicador do Nome é o produto de `1 + falha` nas cláusulas distintas. -/
theorem o_indicador_e_o_produto (φ : CNF n) (y : Fin n → Bool) :
    indicadorDoNomeGF2 φ y = produtoUmMaisFalha φ y := by
  classical
  unfold indicadorDoNomeGF2 produtoUmMaisFalha
  by_cases h0 : custoCNF φ y = 0
  · rw [if_pos h0]
    symm
    apply Finset.prod_eq_one
    intro C hC
    have hCsat : satisfeita C y = true :=
      (custoCNF_zero_sse φ y).mp h0 C ((mem_clausulasDistintas φ C).mp hC)
    simp [falhaDaClausulaGF2, hCsat]
  · rw [if_neg h0]
    have hn : ¬ ∀ C ∈ φ, satisfeita C y = true := by
      intro hall
      exact h0 ((custoCNF_zero_sse φ y).mpr hall)
    push Not at hn
    obtain ⟨C, hC, hCs⟩ := hn
    symm
    apply Finset.prod_eq_zero ((mem_clausulasDistintas φ C).mpr hC)
    have hs : satisfeita C y = false := by
      cases hsat : satisfeita C y <;> simp_all
    have hf : falhaDaClausulaGF2 C y = 1 := by
      simp [falhaDaClausulaGF2, hs]
    rw [hf]
    decide

/-- Expansão do produto como soma sobre todos os subconjuntos de cláusulas distintas. -/
theorem o_produto_e_a_soma_sobre_subconjuntos (φ : CNF n) (y : Fin n → Bool) :
    produtoUmMaisFalha φ y =
      ∑ T ∈ (clausulasDistintas φ).powerset, ∏ C ∈ T, falhaDaClausulaGF2 C y := by
  classical
  exact Finset.prod_one_add (clausulasDistintas φ)

/-- A identidade completa do indicador, sem sinal negativo e sem inclusão–exclusão real. -/
theorem o_indicador_expande_sem_sinal_negativo (φ : CNF n) (y : Fin n → Bool) :
    indicadorDoNomeGF2 φ y =
      ∑ T ∈ (clausulasDistintas φ).powerset, ∏ C ∈ T, falhaDaClausulaGF2 C y := by
  rw [o_indicador_e_o_produto, o_produto_e_a_soma_sobre_subconjuntos]

/-- O reconhecedor Booleano definido pela paridade. É uma função, não uma máquina tipada. -/
def reconhecedorDaParidade (m : ℕ) (φ : CNF m) : Bool :=
  decide (paridadeDoNome φ = 1)

/-- A função de paridade cumpre exatamente a hipótese do reconhecedor de posto até um. -/
theorem reconhecedor_da_paridade_correto (φ : CNF n) (h : nomes φ ≤ 1) :
    reconhecedorDaParidade n φ = true ↔ SAT φ := by
  simpa [reconhecedorDaParidade] using a_paridade_e_um_sse_sat φ h

/-- Composição funcional com `reconhecer_o_posto_ate_um_basta`, sem afirmação de máquina. -/
theorem a_paridade_compoe_o_reconhecimento_do_posto_ate_um
    (Φ : Finset (CNF n)) (t : ℕ) (ht : Φ.card * 13 ^ t < 16 ^ t) :
    ∃ placa : (k : ℕ) → Fin t → Tabela n k,
      ∀ φ ∈ Φ, (SAT φ ↔ ∃ k ≤ n + 2, ∃ i,
        custoCNF φ
          (fun l => reconhecedorDaParidade _
            ([⟨letraDaFormula k l, true⟩] :: comTabela φ (placa k i))) = 0) := by
  apply reconhecer_o_posto_ate_um_basta reconhecedorDaParidade _ Φ t ht
  intro m ψ hψ
  exact reconhecedor_da_paridade_correto ψ hψ

/-! ## Exemplos finitos -/

/-- A fórmula vazia em zero letras tem um Nome e paridade um. -/
theorem exemplo_formula_vazia :
    nomes ([] : CNF 0) = 1 ∧ paridadeDoNome ([] : CNF 0) = 1 ∧ SAT ([] : CNF 0) := by
  have hconta : nomes ([] : CNF 0) = 1 := by decide
  have hpar : paridadeDoNome ([] : CNF 0) = 1 := by decide
  refine ⟨hconta, hpar, (ha_nome_sse_nomes _).mpr ?_⟩
  omega

/-- As duas unidades contraditórias não têm Nome e têm paridade zero. -/
def formulaContraditoria : CNF 1 := [[⟨0, true⟩], [⟨0, false⟩]]

theorem exemplo_unidades_contraditorias :
    nomes formulaContraditoria = 0 ∧ paridadeDoNome formulaContraditoria = 0 ∧
      ¬ SAT formulaContraditoria := by
  have hconta : nomes formulaContraditoria = 0 := by decide
  have hpar : paridadeDoNome formulaContraditoria = 0 := by decide
  refine ⟨hconta, hpar, ?_⟩
  rw [ha_nome_sse_nomes, hconta]
  exact Nat.not_lt_zero 0

/-- A fórmula que fixa a única letra como falsa tem exatamente um Nome e paridade um. -/
def formulaNomeUnico : CNF 1 := [[⟨0, false⟩]]

theorem exemplo_nome_unico :
    nomes formulaNomeUnico = 1 ∧ paridadeDoNome formulaNomeUnico = 1 ∧
      SAT formulaNomeUnico := by
  have hconta : nomes formulaNomeUnico = 1 := by decide
  have hpar : paridadeDoNome formulaNomeUnico = 1 := by decide
  refine ⟨hconta, hpar, (ha_nome_sse_nomes _).mpr ?_⟩
  omega

/-- A fórmula vazia em uma letra tem dois Nomes: apesar de SAT, sua paridade é zero e ela está
fora da hipótese `nomes φ ≤ 1`. -/
theorem exemplo_dois_nomes_fora_da_classe :
    nomes ([] : CNF 1) = 2 ∧ SAT ([] : CNF 1) ∧ paridadeDoNome ([] : CNF 1) = 0 ∧
      ¬ nomes ([] : CNF 1) ≤ 1 := by
  have hconta : nomes ([] : CNF 1) = 2 := by decide
  have hpar : paridadeDoNome ([] : CNF 1) = 0 := by decide
  refine ⟨hconta, (ha_nome_sse_nomes _).mpr ?_, hpar, ?_⟩
  · omega
  · omega

#print axioms a_paridade_do_nome_unico_decide_sat
#print axioms o_indicador_expande_sem_sinal_negativo
#print axioms a_paridade_compoe_o_reconhecimento_do_posto_ate_um

end TGLExt.Kimi.AParidadeDoNomeUnico
