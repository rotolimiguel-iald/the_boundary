import TGLExt.Kimi.AParedeDoViesNaParidade

set_option autoImplicit false

/-!
# Invariância do viés sob complemento

Este módulo formaliza a simetria da projeção exata de onda-produto usada na bancada E3.  Para
cada atribuição `x`, a massa assinada é `Pr_p[x] * T_d(β, custoCNF φ x)`, com
`T_d(β,c) = ∑ j = 0, ..., d, (-β)^j * choose(c,j)`.  A coordenada projetada é a massa com
`xᵢ = true` dividida pela massa total.

A projeção é parcial: denominador zero produz `none`, exatamente a falha fechada da bancada.  Sob
invariância do custo pela complementação de todos os bits, a involução de complemento emparelha
as massas condicionais dos dois valores de cada bit no ponto uniforme.  Não se afirma aqui
`AFronteira`, `P = NP`, `P ≠ NP`, mínimo local ou convergência de outras dinâmicas.
-/

noncomputable section

namespace TGLExt.Kimi.AInvarianciaDoViesSobComplemento

open TGLExt TGLExt.TraducaoTuring
open TGLExt.AEsperancaCondicionalEAOrdemFiel
open TGLExt.Kimi.AEsperancaDoPrimeiroMomento
open TGLExt.Kimi.AParedeDoViesNaParidade

variable {n : ℕ}

/-- Complementa todos os bits de uma atribuição. -/
def complemento (x : Fin n → Bool) : Fin n → Bool := fun i => !(x i)

/-- A complementação é uma involução. -/
theorem complemento_complemento (x : Fin n → Bool) : complemento (complemento x) = x := by
  funext i
  simp [complemento]

/-- A complementação como equivalência do espaço finito de atribuições. -/
def equivComplemento (n : ℕ) : (Fin n → Bool) ≃ (Fin n → Bool) where
  toFun := complemento
  invFun := complemento
  left_inv := complemento_complemento
  right_inv := complemento_complemento

/-- Probabilidade de uma atribuição na medida-produto de viés `p`. -/
def massaProduto (p : Fin n → ℝ) (x : Fin n → Bool) : ℝ :=
  ∏ i, if x i = true then p i else 1 - p i

/-- No viés uniforme, toda atribuição tem a mesma massa-produto. -/
theorem massaProduto_uniforme (x : Fin n → Bool) :
    massaProduto (viesUniforme : Fin n → ℝ) x = (1 / 2 : ℝ) ^ n := by
  norm_num [massaProduto, viesUniforme]
  rw [one_div, inv_pow]

/-- O peso exato de Taylor de ordem `d`, sem truncar a soma antecipadamente em `c`. -/
def pesoTaylor (β : ℝ) (d c : ℕ) : ℝ :=
  ∑ j ∈ Finset.range (d + 1), (-β) ^ j * (c.choose j : ℝ)

/-- A massa assinada de uma atribuição na onda-produto de ordem finita. -/
def massaOnda (p : Fin n → ℝ) (φ : CNF n) (β : ℝ) (d : ℕ) (x : Fin n → Bool) : ℝ :=
  massaProduto p x * pesoTaylor β d (custoCNF φ x)

/-- O denominador exato da projeção: a soma de todas as massas assinadas. -/
def massaTotal (p : Fin n → ℝ) (φ : CNF n) (β : ℝ) (d : ℕ) : ℝ :=
  ∑ x : Fin n → Bool, massaOnda p φ β d x

/-- A massa assinada condicionada a um valor booleano da coordenada `i`. -/
def massaCondicional (p : Fin n → ℝ) (φ : CNF n) (β : ℝ) (d : ℕ)
    (i : Fin n) (b : Bool) : ℝ :=
  ∑ x : Fin n → Bool, if x i = b then massaOnda p φ β d x else 0

/-- A projeção exata de onda-produto; denominador zero falha fechado e não produz ponto. -/
noncomputable def projecaoOndaProduto (p : Fin n → ℝ) (φ : CNF n) (β : ℝ) (d : ℕ) :
    Option (Fin n → ℝ) :=
  if massaTotal p φ β d = 0 then none
  else some (fun i => massaCondicional p φ β d i true / massaTotal p φ β d)

/-- A massa uniforme de uma atribuição é preservada pela complementação. -/
theorem massaOnda_uniforme_complemento (φ : CNF n)
    (hφ : ∀ x, custoCNF φ (complemento x) = custoCNF φ x) (β : ℝ) (d : ℕ)
    (x : Fin n → Bool) :
    massaOnda viesUniforme φ β d (complemento x) = massaOnda viesUniforme φ β d x := by
  simp only [massaOnda, massaProduto_uniforme, hφ]

/-- A involução de complemento identifica as massas condicionais dos dois valores de cada bit. -/
theorem massas_condicionais_iguais_no_vies_uniforme (φ : CNF n)
    (hφ : ∀ x, custoCNF φ (complemento x) = custoCNF φ x) (β : ℝ) (d : ℕ) (i : Fin n) :
    massaCondicional viesUniforme φ β d i true =
      massaCondicional viesUniforme φ β d i false := by
  classical
  unfold massaCondicional
  apply Fintype.sum_equiv (equivComplemento n)
  intro x
  cases hx : x i <;>
    simp [equivComplemento, complemento, hx, massaOnda_uniforme_complemento φ hφ]

/-- O denominador se decompõe nas massas condicionais `true` e `false` de qualquer coordenada. -/
theorem massaTotal_eq_condicionais (p : Fin n → ℝ) (φ : CNF n) (β : ℝ) (d : ℕ) (i : Fin n) :
    massaTotal p φ β d =
      massaCondicional p φ β d i true + massaCondicional p φ β d i false := by
  classical
  unfold massaTotal massaCondicional
  rw [← Finset.sum_add_distrib]
  apply Finset.sum_congr rfl
  intro x _hx
  cases hxi : x i <;> simp

/-- Sob a simetria, a massa total é o dobro de cada massa condicional verdadeira. -/
theorem massaTotal_uniforme_eq_duas_vezes_condicional (φ : CNF n)
    (hφ : ∀ x, custoCNF φ (complemento x) = custoCNF φ x) (β : ℝ) (d : ℕ) (i : Fin n) :
    massaTotal viesUniforme φ β d = 2 * massaCondicional viesUniforme φ β d i true := by
  rw [massaTotal_eq_condicionais, ← massas_condicionais_iguais_no_vies_uniforme φ hφ β d i]
  ring

/-- Cada quociente exato da projeção uniforme é `1/2`, inclusive com massas assinadas. -/
theorem massaCondicional_div_massaTotal_uniforme (φ : CNF n)
    (hφ : ∀ x, custoCNF φ (complemento x) = custoCNF φ x) (β : ℝ) (d : ℕ)
    (hZ : massaTotal viesUniforme φ β d ≠ 0) (i : Fin n) :
    massaCondicional viesUniforme φ β d i true / massaTotal viesUniforme φ β d = 1 / 2 := by
  rw [div_eq_iff hZ, massaTotal_uniforme_eq_duas_vezes_condicional φ hφ β d i]
  ring

/-- Com denominador não nulo, toda projeção finita no ponto uniforme devolve o ponto uniforme. -/
theorem projecao_uniforme_estacionaria (φ : CNF n)
    (hφ : ∀ x, custoCNF φ (complemento x) = custoCNF φ x) (β : ℝ) (d : ℕ)
    (hZ : massaTotal viesUniforme φ β d ≠ 0) :
    projecaoOndaProduto viesUniforme φ β d = some viesUniforme := by
  classical
  unfold projecaoOndaProduto
  rw [if_neg hZ]
  congr 1
  funext i
  exact massaCondicional_div_massaTotal_uniforme φ hφ β d hZ i

/-- Com denominador zero, a projeção não atribui ponto algum. -/
theorem projecao_denominador_zero_falha_fechada (p : Fin n → ℝ) (φ : CNF n) (β : ℝ) (d : ℕ)
    (hZ : massaTotal p φ β d = 0) : projecaoOndaProduto p φ β d = none := by
  simp [projecaoOndaProduto, hZ]

/-- O adaptador numérico de recorte da bancada, aplicado somente depois da projeção exata. -/
def passoOndaProduto (p : Fin n → ℝ) (φ : CNF n) (β : ℝ) (d : ℕ) : Option (Fin n → ℝ) :=
  (projecaoOndaProduto p φ β d).map (fun q i => recorte (q i))

/-- O recorte posterior preserva a estacionariedade uniforme de toda ordem finita. -/
theorem passo_uniforme_estacionario (φ : CNF n)
    (hφ : ∀ x, custoCNF φ (complemento x) = custoCNF φ x) (β : ℝ) (d : ℕ)
    (hZ : massaTotal viesUniforme φ β d ≠ 0) :
    passoOndaProduto viesUniforme φ β d = some viesUniforme := by
  rw [passoOndaProduto, projecao_uniforme_estacionaria φ hφ β d hZ]
  simp only [Option.map_some]
  congr 1
  funext i
  norm_num [viesUniforme, recorte]

/-- O recorte posterior não cria valor quando o denominador exato é zero. -/
theorem passo_denominador_zero_falha_fechada (p : Fin n → ℝ) (φ : CNF n) (β : ℝ) (d : ℕ)
    (hZ : massaTotal p φ β d = 0) : passoOndaProduto p φ β d = none := by
  simp [passoOndaProduto, projecao_denominador_zero_falha_fechada p φ β d hZ]

/-- O custo de dois blocos de igualdade é invariante pela complementação de todos os bits. -/
theorem custo_complemento_formulaDoisBlocos (x : Fin 4 → Bool) :
    custoCNF formulaDoisBlocos (complemento x) = custoCNF formulaDoisBlocos x := by
  revert x
  decide

/-- O custo de três blocos de igualdade é invariante pela complementação de todos os bits. -/
theorem custo_complemento_formulaTresBlocos (x : Fin 6 → Bool) :
    custoCNF formulaTresBlocos (complemento x) = custoCNF formulaTresBlocos x := by
  revert x
  decide

/-- Dois blocos: toda ordem e todo `β` com denominador não nulo projetam ao viés uniforme. -/
theorem projecao_uniforme_dois_blocos (β : ℝ) (d : ℕ)
    (hZ : massaTotal (viesUniforme : Fin 4 → ℝ) formulaDoisBlocos β d ≠ 0) :
    projecaoOndaProduto viesUniforme formulaDoisBlocos β d = some viesUniforme :=
  projecao_uniforme_estacionaria formulaDoisBlocos custo_complemento_formulaDoisBlocos β d hZ

/-- Três blocos: toda ordem e todo `β` com denominador não nulo projetam ao viés uniforme. -/
theorem projecao_uniforme_tres_blocos (β : ℝ) (d : ℕ)
    (hZ : massaTotal (viesUniforme : Fin 6 → ℝ) formulaTresBlocos β d ≠ 0) :
    projecaoOndaProduto viesUniforme formulaTresBlocos β d = some viesUniforme :=
  projecao_uniforme_estacionaria formulaTresBlocos custo_complemento_formulaTresBlocos β d hZ

/-- Dois blocos permanecem uniformes também depois do adaptador de recorte. -/
theorem passo_uniforme_dois_blocos (β : ℝ) (d : ℕ)
    (hZ : massaTotal (viesUniforme : Fin 4 → ℝ) formulaDoisBlocos β d ≠ 0) :
    passoOndaProduto viesUniforme formulaDoisBlocos β d = some viesUniforme :=
  passo_uniforme_estacionario formulaDoisBlocos custo_complemento_formulaDoisBlocos β d hZ

/-- Três blocos permanecem uniformes também depois do adaptador de recorte. -/
theorem passo_uniforme_tres_blocos (β : ℝ) (d : ℕ)
    (hZ : massaTotal (viesUniforme : Fin 6 → ℝ) formulaTresBlocos β d ≠ 0) :
    passoOndaProduto viesUniforme formulaTresBlocos β d = some viesUniforme :=
  passo_uniforme_estacionario formulaTresBlocos custo_complemento_formulaTresBlocos β d hZ

#print axioms projecao_uniforme_estacionaria
#print axioms projecao_uniforme_dois_blocos
#print axioms projecao_uniforme_tres_blocos

end TGLExt.Kimi.AInvarianciaDoViesSobComplemento
