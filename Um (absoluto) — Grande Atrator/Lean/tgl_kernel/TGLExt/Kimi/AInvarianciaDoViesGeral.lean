import TGLExt.Kimi.AInvarianciaDoViesSobComplemento

set_option autoImplicit false

/-!
# Invariância do viés para pesos arbitrários do custo

Generalizamos a projeção exata de onda-produto para uma função arbitrária `q : ℕ → ℝ` do custo.
A massa assinada de `x` é `massaProduto p x * q (custoCNF φ x)`.  Nenhuma propriedade algébrica
do peso é necessária: no viés uniforme, a involução de complemento transporta as massas sempre que
o custo da fórmula for invariante por complemento.

A projeção permanece parcial.  Denominador zero produz `none`; denominador não nulo produz os
quocientes exatos, aos quais o recorte numérico é aplicado somente depois.  Taylor e Gibbs são
instâncias diretas da mesma construção.
-/

noncomputable section

namespace TGLExt.Kimi.AInvarianciaDoViesGeral

open TGLExt TGLExt.TraducaoTuring
open TGLExt.AEsperancaCondicionalEAOrdemFiel
open TGLExt.Kimi.AEsperancaDoPrimeiroMomento
open TGLExt.Kimi.AParedeDoViesNaParidade
open TGLExt.Kimi.AInvarianciaDoViesSobComplemento

variable {n : ℕ}

/-- Massa assinada de onda-produto com um peso arbitrário do custo da atribuição. -/
def massaOndaGeral (p : Fin n → ℝ) (φ : CNF n) (q : ℕ → ℝ) (x : Fin n → Bool) : ℝ :=
  massaProduto p x * q (custoCNF φ x)

/-- Denominador exato da projeção com peso arbitrário. -/
def massaTotalGeral (p : Fin n → ℝ) (φ : CNF n) (q : ℕ → ℝ) : ℝ :=
  ∑ x : Fin n → Bool, massaOndaGeral p φ q x

/-- Massa assinada com peso arbitrário, condicionada ao valor da coordenada `i`. -/
def massaCondicionalGeral (p : Fin n → ℝ) (φ : CNF n) (q : ℕ → ℝ)
    (i : Fin n) (b : Bool) : ℝ :=
  ∑ x : Fin n → Bool, if x i = b then massaOndaGeral p φ q x else 0

/-- Projeção exata com peso arbitrário; denominador zero não produz ponto. -/
noncomputable def projecaoOndaGeral (p : Fin n → ℝ) (φ : CNF n) (q : ℕ → ℝ) :
    Option (Fin n → ℝ) :=
  if massaTotalGeral p φ q = 0 then none
  else some (fun i => massaCondicionalGeral p φ q i true / massaTotalGeral p φ q)

/-- A projeção exata seguida do adaptador de recorte usado na bancada. -/
def passoOndaGeral (p : Fin n → ℝ) (φ : CNF n) (q : ℕ → ℝ) : Option (Fin n → ℝ) :=
  (projecaoOndaGeral p φ q).map (fun p' i => recorte (p' i))

/-- Peso de Gibbs/exponencial `q c = r^c`, sem hipótese de positividade ou normalização. -/
def pesoGibbs (r : ℝ) (c : ℕ) : ℝ := r ^ c

/-- No viés uniforme, a complementação preserva cada massa com peso arbitrário do custo. -/
theorem massaOndaGeral_uniforme_complemento (φ : CNF n)
    (hφ : ∀ x, custoCNF φ (complemento x) = custoCNF φ x) (q : ℕ → ℝ)
    (x : Fin n → Bool) :
    massaOndaGeral viesUniforme φ q (complemento x) = massaOndaGeral viesUniforme φ q x := by
  simp only [massaOndaGeral, massaProduto_uniforme, hφ]

/-- A complementação identifica as massas condicionais, para qualquer peso do custo. -/
theorem massas_condicionais_iguais_geral (φ : CNF n)
    (hφ : ∀ x, custoCNF φ (complemento x) = custoCNF φ x) (q : ℕ → ℝ) (i : Fin n) :
    massaCondicionalGeral viesUniforme φ q i true =
      massaCondicionalGeral viesUniforme φ q i false := by
  classical
  unfold massaCondicionalGeral
  apply Fintype.sum_equiv (equivComplemento n)
  intro x
  cases hx : x i <;>
    simp [equivComplemento, complemento, hx, massaOndaGeral_uniforme_complemento φ hφ]

/-- O denominador se decompõe nas duas massas condicionais de qualquer coordenada. -/
theorem massaTotalGeral_eq_condicionais (p : Fin n → ℝ) (φ : CNF n) (q : ℕ → ℝ) (i : Fin n) :
    massaTotalGeral p φ q =
      massaCondicionalGeral p φ q i true + massaCondicionalGeral p φ q i false := by
  classical
  unfold massaTotalGeral massaCondicionalGeral
  rw [← Finset.sum_add_distrib]
  apply Finset.sum_congr rfl
  intro x _hx
  cases hxi : x i <;> simp

/-- Sob a simetria, o denominador é o dobro da massa condicional verdadeira. -/
theorem massaTotalGeral_uniforme_eq_duas_vezes_condicional (φ : CNF n)
    (hφ : ∀ x, custoCNF φ (complemento x) = custoCNF φ x) (q : ℕ → ℝ) (i : Fin n) :
    massaTotalGeral viesUniforme φ q = 2 * massaCondicionalGeral viesUniforme φ q i true := by
  rw [massaTotalGeral_eq_condicionais, ← massas_condicionais_iguais_geral φ hφ q i]
  ring

/-- Com denominador não nulo, cada coordenada projetada vale exatamente `1/2`. -/
theorem massaCondicionalGeral_div_massaTotalGeral_uniforme (φ : CNF n)
    (hφ : ∀ x, custoCNF φ (complemento x) = custoCNF φ x) (q : ℕ → ℝ)
    (hZ : massaTotalGeral viesUniforme φ q ≠ 0) (i : Fin n) :
    massaCondicionalGeral viesUniforme φ q i true / massaTotalGeral viesUniforme φ q = 1 / 2 := by
  rw [div_eq_iff hZ, massaTotalGeral_uniforme_eq_duas_vezes_condicional φ hφ q i]
  ring

/-- Toda projeção com peso arbitrário preserva o viés uniforme quando o denominador é não nulo. -/
theorem projecao_uniforme_geral (φ : CNF n)
    (hφ : ∀ x, custoCNF φ (complemento x) = custoCNF φ x) (q : ℕ → ℝ)
    (hZ : massaTotalGeral viesUniforme φ q ≠ 0) :
    projecaoOndaGeral viesUniforme φ q = some viesUniforme := by
  classical
  unfold projecaoOndaGeral
  rw [if_neg hZ]
  congr 1
  funext i
  exact massaCondicionalGeral_div_massaTotalGeral_uniforme φ hφ q hZ i

/-- Denominador zero faz a projeção geral falhar fechada. -/
theorem projecaoGeral_denominador_zero (p : Fin n → ℝ) (φ : CNF n) (q : ℕ → ℝ)
    (hZ : massaTotalGeral p φ q = 0) : projecaoOndaGeral p φ q = none := by
  simp [projecaoOndaGeral, hZ]

/-- O recorte posterior preserva a estacionariedade uniforme para qualquer peso do custo. -/
theorem passo_uniforme_geral (φ : CNF n)
    (hφ : ∀ x, custoCNF φ (complemento x) = custoCNF φ x) (q : ℕ → ℝ)
    (hZ : massaTotalGeral viesUniforme φ q ≠ 0) :
    passoOndaGeral viesUniforme φ q = some viesUniforme := by
  rw [passoOndaGeral, projecao_uniforme_geral φ hφ q hZ]
  simp only [Option.map_some]
  congr 1
  funext i
  norm_num [viesUniforme, recorte]

/-- O recorte posterior não produz ponto quando o denominador geral é zero. -/
theorem passoGeral_denominador_zero (p : Fin n → ℝ) (φ : CNF n) (q : ℕ → ℝ)
    (hZ : massaTotalGeral p φ q = 0) : passoOndaGeral p φ q = none := by
  simp [passoOndaGeral, projecaoGeral_denominador_zero p φ q hZ]

/-- Com `q = pesoTaylor β d`, a massa geral é definicionalmente a massa de Taylor anterior. -/
theorem massaOndaGeral_taylor (p : Fin n → ℝ) (φ : CNF n) (β : ℝ) (d : ℕ)
    (x : Fin n → Bool) :
    massaOndaGeral p φ (pesoTaylor β d) x = massaOnda p φ β d x := rfl

/-- O denominador geral especializado a Taylor é o denominador de Taylor anterior. -/
theorem massaTotalGeral_taylor (p : Fin n → ℝ) (φ : CNF n) (β : ℝ) (d : ℕ) :
    massaTotalGeral p φ (pesoTaylor β d) = massaTotal p φ β d := rfl

/-- A projeção geral especializada a Taylor é a projeção de Taylor anterior. -/
theorem projecaoOndaGeral_taylor (p : Fin n → ℝ) (φ : CNF n) (β : ℝ) (d : ℕ) :
    projecaoOndaGeral p φ (pesoTaylor β d) = projecaoOndaProduto p φ β d := rfl

/-- O passo geral especializado a Taylor é o passo com recorte anterior. -/
theorem passoOndaGeral_taylor (p : Fin n → ℝ) (φ : CNF n) (β : ℝ) (d : ℕ) :
    passoOndaGeral p φ (pesoTaylor β d) = passoOndaProduto p φ β d := rfl

/-- Taylor é um corolário direto da projeção geral, sem usar a forma do polinômio. -/
theorem projecao_uniforme_taylor (φ : CNF n)
    (hφ : ∀ x, custoCNF φ (complemento x) = custoCNF φ x) (β : ℝ) (d : ℕ)
    (hZ : massaTotal viesUniforme φ β d ≠ 0) :
    projecaoOndaProduto viesUniforme φ β d = some viesUniforme :=
  projecao_uniforme_geral φ hφ (pesoTaylor β d) hZ

/-- O passo de Taylor com recorte também é um corolário direto do teorema geral. -/
theorem passo_uniforme_taylor (φ : CNF n)
    (hφ : ∀ x, custoCNF φ (complemento x) = custoCNF φ x) (β : ℝ) (d : ℕ)
    (hZ : massaTotal viesUniforme φ β d ≠ 0) :
    passoOndaProduto viesUniforme φ β d = some viesUniforme :=
  passo_uniforme_geral φ hφ (pesoTaylor β d) hZ

/-- Gibbs `q c = r^c` é um corolário direto da projeção geral. -/
theorem projecao_uniforme_gibbs (φ : CNF n)
    (hφ : ∀ x, custoCNF φ (complemento x) = custoCNF φ x) (r : ℝ)
    (hZ : massaTotalGeral viesUniforme φ (pesoGibbs r) ≠ 0) :
    projecaoOndaGeral viesUniforme φ (pesoGibbs r) = some viesUniforme :=
  projecao_uniforme_geral φ hφ (pesoGibbs r) hZ

/-- O passo de Gibbs com recorte é igualmente um corolário direto do teorema geral. -/
theorem passo_uniforme_gibbs (φ : CNF n)
    (hφ : ∀ x, custoCNF φ (complemento x) = custoCNF φ x) (r : ℝ)
    (hZ : massaTotalGeral viesUniforme φ (pesoGibbs r) ≠ 0) :
    passoOndaGeral viesUniforme φ (pesoGibbs r) = some viesUniforme :=
  passo_uniforme_geral φ hφ (pesoGibbs r) hZ

/-- Dois blocos preservam o viés uniforme para qualquer peso do custo e denominador não nulo. -/
theorem projecao_dois_blocos_geral (q : ℕ → ℝ)
    (hZ : massaTotalGeral (viesUniforme : Fin 4 → ℝ) formulaDoisBlocos q ≠ 0) :
    projecaoOndaGeral viesUniforme formulaDoisBlocos q = some viesUniforme :=
  projecao_uniforme_geral formulaDoisBlocos custo_complemento_formulaDoisBlocos q hZ

/-- Três blocos preservam o viés uniforme para qualquer peso do custo e denominador não nulo. -/
theorem projecao_tres_blocos_geral (q : ℕ → ℝ)
    (hZ : massaTotalGeral (viesUniforme : Fin 6 → ℝ) formulaTresBlocos q ≠ 0) :
    projecaoOndaGeral viesUniforme formulaTresBlocos q = some viesUniforme :=
  projecao_uniforme_geral formulaTresBlocos custo_complemento_formulaTresBlocos q hZ

/-- O passo com recorte de dois blocos é estacionário para qualquer peso do custo. -/
theorem passo_dois_blocos_geral (q : ℕ → ℝ)
    (hZ : massaTotalGeral (viesUniforme : Fin 4 → ℝ) formulaDoisBlocos q ≠ 0) :
    passoOndaGeral viesUniforme formulaDoisBlocos q = some viesUniforme :=
  passo_uniforme_geral formulaDoisBlocos custo_complemento_formulaDoisBlocos q hZ

/-- O passo com recorte de três blocos é estacionário para qualquer peso do custo. -/
theorem passo_tres_blocos_geral (q : ℕ → ℝ)
    (hZ : massaTotalGeral (viesUniforme : Fin 6 → ℝ) formulaTresBlocos q ≠ 0) :
    passoOndaGeral viesUniforme formulaTresBlocos q = some viesUniforme :=
  passo_uniforme_geral formulaTresBlocos custo_complemento_formulaTresBlocos q hZ

/-- Taylor em dois blocos, recuperado diretamente da versão geral. -/
theorem projecao_taylor_dois_blocos (β : ℝ) (d : ℕ)
    (hZ : massaTotal (viesUniforme : Fin 4 → ℝ) formulaDoisBlocos β d ≠ 0) :
    projecaoOndaProduto viesUniforme formulaDoisBlocos β d = some viesUniforme :=
  projecao_uniforme_taylor formulaDoisBlocos custo_complemento_formulaDoisBlocos β d hZ

/-- Taylor em três blocos, recuperado diretamente da versão geral. -/
theorem projecao_taylor_tres_blocos (β : ℝ) (d : ℕ)
    (hZ : massaTotal (viesUniforme : Fin 6 → ℝ) formulaTresBlocos β d ≠ 0) :
    projecaoOndaProduto viesUniforme formulaTresBlocos β d = some viesUniforme :=
  projecao_uniforme_taylor formulaTresBlocos custo_complemento_formulaTresBlocos β d hZ

/-- Gibbs em dois blocos: corolário algébrico direto, para todo `r : ℝ`. -/
theorem projecao_gibbs_dois_blocos (r : ℝ)
    (hZ : massaTotalGeral (viesUniforme : Fin 4 → ℝ) formulaDoisBlocos (pesoGibbs r) ≠ 0) :
    projecaoOndaGeral viesUniforme formulaDoisBlocos (pesoGibbs r) = some viesUniforme :=
  projecao_uniforme_gibbs formulaDoisBlocos custo_complemento_formulaDoisBlocos r hZ

/-- Gibbs em três blocos: corolário algébrico direto, para todo `r : ℝ`. -/
theorem projecao_gibbs_tres_blocos (r : ℝ)
    (hZ : massaTotalGeral (viesUniforme : Fin 6 → ℝ) formulaTresBlocos (pesoGibbs r) ≠ 0) :
    projecaoOndaGeral viesUniforme formulaTresBlocos (pesoGibbs r) = some viesUniforme :=
  projecao_uniforme_gibbs formulaTresBlocos custo_complemento_formulaTresBlocos r hZ

/-- O passo com recorte de Gibbs em dois blocos permanece uniforme. -/
theorem passo_gibbs_dois_blocos (r : ℝ)
    (hZ : massaTotalGeral (viesUniforme : Fin 4 → ℝ) formulaDoisBlocos (pesoGibbs r) ≠ 0) :
    passoOndaGeral viesUniforme formulaDoisBlocos (pesoGibbs r) = some viesUniforme :=
  passo_uniforme_gibbs formulaDoisBlocos custo_complemento_formulaDoisBlocos r hZ

/-- O passo com recorte de Gibbs em três blocos permanece uniforme. -/
theorem passo_gibbs_tres_blocos (r : ℝ)
    (hZ : massaTotalGeral (viesUniforme : Fin 6 → ℝ) formulaTresBlocos (pesoGibbs r) ≠ 0) :
    passoOndaGeral viesUniforme formulaTresBlocos (pesoGibbs r) = some viesUniforme :=
  passo_uniforme_gibbs formulaTresBlocos custo_complemento_formulaTresBlocos r hZ

#print axioms projecao_uniforme_geral
#print axioms projecao_dois_blocos_geral
#print axioms projecao_tres_blocos_geral

end TGLExt.Kimi.AInvarianciaDoViesGeral
