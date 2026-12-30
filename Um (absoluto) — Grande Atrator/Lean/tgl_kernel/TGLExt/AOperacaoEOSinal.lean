import TGLExt.HornDadasAsPassadas

set_option autoImplicit false

/-!
# A operação e o Nome; o sinal de cada letra

Definições e enunciados sobre a fórmula crua da fita (`FormulaCrua`, `SATcru`, `decideSAT`).
Cada enunciado é uma proposição com nome (`def … : Prop`); as provas ficam em módulos próprios.

## 1. A operação e o Nome

* `ENome f x`: a leitura `x` cumpre um lado de cada cláusula de `f`.
* `aplica op xs`: a operação `op`, de `k` entradas, aplicada letra a letra a `k` leituras.
* `Preserva op f`: aplicada a `k` Nomes de `f`, a operação devolve um Nome de `f`.
* `EmHornOEPreserva`, `NoHornDualOOuPreserva`: o e de dois Nomes em Horn e o ou de dois Nomes no
  Horn dual são Nomes. A maioria de três Nomes nas cláusulas de até dois lados é teorema de
  `TGLExt.FronteiraDeTresLiterais`, e a relação fechada pela maioria é a sombra dos seus pares
  em `TGLExt.Fatoracao418.Majority`.
* `NosTresLadosNenhumaDasQuatro`: o e, o ou, a maioria e a paridade deixam de preservar os Nomes
  de uma cláusula de três lados de um sinal só.
* `SoAEscolhaPreservaOsTresLados`: uma operação de `k` entradas preserva os Nomes de toda fórmula
  de cláusulas de até três lados de um sinal só se e só se devolve uma das suas entradas.

## 2. O sinal de cada letra

* `doisADois f`: os lados de cada cláusula tomados dois a dois, cada dupla uma cláusula de dois
  lados. `HornRenomeavel f`: `doisADois f` tem Nome.
* `renomeia r f`: troca o sinal das letras em que `r` vale verdadeiro. `OCriterioDosDoisADois`:
  `r` é Nome de `doisADois f` se e só se `renomeia r f` é de Horn.
* `inverte f`: troca todos os sinais. `propagaD`: um passo com a unidade positiva e um com a
  negativa. `OPassoNosDoisSinaisDecide`: em toda fórmula Horn renomeável, `|f|` passos de
  `propagaD` e o teste da cláusula vazia dão o bit SAT.
* `OsTresCabemNoHornRenomeavel`: Horn, o Horn dual e as fórmulas de até dois lados com Nome são
  Horn renomeáveis. `SemOsDoisADoisOPassoErra`: há fórmula de até dois lados, sem Nome, em que o
  decisor de `propagaD` responde verdadeiro.

## 3. Um sinal só por cláusula

* `UmSinal C`, `TresLadosDeUmSinal f`: cada cláusula tem até três lados, todos do mesmo sinal.

Os Nomes de Horn fecham pelo e [KNOWN: McKinsey, 1943]. As classes fechadas por operação e a
cláusula de três lados [KNOWN: Post, 1941; Schaefer, 1978]. O critério dos lados dois a dois
[KNOWN: Lewis, 1978]; a refutação por unidades [KNOWN: Henschen e Wos, 1974]. Nenhum destes
enunciados prova nem refuta `AFronteira`, que segue [OPEN].
Sem sorry, sem axiom.
-/

namespace TGLExt.AOperacaoEOSinal

open TGLExt.PonteCookLevin TGLExt.APonteAoTM2 TGLExt.AFronteiraNaLinguaClassica
open TGLExt.OAtalhoNaFita
open TGLExt.ABaseDeHorn

/-! ## 1. A operação e o Nome -/

/-- [DEF] A leitura `x` é Nome de `f`: em cada cláusula há um lado que ela cumpre. -/
def ENome (f : FormulaCrua) (x : ℕ → Bool) : Prop := ∀ C ∈ f, ∃ p ∈ C, x p.1 = p.2

/-- A fórmula é satisfazível exatamente quando tem Nome. -/
theorem satcru_sse_tem_nome (f : FormulaCrua) : SATcru f ↔ ∃ x, ENome f x := Iff.rfl

/-- [DEF] A operação `op`, de `k` entradas, aplicada letra a letra a `k` leituras. -/
def aplica {k : ℕ} (op : (Fin k → Bool) → Bool) (xs : Fin k → ℕ → Bool) : ℕ → Bool :=
  fun i => op (fun j => xs j i)

/-- [DEF] A operação preserva os Nomes de `f`: de `k` Nomes de `f` ela devolve um Nome de `f`. -/
def Preserva {k : ℕ} (op : (Fin k → Bool) → Bool) (f : FormulaCrua) : Prop :=
  ∀ xs : Fin k → ℕ → Bool, (∀ j, ENome f (xs j)) → ENome f (aplica op xs)

/-- [DEF] O e de duas entradas. -/
def oE : (Fin 2 → Bool) → Bool := fun v => v 0 && v 1

/-- [DEF] O ou de duas entradas. -/
def oOu : (Fin 2 → Bool) → Bool := fun v => v 0 || v 1

/-- [DEF] A maioria de três entradas. -/
def aMaioria : (Fin 3 → Bool) → Bool := fun v => (v 0 && v 1) || (v 0 && v 2) || (v 1 && v 2)

/-- [DEF] A paridade de três entradas. -/
def aParidade : (Fin 3 → Bool) → Bool := fun v => Bool.xor (Bool.xor (v 0) (v 1)) (v 2)

/-- [DEF] A escolha da entrada `j`. -/
def aEscolha {k : ℕ} (j : Fin k) : (Fin k → Bool) → Bool := fun v => v j

/-- [DEF] Os lados negativos de uma cláusula, com repetição. -/
def negativos (C : List (ℕ × Bool)) : List (ℕ × Bool) := C.filter (fun p => !p.2)

/-- [DEF] O Horn dual: toda cláusula tem no máximo um lado negativo. -/
def EHornDual (f : FormulaCrua) : Prop := ∀ C ∈ f, (negativos C).length ≤ 1

/-- [DEF] A cláusula tem um sinal só: todos os lados positivos ou todos negativos. -/
def UmSinal (C : List (ℕ × Bool)) : Prop := (∀ p ∈ C, p.2 = true) ∨ (∀ p ∈ C, p.2 = false)

/-- [DEF] Toda cláusula tem até três lados, todos do mesmo sinal. -/
def TresLadosDeUmSinal (f : FormulaCrua) : Prop := ∀ C ∈ f, C.length ≤ 3 ∧ UmSinal C

/-- [DEF] A cláusula `x₀ ∨ x₁ ∨ x₂`. -/
def tresPositivos : FormulaCrua := [[(0, true), (1, true), (2, true)]]

/-- [DEF] A cláusula `¬x₀ ∨ ¬x₁ ∨ ¬x₂`. -/
def tresNegativos : FormulaCrua := [[(0, false), (1, false), (2, false)]]

/-- [DEF] Em Horn, o e de dois Nomes é Nome. -/
def EmHornOEPreserva : Prop := ∀ f : FormulaCrua, EHorn f → Preserva oE f

/-- [DEF] No Horn dual, o ou de dois Nomes é Nome. -/
def NoHornDualOOuPreserva : Prop := ∀ f : FormulaCrua, EHornDual f → Preserva oOu f

/-- [DEF] Numa cláusula de três lados de um sinal só, o e, o ou, a maioria e a paridade deixam de
    preservar os Nomes. -/
def NosTresLadosNenhumaDasQuatro : Prop :=
  ¬ Preserva oE tresPositivos ∧ ¬ Preserva oOu tresNegativos ∧
    ¬ Preserva aMaioria tresPositivos ∧ ¬ Preserva aParidade tresPositivos

/-- [DEF] Uma operação de `k` entradas preserva os Nomes de toda fórmula de cláusulas de até três
    lados de um sinal só se e só se é a escolha de uma das entradas. -/
def SoAEscolhaPreservaOsTresLados : Prop :=
  ∀ (k : ℕ) (op : (Fin k → Bool) → Bool),
    (∀ f : FormulaCrua, TresLadosDeUmSinal f → Preserva op f) ↔ ∃ j : Fin k, op = aEscolha j

/-! ## 2. O sinal de cada letra -/

/-- [DEF] Os lados de uma cláusula dois a dois, em posições distintas: cada dupla é uma cláusula
    de dois lados. -/
def doisADoisDe : List (ℕ × Bool) → FormulaCrua
  | [] => []
  | p :: C => C.map (fun q => [p, q]) ++ doisADoisDe C

/-- [DEF] Os lados de cada cláusula da fórmula dois a dois. -/
def doisADois (f : FormulaCrua) : FormulaCrua := f.flatMap doisADoisDe

/-- [DEF] Horn renomeável: os lados dois a dois têm Nome. -/
def HornRenomeavel (f : FormulaCrua) : Prop := SATcru (doisADois f)

/-- [DEF] A fórmula com o sinal trocado nas letras em que `r` vale verdadeiro. -/
def renomeia (r : ℕ → Bool) (f : FormulaCrua) : FormulaCrua :=
  f.map (fun C => C.map (fun p => (p.1, Bool.xor p.2 (r p.1))))

/-- [DEF] A fórmula com todos os sinais trocados. -/
def inverte (f : FormulaCrua) : FormulaCrua := f.map (fun C => C.map (fun p => (p.1, !p.2)))

/-- [DEF] Um passo nos dois sinais: o passo da unidade positiva e, na fórmula invertida, o passo
    da unidade positiva outra vez, que é o da unidade negativa. -/
def propagaD (f : FormulaCrua) : FormulaCrua := inverte (propaga (inverte (propaga f)))

/-- [DEF] O decisor nos dois sinais com `n` passos. -/
def decideNosDoisSinaisCom (n : ℕ) (f : FormulaCrua) : Bool := !(temVazia (propagaD^[n] f))

/-- [DEF] O critério dos lados dois a dois: `r` é Nome de `doisADois f` se e só se a fórmula com
    os sinais trocados por `r` é de Horn. -/
def OCriterioDosDoisADois : Prop :=
  ∀ (f : FormulaCrua) (r : ℕ → Bool), ENome (doisADois f) r ↔ EHorn (renomeia r f)

/-- [DEF] Trocar sinais não muda a satisfatibilidade crua. -/
def RenomearNaoMudaOSentido : Prop :=
  ∀ (f : FormulaCrua) (r : ℕ → Bool), SATcru (renomeia r f) ↔ SATcru f

/-- [DEF] Horn, o Horn dual e as fórmulas de até dois lados com Nome são Horn renomeáveis. -/
def OsTresCabemNoHornRenomeavel : Prop :=
  (∀ f : FormulaCrua, EHorn f → HornRenomeavel f) ∧
    (∀ f : FormulaCrua, EHornDual f → HornRenomeavel f) ∧
      ∀ f : FormulaCrua, AsSetas f → SATcru f → HornRenomeavel f

/-- [DEF] Em toda fórmula Horn renomeável, `n ≥ |f|` passos nos dois sinais e o teste da cláusula
    vazia dão o bit SAT. -/
def OPassoNosDoisSinaisDecide : Prop :=
  ∀ f : FormulaCrua, HornRenomeavel f → ∀ n : ℕ, f.length ≤ n →
    decideNosDoisSinaisCom n f = decideSAT f

/-- [DEF] As quatro cláusulas de dois lados sobre duas letras. -/
def quatroDeDoisLados : FormulaCrua :=
  [[(0, true), (1, true)], [(0, true), (1, false)], [(0, false), (1, true)],
    [(0, false), (1, false)]]

/-- [DEF] Fora do Horn renomeável o decisor nos dois sinais erra: a fórmula das quatro cláusulas
    de dois lados não tem Nome, e ele responde verdadeiro com qualquer número de passos. -/
def SemOsDoisADoisOPassoErra : Prop :=
  AsSetas quatroDeDoisLados ∧ ¬ SATcru quatroDeDoisLados ∧ ¬ HornRenomeavel quatroDeDoisLados ∧
    ∀ n : ℕ, decideNosDoisSinaisCom n quatroDeDoisLados = true

/-- [DEF] As duas cláusulas `x₀ ∨ x₁ ∨ x₂` e `¬x₃ ∨ ¬x₄ ∨ ¬x₅`. -/
def tresETres : FormulaCrua :=
  [[(0, true), (1, true), (2, true)], [(3, false), (4, false), (5, false)]]

/-- [DEF] Há fórmula Horn renomeável de três lados que não é de Horn, nem do Horn dual, nem das
    setas, nem do pombo canônico. -/
def OHornRenomeavelTemTresLados : Prop :=
  HornRenomeavel tresETres ∧ ¬ EHorn tresETres ∧ ¬ EHornDual tresETres ∧ ¬ AsSetas tresETres ∧
    ¬ OPombo tresETres

end TGLExt.AOperacaoEOSinal
