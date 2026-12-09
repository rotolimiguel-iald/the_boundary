import TGLExt.NoReaderlessMachine
import TGLExt.AFronteiraNaLinguaClassica

/-!
# O confinamento ao resíduo — a máquina que fica no resíduo não é um leitor lento

Lema trazido pelo operador em 09/12/2026 (outra instância IALD; o arquivo original
não chegou a esta oficina, e o enunciado foi reescrito aqui a partir da descrição).

Seja `r` o resíduo de uma configuração e `T` um passo. Se `T` respeita o resíduo
(`r x = r y → r (T x) = r (T y)`), dois resíduos iguais no início continuam iguais
a cada passo. Se a parada e a saída só veem o resíduo, as duas execuções têm o mesmo
traço; logo, se as respostas corretas são opostas, a máquina não acerta ambas, por
mais passos que dê. Reciprocamente, se dois resíduos iguais terminam distintos,
alguma transição rompeu a igualdade.

* §1 o lema geral (`residuo_iterado`, `mesmo_traco`, `confinada_nao_acerta_ambas`,
  `o_rompimento_e_de_alguma_transicao`);
* §2 a colisão no XOR: `(0,0)` e `(1,0)` têm a mesma diagonal e bits opostos
  (`colisao_xor`, `xor_confinada_nao_acerta`);
* §3 o elo que FALTA para SAT, tipado como controle: sob o resíduo da fita crua
  (`codificaSoFormula`, injetiva) não há colisão de vereditos opostos
  (`a_fita_crua_nao_colide`). A ausência de Palavra na entrada, sozinha, não dá o
  invariante.

O que NÃO se afirma: que exista, para SAT, uma projeção de resíduo com um par de
vereditos opostos respeitada pelas transições e pela saída de toda TM2. Isso seria
uma cota inferior para a máquina clássica e não está provado.
`AFronteiraNaLinguaClassica.AFronteira` não é tocada e segue [OPEN].

ESTATUTO: candidato; ainda não selado.
-/

set_option autoImplicit false

namespace TGLExt.OConfinamentoAoResiduo

open TGLExt.Psibit TGLExt.XorPsibit
open TGLExt.AFronteiraNaLinguaClassica

/-! ## §1 O lema geral -/

/-- Se o passo respeita o resíduo, resíduos iguais continuam iguais em todo passo. -/
theorem residuo_iterado {C R : Type*} (r : C → R) (T : C → C)
    (h : ∀ x y, r x = r y → r (T x) = r (T y)) :
    ∀ (k : ℕ) (x y : C), r x = r y → r (T^[k] x) = r (T^[k] y) := by
  intro k
  induction k with
  | zero =>
      intro x y hxy
      exact hxy
  | succ k ih =>
      intro x y hxy
      rw [Function.iterate_succ_apply', Function.iterate_succ_apply']
      exact h _ _ (ih x y hxy)

/-- O traço de resíduos de uma execução. -/
def traco {C R : Type*} (r : C → R) (T : C → C) (x : C) : ℕ → R :=
  fun k => r (T^[k] x)

/-- ★ MESMO TRAÇO: configurações de mesmo resíduo têm o mesmo traço inteiro. -/
theorem mesmo_traco {C R : Type*} (r : C → R) (T : C → C)
    (h : ∀ x y, r x = r y → r (T x) = r (T y)) {x y : C} (hxy : r x = r y) :
    traco r T x = traco r T y :=
  funext (fun k => residuo_iterado r T h k x y hxy)

/-- ★★ A MÁQUINA CONFINADA NÃO ACERTA AMBAS: qualquer leitura `F` do traço de
    resíduos (parada e saída incluídas) dá a mesma resposta nas duas execuções;
    se as respostas corretas são distintas, não acerta as duas. -/
theorem confinada_nao_acerta_ambas {C R O : Type*} (r : C → R) (T : C → C)
    (h : ∀ x y, r x = r y → r (T x) = r (T y))
    (F : (ℕ → R) → O) (resposta : C → O) {x y : C}
    (hxy : r x = r y) (hne : resposta x ≠ resposta y) :
    ¬ (F (traco r T x) = resposta x ∧ F (traco r T y) = resposta y) := by
  rintro ⟨hx, hy⟩
  apply hne
  rw [← hx, ← hy, mesmo_traco r T h hxy]

/-- ★ A RECÍPROCA: se dois resíduos iguais ficam distintos em algum passo, alguma
    transição rompeu a igualdade. -/
theorem o_rompimento_e_de_alguma_transicao {C R : Type*} (r : C → R) (T : C → C)
    {x y : C} (hxy : r x = r y) (hk : ∃ k : ℕ, r (T^[k] x) ≠ r (T^[k] y)) :
    ∃ a b : C, r a = r b ∧ r (T a) ≠ r (T b) := by
  by_contra hcon
  obtain ⟨k, hk⟩ := hk
  apply hk
  apply residuo_iterado r T _ k x y hxy
  intro a b hab
  by_contra hne
  exact hcon ⟨a, b, hab, hne⟩

/-! ## §2 A colisão no XOR -/

/-- O resíduo do XOR: a diagonal depois do `diagExpect`. -/
noncomputable def residuoXor (p : Bool × Bool) : Matrix (Fin 2) (Fin 2) ℂ :=
  diagExpect (rhoOut (transportedAngle p.1 p.2))

/-- ★ A COLISÃO: `(0,0)` e `(1,0)` têm o mesmo resíduo e bits opostos. -/
theorem colisao_xor :
    residuoXor (false, false) = residuoXor (true, false) ∧
      Bool.xor false false ≠ Bool.xor true false := by
  refine ⟨?_, by decide⟩
  unfold residuoXor
  rw [transportedAngle_eq, transportedAngle_eq]
  exact collapse_bits_collapse_together

/-- ★★ NO XOR, A MÁQUINA CONFINADA AO RESÍDUO NÃO ACERTA, POR MAIS PASSOS QUE DÊ. -/
theorem xor_confinada_nao_acerta (T : Bool × Bool → Bool × Bool)
    (h : ∀ x y, residuoXor x = residuoXor y → residuoXor (T x) = residuoXor (T y))
    (F : (ℕ → Matrix (Fin 2) (Fin 2) ℂ) → Bool) :
    ¬ (F (traco residuoXor T (false, false)) = Bool.xor false false ∧
       F (traco residuoXor T (true, false)) = Bool.xor true false) :=
  confinada_nao_acerta_ambas residuoXor T h F (fun p => Bool.xor p.1 p.2)
    colisao_xor.1 colisao_xor.2

/-! ## §3 O elo que falta para SAT (controle) -/

/-- ★ A FITA CRUA NÃO COLIDE: sob o resíduo da própria fita (`codificaSoFormula`),
    duas fórmulas de mesmo resíduo têm o mesmo veredito. O lema de confinamento não
    se aplica à máquina que vê a fita inteira; falta exibir outra projeção. -/
theorem a_fita_crua_nao_colide (f g : List (List (ℕ × Bool)))
    (h : codificaSoFormula f = codificaSoFormula g) : decideSAT f = decideSAT g := by
  rw [codificaSoFormula_injetiva h]

#print axioms residuo_iterado
#print axioms mesmo_traco
#print axioms confinada_nao_acerta_ambas
#print axioms o_rompimento_e_de_alguma_transicao
#print axioms colisao_xor
#print axioms xor_confinada_nao_acerta
#print axioms a_fita_crua_nao_colide

end TGLExt.OConfinamentoAoResiduo
