import TGLExt.Kimi.AAdicaoDePotenciaBinaria

set_option autoImplicit false

/-!
# A largura fixa do acumulador de potências binárias

Uma palavra de largura fixa é um subtipo de `List Bool`.  Assim, a operação de
adição e a dobra sobre os expoentes restantes carregam a invariável de largura
sem realocar a palavra.  Para expoentes limitados por `n`, a largura inicial
`n + exponents.length + 1` evita todo estouro, inclusive com expoentes repetidos.
-/

namespace TGLExt.Kimi.ALarguraDoAcumulador

open TGLExt.AAdicaoDePotenciaBinaria

/-- Uma palavra cuja largura é exatamente a largura alocada. -/
def AcumuladorFixo (largura : ℕ) := {w : List Bool // w.length = largura}

/-- Uma adição dentro do acumulador de largura fixa. -/
def adicionaNoAcumulador (largura e : ℕ) (a : AcumuladorFixo largura) :
    AcumuladorFixo largura :=
  ⟨adicionaPotenciaBinaria e a.val,
    (adicionaPotenciaBinaria_length e a.val).trans a.property⟩

/-- A dobra auxiliar mantém o mesmo acumulador de largura fixa em toda chamada. -/
def acumulaRestantes (largura : ℕ) :
    List ℕ → AcumuladorFixo largura → AcumuladorFixo largura
  | [], a => a
  | e :: restantes, a =>
      acumulaRestantes largura restantes (adicionaNoAcumulador largura e a)

/-- Todas as adições ainda a executar satisfazem a condição de não estouro. -/
def SemEstouroNosRestantes (largura : ℕ) :
    List ℕ → AcumuladorFixo largura → Prop
  | [], _ => True
  | e :: restantes, a =>
      SemEstouro e a.val ∧
        SemEstouroNosRestantes largura restantes (adicionaNoAcumulador largura e a)

/-- A largura alocada antes de qualquer adição. -/
def larguraDoAcumulador (n : ℕ) (exponents : List ℕ) : ℕ :=
  n + exponents.length + 1

/-- A palavra little-endian nula com a largura dada. -/
def palavraZero (largura : ℕ) : AcumuladorFixo largura :=
  ⟨List.replicate largura false, by simp⟩

/-- O estado inicial, já com espaço para todos os expoentes. -/
def acumuladorInicial (n : ℕ) (exponents : List ℕ) :
    AcumuladorFixo (larguraDoAcumulador n exponents) :=
  palavraZero (larguraDoAcumulador n exponents)

/-- O acumulador final preserva o tipo de largura fixa do estado inicial. -/
def acumulador (n : ℕ) (exponents : List ℕ) :
    AcumuladorFixo (larguraDoAcumulador n exponents) :=
  acumulaRestantes (larguraDoAcumulador n exponents) exponents
    (acumuladorInicial n exponents)

/-- A palavra final, pronta para ser usada por um laço de máquina posterior. -/
def acumulaPotencias (n : ℕ) (exponents : List ℕ) : List Bool :=
  (acumulador n exponents).val

/-- Não há falha de `SemEstouro` em nenhuma adição do laço completo. -/
def SemEstouroNoAcumulador (n : ℕ) (exponents : List ℕ) : Prop :=
  SemEstouroNosRestantes (larguraDoAcumulador n exponents) exponents
    (acumuladorInicial n exponents)

/-- Todos os bits de uma palavra inicial nula contribuem com zero. -/
theorem val_palavraZero (largura : ℕ) :
    ODecisorExaustivo.val (palavraZero largura).val = 0 := by
  change ODecisorExaustivo.val (List.replicate largura false) = 0
  induction largura with
  | zero => rfl
  | succ largura ih =>
      rw [List.replicate_succ]
      simp [ODecisorExaustivo.val, ih]

/-- Uma cota natural elementar, suficiente para cada etapa e para o resultado. -/
theorem nat_lt_two_pow_succ (m : ℕ) : m < 2 ^ (m + 1) := by
  induction m with
  | zero => decide
  | succ m ih =>
      simp only [pow_succ]
      have hpos : 0 < 2 ^ (m + 1) := by positivity
      omega

/-- Multiplicar por `2^n` preserva a folga de uma posição binária extra. -/
theorem mul_two_pow_lt (m n : ℕ) : m * 2 ^ n < 2 ^ (n + m + 1) := by
  calc
    m * 2 ^ n < 2 ^ (m + 1) * 2 ^ n :=
      Nat.mul_lt_mul_of_pos_right (nat_lt_two_pow_succ m) (by positivity)
    _ = 2 ^ (n + m + 1) := by
      rw [← pow_add]
      congr 1
      omega

/--
Invariante da dobra restante.  Depois de `r` adições já realizadas, o valor atual
é no máximo `r * 2^n`.  Cada chamada consome um expoente e aumenta `r` de um,
sem alterar a largura do subtipo.
-/
theorem acumulaRestantes_correto (n largura r : ℕ) (restantes : List ℕ)
    (a : AcumuladorFixo largura)
    (hlargura : largura = n + r + restantes.length + 1)
    (hcota : ODecisorExaustivo.val a.val ≤ r * 2 ^ n)
    (hexpoentes : ∀ e ∈ restantes, e ≤ n) :
    SemEstouroNosRestantes largura restantes a ∧
      ODecisorExaustivo.val (acumulaRestantes largura restantes a).val =
        ODecisorExaustivo.val a.val + (restantes.map fun e => 2 ^ e).sum ∧
      ODecisorExaustivo.val (acumulaRestantes largura restantes a).val ≤
        (r + restantes.length) * 2 ^ n := by
  induction restantes generalizing r a with
  | nil =>
      refine ⟨?_, ?_, ?_⟩
      · exact True.intro
      · simp [acumulaRestantes]
      · simpa [acumulaRestantes] using hcota
  | cons e restantes ih =>
      have he : e ≤ n := hexpoentes e (by simp)
      have hrestantes : ∀ x ∈ restantes, x ≤ n := by
        intro x hx
        exact hexpoentes x (by simp [hx])
      have hpotencia : 2 ^ e ≤ 2 ^ n := Nat.pow_le_pow_right (by omega) he
      have hproximo : ODecisorExaustivo.val a.val + 2 ^ e ≤ (r + 1) * 2 ^ n := by
        calc
          ODecisorExaustivo.val a.val + 2 ^ e ≤ r * 2 ^ n + 2 ^ n :=
            Nat.add_le_add hcota hpotencia
          _ = (r + 1) * 2 ^ n := by simp [Nat.add_mul]
      have hsem : SemEstouro e a.val := by
        unfold SemEstouro
        rw [a.property]
        calc
          ODecisorExaustivo.val a.val + 2 ^ e ≤ (r + 1) * 2 ^ n := hproximo
          _ < 2 ^ (n + (r + 1) + 1) := mul_two_pow_lt (r + 1) n
          _ ≤ 2 ^ largura := by
            apply Nat.pow_le_pow_right (by omega)
            simp only [List.length_cons] at hlargura
            omega
      have hnovo_valor :
          ODecisorExaustivo.val (adicionaNoAcumulador largura e a).val =
            ODecisorExaustivo.val a.val + 2 ^ e :=
        val_adicionaPotenciaBinaria e a.val hsem
      have hnova_cota :
          ODecisorExaustivo.val (adicionaNoAcumulador largura e a).val ≤
            (r + 1) * 2 ^ n := by
        rw [hnovo_valor]
        exact hproximo
      have hproxima_largura : largura = n + (r + 1) + restantes.length + 1 := by
        simp only [List.length_cons] at hlargura
        omega
      have hih := ih (r + 1) (adicionaNoAcumulador largura e a)
        hproxima_largura hnova_cota hrestantes
      refine ⟨?_, ?_, ?_⟩
      · exact ⟨hsem, hih.1⟩
      · change ODecisorExaustivo.val
          (acumulaRestantes largura restantes (adicionaNoAcumulador largura e a)).val = _
        simp only [List.map_cons, List.sum_cons]
        rw [hih.2.1, hnovo_valor, Nat.add_assoc]
      · change ODecisorExaustivo.val
          (acumulaRestantes largura restantes (adicionaNoAcumulador largura e a)).val ≤ _
        simp only [List.length_cons]
        rw [show r + (restantes.length + 1) = r + 1 + restantes.length by omega]
        exact hih.2.2

/-- A palavra final tem exatamente a largura alocada no início. -/
theorem acumulaPotencias_largura (n : ℕ) (exponents : List ℕ) :
    (acumulaPotencias n exponents).length = n + exponents.length + 1 := by
  exact (acumulador n exponents).property

/-- Nenhuma das adições, inclusive as intermediárias, falha a condição `SemEstouro`. -/
theorem acumulaPotencias_sem_estouro (n : ℕ) (exponents : List ℕ)
    (hexpoentes : ∀ e ∈ exponents, e ≤ n) : SemEstouroNoAcumulador n exponents := by
  have hzero : ODecisorExaustivo.val (acumuladorInicial n exponents).val ≤ 0 * 2 ^ n := by
    simp [acumuladorInicial, val_palavraZero]
  exact (acumulaRestantes_correto n (larguraDoAcumulador n exponents) 0 exponents
    (acumuladorInicial n exponents) (by simp [larguraDoAcumulador]) hzero hexpoentes).1

/--
Correção completa: a soma exata não é reduzida módulo uma potência de dois e
permanece estritamente abaixo da capacidade da palavra alocada.
-/
theorem acumulaPotencias_correto (n : ℕ) (exponents : List ℕ)
    (hexpoentes : ∀ e ∈ exponents, e ≤ n) :
    ODecisorExaustivo.val (acumulaPotencias n exponents) =
        (exponents.map fun e => 2 ^ e).sum ∧
      ODecisorExaustivo.val (acumulaPotencias n exponents) <
        2 ^ (n + exponents.length + 1) := by
  have hzero : ODecisorExaustivo.val (acumuladorInicial n exponents).val ≤ 0 * 2 ^ n := by
    simp [acumuladorInicial, val_palavraZero]
  have h := acumulaRestantes_correto n (larguraDoAcumulador n exponents) 0 exponents
    (acumuladorInicial n exponents) (by simp [larguraDoAcumulador]) hzero hexpoentes
  have hvalor : ODecisorExaustivo.val (acumulaPotencias n exponents) =
      (exponents.map fun e => 2 ^ e).sum := by
    simpa [acumulaPotencias, acumulador, acumuladorInicial, val_palavraZero] using h.2.1
  refine ⟨hvalor, ?_⟩
  have hcota : ODecisorExaustivo.val (acumulaPotencias n exponents) ≤
      exponents.length * 2 ^ n := by
    simpa [acumulaPotencias, acumulador] using h.2.2
  exact hcota.trans_lt (mul_two_pow_lt exponents.length n)

/-- Lista vazia: a largura ainda inclui a posição extra e a palavra permanece nula. -/
example : acumulaPotencias 2 [] = [false, false, false] := by decide

/-- Repetições contam individualmente na soma exata. -/
example : ODecisorExaustivo.val (acumulaPotencias 2 [0, 0, 2, 2]) = 10 := by decide

/-- A última adição atravessa uma cadeia de carries sem perder a largura. -/
example : acumulaPotencias 0 [0, 0, 0, 0] =
    [false, false, true, false, false] := by decide

/-- Oito expoentes máximos atingem a cota `r * 2^n` sem qualquer estouro. -/
example : ODecisorExaustivo.val (acumulaPotencias 2 (List.replicate 8 2)) =
    8 * 2 ^ 2 := by decide
example : (acumulaPotencias 2 (List.replicate 8 2)).length = 11 := by decide

#print axioms acumulaPotencias_largura
#print axioms acumulaPotencias_sem_estouro
#print axioms acumulaPotencias_correto

end TGLExt.Kimi.ALarguraDoAcumulador
