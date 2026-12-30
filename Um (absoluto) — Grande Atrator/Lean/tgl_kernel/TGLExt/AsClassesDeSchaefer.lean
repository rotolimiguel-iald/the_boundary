import TGLExt.HornNaFita

set_option autoImplicit false

/-!
# As classes de Schaefer na fita: o espelho das polaridades, as fórmulas válidas e a parede

Horn está na máquina padrão (`TGLExt.HornNaFita`): uma TM2 polinomial escreve o bit SAT certo em
toda fórmula de Horn, e uma só TM2 decide as setas, o pombo canônico e Horn. Este módulo leva a
mesma máquina a Horn dual, às fórmulas 1-válidas e às 0-válidas, e prova a parede fora das seis
classes de Schaefer. As classes são lidas na forma da cláusula, com os lados contados com
repetição: `x ∨ x ∨ ¬y` tem dois lados positivos e não entra em `EHorn`.

## As máquinas letra a letra

Um corpo de laço (`LoopBody`) troca cada símbolo da fita por uma palavra fixa; a TM2 do laço é
polinomial (`boundedLoop_computableInPolyTime`). Se o corpo leva cada lado `p` à fita de uma lista
de lados `l p` e fixa os três terminadores, a fita da fórmula vai à fita de `f.map (flatMap l)`:

* `a_fita_pelo_corpo`, `aMaquinaDoCorpo`: a TM2 polinomial de `f ↦ f.map (List.flatMap l)`.
* ★ `oEspelhoNaFita`: o espelho das polaridades, `espelha f` (todo lado troca de sinal), é uma TM2
  polinomial de um passo por símbolo; `decideSAT_espelha`: o espelho não muda o bit SAT.
* ★ `aSubidaNaFita`: a subida das letras, `desloca k f` (toda letra sobe `k` casas), é uma TM2
  polinomial; ela abre `k` letras novas.
* `aCompressaoNaFita`: cada lado positivo vira `x₀`, cada lado negativo some.

## As classes

* `EHornDual`: toda cláusula tem no máximo um lado negativo. `eHornDual_iff`: é Horn no espelho.
* `UmValida`: toda cláusula tem um lado positivo; `ZeroValida`: toda cláusula tem um lado negativo.
  As duas têm Nome sem busca (`umValida_tem_nome`, `zeroValida_tem_nome`).
* `ClausulaAfim`, `EAfim`: a classe afim de Schaefer lida em cláusulas (cláusula tautológica, ou
  com todos os lados iguais).

## Teoremas positivos, sem hipótese

* `decideNaFitaEm_pela_reducao`: toda classe decidida na fita, puxada por uma TM2 polinomial que
  preserva o bit SAT, continua decidida.
* `a_soma_pelo_corte`: duas classes decididas, uma delas reconhecida na fita, somam numa só TM2.
* ★ `horn_dual_na_maquina_padrao`: Horn dual é decidido na fita (Horn no espelho).
* ★ `as_validas_na_fita`: as 1-válidas e as 0-válidas são reconhecidas por TM2 polinomiais e somam
  a toda classe decidida.
* ★★ `as_classes_de_schaefer_e_o_pombo_numa_so_maquina`: uma só TM2 polinomial, recebendo só a
  fórmula, escreve o bit SAT certo em toda fórmula das setas (2-SAT), de Horn, de Horn dual,
  1-válida, 0-válida ou do pombo canônico.
* `o_espelho_acrescenta`: há fórmula de Horn dual que não é de nenhuma das outras classes.

## A parede

* `fugaDeSchaefer`: as letras sobem quatro casas e quatro cláusulas vão à frente: a tautologia
  `x₀ ∨ x₁ ∨ ¬x₀ ∨ ¬x₁ ∨ ¬x₁`, as unidades `x₀` e `¬x₁`, e `x₂ ∨ x₃`. É uma TM2 polinomial e
  preserva o bit SAT (`decideSAT_fugaDeSchaefer`).
* `a_fuga_escapa_de_schaefer`: nenhuma fórmula fugida é das seis classes de Schaefer (afim
  incluída) nem do pombo canônico.
* ★★ `fora_de_schaefer_e_do_pombo_e_a_fronteira`: decidir na fita fora das seis classes de Schaefer
  e do pombo é exatamente `AFronteira`.
* ★ `o_resto_de_schaefer_e_a_fronteira`: decidir o complemento é `AFronteira`.

Estatuto: cinco das seis classes (setas, Horn, Horn dual, 1-válida e 0-válida) e o pombo canônico
são decididos na fita por uma só máquina; a classe afim entra só na parede, e este módulo não a
decide na fita. A fuga de quatro cláusulas sobre letras novas leva toda fórmula para fora das
seis classes e do pombo sem mudar o bit SAT; por isso decidir fora delas é `AFronteira`, e a soma
destas classes não move a fronteira. A cláusula tautológica da fuga sai de setas, de Horn e de
Horn dual pela forma (cinco lados, dois positivos, três negativos), não pelo sentido: como
relação, ela é a relação inteira. A dicotomia [KNOWN: Schaefer, 1978] é sobre linguagens de
relações, com as classes lidas pelo sentido: fora das seis, a linguagem é NP-completa. Este
módulo não prova a dicotomia; prova as máquinas e a parede das classes lidas pela forma. Não é
cota inferior de SAT; não prova nem refuta `AFronteira`: [OPEN].
Sem sorry, sem axiom.
-/

namespace TGLExt.AsClassesDeSchaefer

open Turing
open CLRS.Chapter34.Turing.PolyBuilder
open TGLExt.PonteCookLevin TGLExt.APonteAoTM2 TGLExt.AFronteiraNaLinguaClassica
open TGLExt.OLacoDoPomboDadoOPasso
open TGLExt.OAtalhoDoPomboNaoMoveAFronteira TGLExt.OAtalhoNaFita
open TGLExt.ABaseDeHorn

/-! ## 1. Ferramentas gerais -/

/-- O bit SAT só depende de quem tem Nome. -/
theorem decideSAT_congr {f g : FormulaCrua} (h : SATcru g ↔ SATcru f) :
    decideSAT g = decideSAT f := by
  cases hg : decideSAT g <;> cases hf : decideSAT f
  · rfl
  · have h1 := (decideSAT_eq_true_iff g).mpr (h.mpr ((decideSAT_eq_true_iff f).mp hf))
    rw [hg] at h1
    exact Bool.noConfusion h1
  · have h1 := (decideSAT_eq_true_iff f).mpr (h.mp ((decideSAT_eq_true_iff g).mp hg))
    rw [hf] at h1
    exact Bool.noConfusion h1
  · rfl

/-- ★ A classe puxada por uma redução: se uma TM2 polinomial `ρ` não muda o bit SAT, toda classe
    decidida na fita, puxada por `ρ`, continua decidida na fita. -/
theorem decideNaFitaEm_pela_reducao {S : FormulaCrua → Prop} {ρ : FormulaCrua → FormulaCrua}
    (P : TM2ComputableInPolyTime codificaSoFormula codificaSoFormula ρ)
    (hsat : ∀ f, decideSAT (ρ f) = decideSAT f) (hS : DecideNaFitaEm S) :
    DecideNaFitaEm (fun f => S (ρ f)) := by
  obtain ⟨d, ⟨D⟩, hd⟩ := hS
  obtain ⟨C⟩ := TM2Comp.TM2ComputableInPolyTime.comp_scratch P D
  exact ⟨d ∘ ρ, ⟨C⟩, fun f hf => (hd (ρ f) hf).trans (hsat f)⟩

/-- O bit de uma TM2, lido depois de uma redução de TM2, ainda tem TM2 polinomial. -/
theorem o_bit_pela_reducao {r : FormulaCrua → Bool} {ρ : FormulaCrua → FormulaCrua}
    (P : TM2ComputableInPolyTime codificaSoFormula codificaSoFormula ρ)
    (R : TM2ComputableInPolyTime codificaSoFormula codificaSaida r) :
    Nonempty (TM2ComputableInPolyTime codificaSoFormula codificaSaida (fun f => r (ρ f))) := by
  obtain ⟨C⟩ := TM2Comp.TM2ComputableInPolyTime.comp_scratch P R
  exact ⟨C⟩

/-- ★ A soma pelo corte: se `r` reconhece `T` na fita, `T` e `S` são decididas na fita, então uma
    só TM2 decide `S ∨ T`. -/
theorem a_soma_pelo_corte {S T : FormulaCrua → Prop} {r : FormulaCrua → Bool}
    (R : TM2ComputableInPolyTime codificaSoFormula codificaSaida r)
    (hr : ∀ f, r f = true ↔ T f) (hT : DecideNaFitaEm T) (hS : DecideNaFitaEm S) :
    DecideNaFitaEm (fun f => S f ∨ T f) := by
  obtain ⟨d₁, ⟨D₁⟩, h₁⟩ := hT
  obtain ⟨d₂, ⟨D₂⟩, h₂⟩ := hS
  obtain ⟨E⟩ := o_corte_na_fita R D₁ D₂
  refine ⟨escolhePeloCorte r d₁ d₂, ⟨E⟩, fun f hf => ?_⟩
  unfold escolhePeloCorte
  by_cases hrf : r f = true
  · rw [if_pos hrf]
    exact h₁ f ((hr f).mp hrf)
  · rw [if_neg hrf]
    rcases hf with h | h
    · exact h₂ f h
    · exact absurd ((hr f).mpr h) hrf

/-! ## 2. A máquina letra a letra -/

/-- Uma lista de ticks passa por um corpo que fixa o tick. -/
theorem ticks_pelo_corpo (e : LoopBody Simbolo Simbolo) (he : e.emit Simbolo.tick = [Simbolo.tick])
    (i : ℕ) : (List.replicate i Simbolo.tick).flatMap e.emit = List.replicate i Simbolo.tick := by
  induction i with
  | zero => rfl
  | succ n ih =>
    rw [List.replicate_succ, List.flatMap_cons, he, ih, List.cons_append, List.nil_append]

/-- ★ A fita pelo corpo: se o corpo leva cada lado `p` à fita da lista `l p` e fixa os três
    terminadores, a fita da fórmula vai à fita de `f.map (List.flatMap l)`. -/
theorem a_fita_pelo_corpo (e : LoopBody Simbolo Simbolo) (l : ℕ × Bool → List (ℕ × Bool))
    (hl : ∀ p, (codificaLiteral p).flatMap e.emit = (l p).flatMap codificaLiteral)
    (hC : e.emit Simbolo.fimC = [Simbolo.fimC]) (hF : e.emit Simbolo.fimF = [Simbolo.fimF])
    (hS : e.emit Simbolo.sep = [Simbolo.sep]) (f : FormulaCrua) :
    (codificaSoFormula f).flatMap e.emit = codificaSoFormula (f.map (List.flatMap l)) := by
  have hcorpo : ∀ C : List (ℕ × Bool),
      (C.flatMap codificaLiteral).flatMap e.emit = (C.flatMap l).flatMap codificaLiteral := by
    intro C
    induction C with
    | nil => rfl
    | cons p C ih =>
      simp only [List.flatMap_cons, List.flatMap_append]
      rw [hl, ih]
  have hclausula : ∀ C : List (ℕ × Bool),
      (codificaClausula C).flatMap e.emit = codificaClausula (C.flatMap l) := by
    intro C
    simp only [codificaClausula, List.flatMap_append]
    rw [hcorpo]
    simp [hC]
  have hformula : ∀ g : FormulaCrua,
      (g.flatMap codificaClausula).flatMap e.emit =
        (g.map (List.flatMap l)).flatMap codificaClausula := by
    intro g
    induction g with
    | nil => rfl
    | cons C g ih =>
      simp only [List.flatMap_cons, List.flatMap_append, List.map_cons]
      rw [hclausula, ih]
  rw [fita_da_formula, fita_da_formula, List.flatMap_append, hformula]
  simp [hF, hS]

/-- ★ A TM2 do corpo: dado um corpo como em `a_fita_pelo_corpo`, `f ↦ f.map (List.flatMap l)` tem
    TM2 polinomial com a fita da fórmula nas duas pontas. -/
noncomputable def aMaquinaDoCorpo (e : LoopBody Simbolo Simbolo) (l : ℕ × Bool → List (ℕ × Bool))
    (hl : ∀ p, (codificaLiteral p).flatMap e.emit = (l p).flatMap codificaLiteral)
    (hC : e.emit Simbolo.fimC = [Simbolo.fimC]) (hF : e.emit Simbolo.fimF = [Simbolo.fimF])
    (hS : e.emit Simbolo.sep = [Simbolo.sep]) :
    TM2ComputableInPolyTime codificaSoFormula codificaSoFormula
      (fun f : FormulaCrua => f.map (List.flatMap l)) :=
  trocaSaida (trocaEntrada (boundedLoop_computableInPolyTime e) codificaSoFormula)
    (fun f => a_fita_pelo_corpo e l hl hC hF hS f)

/-- Levar cada lado a uma lista de um só lado é o `map`. -/
theorem flatMap_um_lado (g : ℕ × Bool → ℕ × Bool) (C : List (ℕ × Bool)) :
    C.flatMap (fun p => [g p]) = C.map g := by
  induction C with
  | nil => rfl
  | cons p C ih => rw [List.flatMap_cons, ih, List.map_cons, List.cons_append, List.nil_append]

/-- A mesma igualdade entre funções. -/
theorem flatMap_um_lado' (g : ℕ × Bool → ℕ × Bool) :
    (List.flatMap fun p => [g p]) = List.map g :=
  funext (flatMap_um_lado g)

/-! ## 3. O espelho das polaridades -/

/-- [DEF] O espelho de um lado: a mesma letra com o sinal trocado. -/
def espelhaLado (p : ℕ × Bool) : ℕ × Bool := (p.1, !p.2)

/-- [DEF] O espelho da fórmula: todo lado troca de sinal. -/
def espelha (f : FormulaCrua) : FormulaCrua := f.map (List.map espelhaLado)

/-- ★ O espelho não muda quem tem Nome: a leitura espelhada `i ↦ ¬x i`. -/
theorem satcru_espelha (f : FormulaCrua) : SATcru (espelha f) ↔ SATcru f := by
  unfold SATcru espelha
  constructor
  · rintro ⟨x, hx⟩
    refine ⟨fun i => !x i, fun C hC => ?_⟩
    obtain ⟨p, hp, hxp⟩ := hx (C.map espelhaLado) (List.mem_map.mpr ⟨C, hC, rfl⟩)
    obtain ⟨q, hq, rfl⟩ := List.mem_map.mp hp
    refine ⟨q, hq, ?_⟩
    simp only [espelhaLado] at hxp
    simp [hxp]
  · rintro ⟨x, hx⟩
    refine ⟨fun i => !x i, fun D hD => ?_⟩
    obtain ⟨C, hC, rfl⟩ := List.mem_map.mp hD
    obtain ⟨q, hq, hxq⟩ := hx C hC
    refine ⟨espelhaLado q, List.mem_map.mpr ⟨q, hq, rfl⟩, ?_⟩
    simp [espelhaLado, hxq]

/-- O espelho não muda o bit SAT. -/
theorem decideSAT_espelha (f : FormulaCrua) : decideSAT (espelha f) = decideSAT f :=
  decideSAT_congr (satcru_espelha f)

/-- [DEF] O espelho de um símbolo: `litT ↔ litF`; os outros símbolos ficam. -/
def espelhaSimbolo : Simbolo → Simbolo
  | .litT => .litF
  | .litF => .litT
  | s => s

/-- [DEF] O corpo do espelho: um símbolo por símbolo. -/
def corpoDoEspelho : LoopBody Simbolo Simbolo where
  emit s := [espelhaSimbolo s]
  cost _ := 1
  emit_length_le_cost _ := by simp

/-- Na fita, o espelho de um lado é trocar a cabeça. -/
theorem lado_no_espelho (p : ℕ × Bool) :
    (codificaLiteral p).flatMap corpoDoEspelho.emit =
      [espelhaLado p].flatMap codificaLiteral := by
  rcases p with ⟨i, b⟩
  have ht := ticks_pelo_corpo corpoDoEspelho rfl i
  have hT : corpoDoEspelho.emit Simbolo.litT = [Simbolo.litF] := rfl
  have hF : corpoDoEspelho.emit Simbolo.litF = [Simbolo.litT] := rfl
  cases b <;> simp [codificaLiteral, espelhaLado, ht, hT, hF]

/-- ★ O ESPELHO NA FITA: `espelha` tem TM2 polinomial, um símbolo por símbolo. -/
noncomputable def oEspelhoNaFita :
    TM2ComputableInPolyTime codificaSoFormula codificaSoFormula espelha :=
  trocaSaida (aMaquinaDoCorpo corpoDoEspelho (fun p => [espelhaLado p]) lado_no_espelho rfl rfl rfl)
    (fun f => by simp only [espelha, flatMap_um_lado'])

/-! ## 4. A subida das letras -/

/-- [DEF] A subida de um lado: a letra sobe `k` casas, o sinal fica. -/
def subida (k : ℕ) (p : ℕ × Bool) : ℕ × Bool := (k + p.1, p.2)

/-- [DEF] A subida da fórmula: toda letra sobe `k` casas; as letras `0, …, k − 1` ficam novas. -/
def desloca (k : ℕ) (f : FormulaCrua) : FormulaCrua := f.map (List.map (subida k))

/-- [DEF] O corpo da subida: depois de cada cabeça de lado, `k` ticks a mais. -/
def corpoDaSubida (k : ℕ) : LoopBody Simbolo Simbolo where
  emit
    | .litT => .litT :: List.replicate k .tick
    | .litF => .litF :: List.replicate k .tick
    | s => [s]
  cost _ := k + 1
  emit_length_le_cost s := by cases s <;> simp

/-- Na fita, a subida de um lado: a cabeça e mais `k` ticks. -/
theorem lado_na_subida (k : ℕ) (p : ℕ × Bool) :
    (codificaLiteral p).flatMap (corpoDaSubida k).emit =
      [subida k p].flatMap codificaLiteral := by
  rcases p with ⟨i, b⟩
  have ht := ticks_pelo_corpo (corpoDaSubida k) rfl i
  have hT : (corpoDaSubida k).emit Simbolo.litT = Simbolo.litT :: List.replicate k Simbolo.tick :=
    rfl
  have hF : (corpoDaSubida k).emit Simbolo.litF = Simbolo.litF :: List.replicate k Simbolo.tick :=
    rfl
  cases b <;> simp [codificaLiteral, subida, ht, hT, hF]

/-- ★ A SUBIDA NA FITA: `desloca k` tem TM2 polinomial. -/
noncomputable def aSubidaNaFita (k : ℕ) :
    TM2ComputableInPolyTime codificaSoFormula codificaSoFormula (desloca k) :=
  trocaSaida (aMaquinaDoCorpo (corpoDaSubida k) (fun p => [subida k p]) (lado_na_subida k)
      rfl rfl rfl)
    (fun f => by simp only [desloca, flatMap_um_lado'])

/-! ## 5. Horn dual -/

/-- [DEF] Os lados negativos de uma cláusula, com repetição. -/
def negativos (C : List (ℕ × Bool)) : List (ℕ × Bool) := C.filter (fun p => !p.2)

/-- [DEF] Horn dual: toda cláusula tem no máximo um lado negativo. -/
def EHornDual (f : FormulaCrua) : Prop := ∀ C ∈ f, (negativos C).length ≤ 1

/-- No espelho, os positivos contam os negativos. -/
theorem positivos_do_espelho (C : List (ℕ × Bool)) :
    (positivos (C.map espelhaLado)).length = (negativos C).length := by
  induction C with
  | nil => rfl
  | cons p C ih =>
    rcases p with ⟨i, b⟩
    cases b <;> simp_all [positivos, negativos, espelhaLado]

/-- Horn dual é Horn no espelho. -/
theorem eHornDual_iff (f : FormulaCrua) : EHornDual f ↔ EHorn (espelha f) := by
  unfold EHornDual EHorn espelha
  constructor
  · intro h D hD
    obtain ⟨C, hC, rfl⟩ := List.mem_map.mp hD
    rw [positivos_do_espelho]
    exact h C hC
  · intro h C hC
    rw [← positivos_do_espelho]
    exact h _ (List.mem_map.mpr ⟨C, hC, rfl⟩)

/-- [DEF] O bit de Horn dual: o bit de Horn no espelho. -/
def eHornDualBit (f : FormulaCrua) : Bool := eHornBit (espelha f)

theorem eHornDualBit_eq_true (f : FormulaCrua) : eHornDualBit f = true ↔ EHornDual f :=
  (eHornBit_eq_true (espelha f)).trans (eHornDual_iff f).symm

/-- O bit de Horn dual tem TM2 polinomial: o espelho e a passada da classe de Horn. -/
theorem o_bit_de_horn_dual_tem_maquina :
    Nonempty (TM2ComputableInPolyTime codificaSoFormula codificaSaida eHornDualBit) := by
  obtain ⟨R⟩ := TGLExt.APassadaDaClasse.a_passada_da_classe
  exact o_bit_pela_reducao (r := eHornBit) (ρ := espelha) oEspelhoNaFita R

/-- ★ HORN DUAL NA MÁQUINA PADRÃO: uma TM2 polinomial, recebendo só a fórmula, escreve o bit SAT
    certo em toda fórmula de Horn dual (Horn no espelho). -/
theorem horn_dual_na_maquina_padrao : DecideNaFitaEm EHornDual :=
  DecideNaFitaEm.mono (fun f hf => (eHornDual_iff f).mp hf)
    (decideNaFitaEm_pela_reducao oEspelhoNaFita decideSAT_espelha
      TGLExt.HornNaFita.horn_na_maquina_padrao)

/-! ## 6. As fórmulas válidas -/

/-- [DEF] 1-válida: toda cláusula tem um lado positivo. -/
def UmValida (f : FormulaCrua) : Prop := ∀ C ∈ f, positivos C ≠ []

/-- [DEF] 0-válida: toda cláusula tem um lado negativo. -/
def ZeroValida (f : FormulaCrua) : Prop := ∀ C ∈ f, negativos C ≠ []

/-- A 1-válida tem Nome: a leitura em que toda letra é verdadeira. -/
theorem umValida_tem_nome {f : FormulaCrua} (h : UmValida f) : SATcru f := by
  refine ⟨fun _ => true, fun C hC => ?_⟩
  obtain ⟨p, hp⟩ := List.exists_mem_of_ne_nil _ (h C hC)
  obtain ⟨hpC, hp2⟩ := List.mem_filter.mp hp
  exact ⟨p, hpC, by simpa using hp2.symm⟩

/-- No espelho, a 0-válida é 1-válida. -/
theorem zeroValida_iff (f : FormulaCrua) : ZeroValida f ↔ UmValida (espelha f) := by
  have hlen : ∀ C : List (ℕ × Bool), positivos (C.map espelhaLado) = [] ↔ negativos C = [] := by
    intro C
    rw [← List.length_eq_zero_iff, ← List.length_eq_zero_iff, positivos_do_espelho]
  unfold ZeroValida UmValida espelha
  constructor
  · intro h D hD
    obtain ⟨C, hC, rfl⟩ := List.mem_map.mp hD
    exact fun h0 => h C hC ((hlen C).mp h0)
  · intro h C hC h0
    exact h _ (List.mem_map.mpr ⟨C, hC, rfl⟩) ((hlen C).mpr h0)

/-- A 0-válida tem Nome: a leitura em que toda letra é falsa. -/
theorem zeroValida_tem_nome {f : FormulaCrua} (h : ZeroValida f) : SATcru f :=
  (satcru_espelha f).mp (umValida_tem_nome ((zeroValida_iff f).mp h))

/-- [DEF] A compressão de um lado: o positivo vira `x₀`, o negativo some. -/
def ladoComprimido (p : ℕ × Bool) : List (ℕ × Bool) := if p.2 then [(0, true)] else []

/-- [DEF] A compressão da fórmula. -/
def comprime (f : FormulaCrua) : FormulaCrua := f.map (List.flatMap ladoComprimido)

/-- [DEF] O corpo da compressão: `litT` fica, `litF` e os ticks somem. -/
def corpoDaCompressao : LoopBody Simbolo Simbolo where
  emit
    | .litF => []
    | .tick => []
    | s => [s]
  cost _ := 1
  emit_length_le_cost s := by cases s <;> simp

/-- Na fita, a compressão de um lado. -/
theorem lado_na_compressao (p : ℕ × Bool) :
    (codificaLiteral p).flatMap corpoDaCompressao.emit =
      (ladoComprimido p).flatMap codificaLiteral := by
  rcases p with ⟨i, b⟩
  have ht : (List.replicate i Simbolo.tick).flatMap corpoDaCompressao.emit = [] := by
    induction i with
    | zero => rfl
    | succ n ih => rw [List.replicate_succ, List.flatMap_cons, ih]; rfl
  have hT : corpoDaCompressao.emit Simbolo.litT = [Simbolo.litT] := rfl
  have hF : corpoDaCompressao.emit Simbolo.litF = [] := rfl
  cases b <;> simp [codificaLiteral, ladoComprimido, ht, hT, hF]

/-- A compressão na fita. -/
noncomputable def aCompressaoNaFita :
    TM2ComputableInPolyTime codificaSoFormula codificaSoFormula comprime :=
  aMaquinaDoCorpo corpoDaCompressao ladoComprimido lado_na_compressao rfl rfl rfl

/-- A cláusula comprimida é vazia exatamente quando a cláusula não tem positivo. -/
theorem comprimida_vazia_iff (C : List (ℕ × Bool)) :
    C.flatMap ladoComprimido = [] ↔ positivos C = [] := by
  induction C with
  | nil => simp [positivos]
  | cons p C ih =>
    rcases p with ⟨i, b⟩
    cases b
    · simp only [List.flatMap_cons, ladoComprimido, positivos, List.filter_cons] at ih ⊢
      simpa using ih
    · simp [ladoComprimido, positivos]

/-- [DEF] O bit da 1-válida: nenhuma cláusula comprimida é vazia. -/
def umValidaBit (f : FormulaCrua) : Bool := !(temVazia (comprime f))

theorem umValidaBit_eq_true (f : FormulaCrua) : umValidaBit f = true ↔ UmValida f := by
  unfold umValidaBit temVazia comprime UmValida
  simp only [Bool.not_eq_true', List.any_eq_false, List.mem_map, List.isEmpty_iff]
  constructor
  · intro h C hC h0
    exact h _ ⟨C, hC, rfl⟩ ((comprimida_vazia_iff C).mpr h0)
  · rintro h D ⟨C, hC, rfl⟩ h0
    exact h C hC ((comprimida_vazia_iff C).mp h0)

/-- [DEF] O bit da 0-válida: o bit da 1-válida no espelho. -/
def zeroValidaBit (f : FormulaCrua) : Bool := umValidaBit (espelha f)

theorem zeroValidaBit_eq_true (f : FormulaCrua) : zeroValidaBit f = true ↔ ZeroValida f :=
  (umValidaBit_eq_true (espelha f)).trans (zeroValida_iff f).symm

/-- O bit da 1-válida tem TM2 polinomial: a compressão e a passada da cláusula vazia. -/
theorem o_bit_da_umValida_tem_maquina :
    Nonempty (TM2ComputableInPolyTime codificaSoFormula codificaSaida umValidaBit) := by
  obtain ⟨V⟩ := TGLExt.APassadaDaVazia.a_passada_da_vazia
  exact o_bit_pela_reducao (r := fun g => !(temVazia g)) (ρ := comprime) aCompressaoNaFita V

/-- O bit da 0-válida tem TM2 polinomial. -/
theorem o_bit_da_zeroValida_tem_maquina :
    Nonempty (TM2ComputableInPolyTime codificaSoFormula codificaSaida zeroValidaBit) := by
  obtain ⟨R⟩ := o_bit_da_umValida_tem_maquina
  exact o_bit_pela_reducao (r := umValidaBit) (ρ := espelha) oEspelhoNaFita R

/-- ★ AS VÁLIDAS NA FITA: as 1-válidas e as 0-válidas somam a toda classe decidida na fita. -/
theorem as_validas_na_fita {S : FormulaCrua → Prop} (hS : DecideNaFitaEm S) :
    DecideNaFitaEm (fun f => S f ∨ UmValida f ∨ ZeroValida f) := by
  obtain ⟨R₁⟩ := o_bit_da_umValida_tem_maquina
  obtain ⟨R₀⟩ := o_bit_da_zeroValida_tem_maquina
  have h1 := toda_familia_reconhecivel_soma (b := true) R₁
    (fun f hf => (decideSAT_eq_true_iff f).mpr (umValida_tem_nome ((umValidaBit_eq_true f).mp hf)))
    hS
  have h0 := toda_familia_reconhecivel_soma (b := true) R₀
    (fun f hf => (decideSAT_eq_true_iff f).mpr
      (zeroValida_tem_nome ((zeroValidaBit_eq_true f).mp hf))) h1
  refine DecideNaFitaEm.mono (fun f hf => ?_) h0
  rcases hf with h | h | h
  · exact Or.inl (Or.inl h)
  · exact Or.inl (Or.inr ((umValidaBit_eq_true f).mpr h))
  · exact Or.inr ((zeroValidaBit_eq_true f).mpr h)

/-! ## 7. Uma só máquina -/

/-- [DEF] As cinco classes de Schaefer decididas aqui: setas (2-SAT), Horn, Horn dual, 1-válida,
    0-válida. -/
def CincoClassesDeSchaefer (f : FormulaCrua) : Prop :=
  AsSetas f ∨ EHorn f ∨ EHornDual f ∨ UmValida f ∨ ZeroValida f

/-- ★★ AS CLASSES DE SCHAEFER E O POMBO NUMA SÓ MÁQUINA: uma só TM2 polinomial, recebendo só a
    fórmula, escreve o bit SAT certo em toda fórmula das setas, de Horn, de Horn dual, 1-válida,
    0-válida ou do pombo canônico. -/
theorem as_classes_de_schaefer_e_o_pombo_numa_so_maquina :
    DecideNaFitaEm (fun f => CincoClassesDeSchaefer f ∨ OPombo f) := by
  obtain ⟨R⟩ := o_bit_de_horn_dual_tem_maquina
  have h4 := a_soma_pelo_corte R eHornDualBit_eq_true horn_dual_na_maquina_padrao
    TGLExt.HornNaFita.as_tres_classes_numa_so_maquina
  refine DecideNaFitaEm.mono (fun f hf => ?_) (as_validas_na_fita h4)
  rcases hf with (h | h | h | h | h) | h
  · exact Or.inl (Or.inl (Or.inl h))
  · exact Or.inl (Or.inl (Or.inr (Or.inr h)))
  · exact Or.inl (Or.inr h)
  · exact Or.inr (Or.inl h)
  · exact Or.inr (Or.inr h)
  · exact Or.inl (Or.inl (Or.inr (Or.inl h)))

/-- [DEF] Um exemplo de Horn dual: `(x₀ ∨ x₁ ∨ ¬x₂) ∧ ¬x₃ ∧ x₄`. -/
def exemploHornDual : FormulaCrua := [[(0, true), (1, true), (2, false)], [(3, false)], [(4, true)]]

/-- O espelho acrescenta: o exemplo é Horn dual e não é das setas, de Horn, 1-válido, 0-válido nem
    do pombo canônico. -/
theorem o_espelho_acrescenta :
    EHornDual exemploHornDual ∧ ¬ AsSetas exemploHornDual ∧ ¬ EHorn exemploHornDual ∧
      ¬ UmValida exemploHornDual ∧ ¬ ZeroValida exemploHornDual ∧ ¬ OPombo exemploHornDual := by
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro C hC
    simp only [exemploHornDual, List.mem_cons, List.mem_nil_iff, or_false] at hC
    rcases hC with rfl | rfl | rfl <;> decide
  · intro h
    have := h [(0, true), (1, true), (2, false)] (by simp [exemploHornDual])
    simp at this
  · intro h
    have := h [(0, true), (1, true), (2, false)] (by simp [exemploHornDual])
    simp [positivos] at this
  · intro h
    exact h [(3, false)] (by simp [exemploHornDual]) (by decide)
  · intro h
    exact h [(4, true)] (by simp [exemploHornDual]) (by decide)
  · intro h
    exact o_pombo_perde_os_impares 3 (by norm_num) _ h [(0, true), (1, true), (2, false)]
      (by simp [exemploHornDual]) rfl

/-! ## 8. A classe afim e a parede -/

/-- [DEF] Cláusula afim: tautológica, ou com todos os lados iguais. -/
def ClausulaAfim (C : List (ℕ × Bool)) : Prop := Tautologica C ∨ ∃ p, ∀ q ∈ C, q = p

/-- [DEF] A classe afim de Schaefer lida em cláusulas: toda cláusula é afim. -/
def EAfim (f : FormulaCrua) : Prop := ∀ C ∈ f, ClausulaAfim C

/-- [DEF] As seis classes de Schaefer. -/
def SeisClassesDeSchaefer (f : FormulaCrua) : Prop := CincoClassesDeSchaefer f ∨ EAfim f

/-- [DEF] A tautologia de cinco lados `x₀ ∨ x₁ ∨ ¬x₀ ∨ ¬x₁ ∨ ¬x₁`. -/
def tautologiaDeSchaefer : List (ℕ × Bool) := [(0, true), (1, true), (0, false), (1, false), (1, false)]

/-- [DEF] As quatro cláusulas da fuga: a tautologia, `x₀`, `¬x₁` e `x₂ ∨ x₃`. -/
def prefixoDaFuga : FormulaCrua := [tautologiaDeSchaefer, [(0, true)], [(1, false)], [(2, true), (3, true)]]

/-- [DEF] A fuga de Schaefer: as letras sobem quatro casas e as quatro cláusulas vão à frente. -/
def fugaDeSchaefer (f : FormulaCrua) : FormulaCrua := prefixoDaFuga ++ desloca 4 f

/-- [DEF] A leitura das letras novas: `x₀` e `x₂` verdadeiras, `x₁` e `x₃` falsas, e a leitura
    dada nas letras que subiram. -/
def leituraDaFuga (y : ℕ → Bool) (i : ℕ) : Bool :=
  if i < 4 then (i == 0 || i == 2) else y (i - 4)

theorem leituraDaFuga_sobe (y : ℕ → Bool) (j : ℕ) : leituraDaFuga y (4 + j) = y j := by
  unfold leituraDaFuga
  rw [if_neg (by omega), Nat.add_sub_cancel_left]

/-- ★ A fuga não muda quem tem Nome. -/
theorem satcru_fugaDeSchaefer (f : FormulaCrua) : SATcru (fugaDeSchaefer f) ↔ SATcru f := by
  unfold SATcru fugaDeSchaefer desloca
  constructor
  · rintro ⟨x, hx⟩
    refine ⟨fun j => x (4 + j), fun C hC => ?_⟩
    obtain ⟨p, hp, hxp⟩ := hx (C.map (subida 4))
      (List.mem_append_right _ (List.mem_map.mpr ⟨C, hC, rfl⟩))
    obtain ⟨q, hq, rfl⟩ := List.mem_map.mp hp
    exact ⟨q, hq, hxp⟩
  · rintro ⟨y, hy⟩
    refine ⟨leituraDaFuga y, fun C hC => ?_⟩
    rcases List.mem_append.mp hC with hP | hM
    · simp only [prefixoDaFuga, List.mem_cons, List.mem_nil_iff, or_false] at hP
      rcases hP with rfl | rfl | rfl | rfl
      · exact ⟨(0, true), by simp [tautologiaDeSchaefer], rfl⟩
      · exact ⟨(0, true), by simp, rfl⟩
      · exact ⟨(1, false), by simp, rfl⟩
      · exact ⟨(2, true), by simp, rfl⟩
    · obtain ⟨D, hD, rfl⟩ := List.mem_map.mp hM
      obtain ⟨q, hq, hyq⟩ := hy D hD
      exact ⟨subida 4 q, List.mem_map.mpr ⟨q, hq, rfl⟩, by
        simp only [subida]
        rw [leituraDaFuga_sobe]
        exact hyq⟩

theorem decideSAT_fugaDeSchaefer (f : FormulaCrua) :
    decideSAT (fugaDeSchaefer f) = decideSAT f :=
  decideSAT_congr (satcru_fugaDeSchaefer f)

/-- ★ A FUGA NA FITA: `fugaDeSchaefer` tem TM2 polinomial (a subida e quatro cláusulas à frente). -/
theorem a_fuga_de_schaefer_tem_maquina :
    Nonempty (TM2ComputableInPolyTime codificaSoFormula codificaSoFormula fugaDeSchaefer) := by
  obtain ⟨P₄⟩ := a_clausula_a_frente_tem_maquina [(2, true), (3, true)]
  obtain ⟨P₃⟩ := a_clausula_a_frente_tem_maquina [(1, false)]
  obtain ⟨P₂⟩ := a_clausula_a_frente_tem_maquina [(0, true)]
  obtain ⟨P₁⟩ := a_clausula_a_frente_tem_maquina tautologiaDeSchaefer
  obtain ⟨C₄⟩ := TM2Comp.TM2ComputableInPolyTime.comp_scratch (aSubidaNaFita 4) P₄
  obtain ⟨C₃⟩ := TM2Comp.TM2ComputableInPolyTime.comp_scratch C₄ P₃
  obtain ⟨C₂⟩ := TM2Comp.TM2ComputableInPolyTime.comp_scratch C₃ P₂
  obtain ⟨C₁⟩ := TM2Comp.TM2ComputableInPolyTime.comp_scratch C₂ P₁
  exact ⟨trocaSaida C₁ (fun _ => rfl)⟩

/-- `x₂ ∨ x₃` não é afim: não é tautológica e tem dois lados diferentes. -/
theorem a_clausula_de_duas_letras_nao_e_afim : ¬ ClausulaAfim [(2, true), (3, true)] := by
  rintro (⟨v, -, hv⟩ | ⟨p, hp⟩)
  · simp at hv
  · have h2 := hp (2, true) (by simp)
    have h3 := hp (3, true) (by simp)
    rw [← h3] at h2
    simp at h2

/-- ★ A FUGA ESCAPA DE SCHAEFER: nenhuma fórmula fugida é das seis classes de Schaefer nem do pombo
    canônico. -/
theorem a_fuga_escapa_de_schaefer (f : FormulaCrua) :
    ¬ (SeisClassesDeSchaefer (fugaDeSchaefer f) ∨ OPombo (fugaDeSchaefer f)) := by
  have hT : tautologiaDeSchaefer ∈ fugaDeSchaefer f := by simp [fugaDeSchaefer, prefixoDaFuga]
  have hU : [(0, true)] ∈ fugaDeSchaefer f := by simp [fugaDeSchaefer, prefixoDaFuga]
  have hN : [(1, false)] ∈ fugaDeSchaefer f := by simp [fugaDeSchaefer, prefixoDaFuga]
  have hD : [(2, true), (3, true)] ∈ fugaDeSchaefer f := by simp [fugaDeSchaefer, prefixoDaFuga]
  rintro (((h | h | h | h | h) | h) | h)
  · have := h _ hT
    simp [tautologiaDeSchaefer] at this
  · have := h _ hT
    simp [tautologiaDeSchaefer, positivos] at this
  · have := h _ hT
    simp [tautologiaDeSchaefer, negativos] at this
  · exact h _ hN (by decide)
  · exact h _ hU (by decide)
  · exact a_clausula_de_duas_letras_nao_e_afim (h _ hD)
  · exact o_pombo_perde_os_impares 5 (by norm_num) _ h _ hT rfl

/-- ★★ FORA DE SCHAEFER E DO POMBO É A FRONTEIRA: uma TM2 polinomial que escreva o bit SAT certo em
    toda fórmula fora das seis classes de Schaefer e do pombo canônico existe se e só se
    `AFronteira`. -/
theorem fora_de_schaefer_e_do_pombo_e_a_fronteira :
    AFronteiraForaDe (fun f => SeisClassesDeSchaefer f ∨ OPombo f) ↔ AFronteira := by
  obtain ⟨P⟩ := a_fuga_de_schaefer_tem_maquina
  exact a_fronteira_fora_do_atalho_por_fuga _ fugaDeSchaefer P decideSAT_fugaDeSchaefer
    a_fuga_escapa_de_schaefer

/-- ★ O RESTO DE SCHAEFER É A FRONTEIRA: decidir na fita o complemento das seis classes e do pombo
    é `AFronteira`. -/
theorem o_resto_de_schaefer_e_a_fronteira :
    DecideNaFitaEm (fun f => ¬ (SeisClassesDeSchaefer f ∨ OPombo f)) ↔ AFronteira :=
  (decideNaFitaEm_complemento _).trans fora_de_schaefer_e_do_pombo_e_a_fronteira

/-- A soma das cinco classes e do pombo, decidida numa só máquina, também não move a fronteira. -/
theorem fora_das_cinco_e_do_pombo_e_a_fronteira :
    AFronteiraForaDe (fun f => CincoClassesDeSchaefer f ∨ OPombo f) ↔ AFronteira := by
  obtain ⟨P⟩ := a_fuga_de_schaefer_tem_maquina
  refine a_fronteira_fora_do_atalho_por_fuga _ fugaDeSchaefer P decideSAT_fugaDeSchaefer
    (fun f h => a_fuga_escapa_de_schaefer f ?_)
  rcases h with h | h
  · exact Or.inl (Or.inl h)
  · exact Or.inr h

end TGLExt.AsClassesDeSchaefer
