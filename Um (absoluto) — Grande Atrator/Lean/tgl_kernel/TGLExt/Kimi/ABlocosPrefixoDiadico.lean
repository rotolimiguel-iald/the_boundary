import TGLExt.Kimi.AUniaoDeBlocosPorPixels
import TGLExt.Kimi.AFracaoDiadicaDoCusto
import TGLExt.Kimi.AMaquinaDaFracaoDiadica

set_option autoImplicit false

/-!
# Blocos com prefixo diádico

O numerador cruo é calculado cláusula a cláusula.  As cláusulas dos blocos fixados são inativas; as
dos blocos restantes têm exatamente duas variáveis livres.  A igualdade principal conserva o fator
`2^nomesDaFita f` entre o custo médio e o numerador diádico.
-/

noncomputable section

namespace TGLExt.Kimi.ABlocosPrefixoDiadico

open TGLExt TGLExt.TraducaoTuring
open TGLExt.PonteCookLevin TGLExt.APonteAoTM2
open TGLExt.AEsperancaCondicionalEAOrdemFiel
open TGLExt.Kimi.AEsperancaDoPrimeiroMomento
open TGLExt.Kimi.AParedeDoViesNaParidade
open TGLExt.Kimi.AUniaoDeBlocosPorPixels
open TGLExt.Kimi.AFracaoDiadicaDoCusto
open TGLExt.Kimi.AResumoDaClausulaNaFita
open TGLExt.Kimi.AMaquinaDaFracaoDiadica

/-- Um literal falso lido no prefixo de falsos torna a cláusula inativa. -/
private theorem resumoCruo_de_literal_falso (C : List LiteralCruo) (i m : ℕ) (hi : i < m)
    (hmem : (i, false) ∈ C) : resumoCruo C (List.replicate m false) = none := by
  have hs : literalSatisfaz (i, false) (List.replicate m false) = true := by
    simp [literalSatisfaz, literalLido, hi]
  have hany : (C.any fun l => literalSatisfaz l (List.replicate m false)) = true :=
    List.any_eq_true.mpr ⟨(i, false), hmem, hs⟩
  simp [resumoCruo, hany]

/-- Um par de literais não lidos, em índices distintos, tem exatamente duas variáveis livres. -/
private theorem resumoCruo_par_livre (i j : ℕ) (a b : Bool) (p : List Bool)
    (hi : p.length ≤ i) (hj : p.length ≤ j) (hij : i ≠ j) :
    resumoCruo [(i, a), (j, b)] p = some 2 := by
  have hi' : ¬ i < p.length := Nat.not_lt_of_ge hi
  have hj' : ¬ j < p.length := Nat.not_lt_of_ge hj
  have hli : literalLido (i, a) p = false := by simp [literalLido, hi']
  have hlj : literalLido (j, b) p = false := by simp [literalLido, hj']
  have hany : ([(i, a), (j, b)].any fun l => literalSatisfaz l p) = false := by
    simp [literalSatisfaz, hli, hlj]
  have hfree : livresCruos [(i, a), (j, b)] p = [(i, a), (j, b)] := by
    simp [livresCruos, hli, hlj]
  have hcomp : complementarCruo [(i, a), (j, b)] = false := by
    apply complementarCruo_false_de_nodup_vars
    simpa using hij
  simp [resumoCruo, hany, hfree, hcomp, hij]

/-- A escrita crua da união preserva a decomposição por blocos. -/
private theorem aFormulaNaFita_formulaBlocos {n : ℕ} (bs : List (Fin n × Fin n)) :
    aFormulaNaFita (formulaBlocos bs) =
      bs.flatMap fun b => aFormulaNaFita (clausulasIgualdade b.1 b.2) := by
  simp only [formulaBlocos, aFormulaNaFita, List.map_flatMap]

/-- A escrita crua também preserva a separação entre prefixo e sufixo de blocos. -/
private theorem formulaCruaBlocos_append {n : ℕ} (fixos restantes : List (Fin n × Fin n)) :
    aFormulaNaFita (formulaBlocos (fixos ++ restantes)) =
      aFormulaNaFita (formulaBlocos fixos) ++ aFormulaNaFita (formulaBlocos restantes) := by
  simp only [formulaBlocos, List.flatMap_append, aFormulaNaFita, List.map_append]

/-- Cada bloco produz exatamente duas cláusulas cruas. -/
private theorem formulaCruaBlocos_length {n : ℕ} (bs : List (Fin n × Fin n)) :
    (aFormulaNaFita (formulaBlocos bs)).length = 2 * bs.length := by
  induction bs with
  | nil => rfl
  | cons b bs ih =>
      simp only [formulaBlocos, List.flatMap_cons, aFormulaNaFita, List.map_append,
        List.length_append, List.length_map]
      simp only [aFormulaNaFita, List.length_map, formulaBlocos] at ih
      rw [ih]
      simp [clausulasIgualdade, Nat.mul_succ]
      omega

/-- As duas cláusulas de um bloco fixado têm resumo `none`. -/
private theorem resumo_bloco_fixo {n : ℕ} (fixos : List (Fin n × Fin n)) (b : Fin n × Fin n)
    (hb : b ∈ fixos)
    (hfix : ∀ i ∈ fixos.flatMap (fun b => [b.1, b.2]), i.val < 2 * fixos.length)
    {C : List LiteralCruo} (hC : C ∈ aFormulaNaFita (clausulasIgualdade b.1 b.2)) :
    resumoCruo C (List.replicate (2 * fixos.length) false) = none := by
  have hm1 : b.1 ∈ fixos.flatMap (fun b => [b.1, b.2]) :=
    List.mem_flatMap.mpr ⟨b, hb, by simp⟩
  have hm2 : b.2 ∈ fixos.flatMap (fun b => [b.1, b.2]) :=
    List.mem_flatMap.mpr ⟨b, hb, by simp⟩
  have hi1 := hfix b.1 hm1
  have hi2 := hfix b.2 hm2
  simp [aFormulaNaFita, clausulasIgualdade] at hC
  rcases hC with rfl | rfl
  · exact resumoCruo_de_literal_falso _ b.1.val _ hi1 (by simp)
  · exact resumoCruo_de_literal_falso _ b.2.val _ hi2 (by simp)

/-- As duas cláusulas de um bloco restante têm resumo `some 2`. -/
private theorem resumo_bloco_restante {n : ℕ} (fixos restantes : List (Fin n × Fin n))
    (b : Fin n × Fin n) (hb : b ∈ restantes)
    (hND : ((fixos ++ restantes).flatMap fun b => [b.1, b.2]).Nodup)
    (hrest : ∀ i ∈ restantes.flatMap (fun b => [b.1, b.2]), 2 * fixos.length ≤ i.val)
    {C : List LiteralCruo} (hC : C ∈ aFormulaNaFita (clausulasIgualdade b.1 b.2)) :
    resumoCruo C (List.replicate (2 * fixos.length) false) = some 2 := by
  have hbAll : b ∈ fixos ++ restantes := List.mem_append.mpr (Or.inr hb)
  have hbND := (List.nodup_flatMap.mp hND).1 b hbAll
  have hneFin : b.1 ≠ b.2 := by simpa using hbND
  have hneVal : b.1.val ≠ b.2.val := fun h => hneFin (Fin.ext h)
  have hm1 : b.1 ∈ restantes.flatMap (fun b => [b.1, b.2]) :=
    List.mem_flatMap.mpr ⟨b, hb, by simp⟩
  have hm2 : b.2 ∈ restantes.flatMap (fun b => [b.1, b.2]) :=
    List.mem_flatMap.mpr ⟨b, hb, by simp⟩
  have hi1 : (List.replicate (2 * fixos.length) false).length ≤ b.1.val := by
    simpa using hrest b.1 hm1
  have hi2 : (List.replicate (2 * fixos.length) false).length ≤ b.2.val := by
    simpa using hrest b.2 hm2
  simp [aFormulaNaFita, clausulasIgualdade] at hC
  rcases hC with rfl | rfl
  · exact resumoCruo_par_livre b.1.val b.2.val false true _ hi1 hi2 hneVal
  · exact resumoCruo_par_livre b.1.val b.2.val true false _ hi1 hi2 hneVal

/-- Soma de uma constante natural sobre uma lista. -/
private theorem soma_constante_nat {α : Type} (l : List α) (c : ℕ) :
    (l.map fun _ => c).sum = l.length * c := by
  induction l with
  | nil => simp
  | cons a l ih =>
      simp only [List.map_cons, List.sum_cons, List.length_cons]
      rw [ih, Nat.succ_mul]
      exact Nat.add_comm _ _

/-- Um bloco presente força pelo menos duas posições na fita da fórmula crua. -/
private theorem dois_le_nomes_formulaCruaBlocos {n : ℕ} {bs : List (Fin n × Fin n)}
    {b : Fin n × Fin n} (hb : b ∈ bs)
    (hND : (bs.flatMap fun b => [b.1, b.2]).Nodup) :
    2 ≤ nomesDaFita (aFormulaNaFita (formulaBlocos bs)) := by
  let f := aFormulaNaFita (formulaBlocos bs)
  change 2 ≤ nomesDaFita f
  have hC : [(b.1.val, false), (b.2.val, true)] ∈ f := by
    dsimp [f]
    rw [aFormulaNaFita_formulaBlocos]
    apply List.mem_flatMap.mpr
    exact ⟨b, hb, by simp [aFormulaNaFita, clausulasIgualdade]⟩
  have hi := indice_na_fita f hC (p := (b.1.val, false)) (by simp)
  have hj := indice_na_fita f hC (p := (b.2.val, true)) (by simp)
  have hbND := (List.nodup_flatMap.mp hND).1 b hb
  have hneFin : b.1 ≠ b.2 := by simpa using hbND
  have hneVal : b.1.val ≠ b.2.val := fun h => hneFin (Fin.ext h)
  omega

/-- O numerador do prefixo: zero nos blocos fixos e duas potências `N-2` por bloco restante. -/
private theorem A_formulaBlocos_prefixo {n : ℕ} (fixos restantes : List (Fin n × Fin n))
    (hND : ((fixos ++ restantes).flatMap fun b => [b.1, b.2]).Nodup)
    (hfix : ∀ i ∈ fixos.flatMap (fun b => [b.1, b.2]), i.val < 2 * fixos.length)
    (hrest : ∀ i ∈ restantes.flatMap (fun b => [b.1, b.2]), 2 * fixos.length ≤ i.val) :
    A (aFormulaNaFita (formulaBlocos (fixos ++ restantes)))
        (List.replicate (2 * fixos.length) false) =
      restantes.length *
        (2 * 2 ^ (nomesDaFita (aFormulaNaFita (formulaBlocos (fixos ++ restantes))) - 2)) := by
  let f := aFormulaNaFita (formulaBlocos (fixos ++ restantes))
  let p := List.replicate (2 * fixos.length) false
  let fF := aFormulaNaFita (formulaBlocos fixos)
  let fR := aFormulaNaFita (formulaBlocos restantes)
  change A f p = restantes.length * (2 * 2 ^ (nomesDaFita f - 2))
  have hsplit : f = fF ++ fR := formulaCruaBlocos_append fixos restantes
  have hmemF : ∀ {C : List LiteralCruo}, C ∈ fF → C ∈ f := by
    intro C hC
    rw [hsplit]
    exact List.mem_append.mpr (Or.inl hC)
  have hmemR : ∀ {C : List LiteralCruo}, C ∈ fR → C ∈ f := by
    intro C hC
    rw [hsplit]
    exact List.mem_append.mpr (Or.inr hC)
  have hf0 : (fF.map fun C => contribuicaoDaClausulaCrua f C
      ((List.finRange (nomesDaFita f)).drop p.length) (atribuicaoDosBits p)).sum = 0 := by
    have hm : (fF.map fun C => contribuicaoDaClausulaCrua f C
        ((List.finRange (nomesDaFita f)).drop p.length) (atribuicaoDosBits p)) =
        fF.map (fun _ => 0) := by
      apply List.map_congr_left
      intro C hC
      rw [contribuicaoDaClausulaCrua_eq_resumo f C (hmemF hC) p]
      have hC' : C ∈ aFormulaNaFita (formulaBlocos fixos) := hC
      rw [aFormulaNaFita_formulaBlocos] at hC'
      obtain ⟨b, hb, hCb⟩ := List.mem_flatMap.mp hC'
      have hr : resumoCruo C p = none := by
        exact resumo_bloco_fixo fixos b hb hfix hCb
      rw [hr]
    rw [hm, soma_constante_nat]
    simp
  have hrconst : (fR.map fun C => contribuicaoDaClausulaCrua f C
      ((List.finRange (nomesDaFita f)).drop p.length) (atribuicaoDosBits p)).sum =
      (fR.map fun _ => 2 ^ (nomesDaFita f - 2)).sum := by
    apply congrArg List.sum
    apply List.map_congr_left
    intro C hC
    rw [contribuicaoDaClausulaCrua_eq_resumo f C (hmemR hC) p]
    have hC' : C ∈ aFormulaNaFita (formulaBlocos restantes) := hC
    rw [aFormulaNaFita_formulaBlocos] at hC'
    obtain ⟨b, hb, hCb⟩ := List.mem_flatMap.mp hC'
    have hr : resumoCruo C p = some 2 := by
      exact resumo_bloco_restante fixos restantes b hb hND hrest hCb
    rw [hr]
  calc
    A f p = ((fF ++ fR).map fun C => contribuicaoDaClausulaCrua f C
        ((List.finRange (nomesDaFita f)).drop p.length) (atribuicaoDosBits p)).sum := by
      change (f.map fun C => contribuicaoDaClausulaCrua f C
        ((List.finRange (nomesDaFita f)).drop p.length) (atribuicaoDosBits p)).sum = _
      rw [hsplit]
    _ = (fF.map fun C => contribuicaoDaClausulaCrua f C
          ((List.finRange (nomesDaFita f)).drop p.length) (atribuicaoDosBits p)).sum +
        (fR.map fun C => contribuicaoDaClausulaCrua f C
          ((List.finRange (nomesDaFita f)).drop p.length) (atribuicaoDosBits p)).sum := by
      rw [List.map_append, List.sum_append]
    _ = 0 + (fR.map fun _ => 2 ^ (nomesDaFita f - 2)).sum := by rw [hf0, hrconst]
    _ = restantes.length * (2 * 2 ^ (nomesDaFita f - 2)) := by
      rw [soma_constante_nat]
      have hlen : fR.length = 2 * restantes.length := by
        exact formulaCruaBlocos_length restantes
      rw [hlen]
      ring

/-- A igualdade diádica corrigida, com o fator `2^nomesDaFita f`. -/
theorem A_prefixo_diadico_blocos {n : ℕ} (fixos restantes : List (Fin n × Fin n))
    (x : Fin n → Bool)
    (hND : ((fixos ++ restantes).flatMap fun b => [b.1, b.2]).Nodup)
    (hfix : ∀ i ∈ fixos.flatMap (fun b => [b.1, b.2]), i.val < 2 * fixos.length)
    (hrest : ∀ i ∈ restantes.flatMap (fun b => [b.1, b.2]), 2 * fixos.length ≤ i.val) :
    (A (aFormulaNaFita (formulaBlocos (fixos ++ restantes)))
        (List.replicate (2 * fixos.length) false) : ℝ) =
      ((2 ^ nomesDaFita (aFormulaNaFita (formulaBlocos (fixos ++ restantes))) : ℕ) : ℝ) *
        custoMedio (viesFixadoNosBlocos fixos) (formulaBlocos (fixos ++ restantes)) x := by
  have hA := A_formulaBlocos_prefixo fixos restantes hND hfix hrest
  cases restantes with
  | nil =>
      simp at hA
      have hA0 : A (aFormulaNaFita (formulaBlocos (fixos ++ [])))
          (List.replicate (2 * fixos.length) false) = 0 := by
        simpa using hA
      have hc : custoMedio (viesFixadoNosBlocos fixos) (formulaBlocos (fixos ++ [])) x = 0 := by
        rw [custoMedio_prefixo_blocos_fixos fixos [] hND x]
        simp
      rw [hA0, hc]
      simp
  | cons b bs =>
      have hN2 : 2 ≤ nomesDaFita (aFormulaNaFita (formulaBlocos (fixos ++ b :: bs))) :=
        dois_le_nomes_formulaCruaBlocos (bs := fixos ++ b :: bs) (b := b) (by simp) hND
      rw [hA, custoMedio_prefixo_blocos_fixos fixos (b :: bs) hND x]
      push_cast
      have hpow : (2 : ℝ) ^ nomesDaFita (aFormulaNaFita (formulaBlocos (fixos ++ b :: bs))) =
          4 * (2 : ℝ) ^
            (nomesDaFita (aFormulaNaFita (formulaBlocos (fixos ++ b :: bs))) - 2) := by
        calc
          (2 : ℝ) ^ nomesDaFita (aFormulaNaFita (formulaBlocos (fixos ++ b :: bs))) =
              (2 : ℝ) ^ (2 +
                (nomesDaFita (aFormulaNaFita (formulaBlocos (fixos ++ b :: bs))) - 2)) := by
            congr 1
            omega
          _ = (2 : ℝ) ^ 2 * (2 : ℝ) ^
                (nomesDaFita (aFormulaNaFita (formulaBlocos (fixos ++ b :: bs))) - 2) := by
            rw [pow_add]
          _ = _ := by norm_num
      rw [hpow]
      ring

/-- Com um só bloco restante, o numerador é estritamente menor que o denominador natural. -/
theorem A_prefixo_diadico_menor {n : ℕ} (fixos : List (Fin n × Fin n)) (b : Fin n × Fin n)
    (x : Fin n → Bool) (hND : ((fixos ++ [b]).flatMap fun b => [b.1, b.2]).Nodup)
    (hfix : ∀ i ∈ fixos.flatMap (fun b => [b.1, b.2]), i.val < 2 * fixos.length)
    (hrest : ∀ i ∈ [b].flatMap (fun b => [b.1, b.2]), 2 * fixos.length ≤ i.val) :
    A (aFormulaNaFita (formulaBlocos (fixos ++ [b])))
        (List.replicate (2 * fixos.length) false) <
      2 ^ nomesDaFita (aFormulaNaFita (formulaBlocos (fixos ++ [b]))) := by
  let f := aFormulaNaFita (formulaBlocos (fixos ++ [b]))
  let p := List.replicate (2 * fixos.length) false
  change A f p < 2 ^ nomesDaFita f
  have heq := A_prefixo_diadico_blocos fixos [b] x hND hfix hrest
  rw [custoMedio_todos_menos_um fixos b hND x] at heq
  have hreal : (A f p : ℝ) < ((2 ^ nomesDaFita f : ℕ) : ℝ) := by
    rw [heq]
    have hN := nomesDaFita_pos f
    have hposNat : 0 < 2 ^ nomesDaFita f := Nat.pow_pos (by omega)
    have hposReal : (0 : ℝ) < ((2 ^ nomesDaFita f : ℕ) : ℝ) := by exact_mod_cast hposNat
    nlinarith
  exact_mod_cast hreal

/-- O exemplo de dois blocos sucessivos tem índices globalmente válidos e separados. -/
theorem exemplo_indices_prefixo_diadico :
    let fixos : List (Fin 4 × Fin 4) := [(0, 1)]
    let restantes : List (Fin 4 × Fin 4) := [(2, 3)]
    ((fixos ++ restantes).flatMap fun b => [b.1, b.2]).Nodup ∧
      (∀ i ∈ fixos.flatMap (fun b => [b.1, b.2]), i.val < 2 * fixos.length) ∧
      (∀ i ∈ restantes.flatMap (fun b => [b.1, b.2]), 2 * fixos.length ≤ i.val) := by
  decide

#print axioms A_prefixo_diadico_blocos
#print axioms A_prefixo_diadico_menor
#print axioms exemplo_indices_prefixo_diadico

end TGLExt.Kimi.ABlocosPrefixoDiadico
