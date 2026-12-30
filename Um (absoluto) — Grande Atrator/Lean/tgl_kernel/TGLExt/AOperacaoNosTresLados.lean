import TGLExt.OSinalDadasAsPassadas

set_option autoImplicit false

/-!
# Operações e cláusulas de até três lados de um sinal só

As quatro operações binárias ou ternárias usuais têm testemunhas explícitas que falham nas
cláusulas de três lados. Reciprocamente, uma operação que preserva todas essas fórmulas preserva
as unidades, comuta com a complementação e é fechada pela conjunção das entradas aceitas. Algum
indicador é aceito; o indicador escolhido determina o valor da operação em toda entrada.

Prova-se `nos_tres_lados_nenhuma_das_quatro` (o e, o ou, a maioria e a paridade deixam de
preservar os Nomes de uma cláusula de três lados de um sinal só) e
`so_a_escolha_preserva_os_tres_lados` (uma operação de `k` entradas preserva os Nomes de toda
fórmula de cláusulas de até três lados de um sinal só se e só se é a escolha de uma das
entradas). [KNOWN: Post, 1941; Schaefer, 1978.] São fatos da função: não é cota inferior de
SAT e não prova nem refuta `AFronteira`, que segue [OPEN].
-/

namespace TGLExt.AOperacaoNosTresLados

open TGLExt.PonteCookLevin TGLExt.APonteAoTM2 TGLExt.AFronteiraNaLinguaClassica
open TGLExt.OAtalhoNaFita TGLExt.ABaseDeHorn TGLExt.HornDadasAsPassadas
open TGLExt.AOperacaoEOSinal TGLExt.OSinalDadasAsPassadas

/-- Uma leitura determinada por seus valores nas letras `0`, `1` e `2`. -/
private def leitura3 (a b c : Bool) : ℕ → Bool :=
  fun i => if i = 0 then a else if i = 1 then b else c

/-- Nenhuma das quatro operações preserva os Nomes da fórmula de três lados indicada. -/
theorem nos_tres_lados_nenhuma_das_quatro : NosTresLadosNenhumaDasQuatro := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro h
    let xs : Fin 2 → ℕ → Bool := fun j =>
      if j = 0 then leitura3 true false false else leitura3 false true false
    have hnomes : ∀ j, ENome tresPositivos (xs j) := by
      intro j
      fin_cases j <;> simp [ENome, tresPositivos, xs, leitura3]
    have hout := h xs hnomes
    simp [ENome, tresPositivos, aplica, oE, xs, leitura3] at hout
  · intro h
    let xs : Fin 2 → ℕ → Bool := fun j =>
      if j = 0 then leitura3 false true true else leitura3 true false true
    have hnomes : ∀ j, ENome tresNegativos (xs j) := by
      intro j
      fin_cases j <;> simp [ENome, tresNegativos, xs, leitura3]
    have hout := h xs hnomes
    simp [ENome, tresNegativos, aplica, oOu, xs, leitura3] at hout
  · intro h
    let xs : Fin 3 → ℕ → Bool := fun j =>
      if j = 0 then leitura3 true false false
      else if j = 1 then leitura3 false true false else leitura3 false false true
    have hnomes : ∀ j, ENome tresPositivos (xs j) := by
      intro j
      fin_cases j <;> simp [ENome, tresPositivos, xs, leitura3]
    have hout := h xs hnomes
    simp [ENome, tresPositivos, aplica, aMaioria, xs, leitura3] at hout
  · intro h
    let xs : Fin 3 → ℕ → Bool := fun j =>
      if j = 0 then leitura3 true true false
      else if j = 1 then leitura3 true false true else leitura3 false true true
    have hnomes : ∀ j, ENome tresPositivos (xs j) := by
      intro j
      fin_cases j <;> simp [ENome, tresPositivos, xs, leitura3]
    have hout := h xs hnomes
    simp [ENome, tresPositivos, aplica, aParidade, xs, leitura3] at hout

/-- A fórmula com uma unidade positiva. -/
private def unitaPositiva : FormulaCrua := [[(0, true)]]

/-- A fórmula com uma unidade negativa. -/
private def unitaNegativa : FormulaCrua := [[(0, false)]]

/-- Duas cláusulas de dois lados, uma positiva e uma negativa. -/
private def duplaMista : FormulaCrua :=
  [[(0, true), (1, true)], [(0, false), (1, false)]]

/-- Preservar a unidade positiva força o valor verdadeiro na entrada constante verdadeira. -/
private theorem op_constante_verdadeira {k : ℕ} {op : (Fin k → Bool) → Bool}
    (h : ∀ f, TresLadosDeUmSinal f → Preserva op f) : op (fun _ => true) = true := by
  have hout := h unitaPositiva (by simp [TresLadosDeUmSinal, UmSinal, unitaPositiva])
    (fun _ _ => true) (by intro j; simp [ENome, unitaPositiva])
  simpa [ENome, aplica, unitaPositiva] using hout

/-- Preservar a unidade negativa força o valor falso na entrada constante falsa. -/
private theorem op_constante_falso {k : ℕ} {op : (Fin k → Bool) → Bool}
    (h : ∀ f, TresLadosDeUmSinal f → Preserva op f) : op (fun _ => false) = false := by
  have hout := h unitaNegativa (by simp [TresLadosDeUmSinal, UmSinal, unitaNegativa])
    (fun _ _ => false) (by intro j; simp [ENome, unitaNegativa])
  simpa [ENome, aplica, unitaNegativa] using hout

/-- A dupla mista força a operação a comutar com a complementação. -/
private theorem op_complemento {k : ℕ} {op : (Fin k → Bool) → Bool}
    (h : ∀ f, TresLadosDeUmSinal f → Preserva op f) (v : Fin k → Bool) :
    op (fun j => !v j) = !(op v) := by
  let xs : Fin k → ℕ → Bool := fun j i => if i = 0 then v j else !v j
  have hnomes : ∀ j, ENome duplaMista (xs j) := by
    intro j
    cases hv : v j <;> simp [ENome, duplaMista, xs, hv]
  have hout := h duplaMista (by simp [TresLadosDeUmSinal, UmSinal, duplaMista]) xs hnomes
  cases h0 : op v <;> cases h1 : op (fun j => !v j) <;>
    simp [ENome, duplaMista, aplica, xs, h0, h1] at hout ⊢

/-- Se três entradas cobrem todas as coordenadas, uma das três é aceita. -/
private theorem op_tres_ou {k : ℕ} {op : (Fin k → Bool) → Bool}
    (h : ∀ f, TresLadosDeUmSinal f → Preserva op f) (u v w : Fin k → Bool)
    (huvw : ∀ j, u j || v j || w j = true) :
    op u = true ∨ op v = true ∨ op w = true := by
  let xs : Fin k → ℕ → Bool := fun j i => if i = 0 then u j else if i = 1 then v j else w j
  have hnomes : ∀ j, ENome tresPositivos (xs j) := by
    intro j
    have hj := huvw j
    cases hu : u j <;> cases hv : v j <;> cases hw : w j <;>
      simp_all [ENome, tresPositivos, xs]
  have hout := h tresPositivos (by simp [TresLadosDeUmSinal, UmSinal, tresPositivos]) xs hnomes
  obtain ⟨p, hp, hpv⟩ := hout [(0, true), (1, true), (2, true)] (by simp [tresPositivos])
  simp at hp
  rcases hp with rfl | rfl | rfl
  · exact Or.inl (by simpa [aplica, xs] using hpv)
  · exact Or.inr (Or.inl (by simpa [aplica, xs] using hpv))
  · exact Or.inr (Or.inr (by simpa [aplica, xs] using hpv))

/-- A conjunção de duas entradas aceitas é aceita. -/
private theorem op_e_fechado {k : ℕ} {op : (Fin k → Bool) → Bool}
    (h : ∀ f, TresLadosDeUmSinal f → Preserva op f) (u v : Fin k → Bool)
    (hu : op u = true) (hv : op v = true) : op (fun j => u j && v j) = true := by
  have hpoint : ∀ j, (!u j) || (!v j) || (u j && v j) = true := by
    intro j
    cases u j <;> cases v j <;> rfl
  have ht := op_tres_ou h (fun j => !u j) (fun j => !v j) (fun j => u j && v j) hpoint
  rw [op_complemento h u, op_complemento h v, hu, hv] at ht
  simpa using ht

/-- O indicador da coordenada `j`. -/
private def indicador {k : ℕ} (j : Fin k) : Fin k → Bool :=
  fun i => decide (i = j)

/-- A conjunção dos complementos dos indicadores de `s`: falso exatamente nas coordenadas de `s`. -/
private def rede {k : ℕ} (s : Finset (Fin k)) : Fin k → Bool :=
  fun j => if j ∈ s then false else true

/-- Somente a escolha de uma entrada preserva todas as fórmulas de até três lados de um sinal só. -/
theorem so_a_escolha_preserva_os_tres_lados : SoAEscolhaPreservaOsTresLados := by
  intro k op
  constructor
  · intro h
    classical
    cases k with
    | zero =>
        have ht := op_constante_verdadeira h
        have heq : (fun _ : Fin 0 => true) = (fun _ => false) := by
          funext j
          exact Fin.elim0 j
        rw [heq, op_constante_falso h] at ht
        exact Bool.noConfusion ht
    | succ k =>
        have hex : ∃ j : Fin (k + 1), op (indicador j) = true := by
          by_contra hn
          have hInd : ∀ j : Fin (k + 1), op (indicador j) = false := by
            intro j
            cases hj : op (indicador j) with
            | false => rfl
            | true => exact (hn ⟨j, hj⟩).elim
          have hRede : ∀ s : Finset (Fin (k + 1)), op (rede s) = true := by
            intro s
            induction s using Finset.induction with
            | empty =>
                have heq : rede (∅ : Finset (Fin (k + 1))) = fun _ => true := by
                  funext j
                  simp [rede]
                rw [heq]
                exact op_constante_verdadeira h
            | insert i s hi ih =>
                have hiComp : op (fun j => !indicador i j) = true := by
                  rw [op_complemento h (indicador i), hInd i]
                  rfl
                have hAnd := op_e_fechado h (fun j => !indicador i j) (rede s) hiComp ih
                have heq : (fun j => (!indicador i j) && rede s j) = rede (insert i s) := by
                  funext j
                  by_cases hji : j = i
                  · subst j
                    simp [rede, indicador]
                  · by_cases hjs : j ∈ s <;> simp [rede, indicador, hji, hjs]
                rw [heq] at hAnd
                exact hAnd
          have hAll := hRede Finset.univ
          have heq : rede (Finset.univ : Finset (Fin (k + 1))) = fun _ => false := by
            funext j
            simp [rede]
          rw [heq, op_constante_falso h] at hAll
          exact Bool.noConfusion hAll
        obtain ⟨j, hj⟩ := hex
        have hfwd : ∀ v : Fin (k + 1) → Bool, v j = true → op v = true := by
          intro v hvj
          by_contra hov
          have hovf : op v = false := by
            cases hov' : op v with
            | false => rfl
            | true => exact (hov hov').elim
          have hnotv : op (fun i => !v i) = true := by
            rw [op_complemento h v, hovf]
            rfl
          have hAnd := op_e_fechado h (indicador j) (fun i => !v i) hj hnotv
          have heq : (fun i => indicador j i && !v i) = fun _ => false := by
            funext i
            by_cases hij : i = j
            · subst i
              simp [indicador, hvj]
            · simp [indicador, hij]
          rw [heq, op_constante_falso h] at hAnd
          exact Bool.noConfusion hAnd
        refine ⟨j, ?_⟩
        funext v
        apply Bool.eq_iff_iff.mpr
        change op v = true ↔ v j = true
        constructor
        · intro hov
          by_contra hvj
          have hvjf : v j = false := by
            cases hv : v j with
            | false => rfl
            | true => exact (hvj hv).elim
          have hnot := hfwd (fun i => !v i) (by simp [hvjf])
          rw [op_complemento h v, hov] at hnot
          simp at hnot
        · exact hfwd v
  · rintro ⟨j, rfl⟩
    intro f _ xs hxs
    have heq : aplica (aEscolha j) xs = xs j := by
      funext i
      rfl
    rw [heq]
    exact hxs j

end TGLExt.AOperacaoNosTresLados
