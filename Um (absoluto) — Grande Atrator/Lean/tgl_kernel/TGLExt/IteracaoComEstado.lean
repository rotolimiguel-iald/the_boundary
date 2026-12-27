import TGLExt.Fronteira418.LoopMachine

set_option autoImplicit false

/-!
# Iteração com estado, parada e combustível

Especificação funcional mínima para generalizar o controlador de laço sem usar a
autoredução SAT.  Não é ainda uma TM2: o contrato operacional será ligado ao
controlador `Fronteira418.machine` em uma etapa separada.
-/

namespace TGLExt.IteracaoComEstado

/-- Uma rodada devolve o estado final ou o estado que deve ser realimentado. -/
inductive ResultadoRodada (σ : Type) where
  | done : σ → ResultadoRodada σ
  | more : σ → ResultadoRodada σ

/-- Executa até encontrar `done`; esgotar o combustível produz `none`. -/
def executaAte {σ : Type} (rodada : σ → ResultadoRodada σ) : ℕ → σ → Option σ
  | 0, _ => none
  | fuel + 1, s =>
      match rodada s with
      | .done fim => some fim
      | .more proximo => executaAte rodada fuel proximo

/-- Mais combustível preserva qualquer execução que já terminou. -/
theorem executaAte_monotono {σ : Type} (rodada : σ → ResultadoRodada σ)
    {fuel fuel' : ℕ} {s fim : σ} (hg : fuel ≤ fuel')
    (h : executaAte rodada fuel s = some fim) : executaAte rodada fuel' s = some fim := by
  induction fuel generalizing fuel' s with
  | zero => simp [executaAte] at h
  | succ fuel ih =>
      cases fuel' with
      | zero => omega
      | succ fuel' =>
          simp only [executaAte] at h ⊢
          cases hr : rodada s with
          | done fim' => simpa [hr] using h
          | more proximo =>
              apply ih (Nat.succ_le_succ_iff.mp hg)
              simpa [hr] using h

/-- Uma rodada já pronta produz o estado atual sem consultar o restante do laço. -/
theorem executaAte_done {σ : Type} (rodada : σ → ResultadoRodada σ)
    (fuel : ℕ) (s fim : σ) (h : rodada s = .done fim) :
    executaAte rodada (fuel + 1) s = some fim := by
  simp [executaAte, h]

/-- Custo cobrado: uma unidade de inspeção mais o custo da rodada em cada estado. -/
def custoExecuta {σ : Type} (rodada : σ → ResultadoRodada σ) (custo : σ → ℕ) :
    ℕ → σ → ℕ
  | 0, _ => 1
  | fuel + 1, s =>
      match rodada s with
      | .done _ => custo s + 1
      | .more proximo => custo s + 1 + custoExecuta rodada custo fuel proximo

/-- Se toda rodada custa no máximo C, a execução inteira é linear no combustível. -/
theorem custoExecuta_le {σ : Type} (rodada : σ → ResultadoRodada σ) (custo : σ → ℕ)
    (C : ℕ) (hC : ∀ s, custo s ≤ C) : ∀ (fuel : ℕ) (s : σ),
      custoExecuta rodada custo fuel s ≤ (fuel + 1) * (C + 1) := by
  intro fuel
  induction fuel with
  | zero => intro s; simp [custoExecuta]
  | succ fuel ih =>
      intro s
      simp only [custoExecuta]
      cases hr : rodada s with
      | done fim =>
          calc
            custo s + 1 ≤ C + 1 := Nat.add_le_add_right (hC s) 1
            _ = 1 * (C + 1) := by simp
            _ ≤ (fuel + 1 + 1) * (C + 1) := Nat.mul_le_mul_right _ (by omega)
      | more proximo =>
          calc
            custo s + 1 + custoExecuta rodada custo fuel proximo ≤
                (C + 1) + (fuel + 1) * (C + 1) :=
              Nat.add_le_add (Nat.add_le_add_right (hC s) 1) (ih proximo)
            _ = (fuel + 1 + 1) * (C + 1) := by ring

#print axioms executaAte_monotono
#print axioms executaAte_done
#print axioms custoExecuta_le

end TGLExt.IteracaoComEstado
