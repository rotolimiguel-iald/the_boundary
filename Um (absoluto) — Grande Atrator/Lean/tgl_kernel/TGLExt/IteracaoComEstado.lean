import TGLExt.Fronteira418.LoopMachine

set_option autoImplicit false

/-!
# Iteração com estado, parada e combustível

Especificação funcional mínima de um laço com estado, parada e combustível, sem a
autorredução SAT.  Não é uma TM2: a ligação ao controlador `Fronteira418.machine` não está
aqui [OPEN].  `none` diz só que o combustível acabou antes de `done` (não distingue laço
infinito de combustível curto); o custo é funcional (`custo : σ → ℕ`); a contagem em
passos de uma máquina de fita não está aqui [OPEN].
-/

namespace TGLExt.IteracaoComEstado

/-- Uma iteração devolve o estado final ou o estado que deve ser realimentado. -/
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

/-- Uma iteração já pronta produz o estado atual sem consultar o restante do laço. -/
theorem executaAte_done {σ : Type} (rodada : σ → ResultadoRodada σ)
    (fuel : ℕ) (s fim : σ) (h : rodada s = .done fim) :
    executaAte rodada (fuel + 1) s = some fim := by
  simp [executaAte, h]

/-- Custo cobrado: uma unidade de inspeção mais o custo da iteração em cada estado. -/
def custoExecuta {σ : Type} (rodada : σ → ResultadoRodada σ) (custo : σ → ℕ) :
    ℕ → σ → ℕ
  | 0, _ => 1
  | fuel + 1, s =>
      match rodada s with
      | .done _ => custo s + 1
      | .more proximo => custo s + 1 + custoExecuta rodada custo fuel proximo

/-- Se todo estado custa no máximo `C` (hipótese uniforme `hC`), a execução inteira custa no
máximo `(fuel+1)(C+1)`: linear no combustível dado. -/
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

end TGLExt.IteracaoComEstado
