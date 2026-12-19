import TGLExt.Fronteira418.NegativosCopia

/-!
# Incremento modular `modU` sem envolvente
-/
set_option autoImplicit false
noncomputable section

namespace Fronteira418

open Turing StateTransition
open TGLExt.APonteAoTM2

/-- O caminho sem envolvente usa cinco transições. -/
def modU_sem_envolvente (r b : ℕ) (h : r + 1 < b)
    (cur : Option NegSym) (test same : Bool)
    (input : List NegSym) (output : List Simbolo)
    (u v rv cv tmp2 : List Unit) :
    EvalsToInTime (Turing.TM2.step negM)
      (negCfg (.modU .inicio) cur test same input output u v
        (List.replicate r ()) rv (List.replicate (b - r) ()) cv (List.replicate b ()) [] tmp2)
      (some (negCfg .esperaU cur true same input output u v
        (List.replicate (r + 1) ()) rv (List.replicate (b - (r + 1)) ()) cv
        (List.replicate b ()) [] tmp2)) 5 := by
  have hc : b - r = (b - (r + 1)) + 1 := by omega
  have hc2 : b - (r + 1) = (b - (r + 1) - 1) + 1 := by omega
  rw [hc, hc2]
  let c0 := negCfg (.modU .inicio) cur test same input output u v
    (List.replicate r ()) rv (() :: () :: List.replicate (b - (r + 1) - 1) ()) cv
    (List.replicate b ()) [] tmp2
  let c1 := negCfg (.modU .decide) cur test same input output u v
    (List.replicate (r + 1) ()) rv (() :: () :: List.replicate (b - (r + 1) - 1) ()) cv
    (List.replicate b ()) [] tmp2
  let c2 := negCfg (.modU .decideWrap) cur true same input output u v
    (List.replicate (r + 1) ()) rv (() :: List.replicate (b - (r + 1) - 1) ()) cv
    (List.replicate b ()) [] tmp2
  let c3 := negCfg (.modU .incDepois) cur true same input output u v
    (List.replicate (r + 1) ()) rv (List.replicate (b - (r + 1) - 1) ()) cv
    (List.replicate b ()) [] tmp2
  let c4 := negCfg (.modU .pronto) cur true same input output u v
    (List.replicate (r + 1) ()) rv (() :: List.replicate (b - (r + 1) - 1) ()) cv
    (List.replicate b ()) [] tmp2
  let h1 := negRun (a := c0) (b := c1) (n := 1) (by
    simp [c0, c1, negTick, negCfg, negM, negM.modUStmt, Turing.TM2.step, Turing.TM2.stepAux, flip,
      List.replicate_succ]
    funext k
    cases k <;> rfl)
  let h2 := negRun (a := c1) (b := c2) (n := 1) (by
    simp [c1, c2, negTick, negCfg, negM, negM.modUStmt, negTest, Turing.TM2.step, Turing.TM2.stepAux, flip]
    funext k
    cases k <;> rfl)
  let h3 := negRun (a := c2) (b := c3) (n := 1) (by
    simp [c2, c3, negTick, negCfg, negM, negM.modUStmt, negTest, Turing.TM2.step, Turing.TM2.stepAux, flip]
    funext k
    cases k <;> rfl)
  let h4 := negRun (a := c3) (b := c4) (n := 1) (by
    simp [c3, c4, negTick, negCfg, negM, negM.modUStmt, Turing.TM2.step, Turing.TM2.stepAux, flip]
    funext k
    cases k <;> rfl)
  let h5 := negRun (a := c4) (b := negCfg .esperaU cur true same input output u v
      (List.replicate (r + 1) ()) rv (() :: List.replicate (b - (r + 1) - 1) ()) cv
      (List.replicate b ()) [] tmp2) (n := 1) (by rfl)
  let full := EvalsToInTime.trans (Turing.TM2.step negM) _ _ _ _ _
    (EvalsToInTime.trans (Turing.TM2.step negM) _ _ _ _ _
      (EvalsToInTime.trans (Turing.TM2.step negM) _ _ _ _ _
        (EvalsToInTime.trans (Turing.TM2.step negM) _ _ _ _ _ h1 h2) h3) h4) h5
  simpa [c0, List.replicate_succ] using full

end Fronteira418

#print axioms Fronteira418.modU_sem_envolvente
