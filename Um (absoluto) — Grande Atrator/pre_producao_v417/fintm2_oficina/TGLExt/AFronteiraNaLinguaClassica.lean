import Mathlib

/-! MOLDE DA OFICINA (só para a compilação rápida; NÃO vai ao kernel): cópia literal das três
definições do kernel de que `OEspelhoNaFronteira` depende. -/

namespace TGLExt.APonteAoTM2

def verificaNaFita (φf : List (List (ℕ × Bool))) (bits : List Bool) : Bool :=
  φf.all fun C => C.any fun p => (bits[p.1]? == some p.2)

end TGLExt.APonteAoTM2

namespace TGLExt.AFronteiraNaLinguaClassica

open TGLExt.APonteAoTM2

def satisfazivel (f : List (List (ℕ × Bool))) : Prop := ∃ bs : List Bool, verificaNaFita f bs = true

open Classical in
noncomputable def decideSAT (f : List (List (ℕ × Bool))) : Bool := decide (satisfazivel f)

end TGLExt.AFronteiraNaLinguaClassica
