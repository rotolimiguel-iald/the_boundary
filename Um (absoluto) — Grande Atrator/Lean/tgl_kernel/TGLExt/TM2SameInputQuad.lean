import TGLExt.CLRSLean.Chapter_34.Section_34_4_NP_Completeness_Proofs.PolyBuilder.FixedPairSameInputConcat
import TGLExt.CLRSLean.Chapter_34.Section_34_4_NP_Completeness_Proofs.GeneralCircuit.Encoding

set_option autoImplicit false

noncomputable section

namespace TGLExt.TM2SameInputQuad

open CLRS CLRS.Chapter34
open CLRS.Chapter34.Turing.PolyBuilder

/-- Os nove símbolos de circuito recebem códigos distintos em dois símbolos unários. -/
def encodeCircuito : CircuitSym → UnaryFrameSym × UnaryFrameSym
  | .inputMark => (.tick, .tick)
  | .constFalseMark => (.tick, .separator)
  | .constTrueMark => (.tick, .frameEnd)
  | .notMark => (.separator, .tick)
  | .andMark => (.separator, .separator)
  | .orMark => (.separator, .frameEnd)
  | .outputMark => (.frameEnd, .tick)
  | .argMark => (.frameEnd, .separator)
  | .endMark => (.frameEnd, .frameEnd)

/-- Decodificador com um valor arbitrário fora dos nove códigos válidos. -/
def decodeCircuito : UnaryFrameSym → UnaryFrameSym → CircuitSym
  | .tick, .tick => .inputMark
  | .tick, .separator => .constFalseMark
  | .tick, .frameEnd => .constTrueMark
  | .separator, .tick => .notMark
  | .separator, .separator => .andMark
  | .separator, .frameEnd => .orMark
  | .frameEnd, .tick => .outputMark
  | .frameEnd, .separator => .argMark
  | .frameEnd, .frameEnd => .endMark

/-- O codec de circuito é inversível à esquerda. -/
theorem decodeCircuito_encodeCircuito (s : CircuitSym) :
    decodeCircuito (encodeCircuito s).1 (encodeCircuito s).2 = s := by
  cases s <;> rfl

/-- Codificação em quatro símbolos, por duas expansões fixas sucessivas. -/
def quadEncode {Ω : Type} (encode : Ω → CircuitSym × CircuitSym) (input : List Ω) :
    List UnaryFrameSym :=
  fixedPairEncode encodeCircuito (fixedPairEncode encode input)

/-- Decodificação em quatro símbolos, na ordem inversa. -/
def quadDecode {Ω : Type} (decode : CircuitSym → CircuitSym → Ω)
    (input : List UnaryFrameSym) : List Ω :=
  fixedPairDecode decode (fixedPairDecode decodeCircuito input)

@[simp] theorem quadEncode_append {Ω : Type} (encode : Ω → CircuitSym × CircuitSym)
    (left right : List Ω) :
    quadEncode encode (left ++ right) = quadEncode encode left ++ quadEncode encode right := by
  simp [quadEncode]

/-- O codec quádruplo recupera exatamente a palavra original. -/
theorem quadDecode_quadEncode {Ω : Type} (encode : Ω → CircuitSym × CircuitSym)
    (decode : CircuitSym → CircuitSym → Ω)
    (hleft : ∀ s, decode (encode s).1 (encode s).2 = s) (input : List Ω) :
    quadDecode decode (quadEncode encode input) = input := by
  simp [quadDecode, quadEncode, decodeCircuito_encodeCircuito, hleft]

/-- Duas saídas sobre a mesma entrada podem ser concatenadas usando o codec quádruplo. -/
noncomputable def sameInputQuad_computableInPolyTime
    {α Γ Ω : Type} [Fintype Γ] [Fintype Ω] {inputEncoding : α → List Γ}
    (encode : Ω → CircuitSym × CircuitSym) (decode : CircuitSym → CircuitSym → Ω)
    (hleft : ∀ s, decode (encode s).1 (encode s).2 = s)
    {left right : α → List Ω}
    (M₁ : Turing.TM2ComputableInPolyTime inputEncoding id left)
    (M₂ : Turing.TM2ComputableInPolyTime inputEncoding id right) :
    Turing.TM2ComputableInPolyTime inputEncoding id
      (fun input => left input ++ right input) := by
  let encΩ := fixedPairEncode_computableInPolyTime encode
  let encC := fixedPairEncode_computableInPolyTime encodeCircuito
  let left₁ := Classical.choice (Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch M₁ encΩ)
  let right₁ := Classical.choice (Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch M₂ encΩ)
  let left₂ := Classical.choice (Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch left₁ encC)
  let right₂ := Classical.choice (Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch right₁ encC)
  let joined := unaryFrameSameInputConcat_computableInPolyTime left₂ right₂
  let decC := fixedPairDecode_computableInPolyTime decodeCircuito
  let decΩ := fixedPairDecode_computableInPolyTime decode
  let decoded₁ := Classical.choice
    (Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch joined decC)
  let decoded₂ := Classical.choice
    (Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch decoded₁ decΩ)
  exact
    { tm := decoded₂.tm
      inputAlphabet := decoded₂.inputAlphabet
      outputAlphabet := decoded₂.outputAlphabet
      time := decoded₂.time
      outputsFun := fun input => by
        have run := decoded₂.outputsFun input
        have hsemantic :
            quadDecode decode (quadEncode encode (left input) ++ quadEncode encode (right input)) =
              left input ++ right input := by
          rw [← quadEncode_append]
          exact quadDecode_quadEncode encode decode hleft (left input ++ right input)
        simp only [quadDecode, quadEncode] at hsemantic
        simp only [Function.comp_def, id_eq] at run
        rw [hsemantic] at run
        simpa only [Function.comp_def, id_eq] using run }

#print axioms TGLExt.TM2SameInputQuad.quadDecode_quadEncode
#print axioms TGLExt.TM2SameInputQuad.sameInputQuad_computableInPolyTime

end TGLExt.TM2SameInputQuad
