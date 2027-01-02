import TGLExt.Kimi.AParidadeDasExtensoes
import TGLExt.Kimi.AClasseDoNomeUnicoNaFita
import TGLExt.Kimi.AEstimadorNaFita

set_option autoImplicit false

/-!
# A paridade das extensões na fita

A ponte entre a extensão crua e os Nomes tipados preserva a testemunha escolhida.  Na ida, ela é lida
na palavra `u ++ q`; na volta, o sufixo é obtido diretamente da atribuição tipada.  A realização por
TM2 aparece somente como hipótese de uma implicação, sem afirmar que tal máquina existe.
-/

namespace TGLExt.Kimi.AParidadeDasExtensoesNaFita

open Turing
open TGLExt TGLExt.TraducaoTuring
open TGLExt.PonteCookLevin TGLExt.APonteAoTM2 TGLExt.AFronteiraNaLinguaClassica
open TGLExt.ADerivadaNoZeroELocal
open TGLExt.Kimi.AParidadeDoNomeUnico
open TGLExt.Kimi.AParidadeDasExtensoes
open TGLExt.Kimi.AClasseDoNomeUnicoNaFita
open TGLExt.Kimi.AEstimadorNaFita

/-- Uma extensão crua é exatamente um Nome tipado que estende o prefixo. -/
theorem extensao_sse_nome_tipado (f : FormulaCrua) (u : List Bool) :
    Extensao (f, u) ↔ ∃ x : Fin (nomesDaFita f) → Bool,
      custoCNF (paraCNF f) x = 0 ∧ EstendePrefixo u x := by
  constructor
  · rintro ⟨q, hq⟩
    let w := u ++ q
    let x : Fin (nomesDaFita f) → Bool := fun i => (w[i.val]?).getD false
    have hw : verificaNaFita f w = true := hq
    have hw' : ∀ C ∈ f, ∃ p ∈ C, w[p.1]? = some p.2 := by
      unfold verificaNaFita at hw
      rw [List.all_eq_true] at hw
      intro C hC
      have hCw := hw C hC
      rw [List.any_eq_true] at hCw
      obtain ⟨p, hp, hpw⟩ := hCw
      exact ⟨p, hp, by simpa using hpw⟩
    refine ⟨x, ?_, ?_⟩
    · rw [custoCNF_zero_sse]
      intro C' hC'
      unfold paraCNF at hC'
      obtain ⟨C, hC, rfl⟩ := List.mem_map.mp hC'
      obtain ⟨p, hp, hpw⟩ := hw' C hC
      unfold satisfeita
      rw [List.any_eq_true]
      refine ⟨⟨comoNome _ (nomesDaFita_pos f) p.1, p.2⟩,
        List.mem_map.mpr ⟨p, hp, rfl⟩, ?_⟩
      have hnome : (comoNome _ (nomesDaFita_pos f) p.1).val = p.1 :=
        comoNome_val (nomesDaFita_pos f) (indice_na_fita f hC hp)
      simp [Literal.vale, x, hnome, hpw]
    · intro i hi
      have hwi : w[i.val]? = some (u[i.val]'hi) := by
        unfold w
        rw [List.getElem?_append_left hi]
        exact List.getElem?_eq_some_iff.mpr ⟨hi, rfl⟩
      simp [x, hwi]
  · rintro ⟨x, hx, hpref⟩
    refine ⟨(List.ofFn x).drop u.length, ?_⟩
    have hxall := (custoCNF_zero_sse (paraCNF f) x).mp hx
    unfold verificaNaFita
    rw [List.all_eq_true]
    intro C hC
    have hsat := hxall
      (C.map fun p => (⟨comoNome _ (nomesDaFita_pos f) p.1, p.2⟩ :
        Literal (nomesDaFita f))) (List.mem_map.mpr ⟨C, hC, rfl⟩)
    unfold satisfeita at hsat
    rw [List.any_eq_true] at hsat
    obtain ⟨l, hl, hlv⟩ := hsat
    obtain ⟨p, hp, rfl⟩ := List.mem_map.mp hl
    have hi : p.1 < nomesDaFita f := indice_na_fita f hC hp
    simp only [Literal.vale, beq_iff_eq] at hlv
    have hnome : comoNome _ (nomesDaFita_pos f) p.1 = ⟨p.1, hi⟩ :=
      Fin.ext (comoNome_val _ hi)
    have hxp : x ⟨p.1, hi⟩ = p.2 := by
      rw [← hnome]
      exact hlv
    rw [List.any_eq_true]
    refine ⟨p, hp, ?_⟩
    by_cases hu : p.1 < u.length
    · have hup : u[p.1] = p.2 := (hpref ⟨p.1, hi⟩ hu).symm.trans hxp
      have hbit : u[p.1]? = some p.2 := List.getElem?_eq_some_iff.mpr ⟨hu, hup⟩
      rw [List.getElem?_append_left hu]
      simpa only [beq_iff_eq] using hbit
    · have hle : u.length ≤ p.1 := by omega
      rw [List.getElem?_append_right hle, List.getElem?_drop]
      have hidx : u.length + (p.1 - u.length) = p.1 := by omega
      rw [hidx, List.getElem?_ofFn, dif_pos hi]
      simp [hxp]

/-- O decisor funcional das extensões dado pela paridade da CNF com o prefixo. -/
def dParidadeExtensao (z : FormulaCrua × List Bool) : Bool :=
  reconhecedorDaParidade _ (paraCNF z.1 ++ prefixoCNF z.2)

/-- Sob a promessa de no máximo um Nome, a paridade reconhece exatamente as extensões cruas. -/
theorem extensao_sse_dParidadeExtensao (f : FormulaCrua) (u : List Bool)
    (hf : NoMaximoUmNome f) :
    Extensao (f, u) ↔ dParidadeExtensao (f, u) = true := by
  unfold dParidadeExtensao
  exact (extensao_sse_nome_tipado f u).trans (paridade_das_extensoes (paraCNF f) u hf).symm

/-- Uma TM2 polinomial fornecida para o decisor da paridade produz o alvo restrito do Nome único. -/
theorem alvo_do_nome_unico_de_tm2_da_paridade_das_extensoes
    (D : TM2ComputableInPolyTime codificaEntrada (fun b : Bool => [b]) dParidadeExtensao) :
    AlvoDoEstimadorDoNomeUnico :=
  alvo_do_nome_unico_de_decisor_das_extensoes dParidadeExtensao D
    (fun f u hf => extensao_sse_dParidadeExtensao f u hf)

#print axioms extensao_sse_nome_tipado
#print axioms extensao_sse_dParidadeExtensao
#print axioms alvo_do_nome_unico_de_tm2_da_paridade_das_extensoes

end TGLExt.Kimi.AParidadeDasExtensoesNaFita
