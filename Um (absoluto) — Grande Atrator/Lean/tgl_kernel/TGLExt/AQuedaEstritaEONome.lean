import TGLExt.Kimi.OComprimentoDaQuedaPorGradiente

set_option autoImplicit false

/-!
# A queda estrita e o Nome

Existe uma transição de queda estrita do custo se e somente se a fórmula tem Nome. Havendo Nome, há uma
transição de queda estrita que chega ao chão num só passo. O tipo `GradienteComPosto φ` tem habitante
se e somente se a fórmula tem Nome; no pombo cinco por quatro, ele é vazio.

O prazo linear da queda não é custo de fita: a transição é uma função das palavras nas palavras, e o
teorema não diz como calculá-la. A fronteira (`AFronteira`) segue [OPEN].
-/

namespace TGLExt.AQuedaEstritaEONome

open TGLExt TGLExt.TraducaoTuring Cube418 Matrix
open TGLExt.OComprimentoDaQuedaPorGradiente
open Fronteira418.QWEN

/-- Uma queda estrita dá Nome: do chão alcançado lê-se a palavra que cumpre toda cláusula. -/
theorem a_queda_estrita_da_nome {n : ℕ} (φ : CNF n) (passo : Assignment n → Assignment n)
    (hQ : QuedaEstrita φ passo) : SAT φ := by
  obtain ⟨k, -, hz⟩ := a_queda_encontra_o_chao φ passo hQ (fun _ => false)
  exact ⟨passo^[k] (fun _ => false), (custoCNF_zero_sse _ _).mp hz⟩

/-- Havendo Nome, a transição constante no Nome é queda estrita e chega ao chão num passo. -/
theorem o_nome_da_queda_estrita_de_um_passo {n : ℕ} (φ : CNF n) (hs : SAT φ) :
    ∃ passo : Assignment n → Assignment n,
      QuedaEstrita φ passo ∧ ∀ w, custoCNF φ (passo w) = 0 := by
  obtain ⟨x, hx⟩ := hs
  have h0 : custoCNF φ x = 0 := (custoCNF_zero_sse _ _).mpr hx
  refine ⟨fun _ => x, ?_, fun _ => h0⟩
  intro w hpos
  show custoCNF φ x < custoCNF φ w
  rw [h0]
  exact hpos

/-- Há queda estrita se e somente se há Nome. -/
theorem ha_queda_estrita_sse_ha_nome {n : ℕ} (φ : CNF n) :
    (∃ passo : Assignment n → Assignment n, QuedaEstrita φ passo) ↔ SAT φ := by
  constructor
  · rintro ⟨passo, hQ⟩
    exact a_queda_estrita_da_nome φ passo hQ
  · intro hs
    obtain ⟨passo, hQ, -⟩ := o_nome_da_queda_estrita_de_um_passo φ hs
    exact ⟨passo, hQ⟩

/-- O vetor de uma só palavra é normalizado. -/
theorem o_vetor_de_uma_palavra_e_normalizado {n : ℕ} (x : Assignment n) :
    star (fun y : Assignment n => if y = x then (1 : ℂ) else 0) ⬝ᵥ
      (fun y : Assignment n => if y = x then (1 : ℂ) else 0) = 1 := by
  classical
  simp [dotProduct, Pi.star_apply, apply_ite]

/-- O gradiente com posto tem habitante se e somente se a fórmula tem Nome. -/
theorem o_gradiente_com_posto_existe_sse_ha_nome {n : ℕ} (φ : CNF n) :
    Nonempty (GradienteComPosto φ) ↔ SAT φ := by
  constructor
  · rintro ⟨G⟩
    exact a_queda_estrita_da_nome φ G.passo G.queda
  · intro hs
    obtain ⟨passo, hQ, -⟩ := o_nome_da_queda_estrita_de_um_passo φ hs
    exact ⟨⟨fun y => if y = (fun _ => false) then (1 : ℂ) else 0,
      o_vetor_de_uma_palavra_e_normalizado _, passo, hQ⟩⟩

/-- No pombo cinco por quatro não há gradiente com posto. -/
theorem no_pombo_nao_ha_gradiente_com_posto :
    IsEmpty (GradienteComPosto (phpVerdadeira 5 4)) := by
  refine ⟨fun G => ?_⟩
  exact (phpVerdadeira_sem_nome (by norm_num))
    ((o_gradiente_com_posto_existe_sse_ha_nome _).mp ⟨G⟩)

/-- O vetor do gradiente não entra na queda: trocar o vetor por outro normalizado dá outro gradiente
    com a mesma transição. -/
theorem o_vetor_nao_entra_na_queda {n : ℕ} {φ : CNF n} (G : GradienteComPosto φ)
    (v : Assignment n → ℂ) (hv : star v ⬝ᵥ v = 1) :
    ∃ G' : GradienteComPosto φ, G'.vetor = v ∧ G'.passo = G.passo :=
  ⟨⟨v, hv, G.passo, G.queda⟩, rfl, rfl⟩

end TGLExt.AQuedaEstritaEONome
