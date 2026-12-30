import TGLExt.OProjetorNosNomes
import TGLExt.APrimitivaNaFita

set_option autoImplicit false

/-!
# O puxão computacional medido a partir de um Nome

O Nome de referência `s` determina a fórmula `palavra s`, de posto um. Em uma cláusula `C`, o
puxão é o número de letras em que a palavra atual `w` difere de `s`, dividido por `|C|`. Esse custo
é o da fórmula formada pelas unidades de `s` em `C`: zero exatamente no chão do Nome de referência.
-/

namespace TGLExt.OPuxaoDoNome

open TGLExt TGLExt.TraducaoTuring TGLExt.AContagemEACarga Cube418
open TGLExt.OProjetorNosNomes TGLExt.APrimitivaNaFita

/-- As unidades que fixam, em `C`, os valores do Nome de referência `s`. -/
def unidadesDoNome {n : ℕ} (s : Assignment n) (C : Clausula n) : CNF n :=
  C.map fun l => [⟨l.var, s l.var⟩]

/-- As discordâncias entre a palavra atual e o Nome de referência dentro da cláusula. -/
def discordancias {n : ℕ} (s w : Assignment n) (C : Clausula n) : ℕ :=
  C.countP fun l => w l.var != s l.var

/-- O puxão computacional: a fração de letras da cláusula que difere do Nome. -/
noncomputable def puxaoDoNome {n : ℕ} (s w : Assignment n) (C : Clausula n) : ℝ :=
  (discordancias s w C : ℝ) / C.length

/-- O Nome escrito por inteiro tem projetor de posto um. -/
theorem o_nome_de_referencia_tem_posto_um {n : ℕ} (s : Assignment n) :
    (projetor (palavra s)).rank = 1 := by
  rw [o_posto_do_projetor, a_palavra_escrita_tem_posto_um]

/-- O Nome de referência é um estado puro: traço um, posto um e idempotência. -/
theorem o_nome_de_referencia_e_estado_puro {n : ℕ} (s : Assignment n) :
    (projetor (palavra s)).trace = 1 ∧ (projetor (palavra s)).rank = 1 ∧
      projetor (palavra s) * projetor (palavra s) = projetor (palavra s) := by
  refine ⟨?_, o_nome_de_referencia_tem_posto_um s, o_projetor_e_idempotente _⟩
  rw [o_traco_do_projetor, a_palavra_escrita_tem_posto_um]
  norm_num

/-- No qubit, o Nome de referência é um estado puro da esfera de Bloch. -/
theorem o_nome_qubit_e_estado_puro (s : Assignment 1) :
    (projetor (palavra s)).trace = 1 ∧ (projetor (palavra s)).rank = 1 ∧
      projetor (palavra s) * projetor (palavra s) = projetor (palavra s) :=
  o_nome_de_referencia_e_estado_puro s

/-- O custo das unidades do Nome conta exatamente as discordâncias. -/
theorem custo_unidades_discordancias {n : ℕ} (s w : Assignment n) :
    ∀ C : Clausula n, custoCNF (unidadesDoNome s C) w = discordancias s w C := by
  intro C
  induction C with
  | nil => rfl
  | cons l C ih =>
      rw [show unidadesDoNome s (l :: C) = [⟨l.var, s l.var⟩] :: unidadesDoNome s C from rfl]
      rw [custoCNF_cons, ih]
      unfold discordancias
      rw [List.countP_cons]
      by_cases h : w l.var = s l.var <;> simp [satisfeita, Literal.vale, h]

/-- O puxão é o custo da fórmula de unidades do Nome na cláusula. -/
theorem puxao_eq_custo {n : ℕ} (s w : Assignment n) (C : Clausula n) :
    puxaoDoNome s w C = (custoCNF (unidadesDoNome s C) w : ℝ) / C.length := by
  unfold puxaoDoNome
  rw [custo_unidades_discordancias]

/-- Uma cláusula violada por `w` e cumprida por `s` tem ao menos uma unidade violada. -/
theorem um_custo_da_unidade {n : ℕ} {s w : Assignment n} {C : Clausula n}
    (hw : satisfeita C w = false) (hs : satisfeita C s = true) :
    1 ≤ custoCNF (unidadesDoNome s C) w := by
  obtain ⟨l, hlC, hl⟩ := List.any_eq_true.mp hs
  have hls : s l.var = l.pos := by simpa [Literal.vale] using hl
  have hne : custoCNF (unidadesDoNome s C) w ≠ 0 := by
    intro hz
    have hall := (custoCNF_zero_sse _ _).mp hz
    have hu := hall [⟨l.var, s l.var⟩]
      (List.mem_map.mpr ⟨l, hlC, rfl⟩)
    have hsame : w l.var = s l.var := by simpa [satisfeita, Literal.vale] using hu
    have hwtrue : satisfeita C w = true := by
      apply List.any_eq_true.mpr
      exact ⟨l, hlC, by simp [Literal.vale, hsame, hls]⟩
    rw [hw] at hwtrue
    exact Bool.noConfusion hwtrue
  exact Nat.one_le_iff_ne_zero.mpr hne

/-- O puxão é pelo menos `1/|C|`; a igualdade ocorre quando só uma letra difere. -/
theorem puxao_pelo_menos_um_sobre_k {n : ℕ} {s w : Assignment n} {C : Clausula n}
    (hw : satisfeita C w = false) (hs : satisfeita C s = true) :
    (1 / C.length : ℝ) ≤ puxaoDoNome s w C := by
  rw [puxao_eq_custo]
  have hc := um_custo_da_unidade hw hs
  have hlen : 0 < C.length := by
    obtain ⟨l, hlC, _⟩ := List.any_eq_true.mp hs
    exact List.length_pos_of_mem hlC
  apply div_le_div_of_nonneg_right (by exact_mod_cast hc)
  positivity

/-- O puxão zero é exatamente o chão do Nome de referência na cláusula. -/
theorem puxao_zero_sse_chao {n : ℕ} (s w : Assignment n) (C : Clausula n)
    (hs : satisfeita C s = true) :
    puxaoDoNome s w C = 0 ↔ ∀ l ∈ C, w l.var = s l.var := by
  rw [puxao_eq_custo]
  have hlen : 0 < C.length := by
    obtain ⟨l, hlC, _⟩ := List.any_eq_true.mp hs
    exact List.length_pos_of_mem hlC
  have hden : (C.length : ℝ) ≠ 0 := by exact_mod_cast (Nat.ne_of_gt hlen)
  field_simp [hden]
  simp only [mul_zero, Nat.cast_eq_zero]
  rw [custoCNF_zero_sse]
  constructor
  · intro h l hlC
    have hu := h [⟨l.var, s l.var⟩] (List.mem_map.mpr ⟨l, hlC, rfl⟩)
    simpa [satisfeita, Literal.vale] using hu
  · intro h D hD
    obtain ⟨l, hlC, rfl⟩ := List.mem_map.mp hD
    simp [satisfeita, Literal.vale, h l hlC]

/-- Em cada letra, o mínimo entre as duas faces chega ao chão; por isso a Legendre em zero zera. -/
theorem legendre_da_letra_do_nome {n : ℕ} (s w : Assignment n) (l : Literal n) :
    legendreDaLetra (fun b =>
      (custoCNF (unidadesDoNome s [l]) (Function.update w l.var b) : ℝ)) 0 = 0 := by
  let f := fun b => (custoCNF (unidadesDoNome s [l]) (Function.update w l.var b) : ℝ)
  have hmin : min (f true) (f false) = 0 := by
    cases hs : s l.var <;>
      simp [f, unidadesDoNome, custoCNF, satisfeita, Literal.vale, Function.update, hs]
  have h := o_minimo_e_menos_o_legendre_em_zero f
  rw [hmin] at h
  exact neg_eq_zero.mp h.symm

#print axioms o_nome_de_referencia_tem_posto_um
#print axioms o_nome_de_referencia_e_estado_puro
#print axioms o_nome_qubit_e_estado_puro
#print axioms custo_unidades_discordancias
#print axioms puxao_eq_custo
#print axioms um_custo_da_unidade
#print axioms puxao_pelo_menos_um_sobre_k
#print axioms puxao_zero_sse_chao
#print axioms legendre_da_letra_do_nome

end TGLExt.OPuxaoDoNome
