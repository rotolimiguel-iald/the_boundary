import TGLExt.Fronteira418.CasaSemDiagonalEmNP

/-!
# O leitor da casa: a resposta lida da própria fórmula, e a parede dele (peça do Qwen, v419; absorvida em 31/12/2026)

Origem: commits `aa977f3` e `222f557` da branch local `v419-pecas` do Qwen (21–22/12/2026), nunca
enviados. O rascunho prometia `D : TM2ComputableInPolyTime codificaSoFormula codificaSaida decideSAT`
sobre a casa, mas: (i) a máquina não estava no arquivo; (ii) os parâmetros eram «lidos» de uma
constante (`cotasDaFita f` ignorava `f`); (iii) o teorema principal tomava como hipótese que essa
constante desse `(p, b)`. Aqui, o que é verdade fica em teorema e o resto vira parede:

* `pombosDaFita`, `buracosDaFita`: `p` e `b` lidos da FÓRMULA (número de cláusulas só de afirmações;
  comprimento da primeira cláusula); `leC f := verificaNaFita f (bitsDaCasa (pombos f) (buracos f))`;
* ★ `bit_da_testemunha_fixa`: na casa, `decideSAT = verificaNaFita casa (bitsDaCasa p b)`, para todo `p`, `b`;
* ★★ `leC_da_casa`: na casa, o leitor escreve o bit público, para todo `p` e `b`, SEM hipótese;
* ★ PAREDE `o_leitor_da_casa_nao_e_o_decisor`: fora da casa o leitor erra (`[[¬x₀]]` tem Nome e ele
  responde não). Um leitor que lê os parâmetros de uma família promessa não é o decisor de toda fórmula.

A máquina TM2 de `leC` não está construída aqui; e, construída, pela parede acima ela decide só a
família. `AFronteira` segue [OPEN].

Sem sorry, sem axioma novo.
-/
set_option autoImplicit false
noncomputable section

namespace Fronteira418

open TGLExt.APonteAoTM2 TGLExt.AFronteiraNaLinguaClassica

/-- Os pombos lidos da fórmula: o número de cláusulas só de afirmações. -/
def pombosDaFita (f : List (List (ℕ × Bool))) : ℕ := (f.filter fun C => C.all fun l => l.2).length
/-- Os buracos lidos da fórmula: o comprimento da primeira cláusula. -/
def buracosDaFita (f : List (List (ℕ × Bool))) : ℕ := (f.head?.map List.length).getD 0
/-- A testemunha que o leitor monta a partir da própria fórmula. -/
def testemunhaDaFita (f : List (List (ℕ × Bool))) : List Bool := bitsDaCasa (pombosDaFita f) (buracosDaFita f)
/-- ★ O leitor da casa: verificar a fórmula contra a testemunha montada dela mesma. Função pública,
total, que só olha a fórmula. -/
def leC (f : List (List (ℕ × Bool))) : Bool := verificaNaFita f (testemunhaDaFita f)

/-- ★ A ponte booleana da testemunha fixa: o bit público da casa é a resposta do verificador sobre
`bitsDaCasa p b`, para todo `p` e `b`. -/
theorem bit_da_testemunha_fixa (p b : ℕ) :
    decideSAT (casaSemDiagonal (p, b)) = verificaNaFita (casaSemDiagonal (p, b)) (bitsDaCasa p b) := by
  rw [decideSAT_casa_com_certificado]
  by_cases h : p ≤ b
  · rw [decide_eq_true h]
    exact (a_testemunha_da_casa_passa p b h).symm
  · rw [decide_eq_false h]
    cases hv : verificaNaFita (casaSemDiagonal (p, b)) (bitsDaCasa p b)
    · rfl
    · exact absurd ⟨_, hv⟩ (a_casa_nao_tem_nome_quando_falta_espaco p b (by omega))

/-- Na casa, os pombos lidos são exatamente `p`. -/
theorem pombos_da_casa (p b : ℕ) : pombosDaFita (casaSemDiagonal (p, b)) = p := by
  simp only [pombosDaFita, casaSemDiagonal]
  rw [List.filter_append, List.length_append]
  have h1 : (positivosPHPSerial p b).filter (fun C => C.all fun l => l.2) = positivosPHPSerial p b := by
    rw [List.filter_eq_self]
    intro C hC
    obtain ⟨i, _, rfl⟩ := mem_positivosPHPSerial.mp hC
    simp [blocoPHPSerial]
  have h2 : (paresNegativosSemDiagonal (p * b) b).filter (fun C => C.all fun l => l.2) = [] := by
    rw [List.filter_eq_nil_iff]
    intro C hC
    obtain ⟨u, v, _, _, _, _, rfl⟩ := mem_paresNegativosSemDiagonal.mp hC
    simp
  rw [h1, h2, List.length_nil, Nat.add_zero, positivosPHPSerial, List.length_map, List.length_range]

/-- Na casa com ao menos um pombo, os buracos lidos são exatamente `b`. -/
theorem buracos_da_casa {p b : ℕ} (hp : 1 ≤ p) : buracosDaFita (casaSemDiagonal (p, b)) = b := by
  obtain ⟨q, rfl⟩ : ∃ q, p = q + 1 := ⟨p - 1, by omega⟩
  simp [buracosDaFita, casaSemDiagonal, positivosPHPSerial, List.range_succ_eq_map, blocoPHPSerial]

/-- Sem pombos, a casa é a fórmula vazia. -/
theorem a_casa_vazia (b : ℕ) : casaSemDiagonal (0, b) = [] := by
  simp [casaSemDiagonal, positivosPHPSerial, paresNegativosSemDiagonal]

/-- A fórmula vazia tem Nome. -/
theorem a_formula_vazia_tem_nome : decideSAT [] = true := by
  have : satisfazivel [] := ⟨[], rfl⟩
  simp [decideSAT, this]

/-- ★★ Na casa, o leitor escreve o bit público, para todo `p` e `b`, sem hipótese. -/
theorem leC_da_casa (p b : ℕ) : leC (casaSemDiagonal (p, b)) = decideSAT (casaSemDiagonal (p, b)) := by
  rcases Nat.eq_zero_or_pos p with rfl | hp
  · rw [a_casa_vazia, a_formula_vazia_tem_nome]
    rfl
  · unfold leC testemunhaDaFita
    rw [pombos_da_casa, buracos_da_casa hp, bit_da_testemunha_fixa]

/-- PAREDE (a): fora da casa o leitor erra — a fórmula `[[¬x₀]]` tem Nome, e o leitor responde não
(lê zero pombos e monta a testemunha vazia). -/
theorem o_leitor_da_casa_erra_fora_dela :
    leC [[(0, false)]] = false ∧ decideSAT [[(0, false)]] = true := by
  refine ⟨rfl, ?_⟩
  have : satisfazivel [[(0, false)]] := ⟨[false], rfl⟩
  simp [decideSAT, this]

/-- ★ PAREDE: o leitor da casa não é o decisor. Ler os parâmetros da família não decide a fórmula
qualquer; `AFronteira` não se move. -/
theorem o_leitor_da_casa_nao_e_o_decisor : ¬ ∀ f, leC f = decideSAT f := by
  intro h
  have := h [[(0, false)]]
  rw [o_leitor_da_casa_erra_fora_dela.1, o_leitor_da_casa_erra_fora_dela.2] at this
  exact Bool.false_ne_true this

/-- O leitor da casa responde o cartão: `leC (casa (p, b)) = decide (p ≤ b)`. -/
theorem leC_e_o_cartao (p b : ℕ) : leC (casaSemDiagonal (p, b)) = decide (p ≤ b) := by
  rw [leC_da_casa, decideSAT_casa_com_certificado]

end Fronteira418

#print axioms Fronteira418.bit_da_testemunha_fixa
#print axioms Fronteira418.leC_da_casa
#print axioms Fronteira418.leC_e_o_cartao
#print axioms Fronteira418.o_leitor_da_casa_nao_e_o_decisor
