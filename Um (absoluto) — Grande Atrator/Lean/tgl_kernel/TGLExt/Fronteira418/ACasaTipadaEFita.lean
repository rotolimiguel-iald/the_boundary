import TGLExt.Fronteira418.CasaSemDiagonalEmNP
import TGLExt.Fronteira418.QWEN.PombosFechamento

/-!
# A casa tipada e a fita crua (peça de transporte do Qwen, v419; absorvida em 31/12/2026)

Origem: commit `222f557` da branch local `v419-pecas` do Qwen (22/12/2026), nunca enviada. O rascunho
não fechava o comentário de abertura e trazia uma leitura falsa: que a casa sem diagonal seria «a casa
tipada com os pares repetidos colapsados por leitura». Não é: o par diagonal `¬u ∨ ¬u` é a cláusula
`¬u`, que muda o sentido (`QWEN.a_diagonal_muda_o_sentido`: com `1 ≤ p ≤ b`, a verdadeira tem Nome e
`phpCNF` não). Aqui a peça diz as duas junções certas, cada uma com a sua casa:

* `a_casa_tipada_e_a_juncao_com_diagonal`: `phpCNF p b`, lida pela ponte, é
  `positivosPHPSerial p b ++ paresNegativosSerial (p·b) b` — a casa COM a diagonal;
* ★ `a_casa_verdadeira_e_a_fita`: `QWEN.phpVerdadeira p b` (a casa de Haken, selada na v419), lida
  pela ponte, é literalmente `casaSemDiagonal (p, b)` — a casa SEM a diagonal desta cadeia.

Com a segunda, o cartão tipado do kernel (`QWEN.phpVerdadeira_tem_nome`, `phpVerdadeira_sem_nome`) e o
cartão na fita (`nome_da_casa`) falam da mesma fórmula, e toda parede já provada sobre
`ParedeDasMortes418.aEntradaDosPombos` vale para esta casa (ver `CasaLarguraConstante`).

Sem sorry, sem axioma novo. `AFronteira` segue [OPEN].
-/
set_option autoImplicit false
noncomputable section

namespace Fronteira418.ACasaTipadaEFita

open TGLExt.TraducaoTuring TGLExt.APonteAoTM2 TGLExt.AFronteiraNaLinguaClassica

/-- A ponte distribui a junção: mapa ponto a ponto. -/
theorem aFormulaNaFita_append {n : ℕ} (φ ψ : CNF n) :
    aFormulaNaFita (φ ++ ψ) = aFormulaNaFita φ ++ aFormulaNaFita ψ := by
  unfold aFormulaNaFita
  rw [List.map_append]

/-- Os positivos de `phpCNF`, levados à fita crua, são os positivos seriais. -/
theorem positivos_na_fita (p b : ℕ) :
    aFormulaNaFita (List.ofFn fun i : Fin p => blocoPHP (p := p) (b := b) i)
      = positivosPHPSerial p b :=
  (positivosPHPSerial_eq p b).symm

/-- O buraco de uma letra é o resto do índice. -/
theorem compPHP_val {p b : ℕ} (x : Fin (p * b)) : (compPHP x).val = x.val % b :=
  compPHP_val_mod x

/-- Os negativos de `phpCNF`, levados à fita crua, são os pares com a diagonal. -/
theorem negativos_na_fita (p b : ℕ) :
    aFormulaNaFita (negativosPHP p b) = paresNegativosSerial (p * b) b :=
  negativosPHPSerial_eq p b

/-- A junção com a diagonal: `phpCNF p b` lido pela ponte é a casa com o par `(u, u)` escrito como a
cláusula de letra repetida `[¬u, ¬u]`. -/
theorem a_casa_tipada_e_a_juncao_com_diagonal (p b : ℕ) :
    aFormulaNaFita (phpCNF p b)
      = positivosPHPSerial p b ++ paresNegativosSerial (p * b) b := by
  unfold phpCNF
  rw [aFormulaNaFita_append, positivos_na_fita]
  congr 1
  exact negativosPHPSerial_eq p b

/-- ★ A junção sem a diagonal: a casa verdadeira selada (`QWEN.phpVerdadeira`), lida pela ponte, é
literalmente a casa sem diagonal desta cadeia. -/
theorem a_casa_verdadeira_e_a_fita (p b : ℕ) :
    aFormulaNaFita (QWEN.phpVerdadeira p b) = casaSemDiagonal (p, b) := by
  show aFormulaNaFita (QWEN.phpVerdadeira p b) =
    positivosPHPSerial p b ++ paresNegativosSemDiagonal (p * b) b
  unfold QWEN.phpVerdadeira
  rw [aFormulaNaFita_append, positivos_na_fita]
  congr 1
  let n := p * b
  let vals : Fin n × Fin n → ℕ × ℕ := Prod.map Fin.val Fin.val
  have hvals : ((List.finRange n) ×ˢ (List.finRange n)).map vals =
      (List.range n) ×ˢ (List.range n) := by
    dsimp [vals]
    rw [map_product, finRange_val]
  unfold aFormulaNaFita paresNegativosSemDiagonal
  rw [List.map_filterMap]
  rw [← hvals, List.filterMap_map]
  apply List.filterMap_congr
  intro uv _
  by_cases h : compPHP (p := p) (b := b) uv.1 = compPHP uv.2 ∧ uv.1 ≠ uv.2
  · have hm : uv.1.val % b = uv.2.val % b ∧ uv.1.val ≠ uv.2.val := by
      refine ⟨?_, fun he => h.2 (Fin.ext he)⟩
      rw [← compPHP_val_mod uv.1, ← compPHP_val_mod uv.2, h.1]
    simp [h, hm, parNegativoPHP, vals]
  · have hm : ¬ (uv.1.val % b = uv.2.val % b ∧ uv.1.val ≠ uv.2.val) := by
      rintro ⟨he, hne⟩
      apply h
      refine ⟨?_, fun e => hne (congrArg Fin.val e)⟩
      apply Fin.ext
      rw [compPHP_val_mod, compPHP_val_mod]
      exact he
    simp [h, hm, vals]

/-- As faces da parte negativa (com ou sem diagonal) são sempre negações. -/
theorem negativos_sao_negativos (n b : ℕ) {C : List (ℕ × Bool)}
    (hC : C ∈ paresNegativosSerial n b) {l : ℕ × Bool} (hl : l ∈ C) : l.2 = false := by
  obtain ⟨u, v, _, _, _, rfl⟩ := mem_paresNegativosSerial.mp hC
  simp only [List.mem_cons, List.not_mem_nil, or_false] at hl
  rcases hl with rfl | rfl <;> rfl

/-- Os blocos positivos são todos afirmações. -/
theorem positivos_sao_afirmacoes (p b : ℕ) {C : List (ℕ × Bool)}
    (hC : C ∈ positivosPHPSerial p b) {l : ℕ × Bool} (hl : l ∈ C) : l.2 = true := by
  obtain ⟨i, _, rfl⟩ := mem_positivosPHPSerial.mp hC
  obtain ⟨j, _, rfl⟩ := mem_blocoPHPSerial.mp hl
  rfl

/-- A cláusula diagonal `[¬u, ¬u]` tem uma única letra: não liga `u` a vizinha nenhuma. (Ela não
acrescenta vizinho, mas muda o sentido: é a cláusula `¬u`.) -/
theorem diagonal_nao_da_vizinha (n : ℕ) (u : Fin n) :
    ∀ l ∈ ([(⟨u, false⟩ : Literal n), ⟨u, false⟩] : Clausula n), l.var = u := by
  intro l hl
  simp only [List.mem_cons, List.not_mem_nil, or_false] at hl
  rcases hl with rfl | rfl <;> rfl

end Fronteira418.ACasaTipadaEFita

#print axioms Fronteira418.ACasaTipadaEFita.positivos_na_fita
#print axioms Fronteira418.ACasaTipadaEFita.negativos_na_fita
#print axioms Fronteira418.ACasaTipadaEFita.a_casa_tipada_e_a_juncao_com_diagonal
#print axioms Fronteira418.ACasaTipadaEFita.a_casa_verdadeira_e_a_fita
#print axioms Fronteira418.ACasaTipadaEFita.diagonal_nao_da_vizinha
