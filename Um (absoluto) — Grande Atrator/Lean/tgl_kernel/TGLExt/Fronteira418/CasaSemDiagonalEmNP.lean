import TGLExt.Fronteira418.VerificadorValor
import TGLExt.PonteCookLevin

/-!
# A casa sem diagonal está em NP na máquina padrão (peça do Qwen, v419; absorvida em 31/12/2026)

Origem: commit `aec93bb` da branch local `v419-pecas` do Qwen (21/12/2026), nunca enviada. O rascunho
não compilava e trazia um enunciado falso: com a classe `1 ≤ p ∧ p ≤ b`, a casa `(0, b)` (fórmula
vazia, que tem Nome) ficava fora da classe mas com certificado aceito. A classe certa é `p ≤ b`. E a
cota do certificado, que o rascunho deixara quadrática com a linear «como exercício», está aqui linear,
como em `sat_em_np`.

`PombosCasaSemDiagonal` fechou o cartão: a casa sem diagonal tem Nome exatamente quando `p ≤ b`. Este
módulo leva a família à classe `EmNP` de `PonteCookLevin`:

* ★ `verificador_da_familia`: para TODA família `g : α → FormulaCrua`, a máquina selada de
  `SimTM2.verificacao_tm2_polinomial` verifica `g` sobre a junção `juntaNaFita` (transporte por
  definição: a junção da família É a `codificaEntrada` da máquina);
* ★ `a_testemunha_cabe_na_fita`: `p·b + 1 ≤` letras da fita da casa (cada literal custa ao menos
  uma letra, e os blocos têm `p·b` literais);
* ★★ `casa_em_np`: a família `(p, b) ↦ casa` com a pergunta `p ≤ b` está em `EmNP`, certificado
  limitado por `X`;
* ★ `nome_sse_certificado`, ★ `nome_sse_decisao`: ter Nome é ter certificado curto aceito, e isso é
  a comparação `p ≤ b`.

Nada aqui empurra `AFronteira`, que segue [OPEN]: é o piso verificável (NP), e a resposta desta família
é aritmética nos parâmetros. A dureza de resolução desta casa (Haken) é [KNOWN], fora do kernel.

Sem sorry, sem axioma novo.
-/
set_option autoImplicit false
noncomputable section

namespace Fronteira418

open TGLExt.APonteAoTM2 TGLExt.AFronteiraNaLinguaClassica TGLExt.PonteCookLevin

/-- A casa sem diagonal como família indexada por pares: `(p, b)` vai à fórmula crua da casa. -/
def casaSemDiagonal : ℕ × ℕ → FormulaCrua := fun pb =>
  positivosPHPSerial pb.1 pb.2 ++ paresNegativosSemDiagonal (pb.1 * pb.2) pb.2

/-- ★ A JUNÇÃO DE UMA FAMÍLIA É A ENTRADA DA MÁQUINA SELADA: o par na fita
`(fita da fórmula) ++ [sep] ++ bits` é literalmente a `codificaEntrada` da verificação. -/
theorem a_juncao_da_familia {α : Type} (g : α → FormulaCrua) (q : α × List Bool) :
    juntaNaFita (fun a => codificaFormula (g a)) Simbolo.sep bitNaFita q = codificaEntrada (g q.1, q.2) :=
  rfl

/-- ★ O VERIFICADOR DE TODA FAMÍLIA: a máquina selada de `SimTM2.verificacao_tm2_polinomial` calcula
`verificaNaFita (g a) w` sobre a junção da família, no mesmo polinômio. Nenhuma construção nova. -/
theorem verificador_da_familia {α : Type} (g : α → FormulaCrua) :
    Nonempty (Turing.TM2ComputableInPolyTime (juntaNaFita (fun a => codificaFormula (g a)) Simbolo.sep bitNaFita)
      (fun b : Bool => [b]) (fun q => verificaNaFita (g q.1) q.2)) := by
  obtain ⟨M⟩ := TGLExt.SimTM2.verificacao_tm2_polinomial
  exact ⟨{ toTM2ComputableAux := M.toTM2ComputableAux, time := M.time,
           outputsFun := fun q => M.outputsFun (g q.1, q.2) }⟩

/-- O verificador da casa: o caso `g = casaSemDiagonal`. -/
theorem verificador_da_casa :
    Nonempty (Turing.TM2ComputableInPolyTime
      (juntaNaFita (fun pb => codificaFormula (casaSemDiagonal pb)) Simbolo.sep bitNaFita)
      (fun b : Bool => [b]) (fun q => verificaNaFita (casaSemDiagonal q.1) q.2)) :=
  verificador_da_familia casaSemDiagonal

/-- O Nome da casa: tem Nome exatamente quando há espaço (`p ≤ b`), para todo `p` e `b`. -/
theorem nome_da_casa (p b : ℕ) : satisfazivel (casaSemDiagonal (p, b)) ↔ p ≤ b := by
  constructor
  · intro h
    by_contra hb
    exact a_casa_nao_tem_nome_quando_falta_espaco p b (by omega) h
  · intro hb
    exact a_casa_tem_nome_quando_espaco_ha p b hb

/-- Toda cláusula da casa usa índices `< p·b`: nenhum bit além de `p·b` é lido. -/
theorem indices_da_casa_lt (p b : ℕ) {C : List (ℕ × Bool)}
    (hC : C ∈ casaSemDiagonal (p, b)) {l : ℕ × Bool} (hl : l ∈ C) : l.1 < p * b := by
  rcases List.mem_append.mp hC with hpos | hneg
  · obtain ⟨i, hi, rfl⟩ := mem_positivosPHPSerial.mp hpos
    obtain ⟨j, hj, rfl⟩ := mem_blocoPHPSerial.mp hl
    exact indice_do_pombo_lt (⟨i, hi⟩ : Fin p) (⟨j, hj⟩ : Fin b)
  · obtain ⟨u, v, hu, hv, _, _, rfl⟩ := mem_paresNegativosSemDiagonal.mp hneg
    simp only [List.mem_cons, List.not_mem_nil, or_false] at hl
    rcases hl with rfl | rfl
    · exact hu
    · exact hv

/-- A testemunha aceita pode ser truncada a `p·b` bits. -/
theorem truncamento_preserva (p b : ℕ) (w : List Bool)
    (hw : verificaNaFita (casaSemDiagonal (p, b)) w = true) :
    verificaNaFita (casaSemDiagonal (p, b)) (List.take (p * b) w) = true := by
  rw [← VerificadorValor.verifica_truncada _ w (p * b) (fun C hC l hl => indices_da_casa_lt p b hC hl)]
  exact hw

/-- A testemunha canônica tem exatamente `p·b` bits. -/
theorem bitsDaCasa_length (p b : ℕ) : (bitsDaCasa p b).length = p * b := by
  unfold bitsDaCasa
  rw [List.length_ofFn]

/-- Cada literal custa ao menos uma letra na fita. -/
theorem letras_le_literal (C : List (ℕ × Bool)) : C.length ≤ (C.flatMap codificaLiteral).length := by
  induction C with
  | nil => simp
  | cons l C ih =>
    rw [List.flatMap_cons, List.length_append, List.length_cons]
    have : 1 ≤ (codificaLiteral l).length := by simp [codificaLiteral]
    omega

/-- O número de literais de uma fórmula, mais o terminador, não passa das letras da fita. -/
theorem letras_le_formula (f : List (List (ℕ × Bool))) :
    (f.map List.length).sum + 1 ≤ (codificaFormula f).length := by
  unfold codificaFormula
  rw [List.length_append, List.length_singleton, Nat.add_le_add_iff_right]
  induction f with
  | nil => simp
  | cons C f ih =>
    rw [List.map_cons, List.sum_cons, List.flatMap_cons, List.length_append]
    have : C.length ≤ (codificaClausula C).length := by
      unfold codificaClausula
      rw [List.length_append]
      have := letras_le_literal C
      omega
    omega

/-- Os blocos positivos da casa têm `p·b` literais. -/
theorem letras_dos_positivos (p b : ℕ) : ((positivosPHPSerial p b).map List.length).sum = p * b := by
  unfold positivosPHPSerial
  rw [List.map_map]
  have hc : (List.length ∘ fun i => blocoPHPSerial b (b * i)) = fun _ => b := by
    funext i
    simp [blocoPHPSerial]
  rw [hc, List.map_const', List.sum_replicate, List.length_range, smul_eq_mul]

/-- ★ A testemunha cabe na fita: `p·b + 1 ≤` letras da fita da casa. -/
theorem a_testemunha_cabe_na_fita (p b : ℕ) :
    p * b + 1 ≤ (codificaFormula (casaSemDiagonal (p, b))).length := by
  have h := letras_le_formula (casaSemDiagonal (p, b))
  have hs : p * b ≤ ((casaSemDiagonal (p, b)).map List.length).sum := by
    simp only [casaSemDiagonal]
    rw [List.map_append, List.sum_append, letras_dos_positivos]
    omega
  omega

/-- ★ Ter Nome é ter certificado curto (não maior que a fita) aceito pelo verificador — irmã de
`sat_cru_sse_certificado` para esta família. -/
theorem nome_sse_certificado (p b : ℕ) :
    satisfazivel (casaSemDiagonal (p, b)) ↔
      ∃ w : List Bool, w.length ≤ (codificaFormula (casaSemDiagonal (p, b))).length ∧
        verificaNaFita (casaSemDiagonal (p, b)) w = true := by
  constructor
  · intro h
    have hle := (nome_da_casa p b).mp h
    refine ⟨bitsDaCasa p b, ?_, a_testemunha_da_casa_passa p b hle⟩
    rw [bitsDaCasa_length]
    have := a_testemunha_cabe_na_fita p b
    omega
  · rintro ⟨w, _, hw⟩
    exact ⟨w, hw⟩

/-- ★ Existir certificado curto aceito é exatamente a comparação `p ≤ b`. -/
theorem nome_sse_decisao (p b : ℕ) :
    (∃ w : List Bool, w.length ≤ (codificaFormula (casaSemDiagonal (p, b))).length ∧
        verificaNaFita (casaSemDiagonal (p, b)) w = true) ↔ p ≤ b :=
  (nome_sse_certificado p b).symm.trans (nome_da_casa p b)

/-- ★★ A CASA SEM DIAGONAL ESTÁ EM NP (`PonteCookLevin.EmNP`): o verificador é a máquina selada
(`verificador_da_casa`), o certificado é limitado por `X` nas letras da fita, e a pergunta é `p ≤ b`. -/
theorem casa_em_np : EmNP (fun pb => codificaFormula (casaSemDiagonal pb))
    Simbolo.sep bitNaFita (fun pb => pb.1 ≤ pb.2) := by
  refine ⟨fun q => verificaNaFita (casaSemDiagonal q.1) q.2, Polynomial.X, verificador_da_casa, ?_⟩
  rintro ⟨p, b⟩
  rw [Polynomial.eval_X]
  exact (nome_sse_decisao p b).symm

/-- O bit público da casa, na língua da família: `decideSAT (casa (p, b)) = decide (p ≤ b)`. -/
theorem decideSAT_casa_com_certificado (p b : ℕ) :
    decideSAT (casaSemDiagonal (p, b)) = decide (p ≤ b) :=
  decideSAT_casa_exatamente_quando p b

end Fronteira418

#print axioms Fronteira418.verificador_da_familia
#print axioms Fronteira418.nome_da_casa
#print axioms Fronteira418.truncamento_preserva
#print axioms Fronteira418.a_testemunha_cabe_na_fita
#print axioms Fronteira418.casa_em_np
#print axioms Fronteira418.nome_sse_decisao
#print axioms Fronteira418.decideSAT_casa_com_certificado
