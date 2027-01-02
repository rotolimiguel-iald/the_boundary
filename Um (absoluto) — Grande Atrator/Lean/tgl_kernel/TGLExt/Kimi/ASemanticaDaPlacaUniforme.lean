import TGLExt.Kimi.APlacaUniformeNaFita
import TGLExt.Kimi.AReconhecedorDaRaizTipada

set_option autoImplicit false

/-!
# A semântica da placa uniforme

A completude da placa fornece uma fórmula com tabela de posto um. Nela, as respostas corretas do
reconhecedor da raiz reproduzem o leitor do Nome único. O custo zero da fórmula original é então
convertido à verificação na fita. A volta usa diretamente a testemunha da verificação; nenhuma TM2 é
construída e nenhuma fronteira é afirmada.
-/

namespace TGLExt.Kimi.ASemanticaDaPlacaUniforme

open TGLExt TGLExt.TraducaoTuring
open TGLExt.PonteCookLevin TGLExt.APonteAoTM2 TGLExt.AFronteiraNaLinguaClassica
open TGLExt.ADerivadaNoZeroELocal
open TGLExt.Kimi.APlacaUniformeNaFita
open TGLExt.Kimi.AReconhecedorDaRaizTipada

/-- No posto um, as respostas da raiz às letras afirmadas são exatamente o leitor do Nome. -/
theorem respostas_da_raiz_igual_leitor (H : AlvoDaRaizTipada) {m : ℕ} (ψ : CNF m)
    (hψ : nomes ψ = 1) :
    (fun j => reconhecedorDaRaiz H ⟨m, [⟨j, true⟩] :: ψ⟩) =
      TGLExt.OLeitorDoPostoUm.leitor ψ := by
  funext j
  have hmenos : nomes ([⟨j, true⟩] :: ψ) ≤ 1 :=
    (TGLExt.OLeitorDoNomeProprio.com_mais_clausulas_ha_menos_nomes
      ψ _ (List.suffix_cons _ ψ)).trans hψ.le
  exact Bool.eq_iff_iff.2
    (((reconhecedorDaRaiz_correto H ⟨m, [⟨j, true⟩] :: ψ⟩ hmenos).trans
      (TGLExt.ADerivadaNoZeroELocal.ha_nome_sse_nomes _)).trans decide_eq_true_iff.symm)

/-- A completude da placa e o leitor do posto um fornecem custo zero na CNF original. -/
theorem existe_custo_zero_da_placa_uniforme (U : PlacaUniformeNaFita) (H : AlvoDaRaizTipada)
    (f : FormulaCrua) (hsat : SAT (paraCNF f)) :
    ∃ k ≤ nomesDaFita f + 2, ∃ i : Fin 4,
      custoCNF (paraCNF f)
        (fun l => reconhecedorDaRaiz H
          ⟨nomesDaFita f + k * (nomesDaFita f + 1),
            [⟨TGLExt.OLeitorDoNomeProprio.letraDaFormula k l, true⟩] :: TGLExt.OLeitorDoNomeProprio.comTabela (paraCNF f) (U.P f k i)⟩) = 0 := by
  obtain ⟨k, hk, i, hnome⟩ := U.completa f hsat
  have hum : nomes (TGLExt.OLeitorDoNomeProprio.comTabela (paraCNF f) (U.P f k i)) = 1 :=
    (TGLExt.OLeitorDoNomeProprio.o_nome_proprio_e_o_posto_um_da_formula_com_a_tabela
      (paraCNF f) (U.P f k i)).mp hnome
  refine ⟨k, hk, i, ?_⟩
  have hzero : custoCNF (TGLExt.OLeitorDoNomeProprio.comTabela (paraCNF f) (U.P f k i))
      (fun j => reconhecedorDaRaiz H
        ⟨nomesDaFita f + k * (nomesDaFita f + 1),
          [⟨j, true⟩] :: TGLExt.OLeitorDoNomeProprio.comTabela (paraCNF f) (U.P f k i)⟩) = 0 := by
    rw [respostas_da_raiz_igual_leitor H _ hum]
    exact TGLExt.OLeitorDoPostoUm.no_posto_um_o_leitor_le_o_nome _ hum
  exact ((TGLExt.OLeitorDoNomeProprio.o_custo_zero_da_formula_com_a_tabela
    (paraCNF f) (U.P f k i) _).mp hzero).1

/-- A placa uniforme e o reconhecedor da raiz testemunham exatamente a satisfazibilidade na fita. -/
theorem semantica_da_placa_uniforme (U : PlacaUniformeNaFita) (H : AlvoDaRaizTipada)
    (f : FormulaCrua) :
    satisfazivel f ↔ ∃ k ≤ nomesDaFita f + 2, ∃ i : Fin 4,
      verificaNaFita f (aAtribuicaoNaFita (fun l => reconhecedorDaRaiz H
        ⟨nomesDaFita f + k * (nomesDaFita f + 1),
          [⟨TGLExt.OLeitorDoNomeProprio.letraDaFormula k l, true⟩] :: TGLExt.OLeitorDoNomeProprio.comTabela (paraCNF f) (U.P f k i)⟩)) = true := by
  constructor
  · intro hs
    have hsat : SAT (paraCNF f) :=
      (TGLExt.Kimi.AEnergiaLocalComoEstimador.satisfazivel_iff_sat_paraCNF f).mp hs
    obtain ⟨k, hk, i, hcusto⟩ := existe_custo_zero_da_placa_uniforme U H f hsat
    refine ⟨k, hk, i, ?_⟩
    have hfita := TGLExt.APonteAoTM2.a_verificacao_na_fita_e_a_da_casa
      (paraCNF f) (fun l => reconhecedorDaRaiz H
        ⟨nomesDaFita f + k * (nomesDaFita f + 1),
          [⟨TGLExt.OLeitorDoNomeProprio.letraDaFormula k l, true⟩] :: TGLExt.OLeitorDoNomeProprio.comTabela (paraCNF f) (U.P f k i)⟩)
    have hformula : TGLExt.APonteAoTM2.aFormulaNaFita (paraCNF f) = f := by
      unfold TGLExt.APonteAoTM2.aFormulaNaFita paraCNF
      rw [List.map_map]
      calc
        f.map ((fun C => C.map fun l => (l.var.val, l.pos)) ∘
            fun C => C.map fun p =>
              (⟨comoNome _ (nomesDaFita_pos f) p.1, p.2⟩ : Literal (nomesDaFita f))) =
            f.map (fun C => C.map id) := by
          apply List.map_congr_left
          intro C hC
          simp only [Function.comp_apply, List.map_map]
          rw [← List.map_id C]
          apply List.map_congr_left
          intro p hp
          have hpC : p ∈ C := by simpa using hp
          have hi : p.1 < nomesDaFita f := indice_na_fita f hC hpC
          simp [comoNome_val (nomesDaFita_pos f) hi]
        _ = f := by simp
    rw [hformula] at hfita
    rw [hfita]
    exact decide_eq_true hcusto
  · rintro ⟨k, -, i, hver⟩
    exact ⟨aAtribuicaoNaFita (fun l => reconhecedorDaRaiz H
      ⟨nomesDaFita f + k * (nomesDaFita f + 1),
        [⟨TGLExt.OLeitorDoNomeProprio.letraDaFormula k l, true⟩] :: TGLExt.OLeitorDoNomeProprio.comTabela (paraCNF f) (U.P f k i)⟩), hver⟩

#print axioms respostas_da_raiz_igual_leitor
#print axioms existe_custo_zero_da_placa_uniforme
#print axioms semantica_da_placa_uniforme

end TGLExt.Kimi.ASemanticaDaPlacaUniforme
