import TGLExt.OPrecoDaOrdemEmBits
import TGLExt.AJanelaDaCoordenada
import TGLExt.AMediaDosNomes
import TGLExt.AConferenciaIncremental

set_option autoImplicit false

/-!
# A origem da coordenada interior (v422, candidato, 31/12/2026)

A pergunta: de onde a coordenada interior (a ordem fiel) pode vir sem o Nome? O canal da v422 já
prova, sem hipótese, que escrevê-la na fita é `AFronteira`
(`TGLExt.AConferenciaIncremental.a_ordem_fiel_na_fita_e_a_fronteira_sem_condicao`). Este módulo
junta, num teorema só, o que as três frentes novas provam sobre a FONTE da coordenada, fora da fita.

★★★★★ `de_onde_a_coordenada_interior_nao_vem`:

1. não vem de uma convenção (palavra e coordenada fixas, `n ≥ 2`);
2. não vem de uma leitura com menos de `2ⁿ/(n+1)` valores: a fonte carrega pelo menos
   `n − log₂(n+1)` bits da fórmula, o Nome menos o corte;
3. não vem de uma janela de raio `r` com `n ≥ 2r + 4`: a coordenada de uma letra depende de
   cláusulas longe dela;
4. não vem da média dos Nomes, mesmo quando essa média separa todas as letras;
5. na fita, escrevê-la é `AFronteira`.

★★★ `de_onde_ela_vem`: vem de um Nome (toda palavra tem coordenada interior fiel ao Nome), da
fórmula inteira (janela de raio `n − 1`), e da média quando há um Nome mínimo.

**Leitura.** A coordenada interior sem o Nome só pode vir de uma leitura global que tira da
fórmula quase todo o Nome e que escolhe UM Nome em vez de juntá-los. Isso é a descrição de um Nome:
o custo de escrever a ordem fiel é o custo de escrever o Nome, agora também medido em bits, em
raio e contra a média. `AFronteira` segue [OPEN].
-/

namespace TGLExt.AOrigemDaCoordenadaInterior

open TGLExt.TraducaoTuring TGLExt.AOrdemFielEOsCortes TGLExt.OComprimentoDaSelecaoDaTangente
open TGLExt.OPrecoDaOrdemEmBits TGLExt.AJanelaDaCoordenada TGLExt.AMediaDosNomes
open TGLExt.AFronteiraNaLinguaClassica

open Classical in
/-- ★★★★★ DE ONDE A COORDENADA INTERIOR NÃO VEM: nem de convenção, nem de leitura com poucos
valores, nem de janela fixa, nem da média dos Nomes; e na fita ela é `AFronteira`. -/
theorem de_onde_a_coordenada_interior_nao_vem :
    (∀ n : ℕ, 2 ≤ n → ∀ (w : Fin n → Bool) (z : Fin n → ℝ), ∃ φ : CNF n, ¬ OrdemFiel φ w z) ∧
    (∀ (n : ℕ) (P : CNF n → (Fin n → Bool) × (Fin n → ℝ)), (∀ φ, OrdemFiel φ (P φ).1 (P φ).2) →
      2 ^ n ≤ (Finset.univ.image (fun s => P (formulaDoNome s))).card * (n + 1)) ∧
    (∀ r n : ℕ, 2 * r + 4 ≤ n → ∀ P : CNF n → (Fin n → Bool) × (Fin n → ℝ),
      RegraDeJanela r P → ∃ φ : CNF n, ¬ OrdemFiel φ (P φ).1 (P φ).2) ∧
    (∃ (φ : CNF 5) (w : Fin 5 → Bool),
      CoordenadaInterior (mediaDosNomes φ w) ∧ ¬ OrdemFiel φ w (mediaDosNomes φ w)) ∧
    (TGLExt.AOrdemFielNaFita.OrdemFielNaFita ↔ AFronteira) :=
  ⟨fun _ hn w z => nenhuma_ordem_fixa_serve hn w z,
   fun _ P hP => o_preco_da_ordem_em_bits P hP,
   fun r _ hn P hP => nenhuma_regra_de_janela_e_fiel r hn P hP,
   a_media_dos_nomes_nao_e_a_ordem,
   TGLExt.AConferenciaIncremental.a_ordem_fiel_na_fita_e_a_fronteira_sem_condicao⟩

/-- ★★★ DE ONDE ELA VEM: de um Nome, da fórmula inteira, e da média quando há um Nome mínimo. -/
theorem de_onde_ela_vem (n : ℕ) :
    (∀ s w : Fin n → Bool, ∃ z : Fin n → ℝ, CoordenadaInterior z ∧
      ∀ i j, w i ≠ s i → w j = s j → z j < z i) ∧
    (∀ r : ℕ, n ≤ r + 1 → ∃ P : CNF n → (Fin n → Bool) × (Fin n → ℝ), RegraDeJanela r P ∧
      ∀ φ, CoordenadaInterior (P φ).2 ∧ OrdemFiel φ (P φ).1 (P φ).2) ∧
    (∀ (φ : CNF n) (w s : Fin n → Bool), custoCNF φ s = 0 →
      (∀ t, custoCNF φ t = 0 → ∀ i, w i ≠ s i → t i ≠ w i) → OrdemFiel φ w (mediaDosNomes φ w)) :=
  ⟨fun s w => toda_palavra_tem_coordenada_fiel s w,
   fun r hr => a_janela_inteira_basta r hr,
   fun φ w s hs hmin => a_media_com_um_nome_minimo_e_fiel φ w s hs hmin⟩

#print axioms de_onde_a_coordenada_interior_nao_vem
#print axioms de_onde_ela_vem

end TGLExt.AOrigemDaCoordenadaInterior
