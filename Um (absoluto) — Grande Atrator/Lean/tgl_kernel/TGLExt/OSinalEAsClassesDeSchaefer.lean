import TGLExt.OSinalNaFita
import TGLExt.AsClassesDeSchaefer

set_option autoImplicit false

/-!
# O sinal e as classes de Schaefer numa só máquina

Junta o Horn renomeável na fita (`TGLExt.OSinalNaFita`) com as classes lidas na forma da cláusula
(`TGLExt.AsClassesDeSchaefer`).

* `os_dois_horn_duais`: as duas definições de Horn dual, uma em cada módulo, são a mesma.
* `as_cinco_e_o_pombo_cabem_na_soma_do_sinal`: toda fórmula das cinco classes (setas, Horn, Horn
  dual, 1-válida, 0-válida) ou do pombo canônico é das setas, do pombo, Horn renomeável, 1-válida
  ou 0-válida.
* ★ `o_sinal_e_as_validas_numa_so_maquina`: uma só TM2 polinomial, recebendo só a fórmula, escreve
  o bit SAT certo em toda fórmula das setas, do pombo canônico, Horn renomeável, 1-válida ou
  0-válida.
* `o_sinal_acrescenta_as_seis`: `tresETres` é Horn renomeável e não está nas seis classes nem no
  pombo canônico.
* `a_fuga_escapa_do_horn_renomeavel`: nenhuma fórmula fugida é Horn renomeável.
* ★ `fora_das_seis_do_pombo_e_do_horn_renomeavel_e_a_fronteira`: decidir na fita fora das seis
  classes, do pombo canônico e do Horn renomeável é `AFronteira`.
* `o_resto_da_soma_do_sinal_e_a_fronteira`: o mesmo fora da soma que a máquina decide.

As classes são lidas na forma da cláusula, com os lados contados com repetição. A classe afim
entra só na parede: este módulo não a decide na fita. O critério dos lados dois a dois
[KNOWN: Lewis, 1978]; as classes [KNOWN: Schaefer, 1978]. São resultados de classe: não provam
nem refutam `AFronteira`, que segue [OPEN].
Sem sorry, sem axiom.
-/

namespace TGLExt.OSinalEAsClassesDeSchaefer

open Turing
open TGLExt.PonteCookLevin TGLExt.APonteAoTM2 TGLExt.AFronteiraNaLinguaClassica
open TGLExt.OAtalhoDoPomboNaoMoveAFronteira TGLExt.OAtalhoNaFita
open TGLExt.ABaseDeHorn TGLExt.AOperacaoEOSinal TGLExt.OCriterioDoSinal TGLExt.OSinalNaFita

/-! ## 1. A soma numa só máquina -/

/-- As duas definições de Horn dual (no máximo um lado negativo em cada cláusula), a de
    `TGLExt.AsClassesDeSchaefer` e a de `TGLExt.AOperacaoEOSinal`, são a mesma. -/
theorem os_dois_horn_duais (f : FormulaCrua) :
    TGLExt.AsClassesDeSchaefer.EHornDual f ↔ TGLExt.AOperacaoEOSinal.EHornDual f :=
  Iff.rfl

/-- Toda fórmula das cinco classes ou do pombo canônico é das setas, do pombo, Horn renomeável,
    1-válida ou 0-válida: Horn e Horn dual são Horn renomeáveis. -/
theorem as_cinco_e_o_pombo_cabem_na_soma_do_sinal (f : FormulaCrua)
    (h : TGLExt.AsClassesDeSchaefer.CincoClassesDeSchaefer f ∨ OPombo f) :
    (AsSetas f ∨ OPombo f ∨ HornRenomeavel f) ∨
      TGLExt.AsClassesDeSchaefer.UmValida f ∨ TGLExt.AsClassesDeSchaefer.ZeroValida f := by
  obtain ⟨hH, hD, _⟩ := os_tres_cabem_no_horn_renomeavel
  rcases h with (hs | hh | hd | hu | hz) | hp
  · exact Or.inl (Or.inl hs)
  · exact Or.inl (Or.inr (Or.inr (hH f hh)))
  · exact Or.inl (Or.inr (Or.inr (hD f ((os_dois_horn_duais f).1 hd))))
  · exact Or.inr (Or.inl hu)
  · exact Or.inr (Or.inr hz)
  · exact Or.inl (Or.inr (Or.inl hp))

/-- ★ O SINAL E AS VÁLIDAS NUMA SÓ MÁQUINA: uma só TM2 polinomial, recebendo só a fórmula, escreve
    o bit SAT certo em toda fórmula das setas, do pombo canônico, Horn renomeável, 1-válida ou
    0-válida. -/
theorem o_sinal_e_as_validas_numa_so_maquina :
    DecideNaFitaEm (fun f => (AsSetas f ∨ OPombo f ∨ HornRenomeavel f) ∨
      TGLExt.AsClassesDeSchaefer.UmValida f ∨ TGLExt.AsClassesDeSchaefer.ZeroValida f) :=
  TGLExt.AsClassesDeSchaefer.as_validas_na_fita
    as_setas_o_pombo_e_o_horn_renomeavel_na_maquina_padrao

/-- A fórmula `tresETres` (`x₀ ∨ x₁ ∨ x₂` e `¬x₃ ∨ ¬x₄ ∨ ¬x₅`) é Horn renomeável e não está em
    nenhuma das seis classes nem no pombo canônico. -/
theorem o_sinal_acrescenta_as_seis :
    HornRenomeavel tresETres ∧
      ¬ (TGLExt.AsClassesDeSchaefer.SeisClassesDeSchaefer tresETres ∨ OPombo tresETres) := by
  obtain ⟨h1, h2, h3, h4, h5⟩ := o_horn_renomeavel_tem_tres_lados
  refine ⟨h1, ?_⟩
  rintro (((hs | hh | hd | hu | hz) | ha) | hp)
  · exact h4 hs
  · exact h2 hh
  · exact h3 ((os_dois_horn_duais _).1 hd)
  · exact hu [(3, false), (4, false), (5, false)] (by simp [tresETres]) rfl
  · exact hz [(0, true), (1, true), (2, true)] (by simp [tresETres]) rfl
  · rcases ha [(0, true), (1, true), (2, true)] (by simp [tresETres]) with ⟨v, _, hv⟩ | ⟨p, hp⟩
    · simp at hv
    · have a := hp (0, true) (by simp)
      have b := hp (1, true) (by simp)
      rw [← a] at b
      simp at b
  · exact h5 hp

/-! ## 2. A parede fora da soma -/

/-- Nenhuma fórmula fugida é Horn renomeável: dois a dois, os lados da tautologia da fuga
    (`x₀ ∨ x₁ ∨ ¬x₀ ∨ ¬x₁ ∨ ¬x₁`) pedem a letra `1` falsa, a letra `0` ou a `1` verdadeira, e a
    letra `1` verdadeira ou a `0` falsa. -/
theorem a_fuga_escapa_do_horn_renomeavel (f : FormulaCrua) :
    ¬ HornRenomeavel (TGLExt.AsClassesDeSchaefer.fugaDeSchaefer f) := by
  rintro ⟨x, hx⟩
  have h1 := hx [(1, false), (1, false)]
    (by simp [doisADois, doisADoisDe, TGLExt.AsClassesDeSchaefer.fugaDeSchaefer,
      TGLExt.AsClassesDeSchaefer.prefixoDaFuga, TGLExt.AsClassesDeSchaefer.tautologiaDeSchaefer])
  have h2 := hx [(0, true), (1, true)]
    (by simp [doisADois, doisADoisDe, TGLExt.AsClassesDeSchaefer.fugaDeSchaefer,
      TGLExt.AsClassesDeSchaefer.prefixoDaFuga, TGLExt.AsClassesDeSchaefer.tautologiaDeSchaefer])
  have h3 := hx [(1, true), (0, false)]
    (by simp [doisADois, doisADoisDe, TGLExt.AsClassesDeSchaefer.fugaDeSchaefer,
      TGLExt.AsClassesDeSchaefer.prefixoDaFuga, TGLExt.AsClassesDeSchaefer.tautologiaDeSchaefer])
  clear hx
  simp_all

/-- ★ FORA DAS SEIS CLASSES, DO POMBO E DO HORN RENOMEÁVEL É A FRONTEIRA: uma TM2 polinomial que
    escreva o bit SAT certo em toda fórmula fora das seis classes, do pombo canônico e do Horn
    renomeável existe se e só se `AFronteira`. -/
theorem fora_das_seis_do_pombo_e_do_horn_renomeavel_e_a_fronteira :
    AFronteiraForaDe (fun f => TGLExt.AsClassesDeSchaefer.SeisClassesDeSchaefer f ∨ OPombo f ∨
      HornRenomeavel f) ↔ AFronteira := by
  obtain ⟨P⟩ := TGLExt.AsClassesDeSchaefer.a_fuga_de_schaefer_tem_maquina
  refine a_fronteira_fora_do_atalho_por_fuga _ _ P
    TGLExt.AsClassesDeSchaefer.decideSAT_fugaDeSchaefer ?_
  rintro f (h | h | h)
  · exact TGLExt.AsClassesDeSchaefer.a_fuga_escapa_de_schaefer f (Or.inl h)
  · exact TGLExt.AsClassesDeSchaefer.a_fuga_escapa_de_schaefer f (Or.inr h)
  · exact a_fuga_escapa_do_horn_renomeavel f h

/-- Fora da soma que a máquina decide (setas, pombo canônico, Horn renomeável, 1-válida,
    0-válida) é a fronteira: uma TM2 polinomial que escreva o bit SAT certo em toda fórmula fora
    dela existe se e só se `AFronteira`. -/
theorem o_resto_da_soma_do_sinal_e_a_fronteira :
    AFronteiraForaDe (fun f => (AsSetas f ∨ OPombo f ∨ HornRenomeavel f) ∨
      TGLExt.AsClassesDeSchaefer.UmValida f ∨ TGLExt.AsClassesDeSchaefer.ZeroValida f) ↔
      AFronteira := by
  obtain ⟨P⟩ := TGLExt.AsClassesDeSchaefer.a_fuga_de_schaefer_tem_maquina
  refine a_fronteira_fora_do_atalho_por_fuga _ _ P
    TGLExt.AsClassesDeSchaefer.decideSAT_fugaDeSchaefer ?_
  rintro f ((h | h | h) | h | h)
  · exact TGLExt.AsClassesDeSchaefer.a_fuga_escapa_de_schaefer f (Or.inl (Or.inl (Or.inl h)))
  · exact TGLExt.AsClassesDeSchaefer.a_fuga_escapa_de_schaefer f (Or.inr h)
  · exact a_fuga_escapa_do_horn_renomeavel f h
  · exact TGLExt.AsClassesDeSchaefer.a_fuga_escapa_de_schaefer f
      (Or.inl (Or.inl (Or.inr (Or.inr (Or.inr (Or.inl h))))))
  · exact TGLExt.AsClassesDeSchaefer.a_fuga_escapa_de_schaefer f
      (Or.inl (Or.inl (Or.inr (Or.inr (Or.inr (Or.inr h))))))

end TGLExt.OSinalEAsClassesDeSchaefer
