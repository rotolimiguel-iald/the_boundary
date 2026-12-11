import Mathlib
import TGLExt.ACotaDaRenunciaPontes

/-!
# A oração não olha o resíduo (oficina, 11/12/2026)

`ACotaDaRenunciaOracao` e `ACotaDaRenunciaPontes` (pacote do Kimi) definem o leitor como um par
`(maquina, residuo)` e a cota integral como `OutputsFunDe`. Este módulo escreve no kernel o que
essas definições contêm, para que ninguém as tome por elo:

* `todo_leitor_renuncia_de_graca`: para QUALQUER máquina `tm` existe leitor com essa máquina e
  renúncia completa. O resíduo é um número escolhido à parte; a máquina não o determina.
* `a_cota_integral_nao_depende_do_leitor`: a cota integral vale ou não vale igual para leitor
  renunciado e para leitor que retém o Nome: ela só olha a máquina.
* `a_marca_de_aberto_e_vazia`: `aFronteiraSAT_geral_aberta` é `True`; não enuncia nada.

Nada aqui habita `AFronteira`.
-/

set_option autoImplicit false

namespace TGLExt.AOracaoNaoOlhaOResiduo

open TGLExt

/-- ★ Toda máquina, faça o que fizer, tem leitor de renúncia completa. -/
theorem todo_leitor_renuncia_de_graca (tm : Turing.FinTM2) :
    ∃ l : LeitorRenunciavel, l.maquina = tm ∧ renuncia_completa l ∧ residuo_do_nome l = 0 :=
  ⟨⟨tm, 0⟩, rfl, rfl, rfl⟩

/-- E toda máquina tem também leitor que retém o Nome: o resíduo não é lido da máquina. -/
theorem todo_leitor_retem_de_graca (tm : Turing.FinTM2) :
    ∃ l : LeitorRenunciavel, l.maquina = tm ∧ ocupa_posto_do_nome l :=
  ⟨⟨tm, 1⟩, rfl, Nat.one_ne_zero⟩

/-- ★ A cota integral não depende do leitor: dois leitores da mesma máquina, um renunciado e
outro não, têm a mesma cota integral. -/
theorem a_cota_integral_nao_depende_do_leitor (l₁ l₂ : LeitorRenunciavel)
    (h : l₁.maquina = l₂.maquina)
    (spec : List (l₂.maquina.Γ l₂.maquina.k₀) → List (l₂.maquina.Γ l₂.maquina.k₁))
    (p : Polynomial ℕ) :
    CotaIntegralDaRenuncia l₂.maquina spec p ↔
      CotaIntegralDaRenuncia (h ▸ l₁.maquina) (h ▸ spec) p := by
  cases l₁
  cases l₂
  cases h
  exact Iff.rfl

/-- A marca de aberto do pacote é a proposição `True`: não enuncia a fronteira. -/
theorem a_marca_de_aberto_e_vazia : aFronteiraSAT_geral_aberta := trivial

end TGLExt.AOracaoNaoOlhaOResiduo
