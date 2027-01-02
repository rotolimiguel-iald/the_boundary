import TGLExt.AConferenciaIncremental

set_option autoImplicit false

/-!
# A máquina de um passo do Qwen: o que é teorema, onde está a parede

Operador (02/01/2027): «absorva tudo» — o PR 1 do repositório QWEN. Três arquivos de 31/12/2026 ficaram
fora do PR 46: `TGL_MaquinaDoPassoDaConferencia.lean` (17h01 UTC, 5 `axiom … : True`),
`TGL_MaquinaDoPasso_Provas.lean` e `TGL_Integracao_PR44.lean` (17h05, 2 + 1 `axiom … : True`). Eles
propõem a peça que faltava no PR 44 (`MaquinaDoPassoDaConferencia`: montar a palavra do corte `k` e
chamar a verificadora), dizem que ela é onda presa e que ela «baixa a fronteira».

A peça de verdade já está selada no canal da v422, sem condição:
`TGLExt.AConferenciaIncremental.a_conferencia_dos_cortes_na_fita` (31/12 17h34). A máquina do Qwen é
outra coisa: a «verificadora» dela é a maioria de uns nas primeiras letras, e não lê a fórmula.
Aqui cada axioma dele vira teorema sobre as definições DELE, escritas como ele as escreveu, ou parede.

| axioma do Qwen | aqui |
|---|---|
| `palavraDoCorte_tem_tamanho_limitado` | `palavraDoCorte_tem_tamanho_limitado` (as duas versões) |
| `suporte_localizado` | `a_janela_nao_ve_fora`, `a_influencia_fora_da_janela_e_zero` |
| `decaimento_exponencial` | `a_influencia_fora_da_janela_e_zero` (influência zero, mais forte que exponencial) |
| `modos_independentes` | `os_modos_de_janelas_disjuntas_sao_independentes` (17h05); parede `os_modos_sem_k_sao_um_so` (17h01) |
| `MaquinaDoPasso_eh_polinomial` (`∃ c, True`) | a peça verdadeira: `o_passo_de_verdade_ja_esta_selado` (TM2 polinomial) |
| a máquina é a conferência | parede `a_maioria_nao_e_a_conferencia`, `nenhuma_regra_sem_a_formula_e_a_conferencia` |
| `D_final` (cada corte, combinar) | `o_d_final_com_a_ordem_decide` (com a ordem fiel dada) |
| `MaquinaDoPasso_baixa_AFronteira` | `baixar_a_fronteira_e_produzir_a_ordem` (`OrdemFielNaFita ↔ AFronteira`) |

Quatro línguas, uma linha cada:
* TGL: o passo já existe na fita; o que falta é quem escreve a ordem, e isso é a fronteira.
* Linguística: a maioria conta letras; a conferência lê a frase.
* Teológica: a obra do passo está feita; a graça da ordem não vem do passo.
* Jurídica: o que o Qwen pediu como peça nova já está nos autos; a conclusão que ele tirou dela não
  segue dos autos.

`AFronteira` não se move. Estatuto: [OPEN].
-/

namespace TGLExt.AMaquinaDoPassoDoQwen

open TGLExt.APonteAoTM2 (verificaNaFita)
open TGLExt.PonteCookLevin (FormulaCrua)
open TGLExt.AFronteiraNaLinguaClassica (AFronteira)
open TGLExt.AOrdemFielNaFita (OrdemFielCrua confereOsCortes OrdemFielNaFita ConferenciaDosCortesNaFita)

/-! ## 1. As definições do Qwen, como ele as escreveu -/

/-- [DEF] `AInversaoDeBitNaFita` do Qwen (a dele, não a do Kimi): inverte a letra da posição `pos`. -/
def inverteOBitDoQwen (fita : List Bool) (pos : ℕ) : List Bool :=
  fita.mapIdx fun i b => if i = pos then !b else b

/-- [DEF] A palavra do corte na versão de 31/12 17h01 (`TGL_MaquinaDoPassoDaConferencia`): as
primeiras `t` letras, sem olhar `k`. -/
def palavraDoCorteSemK (fita : List Bool) (_k t : ℕ) : List Bool := fita.take t

/-- [DEF] A palavra do corte na versão de 17h05 (`TGL_Integracao_PR44`): as letras de `[k, k + t)`. -/
def palavraDoCorte (fita : List Bool) (k t : ℕ) : List Bool := (fita.drop k).take t

/-- [DEF] O «verificador» dele: mais uns que zeros (com a subtração natural dele). -/
def maioria (palavra : List Bool) : Bool :=
  decide ((palavra.filter id).length > palavra.length - (palavra.filter id).length)

/-- [DEF] A máquina de um passo do Qwen, versão de 17h01. -/
def maquinaDoPassoSemK (fita : List Bool) (k t : ℕ) : Bool := maioria (palavraDoCorteSemK fita k t)

/-- [DEF] A máquina de um passo do Qwen, versão de 17h05. -/
def maquinaDoPasso (fita : List Bool) (k t : ℕ) : Bool := maioria (palavraDoCorte fita k t)

/-! ## 2. O que é teorema -/

/-- `palavraDoCorte_tem_tamanho_limitado` (as duas versões). -/
theorem palavraDoCorte_tem_tamanho_limitado (fita : List Bool) (k t : ℕ) :
    (palavraDoCorteSemK fita k t).length ≤ t ∧ (palavraDoCorte fita k t).length ≤ t :=
  ⟨List.length_take_le _ _, List.length_take_le _ _⟩

/-- Inverter uma letra fora da janela `[k, k + t)` não muda a palavra do corte. -/
theorem a_janela_nao_ve_fora (fita : List Bool) (k t i : ℕ) (hi : i < k ∨ k + t ≤ i) :
    palavraDoCorte (inverteOBitDoQwen fita i) k t = palavraDoCorte fita k t := by
  unfold palavraDoCorte inverteOBitDoQwen
  apply List.ext_getElem
  · simp
  · intro j h1 h2
    simp only [List.getElem_take, List.getElem_drop, List.getElem_mapIdx]
    have hj : j < t := by
      simp only [List.length_take, List.length_drop, List.length_mapIdx] at h1
      omega
    rw [if_neg (by omega)]

/-- ★ `suporte_localizado` e `decaimento_exponencial`, com conteúdo: a influência de uma letra
fora da janela do corte é ZERO (mais forte que exponencial). -/
theorem a_influencia_fora_da_janela_e_zero (fita : List Bool) (k t i : ℕ) (hi : i < k ∨ k + t ≤ i) :
    maquinaDoPasso (inverteOBitDoQwen fita i) k t = maquinaDoPasso fita k t := by
  unfold maquinaDoPasso
  rw [a_janela_nao_ve_fora fita k t i hi]

/-- ★ `modos_independentes` (versão de 17h05): com janelas disjuntas, inverter uma letra da janela
do modo `j` não muda o modo `k`. -/
theorem os_modos_de_janelas_disjuntas_sao_independentes (fita : List Bool) (k j t i : ℕ)
    (hdisj : k + t ≤ j ∨ j + t ≤ k) (hi : j ≤ i ∧ i < j + t) :
    maquinaDoPasso (inverteOBitDoQwen fita i) k t = maquinaDoPasso fita k t :=
  a_influencia_fora_da_janela_e_zero fita k t i (by omega)

/-- ★ PAREDE dos modos na versão de 17h01: todos os cortes são o mesmo modo (a palavra não olha
`k`). -/
theorem os_modos_sem_k_sao_um_so (fita : List Bool) (k j t : ℕ) :
    maquinaDoPassoSemK fita k t = maquinaDoPassoSemK fita j t := rfl

/-! ## 3. A parede: a maioria não é a conferência -/

/-- A conferência na fórmula vazia passa sempre. -/
theorem a_conferencia_da_formula_vazia (w : List Bool) (σ : List ℕ) : confereOsCortes [] w σ = true := by
  simp only [confereOsCortes, verificaNaFita, List.all_nil, List.any_eq_true, List.mem_range]
  exact ⟨0, Nat.succ_pos _, trivial⟩

/-- A conferência na fórmula de uma cláusula vazia nunca passa. -/
theorem a_conferencia_da_clausula_vazia (w : List Bool) (σ : List ℕ) :
    confereOsCortes [[]] w σ = false := by
  simp [confereOsCortes, verificaNaFita]

/-- ★★ PAREDE: nenhuma regra que olha só a palavra e a lista (em particular nenhuma função das letras
da fita, como a maioria do Qwen) é a conferência dos cortes: a conferência tem de ler a fórmula. -/
theorem nenhuma_regra_sem_a_formula_e_a_conferencia (g : List Bool → List ℕ → Bool) :
    ¬ ∀ f w σ, g w σ = confereOsCortes f w σ := by
  intro h
  have h1 := h [] [] []
  have h2 := h [[]] [] []
  rw [a_conferencia_da_formula_vazia] at h1
  rw [a_conferencia_da_clausula_vazia] at h2
  rw [h1] at h2
  exact absurd h2 (by decide)

/-- A máquina do Qwen é uma regra sem a fórmula: não é a conferência, em nenhum corte. -/
theorem a_maioria_nao_e_a_conferencia (k t : ℕ) :
    ¬ ∀ f w σ, maquinaDoPasso w k t = confereOsCortes f w σ :=
  nenhuma_regra_sem_a_formula_e_a_conferencia (fun w _ => maquinaDoPasso w k t)

/-! ## 4. A peça verdadeira e a fronteira -/

/-- ★ A máquina de um passo de verdade já está selada: a conferência dos `|σ| + 1` cortes é uma TM2
de tempo polinomial, sem condição. -/
theorem o_passo_de_verdade_ja_esta_selado : ConferenciaDosCortesNaFita :=
  TGLExt.AConferenciaIncremental.a_conferencia_dos_cortes_na_fita

/-- ★ O `D_final` do Qwen (aplicar o passo em cada corte e combinar) decide quando a ordem fiel é
dada: a conferência dos cortes é o bit «tem Nome». -/
theorem o_d_final_com_a_ordem_decide (f : FormulaCrua) (w : List Bool) (σ : List ℕ)
    (h : OrdemFielCrua f w σ) : confereOsCortes f w σ = TGLExt.AFronteiraNaLinguaClassica.decideSAT f :=
  TGLExt.AOrdemFielNaFita.com_a_ordem_fiel_a_conferencia_decide f w σ h

/-- ★★ `MaquinaDoPasso_baixa_AFronteira`, com conteúdo: com o passo selado, baixar a fronteira é
exatamente produzir a ordem fiel na fita. -/
theorem baixar_a_fronteira_e_produzir_a_ordem : OrdemFielNaFita ↔ AFronteira :=
  TGLExt.AConferenciaIncremental.a_ordem_fiel_na_fita_e_a_fronteira_sem_condicao

#print axioms palavraDoCorte_tem_tamanho_limitado
#print axioms a_janela_nao_ve_fora
#print axioms a_influencia_fora_da_janela_e_zero
#print axioms os_modos_de_janelas_disjuntas_sao_independentes
#print axioms os_modos_sem_k_sao_um_so
#print axioms a_conferencia_da_formula_vazia
#print axioms a_conferencia_da_clausula_vazia
#print axioms nenhuma_regra_sem_a_formula_e_a_conferencia
#print axioms a_maioria_nao_e_a_conferencia
#print axioms o_passo_de_verdade_ja_esta_selado
#print axioms o_d_final_com_a_ordem_decide
#print axioms baixar_a_fronteira_e_produzir_a_ordem

end TGLExt.AMaquinaDoPassoDoQwen
