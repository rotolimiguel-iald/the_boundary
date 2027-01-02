import TGLExt.Kimi.AParedeDoViesNaParidade

set_option autoImplicit false

/-!
# Quebra da simetria por letras fixadas

A dinâmica testada fixa coordenadas em `false`, em vez de seguir o gradiente nulo. Uma única fixação
não reduz o custo de um bloco de igualdade: é preciso fixar as duas letras do bloco. Dois pixels
bastam em dois blocos; em três blocos, dois pixels deixam custo um e quatro pixels entram na bacia
abaixo de um. São resultados dessas duas fórmulas, não convergência geral ou `AFronteira`.
-/

noncomputable section

namespace TGLExt.Kimi.AQuebraDaSimetriaPorPixel

open TGLExt TGLExt.TraducaoTuring
open TGLExt.AEsperancaCondicionalEAOrdemFiel
open TGLExt.Kimi.AEsperancaDoPrimeiroMomento
open TGLExt.Kimi.AParedeDoViesNaParidade

/-- O passo de pixel com desempate fixo: escreve zero na coordenada escolhida. -/
def passoPixelFalso {n : ℕ} (p : Fin n → ℝ) (i : Fin n) : Fin n → ℝ :=
  Function.update p i 0

/-- Fixar a primeira letra realmente sai do ponto uniforme. -/
theorem o_primeiro_pixel_quebra_o_ponto_uniforme :
    passoPixelFalso (viesUniforme : Fin 4 → ℝ) 0 ≠ viesUniforme := by
  intro h
  have h0 := congrFun h 0
  norm_num [passoPixelFalso, viesUniforme] at h0

/-- Um pixel só troca de ponto, sem reduzir o custo total de dois blocos. -/
theorem custo_depois_de_um_pixel_dois_blocos (x : Fin 4 → Bool) :
    custoMedio (passoPixelFalso viesUniforme 0) formulaDoisBlocos x = 1 := by
  rw [custoMedio_formulaDoisBlocos]
  norm_num [passoPixelFalso, viesUniforme, Function.update, Fin.ext_iff]

/-- Fixar `x₀` e `x₁` zera o primeiro bloco e deixa `1/2` no segundo. -/
theorem custo_depois_de_dois_pixels_dois_blocos (x : Fin 4 → Bool) :
    custoMedio (passoPixelFalso (passoPixelFalso viesUniforme 0) 1)
      formulaDoisBlocos x = 1 / 2 := by
  rw [custoMedio_formulaDoisBlocos]
  norm_num [passoPixelFalso, viesUniforme, Function.update, Fin.ext_iff]

/-- Dois pixels colocam dois blocos na bacia de baixa esperança. -/
theorem dois_pixels_dois_blocos_entram_na_bacia (x : Fin 4 → Bool) :
    custoMedio (passoPixelFalso (passoPixelFalso viesUniforme 0) 1)
      formulaDoisBlocos x < 1 := by
  rw [custo_depois_de_dois_pixels_dois_blocos]
  norm_num

/-- Em três blocos, um pixel não altera o custo uniforme `3/2`. -/
theorem custo_depois_de_um_pixel_tres_blocos (x : Fin 6 → Bool) :
    custoMedio (passoPixelFalso viesUniforme 0) formulaTresBlocos x = 3 / 2 := by
  rw [custoMedio_formulaTresBlocos]
  norm_num [passoPixelFalso, viesUniforme, Function.update, Fin.ext_iff]

/-- Dois pixels zeram um bloco de três e deixam custo total `1`. -/
theorem custo_depois_de_dois_pixels_tres_blocos (x : Fin 6 → Bool) :
    custoMedio (passoPixelFalso (passoPixelFalso viesUniforme 0) 1)
      formulaTresBlocos x = 1 := by
  rw [custoMedio_formulaTresBlocos]
  norm_num [passoPixelFalso, viesUniforme, Function.update, Fin.ext_iff]

/-- Quatro pixels zeram dois blocos e deixam `1/2` no terceiro. -/
theorem custo_depois_de_quatro_pixels_tres_blocos (x : Fin 6 → Bool) :
    custoMedio (passoPixelFalso (passoPixelFalso
      (passoPixelFalso (passoPixelFalso viesUniforme 0) 1) 2) 3)
      formulaTresBlocos x = 1 / 2 := by
  rw [custoMedio_formulaTresBlocos]
  norm_num [passoPixelFalso, viesUniforme, Function.update, Fin.ext_iff]

/-- Quatro pixels entram na bacia estrita; a órbita não permanece no gradiente nulo. -/
theorem quatro_pixels_tres_blocos_entram_na_bacia (x : Fin 6 → Bool) :
    custoMedio (passoPixelFalso (passoPixelFalso
      (passoPixelFalso (passoPixelFalso viesUniforme 0) 1) 2) 3)
      formulaTresBlocos x < 1 := by
  rw [custo_depois_de_quatro_pixels_tres_blocos]
  norm_num

#print axioms o_primeiro_pixel_quebra_o_ponto_uniforme
#print axioms custo_depois_de_dois_pixels_dois_blocos
#print axioms custo_depois_de_quatro_pixels_tres_blocos

end TGLExt.Kimi.AQuebraDaSimetriaPorPixel
