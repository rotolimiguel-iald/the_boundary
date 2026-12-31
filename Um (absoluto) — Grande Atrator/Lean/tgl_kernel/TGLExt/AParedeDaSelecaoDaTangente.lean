import TGLExt.Kimi.OComprimentoDaSelecaoDaTangente

set_option autoImplicit false

/-!
# A parede da seleção da tangente (v422, candidato, 30/12/2026)

A seleção do Kimi (`TGLExt.Kimi.OComprimentoDaSelecaoDaTangente`) escolhe um índice pela
resistência de Bloch, sob a hipótese `CoordenadaInterior`: cada índice tem uma coordenada no
intervalo aberto `(-1, 1)` e todas distintas. Este módulo mede **o que essa hipótese custa** e
**o que a seleção entrega**.

**O que fica em teorema, sem hipótese nova.**

1. ★★★ `o_indice_da_tangente_e_o_de_menor_coordenada`: o índice selecionado, que maximiza a
   resistência, é o de MENOR coordenada de Bloch (o mais ao sul), porque `betaBloch` é
   decrescente. É a mesma leitura que o Kimi fixou ao renomear `minimiza` para `maximiza`, dita
   do lado da coordenada.
2. ★★★★ `a_leitura_booleana_nao_e_interior`: nenhuma leitura booleana satisfaz
   `CoordenadaInterior`, porque os polos `±1` não são interiores. A hipótese está fora da fita.
3. ★★★★ `o_pombo_da_selecao` e `o_pombo_booleano`: com coordenadas em dois valores e três
   índices, a injetividade também cai. É o pombo binário no lugar da seleção: com mais letras do
   que polos, dois índices sempre empatam e a tangente não escolhe.
4. ★★★★ `a_coordenada_interior_escreve_n_valores`: sob `CoordenadaInterior`, a imagem de `z` tem
   exatamente `n` valores distintos, todos interiores. A hipótese É a escrita de `n` números
   distintos — informação que a palavra de `n` bits não carrega.
5. ★★★★ `o_nome_sai_do_conjunto_das_discordancias`: conhecer o conjunto das letras em que a
   palavra difere do Nome É conhecer o Nome (inverter ali devolve `s`).
6. ★★★★ `a_coordenada_fiel_e_um_corte` e `o_nome_sai_do_corte`: se a coordenada põe toda
   discordância acima de toda concordância (coordenada fiel), então existe um corte `t` com
   `discorda i ↔ t < z i`, e desse corte o Nome sai de uma vez a partir da palavra.

**As paredes, em teorema.**

* ★★★★ `a_coordenada_fiel_nao_determina_o_nome`: a MESMA coordenada fiel, interior e injetiva
  serve a dois Nomes diferentes. A tangente entrega a ORDEM das letras, não o CORTE; o corte é o
  que decide, e ele não sai da ordem.
* ★★★★ `a_selecao_pode_apontar_uma_concordancia`: sem fidelidade, o índice selecionado pode ser
  uma letra que já concorda com o Nome, enquanto o erro fica noutra.
* ★★★★ `a_tangente_pode_subir_o_custo`: inverter a letra do índice selecionado pode AUMENTAR o
  custo da fórmula. É a negação da hipótese `QuedaEstrita` de
  `TGLExt.Kimi.OComprimentoDaQuedaPorGradiente` (citado, não importado): lá, uma queda estrita
  acha o chão em no máximo `|φ|` passos — prazo linear. A seleção da tangente não fornece essa
  queda, e por isso o prazo linear dele continua condicionado.

`AFronteira` NÃO se move: a seleção decide quando a coordenada já separa as discordâncias, e
separar as discordâncias é ter o Nome. É a mesma parede da ordem lida — a ordem é barata, o
corte é a cota.
-/

namespace TGLExt.AParedeDaSelecaoDaTangente

open TGLExt TGLExt.TraducaoTuring Cube418
open TGLExt.OComprimentoDaEmergenciaEliptica
open TGLExt.OComprimentoDaSelecaoDaTangente

variable {n : ℕ}

/-! ## 1. O que o índice da tangente de fato é -/

/-- ★★★ Como `betaBloch` é decrescente, o índice selecionado (o de maior resistência) é o de
MENOR coordenada de Bloch. -/
theorem o_indice_da_tangente_e_o_de_menor_coordenada {ι : Type*} [Fintype ι] [Nonempty ι]
    (z : ι → ℝ) (hz : CoordenadaInterior z) (j : ι) :
    z (indiceDaTangente z hz) ≤ z j := by
  have h := indiceDaTangente_maximiza z hz j
  simp only [betaBloch] at h
  linarith

/-! ## 2. A hipótese está fora da fita -/

/-- Um polo booleano nunca é interior. -/
theorem o_polo_nao_e_interior (b : Bool) : ¬ (-1 < zDoBit b ∧ zDoBit b < 1) := by
  cases b <;> norm_num [zDoBit]

/-- ★★★★ Nenhuma leitura booleana satisfaz `CoordenadaInterior`. -/
theorem a_leitura_booleana_nao_e_interior {ι : Type*} [Nonempty ι] (f : ι → Bool) :
    ¬ CoordenadaInterior (fun i => zDoBit (f i)) := by
  rintro ⟨hint, -⟩
  exact o_polo_nao_e_interior (f (Classical.arbitrary ι)) (hint (Classical.arbitrary ι))

/-- ★★★★ O pombo da seleção: com coordenadas em dois valores e três índices distintos, a
injetividade cai. -/
theorem o_pombo_da_selecao {ι : Type*} (z : ι → ℝ) (a b : ℝ)
    (h : ∀ i, z i = a ∨ z i = b) {i j k : ι} (hij : i ≠ j) (hik : i ≠ k) (hjk : j ≠ k) :
    ¬ Function.Injective z := by
  intro hz
  rcases h i with hi | hi <;> rcases h j with hj | hj <;> rcases h k with hk | hk
  · exact hij (hz (hi.trans hj.symm))
  · exact hij (hz (hi.trans hj.symm))
  · exact hik (hz (hi.trans hk.symm))
  · exact hjk (hz (hj.trans hk.symm))
  · exact hjk (hz (hj.trans hk.symm))
  · exact hik (hz (hi.trans hk.symm))
  · exact hij (hz (hi.trans hj.symm))
  · exact hij (hz (hi.trans hj.symm))

/-- ★★★★ Em particular, a leitura booleana de três índices nunca é injetiva: dois empatam. -/
theorem o_pombo_booleano {ι : Type*} (f : ι → Bool) {i j k : ι}
    (hij : i ≠ j) (hik : i ≠ k) (hjk : j ≠ k) :
    ¬ Function.Injective (fun i => zDoBit (f i)) :=
  o_pombo_da_selecao _ 1 (-1) (fun i => by cases h : f i <;> norm_num [zDoBit, h]) hij hik hjk

/-- ★★★★ O que a hipótese custa: sob `CoordenadaInterior`, a imagem de `z` tem exatamente
`n` valores distintos. -/
theorem a_coordenada_interior_escreve_n_valores {ι : Type*} [Fintype ι] [DecidableEq ι]
    (z : ι → ℝ) (hz : CoordenadaInterior z) :
    (Finset.univ.image z).card = Fintype.card ι := by
  rw [Finset.card_image_of_injective _ hz.2, Finset.card_univ]

/-- E todos esses valores moram no intervalo aberto. -/
theorem as_coordenadas_moram_no_interior {ι : Type*} [Fintype ι] [DecidableEq ι]
    (z : ι → ℝ) (hz : CoordenadaInterior z) {x : ℝ} (hx : x ∈ Finset.univ.image z) :
    -1 < x ∧ x < 1 := by
  obtain ⟨i, -, rfl⟩ := Finset.mem_image.mp hx
  exact hz.1 i

/-! ## 3. O corte é o Nome -/

/-- ★★★★ Conhecer o conjunto das discordâncias É conhecer o Nome. -/
theorem o_nome_sai_do_conjunto_das_discordancias (s w : Fin n → Bool) :
    (fun i => if w i ≠ s i then !w i else w i) = s := by
  funext i
  rcases Bool.eq_false_or_eq_true (w i) with hw | hw <;>
    rcases Bool.eq_false_or_eq_true (s i) with hs | hs <;>
    rw [hw, hs] <;> decide

/-- ★★★★ Uma coordenada fiel (toda discordância acima de toda concordância) é um corte. -/
theorem a_coordenada_fiel_e_um_corte {ι : Type*} [Fintype ι] (D : ι → Prop)
    (z : ι → ℝ) (hfiel : ∀ i j, D i → ¬ D j → z j < z i) :
    ∃ t : ℝ, ∀ i, D i ↔ t < z i := by
  classical
  by_cases hE : (Finset.univ.filter (fun i => ¬ D i)).Nonempty
  · obtain ⟨m, hmE, hm⟩ :=
      Finset.exists_max_image (Finset.univ.filter (fun i => ¬ D i)) z hE
    have hmD : ¬ D m := (Finset.mem_filter.mp hmE).2
    refine ⟨z m, fun i => ⟨fun hi => hfiel i m hi hmD, fun hlt => ?_⟩⟩
    by_contra hi
    have hiE : i ∈ Finset.univ.filter (fun i => ¬ D i) :=
      Finset.mem_filter.mpr ⟨Finset.mem_univ i, hi⟩
    exact absurd (hm i hiE) (not_le.mpr hlt)
  · rcases isEmpty_or_nonempty ι with hι | hι
    · exact ⟨0, fun i => (hι.false i).elim⟩
    · obtain ⟨m, -, hm⟩ :=
        Finset.exists_min_image (Finset.univ : Finset ι) z Finset.univ_nonempty
      refine ⟨z m - 1, fun i => ⟨fun _ => ?_, fun _ => ?_⟩⟩
      · have := hm i (Finset.mem_univ i)
        linarith
      · by_contra hi
        exact hE ⟨i, Finset.mem_filter.mpr ⟨Finset.mem_univ i, hi⟩⟩

/-- ★★★★ Do corte o Nome sai de uma vez, a partir da palavra. -/
theorem o_nome_sai_do_corte (s w : Fin n → Bool) (z : Fin n → ℝ)
    (hfiel : ∀ i j, w i ≠ s i → w j = s j → z j < z i) :
    ∃ t : ℝ, (fun i => if t < z i then !w i else w i) = s := by
  obtain ⟨t, ht⟩ := a_coordenada_fiel_e_um_corte (fun i => w i ≠ s i) z
    (fun i j hi hj => hfiel i j hi (not_not.mp hj))
  refine ⟨t, ?_⟩
  funext i
  by_cases h : t < z i
  · have hne : w i ≠ s i := (ht i).mpr h
    rw [if_pos h]
    revert hne
    rcases Bool.eq_false_or_eq_true (w i) with hw | hw <;>
      rcases Bool.eq_false_or_eq_true (s i) with hs | hs <;>
      rw [hw, hs] <;> decide
  · have heq : w i = s i := not_not.mp (fun hne => h ((ht i).mp hne))
    rw [if_neg h]
    exact heq

/-! ## 4. O par de coordenadas dos contraexemplos -/

/-- Dois valores interiores e distintos dão uma coordenada interior em dois índices. -/
theorem par_interior {a b : ℝ} (ha : -1 < a) (ha' : a < 1) (hb : -1 < b) (hb' : b < 1)
    (hab : a ≠ b) : CoordenadaInterior (![a, b] : Fin 2 → ℝ) := by
  constructor
  · intro i
    fin_cases i
    · exact ⟨ha, ha'⟩
    · exact ⟨hb, hb'⟩
  · intro x y hxy
    fin_cases x <;> fin_cases y
    · rfl
    · exact absurd (show a = b from hxy) hab
    · exact absurd (show a = b from hxy.symm) hab
    · rfl

/-- Quando o segundo valor é o menor, o índice da tangente é o segundo. -/
theorem indice_do_par {a b : ℝ} (h : CoordenadaInterior (![a, b] : Fin 2 → ℝ)) (hba : b < a) :
    indiceDaTangente (![a, b] : Fin 2 → ℝ) h = 1 := by
  refine (indiceDaTangente_unico _ h 1 fun j => ?_).symm
  fin_cases j
  · show betaBloch a ≤ betaBloch b
    simp only [betaBloch]
    linarith
  · show betaBloch b ≤ betaBloch b
    exact le_refl _

/-- Quando o primeiro valor é o menor, o índice da tangente é o primeiro. -/
theorem indice_do_par' {a b : ℝ} (h : CoordenadaInterior (![a, b] : Fin 2 → ℝ)) (hab : a < b) :
    indiceDaTangente (![a, b] : Fin 2 → ℝ) h = 0 := by
  refine (indiceDaTangente_unico _ h 0 fun j => ?_).symm
  fin_cases j
  · show betaBloch a ≤ betaBloch a
    exact le_refl _
  · show betaBloch b ≤ betaBloch a
    simp only [betaBloch]
    linarith

/-! ## 5. As paredes -/

/-- ★★★★ PAREDE. A mesma coordenada fiel, interior e injetiva serve a dois Nomes diferentes:
a tangente dá a ordem das letras, não o corte. -/
theorem a_coordenada_fiel_nao_determina_o_nome :
    ∃ (w s₁ s₂ : Fin 2 → Bool) (z : Fin 2 → ℝ),
      s₁ ≠ s₂ ∧ CoordenadaInterior z ∧
      (∀ i j, w i ≠ s₁ i → w j = s₁ j → z j < z i) ∧
      (∀ i j, w i ≠ s₂ i → w j = s₂ j → z j < z i) := by
  refine ⟨fun _ => true, ![false, true], ![false, false], ![1 / 2, 1 / 4], ?_,
    par_interior (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num), ?_, ?_⟩
  · intro h
    have h1 := congrFun h 1
    norm_num at h1
  · intro i j hi hj
    fin_cases i <;> fin_cases j
    · exact absurd hj (by decide)
    · show (1 / 4 : ℝ) < 1 / 2
      norm_num
    · exact absurd hi (by decide)
    · exact absurd hi (by decide)
  · intro i j hi hj
    fin_cases i <;> fin_cases j <;> exact absurd hj (by decide)

/-- ★★★★ PAREDE. Sem fidelidade, o índice selecionado pode ser uma letra que já concorda com o
Nome, enquanto o erro fica noutra letra. -/
theorem a_selecao_pode_apontar_uma_concordancia :
    ∃ (w s : Fin 2 → Bool) (z : Fin 2 → ℝ) (hz : CoordenadaInterior z),
      w (indiceDaTangente z hz) = s (indiceDaTangente z hz) ∧ ∃ i, w i ≠ s i := by
  have hz : CoordenadaInterior (![1 / 2, 1 / 4] : Fin 2 → ℝ) :=
    par_interior (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
  have hidx : indiceDaTangente (![1 / 2, 1 / 4] : Fin 2 → ℝ) hz = 1 :=
    indice_do_par hz (by norm_num)
  refine ⟨fun _ => true, ![false, true], ![1 / 2, 1 / 4], hz, ?_, ⟨0, ?_⟩⟩
  · rw [hidx]
    decide
  · decide

/-- O passo que inverte a letra de um índice. -/
def inverteLetra (w : Fin n → Bool) (i : Fin n) : Fin n → Bool :=
  Function.update w i (!w i)

/-- ★★★★ PAREDE. Inverter a letra do índice selecionado pode SUBIR o custo da fórmula: a
seleção da tangente não é uma queda estrita, logo não dá o prazo linear. -/
theorem a_tangente_pode_subir_o_custo :
    ∃ (φ : CNF 2) (w : Fin 2 → Bool) (z : Fin 2 → ℝ) (hz : CoordenadaInterior z),
      custoCNF φ w = 1 ∧ custoCNF φ (inverteLetra w (indiceDaTangente z hz)) = 2 := by
  have hz : CoordenadaInterior (![1 / 4, 1 / 2] : Fin 2 → ℝ) :=
    par_interior (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
  have hidx : indiceDaTangente (![1 / 4, 1 / 2] : Fin 2 → ℝ) hz = 0 :=
    indice_do_par' hz (by norm_num)
  refine ⟨[[⟨0, true⟩], [⟨1, true⟩]], ![true, false], ![1 / 4, 1 / 2], hz, by decide, ?_⟩
  rw [hidx]
  decide

/-! ## 6. Síntese -/

/-- ★★★★ A tangente entrega a ordem; o corte é o que decide, e o corte não sai da ordem.
Na fita (leitura booleana) a hipótese da seleção não vale; dada uma coordenada fiel, o Nome sai de
um corte; a mesma coordenada fiel serve a dois Nomes; e o passo da tangente pode subir o custo.
`AFronteira` não se move. -/
theorem a_tangente_da_a_ordem_nao_o_corte :
    (∀ (f : Fin 1 → Bool), ¬ CoordenadaInterior (fun i => zDoBit (f i))) ∧
    (∀ (s w : Fin 2 → Bool), (fun i => if w i ≠ s i then !w i else w i) = s) ∧
    (∃ (w s₁ s₂ : Fin 2 → Bool) (z : Fin 2 → ℝ),
      s₁ ≠ s₂ ∧ CoordenadaInterior z ∧
      (∀ i j, w i ≠ s₁ i → w j = s₁ j → z j < z i) ∧
      (∀ i j, w i ≠ s₂ i → w j = s₂ j → z j < z i)) ∧
    (∃ (φ : CNF 2) (w : Fin 2 → Bool) (z : Fin 2 → ℝ) (hz : CoordenadaInterior z),
      custoCNF φ w = 1 ∧ custoCNF φ (inverteLetra w (indiceDaTangente z hz)) = 2) :=
  ⟨fun f => a_leitura_booleana_nao_e_interior f,
    fun s w => o_nome_sai_do_conjunto_das_discordancias s w,
    a_coordenada_fiel_nao_determina_o_nome,
    a_tangente_pode_subir_o_custo⟩

#print axioms o_indice_da_tangente_e_o_de_menor_coordenada
#print axioms a_leitura_booleana_nao_e_interior
#print axioms o_pombo_booleano
#print axioms a_coordenada_interior_escreve_n_valores
#print axioms o_nome_sai_do_corte
#print axioms a_coordenada_fiel_nao_determina_o_nome
#print axioms a_selecao_pode_apontar_uma_concordancia
#print axioms a_tangente_pode_subir_o_custo
#print axioms a_tangente_da_a_ordem_nao_o_corte

end TGLExt.AParedeDaSelecaoDaTangente
