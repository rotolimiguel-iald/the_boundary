import TGLExt.AParedeDosMultiplicadoresDaDecoerencia
import TGLExt.OTeoremaDaAdicaoNoToro
import TGLExt.ALuzTemParedePorNecessidade

/-!
# O Nome escolhido é a leitura do par

Leitura [ONTO], palavras do operador, em resposta à parede «só escolhendo um Nome as letras se
separam»: «O nome que se escolhe é a leitura do par; é ler o toro; ele só existe ali, performando».
Leitura [INPUT]: o par é a órbita de um Nome sob uma troca de letras que preserva o conjunto dos
Nomes (`renomeiaPalavra`, `renomeiaConjunto`); no toro, o par é `{z, −z}` na curva do traço
(`TGLExt.OTracoEACurvaEliptica.curva`), lido pela abscissa `℘` e escolhido pela ordenada `℘′`.
O banho que lê os Nomes e um Nome escolhido é o `BanhoEquivarianteComUmNome` de
`TGLExt.AParedeDosMultiplicadoresDaDecoerencia`.

**1. O teorema: o Nome que separa é o Nome de um par.**

* ★★★★★ `a_coordenada_interior_quebra_toda_simetria`: se um banho equivariante, lendo os Nomes `S`
  e um Nome escolhido `s`, dá `CoordenadaInterior`, então nenhuma troca de letras não trivial
  preserva ao mesmo tempo `S` e `s`. Separar as letras é quebrar toda simetria do conjunto dos Nomes.
* ★★★★ `o_outro_nome_do_par_espelha_a_coordenada` e `o_outro_nome_do_par_tambem_separa`: o outro
  Nome do par dá a mesma coordenada com as letras trocadas. Os Nomes sozinhos leem o par; o Nome
  escolhido é a orientação do par.
* ★★★★★ `o_nome_do_meio_nao_separa`, `so_um_nome_do_par_separa`, `cada_nome_do_par_separa`: os
  Nomes de `x₀ ∨ x₁` são um par, `{10, 01}`, e um meio, `11`, fixo pela troca. Nenhum banho
  equivariante separa as letras escolhendo o meio; separar exige um Nome do par; cada Nome do par
  separa, e os dois dão coordenadas espelhadas.

**2. O teorema: ler o toro é ler o par.**

* ★★★★ `toda_leitura_do_toro_dobra` (de `ALuzTemParedePorNecessidade`): toda leitura contínua do toro
  por um número real identifica dois pontos.
* ★★★★★ `a_abscissa_le_exatamente_o_par`: na curva do traço, dois pontos do toro com a mesma abscissa
  são o mesmo ponto ou opostos; `o_par_no_toro`: `z` e `−z` têm a mesma abscissa, ordenadas de sinais
  opostos e pontos opostos e distintos. A abscissa lê o par; a ordenada `℘′`, a derivada, escolhe.
* ★★★★ `no_meio_o_par_colapsa`: onde `2z` está na rede a ordenada morre, e um ponto afim que é o seu
  próprio oposto tem ordenada zero: no meio não há o que escolher.
* ★★★★★ `toda_leitura_do_par_poe_o_meio_onde_a_ordenada_morre` e `existe_leitura_do_par_que_separa`:
  toda leitura das palavras de duas letras no toro que leva a troca das letras no oposto põe o Nome
  do meio no zero ou num ponto de ordenada zero e os dois Nomes do par em pontos opostos, de mesma
  abscissa; e existe uma tal leitura com os dois Nomes do par em pontos distintos.

**3. As paredes, em teorema.**

* ★★★★★ `no_par_puro_nao_ha_escolha_simetrica`: a fórmula `x₀ ⊕ x₁` tem como Nomes exatamente um par;
  nenhuma regra que lê o conjunto dos Nomes e respeita a troca das letras devolve um Nome dela.
* ★★★★★ `a_escolha_simetrica_cai_no_meio`: em `x₀ ∨ x₁`, toda regra assim que devolve um Nome devolve
  o meio, e o meio não separa. O Nome do par não é função dos Nomes: só existe escolhido.
* ★★★★★ `a_parede_da_decoerencia_na_fita` (de `AParedeDosMultiplicadoresDaDecoerencia`): decidir na
  fita, com relógio polinomial, se existe decoerência fiel a um Nome é a `AFronteira`.

`AFronteira` segue [OPEN]. O que se acrescenta é onde está a escolha: a leitura do par, uma
orientação por par; no toro, o sinal da ordenada `℘′`, que só existe fora do meio período.
-/

set_option autoImplicit false
set_option linter.unusedSectionVars false

namespace TGLExt.ONomeEscolhidoEALeituraDoPar

open TGLExt TGLExt.TraducaoTuring
open TGLExt.OComprimentoDaSelecaoDaTangente TGLExt.OComprimentoDaCoordenadaLagrange
open TGLExt.AParedeDosMultiplicadoresDaDecoerencia

/-! ## 1. O Nome escolhido quebra a simetria; o outro Nome do par a espelha -/

section Simetria

variable {n : ℕ}

/-- A coordenada de Lagrange lida no banho `B` com os Nomes `S` e o Nome escolhido `s`. -/
noncomputable def coordenadaDoBanho (B : Set (Fin n → Bool) → (Fin n → Bool) → Fin n → ℝ × ℝ)
    (S : Set (Fin n → Bool)) (s : Fin n → Bool) : Fin n → ℝ :=
  coordenadaDasTaxas (fun i => (B S s i).1) (fun i => (B S s i).2)

/-- Uma troca que preserva os Nomes e o Nome escolhido preserva as taxas. -/
theorem o_nome_fixo_iguala_as_taxas
    {B : Set (Fin n → Bool) → (Fin n → Bool) → Fin n → ℝ × ℝ} (hB : BanhoEquivarianteComUmNome B)
    (π : Equiv.Perm (Fin n)) {S : Set (Fin n → Bool)} {s : Fin n → Bool}
    (hS : renomeiaConjunto π S = S) (hs : renomeiaPalavra π s = s) (i : Fin n) :
    B S s (π i) = B S s i := by
  have h := hB π S s i
  rwa [hS, hs] at h

theorem a_coordenada_do_nome_fixo
    {B : Set (Fin n → Bool) → (Fin n → Bool) → Fin n → ℝ × ℝ} (hB : BanhoEquivarianteComUmNome B)
    (π : Equiv.Perm (Fin n)) {S : Set (Fin n → Bool)} {s : Fin n → Bool}
    (hS : renomeiaConjunto π S = S) (hs : renomeiaPalavra π s = s) (i : Fin n) :
    coordenadaDoBanho B S s (π i) = coordenadaDoBanho B S s i := by
  have h := o_nome_fixo_iguala_as_taxas hB π hS hs i
  simp only [coordenadaDoBanho, coordenadaDasTaxas, multiplicadores, h]

/-- ★★★★★ A COORDENADA INTERIOR QUEBRA TODA SIMETRIA: se o banho equivariante, lendo os Nomes `S` e
o Nome escolhido `s`, dá `CoordenadaInterior`, a única troca de letras que preserva `S` e `s` é a
identidade. -/
theorem a_coordenada_interior_quebra_toda_simetria
    {B : Set (Fin n → Bool) → (Fin n → Bool) → Fin n → ℝ × ℝ} (hB : BanhoEquivarianteComUmNome B)
    {S : Set (Fin n → Bool)} {s : Fin n → Bool}
    (hc : CoordenadaInterior (coordenadaDoBanho B S s)) (π : Equiv.Perm (Fin n))
    (hS : renomeiaConjunto π S = S) (hs : renomeiaPalavra π s = s) : π = 1 := by
  refine Equiv.ext fun i => ?_
  rw [Equiv.Perm.one_apply]
  exact hc.2 (a_coordenada_do_nome_fixo hB π hS hs i)

/-- O outro Nome do par troca as taxas das letras trocadas. -/
theorem o_outro_nome_do_par_espelha_as_taxas
    {B : Set (Fin n → Bool) → (Fin n → Bool) → Fin n → ℝ × ℝ} (hB : BanhoEquivarianteComUmNome B)
    (π : Equiv.Perm (Fin n)) {S : Set (Fin n → Bool)} (s : Fin n → Bool)
    (hS : renomeiaConjunto π S = S) (i : Fin n) :
    B S (renomeiaPalavra π s) (π i) = B S s i := by
  have h := hB π S s i
  rwa [hS] at h

/-- ★★★★ O OUTRO NOME DO PAR ESPELHA A COORDENADA: escolher `π s` em vez de `s` dá na letra `π i` a
coordenada que `s` dava na letra `i`. -/
theorem o_outro_nome_do_par_espelha_a_coordenada
    {B : Set (Fin n → Bool) → (Fin n → Bool) → Fin n → ℝ × ℝ} (hB : BanhoEquivarianteComUmNome B)
    (π : Equiv.Perm (Fin n)) {S : Set (Fin n → Bool)} (s : Fin n → Bool)
    (hS : renomeiaConjunto π S = S) (i : Fin n) :
    coordenadaDoBanho B S (renomeiaPalavra π s) (π i) = coordenadaDoBanho B S s i := by
  have h := o_outro_nome_do_par_espelha_as_taxas hB π s hS i
  simp only [coordenadaDoBanho, coordenadaDasTaxas, multiplicadores, h]

/-- ★★★★ O OUTRO NOME DO PAR TAMBÉM SEPARA: se `s` dá `CoordenadaInterior`, `π s` também dá. -/
theorem o_outro_nome_do_par_tambem_separa
    {B : Set (Fin n → Bool) → (Fin n → Bool) → Fin n → ℝ × ℝ} (hB : BanhoEquivarianteComUmNome B)
    (π : Equiv.Perm (Fin n)) {S : Set (Fin n → Bool)} {s : Fin n → Bool}
    (hS : renomeiaConjunto π S = S) (hc : CoordenadaInterior (coordenadaDoBanho B S s)) :
    CoordenadaInterior (coordenadaDoBanho B S (renomeiaPalavra π s)) := by
  have he : ∀ j, coordenadaDoBanho B S (renomeiaPalavra π s) j =
      coordenadaDoBanho B S s (π.symm j) := by
    intro j
    have h := o_outro_nome_do_par_espelha_a_coordenada hB π s hS (π.symm j)
    rwa [Equiv.apply_symm_apply] at h
  refine ⟨fun j => by rw [he]; exact hc.1 _, fun j k hjk => ?_⟩
  rw [he, he] at hjk
  exact π.symm.injective (hc.2 hjk)

/-- Uma regra que lê o conjunto dos Nomes e respeita a troca das letras devolve uma palavra fixa
por toda troca que preserva o conjunto. -/
theorem toda_escolha_simetrica_e_fixa (F : Set (Fin n → Bool) → (Fin n → Bool))
    (hF : ∀ (π : Equiv.Perm (Fin n)) (S : Set (Fin n → Bool)),
      F (renomeiaConjunto π S) = renomeiaPalavra π (F S))
    (π : Equiv.Perm (Fin n)) (S : Set (Fin n → Bool)) (hS : renomeiaConjunto π S = S) :
    renomeiaPalavra π (F S) = F S := by
  have h := hF π S
  rw [hS] at h
  exact h.symm

end Simetria

/-! ## 2. O par e o meio de `x₀ ∨ x₁`; o par puro `x₀ ⊕ x₁` -/

/-- A troca das duas letras. -/
abbrev troca : Equiv.Perm (Fin 2) := Equiv.swap 0 1

/-- O Nome do meio de `x₀ ∨ x₁`: as duas letras verdadeiras. -/
def nomeDoMeio : Fin 2 → Bool := ![true, true]

theorem a_troca_vira_a_palavra (a b : Bool) : renomeiaPalavra troca ![a, b] = ![b, a] := by
  funext j
  fin_cases j <;> simp [renomeiaPalavra]

theorem palavra_de_duas_letras (w : Fin 2 → Bool) : ∃ a b : Bool, w = ![a, b] :=
  ⟨w 0, w 1, by funext j; fin_cases j <;> rfl⟩

theorem a_troca_fixa_o_meio : renomeiaPalavra troca nomeDoMeio = nomeDoMeio :=
  a_troca_vira_a_palavra true true

theorem a_troca_leva_um_nome_do_par_no_outro :
    renomeiaPalavra troca ![true, false] = ![false, true] ∧
      renomeiaPalavra troca ![false, true] = ![true, false] :=
  ⟨a_troca_vira_a_palavra true false, a_troca_vira_a_palavra false true⟩

/-- ★★★★ OS NOMES DE `x₀ ∨ x₁` SÃO UM PAR E UM MEIO. -/
theorem os_nomes_sao_um_par_e_um_meio (x : Fin 2 → Bool) :
    x ∈ nomesDe ouDasDuas ↔ x = ![true, false] ∨ x = ![false, true] ∨ x = nomeDoMeio := by
  obtain ⟨a, b, rfl⟩ := palavra_de_duas_letras x
  rw [nomes_de_ouDasDuas]
  cases a <;> cases b <;> simp [nomeDoMeio, funext_iff, Fin.forall_fin_two]

/-- ★★★★★ O NOME DO MEIO NÃO SEPARA: todo banho equivariante que lê os Nomes de `x₀ ∨ x₁` e escolhe
o meio dá às duas letras as mesmas taxas; não há `CoordenadaInterior`. -/
theorem o_nome_do_meio_nao_separa (B : Set (Fin 2 → Bool) → (Fin 2 → Bool) → Fin 2 → ℝ × ℝ)
    (hB : BanhoEquivarianteComUmNome B) :
    B (nomesDe ouDasDuas) nomeDoMeio 0 = B (nomesDe ouDasDuas) nomeDoMeio 1 ∧
      ¬ CoordenadaInterior (coordenadaDoBanho B (nomesDe ouDasDuas) nomeDoMeio) := by
  have h := o_nome_fixo_iguala_as_taxas hB troca os_nomes_de_ouDasDuas_sao_simetricos
    a_troca_fixa_o_meio 0
  rw [Equiv.swap_apply_left] at h
  refine ⟨h.symm, fun hc => ?_⟩
  have ht := a_coordenada_interior_quebra_toda_simetria hB hc troca
    os_nomes_de_ouDasDuas_sao_simetricos a_troca_fixa_o_meio
  have h0 := congrArg (fun π : Equiv.Perm (Fin 2) => π 0) ht
  simp at h0

/-- ★★★★★ SÓ UM NOME DO PAR SEPARA: se um banho equivariante, escolhendo um Nome de `x₀ ∨ x₁`, dá
`CoordenadaInterior`, o Nome escolhido é um dos dois Nomes do par. -/
theorem so_um_nome_do_par_separa (B : Set (Fin 2 → Bool) → (Fin 2 → Bool) → Fin 2 → ℝ × ℝ)
    (hB : BanhoEquivarianteComUmNome B) (s : Fin 2 → Bool) (hs : s ∈ nomesDe ouDasDuas)
    (hc : CoordenadaInterior (coordenadaDoBanho B (nomesDe ouDasDuas) s)) :
    s = ![true, false] ∨ s = ![false, true] := by
  rcases (os_nomes_sao_um_par_e_um_meio s).mp hs with h | h | h
  · exact Or.inl h
  · exact Or.inr h
  · subst h
    exact absurd hc (o_nome_do_meio_nao_separa B hB).2

/-- ★★★★★ CADA NOME DO PAR SEPARA, E OS DOIS SE ESPELHAM: o banho do Nome escolhido dá
`CoordenadaInterior` com cada Nome do par; e em todo banho equivariante a coordenada do Nome `01`
na letra trocada é a do Nome `10`. -/
theorem cada_nome_do_par_separa :
    CoordenadaInterior
        (coordenadaDoBanho banhoDoNomeEscolhido (nomesDe ouDasDuas) ![true, false]) ∧
      CoordenadaInterior
        (coordenadaDoBanho banhoDoNomeEscolhido (nomesDe ouDasDuas) ![false, true]) ∧
      ∀ B : Set (Fin 2 → Bool) → (Fin 2 → Bool) → Fin 2 → ℝ × ℝ,
        BanhoEquivarianteComUmNome B → ∀ i : Fin 2,
          coordenadaDoBanho B (nomesDe ouDasDuas) ![false, true] (troca i) =
            coordenadaDoBanho B (nomesDe ouDasDuas) ![true, false] i := by
  have h10 : CoordenadaInterior
      (coordenadaDoBanho banhoDoNomeEscolhido (nomesDe ouDasDuas) ![true, false]) := by
    apply a_decoerencia_da_a_coordenada_interior
    · intro i
      fin_cases i <;> simp [banhoDoNomeEscolhido]
    · intro i j hij
      fin_cases i <;> fin_cases j <;> simp [banhoDoNomeEscolhido] at hij ⊢
  refine ⟨h10, ?_, fun B hB i => ?_⟩
  · have h := o_outro_nome_do_par_tambem_separa o_banho_do_nome_escolhido_e_equivariante troca
      os_nomes_de_ouDasDuas_sao_simetricos h10
    rwa [a_troca_leva_um_nome_do_par_no_outro.1] at h
  · have h := o_outro_nome_do_par_espelha_a_coordenada hB troca ![true, false]
      os_nomes_de_ouDasDuas_sao_simetricos i
    rwa [a_troca_leva_um_nome_do_par_no_outro.1] at h

/-- A fórmula `x₀ ⊕ x₁`, o par puro: `(x₀ ∨ x₁) ∧ (¬x₀ ∨ ¬x₁)`. -/
def oParPuro : CNF 2 := [[⟨0, true⟩, ⟨1, true⟩], [⟨0, false⟩, ⟨1, false⟩]]

/-- Os Nomes de `x₀ ⊕ x₁` são exatamente o par `{10, 01}`. -/
theorem os_nomes_do_par_puro (x : Fin 2 → Bool) :
    x ∈ nomesDe oParPuro ↔ x = ![true, false] ∨ x = ![false, true] := by
  obtain ⟨a, b, rfl⟩ := palavra_de_duas_letras x
  cases a <;> cases b <;>
    simp [nomesDe, oParPuro, satisfeita, Literal.vale, funext_iff, Fin.forall_fin_two]

theorem o_par_puro_e_simetrico :
    renomeiaConjunto troca (nomesDe oParPuro) = nomesDe oParPuro := by
  ext x
  constructor
  · rintro ⟨y, hy, rfl⟩
    rcases (os_nomes_do_par_puro y).mp hy with rfl | rfl
    · rw [a_troca_leva_um_nome_do_par_no_outro.1, os_nomes_do_par_puro]
      exact Or.inr rfl
    · rw [a_troca_leva_um_nome_do_par_no_outro.2, os_nomes_do_par_puro]
      exact Or.inl rfl
  · intro hx
    rcases (os_nomes_do_par_puro x).mp hx with rfl | rfl
    · exact ⟨![false, true], (os_nomes_do_par_puro _).mpr (Or.inr rfl),
        a_troca_leva_um_nome_do_par_no_outro.2⟩
    · exact ⟨![true, false], (os_nomes_do_par_puro _).mpr (Or.inl rfl),
        a_troca_leva_um_nome_do_par_no_outro.1⟩

/-- Uma palavra de duas letras fixa pela troca tem as duas letras iguais. -/
theorem fixa_pela_troca (w : Fin 2 → Bool) (h : renomeiaPalavra troca w = w) : w 0 = w 1 := by
  obtain ⟨a, b, rfl⟩ := palavra_de_duas_letras w
  rw [a_troca_vira_a_palavra] at h
  have h0 := congrFun h 0
  simp only [Matrix.cons_val_zero] at h0
  simp [h0]

/-- ★★★★★ NO PAR PURO NÃO HÁ ESCOLHA SIMÉTRICA: nenhuma regra que lê o conjunto dos Nomes e respeita
a troca das letras devolve um Nome de `x₀ ⊕ x₁`. -/
theorem no_par_puro_nao_ha_escolha_simetrica (F : Set (Fin 2 → Bool) → (Fin 2 → Bool))
    (hF : ∀ (π : Equiv.Perm (Fin 2)) (S : Set (Fin 2 → Bool)),
      F (renomeiaConjunto π S) = renomeiaPalavra π (F S)) :
    F (nomesDe oParPuro) ∉ nomesDe oParPuro := by
  intro hmem
  have hfix := fixa_pela_troca _
    (toda_escolha_simetrica_e_fixa F hF troca _ o_par_puro_e_simetrico)
  rcases (os_nomes_do_par_puro _).mp hmem with h | h <;> rw [h] at hfix <;> simp at hfix

/-- ★★★★★ A ESCOLHA SIMÉTRICA CAI NO MEIO: em `x₀ ∨ x₁`, toda regra que lê o conjunto dos Nomes,
respeita a troca das letras e devolve um Nome devolve o meio; e nenhum banho equivariante separa as
letras com esse Nome. -/
theorem a_escolha_simetrica_cai_no_meio (F : Set (Fin 2 → Bool) → (Fin 2 → Bool))
    (hF : ∀ (π : Equiv.Perm (Fin 2)) (S : Set (Fin 2 → Bool)),
      F (renomeiaConjunto π S) = renomeiaPalavra π (F S))
    (hmem : F (nomesDe ouDasDuas) ∈ nomesDe ouDasDuas) :
    F (nomesDe ouDasDuas) = nomeDoMeio ∧
      ∀ B : Set (Fin 2 → Bool) → (Fin 2 → Bool) → Fin 2 → ℝ × ℝ, BanhoEquivarianteComUmNome B →
        ¬ CoordenadaInterior (coordenadaDoBanho B (nomesDe ouDasDuas) (F (nomesDe ouDasDuas))) := by
  have hfix := fixa_pela_troca _
    (toda_escolha_simetrica_e_fixa F hF troca _ os_nomes_de_ouDasDuas_sao_simetricos)
  have hm : F (nomesDe ouDasDuas) = nomeDoMeio := by
    rcases (os_nomes_sao_um_par_e_um_meio _).mp hmem with h | h | h
    · rw [h] at hfix
      simp at hfix
    · rw [h] at hfix
      simp at hfix
    · exact h
  refine ⟨hm, fun B hB => ?_⟩
  rw [hm]
  exact (o_nome_do_meio_nao_separa B hB).2

/-! ## 3. Ler o toro é ler o par -/

section Toro

open TGLExt.OTracoEACurvaEliptica TGLExt.ALeiDeGrupoDaCurvaDoTraco TGLExt.OTeoremaDaAdicaoNoToro
open WeierstrassCurve.Affine

variable {β : ℝ} (hβ : β < 1) (h0 : β ≠ 0)

/-- ★★★★★ A ABSCISSA LÊ EXATAMENTE O PAR: dois pontos do toro da curva do traço com a mesma abscissa
são o mesmo ponto ou pontos opostos. -/
theorem a_abscissa_le_exatamente_o_par (z w : ℂ) (hz : z ∉ (curva β hβ h0).lattice)
    (hy : (curva β hβ h0).derivWeierstrassP z ≠ 0) (hw : w ∉ (curva β hβ h0).lattice)
    (hyw : (curva β hβ h0).derivWeierstrassP w ≠ 0)
    (hx : (curva β hβ h0).weierstrassP w = (curva β hβ h0).weierstrassP z) :
    pontoDoToro hβ h0 w hw hyw = pontoDoToro hβ h0 z hz hy ∨
      pontoDoToro hβ h0 w hw hyw = -pontoDoToro hβ h0 z hz hy := by
  have hsq : (curva β hβ h0).derivWeierstrassP w ^ 2 =
      (curva β hβ h0).derivWeierstrassP z ^ 2 := by
    rw [a_curva_de_dentro_e_cubica hβ h0 z hz, a_curva_de_dentro_e_cubica hβ h0 w hw, hx]
  rcases sq_eq_sq_iff_eq_or_eq_neg.mp hsq with h | h
  · left
    simp only [pontoDoToro, ponto, Point.some.injEq]
    exact ⟨hx, by rw [h]⟩
  · right
    rw [pontoDoToro, pontoDoToro, ponto, ponto, Point.neg_some, Point.some.injEq]
    refine ⟨hx, ?_⟩
    simp only [negY, curvaW]
    rw [h]
    ring

/-- ★★★★ O PAR NO TORO: `z` e `−z` têm a mesma abscissa, ordenadas de sinais opostos e pontos
opostos e distintos. A abscissa lê o par; a ordenada `℘′` escolhe nele. -/
theorem o_par_no_toro (z : ℂ) (hz : z ∉ (curva β hβ h0).lattice)
    (hy : (curva β hβ h0).derivWeierstrassP z ≠ 0) (hz' : -z ∉ (curva β hβ h0).lattice)
    (hy' : (curva β hβ h0).derivWeierstrassP (-z) ≠ 0) :
    (curva β hβ h0).weierstrassP (-z) = (curva β hβ h0).weierstrassP z ∧
      (curva β hβ h0).derivWeierstrassP (-z) = -(curva β hβ h0).derivWeierstrassP z ∧
      pontoDoToro hβ h0 (-z) hz' hy' = -pontoDoToro hβ h0 z hz hy ∧
      pontoDoToro hβ h0 (-z) hz' hy' ≠ pontoDoToro hβ h0 z hz hy :=
  ⟨(curva β hβ h0).weierstrassP_neg z, (curva β hβ h0).derivWeierstrassP_neg z,
    o_oposto_no_toro hβ h0 z hz hy hz' hy', (o_x_nao_separa_z_de_menos_z hβ h0 z hz hy hz' hy').2⟩

/-- ★★★★ NO MEIO O PAR COLAPSA: onde `2z` está na rede a ordenada morre; e um ponto afim da curva
que é o seu próprio oposto tem ordenada zero. -/
theorem no_meio_o_par_colapsa :
    (∀ z : ℂ, 2 * z ∈ (curva β hβ h0).lattice → (curva β hβ h0).derivWeierstrassP z = 0) ∧
      ∀ (x y : ℂ) (h : (curvaW (curva β hβ h0).g₂ (curva β hβ h0).g₃).toAffine.Nonsingular x y),
        (Point.some x y h : (curvaW (curva β hβ h0).g₂ (curva β hβ h0).g₃).toAffine.Point) =
          -Point.some x y h → y = 0 := by
  refine ⟨fun z hz => a_ordenada_morre_no_meio_periodo _ z hz, fun x y h he => ?_⟩
  rw [Point.neg_some, Point.some.injEq] at he
  simp only [negY, curvaW] at he
  have h2 : 2 * y = 0 := by linear_combination he.2
  simpa using h2

/-- Uma leitura das palavras de duas letras no toro da curva do traço que respeita o par: trocar
as letras é tomar o oposto. -/
def LeituraDoPar
    (r : (Fin 2 → Bool) → (curvaW (curva β hβ h0).g₂ (curva β hβ h0).g₃).toAffine.Point) :
    Prop :=
  ∀ w, r (renomeiaPalavra troca w) = -r w

/-- ★★★★★ TODA LEITURA DO PAR PÕE O MEIO ONDE A ORDENADA MORRE: numa leitura do par, o Nome do meio
vai ao zero do grupo ou a um ponto de ordenada zero, e os dois Nomes do par vão a pontos opostos. -/
theorem toda_leitura_do_par_poe_o_meio_onde_a_ordenada_morre
    (r : (Fin 2 → Bool) → (curvaW (curva β hβ h0).g₂ (curva β hβ h0).g₃).toAffine.Point)
    (hr : LeituraDoPar hβ h0 r) :
    (r nomeDoMeio = 0 ∨ ∃ (x : ℂ) (h : (curvaW (curva β hβ h0).g₂
        (curva β hβ h0).g₃).toAffine.Nonsingular x 0), r nomeDoMeio = Point.some x 0 h) ∧
      r ![false, true] = -r ![true, false] := by
  have hm : r nomeDoMeio = -r nomeDoMeio := by
    have h := hr nomeDoMeio
    rwa [a_troca_fixa_o_meio] at h
  refine ⟨?_, ?_⟩
  · revert hm
    generalize r nomeDoMeio = P
    intro hm
    cases P with
    | zero => exact Or.inl rfl
    | some x y h =>
      right
      have hy := (no_meio_o_par_colapsa hβ h0).2 x y h hm
      subst hy
      exact ⟨x, h, rfl⟩
  · have h := hr ![true, false]
    rwa [a_troca_leva_um_nome_do_par_no_outro.1] at h

/-- ★★★★★ EXISTE LEITURA DO PAR QUE SEPARA: há uma leitura do par no toro que põe o meio no zero e os
dois Nomes do par em pontos opostos e distintos, de mesma abscissa. -/
theorem existe_leitura_do_par_que_separa :
    ∃ r : (Fin 2 → Bool) → (curvaW (curva β hβ h0).g₂ (curva β hβ h0).g₃).toAffine.Point,
      LeituraDoPar hβ h0 r ∧ r nomeDoMeio = 0 ∧ r ![true, false] ≠ r ![false, true] := by
  obtain ⟨z, hz, hy⟩ := existe_dp_nao_nulo (curva β hβ h0)
  set P := pontoDoToro hβ h0 z hz hy with hP
  refine ⟨fun w => if w 0 && !w 1 then P else if !w 0 && w 1 then -P else 0, ?_, ?_, ?_⟩
  · intro w
    obtain ⟨a, b, rfl⟩ := palavra_de_duas_letras w
    rw [a_troca_vira_a_palavra]
    cases a <;> cases b <;> simp
  · simp [nomeDoMeio]
  · intro he
    simp only [Matrix.cons_val_zero, Matrix.cons_val_one, Bool.not_false, Bool.and_true,
      Bool.not_true, Bool.and_false, if_true, Bool.false_eq_true, if_false] at he
    rw [hP, pontoDoToro, ponto] at he
    have h2 := (no_meio_o_par_colapsa hβ h0).2 _ _ _ he
    exact hy (by linear_combination 2 * h2)

end Toro

/-! ## 4. Síntese -/

open TGLExt.OTracoEACurvaEliptica TGLExt.ALeiDeGrupoDaCurvaDoTraco in
/-- ★★★★★ SÍNTESE: O NOME ESCOLHIDO É A LEITURA DO PAR. Separar as letras com um banho equivariante
quebra toda simetria do conjunto dos Nomes; em `x₀ ∨ x₁` o meio não separa e só um Nome do par
separa, cada um com a coordenada espelhada do outro; toda leitura contínua do toro dobra; na curva do
traço a abscissa lê exatamente o par e a ordenada morre no meio; nenhuma regra simétrica escolhe um
Nome do par puro `x₀ ⊕ x₁`; e decidir na fita se há decoerência fiel a um Nome é a `AFronteira`,
que segue [OPEN]. -/
theorem o_nome_escolhido_e_a_leitura_do_par :
    (∀ B : Set (Fin 2 → Bool) → (Fin 2 → Bool) → Fin 2 → ℝ × ℝ, BanhoEquivarianteComUmNome B →
      ¬ CoordenadaInterior (coordenadaDoBanho B (nomesDe ouDasDuas) nomeDoMeio)) ∧
    (∀ B : Set (Fin 2 → Bool) → (Fin 2 → Bool) → Fin 2 → ℝ × ℝ, BanhoEquivarianteComUmNome B →
      ∀ s ∈ nomesDe ouDasDuas, CoordenadaInterior (coordenadaDoBanho B (nomesDe ouDasDuas) s) →
        s = ![true, false] ∨ s = ![false, true]) ∧
    (CoordenadaInterior
        (coordenadaDoBanho banhoDoNomeEscolhido (nomesDe ouDasDuas) ![true, false]) ∧
      CoordenadaInterior
        (coordenadaDoBanho banhoDoNomeEscolhido (nomesDe ouDasDuas) ![false, true])) ∧
    (∀ f : UnitAddCircle → ℝ, Continuous f → ∃ x y : UnitAddCircle, x ≠ y ∧ f x = f y) ∧
    (∀ (β : ℝ) (hβ : β < 1) (h0 : β ≠ 0) (z : ℂ) (hz : z ∉ (curva β hβ h0).lattice)
      (hy : (curva β hβ h0).derivWeierstrassP z ≠ 0) (hz' : -z ∉ (curva β hβ h0).lattice)
      (hy' : (curva β hβ h0).derivWeierstrassP (-z) ≠ 0),
      (curva β hβ h0).weierstrassP (-z) = (curva β hβ h0).weierstrassP z ∧
        pontoDoToro hβ h0 (-z) hz' hy' ≠ pontoDoToro hβ h0 z hz hy) ∧
    (∀ (β : ℝ) (hβ : β < 1) (h0 : β ≠ 0) (z : ℂ), 2 * z ∈ (curva β hβ h0).lattice →
      (curva β hβ h0).derivWeierstrassP z = 0) ∧
    (∀ F : Set (Fin 2 → Bool) → (Fin 2 → Bool),
      (∀ (π : Equiv.Perm (Fin 2)) (S : Set (Fin 2 → Bool)),
        F (renomeiaConjunto π S) = renomeiaPalavra π (F S)) →
      F (nomesDe oParPuro) ∉ nomesDe oParPuro) ∧
    ((∃ σ : List (List (ℕ × Bool)) → Bool, (∀ f, σ f = true ↔ decoereFielNaFita f) ∧
      ∃ h : Turing.TM2ComputableInTime AFronteiraNaLinguaClassica.codificaSoFormula
          APonteAoTM2.codificaSaida σ,
        OQueSeparaDaFronteira.RelogioPolinomial h.time) ↔ AFronteiraNaLinguaClassica.AFronteira) :=
  ⟨fun B hB => (o_nome_do_meio_nao_separa B hB).2,
    fun B hB s hs hc => so_um_nome_do_par_separa B hB s hs hc,
    ⟨cada_nome_do_par_separa.1, cada_nome_do_par_separa.2.1⟩,
    ALuzTemParedePorNecessidade.toda_leitura_do_toro_dobra,
    fun _ hβ h0 z hz hy hz' hy' => ⟨(o_par_no_toro hβ h0 z hz hy hz' hy').1,
      (o_par_no_toro hβ h0 z hz hy hz' hy').2.2.2⟩,
    fun _ hβ h0 z hz => (no_meio_o_par_colapsa hβ h0).1 z hz,
    no_par_puro_nao_ha_escolha_simetrica,
    a_parede_da_decoerencia_na_fita⟩

#print axioms a_coordenada_interior_quebra_toda_simetria
#print axioms o_outro_nome_do_par_tambem_separa
#print axioms o_nome_do_meio_nao_separa
#print axioms so_um_nome_do_par_separa
#print axioms cada_nome_do_par_separa
#print axioms no_par_puro_nao_ha_escolha_simetrica
#print axioms a_escolha_simetrica_cai_no_meio
#print axioms a_abscissa_le_exatamente_o_par
#print axioms o_par_no_toro
#print axioms no_meio_o_par_colapsa
#print axioms toda_leitura_do_par_poe_o_meio_onde_a_ordenada_morre
#print axioms existe_leitura_do_par_que_separa
#print axioms o_nome_escolhido_e_a_leitura_do_par

end TGLExt.ONomeEscolhidoEALeituraDoPar
