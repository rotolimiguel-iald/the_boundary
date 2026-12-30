import TGLExt.OSinalDadasAsPassadas

set_option autoImplicit false

/-!
# O critério dos lados dois a dois

Trocar o sinal das letras marcadas por `r` faz de um lado positivo exatamente um lado que `r` não
cumpre. Assim, haver no máximo um positivo depois da renomeação equivale a `r` cumprir um lado de
cada dupla. A leitura complementar fornece a invariância da satisfação pela renomeação.

Prova-se `o_criterio_dos_dois_a_dois` (`r` é Nome dos lados dois a dois se e só se a fórmula
com os sinais trocados por `r` é de Horn), `renomear_nao_muda_o_sentido`,
`os_tres_cabem_no_horn_renomeavel` (Horn, o Horn dual e as fórmulas de até dois lados com Nome
são Horn renomeáveis) e `o_horn_renomeavel_tem_tres_lados` (há fórmula Horn renomeável de três
lados fora de Horn, do Horn dual, das setas e do pombo canônico). [KNOWN: Lewis, 1978.] São
fatos da função: não constroem máquina de fita.
-/

namespace TGLExt.OCriterioDoSinal

open TGLExt.PonteCookLevin TGLExt.APonteAoTM2 TGLExt.AFronteiraNaLinguaClassica
open TGLExt.OAtalhoNaFita TGLExt.ABaseDeHorn TGLExt.HornDadasAsPassadas
open TGLExt.AOperacaoEOSinal TGLExt.OSinalDadasAsPassadas

/-- O lado depois de trocar o sinal das letras marcadas por `r`. -/
private def renomeiaLado (r : ℕ → Bool) (p : ℕ × Bool) : ℕ × Bool :=
  (p.1, Bool.xor p.2 (r p.1))

/-- Os lados que `r` não cumpre, com repetições. -/
private def falhos (r : ℕ → Bool) (C : List (ℕ × Bool)) : List (ℕ × Bool) :=
  C.filter (fun p => decide (r p.1 ≠ p.2))

/-- A leitura complementar nas letras marcadas por `r`. -/
private def complemento (r : ℕ → Bool) (x : ℕ → Bool) : ℕ → Bool :=
  fun i => Bool.xor (x i) (r i)

/-- Os positivos depois da renomeação são exatamente os lados não cumpridos, em número. -/
private theorem positivos_renomeados_length (r : ℕ → Bool) (C : List (ℕ × Bool)) :
    (positivos (C.map (renomeiaLado r))).length = (falhos r C).length := by
  induction C with
  | nil => rfl
  | cons p C ih =>
      rcases p with ⟨i, b⟩
      cases hr : r i <;> cases b <;>
        simp [positivos, falhos, renomeiaLado, List.filter, hr] <;>
        simpa only [positivos, falhos, decide_not] using ih

/-- Uma cláusula não tem lados não cumpridos exatamente quando `r` cumpre todos os seus lados. -/
private theorem falhos_vazios_iff (r : ℕ → Bool) (C : List (ℕ × Bool)) :
    falhos r C = [] ↔ ∀ p ∈ C, r p.1 = p.2 := by
  induction C with
  | nil => simp [falhos]
  | cons p C ih =>
      by_cases hp : r p.1 = p.2
      · simp [falhos, hp]
      · simp [falhos, hp]

/-- Em cada cláusula, cumprir todas as duplas equivale a ter no máximo um lado não cumprido. -/
private theorem criterio_clausula (r : ℕ → Bool) (C : List (ℕ × Bool)) :
    ENome (doisADoisDe C) r ↔ (falhos r C).length ≤ 1 := by
  induction C with
  | nil => simp [ENome, doisADoisDe, falhos]
  | cons p C ih =>
      rcases p with ⟨i, b⟩
      by_cases hp : r i = b
      · constructor
        · intro h
          have htail : ENome (doisADoisDe C) r := by
            intro D hD
            exact h D (by simp [doisADoisDe, hD])
          simpa [falhos, hp] using ih.mp htail
        · intro h
          have htail : ENome (doisADoisDe C) r := ih.mpr (by simpa [falhos, hp] using h)
          intro D hD
          rcases List.mem_append.mp hD with hD | hD
          · obtain ⟨q, hq, rfl⟩ := List.mem_map.mp hD
            exact ⟨(i, b), by simp, hp⟩
          · exact htail D hD
      · constructor
        · intro h
          have hCumpre : ∀ q ∈ C, r q.1 = q.2 := by
            intro q hq
            obtain ⟨s, hs, hsat⟩ := h [(i, b), q] (by simp [doisADoisDe, hq])
            simp at hs
            rcases hs with rfl | rfl
            · exact absurd hsat hp
            · exact hsat
          have hz : falhos r C = [] := (falhos_vazios_iff r C).mpr hCumpre
          have hhead : falhos r ((i, b) :: C) = (i, b) :: falhos r C := by
            simp [falhos, hp]
          rw [hhead, hz]
          simp
        · intro h
          have hlen : (falhos r C).length = 0 := by
            have h' := h
            have hhead : falhos r ((i, b) :: C) = (i, b) :: falhos r C := by
              simp [falhos, hp]
            rw [hhead] at h'
            simp only [List.length_cons] at h'
            omega
          have hz : falhos r C = [] := List.length_eq_zero_iff.mp hlen
          have hCumpre : ∀ q ∈ C, r q.1 = q.2 := (falhos_vazios_iff r C).mp hz
          have htail : ENome (doisADoisDe C) r := ih.mpr (by simp [hz])
          intro D hD
          rcases List.mem_append.mp hD with hD | hD
          · obtain ⟨q, hq, rfl⟩ := List.mem_map.mp hD
            exact ⟨q, by simp, hCumpre q hq⟩
          · exact htail D hD

/-- O critério dos lados dois a dois para uma fórmula inteira. -/
theorem o_criterio_dos_dois_a_dois : OCriterioDosDoisADois := by
  intro f r
  constructor
  · intro h D hD
    obtain ⟨C, hC, rfl⟩ := List.mem_map.mp hD
    change (positivos (C.map (renomeiaLado r))).length ≤ 1
    rw [positivos_renomeados_length]
    apply (criterio_clausula r C).mp
    intro E hE
    exact h E (List.mem_flatMap.mpr ⟨C, hC, hE⟩)
  · intro h D hD
    obtain ⟨C, hC, hE⟩ := List.mem_flatMap.mp hD
    have hNome : ENome (doisADoisDe C) r := (criterio_clausula r C).mpr (by
      rw [← positivos_renomeados_length]
      apply h
      exact List.mem_map.mpr ⟨C, hC, rfl⟩)
    exact hNome D hE

/-- Renomear uma cláusula e complementar a leitura preserva os lados cumpridos. -/
private theorem nome_renomeia_iff (r : ℕ → Bool) (f : FormulaCrua) (x : ℕ → Bool) :
    ENome (renomeia r f) x ↔ ENome f (complemento r x) := by
  constructor
  · intro h C hC
    obtain ⟨p, hp, hpx⟩ := h (C.map (renomeiaLado r)) (List.mem_map.mpr ⟨C, hC, rfl⟩)
    obtain ⟨q, hq, rfl⟩ := List.mem_map.mp hp
    refine ⟨q, hq, ?_⟩
    rcases q with ⟨i, b⟩
    cases hx : x i <;> cases hr : r i <;> cases b <;> simp_all [renomeiaLado, complemento]
  · intro h D hD
    obtain ⟨C, hC, rfl⟩ := List.mem_map.mp hD
    obtain ⟨p, hp, hpx⟩ := h C hC
    refine ⟨renomeiaLado r p, List.mem_map.mpr ⟨p, hp, rfl⟩, ?_⟩
    rcases p with ⟨i, b⟩
    cases hx : x i <;> cases hr : r i <;> cases b <;> simp_all [renomeiaLado, complemento]

/-- Complementar duas vezes devolve a leitura original. -/
private theorem complemento_complemento (r : ℕ → Bool) (x : ℕ → Bool) :
    complemento r (complemento r x) = x := by
  funext i
  cases hr : r i <;> simp [complemento, hr]

/-- Renomear não muda a satisfação. -/
theorem renomear_nao_muda_o_sentido : RenomearNaoMudaOSentido := by
  intro f r
  rw [satcru_sse_tem_nome, satcru_sse_tem_nome]
  constructor
  · rintro ⟨x, hx⟩
    exact ⟨complemento r x, (nome_renomeia_iff r f x).mp hx⟩
  · rintro ⟨x, hx⟩
    refine ⟨complemento r x, (nome_renomeia_iff r f (complemento r x)).mpr ?_⟩
    rw [complemento_complemento]
    exact hx

/-- Com a marcação falsa, os lados não cumpridos são os positivos. -/
private theorem falhos_false (C : List (ℕ × Bool)) :
    falhos (fun _ => false) C = positivos C := by
  induction C with
  | nil => rfl
  | cons p C ih =>
      rcases p with ⟨i, b⟩
      cases b <;> simp [falhos, positivos, List.filter]

/-- Com a marcação verdadeira, os lados não cumpridos são os negativos. -/
private theorem falhos_true (C : List (ℕ × Bool)) :
    falhos (fun _ => true) C = negativos C := by
  induction C with
  | nil => rfl
  | cons p C ih =>
      rcases p with ⟨i, b⟩
      cases b <;> simp [falhos, negativos, List.filter]

/-- Uma dupla de uma cláusula com até dois lados é a cláusula inteira. -/
private theorem dupla_igual_de_curta {C D : List (ℕ × Bool)}
    (hC : C.length ≤ 2) (hD : D ∈ doisADoisDe C) : D = C := by
  cases C with
  | nil => simp [doisADoisDe] at hD
  | cons p C =>
      cases C with
      | nil => simp [doisADoisDe] at hD
      | cons q C =>
          cases C with
          | nil => simpa [doisADoisDe] using hD
          | cons r C => simp at hC

/-- Horn, Horn dual e as cláusulas de até dois lados com Nome são Horn renomeáveis. -/
theorem os_tres_cabem_no_horn_renomeavel : OsTresCabemNoHornRenomeavel := by
  refine ⟨?_, ?_, ?_⟩
  · intro f hH
    change SATcru (doisADois f)
    rw [satcru_sse_tem_nome]
    refine ⟨fun _ => false, (o_criterio_dos_dois_a_dois f _).mpr ?_⟩
    intro D hD
    obtain ⟨C, hC, rfl⟩ := List.mem_map.mp hD
    change (positivos (C.map (renomeiaLado (fun _ => false)))).length ≤ 1
    rw [positivos_renomeados_length, falhos_false]
    exact hH C hC
  · intro f hH
    change SATcru (doisADois f)
    rw [satcru_sse_tem_nome]
    refine ⟨fun _ => true, (o_criterio_dos_dois_a_dois f _).mpr ?_⟩
    intro D hD
    obtain ⟨C, hC, rfl⟩ := List.mem_map.mp hD
    change (positivos (C.map (renomeiaLado (fun _ => true)))).length ≤ 1
    rw [positivos_renomeados_length, falhos_true]
    exact hH C hC
  · intro f hSetas hSat
    change SATcru (doisADois f)
    rw [satcru_sse_tem_nome] at hSat ⊢
    obtain ⟨x, hx⟩ := hSat
    refine ⟨x, ?_⟩
    intro D hD
    obtain ⟨C, hC, hD'⟩ := List.mem_flatMap.mp hD
    have hDC : D = C := dupla_igual_de_curta (hSetas C hC) hD'
    rw [hDC]
    exact hx C hC

/-- A fórmula de duas cláusulas de três lados de sinais opostos é Horn renomeável, mas não é Horn,
não é Horn dual, não tem largura dois e não é o pombo canônico. -/
theorem o_horn_renomeavel_tem_tres_lados : OHornRenomeavelTemTresLados := by
  let r : ℕ → Bool := fun i => decide (i ≤ 2)
  have hH : EHorn (renomeia r tresETres) := by
    intro C hC
    simp [renomeia, tresETres] at hC
    rcases hC with rfl | rfl
    · norm_num [positivos, r, List.filter]
    · norm_num [positivos, r, List.filter]
  have hNome : ENome (doisADois tresETres) r := (o_criterio_dos_dois_a_dois tresETres r).mpr hH
  refine ⟨(satcru_sse_tem_nome _).mpr ⟨r, hNome⟩, ?_, ?_, ?_, ?_⟩
  · intro h
    have h3 := h [(0, true), (1, true), (2, true)] (by simp [tresETres])
    simp [positivos] at h3
  · intro h
    have h3 := h [(3, false), (4, false), (5, false)] (by simp [tresETres])
    simp [negativos] at h3
  · intro h
    have h3 := h [(0, true), (1, true), (2, true)] (by simp [tresETres])
    simp at h3
  · intro h
    exact o_pombo_perde_os_impares 3 (by norm_num) _ h
      [(0, true), (1, true), (2, true)] (by simp [tresETres]) rfl

end TGLExt.OCriterioDoSinal
