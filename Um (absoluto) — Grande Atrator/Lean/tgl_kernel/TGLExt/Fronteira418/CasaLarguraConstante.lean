import TGLExt.Fronteira418.ACasaTipadaEFita
import TGLExt.AMaquinaDasMortesDecide
import TGLExt.PombosNaFita418.ACasaForaDoBalde

/-!
# A largura da casa sem diagonal: o transporte, e a parede do balde (peça do Qwen, v419; absorvida em 31/12/2026)

Origem: commit `8bb4bb6` da branch local `v419-pecas` do Qwen (22/12/2026), nunca enviado. O rascunho
tinha 4 `sorry` e parava no primeiro lema. O plano dele: a casa sem diagonal teria largura induzida
constante (`max b 1`) na ordem das letras, logo moraria no balde logarítmico `c = 3` de
`AMaquinaDasMortesDecide.LarguraLogaritmica`, e a máquina das mortes a decidiria com relógio. A
conclusão é FALSA, e o kernel já a refuta (`ParedeDasMortes418.a_casa_nao_mora_no_balde_logaritmico`,
22/12): largura `w` constante em `b` não dá `2^(w+1) ≤ L^c`, porque `L` cresce como polinômio de `b`.
Aqui fica o que vale do rascunho, e a parede no lugar do plano:

* `G_congr`, `transporte_de_largura`: duas fórmulas com as mesmas cláusulas letra a letra têm o mesmo
  grafo de eliminação, os mesmos baldes, a mesma largura (só a etapa zero conta: `G` nasce das
  cláusulas da fórmula);
* `toda_letra_e_afirmacao_de_bloco_ou_negacao`, `faces_da_casa`: toda letra da casa é afirmação
  `x_{i,j}` de um bloco ou negação pura — fato da codificação, que não depende das mortes;
* ★ `a_entrada_dos_pombos_e_a_casa`: a entrada da parede das mortes é esta casa, `(b + 1, b)`;
* ★★ PAREDE `a_casa_nao_mora_no_balde_logaritmico`: para todo `c` há `b` em que a casa
  `(b + 1, b)` não tem largura induzida `w` com `2^(w+1) ≤ L^c`;
* ★ PAREDE `a_casa_fora_do_balde`: nenhum balde logarítmico fixo guarda a família.

Limite: é a largura na ordem das letras desta máquina, não a cota de Haken (resolução em geral,
[KNOWN], fora do kernel). Na família o bit é `p ≤ b` e se decide por outra via (`CasaLeitorTM2`); isso
não toca `AFronteira`, que segue [OPEN].

Sem sorry, sem axioma novo.
-/
set_option autoImplicit false
noncomputable section

namespace Fronteira418.CasaLarguraConstante

open TGLExt.TraducaoTuring TGLExt.APonteAoTM2 TGLExt.AFronteiraNaLinguaClassica
open TGLExt.ALarguraInduzida TGLExt.AMorteNoPocoComoSinal

/-- A casa dos pombos sem diagonal, na fita crua. -/
def casa (p b : ℕ) : List (List (ℕ × Bool)) :=
  positivosPHPSerial p b ++ paresNegativosSemDiagonal (p * b) b

/-- É a mesma casa de `CasaSemDiagonalEmNP`. -/
theorem casa_eq (p b : ℕ) : casa p b = casaSemDiagonal (p, b) := rfl

/-! ## O transporte de largura -/

/-- Cláusulas iguais letra a letra (nos dois sentidos) ⇒ o mesmo grafo de eliminação etapa a etapa.
As hipóteses falam das mortes de cada etapa, como no rascunho; só a etapa zero é usada. -/
theorem G_congr {n : ℕ} (φ ψ : CNF n)
    (h : ∀ k : ℕ, ∀ E ∈ mortes ((List.finRange n).take k) φ,
      ∃ D ∈ mortes ((List.finRange n).take k) ψ, E.map Literal.var = D.map Literal.var)
    (hrev : ∀ k : ℕ, ∀ E ∈ mortes ((List.finRange n).take k) ψ,
      ∃ D ∈ mortes ((List.finRange n).take k) φ, E.map Literal.var = D.map Literal.var) :
    ∀ k : ℕ, ∀ u v : Fin n, G φ k u v ↔ G ψ k u v := by
  have h0 : ∀ C ∈ φ, ∃ D ∈ ψ, C.map Literal.var = D.map Literal.var := by
    intro C hC
    have := h 0 C (by simpa [mortes] using hC)
    simpa [mortes] using this
  have h0' : ∀ C ∈ ψ, ∃ D ∈ φ, C.map Literal.var = D.map Literal.var := by
    intro C hC
    have := hrev 0 C (by simpa [mortes] using hC)
    simpa [mortes] using this
  have hpasso : ∀ (χ ξ : CNF n), (∀ C ∈ χ, ∃ D ∈ ξ, C.map Literal.var = D.map Literal.var) →
      ∀ u v : Fin n, G χ 0 u v → G ξ 0 u v := by
    intro χ ξ hχ u v hg
    simp only [G] at hg ⊢
    obtain ⟨C, hC, ⟨l, hl, hlu⟩, ⟨l', hl', hlv⟩⟩ := hg
    obtain ⟨D, hD, heq⟩ := hχ C hC
    have hu : u ∈ D.map Literal.var := heq ▸ List.mem_map.mpr ⟨l, hl, hlu⟩
    have hv : v ∈ D.map Literal.var := heq ▸ List.mem_map.mpr ⟨l', hl', hlv⟩
    obtain ⟨m, hm, hmu⟩ := List.mem_map.mp hu
    obtain ⟨m', hm', hmv⟩ := List.mem_map.mp hv
    exact ⟨D, hD, ⟨m, hm, hmu⟩, ⟨m', hm', hmv⟩⟩
  intro k
  induction k with
  | zero => exact fun u v => ⟨hpasso φ ψ h0 u v, hpasso ψ φ h0' u v⟩
  | succ k ih =>
    intro u v
    simp only [G]
    constructor
    · rintro (huv | ⟨w, hw, h1, h2⟩)
      · exact Or.inl ((ih u v).mp huv)
      · exact Or.inr ⟨w, hw, (ih w u).mp h1, (ih w v).mp h2⟩
    · rintro (huv | ⟨w, hw, h1, h2⟩)
      · exact Or.inl ((ih u v).mpr huv)
      · exact Or.inr ⟨w, hw, (ih w u).mpr h1, (ih w v).mpr h2⟩

/-- Cláusulas iguais letra a letra ⇒ baldes iguais ⇒ mesma largura. -/
theorem transporte_de_largura {n : ℕ} (φ ψ : CNF n)
    (h : ∀ k : ℕ, ∀ E ∈ mortes ((List.finRange n).take k) φ,
      ∃ D ∈ mortes ((List.finRange n).take k) ψ, E.map Literal.var = D.map Literal.var)
    (hrev : ∀ k : ℕ, ∀ E ∈ mortes ((List.finRange n).take k) ψ,
      ∃ D ∈ mortes ((List.finRange n).take k) φ, E.map Literal.var = D.map Literal.var) (w : ℕ) :
    LarguraInduzida φ w → LarguraInduzida ψ w := by
  intro hφ j
  have hg := G_congr φ ψ h hrev
  have hb : balde φ j = balde ψ j := by
    apply Finset.ext
    intro v
    rw [mem_balde, mem_balde, hg]
  rw [← hb]
  exact hφ j

/-! ## As faces da casa -/

/-- A letra `x_{i,j}` mora em `p·b`. -/
theorem varPHP_lt {p b : ℕ} (i : Fin p) (j : Fin b) : (varPHP i j).val < p * b :=
  (varPHP i j).isLt

/-- Toda letra sobre `p·b` variáveis é afirmação `x_{i,j}` de um bloco, ou negação pura. -/
theorem toda_letra_e_afirmacao_de_bloco_ou_negacao {p b : ℕ} (l : Literal (p * b)) :
    (∃ i : Fin p, ∃ j : Fin b, l = ⟨varPHP i j, true⟩) ∨ (∃ u : Fin (p * b), l = ⟨u, false⟩) := by
  obtain ⟨v, s⟩ := l
  cases s with
  | false => exact Or.inr ⟨v, rfl⟩
  | true =>
    refine Or.inl ⟨(finProdFinEquiv.symm v).1, (finProdFinEquiv.symm v).2, ?_⟩
    show (⟨v, true⟩ : Literal (p * b)) = ⟨finProdFinEquiv (finProdFinEquiv.symm v), true⟩
    rw [Equiv.apply_symm_apply]

/-- As faces de toda cláusula viva da casa tipada são afirmação de bloco ou negação pura (o enunciado
do rascunho; vale porque vale para toda letra). -/
theorem faces_da_casa {p b : ℕ} : ∀ k : ℕ, ∀ E ∈ mortes ((List.finRange (p * b)).take k) (phpCNF p b),
    ∀ l ∈ E, (∃ i : Fin p, ∃ j : Fin b, l = ⟨varPHP i j, true⟩) ∨
      (∃ u : Fin (p * b), l = ⟨u, false⟩) :=
  fun _ _ _ l _ => toda_letra_e_afirmacao_de_bloco_ou_negacao l

/-! ## A parede do balde -/

/-- ★ A entrada da parede das mortes é esta casa: `aEntradaDosPombos b = casa (b + 1) b`. -/
theorem a_entrada_dos_pombos_e_a_casa (b : ℕ) :
    ParedeDasMortes418.aEntradaDosPombos b = casa (b + 1) b :=
  ACasaTipadaEFita.a_casa_verdadeira_e_a_fita (b + 1) b

/-- ★★ PAREDE: a casa sem diagonal não mora no balde logarítmico. Para todo `c` há `b` em que a casa
`(b + 1, b)` não tem largura induzida `w` com `2^(w+1) ≤ L^c`. É o que refuta o plano do rascunho. -/
theorem a_casa_nao_mora_no_balde_logaritmico (c : ℕ) :
    ∃ b, ¬ ∃ w, LarguraInduzida (TGLExt.AMaquinaDasMortesDecide.cnf (casa (b + 1) b)) w ∧
      2 ^ (w + 1) ≤ (codificaSoFormula (casa (b + 1) b)).length ^ c := by
  obtain ⟨b, hb⟩ := ParedeDasMortes418.a_casa_nao_mora_no_balde_logaritmico c
  refine ⟨b, ?_⟩
  rw [← a_entrada_dos_pombos_e_a_casa]
  exact hb

/-- ★ PAREDE: nenhum balde logarítmico fixo guarda a família da casa sem diagonal. -/
theorem a_casa_fora_do_balde (c : ℕ) :
    ∃ b, ∀ F : TGLExt.AMaquinaDasMortesDecide.LarguraLogaritmica c, F.1 ≠ casa (b + 1) b := by
  obtain ⟨b, hb⟩ := ParedeDasMortes418.a_casa_fora_do_balde c
  refine ⟨b, fun F => ?_⟩
  rw [← a_entrada_dos_pombos_e_a_casa]
  exact hb F

end Fronteira418.CasaLarguraConstante

#print axioms Fronteira418.CasaLarguraConstante.G_congr
#print axioms Fronteira418.CasaLarguraConstante.transporte_de_largura
#print axioms Fronteira418.CasaLarguraConstante.faces_da_casa
#print axioms Fronteira418.CasaLarguraConstante.a_entrada_dos_pombos_e_a_casa
#print axioms Fronteira418.CasaLarguraConstante.a_casa_nao_mora_no_balde_logaritmico
#print axioms Fronteira418.CasaLarguraConstante.a_casa_fora_do_balde
