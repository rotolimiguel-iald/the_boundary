import TGLExt.AsClassesDeSchaefer
import TGLExt.OSolverGF2_Parte4

set_option autoImplicit false

/-!
# O espectro GF(2) de uma fórmula da classe afim crua

Uma cláusula tautológica não emite equação. Uma cláusula vazia emite a equação inconsistente de
máscara zero e valor um. Uma cláusula não vazia emite a equação da sua primeira letra; sob `EAfim`,
ou a cláusula é tautológica, ou todas as suas letras são repetições dessa letra.

O decisor funcional não examina pivôs: ele confere diretamente o ponto `ressurreicaoConstrutiva S`
contra o espectro original `S`. Assim, a correção segue de `o_solver_serve`, inclusive quando uma
equação de máscara zero foi descartada pela eliminação.
-/

namespace TGLExt.Kimi.AEspectroDaFormulaAfim

open scoped BigOperators
open TGLExt TGLExt.PonteCookLevin TGLExt.AFronteiraNaLinguaClassica
open TGLExt.OAtalhoNaFita TGLExt.ABaseDeHorn TGLExt.AsClassesDeSchaefer
open TGLExt.AMorteEARessurreicao TGLExt.OSolverGF2 TGLExt.OSolverGF2_Parte2
open TGLExt.OSolverGF2_Parte4

/-- Teste executável de tautologia: uma letra positiva cuja forma negativa também está presente. -/
def tautologicaBit (C : List (ℕ × Bool)) : Bool :=
  C.any fun p => decide (p.2 = true) && decide ((p.1, false) ∈ C)

theorem tautologicaBit_eq_true (C : List (ℕ × Bool)) :
    tautologicaBit C = true ↔ Tautologica C := by
  simp only [tautologicaBit, List.any_eq_true, Bool.and_eq_true, decide_eq_true_eq]
  constructor
  · rintro ⟨⟨i, b⟩, hp, hb, hn⟩
    cases b
    · simp at hb
    · exact ⟨i, hp, hn⟩
  · rintro ⟨v, hvT, hvF⟩
    exact ⟨(v, true), hvT, rfl, hvF⟩

/-- A máscara com somente a coordenada indicada acesa. -/
def mascaraUnitaria {n : ℕ} (i : Fin n) : Fin n → Bool :=
  fun j => decide (j = i)

/-- O valor Booleano lido como elemento de `GF(2)`. -/
def valorDoSinal (b : Bool) : ZMod 2 := if b then 1 else 0

/-- A primeira letra de uma cláusula não tautológica determina a sua equação. A cláusula vazia gera
`0 = 1`; uma tautologia não gera equação alguma. -/
def espectroDaClausula (f : FormulaCrua) (C : List (ℕ × Bool)) :
    Espectro2 (nomesDaFita f) :=
  if tautologicaBit C = true then []
  else match C with
    | [] => [(fun _ => false, 1)]
    | p :: _ =>
        [(mascaraUnitaria (comoNome _ (nomesDaFita_pos f) p.1), valorDoSinal p.2)]

/-- A tradução da fórmula crua inteira, preservando a ordem das cláusulas. -/
def espectroDaFormulaAfim (f : FormulaCrua) : Espectro2 (nomesDaFita f) :=
  f.flatMap (espectroDaClausula f)

/-- O ponto candidato produzido pelo solver, conferido contra a entrada original. -/
def decideGF2 {n : ℕ} (S : Espectro2 n) : Bool :=
  serveEspectro2 (ressurreicaoConstrutiva S) S

/-- O decisor afim funcional, antes de qualquer adaptação à fita. -/
def decideAfim (f : FormulaCrua) : Bool :=
  decideGF2 (espectroDaFormulaAfim f)

@[simp] theorem valorDoSinal_false : valorDoSinal false = 0 := rfl
@[simp] theorem valorDoSinal_true : valorDoSinal true = 1 := rfl

/-- A paridade de uma máscara unitária é o bit da coordenada, coagido a `GF(2)`. -/
theorem paridade2_mascaraUnitaria {n : ℕ} (x : Fin n → Bool) (i : Fin n) :
    paridade2 x (mascaraUnitaria i) = if x i then 1 else 0 := by
  classical
  unfold paridade2 mascaraUnitaria
  rw [Finset.sum_eq_single i]
  · simp
  · intro j _ hji
    simp [hji]
  · simp

theorem serveEspectro2_append {n : ℕ} (x : Fin n → Bool) (S T : Espectro2 n) :
    serveEspectro2 x (S ++ T) = true ↔
      serveEspectro2 x S = true ∧ serveEspectro2 x T = true := by
  simp [serveEspectro2]

/-- Numa cláusula afim, servir a sua tradução equivale a satisfazer a cláusula crua. -/
theorem serve_espectroDaClausula (f : FormulaCrua) {C : List (ℕ × Bool)}
    (hC : C ∈ f) (hA : ClausulaAfim C) (x : ℕ → Bool) :
    serveEspectro2 (fun i => x i.val) (espectroDaClausula f C) = true ↔
      ∃ p ∈ C, x p.1 = p.2 := by
  by_cases hT : tautologicaBit C = true
  · have hTau : Tautologica C := (tautologicaBit_eq_true C).mp hT
    obtain ⟨v, hvT, hvF⟩ := hTau
    simp only [espectroDaClausula, hT, if_true, serveEspectro2, List.all_nil]
    constructor
    · intro _
      cases hx : x v with
      | false => exact ⟨(v, false), hvF, hx⟩
      | true => exact ⟨(v, true), hvT, hx⟩
    · intro _
      trivial
  · have hnTau : ¬ Tautologica C := by
      intro hTau
      exact hT ((tautologicaBit_eq_true C).mpr hTau)
    obtain ⟨p, hp⟩ := hA.resolve_left hnTau
    cases C with
    | nil =>
        have hbitnil : tautologicaBit ([] : List (ℕ × Bool)) = false := rfl
        simp [espectroDaClausula, hbitnil, serveEspectro2, paridade2]
    | cons q C =>
        have hq : q.1 < nomesDaFita f := indice_na_fita f hC (p := q) (by simp)
        have hnome : (comoNome _ (nomesDaFita_pos f) q.1).val = q.1 :=
          comoNome_val (nomesDaFita_pos f) hq
        have hex : (∃ r ∈ q :: C, x r.1 = r.2) ↔ x q.1 = q.2 := by
          constructor
          · rintro ⟨r, hr, hxr⟩
            have hrq : r = q := (hp r hr).trans (hp q (by simp)).symm
            simpa [hrq] using hxr
          · intro hxq
            exact ⟨q, by simp, hxq⟩
        simp only [espectroDaClausula, hT, Bool.false_eq_true, if_false]
        rw [hex]
        simp only [serveEspectro2, List.all_cons, List.all_nil, Bool.and_true]
        change (paridade2 (fun i => x i.val)
          (mascaraUnitaria (comoNome _ (nomesDaFita_pos f) q.1)) == valorDoSinal q.2) = true ↔ _
        rw [beq_iff_eq, paridade2_mascaraUnitaria]
        simp only [hnome]
        cases hx : x q.1 <;> cases hb : q.2 <;> simp [valorDoSinal]

/-- A tradução inteira preserva a satisfação de cada cláusula sob a promessa afim. -/
theorem serve_espectroDaFormulaAfim (f : FormulaCrua) (hA : EAfim f) (x : ℕ → Bool) :
    serveEspectro2 (fun i => x i.val) (espectroDaFormulaAfim f) = true ↔
      ∀ C ∈ f, ∃ p ∈ C, x p.1 = p.2 := by
  simp only [espectroDaFormulaAfim, serveEspectro2, List.all_flatMap, List.all_eq_true]
  constructor
  · intro h C hC
    apply (serve_espectroDaClausula f hC (hA C hC) x).mp
    rw [serveEspectro2, List.all_eq_true]
    exact h C hC
  · intro h C hC
    have hs := (serve_espectroDaClausula f hC (hA C hC) x).mpr (h C hC)
    rw [serveEspectro2, List.all_eq_true] at hs
    exact hs

/-- Equivalência existencial entre a fórmula crua e o seu espectro, somente sob `EAfim`. -/
theorem sat_cru_sse_serve_espectroDaFormulaAfim (f : FormulaCrua) (hA : EAfim f) :
    SATcru f ↔ ∃ y : Fin (nomesDaFita f) → Bool,
      serveEspectro2 y (espectroDaFormulaAfim f) = true := by
  constructor
  · rintro ⟨x, hx⟩
    exact ⟨fun i => x i.val, (serve_espectroDaFormulaAfim f hA x).mpr hx⟩
  · rintro ⟨y, hy⟩
    let x : ℕ → Bool := fun i => if hi : i < nomesDaFita f then y ⟨i, hi⟩ else false
    have hxy : (fun i : Fin (nomesDaFita f) => x i.val) = y := by
      funext i
      simp [x]
    refine ⟨x, (serve_espectroDaFormulaAfim f hA x).mp ?_⟩
    rwa [hxy]

/-- Correção funcional completa do decisor GF(2), sem hipótese de solução única. -/
theorem decideGF2_correct {n : ℕ} (S : Espectro2 n) :
    decideGF2 S = true ↔ ∃ y : Fin n → Bool, serveEspectro2 y S = true := by
  constructor
  · intro h
    exact ⟨ressurreicaoConstrutiva S, h⟩
  · intro h
    exact o_solver_serve S h

/-- O bit funcional afim coincide com `decideSAT` exatamente na classe prometida. -/
theorem decideAfim_eq_decideSAT (f : FormulaCrua) (hA : EAfim f) :
    decideAfim f = decideSAT f := by
  apply Bool.eq_iff_iff.mpr
  rw [decideSAT_eq_true_iff]
  exact (decideGF2_correct _).trans (sat_cru_sse_serve_espectroDaFormulaAfim f hA).symm

#print axioms sat_cru_sse_serve_espectroDaFormulaAfim
#print axioms decideGF2_correct
#print axioms decideAfim_eq_decideSAT

end TGLExt.Kimi.AEspectroDaFormulaAfim
