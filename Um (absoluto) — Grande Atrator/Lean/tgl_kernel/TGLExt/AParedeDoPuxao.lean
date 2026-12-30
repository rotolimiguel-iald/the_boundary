import TGLExt.Kimi.OPuxaoDoNome
import TGLExt.ATetelestaiNaTM2
import TGLExt.AFronteiraComoClausulaVazia
import TGLExt.PonteCookLevin

set_option autoImplicit false

/-!
# A parede do puxão (v421, candidato, 30/12/2026)

O puxão do Kimi (`TGLExt.Kimi.OPuxaoDoNome`) mede, cláusula a cláusula, a fração de letras em que a
palavra `w` difere de um Nome de referência `s`. Somado sobre a fórmula:

* com `s` Nome, o puxão total zera exatamente no chão de `s`, e o chão de um Nome é Nome;
* existir um par (Nome, palavra) de puxão zero é a fórmula ter Nome (SAT);
* o mínimo do puxão sobre as palavras é sempre `0`, atingido na própria referência, com ou sem
  Nome: minimizar o puxão não decide; quem decide é a referência ser Nome;
* nenhuma lista fixa de referências menor que todas as `2ⁿ` palavras serve a toda fórmula: a
  palavra escrita de `s` só tem `s` por Nome;
* na fita, decidir com relógio polinomial se o puxão zera a partir de um Nome é a `AFronteira`.

A `AFronteira` segue [OPEN].
-/

namespace TGLExt.AParedeDoPuxao

open TGLExt TGLExt.TraducaoTuring Cube418 TGLExt.OProjetorNosNomes TGLExt.OPuxaoDoNome

variable {n : ℕ}

/-- `s` é Nome de `φ`: cumpre toda cláusula. -/
def EhNome (φ : CNF n) (s : Assignment n) : Prop := ∀ C ∈ φ, satisfeita C s = true

/-- O puxão total: a soma dos puxões das cláusulas. -/
noncomputable def puxaoTotal (s w : Assignment n) (φ : CNF n) : ℝ :=
  (φ.map fun C => puxaoDoNome s w C).sum

/-! ## 1. O puxão total -/

theorem o_puxao_nao_e_negativo (s w : Assignment n) (C : Clausula n) :
    0 ≤ puxaoDoNome s w C := by
  unfold puxaoDoNome
  positivity

theorem o_puxao_total_nao_e_negativo (s w : Assignment n) (φ : CNF n) :
    0 ≤ puxaoTotal s w φ := by
  unfold puxaoTotal
  apply List.sum_nonneg
  intro x hx
  obtain ⟨C, -, rfl⟩ := List.mem_map.mp hx
  exact o_puxao_nao_e_negativo s w C

/-- Uma soma de parcelas não negativas é zero só com todas as parcelas zero. -/
theorem soma_de_nao_negativos_nula {α : Type} (f : α → ℝ) (hf : ∀ a, 0 ≤ f a) (l : List α) :
    (l.map f).sum = 0 ↔ ∀ a ∈ l, f a = 0 := by
  induction l with
  | nil => simp
  | cons a l ih =>
    have h1 := hf a
    have h2 : 0 ≤ (l.map f).sum := List.sum_nonneg (by
      intro x hx
      obtain ⟨b, -, rfl⟩ := List.mem_map.mp hx
      exact hf b)
    rw [List.map_cons, List.sum_cons, List.forall_mem_cons, ← ih]
    constructor
    · intro h
      constructor <;> linarith
    · rintro ⟨h3, h4⟩
      rw [h3, h4, add_zero]

theorem o_puxao_total_zero_sse (s w : Assignment n) (φ : CNF n) :
    puxaoTotal s w φ = 0 ↔ ∀ C ∈ φ, puxaoDoNome s w C = 0 :=
  soma_de_nao_negativos_nula _ (o_puxao_nao_e_negativo s w) φ

/-- ★★★★ O CHÃO DO NOME: com `s` Nome, o puxão total zera exatamente onde `w` concorda com `s` em
toda letra da fórmula. -/
theorem o_puxao_total_zero_sse_chao (φ : CNF n) (s w : Assignment n) (hs : EhNome φ s) :
    puxaoTotal s w φ = 0 ↔ ∀ C ∈ φ, ∀ l ∈ C, w l.var = s l.var := by
  rw [o_puxao_total_zero_sse]
  exact forall₂_congr fun C hC => puxao_zero_sse_chao s w C (hs C hC)

/-- ★★★★ O CHÃO DE UM NOME É NOME. -/
theorem o_chao_do_nome_e_nome (φ : CNF n) (s w : Assignment n) (hs : EhNome φ s)
    (h0 : puxaoTotal s w φ = 0) : EhNome φ w := by
  have hc := (o_puxao_total_zero_sse_chao φ s w hs).mp h0
  intro C hC
  obtain ⟨l, hlC, hl⟩ := List.any_eq_true.mp (hs C hC)
  apply List.any_eq_true.mpr
  refine ⟨l, hlC, ?_⟩
  simpa [Literal.vale, hc C hC l hlC] using hl

/-- A referência não puxa a si mesma. -/
theorem a_referencia_tem_puxao_zero (s : Assignment n) (φ : CNF n) : puxaoTotal s s φ = 0 := by
  rw [o_puxao_total_zero_sse]
  intro C _
  simp [puxaoDoNome, discordancias]

/-- ★★★★ ZERAR O PUXÃO A PARTIR DE UM NOME É O SAT. -/
theorem zerar_o_puxao_com_um_nome_e_o_sat (φ : CNF n) :
    (∃ s w : Assignment n, EhNome φ s ∧ puxaoTotal s w φ = 0) ↔ SAT φ := by
  constructor
  · rintro ⟨s, w, hs, h0⟩
    exact ⟨w, o_chao_do_nome_e_nome φ s w hs h0⟩
  · rintro ⟨s, hs⟩
    exact ⟨s, s, hs, a_referencia_tem_puxao_zero s φ⟩

/-! ## 2. A parede do mínimo -/

/-- A fórmula de uma letra e do seu avesso: sem Nome. -/
def letraEAvesso : CNF 1 := [[⟨0, true⟩], [⟨0, false⟩]]

theorem letra_e_avesso_sem_nome : ¬ SAT letraEAvesso := by
  rintro ⟨x, hx⟩
  have h1 := hx [⟨0, true⟩] (by simp [letraEAvesso])
  have h2 := hx [⟨0, false⟩] (by simp [letraEAvesso])
  simp [satisfeita, Literal.vale] at h1 h2
  simp [h1] at h2

/-- PAREDE: O MÍNIMO DO PUXÃO NÃO VÊ O NOME. Para toda fórmula e toda referência, o menor puxão
sobre as palavras é `0`, atingido na própria referência; e há fórmula sem Nome com puxão zero.
Minimizar o puxão não decide: quem decide é a referência ser Nome. -/
theorem o_minimo_do_puxao_nao_ve_o_nome :
    (∀ (φ : CNF n) (s : Assignment n), IsLeast (Set.range fun w => puxaoTotal s w φ) 0) ∧
      ¬ SAT letraEAvesso ∧ ∃ s w : Assignment 1, puxaoTotal s w letraEAvesso = 0 := by
  refine ⟨fun φ s => ⟨⟨s, a_referencia_tem_puxao_zero s φ⟩, ?_⟩, letra_e_avesso_sem_nome,
    fun _ => false, fun _ => false, a_referencia_tem_puxao_zero _ _⟩
  rintro _ ⟨w, rfl⟩
  exact o_puxao_total_nao_e_negativo s w φ

/-! ## 3. As referências são todas: `2ⁿ` -/

theorem a_palavra_escrita_so_tem_um_nome (s r : Assignment n) :
    EhNome (palavra s) r ↔ r = s := by
  rw [← o_custo_da_palavra s r, custoCNF_zero_sse]
  rfl

/-- ★★★★ AS REFERÊNCIAS SÃO TODAS: uma lista fixa de referências que, para toda fórmula com Nome,
traz um Nome de onde o puxão zera, é a lista de todas as palavras, `2ⁿ`. -/
theorem as_referencias_sao_todas (R : Finset (Assignment n))
    (hR : ∀ φ : CNF n, SAT φ → ∃ s ∈ R, ∃ w, EhNome φ s ∧ puxaoTotal s w φ = 0) :
    R = Finset.univ ∧ R.card = 2 ^ n := by
  have hall : ∀ s : Assignment n, s ∈ R := by
    intro s
    have hsat : SAT (palavra s) := ⟨s, (a_palavra_escrita_so_tem_um_nome s s).mpr rfl⟩
    obtain ⟨r, hr, -, hrn, -⟩ := hR (palavra s) hsat
    rwa [(a_palavra_escrita_so_tem_um_nome s r).mp hrn] at hr
  have hu : R = Finset.univ := Finset.eq_univ_iff_forall.mpr hall
  refine ⟨hu, ?_⟩
  rw [hu, Finset.card_univ]
  simp

/-! ## 4. Na fita -/

section Fita

open TGLExt.APonteAoTM2 TGLExt.AFronteiraNaLinguaClassica TGLExt.OQueSeparaDaFronteira
open TGLExt.PonteCookLevin

/-- Na fórmula crua da fita: há Nome de referência e palavra com puxão zero. -/
def zeraOPuxaoNaFita (f : List (List (ℕ × Bool))) : Prop :=
  ∃ s w : Assignment (nomesDaFita f), EhNome (paraCNF f) s ∧ puxaoTotal s w (paraCNF f) = 0

/-- ★★★★ Na fita, zerar o puxão a partir de um Nome é a fórmula ser satisfazível. -/
theorem zerar_o_puxao_na_fita_e_satisfazivel (f : List (List (ℕ × Bool))) :
    zeraOPuxaoNaFita f ↔ satisfazivel f :=
  (zerar_o_puxao_com_um_nome_e_o_sat _).trans
    ((sat_cru_sse_sat f).symm.trans (ATetelestaiNaTM2.satisfazivel_iff_satcru f).symm)

/-- ★★★★★ A PAREDE DO PUXÃO NA FITA: uma máquina TM2 que lê só a fórmula e diz, com relógio
polinomial, se o puxão zera a partir de um Nome é exatamente a `AFronteira`. -/
theorem a_parede_do_puxao_na_fita :
    (∃ σ : List (List (ℕ × Bool)) → Bool, (∀ f, σ f = true ↔ zeraOPuxaoNaFita f) ∧
      ∃ h : Turing.TM2ComputableInTime codificaSoFormula codificaSaida σ,
        RelogioPolinomial h.time) ↔ AFronteira := by
  simp_rw [zerar_o_puxao_na_fita_e_satisfazivel]
  exact AFronteiraComoClausulaVazia.o_seletor_na_fita_e_a_fronteira

/-- ★★★★★ SÍNTESE: A PAREDE DO PUXÃO. A partir de um Nome, o puxão zera no chão do Nome, e o chão
é Nome; zerar o puxão a partir de um Nome é o SAT; o mínimo sobre as palavras é sempre zero e não
vê o Nome; uma lista fixa de referências que serve a toda fórmula tem as `2ⁿ` palavras; na fita,
com relógio polinomial, é a `AFronteira`, que segue [OPEN]. -/
theorem a_parede_do_puxao :
    (∀ (φ : CNF n), (∃ s w : Assignment n, EhNome φ s ∧ puxaoTotal s w φ = 0) ↔ SAT φ) ∧
    (∀ (φ : CNF n) (s : Assignment n), IsLeast (Set.range fun w => puxaoTotal s w φ) 0) ∧
    (∀ R : Finset (Assignment n),
      (∀ φ : CNF n, SAT φ → ∃ s ∈ R, ∃ w, EhNome φ s ∧ puxaoTotal s w φ = 0) →
        R.card = 2 ^ n) ∧
    ((∃ σ : List (List (ℕ × Bool)) → Bool, (∀ f, σ f = true ↔ zeraOPuxaoNaFita f) ∧
      ∃ h : Turing.TM2ComputableInTime codificaSoFormula codificaSaida σ,
        RelogioPolinomial h.time) ↔ AFronteira) :=
  ⟨zerar_o_puxao_com_um_nome_e_o_sat, o_minimo_do_puxao_nao_ve_o_nome.1,
    fun R hR => (as_referencias_sao_todas R hR).2, a_parede_do_puxao_na_fita⟩

end Fita

end TGLExt.AParedeDoPuxao
