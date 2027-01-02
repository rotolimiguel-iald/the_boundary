import TGLExt.AOrdemFielEOsCortes

set_option autoImplicit false

/-!
# A janela da coordenada (v422, candidato, 31/12/2026)

De onde a coordenada interior pode vir sem o Nome? Uma fonte natural é a leitura local: a
coordenada (e a palavra de partida) de cada letra lida só nas cláusulas perto dela, como um banho
de Davies com taxas por letra (`TGLExt.ADecoerenciaDeDavies`, PR 43). Este módulo mede o raio que
essa leitura precisa ter.

* `janelaDaLetra φ i r`: as cláusulas que tocam alguma letra a distância no máximo `r` de `i`.
* `RegraDeJanela r P`: a palavra e a coordenada da letra `i` dependem só de `janelaDaLetra φ i r`.

**Teoremas.**

1. ★★★★ `nenhuma_regra_de_janela_e_fiel`: para todo raio `r` e `n ≥ 2r + 4` letras, toda regra de
   janela `r` erra a ordem fiel em alguma fórmula. A testemunha é a fórmula das duas pontas
   (`xᵢ = xₐ`, `x_b = x_j`, `xₐ = u`, `x_b = v`, com `a` e `b` fora das janelas de `i` e `j`): as
   janelas de `i` e de `j` são as mesmas nas quatro escolhas de `(u, v)`, e duas delas pedem ordens
   opostas entre `i` e `j`.
2. ★★ `a_janela_inteira_basta`: com raio `r ≥ n − 1` há uma regra de janela `r` que escreve uma
   coordenada interior fiel para toda fórmula.

**A parede.** O raio da janela fica entre `(n − 4)/2` e `n − 1`: a coordenada de uma letra
depende de cláusulas a distância da ordem de `n` dela, e cada leitura local só a alcança passando
pelas outras letras (o transporte). Um banho de taxas por letra com janela fixa não dá
multiplicadores fiéis. `AFronteira` segue [OPEN].
-/

namespace TGLExt.AJanelaDaCoordenada

open TGLExt.TraducaoTuring TGLExt.AOrdemFielEOsCortes TGLExt.OComprimentoDaSelecaoDaTangente

variable {n : ℕ}

/-! ## 1. A janela de uma letra -/

/-- A letra `a` está a distância no máximo `r` da letra `i`. -/
def perto (r : ℕ) (i a : Fin n) : Bool := decide ((a : ℕ) ≤ i + r ∧ (i : ℕ) ≤ a + r)

/-- [DEF] A janela de raio `r` da letra `i`: as cláusulas que tocam alguma letra a distância no
máximo `r` de `i`, na ordem em que estão na fórmula. -/
def janelaDaLetra (φ : CNF n) (i : Fin n) (r : ℕ) : CNF n :=
  φ.filter fun C => C.any fun l => perto r i l.var

/-- [DEF] Uma regra de janela `r`: a palavra e a coordenada de cada letra dependem só da janela de
raio `r` dessa letra. -/
def RegraDeJanela (r : ℕ) (P : CNF n → (Fin n → Bool) × (Fin n → ℝ)) : Prop :=
  ∀ φ φ' i, janelaDaLetra φ i r = janelaDaLetra φ' i r →
    (P φ).1 i = (P φ').1 i ∧ (P φ).2 i = (P φ').2 i

/-! ## 2. A fórmula das duas pontas -/

/-- As duas cláusulas de `x = y`. -/
def igual (x y : Fin n) : CNF n := [[⟨x, false⟩, ⟨y, true⟩], [⟨x, true⟩, ⟨y, false⟩]]

/-- [DEF] A fórmula das duas pontas: `xᵢ = xₐ`, `x_b = x_j`, `xₐ = u`, `x_b = v`. -/
def formulaDasDuasPontas (i a b j : Fin n) (u v : Bool) : CNF n :=
  igual i a ++ igual b j ++ [[⟨a, u⟩], [⟨b, v⟩]]

theorem os_nomes_das_duas_pontas (i a b j : Fin n) (u v : Bool) (s : Fin n → Bool)
    (hs : custoCNF (formulaDasDuasPontas i a b j u v) s = 0) : s i = u ∧ s j = v := by
  rw [custoCNF_zero_sse] at hs
  simp only [formulaDasDuasPontas, igual, List.cons_append, List.nil_append, List.mem_cons,
    forall_eq_or_imp, satisfeita, Literal.vale, List.any_cons,
    List.any_nil, Bool.or_false, Bool.or_eq_true, beq_iff_eq] at hs
  obtain ⟨h1, h2, h3, h4, h5, h6⟩ := hs
  constructor
  · cases hsi : s i <;> cases hsa : s a <;> cases u <;> simp_all
  · cases hsj : s j <;> cases hsb : s b <;> cases v <;> simp_all

/-! ## 3. A parede da janela -/

/-- ★★★★ NENHUMA REGRA DE JANELA É FIEL: para todo raio `r` e toda fórmula de `n ≥ 2r + 4` letras,
toda regra de janela `r` (palavra e coordenada de cada letra lidas só na janela dela) erra a ordem
fiel em alguma fórmula. A coordenada de uma letra depende de cláusulas fora da janela dela. -/
theorem nenhuma_regra_de_janela_e_fiel (r : ℕ) (hn : 2 * r + 4 ≤ n)
    (P : CNF n → (Fin n → Bool) × (Fin n → ℝ)) (hP : RegraDeJanela r P) :
    ∃ φ : CNF n, ¬ OrdemFiel φ (P φ).1 (P φ).2 := by
  let i0 : Fin n := ⟨0, by omega⟩
  let a : Fin n := ⟨r + 1, by omega⟩
  let b : Fin n := ⟨r + 2, by omega⟩
  let j : Fin n := ⟨2 * r + 3, by omega⟩
  let F := formulaDasDuasPontas i0 a b j
  have p00 : perto r i0 i0 = true := by simp [perto, i0]
  have p0a : perto r i0 a = false := by simp [perto, i0, a]
  have p0b : perto r i0 b = false := by simp [perto, i0, b]
  have p0j : perto r i0 j = false := by simp [perto, i0, j]; omega
  have pjj : perto r j j = true := by simp [perto, j]
  have pj0 : perto r j i0 = false := by simp [perto, j, i0]; omega
  have pja : perto r j a = false := by simp [perto, j, a]; omega
  have pjb : perto r j b = false := by simp [perto, j, b]; omega
  have hi0 : ∀ u v, janelaDaLetra (F u v) i0 r = igual i0 a := by
    intro u v
    simp [F, janelaDaLetra, formulaDasDuasPontas, igual, List.filter, p00, p0a, p0b, p0j]
  have hj : ∀ u v, janelaDaLetra (F u v) j r = igual b j := by
    intro u v
    simp [F, janelaDaLetra, formulaDasDuasPontas, igual, List.filter, pjj, pj0, pja, pjb]
  have hSAT : ∀ u v, SAT (F u v) := by
    intro u v
    refine ⟨fun k => if (k : ℕ) ≤ r + 1 then u else v, ?_⟩
    have ha : ¬ (r + 2 ≤ r + 1) := by omega
    have hb : ¬ (2 * r + 3 ≤ r + 1) := by omega
    cases u <;> cases v <;>
      simp [F, formulaDasDuasPontas, igual, satisfeita, Literal.vale, i0, a, b, j, ha, hb]
  have hP0 : ∀ u v, (P (F u v)).1 i0 = (P (F false false)).1 i0 ∧
      (P (F u v)).2 i0 = (P (F false false)).2 i0 :=
    fun u v => hP _ _ i0 (by rw [hi0, hi0])
  have hPj : ∀ u v, (P (F u v)).1 j = (P (F false false)).1 j ∧
      (P (F u v)).2 j = (P (F false false)).2 j :=
    fun u v => hP _ _ j (by rw [hj, hj])
  set w0 := (P (F false false)).1 i0
  set wj := (P (F false false)).1 j
  by_contra hall
  push Not at hall
  -- Primeira fórmula: a letra `i0` concorda, a letra `j` discorda.
  obtain ⟨s, hs0, hf⟩ := hall (F w0 (!wj)) (hSAT _ _)
  obtain ⟨hsi, hsj⟩ := os_nomes_das_duas_pontas i0 a b j w0 (!wj) s hs0
  have h1 := hf j i0 (by rw [(hPj _ _).1, hsj]; cases wj <;> simp)
    (by rw [(hP0 _ _).1, hsi])
  rw [(hP0 _ _).2, (hPj _ _).2] at h1
  -- Segunda fórmula: a letra `i0` discorda, a letra `j` concorda.
  obtain ⟨s', hs0', hf'⟩ := hall (F (!w0) wj) (hSAT _ _)
  obtain ⟨hsi', hsj'⟩ := os_nomes_das_duas_pontas i0 a b j (!w0) wj s' hs0'
  have h2 := hf' i0 j (by rw [(hP0 _ _).1, hsi']; cases w0 <;> simp)
    (by rw [(hPj _ _).1, hsj'])
  rw [(hP0 _ _).2, (hPj _ _).2] at h2
  exact absurd (h1.trans h2) (lt_irrefl _)

/-! ## 4. A janela inteira basta -/

/-- A fórmula sem as cláusulas vazias. -/
def semVazias (φ : CNF n) : CNF n := φ.filter fun C => C.any fun _ => true

theorem a_janela_inteira (φ : CNF n) (i : Fin n) (r : ℕ) (hr : n ≤ r + 1) :
    janelaDaLetra φ i r = semVazias φ := by
  unfold janelaDaLetra semVazias
  congr 1
  funext C
  congr 1
  funext l
  have h1 := l.var.is_lt
  have h2 := i.is_lt
  simp only [perto, decide_eq_true_eq]
  omega

theorem semVazias_de_SAT (φ : CNF n) (hs : SAT φ) : semVazias φ = φ := by
  obtain ⟨x, hx⟩ := hs
  unfold semVazias
  rw [List.filter_eq_self]
  intro C hC
  have := hx C hC
  cases C with
  | nil => simp [satisfeita] at this
  | cons l C => simp

/-- ★★ A janela inteira basta: com raio `r ≥ n − 1` há uma regra de janela `r` que escreve uma
coordenada interior fiel para toda fórmula. A parede da janela fica entre `(n − 4)/2` e `n − 1`. -/
theorem a_janela_inteira_basta (r : ℕ) (hr : n ≤ r + 1) :
    ∃ P : CNF n → (Fin n → Bool) × (Fin n → ℝ), RegraDeJanela r P ∧
      ∀ φ, CoordenadaInterior (P φ).2 ∧ OrdemFiel φ (P φ).1 (P φ).2 := by
  choose z hz using fun φ : CNF n => a_ordem_fiel_existe_sempre φ (fun _ => false)
  refine ⟨fun φ => (fun _ => false, z (semVazias φ)), ?_, fun φ => ⟨(hz _).1, ?_⟩⟩
  · intro φ φ' i h
    rw [a_janela_inteira φ i r hr, a_janela_inteira φ' i r hr] at h
    exact ⟨rfl, by simp only [h]⟩
  · intro hs
    have := (hz (semVazias φ)).2
    show ∃ s, custoCNF φ s = 0 ∧ ∀ i j, false ≠ s i → false = s j →
      z (semVazias φ) j < z (semVazias φ) i
    rw [semVazias_de_SAT φ hs] at this ⊢
    exact this hs

#print axioms os_nomes_das_duas_pontas
#print axioms nenhuma_regra_de_janela_e_fiel
#print axioms a_janela_inteira
#print axioms semVazias_de_SAT
#print axioms a_janela_inteira_basta

end TGLExt.AJanelaDaCoordenada
