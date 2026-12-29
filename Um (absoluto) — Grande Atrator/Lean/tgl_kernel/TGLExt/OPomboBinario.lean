import TGLExt.TraducaoTuring

set_option autoImplicit false

/-!
# O POMBO BINÁRIO: a família em que toda eliminação simbólica com BDD é exponencial
  [TGLExt — candidato da v421, 25/12/2026; para a rota do Kimi `ODAGDaEliminacao` (eliminação
   existencial num DAG, medida com BDD canônico)]

A rota do Kimi decide `SAT` eliminando as letras uma a uma (`∃x. F = F[x:=0] ∨ F[x:=1]`) num DAG
partilhado, com prova de correção completa no kernel, e mede com BDD canônico, ordens trocadas e
compactação dos nós vivos. A literatura já tem a parede desta classe de algoritmos [KNOWN]:

* Itsykson e Ovcharov, «On Limits of Symbolic Approach to SAT Solving», SAT 2024 (LIPIcs 305, 19):
  todo algoritmo OBDD(∧, ∃, reordenação), isto é, conjunção, eliminação existencial e troca dinâmica da
  ordem das letras, roda em tempo exponencial no princípio do pombo BINÁRIO `BPHP^{n+1}_n`.
* Segerlind, «Nearly-exponential size lower bounds for symbolic quantifier elimination algorithms and
  OBDD-based proofs of unsatisfiability» (2007): cota `2^{Ω((N / log N)^{1/7})}` para toda ordem das
  letras e toda agenda das cláusulas.

A família da parede citada não é o pombo da casa (um bit por par pombo-casa), que as medições do Kimi
completam até h10 sem contradizer nada; é o pombo binário: cada pombo escreve o número da sua casa em
`k` bits.

O que esta pedra PROVA (sem sorry, sem axiom), no tipo do kernel (`CNF`, `satisfeita`, `SAT`):

* `pomboBinario k`: a fórmula com `2^k + 1` pombos, `2^k` casas e `k` letras por pombo; para cada par de
  pombos e cada casa, a cláusula «os dois não estão nessa casa» (`2k` literais).
* `a_clausula_dos_dois_na_mesma_casa_cai`: se os dois pombos escrevem a mesma casa, a cláusula cai.
* ★★ `o_pombo_binario_nao_tem_nome`: `¬ SAT (pomboBinario k)` para todo `k`.

O que fica citado e não tipado: a cota inferior de Itsykson–Ovcharov e a de Segerlind. A pedra dá a
família no formato da fita para a próxima medição; não prova a cota inferior e não move `AFronteira`.
-/

namespace TGLExt.OPomboBinario

open TGLExt TGLExt.TraducaoTuring

variable {m k : ℕ}

/-- A letra do bit `b` do pombo `p`. -/
def letra (p : Fin m) (b : Fin k) : Fin (m * k) := finProdFinEquiv (p, b)

/-- A casa que a palavra `x` escreve para o pombo `p`, em `k` bits. -/
def casaDe (x : Fin (m * k) → Bool) (p : Fin m) : Fin k → Bool := fun b => x (letra p b)

/-- A cláusula «os pombos `p` e `q` não estão os dois na casa `h`». -/
def clausula (p q : Fin m) (h : Fin k → Bool) : Clausula (m * k) :=
  (List.finRange k).map (fun b => (⟨letra p b, !h b⟩ : Literal (m * k)))
    ++ (List.finRange k).map (fun b => (⟨letra q b, !h b⟩ : Literal (m * k)))

/-- O pombo binário com `2^k + 1` pombos e `2^k` casas. -/
noncomputable def pomboBinario (k : ℕ) : CNF ((2 ^ k + 1) * k) :=
  ((Finset.univ.filter
      (fun t : Fin (2 ^ k + 1) × Fin (2 ^ k + 1) × (Fin k → Bool) => t.1 < t.2.1)).toList).map
    (fun t => clausula t.1 t.2.1 t.2.2)

/-- Se os dois pombos escrevem a casa `h`, a cláusula deles nessa casa cai. -/
theorem a_clausula_dos_dois_na_mesma_casa_cai (x : Fin (m * k) → Bool) (p q : Fin m)
    (h : Fin k → Bool) (hp : casaDe x p = h) (hq : casaDe x q = h) :
    satisfeita (clausula p q h) x ≠ true := by
  have h1 : ∀ b, x (letra p b) = h b := fun b => congrFun hp b
  have h2 : ∀ b, x (letra q b) = h b := fun b => congrFun hq b
  intro hs
  unfold satisfeita clausula at hs
  rw [List.any_eq_true] at hs
  obtain ⟨l, hl, hv⟩ := hs
  rcases List.mem_append.1 hl with hl | hl
  · obtain ⟨b, -, rfl⟩ := List.mem_map.1 hl
    simp only [Literal.vale, h1] at hv
    cases hb : h b <;> simp [hb] at hv
  · obtain ⟨b, -, rfl⟩ := List.mem_map.1 hl
    simp only [Literal.vale, h2] at hv
    cases hb : h b <;> simp [hb] at hv

/-- A cláusula do par `p < q` na casa `h` está na fórmula. -/
theorem clausula_na_formula (p q : Fin (2 ^ k + 1)) (hpq : p < q) (h : Fin k → Bool) :
    clausula p q h ∈ pomboBinario k :=
  List.mem_map.2 ⟨(p, q, h), Finset.mem_toList.2 (Finset.mem_filter.2 ⟨Finset.mem_univ _, hpq⟩), rfl⟩

/-- ★★ **O POMBO BINÁRIO NÃO TEM NOME.** -/
theorem o_pombo_binario_nao_tem_nome (k : ℕ) : ¬ SAT (pomboBinario k) := by
  rintro ⟨x, hx⟩
  have hcard : Fintype.card (Fin k → Bool) < Fintype.card (Fin (2 ^ k + 1)) := by simp
  obtain ⟨p, q, hne, heq⟩ := Fintype.exists_ne_map_eq_of_card_lt (casaDe x) hcard
  rcases lt_or_gt_of_ne hne with hpq | hpq
  · exact a_clausula_dos_dois_na_mesma_casa_cai x p q (casaDe x p) rfl heq.symm
      (hx _ (clausula_na_formula p q hpq (casaDe x p)))
  · exact a_clausula_dos_dois_na_mesma_casa_cai x q p (casaDe x q) rfl heq
      (hx _ (clausula_na_formula q p hpq (casaDe x q)))

end TGLExt.OPomboBinario
