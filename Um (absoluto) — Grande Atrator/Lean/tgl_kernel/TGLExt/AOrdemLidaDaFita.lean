import TGLExt.AVarianteInternaNaOrdemNatural

set_option autoImplicit false

/-!
# A ordem lida da fita: o decisor decide SAT em toda fórmula e resolve as igualdades

O decisor (`TGLExt.ODAGDaEliminacao`, variante com a restrição canônica por dentro,
`iteraSuporteCompactadoInterno`) elimina as letras numa lista dada. Na ordem natural dos Nomes,
as igualdades com os nomes separados guardam 2ᵏ nomes (`AVarianteInternaNaOrdemNatural`). Aqui
a ordem sai da própria fórmula: cada letra na primeira vez em que aparece na fita.

* `ordemLida f`: as letras de `f`, na ordem da primeira ocorrência, sem repetição.
* ★ `decideNaOrdemLida_e_sat`: o decisor nessa ordem é exatamente SAT, para toda fórmula;
  `decideNaOrdemLida_paraCNF`: na entrada crua, é `decideSAT`.
* `ordemLida_formulaPares`: numa conjunção de pares de igualdade com nomes distintos, a ordem lida
  é a ordem intercalada x₀, y₀, x₁, y₁, … de `TGLExt.CotaOrdemIntercalada`.
* ★ `a_ordem_lida_resolve_os_pares`: nessa classe, toda tabela, em todo prefixo da ordem lida,
  fica em no máximo 24·(número de pares) + 5 (`cota_take_ordemPares`).
* ★ `cota_polinomial_na_ordem_lida_dos_pares`: a classe tem cota polinomial (linear) no tamanho
  da fita, em todos os prefixos.
* ★ `a_ordem_lida_contra_a_natural`: na família `igualdadesSeparadas k`, a ordem natural guarda
  pelo menos 2ᵏ nomes no prefixo k; a ordem lida fica em no máximo 24k + 5 em todo prefixo.

Leitura: na família que derrubava a ordem natural, a ordem lida da fita torna o decisor linear,
sem perder a correção em nenhuma fórmula. Isso fecha a classe dos pares; `AFronteira` em toda
fórmula segue aberta.
-/

namespace TGLExt.AOrdemLidaDaFita

open TGLExt TGLExt.TraducaoTuring TGLExt.ODAGDaEliminacao
open TGLExt.PonteCookLevin TGLExt.AFronteiraNaLinguaClassica TGLExt.ATetelestaiNaTM2
open TGLExt.ACotaNosPrefixosNaoExiste
open TGLExt.CotaRealDaEliminacao (nomesDaFita_le_codigo)
open TGLExt.RestricaoInternaCanonica (iteraSuporteCompactadoInterno
  leitura_iteraSuporteCompactadoInterno inicialDagCanonicoCompactado
  leitura_inicialDagCanonicoCompactado)
open TGLExt.NodupCanonica (inicialDagCanonicoCompactado_nodup)
open TGLExt.EstadosLimposIsomorfos (limpo_inicialDagCanonicoCompactado)
open TGLExt.OrdemIntercaladaPares (formulaPares ordemPares ParesValidos paresDe
  formulaPares_paresDe paresValidos_paresDe)
open TGLExt.CotaOrdemIntercalada (cota_take_ordemPares)
open TGLExt.AVarianteInternaNaOrdemNatural
  (a_variante_interna_na_ordem_natural_guarda_dois_a_k_nomes)

section Geral

variable {n : ℕ}

/-! ## 1. A ordem lida da fita -/

/-- As letras da fórmula, na ordem em que aparecem na fita. -/
def letrasDaFormula (f : CNF n) : List (Fin n) := f.flatMap fun C => C.map Literal.var

/-- Cada Nome na primeira vez em que aparece. -/
def primeiraOcorrencia : List (Fin n) → List (Fin n)
  | [] => []
  | v :: l => v :: (primeiraOcorrencia l).filter fun w => decide (w ≠ v)

theorem mem_primeiraOcorrencia (l : List (Fin n)) (w : Fin n) :
    w ∈ primeiraOcorrencia l ↔ w ∈ l := by
  induction l with
  | nil => exact Iff.rfl
  | cons v l ih =>
      simp only [primeiraOcorrencia, List.mem_cons, List.mem_filter, ih, decide_eq_true_eq]
      tauto

theorem nodup_primeiraOcorrencia (l : List (Fin n)) : (primeiraOcorrencia l).Nodup := by
  induction l with
  | nil => exact List.nodup_nil
  | cons v l ih =>
      refine List.nodup_cons.mpr ⟨?_, ih.filter _⟩
      intro h
      simp at h

/-- A ordem lida da fita: as letras da fórmula na ordem da primeira ocorrência. -/
def ordemLida (f : CNF n) : List (Fin n) := primeiraOcorrencia (letrasDaFormula f)

theorem mem_ordemLida (f : CNF n) (v : Fin n) : v ∈ ordemLida f ↔ v ∈ letrasDaFormula f :=
  mem_primeiraOcorrencia _ v

theorem nodup_ordemLida (f : CNF n) : (ordemLida f).Nodup := nodup_primeiraOcorrencia _

/-! ## 2. O decisor na ordem lida é SAT, em toda fórmula -/

theorem avalia_dagClausula_congr (C : Clausula n) (x y : Fin n → Bool)
    (h : ∀ l ∈ C, x l.var = y l.var) : avalia x (dagClausula C) = avalia y (dagClausula C) := by
  induction C with
  | nil => rfl
  | cons l C ih =>
      simp only [dagClausula, avalia, Literal.vale]
      rw [h l (by simp), ih (fun l' hl' => h l' (by simp [hl']))]

theorem avalia_dagFormula_congr (f : CNF n) (x y : Fin n → Bool)
    (h : ∀ v ∈ letrasDaFormula f, x v = y v) :
    avalia x (dagFormula f) = avalia y (dagFormula f) := by
  induction f with
  | nil => rfl
  | cons C f ih =>
      have hC : ∀ l ∈ C, x l.var = y l.var := fun l hl =>
        h l.var (List.mem_flatMap.mpr ⟨C, by simp, List.mem_map.mpr ⟨l, hl, rfl⟩⟩)
      have hf : ∀ v ∈ letrasDaFormula f, x v = y v := fun v hv => by
        obtain ⟨C', hC', hv'⟩ := List.mem_flatMap.mp hv
        exact h v (List.mem_flatMap.mpr ⟨C', by simp [hC'], hv'⟩)
      simp only [dagFormula, avalia]
      rw [avalia_dagClausula_congr C x y hC, ih hf]

/-- O decisor (restrição canônica por dentro, compactação) na ordem lida da fita. -/
def decideNaOrdemLida (f : CNF n) : Bool :=
  leituraPendente (iteraSuporteCompactadoInterno (ordemLida f)
    (inicialDagCanonicoCompactado (dagFormula f))).estado (fun _ => false)

/-- ★ O decisor na ordem lida é exatamente SAT, em toda fórmula. -/
theorem decideNaOrdemLida_e_sat (f : CNF n) : decideNaOrdemLida f = true ↔ SAT f := by
  unfold decideNaOrdemLida
  rw [leitura_iteraSuporteCompactadoInterno]
  constructor
  · rintro ⟨y, -, hy⟩
    exact (dagFormula_sat f).mp ⟨y, (leitura_inicialDagCanonicoCompactado _ y).mp hy⟩
  · intro h
    obtain ⟨y, hy⟩ := (dagFormula_sat f).mpr h
    refine ⟨fun i => if i ∈ ordemLida f then y i else false, ?_, ?_⟩
    · intro i hi
      show (if i ∈ ordemLida f then y i else false) = false
      exact if_neg hi
    · refine (leitura_inicialDagCanonicoCompactado _ _).mpr ?_
      have hc : ∀ v ∈ letrasDaFormula f,
          (fun i => if i ∈ ordemLida f then y i else false) v = y v := fun v hv => by
        show (if v ∈ ordemLida f then y v else false) = y v
        exact if_pos ((mem_ordemLida f v).mpr hv)
      exact (avalia_dagFormula_congr f _ y hc).trans hy

/-! ## 3. Nos pares de igualdade, a ordem lida é a intercalada -/

theorem letras_formulaPares_cons (x y : Fin n) (ps : List (Fin n × Fin n)) :
    letrasDaFormula (formulaPares ((x, y) :: ps)) =
      x :: y :: x :: y :: letrasDaFormula (formulaPares ps) := rfl

theorem nao_mem_letras_formulaPares (v : Fin n) : ∀ ps : List (Fin n × Fin n),
    (∀ q ∈ ps, v ≠ q.1 ∧ v ≠ q.2) → v ∉ letrasDaFormula (formulaPares ps)
  | [], _ => by
      show v ∉ ([] : List (Fin n))
      simp
  | (x, y) :: ps, h => by
      rw [letras_formulaPares_cons]
      have hq := h (x, y) (by simp)
      have ih := nao_mem_letras_formulaPares v ps (fun r hr => h r (by simp [hr]))
      simp only [List.mem_cons, not_or]
      exact ⟨hq.1, hq.2, hq.1, hq.2, ih⟩

theorem filtra_cabeca_igual (a : Fin n) (l : List (Fin n)) :
    (a :: l).filter (fun w => decide (w ≠ a)) = l.filter (fun w => decide (w ≠ a)) := by
  simp

theorem filtra_cabeca_diferente (a b : Fin n) (l : List (Fin n)) (h : a ≠ b) :
    (a :: l).filter (fun w => decide (w ≠ b)) = a :: l.filter (fun w => decide (w ≠ b)) := by
  simp [h]

theorem primeiraOcorrencia_bloco (x y : Fin n) (L : List (Fin n)) (hxy : x ≠ y)
    (hx : x ∉ L) (hy : y ∉ L) :
    primeiraOcorrencia (x :: y :: x :: y :: L) = x :: y :: primeiraOcorrencia L := by
  have hfx : (primeiraOcorrencia L).filter (fun w => decide (w ≠ x)) = primeiraOcorrencia L :=
    List.filter_eq_self.mpr fun a ha => decide_eq_true fun h =>
      hx (by rw [← h]; exact (mem_primeiraOcorrencia L a).mp ha)
  have hfy : (primeiraOcorrencia L).filter (fun w => decide (w ≠ y)) = primeiraOcorrencia L :=
    List.filter_eq_self.mpr fun a ha => decide_eq_true fun h =>
      hy (by rw [← h]; exact (mem_primeiraOcorrencia L a).mp ha)
  have h1 : primeiraOcorrencia (y :: L) = y :: primeiraOcorrencia L := by
    show y :: (primeiraOcorrencia L).filter (fun w => decide (w ≠ y)) = _
    rw [hfy]
  have h2 : primeiraOcorrencia (x :: y :: L) = x :: y :: primeiraOcorrencia L := by
    show x :: (primeiraOcorrencia (y :: L)).filter (fun w => decide (w ≠ x)) = _
    rw [h1, filtra_cabeca_diferente y x _ (Ne.symm hxy), hfx]
  have h3 : primeiraOcorrencia (y :: x :: y :: L) = y :: x :: primeiraOcorrencia L := by
    show y :: (primeiraOcorrencia (x :: y :: L)).filter (fun w => decide (w ≠ y)) = _
    rw [h2, filtra_cabeca_diferente x y _ hxy, filtra_cabeca_igual y, hfy]
  show x :: (primeiraOcorrencia (y :: x :: y :: L)).filter (fun w => decide (w ≠ x)) = _
  rw [h3, filtra_cabeca_diferente y x _ (Ne.symm hxy), filtra_cabeca_igual x, hfx]

/-- Nos pares com nomes distintos, a ordem lida da fita é a ordem intercalada. -/
theorem ordemLida_formulaPares (ps : List (Fin n × Fin n)) (hp : ParesValidos ps) :
    ordemLida (formulaPares ps) = ordemPares ps := by
  induction ps with
  | nil => rfl
  | cons p ps ih =>
      rcases p with ⟨x, y⟩
      have hxy : x ≠ y := hp.1 (x, y) (by simp)
      have hpair := (List.pairwise_cons.mp hp.2).1
      have hpT : ParesValidos ps :=
        ⟨fun r hr => hp.1 r (by simp [hr]), (List.pairwise_cons.mp hp.2).2⟩
      have hx := nao_mem_letras_formulaPares x ps fun q hq =>
        ⟨(hpair q hq).1, (hpair q hq).2.1⟩
      have hy := nao_mem_letras_formulaPares y ps fun q hq =>
        ⟨(hpair q hq).2.2.1, (hpair q hq).2.2.2⟩
      show primeiraOcorrencia (letrasDaFormula (formulaPares ((x, y) :: ps))) =
        x :: y :: ordemPares ps
      rw [letras_formulaPares_cons, primeiraOcorrencia_bloco x y _ hxy hx hy]
      exact congrArg (fun l => x :: y :: l) (ih hpT)

/-- ★ Nos pares com nomes distintos, toda tabela, em todo prefixo da ordem lida, fica em
24·(número de pares) + 5. -/
theorem a_ordem_lida_resolve_os_pares (ps : List (Fin n × Fin n)) (hp : ParesValidos ps)
    (m : ℕ) :
    (iteraSuporteCompactadoInterno ((ordemLida (formulaPares ps)).take m)
      (inicialDagCanonicoCompactado (dagFormula (formulaPares ps)))).estado.tabela.length ≤
        24 * ps.length + 5 := by
  rw [ordemLida_formulaPares ps hp]
  exact cota_take_ordemPares m ps _ (inicialDagCanonicoCompactado_nodup _)
    (limpo_inicialDagCanonicoCompactado _) hp

theorem ordemPares_length (ps : List (Fin n × Fin n)) :
    (ordemPares ps).length = 2 * ps.length := by
  induction ps with
  | nil => rfl
  | cons p ps ih =>
      have h : (ordemPares (p :: ps)).length = (ordemPares ps).length + 1 + 1 := rfl
      rw [h, ih, List.length_cons]
      omega

/-- Pares com nomes distintos usam pelo menos o dobro de Nomes. -/
theorem pares_le_nomes (ps : List (Fin n × Fin n)) (hp : ParesValidos ps) : ps.length ≤ n := by
  have hnd : (ordemPares ps).Nodup := by
    rw [← ordemLida_formulaPares ps hp]
    exact nodup_ordemLida _
  have h := hnd.length_le_card
  rw [ordemPares_length, Fintype.card_fin] at h
  omega

end Geral

/-! ## 4. A classe dos pares na fita: cota polinomial na ordem lida -/

/-- Na entrada crua, o decisor na ordem lida é `decideSAT`. -/
theorem decideNaOrdemLida_paraCNF (f : FormulaCrua) :
    decideNaOrdemLida (paraCNF f) = decideSAT f := by
  apply Bool.eq_iff_iff.mpr
  rw [decideNaOrdemLida_e_sat]
  classical
  unfold decideSAT
  rw [decide_eq_true_eq]
  exact (sat_cru_sse_sat f).symm.trans (satisfazivel_iff_satcru f).symm

/-- A classe das conjunções de pares de igualdade com nomes distintos, na CNF da fita. -/
def ClasseDosPares (f : FormulaCrua) : Prop :=
  ∃ ps : List (Fin (nomesDaFita f) × Fin (nomesDaFita f)),
    ParesValidos ps ∧ paraCNF f = formulaPares ps

/-- Cota polinomial das tabelas, em todos os prefixos da ordem lida, numa classe de fórmulas. -/
def CotaPolinomialNaOrdemLida (C : FormulaCrua → Prop) : Prop :=
  ∃ p : Polynomial ℕ, ∀ f : FormulaCrua, C f → ∀ m : ℕ,
    (iteraSuporteCompactadoInterno ((ordemLida (paraCNF f)).take m)
      (inicialDagCanonicoCompactado (dagFormula (paraCNF f)))).estado.tabela.length ≤
        p.eval (codificaSoFormula f).length

/-- ★ A classe dos pares tem cota polinomial (linear) na ordem lida da fita. -/
theorem cota_polinomial_na_ordem_lida_dos_pares : CotaPolinomialNaOrdemLida ClasseDosPares := by
  refine ⟨Polynomial.C 24 * Polynomial.X + Polynomial.C 5, ?_⟩
  intro f hf m
  obtain ⟨ps, hp, hfp⟩ := hf
  have h := a_ordem_lida_resolve_os_pares ps hp m
  rw [← hfp] at h
  have hN := pares_le_nomes ps hp
  have hc := nomesDaFita_le_codigo f
  simp only [Polynomial.eval_add, Polynomial.eval_mul, Polynomial.eval_C, Polynomial.eval_X]
  omega

/-! ## 5. A família que derrubava a ordem natural -/

theorem igualdadesEm_iguais {k N : ℕ} (X Y : Fin k → Fin N) :
    TGLExt.AsIgualdadesNaTabelaDoDecisor.igualdadesEm X Y =
      TGLExt.CotaInicialLimpa.igualdadesEm X Y := rfl

theorem classeDosPares_igualdadesSeparadas (k : ℕ) : ClasseDosPares (igualdadesSeparadas k) :=
  ⟨paresDe (XSep k) (YSep k),
    paresValidos_paresDe _ _ (XSep_inj k) (YSep_inj k) (XSep_ne_YSep k),
    by rw [paraCNF_igualdadesSeparadas, igualdadesEm_iguais, formulaPares_paresDe]⟩

/-- ★ Nas igualdades com os nomes separados, toda tabela da ordem lida fica em no máximo 24k + 5. -/
theorem a_ordem_lida_resolve_as_igualdades_separadas (k m : ℕ) :
    (iteraSuporteCompactadoInterno ((ordemLida (paraCNF (igualdadesSeparadas k))).take m)
      (inicialDagCanonicoCompactado
        (dagFormula (paraCNF (igualdadesSeparadas k))))).estado.tabela.length ≤ 24 * k + 5 := by
  have hp := paresValidos_paresDe (XSep k) (YSep k) (XSep_inj k) (YSep_inj k) (XSep_ne_YSep k)
  have h := a_ordem_lida_resolve_os_pares _ hp m
  rw [formulaPares_paresDe, ← igualdadesEm_iguais, ← paraCNF_igualdadesSeparadas] at h
  have hlen : (paresDe (XSep k) (YSep k)).length = k := by simp [paresDe]
  rw [hlen] at h
  exact h

/-- ★ As duas ordens na mesma família: a natural guarda pelo menos 2ᵏ nomes no prefixo k; a lida
da fita fica em no máximo 24k + 5 em todo prefixo. -/
theorem a_ordem_lida_contra_a_natural (k : ℕ) :
    2 ^ k ≤ (iteraSuporteCompactadoInterno
      ((List.finRange (nomesDaFita (igualdadesSeparadas k))).take k)
      (inicialSuporteCanonico (paraCNF (igualdadesSeparadas k)))).estado.tabela.length ∧
    ∀ m, (iteraSuporteCompactadoInterno ((ordemLida (paraCNF (igualdadesSeparadas k))).take m)
      (inicialDagCanonicoCompactado
        (dagFormula (paraCNF (igualdadesSeparadas k))))).estado.tabela.length ≤ 24 * k + 5 :=
  ⟨a_variante_interna_na_ordem_natural_guarda_dois_a_k_nomes k,
    a_ordem_lida_resolve_as_igualdades_separadas k⟩

end TGLExt.AOrdemLidaDaFita
