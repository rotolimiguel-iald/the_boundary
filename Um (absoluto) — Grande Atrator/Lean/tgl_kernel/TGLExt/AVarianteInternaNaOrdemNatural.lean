import TGLExt.ACotaNosPrefixosNaoExiste
import TGLExt.AsIgualdadesNaEliminacaoCanonica

set_option autoImplicit false

/-!
# A variante internamente canônica, na ordem natural, também guarda 2ᵏ nomes

Depois das paredes do PR 16, o Kimi trocou a restrição do decisor por uma restrição canônica por
dentro (`TGLExt.RestricaoInternaCanonica`: `iteraSuporteCompactadoInterno`,
`decideSuporteCompactadoCanonicoInterno`) e provou que, na ordem intercalada x₀, y₀, x₁, y₁, …,
a tabela das igualdades fica linear (`TGLExt.CotaOrdemIntercalada`). Aqui se mostra que, na ordem
natural do decisor, a variante nova ainda passa de todo polinômio na mesma família 2-SAT.

O caminho usa as formas limpas dele (`TGLExt.EstadosLimposIsomorfos`): cada passo com a letra
presente leva uma raiz que representa d a uma raiz que representa `eliminaCanon v d`
(`passo_interno_forma`, a prova de `limpo_passo_interno` sem exigir que o estado de partida já
esteja limpo), e toda sub-DAG da raiz tem um ID na tabela (`existe_desenrola_subDag`). Por isso a
tabela tem pelo menos tantos IDs quanto sub-DAGs distintas (`tabela_le_de_forma`). No DAG por
termos, eliminar as x deixa 2ᵏ resíduos distintos (`dois_a_k_subDags`, a contagem de
`AsIgualdadesNaEliminacaoCanonica` para letras X, Y quaisquer, injetivas e disjuntas).

* `passo_interno_forma`, `itera_interno_forma`: a iteração interna acompanha
  `eliminaListaCanonica` enquanto cada letra tem folha no DAG corrente (`Ocorre`).
* `ocorre_letras_X`: nas igualdades, cada xⱼ tem folha depois de eliminar x₀, …, xⱼ₋₁.
* ★ `a_variante_interna_guarda_dois_a_k_nomes`: eliminando as x, a tabela da variante interna tem
  pelo menos 2ᵏ nomes.
* ★ `a_variante_interna_na_ordem_natural_guarda_dois_a_k_nomes`: na família
  `igualdadesSeparadas k`, o prefixo k da ordem natural já dá 2ᵏ.
* ★ `nao_ha_cota_polinomial_das_tabelas_nos_prefixos_interna`: a condição dos prefixos, escrita
  para a variante interna, é falsa.

Leitura: a restrição canônica por dentro conserta a ordem intercalada, não a ordem natural. O
decisor `decideSuporteCompactadoCanonicoInterno` elimina na ordem dos Nomes da fita; nessa ordem a
tabela passa de todo polinômio numa família 2-SAT. Escolher a ordem pela fórmula, em tempo
polinomial, é outra condição, não tipada aqui; `AFronteira` segue aberta.
-/

namespace TGLExt.AVarianteInternaNaOrdemNatural

open TGLExt TGLExt.TraducaoTuring TGLExt.ODAGDaEliminacao TGLExt.AEliminacaoSemSimplificar
open TGLExt.AsIgualdadesNaEliminacaoCanonica TGLExt.AsIgualdadesNaTabelaDoDecisor
open TGLExt.ACotaNosPrefixosNaoExiste
open TGLExt.PonteCookLevin TGLExt.APonteAoTM2 TGLExt.AFronteiraNaLinguaClassica
open TGLExt.RestricaoInternaCanonica (iteraSuporteCompactadoInterno passoValidoCompactadoInterno
  passoVariavelCanonicoInternoCompactado passoVariavelCanonicoInterno
  passoVariavelCanonicoInterno_validaID passoVariavelCanonicoInternoCompactado_validaID
  eliminaIDMemoCanonicaInterna)
open TGLExt.EstadosLimposIsomorfos (LimpoEm limpo_compactaPendenteOrdenado
  juntaIDsCanonica_singleton_usa)
open TGLExt.CotaOrdemIntercalada (TemFolha usaVariavel_de_temFolha)
open TGLExt.CoberturaPorForma (existe_desenrola_subDag)
open TGLExt.FormaDeDag (FormaDe formaDe_unica formaDe_extensao internoDAGCanonica_forma)
open TGLExt.TransporteForma (desenrolaID formaDe_desenrolaID eliminaIDMemoCanonicaInterna_forma)
open TGLExt.NodupCanonica (internoDAGCanonica_nodup passoVariavelCanonicoInternoCompactado_nodup)
open TGLExt.IgualdadeOrdemBoa (fora_singleton_vazio_se_usa)
open TGLExt.FormaIsomorfaExtensao (internoNo_nodup)

section Geral

variable {n k : ℕ}

/-! ## 1. O passo interno acompanha a eliminação canônica do DAG -/

/-- Um passo da variante interna, a partir de uma raiz única que representa d e usa v, dá um estado
limpo de `eliminaCanon v d`. É a prova de `limpo_passo_interno` com a raiz dada, sem pedir que o
estado de partida já seja limpo (a inicialização do decisor guarda nós que não alcança). -/
theorem passo_interno_forma {A : EstadoPendente n} {d : Dag n} {r : ℕ}
    (hvA : ValidaID A.tabela) (hnA : A.tabela.Nodup) (hRA : A.raizes = [r])
    (hfA : FormaDe A.tabela r d) (v : Fin n) (hu : usaVariavel A.tabela v r = true) :
    LimpoEm (passoVariavelCanonicoInternoCompactado A hvA v)
      (passoVariavelCanonicoInternoCompactado_validaID A hvA v) (eliminaCanon v d) := by
  have hr : r < A.tabela.length := A.hb r (by simp [hRA])
  have hroot : desenrolaID A.tabela hvA r = d :=
    (formaDe_unica _ _ hfA (formaDe_desenrolaID A.tabela hvA r hr)).symm
  let q := internoNo No.verdadeiro A.tabela
  have hqV : ValidaID q.1 := internoNo_validaID _ _ hvA trivial
  have hqN : q.1.Nodup := internoNo_nodup _ _ hnA
  have hqExt : Extensao A.tabela q.1 := internoNo_extensao _ _
  have hrq : r < q.1.length := lt_of_lt_of_le hr (extensao_length hqExt)
  have hJ : juntaIDsCanonica A.tabela [r] = (q.1, r) := by
    simpa [q] using juntaIDsCanonica_singleton_usa A.tabela hvA v r hr hu
  have hrootQ : desenrolaID q.1 hqV r = desenrolaID A.tabela hvA r := by
    exact formaDe_unica _ _ (formaDe_desenrolaID q.1 hqV r hrq)
      (formaDe_extensao hqExt (formaDe_desenrolaID A.tabela hvA r hr))
  have hrootQD : desenrolaID q.1 hqV r = d := hrootQ.trans hroot
  let e := eliminaIDMemoCanonicaInterna q.1 hqV v r
  have heForm := eliminaIDMemoCanonicaInterna_forma q.1 hqV hqN v r hrq
  have heForm' : FormaDe e.1 e.2 (eliminaCanon v d) := by
    rw [hrootQD] at heForm
    simpa [eliminaCanon] using heForm
  have hf0 : foraComSuporte (suporteTabela A.tabela v) [r] = [] :=
    fora_singleton_vazio_se_usa A.tabela hvA v r hr hu
  have hf : foraComSuporte (suporteTabela A.tabela v) A.raizes = [] := by
    rw [hRA]
    exact hf0
  have hd : dentroComSuporte (suporteTabela A.tabela v) A.raizes = [r] := by
    rw [hRA]
    rw [dentroComSuporte_e A.tabela hvA v [r] (by simpa using hr)]
    simp [dentroDaVariavel, hu]
  let u := passoVariavelCanonicoInterno A hvA v
  have hrootsU : u.raizes = [e.2] := by
    simp [u, passoVariavelCanonicoInterno, hd, hf, hJ, q, e]
  have htableU : u.tabela = e.1 := by
    simp [u, passoVariavelCanonicoInterno, hd, hf, hJ, q, e]
  have hformU : FormaDe u.tabela e.2 (eliminaCanon v d) := by
    rw [htableU]
    exact heForm'
  simpa [u, passoVariavelCanonicoInternoCompactado] using
    limpo_compactaPendenteOrdenado u (passoVariavelCanonicoInterno_validaID A hvA v)
      hrootsU hformU

/-- Cada letra da lista tem folha no DAG corrente, depois de eliminar as anteriores. -/
def Ocorre : List (Fin n) → Dag n → Prop
  | [], _ => True
  | v :: is, d => TemFolha v d ∧ Ocorre is (eliminaCanon v d)

/-- A iteração interna leva uma raiz única que representa d a uma raiz única que representa
`eliminaListaCanonica is d`, enquanto cada letra tem folha. -/
theorem itera_interno_forma :
    ∀ (is : List (Fin n)) (S : EstadoValido n) (d : Dag n) (r : ℕ),
      S.estado.raizes = [r] → FormaDe S.estado.tabela r d → S.estado.tabela.Nodup →
      Ocorre is d →
      ∃ r', (iteraSuporteCompactadoInterno is S).estado.raizes = [r'] ∧
        FormaDe (iteraSuporteCompactadoInterno is S).estado.tabela r'
          (eliminaListaCanonica is d)
  | [], _, _, r, hR, hF, _, _ => ⟨r, hR, hF⟩
  | v :: is, S, d, r, hR, hF, hN, hO => by
      obtain ⟨hT, hO'⟩ := hO
      have hu := usaVariavel_de_temFolha S.estado.tabela S.valida v hF hT
      obtain ⟨r1, hR1, hF1, -⟩ := passo_interno_forma S.valida hN hR hF v hu
      have hN1 := passoVariavelCanonicoInternoCompactado_nodup S.estado S.valida v hN
      exact itera_interno_forma is (passoValidoCompactadoInterno S v) (eliminaCanon v d) r1
        hR1 hF1 hN1 hO'

/-- A tabela tem pelo menos tantos IDs quanto sub-DAGs distintas da raiz. -/
theorem tabela_le_de_forma (t : List (No n)) (hv : ValidaID t) {r : ℕ} {d : Dag n}
    (hF : FormaDe t r d) : (TGLExt.ODAGDaEliminacao.tabela d).length ≤ t.length := by
  classical
  have hex : ∀ D ∈ TGLExt.ODAGDaEliminacao.tabela d,
      ∃ j, j < t.length ∧ desenrolaID t hv j = D :=
    fun D hD => existe_desenrola_subDag t hv hF hD
  let f : Dag n → ℕ := fun D =>
    if h : D ∈ TGLExt.ODAGDaEliminacao.tabela d then Classical.choose (hex D h) else 0
  have hf : ∀ D (h : D ∈ TGLExt.ODAGDaEliminacao.tabela d),
      f D < t.length ∧ desenrolaID t hv (f D) = D := by
    intro D h
    have hc := Classical.choose_spec (hex D h)
    simp only [f, dif_pos h]
    exact hc
  have hnd : ((TGLExt.ODAGDaEliminacao.tabela d).map f).Nodup := by
    apply List.Nodup.map_on _ (tabela_nodup d)
    intro D1 h1 D2 h2 he
    calc D1 = desenrolaID t hv (f D1) := (hf D1 h1).2.symm
      _ = desenrolaID t hv (f D2) := by rw [he]
      _ = D2 := (hf D2 h2).2
  have hsub : ((TGLExt.ODAGDaEliminacao.tabela d).map f).toFinset ⊆ Finset.range t.length := by
    intro j hj
    obtain ⟨D, hD, rfl⟩ := List.mem_map.1 (List.mem_toFinset.1 hj)
    exact Finset.mem_range.2 (hf D hD).1
  have h1 := Finset.card_le_card hsub
  rw [List.toFinset_card_of_nodup hnd, List.length_map, Finset.card_range] at h1
  exact h1

/-! ## 2. As igualdades com letras X, Y quaisquer, no DAG por termos -/

/-- Um ponto que dá a às letras X e b às letras Y. -/
noncomputable def ponto (X Y : Fin k → Fin n) (a b : Fin k → Bool) (v : Fin n) : Bool :=
  if h : ∃ j, X j = v then a (Classical.choose h)
  else if h' : ∃ j, Y j = v then b (Classical.choose h') else false

theorem ponto_X (X Y : Fin k → Fin n) (hX : Function.Injective X) (a b : Fin k → Bool)
    (j : Fin k) : ponto X Y a b (X j) = a j := by
  have h : ∃ j', X j' = X j := ⟨j, rfl⟩
  simp only [ponto]
  rw [dif_pos h]
  exact congrArg a (hX (Classical.choose_spec h))

theorem ponto_Y (X Y : Fin k → Fin n) (hY : Function.Injective Y) (hXY : ∀ i i', X i ≠ Y i')
    (a b : Fin k → Bool) (j : Fin k) : ponto X Y a b (Y j) = b j := by
  have h0 : ¬ ∃ j', X j' = Y j := fun ⟨j', h⟩ => hXY j' j h
  have h : ∃ j', Y j' = Y j := ⟨j, rfl⟩
  simp only [ponto]
  rw [dif_neg h0, dif_pos h]
  exact congrArg b (hY (Classical.choose_spec h))

/-- Leitura das igualdades com letras x fixadas e letras x eliminadas. -/
theorem avalia_elimTodas_igualdadesEm (X Y : Fin k → Fin n) (hX : Function.Injective X)
    (hXY : ∀ i i', X i ≠ Y i') (is : List (Fin n))
    (ρ : Fin n → Option Bool) (hy : ∀ j, ρ (Y j) = none) (hyis : ∀ j, Y j ∉ is)
    (hdis : ∀ v ∈ is, ρ v = none) (z : Fin n → Bool) :
    avalia z (elimTodas is (restr ρ (dagFormula (igualdadesEm X Y)))) = true ↔
      ∀ j, (ρ (X j)).getD (z (X j)) = z (Y j) ∨ X j ∈ is := by
  rw [avalia_elimTodas]
  simp only [avalia_restr, avalia_igualdadesEm, hy, Option.getD_none]
  constructor
  · rintro ⟨w, hw, h⟩ j
    by_cases hj : X j ∈ is
    · exact Or.inr hj
    · left
      have h1 := h j
      rw [hw (X j) hj, hw (Y j) (hyis j)] at h1
      exact h1
  · intro h
    let w : Fin n → Bool := fun v =>
      if hv : ∃ j, X j = v ∧ v ∈ is then z (Y (Classical.choose hv)) else z v
    have hwY : ∀ j, w (Y j) = z (Y j) := by
      intro j
      have h0 : ¬ ∃ j', X j' = Y j ∧ Y j ∈ is := fun ⟨j', hj', _⟩ => hXY j' j hj'
      simp only [w, dif_neg h0]
    have hwX : ∀ j, X j ∈ is → w (X j) = z (Y j) := by
      intro j hj
      have h1 : ∃ j', X j' = X j ∧ X j ∈ is := ⟨j, rfl, hj⟩
      simp only [w, dif_pos h1]
      rw [hX (Classical.choose_spec h1).1]
    have hwF : ∀ v, v ∉ is → w v = z v := by
      intro v hv
      have h0 : ¬ ∃ j, X j = v ∧ v ∈ is := fun ⟨_, _, h'⟩ => hv h'
      simp only [w, dif_neg h0]
    refine ⟨w, fun v hv => hwF v hv, ?_⟩
    intro j
    rw [hwY j]
    by_cases hj : X j ∈ is
    · rw [hdis _ hj, Option.getD_none, hwX j hj]
    · rw [hwF _ hj]
      rcases h j with h1 | h1
      · exact h1
      · exact absurd h1 hj

theorem boa_igualdadesEm (X Y : Fin k → Fin n) (hX : Function.Injective X)
    (hY : Function.Injective Y) (hXY : ∀ i i', X i ≠ Y i') :
    ∀ (is : List (Fin n)), is.Nodup → (∀ v ∈ is, ∃ j, v = X j) →
      ∀ ρ : Fin n → Option Bool, (∀ j, ρ (Y j) = none) → (∀ v ∈ is, ρ v = none) →
        Boa is (restr ρ (dagFormula (igualdadesEm X Y)))
  | [], _, _, _, _, _ => trivial
  | i :: is, hnd, hx, ρ, hy, hdis => by
      obtain ⟨j0, rfl⟩ := hx i (by simp)
      have hi : X j0 ∉ is := (List.nodup_cons.mp hnd).1
      have hnd' := (List.nodup_cons.mp hnd).2
      have hx' : ∀ v ∈ is, ∃ j, v = X j := fun v hv => hx v (by simp [hv])
      have hρ0 : ρ (X j0) = none := hdis _ (by simp)
      have hyis : ∀ j, Y j ∉ is := by
        intro j hj
        obtain ⟨j', hj'⟩ := hx' _ hj
        exact hXY j' j hj'.symm
      -- a marcação com xⱼ₀ fixada em b
      have hyb : ∀ (b : Bool) j, Function.update ρ (X j0) (some b) (Y j) = none := by
        intro b j
        rw [Function.update_of_ne (hXY j0 j).symm]
        exact hy j
      have hdisb : ∀ (b : Bool), ∀ v ∈ is, Function.update ρ (X j0) (some b) v = none := by
        intro b v hv
        have hne : v ≠ X j0 := by
          rintro rfl
          exact hi hv
        rw [Function.update_of_ne hne]
        exact hdis v (by simp [hv])
      have hsem := fun (b : Bool) (z : Fin n → Bool) =>
        avalia_elimTodas_igualdadesEm X Y hX hXY is (Function.update ρ (X j0) (some b)) (hyb b) hyis
          (hdisb b) z
      -- o ponto que satisfaz: cada yⱼ com o valor fixado de xⱼ (ou falso)
      let g : Bool → Fin k → Bool := fun b j => (Function.update ρ (X j0) (some b) (X j)).getD false
      have hgj0 : ∀ b, g b j0 = b := by
        intro b
        simp [g]
      have hsat : ∀ b, avalia (ponto X Y (g b) (g b))
          (elimTodas is (restr (Function.update ρ (X j0) (some b)) (dagFormula (igualdadesEm X Y)))) = true := by
        intro b
        rw [hsem]
        intro j
        left
        have hl : ponto X Y (g b) (g b) (X j) = g b j := ponto_X X Y hX _ _ j
        have hr : ponto X Y (g b) (g b) (Y j) = g b j := ponto_Y X Y hY hXY _ _ j
        rw [hl, hr]
        cases h : Function.update ρ (X j0) (some b) (X j) with
        | none => simp [g, h]
        | some c => simp [g, h]
      have hfal : ∀ b, avalia (ponto X Y (g (!b)) (g (!b)))
          (elimTodas is (restr (Function.update ρ (X j0) (some b)) (dagFormula (igualdadesEm X Y)))) ≠ true := by
        intro b h
        rw [hsem] at h
        rcases h j0 with h1 | h1
        · have hr : ponto X Y (g (!b)) (g (!b)) (Y j0) = g (!b) j0 := ponto_Y X Y hY hXY _ _ j0
          rw [hr, hgj0, Function.update_self] at h1
          cases b <;> simp at h1
        · exact hi h1
      have hR : ∀ b, restringe (X j0) b (restr ρ (dagFormula (igualdadesEm X Y))) =
          restr (Function.update ρ (X j0) (some b)) (dagFormula (igualdadesEm X Y)) :=
        fun b => restringe_restr ρ (X j0) b hρ0 _
      simp only [Boa, hR]
      refine ⟨⟨?_, ?_, ?_⟩, ?_, ?_⟩
      · exact ⟨ponto X Y (g false) (g false), ponto X Y (g (!false)) (g (!false)),
          fun h => hfal false (h ▸ hsat false)⟩
      · exact ⟨ponto X Y (g true) (g true), ponto X Y (g (!true)) (g (!true)),
          fun h => hfal true (h ▸ hsat true)⟩
      · refine ⟨ponto X Y (g false) (g false), fun h => ?_⟩
        have h1 := hsat false
        rw [h] at h1
        exact hfal true (by simpa using h1)
      · exact boa_igualdadesEm X Y hX hY hXY is hnd' hx' _ (hyb false) (hdisb false)
      · exact boa_igualdadesEm X Y hX hY hXY is hnd' hx' _ (hyb true) (hdisb true)

/-! ## 6. A parede -/

/-! ## 3. Eliminar as x deixa 2ᵏ sub-DAGs distintas -/

/-- Eliminando as letras X das igualdades, com simplificação, o DAG tem pelo menos 2ᵏ sub-DAGs
distintas (os resíduos de cada palavra das x). -/
theorem dois_a_k_subDags (X Y : Fin k → Fin n) (hX : Function.Injective X)
    (hY : Function.Injective Y) (hXY : ∀ i i', X i ≠ Y i') :
    2 ^ k ≤ (TGLExt.ODAGDaEliminacao.tabela (canon (elimTodas ((List.finRange k).map X).reverse
      (dagFormula (igualdadesEm X Y))))).length := by
  have hnd : (((List.finRange k).map X).reverse).Nodup :=
    List.nodup_reverse.2 (List.Nodup.map hX (List.nodup_finRange k))
  have hmemx : ∀ v ∈ ((List.finRange k).map X).reverse, ∃ j, v = X j := by
    intro v hv
    rw [List.mem_reverse] at hv
    obtain ⟨j, -, rfl⟩ := List.mem_map.1 hv
    exact ⟨j, rfl⟩
  have hxmem : ∀ j, X j ∈ ((List.finRange k).map X).reverse := by
    intro j
    rw [List.mem_reverse]
    exact List.mem_map.2 ⟨j, List.mem_finRange j, rfl⟩
  have hynot : ∀ j, Y j ∉ ((List.finRange k).map X).reverse := by
    intro j hj
    obtain ⟨j', hj'⟩ := hmemx _ hj
    exact hXY j' j hj'.symm
  have hboa : Boa ((List.finRange k).map X).reverse (dagFormula (igualdadesEm X Y)) := by
    have h := boa_igualdadesEm X Y hX hY hXY ((List.finRange k).map X).reverse hnd hmemx (fun _ => none) (fun _ => rfl)
      (fun _ _ => rfl)
    rwa [restr_none] at h
  let σ : (Fin k → Bool) → Fin n → Bool := fun τ => ponto X Y τ (fun _ => false)
  let g : (Fin k → Bool) → Dag n := fun τ =>
    canon (restr (marcaDe ((List.finRange k).map X).reverse (σ τ)) (dagFormula (igualdadesEm X Y)))
  have hmx : ∀ τ j, marcaDe ((List.finRange k).map X).reverse (σ τ) (X j) = some (τ j) := by
    intro τ j
    have e : marcaDe ((List.finRange k).map X).reverse (σ τ) (X j) =
        if X j ∈ ((List.finRange k).map X).reverse then some (σ τ (X j)) else none := rfl
    rw [e, if_pos (hxmem j)]
    exact congrArg some (ponto_X X Y hX τ _ j)
  have hmy : ∀ τ j, marcaDe ((List.finRange k).map X).reverse (σ τ) (Y j) = none := by
    intro τ j
    have e : marcaDe ((List.finRange k).map X).reverse (σ τ) (Y j) =
        if Y j ∈ ((List.finRange k).map X).reverse then some (σ τ (Y j)) else none := rfl
    rw [e, if_neg (hynot j)]
  have hval : ∀ τ (z : Fin n → Bool), avalia z (g τ) = true ↔ ∀ j, τ j = z (Y j) := by
    intro τ z
    show avalia z (canon (restr (marcaDe ((List.finRange k).map X).reverse (σ τ)) (dagFormula (igualdadesEm X Y))))
      = true ↔ _
    rw [avalia_canon, avalia_restr, avalia_igualdadesEm]
    simp only [hmx, hmy, Option.getD_some, Option.getD_none]
  have hinj : Function.Injective g := by
    intro τ τ' h
    funext j
    have h1 := (hval τ (ponto X Y τ τ)).2 (fun i => (ponto_Y X Y hY hXY τ τ i).symm)
    rw [h, hval] at h1
    exact ((h1 j).trans (ponto_Y X Y hY hXY τ τ j)).symm
  have hsub : Finset.univ.image g ⊆
      (TGLExt.ODAGDaEliminacao.tabela (canon (elimTodas ((List.finRange k).map X).reverse
        (dagFormula (igualdadesEm X Y))))).toFinset := by
    intro d hd
    rcases Finset.mem_image.mp hd with ⟨τ, _, rfl⟩
    have h := residuo_em_canon ((List.finRange k).map X).reverse hnd (dagFormula (igualdadesEm X Y)) hboa (σ τ)
    rw [List.mem_toFinset]
    exact h
  have hcard : (Finset.univ.image g).card = 2 ^ k := by
    rw [Finset.card_image_of_injective _ hinj, Finset.card_univ, Fintype.card_fun,
      Fintype.card_bool, Fintype.card_fin]
  calc 2 ^ k = (Finset.univ.image g).card := hcard.symm
    _ ≤ (TGLExt.ODAGDaEliminacao.tabela (canon (elimTodas ((List.finRange k).map X).reverse
          (dagFormula (igualdadesEm X Y))))).toFinset.card := Finset.card_le_card hsub
    _ = (TGLExt.ODAGDaEliminacao.tabela (canon (elimTodas ((List.finRange k).map X).reverse
          (dagFormula (igualdadesEm X Y))))).length :=
        List.toFinset_card_of_nodup (tabela_nodup _)

/-! ## 4. Cada x tem folha quando chega a sua vez -/

/-- Sem folha de v, a leitura não depende de v. -/
theorem avalia_update_sem_folha (v : Fin n) (d : Dag n) (h : ¬ TemFolha v d)
    (x : Fin n → Bool) (b : Bool) : avalia (Function.update x v b) d = avalia x d := by
  induction d with
  | falso => rfl
  | verdadeiro => rfl
  | letra l =>
      have hl : l.var ≠ v := h
      simp only [avalia, Literal.vale, Function.update_of_ne hl]
  | e a c iha ihc =>
      simp only [TemFolha, not_or] at h
      simp only [avalia, iha h.1, ihc h.2]
  | ou a c iha ihc =>
      simp only [TemFolha, not_or] at h
      simp only [avalia, iha h.1, ihc h.2]

theorem ocorre_de_indices : ∀ (l : List (Fin n)) (d : Dag n),
    (∀ m (hm : m < l.length), TemFolha l[m] (eliminaListaCanonica (l.take m) d)) → Ocorre l d
  | [], _, _ => trivial
  | v :: l, d, h => by
      refine ⟨?_, ocorre_de_indices l (eliminaCanon v d) ?_⟩
      · simpa [eliminaListaCanonica] using h 0 (by simp)
      · intro m hm
        have h1 := h (m + 1) (by simp only [List.length_cons]; omega)
        simpa [eliminaListaCanonica] using h1

/-- Depois de eliminar x₀, …, xₘ₋₁, a letra xₘ ainda tem folha. -/
theorem temFolha_prefixo (X Y : Fin k → Fin n) (hX : Function.Injective X)
    (hXY : ∀ i i', X i ≠ Y i') (m : ℕ) (hm : m < k) :
    TemFolha (X ⟨m, hm⟩) (eliminaListaCanonica (((List.finRange k).map X).take m)
      (canon (dagFormula (igualdadesEm X Y)))) := by
  by_contra hT
  have hxp : X ⟨m, hm⟩ ∉ ((List.finRange k).map X).take m := by
    intro hmem
    obtain ⟨i, hi, he⟩ := List.mem_take_iff_getElem.1 hmem
    rw [List.getElem_map] at he
    have h2 := congrArg Fin.val (hX he)
    simp at h2
    omega
  have hyp : ∀ j, Y j ∉ ((List.finRange k).map X).take m := by
    intro j hmem
    obtain ⟨i, -, he⟩ := List.mem_map.1 (List.mem_of_mem_take hmem)
    exact hXY i j he
  have hsem : ∀ z, avalia z (eliminaListaCanonica (((List.finRange k).map X).take m)
      (canon (dagFormula (igualdadesEm X Y)))) = true ↔
      ∃ y, concordaFora (((List.finRange k).map X).take m) z y ∧ ∀ i, y (X i) = y (Y i) := by
    intro z
    rw [AsIgualdadesNaEliminacaoCanonica.eliminaListaCanonica_de_canon, avalia_canon,
      avalia_eliminaLista]
    simp only [avalia_igualdadesEm]
  have h0 := (hsem (fun _ => false)).2 ⟨fun _ => false, fun _ _ => rfl, fun _ => rfl⟩
  have h1 := avalia_update_sem_folha (X ⟨m, hm⟩) _ hT (fun _ => false) true
  rw [h0] at h1
  obtain ⟨y, hy, hyeq⟩ := (hsem _).1 h1
  have hx1 : y (X ⟨m, hm⟩) = true := by
    rw [hy _ hxp, Function.update_self]
  have hy1 : y (Y ⟨m, hm⟩) = false := by
    rw [hy _ (hyp ⟨m, hm⟩), Function.update_of_ne (hXY ⟨m, hm⟩ ⟨m, hm⟩).symm]
  have h3 := hyeq ⟨m, hm⟩
  rw [hx1, hy1] at h3
  exact absurd h3 (by decide)

theorem ocorre_letras_X (X Y : Fin k → Fin n) (hX : Function.Injective X)
    (hXY : ∀ i i', X i ≠ Y i') :
    Ocorre ((List.finRange k).map X) (canon (dagFormula (igualdadesEm X Y))) := by
  apply ocorre_de_indices
  intro m hm
  have hmk : m < k := by simpa using hm
  have he : ((List.finRange k).map X)[m] = X ⟨m, hmk⟩ := by simp
  rw [he]
  exact temFolha_prefixo X Y hX hXY m hmk

/-! ## 5. A parede na variante interna -/

/-- ★ Eliminando as x, a tabela da variante internamente canônica guarda pelo menos 2ᵏ nomes. -/
theorem a_variante_interna_guarda_dois_a_k_nomes (X Y : Fin k → Fin n)
    (hX : Function.Injective X) (hY : Function.Injective Y) (hXY : ∀ i i', X i ≠ Y i') :
    2 ^ k ≤ (iteraSuporteCompactadoInterno ((List.finRange k).map X)
      (inicialSuporteCanonico (igualdadesEm X Y))).estado.tabela.length := by
  have hv0 : ValidaID ([] : List (No n)) := by
    intro i no h
    simp at h
  have hF0 := internoDAGCanonica_forma (dagFormula (igualdadesEm X Y)) [] hv0 List.nodup_nil
  have hN0 := internoDAGCanonica_nodup (dagFormula (igualdadesEm X Y)) [] List.nodup_nil
  obtain ⟨r', -, hF⟩ := itera_interno_forma ((List.finRange k).map X)
    (inicialSuporteCanonico (igualdadesEm X Y)) (canon (dagFormula (igualdadesEm X Y)))
    (internoDAGCanonica (dagFormula (igualdadesEm X Y)) []).2 rfl hF0 hN0
    (ocorre_letras_X X Y hX hXY)
  have hle := tabela_le_de_forma
    (iteraSuporteCompactadoInterno ((List.finRange k).map X)
      (inicialSuporteCanonico (igualdadesEm X Y))).estado.tabela
    (iteraSuporteCompactadoInterno ((List.finRange k).map X)
      (inicialSuporteCanonico (igualdadesEm X Y))).valida hF
  rw [AsIgualdadesNaEliminacaoCanonica.eliminaListaCanonica_de_canon,
    eliminaLista_eq_elimTodas] at hle
  exact le_trans (dois_a_k_subDags X Y hX hY hXY) hle

end Geral

/-! ## 6. Na ordem natural do decisor -/

/-- A condição dos prefixos de `TGLExt.CotaRealDaEliminacao`, escrita para a variante interna. -/
def CotaPolinomialDasTabelasNosPrefixosInterna : Prop :=
  ∃ p : Polynomial ℕ, ∀ (f : FormulaCrua) (k : ℕ), k ≤ nomesDaFita f →
    (iteraSuporteCompactadoInterno ((List.finRange (nomesDaFita f)).take k)
      (inicialSuporteCanonico (paraCNF f))).estado.tabela.length ≤
      p.eval (codificaSoFormula f).length

/-- ★ Na família `igualdadesSeparadas k`, o prefixo k da ordem natural já dá 2ᵏ nomes na variante
interna. -/
theorem a_variante_interna_na_ordem_natural_guarda_dois_a_k_nomes (k : ℕ) :
    2 ^ k ≤ (iteraSuporteCompactadoInterno
      ((List.finRange (nomesDaFita (igualdadesSeparadas k))).take k)
      (inicialSuporteCanonico (paraCNF (igualdadesSeparadas k)))).estado.tabela.length := by
  rw [prefixo_do_decisor, paraCNF_igualdadesSeparadas]
  exact a_variante_interna_guarda_dois_a_k_nomes (XSep k) (YSep k)
    (XSep_inj k) (YSep_inj k) (XSep_ne_YSep k)

/-- ★ Nenhum polinômio no tamanho da fita limita as tabelas da variante interna nos prefixos da
ordem natural. -/
theorem nao_ha_cota_polinomial_das_tabelas_nos_prefixos_interna :
    ¬ CotaPolinomialDasTabelasNosPrefixosInterna := by
  rintro ⟨q, hq⟩
  let size : Polynomial ℕ := 9 * (Polynomial.X + 1) ^ 2 + 1
  obtain ⟨k, hk⟩ :=
    (TGLExt.BootstrapFamilyRecurrenceArithmetic.polynomial_eventually_le_two_pow
      (q.comp size + 1)).exists
  have upper : q.eval (9 * (k + 1) ^ 2 + 1) + 1 ≤ 2 ^ k := by
    simpa [size, Polynomial.eval_comp] using hk
  have hmono : q.eval (codificaSoFormula (igualdadesSeparadas k)).length ≤
      q.eval (9 * (k + 1) ^ 2 + 1) :=
    GoalPNP.WordBudget.eval_mono q (fita_entrada_separada k)
  have hcota := hq (igualdadesSeparadas k) k (k_le_nomesSeparadas k)
  have hlow := a_variante_interna_na_ordem_natural_guarda_dois_a_k_nomes k
  omega

end TGLExt.AVarianteInternaNaOrdemNatural
