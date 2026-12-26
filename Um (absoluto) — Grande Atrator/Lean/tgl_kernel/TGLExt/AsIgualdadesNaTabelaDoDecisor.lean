import TGLExt.ODAGDaEliminacao

set_option autoImplicit false

/-!
# As igualdades xᵢ ↔ yᵢ guardam 2ᵏ nomes na tabela por IDs do decisor canônico

Parede sobre o decisor canônico e compactado do Kimi (`TGLExt.ODAGDaEliminacao`):
`iteraSuporteCompactado` a partir de `inicialSuporteCanonico`, o estado cuja cota polinomial é a
condição aberta `CotaPolinomialDosEstadosCompactadoCanonico`. `AsIgualdadesNaEliminacaoCanonica`
contou 2ᵏ nomes no DAG por termos; aqui a contagem é feita na tabela por IDs do próprio decisor,
com junção por suporte, restrição memoizada, disjunção canônica (`internoOU`) e compactação
ordenada depois de cada letra.

A fórmula tem k letras x e k letras y, em quaisquer posições distintas de `Fin n`
(`X`, `Y` injetivas, imagens disjuntas), e 2k cláusulas de largura 2: (¬xᵢ ∨ yᵢ) e (xᵢ ∨ ¬yᵢ).
É 2-SAT e satisfazível. A lista eliminada é x₀, x₁, …, xₖ₋₁.

O argumento é semântico e só usa a forma do OU canônico: depois de eliminar x₀ … xⱼ₋₁, para cada
palavra σ dessas letras há na tabela, alcançável da raiz, um ID que denota o resíduo
(yᵢ = σᵢ para i < j) ∧ (xᵢ ↔ yᵢ para i ≥ j). A restrição leva cada nó ao seu restrito
(`restringeAte_estrutura`); as duas faces da eliminação não são constantes e diferem, logo
`internoOU` cria o nó `OU` com as duas como filhos; a compactação guarda tudo o que a raiz
alcança. Resíduos de palavras diferentes denotam funções diferentes, logo IDs diferentes.

* `restringeAte_estrutura`: o nó destino de cada posição é o nó restringido com os destinos
  dos filhos.
* `alc_mapa`: alcance pelos filhos passa por todo mapa que respeita E e OU.
* `compacta_preserva`: a compactação ordenada guarda alcance e leitura de todo ID que uma raiz
  alcança.
* `inv_passo`: um passo do decisor leva o invariante de j letras a j + 1.
* ★ `a_tabela_do_decisor_canonico_guarda_dois_a_k_nomes`:
  `2 ^ k ≤ (iteraSuporteCompactado ((List.finRange k).map X)
    (inicialSuporteCanonico (igualdadesEm X Y))).estado.tabela.length`.

Leitura: a condição aberta pede tabela polinomial no tamanho da fórmula para TODA lista de
letras. Na família das igualdades, com a lista das x, a tabela do decisor tem pelo menos 2ᵏ
entradas, com 2k cláusulas de largura 2. Não é cota inferior para SAT nem para o decisor numa
ordem escolhida: a ordem x₀, y₀, x₁, y₁, … resolve as igualdades. É parede da condição como está
escrita (toda lista). `AFronteira` segue aberta.
-/

namespace TGLExt.AsIgualdadesNaTabelaDoDecisor

open TGLExt TGLExt.TraducaoTuring TGLExt.ODAGDaEliminacao
open IALD.LeitorDaFormula

variable {n : ℕ}

/-! ## 1. Alcance pelos filhos -/

/-- `Alc t i j`: o ID `j` é alcançado a partir de `i` descendo pelos filhos de nós E e OU. -/
inductive Alc (t : List (No n)) : ℕ → ℕ → Prop
  | refl (i : ℕ) : Alc t i i
  | e_esq {i a b j : ℕ} : t[i]? = some (No.e a b) → Alc t a j → Alc t i j
  | e_dir {i a b j : ℕ} : t[i]? = some (No.e a b) → Alc t b j → Alc t i j
  | ou_esq {i a b j : ℕ} : t[i]? = some (No.ou a b) → Alc t a j → Alc t i j
  | ou_dir {i a b j : ℕ} : t[i]? = some (No.ou a b) → Alc t b j → Alc t i j

theorem lt_de_getElem? {t : List (No n)} {i : ℕ} {no : No n} (h : t[i]? = some no) :
    i < t.length := by
  by_contra hc
  rw [List.getElem?_eq_none (by omega)] at h
  cases h

/-- Uma extensão guarda todo alcance. -/
theorem alc_extensao {t u : List (No n)} (he : Extensao t u) {i j : ℕ} (h : Alc t i j) :
    Alc u i j := by
  induction h with
  | refl i => exact Alc.refl i
  | @e_esq i _ _ _ hab _ ih =>
      exact Alc.e_esq ((extensao_getElem? he i (lt_de_getElem? hab)).trans hab) ih
  | @e_dir i _ _ _ hab _ ih =>
      exact Alc.e_dir ((extensao_getElem? he i (lt_de_getElem? hab)).trans hab) ih
  | @ou_esq i _ _ _ hab _ ih =>
      exact Alc.ou_esq ((extensao_getElem? he i (lt_de_getElem? hab)).trans hab) ih
  | @ou_dir i _ _ _ hab _ ih =>
      exact Alc.ou_dir ((extensao_getElem? he i (lt_de_getElem? hab)).trans hab) ih

/-- Todo mapa que respeita E e OU num conjunto fechado leva alcance em alcance. -/
theorem alc_mapa {t u : List (No n)} (ρ : ℕ → ℕ) (S : ℕ → Prop)
    (hE : ∀ i a b, S i → t[i]? = some (No.e a b) →
      S a ∧ S b ∧ u[ρ i]? = some (No.e (ρ a) (ρ b)))
    (hO : ∀ i a b, S i → t[i]? = some (No.ou a b) →
      S a ∧ S b ∧ u[ρ i]? = some (No.ou (ρ a) (ρ b)))
    {i j : ℕ} (h : Alc t i j) : S i → Alc u (ρ i) (ρ j) ∧ S j := by
  induction h with
  | refl _ => exact fun hi => ⟨Alc.refl _, hi⟩
  | @e_esq i a b _ hab _ ih =>
      intro hi
      obtain ⟨ha, -, hu⟩ := hE i a b hi hab
      obtain ⟨h1, h2⟩ := ih ha
      exact ⟨Alc.e_esq hu h1, h2⟩
  | @e_dir i a b _ hab _ ih =>
      intro hi
      obtain ⟨-, hb, hu⟩ := hE i a b hi hab
      obtain ⟨h1, h2⟩ := ih hb
      exact ⟨Alc.e_dir hu h1, h2⟩
  | @ou_esq i a b _ hab _ ih =>
      intro hi
      obtain ⟨ha, -, hu⟩ := hO i a b hi hab
      obtain ⟨h1, h2⟩ := ih ha
      exact ⟨Alc.ou_esq hu h1, h2⟩
  | @ou_dir i a b _ hab _ ih =>
      intro hi
      obtain ⟨-, hb, hu⟩ := hO i a b hi hab
      obtain ⟨h1, h2⟩ := ih hb
      exact ⟨Alc.ou_dir hu h1, h2⟩

/-! ## 2. A forma da restrição memoizada -/

theorem noRestritoCom_estavel (v : Fin n) (b : Bool) (m1 m2 : List ℕ) (no : No n) (k : ℕ)
    (hno : filhosID no k) (hk : k ≤ m1.length) :
    noRestritoCom v b (m1 ++ m2) no = noRestritoCom v b m1 no := by
  cases no with
  | falso => rfl
  | verdadeiro => rfl
  | letra l => rfl
  | e a c =>
      have h : a < k ∧ c < k := hno
      simp only [noRestritoCom, List.getElem?_append_left (show a < m1.length by omega),
        List.getElem?_append_left (show c < m1.length by omega)]
  | ou a c =>
      have h : a < k ∧ c < k := hno
      simp only [noRestritoCom, List.getElem?_append_left (show a < m1.length by omega),
        List.getElem?_append_left (show c < m1.length by omega)]

/-- O destino de cada posição processada é o nó restringido com os destinos dos filhos. -/
theorem restringeAte_estrutura (t : List (No n)) (hv : ValidaID t) (v : Fin n) (b : Bool)
    (base : List (No n)) (hb : ValidaID base) :
    ∀ m : ℕ, m ≤ t.length → ∀ k, k < m →
      (restringeAte t v b base m).tabela[(restringeAte t v b base m).mapa[k]?.getD 0]? =
        some (noRestritoCom v b (restringeAte t v b base m).mapa (t[k]?.getD No.falso)) := by
  have hfil : ∀ k', k' < t.length → filhosID (t[k']?.getD No.falso) k' := by
    intro k' hk'
    rw [List.getElem?_eq_getElem hk']
    exact hv k' _ (List.getElem?_eq_getElem hk')
  intro m
  induction m with
  | zero => intro _ k hk; omega
  | succ m ih =>
      intro hm k hk
      have key : ∀ (s : EstadoRestricao n), s.mapa.length = m → BomEstadoRestricao base s →
          (∀ k, k < m → s.tabela[s.mapa[k]?.getD 0]? =
            some (noRestritoCom v b s.mapa (t[k]?.getD No.falso))) →
          ∀ k, k < m + 1 →
            (passoRestricao t v b m s).tabela[(passoRestricao t v b m s).mapa[k]?.getD 0]? =
              some (noRestritoCom v b (passoRestricao t v b m s).mapa (t[k]?.getD No.falso)) := by
        intro s hml hbom ih' k hk
        simp only [passoRestricao]
        by_cases hkm : k < m
        · rw [List.getElem?_append_left (show k < s.mapa.length by omega)]
          have hmem : s.mapa[k]?.getD 0 < s.tabela.length :=
            hbom.2.2 _ (getD_mapa_mem _ _ (by omega))
          rw [extensao_getElem? (internoNo_extensao _ s.tabela) _ hmem, ih' k hkm,
            noRestritoCom_estavel v b s.mapa _ _ k (hfil k (by omega)) (by omega)]
        · have hk' : k = m := by omega
          rw [hk', List.getElem?_append_right (show s.mapa.length ≤ m by omega), hml, Nat.sub_self]
          simp only [List.getElem?_cons_zero, Option.getD_some]
          rw [internoNo_getElem?,
            noRestritoCom_estavel v b s.mapa _ _ m (hfil m (by omega)) (by omega)]
      rw [show restringeAte t v b base (m + 1) =
        passoRestricao t v b m (restringeAte t v b base m) from rfl]
      exact key _ (restringeAte_mapa_length t v b base m) (restringeAte_bom t hv v b base hb m)
        (ih (by omega)) k hk

/-- A restrição completa leva cada nó E ao nó E dos destinos dos filhos. -/
theorem restringe_e (t : List (No n)) (hv : ValidaID t) (v : Fin n) (b : Bool)
    (base : List (No n)) (hb : ValidaID base) {k p q : ℕ} (hk : t[k]? = some (No.e p q)) :
    (restringeAte t v b base t.length).tabela[(restringeAte t v b base t.length).mapa[k]?.getD 0]? =
      some (No.e ((restringeAte t v b base t.length).mapa[p]?.getD 0)
        ((restringeAte t v b base t.length).mapa[q]?.getD 0)) := by
  have h := restringeAte_estrutura t hv v b base hb t.length le_rfl k (lt_de_getElem? hk)
  rw [hk] at h
  simpa only [Option.getD_some, noRestritoCom] using h

/-- A restrição completa leva cada nó OU ao nó OU dos destinos dos filhos. -/
theorem restringe_ou (t : List (No n)) (hv : ValidaID t) (v : Fin n) (b : Bool)
    (base : List (No n)) (hb : ValidaID base) {k p q : ℕ} (hk : t[k]? = some (No.ou p q)) :
    (restringeAte t v b base t.length).tabela[(restringeAte t v b base t.length).mapa[k]?.getD 0]? =
      some (No.ou ((restringeAte t v b base t.length).mapa[p]?.getD 0)
        ((restringeAte t v b base t.length).mapa[q]?.getD 0)) := by
  have h := restringeAte_estrutura t hv v b base hb t.length le_rfl k (lt_de_getElem? hk)
  rw [hk] at h
  simpa only [Option.getD_some, noRestritoCom] using h

/-- A restrição completa leva alcance em alcance. -/
theorem alc_restringe (t : List (No n)) (hv : ValidaID t) (v : Fin n) (b : Bool)
    (base : List (No n)) (hb : ValidaID base) {i j : ℕ} (h : Alc t i j) :
    Alc (restringeAte t v b base t.length).tabela
      ((restringeAte t v b base t.length).mapa[i]?.getD 0)
      ((restringeAte t v b base t.length).mapa[j]?.getD 0) :=
  (alc_mapa (fun k => (restringeAte t v b base t.length).mapa[k]?.getD 0) (fun _ => True)
    (fun _ _ _ _ hk => ⟨trivial, trivial, restringe_e t hv v b base hb hk⟩)
    (fun _ _ _ _ hk => ⟨trivial, trivial, restringe_ou t hv v b base hb hk⟩) h trivial).1

/-! ## 3. Leitura de um ID, sem combustível -/

/-- `Denota T i g`: com todo combustível suficiente, o ID `i` lê `g`. -/
def Denota (T : List (No n)) (i : ℕ) (g : (Fin n → Bool) → Bool) : Prop :=
  ∀ x f, i < f → avaliaID T x f i = some (g x)

theorem denota_unica {T : List (No n)} {i : ℕ} {g g' : (Fin n → Bool) → Bool}
    (hd : Denota T i g) (hd' : Denota T i g') : g = g' := by
  funext x
  exact Option.some.inj ((hd x (i + 1) (Nat.lt_succ_self i)).symm.trans
    (hd' x (i + 1) (Nat.lt_succ_self i)))

theorem denota_falso {T : List (No n)} {i : ℕ} {g : (Fin n → Bool) → Bool}
    (hd : Denota T i g) (h : T[i]? = some No.falso) (x : Fin n → Bool) : g x = false := by
  have h0 := hd x (i + 1) (Nat.lt_succ_self i)
  have h1 : avaliaID T x (i + 1) i = some false := by simp [avaliaID, h]
  rw [h1] at h0
  exact (Option.some.inj h0).symm

theorem denota_verdadeiro {T : List (No n)} {i : ℕ} {g : (Fin n → Bool) → Bool}
    (hd : Denota T i g) (h : T[i]? = some No.verdadeiro) (x : Fin n → Bool) : g x = true := by
  have h0 := hd x (i + 1) (Nat.lt_succ_self i)
  have h1 : avaliaID T x (i + 1) i = some true := by simp [avaliaID, h]
  rw [h1] at h0
  exact (Option.some.inj h0).symm

theorem denota_extensao {t u : List (No n)} (he : Extensao t u) (hv : ValidaID t) {i : ℕ}
    (hi : i < t.length) {g : (Fin n → Bool) → Bool} (hd : Denota t i g) : Denota u i g :=
  fun x f hf => (avaliaID_extensao he x hv f i hi hf).trans (hd x f hf)

/-- A restrição completa lê o restrito. -/
theorem denota_restringe (t : List (No n)) (hv : ValidaID t) (v : Fin n) (c : Bool)
    (base : List (No n)) (hb : ValidaID base) {i : ℕ} (hi : i < t.length)
    {g : (Fin n → Bool) → Bool} (hd : Denota t i g) :
    Denota (restringeAte t v c base t.length).tabela
      ((restringeAte t v c base t.length).mapa[i]?.getD 0)
      (fun x => g (Function.update x v c)) := by
  intro x f hf
  have hbom := restringeAte_bom t hv v c base hb t.length
  have h1 := avaliaID_estavel (restringeAte t v c base t.length).tabela x hbom.1 f (f + i + 1)
    ((restringeAte t v c base t.length).mapa[i]?.getD 0) hf (by omega)
  have h2 := avaliaID_restringeAte t hv v c base hb t.length le_rfl i x (f + i + 1) hi
    (by omega) (by omega)
  exact h1.trans (h2.trans (hd (Function.update x v c) (f + i + 1) (by omega)))

/-! ## 4. A compactação ordenada guarda o que a raiz alcança -/

/-- O novo ID de um ID vivo na compactação ordenada. -/
def rho (P : EstadoPendente n) (hvP : ValidaID P.tabela) (i : ℕ) : ℕ :=
  indiceNat i (ordenaVivos (coletaDasRaizes P.tabela hvP P.raizes P.hb) P.tabela)

theorem compacta_raizes (P : EstadoPendente n) (hvP : ValidaID P.tabela) :
    (compactaPendenteOrdenado P hvP).raizes = P.raizes.map (rho P hvP) := rfl

theorem compacta_preserva (P : EstadoPendente n) (hvP : ValidaID P.tabela) {root : ℕ}
    (hroot : root ∈ P.raizes) {i : ℕ} (hAlc : Alc P.tabela root i)
    {g : (Fin n → Bool) → Bool} (hD : Denota P.tabela i g) :
    rho P hvP i < (compactaPendenteOrdenado P hvP).tabela.length ∧
      Alc (compactaPendenteOrdenado P hvP).tabela (rho P hvP root) (rho P hvP i) ∧
      Denota (compactaPendenteOrdenado P hvP).tabela (rho P hvP i) g := by
  have hp := coletaDasRaizes_propriedades P.tabela hvP P.raizes P.hb
  have hR := reindexa_compactacaoDosVivos
    (ordenaVivos (coletaDasRaizes P.tabela hvP P.raizes P.hb) P.tabela) P.tabela
  have hrootOrd : root ∈ ordenaVivos (coletaDasRaizes P.tabela hvP P.raizes P.hb) P.tabela :=
    (mem_ordenaVivos _ _ root).mpr ⟨P.hb root hroot, hp.2.2.2 root hroot⟩
  have hmap := alc_mapa (u := (compactaPendenteOrdenado P hvP).tabela) (rho P hvP)
    (fun k => k ∈ ordenaVivos (coletaDasRaizes P.tabela hvP P.raizes P.hb) P.tabela)
    (fun k a b hk hab => by
      have hkM := (mem_ordenaVivos _ _ k).mp hk
      have hc := hp.2.2.1 k (No.e a b) hkM.2 hab
      have hlt : a < k ∧ b < k := hvP k _ hab
      exact ⟨(mem_ordenaVivos _ _ a).mpr ⟨by omega, hc.1⟩,
        (mem_ordenaVivos _ _ b).mpr ⟨by omega, hc.2⟩, hR k hk _ hab⟩)
    (fun k a b hk hab => by
      have hkM := (mem_ordenaVivos _ _ k).mp hk
      have hc := hp.2.2.1 k (No.ou a b) hkM.2 hab
      have hlt : a < k ∧ b < k := hvP k _ hab
      exact ⟨(mem_ordenaVivos _ _ a).mpr ⟨by omega, hc.1⟩,
        (mem_ordenaVivos _ _ b).mpr ⟨by omega, hc.2⟩, hR k hk _ hab⟩)
    hAlc hrootOrd
  have hiM := (mem_ordenaVivos _ _ i).mp hmap.2
  have hvC := compactaPendenteOrdenado_validaID P hvP
  refine ⟨?_, hmap.1, ?_⟩
  · have h := indiceNat_limite i _ hmap.2
    change rho P hvP i < (compactacaoDosVivos _ P.tabela).length
    rw [compactacaoDosVivos_tamanho]
    exact h
  · intro x f hf
    have h1 := avaliaID_estavel (compactaPendenteOrdenado P hvP).tabela x hvC f (f + i + 1)
      (rho P hvP i) hf (by omega)
    have h2 := avaliaID_compactacaoOrdenada hvP hp.2.2.1 x (f + i + 1) i hiM.1 hiM.2 (by omega)
    exact h1.trans (h2.trans (hD x (f + i + 1) (by omega)))

/-! ## 5. As igualdades em posições quaisquer -/

variable {k : ℕ}

/-- As 2k cláusulas (¬xᵢ ∨ yᵢ) e (xᵢ ∨ ¬yᵢ), com xᵢ = `X i` e yᵢ = `Y i`. -/
def igualdadesEm (X Y : Fin k → Fin n) : CNF n :=
  (List.finRange k).flatMap fun i =>
    [[(⟨X i, false⟩ : Literal n), ⟨Y i, true⟩], [(⟨X i, true⟩ : Literal n), ⟨Y i, false⟩]]

theorem avalia_igualdadesEm (X Y : Fin k → Fin n) (z : Fin n → Bool) :
    avalia z (dagFormula (igualdadesEm X Y)) = true ↔ ∀ i, z (X i) = z (Y i) := by
  rw [avalia_dagFormula]
  simp only [passes, List.all_eq_true]
  constructor
  · intro h i
    have h1 := h _ (List.mem_flatMap.2 ⟨i, List.mem_finRange i, by simp⟩ :
      [(⟨X i, false⟩ : Literal n), ⟨Y i, true⟩] ∈ igualdadesEm X Y)
    have h2 := h _ (List.mem_flatMap.2 ⟨i, List.mem_finRange i, by simp⟩ :
      [(⟨X i, true⟩ : Literal n), ⟨Y i, false⟩] ∈ igualdadesEm X Y)
    simp only [satisfeita, List.any_cons, List.any_nil, Literal.vale, Bool.or_false,
      Bool.or_eq_true, beq_iff_eq] at h1 h2
    cases hx : z (X i) <;> cases hy : z (Y i) <;> simp_all
  · intro h C hC
    obtain ⟨i, -, hC⟩ := List.mem_flatMap.1 hC
    simp only [List.mem_cons, List.not_mem_nil, or_false] at hC
    rcases hC with rfl | rfl <;>
      simp only [satisfeita, List.any_cons, List.any_nil, Literal.vale, h i] <;>
      cases z (Y i) <;> rfl

/-- A leitura depois de eliminar x₀ … xⱼ₋₁: as igualdades restantes. -/
def G (X Y : Fin k → Fin n) (j : ℕ) (x : Fin n → Bool) : Bool :=
  decide (∀ i : Fin k, j ≤ i.val → x (X i) = x (Y i))

/-- O resíduo da palavra σ: yᵢ = σᵢ para i < j e as igualdades restantes. -/
def H (X Y : Fin k → Fin n) (j : ℕ) (σ : Fin k → Bool) (x : Fin n → Bool) : Bool :=
  decide ((∀ i : Fin k, i.val < j → x (Y i) = σ i) ∧ (∀ i : Fin k, j ≤ i.val → x (X i) = x (Y i)))

section Letras

variable {X Y : Fin k → Fin n}

theorem G_zero (z : Fin n → Bool) : avalia z (dagFormula (igualdadesEm X Y)) = G X Y 0 z := by
  apply Bool.eq_iff_iff.mpr
  rw [avalia_igualdadesEm]
  simp [G]

theorem H_zero (σ : Fin k → Bool) : H X Y 0 σ = G X Y 0 := by
  funext z
  simp [H, G]

theorem update_X (hX : Function.Injective X) (j : ℕ) (hj : j < k) (c : Bool)
    (x : Fin n → Bool) (i : Fin k) :
    Function.update x (X ⟨j, hj⟩) c (X i) = if i.val = j then c else x (X i) := by
  by_cases h : i.val = j
  · have hi : i = ⟨j, hj⟩ := Fin.ext h
    subst hi
    simp
  · have hne : X i ≠ X ⟨j, hj⟩ := fun he => h (congrArg Fin.val (hX he))
    rw [Function.update_of_ne hne, if_neg h]

theorem update_Y (hXY : ∀ i i', X i ≠ Y i') (j : ℕ) (hj : j < k) (c : Bool)
    (x : Fin n → Bool) (i : Fin k) :
    Function.update x (X ⟨j, hj⟩) c (Y i) = x (Y i) :=
  Function.update_of_ne (hXY _ _).symm _ _

/-- A face c da eliminação de xⱼ. -/
theorem G_face (hX : Function.Injective X) (hXY : ∀ i i', X i ≠ Y i') (j : ℕ) (hj : j < k)
    (c : Bool) (x : Fin n → Bool) :
    G X Y j (Function.update x (X ⟨j, hj⟩) c) =
      decide (c = x (Y ⟨j, hj⟩) ∧ ∀ i : Fin k, j + 1 ≤ i.val → x (X i) = x (Y i)) := by
  unfold G
  apply decide_eq_decide.mpr
  simp only [update_X hX j hj, update_Y hXY j hj]
  constructor
  · intro h
    refine ⟨?_, ?_⟩
    · have h0 := h ⟨j, hj⟩ le_rfl
      rw [if_pos (show (⟨j, hj⟩ : Fin k).val = j from rfl)] at h0
      exact h0
    · intro i hi
      have h0 := h i (by omega)
      have hne : i.val ≠ j := by omega
      rw [if_neg hne] at h0
      exact h0
  · rintro ⟨h1, h2⟩ i hi
    by_cases he : i.val = j
    · have hi' : i = ⟨j, hj⟩ := Fin.ext he
      subst hi'
      rw [if_pos (show (⟨j, hj⟩ : Fin k).val = j from rfl)]
      exact h1
    · rw [if_neg he]
      exact h2 i (by omega)

theorem G_passo (hX : Function.Injective X) (hXY : ∀ i i', X i ≠ Y i') (j : ℕ) (hj : j < k)
    (x : Fin n → Bool) :
    (G X Y j (Function.update x (X ⟨j, hj⟩) false) ||
      G X Y j (Function.update x (X ⟨j, hj⟩) true)) = G X Y (j + 1) x := by
  rw [G_face hX hXY j hj false x, G_face hX hXY j hj true x]
  unfold G
  cases x (Y ⟨j, hj⟩) <;> simp

theorem H_passo (hX : Function.Injective X) (hXY : ∀ i i', X i ≠ Y i') (j : ℕ) (hj : j < k)
    (σ : Fin k → Bool) (x : Fin n → Bool) :
    H X Y j σ (Function.update x (X ⟨j, hj⟩) (σ ⟨j, hj⟩)) = H X Y (j + 1) σ x := by
  unfold H
  apply decide_eq_decide.mpr
  simp only [update_X hX j hj, update_Y hXY j hj]
  constructor
  · rintro ⟨h1, h2⟩
    refine ⟨?_, ?_⟩
    · intro i hi
      by_cases he : i.val = j
      · have hi' : i = ⟨j, hj⟩ := Fin.ext he
        subst hi'
        have h0 := h2 ⟨j, hj⟩ le_rfl
        rw [if_pos (show (⟨j, hj⟩ : Fin k).val = j from rfl)] at h0
        exact h0.symm
      · exact h1 i (by omega)
    · intro i hi
      have h0 := h2 i (by omega)
      have hne : i.val ≠ j := by omega
      rw [if_neg hne] at h0
      exact h0
  · rintro ⟨h1, h2⟩
    refine ⟨fun i hi => h1 i (by omega), ?_⟩
    intro i hi
    by_cases he : i.val = j
    · have hi' : i = ⟨j, hj⟩ := Fin.ext he
      subst hi'
      rw [if_pos (show (⟨j, hj⟩ : Fin k).val = j from rfl)]
      exact (h1 ⟨j, hj⟩ (Nat.lt_succ_self j)).symm
    · rw [if_neg he]
      exact h2 i (by omega)

/-- Com todas as letras x eliminadas, o resíduo é a palavra σ nas y. -/
theorem H_tudo (σ : Fin k → Bool) (x : Fin n → Bool) :
    H X Y k σ x = decide (∀ i : Fin k, x (Y i) = σ i) := by
  unfold H
  apply decide_eq_decide.mpr
  constructor
  · rintro ⟨h1, -⟩ i
    exact h1 i i.isLt
  · intro h
    exact ⟨fun i _ => h i, fun i hi => absurd i.isLt (by omega)⟩

theorem H_injetiva (hY : Function.Injective Y) {σ σ' : Fin k → Bool}
    (h : H X Y k σ = H X Y k σ') : σ = σ' := by
  let x : Fin n → Bool := fun w => decide (∃ i, Y i = w ∧ σ i = true)
  have hx : ∀ i, x (Y i) = σ i := by
    intro i
    by_cases hs : σ i = true
    · simp only [x, hs, decide_eq_true_eq]
      exact ⟨i, rfl, hs⟩
    · have hf : σ i = false := by simpa using hs
      rw [hf]
      simp only [x, decide_eq_false_iff_not, not_exists, not_and]
      intro i' hi' hs'
      rw [hY hi'] at hs'
      exact hs hs'
  have h1 : H X Y k σ x = true := by
    rw [H_tudo]
    simpa using hx
  rw [h, H_tudo] at h1
  have h2 : ∀ i, x (Y i) = σ' i := by simpa using h1
  funext i
  rw [← hx i, h2 i]

/-- Valores de G nas palavras constantes, usados para ver que as faces não são constantes. -/
theorem G_tudo_falso (j : ℕ) : G X Y j (fun _ => false) = true := by
  simp [G]

end Letras

/-! ## 6. O invariante e o passo do decisor -/

/-- Eliminação canônica sem o argumento de prova (mesma definição). -/
def elimSem (t : List (No n)) (v : Fin n) (i : ℕ) : List (No n) × ℕ :=
  internoOU ((restringeAte t v false t t.length).mapa[i]?.getD 0)
    ((restringeAte t v true (restringeAte t v false t t.length).tabela t.length).mapa[i]?.getD 0)
    (restringeAte t v true (restringeAte t v false t t.length).tabela t.length).tabela

theorem passo_tabela (t : List (No n)) (rs : List ℕ) (hb : ∀ i ∈ rs, i < t.length)
    (hv : ValidaID t) (v : Fin n) :
    (passoVariavelCanonico ⟨t, rs, hb⟩ hv v).tabela =
      (elimSem (juntaIDsCanonica t (dentroComSuporte (suporteTabela t v) rs)).1 v
        (juntaIDsCanonica t (dentroComSuporte (suporteTabela t v) rs)).2).1 := rfl

theorem passo_raizes (t : List (No n)) (rs : List ℕ) (hb : ∀ i ∈ rs, i < t.length)
    (hv : ValidaID t) (v : Fin n) :
    (passoVariavelCanonico ⟨t, rs, hb⟩ hv v).raizes =
      foraComSuporte (suporteTabela t v) rs ++
        [(elimSem (juntaIDsCanonica t (dentroComSuporte (suporteTabela t v) rs)).1 v
          (juntaIDsCanonica t (dentroComSuporte (suporteTabela t v) rs)).2).2] := rfl

/-- Depois de j letras: uma só raiz, que lê as igualdades restantes, e para cada palavra das j
letras um ID alcançável da raiz que lê o seu resíduo. -/
def Inv (X Y : Fin k → Fin n) (j : ℕ) (s : EstadoValido n) : Prop :=
  ∃ r, s.estado.raizes = [r] ∧ r < s.estado.tabela.length ∧
    Denota s.estado.tabela r (G X Y j) ∧
    ∀ σ : Fin k → Bool, ∃ i, i < s.estado.tabela.length ∧ Alc s.estado.tabela r i ∧
      Denota s.estado.tabela i (H X Y j σ)

theorem inv_inicial (X Y : Fin k → Fin n) :
    Inv X Y 0 (inicialSuporteCanonico (igualdadesEm X Y)) := by
  have hv0 : ValidaID ([] : List (No n)) := by intro i no h; simp at h
  have hp := internoDAGCanonica_propriedades (dagFormula (igualdadesEm X Y)) [] hv0
  have hD : Denota (internoDAGCanonica (dagFormula (igualdadesEm X Y)) []).1
      (internoDAGCanonica (dagFormula (igualdadesEm X Y)) []).2 (G X Y 0) := by
    intro x f hf
    have h1 := avaliaID_estavel (internoDAGCanonica (dagFormula (igualdadesEm X Y)) []).1 x hp.1 f
      (f + (internoDAGCanonica (dagFormula (igualdadesEm X Y)) []).1.length)
      (internoDAGCanonica (dagFormula (igualdadesEm X Y)) []).2 hf (by omega)
    have h2 := avaliaID_internoDAGCanonica (dagFormula (igualdadesEm X Y)) x []
      (f + (internoDAGCanonica (dagFormula (igualdadesEm X Y)) []).1.length) hv0 (by omega)
    rw [h1, h2, G_zero]
  refine ⟨(internoDAGCanonica (dagFormula (igualdadesEm X Y)) []).2, rfl, hp.2.2, hD, ?_⟩
  intro σ
  refine ⟨_, hp.2.2, Alc.refl _, ?_⟩
  rw [H_zero]
  exact hD

theorem inv_passo {X Y : Fin k → Fin n} (hX : Function.Injective X)
    (hXY : ∀ i i', X i ≠ Y i') (j : ℕ) (hj : j < k) (s : EstadoValido n)
    (hI : Inv X Y j s) : Inv X Y (j + 1) (passoValidoCompactado s (X ⟨j, hj⟩)) := by
  rcases s with ⟨⟨t, rs, hb⟩, hv⟩
  obtain ⟨r, hr, hrl, hG, hres⟩ := hI
  dsimp only at hr hrl hG hres
  subst hr
  -- as palavras de teste
  let x0 : Fin n → Bool := fun _ => false
  let x1 : Fin n → Bool := fun _ => true
  have hface : ∀ c x, G X Y j (Function.update x (X ⟨j, hj⟩) c) =
      decide (c = x (Y ⟨j, hj⟩) ∧ ∀ i : Fin k, j + 1 ≤ i.val → x (X i) = x (Y i)) :=
    G_face hX hXY j hj
  have fF0 : G X Y j (Function.update x0 (X ⟨j, hj⟩) false) = true := by
    rw [hface]; simp [x0]
  have fT0 : G X Y j (Function.update x0 (X ⟨j, hj⟩) true) = false := by
    rw [hface]; simp [x0]
  have fF1 : G X Y j (Function.update x1 (X ⟨j, hj⟩) false) = false := by
    rw [hface]; simp [x1]
  have fT1 : G X Y j (Function.update x1 (X ⟨j, hj⟩) true) = true := by
    rw [hface]; simp [x1]
  have g0 : G X Y j x0 = true := G_tudo_falso j
  -- 1. a raiz usa a letra
  have hu : usaVariavel t (X ⟨j, hj⟩) r = true := by
    by_contra hc
    have hc' : usaVariavel t (X ⟨j, hj⟩) r = false := by simpa using hc
    have h1 := avaliaID_usaVariavel_false t hv (X ⟨j, hj⟩) r hrl hc' x0 true (r + 1)
      (Nat.lt_succ_self r)
    rw [hG _ (r + 1) (by omega), hG _ (r + 1) (by omega), fT0, g0] at h1
    cases h1
  have hb' : ∀ i ∈ [r], i < t.length := hb
  have hdentro : dentroComSuporte (suporteTabela t (X ⟨j, hj⟩)) [r] = [r] := by
    rw [dentroComSuporte_e t hv _ [r] hb']
    simp [dentroDaVariavel, hu]
  have hfora : foraComSuporte (suporteTabela t (X ⟨j, hj⟩)) [r] = [] := by
    rw [foraComSuporte_e t hv _ [r] hb']
    simp [foraDaVariavel, hu]
  -- 2. a junção de um só fator devolve o próprio fator
  have hrF : t[r]? ≠ some No.falso := fun h =>
    absurd (g0.symm.trans (denota_falso hG h x0)) (by decide)
  have hrV : t[r]? ≠ some No.verdadeiro := fun h =>
    absurd (fT0.symm.trans (denota_verdadeiro hG h (Function.update x0 (X ⟨j, hj⟩) true)))
      (by decide)
  obtain ⟨T1, w, hT1⟩ : ∃ T1 w, internoNo (No.verdadeiro (n := n)) t = (T1, w) := ⟨_, _, rfl⟩
  have hext1 : Extensao t T1 := by
    have := internoNo_extensao (No.verdadeiro (n := n)) t
    rw [hT1] at this
    exact this
  have hv1 : ValidaID T1 := by
    have := internoNo_validaID (No.verdadeiro (n := n)) t hv trivial
    rw [hT1] at this
    exact this
  have hw : T1[w]? = some No.verdadeiro := by
    have := internoNo_getElem? (No.verdadeiro (n := n)) t
    rw [hT1] at this
    exact this
  have htr : T1[r]? = t[r]? := extensao_getElem? hext1 r hrl
  have hJ : juntaIDsCanonica t [r] = (T1, r) := by
    show internoE r (internoNo No.verdadeiro t).2 (internoNo No.verdadeiro t).1 = (T1, r)
    rw [hT1]
    dsimp only
    have h1 : T1[r]? ≠ some No.falso := by rw [htr]; exact hrF
    have h2 : T1[r]? ≠ some No.verdadeiro := by rw [htr]; exact hrV
    simp [internoE, h1, h2, hw]
  have hrl1 : r < T1.length := lt_of_lt_of_le hrl (extensao_length hext1)
  have hG1 : Denota T1 r (G X Y j) := denota_extensao hext1 hv hrl hG
  -- 3. as duas restrições
  have hbomA := restringeAte_bom T1 hv1 (X ⟨j, hj⟩) false T1 hv1 T1.length
  have hbomB := restringeAte_bom T1 hv1 (X ⟨j, hj⟩) true
    (restringeAte T1 (X ⟨j, hj⟩) false T1 T1.length).tabela hbomA.1 T1.length
  have hmlA := restringeAte_mapa_length T1 (X ⟨j, hj⟩) false T1 T1.length
  have hmlB := restringeAte_mapa_length T1 (X ⟨j, hj⟩) true
    (restringeAte T1 (X ⟨j, hj⟩) false T1 T1.length).tabela T1.length
  have hρA : ∀ i, i < T1.length →
      (restringeAte T1 (X ⟨j, hj⟩) false T1 T1.length).mapa[i]?.getD 0 <
        (restringeAte T1 (X ⟨j, hj⟩) false T1 T1.length).tabela.length :=
    fun i hi => hbomA.2.2 _ (getD_mapa_mem _ _ (by omega))
  have hρB : ∀ i, i < T1.length →
      (restringeAte T1 (X ⟨j, hj⟩) true
        (restringeAte T1 (X ⟨j, hj⟩) false T1 T1.length).tabela T1.length).mapa[i]?.getD 0 <
        (restringeAte T1 (X ⟨j, hj⟩) true
          (restringeAte T1 (X ⟨j, hj⟩) false T1 T1.length).tabela T1.length).tabela.length :=
    fun i hi => hbomB.2.2 _ (getD_mapa_mem _ _ (by omega))
  -- nomes curtos
  obtain ⟨TA, mA, hA⟩ : ∃ TA mA,
      restringeAte T1 (X ⟨j, hj⟩) false T1 T1.length = ⟨TA, mA⟩ := ⟨_, _, rfl⟩
  obtain ⟨TB, mB, hB⟩ : ∃ TB mB,
      restringeAte T1 (X ⟨j, hj⟩) true TA T1.length = ⟨TB, mB⟩ := ⟨_, _, rfl⟩
  have hBA : restringeAte T1 (X ⟨j, hj⟩) true
      (restringeAte T1 (X ⟨j, hj⟩) false T1 T1.length).tabela T1.length = ⟨TB, mB⟩ := by
    rw [hA]; exact hB
  rw [hA] at hbomA hmlA hρA
  rw [hBA] at hbomB hmlB hρB
  dsimp only at hbomA hmlA hρA hbomB hmlB hρB
  have hvA : ValidaID TA := hbomA.1
  have hvB : ValidaID TB := hbomB.1
  have hextA : Extensao T1 TA := hbomA.2.1
  have hextB : Extensao TA TB := by
    have h := hbomB.2.1
    rw [hA] at h
    exact h
  have alcA : ∀ i i', Alc T1 i i' → Alc TA (mA[i]?.getD 0) (mA[i']?.getD 0) := by
    intro i i' h
    have := alc_restringe T1 hv1 (X ⟨j, hj⟩) false T1 hv1 h
    rw [hA] at this
    exact this
  have alcB : ∀ i i', Alc T1 i i' → Alc TB (mB[i]?.getD 0) (mB[i']?.getD 0) := by
    intro i i' h
    have := alc_restringe T1 hv1 (X ⟨j, hj⟩) true TA hvA h
    rw [hB] at this
    exact this
  have denA : ∀ i, i < T1.length → ∀ g, Denota T1 i g →
      Denota TA (mA[i]?.getD 0) (fun x => g (Function.update x (X ⟨j, hj⟩) false)) := by
    intro i hi g hd
    have := denota_restringe T1 hv1 (X ⟨j, hj⟩) false T1 hv1 hi hd
    rw [hA] at this
    exact this
  have denB : ∀ i, i < T1.length → ∀ g, Denota T1 i g →
      Denota TB (mB[i]?.getD 0) (fun x => g (Function.update x (X ⟨j, hj⟩) true)) := by
    intro i hi g hd
    have := denota_restringe T1 hv1 (X ⟨j, hj⟩) true TA hvA hi hd
    rw [hB] at this
    exact this
  -- 4. as faces e o OU canônico
  have ha : mA[r]?.getD 0 < TB.length :=
    lt_of_lt_of_le (hρA r hrl1) (extensao_length hextB)
  have hbB : mB[r]?.getD 0 < TB.length := hρB r hrl1
  have dA : Denota TB (mA[r]?.getD 0) (fun x => G X Y j (Function.update x (X ⟨j, hj⟩) false)) :=
    denota_extensao hextB hvA (hρA r hrl1) (denA r hrl1 _ hG1)
  have dB : Denota TB (mB[r]?.getD 0) (fun x => G X Y j (Function.update x (X ⟨j, hj⟩) true)) :=
    denB r hrl1 _ hG1
  have haF : TB[mA[r]?.getD 0]? ≠ some No.falso := fun h =>
    absurd (fF0.symm.trans (denota_falso dA h x0)) (by decide)
  have haV : TB[mA[r]?.getD 0]? ≠ some No.verdadeiro := fun h =>
    absurd (fF1.symm.trans (denota_verdadeiro dA h x1)) (by decide)
  have hbF : TB[mB[r]?.getD 0]? ≠ some No.falso := fun h =>
    absurd (fT1.symm.trans (denota_falso dB h x1)) (by decide)
  have hbV : TB[mB[r]?.getD 0]? ≠ some No.verdadeiro := fun h =>
    absurd (fT0.symm.trans (denota_verdadeiro dB h x0)) (by decide)
  have hab : mA[r]?.getD 0 ≠ mB[r]?.getD 0 := by
    intro h
    rw [h] at dA
    exact absurd (fF0.symm.trans ((congrFun (denota_unica dA dB) x0).trans fT0)) (by decide)
  have hOU : internoOU (mA[r]?.getD 0) (mB[r]?.getD 0) TB =
      internoNo (No.ou (mA[r]?.getD 0) (mB[r]?.getD 0)) TB := by
    simp [internoOU, haF, haV, hbF, hbV, hab]
  obtain ⟨E, e, hEe⟩ : ∃ E e,
      internoNo (No.ou (mA[r]?.getD 0) (mB[r]?.getD 0)) TB = (E, e) := ⟨_, _, rfl⟩
  have hextE : Extensao TB E := by
    have := internoNo_extensao (No.ou (mA[r]?.getD 0) (mB[r]?.getD 0)) TB
    rw [hEe] at this; exact this
  have hvE : ValidaID E := by
    have := internoNo_validaID (No.ou (mA[r]?.getD 0) (mB[r]?.getD 0)) TB hvB ⟨ha, hbB⟩
    rw [hEe] at this; exact this
  have hEnode : E[e]? = some (No.ou (mA[r]?.getD 0) (mB[r]?.getD 0)) := by
    have := internoNo_getElem? (No.ou (mA[r]?.getD 0) (mB[r]?.getD 0)) TB
    rw [hEe] at this; exact this
  have hel : e < E.length := lt_de_getElem? hEnode
  have hDe : Denota E e (G X Y (j + 1)) := by
    intro x f hf
    have hlenE : TB.length ≤ E.length := extensao_length hextE
    have h1 := avaliaID_estavel E x hvE f (f + E.length) e hf (by omega)
    have h2 := avaliaID_internoOU TB hvB (mA[r]?.getD 0) (mB[r]?.getD 0) ha hbB x (f + E.length)
      (by omega) (by omega) (by rw [hOU, hEe]; dsimp only; omega)
    rw [hOU, hEe] at h2
    dsimp only at h2
    rw [h1, h2, dA x (f + E.length) (by omega), dB x (f + E.length) (by omega)]
    show some (G X Y j (Function.update x (X ⟨j, hj⟩) false) ||
      G X Y j (Function.update x (X ⟨j, hj⟩) true)) = some (G X Y (j + 1) x)
    rw [G_passo hX hXY j hj x]
  -- 5. o passo antes da compactação
  have hPt : (passoVariavelCanonico ⟨t, [r], hb⟩ hv (X ⟨j, hj⟩)).tabela = E := by
    rw [passo_tabela, hdentro, hJ]
    show (internoOU ((restringeAte T1 (X ⟨j, hj⟩) false T1 T1.length).mapa[r]?.getD 0)
      ((restringeAte T1 (X ⟨j, hj⟩) true (restringeAte T1 (X ⟨j, hj⟩) false T1 T1.length).tabela
        T1.length).mapa[r]?.getD 0)
      (restringeAte T1 (X ⟨j, hj⟩) true (restringeAte T1 (X ⟨j, hj⟩) false T1 T1.length).tabela
        T1.length).tabela).1 = E
    rw [hBA, hA]
    dsimp only
    simp only [hOU, hEe]
  have hPr : (passoVariavelCanonico ⟨t, [r], hb⟩ hv (X ⟨j, hj⟩)).raizes = [e] := by
    rw [passo_raizes, hdentro, hJ, hfora]
    show [] ++ [(internoOU ((restringeAte T1 (X ⟨j, hj⟩) false T1 T1.length).mapa[r]?.getD 0)
      ((restringeAte T1 (X ⟨j, hj⟩) true (restringeAte T1 (X ⟨j, hj⟩) false T1 T1.length).tabela
        T1.length).mapa[r]?.getD 0)
      (restringeAte T1 (X ⟨j, hj⟩) true (restringeAte T1 (X ⟨j, hj⟩) false T1 T1.length).tabela
        T1.length).tabela).2] = [e]
    rw [hBA, hA]
    dsimp only
    simp only [hOU, hEe, List.nil_append]
  -- 6. os resíduos em E
  have hresE : ∀ σ : Fin k → Bool, ∃ i, Alc E e i ∧ Denota E i (H X Y (j + 1) σ) := by
    intro σ
    obtain ⟨i0, hi0, hAlc0, hD0⟩ := hres σ
    have hAlc1 : Alc T1 r i0 := alc_extensao hext1 hAlc0
    have hi01 : i0 < T1.length := lt_of_lt_of_le hi0 (extensao_length hext1)
    have hD1 : Denota T1 i0 (H X Y j σ) := denota_extensao hext1 hv hi0 hD0
    have hHpasso := H_passo (Y := Y) hX hXY j hj σ
    cases hσ : σ ⟨j, hj⟩ with
    | false =>
        refine ⟨mA[i0]?.getD 0, ?_, ?_⟩
        · exact Alc.ou_esq hEnode (alc_extensao hextE (alc_extensao hextB (alcA r i0 hAlc1)))
        · have hd := denota_extensao hextE hvB
            (lt_of_lt_of_le (hρA i0 hi01) (extensao_length hextB))
            (denota_extensao hextB hvA (hρA i0 hi01) (denA i0 hi01 _ hD1))
          have hfun : (fun x => H X Y j σ (Function.update x (X ⟨j, hj⟩) false)) =
              H X Y (j + 1) σ := by
            funext x; rw [← hHpasso x, hσ]
          rw [hfun] at hd
          exact hd
    | true =>
        refine ⟨mB[i0]?.getD 0, ?_, ?_⟩
        · exact Alc.ou_dir hEnode (alc_extensao hextE (alcB r i0 hAlc1))
        · have hd := denota_extensao hextE hvB (hρB i0 hi01) (denB i0 hi01 _ hD1)
          have hfun : (fun x => H X Y j σ (Function.update x (X ⟨j, hj⟩) true)) =
              H X Y (j + 1) σ := by
            funext x; rw [← hHpasso x, hσ]
          rw [hfun] at hd
          exact hd
  -- 7. a compactação
  have hvP := passoVariavelCanonico_validaID ⟨t, [r], hb⟩ hv (X ⟨j, hj⟩)
  have hroot : e ∈ (passoVariavelCanonico ⟨t, [r], hb⟩ hv (X ⟨j, hj⟩)).raizes := by
    rw [hPr]; simp
  have hDeP : Denota (passoVariavelCanonico ⟨t, [r], hb⟩ hv (X ⟨j, hj⟩)).tabela e
      (G X Y (j + 1)) := by
    rw [hPt]; exact hDe
  have hc0 := compacta_preserva _ hvP hroot (Alc.refl e) hDeP
  refine ⟨rho _ hvP e, ?_, hc0.1, hc0.2.2, ?_⟩
  · show (compactaPendenteOrdenado (passoVariavelCanonico ⟨t, [r], hb⟩ hv (X ⟨j, hj⟩)) hvP).raizes =
      [rho _ hvP e]
    simp only [compacta_raizes, hPr, List.map_cons, List.map_nil]
  · intro σ
    obtain ⟨i, hAlc, hD⟩ := hresE σ
    have hAlcP : Alc (passoVariavelCanonico ⟨t, [r], hb⟩ hv (X ⟨j, hj⟩)).tabela e i := by
      rw [hPt]; exact hAlc
    have hDP : Denota (passoVariavelCanonico ⟨t, [r], hb⟩ hv (X ⟨j, hj⟩)).tabela i
        (H X Y (j + 1) σ) := by
      rw [hPt]; exact hD
    have hc := compacta_preserva _ hvP hroot hAlcP hDP
    exact ⟨rho _ hvP i, hc.1, hc.2.1, hc.2.2⟩

/-- A iteração leva o invariante de j letras a k letras. -/
theorem inv_itera {X Y : Fin k → Fin n} (hX : Function.Injective X)
    (hXY : ∀ i i', X i ≠ Y i') :
    ∀ (m j : ℕ) (s : EstadoValido n), j + m = k → Inv X Y j s →
      Inv X Y k (iteraSuporteCompactado (((List.finRange k).drop j).map X) s)
  | 0, j, s, h, hI => by
      have hjk : j = k := by omega
      have hnil : (List.finRange k).drop j = [] := List.drop_eq_nil_of_le (by simp; omega)
      rw [hnil, List.map_nil]
      rw [hjk] at hI
      exact hI
  | m + 1, j, s, h, hI => by
      have hj : j < k := by omega
      have hdrop : (List.finRange k).drop j = ⟨j, hj⟩ :: (List.finRange k).drop (j + 1) := by
        rw [List.drop_eq_getElem_cons (by simp; omega)]
        simp
      rw [hdrop, List.map_cons]
      exact inv_itera hX hXY m (j + 1) _ (by omega) (inv_passo hX hXY j hj s hI)

/-! ## 7. A contagem -/

/-- ★ Nas igualdades xᵢ ↔ yᵢ, o decisor canônico e compactado, eliminando x₀, …, xₖ₋₁,
termina com pelo menos 2ᵏ nomes na tabela. -/
theorem a_tabela_do_decisor_canonico_guarda_dois_a_k_nomes (X Y : Fin k → Fin n)
    (hX : Function.Injective X) (hY : Function.Injective Y) (hXY : ∀ i i', X i ≠ Y i') :
    2 ^ k ≤ (iteraSuporteCompactado ((List.finRange k).map X)
      (inicialSuporteCanonico (igualdadesEm X Y))).estado.tabela.length := by
  have hI := inv_itera hX hXY k 0 _ (by omega) (inv_inicial X Y)
  rw [List.drop_zero] at hI
  obtain ⟨r, -, -, -, hres⟩ := hI
  choose idx hidx using hres
  have hinj : Function.Injective (fun σ : Fin k → Bool =>
      (⟨idx σ, (hidx σ).1⟩ : Fin (iteraSuporteCompactado ((List.finRange k).map X)
        (inicialSuporteCanonico (igualdadesEm X Y))).estado.tabela.length)) := by
    intro σ σ' h
    have h' : idx σ = idx σ' := congrArg Fin.val h
    have hd := (hidx σ).2.2
    have hd' := (hidx σ').2.2
    rw [h'] at hd
    exact H_injetiva hY (denota_unica hd hd')
  have hcard := Fintype.card_le_of_injective _ hinj
  simpa [Fintype.card_fun, Fintype.card_bool, Fintype.card_fin] using hcard

end TGLExt.AsIgualdadesNaTabelaDoDecisor
