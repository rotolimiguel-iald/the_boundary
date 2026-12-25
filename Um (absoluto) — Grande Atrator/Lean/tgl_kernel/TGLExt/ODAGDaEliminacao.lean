import TGLExt.LeitorDaFormula
import TGLExt.ATetelestaiNaTM2
import TGLExt.OQueSeparaDaFronteira
import Std.Data.HashMap

set_option autoImplicit false

/-!
# DAG da eliminação sem distribuir os ramos

Um circuito booleano guarda `E` e `OU` sem transformar a disjunção dos ramos num produto de
cláusulas. A restrição substitui uma letra; a eliminação forma a disjunção das duas fibras.
A correção é provada na avaliação. Não há aqui ainda hash-consing, relógio de fita ou cota de
nós; estes ficam para a ponte da implementação canônica medida em `medir_bdd_canonico.py`.
-/

namespace TGLExt.ODAGDaEliminacao

open TGLExt TGLExt.TraducaoTuring
open IALD.LeitorDaFormula

variable {n : ℕ}

/-- Igualdade computável das letras para a canonicalização estrutural. -/
local instance : DecidableEq (Literal n) := fun a b => by
  rcases a with ⟨i, s⟩
  rcases b with ⟨j, t⟩
  exact decidable_of_iff (i = j ∧ s = t) (by simp)

/-- Igualdade booleana computável das letras, adequada ao mapa hash. -/
local instance : BEq (Literal n) := ⟨fun a b => decide (a = b)⟩

local instance : ReflBEq (Literal n) where
  rfl := by intro a; simp [BEq.beq]

local instance : LawfulBEq (Literal n) where
  eq_of_beq := by
    intro a b h
    exact of_decide_eq_true h

/-- Hash estrutural da letra por coordenada e sinal. -/
local instance : Hashable (Literal n) where
  hash l := hash (l.var.val, l.pos)

local instance : LawfulHashable (Literal n) where
  hash_eq := by
    intro a b h
    have hab : a = b := of_decide_eq_true h
    subst b
    rfl

/-- Circuito booleano com as letras da fórmula, sem expansão para CNF. -/
inductive Dag (n : ℕ) where
  | falso
  | verdadeiro
  | letra (l : Literal n)
  | e (a b : Dag n)
  | ou (a b : Dag n)
  deriving DecidableEq

/-- Avaliação do circuito numa palavra. -/
def avalia (x : Fin n → Bool) : Dag n → Bool
  | .falso => false
  | .verdadeiro => true
  | .letra l => l.vale x
  | .e a b => avalia x a && avalia x b
  | .ou a b => avalia x a || avalia x b

/-- Uma cláusula vira uma disjunção, sem produto. -/
def dagClausula : Clausula n → Dag n
  | [] => .falso
  | l :: c => .ou (.letra l) (dagClausula c)

/-- Uma fórmula vira uma conjunção, sem eliminação ou expansão. -/
def dagFormula : CNF n → Dag n
  | [] => .verdadeiro
  | c :: f => .e (dagClausula c) (dagFormula f)

/-- A cláusula e seu circuito têm a mesma leitura. -/
theorem avalia_dagClausula (x : Fin n → Bool) (c : Clausula n) :
    avalia x (dagClausula c) = satisfeita c x := by
  induction c with
  | nil => rfl
  | cons l c ih => simp [dagClausula, avalia, satisfeita, ih]

/-- A fórmula e seu circuito têm a mesma leitura. -/
theorem avalia_dagFormula (x : Fin n → Bool) (f : CNF n) :
    avalia x (dagFormula f) = passes f x := by
  induction f with
  | nil => rfl
  | cons c f ih => simp [dagFormula, avalia, passes, avalia_dagClausula, ih]

/-- O circuito lê exatamente a satisfazibilidade da fórmula. -/
theorem dagFormula_sat (f : CNF n) :
    (∃ x : Fin n → Bool, avalia x (dagFormula f) = true) ↔ SAT f := by
  rw [IALD.LeitorDaFormula.sat_iff]
  simp only [avalia_dagFormula]

/-- Restringir uma letra dentro do circuito, sem reconstruir a fórmula. -/
def restringe (i : Fin n) (b : Bool) : Dag n → Dag n
  | .falso => .falso
  | .verdadeiro => .verdadeiro
  | .letra l => if l.var = i then (if b = l.pos then .verdadeiro else .falso) else .letra l
  | .e a c => .e (restringe i b a) (restringe i b c)
  | .ou a c => .ou (restringe i b a) (restringe i b c)

/-- A restrição do circuito é a atualização da palavra. -/
theorem avalia_restringe (x : Fin n → Bool) (i : Fin n) (b : Bool) (d : Dag n) :
    avalia x (restringe i b d) = avalia (Function.update x i b) d := by
  induction d with
  | falso => rfl
  | verdadeiro => rfl
  | letra l =>
      by_cases hi : l.var = i
      · subst i
        by_cases hb : b = l.pos
        · subst b
          simp [restringe, avalia, Literal.vale]
        · simp [restringe, avalia, Literal.vale, hb]
      · simp [restringe, avalia, Literal.vale, hi]
  | e a c iha ihc => simp [restringe, avalia, iha, ihc]
  | ou a c iha ihc => simp [restringe, avalia, iha, ihc]

/-- A eliminação existencial é uma disjunção de fibras, não um merge de cláusulas. -/
def elimina (i : Fin n) (d : Dag n) : Dag n :=
  .ou (restringe i false d) (restringe i true d)

/-- Correção da eliminação: alguma das duas faces vale exatamente quando existe um valor para a letra. -/
theorem avalia_elimina (x : Fin n → Bool) (i : Fin n) (d : Dag n) :
    avalia x (elimina i d) = true ↔ ∃ b, avalia (Function.update x i b) d = true := by
  simp only [elimina, avalia, Bool.or_eq_true, avalia_restringe]
  constructor
  · intro h
    rcases h with h | h
    · exact ⟨false, h⟩
    · exact ⟨true, h⟩
  · rintro ⟨b, hb⟩
    cases b
    · exact Or.inl hb
    · exact Or.inr hb

/-- Duas palavras concordam fora de uma lista de letras. -/
def concordaFora (is : List (Fin n)) (x y : Fin n → Bool) : Prop :=
  ∀ i, i ∉ is → y i = x i

/-- Eliminação sucessiva das letras da lista. -/
def eliminaLista : List (Fin n) → Dag n → Dag n
  | [], d => d
  | i :: is, d => eliminaLista is (elimina i d)

/-- A eliminação de uma lista abre exatamente os valores dessas letras e preserva as demais. -/
theorem avalia_eliminaLista (is : List (Fin n)) (d : Dag n) (x : Fin n → Bool) :
    avalia x (eliminaLista is d) = true ↔
      ∃ y, concordaFora is x y ∧ avalia y d = true := by
  induction is generalizing d x with
  | nil =>
      simp only [eliminaLista]
      constructor
      · intro h
        exact ⟨x, by simp [concordaFora], h⟩
      · rintro ⟨y, h, hy⟩
        have hyx : y = x := funext fun i => h i (by simp)
        rwa [hyx] at hy
  | cons i is ih =>
      simp only [eliminaLista, ih, avalia_elimina]
      constructor
      · rintro ⟨y, hy, b, hb⟩
        refine ⟨Function.update y i b, ?_, hb⟩
        intro j hj
        simp only [List.mem_cons, not_or] at hj
        rw [Function.update_of_ne hj.1]
        exact hy j hj.2
      · rintro ⟨z, hz, hzav⟩
        let y := Function.update z i (x i)
        have hy : concordaFora is x y := by
          intro j hj
          by_cases hji : j = i
          · subst j
            simp [y]
          · have hz' : z j = x j := by
              apply hz j
              simp [hji, hj]
            simp [y, hji, hz']
        refine ⟨y, hy, z i, ?_⟩
        have hyz : Function.update y i (z i) = z := by
          funext j
          by_cases hji : j = i
          · subst j
            simp [y]
          · simp [y, hji]
        rw [hyz]
        exact hzav

/-- Depois de eliminar todas as letras, a leitura não depende mais da palavra inicial. -/
theorem avalia_eliminaTodas (d : Dag n) (x : Fin n → Bool) :
    avalia x (eliminaLista (List.finRange n) d) = true ↔ ∃ y, avalia y d = true := by
  rw [avalia_eliminaLista]
  constructor
  · rintro ⟨y, _, hy⟩
    exact ⟨y, hy⟩
  · rintro ⟨y, hy⟩
    refine ⟨y, ?_, hy⟩
    intro i hi
    simp at hi

/-- O decisor completo no DAG: elimina todas as letras e lê o terminal. -/
def decideDAG (f : CNF n) : Bool :=
  avalia (fun _ => false) (eliminaLista (List.finRange n) (dagFormula f))

/-- O decisor do DAG é exatamente SAT, sem `search`. -/
theorem decideDAG_e_sat (f : CNF n) : decideDAG f = true ↔ SAT f := by
  unfold decideDAG
  rw [avalia_eliminaTodas, dagFormula_sat]

/-- Conjunção canônica: constantes e ramos iguais não geram trabalho novo. -/
def eCanon : Dag n → Dag n → Dag n
  | .falso, _ => .falso
  | _, .falso => .falso
  | .verdadeiro, d => d
  | d, .verdadeiro => d
  | a, b => if a = b then a else .e a b

/-- Disjunção canônica: constantes e ramos iguais não geram trabalho novo. -/
def ouCanon : Dag n → Dag n → Dag n
  | .verdadeiro, _ => .verdadeiro
  | _, .verdadeiro => .verdadeiro
  | .falso, d => d
  | d, .falso => d
  | a, b => if a = b then a else .ou a b

/-- A conjunção canônica preserva a leitura. -/
theorem avalia_eCanon (x : Fin n → Bool) (a b : Dag n) :
    avalia x (eCanon a b) = (avalia x a && avalia x b) := by
  cases a <;> cases b <;> simp [eCanon, avalia] <;> split <;> simp_all [avalia]

/-- A disjunção canônica preserva a leitura. -/
theorem avalia_ouCanon (x : Fin n → Bool) (a b : Dag n) :
    avalia x (ouCanon a b) = (avalia x a || avalia x b) := by
  cases a <;> cases b <;> simp [ouCanon, avalia] <;> split <;> simp_all [avalia]

/-- Canonicalização recursiva do circuito. -/
def canon : Dag n → Dag n
  | .falso => .falso
  | .verdadeiro => .verdadeiro
  | .letra l => .letra l
  | .e a b => eCanon (canon a) (canon b)
  | .ou a b => ouCanon (canon a) (canon b)

/-- A canonicalização não muda nenhuma leitura. -/
theorem avalia_canon (x : Fin n → Bool) (d : Dag n) :
    avalia x (canon d) = avalia x d := by
  induction d with
  | falso => rfl
  | verdadeiro => rfl
  | letra l => rfl
  | e a b iha ihb =>
      change avalia x (eCanon (canon a) (canon b)) = (avalia x a && avalia x b)
      rw [avalia_eCanon, iha, ihb]
  | ou a b iha ihb =>
      change avalia x (ouCanon (canon a) (canon b)) = (avalia x a || avalia x b)
      rw [avalia_ouCanon, iha, ihb]

/-- Eliminação seguida de canonicalização. -/
def eliminaCanon (i : Fin n) (d : Dag n) : Dag n :=
  canon (elimina i d)

/-- A eliminação canonicalizada conserva a semântica existencial. -/
theorem avalia_eliminaCanon (x : Fin n → Bool) (i : Fin n) (d : Dag n) :
    avalia x (eliminaCanon i d) = true ↔ ∃ b, avalia (Function.update x i b) d = true := by
  rw [eliminaCanon, avalia_canon]
  exact avalia_elimina x i d

/-- Eliminação completa canonicalizando depois de cada ato. -/
def eliminaListaCanonica : List (Fin n) → Dag n → Dag n
  | [], d => d
  | i :: is, d => eliminaListaCanonica is (eliminaCanon i d)

/-- A eliminação em lista depende apenas da leitura do circuito de entrada. -/
theorem eliminaLista_respeita (is : List (Fin n)) (a b : Dag n)
    (h : ∀ y, avalia y a = avalia y b) (x : Fin n → Bool) :
    avalia x (eliminaLista is a) = avalia x (eliminaLista is b) := by
  apply Bool.eq_iff_iff.mpr
  rw [avalia_eliminaLista, avalia_eliminaLista]
  constructor
  · rintro ⟨y, hy, ha⟩
    exact ⟨y, hy, by rwa [← h y]⟩
  · rintro ⟨y, hy, hb⟩
    exact ⟨y, hy, by rwa [h y]⟩

/-- Canonicalizar depois de cada ato não muda o resultado da eliminação completa. -/
theorem avalia_eliminaListaCanonica (is : List (Fin n)) (d : Dag n) (x : Fin n → Bool) :
    avalia x (eliminaListaCanonica is d) = avalia x (eliminaLista is d) := by
  induction is generalizing d with
  | nil => rfl
  | cons i is ih =>
      calc
        avalia x (eliminaListaCanonica (i :: is) d) =
            avalia x (eliminaListaCanonica is (eliminaCanon i d)) := rfl
        _ = avalia x (eliminaLista is (eliminaCanon i d)) := ih _
        _ = avalia x (eliminaLista is (elimina i d)) :=
          eliminaLista_respeita is _ _ (fun y => Bool.eq_iff_iff.mpr
            ((avalia_eliminaCanon y i d).trans (avalia_elimina y i d).symm)) x

/-- O decisor completo com canonicalização depois de cada eliminação. -/
def decideDAGCanonica (f : CNF n) : Bool :=
  avalia (fun _ => false) (eliminaListaCanonica (List.finRange n) (dagFormula f))

/-- O decisor canonicalizado é o mesmo decisor SAT. -/
theorem decideDAGCanonica_e_sat (f : CNF n) : decideDAGCanonica f = true ↔ SAT f := by
  unfold decideDAGCanonica
  rw [avalia_eliminaListaCanonica]
  exact decideDAG_e_sat f

/-- Todos os subcircuitos de um DAG, deduplicados por igualdade estrutural computável. -/
def subDags : Dag n → List (Dag n)
  | .falso => [.falso]
  | .verdadeiro => [.verdadeiro]
  | .letra l => [.letra l]
  | .e a b => ((.e a b) :: (subDags a ++ subDags b)).dedup
  | .ou a b => ((.ou a b) :: (subDags a ++ subDags b)).dedup

/-- A raiz está entre seus próprios nomes. -/
theorem mem_subDags (d : Dag n) : d ∈ subDags d := by
  cases d <;> simp [subDags]

/-- A tabela computável de nomes únicos. -/
def tabela (d : Dag n) : List (Dag n) := subDags d

/-- A tabela não repete nomes. -/
theorem tabela_nodup (d : Dag n) : (tabela d).Nodup := by
  cases d with
  | falso => simp [tabela, subDags]
  | verdadeiro => simp [tabela, subDags]
  | letra l => simp [tabela, subDags]
  | e a b =>
      simpa [tabela, subDags] using
        (List.nodup_dedup (Dag.e a b :: (subDags a ++ subDags b)))
  | ou a b =>
      simpa [tabela, subDags] using
        (List.nodup_dedup (Dag.ou a b :: (subDags a ++ subDags b)))

/-- A raiz está na tabela. -/
theorem mem_tabela (d : Dag n) : d ∈ tabela d := by
  simpa [tabela] using mem_subDags d

/-- Índice estrutural de um nome numa lista. -/
def indiceDe (d : Dag n) : List (Dag n) → ℕ
  | [] => 0
  | a :: as => if a = d then 0 else indiceDe d as + 1

/-- O índice de um nome presente devolve esse mesmo nome. -/
theorem getElem?_indiceDe (d : Dag n) (t : List (Dag n)) (h : d ∈ t) :
    t[indiceDe d t]? = some d := by
  induction t with
  | nil => simp at h
  | cons a as ih =>
      by_cases ha : a = d
      · subst a
        simp [indiceDe]
      · have h' : d ∈ as := by
          simp only [List.mem_cons] at h
          rcases h with h | h
          · exact (ha h.symm).elim
          · exact h
        simp only [indiceDe, ha, if_false]
        simpa using ih h'

/-- O nome numérico da raiz na sua tabela única. -/
def nomeia (d : Dag n) : ℕ := indiceDe d (tabela d)

/-- A leitura de um nome pela tabela. -/
def avaliaNome (x : Fin n → Bool) (d : Dag n) : Option Bool :=
  ((tabela d)[nomeia d]?).map (avalia x)

/-- O nome da raiz devolve exatamente a leitura da raiz. -/
theorem avalia_nomeia (x : Fin n → Bool) (d : Dag n) :
    avaliaNome x d = some (avalia x d) := by
  unfold avaliaNome nomeia
  rw [getElem?_indiceDe d (tabela d) (mem_tabela d)]
  rfl

/-- Nomear o circuito canonicalizado preserva a leitura original. -/
theorem avalia_nomeia_canon (x : Fin n → Bool) (d : Dag n) :
    avaliaNome x (canon d) = some (avalia x d) := by
  rw [avalia_nomeia, avalia_canon]

/-- A fórmula lida pelo nome do circuito final, depois de toda a eliminação canonicalizada. -/
def leituraNomeada (f : CNF n) : Option Bool :=
  avaliaNome (fun _ => false) (eliminaListaCanonica (List.finRange n) (dagFormula f))

/-- A leitura nomeada da fórmula é exatamente SAT. -/
theorem leituraNomeada_e_sat (f : CNF n) : leituraNomeada f = some true ↔ SAT f := by
  unfold leituraNomeada
  rw [avalia_nomeia]
  simpa [decideDAGCanonica] using decideDAGCanonica_e_sat f

/-- Nó armazenado: os filhos são índices, não subcircuitos copiados. -/
inductive No (n : ℕ) where
  | falso
  | verdadeiro
  | letra (l : Literal n)
  | e (a b : ℕ)
  | ou (a b : ℕ)
  deriving DecidableEq, Hashable

/-- Igualdade booleana dos nós, decidida pela igualdade estrutural. -/
local instance : BEq (No n) := ⟨fun a b => decide (a = b)⟩

local instance : ReflBEq (No n) where
  rfl := by intro a; simp [BEq.beq]

local instance : LawfulBEq (No n) where
  eq_of_beq := by
    intro a b h
    exact of_decide_eq_true h

local instance : PartialEquivBEq (No n) where
  symm := by
    intro a b h
    have hab : a = b := of_decide_eq_true h
    subst b
    simp [BEq.beq]
  trans := by
    intro a b c hab hbc
    have hab' : a = b := of_decide_eq_true hab
    have hbc' : b = c := of_decide_eq_true hbc
    subst b
    subst c
    simp [BEq.beq]

local instance : EquivBEq (No n) := ⟨⟩

local instance : LawfulHashable (No n) where
  hash_eq := by
    intro a b h
    have hab : a = b := of_decide_eq_true h
    subst b
    rfl

/-- Uma tabela é extensão de outra quando só acrescenta nomes ao fim. -/
def Extensao (a b : List (No n)) : Prop := ∃ extra, b = a ++ extra

theorem extensao_refl (t : List (No n)) : Extensao t t := ⟨[], by simp⟩

theorem extensao_trans {a b c : List (No n)} :
    Extensao a b → Extensao b c → Extensao a c := by
  rintro ⟨x, rfl⟩ ⟨y, rfl⟩
  exact ⟨x ++ y, by simp [List.append_assoc]⟩

/-- Uma extensão preserva a leitura de todos os nomes antigos. -/
theorem extensao_getElem? {a b : List (No n)} (h : Extensao a b) (i : ℕ)
    (hi : i < a.length) : b[i]? = a[i]? := by
  obtain ⟨extra, rfl⟩ := h
  exact List.getElem?_append_left hi

/-- Busca estrutural que devolve a posição da primeira ocorrência, sem alterar a tabela. -/
def procuraNo (no : No n) : List (No n) → Option ℕ
  | [] => none
  | a :: as => if a = no then some 0 else (procuraNo no as).map fun i => i + 1

/-- Uma posição encontrada é válida e aponta para o nó procurado. -/
theorem procuraNo_some (no : No n) (t : List (No n)) (i : ℕ)
    (h : procuraNo no t = some i) : i < t.length ∧ t[i]? = some no := by
  induction t generalizing i with
  | nil => simp [procuraNo] at h
  | cons a as ih =>
      by_cases ha : a = no
      · subst a
        simp [procuraNo] at h
        subst i
        simp
      · cases hr : procuraNo no as with
        | none => simp [procuraNo, ha, hr] at h
        | some j =>
            simp [procuraNo, ha, hr] at h
            subst i
            have hj := ih j hr
            exact ⟨by simpa using Nat.succ_lt_succ hj.1, by simpa using hj.2⟩

/-- A procura numa tabela acrescentada primeiro procura na tabela antiga. -/
theorem procuraNo_append (k no : No n) (t : List (No n)) :
    procuraNo k (t ++ [no]) =
      match procuraNo k t with
      | some i => some i
      | none => if no = k then some t.length else none := by
  induction t with
  | nil =>
      by_cases h : no = k <;> simp [procuraNo, h]
  | cons a as ih =>
      by_cases ha : a = k
      · subst a
        simp [procuraNo]
      · simp only [procuraNo, ha, if_false, List.cons_append]
        rw [ih]
        cases hk : procuraNo k as with
        | none => simp
        | some i => simp

/-- Interning em duas fases: tabela intacta se encontra; acréscimo ao fim se não encontra. -/
def internoNo (no : No n) (t : List (No n)) : List (No n) × ℕ :=
  match procuraNo no t with
  | some i => (t, i)
  | none => (t ++ [no], t.length)

/-- O interning só estende a tabela. -/
theorem internoNo_extensao (no : No n) (t : List (No n)) :
    Extensao t (internoNo no t).1 := by
  cases h : procuraNo no t with
  | some i => simpa [internoNo, h] using extensao_refl t
  | none => exact ⟨[no], by simp [internoNo, h]⟩

/-- O nome devolvido pelo interning recupera exatamente o nó pedido. -/
theorem internoNo_getElem? (no : No n) (t : List (No n)) :
    (internoNo no t).1[(internoNo no t).2]? = some no := by
  cases h : procuraNo no t with
  | some i =>
      simpa [internoNo, h] using (procuraNo_some no t i h).2
  | none =>
      simp only [internoNo, h]
      rw [List.getElem?_append_right (Nat.le_refl _), Nat.sub_self]
      rfl

/-- O índice devolvido pelo interning é válido na tabela resultante. -/
theorem internoNo_limite (no : No n) (t : List (No n)) :
    (internoNo no t).2 < (internoNo no t).1.length := by
  cases h : procuraNo no t with
  | some i => simpa [internoNo, h] using (procuraNo_some no t i h).1
  | none => simp [internoNo, h]

/-- Estado do interning hash, coerente com a procura estrutural na tabela. -/
structure EstadoHash (n : ℕ) where
  tabela : List (No n)
  mapa : Std.HashMap (No n) ℕ
  coerente : ∀ no, mapa.get? no = procuraNo no tabela

/-- Estado hash vazio. -/
def inicialHash : EstadoHash n where
  tabela := []
  mapa := Std.HashMap.emptyWithCapacity
  coerente := by
    intro no
    simp [procuraNo]

/-- Interning com mapa hash: mesma tabela quando encontra, inserção ao fim quando não encontra. -/
def internoHash (no : No n) (s : EstadoHash n) : EstadoHash n × ℕ :=
  match hs : s.mapa.get? no with
  | some i => (s, i)
  | none =>
      ({ tabela := s.tabela ++ [no]
         mapa := s.mapa.insert no s.tabela.length
         coerente := by
           intro k
           have hs' : procuraNo no s.tabela = none := by
             rw [← s.coerente no]
             exact hs
           rw [Std.HashMap.get?_insert, procuraNo_append, s.coerente k]
           by_cases hnk : no = k
           · subst k
             simp [hs']
           · have hbeq : (no == k) = false := by simp [BEq.beq, hnk]
             cases hk : procuraNo k s.tabela with
             | some i => simp [hbeq]
             | none => simp [hbeq, hnk] },
       s.tabela.length)

/-- Uma consulta não pode dizer simultaneamente algum e nenhum. -/
theorem hash_algum_none_absurdo {s : EstadoHash n} {no : No n} {i : ℕ} :
    s.mapa[no]? = some i → s.mapa.get? no = none → False := by
  intro h1 h2
  have h1' : s.mapa.get? no = some i := by
    rw [Std.HashMap.get?_eq_getElem?]
    exact h1
  rw [h2] at h1'
  cases h1'

/-- O interning hash tem exatamente a mesma tabela e o mesmo ID que o interning por lista. -/
theorem internoHash_e_internoNo (no : No n) (s : EstadoHash n) :
    (internoHash no s).1.tabela = (internoNo no s.tabela).1 ∧
      (internoHash no s).2 = (internoNo no s.tabela).2 := by
  have hc := s.coerente no
  cases h : procuraNo no s.tabela with
  | some i =>
      unfold internoHash
      split
      · simp_all [internoNo]
      · next heq =>
          exfalso
          apply hash_algum_none_absurdo (i := i) ?_ heq
          rw [← Std.HashMap.get?_eq_getElem?]
          exact hc.trans h
  | none =>
      unfold internoHash
      split
      · next i heq =>
          have hc' : procuraNo no s.tabela = some i := by
            rw [← s.coerente no]
            exact heq
          rw [h] at hc'
          cases hc'
      · simp [internoNo, h]

/-- Interning recursivo do circuito, com identidades estáveis e partilha de subcircuitos. -/
def internoDAG : Dag n → List (No n) → List (No n) × ℕ
  | .falso, t => internoNo .falso t
  | .verdadeiro, t => internoNo .verdadeiro t
  | .letra l, t => internoNo (.letra l) t
  | .e a b, t =>
      let ra := internoDAG a t
      let rb := internoDAG b ra.1
      internoNo (.e ra.2 rb.2) rb.1
  | .ou a b, t =>
      let ra := internoDAG a t
      let rb := internoDAG b ra.1
      internoNo (.ou ra.2 rb.2) rb.1

/-- O interning do circuito só estende a tabela. -/
theorem internoDAG_extensao (d : Dag n) (t : List (No n)) :
    Extensao t (internoDAG d t).1 := by
  induction d generalizing t with
  | falso => exact internoNo_extensao _ _
  | verdadeiro => exact internoNo_extensao _ _
  | letra l => exact internoNo_extensao _ _
  | e a b iha ihb =>
      have h1 := iha t
      have h2 := ihb (internoDAG a t).1
      exact extensao_trans (extensao_trans h1 h2) (internoNo_extensao _ _)
  | ou a b iha ihb =>
      have h1 := iha t
      have h2 := ihb (internoDAG a t).1
      exact extensao_trans (extensao_trans h1 h2) (internoNo_extensao _ _)

/-- O índice da raiz do interning é válido. -/
theorem internoDAG_limite (d : Dag n) (t : List (No n)) :
    (internoDAG d t).2 < (internoDAG d t).1.length := by
  induction d generalizing t with
  | falso => exact internoNo_limite _ _
  | verdadeiro => exact internoNo_limite _ _
  | letra l => exact internoNo_limite _ _
  | e a b iha ihb => exact internoNo_limite _ _
  | ou a b iha ihb => exact internoNo_limite _ _

/-- O nó esperado na raiz de um interning. -/
def noDaRaiz (d : Dag n) (t : List (No n)) : No n :=
  match d with
  | .falso => .falso
  | .verdadeiro => .verdadeiro
  | .letra l => .letra l
  | .e a b =>
      let ra := internoDAG a t
      let rb := internoDAG b ra.1
      .e ra.2 rb.2
  | .ou a b =>
      let ra := internoDAG a t
      let rb := internoDAG b ra.1
      .ou ra.2 rb.2

/-- O nome da raiz recupera exatamente o nó esperado. -/
theorem internoDAG_getElem? (d : Dag n) (t : List (No n)) :
    (internoDAG d t).1[(internoDAG d t).2]? = some (noDaRaiz d t) := by
  induction d generalizing t with
  | falso => exact internoNo_getElem? _ _
  | verdadeiro => exact internoNo_getElem? _ _
  | letra l => exact internoNo_getElem? _ _
  | e a b iha ihb => exact internoNo_getElem? _ _
  | ou a b iha ihb => exact internoNo_getElem? _ _

/-- Uma extensão nunca diminui o comprimento da tabela. -/
theorem extensao_length {a b : List (No n)} (h : Extensao a b) : a.length ≤ b.length := by
  obtain ⟨extra, rfl⟩ := h
  simp

/-- Validade de uma tabela cujos campos dos filhos são IDs absolutos. -/
def filhosID (no : No n) (i : ℕ) : Prop :=
  match no with
  | .e a b => a < i ∧ b < i
  | .ou a b => a < i ∧ b < i
  | _ => True

/-- Em uma tabela válida por IDs, os filhos têm identidades anteriores ao pai. -/
def ValidaID (t : List (No n)) : Prop :=
  ∀ i no, t[i]? = some no → filhosID no i

/-- Um pai com filhos anteriores pode ser acrescentado sem alterar os IDs antigos. -/
theorem validaID_snoc {t : List (No n)} {no : No n}
    (ht : ValidaID t) (hno : filhosID no t.length) : ValidaID (t ++ [no]) := by
  intro i no' h
  by_cases hi : i < t.length
  · rw [List.getElem?_append_left hi] at h
    exact ht i no' h
  · by_cases hieq : i = t.length
    · subst i
      rw [List.getElem?_append_right (Nat.le_refl _), Nat.sub_self] at h
      simp at h
      subst no'
      exact hno
    · have hgt : t.length < i := by omega
      rw [List.getElem?_append_right (by omega : t.length ≤ i)] at h
      have hnone : ([no] : List (No n))[i - t.length]? = none := by
        apply List.getElem?_eq_none
        simp only [List.length_singleton]
        omega
      rw [hnone] at h
      cases h

/-- O interning preserva a validade absoluta: reutilização devolve a tabela intacta. -/
theorem internoNo_validaID (no : No n) (t : List (No n))
    (ht : ValidaID t) (hno : filhosID no t.length) : ValidaID (internoNo no t).1 := by
  cases h : procuraNo no t with
  | some i => simpa [internoNo, h] using ht
  | none => simpa [internoNo, h] using validaID_snoc ht hno

/-- O interning do DAG produz uma tabela válida por IDs absolutos. -/
theorem internoDAG_validaID (d : Dag n) (t : List (No n)) (ht : ValidaID t) :
    ValidaID (internoDAG d t).1 := by
  induction d generalizing t with
  | falso => exact internoNo_validaID _ _ ht trivial
  | verdadeiro => exact internoNo_validaID _ _ ht trivial
  | letra l => exact internoNo_validaID _ _ ht trivial
  | e a b iha ihb =>
      let ra := internoDAG a t
      let rb := internoDAG b ra.1
      have hra : ra.2 < ra.1.length := internoDAG_limite a t
      have hrb : rb.2 < rb.1.length := internoDAG_limite b ra.1
      have he : Extensao ra.1 rb.1 := internoDAG_extensao b ra.1
      have hra' : ra.2 < rb.1.length := lt_of_lt_of_le hra (extensao_length he)
      have hvA : ValidaID ra.1 := iha t ht
      have hvB : ValidaID rb.1 := ihb ra.1 hvA
      exact internoNo_validaID _ _ hvB ⟨hra', hrb⟩
  | ou a b iha ihb =>
      let ra := internoDAG a t
      let rb := internoDAG b ra.1
      have hra : ra.2 < ra.1.length := internoDAG_limite a t
      have hrb : rb.2 < rb.1.length := internoDAG_limite b ra.1
      have he : Extensao ra.1 rb.1 := internoDAG_extensao b ra.1
      have hra' : ra.2 < rb.1.length := lt_of_lt_of_le hra (extensao_length he)
      have hvA : ValidaID ra.1 := iha t ht
      have hvB : ValidaID rb.1 := ihb ra.1 hvA
      exact internoNo_validaID _ _ hvB ⟨hra', hrb⟩

/-- Avaliação recursiva por IDs absolutos, com combustível explícito. -/
def avaliaID (t : List (No n)) (x : Fin n → Bool) : ℕ → ℕ → Option Bool
  | 0, _ => none
  | fuel + 1, i =>
      match t[i]? with
      | none => none
      | some no =>
          match no with
          | .falso => some false
          | .verdadeiro => some true
          | .letra l => some (l.vale x)
          | .e a b =>
              (avaliaID t x fuel a).bind fun va =>
                (avaliaID t x fuel b).map fun vb => va && vb
          | .ou a b =>
              (avaliaID t x fuel a).bind fun va =>
                (avaliaID t x fuel b).map fun vb => va || vb

/-- Uma extensão preserva a avaliação dos IDs antigos, desde que haja combustível para o nome. -/
theorem avaliaID_extensao {t u : List (No n)} (he : Extensao t u) (x : Fin n → Bool)
    (hv : ValidaID t) (f i : ℕ) (hi : i < t.length) (hf : i < f) :
    avaliaID u x f i = avaliaID t x f i := by
  induction f generalizing i with
  | zero => omega
  | succ f ih =>
      have ha := extensao_getElem? he i hi
      cases h : t[i]? with
      | none => simp [avaliaID, ha, h]
      | some no =>
          cases no with
          | falso => simp [avaliaID, ha, h]
          | verdadeiro => simp [avaliaID, ha, h]
          | letra l => simp [avaliaID, ha, h]
          | e a b =>
              have hab : a < i ∧ b < i := hv i (No.e a b) h
              simp only [avaliaID, ha, h]
              rw [ih a (by omega) (by omega), ih b (by omega) (by omega)]
          | ou a b =>
              have hab : a < i ∧ b < i := hv i (No.ou a b) h
              simp only [avaliaID, ha, h]
              rw [ih a (by omega) (by omega), ih b (by omega) (by omega)]

/-- O circuito internado avalia exatamente como o DAG original, com qualquer combustível maior que a raiz. -/
theorem avalia_internoDAG (d : Dag n) (x : Fin n → Bool) :
    ∀ (t : List (No n)) (f : ℕ), ValidaID t → (internoDAG d t).2 < f →
      avaliaID (internoDAG d t).1 x f (internoDAG d t).2 = some (avalia x d) := by
  induction d with
  | falso =>
      intro t f _ht hf
      cases f with
      | zero => omega
      | succ F =>
          simp only [internoDAG, avalia]
          rw [avaliaID, internoNo_getElem?]
  | verdadeiro =>
      intro t f _ht hf
      cases f with
      | zero => omega
      | succ F =>
          simp only [internoDAG, avalia]
          rw [avaliaID, internoNo_getElem?]
  | letra l =>
      intro t f _ht hf
      cases f with
      | zero => omega
      | succ F =>
          simp only [internoDAG, avalia]
          rw [avaliaID, internoNo_getElem?]
  | e a b iha ihb =>
      intro t f ht hf
      let ra := internoDAG a t
      let rb := internoDAG b ra.1
      let rf := internoNo (.e ra.2 rb.2) rb.1
      have hvA : ValidaID ra.1 := internoDAG_validaID a t ht
      have hvB : ValidaID rb.1 := internoDAG_validaID b ra.1 hvA
      have hvF : ValidaID rf.1 := internoDAG_validaID (.e a b) t ht
      have hroot : rf.1[rf.2]? = some (No.e ra.2 rb.2) := internoNo_getElem? _ _
      have hab : ra.2 < rf.2 ∧ rb.2 < rf.2 := hvF rf.2 _ hroot
      have hextA : Extensao ra.1 rf.1 :=
        extensao_trans (internoDAG_extensao b ra.1) (internoNo_extensao _ _)
      have hextB : Extensao rb.1 rf.1 := internoNo_extensao _ _
      have hf' : rf.2 < f := by simpa [rf, rb, ra, internoDAG] using hf
      cases f with
      | zero => omega
      | succ F =>
          have hfa : ra.2 < F := by omega
          have hfb : rb.2 < F := by omega
          have hia : avaliaID ra.1 x F ra.2 = some (avalia x a) := iha t F ht hfa
          have hib : avaliaID rb.1 x F rb.2 = some (avalia x b) := ihb ra.1 F hvA hfb
          have hleft0 := avaliaID_extensao hextA x hvA F ra.2 (internoDAG_limite a t) hfa
          have hright0 := avaliaID_extensao hextB x hvB F rb.2 (internoDAG_limite b ra.1) hfb
          have hleft : avaliaID rf.1 x F ra.2 = some (avalia x a) := hleft0.trans hia
          have hright : avaliaID rf.1 x F rb.2 = some (avalia x b) := hright0.trans hib
          simp only [internoDAG, avalia]
          change avaliaID rf.1 x (F + 1) rf.2 = some (avalia x a && avalia x b)
          simp only [avaliaID, hroot]
          rw [hleft, hright]
          rfl
  | ou a b iha ihb =>
      intro t f ht hf
      let ra := internoDAG a t
      let rb := internoDAG b ra.1
      let rf := internoNo (.ou ra.2 rb.2) rb.1
      have hvA : ValidaID ra.1 := internoDAG_validaID a t ht
      have hvB : ValidaID rb.1 := internoDAG_validaID b ra.1 hvA
      have hvF : ValidaID rf.1 := internoDAG_validaID (.ou a b) t ht
      have hroot : rf.1[rf.2]? = some (No.ou ra.2 rb.2) := internoNo_getElem? _ _
      have hab : ra.2 < rf.2 ∧ rb.2 < rf.2 := hvF rf.2 _ hroot
      have hextA : Extensao ra.1 rf.1 :=
        extensao_trans (internoDAG_extensao b ra.1) (internoNo_extensao _ _)
      have hextB : Extensao rb.1 rf.1 := internoNo_extensao _ _
      have hf' : rf.2 < f := by simpa [rf, rb, ra, internoDAG] using hf
      cases f with
      | zero => omega
      | succ F =>
          have hfa : ra.2 < F := by omega
          have hfb : rb.2 < F := by omega
          have hia : avaliaID ra.1 x F ra.2 = some (avalia x a) := iha t F ht hfa
          have hib : avaliaID rb.1 x F rb.2 = some (avalia x b) := ihb ra.1 F hvA hfb
          have hleft0 := avaliaID_extensao hextA x hvA F ra.2 (internoDAG_limite a t) hfa
          have hright0 := avaliaID_extensao hextB x hvB F rb.2 (internoDAG_limite b ra.1) hfb
          have hleft : avaliaID rf.1 x F ra.2 = some (avalia x a) := hleft0.trans hia
          have hright : avaliaID rf.1 x F rb.2 = some (avalia x b) := hright0.trans hib
          simp only [internoDAG, avalia]
          change avaliaID rf.1 x (F + 1) rf.2 = some (avalia x a || avalia x b)
          simp only [avaliaID, hroot]
          rw [hleft, hright]
          rfl

/-- Interning recursivo do circuito com estado hash coerente. -/
def internoDAGHash : Dag n → EstadoHash n → EstadoHash n × ℕ
  | .falso, s => internoHash .falso s
  | .verdadeiro, s => internoHash .verdadeiro s
  | .letra l, s => internoHash (.letra l) s
  | .e a b, s =>
      let ra := internoDAGHash a s
      let rb := internoDAGHash b ra.1
      internoHash (.e ra.2 rb.2) rb.1
  | .ou a b, s =>
      let ra := internoDAGHash a s
      let rb := internoDAGHash b ra.1
      internoHash (.ou ra.2 rb.2) rb.1

/-- O DAG internado por hash tem a mesma tabela e a mesma raiz que o interning por lista. -/
theorem internoDAGHash_e_internoDAG (d : Dag n) (s : EstadoHash n) :
    (internoDAGHash d s).1.tabela = (internoDAG d s.tabela).1 ∧
      (internoDAGHash d s).2 = (internoDAG d s.tabela).2 := by
  induction d generalizing s with
  | falso => exact internoHash_e_internoNo _ _
  | verdadeiro => exact internoHash_e_internoNo _ _
  | letra l => exact internoHash_e_internoNo _ _
  | e a b iha ihb =>
      have ha := iha s
      have hb := ihb (internoDAGHash a s).1
      have hf := internoHash_e_internoNo
        (No.e (internoDAGHash a s).2 (internoDAGHash b (internoDAGHash a s).1).2)
        (internoDAGHash b (internoDAGHash a s).1).1
      simp only [internoDAGHash, internoDAG]
      simp_all
  | ou a b iha ihb =>
      have ha := iha s
      have hb := ihb (internoDAGHash a s).1
      have hf := internoHash_e_internoNo
        (No.ou (internoDAGHash a s).2 (internoDAGHash b (internoDAGHash a s).1).2)
        (internoDAGHash b (internoDAGHash a s).1).1
      simp only [internoDAGHash, internoDAG]
      simp_all

/-- Traduz os filhos de um nó por um mapa de reindexação. -/
def mapeiaNo (ρ : ℕ → ℕ) : No n → No n
  | .falso => .falso
  | .verdadeiro => .verdadeiro
  | .letra l => .letra l
  | .e a b => .e (ρ a) (ρ b)
  | .ou a b => .ou (ρ a) (ρ b)

/-- Uma reindexação correta conserva cada nó e traduz seus filhos pelo mesmo mapa. -/
def Reindexa (ρ : ℕ → ℕ) (origem destino : List (No n)) : Prop :=
  ∀ i no, origem[i]? = some no → destino[ρ i]? = some (mapeiaNo ρ no)

/-- A avaliação é invariante por toda reindexação correta de uma tabela válida. -/
theorem avaliaID_reindexa (ρ : ℕ → ℕ) {origem destino : List (No n)}
    (hr : Reindexa ρ origem destino) (x : Fin n → Bool) (hv : ValidaID origem)
    (f i : ℕ) (hi : i < origem.length) (hf : i < f) :
    avaliaID destino x f (ρ i) = avaliaID origem x f i := by
  induction f generalizing i with
  | zero => omega
  | succ f ih =>
      have hsome : origem[i]? = some (origem.get ⟨i, hi⟩) := List.getElem?_eq_getElem hi
      have hdest := hr i _ hsome
      cases no : origem.get ⟨i, hi⟩ with
      | falso =>
          have hdest' : destino[ρ i]? = some No.falso := by
            simpa only [no, mapeiaNo] using hdest
          simp only [avaliaID]
          rw [hdest', hsome, no]
      | verdadeiro =>
          have hdest' : destino[ρ i]? = some No.verdadeiro := by
            simpa only [no, mapeiaNo] using hdest
          simp only [avaliaID]
          rw [hdest', hsome, no]
      | letra l =>
          have hdest' : destino[ρ i]? = some (No.letra l) := by
            simpa only [no, mapeiaNo] using hdest
          simp only [avaliaID]
          rw [hdest', hsome, no]
      | e a b =>
          have hab : a < i ∧ b < i := by
            apply hv i (No.e a b)
            simpa only [no] using hsome
          have ha : a < origem.length := by omega
          have hb : b < origem.length := by omega
          have hdest' : destino[ρ i]? = some (No.e (ρ a) (ρ b)) := by
            simpa only [no, mapeiaNo] using hdest
          simp only [avaliaID]
          rw [hdest', hsome, no]
          dsimp only
          rw [ih a ha (by omega), ih b hb (by omega)]
      | ou a b =>
          have hab : a < i ∧ b < i := by
            apply hv i (No.ou a b)
            simpa only [no] using hsome
          have ha : a < origem.length := by omega
          have hb : b < origem.length := by omega
          have hdest' : destino[ρ i]? = some (No.ou (ρ a) (ρ b)) := by
            simpa only [no, mapeiaNo] using hdest
          simp only [avaliaID]
          rw [hdest', hsome, no]
          dsimp only
          rw [ih a ha (by omega), ih b hb (by omega)]

/-- A identidade é uma reindexação correta. -/
theorem reindexa_id (t : List (No n)) : Reindexa id t t := by
  intro i no h
  cases no <;> simpa [mapeiaNo] using h

/-- Reindexação exigida apenas nos nós vivos. -/
def ReindexaEm (ρ : ℕ → ℕ) (vivos : List ℕ) (origem destino : List (No n)) : Prop :=
  ∀ i, i ∈ vivos → ∀ no, origem[i]? = some no → destino[ρ i]? = some (mapeiaNo ρ no)

/-- Os filhos de um nó pertencem à lista dos vivos. -/
def filhosPertencem (no : No n) (vivos : List ℕ) : Prop :=
  match no with
  | .e a b => a ∈ vivos ∧ b ∈ vivos
  | .ou a b => a ∈ vivos ∧ b ∈ vivos
  | _ => True

/-- A lista dos vivos é fechada pelos filhos. -/
def Fechado (vivos : List ℕ) (origem : List (No n)) : Prop :=
  ∀ i no, i ∈ vivos → origem[i]? = some no → filhosPertencem no vivos

/-- A reindexação dos vivos preserva a avaliação de toda raiz viva. -/
theorem avaliaID_reindexa_vivos (ρ : ℕ → ℕ) {origem destino : List (No n)} {vivos : List ℕ}
    (hr : ReindexaEm ρ vivos origem destino) (hf : Fechado vivos origem)
    (x : Fin n → Bool) (hv : ValidaID origem)
    (f i : ℕ) (hi : i < origem.length) (hivi : i ∈ vivos) (hcomb : i < f) :
    avaliaID destino x f (ρ i) = avaliaID origem x f i := by
  induction f generalizing i with
  | zero => omega
  | succ f ih =>
      have hsome : origem[i]? = some (origem.get ⟨i, hi⟩) := List.getElem?_eq_getElem hi
      have hdest := hr i hivi _ hsome
      cases no : origem.get ⟨i, hi⟩ with
      | falso =>
          have hdest' : destino[ρ i]? = some No.falso := by
            simpa only [no, mapeiaNo] using hdest
          simp only [avaliaID]
          rw [hdest', hsome, no]
      | verdadeiro =>
          have hdest' : destino[ρ i]? = some No.verdadeiro := by
            simpa only [no, mapeiaNo] using hdest
          simp only [avaliaID]
          rw [hdest', hsome, no]
      | letra l =>
          have hdest' : destino[ρ i]? = some (No.letra l) := by
            simpa only [no, mapeiaNo] using hdest
          simp only [avaliaID]
          rw [hdest', hsome, no]
      | e a b =>
          have hab : a < i ∧ b < i := by
            apply hv i (No.e a b)
            simpa only [no] using hsome
          have hvivos : a ∈ vivos ∧ b ∈ vivos := by
            apply hf i (No.e a b) hivi
            simpa only [no] using hsome
          have ha : a < origem.length := by omega
          have hb : b < origem.length := by omega
          have hdest' : destino[ρ i]? = some (No.e (ρ a) (ρ b)) := by
            simpa only [no, mapeiaNo] using hdest
          simp only [avaliaID]
          rw [hdest', hsome, no]
          dsimp only
          rw [ih a ha hvivos.1 (by omega), ih b hb hvivos.2 (by omega)]
      | ou a b =>
          have hab : a < i ∧ b < i := by
            apply hv i (No.ou a b)
            simpa only [no] using hsome
          have hvivos : a ∈ vivos ∧ b ∈ vivos := by
            apply hf i (No.ou a b) hivi
            simpa only [no] using hsome
          have ha : a < origem.length := by omega
          have hb : b < origem.length := by omega
          have hdest' : destino[ρ i]? = some (No.ou (ρ a) (ρ b)) := by
            simpa only [no, mapeiaNo] using hdest
          simp only [avaliaID]
          rw [hdest', hsome, no]
          dsimp only
          rw [ih a ha hvivos.1 (by omega), ih b hb hvivos.2 (by omega)]

/-- Posição de um natural numa lista. -/
def indiceNat (i : ℕ) : List ℕ → ℕ
  | [] => 0
  | a :: as => if a = i then 0 else indiceNat i as + 1

/-- A posição de um natural presente recupera esse natural. -/
theorem getElem?_indiceNat (i : ℕ) (t : List ℕ) (h : i ∈ t) :
    t[indiceNat i t]? = some i := by
  induction t with
  | nil => simp at h
  | cons a as ih =>
      by_cases ha : a = i
      · subst a
        simp [indiceNat]
      · have h' : i ∈ as := by
          simp only [List.mem_cons] at h
          rcases h with h | h
          · exact (ha h.symm).elim
          · exact h
        simp only [indiceNat, ha, if_false]
        simpa using ih h'

/-- Leitura de um nó da origem, com default que não é usado quando o índice está presente. -/
def leituraNo (origem : List (No n)) (i : ℕ) : No n := (origem[i]?).getD .falso

/-- A compactação concreta pelos nós vivos: o novo ID é a posição na lista. -/
def compactacaoDosVivos (vivos : List ℕ) (origem : List (No n)) : List (No n) :=
  vivos.map fun i => mapeiaNo (fun j => indiceNat j vivos) (leituraNo origem i)

/-- A compactação concreta satisfaz a reindexação nos nós vivos. -/
theorem reindexa_compactacaoDosVivos (vivos : List ℕ) (origem : List (No n)) :
    ReindexaEm (fun i => indiceNat i vivos) vivos origem (compactacaoDosVivos vivos origem) := by
  intro i hi no hno
  have hp := getElem?_indiceNat i vivos hi
  unfold compactacaoDosVivos
  rw [List.getElem?_map, hp]
  simp [leituraNo, hno]

/-- O destino tem exatamente o número de nomes vivos fornecidos. -/
theorem compactacaoDosVivos_tamanho (vivos : List ℕ) (origem : List (No n)) :
    (compactacaoDosVivos vivos origem).length = vivos.length := by
  simp [compactacaoDosVivos]

/-- Os filhos de um nó como lista computável. -/
def filhosLista : No n → List ℕ
  | .e a b => [a, b]
  | .ou a b => [a, b]
  | _ => []

/-- Uma expansão conserva os vivos e acrescenta os filhos de cada um, sem duplicatas. -/
def expandeVivos (origem : List (No n)) (vivos : List ℕ) : List ℕ :=
  (vivos ++ vivos.flatMap fun i => filhosLista (leituraNo origem i)).dedup

/-- Caracterização da expansão por pertencimento. -/
theorem mem_expandeVivos (origem : List (No n)) (vivos : List ℕ) (i : ℕ) :
    i ∈ expandeVivos origem vivos ↔
      i ∈ vivos ∨ ∃ j, j ∈ vivos ∧ i ∈ filhosLista (leituraNo origem j) := by
  simp [expandeVivos]

/-- A expansão não tem duplicatas. -/
theorem expandeVivos_nodup (origem : List (No n)) (vivos : List ℕ) :
    (expandeVivos origem vivos).Nodup := by
  exact List.nodup_dedup _

/-- A validade de um nó limita todos os membros da sua lista de filhos. -/
theorem filhosLista_validos {no : No n} {j : ℕ} (h : filhosID no j) {i : ℕ}
    (hi : i ∈ filhosLista no) : i < j := by
  cases no with
  | falso => simp [filhosLista] at hi
  | verdadeiro => simp [filhosLista] at hi
  | letra l => simp [filhosLista] at hi
  | e a b =>
      simp [filhosLista] at hi
      rcases hi with rfl | rfl
      · exact h.1
      · exact h.2
  | ou a b =>
      simp [filhosLista] at hi
      rcases hi with rfl | rfl
      · exact h.1
      · exact h.2

/-- Toda expansão de nós válidos continua dentro da tabela. -/
theorem expandeVivos_validos (origem : List (No n)) (hv : ValidaID origem) (vivos : List ℕ)
    (hb : ∀ i ∈ vivos, i < origem.length) :
    ∀ i ∈ expandeVivos origem vivos, i < origem.length := by
  intro i hi
  rw [mem_expandeVivos] at hi
  rcases hi with hi | ⟨j, hj, hi⟩
  · exact hb i hi
  · have hj' : j < origem.length := hb j hj
    have hsome := List.getElem?_eq_getElem hj'
    have hleitura : leituraNo origem j = origem.get ⟨j, hj'⟩ := by
      simp [leituraNo, hsome]
    have hvalida : filhosID (leituraNo origem j) j := by
      rw [hleitura]
      exact hv j _ hsome
    exact (filhosLista_validos hvalida hi).trans hj'

/-- A expansão nunca diminui o número de nomes quando a entrada não tem duplicatas. -/
theorem expandeVivos_len_le (origem : List (No n)) (vivos : List ℕ) (hn : vivos.Nodup) :
    vivos.length ≤ (expandeVivos origem vivos).length := by
  have hsub : vivos.toFinset ⊆ (expandeVivos origem vivos).toFinset := by
    intro i hi
    apply List.mem_toFinset.mpr
    apply (mem_expandeVivos origem vivos i).mpr
    exact Or.inl (List.mem_toFinset.mp hi)
  have hc := Finset.card_le_card hsub
  simpa only [List.toFinset_card_of_nodup hn,
    List.toFinset_card_of_nodup (expandeVivos_nodup origem vivos)] using hc

/-- Uma lista sem duplicatas de IDs menores que `N` tem no máximo `N` entradas. -/
theorem lista_ids_tamanho_limitado (l : List ℕ) (n : ℕ) (hn : l.Nodup)
    (hb : ∀ i ∈ l, i < n) : l.length ≤ n := by
  have hsub : l.toFinset ⊆ Finset.range n := by
    intro i hi
    exact Finset.mem_range.mpr (hb i (List.mem_toFinset.mp hi))
  have hc := Finset.card_le_card hsub
  simpa only [List.toFinset_card_of_nodup hn, Finset.card_range] using hc

/-- Se a expansão conserva o tamanho, ela conserva exatamente os membros. -/
theorem expandeVivos_mesmo_tamanho_mem (origem : List (No n)) (vivos : List ℕ)
    (hn : vivos.Nodup) (hlen : (expandeVivos origem vivos).length = vivos.length) (i : ℕ) :
    i ∈ expandeVivos origem vivos ↔ i ∈ vivos := by
  constructor
  · intro hi
    by_contra hnot
    have hsub : vivos.toFinset ⊆ (expandeVivos origem vivos).toFinset := by
      intro j hj
      apply List.mem_toFinset.mpr
      exact (mem_expandeVivos origem vivos j).mpr (Or.inl (List.mem_toFinset.mp hj))
    have hne : vivos.toFinset ≠ (expandeVivos origem vivos).toFinset := by
      intro heq
      have hi' : i ∈ vivos := by
        apply List.mem_toFinset.mp
        rw [heq]
        exact List.mem_toFinset.mpr hi
      exact hnot hi'
    have hss := Finset.ssubset_iff_subset_ne.mpr ⟨hsub, hne⟩
    have hcard := Finset.card_lt_card hss
    rw [List.toFinset_card_of_nodup hn,
      List.toFinset_card_of_nodup (expandeVivos_nodup origem vivos), hlen] at hcard
    exact (Nat.lt_irrefl _ hcard)
  · intro hi
    exact (mem_expandeVivos origem vivos i).mpr (Or.inl hi)

/-- Quando a expansão não cresce, os filhos de todos os vivos já estão presentes. -/
theorem fechado_de_expansao_mesmo_tamanho (origem : List (No n)) (vivos : List ℕ)
    (hn : vivos.Nodup) (hlen : (expandeVivos origem vivos).length = vivos.length) :
    Fechado vivos origem := by
  intro i no hi hsome
  cases no with
  | falso => trivial
  | verdadeiro => trivial
  | letra l => trivial
  | e a b =>
      have ha : a ∈ vivos := by
        have hk : a ∈ filhosLista (leituraNo origem i) := by
          simp [leituraNo, hsome, filhosLista]
        have he : a ∈ expandeVivos origem vivos :=
          (mem_expandeVivos origem vivos a).mpr (Or.inr ⟨i, hi, hk⟩)
        exact (expandeVivos_mesmo_tamanho_mem origem vivos hn hlen a).mp he
      have hb : b ∈ vivos := by
        have hk : b ∈ filhosLista (leituraNo origem i) := by
          simp [leituraNo, hsome, filhosLista]
        have he : b ∈ expandeVivos origem vivos :=
          (mem_expandeVivos origem vivos b).mpr (Or.inr ⟨i, hi, hk⟩)
        exact (expandeVivos_mesmo_tamanho_mem origem vivos hn hlen b).mp he
      exact ⟨ha, hb⟩
  | ou a b =>
      have ha : a ∈ vivos := by
        have hk : a ∈ filhosLista (leituraNo origem i) := by
          simp [leituraNo, hsome, filhosLista]
        have he : a ∈ expandeVivos origem vivos :=
          (mem_expandeVivos origem vivos a).mpr (Or.inr ⟨i, hi, hk⟩)
        exact (expandeVivos_mesmo_tamanho_mem origem vivos hn hlen a).mp he
      have hb : b ∈ vivos := by
        have hk : b ∈ filhosLista (leituraNo origem i) := by
          simp [leituraNo, hsome, filhosLista]
        have he : b ∈ expandeVivos origem vivos :=
          (mem_expandeVivos origem vivos b).mpr (Or.inr ⟨i, hi, hk⟩)
        exact (expandeVivos_mesmo_tamanho_mem origem vivos hn hlen b).mp he
      exact ⟨ha, hb⟩

/-- Coleta o fechamento por expansões que crescem estritamente até estabilizar. -/
def coletaVivos (origem : List (No n)) (hv : ValidaID origem) (vivos : List ℕ)
    (_hn : vivos.Nodup) (hb : ∀ i ∈ vivos, i < origem.length) : List ℕ :=
  if _h : (expandeVivos origem vivos).length = vivos.length then vivos
  else coletaVivos origem hv (expandeVivos origem vivos) (expandeVivos_nodup origem vivos)
    (expandeVivos_validos origem hv vivos hb)
termination_by origem.length - vivos.length
decreasing_by
  have hle := expandeVivos_len_le origem vivos _hn
  have hb' := expandeVivos_validos origem hv vivos hb
  have hbound := lista_ids_tamanho_limitado (expandeVivos origem vivos) origem.length
    (expandeVivos_nodup origem vivos) hb'
  have hlt : vivos.length < (expandeVivos origem vivos).length := by omega
  omega

/-- A coleta produz uma lista sem duplicatas, limitada pela tabela e fechada pelos filhos. -/
theorem coletaVivos_propriedades (origem : List (No n)) (hv : ValidaID origem) :
    ∀ (vivos : List ℕ) (hn : vivos.Nodup) (hb : ∀ i ∈ vivos, i < origem.length),
      let r := coletaVivos origem hv vivos hn hb
      r.Nodup ∧ (∀ i ∈ r, i < origem.length) ∧ Fechado r origem ∧ ∀ i, i ∈ vivos → i ∈ r := by
  intro vivos hn hb
  let P : List ℕ → Prop := fun v =>
    ∀ (hn : v.Nodup) (hb : ∀ i ∈ v, i < origem.length),
      let r := coletaVivos origem hv v hn hb
      r.Nodup ∧ (∀ i ∈ r, i < origem.length) ∧ Fechado r origem ∧ ∀ i, i ∈ v → i ∈ r
  have main : P vivos := by
    refine WellFounded.induction (measure (fun v : List ℕ => origem.length - v.length)).wf vivos ?_
    intro v ih hn hb
    unfold coletaVivos
    split
    · next hlen =>
        exact ⟨hn, hb, fechado_de_expansao_mesmo_tamanho origem v hn hlen, fun _ hi => hi⟩
    · next hlen =>
        have hle := expandeVivos_len_le origem v hn
        have hb' := expandeVivos_validos origem hv v hb
        have hbound := lista_ids_tamanho_limitado (expandeVivos origem v) origem.length
          (expandeVivos_nodup origem v) hb'
        have hlt : v.length < (expandeVivos origem v).length := by omega
        have hmedida : origem.length - (expandeVivos origem v).length < origem.length - v.length := by
          omega
        obtain ⟨hnod, hlim, hfech, hcont⟩ :=
          ih (expandeVivos origem v) hmedida (expandeVivos_nodup origem v) hb'
        exact ⟨hnod, hlim, hfech, fun i hi =>
          hcont i ((mem_expandeVivos origem v i).mpr (Or.inl hi))⟩
  exact main hn hb

/-- A compactação concreta preserva a avaliação de toda raiz viva. -/
theorem avaliaID_compactacaoDosVivos {origem : List (No n)} {vivos : List ℕ}
    (hf : Fechado vivos origem) (x : Fin n → Bool) (hv : ValidaID origem)
    (f i : ℕ) (hi : i < origem.length) (hivi : i ∈ vivos) (hcomb : i < f) :
    avaliaID (compactacaoDosVivos vivos origem) x f (indiceNat i vivos) = avaliaID origem x f i := by
  exact avaliaID_reindexa_vivos _ (reindexa_compactacaoDosVivos vivos origem) hf x hv f i hi hivi hcomb

/-- Coleta o fechamento a partir de uma lista de raízes, deduplicada antes da primeira expansão. -/
def coletaDasRaizes (origem : List (No n)) (hv : ValidaID origem) (raizes : List ℕ)
    (hb : ∀ i ∈ raizes, i < origem.length) : List ℕ :=
  coletaVivos origem hv raizes.dedup (List.nodup_dedup _) (by
    intro i hi
    exact hb i (by simpa using hi))

/-- A coleta das raízes é nodup, limitada, fechada e contém todas as raízes. -/
theorem coletaDasRaizes_propriedades (origem : List (No n)) (hv : ValidaID origem) (raizes : List ℕ)
    (hb : ∀ i ∈ raizes, i < origem.length) :
    let r := coletaDasRaizes origem hv raizes hb
    r.Nodup ∧ (∀ i ∈ r, i < origem.length) ∧ Fechado r origem ∧ ∀ i, i ∈ raizes → i ∈ r := by
  obtain ⟨hn, hlim, hfech, hcont⟩ := coletaVivos_propriedades origem hv raizes.dedup
    (List.nodup_dedup _) (by
      intro i hi
      exact hb i (by simpa using hi))
  exact ⟨hn, hlim, hfech, fun i hi => hcont i (by simpa using hi)⟩

/-- Compactação completa a partir das raízes. -/
def compactacaoDasRaizes (origem : List (No n)) (hv : ValidaID origem) (raizes : List ℕ)
    (hb : ∀ i ∈ raizes, i < origem.length) : List (No n) :=
  compactacaoDosVivos (coletaDasRaizes origem hv raizes hb) origem

/-- A compactação a partir das raízes preserva a avaliação de cada uma delas. -/
theorem avaliaID_compactacaoDasRaizes (origem : List (No n)) (hv : ValidaID origem) (raizes : List ℕ)
    (hb : ∀ i ∈ raizes, i < origem.length) (x : Fin n → Bool) (f i : ℕ)
    (hi : i ∈ raizes) (hcomb : i < f) :
    avaliaID (compactacaoDasRaizes origem hv raizes hb) x f
      (indiceNat i (coletaDasRaizes origem hv raizes hb)) = avaliaID origem x f i := by
  have hp := coletaDasRaizes_propriedades origem hv raizes hb
  exact avaliaID_compactacaoDosVivos hp.2.2.1 x hv f i (hb i hi) (hp.2.2.2 i hi) hcomb

/-- A compactação a partir das raízes nunca excede o tamanho da origem. -/
theorem compactacaoDasRaizes_nao_aumenta (origem : List (No n)) (hv : ValidaID origem) (raizes : List ℕ)
    (hb : ∀ i ∈ raizes, i < origem.length) :
    (compactacaoDasRaizes origem hv raizes hb).length ≤ origem.length := by
  have hp := coletaDasRaizes_propriedades origem hv raizes hb
  unfold compactacaoDasRaizes
  rw [compactacaoDosVivos_tamanho]
  exact lista_ids_tamanho_limitado _ origem.length hp.1 hp.2.1

/-- Congruência de `List.all` por igualdade pontual nos membros. -/
theorem all_eq_of_pointwise {α : Type} (f g : α → Bool) (l : List α)
    (h : ∀ a ∈ l, f a = g a) : l.all f = l.all g := by
  induction l with
  | nil => rfl
  | cons a l ih =>
      simp only [List.all_cons]
      rw [h a (by simp), ih (fun x hx => h x (by simp [hx]))]

/-- A posição de um natural presente é um índice válido na lista. -/
theorem indiceNat_limite (i : ℕ) (t : List ℕ) (h : i ∈ t) : indiceNat i t < t.length := by
  induction t with
  | nil => simp at h
  | cons a as ih =>
      by_cases ha : a = i
      · subst a
        simp [indiceNat]
      · have h' : i ∈ as := by
          simp only [List.mem_cons] at h
          rcases h with h | h
          · exact (ha h.symm).elim
          · exact h
        simp only [indiceNat, ha, if_false, List.length_cons]
        have hi := ih h'
        omega

/-- Leitura conjunta de raízes pendentes com um combustível comum. -/
def avaliaRaizesCom (f : ℕ) (t : List (No n)) (x : Fin n → Bool) (raizes : List ℕ) : Bool :=
  raizes.all fun i => (avaliaID t x f i).getD false

/-- A compactação preserva a leitura conjunta das raízes pendentes. -/
theorem avaliaRaizes_compactacao (origem : List (No n)) (hv : ValidaID origem) (raizes : List ℕ)
    (hb : ∀ i ∈ raizes, i < origem.length) (x : Fin n → Bool) (f : ℕ)
    (hf : ∀ i ∈ raizes, i < f) :
    avaliaRaizesCom f (compactacaoDasRaizes origem hv raizes hb) x
      (raizes.map fun i => indiceNat i (coletaDasRaizes origem hv raizes hb)) =
      avaliaRaizesCom f origem x raizes := by
  unfold avaliaRaizesCom
  rw [List.all_map]
  apply all_eq_of_pointwise
  intro i hi
  simp only [Function.comp_def]
  rw [avaliaID_compactacaoDasRaizes origem hv raizes hb x f i hi (hf i hi)]

/-- As raízes mapeadas são índices válidos na tabela compactada. -/
theorem raizesCompactadas_validas (origem : List (No n)) (hv : ValidaID origem) (raizes : List ℕ)
    (hb : ∀ i ∈ raizes, i < origem.length) :
    ∀ j ∈ (raizes.map fun i => indiceNat i (coletaDasRaizes origem hv raizes hb)),
      j < (compactacaoDasRaizes origem hv raizes hb).length := by
  intro j hj
  obtain ⟨i, hi, rfl⟩ := List.mem_map.mp hj
  have hp := coletaDasRaizes_propriedades origem hv raizes hb
  have hpos := indiceNat_limite i (coletaDasRaizes origem hv raizes hb) (hp.2.2.2 i hi)
  simpa [compactacaoDasRaizes, compactacaoDosVivos_tamanho] using hpos

/-- Estado de fatores pendentes: tabela, raízes e prova de que elas existem. -/
structure EstadoPendente (n : ℕ) where
  tabela : List (No n)
  raizes : List ℕ
  hb : ∀ i ∈ raizes, i < tabela.length

/-- Compacta os fatores pendentes, preservando os IDs das raízes pelo mapa da coleta. -/
def compactaPendente (s : EstadoPendente n) (hv : ValidaID s.tabela) : EstadoPendente n :=
  { tabela := compactacaoDasRaizes s.tabela hv s.raizes s.hb
    raizes := s.raizes.map fun i => indiceNat i (coletaDasRaizes s.tabela hv s.raizes s.hb)
    hb := raizesCompactadas_validas s.tabela hv s.raizes s.hb }

/-- Leitura conjunta de um estado pendente. -/
def avaliaPendente (f : ℕ) (s : EstadoPendente n) (x : Fin n → Bool) : Bool :=
  avaliaRaizesCom f s.tabela x s.raizes

/-- A transição de compactação preserva a leitura conjunta dos pendentes. -/
theorem avaliaPendente_compacta (s : EstadoPendente n) (hv : ValidaID s.tabela)
    (x : Fin n → Bool) (f : ℕ) (hf : ∀ i ∈ s.raizes, i < f) :
    avaliaPendente f (compactaPendente s hv) x = avaliaPendente f s x := by
  exact avaliaRaizes_compactacao s.tabela hv s.raizes s.hb x f hf

/-- Restrição de um ID por uma letra, usando interning e combustível estrutural. -/
def restringeID (t : List (No n)) (v : Fin n) (b : Bool) : ℕ → ℕ → List (No n) × ℕ
  | 0, i => (t, i)
  | fuel + 1, i =>
      match t[i]? with
      | none => (t, i)
      | some no =>
          match no with
          | .falso => (t, i)
          | .verdadeiro => (t, i)
          | .letra l =>
              if l.var = v then
                internoNo (if b = l.pos then .verdadeiro else .falso) t
              else (t, i)
          | .e a c =>
              let ra : List (No n) × ℕ := restringeID t v b fuel a
              let rc : List (No n) × ℕ := restringeID ra.1 v b fuel c
              internoNo (.e ra.2 rc.2) rc.1
          | .ou a c =>
              let ra : List (No n) × ℕ := restringeID t v b fuel a
              let rc : List (No n) × ℕ := restringeID ra.1 v b fuel c
              internoNo (.ou ra.2 rc.2) rc.1

/-- Toda restrição válida produz tabela válida, extensão da origem e raiz válida. -/
theorem restringeID_propriedades (t : List (No n)) (hv : ValidaID t) (v : Fin n) (b : Bool) :
    ∀ (fuel i : ℕ), i < t.length → i < fuel →
      let r := restringeID t v b fuel i
      ValidaID r.1 ∧ Extensao t r.1 ∧ r.2 < r.1.length := by
  intro fuel
  induction fuel generalizing t with
  | zero => intro i hi hf; omega
  | succ fuel ih =>
      intro i hi hf
      cases h : t[i]? with
      | none =>
          have hs := List.getElem?_eq_getElem hi
          rw [h] at hs
          cases hs
      | some no =>
          cases no with
          | falso =>
              simpa [restringeID, h] using And.intro hv (And.intro (extensao_refl t) hi)
          | verdadeiro =>
              simpa [restringeID, h] using And.intro hv (And.intro (extensao_refl t) hi)
          | letra l =>
              by_cases hv' : l.var = v
              · simp only [restringeID, h, hv', if_true]
                exact ⟨internoNo_validaID _ _ hv (by split <;> trivial), internoNo_extensao _ _, internoNo_limite _ _⟩
              · simpa [restringeID, h, hv'] using And.intro hv (And.intro (extensao_refl t) hi)
          | e a c =>
              have hac : a < i ∧ c < i := hv i (No.e a c) h
              have ha : a < t.length := by omega
              have haf : a < fuel := by omega
              obtain ⟨hva, hea, hla⟩ := ih (t := t) (i := a) hv ha haf
              let ra : List (No n) × ℕ := restringeID t v b fuel a
              let rc : List (No n) × ℕ := restringeID ra.1 v b fuel c
              have hc : c < ra.1.length := by
                exact lt_of_lt_of_le (by omega) (extensao_length hea)
              have hcf : c < fuel := by omega
              obtain ⟨hvc, hec, hlc⟩ := ih (t := ra.1) (i := c) hva hc hcf
              have hparent : filhosID (No.e (n := n) ra.2 rc.2) rc.1.length := by
                exact ⟨lt_of_lt_of_le hla (extensao_length hec), hlc⟩
              have hout : ValidaID (internoNo (No.e (n := n) ra.2 rc.2) rc.1).1 ∧
                  Extensao t (internoNo (No.e (n := n) ra.2 rc.2) rc.1).1 ∧
                    (internoNo (No.e (n := n) ra.2 rc.2) rc.1).2 <
                      (internoNo (No.e (n := n) ra.2 rc.2) rc.1).1.length := by
                refine ⟨internoNo_validaID _ _ hvc hparent, ?_, internoNo_limite _ _⟩
                exact extensao_trans hea (extensao_trans hec (internoNo_extensao _ _))
              simpa [restringeID, h, ra, rc] using hout
          | ou a c =>
              have hac : a < i ∧ c < i := hv i (No.ou a c) h
              have ha : a < t.length := by omega
              have haf : a < fuel := by omega
              obtain ⟨hva, hea, hla⟩ := ih (t := t) (i := a) hv ha haf
              let ra : List (No n) × ℕ := restringeID t v b fuel a
              let rc : List (No n) × ℕ := restringeID ra.1 v b fuel c
              have hc : c < ra.1.length := by
                exact lt_of_lt_of_le (by omega) (extensao_length hea)
              have hcf : c < fuel := by omega
              obtain ⟨hvc, hec, hlc⟩ := ih (t := ra.1) (i := c) hva hc hcf
              have hparent : filhosID (No.ou (n := n) ra.2 rc.2) rc.1.length := by
                exact ⟨lt_of_lt_of_le hla (extensao_length hec), hlc⟩
              have hout : ValidaID (internoNo (No.ou (n := n) ra.2 rc.2) rc.1).1 ∧
                  Extensao t (internoNo (No.ou (n := n) ra.2 rc.2) rc.1).1 ∧
                    (internoNo (No.ou (n := n) ra.2 rc.2) rc.1).2 <
                      (internoNo (No.ou (n := n) ra.2 rc.2) rc.1).1.length := by
                refine ⟨internoNo_validaID _ _ hvc hparent, ?_, internoNo_limite _ _⟩
                exact extensao_trans hea (extensao_trans hec (internoNo_extensao _ _))
              simpa [restringeID, h, ra, rc] using hout

/-- A restrição por IDs lê exatamente a avaliação original com a letra atualizada. -/
theorem avaliaID_restringeID (t : List (No n)) (hv : ValidaID t) (v : Fin n) (b : Bool) :
    ∀ (fuel i : ℕ), i < t.length → i < fuel →
      let r := restringeID t v b fuel i
      ∀ (x : Fin n → Bool) (f : ℕ), i < f → r.2 < f →
        avaliaID r.1 x f r.2 = avaliaID t (Function.update x v b) f i := by
  intro fuel
  induction fuel generalizing t with
  | zero =>
      intro i hi hf
      dsimp only
      intro x f hif hrf
      omega
  | succ fuel ih =>
      intro i hi hf
      dsimp only
      intro x f hif hrf
      cases h : t[i]? with
      | none =>
          have hs := List.getElem?_eq_getElem hi
          rw [h] at hs
          cases hs
      | some no =>
          cases no with
          | falso => cases f <;> simp [restringeID, h, avaliaID]
          | verdadeiro => cases f <;> simp [restringeID, h, avaliaID]
          | letra l =>
              by_cases hv' : l.var = v
              · subst v
                cases f with
                | zero => omega
                | succ F =>
                    by_cases hb : b = l.pos <;>
                      simp [restringeID, h, avaliaID, internoNo_getElem?, Literal.vale, hb]
              · cases f <;> simp [restringeID, h, avaliaID, hv', Literal.vale]
          | e a c =>
              have hac : a < i ∧ c < i := hv i (No.e a c) h
              have ha : a < t.length := by omega
              have haf : a < fuel := by omega
              have hpra := restringeID_propriedades t hv v b fuel a ha haf
              let ra : List (No n) × ℕ := restringeID t v b fuel a
              let rc : List (No n) × ℕ := restringeID ra.1 v b fuel c
              let rf : List (No n) × ℕ := internoNo (No.e (n := n) ra.2 rc.2) rc.1
              have hva : ValidaID ra.1 := hpra.1
              have hc : c < ra.1.length := by
                exact lt_of_lt_of_le (by omega) (extensao_length hpra.2.1)
              have hcf : c < fuel := by omega
              have hprc := restringeID_propriedades ra.1 hva v b fuel c hc hcf
              have hvc : ValidaID rc.1 := hprc.1
              have hvf : ValidaID rf.1 := by
                apply internoNo_validaID _ _ hvc
                exact ⟨lt_of_lt_of_le hpra.2.2 (extensao_length hprc.2.1), hprc.2.2⟩
              have hroot : rf.1[rf.2]? = some (No.e ra.2 rc.2) := internoNo_getElem? _ _
              have hab : ra.2 < rf.2 ∧ rc.2 < rf.2 := hvf rf.2 _ hroot
              have hrf' : rf.2 < f := by simpa [rf, rc, ra, restringeID, h] using hrf
              have hextA : Extensao ra.1 rf.1 :=
                extensao_trans hprc.2.1 (internoNo_extensao _ _)
              have hextB : Extensao rc.1 rf.1 := internoNo_extensao _ _
              cases f with
              | zero => omega
              | succ F =>
                  have hia : avaliaID ra.1 x F ra.2 = avaliaID t (Function.update x v b) F a := by
                    exact ih t hv a ha haf x F (by omega) (by
                      change ra.2 < F
                      omega)
                  have hic : avaliaID rc.1 x F rc.2 = avaliaID ra.1 (Function.update x v b) F c := by
                    exact ih ra.1 hva c hc hcf x F (by omega) (by
                      change rc.2 < F
                      omega)
                  have hic0 := avaliaID_extensao hpra.2.1 (Function.update x v b) hv F c (by omega) (by omega)
                  have hleft0 := avaliaID_extensao hextA x hva F ra.2 hpra.2.2 (by omega)
                  have hright0 := avaliaID_extensao hextB x hvc F rc.2 hprc.2.2 (by omega)
                  have hleft : avaliaID rf.1 x F ra.2 = avaliaID t (Function.update x v b) F a :=
                    hleft0.trans hia
                  have hright : avaliaID rf.1 x F rc.2 = avaliaID t (Function.update x v b) F c :=
                    hright0.trans (hic.trans hic0)
                  simp only [restringeID, h]
                  change avaliaID rf.1 x (F + 1) rf.2 = avaliaID t (Function.update x v b) (F + 1) i
                  simp only [avaliaID, hroot, h]
                  rw [hleft, hright]
          | ou a c =>
              have hac : a < i ∧ c < i := hv i (No.ou a c) h
              have ha : a < t.length := by omega
              have haf : a < fuel := by omega
              have hpra := restringeID_propriedades t hv v b fuel a ha haf
              let ra : List (No n) × ℕ := restringeID t v b fuel a
              let rc : List (No n) × ℕ := restringeID ra.1 v b fuel c
              let rf : List (No n) × ℕ := internoNo (No.ou (n := n) ra.2 rc.2) rc.1
              have hva : ValidaID ra.1 := hpra.1
              have hc : c < ra.1.length := by
                exact lt_of_lt_of_le (by omega) (extensao_length hpra.2.1)
              have hcf : c < fuel := by omega
              have hprc := restringeID_propriedades ra.1 hva v b fuel c hc hcf
              have hvc : ValidaID rc.1 := hprc.1
              have hvf : ValidaID rf.1 := by
                apply internoNo_validaID _ _ hvc
                exact ⟨lt_of_lt_of_le hpra.2.2 (extensao_length hprc.2.1), hprc.2.2⟩
              have hroot : rf.1[rf.2]? = some (No.ou ra.2 rc.2) := internoNo_getElem? _ _
              have hab : ra.2 < rf.2 ∧ rc.2 < rf.2 := hvf rf.2 _ hroot
              have hrf' : rf.2 < f := by simpa [rf, rc, ra, restringeID, h] using hrf
              have hextA : Extensao ra.1 rf.1 :=
                extensao_trans hprc.2.1 (internoNo_extensao _ _)
              have hextB : Extensao rc.1 rf.1 := internoNo_extensao _ _
              cases f with
              | zero => omega
              | succ F =>
                  have hia : avaliaID ra.1 x F ra.2 = avaliaID t (Function.update x v b) F a := by
                    exact ih t hv a ha haf x F (by omega) (by
                      change ra.2 < F
                      omega)
                  have hic : avaliaID rc.1 x F rc.2 = avaliaID ra.1 (Function.update x v b) F c := by
                    exact ih ra.1 hva c hc hcf x F (by omega) (by
                      change rc.2 < F
                      omega)
                  have hic0 := avaliaID_extensao hpra.2.1 (Function.update x v b) hv F c (by omega) (by omega)
                  have hleft0 := avaliaID_extensao hextA x hva F ra.2 hpra.2.2 (by omega)
                  have hright0 := avaliaID_extensao hextB x hvc F rc.2 hprc.2.2 (by omega)
                  have hleft : avaliaID rf.1 x F ra.2 = avaliaID t (Function.update x v b) F a :=
                    hleft0.trans hia
                  have hright : avaliaID rf.1 x F rc.2 = avaliaID t (Function.update x v b) F c :=
                    hright0.trans (hic.trans hic0)
                  simp only [restringeID, h]
                  change avaliaID rf.1 x (F + 1) rf.2 = avaliaID t (Function.update x v b) (F + 1) i
                  simp only [avaliaID, hroot, h]
                  rw [hleft, hright]

/-- Disjunção de leituras opcionais, com a mesma forma usada pela avaliação dos nós. -/
def ouOpcao : Option Bool → Option Bool → Option Bool
  | a, b => a.bind fun va => b.map fun vb => va || vb

/-- Em uma tabela válida, quaisquer dois combustíveis maiores que o ID dão a mesma leitura. -/
theorem avaliaID_estavel (t : List (No n)) (x : Fin n → Bool) (hv : ValidaID t)
    (f g i : ℕ) (hf : i < f) (hg : i < g) :
    avaliaID t x f i = avaliaID t x g i := by
  induction f generalizing g i with
  | zero => omega
  | succ f ih =>
      cases g with
      | zero => omega
      | succ g =>
          cases h : t[i]? with
          | none => simp [avaliaID, h]
          | some no =>
              cases no with
              | falso => simp [avaliaID, h]
              | verdadeiro => simp [avaliaID, h]
              | letra l => simp [avaliaID, h]
              | e a b =>
                  have hab : a < i ∧ b < i := hv i (No.e a b) h
                  simp only [avaliaID, h]
                  rw [ih g a (by omega) (by omega), ih g b (by omega) (by omega)]
              | ou a b =>
                  have hab : a < i ∧ b < i := hv i (No.ou a b) h
                  simp only [avaliaID, h]
                  rw [ih g a (by omega) (by omega), ih g b (by omega) (by omega)]

/-- Eliminação existencial de um ID: disjunção das duas restrições, com interning. -/
def eliminaID (t : List (No n)) (v : Fin n) (fuel i : ℕ) : List (No n) × ℕ :=
  let a := restringeID t v false fuel i
  let b := restringeID a.1 v true fuel i
  internoNo (.ou a.2 b.2) b.1

/-- A eliminação existencial por IDs produz tabela válida, extensão e raiz válida. -/
theorem eliminaID_propriedades (t : List (No n)) (hv : ValidaID t) (v : Fin n) (fuel i : ℕ)
    (hi : i < t.length) (hf : i < fuel) :
    let r := eliminaID t v fuel i
    ValidaID r.1 ∧ Extensao t r.1 ∧ r.2 < r.1.length := by
  have h0 := restringeID_propriedades t hv v false fuel i hi hf
  let a : List (No n) × ℕ := restringeID t v false fuel i
  have hi' : i < a.1.length := lt_of_lt_of_le hi (extensao_length h0.2.1)
  have h1 := restringeID_propriedades a.1 h0.1 v true fuel i hi' hf
  let b : List (No n) × ℕ := restringeID a.1 v true fuel i
  have hparent : filhosID (No.ou (n := n) a.2 b.2) b.1.length := by
    exact ⟨lt_of_lt_of_le h0.2.2 (extensao_length h1.2.1), h1.2.2⟩
  refine ⟨internoNo_validaID _ _ h1.1 hparent, ?_, internoNo_limite _ _⟩
  exact extensao_trans h0.2.1 (extensao_trans h1.2.1 (internoNo_extensao _ _))

/-- A eliminação existencial por IDs é a disjunção das avaliações das duas faces. -/
theorem avaliaID_eliminaID (t : List (No n)) (hv : ValidaID t) (v : Fin n) (fuel i : ℕ)
    (hi : i < t.length) (hf : i < fuel) (x : Fin n → Bool) (f : ℕ)
    (hif : i + 1 < f) (hrf : (eliminaID t v fuel i).2 < f) :
    avaliaID (eliminaID t v fuel i).1 x f (eliminaID t v fuel i).2 =
      ouOpcao (avaliaID t (Function.update x v false) f i)
        (avaliaID t (Function.update x v true) f i) := by
  have h0 := restringeID_propriedades t hv v false fuel i hi hf
  let a : List (No n) × ℕ := restringeID t v false fuel i
  have hi' : i < a.1.length := lt_of_lt_of_le hi (extensao_length h0.2.1)
  have h1 := restringeID_propriedades a.1 h0.1 v true fuel i hi' hf
  let b : List (No n) × ℕ := restringeID a.1 v true fuel i
  let r : List (No n) × ℕ := internoNo (No.ou (n := n) a.2 b.2) b.1
  have hparent : filhosID (No.ou (n := n) a.2 b.2) b.1.length := by
    exact ⟨lt_of_lt_of_le h0.2.2 (extensao_length h1.2.1), h1.2.2⟩
  have hvr : ValidaID r.1 := internoNo_validaID _ _ h1.1 hparent
  have hroot : r.1[r.2]? = some (No.ou a.2 b.2) := internoNo_getElem? _ _
  have hab : a.2 < r.2 ∧ b.2 < r.2 := hvr r.2 _ hroot
  have hrf' : r.2 < f := by simpa [r, b, a, eliminaID] using hrf
  have hextA : Extensao a.1 r.1 := extensao_trans h1.2.1 (internoNo_extensao _ _)
  have hextB : Extensao b.1 r.1 := internoNo_extensao _ _
  cases f with
  | zero => omega
  | succ F =>
      have ha : avaliaID a.1 x F a.2 = avaliaID t (Function.update x v false) F i := by
        exact avaliaID_restringeID t hv v false fuel i hi hf x F (by omega) (by
          change a.2 < F
          omega)
      have hb : avaliaID b.1 x F b.2 = avaliaID a.1 (Function.update x v true) F i := by
        exact avaliaID_restringeID a.1 h0.1 v true fuel i hi' hf x F (by omega) (by
          change b.2 < F
          omega)
      have hb0 := avaliaID_extensao h0.2.1 (Function.update x v true) hv F i hi (by omega)
      have hleft0 := avaliaID_extensao hextA x h0.1 F a.2 h0.2.2 (by omega)
      have hright0 := avaliaID_extensao hextB x h1.1 F b.2 h1.2.2 (by omega)
      have hleft : avaliaID r.1 x F a.2 = avaliaID t (Function.update x v false) F i :=
        hleft0.trans ha
      have hright : avaliaID r.1 x F b.2 = avaliaID t (Function.update x v true) F i :=
        hright0.trans (hb.trans hb0)
      simp only [eliminaID]
      change avaliaID r.1 x (F + 1) r.2 = _
      conv_lhs => simp only [avaliaID, hroot]
      rw [hleft, hright]
      have hfalse := avaliaID_estavel t (Function.update x v false) hv (F + 1) F i (by omega) (by omega)
      have htrue := avaliaID_estavel t (Function.update x v true) hv (F + 1) F i (by omega) (by omega)
      rw [hfalse, htrue]
      rfl

/-- Uma leitura válida com combustível suficiente sempre produz um valor. -/
theorem avaliaID_presente (t : List (No n)) (x : Fin n → Bool) (hv : ValidaID t) :
    ∀ (f i : ℕ), i < t.length → i < f → ∃ v, avaliaID t x f i = some v := by
  intro f
  induction f with
  | zero => intro i hi hf; omega
  | succ f ih =>
      intro i hi hf
      cases h : t[i]? with
      | none =>
          have hs := List.getElem?_eq_getElem hi
          rw [h] at hs
          cases hs
      | some no =>
          cases no with
          | falso => exact ⟨false, by simp [avaliaID, h]⟩
          | verdadeiro => exact ⟨true, by simp [avaliaID, h]⟩
          | letra l => exact ⟨l.vale x, by simp [avaliaID, h]⟩
          | e a b =>
              have hab : a < i ∧ b < i := hv i (No.e a b) h
              obtain ⟨va, ha⟩ := ih a (by omega) (by omega)
              obtain ⟨vb, hb⟩ := ih b (by omega) (by omega)
              exact ⟨va && vb, by simp [avaliaID, h, ha, hb]⟩
          | ou a b =>
              have hab : a < i ∧ b < i := hv i (No.ou a b) h
              obtain ⟨va, ha⟩ := ih a (by omega) (by omega)
              obtain ⟨vb, hb⟩ := ih b (by omega) (by omega)
              exact ⟨va || vb, by simp [avaliaID, h, ha, hb]⟩

/-- A eliminação por IDs realiza exatamente o quantificador existencial booleano. -/
theorem avaliaID_eliminaID_existe (t : List (No n)) (hv : ValidaID t) (v : Fin n) (fuel i : ℕ)
    (hi : i < t.length) (hf : i < fuel) (x : Fin n → Bool) (f : ℕ)
    (hif : i + 1 < f) (hrf : (eliminaID t v fuel i).2 < f) :
    avaliaID (eliminaID t v fuel i).1 x f (eliminaID t v fuel i).2 = some true ↔
      ∃ b, avaliaID t (Function.update x v b) f i = some true := by
  obtain ⟨v0, h0⟩ := avaliaID_presente t (Function.update x v false) hv f i (by omega) (by omega)
  obtain ⟨v1, h1⟩ := avaliaID_presente t (Function.update x v true) hv f i (by omega) (by omega)
  rw [avaliaID_eliminaID t hv v fuel i hi hf x f hif hrf]
  simp [ouOpcao, h0, h1]

/-- Estabilidade da leitura de uma lista inteira quando ambos os combustíveis são suficientes. -/
theorem avaliaLista_estavel (t : List (No n)) (hv : ValidaID t) (x : Fin n → Bool)
    (f g : ℕ) (is : List ℕ) (hf : ∀ i ∈ is, i < f) (hg : ∀ i ∈ is, i < g) :
    (is.all fun i => (avaliaID t x f i).getD false) =
      (is.all fun i => (avaliaID t x g i).getD false) := by
  apply all_eq_of_pointwise
  intro i hi
  rw [avaliaID_estavel t x hv f g i (hf i hi) (hg i hi)]

/-- Junção de uma lista de IDs numa única raiz, com interning. -/
def juntaIDs (t : List (No n)) : List ℕ → List (No n) × ℕ
  | [] => internoNo .verdadeiro t
  | i :: is =>
      let r := juntaIDs t is
      internoNo (.e i r.2) r.1

/-- A junção produz tabela válida, extensão da origem e raiz válida. -/
theorem juntaIDs_propriedades (t : List (No n)) (hv : ValidaID t) :
    ∀ (is : List ℕ), (∀ i ∈ is, i < t.length) →
      let r := juntaIDs t is
      ValidaID r.1 ∧ Extensao t r.1 ∧ r.2 < r.1.length := by
  intro is
  induction is with
  | nil =>
      intro _
      exact ⟨internoNo_validaID _ _ hv trivial, internoNo_extensao _ _, internoNo_limite _ _⟩
  | cons i is ih =>
      intro hb
      have hb' : ∀ j ∈ is, j < t.length := by
        intro j hj
        exact hb j (List.mem_cons_of_mem _ hj)
      obtain ⟨hvr, he, hr⟩ := ih hb'
      let r : List (No n) × ℕ := juntaIDs t is
      have hi : i < r.1.length := lt_of_lt_of_le (hb i (by simp)) (extensao_length he)
      have hparent : filhosID (No.e (n := n) i r.2) r.1.length := ⟨hi, hr⟩
      refine ⟨internoNo_validaID _ _ hvr hparent, ?_, internoNo_limite _ _⟩
      exact extensao_trans he (internoNo_extensao _ _)

/-- A junção de IDs lê exatamente a conjunção das avaliações dos fatores. -/
theorem avaliaID_juntaIDs (t : List (No n)) (hv : ValidaID t) (is : List ℕ)
    (hb : ∀ i ∈ is, i < t.length) (x : Fin n → Bool) (f : ℕ)
    (hf : ∀ i ∈ is, i + 1 < f) (hrf : (juntaIDs t is).2 < f) :
    avaliaID (juntaIDs t is).1 x f (juntaIDs t is).2 =
      some (is.all fun i => (avaliaID t x f i).getD false) := by
  induction is with
  | nil =>
      cases f with
      | zero => omega
      | succ F => simp [juntaIDs, avaliaID, internoNo_getElem?]
  | cons i is ih =>
      have hb' : ∀ j ∈ is, j < t.length := by
        intro j hj
        exact hb j (List.mem_cons_of_mem _ hj)
      have hpr := juntaIDs_propriedades t hv is hb'
      let r : List (No n) × ℕ := juntaIDs t is
      let q : List (No n) × ℕ := internoNo (No.e (n := n) i r.2) r.1
      have hroot : q.1[q.2]? = some (No.e i r.2) := internoNo_getElem? _ _
      have hvr : ValidaID r.1 := hpr.1
      have hvq : ValidaID q.1 := by
        simpa [q, r, juntaIDs] using (juntaIDs_propriedades t hv (i :: is) hb).1
      have hab : i < q.2 ∧ r.2 < q.2 := hvq q.2 _ hroot
      have hrf' : q.2 < f := by simpa [q, r, juntaIDs] using hrf
      have hext : Extensao t q.1 := extensao_trans hpr.2.1 (internoNo_extensao _ _)
      cases f with
      | zero => omega
      | succ F =>
          have htail : avaliaID q.1 x F r.2 = some (is.all fun j => (avaliaID t x F j).getD false) := by
            have h0 := avaliaID_extensao (internoNo_extensao (No.e (n := n) i r.2) r.1)
              x hvr F r.2 hpr.2.2 (by omega)
            have h1 := ih hb' (by
              intro j hj
              exact hf j (List.mem_cons_of_mem _ hj)) (by
              change r.2 < F + 1
              omega)
            have h2 := avaliaID_estavel r.1 x hvr (F + 1) F r.2 (by omega) (by omega)
            rw [avaliaLista_estavel t hv x (F + 1) F is
              (by intro j hj; have hj' := hf j (List.mem_cons_of_mem _ hj); omega)
              (by intro j hj; have hj' := hf j (List.mem_cons_of_mem _ hj); omega)] at h1
            change avaliaID r.1 x (F + 1) r.2 = _ at h1
            exact h0.trans (h2.symm.trans h1)
          have hi0 := avaliaID_extensao hext x hv F i (hb i (by simp)) (by omega)
          simp only [juntaIDs]
          change avaliaID q.1 x (F + 1) q.2 = _
          conv_lhs => simp only [avaliaID, hroot]
          rw [hi0, htail]
          rw [avaliaLista_estavel t hv x (F + 1) F (i :: is)
            (by intro j hj; have hj' := hf j hj; omega)
            (by intro j hj; have hj' := hf j hj; omega)]
          obtain ⟨vi, hvi⟩ := avaliaID_presente t x hv F i (hb i (by simp)) (by omega)
          rw [hvi]
          simp only [List.all_cons]
          rw [hvi]
          rfl

/-- Referências relativas válidas: cada filho existe e fica estritamente antes do pai.
Os campos `a` e `b` são distâncias para trás; o filho do nó `i` está em `i - a` ou `i - b`. -/
def filhosAntes (no : No n) (i : ℕ) : Prop :=
  match no with
  | .e a b => 1 ≤ a ∧ a ≤ i ∧ 1 ≤ b ∧ b ≤ i
  | .ou a b => 1 ≤ a ∧ a ≤ i ∧ 1 ≤ b ∧ b ≤ i
  | _ => True

/-- Validade da tabela indexada. -/
def Valida (t : List (No n)) : Prop :=
  ∀ i no, t[i]? = some no → filhosAntes no i

/-- Avaliação por índices com combustível explícito. `none` indica falta de combustível ou índice inválido. -/
def avaliaNo (t : List (No n)) (x : Fin n → Bool) : ℕ → ℕ → Option Bool
  | 0, _ => none
  | fuel + 1, i =>
      match t[i]? with
      | none => none
      | some no =>
          match no with
          | .falso => some false
          | .verdadeiro => some true
          | .letra l => some (l.vale x)
          | .e a b =>
              (avaliaNo t x fuel (i - a)).bind fun va =>
                (avaliaNo t x fuel (i - b)).map fun vb => va && vb
          | .ou a b =>
              (avaliaNo t x fuel (i - a)).bind fun va =>
                (avaliaNo t x fuel (i - b)).map fun vb => va || vb

/-- Em tabela válida, qualquer combustível maior que o índice dá a mesma leitura. -/
theorem avaliaNo_estavel (t : List (No n)) (x : Fin n → Bool) (hv : Valida t)
    (f g i : ℕ) (hf : i < f) (hg : i < g) :
    avaliaNo t x f i = avaliaNo t x g i := by
  induction f generalizing g i with
  | zero => omega
  | succ f ih =>
      cases g with
      | zero => omega
      | succ g =>
          cases h : t[i]? with
          | none => simp [avaliaNo, h]
          | some no =>
              cases no with
              | falso => simp [avaliaNo, h]
              | verdadeiro => simp [avaliaNo, h]
              | letra l => simp [avaliaNo, h]
              | e a b =>
                  have hab : 1 ≤ a ∧ a ≤ i ∧ 1 ≤ b ∧ b ≤ i := hv i (No.e a b) h
                  simp only [avaliaNo, h]
                  rw [ih g (i - a) (by omega) (by omega), ih g (i - b) (by omega) (by omega)]
              | ou a b =>
                  have hab : 1 ≤ a ∧ a ≤ i ∧ 1 ≤ b ∧ b ≤ i := hv i (No.ou a b) h
                  simp only [avaliaNo, h]
                  rw [ih g (i - a) (by omega) (by omega), ih g (i - b) (by omega) (by omega)]

/-- Acrescentar um sufixo não muda a leitura de um nó válido do prefixo. -/
theorem avaliaNo_prefix (t u : List (No n)) (x : Fin n → Bool) (hv : Valida t)
    (f i : ℕ) (hi : i < t.length) (hf : i < f) :
    avaliaNo (t ++ u) x f i = avaliaNo t x f i := by
  induction f generalizing i with
  | zero => omega
  | succ f ih =>
      have ha := List.getElem?_append_left (l₂ := u) hi
      cases h : t[i]? with
      | none => simp [avaliaNo, ha, h]
      | some no =>
          cases no with
          | falso => simp [avaliaNo, ha, h]
          | verdadeiro => simp [avaliaNo, ha, h]
          | letra l => simp [avaliaNo, ha, h]
          | e a b =>
              have hab : 1 ≤ a ∧ a ≤ i ∧ 1 ≤ b ∧ b ≤ i := hv i (No.e a b) h
              simp only [avaliaNo, ha, h]
              rw [ih (i - a) (by omega) (by omega), ih (i - b) (by omega) (by omega)]
          | ou a b =>
              have hab : 1 ≤ a ∧ a ≤ i ∧ 1 ≤ b ∧ b ≤ i := hv i (No.ou a b) h
              simp only [avaliaNo, ha, h]
              rw [ih (i - a) (by omega) (by omega), ih (i - b) (by omega) (by omega)]

/-- Retirar um prefixo não muda a leitura de uma tabela válida com referências relativas. -/
theorem avaliaNo_sufixo (u t : List (No n)) (x : Fin n → Bool) (hv : Valida t)
    (f i : ℕ) (hi : i < t.length) (hf : u.length + i < f) :
    avaliaNo (u ++ t) x f (u.length + i) = avaliaNo t x f i := by
  induction f generalizing i with
  | zero => omega
  | succ f ih =>
      have ha := List.getElem?_append_right (l₂ := t) (show u.length ≤ u.length + i by omega)
      simp only [Nat.add_sub_cancel_left] at ha
      cases h : t[i]? with
      | none => simp [avaliaNo, ha, h]
      | some no =>
          cases no with
          | falso => simp [avaliaNo, ha, h]
          | verdadeiro => simp [avaliaNo, ha, h]
          | letra l => simp [avaliaNo, ha, h]
          | e a b =>
              have hab : 1 ≤ a ∧ a ≤ i ∧ 1 ≤ b ∧ b ≤ i := hv i (No.e a b) h
              simp only [avaliaNo, ha, h]
              have ha' : u.length + i - a = u.length + (i - a) := by omega
              have hb' : u.length + i - b = u.length + (i - b) := by omega
              rw [ha', hb', ih (i - a) (by omega) (by omega), ih (i - b) (by omega) (by omega)]
          | ou a b =>
              have hab : 1 ≤ a ∧ a ≤ i ∧ 1 ≤ b ∧ b ≤ i := hv i (No.ou a b) h
              simp only [avaliaNo, ha, h]
              have ha' : u.length + i - a = u.length + (i - a) := by omega
              have hb' : u.length + i - b = u.length + (i - b) := by omega
              rw [ha', hb', ih (i - a) (by omega) (by omega), ih (i - b) (by omega) (by omega)]

/-- Tabelas válidas podem ser concatenadas sem renumeração. -/
theorem valida_append {t u : List (No n)} (ht : Valida t) (hu : Valida u) :
    Valida (t ++ u) := by
  intro i no h
  by_cases hi : i < t.length
  · rw [List.getElem?_append_left hi] at h
    exact ht i no h
  · have hi' : t.length ≤ i := by omega
    rw [List.getElem?_append_right hi'] at h
    cases no with
    | falso => trivial
    | verdadeiro => trivial
    | letra l => trivial
    | e a b =>
        have hab : 1 ≤ a ∧ a ≤ i - t.length ∧ 1 ≤ b ∧ b ≤ i - t.length := hu _ _ h
        exact ⟨hab.1, by omega, hab.2.2.1, by omega⟩
    | ou a b =>
        have hab : 1 ≤ a ∧ a ≤ i - t.length ∧ 1 ≤ b ∧ b ≤ i - t.length := hu _ _ h
        exact ⟨hab.1, by omega, hab.2.2.1, by omega⟩

/-- Um pai pode ser acrescentado quando suas referências relativas cabem na tabela anterior. -/
theorem valida_snoc {t : List (No n)} {no : No n}
    (ht : Valida t) (hno : filhosAntes no t.length) : Valida (t ++ [no]) := by
  intro i no' h
  by_cases hi : i < t.length
  · rw [List.getElem?_append_left hi] at h
    exact ht i no' h
  · by_cases hieq : i = t.length
    · subst i
      rw [List.getElem?_append_right (Nat.le_refl _), Nat.sub_self] at h
      simp at h
      subst no'
      exact hno
    · have hgt : t.length < i := by omega
      rw [List.getElem?_append_right (by omega : t.length ≤ i)] at h
      have hnone : ([no] : List (No n))[i - t.length]? = none := by
        apply List.getElem?_eq_none
        simp only [List.length_singleton]
        omega
      rw [hnone] at h
      cases h

/-- Compilador em pós-ordem. O pai guarda a distância até cada raiz; nenhum ramo é renumerado. -/
def compilaDAG : Dag n → List (No n)
  | .falso => [.falso]
  | .verdadeiro => [.verdadeiro]
  | .letra l => [.letra l]
  | .e a b => (compilaDAG a ++ compilaDAG b) ++ [No.e ((compilaDAG b).length + 1) 1]
  | .ou a b => (compilaDAG a ++ compilaDAG b) ++ [No.ou ((compilaDAG b).length + 1) 1]

/-- Toda compilação produz ao menos um nó. -/
theorem compilaDAG_pos (d : Dag n) : 0 < (compilaDAG d).length := by
  cases d <;> simp [compilaDAG]

/-- Toda compilação produz uma tabela válida. -/
theorem compilaDAG_valida (d : Dag n) : Valida (compilaDAG d) := by
  induction d with
  | falso =>
      intro i no h
      cases i with
      | zero =>
          simp [compilaDAG] at h
          subst no
          trivial
      | succ i => simp [compilaDAG] at h
  | verdadeiro =>
      intro i no h
      cases i with
      | zero =>
          simp [compilaDAG] at h
          subst no
          trivial
      | succ i => simp [compilaDAG] at h
  | letra l =>
      intro i no h
      cases i with
      | zero =>
          simp [compilaDAG] at h
          subst no
          trivial
      | succ i => simp [compilaDAG] at h
  | e a b iha ihb =>
      let A := compilaDAG a
      let B := compilaDAG b
      have ha : 0 < A.length := compilaDAG_pos a
      have hb : 0 < B.length := compilaDAG_pos b
      change Valida ((A ++ B) ++ [No.e (B.length + 1) 1])
      refine valida_snoc (valida_append iha ihb) ?_
      simp only [filhosAntes, List.length_append]
      omega
  | ou a b iha ihb =>
      let A := compilaDAG a
      let B := compilaDAG b
      have ha : 0 < A.length := compilaDAG_pos a
      have hb : 0 < B.length := compilaDAG_pos b
      change Valida ((A ++ B) ++ [No.ou (B.length + 1) 1])
      refine valida_snoc (valida_append iha ihb) ?_
      simp only [filhosAntes, List.length_append]
      omega

/-- A raiz compilada tem exatamente a leitura do DAG original. -/
theorem avalia_compilaDAG (x : Fin n → Bool) (d : Dag n) :
    avaliaNo (compilaDAG d) x ((compilaDAG d).length + 1) ((compilaDAG d).length - 1) =
      some (avalia x d) := by
  induction d with
  | falso => rfl
  | verdadeiro => rfl
  | letra l => rfl
  | e a b iha ihb =>
      let A := compilaDAG a
      let B := compilaDAG b
      let T := (A ++ B) ++ [No.e (B.length + 1) 1]
      have ha : 0 < A.length := compilaDAG_pos a
      have hb : 0 < B.length := compilaDAG_pos b
      have hvA : Valida A := compilaDAG_valida a
      have hvB : Valida B := compilaDAG_valida b
      have iha' : avaliaNo A x (A.length + 1) (A.length - 1) = some (avalia x a) := by
        simpa [A] using iha
      have ihb' : avaliaNo B x (B.length + 1) (B.length - 1) = some (avalia x b) := by
        simpa [B] using ihb
      have hlen : T.length = A.length + B.length + 1 := by simp [T, Nat.add_assoc]
      have hroot : T.length - 1 = A.length + B.length := by omega
      have hget : T[A.length + B.length]? = some (No.e (B.length + 1) 1) := by
        dsimp [T]
        rw [List.getElem?_append_right (show (A ++ B).length ≤ A.length + B.length by simp),
          List.length_append, Nat.sub_self]
        rfl
      have hleft : avaliaNo T x T.length (A.length - 1) = some (avalia x a) := by
        have h0 := avaliaNo_prefix A (B ++ [No.e (B.length + 1) 1]) x hvA
          T.length (A.length - 1) (by omega) (by omega)
        have h1 := avaliaNo_estavel A x hvA T.length (A.length + 1) (A.length - 1)
          (by omega) (by omega)
        calc
          avaliaNo T x T.length (A.length - 1) =
              avaliaNo A x T.length (A.length - 1) := by
            simpa [T, List.append_assoc] using h0
          _ = avaliaNo A x (A.length + 1) (A.length - 1) := h1
          _ = some (avalia x a) := iha'
      have hright : avaliaNo T x T.length (A.length + (B.length - 1)) = some (avalia x b) := by
        have h0 := avaliaNo_prefix (A ++ B) [No.e (B.length + 1) 1] x
          (valida_append hvA hvB) T.length (A.length + (B.length - 1)) (by simp; omega) (by omega)
        have h1 := avaliaNo_sufixo A B x hvB T.length (B.length - 1) (by omega) (by omega)
        have h2 := avaliaNo_estavel B x hvB T.length (B.length + 1) (B.length - 1)
          (by omega) (by omega)
        calc
          avaliaNo T x T.length (A.length + (B.length - 1)) =
              avaliaNo (A ++ B) x T.length (A.length + (B.length - 1)) := by
            simpa [T] using h0
          _ = avaliaNo B x T.length (B.length - 1) := h1
          _ = avaliaNo B x (B.length + 1) (B.length - 1) := h2
          _ = some (avalia x b) := ihb'
      change avaliaNo T x (T.length + 1) (T.length - 1) = some (avalia x a && avalia x b)
      rw [hroot]
      simp only [avaliaNo, hget]
      have hl : A.length + B.length - (B.length + 1) = A.length - 1 := by omega
      have hr : A.length + B.length - 1 = A.length + (B.length - 1) := by omega
      rw [hl, hr, hleft, hright]
      rfl
  | ou a b iha ihb =>
      let A := compilaDAG a
      let B := compilaDAG b
      let T := (A ++ B) ++ [No.ou (B.length + 1) 1]
      have ha : 0 < A.length := compilaDAG_pos a
      have hb : 0 < B.length := compilaDAG_pos b
      have hvA : Valida A := compilaDAG_valida a
      have hvB : Valida B := compilaDAG_valida b
      have iha' : avaliaNo A x (A.length + 1) (A.length - 1) = some (avalia x a) := by
        simpa [A] using iha
      have ihb' : avaliaNo B x (B.length + 1) (B.length - 1) = some (avalia x b) := by
        simpa [B] using ihb
      have hlen : T.length = A.length + B.length + 1 := by simp [T, Nat.add_assoc]
      have hroot : T.length - 1 = A.length + B.length := by omega
      have hget : T[A.length + B.length]? = some (No.ou (B.length + 1) 1) := by
        dsimp [T]
        rw [List.getElem?_append_right (show (A ++ B).length ≤ A.length + B.length by simp),
          List.length_append, Nat.sub_self]
        rfl
      have hleft : avaliaNo T x T.length (A.length - 1) = some (avalia x a) := by
        have h0 := avaliaNo_prefix A (B ++ [No.ou (B.length + 1) 1]) x hvA
          T.length (A.length - 1) (by omega) (by omega)
        have h1 := avaliaNo_estavel A x hvA T.length (A.length + 1) (A.length - 1)
          (by omega) (by omega)
        calc
          avaliaNo T x T.length (A.length - 1) =
              avaliaNo A x T.length (A.length - 1) := by
            simpa [T, List.append_assoc] using h0
          _ = avaliaNo A x (A.length + 1) (A.length - 1) := h1
          _ = some (avalia x a) := iha'
      have hright : avaliaNo T x T.length (A.length + (B.length - 1)) = some (avalia x b) := by
        have h0 := avaliaNo_prefix (A ++ B) [No.ou (B.length + 1) 1] x
          (valida_append hvA hvB) T.length (A.length + (B.length - 1)) (by simp; omega) (by omega)
        have h1 := avaliaNo_sufixo A B x hvB T.length (B.length - 1) (by omega) (by omega)
        have h2 := avaliaNo_estavel B x hvB T.length (B.length + 1) (B.length - 1)
          (by omega) (by omega)
        calc
          avaliaNo T x T.length (A.length + (B.length - 1)) =
              avaliaNo (A ++ B) x T.length (A.length + (B.length - 1)) := by
            simpa [T] using h0
          _ = avaliaNo B x T.length (B.length - 1) := h1
          _ = avaliaNo B x (B.length + 1) (B.length - 1) := h2
          _ = some (avalia x b) := ihb'
      change avaliaNo T x (T.length + 1) (T.length - 1) = some (avalia x a || avalia x b)
      rw [hroot]
      simp only [avaliaNo, hget]
      have hl : A.length + B.length - (B.length + 1) = A.length - 1 := by omega
      have hr : A.length + B.length - 1 = A.length + (B.length - 1) := by omega
      rw [hl, hr, hleft, hright]
      rfl

/-- Decisor SAT inteiramente compilado para nós com referências relativas. -/
def decideIndexado (f : CNF n) : Option Bool :=
  let d := eliminaListaCanonica (List.finRange n) (dagFormula f)
  avaliaNo (compilaDAG d) (fun _ => false) ((compilaDAG d).length + 1) ((compilaDAG d).length - 1)

/-- O decisor indexado é exatamente SAT. -/
theorem decideIndexado_e_sat (f : CNF n) : decideIndexado f = some true ↔ SAT f := by
  unfold decideIndexado
  rw [avalia_compilaDAG]
  simpa [decideDAGCanonica] using decideDAGCanonica_e_sat f

/-- Número de construtores do circuito. -/
def tamanho : Dag n → ℕ
  | .falso => 1
  | .verdadeiro => 1
  | .letra _ => 1
  | .e a b => tamanho a + tamanho b + 1
  | .ou a b => tamanho a + tamanho b + 1

/-- O compilador produz exatamente um nó por construtor. -/
theorem compilaDAG_tamanho (d : Dag n) : (compilaDAG d).length = tamanho d := by
  induction d with
  | falso => rfl
  | verdadeiro => rfl
  | letra l => rfl
  | e a b iha ihb => simp [compilaDAG, tamanho, iha, ihb, Nat.add_assoc]
  | ou a b iha ihb => simp [compilaDAG, tamanho, iha, ihb, Nat.add_assoc]

/-- Restringir uma letra nunca aumenta o circuito. -/
theorem tamanho_restringe (i : Fin n) (b : Bool) (d : Dag n) :
    tamanho (restringe i b d) ≤ tamanho d := by
  induction d with
  | falso => simp [restringe, tamanho]
  | verdadeiro => simp [restringe, tamanho]
  | letra l =>
      by_cases hi : l.var = i <;> by_cases hb : b = l.pos <;>
        simp [restringe, tamanho, hi, hb]
  | e a c iha ihc => simp only [restringe, tamanho]; omega
  | ou a c iha ihc => simp only [restringe, tamanho]; omega

/-- A conjunção canônica não excede o tamanho da conjunção comum. -/
theorem tamanho_eCanon (a b : Dag n) :
    tamanho (eCanon a b) ≤ tamanho a + tamanho b + 1 := by
  cases a <;> cases b <;> simp [eCanon, tamanho] <;> try split <;> simp_all [tamanho]
  all_goals omega

/-- A disjunção canônica não excede o tamanho da disjunção comum. -/
theorem tamanho_ouCanon (a b : Dag n) :
    tamanho (ouCanon a b) ≤ tamanho a + tamanho b + 1 := by
  cases a <;> cases b <;> simp [ouCanon, tamanho] <;> try split <;> simp_all [tamanho]
  all_goals omega

/-- A canonicalização nunca aumenta o circuito. -/
theorem tamanho_canon (d : Dag n) : tamanho (canon d) ≤ tamanho d := by
  induction d with
  | falso => simp [canon, tamanho]
  | verdadeiro => simp [canon, tamanho]
  | letra l => simp [canon, tamanho]
  | e a b iha ihb =>
      have h := tamanho_eCanon (canon a) (canon b)
      change tamanho (eCanon (canon a) (canon b)) ≤ tamanho a + tamanho b + 1
      omega
  | ou a b iha ihb =>
      have h := tamanho_ouCanon (canon a) (canon b)
      change tamanho (ouCanon (canon a) (canon b)) ≤ tamanho a + tamanho b + 1
      omega

/-- Uma eliminação canonicalizada no máximo duplica o circuito e acrescenta um nó. -/
theorem tamanho_eliminaCanon (i : Fin n) (d : Dag n) :
    tamanho (eliminaCanon i d) ≤ 2 * tamanho d + 1 := by
  have h0 := tamanho_restringe i false d
  have h1 := tamanho_restringe i true d
  have hc := tamanho_canon (elimina i d)
  change tamanho (canon (elimina i d)) ≤ 2 * tamanho d + 1
  have he : tamanho (elimina i d) =
    tamanho (restringe i false d) + tamanho (restringe i true d) + 1 := rfl
  omega

/-- Depois de `k` eliminações canônicas, a cota é `2^k · (tamanho inicial + 1)`. -/
theorem tamanho_eliminaListaCanonica (is : List (Fin n)) (d : Dag n) :
    tamanho (eliminaListaCanonica is d) ≤ 2 ^ is.length * (tamanho d + 1) := by
  induction is generalizing d with
  | nil => simp [eliminaListaCanonica]
  | cons i is ih =>
      calc
        tamanho (eliminaListaCanonica (i :: is) d) =
            tamanho (eliminaListaCanonica is (eliminaCanon i d)) := rfl
        _ ≤ 2 ^ is.length * (tamanho (eliminaCanon i d) + 1) := ih _
        _ ≤ 2 ^ is.length * (2 * (tamanho d + 1)) := by
          apply Nat.mul_le_mul_left
          have h := tamanho_eliminaCanon i d
          omega
        _ = 2 ^ (is.length + 1) * (tamanho d + 1) := by
          rw [pow_succ]
          ring

/-- Cota explícita do número de nós indexados depois de todas as eliminações. -/
theorem tabela_indexada_tamanho (f : CNF n) :
    (compilaDAG (eliminaListaCanonica (List.finRange n) (dagFormula f))).length ≤
      2 ^ n * (tamanho (dagFormula f) + 1) := by
  rw [compilaDAG_tamanho]
  simpa using tamanho_eliminaListaCanonica (List.finRange n) (dagFormula f)

/-- Um nó verdadeiro lê verdadeiro pelo índice zero. -/
example : avaliaNo ([No.verdadeiro] : List (No 0)) (fun x => Fin.elim0 x) 1 0 = some true := rfl

/-- Dois filhos por índices formam uma conjunção sem copiar os filhos. -/
example :
    avaliaNo ([No.verdadeiro, No.verdadeiro, No.e 2 1] : List (No 0))
      (fun x => Fin.elim0 x) 4 2 = some true := rfl

#print axioms TGLExt.ODAGDaEliminacao.dagFormula_sat
#print axioms TGLExt.ODAGDaEliminacao.avalia_elimina
#print axioms TGLExt.ODAGDaEliminacao.decideDAG_e_sat
#print axioms TGLExt.ODAGDaEliminacao.avalia_canon
#print axioms TGLExt.ODAGDaEliminacao.decideDAGCanonica_e_sat
#print axioms TGLExt.ODAGDaEliminacao.avalia_nomeia
#print axioms TGLExt.ODAGDaEliminacao.leituraNomeada_e_sat
#print axioms TGLExt.ODAGDaEliminacao.avaliaNo_estavel
#print axioms TGLExt.ODAGDaEliminacao.avalia_compilaDAG
#print axioms TGLExt.ODAGDaEliminacao.decideIndexado_e_sat
#print axioms TGLExt.ODAGDaEliminacao.internoDAG_extensao
#print axioms TGLExt.ODAGDaEliminacao.internoDAG_getElem?

/-- Avaliação da raiz internada, partindo da tabela vazia. -/
def avaliaRaizInternada (d : Dag n) (x : Fin n → Bool) : Option Bool :=
  let r := internoDAG d []
  avaliaID r.1 x (r.2 + 1) r.2

/-- A raiz internada lê exatamente o DAG fornecido. -/
theorem avaliaRaizInternada_correta (d : Dag n) (x : Fin n → Bool) :
    avaliaRaizInternada d x = some (avalia x d) := by
  unfold avaliaRaizInternada
  apply avalia_internoDAG
  · intro i no h
    simp at h
  · omega

/-- O decisor SAT pelo interning incremental do DAG final. -/
def decideInternado (f : CNF n) : Option Bool :=
  avaliaRaizInternada (eliminaListaCanonica (List.finRange n) (dagFormula f)) (fun _ => false)

/-- O decisor internado é exatamente SAT. -/
theorem decideInternado_e_sat (f : CNF n) : decideInternado f = some true ↔ SAT f := by
  unfold decideInternado
  rw [avaliaRaizInternada_correta]
  simpa [decideDAGCanonica] using decideDAGCanonica_e_sat f

#print axioms TGLExt.ODAGDaEliminacao.avalia_internoDAG
#print axioms TGLExt.ODAGDaEliminacao.decideInternado_e_sat

/-- Avaliação da raiz produzida pelo interning hash, partindo do estado vazio. -/
def avaliaRaizHash (d : Dag n) (x : Fin n → Bool) : Option Bool :=
  let r := internoDAGHash d inicialHash
  avaliaID r.1.tabela x (r.2 + 1) r.2

/-- A avaliação hash é a avaliação pela tabela de lista. -/
theorem avaliaRaizHash_e_lista (d : Dag n) (x : Fin n → Bool) :
    avaliaRaizHash d x = avaliaRaizInternada d x := by
  unfold avaliaRaizHash avaliaRaizInternada
  obtain ⟨ht, hi⟩ := internoDAGHash_e_internoDAG d inicialHash
  change (internoDAGHash d inicialHash).1.tabela = (internoDAG d []).1 at ht
  change (internoDAGHash d inicialHash).2 = (internoDAG d []).2 at hi
  dsimp only
  rw [ht, hi]

/-- A avaliação hash da raiz é a avaliação do DAG. -/
theorem avaliaRaizHash_correta (d : Dag n) (x : Fin n → Bool) :
    avaliaRaizHash d x = some (avalia x d) := by
  rw [avaliaRaizHash_e_lista]
  exact avaliaRaizInternada_correta d x

/-- O decisor SAT inteiramente internado por hash. -/
def decideHash (f : CNF n) : Option Bool :=
  avaliaRaizHash (eliminaListaCanonica (List.finRange n) (dagFormula f)) (fun _ => false)

/-- O decisor hash é exatamente SAT. -/
theorem decideHash_e_sat (f : CNF n) : decideHash f = some true ↔ SAT f := by
  unfold decideHash
  rw [avaliaRaizHash_correta]
  simpa [decideDAGCanonica] using decideDAGCanonica_e_sat f

#print axioms TGLExt.ODAGDaEliminacao.internoDAGHash_e_internoDAG
#print axioms TGLExt.ODAGDaEliminacao.decideHash_e_sat

/-- Forma da reindexação para uma raiz viva com o combustível padrão. -/
theorem avaliaID_raiz_reindexada (ρ : ℕ → ℕ) {origem destino : List (No n)}
    (hr : Reindexa ρ origem destino) (x : Fin n → Bool) (hv : ValidaID origem)
    (i : ℕ) (hi : i < origem.length) :
    avaliaID destino x (origem.length + 1) (ρ i) = avaliaID origem x (origem.length + 1) i := by
  exact avaliaID_reindexa ρ hr x hv (origem.length + 1) i hi (by omega)

#print axioms TGLExt.ODAGDaEliminacao.avaliaID_raiz_reindexada
#print axioms TGLExt.ODAGDaEliminacao.avaliaID_compactacaoDosVivos
#print axioms TGLExt.ODAGDaEliminacao.coletaVivos_propriedades
#print axioms TGLExt.ODAGDaEliminacao.avaliaID_compactacaoDasRaizes
#print axioms TGLExt.ODAGDaEliminacao.compactacaoDasRaizes_nao_aumenta
#print axioms TGLExt.ODAGDaEliminacao.avaliaPendente_compacta
#print axioms TGLExt.ODAGDaEliminacao.avaliaID_eliminaID_existe

/-- O suporte alcançável de um ID contém a variável quando alguma folha alcançada a contém.
O combustível zero não afirma ausência: este predicado só é usado com combustível maior que o ID. -/
def contemVarID (t : List (No n)) (v : Fin n) : ℕ → ℕ → Bool
  | 0, _ => false
  | fuel + 1, i =>
      match t[i]? with
      | none => false
      | some no =>
          match no with
          | .falso => false
          | .verdadeiro => false
          | .letra l => decide (l.var = v)
          | .e a b => contemVarID t v fuel a || contemVarID t v fuel b
          | .ou a b => contemVarID t v fuel a || contemVarID t v fuel b

/-- Fora do suporte, a leitura não depende do valor atribuído à variável. -/
theorem avaliaID_sem_variavel (t : List (No n)) (hv : ValidaID t) (v : Fin n) :
    ∀ (fuel i : ℕ), i < t.length → i < fuel → contemVarID t v fuel i = false →
      ∀ (x : Fin n → Bool) (b : Bool) (f : ℕ), i < f →
        avaliaID t (Function.update x v b) f i = avaliaID t x f i := by
  intro fuel
  induction fuel with
  | zero => intros; omega
  | succ fuel ih =>
      intro i hi hf hc x b f hif
      cases h : t[i]? with
      | none =>
          have hs := List.getElem?_eq_getElem hi
          rw [h] at hs
          cases hs
      | some no =>
          cases no with
          | falso => cases f <;> simp [avaliaID, h]
          | verdadeiro => cases f <;> simp [avaliaID, h]
          | letra l =>
              have hne : l.var ≠ v := by
                simpa [contemVarID, h] using hc
              cases f with
              | zero => omega
              | succ F => simp [avaliaID, h, Literal.vale, hne]
          | e a c =>
              have hac : a < i ∧ c < i := hv i (No.e a c) h
              have hc0 := hc
              simp [contemVarID, h] at hc0
              cases f with
              | zero => omega
              | succ F =>
                  have hia := ih a (by omega) (by omega) hc0.1 x b F (by omega)
                  have hic := ih c (by omega) (by omega) hc0.2 x b F (by omega)
                  simp only [avaliaID, h]
                  rw [hia, hic]
          | ou a c =>
              have hac : a < i ∧ c < i := hv i (No.ou a c) h
              have hc0 := hc
              simp [contemVarID, h] at hc0
              cases f with
              | zero => omega
              | succ F =>
                  have hia := ih a (by omega) (by omega) hc0.1 x b F (by omega)
                  have hic := ih c (by omega) (by omega) hc0.2 x b F (by omega)
                  simp only [avaliaID, h]
                  rw [hia, hic]

/-- Suporte computável com o combustível canônico de uma tabela válida. -/
def usaVariavel (t : List (No n)) (v : Fin n) (i : ℕ) : Bool :=
  contemVarID t v (t.length + 1) i

/-- Na forma canônica, um fator que não usa a variável é invariante sob sua atualização. -/
theorem avaliaID_usaVariavel_false (t : List (No n)) (hv : ValidaID t) (v : Fin n) (i : ℕ)
    (hi : i < t.length) (hc : usaVariavel t v i = false)
    (x : Fin n → Bool) (b : Bool) (f : ℕ) (hf : i < f) :
    avaliaID t (Function.update x v b) f i = avaliaID t x f i := by
  exact avaliaID_sem_variavel t hv v (t.length + 1) i hi (by omega) hc x b f hf

#print axioms TGLExt.ODAGDaEliminacao.avaliaID_sem_variavel
#print axioms TGLExt.ODAGDaEliminacao.avaliaID_usaVariavel_false

/-- Fatores que contêm a variável escolhida. -/
def dentroDaVariavel (t : List (No n)) (v : Fin n) (raizes : List ℕ) : List ℕ :=
  raizes.filter (usaVariavel t v)

/-- Fatores que não contêm a variável escolhida. -/
def foraDaVariavel (t : List (No n)) (v : Fin n) (raizes : List ℕ) : List ℕ :=
  raizes.filter (fun i => !usaVariavel t v i)

@[simp] theorem mem_dentroDaVariavel {t : List (No n)} {v : Fin n} {raizes : List ℕ} {i : ℕ} :
    i ∈ dentroDaVariavel t v raizes ↔ i ∈ raizes ∧ usaVariavel t v i = true := by
  simp [dentroDaVariavel]

@[simp] theorem mem_foraDaVariavel {t : List (No n)} {v : Fin n} {raizes : List ℕ} {i : ℕ} :
    i ∈ foraDaVariavel t v raizes ↔ i ∈ raizes ∧ usaVariavel t v i = false := by
  simp [foraDaVariavel]

/-- A leitura conjunta é verdadeira exatamente quando cada fator lê verdadeiro. -/
theorem avaliaRaizesCom_eq_true (f : ℕ) (t : List (No n)) (x : Fin n → Bool) (raizes : List ℕ) :
    avaliaRaizesCom f t x raizes = true ↔
      ∀ i ∈ raizes, (avaliaID t x f i).getD false = true := by
  simp [avaliaRaizesCom]

/-- A partição por suporte preserva a conjunção: original equivale a `fora ∧ dentro`. -/
theorem avaliaRaizesCom_particao (f : ℕ) (t : List (No n)) (x : Fin n → Bool)
    (v : Fin n) (raizes : List ℕ) :
    avaliaRaizesCom f t x raizes = true ↔
      avaliaRaizesCom f t x (foraDaVariavel t v raizes) = true ∧
        avaliaRaizesCom f t x (dentroDaVariavel t v raizes) = true := by
  rw [avaliaRaizesCom_eq_true, avaliaRaizesCom_eq_true, avaliaRaizesCom_eq_true]
  constructor
  · intro h
    exact ⟨fun i hi => h i (mem_foraDaVariavel.mp hi).1,
      fun i hi => h i (mem_dentroDaVariavel.mp hi).1⟩
  · intro h i hi
    cases hu : usaVariavel t v i with
    | false => exact h.1 i (mem_foraDaVariavel.mpr ⟨hi, hu⟩)
    | true => exact h.2 i (mem_dentroDaVariavel.mpr ⟨hi, hu⟩)

/-- Atualizar a variável não altera a leitura conjunta dos fatores de fora. -/
theorem avaliaRaizesCom_fora_update (t : List (No n)) (hv : ValidaID t) (v : Fin n)
    (raizes : List ℕ) (hb : ∀ i ∈ raizes, i < t.length)
    (x : Fin n → Bool) (b : Bool) (f : ℕ) (hf : ∀ i ∈ raizes, i < f) :
    avaliaRaizesCom f t (Function.update x v b) (foraDaVariavel t v raizes) =
      avaliaRaizesCom f t x (foraDaVariavel t v raizes) := by
  unfold avaliaRaizesCom
  apply all_eq_of_pointwise
  intro i hi
  obtain ⟨hir, hiv⟩ := mem_foraDaVariavel.mp hi
  rw [avaliaID_usaVariavel_false t hv v i (hb i hir) hiv x b f (hf i hir)]

#print axioms TGLExt.ODAGDaEliminacao.avaliaRaizesCom_particao
#print axioms TGLExt.ODAGDaEliminacao.avaliaRaizesCom_fora_update

/-- A conjunção de duas listas de fatores é a conjunção das duas leituras. -/
theorem avaliaRaizesCom_append_eq_true (f : ℕ) (t : List (No n)) (x : Fin n → Bool)
    (a b : List ℕ) :
    avaliaRaizesCom f t x (a ++ b) = true ↔
      avaliaRaizesCom f t x a = true ∧ avaliaRaizesCom f t x b = true := by
  simp [avaliaRaizesCom]

/-- Uma lista com um único fator lê verdadeiro exatamente quando sua leitura é `some true`. -/
theorem avaliaRaizesCom_singleton_eq_true (f : ℕ) (t : List (No n)) (x : Fin n → Bool) (i : ℕ) :
    avaliaRaizesCom f t x [i] = true ↔ avaliaID t x f i = some true := by
  cases h : avaliaID t x f i <;> simp [avaliaRaizesCom, h]

/-- Um passo da eliminação por suporte: conjunção dos fatores internos, projeção da variável
 e devolução dos fatores externos junto do residual. A validade é necessária para produzir IDs válidos. -/
def passoVariavel (s : EstadoPendente n) (hv : ValidaID s.tabela) (v : Fin n) : EstadoPendente n :=
  let j : List (No n) × ℕ := juntaIDs s.tabela (dentroDaVariavel s.tabela v s.raizes)
  have hd : ∀ i ∈ dentroDaVariavel s.tabela v s.raizes, i < s.tabela.length := by
    intro i hi
    exact s.hb i (mem_dentroDaVariavel.mp hi).1
  have hjp : ValidaID j.1 ∧ Extensao s.tabela j.1 ∧ j.2 < j.1.length := by
    simpa [j] using juntaIDs_propriedades s.tabela hv
      (dentroDaVariavel s.tabela v s.raizes) hd
  let e : List (No n) × ℕ := eliminaID j.1 v (j.2 + 1) j.2
  have hep : ValidaID e.1 ∧ Extensao j.1 e.1 ∧ e.2 < e.1.length := by
    simpa [e] using eliminaID_propriedades j.1 hjp.1 v (j.2 + 1) j.2 hjp.2.2 (by omega)
  { tabela := e.1
    raizes := foraDaVariavel s.tabela v s.raizes ++ [e.2]
    hb := by
      intro i hi
      rcases List.mem_append.mp hi with hi | hi
      · have hir := (mem_foraDaVariavel.mp hi).1
        exact lt_of_lt_of_le (s.hb i hir)
          (extensao_length (extensao_trans hjp.2.1 hep.2.1))
      · have hie : i = e.2 := by simpa using hi
        subst i
        exact hep.2.2 }

@[simp] theorem passoVariavel_tabela (s : EstadoPendente n) (hv : ValidaID s.tabela) (v : Fin n) :
    (passoVariavel s hv v).tabela =
      (eliminaID (juntaIDs s.tabela (dentroDaVariavel s.tabela v s.raizes)).1 v
        ((juntaIDs s.tabela (dentroDaVariavel s.tabela v s.raizes)).2 + 1)
        (juntaIDs s.tabela (dentroDaVariavel s.tabela v s.raizes)).2).1 := rfl

@[simp] theorem passoVariavel_raizes (s : EstadoPendente n) (hv : ValidaID s.tabela) (v : Fin n) :
    (passoVariavel s hv v).raizes =
      foraDaVariavel s.tabela v s.raizes ++
        [(eliminaID (juntaIDs s.tabela (dentroDaVariavel s.tabela v s.raizes)).1 v
          ((juntaIDs s.tabela (dentroDaVariavel s.tabela v s.raizes)).2 + 1)
          (juntaIDs s.tabela (dentroDaVariavel s.tabela v s.raizes)).2).2] := rfl

/-- O passo por suporte produz uma tabela válida. -/
theorem passoVariavel_validaID (s : EstadoPendente n) (hv : ValidaID s.tabela) (v : Fin n) :
    ValidaID (passoVariavel s hv v).tabela := by
  let j : List (No n) × ℕ := juntaIDs s.tabela (dentroDaVariavel s.tabela v s.raizes)
  have hd : ∀ i ∈ dentroDaVariavel s.tabela v s.raizes, i < s.tabela.length :=
    fun i hi => s.hb i (mem_dentroDaVariavel.mp hi).1
  have hjp := juntaIDs_propriedades s.tabela hv (dentroDaVariavel s.tabela v s.raizes) hd
  have hep := eliminaID_propriedades j.1 hjp.1 v (j.2 + 1) j.2 hjp.2.2 (by omega)
  simpa [passoVariavel, j] using hep.1

/-- O passo por suporte nunca diminui a tabela. -/
theorem passoVariavel_tamanho (s : EstadoPendente n) (hv : ValidaID s.tabela) (v : Fin n) :
    s.tabela.length ≤ (passoVariavel s hv v).tabela.length := by
  let j : List (No n) × ℕ := juntaIDs s.tabela (dentroDaVariavel s.tabela v s.raizes)
  have hd : ∀ i ∈ dentroDaVariavel s.tabela v s.raizes, i < s.tabela.length :=
    fun i hi => s.hb i (mem_dentroDaVariavel.mp hi).1
  have hjp := juntaIDs_propriedades s.tabela hv (dentroDaVariavel s.tabela v s.raizes) hd
  have hep := eliminaID_propriedades j.1 hjp.1 v (j.2 + 1) j.2 hjp.2.2 (by omega)
  have he : Extensao s.tabela (eliminaID j.1 v (j.2 + 1) j.2).1 :=
    extensao_trans hjp.2.1 hep.2.1
  simpa [passoVariavel, j] using extensao_length he

#print axioms TGLExt.ODAGDaEliminacao.passoVariavel_validaID
#print axioms TGLExt.ODAGDaEliminacao.passoVariavel_tamanho

/-- Correção do passo por suporte com um combustível comum suficiente para os estados. -/
theorem avaliaPendente_passoVariavel (s : EstadoPendente n) (hv : ValidaID s.tabela)
    (v : Fin n) (x : Fin n → Bool) (f : ℕ)
    (hf : ∀ i ∈ s.raizes, i + 1 < f)
    (hjf : (juntaIDs s.tabela (dentroDaVariavel s.tabela v s.raizes)).2 + 1 < f)
    (hef : (eliminaID (juntaIDs s.tabela (dentroDaVariavel s.tabela v s.raizes)).1 v
      ((juntaIDs s.tabela (dentroDaVariavel s.tabela v s.raizes)).2 + 1)
      (juntaIDs s.tabela (dentroDaVariavel s.tabela v s.raizes)).2).2 < f) :
    avaliaPendente f (passoVariavel s hv v) x = true ↔
      ∃ b, avaliaPendente f s (Function.update x v b) = true := by
  let j : List (No n) × ℕ := juntaIDs s.tabela (dentroDaVariavel s.tabela v s.raizes)
  let e : List (No n) × ℕ := eliminaID j.1 v (j.2 + 1) j.2
  have hd : ∀ i ∈ dentroDaVariavel s.tabela v s.raizes, i < s.tabela.length :=
    fun i hi => s.hb i (mem_dentroDaVariavel.mp hi).1
  have hjp := juntaIDs_propriedades s.tabela hv (dentroDaVariavel s.tabela v s.raizes) hd
  have hep := eliminaID_propriedades j.1 hjp.1 v (j.2 + 1) j.2 hjp.2.2 (by omega)
  have hext : Extensao s.tabela e.1 := extensao_trans hjp.2.1 hep.2.1
  have hf' : ∀ i ∈ s.raizes, i < f := by
    intro i hi
    have h := hf i hi
    omega
  have hjf' : j.2 + 1 < f := by simpa [j] using hjf
  have hef' : e.2 < f := by simpa [e, j] using hef
  change avaliaRaizesCom f e.1 x (foraDaVariavel s.tabela v s.raizes ++ [e.2]) = true ↔
    ∃ b, avaliaRaizesCom f s.tabela (Function.update x v b) s.raizes = true
  have hfora_ext : avaliaRaizesCom f e.1 x (foraDaVariavel s.tabela v s.raizes) =
      avaliaRaizesCom f s.tabela x (foraDaVariavel s.tabela v s.raizes) := by
    unfold avaliaRaizesCom
    apply all_eq_of_pointwise
    intro i hi
    have hir := (mem_foraDaVariavel.mp hi).1
    rw [avaliaID_extensao hext x hv f i (s.hb i hir) (hf' i hir)]
  have hfora_update (b : Bool) :
      avaliaRaizesCom f s.tabela (Function.update x v b) (foraDaVariavel s.tabela v s.raizes) =
        avaliaRaizesCom f s.tabela x (foraDaVariavel s.tabela v s.raizes) :=
    avaliaRaizesCom_fora_update s.tabela hv v s.raizes s.hb x b f hf'
  have hjunta (b : Bool) :
      avaliaID j.1 (Function.update x v b) f j.2 =
        some (avaliaRaizesCom f s.tabela (Function.update x v b)
          (dentroDaVariavel s.tabela v s.raizes)) := by
    have hj := avaliaID_juntaIDs s.tabela hv (dentroDaVariavel s.tabela v s.raizes) hd
      (Function.update x v b) f (fun i hi => hf i (mem_dentroDaVariavel.mp hi).1) (by omega)
    simpa only [avaliaRaizesCom, j] using hj
  have hetrue : avaliaID e.1 x f e.2 = some true ↔
      ∃ b, avaliaRaizesCom f s.tabela (Function.update x v b)
        (dentroDaVariavel s.tabela v s.raizes) = true := by
    have he := avaliaID_eliminaID_existe j.1 hjp.1 v (j.2 + 1) j.2 hjp.2.2 (by omega)
      x f hjf' hef'
    have he' : avaliaID e.1 x f e.2 = some true ↔
        ∃ b, avaliaID j.1 (Function.update x v b) f j.2 = some true := by
      simpa [e] using he
    rw [he']
    simp_rw [hjunta]
    simp
  rw [avaliaRaizesCom_append_eq_true, avaliaRaizesCom_singleton_eq_true, hfora_ext, hetrue]
  have hpart (b : Bool) :
      avaliaRaizesCom f s.tabela (Function.update x v b) s.raizes = true ↔
        avaliaRaizesCom f s.tabela x (foraDaVariavel s.tabela v s.raizes) = true ∧
          avaliaRaizesCom f s.tabela (Function.update x v b)
            (dentroDaVariavel s.tabela v s.raizes) = true := by
    rw [avaliaRaizesCom_particao, hfora_update b]
  constructor
  · rintro ⟨ha, b, hb⟩
    exact ⟨b, (hpart b).mpr ⟨ha, hb⟩⟩
  · rintro ⟨b, hb⟩
    obtain ⟨ha, hd⟩ := (hpart b).mp hb
    exact ⟨ha, b, hd⟩

/-- Leitura de um estado com o combustível canônico da sua própria tabela. -/
def leituraPendente (s : EstadoPendente n) (x : Fin n → Bool) : Bool :=
  avaliaPendente (s.tabela.length + 1) s x

/-- O passo por suporte realiza exatamente a eliminação existencial da variável na leitura conjunta. -/
theorem leituraPendente_passoVariavel (s : EstadoPendente n) (hv : ValidaID s.tabela)
    (v : Fin n) (x : Fin n → Bool) :
    leituraPendente (passoVariavel s hv v) x = true ↔
      ∃ b, leituraPendente s (Function.update x v b) = true := by
  let j : List (No n) × ℕ := juntaIDs s.tabela (dentroDaVariavel s.tabela v s.raizes)
  let e : List (No n) × ℕ := eliminaID j.1 v (j.2 + 1) j.2
  have hd : ∀ i ∈ dentroDaVariavel s.tabela v s.raizes, i < s.tabela.length :=
    fun i hi => s.hb i (mem_dentroDaVariavel.mp hi).1
  have hjp : ValidaID j.1 ∧ Extensao s.tabela j.1 ∧ j.2 < j.1.length := by
    simpa [j] using juntaIDs_propriedades s.tabela hv (dentroDaVariavel s.tabela v s.raizes) hd
  have hep : ValidaID e.1 ∧ Extensao j.1 e.1 ∧ e.2 < e.1.length := by
    simpa [e] using eliminaID_propriedades j.1 hjp.1 v (j.2 + 1) j.2 hjp.2.2 (by omega)
  have hext : Extensao s.tabela e.1 := extensao_trans hjp.2.1 hep.2.1
  let f : ℕ := (passoVariavel s hv v).tabela.length + 1
  have hfe : f = e.1.length + 1 := rfl
  have hf : ∀ i ∈ s.raizes, i + 1 < f := by
    intro i hi
    have hi0 := s.hb i hi
    have hlen := extensao_length hext
    omega
  have hjf : j.2 + 1 < f := by
    have hlen := extensao_length hep.2.1
    omega
  have hef : e.2 < f := by omega
  have hstep := avaliaPendente_passoVariavel s hv v x f hf
    (by simpa [j] using hjf) (by simpa [e, j] using hef)
  have hstable (b : Bool) :
      avaliaRaizesCom f s.tabela (Function.update x v b) s.raizes =
        avaliaRaizesCom (s.tabela.length + 1) s.tabela (Function.update x v b) s.raizes := by
    exact avaliaLista_estavel s.tabela hv (Function.update x v b) f (s.tabela.length + 1)
      s.raizes (fun i hi => by have h := hf i hi; omega)
        (fun i hi => by have h := s.hb i hi; omega)
  unfold leituraPendente
  simp only [avaliaPendente] at hstep ⊢
  simp_rw [hstable] at hstep
  exact hstep

#print axioms TGLExt.ODAGDaEliminacao.avaliaPendente_passoVariavel
#print axioms TGLExt.ODAGDaEliminacao.leituraPendente_passoVariavel

/-- Estado pendente acompanhado da validade global da sua tabela. -/
structure EstadoValido (n : ℕ) where
  estado : EstadoPendente n
  valida : ValidaID estado.tabela

/-- Um passo no tipo que transporta a validade necessária ao passo seguinte. -/
def passoValido (s : EstadoValido n) (v : Fin n) : EstadoValido n where
  estado := passoVariavel s.estado s.valida v
  valida := passoVariavel_validaID s.estado s.valida v

@[simp] theorem passoValido_estado (s : EstadoValido n) (v : Fin n) :
    (passoValido s v).estado = passoVariavel s.estado s.valida v := rfl

/-- Eliminação incremental por suporte, na ordem fornecida. -/
def iteraSuporte : List (Fin n) → EstadoValido n → EstadoValido n
  | [], s => s
  | v :: vs, s => iteraSuporte vs (passoValido s v)

/-- A iteração abre exatamente as variáveis da lista e preserva as demais coordenadas. -/
theorem leitura_iteraSuporte (vs : List (Fin n)) (s : EstadoValido n) (x : Fin n → Bool) :
    leituraPendente (iteraSuporte vs s).estado x = true ↔
      ∃ y, concordaFora vs x y ∧ leituraPendente s.estado y = true := by
  induction vs generalizing s x with
  | nil =>
      simp only [iteraSuporte]
      constructor
      · intro h
        exact ⟨x, by simp [concordaFora], h⟩
      · rintro ⟨y, h, hy⟩
        have hyx : y = x := funext fun i => h i (by simp)
        rwa [hyx] at hy
  | cons i is ih =>
      simp only [iteraSuporte]
      rw [ih]
      simp only [passoValido_estado]
      simp_rw [leituraPendente_passoVariavel]
      constructor
      · rintro ⟨y, hy, b, hb⟩
        refine ⟨Function.update y i b, ?_, hb⟩
        intro j hj
        simp only [List.mem_cons, not_or] at hj
        rw [Function.update_of_ne hj.1]
        exact hy j hj.2
      · rintro ⟨z, hz, hzav⟩
        let y := Function.update z i (x i)
        have hy : concordaFora is x y := by
          intro j hj
          by_cases hji : j = i
          · subst j
            simp [y]
          · have hz' : z j = x j := by
              apply hz j
              simp [hji, hj]
            simp [y, hji, hz']
        refine ⟨y, hy, z i, ?_⟩
        have hyz : Function.update y i (z i) = z := by
          funext j
          by_cases hji : j = i
          · subst j
            simp [y]
          · simp [y, hji]
        rw [hyz]
        exact hzav

/-- Depois de eliminar todas as variáveis, a palavra inicial é irrelevante. -/
theorem leitura_iteraSuporte_todas (s : EstadoValido n) (x : Fin n → Bool) :
    leituraPendente (iteraSuporte (List.finRange n) s).estado x = true ↔
      ∃ y, leituraPendente s.estado y = true := by
  rw [leitura_iteraSuporte]
  constructor
  · rintro ⟨y, _, hy⟩
    exact ⟨y, hy⟩
  · rintro ⟨y, hy⟩
    refine ⟨y, ?_, hy⟩
    intro i hi
    simp at hi

/-- Estado inicial: uma única raiz, a fórmula inteira internada na tabela antes vazia. -/
def inicialSuporte (f : CNF n) : EstadoValido n :=
  let r : List (No n) × ℕ := internoDAG (dagFormula f) []
  { estado :=
      { tabela := r.1
        raizes := [r.2]
        hb := by
          intro i hi
          have hie : i = r.2 := by simpa using hi
          subst i
          exact internoDAG_limite (dagFormula f) [] }
    valida := by
      exact internoDAG_validaID (dagFormula f) [] (by
        intro i no h
        simp at h) }

/-- A leitura do estado inicial é exatamente a leitura da fórmula. -/
theorem leitura_inicialSuporte (f : CNF n) (x : Fin n → Bool) :
    leituraPendente (inicialSuporte f).estado x = true ↔ avalia x (dagFormula f) = true := by
  have hv0 : ValidaID ([] : List (No n)) := by
    intro i no h
    simp at h
  have hroot : (internoDAG (dagFormula f) []).2 < (internoDAG (dagFormula f) []).1.length + 1 := by
    have h := internoDAG_limite (dagFormula f) ([] : List (No n))
    omega
  have haval := avalia_internoDAG (dagFormula f) x [] ((internoDAG (dagFormula f) []).1.length + 1)
    hv0 hroot
  unfold leituraPendente avaliaPendente
  change avaliaRaizesCom ((internoDAG (dagFormula f) []).1.length + 1)
    (internoDAG (dagFormula f) []).1 x [(internoDAG (dagFormula f) []).2] = true ↔ _
  rw [avaliaRaizesCom_singleton_eq_true]
  rw [haval]
  simp

/-- Decisor SAT pela eliminação incremental por suporte, sem canonicalização para OBDD. -/
def decideSuporte (f : CNF n) : Bool :=
  leituraPendente (iteraSuporte (List.finRange n) (inicialSuporte f)).estado (fun _ => false)

/-- O decisor incremental por suporte é exatamente SAT. -/
theorem decideSuporte_e_sat (f : CNF n) : decideSuporte f = true ↔ SAT f := by
  unfold decideSuporte
  rw [leitura_iteraSuporte_todas]
  constructor
  · rintro ⟨y, hy⟩
    exact (dagFormula_sat f).mp ⟨y, (leitura_inicialSuporte f y).mp hy⟩
  · intro h
    obtain ⟨y, hy⟩ := (dagFormula_sat f).mpr h
    exact ⟨y, (leitura_inicialSuporte f y).mpr hy⟩

#print axioms TGLExt.ODAGDaEliminacao.leitura_iteraSuporte
#print axioms TGLExt.ODAGDaEliminacao.leitura_inicialSuporte
#print axioms TGLExt.ODAGDaEliminacao.decideSuporte_e_sat

open TGLExt.PonteCookLevin TGLExt.AFronteiraNaLinguaClassica TGLExt.ATetelestaiNaTM2
open TGLExt.OQueSeparaDaFronteira TGLExt.APonteAoTM2

/-- O decisor por suporte, aplicado à CNF da fórmula crua, é o `decideSAT` da fronteira. -/
theorem decideSuporte_paraCNF (f : FormulaCrua) :
    decideSuporte (paraCNF f) = decideSAT f := by
  apply Bool.eq_iff_iff.mpr
  rw [decideSuporte_e_sat]
  classical
  unfold decideSAT
  rw [decide_eq_true_eq]
  exact (sat_cru_sse_sat f).symm.trans (satisfazivel_iff_satcru f).symm

/-- A fronteira escrita diretamente para o novo decisor incremental. -/
def FronteiraDoSuporte : Prop :=
  Nonempty (Turing.TM2ComputableInPolyTime codificaSoFormula codificaSaida
    (fun f => decideSuporte (paraCNF f)))

/-- A máquina polinomial do novo decisor é exatamente a fronteira clássica, sem hipótese semântica extra. -/
theorem fronteiraDoSuporte_e_fronteira : FronteiraDoSuporte ↔ AFronteira := by
  unfold FronteiraDoSuporte AFronteira
  simp only [decideSuporte_paraCNF]

/-- A forma de tempo isolada: basta uma TM2 que execute o decisor por suporte com relógio polinomial. -/
theorem fronteira_se_relogio_do_suporte
    (h : Turing.TM2ComputableInTime codificaSoFormula codificaSaida
      (fun f => decideSuporte (paraCNF f)))
    (hp : RelogioPolinomial h.time) : AFronteira := by
  apply fronteiraDoSuporte_e_fronteira.mp
  obtain ⟨p, hp⟩ := hp
  refine ⟨⟨h.toTM2ComputableAux, p, fun a => ?_⟩⟩
  exact ⟨(h.outputsFun a).toEvalsTo, (h.outputsFun a).steps_le_m.trans (hp _)⟩

#print axioms TGLExt.ODAGDaEliminacao.decideSuporte_paraCNF
#print axioms TGLExt.ODAGDaEliminacao.fronteiraDoSuporte_e_fronteira
#print axioms TGLExt.ODAGDaEliminacao.fronteira_se_relogio_do_suporte

/-- Trabalho estrutural da procura: uma unidade por chamada, sem contar ainda transições TM2. -/
def trabalhoProcura (no : No n) : List (No n) → ℕ
  | [] => 1
  | a :: as => if a = no then 1 else trabalhoProcura no as + 1

/-- A procura examina no máximo toda a tabela e termina. -/
theorem trabalhoProcura_limitado (no : No n) (t : List (No n)) :
    trabalhoProcura no t ≤ t.length + 1 := by
  induction t with
  | nil => simp [trabalhoProcura]
  | cons a as ih =>
      by_cases h : a = no
      · simp [trabalhoProcura, h]
      · simp only [trabalhoProcura, h, if_false, List.length_cons]
        omega

/-- Trabalho da travessia de suporte, contando revisitações aos mesmos IDs. -/
def trabalhoContem (t : List (No n)) (v : Fin n) : ℕ → ℕ → ℕ
  | 0, _ => 1
  | fuel + 1, i =>
      1 +
        match t[i]? with
        | none => 0
        | some no =>
            match no with
            | .falso => 0
            | .verdadeiro => 0
            | .letra _ => 0
            | .e a b => trabalhoContem t v fuel a + trabalhoContem t v fuel b
            | .ou a b => trabalhoContem t v fuel a + trabalhoContem t v fuel b

/-- Sem memoização, a travessia de suporte tem uma cota exponencial no combustível.
Esta é uma cota superior do procedimento, não uma cota inferior nem um relógio TM2. -/
theorem trabalhoContem_cota (t : List (No n)) (v : Fin n) :
    ∀ (fuel i : ℕ), trabalhoContem t v fuel i + 1 ≤ 2 ^ (fuel + 1) := by
  intro fuel
  induction fuel with
  | zero => intro i; simp [trabalhoContem]
  | succ fuel ih =>
      intro i
      have hpos : 0 < 2 ^ (fuel + 1) := Nat.pow_pos (by omega)
      rw [pow_succ]
      cases h : t[i]? with
      | none => simp [trabalhoContem, h]; omega
      | some no =>
          cases no with
          | falso => simp [trabalhoContem, h]; omega
          | verdadeiro => simp [trabalhoContem, h]; omega
          | letra l => simp [trabalhoContem, h]; omega
          | e a b =>
              have ha := ih a
              have hb := ih b
              calc
                trabalhoContem t v (fuel + 1) i + 1 =
                    (trabalhoContem t v fuel a + 1) + (trabalhoContem t v fuel b + 1) := by
                      simp only [trabalhoContem, h]
                      ring
                _ ≤ 2 ^ (fuel + 1) + 2 ^ (fuel + 1) := Nat.add_le_add ha hb
                _ = 2 ^ (fuel + 1) * 2 := by ring
          | ou a b =>
              have ha := ih a
              have hb := ih b
              calc
                trabalhoContem t v (fuel + 1) i + 1 =
                    (trabalhoContem t v fuel a + 1) + (trabalhoContem t v fuel b + 1) := by
                      simp only [trabalhoContem, h]
                      ring
                _ ≤ 2 ^ (fuel + 1) + 2 ^ (fuel + 1) := Nat.add_le_add ha hb
                _ = 2 ^ (fuel + 1) * 2 := by ring

/-- Trabalho da junção: cada fator realiza uma procura para o novo nó `E`. -/
def trabalhoJuntaIDs (t : List (No n)) : List ℕ → ℕ
  | [] => 1 + trabalhoProcura .verdadeiro t
  | i :: is =>
      let r := juntaIDs t is
      1 + trabalhoJuntaIDs t is + trabalhoProcura (.e i r.2) r.1

/-- Trabalho da restrição recursiva, incluindo as procuras dos nós produzidos. -/
def trabalhoRestringeID (t : List (No n)) (v : Fin n) (b : Bool) : ℕ → ℕ → ℕ
  | 0, _ => 1
  | fuel + 1, i =>
      1 +
        match t[i]? with
        | none => 0
        | some no =>
            match no with
            | .falso => 0
            | .verdadeiro => 0
            | .letra l =>
                if l.var = v then
                  trabalhoProcura (if b = l.pos then No.verdadeiro else No.falso) t
                else 0
            | .e a c =>
                let ra := restringeID t v b fuel a
                let rc := restringeID ra.1 v b fuel c
                trabalhoRestringeID t v b fuel a + trabalhoRestringeID ra.1 v b fuel c +
                  trabalhoProcura (.e ra.2 rc.2) rc.1
            | .ou a c =>
                let ra := restringeID t v b fuel a
                let rc := restringeID ra.1 v b fuel c
                trabalhoRestringeID t v b fuel a + trabalhoRestringeID ra.1 v b fuel c +
                  trabalhoProcura (.ou ra.2 rc.2) rc.1

/-- Trabalho da eliminação: duas restrições e a procura do nó `OU`. -/
def trabalhoEliminaID (t : List (No n)) (v : Fin n) (fuel i : ℕ) : ℕ :=
  let a := restringeID t v false fuel i
  let b := restringeID a.1 v true fuel i
  1 + trabalhoRestringeID t v false fuel i + trabalhoRestringeID a.1 v true fuel i +
    trabalhoProcura (.ou a.2 b.2) b.1

/-- Cada procura feita pela junção é limitada pela tabela existente naquele momento. -/
theorem trabalhoJuntaIDs_procura_limitada (t : List (No n)) :
    ∀ is : List ℕ, trabalhoJuntaIDs t is ≤
      is.length + 1 + (is.length + 1) * ((juntaIDs t is).1.length + 1) := by
  intro is
  induction is with
  | nil =>
      have h := trabalhoProcura_limitado (No.verdadeiro (n := n)) t
      have hlen : t.length ≤ (juntaIDs t []).1.length := by
        exact extensao_length (internoNo_extensao (No.verdadeiro (n := n)) t)
      simp only [trabalhoJuntaIDs, List.length_nil]
      omega
  | cons i is ih =>
      let r := juntaIDs t is
      change trabalhoJuntaIDs t is ≤
        is.length + 1 + (is.length + 1) * (r.1.length + 1) at ih
      have hp := trabalhoProcura_limitado (No.e (n := n) i r.2) r.1
      have hlen : (juntaIDs t (i :: is)).1 = (internoNo (.e i r.2) r.1).1 := rfl
      have hext := internoNo_extensao (No.e (n := n) i r.2) r.1
      have hmono : r.1.length ≤ (juntaIDs t (i :: is)).1.length := by
        rw [hlen]
        exact extensao_length hext
      have hprod := Nat.mul_le_mul_left (is.length + 1) (Nat.add_le_add_right hmono 1)
      have hsplit : (is.length + 1 + 1) * ((juntaIDs t (i :: is)).1.length + 1) =
          (is.length + 1) * ((juntaIDs t (i :: is)).1.length + 1) +
            ((juntaIDs t (i :: is)).1.length + 1) := by ring
      simp only [trabalhoJuntaIDs, List.length_cons]
      change 1 + trabalhoJuntaIDs t is + trabalhoProcura (.e i r.2) r.1 ≤
        is.length + 1 + 1 + (is.length + 1 + 1) * ((juntaIDs t (i :: is)).1.length + 1)
      omega

#print axioms TGLExt.ODAGDaEliminacao.trabalhoProcura_limitado
#print axioms TGLExt.ODAGDaEliminacao.trabalhoContem_cota
#print axioms TGLExt.ODAGDaEliminacao.trabalhoJuntaIDs_procura_limitada

/-- O teste de suporte não muda quando ambos os combustíveis são maiores que o ID. -/
theorem contemVarID_estavel (t : List (No n)) (v : Fin n) (hv : ValidaID t) :
    ∀ (f g i : ℕ), i < f → i < g → contemVarID t v f i = contemVarID t v g i := by
  intro f
  induction f with
  | zero => intros; omega
  | succ f ih =>
      intro g i hf hg
      cases g with
      | zero => omega
      | succ g =>
          cases h : t[i]? with
          | none => simp [contemVarID, h]
          | some no =>
              cases no with
              | falso => simp [contemVarID, h]
              | verdadeiro => simp [contemVarID, h]
              | letra l => simp [contemVarID, h]
              | e a b =>
                  have hab : a < i ∧ b < i := hv i (No.e a b) h
                  simp only [contemVarID, h]
                  rw [ih g a (by omega) (by omega), ih g b (by omega) (by omega)]
              | ou a b =>
                  have hab : a < i ∧ b < i := hv i (No.ou a b) h
                  simp only [contemVarID, h]
                  rw [ih g a (by omega) (by omega), ih g b (by omega) (by omega)]

/-- Valor de um nó quando o suporte dos filhos já foi calculado. -/
def suporteNo (v : Fin n) (no : No n) (s : List Bool) : Bool :=
  match no with
  | .falso => false
  | .verdadeiro => false
  | .letra l => decide (l.var = v)
  | .e a b => (s[a]?.getD false) || (s[b]?.getD false)
  | .ou a b => (s[a]?.getD false) || (s[b]?.getD false)

/-- Suporte das primeiras `k` posições, calculado uma vez por posição. -/
def suporteAte (t : List (No n)) (v : Fin n) : ℕ → List Bool
  | 0 => []
  | k + 1 =>
      let s := suporteAte t v k
      s ++ [suporteNo v (t[k]?.getD .falso) s]

/-- A construção até `k ≤ |t|` produz exatamente `k` entradas. -/
theorem suporteAte_length (t : List (No n)) (v : Fin n) :
    ∀ k : ℕ, k ≤ t.length → (suporteAte t v k).length = k := by
  intro k
  induction k with
  | zero => intro; rfl
  | succ k ih =>
      intro hk
      simp [suporteAte, ih (by omega)]

/-- Tabela completa de suporte, compartilhando o resultado de todos os IDs. -/
def suporteTabela (t : List (No n)) (v : Fin n) : List Bool :=
  suporteAte t v t.length

/-- A tabela completa tem uma entrada para cada ID. -/
theorem suporteTabela_length (t : List (No n)) (v : Fin n) :
    (suporteTabela t v).length = t.length :=
  suporteAte_length t v t.length (Nat.le_refl _)

#print axioms TGLExt.ODAGDaEliminacao.contemVarID_estavel
#print axioms TGLExt.ODAGDaEliminacao.suporteAte_length
#print axioms TGLExt.ODAGDaEliminacao.suporteTabela_length

/-- Cada prefixo calculado contém exatamente o suporte recursivo com o combustível do prefixo. -/
theorem suporteAte_correto (t : List (No n)) (hv : ValidaID t) (v : Fin n) :
    ∀ k : ℕ, k ≤ t.length → ∀ i : ℕ, i < k →
      (suporteAte t v k)[i]? = some (contemVarID t v k i) := by
  intro k
  induction k with
  | zero => intros; omega
  | succ k ih =>
      intro hk i hi
      let s := suporteAte t v k
      have hsk : s.length = k := suporteAte_length t v k (by omega)
      by_cases hik : i < k
      · rw [suporteAte]
        rw [List.getElem?_append_left (show i < s.length by omega)]
        have h := ih (by omega) i hik
        have hs := contemVarID_estavel t v hv k (k + 1) i hik (by omega)
        exact h.trans (congrArg some hs)
      · have hie : i = k := by omega
        subst i
        have hkt : k < t.length := by omega
        cases hno : t[k]? with
        | none =>
            have hs := List.getElem?_eq_getElem hkt
            rw [hno] at hs
            cases hs
        | some no =>
            have hroot : (suporteAte t v (k + 1))[k]? = some (suporteNo v no s) := by
              rw [suporteAte]
              simp only [hno, Option.getD_some]
              rw [List.getElem?_append_right (show s.length ≤ k by omega)]
              rw [hsk, Nat.sub_self]
              rfl
            rw [hroot]
            cases no with
            | falso => simp [contemVarID, hno, suporteNo]
            | verdadeiro => simp [contemVarID, hno, suporteNo]
            | letra l => simp [contemVarID, hno, suporteNo]
            | e a b =>
                have hab : a < k ∧ b < k := hv k (No.e a b) hno
                have ha := ih (by omega) a hab.1
                have hb := ih (by omega) b hab.2
                change s[a]? = some (contemVarID t v k a) at ha
                change s[b]? = some (contemVarID t v k b) at hb
                simp only [suporteNo, contemVarID, hno]
                rw [ha, hb]
                rfl
            | ou a b =>
                have hab : a < k ∧ b < k := hv k (No.ou a b) hno
                have ha := ih (by omega) a hab.1
                have hb := ih (by omega) b hab.2
                change s[a]? = some (contemVarID t v k a) at ha
                change s[b]? = some (contemVarID t v k b) at hb
                simp only [suporteNo, contemVarID, hno]
                rw [ha, hb]
                rfl

/-- Na tabela completa, cada entrada é o suporte canônico usado pela partição. -/
theorem suporteTabela_correto (t : List (No n)) (hv : ValidaID t) (v : Fin n) (i : ℕ)
    (hi : i < t.length) :
    (suporteTabela t v)[i]? = some (usaVariavel t v i) := by
  have h := suporteAte_correto t hv v t.length (Nat.le_refl _) i hi
  have hs := contemVarID_estavel t v hv t.length (t.length + 1) i hi (by omega)
  exact h.trans (congrArg some hs)

/-- Consulta ao suporte memoizado na tabela fixa. -/
def usaVariavelMemo (t : List (No n)) (v : Fin n) (i : ℕ) : Bool :=
  (suporteTabela t v)[i]?.getD false

/-- A consulta memoizada é exatamente o teste recursivo original nos IDs válidos. -/
theorem usaVariavelMemo_e (t : List (No n)) (hv : ValidaID t) (v : Fin n) (i : ℕ)
    (hi : i < t.length) :
    usaVariavelMemo t v i = usaVariavel t v i := by
  unfold usaVariavelMemo
  rw [suporteTabela_correto t hv v i hi]
  rfl

#print axioms TGLExt.ODAGDaEliminacao.suporteAte_correto
#print axioms TGLExt.ODAGDaEliminacao.suporteTabela_correto
#print axioms TGLExt.ODAGDaEliminacao.usaVariavelMemo_e

/-- Partição interna usando a tabela de suporte já calculada. -/
def dentroDaVariavelMemo (t : List (No n)) (v : Fin n) (raizes : List ℕ) : List ℕ :=
  raizes.filter (usaVariavelMemo t v)

/-- Partição externa usando a tabela de suporte já calculada. -/
def foraDaVariavelMemo (t : List (No n)) (v : Fin n) (raizes : List ℕ) : List ℕ :=
  raizes.filter (fun i => !usaVariavelMemo t v i)

/-- Nos fatores válidos, a partição interna memoizada é a partição original. -/
theorem dentroDaVariavelMemo_e (t : List (No n)) (hv : ValidaID t) (v : Fin n)
    (raizes : List ℕ) (hb : ∀ i ∈ raizes, i < t.length) :
    dentroDaVariavelMemo t v raizes = dentroDaVariavel t v raizes := by
  unfold dentroDaVariavelMemo dentroDaVariavel
  apply List.filter_congr
  intro i hi
  exact usaVariavelMemo_e t hv v i (hb i hi)

/-- Nos fatores válidos, a partição externa memoizada é a partição original. -/
theorem foraDaVariavelMemo_e (t : List (No n)) (hv : ValidaID t) (v : Fin n)
    (raizes : List ℕ) (hb : ∀ i ∈ raizes, i < t.length) :
    foraDaVariavelMemo t v raizes = foraDaVariavel t v raizes := by
  unfold foraDaVariavelMemo foraDaVariavel
  apply List.filter_congr
  intro i hi
  rw [usaVariavelMemo_e t hv v i (hb i hi)]

#print axioms TGLExt.ODAGDaEliminacao.dentroDaVariavelMemo_e
#print axioms TGLExt.ODAGDaEliminacao.foraDaVariavelMemo_e

/-- Partição interna por uma tabela de suporte explicitamente compartilhada. -/
def dentroComSuporte (suporte : List Bool) (raizes : List ℕ) : List ℕ :=
  raizes.filter (fun i => suporte[i]?.getD false)

/-- Partição externa pela mesma tabela de suporte compartilhada. -/
def foraComSuporte (suporte : List Bool) (raizes : List ℕ) : List ℕ :=
  raizes.filter (fun i => !(suporte[i]?.getD false))

/-- A partição interna compartilhada coincide com a especificação nos IDs válidos. -/
theorem dentroComSuporte_e (t : List (No n)) (hv : ValidaID t) (v : Fin n)
    (raizes : List ℕ) (hb : ∀ i ∈ raizes, i < t.length) :
    dentroComSuporte (suporteTabela t v) raizes = dentroDaVariavel t v raizes := by
  unfold dentroComSuporte dentroDaVariavel
  apply List.filter_congr
  intro i hi
  rw [suporteTabela_correto t hv v i (hb i hi)]
  rfl

/-- A partição externa compartilhada coincide com a especificação nos IDs válidos. -/
theorem foraComSuporte_e (t : List (No n)) (hv : ValidaID t) (v : Fin n)
    (raizes : List ℕ) (hb : ∀ i ∈ raizes, i < t.length) :
    foraComSuporte (suporteTabela t v) raizes = foraDaVariavel t v raizes := by
  unfold foraComSuporte foraDaVariavel
  apply List.filter_congr
  intro i hi
  rw [suporteTabela_correto t hv v i (hb i hi)]
  rfl

/-- Passo por suporte com UMA tabela bottom-up compartilhada pelas duas partições. -/
def passoVariavelMemo (s : EstadoPendente n) (hv : ValidaID s.tabela) (v : Fin n) : EstadoPendente n :=
  let suporte : List Bool := suporteTabela s.tabela v
  let j : List (No n) × ℕ := juntaIDs s.tabela (dentroComSuporte suporte s.raizes)
  have hd : ∀ i ∈ dentroComSuporte suporte s.raizes, i < s.tabela.length := by
    intro i hi
    have hi' : i ∈ dentroComSuporte (suporteTabela s.tabela v) s.raizes := by
      simpa [suporte] using hi
    rw [dentroComSuporte_e s.tabela hv v s.raizes s.hb] at hi'
    exact s.hb i (mem_dentroDaVariavel.mp hi').1
  have hjp : ValidaID j.1 ∧ Extensao s.tabela j.1 ∧ j.2 < j.1.length := by
    simpa [j] using juntaIDs_propriedades s.tabela hv
      (dentroComSuporte suporte s.raizes) hd
  let e : List (No n) × ℕ := eliminaID j.1 v (j.2 + 1) j.2
  have hep : ValidaID e.1 ∧ Extensao j.1 e.1 ∧ e.2 < e.1.length := by
    simpa [e] using eliminaID_propriedades j.1 hjp.1 v (j.2 + 1) j.2 hjp.2.2 (by omega)
  { tabela := e.1
    raizes := foraComSuporte suporte s.raizes ++ [e.2]
    hb := by
      intro i hi
      rcases List.mem_append.mp hi with hi | hi
      · have hi' : i ∈ foraComSuporte (suporteTabela s.tabela v) s.raizes := by
          simpa [suporte] using hi
        rw [foraComSuporte_e s.tabela hv v s.raizes s.hb] at hi'
        have hir := (mem_foraDaVariavel.mp hi').1
        exact lt_of_lt_of_le (s.hb i hir)
          (extensao_length (extensao_trans hjp.2.1 hep.2.1))
      · have hie : i = e.2 := by simpa using hi
        subst i
        exact hep.2.2 }

/-- A otimização por memoização produz exatamente o mesmo estado que o passo especificado. -/
theorem passoVariavelMemo_e (s : EstadoPendente n) (hv : ValidaID s.tabela) (v : Fin n) :
    passoVariavelMemo s hv v = passoVariavel s hv v := by
  simp only [passoVariavelMemo, passoVariavel,
    dentroComSuporte_e s.tabela hv v s.raizes s.hb,
    foraComSuporte_e s.tabela hv v s.raizes s.hb]

/-- A versão memoizada preserva a validade global da tabela. -/
theorem passoVariavelMemo_validaID (s : EstadoPendente n) (hv : ValidaID s.tabela) (v : Fin n) :
    ValidaID (passoVariavelMemo s hv v).tabela := by
  rw [passoVariavelMemo_e]
  exact passoVariavel_validaID s hv v

/-- A versão memoizada realiza a mesma eliminação existencial. -/
theorem leituraPendente_passoVariavelMemo (s : EstadoPendente n) (hv : ValidaID s.tabela)
    (v : Fin n) (x : Fin n → Bool) :
    leituraPendente (passoVariavelMemo s hv v) x = true ↔
      ∃ b, leituraPendente s (Function.update x v b) = true := by
  rw [passoVariavelMemo_e]
  exact leituraPendente_passoVariavel s hv v x

#print axioms TGLExt.ODAGDaEliminacao.passoVariavelMemo_e
#print axioms TGLExt.ODAGDaEliminacao.passoVariavelMemo_validaID
#print axioms TGLExt.ODAGDaEliminacao.leituraPendente_passoVariavelMemo

/-- Passo válido com uma única tabela de suporte compartilhada. -/
def passoValidoMemo (s : EstadoValido n) (v : Fin n) : EstadoValido n where
  estado := passoVariavelMemo s.estado s.valida v
  valida := passoVariavelMemo_validaID s.estado s.valida v

@[simp] theorem passoValidoMemo_estado (s : EstadoValido n) (v : Fin n) :
    (passoValidoMemo s v).estado = passoVariavelMemo s.estado s.valida v := rfl

/-- O passo válido memoizado é o passo válido original. -/
theorem passoValidoMemo_e (s : EstadoValido n) (v : Fin n) :
    passoValidoMemo s v = passoValido s v := by
  simp only [passoValidoMemo, passoValido, passoVariavelMemo_e]

/-- Iteração que compartilha uma tabela de suporte por variável. -/
def iteraSuporteMemo : List (Fin n) → EstadoValido n → EstadoValido n
  | [], s => s
  | v :: vs, s => iteraSuporteMemo vs (passoValidoMemo s v)

/-- Toda a iteração memoizada produz exatamente o estado da iteração original. -/
theorem iteraSuporteMemo_e (vs : List (Fin n)) (s : EstadoValido n) :
    iteraSuporteMemo vs s = iteraSuporte vs s := by
  induction vs generalizing s with
  | nil => rfl
  | cons v vs ih =>
      simp only [iteraSuporteMemo, iteraSuporte]
      rw [passoValidoMemo_e]
      exact ih _

/-- Decisor SAT com suporte bottom-up compartilhado em cada passo. -/
def decideSuporteMemo (f : CNF n) : Bool :=
  leituraPendente (iteraSuporteMemo (List.finRange n) (inicialSuporte f)).estado (fun _ => false)

/-- A otimização não muda o bit do decisor. -/
theorem decideSuporteMemo_e (f : CNF n) : decideSuporteMemo f = decideSuporte f := by
  unfold decideSuporteMemo decideSuporte
  rw [iteraSuporteMemo_e]

/-- O decisor memoizado é exatamente SAT. -/
theorem decideSuporteMemo_e_sat (f : CNF n) : decideSuporteMemo f = true ↔ SAT f := by
  rw [decideSuporteMemo_e]
  exact decideSuporte_e_sat f

/-- Na entrada crua da fronteira, o decisor memoizado também é `decideSAT`. -/
theorem decideSuporteMemo_paraCNF (f : FormulaCrua) :
    decideSuporteMemo (paraCNF f) = decideSAT f := by
  rw [decideSuporteMemo_e]
  exact decideSuporte_paraCNF f

#print axioms TGLExt.ODAGDaEliminacao.passoValidoMemo_e
#print axioms TGLExt.ODAGDaEliminacao.iteraSuporteMemo_e
#print axioms TGLExt.ODAGDaEliminacao.decideSuporteMemo_e_sat
#print axioms TGLExt.ODAGDaEliminacao.decideSuporteMemo_paraCNF

/-- Custo abstrato de um nó no modelo de células de lista: avaliação e acessos aos filhos. -/
def trabalhoSuporteNo : No n → ℕ
  | .falso => 1
  | .verdadeiro => 1
  | .letra _ => 1
  | .e a b => 1 + (a + 1) + (b + 1)
  | .ou a b => 1 + (a + 1) + (b + 1)

/-- Custo da construção bottom-up no modelo de listas: acesso à entrada, `append` do prefixo
 e avaliação do nó. Não é ainda uma contagem de transições TM2. -/
def trabalhoSuporteAte (t : List (No n)) (v : Fin n) : ℕ → ℕ
  | 0 => 0
  | k + 1 =>
      trabalhoSuporteAte t v k + (k + 1) + (suporteAte t v k).length +
        trabalhoSuporteNo (t[k]?.getD .falso)

/-- Numa tabela válida, o trabalho do nó `k` é limitado pelos dois IDs dos filhos. -/
theorem trabalhoSuporteNo_limitado (t : List (No n)) (hv : ValidaID t) (k : ℕ)
    (hk : k < t.length) :
    trabalhoSuporteNo (t[k]?.getD .falso) ≤ 2 * k + 1 := by
  cases h : t[k]? with
  | none =>
      have hs := List.getElem?_eq_getElem hk
      rw [h] at hs
      cases hs
  | some no =>
      cases no with
      | falso => simp [trabalhoSuporteNo]
      | verdadeiro => simp [trabalhoSuporteNo]
      | letra l => simp [trabalhoSuporteNo]
      | e a b =>
          have hab : a < k ∧ b < k := hv k (No.e a b) h
          simp only [Option.getD_some, trabalhoSuporteNo]
          omega
      | ou a b =>
          have hab : a < k ∧ b < k := hv k (No.ou a b) h
          simp only [Option.getD_some, trabalhoSuporteNo]
          omega

/-- A construção do suporte até `k` custa no máximo `2k²` no modelo declarado de listas. -/
theorem trabalhoSuporteAte_cota (t : List (No n)) (hv : ValidaID t) (v : Fin n) :
    ∀ k : ℕ, k ≤ t.length → trabalhoSuporteAte t v k ≤ 2 * k ^ 2 := by
  intro k
  induction k with
  | zero => intro; simp [trabalhoSuporteAte]
  | succ k ih =>
      intro hk
      have hlen := suporteAte_length t v k (by omega)
      have hno := trabalhoSuporteNo_limitado t hv k (by omega)
      have hrec := ih (by omega)
      calc
        trabalhoSuporteAte t v (k + 1) =
            trabalhoSuporteAte t v k + (k + 1) + (suporteAte t v k).length +
              trabalhoSuporteNo (t[k]?.getD .falso) := rfl
        _ ≤ 2 * k ^ 2 + (k + 1) + k + (2 * k + 1) := by omega
        _ = 2 * (k + 1) ^ 2 := by ring

/-- Custo quadrático da tabela completa de suporte no modelo declarado de listas. -/
theorem trabalhoSuporteTabela_cota (t : List (No n)) (hv : ValidaID t) (v : Fin n) :
    trabalhoSuporteAte t v t.length ≤ 2 * t.length ^ 2 :=
  trabalhoSuporteAte_cota t hv v t.length (Nat.le_refl _)

#print axioms TGLExt.ODAGDaEliminacao.trabalhoSuporteAte_cota
#print axioms TGLExt.ODAGDaEliminacao.trabalhoSuporteTabela_cota

/-- Estado da restrição topológica: nova tabela e destinos dos IDs do prefixo antigo. -/
structure EstadoRestricao (n : ℕ) where
  tabela : List (No n)
  mapa : List ℕ

/-- Nó restringido usando os destinos já calculados para os filhos. -/
def noRestritoCom (v : Fin n) (b : Bool) (mapa : List ℕ) (no : No n) : No n :=
  match no with
  | .falso => .falso
  | .verdadeiro => .verdadeiro
  | .letra l => if l.var = v then (if b = l.pos then .verdadeiro else .falso) else .letra l
  | .e a c => .e (mapa[a]?.getD 0) (mapa[c]?.getD 0)
  | .ou a c => .ou (mapa[a]?.getD 0) (mapa[c]?.getD 0)

/-- Um passo processa uma única posição antiga e registra o destino da sua restrição. -/
def passoRestricao (t : List (No n)) (v : Fin n) (b : Bool) (k : ℕ)
    (s : EstadoRestricao n) : EstadoRestricao n :=
  let r := internoNo (noRestritoCom v b s.mapa (t[k]?.getD .falso)) s.tabela
  { tabela := r.1, mapa := s.mapa ++ [r.2] }

/-- Processa as primeiras `k` posições antigas, começando numa tabela-base arbitrária. -/
def restringeAte (t : List (No n)) (v : Fin n) (b : Bool) (base : List (No n)) : ℕ → EstadoRestricao n
  | 0 => ⟨base, []⟩
  | k + 1 => passoRestricao t v b k (restringeAte t v b base k)

/-- O mapa produzido tem uma posição por nó processado. -/
theorem restringeAte_mapa_length (t : List (No n)) (v : Fin n) (b : Bool) (base : List (No n)) :
    ∀ k : ℕ, (restringeAte t v b base k).mapa.length = k := by
  intro k
  induction k with
  | zero => rfl
  | succ k ih => simp [restringeAte, passoRestricao, ih]

/-- Validade da tabela, extensão da base e destinos válidos do mapa. -/
def BomEstadoRestricao (base : List (No n)) (s : EstadoRestricao n) : Prop :=
  ValidaID s.tabela ∧ Extensao base s.tabela ∧ ∀ i ∈ s.mapa, i < s.tabela.length

/-- Um ID dentro do domínio do mapa denota um membro da lista de destinos. -/
theorem getD_mapa_mem (mapa : List ℕ) (i : ℕ) (hi : i < mapa.length) :
    mapa[i]?.getD 0 ∈ mapa := by
  rw [List.getElem?_eq_getElem hi]
  exact List.getElem_mem hi

/-- Um passo preserva a boa estrutura quando o mapa cobre exatamente o prefixo atual. -/
theorem passoRestricao_bom (t : List (No n)) (hv : ValidaID t) (v : Fin n) (b : Bool)
    (base : List (No n)) (k : ℕ) (s : EstadoRestricao n)
    (hml : s.mapa.length = k) (hs : BomEstadoRestricao base s) :
    BomEstadoRestricao base (passoRestricao t v b k s) := by
  let r := internoNo (noRestritoCom v b s.mapa (t[k]?.getD .falso)) s.tabela
  have hext : Extensao s.tabela r.1 := internoNo_extensao _ _
  have hparent : filhosID (noRestritoCom v b s.mapa (t[k]?.getD .falso)) s.tabela.length := by
    cases hno : t[k]? with
    | none => simp [noRestritoCom, filhosID]
    | some no =>
        have hk : k < t.length := by
          by_contra hnk
          have hn := List.getElem?_eq_none (show t.length ≤ k by omega)
          rw [hn] at hno
          cases hno
        cases no with
        | falso => simp [noRestritoCom, filhosID]
        | verdadeiro => simp [noRestritoCom, filhosID]
        | letra l =>
            by_cases hlv : l.var = v <;> by_cases hb : b = l.pos <;>
              simp [noRestritoCom, hlv, hb, filhosID]
        | e a c =>
            have hac : a < k ∧ c < k := hv k (No.e a c) hno
            have ha : s.mapa[a]?.getD 0 < s.tabela.length := by
              apply hs.2.2
              apply getD_mapa_mem
              omega
            have hc : s.mapa[c]?.getD 0 < s.tabela.length := by
              apply hs.2.2
              apply getD_mapa_mem
              omega
            simpa [noRestritoCom, hno, filhosID] using And.intro ha hc
        | ou a c =>
            have hac : a < k ∧ c < k := hv k (No.ou a c) hno
            have ha : s.mapa[a]?.getD 0 < s.tabela.length := by
              apply hs.2.2
              apply getD_mapa_mem
              omega
            have hc : s.mapa[c]?.getD 0 < s.tabela.length := by
              apply hs.2.2
              apply getD_mapa_mem
              omega
            simpa [noRestritoCom, hno, filhosID] using And.intro ha hc
  have hvr : ValidaID r.1 := internoNo_validaID _ _ hs.1 hparent
  refine ⟨?_, ?_, ?_⟩
  · exact hvr
  · exact extensao_trans hs.2.1 hext
  · intro i hi
    change i ∈ s.mapa ++ [r.2] at hi
    rcases List.mem_append.mp hi with hi | hi
    · exact lt_of_lt_of_le (hs.2.2 i hi) (extensao_length hext)
    · have hie : i = r.2 := by simpa using hi
      subst i
      exact internoNo_limite _ _

/-- Toda a restrição topológica preserva validade, extensão e destinos. -/
theorem restringeAte_bom (t : List (No n)) (hv : ValidaID t) (v : Fin n) (b : Bool)
    (base : List (No n)) (hb : ValidaID base) :
    ∀ k : ℕ, BomEstadoRestricao base (restringeAte t v b base k) := by
  intro k
  induction k with
  | zero => exact ⟨hb, extensao_refl base, by simp [restringeAte]⟩
  | succ k ih =>
      exact passoRestricao_bom t hv v b base k (restringeAte t v b base k)
        (restringeAte_mapa_length t v b base k) ih

/-- Restrição de um ID depois de processar a tabela antiga inteira. -/
def restringeIDMemo (t : List (No n)) (_hv : ValidaID t) (v : Fin n) (b : Bool)
    (base : List (No n)) (i : ℕ) : List (No n) × ℕ :=
  let r := restringeAte t v b base t.length
  (r.tabela, r.mapa[i]?.getD 0)

/-- A restrição memoizada produz tabela válida, extensão da base e raiz válida. -/
theorem restringeIDMemo_propriedades (t : List (No n)) (hv : ValidaID t) (v : Fin n) (b : Bool)
    (base : List (No n)) (hb : ValidaID base) (i : ℕ) (hi : i < t.length) :
    let r := restringeIDMemo t hv v b base i
    ValidaID r.1 ∧ Extensao base r.1 ∧ r.2 < r.1.length := by
  let r := restringeAte t v b base t.length
  have hr := restringeAte_bom t hv v b base hb t.length
  have him : i < r.mapa.length := by
    rw [restringeAte_mapa_length]
    exact hi
  have hmem : r.mapa[i]?.getD 0 ∈ r.mapa := getD_mapa_mem r.mapa i him
  exact ⟨hr.1, hr.2.1, hr.2.2 _ hmem⟩

#print axioms TGLExt.ODAGDaEliminacao.passoRestricao_bom
#print axioms TGLExt.ODAGDaEliminacao.restringeAte_bom
#print axioms TGLExt.ODAGDaEliminacao.restringeIDMemo_propriedades

/-- Correção da restrição topológica: o destino mapeado lê a tabela antiga após atualizar a letra. -/
theorem avaliaID_restringeAte (t : List (No n)) (hv : ValidaID t) (v : Fin n) (b : Bool)
    (base : List (No n)) (hb : ValidaID base) :
    ∀ (k : ℕ), k ≤ t.length → ∀ (i : ℕ) (x : Fin n → Bool) (f : ℕ),
      i < k → i < f → (restringeAte t v b base k).mapa[i]?.getD 0 < f →
      avaliaID (restringeAte t v b base k).tabela x f
        ((restringeAte t v b base k).mapa[i]?.getD 0) =
        avaliaID t (Function.update x v b) f i := by
  intro k
  induction k with
  | zero => intros; omega
  | succ k ih =>
      intro hk i x f hik hif hmif
      let s := restringeAte t v b base k
      have hs : BomEstadoRestricao base s := restringeAte_bom t hv v b base hb k
      have hml : s.mapa.length = k := restringeAte_mapa_length t v b base k
      let r := internoNo (noRestritoCom v b s.mapa (t[k]?.getD .falso)) s.tabela
      have hext : Extensao s.tabela r.1 := internoNo_extensao _ _
      by_cases hik' : i < k
      · have hmap : (s.mapa ++ [r.2])[i]? = s.mapa[i]? := by
          apply List.getElem?_append_left
          omega
        have hmif' : (s.mapa ++ [r.2])[i]?.getD 0 < f := by
          simpa [restringeAte, passoRestricao, s, r] using hmif
        change avaliaID r.1 x f ((s.mapa ++ [r.2])[i]?.getD 0) = _
        rw [hmap]
        rw [hmap] at hmif'
        have himem : s.mapa[i]?.getD 0 ∈ s.mapa := by
          apply getD_mapa_mem
          omega
        have him : s.mapa[i]?.getD 0 < s.tabela.length := hs.2.2 _ himem
        calc
          avaliaID r.1 x f (s.mapa[i]?.getD 0) =
              avaliaID s.tabela x f (s.mapa[i]?.getD 0) :=
            avaliaID_extensao hext x hs.1 f _ him hmif'
          _ = avaliaID t (Function.update x v b) f i :=
            ih (by omega) i x f hik' hif hmif'
      · have hie : i = k := by omega
        subst i
        have hkt : k < t.length := by omega
        have hmap : (s.mapa ++ [r.2])[k]? = some r.2 := by
          rw [List.getElem?_append_right (show s.mapa.length ≤ k by omega)]
          rw [hml, Nat.sub_self]
          rfl
        have hmif' : (s.mapa ++ [r.2])[k]?.getD 0 < f := by
          simpa [restringeAte, passoRestricao, s, r] using hmif
        change avaliaID r.1 x f ((s.mapa ++ [r.2])[k]?.getD 0) = _
        rw [hmap]
        rw [hmap] at hmif'
        simp only [Option.getD_some] at hmif' ⊢
        cases hno : t[k]? with
        | none =>
            have hs0 := List.getElem?_eq_getElem hkt
            rw [hno] at hs0
            cases hs0
        | some no =>
            have hroot : r.1[r.2]? = some (noRestritoCom v b s.mapa no) := by
              simpa [r, hno] using
                (internoNo_getElem? (noRestritoCom v b s.mapa no) s.tabela)
            have hvr : ValidaID r.1 := by
              have hbom := restringeAte_bom t hv v b base hb (k + 1)
              exact hbom.1
            cases no with
            | falso =>
                cases f <;> simp [avaliaID, hroot, hno, noRestritoCom]
            | verdadeiro =>
                cases f <;> simp [avaliaID, hroot, hno, noRestritoCom]
            | letra l =>
                by_cases hlv : l.var = v
                · subst v
                  by_cases hb : b = l.pos <;>
                    cases f <;> simp [avaliaID, hroot, hno, noRestritoCom, Literal.vale, hb]
                · cases f <;> simp [avaliaID, hroot, hno, noRestritoCom, Literal.vale, hlv]
            | e a c =>
                have hac : a < k ∧ c < k := hv k (No.e a c) hno
                have hrootE : r.1[r.2]? = some
                    (No.e (s.mapa[a]?.getD 0) (s.mapa[c]?.getD 0)) := by
                  simpa [noRestritoCom] using hroot
                have hchildren := hvr r.2 _ hrootE
                have haRoot : s.mapa[a]?.getD 0 < r.2 := hchildren.1
                have hcRoot : s.mapa[c]?.getD 0 < r.2 := hchildren.2
                have haml : s.mapa[a]?.getD 0 < s.tabela.length := by
                  apply hs.2.2
                  apply getD_mapa_mem
                  omega
                have hcml : s.mapa[c]?.getD 0 < s.tabela.length := by
                  apply hs.2.2
                  apply getD_mapa_mem
                  omega
                cases f with
                | zero => omega
                | succ F =>
                    have hleft : avaliaID r.1 x F (s.mapa[a]?.getD 0) =
                        avaliaID t (Function.update x v b) F a := by
                      calc
                        avaliaID r.1 x F (s.mapa[a]?.getD 0) =
                            avaliaID s.tabela x F (s.mapa[a]?.getD 0) :=
                          avaliaID_extensao hext x hs.1 F _ haml (by omega)
                        _ = avaliaID t (Function.update x v b) F a :=
                          ih (by omega) a x F hac.1 (by omega) (by
                            change s.mapa[a]?.getD 0 < F
                            omega)
                    have hright : avaliaID r.1 x F (s.mapa[c]?.getD 0) =
                        avaliaID t (Function.update x v b) F c := by
                      calc
                        avaliaID r.1 x F (s.mapa[c]?.getD 0) =
                            avaliaID s.tabela x F (s.mapa[c]?.getD 0) :=
                          avaliaID_extensao hext x hs.1 F _ hcml (by omega)
                        _ = avaliaID t (Function.update x v b) F c :=
                          ih (by omega) c x F hac.2 (by omega) (by
                            change s.mapa[c]?.getD 0 < F
                            omega)
                    simp only [avaliaID, hrootE, hno]
                    rw [hleft, hright]
            | ou a c =>
                have hac : a < k ∧ c < k := hv k (No.ou a c) hno
                have hrootO : r.1[r.2]? = some
                    (No.ou (s.mapa[a]?.getD 0) (s.mapa[c]?.getD 0)) := by
                  simpa [noRestritoCom] using hroot
                have hchildren := hvr r.2 _ hrootO
                have haRoot : s.mapa[a]?.getD 0 < r.2 := hchildren.1
                have hcRoot : s.mapa[c]?.getD 0 < r.2 := hchildren.2
                have haml : s.mapa[a]?.getD 0 < s.tabela.length := by
                  apply hs.2.2
                  apply getD_mapa_mem
                  omega
                have hcml : s.mapa[c]?.getD 0 < s.tabela.length := by
                  apply hs.2.2
                  apply getD_mapa_mem
                  omega
                cases f with
                | zero => omega
                | succ F =>
                    have hleft : avaliaID r.1 x F (s.mapa[a]?.getD 0) =
                        avaliaID t (Function.update x v b) F a := by
                      calc
                        avaliaID r.1 x F (s.mapa[a]?.getD 0) =
                            avaliaID s.tabela x F (s.mapa[a]?.getD 0) :=
                          avaliaID_extensao hext x hs.1 F _ haml (by omega)
                        _ = avaliaID t (Function.update x v b) F a :=
                          ih (by omega) a x F hac.1 (by omega) (by
                            change s.mapa[a]?.getD 0 < F
                            omega)
                    have hright : avaliaID r.1 x F (s.mapa[c]?.getD 0) =
                        avaliaID t (Function.update x v b) F c := by
                      calc
                        avaliaID r.1 x F (s.mapa[c]?.getD 0) =
                            avaliaID s.tabela x F (s.mapa[c]?.getD 0) :=
                          avaliaID_extensao hext x hs.1 F _ hcml (by omega)
                        _ = avaliaID t (Function.update x v b) F c :=
                          ih (by omega) c x F hac.2 (by omega) (by
                            change s.mapa[c]?.getD 0 < F
                            omega)
                    simp only [avaliaID, hrootO, hno]
                    rw [hleft, hright]

/-- Correção da restrição memoizada de um ID depois da tabela inteira. -/
theorem avaliaID_restringeIDMemo (t : List (No n)) (hv : ValidaID t) (v : Fin n) (b : Bool)
    (base : List (No n)) (hb : ValidaID base) (i : ℕ) (hi : i < t.length)
    (x : Fin n → Bool) (f : ℕ) (hif : i < f)
    (hrf : (restringeIDMemo t hv v b base i).2 < f) :
    avaliaID (restringeIDMemo t hv v b base i).1 x f
      (restringeIDMemo t hv v b base i).2 = avaliaID t (Function.update x v b) f i := by
  exact avaliaID_restringeAte t hv v b base hb t.length (Nat.le_refl _) i x f hi hif hrf

#print axioms TGLExt.ODAGDaEliminacao.avaliaID_restringeAte
#print axioms TGLExt.ODAGDaEliminacao.avaliaID_restringeIDMemo

/-- Eliminação existencial com as duas restrições topológicas. A primeira face parte da própria
 tabela, preservando todos os IDs externos; a segunda usa a tabela da primeira como base. -/
def eliminaIDMemo (t : List (No n)) (hv : ValidaID t) (v : Fin n) (i : ℕ) : List (No n) × ℕ :=
  let a := restringeIDMemo t hv v false t i
  let b := restringeIDMemo t hv v true a.1 i
  internoNo (.ou a.2 b.2) b.1

/-- A eliminação topológica preserva validade, todos os IDs antigos e produz raiz válida. -/
theorem eliminaIDMemo_propriedades (t : List (No n)) (hv : ValidaID t) (v : Fin n) (i : ℕ)
    (hi : i < t.length) :
    let r := eliminaIDMemo t hv v i
    ValidaID r.1 ∧ Extensao t r.1 ∧ r.2 < r.1.length := by
  let a := restringeIDMemo t hv v false t i
  have ha := restringeIDMemo_propriedades t hv v false t hv i hi
  let b := restringeIDMemo t hv v true a.1 i
  have hb := restringeIDMemo_propriedades t hv v true a.1 ha.1 i hi
  have hparent : filhosID (No.ou (n := n) a.2 b.2) b.1.length := by
    exact ⟨lt_of_lt_of_le ha.2.2 (extensao_length hb.2.1), hb.2.2⟩
  refine ⟨internoNo_validaID _ _ hb.1 hparent, ?_, internoNo_limite _ _⟩
  exact extensao_trans ha.2.1 (extensao_trans hb.2.1 (internoNo_extensao _ _))

/-- A eliminação topológica lê exatamente a disjunção das duas faces da tabela original. -/
theorem avaliaID_eliminaIDMemo (t : List (No n)) (hv : ValidaID t) (v : Fin n) (i : ℕ)
    (hi : i < t.length) (x : Fin n → Bool) (f : ℕ)
    (hif : i + 1 < f) (hrf : (eliminaIDMemo t hv v i).2 < f) :
    avaliaID (eliminaIDMemo t hv v i).1 x f (eliminaIDMemo t hv v i).2 =
      ouOpcao (avaliaID t (Function.update x v false) f i)
        (avaliaID t (Function.update x v true) f i) := by
  let a := restringeIDMemo t hv v false t i
  have ha := restringeIDMemo_propriedades t hv v false t hv i hi
  let b := restringeIDMemo t hv v true a.1 i
  have hb := restringeIDMemo_propriedades t hv v true a.1 ha.1 i hi
  let r := internoNo (No.ou (n := n) a.2 b.2) b.1
  have hparent : filhosID (No.ou (n := n) a.2 b.2) b.1.length := by
    exact ⟨lt_of_lt_of_le ha.2.2 (extensao_length hb.2.1), hb.2.2⟩
  have hvr : ValidaID r.1 := internoNo_validaID _ _ hb.1 hparent
  have hroot : r.1[r.2]? = some (No.ou a.2 b.2) := internoNo_getElem? _ _
  have hchildren : a.2 < r.2 ∧ b.2 < r.2 := hvr r.2 _ hroot
  have hextA : Extensao a.1 r.1 := extensao_trans hb.2.1 (internoNo_extensao _ _)
  have hextB : Extensao b.1 r.1 := internoNo_extensao _ _
  have hrf' : r.2 < f := by simpa [r, b, a, eliminaIDMemo] using hrf
  cases f with
  | zero => omega
  | succ F =>
      have hleft : avaliaID r.1 x F a.2 = avaliaID t (Function.update x v false) F i := by
        calc
          avaliaID r.1 x F a.2 = avaliaID a.1 x F a.2 :=
            avaliaID_extensao hextA x ha.1 F a.2 ha.2.2 (by omega)
          _ = avaliaID t (Function.update x v false) F i :=
            avaliaID_restringeIDMemo t hv v false t hv i hi x F (by omega) (by
              change a.2 < F
              omega)
      have hright : avaliaID r.1 x F b.2 = avaliaID t (Function.update x v true) F i := by
        calc
          avaliaID r.1 x F b.2 = avaliaID b.1 x F b.2 :=
            avaliaID_extensao hextB x hb.1 F b.2 hb.2.2 (by omega)
          _ = avaliaID t (Function.update x v true) F i :=
            avaliaID_restringeIDMemo t hv v true a.1 ha.1 i hi x F (by omega) (by
              change b.2 < F
              omega)
      change avaliaID r.1 x (F + 1) r.2 = _
      conv_lhs => simp only [avaliaID, hroot]
      rw [hleft, hright]
      have hfalse := avaliaID_estavel t (Function.update x v false) hv (F + 1) F i (by omega) (by omega)
      have htrue := avaliaID_estavel t (Function.update x v true) hv (F + 1) F i (by omega) (by omega)
      rw [hfalse, htrue]
      rfl

/-- A eliminação topológica realiza o quantificador existencial booleano. -/
theorem avaliaID_eliminaIDMemo_existe (t : List (No n)) (hv : ValidaID t) (v : Fin n) (i : ℕ)
    (hi : i < t.length) (x : Fin n → Bool) (f : ℕ)
    (hif : i + 1 < f) (hrf : (eliminaIDMemo t hv v i).2 < f) :
    avaliaID (eliminaIDMemo t hv v i).1 x f (eliminaIDMemo t hv v i).2 = some true ↔
      ∃ b, avaliaID t (Function.update x v b) f i = some true := by
  obtain ⟨v0, h0⟩ := avaliaID_presente t (Function.update x v false) hv f i (by omega) (by omega)
  obtain ⟨v1, h1⟩ := avaliaID_presente t (Function.update x v true) hv f i (by omega) (by omega)
  rw [avaliaID_eliminaIDMemo t hv v i hi x f hif hrf]
  simp [ouOpcao, h0, h1]

#print axioms TGLExt.ODAGDaEliminacao.eliminaIDMemo_propriedades
#print axioms TGLExt.ODAGDaEliminacao.avaliaID_eliminaIDMemo
#print axioms TGLExt.ODAGDaEliminacao.avaliaID_eliminaIDMemo_existe

end TGLExt.ODAGDaEliminacao
