import TGLExt.LeitorDaFormula
import TGLExt.Fronteira418.SelecaoEntreMaquinas
import TGLExt.Fronteira418.LoopRun
import TGLExt.Fronteira418.NomePorIteracao
import TGLExt.PolynomialFuelInput
import TGLExt.ATetelestaiNaTM2
import TGLExt.OQueSeparaDaFronteira
import TGLExt.CLRSLean.Chapter_34.Section_34_4_NP_Completeness_Proofs.GeneralCircuit.Encoding
import TGLExt.CLRSLean.Chapter_34.Section_34_4_NP_Completeness_Proofs.PolyBuilder.Machine
import TGLExt.CLRSLean.Chapter_34.Section_34_4_NP_Completeness_Proofs.PolyBuilder.FixedPairSameInputConcat
import TGLExt.CLRSLean.Chapter_34.Section_34_4_NP_Completeness_Proofs.PolyBuilder.ListMap
import Std.Data.HashMap

set_option autoImplicit false

/-!
# DAG da eliminação sem distribuir os ramos

Um circuito booleano guarda `E` e `OU` sem transformar a disjunção dos ramos num produto de
cláusulas. A restrição substitui uma letra; a eliminação forma a disjunção das duas fibras.
A correção é provada na avaliação: os decisores do DAG (direto, canônico, nomeado, indexado, internado, por
hash, por suporte, memoizado, topológico, canônico, compactado, canônico desde a entrada e internamente
canônico) devolvem exatamente `SAT` (nos de valor opcional, `some true` exatamente em `SAT`).

Na fita, as peças da execução são máquinas TM2 com relógio polinomial: a procura de um nó numa tabela
codificada (`procuraNo_computaEmTempoPolinomial`), a cópia da tabela, o interning de um nó, as células
canônicas `internoE` e `internoOU`, a volta do laço pós-fixado que interna um DAG codificado
(`rodada_computaEmTempoPolinomial`) e o leitor do bit da resposta (`leitorResposta_computaEmTempoPolinomial`).
A eliminação das letras não é feita na fita: para cada decisor, existir uma TM2 polinomial que o compute na
entrada crua é exatamente `AFronteira` (`fronteiraDoSuporte_e_fronteira`,
`fronteiraDoCompactadoCanonico_e_fronteira`, `fronteiraDoDag_e_fronteira`,
`fronteiraDoCompactadoCanonicoInterno_e_fronteira`), e escrever em tempo polinomial o DAG constante da
resposta também (`escritorRespostaZero_e_fronteira`).

As cotas provadas são superiores: uma eliminação canônica no máximo duplica o circuito e acrescenta um nó
(`tamanho_eliminaCanon`); a tabela indexada fica em `2^n·(tamanho (dagFormula f) + 1)` nós
(`tabela_indexada_tamanho`); na ordem intercalada x₀, y₀, x₁, y₁, … das igualdades, partindo de um estado
limpo e sem repetição, toda tabela fica em 24·(número de pares) + 5 (`cota_take_ordemPares`). As condições
de cota polinomial das tabelas em toda fórmula ficam como proposições; a de toda lista de letras e a dos
prefixos da ordem natural são refutadas em `ACotaDosEstadosCanonicosNaoExiste` e
`ACotaNosPrefixosNaoExiste`. Não há cota polinomial do decisor em toda fórmula; `AFronteira` segue [OPEN].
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


/-- Um interning acrescenta no máximo um registro à tabela. -/
theorem internoNo_tamanho_tabela (no : No n) (t : List (No n)) :
    (internoNo no t).1.length ≤ t.length + 1 := by
  cases h : procuraNo no t <;> simp [internoNo, h]

/-- O interning de um DAG acrescenta no máximo um registro por construtor sintático. -/
theorem internoDAG_tamanho_tabela (d : Dag n) (t : List (No n)) :
    (internoDAG d t).1.length ≤ t.length + tamanho d := by
  induction d generalizing t with
  | falso => simpa [internoDAG, tamanho] using internoNo_tamanho_tabela (No.falso (n := n)) t
  | verdadeiro =>
      simpa [internoDAG, tamanho] using internoNo_tamanho_tabela (No.verdadeiro (n := n)) t
  | letra l => simpa [internoDAG, tamanho] using internoNo_tamanho_tabela (No.letra l) t
  | e a b iha ihb =>
      have ha := iha t
      have hb := ihb (internoDAG a t).1
      have hp := internoNo_tamanho_tabela
        (No.e (internoDAG a t).2 (internoDAG b (internoDAG a t).1).2)
        (internoDAG b (internoDAG a t).1).1
      simp only [internoDAG, tamanho]
      omega
  | ou a b iha ihb =>
      have ha := iha t
      have hb := ihb (internoDAG a t).1
      have hp := internoNo_tamanho_tabela
        (No.ou (internoDAG a t).2 (internoDAG b (internoDAG a t).1).2)
        (internoDAG b (internoDAG a t).1).1
      simp only [internoDAG, tamanho]
      omega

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

/-- Forma da reindexação para uma raiz viva com o combustível padrão. -/
theorem avaliaID_raiz_reindexada (ρ : ℕ → ℕ) {origem destino : List (No n)}
    (hr : Reindexa ρ origem destino) (x : Fin n → Bool) (hv : ValidaID origem)
    (i : ℕ) (hi : i < origem.length) :
    avaliaID destino x (origem.length + 1) (ρ i) = avaliaID origem x (origem.length + 1) i := by
  exact avaliaID_reindexa ρ hr x hv (origem.length + 1) i hi (by omega)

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

/-- A fronteira escrita para o decisor incremental por suporte: uma TM2 polinomial que o compute. -/
def FronteiraDoSuporte : Prop :=
  Nonempty (Turing.TM2ComputableInPolyTime codificaSoFormula codificaSaida
    (fun f => decideSuporte (paraCNF f)))

/-- Existir uma TM2 polinomial para o decisor por suporte é exatamente `AFronteira`, sem hipótese semântica extra. -/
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

/-- Trabalho estrutural da procura: uma unidade por chamada, sem contar transições TM2. -/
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

/-- Custo abstrato de um nó no modelo de células de lista: avaliação e acessos aos filhos. -/
def trabalhoSuporteNo : No n → ℕ
  | .falso => 1
  | .verdadeiro => 1
  | .letra _ => 1
  | .e a b => 1 + (a + 1) + (b + 1)
  | .ou a b => 1 + (a + 1) + (b + 1)

/-- Custo da construção bottom-up no modelo de listas: acesso à entrada, `append` do prefixo
 e avaliação do nó. Não é uma contagem de transições TM2. -/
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

/-- Passo por suporte com suporte compartilhado e eliminação inteiramente topológica. -/
def passoVariavelTop (s : EstadoPendente n) (hv : ValidaID s.tabela) (v : Fin n) : EstadoPendente n :=
  let suporte : List Bool := suporteTabela s.tabela v
  let j : List (No n) × ℕ := juntaIDs s.tabela (dentroComSuporte suporte s.raizes)
  have hd : ∀ i ∈ dentroComSuporte suporte s.raizes, i < s.tabela.length := by
    intro i hi
    have hi' : i ∈ dentroComSuporte (suporteTabela s.tabela v) s.raizes := by
      simpa [suporte] using hi
    rw [dentroComSuporte_e s.tabela hv v s.raizes s.hb] at hi'
    exact s.hb i (mem_dentroDaVariavel.mp hi').1
  have hjp : ValidaID j.1 ∧ Extensao s.tabela j.1 ∧ j.2 < j.1.length := by
    simpa [j] using juntaIDs_propriedades s.tabela hv (dentroComSuporte suporte s.raizes) hd
  let e : List (No n) × ℕ := eliminaIDMemo j.1 hjp.1 v j.2
  have hep : ValidaID e.1 ∧ Extensao j.1 e.1 ∧ e.2 < e.1.length := by
    simpa [e] using eliminaIDMemo_propriedades j.1 hjp.1 v j.2 hjp.2.2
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

/-- O passo inteiramente topológico preserva a validade. -/
theorem passoVariavelTop_validaID (s : EstadoPendente n) (hv : ValidaID s.tabela) (v : Fin n) :
    ValidaID (passoVariavelTop s hv v).tabela := by
  let suporte : List Bool := suporteTabela s.tabela v
  let j : List (No n) × ℕ := juntaIDs s.tabela (dentroComSuporte suporte s.raizes)
  have hd : ∀ i ∈ dentroComSuporte suporte s.raizes, i < s.tabela.length := by
    intro i hi
    have hi' : i ∈ dentroComSuporte (suporteTabela s.tabela v) s.raizes := by simpa [suporte] using hi
    rw [dentroComSuporte_e s.tabela hv v s.raizes s.hb] at hi'
    exact s.hb i (mem_dentroDaVariavel.mp hi').1
  have hjp := juntaIDs_propriedades s.tabela hv (dentroComSuporte suporte s.raizes) hd
  have hep := eliminaIDMemo_propriedades j.1 hjp.1 v j.2 hjp.2.2
  simpa [passoVariavelTop, suporte, j] using hep.1

/-- O passo inteiramente topológico nunca diminui a tabela. -/
theorem passoVariavelTop_tamanho (s : EstadoPendente n) (hv : ValidaID s.tabela) (v : Fin n) :
    s.tabela.length ≤ (passoVariavelTop s hv v).tabela.length := by
  let suporte : List Bool := suporteTabela s.tabela v
  let j : List (No n) × ℕ := juntaIDs s.tabela (dentroComSuporte suporte s.raizes)
  have hd : ∀ i ∈ dentroComSuporte suporte s.raizes, i < s.tabela.length := by
    intro i hi
    have hi' : i ∈ dentroComSuporte (suporteTabela s.tabela v) s.raizes := by simpa [suporte] using hi
    rw [dentroComSuporte_e s.tabela hv v s.raizes s.hb] at hi'
    exact s.hb i (mem_dentroDaVariavel.mp hi').1
  have hjp := juntaIDs_propriedades s.tabela hv (dentroComSuporte suporte s.raizes) hd
  have hep := eliminaIDMemo_propriedades j.1 hjp.1 v j.2 hjp.2.2
  have he : Extensao s.tabela (eliminaIDMemo j.1 hjp.1 v j.2).1 :=
    extensao_trans hjp.2.1 hep.2.1
  simpa [passoVariavelTop, suporte, j] using extensao_length he

/-- O passo inteiramente topológico realiza a mesma eliminação existencial na leitura conjunta. -/
theorem leituraPendente_passoVariavelTop (s : EstadoPendente n) (hv : ValidaID s.tabela)
    (v : Fin n) (x : Fin n → Bool) :
    leituraPendente (passoVariavelTop s hv v) x = true ↔
      ∃ b, leituraPendente s (Function.update x v b) = true := by
  let suporte : List Bool := suporteTabela s.tabela v
  let j : List (No n) × ℕ := juntaIDs s.tabela (dentroComSuporte suporte s.raizes)
  have hd : ∀ i ∈ dentroComSuporte suporte s.raizes, i < s.tabela.length := by
    intro i hi
    have hi' : i ∈ dentroComSuporte (suporteTabela s.tabela v) s.raizes := by simpa [suporte] using hi
    rw [dentroComSuporte_e s.tabela hv v s.raizes s.hb] at hi'
    exact s.hb i (mem_dentroDaVariavel.mp hi').1
  have hjp : ValidaID j.1 ∧ Extensao s.tabela j.1 ∧ j.2 < j.1.length := by
    simpa [j] using juntaIDs_propriedades s.tabela hv (dentroComSuporte suporte s.raizes) hd
  let e : List (No n) × ℕ := eliminaIDMemo j.1 hjp.1 v j.2
  have hep : ValidaID e.1 ∧ Extensao j.1 e.1 ∧ e.2 < e.1.length := by
    simpa [e] using eliminaIDMemo_propriedades j.1 hjp.1 v j.2 hjp.2.2
  have hext : Extensao s.tabela e.1 := extensao_trans hjp.2.1 hep.2.1
  have hfora_eq : foraComSuporte suporte s.raizes = foraDaVariavel s.tabela v s.raizes := by
    simpa [suporte] using foraComSuporte_e s.tabela hv v s.raizes s.hb
  have hdentro_eq : dentroComSuporte suporte s.raizes = dentroDaVariavel s.tabela v s.raizes := by
    simpa [suporte] using dentroComSuporte_e s.tabela hv v s.raizes s.hb
  let f : ℕ := (passoVariavelTop s hv v).tabela.length + 1
  have hfe : f = e.1.length + 1 := rfl
  have hf : ∀ i ∈ s.raizes, i + 1 < f := by
    intro i hi
    have hi0 := s.hb i hi
    have hlen := extensao_length hext
    omega
  have hjf : j.2 + 1 < f := by
    have hlen := extensao_length hep.2.1
    omega
  have hef : e.2 < f := by
    rw [hfe]
    exact Nat.lt_succ_of_lt hep.2.2
  change avaliaRaizesCom f e.1 x (foraComSuporte suporte s.raizes ++ [e.2]) = true ↔
    ∃ b, avaliaPendente (s.tabela.length + 1) s (Function.update x v b) = true
  have hfora_ext : avaliaRaizesCom f e.1 x (foraComSuporte suporte s.raizes) =
      avaliaRaizesCom f s.tabela x (foraComSuporte suporte s.raizes) := by
    unfold avaliaRaizesCom
    apply all_eq_of_pointwise
    intro i hi
    have hi' : i ∈ foraDaVariavel s.tabela v s.raizes := by rwa [← hfora_eq]
    have hir := (mem_foraDaVariavel.mp hi').1
    have hfi := hf i hir
    rw [avaliaID_extensao hext x hv f i (s.hb i hir) (by omega)]
  have hfora_update (b : Bool) :
      avaliaRaizesCom f s.tabela (Function.update x v b) (foraComSuporte suporte s.raizes) =
        avaliaRaizesCom f s.tabela x (foraComSuporte suporte s.raizes) := by
    rw [hfora_eq]
    exact avaliaRaizesCom_fora_update s.tabela hv v s.raizes s.hb x b f (fun i hi => by have h := hf i hi; omega)
  have hjunta (b : Bool) :
      avaliaID j.1 (Function.update x v b) f j.2 =
        some (avaliaRaizesCom f s.tabela (Function.update x v b) (dentroComSuporte suporte s.raizes)) := by
    have hj := avaliaID_juntaIDs s.tabela hv (dentroComSuporte suporte s.raizes) hd
      (Function.update x v b) f (fun i hi => by
        have hi' : i ∈ dentroDaVariavel s.tabela v s.raizes := by rwa [← hdentro_eq]
        exact hf i (mem_dentroDaVariavel.mp hi').1) (by
          change j.2 < f
          omega)
    simpa only [avaliaRaizesCom, j] using hj
  have hetrue : avaliaID e.1 x f e.2 = some true ↔
      ∃ b, avaliaRaizesCom f s.tabela (Function.update x v b)
        (dentroComSuporte suporte s.raizes) = true := by
    have he := avaliaID_eliminaIDMemo_existe j.1 hjp.1 v j.2 hjp.2.2 x f hjf hef
    have he' : avaliaID e.1 x f e.2 = some true ↔
        ∃ b, avaliaID j.1 (Function.update x v b) f j.2 = some true := by
      simpa [e] using he
    rw [he']
    simp_rw [hjunta]
    simp
  have hstable (b : Bool) :
      avaliaRaizesCom f s.tabela (Function.update x v b) s.raizes =
        avaliaRaizesCom (s.tabela.length + 1) s.tabela (Function.update x v b) s.raizes := by
    exact avaliaLista_estavel s.tabela hv (Function.update x v b) f (s.tabela.length + 1)
      s.raizes (fun i hi => by have h := hf i hi; omega) (fun i hi => by have h := s.hb i hi; omega)
  have hpart (b : Bool) :
      avaliaRaizesCom f s.tabela (Function.update x v b) s.raizes = true ↔
        avaliaRaizesCom f s.tabela x (foraComSuporte suporte s.raizes) = true ∧
          avaliaRaizesCom f s.tabela (Function.update x v b)
            (dentroComSuporte suporte s.raizes) = true := by
    rw [hfora_eq, hdentro_eq, avaliaRaizesCom_particao,
      avaliaRaizesCom_fora_update s.tabela hv v s.raizes s.hb x b f
        (fun i hi => by have h := hf i hi; omega)]
  have horig (b : Bool) :
      avaliaPendente (s.tabela.length + 1) s (Function.update x v b) = true ↔
        avaliaRaizesCom f s.tabela (Function.update x v b) s.raizes = true := by
    unfold avaliaPendente
    rw [← hstable b]
  have hfinal (b : Bool) :
      avaliaPendente (s.tabela.length + 1) s (Function.update x v b) = true ↔
        avaliaRaizesCom f s.tabela x (foraComSuporte suporte s.raizes) = true ∧
          avaliaRaizesCom f s.tabela (Function.update x v b)
            (dentroComSuporte suporte s.raizes) = true :=
    (horig b).trans (hpart b)
  rw [avaliaRaizesCom_append_eq_true, avaliaRaizesCom_singleton_eq_true, hfora_ext, hetrue]
  simp_rw [hfinal]
  constructor
  · rintro ⟨ha, b, hb⟩
    exact ⟨b, ha, hb⟩
  · rintro ⟨b, ha, hb⟩
    exact ⟨ha, b, hb⟩

/-- Estado válido depois de um passo inteiramente topológico. -/
def passoValidoTop (s : EstadoValido n) (v : Fin n) : EstadoValido n where
  estado := passoVariavelTop s.estado s.valida v
  valida := passoVariavelTop_validaID s.estado s.valida v

@[simp] theorem passoValidoTop_estado (s : EstadoValido n) (v : Fin n) :
    (passoValidoTop s v).estado = passoVariavelTop s.estado s.valida v := rfl

/-- Iteração inteiramente topológica na ordem fornecida. -/
def iteraSuporteTop : List (Fin n) → EstadoValido n → EstadoValido n
  | [], s => s
  | v :: vs, s => iteraSuporteTop vs (passoValidoTop s v)

/-- A iteração topológica abre exatamente as variáveis da lista e preserva as demais. -/
theorem leitura_iteraSuporteTop (vs : List (Fin n)) (s : EstadoValido n) (x : Fin n → Bool) :
    leituraPendente (iteraSuporteTop vs s).estado x = true ↔
      ∃ y, concordaFora vs x y ∧ leituraPendente s.estado y = true := by
  induction vs generalizing s x with
  | nil =>
      simp only [iteraSuporteTop]
      constructor
      · intro h
        exact ⟨x, by simp [concordaFora], h⟩
      · rintro ⟨y, h, hy⟩
        have hyx : y = x := funext fun i => h i (by simp)
        rwa [hyx] at hy
  | cons i is ih =>
      simp only [iteraSuporteTop]
      rw [ih]
      simp only [passoValidoTop_estado]
      simp_rw [leituraPendente_passoVariavelTop]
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

/-- Depois de todas as variáveis, a palavra inicial é irrelevante também na versão topológica. -/
theorem leitura_iteraSuporteTop_todas (s : EstadoValido n) (x : Fin n → Bool) :
    leituraPendente (iteraSuporteTop (List.finRange n) s).estado x = true ↔
      ∃ y, leituraPendente s.estado y = true := by
  rw [leitura_iteraSuporteTop]
  constructor
  · rintro ⟨y, _, hy⟩
    exact ⟨y, hy⟩
  · rintro ⟨y, hy⟩
    refine ⟨y, ?_, hy⟩
    intro i hi
    simp at hi

/-- Decisor SAT com suporte e ambas as restrições calculados topologicamente. -/
def decideSuporteTop (f : CNF n) : Bool :=
  leituraPendente (iteraSuporteTop (List.finRange n) (inicialSuporte f)).estado (fun _ => false)

/-- O decisor inteiramente topológico é exatamente SAT. -/
theorem decideSuporteTop_e_sat (f : CNF n) : decideSuporteTop f = true ↔ SAT f := by
  unfold decideSuporteTop
  rw [leitura_iteraSuporteTop_todas]
  constructor
  · rintro ⟨y, hy⟩
    exact (dagFormula_sat f).mp ⟨y, (leitura_inicialSuporte f y).mp hy⟩
  · intro h
    obtain ⟨y, hy⟩ := (dagFormula_sat f).mpr h
    exact ⟨y, (leitura_inicialSuporte f y).mpr hy⟩

/-- O decisor topológico tem o mesmo bit que o decisor original. -/
theorem decideSuporteTop_e (f : CNF n) : decideSuporteTop f = decideSuporte f := by
  apply Bool.eq_iff_iff.mpr
  exact (decideSuporteTop_e_sat f).trans (decideSuporte_e_sat f).symm

/-- Na entrada crua da fronteira, o decisor topológico é `decideSAT`. -/
theorem decideSuporteTop_paraCNF (f : FormulaCrua) :
    decideSuporteTop (paraCNF f) = decideSAT f := by
  rw [decideSuporteTop_e]
  exact decideSuporte_paraCNF f

/-- O custo de leitura de um nó vale fora da tabela também: fora do domínio, é o terminal falso. -/
theorem trabalhoSuporteNo_global (t : List (No n)) (hv : ValidaID t) (k : ℕ) :
    trabalhoSuporteNo (t[k]?.getD .falso) ≤ 2 * k + 1 := by
  by_cases hk : k < t.length
  · exact trabalhoSuporteNo_limitado t hv k hk
  · have hn := List.getElem?_eq_none (show t.length ≤ k by omega)
    simp [hn, trabalhoSuporteNo]

/-- Orçamento conservador de um passo da restrição, no modelo de células de lista:
 lê o nó antigo, consulta os destinos dos filhos, procura o nó novo e admite os dois appends. -/
def orcamentoPassoRestricao (t : List (No n)) (v : Fin n) (b : Bool) (k : ℕ)
    (s : EstadoRestricao n) : ℕ :=
  (k + 1) + trabalhoSuporteNo (t[k]?.getD .falso) + s.mapa.length + s.tabela.length +
    trabalhoProcura (noRestritoCom v b s.mapa (t[k]?.getD .falso)) s.tabela

/-- Um passo da restrição é limitado pela posição antiga e pela tabela atual. -/
theorem orcamentoPassoRestricao_limitado (t : List (No n)) (hv : ValidaID t) (v : Fin n) (b : Bool)
    (k : ℕ) (s : EstadoRestricao n) (hml : s.mapa.length = k) :
    orcamentoPassoRestricao t v b k s ≤ 4 * k + 2 * s.tabela.length + 3 := by
  have hno := trabalhoSuporteNo_global t hv k
  have hp := trabalhoProcura_limitado (noRestritoCom v b s.mapa (t[k]?.getD .falso)) s.tabela
  simp only [orcamentoPassoRestricao, hml]
  omega

/-- Cada passo da restrição só pode acrescentar nós. -/
theorem restringeAte_length_passo (t : List (No n)) (v : Fin n) (b : Bool) (base : List (No n)) (k : ℕ) :
    (restringeAte t v b base k).tabela.length ≤ (restringeAte t v b base (k + 1)).tabela.length := by
  exact extensao_length (internoNo_extensao
    (noRestritoCom v b (restringeAte t v b base k).mapa (t[k]?.getD .falso))
    (restringeAte t v b base k).tabela)

/-- O tamanho da tabela é monotônico entre quaisquer dois prefixos. -/
theorem restringeAte_length_mono (t : List (No n)) (v : Fin n) (b : Bool) (base : List (No n)) :
    ∀ j k : ℕ, j ≤ k →
      (restringeAte t v b base j).tabela.length ≤ (restringeAte t v b base k).tabela.length := by
  intro j k
  induction k generalizing j with
  | zero =>
      intro hj
      have hj0 : j = 0 := by omega
      subst j
      exact Nat.le_refl _
  | succ k ih =>
      intro hj
      by_cases hje : j = k + 1
      · subst j; exact Nat.le_refl _
      · exact le_trans (ih j (by omega)) (restringeAte_length_passo t v b base k)

/-- Orçamento acumulado da restrição dos primeiros `k` nós. -/
def orcamentoRestricaoAte (t : List (No n)) (v : Fin n) (b : Bool) (base : List (No n)) : ℕ → ℕ
  | 0 => 0
  | k + 1 => orcamentoRestricaoAte t v b base k +
      orcamentoPassoRestricao t v b k (restringeAte t v b base k)

/-- O orçamento dos primeiros `k` nós depende de `k` e da tabela final desse prefixo. -/
theorem orcamentoRestricaoAte_cota (t : List (No n)) (hv : ValidaID t) (v : Fin n) (b : Bool)
    (base : List (No n)) :
    ∀ k : ℕ, k ≤ t.length → orcamentoRestricaoAte t v b base k ≤
      k * (4 * k + 2 * (restringeAte t v b base k).tabela.length + 3) := by
  intro k
  induction k with
  | zero => intro; simp [orcamentoRestricaoAte]
  | succ k ih =>
      intro hk
      have hml := restringeAte_mapa_length t v b base k
      have hstep0 := orcamentoPassoRestricao_limitado t hv v b k (restringeAte t v b base k) hml
      have hmono := restringeAte_length_mono t v b base k (k + 1) (by omega)
      have hstep : orcamentoPassoRestricao t v b k (restringeAte t v b base k) ≤
          4 * k + 2 * (restringeAte t v b base (k + 1)).tabela.length + 3 := by omega
      have hrec := ih (by omega)
      have hprod : k * (4 * k + 2 * (restringeAte t v b base k).tabela.length + 3) ≤
          k * (4 * k + 2 * (restringeAte t v b base (k + 1)).tabela.length + 3) :=
        Nat.mul_le_mul_left _ (by omega)
      calc
        orcamentoRestricaoAte t v b base (k + 1) = orcamentoRestricaoAte t v b base k +
            orcamentoPassoRestricao t v b k (restringeAte t v b base k) := rfl
        _ ≤ k * (4 * k + 2 * (restringeAte t v b base (k + 1)).tabela.length + 3) +
            (4 * k + 2 * (restringeAte t v b base (k + 1)).tabela.length + 3) :=
          Nat.add_le_add (le_trans hrec hprod) hstep
        _ = (k + 1) * (4 * k + 2 * (restringeAte t v b base (k + 1)).tabela.length + 3) := by ring
        _ ≤ (k + 1) * (4 * (k + 1) + 2 * (restringeAte t v b base (k + 1)).tabela.length + 3) :=
          Nat.mul_le_mul_left _ (by omega)

/-- Restrição completa: `|t|·(4|t| + 2|tFinal| + 3)` no modelo conservador declarado. -/
theorem orcamentoRestricaoCompleta_cota (t : List (No n)) (hv : ValidaID t) (v : Fin n) (b : Bool)
    (base : List (No n)) :
    orcamentoRestricaoAte t v b base t.length ≤
      t.length * (4 * t.length + 2 * (restringeAte t v b base t.length).tabela.length + 3) :=
  orcamentoRestricaoAte_cota t hv v b base t.length (Nat.le_refl _)

/-- Se a entrada e a saída da restrição são limitadas por `p.eval L`, o orçamento é `(6p²+3p).eval L`. -/
theorem orcamentoRestricaoCompleta_polinomial (t : List (No n)) (hv : ValidaID t) (v : Fin n) (b : Bool)
    (base : List (No n)) (L : ℕ) (p : Polynomial ℕ)
    (ht : t.length ≤ p.eval L)
    (hf : (restringeAte t v b base t.length).tabela.length ≤ p.eval L) :
    orcamentoRestricaoAte t v b base t.length ≤ (6 * p ^ 2 + 3 * p).eval L := by
  have heval : (6 * p ^ 2 + 3 * p).eval L = 6 * (p.eval L) ^ 2 + 3 * p.eval L := by simp
  rw [heval]
  calc
    orcamentoRestricaoAte t v b base t.length ≤
        t.length * (4 * t.length + 2 * (restringeAte t v b base t.length).tabela.length + 3) :=
      orcamentoRestricaoCompleta_cota t hv v b base
    _ ≤ p.eval L * (4 * p.eval L + 2 * p.eval L + 3) := Nat.mul_le_mul ht (by omega)
    _ = 6 * (p.eval L) ^ 2 + 3 * p.eval L := by ring

/-- Iterar uma concatenação é iterar o segundo bloco depois do primeiro. -/
theorem iteraSuporteTop_append (a b : List (Fin n)) (s : EstadoValido n) :
    iteraSuporteTop (a ++ b) s = iteraSuporteTop b (iteraSuporteTop a s) := by
  induction a generalizing s with
  | nil => rfl
  | cons v vs ih =>
      simp only [List.cons_append, iteraSuporteTop]
      exact ih _

/-- A tabela produzida pela iteração topológica nunca diminui. -/
theorem iteraSuporteTop_tamanho (vs : List (Fin n)) (s : EstadoValido n) :
    s.estado.tabela.length ≤ (iteraSuporteTop vs s).estado.tabela.length := by
  induction vs generalizing s with
  | nil => exact Nat.le_refl _
  | cons v vs ih =>
      simp only [iteraSuporteTop]
      exact le_trans (passoVariavelTop_tamanho s.estado s.valida v) (ih (passoValidoTop s v))

/-- CONDIÇÃO EM ABERTO, sem habitante construído: todos os estados alcançados pela iteração,
para toda lista de variáveis, têm tabela mais raízes limitadas por um polinômio da entrada crua. -/
def CotaPolinomialDosEstadosTop : Prop :=
  ∃ p : Polynomial ℕ, ∀ (f : FormulaCrua) (vs : List (Fin (nomesDaFita f))),
    let s := (iteraSuporteTop vs (inicialSuporte (paraCNF f))).estado
    s.tabela.length + s.raizes.length ≤ p.eval (codificaSoFormula f).length

/-- Forma natural da cota da restrição sob uma barreira comum `B`. -/
theorem orcamentoRestricaoCompleta_por_barreira (t : List (No n)) (hv : ValidaID t) (v : Fin n)
    (b : Bool) (base : List (No n)) (B : ℕ)
    (ht : t.length ≤ B) (hf : (restringeAte t v b base t.length).tabela.length ≤ B) :
    orcamentoRestricaoAte t v b base t.length ≤ 6 * B ^ 2 + 3 * B := by
  calc
    orcamentoRestricaoAte t v b base t.length ≤
        t.length * (4 * t.length + 2 * (restringeAte t v b base t.length).tabela.length + 3) :=
      orcamentoRestricaoCompleta_cota t hv v b base
    _ ≤ B * (4 * B + 2 * B + 3) := Nat.mul_le_mul ht (by omega)
    _ = 6 * B ^ 2 + 3 * B := by ring

/-- Orçamento da eliminação topológica: as duas restrições e a procura do nó OU. -/
def orcamentoEliminaIDMemo (t : List (No n)) (hv : ValidaID t) (v : Fin n) (i : ℕ) : ℕ :=
  let a := restringeIDMemo t hv v false t i
  let b := restringeIDMemo t hv v true a.1 i
  1 + orcamentoRestricaoAte t v false t t.length + orcamentoRestricaoAte t v true a.1 t.length +
    trabalhoProcura (.ou a.2 b.2) b.1

/-- Sob uma barreira `B` para a tabela inicial e as duas faces, a eliminação é quadrática. -/
theorem orcamentoEliminaIDMemo_limitado (t : List (No n)) (hv : ValidaID t) (v : Fin n) (i : ℕ)
    (_hi : i < t.length) (B : ℕ)
    (ht : t.length ≤ B)
    (ha : (restringeAte t v false t t.length).tabela.length ≤ B)
    (hb : (restringeAte t v true (restringeAte t v false t t.length).tabela t.length).tabela.length ≤ B) :
    orcamentoEliminaIDMemo t hv v i ≤ 12 * B ^ 2 + 7 * B + 2 := by
  let a := restringeIDMemo t hv v false t i
  let b := restringeIDMemo t hv v true a.1 i
  have h0 := orcamentoRestricaoCompleta_por_barreira t hv v false t B ht ha
  have h1 : orcamentoRestricaoAte t v true a.1 t.length ≤ 6 * B ^ 2 + 3 * B := by
    apply orcamentoRestricaoCompleta_por_barreira t hv v true a.1 B ht
    simpa [a, restringeIDMemo] using hb
  have hp := trabalhoProcura_limitado (No.ou (n := n) a.2 b.2) b.1
  have hb_len : b.1.length ≤ B := by
    simpa [a, b, restringeIDMemo] using hb
  change 1 + orcamentoRestricaoAte t v false t t.length + orcamentoRestricaoAte t v true a.1 t.length +
    trabalhoProcura (.ou a.2 b.2) b.1 ≤ _
  omega

/-- Forma polinomial da cota da eliminação sob a barreira `p.eval L`. -/
theorem orcamentoEliminaIDMemo_polinomial (t : List (No n)) (hv : ValidaID t) (v : Fin n) (i : ℕ)
    (hi : i < t.length) (L : ℕ) (p : Polynomial ℕ)
    (ht : t.length ≤ p.eval L)
    (ha : (restringeAte t v false t t.length).tabela.length ≤ p.eval L)
    (hb : (restringeAte t v true (restringeAte t v false t t.length).tabela t.length).tabela.length ≤ p.eval L) :
    orcamentoEliminaIDMemo t hv v i ≤ (12 * p ^ 2 + 7 * p + 2).eval L := by
  have heval : (12 * p ^ 2 + 7 * p + 2).eval L = 12 * (p.eval L) ^ 2 + 7 * p.eval L + 2 := by simp
  rw [heval]
  exact orcamentoEliminaIDMemo_limitado t hv v i hi (p.eval L) ht ha hb

/-- Conjunção canônica por IDs: constantes falsas anulam, verdadeiras desaparecem e ramos iguais
 são compartilhados. Só cria um nó `E` quando nenhuma dessas regras se aplica. -/
def internoE (a b : ℕ) (t : List (No n)) : List (No n) × ℕ :=
  if t[a]? = some .falso ∨ t[b]? = some .falso then internoNo .falso t
  else if t[a]? = some .verdadeiro then (t, b)
  else if t[b]? = some .verdadeiro then (t, a)
  else if a = b then (t, a)
  else internoNo (.e a b) t

/-- Disjunção canônica por IDs: constantes verdadeiras anulam, falsas desaparecem e ramos iguais
 são compartilhados. Só cria um nó `OU` quando nenhuma dessas regras se aplica. -/
def internoOU (a b : ℕ) (t : List (No n)) : List (No n) × ℕ :=
  if t[a]? = some .verdadeiro ∨ t[b]? = some .verdadeiro then internoNo .verdadeiro t
  else if t[a]? = some .falso then (t, b)
  else if t[b]? = some .falso then (t, a)
  else if a = b then (t, a)
  else internoNo (.ou a b) t

/-- A conjunção canônica preserva validade, estende a tabela e devolve ID válido. -/
theorem internoE_propriedades (t : List (No n)) (hv : ValidaID t) (a b : ℕ)
    (ha : a < t.length) (hb : b < t.length) :
    let r := internoE a b t
    ValidaID r.1 ∧ Extensao t r.1 ∧ r.2 < r.1.length := by
  by_cases h0 : t[a]? = some (No.falso (n := n)) ∨ t[b]? = some No.falso
  · simpa [internoE, h0] using
      (show ValidaID (internoNo No.falso t).1 ∧ Extensao t (internoNo No.falso t).1 ∧
        (internoNo No.falso t).2 < (internoNo No.falso t).1.length from
        ⟨internoNo_validaID _ _ hv trivial, internoNo_extensao _ _, internoNo_limite _ _⟩)
  · have hfa : t[a]? ≠ some (No.falso (n := n)) := fun h => h0 (Or.inl h)
    have hfb : t[b]? ≠ some (No.falso (n := n)) := fun h => h0 (Or.inr h)
    by_cases hta : t[a]? = some (No.verdadeiro (n := n))
    · simpa [internoE, h0, hfa, hfb, hta] using And.intro hv (And.intro (extensao_refl t) hb)
    · by_cases htb : t[b]? = some (No.verdadeiro (n := n))
      · simpa [internoE, h0, hfa, hfb, hta, htb] using And.intro hv (And.intro (extensao_refl t) ha)
      · by_cases hab : a = b
        · subst b
          simpa [internoE, h0, hfa, hfb, hta, htb] using And.intro hv (And.intro (extensao_refl t) ha)
        · have hp : filhosID (No.e (n := n) a b) t.length := ⟨ha, hb⟩
          simpa [internoE, h0, hfa, hfb, hta, htb, hab] using
            (show ValidaID (internoNo (No.e a b) t).1 ∧ Extensao t (internoNo (No.e a b) t).1 ∧
              (internoNo (No.e a b) t).2 < (internoNo (No.e a b) t).1.length from
              ⟨internoNo_validaID _ _ hv hp, internoNo_extensao _ _, internoNo_limite _ _⟩)

/-- A disjunção canônica preserva validade, estende a tabela e devolve ID válido. -/
theorem internoOU_propriedades (t : List (No n)) (hv : ValidaID t) (a b : ℕ)
    (ha : a < t.length) (hb : b < t.length) :
    let r := internoOU a b t
    ValidaID r.1 ∧ Extensao t r.1 ∧ r.2 < r.1.length := by
  by_cases h1 : t[a]? = some (No.verdadeiro (n := n)) ∨ t[b]? = some No.verdadeiro
  · simpa [internoOU, h1] using
      (show ValidaID (internoNo No.verdadeiro t).1 ∧ Extensao t (internoNo No.verdadeiro t).1 ∧
        (internoNo No.verdadeiro t).2 < (internoNo No.verdadeiro t).1.length from
        ⟨internoNo_validaID _ _ hv trivial, internoNo_extensao _ _, internoNo_limite _ _⟩)
  · have hta : t[a]? ≠ some (No.verdadeiro (n := n)) := fun h => h1 (Or.inl h)
    have htb : t[b]? ≠ some (No.verdadeiro (n := n)) := fun h => h1 (Or.inr h)
    by_cases hfa : t[a]? = some (No.falso (n := n))
    · simpa [internoOU, h1, hta, htb, hfa] using And.intro hv (And.intro (extensao_refl t) hb)
    · by_cases hfb : t[b]? = some (No.falso (n := n))
      · simpa [internoOU, h1, hta, htb, hfa, hfb] using And.intro hv (And.intro (extensao_refl t) ha)
      · by_cases hab : a = b
        · subst b
          simpa [internoOU, h1, hta, htb, hfa, hfb] using And.intro hv (And.intro (extensao_refl t) ha)
        · have hp : filhosID (No.ou (n := n) a b) t.length := ⟨ha, hb⟩
          simpa [internoOU, h1, hta, htb, hfa, hfb, hab] using
            (show ValidaID (internoNo (No.ou a b) t).1 ∧ Extensao t (internoNo (No.ou a b) t).1 ∧
              (internoNo (No.ou a b) t).2 < (internoNo (No.ou a b) t).1.length from
              ⟨internoNo_validaID _ _ hv hp, internoNo_extensao _ _, internoNo_limite _ _⟩)

/-- A disjunção com uma face verdadeira não cria um nó `OU` residual. -/
example (d : ℕ) (t : List (No n))
    (ht : t[d]? = some No.verdadeiro) : internoOU d d t = internoNo .verdadeiro t := by
  simp [internoOU, ht]

/-- Conjunção de leituras opcionais, na mesma forma da avaliação dos nós. -/
def eOpcao : Option Bool → Option Bool → Option Bool
  | a, b => a.bind fun va => b.map fun vb => va && vb

/-- Avaliação de um `E` internado sem simplificação. -/
theorem avaliaID_internoNo_e (t : List (No n)) (hv : ValidaID t) (a b : ℕ)
    (ha : a < t.length) (hb : b < t.length) (x : Fin n → Bool) (f : ℕ)
    (hfa : a < f) (hfb : b < f) (hrf : (internoNo (.e a b) t).2 < f) :
    avaliaID (internoNo (.e a b) t).1 x f (internoNo (.e a b) t).2 =
      eOpcao (avaliaID t x f a) (avaliaID t x f b) := by
  let r := internoNo (No.e (n := n) a b) t
  have hvr : ValidaID r.1 := internoNo_validaID _ _ hv ⟨ha, hb⟩
  have hroot : r.1[r.2]? = some (No.e a b) := internoNo_getElem? _ _
  have hchildren : a < r.2 ∧ b < r.2 := hvr r.2 _ hroot
  have hrf' : r.2 < f := by simpa [r] using hrf
  cases f with
  | zero => omega
  | succ F =>
      have hleft := avaliaID_extensao (internoNo_extensao (No.e (n := n) a b) t) x hv F a ha (by omega)
      have hright := avaliaID_extensao (internoNo_extensao (No.e (n := n) a b) t) x hv F b hb (by omega)
      change avaliaID r.1 x (F + 1) r.2 = _
      conv_lhs => simp only [avaliaID, hroot]
      rw [hleft, hright]
      have hsa := avaliaID_estavel t x hv (F + 1) F a hfa (by omega)
      have hsb := avaliaID_estavel t x hv (F + 1) F b hfb (by omega)
      rw [hsa, hsb]
      rfl

/-- A conjunção canônica por IDs preserva exatamente a leitura booleana. -/
theorem avaliaID_internoE (t : List (No n)) (hv : ValidaID t) (a b : ℕ)
    (ha : a < t.length) (hb : b < t.length) (x : Fin n → Bool) (f : ℕ)
    (hfa : a < f) (hfb : b < f) (hrf : (internoE a b t).2 < f) :
    avaliaID (internoE a b t).1 x f (internoE a b t).2 =
      eOpcao (avaliaID t x f a) (avaliaID t x f b) := by
  obtain ⟨va, hva⟩ := avaliaID_presente t x hv f a ha hfa
  obtain ⟨vb, hvb⟩ := avaliaID_presente t x hv f b hb hfb
  rw [hva, hvb]
  change avaliaID (internoE a b t).1 x f (internoE a b t).2 = some (va && vb)
  by_cases h0 : t[a]? = some (No.falso (n := n)) ∨ t[b]? = some No.falso
  · rcases h0 with hf | hf
    · have hv : va = false := by
        cases f with
        | zero => omega
        | succ F => simpa [avaliaID, hf] using hva.symm
      subst va
      cases f with
      | zero => omega
      | succ F => simp [internoE, hf, avaliaID, internoNo_getElem?]
    · have hv : vb = false := by
        cases f with
        | zero => omega
        | succ F => simpa [avaliaID, hf] using hvb.symm
      subst vb
      cases f with
      | zero => omega
      | succ F => simp [internoE, hf, avaliaID, internoNo_getElem?]
  · have hfalsa : t[a]? ≠ some (No.falso (n := n)) := fun h => h0 (Or.inl h)
    have hfalsb : t[b]? ≠ some (No.falso (n := n)) := fun h => h0 (Or.inr h)
    by_cases hta : t[a]? = some (No.verdadeiro (n := n))
    · have hv : va = true := by
        cases f with
        | zero => omega
        | succ F => simpa [avaliaID, hta] using hva.symm
      subst va
      simpa [internoE, h0, hfalsa, hfalsb, hta] using hvb
    · by_cases htb : t[b]? = some (No.verdadeiro (n := n))
      · have hv : vb = true := by
          cases f with
          | zero => omega
          | succ F => simpa [avaliaID, htb] using hvb.symm
        subst vb
        simpa [internoE, h0, hfalsa, hfalsb, hta, htb] using hva
      · by_cases hab : a = b
        · subst b
          have hvv : vb = va := Option.some.inj (hvb.symm.trans hva)
          subst vb
          simpa [internoE, h0, hfalsa, hfalsb, hta, htb] using hva
        · let r := internoNo (No.e (n := n) a b) t
          have hr : internoE a b t = r := by
            simp [internoE, hfalsa, hfalsb, hta, htb, hab, r]
          rw [hr] at hrf ⊢
          simpa [eOpcao, hva, hvb] using
            (avaliaID_internoNo_e t hv a b ha hb x f hfa hfb hrf)

/-- Avaliação de um `OU` internado sem simplificação. -/
theorem avaliaID_internoNo_ou (t : List (No n)) (hv : ValidaID t) (a b : ℕ)
    (ha : a < t.length) (hb : b < t.length) (x : Fin n → Bool) (f : ℕ)
    (hfa : a < f) (hfb : b < f) (hrf : (internoNo (.ou a b) t).2 < f) :
    avaliaID (internoNo (.ou a b) t).1 x f (internoNo (.ou a b) t).2 =
      ouOpcao (avaliaID t x f a) (avaliaID t x f b) := by
  let r := internoNo (No.ou (n := n) a b) t
  have hvr : ValidaID r.1 := internoNo_validaID _ _ hv ⟨ha, hb⟩
  have hroot : r.1[r.2]? = some (No.ou a b) := internoNo_getElem? _ _
  have hchildren : a < r.2 ∧ b < r.2 := hvr r.2 _ hroot
  have hrf' : r.2 < f := by simpa [r] using hrf
  cases f with
  | zero => omega
  | succ F =>
      have hleft := avaliaID_extensao (internoNo_extensao (No.ou (n := n) a b) t) x hv F a ha (by omega)
      have hright := avaliaID_extensao (internoNo_extensao (No.ou (n := n) a b) t) x hv F b hb (by omega)
      change avaliaID r.1 x (F + 1) r.2 = _
      conv_lhs => simp only [avaliaID, hroot]
      rw [hleft, hright]
      have hsa := avaliaID_estavel t x hv (F + 1) F a hfa (by omega)
      have hsb := avaliaID_estavel t x hv (F + 1) F b hfb (by omega)
      rw [hsa, hsb]
      rfl

/-- A disjunção canônica por IDs preserva exatamente a leitura booleana. -/
theorem avaliaID_internoOU (t : List (No n)) (hv : ValidaID t) (a b : ℕ)
    (ha : a < t.length) (hb : b < t.length) (x : Fin n → Bool) (f : ℕ)
    (hfa : a < f) (hfb : b < f) (hrf : (internoOU a b t).2 < f) :
    avaliaID (internoOU a b t).1 x f (internoOU a b t).2 =
      ouOpcao (avaliaID t x f a) (avaliaID t x f b) := by
  obtain ⟨va, hva⟩ := avaliaID_presente t x hv f a ha hfa
  obtain ⟨vb, hvb⟩ := avaliaID_presente t x hv f b hb hfb
  rw [hva, hvb]
  change avaliaID (internoOU a b t).1 x f (internoOU a b t).2 = some (va || vb)
  by_cases h1 : t[a]? = some (No.verdadeiro (n := n)) ∨ t[b]? = some No.verdadeiro
  · rcases h1 with ht | ht
    · have hv : va = true := by
        cases f with
        | zero => omega
        | succ F => simpa [avaliaID, ht] using hva.symm
      subst va
      cases f with
      | zero => omega
      | succ F => simp [internoOU, ht, avaliaID, internoNo_getElem?]
    · have hv : vb = true := by
        cases f with
        | zero => omega
        | succ F => simpa [avaliaID, ht] using hvb.symm
      subst vb
      cases f with
      | zero => omega
      | succ F => simp [internoOU, ht, avaliaID, internoNo_getElem?]
  · have hta : t[a]? ≠ some (No.verdadeiro (n := n)) := fun h => h1 (Or.inl h)
    have htb : t[b]? ≠ some (No.verdadeiro (n := n)) := fun h => h1 (Or.inr h)
    by_cases hfa0 : t[a]? = some (No.falso (n := n))
    · have hv : va = false := by
        cases f with
        | zero => omega
        | succ F => simpa [avaliaID, hfa0] using hva.symm
      subst va
      simpa [internoOU, h1, hta, htb, hfa0] using hvb
    · by_cases hfb0 : t[b]? = some (No.falso (n := n))
      · have hv : vb = false := by
          cases f with
          | zero => omega
          | succ F => simpa [avaliaID, hfb0] using hvb.symm
        subst vb
        simpa [internoOU, h1, hta, htb, hfa0, hfb0] using hva
      · by_cases hab : a = b
        · subst b
          have hvv : vb = va := Option.some.inj (hvb.symm.trans hva)
          subst vb
          simpa [internoOU, h1, hta, htb, hfa0, hfb0] using hva
        · let r := internoNo (No.ou (n := n) a b) t
          have hr : internoOU a b t = r := by
            simp [internoOU, hta, htb, hfa0, hfb0, hab, r]
          rw [hr] at hrf ⊢
          simpa [ouOpcao, hva, hvb] using
            (avaliaID_internoNo_ou t hv a b ha hb x f hfa hfb hrf)

/-- Junção de fatores já usando a conjunção canônica por IDs. -/
def juntaIDsCanonica (t : List (No n)) : List ℕ → List (No n) × ℕ
  | [] => internoNo .verdadeiro t
  | i :: is =>
      let r := juntaIDsCanonica t is
      internoE i r.2 r.1

/-- A junção canônica produz tabela válida, extensão e raiz válida. -/
theorem juntaIDsCanonica_propriedades (t : List (No n)) (hv : ValidaID t) :
    ∀ (is : List ℕ), (∀ i ∈ is, i < t.length) →
      let r := juntaIDsCanonica t is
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
      let r : List (No n) × ℕ := juntaIDsCanonica t is
      have hi : i < r.1.length := lt_of_lt_of_le (hb i (by simp)) (extensao_length he)
      have hp := internoE_propriedades r.1 hvr i r.2 hi hr
      exact ⟨hp.1, extensao_trans he hp.2.1, hp.2.2⟩

/-- A junção canônica lê a conjunção exata dos fatores, com combustível para toda a tabela final. -/
theorem avaliaID_juntaIDsCanonica (t : List (No n)) (hv : ValidaID t) (is : List ℕ)
    (hb : ∀ i ∈ is, i < t.length) (x : Fin n → Bool) (f : ℕ)
    (hf : ∀ i ∈ is, i + 1 < f) (hfl : (juntaIDsCanonica t is).1.length ≤ f) :
    avaliaID (juntaIDsCanonica t is).1 x f (juntaIDsCanonica t is).2 =
      some (is.all fun i => (avaliaID t x f i).getD false) := by
  induction is with
  | nil =>
      have hpos0 : 0 < (juntaIDsCanonica t []).1.length := by
        have h := internoNo_limite (No.verdadeiro (n := n)) t
        change 0 < (internoNo No.verdadeiro t).1.length
        omega
      have hpos : 0 < f := lt_of_lt_of_le hpos0 hfl
      cases f with
      | zero => omega
      | succ F => simp [juntaIDsCanonica, avaliaID, internoNo_getElem?]
  | cons i is ih =>
      have hb' : ∀ j ∈ is, j < t.length := by
        intro j hj
        exact hb j (List.mem_cons_of_mem _ hj)
      let r : List (No n) × ℕ := juntaIDsCanonica t is
      have hpr := juntaIDsCanonica_propriedades t hv is hb'
      have hvr : ValidaID r.1 := hpr.1
      have hi : i < r.1.length := lt_of_lt_of_le (hb i (by simp)) (extensao_length hpr.2.1)
      let q : List (No n) × ℕ := internoE i r.2 r.1
      have hpq := internoE_propriedades r.1 hvr i r.2 hi hpr.2.2
      have hfl' : r.1.length ≤ f := le_trans (extensao_length hpq.2.1) hfl
      have hrfTail : r.2 < f := lt_of_lt_of_le hpr.2.2 hfl'
      have hiF : i < f := by have h := hf i (by simp); omega
      have hrootF : q.2 < f := lt_of_lt_of_le hpq.2.2 hfl
      have hE := avaliaID_internoE r.1 hvr i r.2 hi hpr.2.2 x f hiF hrfTail hrootF
      have hi0 := avaliaID_extensao hpr.2.1 x hv f i (hb i (by simp)) hiF
      have htail := ih hb' (fun j hj => hf j (List.mem_cons_of_mem _ hj)) hfl'
      obtain ⟨vi, hvi⟩ := avaliaID_presente t x hv f i (hb i (by simp)) hiF
      change avaliaID q.1 x f q.2 = _
      rw [hE, hi0, htail, hvi]
      simp [eOpcao, hvi]

/-- Eliminação topológica já usando a disjunção canônica por IDs. -/
def eliminaIDMemoCanonica (t : List (No n)) (hv : ValidaID t) (v : Fin n) (i : ℕ) : List (No n) × ℕ :=
  let a := restringeIDMemo t hv v false t i
  let b := restringeIDMemo t hv v true a.1 i
  internoOU a.2 b.2 b.1

/-- A eliminação canônica preserva validade e todos os IDs antigos. -/
theorem eliminaIDMemoCanonica_propriedades (t : List (No n)) (hv : ValidaID t) (v : Fin n) (i : ℕ)
    (hi : i < t.length) :
    let r := eliminaIDMemoCanonica t hv v i
    ValidaID r.1 ∧ Extensao t r.1 ∧ r.2 < r.1.length := by
  let a := restringeIDMemo t hv v false t i
  have ha := restringeIDMemo_propriedades t hv v false t hv i hi
  let b := restringeIDMemo t hv v true a.1 i
  have hb := restringeIDMemo_propriedades t hv v true a.1 ha.1 i hi
  have hp := internoOU_propriedades b.1 hb.1 a.2 b.2
    (lt_of_lt_of_le ha.2.2 (extensao_length hb.2.1)) hb.2.2
  exact ⟨hp.1, extensao_trans ha.2.1 (extensao_trans hb.2.1 hp.2.1), hp.2.2⟩

/-- A disjunção canônica das duas faces, com combustível explícito para ambas. -/
theorem avaliaID_eliminaIDMemoCanonica (t : List (No n)) (hv : ValidaID t) (v : Fin n) (i : ℕ)
    (hi : i < t.length) (x : Fin n → Bool) (f : ℕ)
    (hif : i + 1 < f)
    (haf : (restringeIDMemo t hv v false t i).2 < f)
    (hbf : (restringeIDMemo t hv v true (restringeIDMemo t hv v false t i).1 i).2 < f)
    (hrf : (eliminaIDMemoCanonica t hv v i).2 < f) :
    avaliaID (eliminaIDMemoCanonica t hv v i).1 x f (eliminaIDMemoCanonica t hv v i).2 =
      ouOpcao (avaliaID t (Function.update x v false) f i)
        (avaliaID t (Function.update x v true) f i) := by
  let a := restringeIDMemo t hv v false t i
  have ha := restringeIDMemo_propriedades t hv v false t hv i hi
  let b := restringeIDMemo t hv v true a.1 i
  have hb := restringeIDMemo_propriedades t hv v true a.1 ha.1 i hi
  have haf' : a.2 < f := by simpa [a] using haf
  have hbf' : b.2 < f := by simpa [a, b] using hbf
  have hOU := avaliaID_internoOU b.1 hb.1 a.2 b.2
    (lt_of_lt_of_le ha.2.2 (extensao_length hb.2.1)) hb.2.2 x f haf' hbf' hrf
  have hleft0 := avaliaID_extensao hb.2.1 x ha.1 f a.2 ha.2.2 haf'
  have hleft1 := avaliaID_restringeIDMemo t hv v false t hv i hi x f (by omega) haf'
  have hright1 := avaliaID_restringeIDMemo t hv v true a.1 ha.1 i hi x f (by omega) hbf'
  change avaliaID (internoOU a.2 b.2 b.1).1 x f (internoOU a.2 b.2 b.1).2 = _
  rw [hOU, hleft0, hleft1, hright1]

/-- O existencial canônico, com as mesmas margens explícitas. -/
theorem avaliaID_eliminaIDMemoCanonica_existe (t : List (No n)) (hv : ValidaID t) (v : Fin n) (i : ℕ)
    (hi : i < t.length) (x : Fin n → Bool) (f : ℕ)
    (hif : i + 1 < f)
    (haf : (restringeIDMemo t hv v false t i).2 < f)
    (hbf : (restringeIDMemo t hv v true (restringeIDMemo t hv v false t i).1 i).2 < f)
    (hrf : (eliminaIDMemoCanonica t hv v i).2 < f) :
    avaliaID (eliminaIDMemoCanonica t hv v i).1 x f (eliminaIDMemoCanonica t hv v i).2 = some true ↔
      ∃ b, avaliaID t (Function.update x v b) f i = some true := by
  obtain ⟨v0, h0⟩ := avaliaID_presente t (Function.update x v false) hv f i (by omega) (by omega)
  obtain ⟨v1, h1⟩ := avaliaID_presente t (Function.update x v true) hv f i (by omega) (by omega)
  rw [avaliaID_eliminaIDMemoCanonica t hv v i hi x f hif haf hbf hrf]
  simp [ouOpcao, h0, h1]

/-- Forma canônica: basta o ID antigo ser válido; a tabela final fornece todos os combustíveis. -/
theorem avaliaID_eliminaIDMemoCanonica_canonico (t : List (No n)) (hv : ValidaID t) (v : Fin n) (i : ℕ)
    (hi : i < t.length) (x : Fin n → Bool) :
    avaliaID (eliminaIDMemoCanonica t hv v i).1 x ((eliminaIDMemoCanonica t hv v i).1.length + 1)
      (eliminaIDMemoCanonica t hv v i).2 = some true ↔
      ∃ b, avaliaID t (Function.update x v b) ((eliminaIDMemoCanonica t hv v i).1.length + 1) i = some true := by
  let a := restringeIDMemo t hv v false t i
  have ha := restringeIDMemo_propriedades t hv v false t hv i hi
  let b := restringeIDMemo t hv v true a.1 i
  have hb := restringeIDMemo_propriedades t hv v true a.1 ha.1 i hi
  have hr := eliminaIDMemoCanonica_propriedades t hv v i hi
  have hp := internoOU_propriedades b.1 hb.1 a.2 b.2
    (lt_of_lt_of_le ha.2.2 (extensao_length hb.2.1)) hb.2.2
  have hextB : Extensao b.1 (eliminaIDMemoCanonica t hv v i).1 := by
    simpa [eliminaIDMemoCanonica, a, b] using hp.2.1
  have hextA : Extensao a.1 (eliminaIDMemoCanonica t hv v i).1 := extensao_trans hb.2.1 hextB
  have haRoot : a.2 < a.1.length := ha.2.2
  have hbRoot : b.2 < b.1.length := hb.2.2
  have haf : a.2 < (eliminaIDMemoCanonica t hv v i).1.length + 1 := by
    have hlen := extensao_length hextA
    omega
  have hbf : b.2 < (eliminaIDMemoCanonica t hv v i).1.length + 1 := by
    have hlen := extensao_length hextB
    omega
  apply avaliaID_eliminaIDMemoCanonica_existe t hv v i hi x _ (by
    have hlen := extensao_length hr.2.1
    omega) (by simpa [a] using haf) (by simpa [a, b] using hbf) (by omega)

/-- Passo completo com suporte compartilhado, junção canônica e eliminação canônica. -/
def passoVariavelCanonico (s : EstadoPendente n) (hv : ValidaID s.tabela) (v : Fin n) : EstadoPendente n :=
  let suporte : List Bool := suporteTabela s.tabela v
  let j : List (No n) × ℕ := juntaIDsCanonica s.tabela (dentroComSuporte suporte s.raizes)
  have hd : ∀ i ∈ dentroComSuporte suporte s.raizes, i < s.tabela.length := by
    intro i hi
    have hi' : i ∈ dentroComSuporte (suporteTabela s.tabela v) s.raizes := by simpa [suporte] using hi
    rw [dentroComSuporte_e s.tabela hv v s.raizes s.hb] at hi'
    exact s.hb i (mem_dentroDaVariavel.mp hi').1
  have hjp : ValidaID j.1 ∧ Extensao s.tabela j.1 ∧ j.2 < j.1.length := by
    simpa [j] using juntaIDsCanonica_propriedades s.tabela hv (dentroComSuporte suporte s.raizes) hd
  let e : List (No n) × ℕ := eliminaIDMemoCanonica j.1 hjp.1 v j.2
  have hep : ValidaID e.1 ∧ Extensao j.1 e.1 ∧ e.2 < e.1.length := by
    simpa [e] using eliminaIDMemoCanonica_propriedades j.1 hjp.1 v j.2 hjp.2.2
  { tabela := e.1
    raizes := foraComSuporte suporte s.raizes ++ [e.2]
    hb := by
      intro i hi
      rcases List.mem_append.mp hi with hi | hi
      · have hi' : i ∈ foraComSuporte (suporteTabela s.tabela v) s.raizes := by simpa [suporte] using hi
        rw [foraComSuporte_e s.tabela hv v s.raizes s.hb] at hi'
        have hir := (mem_foraDaVariavel.mp hi').1
        exact lt_of_lt_of_le (s.hb i hir)
          (extensao_length (extensao_trans hjp.2.1 hep.2.1))
      · have hie : i = e.2 := by simpa using hi
        subst i
        exact hep.2.2 }

/-- O passo canônico preserva a validade global. -/
theorem passoVariavelCanonico_validaID (s : EstadoPendente n) (hv : ValidaID s.tabela) (v : Fin n) :
    ValidaID (passoVariavelCanonico s hv v).tabela := by
  let suporte : List Bool := suporteTabela s.tabela v
  let j : List (No n) × ℕ := juntaIDsCanonica s.tabela (dentroComSuporte suporte s.raizes)
  have hd : ∀ i ∈ dentroComSuporte suporte s.raizes, i < s.tabela.length := by
    intro i hi
    have hi' : i ∈ dentroComSuporte (suporteTabela s.tabela v) s.raizes := by simpa [suporte] using hi
    rw [dentroComSuporte_e s.tabela hv v s.raizes s.hb] at hi'
    exact s.hb i (mem_dentroDaVariavel.mp hi').1
  have hjp := juntaIDsCanonica_propriedades s.tabela hv (dentroComSuporte suporte s.raizes) hd
  have hep := eliminaIDMemoCanonica_propriedades j.1 hjp.1 v j.2 hjp.2.2
  simpa [passoVariavelCanonico, suporte, j] using hep.1

/-- O passo canônico nunca diminui a tabela. -/
theorem passoVariavelCanonico_tamanho (s : EstadoPendente n) (hv : ValidaID s.tabela) (v : Fin n) :
    s.tabela.length ≤ (passoVariavelCanonico s hv v).tabela.length := by
  let suporte : List Bool := suporteTabela s.tabela v
  let j : List (No n) × ℕ := juntaIDsCanonica s.tabela (dentroComSuporte suporte s.raizes)
  have hd : ∀ i ∈ dentroComSuporte suporte s.raizes, i < s.tabela.length := by
    intro i hi
    have hi' : i ∈ dentroComSuporte (suporteTabela s.tabela v) s.raizes := by simpa [suporte] using hi
    rw [dentroComSuporte_e s.tabela hv v s.raizes s.hb] at hi'
    exact s.hb i (mem_dentroDaVariavel.mp hi').1
  have hjp := juntaIDsCanonica_propriedades s.tabela hv (dentroComSuporte suporte s.raizes) hd
  have hep := eliminaIDMemoCanonica_propriedades j.1 hjp.1 v j.2 hjp.2.2
  have he : Extensao s.tabela (eliminaIDMemoCanonica j.1 hjp.1 v j.2).1 :=
    extensao_trans hjp.2.1 hep.2.1
  simpa [passoVariavelCanonico, suporte, j] using extensao_length he

/-- O passo canônico realiza exatamente a eliminação existencial da variável. -/
theorem leituraPendente_passoVariavelCanonico (s : EstadoPendente n) (hv : ValidaID s.tabela)
    (v : Fin n) (x : Fin n → Bool) :
    leituraPendente (passoVariavelCanonico s hv v) x = true ↔
      ∃ b, leituraPendente s (Function.update x v b) = true := by
  let suporte : List Bool := suporteTabela s.tabela v
  let j : List (No n) × ℕ := juntaIDsCanonica s.tabela (dentroComSuporte suporte s.raizes)
  have hd : ∀ i ∈ dentroComSuporte suporte s.raizes, i < s.tabela.length := by
    intro i hi
    have hi' : i ∈ dentroComSuporte (suporteTabela s.tabela v) s.raizes := by simpa [suporte] using hi
    rw [dentroComSuporte_e s.tabela hv v s.raizes s.hb] at hi'
    exact s.hb i (mem_dentroDaVariavel.mp hi').1
  have hjp : ValidaID j.1 ∧ Extensao s.tabela j.1 ∧ j.2 < j.1.length := by
    simpa [j] using juntaIDsCanonica_propriedades s.tabela hv (dentroComSuporte suporte s.raizes) hd
  let e : List (No n) × ℕ := eliminaIDMemoCanonica j.1 hjp.1 v j.2
  have hep : ValidaID e.1 ∧ Extensao j.1 e.1 ∧ e.2 < e.1.length := by
    simpa [e] using eliminaIDMemoCanonica_propriedades j.1 hjp.1 v j.2 hjp.2.2
  have hext : Extensao s.tabela e.1 := extensao_trans hjp.2.1 hep.2.1
  have hfora_eq : foraComSuporte suporte s.raizes = foraDaVariavel s.tabela v s.raizes := by
    simpa [suporte] using foraComSuporte_e s.tabela hv v s.raizes s.hb
  have hdentro_eq : dentroComSuporte suporte s.raizes = dentroDaVariavel s.tabela v s.raizes := by
    simpa [suporte] using dentroComSuporte_e s.tabela hv v s.raizes s.hb
  let f : ℕ := (passoVariavelCanonico s hv v).tabela.length + 1
  have hfe : f = e.1.length + 1 := rfl
  have hf : ∀ i ∈ s.raizes, i + 1 < f := by
    intro i hi
    have hi0 := s.hb i hi
    have hlen := extensao_length hext
    omega
  have hfl : j.1.length ≤ f := by
    have hlen := extensao_length hep.2.1
    omega
  change avaliaRaizesCom f e.1 x (foraComSuporte suporte s.raizes ++ [e.2]) = true ↔
    ∃ b, avaliaPendente (s.tabela.length + 1) s (Function.update x v b) = true
  have hfora_ext : avaliaRaizesCom f e.1 x (foraComSuporte suporte s.raizes) =
      avaliaRaizesCom f s.tabela x (foraComSuporte suporte s.raizes) := by
    unfold avaliaRaizesCom
    apply all_eq_of_pointwise
    intro i hi
    have hi' : i ∈ foraDaVariavel s.tabela v s.raizes := by rwa [← hfora_eq]
    have hir := (mem_foraDaVariavel.mp hi').1
    have hfi := hf i hir
    rw [avaliaID_extensao hext x hv f i (s.hb i hir) (by omega)]
  have hfora_update (b : Bool) :
      avaliaRaizesCom f s.tabela (Function.update x v b) (foraComSuporte suporte s.raizes) =
        avaliaRaizesCom f s.tabela x (foraComSuporte suporte s.raizes) := by
    rw [hfora_eq]
    exact avaliaRaizesCom_fora_update s.tabela hv v s.raizes s.hb x b f (fun i hi => by have h := hf i hi; omega)
  have hjunta (b : Bool) :
      avaliaID j.1 (Function.update x v b) f j.2 =
        some (avaliaRaizesCom f s.tabela (Function.update x v b) (dentroComSuporte suporte s.raizes)) := by
    have hj := avaliaID_juntaIDsCanonica s.tabela hv (dentroComSuporte suporte s.raizes) hd
      (Function.update x v b) f (fun i hi => by
        have hi' : i ∈ dentroDaVariavel s.tabela v s.raizes := by rwa [← hdentro_eq]
        exact hf i (mem_dentroDaVariavel.mp hi').1) hfl
    simpa only [avaliaRaizesCom, j] using hj
  have hetrue : avaliaID e.1 x f e.2 = some true ↔
      ∃ b, avaliaRaizesCom f s.tabela (Function.update x v b)
        (dentroComSuporte suporte s.raizes) = true := by
    have he := avaliaID_eliminaIDMemoCanonica_canonico j.1 hjp.1 v j.2 hjp.2.2 x
    have he' : avaliaID e.1 x f e.2 = some true ↔
        ∃ b, avaliaID j.1 (Function.update x v b) f j.2 = some true := by
      simpa [e, f, passoVariavelCanonico, suporte, j] using he
    rw [he']
    simp_rw [hjunta]
    simp
  have hstable (b : Bool) :
      avaliaRaizesCom f s.tabela (Function.update x v b) s.raizes =
        avaliaRaizesCom (s.tabela.length + 1) s.tabela (Function.update x v b) s.raizes := by
    exact avaliaLista_estavel s.tabela hv (Function.update x v b) f (s.tabela.length + 1)
      s.raizes (fun i hi => by have h := hf i hi; omega) (fun i hi => by have h := s.hb i hi; omega)
  have hpart (b : Bool) :
      avaliaRaizesCom f s.tabela (Function.update x v b) s.raizes = true ↔
        avaliaRaizesCom f s.tabela x (foraComSuporte suporte s.raizes) = true ∧
          avaliaRaizesCom f s.tabela (Function.update x v b)
            (dentroComSuporte suporte s.raizes) = true := by
    rw [hfora_eq, hdentro_eq, avaliaRaizesCom_particao,
      avaliaRaizesCom_fora_update s.tabela hv v s.raizes s.hb x b f
        (fun i hi => by have h := hf i hi; omega)]
  have horig (b : Bool) :
      avaliaPendente (s.tabela.length + 1) s (Function.update x v b) = true ↔
        avaliaRaizesCom f s.tabela (Function.update x v b) s.raizes = true := by
    unfold avaliaPendente
    rw [← hstable b]
  have hfinal (b : Bool) :
      avaliaPendente (s.tabela.length + 1) s (Function.update x v b) = true ↔
        avaliaRaizesCom f s.tabela x (foraComSuporte suporte s.raizes) = true ∧
          avaliaRaizesCom f s.tabela (Function.update x v b)
            (dentroComSuporte suporte s.raizes) = true :=
    (horig b).trans (hpart b)
  rw [avaliaRaizesCom_append_eq_true, avaliaRaizesCom_singleton_eq_true, hfora_ext, hetrue]
  simp_rw [hfinal]
  constructor
  · rintro ⟨ha, b, hb⟩
    exact ⟨b, ha, hb⟩
  · rintro ⟨b, ha, hb⟩
    exact ⟨ha, b, hb⟩

/-- Passo canônico no estado que transporta validade. -/
def passoValidoCanonico (s : EstadoValido n) (v : Fin n) : EstadoValido n where
  estado := passoVariavelCanonico s.estado s.valida v
  valida := passoVariavelCanonico_validaID s.estado s.valida v

@[simp] theorem passoValidoCanonico_estado (s : EstadoValido n) (v : Fin n) :
    (passoValidoCanonico s v).estado = passoVariavelCanonico s.estado s.valida v := rfl

/-- Iteração inteiramente canônica por suporte. -/
def iteraSuporteCanonico : List (Fin n) → EstadoValido n → EstadoValido n
  | [], s => s
  | v :: vs, s => iteraSuporteCanonico vs (passoValidoCanonico s v)

/-- A iteração canônica abre exatamente as variáveis da lista. -/
theorem leitura_iteraSuporteCanonico (vs : List (Fin n)) (s : EstadoValido n) (x : Fin n → Bool) :
    leituraPendente (iteraSuporteCanonico vs s).estado x = true ↔
      ∃ y, concordaFora vs x y ∧ leituraPendente s.estado y = true := by
  induction vs generalizing s x with
  | nil =>
      simp only [iteraSuporteCanonico]
      constructor
      · intro h
        exact ⟨x, by simp [concordaFora], h⟩
      · rintro ⟨y, h, hy⟩
        have hyx : y = x := funext fun i => h i (by simp)
        rwa [hyx] at hy
  | cons i is ih =>
      simp only [iteraSuporteCanonico]
      rw [ih]
      simp only [passoValidoCanonico_estado]
      simp_rw [leituraPendente_passoVariavelCanonico]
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

/-- Depois de todas as variáveis, a leitura canônica não depende da palavra inicial. -/
theorem leitura_iteraSuporteCanonico_todas (s : EstadoValido n) (x : Fin n → Bool) :
    leituraPendente (iteraSuporteCanonico (List.finRange n) s).estado x = true ↔
      ∃ y, leituraPendente s.estado y = true := by
  rw [leitura_iteraSuporteCanonico]
  constructor
  · rintro ⟨y, _, hy⟩
    exact ⟨y, hy⟩
  · rintro ⟨y, hy⟩
    refine ⟨y, ?_, hy⟩
    intro i hi
    simp at hi

/-- Decisor SAT com suporte, junção e eliminação canônicos. -/
def decideSuporteCanonico (f : CNF n) : Bool :=
  leituraPendente (iteraSuporteCanonico (List.finRange n) (inicialSuporte f)).estado (fun _ => false)

/-- O decisor canônico é exatamente SAT. -/
theorem decideSuporteCanonico_e_sat (f : CNF n) : decideSuporteCanonico f = true ↔ SAT f := by
  unfold decideSuporteCanonico
  rw [leitura_iteraSuporteCanonico_todas]
  constructor
  · rintro ⟨y, hy⟩
    exact (dagFormula_sat f).mp ⟨y, (leitura_inicialSuporte f y).mp hy⟩
  · intro h
    obtain ⟨y, hy⟩ := (dagFormula_sat f).mpr h
    exact ⟨y, (leitura_inicialSuporte f y).mpr hy⟩

/-- O decisor canônico tem o mesmo bit que o decisor original. -/
theorem decideSuporteCanonico_e (f : CNF n) : decideSuporteCanonico f = decideSuporte f := by
  apply Bool.eq_iff_iff.mpr
  exact (decideSuporteCanonico_e_sat f).trans (decideSuporte_e_sat f).symm

/-- Na entrada crua da fronteira, o decisor canônico é `decideSAT`. -/
theorem decideSuporteCanonico_paraCNF (f : FormulaCrua) :
    decideSuporteCanonico (paraCNF f) = decideSAT f := by
  rw [decideSuporteCanonico_e]
  exact decideSuporte_paraCNF f

/-- Ordem estrita local: cada cabeça é menor que todos os elementos da cauda. -/
def Crescente : List ℕ → Prop
  | [] => True
  | a :: as => (∀ b ∈ as, a < b) ∧ Crescente as

/-- IDs de zero até `k`, já em ordem crescente. -/
def idsAte : ℕ → List ℕ
  | 0 => []
  | k + 1 => idsAte k ++ [k]

@[simp] theorem idsAte_mem (i k : ℕ) : i ∈ idsAte k ↔ i < k := by
  induction k with
  | zero => simp [idsAte]
  | succ k ih =>
      simp only [idsAte, List.mem_append, List.mem_singleton, ih]
      omega

/-- Crescente é preservada ao acrescentar um maior que todos. -/
theorem crescente_concat (l : List ℕ) (k : ℕ) (hc : Crescente l) (hk : ∀ i ∈ l, i < k) :
    Crescente (l ++ [k]) := by
  induction l with
  | nil => simp [Crescente]
  | cons a as ih =>
      simp only [List.cons_append, Crescente]
      refine ⟨?_, ?_⟩
      · intro b hb
        rcases List.mem_append.mp hb with hb | hb
        · exact hc.1 b hb
        · have hbk : b = k := by simpa using hb
          subst b
          exact hk a (by simp)
      · apply ih hc.2
        intro i hi
        exact hk i (by simp [hi])

/-- Os IDs produzidos por `idsAte` são estritamente crescentes. -/
theorem crescente_idsAte (k : ℕ) : Crescente (idsAte k) := by
  induction k with
  | zero => trivial
  | succ k ih =>
      exact crescente_concat (idsAte k) k ih (fun i hi => idsAte_mem i k |>.mp hi)

/-- Filtrar preserva a ordem estrita. -/
theorem crescente_filter (p : ℕ → Bool) : ∀ (l : List ℕ), Crescente l → Crescente (l.filter p)
  | [], _ => trivial
  | a :: as, h => by
      by_cases hp : p a = true
      · simp only [List.filter, hp, Crescente]
        exact ⟨fun b hb => h.1 b (List.mem_filter.mp hb).1, crescente_filter p as h.2⟩
      · simp only [List.filter, hp]
        exact crescente_filter p as h.2

/-- Uma lista estritamente crescente não tem duplicatas. -/
theorem crescente_nodup : ∀ (l : List ℕ), Crescente l → l.Nodup
  | [], _ => List.nodup_nil
  | a :: as, h => by
      apply List.nodup_cons.mpr
      exact ⟨fun ha => Nat.lt_irrefl a (h.1 a ha), crescente_nodup as h.2⟩

/-- Numa lista crescente, a ordem dos IDs coincide com a ordem das posições. -/
theorem indiceNat_lt_of_crescente (l : List ℕ) (hc : Crescente l) {a b : ℕ}
    (ha : a ∈ l) (hb : b ∈ l) (hab : a < b) : indiceNat a l < indiceNat b l := by
  induction l with
  | nil => simp at ha
  | cons x xs ih =>
      by_cases hxa : x = a
      · subst x
        have hbx : a ≠ b := ne_of_lt hab
        simp [indiceNat, hbx]
      · have ha' : a ∈ xs := by
          rcases List.mem_cons.mp ha with h | h
          · exact (hxa h.symm).elim
          · exact h
        by_cases hxb : x = b
        · subst x
          have hlt : b < a := hc.1 a ha'
          omega
        · have hb' : b ∈ xs := by
            rcases List.mem_cons.mp hb with h | h
            · exact (hxb h.symm).elim
            · exact h
          simp only [indiceNat, hxa, hxb, if_false]
          have hrec := ih hc.2 ha' hb'
          omega

/-- Os IDs vivos em ordem estrita da tabela original. -/
def ordenaVivos (vivos : List ℕ) (origem : List (No n)) : List ℕ :=
  (idsAte origem.length).filter (fun i => decide (i ∈ vivos))

/-- A ordenação filtra exatamente os vivos dentro do domínio da tabela. -/
@[simp] theorem mem_ordenaVivos (vivos : List ℕ) (origem : List (No n)) (i : ℕ) :
    i ∈ ordenaVivos vivos origem ↔ i < origem.length ∧ i ∈ vivos := by
  simp [ordenaVivos]

/-- Os vivos ordenados são estritamente crescentes. -/
theorem crescente_ordenaVivos (vivos : List ℕ) (origem : List (No n)) :
    Crescente (ordenaVivos vivos origem) := by
  exact crescente_filter _ _ (crescente_idsAte _)

/-- Os vivos ordenados não têm duplicatas. -/
theorem ordenaVivos_nodup (vivos : List ℕ) (origem : List (No n)) :
    (ordenaVivos vivos origem).Nodup :=
  crescente_nodup _ (crescente_ordenaVivos vivos origem)

/-- Numa lista sem duplicatas, a posição recuperada por `getElem?` é `indiceNat`. -/
theorem indiceNat_eq_getElem (l : List ℕ) (hn : l.Nodup) {i p : ℕ}
    (hp : l[p]? = some i) : indiceNat i l = p := by
  induction l generalizing p with
  | nil => simp at hp
  | cons a as ih =>
      by_cases hai : a = i
      · subst a
        cases p with
        | zero => simp [indiceNat]
        | succ p =>
            have hm : i ∈ as := by
              apply List.mem_of_getElem?
              simpa using hp
            have hnot : i ∉ as := (List.nodup_cons.mp hn).1
            exact (hnot hm).elim
      · cases p with
        | zero =>
            have h : a = i := Option.some.inj hp
            exact (hai h).elim
        | succ p =>
            simp only [indiceNat, hai, if_false]
            have hp' : as[p]? = some i := by simpa using hp
            have hrec := ih (List.nodup_cons.mp hn).2 hp'
            omega

/-- Compactação dos vivos em ordem estrita dos seus IDs originais. -/
def compactacaoOrdenada (vivos : List ℕ) (origem : List (No n)) : List (No n) :=
  compactacaoDosVivos (ordenaVivos vivos origem) origem

/-- A compactação ordenada produz uma tabela válida por IDs. -/
theorem compactacaoOrdenada_validaID (origem : List (No n)) (hv : ValidaID origem)
    (vivos : List ℕ) (_hb : ∀ i ∈ vivos, i < origem.length) (hf : Fechado vivos origem) :
    ValidaID (compactacaoOrdenada vivos origem) := by
  let ord := ordenaVivos vivos origem
  have hnod : ord.Nodup := ordenaVivos_nodup vivos origem
  have hcre : Crescente ord := crescente_ordenaVivos vivos origem
  intro p no hp
  change (compactacaoDosVivos ord origem)[p]? = some no at hp
  have hp0 : p < (compactacaoDosVivos ord origem).length := by
    by_contra hn
    have hn0 := List.getElem?_eq_none (show (compactacaoDosVivos ord origem).length ≤ p by omega)
    rw [hn0] at hp
    cases hp
  have hpLen : p < ord.length := by
    rw [compactacaoDosVivos_tamanho] at hp0
    exact hp0
  rw [compactacaoDosVivos, List.getElem?_map] at hp
  cases hpi : ord[p]? with
  | none => simp [hpi] at hp
  | some i =>
      have hno : mapeiaNo (fun j => indiceNat j ord) (leituraNo origem i) = no := by
        simpa [hpi] using hp
      subst no
      have himem : i ∈ ord := List.mem_of_getElem? hpi
      have hiM := mem_ordenaVivos vivos origem i |>.mp himem
      have hget : origem[i]? = some (leituraNo origem i) := by
        unfold leituraNo
        rw [List.getElem?_eq_getElem hiM.1]
        rfl
      have hvNo : filhosID (leituraNo origem i) i := hv i _ hget
      have hpos : indiceNat i ord = p := indiceNat_eq_getElem ord hnod hpi
      rw [← hpos]
      cases hno0 : leituraNo origem i with
      | falso => trivial
      | verdadeiro => trivial
      | letra l => trivial
      | e a b =>
          have hfech := hf i (No.e a b) hiM.2 (by simpa [hno0] using hget)
          have hab : a < i ∧ b < i := by simpa [hno0, filhosID] using hvNo
          have haOrd : a ∈ ord := mem_ordenaVivos vivos origem a |>.mpr ⟨by omega, hfech.1⟩
          have hbOrd : b ∈ ord := mem_ordenaVivos vivos origem b |>.mpr ⟨by omega, hfech.2⟩
          exact ⟨indiceNat_lt_of_crescente ord hcre haOrd himem hab.1,
            indiceNat_lt_of_crescente ord hcre hbOrd himem hab.2⟩
      | ou a b =>
          have hfech := hf i (No.ou a b) hiM.2 (by simpa [hno0] using hget)
          have hab : a < i ∧ b < i := by simpa [hno0, filhosID] using hvNo
          have haOrd : a ∈ ord := mem_ordenaVivos vivos origem a |>.mpr ⟨by omega, hfech.1⟩
          have hbOrd : b ∈ ord := mem_ordenaVivos vivos origem b |>.mpr ⟨by omega, hfech.2⟩
          exact ⟨indiceNat_lt_of_crescente ord hcre haOrd himem hab.1,
            indiceNat_lt_of_crescente ord hcre hbOrd himem hab.2⟩

/-- O fechamento original também fecha a lista ordenada dos vivos. -/
theorem fechado_ordenaVivos (origem : List (No n)) (hv : ValidaID origem)
    (vivos : List ℕ) (hf : Fechado vivos origem) : Fechado (ordenaVivos vivos origem) origem := by
  intro i no hi hget
  have hiM := mem_ordenaVivos vivos origem i |>.mp hi
  cases no with
  | falso => trivial
  | verdadeiro => trivial
  | letra l => trivial
  | e a b =>
      have hc := hf i (No.e a b) hiM.2 hget
      have hvNo : filhosID (No.e a b) i := hv i _ hget
      have hab : a < i ∧ b < i := hvNo
      exact ⟨mem_ordenaVivos vivos origem a |>.mpr ⟨by omega, hc.1⟩,
        mem_ordenaVivos vivos origem b |>.mpr ⟨by omega, hc.2⟩⟩
  | ou a b =>
      have hc := hf i (No.ou a b) hiM.2 hget
      have hvNo : filhosID (No.ou a b) i := hv i _ hget
      have hab : a < i ∧ b < i := hvNo
      exact ⟨mem_ordenaVivos vivos origem a |>.mpr ⟨by omega, hc.1⟩,
        mem_ordenaVivos vivos origem b |>.mpr ⟨by omega, hc.2⟩⟩

/-- A compactação ordenada preserva a leitura de todo ID vivo. -/
theorem avaliaID_compactacaoOrdenada {origem : List (No n)} {vivos : List ℕ}
    (hv : ValidaID origem) (hf : Fechado vivos origem) (x : Fin n → Bool)
    (f i : ℕ) (hi : i < origem.length) (hivi : i ∈ vivos) (hcomb : i < f) :
    avaliaID (compactacaoOrdenada vivos origem) x f (indiceNat i (ordenaVivos vivos origem)) =
      avaliaID origem x f i := by
  exact avaliaID_compactacaoDosVivos (origem := origem) (vivos := ordenaVivos vivos origem)
    (fechado_ordenaVivos origem hv vivos hf) x hv f i hi
    (mem_ordenaVivos vivos origem i |>.mpr ⟨hi, hivi⟩) hcomb

/-- A compactação ordenada nunca excede a tabela original. -/
theorem compactacaoOrdenada_nao_aumenta (vivos : List ℕ) (origem : List (No n)) :
    (compactacaoOrdenada vivos origem).length ≤ origem.length := by
  rw [compactacaoOrdenada, compactacaoDosVivos_tamanho]
  exact lista_ids_tamanho_limitado _ origem.length (ordenaVivos_nodup vivos origem)
    (fun i hi => (mem_ordenaVivos vivos origem i |>.mp hi).1)

/-- As raízes reindexadas pela coleta ordenada são válidas na tabela compactada. -/
theorem raizesCompactadasOrdenadas_validas (origem : List (No n)) (hv : ValidaID origem)
    (raizes : List ℕ) (hb : ∀ i ∈ raizes, i < origem.length) :
    let vivos := coletaDasRaizes origem hv raizes hb
    ∀ j ∈ raizes.map (fun i => indiceNat i (ordenaVivos vivos origem)),
      j < (compactacaoOrdenada vivos origem).length := by
  intro vivos j hj
  obtain ⟨i, hi, rfl⟩ := List.mem_map.mp hj
  have hp := coletaDasRaizes_propriedades origem hv raizes hb
  have hiV : i ∈ vivos := hp.2.2.2 i hi
  have hiOrd : i ∈ ordenaVivos vivos origem := mem_ordenaVivos vivos origem i |>.mpr ⟨hb i hi, hiV⟩
  have hpos := indiceNat_limite i (ordenaVivos vivos origem) hiOrd
  simpa [compactacaoOrdenada, compactacaoDosVivos_tamanho] using hpos

/-- Estado pendente compactado, com validade global provada. -/
def compactaPendenteOrdenado (s : EstadoPendente n) (hv : ValidaID s.tabela) : EstadoPendente n :=
  let vivos := coletaDasRaizes s.tabela hv s.raizes s.hb
  { tabela := compactacaoOrdenada vivos s.tabela
    raizes := s.raizes.map fun i => indiceNat i (ordenaVivos vivos s.tabela)
    hb := raizesCompactadasOrdenadas_validas s.tabela hv s.raizes s.hb }

/-- A compactação do estado preserva validade global. -/
theorem compactaPendenteOrdenado_validaID (s : EstadoPendente n) (hv : ValidaID s.tabela) :
    ValidaID (compactaPendenteOrdenado s hv).tabela := by
  let vivos := coletaDasRaizes s.tabela hv s.raizes s.hb
  have hp := coletaDasRaizes_propriedades s.tabela hv s.raizes s.hb
  exact compactacaoOrdenada_validaID s.tabela hv vivos hp.2.1 hp.2.2.1

/-- A leitura conjunta é preservada pela compactação ordenada das raízes. -/
theorem avaliaPendente_compactaOrdenado (s : EstadoPendente n) (hv : ValidaID s.tabela)
    (x : Fin n → Bool) (f : ℕ) (hf : ∀ i ∈ s.raizes, i < f) :
    avaliaPendente f (compactaPendenteOrdenado s hv) x = avaliaPendente f s x := by
  let vivos := coletaDasRaizes s.tabela hv s.raizes s.hb
  have hp := coletaDasRaizes_propriedades s.tabela hv s.raizes s.hb
  unfold avaliaPendente avaliaRaizesCom
  change ((s.raizes.map fun i => indiceNat i (ordenaVivos vivos s.tabela)).all fun j =>
    (avaliaID (compactacaoOrdenada vivos s.tabela) x f j).getD false) = _
  rw [List.all_map]
  apply all_eq_of_pointwise
  intro i hi
  simp only [Function.comp_def]
  rw [avaliaID_compactacaoOrdenada hv hp.2.2.1 x f i (s.hb i hi) (hp.2.2.2 i hi) (hf i hi)]

/-- A compactação do estado nunca aumenta a tabela. -/
theorem compactaPendenteOrdenado_nao_aumenta (s : EstadoPendente n) (hv : ValidaID s.tabela) :
    (compactaPendenteOrdenado s hv).tabela.length ≤ s.tabela.length := by
  exact compactacaoOrdenada_nao_aumenta _ _

/-- Passo canônico seguido de coleta, ordenação e compactação dos nós vivos. -/
def passoVariavelCanonicoCompactado (s : EstadoPendente n) (hv : ValidaID s.tabela) (v : Fin n) :
    EstadoPendente n :=
  compactaPendenteOrdenado (passoVariavelCanonico s hv v) (passoVariavelCanonico_validaID s hv v)

/-- O passo compactado preserva validade global. -/
theorem passoVariavelCanonicoCompactado_validaID (s : EstadoPendente n) (hv : ValidaID s.tabela)
    (v : Fin n) : ValidaID (passoVariavelCanonicoCompactado s hv v).tabela := by
  exact compactaPendenteOrdenado_validaID _ _

/-- A compactação depois do passo preserva exatamente a leitura existencial. -/
theorem leituraPendente_passoVariavelCanonicoCompactado (s : EstadoPendente n) (hv : ValidaID s.tabela)
    (v : Fin n) (x : Fin n → Bool) :
    leituraPendente (passoVariavelCanonicoCompactado s hv v) x = true ↔
      ∃ b, leituraPendente s (Function.update x v b) = true := by
  let u := passoVariavelCanonico s hv v
  have hu : ValidaID u.tabela := passoVariavelCanonico_validaID s hv v
  let c := compactaPendenteOrdenado u hu
  have hc : ValidaID c.tabela := compactaPendenteOrdenado_validaID u hu
  have hlen : c.tabela.length ≤ u.tabela.length := compactaPendenteOrdenado_nao_aumenta u hu
  have hstable : avaliaPendente (c.tabela.length + 1) c x =
      avaliaPendente (u.tabela.length + 1) c x := by
    exact avaliaLista_estavel c.tabela hc x (c.tabela.length + 1) (u.tabela.length + 1)
      c.raizes (fun i hi => by have h := c.hb i hi; omega) (fun i hi => by have h := c.hb i hi; omega)
  have hcompact : avaliaPendente (u.tabela.length + 1) c x = avaliaPendente (u.tabela.length + 1) u x := by
    exact avaliaPendente_compactaOrdenado u hu x (u.tabela.length + 1) (fun i hi => by have h := u.hb i hi; omega)
  change avaliaPendente (c.tabela.length + 1) c x = true ↔ _
  rw [hstable, hcompact]
  exact leituraPendente_passoVariavelCanonico s hv v x

/-- Passo compactado no estado que transporta validade. -/
def passoValidoCompactado (s : EstadoValido n) (v : Fin n) : EstadoValido n where
  estado := passoVariavelCanonicoCompactado s.estado s.valida v
  valida := passoVariavelCanonicoCompactado_validaID s.estado s.valida v

@[simp] theorem passoValidoCompactado_estado (s : EstadoValido n) (v : Fin n) :
    (passoValidoCompactado s v).estado = passoVariavelCanonicoCompactado s.estado s.valida v := rfl

/-- Iteração canônica com compactação após cada variável. -/
def iteraSuporteCompactado : List (Fin n) → EstadoValido n → EstadoValido n
  | [], s => s
  | v :: vs, s => iteraSuporteCompactado vs (passoValidoCompactado s v)

/-- A iteração compactada abre exatamente as variáveis da lista. -/
theorem leitura_iteraSuporteCompactado (vs : List (Fin n)) (s : EstadoValido n) (x : Fin n → Bool) :
    leituraPendente (iteraSuporteCompactado vs s).estado x = true ↔
      ∃ y, concordaFora vs x y ∧ leituraPendente s.estado y = true := by
  induction vs generalizing s x with
  | nil =>
      simp only [iteraSuporteCompactado]
      constructor
      · intro h
        exact ⟨x, by simp [concordaFora], h⟩
      · rintro ⟨y, h, hy⟩
        have hyx : y = x := funext fun i => h i (by simp)
        rwa [hyx] at hy
  | cons i is ih =>
      simp only [iteraSuporteCompactado]
      rw [ih]
      simp only [passoValidoCompactado_estado]
      simp_rw [leituraPendente_passoVariavelCanonicoCompactado]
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

/-- Depois de todas as variáveis, a leitura compactada não depende da palavra inicial. -/
theorem leitura_iteraSuporteCompactado_todas (s : EstadoValido n) (x : Fin n → Bool) :
    leituraPendente (iteraSuporteCompactado (List.finRange n) s).estado x = true ↔
      ∃ y, leituraPendente s.estado y = true := by
  rw [leitura_iteraSuporteCompactado]
  constructor
  · rintro ⟨y, _, hy⟩
    exact ⟨y, hy⟩
  · rintro ⟨y, hy⟩
    refine ⟨y, ?_, hy⟩
    intro i hi
    simp at hi

/-- Decisor SAT com canonização e compactação após cada eliminação. -/
def decideSuporteCompactado (f : CNF n) : Bool :=
  leituraPendente (iteraSuporteCompactado (List.finRange n) (inicialSuporte f)).estado (fun _ => false)

/-- O decisor canônico compactado é exatamente SAT. -/
theorem decideSuporteCompactado_e_sat (f : CNF n) : decideSuporteCompactado f = true ↔ SAT f := by
  unfold decideSuporteCompactado
  rw [leitura_iteraSuporteCompactado_todas]
  constructor
  · rintro ⟨y, hy⟩
    exact (dagFormula_sat f).mp ⟨y, (leitura_inicialSuporte f y).mp hy⟩
  · intro h
    obtain ⟨y, hy⟩ := (dagFormula_sat f).mpr h
    exact ⟨y, (leitura_inicialSuporte f y).mpr hy⟩

/-- O decisor compactado tem o mesmo bit que o original. -/
theorem decideSuporteCompactado_e (f : CNF n) : decideSuporteCompactado f = decideSuporte f := by
  apply Bool.eq_iff_iff.mpr
  exact (decideSuporteCompactado_e_sat f).trans (decideSuporte_e_sat f).symm

/-- Na entrada crua da fronteira, o decisor compactado é `decideSAT`. -/
theorem decideSuporteCompactado_paraCNF (f : FormulaCrua) :
    decideSuporteCompactado (paraCNF f) = decideSAT f := by
  rw [decideSuporteCompactado_e]
  exact decideSuporte_paraCNF f

/-- Interning de um DAG já usando os construtores canônicos `E` e `OU`. -/
def internoDAGCanonica : Dag n → List (No n) → List (No n) × ℕ
  | .falso, t => internoNo .falso t
  | .verdadeiro, t => internoNo .verdadeiro t
  | .letra l, t => internoNo (.letra l) t
  | .e a b, t =>
      let ra := internoDAGCanonica a t
      let rb := internoDAGCanonica b ra.1
      internoE ra.2 rb.2 rb.1
  | .ou a b, t =>
      let ra := internoDAGCanonica a t
      let rb := internoDAGCanonica b ra.1
      internoOU ra.2 rb.2 rb.1


/-- A conjunção canônica também acrescenta no máximo um registro. -/
theorem internoE_tamanho_tabela (a b : ℕ) (t : List (No n)) :
    (internoE a b t).1.length ≤ t.length + 1 := by
  unfold internoE
  split
  · exact internoNo_tamanho_tabela _ _
  · split
    · simp
    · split
      · simp
      · split
        · simp
        · exact internoNo_tamanho_tabela _ _

/-- A disjunção canônica também acrescenta no máximo um registro. -/
theorem internoOU_tamanho_tabela (a b : ℕ) (t : List (No n)) :
    (internoOU a b t).1.length ≤ t.length + 1 := by
  unfold internoOU
  split
  · exact internoNo_tamanho_tabela _ _
  · split
    · simp
    · split
      · simp
      · split
        · simp
        · exact internoNo_tamanho_tabela _ _

/-- O interning canônico tem a mesma cota linear no tamanho sintático do DAG. -/
theorem internoDAGCanonica_tamanho_tabela (d : Dag n) (t : List (No n)) :
    (internoDAGCanonica d t).1.length ≤ t.length + tamanho d := by
  induction d generalizing t with
  | falso => simpa [internoDAGCanonica, tamanho] using internoNo_tamanho_tabela (No.falso (n := n)) t
  | verdadeiro =>
      simpa [internoDAGCanonica, tamanho] using internoNo_tamanho_tabela (No.verdadeiro (n := n)) t
  | letra l =>
      simpa [internoDAGCanonica, tamanho] using internoNo_tamanho_tabela (No.letra l) t
  | e a b iha ihb =>
      have ha := iha t
      have hb := ihb (internoDAGCanonica a t).1
      have hp := internoE_tamanho_tabela (internoDAGCanonica a t).2
        (internoDAGCanonica b (internoDAGCanonica a t).1).2
        (internoDAGCanonica b (internoDAGCanonica a t).1).1
      simp only [internoDAGCanonica, tamanho]
      omega
  | ou a b iha ihb =>
      have ha := iha t
      have hb := ihb (internoDAGCanonica a t).1
      have hp := internoOU_tamanho_tabela (internoDAGCanonica a t).2
        (internoDAGCanonica b (internoDAGCanonica a t).1).2
        (internoDAGCanonica b (internoDAGCanonica a t).1).1
      simp only [internoDAGCanonica, tamanho]
      omega

/-- Juntar `k` IDs sem simplificação acrescenta no máximo `k + 1` registros. -/
theorem juntaIDs_tamanho_tabela (t : List (No n)) (is : List ℕ) :
    (juntaIDs t is).1.length ≤ t.length + is.length + 1 := by
  induction is generalizing t with
  | nil => simpa [juntaIDs] using internoNo_tamanho_tabela (No.verdadeiro (n := n)) t
  | cons i is ih =>
      have hrec := ih t
      have hp := internoNo_tamanho_tabela (No.e i (juntaIDs t is).2) (juntaIDs t is).1
      simp only [juntaIDs, List.length_cons]
      omega

/-- A junção canônica tem a mesma cota `k + 1`. -/
theorem juntaIDsCanonica_tamanho_tabela (t : List (No n)) (is : List ℕ) :
    (juntaIDsCanonica t is).1.length ≤ t.length + is.length + 1 := by
  induction is generalizing t with
  | nil => simpa [juntaIDsCanonica] using internoNo_tamanho_tabela (No.verdadeiro (n := n)) t
  | cons i is ih =>
      have hrec := ih t
      have hp := internoE_tamanho_tabela i (juntaIDsCanonica t is).2 (juntaIDsCanonica t is).1
      simp only [juntaIDsCanonica, List.length_cons]
      omega

/-- O interning canônico produz validade, extensão e raiz válida. -/
theorem internoDAGCanonica_propriedades (d : Dag n) :
    ∀ t : List (No n), ValidaID t →
      let r := internoDAGCanonica d t
      ValidaID r.1 ∧ Extensao t r.1 ∧ r.2 < r.1.length := by
  induction d with
  | falso =>
      intro t ht
      exact ⟨internoNo_validaID _ _ ht trivial, internoNo_extensao _ _, internoNo_limite _ _⟩
  | verdadeiro =>
      intro t ht
      exact ⟨internoNo_validaID _ _ ht trivial, internoNo_extensao _ _, internoNo_limite _ _⟩
  | letra l =>
      intro t ht
      exact ⟨internoNo_validaID _ _ ht trivial, internoNo_extensao _ _, internoNo_limite _ _⟩
  | e a b iha ihb =>
      intro t ht
      let ra := internoDAGCanonica a t
      have ha : ValidaID ra.1 ∧ Extensao t ra.1 ∧ ra.2 < ra.1.length := by simpa [ra] using iha t ht
      let rb := internoDAGCanonica b ra.1
      have hb : ValidaID rb.1 ∧ Extensao ra.1 rb.1 ∧ rb.2 < rb.1.length := by simpa [rb] using ihb ra.1 ha.1
      have hp := internoE_propriedades rb.1 hb.1 ra.2 rb.2
        (lt_of_lt_of_le ha.2.2 (extensao_length hb.2.1)) hb.2.2
      exact ⟨hp.1, extensao_trans ha.2.1 (extensao_trans hb.2.1 hp.2.1), hp.2.2⟩
  | ou a b iha ihb =>
      intro t ht
      let ra := internoDAGCanonica a t
      have ha : ValidaID ra.1 ∧ Extensao t ra.1 ∧ ra.2 < ra.1.length := by simpa [ra] using iha t ht
      let rb := internoDAGCanonica b ra.1
      have hb : ValidaID rb.1 ∧ Extensao ra.1 rb.1 ∧ rb.2 < rb.1.length := by simpa [rb] using ihb ra.1 ha.1
      have hp := internoOU_propriedades rb.1 hb.1 ra.2 rb.2
        (lt_of_lt_of_le ha.2.2 (extensao_length hb.2.1)) hb.2.2
      exact ⟨hp.1, extensao_trans ha.2.1 (extensao_trans hb.2.1 hp.2.1), hp.2.2⟩

/-- O interning canônico avalia exatamente o DAG original com combustível para a tabela final. -/
theorem avaliaID_internoDAGCanonica (d : Dag n) (x : Fin n → Bool) :
    ∀ (t : List (No n)) (f : ℕ), ValidaID t → (internoDAGCanonica d t).1.length ≤ f →
      avaliaID (internoDAGCanonica d t).1 x f (internoDAGCanonica d t).2 = some (avalia x d) := by
  induction d with
  | falso =>
      intro t f ht hfl
      have hpos0 : 0 < (internoDAGCanonica Dag.falso t).1.length := by
        have h := internoNo_limite (No.falso (n := n)) t
        change 0 < (internoNo No.falso t).1.length
        omega
      have hpos : 0 < f := lt_of_lt_of_le hpos0 hfl
      cases f with
      | zero => omega
      | succ F => simp [internoDAGCanonica, avaliaID, avalia, internoNo_getElem?]
  | verdadeiro =>
      intro t f ht hfl
      have hpos0 : 0 < (internoDAGCanonica Dag.verdadeiro t).1.length := by
        have h := internoNo_limite (No.verdadeiro (n := n)) t
        change 0 < (internoNo No.verdadeiro t).1.length
        omega
      have hpos : 0 < f := lt_of_lt_of_le hpos0 hfl
      cases f with
      | zero => omega
      | succ F => simp [internoDAGCanonica, avaliaID, avalia, internoNo_getElem?]
  | letra l =>
      intro t f ht hfl
      have hpos0 : 0 < (internoDAGCanonica (Dag.letra l) t).1.length := by
        have h := internoNo_limite (No.letra l) t
        change 0 < (internoNo (No.letra l) t).1.length
        omega
      have hpos : 0 < f := lt_of_lt_of_le hpos0 hfl
      cases f with
      | zero => omega
      | succ F => simp [internoDAGCanonica, avaliaID, avalia, internoNo_getElem?]
  | e a b iha ihb =>
      intro t f ht hfl
      let ra := internoDAGCanonica a t
      have ha : ValidaID ra.1 ∧ Extensao t ra.1 ∧ ra.2 < ra.1.length := by
        simpa [ra] using internoDAGCanonica_propriedades a t ht
      let rb := internoDAGCanonica b ra.1
      have hb : ValidaID rb.1 ∧ Extensao ra.1 rb.1 ∧ rb.2 < rb.1.length := by
        simpa [rb] using internoDAGCanonica_propriedades b ra.1 ha.1
      let q := internoE ra.2 rb.2 rb.1
      have hq := internoE_propriedades rb.1 hb.1 ra.2 rb.2
        (lt_of_lt_of_le ha.2.2 (extensao_length hb.2.1)) hb.2.2
      have hflQ : q.1.length ≤ f := by simpa [q, ra, rb, internoDAGCanonica] using hfl
      simp only [q] at hflQ
      have hflA : ra.1.length ≤ f := by
        have h1 := extensao_length hb.2.1
        have h2 := extensao_length hq.2.1
        omega
      have hflB : rb.1.length ≤ f := le_trans (extensao_length hq.2.1) hflQ
      have hia := iha t f ht hflA
      have hib := ihb ra.1 f ha.1 hflB
      change avaliaID ra.1 x f ra.2 = some (avalia x a) at hia
      change avaliaID rb.1 x f rb.2 = some (avalia x b) at hib
      have hia' : avaliaID rb.1 x f ra.2 = some (avalia x a) :=
        (avaliaID_extensao hb.2.1 x ha.1 f ra.2 ha.2.2 (by omega)).trans hia
      have hroot : q.2 < f := lt_of_lt_of_le hq.2.2 hflQ
      have hE := avaliaID_internoE rb.1 hb.1 ra.2 rb.2
        (lt_of_lt_of_le ha.2.2 (extensao_length hb.2.1)) hb.2.2 x f
        (lt_of_lt_of_le ha.2.2 hflA) (lt_of_lt_of_le hb.2.2 hflB) hroot
      change avaliaID q.1 x f q.2 = some (avalia x a && avalia x b)
      rw [hE, hia', hib]
      rfl
  | ou a b iha ihb =>
      intro t f ht hfl
      let ra := internoDAGCanonica a t
      have ha : ValidaID ra.1 ∧ Extensao t ra.1 ∧ ra.2 < ra.1.length := by
        simpa [ra] using internoDAGCanonica_propriedades a t ht
      let rb := internoDAGCanonica b ra.1
      have hb : ValidaID rb.1 ∧ Extensao ra.1 rb.1 ∧ rb.2 < rb.1.length := by
        simpa [rb] using internoDAGCanonica_propriedades b ra.1 ha.1
      let q := internoOU ra.2 rb.2 rb.1
      have hq := internoOU_propriedades rb.1 hb.1 ra.2 rb.2
        (lt_of_lt_of_le ha.2.2 (extensao_length hb.2.1)) hb.2.2
      have hflQ : q.1.length ≤ f := by simpa [q, ra, rb, internoDAGCanonica] using hfl
      simp only [q] at hflQ
      have hflA : ra.1.length ≤ f := by
        have h1 := extensao_length hb.2.1
        have h2 := extensao_length hq.2.1
        omega
      have hflB : rb.1.length ≤ f := le_trans (extensao_length hq.2.1) hflQ
      have hia := iha t f ht hflA
      have hib := ihb ra.1 f ha.1 hflB
      change avaliaID ra.1 x f ra.2 = some (avalia x a) at hia
      change avaliaID rb.1 x f rb.2 = some (avalia x b) at hib
      have hia' : avaliaID rb.1 x f ra.2 = some (avalia x a) :=
        (avaliaID_extensao hb.2.1 x ha.1 f ra.2 ha.2.2 (by omega)).trans hia
      have hroot : q.2 < f := lt_of_lt_of_le hq.2.2 hflQ
      have hOU := avaliaID_internoOU rb.1 hb.1 ra.2 rb.2
        (lt_of_lt_of_le ha.2.2 (extensao_length hb.2.1)) hb.2.2 x f
        (lt_of_lt_of_le ha.2.2 hflA) (lt_of_lt_of_le hb.2.2 hflB) hroot
      change avaliaID q.1 x f q.2 = some (avalia x a || avalia x b)
      rw [hOU, hia', hib]
      rfl

/-- Estado inicial já inteiramente canônico. -/
def inicialSuporteCanonico (f : CNF n) : EstadoValido n :=
  let r := internoDAGCanonica (dagFormula f) []
  { estado :=
      { tabela := r.1
        raizes := [r.2]
        hb := by
          intro i hi
          have hie : i = r.2 := by simpa using hi
          subst i
          exact (internoDAGCanonica_propriedades (dagFormula f) [] (by intro i no h; simp at h)).2.2 }
    valida := (internoDAGCanonica_propriedades (dagFormula f) [] (by intro i no h; simp at h)).1 }

/-- A inicialização canônica lê exatamente a fórmula. -/
theorem leitura_inicialSuporteCanonico (f : CNF n) (x : Fin n → Bool) :
    leituraPendente (inicialSuporteCanonico f).estado x = true ↔ avalia x (dagFormula f) = true := by
  have hv0 : ValidaID ([] : List (No n)) := by intro i no h; simp at h
  have haval := avaliaID_internoDAGCanonica (dagFormula f) x []
    ((internoDAGCanonica (dagFormula f) []).1.length + 1) hv0 (by omega)
  unfold leituraPendente avaliaPendente
  change avaliaRaizesCom ((internoDAGCanonica (dagFormula f) []).1.length + 1)
    (internoDAGCanonica (dagFormula f) []).1 x [(internoDAGCanonica (dagFormula f) []).2] = true ↔ _
  rw [avaliaRaizesCom_singleton_eq_true, haval]
  simp

/-- Decisor compactado com inicialização também canônica. -/
def decideSuporteCompactadoCanonico (f : CNF n) : Bool :=
  leituraPendente (iteraSuporteCompactado (List.finRange n) (inicialSuporteCanonico f)).estado (fun _ => false)

/-- O decisor com canonização desde a entrada é exatamente SAT. -/
theorem decideSuporteCompactadoCanonico_e_sat (f : CNF n) :
    decideSuporteCompactadoCanonico f = true ↔ SAT f := by
  unfold decideSuporteCompactadoCanonico
  rw [leitura_iteraSuporteCompactado_todas]
  constructor
  · rintro ⟨y, hy⟩
    exact (dagFormula_sat f).mp ⟨y, (leitura_inicialSuporteCanonico f y).mp hy⟩
  · intro h
    obtain ⟨y, hy⟩ := (dagFormula_sat f).mpr h
    exact ⟨y, (leitura_inicialSuporteCanonico f y).mpr hy⟩

/-- Na entrada crua, a versão inteiramente canônica é `decideSAT`. -/
theorem decideSuporteCompactadoCanonico_paraCNF (f : FormulaCrua) :
    decideSuporteCompactadoCanonico (paraCNF f) = decideSAT f := by
  apply Bool.eq_iff_iff.mpr
  rw [decideSuporteCompactadoCanonico_e_sat]
  classical
  unfold decideSAT
  rw [decide_eq_true_eq]
  exact (sat_cru_sse_sat f).symm.trans (satisfazivel_iff_satcru f).symm

/-- A fronteira escrita para o decisor canônico e compactado: uma TM2 polinomial que o compute. -/
def FronteiraDoCompactadoCanonico : Prop :=
  Nonempty (Turing.TM2ComputableInPolyTime codificaSoFormula codificaSaida
    (fun f => decideSuporteCompactadoCanonico (paraCNF f)))

/-- Existir uma TM2 polinomial para o decisor canônico e compactado é exatamente `AFronteira`. -/
theorem fronteiraDoCompactadoCanonico_e_fronteira : FronteiraDoCompactadoCanonico ↔ AFronteira := by
  unfold FronteiraDoCompactadoCanonico AFronteira
  simp only [decideSuporteCompactadoCanonico_paraCNF]

/-- A forma de tempo isolada para o decisor canônico e compactado: uma TM2 que o execute com relógio polinomial
dá `AFronteira`, sem usar outro decisor. -/
theorem fronteira_se_relogio_do_compactadoCanonico
    (h : Turing.TM2ComputableInTime codificaSoFormula codificaSaida
      (fun f => decideSuporteCompactadoCanonico (paraCNF f)))
    (hp : RelogioPolinomial h.time) : AFronteira := by
  apply fronteiraDoCompactadoCanonico_e_fronteira.mp
  obtain ⟨p, hp⟩ := hp
  refine ⟨⟨h.toTM2ComputableAux, p, fun a => ?_⟩⟩
  exact ⟨(h.outputsFun a).toEvalsTo, (h.outputsFun a).steps_le_m.trans (hp _)⟩

/-- O passo canônico acrescenta no máximo uma raiz pendente. -/
theorem passoVariavelCanonico_raizes_length (s : EstadoPendente n) (hv : ValidaID s.tabela) (v : Fin n) :
    (passoVariavelCanonico s hv v).raizes.length ≤ s.raizes.length + 1 := by
  change (foraComSuporte (suporteTabela s.tabela v) s.raizes ++ [_]).length ≤ _
  rw [List.length_append, List.length_singleton]
  exact Nat.add_le_add_right (List.length_filter_le _ _) 1

/-- A compactação preserva o número de raízes, logo o passo compactado tem a mesma cota. -/
theorem passoVariavelCanonicoCompactado_raizes_length (s : EstadoPendente n) (hv : ValidaID s.tabela)
    (v : Fin n) :
    (passoVariavelCanonicoCompactado s hv v).raizes.length ≤ s.raizes.length + 1 := by
  have h := passoVariavelCanonico_raizes_length s hv v
  change (compactaPendenteOrdenado (passoVariavelCanonico s hv v)
    (passoVariavelCanonico_validaID s hv v)).raizes.length ≤ _
  simp only [compactaPendenteOrdenado, List.length_map]
  exact h

/-- Depois de `k` variáveis, há no máximo `k` raízes além das iniciais. -/
theorem iteraSuporteCompactado_raizes_length (vs : List (Fin n)) (s : EstadoValido n) :
    (iteraSuporteCompactado vs s).estado.raizes.length ≤ s.estado.raizes.length + vs.length := by
  induction vs generalizing s with
  | nil => simp [iteraSuporteCompactado]
  | cons v vs ih =>
      simp only [iteraSuporteCompactado, List.length_cons]
      have h1 := passoVariavelCanonicoCompactado_raizes_length s.estado s.valida v
      have h2 := ih (passoValidoCompactado s v)
      simp only [passoValidoCompactado_estado] at h2
      omega

/-- Condição global: tabela mais raízes do decisor canônico e compactado limitadas por um polinômio da entrada
crua, para toda fórmula e toda lista de letras (refutada em `ACotaDosEstadosCanonicosNaoExiste`). -/
def CotaPolinomialDosEstadosCompactadoCanonico : Prop :=
  ∃ p : Polynomial ℕ, ∀ (f : FormulaCrua) (vs : List (Fin (nomesDaFita f))),
    let s := (iteraSuporteCompactado vs (inicialSuporteCanonico (paraCNF f))).estado
    s.tabela.length + s.raizes.length ≤ p.eval (codificaSoFormula f).length

end TGLExt.ODAGDaEliminacao


/-!
# Procura estrutural de nós sobre códigos de fita

A tabela e a consulta são serializadas antes da construção da máquina. Cada número
usa o codec unário terminado de `GeneralCircuit.Encoding`; cada registro é separado
por um `none` interno, e a consulta é separada da tabela por um `none` externo.
-/

noncomputable section

namespace TGLExt.TM2ProcuraNo

open CLRS.Chapter34
open TGLExt.ODAGDaEliminacao

/-- Código finito e terminado dos nós do DAG. -/
def encodeNo {n : ℕ} : No n → List CircuitSym
  | .falso => [.constFalseMark]
  | .verdadeiro => [.constTrueMark]
  | .letra l => .inputMark :: (if l.pos then .constTrueMark else .constFalseMark) :: encNat l.var.val
  | .e a b => .andMark :: (encNat a ++ encNat b)
  | .ou a b => .orMark :: (encNat a ++ encNat b)

/-- O codec unário terminado é injetivo. -/
theorem encNat_injective {a b : ℕ} (h : encNat a = encNat b) : a = b := by
  have hlen := congrArg List.length h
  simpa [encNat] using hlen

/-- Duas sequências de dois números terminados só coincidem componente a componente. -/
theorem encNat_append_injective {a b c d : ℕ}
    (h : encNat a ++ encNat b = encNat c ++ encNat d) : a = c ∧ b = d := by
  have hd := congrArg decNat h
  simp only [decNat_encNat, Option.some.injEq, Prod.mk.injEq] at hd
  obtain ⟨hac, hbd⟩ := hd
  exact ⟨hac, encNat_injective hbd⟩

/-- Nós diferentes nunca recebem o mesmo código. -/
theorem encodeNo_injective {n : ℕ} : Function.Injective (@encodeNo n) := by
  intro x y h
  cases x <;> cases y <;> simp [encodeNo] at h ⊢
  case letra.letra l m =>
    rcases h with ⟨hs, hv⟩
    rcases l with ⟨i, p⟩
    rcases m with ⟨j, q⟩
    have hij : i = j := Fin.ext (encNat_injective hv)
    subst j
    cases p <;> cases q <;> simp at hs ⊢
  case e.e a b c d =>
    exact encNat_append_injective h
  case ou.ou a b c d =>
    exact encNat_append_injective h

/-- Procura da primeira ocorrência de um código numa lista de registros. -/
def primeiroIndice {Γ : Type} [DecidableEq Γ] (q : List Γ) : List (List Γ) → Option ℕ
  | [] => none
  | a :: as => if a = q then some 0 else (primeiroIndice q as).map fun i => i + 1

/-- Um registro é uma sequência de símbolos presentes terminada por `none`. -/
def encodeCodeRow {Γ : Type} (row : List Γ) : List (Option Γ) :=
  row.map some ++ [none]

/-- A tabela é a concatenação dos seus registros terminados. -/
def encodeCodeRows {Γ : Type} (rows : List (List Γ)) : List (Option Γ) :=
  rows.flatMap encodeCodeRow

/-- Entrada total: consulta terminada, separador externo e registros da tabela. -/
def lookupInput {Γ : Type} (q : List Γ) (rows : List (List Γ)) : List (Option (Option Γ)) :=
  (encodeCodeRow q).map some ++ [none] ++ (encodeCodeRows rows).map some

/-- Saída da procura: ausência e presença têm códigos booleanos distintos. -/
def encodeOptionNat : Option ℕ → List Bool
  | none => [false]
  | some i => true :: List.replicate i false

/-- A procura sobre os códigos é exatamente a procura estrutural já provada no DAG. -/
theorem primeiroIndice_encodeNo {n : ℕ} (no : No n) (t : List (No n)) :
    primeiroIndice (encodeNo no) (t.map encodeNo) = procuraNo no t := by
  induction t with
  | nil => rfl
  | cons a t ih =>
      by_cases h : a = no
      · subst a
        simp [primeiroIndice, procuraNo]
      · have hc : encodeNo a ≠ encodeNo no := fun he => h (encodeNo_injective he)
        simp [primeiroIndice, procuraNo, h, hc, ih]

end TGLExt.TM2ProcuraNo


set_option autoImplicit false

/-!
# Máquina de procura em registros codificados

A consulta é preservada por um par de pilhas. Cada tentativa copia a consulta para
o cursor e para a reserva, carrega um registro e compara as duas sequências. Em caso
de diferença, a reserva restaura a consulta e o índice é incrementado.
-/

noncomputable section

namespace TGLExt.TM2ProcuraCodigos

/-- Símbolo externo: payload, fim de registro ou separador consulta/tabela. -/
inductive Simbolo (Γ : Type) where
  | dado (a : Γ) | fimRegistro | separador
  deriving DecidableEq, Fintype, Inhabited

/-- Pilhas da máquina. -/
inductive Fita where
  | entrada | consulta | reserva | cursor | candidato | saida | indice
  deriving DecidableEq, Fintype, Inhabited

/-- Alfabeto de cada pilha. -/
abbrev Alfabeto (Γ : Type) : Fita → Type
  | .entrada | .consulta | .reserva | .cursor | .candidato | .indice => Simbolo Γ
  | .saida => Bool

/-- Memória finita para os dois valores de uma comparação. -/
structure Memoria (Γ : Type) where
  esquerda : Option (Simbolo Γ)
  direita : Option (Simbolo Γ)

private def memoriaEquiv {Γ : Type} :
    (Option (Simbolo Γ) × Option (Simbolo Γ)) ≃ Memoria Γ where
  toFun m := ⟨m.1, m.2⟩
  invFun m := (m.esquerda, m.direita)
  left_inv m := by cases m; rfl
  right_inv m := by cases m; rfl

noncomputable instance {Γ : Type} [Fintype Γ] : Fintype (Memoria Γ) :=
  Fintype.ofEquiv (Option (Simbolo Γ) × Option (Simbolo Γ)) memoriaEquiv

instance {Γ : Type} : Inhabited (Memoria Γ) := ⟨⟨none, none⟩⟩

/-- Fases da máquina de procura. -/
inductive Rotulo where
  | inicio | separador | novaLinha
  | copiaCursor | carregaCandidato
  | comparaCursor | comparaCandidato
  | limpaCursor | limpaCandidato | restauraConsulta | incrementa
  | limpaEntradaEncontrado | limpaReservaEncontrado
  | emiteIndice | emitePresente
  | limpaConsultaAusente | limpaIndiceAusente | respondeAusente
  | fim
  deriving DecidableEq, Fintype, Inhabited

/-- Programa direto da procura. -/
noncomputable def programa (Γ : Type) [Fintype Γ] [DecidableEq Γ] :
    Rotulo → Turing.TM2.Stmt (Alfabeto Γ) Rotulo (Memoria Γ)
  | .inicio =>
      .pop .entrada (fun v x => { v with esquerda := x }) <|
        .branch (fun v => match v.esquerda with | some (.dado _) => true | _ => false)
          (.push .consulta (fun v => v.esquerda.getD .fimRegistro) <| .goto fun _ => .inicio)
          (.goto fun v => match v.esquerda with
            | some .fimRegistro => .separador
            | _ => .limpaConsultaAusente)
  | .separador =>
      .pop .entrada (fun v x => { v with esquerda := x }) <| .goto fun v =>
        if v.esquerda = some .separador then .novaLinha else .limpaConsultaAusente
  | .novaLinha =>
      .peek .entrada (fun v x => { v with esquerda := x }) <| .goto fun v =>
        if v.esquerda.isSome then .copiaCursor else .limpaConsultaAusente
  | .copiaCursor =>
      .pop .consulta (fun v x => { v with esquerda := x }) <|
        .branch (fun v => v.esquerda.isSome)
          (.push .cursor (fun v => v.esquerda.getD .fimRegistro) <|
            .push .reserva (fun v => v.esquerda.getD .fimRegistro) <| .goto fun _ => .copiaCursor)
          (.goto fun _ => .carregaCandidato)
  | .carregaCandidato =>
      .pop .entrada (fun v x => { v with esquerda := x }) <|
        .branch (fun v => match v.esquerda with | some (.dado _) => true | _ => false)
          (.push .candidato (fun v => v.esquerda.getD .fimRegistro) <| .goto fun _ => .carregaCandidato)
          (.goto fun v => match v.esquerda with
            | some .fimRegistro => .comparaCursor
            | _ => .limpaConsultaAusente)
  | .comparaCursor =>
      .pop .cursor (fun v x => { v with esquerda := x }) <| .goto fun _ => .comparaCandidato
  | .comparaCandidato =>
      .pop .candidato (fun v x => { v with direita := x }) <| .goto fun v =>
        match v.esquerda, v.direita with
        | none, none => .limpaEntradaEncontrado
        | some a, some b => if a = b then .comparaCursor else .limpaCursor
        | _, _ => .limpaCursor
  | .limpaCursor =>
      .pop .cursor (fun v x => { v with esquerda := x }) <| .goto fun v =>
        if v.esquerda.isSome then .limpaCursor else .limpaCandidato
  | .limpaCandidato =>
      .pop .candidato (fun v x => { v with direita := x }) <| .goto fun v =>
        if v.direita.isSome then .limpaCandidato else .restauraConsulta
  | .restauraConsulta =>
      .pop .reserva (fun v x => { v with esquerda := x }) <|
        .branch (fun v => v.esquerda.isSome)
          (.push .consulta (fun v => v.esquerda.getD .fimRegistro) <| .goto fun _ => .restauraConsulta)
          (.goto fun _ => .incrementa)
  | .incrementa => .push .indice (fun _ => .fimRegistro) <| .goto fun _ => .novaLinha
  | .limpaEntradaEncontrado =>
      .pop .entrada (fun v x => { v with esquerda := x }) <| .goto fun v =>
        if v.esquerda.isSome then .limpaEntradaEncontrado else .limpaReservaEncontrado
  | .limpaReservaEncontrado =>
      .pop .reserva (fun v x => { v with esquerda := x }) <| .goto fun v =>
        if v.esquerda.isSome then .limpaReservaEncontrado else .emiteIndice
  | .emiteIndice =>
      .pop .indice (fun v x => { v with esquerda := x }) <|
        .branch (fun v => v.esquerda.isSome)
          (.push .saida (fun _ => false) <| .goto fun _ => .emiteIndice)
          (.goto fun _ => .emitePresente)
  | .emitePresente => .push .saida (fun _ => true) <| .goto fun _ => .fim
  | .limpaConsultaAusente =>
      .pop .consulta (fun v x => { v with esquerda := x }) <| .goto fun v =>
        if v.esquerda.isSome then .limpaConsultaAusente else .limpaIndiceAusente
  | .limpaIndiceAusente =>
      .pop .indice (fun v x => { v with esquerda := x }) <| .goto fun v =>
        if v.esquerda.isSome then .limpaIndiceAusente else .respondeAusente
  | .respondeAusente => .push .saida (fun _ => false) <| .goto fun _ => .fim
  | .fim => .load (fun _ => ⟨none, none⟩) .halt

/-- A TM2 finita associada ao programa. -/
noncomputable abbrev maquina (Γ : Type) [Fintype Γ] [DecidableEq Γ] : Turing.FinTM2 where
  K := Fita
  k₀ := .entrada
  k₁ := .saida
  Γ := Alfabeto Γ
  Λ := Rotulo
  main := .inicio
  σ := Memoria Γ
  initialState := ⟨none, none⟩
  m := programa Γ

/-- Atribuição das listas às pilhas, sem esconder nenhum estado auxiliar. -/
noncomputable def pilhas {Γ : Type} (entrada consulta reserva cursor candidato : List (Simbolo Γ))
    (saida : List Bool) (indice : List (Simbolo Γ)) : ∀ k, List (Alfabeto Γ k)
  | .entrada => entrada
  | .consulta => consulta
  | .reserva => reserva
  | .cursor => cursor
  | .candidato => candidato
  | .saida => saida
  | .indice => indice

/-- Configuração nomeada usada nas provas de fase. -/
noncomputable def cfg {Γ : Type} [Fintype Γ] [DecidableEq Γ] (rotulo : Rotulo) (memoria : Memoria Γ)
    (entrada consulta reserva cursor candidato : List (Simbolo Γ))
    (saida : List Bool := []) (indice : List (Simbolo Γ) := []) : (maquina Γ).Cfg :=
  ⟨some rotulo, memoria, pilhas entrada consulta reserva cursor candidato saida indice⟩

private theorem update_mesma {K : Type} [DecidableEq K] {A : K → Type}
    (S : ∀ k, A k) (k : K) : Function.update S k (S k) = S := by
  funext j
  by_cases h : j = k
  · subst j; simp [Function.update]
  · simp [Function.update, h]

private theorem copiaCursor_cons {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (a : Simbolo Γ) (consulta reserva cursor : List (Simbolo Γ)) (memoria : Memoria Γ)
    (entrada candidato : List (Simbolo Γ)) (saida : List Bool) (indice : List (Simbolo Γ)) :
    (flip Option.bind (maquina Γ).step)
      (some (cfg .copiaCursor memoria entrada (a :: consulta) reserva cursor candidato saida indice)) =
    some (cfg .copiaCursor { memoria with esquerda := some a } entrada consulta
      (a :: reserva) (a :: cursor) candidato saida indice) := by
  simp [maquina, programa, cfg, pilhas, Turing.FinTM2.step, Turing.TM2.step,
    Turing.TM2.stepAux, flip]
  congr 2
  funext k
  cases k <;> simp [Function.update, pilhas]

/-- Copiar a consulta consome a pilha original e produz duas cópias invertidas. -/
private theorem copiaCursor_eval {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (consulta reserva cursor : List (Simbolo Γ)) (memoria : Memoria Γ)
    (entrada candidato : List (Simbolo Γ)) (saida : List Bool) (indice : List (Simbolo Γ)) :
    (flip Option.bind (maquina Γ).step)^[consulta.length + 1]
      (some (cfg .copiaCursor memoria entrada consulta reserva cursor candidato saida indice)) =
    some (cfg .carregaCandidato { memoria with esquerda := none } entrada []
      (consulta.reverse ++ reserva) (consulta.reverse ++ cursor) candidato saida indice) := by
  induction consulta generalizing memoria reserva cursor with
  | nil =>
      simp [maquina, programa, cfg, pilhas, Turing.FinTM2.step, Turing.TM2.step,
        Turing.TM2.stepAux, flip]
      congr 2
      funext k
      cases k <;> simp [Function.update, pilhas]
  | cons a consulta ih =>
      rw [show (a :: consulta).length + 1 = (consulta.length + 1) + 1 by simp,
        Function.iterate_succ_apply, copiaCursor_cons]
      simpa [List.reverse_cons, List.append_assoc] using
        ih (a :: reserva) (a :: cursor) { memoria with esquerda := some a }

private theorem restauraConsulta_cons {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (a : Simbolo Γ) (reserva consulta : List (Simbolo Γ)) (memoria : Memoria Γ)
    (entrada cursor candidato : List (Simbolo Γ)) (saida : List Bool) (indice : List (Simbolo Γ)) :
    (flip Option.bind (maquina Γ).step)
      (some (cfg .restauraConsulta memoria entrada consulta (a :: reserva) cursor candidato saida indice)) =
    some (cfg .restauraConsulta { memoria with esquerda := some a } entrada
      (a :: consulta) reserva cursor candidato saida indice) := by
  simp [maquina, programa, cfg, pilhas, Turing.FinTM2.step, Turing.TM2.step,
    Turing.TM2.stepAux, flip]
  congr 2
  funext k
  cases k <;> simp [Function.update, pilhas]

/-- A reserva devolve a consulta à sua orientação original, sem perdê-la. -/
private theorem restauraConsulta_eval {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (reserva consulta : List (Simbolo Γ)) (memoria : Memoria Γ)
    (entrada cursor candidato : List (Simbolo Γ)) (saida : List Bool) (indice : List (Simbolo Γ)) :
    (flip Option.bind (maquina Γ).step)^[reserva.length + 1]
      (some (cfg .restauraConsulta memoria entrada consulta reserva cursor candidato saida indice)) =
    some (cfg .incrementa { memoria with esquerda := none } entrada
      (reserva.reverse ++ consulta) [] cursor candidato saida indice) := by
  induction reserva generalizing memoria consulta with
  | nil =>
      simp [maquina, programa, cfg, pilhas, Turing.FinTM2.step, Turing.TM2.step,
        Turing.TM2.stepAux, flip]
      congr 2
      funext k
      cases k <;> simp [Function.update, pilhas]
  | cons a reserva ih =>
      rw [show (a :: reserva).length + 1 = (reserva.length + 1) + 1 by simp,
        Function.iterate_succ_apply, restauraConsulta_cons]
      simpa [List.reverse_cons, List.append_assoc] using
        ih (a :: consulta) { memoria with esquerda := some a }

/-- Payload de um registro, antes do terminador. -/
def codigoLinha {Γ : Type} (linha : List Γ) : List (Simbolo Γ) := linha.map .dado

private theorem carregaCandidato_cons {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (a : Γ) (linha : List Γ) (resto consulta reserva cursor candidato : List (Simbolo Γ))
    (memoria : Memoria Γ) (saida : List Bool) (indice : List (Simbolo Γ)) :
    (flip Option.bind (maquina Γ).step)
      (some (cfg .carregaCandidato memoria (.dado a :: (codigoLinha linha ++ .fimRegistro :: resto))
        consulta reserva cursor candidato saida indice)) =
    some (cfg .carregaCandidato { memoria with esquerda := some (.dado a) }
      (codigoLinha linha ++ .fimRegistro :: resto) consulta reserva cursor
      (.dado a :: candidato) saida indice) := by
  simp [maquina, programa, cfg, pilhas, Turing.FinTM2.step, Turing.TM2.step,
    Turing.TM2.stepAux, flip]
  congr 2
  funext k
  cases k <;> simp [Function.update, pilhas]

/-- Carregar um registro conserva o resto da tabela e inverte apenas o registro. -/
private theorem carregaCandidato_eval {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (linha : List Γ) (resto consulta reserva cursor candidato : List (Simbolo Γ))
    (memoria : Memoria Γ) (saida : List Bool) (indice : List (Simbolo Γ)) :
    (flip Option.bind (maquina Γ).step)^[linha.length + 1]
      (some (cfg .carregaCandidato memoria (codigoLinha linha ++ .fimRegistro :: resto)
        consulta reserva cursor candidato saida indice)) =
    some (cfg .comparaCursor { memoria with esquerda := some .fimRegistro } resto
      consulta reserva cursor ((codigoLinha linha).reverse ++ candidato) saida indice) := by
  induction linha generalizing memoria candidato with
  | nil =>
      simp [maquina, programa, cfg, pilhas, codigoLinha, Turing.FinTM2.step,
        Turing.TM2.step, Turing.TM2.stepAux, flip]
      congr 2
      funext k
      cases k <;> simp [Function.update, pilhas]
  | cons a linha ih =>
      rw [show (a :: linha).length + 1 = (linha.length + 1) + 1 by simp,
        Function.iterate_succ_apply]
      change (flip Option.bind (maquina Γ).step)^[linha.length + 1]
        ((flip Option.bind (maquina Γ).step) (some (cfg .carregaCandidato memoria
          (.dado a :: (codigoLinha linha ++ .fimRegistro :: resto)) consulta reserva
          cursor candidato saida indice))) = _
      rw [carregaCandidato_cons]
      simpa [codigoLinha, List.reverse_cons, List.append_assoc] using
        ih (.dado a :: candidato) { memoria with esquerda := some (.dado a) }

private theorem comparaCursor_cons {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (a : Simbolo Γ) (xs ys : List (Simbolo Γ)) (memoria : Memoria Γ)
    (entrada consulta reserva : List (Simbolo Γ)) (saida : List Bool) (indice : List (Simbolo Γ)) :
    (flip Option.bind (maquina Γ).step)
      (some (cfg .comparaCursor memoria entrada consulta reserva (a :: xs) ys saida indice)) =
    some (cfg .comparaCandidato { memoria with esquerda := some a } entrada consulta
      reserva xs ys saida indice) := by
  simp [maquina, programa, cfg, pilhas, Turing.FinTM2.step, Turing.TM2.step,
    Turing.TM2.stepAux, flip]
  congr 2
  funext k
  cases k <;> simp [Function.update, pilhas]

private theorem comparaCandidato_cons_igual {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (a : Simbolo Γ) (xs ys : List (Simbolo Γ)) (memoria : Memoria Γ)
    (entrada consulta reserva : List (Simbolo Γ)) (saida : List Bool) (indice : List (Simbolo Γ)) :
    (flip Option.bind (maquina Γ).step)
      (some (cfg .comparaCandidato { memoria with esquerda := some a } entrada consulta
        reserva xs (a :: ys) saida indice)) =
    some (cfg .comparaCursor { memoria with esquerda := some a, direita := some a }
      entrada consulta reserva xs ys saida indice) := by
  simp [maquina, programa, cfg, pilhas, Turing.FinTM2.step, Turing.TM2.step,
    Turing.TM2.stepAux, flip]
  congr 2
  funext k
  cases k <;> simp [Function.update, pilhas]

/-- A comparação de duas sequências idênticas alcança a fase de presença. -/
private theorem compara_iguais_eval {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (xs : List (Simbolo Γ)) (memoria : Memoria Γ)
    (entrada consulta reserva : List (Simbolo Γ)) (saida : List Bool) (indice : List (Simbolo Γ)) :
    (flip Option.bind (maquina Γ).step)^[2 * xs.length + 2]
      (some (cfg .comparaCursor memoria entrada consulta reserva xs xs saida indice)) =
    some (cfg .limpaEntradaEncontrado ⟨none, none⟩ entrada consulta reserva [] [] saida indice) := by
  induction xs generalizing memoria with
  | nil =>
      simp [maquina, programa, cfg, pilhas, Turing.FinTM2.step, Turing.TM2.step,
        Turing.TM2.stepAux, flip, Option.bind]
      congr 2
      funext k
      cases k <;> simp [Function.update, pilhas]
  | cons a xs ih =>
      rw [show 2 * (a :: xs).length + 2 = (2 * xs.length + 2) + 1 + 1 by simp; omega,
        Function.iterate_succ_apply, Function.iterate_succ_apply,
        comparaCursor_cons, comparaCandidato_cons_igual]
      exact ih { memoria with esquerda := some a, direita := some a }

private theorem comparaCursor_nil {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (ys : List (Simbolo Γ)) (memoria : Memoria Γ)
    (entrada consulta reserva : List (Simbolo Γ)) (saida : List Bool) (indice : List (Simbolo Γ)) :
    (flip Option.bind (maquina Γ).step)
      (some (cfg .comparaCursor memoria entrada consulta reserva [] ys saida indice)) =
    some (cfg .comparaCandidato { memoria with esquerda := none } entrada consulta
      reserva [] ys saida indice) := by
  simp [maquina, programa, cfg, pilhas, Turing.FinTM2.step, Turing.TM2.step,
    Turing.TM2.stepAux, flip]
  congr 2
  funext k
  cases k <;> simp [Function.update, pilhas]

private theorem comparaCandidato_nil_divergente {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (a : Simbolo Γ) (xs : List (Simbolo Γ)) (memoria : Memoria Γ)
    (entrada consulta reserva : List (Simbolo Γ)) (saida : List Bool) (indice : List (Simbolo Γ)) :
    (flip Option.bind (maquina Γ).step)
      (some (cfg .comparaCandidato { memoria with esquerda := some a } entrada consulta
        reserva xs [] saida indice)) =
    some (cfg .limpaCursor { memoria with esquerda := some a, direita := none }
      entrada consulta reserva xs [] saida indice) := by
  simp [maquina, programa, cfg, pilhas, Turing.FinTM2.step, Turing.TM2.step,
    Turing.TM2.stepAux, flip]
  congr 2
  funext k
  cases k <;> simp [Function.update, pilhas]

private theorem comparaCandidato_cons_divergente {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (a b : Simbolo Γ) (xs ys : List (Simbolo Γ)) (memoria : Memoria Γ) (hab : a ≠ b)
    (entrada consulta reserva : List (Simbolo Γ)) (saida : List Bool) (indice : List (Simbolo Γ)) :
    (flip Option.bind (maquina Γ).step)
      (some (cfg .comparaCandidato { memoria with esquerda := some a } entrada consulta
        reserva xs (b :: ys) saida indice)) =
    some (cfg .limpaCursor { memoria with esquerda := some a, direita := some b }
      entrada consulta reserva xs ys saida indice) := by
  simp [maquina, programa, cfg, pilhas, Turing.FinTM2.step, Turing.TM2.step,
    Turing.TM2.stepAux, flip, hab]
  congr 2
  funext k
  cases k <;> simp [Function.update, pilhas]

/-- Se as sequências diferem, a comparação alcança a limpeza na primeira diferença. -/
private theorem compara_diferentes_eval {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (xs ys : List (Simbolo Γ)) (memoria : Memoria Γ)
    (entrada consulta reserva : List (Simbolo Γ)) (saida : List Bool) (indice : List (Simbolo Γ))
    (hdif : xs ≠ ys) :
    ∃ n xr yr m,
      (flip Option.bind (maquina Γ).step)^[n]
        (some (cfg .comparaCursor memoria entrada consulta reserva xs ys saida indice)) =
      some (cfg .limpaCursor m entrada consulta reserva xr yr saida indice) ∧
      n ≤ 2 * Nat.min xs.length ys.length + 2 ∧
      xr.length ≤ xs.length ∧ yr.length ≤ ys.length := by
  induction xs generalizing ys memoria with
  | nil =>
      cases ys with
      | nil => exact (hdif rfl).elim
      | cons b ys =>
          refine ⟨2, [], ys, ⟨none, some b⟩, ?_, by simp, by simp, by simp⟩
          rw [show 2 = 1 + 1 by omega, Function.iterate_succ_apply,
            comparaCursor_nil, Function.iterate_succ_apply]
          simp [maquina, programa, cfg, pilhas, Turing.FinTM2.step, Turing.TM2.step,
            Turing.TM2.stepAux, flip, Option.bind]
          congr 2
          funext k
          cases k <;> simp [Function.update, pilhas]
  | cons a xs ih =>
      cases ys with
      | nil =>
          refine ⟨2, xs, [], ⟨some a, none⟩, ?_, by simp, by simp, by simp⟩
          rw [show 2 = 1 + 1 by omega, Function.iterate_succ_apply,
            comparaCursor_cons, Function.iterate_succ_apply,
            comparaCandidato_nil_divergente]
          rfl
      | cons b ys =>
          by_cases hab : a = b
          · subst b
            have htail : xs ≠ ys := fun h => hdif (congrArg (List.cons a) h)
            obtain ⟨n, xr, yr, m, hrun, hb, hxr, hyr⟩ :=
              ih (ys := ys) (memoria := { memoria with esquerda := some a, direita := some a }) htail
            refine ⟨n + 2, xr, yr, m, ?_, ?_, ?_, ?_⟩
            · rw [show n + 2 = n + 1 + 1 by omega, Function.iterate_succ_apply,
                Function.iterate_succ_apply, comparaCursor_cons, comparaCandidato_cons_igual]
              exact hrun
            · simp only [List.length_cons]
              change n + 2 ≤ 2 * Nat.min (Nat.succ xs.length) (Nat.succ ys.length) + 2
              have hmin : Nat.min (Nat.succ xs.length) (Nat.succ ys.length) =
                  Nat.succ (Nat.min xs.length ys.length) := Nat.succ_min_succ _ _
              rw [hmin]
              omega
            · simp only [List.length_cons]
              omega
            · simp only [List.length_cons]
              omega
          · refine ⟨2, xs, ys, ⟨some a, some b⟩, ?_, by simp, by simp, by simp⟩
            rw [show 2 = 1 + 1 by omega, Function.iterate_succ_apply,
              comparaCursor_cons, Function.iterate_succ_apply,
              comparaCandidato_cons_divergente _ _ _ _ _ hab]
            rfl

private theorem limpaCursor_cons {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (a : Simbolo Γ) (xs ys : List (Simbolo Γ)) (memoria : Memoria Γ)
    (entrada consulta reserva : List (Simbolo Γ)) (saida : List Bool) (indice : List (Simbolo Γ)) :
    (flip Option.bind (maquina Γ).step)
      (some (cfg .limpaCursor memoria entrada consulta reserva (a :: xs) ys saida indice)) =
    some (cfg .limpaCursor { memoria with esquerda := some a } entrada consulta
      reserva xs ys saida indice) := by
  simp [maquina, programa, cfg, pilhas, Turing.FinTM2.step, Turing.TM2.step,
    Turing.TM2.stepAux, flip]
  congr 2
  funext k
  cases k <;> simp [Function.update, pilhas]

private theorem limpaCursor_eval {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (xs ys : List (Simbolo Γ)) (memoria : Memoria Γ)
    (entrada consulta reserva : List (Simbolo Γ)) (saida : List Bool) (indice : List (Simbolo Γ)) :
    (flip Option.bind (maquina Γ).step)^[xs.length + 1]
      (some (cfg .limpaCursor memoria entrada consulta reserva xs ys saida indice)) =
    some (cfg .limpaCandidato { memoria with esquerda := none } entrada consulta
      reserva [] ys saida indice) := by
  induction xs generalizing memoria with
  | nil =>
      simp [maquina, programa, cfg, pilhas, Turing.FinTM2.step, Turing.TM2.step,
        Turing.TM2.stepAux, flip]
      congr 2
      funext k
      cases k <;> simp [Function.update, pilhas]
  | cons a xs ih =>
      rw [show (a :: xs).length + 1 = (xs.length + 1) + 1 by simp,
        Function.iterate_succ_apply, limpaCursor_cons]
      exact ih { memoria with esquerda := some a }

private theorem limpaCandidato_cons {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (b : Simbolo Γ) (xs ys : List (Simbolo Γ)) (memoria : Memoria Γ)
    (entrada consulta reserva : List (Simbolo Γ)) (saida : List Bool) (indice : List (Simbolo Γ)) :
    (flip Option.bind (maquina Γ).step)
      (some (cfg .limpaCandidato memoria entrada consulta reserva xs (b :: ys) saida indice)) =
    some (cfg .limpaCandidato { memoria with direita := some b } entrada consulta
      reserva xs ys saida indice) := by
  simp [maquina, programa, cfg, pilhas, Turing.FinTM2.step, Turing.TM2.step,
    Turing.TM2.stepAux, flip]
  congr 2
  funext k
  cases k <;> simp [Function.update, pilhas]

private theorem limpaCandidato_eval {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (xs ys : List (Simbolo Γ)) (memoria : Memoria Γ)
    (entrada consulta reserva : List (Simbolo Γ)) (saida : List Bool) (indice : List (Simbolo Γ)) :
    (flip Option.bind (maquina Γ).step)^[ys.length + 1]
      (some (cfg .limpaCandidato memoria entrada consulta reserva xs ys saida indice)) =
    some (cfg .restauraConsulta { memoria with direita := none } entrada consulta
      reserva xs [] saida indice) := by
  induction ys generalizing memoria with
  | nil =>
      simp [maquina, programa, cfg, pilhas, Turing.FinTM2.step, Turing.TM2.step,
        Turing.TM2.stepAux, flip]
      congr 2
      funext k
      cases k <;> simp [Function.update, pilhas]
  | cons b ys ih =>
      rw [show (b :: ys).length + 1 = (ys.length + 1) + 1 by simp,
        Function.iterate_succ_apply, limpaCandidato_cons]
      exact ih { memoria with direita := some b }

/-- O incremento acrescenta uma única marca unária e devolve a máquina à próxima linha. -/
private theorem incrementa_eval {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (memoria : Memoria Γ) (entrada consulta reserva cursor candidato : List (Simbolo Γ))
    (saida : List Bool) (indice : List (Simbolo Γ)) :
    (flip Option.bind (maquina Γ).step)
      (some (cfg .incrementa memoria entrada consulta reserva cursor candidato saida indice)) =
    some (cfg .novaLinha memoria entrada consulta reserva cursor candidato saida
      (.fimRegistro :: indice)) := by
  simp [maquina, programa, cfg, pilhas, Turing.FinTM2.step, Turing.TM2.step,
    Turing.TM2.stepAux, flip]
  congr 2
  funext k
  cases k <;> simp [Function.update, pilhas]

private theorem umaIteracao {α : Type} (F : Option α → Option α) {x y : Option α}
    (h : F x = y) : F^[1] x = y := by simpa using h

private theorem compor {α : Type} (F : Option α → Option α) {n m : ℕ} {x y z : Option α}
    (hxy : F^[n] x = y) (hyz : F^[m] y = z) : F^[m + n] x = z := by
  rw [Function.iterate_add_apply, hxy, hyz]

/-- O payload preserva a igualdade dos registros originais. -/
theorem codigoLinha_injective {Γ : Type} : Function.Injective (@codigoLinha Γ) := by
  intro xs ys h
  induction xs generalizing ys with
  | nil => cases ys <;> simp [codigoLinha] at h ⊢
  | cons a xs ih =>
      cases ys with
      | nil => simp [codigoLinha] at h
      | cons b ys =>
          simp only [codigoLinha, List.map_cons, List.cons.injEq, Simbolo.dado.injEq] at h
          have hab : a = b := h.1
          have htail : xs = ys := ih h.2
          subst b
          subst ys
          rfl

private theorem novaLinha_nao_vazia {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (entrada consulta reserva cursor candidato : List (Simbolo Γ)) (memoria : Memoria Γ)
    (saida : List Bool) (indice : List (Simbolo Γ)) (h : entrada ≠ []) :
    (flip Option.bind (maquina Γ).step)
      (some (cfg .novaLinha memoria entrada consulta reserva cursor candidato saida indice)) =
    some (cfg .copiaCursor { memoria with esquerda := entrada.head? } entrada consulta
      reserva cursor candidato saida indice) := by
  cases entrada with
  | nil => exact (h rfl).elim
  | cons a resto =>
      simp [maquina, programa, cfg, pilhas, Turing.FinTM2.step, Turing.TM2.step,
        Turing.TM2.stepAux, flip]
      rfl

/-- Uma linha diferente é consumida e a máquina volta à próxima linha com o índice acrescido. -/
private theorem tentativa_diferente_eval {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (q linha : List Γ) (hdif : q ≠ linha) (resto : List (Simbolo Γ)) (memoria : Memoria Γ)
    (saida : List Bool) (indice : List (Simbolo Γ)) :
    ∃ n,
      (flip Option.bind (maquina Γ).step)^[n]
        (some (cfg .novaLinha memoria (codigoLinha linha ++ .fimRegistro :: resto)
          (codigoLinha q) [] [] [] saida indice)) =
      some (cfg .novaLinha ⟨none, none⟩ resto (codigoLinha q) [] [] [] saida
        (.fimRegistro :: indice)) ∧
      n ≤ 3 * q.length + 4 * linha.length + 9 := by
  have hcode : codigoLinha q ≠ codigoLinha linha := fun h => hdif (codigoLinha_injective h)
  have hrev : (codigoLinha q).reverse ≠ (codigoLinha linha).reverse := by
    intro h
    apply hcode
    have hr := congrArg List.reverse h
    simpa using hr
  have hne : codigoLinha linha ++ .fimRegistro :: resto ≠ [] := by simp
  have h0 := novaLinha_nao_vazia
    (entrada := codigoLinha linha ++ .fimRegistro :: resto) (consulta := codigoLinha q)
    (reserva := []) (cursor := []) (candidato := []) (memoria := memoria)
    (saida := saida) (indice := indice) hne
  have h1 := copiaCursor_eval (consulta := codigoLinha q) (reserva := []) (cursor := [])
    (memoria := { memoria with esquerda := (codigoLinha linha ++ .fimRegistro :: resto).head? })
    (entrada := codigoLinha linha ++ .fimRegistro :: resto) (candidato := [])
    (saida := saida) (indice := indice)
  have h2 := carregaCandidato_eval (linha := linha) (resto := resto) (consulta := [])
    (reserva := (codigoLinha q).reverse) (cursor := (codigoLinha q).reverse) (candidato := [])
    (memoria := { memoria with esquerda := none }) (saida := saida) (indice := indice)
  obtain ⟨n, xr, yr, m, h3, hb, hxr, hyr⟩ := compara_diferentes_eval
    (xs := (codigoLinha q).reverse) (ys := (codigoLinha linha).reverse)
    (memoria := { memoria with esquerda := some .fimRegistro }) (entrada := resto)
    (consulta := []) (reserva := (codigoLinha q).reverse) (saida := saida) (indice := indice) hrev
  have h4 := limpaCursor_eval (xs := xr) (ys := yr) (memoria := m) (entrada := resto)
    (consulta := []) (reserva := (codigoLinha q).reverse) (saida := saida) (indice := indice)
  have h5 := limpaCandidato_eval (xs := []) (ys := yr)
    (memoria := { m with esquerda := none }) (entrada := resto) (consulta := [])
    (reserva := (codigoLinha q).reverse) (saida := saida) (indice := indice)
  have h6 := restauraConsulta_eval (reserva := (codigoLinha q).reverse) (consulta := [])
    (memoria := ⟨none, none⟩) (entrada := resto) (cursor := []) (candidato := [])
    (saida := saida) (indice := indice)
  have h7 := incrementa_eval (memoria := ⟨none, none⟩) (entrada := resto)
    (consulta := (codigoLinha q).reverse.reverse ++ []) (reserva := []) (cursor := [])
    (candidato := []) (saida := saida) (indice := indice)
  have h1c := h1
  simp only [List.append_nil] at h1c
  have h2c := h2
  simp only [List.append_nil] at h2c
  have h01 := compor (flip Option.bind (maquina Γ).step)
    (umaIteracao (flip Option.bind (maquina Γ).step) h0) h1c
  have h02 := compor (flip Option.bind (maquina Γ).step) h01 h2c
  have h03 := compor (flip Option.bind (maquina Γ).step) h02 h3
  have h04 := compor (flip Option.bind (maquina Γ).step) h03 h4
  have h05 := compor (flip Option.bind (maquina Γ).step) h04 h5
  have h06 := compor (flip Option.bind (maquina Γ).step) h05 h6
  have h07 := compor (flip Option.bind (maquina Γ).step) h06
    (umaIteracao (flip Option.bind (maquina Γ).step) h7)
  refine ⟨1 + ((codigoLinha q).reverse.length + 1 +
    (yr.length + 1 + (xr.length + 1 +
      (n + (linha.length + 1 + ((codigoLinha q).length + 1 + 1)))))), ?_, ?_⟩
  · simpa using h07
  · simp only [List.length_reverse, codigoLinha, List.length_map] at hb hxr hyr
    simp only [List.length_reverse, codigoLinha, List.length_map]
    have hbq : n ≤ 2 * q.length + 2 := le_trans hb
      (Nat.add_le_add_right (Nat.mul_le_mul_left 2 (Nat.min_le_left _ _)) 2)
    have hbl : n ≤ 2 * linha.length + 2 := le_trans hb
      (Nat.add_le_add_right (Nat.mul_le_mul_left 2 (Nat.min_le_right _ _)) 2)
    omega

private theorem limpaEntradaEncontrado_eval {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (entrada reserva : List (Simbolo Γ)) (memoria : Memoria Γ)
    (saida : List Bool) (indice : List (Simbolo Γ)) :
    (flip Option.bind (maquina Γ).step)^[entrada.length + 1]
      (some (cfg .limpaEntradaEncontrado memoria entrada [] reserva [] [] saida indice)) =
    some (cfg .limpaReservaEncontrado { memoria with esquerda := none } [] [] reserva [] [] saida indice) := by
  induction entrada generalizing memoria with
  | nil =>
      simp [maquina, programa, cfg, pilhas, Turing.FinTM2.step, Turing.TM2.step,
        Turing.TM2.stepAux, flip]
      congr 2
      funext k
      cases k <;> simp [Function.update, pilhas]
  | cons a entrada ih =>
      rw [show (a :: entrada).length + 1 = (entrada.length + 1) + 1 by simp,
        Function.iterate_succ_apply]
      have hp : (flip Option.bind (maquina Γ).step)
          (some (cfg .limpaEntradaEncontrado memoria (a :: entrada) [] reserva [] [] saida indice)) =
        some (cfg .limpaEntradaEncontrado { memoria with esquerda := some a } entrada [] reserva [] [] saida indice) := by
        simp [maquina, programa, cfg, pilhas, Turing.FinTM2.step, Turing.TM2.step,
          Turing.TM2.stepAux, flip]
        congr 2
        funext k
        cases k <;> simp [Function.update, pilhas]
      rw [hp]
      exact ih { memoria with esquerda := some a }

private theorem limpaReservaEncontrado_eval {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (reserva : List (Simbolo Γ)) (memoria : Memoria Γ) (saida : List Bool) (indice : List (Simbolo Γ)) :
    (flip Option.bind (maquina Γ).step)^[reserva.length + 1]
      (some (cfg .limpaReservaEncontrado memoria [] [] reserva [] [] saida indice)) =
    some (cfg .emiteIndice { memoria with esquerda := none } [] [] [] [] [] saida indice) := by
  induction reserva generalizing memoria with
  | nil =>
      simp [maquina, programa, cfg, pilhas, Turing.FinTM2.step, Turing.TM2.step,
        Turing.TM2.stepAux, flip]
      congr 2
      funext k
      cases k <;> simp [Function.update, pilhas]
  | cons a reserva ih =>
      rw [show (a :: reserva).length + 1 = (reserva.length + 1) + 1 by simp,
        Function.iterate_succ_apply]
      have hp : (flip Option.bind (maquina Γ).step)
          (some (cfg .limpaReservaEncontrado memoria [] [] (a :: reserva) [] [] saida indice)) =
        some (cfg .limpaReservaEncontrado { memoria with esquerda := some a } [] [] reserva [] [] saida indice) := by
        simp [maquina, programa, cfg, pilhas, Turing.FinTM2.step, Turing.TM2.step,
          Turing.TM2.stepAux, flip]
        congr 2
        funext k
        cases k <;> simp [Function.update, pilhas]
      rw [hp]
      exact ih { memoria with esquerda := some a }

private theorem emiteIndice_eval {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (indice : List (Simbolo Γ)) (memoria : Memoria Γ) (saida : List Bool) :
    (flip Option.bind (maquina Γ).step)^[indice.length + 1]
      (some (cfg .emiteIndice memoria [] [] [] [] [] saida indice)) =
    some (cfg .emitePresente { memoria with esquerda := none } [] [] [] [] []
      (List.replicate indice.length false ++ saida) []) := by
  induction indice generalizing memoria saida with
  | nil =>
      simp [maquina, programa, cfg, pilhas, Turing.FinTM2.step, Turing.TM2.step,
        Turing.TM2.stepAux, flip]
      congr 2
      funext k
      cases k <;> simp [Function.update, pilhas]
  | cons a indice ih =>
      rw [show (a :: indice).length + 1 = (indice.length + 1) + 1 by simp,
        Function.iterate_succ_apply]
      have hp : (flip Option.bind (maquina Γ).step)
          (some (cfg .emiteIndice memoria [] [] [] [] [] saida (a :: indice))) =
        some (cfg .emiteIndice { memoria with esquerda := some a } [] [] [] [] []
          (false :: saida) indice) := by
        simp [maquina, programa, cfg, pilhas, Turing.FinTM2.step, Turing.TM2.step,
          Turing.TM2.stepAux, flip]
        congr 2
        funext k
        cases k <;> simp [Function.update, pilhas]
      rw [hp]
      simpa [List.replicate_add, List.append_assoc] using
        ih { memoria with esquerda := some a } (false :: saida)

private theorem emitePresente_eval {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (indice : List (Simbolo Γ)) (memoria : Memoria Γ) (saida : List Bool) :
    (flip Option.bind (maquina Γ).step)
      (some (cfg .emitePresente memoria [] [] [] [] []
        (List.replicate indice.length false ++ saida) [])) =
    some (cfg .fim memoria [] [] [] [] []
      (true :: (List.replicate indice.length false ++ saida)) []) := by
  simp [maquina, programa, cfg, pilhas, Turing.FinTM2.step, Turing.TM2.step,
    Turing.TM2.stepAux, flip]
  congr 2
  funext k
  cases k <;> simp [Function.update, pilhas]

private theorem fim_eval {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (memoria : Memoria Γ) (saida : List Bool) :
    (flip Option.bind (maquina Γ).step) (some (cfg .fim memoria [] [] [] [] [] saida [])) =
    some (Turing.haltList (maquina Γ) saida) := by
  simp [maquina, programa, cfg, Turing.FinTM2.step, Turing.TM2.step,
    Turing.TM2.stepAux, Turing.haltList, flip]
  congr 2
  funext k
  cases k <;> simp [pilhas]

/-- Presença: limpa tudo e produz `true` seguido de um zero por marca do índice. -/
private theorem finalizaPresente_eval {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (resto reserva indice : List (Simbolo Γ)) :
    (flip Option.bind (maquina Γ).step)^[resto.length + reserva.length + indice.length + 5]
      (some (cfg .limpaEntradaEncontrado ⟨none, none⟩ resto [] reserva [] [] [] indice)) =
    some (Turing.haltList (maquina Γ) (true :: List.replicate indice.length false)) := by
  have h1 := limpaEntradaEncontrado_eval (entrada := resto) (reserva := reserva)
    (memoria := ⟨none, none⟩) (saida := []) (indice := indice)
  have h2 := limpaReservaEncontrado_eval (reserva := reserva)
    (memoria := ⟨none, none⟩) (saida := []) (indice := indice)
  have h3 := emiteIndice_eval (indice := indice) (memoria := ⟨none, none⟩) (saida := [])
  have h4 := emitePresente_eval (indice := indice) (memoria := ⟨none, none⟩) (saida := [])
  have h5 := fim_eval (Γ := Γ) (memoria := ⟨none, none⟩)
    (saida := true :: (List.replicate indice.length false ++ []))
  have h12 := compor (flip Option.bind (maquina Γ).step) h1 h2
  have h13 := compor (flip Option.bind (maquina Γ).step) h12 h3
  have h14 := compor (flip Option.bind (maquina Γ).step) h13
    (umaIteracao (flip Option.bind (maquina Γ).step) h4)
  have h15 := compor (flip Option.bind (maquina Γ).step) h14
    (umaIteracao (flip Option.bind (maquina Γ).step) h5)
  have htempo : 1 + (1 + (indice.length + 1 +
      ((reserva.length + 1) + (resto.length + 1)))) =
      resto.length + reserva.length + indice.length + 5 := by omega
  rw [← htempo]
  simpa using h15

private theorem novaLinha_vazia {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (consulta : List (Simbolo Γ)) (memoria : Memoria Γ) (indice : List (Simbolo Γ)) :
    (flip Option.bind (maquina Γ).step)
      (some (cfg .novaLinha memoria [] consulta [] [] [] [] indice)) =
    some (cfg .limpaConsultaAusente { memoria with esquerda := none } [] consulta [] [] [] [] indice) := by
  simp [maquina, programa, cfg, pilhas, Turing.FinTM2.step, Turing.TM2.step,
    Turing.TM2.stepAux, flip]
  rfl

private theorem limpaConsultaAusente_eval {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (consulta : List (Simbolo Γ)) (memoria : Memoria Γ) (indice : List (Simbolo Γ)) :
    (flip Option.bind (maquina Γ).step)^[consulta.length + 1]
      (some (cfg .limpaConsultaAusente memoria [] consulta [] [] [] [] indice)) =
    some (cfg .limpaIndiceAusente { memoria with esquerda := none } [] [] [] [] [] [] indice) := by
  induction consulta generalizing memoria with
  | nil =>
      simp [maquina, programa, cfg, pilhas, Turing.FinTM2.step, Turing.TM2.step,
        Turing.TM2.stepAux, flip]
      congr 2
      funext k
      cases k <;> simp [Function.update, pilhas]
  | cons a consulta ih =>
      rw [show (a :: consulta).length + 1 = (consulta.length + 1) + 1 by simp,
        Function.iterate_succ_apply]
      have hp : (flip Option.bind (maquina Γ).step)
          (some (cfg .limpaConsultaAusente memoria [] (a :: consulta) [] [] [] [] indice)) =
        some (cfg .limpaConsultaAusente { memoria with esquerda := some a } [] consulta [] [] [] [] indice) := by
        simp [maquina, programa, cfg, pilhas, Turing.FinTM2.step, Turing.TM2.step,
          Turing.TM2.stepAux, flip]
        congr 2
        funext k
        cases k <;> simp [Function.update, pilhas]
      rw [hp]
      exact ih { memoria with esquerda := some a }

private theorem limpaIndiceAusente_eval {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (indice : List (Simbolo Γ)) (memoria : Memoria Γ) :
    (flip Option.bind (maquina Γ).step)^[indice.length + 1]
      (some (cfg .limpaIndiceAusente memoria [] [] [] [] [] [] indice)) =
    some (cfg .respondeAusente { memoria with esquerda := none } [] [] [] [] [] [] []) := by
  induction indice generalizing memoria with
  | nil =>
      simp [maquina, programa, cfg, pilhas, Turing.FinTM2.step, Turing.TM2.step,
        Turing.TM2.stepAux, flip]
      congr 2
      funext k
      cases k <;> simp [Function.update, pilhas]
  | cons a indice ih =>
      rw [show (a :: indice).length + 1 = (indice.length + 1) + 1 by simp,
        Function.iterate_succ_apply]
      have hp : (flip Option.bind (maquina Γ).step)
          (some (cfg .limpaIndiceAusente memoria [] [] [] [] [] [] (a :: indice))) =
        some (cfg .limpaIndiceAusente { memoria with esquerda := some a } [] [] [] [] [] [] indice) := by
        simp [maquina, programa, cfg, pilhas, Turing.FinTM2.step, Turing.TM2.step,
          Turing.TM2.stepAux, flip]
        congr 2
        funext k
        cases k <;> simp [Function.update, pilhas]
      rw [hp]
      exact ih { memoria with esquerda := some a }

private theorem respondeAusente_eval {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (memoria : Memoria Γ) :
    (flip Option.bind (maquina Γ).step)
      (some (cfg .respondeAusente memoria [] [] [] [] [] [] [])) =
    some (cfg .fim memoria [] [] [] [] [] [false] []) := by
  simp [maquina, programa, cfg, pilhas, Turing.FinTM2.step, Turing.TM2.step,
    Turing.TM2.stepAux, flip]
  congr 2
  funext k
  cases k <;> simp [Function.update, pilhas]

/-- Ausência: a tabela vazia termina em `[false]`, sem reter consulta ou índice. -/
private theorem finalizaAusente_eval {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (consulta indice : List (Simbolo Γ)) (memoria : Memoria Γ) :
    (flip Option.bind (maquina Γ).step)^[consulta.length + indice.length + 5]
      (some (cfg .novaLinha memoria [] consulta [] [] [] [] indice)) =
    some (Turing.haltList (maquina Γ) [false]) := by
  have h0 := novaLinha_vazia (consulta := consulta) (memoria := memoria) (indice := indice)
  have h1 := limpaConsultaAusente_eval (consulta := consulta)
    (memoria := { memoria with esquerda := none }) (indice := indice)
  have h2 := limpaIndiceAusente_eval (indice := indice) (memoria := ⟨none, memoria.direita⟩)
  have h3 := respondeAusente_eval (Γ := Γ) (memoria := ⟨none, memoria.direita⟩)
  have h4 := fim_eval (Γ := Γ) (memoria := ⟨none, memoria.direita⟩) (saida := [false])
  have h01 := compor (flip Option.bind (maquina Γ).step)
    (umaIteracao (flip Option.bind (maquina Γ).step) h0) h1
  have h02 := compor (flip Option.bind (maquina Γ).step) h01 h2
  have h03 := compor (flip Option.bind (maquina Γ).step) h02
    (umaIteracao (flip Option.bind (maquina Γ).step) h3)
  have h04 := compor (flip Option.bind (maquina Γ).step) h03
    (umaIteracao (flip Option.bind (maquina Γ).step) h4)
  have htempo : 1 + (1 + (indice.length + 1 + ((consulta.length + 1) + 1))) =
      consulta.length + indice.length + 5 := by omega
  rw [← htempo]
  simpa using h04

private theorem compor_com_cota {α : Type} (F : Option α → Option α) {n m b : ℕ}
    {x y z : Option α} (hxy : F^[n] x = y) (hyz : F^[m] y = z) (hb : m + n ≤ b) :
    ∃ k, F^[k] x = z ∧ k ≤ b :=
  ⟨m + n, compor F hxy hyz, hb⟩

/-- Especificação funcional da primeira ocorrência. -/
def primeiroIndice {Γ : Type} [DecidableEq Γ] (q : List Γ) : List (List Γ) → Option ℕ
  | [] => none
  | a :: as => if a = q then some 0 else (primeiroIndice q as).map fun i => i + 1

/-- Registros consecutivos da tabela. -/
def codigoTabela {Γ : Type} (linhas : List (List Γ)) : List (Simbolo Γ) :=
  linhas.flatMap fun linha => codigoLinha linha ++ [.fimRegistro]

/-- Resposta da procura: ausência ou índice em unário após `true`. -/
def codigoResposta : Option ℕ → List Bool
  | none => [false]
  | some i => true :: List.replicate i false

/-- Medida que não cresce quando uma linha divergente é substituída pela cauda e offset+1. -/
def medidaBusca {Γ : Type} (q : List Γ) (offset : ℕ) (linhas : List (List Γ)) : ℕ :=
  q.length + offset + (codigoTabela linhas).length + linhas.length + 1

private theorem map_sucessor_offset (r : Option ℕ) (offset : ℕ) :
    (r.map fun i => i + 1).map (fun i => i + offset) =
      r.map fun i => i + (offset + 1) := by
  cases r <;> simp [Nat.add_comm, Nat.add_left_comm]

/-- A máquina calcula a primeira ocorrência com qualquer offset inicial, em tempo quadrático. -/
private theorem buscaDesde_eval {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (q : List Γ) (linhas : List (List Γ)) (offset : ℕ) (memoria : Memoria Γ) :
    ∃ n,
      (flip Option.bind (maquina Γ).step)^[n]
        (some (cfg .novaLinha memoria (codigoTabela linhas) (codigoLinha q) [] [] [] []
          (List.replicate offset .fimRegistro))) =
      some (Turing.haltList (maquina Γ)
        (codigoResposta ((primeiroIndice q linhas).map fun i => i + offset))) ∧
      n ≤ 100 * (medidaBusca q offset linhas) ^ 2 := by
  induction linhas generalizing offset memoria with
  | nil =>
      refine ⟨q.length + offset + 5, ?_, ?_⟩
      · simpa [codigoTabela, codigoResposta, primeiroIndice, codigoLinha] using
          finalizaAusente_eval (consulta := codigoLinha q)
            (indice := List.replicate offset .fimRegistro) (memoria := memoria)
      · simp [medidaBusca, codigoTabela, codigoLinha]
        nlinarith
  | cons linha linhas ih =>
      by_cases heq : linha = q
      · subst linha
        have hne : codigoLinha q ++ .fimRegistro :: codigoTabela linhas ≠ [] := by simp
        have h0 := novaLinha_nao_vazia
          (entrada := codigoLinha q ++ .fimRegistro :: codigoTabela linhas)
          (consulta := codigoLinha q) (reserva := []) (cursor := []) (candidato := [])
          (memoria := memoria) (saida := [])
          (indice := List.replicate offset .fimRegistro) hne
        have h1 := copiaCursor_eval (consulta := codigoLinha q) (reserva := []) (cursor := [])
          (memoria := { memoria with esquerda :=
            (codigoLinha q ++ .fimRegistro :: codigoTabela linhas).head? })
          (entrada := codigoLinha q ++ .fimRegistro :: codigoTabela linhas)
          (candidato := []) (saida := []) (indice := List.replicate offset .fimRegistro)
        have h2 := carregaCandidato_eval (linha := q) (resto := codigoTabela linhas)
          (consulta := []) (reserva := (codigoLinha q).reverse)
          (cursor := (codigoLinha q).reverse) (candidato := [])
          (memoria := { memoria with esquerda := none }) (saida := [])
          (indice := List.replicate offset .fimRegistro)
        have h3 := compara_iguais_eval (xs := (codigoLinha q).reverse)
          (memoria := { memoria with esquerda := some .fimRegistro })
          (entrada := codigoTabela linhas) (consulta := [])
          (reserva := (codigoLinha q).reverse) (saida := [])
          (indice := List.replicate offset .fimRegistro)
        have h4 := finalizaPresente_eval (resto := codigoTabela linhas)
          (reserva := (codigoLinha q).reverse) (indice := List.replicate offset .fimRegistro)
        have h1c := h1
        simp only [List.append_nil] at h1c
        have h2c := h2
        simp only [List.append_nil] at h2c
        have h01 := compor (flip Option.bind (maquina Γ).step)
          (umaIteracao (flip Option.bind (maquina Γ).step) h0) h1c
        have h02 := compor (flip Option.bind (maquina Γ).step) h01 h2c
        have h03 := compor (flip Option.bind (maquina Γ).step) h02 h3
        have hAll := compor_com_cota (flip Option.bind (maquina Γ).step) h03 h4
          (b := 100 * (medidaBusca q offset (q :: linhas)) ^ 2) (by
            simp [medidaBusca, codigoTabela, codigoLinha]
            set s := (List.map List.length linhas).sum + linhas.length
            let M := q.length + offset + (q.length + (s + 1)) + (linhas.length + 1) + 1
            have hM : 1 ≤ M := by dsimp [M]; omega
            have hN : s + q.length + offset + 5 +
                (2 * q.length + 2 + (q.length + 1 + (q.length + 1 + 1))) ≤ 10 * M := by
              dsimp [M]
              omega
            have hsquare : M ≤ M ^ 2 := by nlinarith
            change s + q.length + offset + 5 +
              (2 * q.length + 2 + (q.length + 1 + (q.length + 1 + 1))) ≤ 100 * M ^ 2
            omega)
        simpa [codigoTabela, primeiroIndice, codigoResposta] using hAll
      · obtain ⟨n1, h1, hb1⟩ := tentativa_diferente_eval q linha (fun h => heq h.symm)
          (resto := codigoTabela linhas) (memoria := memoria) (saida := [])
          (indice := List.replicate offset .fimRegistro)
        obtain ⟨n2, h2, hb2⟩ := ih (offset + 1) ⟨none, none⟩
        simp only [List.replicate_succ] at h2
        have hAll := compor_com_cota (flip Option.bind (maquina Γ).step) h1 h2
          (b := 100 * (medidaBusca q offset (linha :: linhas)) ^ 2) (by
            have hmeq : medidaBusca q offset (linha :: linhas) =
                medidaBusca q (offset + 1) linhas + linha.length + 1 := by
              simp [medidaBusca, codigoTabela, codigoLinha]
              omega
            have hq : q.length ≤ medidaBusca q (offset + 1) linhas := by
              simp [medidaBusca]
              omega
            have hm : 1 ≤ medidaBusca q (offset + 1) linhas := by
              simp [medidaBusca]
            nlinarith)
        rw [← map_sucessor_offset (primeiroIndice q linhas) offset] at hAll
        simpa [codigoTabela, primeiroIndice, heq] using hAll

/-- Entrada completa: consulta invertida, seu fim, separador e registros da tabela. -/
def entradaBusca {Γ : Type} (q : List Γ) (linhas : List (List Γ)) : List (Simbolo Γ) :=
  codigoLinha q.reverse ++ .fimRegistro :: .separador :: codigoTabela linhas

private theorem inicio_cons {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (a : Γ) (q : List Γ) (resto acumulada : List (Simbolo Γ)) (memoria : Memoria Γ) :
    (flip Option.bind (maquina Γ).step)
      (some (cfg .inicio memoria (.dado a :: (codigoLinha q ++ .fimRegistro :: resto))
        acumulada [] [] [] [] [])) =
    some (cfg .inicio { memoria with esquerda := some (.dado a) }
      (codigoLinha q ++ .fimRegistro :: resto) (.dado a :: acumulada) [] [] [] [] []) := by
  simp [maquina, programa, cfg, pilhas, Turing.FinTM2.step, Turing.TM2.step,
    Turing.TM2.stepAux, flip]
  congr 2
  funext k
  cases k <;> simp [Function.update, pilhas]

private theorem inicio_eval {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (q : List Γ) (resto acumulada : List (Simbolo Γ)) (memoria : Memoria Γ) :
    (flip Option.bind (maquina Γ).step)^[q.length + 1]
      (some (cfg .inicio memoria (codigoLinha q ++ .fimRegistro :: resto)
        acumulada [] [] [] [] [])) =
    some (cfg .separador { memoria with esquerda := some .fimRegistro } resto
      ((codigoLinha q).reverse ++ acumulada) [] [] [] [] []) := by
  induction q generalizing memoria acumulada with
  | nil =>
      simp [maquina, programa, cfg, pilhas, codigoLinha, Turing.FinTM2.step,
        Turing.TM2.step, Turing.TM2.stepAux, flip]
      congr 2
      funext k
      cases k <;> simp [Function.update, pilhas]
  | cons a q ih =>
      rw [show (a :: q).length + 1 = (q.length + 1) + 1 by simp,
        Function.iterate_succ_apply]
      simp only [codigoLinha, List.map_cons]
      change (flip Option.bind (maquina Γ).step)^[q.length + 1]
        ((flip Option.bind (maquina Γ).step) (some (cfg .inicio memoria
          (.dado a :: (codigoLinha q ++ .fimRegistro :: resto)) acumulada [] [] []))) = _
      rw [inicio_cons]
      have h := ih (acumulada := .dado a :: acumulada)
        (memoria := { memoria with esquerda := some (.dado a) })
      -- a pilha acumula os símbolos na ordem inversa da leitura
      simpa [codigoLinha, List.reverse_cons, List.append_assoc] using h

private theorem separador_eval {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (tabela consulta : List (Simbolo Γ)) (memoria : Memoria Γ) :
    (flip Option.bind (maquina Γ).step)
      (some (cfg .separador memoria (.separador :: tabela) consulta [] [] [] [] [])) =
    some (cfg .novaLinha { memoria with esquerda := some .separador } tabela
      consulta [] [] [] [] []) := by
  simp [maquina, programa, cfg, pilhas, Turing.FinTM2.step, Turing.TM2.step,
    Turing.TM2.stepAux, flip]
  congr 2
  funext k
  cases k <;> simp [Function.update, pilhas]

private theorem init_cfg {Γ : Type} [Fintype Γ] [DecidableEq Γ] (entrada : List (Simbolo Γ)) :
    some (Turing.initList (maquina Γ) entrada) =
      some (cfg .inicio ⟨none, none⟩ entrada [] [] [] [] [] []) := by
  simp only [Turing.initList, cfg, maquina]
  congr 2
  funext k
  cases k <;> simp [pilhas]

private theorem codigoTabela_length_ge {Γ : Type} (linhas : List (List Γ)) :
    linhas.length ≤ (codigoTabela linhas).length := by
  induction linhas with
  | nil => rfl
  | cons linha linhas ih =>
      simp [codigoTabela, codigoLinha]
      omega

/-- Da entrada inicial à resposta, com offset zero e polinômio no tamanho da entrada. -/
private theorem buscaCompleta_eval {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (q : List Γ) (linhas : List (List Γ)) :
    ∃ n,
      (flip Option.bind (maquina Γ).step)^[n]
        (some (Turing.initList (maquina Γ) (entradaBusca q linhas))) =
      some (Turing.haltList (maquina Γ) (codigoResposta (primeiroIndice q linhas))) ∧
      n ≤ 500 * ((entradaBusca q linhas).length + 1) ^ 2 := by
  obtain ⟨n, hn, hb⟩ := buscaDesde_eval q linhas 0 ⟨some .separador, none⟩
  have h1 := inicio_eval (q := q.reverse)
    (resto := .separador :: codigoTabela linhas) (acumulada := []) (memoria := ⟨none, none⟩)
  have h2 := separador_eval (tabela := codigoTabela linhas)
    (consulta := (codigoLinha q.reverse).reverse) (memoria := ⟨some .fimRegistro, none⟩)
  have h1c := h1
  simp only [List.append_nil] at h1c
  have h2c := h2
  have hrev : (codigoLinha q.reverse).reverse = codigoLinha q := by
    simp [codigoLinha]
  rw [hrev] at h1c h2c
  have h12 := compor (flip Option.bind (maquina Γ).step) h1c
    (umaIteracao (flip Option.bind (maquina Γ).step) h2c)
  have hAll := compor (flip Option.bind (maquina Γ).step) h12 hn
  refine ⟨n + (1 + (q.reverse.length + 1)), ?_, ?_⟩
  · rw [init_cfg]
    simpa [entradaBusca, primeiroIndice, codigoResposta, codigoLinha] using hAll
  · have hlinhas := codigoTabela_length_ge linhas
    simp only [entradaBusca, List.length_append, List.length_cons, codigoLinha,
      List.length_map, List.length_reverse] at ⊢
    simp only [medidaBusca, Nat.add_zero] at hb
    let A := q.length + (codigoTabela linhas).length + linhas.length + 1
    let B := q.length + (codigoTabela linhas).length + 3
    change n ≤ 100 * A ^ 2 at hb
    have hAB : A ≤ 2 * B := by dsimp [A, B]; omega
    have hB : 1 ≤ B := by dsimp [B]; omega
    have hp := Nat.pow_le_pow_left hAB 2
    have hp' : A ^ 2 ≤ 4 * B ^ 2 := by nlinarith [hp]
    have hqB : q.length + 2 ≤ 2 * B := by dsimp [B]; omega
    have hB2 : 2 * B ≤ 2 * B ^ 2 := by nlinarith
    change n + (1 + (q.length + 1)) ≤ 500 * B ^ 2
    omega

/-- A procura estrutural genérica é computável em tempo polinomial por esta FinTM2. -/
noncomputable def primeiroIndice_computaEmTempoPolinomial
    (Γ : Type) [Fintype Γ] [DecidableEq Γ] :
    Turing.TM2ComputableInPolyTime
      (fun p : List Γ × List (List Γ) => entradaBusca p.1 p.2)
      codigoResposta (fun p : List Γ × List (List Γ) => primeiroIndice p.1 p.2) where
  tm := maquina Γ
  inputAlphabet := Equiv.refl _
  outputAlphabet := Equiv.refl Bool
  time := 500 * (Polynomial.X + 1) ^ 2
  outputsFun
    | (q, linhas) => by
        let h := buscaCompleta_eval q linhas
        let n := Classical.choose h
        have hn := (Classical.choose_spec h).1
        have hb := (Classical.choose_spec h).2
        simp only [maquina, Equiv.refl]
        simp only [List.map_id]
        refine ⟨⟨n, hn⟩, ?_⟩
        simpa [n, Polynomial.eval_mul, Polynomial.eval_add, Polynomial.eval_X,
          Polynomial.eval_pow] using hb

end TGLExt.TM2ProcuraCodigos


namespace TGLExt.ProcuraNoNaFita

open TGLExt.ODAGDaEliminacao
open CLRS.Chapter34

/-- A procura da máquina genérica coincide com `procuraNo` depois do codec. -/
theorem primeiroIndiceCodigos_encodeNo {n : ℕ} (no : No n) (t : List (No n)) :
    TM2ProcuraCodigos.primeiroIndice (TM2ProcuraNo.encodeNo no) (t.map TM2ProcuraNo.encodeNo) =
      procuraNo no t := by
  induction t with
  | nil => rfl
  | cons a t ih =>
      by_cases h : a = no
      · subst a
        simp [TM2ProcuraCodigos.primeiroIndice, procuraNo]
      · have hc : TM2ProcuraNo.encodeNo a ≠ TM2ProcuraNo.encodeNo no :=
          fun he => h (TM2ProcuraNo.encodeNo_injective he)
        simp [TM2ProcuraCodigos.primeiroIndice, procuraNo, h, hc, ih]

/-- As duas codificações de resposta são literalmente a mesma fita. -/
theorem codigoResposta_e_encodeOptionNat (r : Option ℕ) :
    TM2ProcuraCodigos.codigoResposta r = TM2ProcuraNo.encodeOptionNat r := by
  cases r <;> rfl

/-- `procuraNo` tem uma FinTM2 concreta com relógio polinomial. -/
noncomputable def procuraNo_computaEmTempoPolinomial (n : ℕ) :
    Turing.TM2ComputableInPolyTime
      (fun p : No n × List (No n) =>
        TM2ProcuraCodigos.entradaBusca (TM2ProcuraNo.encodeNo p.1)
          (p.2.map TM2ProcuraNo.encodeNo))
      TM2ProcuraCodigos.codigoResposta (fun p => procuraNo p.1 p.2) := by
  let g := TM2ProcuraCodigos.primeiroIndice_computaEmTempoPolinomial CircuitSym
  refine
    { tm := g.tm
      inputAlphabet := g.inputAlphabet
      outputAlphabet := g.outputAlphabet
      time := g.time
      outputsFun := ?_ }
  intro p
  have h := g.outputsFun (TM2ProcuraNo.encodeNo p.1, p.2.map TM2ProcuraNo.encodeNo)
  simpa only [primeiroIndiceCodigos_encodeNo] using h

end TGLExt.ProcuraNoNaFita

namespace TGLExt.TM2CopiaTabela

open StateTransition
open CLRS.Chapter34.Turing.PolyBuilder
open TGLExt.TM2ProcuraCodigos

/-- Controle da extração da tabela após consulta e separador. -/
inductive Rotulo (Γ : Type) [Fintype Γ] where
  | consulta | separador | copia | emite | emiteNo (s : Simbolo Γ) | halt
  deriving DecidableEq, Fintype

/-- Programa que descarta a consulta e copia a tabela para a saída. -/
noncomputable def programa (Γ : Type) [Fintype Γ] [DecidableEq Γ] :
    Program (Simbolo Γ) (Simbolo Γ) where
  Label := Rotulo Γ
  main := .consulta
  op
    | .consulta => .popInput .halt fun s =>
        if s = .fimRegistro then .separador else .consulta
    | .separador => .popInput .halt fun s =>
        if s = .separador then .copia else .halt
    | .copia => .moveInputWork₁ .emite fun _ => .copia
    | .emite => .popWork₁ .halt fun s => .emiteNo s
    | .emiteNo s => .pushOutput s .emite
    | .halt => .halt

/-- Configuração da cópia, com pilha de trabalho e buffer explícitos. -/
noncomputable def cfg {Γ : Type} [Fintype Γ] [DecidableEq Γ] (rotulo : Rotulo Γ)
    (entrada : List (Simbolo Γ)) (trabalho : List (Simbolo Γ) := [])
    (saida : List (Simbolo Γ) := []) (buffer : Option (Simbolo Γ) := none) :
    BuilderCfg (programa Γ) :=
  { initialCfg (programa Γ) entrada with
    label := some rotulo
    buffer₁ := buffer
    work₁ := trabalho
    output := saida }

private theorem consulta_eval {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (q : List Γ) (resto trabalho : List (Simbolo Γ)) (saida : List (Simbolo Γ))
    (buffer : Option (Simbolo Γ)) :
    (flip Option.bind (step (programa Γ)))^[q.length + 1]
      (some (cfg .consulta (codigoLinha q ++ .fimRegistro :: resto) trabalho saida buffer)) =
    some (cfg .separador resto trabalho saida (some .fimRegistro)) := by
  induction q generalizing buffer with
  | nil => rfl
  | cons a q ih =>
      rw [show (a :: q).length + 1 = (q.length + 1) + 1 by simp,
        Function.iterate_succ_apply]
      change (flip Option.bind (step (programa Γ)))^[q.length + 1]
        (some (cfg .consulta (codigoLinha q ++ .fimRegistro :: resto) trabalho saida
          (some (.dado a)))) = _
      exact ih (some (.dado a))

private theorem separador_eval {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (tabela trabalho : List (Simbolo Γ)) (saida : List (Simbolo Γ))
    (buffer : Option (Simbolo Γ)) :
    (flip Option.bind (step (programa Γ)))
      (some (cfg .separador (.separador :: tabela) trabalho saida buffer)) =
    some (cfg .copia tabela trabalho saida (some .separador)) := by
  rfl

private theorem copia_eval {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (tabela trabalho : List (Simbolo Γ)) (saida : List (Simbolo Γ))
    (buffer : Option (Simbolo Γ)) :
    (flip Option.bind (step (programa Γ)))^[tabela.length + 1]
      (some (cfg .copia tabela trabalho saida buffer)) =
    some (cfg .emite [] (tabela.reverse ++ trabalho) saida) := by
  induction tabela generalizing trabalho buffer with
  | nil => rfl
  | cons a tabela ih =>
      rw [show (a :: tabela).length + 1 = (tabela.length + 1) + 1 by simp,
        Function.iterate_succ_apply]
      change (flip Option.bind (step (programa Γ)))^[tabela.length + 1]
        (some (cfg .copia tabela (a :: trabalho) saida (some a))) = _
      simpa [List.reverse_cons, List.append_assoc] using ih (a :: trabalho) (some a)

private theorem emite_eval {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (trabalho : List (Simbolo Γ)) (saida : List (Simbolo Γ))
    (buffer : Option (Simbolo Γ)) :
    (flip Option.bind (step (programa Γ)))^[2 * trabalho.length + 2]
      (some (cfg .emite [] trabalho saida buffer)) =
    some (haltCfg (programa Γ) (trabalho.reverse ++ saida)) := by
  induction trabalho generalizing saida buffer with
  | nil => rfl
  | cons a trabalho ih =>
      rw [show 2 * (a :: trabalho).length + 2 = (2 * trabalho.length + 2) + 1 + 1 by
        simp; omega, Function.iterate_succ_apply, Function.iterate_succ_apply]
      change (flip Option.bind (step (programa Γ)))^[2 * trabalho.length + 2]
        (some (cfg .emite [] trabalho (a :: saida) (some a))) = _
      simpa [List.reverse_cons, List.append_assoc] using ih (a :: saida) (some a)

private theorem compor {α : Type} (F : Option α → Option α) {n m : ℕ} {x y z : Option α}
    (hxy : F^[n] x = y) (hyz : F^[m] y = z) : F^[m + n] x = z := by
  rw [Function.iterate_add_apply, hxy, hyz]

private theorem umaIteracao {α : Type} (F : Option α → Option α) {x y : Option α}
    (h : F x = y) : F^[1] x = y := by simpa using h

/-- Execução completa da extração da tabela na semântica independente. -/
def copiaTabela_run {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (q : List Γ) (linhas : List (List Γ)) :
    EvalsToInTime (step (programa Γ)) (initialCfg (programa Γ) (entradaBusca q linhas))
      (some (haltCfg (programa Γ) (codigoTabela linhas)))
      (q.length + 3 * (codigoTabela linhas).length + 5) := by
  have h1 := consulta_eval (q := q.reverse)
    (resto := .separador :: codigoTabela linhas) (trabalho := []) (saida := []) (buffer := none)
  have h2 := separador_eval (tabela := codigoTabela linhas) (trabalho := [])
    (saida := []) (buffer := some .fimRegistro)
  have h3 := copia_eval (tabela := codigoTabela linhas) (trabalho := [])
    (saida := []) (buffer := some .separador)
  have h4 := emite_eval (trabalho := (codigoTabela linhas).reverse ++ [])
    (saida := []) (buffer := none)
  have h12 := compor (flip Option.bind (step (programa Γ))) h1
    (umaIteracao (flip Option.bind (step (programa Γ))) h2)
  have h13 := compor (flip Option.bind (step (programa Γ))) h12 h3
  have h14 := compor (flip Option.bind (step (programa Γ))) h13 h4
  have htempo : 2 * (codigoTabela linhas).length + 2 +
      ((codigoTabela linhas).length + 1 + (1 + (q.reverse.length + 1))) =
      q.length + 3 * (codigoTabela linhas).length + 5 := by
    simp
    omega
  rw [← htempo]
  refine ⟨⟨_, ?_⟩, le_rfl⟩
  simpa [entradaBusca, cfg, initialCfg, programa] using h14

/-- A cópia compilada produz exatamente a tabela, em tempo linear. -/
noncomputable def copiaTabela_computaEmTempoPolinomial (Γ : Type) [Fintype Γ] [DecidableEq Γ] :
    Turing.TM2ComputableInPolyTime (fun p : List Γ × List (List Γ) => entradaBusca p.1 p.2)
      id (fun p => codigoTabela p.2) := by
  let tempo : Polynomial ℕ := 4 * Polynomial.X + 5
  refine
    { tm := compile (programa Γ)
      inputAlphabet := Equiv.refl _
      outputAlphabet := Equiv.refl _
      time := tempo
      outputsFun := ?_ }
  intro p
  rcases p with ⟨q, linhas⟩
  have h := compile_evalsToInTime (programa Γ) (copiaTabela_run q linhas)
  simp only [compile, Equiv.refl]
  simp only [List.map_id]
  have hcompiled : Turing.TM2OutputsInTime (compile (programa Γ)) (entradaBusca q linhas)
      (some (codigoTabela linhas)) (q.length + 3 * (codigoTabela linhas).length + 5) := by
    simpa [Turing.TM2OutputsInTime, encodeCfg_initialCfg, encodeCfg_haltCfg, Option.map_some] using h
  refine ⟨hcompiled.toEvalsTo, hcompiled.steps_le_m.trans ?_⟩
  simp [tempo, entradaBusca, codigoLinha, Polynomial.eval_add, Polynomial.eval_mul,
    Polynomial.eval_X]
  omega

end TGLExt.TM2CopiaTabela


set_option autoImplicit false

noncomputable section

namespace TGLExt.TM2SameInputQuad

open CLRS CLRS.Chapter34
open CLRS.Chapter34.Turing.PolyBuilder

/-- Os nove símbolos de circuito recebem códigos distintos em dois símbolos unários. -/
def encodeCircuito : CircuitSym → UnaryFrameSym × UnaryFrameSym
  | .inputMark => (.tick, .tick)
  | .constFalseMark => (.tick, .separator)
  | .constTrueMark => (.tick, .frameEnd)
  | .notMark => (.separator, .tick)
  | .andMark => (.separator, .separator)
  | .orMark => (.separator, .frameEnd)
  | .outputMark => (.frameEnd, .tick)
  | .argMark => (.frameEnd, .separator)
  | .endMark => (.frameEnd, .frameEnd)

/-- Decodificador com um valor arbitrário fora dos nove códigos válidos. -/
def decodeCircuito : UnaryFrameSym → UnaryFrameSym → CircuitSym
  | .tick, .tick => .inputMark
  | .tick, .separator => .constFalseMark
  | .tick, .frameEnd => .constTrueMark
  | .separator, .tick => .notMark
  | .separator, .separator => .andMark
  | .separator, .frameEnd => .orMark
  | .frameEnd, .tick => .outputMark
  | .frameEnd, .separator => .argMark
  | .frameEnd, .frameEnd => .endMark

/-- O codec de circuito é inversível à esquerda. -/
theorem decodeCircuito_encodeCircuito (s : CircuitSym) :
    decodeCircuito (encodeCircuito s).1 (encodeCircuito s).2 = s := by
  cases s <;> rfl

/-- Codificação em quatro símbolos, por duas expansões fixas sucessivas. -/
def quadEncode {Ω : Type} (encode : Ω → CircuitSym × CircuitSym) (input : List Ω) :
    List UnaryFrameSym :=
  fixedPairEncode encodeCircuito (fixedPairEncode encode input)

/-- Decodificação em quatro símbolos, na ordem inversa. -/
def quadDecode {Ω : Type} (decode : CircuitSym → CircuitSym → Ω)
    (input : List UnaryFrameSym) : List Ω :=
  fixedPairDecode decode (fixedPairDecode decodeCircuito input)

@[simp] theorem quadEncode_append {Ω : Type} (encode : Ω → CircuitSym × CircuitSym)
    (left right : List Ω) :
    quadEncode encode (left ++ right) = quadEncode encode left ++ quadEncode encode right := by
  simp [quadEncode]

/-- O codec quádruplo recupera exatamente a palavra original. -/
theorem quadDecode_quadEncode {Ω : Type} (encode : Ω → CircuitSym × CircuitSym)
    (decode : CircuitSym → CircuitSym → Ω)
    (hleft : ∀ s, decode (encode s).1 (encode s).2 = s) (input : List Ω) :
    quadDecode decode (quadEncode encode input) = input := by
  simp [quadDecode, quadEncode, decodeCircuito_encodeCircuito, hleft]

/-- Duas saídas sobre a mesma entrada podem ser concatenadas usando o codec quádruplo. -/
noncomputable def sameInputQuad_computableInPolyTime
    {α Γ Ω : Type} [Fintype Γ] [Fintype Ω] {inputEncoding : α → List Γ}
    (encode : Ω → CircuitSym × CircuitSym) (decode : CircuitSym → CircuitSym → Ω)
    (hleft : ∀ s, decode (encode s).1 (encode s).2 = s)
    {left right : α → List Ω}
    (M₁ : Turing.TM2ComputableInPolyTime inputEncoding id left)
    (M₂ : Turing.TM2ComputableInPolyTime inputEncoding id right) :
    Turing.TM2ComputableInPolyTime inputEncoding id
      (fun input => left input ++ right input) := by
  let encΩ := fixedPairEncode_computableInPolyTime encode
  let encC := fixedPairEncode_computableInPolyTime encodeCircuito
  let left₁ := Classical.choice (Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch M₁ encΩ)
  let right₁ := Classical.choice (Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch M₂ encΩ)
  let left₂ := Classical.choice (Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch left₁ encC)
  let right₂ := Classical.choice (Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch right₁ encC)
  let joined := unaryFrameSameInputConcat_computableInPolyTime left₂ right₂
  let decC := fixedPairDecode_computableInPolyTime decodeCircuito
  let decΩ := fixedPairDecode_computableInPolyTime decode
  let decoded₁ := Classical.choice
    (Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch joined decC)
  let decoded₂ := Classical.choice
    (Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch decoded₁ decΩ)
  exact
    { tm := decoded₂.tm
      inputAlphabet := decoded₂.inputAlphabet
      outputAlphabet := decoded₂.outputAlphabet
      time := decoded₂.time
      outputsFun := fun input => by
        have run := decoded₂.outputsFun input
        have hsemantic :
            quadDecode decode (quadEncode encode (left input) ++ quadEncode encode (right input)) =
              left input ++ right input := by
          rw [← quadEncode_append]
          exact quadDecode_quadEncode encode decode hleft (left input ++ right input)
        simp only [quadDecode, quadEncode] at hsemantic
        simp only [Function.comp_def, id_eq] at run
        rw [hsemantic] at run
        simpa only [Function.comp_def, id_eq] using run }

end TGLExt.TM2SameInputQuad


namespace TGLExt.TabelaMaisResposta

open TGLExt.ODAGDaEliminacao
open CLRS.Chapter34
open CLRS.Chapter34.Turing.PolyBuilder

/-- Código de um símbolo da procura em dois símbolos de circuito. -/
def encodeSimbolo : TM2ProcuraCodigos.Simbolo CircuitSym → CircuitSym × CircuitSym
  | .dado c => (.inputMark, c)
  | .fimRegistro => (.notMark, .notMark)
  | .separador => (.outputMark, .outputMark)

/-- Decodificador com valor arbitrário fora dos códigos usados. -/
def decodeSimbolo : CircuitSym → CircuitSym → TM2ProcuraCodigos.Simbolo CircuitSym
  | .inputMark, c => .dado c
  | .notMark, .notMark => .fimRegistro
  | .outputMark, .outputMark => .separador
  | _, _ => .dado .constFalseMark

/-- O codec dos símbolos da procura é inversível à esquerda. -/
theorem decodeSimbolo_encodeSimbolo (s : TM2ProcuraCodigos.Simbolo CircuitSym) :
    decodeSimbolo (encodeSimbolo s).1 (encodeSimbolo s).2 = s := by
  cases s <;> rfl

/-- Um bit da resposta vira um payload booleano no alfabeto da procura. -/
def boolEmSimbolo (b : Bool) : TM2ProcuraCodigos.Simbolo CircuitSym :=
  .dado (if b then .constTrueMark else .constFalseMark)

/-- A cópia da tabela e a resposta da procura são produzidas juntas, em tempo polinomial. -/
noncomputable def tabelaMaisResposta_computaEmTempoPolinomial (n : ℕ) :
    Turing.TM2ComputableInPolyTime
      (fun p : No n × List (No n) =>
        TM2ProcuraCodigos.entradaBusca (TM2ProcuraNo.encodeNo p.1)
          (p.2.map TM2ProcuraNo.encodeNo))
      id
      (fun p : No n × List (No n) =>
        TM2ProcuraCodigos.codigoTabela (p.2.map TM2ProcuraNo.encodeNo) ++
          (TM2ProcuraCodigos.codigoResposta (procuraNo p.1 p.2)).map boolEmSimbolo) := by
  let busca := ProcuraNoNaFita.procuraNo_computaEmTempoPolinomial n
  let paraSimboloBase := listMap_computableInPolyTime boolEmSimbolo
  let paraSimbolo : Turing.TM2ComputableInPolyTime TM2ProcuraCodigos.codigoResposta id
      (fun r => (TM2ProcuraCodigos.codigoResposta r).map boolEmSimbolo) := by
    refine
      { tm := paraSimboloBase.tm
        inputAlphabet := paraSimboloBase.inputAlphabet
        outputAlphabet := paraSimboloBase.outputAlphabet
        time := paraSimboloBase.time
        outputsFun := ?_ }
    intro r
    exact paraSimboloBase.outputsFun (TM2ProcuraCodigos.codigoResposta r)
  let resposta := Classical.choice
    (Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch busca paraSimbolo)
  let tabelaBase := TM2CopiaTabela.copiaTabela_computaEmTempoPolinomial CircuitSym
  let tabela : Turing.TM2ComputableInPolyTime
      (fun p : No n × List (No n) =>
        TM2ProcuraCodigos.entradaBusca (TM2ProcuraNo.encodeNo p.1)
          (p.2.map TM2ProcuraNo.encodeNo)) id
      (fun p : No n × List (No n) =>
        TM2ProcuraCodigos.codigoTabela (p.2.map TM2ProcuraNo.encodeNo)) := by
    refine
      { tm := tabelaBase.tm
        inputAlphabet := tabelaBase.inputAlphabet
        outputAlphabet := tabelaBase.outputAlphabet
        time := tabelaBase.time
        outputsFun := ?_ }
    intro p
    exact tabelaBase.outputsFun (TM2ProcuraNo.encodeNo p.1, p.2.map TM2ProcuraNo.encodeNo)
  let joined := TM2SameInputQuad.sameInputQuad_computableInPolyTime
    encodeSimbolo decodeSimbolo decodeSimbolo_encodeSimbolo tabela resposta
  simpa only [Function.comp_def] using joined

end TGLExt.TabelaMaisResposta

namespace TGLExt.TM2CopiaConsulta

open StateTransition
open CLRS.Chapter34.Turing.PolyBuilder
open TGLExt.TM2ProcuraCodigos

/-- Consulta original, seguida do terminador de registro. -/
def codigoConsulta {Γ : Type} (q : List Γ) : List (Simbolo Γ) :=
  codigoLinha q ++ [.fimRegistro]

inductive Rotulo (Γ : Type) [Fintype Γ] where
  | inicio | le | emiteNo (s : Simbolo Γ) | descarta | halt
  deriving DecidableEq, Fintype

noncomputable def programa (Γ : Type) [Fintype Γ] [DecidableEq Γ] :
    Program (Simbolo Γ) (Simbolo Γ) where
  Label := Rotulo Γ
  main := .inicio
  op
    | .inicio => .pushOutput .fimRegistro .le
    | .le => .popInput .halt fun s =>
        if s = .fimRegistro then .descarta else .emiteNo s
    | .emiteNo s => .pushOutput s .le
    | .descarta => .popInput .halt fun _ => .descarta
    | .halt => .halt

noncomputable def cfg {Γ : Type} [Fintype Γ] [DecidableEq Γ] (rotulo : Rotulo Γ)
    (entrada : List (Simbolo Γ)) (saida : List (Simbolo Γ) := [])
    (buffer : Option (Simbolo Γ) := none) : BuilderCfg (programa Γ) :=
  { initialCfg (programa Γ) entrada with
    label := some rotulo
    buffer₁ := buffer
    output := saida }

private theorem le_eval {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (q : List Γ) (resto saida : List (Simbolo Γ)) (buffer : Option (Simbolo Γ)) :
    (flip Option.bind (step (programa Γ)))^[2 * q.length + 1]
      (some (cfg .le (codigoLinha q ++ .fimRegistro :: resto) saida buffer)) =
    some (cfg .descarta resto ((codigoLinha q).reverse ++ saida) (some .fimRegistro)) := by
  induction q generalizing saida buffer with
  | nil => rfl
  | cons a q ih =>
      rw [show 2 * (a :: q).length + 1 = (2 * q.length + 1) + 1 + 1 by simp; omega,
        Function.iterate_succ_apply, Function.iterate_succ_apply]
      change (flip Option.bind (step (programa Γ)))^[2 * q.length + 1]
        (some (cfg .le (codigoLinha q ++ .fimRegistro :: resto) (.dado a :: saida)
          (some (.dado a)))) = _
      simpa [codigoLinha, List.reverse_cons, List.append_assoc] using
        ih (.dado a :: saida) (some (.dado a))

private theorem descarta_eval {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (resto saida : List (Simbolo Γ)) (buffer : Option (Simbolo Γ)) :
    (flip Option.bind (step (programa Γ)))^[resto.length + 2]
      (some (cfg .descarta resto saida buffer)) =
    some (haltCfg (programa Γ) saida) := by
  induction resto generalizing buffer with
  | nil =>
      simp [step, stepOp, cfg, programa, initialCfg, haltCfg, flip, Option.bind]
  | cons a resto ih =>
      rw [show (a :: resto).length + 2 = (resto.length + 2) + 1 by simp,
        Function.iterate_succ_apply]
      exact ih (some a)

private theorem umaIteracao {α : Type} (F : Option α → Option α) {x y : Option α}
    (h : F x = y) : F^[1] x = y := by simpa using h

private theorem compor {α : Type} (F : Option α → Option α) {n m : ℕ} {x y z : Option α}
    (hxy : F^[n] x = y) (hyz : F^[m] y = z) : F^[m + n] x = z := by
  rw [Function.iterate_add_apply, hxy, hyz]

def copiaConsulta_run {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (q : List Γ) (linhas : List (List Γ)) :
    EvalsToInTime (step (programa Γ)) (initialCfg (programa Γ) (entradaBusca q linhas))
      (some (haltCfg (programa Γ) (codigoConsulta q)))
      (2 * q.length + (codigoTabela linhas).length + 5) := by
  have h0 : (flip Option.bind (step (programa Γ)))
      (some (cfg .inicio (entradaBusca q linhas))) =
      some (cfg .le (entradaBusca q linhas) [.fimRegistro]) := by rfl
  have h1 := le_eval (q := q.reverse)
    (resto := .separador :: codigoTabela linhas) (saida := [.fimRegistro]) (buffer := none)
  have h2 := descarta_eval (resto := .separador :: codigoTabela linhas)
    (saida := (codigoLinha q.reverse).reverse ++ [.fimRegistro]) (buffer := some .fimRegistro)
  have h01 := compor (flip Option.bind (step (programa Γ)))
    (umaIteracao (flip Option.bind (step (programa Γ))) h0) h1
  have h02 := compor (flip Option.bind (step (programa Γ))) h01 h2
  have htempo : ((codigoTabela linhas).length + 1) + 2 +
      (2 * q.reverse.length + 1 + 1) =
      2 * q.length + (codigoTabela linhas).length + 5 := by simp; omega
  rw [← htempo]
  refine ⟨⟨_, ?_⟩, le_rfl⟩
  simpa [entradaBusca, codigoConsulta, codigoLinha, cfg, initialCfg, programa] using h02

noncomputable def copiaConsulta_computaEmTempoPolinomial (Γ : Type) [Fintype Γ] [DecidableEq Γ] :
    Turing.TM2ComputableInPolyTime (fun p : List Γ × List (List Γ) => entradaBusca p.1 p.2)
      id (fun p => codigoConsulta p.1) := by
  let tempo : Polynomial ℕ := 2 * Polynomial.X + 5
  refine
    { tm := compile (programa Γ)
      inputAlphabet := Equiv.refl _
      outputAlphabet := Equiv.refl _
      time := tempo
      outputsFun := ?_ }
  intro p
  rcases p with ⟨q, linhas⟩
  have h := compile_evalsToInTime (programa Γ) (copiaConsulta_run q linhas)
  simp only [compile, Equiv.refl]
  simp only [List.map_id]
  have hcompiled : Turing.TM2OutputsInTime (compile (programa Γ)) (entradaBusca q linhas)
      (some (codigoConsulta q)) (2 * q.length + (codigoTabela linhas).length + 5) := by
    simpa [Turing.TM2OutputsInTime, encodeCfg_initialCfg, encodeCfg_haltCfg, Option.map_some] using h
  refine ⟨hcompiled.toEvalsTo, hcompiled.steps_le_m.trans ?_⟩
  simp [tempo, entradaBusca, codigoLinha, Polynomial.eval_add, Polynomial.eval_mul,
    Polynomial.eval_X]
  omega

end TGLExt.TM2CopiaConsulta


namespace TGLExt

/-- Bits genéricos no alfabeto da procura, sem depender de CircuitSym. -/
def boolBit {Γ : Type} (b : Bool) : TM2ProcuraCodigos.Simbolo Γ :=
  if b then .separador else .fimRegistro

end TGLExt

namespace TGLExt.ConsultaTabelaResposta

open TGLExt.ODAGDaEliminacao
open StateTransition
open CLRS.Chapter34
open CLRS.Chapter34.Turing.PolyBuilder

/-- Controle da cópia seguida do prefixo `separador`. -/
inductive RotuloPrefixo (Γ : Type) [Fintype Γ] where
  | copia | emite | emiteNo (s : TM2ProcuraCodigos.Simbolo Γ) | prefixo | halt
  deriving DecidableEq, Fintype

noncomputable def programaPrefixo (Γ : Type) [Fintype Γ] [DecidableEq Γ] :
    Program (TM2ProcuraCodigos.Simbolo Γ) (TM2ProcuraCodigos.Simbolo Γ) where
  Label := RotuloPrefixo Γ
  main := .copia
  op
    | .copia => .moveInputWork₁ .emite fun _ => .copia
    | .emite => .popWork₁ .prefixo fun s => .emiteNo s
    | .emiteNo s => .pushOutput s .emite
    | .prefixo => .pushOutput .separador .halt
    | .halt => .halt

noncomputable def cfgPrefixo {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (rotulo : RotuloPrefixo Γ) (entrada : List (TM2ProcuraCodigos.Simbolo Γ))
    (trabalho : List (TM2ProcuraCodigos.Simbolo Γ) := [])
    (saida : List (TM2ProcuraCodigos.Simbolo Γ) := [])
    (buffer : Option (TM2ProcuraCodigos.Simbolo Γ) := none) : BuilderCfg (programaPrefixo Γ) :=
  { initialCfg (programaPrefixo Γ) entrada with
    label := some rotulo
    buffer₁ := buffer
    work₁ := trabalho
    output := saida }

private theorem copiaPrefixo_eval {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (entrada trabalho : List (TM2ProcuraCodigos.Simbolo Γ))
    (saida : List (TM2ProcuraCodigos.Simbolo Γ))
    (buffer : Option (TM2ProcuraCodigos.Simbolo Γ)) :
    (flip Option.bind (step (programaPrefixo Γ)))^[entrada.length + 1]
      (some (cfgPrefixo .copia entrada trabalho saida buffer)) =
    some (cfgPrefixo .emite [] (entrada.reverse ++ trabalho) saida) := by
  induction entrada generalizing trabalho buffer with
  | nil => rfl
  | cons a entrada ih =>
      rw [show (a :: entrada).length + 1 = (entrada.length + 1) + 1 by simp,
        Function.iterate_succ_apply]
      change (flip Option.bind (step (programaPrefixo Γ)))^[entrada.length + 1]
        (some (cfgPrefixo .copia entrada (a :: trabalho) saida (some a))) = _
      simpa [List.reverse_cons, List.append_assoc] using ih (a :: trabalho) (some a)

private theorem emitePrefixo_eval {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (trabalho : List (TM2ProcuraCodigos.Simbolo Γ))
    (saida : List (TM2ProcuraCodigos.Simbolo Γ))
    (buffer : Option (TM2ProcuraCodigos.Simbolo Γ)) :
    (flip Option.bind (step (programaPrefixo Γ)))^[2 * trabalho.length + 1]
      (some (cfgPrefixo .emite [] trabalho saida buffer)) =
    some (cfgPrefixo .prefixo [] [] (trabalho.reverse ++ saida)) := by
  induction trabalho generalizing saida buffer with
  | nil => rfl
  | cons a trabalho ih =>
      rw [show 2 * (a :: trabalho).length + 1 = (2 * trabalho.length + 1) + 1 + 1 by
        simp; omega, Function.iterate_succ_apply, Function.iterate_succ_apply]
      change (flip Option.bind (step (programaPrefixo Γ)))^[2 * trabalho.length + 1]
        (some (cfgPrefixo .emite [] trabalho (a :: saida) (some a))) = _
      simpa [List.reverse_cons, List.append_assoc] using ih (a :: saida) (some a)

private theorem prefixo_eval {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (saida : List (TM2ProcuraCodigos.Simbolo Γ)) :
    (flip Option.bind (step (programaPrefixo Γ)))^[2]
      (some (cfgPrefixo .prefixo [] [] saida)) =
    some (haltCfg (programaPrefixo Γ) (.separador :: saida)) := by
  rfl

private theorem comporPrefixo {α : Type} (F : Option α → Option α) {n m : ℕ}
    {x y z : Option α} (hxy : F^[n] x = y) (hyz : F^[m] y = z) : F^[m + n] x = z := by
  rw [Function.iterate_add_apply, hxy, hyz]

/-- Execução exata de `separador :: entrada`. -/
def prefixo_run {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (entrada : List (TM2ProcuraCodigos.Simbolo Γ)) :
    EvalsToInTime (step (programaPrefixo Γ)) (initialCfg (programaPrefixo Γ) entrada)
      (some (haltCfg (programaPrefixo Γ) (.separador :: entrada)))
      (3 * entrada.length + 4) := by
  have h1 := copiaPrefixo_eval (entrada := entrada) (trabalho := []) (saida := []) (buffer := none)
  have h2 := emitePrefixo_eval (trabalho := entrada.reverse ++ []) (saida := []) (buffer := none)
  have h1c := h1
  simp only [List.append_nil] at h1c
  have h2c := h2
  simp only [List.append_nil, List.reverse_reverse] at h2c
  have h12 := comporPrefixo (flip Option.bind (step (programaPrefixo Γ))) h1c h2c
  have hAll := comporPrefixo (flip Option.bind (step (programaPrefixo Γ))) h12
    (prefixo_eval (Γ := Γ) (saida := entrada))
  have htempo : 2 + (2 * entrada.length + 1 + (entrada.length + 1)) =
      3 * entrada.length + 4 := by omega
  rw [← htempo]
  refine ⟨⟨_, ?_⟩, le_rfl⟩
  simpa [cfgPrefixo, initialCfg, programaPrefixo] using hAll

/-- Contrato de saída do prefixo na semântica independente. -/
theorem prefixo_builderOutputs {Γ : Type} [Fintype Γ] [DecidableEq Γ] :
    BuilderOutputs (programaPrefixo Γ)
      (fun input => .separador :: input) (fun input => 3 * input.length + 4) := by
  intro input
  exact ⟨prefixo_run input⟩

/-- Envelope linear do prefixo. -/
noncomputable def prefixo_polyBound {Γ : Type} [Fintype Γ] [DecidableEq Γ] :
    PolyBound (fun input : List (TM2ProcuraCodigos.Simbolo Γ) => 3 * input.length + 4) where
  polynomial := 3 * Polynomial.X + 4
  bound input := by simp [Polynomial.eval_add, Polynomial.eval_mul, Polynomial.eval_X]

/-- Prefixo `separador` como TM2 linear, pelo empacotamento verificado de PolyBuilder. -/
noncomputable def prefixoSeparador_computaEmTempoPolinomial
    (Γ : Type) [Fintype Γ] [DecidableEq Γ] :
    Turing.TM2ComputableInPolyTime id id
      (fun input : List (TM2ProcuraCodigos.Simbolo Γ) => .separador :: input) :=
  ComputableInPolyTime (programaPrefixo Γ) (fun input => .separador :: input)
    (fun input => 3 * input.length + 4)
    (Outputs.of_builder_run prefixo_builderOutputs) prefixo_polyBound

/-- Consulta, tabela e resposta prefixada pelo separador são computadas juntas. -/
noncomputable def consultaTabelaResposta_computaEmTempoPolinomial (n : ℕ) :
    Turing.TM2ComputableInPolyTime
      (fun p : No n × List (No n) =>
        TM2ProcuraCodigos.entradaBusca (TM2ProcuraNo.encodeNo p.1)
          (p.2.map TM2ProcuraNo.encodeNo)) id
      (fun p : No n × List (No n) =>
        TM2CopiaConsulta.codigoConsulta (TM2ProcuraNo.encodeNo p.1) ++
          (TM2ProcuraCodigos.codigoTabela (p.2.map TM2ProcuraNo.encodeNo) ++
            (.separador ::
              (TM2ProcuraCodigos.codigoResposta (procuraNo p.1 p.2)).map
                TGLExt.boolBit))) := by
  let consultaBase := TM2CopiaConsulta.copiaConsulta_computaEmTempoPolinomial CircuitSym
  let consulta : Turing.TM2ComputableInPolyTime
      (fun p : No n × List (No n) =>
        TM2ProcuraCodigos.entradaBusca (TM2ProcuraNo.encodeNo p.1)
          (p.2.map TM2ProcuraNo.encodeNo)) id
      (fun p : No n × List (No n) =>
        TM2CopiaConsulta.codigoConsulta (TM2ProcuraNo.encodeNo p.1)) := by
    refine
      { tm := consultaBase.tm
        inputAlphabet := consultaBase.inputAlphabet
        outputAlphabet := consultaBase.outputAlphabet
        time := consultaBase.time
        outputsFun := ?_ }
    intro p
    exact consultaBase.outputsFun (TM2ProcuraNo.encodeNo p.1, p.2.map TM2ProcuraNo.encodeNo)
  let tabelaBase := TM2CopiaTabela.copiaTabela_computaEmTempoPolinomial CircuitSym
  let tabela : Turing.TM2ComputableInPolyTime
      (fun p : No n × List (No n) =>
        TM2ProcuraCodigos.entradaBusca (TM2ProcuraNo.encodeNo p.1)
          (p.2.map TM2ProcuraNo.encodeNo)) id
      (fun p : No n × List (No n) =>
        TM2ProcuraCodigos.codigoTabela (p.2.map TM2ProcuraNo.encodeNo)) := by
    refine
      { tm := tabelaBase.tm
        inputAlphabet := tabelaBase.inputAlphabet
        outputAlphabet := tabelaBase.outputAlphabet
        time := tabelaBase.time
        outputsFun := ?_ }
    intro p
    exact tabelaBase.outputsFun (TM2ProcuraNo.encodeNo p.1, p.2.map TM2ProcuraNo.encodeNo)
  let busca := ProcuraNoNaFita.procuraNo_computaEmTempoPolinomial n
  let paraSimboloBase := listMap_computableInPolyTime (TGLExt.boolBit (Γ := CircuitSym))
  let paraSimbolo : Turing.TM2ComputableInPolyTime TM2ProcuraCodigos.codigoResposta id
      (fun r => (TM2ProcuraCodigos.codigoResposta r).map TGLExt.boolBit) := by
    refine
      { tm := paraSimboloBase.tm
        inputAlphabet := paraSimboloBase.inputAlphabet
        outputAlphabet := paraSimboloBase.outputAlphabet
        time := paraSimboloBase.time
        outputsFun := ?_ }
    intro r
    exact paraSimboloBase.outputsFun (TM2ProcuraCodigos.codigoResposta r)
  let resposta := Classical.choice
    (Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch busca paraSimbolo)
  let respostaMarcada := Classical.choice
    (Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch resposta
      (prefixoSeparador_computaEmTempoPolinomial CircuitSym))
  let tabelaResposta := TM2SameInputQuad.sameInputQuad_computableInPolyTime
    TabelaMaisResposta.encodeSimbolo TabelaMaisResposta.decodeSimbolo
    TabelaMaisResposta.decodeSimbolo_encodeSimbolo tabela respostaMarcada
  let total := TM2SameInputQuad.sameInputQuad_computableInPolyTime
    TabelaMaisResposta.encodeSimbolo TabelaMaisResposta.decodeSimbolo
    TabelaMaisResposta.decodeSimbolo_encodeSimbolo consulta tabelaResposta
  simpa only [Function.comp_def, List.append_assoc, List.cons_append] using total

end TGLExt.ConsultaTabelaResposta


namespace TGLExt.InternoNaFita

open TGLExt.ODAGDaEliminacao
open StateTransition
open CLRS.Chapter34
open CLRS.Chapter34.Turing.PolyBuilder

/-- Controle da transdução consulta-tabela-resposta → resultado do interning. -/
inductive Rotulo (Γ : Type) [Fintype Γ] where
  | leConsulta | consultaNo (s : TM2ProcuraCodigos.Simbolo Γ)
  | leTabela | tabelaNo (s : TM2ProcuraCodigos.Simbolo Γ) | incrementaTabela
  | leResposta | limpaContador | leZeros | incResposta
  | emiteZerosAusente | emiteZeroAusente | emiteZerosPresente | emiteZeroPresente
  | emiteTrueAusente | emiteTruePresente | descartaConsulta | emiteFimConsulta
  | emiteConsulta | emiteConsultaNo (s : TM2ProcuraCodigos.Simbolo Γ)
  | emiteTabela | emiteTabelaNo (s : TM2ProcuraCodigos.Simbolo Γ)
  | fim
  deriving DecidableEq, Fintype

/-- Programa da transdução final. O contador guarda o número de linhas ou o índice lido. -/
noncomputable def programa (Γ : Type) [Fintype Γ] [DecidableEq Γ] :
    Program (TM2ProcuraCodigos.Simbolo Γ) (TM2ProcuraCodigos.Simbolo Γ) where
  Label := Rotulo Γ
  main := .leConsulta
  op
    | .leConsulta => .popInput .fim fun s =>
        if s = .fimRegistro then .leTabela else .consultaNo s
    | .consultaNo s => .pushWork₁ s .leConsulta
    | .leTabela => .popInput .fim fun s =>
        if s = .separador then .leResposta else .tabelaNo s
    | .tabelaNo s => .pushWork₂ s (if s = .fimRegistro then .incrementaTabela else .leTabela)
    | .incrementaTabela => .inc₁ .leTabela
    | .leResposta => .popInput .fim fun s =>
        if s = TGLExt.boolBit false then .emiteZerosAusente
        else if s = TGLExt.boolBit true then .limpaContador
        else .fim
    | .limpaContador => .dec₁ .leZeros .limpaContador
    | .leZeros => .popInput .emiteZerosPresente fun s =>
        if s = TGLExt.boolBit false then .incResposta else .fim
    | .incResposta => .inc₁ .leZeros
    | .emiteZerosAusente => .dec₁ .emiteTrueAusente .emiteZeroAusente
    | .emiteZeroAusente => .pushOutput (TGLExt.boolBit false) .emiteZerosAusente
    | .emiteZerosPresente => .dec₁ .emiteTruePresente .emiteZeroPresente
    | .emiteZeroPresente => .pushOutput (TGLExt.boolBit false) .emiteZerosPresente
    | .emiteTrueAusente => .pushOutput (TGLExt.boolBit true) .emiteFimConsulta
    | .emiteTruePresente => .pushOutput (TGLExt.boolBit true) .descartaConsulta
    | .descartaConsulta => .popWork₁ .emiteTabela fun _ => .descartaConsulta
    | .emiteFimConsulta => .pushOutput .fimRegistro .emiteConsulta
    | .emiteConsulta => .popWork₁ .emiteTabela fun s => .emiteConsultaNo s
    | .emiteConsultaNo s => .pushOutput s .emiteConsulta
    | .emiteTabela => .popWork₂ .fim fun s => .emiteTabelaNo s
    | .emiteTabelaNo s => .pushOutput s .emiteTabela
    | .fim => .halt

/-- Configuração com as duas pilhas, a saída e o contador unário explícitos. -/
noncomputable def cfg {Γ : Type} [Fintype Γ] [DecidableEq Γ] (rotulo : Rotulo Γ)
    (entrada : List (TM2ProcuraCodigos.Simbolo Γ))
    (consulta tabela : List (TM2ProcuraCodigos.Simbolo Γ) := [])
    (saida : List (TM2ProcuraCodigos.Simbolo Γ) := [])
    (contador : List Unit := []) (buffer : Option (TM2ProcuraCodigos.Simbolo Γ) := none)
    (teste : Bool := false) (bufferDois : Option (TM2ProcuraCodigos.Simbolo Γ) := none) :
    BuilderCfg (programa Γ) :=
  { initialCfg (programa Γ) entrada with
    label := some rotulo
    buffer₁ := buffer
    buffer₂ := bufferDois
    test := teste
    work₁ := consulta
    work₂ := tabela
    output := saida
    counter₁ := contador }

/-- A leitura da consulta termina no começo da tabela, com a consulta invertida. -/
private theorem leConsulta_eval {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (q : List Γ) (resto consulta tabela saida : List (TM2ProcuraCodigos.Simbolo Γ))
    (contador : List Unit) (buffer : Option (TM2ProcuraCodigos.Simbolo Γ)) :
    (flip Option.bind (step (programa Γ)))^[2 * q.length + 1]
      (some (cfg .leConsulta (TM2ProcuraCodigos.codigoLinha q ++ .fimRegistro :: resto)
        consulta tabela saida contador buffer)) =
    some (cfg .leTabela resto ((TM2ProcuraCodigos.codigoLinha q).reverse ++ consulta)
      tabela saida contador (some .fimRegistro)) := by
  induction q generalizing consulta buffer with
  | nil => rfl
  | cons a q ih =>
      rw [show 2 * (a :: q).length + 1 = (2 * q.length + 1) + 1 + 1 by simp; omega,
        Function.iterate_succ_apply, Function.iterate_succ_apply]
      change (flip Option.bind (step (programa Γ)))^[2 * q.length + 1]
        (some (cfg .leConsulta (TM2ProcuraCodigos.codigoLinha q ++ .fimRegistro :: resto)
          (.dado a :: consulta) tabela saida contador (some (.dado a)))) = _
      simpa [TM2ProcuraCodigos.codigoLinha, List.reverse_cons, List.append_assoc] using
        ih (.dado a :: consulta) (some (.dado a))

private theorem compor {α : Type} (F : Option α → Option α) {n m : ℕ} {x y z : Option α}
    (hxy : F^[n] x = y) (hyz : F^[m] y = z) : F^[m + n] x = z := by
  rw [Function.iterate_add_apply, hxy, hyz]

/-- Uma linha da tabela é transferida, com seu terminador, e contada uma vez. -/
private theorem leTabelaLinha_eval {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (linha : List Γ) (resto consulta tabela saida : List (TM2ProcuraCodigos.Simbolo Γ))
    (contador : List Unit) (buffer : Option (TM2ProcuraCodigos.Simbolo Γ)) :
    (flip Option.bind (step (programa Γ)))^[2 * linha.length + 3]
      (some (cfg .leTabela (TM2ProcuraCodigos.codigoLinha linha ++ .fimRegistro :: resto)
        consulta tabela saida contador buffer)) =
    some (cfg .leTabela resto consulta
      (.fimRegistro :: (TM2ProcuraCodigos.codigoLinha linha).reverse ++ tabela)
      saida (() :: contador) (some .fimRegistro)) := by
  induction linha generalizing tabela buffer with
  | nil => rfl
  | cons a linha ih =>
      rw [show 2 * (a :: linha).length + 3 = (2 * linha.length + 3) + 1 + 1 by simp; omega,
        Function.iterate_succ_apply, Function.iterate_succ_apply]
      change (flip Option.bind (step (programa Γ)))^[2 * linha.length + 3]
        (some (cfg .leTabela (TM2ProcuraCodigos.codigoLinha linha ++ .fimRegistro :: resto)
          consulta (.dado a :: tabela) saida contador (some (.dado a)))) = _
      simpa [TM2ProcuraCodigos.codigoLinha, List.reverse_cons, List.append_assoc] using
        ih (.dado a :: tabela) (some (.dado a))

/-- A leitura da tabela conta seus registros e termina no primeiro símbolo da resposta. -/
private theorem leTabela_eval {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (linhas : List (List Γ)) (resposta consulta tabela saida : List (TM2ProcuraCodigos.Simbolo Γ))
    (contador : List Unit) (buffer : Option (TM2ProcuraCodigos.Simbolo Γ)) :
    (flip Option.bind (step (programa Γ)))^[
        2 * (TM2ProcuraCodigos.codigoTabela linhas).length + linhas.length + 1]
      (some (cfg .leTabela (TM2ProcuraCodigos.codigoTabela linhas ++ .separador :: resposta)
        consulta tabela saida contador buffer)) =
    some (cfg .leResposta resposta consulta
      ((TM2ProcuraCodigos.codigoTabela linhas).reverse ++ tabela) saida
      (List.replicate linhas.length () ++ contador) (some .separador)) := by
  induction linhas generalizing tabela contador buffer with
  | nil => rfl
  | cons linha linhas ih =>
      have hrow := leTabelaLinha_eval (linha := linha)
        (resto := TM2ProcuraCodigos.codigoTabela linhas ++ .separador :: resposta)
        (consulta := consulta) (tabela := tabela) (saida := saida)
        (contador := contador) (buffer := buffer)
      have hrest := ih (tabela := .fimRegistro ::
          (TM2ProcuraCodigos.codigoLinha linha).reverse ++ tabela)
        (contador := () :: contador) (buffer := some .fimRegistro)
      have hAll := compor (flip Option.bind (step (programa Γ))) hrow hrest
      have htempo :
          (2 * (TM2ProcuraCodigos.codigoTabela linhas).length + linhas.length + 1) +
            (2 * linha.length + 3) =
          2 * (TM2ProcuraCodigos.codigoTabela (linha :: linhas)).length +
            (linha :: linhas).length + 1 := by
        simp only [TM2ProcuraCodigos.codigoTabela, TM2ProcuraCodigos.codigoLinha,
          List.flatMap_cons, List.length_append, List.length_flatMap, List.length_cons,
          List.length_map, List.length_nil]
        ring
      rw [← htempo]
      simpa [TM2ProcuraCodigos.codigoTabela, List.reverse_cons, List.append_assoc,
        List.replicate_add] using hAll

private theorem leResposta_ausente {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (consulta tabela saida : List (TM2ProcuraCodigos.Simbolo Γ))
    (contador : List Unit) (buffer : Option (TM2ProcuraCodigos.Simbolo Γ)) (teste : Bool) :
    (flip Option.bind (step (programa Γ)))
      (some (cfg .leResposta [boolBit false] consulta tabela saida contador buffer teste)) =
    some (cfg .emiteZerosAusente [] consulta tabela saida contador
      (some (boolBit false)) teste) := by
  rfl

private theorem leResposta_presente {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (i : ℕ) (consulta tabela saida : List (TM2ProcuraCodigos.Simbolo Γ))
    (contador : List Unit) (buffer : Option (TM2ProcuraCodigos.Simbolo Γ)) (teste : Bool) :
    (flip Option.bind (step (programa Γ)))
      (some (cfg .leResposta (boolBit true :: List.replicate i (boolBit false))
        consulta tabela saida contador buffer teste)) =
    some (cfg .limpaContador (List.replicate i (boolBit false)) consulta tabela saida contador
      (some (boolBit true)) teste) := by
  rfl

/-- A presença descarta o antigo número de linhas antes de ler o índice. -/
private theorem limpaContador_eval {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (contador : List Unit) (entrada consulta tabela saida : List (TM2ProcuraCodigos.Simbolo Γ))
    (buffer : Option (TM2ProcuraCodigos.Simbolo Γ)) (teste : Bool) :
    (flip Option.bind (step (programa Γ)))^[contador.length + 1]
      (some (cfg .limpaContador entrada consulta tabela saida contador buffer teste)) =
    some (cfg .leZeros entrada consulta tabela saida [] buffer false) := by
  induction contador generalizing teste with
  | nil => rfl
  | cons a contador ih =>
      rw [show (a :: contador).length + 1 = (contador.length + 1) + 1 by simp,
        Function.iterate_succ_apply]
      change (flip Option.bind (step (programa Γ)))^[contador.length + 1]
        (some (cfg .limpaContador entrada consulta tabela saida contador buffer true)) = _
      exact ih true

/-- Cada zero da resposta acrescenta uma unidade ao contador. -/
private theorem leZeros_eval {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (i : ℕ) (consulta tabela saida : List (TM2ProcuraCodigos.Simbolo Γ))
    (contador : List Unit) (buffer : Option (TM2ProcuraCodigos.Simbolo Γ)) (teste : Bool) :
    (flip Option.bind (step (programa Γ)))^[2 * i + 1]
      (some (cfg .leZeros (List.replicate i (boolBit false)) consulta tabela saida contador buffer teste)) =
    some (cfg .emiteZerosPresente [] consulta tabela saida
      (List.replicate i () ++ contador) none teste) := by
  induction i generalizing contador buffer with
  | zero => rfl
  | succ i ih =>
      rw [show 2 * (i + 1) + 1 = (2 * i + 1) + 1 + 1 by omega,
        Function.iterate_succ_apply, Function.iterate_succ_apply]
      change (flip Option.bind (step (programa Γ)))^[2 * i + 1]
        (some (cfg .leZeros (List.replicate i (boolBit false)) consulta tabela saida
          (() :: contador) (some (boolBit false)) teste)) = _
      simpa [List.replicate_add, List.append_assoc] using
        ih (() :: contador) (some (boolBit false))

private theorem replicate_cons_append {α : Type} (a : α) (i : ℕ) (xs : List α) :
    List.replicate i a ++ a :: xs = a :: (List.replicate i a ++ xs) := by
  induction i with
  | zero => rfl
  | succ i ih => simp [List.replicate_succ, ih, List.append_assoc]

/-- Drenar o contador produz exatamente os zeros da resposta presente. -/
private theorem emiteZeros_eval {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (presente : Bool) (i : ℕ) (consulta tabela saida : List (TM2ProcuraCodigos.Simbolo Γ))
    (buffer : Option (TM2ProcuraCodigos.Simbolo Γ)) (teste : Bool) :
    (flip Option.bind (step (programa Γ)))^[2 * i + 1]
      (some (cfg (if presente then .emiteZerosPresente else .emiteZerosAusente) []
        consulta tabela saida (List.replicate i ()) buffer teste)) =
    some (cfg (if presente then .emiteTruePresente else .emiteTrueAusente) []
      consulta tabela (List.replicate i (boolBit false) ++ saida) [] buffer false) := by
  induction i generalizing saida teste presente with
  | zero => cases presente <;> rfl
  | succ i ih =>
      cases presente with
      | false =>
          rw [show 2 * (i + 1) + 1 = (2 * i + 1) + 1 + 1 by omega,
            Function.iterate_succ_apply, Function.iterate_succ_apply]
          simp only [List.replicate_succ, Bool.false_eq_true, if_false, if_true]
          change (flip Option.bind (step (programa Γ)))^[2 * i + 1]
            (some (cfg .emiteZerosAusente [] consulta tabela (boolBit false :: saida)
              (List.replicate i ()) buffer true)) = _
          simpa [replicate_cons_append] using
            ih false (boolBit false :: saida) true
      | true =>
          rw [show 2 * (i + 1) + 1 = (2 * i + 1) + 1 + 1 by omega,
            Function.iterate_succ_apply, Function.iterate_succ_apply]
          simp only [List.replicate_succ, Bool.false_eq_true, if_false, if_true]
          change (flip Option.bind (step (programa Γ)))^[2 * i + 1]
            (some (cfg .emiteZerosPresente [] consulta tabela (boolBit false :: saida)
              (List.replicate i ()) buffer true)) = _
          simpa [replicate_cons_append] using
            ih true (boolBit false :: saida) true

private theorem emiteTrueAusente_eval {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (consulta tabela saida : List (TM2ProcuraCodigos.Simbolo Γ))
    (buffer : Option (TM2ProcuraCodigos.Simbolo Γ)) (teste : Bool) :
    (flip Option.bind (step (programa Γ)))
      (some (cfg .emiteTrueAusente [] consulta tabela saida [] buffer teste)) =
    some (cfg .emiteFimConsulta [] consulta tabela (boolBit true :: saida) [] buffer teste) := by
  rfl

private theorem emiteTruePresente_eval {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (consulta tabela saida : List (TM2ProcuraCodigos.Simbolo Γ))
    (buffer : Option (TM2ProcuraCodigos.Simbolo Γ)) (teste : Bool) :
    (flip Option.bind (step (programa Γ)))
      (some (cfg .emiteTruePresente [] consulta tabela saida [] buffer teste)) =
    some (cfg .descartaConsulta [] consulta tabela (boolBit true :: saida) [] buffer teste) := by
  rfl

/-- No ramo presente, a consulta não é emitida: ela é integralmente descartada. -/
private theorem descartaConsulta_eval {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (consulta tabela saida : List (TM2ProcuraCodigos.Simbolo Γ))
    (buffer bufferDois : Option (TM2ProcuraCodigos.Simbolo Γ)) (teste : Bool) :
    (flip Option.bind (step (programa Γ)))^[consulta.length + 1]
      (some (cfg .descartaConsulta [] consulta tabela saida [] buffer teste bufferDois)) =
    some (cfg .emiteTabela [] [] tabela saida [] none teste bufferDois) := by
  induction consulta generalizing buffer with
  | nil => rfl
  | cons a consulta ih =>
      rw [show (a :: consulta).length + 1 = (consulta.length + 1) + 1 by simp,
        Function.iterate_succ_apply]
      change (flip Option.bind (step (programa Γ)))^[consulta.length + 1]
        (some (cfg .descartaConsulta [] consulta tabela saida [] (some a) teste bufferDois)) = _
      exact ih (some a)

private theorem emiteFimConsulta_eval {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (consulta tabela saida : List (TM2ProcuraCodigos.Simbolo Γ))
    (buffer : Option (TM2ProcuraCodigos.Simbolo Γ)) (teste : Bool) :
    (flip Option.bind (step (programa Γ)))
      (some (cfg .emiteFimConsulta [] consulta tabela saida [] buffer teste)) =
    some (cfg .emiteConsulta [] consulta tabela (.fimRegistro :: saida) [] buffer teste) := by
  rfl

/-- A consulta guardada invertida é devolvida à saída na ordem original. -/
private theorem emiteConsulta_eval {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (consulta tabela saida : List (TM2ProcuraCodigos.Simbolo Γ))
    (buffer : Option (TM2ProcuraCodigos.Simbolo Γ)) (teste : Bool) :
    (flip Option.bind (step (programa Γ)))^[2 * consulta.length + 1]
      (some (cfg .emiteConsulta [] consulta tabela saida [] buffer teste)) =
    some (cfg .emiteTabela [] [] tabela (consulta.reverse ++ saida) [] none teste) := by
  induction consulta generalizing saida buffer with
  | nil => rfl
  | cons a consulta ih =>
      rw [show 2 * (a :: consulta).length + 1 = (2 * consulta.length + 1) + 1 + 1 by simp; omega,
        Function.iterate_succ_apply, Function.iterate_succ_apply]
      change (flip Option.bind (step (programa Γ)))^[2 * consulta.length + 1]
        (some (cfg .emiteConsulta [] consulta tabela (a :: saida) [] (some a) teste)) = _
      simpa [List.reverse_cons, List.append_assoc] using ih (a :: saida) (some a)

/-- A tabela preservada na segunda pilha é emitida sem alteração. -/
private theorem emiteTabela_eval {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (tabela saida : List (TM2ProcuraCodigos.Simbolo Γ))
    (buffer bufferDois : Option (TM2ProcuraCodigos.Simbolo Γ)) (teste : Bool) :
    (flip Option.bind (step (programa Γ)))^[2 * tabela.length + 1]
      (some (cfg .emiteTabela [] [] tabela saida [] buffer teste bufferDois)) =
    some (cfg .fim [] [] [] (tabela.reverse ++ saida) [] buffer teste) := by
  induction tabela generalizing saida bufferDois with
  | nil => rfl
  | cons a tabela ih =>
      rw [show 2 * (a :: tabela).length + 1 = (2 * tabela.length + 1) + 1 + 1 by simp; omega,
        Function.iterate_succ_apply, Function.iterate_succ_apply]
      change (flip Option.bind (step (programa Γ)))^[2 * tabela.length + 1]
        (some (cfg .emiteTabela [] [] tabela (a :: saida) [] buffer teste (some a))) = _
      simpa [List.reverse_cons, List.append_assoc] using ih (a :: saida) (some a)

private theorem fim_eval {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (saida : List (TM2ProcuraCodigos.Simbolo Γ))
    (buffer : Option (TM2ProcuraCodigos.Simbolo Γ)) (teste : Bool) :
    (flip Option.bind (step (programa Γ)))
      (some (cfg .fim [] [] [] saida [] buffer teste)) =
    some (haltCfg (programa Γ) saida) := by
  rfl

private theorem umaEtapa {α : Type} (F : Option α → Option α) {x y : Option α}
    (h : F x = y) : F^[1] x = y := by simpa

/-- Caminho completo da ausência: acrescenta a consulta e devolve o antigo número de linhas. -/
private theorem respostaAusente_eval {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (linhas : List (List Γ)) (consulta tabela : List (TM2ProcuraCodigos.Simbolo Γ))
    (buffer : Option (TM2ProcuraCodigos.Simbolo Γ)) (teste : Bool) :
    (flip Option.bind (step (programa Γ)))^[
        2 * linhas.length + 2 * consulta.length + 2 * tabela.length + 7]
      (some (cfg .leResposta [boolBit false] consulta tabela []
        (List.replicate linhas.length ()) buffer teste)) =
    some (haltCfg (programa Γ)
      (tabela.reverse ++ consulta.reverse ++ .fimRegistro :: boolBit true ::
        List.replicate linhas.length (boolBit false))) := by
  have h0 := umaEtapa _ (leResposta_ausente (Γ := Γ) consulta tabela []
    (List.replicate linhas.length ()) buffer teste)
  have h1 : (flip Option.bind (step (programa Γ)))^[2 * linhas.length + 1]
      (some (cfg .emiteZerosAusente [] consulta tabela []
        (List.replicate linhas.length ()) (some (boolBit false)) teste)) =
    some (cfg .emiteTrueAusente [] consulta tabela
      (List.replicate linhas.length (boolBit false)) [] (some (boolBit false)) false) := by
    simpa using emiteZeros_eval (Γ := Γ) false linhas.length consulta tabela []
      (some (boolBit false)) teste
  have h2 := umaEtapa _ (emiteTrueAusente_eval (Γ := Γ) consulta tabela
    (List.replicate linhas.length (boolBit false)) (some (boolBit false)) false)
  have h3 := umaEtapa _ (emiteFimConsulta_eval (Γ := Γ) consulta tabela
    (boolBit true :: List.replicate linhas.length (boolBit false))
    (some (boolBit false)) false)
  have h4 := emiteConsulta_eval (Γ := Γ) consulta tabela
    (.fimRegistro :: boolBit true :: List.replicate linhas.length (boolBit false))
    (some (boolBit false)) false
  have h5 := emiteTabela_eval (Γ := Γ) tabela
    (consulta.reverse ++ .fimRegistro :: boolBit true ::
      List.replicate linhas.length (boolBit false)) none none false
  have h6 := umaEtapa _ (fim_eval (Γ := Γ)
    (tabela.reverse ++ (consulta.reverse ++ .fimRegistro :: boolBit true ::
      List.replicate linhas.length (boolBit false))) none false)
  have h01 := compor (flip Option.bind (step (programa Γ))) (n := 1) h0 h1
  have h012 := compor (flip Option.bind (step (programa Γ))) h01 h2
  have h0123 := compor (flip Option.bind (step (programa Γ))) h012 h3
  have h01234 := compor (flip Option.bind (step (programa Γ))) h0123 h4
  have h012345 := compor (flip Option.bind (step (programa Γ))) h01234 h5
  have hAll := compor (flip Option.bind (step (programa Γ))) h012345 h6
  have htempo :
      1 + ((2 * tabela.length + 1) + ((2 * consulta.length + 1) +
        (1 + (1 + ((2 * linhas.length + 1) + 1))))) =
      2 * linhas.length + 2 * consulta.length + 2 * tabela.length + 7 := by omega
  rw [← htempo]
  simpa [List.append_assoc] using hAll

/-- Caminho completo da presença: conserva a tabela e devolve o índice lido. -/
private theorem respostaPresente_eval {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (linhas : List (List Γ)) (i : ℕ) (consulta tabela : List (TM2ProcuraCodigos.Simbolo Γ))
    (buffer : Option (TM2ProcuraCodigos.Simbolo Γ)) (teste : Bool) :
    (flip Option.bind (step (programa Γ)))^[
        linhas.length + 4 * i + consulta.length + 2 * tabela.length + 8]
      (some (cfg .leResposta (boolBit true :: List.replicate i (boolBit false))
        consulta tabela [] (List.replicate linhas.length ()) buffer teste)) =
    some (haltCfg (programa Γ)
      (tabela.reverse ++ boolBit true :: List.replicate i (boolBit false))) := by
  have h0 := umaEtapa _ (leResposta_presente (Γ := Γ) i consulta tabela []
    (List.replicate linhas.length ()) buffer teste)
  have h1 : (flip Option.bind (step (programa Γ)))^[linhas.length + 1]
      (some (cfg .limpaContador (List.replicate i (boolBit false)) consulta tabela []
        (List.replicate linhas.length ()) (some (boolBit true)) teste)) =
    some (cfg .leZeros (List.replicate i (boolBit false)) consulta tabela [] []
      (some (boolBit true)) false) := by
    simpa using limpaContador_eval (Γ := Γ) (List.replicate linhas.length ())
      (List.replicate i (boolBit false)) consulta tabela [] (some (boolBit true)) teste
  have h2 : (flip Option.bind (step (programa Γ)))^[2 * i + 1]
      (some (cfg .leZeros (List.replicate i (boolBit false)) consulta tabela [] []
        (some (boolBit true)) false)) =
    some (cfg .emiteZerosPresente [] consulta tabela [] (List.replicate i ()) none false) := by
    simpa using leZeros_eval (Γ := Γ) i consulta tabela [] [] (some (boolBit true)) false
  have h3 : (flip Option.bind (step (programa Γ)))^[2 * i + 1]
      (some (cfg .emiteZerosPresente [] consulta tabela [] (List.replicate i ()) none false)) =
    some (cfg .emiteTruePresente [] consulta tabela (List.replicate i (boolBit false)) []
      none false) := by
    simpa using emiteZeros_eval (Γ := Γ) true i consulta tabela [] none false
  have h4 := umaEtapa _ (emiteTruePresente_eval (Γ := Γ) consulta tabela
    (List.replicate i (boolBit false)) none false)
  have h45 := descartaConsulta_eval (Γ := Γ) consulta tabela
    (boolBit true :: List.replicate i (boolBit false)) none none false
  have h5 := emiteTabela_eval (Γ := Γ) tabela
    (boolBit true :: List.replicate i (boolBit false)) none none false
  have h6 := umaEtapa _ (fim_eval (Γ := Γ)
    (tabela.reverse ++ boolBit true :: List.replicate i (boolBit false)) none false)
  have h01 := compor (flip Option.bind (step (programa Γ))) (n := 1) h0 h1
  have h012 := compor (flip Option.bind (step (programa Γ))) h01 h2
  have h0123 := compor (flip Option.bind (step (programa Γ))) h012 h3
  have h01234 := compor (flip Option.bind (step (programa Γ))) h0123 h4
  have h012345 := compor (flip Option.bind (step (programa Γ))) h01234 h45
  have h0123456 := compor (flip Option.bind (step (programa Γ))) h012345 h5
  have hAll := compor (flip Option.bind (step (programa Γ))) h0123456 h6
  have htempo :
      1 + ((2 * tabela.length + 1) + ((consulta.length + 1) + (1 + ((2 * i + 1) +
        ((2 * i + 1) + ((List.replicate linhas.length ()).length + 1 + 1)))))) =
      linhas.length + 4 * i + consulta.length + 2 * tabela.length + 8 := by
    simp only [List.length_replicate]
    omega
  rw [← htempo]
  simpa [List.append_assoc] using hAll

/-- Entrada da transdução: consulta, tabela e resposta já produzidas juntas. -/
def entradaInterno {Γ : Type} (q : List Γ) (linhas : List (List Γ)) (r : Option ℕ) :
    List (TM2ProcuraCodigos.Simbolo Γ) :=
  TM2CopiaConsulta.codigoConsulta q ++
    (TM2ProcuraCodigos.codigoTabela linhas ++
      (.separador :: (TM2ProcuraCodigos.codigoResposta r).map TGLExt.boolBit))

/-- Saída: se o nome é novo, sua linha é acrescentada; o índice sempre vem depois. -/
def saidaInterno {Γ : Type} (q : List Γ) (linhas : List (List Γ)) : Option ℕ →
    List (TM2ProcuraCodigos.Simbolo Γ)
  | none =>
      TM2ProcuraCodigos.codigoTabela (linhas ++ [q]) ++
        (TM2ProcuraCodigos.codigoResposta (some linhas.length)).map TGLExt.boolBit
  | some i =>
      TM2ProcuraCodigos.codigoTabela linhas ++
        (TM2ProcuraCodigos.codigoResposta (some i)).map TGLExt.boolBit

/-- Custos exatos dos dois caminhos, incluindo a limpeza das pilhas. -/
def passosInterno {Γ : Type} (q : List Γ) (linhas : List (List Γ)) : Option ℕ → ℕ
  | none => 4 * q.length + 4 * (TM2ProcuraCodigos.codigoTabela linhas).length +
      3 * linhas.length + 9
  | some i => 3 * q.length + 4 * (TM2ProcuraCodigos.codigoTabela linhas).length +
      2 * linhas.length + 4 * i + 10

/-- Execução completa do interning desde a fita produzida pela procura. -/
def interno_run {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (q : List Γ) (linhas : List (List Γ)) (r : Option ℕ) :
    EvalsToInTime (step (programa Γ)) (initialCfg (programa Γ) (entradaInterno q linhas r))
      (some (haltCfg (programa Γ) (saidaInterno q linhas r))) (passosInterno q linhas r) := by
  have h1 := leConsulta_eval (Γ := Γ) q
    (TM2ProcuraCodigos.codigoTabela linhas ++ .separador ::
      (TM2ProcuraCodigos.codigoResposta r).map TGLExt.boolBit) [] [] [] [] none
  have h2 := leTabela_eval (Γ := Γ) linhas
    ((TM2ProcuraCodigos.codigoResposta r).map TGLExt.boolBit)
    (TM2ProcuraCodigos.codigoLinha q).reverse [] [] [] (some .fimRegistro)
  simp only [List.append_nil] at h1 h2
  have h12 := compor (flip Option.bind (step (programa Γ))) h1 h2
  cases r with
  | none =>
      have h3 := respostaAusente_eval (Γ := Γ) linhas
        (TM2ProcuraCodigos.codigoLinha q).reverse
        (TM2ProcuraCodigos.codigoTabela linhas).reverse (some .separador) false
      have hAll := compor (flip Option.bind (step (programa Γ))) h12 h3
      have htempo :
          (2 * linhas.length + 2 * (TM2ProcuraCodigos.codigoLinha q).reverse.length +
            2 * (TM2ProcuraCodigos.codigoTabela linhas).reverse.length + 7) +
            ((2 * (TM2ProcuraCodigos.codigoTabela linhas).length + linhas.length + 1) +
              (2 * q.length + 1)) = passosInterno q linhas none := by
        simp [passosInterno, TM2ProcuraCodigos.codigoLinha]
        omega
      rw [← htempo]
      refine ⟨⟨_, ?_⟩, le_rfl⟩
      simpa [entradaInterno, saidaInterno, cfg, initialCfg, programa,
        TM2CopiaConsulta.codigoConsulta, TM2ProcuraCodigos.codigoResposta,
        TM2ProcuraCodigos.codigoTabela,
        List.map_append, List.append_assoc] using hAll
  | some i =>
      simp [TM2ProcuraCodigos.codigoResposta] at h12
      have h3 := respostaPresente_eval (Γ := Γ) linhas i
        (TM2ProcuraCodigos.codigoLinha q).reverse
        (TM2ProcuraCodigos.codigoTabela linhas).reverse (some .separador) false
      have hAll := compor (flip Option.bind (step (programa Γ))) h12 h3
      have htempo :
          (linhas.length + 4 * i + (TM2ProcuraCodigos.codigoLinha q).reverse.length +
            2 * (TM2ProcuraCodigos.codigoTabela linhas).reverse.length + 8) +
            ((2 * (TM2ProcuraCodigos.codigoTabela linhas).length + linhas.length + 1) +
              (2 * q.length + 1)) = passosInterno q linhas (some i) := by
        simp [passosInterno, TM2ProcuraCodigos.codigoLinha]
        omega
      rw [← htempo]
      refine ⟨⟨_, ?_⟩, le_rfl⟩
      simpa [entradaInterno, saidaInterno, cfg, initialCfg, programa,
        TM2CopiaConsulta.codigoConsulta, TM2ProcuraCodigos.codigoResposta,
        List.append_assoc] using hAll

private theorem tabela_length_ge {Γ : Type} (linhas : List (List Γ)) :
    linhas.length ≤ (TM2ProcuraCodigos.codigoTabela linhas).length := by
  induction linhas with
  | nil => rfl
  | cons linha linhas ih =>
      simp only [TM2ProcuraCodigos.codigoTabela, List.flatMap_cons, List.length_append,
        List.length_cons, TM2ProcuraCodigos.codigoLinha, List.length_map] at ih ⊢
      omega

/-- A transdução final tem relógio linear no comprimento da fita. -/
noncomputable def internoAux_computaEmTempoPolinomial (Γ : Type) [Fintype Γ] [DecidableEq Γ] :
    Turing.TM2ComputableInPolyTime
      (fun p : List Γ × (List (List Γ) × Option ℕ) => entradaInterno p.1 p.2.1 p.2.2) id
      (fun p : List Γ × (List (List Γ) × Option ℕ) => saidaInterno p.1 p.2.1 p.2.2) := by
  let tempo : Polynomial ℕ := 8 * Polynomial.X + 16
  refine
    { tm := compile (programa Γ)
      inputAlphabet := Equiv.refl _
      outputAlphabet := Equiv.refl _
      time := tempo
      outputsFun := ?_ }
  intro p
  rcases p with ⟨q, linhas, r⟩
  have h := compile_evalsToInTime (programa Γ) (interno_run q linhas r)
  simp only [compile, Equiv.refl]
  simp only [List.map_id]
  have hcompiled : Turing.TM2OutputsInTime (compile (programa Γ)) (entradaInterno q linhas r)
      (some (saidaInterno q linhas r)) (passosInterno q linhas r) := by
    simpa [Turing.TM2OutputsInTime, encodeCfg_initialCfg, encodeCfg_haltCfg, Option.map_some] using h
  refine ⟨hcompiled.toEvalsTo, hcompiled.steps_le_m.trans ?_⟩
  have hlinhas := tabela_length_ge linhas
  cases r <;>
    simp [tempo, entradaInterno, passosInterno, TM2CopiaConsulta.codigoConsulta,
      TM2ProcuraCodigos.codigoResposta, TM2ProcuraCodigos.codigoLinha,
      Polynomial.eval_add, Polynomial.eval_mul, Polynomial.eval_X] <;> omega

/-- Codificação do par `(tabela resultante, índice)` devolvido por `internoNo`. -/
def codigoResultadoInterno {n : ℕ} (r : List (No n) × ℕ) :
    List (TM2ProcuraCodigos.Simbolo CircuitSym) :=
  TM2ProcuraCodigos.codigoTabela (r.1.map TM2ProcuraNo.encodeNo) ++
    (TM2ProcuraCodigos.codigoResposta (some r.2)).map TGLExt.boolBit

/-- A saída da fita coincide com o interning funcional nos dois casos. -/
theorem saidaInterno_internoNo {n : ℕ} (no : No n) (t : List (No n)) :
    saidaInterno (TM2ProcuraNo.encodeNo no) (t.map TM2ProcuraNo.encodeNo) (procuraNo no t) =
      codigoResultadoInterno (internoNo no t) := by
  cases h : procuraNo no t with
  | none =>
      simp [saidaInterno, codigoResultadoInterno, internoNo, h, List.map_append]
  | some i =>
      simp [saidaInterno, codigoResultadoInterno, internoNo, h]

/-- `internoNo` inteiro: procura, preserva ou acrescenta a linha e escreve o índice. -/
noncomputable def internoNo_computaEmTempoPolinomial (n : ℕ) :
    Turing.TM2ComputableInPolyTime
      (fun p : No n × List (No n) =>
        TM2ProcuraCodigos.entradaBusca (TM2ProcuraNo.encodeNo p.1)
          (p.2.map TM2ProcuraNo.encodeNo)) id
      (fun p : No n × List (No n) => codigoResultadoInterno (internoNo p.1 p.2)) := by
  let base := ConsultaTabelaResposta.consultaTabelaResposta_computaEmTempoPolinomial n
  let anterior : Turing.TM2ComputableInPolyTime
      (fun p : No n × List (No n) =>
        TM2ProcuraCodigos.entradaBusca (TM2ProcuraNo.encodeNo p.1)
          (p.2.map TM2ProcuraNo.encodeNo))
      (fun t : List CircuitSym × (List (List CircuitSym) × Option ℕ) =>
        entradaInterno t.1 t.2.1 t.2.2)
      (fun p : No n × List (No n) =>
        (TM2ProcuraNo.encodeNo p.1, p.2.map TM2ProcuraNo.encodeNo, procuraNo p.1 p.2)) := by
    refine
      { tm := base.tm
        inputAlphabet := base.inputAlphabet
        outputAlphabet := base.outputAlphabet
        time := base.time
        outputsFun := ?_ }
    intro p
    simpa [entradaInterno] using base.outputsFun p
  let aux := internoAux_computaEmTempoPolinomial CircuitSym
  let total := Classical.choice
    (Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch anterior aux)
  simpa only [Function.comp_def, saidaInterno_internoNo] using total

end TGLExt.InternoNaFita


namespace TGLExt.PreparaBinarioNaFita

open StateTransition
open CLRS.Chapter34
open CLRS.Chapter34.Turing.PolyBuilder
open TGLExt.ODAGDaEliminacao

/-- Controle do preparador de um nó `E` ou `OU` a partir de dois IDs e uma tabela. -/
inductive Rotulo where
  | carrega | tabela | tabelaNo (s : TM2ProcuraCodigos.Simbolo CircuitSym)
  | separador | fimConsulta | carregaB | carregaBNo (s : TM2ProcuraCodigos.Simbolo CircuitSym)
  | carregaA | tag | emiteA | emiteANo (s : TM2ProcuraCodigos.Simbolo CircuitSym)
  | emiteB | emiteBNo (s : TM2ProcuraCodigos.Simbolo CircuitSym) | fim
  deriving DecidableEq, Fintype

/-- As duas reversões dos IDs e da tabela são feitas explicitamente nas pilhas. -/
noncomputable def programa (conjuncao : Bool) :
    Program (TM2ProcuraCodigos.Simbolo CircuitSym) (TM2ProcuraCodigos.Simbolo CircuitSym) where
  Label := Rotulo
  main := .carrega
  op
    | .carrega => .moveInputWork₁ .tabela fun _ => .carrega
    | .tabela => .popWork₁ .fim fun s =>
        if s = .separador then .separador else .tabelaNo s
    | .tabelaNo s => .pushOutput s .tabela
    | .separador => .pushOutput .separador .fimConsulta
    | .fimConsulta => .pushOutput .fimRegistro .carregaB
    | .carregaB => .popWork₁ .fim fun s =>
        if s = .fimRegistro then .carregaA else .carregaBNo s
    | .carregaBNo s => .pushWork₂ s .carregaB
    | .carregaA => .moveWork₁Input .tag fun _ => .carregaA
    | .tag => .pushOutput (.dado (if conjuncao then .andMark else .orMark)) .emiteA
    | .emiteA => .popInput .emiteB fun s => .emiteANo s
    | .emiteANo s => .pushOutput s .emiteA
    | .emiteB => .popWork₂ .fim fun s => .emiteBNo s
    | .emiteBNo s => .pushOutput s .emiteB
    | .fim => .halt

/-- Configuração com entrada, duas pilhas, saída e dois buffers explícitos. -/
noncomputable def cfg (conjuncao : Bool) (rotulo : Rotulo)
    (entrada : List (TM2ProcuraCodigos.Simbolo CircuitSym))
    (trabalhoA trabalhoB : List (TM2ProcuraCodigos.Simbolo CircuitSym) := [])
    (saida : List (TM2ProcuraCodigos.Simbolo CircuitSym) := [])
    (bufferA bufferB : Option (TM2ProcuraCodigos.Simbolo CircuitSym) := none) :
    BuilderCfg (programa conjuncao) :=
  { initialCfg (programa conjuncao) entrada with
    label := some rotulo
    buffer₁ := bufferA
    buffer₂ := bufferB
    work₁ := trabalhoA
    work₂ := trabalhoB
    output := saida }

/-- Entrada: `encNat a`, marca, `encNat b`, separador e tabela. -/
def entradaPrepara (a b : ℕ) (linhas : List (List CircuitSym)) :
    List (TM2ProcuraCodigos.Simbolo CircuitSym) :=
  TM2ProcuraCodigos.codigoLinha (encNat a) ++ .fimRegistro ::
    (TM2ProcuraCodigos.codigoLinha (encNat b) ++ .separador ::
      TM2ProcuraCodigos.codigoTabela linhas)

/-- Custo exato previsto, em função dos dois IDs e do tamanho da tabela. -/
def passosPrepara (a b : ℕ) (linhas : List (List CircuitSym)) : ℕ :=
  4 * a + 5 * b + 3 * (TM2ProcuraCodigos.codigoTabela linhas).length + 21

/-- A carga inicial guarda a entrada invertida na primeira pilha. -/
private theorem carrega_eval (conjuncao : Bool)
    (entrada trabalhoA trabalhoB saida : List (TM2ProcuraCodigos.Simbolo CircuitSym))
    (bufferA bufferB : Option (TM2ProcuraCodigos.Simbolo CircuitSym)) :
    (flip Option.bind (step (programa conjuncao)))^[entrada.length + 1]
      (some (cfg conjuncao .carrega entrada trabalhoA trabalhoB saida bufferA bufferB)) =
    some (cfg conjuncao .tabela [] (entrada.reverse ++ trabalhoA) trabalhoB saida none bufferB) := by
  induction entrada generalizing trabalhoA bufferA with
  | nil => rfl
  | cons a entrada ih =>
      rw [show (a :: entrada).length + 1 = (entrada.length + 1) + 1 by simp,
        Function.iterate_succ_apply]
      change (flip Option.bind (step (programa conjuncao)))^[entrada.length + 1]
        (some (cfg conjuncao .carrega entrada (a :: trabalhoA) trabalhoB saida (some a) bufferB)) = _
      simpa [List.reverse_cons, List.append_assoc] using ih (a :: trabalhoA) (some a)

/-- Até o separador, a cauda da primeira pilha é emitida, invertendo-a na saída. -/
private theorem tabela_eval (conjuncao : Bool)
    (tabela resto trabalhoB saida : List (TM2ProcuraCodigos.Simbolo CircuitSym))
    (bufferA bufferB : Option (TM2ProcuraCodigos.Simbolo CircuitSym))
    (hsem : ∀ s ∈ tabela, s ≠ .separador) :
    (flip Option.bind (step (programa conjuncao)))^[2 * tabela.length + 1]
      (some (cfg conjuncao .tabela [] (tabela ++ .separador :: resto) trabalhoB saida
        bufferA bufferB)) =
    some (cfg conjuncao .separador [] resto trabalhoB (tabela.reverse ++ saida)
      (some .separador) bufferB) := by
  induction tabela generalizing saida bufferA with
  | nil => rfl
  | cons a tabela ih =>
      have ha : a ≠ .separador := hsem a (by simp)
      have htail : ∀ s ∈ tabela, s ≠ .separador :=
        fun s hs => hsem s (List.mem_cons_of_mem _ hs)
      rw [show 2 * (a :: tabela).length + 1 = (2 * tabela.length + 1) + 1 + 1 by simp; omega,
        Function.iterate_succ_apply, Function.iterate_succ_apply]
      have hstep :
          (flip Option.bind (step (programa conjuncao)))
            ((flip Option.bind (step (programa conjuncao)))
              (some (cfg conjuncao .tabela [] (a :: tabela ++ .separador :: resto)
                trabalhoB saida bufferA bufferB))) =
          some (cfg conjuncao .tabela [] (tabela ++ .separador :: resto) trabalhoB
            (a :: saida) (some a) bufferB) := by
        simp [step, stepOp, cfg, programa, initialCfg, flip, Option.bind, ha]
      rw [hstep]
      simpa [List.reverse_cons, List.append_assoc] using
        ih (a :: saida) (some a) htail

private theorem separador_eval (conjuncao : Bool)
    (resto trabalhoB saida : List (TM2ProcuraCodigos.Simbolo CircuitSym))
    (bufferA bufferB : Option (TM2ProcuraCodigos.Simbolo CircuitSym)) :
    (flip Option.bind (step (programa conjuncao)))
      (some (cfg conjuncao .separador [] resto trabalhoB saida bufferA bufferB)) =
    some (cfg conjuncao .fimConsulta [] resto trabalhoB (.separador :: saida) bufferA bufferB) := by
  rfl

private theorem fimConsulta_eval (conjuncao : Bool)
    (resto trabalhoB saida : List (TM2ProcuraCodigos.Simbolo CircuitSym))
    (bufferA bufferB : Option (TM2ProcuraCodigos.Simbolo CircuitSym)) :
    (flip Option.bind (step (programa conjuncao)))
      (some (cfg conjuncao .fimConsulta [] resto trabalhoB saida bufferA bufferB)) =
    some (cfg conjuncao .carregaB [] resto trabalhoB (.fimRegistro :: saida) bufferA bufferB) := by
  rfl

/-- O segundo ID é transferido até sua marca inicial, sem copiar essa marca. -/
private theorem carregaB_eval (conjuncao : Bool) (bloco : List CircuitSym)
    (resto trabalhoB saida : List (TM2ProcuraCodigos.Simbolo CircuitSym))
    (bufferA bufferB : Option (TM2ProcuraCodigos.Simbolo CircuitSym)) :
    (flip Option.bind (step (programa conjuncao)))^[2 * bloco.length + 1]
      (some (cfg conjuncao .carregaB []
        (TM2ProcuraCodigos.codigoLinha bloco ++ .fimRegistro :: resto) trabalhoB saida
        bufferA bufferB)) =
    some (cfg conjuncao .carregaA [] resto
      ((TM2ProcuraCodigos.codigoLinha bloco).reverse ++ trabalhoB) saida
      (some .fimRegistro) bufferB) := by
  induction bloco generalizing trabalhoB bufferA with
  | nil => rfl
  | cons a bloco ih =>
      rw [show 2 * (a :: bloco).length + 1 = (2 * bloco.length + 1) + 1 + 1 by simp; omega,
        Function.iterate_succ_apply, Function.iterate_succ_apply]
      change (flip Option.bind (step (programa conjuncao)))^[2 * bloco.length + 1]
        (some (cfg conjuncao .carregaB [] (TM2ProcuraCodigos.codigoLinha bloco ++
          .fimRegistro :: resto) (.dado a :: trabalhoB) saida (some (.dado a)) bufferB)) = _
      simpa [TM2ProcuraCodigos.codigoLinha, List.reverse_cons, List.append_assoc] using
        ih (.dado a :: trabalhoB) (some (.dado a))

/-- A primeira pilha vazia devolve o primeiro ID à entrada, na ordem original. -/
private theorem carregaA_eval (conjuncao : Bool)
    (entrada trabalhoA trabalhoB saida : List (TM2ProcuraCodigos.Simbolo CircuitSym))
    (bufferA bufferB : Option (TM2ProcuraCodigos.Simbolo CircuitSym)) :
    (flip Option.bind (step (programa conjuncao)))^[trabalhoA.length + 1]
      (some (cfg conjuncao .carregaA entrada trabalhoA trabalhoB saida bufferA bufferB)) =
    some (cfg conjuncao .tag (trabalhoA.reverse ++ entrada) [] trabalhoB saida none bufferB) := by
  induction trabalhoA generalizing entrada bufferA with
  | nil => rfl
  | cons a trabalhoA ih =>
      rw [show (a :: trabalhoA).length + 1 = (trabalhoA.length + 1) + 1 by simp,
        Function.iterate_succ_apply]
      change (flip Option.bind (step (programa conjuncao)))^[trabalhoA.length + 1]
        (some (cfg conjuncao .carregaA (a :: entrada) trabalhoA trabalhoB saida (some a) bufferB)) = _
      simpa [List.reverse_cons, List.append_assoc] using ih (a :: entrada) (some a)

private theorem tag_eval (conjuncao : Bool)
    (entrada trabalhoB saida : List (TM2ProcuraCodigos.Simbolo CircuitSym))
    (bufferA bufferB : Option (TM2ProcuraCodigos.Simbolo CircuitSym)) :
    (flip Option.bind (step (programa conjuncao)))
      (some (cfg conjuncao .tag entrada [] trabalhoB saida bufferA bufferB)) =
    some (cfg conjuncao .emiteA entrada [] trabalhoB
      (.dado (if conjuncao then .andMark else .orMark) :: saida) bufferA bufferB) := by
  rfl

/-- O primeiro ID é emitido da entrada, em ordem reversa na pilha de saída. -/
private theorem emiteA_eval (conjuncao : Bool)
    (entrada trabalhoB saida : List (TM2ProcuraCodigos.Simbolo CircuitSym))
    (bufferA bufferB : Option (TM2ProcuraCodigos.Simbolo CircuitSym)) :
    (flip Option.bind (step (programa conjuncao)))^[2 * entrada.length + 1]
      (some (cfg conjuncao .emiteA entrada [] trabalhoB saida bufferA bufferB)) =
    some (cfg conjuncao .emiteB [] [] trabalhoB (entrada.reverse ++ saida) none bufferB) := by
  induction entrada generalizing saida bufferA with
  | nil => rfl
  | cons a entrada ih =>
      rw [show 2 * (a :: entrada).length + 1 = (2 * entrada.length + 1) + 1 + 1 by simp; omega,
        Function.iterate_succ_apply, Function.iterate_succ_apply]
      change (flip Option.bind (step (programa conjuncao)))^[2 * entrada.length + 1]
        (some (cfg conjuncao .emiteA entrada [] trabalhoB (a :: saida) (some a) bufferB)) = _
      simpa [List.reverse_cons, List.append_assoc] using ih (a :: saida) (some a)

/-- O segundo ID é emitido da segunda pilha e termina com os buffers vazios. -/
private theorem emiteB_eval (conjuncao : Bool)
    (trabalhoB saida : List (TM2ProcuraCodigos.Simbolo CircuitSym))
    (bufferA bufferB : Option (TM2ProcuraCodigos.Simbolo CircuitSym)) :
    (flip Option.bind (step (programa conjuncao)))^[2 * trabalhoB.length + 1]
      (some (cfg conjuncao .emiteB [] [] trabalhoB saida bufferA bufferB)) =
    some (cfg conjuncao .fim [] [] [] (trabalhoB.reverse ++ saida) bufferA none) := by
  induction trabalhoB generalizing saida bufferB with
  | nil => rfl
  | cons a trabalhoB ih =>
      rw [show 2 * (a :: trabalhoB).length + 1 = (2 * trabalhoB.length + 1) + 1 + 1 by simp; omega,
        Function.iterate_succ_apply, Function.iterate_succ_apply]
      change (flip Option.bind (step (programa conjuncao)))^[2 * trabalhoB.length + 1]
        (some (cfg conjuncao .emiteB [] [] trabalhoB (a :: saida) bufferA (some a))) = _
      simpa [List.reverse_cons, List.append_assoc] using ih (a :: saida) (some a)

private theorem fim_eval (conjuncao : Bool) (saida : List (TM2ProcuraCodigos.Simbolo CircuitSym)) :
    (flip Option.bind (step (programa conjuncao)))
      (some (cfg conjuncao .fim [] [] [] saida)) =
    some (haltCfg (programa conjuncao) saida) := by
  rfl

private theorem codigoTabela_semSeparador (linhas : List (List CircuitSym)) :
    ∀ s ∈ TM2ProcuraCodigos.codigoTabela linhas, s ≠ .separador := by
  induction linhas with
  | nil => simp [TM2ProcuraCodigos.codigoTabela]
  | cons linha linhas ih =>
      intro s hs
      simp only [TM2ProcuraCodigos.codigoTabela, List.flatMap_cons, List.mem_append] at hs
      rcases hs with hs | hs
      · simp only [TM2ProcuraCodigos.codigoLinha, List.mem_append, List.mem_map,
          List.mem_singleton] at hs
        rcases hs with hs | hs
        · obtain ⟨a, _, rfl⟩ := hs
          simp
        · subst s
          simp
      · exact ih s hs

private theorem compor {α : Type} (F : Option α → Option α) {n m : ℕ} {x y z : Option α}
    (hxy : F^[n] x = y) (hyz : F^[m] y = z) : F^[m + n] x = z := by
  rw [Function.iterate_add_apply, hxy, hyz]

private theorem umaEtapa {α : Type} (F : Option α → Option α) {x y : Option α}
    (h : F x = y) : F^[1] x = y := by simpa

private theorem encodeNo_operador {n : ℕ} (conjuncao : Bool) (a b : ℕ) :
    TM2ProcuraNo.encodeNo (if conjuncao then No.e (n := n) a b else No.ou (n := n) a b) =
      (if conjuncao then CircuitSym.andMark else CircuitSym.orMark) :: (encNat a ++ encNat b) := by
  cases conjuncao <;> rfl

/-- Execução completa do preparador, do formato binário à entrada de `internoNo`. -/
def prepara_run {n : ℕ} (conjuncao : Bool) (a b : ℕ) (linhas : List (List CircuitSym)) :
    EvalsToInTime (step (programa conjuncao))
      (initialCfg (programa conjuncao) (entradaPrepara a b linhas))
      (some (haltCfg (programa conjuncao)
        (TM2ProcuraCodigos.entradaBusca
          (TM2ProcuraNo.encodeNo (if conjuncao then No.e (n := n) a b else No.ou (n := n) a b)) linhas)))
      (passosPrepara a b linhas) := by
  have h1 := carrega_eval conjuncao (entradaPrepara a b linhas) [] [] [] none none
  simp only [entradaPrepara, TM2ProcuraCodigos.codigoLinha, List.reverse_append,
    List.reverse_cons, List.reverse_reverse, List.append_nil, List.map_reverse,
    List.append_assoc] at h1
  have h2 := tabela_eval conjuncao (TM2ProcuraCodigos.codigoTabela linhas).reverse
    ((TM2ProcuraCodigos.codigoLinha (encNat b)).reverse ++ .fimRegistro ::
      (TM2ProcuraCodigos.codigoLinha (encNat a)).reverse) [] [] none none
    (fun s hs => codigoTabela_semSeparador linhas s (by simpa using hs))
  have h3 := umaEtapa _ (separador_eval conjuncao
    ((TM2ProcuraCodigos.codigoLinha (encNat b)).reverse ++ .fimRegistro ::
      (TM2ProcuraCodigos.codigoLinha (encNat a)).reverse) []
    (TM2ProcuraCodigos.codigoTabela linhas) (some .separador) none)
  have h4 := umaEtapa _ (fimConsulta_eval conjuncao
    ((TM2ProcuraCodigos.codigoLinha (encNat b)).reverse ++ .fimRegistro ::
      (TM2ProcuraCodigos.codigoLinha (encNat a)).reverse) []
    (.separador :: TM2ProcuraCodigos.codigoTabela linhas) (some .separador) none)
  have h5 := carregaB_eval conjuncao (encNat b).reverse
    ((TM2ProcuraCodigos.codigoLinha (encNat a)).reverse) []
    (.fimRegistro :: .separador :: TM2ProcuraCodigos.codigoTabela linhas)
    (some .separador) none
  have h6 := carregaA_eval conjuncao [] (TM2ProcuraCodigos.codigoLinha (encNat a)).reverse
    (TM2ProcuraCodigos.codigoLinha (encNat b))
    (.fimRegistro :: .separador :: TM2ProcuraCodigos.codigoTabela linhas)
    (some .fimRegistro) none
  have h7 := umaEtapa _ (tag_eval conjuncao (TM2ProcuraCodigos.codigoLinha (encNat a))
    (TM2ProcuraCodigos.codigoLinha (encNat b))
    (.fimRegistro :: .separador :: TM2ProcuraCodigos.codigoTabela linhas) none none)
  have h8 := emiteA_eval conjuncao (TM2ProcuraCodigos.codigoLinha (encNat a))
    (TM2ProcuraCodigos.codigoLinha (encNat b))
    (.dado (if conjuncao then .andMark else .orMark) :: .fimRegistro :: .separador ::
      TM2ProcuraCodigos.codigoTabela linhas) none none
  have h9 := emiteB_eval conjuncao (TM2ProcuraCodigos.codigoLinha (encNat b))
    ((TM2ProcuraCodigos.codigoLinha (encNat a)).reverse ++
      .dado (if conjuncao then .andMark else .orMark) :: .fimRegistro :: .separador ::
        TM2ProcuraCodigos.codigoTabela linhas) none none
  have h10 := umaEtapa _ (fim_eval conjuncao
    ((TM2ProcuraCodigos.codigoLinha (encNat b)).reverse ++
      ((TM2ProcuraCodigos.codigoLinha (encNat a)).reverse ++
        .dado (if conjuncao then .andMark else .orMark) :: .fimRegistro :: .separador ::
          TM2ProcuraCodigos.codigoTabela linhas)))
  simp only [TM2ProcuraCodigos.codigoLinha, List.map_reverse, List.reverse_reverse,
    List.append_nil] at h1 h2 h3 h4 h5 h6 h7 h8 h9 h10
  have h12 := compor (flip Option.bind (step (programa conjuncao))) h1 h2
  have h123 := compor (flip Option.bind (step (programa conjuncao))) h12 h3
  have h1234 := compor (flip Option.bind (step (programa conjuncao))) h123 h4
  have h12345 := compor (flip Option.bind (step (programa conjuncao))) h1234 h5
  have h123456 := compor (flip Option.bind (step (programa conjuncao))) h12345 h6
  have h1234567 := compor (flip Option.bind (step (programa conjuncao))) h123456 h7
  have h12345678 := compor (flip Option.bind (step (programa conjuncao))) h1234567 h8
  have h123456789 := compor (flip Option.bind (step (programa conjuncao))) h12345678 h9
  have hAll := compor (flip Option.bind (step (programa conjuncao))) h123456789 h10
  have htempo :
      1 + (2 * (List.map TM2ProcuraCodigos.Simbolo.dado (encNat b)).length + 1 +
        (2 * (List.map TM2ProcuraCodigos.Simbolo.dado (encNat a)).length + 1 +
          (1 + ((List.map TM2ProcuraCodigos.Simbolo.dado (encNat a)).reverse.length + 1 +
            (2 * (encNat b).reverse.length + 1 + (1 + (1 +
              (2 * (TM2ProcuraCodigos.codigoTabela linhas).reverse.length + 1 +
                ((entradaPrepara a b linhas).length + 1))))))))) =
      passosPrepara a b linhas := by
    simp [passosPrepara, entradaPrepara, TM2ProcuraCodigos.codigoLinha, encNat]
    omega
  rw [← htempo]
  refine ⟨⟨_, ?_⟩, le_rfl⟩
  change (flip Option.bind (step (programa conjuncao)))^[_]
    (some (cfg conjuncao .carrega (entradaPrepara a b linhas))) = _
  simpa only [entradaPrepara, TM2ProcuraCodigos.entradaBusca, TM2ProcuraCodigos.codigoLinha,
    encodeNo_operador, List.reverse_append, List.reverse_cons, List.reverse_reverse,
    List.map_append, List.map_reverse, List.map_cons, List.map_nil,
    List.singleton_append, List.append_assoc] using hAll

/-- O preparador de um operador fixo tem uma TM2 polinomial com saída tipada. -/
noncomputable def preparaFixo_computaEmTempoPolinomial (n : ℕ) (conjuncao : Bool) :
    Turing.TM2ComputableInPolyTime
      (fun p : ℕ × (ℕ × List (No n)) =>
        entradaPrepara p.1 p.2.1 (p.2.2.map TM2ProcuraNo.encodeNo))
      (fun q : No n × List (No n) =>
        TM2ProcuraCodigos.entradaBusca (TM2ProcuraNo.encodeNo q.1)
          (q.2.map TM2ProcuraNo.encodeNo))
      (fun p : ℕ × (ℕ × List (No n)) =>
        (if conjuncao then No.e p.1 p.2.1 else No.ou p.1 p.2.1, p.2.2)) := by
  let tempo : Polynomial ℕ := 5 * Polynomial.X + 1
  refine
    { tm := compile (programa conjuncao)
      inputAlphabet := Equiv.refl _
      outputAlphabet := Equiv.refl _
      time := tempo
      outputsFun := ?_ }
  intro p
  rcases p with ⟨a, b, t⟩
  have h := compile_evalsToInTime (programa conjuncao)
    (prepara_run (n := n) conjuncao a b (t.map TM2ProcuraNo.encodeNo))
  simp only [compile, Equiv.refl]
  simp only [List.map_id]
  have hcompiled : Turing.TM2OutputsInTime (compile (programa conjuncao))
      (entradaPrepara a b (t.map TM2ProcuraNo.encodeNo))
      (some (TM2ProcuraCodigos.entradaBusca
        (TM2ProcuraNo.encodeNo (if conjuncao then No.e (n := n) a b else No.ou (n := n) a b))
        (t.map TM2ProcuraNo.encodeNo)))
      (passosPrepara a b (t.map TM2ProcuraNo.encodeNo)) := by
    simpa [Turing.TM2OutputsInTime, encodeCfg_initialCfg, encodeCfg_haltCfg, Option.map_some] using h
  refine ⟨hcompiled.toEvalsTo, hcompiled.steps_le_m.trans ?_⟩
  simp [tempo, entradaPrepara, passosPrepara, TM2ProcuraCodigos.codigoLinha, encNat,
    Polynomial.eval_add, Polynomial.eval_mul, Polynomial.eval_X]
  omega

/-- A operação binária não canônica: prepara o nó e executa o interning. -/
def internoBinarioFixo {n : ℕ} (conjuncao : Bool) (a b : ℕ) (t : List (No n)) :
    List (No n) × ℕ :=
  internoNo (if conjuncao then No.e a b else No.ou a b) t

/-- Preparador e interning formam uma única operação TM2 polinomial. -/
noncomputable def internoBinarioFixo_computaEmTempoPolinomial (n : ℕ) (conjuncao : Bool) :
    Turing.TM2ComputableInPolyTime
      (fun p : ℕ × (ℕ × List (No n)) =>
        entradaPrepara p.1 p.2.1 (p.2.2.map TM2ProcuraNo.encodeNo)) id
      (fun p : ℕ × (ℕ × List (No n)) =>
        InternoNaFita.codigoResultadoInterno (internoBinarioFixo conjuncao p.1 p.2.1 p.2.2)) := by
  let prepara := preparaFixo_computaEmTempoPolinomial n conjuncao
  let intern := InternoNaFita.internoNo_computaEmTempoPolinomial n
  let total := Classical.choice
    (Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch prepara intern)
  simpa only [Function.comp_def, internoBinarioFixo] using total

end TGLExt.PreparaBinarioNaFita


namespace TGLExt.IdsIguaisNaFita

open StateTransition
open CLRS.Chapter34
open CLRS.Chapter34.Turing.PolyBuilder
open TGLExt.ODAGDaEliminacao
open TGLExt.PreparaBinarioNaFita

abbrev Sym := TM2ProcuraCodigos.Simbolo CircuitSym

/-- Controle da comparação de dois números unários terminados. -/
inductive Rotulo where
  | leA | aNo (s : Sym) | leB | bNo (s : Sym)
  | compara | zeroA | restA | drenaA | drenaB
  | emite (b : Bool) | limpa | fim
  deriving DecidableEq, Fintype

/-- Conta os argumentos dos dois IDs, compara os contadores e limpa todo o estado. -/
noncomputable def programa : Program Sym Bool where
  Label := Rotulo
  main := .leA
  op
    | .leA => .popInput .fim fun s => if s = .fimRegistro then .leB else .aNo s
    | .aNo s => if s = .dado .argMark then .inc₁ .leA else .jump .leA
    | .leB => .popInput .fim fun s => if s = .separador then .compara else .bNo s
    | .bNo s => if s = .dado .argMark then .inc₂ .leB else .jump .leB
    | .compara => .dec₁ .zeroA .restA
    | .zeroA => .dec₂ (.emite true) .drenaB
    | .restA => .dec₂ .drenaA .compara
    | .drenaA => .dec₁ (.emite false) .drenaA
    | .drenaB => .dec₂ (.emite false) .drenaB
    | .emite b => .pushOutput b .limpa
    | .limpa => .popInput .fim fun _ => .limpa
    | .fim => .halt

/-- Configuração com os dois contadores unários e a saída booleana. -/
noncomputable def cfg (rotulo : Rotulo) (entrada : List Sym) (saida : List Bool := [])
    (contadorA contadorB : List Unit := []) (buffer : Option Sym := none)
    (teste : Bool := false) : BuilderCfg programa :=
  { initialCfg programa entrada with
    label := some rotulo
    buffer₁ := buffer
    test := teste
    output := saida
    counter₁ := contadorA
    counter₂ := contadorB }

private theorem compor {α : Type} (F : Option α → Option α) {n m : ℕ} {x y z : Option α}
    (hxy : F^[n] x = y) (hyz : F^[m] y = z) : F^[m + n] x = z := by
  rw [Function.iterate_add_apply, hxy, hyz]

/-- A limpeza da entrada não altera a resposta nem os contadores vazios. -/
private theorem limpa_eval (R : List Sym) (saida : List Bool) (buffer : Option Sym) :
    (flip Option.bind (step programa))^[R.length + 1]
      (some (cfg .limpa R saida [] [] buffer)) =
    some (cfg .fim [] saida [] []) := by
  induction R generalizing buffer with
  | nil => rfl
  | cons a R ih =>
      rw [show (a :: R).length + 1 = (R.length + 1) + 1 by simp,
        Function.iterate_succ_apply]
      exact ih (some a)

/-- Emissão, limpeza e parada custam |R|+3 passos. -/
private theorem termina_eval (b : Bool) (R : List Sym) (buffer : Option Sym) :
    (flip Option.bind (step programa))^[R.length + 3]
      (some (cfg (.emite b) R [] [] [] buffer)) =
    some (haltCfg programa [b]) := by
  have h1 : (flip Option.bind (step programa))^[1]
      (some (cfg (.emite b) R [] [] [] buffer)) =
      some (cfg .limpa R [b] [] [] buffer) := by rfl
  have hL := limpa_eval R [b] buffer
  have hF : (flip Option.bind (step programa))^[1]
      (some (cfg .fim [] [b] [] [])) = some (haltCfg programa [b]) := by rfl
  have h := compor (flip Option.bind (step programa)) (compor (flip Option.bind (step programa)) h1 hL) hF
  have ht : R.length + 3 = 1 + ((R.length + 1) + 1) := by omega
  rw [ht]
  simpa [cfg, initialCfg, programa] using h

/-- Drenar o primeiro contador termina em falso. -/
private theorem drenaA_eval (a : ℕ) (R : List Sym) (buffer : Option Sym) (teste : Bool) :
    (flip Option.bind (step programa))^[a + 1]
      (some (cfg .drenaA R [] (List.replicate a ()) [] buffer teste)) =
    some (cfg (.emite false) R [] [] [] buffer) := by
  induction a generalizing teste with
  | zero => rfl
  | succ a ih =>
      rw [show a + 1 + 1 = (a + 1) + 1 by omega, Function.iterate_succ_apply]
      exact ih true

/-- Drenar o segundo contador termina em falso. -/
private theorem drenaB_eval (b : ℕ) (R : List Sym) (buffer : Option Sym) (teste : Bool) :
    (flip Option.bind (step programa))^[b + 1]
      (some (cfg .drenaB R [] [] (List.replicate b ()) buffer teste)) =
    some (cfg (.emite false) R [] [] [] buffer) := by
  induction b generalizing teste with
  | zero => rfl
  | succ b ih =>
      rw [show b + 1 + 1 = (b + 1) + 1 by omega, Function.iterate_succ_apply]
      exact ih true

/-- A comparação com drenagem custa exatamente a+b+2 e deixa os contadores vazios. -/
private theorem compara_eval (a b : ℕ) (R : List Sym) (buffer : Option Sym) (teste : Bool) :
    (flip Option.bind (step programa))^[a + b + 2]
      (some (cfg .compara R [] (List.replicate a ()) (List.replicate b ()) buffer teste)) =
    some (cfg (.emite (decide (a = b))) R [] [] [] buffer) := by
  induction a generalizing b teste with
  | zero =>
      cases b with
      | zero => rfl
      | succ b =>
          have h2 : (flip Option.bind (step programa))^[2]
              (some (cfg .compara R [] [] (List.replicate (b + 1) ()) buffer teste)) =
              some (cfg .drenaB R [] [] (List.replicate b ()) buffer true) := by
            simp [step, stepOp, cfg, programa, initialCfg, flip, Option.bind, List.replicate_succ]
          have h := compor (flip Option.bind (step programa)) h2 (drenaB_eval b R buffer true)
          simpa using h
  | succ a ih =>
      cases b with
      | zero =>
          have h2 : (flip Option.bind (step programa))^[2]
              (some (cfg .compara R [] (List.replicate (a + 1) ()) [] buffer teste)) =
              some (cfg .drenaA R [] (List.replicate a ()) [] buffer) := by rfl
          have h := compor (flip Option.bind (step programa)) h2 (drenaA_eval a R buffer false)
          simpa using h
      | succ b =>
          have h2 : (flip Option.bind (step programa))^[2]
              (some (cfg .compara R [] (List.replicate (a + 1) ())
                (List.replicate (b + 1) ()) buffer teste)) =
              some (cfg .compara R [] (List.replicate a ()) (List.replicate b ()) buffer true) := by
            simp [step, stepOp, cfg, programa, initialCfg, flip, Option.bind, List.replicate_succ]
          have h := compor (flip Option.bind (step programa)) h2 (ih b true)
          have ht : a + 1 + (b + 1) + 2 = (a + b + 2) + 2 := by omega
          rw [ht]
          simpa using h

/-- A carga do primeiro ID acrescenta a unidades ao contador, em 2a+3 passos. -/
private theorem carregaA_eval (a base : ℕ) (B : List Sym) (buffer : Option Sym) :
    (flip Option.bind (step programa))^[2 * a + 3]
      (some (cfg .leA
        (TM2ProcuraCodigos.codigoLinha (encNat a) ++ .fimRegistro :: B)
        [] (List.replicate base ()) [] buffer)) =
    some (cfg .leB B [] (List.replicate (base + a) ()) [] (some .fimRegistro)) := by
  induction a generalizing base buffer with
  | zero => rfl
  | succ a ih =>
      simp only [encNat, List.replicate_succ, TM2ProcuraCodigos.codigoLinha,
        List.map_cons, List.map_nil, List.cons_append]
      rw [show 2 * (a + 1) + 3 = (2 * a + 3) + 1 + 1 by omega,
        Function.iterate_succ_apply, Function.iterate_succ_apply]
      change (flip Option.bind (step programa))^[2 * a + 3]
        (some (cfg .leA (TM2ProcuraCodigos.codigoLinha (encNat a) ++ .fimRegistro :: B)
          [] (() :: List.replicate base ()) [] (some (.dado .argMark)))) = _
      have hc : (() :: List.replicate base ()) = List.replicate (base + 1) () := by
        rw [List.replicate_succ]
      rw [hc]
      simpa only [Nat.add_assoc, Nat.add_comm 1 a] using ih (base + 1) (some (.dado .argMark))

/-- A carga do segundo ID acrescenta b unidades ao segundo contador, em 2b+3 passos. -/
private theorem carregaB_eval (b base a : ℕ) (R : List Sym) (buffer : Option Sym) :
    (flip Option.bind (step programa))^[2 * b + 3]
      (some (cfg .leB (TM2ProcuraCodigos.codigoLinha (encNat b) ++ .separador :: R)
        [] (List.replicate a ()) (List.replicate base ()) buffer)) =
    some (cfg .compara R [] (List.replicate a ()) (List.replicate (base + b) ())
      (some .separador)) := by
  induction b generalizing base buffer with
  | zero => rfl
  | succ b ih =>
      simp only [encNat, List.replicate_succ, TM2ProcuraCodigos.codigoLinha,
        List.map_cons, List.map_nil, List.cons_append]
      rw [show 2 * (b + 1) + 3 = (2 * b + 3) + 1 + 1 by omega,
        Function.iterate_succ_apply, Function.iterate_succ_apply]
      change (flip Option.bind (step programa))^[2 * b + 3]
        (some (cfg .leB (TM2ProcuraCodigos.codigoLinha (encNat b) ++ .separador :: R)
          [] (List.replicate a ()) (() :: List.replicate base ()) (some (.dado .argMark)))) = _
      have hc : (() :: List.replicate base ()) = List.replicate (base + 1) () := by
        rw [List.replicate_succ]
      rw [hc]
      simpa only [Nat.add_assoc, Nat.add_comm 1 b] using ih (base + 1) (some (.dado .argMark))

/-- Execução completa do comparador sobre a entrada binária já usada pelo interning. -/
def idsIguais_run (a b : ℕ) (linhas : List (List CircuitSym)) :
    EvalsToInTime (step programa) (initialCfg programa (entradaPrepara a b linhas))
      (some (haltCfg programa [decide (a = b)]))
      (3 * a + 3 * b + (TM2ProcuraCodigos.codigoTabela linhas).length + 11) := by
  let R := TM2ProcuraCodigos.codigoTabela linhas
  have hA := carregaA_eval a 0
    (TM2ProcuraCodigos.codigoLinha (encNat b) ++ .separador :: R) none
  have hB := carregaB_eval b 0 a R (some .fimRegistro)
  simp only [Nat.zero_add] at hA hB
  have hC := compara_eval a b R (some .separador) false
  have hT := termina_eval (decide (a = b)) R (some .separador)
  have hAB := compor (flip Option.bind (step programa)) hA hB
  have hABC := compor (flip Option.bind (step programa)) hAB hC
  have hAll := compor (flip Option.bind (step programa)) hABC hT
  have ht : (R.length + 3) + ((a + b + 2) + ((2 * b + 3) + (2 * a + 3))) =
      3 * a + 3 * b + R.length + 11 := by omega
  rw [← ht]
  refine ⟨⟨_, ?_⟩, le_rfl⟩
  simpa [cfg, initialCfg, programa, entradaPrepara, R, List.append_assoc] using hAll

/-- A igualdade dos dois IDs é computável em tempo linear no tamanho da entrada. -/
noncomputable def idsIguais_computaEmTempoPolinomial (n : ℕ) :
    Turing.TM2ComputableInPolyTime
      (fun p : ℕ × (ℕ × List (No n)) =>
        entradaPrepara p.1 p.2.1 (p.2.2.map TM2ProcuraNo.encodeNo))
      Turing.TM2Comp.boolEncoding (fun p => decide (p.1 = p.2.1)) := by
  let tempo : Polynomial ℕ := 4 * Polynomial.X + 16
  refine
    { tm := compile programa
      inputAlphabet := Equiv.refl _
      outputAlphabet := Equiv.refl _
      time := tempo
      outputsFun := ?_ }
  intro p
  rcases p with ⟨a, b, t⟩
  have h := compile_evalsToInTime programa (idsIguais_run a b (t.map TM2ProcuraNo.encodeNo))
  simp only [compile, Equiv.refl]
  simp only [List.map_id]
  have hcompiled : Turing.TM2OutputsInTime (compile programa)
      (entradaPrepara a b (t.map TM2ProcuraNo.encodeNo)) (some [decide (a = b)])
      (3 * a + 3 * b +
        (TM2ProcuraCodigos.codigoTabela (t.map TM2ProcuraNo.encodeNo)).length + 11) := by
    unfold Turing.TM2OutputsInTime
    simp only [Option.map_some]
    rw [← encodeCfg_initialCfg, ← encodeCfg_haltCfg]
    exact h
  refine ⟨hcompiled.toEvalsTo, hcompiled.steps_le_m.trans ?_⟩
  simp [tempo, entradaPrepara, TM2ProcuraCodigos.codigoLinha, encNat,
    Polynomial.eval_add, Polynomial.eval_mul, Polynomial.eval_X] <;> omega

end TGLExt.IdsIguaisNaFita


namespace TGLExt.GuardaNoIndiceNaFita

open StateTransition
open CLRS.Chapter34
open CLRS.Chapter34.Turing.PolyBuilder
open TGLExt.ODAGDaEliminacao
open TGLExt.PreparaBinarioNaFita

abbrev Sym := TM2ProcuraCodigos.Simbolo CircuitSym

/-- Resposta funcional: examina a primeira letra do registro no índice escolhido. -/
def guardaNoIndice {n : ℕ} (segundo : Bool) (alvo : CircuitSym)
    (a b : ℕ) (t : List (No n)) : Bool :=
  let i := if segundo then b else a
  match t[i]? with
  | some no => decide ((TM2ProcuraNo.encodeNo no).head? = some alvo)
  | none => false

/-- Controle da seleção de um registro e da comparação de sua primeira letra. -/
inductive Rotulo where
  | leA | aNo (s : Sym) | leB | bNo (s : Sym)
  | registro | pulo | puloNo (s : Sym) | primeiro
  | emite (b : Bool) | drena | limpa | fim
  deriving DecidableEq, Fintype

/-- Conta somente o ID escolhido, seleciona um registro e emite a guarda booleana. -/
noncomputable def programa (segundo : Bool) (alvo : CircuitSym) : Program Sym Bool where
  Label := Rotulo
  main := .leA
  op
    | .leA => .popInput (.emite false) fun s =>
        if s = .fimRegistro then .leB else .aNo s
    | .aNo s =>
        if segundo then .jump .leA
        else if s = .dado .argMark then .inc₁ .leA else .jump .leA
    | .leB => .popInput (.emite false) fun s =>
        if s = .separador then .registro else .bNo s
    | .bNo s =>
        if segundo then
          if s = .dado .argMark then .inc₁ .leB else .jump .leB
        else .jump .leB
    | .registro => .dec₁ .primeiro .pulo
    | .pulo => .popInput (.emite false) fun s =>
        if s = .fimRegistro then .registro else .puloNo s
    | .puloNo _ => .jump .pulo
    | .primeiro => .popInput (.emite false) fun s => .emite (decide (s = .dado alvo))
    | .emite b => .pushOutput b .drena
    | .drena => .dec₁ .limpa .drena
    | .limpa => .popInput .fim fun _ => .limpa
    | .fim => .halt

/-- Configuração com o único contador e todos os campos relevantes explícitos. -/
noncomputable def cfg (segundo : Bool) (alvo : CircuitSym) (rotulo : Rotulo)
    (entrada : List Sym) (saida : List Bool := []) (contador : List Unit := [])
    (buffer : Option Sym := none) (teste : Bool := false) : BuilderCfg (programa segundo alvo) :=
  { initialCfg (programa segundo alvo) entrada with
    label := some rotulo
    buffer₁ := buffer
    test := teste
    output := saida
    counter₁ := contador }

private theorem compor {α : Type} (F : Option α → Option α) {n m : ℕ} {x y z : Option α}
    (hxy : F^[n] x = y) (hyz : F^[m] y = z) : F^[m + n] x = z := by
  rw [Function.iterate_add_apply, hxy, hyz]

/-- A carga do primeiro ID conta seus argumentos somente quando ele é o escolhido. -/
private theorem carregaA_eval (segundo : Bool) (alvo : CircuitSym)
    (a base : ℕ) (B : List Sym) (buffer : Option Sym) :
    (flip Option.bind (step (programa segundo alvo)))^[2 * a + 3]
      (some (cfg segundo alvo .leA
        (TM2ProcuraCodigos.codigoLinha (encNat a) ++ .fimRegistro :: B)
        [] (List.replicate base ()) buffer)) =
    some (cfg segundo alvo .leB B []
      (if segundo then List.replicate base () else List.replicate (base + a) ())
      (some .fimRegistro)) := by
  cases segundo with
  | false =>
      induction a generalizing base buffer with
      | zero => rfl
      | succ a ih =>
          simp only [encNat, List.replicate_succ, TM2ProcuraCodigos.codigoLinha,
            List.map_cons, List.cons_append]
          rw [show 2 * (a + 1) + 3 = (2 * a + 3) + 1 + 1 by omega,
            Function.iterate_succ_apply, Function.iterate_succ_apply]
          change (flip Option.bind (step (programa false alvo)))^[2 * a + 3]
            (some (cfg false alvo .leA
              (TM2ProcuraCodigos.codigoLinha (encNat a) ++ .fimRegistro :: B)
              [] (() :: List.replicate base ()) (some (.dado .argMark)))) = _
          have hc : (() :: List.replicate base ()) = List.replicate (base + 1) () := by
            rw [List.replicate_succ]
          rw [hc]
          simpa [Nat.add_assoc, Nat.add_comm 1 a] using
            ih (base + 1) (some (.dado .argMark))
  | true =>
      induction a generalizing base buffer with
      | zero => rfl
      | succ a ih =>
          simp only [encNat, List.replicate_succ, TM2ProcuraCodigos.codigoLinha,
            List.map_cons, List.cons_append]
          rw [show 2 * (a + 1) + 3 = (2 * a + 3) + 1 + 1 by omega,
            Function.iterate_succ_apply, Function.iterate_succ_apply]
          change (flip Option.bind (step (programa true alvo)))^[2 * a + 3]
            (some (cfg true alvo .leA
              (TM2ProcuraCodigos.codigoLinha (encNat a) ++ .fimRegistro :: B)
              [] (List.replicate base ()) (some (.dado .argMark)))) = _
          exact ih base (some (.dado .argMark))

/-- A carga do segundo ID conta seus argumentos somente quando ele é o escolhido. -/
private theorem carregaB_eval (segundo : Bool) (alvo : CircuitSym)
    (b base : ℕ) (R : List Sym) (buffer : Option Sym) :
    (flip Option.bind (step (programa segundo alvo)))^[2 * b + 3]
      (some (cfg segundo alvo .leB
        (TM2ProcuraCodigos.codigoLinha (encNat b) ++ .separador :: R)
        [] (List.replicate base ()) buffer)) =
    some (cfg segundo alvo .registro R []
      (if segundo then List.replicate (base + b) () else List.replicate base ())
      (some .separador)) := by
  cases segundo with
  | false =>
      induction b generalizing buffer with
      | zero => rfl
      | succ b ih =>
          simp only [encNat, List.replicate_succ, TM2ProcuraCodigos.codigoLinha,
            List.map_cons, List.cons_append]
          rw [show 2 * (b + 1) + 3 = (2 * b + 3) + 1 + 1 by omega,
            Function.iterate_succ_apply, Function.iterate_succ_apply]
          change (flip Option.bind (step (programa false alvo)))^[2 * b + 3]
            (some (cfg false alvo .leB
              (TM2ProcuraCodigos.codigoLinha (encNat b) ++ .separador :: R)
              [] (List.replicate base ()) (some (.dado .argMark)))) = _
          exact ih (some (.dado .argMark))
  | true =>
      induction b generalizing base buffer with
      | zero => rfl
      | succ b ih =>
          simp only [encNat, List.replicate_succ, TM2ProcuraCodigos.codigoLinha,
            List.map_cons, List.cons_append]
          rw [show 2 * (b + 1) + 3 = (2 * b + 3) + 1 + 1 by omega,
            Function.iterate_succ_apply, Function.iterate_succ_apply]
          change (flip Option.bind (step (programa true alvo)))^[2 * b + 3]
            (some (cfg true alvo .leB
              (TM2ProcuraCodigos.codigoLinha (encNat b) ++ .separador :: R)
              [] (() :: List.replicate base ()) (some (.dado .argMark)))) = _
          have hc : (() :: List.replicate base ()) = List.replicate (base + 1) () := by
            rw [List.replicate_succ]
          rw [hc]
          simpa [Nat.add_assoc, Nat.add_comm 1 b] using
            ih (base + 1) (some (.dado .argMark))

/-- As duas cargas deixam no contador exatamente o índice escolhido. -/
private theorem carregaIds_eval (segundo : Bool) (alvo : CircuitSym)
    (a b : ℕ) (R : List Sym) (buffer : Option Sym) :
    (flip Option.bind (step (programa segundo alvo)))^[(2 * b + 3) + (2 * a + 3)]
      (some (cfg segundo alvo .leA
        (TM2ProcuraCodigos.codigoLinha (encNat a) ++ .fimRegistro ::
          (TM2ProcuraCodigos.codigoLinha (encNat b) ++ .separador :: R)) [] [] buffer)) =
    some (cfg segundo alvo .registro R []
      (List.replicate (if segundo then b else a) ()) (some .separador)) := by
  cases segundo with
  | false =>
      have hA := carregaA_eval false alvo a 0
        (TM2ProcuraCodigos.codigoLinha (encNat b) ++ .separador :: R) buffer
      have hB := carregaB_eval false alvo b a R (some .fimRegistro)
      simp only [Nat.zero_add, List.replicate_zero] at hA hB
      simpa using compor (flip Option.bind (step (programa false alvo))) hA hB
  | true =>
      have hA := carregaA_eval true alvo a 0
        (TM2ProcuraCodigos.codigoLinha (encNat b) ++ .separador :: R) buffer
      have hB := carregaB_eval true alvo b 0 R (some .fimRegistro)
      simp only [Nat.zero_add, List.replicate_zero] at hA hB
      simpa using compor (flip Option.bind (step (programa true alvo))) hA hB

/-- Pular uma linha custa dois passos por letra e um pelo fim do registro. -/
private theorem pulo_eval (segundo : Bool) (alvo : CircuitSym)
    (linha : List CircuitSym) (R : List Sym) (contador : List Unit)
    (buffer : Option Sym) (teste : Bool) :
    (flip Option.bind (step (programa segundo alvo)))^[2 * linha.length + 1]
      (some (cfg segundo alvo .pulo
        (TM2ProcuraCodigos.codigoLinha linha ++ .fimRegistro :: R) [] contador buffer teste)) =
    some (cfg segundo alvo .registro R [] contador (some .fimRegistro) teste) := by
  induction linha generalizing buffer with
  | nil => rfl
  | cons a linha ih =>
      rw [show 2 * (a :: linha).length + 1 = (2 * linha.length + 1) + 1 + 1 by simp; omega,
        Function.iterate_succ_apply, Function.iterate_succ_apply]
      change (flip Option.bind (step (programa segundo alvo)))^[2 * linha.length + 1]
        (some (cfg segundo alvo .pulo
          (TM2ProcuraCodigos.codigoLinha linha ++ .fimRegistro :: R) [] contador
          (some (.dado a)) teste)) = _
      exact ih (some (.dado a))

/-- Drenar o contador restante preserva a resposta e zera o campo de teste. -/
private theorem drena_eval (segundo : Bool) (alvo : CircuitSym)
    (i : ℕ) (R : List Sym) (saida : List Bool) (buffer : Option Sym) (teste : Bool) :
    (flip Option.bind (step (programa segundo alvo)))^[i + 1]
      (some (cfg segundo alvo .drena R saida (List.replicate i ()) buffer teste)) =
    some (cfg segundo alvo .limpa R saida [] buffer) := by
  induction i generalizing teste with
  | zero => rfl
  | succ i ih =>
      rw [show i + 1 + 1 = (i + 1) + 1 by omega, Function.iterate_succ_apply]
      exact ih true

/-- O bit funcional calculado pela recursão de seleção sobre registros codificados. -/
def bitSelecao (alvo : CircuitSym) : ℕ → List (List CircuitSym) → Bool
  | _, [] => false
  | 0, linha :: _ => decide (linha.head? = some alvo)
  | i + 1, _ :: linhas => bitSelecao alvo i linhas

/-- A entrada ainda não consumida quando a seleção chega à limpeza. -/
def restoSelecao : ℕ → List (List CircuitSym) → List Sym
  | _, [] => []
  | 0, linha :: linhas =>
      (TM2ProcuraCodigos.codigoLinha linha ++ .fimRegistro ::
        TM2ProcuraCodigos.codigoTabela linhas).tail
  | i + 1, _ :: linhas => restoSelecao i linhas

/-- O buffer deixado pela seleção é a primeira letra do registro atual, se houver. -/
def bufferSelecao : ℕ → List (List CircuitSym) → Option Sym
  | _, [] => none
  | 0, linha :: linhas =>
      (TM2ProcuraCodigos.codigoLinha linha ++ .fimRegistro ::
        TM2ProcuraCodigos.codigoTabela linhas).head?
  | i + 1, _ :: linhas => bufferSelecao i linhas

/-- Custo exato da seleção, incluindo emissão e drenagem, até `limpa`. -/
def passosSelecao : ℕ → List (List CircuitSym) → ℕ
  | 0, _ => 4
  | i + 1, [] => i + 4
  | i + 1, linha :: linhas => 2 * linha.length + 2 + passosSelecao i linhas

/-- A seleção termina com contadores vazios e com o resto e o bit especificados. -/
private theorem selecao_eval (segundo : Bool) (alvo : CircuitSym)
    (i : ℕ) (linhas : List (List CircuitSym)) (buffer : Option Sym) (teste : Bool) :
    (flip Option.bind (step (programa segundo alvo)))^[passosSelecao i linhas]
      (some (cfg segundo alvo .registro (TM2ProcuraCodigos.codigoTabela linhas) []
        (List.replicate i ()) buffer teste)) =
    some (cfg segundo alvo .limpa (restoSelecao i linhas) [bitSelecao alvo i linhas]
      [] (bufferSelecao i linhas)) := by
  induction i generalizing linhas buffer teste with
  | zero =>
      cases linhas with
      | nil => rfl
      | cons linha linhas =>
          cases linha with
          | nil => rfl
          | cons a linha =>
              simp [passosSelecao, restoSelecao, bitSelecao, bufferSelecao,
                TM2ProcuraCodigos.codigoTabela, TM2ProcuraCodigos.codigoLinha,
                step, stepOp, cfg, programa, initialCfg, flip, Option.bind,
                Function.iterate_succ_apply]
  | succ i ih =>
      cases linhas with
      | nil =>
          have h3 : (flip Option.bind (step (programa segundo alvo)))^[3]
              (some (cfg segundo alvo .registro [] [] (List.replicate (i + 1) ())
                buffer teste)) =
            some (cfg segundo alvo .drena [] [false] (List.replicate i ()) none true) := by
            simp [step, stepOp, cfg, programa, initialCfg, flip, Option.bind,
              Function.iterate_succ_apply, List.replicate_succ]
          have hD := drena_eval segundo alvo i [] [false] none true
          have h := compor (flip Option.bind (step (programa segundo alvo))) h3 hD
          simpa [passosSelecao, restoSelecao, bitSelecao, bufferSelecao,
            TM2ProcuraCodigos.codigoTabela, Nat.add_assoc] using h
      | cons linha linhas =>
          have h1 : (flip Option.bind (step (programa segundo alvo)))^[1]
              (some (cfg segundo alvo .registro
                (TM2ProcuraCodigos.codigoTabela (linha :: linhas)) []
                (List.replicate (i + 1) ()) buffer teste)) =
            some (cfg segundo alvo .pulo
              (TM2ProcuraCodigos.codigoLinha linha ++ .fimRegistro ::
                TM2ProcuraCodigos.codigoTabela linhas) []
              (List.replicate i ()) buffer true) := by
            simp [step, stepOp, cfg, programa, initialCfg, flip, Option.bind,
              TM2ProcuraCodigos.codigoTabela, List.replicate_succ]
          have hP := pulo_eval segundo alvo linha
            (TM2ProcuraCodigos.codigoTabela linhas) (List.replicate i ()) buffer true
          have hR := ih linhas (some .fimRegistro) true
          have h := compor (flip Option.bind (step (programa segundo alvo)))
            (compor (flip Option.bind (step (programa segundo alvo))) h1 hP) hR
          rw [show passosSelecao (i + 1) (linha :: linhas) =
            passosSelecao i linhas + ((2 * linha.length + 1) + 1) by
              simp only [passosSelecao]; omega]
          simpa [restoSelecao, bitSelecao, bufferSelecao] using h

/-- A limpeza consome o sufixo sem alterar a resposta ou os contadores vazios. -/
private theorem limpa_eval (segundo : Bool) (alvo : CircuitSym)
    (R : List Sym) (saida : List Bool) (buffer : Option Sym) :
    (flip Option.bind (step (programa segundo alvo)))^[R.length + 1]
      (some (cfg segundo alvo .limpa R saida [] buffer)) =
    some (cfg segundo alvo .fim [] saida []) := by
  induction R generalizing buffer with
  | nil => rfl
  | cons a R ih =>
      rw [show (a :: R).length + 1 = (R.length + 1) + 1 by simp,
        Function.iterate_succ_apply]
      exact ih (some a)

/-- A recursão sobre códigos coincide com a indexação da tabela de nós original. -/
private theorem bitSelecao_map {n : ℕ} (alvo : CircuitSym) (i : ℕ) (t : List (No n)) :
    bitSelecao alvo i (t.map TM2ProcuraNo.encodeNo) =
      match t[i]? with
      | some no => decide ((TM2ProcuraNo.encodeNo no).head? = some alvo)
      | none => false := by
  induction i generalizing t with
  | zero => cases t <;> rfl
  | succ i ih =>
      cases t with
      | nil => rfl
      | cons no t => exact ih t

/-- Custo exato total da carga, seleção, limpeza e parada. -/
def passosGuarda (segundo : Bool) (a b : ℕ) (linhas : List (List CircuitSym)) : ℕ :=
  2 * a + 2 * b + passosSelecao (if segundo then b else a) linhas +
    (restoSelecao (if segundo then b else a) linhas).length + 8

/-- Execução completa da guarda sobre o mesmo domínio binário do comparador de IDs. -/
def guardaNoIndice_run {n : ℕ} (segundo : Bool) (alvo : CircuitSym)
    (a b : ℕ) (t : List (No n)) :
    EvalsToInTime (step (programa segundo alvo))
      (initialCfg (programa segundo alvo)
        (entradaPrepara a b (t.map TM2ProcuraNo.encodeNo)))
      (some (haltCfg (programa segundo alvo) [guardaNoIndice segundo alvo a b t]))
      (passosGuarda segundo a b (t.map TM2ProcuraNo.encodeNo)) := by
  let linhas := t.map TM2ProcuraNo.encodeNo
  let i := if segundo then b else a
  have hC := carregaIds_eval segundo alvo a b (TM2ProcuraCodigos.codigoTabela linhas) none
  have hS := selecao_eval segundo alvo i linhas (some .separador) false
  have hL := limpa_eval segundo alvo (restoSelecao i linhas)
    [bitSelecao alvo i linhas] (bufferSelecao i linhas)
  have hF : (flip Option.bind (step (programa segundo alvo)))^[1]
      (some (cfg segundo alvo .fim [] [bitSelecao alvo i linhas] [])) =
    some (haltCfg (programa segundo alvo) [bitSelecao alvo i linhas]) := by rfl
  have hCS := compor (flip Option.bind (step (programa segundo alvo))) hC hS
  have hCSL := compor (flip Option.bind (step (programa segundo alvo))) hCS hL
  have hAll := compor (flip Option.bind (step (programa segundo alvo))) hCSL hF
  have ht : 1 + (((restoSelecao i linhas).length + 1) +
      (passosSelecao i linhas + ((2 * b + 3) + (2 * a + 3)))) =
      passosGuarda segundo a b linhas := by
    simp only [passosGuarda, i]
    omega
  rw [← ht]
  refine ⟨⟨_, ?_⟩, le_rfl⟩
  have hbit : bitSelecao alvo i linhas = guardaNoIndice segundo alvo a b t := by
    simpa only [linhas, i, guardaNoIndice] using
      (bitSelecao_map (n := n) alvo (if segundo then b else a) t)
  rw [← hbit]
  simpa [cfg, initialCfg, programa, entradaPrepara, linhas, i, List.append_assoc] using hAll

/-- A seleção custa no máximo duas vezes a tabela, o índice e quatro passos. -/
private theorem passosSelecao_le (i : ℕ) (linhas : List (List CircuitSym)) :
    passosSelecao i linhas ≤
      2 * (TM2ProcuraCodigos.codigoTabela linhas).length + i + 4 := by
  induction i generalizing linhas with
  | zero => simp [passosSelecao]
  | succ i ih =>
      cases linhas with
      | nil => simp [passosSelecao, TM2ProcuraCodigos.codigoTabela]
      | cons linha linhas =>
          have h := ih linhas
          simp only [passosSelecao]
          simp only [TM2ProcuraCodigos.codigoTabela, List.flatMap_cons,
            List.length_append, List.length_cons, TM2ProcuraCodigos.codigoLinha,
            List.length_map] at h ⊢
          omega

/-- O sufixo restante nunca é maior que a tabela codificada original. -/
private theorem restoSelecao_length_le (i : ℕ) (linhas : List (List CircuitSym)) :
    (restoSelecao i linhas).length ≤ (TM2ProcuraCodigos.codigoTabela linhas).length := by
  induction i generalizing linhas with
  | zero =>
      cases linhas with
      | nil => simp [restoSelecao, TM2ProcuraCodigos.codigoTabela]
      | cons linha linhas =>
          simp [restoSelecao, TM2ProcuraCodigos.codigoTabela,
            TM2ProcuraCodigos.codigoLinha, List.length_append]
  | succ i ih =>
      cases linhas with
      | nil => simp [restoSelecao, TM2ProcuraCodigos.codigoTabela]
      | cons linha linhas =>
          have h := ih linhas
          simp only [restoSelecao]
          simp only [TM2ProcuraCodigos.codigoTabela, List.flatMap_cons,
            List.length_append, List.length_cons, TM2ProcuraCodigos.codigoLinha,
            List.length_map] at h ⊢
          omega

/-- O relógio exato é majorado por `6*X+30` no tamanho da entrada. -/
private theorem passosGuarda_le (segundo : Bool) (a b : ℕ)
    (linhas : List (List CircuitSym)) :
    passosGuarda segundo a b linhas ≤ 6 * (entradaPrepara a b linhas).length + 30 := by
  have hP := passosSelecao_le (if segundo then b else a) linhas
  have hR := restoSelecao_length_le (if segundo then b else a) linhas
  cases segundo <;>
    simp [passosGuarda, entradaPrepara, TM2ProcuraCodigos.codigoLinha, encNat] at hP hR ⊢ <;>
    omega

/-- A guarda no índice é computável em tempo polinomial com codificação booleana. -/
noncomputable def guardaNoIndice_computaEmTempoPolinomial
    (n : ℕ) (segundo : Bool) (alvo : CircuitSym) :
    Turing.TM2ComputableInPolyTime
      (fun p : ℕ × (ℕ × List (No n)) =>
        entradaPrepara p.1 p.2.1 (p.2.2.map TM2ProcuraNo.encodeNo))
      Turing.TM2Comp.boolEncoding
      (fun p => guardaNoIndice segundo alvo p.1 p.2.1 p.2.2) := by
  let tempo : Polynomial ℕ := 6 * Polynomial.X + 30
  refine
    { tm := compile (programa segundo alvo)
      inputAlphabet := Equiv.refl _
      outputAlphabet := Equiv.refl _
      time := tempo
      outputsFun := ?_ }
  intro p
  rcases p with ⟨a, b, t⟩
  have h := compile_evalsToInTime (programa segundo alvo)
    (guardaNoIndice_run segundo alvo a b t)
  simp only [compile, Equiv.refl]
  simp only [List.map_id]
  have hcompiled : Turing.TM2OutputsInTime (compile (programa segundo alvo))
      (entradaPrepara a b (t.map TM2ProcuraNo.encodeNo))
      (some [guardaNoIndice segundo alvo a b t])
      (passosGuarda segundo a b (t.map TM2ProcuraNo.encodeNo)) := by
    unfold Turing.TM2OutputsInTime
    simp only [Option.map_some]
    rw [← encodeCfg_initialCfg, ← encodeCfg_haltCfg]
    exact h
  refine ⟨hcompiled.toEvalsTo, hcompiled.steps_le_m.trans ?_⟩
  simpa [tempo, Polynomial.eval_add, Polynomial.eval_mul, Polynomial.eval_X] using
    (passosGuarda_le segundo a b (t.map TM2ProcuraNo.encodeNo))

/-- A marca física de falso é exatamente a consulta ao nó falso. -/
theorem guardaNoIndice_constFalse {n : ℕ} (segundo : Bool) (a b : ℕ) (t : List (No n)) :
    guardaNoIndice segundo .constFalseMark a b t =
      decide (t[if segundo then b else a]? = some No.falso) := by
  cases h : t[if segundo then b else a]? with
  | none => simp [guardaNoIndice, h]
  | some no => cases no <;> simp [guardaNoIndice, h, TM2ProcuraNo.encodeNo]

/-- A marca física de verdadeiro é exatamente a consulta ao nó verdadeiro. -/
theorem guardaNoIndice_constTrue {n : ℕ} (segundo : Bool) (a b : ℕ) (t : List (No n)) :
    guardaNoIndice segundo .constTrueMark a b t =
      decide (t[if segundo then b else a]? = some No.verdadeiro) := by
  cases h : t[if segundo then b else a]? with
  | none => simp [guardaNoIndice, h]
  | some no => cases no <;> simp [guardaNoIndice, h, TM2ProcuraNo.encodeNo]

end TGLExt.GuardaNoIndiceNaFita


namespace TGLExt.ExtraiTabelaDoResultado

open StateTransition
open CLRS.Chapter34
open CLRS.Chapter34.Turing.PolyBuilder
open TGLExt.ODAGDaEliminacao

/-- Controle do adaptador que remove a resposta unária e preserva a tabela. -/
inductive Rotulo (Γ : Type) [Fintype Γ] where
  | move | descarta | emite | emiteNo (s : TM2ProcuraCodigos.Simbolo Γ) | fim
  deriving DecidableEq, Fintype

/-- A entrada é toda invertida; o sufixo da resposta é descartado antes da emissão. -/
noncomputable def programa (Γ : Type) [Fintype Γ] [DecidableEq Γ] :
    Program (TM2ProcuraCodigos.Simbolo Γ) (TM2ProcuraCodigos.Simbolo Γ) where
  Label := Rotulo Γ
  main := .move
  op
    | .move => .moveInputWork₁ .descarta fun _ => .move
    | .descarta => .popWork₁ .fim fun s => if s = .separador then .emite else .descarta
    | .emite => .popWork₁ .fim fun s => .emiteNo s
    | .emiteNo s => .pushOutput s .emite
    | .fim => .halt

noncomputable def cfg {Γ : Type} [Fintype Γ] [DecidableEq Γ] (rotulo : Rotulo Γ)
    (entrada trabalho saida : List (TM2ProcuraCodigos.Simbolo Γ))
    (buffer : Option (TM2ProcuraCodigos.Simbolo Γ) := none) : BuilderCfg (programa Γ) :=
  { initialCfg (programa Γ) entrada with
    label := some rotulo
    buffer₁ := buffer
    work₁ := trabalho
    output := saida }

private theorem move_eval {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (entrada trabalho saida : List (TM2ProcuraCodigos.Simbolo Γ))
    (buffer : Option (TM2ProcuraCodigos.Simbolo Γ)) :
    (flip Option.bind (step (programa Γ)))^[entrada.length + 1]
      (some (cfg .move entrada trabalho saida buffer)) =
    some (cfg .descarta [] (entrada.reverse ++ trabalho) saida none) := by
  induction entrada generalizing trabalho buffer with
  | nil => rfl
  | cons a entrada ih =>
      rw [show (a :: entrada).length + 1 = (entrada.length + 1) + 1 by simp,
        Function.iterate_succ_apply]
      change (flip Option.bind (step (programa Γ)))^[entrada.length + 1]
        (some (cfg .move entrada (a :: trabalho) saida (some a))) = _
      simpa [List.reverse_cons, List.append_assoc] using ih (a :: trabalho) (some a)

/-- O índice no fim da fita vira o prefixo da pilha e é descartado em `i + 1` passos. -/
private theorem descarta_eval {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (i : ℕ) (tabela saida : List (TM2ProcuraCodigos.Simbolo Γ))
    (buffer : Option (TM2ProcuraCodigos.Simbolo Γ)) :
    (flip Option.bind (step (programa Γ)))^[i + 1]
      (some (cfg .descarta []
        (List.replicate i .fimRegistro ++ .separador :: tabela) saida buffer)) =
    some (cfg .emite [] tabela saida (some .separador)) := by
  induction i generalizing buffer with
  | zero => rfl
  | succ i ih =>
      rw [show i + 1 + 1 = (i + 1) + 1 by omega, Function.iterate_succ_apply]
      change (flip Option.bind (step (programa Γ)))^[i + 1]
        (some (cfg .descarta []
          (List.replicate i .fimRegistro ++ .separador :: tabela) saida
          (some .fimRegistro))) = _
      exact ih (some .fimRegistro)

private theorem emite_eval {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (trabalho saida : List (TM2ProcuraCodigos.Simbolo Γ))
    (buffer : Option (TM2ProcuraCodigos.Simbolo Γ)) :
    (flip Option.bind (step (programa Γ)))^[2 * trabalho.length + 1]
      (some (cfg .emite [] trabalho saida buffer)) =
    some (cfg .fim [] [] (trabalho.reverse ++ saida) none) := by
  induction trabalho generalizing saida buffer with
  | nil => rfl
  | cons a trabalho ih =>
      rw [show 2 * (a :: trabalho).length + 1 = (2 * trabalho.length + 1) + 1 + 1 by simp; omega,
        Function.iterate_succ_apply, Function.iterate_succ_apply]
      change (flip Option.bind (step (programa Γ)))^[2 * trabalho.length + 1]
        (some (cfg .emite [] trabalho (a :: saida) (some a))) = _
      simpa [List.reverse_cons, List.append_assoc] using ih (a :: saida) (some a)

private theorem fim_eval {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (saida : List (TM2ProcuraCodigos.Simbolo Γ)) :
    (flip Option.bind (step (programa Γ))) (some (cfg .fim [] [] saida)) =
      some (haltCfg (programa Γ) saida) := by rfl

private theorem compor {α : Type} (F : Option α → Option α) {n m : ℕ} {x y z : Option α}
    (hxy : F^[n] x = y) (hyz : F^[m] y = z) : F^[m + n] x = z := by
  rw [Function.iterate_add_apply, hxy, hyz]

private theorem umaEtapa {α : Type} (F : Option α → Option α) {x y : Option α}
    (h : F x = y) : F^[1] x = y := by simpa

/-- Custo total de retirar `separador :: replicate i fimRegistro` da tabela. -/
def passosExtrai {Γ : Type} (tabela : List (TM2ProcuraCodigos.Simbolo Γ)) (i : ℕ) : ℕ :=
  3 * tabela.length + 2 * i + 5

/-- Execução completa do adaptador de resultado para tabela. -/
def extrai_run {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (tabela : List (TM2ProcuraCodigos.Simbolo Γ)) (i : ℕ) :
    EvalsToInTime (step (programa Γ))
      (initialCfg (programa Γ) (tabela ++ .separador :: List.replicate i .fimRegistro))
      (some (haltCfg (programa Γ) tabela)) (passosExtrai tabela i) := by
  have h1 := move_eval (Γ := Γ) (tabela ++ .separador :: List.replicate i .fimRegistro)
    [] [] none
  have h2 := descarta_eval (Γ := Γ) i tabela.reverse [] none
  have h3 := emite_eval (Γ := Γ) tabela.reverse [] (some .separador)
  have h4 := umaEtapa _ (fim_eval (Γ := Γ) tabela)
  simp only [List.reverse_append, List.reverse_cons, List.reverse_replicate,
    List.reverse_reverse, List.cons_append, List.nil_append, List.append_assoc,
    List.append_nil] at h1 h3
  have h12 := compor (flip Option.bind (step (programa Γ))) h1 h2
  have h123 := compor (flip Option.bind (step (programa Γ))) h12 h3
  have hAll := compor (flip Option.bind (step (programa Γ))) h123 h4
  have htempo : 1 + ((2 * tabela.reverse.length + 1) +
      ((i + 1) + ((tabela ++
        (TM2ProcuraCodigos.Simbolo.separador : TM2ProcuraCodigos.Simbolo Γ) ::
          List.replicate i TM2ProcuraCodigos.Simbolo.fimRegistro).length + 1))) =
      passosExtrai tabela i := by
    simp [passosExtrai]
    omega
  rw [← htempo]
  refine ⟨⟨_, ?_⟩, le_rfl⟩
  change (flip Option.bind (step (programa Γ)))^[_]
    (some (cfg (Γ := Γ) .move
      (tabela ++ (TM2ProcuraCodigos.Simbolo.separador : TM2ProcuraCodigos.Simbolo Γ) ::
        List.replicate i TM2ProcuraCodigos.Simbolo.fimRegistro) [] [] none)) = _
  exact hAll

/-- O adaptador de resultado tem relógio linear no comprimento da fita. -/
noncomputable def extraiResultado_computaEmTempoPolinomial (n : ℕ) :
    Turing.TM2ComputableInPolyTime
      InternoNaFita.codigoResultadoInterno id
      (fun r : List (No n) × ℕ =>
        TM2ProcuraCodigos.codigoTabela (r.1.map TM2ProcuraNo.encodeNo)) := by
  let tempo : Polynomial ℕ := 3 * Polynomial.X + 2
  refine
    { tm := compile (programa CircuitSym)
      inputAlphabet := Equiv.refl _
      outputAlphabet := Equiv.refl _
      time := tempo
      outputsFun := ?_ }
  intro r
  rcases r with ⟨t, i⟩
  let tabela := TM2ProcuraCodigos.codigoTabela (t.map TM2ProcuraNo.encodeNo)
  have h := compile_evalsToInTime (programa CircuitSym) (extrai_run tabela i)
  simp only [compile, Equiv.refl]
  simp only [List.map_id]
  have hcompiled : Turing.TM2OutputsInTime (compile (programa CircuitSym))
      (InternoNaFita.codigoResultadoInterno (t, i)) (some tabela) (passosExtrai tabela i) := by
    simpa [Turing.TM2OutputsInTime, encodeCfg_initialCfg, encodeCfg_haltCfg, Option.map_some,
      InternoNaFita.codigoResultadoInterno, TM2ProcuraCodigos.codigoResposta,
      TGLExt.boolBit, tabela] using h
  refine ⟨hcompiled.toEvalsTo, hcompiled.steps_le_m.trans ?_⟩
  simp [tempo, passosExtrai, tabela, InternoNaFita.codigoResultadoInterno,
    TM2ProcuraCodigos.codigoResposta, TGLExt.boolBit,
    Polynomial.eval_add, Polynomial.eval_mul, Polynomial.eval_X]
  omega

/-- A tabela depois do interning pode ser passada adiante sem copiar o índice. -/
noncomputable def tabelaDoInterno_computaEmTempoPolinomial (n : ℕ) :
    Turing.TM2ComputableInPolyTime
      (fun p : No n × List (No n) =>
        TM2ProcuraCodigos.entradaBusca (TM2ProcuraNo.encodeNo p.1)
          (p.2.map TM2ProcuraNo.encodeNo)) id
      (fun p : No n × List (No n) =>
        TM2ProcuraCodigos.codigoTabela ((internoNo p.1 p.2).1.map TM2ProcuraNo.encodeNo)) := by
  let base := InternoNaFita.internoNo_computaEmTempoPolinomial n
  let tipada : Turing.TM2ComputableInPolyTime
      (fun p : No n × List (No n) =>
        TM2ProcuraCodigos.entradaBusca (TM2ProcuraNo.encodeNo p.1)
          (p.2.map TM2ProcuraNo.encodeNo))
      InternoNaFita.codigoResultadoInterno (fun p : No n × List (No n) => internoNo p.1 p.2) := by
    refine
      { tm := base.tm
        inputAlphabet := base.inputAlphabet
        outputAlphabet := base.outputAlphabet
        time := base.time
        outputsFun := ?_ }
    intro p
    exact base.outputsFun p
  let extrai := extraiResultado_computaEmTempoPolinomial n
  let total := Classical.choice
    (Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch tipada extrai)
  simpa only [Function.comp_def] using total

end TGLExt.ExtraiTabelaDoResultado


namespace TGLExt.CodecDagNaFita

open CLRS.Chapter34
open TGLExt.ODAGDaEliminacao

/-- Serialização prefixada de um DAG; os filhos são recuperados sequencialmente. -/
def encodeDag {n : ℕ} : Dag n → List CircuitSym
  | .falso => [.constFalseMark]
  | .verdadeiro => [.constTrueMark]
  | .letra l => .inputMark :: (if l.pos then .constTrueMark else .constFalseMark) :: encNat l.var.val
  | .e a b => .andMark :: (encodeDag a ++ encodeDag b)
  | .ou a b => .orMark :: (encodeDag a ++ encodeDag b)

/-- Leitura de uma letra depois dos marcadores de entrada e sinal. -/
def decodeLetra {n : ℕ} (pos : Bool) (input : List CircuitSym) :
    Option (Dag n × List CircuitSym) :=
  match decNat input with
  | none => none
  | some (i, rest) =>
      if h : i < n then
        some (.letra { var := ⟨i, h⟩, pos := pos }, rest)
      else none

/-- Decodificação prefixada com combustível estrutural explícito. -/
def decodeDagFuel {n : ℕ} : ℕ → List CircuitSym → Option (Dag n × List CircuitSym)
  | 0, _ => none
  | _ + 1, [] => none
  | _ + 1, .constFalseMark :: rest => some (.falso, rest)
  | _ + 1, .constTrueMark :: rest => some (.verdadeiro, rest)
  | fuel + 1, .inputMark :: sinal :: rest =>
      match sinal with
      | .constFalseMark => decodeLetra false rest
      | .constTrueMark => decodeLetra true rest
      | _ => none
  | fuel + 1, .andMark :: rest => do
      let (a, restA) ← decodeDagFuel fuel rest
      let (b, restB) ← decodeDagFuel fuel restA
      pure (.e a b, restB)
  | fuel + 1, .orMark :: rest => do
      let (a, restA) ← decodeDagFuel fuel rest
      let (b, restB) ← decodeDagFuel fuel restA
      pure (.ou a b, restB)
  | _ + 1, _ => none

/-- Todo DAG tem pelo menos tantos símbolos quanto construtores. -/
theorem tamanho_le_encodeDag_length {n : ℕ} (d : Dag n) :
    tamanho d ≤ (encodeDag d).length := by
  induction d with
  | falso => rfl
  | verdadeiro => rfl
  | letra l =>
      simp [tamanho, encodeDag, encNat]
  | e a b iha ihb =>
      simp only [tamanho, encodeDag, List.length_cons, List.length_append]
      omega
  | ou a b iha ihb =>
      simp only [tamanho, encodeDag, List.length_cons, List.length_append]
      omega

/-- Round-trip prefixado para qualquer combustível pelo menos igual ao tamanho. -/
theorem decodeDagFuel_encodeDag {n : ℕ} (d : Dag n) :
    ∀ (rest : List CircuitSym) (fuel : ℕ), tamanho d ≤ fuel →
      decodeDagFuel fuel (encodeDag d ++ rest) = some (d, rest) := by
  induction d with
  | falso =>
      intro rest fuel hf
      cases fuel with
      | zero => simp [tamanho] at hf
      | succ fuel => rfl
  | verdadeiro =>
      intro rest fuel hf
      cases fuel with
      | zero => simp [tamanho] at hf
      | succ fuel => rfl
  | letra l =>
      intro rest fuel hf
      cases fuel with
      | zero => simp [tamanho] at hf
      | succ fuel =>
          rcases l with ⟨v, p⟩
          cases p <;>
            simp [encodeDag, decodeDagFuel, decodeLetra, decNat_encNat, v.isLt]
  | e a b iha ihb =>
      intro rest fuel hf
      cases fuel with
      | zero => simp [tamanho] at hf
      | succ fuel =>
          have ha : tamanho a ≤ fuel := by simp [tamanho] at hf; omega
          have hb : tamanho b ≤ fuel := by simp [tamanho] at hf; omega
          simp [encodeDag, decodeDagFuel, List.append_assoc,
            iha (encodeDag b ++ rest) fuel ha, ihb rest fuel hb]
  | ou a b iha ihb =>
      intro rest fuel hf
      cases fuel with
      | zero => simp [tamanho] at hf
      | succ fuel =>
          have ha : tamanho a ≤ fuel := by simp [tamanho] at hf; omega
          have hb : tamanho b ≤ fuel := by simp [tamanho] at hf; omega
          simp [encodeDag, decodeDagFuel, List.append_assoc,
            iha (encodeDag b ++ rest) fuel ha, ihb rest fuel hb]

/-- O decodificador usa o comprimento da própria fita como combustível suficiente. -/
def decodeDag {n : ℕ} (input : List CircuitSym) : Option (Dag n × List CircuitSym) :=
  decodeDagFuel (input.length + 1) input

/-- A serialização seguida da decodificação recupera o DAG e não deixa sufixo. -/
theorem decodeDag_encodeDag {n : ℕ} (d : Dag n) :
    decodeDag (encodeDag d) = some (d, []) := by
  unfold decodeDag
  simpa using decodeDagFuel_encodeDag d [] ((encodeDag d).length + 1)
    (by have h := tamanho_le_encodeDag_length d; omega)

/-- O codec prefixado é injetivo para cada aridade fixa. -/
theorem encodeDag_injective {n : ℕ} : Function.Injective (@encodeDag n) := by
  intro a b h
  have hab := congrArg (@decodeDag n) h
  simpa only [decodeDag_encodeDag, Option.some.injEq, Prod.mk.injEq, and_true] using hab

end TGLExt.CodecDagNaFita


namespace TGLExt.PostfixDAGNaFita

open TGLExt.ODAGDaEliminacao
open TGLExt.TraducaoTuring
open CLRS.Chapter34

/-- Instruções de uma máquina de pilha: folhas internam um nó; E/OU consomem dois IDs. -/
inductive Instrucao (n : ℕ) where
  | falso | verdadeiro | letra (l : Literal n) | e | ou

/-- Travessia pós-fixada: os filhos vêm antes do pai. -/
def posfix {n : ℕ} : Dag n → List (Instrucao n)
  | .falso => [.falso]
  | .verdadeiro => [.verdadeiro]
  | .letra l => [.letra l]
  | .e a b => posfix a ++ posfix b ++ [.e]
  | .ou a b => posfix a ++ posfix b ++ [.ou]

/-- O tamanho da travessia é exatamente o número de construtores do DAG. -/
theorem posfix_length {n : ℕ} (d : Dag n) : (posfix d).length = tamanho d := by
  induction d with
  | falso => rfl
  | verdadeiro => rfl
  | letra l => rfl
  | e a b iha ihb => simp [posfix, tamanho, iha, ihb, Nat.add_assoc]
  | ou a b iha ihb => simp [posfix, tamanho, iha, ihb, Nat.add_assoc]

/-- Um passo da pilha; entradas malformadas de E/OU ficam inertes. -/
def executaInstrucao {n : ℕ} (ins : Instrucao n) (s : List ℕ × List (No n)) :
    List ℕ × List (No n) :=
  match ins with
  | .falso =>
      let r := internoNo .falso s.2
      (r.2 :: s.1, r.1)
  | .verdadeiro =>
      let r := internoNo .verdadeiro s.2
      (r.2 :: s.1, r.1)
  | .letra l =>
      let r := internoNo (.letra l) s.2
      (r.2 :: s.1, r.1)
  | .e =>
      match s.1 with
      | b :: a :: rest =>
          let r := internoNo (.e a b) s.2
          (r.2 :: rest, r.1)
      | _ => s
  | .ou =>
      match s.1 with
      | b :: a :: rest =>
          let r := internoNo (.ou a b) s.2
          (r.2 :: rest, r.1)
      | _ => s

/-- Execução sequencial da travessia, da esquerda para a direita. -/
def executa {n : ℕ} (programa : List (Instrucao n)) (s : List ℕ × List (No n)) :
    List ℕ × List (No n) :=
  programa.foldl (fun estado ins => executaInstrucao ins estado) s

/-- Concatenação de programas é composição de execuções. -/
theorem executa_append {n : ℕ} (p q : List (Instrucao n)) (s : List ℕ × List (No n)) :
    executa (p ++ q) s = executa q (executa p s) := by
  simp [executa, List.foldl_append]

/-- A pilha de execução contém exatamente a raiz produzida por `internoDAG`. -/
theorem executa_posfix {n : ℕ} (d : Dag n) :
    ∀ (pilha : List ℕ) (t : List (No n)),
      executa (posfix d) (pilha, t) =
        ((internoDAG d t).2 :: pilha, (internoDAG d t).1) := by
  induction d with
  | falso => intro pilha t; rfl
  | verdadeiro => intro pilha t; rfl
  | letra l => intro pilha t; rfl
  | e a b iha ihb =>
      intro pilha t
      simp only [posfix, executa_append, List.append_assoc]
      rw [iha, ihb]
      rfl
  | ou a b iha ihb =>
      intro pilha t
      simp only [posfix, executa_append, List.append_assoc]
      rw [iha, ihb]
      rfl

/-- Cada instrução usa o mesmo bloco de símbolos do nó correspondente. -/
def encodeInstrucao {n : ℕ} : Instrucao n → List CircuitSym
  | .falso => [.constFalseMark]
  | .verdadeiro => [.constTrueMark]
  | .letra l => .inputMark :: (if l.pos then .constTrueMark else .constFalseMark) :: encNat l.var.val
  | .e => [.andMark]
  | .ou => [.orMark]

/-- Serialização de um programa pós-fixado por concatenação dos blocos. -/
def encodePosfix {n : ℕ} (p : List (Instrucao n)) : List CircuitSym :=
  p.flatMap encodeInstrucao

/-- A serialização pós-fixada tem o mesmo comprimento da codificação prefixada. -/
theorem encodePosfix_length_posfix {n : ℕ} (d : Dag n) :
    (encodePosfix (posfix d)).length = (CodecDagNaFita.encodeDag d).length := by
  induction d with
  | falso => rfl
  | verdadeiro => rfl
  | letra l =>
      simp [posfix, encodePosfix, encodeInstrucao, CodecDagNaFita.encodeDag]
  | e a b iha ihb =>
      simp [posfix, encodePosfix, encodeInstrucao, CodecDagNaFita.encodeDag,
        List.length_append, Nat.add_assoc] at iha ihb ⊢
      omega
  | ou a b iha ihb =>
      simp [posfix, encodePosfix, encodeInstrucao, CodecDagNaFita.encodeDag,
        List.length_append, Nat.add_assoc] at iha ihb ⊢
      omega

/-- Um passo do parser de pilha sobre instruções já reconhecidas. -/
def decodeInstrucao {n : ℕ} (ins : Instrucao n) (pilha : List (Dag n)) :
    Option (List (Dag n)) :=
  match ins with
  | .falso => some (.falso :: pilha)
  | .verdadeiro => some (.verdadeiro :: pilha)
  | .letra l => some (.letra l :: pilha)
  | .e =>
      match pilha with
      | b :: a :: rest => some (.e a b :: rest)
      | _ => none
  | .ou =>
      match pilha with
      | b :: a :: rest => some (.ou a b :: rest)
      | _ => none

/-- Parser sequencial; qualquer instrução malformada faz a leitura falhar. -/
def decodePosfix {n : ℕ} : List (Instrucao n) → List (Dag n) → Option (List (Dag n))
  | [], pilha => some pilha
  | ins :: p, pilha =>
      match decodeInstrucao ins pilha with
      | none => none
      | some pilha' => decodePosfix p pilha'

/-- Concatenação de instruções é composição dos parsers. -/
theorem decodePosfix_append {n : ℕ} (p q : List (Instrucao n)) (pilha : List (Dag n)) :
    decodePosfix (p ++ q) pilha =
      (decodePosfix p pilha).bind fun pilha' => decodePosfix q pilha' := by
  induction p generalizing pilha with
  | nil => rfl
  | cons ins p ih =>
      cases h : decodeInstrucao ins pilha with
      | none => simp [decodePosfix, h]
      | some pilha' => simpa [decodePosfix, h] using ih pilha'

/-- O parser recupera o DAG e preserva qualquer pilha inicial. -/
theorem decodePosfix_posfix {n : ℕ} (d : Dag n) :
    ∀ pilha : List (Dag n), decodePosfix (posfix d) pilha = some (d :: pilha) := by
  induction d with
  | falso => intro pilha; rfl
  | verdadeiro => intro pilha; rfl
  | letra l => intro pilha; rfl
  | e a b iha ihb =>
      intro pilha
      simp only [posfix, decodePosfix_append, List.append_assoc]
      rw [iha]
      simp only [Option.bind_some]
      rw [ihb]
      rfl
  | ou a b iha ihb =>
      intro pilha
      simp only [posfix, decodePosfix_append, List.append_assoc]
      rw [iha]
      simp only [Option.bind_some]
      rw [ihb]
      rfl

/-- O programa aceito deve deixar exatamente um DAG na pilha vazia inicial. -/
def decodePosfixUnico {n : ℕ} (p : List (Instrucao n)) : Option (Dag n) :=
  match decodePosfix p [] with
  | some [d] => some d
  | _ => none

/-- Round-trip total da travessia pós-fixada. -/
theorem decodePosfixUnico_posfix {n : ℕ} (d : Dag n) :
    decodePosfixUnico (posfix d) = some d := by
  simp [decodePosfixUnico, decodePosfix_posfix]

/-- Portanto a própria travessia é injetiva. -/
theorem posfix_injective {n : ℕ} : Function.Injective (@posfix n) := by
  intro a b h
  have hab := congrArg (@decodePosfixUnico n) h
  simpa only [decodePosfixUnico_posfix, Option.some.injEq] using hab

end TGLExt.PostfixDAGNaFita


namespace TGLExt.LeitorPosfixNaFita

open CLRS.Chapter34
open TGLExt.TraducaoTuring
open TGLExt.ODAGDaEliminacao
open TGLExt.PostfixDAGNaFita

/-- Reconhece uma instrução e devolve o sufixo ainda não lido. -/
def decodeInstrucaoSimbolo {n : ℕ} : List CircuitSym → Option (Instrucao n × List CircuitSym)
  | .constFalseMark :: rest => some (.falso, rest)
  | .constTrueMark :: rest => some (.verdadeiro, rest)
  | .andMark :: rest => some (.e, rest)
  | .orMark :: rest => some (.ou, rest)
  | .inputMark :: sinal :: rest =>
      match sinal with
      | .constFalseMark | .constTrueMark =>
          match decNat rest with
          | none => none
          | some (i, sufixo) =>
              if h : i < n then
                some (.letra { var := ⟨i, h⟩, pos := sinal = .constTrueMark }, sufixo)
              else none
      | _ => none
  | _ => none

/-- Todo bloco codificado é reconhecido exatamente como a instrução original. -/
theorem decodeInstrucaoSimbolo_encode {n : ℕ} (ins : Instrucao n) (rest : List CircuitSym) :
    decodeInstrucaoSimbolo (encodeInstrucao ins ++ rest) = some (ins, rest) := by
  cases ins with
  | falso => rfl
  | verdadeiro => rfl
  | e => rfl
  | ou => rfl
  | letra l =>
      rcases l with ⟨v, p⟩
      cases p <;>
        simp [encodeInstrucao, decodeInstrucaoSimbolo, decNat_encNat, v.isLt]

/-- Todo bloco tem ao menos um símbolo. -/
theorem encodeInstrucao_nonempty {n : ℕ} (ins : Instrucao n) :
    1 ≤ (encodeInstrucao ins).length := by
  cases ins with
  | letra l => simp [encodeInstrucao, encNat]
  | _ => rfl

/-- O número de instruções não excede o comprimento da serialização. -/
theorem length_le_encodePosfix_length {n : ℕ} (p : List (Instrucao n)) :
    p.length ≤ (encodePosfix p).length := by
  induction p with
  | nil => rfl
  | cons ins p ih =>
      have h := encodeInstrucao_nonempty ins
      simp only [encodePosfix, List.flatMap_cons, List.length_append, List.length_cons] at ih ⊢
      omega

/-- Parser do fluxo inteiro, com combustível explícito e parada em lista vazia. -/
def decodeProgramaFuel {n : ℕ} : ℕ → List CircuitSym → Option (List (Instrucao n))
  | 0, _ => none
  | _ + 1, [] => some []
  | fuel + 1, input =>
      match decodeInstrucaoSimbolo input with
      | none => none
      | some (ins, rest) =>
          match decodeProgramaFuel fuel rest with
          | none => none
          | some instrucoes => some (ins :: instrucoes)

/-- O parser reconhece o fluxo serializado quando há mais combustível que instruções. -/
theorem decodeProgramaFuel_encodePosfix {n : ℕ} (p : List (Instrucao n)) :
    ∀ fuel : ℕ, p.length < fuel → decodeProgramaFuel fuel (encodePosfix p) = some p := by
  induction p with
  | nil =>
      intro fuel hf
      cases fuel with
      | zero => simp at hf
      | succ fuel => rfl
  | cons ins p ih =>
      intro fuel hf
      simp only [encodePosfix] at ih
      cases fuel with
      | zero => simp at hf
      | succ fuel =>
          have hp : p.length < fuel := by simp at hf; omega
          cases ins with
          | letra l =>
              rcases l with ⟨v, sign⟩
              cases sign <;>
                simp [encodePosfix, encodeInstrucao, decodeProgramaFuel,
                  decodeInstrucaoSimbolo, decNat_encNat, v.isLt, ih fuel hp]
          | _ =>
              simp [encodePosfix, encodeInstrucao, decodeProgramaFuel,
                decodeInstrucaoSimbolo, ih fuel hp]

/-- O parser total usa o comprimento da fita mais um como combustível. -/
def decodePrograma {n : ℕ} (input : List CircuitSym) : Option (List (Instrucao n)) :=
  decodeProgramaFuel (input.length + 1) input

/-- Round-trip total da serialização de qualquer lista de instruções. -/
theorem decodePrograma_encodePosfix {n : ℕ} (p : List (Instrucao n)) :
    decodePrograma (encodePosfix p) = some p := by
  unfold decodePrograma
  apply decodeProgramaFuel_encodePosfix
  have h := length_le_encodePosfix_length p
  omega

/-- A serialização de programas pós-fixados é injetiva. -/
theorem encodePosfix_injective {n : ℕ} : Function.Injective (@encodePosfix n) := by
  intro p q h
  have hpq := congrArg (@decodePrograma n) h
  simpa only [decodePrograma_encodePosfix, Option.some.injEq] using hpq

/-- O codec físico de um DAG é a serialização da sua travessia pós-fixada. -/
def encodeDagPostfix {n : ℕ} (d : Dag n) : List CircuitSym := encodePosfix (posfix d)

/-- O codec físico pós-fixado de DAGs é injetivo. -/
theorem encodeDagPostfix_injective {n : ℕ} : Function.Injective (@encodeDagPostfix n) := by
  intro a b h
  exact posfix_injective (encodePosfix_injective h)

end TGLExt.LeitorPosfixNaFita


namespace TGLExt.EstadoPosfixNaFita

open CLRS.Chapter34
open TGLExt.TraducaoTuring
open TGLExt.ODAGDaEliminacao
open TGLExt.PostfixDAGNaFita

/-- Uma pilha de IDs é uma tabela de números unários terminados. -/
def codigoPilha (pilha : List ℕ) : List (TM2ProcuraCodigos.Simbolo CircuitSym) :=
  TM2ProcuraCodigos.codigoTabela (pilha.map encNat)

/-- Estado completo: pilha, separador externo e tabela de nós. -/
def codigoEstado {n : ℕ} (pilha : List ℕ) (t : List (No n)) :
    List (TM2ProcuraCodigos.Simbolo CircuitSym) :=
  codigoPilha pilha ++ .separador :: TM2ProcuraCodigos.codigoTabela (t.map TM2ProcuraNo.encodeNo)

/-- Entrada de um passo: instrução e estado, separados por uma marca externa. -/
def entradaInstrucao {n : ℕ} (ins : Instrucao n) (pilha : List ℕ) (t : List (No n)) :
    List (TM2ProcuraCodigos.Simbolo CircuitSym) :=
  TM2ProcuraCodigos.codigoLinha (encodeInstrucao ins) ++ .separador :: codigoEstado pilha t

/-- Tamanho exato do estado serializado. -/
theorem codigoEstado_length {n : ℕ} (pilha : List ℕ) (t : List (No n)) :
    (codigoEstado pilha t).length =
      (codigoPilha pilha).length +
        (TM2ProcuraCodigos.codigoTabela (t.map TM2ProcuraNo.encodeNo)).length + 1 := by
  simp [codigoEstado, Nat.add_assoc]

/-- Todo ID na pilha é uma referência válida na tabela corrente. -/
def PilhaValida {n : ℕ} (pilha : List ℕ) (t : List (No n)) : Prop :=
  ∀ i ∈ pilha, i < t.length

/-- O interning preserva os IDs antigos e valida o ID devolvido no topo. -/
theorem pilhaValida_cons_internoNo {n : ℕ} (no : No n) (t : List (No n))
    (pilha : List ℕ) (h : PilhaValida pilha t) :
    PilhaValida ((internoNo no t).2 :: pilha) (internoNo no t).1 := by
  intro i hi
  simp only [List.mem_cons] at hi
  rcases hi with rfl | hi
  · exact internoNo_limite no t
  · exact lt_of_lt_of_le (h i hi) (extensao_length (internoNo_extensao no t))

/-- Toda instrução preserva a validade da pilha, inclusive entradas E/OU malformadas. -/
theorem executaInstrucao_pilhaValida {n : ℕ} (ins : Instrucao n)
    (s : List ℕ × List (No n)) (h : PilhaValida s.1 s.2) :
    PilhaValida (executaInstrucao ins s).1 (executaInstrucao ins s).2 := by
  rcases s with ⟨pilha, t⟩
  cases ins with
  | falso => exact pilhaValida_cons_internoNo _ _ _ h
  | verdadeiro => exact pilhaValida_cons_internoNo _ _ _ h
  | letra l => exact pilhaValida_cons_internoNo _ _ _ h
  | e =>
      cases pilha with
      | nil => exact h
      | cons b pilha =>
          cases pilha with
          | nil => exact h
          | cons a rest =>
              apply pilhaValida_cons_internoNo
              intro i hi
              exact h i (List.mem_cons_of_mem _ (List.mem_cons_of_mem _ hi))
  | ou =>
      cases pilha with
      | nil => exact h
      | cons b pilha =>
          cases pilha with
          | nil => exact h
          | cons a rest =>
              apply pilhaValida_cons_internoNo
              intro i hi
              exact h i (List.mem_cons_of_mem _ (List.mem_cons_of_mem _ hi))

/-- O laço inteiro preserva a validade da pilha. -/
theorem executa_pilhaValida {n : ℕ} (p : List (Instrucao n))
    (s : List ℕ × List (No n)) (h : PilhaValida s.1 s.2) :
    PilhaValida (executa p s).1 (executa p s).2 := by
  induction p generalizing s with
  | nil => exact h
  | cons ins p ih =>
      exact ih (executaInstrucao ins s) (executaInstrucao_pilhaValida ins s h)

end TGLExt.EstadoPosfixNaFita


namespace TGLExt.AtualizaEstadoPosfix

open StateTransition
open CLRS.Chapter34
open CLRS.Chapter34.Turing.PolyBuilder
open TGLExt.ODAGDaEliminacao
open TGLExt.PostfixDAGNaFita
open TGLExt.EstadoPosfixNaFita

/-- Controle da atualização: lê pilha/tabela, conta o novo ID e reescreve o estado. -/
inductive Rotulo where
  | lePilha | pilhaNo (s : TM2ProcuraCodigos.Simbolo CircuitSym)
  | leTabela | tabelaNo (s : TM2ProcuraCodigos.Simbolo CircuitSym)
  | leResposta | incResposta | emiteTabela | emiteTabelaNo (s : TM2ProcuraCodigos.Simbolo CircuitSym)
  | emiteSeparador | emitePilha | emitePilhaNo (s : TM2ProcuraCodigos.Simbolo CircuitSym)
  | emiteFim | emiteEnd | emiteArgs | emiteArg | fim
  deriving DecidableEq, Fintype

noncomputable def programa :
    Program (TM2ProcuraCodigos.Simbolo CircuitSym) (TM2ProcuraCodigos.Simbolo CircuitSym) where
  Label := Rotulo
  main := .lePilha
  op
    | .lePilha => .popInput .fim fun s => if s = .separador then .leTabela else .pilhaNo s
    | .pilhaNo s => .pushWork₁ s .lePilha
    | .leTabela => .popInput .fim fun s => if s = .separador then .leResposta else .tabelaNo s
    | .tabelaNo s => .pushWork₂ s .leTabela
    | .leResposta => .popInput .emiteTabela fun s =>
        if s = TGLExt.boolBit false then .incResposta else .fim
    | .incResposta => .inc₁ .leResposta
    | .emiteTabela => .popWork₂ .emiteSeparador fun s => .emiteTabelaNo s
    | .emiteTabelaNo s => .pushOutput s .emiteTabela
    | .emiteSeparador => .pushOutput .separador .emitePilha
    | .emitePilha => .popWork₁ .emiteFim fun s => .emitePilhaNo s
    | .emitePilhaNo s => .pushOutput s .emitePilha
    | .emiteFim => .pushOutput .fimRegistro .emiteEnd
    | .emiteEnd => .pushOutput (.dado .endMark) .emiteArgs
    | .emiteArgs => .dec₁ .fim .emiteArg
    | .emiteArg => .pushOutput (.dado .argMark) .emiteArgs
    | .fim => .halt

/-- Configuração com as duas pilhas, a saída, o contador e os dois buffers. -/
noncomputable def cfg (rotulo : Rotulo)
    (entrada : List (TM2ProcuraCodigos.Simbolo CircuitSym))
    (pilha tabela : List (TM2ProcuraCodigos.Simbolo CircuitSym) := [])
    (saida : List (TM2ProcuraCodigos.Simbolo CircuitSym) := [])
    (contador : List Unit := [])
    (bufferA bufferB : Option (TM2ProcuraCodigos.Simbolo CircuitSym) := none)
    (teste : Bool := false) : BuilderCfg programa :=
  { initialCfg programa entrada with
    label := some rotulo
    buffer₁ := bufferA
    buffer₂ := bufferB
    test := teste
    work₁ := pilha
    work₂ := tabela
    output := saida
    counter₁ := contador }

/-- A leitura da pilha termina no primeiro separador, com a pilha invertida em work₁. -/
private theorem lePilha_eval (pilhaEntrada resto tabela saida acumulada :
    List (TM2ProcuraCodigos.Simbolo CircuitSym))
    (contador : List Unit) (bufferA bufferB : Option (TM2ProcuraCodigos.Simbolo CircuitSym))
    (hsem : ∀ s ∈ pilhaEntrada, s ≠ .separador) :
    (flip Option.bind (step programa))^[2 * pilhaEntrada.length + 1]
      (some (cfg .lePilha (pilhaEntrada ++ .separador :: resto) acumulada tabela saida
        contador bufferA bufferB)) =
    some (cfg .leTabela resto (pilhaEntrada.reverse ++ acumulada) tabela saida contador
      (some .separador) bufferB) := by
  induction pilhaEntrada generalizing acumulada bufferA with
  | nil => rfl
  | cons a pilhaEntrada ih =>
      have ha : a ≠ .separador := hsem a (by simp)
      have htail : ∀ s ∈ pilhaEntrada, s ≠ .separador :=
        fun s hs => hsem s (List.mem_cons_of_mem _ hs)
      rw [show 2 * (a :: pilhaEntrada).length + 1 =
        (2 * pilhaEntrada.length + 1) + 1 + 1 by simp; omega,
        Function.iterate_succ_apply, Function.iterate_succ_apply]
      have hstep :
          (flip Option.bind (step programa))
            ((flip Option.bind (step programa))
              (some (cfg .lePilha (a :: pilhaEntrada ++ .separador :: resto)
                acumulada tabela saida contador bufferA bufferB))) =
          some (cfg .lePilha (pilhaEntrada ++ .separador :: resto)
            (a :: acumulada) tabela saida contador (some a) bufferB) := by
        simp [step, stepOp, cfg, programa, initialCfg, flip, Option.bind, ha]
      rw [hstep]
      simpa [List.reverse_cons, List.append_assoc] using ih (a :: acumulada) (some a) htail

/-- A leitura da tabela usa a segunda pilha e termina na resposta. -/
private theorem leTabela_eval (tabelaEntrada resto pilha saida acumulada :
    List (TM2ProcuraCodigos.Simbolo CircuitSym))
    (contador : List Unit) (bufferA bufferB : Option (TM2ProcuraCodigos.Simbolo CircuitSym))
    (hsem : ∀ s ∈ tabelaEntrada, s ≠ .separador) :
    (flip Option.bind (step programa))^[2 * tabelaEntrada.length + 1]
      (some (cfg .leTabela (tabelaEntrada ++ .separador :: resto) pilha acumulada saida
        contador bufferA bufferB)) =
    some (cfg .leResposta resto pilha (tabelaEntrada.reverse ++ acumulada) saida contador
      (some .separador) bufferB) := by
  induction tabelaEntrada generalizing acumulada bufferA with
  | nil => rfl
  | cons a tabelaEntrada ih =>
      have ha : a ≠ .separador := hsem a (by simp)
      have htail : ∀ s ∈ tabelaEntrada, s ≠ .separador :=
        fun s hs => hsem s (List.mem_cons_of_mem _ hs)
      rw [show 2 * (a :: tabelaEntrada).length + 1 =
        (2 * tabelaEntrada.length + 1) + 1 + 1 by simp; omega,
        Function.iterate_succ_apply, Function.iterate_succ_apply]
      have hstep :
          (flip Option.bind (step programa))
            ((flip Option.bind (step programa))
              (some (cfg .leTabela (a :: tabelaEntrada ++ .separador :: resto)
                pilha acumulada saida contador bufferA bufferB))) =
          some (cfg .leTabela (tabelaEntrada ++ .separador :: resto)
            pilha (a :: acumulada) saida contador (some a) bufferB) := by
        simp [step, stepOp, cfg, programa, initialCfg, flip, Option.bind, ha]
      rw [hstep]
      simpa [List.reverse_cons, List.append_assoc] using ih (a :: acumulada) (some a) htail

/-- Cada zero do índice acrescenta uma unidade ao contador. -/
private theorem leResposta_eval (i : ℕ)
    (pilha tabela saida : List (TM2ProcuraCodigos.Simbolo CircuitSym))
    (contador : List Unit) (bufferA bufferB : Option (TM2ProcuraCodigos.Simbolo CircuitSym))
    (teste : Bool) :
    (flip Option.bind (step programa))^[2 * i + 1]
      (some (cfg .leResposta (List.replicate i (TGLExt.boolBit false)) pilha tabela saida
        contador bufferA bufferB teste)) =
    some (cfg .emiteTabela [] pilha tabela saida (List.replicate i () ++ contador)
      none bufferB teste) := by
  induction i generalizing contador bufferA with
  | zero => rfl
  | succ i ih =>
      rw [show 2 * (i + 1) + 1 = (2 * i + 1) + 1 + 1 by omega,
        Function.iterate_succ_apply, Function.iterate_succ_apply]
      change (flip Option.bind (step programa))^[2 * i + 1]
        (some (cfg .leResposta (List.replicate i (TGLExt.boolBit false)) pilha tabela saida
          (() :: contador) (some (TGLExt.boolBit false)) bufferB teste)) = _
      simpa [List.replicate_add, List.append_assoc] using
        ih (() :: contador) (some (TGLExt.boolBit false))

/-- A nova tabela é emitida na ordem original. -/
private theorem emiteTabela_eval (tabela pilha saida : List (TM2ProcuraCodigos.Simbolo CircuitSym))
    (contador : List Unit) (bufferA bufferB : Option (TM2ProcuraCodigos.Simbolo CircuitSym))
    (teste : Bool) :
    (flip Option.bind (step programa))^[2 * tabela.length + 1]
      (some (cfg .emiteTabela [] pilha tabela saida contador bufferA bufferB teste)) =
    some (cfg .emiteSeparador [] pilha [] (tabela.reverse ++ saida) contador bufferA none teste) := by
  induction tabela generalizing saida bufferB with
  | nil => rfl
  | cons a tabela ih =>
      rw [show 2 * (a :: tabela).length + 1 = (2 * tabela.length + 1) + 1 + 1 by simp; omega,
        Function.iterate_succ_apply, Function.iterate_succ_apply]
      change (flip Option.bind (step programa))^[2 * tabela.length + 1]
        (some (cfg .emiteTabela [] pilha tabela (a :: saida) contador bufferA (some a) teste)) = _
      simpa [List.reverse_cons, List.append_assoc] using ih (a :: saida) (some a)

private theorem emiteSeparador_eval (pilha saida : List (TM2ProcuraCodigos.Simbolo CircuitSym))
    (contador : List Unit) (bufferA bufferB : Option (TM2ProcuraCodigos.Simbolo CircuitSym))
    (teste : Bool) :
    (flip Option.bind (step programa))
      (some (cfg .emiteSeparador [] pilha [] saida contador bufferA bufferB teste)) =
    some (cfg .emitePilha [] pilha [] (.separador :: saida) contador bufferA bufferB teste) := by
  rfl

/-- A pilha antiga é reemitida sem alteração depois do novo registro. -/
private theorem emitePilha_eval (pilha saida : List (TM2ProcuraCodigos.Simbolo CircuitSym))
    (contador : List Unit) (bufferA bufferB : Option (TM2ProcuraCodigos.Simbolo CircuitSym))
    (teste : Bool) :
    (flip Option.bind (step programa))^[2 * pilha.length + 1]
      (some (cfg .emitePilha [] pilha [] saida contador bufferA bufferB teste)) =
    some (cfg .emiteFim [] [] [] (pilha.reverse ++ saida) contador none bufferB teste) := by
  induction pilha generalizing saida bufferA with
  | nil => rfl
  | cons a pilha ih =>
      rw [show 2 * (a :: pilha).length + 1 = (2 * pilha.length + 1) + 1 + 1 by simp; omega,
        Function.iterate_succ_apply, Function.iterate_succ_apply]
      change (flip Option.bind (step programa))^[2 * pilha.length + 1]
        (some (cfg .emitePilha [] pilha [] (a :: saida) contador (some a) bufferB teste)) = _
      simpa [List.reverse_cons, List.append_assoc] using ih (a :: saida) (some a)

private theorem emiteFim_eval (saida : List (TM2ProcuraCodigos.Simbolo CircuitSym))
    (contador : List Unit) (bufferA bufferB : Option (TM2ProcuraCodigos.Simbolo CircuitSym))
    (teste : Bool) :
    (flip Option.bind (step programa))
      (some (cfg .emiteFim [] [] [] saida contador bufferA bufferB teste)) =
    some (cfg .emiteEnd [] [] [] (.fimRegistro :: saida) contador bufferA bufferB teste) := by
  rfl

private theorem emiteEnd_eval (saida : List (TM2ProcuraCodigos.Simbolo CircuitSym))
    (contador : List Unit) (bufferA bufferB : Option (TM2ProcuraCodigos.Simbolo CircuitSym))
    (teste : Bool) :
    (flip Option.bind (step programa))
      (some (cfg .emiteEnd [] [] [] saida contador bufferA bufferB teste)) =
    some (cfg .emiteArgs [] [] [] (.dado .endMark :: saida) contador bufferA bufferB teste) := by
  rfl

private theorem replicate_cons_append {α : Type} (a : α) (i : ℕ) (xs : List α) :
    List.replicate i a ++ a :: xs = a :: (List.replicate i a ++ xs) := by
  induction i with
  | zero => rfl
  | succ i ih => simp [List.replicate_succ, ih]

/-- O contador é drenado como os `argMark` do novo índice. -/
private theorem emiteArgs_eval (i : ℕ) (saida : List (TM2ProcuraCodigos.Simbolo CircuitSym))
    (bufferA bufferB : Option (TM2ProcuraCodigos.Simbolo CircuitSym)) (teste : Bool) :
    (flip Option.bind (step programa))^[2 * i + 1]
      (some (cfg .emiteArgs [] [] [] saida (List.replicate i ()) bufferA bufferB teste)) =
    some (cfg .fim [] [] []
      (List.replicate i (.dado .argMark) ++ saida) [] bufferA bufferB false) := by
  induction i generalizing saida teste with
  | zero => rfl
  | succ i ih =>
      rw [show 2 * (i + 1) + 1 = (2 * i + 1) + 1 + 1 by omega,
        Function.iterate_succ_apply, Function.iterate_succ_apply]
      simp only [List.replicate_succ]
      change (flip Option.bind (step programa))^[2 * i + 1]
        (some (cfg .emiteArgs [] [] [] (.dado .argMark :: saida)
          (List.replicate i ()) bufferA bufferB true)) = _
      simpa [replicate_cons_append] using ih (.dado .argMark :: saida) true

private theorem fim_eval (saida : List (TM2ProcuraCodigos.Simbolo CircuitSym))
    (bufferA bufferB : Option (TM2ProcuraCodigos.Simbolo CircuitSym)) (teste : Bool) :
    (flip Option.bind (step programa))
      (some (cfg .fim [] [] [] saida [] bufferA bufferB teste)) =
    some (haltCfg programa saida) := by
  rfl

private theorem codigo_semSeparador (linhas : List (List CircuitSym)) :
    ∀ s ∈ TM2ProcuraCodigos.codigoTabela linhas, s ≠ .separador := by
  induction linhas with
  | nil => simp [TM2ProcuraCodigos.codigoTabela]
  | cons linha linhas ih =>
      intro s hs
      simp only [TM2ProcuraCodigos.codigoTabela, List.flatMap_cons, List.mem_append] at hs
      rcases hs with hs | hs
      · simp only [TM2ProcuraCodigos.codigoLinha, List.mem_map, List.mem_singleton] at hs
        rcases hs with hs | hs
        · obtain ⟨a, _, rfl⟩ := hs
          simp
        · subst s
          simp
      · exact ih s hs

private theorem compor {α : Type} (F : Option α → Option α) {n m : ℕ} {x y z : Option α}
    (hxy : F^[n] x = y) (hyz : F^[m] y = z) : F^[m + n] x = z := by
  rw [Function.iterate_add_apply, hxy, hyz]

private theorem umaEtapa {α : Type} (F : Option α → Option α) {x y : Option α}
    (h : F x = y) : F^[1] x = y := by simpa

/-- Entrada da atualização: pilha anterior e resultado completo do interning. -/
def entradaAtualiza {n : ℕ} (pilha : List ℕ) (r : List (No n) × ℕ) :
    List (TM2ProcuraCodigos.Simbolo CircuitSym) :=
  codigoPilha pilha ++ .separador :: InternoNaFita.codigoResultadoInterno r

/-- Custo total linear na pilha, na tabela e no novo índice. -/
def passosAtualiza {n : ℕ} (pilha : List ℕ) (r : List (No n) × ℕ) : ℕ :=
  4 * (codigoPilha pilha).length +
    4 * (TM2ProcuraCodigos.codigoTabela (r.1.map TM2ProcuraNo.encodeNo)).length +
    4 * r.2 + 10

/-- A atualização produz o estado com o novo índice no topo e a nova tabela. -/
def atualiza_run {n : ℕ} (pilha : List ℕ) (r : List (No n) × ℕ) :
    EvalsToInTime (step programa) (initialCfg programa (entradaAtualiza pilha r))
      (some (haltCfg programa (codigoEstado (r.2 :: pilha) r.1)))
      (passosAtualiza pilha r) := by
  let P := codigoPilha pilha
  let T := TM2ProcuraCodigos.codigoTabela (r.1.map TM2ProcuraNo.encodeNo)
  have h1 := lePilha_eval P
    (T ++ .separador :: List.replicate r.2 (.fimRegistro)) [] [] [] [] none none
    (fun s hs => codigo_semSeparador (pilha.map encNat) s (by simpa [P, codigoPilha] using hs))
  have h2 := leTabela_eval T (List.replicate r.2 (.fimRegistro)) P.reverse [] [] []
    (some .separador) none
    (fun s hs => codigo_semSeparador (r.1.map TM2ProcuraNo.encodeNo) s (by simpa [T] using hs))
  have h3 := leResposta_eval r.2 P.reverse T.reverse [] [] (some .separador) none false
  have h4 := emiteTabela_eval T.reverse P.reverse [] (List.replicate r.2 ()) none none false
  have h5 := umaEtapa _ (emiteSeparador_eval P.reverse T (List.replicate r.2 ()) none none false)
  have h6 := emitePilha_eval P.reverse (.separador :: T) (List.replicate r.2 ()) none none false
  have h7 := umaEtapa _ (emiteFim_eval (P ++ .separador :: T)
    (List.replicate r.2 ()) none none false)
  have h8 := umaEtapa _ (emiteEnd_eval (.fimRegistro :: (P ++ .separador :: T))
    (List.replicate r.2 ()) none none false)
  have h9 := emiteArgs_eval r.2 (.dado .endMark :: .fimRegistro :: (P ++ .separador :: T))
    none none false
  have h10 := umaEtapa _ (fim_eval
    (List.replicate r.2 (.dado .argMark) ++
      .dado .endMark :: .fimRegistro :: (P ++ .separador :: T)) none none false)
  simp only [List.append_nil, List.reverse_reverse] at h1 h2 h3 h4 h6 h10
  have h12 := compor (flip Option.bind (step programa)) h1 h2
  have h123 := compor (flip Option.bind (step programa)) h12 h3
  have h1234 := compor (flip Option.bind (step programa)) h123 h4
  have h12345 := compor (flip Option.bind (step programa)) h1234 h5
  have h123456 := compor (flip Option.bind (step programa)) h12345 h6
  have h1234567 := compor (flip Option.bind (step programa)) h123456 h7
  have h12345678 := compor (flip Option.bind (step programa)) h1234567 h8
  have h123456789 := compor (flip Option.bind (step programa)) h12345678 h9
  have hAll := compor (flip Option.bind (step programa)) h123456789 h10
  have htempo :
      1 + (2 * r.2 + 1 + (1 + (1 + (2 * P.reverse.length + 1 +
        (1 + (2 * T.reverse.length + 1 + (2 * r.2 + 1 +
          (2 * T.length + 1 + (2 * P.length + 1))))))))) =
      passosAtualiza pilha r := by
    simp [passosAtualiza, P, T]
    omega
  rw [← htempo]
  refine ⟨⟨_, ?_⟩, le_rfl⟩
  change (flip Option.bind (step programa))^[1 + (2 * r.2 + 1 +
    (1 + (1 + (2 * P.reverse.length + 1 + (1 + (2 * T.reverse.length + 1 +
      (2 * r.2 + 1 + (2 * T.length + 1 + (2 * P.length + 1)))))))))]
    (some (cfg .lePilha (entradaAtualiza pilha r) [] [] [] [] none none false)) = _
  simpa only [P, T, entradaAtualiza, codigoEstado, codigoPilha,
    InternoNaFita.codigoResultadoInterno, TM2ProcuraCodigos.codigoResposta,
    TM2ProcuraCodigos.codigoTabela, TM2ProcuraCodigos.codigoLinha,
    TGLExt.boolBit, encNat, List.map_append, List.map_cons, List.map_nil,
    List.map_replicate, List.map_reverse, List.flatMap_cons, List.flatMap_nil,
    List.reverse_append, List.reverse_cons, List.reverse_reverse,
    List.singleton_append, List.append_assoc, if_true, if_false,
    Bool.false_eq_true, List.cons_append, List.nil_append] using hAll

/-- Atualizar pilha e tabela depois de internar um nó é uma transição
TM2 polinomial. -/
noncomputable def atualizaEstado_computaEmTempoPolinomial (n : ℕ) :
    Turing.TM2ComputableInPolyTime
      (fun p : List ℕ × (List (No n) × ℕ) => entradaAtualiza p.1 p.2)
      (fun s : List ℕ × List (No n) => codigoEstado s.1 s.2)
      (fun p => (p.2.2 :: p.1, p.2.1)) := by
  let tempo : Polynomial ℕ := 4 * Polynomial.X + 2
  refine
    { tm := compile programa
      inputAlphabet := Equiv.refl _
      outputAlphabet := Equiv.refl _
      time := tempo
      outputsFun := ?_ }
  intro p
  rcases p with ⟨pilha, t, i⟩
  have h := compile_evalsToInTime programa (atualiza_run pilha (t, i))
  simp only [compile, Equiv.refl]
  simp only [List.map_id]
  have hcompiled : Turing.TM2OutputsInTime (compile programa)
      (entradaAtualiza pilha (t, i))
      (some (codigoEstado (i :: pilha) t))
      (passosAtualiza pilha (t, i)) := by
    simpa [Turing.TM2OutputsInTime, encodeCfg_initialCfg,
      encodeCfg_haltCfg, Option.map_some] using h
  refine ⟨hcompiled.toEvalsTo, hcompiled.steps_le_m.trans ?_⟩
  simp [tempo, passosAtualiza, entradaAtualiza,
    InternoNaFita.codigoResultadoInterno,
    TM2ProcuraCodigos.codigoResposta, TGLExt.boolBit,
    Polynomial.eval_add, Polynomial.eval_mul, Polynomial.eval_X]
  omega

end TGLExt.AtualizaEstadoPosfix


namespace TGLExt.FolhaPosfixNaFita

open StateTransition
open CLRS.Chapter34
open CLRS.Chapter34.Turing.PolyBuilder
open TGLExt.ODAGDaEliminacao
open TGLExt.EstadoPosfixNaFita

/-- Entrada de uma folha já selecionada: pilha, depois consulta e tabela. -/
def entradaFolhaPronta {n : ℕ} (no : No n) (pilha : List ℕ) (t : List (No n)) :
    List (TM2ProcuraCodigos.Simbolo CircuitSym) :=
  codigoPilha pilha ++ .separador ::
    TM2ProcuraCodigos.entradaBusca (TM2ProcuraNo.encodeNo no)
      (t.map TM2ProcuraNo.encodeNo)

/-- A primeira máquina conserva a pilha e seu separador. -/
inductive RotuloPreserva where
  | le | leNo (s : TM2ProcuraCodigos.Simbolo CircuitSym) | marca | descarta
  | emite | emiteNo (s : TM2ProcuraCodigos.Simbolo CircuitSym) | fim
  deriving DecidableEq, Fintype

noncomputable def programaPreserva :
    Program (TM2ProcuraCodigos.Simbolo CircuitSym) (TM2ProcuraCodigos.Simbolo CircuitSym) where
  Label := RotuloPreserva
  main := .le
  op
    | .le => .popInput .marca fun s => if s = .separador then .marca else .leNo s
    | .leNo s => .pushWork₁ s .le
    | .marca => .pushOutput .separador .descarta
    | .descarta => .popInput .emite fun _ => .descarta
    | .emite => .popWork₁ .fim fun s => .emiteNo s
    | .emiteNo s => .pushOutput s .emite
    | .fim => .halt

noncomputable def cfgPreserva (rotulo : RotuloPreserva)
    (entrada : List (TM2ProcuraCodigos.Simbolo CircuitSym))
    (trabalho : List (TM2ProcuraCodigos.Simbolo CircuitSym) := [])
    (saida : List (TM2ProcuraCodigos.Simbolo CircuitSym) := [])
    (buffer : Option (TM2ProcuraCodigos.Simbolo CircuitSym) := none) :
    BuilderCfg programaPreserva :=
  { initialCfg programaPreserva entrada with
    label := some rotulo
    buffer₁ := buffer
    work₁ := trabalho
    output := saida }

private theorem lePreserva_eval (prefixo resto trabalho saida :
    List (TM2ProcuraCodigos.Simbolo CircuitSym))
    (buffer : Option (TM2ProcuraCodigos.Simbolo CircuitSym))
    (hsem : ∀ s ∈ prefixo, s ≠ .separador) :
    (flip Option.bind (step programaPreserva))^[2 * prefixo.length + 1]
      (some (cfgPreserva .le (prefixo ++ .separador :: resto) trabalho saida buffer)) =
    some (cfgPreserva .marca resto (prefixo.reverse ++ trabalho) saida (some .separador)) := by
  induction prefixo generalizing trabalho buffer with
  | nil => rfl
  | cons a prefixo ih =>
      have ha : a ≠ .separador := hsem a (by simp)
      have htail : ∀ s ∈ prefixo, s ≠ .separador :=
        fun s hs => hsem s (List.mem_cons_of_mem _ hs)
      rw [show 2 * (a :: prefixo).length + 1 =
        (2 * prefixo.length + 1) + 1 + 1 by simp; omega,
        Function.iterate_succ_apply, Function.iterate_succ_apply]
      have hstep :
          (flip Option.bind (step programaPreserva))
            ((flip Option.bind (step programaPreserva))
              (some (cfgPreserva .le ((a :: prefixo) ++ .separador :: resto)
                trabalho saida buffer))) =
          some (cfgPreserva .le (prefixo ++ .separador :: resto)
            (a :: trabalho) saida (some a)) := by
        simp [step, stepOp, cfgPreserva, programaPreserva, initialCfg, flip, Option.bind, ha]
      rw [hstep]
      simpa [List.reverse_cons, List.append_assoc] using ih (a :: trabalho) (some a) htail

private theorem marcaPreserva_eval (resto trabalho saida :
    List (TM2ProcuraCodigos.Simbolo CircuitSym))
    (buffer : Option (TM2ProcuraCodigos.Simbolo CircuitSym)) :
    (flip Option.bind (step programaPreserva))
      (some (cfgPreserva .marca resto trabalho saida buffer)) =
    some (cfgPreserva .descarta resto trabalho (.separador :: saida) buffer) := by
  rfl

private theorem descartaPreserva_eval (resto trabalho saida :
    List (TM2ProcuraCodigos.Simbolo CircuitSym))
    (buffer : Option (TM2ProcuraCodigos.Simbolo CircuitSym)) :
    (flip Option.bind (step programaPreserva))^[resto.length + 1]
      (some (cfgPreserva .descarta resto trabalho saida buffer)) =
    some (cfgPreserva .emite [] trabalho saida) := by
  induction resto generalizing buffer with
  | nil => rfl
  | cons a resto ih =>
      rw [show (a :: resto).length + 1 = (resto.length + 1) + 1 by simp,
        Function.iterate_succ_apply]
      exact ih (some a)

private theorem emitePreserva_eval (entrada trabalho saida :
    List (TM2ProcuraCodigos.Simbolo CircuitSym))
    (buffer : Option (TM2ProcuraCodigos.Simbolo CircuitSym)) :
    (flip Option.bind (step programaPreserva))^[2 * trabalho.length + 1]
      (some (cfgPreserva .emite entrada trabalho saida buffer)) =
    some (cfgPreserva .fim entrada [] (trabalho.reverse ++ saida)) := by
  induction trabalho generalizing saida buffer with
  | nil => rfl
  | cons a trabalho ih =>
      rw [show 2 * (a :: trabalho).length + 1 =
        (2 * trabalho.length + 1) + 1 + 1 by simp; omega,
        Function.iterate_succ_apply, Function.iterate_succ_apply]
      change (flip Option.bind (step programaPreserva))^[2 * trabalho.length + 1]
        (some (cfgPreserva .emite entrada trabalho (a :: saida) (some a))) = _
      simpa [List.reverse_cons, List.append_assoc] using ih (a :: saida) (some a)

private theorem fimPreserva_eval (saida : List (TM2ProcuraCodigos.Simbolo CircuitSym)) :
    (flip Option.bind (step programaPreserva))
      (some (cfgPreserva .fim [] [] saida)) =
    some (haltCfg programaPreserva saida) := by
  rfl

private theorem comporFolha {α : Type} (F : Option α → Option α) {n m : ℕ} {x y z : Option α}
    (hxy : F^[n] x = y) (hyz : F^[m] y = z) : F^[m + n] x = z := by
  rw [Function.iterate_add_apply, hxy, hyz]

private theorem umaEtapaFolha {α : Type} (F : Option α → Option α) {x y : Option α}
    (h : F x = y) : F^[1] x = y := by simpa

/-- Preservação física da pilha, com custo linear. -/
def preserva_run {n : ℕ} (no : No n) (pilha : List ℕ) (t : List (No n)) :
    EvalsToInTime (step programaPreserva)
      (initialCfg programaPreserva (entradaFolhaPronta no pilha t))
      (some (haltCfg programaPreserva (codigoPilha pilha ++ [.separador])))
      (4 * (codigoPilha pilha).length +
        (TM2ProcuraCodigos.entradaBusca (TM2ProcuraNo.encodeNo no)
          (t.map TM2ProcuraNo.encodeNo)).length + 5) := by
  let P := codigoPilha pilha
  let R := TM2ProcuraCodigos.entradaBusca (TM2ProcuraNo.encodeNo no)
    (t.map TM2ProcuraNo.encodeNo)
  have h1 := lePreserva_eval P R [] [] none
    (fun s hs => AtualizaEstadoPosfix.codigo_semSeparador (pilha.map encNat) s
      (by simpa [P, codigoPilha] using hs))
  have h2 := umaEtapaFolha _ (marcaPreserva_eval R P.reverse [] (some .separador))
  have hD := descartaPreserva_eval R P.reverse [.separador] (some .separador)
  have h3 := emitePreserva_eval [] P.reverse [.separador] none
  have h4 := umaEtapaFolha _ (fimPreserva_eval (P.reverse.reverse ++ [.separador]))
  simp only [List.append_nil, List.reverse_reverse] at h1 h3 h4
  have h12 := comporFolha (flip Option.bind (step programaPreserva)) h1 h2
  have h123 := comporFolha (flip Option.bind (step programaPreserva)) h12 hD
  have h1234 := comporFolha (flip Option.bind (step programaPreserva)) h123 h3
  have hAll := comporFolha (flip Option.bind (step programaPreserva)) h1234 h4
  have htempo :
      1 + (2 * P.reverse.length + 1 + (R.length + 1 + (1 + (2 * P.length + 1)))) =
        4 * P.length + R.length + 5 := by
    simp
    omega
  rw [← htempo]
  refine ⟨⟨_, ?_⟩, le_rfl⟩
  simpa [P, entradaFolhaPronta, cfgPreserva, initialCfg, programaPreserva] using hAll

noncomputable def preservaPilha_computaEmTempoPolinomial (n : ℕ) :
    Turing.TM2ComputableInPolyTime
      (fun p : No n × (List ℕ × List (No n)) => entradaFolhaPronta p.1 p.2.1 p.2.2) id
      (fun p => codigoPilha p.2.1 ++ [.separador]) := by
  let tempo : Polynomial ℕ := 4 * Polynomial.X + 4
  refine
    { tm := compile programaPreserva
      inputAlphabet := Equiv.refl _
      outputAlphabet := Equiv.refl _
      time := tempo
      outputsFun := ?_ }
  intro p
  rcases p with ⟨no, pilha, t⟩
  have h := compile_evalsToInTime programaPreserva (preserva_run no pilha t)
  simp only [compile, Equiv.refl]
  simp only [List.map_id]
  have hcompiled : Turing.TM2OutputsInTime (compile programaPreserva)
      (entradaFolhaPronta no pilha t)
      (some (codigoPilha pilha ++ [.separador]))
      (4 * (codigoPilha pilha).length +
        (TM2ProcuraCodigos.entradaBusca (TM2ProcuraNo.encodeNo no)
          (t.map TM2ProcuraNo.encodeNo)).length + 5) := by
    unfold Turing.TM2OutputsInTime
    simp only [Option.map_some]
    rw [← encodeCfg_initialCfg, ← encodeCfg_haltCfg]
    exact h
  refine ⟨hcompiled.toEvalsTo, hcompiled.steps_le_m.trans ?_⟩
  simp [tempo, entradaFolhaPronta, Polynomial.eval_add, Polynomial.eval_mul, Polynomial.eval_X]
  omega

/-- A segunda máquina descarta a pilha e conserva a entrada do interning. -/
inductive RotuloRemove where
  | pula | carrega | emite | emiteNo (s : TM2ProcuraCodigos.Simbolo CircuitSym) | fim
  deriving DecidableEq, Fintype

noncomputable def programaRemove :
    Program (TM2ProcuraCodigos.Simbolo CircuitSym) (TM2ProcuraCodigos.Simbolo CircuitSym) where
  Label := RotuloRemove
  main := .pula
  op
    | .pula => .popInput .carrega fun s => if s = .separador then .carrega else .pula
    | .carrega => .moveInputWork₁ .emite fun _ => .carrega
    | .emite => .popWork₁ .fim fun s => .emiteNo s
    | .emiteNo s => .pushOutput s .emite
    | .fim => .halt

noncomputable def cfgRemove (rotulo : RotuloRemove)
    (entrada : List (TM2ProcuraCodigos.Simbolo CircuitSym))
    (trabalho : List (TM2ProcuraCodigos.Simbolo CircuitSym) := [])
    (saida : List (TM2ProcuraCodigos.Simbolo CircuitSym) := [])
    (buffer : Option (TM2ProcuraCodigos.Simbolo CircuitSym) := none) :
    BuilderCfg programaRemove :=
  { initialCfg programaRemove entrada with
    label := some rotulo
    buffer₁ := buffer
    work₁ := trabalho
    output := saida }

private theorem pulaRemove_eval (prefixo resto : List (TM2ProcuraCodigos.Simbolo CircuitSym))
    (buffer : Option (TM2ProcuraCodigos.Simbolo CircuitSym))
    (hsem : ∀ s ∈ prefixo, s ≠ .separador) :
    (flip Option.bind (step programaRemove))^[prefixo.length + 1]
      (some (cfgRemove .pula (prefixo ++ .separador :: resto) [] [] buffer)) =
    some (cfgRemove .carrega resto [] [] (some .separador)) := by
  induction prefixo generalizing buffer with
  | nil => rfl
  | cons a prefixo ih =>
      have ha : a ≠ .separador := hsem a (by simp)
      have htail : ∀ s ∈ prefixo, s ≠ .separador :=
        fun s hs => hsem s (List.mem_cons_of_mem _ hs)
      rw [show (a :: prefixo).length + 1 = (prefixo.length + 1) + 1 by simp,
        Function.iterate_succ_apply]
      have hstep : (flip Option.bind (step programaRemove))
          (some (cfgRemove .pula ((a :: prefixo) ++ .separador :: resto) [] [] buffer)) =
        some (cfgRemove .pula (prefixo ++ .separador :: resto) [] [] (some a)) := by
        simp [step, stepOp, cfgRemove, programaRemove, initialCfg, flip, Option.bind, ha]
      rw [hstep]
      exact ih (some a) htail

private theorem carregaRemove_eval (entrada trabalho saida :
    List (TM2ProcuraCodigos.Simbolo CircuitSym))
    (buffer : Option (TM2ProcuraCodigos.Simbolo CircuitSym)) :
    (flip Option.bind (step programaRemove))^[entrada.length + 1]
      (some (cfgRemove .carrega entrada trabalho saida buffer)) =
    some (cfgRemove .emite [] (entrada.reverse ++ trabalho) saida) := by
  induction entrada generalizing trabalho buffer with
  | nil => rfl
  | cons a entrada ih =>
      rw [show (a :: entrada).length + 1 = (entrada.length + 1) + 1 by simp,
        Function.iterate_succ_apply]
      change (flip Option.bind (step programaRemove))^[entrada.length + 1]
        (some (cfgRemove .carrega entrada (a :: trabalho) saida (some a))) = _
      simpa [List.reverse_cons, List.append_assoc] using ih (a :: trabalho) (some a)

private theorem emiteRemove_eval (trabalho saida :
    List (TM2ProcuraCodigos.Simbolo CircuitSym))
    (buffer : Option (TM2ProcuraCodigos.Simbolo CircuitSym)) :
    (flip Option.bind (step programaRemove))^[2 * trabalho.length + 1]
      (some (cfgRemove .emite [] trabalho saida buffer)) =
    some (cfgRemove .fim [] [] (trabalho.reverse ++ saida)) := by
  induction trabalho generalizing saida buffer with
  | nil => rfl
  | cons a trabalho ih =>
      rw [show 2 * (a :: trabalho).length + 1 =
        (2 * trabalho.length + 1) + 1 + 1 by simp; omega,
        Function.iterate_succ_apply, Function.iterate_succ_apply]
      change (flip Option.bind (step programaRemove))^[2 * trabalho.length + 1]
        (some (cfgRemove .emite [] trabalho (a :: saida) (some a))) = _
      simpa [List.reverse_cons, List.append_assoc] using ih (a :: saida) (some a)

private theorem fimRemove_eval (saida : List (TM2ProcuraCodigos.Simbolo CircuitSym)) :
    (flip Option.bind (step programaRemove)) (some (cfgRemove .fim [] [] saida)) =
      some (haltCfg programaRemove saida) := by rfl

/-- Remoção física da pilha, com custo linear em toda a entrada. -/
def remove_run {n : ℕ} (no : No n) (pilha : List ℕ) (t : List (No n)) :
    EvalsToInTime (step programaRemove)
      (initialCfg programaRemove (entradaFolhaPronta no pilha t))
      (some (haltCfg programaRemove
        (TM2ProcuraCodigos.entradaBusca (TM2ProcuraNo.encodeNo no)
          (t.map TM2ProcuraNo.encodeNo))))
      ((codigoPilha pilha).length + 3 *
        (TM2ProcuraCodigos.entradaBusca (TM2ProcuraNo.encodeNo no)
          (t.map TM2ProcuraNo.encodeNo)).length + 4) := by
  let P := codigoPilha pilha
  let R := TM2ProcuraCodigos.entradaBusca (TM2ProcuraNo.encodeNo no)
    (t.map TM2ProcuraNo.encodeNo)
  have h1 := pulaRemove_eval P R none
    (fun s hs => AtualizaEstadoPosfix.codigo_semSeparador (pilha.map encNat) s
      (by simpa [P, codigoPilha] using hs))
  have h2 := carregaRemove_eval R [] [] (some .separador)
  have h3 := emiteRemove_eval R.reverse [] none
  have h4 := umaEtapaFolha _ (fimRemove_eval R.reverse.reverse)
  simp only [List.append_nil, List.reverse_reverse] at h2 h3 h4
  have h12 := comporFolha (flip Option.bind (step programaRemove)) h1 h2
  have h123 := comporFolha (flip Option.bind (step programaRemove)) h12 h3
  have hAll := comporFolha (flip Option.bind (step programaRemove)) h123 h4
  have htempo : 1 + (2 * R.reverse.length + 1 + (R.length + 1 + (P.length + 1))) =
      P.length + 3 * R.length + 4 := by
    simp
    omega
  rw [← htempo]
  refine ⟨⟨_, ?_⟩, le_rfl⟩
  simpa [P, R, entradaFolhaPronta, cfgRemove, initialCfg, programaRemove] using hAll

noncomputable def removePilha_computaEmTempoPolinomial (n : ℕ) :
    Turing.TM2ComputableInPolyTime
      (fun p : No n × (List ℕ × List (No n)) => entradaFolhaPronta p.1 p.2.1 p.2.2)
      (fun q : No n × List (No n) =>
        TM2ProcuraCodigos.entradaBusca (TM2ProcuraNo.encodeNo q.1)
          (q.2.map TM2ProcuraNo.encodeNo))
      (fun p => (p.1, p.2.2)) := by
  let tempo : Polynomial ℕ := 3 * Polynomial.X + 4
  refine
    { tm := compile programaRemove
      inputAlphabet := Equiv.refl _
      outputAlphabet := Equiv.refl _
      time := tempo
      outputsFun := ?_ }
  intro p
  rcases p with ⟨no, pilha, t⟩
  have h := compile_evalsToInTime programaRemove (remove_run no pilha t)
  simp only [compile, Equiv.refl]
  simp only [List.map_id]
  have hcompiled : Turing.TM2OutputsInTime (compile programaRemove)
      (entradaFolhaPronta no pilha t)
      (some (TM2ProcuraCodigos.entradaBusca (TM2ProcuraNo.encodeNo no)
        (t.map TM2ProcuraNo.encodeNo)))
      ((codigoPilha pilha).length + 3 *
        (TM2ProcuraCodigos.entradaBusca (TM2ProcuraNo.encodeNo no)
          (t.map TM2ProcuraNo.encodeNo)).length + 4) := by
    simpa [Turing.TM2OutputsInTime, encodeCfg_initialCfg,
      encodeCfg_haltCfg, Option.map_some] using h
  refine ⟨hcompiled.toEvalsTo, hcompiled.steps_le_m.trans ?_⟩
  simp [tempo, entradaFolhaPronta, Polynomial.eval_add, Polynomial.eval_mul, Polynomial.eval_X]
  omega

/-- Uma folha pronta executa o interning e devolve o estado pós-fixado atualizado. -/
noncomputable def folhaPronta_computaEmTempoPolinomial (n : ℕ) :
    Turing.TM2ComputableInPolyTime
      (fun p : No n × (List ℕ × List (No n)) => entradaFolhaPronta p.1 p.2.1 p.2.2)
      (fun s : List ℕ × List (No n) => codigoEstado s.1 s.2)
      (fun p => ((internoNo p.1 p.2.2).2 :: p.2.1, (internoNo p.1 p.2.2).1)) := by
  let remove := removePilha_computaEmTempoPolinomial n
  let intern := InternoNaFita.internoNo_computaEmTempoPolinomial n
  let internComPilha := Classical.choice
    (Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch remove intern)
  let preserva := preservaPilha_computaEmTempoPolinomial n
  let joined := TM2SameInputQuad.sameInputQuad_computableInPolyTime
    TabelaMaisResposta.encodeSimbolo TabelaMaisResposta.decodeSimbolo
    TabelaMaisResposta.decodeSimbolo_encodeSimbolo preserva internComPilha
  let preparada : Turing.TM2ComputableInPolyTime
      (fun p : No n × (List ℕ × List (No n)) => entradaFolhaPronta p.1 p.2.1 p.2.2)
      (fun r : List ℕ × (List (No n) × ℕ) => AtualizaEstadoPosfix.entradaAtualiza r.1 r.2)
      (fun p => (p.2.1, internoNo p.1 p.2.2)) := by
    refine
      { tm := joined.tm
        inputAlphabet := joined.inputAlphabet
        outputAlphabet := joined.outputAlphabet
        time := joined.time
        outputsFun := ?_ }
    intro p
    simpa only [Function.comp_def, id_eq, AtualizaEstadoPosfix.entradaAtualiza,
      List.append_assoc, List.singleton_append, List.cons_append, List.nil_append] using
      joined.outputsFun p
  let atualiza := AtualizaEstadoPosfix.atualizaEstado_computaEmTempoPolinomial n
  let total := Classical.choice
    (Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch preparada atualiza)
  simpa only [Function.comp_def] using total

end TGLExt.FolhaPosfixNaFita


namespace TGLExt.FolhaPosfixNaFita

open StateTransition
open CLRS.Chapter34
open CLRS.Chapter34.Turing.PolyBuilder
open TGLExt.ODAGDaEliminacao
open TGLExt.EstadoPosfixNaFita

/-- Formato geral de uma fita com pilha antes de um sufixo arbitrário. -/
def entradaComPrefixo (pilha : List ℕ) (resto : List (TM2ProcuraCodigos.Simbolo CircuitSym)) :
    List (TM2ProcuraCodigos.Simbolo CircuitSym) :=
  codigoPilha pilha ++ .separador :: resto

/-- A preservação não depende do conteúdo do sufixo. -/
def preservaGeral_run (pilha : List ℕ) (R : List (TM2ProcuraCodigos.Simbolo CircuitSym)) :
    EvalsToInTime (step programaPreserva)
      (initialCfg programaPreserva (entradaComPrefixo pilha R))
      (some (haltCfg programaPreserva (codigoPilha pilha ++ [.separador])))
      (4 * (codigoPilha pilha).length + R.length + 5) := by
  let P := codigoPilha pilha
  have h1 := lePreserva_eval P R [] [] none
    (fun s hs => AtualizaEstadoPosfix.codigo_semSeparador (pilha.map encNat) s
      (by simpa [P, codigoPilha] using hs))
  have h2 := umaEtapaFolha _ (marcaPreserva_eval R P.reverse [] (some .separador))
  have hD := descartaPreserva_eval R P.reverse [.separador] (some .separador)
  have h3 := emitePreserva_eval [] P.reverse [.separador] none
  have h4 := umaEtapaFolha _ (fimPreserva_eval (P.reverse.reverse ++ [.separador]))
  simp only [List.append_nil, List.reverse_reverse] at h1 h3 h4
  have h12 := comporFolha (flip Option.bind (step programaPreserva)) h1 h2
  have h123 := comporFolha (flip Option.bind (step programaPreserva)) h12 hD
  have h1234 := comporFolha (flip Option.bind (step programaPreserva)) h123 h3
  have hAll := comporFolha (flip Option.bind (step programaPreserva)) h1234 h4
  have htempo :
      1 + (2 * P.reverse.length + 1 + (R.length + 1 + (1 + (2 * P.length + 1)))) =
        4 * P.length + R.length + 5 := by
    simp
    omega
  rw [← htempo]
  refine ⟨⟨_, ?_⟩, le_rfl⟩
  simpa [P, entradaComPrefixo, cfgPreserva, initialCfg, programaPreserva] using hAll

/-- Preservação polinomial de qualquer prefixo de pilha. -/
noncomputable def preservaPrefixo_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime
      (fun p : List ℕ × List (TM2ProcuraCodigos.Simbolo CircuitSym) =>
        entradaComPrefixo p.1 p.2) id
      (fun p => codigoPilha p.1 ++ [.separador]) := by
  let tempo : Polynomial ℕ := 4 * Polynomial.X + 4
  refine
    { tm := compile programaPreserva
      inputAlphabet := Equiv.refl _
      outputAlphabet := Equiv.refl _
      time := tempo
      outputsFun := ?_ }
  intro p
  rcases p with ⟨pilha, R⟩
  have h := compile_evalsToInTime programaPreserva (preservaGeral_run pilha R)
  simp only [compile, Equiv.refl]
  simp only [List.map_id]
  have hcompiled : Turing.TM2OutputsInTime (compile programaPreserva)
      (entradaComPrefixo pilha R) (some (codigoPilha pilha ++ [.separador]))
      (4 * (codigoPilha pilha).length + R.length + 5) := by
    unfold Turing.TM2OutputsInTime
    simp only [Option.map_some]
    rw [← encodeCfg_initialCfg, ← encodeCfg_haltCfg]
    exact h
  refine ⟨hcompiled.toEvalsTo, hcompiled.steps_le_m.trans ?_⟩
  simp [tempo, entradaComPrefixo, Polynomial.eval_add, Polynomial.eval_mul, Polynomial.eval_X]
  omega

/-- A remoção também não depende do conteúdo do sufixo. -/
def removeGeral_run (pilha : List ℕ) (R : List (TM2ProcuraCodigos.Simbolo CircuitSym)) :
    EvalsToInTime (step programaRemove)
      (initialCfg programaRemove (entradaComPrefixo pilha R))
      (some (haltCfg programaRemove R))
      ((codigoPilha pilha).length + 3 * R.length + 4) := by
  let P := codigoPilha pilha
  have h1 := pulaRemove_eval P R none
    (fun s hs => AtualizaEstadoPosfix.codigo_semSeparador (pilha.map encNat) s
      (by simpa [P, codigoPilha] using hs))
  have h2 := carregaRemove_eval R [] [] (some .separador)
  have h3 := emiteRemove_eval R.reverse [] none
  have h4 := umaEtapaFolha _ (fimRemove_eval R.reverse.reverse)
  simp only [List.append_nil, List.reverse_reverse] at h2 h3 h4
  have h12 := comporFolha (flip Option.bind (step programaRemove)) h1 h2
  have h123 := comporFolha (flip Option.bind (step programaRemove)) h12 h3
  have hAll := comporFolha (flip Option.bind (step programaRemove)) h123 h4
  have htempo : 1 + (2 * R.reverse.length + 1 + (R.length + 1 + (P.length + 1))) =
      P.length + 3 * R.length + 4 := by
    simp
    omega
  rw [← htempo]
  refine ⟨⟨_, ?_⟩, le_rfl⟩
  simpa [P, entradaComPrefixo, cfgRemove, initialCfg, programaRemove] using hAll

/-- Remoção polinomial de qualquer prefixo de pilha. -/
noncomputable def removePrefixo_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime
      (fun p : List ℕ × List (TM2ProcuraCodigos.Simbolo CircuitSym) =>
        entradaComPrefixo p.1 p.2) id (fun p => p.2) := by
  let tempo : Polynomial ℕ := 3 * Polynomial.X + 4
  refine
    { tm := compile programaRemove
      inputAlphabet := Equiv.refl _
      outputAlphabet := Equiv.refl _
      time := tempo
      outputsFun := ?_ }
  intro p
  rcases p with ⟨pilha, R⟩
  have h := compile_evalsToInTime programaRemove (removeGeral_run pilha R)
  simp only [compile, Equiv.refl]
  simp only [List.map_id]
  have hcompiled : Turing.TM2OutputsInTime (compile programaRemove)
      (entradaComPrefixo pilha R) (some R)
      ((codigoPilha pilha).length + 3 * R.length + 4) := by
    simpa [Turing.TM2OutputsInTime, encodeCfg_initialCfg,
      encodeCfg_haltCfg, Option.map_some] using h
  refine ⟨hcompiled.toEvalsTo, hcompiled.steps_le_m.trans ?_⟩
  simp [tempo, entradaComPrefixo, Polynomial.eval_add, Polynomial.eval_mul, Polynomial.eval_X]
  omega

end TGLExt.FolhaPosfixNaFita


namespace TGLExt.BinarioPosfixNaFita

open CLRS.Chapter34
open CLRS.Chapter34.Turing.PolyBuilder
open TGLExt.ODAGDaEliminacao
open TGLExt.EstadoPosfixNaFita

/-- Entrada binária pronta: restante da pilha, dois IDs e tabela. -/
def entradaBinariaPronta {n : ℕ} (a b : ℕ) (pilha : List ℕ) (t : List (No n)) :
    List (TM2ProcuraCodigos.Simbolo CircuitSym) :=
  FolhaPosfixNaFita.entradaComPrefixo pilha
    (PreparaBinarioNaFita.entradaPrepara a b (t.map TM2ProcuraNo.encodeNo))

/-- Um operador fixo interna o nó binário e devolve o estado pós-fixado atualizado. -/
noncomputable def binarioPronto_computaEmTempoPolinomial (n : ℕ) (conjuncao : Bool) :
    Turing.TM2ComputableInPolyTime
      (fun p : ℕ × (ℕ × (List ℕ × List (No n))) =>
        entradaBinariaPronta p.1 p.2.1 p.2.2.1 p.2.2.2)
      (fun s : List ℕ × List (No n) => codigoEstado s.1 s.2)
      (fun p =>
        ((PreparaBinarioNaFita.internoBinarioFixo conjuncao p.1 p.2.1 p.2.2.2).2 :: p.2.2.1,
          (PreparaBinarioNaFita.internoBinarioFixo conjuncao p.1 p.2.1 p.2.2.2).1)) := by
  let preservaBase := FolhaPosfixNaFita.preservaPrefixo_computaEmTempoPolinomial
  let preserva : Turing.TM2ComputableInPolyTime
      (fun p : ℕ × (ℕ × (List ℕ × List (No n))) =>
        entradaBinariaPronta p.1 p.2.1 p.2.2.1 p.2.2.2) id
      (fun p => codigoPilha p.2.2.1 ++ [.separador]) := by
    refine
      { tm := preservaBase.tm
        inputAlphabet := preservaBase.inputAlphabet
        outputAlphabet := preservaBase.outputAlphabet
        time := preservaBase.time
        outputsFun := ?_ }
    intro p
    simpa only [entradaBinariaPronta] using preservaBase.outputsFun
      (p.2.2.1, PreparaBinarioNaFita.entradaPrepara p.1 p.2.1
        (p.2.2.2.map TM2ProcuraNo.encodeNo))
  let removeBase := FolhaPosfixNaFita.removePrefixo_computaEmTempoPolinomial
  let remove : Turing.TM2ComputableInPolyTime
      (fun p : ℕ × (ℕ × (List ℕ × List (No n))) =>
        entradaBinariaPronta p.1 p.2.1 p.2.2.1 p.2.2.2)
      (fun q : ℕ × (ℕ × List (No n)) =>
        PreparaBinarioNaFita.entradaPrepara q.1 q.2.1 (q.2.2.map TM2ProcuraNo.encodeNo))
      (fun p => (p.1, p.2.1, p.2.2.2)) := by
    refine
      { tm := removeBase.tm
        inputAlphabet := removeBase.inputAlphabet
        outputAlphabet := removeBase.outputAlphabet
        time := removeBase.time
        outputsFun := ?_ }
    intro p
    simpa only [entradaBinariaPronta, id_eq] using removeBase.outputsFun
      (p.2.2.1, PreparaBinarioNaFita.entradaPrepara p.1 p.2.1
        (p.2.2.2.map TM2ProcuraNo.encodeNo))
  let intern := PreparaBinarioNaFita.internoBinarioFixo_computaEmTempoPolinomial n conjuncao
  let internComPilha := Classical.choice
    (Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch remove intern)
  let joined := TM2SameInputQuad.sameInputQuad_computableInPolyTime
    TabelaMaisResposta.encodeSimbolo TabelaMaisResposta.decodeSimbolo
    TabelaMaisResposta.decodeSimbolo_encodeSimbolo preserva internComPilha
  let preparada : Turing.TM2ComputableInPolyTime
      (fun p : ℕ × (ℕ × (List ℕ × List (No n))) =>
        entradaBinariaPronta p.1 p.2.1 p.2.2.1 p.2.2.2)
      (fun r : List ℕ × (List (No n) × ℕ) => AtualizaEstadoPosfix.entradaAtualiza r.1 r.2)
      (fun p => (p.2.2.1,
        PreparaBinarioNaFita.internoBinarioFixo conjuncao p.1 p.2.1 p.2.2.2)) := by
    refine
      { tm := joined.tm
        inputAlphabet := joined.inputAlphabet
        outputAlphabet := joined.outputAlphabet
        time := joined.time
        outputsFun := ?_ }
    intro p
    simpa only [Function.comp_def, id_eq, AtualizaEstadoPosfix.entradaAtualiza,
      List.append_assoc, List.singleton_append, List.cons_append, List.nil_append] using
      joined.outputsFun p
  let atualiza := AtualizaEstadoPosfix.atualizaEstado_computaEmTempoPolinomial n
  let total := Classical.choice
    (Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch preparada atualiza)
  simpa only [Function.comp_def] using total

/-- No caso binário bem formado, a transição física coincide com `executaInstrucao`. -/
theorem binarioPronto_semantica {n : ℕ} (conjuncao : Bool) (a b : ℕ)
    (pilha : List ℕ) (t : List (No n)) :
    ((PreparaBinarioNaFita.internoBinarioFixo conjuncao a b t).2 :: pilha,
      (PreparaBinarioNaFita.internoBinarioFixo conjuncao a b t).1) =
    PostfixDAGNaFita.executaInstrucao
      (if conjuncao then PostfixDAGNaFita.Instrucao.e else PostfixDAGNaFita.Instrucao.ou)
      (b :: a :: pilha, t) := by
  cases conjuncao <;>
    simp [PreparaBinarioNaFita.internoBinarioFixo, PostfixDAGNaFita.executaInstrucao]

end TGLExt.BinarioPosfixNaFita


namespace TGLExt.DespachoPosfixNaFita

open CLRS.Chapter34
open TGLExt.ODAGDaEliminacao
open TGLExt.PostfixDAGNaFita
open TGLExt.EstadoPosfixNaFita

/-- Nó de uma folha; operadores binários não são folhas. -/
def noDaFolha {n : ℕ} : Instrucao n → Option (No n)
  | .falso => some .falso
  | .verdadeiro => some .verdadeiro
  | .letra l => some (.letra l)
  | .e | .ou => none

/-- Forma normal de um passo bem formado: nó a internar, pilha restante e tabela.
E/OU malformados não têm forma normal. -/
def normalizaInstrucao {n : ℕ} (ins : Instrucao n) (s : List ℕ × List (No n)) :
    Option (No n × (List ℕ × List (No n))) :=
  match ins with
  | .falso => some (.falso, s.1, s.2)
  | .verdadeiro => some (.verdadeiro, s.1, s.2)
  | .letra l => some (.letra l, s.1, s.2)
  | .e =>
      match s.1 with
      | b :: a :: rest => some (.e a b, rest, s.2)
      | _ => none
  | .ou =>
      match s.1 with
      | b :: a :: rest => some (.ou a b, rest, s.2)
      | _ => none

/-- Entrada comum da máquina de folha depois da normalização. -/
def entradaNormalizada {n : ℕ} (r : No n × (List ℕ × List (No n))) :
    List (TM2ProcuraCodigos.Simbolo CircuitSym) :=
  FolhaPosfixNaFita.entradaFolhaPronta r.1 r.2.1 r.2.2

/-- A forma normal identifica exatamente a folha pronta ao passo funcional original. -/
theorem folhaPronta_normaliza {n : ℕ} (ins : Instrucao n) (s : List ℕ × List (No n))
    (r : No n × (List ℕ × List (No n))) (h : normalizaInstrucao ins s = some r) :
    ((internoNo r.1 r.2.2).2 :: r.2.1, (internoNo r.1 r.2.2).1) =
      executaInstrucao ins s := by
  rcases s with ⟨pilha, t⟩
  cases ins with
  | falso => cases h; rfl
  | verdadeiro => cases h; rfl
  | letra l => cases h; rfl
  | e =>
      cases pilha with
      | nil => simp [normalizaInstrucao] at h
      | cons b pilha =>
          cases pilha with
          | nil => simp [normalizaInstrucao] at h
          | cons a rest => cases h; rfl
  | ou =>
      cases pilha with
      | nil => simp [normalizaInstrucao] at h
      | cons b pilha =>
          cases pilha with
          | nil => simp [normalizaInstrucao] at h
          | cons a rest => cases h; rfl

end TGLExt.DespachoPosfixNaFita


namespace TGLExt.SelecaoQuadNaFita

open CLRS.Chapter34
open CLRS.Chapter34.Turing.PolyBuilder

/-- Codificação quádrupla dos símbolos da procura como máquina polinomial. -/
noncomputable def codificaQuad_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime id id
      (TM2SameInputQuad.quadEncode TabelaMaisResposta.encodeSimbolo) := by
  let E1 := fixedPairEncode_computableInPolyTime TabelaMaisResposta.encodeSimbolo
  let E2 := fixedPairEncode_computableInPolyTime TM2SameInputQuad.encodeCircuito
  let total := Classical.choice
    (Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch E1 E2)
  convert total using 1
  funext input
  rfl

/-- Decodificação inversa da codificação quádrupla. -/
noncomputable def decodificaQuad_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime id id
      (TM2SameInputQuad.quadDecode TabelaMaisResposta.decodeSimbolo) := by
  let D1 := fixedPairDecode_computableInPolyTime TM2SameInputQuad.decodeCircuito
  let D2 := fixedPairDecode_computableInPolyTime TabelaMaisResposta.decodeSimbolo
  let total := Classical.choice
    (Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch D1 D2)
  convert total using 1
  funext input
  rfl

/-- Seleção polinomial entre duas palavras do alfabeto da procura, sem restrição
artificial a nove símbolos: os dados são transportados por quatro frames. -/
noncomputable def selecaoQuad
    {S : Type} {eS : S → List (TM2ProcuraCodigos.Simbolo CircuitSym)}
    {g : S → Bool} {t f : S → List (TM2ProcuraCodigos.Simbolo CircuitSym)}
    (G : Turing.TM2ComputableInPolyTime eS Turing.TM2Comp.boolEncoding g)
    (T : Turing.TM2ComputableInPolyTime eS id t)
    (F : Turing.TM2ComputableInPolyTime eS id f) :
    Turing.TM2ComputableInPolyTime eS id (fun s => if g s then t s else f s) := by
  let E := codificaQuad_computaEmTempoPolinomial
  let TE := Classical.choice
    (Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch T E)
  let FE := Classical.choice
    (Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch F E)
  let sel := Fronteira418.selecaoEntreMaquinas G TE FE
    (fun x : UnaryFrameSym => (x, x)) (fun a _ => a) (by intro x; rfl)
  let D := decodificaQuad_computaEmTempoPolinomial
  let total := Classical.choice
    (Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch sel D)
  refine
    { tm := total.tm
      inputAlphabet := total.inputAlphabet
      outputAlphabet := total.outputAlphabet
      time := total.time
      outputsFun := ?_ }
  intro s
  have run := total.outputsFun s
  simp only [Function.comp_def, id_eq] at run
  have hsem :
      TM2SameInputQuad.quadDecode TabelaMaisResposta.decodeSimbolo
        (if g s then TM2SameInputQuad.quadEncode TabelaMaisResposta.encodeSimbolo (t s)
          else TM2SameInputQuad.quadEncode TabelaMaisResposta.encodeSimbolo (f s)) =
      if g s then t s else f s := by
    cases hg : g s <;>
      simp [hg, TM2SameInputQuad.quadDecode_quadEncode,
        TabelaMaisResposta.decodeSimbolo_encodeSimbolo]
  rw [hsem] at run
  exact run

end TGLExt.SelecaoQuadNaFita


namespace TGLExt.CanonicaNaFita

open StateTransition
open CLRS.Chapter34
open CLRS.Chapter34.Turing.PolyBuilder
open TGLExt.ODAGDaEliminacao

abbrev Sym := TM2ProcuraCodigos.Simbolo CircuitSym
abbrev S (n : ℕ) := ℕ × (ℕ × List (No n))

/-- Codificação comum das guardas, dos adaptadores e dos ramos do interning canônico. -/
def eS {n : ℕ} (p : S n) : List Sym :=
  PreparaBinarioNaFita.entradaPrepara p.1 p.2.1 (p.2.2.map TM2ProcuraNo.encodeNo)

private theorem compor {α : Type} (F : Option α → Option α) {n m : ℕ} {x y z : Option α}
    (hxy : F^[n] x = y) (hyz : F^[m] y = z) : F^[m + n] x = z := by
  rw [Function.iterate_add_apply, hxy, hyz]

private theorem umaEtapa {α : Type} (F : Option α → Option α) {x y : Option α}
    (h : F x = y) : F^[1] x = y := by simpa

/-- Controle do adaptador que substitui os dois IDs por uma consulta constante. -/
inductive RotuloConstante where
  | leA | leB | carrega | emite | emiteNo (s : Sym)
  | separador | fimConsulta | consulta | fim
  deriving DecidableEq, Fintype

/-- A tabela passa pela pilha para não ser invertida; a consulta constante tem um símbolo. -/
noncomputable def programaConstante (verdadeiro : Bool) : Program Sym Sym where
  Label := RotuloConstante
  main := .leA
  op
    | .leA => .popInput .fim fun s => if s = .fimRegistro then .leB else .leA
    | .leB => .popInput .fim fun s => if s = .separador then .carrega else .leB
    | .carrega => .moveInputWork₁ .emite fun _ => .carrega
    | .emite => .popWork₁ .separador fun s => .emiteNo s
    | .emiteNo s => .pushOutput s .emite
    | .separador => .pushOutput .separador .fimConsulta
    | .fimConsulta => .pushOutput .fimRegistro .consulta
    | .consulta =>
        .pushOutput (.dado (if verdadeiro then .constTrueMark else .constFalseMark)) .fim
    | .fim => .halt

/-- Configuração do adaptador constante, com pilha, saída e buffer explícitos. -/
noncomputable def cfgConstante (verdadeiro : Bool) (rotulo : RotuloConstante)
    (entrada : List Sym) (trabalho saida : List Sym := []) (buffer : Option Sym := none) :
    BuilderCfg (programaConstante verdadeiro) :=
  { initialCfg (programaConstante verdadeiro) entrada with
    label := some rotulo
    buffer₁ := buffer
    work₁ := trabalho
    output := saida }

private theorem leAConstante_eval (verdadeiro : Bool) (a : ℕ) (B : List Sym) (buffer : Option Sym) :
    (flip Option.bind (step (programaConstante verdadeiro)))^[a + 2]
      (some (cfgConstante verdadeiro .leA
        (TM2ProcuraCodigos.codigoLinha (encNat a) ++ .fimRegistro :: B) [] [] buffer)) =
    some (cfgConstante verdadeiro .leB B [] [] (some .fimRegistro)) := by
  induction a generalizing buffer with
  | zero => rfl
  | succ a ih =>
      simp only [encNat, List.replicate_succ, TM2ProcuraCodigos.codigoLinha,
        List.map_cons, List.cons_append]
      rw [show a + 1 + 2 = (a + 2) + 1 by omega, Function.iterate_succ_apply]
      change (flip Option.bind (step (programaConstante verdadeiro)))^[a + 2]
        (some (cfgConstante verdadeiro .leA
          (TM2ProcuraCodigos.codigoLinha (encNat a) ++ .fimRegistro :: B) [] []
          (some (.dado .argMark)))) = _
      exact ih (some (.dado .argMark))

private theorem leBConstante_eval (verdadeiro : Bool) (b : ℕ) (R : List Sym) (buffer : Option Sym) :
    (flip Option.bind (step (programaConstante verdadeiro)))^[b + 2]
      (some (cfgConstante verdadeiro .leB
        (TM2ProcuraCodigos.codigoLinha (encNat b) ++ .separador :: R) [] [] buffer)) =
    some (cfgConstante verdadeiro .carrega R [] [] (some .separador)) := by
  induction b generalizing buffer with
  | zero => rfl
  | succ b ih =>
      simp only [encNat, List.replicate_succ, TM2ProcuraCodigos.codigoLinha,
        List.map_cons, List.cons_append]
      rw [show b + 1 + 2 = (b + 2) + 1 by omega, Function.iterate_succ_apply]
      change (flip Option.bind (step (programaConstante verdadeiro)))^[b + 2]
        (some (cfgConstante verdadeiro .leB
          (TM2ProcuraCodigos.codigoLinha (encNat b) ++ .separador :: R) [] []
          (some (.dado .argMark)))) = _
      exact ih (some (.dado .argMark))

private theorem carregaConstante_eval (verdadeiro : Bool)
    (entrada trabalho saida : List Sym) (buffer : Option Sym) :
    (flip Option.bind (step (programaConstante verdadeiro)))^[entrada.length + 1]
      (some (cfgConstante verdadeiro .carrega entrada trabalho saida buffer)) =
    some (cfgConstante verdadeiro .emite [] (entrada.reverse ++ trabalho) saida none) := by
  induction entrada generalizing trabalho buffer with
  | nil => rfl
  | cons a entrada ih =>
      rw [show (a :: entrada).length + 1 = (entrada.length + 1) + 1 by simp,
        Function.iterate_succ_apply]
      change (flip Option.bind (step (programaConstante verdadeiro)))^[entrada.length + 1]
        (some (cfgConstante verdadeiro .carrega entrada (a :: trabalho) saida (some a))) = _
      simpa [List.reverse_cons, List.append_assoc] using ih (a :: trabalho) (some a)

private theorem emiteConstante_eval (verdadeiro : Bool)
    (trabalho saida : List Sym) (buffer : Option Sym) :
    (flip Option.bind (step (programaConstante verdadeiro)))^[2 * trabalho.length + 1]
      (some (cfgConstante verdadeiro .emite [] trabalho saida buffer)) =
    some (cfgConstante verdadeiro .separador [] [] (trabalho.reverse ++ saida) none) := by
  induction trabalho generalizing saida buffer with
  | nil => rfl
  | cons a trabalho ih =>
      rw [show 2 * (a :: trabalho).length + 1 = (2 * trabalho.length + 1) + 1 + 1 by simp; omega,
        Function.iterate_succ_apply, Function.iterate_succ_apply]
      change (flip Option.bind (step (programaConstante verdadeiro)))^[2 * trabalho.length + 1]
        (some (cfgConstante verdadeiro .emite [] trabalho (a :: saida) (some a))) = _
      simpa [List.reverse_cons, List.append_assoc] using ih (a :: saida) (some a)

private theorem encodeNo_constante {n : ℕ} (verdadeiro : Bool) :
    TM2ProcuraNo.encodeNo (if verdadeiro then (No.verdadeiro (n := n)) else (No.falso (n := n))) =
      [if verdadeiro then CircuitSym.constTrueMark else CircuitSym.constFalseMark] := by
  cases verdadeiro <;> rfl

/-- Custo linear exato do preparador de uma consulta constante. -/
def passosConstante (a b : ℕ) (linhas : List (List CircuitSym)) : ℕ :=
  a + b + 3 * (TM2ProcuraCodigos.codigoTabela linhas).length + 10

/-- Execução do adaptador constante até uma entrada de `internoNo`. -/
def preparaConstante_run {n : ℕ} (verdadeiro : Bool) (a b : ℕ)
    (linhas : List (List CircuitSym)) :
    EvalsToInTime (step (programaConstante verdadeiro))
      (initialCfg (programaConstante verdadeiro)
        (PreparaBinarioNaFita.entradaPrepara a b linhas))
      (some (haltCfg (programaConstante verdadeiro)
        (TM2ProcuraCodigos.entradaBusca
          (TM2ProcuraNo.encodeNo (if verdadeiro then (No.verdadeiro (n := n)) else (No.falso (n := n)))) linhas)))
      (passosConstante a b linhas) := by
  let R := TM2ProcuraCodigos.codigoTabela linhas
  have hA := leAConstante_eval verdadeiro a
    (TM2ProcuraCodigos.codigoLinha (encNat b) ++ .separador :: R) none
  have hB := leBConstante_eval verdadeiro b R (some .fimRegistro)
  have hC := carregaConstante_eval verdadeiro R [] [] (some .separador)
  have hE := emiteConstante_eval verdadeiro R.reverse [] none
  simp only [List.append_nil] at hC
  simp only [List.reverse_reverse, List.append_nil, List.length_reverse] at hE
  have hS : (flip Option.bind (step (programaConstante verdadeiro)))^[1]
      (some (cfgConstante verdadeiro .separador [] [] R none)) =
    some (cfgConstante verdadeiro .fimConsulta [] [] (.separador :: R) none) := by rfl
  have hF : (flip Option.bind (step (programaConstante verdadeiro)))^[1]
      (some (cfgConstante verdadeiro .fimConsulta [] [] (.separador :: R) none)) =
    some (cfgConstante verdadeiro .consulta [] [] (.fimRegistro :: .separador :: R) none) := by rfl
  have hQ : (flip Option.bind (step (programaConstante verdadeiro)))^[1]
      (some (cfgConstante verdadeiro .consulta [] [] (.fimRegistro :: .separador :: R) none)) =
    some (cfgConstante verdadeiro .fim [] []
      (.dado (if verdadeiro then .constTrueMark else .constFalseMark) ::
        .fimRegistro :: .separador :: R) none) := by rfl
  have hH : (flip Option.bind (step (programaConstante verdadeiro)))^[1]
      (some (cfgConstante verdadeiro .fim [] []
        (.dado (if verdadeiro then .constTrueMark else .constFalseMark) ::
          .fimRegistro :: .separador :: R) none)) =
    some (haltCfg (programaConstante verdadeiro)
      (.dado (if verdadeiro then .constTrueMark else .constFalseMark) ::
        .fimRegistro :: .separador :: R)) := by rfl
  have hAB := compor (flip Option.bind (step (programaConstante verdadeiro))) hA hB
  have hABC := compor (flip Option.bind (step (programaConstante verdadeiro))) hAB hC
  have hABCE := compor (flip Option.bind (step (programaConstante verdadeiro))) hABC hE
  have hABCES := compor (flip Option.bind (step (programaConstante verdadeiro))) hABCE hS
  have hABCESF := compor (flip Option.bind (step (programaConstante verdadeiro))) hABCES hF
  have hABCESFQ := compor (flip Option.bind (step (programaConstante verdadeiro))) hABCESF hQ
  have hAll := compor (flip Option.bind (step (programaConstante verdadeiro))) hABCESFQ hH
  have htempo :
      1 + (1 + (1 + (1 + ((2 * R.length + 1) +
        ((R.length + 1) + ((b + 2) + (a + 2))))))) = passosConstante a b linhas := by
    simp only [passosConstante, R]
    omega
  rw [← htempo]
  refine ⟨⟨_, ?_⟩, le_rfl⟩
  simpa [cfgConstante, initialCfg, programaConstante,
    PreparaBinarioNaFita.entradaPrepara, TM2ProcuraCodigos.entradaBusca,
    TM2ProcuraCodigos.codigoLinha, encodeNo_constante, R, List.append_assoc] using hAll

/-- O preparador de constante é polinomial sobre o domínio comum. -/
noncomputable def preparaConstante_computaEmTempoPolinomial (n : ℕ) (verdadeiro : Bool) :
    Turing.TM2ComputableInPolyTime (eS (n := n))
      (fun q : No n × List (No n) =>
        TM2ProcuraCodigos.entradaBusca (TM2ProcuraNo.encodeNo q.1)
          (q.2.map TM2ProcuraNo.encodeNo))
      (fun p : S n =>
        (if verdadeiro then No.verdadeiro else No.falso, p.2.2)) := by
  let tempo : Polynomial ℕ := 3 * Polynomial.X + 16
  refine
    { tm := compile (programaConstante verdadeiro)
      inputAlphabet := Equiv.refl _
      outputAlphabet := Equiv.refl _
      time := tempo
      outputsFun := ?_ }
  intro p
  rcases p with ⟨a, b, t⟩
  have h := compile_evalsToInTime (programaConstante verdadeiro)
    (preparaConstante_run (n := n) verdadeiro a b (t.map TM2ProcuraNo.encodeNo))
  simp only [compile, Equiv.refl, List.map_id]
  have hcompiled : Turing.TM2OutputsInTime (compile (programaConstante verdadeiro))
      (PreparaBinarioNaFita.entradaPrepara a b (t.map TM2ProcuraNo.encodeNo))
      (some (TM2ProcuraCodigos.entradaBusca
        (TM2ProcuraNo.encodeNo (if verdadeiro then (No.verdadeiro (n := n)) else (No.falso (n := n))))
        (t.map TM2ProcuraNo.encodeNo)))
      (passosConstante a b (t.map TM2ProcuraNo.encodeNo)) := by
    simpa [Turing.TM2OutputsInTime, encodeCfg_initialCfg, encodeCfg_haltCfg,
      Option.map_some] using h
  refine ⟨hcompiled.toEvalsTo, hcompiled.steps_le_m.trans ?_⟩
  simp [tempo, eS, PreparaBinarioNaFita.entradaPrepara, passosConstante,
    TM2ProcuraCodigos.codigoLinha, encNat, Polynomial.eval_add, Polynomial.eval_mul,
    Polynomial.eval_X]
  omega

/-- Ramo funcional que interna um dos dois nós constantes. -/
def internoConstante {n : ℕ} (verdadeiro : Bool) (_a _b : ℕ) (t : List (No n)) :
    List (No n) × ℕ :=
  internoNo (if verdadeiro then (No.verdadeiro (n := n)) else (No.falso (n := n))) t

/-- O ramo constante completo é a composição do preparador com `internoNo`. -/
noncomputable def internoConstante_computaEmTempoPolinomial (n : ℕ) (verdadeiro : Bool) :
    Turing.TM2ComputableInPolyTime (eS (n := n)) id
      (fun p : S n => InternoNaFita.codigoResultadoInterno
        (internoConstante verdadeiro p.1 p.2.1 p.2.2)) := by
  let prepara := preparaConstante_computaEmTempoPolinomial n verdadeiro
  let intern := InternoNaFita.internoNo_computaEmTempoPolinomial n
  let total := Classical.choice
    (Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch prepara intern)
  simpa only [Function.comp_def, internoConstante] using total

/-- Controle do adaptador que devolve um dos IDs já presentes na tabela. -/
inductive RotuloID where
  | leA | aNo (s : Sym) | leB | bNo (s : Sym)
  | emiteZeros | emiteZero | emiteTrue | separador
  | carrega | emite | emiteNo (s : Sym) | fimConsulta | fim
  deriving DecidableEq, Fintype

/-- Conta só o ID escolhido, escreve a resposta e restaura tabela e consulta vazia. -/
noncomputable def programaID (segundo : Bool) : Program Sym Sym where
  Label := RotuloID
  main := .leA
  op
    | .leA => .popInput .fim fun s => if s = .fimRegistro then .leB else .aNo s
    | .aNo s =>
        if segundo then .jump .leA
        else if s = .dado .argMark then .inc₁ .leA else .jump .leA
    | .leB => .popInput .fim fun s => if s = .separador then .emiteZeros else .bNo s
    | .bNo s =>
        if segundo then
          if s = .dado .argMark then .inc₁ .leB else .jump .leB
        else .jump .leB
    | .emiteZeros => .dec₁ .emiteTrue .emiteZero
    | .emiteZero => .pushOutput (TGLExt.boolBit false) .emiteZeros
    | .emiteTrue => .pushOutput (TGLExt.boolBit true) .separador
    | .separador => .pushOutput .separador .carrega
    | .carrega => .moveInputWork₁ .emite fun _ => .carrega
    | .emite => .popWork₁ .fimConsulta fun s => .emiteNo s
    | .emiteNo s => .pushOutput s .emite
    | .fimConsulta => .pushOutput .fimRegistro .fim
    | .fim => .halt

/-- Configuração com contador e flag de teste explícitos para os passos de `dec₁`. -/
noncomputable def cfgID (segundo : Bool) (rotulo : RotuloID)
    (entrada : List Sym) (trabalho saida : List Sym := []) (contador : List Unit := [])
    (buffer : Option Sym := none) (teste : Bool := false) : BuilderCfg (programaID segundo) :=
  { initialCfg (programaID segundo) entrada with
    label := some rotulo
    buffer₁ := buffer
    test := teste
    work₁ := trabalho
    output := saida
    counter₁ := contador }

private theorem carregaAID_eval (segundo : Bool) (a base : ℕ) (B : List Sym) (buffer : Option Sym) :
    (flip Option.bind (step (programaID segundo)))^[2 * a + 3]
      (some (cfgID segundo .leA
        (TM2ProcuraCodigos.codigoLinha (encNat a) ++ .fimRegistro :: B)
        [] [] (List.replicate base ()) buffer)) =
    some (cfgID segundo .leB B [] []
      (if segundo then List.replicate base () else List.replicate (base + a) ())
      (some .fimRegistro)) := by
  cases segundo with
  | false =>
      induction a generalizing base buffer with
      | zero => rfl
      | succ a ih =>
          simp only [encNat, List.replicate_succ, TM2ProcuraCodigos.codigoLinha,
            List.map_cons, List.cons_append]
          rw [show 2 * (a + 1) + 3 = (2 * a + 3) + 1 + 1 by omega,
            Function.iterate_succ_apply, Function.iterate_succ_apply]
          change (flip Option.bind (step (programaID false)))^[2 * a + 3]
            (some (cfgID false .leA
              (TM2ProcuraCodigos.codigoLinha (encNat a) ++ .fimRegistro :: B)
              [] [] (() :: List.replicate base ()) (some (.dado .argMark)))) = _
          have hc : (() :: List.replicate base ()) = List.replicate (base + 1) () := by
            rw [List.replicate_succ]
          rw [hc]
          simpa [Nat.add_assoc, Nat.add_comm 1 a] using ih (base + 1) (some (.dado .argMark))
  | true =>
      induction a generalizing base buffer with
      | zero => rfl
      | succ a ih =>
          simp only [encNat, List.replicate_succ, TM2ProcuraCodigos.codigoLinha,
            List.map_cons, List.cons_append]
          rw [show 2 * (a + 1) + 3 = (2 * a + 3) + 1 + 1 by omega,
            Function.iterate_succ_apply, Function.iterate_succ_apply]
          change (flip Option.bind (step (programaID true)))^[2 * a + 3]
            (some (cfgID true .leA
              (TM2ProcuraCodigos.codigoLinha (encNat a) ++ .fimRegistro :: B)
              [] [] (List.replicate base ()) (some (.dado .argMark)))) = _
          exact ih base (some (.dado .argMark))

private theorem carregaBID_eval (segundo : Bool) (b base : ℕ) (R : List Sym) (buffer : Option Sym) :
    (flip Option.bind (step (programaID segundo)))^[2 * b + 3]
      (some (cfgID segundo .leB
        (TM2ProcuraCodigos.codigoLinha (encNat b) ++ .separador :: R)
        [] [] (List.replicate base ()) buffer)) =
    some (cfgID segundo .emiteZeros R [] []
      (if segundo then List.replicate (base + b) () else List.replicate base ())
      (some .separador)) := by
  cases segundo with
  | false =>
      induction b generalizing buffer with
      | zero => rfl
      | succ b ih =>
          simp only [encNat, List.replicate_succ, TM2ProcuraCodigos.codigoLinha,
            List.map_cons, List.cons_append]
          rw [show 2 * (b + 1) + 3 = (2 * b + 3) + 1 + 1 by omega,
            Function.iterate_succ_apply, Function.iterate_succ_apply]
          change (flip Option.bind (step (programaID false)))^[2 * b + 3]
            (some (cfgID false .leB
              (TM2ProcuraCodigos.codigoLinha (encNat b) ++ .separador :: R)
              [] [] (List.replicate base ()) (some (.dado .argMark)))) = _
          exact ih (some (.dado .argMark))
  | true =>
      induction b generalizing base buffer with
      | zero => rfl
      | succ b ih =>
          simp only [encNat, List.replicate_succ, TM2ProcuraCodigos.codigoLinha,
            List.map_cons, List.cons_append]
          rw [show 2 * (b + 1) + 3 = (2 * b + 3) + 1 + 1 by omega,
            Function.iterate_succ_apply, Function.iterate_succ_apply]
          change (flip Option.bind (step (programaID true)))^[2 * b + 3]
            (some (cfgID true .leB
              (TM2ProcuraCodigos.codigoLinha (encNat b) ++ .separador :: R)
              [] [] (() :: List.replicate base ()) (some (.dado .argMark)))) = _
          have hc : (() :: List.replicate base ()) = List.replicate (base + 1) () := by
            rw [List.replicate_succ]
          rw [hc]
          simpa [Nat.add_assoc, Nat.add_comm 1 b] using ih (base + 1) (some (.dado .argMark))

private theorem carregaIdsID_eval (segundo : Bool) (a b : ℕ) (R : List Sym) (buffer : Option Sym) :
    (flip Option.bind (step (programaID segundo)))^[(2 * b + 3) + (2 * a + 3)]
      (some (cfgID segundo .leA
        (TM2ProcuraCodigos.codigoLinha (encNat a) ++ .fimRegistro ::
          (TM2ProcuraCodigos.codigoLinha (encNat b) ++ .separador :: R)) [] [] [] buffer)) =
    some (cfgID segundo .emiteZeros R [] []
      (List.replicate (if segundo then b else a) ()) (some .separador)) := by
  cases segundo with
  | false =>
      have hA := carregaAID_eval false a 0
        (TM2ProcuraCodigos.codigoLinha (encNat b) ++ .separador :: R) buffer
      have hB := carregaBID_eval false b a R (some .fimRegistro)
      simp only [Nat.zero_add, List.replicate_zero] at hA hB
      simpa using compor (flip Option.bind (step (programaID false))) hA hB
  | true =>
      have hA := carregaAID_eval true a 0
        (TM2ProcuraCodigos.codigoLinha (encNat b) ++ .separador :: R) buffer
      have hB := carregaBID_eval true b 0 R (some .fimRegistro)
      simp only [Nat.zero_add, List.replicate_zero] at hA hB
      simpa using compor (flip Option.bind (step (programaID true))) hA hB

private theorem replicate_cons_append_canon {α : Type} (a : α) (i : ℕ) (xs : List α) :
    List.replicate i a ++ a :: xs = a :: (List.replicate i a ++ xs) := by
  induction i with
  | zero => rfl
  | succ i ih => simp [List.replicate_succ, ih]

private theorem emiteZerosID_eval (segundo : Bool) (i : ℕ)
    (entrada trabalho saida : List Sym) (buffer : Option Sym) (teste : Bool) :
    (flip Option.bind (step (programaID segundo)))^[2 * i + 1]
      (some (cfgID segundo .emiteZeros entrada trabalho saida
        (List.replicate i ()) buffer teste)) =
    some (cfgID segundo .emiteTrue entrada trabalho
      (List.replicate i (TGLExt.boolBit false) ++ saida) [] buffer false) := by
  induction i generalizing saida teste with
  | zero => rfl
  | succ i ih =>
      rw [show 2 * (i + 1) + 1 = (2 * i + 1) + 1 + 1 by omega,
        Function.iterate_succ_apply, Function.iterate_succ_apply]
      simp only [List.replicate_succ]
      change (flip Option.bind (step (programaID segundo)))^[2 * i + 1]
        (some (cfgID segundo .emiteZeros entrada trabalho
          (TGLExt.boolBit false :: saida) (List.replicate i ()) buffer true)) = _
      simpa [replicate_cons_append_canon] using
        ih (TGLExt.boolBit false :: saida) true

private theorem carregaID_eval (segundo : Bool)
    (entrada trabalho saida : List Sym) (buffer : Option Sym) :
    (flip Option.bind (step (programaID segundo)))^[entrada.length + 1]
      (some (cfgID segundo .carrega entrada trabalho saida [] buffer)) =
    some (cfgID segundo .emite [] (entrada.reverse ++ trabalho) saida [] none) := by
  induction entrada generalizing trabalho buffer with
  | nil => rfl
  | cons a entrada ih =>
      rw [show (a :: entrada).length + 1 = (entrada.length + 1) + 1 by simp,
        Function.iterate_succ_apply]
      change (flip Option.bind (step (programaID segundo)))^[entrada.length + 1]
        (some (cfgID segundo .carrega entrada (a :: trabalho) saida [] (some a))) = _
      simpa [List.reverse_cons, List.append_assoc] using ih (a :: trabalho) (some a)

private theorem emiteID_eval (segundo : Bool) (trabalho saida : List Sym) (buffer : Option Sym) :
    (flip Option.bind (step (programaID segundo)))^[2 * trabalho.length + 1]
      (some (cfgID segundo .emite [] trabalho saida [] buffer)) =
    some (cfgID segundo .fimConsulta [] [] (trabalho.reverse ++ saida) [] none) := by
  induction trabalho generalizing saida buffer with
  | nil => rfl
  | cons a trabalho ih =>
      rw [show 2 * (a :: trabalho).length + 1 = (2 * trabalho.length + 1) + 1 + 1 by simp; omega,
        Function.iterate_succ_apply, Function.iterate_succ_apply]
      change (flip Option.bind (step (programaID segundo)))^[2 * trabalho.length + 1]
        (some (cfgID segundo .emite [] trabalho (a :: saida) [] (some a))) = _
      simpa [List.reverse_cons, List.append_assoc] using ih (a :: saida) (some a)

/-- Custo linear exato do preparador da resposta de um ID presente. -/
def passosID (segundo : Bool) (a b : ℕ) (linhas : List (List CircuitSym)) : ℕ :=
  2 * a + 2 * b + 2 * (if segundo then b else a) +
    3 * (TM2ProcuraCodigos.codigoTabela linhas).length + 13

/-- Execução completa até `entradaInterno [] linhas (some i)`. -/
def preparaID_run (segundo : Bool) (a b : ℕ) (linhas : List (List CircuitSym)) :
    EvalsToInTime (step (programaID segundo))
      (initialCfg (programaID segundo) (PreparaBinarioNaFita.entradaPrepara a b linhas))
      (some (haltCfg (programaID segundo)
        (InternoNaFita.entradaInterno [] linhas (some (if segundo then b else a)))))
      (passosID segundo a b linhas) := by
  let R := TM2ProcuraCodigos.codigoTabela linhas
  let i := if segundo then b else a
  have hC := carregaIdsID_eval segundo a b R none
  have hZ := emiteZerosID_eval segundo i R [] [] (some .separador) false
  simp only [List.append_nil] at hZ
  have hT : (flip Option.bind (step (programaID segundo)))^[1]
      (some (cfgID segundo .emiteTrue R []
        (List.replicate i (TGLExt.boolBit false)) [] (some .separador) false)) =
    some (cfgID segundo .separador R []
      (TGLExt.boolBit true :: List.replicate i (TGLExt.boolBit false)) []
      (some .separador) false) := by rfl
  have hS : (flip Option.bind (step (programaID segundo)))^[1]
      (some (cfgID segundo .separador R []
        (TGLExt.boolBit true :: List.replicate i (TGLExt.boolBit false)) []
        (some .separador) false)) =
    some (cfgID segundo .carrega R []
      (.separador :: TGLExt.boolBit true :: List.replicate i (TGLExt.boolBit false)) []
      (some .separador) false) := by rfl
  have hM := carregaID_eval segundo R []
    (.separador :: TGLExt.boolBit true :: List.replicate i (TGLExt.boolBit false))
    (some .separador)
  have hE := emiteID_eval segundo R.reverse
    (.separador :: TGLExt.boolBit true :: List.replicate i (TGLExt.boolBit false)) none
  simp only [List.append_nil] at hM
  simp only [List.reverse_reverse, List.length_reverse] at hE
  have hF : (flip Option.bind (step (programaID segundo)))^[1]
      (some (cfgID segundo .fimConsulta [] []
        (R ++ .separador :: TGLExt.boolBit true :: List.replicate i (TGLExt.boolBit false))
        [] none)) =
    some (cfgID segundo .fim [] []
      (.fimRegistro :: R ++ .separador :: TGLExt.boolBit true ::
        List.replicate i (TGLExt.boolBit false)) [] none) := by rfl
  have hH : (flip Option.bind (step (programaID segundo)))^[1]
      (some (cfgID segundo .fim [] []
        (.fimRegistro :: R ++ .separador :: TGLExt.boolBit true ::
          List.replicate i (TGLExt.boolBit false)) [] none)) =
    some (haltCfg (programaID segundo)
      (.fimRegistro :: R ++ .separador :: TGLExt.boolBit true ::
        List.replicate i (TGLExt.boolBit false))) := by rfl
  have hCZ := compor (flip Option.bind (step (programaID segundo))) hC hZ
  have hCZT := compor (flip Option.bind (step (programaID segundo))) hCZ hT
  have hCZTS := compor (flip Option.bind (step (programaID segundo))) hCZT hS
  have hCZTSM := compor (flip Option.bind (step (programaID segundo))) hCZTS hM
  have hCZTSME := compor (flip Option.bind (step (programaID segundo))) hCZTSM hE
  have hCZTSMEF := compor (flip Option.bind (step (programaID segundo))) hCZTSME hF
  have hAll := compor (flip Option.bind (step (programaID segundo))) hCZTSMEF hH
  have htempo :
      1 + (1 + ((2 * R.length + 1) + ((R.length + 1) +
        (1 + (1 + ((2 * i + 1) + ((2 * b + 3) + (2 * a + 3)))))))) =
      passosID segundo a b linhas := by
    simp only [passosID, R, i]
    omega
  rw [← htempo]
  refine ⟨⟨_, ?_⟩, le_rfl⟩
  simpa [cfgID, initialCfg, programaID, PreparaBinarioNaFita.entradaPrepara,
    InternoNaFita.entradaInterno, TM2CopiaConsulta.codigoConsulta,
    TM2ProcuraCodigos.codigoResposta, TM2ProcuraCodigos.codigoLinha,
    R, i, List.append_assoc] using hAll

/-- O preparador de ID presente é polinomial sobre o domínio comum. -/
noncomputable def preparaID_computaEmTempoPolinomial (n : ℕ) (segundo : Bool) :
    Turing.TM2ComputableInPolyTime (eS (n := n))
      (fun p : List CircuitSym × (List (List CircuitSym) × Option ℕ) =>
        InternoNaFita.entradaInterno p.1 p.2.1 p.2.2)
      (fun p : S n => ([], p.2.2.map TM2ProcuraNo.encodeNo,
        some (if segundo then p.2.1 else p.1))) := by
  let tempo : Polynomial ℕ := 4 * Polynomial.X + 16
  refine
    { tm := compile (programaID segundo)
      inputAlphabet := Equiv.refl _
      outputAlphabet := Equiv.refl _
      time := tempo
      outputsFun := ?_ }
  intro p
  rcases p with ⟨a, b, t⟩
  have h := compile_evalsToInTime (programaID segundo)
    (preparaID_run segundo a b (t.map TM2ProcuraNo.encodeNo))
  simp only [compile, Equiv.refl, List.map_id]
  have hcompiled : Turing.TM2OutputsInTime (compile (programaID segundo))
      (PreparaBinarioNaFita.entradaPrepara a b (t.map TM2ProcuraNo.encodeNo))
      (some (InternoNaFita.entradaInterno [] (t.map TM2ProcuraNo.encodeNo)
        (some (if segundo then b else a))))
      (passosID segundo a b (t.map TM2ProcuraNo.encodeNo)) := by
    simpa [Turing.TM2OutputsInTime, encodeCfg_initialCfg, encodeCfg_haltCfg,
      Option.map_some] using h
  refine ⟨hcompiled.toEvalsTo, hcompiled.steps_le_m.trans ?_⟩
  cases segundo <;>
    simp [tempo, eS, PreparaBinarioNaFita.entradaPrepara, passosID,
      TM2ProcuraCodigos.codigoLinha, encNat, Polynomial.eval_add, Polynomial.eval_mul,
      Polynomial.eval_X] <;> omega

/-- Ramo funcional que preserva a tabela e devolve o ID escolhido. -/
def retornaID {n : ℕ} (segundo : Bool) (a b : ℕ) (t : List (No n)) : List (No n) × ℕ :=
  (t, if segundo then b else a)

/-- O ramo de ID presente é a composição do preparador com `internoAux`. -/
noncomputable def retornaID_computaEmTempoPolinomial (n : ℕ) (segundo : Bool) :
    Turing.TM2ComputableInPolyTime (eS (n := n)) id
      (fun p : S n => InternoNaFita.codigoResultadoInterno
        (retornaID segundo p.1 p.2.1 p.2.2)) := by
  let prepara := preparaID_computaEmTempoPolinomial n segundo
  let aux := InternoNaFita.internoAux_computaEmTempoPolinomial CircuitSym
  let total := Classical.choice
    (Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch prepara aux)
  simpa [Function.comp_def, retornaID, InternoNaFita.saidaInterno,
    InternoNaFita.codigoResultadoInterno] using total

/-- Árvore de saída da conjunção canônica, antes da identificação com `internoE`. -/
def saidaArvoreE {n : ℕ} (p : S n) : List Sym :=
  if GuardaNoIndiceNaFita.guardaNoIndice false .constFalseMark p.1 p.2.1 p.2.2 then
    InternoNaFita.codigoResultadoInterno (internoConstante false p.1 p.2.1 p.2.2)
  else if GuardaNoIndiceNaFita.guardaNoIndice true .constFalseMark p.1 p.2.1 p.2.2 then
    InternoNaFita.codigoResultadoInterno (internoConstante false p.1 p.2.1 p.2.2)
  else if GuardaNoIndiceNaFita.guardaNoIndice false .constTrueMark p.1 p.2.1 p.2.2 then
    InternoNaFita.codigoResultadoInterno (retornaID true p.1 p.2.1 p.2.2)
  else if GuardaNoIndiceNaFita.guardaNoIndice true .constTrueMark p.1 p.2.1 p.2.2 then
    InternoNaFita.codigoResultadoInterno (retornaID false p.1 p.2.1 p.2.2)
  else if decide (p.1 = p.2.1) then
    InternoNaFita.codigoResultadoInterno (retornaID false p.1 p.2.1 p.2.2)
  else
    InternoNaFita.codigoResultadoInterno
      (PreparaBinarioNaFita.internoBinarioFixo true p.1 p.2.1 p.2.2)

/-- A árvore física de E preserva exatamente a prioridade e os casos fora da tabela. -/
theorem saidaArvoreE_correta {n : ℕ} (p : S n) :
    saidaArvoreE p = InternoNaFita.codigoResultadoInterno (internoE p.1 p.2.1 p.2.2) := by
  rcases p with ⟨a, b, t⟩
  by_cases hfa : t[a]? = some (No.falso (n := n))
  · simp [saidaArvoreE, internoE, internoConstante,
      GuardaNoIndiceNaFita.guardaNoIndice_constFalse, hfa]
  by_cases hfb : t[b]? = some (No.falso (n := n))
  · simp [saidaArvoreE, internoE, internoConstante,
      GuardaNoIndiceNaFita.guardaNoIndice_constFalse, hfa, hfb]
  by_cases hta : t[a]? = some (No.verdadeiro (n := n))
  · simp [saidaArvoreE, internoE, retornaID,
      GuardaNoIndiceNaFita.guardaNoIndice_constFalse,
      GuardaNoIndiceNaFita.guardaNoIndice_constTrue, hfb, hta]
  by_cases htb : t[b]? = some (No.verdadeiro (n := n))
  · simp [saidaArvoreE, internoE, retornaID,
      GuardaNoIndiceNaFita.guardaNoIndice_constFalse,
      GuardaNoIndiceNaFita.guardaNoIndice_constTrue, hfa, hta, htb]
  by_cases hab : a = b
  · simp [saidaArvoreE, internoE, retornaID,
      GuardaNoIndiceNaFita.guardaNoIndice_constFalse,
      GuardaNoIndiceNaFita.guardaNoIndice_constTrue, hfb, htb, hab]
  · simp [saidaArvoreE, internoE,
      GuardaNoIndiceNaFita.guardaNoIndice_constFalse,
      GuardaNoIndiceNaFita.guardaNoIndice_constTrue,
      PreparaBinarioNaFita.internoBinarioFixo, hfa, hfb, hta, htb, hab]

/-- A conjunção canônica completa é computável em tempo polinomial. -/
noncomputable def internoE_computaEmTempoPolinomial (n : ℕ) :
    Turing.TM2ComputableInPolyTime (eS (n := n)) id
      (fun p : S n => InternoNaFita.codigoResultadoInterno (internoE p.1 p.2.1 p.2.2)) := by
  let Fa := GuardaNoIndiceNaFita.guardaNoIndice_computaEmTempoPolinomial n false .constFalseMark
  let Fb := GuardaNoIndiceNaFita.guardaNoIndice_computaEmTempoPolinomial n true .constFalseMark
  let Ta := GuardaNoIndiceNaFita.guardaNoIndice_computaEmTempoPolinomial n false .constTrueMark
  let Tb := GuardaNoIndiceNaFita.guardaNoIndice_computaEmTempoPolinomial n true .constTrueMark
  let Iguais := IdsIguaisNaFita.idsIguais_computaEmTempoPolinomial n
  let CF := internoConstante_computaEmTempoPolinomial n false
  let Ra := retornaID_computaEmTempoPolinomial n false
  let Rb := retornaID_computaEmTempoPolinomial n true
  let Bin := PreparaBinarioNaFita.internoBinarioFixo_computaEmTempoPolinomial n true
  let resto := SelecaoQuadNaFita.selecaoQuad Iguais Ra Bin
  let comTb := SelecaoQuadNaFita.selecaoQuad Tb Ra resto
  let comTa := SelecaoQuadNaFita.selecaoQuad Ta Rb comTb
  let comFb := SelecaoQuadNaFita.selecaoQuad Fb CF comTa
  let total := SelecaoQuadNaFita.selecaoQuad Fa CF comFb
  convert total using 1
  · funext p
    rfl
  · funext p
    exact (saidaArvoreE_correta p).symm

/-- Árvore de saída da disjunção canônica, antes da identificação com `internoOU`. -/
def saidaArvoreOU {n : ℕ} (p : S n) : List Sym :=
  if GuardaNoIndiceNaFita.guardaNoIndice false .constTrueMark p.1 p.2.1 p.2.2 then
    InternoNaFita.codigoResultadoInterno (internoConstante true p.1 p.2.1 p.2.2)
  else if GuardaNoIndiceNaFita.guardaNoIndice true .constTrueMark p.1 p.2.1 p.2.2 then
    InternoNaFita.codigoResultadoInterno (internoConstante true p.1 p.2.1 p.2.2)
  else if GuardaNoIndiceNaFita.guardaNoIndice false .constFalseMark p.1 p.2.1 p.2.2 then
    InternoNaFita.codigoResultadoInterno (retornaID true p.1 p.2.1 p.2.2)
  else if GuardaNoIndiceNaFita.guardaNoIndice true .constFalseMark p.1 p.2.1 p.2.2 then
    InternoNaFita.codigoResultadoInterno (retornaID false p.1 p.2.1 p.2.2)
  else if decide (p.1 = p.2.1) then
    InternoNaFita.codigoResultadoInterno (retornaID false p.1 p.2.1 p.2.2)
  else
    InternoNaFita.codigoResultadoInterno
      (PreparaBinarioNaFita.internoBinarioFixo false p.1 p.2.1 p.2.2)

/-- A árvore física de OU preserva exatamente a prioridade e os casos fora da tabela. -/
theorem saidaArvoreOU_correta {n : ℕ} (p : S n) :
    saidaArvoreOU p = InternoNaFita.codigoResultadoInterno (internoOU p.1 p.2.1 p.2.2) := by
  rcases p with ⟨a, b, t⟩
  by_cases hta : t[a]? = some (No.verdadeiro (n := n))
  · simp [saidaArvoreOU, internoOU, internoConstante,
      GuardaNoIndiceNaFita.guardaNoIndice_constTrue, hta]
  by_cases htb : t[b]? = some (No.verdadeiro (n := n))
  · simp [saidaArvoreOU, internoOU, internoConstante,
      GuardaNoIndiceNaFita.guardaNoIndice_constTrue, hta, htb]
  by_cases hfa : t[a]? = some (No.falso (n := n))
  · simp [saidaArvoreOU, internoOU, retornaID,
      GuardaNoIndiceNaFita.guardaNoIndice_constFalse,
      GuardaNoIndiceNaFita.guardaNoIndice_constTrue, htb, hfa]
  by_cases hfb : t[b]? = some (No.falso (n := n))
  · simp [saidaArvoreOU, internoOU, retornaID,
      GuardaNoIndiceNaFita.guardaNoIndice_constFalse,
      GuardaNoIndiceNaFita.guardaNoIndice_constTrue, hta, hfa, hfb]
  by_cases hab : a = b
  · simp [saidaArvoreOU, internoOU, retornaID,
      GuardaNoIndiceNaFita.guardaNoIndice_constFalse,
      GuardaNoIndiceNaFita.guardaNoIndice_constTrue, htb, hfb, hab]
  · simp [saidaArvoreOU, internoOU,
      GuardaNoIndiceNaFita.guardaNoIndice_constFalse,
      GuardaNoIndiceNaFita.guardaNoIndice_constTrue,
      PreparaBinarioNaFita.internoBinarioFixo, hta, htb, hfa, hfb, hab]

/-- A disjunção canônica completa é computável em tempo polinomial. -/
noncomputable def internoOU_computaEmTempoPolinomial (n : ℕ) :
    Turing.TM2ComputableInPolyTime (eS (n := n)) id
      (fun p : S n => InternoNaFita.codigoResultadoInterno (internoOU p.1 p.2.1 p.2.2)) := by
  let Fa := GuardaNoIndiceNaFita.guardaNoIndice_computaEmTempoPolinomial n false .constFalseMark
  let Fb := GuardaNoIndiceNaFita.guardaNoIndice_computaEmTempoPolinomial n true .constFalseMark
  let Ta := GuardaNoIndiceNaFita.guardaNoIndice_computaEmTempoPolinomial n false .constTrueMark
  let Tb := GuardaNoIndiceNaFita.guardaNoIndice_computaEmTempoPolinomial n true .constTrueMark
  let Iguais := IdsIguaisNaFita.idsIguais_computaEmTempoPolinomial n
  let CV := internoConstante_computaEmTempoPolinomial n true
  let Ra := retornaID_computaEmTempoPolinomial n false
  let Rb := retornaID_computaEmTempoPolinomial n true
  let Bin := PreparaBinarioNaFita.internoBinarioFixo_computaEmTempoPolinomial n false
  let resto := SelecaoQuadNaFita.selecaoQuad Iguais Ra Bin
  let comFb := SelecaoQuadNaFita.selecaoQuad Fb Ra resto
  let comFa := SelecaoQuadNaFita.selecaoQuad Fa Rb comFb
  let comTb := SelecaoQuadNaFita.selecaoQuad Tb CV comFa
  let total := SelecaoQuadNaFita.selecaoQuad Ta CV comTb
  convert total using 1
  · funext p
    rfl
  · funext p
    exact (saidaArvoreOU_correta p).symm

end TGLExt.CanonicaNaFita


namespace TGLExt.GuardaPrimeiroSimbolo

open StateTransition
open CLRS.Chapter34
open CLRS.Chapter34.Turing.PolyBuilder
open TGLExt.ODAGDaEliminacao
open TGLExt.PostfixDAGNaFita
open TGLExt.EstadoPosfixNaFita

/-- Primeiro símbolo de circuito de cada instrução. -/
def primeiroCircuito {n : ℕ} : Instrucao n → CircuitSym
  | .falso => .constFalseMark
  | .verdadeiro => .constTrueMark
  | .letra _ => .inputMark
  | .e => .andMark
  | .ou => .orMark

/-- O restante do bloco depois do primeiro símbolo. -/
def restoCircuito {n : ℕ} : Instrucao n → List CircuitSym
  | .letra l => (if l.pos then .constTrueMark else .constFalseMark) :: encNat l.var.val
  | _ => []

/-- O primeiro símbolo já no alfabeto externo da procura. -/
def primeiroSimbolo {n : ℕ} (ins : Instrucao n) : TM2ProcuraCodigos.Simbolo CircuitSym :=
  .dado (primeiroCircuito ins)

/-- Restante físico da fita depois do primeiro símbolo da instrução. -/
def restoFita {n : ℕ} (ins : Instrucao n) (pilha : List ℕ) (t : List (No n)) :
    List (TM2ProcuraCodigos.Simbolo CircuitSym) :=
  (restoCircuito ins).map TM2ProcuraCodigos.Simbolo.dado ++
    .separador :: codigoEstado pilha t

/-- Decomposição exata da entrada de um passo em primeiro símbolo e restante. -/
theorem entradaInstrucao_eq_primeiro {n : ℕ} (ins : Instrucao n)
    (pilha : List ℕ) (t : List (No n)) :
    entradaInstrucao ins pilha t = primeiroSimbolo ins :: restoFita ins pilha t := by
  have henc : encodeInstrucao ins = primeiroCircuito ins :: restoCircuito ins := by
    cases ins with
    | letra l => rcases l with ⟨v, pos⟩; cases pos <;> rfl
    | _ => rfl
  unfold entradaInstrucao
  rw [henc]
  simp [restoFita, primeiroSimbolo,
    TM2ProcuraCodigos.codigoLinha, List.append_assoc]

/-- Guarda booleana parametrizada pelo primeiro símbolo. -/
inductive Rotulo where
  | le | decide (s : TM2ProcuraCodigos.Simbolo CircuitSym)
  | descarta | fim
  deriving DecidableEq, Fintype

noncomputable def programa (g : TM2ProcuraCodigos.Simbolo CircuitSym → Bool) :
    Program (TM2ProcuraCodigos.Simbolo CircuitSym) Bool where
  Label := Rotulo
  main := .le
  op
    | .le => .popInput .fim fun s => .decide s
    | .decide s => .pushOutput (g s) .descarta
    | .descarta => .popInput .fim fun _ => .descarta
    | .fim => .halt

noncomputable def cfg (g : TM2ProcuraCodigos.Simbolo CircuitSym → Bool)
    (rotulo : Rotulo) (entrada : List (TM2ProcuraCodigos.Simbolo CircuitSym))
    (saida : List Bool := [])
    (buffer : Option (TM2ProcuraCodigos.Simbolo CircuitSym) := none) :
    BuilderCfg (programa g) :=
  { initialCfg (programa g) entrada with
    label := some rotulo
    buffer₁ := buffer
    output := saida }

private theorem descarta_eval (g : TM2ProcuraCodigos.Simbolo CircuitSym → Bool)
    (resto : List (TM2ProcuraCodigos.Simbolo CircuitSym)) (saida : List Bool)
    (buffer : Option (TM2ProcuraCodigos.Simbolo CircuitSym)) :
    (flip Option.bind (step (programa g)))^[resto.length + 1]
      (some (cfg g .descarta resto saida buffer)) =
    some (cfg g .fim [] saida) := by
  induction resto generalizing buffer with
  | nil => rfl
  | cons a resto ih =>
      rw [show (a :: resto).length + 1 = (resto.length + 1) + 1 by simp,
        Function.iterate_succ_apply]
      exact ih (some a)

private theorem comporGuarda {α : Type} (F : Option α → Option α) {n m : ℕ} {x y z : Option α}
    (hxy : F^[n] x = y) (hyz : F^[m] y = z) : F^[m + n] x = z := by
  rw [Function.iterate_add_apply, hxy, hyz]

private theorem umaEtapaGuarda {α : Type} (F : Option α → Option α) {x y : Option α}
    (h : F x = y) : F^[1] x = y := by simpa

/-- Execução da guarda sobre uma palavra não vazia. -/
def guarda_run (g : TM2ProcuraCodigos.Simbolo CircuitSym → Bool)
    (a : TM2ProcuraCodigos.Simbolo CircuitSym)
    (R : List (TM2ProcuraCodigos.Simbolo CircuitSym)) :
    EvalsToInTime (step (programa g)) (initialCfg (programa g) (a :: R))
      (some (haltCfg (programa g) [g a])) (R.length + 4) := by
  have h1 : (flip Option.bind (step (programa g)))^[1]
      (some (cfg g .le (a :: R))) = some (cfg g (Rotulo.decide a) R [] (some a)) := by rfl
  have h2 : (flip Option.bind (step (programa g)))^[1]
      (some (cfg g (Rotulo.decide a) R [] (some a))) =
      some (cfg g .descarta R [g a] (some a)) := by rfl
  have hD := descarta_eval g R [g a] (some a)
  have h4 : (flip Option.bind (step (programa g)))^[1]
      (some (cfg g .fim [] [g a])) = some (haltCfg (programa g) [g a]) := by rfl
  have h12 := comporGuarda (flip Option.bind (step (programa g))) h1 h2
  have h12D := comporGuarda (flip Option.bind (step (programa g))) h12 hD
  have hAll := comporGuarda (flip Option.bind (step (programa g))) h12D h4
  have htempo : 1 + (R.length + 1 + (1 + 1)) = R.length + 4 := by omega
  rw [← htempo]
  refine ⟨⟨_, ?_⟩, le_rfl⟩
  simpa [cfg, initialCfg, programa] using hAll

/-- Qualquer predicado do primeiro símbolo é computável em tempo linear. -/
noncomputable def guardaPrimeiro_computaEmTempoPolinomial {n : ℕ}
    (g : TM2ProcuraCodigos.Simbolo CircuitSym → Bool) :
    Turing.TM2ComputableInPolyTime
      (fun p : Instrucao n × (List ℕ × List (No n)) => entradaInstrucao p.1 p.2.1 p.2.2)
      Turing.TM2Comp.boolEncoding (fun p => g (primeiroSimbolo p.1)) := by
  let tempo : Polynomial ℕ := Polynomial.X + 3
  refine
    { tm := compile (programa g)
      inputAlphabet := Equiv.refl _
      outputAlphabet := Equiv.refl _
      time := tempo
      outputsFun := ?_ }
  intro p
  rcases p with ⟨ins, pilha, t⟩
  have h := compile_evalsToInTime (programa g)
    (guarda_run g (primeiroSimbolo ins) (restoFita ins pilha t))
  simp only [compile, Equiv.refl]
  simp only [List.map_id]
  have hcompiled : Turing.TM2OutputsInTime (compile (programa g))
      (entradaInstrucao ins pilha t) (some [g (primeiroSimbolo ins)])
      ((restoFita ins pilha t).length + 4) := by
    unfold Turing.TM2OutputsInTime
    simp only [Option.map_some]
    rw [← encodeCfg_initialCfg, ← encodeCfg_haltCfg]
    rw [entradaInstrucao_eq_primeiro]
    exact h
  refine ⟨hcompiled.toEvalsTo, hcompiled.steps_le_m.trans ?_⟩
  simp [tempo, entradaInstrucao_eq_primeiro, Turing.TM2Comp.boolEncoding,
    Polynomial.eval_add, Polynomial.eval_X]

/-- Guarda que reconhece as três formas de folha. -/
def ehFolhaSimbolo : TM2ProcuraCodigos.Simbolo CircuitSym → Bool
  | .dado .constFalseMark | .dado .constTrueMark | .dado .inputMark => true
  | _ => false

/-- Guarda que reconhece E. -/
def ehESimbolo : TM2ProcuraCodigos.Simbolo CircuitSym → Bool
  | .dado .andMark => true
  | _ => false

/-- Guarda que reconhece OU. -/
def ehOUSimbolo : TM2ProcuraCodigos.Simbolo CircuitSym → Bool
  | .dado .orMark => true
  | _ => false

end TGLExt.GuardaPrimeiroSimbolo


namespace TGLExt.GuardaAridadePilha

open StateTransition
open CLRS.Chapter34
open CLRS.Chapter34.Turing.PolyBuilder
open TGLExt.ODAGDaEliminacao
open TGLExt.PostfixDAGNaFita
open TGLExt.EstadoPosfixNaFita
open TGLExt.GuardaPrimeiroSimbolo

/-- Verdadeiro exatamente quando a pilha tem dois IDs disponíveis. -/
def temDoisIDs : List ℕ → Bool
  | _ :: _ :: _ => true
  | _ => false

inductive Rotulo where
  | instrucao | pilha | primeiro | segundo | emite (b : Bool) | descarta | fim
  deriving DecidableEq, Fintype

noncomputable def programa : Program (TM2ProcuraCodigos.Simbolo CircuitSym) Bool where
  Label := Rotulo
  main := .instrucao
  op
    | .instrucao => .popInput .fim fun s => if s = .separador then .pilha else .instrucao
    | .pilha => .popInput (.emite false) fun s => if s = .separador then .emite false else .primeiro
    | .primeiro => .popInput (.emite false) fun s => if s = .fimRegistro then .segundo else .primeiro
    | .segundo => .popInput (.emite false) fun s => if s = .separador then .emite false else .emite true
    | .emite b => .pushOutput b .descarta
    | .descarta => .popInput .fim fun _ => .descarta
    | .fim => .halt

noncomputable def cfg (rotulo : Rotulo) (entrada : List (TM2ProcuraCodigos.Simbolo CircuitSym))
    (saida : List Bool := []) (buffer : Option (TM2ProcuraCodigos.Simbolo CircuitSym) := none) :
    BuilderCfg programa :=
  { initialCfg programa entrada with
    label := some rotulo
    buffer₁ := buffer
    output := saida }

private theorem pulaInstrucao_eval (prefixo resto : List (TM2ProcuraCodigos.Simbolo CircuitSym))
    (buffer : Option (TM2ProcuraCodigos.Simbolo CircuitSym))
    (hsem : ∀ s ∈ prefixo, s ≠ .separador) :
    (flip Option.bind (step programa))^[prefixo.length + 1]
      (some (cfg .instrucao (prefixo ++ .separador :: resto) [] buffer)) =
    some (cfg .pilha resto [] (some .separador)) := by
  induction prefixo generalizing buffer with
  | nil => rfl
  | cons a prefixo ih =>
      have ha : a ≠ .separador := hsem a (by simp)
      have htail : ∀ s ∈ prefixo, s ≠ .separador :=
        fun s hs => hsem s (List.mem_cons_of_mem _ hs)
      rw [show (a :: prefixo).length + 1 = (prefixo.length + 1) + 1 by simp,
        Function.iterate_succ_apply]
      have hstep : (flip Option.bind (step programa))
          (some (cfg .instrucao ((a :: prefixo) ++ .separador :: resto) [] buffer)) =
        some (cfg .instrucao (prefixo ++ .separador :: resto) [] (some a)) := by
        simp [step, stepOp, cfg, programa, initialCfg, flip, Option.bind, ha]
      rw [hstep]
      exact ih (some a) htail

private theorem pulaRegistro_eval (linha resto : List (TM2ProcuraCodigos.Simbolo CircuitSym))
    (buffer : Option (TM2ProcuraCodigos.Simbolo CircuitSym))
    (hsem : ∀ s ∈ linha, s ≠ .fimRegistro) :
    (flip Option.bind (step programa))^[linha.length + 1]
      (some (cfg .primeiro (linha ++ .fimRegistro :: resto) [] buffer)) =
    some (cfg .segundo resto [] (some .fimRegistro)) := by
  induction linha generalizing buffer with
  | nil => rfl
  | cons a linha ih =>
      have ha : a ≠ .fimRegistro := hsem a (by simp)
      have htail : ∀ s ∈ linha, s ≠ .fimRegistro :=
        fun s hs => hsem s (List.mem_cons_of_mem _ hs)
      rw [show (a :: linha).length + 1 = (linha.length + 1) + 1 by simp,
        Function.iterate_succ_apply]
      have hstep : (flip Option.bind (step programa))
          (some (cfg .primeiro ((a :: linha) ++ .fimRegistro :: resto) [] buffer)) =
        some (cfg .primeiro (linha ++ .fimRegistro :: resto) [] (some a)) := by
        simp [step, stepOp, cfg, programa, initialCfg, flip, Option.bind, ha]
      rw [hstep]
      exact ih (some a) htail

private theorem descarta_eval (resto : List (TM2ProcuraCodigos.Simbolo CircuitSym))
    (saida : List Bool) (buffer : Option (TM2ProcuraCodigos.Simbolo CircuitSym)) :
    (flip Option.bind (step programa))^[resto.length + 1]
      (some (cfg .descarta resto saida buffer)) = some (cfg .fim [] saida) := by
  induction resto generalizing buffer with
  | nil => rfl
  | cons a resto ih =>
      rw [show (a :: resto).length + 1 = (resto.length + 1) + 1 by simp,
        Function.iterate_succ_apply]
      exact ih (some a)

private theorem comporAridade {α : Type} (F : Option α → Option α) {n m : ℕ} {x y z : Option α}
    (hxy : F^[n] x = y) (hyz : F^[m] y = z) : F^[m + n] x = z := by
  rw [Function.iterate_add_apply, hxy, hyz]

private theorem umaAridade {α : Type} (F : Option α → Option α) {x y : Option α}
    (h : F x = y) : F^[1] x = y := by simpa

/-- Contagem comum após a travessia da instrução: salta o primeiro registro,
lê a decisão e termina a fita. -/
private def passosNaoVazio (S : ℕ) (B U : List (TM2ProcuraCodigos.Simbolo CircuitSym)) : ℕ :=
  U.length + 3 + (1 + (B.length + 1 + (1 + S)))

/-- Empacota uma execução cuja contagem já está explícita na igualdade. -/
private def empacotaAridade {a : BuilderCfg programa} {b : Option (BuilderCfg programa)}
    {N M : ℕ} (h : (flip Option.bind (step programa))^[N] (some a) = b) (hbound : N ≤ M) :
    EvalsToInTime (step programa) a b M :=
  ⟨⟨N, h⟩, hbound⟩

private theorem terminaGuarda_eval (b : Bool) (U : List (TM2ProcuraCodigos.Simbolo CircuitSym))
    (buffer : Option (TM2ProcuraCodigos.Simbolo CircuitSym)) :
    (flip Option.bind (step programa))^[U.length + 3]
      (some (cfg (Rotulo.emite b) U [] buffer)) = some (haltCfg programa [b]) := by
  have hE : (flip Option.bind (step programa))^[1]
      (some (cfg (Rotulo.emite b) U [] buffer)) = some (cfg .descarta U [b] buffer) := by rfl
  have hD := descarta_eval U [b] buffer
  have hF : (flip Option.bind (step programa))^[1]
      (some (cfg .fim [] [b])) = some (haltCfg programa [b]) := by rfl
  have hED := comporAridade (flip Option.bind (step programa)) hE hD
  have hAll := comporAridade (flip Option.bind (step programa)) hED hF
  have htempo : 1 + (U.length + 1 + 1) = U.length + 3 := by omega
  rw [← htempo]
  exact hAll

/-- A guarda de aridade executa em tempo linear, com folga constante deliberada. -/
def aridade_run {n : ℕ} (ins : Instrucao n) (pilha : List ℕ) (t : List (No n)) :
    EvalsToInTime (step programa) (initialCfg programa (entradaInstrucao ins pilha t))
      (some (haltCfg programa [temDoisIDs pilha]))
      (20 * (entradaInstrucao ins pilha t).length + 20) := by
  let T := TM2ProcuraCodigos.codigoTabela (t.map TM2ProcuraNo.encodeNo)
  let S : ℕ := (GuardaPrimeiroSimbolo.primeiroSimbolo ins ::
    (GuardaPrimeiroSimbolo.restoCircuito ins).map TM2ProcuraCodigos.Simbolo.dado).length + 1
  have hskip := pulaInstrucao_eval
    (GuardaPrimeiroSimbolo.primeiroSimbolo ins ::
      (GuardaPrimeiroSimbolo.restoCircuito ins).map TM2ProcuraCodigos.Simbolo.dado)
    (codigoEstado pilha t) none (by simp [GuardaPrimeiroSimbolo.primeiroSimbolo])
  cases pilha with
  | nil =>
      simp only [codigoEstado, codigoPilha, TM2ProcuraCodigos.codigoTabela,
        List.flatMap_nil, List.nil_append] at hskip
      have h0 : (flip Option.bind (step programa))^[1]
          (some (cfg .pilha (.separador :: T) [] (some .separador))) =
        some (cfg (Rotulo.emite false) T [] (some .separador)) := by rfl
      have hT := terminaGuarda_eval false T (some .separador)
      simp only [codigoEstado, codigoPilha, TM2ProcuraCodigos.codigoTabela,
        TM2ProcuraCodigos.codigoLinha, List.flatMap_nil, List.nil_append] at hskip h0 hT
      have h12 := comporAridade (flip Option.bind (step programa)) hskip h0
      have hAll := comporAridade (flip Option.bind (step programa)) h12 hT
      let N : ℕ := T.length + 3 +
        (1 + ((GuardaPrimeiroSimbolo.primeiroSimbolo ins ::
          (GuardaPrimeiroSimbolo.restoCircuito ins).map TM2ProcuraCodigos.Simbolo.dado).length + 1))
      have hAllN : (flip Option.bind (step programa))^[N]
          (some (cfg .instrucao (entradaInstrucao ins [] t) [])) =
        some (haltCfg programa [temDoisIDs []]) := by
        dsimp [N]
        rw [GuardaPrimeiroSimbolo.entradaInstrucao_eq_primeiro]
        exact hAll
      refine ⟨⟨N, hAllN⟩, ?_⟩
      simp [N, GuardaPrimeiroSimbolo.entradaInstrucao_eq_primeiro,
        GuardaPrimeiroSimbolo.restoFita, codigoEstado, codigoPilha,
        TM2ProcuraCodigos.codigoTabela, T]
      omega
  | cons b pilha =>
      cases pilha with
      | nil =>
          cases b with
          | zero =>
              simp only [codigoEstado, codigoPilha, TM2ProcuraCodigos.codigoTabela,
                  List.flatMap_cons, List.flatMap_nil, List.map_cons, List.map_nil, List.map_append,
                  List.singleton_append, List.cons_append, List.nil_append, List.append_nil,
                TM2ProcuraCodigos.codigoLinha, encNat] at hskip
              have h0 : (flip Option.bind (step programa))^[1]
                  (some (cfg .pilha
                    (.dado .endMark :: .fimRegistro :: .separador :: T) [] (some .separador))) =
                some (cfg .primeiro (.fimRegistro :: .separador :: T) [] (some (.dado .endMark))) := by
                simp [step, stepOp, cfg, programa, initialCfg, flip, Option.bind, List.append_assoc]
              have hreg := pulaRegistro_eval [] (.separador :: T) (some (.dado .endMark)) (by simp)
              have h1 : (flip Option.bind (step programa))^[1]
                  (some (cfg .segundo (.separador :: T) [] (some .fimRegistro))) =
                some (cfg (Rotulo.emite false) T [] (some .separador)) := by
                simp [step, stepOp, cfg, programa, initialCfg, flip, Option.bind, List.append_assoc]
              have hT := terminaGuarda_eval false T (some .separador)
              simp only [codigoEstado, codigoPilha, TM2ProcuraCodigos.codigoTabela,
                TM2ProcuraCodigos.codigoLinha, encNat, List.flatMap_cons, List.flatMap_nil,
                List.map_cons, List.map_nil, List.map_append, List.replicate_zero,
                List.replicate_succ, List.singleton_append, List.cons_append, List.nil_append,
                List.append_nil, List.append_assoc] at hskip h0 hreg h1 hT
              have h01 := comporAridade (flip Option.bind (step programa)) hskip h0
              have h01r := comporAridade (flip Option.bind (step programa)) h01 hreg
              have h01r1 := comporAridade (flip Option.bind (step programa)) h01r h1
              have hAll := comporAridade (flip Option.bind (step programa)) h01r1 hT
              let N : ℕ := T.length + 3 + (1 + (1 + (1 +
                ((GuardaPrimeiroSimbolo.primeiroSimbolo ins ::
                  (GuardaPrimeiroSimbolo.restoCircuito ins).map TM2ProcuraCodigos.Simbolo.dado).length + 1))))
              have hAllN : (flip Option.bind (step programa))^[N]
                  (some (cfg .instrucao (entradaInstrucao ins [0] t) [])) =
                some (haltCfg programa [temDoisIDs [0]]) := by
                dsimp [N]
                rw [GuardaPrimeiroSimbolo.entradaInstrucao_eq_primeiro]
                exact hAll
              refine ⟨⟨N, hAllN⟩, ?_⟩
              simp [N, GuardaPrimeiroSimbolo.entradaInstrucao_eq_primeiro,
                GuardaPrimeiroSimbolo.restoFita, codigoEstado, codigoPilha,
                TM2ProcuraCodigos.codigoTabela, TM2ProcuraCodigos.codigoLinha, encNat, T]
              omega
          | succ b =>
              simp only [codigoEstado, codigoPilha, TM2ProcuraCodigos.codigoTabela,
                  List.flatMap_cons, List.flatMap_nil, List.map_cons, List.map_nil, List.map_append,
                  List.singleton_append, List.cons_append, List.nil_append, List.append_nil,
                TM2ProcuraCodigos.codigoLinha, encNat, List.replicate_succ, List.append_assoc] at hskip
              have h0 : (flip Option.bind (step programa))^[1]
                  (some (cfg .pilha
                    (.dado .argMark :: (TM2ProcuraCodigos.codigoLinha (encNat b) ++
                      [.fimRegistro]) ++ .separador :: T) [] (some .separador))) =
                some (cfg .primeiro (TM2ProcuraCodigos.codigoLinha (encNat b) ++
                  .fimRegistro :: .separador :: T) [] (some (.dado .argMark))) := by
                simp [step, stepOp, cfg, programa, initialCfg, flip, Option.bind, List.append_assoc]
              have hreg := pulaRegistro_eval (TM2ProcuraCodigos.codigoLinha (encNat b))
                (.separador :: T) (some (.dado .argMark))
                (by simp [TM2ProcuraCodigos.codigoLinha])
              have h1 : (flip Option.bind (step programa))^[1]
                  (some (cfg .segundo (.separador :: T) [] (some .fimRegistro))) =
                some (cfg (Rotulo.emite false) T [] (some .separador)) := by
                simp [step, stepOp, cfg, programa, initialCfg, flip, Option.bind, List.append_assoc]
              have hT := terminaGuarda_eval false T (some .separador)
              simp only [codigoEstado, codigoPilha, TM2ProcuraCodigos.codigoTabela,
                TM2ProcuraCodigos.codigoLinha, encNat, List.flatMap_cons, List.flatMap_nil,
                List.map_cons, List.map_nil, List.map_append, List.replicate_zero,
                List.replicate_succ, List.singleton_append, List.cons_append, List.nil_append,
                List.append_nil, List.append_assoc] at hskip h0 hreg h1 hT
              have h01 := comporAridade (flip Option.bind (step programa)) hskip h0
              have h01r := comporAridade (flip Option.bind (step programa)) h01 hreg
              have h01r1 := comporAridade (flip Option.bind (step programa)) h01r h1
              have hAll := comporAridade (flip Option.bind (step programa)) h01r1 hT
              let N := passosNaoVazio S (TM2ProcuraCodigos.codigoLinha (encNat b)) T
              refine empacotaAridade (N := N) ?_ ?_
              · simpa [N, passosNaoVazio, S, temDoisIDs, cfg, initialCfg, programa,
                  GuardaPrimeiroSimbolo.restoFita,
                  codigoEstado, codigoPilha, TM2ProcuraCodigos.codigoTabela,
                  TM2ProcuraCodigos.codigoLinha, encNat, List.replicate_succ,
                  List.append_assoc, T, GuardaPrimeiroSimbolo.entradaInstrucao_eq_primeiro] using hAll
              · simp [N, passosNaoVazio, S, GuardaPrimeiroSimbolo.entradaInstrucao_eq_primeiro,
                  GuardaPrimeiroSimbolo.restoFita, codigoEstado, codigoPilha,
                  TM2ProcuraCodigos.codigoTabela, TM2ProcuraCodigos.codigoLinha, encNat,
                  List.replicate_succ, T]
                omega
      | cons a rest =>
          cases a with
          | zero =>
              cases b with
              | zero =>
                  simp only [codigoEstado, codigoPilha, TM2ProcuraCodigos.codigoTabela,
                  List.flatMap_cons, List.flatMap_nil, List.map_cons, List.map_nil, List.map_append,
                  List.singleton_append, List.cons_append, List.nil_append, List.append_nil,
                    TM2ProcuraCodigos.codigoLinha, encNat] at hskip
                  have h0 : (flip Option.bind (step programa))^[1]
                      (some (cfg .pilha (.dado .endMark :: .fimRegistro ::
                        (.dado .endMark :: .fimRegistro :: codigoPilha rest) ++ .separador :: T)
                        [] (some .separador))) =
                    some (cfg .primeiro (.fimRegistro ::
                      (.dado .endMark :: .fimRegistro :: codigoPilha rest) ++ .separador :: T)
                      [] (some (.dado .endMark))) := by
                    simp [step, stepOp, cfg, programa, initialCfg, flip, Option.bind, List.append_assoc]
                  have hreg := pulaRegistro_eval []
                    ((.dado .endMark :: .fimRegistro :: codigoPilha rest) ++ .separador :: T)
                    (some (.dado .endMark)) (by simp)
                  have h1 : (flip Option.bind (step programa))^[1]
                      (some (cfg .segundo
                        ((.dado .endMark :: .fimRegistro :: codigoPilha rest) ++ .separador :: T)
                        [] (some .fimRegistro))) =
                    some (cfg (Rotulo.emite true) (.fimRegistro :: codigoPilha rest ++ .separador :: T)
                      [] (some (.dado .endMark))) := by
                    simp [step, stepOp, cfg, programa, initialCfg, flip, Option.bind, List.append_assoc]
                  have hT := terminaGuarda_eval true
                    (.fimRegistro :: codigoPilha rest ++ .separador :: T) (some (.dado .endMark))
                  simp only [codigoEstado, codigoPilha, TM2ProcuraCodigos.codigoTabela,
                TM2ProcuraCodigos.codigoLinha, encNat, List.flatMap_cons, List.flatMap_nil,
                List.map_cons, List.map_nil, List.map_append, List.replicate_zero,
                List.replicate_succ, List.singleton_append, List.cons_append, List.nil_append,
                List.append_nil, List.append_assoc] at hskip h0 hreg h1 hT
                  have h01 := comporAridade (flip Option.bind (step programa)) hskip h0
                  have h01r := comporAridade (flip Option.bind (step programa)) h01 hreg
                  have h01r1 := comporAridade (flip Option.bind (step programa)) h01r h1
                  have hAll := comporAridade (flip Option.bind (step programa)) h01r1 hT
                  let N := passosNaoVazio S []
                    (.fimRegistro :: codigoPilha rest ++ .separador :: T)
                  refine empacotaAridade (N := N) ?_ ?_
                  · simpa [N, passosNaoVazio, S, temDoisIDs, cfg, initialCfg, programa,
                  GuardaPrimeiroSimbolo.restoFita,
                      codigoEstado, codigoPilha, TM2ProcuraCodigos.codigoTabela,
                      TM2ProcuraCodigos.codigoLinha, encNat, T,
                      GuardaPrimeiroSimbolo.entradaInstrucao_eq_primeiro] using hAll
                  · simp [N, passosNaoVazio, S, GuardaPrimeiroSimbolo.entradaInstrucao_eq_primeiro,
                      GuardaPrimeiroSimbolo.restoFita, codigoEstado, codigoPilha,
                      TM2ProcuraCodigos.codigoTabela, TM2ProcuraCodigos.codigoLinha, encNat, T]
                    omega
              | succ b =>
                  simp only [codigoEstado, codigoPilha, TM2ProcuraCodigos.codigoTabela,
                  List.flatMap_cons, List.flatMap_nil, List.map_cons, List.map_nil, List.map_append,
                  List.singleton_append, List.cons_append, List.nil_append, List.append_nil,
                    TM2ProcuraCodigos.codigoLinha, encNat, List.replicate_succ, List.append_assoc] at hskip
                  have h0 : (flip Option.bind (step programa))^[1]
                      (some (cfg .pilha (.dado .argMark ::
                        (TM2ProcuraCodigos.codigoLinha (encNat b) ++ [.fimRegistro]) ++
                        (.dado .endMark :: .fimRegistro :: codigoPilha rest) ++ .separador :: T)
                        [] (some .separador))) =
                    some (cfg .primeiro (TM2ProcuraCodigos.codigoLinha (encNat b) ++ .fimRegistro ::
                      (.dado .endMark :: .fimRegistro :: codigoPilha rest) ++ .separador :: T)
                      [] (some (.dado .argMark))) := by
                    simp [step, stepOp, cfg, programa, initialCfg, flip, Option.bind, List.append_assoc]
                  have hreg := pulaRegistro_eval (TM2ProcuraCodigos.codigoLinha (encNat b))
                    ((.dado .endMark :: .fimRegistro :: codigoPilha rest) ++ .separador :: T)
                    (some (.dado .argMark)) (by simp [TM2ProcuraCodigos.codigoLinha])
                  have h1 : (flip Option.bind (step programa))^[1]
                      (some (cfg .segundo
                        ((.dado .endMark :: .fimRegistro :: codigoPilha rest) ++ .separador :: T)
                        [] (some .fimRegistro))) =
                    some (cfg (Rotulo.emite true) (.fimRegistro :: codigoPilha rest ++ .separador :: T)
                      [] (some (.dado .endMark))) := by
                    simp [step, stepOp, cfg, programa, initialCfg, flip, Option.bind, List.append_assoc]
                  have hT := terminaGuarda_eval true
                    (.fimRegistro :: codigoPilha rest ++ .separador :: T) (some (.dado .endMark))
                  simp only [codigoEstado, codigoPilha, TM2ProcuraCodigos.codigoTabela,
                TM2ProcuraCodigos.codigoLinha, encNat, List.flatMap_cons, List.flatMap_nil,
                List.map_cons, List.map_nil, List.map_append, List.replicate_zero,
                List.replicate_succ, List.singleton_append, List.cons_append, List.nil_append,
                List.append_nil, List.append_assoc] at hskip h0 hreg h1 hT
                  have h01 := comporAridade (flip Option.bind (step programa)) hskip h0
                  have h01r := comporAridade (flip Option.bind (step programa)) h01 hreg
                  have h01r1 := comporAridade (flip Option.bind (step programa)) h01r h1
                  have hAll := comporAridade (flip Option.bind (step programa)) h01r1 hT
                  let N := passosNaoVazio S (TM2ProcuraCodigos.codigoLinha (encNat b))
                    (.fimRegistro :: codigoPilha rest ++ .separador :: T)
                  refine empacotaAridade (N := N) ?_ ?_
                  · simpa [N, passosNaoVazio, S, temDoisIDs, cfg, initialCfg, programa,
                  GuardaPrimeiroSimbolo.restoFita,
                      codigoEstado, codigoPilha, TM2ProcuraCodigos.codigoTabela,
                      TM2ProcuraCodigos.codigoLinha, encNat, List.replicate_succ,
                      List.append_assoc, T, GuardaPrimeiroSimbolo.entradaInstrucao_eq_primeiro] using hAll
                  · simp [N, passosNaoVazio, S, GuardaPrimeiroSimbolo.entradaInstrucao_eq_primeiro,
                      GuardaPrimeiroSimbolo.restoFita, codigoEstado, codigoPilha,
                      TM2ProcuraCodigos.codigoTabela, TM2ProcuraCodigos.codigoLinha, encNat,
                      List.replicate_succ, T]
                    omega
          | succ a =>
              cases b with
              | zero =>
                  simp only [codigoEstado, codigoPilha, TM2ProcuraCodigos.codigoTabela,
                  List.flatMap_cons, List.flatMap_nil, List.map_cons, List.map_nil, List.map_append,
                  List.singleton_append, List.cons_append, List.nil_append, List.append_nil,
                    TM2ProcuraCodigos.codigoLinha, encNat] at hskip
                  have h0 : (flip Option.bind (step programa))^[1]
                      (some (cfg .pilha (.dado .endMark :: .fimRegistro ::
                        (.dado .argMark :: (TM2ProcuraCodigos.codigoLinha (encNat a) ++ [.fimRegistro]) ++
                          codigoPilha rest) ++ .separador :: T) [] (some .separador))) =
                    some (cfg .primeiro (.fimRegistro ::
                      (.dado .argMark :: (TM2ProcuraCodigos.codigoLinha (encNat a) ++ [.fimRegistro]) ++
                        codigoPilha rest) ++ .separador :: T) [] (some (.dado .endMark))) := by
                    simp [step, stepOp, cfg, programa, initialCfg, flip, Option.bind, List.append_assoc]
                  have hreg := pulaRegistro_eval []
                    ((.dado .argMark :: (TM2ProcuraCodigos.codigoLinha (encNat a) ++ [.fimRegistro]) ++
                      codigoPilha rest) ++ .separador :: T) (some (.dado .endMark)) (by simp)
                  have h1 : (flip Option.bind (step programa))^[1]
                      (some (cfg .segundo
                        ((.dado .argMark :: (TM2ProcuraCodigos.codigoLinha (encNat a) ++ [.fimRegistro]) ++
                          codigoPilha rest) ++ .separador :: T) [] (some .fimRegistro))) =
                    some (cfg (Rotulo.emite true)
                      ((TM2ProcuraCodigos.codigoLinha (encNat a) ++ [.fimRegistro]) ++
                        codigoPilha rest ++ .separador :: T) [] (some (.dado .argMark))) := by
                    simp [step, stepOp, cfg, programa, initialCfg, flip, Option.bind, List.append_assoc]
                  have hT := terminaGuarda_eval true
                    ((TM2ProcuraCodigos.codigoLinha (encNat a) ++ [.fimRegistro]) ++
                      codigoPilha rest ++ .separador :: T) (some (.dado .argMark))
                  simp only [codigoEstado, codigoPilha, TM2ProcuraCodigos.codigoTabela,
                TM2ProcuraCodigos.codigoLinha, encNat, List.flatMap_cons, List.flatMap_nil,
                List.map_cons, List.map_nil, List.map_append, List.replicate_zero,
                List.replicate_succ, List.singleton_append, List.cons_append, List.nil_append,
                List.append_nil, List.append_assoc] at hskip h0 hreg h1 hT
                  have h01 := comporAridade (flip Option.bind (step programa)) hskip h0
                  have h01r := comporAridade (flip Option.bind (step programa)) h01 hreg
                  have h01r1 := comporAridade (flip Option.bind (step programa)) h01r h1
                  have hAll := comporAridade (flip Option.bind (step programa)) h01r1 hT
                  let N := passosNaoVazio S []
                    ((TM2ProcuraCodigos.codigoLinha (encNat a) ++ [.fimRegistro]) ++
                      codigoPilha rest ++ .separador :: T)
                  refine empacotaAridade (N := N) ?_ ?_
                  · simpa [N, passosNaoVazio, S, temDoisIDs, cfg, initialCfg, programa,
                  GuardaPrimeiroSimbolo.restoFita,
                      codigoEstado, codigoPilha, TM2ProcuraCodigos.codigoTabela,
                      TM2ProcuraCodigos.codigoLinha, encNat, List.replicate_succ,
                      List.append_assoc, T, GuardaPrimeiroSimbolo.entradaInstrucao_eq_primeiro] using hAll
                  · simp [N, passosNaoVazio, S, GuardaPrimeiroSimbolo.entradaInstrucao_eq_primeiro,
                      GuardaPrimeiroSimbolo.restoFita, codigoEstado, codigoPilha,
                      TM2ProcuraCodigos.codigoTabela, TM2ProcuraCodigos.codigoLinha, encNat,
                      List.replicate_succ, T]
                    omega
              | succ b =>
                  simp only [codigoEstado, codigoPilha, TM2ProcuraCodigos.codigoTabela,
                  List.flatMap_cons, List.flatMap_nil, List.map_cons, List.map_nil, List.map_append,
                  List.singleton_append, List.cons_append, List.nil_append, List.append_nil,
                    TM2ProcuraCodigos.codigoLinha, encNat, List.replicate_succ, List.append_assoc] at hskip
                  have h0 : (flip Option.bind (step programa))^[1]
                      (some (cfg .pilha (.dado .argMark ::
                        (TM2ProcuraCodigos.codigoLinha (encNat b) ++ [.fimRegistro]) ++
                        (.dado .argMark :: (TM2ProcuraCodigos.codigoLinha (encNat a) ++ [.fimRegistro]) ++
                          codigoPilha rest) ++ .separador :: T) [] (some .separador))) =
                    some (cfg .primeiro (TM2ProcuraCodigos.codigoLinha (encNat b) ++ .fimRegistro ::
                      (.dado .argMark :: (TM2ProcuraCodigos.codigoLinha (encNat a) ++ [.fimRegistro]) ++
                        codigoPilha rest) ++ .separador :: T) [] (some (.dado .argMark))) := by
                    simp [step, stepOp, cfg, programa, initialCfg, flip, Option.bind, List.append_assoc]
                  have hreg := pulaRegistro_eval (TM2ProcuraCodigos.codigoLinha (encNat b))
                    ((.dado .argMark :: (TM2ProcuraCodigos.codigoLinha (encNat a) ++ [.fimRegistro]) ++
                      codigoPilha rest) ++ .separador :: T) (some (.dado .argMark))
                    (by simp [TM2ProcuraCodigos.codigoLinha])
                  have h1 : (flip Option.bind (step programa))^[1]
                      (some (cfg .segundo
                        ((.dado .argMark :: (TM2ProcuraCodigos.codigoLinha (encNat a) ++ [.fimRegistro]) ++
                          codigoPilha rest) ++ .separador :: T) [] (some .fimRegistro))) =
                    some (cfg (Rotulo.emite true)
                      ((TM2ProcuraCodigos.codigoLinha (encNat a) ++ [.fimRegistro]) ++
                        codigoPilha rest ++ .separador :: T) [] (some (.dado .argMark))) := by
                    simp [step, stepOp, cfg, programa, initialCfg, flip, Option.bind, List.append_assoc]
                  have hT := terminaGuarda_eval true
                    ((TM2ProcuraCodigos.codigoLinha (encNat a) ++ [.fimRegistro]) ++
                      codigoPilha rest ++ .separador :: T) (some (.dado .argMark))
                  simp only [codigoEstado, codigoPilha, TM2ProcuraCodigos.codigoTabela,
                TM2ProcuraCodigos.codigoLinha, encNat, List.flatMap_cons, List.flatMap_nil,
                List.map_cons, List.map_nil, List.map_append, List.replicate_zero,
                List.replicate_succ, List.singleton_append, List.cons_append, List.nil_append,
                List.append_nil, List.append_assoc] at hskip h0 hreg h1 hT
                  have h01 := comporAridade (flip Option.bind (step programa)) hskip h0
                  have h01r := comporAridade (flip Option.bind (step programa)) h01 hreg
                  have h01r1 := comporAridade (flip Option.bind (step programa)) h01r h1
                  have hAll := comporAridade (flip Option.bind (step programa)) h01r1 hT
                  let N := passosNaoVazio S (TM2ProcuraCodigos.codigoLinha (encNat b))
                    ((TM2ProcuraCodigos.codigoLinha (encNat a) ++ [.fimRegistro]) ++
                      codigoPilha rest ++ .separador :: T)
                  refine empacotaAridade (N := N) ?_ ?_
                  · simpa [N, passosNaoVazio, S, temDoisIDs, cfg, initialCfg, programa,
                  GuardaPrimeiroSimbolo.restoFita,
                      codigoEstado, codigoPilha, TM2ProcuraCodigos.codigoTabela,
                      TM2ProcuraCodigos.codigoLinha, encNat, List.replicate_succ,
                      List.append_assoc, T, GuardaPrimeiroSimbolo.entradaInstrucao_eq_primeiro] using hAll
                  · simp [N, passosNaoVazio, S, GuardaPrimeiroSimbolo.entradaInstrucao_eq_primeiro,
                      GuardaPrimeiroSimbolo.restoFita, codigoEstado, codigoPilha,
                      TM2ProcuraCodigos.codigoTabela, TM2ProcuraCodigos.codigoLinha, encNat,
                      List.replicate_succ, T]
                    omega

noncomputable def guardaAridade_computaEmTempoPolinomial (n : ℕ) :
    Turing.TM2ComputableInPolyTime
      (fun p : Instrucao n × (List ℕ × List (No n)) => entradaInstrucao p.1 p.2.1 p.2.2)
      Turing.TM2Comp.boolEncoding (fun p => temDoisIDs p.2.1) := by
  let tempo : Polynomial ℕ := 20 * Polynomial.X + 20
  refine
    { tm := compile programa
      inputAlphabet := Equiv.refl _
      outputAlphabet := Equiv.refl _
      time := tempo
      outputsFun := ?_ }
  intro p
  rcases p with ⟨ins, pilha, t⟩
  have h := compile_evalsToInTime programa (aridade_run ins pilha t)
  simp only [compile, Equiv.refl]
  simp only [List.map_id]
  have hcompiled : Turing.TM2OutputsInTime (compile programa)
      (entradaInstrucao ins pilha t) (some [temDoisIDs pilha])
      (20 * (entradaInstrucao ins pilha t).length + 20) := by
    unfold Turing.TM2OutputsInTime
    simp only [Option.map_some]
    rw [← encodeCfg_initialCfg, ← encodeCfg_haltCfg]
    exact h
  refine ⟨hcompiled.toEvalsTo, hcompiled.steps_le_m.trans ?_⟩
  simp [tempo, Turing.TM2Comp.boolEncoding, Polynomial.eval_add, Polynomial.eval_mul,
    Polynomial.eval_X]

end TGLExt.GuardaAridadePilha


namespace TGLExt.RamoInertePosfix

open StateTransition
open CLRS.Chapter34
open CLRS.Chapter34.Turing.PolyBuilder
open TGLExt.ODAGDaEliminacao
open TGLExt.PostfixDAGNaFita
open TGLExt.EstadoPosfixNaFita

/-- Remoção de um bloco arbitrário sem separador, usando a máquina já verificada. -/
def removeBloco_run (A R : List (TM2ProcuraCodigos.Simbolo CircuitSym))
    (hsem : ∀ s ∈ A, s ≠ .separador) :
    EvalsToInTime (step FolhaPosfixNaFita.programaRemove)
      (initialCfg FolhaPosfixNaFita.programaRemove (A ++ .separador :: R))
      (some (haltCfg FolhaPosfixNaFita.programaRemove R))
      (A.length + 3 * R.length + 4) := by
  have h1 := FolhaPosfixNaFita.pulaRemove_eval A R none hsem
  have h2 := FolhaPosfixNaFita.carregaRemove_eval R [] [] (some .separador)
  have h3 := FolhaPosfixNaFita.emiteRemove_eval R.reverse [] none
  have h4 := FolhaPosfixNaFita.umaEtapaFolha _
    (FolhaPosfixNaFita.fimRemove_eval R.reverse.reverse)
  simp only [List.append_nil, List.reverse_reverse] at h2 h3 h4
  have h12 := FolhaPosfixNaFita.comporFolha
    (flip Option.bind (step FolhaPosfixNaFita.programaRemove)) h1 h2
  have h123 := FolhaPosfixNaFita.comporFolha
    (flip Option.bind (step FolhaPosfixNaFita.programaRemove)) h12 h3
  have hAll := FolhaPosfixNaFita.comporFolha
    (flip Option.bind (step FolhaPosfixNaFita.programaRemove)) h123 h4
  have htempo : 1 + (2 * R.reverse.length + 1 + (R.length + 1 + (A.length + 1))) =
      A.length + 3 * R.length + 4 := by
    simp
    omega
  rw [← htempo]
  refine ⟨⟨_, ?_⟩, le_rfl⟩
  simpa [FolhaPosfixNaFita.cfgRemove, initialCfg, FolhaPosfixNaFita.programaRemove] using hAll

/-- O bloco da instrução não contém o separador externo. -/
theorem codigoInstrucao_semSeparador {n : ℕ} (ins : Instrucao n) :
    ∀ s ∈ TM2ProcuraCodigos.codigoLinha (encodeInstrucao ins), s ≠ .separador := by
  simp [TM2ProcuraCodigos.codigoLinha]

/-- Execução do ramo inerte: a instrução é retirada e o estado é devolvido intacto. -/
def inerte_run {n : ℕ} (ins : Instrucao n) (pilha : List ℕ) (t : List (No n)) :
    EvalsToInTime (step FolhaPosfixNaFita.programaRemove)
      (initialCfg FolhaPosfixNaFita.programaRemove (entradaInstrucao ins pilha t))
      (some (haltCfg FolhaPosfixNaFita.programaRemove (codigoEstado pilha t)))
      ((TM2ProcuraCodigos.codigoLinha (encodeInstrucao ins)).length +
        3 * (codigoEstado pilha t).length + 4) := by
  simpa only [entradaInstrucao] using
    removeBloco_run (TM2ProcuraCodigos.codigoLinha (encodeInstrucao ins))
      (codigoEstado pilha t) (codigoInstrucao_semSeparador ins)

/-- O ramo inerte tem relógio linear e saída crua no alfabeto exigido pelo seletor. -/
noncomputable def inerte_computaEmTempoPolinomial (n : ℕ) :
    Turing.TM2ComputableInPolyTime
      (fun p : Instrucao n × (List ℕ × List (No n)) => entradaInstrucao p.1 p.2.1 p.2.2)
      id (fun p => codigoEstado p.2.1 p.2.2) := by
  let tempo : Polynomial ℕ := 3 * Polynomial.X + 4
  refine
    { tm := compile FolhaPosfixNaFita.programaRemove
      inputAlphabet := Equiv.refl _
      outputAlphabet := Equiv.refl _
      time := tempo
      outputsFun := ?_ }
  intro p
  rcases p with ⟨ins, pilha, t⟩
  have h := compile_evalsToInTime FolhaPosfixNaFita.programaRemove (inerte_run ins pilha t)
  simp only [compile, Equiv.refl]
  simp only [List.map_id]
  have hcompiled : Turing.TM2OutputsInTime (compile FolhaPosfixNaFita.programaRemove)
      (entradaInstrucao ins pilha t) (some (codigoEstado pilha t))
      ((TM2ProcuraCodigos.codigoLinha (encodeInstrucao ins)).length +
        3 * (codigoEstado pilha t).length + 4) := by
    unfold Turing.TM2OutputsInTime
    simp only [Option.map_some]
    rw [← encodeCfg_initialCfg, ← encodeCfg_haltCfg]
    exact h
  refine ⟨hcompiled.toEvalsTo, hcompiled.steps_le_m.trans ?_⟩
  simp [tempo, entradaInstrucao, Polynomial.eval_add, Polynomial.eval_mul, Polynomial.eval_X]
  omega

end TGLExt.RamoInertePosfix


namespace TGLExt.PreparaFolhaPosfix

open StateTransition
open CLRS.Chapter34
open CLRS.Chapter34.Turing.PolyBuilder
open TGLExt.ODAGDaEliminacao
open TGLExt.PostfixDAGNaFita
open TGLExt.EstadoPosfixNaFita

/-- Mapa total de instruções para folhas: operadores recebem uma folha falsa de preenchimento. -/
def simboloFolha : CircuitSym → CircuitSym
  | .andMark | .orMark => .constFalseMark
  | s => s

/-- Ação do mapa sobre o alfabeto externo. -/
def mapSimbolo (m : CircuitSym → CircuitSym) : TM2ProcuraCodigos.Simbolo CircuitSym →
    TM2ProcuraCodigos.Simbolo CircuitSym
  | .dado c => .dado (m c)
  | .fimRegistro => .fimRegistro
  | .separador => .separador

/-- Nó usado pelo ramo de folha, inclusive nos casos que a seleção externa descartará. -/
def noTotalFolha {n : ℕ} (ins : Instrucao n) : No n :=
  match ins with
  | .falso => .falso
  | .verdadeiro => .verdadeiro
  | .letra l => .letra l
  | .e | .ou => .falso

/-- Reversão de um bloco com mapa local e fim de consulta. -/
inductive Rotulo where
  | inicio | le | leNo (s : TM2ProcuraCodigos.Simbolo CircuitSym) | descarta | fim
  deriving DecidableEq, Fintype

noncomputable def programa (m : CircuitSym → CircuitSym) :
    Program (TM2ProcuraCodigos.Simbolo CircuitSym) (TM2ProcuraCodigos.Simbolo CircuitSym) where
  Label := Rotulo
  main := .inicio
  op
    | .inicio => .pushOutput .fimRegistro .le
    | .le => .popInput .fim fun s => if s = .separador then .descarta else .leNo s
    | .leNo s => .pushOutput (mapSimbolo m s) .le
    | .descarta => .popInput .fim fun _ => .descarta
    | .fim => .halt

noncomputable def cfg (m : CircuitSym → CircuitSym) (rotulo : Rotulo)
    (entrada saida : List (TM2ProcuraCodigos.Simbolo CircuitSym))
    (buffer : Option (TM2ProcuraCodigos.Simbolo CircuitSym) := none) :
    BuilderCfg (programa m) :=
  { initialCfg (programa m) entrada with
    label := some rotulo
    buffer₁ := buffer
    output := saida }

private theorem leReverte_eval (m : CircuitSym → CircuitSym)
    (A R saida : List (TM2ProcuraCodigos.Simbolo CircuitSym))
    (buffer : Option (TM2ProcuraCodigos.Simbolo CircuitSym))
    (hsem : ∀ s ∈ A, s ≠ .separador) :
    (flip Option.bind (step (programa m)))^[2 * A.length + 1]
      (some (cfg m .le (A ++ .separador :: R) saida buffer)) =
    some (cfg m .descarta R (A.reverse.map (mapSimbolo m) ++ saida) (some .separador)) := by
  induction A generalizing saida buffer with
  | nil => rfl
  | cons a A ih =>
      have ha : a ≠ .separador := hsem a (by simp)
      have htail : ∀ s ∈ A, s ≠ .separador := fun s hs => hsem s (List.mem_cons_of_mem _ hs)
      rw [show 2 * (a :: A).length + 1 = (2 * A.length + 1) + 1 + 1 by simp; omega,
        Function.iterate_succ_apply, Function.iterate_succ_apply]
      have hstep : (flip Option.bind (step (programa m)))
          ((flip Option.bind (step (programa m)))
            (some (cfg m .le ((a :: A) ++ .separador :: R) saida buffer))) =
        some (cfg m .le (A ++ .separador :: R) (mapSimbolo m a :: saida) (some a)) := by
        simp [step, stepOp, cfg, programa, initialCfg, flip, Option.bind, ha]
      rw [hstep]
      simpa [List.reverse_cons, List.map_append, List.append_assoc] using
        ih (mapSimbolo m a :: saida) (some a) htail

private theorem descartaReverte_eval (m : CircuitSym → CircuitSym)
    (R saida : List (TM2ProcuraCodigos.Simbolo CircuitSym))
    (buffer : Option (TM2ProcuraCodigos.Simbolo CircuitSym)) :
    (flip Option.bind (step (programa m)))^[R.length + 1]
      (some (cfg m .descarta R saida buffer)) = some (cfg m .fim [] saida) := by
  induction R generalizing buffer with
  | nil => rfl
  | cons a R ih =>
      rw [show (a :: R).length + 1 = (R.length + 1) + 1 by simp, Function.iterate_succ_apply]
      exact ih (some a)

private theorem comporReverte {α : Type} (F : Option α → Option α) {n m : ℕ} {x y z : Option α}
    (hxy : F^[n] x = y) (hyz : F^[m] y = z) : F^[m + n] x = z := by
  rw [Function.iterate_add_apply, hxy, hyz]

private theorem umaReverte {α : Type} (F : Option α → Option α) {x y : Option α}
    (h : F x = y) : F^[1] x = y := by simpa

/-- Execução da reversão de qualquer bloco sem separador. -/
def reverteBloco_run (m : CircuitSym → CircuitSym)
    (A R : List (TM2ProcuraCodigos.Simbolo CircuitSym))
    (hsem : ∀ s ∈ A, s ≠ .separador) :
    EvalsToInTime (step (programa m)) (initialCfg (programa m) (A ++ .separador :: R))
      (some (haltCfg (programa m) (A.reverse.map (mapSimbolo m) ++ [.fimRegistro])))
      (2 * A.length + R.length + 4) := by
  have h0 : (flip Option.bind (step (programa m)))^[1]
      (some (cfg m .inicio (A ++ .separador :: R) [])) =
    some (cfg m .le (A ++ .separador :: R) [.fimRegistro]) := by rfl
  have h1 := leReverte_eval m A R [.fimRegistro] none hsem
  have hD := descartaReverte_eval m R (A.reverse.map (mapSimbolo m) ++ [.fimRegistro])
    (some .separador)
  have hF : (flip Option.bind (step (programa m)))^[1]
      (some (cfg m .fim [] (A.reverse.map (mapSimbolo m) ++ [.fimRegistro]))) =
    some (haltCfg (programa m) (A.reverse.map (mapSimbolo m) ++ [.fimRegistro])) := by rfl
  have h01 := comporReverte (flip Option.bind (step (programa m))) h0 h1
  have h01D := comporReverte (flip Option.bind (step (programa m))) h01 hD
  have hAll := comporReverte (flip Option.bind (step (programa m))) h01D hF
  have htempo : 1 + (R.length + 1 + (2 * A.length + 1 + 1)) =
      2 * A.length + R.length + 4 := by omega
  rw [← htempo]
  refine ⟨⟨_, ?_⟩, le_rfl⟩
  simpa [cfg, initialCfg, programa] using hAll

/-- A consulta de folha, revertida e terminada, é computada em tempo linear. -/
noncomputable def reverteInstrucao_computaEmTempoPolinomial (n : ℕ)
    (m : CircuitSym → CircuitSym) :
    Turing.TM2ComputableInPolyTime
      (fun p : Instrucao n × (List ℕ × List (No n)) => entradaInstrucao p.1 p.2.1 p.2.2) id
      (fun p => (TM2ProcuraCodigos.codigoLinha (encodeInstrucao p.1)).reverse.map (mapSimbolo m) ++
        [.fimRegistro]) := by
  let tempo : Polynomial ℕ := 2 * Polynomial.X + 4
  refine
    { tm := compile (programa m)
      inputAlphabet := Equiv.refl _
      outputAlphabet := Equiv.refl _
      time := tempo
      outputsFun := ?_ }
  intro p
  rcases p with ⟨ins, pilha, t⟩
  have h := compile_evalsToInTime (programa m)
    (reverteBloco_run m (TM2ProcuraCodigos.codigoLinha (encodeInstrucao ins))
      (codigoEstado pilha t) (RamoInertePosfix.codigoInstrucao_semSeparador ins))
  simp only [compile, Equiv.refl]
  simp only [List.map_id]
  have hcompiled : Turing.TM2OutputsInTime (compile (programa m))
      (entradaInstrucao ins pilha t)
      (some ((TM2ProcuraCodigos.codigoLinha (encodeInstrucao ins)).reverse.map (mapSimbolo m) ++
        [.fimRegistro]))
      (2 * (TM2ProcuraCodigos.codigoLinha (encodeInstrucao ins)).length +
        (codigoEstado pilha t).length + 4) := by
    unfold Turing.TM2OutputsInTime
    simp only [Option.map_some]
    rw [← encodeCfg_initialCfg, ← encodeCfg_haltCfg]
    rw [entradaInstrucao]
    exact h
  refine ⟨hcompiled.toEvalsTo, hcompiled.steps_le_m.trans ?_⟩
  simp [tempo, entradaInstrucao, Polynomial.eval_add, Polynomial.eval_mul, Polynomial.eval_X]
  omega

/-- O mapa de folha é a identidade sobre os símbolos de um número unário. -/
theorem simboloFolha_mem_encNat (i : ℕ) : ∀ a ∈ encNat i, simboloFolha a = a := by
  intro a ha
  simp [encNat] at ha
  rcases ha with ⟨_, rfl⟩ | rfl <;> rfl

/-- O mapa com preenchimento é semanticamente correto para todo ins, não somente para folhas. -/
theorem reversoFolha_encodeNo {n : ℕ} (ins : Instrucao n) :
    (TM2ProcuraCodigos.codigoLinha (encodeInstrucao ins)).reverse.map
        (mapSimbolo simboloFolha) =
      TM2ProcuraCodigos.codigoLinha (TM2ProcuraNo.encodeNo (noTotalFolha ins)).reverse := by
  cases ins with
  | letra l =>
      rcases l with ⟨v, pos⟩
      cases pos <;>
        simp [encodeInstrucao, noTotalFolha, TM2ProcuraNo.encodeNo, simboloFolha,
          mapSimbolo, TM2ProcuraCodigos.codigoLinha, List.reverse_cons, List.map_reverse,
          List.map_append, List.append_assoc, simboloFolha_mem_encNat] <;>
        exact simboloFolha_mem_encNat _
  | _ =>
      simp [encodeInstrucao, noTotalFolha, TM2ProcuraNo.encodeNo, simboloFolha,
        mapSimbolo, TM2ProcuraCodigos.codigoLinha]

end TGLExt.PreparaFolhaPosfix


namespace TGLExt.RamoFolhaPosfix

open CLRS.Chapter34
open CLRS.Chapter34.Turing.PolyBuilder
open TGLExt.ODAGDaEliminacao
open TGLExt.PostfixDAGNaFita
open TGLExt.EstadoPosfixNaFita

/-- O ramo completo de folha, da instrução e do estado ao estado atualizado. -/
noncomputable def ramoFolha_computaEmTempoPolinomial (n : ℕ) :
    Turing.TM2ComputableInPolyTime
      (fun p : Instrucao n × (List ℕ × List (No n)) => entradaInstrucao p.1 p.2.1 p.2.2) id
      (fun p =>
        let r := internoNo (PreparaFolhaPosfix.noTotalFolha p.1) p.2.2
        codigoEstado (r.2 :: p.2.1) r.1) := by
  let inerte := RamoInertePosfix.inerte_computaEmTempoPolinomial n
  let remove : Turing.TM2ComputableInPolyTime
      (fun p : Instrucao n × (List ℕ × List (No n)) => entradaInstrucao p.1 p.2.1 p.2.2)
      (fun q : List ℕ × List (TM2ProcuraCodigos.Simbolo CircuitSym) =>
        FolhaPosfixNaFita.entradaComPrefixo q.1 q.2)
      (fun p => (p.2.1, TM2ProcuraCodigos.codigoTabela (p.2.2.map TM2ProcuraNo.encodeNo))) := by
    refine
      { tm := inerte.tm
        inputAlphabet := inerte.inputAlphabet
        outputAlphabet := inerte.outputAlphabet
        time := inerte.time
        outputsFun := ?_ }
    intro p
    simpa only [FolhaPosfixNaFita.entradaComPrefixo, codigoEstado, id_eq] using inerte.outputsFun p
  let pilhaSep := Classical.choice
    (Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch remove
      FolhaPosfixNaFita.preservaPrefixo_computaEmTempoPolinomial)
  let tabela := Classical.choice
    (Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch remove
      FolhaPosfixNaFita.removePrefixo_computaEmTempoPolinomial)
  let tabelaSep := Classical.choice
    (Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch tabela
      (ConsultaTabelaResposta.prefixoSeparador_computaEmTempoPolinomial CircuitSym))
  let consulta := PreparaFolhaPosfix.reverteInstrucao_computaEmTempoPolinomial n
    PreparaFolhaPosfix.simboloFolha
  let consultaTabela := TM2SameInputQuad.sameInputQuad_computableInPolyTime
    TabelaMaisResposta.encodeSimbolo TabelaMaisResposta.decodeSimbolo
    TabelaMaisResposta.decodeSimbolo_encodeSimbolo consulta tabelaSep
  let completo := TM2SameInputQuad.sameInputQuad_computableInPolyTime
    TabelaMaisResposta.encodeSimbolo TabelaMaisResposta.decodeSimbolo
    TabelaMaisResposta.decodeSimbolo_encodeSimbolo pilhaSep consultaTabela
  let preparada : Turing.TM2ComputableInPolyTime
      (fun p : Instrucao n × (List ℕ × List (No n)) => entradaInstrucao p.1 p.2.1 p.2.2)
      (fun r : No n × (List ℕ × List (No n)) =>
        FolhaPosfixNaFita.entradaFolhaPronta r.1 r.2.1 r.2.2)
      (fun p => (PreparaFolhaPosfix.noTotalFolha p.1, p.2.1, p.2.2)) := by
    refine
      { tm := completo.tm
        inputAlphabet := completo.inputAlphabet
        outputAlphabet := completo.outputAlphabet
        time := completo.time
        outputsFun := ?_ }
    intro p
    rcases p with ⟨ins, pilha, t⟩
    simpa only [Function.comp_def, id_eq, FolhaPosfixNaFita.entradaFolhaPronta,
      TM2ProcuraCodigos.entradaBusca, PreparaFolhaPosfix.reversoFolha_encodeNo,
      List.append_assoc, List.singleton_append, List.cons_append, List.nil_append] using
      completo.outputsFun (ins, pilha, t)
  let folha := FolhaPosfixNaFita.folhaPronta_computaEmTempoPolinomial n
  let total := Classical.choice
    (Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch preparada folha)
  refine
    { tm := total.tm
      inputAlphabet := total.inputAlphabet
      outputAlphabet := total.outputAlphabet
      time := total.time
      outputsFun := ?_ }
  intro p
  simpa only [Function.comp_def, id_eq] using total.outputsFun p

/-- Quando a guarda reconhece uma folha, o ramo total coincide com o passo funcional. -/
theorem ramoFolha_correto {n : ℕ} (ins : Instrucao n) (pilha : List ℕ) (t : List (No n))
    (h : GuardaPrimeiroSimbolo.ehFolhaSimbolo
      (GuardaPrimeiroSimbolo.primeiroSimbolo ins) = true) :
    ((internoNo (PreparaFolhaPosfix.noTotalFolha ins) t).2 :: pilha,
      (internoNo (PreparaFolhaPosfix.noTotalFolha ins) t).1) =
      executaInstrucao ins (pilha, t) := by
  cases ins with
  | falso | verdadeiro | letra _ => rfl
  | e | ou =>
      simp [GuardaPrimeiroSimbolo.ehFolhaSimbolo, GuardaPrimeiroSimbolo.primeiroSimbolo,
        GuardaPrimeiroSimbolo.primeiroCircuito] at h

end TGLExt.RamoFolhaPosfix


namespace TGLExt.ExtracaoBinariaPosfix

open CLRS.Chapter34
open TGLExt.ODAGDaEliminacao
open TGLExt.PostfixDAGNaFita
open TGLExt.EstadoPosfixNaFita

/-- Decomposição total: `(a, b, resto)`; os IDs ausentes são zeros de preenchimento. -/
def decompoePilha (pilha : List ℕ) : ℕ × (ℕ × List ℕ) :=
  (pilha.tail.headD 0, pilha.headD 0, pilha.drop 2)

/-- Entrada binária total associada a qualquer instrução e estado. -/
def entradaBinariaTotal {n : ℕ} (p : Instrucao n × (List ℕ × List (No n))) :
    List (TM2ProcuraCodigos.Simbolo CircuitSym) :=
  let d := decompoePilha p.2.1
  BinarioPosfixNaFita.entradaBinariaPronta d.1 d.2.1 d.2.2 p.2.2

/-- No caso válido, a decomposição total é exatamente a operação da máquina de pilha. -/
theorem decompoePilha_valida (a b : ℕ) (rest : List ℕ) :
    decompoePilha (b :: a :: rest) = (a, b, rest) := by rfl

/-- Expansão em quatro blocos físicos: resto, A, B e tabela. -/
theorem entradaBinariaTotal_expande {n : ℕ} (p : Instrucao n × (List ℕ × List (No n))) :
    entradaBinariaTotal p =
      let d := decompoePilha p.2.1
      codigoPilha d.2.2 ++ .separador ::
        (TM2ProcuraCodigos.codigoLinha (encNat d.1) ++ .fimRegistro ::
          (TM2ProcuraCodigos.codigoLinha (encNat d.2.1) ++ .separador ::
            TM2ProcuraCodigos.codigoTabela (p.2.2.map TM2ProcuraNo.encodeNo))) := by
  simp [entradaBinariaTotal, BinarioPosfixNaFita.entradaBinariaPronta,
    FolhaPosfixNaFita.entradaComPrefixo, PreparaBinarioNaFita.entradaPrepara,
    List.append_assoc]

end TGLExt.ExtracaoBinariaPosfix


namespace TGLExt.ExtraiRegistroPilha

open StateTransition
open CLRS.Chapter34
open CLRS.Chapter34.Turing.PolyBuilder
open TGLExt.ODAGDaEliminacao
open TGLExt.PostfixDAGNaFita
open TGLExt.EstadoPosfixNaFita

/-- Linha escolhida: `false` extrai b, `true` extrai a. -/
def linhaExtraida (segundo : Bool) (pilha : List ℕ) :
    List (TM2ProcuraCodigos.Simbolo CircuitSym) :=
  let d := ExtracaoBinariaPosfix.decompoePilha pilha
  TM2ProcuraCodigos.codigoLinha (encNat (if segundo then d.1 else d.2.1)) ++ [.fimRegistro]

/-- Custo exato por caso, incluindo defaults e descarte da fita restante. -/
def passosExtrai {n : ℕ} (segundo : Bool) (ins : Instrucao n) (pilha : List ℕ)
    (t : List (No n)) : ℕ :=
  let A := (TM2ProcuraCodigos.codigoLinha (encodeInstrucao ins)).length
  let T := TM2ProcuraCodigos.codigoTabela (t.map TM2ProcuraNo.encodeNo)
  let prefixo := A + 2
  if segundo then
    match pilha with
    | [] => (T.length + 4) + prefixo
    | [b] =>
        let B := (TM2ProcuraCodigos.codigoLinha (encNat b)).length
        (T.length + 4) + ((B + 1) + prefixo)
    | b :: a :: rest =>
        let B := (TM2ProcuraCodigos.codigoLinha (encNat b)).length
        let L := (TM2ProcuraCodigos.codigoLinha (encNat a)).length
        let U := codigoPilha rest ++ .separador :: T
        (4 * L + U.length + 4) + ((B + 1) + prefixo)
  else
    match pilha with
    | [] => (T.length + 4) + prefixo
    | b :: rest =>
        let L := (TM2ProcuraCodigos.codigoLinha (encNat b)).length
        let U := codigoPilha rest ++ .separador :: T
        (4 * L + U.length + 4) + prefixo

inductive Rotulo where
  | inicio | instrucao | pula | le | leNo (s : TM2ProcuraCodigos.Simbolo CircuitSym)
  | emite | emiteNo (s : TM2ProcuraCodigos.Simbolo CircuitSym) | default | descarta | fim
  deriving DecidableEq, Fintype

noncomputable def programa (segundo : Bool) :
    Program (TM2ProcuraCodigos.Simbolo CircuitSym) (TM2ProcuraCodigos.Simbolo CircuitSym) where
  Label := Rotulo
  main := .inicio
  op
    | .inicio => .pushOutput .fimRegistro .instrucao
    | .instrucao => .popInput .fim fun s =>
        if s = .separador then (if segundo then .pula else .le) else .instrucao
    | .pula => .popInput .default fun s =>
        if s = .fimRegistro then .le else if s = .separador then .default else .pula
    | .le => .popInput .default fun s =>
        if s = .fimRegistro then .emite else if s = .separador then .default else .leNo s
    | .leNo s => .pushWork₁ s .le
    | .emite => .popWork₁ .descarta fun s => .emiteNo s
    | .emiteNo s => .pushOutput s .emite
    | .default => .pushOutput (.dado .endMark) .descarta
    | .descarta => .popInput .fim fun _ => .descarta
    | .fim => .halt

noncomputable def cfg (segundo : Bool) (rotulo : Rotulo)
    (entrada : List (TM2ProcuraCodigos.Simbolo CircuitSym))
    (trabalho : List (TM2ProcuraCodigos.Simbolo CircuitSym) := [])
    (saida : List (TM2ProcuraCodigos.Simbolo CircuitSym) := [])
    (buffer : Option (TM2ProcuraCodigos.Simbolo CircuitSym) := none) :
    BuilderCfg (programa segundo) :=
  { initialCfg (programa segundo) entrada with
    label := some rotulo
    buffer₁ := buffer
    work₁ := trabalho
    output := saida }

private theorem comporExtrai {α : Type} (F : Option α → Option α) {n m : ℕ} {x y z : Option α}
    (hxy : F^[n] x = y) (hyz : F^[m] y = z) : F^[m + n] x = z := by
  rw [Function.iterate_add_apply, hxy, hyz]

private theorem umaExtrai {α : Type} (F : Option α → Option α) {x y : Option α}
    (h : F x = y) : F^[1] x = y := by simpa

private theorem pulaInstrucao_eval (segundo : Bool)
    (A R trabalho saida : List (TM2ProcuraCodigos.Simbolo CircuitSym))
    (buffer : Option (TM2ProcuraCodigos.Simbolo CircuitSym))
    (hsem : ∀ s ∈ A, s ≠ .separador) :
    (flip Option.bind (step (programa segundo)))^[A.length + 1]
      (some (cfg segundo .instrucao (A ++ .separador :: R) trabalho saida buffer)) =
    some (cfg segundo (if segundo then .pula else .le) R trabalho saida (some .separador)) := by
  induction A generalizing trabalho buffer with
  | nil => rfl
  | cons a A ih =>
      have ha : a ≠ .separador := hsem a (by simp)
      have htail : ∀ s ∈ A, s ≠ .separador := fun s hs => hsem s (List.mem_cons_of_mem _ hs)
      rw [show (a :: A).length + 1 = (A.length + 1) + 1 by simp, Function.iterate_succ_apply]
      have hstep : (flip Option.bind (step (programa segundo)))
          (some (cfg segundo .instrucao ((a :: A) ++ .separador :: R) trabalho saida buffer)) =
        some (cfg segundo .instrucao (A ++ .separador :: R) trabalho saida (some a)) := by
        simp [step, stepOp, cfg, programa, initialCfg, flip, Option.bind, ha]
      rw [hstep]
      exact ih trabalho (some a) htail

private theorem pulaPrimeiro_eval
    (L U trabalho saida : List (TM2ProcuraCodigos.Simbolo CircuitSym))
    (buffer : Option (TM2ProcuraCodigos.Simbolo CircuitSym))
    (hsem : ∀ s ∈ L, s ≠ .fimRegistro ∧ s ≠ .separador) :
    (flip Option.bind (step (programa true)))^[L.length + 1]
      (some (cfg true .pula (L ++ .fimRegistro :: U) trabalho saida buffer)) =
    some (cfg true .le U trabalho saida (some .fimRegistro)) := by
  induction L generalizing trabalho buffer with
  | nil => rfl
  | cons a L ih =>
      have ha := hsem a (by simp)
      have htail : ∀ s ∈ L, s ≠ .fimRegistro ∧ s ≠ .separador :=
        fun s hs => hsem s (List.mem_cons_of_mem _ hs)
      rw [show (a :: L).length + 1 = (L.length + 1) + 1 by simp, Function.iterate_succ_apply]
      have hstep : (flip Option.bind (step (programa true)))
          (some (cfg true .pula ((a :: L) ++ .fimRegistro :: U) trabalho saida buffer)) =
        some (cfg true .pula (L ++ .fimRegistro :: U) trabalho saida (some a)) := by
        simp [step, stepOp, cfg, programa, initialCfg, flip, Option.bind, ha.1, ha.2]
      rw [hstep]
      exact ih trabalho (some a) htail

private theorem lePresente_eval (segundo : Bool)
    (L U trabalho saida : List (TM2ProcuraCodigos.Simbolo CircuitSym))
    (buffer : Option (TM2ProcuraCodigos.Simbolo CircuitSym))
    (hsem : ∀ s ∈ L, s ≠ .fimRegistro ∧ s ≠ .separador) :
    (flip Option.bind (step (programa segundo)))^[2 * L.length + 1]
      (some (cfg segundo .le (L ++ .fimRegistro :: U) trabalho saida buffer)) =
    some (cfg segundo .emite U (L.reverse ++ trabalho) saida (some .fimRegistro)) := by
  induction L generalizing trabalho buffer with
  | nil => rfl
  | cons a L ih =>
      have ha := hsem a (by simp)
      have htail : ∀ s ∈ L, s ≠ .fimRegistro ∧ s ≠ .separador :=
        fun s hs => hsem s (List.mem_cons_of_mem _ hs)
      rw [show 2 * (a :: L).length + 1 = (2 * L.length + 1) + 1 + 1 by simp; omega,
        Function.iterate_succ_apply, Function.iterate_succ_apply]
      have hstep : (flip Option.bind (step (programa segundo)))
          ((flip Option.bind (step (programa segundo)))
            (some (cfg segundo .le ((a :: L) ++ .fimRegistro :: U) trabalho saida buffer))) =
        some (cfg segundo .le (L ++ .fimRegistro :: U) (a :: trabalho) saida (some a)) := by
        simp [step, stepOp, cfg, programa, initialCfg, flip, Option.bind, ha.1, ha.2]
      rw [hstep]
      simpa [List.reverse_cons, List.append_assoc] using ih (a :: trabalho) (some a) htail

private theorem emitePresente_eval (segundo : Bool)
    (U trabalho saida : List (TM2ProcuraCodigos.Simbolo CircuitSym))
    (buffer : Option (TM2ProcuraCodigos.Simbolo CircuitSym)) :
    (flip Option.bind (step (programa segundo)))^[2 * trabalho.length + 1]
      (some (cfg segundo .emite U trabalho saida buffer)) =
    some (cfg segundo .descarta U [] (trabalho.reverse ++ saida)) := by
  induction trabalho generalizing saida buffer with
  | nil => rfl
  | cons a trabalho ih =>
      rw [show 2 * (a :: trabalho).length + 1 = (2 * trabalho.length + 1) + 1 + 1 by simp; omega,
        Function.iterate_succ_apply, Function.iterate_succ_apply]
      change (flip Option.bind (step (programa segundo)))^[2 * trabalho.length + 1]
        (some (cfg segundo .emite U trabalho (a :: saida) (some a))) = _
      simpa [List.reverse_cons, List.append_assoc] using ih (a :: saida) (some a)

private theorem descartaExtrai_eval (segundo : Bool)
    (U saida : List (TM2ProcuraCodigos.Simbolo CircuitSym))
    (buffer : Option (TM2ProcuraCodigos.Simbolo CircuitSym)) :
    (flip Option.bind (step (programa segundo)))^[U.length + 1]
      (some (cfg segundo .descarta U [] saida buffer)) = some (cfg segundo .fim [] [] saida) := by
  induction U generalizing buffer with
  | nil => rfl
  | cons a U ih =>
      rw [show (a :: U).length + 1 = (U.length + 1) + 1 by simp, Function.iterate_succ_apply]
      exact ih (some a)

private theorem fimExtrai_eval (segundo : Bool) (saida : List (TM2ProcuraCodigos.Simbolo CircuitSym)) :
    (flip Option.bind (step (programa segundo)))^[1]
      (some (cfg segundo .fim [] [] saida)) = some (haltCfg (programa segundo) saida) := by rfl

private theorem defaultLe_eval (segundo : Bool) (U : List (TM2ProcuraCodigos.Simbolo CircuitSym))
    (buffer : Option (TM2ProcuraCodigos.Simbolo CircuitSym)) :
    (flip Option.bind (step (programa segundo)))^[U.length + 4]
      (some (cfg segundo .le (.separador :: U) [] [.fimRegistro] buffer)) =
    some (haltCfg (programa segundo) [.dado .endMark, .fimRegistro]) := by
  have h0 : (flip Option.bind (step (programa segundo)))^[1]
      (some (cfg segundo .le (.separador :: U) [] [.fimRegistro] buffer)) =
    some (cfg segundo .default U [] [.fimRegistro] (some .separador)) := by
    simp [step, stepOp, cfg, programa, initialCfg, flip, Option.bind]
  have h1 : (flip Option.bind (step (programa segundo)))^[1]
      (some (cfg segundo .default U [] [.fimRegistro] (some .separador))) =
    some (cfg segundo .descarta U [] [.dado .endMark, .fimRegistro] (some .separador)) := by rfl
  have hD := descartaExtrai_eval segundo U [.dado .endMark, .fimRegistro] (some .separador)
  have hF := fimExtrai_eval segundo [.dado .endMark, .fimRegistro]
  have h01 := comporExtrai (flip Option.bind (step (programa segundo))) h0 h1
  have h01D := comporExtrai (flip Option.bind (step (programa segundo))) h01 hD
  have hAll := comporExtrai (flip Option.bind (step (programa segundo))) h01D hF
  have htempo : 1 + (U.length + 1 + (1 + 1)) = U.length + 4 := by omega
  rw [← htempo]
  exact hAll

private theorem defaultPula_eval (U : List (TM2ProcuraCodigos.Simbolo CircuitSym))
    (buffer : Option (TM2ProcuraCodigos.Simbolo CircuitSym)) :
    (flip Option.bind (step (programa true)))^[U.length + 4]
      (some (cfg true .pula (.separador :: U) [] [.fimRegistro] buffer)) =
    some (haltCfg (programa true) [.dado .endMark, .fimRegistro]) := by
  have h0 : (flip Option.bind (step (programa true)))^[1]
      (some (cfg true .pula (.separador :: U) [] [.fimRegistro] buffer)) =
    some (cfg true .default U [] [.fimRegistro] (some .separador)) := by
    simp [step, stepOp, cfg, programa, initialCfg, flip, Option.bind]
  have h1 : (flip Option.bind (step (programa true)))^[1]
      (some (cfg true .default U [] [.fimRegistro] (some .separador))) =
    some (cfg true .descarta U [] [.dado .endMark, .fimRegistro] (some .separador)) := by rfl
  have hD := descartaExtrai_eval true U [.dado .endMark, .fimRegistro] (some .separador)
  have hF := fimExtrai_eval true [.dado .endMark, .fimRegistro]
  have h01 := comporExtrai (flip Option.bind (step (programa true))) h0 h1
  have h01D := comporExtrai (flip Option.bind (step (programa true))) h01 hD
  have hAll := comporExtrai (flip Option.bind (step (programa true))) h01D hF
  have htempo : 1 + (U.length + 1 + (1 + 1)) = U.length + 4 := by omega
  rw [← htempo]
  exact hAll

private theorem presente_eval (segundo : Bool)
    (L U : List (TM2ProcuraCodigos.Simbolo CircuitSym))
    (buffer : Option (TM2ProcuraCodigos.Simbolo CircuitSym))
    (hsem : ∀ s ∈ L, s ≠ .fimRegistro ∧ s ≠ .separador) :
    (flip Option.bind (step (programa segundo)))^[4 * L.length + U.length + 4]
      (some (cfg segundo .le (L ++ .fimRegistro :: U) [] [.fimRegistro] buffer)) =
    some (haltCfg (programa segundo) (L ++ [.fimRegistro])) := by
  have h1 := lePresente_eval segundo L U [] [.fimRegistro] buffer hsem
  simp only [List.append_nil] at h1
  have h2 := emitePresente_eval segundo U L.reverse [.fimRegistro] (some .fimRegistro)
  simp only [List.reverse_reverse] at h2
  have hD := descartaExtrai_eval segundo U (L.reverse.reverse ++ [.fimRegistro]) none
  have hF := fimExtrai_eval segundo (L.reverse.reverse ++ [.fimRegistro])
  simp only [List.reverse_reverse] at hD hF
  have h12 := comporExtrai (flip Option.bind (step (programa segundo))) h1 h2
  have h12D := comporExtrai (flip Option.bind (step (programa segundo))) h12 hD
  have hAll := comporExtrai (flip Option.bind (step (programa segundo))) h12D hF
  have htempo : 1 + (U.length + 1 + (2 * L.reverse.length + 1 + (2 * L.length + 1))) =
      4 * L.length + U.length + 4 := by simp; omega
  rw [← htempo]
  simpa [List.reverse_cons, List.append_assoc] using hAll

private theorem dadosLinha (xs : List CircuitSym) :
    ∀ s ∈ TM2ProcuraCodigos.codigoLinha xs, s ≠ .fimRegistro ∧ s ≠ .separador := by
  simp [TM2ProcuraCodigos.codigoLinha]

/-- Execução completa do extrator do primeiro ou segundo registro. -/
def extraiRegistro_run {n : ℕ} (segundo : Bool) (ins : Instrucao n)
    (pilha : List ℕ) (t : List (No n)) :
    EvalsToInTime (step (programa segundo)) (initialCfg (programa segundo) (entradaInstrucao ins pilha t))
      (some (haltCfg (programa segundo) (linhaExtraida segundo pilha)))
      (passosExtrai segundo ins pilha t) := by
  let A := TM2ProcuraCodigos.codigoLinha (encodeInstrucao ins)
  let T := TM2ProcuraCodigos.codigoTabela (t.map TM2ProcuraNo.encodeNo)
  have h0 : (flip Option.bind (step (programa segundo)))^[1]
      (some (cfg segundo .inicio (entradaInstrucao ins pilha t) [] [])) =
    some (cfg segundo .instrucao (entradaInstrucao ins pilha t) [] [.fimRegistro]) := by rfl
  have h1 := pulaInstrucao_eval segundo A (codigoEstado pilha t) [] [.fimRegistro] none
    (RamoInertePosfix.codigoInstrucao_semSeparador ins)
  have h01 := comporExtrai (flip Option.bind (step (programa segundo))) h0 h1
  cases segundo with
  | false =>
      cases pilha with
      | nil =>
          simp only [Bool.false_eq_true, if_false, codigoEstado, codigoPilha,
            TM2ProcuraCodigos.codigoTabela, List.flatMap_nil, List.nil_append] at h01
          have hD := defaultLe_eval false T (some .separador)
          have hAll := comporExtrai (flip Option.bind (step (programa false))) h01 hD
          refine ⟨⟨_, ?_⟩, le_rfl⟩
          simpa [passosExtrai, encNat, TM2ProcuraCodigos.codigoLinha,
 linhaExtraida, ExtracaoBinariaPosfix.decompoePilha,
            entradaInstrucao, codigoEstado, codigoPilha, TM2ProcuraCodigos.codigoTabela,
            A, T, cfg, initialCfg, programa] using hAll
      | cons b rest =>
          simp only [Bool.false_eq_true, if_false, codigoEstado, codigoPilha,
            TM2ProcuraCodigos.codigoTabela, List.flatMap_cons, List.map_cons, List.map_nil,
            List.append_assoc] at h01
          let L := TM2ProcuraCodigos.codigoLinha (encNat b)
          let U := codigoPilha rest ++ .separador :: T
          have hP := presente_eval false L U (some .separador) (dadosLinha (encNat b))
          have hAll := comporExtrai (flip Option.bind (step (programa false))) h01 hP
          refine ⟨⟨_, ?_⟩, le_rfl⟩
          simpa [passosExtrai, encNat, TM2ProcuraCodigos.codigoLinha,
 linhaExtraida, ExtracaoBinariaPosfix.decompoePilha,
            entradaInstrucao, codigoEstado, codigoPilha, TM2ProcuraCodigos.codigoTabela,
            A, T, L, U, cfg, initialCfg, programa, List.append_assoc] using hAll
  | true =>
      cases pilha with
      | nil =>
          simp only [if_true, codigoEstado, codigoPilha, TM2ProcuraCodigos.codigoTabela,
            List.flatMap_nil, List.nil_append] at h01
          have hD := defaultPula_eval T (some .separador)
          have hAll := comporExtrai (flip Option.bind (step (programa true))) h01 hD
          refine ⟨⟨_, ?_⟩, le_rfl⟩
          simpa [passosExtrai, encNat, TM2ProcuraCodigos.codigoLinha,
 linhaExtraida, ExtracaoBinariaPosfix.decompoePilha,
            entradaInstrucao, codigoEstado, codigoPilha, TM2ProcuraCodigos.codigoTabela,
            A, T, cfg, initialCfg, programa] using hAll
      | cons b pilha =>
          cases pilha with
          | nil =>
              simp only [if_true, codigoEstado, codigoPilha, TM2ProcuraCodigos.codigoTabela,
                List.flatMap_cons, List.map_cons, List.map_nil, List.append_assoc] at h01
              have hreg := pulaPrimeiro_eval (TM2ProcuraCodigos.codigoLinha (encNat b))
                (.separador :: T) [] [.fimRegistro] (some .separador) (dadosLinha (encNat b))
              have hD := defaultLe_eval true T (some .fimRegistro)
              have h01r := comporExtrai (flip Option.bind (step (programa true))) h01 hreg
              have hAll := comporExtrai (flip Option.bind (step (programa true))) h01r hD
              refine ⟨⟨_, ?_⟩, le_rfl⟩
              simpa [passosExtrai, encNat, TM2ProcuraCodigos.codigoLinha,
 linhaExtraida, ExtracaoBinariaPosfix.decompoePilha,
                entradaInstrucao, codigoEstado, codigoPilha, TM2ProcuraCodigos.codigoTabela,
                A, T, cfg, initialCfg, programa, List.append_assoc] using hAll
          | cons a rest =>
              simp only [if_true, codigoEstado, codigoPilha, TM2ProcuraCodigos.codigoTabela,
                List.flatMap_cons, List.map_cons, List.map_nil, List.append_assoc] at h01
              let B := TM2ProcuraCodigos.codigoLinha (encNat b)
              let L := TM2ProcuraCodigos.codigoLinha (encNat a)
              let U := codigoPilha rest ++ .separador :: T
              have hreg := pulaPrimeiro_eval B (L ++ .fimRegistro :: U) [] [.fimRegistro]
                (some .separador) (dadosLinha (encNat b))
              have hP := presente_eval true L U (some .fimRegistro) (dadosLinha (encNat a))
              have h01r := comporExtrai (flip Option.bind (step (programa true))) h01 hreg
              have hAll := comporExtrai (flip Option.bind (step (programa true))) h01r hP
              refine ⟨⟨_, ?_⟩, le_rfl⟩
              simpa [passosExtrai, encNat, TM2ProcuraCodigos.codigoLinha,
 linhaExtraida, ExtracaoBinariaPosfix.decompoePilha,
                entradaInstrucao, codigoEstado, codigoPilha, TM2ProcuraCodigos.codigoTabela,
                A, T, B, L, U, cfg, initialCfg, programa, List.append_assoc] using hAll

/-- O custo por casos é dominado por 6X+20. -/
theorem passosExtrai_le {n : ℕ} (segundo : Bool) (ins : Instrucao n)
    (pilha : List ℕ) (t : List (No n)) :
    passosExtrai segundo ins pilha t ≤ 6 * (entradaInstrucao ins pilha t).length + 20 := by
  cases segundo <;> cases pilha with
  | nil =>
      simp [passosExtrai, entradaInstrucao, codigoEstado, codigoPilha,
        TM2ProcuraCodigos.codigoTabela, TM2ProcuraCodigos.codigoLinha, encNat]
      omega
  | cons b rest =>
      cases rest with
      | nil =>
          simp [passosExtrai, entradaInstrucao, codigoEstado, codigoPilha,
            TM2ProcuraCodigos.codigoTabela, TM2ProcuraCodigos.codigoLinha, encNat]
          omega
      | cons a rest =>
          simp [passosExtrai, entradaInstrucao, codigoEstado, codigoPilha,
            TM2ProcuraCodigos.codigoTabela, TM2ProcuraCodigos.codigoLinha, encNat]
          omega

/-- O extrator parametrizado é polinomial e tem saída crua. -/
noncomputable def extraiRegistro_computaEmTempoPolinomial (n : ℕ) (segundo : Bool) :
    Turing.TM2ComputableInPolyTime
      (fun p : Instrucao n × (List ℕ × List (No n)) => entradaInstrucao p.1 p.2.1 p.2.2)
      id (fun p => linhaExtraida segundo p.2.1) := by
  let tempo : Polynomial ℕ := 6 * Polynomial.X + 20
  refine
    { tm := compile (programa segundo)
      inputAlphabet := Equiv.refl _
      outputAlphabet := Equiv.refl _
      time := tempo
      outputsFun := ?_ }
  intro p
  rcases p with ⟨ins, pilha, t⟩
  have h := compile_evalsToInTime (programa segundo) (extraiRegistro_run segundo ins pilha t)
  simp only [compile, Equiv.refl]
  simp only [List.map_id]
  have hcompiled : Turing.TM2OutputsInTime (compile (programa segundo))
      (entradaInstrucao ins pilha t) (some (linhaExtraida segundo pilha))
      (passosExtrai segundo ins pilha t) := by
    unfold Turing.TM2OutputsInTime
    simp only [Option.map_some]
    rw [← encodeCfg_initialCfg, ← encodeCfg_haltCfg]
    exact h
  refine ⟨hcompiled.toEvalsTo, hcompiled.steps_le_m.trans ?_⟩
  simpa [tempo, Polynomial.eval_add, Polynomial.eval_mul, Polynomial.eval_X] using
    passosExtrai_le segundo ins pilha t

end TGLExt.ExtraiRegistroPilha


namespace TGLExt.RemovePrimeiroID

open StateTransition
open CLRS.Chapter34
open CLRS.Chapter34.Turing.PolyBuilder
open TGLExt.ODAGDaEliminacao
open TGLExt.EstadoPosfixNaFita

inductive Rotulo where
  | pula | carrega (vazio : Bool) | emite (vazio : Bool)
  | emiteNo (vazio : Bool) (s : TM2ProcuraCodigos.Simbolo CircuitSym) | marca | fim
  deriving DecidableEq, Fintype

noncomputable def programa : Program (TM2ProcuraCodigos.Simbolo CircuitSym)
    (TM2ProcuraCodigos.Simbolo CircuitSym) where
  Label := Rotulo
  main := .pula
  op
    | .pula => .popInput .fim fun s =>
        if s = .separador then .carrega true else if s = .fimRegistro then .carrega false else .pula
    | .carrega vazio => .moveInputWork₁ (.emite vazio) fun _ => .carrega vazio
    | .emite vazio => .popWork₁ (if vazio then .marca else .fim) fun s => .emiteNo vazio s
    | .emiteNo vazio s => .pushOutput s (.emite vazio)
    | .marca => .pushOutput .separador .fim
    | .fim => .halt

noncomputable def cfg (rotulo : Rotulo) (entrada : List (TM2ProcuraCodigos.Simbolo CircuitSym))
    (trabalho : List (TM2ProcuraCodigos.Simbolo CircuitSym) := [])
    (saida : List (TM2ProcuraCodigos.Simbolo CircuitSym) := [])
    (buffer : Option (TM2ProcuraCodigos.Simbolo CircuitSym) := none) : BuilderCfg programa :=
  { initialCfg programa entrada with
    label := some rotulo
    buffer₁ := buffer
    work₁ := trabalho
    output := saida }

private theorem comporRemove {α : Type} (F : Option α → Option α) {n m : ℕ} {x y z : Option α}
    (hxy : F^[n] x = y) (hyz : F^[m] y = z) : F^[m + n] x = z := by
  rw [Function.iterate_add_apply, hxy, hyz]

private theorem umaRemove {α : Type} (F : Option α → Option α) {x y : Option α}
    (h : F x = y) : F^[1] x = y := by simpa

private theorem pula_eval (L R trabalho saida : List (TM2ProcuraCodigos.Simbolo CircuitSym))
    (buffer : Option (TM2ProcuraCodigos.Simbolo CircuitSym))
    (hsem : ∀ s ∈ L, s ≠ .separador ∧ s ≠ .fimRegistro) :
    (flip Option.bind (step programa))^[L.length + 1]
      (some (cfg .pula (L ++ .fimRegistro :: R) trabalho saida buffer)) =
    some (cfg (.carrega false) R trabalho saida (some .fimRegistro)) := by
  induction L generalizing trabalho buffer with
  | nil => rfl
  | cons a L ih =>
      have ha := hsem a (by simp)
      have htail : ∀ s ∈ L, s ≠ .separador ∧ s ≠ .fimRegistro :=
        fun s hs => hsem s (List.mem_cons_of_mem _ hs)
      rw [show (a :: L).length + 1 = (L.length + 1) + 1 by simp, Function.iterate_succ_apply]
      have hstep : (flip Option.bind (step programa))
          (some (cfg .pula ((a :: L) ++ .fimRegistro :: R) trabalho saida buffer)) =
        some (cfg .pula (L ++ .fimRegistro :: R) trabalho saida (some a)) := by
        simp [step, stepOp, cfg, programa, initialCfg, flip, Option.bind, ha.1, ha.2]
      rw [hstep]
      exact ih trabalho (some a) htail

private theorem carrega_eval (vazio : Bool) (R trabalho saida :
    List (TM2ProcuraCodigos.Simbolo CircuitSym))
    (buffer : Option (TM2ProcuraCodigos.Simbolo CircuitSym)) :
    (flip Option.bind (step programa))^[R.length + 1]
      (some (cfg (.carrega vazio) R trabalho saida buffer)) =
    some (cfg (.emite vazio) [] (R.reverse ++ trabalho) saida) := by
  induction R generalizing trabalho buffer with
  | nil => rfl
  | cons a R ih =>
      rw [show (a :: R).length + 1 = (R.length + 1) + 1 by simp, Function.iterate_succ_apply]
      change (flip Option.bind (step programa))^[R.length + 1]
        (some (cfg (.carrega vazio) R (a :: trabalho) saida (some a))) = _
      simpa [List.reverse_cons, List.append_assoc] using ih (a :: trabalho) (some a)

private theorem emite_eval (vazio : Bool) (trabalho saida :
    List (TM2ProcuraCodigos.Simbolo CircuitSym))
    (buffer : Option (TM2ProcuraCodigos.Simbolo CircuitSym)) :
    (flip Option.bind (step programa))^[2 * trabalho.length + 1]
      (some (cfg (.emite vazio) [] trabalho saida buffer)) =
    some (cfg (if vazio then .marca else .fim) [] [] (trabalho.reverse ++ saida)) := by
  induction trabalho generalizing saida buffer with
  | nil => rfl
  | cons a trabalho ih =>
      rw [show 2 * (a :: trabalho).length + 1 = (2 * trabalho.length + 1) + 1 + 1 by simp; omega,
        Function.iterate_succ_apply, Function.iterate_succ_apply]
      change (flip Option.bind (step programa))^[2 * trabalho.length + 1]
        (some (cfg (.emite vazio) [] trabalho (a :: saida) (some a))) = _
      simpa [List.reverse_cons, List.append_assoc] using ih (a :: saida) (some a)

private theorem fim_eval (saida : List (TM2ProcuraCodigos.Simbolo CircuitSym)) :
    (flip Option.bind (step programa))^[1] (some (cfg .fim [] [] saida)) =
      some (haltCfg programa saida) := by rfl

/-- Custo exato da retirada do primeiro ID, ou da cópia do estado vazio. -/
def passosRemovePrimeiro {n : ℕ} (pilha : List ℕ) (t : List (No n)) : ℕ :=
  match pilha with
  | [] => 3 * (TM2ProcuraCodigos.codigoTabela (t.map TM2ProcuraNo.encodeNo)).length + 5
  | b :: rest =>
      (TM2ProcuraCodigos.codigoLinha (encNat b)).length +
        3 * (codigoEstado rest t).length + 4

/-- Execução da retirada do primeiro ID. -/
def removePrimeiro_run {n : ℕ} (pilha : List ℕ) (t : List (No n)) :
    EvalsToInTime (step programa) (initialCfg programa (codigoEstado pilha t))
      (some (haltCfg programa (codigoEstado pilha.tail t)))
      (passosRemovePrimeiro pilha t) := by
  let T := TM2ProcuraCodigos.codigoTabela (t.map TM2ProcuraNo.encodeNo)
  cases pilha with
  | nil =>
      have h0 : (flip Option.bind (step programa))^[1]
          (some (cfg .pula (.separador :: T) [] [] none)) =
        some (cfg (.carrega true) T [] [] (some .separador)) := by
        simp [step, stepOp, cfg, programa, initialCfg, flip, Option.bind]
      have h1 := carrega_eval true T [] [] (some .separador)
      have h2 := emite_eval true T.reverse [] none
      have hM : (flip Option.bind (step programa))^[1]
          (some (cfg .marca [] [] T.reverse.reverse)) =
        some (cfg .fim [] [] (.separador :: T.reverse.reverse)) := by rfl
      have hF := fim_eval (.separador :: T.reverse.reverse)
      simp only [List.append_nil, List.reverse_reverse, if_true] at h1 h2 hM hF
      have h01 := comporRemove (flip Option.bind (step programa)) h0 h1
      have h012 := comporRemove (flip Option.bind (step programa)) h01 h2
      have h012M := comporRemove (flip Option.bind (step programa)) h012 hM
      have hAll := comporRemove (flip Option.bind (step programa)) h012M hF
      have htempo : 1 + (1 + (2 * T.reverse.length + 1 + (T.length + 1 + 1))) =
          passosRemovePrimeiro [] t := by
        simp [passosRemovePrimeiro, codigoEstado, codigoPilha,
          TM2ProcuraCodigos.codigoTabela, T]
        omega
      rw [← htempo]
      refine ⟨⟨_, ?_⟩, le_rfl⟩
      exact hAll
  | cons b rest =>
      let L := TM2ProcuraCodigos.codigoLinha (encNat b)
      let R := codigoEstado rest t
      have h0 := pula_eval L R [] [] none (by simp [L, TM2ProcuraCodigos.codigoLinha])
      have h1 := carrega_eval false R [] [] (some .fimRegistro)
      have h2 := emite_eval false R.reverse [] none
      have hF := fim_eval R.reverse.reverse
      simp only [List.append_nil, List.reverse_reverse, if_false] at h1 h2 hF
      have h01 := comporRemove (flip Option.bind (step programa)) h0 h1
      have h012 := comporRemove (flip Option.bind (step programa)) h01 h2
      have hAll := comporRemove (flip Option.bind (step programa)) h012 hF
      have htempo : 1 + (2 * R.reverse.length + 1 + (R.length + 1 + (L.length + 1))) =
          passosRemovePrimeiro (b :: rest) t := by
        simp [passosRemovePrimeiro, L, R]
        omega
      rw [← htempo]
      have hEntrada : codigoEstado (b :: rest) t = L ++ .fimRegistro :: R := by
        simp [codigoEstado, codigoPilha, TM2ProcuraCodigos.codigoTabela, L, R,
          List.map_cons, List.flatMap_cons, List.append_assoc]
      have hSaida : codigoEstado (b :: rest).tail t = R := by rfl
      rw [hEntrada, hSaida]
      refine ⟨⟨_, ?_⟩, le_rfl⟩
      exact hAll

/-- A retirada tem envelope linear. -/
noncomputable def removePrimeiro_computaEmTempoPolinomial (n : ℕ) :
    Turing.TM2ComputableInPolyTime
      (fun s : List ℕ × List (No n) => codigoEstado s.1 s.2)
      (fun s : List ℕ × List (No n) => codigoEstado s.1 s.2)
      (fun s => (s.1.tail, s.2)) := by
  let tempo : Polynomial ℕ := 4 * Polynomial.X + 6
  refine
    { tm := compile programa
      inputAlphabet := Equiv.refl _
      outputAlphabet := Equiv.refl _
      time := tempo
      outputsFun := ?_ }
  intro s
  rcases s with ⟨pilha, t⟩
  have h := compile_evalsToInTime programa (removePrimeiro_run pilha t)
  simp only [compile, Equiv.refl]
  simp only [List.map_id]
  have hcompiled : Turing.TM2OutputsInTime (compile programa)
      (codigoEstado pilha t) (some (codigoEstado pilha.tail t))
      (passosRemovePrimeiro pilha t) := by
    unfold Turing.TM2OutputsInTime
    simp only [Option.map_some]
    rw [← encodeCfg_initialCfg, ← encodeCfg_haltCfg]
    exact h
  refine ⟨hcompiled.toEvalsTo, hcompiled.steps_le_m.trans ?_⟩
  have hbound : passosRemovePrimeiro pilha t ≤ 4 * (codigoEstado pilha t).length + 6 := by
    cases pilha <;>
      simp [passosRemovePrimeiro, codigoEstado, codigoPilha,
        TM2ProcuraCodigos.codigoTabela, TM2ProcuraCodigos.codigoLinha, encNat] <;> omega
  simpa [tempo, Polynomial.eval_add, Polynomial.eval_mul, Polynomial.eval_X] using hbound

end TGLExt.RemovePrimeiroID


namespace TGLExt.RestoDepoisDoisIDs

open CLRS.Chapter34
open TGLExt.ODAGDaEliminacao
open TGLExt.PostfixDAGNaFita
open TGLExt.EstadoPosfixNaFita

/-- Duas retiradas de cauda são exatamente drop 2. -/
theorem dropDois_tail_tail (pilha : List ℕ) : pilha.drop 2 = pilha.tail.tail := by
  cases pilha with
  | nil => rfl
  | cons _ rest => cases rest <;> rfl

/-- O restante da pilha depois dos dois IDs, com tabela preservada. -/
noncomputable def restoDepoisDois_computaEmTempoPolinomial (n : ℕ) :
    Turing.TM2ComputableInPolyTime
      (fun p : Instrucao n × (List ℕ × List (No n)) => entradaInstrucao p.1 p.2.1 p.2.2)
      id (fun p => codigoEstado (p.2.1.drop 2) p.2.2) := by
  let inerte := RamoInertePosfix.inerte_computaEmTempoPolinomial n
  let inerteTipado : Turing.TM2ComputableInPolyTime
      (fun p : Instrucao n × (List ℕ × List (No n)) => entradaInstrucao p.1 p.2.1 p.2.2)
      (fun s : List ℕ × List (No n) => codigoEstado s.1 s.2)
      (fun p => (p.2.1, p.2.2)) :=
    { tm := inerte.tm
      inputAlphabet := inerte.inputAlphabet
      outputAlphabet := inerte.outputAlphabet
      time := inerte.time
      outputsFun := fun p => by simpa only [id_eq] using inerte.outputsFun p }
  let remove := RemovePrimeiroID.removePrimeiro_computaEmTempoPolinomial n
  let uma := Classical.choice
    (Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch inerteTipado remove)
  let duas := Classical.choice (Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch uma remove)
  refine
    { tm := duas.tm
      inputAlphabet := duas.inputAlphabet
      outputAlphabet := duas.outputAlphabet
      time := duas.time
      outputsFun := ?_ }
  intro p
  simpa only [Function.comp_def, id_eq, dropDois_tail_tail] using duas.outputsFun p

end TGLExt.RestoDepoisDoisIDs


namespace TGLExt.RamoBinarioPosfix

open CLRS.Chapter34
open CLRS.Chapter34.Turing.PolyBuilder
open TGLExt.ODAGDaEliminacao
open TGLExt.PostfixDAGNaFita
open TGLExt.EstadoPosfixNaFita

/-- Converte o terminador de B no separador que antecede a tabela. -/
def fimParaSeparador : TM2ProcuraCodigos.Simbolo CircuitSym → TM2ProcuraCodigos.Simbolo CircuitSym
  | .fimRegistro => .separador
  | s => s

/-- A concatenação dos quatro blocos é exatamente a entrada binária total. -/
theorem blocosBinarios {n : ℕ} (p : Instrucao n × (List ℕ × List (No n))) :
    let d := ExtracaoBinariaPosfix.decompoePilha p.2.1
    (codigoPilha d.2.2 ++ [.separador]) ++
      ((ExtraiRegistroPilha.linhaExtraida true p.2.1 ++
          (ExtraiRegistroPilha.linhaExtraida false p.2.1).map fimParaSeparador) ++
        TM2ProcuraCodigos.codigoTabela (p.2.2.map TM2ProcuraNo.encodeNo)) =
      ExtracaoBinariaPosfix.entradaBinariaTotal p := by
  rw [ExtracaoBinariaPosfix.entradaBinariaTotal_expande]
  simp [ExtraiRegistroPilha.linhaExtraida, fimParaSeparador,
    TM2ProcuraCodigos.codigoLinha, List.map_append, List.map_cons, List.map_nil,
    List.singleton_append, List.cons_append, List.nil_append, List.append_assoc]

/-- Ramo binário total, para E (true) ou OU (false). -/
noncomputable def ramoBinario_computaEmTempoPolinomial (n : ℕ) (conjuncao : Bool) :
    Turing.TM2ComputableInPolyTime
      (fun p : Instrucao n × (List ℕ × List (No n)) => entradaInstrucao p.1 p.2.1 p.2.2) id
      (fun p =>
        let d := ExtracaoBinariaPosfix.decompoePilha p.2.1
        let r := PreparaBinarioNaFita.internoBinarioFixo conjuncao d.1 d.2.1 p.2.2
        codigoEstado (r.2 :: d.2.2) r.1) := by
  let resto := RestoDepoisDoisIDs.restoDepoisDois_computaEmTempoPolinomial n
  let restoTipado : Turing.TM2ComputableInPolyTime
      (fun p : Instrucao n × (List ℕ × List (No n)) => entradaInstrucao p.1 p.2.1 p.2.2)
      (fun q : List ℕ × List (TM2ProcuraCodigos.Simbolo CircuitSym) =>
        FolhaPosfixNaFita.entradaComPrefixo q.1 q.2)
      (fun p => (p.2.1.drop 2,
        TM2ProcuraCodigos.codigoTabela (p.2.2.map TM2ProcuraNo.encodeNo))) := by
    refine
      { tm := resto.tm
        inputAlphabet := resto.inputAlphabet
        outputAlphabet := resto.outputAlphabet
        time := resto.time
        outputsFun := ?_ }
    intro p
    simpa only [FolhaPosfixNaFita.entradaComPrefixo, codigoEstado, id_eq] using resto.outputsFun p
  let restoSep := Classical.choice
    (Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch restoTipado
      FolhaPosfixNaFita.preservaPrefixo_computaEmTempoPolinomial)
  let tabela := Classical.choice
    (Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch restoTipado
      FolhaPosfixNaFita.removePrefixo_computaEmTempoPolinomial)
  let A := ExtraiRegistroPilha.extraiRegistro_computaEmTempoPolinomial n true
  let B0 := ExtraiRegistroPilha.extraiRegistro_computaEmTempoPolinomial n false
  let B := Classical.choice
    (Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch B0
      (listMap_computableInPolyTime fimParaSeparador))
  let AB := TM2SameInputQuad.sameInputQuad_computableInPolyTime
    TabelaMaisResposta.encodeSimbolo TabelaMaisResposta.decodeSimbolo
    TabelaMaisResposta.decodeSimbolo_encodeSimbolo A B
  let consulta := TM2SameInputQuad.sameInputQuad_computableInPolyTime
    TabelaMaisResposta.encodeSimbolo TabelaMaisResposta.decodeSimbolo
    TabelaMaisResposta.decodeSimbolo_encodeSimbolo AB tabela
  let completo := TM2SameInputQuad.sameInputQuad_computableInPolyTime
    TabelaMaisResposta.encodeSimbolo TabelaMaisResposta.decodeSimbolo
    TabelaMaisResposta.decodeSimbolo_encodeSimbolo restoSep consulta
  let preparada : Turing.TM2ComputableInPolyTime
      (fun p : Instrucao n × (List ℕ × List (No n)) => entradaInstrucao p.1 p.2.1 p.2.2)
      (fun q : ℕ × (ℕ × (List ℕ × List (No n))) =>
        BinarioPosfixNaFita.entradaBinariaPronta q.1 q.2.1 q.2.2.1 q.2.2.2)
      (fun p =>
        let d := ExtracaoBinariaPosfix.decompoePilha p.2.1
        (d.1, d.2.1, d.2.2, p.2.2)) := by
    refine
      { tm := completo.tm
        inputAlphabet := completo.inputAlphabet
        outputAlphabet := completo.outputAlphabet
        time := completo.time
        outputsFun := ?_ }
    intro p
    have htarget :
        BinarioPosfixNaFita.entradaBinariaPronta
          (ExtracaoBinariaPosfix.decompoePilha p.2.1).1
          (ExtracaoBinariaPosfix.decompoePilha p.2.1).2.1
          (ExtracaoBinariaPosfix.decompoePilha p.2.1).2.2 p.2.2 =
        ExtracaoBinariaPosfix.entradaBinariaTotal p := by rfl
    rw [htarget, ← blocosBinarios p]
    simpa only [Function.comp_def, id_eq, ExtracaoBinariaPosfix.decompoePilha,
      List.append_assoc] using completo.outputsFun p
  let binario := BinarioPosfixNaFita.binarioPronto_computaEmTempoPolinomial n conjuncao
  let total := Classical.choice
    (Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch preparada binario)
  refine
    { tm := total.tm
      inputAlphabet := total.inputAlphabet
      outputAlphabet := total.outputAlphabet
      time := total.time
      outputsFun := ?_ }
  intro p
  simpa only [Function.comp_def, id_eq] using total.outputsFun p

/-- No caso binário válido, o ramo total coincide com executaInstrucao. -/
theorem ramoBinario_correto {n : ℕ} (conjuncao : Bool) (a b : ℕ)
    (rest : List ℕ) (t : List (No n)) :
    let d := ExtracaoBinariaPosfix.decompoePilha (b :: a :: rest)
    let r := PreparaBinarioNaFita.internoBinarioFixo conjuncao d.1 d.2.1 t
    (r.2 :: d.2.2, r.1) =
      executaInstrucao (if conjuncao then .e else .ou) (b :: a :: rest, t) := by
  simpa [ExtracaoBinariaPosfix.decompoePilha] using
    BinarioPosfixNaFita.binarioPronto_semantica conjuncao a b rest t

end TGLExt.RamoBinarioPosfix


namespace TGLExt.PassoPosfixNaFita

open CLRS.Chapter34
open TGLExt.ODAGDaEliminacao
open TGLExt.PostfixDAGNaFita
open TGLExt.EstadoPosfixNaFita

/-- Saída crua do ramo de folha. -/
def saidaFolha {n : ℕ} (p : Instrucao n × (List ℕ × List (No n))) :
    List (TM2ProcuraCodigos.Simbolo CircuitSym) :=
  let r := internoNo (PreparaFolhaPosfix.noTotalFolha p.1) p.2.2
  codigoEstado (r.2 :: p.2.1) r.1

/-- Saída crua de um operador binário fixo. -/
def saidaBinaria {n : ℕ} (conjuncao : Bool)
    (p : Instrucao n × (List ℕ × List (No n))) :
    List (TM2ProcuraCodigos.Simbolo CircuitSym) :=
  let d := ExtracaoBinariaPosfix.decompoePilha p.2.1
  let r := PreparaBinarioNaFita.internoBinarioFixo conjuncao d.1 d.2.1 p.2.2
  codigoEstado (r.2 :: d.2.2) r.1

/-- A árvore de decisão: folha; senão, binário com dois IDs ou inércia. -/
def saidaSelecionada {n : ℕ} (p : Instrucao n × (List ℕ × List (No n))) :
    List (TM2ProcuraCodigos.Simbolo CircuitSym) :=
  if GuardaPrimeiroSimbolo.ehFolhaSimbolo (GuardaPrimeiroSimbolo.primeiroSimbolo p.1) then
    saidaFolha p
  else if GuardaAridadePilha.temDoisIDs p.2.1 then
    if GuardaPrimeiroSimbolo.ehESimbolo (GuardaPrimeiroSimbolo.primeiroSimbolo p.1) then
      saidaBinaria true p
    else saidaBinaria false p
  else codigoEstado p.2.1 p.2.2

/-- Todas as seleções compostas formam uma única TM2 polinomial. -/
noncomputable def selecionada_computaEmTempoPolinomial (n : ℕ) :
    Turing.TM2ComputableInPolyTime
      (fun p : Instrucao n × (List ℕ × List (No n)) => entradaInstrucao p.1 p.2.1 p.2.2)
      id saidaSelecionada := by
  let Gfolha := GuardaPrimeiroSimbolo.guardaPrimeiro_computaEmTempoPolinomial
    GuardaPrimeiroSimbolo.ehFolhaSimbolo (n := n)
  let Garidade := GuardaAridadePilha.guardaAridade_computaEmTempoPolinomial n
  let GE := GuardaPrimeiroSimbolo.guardaPrimeiro_computaEmTempoPolinomial
    GuardaPrimeiroSimbolo.ehESimbolo (n := n)
  let folha : Turing.TM2ComputableInPolyTime
      (fun p : Instrucao n × (List ℕ × List (No n)) => entradaInstrucao p.1 p.2.1 p.2.2)
      id saidaFolha := by
    convert RamoFolhaPosfix.ramoFolha_computaEmTempoPolinomial n using 1
    funext p
    rfl
  let E : Turing.TM2ComputableInPolyTime
      (fun p : Instrucao n × (List ℕ × List (No n)) => entradaInstrucao p.1 p.2.1 p.2.2)
      id (saidaBinaria true) := by
    convert RamoBinarioPosfix.ramoBinario_computaEmTempoPolinomial n true using 1
    funext p
    rfl
  let OU : Turing.TM2ComputableInPolyTime
      (fun p : Instrucao n × (List ℕ × List (No n)) => entradaInstrucao p.1 p.2.1 p.2.2)
      id (saidaBinaria false) := by
    convert RamoBinarioPosfix.ramoBinario_computaEmTempoPolinomial n false using 1
    funext p
    rfl
  let escolhe := SelecaoQuadNaFita.selecaoQuad GE E OU
  let inerte := RamoInertePosfix.inerte_computaEmTempoPolinomial n
  let naoFolha := SelecaoQuadNaFita.selecaoQuad Garidade escolhe inerte
  let total := SelecaoQuadNaFita.selecaoQuad Gfolha folha naoFolha
  convert total using 1
  funext p
  rfl

/-- A árvore física implementa exatamente o passo funcional, inclusive os casos inertes. -/
theorem saidaSelecionada_correta {n : ℕ} (p : Instrucao n × (List ℕ × List (No n))) :
    saidaSelecionada p =
      let s := executaInstrucao p.1 (p.2.1, p.2.2)
      codigoEstado s.1 s.2 := by
  rcases p with ⟨ins, pilha, t⟩
  cases ins with
  | falso =>
      have hf := RamoFolhaPosfix.ramoFolha_correto .falso pilha t (by rfl)
      simpa [saidaSelecionada, saidaFolha, GuardaPrimeiroSimbolo.ehFolhaSimbolo,
        GuardaPrimeiroSimbolo.primeiroSimbolo, GuardaPrimeiroSimbolo.primeiroCircuito] using
        congrArg (fun s : List ℕ × List (No n) => codigoEstado s.1 s.2) hf
  | verdadeiro =>
      have hf := RamoFolhaPosfix.ramoFolha_correto .verdadeiro pilha t (by rfl)
      simpa [saidaSelecionada, saidaFolha, GuardaPrimeiroSimbolo.ehFolhaSimbolo,
        GuardaPrimeiroSimbolo.primeiroSimbolo, GuardaPrimeiroSimbolo.primeiroCircuito] using
        congrArg (fun s : List ℕ × List (No n) => codigoEstado s.1 s.2) hf
  | letra l =>
      have hf := RamoFolhaPosfix.ramoFolha_correto (.letra l) pilha t (by rfl)
      simpa [saidaSelecionada, saidaFolha, GuardaPrimeiroSimbolo.ehFolhaSimbolo,
        GuardaPrimeiroSimbolo.primeiroSimbolo, GuardaPrimeiroSimbolo.primeiroCircuito] using
        congrArg (fun s : List ℕ × List (No n) => codigoEstado s.1 s.2) hf
  | e =>
      cases pilha with
      | nil =>
          simp [saidaSelecionada, GuardaPrimeiroSimbolo.ehFolhaSimbolo,
            GuardaPrimeiroSimbolo.primeiroSimbolo, GuardaPrimeiroSimbolo.primeiroCircuito,
            GuardaAridadePilha.temDoisIDs, executaInstrucao]
      | cons b rest =>
          cases rest with
          | nil =>
              simp [saidaSelecionada, GuardaPrimeiroSimbolo.ehFolhaSimbolo,
                GuardaPrimeiroSimbolo.primeiroSimbolo, GuardaPrimeiroSimbolo.primeiroCircuito,
                GuardaAridadePilha.temDoisIDs, executaInstrucao]
          | cons a rest =>
              have hb := RamoBinarioPosfix.ramoBinario_correto true a b rest t
              simp [saidaSelecionada, GuardaPrimeiroSimbolo.ehFolhaSimbolo,
                GuardaPrimeiroSimbolo.primeiroSimbolo, GuardaPrimeiroSimbolo.primeiroCircuito,
                GuardaPrimeiroSimbolo.ehESimbolo, GuardaAridadePilha.temDoisIDs]
              exact congrArg (fun s : List ℕ × List (No n) => codigoEstado s.1 s.2)
                (by simpa [ExtracaoBinariaPosfix.decompoePilha] using hb)
  | ou =>
      cases pilha with
      | nil =>
          simp [saidaSelecionada, GuardaPrimeiroSimbolo.ehFolhaSimbolo,
            GuardaPrimeiroSimbolo.primeiroSimbolo, GuardaPrimeiroSimbolo.primeiroCircuito,
            GuardaAridadePilha.temDoisIDs, executaInstrucao]
      | cons b rest =>
          cases rest with
          | nil =>
              simp [saidaSelecionada, GuardaPrimeiroSimbolo.ehFolhaSimbolo,
                GuardaPrimeiroSimbolo.primeiroSimbolo, GuardaPrimeiroSimbolo.primeiroCircuito,
                GuardaAridadePilha.temDoisIDs, executaInstrucao]
          | cons a rest =>
              have hb := RamoBinarioPosfix.ramoBinario_correto false a b rest t
              simp [saidaSelecionada, GuardaPrimeiroSimbolo.ehFolhaSimbolo,
                GuardaPrimeiroSimbolo.primeiroSimbolo, GuardaPrimeiroSimbolo.primeiroCircuito,
                GuardaPrimeiroSimbolo.ehESimbolo, GuardaAridadePilha.temDoisIDs]
              exact congrArg (fun s : List ℕ × List (No n) => codigoEstado s.1 s.2)
                (by simpa [ExtracaoBinariaPosfix.decompoePilha] using hb)

/-- Um passo pós-fixado completo e correto em TM2 polinomial. -/
noncomputable def passo_computaEmTempoPolinomial (n : ℕ) :
    Turing.TM2ComputableInPolyTime
      (fun p : Instrucao n × (List ℕ × List (No n)) => entradaInstrucao p.1 p.2.1 p.2.2)
      id (fun p =>
        let s := executaInstrucao p.1 (p.2.1, p.2.2)
        codigoEstado s.1 s.2) := by
  let total := selecionada_computaEmTempoPolinomial n
  refine
    { tm := total.tm
      inputAlphabet := total.inputAlphabet
      outputAlphabet := total.outputAlphabet
      time := total.time
      outputsFun := ?_ }
  intro p
  have run := total.outputsFun p
  rw [saidaSelecionada_correta p] at run
  exact run

end TGLExt.PassoPosfixNaFita


namespace TGLExt.PosfixTabelaNaFita

open CLRS.Chapter34
open TGLExt.ODAGDaEliminacao
open TGLExt.TraducaoTuring
open TGLExt.PostfixDAGNaFita

/-- Lê uma linha de dados terminada por fimRegistro. -/
def decLinha : List (TM2ProcuraCodigos.Simbolo CircuitSym) →
    Option (List CircuitSym × List (TM2ProcuraCodigos.Simbolo CircuitSym))
  | .dado c :: rest =>
      match decLinha rest with
      | some (linha, sufixo) => some (c :: linha, sufixo)
      | none => none
  | .fimRegistro :: rest => some ([], rest)
  | _ => none

/-- Decodificação de registros consecutivos com combustível explícito. -/
def decTabelaFuel : ℕ → List (TM2ProcuraCodigos.Simbolo CircuitSym) →
    Option (List (List CircuitSym))
  | 0, _ => none
  | _ + 1, [] => some []
  | fuel + 1, xs =>
      match decLinha xs with
      | none => none
      | some (linha, rest) =>
          match decTabelaFuel fuel rest with
          | none => none
          | some linhas => some (linha :: linhas)

/-- Parser total da tabela. -/
def decTabela (input : List (TM2ProcuraCodigos.Simbolo CircuitSym)) :
    Option (List (List CircuitSym)) :=
  decTabelaFuel (input.length + 1) input

/-- Uma linha codificada é recuperada sem alterar o sufixo. -/
theorem decLinha_codigoLinha (linha : List CircuitSym)
    (rest : List (TM2ProcuraCodigos.Simbolo CircuitSym)) :
    decLinha (TM2ProcuraCodigos.codigoLinha linha ++ .fimRegistro :: rest) = some (linha, rest) := by
  induction linha with
  | nil => rfl
  | cons c linha ih =>
      simp only [TM2ProcuraCodigos.codigoLinha, List.map_cons, List.cons_append, decLinha]
      rw [show List.map TM2ProcuraCodigos.Simbolo.dado linha =
        TM2ProcuraCodigos.codigoLinha linha from rfl, ih]

/-- O número de registros não excede o tamanho físico da tabela. -/
theorem length_le_codigoTabela (linhas : List (List CircuitSym)) :
    linhas.length ≤ (TM2ProcuraCodigos.codigoTabela linhas).length := by
  induction linhas with
  | nil => rfl
  | cons linha linhas ih =>
      have h := Nat.add_le_add_left ih ((TM2ProcuraCodigos.codigoLinha linha).length + 1)
      simpa [TM2ProcuraCodigos.codigoTabela, List.flatMap_cons, List.length_append,
        List.length_cons, List.length_nil, Nat.add_assoc, Nat.add_comm, Nat.add_left_comm] using h

/-- Round-trip da tabela com combustível suficiente. -/
theorem decTabelaFuel_codigoTabela (linhas : List (List CircuitSym)) :
    ∀ fuel : ℕ, linhas.length < fuel →
      decTabelaFuel fuel (TM2ProcuraCodigos.codigoTabela linhas) = some linhas := by
  induction linhas with
  | nil =>
      intro fuel hf
      cases fuel with
      | zero => simp at hf
      | succ fuel => rfl
  | cons linha linhas ih =>
      intro fuel hf
      cases fuel with
      | zero => simp at hf
      | succ fuel =>
          have hfu : linhas.length < fuel := by simp at hf; omega
          simp only [TM2ProcuraCodigos.codigoTabela] at ih
          cases linha <;>
            simp [TM2ProcuraCodigos.codigoTabela, decTabelaFuel, decLinha_codigoLinha,
              ih fuel hfu, List.append_assoc]

/-- A tabela codificada recupera todas as linhas. -/
theorem decTabela_codigoTabela (linhas : List (List CircuitSym)) :
    decTabela (TM2ProcuraCodigos.codigoTabela linhas) = some linhas := by
  unfold decTabela
  apply decTabelaFuel_codigoTabela
  have h := length_le_codigoTabela linhas
  omega

/-- A codificação genérica de tabela é injetiva. -/
theorem codigoTabela_injective :
    Function.Injective (@TM2ProcuraCodigos.codigoTabela CircuitSym) := by
  intro a b h
  have hd := congrArg decTabela h
  simpa only [decTabela_codigoTabela, Option.some.injEq] using hd

/-- Cada bloco de instrução é determinado pelo parser físico já provado. -/
theorem encodeInstrucao_injective {n : ℕ} : Function.Injective (@encodeInstrucao n) := by
  intro a b h
  have hd := congrArg
    (fun xs : List CircuitSym => LeitorPosfixNaFita.decodeInstrucaoSimbolo (n := n) xs) h
  have ha := LeitorPosfixNaFita.decodeInstrucaoSimbolo_encode (n := n) a []
  have hb := LeitorPosfixNaFita.decodeInstrucaoSimbolo_encode (n := n) b []
  simp only [List.append_nil] at ha hb
  rw [ha, hb] at hd
  exact congrArg Prod.fst (Option.some.inj hd)

/-- A lista de instruções é determinada pela lista de seus blocos. -/
theorem mapEncodeInstrucao_injective {n : ℕ} :
    Function.Injective (fun p : List (Instrucao n) => p.map encodeInstrucao) := by
  intro p q h
  induction p generalizing q with
  | nil => cases q <;> simp_all
  | cons a p ih =>
      cases q with
      | nil => simp at h
      | cons b q =>
          simp only [List.map_cons, List.cons.injEq] at h
          have hab := encodeInstrucao_injective h.1
          subst b
          simp only [List.cons.injEq, true_and]
          exact ih h.2

/-- Travessia como tabela de instruções, um registro por instrução. -/
def encodePosfixTabela {n : ℕ} (p : List (Instrucao n)) :
    List (TM2ProcuraCodigos.Simbolo CircuitSym) :=
  TM2ProcuraCodigos.codigoTabela (p.map encodeInstrucao)

/-- O codec de travessia em tabela é injetivo. -/
theorem encodePosfixTabela_injective {n : ℕ} : Function.Injective (@encodePosfixTabela n) := by
  intro p q h
  apply mapEncodeInstrucao_injective
  exact codigoTabela_injective h

/-- Codec de entrada de um DAG pela tabela de sua travessia pós-fixada. -/
def encodeDagTabela {n : ℕ} (d : Dag n) : List (TM2ProcuraCodigos.Simbolo CircuitSym) :=
  encodePosfixTabela (posfix d)

/-- A entrada de DAG por tabela pós-fixada é injetiva. -/
theorem encodeDagTabela_injective {n : ℕ} : Function.Injective (@encodeDagTabela n) := by
  intro a b h
  exact posfix_injective (encodePosfixTabela_injective h)

end TGLExt.PosfixTabelaNaFita


namespace TGLExt.CabecaTabelaInstrucoes

open StateTransition
open CLRS.Chapter34
open CLRS.Chapter34.Turing.PolyBuilder
open TGLExt.ODAGDaEliminacao
open TGLExt.PostfixDAGNaFita
open TGLExt.EstadoPosfixNaFita

/-- A mesma máquina do extrator, mas começa lendo a tabela e não acrescenta terminador. -/
noncomputable def programaCabeca : Program (TM2ProcuraCodigos.Simbolo CircuitSym)
    (TM2ProcuraCodigos.Simbolo CircuitSym) :=
  { ExtraiRegistroPilha.programa false with
    main := .le
    op := fun r =>
      match r with
      | .default => .pushOutput (.dado .constFalseMark) .descarta
      | _ => (ExtraiRegistroPilha.programa false).op r }

noncomputable def cfg (rotulo : ExtraiRegistroPilha.Rotulo)
    (entrada : List (TM2ProcuraCodigos.Simbolo CircuitSym))
    (trabalho : List (TM2ProcuraCodigos.Simbolo CircuitSym) := [])
    (saida : List (TM2ProcuraCodigos.Simbolo CircuitSym) := [])
    (buffer : Option (TM2ProcuraCodigos.Simbolo CircuitSym) := none) : BuilderCfg programaCabeca :=
  { initialCfg programaCabeca entrada with
    label := some rotulo
    buffer₁ := buffer
    work₁ := trabalho
    output := saida }

private theorem leLocal_eval (L U trabalho saida : List (TM2ProcuraCodigos.Simbolo CircuitSym))
    (buffer : Option (TM2ProcuraCodigos.Simbolo CircuitSym))
    (hsem : ∀ s ∈ L, s ≠ .fimRegistro ∧ s ≠ .separador) :
    (flip Option.bind (step programaCabeca))^[2 * L.length + 1]
      (some (cfg .le (L ++ .fimRegistro :: U) trabalho saida buffer)) =
    some (cfg .emite U (L.reverse ++ trabalho) saida (some .fimRegistro)) := by
  induction L generalizing trabalho buffer with
  | nil => rfl
  | cons a L ih =>
      have ha := hsem a (by simp)
      have htail : ∀ s ∈ L, s ≠ .fimRegistro ∧ s ≠ .separador :=
        fun s hs => hsem s (List.mem_cons_of_mem _ hs)
      rw [show 2 * (a :: L).length + 1 = (2 * L.length + 1) + 1 + 1 by simp; omega,
        Function.iterate_succ_apply, Function.iterate_succ_apply]
      have hstep : (flip Option.bind (step programaCabeca))
          ((flip Option.bind (step programaCabeca))
            (some (cfg .le ((a :: L) ++ .fimRegistro :: U) trabalho saida buffer))) =
        some (cfg .le (L ++ .fimRegistro :: U) (a :: trabalho) saida (some a)) := by
        simp [step, stepOp, cfg, programaCabeca, ExtraiRegistroPilha.programa,
          initialCfg, flip, Option.bind, ha.1, ha.2]
      rw [hstep]
      simpa [List.reverse_cons, List.append_assoc] using ih (a :: trabalho) (some a) htail

private theorem emiteLocal_eval (U trabalho saida : List (TM2ProcuraCodigos.Simbolo CircuitSym))
    (buffer : Option (TM2ProcuraCodigos.Simbolo CircuitSym)) :
    (flip Option.bind (step programaCabeca))^[2 * trabalho.length + 1]
      (some (cfg .emite U trabalho saida buffer)) =
    some (cfg .descarta U [] (trabalho.reverse ++ saida)) := by
  induction trabalho generalizing saida buffer with
  | nil => rfl
  | cons a trabalho ih =>
      rw [show 2 * (a :: trabalho).length + 1 = (2 * trabalho.length + 1) + 1 + 1 by simp; omega,
        Function.iterate_succ_apply, Function.iterate_succ_apply]
      change (flip Option.bind (step programaCabeca))^[2 * trabalho.length + 1]
        (some (cfg .emite U trabalho (a :: saida) (some a))) = _
      simpa [List.reverse_cons, List.append_assoc] using ih (a :: saida) (some a)

private theorem descartaLocal_eval (U saida : List (TM2ProcuraCodigos.Simbolo CircuitSym))
    (buffer : Option (TM2ProcuraCodigos.Simbolo CircuitSym)) :
    (flip Option.bind (step programaCabeca))^[U.length + 1]
      (some (cfg .descarta U [] saida buffer)) = some (cfg .fim [] [] saida) := by
  induction U generalizing buffer with
  | nil => rfl
  | cons a U ih =>
      rw [show (a :: U).length + 1 = (U.length + 1) + 1 by simp, Function.iterate_succ_apply]
      exact ih (some a)

private theorem fimLocal_eval (saida : List (TM2ProcuraCodigos.Simbolo CircuitSym)) :
    (flip Option.bind (step programaCabeca))^[1] (some (cfg .fim [] [] saida)) =
      some (haltCfg programaCabeca saida) := by rfl

private theorem presente_eval (L U : List (TM2ProcuraCodigos.Simbolo CircuitSym))
    (buffer : Option (TM2ProcuraCodigos.Simbolo CircuitSym))
    (hsem : ∀ s ∈ L, s ≠ .fimRegistro ∧ s ≠ .separador) :
    (flip Option.bind (step programaCabeca))^[4 * L.length + U.length + 4]
      (some (cfg .le (L ++ .fimRegistro:: U) [] [] buffer)) =
    some (haltCfg programaCabeca L) := by
  have h1 := leLocal_eval L U [] [] buffer hsem
  have h2 := emiteLocal_eval U L.reverse [] (some .fimRegistro)
  have hD := descartaLocal_eval U L.reverse.reverse none
  have hF := fimLocal_eval L.reverse.reverse
  simp only [List.append_nil, List.reverse_reverse] at h1 h2 hD hF
  have h12 := ExtraiRegistroPilha.comporExtrai
    (flip Option.bind (step programaCabeca)) h1 h2
  have h12D := ExtraiRegistroPilha.comporExtrai
    (flip Option.bind (step programaCabeca)) h12 hD
  have hAll := ExtraiRegistroPilha.comporExtrai
    (flip Option.bind (step programaCabeca)) h12D hF
  have htempo : 1 + (U.length + 1 + (2 * L.reverse.length + 1 + (2 * L.length + 1))) =
      4 * L.length + U.length + 4 := by simp; omega
  rw [← htempo]
  exact hAll

private theorem default_eval (U : List (TM2ProcuraCodigos.Simbolo CircuitSym))
    (buffer : Option (TM2ProcuraCodigos.Simbolo CircuitSym)) :
    (flip Option.bind (step programaCabeca))^[U.length + 4]
      (some (cfg .le (.separador :: U) [] [] buffer)) =
    some (haltCfg programaCabeca [.dado .constFalseMark]) := by
  have h0 : (flip Option.bind (step programaCabeca))^[1]
      (some (cfg .le (.separador :: U) [] [] buffer)) =
    some (cfg .default U [] [] (some .separador)) := by
    simp [programaCabeca, step, stepOp, cfg, ExtraiRegistroPilha.programa,
      initialCfg, flip, Option.bind]
  have h1 : (flip Option.bind (step programaCabeca))^[1]
      (some (cfg .default U [] [] (some .separador))) =
    some (cfg .descarta U [] [.dado .constFalseMark] (some .separador)) := by rfl
  have hD : (flip Option.bind (step programaCabeca))^[U.length + 1]
      (some (cfg .descarta U [] [.dado .constFalseMark] (some .separador))) =
    some (cfg .fim [] [] [.dado .constFalseMark]) := by
    exact descartaLocal_eval U [.dado .constFalseMark] (some .separador)
  have hF : (flip Option.bind (step programaCabeca))^[1]
      (some (cfg .fim [] [] [.dado .constFalseMark])) =
    some (haltCfg programaCabeca [.dado .constFalseMark]) := by rfl
  have h01 := ExtraiRegistroPilha.comporExtrai
    (flip Option.bind (step programaCabeca)) h0 h1
  have h01D := ExtraiRegistroPilha.comporExtrai
    (flip Option.bind (step programaCabeca)) h01 hD
  have hAll := ExtraiRegistroPilha.comporExtrai
    (flip Option.bind (step programaCabeca)) h01D hF
  have htempo : 1 + (U.length + 1 + (1 + 1)) = U.length + 4 := by omega
  rw [← htempo]
  exact hAll

/-- Cabeça total da tabela, já no alfabeto externo, com um bloco de preenchimento no vazio. -/
def linhaCabeca (linhas : List (List CircuitSym)) : List (TM2ProcuraCodigos.Simbolo CircuitSym) :=
  TM2ProcuraCodigos.codigoLinha (linhas.headD [.constFalseMark])

/-- Custo exato da leitura da cabeça. -/
def passosCabeca (linhas : List (List CircuitSym))
    (R : List (TM2ProcuraCodigos.Simbolo CircuitSym)) : ℕ :=
  let T := R
  match linhas with
  | [] => T.length + 4
  | linha :: rest =>
      let U := TM2ProcuraCodigos.codigoTabela rest ++ .separador :: T
      4 * linha.length + U.length + 4

/-- Execução da cabeça sobre a tabela e o estado. -/
def cabeca_run (linhas : List (List CircuitSym))
    (R : List (TM2ProcuraCodigos.Simbolo CircuitSym)) :
    EvalsToInTime (step programaCabeca)
      (initialCfg programaCabeca (TM2ProcuraCodigos.codigoTabela linhas ++ .separador :: R))
      (some (haltCfg programaCabeca (linhaCabeca linhas))) (passosCabeca linhas R) := by
  let T := R
  cases linhas with
  | nil =>
      have h := default_eval T none
      have hEntrada : TM2ProcuraCodigos.codigoTabela [] ++ .separador :: T = .separador :: T := by
        simp [TM2ProcuraCodigos.codigoTabela]
      have hSaida : linhaCabeca [] = [.dado .constFalseMark] := by rfl
      rw [hEntrada, hSaida]
      refine ⟨⟨_, ?_⟩, le_rfl⟩
      exact h
  | cons linha rest =>
      let U := TM2ProcuraCodigos.codigoTabela rest ++ .separador :: T
      have h := presente_eval (TM2ProcuraCodigos.codigoLinha linha) U none
        (ExtraiRegistroPilha.dadosLinha linha)
      have hEntrada : TM2ProcuraCodigos.codigoTabela (linha :: rest) ++ .separador :: T =
          TM2ProcuraCodigos.codigoLinha linha ++ .fimRegistro :: U := by
        simp [TM2ProcuraCodigos.codigoTabela, U, List.append_assoc]
      have hSaida : linhaCabeca (linha :: rest) = TM2ProcuraCodigos.codigoLinha linha := by rfl
      rw [hEntrada, hSaida]
      have hCfg : initialCfg programaCabeca
          (TM2ProcuraCodigos.codigoLinha linha ++ .fimRegistro :: U) =
        cfg .le (TM2ProcuraCodigos.codigoLinha linha ++ .fimRegistro:: U) [] [] none := by rfl
      rw [hCfg]
      refine ⟨⟨_, ?_⟩, le_rfl⟩
      simpa only [TM2ProcuraCodigos.codigoLinha, List.length_map, Option.bind_eq_bind] using h

/-- A leitura da cabeça é polinomial. -/
noncomputable def cabeca_computaEmTempoPolinomial (n : ℕ) :
    Turing.TM2ComputableInPolyTime
      (fun p : List (List CircuitSym) × List (No n) =>
        TM2ProcuraCodigos.codigoTabela p.1 ++ .separador ::
          TM2ProcuraCodigos.codigoTabela (p.2.map TM2ProcuraNo.encodeNo))
      id (fun p => linhaCabeca p.1) := by
  let tempo : Polynomial ℕ := 4 * Polynomial.X + 8
  refine
    { tm := compile programaCabeca
      inputAlphabet := Equiv.refl _
      outputAlphabet := Equiv.refl _
      time := tempo
      outputsFun := ?_ }
  intro p
  rcases p with ⟨linhas, t⟩
  have h := compile_evalsToInTime programaCabeca (cabeca_run linhas (TM2ProcuraCodigos.codigoTabela (t.map TM2ProcuraNo.encodeNo)))
  simp only [compile, Equiv.refl]
  simp only [List.map_id]
  have hcompiled : Turing.TM2OutputsInTime (compile programaCabeca)
      (TM2ProcuraCodigos.codigoTabela linhas ++ .separador ::
        TM2ProcuraCodigos.codigoTabela (t.map TM2ProcuraNo.encodeNo))
      (some (linhaCabeca linhas)) (passosCabeca linhas (TM2ProcuraCodigos.codigoTabela (t.map TM2ProcuraNo.encodeNo))) := by
    unfold Turing.TM2OutputsInTime
    simp only [Option.map_some]
    rw [← encodeCfg_initialCfg, ← encodeCfg_haltCfg]
    exact h
  refine ⟨hcompiled.toEvalsTo, hcompiled.steps_le_m.trans ?_⟩
  have hbound : passosCabeca linhas (TM2ProcuraCodigos.codigoTabela (t.map TM2ProcuraNo.encodeNo)) ≤ 4 *
      (TM2ProcuraCodigos.codigoTabela linhas ++ .separador ::
        TM2ProcuraCodigos.codigoTabela (t.map TM2ProcuraNo.encodeNo)).length + 8 := by
    cases linhas <;>
      simp [passosCabeca, TM2ProcuraCodigos.codigoTabela, TM2ProcuraCodigos.codigoLinha,
        List.length_map, List.append_assoc] <;> omega
  simpa [tempo, Polynomial.eval_add, Polynomial.eval_mul, Polynomial.eval_X] using hbound

end TGLExt.CabecaTabelaInstrucoes


namespace TGLExt.RemoveCabecaTabela

open StateTransition
open CLRS.Chapter34
open CLRS.Chapter34.Turing.PolyBuilder
open TGLExt.ODAGDaEliminacao

/-- Custo da retirada genérica da cabeça de uma tabela. -/
def passosRemoveCabeca (linhas : List (List CircuitSym))
    (R : List (TM2ProcuraCodigos.Simbolo CircuitSym)) : ℕ :=
  let T := R
  match linhas with
  | [] => 3 * T.length + 5
  | linha :: rest =>
      let R := TM2ProcuraCodigos.codigoTabela rest ++ .separador :: T
      (TM2ProcuraCodigos.codigoLinha linha).length + 3 * R.length + 4

/-- Retirada genérica da primeira linha, com tabela vazia inerte. -/
def removeCabeca_run (linhas : List (List CircuitSym))
    (S : List (TM2ProcuraCodigos.Simbolo CircuitSym)) :
    EvalsToInTime (step RemovePrimeiroID.programa)
      (initialCfg RemovePrimeiroID.programa (TM2ProcuraCodigos.codigoTabela linhas ++ .separador :: S))
      (some (haltCfg RemovePrimeiroID.programa
        (TM2ProcuraCodigos.codigoTabela linhas.tail ++ .separador :: S)))
      (passosRemoveCabeca linhas S) := by
  let T := S
  cases linhas with
  | nil =>
      have h0 : (flip Option.bind (step RemovePrimeiroID.programa))^[1]
          (some (RemovePrimeiroID.cfg .pula (.separador :: T) [] [] none)) =
        some (RemovePrimeiroID.cfg (.carrega true) T [] [] (some .separador)) := by
        simp [RemovePrimeiroID.programa, RemovePrimeiroID.cfg, step, stepOp,
          initialCfg, flip, Option.bind]
      have h1 := RemovePrimeiroID.carrega_eval true T [] [] (some .separador)
      have h2 := RemovePrimeiroID.emite_eval true T.reverse [] none
      have hM : (flip Option.bind (step RemovePrimeiroID.programa))^[1]
          (some (RemovePrimeiroID.cfg .marca [] [] T.reverse.reverse)) =
        some (RemovePrimeiroID.cfg .fim [] [] (.separador :: T.reverse.reverse)) := by rfl
      have hF := RemovePrimeiroID.fim_eval (.separador :: T.reverse.reverse)
      simp only [List.append_nil, List.reverse_reverse, if_true] at h1 h2 hM hF
      have h01 := RemovePrimeiroID.comporRemove
        (flip Option.bind (step RemovePrimeiroID.programa)) h0 h1
      have h012 := RemovePrimeiroID.comporRemove
        (flip Option.bind (step RemovePrimeiroID.programa)) h01 h2
      have h012M := RemovePrimeiroID.comporRemove
        (flip Option.bind (step RemovePrimeiroID.programa)) h012 hM
      have hAll := RemovePrimeiroID.comporRemove
        (flip Option.bind (step RemovePrimeiroID.programa)) h012M hF
      have hEntrada : TM2ProcuraCodigos.codigoTabela [] ++ .separador :: T = .separador :: T := by
        simp [TM2ProcuraCodigos.codigoTabela]
      rw [hEntrada]
      have htempo : 1 + (1 + (2 * T.reverse.length + 1 + (T.length + 1 + 1))) =
          passosRemoveCabeca [] S := by
        simp [passosRemoveCabeca, T]
        omega
      rw [← htempo]
      have hCfg : initialCfg RemovePrimeiroID.programa (.separador :: T) =
          RemovePrimeiroID.cfg .pula (.separador :: T) [] [] none := by rfl
      rw [hCfg]
      refine ⟨⟨_, ?_⟩, le_rfl⟩
      exact hAll
  | cons linha rest =>
      let L := TM2ProcuraCodigos.codigoLinha linha
      let R := TM2ProcuraCodigos.codigoTabela rest ++ .separador :: T
      have h0 := RemovePrimeiroID.pula_eval L R [] [] none
        (by simp [L, TM2ProcuraCodigos.codigoLinha])
      have h1 := RemovePrimeiroID.carrega_eval false R [] [] (some .fimRegistro)
      have h2 := RemovePrimeiroID.emite_eval false R.reverse [] none
      have hF := RemovePrimeiroID.fim_eval R.reverse.reverse
      simp only [List.append_nil, List.reverse_reverse, if_false] at h1 h2 hF
      have h01 := RemovePrimeiroID.comporRemove
        (flip Option.bind (step RemovePrimeiroID.programa)) h0 h1
      have h012 := RemovePrimeiroID.comporRemove
        (flip Option.bind (step RemovePrimeiroID.programa)) h01 h2
      have hAll := RemovePrimeiroID.comporRemove
        (flip Option.bind (step RemovePrimeiroID.programa)) h012 hF
      have hEntrada : TM2ProcuraCodigos.codigoTabela (linha :: rest) ++ .separador :: T =
          L ++ .fimRegistro :: R := by
        simp [TM2ProcuraCodigos.codigoTabela, L, R, List.append_assoc]
      have hSaida : TM2ProcuraCodigos.codigoTabela (linha :: rest).tail ++ .separador :: T = R := by rfl
      rw [hEntrada, hSaida]
      have htempo : 1 + (2 * R.reverse.length + 1 + (R.length + 1 + (L.length + 1))) =
          passosRemoveCabeca (linha :: rest) S := by
        change 1 + (2 * R.reverse.length + 1 + (R.length + 1 + (L.length + 1))) =
          L.length + 3 * R.length + 4
        simp only [List.length_reverse]
        omega
      rw [← htempo]
      have hCfg : initialCfg RemovePrimeiroID.programa (L ++ .fimRegistro :: R) =
          RemovePrimeiroID.cfg .pula (L ++ .fimRegistro :: R) [] [] none := by rfl
      rw [hCfg]
      refine ⟨⟨_, ?_⟩, le_rfl⟩
      simpa only [Option.bind_eq_bind] using hAll

/-- A retirada da cabeça da tabela é polinomial. -/
noncomputable def removeCabeca_computaEmTempoPolinomial (n : ℕ) :
    Turing.TM2ComputableInPolyTime
      (fun p : List (List CircuitSym) × List (No n) =>
        TM2ProcuraCodigos.codigoTabela p.1 ++ .separador ::
          TM2ProcuraCodigos.codigoTabela (p.2.map TM2ProcuraNo.encodeNo)) id
      (fun p => TM2ProcuraCodigos.codigoTabela p.1.tail ++ .separador ::
        TM2ProcuraCodigos.codigoTabela (p.2.map TM2ProcuraNo.encodeNo)) := by
  let tempo : Polynomial ℕ := 4 * Polynomial.X + 6
  refine
    { tm := compile RemovePrimeiroID.programa
      inputAlphabet := Equiv.refl _
      outputAlphabet := Equiv.refl _
      time := tempo
      outputsFun := ?_ }
  intro p
  rcases p with ⟨linhas, t⟩
  have h := compile_evalsToInTime RemovePrimeiroID.programa (removeCabeca_run linhas (TM2ProcuraCodigos.codigoTabela (t.map TM2ProcuraNo.encodeNo)))
  simp only [compile, Equiv.refl]
  simp only [List.map_id]
  have hcompiled : Turing.TM2OutputsInTime (compile RemovePrimeiroID.programa)
      (TM2ProcuraCodigos.codigoTabela linhas ++ .separador ::
        TM2ProcuraCodigos.codigoTabela (t.map TM2ProcuraNo.encodeNo))
      (some (TM2ProcuraCodigos.codigoTabela linhas.tail ++ .separador ::
        TM2ProcuraCodigos.codigoTabela (t.map TM2ProcuraNo.encodeNo)))
      (passosRemoveCabeca linhas (TM2ProcuraCodigos.codigoTabela (t.map TM2ProcuraNo.encodeNo))) := by
    unfold Turing.TM2OutputsInTime
    simp only [Option.map_some]
    rw [← encodeCfg_initialCfg, ← encodeCfg_haltCfg]
    exact h
  refine ⟨hcompiled.toEvalsTo, hcompiled.steps_le_m.trans ?_⟩
  have hbound : passosRemoveCabeca linhas (TM2ProcuraCodigos.codigoTabela (t.map TM2ProcuraNo.encodeNo)) ≤ 4 *
      (TM2ProcuraCodigos.codigoTabela linhas ++ .separador ::
        TM2ProcuraCodigos.codigoTabela (t.map TM2ProcuraNo.encodeNo)).length + 6 := by
    cases linhas <;>
      simp [passosRemoveCabeca, TM2ProcuraCodigos.codigoTabela,
        TM2ProcuraCodigos.codigoLinha, List.length_map, List.append_assoc] <;> omega
  simpa [tempo, Polynomial.eval_add, Polynomial.eval_mul, Polynomial.eval_X] using hbound

end TGLExt.RemoveCabecaTabela


namespace TGLExt.PrefixoTabelaInstrucoes

open StateTransition
open CLRS.Chapter34
open CLRS.Chapter34.Turing.PolyBuilder
open TGLExt.ODAGDaEliminacao
open TGLExt.EstadoPosfixNaFita

/-- Preservação de qualquer tabela antes de um sufixo. -/
def preservaTabela_run (linhas : List (List CircuitSym))
    (R : List (TM2ProcuraCodigos.Simbolo CircuitSym)) :
    EvalsToInTime (step FolhaPosfixNaFita.programaPreserva)
      (initialCfg FolhaPosfixNaFita.programaPreserva
        (TM2ProcuraCodigos.codigoTabela linhas ++ .separador :: R))
      (some (haltCfg FolhaPosfixNaFita.programaPreserva
        (TM2ProcuraCodigos.codigoTabela linhas ++ [.separador])))
      (4 * (TM2ProcuraCodigos.codigoTabela linhas).length + R.length + 5) := by
  let P := TM2ProcuraCodigos.codigoTabela linhas
  have h1 := FolhaPosfixNaFita.lePreserva_eval P R [] [] none
    (AtualizaEstadoPosfix.codigo_semSeparador linhas)
  have h2 := FolhaPosfixNaFita.umaEtapaFolha _
    (FolhaPosfixNaFita.marcaPreserva_eval R P.reverse [] (some .separador))
  have hD := FolhaPosfixNaFita.descartaPreserva_eval R P.reverse [.separador] (some .separador)
  have h3 := FolhaPosfixNaFita.emitePreserva_eval [] P.reverse [.separador] none
  have h4 := FolhaPosfixNaFita.umaEtapaFolha _
    (FolhaPosfixNaFita.fimPreserva_eval (P.reverse.reverse ++ [.separador]))
  simp only [List.append_nil, List.reverse_reverse] at h1 h3 h4
  have h12 := FolhaPosfixNaFita.comporFolha
    (flip Option.bind (step FolhaPosfixNaFita.programaPreserva)) h1 h2
  have h123 := FolhaPosfixNaFita.comporFolha
    (flip Option.bind (step FolhaPosfixNaFita.programaPreserva)) h12 hD
  have h1234 := FolhaPosfixNaFita.comporFolha
    (flip Option.bind (step FolhaPosfixNaFita.programaPreserva)) h123 h3
  have hAll := FolhaPosfixNaFita.comporFolha
    (flip Option.bind (step FolhaPosfixNaFita.programaPreserva)) h1234 h4
  have htempo : 1 + (2 * P.reverse.length + 1 + (R.length + 1 + (1 + (2 * P.length + 1)))) =
      4 * P.length + R.length + 5 := by simp; omega
  rw [← htempo]
  refine ⟨⟨_, ?_⟩, le_rfl⟩
  simpa [P, FolhaPosfixNaFita.cfgPreserva, initialCfg, FolhaPosfixNaFita.programaPreserva] using hAll

/-- Preservação polinomial de tabela arbitrária. -/
noncomputable def preservaTabela_computaEmTempoPolinomial (n : ℕ) :
    Turing.TM2ComputableInPolyTime
      (fun p : List (List CircuitSym) × List (No n) =>
        TM2ProcuraCodigos.codigoTabela p.1 ++ .separador ::
          TM2ProcuraCodigos.codigoTabela (p.2.map TM2ProcuraNo.encodeNo)) id
      (fun p => TM2ProcuraCodigos.codigoTabela p.1 ++ [.separador]) := by
  let tempo : Polynomial ℕ := 4 * Polynomial.X + 4
  refine
    { tm := compile FolhaPosfixNaFita.programaPreserva
      inputAlphabet := Equiv.refl _
      outputAlphabet := Equiv.refl _
      time := tempo
      outputsFun := ?_ }
  intro p
  rcases p with ⟨linhas, t⟩
  have h := compile_evalsToInTime FolhaPosfixNaFita.programaPreserva
    (preservaTabela_run linhas (TM2ProcuraCodigos.codigoTabela (t.map TM2ProcuraNo.encodeNo)))
  simp only [compile, Equiv.refl]
  simp only [List.map_id]
  have hcompiled : Turing.TM2OutputsInTime (compile FolhaPosfixNaFita.programaPreserva)
      (TM2ProcuraCodigos.codigoTabela linhas ++ .separador ::
        TM2ProcuraCodigos.codigoTabela (t.map TM2ProcuraNo.encodeNo))
      (some (TM2ProcuraCodigos.codigoTabela linhas ++ [.separador]))
      (4 * (TM2ProcuraCodigos.codigoTabela linhas).length +
        (TM2ProcuraCodigos.codigoTabela (t.map TM2ProcuraNo.encodeNo)).length + 5) := by
    unfold Turing.TM2OutputsInTime
    simp only [Option.map_some]
    rw [← encodeCfg_initialCfg, ← encodeCfg_haltCfg]
    exact h
  refine ⟨hcompiled.toEvalsTo, hcompiled.steps_le_m.trans ?_⟩
  simp [tempo, Polynomial.eval_add, Polynomial.eval_mul, Polynomial.eval_X]
  omega

/-- Remoção de qualquer tabela antes de um sufixo. -/
def removeTabela_run (linhas : List (List CircuitSym))
    (R : List (TM2ProcuraCodigos.Simbolo CircuitSym)) :
    EvalsToInTime (step FolhaPosfixNaFita.programaRemove)
      (initialCfg FolhaPosfixNaFita.programaRemove
        (TM2ProcuraCodigos.codigoTabela linhas ++ .separador :: R))
      (some (haltCfg FolhaPosfixNaFita.programaRemove R))
      ((TM2ProcuraCodigos.codigoTabela linhas).length + 3 * R.length + 4) := by
  exact RamoInertePosfix.removeBloco_run (TM2ProcuraCodigos.codigoTabela linhas) R
    (AtualizaEstadoPosfix.codigo_semSeparador linhas)

/-- Remoção polinomial de tabela arbitrária. -/
noncomputable def removeTabela_computaEmTempoPolinomial (n : ℕ) :
    Turing.TM2ComputableInPolyTime
      (fun p : List (List CircuitSym) × List (No n) =>
        TM2ProcuraCodigos.codigoTabela p.1 ++ .separador ::
          TM2ProcuraCodigos.codigoTabela (p.2.map TM2ProcuraNo.encodeNo)) id
      (fun p => TM2ProcuraCodigos.codigoTabela (p.2.map TM2ProcuraNo.encodeNo)) := by
  let tempo : Polynomial ℕ := 3 * Polynomial.X + 4
  refine
    { tm := compile FolhaPosfixNaFita.programaRemove
      inputAlphabet := Equiv.refl _
      outputAlphabet := Equiv.refl _
      time := tempo
      outputsFun := ?_ }
  intro p
  rcases p with ⟨linhas, t⟩
  have h := compile_evalsToInTime FolhaPosfixNaFita.programaRemove
    (removeTabela_run linhas (TM2ProcuraCodigos.codigoTabela (t.map TM2ProcuraNo.encodeNo)))
  simp only [compile, Equiv.refl]
  simp only [List.map_id]
  have hcompiled : Turing.TM2OutputsInTime (compile FolhaPosfixNaFita.programaRemove)
      (TM2ProcuraCodigos.codigoTabela linhas ++ .separador ::
        TM2ProcuraCodigos.codigoTabela (t.map TM2ProcuraNo.encodeNo))
      (some (TM2ProcuraCodigos.codigoTabela (t.map TM2ProcuraNo.encodeNo)))
      ((TM2ProcuraCodigos.codigoTabela linhas).length +
        3 * (TM2ProcuraCodigos.codigoTabela (t.map TM2ProcuraNo.encodeNo)).length + 4) := by
    unfold Turing.TM2OutputsInTime
    simp only [Option.map_some]
    rw [← encodeCfg_initialCfg, ← encodeCfg_haltCfg]
    exact h
  refine ⟨hcompiled.toEvalsTo, hcompiled.steps_le_m.trans ?_⟩
  simp [tempo, Polynomial.eval_add, Polynomial.eval_mul, Polynomial.eval_X]
  omega

end TGLExt.PrefixoTabelaInstrucoes


namespace TGLExt.RodadaPosfixNaFita

open StateTransition
open CLRS.Chapter34
open CLRS.Chapter34.Turing.PolyBuilder
open TGLExt.ODAGDaEliminacao
open TGLExt.PostfixDAGNaFita
open TGLExt.EstadoPosfixNaFita

/-- Estado físico de uma volta: programa restante, separador e estado de pilha/tabela. -/
def codigoRodada {n : ℕ} (p : List (Instrucao n)) (s : List ℕ × List (No n)) :
    List (TM2ProcuraCodigos.Simbolo CircuitSym) :=
  PosfixTabelaNaFita.encodePosfixTabela p ++ .separador :: codigoEstado s.1 s.2

/-- Instrução total da cabeça; a vazia recebe falso de preenchimento. -/
def instrucaoCabeca {n : ℕ} (p : List (Instrucao n)) : Instrucao n := p.headD .falso

/-- A cabeça da tabela de instruções é o bloco esperado por entradaInstrucao. -/
theorem linhaCabeca_map_encode {n : ℕ} (p : List (Instrucao n)) :
    CabecaTabelaInstrucoes.linhaCabeca (p.map encodeInstrucao) =
      TM2ProcuraCodigos.codigoLinha (encodeInstrucao (instrucaoCabeca p)) := by
  cases p <;> rfl

/-- Primeiro símbolo físico da volta: separador no vazio, dado no caso presente. -/
def primeiroRodada {n : ℕ} (p : List (Instrucao n)) : TM2ProcuraCodigos.Simbolo CircuitSym :=
  match p with
  | [] => .separador
  | ins :: _ => .dado (GuardaPrimeiroSimbolo.primeiroCircuito ins)

/-- Restante da fita depois do primeiro símbolo da volta. -/
def restoRodada {n : ℕ} (p : List (Instrucao n)) (s : List ℕ × List (No n)) :
    List (TM2ProcuraCodigos.Simbolo CircuitSym) :=
  match p with
  | [] => codigoEstado s.1 s.2
  | ins :: rest =>
      (GuardaPrimeiroSimbolo.restoCircuito ins).map TM2ProcuraCodigos.Simbolo.dado ++
        (.fimRegistro :: (PosfixTabelaNaFita.encodePosfixTabela rest ++
          .separador :: codigoEstado s.1 s.2))

/-- Decomposição exata da volta em primeiro símbolo e restante. -/
theorem codigoRodada_eq_primeiro {n : ℕ} (p : List (Instrucao n)) (s : List ℕ × List (No n)) :
    codigoRodada p s = primeiroRodada p :: restoRodada p s := by
  cases p with
  | nil => rfl
  | cons ins rest =>
      have henc : encodeInstrucao ins = GuardaPrimeiroSimbolo.primeiroCircuito ins ::
          GuardaPrimeiroSimbolo.restoCircuito ins := by
        cases ins with
        | letra l => rcases l with ⟨v, pos⟩; cases pos <;> rfl
        | _ => rfl
      simp [codigoRodada, primeiroRodada, restoRodada,
        PosfixTabelaNaFita.encodePosfixTabela, TM2ProcuraCodigos.codigoTabela,
        TM2ProcuraCodigos.codigoLinha, henc, List.map_cons, List.map_append, List.append_assoc]

/-- Verdadeiro somente no separador que marca o programa vazio. -/
def simboloVazio : TM2ProcuraCodigos.Simbolo CircuitSym → Bool
  | .separador => true
  | _ => false

/-- Guarda de parada da volta. -/
def programaVazio {n : ℕ} (p : List (Instrucao n)) : Bool := simboloVazio (primeiroRodada p)

/-- A guarda é verdadeira exatamente para a lista vazia. -/
theorem programaVazio_eq {n : ℕ} (p : List (Instrucao n)) :
    programaVazio p = (if p = [] then true else false) := by
  cases p <;> rfl

/-- A guarda de parada é computada em tempo linear. -/
noncomputable def guardaVazia_computaEmTempoPolinomial (n : ℕ) :
    Turing.TM2ComputableInPolyTime
      (fun p : List (Instrucao n) × (List ℕ × List (No n)) => codigoRodada p.1 (p.2.1, p.2.2))
      Turing.TM2Comp.boolEncoding (fun p => programaVazio p.1) := by
  let tempo : Polynomial ℕ := Polynomial.X + 3
  refine
    { tm := compile (GuardaPrimeiroSimbolo.programa simboloVazio)
      inputAlphabet := Equiv.refl _
      outputAlphabet := Equiv.refl _
      time := tempo
      outputsFun := ?_ }
  intro p
  rcases p with ⟨p, pilha, t⟩
  have h := compile_evalsToInTime (GuardaPrimeiroSimbolo.programa simboloVazio)
    (GuardaPrimeiroSimbolo.guarda_run simboloVazio (primeiroRodada p) (restoRodada p (pilha, t)))
  simp only [compile, Equiv.refl]
  simp only [List.map_id]
  have hcompiled : Turing.TM2OutputsInTime
      (compile (GuardaPrimeiroSimbolo.programa simboloVazio))
      (codigoRodada p (pilha, t)) (some [programaVazio p])
      ((restoRodada p (pilha, t)).length + 4) := by
    unfold Turing.TM2OutputsInTime
    simp only [Option.map_some]
    rw [← encodeCfg_initialCfg, ← encodeCfg_haltCfg]
    rw [codigoRodada_eq_primeiro]
    exact h
  refine ⟨hcompiled.toEvalsTo, hcompiled.steps_le_m.trans ?_⟩
  simp [tempo, codigoRodada_eq_primeiro, Polynomial.eval_add, Polynomial.eval_X]

end TGLExt.RodadaPosfixNaFita


namespace TGLExt.RodadaPosfixNaFita

open StateTransition
open CLRS.Chapter34
open CLRS.Chapter34.Turing.PolyBuilder
open TGLExt.ODAGDaEliminacao
open TGLExt.PostfixDAGNaFita
open TGLExt.EstadoPosfixNaFita

/-- Semântica de uma volta: vazio é inerte; ins::resto executa ins. -/
def passoRodada {n : ℕ} (p : List (Instrucao n)) (s : List ℕ × List (No n)) :
    List (Instrucao n) × (List ℕ × List (No n)) :=
  match p with
  | [] => ([], s)
  | ins :: rest => (rest, executaInstrucao ins s)

/-- Executar o resto depois da volta equivale a executar o programa original. -/
theorem executa_passoRodada {n : ℕ} (p : List (Instrucao n)) (s : List ℕ × List (No n)) :
    let r := passoRodada p s
    executa r.1 r.2 = executa p s := by
  cases p <;> rfl

/-- Cabeça da instrução atual, já como consulta de passo. -/
noncomputable def cabecaRodada_computa (n : ℕ) :
    Turing.TM2ComputableInPolyTime
      (fun p : List (Instrucao n) × (List ℕ × List (No n)) => codigoRodada p.1 p.2) id
      (fun p => TM2ProcuraCodigos.codigoLinha (encodeInstrucao (instrucaoCabeca p.1))) := by
  let tempo : Polynomial ℕ := 4 * Polynomial.X + 8
  refine
    { tm := compile CabecaTabelaInstrucoes.programaCabeca
      inputAlphabet := Equiv.refl _
      outputAlphabet := Equiv.refl _
      time := tempo
      outputsFun := ?_ }
  intro p
  rcases p with ⟨p, s⟩
  have h := compile_evalsToInTime CabecaTabelaInstrucoes.programaCabeca
    (CabecaTabelaInstrucoes.cabeca_run (p.map encodeInstrucao) (codigoEstado s.1 s.2))
  simp only [compile, Equiv.refl]
  simp only [List.map_id]
  have hcompiled : Turing.TM2OutputsInTime (compile CabecaTabelaInstrucoes.programaCabeca)
      (codigoRodada p s)
      (some (TM2ProcuraCodigos.codigoLinha (encodeInstrucao (instrucaoCabeca p))))
      (CabecaTabelaInstrucoes.passosCabeca (p.map encodeInstrucao) (codigoEstado s.1 s.2)) := by
    unfold Turing.TM2OutputsInTime
    simp only [Option.map_some]
    rw [← encodeCfg_initialCfg, ← encodeCfg_haltCfg]
    rw [← linhaCabeca_map_encode]
    exact h
  refine ⟨hcompiled.toEvalsTo, hcompiled.steps_le_m.trans ?_⟩
  have hbound : CabecaTabelaInstrucoes.passosCabeca (p.map encodeInstrucao)
      (codigoEstado s.1 s.2) ≤ 4 * (codigoRodada p s).length + 8 := by
    cases p <;>
      simp [CabecaTabelaInstrucoes.passosCabeca, codigoRodada,
        PosfixTabelaNaFita.encodePosfixTabela, TM2ProcuraCodigos.codigoTabela,
        TM2ProcuraCodigos.codigoLinha, List.length_map, List.append_assoc] <;> omega
  simpa [tempo, Polynomial.eval_add, Polynomial.eval_mul, Polynomial.eval_X] using hbound

/-- Retirada da cabeça, devolvendo a cauda e o estado no mesmo formato. -/
noncomputable def removeRodada_computa (n : ℕ) :
    Turing.TM2ComputableInPolyTime
      (fun p : List (Instrucao n) × (List ℕ × List (No n)) => codigoRodada p.1 p.2)
      (fun q : List (Instrucao n) × (List ℕ × List (No n)) => codigoRodada q.1 q.2)
      (fun p => (p.1.tail, p.2)) := by
  let tempo : Polynomial ℕ := 4 * Polynomial.X + 6
  refine
    { tm := compile RemovePrimeiroID.programa
      inputAlphabet := Equiv.refl _
      outputAlphabet := Equiv.refl _
      time := tempo
      outputsFun := ?_ }
  intro p
  rcases p with ⟨p, s⟩
  have h := compile_evalsToInTime RemovePrimeiroID.programa
    (RemoveCabecaTabela.removeCabeca_run (p.map encodeInstrucao) (codigoEstado s.1 s.2))
  simp only [compile, Equiv.refl]
  simp only [List.map_id]
  have hcompiled : Turing.TM2OutputsInTime (compile RemovePrimeiroID.programa)
      (codigoRodada p s) (some (codigoRodada p.tail s))
      (RemoveCabecaTabela.passosRemoveCabeca (p.map encodeInstrucao) (codigoEstado s.1 s.2)) := by
    unfold Turing.TM2OutputsInTime
    simp only [Option.map_some]
    rw [← encodeCfg_initialCfg, ← encodeCfg_haltCfg]
    simpa only [codigoRodada, PosfixTabelaNaFita.encodePosfixTabela, List.map_tail] using h
  refine ⟨hcompiled.toEvalsTo, hcompiled.steps_le_m.trans ?_⟩
  have hbound : RemoveCabecaTabela.passosRemoveCabeca (p.map encodeInstrucao)
      (codigoEstado s.1 s.2) ≤ 4 * (codigoRodada p s).length + 6 := by
    cases p <;>
      simp [RemoveCabecaTabela.passosRemoveCabeca, codigoRodada,
        PosfixTabelaNaFita.encodePosfixTabela, TM2ProcuraCodigos.codigoTabela,
        TM2ProcuraCodigos.codigoLinha, List.length_map, List.append_assoc] <;> omega
  simpa [tempo, Polynomial.eval_add, Polynomial.eval_mul, Polynomial.eval_X] using hbound

/-- Preservação da cauda do programa e seu separador. -/
noncomputable def preservaRodada_computa (n : ℕ) :
    Turing.TM2ComputableInPolyTime
      (fun p : List (Instrucao n) × (List ℕ × List (No n)) => codigoRodada p.1 p.2) id
      (fun p => PosfixTabelaNaFita.encodePosfixTabela p.1 ++ [.separador]) := by
  let tempo : Polynomial ℕ := 4 * Polynomial.X + 4
  refine
    { tm := compile FolhaPosfixNaFita.programaPreserva
      inputAlphabet := Equiv.refl _
      outputAlphabet := Equiv.refl _
      time := tempo
      outputsFun := ?_ }
  intro p
  rcases p with ⟨p, s⟩
  have h := compile_evalsToInTime FolhaPosfixNaFita.programaPreserva
    (PrefixoTabelaInstrucoes.preservaTabela_run (p.map encodeInstrucao) (codigoEstado s.1 s.2))
  simp only [compile, Equiv.refl]
  simp only [List.map_id]
  have hcompiled : Turing.TM2OutputsInTime (compile FolhaPosfixNaFita.programaPreserva)
      (codigoRodada p s) (some (PosfixTabelaNaFita.encodePosfixTabela p ++ [.separador]))
      (4 * (TM2ProcuraCodigos.codigoTabela (p.map encodeInstrucao)).length +
        (codigoEstado s.1 s.2).length + 5) := by
    unfold Turing.TM2OutputsInTime
    simp only [Option.map_some]
    rw [← encodeCfg_initialCfg, ← encodeCfg_haltCfg]
    exact h
  refine ⟨hcompiled.toEvalsTo, hcompiled.steps_le_m.trans ?_⟩
  simp [tempo, codigoRodada, PosfixTabelaNaFita.encodePosfixTabela,
    Polynomial.eval_add, Polynomial.eval_mul, Polynomial.eval_X]
  omega

/-- Acesso ao estado no sufixo da volta. -/
noncomputable def estadoRodada_computa (n : ℕ) :
    Turing.TM2ComputableInPolyTime
      (fun p : List (Instrucao n) × (List ℕ × List (No n)) => codigoRodada p.1 p.2) id
      (fun p => codigoEstado p.2.1 p.2.2) := by
  let tempo : Polynomial ℕ := 3 * Polynomial.X + 4
  refine
    { tm := compile FolhaPosfixNaFita.programaRemove
      inputAlphabet := Equiv.refl _
      outputAlphabet := Equiv.refl _
      time := tempo
      outputsFun := ?_ }
  intro p
  rcases p with ⟨p, s⟩
  have h := compile_evalsToInTime FolhaPosfixNaFita.programaRemove
    (PrefixoTabelaInstrucoes.removeTabela_run (p.map encodeInstrucao) (codigoEstado s.1 s.2))
  simp only [compile, Equiv.refl]
  simp only [List.map_id]
  have hcompiled : Turing.TM2OutputsInTime (compile FolhaPosfixNaFita.programaRemove)
      (codigoRodada p s) (some (codigoEstado s.1 s.2))
      ((TM2ProcuraCodigos.codigoTabela (p.map encodeInstrucao)).length +
        3 * (codigoEstado s.1 s.2).length + 4) := by
    unfold Turing.TM2OutputsInTime
    simp only [Option.map_some]
    rw [← encodeCfg_initialCfg, ← encodeCfg_haltCfg]
    exact h
  refine ⟨hcompiled.toEvalsTo, hcompiled.steps_le_m.trans ?_⟩
  simp [tempo, codigoRodada, PosfixTabelaNaFita.encodePosfixTabela,
    Polynomial.eval_add, Polynomial.eval_mul, Polynomial.eval_X]
  omega

end TGLExt.RodadaPosfixNaFita


namespace TGLExt.RodadaPosfixNaFita

open CLRS.Chapter34
open CLRS.Chapter34.Turing.PolyBuilder
open TGLExt.ODAGDaEliminacao
open TGLExt.PostfixDAGNaFita
open TGLExt.EstadoPosfixNaFita

/-- Parte ativa da volta: executa a cabeça e conserva a cauda. -/
noncomputable def ativaRodada_computa (n : ℕ) :
    Turing.TM2ComputableInPolyTime
      (fun p : List (Instrucao n) × (List ℕ × List (No n)) => codigoRodada p.1 p.2) id
      (fun p =>
        let s := executaInstrucao (instrucaoCabeca p.1) p.2
        codigoRodada p.1.tail (s.1, s.2)) := by
  let remove := removeRodada_computa n
  let cauda := Classical.choice
    (Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch remove (preservaRodada_computa n))
  let estado := Classical.choice
    (Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch remove (estadoRodada_computa n))
  let cabeca := cabecaRodada_computa n
  let estadoSep := Classical.choice
    (Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch estado
      (ConsultaTabelaResposta.prefixoSeparador_computaEmTempoPolinomial CircuitSym))
  let entrada := TM2SameInputQuad.sameInputQuad_computableInPolyTime
    TabelaMaisResposta.encodeSimbolo TabelaMaisResposta.decodeSimbolo
    TabelaMaisResposta.decodeSimbolo_encodeSimbolo cabeca estadoSep
  let entradaTipada : Turing.TM2ComputableInPolyTime
      (fun p : List (Instrucao n) × (List ℕ × List (No n)) => codigoRodada p.1 p.2)
      (fun q : Instrucao n × (List ℕ × List (No n)) => entradaInstrucao q.1 q.2.1 q.2.2)
      (fun p => (instrucaoCabeca p.1, p.2)) := by
    refine
      { tm := entrada.tm
        inputAlphabet := entrada.inputAlphabet
        outputAlphabet := entrada.outputAlphabet
        time := entrada.time
        outputsFun := ?_ }
    intro p
    simpa only [Function.comp_def, id_eq, entradaInstrucao, List.append_assoc,
      List.singleton_append, List.cons_append, List.nil_append] using entrada.outputsFun p
  let passo := PassoPosfixNaFita.passo_computaEmTempoPolinomial n
  let atualizado := Classical.choice
    (Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch entradaTipada passo)
  let atualizadoRaw : Turing.TM2ComputableInPolyTime
      (fun p : List (Instrucao n) × (List ℕ × List (No n)) => codigoRodada p.1 p.2) id
      (fun p =>
        let s := executaInstrucao (instrucaoCabeca p.1) p.2
        codigoEstado s.1 s.2) := by
    refine
      { tm := atualizado.tm
        inputAlphabet := atualizado.inputAlphabet
        outputAlphabet := atualizado.outputAlphabet
        time := atualizado.time
        outputsFun := ?_ }
    intro p
    simpa only [Function.comp_def, id_eq] using atualizado.outputsFun p
  let total := TM2SameInputQuad.sameInputQuad_computableInPolyTime
    TabelaMaisResposta.encodeSimbolo TabelaMaisResposta.decodeSimbolo
    TabelaMaisResposta.decodeSimbolo_encodeSimbolo cauda atualizadoRaw
  simpa only [Function.comp_def, id_eq, codigoRodada, List.append_assoc,
    List.singleton_append, List.cons_append, List.nil_append] using total

/-- Volta completa: para no vazio e executa a cabeça fora dele. -/
noncomputable def rodada_computaEmTempoPolinomial (n : ℕ) :
    Turing.TM2ComputableInPolyTime
      (fun p : List (Instrucao n) × (List ℕ × List (No n)) => codigoRodada p.1 p.2) id
      (fun p =>
        let r := passoRodada p.1 p.2
        codigoRodada r.1 r.2) := by
  let G := guardaVazia_computaEmTempoPolinomial n
  let ativa := ativaRodada_computa n
  let eR := fun p : List (Instrucao n) × (List ℕ × List (No n)) => codigoRodada p.1 p.2
  let identidade0 := Turing.idComputableInPolyTime eR
  let identidade : Turing.TM2ComputableInPolyTime eR id eR := by
    refine
      { tm := identidade0.tm
        inputAlphabet := identidade0.inputAlphabet
        outputAlphabet := identidade0.outputAlphabet
        time := identidade0.time
        outputsFun := ?_ }
    intro p
    simpa only [id_eq] using identidade0.outputsFun p
  let total := SelecaoQuadNaFita.selecaoQuad G identidade ativa
  refine
    { tm := total.tm
      inputAlphabet := total.inputAlphabet
      outputAlphabet := total.outputAlphabet
      time := total.time
      outputsFun := ?_ }
  intro p
  have run := total.outputsFun p
  rcases p with ⟨p, s⟩
  cases p with
  | nil => simpa [programaVazio, primeiroRodada, simboloVazio, passoRodada] using run
  | cons ins rest =>
      simpa [programaVazio, primeiroRodada, simboloVazio, passoRodada, instrucaoCabeca] using run

end TGLExt.RodadaPosfixNaFita


namespace TGLExt.LacoPosfixNaFita

open CLRS.Chapter34
open TGLExt.ODAGDaEliminacao
open TGLExt.PostfixDAGNaFita
open TGLExt.RodadaPosfixNaFita
open TGLExt.EstadoPosfixNaFita

/-- Estado do laço: programa restante e estado da pilha/tabela. -/
abbrev EstadoLaco (n : ℕ) := List (Instrucao n) × (List ℕ × List (No n))

/-- Contrato da máquina de uma volta. -/
abbrev MaquinaRodada (n : ℕ) :=
  Turing.TM2ComputableInPolyTime
    (fun q : EstadoLaco n => codigoRodada q.1 q.2) id
    (fun q => let r := passoRodada q.1 q.2; codigoRodada r.1 r.2)

/-- Um avanço do laço é exatamente a semântica da volta. -/
def avanca {n : ℕ} (q : EstadoLaco n) : EstadoLaco n := passoRodada q.1 q.2

/-- Marcas idênticas de combustível para o controlador. -/
def combustivel {n : ℕ} (M : MaquinaRodada n) (k : ℕ) :
    List (Option (Sum (TM2ProcuraCodigos.Simbolo CircuitSym) (M.tm.Γ M.tm.k₁))) :=
  List.replicate k (some (Sum.inl .separador))

/-- Reciclagem da saída como entrada da volta seguinte. -/
def readOutRodada {n : ℕ} (M : MaquinaRodada n) : M.tm.Γ M.tm.k₁ → M.tm.Γ M.tm.k₀ :=
  fun x => M.inputAlphabet.invFun (M.outputAlphabet x)

/-- Relógio do laço, contando a primeira volta e todos os reinícios. -/
noncomputable def relogioLaco {n : ℕ} (M : MaquinaRodada n) : ℕ → EstadoLaco n → ℕ
  | 0, q => M.time.eval (codigoRodada q.1 q.2).length + 1
  | k + 1, q =>
      let q' := avanca q
      (M.time.eval (codigoRodada q.1 q.2).length +
        2 * (codigoRodada q'.1 q'.2).length + 3) + relogioLaco M k q'

/-- Execução de k+1 voltas, adaptando a indução verificada de loop_run. -/
noncomputable def laco_run {n : ℕ} (M : MaquinaRodada n)
    [Fintype (M.tm.Γ M.tm.k₁)] (k : ℕ) (q : EstadoLaco n) :
    StateTransition.EvalsToInTime
      (Fronteira418.machine M.tm .separador M.inputAlphabet.invFun (readOutRodada M)).step
      (Fronteira418.entryLoop M.tm (combustivel M k)
        (List.map M.inputAlphabet.invFun (codigoRodada q.1 q.2)))
      (some (Turing.haltList
        (Fronteira418.machine M.tm .separador M.inputAlphabet.invFun (readOutRodada M))
        (List.map M.outputAlphabet.invFun
          (let q' := avanca^[k + 1] q; codigoRodada q'.1 q'.2))))
      (relogioLaco M k q) := by
  induction k generalizing q with
  | zero =>
      have h := M.outputsFun q
      have hr : StateTransition.EvalsToInTime
          (Fronteira418.machine M.tm .separador M.inputAlphabet.invFun (readOutRodada M)).step
          (Fronteira418.entryLoop M.tm []
            (List.map M.inputAlphabet.invFun (codigoRodada q.1 q.2)))
          (some (Fronteira418.checkStage M.tm []
            (List.map M.outputAlphabet.invFun
              (let q' := avanca q; codigoRodada q'.1 q'.2))))
          (M.time.eval (codigoRodada q.1 q.2).length) := by
        rw [← Fronteira418.loopMap_init_eq_entry, ← Fronteira418.loopMap_halt_eq_check]
        exact Fronteira418.lift_round M.tm .separador M.inputAlphabet.invFun (readOutRodada M)
          [] [] h (by rfl)
      have chain := StateTransition.EvalsToInTime.trans
        (Fronteira418.machine M.tm .separador M.inputAlphabet.invFun (readOutRodada M)).step
        (M.time.eval (codigoRodada q.1 q.2).length) 1 _ _ _ hr
        (Fronteira418.finish_outputs M.tm .separador M.inputAlphabet.invFun (readOutRodada M)
          (List.map M.outputAlphabet.invFun
            (let q' := avanca q; codigoRodada q'.1 q'.2)))
      convert chain using 1 <;>
        simp [relogioLaco, avanca, Nat.add_comm] <;> rfl
  | succ k ih =>
      have h := M.outputsFun q
      have one := Fronteira418.one_more_round M.tm .separador M.inputAlphabet.invFun
        (readOutRodada M) (combustivel M k)
        (List.map M.inputAlphabet.invFun (codigoRodada q.1 q.2))
        (List.map M.outputAlphabet.invFun
          (let q' := avanca q; codigoRodada q'.1 q'.2))
        (M.time.eval (codigoRodada q.1 q.2).length) h
      have next := ih (avanca q)
      rw [Function.iterate_succ_apply] at next
      have next' : StateTransition.EvalsToInTime
          (Fronteira418.machine M.tm .separador M.inputAlphabet.invFun (readOutRodada M)).step
          (Fronteira418.entryLoop M.tm (combustivel M k)
            ((List.map M.outputAlphabet.invFun
              (let q' := avanca q; codigoRodada q'.1 q'.2)).map (readOutRodada M)))
          (some (Turing.haltList
            (Fronteira418.machine M.tm .separador M.inputAlphabet.invFun (readOutRodada M))
            (List.map M.outputAlphabet.invFun
              (let q' := avanca^[k + 1] (avanca q); codigoRodada q'.1 q'.2))))
          (relogioLaco M k (avanca q)) := by
        simpa [readOutRodada, Function.comp_def, List.map_map] using next
      have chain := StateTransition.EvalsToInTime.trans
        (Fronteira418.machine M.tm .separador M.inputAlphabet.invFun (readOutRodada M)).step
        (M.time.eval (codigoRodada q.1 q.2).length +
          2 * (List.map M.outputAlphabet.invFun
            (let q' := avanca q; codigoRodada q'.1 q'.2)).length + 3)
        (relogioLaco M k (avanca q)) _ _ _ one next'
      convert chain using 1
      · simp [combustivel, List.replicate_succ]
      · rfl
      · simp [relogioLaco, Nat.add_comm]

end TGLExt.LacoPosfixNaFita


namespace TGLExt.LacoPosfixNaFita

open CLRS.Chapter34
open TGLExt.ODAGDaEliminacao
open TGLExt.PostfixDAGNaFita
open TGLExt.RodadaPosfixNaFita

/-- O número de instruções é exatamente o número de avanços até o programa vazio. -/
theorem avanca_itera_length {n : ℕ} (p : List (Instrucao n)) (s : List ℕ × List (No n)) :
    avanca^[p.length] (p, s) = ([], executa p s) := by
  induction p generalizing s with
  | nil => rfl
  | cons ins rest ih =>
      rw [List.length_cons, Function.iterate_succ_apply]
      change avanca^[rest.length] (rest, executaInstrucao ins s) = _
      rw [ih]
      rfl

/-- O laço de um programa não vazio termina com a execução funcional completa. -/
noncomputable def lacoPrograma_run {n : ℕ} (M : MaquinaRodada n)
    [Fintype (M.tm.Γ M.tm.k₁)] (p : List (Instrucao n)) (s : List ℕ × List (No n))
    (hpos : 0 < p.length) :
    StateTransition.EvalsToInTime
      (Fronteira418.machine M.tm .separador M.inputAlphabet.invFun (readOutRodada M)).step
      (Fronteira418.entryLoop M.tm (combustivel M (p.length - 1))
        (List.map M.inputAlphabet.invFun (codigoRodada p s)))
      (some (Turing.haltList
        (Fronteira418.machine M.tm .separador M.inputAlphabet.invFun (readOutRodada M))
        (List.map M.outputAlphabet.invFun (codigoRodada [] (executa p s)))))
      (relogioLaco M (p.length - 1) (p, s)) := by
  have h := laco_run M (p.length - 1) (p, s)
  have hlen : p.length - 1 + 1 = p.length := Nat.sub_add_cancel hpos
  rw [hlen, avanca_itera_length] at h
  exact h

end TGLExt.LacoPosfixNaFita


namespace TGLExt.CotasExecucaoPosfix

open CLRS.Chapter34
open TGLExt.ODAGDaEliminacao
open TGLExt.PostfixDAGNaFita
open TGLExt.EstadoPosfixNaFita

/-- Uma instrução acrescenta no máximo um nó à tabela. -/
theorem executaInstrucao_tamanho_tabela {n : ℕ} (ins : Instrucao n)
    (s : List ℕ × List (No n)) :
    (executaInstrucao ins s).2.length ≤ s.2.length + 1 := by
  rcases s with ⟨pilha, t⟩
  cases ins with
  | falso | verdadeiro | letra _ => exact internoNo_tamanho_tabela _ _
  | e | ou =>
      cases pilha with
      | nil => simp [executaInstrucao]
      | cons b rest =>
          cases rest with
          | nil => simp [executaInstrucao]
          | cons a rest => exact internoNo_tamanho_tabela _ _

/-- Depois de p instruções, a tabela cresce no máximo p registros. -/
theorem executa_tamanho_tabela {n : ℕ} (p : List (Instrucao n))
    (s : List ℕ × List (No n)) :
    (executa p s).2.length ≤ s.2.length + p.length := by
  induction p generalizing s with
  | nil => rfl
  | cons ins p ih =>
      have h0 := executaInstrucao_tamanho_tabela ins s
      have h1 := ih (executaInstrucao ins s)
      simp only [executa, List.foldl_cons, List.length_cons] at h0 h1 ⊢
      omega

/-- Uma instrução acrescenta no máximo um item à pilha. -/
theorem executaInstrucao_pilha_length {n : ℕ} (ins : Instrucao n)
    (s : List ℕ × List (No n)) :
    (executaInstrucao ins s).1.length ≤ s.1.length + 1 := by
  rcases s with ⟨pilha, t⟩
  cases ins with
  | falso | verdadeiro | letra _ => simp [executaInstrucao]
  | e | ou =>
      cases pilha with
      | nil => simp [executaInstrucao]
      | cons b rest =>
          cases rest with
          | nil => simp [executaInstrucao]
          | cons a rest => simp [executaInstrucao]

/-- Depois de p instruções, a pilha cresce no máximo p itens. -/
theorem executa_pilha_length {n : ℕ} (p : List (Instrucao n))
    (s : List ℕ × List (No n)) :
    (executa p s).1.length ≤ s.1.length + p.length := by
  induction p generalizing s with
  | nil => rfl
  | cons ins p ih =>
      have h0 := executaInstrucao_pilha_length ins s
      have h1 := ih (executaInstrucao ins s)
      simp only [executa, List.foldl_cons, List.length_cons] at h0 h1 ⊢
      omega

/-- IDs na pilha após qualquer prefixo continuam válidos na tabela corrente. -/
theorem executa_prefixo_valida {n : ℕ} (p : List (Instrucao n))
    (s : List ℕ × List (No n)) (h : PilhaValida s.1 s.2) :
    PilhaValida (executa p s).1 (executa p s).2 :=
  executa_pilhaValida p s h

end TGLExt.CotasExecucaoPosfix


namespace TGLExt.CotasCodificacaoPosfix

open CLRS.Chapter34
open TGLExt.ODAGDaEliminacao
open TGLExt.PostfixDAGNaFita
open TGLExt.EstadoPosfixNaFita
open TGLExt.CotasExecucaoPosfix

/-- Comprimento do número unário terminado. -/
theorem encNat_length (i : ℕ) : (encNat i).length = i + 1 := by simp [encNat]

/-- Comprimento de uma linha é o do payload. -/
theorem codigoLinha_length (linha : List CircuitSym) :
    (TM2ProcuraCodigos.codigoLinha linha).length = linha.length := by
  simp [TM2ProcuraCodigos.codigoLinha]

/-- Uma soma é limitada pelo número de parcelas vezes uma cota comum. -/
theorem sum_le_length_mul (xs : List ℕ) (C : ℕ) (h : ∀ x ∈ xs, x ≤ C) :
    xs.sum ≤ xs.length * C := by
  induction xs with
  | nil => simp
  | cons x xs ih =>
      have hx := h x (by simp)
      have htail : ∀ y ∈ xs, y ≤ C := fun y hy => h y (by simp [hy])
      have hi := ih htail
      simp only [List.sum_cons, List.length_cons, Nat.succ_mul]
      omega

/-- Comprimento da tabela como soma dos payloads mais seus terminadores. -/
theorem codigoTabela_length (linhas : List (List CircuitSym)) :
    (TM2ProcuraCodigos.codigoTabela linhas).length =
      (linhas.map fun linha => linha.length + 1).sum := by
  simp [TM2ProcuraCodigos.codigoTabela, codigoLinha_length]

/-- Se todo payload tem no máximo C símbolos, a tabela tem no máximo |linhas|(C+1). -/
theorem codigoTabela_le (linhas : List (List CircuitSym)) (C : ℕ)
    (h : ∀ linha ∈ linhas, linha.length ≤ C) :
    (TM2ProcuraCodigos.codigoTabela linhas).length ≤ linhas.length * (C + 1) := by
  rw [codigoTabela_length]
  have hs := sum_le_length_mul (linhas.map fun linha => linha.length + 1) (C + 1) (by
    intro x hx
    simp only [List.mem_map] at hx
    obtain ⟨linha, hl, rfl⟩ := hx
    exact Nat.add_le_add_right (h linha hl) 1)
  simpa using hs

/-- Cota da pilha quando todos os IDs são no máximo C. -/
theorem codigoPilha_le (pilha : List ℕ) (C : ℕ) (h : ∀ i ∈ pilha, i ≤ C) :
    (codigoPilha pilha).length ≤ pilha.length * (C + 2) := by
  let linhas := pilha.map encNat
  have hl : ∀ linha ∈ linhas, linha.length ≤ C + 1 := by
    intro linha hl
    simp only [linhas, List.mem_map] at hl
    obtain ⟨i, hi, rfl⟩ := hl
    rw [encNat_length]
    exact Nat.add_le_add_right (h i hi) 1
  have ht := codigoTabela_le linhas (C + 1) hl
  simp only [codigoPilha, linhas, List.length_map] at ht ⊢
  omega

/-- Código de um nó E com filhos limitados. -/
theorem encodeNo_e_length {n : ℕ} (a b C : ℕ) (ha : a ≤ C) (hb : b ≤ C) :
    (TM2ProcuraNo.encodeNo (No.e (n := n) a b)).length ≤ 2 * C + 3 := by
  simp [TM2ProcuraNo.encodeNo, encNat, List.length_append]
  omega

/-- Código de um nó OU com filhos limitados. -/
theorem encodeNo_ou_length {n : ℕ} (a b C : ℕ) (ha : a ≤ C) (hb : b ≤ C) :
    (TM2ProcuraNo.encodeNo (No.ou (n := n) a b)).length ≤ 2 * C + 3 := by
  simp [TM2ProcuraNo.encodeNo, encNat, List.length_append]
  omega

/-- Todos os nós da tabela têm código de no máximo C símbolos. -/
def TabelaLimitada {n : ℕ} (C : ℕ) (t : List (No n)) : Prop :=
  ∀ no ∈ t, (TM2ProcuraNo.encodeNo no).length ≤ C

/-- Internar preserva a cota se o novo nó também a cumpre. -/
theorem internoNo_tabelaLimitada {n : ℕ} (C : ℕ) (no : No n) (t : List (No n))
    (ht : TabelaLimitada C t) (hno : (TM2ProcuraNo.encodeNo no).length ≤ C) :
    TabelaLimitada C (internoNo no t).1 := by
  cases h : procuraNo no t with
  | some i => simpa [internoNo, h] using ht
  | none =>
      intro x hx
      simp only [internoNo, h, List.mem_append, List.mem_singleton] at hx
      rcases hx with hx | rfl
      · exact ht x hx
      · exact hno

/-- Um passo preserva a cota C quando as folhas a cumprem e os novos binários
são dominados por 2·|tabela|+3 ≤ C. -/
theorem executaInstrucao_tabelaLimitada {n : ℕ} (C : ℕ) (ins : Instrucao n)
    (s : List ℕ × List (No n)) (hv : PilhaValida s.1 s.2)
    (ht : TabelaLimitada C s.2)
    (hfolha : (TM2ProcuraNo.encodeNo (PreparaFolhaPosfix.noTotalFolha ins)).length ≤ C)
    (hbin : 2 * s.2.length + 3 ≤ C) :
    TabelaLimitada C (executaInstrucao ins s).2 := by
  rcases s with ⟨pilha, t⟩
  cases ins with
  | falso | verdadeiro | letra _ =>
      exact internoNo_tabelaLimitada C _ _ ht hfolha
  | e =>
      cases pilha with
      | nil => simpa [executaInstrucao] using ht
      | cons b rest =>
          cases rest with
          | nil => simpa [executaInstrucao] using ht
          | cons a rest =>
              have hb : b < t.length := hv b (by simp)
              have ha : a < t.length := hv a (by simp)
              have hnode := encodeNo_e_length (n := n) a b t.length (by omega) (by omega)
              exact internoNo_tabelaLimitada C _ _ ht (hnode.trans hbin)
  | ou =>
      cases pilha with
      | nil => simpa [executaInstrucao] using ht
      | cons b rest =>
          cases rest with
          | nil => simpa [executaInstrucao] using ht
          | cons a rest =>
              have hb : b < t.length := hv b (by simp)
              have ha : a < t.length := hv a (by simp)
              have hnode := encodeNo_ou_length (n := n) a b t.length (by omega) (by omega)
              exact internoNo_tabelaLimitada C _ _ ht (hnode.trans hbin)

/-- A cota C vale durante toda a execução se K domina o número final de nós
e C domina as folhas e os novos binários. -/
theorem executa_tabelaLimitada {n : ℕ} (C K : ℕ) (p : List (Instrucao n))
    (s : List ℕ × List (No n)) (hv : PilhaValida s.1 s.2)
    (ht : TabelaLimitada C s.2)
    (hp : ∀ ins ∈ p, (TM2ProcuraNo.encodeNo (PreparaFolhaPosfix.noTotalFolha ins)).length ≤ C)
    (hC : 2 * K + 3 ≤ C) (hK : s.2.length + p.length ≤ K) :
    TabelaLimitada C (executa p s).2 := by
  induction p generalizing s with
  | nil => exact ht
  | cons ins p ih =>
      have hsK : s.2.length ≤ K := by simp at hK; omega
      have hbin : 2 * s.2.length + 3 ≤ C := by omega
      have hleaf := hp ins (by simp)
      have hstep := executaInstrucao_tabelaLimitada C ins s hv ht hleaf hbin
      apply ih (executaInstrucao ins s) (executaInstrucao_pilhaValida ins s hv) hstep
      · intro ins' hins'
        exact hp ins' (by simp [hins'])
      · have hg := executaInstrucao_tamanho_tabela ins s
        simp only [List.length_cons] at hK ⊢
        omega

/-- A tabela serializada é limitada pelo número de nós e pelo maior payload. -/
theorem codigoTabela_nos_le {n : ℕ} (t : List (No n)) (C : ℕ)
    (ht : TabelaLimitada C t) :
    (TM2ProcuraCodigos.codigoTabela (t.map TM2ProcuraNo.encodeNo)).length ≤
      t.length * (C + 1) := by
  have h := codigoTabela_le (t.map TM2ProcuraNo.encodeNo) C (by
    intro linha hl
    obtain ⟨no, hno, rfl⟩ := List.mem_map.mp hl
    exact ht no hno)
  simpa only [List.length_map] using h

/-- A conjunção canônica preserva a cota de payloads sob IDs válidos. -/
theorem internoE_tabelaLimitada {n : ℕ} (C a b : ℕ) (t : List (No n))
    (ha : a < t.length) (hb : b < t.length) (ht : TabelaLimitada C t)
    (hbin : 2 * t.length + 3 ≤ C) :
    TabelaLimitada C (internoE a b t).1 := by
  have hfalse : (TM2ProcuraNo.encodeNo (No.falso (n := n))).length ≤ C := by
    simp [TM2ProcuraNo.encodeNo]
    omega
  by_cases h0 : t[a]? = some No.falso ∨ t[b]? = some No.falso
  · simpa [internoE, h0] using internoNo_tabelaLimitada C No.falso t ht hfalse
  · have hfa : t[a]? ≠ some (No.falso (n := n)) := fun h => h0 (Or.inl h)
    have hfb : t[b]? ≠ some (No.falso (n := n)) := fun h => h0 (Or.inr h)
    by_cases hta : t[a]? = some No.verdadeiro
    · simpa [internoE, h0, hfa, hfb, hta] using ht
    · by_cases htb : t[b]? = some No.verdadeiro
      · simpa [internoE, h0, hfa, hfb, hta, htb] using ht
      · by_cases hab : a = b
        · simpa [internoE, h0, hfa, hfb, hta, htb, hab] using ht
        · have hnode := (encodeNo_e_length (n := n) a b t.length (by omega) (by omega)).trans hbin
          simpa [internoE, h0, hfa, hfb, hta, htb, hab] using
            internoNo_tabelaLimitada C (No.e a b) t ht hnode

/-- A disjunção canônica preserva a cota de payloads sob IDs válidos. -/
theorem internoOU_tabelaLimitada {n : ℕ} (C a b : ℕ) (t : List (No n))
    (ha : a < t.length) (hb : b < t.length) (ht : TabelaLimitada C t)
    (hbin : 2 * t.length + 3 ≤ C) :
    TabelaLimitada C (internoOU a b t).1 := by
  have htrue : (TM2ProcuraNo.encodeNo (No.verdadeiro (n := n))).length ≤ C := by
    simp [TM2ProcuraNo.encodeNo]
    omega
  by_cases h0 : t[a]? = some No.verdadeiro ∨ t[b]? = some No.verdadeiro
  · simpa [internoOU, h0] using internoNo_tabelaLimitada C No.verdadeiro t ht htrue
  · have hta : t[a]? ≠ some (No.verdadeiro (n := n)) := fun h => h0 (Or.inl h)
    have htb : t[b]? ≠ some (No.verdadeiro (n := n)) := fun h => h0 (Or.inr h)
    by_cases hfa : t[a]? = some No.falso
    · simpa [internoOU, h0, hta, htb, hfa] using ht
    · by_cases hfb : t[b]? = some No.falso
      · simpa [internoOU, h0, hta, htb, hfa, hfb] using ht
      · by_cases hab : a = b
        · simpa [internoOU, h0, hta, htb, hfa, hfb, hab] using ht
        · have hnode := (encodeNo_ou_length (n := n) a b t.length (by omega) (by omega)).trans hbin
          simpa [internoOU, h0, hta, htb, hfa, hfb, hab] using
            internoNo_tabelaLimitada C (No.ou a b) t ht hnode

end TGLExt.CotasCodificacaoPosfix


namespace TGLExt.InvarianteLacoPosfix

open CLRS.Chapter34
open TGLExt.ODAGDaEliminacao
open TGLExt.PostfixDAGNaFita
open TGLExt.RodadaPosfixNaFita
open TGLExt.EstadoPosfixNaFita
open TGLExt.CotasCodificacaoPosfix
open TGLExt.CotasExecucaoPosfix

/-- Tabela e programa restante, somados, não crescem numa volta. -/
theorem passoRodada_tabela_programa {n : ℕ} (p : List (Instrucao n))
    (s : List ℕ × List (No n)) :
    let r := passoRodada p s
    r.2.2.length + r.1.length ≤ s.2.length + p.length := by
  cases p with
  | nil => rfl
  | cons ins rest =>
      have h := executaInstrucao_tamanho_tabela ins s
      simp only [passoRodada, List.length_cons]
      omega

/-- Pilha e programa restante, somados, também não crescem. -/
theorem passoRodada_pilha_programa {n : ℕ} (p : List (Instrucao n))
    (s : List ℕ × List (No n)) :
    let r := passoRodada p s
    r.2.1.length + r.1.length ≤ s.1.length + p.length := by
  cases p with
  | nil => rfl
  | cons ins rest =>
      have h := executaInstrucao_pilha_length ins s
      simp only [passoRodada, List.length_cons]
      omega

/-- A cauda serializada nunca é maior que o programa atual. -/
theorem encodePosfixTabela_tail_le {n : ℕ} (p : List (Instrucao n)) :
    (PosfixTabelaNaFita.encodePosfixTabela p.tail).length ≤
      (PosfixTabelaNaFita.encodePosfixTabela p).length := by
  cases p with
  | nil => rfl
  | cons ins rest =>
      let A := TM2ProcuraCodigos.codigoLinha (encodeInstrucao ins) ++ [.fimRegistro]
      change (PosfixTabelaNaFita.encodePosfixTabela rest).length ≤
        (A ++ PosfixTabelaNaFita.encodePosfixTabela rest).length
      simp only [List.length_append]
      omega

/-- Invariante completa de uma volta, com cotas K, S, P e C. -/
def BomEstado {n : ℕ} (C K S P : ℕ) (q : LacoPosfixNaFita.EstadoLaco n) : Prop :=
  TabelaLimitada C q.2.2 ∧ PilhaValida q.2.1 q.2.2 ∧
  q.2.2.length + q.1.length ≤ K ∧ q.2.1.length + q.1.length ≤ S ∧
  (∀ ins ∈ q.1, (TM2ProcuraNo.encodeNo (PreparaFolhaPosfix.noTotalFolha ins)).length ≤ C) ∧
  (PosfixTabelaNaFita.encodePosfixTabela q.1).length ≤ P

/-- A invariante completa é preservada por passoRodada. -/
theorem bomEstado_passoRodada {n : ℕ} (C K S P : ℕ)
    (p : List (Instrucao n)) (s : List ℕ × List (No n))
    (hC : 2 * K + 3 ≤ C) (h : BomEstado C K S P (p, s)) :
    BomEstado C K S P (passoRodada p s) := by
  rcases h with ⟨ht, hv, hK, hS, hp, hprog⟩
  cases p with
  | nil =>
      simp only [passoRodada]
      exact ⟨ht, hv, by simpa using hK, by simpa using hS, by simp, by simpa using hprog⟩
  | cons ins rest =>
      have htK : s.2.length ≤ K :=
        (Nat.le_add_right s.2.length (ins :: rest).length).trans hK
      have hbin : 2 * s.2.length + 3 ≤ C :=
        (Nat.add_le_add_right (Nat.mul_le_mul_left 2 htK) 3).trans hC
      have hleaf := hp ins (by simp)
      have ht' := executaInstrucao_tabelaLimitada C ins s hv ht hleaf hbin
      have hv' := executaInstrucao_pilhaValida ins s hv
      have hK' := (passoRodada_tabela_programa (ins :: rest) s).trans hK
      have hS' := (passoRodada_pilha_programa (ins :: rest) s).trans hS
      have hprog' : (PosfixTabelaNaFita.encodePosfixTabela rest).length ≤ P :=
        (encodePosfixTabela_tail_le (ins :: rest)).trans hprog
      simp only [passoRodada]
      exact ⟨ht', hv', hK', hS', (fun ins' hi => hp ins' (by simp [hi])), hprog'⟩

end TGLExt.InvarianteLacoPosfix


namespace TGLExt.InvarianteLacoPosfix

open CLRS.Chapter34
open TGLExt.ODAGDaEliminacao
open TGLExt.PostfixDAGNaFita
open TGLExt.RodadaPosfixNaFita
open TGLExt.EstadoPosfixNaFita
open TGLExt.CotasCodificacaoPosfix
open TGLExt.LacoPosfixNaFita

/-- De BomEstado segue uma cota explícita para toda a fita da volta. -/
theorem codigoRodada_le_bomEstado {n : ℕ} (C K S P : ℕ) (q : EstadoLaco n)
    (h : BomEstado C K S P q) :
    (codigoRodada q.1 q.2).length ≤ P + S * (K + 2) + K * (C + 1) + 2 := by
  rcases h with ⟨ht, hv, hK, hS, hp, hprog⟩
  have htK : q.2.2.length ≤ K := by omega
  have hsS : q.2.1.length ≤ S := by omega
  have hids : ∀ i ∈ q.2.1, i ≤ K := by
    intro i hi
    exact (hv i hi).le.trans htK
  have htable0 : (TM2ProcuraCodigos.codigoTabela (q.2.2.map TM2ProcuraNo.encodeNo)).length ≤
      (q.2.2.map TM2ProcuraNo.encodeNo).length * (C + 1) := by
    apply codigoTabela_le
    intro linha hl
    obtain ⟨no, hno, rfl⟩ := List.mem_map.mp hl
    exact ht no hno
  have htK' : (q.2.2.map TM2ProcuraNo.encodeNo).length ≤ K := by simpa using htK
  have htable := htable0.trans (Nat.mul_le_mul_right (C + 1) htK')
  have hpilha0 := codigoPilha_le q.2.1 K hids
  have hpilha := hpilha0.trans (Nat.mul_le_mul_right (K + 2) hsS)
  simp only [codigoRodada, List.length_append, List.length_cons]
  rw [codigoEstado_length]
  omega

/-- A invariante vale depois de qualquer número de avanços. -/
theorem bomEstado_itera {n : ℕ} (C K S P : ℕ) (k : ℕ) (q : EstadoLaco n)
    (hC : 2 * K + 3 ≤ C) (h : BomEstado C K S P q) :
    BomEstado C K S P (avanca^[k] q) := by
  induction k generalizing q with
  | zero => exact h
  | succ k ih =>
      rw [Function.iterate_succ_apply]
      exact ih (avanca q) (bomEstado_passoRodada C K S P q.1 q.2 hC h)

/-- A cota da fita vale após qualquer número de avanços. -/
theorem codigoRodada_itera_le {n : ℕ} (C K S P : ℕ) (k : ℕ) (q : EstadoLaco n)
    (hC : 2 * K + 3 ≤ C) (h : BomEstado C K S P q) :
    (let q' := avanca^[k] q; codigoRodada q'.1 q'.2).length ≤
      P + S * (K + 2) + K * (C + 1) + 2 := by
  exact codigoRodada_le_bomEstado C K S P (avanca^[k] q)
    (bomEstado_itera C K S P k q hC h)

end TGLExt.InvarianteLacoPosfix


namespace TGLExt.InvarianteLacoPosfix

open CLRS.Chapter34
open TGLExt.ODAGDaEliminacao
open TGLExt.PostfixDAGNaFita
open TGLExt.RodadaPosfixNaFita
open TGLExt.EstadoPosfixNaFita
open TGLExt.CotasCodificacaoPosfix
open TGLExt.LacoPosfixNaFita

/-- O payload de um registro, mais seu terminador, cabe na tabela serializada. -/
theorem mem_payload_le_codigoTabela (linhas : List (List CircuitSym))
    (linha : List CircuitSym) (h : linha ∈ linhas) :
    linha.length + 1 ≤ (TM2ProcuraCodigos.codigoTabela linhas).length := by
  rw [codigoTabela_length]
  have hm : linha.length + 1 ∈ linhas.map (fun l => l.length + 1) :=
    List.mem_map.mpr ⟨linha, h, rfl⟩
  exact List.le_sum_of_mem hm

/-- O nó total de uma instrução tem o mesmo comprimento que sua serialização. -/
theorem codigoNoTotal_instrucao_length {n : ℕ} (ins : Instrucao n) :
    (TM2ProcuraNo.encodeNo (PreparaFolhaPosfix.noTotalFolha ins)).length =
      (encodeInstrucao ins).length := by
  cases ins with
  | letra l => rcases l with ⟨v, pos⟩; cases pos <;> rfl
  | _ => rfl

/-- O estado inicial satisfaz BomEstado com parâmetros derivados somente de X. -/
theorem bomEstado_inicial {n : ℕ} (p : List (Instrucao n)) (s : List ℕ × List (No n))
    (hv : PilhaValida s.1 s.2) :
    BomEstado (2 * (codigoRodada p s).length + 3)
      (codigoRodada p s).length (codigoRodada p s).length (codigoRodada p s).length (p, s) := by
  let X := (codigoRodada p s).length
  have hX : X = (PosfixTabelaNaFita.encodePosfixTabela p).length +
      (codigoPilha s.1).length +
      (TM2ProcuraCodigos.codigoTabela (s.2.map TM2ProcuraNo.encodeNo)).length + 2 := by
    simp [X, codigoRodada, codigoEstado, List.length_append,
      List.length_cons, Nat.add_assoc]
  have hpcount := PosfixTabelaNaFita.length_le_codigoTabela (p.map encodeInstrucao)
  have htcount := PosfixTabelaNaFita.length_le_codigoTabela (s.2.map TM2ProcuraNo.encodeNo)
  have hscount := PosfixTabelaNaFita.length_le_codigoTabela (s.1.map encNat)
  simp only [List.length_map] at hpcount htcount hscount
  change p.length ≤ (PosfixTabelaNaFita.encodePosfixTabela p).length at hpcount
  change s.1.length ≤ (codigoPilha s.1).length at hscount
  change BomEstado (2 * X + 3) X X X (p, s)
  refine ⟨?_, hv, ?_, ?_, ?_, ?_⟩
  · change TabelaLimitada (2 * X + 3) s.2
    intro no hno
    have hm : TM2ProcuraNo.encodeNo no ∈ s.2.map TM2ProcuraNo.encodeNo :=
      List.mem_map.mpr ⟨no, hno, rfl⟩
    have hp := mem_payload_le_codigoTabela _ _ hm
    omega
  · change s.2.length + p.length ≤ X
    omega
  · change s.1.length + p.length ≤ X
    omega
  · change ∀ ins ∈ p, (TM2ProcuraNo.encodeNo (PreparaFolhaPosfix.noTotalFolha ins)).length ≤
      2 * X + 3
    intro ins hi
    have hm : encodeInstrucao ins ∈ p.map encodeInstrucao := List.mem_map.mpr ⟨ins, hi, rfl⟩
    have hp := mem_payload_le_codigoTabela _ _ hm
    change (encodeInstrucao ins).length + 1 ≤
      (PosfixTabelaNaFita.encodePosfixTabela p).length at hp
    rw [codigoNoTotal_instrucao_length]
    omega
  · change (PosfixTabelaNaFita.encodePosfixTabela p).length ≤ X
    omega

/-- A cota uniforme instanciada pela entrada é a quadrática 3X²+7X+2. -/
theorem codigoRodada_itera_quadratica {n : ℕ} (p : List (Instrucao n))
    (s : List ℕ × List (No n)) (hv : PilhaValida s.1 s.2) (k : ℕ) :
    (let q := avanca^[k] (p, s); codigoRodada q.1 q.2).length ≤
      let X := (codigoRodada p s).length
      3 * X ^ 2 + 7 * X + 2 := by
  have h := codigoRodada_itera_le
    (2 * (codigoRodada p s).length + 3)
    (codigoRodada p s).length (codigoRodada p s).length (codigoRodada p s).length
    k (p, s) (by rfl) (bomEstado_inicial p s hv)
  convert h using 1
  all_goals ring

end TGLExt.InvarianteLacoPosfix


namespace TGLExt.LacoPosfixNaFita

open CLRS.Chapter34
open TGLExt.ODAGDaEliminacao
open TGLExt.PostfixDAGNaFita
open TGLExt.RodadaPosfixNaFita
open TGLExt.EstadoPosfixNaFita

/-- Custo uniforme de uma volta quando toda fita tem no máximo Q símbolos. -/
noncomputable def custoUniforme {n : ℕ} (M : MaquinaRodada n) (Q : ℕ) : ℕ :=
  M.time.eval Q + 2 * Q + 3

/-- Se Q domina todos os estados futuros, o relógio cresce linearmente no número de voltas. -/
theorem relogioLaco_le_fixed {n : ℕ} (M : MaquinaRodada n) (Q : ℕ) (k : ℕ)
    (q : EstadoLaco n)
    (hQ : ∀ j : ℕ, (let q' := avanca^[j] q; codigoRodada q'.1 q'.2).length ≤ Q) :
    relogioLaco M k q ≤ (k + 1) * custoUniforme M Q + 1 := by
  induction k generalizing q with
  | zero =>
      have h0 : (codigoRodada q.1 q.2).length ≤ Q := by simpa using hQ 0
      have he := Turing.TM2Comp.Polynomial.eval_mono_nat (p := M.time) h0
      simp [relogioLaco, custoUniforme]
      omega
  | succ k ih =>
      have h0 : (codigoRodada q.1 q.2).length ≤ Q := by simpa using hQ 0
      have h1 : (codigoRodada (avanca q).1 (avanca q).2).length ≤ Q := by simpa using hQ 1
      have he := Turing.TM2Comp.Polynomial.eval_mono_nat (p := M.time) h0
      have htail : ∀ j : ℕ,
          (let q' := avanca^[j] (avanca q); codigoRodada q'.1 q'.2).length ≤ Q := by
        intro j
        simpa only [Function.iterate_succ_apply] using hQ (j + 1)
      have hrec := ih (avanca q) htail
      have hround : M.time.eval (codigoRodada q.1 q.2).length +
          2 * (let q' := avanca q; codigoRodada q'.1 q'.2).length + 3 ≤ custoUniforme M Q := by
        dsimp [custoUniforme]
        omega
      simp only [relogioLaco]
      nlinarith

/-- A cota quadrática dos estados fornece uma cota explícita do relógio. -/
theorem relogioLaco_le_quadratico {n : ℕ} (M : MaquinaRodada n) (k : ℕ)
    (p : List (Instrucao n)) (s : List ℕ × List (No n)) (hv : PilhaValida s.1 s.2) :
    relogioLaco M k (p, s) ≤
      (k + 1) * custoUniforme M
        (let X := (codigoRodada p s).length; 3 * X ^ 2 + 7 * X + 2) + 1 := by
  apply relogioLaco_le_fixed
  intro j
  exact InvarianteLacoPosfix.codigoRodada_itera_quadratica p s hv j

end TGLExt.LacoPosfixNaFita


namespace TGLExt.LacoPosfixNaFita

open StateTransition
open CLRS.Chapter34
open CLRS.Chapter34.Turing.PolyBuilder
open TGLExt.ODAGDaEliminacao
open TGLExt.PostfixDAGNaFita
open TGLExt.RodadaPosfixNaFita
open TGLExt.InvarianteLacoPosfix
open TGLExt.EstadoPosfixNaFita
open TGLExt.TraducaoTuring

/-- Estados do laço cuja pilha contém somente IDs válidos. -/
abbrev EstadoLacoValido (n : ℕ) :=
  {q : EstadoLaco n // PilhaValida q.2.1 q.2.2}

/-- A última volta depois do fim é inerte, inclusive quando o programa já era vazio. -/
noncomputable def lacoCompleto_run {n : ℕ} (M : MaquinaRodada n)
    [Fintype (M.tm.Γ M.tm.k₁)] (p : List (Instrucao n)) (s : List ℕ × List (No n)) :
    StateTransition.EvalsToInTime
      (Fronteira418.machine M.tm .separador M.inputAlphabet.invFun (readOutRodada M)).step
      (Fronteira418.entryLoop M.tm (combustivel M p.length)
        (List.map M.inputAlphabet.invFun (codigoRodada p s)))
      (some (Turing.haltList
        (Fronteira418.machine M.tm .separador M.inputAlphabet.invFun (readOutRodada M))
        (List.map M.outputAlphabet.invFun (codigoRodada [] (executa p s)))))
      (relogioLaco M p.length (p, s)) := by
  have h := laco_run M p.length (p, s)
  rw [Function.iterate_succ_apply', avanca_itera_length] at h
  simpa [avanca, passoRodada] using h

/-- Pacote inicial: |p| marcas constantes e a fita original como dados. -/
def pacoteLaco {n : ℕ} (M : MaquinaRodada n) (p : List (Instrucao n))
    (s : List ℕ × List (No n)) : List (Option (Sum (TM2ProcuraCodigos.Simbolo CircuitSym) (M.tm.Γ M.tm.k₁))) :=
  GoalPNP.PolynomialFuelInput.pack (Polynomial.C p.length)
    ((codigoRodada p s).map Sum.inl)

/-- Dados marcados não contêm marcas de combustível. -/
theorem filter_isNone_map_some {α β : Type} (f : α → β) (xs : List α) :
    (xs.map fun x => some (f x)).filter Option.isNone = [] := by
  induction xs <;> simp [*]

/-- O pacote tem exatamente |p| marcas. -/
theorem pacoteLaco_ticks {n : ℕ} (M : MaquinaRodada n) (p : List (Instrucao n))
    (s : List ℕ × List (No n)) :
    Fronteira418.ticks M.tm (pacoteLaco M p s) = p.length := by
  simp [pacoteLaco, GoalPNP.PolynomialFuelInput.pack, Fronteira418.ticks,
    List.filter_append]

/-- Os dados do pacote são exatamente a fita original marcada. -/
theorem pacoteLaco_data {n : ℕ} (M : MaquinaRodada n) (p : List (Instrucao n))
    (s : List ℕ × List (No n)) :
    (pacoteLaco M p s).filterMap id = (codigoRodada p s).map Sum.inl := by
  simp [pacoteLaco, GoalPNP.PolynomialFuelInput.pack, List.filterMap_append,
    List.filterMap_map]

/-- Preparação seguida da execução completa do laço. -/
noncomputable def lacoPacote_run {n : ℕ} (M : MaquinaRodada n)
    [Fintype (M.tm.Γ M.tm.k₁)] (p : List (Instrucao n)) (s : List ℕ × List (No n)) :
    StateTransition.EvalsToInTime
      (Fronteira418.machine M.tm .separador M.inputAlphabet.invFun (readOutRodada M)).step
      (Turing.initList (Fronteira418.machine M.tm .separador M.inputAlphabet.invFun
        (readOutRodada M)) (pacoteLaco M p s))
      (some (Turing.haltList
        (Fronteira418.machine M.tm .separador M.inputAlphabet.invFun (readOutRodada M))
        (List.map M.outputAlphabet.invFun (codigoRodada [] (executa p s)))))
      (relogioLaco M p.length (p, s) + (2 * (pacoteLaco M p s).length + 2)) := by
  let packed := pacoteLaco M p s
  have prep := Fronteira418.preparedOutputs M.tm .separador M.inputAlphabet.invFun
    (readOutRodada M) packed
  dsimp [packed] at prep
  rw [pacoteLaco_ticks, pacoteLaco_data] at prep
  have prep' : StateTransition.EvalsToInTime
      (Fronteira418.machine M.tm .separador M.inputAlphabet.invFun (readOutRodada M)).step
      (Turing.initList (Fronteira418.machine M.tm .separador M.inputAlphabet.invFun
        (readOutRodada M)) packed)
      (some (Fronteira418.entryLoop M.tm (combustivel M p.length)
        (List.map M.inputAlphabet.invFun (codigoRodada p s))))
      (2 * packed.length + 2) := by
    convert prep using 1
    all_goals simp [packed, combustivel, Fronteira418.readSymbol, Function.comp_def]
    all_goals rfl
  exact StateTransition.EvalsToInTime.trans _ _ _ _ _ _ prep' (lacoCompleto_run M p s)

/-- Quadrática usada na cota de tamanho dos estados. -/
noncomputable def estadoQuadratico : Polynomial ℕ := 3 * Polynomial.X ^ 2 + 7 * Polynomial.X + 2

/-- Forma polinomial do custo uniforme por volta do laço. -/
noncomputable def custoUniformePoly {n : ℕ} (M : MaquinaRodada n) : Polynomial ℕ :=
  M.time.comp estadoQuadratico + 2 * estadoQuadratico + 3

/-- Cota polinomial do relógio, contando no máximo X voltas úteis. -/
noncomputable def relogioPoly {n : ℕ} (M : MaquinaRodada n) : Polynomial ℕ :=
  (Polynomial.X + 1) * custoUniformePoly M + 1

/-- O custo polinomial avaliado em Q coincide com custoUniforme M Q. -/
theorem custoUniformePoly_eval {n : ℕ} (M : MaquinaRodada n) (X : ℕ) :
    (custoUniformePoly M).eval X = custoUniforme M (estadoQuadratico.eval X) := by
  simp [custoUniformePoly, custoUniforme, Polynomial.eval_add,
    Polynomial.eval_mul, Polynomial.eval_comp, Polynomial.eval_ofNat]

/-- Máquina polinomial completa: pacote inicial → estado final da execução pós-fixada. -/
noncomputable def lacoCompleto_computaEmTempoPolinomial {n : ℕ} (M : MaquinaRodada n)
    [Fintype (M.tm.Γ M.tm.k₁)] :
    Turing.TM2ComputableInPolyTime (fun q : EstadoLacoValido n => pacoteLaco M q.1.1 q.1.2) id
      (fun q => codigoRodada [] (executa q.1.1 q.1.2)) := by
  refine
    { tm := Fronteira418.machine M.tm .separador M.inputAlphabet.invFun (readOutRodada M)
      inputAlphabet := Equiv.refl _
      outputAlphabet := M.outputAlphabet
      time := 2 * Polynomial.X + 2 + relogioPoly M
      outputsFun := ?_ }
  intro q
  rcases q with ⟨⟨p, s⟩, hv⟩
  have run := lacoPacote_run M p s
  refine ⟨{ steps := run.toEvalsTo.steps, evals_in_steps := ?_ }, ?_⟩
  · simpa [pacoteLaco, Fronteira418.machine, GoalPNP.IgnoreCertificate.Cell] using
      run.toEvalsTo.evals_in_steps
  · have hclock := relogioLaco_le_quadratico M p.length p s hv
    have hlen : p.length ≤ (pacoteLaco M p s).length ∧
        (codigoRodada p s).length ≤ (pacoteLaco M p s).length := by
      simp [pacoteLaco, GoalPNP.PolynomialFuelInput.pack]
    have heval : (custoUniformePoly M).eval (codigoRodada p s).length ≤
        (custoUniformePoly M).eval (pacoteLaco M p s).length :=
      Turing.TM2Comp.Polynomial.eval_mono_nat hlen.2
    have hmul := Nat.mul_le_mul (Nat.add_le_add_right hlen.1 1) heval
    have hclock0 : relogioLaco M p.length (p, s) ≤
        (p.length + 1) * (custoUniformePoly M).eval (codigoRodada p s).length + 1 := by
      have h := hclock
      dsimp only at h
      have hQ : estadoQuadratico.eval (codigoRodada p s).length =
          3 * (codigoRodada p s).length ^ 2 + 7 * (codigoRodada p s).length + 2 := by
        simp [estadoQuadratico, Polynomial.eval_add, Polynomial.eval_mul,
          Polynomial.eval_pow, Polynomial.eval_X, Polynomial.eval_ofNat]
      rw [← hQ, ← custoUniformePoly_eval] at h
      exact h
    have hclock' : relogioLaco M p.length (p, s) ≤ (relogioPoly M).eval (pacoteLaco M p s).length := by
      have h := hclock0.trans (Nat.add_le_add_right hmul 1)
      simpa only [relogioPoly, Polynomial.eval_add, Polynomial.eval_mul, Polynomial.eval_X,
        Polynomial.eval_ofNat, Polynomial.eval_one] using h
    have hsteps := run.steps_le_m
    have hcost : relogioLaco M p.length (p, s) + (2 * (pacoteLaco M p s).length + 2) ≤
        (2 * Polynomial.X + 2 + relogioPoly M).eval (pacoteLaco M p s).length := by
      simp only [Polynomial.eval_add, Polynomial.eval_mul, Polynomial.eval_ofNat,
        Polynomial.eval_X]
      omega
    exact hsteps.trans hcost

/-- O estado vazio é válido para iniciar qualquer travessia pós-fixada. -/
theorem pilhaValida_vazia {n : ℕ} :
    PilhaValida ([] : List ℕ) ([] : List (No n)) := by
  intro i hi
  simp at hi

/-- Entrada inicial do laço especializada à travessia de um DAG. -/
def estadoInicialPosfix {n : ℕ} (d : Dag n) : EstadoLacoValido n :=
  ⟨(posfix d, ([], [])), pilhaValida_vazia⟩

/-- Leitura semântica de um estado final: uma única raiz é avaliada na tabela final. -/
def leituraEstadoFinal {n : ℕ} (x : Fin n → Bool)
    (s : List ℕ × List (No n)) : Option Bool :=
  match s with
  | ([i], t) => avaliaID t x (i + 1) i
  | _ => none

/-- A travessia pós-fixada lê no estado final exatamente o DAG de entrada. -/
theorem leituraEstadoFinal_posfix {n : ℕ} (d : Dag n) (x : Fin n → Bool) :
    leituraEstadoFinal x (executa (posfix d) ([], [])) = some (avalia x d) := by
  rw [executa_posfix]
  exact avaliaRaizInternada_correta d x

/-- O estado final da travessia do DAG plenamente eliminado decide SAT. -/
theorem leituraEstadoFinal_e_sat {n : ℕ} (f : CNF n) :
    leituraEstadoFinal (fun _ => false)
      (executa (posfix (eliminaListaCanonica (List.finRange n) (dagFormula f))) ([], [])) =
        some true ↔ SAT f := by
  rw [leituraEstadoFinal_posfix]
  simpa [decideDAGCanonica] using decideDAGCanonica_e_sat f

end TGLExt.LacoPosfixNaFita



namespace TGLExt.RespostaConstantePosfix

open TGLExt.ODAGDaEliminacao
open TGLExt.TraducaoTuring

/-- Todas as letras do DAG têm suas variáveis na lista fornecida. -/
def CobertoPor {n : ℕ} (is : List (Fin n)) : Dag n → Prop
  | .falso => True
  | .verdadeiro => True
  | .letra l => l.var ∈ is
  | .e a b => CobertoPor is a ∧ CobertoPor is b
  | .ou a b => CobertoPor is a ∧ CobertoPor is b

/-- Toda variável de um DAG de aridade n está em finRange n. -/
theorem coberto_finRange {n : ℕ} (d : Dag n) : CobertoPor (List.finRange n) d := by
  induction d with
  | falso | verdadeiro => trivial
  | letra l => simp [CobertoPor]
  | e a b iha ihb => exact ⟨iha, ihb⟩
  | ou a b iha ihb => exact ⟨iha, ihb⟩

/-- A conjunção canônica não introduz variáveis. -/
theorem coberto_eCanon {n : ℕ} {is : List (Fin n)} {a b : Dag n}
    (ha : CobertoPor is a) (hb : CobertoPor is b) : CobertoPor is (eCanon a b) := by
  cases a <;> cases b <;> simp_all [eCanon, CobertoPor] <;> split <;> simp_all [CobertoPor]

/-- A disjunção canônica não introduz variáveis. -/
theorem coberto_ouCanon {n : ℕ} {is : List (Fin n)} {a b : Dag n}
    (ha : CobertoPor is a) (hb : CobertoPor is b) : CobertoPor is (ouCanon a b) := by
  cases a <;> cases b <;> simp_all [ouCanon, CobertoPor] <;> split <;> simp_all [CobertoPor]

/-- Canonicalizar não introduz variáveis. -/
theorem coberto_canon {n : ℕ} {is : List (Fin n)} (d : Dag n)
    (h : CobertoPor is d) : CobertoPor is (canon d) := by
  induction d with
  | falso | verdadeiro => trivial
  | letra l => exact h
  | e a b iha ihb => exact coberto_eCanon (iha h.1) (ihb h.2)
  | ou a b iha ihb => exact coberto_ouCanon (iha h.1) (ihb h.2)

/-- Restringir a primeira variável remove essa variável da cobertura. -/
theorem coberto_restringe {n : ℕ} (i : Fin n) (b : Bool) (d : Dag n) (is : List (Fin n))
    (h : CobertoPor (i :: is) d) : CobertoPor is (restringe i b d) := by
  induction d with
  | falso | verdadeiro => trivial
  | letra l =>
      have hl : l.var = i ∨ l.var ∈ is := by simpa [CobertoPor] using h
      by_cases hi : l.var = i
      · simp only [restringe, hi, if_true]
        split <;> trivial
      · have hmem : l.var ∈ is := hl.resolve_left hi
        simp [restringe, hi, CobertoPor, hmem]
  | e a c iha ihc => exact ⟨iha h.1, ihc h.2⟩
  | ou a c iha ihc => exact ⟨iha h.1, ihc h.2⟩

/-- Eliminar a primeira variável remove essa variável da cobertura. -/
theorem coberto_elimina {n : ℕ} (i : Fin n) (d : Dag n) (is : List (Fin n))
    (h : CobertoPor (i :: is) d) : CobertoPor is (elimina i d) := by
  exact ⟨coberto_restringe i false d is h, coberto_restringe i true d is h⟩

/-- Ao fim da lista, nenhuma variável resta no DAG canonicalizado. -/
theorem coberto_eliminaListaCanonica {n : ℕ} (is : List (Fin n)) (d : Dag n)
    (h : CobertoPor is d) : CobertoPor [] (eliminaListaCanonica is d) := by
  induction is generalizing d with
  | nil => exact h
  | cons i is ih =>
      apply ih
      exact coberto_canon _ (coberto_elimina i d is h)

/-- Um DAG sem variáveis canonicaliza para uma das duas constantes. -/
theorem canon_coberto_nil_const {n : ℕ} (d : Dag n) (h : CobertoPor [] d) :
    canon d = .falso ∨ canon d = .verdadeiro := by
  induction d with
  | falso => exact Or.inl rfl
  | verdadeiro => exact Or.inr rfl
  | letra l => simp [CobertoPor] at h
  | e a b iha ihb =>
      rcases iha h.1 with ha | ha <;> rcases ihb h.2 with hb | hb <;>
        simp [canon, eCanon, ha, hb]
  | ou a b iha ihb =>
      rcases iha h.1 with ha | ha <;> rcases ihb h.2 with hb | hb <;>
        simp [canon, ouCanon, ha, hb]

/-- DAG de resposta: uma última canonicalização também trata o caso sem variáveis. -/
def dagResposta {n : ℕ} (f : CNF n) : Dag n :=
  canon (eliminaListaCanonica (List.finRange n) (dagFormula f))

/-- A resposta final é literalmente falso ou verdadeiro. -/
theorem dagResposta_const {n : ℕ} (f : CNF n) :
    dagResposta f = .falso ∨ dagResposta f = .verdadeiro := by
  unfold dagResposta
  apply canon_coberto_nil_const
  exact coberto_eliminaListaCanonica _ _ (coberto_finRange _)

/-- Bit denotado por um nó constante; os demais casos são falsos por totalidade. -/
def bitDoNo {n : ℕ} : No n → Bool
  | .verdadeiro => true
  | _ => false

/-- Bit lido no nó apontado pela raiz do interning vazio. -/
def bitRaizInternada {n : ℕ} (d : Dag n) : Bool :=
  match (internoDAG d []).1[(internoDAG d []).2]? with
  | some no => bitDoNo no
  | none => false

/-- O bit da raiz da resposta final é exatamente o decisor canônico. -/
theorem bitRaizInternada_dagResposta {n : ℕ} (f : CNF n) :
    bitRaizInternada (dagResposta f) = decideDAGCanonica f := by
  have hval : avalia (fun _ => false) (dagResposta f) = decideDAGCanonica f := by
    simp [dagResposta, decideDAGCanonica, avalia_canon]
  unfold bitRaizInternada
  rw [internoDAG_getElem?]
  rcases dagResposta_const f with h | h
  · rw [h] at hval ⊢
    simpa [noDaRaiz, bitDoNo, avalia] using hval
  · rw [h] at hval ⊢
    simpa [noDaRaiz, bitDoNo, avalia] using hval

/-- O nó-raiz da tabela final fornece um bit que decide SAT. -/
theorem bitRaizInternada_e_sat {n : ℕ} (f : CNF n) :
    bitRaizInternada (dagResposta f) = true ↔ SAT f := by
  rw [bitRaizInternada_dagResposta]
  exact decideDAGCanonica_e_sat f

end TGLExt.RespostaConstantePosfix



namespace TGLExt.RespostaConstantePosfix

open CLRS.Chapter34
open TGLExt.ODAGDaEliminacao
open TGLExt.TraducaoTuring
open TGLExt.PostfixDAGNaFita
open TGLExt.RodadaPosfixNaFita
open TGLExt.EstadoPosfixNaFita

/-- Depois da resposta constante, a pilha contém só 0 e a tabela só o nó da resposta. -/
theorem executa_dagResposta {n : ℕ} (f : CNF n) :
    executa (posfix (dagResposta f)) ([], []) =
      if decideDAGCanonica f then
        ([0], [No.verdadeiro (n := n)])
      else
        ([0], [No.falso (n := n)]) := by
  rw [executa_posfix]
  have hval : avalia (fun _ => false) (dagResposta f) = decideDAGCanonica f := by
    simp [dagResposta, decideDAGCanonica, avalia_canon]
  rcases dagResposta_const f with h | h
  · have hv := hval
    rw [h] at hv
    simp only [avalia] at hv
    rw [h, ← hv]
    rfl
  · have hv := hval
    rw [h] at hv
    simp only [avalia] at hv
    rw [h, ← hv]
    rfl

/-- As únicas duas fitas finais da resposta: seis símbolos, com o bit no quinto. -/
def fitaResposta (b : Bool) : List (TM2ProcuraCodigos.Simbolo CircuitSym) :=
  [.separador, .dado .endMark, .fimRegistro, .separador,
    .dado (if b then .constTrueMark else .constFalseMark), .fimRegistro]

/-- A fita produzida pelo laço sobre a resposta é exatamente a fita booleana de seis símbolos. -/
theorem codigoRodada_dagResposta {n : ℕ} (f : CNF n) :
    codigoRodada [] (executa (posfix (dagResposta f)) ([], [])) =
      fitaResposta (decideDAGCanonica f) := by
  rw [executa_dagResposta]
  cases h : decideDAGCanonica f <;>
    simp [fitaResposta, codigoRodada, codigoEstado, codigoPilha,
      PosfixTabelaNaFita.encodePosfixTabela, TM2ProcuraCodigos.codigoTabela,
      TM2ProcuraCodigos.codigoLinha, TM2ProcuraNo.encodeNo, encNat]

/-- Reconhece o único dado que representa a resposta verdadeira. -/
def ehSimboloVerdadeiro : TM2ProcuraCodigos.Simbolo CircuitSym → Bool
  | .dado .constTrueMark => true
  | _ => false

/-- Leitura total do quinto símbolo: só constTrueMark nessa posição produz verdadeiro. -/
def bitDaFitaResposta (xs : List (TM2ProcuraCodigos.Simbolo CircuitSym)) : Bool :=
  match xs with
  | _ :: _ :: _ :: _ :: s :: _ => ehSimboloVerdadeiro s
  | _ => false

/-- A leitura do quinto símbolo recupera o bit da fita de resposta. -/
theorem bitDaFitaResposta_fita (b : Bool) : bitDaFitaResposta (fitaResposta b) = b := by
  cases b <;> rfl

/-- O leitor da fita final produz exatamente o bit do decisor canônico. -/
theorem bitDaFitaResposta_dagResposta {n : ℕ} (f : CNF n) :
    bitDaFitaResposta (codigoRodada [] (executa (posfix (dagResposta f)) ([], []))) =
      decideDAGCanonica f := by
  rw [codigoRodada_dagResposta, bitDaFitaResposta_fita]

/-- O quinto símbolo da fita final decide SAT. -/
theorem bitDaFitaResposta_e_sat {n : ℕ} (f : CNF n) :
    bitDaFitaResposta (codigoRodada [] (executa (posfix (dagResposta f)) ([], []))) = true ↔
      SAT f := by
  rw [bitDaFitaResposta_dagResposta]
  exact decideDAGCanonica_e_sat f

end TGLExt.RespostaConstantePosfix



namespace TGLExt.LeitorRespostaNaFita

open StateTransition
open CLRS.Chapter34
open CLRS.Chapter34.Turing.PolyBuilder
open TGLExt.RespostaConstantePosfix

/-- Rótulos do leitor: quatro descartes, leitura do quinto, emissão e parada. -/
inductive Rotulo where
  | p0 | p1 | p2 | p3 | le | emite (b : Bool) | descarta | fim
  deriving DecidableEq, Fintype

/-- Programa total do leitor da resposta. Fitas curtas emitem falso. -/
noncomputable def programa : Program (TM2ProcuraCodigos.Simbolo CircuitSym) Bool where
  Label := Rotulo
  main := .p0
  op
    | .p0 => .popInput (.emite false) fun _ => .p1
    | .p1 => .popInput (.emite false) fun _ => .p2
    | .p2 => .popInput (.emite false) fun _ => .p3
    | .p3 => .popInput (.emite false) fun _ => .le
    | .le => .popInput (.emite false) fun s => .emite (ehSimboloVerdadeiro s)
    | .emite b => .pushOutput b .descarta
    | .descarta => .popInput .fim fun _ => .descarta
    | .fim => .halt

/-- Configuração do programa com entrada, saída e buffer explícitos. -/
noncomputable def cfg (rotulo : Rotulo) (entrada : List (TM2ProcuraCodigos.Simbolo CircuitSym))
    (saida : List Bool := []) (buffer : Option (TM2ProcuraCodigos.Simbolo CircuitSym) := none) :
    BuilderCfg programa :=
  { initialCfg programa entrada with
    label := some rotulo
    buffer₁ := buffer
    output := saida }

private theorem comporLeitor {α : Type} (F : Option α → Option α) {n m : ℕ} {x y z : Option α}
    (hxy : F^[n] x = y) (hyz : F^[m] y = z) : F^[m + n] x = z := by
  rw [Function.iterate_add_apply, hxy, hyz]

/-- A drenagem consome a cauda e chega ao rótulo final. -/
private theorem descarta_eval (resto : List (TM2ProcuraCodigos.Simbolo CircuitSym))
    (saida : List Bool) (buffer : Option (TM2ProcuraCodigos.Simbolo CircuitSym)) :
    (flip Option.bind (step programa))^[resto.length + 1]
      (some (cfg .descarta resto saida buffer)) = some (cfg .fim [] saida) := by
  induction resto generalizing buffer with
  | nil => rfl
  | cons a resto ih =>
      rw [show (a :: resto).length + 1 = (resto.length + 1) + 1 by simp,
        Function.iterate_succ_apply]
      exact ih (some a)

/-- Sete passos mais a drenagem da cauda; entradas curtas param ao esgotar a entrada. -/
def passosLeitor (xs : List (TM2ProcuraCodigos.Simbolo CircuitSym)) : ℕ :=
  match xs with
  | _ :: _ :: _ :: _ :: _ :: rest => rest.length + 8
  | _ => xs.length + 4

/-- Toda entrada para com o bit especificado e o número explícito de passos. -/
def leitorResposta_run (xs : List (TM2ProcuraCodigos.Simbolo CircuitSym)) :
    EvalsToInTime (step programa) (initialCfg programa xs)
      (some (haltCfg programa [bitDaFitaResposta xs])) (passosLeitor xs) := by
  cases xs with
  | nil =>
      simp only [passosLeitor, List.length_nil, Nat.zero_add]
      exact ⟨⟨_, by rfl⟩, le_rfl⟩
  | cons a xs =>
      cases xs with
      | nil =>
          simp only [passosLeitor, List.length_cons, List.length_nil]
          exact ⟨⟨_, by rfl⟩, le_rfl⟩
      | cons b xs =>
          cases xs with
          | nil =>
              simp only [passosLeitor, List.length_cons, List.length_nil]
              exact ⟨⟨_, by rfl⟩, le_rfl⟩
          | cons c xs =>
              cases xs with
              | nil =>
                  simp only [passosLeitor, List.length_cons, List.length_nil]
                  exact ⟨⟨_, by rfl⟩, le_rfl⟩
              | cons d xs =>
                  cases xs with
                  | nil =>
                      simp only [passosLeitor, List.length_cons, List.length_nil]
                      exact ⟨⟨_, by rfl⟩, le_rfl⟩
                  | cons e rest =>
                      simp only [passosLeitor]
                      have h1 : (flip Option.bind (step programa))^[5]
                          (some (initialCfg programa (a :: b :: c :: d :: e :: rest))) =
                        some (cfg (.emite (ehSimboloVerdadeiro e)) rest [] (some e)) := by rfl
                      have h2 : (flip Option.bind (step programa))^[1]
                          (some (cfg (.emite (ehSimboloVerdadeiro e)) rest [] (some e))) =
                        some (cfg .descarta rest [ehSimboloVerdadeiro e] (some e)) := by rfl
                      have hD := descarta_eval rest [ehSimboloVerdadeiro e] (some e)
                      have h4 : (flip Option.bind (step programa))^[1]
                          (some (cfg .fim [] [ehSimboloVerdadeiro e])) =
                        some (haltCfg programa [ehSimboloVerdadeiro e]) := by rfl
                      have h12 := comporLeitor (flip Option.bind (step programa)) h1 h2
                      have h12D := comporLeitor (flip Option.bind (step programa)) h12 hD
                      have hAll := comporLeitor (flip Option.bind (step programa)) h12D h4
                      have htempo : 1 + (rest.length + 1 + (1 + 5)) = rest.length + 8 := by omega
                      rw [← htempo]
                      refine ⟨⟨_, ?_⟩, le_rfl⟩
                      simpa [cfg, initialCfg, programa, bitDaFitaResposta] using hAll

/-- O relógio do leitor é dominado pelo comprimento da entrada mais quatro. -/
theorem passosLeitor_le (xs : List (TM2ProcuraCodigos.Simbolo CircuitSym)) :
    passosLeitor xs ≤ xs.length + 5 := by
  cases xs with
  | nil => simp [passosLeitor]
  | cons a xs =>
      cases xs with
      | nil => simp [passosLeitor]
      | cons b xs =>
          cases xs with
          | nil => simp [passosLeitor]
          | cons c xs =>
              cases xs with
              | nil => simp [passosLeitor]
              | cons d xs =>
                  cases xs <;> simp [passosLeitor]

/-- O leitor físico da resposta é uma TM2 de tempo linear. -/
noncomputable def leitorResposta_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime id Turing.TM2Comp.boolEncoding bitDaFitaResposta := by
  let tempo : Polynomial ℕ := Polynomial.X + 5
  refine
    { tm := compile programa
      inputAlphabet := Equiv.refl _
      outputAlphabet := Equiv.refl _
      time := tempo
      outputsFun := ?_ }
  intro xs
  have hrun := leitorResposta_run xs
  have hm := passosLeitor_le xs
  have h := compile_evalsToInTime programa hrun
  simp only [compile, Equiv.refl]
  simp only [List.map_id]
  have hcompiled : Turing.TM2OutputsInTime (compile programa) xs
      (some [bitDaFitaResposta xs]) (passosLeitor xs) := by
    unfold Turing.TM2OutputsInTime
    simp only [Option.map_some]
    rw [← encodeCfg_initialCfg, ← encodeCfg_haltCfg]
    exact h
  refine ⟨hcompiled.toEvalsTo, hcompiled.steps_le_m.trans ?_⟩
  simpa [tempo, Turing.TM2Comp.boolEncoding, Polynomial.eval_add, Polynomial.eval_X] using hm

end TGLExt.LeitorRespostaNaFita



namespace TGLExt.DecisorLacoNaFita

open CLRS.Chapter34
open TGLExt.ODAGDaEliminacao
open TGLExt.TraducaoTuring
open TGLExt.PostfixDAGNaFita
open TGLExt.RodadaPosfixNaFita
open TGLExt.LacoPosfixNaFita
open TGLExt.RespostaConstantePosfix
open TGLExt.LeitorRespostaNaFita

/-- Laço completo seguido do leitor: uma única TM2 polinomial produz o bit do estado final. -/
noncomputable def decisorLaco_computaEmTempoPolinomial {n : ℕ} (M : MaquinaRodada n)
    [Fintype (M.tm.Γ M.tm.k₁)] :
    Turing.TM2ComputableInPolyTime
      (fun q : EstadoLacoValido n => pacoteLaco M q.1.1 q.1.2)
      Turing.TM2Comp.boolEncoding
      (fun q => bitDaFitaResposta (codigoRodada [] (executa q.1.1 q.1.2))) := by
  let total := Classical.choice
    (Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch
      (lacoCompleto_computaEmTempoPolinomial M) leitorResposta_computaEmTempoPolinomial)
  simpa only [Function.comp_def] using total

/-- Na travessia da resposta, a função da máquina composta é exatamente o decisor canônico. -/
theorem decisorLaco_funcao_dagResposta {n : ℕ} (M : MaquinaRodada n)
    [Fintype (M.tm.Γ M.tm.k₁)] (f : CNF n) :
    (fun q : EstadoLacoValido n =>
      bitDaFitaResposta (codigoRodada [] (executa q.1.1 q.1.2)))
      (estadoInicialPosfix (dagResposta f)) = decideDAGCanonica f := by
  exact bitDaFitaResposta_dagResposta f

/-- Execução concreta da máquina composta na resposta: o bit emitido é o decisor canônico. -/
def decisorLaco_outputs_dagResposta {n : ℕ} (M : MaquinaRodada n)
    [Fintype (M.tm.Γ M.tm.k₁)] (f : CNF n) :
    let D := decisorLaco_computaEmTempoPolinomial M
    Turing.TM2OutputsInTime D.tm
      (List.map D.inputAlphabet.invFun (pacoteLaco M (posfix (dagResposta f)) ([], [])))
      (some (List.map D.outputAlphabet.invFun
        (Turing.TM2Comp.boolEncoding (decideDAGCanonica f))))
      (D.time.eval (pacoteLaco M (posfix (dagResposta f)) ([], [])).length) := by
  let D := decisorLaco_computaEmTempoPolinomial M
  have h := D.outputsFun (estadoInicialPosfix (dagResposta f))
  simpa only [estadoInicialPosfix, bitDaFitaResposta_dagResposta] using h

end TGLExt.DecisorLacoNaFita



namespace TGLExt.LacoLinearPosfixNaFita

open CLRS.Chapter34
open TGLExt.ODAGDaEliminacao
open TGLExt.PostfixDAGNaFita
open TGLExt.RodadaPosfixNaFita
open TGLExt.LacoPosfixNaFita

/-- Uma volta com programa vazio não altera o estado. -/
theorem avanca_vazio {n : ℕ} (s : List ℕ × List (No n)) : avanca ([], s) = ([], s) := by
  rfl

/-- Qualquer número de avanços preserva o estado de programa vazio. -/
theorem avanca_itera_vazio {n : ℕ} (k : ℕ) (s : List ℕ × List (No n)) :
    avanca^[k] ([], s) = ([], s) := by
  induction k with
  | zero => rfl
  | succ k ih => rw [Function.iterate_succ_apply, avanca_vazio, ih]

/-- Todas as voltas além do comprimento do programa são inertes. -/
theorem avanca_itera_ge_length {n : ℕ} (p : List (Instrucao n))
    (s : List ℕ × List (No n)) (k : ℕ) (hk : p.length ≤ k) :
    avanca^[k] (p, s) = ([], executa p s) := by
  obtain ⟨d, rfl⟩ := Nat.exists_eq_add_of_le hk
  rw [Nat.add_comm p.length d, Function.iterate_add_apply,
    avanca_itera_length, avanca_itera_vazio]

/-- O laço pode receber combustível excedente sem mudar o resultado. -/
noncomputable def lacoExcedente_run {n : ℕ} (M : MaquinaRodada n)
    [Fintype (M.tm.Γ M.tm.k₁)] (k : ℕ) (p : List (Instrucao n))
    (s : List ℕ × List (No n)) (hk : p.length ≤ k + 1) :
    StateTransition.EvalsToInTime
      (Fronteira418.machine M.tm .separador M.inputAlphabet.invFun (readOutRodada M)).step
      (Fronteira418.entryLoop M.tm (combustivel M k)
        (List.map M.inputAlphabet.invFun (codigoRodada p s)))
      (some (Turing.haltList
        (Fronteira418.machine M.tm .separador M.inputAlphabet.invFun (readOutRodada M))
        (List.map M.outputAlphabet.invFun (codigoRodada [] (executa p s)))))
      (relogioLaco M k (p, s)) := by
  have run := laco_run M k (p, s)
  rw [avanca_itera_ge_length p s (k + 1) hk] at run
  exact run

/-- Pacote alternativo: uma marca por símbolo da fita inicial, escrito pelo writer X. -/
def pacoteLacoLinear {n : ℕ} (M : MaquinaRodada n) (p : List (Instrucao n))
    (s : List ℕ × List (No n)) : List (Option (Sum (TM2ProcuraCodigos.Simbolo CircuitSym) (M.tm.Γ M.tm.k₁))) :=
  GoalPNP.PolynomialFuelInput.pack Polynomial.X ((codigoRodada p s).map Sum.inl)

/-- O pacote linear tem exatamente o comprimento da fita inicial em marcas. -/
theorem pacoteLacoLinear_ticks {n : ℕ} (M : MaquinaRodada n) (p : List (Instrucao n))
    (s : List ℕ × List (No n)) :
    Fronteira418.ticks M.tm (pacoteLacoLinear M p s) = (codigoRodada p s).length := by
  simp [pacoteLacoLinear, GoalPNP.PolynomialFuelInput.pack, Fronteira418.ticks,
    List.filter_append]

/-- Os dados do pacote linear são a fita original marcada. -/
theorem pacoteLacoLinear_data {n : ℕ} (M : MaquinaRodada n) (p : List (Instrucao n))
    (s : List ℕ × List (No n)) :
    (pacoteLacoLinear M p s).filterMap id = (codigoRodada p s).map Sum.inl := by
  simp [pacoteLacoLinear, GoalPNP.PolynomialFuelInput.pack, List.filterMap_append,
    List.filterMap_map]

end TGLExt.LacoLinearPosfixNaFita



namespace TGLExt.LacoLinearPosfixNaFita

open StateTransition
open CLRS.Chapter34
open CLRS.Chapter34.Turing.PolyBuilder
open TGLExt.ODAGDaEliminacao
open TGLExt.PostfixDAGNaFita
open TGLExt.RodadaPosfixNaFita
open TGLExt.LacoPosfixNaFita
open TGLExt.InvarianteLacoPosfix

/-- Cada instrução ocupa ao menos um registro físico na fita inicial. -/
theorem length_le_codigoRodada {n : ℕ} (p : List (Instrucao n))
    (s : List ℕ × List (No n)) : p.length ≤ (codigoRodada p s).length := by
  have h := PosfixTabelaNaFita.length_le_codigoTabela (p.map encodeInstrucao)
  simp only [List.length_map] at h
  have h' : p.length ≤ (PosfixTabelaNaFita.encodePosfixTabela p).length := by
    simpa [PosfixTabelaNaFita.encodePosfixTabela] using h
  simp only [codigoRodada, List.length_append, List.length_cons]
  omega

/-- Preparação do pacote linear seguida do laço com voltas excedentes. -/
noncomputable def lacoLinearPacote_run {n : ℕ} (M : MaquinaRodada n)
    [Fintype (M.tm.Γ M.tm.k₁)] (p : List (Instrucao n)) (s : List ℕ × List (No n)) :
    StateTransition.EvalsToInTime
      (Fronteira418.machine M.tm .separador M.inputAlphabet.invFun (readOutRodada M)).step
      (Turing.initList (Fronteira418.machine M.tm .separador M.inputAlphabet.invFun
        (readOutRodada M)) (pacoteLacoLinear M p s))
      (some (Turing.haltList
        (Fronteira418.machine M.tm .separador M.inputAlphabet.invFun (readOutRodada M))
        (List.map M.outputAlphabet.invFun (codigoRodada [] (executa p s)))))
      (relogioLaco M (codigoRodada p s).length (p, s) +
        (2 * (pacoteLacoLinear M p s).length + 2)) := by
  let packed := pacoteLacoLinear M p s
  have prep := Fronteira418.preparedOutputs M.tm .separador M.inputAlphabet.invFun
    (readOutRodada M) packed
  dsimp [packed] at prep
  rw [pacoteLacoLinear_ticks, pacoteLacoLinear_data] at prep
  have prep' : StateTransition.EvalsToInTime
      (Fronteira418.machine M.tm .separador M.inputAlphabet.invFun (readOutRodada M)).step
      (Turing.initList (Fronteira418.machine M.tm .separador M.inputAlphabet.invFun
        (readOutRodada M)) packed)
      (some (Fronteira418.entryLoop M.tm (combustivel M (codigoRodada p s).length)
        (List.map M.inputAlphabet.invFun (codigoRodada p s))))
      (2 * packed.length + 2) := by
    convert prep using 1
    all_goals simp [packed, combustivel, Fronteira418.readSymbol, Function.comp_def]
    all_goals rfl
  have hk : p.length ≤ (codigoRodada p s).length + 1 := by
    have h := length_le_codigoRodada p s
    omega
  exact StateTransition.EvalsToInTime.trans _ _ _ _ _ _ prep'
    (lacoExcedente_run M (codigoRodada p s).length p s hk)

/-- O laço linear inteiro é polinomial no pacote gerado pelo writer X. -/
noncomputable def lacoLinear_computaEmTempoPolinomial {n : ℕ} (M : MaquinaRodada n)
    [Fintype (M.tm.Γ M.tm.k₁)] :
    Turing.TM2ComputableInPolyTime
      (fun q : EstadoLacoValido n => pacoteLacoLinear M q.1.1 q.1.2) id
      (fun q => codigoRodada [] (executa q.1.1 q.1.2)) := by
  refine
    { tm := Fronteira418.machine M.tm .separador M.inputAlphabet.invFun (readOutRodada M)
      inputAlphabet := Equiv.refl _
      outputAlphabet := M.outputAlphabet
      time := 2 * Polynomial.X + 2 + relogioPoly M
      outputsFun := ?_ }
  intro q
  rcases q with ⟨⟨p, s⟩, hv⟩
  have run := lacoLinearPacote_run M p s
  refine ⟨{ steps := run.toEvalsTo.steps, evals_in_steps := ?_ }, ?_⟩
  · simpa [pacoteLacoLinear, Fronteira418.machine, GoalPNP.IgnoreCertificate.Cell] using
      run.toEvalsTo.evals_in_steps
  · have hclock := relogioLaco_le_quadratico M (codigoRodada p s).length p s hv
    have hlen : (codigoRodada p s).length ≤ (pacoteLacoLinear M p s).length := by
      simp [pacoteLacoLinear, GoalPNP.PolynomialFuelInput.pack]
    have heval : (custoUniformePoly M).eval (codigoRodada p s).length ≤
        (custoUniformePoly M).eval (pacoteLacoLinear M p s).length :=
      Turing.TM2Comp.Polynomial.eval_mono_nat hlen
    have hmul := Nat.mul_le_mul (Nat.add_le_add_right hlen 1) heval
    have hclock0 : relogioLaco M (codigoRodada p s).length (p, s) ≤
        ((codigoRodada p s).length + 1) *
          (custoUniformePoly M).eval (codigoRodada p s).length + 1 := by
      have h := hclock
      dsimp only at h
      have hQ : estadoQuadratico.eval (codigoRodada p s).length =
          3 * (codigoRodada p s).length ^ 2 + 7 * (codigoRodada p s).length + 2 := by
        simp [estadoQuadratico, Polynomial.eval_add, Polynomial.eval_mul,
          Polynomial.eval_pow, Polynomial.eval_X, Polynomial.eval_ofNat]
      rw [← hQ, ← custoUniformePoly_eval] at h
      exact h
    have hclock' : relogioLaco M (codigoRodada p s).length (p, s) ≤
        (relogioPoly M).eval (pacoteLacoLinear M p s).length := by
      have h := hclock0.trans (Nat.add_le_add_right hmul 1)
      simpa only [relogioPoly, Polynomial.eval_add, Polynomial.eval_mul, Polynomial.eval_X,
        Polynomial.eval_ofNat, Polynomial.eval_one] using h
    have hsteps := run.steps_le_m
    have hcost : relogioLaco M (codigoRodada p s).length (p, s) +
        (2 * (pacoteLacoLinear M p s).length + 2) ≤
        (2 * Polynomial.X + 2 + relogioPoly M).eval (pacoteLacoLinear M p s).length := by
      simp only [Polynomial.eval_add, Polynomial.eval_mul, Polynomial.eval_ofNat,
        Polynomial.eval_X]
      omega
    exact hsteps.trans hcost

end TGLExt.LacoLinearPosfixNaFita



namespace TGLExt.PreparadorLinearPosfixNaFita

open CLRS.Chapter34
open CLRS.Chapter34.Turing.PolyBuilder
open TGLExt.ODAGDaEliminacao
open TGLExt.PostfixDAGNaFita
open TGLExt.RodadaPosfixNaFita
open TGLExt.LacoPosfixNaFita
open TGLExt.LacoLinearPosfixNaFita
open TGLExt.RespostaConstantePosfix
open TGLExt.LeitorRespostaNaFita

/-- Marca cada símbolo da fita inicial como dado do pacote. -/
noncomputable def entradaMarcada {n : ℕ} (M : MaquinaRodada n)
    [Fintype (M.tm.Γ M.tm.k₁)] :
    Turing.TM2ComputableInPolyTime
      (fun q : EstadoLacoValido n => codigoRodada q.1.1 q.1.2) id
      (fun q => (codigoRodada q.1.1 q.1.2).map
        (Sum.inl : TM2ProcuraCodigos.Simbolo CircuitSym →
          Sum (TM2ProcuraCodigos.Simbolo CircuitSym) (M.tm.Γ M.tm.k₁))) := by
  let E := listMap_computableInPolyTime
    (Sum.inl : TM2ProcuraCodigos.Simbolo CircuitSym →
      Sum (TM2ProcuraCodigos.Simbolo CircuitSym) (M.tm.Γ M.tm.k₁))
  exact
    { tm := E.tm
      inputAlphabet := E.inputAlphabet
      outputAlphabet := E.outputAlphabet
      time := E.time
      outputsFun := fun q => by
        simpa only [id_eq] using E.outputsFun (codigoRodada q.1.1 q.1.2) }

/-- A fita inicial é transformada no pacote linear pelo writer X verificado. -/
noncomputable def empacotadorLinear {n : ℕ} (M : MaquinaRodada n)
    [Fintype (M.tm.Γ M.tm.k₁)] :
    Turing.TM2ComputableInPolyTime
      (fun q : EstadoLacoValido n => codigoRodada q.1.1 q.1.2)
      (fun q : EstadoLacoValido n => pacoteLacoLinear M q.1.1 q.1.2) id := by
  let W := GoalPNP.PolynomialFuelInput.writer
    (Sum (TM2ProcuraCodigos.Simbolo CircuitSym) (M.tm.Γ M.tm.k₁)) Polynomial.X
  let C := Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch (entradaMarcada M) W
  let M0 : Turing.TM2ComputableInPolyTime
      (fun q : EstadoLacoValido n => codigoRodada q.1.1 q.1.2) id
      (GoalPNP.PolynomialFuelInput.pack Polynomial.X ∘
        fun q => (codigoRodada q.1.1 q.1.2).map Sum.inl) := Classical.choice C
  exact
    { tm := M0.tm
      inputAlphabet := M0.inputAlphabet
      outputAlphabet := M0.outputAlphabet
      time := M0.time
      outputsFun := fun q => by
        simpa only [pacoteLacoLinear, Function.comp_apply, id_eq] using M0.outputsFun q }

/-- Preparador, laço e leitor: da fita inicial válida diretamente ao bit. -/
noncomputable def decisorDesdeCodigo_computaEmTempoPolinomial {n : ℕ} (M : MaquinaRodada n)
    [Fintype (M.tm.Γ M.tm.k₁)] :
    Turing.TM2ComputableInPolyTime
      (fun q : EstadoLacoValido n => codigoRodada q.1.1 q.1.2)
      Turing.TM2Comp.boolEncoding
      (fun q => bitDaFitaResposta (codigoRodada [] (executa q.1.1 q.1.2))) := by
  let preparado := empacotadorLinear M
  let executaLaco := Classical.choice
    (Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch preparado
      (lacoLinear_computaEmTempoPolinomial M))
  let total := Classical.choice
    (Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch executaLaco
      leitorResposta_computaEmTempoPolinomial)
  simpa only [Function.comp_def, id_eq] using total

/-- Na resposta constante, a máquina desde o código inicial calcula o decisor canônico. -/
theorem decisorDesdeCodigo_dagResposta {n : ℕ} (M : MaquinaRodada n)
    [Fintype (M.tm.Γ M.tm.k₁)] (f : TGLExt.TraducaoTuring.CNF n) :
    (fun q : EstadoLacoValido n =>
      bitDaFitaResposta (codigoRodada [] (executa q.1.1 q.1.2)))
      (estadoInicialPosfix (dagResposta f)) = decideDAGCanonica f := by
  exact bitDaFitaResposta_dagResposta f

end TGLExt.PreparadorLinearPosfixNaFita



namespace TGLExt.DagParaCodigoInicial

open StateTransition
open CLRS.Chapter34
open CLRS.Chapter34.Turing.PolyBuilder
open TGLExt.ODAGDaEliminacao
open TGLExt.PostfixDAGNaFita
open TGLExt.PosfixTabelaNaFita
open TGLExt.EstadoPosfixNaFita
open TGLExt.RodadaPosfixNaFita
open TGLExt.LacoPosfixNaFita
open TGLExt.LacoLinearPosfixNaFita
open TGLExt.RespostaConstantePosfix
open TGLExt.LeitorRespostaNaFita
open TGLExt.PreparadorLinearPosfixNaFita

/-- Controle do acréscimo de dois separadores ao fim da entrada. -/
inductive Rotulo where
  | copia | sep1 | sep2 | emite | emiteNo (s : TM2ProcuraCodigos.Simbolo CircuitSym) | fim
  deriving DecidableEq, Fintype

/-- Estaciona a entrada, escreve os separadores e restaura a entrada antes deles. -/
noncomputable def programa : Program (TM2ProcuraCodigos.Simbolo CircuitSym)
    (TM2ProcuraCodigos.Simbolo CircuitSym) where
  Label := Rotulo
  main := .copia
  op
    | .copia => .moveInputWork₁ .sep1 fun _ => .copia
    | .sep1 => .pushOutput .separador .sep2
    | .sep2 => .pushOutput .separador .emite
    | .emite => .popWork₁ .fim fun s => .emiteNo s
    | .emiteNo s => .pushOutput s .emite
    | .fim => .halt

noncomputable def cfg (rotulo : Rotulo) (entrada : List (TM2ProcuraCodigos.Simbolo CircuitSym))
    (trabalho : List (TM2ProcuraCodigos.Simbolo CircuitSym) := [])
    (saida : List (TM2ProcuraCodigos.Simbolo CircuitSym) := [])
    (buffer : Option (TM2ProcuraCodigos.Simbolo CircuitSym) := none) : BuilderCfg programa :=
  { initialCfg programa entrada with
    label := some rotulo
    buffer₁ := buffer
    work₁ := trabalho
    output := saida }

private theorem copia_eval (entrada trabalho saida : List (TM2ProcuraCodigos.Simbolo CircuitSym))
    (buffer : Option (TM2ProcuraCodigos.Simbolo CircuitSym)) :
    (flip Option.bind (step programa))^[entrada.length + 1]
      (some (cfg .copia entrada trabalho saida buffer)) =
    some (cfg .sep1 [] (entrada.reverse ++ trabalho) saida) := by
  induction entrada generalizing trabalho buffer with
  | nil => rfl
  | cons a entrada ih =>
      rw [show (a :: entrada).length + 1 = (entrada.length + 1) + 1 by simp,
        Function.iterate_succ_apply]
      change (flip Option.bind (step programa))^[entrada.length + 1]
        (some (cfg .copia entrada (a :: trabalho) saida (some a))) = _
      simpa [List.reverse_cons, List.append_assoc] using ih (a :: trabalho) (some a)

private theorem emite_eval (trabalho saida : List (TM2ProcuraCodigos.Simbolo CircuitSym))
    (buffer : Option (TM2ProcuraCodigos.Simbolo CircuitSym)) :
    (flip Option.bind (step programa))^[2 * trabalho.length + 1]
      (some (cfg .emite [] trabalho saida buffer)) =
    some (cfg .fim [] [] (trabalho.reverse ++ saida)) := by
  induction trabalho generalizing saida buffer with
  | nil => rfl
  | cons a trabalho ih =>
      rw [show 2 * (a :: trabalho).length + 1 = (2 * trabalho.length + 1) + 1 + 1 by
        simp; omega, Function.iterate_succ_apply, Function.iterate_succ_apply]
      change (flip Option.bind (step programa))^[2 * trabalho.length + 1]
        (some (cfg .emite [] trabalho (a :: saida) (some a))) = _
      simpa [List.reverse_cons, List.append_assoc] using ih (a :: saida) (some a)

private theorem compor {α : Type} (F : Option α → Option α) {n m : ℕ} {x y z : Option α}
    (hxy : F^[n] x = y) (hyz : F^[m] y = z) : F^[m + n] x = z := by
  rw [Function.iterate_add_apply, hxy, hyz]

/-- Execução exata do acréscimo dos dois separadores. -/
def sufixo_run (entrada : List (TM2ProcuraCodigos.Simbolo CircuitSym)) :
    EvalsToInTime (step programa) (initialCfg programa entrada)
      (some (haltCfg programa (entrada ++ [.separador, .separador])))
      (3 * entrada.length + 5) := by
  have h1 := copia_eval entrada [] [] none
  simp only [List.append_nil] at h1
  have h2 : (flip Option.bind (step programa))^[2]
      (some (cfg .sep1 [] entrada.reverse [])) =
    some (cfg .emite [] entrada.reverse [.separador, .separador]) := by rfl
  have h3 := emite_eval entrada.reverse [.separador, .separador] none
  have h4 : (flip Option.bind (step programa))^[1]
      (some (cfg .fim [] [] (entrada.reverse.reverse ++ [.separador, .separador]))) =
    some (haltCfg programa (entrada.reverse.reverse ++ [.separador, .separador])) := by rfl
  have h12 := compor (flip Option.bind (step programa)) h1 h2
  have h123 := compor (flip Option.bind (step programa)) h12 h3
  have hAll := compor (flip Option.bind (step programa)) h123 h4
  have htempo : 1 + (2 * entrada.reverse.length + 1 + (2 + (entrada.length + 1))) =
      3 * entrada.length + 5 := by simp; omega
  rw [← htempo]
  refine ⟨⟨_, ?_⟩, le_rfl⟩
  simpa [cfg, initialCfg, programa] using hAll

/-- Envelope linear do adaptador de DAG. -/
noncomputable def sufixo_polyBound :
    PolyBound (fun input : List (TM2ProcuraCodigos.Simbolo CircuitSym) => 3 * input.length + 5) where
  polynomial := 3 * Polynomial.X + 5
  bound input := by simp [Polynomial.eval_add, Polynomial.eval_mul, Polynomial.eval_X]

/-- O DAG codificado vira o estado inicial válido esperado pelo decisor. -/
noncomputable def dagParaCodigo_computaEmTempoPolinomial (n : ℕ) :
    Turing.TM2ComputableInPolyTime encodeDagTabela
      (fun q : EstadoLacoValido n => codigoRodada q.1.1 q.1.2) estadoInicialPosfix := by
  let base : Turing.TM2ComputableInPolyTime id id
      (fun input : List (TM2ProcuraCodigos.Simbolo CircuitSym) =>
        input ++ [.separador, .separador]) :=
    ComputableInPolyTime programa _ _ (Outputs.of_builder_run (fun input => ⟨sufixo_run input⟩))
      sufixo_polyBound
  exact
    { tm := base.tm
      inputAlphabet := base.inputAlphabet
      outputAlphabet := base.outputAlphabet
      time := base.time
      outputsFun := fun d => by
        simpa [encodeDagTabela, estadoInicialPosfix, codigoRodada, codigoEstado,
          codigoPilha, TM2ProcuraCodigos.codigoTabela] using base.outputsFun (encodeDagTabela d) }

/-- Um DAG codificado alimenta diretamente preparador, laço e leitor. -/
noncomputable def decisorDAG_computaEmTempoPolinomial {n : ℕ} (M : MaquinaRodada n)
    [Fintype (M.tm.Γ M.tm.k₁)] :
    Turing.TM2ComputableInPolyTime encodeDagTabela Turing.TM2Comp.boolEncoding
      (fun d : Dag n => bitDaFitaResposta (codigoRodada [] (executa (posfix d) ([], [])))) := by
  let total := Classical.choice
    (Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch
      (dagParaCodigo_computaEmTempoPolinomial n) (decisorDesdeCodigo_computaEmTempoPolinomial M))
  simpa only [Function.comp_def, estadoInicialPosfix] using total

/-- Na resposta constante, a máquina desde o DAG calcula exatamente o decisor canônico. -/
theorem decisorDAG_dagResposta {n : ℕ} (M : MaquinaRodada n)
    [Fintype (M.tm.Γ M.tm.k₁)] (f : TGLExt.TraducaoTuring.CNF n) :
    bitDaFitaResposta (codigoRodada [] (executa (posfix (dagResposta f)) ([], []))) =
      decideDAGCanonica f := bitDaFitaResposta_dagResposta f

end TGLExt.DagParaCodigoInicial



namespace TGLExt.FronteiraDoDagNaFita

open TGLExt.ODAGDaEliminacao
open TGLExt.TraducaoTuring
open TGLExt.PonteCookLevin
open TGLExt.AFronteiraNaLinguaClassica
open TGLExt.ATetelestaiNaTM2
open TGLExt.OQueSeparaDaFronteira
open TGLExt.APonteAoTM2

/-- O decisor do DAG, aplicado à CNF da fórmula crua, é exatamente decideSAT. -/
theorem decideDAGCanonica_paraCNF (f : FormulaCrua) :
    decideDAGCanonica (paraCNF f) = decideSAT f := by
  apply Bool.eq_iff_iff.mpr
  rw [decideDAGCanonica_e_sat]
  classical
  unfold decideSAT
  rw [decide_eq_true_eq]
  exact (sat_cru_sse_sat f).symm.trans (satisfazivel_iff_satcru f).symm

/-- A fronteira expressa diretamente pelo decisor canônico do DAG. -/
def FronteiraDoDag : Prop :=
  Nonempty (Turing.TM2ComputableInPolyTime codificaSoFormula codificaSaida
    (fun f => decideDAGCanonica (paraCNF f)))

/-- Essa forma é exatamente AFronteira, sem hipótese semântica adicional. -/
theorem fronteiraDoDag_e_fronteira : FronteiraDoDag ↔ AFronteira := by
  unfold FronteiraDoDag AFronteira
  simp only [decideDAGCanonica_paraCNF]

/-- Fechar a cota desse decisor na entrada crua fecha AFronteira. -/
theorem fronteira_se_decisorDag
    (h : Nonempty (Turing.TM2ComputableInPolyTime codificaSoFormula codificaSaida
      (fun f => decideDAGCanonica (paraCNF f)))) : AFronteira :=
  fronteiraDoDag_e_fronteira.mp h

end TGLExt.FronteiraDoDagNaFita



namespace TGLExt.ContratoUniformeDoDag

open CLRS.Chapter34
open TGLExt.ODAGDaEliminacao
open TGLExt.TraducaoTuring
open TGLExt.PonteCookLevin
open TGLExt.APonteAoTM2
open TGLExt.AFronteiraNaLinguaClassica
open TGLExt.PostfixDAGNaFita
open TGLExt.PosfixTabelaNaFita
open TGLExt.RodadaPosfixNaFita
open TGLExt.RespostaConstantePosfix
open TGLExt.FronteiraDoDagNaFita

/-- DAG com sua aridade empacotada, sem impor uma aridade global à fórmula crua. -/
abbrev DagUniversal := Σ n, Dag n

/-- Codec físico comum ao pacote dependente. -/
def encodeDagUniversal (d : DagUniversal) : List (TM2ProcuraCodigos.Simbolo CircuitSym) :=
  encodeDagTabela d.2

/-- A resposta da fórmula crua, carregando explicitamente nomesDaFita f. -/
def dagRespostaCrua (f : FormulaCrua) : DagUniversal :=
  ⟨nomesDaFita f, dagResposta (paraCNF f)⟩

/-- A leitura física da resposta sobre o pacote dependente. -/
def bitDagUniversal (d : DagUniversal) : Bool :=
  bitDaFitaResposta (codigoRodada [] (executa (posfix d.2) ([], [])))

/-- Premissa de preparação: a fórmula escreve sua resposta em tempo polinomial. -/
def EscritorUniformeDaResposta : Prop :=
  Nonempty (Turing.TM2ComputableInPolyTime codificaSoFormula encodeDagUniversal dagRespostaCrua)

/-- Premissa de uniformização: uma única TM2 lê toda a família de aridades. -/
def DecisorUniformeDoDag : Prop :=
  Nonempty (Turing.TM2ComputableInPolyTime encodeDagUniversal
    Turing.TM2Comp.boolEncoding bitDagUniversal)

/-- O leitor universal calcula o decisor canônico em cada resposta crua. -/
theorem bitDagUniversal_dagRespostaCrua (f : FormulaCrua) :
    bitDagUniversal (dagRespostaCrua f) = decideDAGCanonica (paraCNF f) := by
  exact bitDaFitaResposta_dagResposta (paraCNF f)

/-- Se a preparação e a leitura forem uniformes, sua composição fecha AFronteira. -/
theorem fronteira_se_escritor_e_decisor_uniformes
    (W : EscritorUniformeDaResposta) (D : DecisorUniformeDoDag) : AFronteira := by
  apply fronteira_se_decisorDag
  obtain ⟨W⟩ := W
  obtain ⟨D⟩ := D
  have total := Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch W D
  change Nonempty (Turing.TM2ComputableInPolyTime codificaSoFormula
    Turing.TM2Comp.boolEncoding (fun f => decideDAGCanonica (paraCNF f)))
  simpa only [Function.comp_def, bitDagUniversal_dagRespostaCrua] using total

end TGLExt.ContratoUniformeDoDag



namespace TGLExt.RespostaZeroNaFita

open CLRS.Chapter34
open TGLExt.ODAGDaEliminacao
open TGLExt.TraducaoTuring
open TGLExt.PonteCookLevin
open TGLExt.APonteAoTM2
open TGLExt.AFronteiraNaLinguaClassica
open TGLExt.PostfixDAGNaFita
open TGLExt.PosfixTabelaNaFita
open TGLExt.RodadaPosfixNaFita
open TGLExt.RespostaConstantePosfix
open TGLExt.DagParaCodigoInicial

/-- A resposta final pode ser representada sem nenhuma variável, em aridade zero. -/
noncomputable def respostaZero (f : FormulaCrua) : Dag 0 :=
  if decideSAT f then .verdadeiro else .falso

/-- O leitor físico de uma constante em aridade zero devolve exatamente o seu bit. -/
theorem bitDaFitaResposta_constanteZero (b : Bool) :
    bitDaFitaResposta
      (codigoRodada []
        (executa (posfix (if b then (.verdadeiro : Dag 0) else .falso)) ([], []))) = b := by
  cases b <;> rfl

/-- Escrever numa TM2, em tempo polinomial, o DAG constante da resposta da fórmula (aridade zero, sem tipos
dependentes). -/
def EscritorDaRespostaZero : Prop :=
  Nonempty (Turing.TM2ComputableInPolyTime codificaSoFormula encodeDagTabela respostaZero)

/-- Um escritor polinomial da resposta constante fecha AFronteira pelo decisor fixo em zero. -/
theorem fronteira_se_escritor_respostaZero (W : EscritorDaRespostaZero) : AFronteira := by
  obtain ⟨W⟩ := W
  let M0 := rodada_computaEmTempoPolinomial 0
  letI : Fintype (M0.tm.Γ M0.tm.k₁) := Fintype.ofEquiv _ M0.outputAlphabet.symm
  let D := decisorDAG_computaEmTempoPolinomial M0
  have total := Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch W D
  unfold AFronteira
  change Nonempty (Turing.TM2ComputableInPolyTime codificaSoFormula
    Turing.TM2Comp.boolEncoding decideSAT)
  simpa only [Function.comp_def, respostaZero, bitDaFitaResposta_constanteZero] using total

end TGLExt.RespostaZeroNaFita



namespace TGLExt.RespostaZeroNaFita

open StateTransition
open CLRS.Chapter34
open CLRS.Chapter34.Turing.PolyBuilder
open TGLExt.ODAGDaEliminacao
open TGLExt.PostfixDAGNaFita
open TGLExt.PosfixTabelaNaFita
open TGLExt.AFronteiraNaLinguaClassica
open TGLExt.APonteAoTM2

/-- A constante booleana como DAG sem variáveis. -/
def dagConstanteZero (b : Bool) : Dag 0 := if b then .verdadeiro else .falso

/-- Fita de tabela pós-fixada dessa constante. -/
def fitaConstanteZero (b : Bool) : List (TM2ProcuraCodigos.Simbolo CircuitSym) :=
  encodeDagTabela (dagConstanteZero b)

/-- Controle da escrita da fita associada ao bit de entrada. -/
inductive RotuloSaida where
  | le | marca (b : Bool) | termina (b : Bool) | fim
  deriving DecidableEq, Fintype

/-- Lê [b], escreve a marca correspondente e o terminador. -/
noncomputable def programaSaida : Program Bool (TM2ProcuraCodigos.Simbolo CircuitSym) where
  Label := RotuloSaida
  main := .le
  op
    | .le => .popInput (.marca false) fun b => .termina b
    | .termina b => .pushOutput .fimRegistro (.marca b)
    | .marca b => .pushOutput (.dado (if b then .constTrueMark else .constFalseMark)) .fim
    | .fim => .halt

/-- Execução exata em quatro passos para a entrada booleana codificada. -/
def saidaConstante_run (b : Bool) :
    EvalsToInTime (step programaSaida) (initialCfg programaSaida [b])
      (some (haltCfg programaSaida (fitaConstanteZero b))) 4 := by
  cases b <;> exact ⟨⟨_, by
    simp [Function.iterate_succ_apply, step, stepOp, programaSaida, initialCfg, haltCfg,
      flip, Option.bind, fitaConstanteZero, dagConstanteZero, encodeDagTabela,
      PosfixTabelaNaFita.encodePosfixTabela, posfix, encodeInstrucao,
      TM2ProcuraCodigos.codigoTabela, TM2ProcuraCodigos.codigoLinha]⟩, le_rfl⟩

/-- A transformação do bit na fita da constante é polinomial. -/
noncomputable def boolParaFitaConstante_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime (fun b : Bool => [b]) id fitaConstanteZero := by
  let tempo : Polynomial ℕ := 4
  refine
    { tm := compile programaSaida
      inputAlphabet := Equiv.refl _
      outputAlphabet := Equiv.refl _
      time := tempo
      outputsFun := ?_ }
  intro b
  have h := compile_evalsToInTime programaSaida (saidaConstante_run b)
  simp only [compile, Equiv.refl, List.map_id]
  have hcompiled : Turing.TM2OutputsInTime (compile programaSaida) [b]
      (some (fitaConstanteZero b)) 4 := by
    unfold Turing.TM2OutputsInTime
    simp only [Option.map_some]
    rw [← encodeCfg_initialCfg, ← encodeCfg_haltCfg]
    exact h
  exact ⟨hcompiled.toEvalsTo, hcompiled.steps_le_m.trans (by simp [tempo])⟩

/-- AFronteira fornece o escritor da resposta constante, sem premissa adicional. -/
theorem escritor_respostaZero_de_fronteira (h : AFronteira) : EscritorDaRespostaZero := by
  obtain ⟨D⟩ := h
  let total := Classical.choice
    (Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch D
      boolParaFitaConstante_computaEmTempoPolinomial)
  exact ⟨
    { tm := total.tm
      inputAlphabet := total.inputAlphabet
      outputAlphabet := total.outputAlphabet
      time := total.time
      outputsFun := fun f => by
        simpa only [Function.comp_def, fitaConstanteZero, dagConstanteZero, respostaZero,
          codificaSaida, Turing.TM2Comp.boolEncoding, id_eq] using total.outputsFun f }⟩

/-- O escritor polinomial da resposta constante é exatamente `AFronteira`. -/
theorem escritorRespostaZero_e_fronteira : EscritorDaRespostaZero ↔ AFronteira :=
  ⟨fronteira_se_escritor_respostaZero, escritor_respostaZero_de_fronteira⟩

end TGLExt.RespostaZeroNaFita



namespace TGLExt.CotaRealDaEliminacao

open CLRS.Chapter34
open TGLExt.ODAGDaEliminacao
open TGLExt.TraducaoTuring
open TGLExt.PonteCookLevin
open TGLExt.APonteAoTM2
open TGLExt.ATetelestaiNaTM2
open TGLExt.OQueSeparaDaFronteira
open TGLExt.AFronteiraNaLinguaClassica

/-- Em qualquer prefixo, há no máximo uma raiz inicial e uma por Nome da fita. -/
theorem raizes_prefixo_limitadas (f : FormulaCrua) (k : ℕ) :
    (iteraSuporteCompactado ((List.finRange (nomesDaFita f)).take k)
      (inicialSuporteCanonico (paraCNF f))).estado.raizes.length ≤ 1 + nomesDaFita f := by
  have h := iteraSuporteCompactado_raizes_length
    ((List.finRange (nomesDaFita f)).take k) (inicialSuporteCanonico (paraCNF f))
  simp only [inicialSuporteCanonico, List.length_singleton, List.length_take,
    List.length_finRange] at h ⊢
  have hmin := Nat.min_le_right k (nomesDaFita f)
  omega

/-- O número de Nomes da fita é dominado pelo comprimento da fórmula codificada. -/
theorem nomesDaFita_le_codigo (f : FormulaCrua) :
    nomesDaFita f ≤ (codificaSoFormula f).length := by
  simp [nomesDaFita, codificaSoFormula, codificaEntrada, codificaBits]

/-- Condição usada pelo relógio: somente tabelas, somente prefixos do decisor (refutada em
`ACotaNosPrefixosNaoExiste`). -/
def CotaPolinomialDasTabelasNosPrefixos : Prop :=
  ∃ p : Polynomial ℕ, ∀ (f : FormulaCrua) (k : ℕ), k ≤ nomesDaFita f →
    (iteraSuporteCompactado ((List.finRange (nomesDaFita f)).take k)
      (inicialSuporteCanonico (paraCNF f))).estado.tabela.length ≤
      p.eval (codificaSoFormula f).length

/-- A condição com tabela e raízes, só nos prefixos que o decisor percorre (refutada em
`ACotaNosPrefixosNaoExiste`). -/
def CotaPolinomialDosEstadosNosPrefixos : Prop :=
  ∃ p : Polynomial ℕ, ∀ (f : FormulaCrua) (k : ℕ), k ≤ nomesDaFita f →
    let s := (iteraSuporteCompactado ((List.finRange (nomesDaFita f)).take k)
      (inicialSuporteCanonico (paraCNF f))).estado
    s.tabela.length + s.raizes.length ≤ p.eval (codificaSoFormula f).length

/-- A condição sobre listas arbitrárias implica a condição nos prefixos. -/
theorem condicao_arbitraria_implica_prefixos
    (h : CotaPolinomialDosEstadosCompactadoCanonico) : CotaPolinomialDosEstadosNosPrefixos := by
  obtain ⟨p, hp⟩ := h
  refine ⟨p, ?_⟩
  intro f k _hk
  exact hp f ((List.finRange (nomesDaFita f)).take k)

/-- A cota das tabelas basta: as raízes acrescentam apenas X+1. -/
theorem tabelas_implicam_estados
    (h : CotaPolinomialDasTabelasNosPrefixos) : CotaPolinomialDosEstadosNosPrefixos := by
  obtain ⟨p, hp⟩ := h
  refine ⟨p + Polynomial.X + 1, ?_⟩
  intro f k hk
  dsimp only
  have ht := hp f k hk
  have hr := raizes_prefixo_limitadas f k
  have hn := nomesDaFita_le_codigo f
  simp only [Polynomial.eval_add, Polynomial.eval_X, Polynomial.eval_one]
  omega

/-- A cota combinada implica imediatamente a cota só das tabelas. -/
theorem estados_implicam_tabelas
    (h : CotaPolinomialDosEstadosNosPrefixos) : CotaPolinomialDasTabelasNosPrefixos := by
  obtain ⟨p, hp⟩ := h
  refine ⟨p, ?_⟩
  intro f k hk
  have htotal := hp f k hk
  dsimp only at htotal
  omega

/-- A condição nos prefixos, com raízes, se reduz exatamente ao crescimento das tabelas nos prefixos. -/
theorem estados_prefixos_sse_tabelas :
    CotaPolinomialDosEstadosNosPrefixos ↔ CotaPolinomialDasTabelasNosPrefixos :=
  ⟨estados_implicam_tabelas, tabelas_implicam_estados⟩

end TGLExt.CotaRealDaEliminacao



namespace TGLExt.EnvelopeExponencialEliminacao

open CLRS.Chapter34
open TGLExt.ODAGDaEliminacao

/-- Processar k nós antigos acrescenta no máximo k registros à base. -/
theorem restringeAte_tamanho_tabela {n : ℕ} (t : List (No n)) (v : Fin n) (b : Bool)
    (base : List (No n)) : ∀ k : ℕ,
      (restringeAte t v b base k).tabela.length ≤ base.length + k := by
  intro k
  induction k with
  | zero => simp [restringeAte]
  | succ k ih =>
      have h := internoNo_tamanho_tabela
        (noRestritoCom v b (restringeAte t v b base k).mapa (t[k]?.getD .falso))
        (restringeAte t v b base k).tabela
      simp only [restringeAte, passoRestricao]
      omega

/-- O OU canônico acrescenta no máximo um registro, como qualquer interning. -/
theorem internoOU_tamanho_tabela {n : ℕ} (a b : ℕ) (t : List (No n)) :
    (internoOU a b t).1.length ≤ t.length + 1 := by
  unfold internoOU
  split
  · exact internoNo_tamanho_tabela _ _
  · split
    · simp
    · split
      · simp
      · split
        · simp
        · exact internoNo_tamanho_tabela _ _

/-- A eliminação canônica inteira acrescenta no máximo 2|t|+1 registros. -/
theorem eliminaIDMemoCanonica_tamanho_tabela {n : ℕ} (t : List (No n)) (hv : ValidaID t)
    (v : Fin n) (i : ℕ) :
    (eliminaIDMemoCanonica t hv v i).1.length ≤ 3 * t.length + 1 := by
  let a := restringeIDMemo t hv v false t i
  let b := restringeIDMemo t hv v true a.1 i
  have ha : a.1.length ≤ t.length + t.length := by
    simpa [a, restringeIDMemo] using restringeAte_tamanho_tabela t v false t t.length
  have hb : b.1.length ≤ a.1.length + t.length := by
    simpa [b, restringeIDMemo] using restringeAte_tamanho_tabela t v true a.1 t.length
  have ho := internoOU_tamanho_tabela a.2 b.2 b.1
  change (internoOU a.2 b.2 b.1).1.length ≤ 3 * t.length + 1
  omega

end TGLExt.EnvelopeExponencialEliminacao



namespace TGLExt.EnvelopeExponencialEliminacao

open CLRS.Chapter34
open TGLExt.ODAGDaEliminacao

/-- Antes da compactação, o passo canônico é dominado por tabela e raízes de entrada. -/
theorem passoVariavelCanonico_cota_superior {n : ℕ} (s : EstadoPendente n)
    (hv : ValidaID s.tabela) (v : Fin n) :
    (passoVariavelCanonico s hv v).tabela.length ≤
      3 * (s.tabela.length + s.raizes.length + 1) + 1 := by
  let suporte : List Bool := suporteTabela s.tabela v
  let j : List (No n) × ℕ := juntaIDsCanonica s.tabela (dentroComSuporte suporte s.raizes)
  have hd : ∀ i ∈ dentroComSuporte suporte s.raizes, i < s.tabela.length := by
    intro i hi
    have hi' : i ∈ dentroComSuporte (suporteTabela s.tabela v) s.raizes := by simpa [suporte] using hi
    rw [dentroComSuporte_e s.tabela hv v s.raizes s.hb] at hi'
    exact s.hb i (mem_dentroDaVariavel.mp hi').1
  have hjv := juntaIDsCanonica_propriedades s.tabela hv
    (dentroComSuporte suporte s.raizes) hd
  have hj := juntaIDsCanonica_tamanho_tabela s.tabela (dentroComSuporte suporte s.raizes)
  have hfilter : (dentroComSuporte suporte s.raizes).length ≤ s.raizes.length := by
    exact List.length_filter_le _ _
  have hj' : j.1.length ≤ s.tabela.length + s.raizes.length + 1 := by
    dsimp [j]
    omega
  have he := eliminaIDMemoCanonica_tamanho_tabela j.1 hjv.1 v j.2
  have he' : (eliminaIDMemoCanonica j.1 hjv.1 v j.2).1.length ≤
      3 * (s.tabela.length + s.raizes.length + 1) + 1 := by
    omega
  simpa [passoVariavelCanonico, suporte, j] using he'

/-- A compactação preserva a cota superior do passo canônico. -/
theorem passoVariavelCanonicoCompactado_cota_superior {n : ℕ} (s : EstadoPendente n)
    (hv : ValidaID s.tabela) (v : Fin n) :
    (passoVariavelCanonicoCompactado s hv v).tabela.length ≤
      3 * (s.tabela.length + s.raizes.length + 1) + 1 := by
  exact (compactaPendenteOrdenado_nao_aumenta _ _).trans
    (passoVariavelCanonico_cota_superior s hv v)

end TGLExt.EnvelopeExponencialEliminacao



namespace TGLExt.EnvelopeExponencialEliminacao

open CLRS.Chapter34
open TGLExt.ODAGDaEliminacao
open TGLExt.TraducaoTuring
open TGLExt.PonteCookLevin
open TGLExt.APonteAoTM2
open TGLExt.AFronteiraNaLinguaClassica
open TGLExt.CotaRealDaEliminacao

/-- Envelope da iteração: N domina conjuntamente as raízes atuais e os nomes restantes. -/
theorem envelope_itera {n : ℕ} (N : ℕ) (vs : List (Fin n)) (s : EstadoValido n)
    (hN : s.estado.raizes.length + vs.length ≤ N) :
    (iteraSuporteCompactado vs s).estado.tabela.length + (3 * N + 7) ≤
      3 ^ vs.length * (s.estado.tabela.length + 3 * N + 7) := by
  induction vs generalizing s with
  | nil => simp [iteraSuporteCompactado, Nat.add_assoc]
  | cons v vs ih =>
      let s' := passoValidoCompactado s v
      have hroots : s'.estado.raizes.length ≤ s.estado.raizes.length + 1 := by
        simpa [s'] using passoVariavelCanonicoCompactado_raizes_length s.estado s.valida v
      have hnext : s'.estado.raizes.length + vs.length ≤ N := by
        simp only [List.length_cons] at hN
        omega
      have hrec := ih s' hnext
      have hstep : s'.estado.tabela.length ≤
          3 * (s.estado.tabela.length + s.estado.raizes.length + 1) + 1 := by
        simpa [s'] using passoVariavelCanonicoCompactado_cota_superior s.estado s.valida v
      have hR : s.estado.raizes.length ≤ N := by
        simp only [List.length_cons] at hN
        omega
      have harith : s'.estado.tabela.length + (3 * N + 7) ≤
          3 * (s.estado.tabela.length + 3 * N + 7) := by
        omega
      have hmul := Nat.mul_le_mul_left (3 ^ vs.length) harith
      have hfinal := hrec.trans hmul
      simpa only [iteraSuporteCompactado, List.length_cons, pow_succ, Nat.mul_assoc] using hfinal

/-- Envelope exponencial explícito de cada prefixo usado pelo decisor. -/
theorem envelope_prefixo (f : FormulaCrua) (k : ℕ) (hk : k ≤ nomesDaFita f) :
    (iteraSuporteCompactado ((List.finRange (nomesDaFita f)).take k)
      (inicialSuporteCanonico (paraCNF f))).estado.tabela.length ≤
    3 ^ k *
      ((inicialSuporteCanonico (paraCNF f)).estado.tabela.length + 3 * (nomesDaFita f + 1) + 7) := by
  let N := nomesDaFita f
  let s := inicialSuporteCanonico (paraCNF f)
  have hmin : ((List.finRange N).take k).length ≤ N := by
    simpa only [List.length_take, List.length_finRange] using Nat.min_le_right k N
  have hinit : s.estado.raizes.length + ((List.finRange N).take k).length ≤ N + 1 := by
    simp only [s, inicialSuporteCanonico, List.length_singleton]
    omega
  have hlen : ((List.finRange N).take k).length = k := by
    simp [N, hk]
  have h := envelope_itera (N + 1) ((List.finRange N).take k) s hinit
  dsimp only [s] at h
  rw [hlen] at h
  dsimp only [N] at h
  omega

end TGLExt.EnvelopeExponencialEliminacao



namespace TGLExt.IgualdadeOrdemBoa

open CLRS.Chapter34
open TGLExt.ODAGDaEliminacao
open TGLExt.TraducaoTuring

/-- Um par de cláusulas que impõe x ↔ y. -/
def parIgualdade {n : ℕ} (x y : Fin n) : CNF n :=
  [[(⟨x, false⟩ : Literal n), ⟨y, true⟩],
   [(⟨x, true⟩ : Literal n), ⟨y, false⟩]]

/-- Na ordem local boa, eliminar x e depois y reduz o par inteiro a verdadeiro. -/
theorem elimina_par_igualdade {n : ℕ} (x y : Fin n) (hxy : x ≠ y) :
    eliminaCanon y (eliminaCanon x (dagFormula (parIgualdade x y))) = .verdadeiro := by
  simp [parIgualdade, dagFormula, dagClausula, eliminaCanon, elimina, restringe,
    canon, eCanon, ouCanon, hxy, Ne.symm hxy]

end TGLExt.IgualdadeOrdemBoa



namespace TGLExt.CompactacaoRaizVerdadeira

open CLRS.Chapter34
open TGLExt.ODAGDaEliminacao

/-- A coleta de uma única raiz verdadeira não cresce. -/
theorem coletaDasRaizes_verdadeiro {n : ℕ} (origem : List (No n)) (hv : ValidaID origem)
    (r : ℕ) (hr : origem[r]? = some .verdadeiro) (hb : ∀ i ∈ [r], i < origem.length) :
    coletaDasRaizes origem hv [r] hb = [r] := by
  have hread : leituraNo origem r = No.verdadeiro := by simp [leituraNo, hr]
  simp [coletaDasRaizes, coletaVivos, expandeVivos, hread, filhosLista]

/-- Ordenar a única raiz válida produz exatamente uma entrada. -/
theorem ordenaVivos_singleton_length {n : ℕ} (origem : List (No n)) (r : ℕ)
    (hr : r < origem.length) : (ordenaVivos [r] origem).length = 1 := by
  have hset : (ordenaVivos [r] origem).toFinset = {r} := by
    ext i
    simp only [List.mem_toFinset, Finset.mem_singleton]
    constructor
    · intro hi
      have hm := (mem_ordenaVivos [r] origem i).mp hi
      simpa using hm.2
    · intro hi
      subst i
      exact (mem_ordenaVivos [r] origem r).mpr ⟨hr, by simp⟩
  have hnod := ordenaVivos_nodup [r] origem
  have hlen := List.toFinset_card_of_nodup hnod
  rw [hset] at hlen
  simpa using hlen.symm

/-- Uma única raiz apontando para verdadeiro compacta para uma tabela de tamanho um. -/
theorem compactaPendenteOrdenado_tabela_verdadeiro {n : ℕ} (s : EstadoPendente n)
    (hv : ValidaID s.tabela) (r : ℕ) (hrs : s.raizes = [r])
    (hroot : s.tabela[r]? = some .verdadeiro) :
    (compactaPendenteOrdenado s hv).tabela.length = 1 := by
  rcases s with ⟨t, rs, hb⟩
  dsimp only at hrs hroot ⊢
  subst rs
  have hr : r < t.length := hb r (by simp)
  have hcoleta := coletaDasRaizes_verdadeiro t hv r hroot hb
  have hlen := ordenaVivos_singleton_length t r hr
  change (compactacaoOrdenada (coletaDasRaizes t hv [r] hb) t).length = 1
  rw [compactacaoOrdenada, compactacaoDosVivos_tamanho, hcoleta]
  exact hlen

end TGLExt.CompactacaoRaizVerdadeira



namespace TGLExt.IgualdadeOrdemBoa

open CLRS.Chapter34
open TGLExt.ODAGDaEliminacao
open TGLExt.TraducaoTuring

/-- Se nenhum fator fica fora da variável, o passo compactado preserva a unicidade da raiz. -/
theorem raiz_unica_passo_se_nada_fora {n : ℕ} (s : EstadoPendente n)
    (hv : ValidaID s.tabela) (v : Fin n) (r : ℕ) (hrs : s.raizes = [r])
    (hfora : foraComSuporte (suporteTabela s.tabela v) s.raizes = []) :
    ∃ r' : ℕ, (passoVariavelCanonicoCompactado s hv v).raizes = [r'] := by
  rcases s with ⟨t, rs, hb⟩
  dsimp only at hrs hfora ⊢
  subst rs
  simp [passoVariavelCanonicoCompactado, compactaPendenteOrdenado,
    passoVariavelCanonico, hfora]

end TGLExt.IgualdadeOrdemBoa



namespace TGLExt.IgualdadeOrdemBoa

open CLRS.Chapter34
open TGLExt.ODAGDaEliminacao
open TGLExt.TraducaoTuring

/-- Uma raiz válida que usa a variável não deixa nenhum fator fora dela. -/
theorem fora_singleton_vazio_se_usa {n : ℕ} (t : List (No n)) (hv : ValidaID t)
    (v : Fin n) (r : ℕ) (hr : r < t.length) (hu : usaVariavel t v r = true) :
    foraComSuporte (suporteTabela t v) [r] = [] := by
  rw [foraComSuporte_e t hv v [r] (by simpa using hr)]
  simp [foraDaVariavel, hu]

/-- Na raiz do par x↔y, a variável x ocorre de fato: há leituras diferentes ao atualizá-la. -/
theorem usaVariavel_inicial_par {n : ℕ} (x y : Fin n) (hxy : x ≠ y) :
    let r := internoDAGCanonica (dagFormula (parIgualdade x y)) []
    usaVariavel r.1 x r.2 = true := by
  let r := internoDAGCanonica (dagFormula (parIgualdade x y)) []
  have hv0 : ValidaID ([] : List (No n)) := by intro i no h; simp at h
  have hp := internoDAGCanonica_propriedades (dagFormula (parIgualdade x y)) [] hv0
  have hrl : r.2 < r.1.length := hp.2.2
  by_cases hc : usaVariavel r.1 x r.2 = true
  · exact hc
  · have hc0 : usaVariavel r.1 x r.2 = false := by simpa using hc
    let x0 : Fin n → Bool := fun _ => false
    let f := r.1.length + 1
    have hinv := avaliaID_usaVariavel_false r.1 hp.1 x r.2 hrl hc0 x0 true f (by
      dsimp [f, r]
      omega)
    have h0 := avaliaID_internoDAGCanonica (dagFormula (parIgualdade x y)) x0 [] f hv0 (by
      dsimp [f, r]
      omega)
    have h1 := avaliaID_internoDAGCanonica (dagFormula (parIgualdade x y))
      (Function.update x0 x true) [] f hv0 (by
        dsimp [f, r]
        omega)
    change avaliaID r.1 x0 f r.2 = some (avalia x0 (dagFormula (parIgualdade x y))) at h0
    change avaliaID r.1 (Function.update x0 x true) f r.2 =
      some (avalia (Function.update x0 x true) (dagFormula (parIgualdade x y))) at h1
    rw [h1, h0] at hinv
    simp [parIgualdade, dagFormula, dagClausula, avalia, Literal.vale,
      x0, hxy, Ne.symm hxy] at hinv

end TGLExt.IgualdadeOrdemBoa



namespace TGLExt.IgualdadeOrdemBoa

open CLRS.Chapter34
open TGLExt.ODAGDaEliminacao
open TGLExt.TraducaoTuring

/-- Depois de eliminar x do par, o estado compactado tem uma única raiz. -/
theorem raiz_unica_depois_de_x {n : ℕ} (x y : Fin n) (hxy : x ≠ y) :
    let s0 := inicialSuporteCanonico (parIgualdade x y)
    ∃ r1 : ℕ, (passoValidoCompactado s0 x).estado.raizes = [r1] := by
  let r0 := internoDAGCanonica (dagFormula (parIgualdade x y)) []
  let s0 := inicialSuporteCanonico (parIgualdade x y)
  have hv0 : ValidaID ([] : List (No n)) := by intro i no h; simp at h
  have hp := internoDAGCanonica_propriedades (dagFormula (parIgualdade x y)) [] hv0
  have hrl : r0.2 < s0.estado.tabela.length := by simpa [s0, r0, inicialSuporteCanonico] using hp.2.2
  have hu : usaVariavel s0.estado.tabela x r0.2 = true := by
    simpa [s0, r0, inicialSuporteCanonico] using usaVariavel_inicial_par x y hxy
  have hf := fora_singleton_vazio_se_usa s0.estado.tabela s0.valida x r0.2 hrl hu
  have hrs : s0.estado.raizes = [r0.2] := by rfl
  simpa [s0] using raiz_unica_passo_se_nada_fora s0.estado s0.valida x r0.2 hrs hf

end TGLExt.IgualdadeOrdemBoa



namespace TGLExt.IgualdadeOrdemBoa

open CLRS.Chapter34
open TGLExt.ODAGDaEliminacao
open TGLExt.TraducaoTuring

/-- Depois de eliminar x, o resíduo já é semanticamente verdadeiro: escolher x=y basta. -/
theorem avalia_elimina_x_par {n : ℕ} (x y : Fin n) (z : Fin n → Bool) :
    avalia z (eliminaCanon x (dagFormula (parIgualdade x y))) = true := by
  rw [avalia_eliminaCanon]
  refine ⟨z y, ?_⟩
  simp [parIgualdade, dagFormula, dagClausula, avalia, Literal.vale]
  by_cases h : x = y
  · subst y
    simp
  · simp [h, Ne.symm h]

end TGLExt.IgualdadeOrdemBoa



namespace TGLExt.IgualdadeOrdemBoa

open CLRS.Chapter34
open TGLExt.ODAGDaEliminacao
open TGLExt.TraducaoTuring

/-- Depois de eliminar x, resta estruturalmente a disjunção das faces ¬y e y. -/
theorem forma_do_residuo_depois_de_x {n : ℕ} (x y : Fin n) (hxy : x ≠ y) :
    eliminaCanon x (dagFormula (parIgualdade x y)) =
      ouCanon (.letra ⟨y, false⟩) (.letra ⟨y, true⟩) := by
  simp [parIgualdade, dagFormula, dagClausula, eliminaCanon, elimina, restringe,
    canon, eCanon, ouCanon, hxy, Ne.symm hxy]

end TGLExt.IgualdadeOrdemBoa



namespace TGLExt.IgualdadeOrdemBoa

open CLRS.Chapter34
open TGLExt.ODAGDaEliminacao
open TGLExt.TraducaoTuring

/-- Como as duas folhas diferem, o resíduo é estruturalmente um OU com y nas duas faces. -/
theorem residuo_depois_de_x_e_ou {n : ℕ} (x y : Fin n) (hxy : x ≠ y) :
    eliminaCanon x (dagFormula (parIgualdade x y)) =
      .ou (.letra ⟨y, false⟩) (.letra ⟨y, true⟩) := by
  rw [forma_do_residuo_depois_de_x x y hxy]
  simp [ouCanon]

end TGLExt.IgualdadeOrdemBoa



namespace TGLExt.AlcanceUsaVariavel

open CLRS.Chapter34
open TGLExt.ODAGDaEliminacao
open TGLExt.TraducaoTuring

/-- Alcance pelos filhos de nós E e OU na tabela por IDs. -/
inductive Alc {n : ℕ} (t : List (No n)) : ℕ → ℕ → Prop
  | refl (i : ℕ) : Alc t i i
  | e_esq {i a b j : ℕ} : t[i]? = some (No.e a b) → Alc t a j → Alc t i j
  | e_dir {i a b j : ℕ} : t[i]? = some (No.e a b) → Alc t b j → Alc t i j
  | ou_esq {i a b j : ℕ} : t[i]? = some (No.ou a b) → Alc t a j → Alc t i j
  | ou_dir {i a b j : ℕ} : t[i]? = some (No.ou a b) → Alc t b j → Alc t i j

/-- Se uma folha com v é alcançável, o suporte recursivo responde true com combustível suficiente. -/
theorem contemVarID_true_de_alc_folha {n : ℕ} (t : List (No n)) (hv : ValidaID t)
    {v : Fin n} {i j : ℕ} (hAlc : Alc t i j) {l : Literal n}
    (hj : t[j]? = some (.letra l)) (hl : l.var = v) :
    ∀ fuel : ℕ, i < fuel → contemVarID t v fuel i = true := by
  subst v
  intro fuel
  induction fuel generalizing i hAlc with
  | zero =>
      omega
  | succ F ih =>
      intro hi
      cases hAlc with
      | refl => simp [contemVarID, hj]
      | @e_esq i a b j hab hAlc =>
          have hlt : a < i ∧ b < i := hv i _ hab
          have htrue : contemVarID t l.var F a = true := ih (i := a) hAlc (by omega)
          simp [contemVarID, hab, htrue]
      | @e_dir i a b j hab hAlc =>
          have hlt : a < i ∧ b < i := hv i _ hab
          have htrue : contemVarID t l.var F b = true := ih (i := b) hAlc (by omega)
          simp [contemVarID, hab, htrue]
      | @ou_esq i a b j hab hAlc =>
          have hlt : a < i ∧ b < i := hv i _ hab
          have htrue : contemVarID t l.var F a = true := ih (i := a) hAlc (by omega)
          simp [contemVarID, hab, htrue]
      | @ou_dir i a b j hab hAlc =>
          have hlt : a < i ∧ b < i := hv i _ hab
          have htrue : contemVarID t l.var F b = true := ih (i := b) hAlc (by omega)
          simp [contemVarID, hab, htrue]

/-- A versão canônica: alcance de uma folha com v força usaVariavel=true. -/
theorem usaVariavel_true_de_alc_folha {n : ℕ} (t : List (No n)) (hv : ValidaID t)
    (v : Fin n) {i j : ℕ} (hi : i < t.length) (hAlc : Alc t i j)
    {l : Literal n} (hj : t[j]? = some (.letra l)) (hl : l.var = v) :
    usaVariavel t v i = true := by
  unfold usaVariavel
  exact contemVarID_true_de_alc_folha t hv hAlc hj hl (t.length + 1) (by omega)

end TGLExt.AlcanceUsaVariavel


namespace TGLExt.RestricaoInternaCanonica

open CLRS.Chapter34
open TGLExt
open TGLExt.ODAGDaEliminacao
open TGLExt.TraducaoTuring
open IALD.LeitorDaFormula
open TGLExt.PonteCookLevin TGLExt.AFronteiraNaLinguaClassica TGLExt.ATetelestaiNaTM2
open TGLExt.OQueSeparaDaFronteira TGLExt.APonteAoTM2

variable {n : ℕ}

/-- Restringe um nó e já canonicaliza as operações internas, não apenas a raiz da eliminação. -/
def internoRestritoCanonico (v : Fin n) (b : Bool) (mapa : List ℕ)
    (no : No n) (t : List (No n)) : List (No n) × ℕ :=
  match no with
  | .e a c => internoE (mapa[a]?.getD 0) (mapa[c]?.getD 0) t
  | .ou a c => internoOU (mapa[a]?.getD 0) (mapa[c]?.getD 0) t
  | _ => internoNo (noRestritoCom v b mapa no) t

/-- Um passo da restrição com canonicalização de cada nó processado. -/
def passoRestricaoCanonico (t : List (No n)) (v : Fin n) (b : Bool) (k : ℕ)
    (s : EstadoRestricao n) : EstadoRestricao n :=
  let r := internoRestritoCanonico v b s.mapa (t[k]?.getD .falso) s.tabela
  { tabela := r.1, mapa := s.mapa ++ [r.2] }

/-- Processa o prefixo antigo usando a canonicalização interna. -/
def restringeAteCanonico (t : List (No n)) (v : Fin n) (b : Bool)
    (base : List (No n)) : ℕ → EstadoRestricao n
  | 0 => ⟨base, []⟩
  | k + 1 => passoRestricaoCanonico t v b k (restringeAteCanonico t v b base k)

/-- O mapa canônico continua tendo uma posição por nó antigo. -/
theorem restringeAteCanonico_mapa_length (t : List (No n)) (v : Fin n) (b : Bool)
    (base : List (No n)) :
    ∀ k : ℕ, (restringeAteCanonico t v b base k).mapa.length = k := by
  intro k
  induction k with
  | zero => rfl
  | succ k ih => simp [restringeAteCanonico, passoRestricaoCanonico, ih]

/-- O nó restringido canônico produz validade, extensão e uma raiz válida. -/
theorem internoRestritoCanonico_propriedades (t : List (No n)) (hv : ValidaID t)
    (v : Fin n) (b : Bool) (base : List (No n)) (k : ℕ) (s : EstadoRestricao n)
    (hml : s.mapa.length = k) (hs : BomEstadoRestricao base s) :
    let r := internoRestritoCanonico v b s.mapa (t[k]?.getD .falso) s.tabela
    ValidaID r.1 ∧ Extensao s.tabela r.1 ∧ r.2 < r.1.length := by
  let r := internoRestritoCanonico v b s.mapa (t[k]?.getD .falso) s.tabela
  have hfolha (no : No n) (hno : filhosID no s.tabela.length) :
      ValidaID (internoNo no s.tabela).1 ∧ Extensao s.tabela (internoNo no s.tabela).1 ∧
        (internoNo no s.tabela).2 < (internoNo no s.tabela).1.length :=
    ⟨internoNo_validaID _ _ hs.1 hno, internoNo_extensao _ _, internoNo_limite _ _⟩
  cases hno : t[k]? with
  | none =>
      simpa [r, internoRestritoCanonico, hno, noRestritoCom] using hfolha (No.falso (n := n)) trivial
  | some no =>
      cases no with
      | falso =>
          simpa [r, internoRestritoCanonico, hno, noRestritoCom] using hfolha (No.falso (n := n)) trivial
      | verdadeiro =>
          simpa [r, internoRestritoCanonico, hno, noRestritoCom] using hfolha (No.verdadeiro (n := n)) trivial
      | letra l =>
          by_cases hlv : l.var = v <;> by_cases hbv : b = l.pos <;>
            simpa [r, internoRestritoCanonico, hno] using
              hfolha (noRestritoCom v b s.mapa (No.letra l)) (by
                simp [noRestritoCom, filhosID, hlv, hbv])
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
          simpa [r, internoRestritoCanonico, hno] using
            internoE_propriedades s.tabela hs.1 (s.mapa[a]?.getD 0) (s.mapa[c]?.getD 0) ha hc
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
          simpa [r, internoRestritoCanonico, hno] using
            internoOU_propriedades s.tabela hs.1 (s.mapa[a]?.getD 0) (s.mapa[c]?.getD 0) ha hc

/-- A canonicalização interna preserva validade, extensão e os destinos já calculados. -/
theorem passoRestricaoCanonico_bom (t : List (No n)) (hv : ValidaID t) (v : Fin n) (b : Bool)
    (base : List (No n)) (k : ℕ) (s : EstadoRestricao n)
    (hml : s.mapa.length = k) (hs : BomEstadoRestricao base s) :
    BomEstadoRestricao base (passoRestricaoCanonico t v b k s) := by
  let r := internoRestritoCanonico v b s.mapa (t[k]?.getD .falso) s.tabela
  have hr : ValidaID r.1 ∧ Extensao s.tabela r.1 ∧ r.2 < r.1.length := by
    simpa [r] using internoRestritoCanonico_propriedades t hv v b base k s hml hs
  refine ⟨hr.1, extensao_trans hs.2.1 hr.2.1, ?_⟩
  intro i hi
  change i ∈ s.mapa ++ [r.2] at hi
  rcases List.mem_append.mp hi with hi | hi
  · exact lt_of_lt_of_le (hs.2.2 i hi) (extensao_length hr.2.1)
  · have hie : i = r.2 := by simpa using hi
    subst i
    exact hr.2.2

/-- Toda a restrição internamente canônica preserva a boa estrutura. -/
theorem restringeAteCanonico_bom (t : List (No n)) (hv : ValidaID t) (v : Fin n) (b : Bool)
    (base : List (No n)) (hb : ValidaID base) :
    ∀ k : ℕ, BomEstadoRestricao base (restringeAteCanonico t v b base k) := by
  intro k
  induction k with
  | zero => exact ⟨hb, extensao_refl base, by simp [restringeAteCanonico]⟩
  | succ k ih =>
      exact passoRestricaoCanonico_bom t hv v b base k (restringeAteCanonico t v b base k)
        (restringeAteCanonico_mapa_length t v b base k) ih

/-- Correção semântica da restrição canônica, com combustível maior que toda a tabela final. -/
theorem avaliaID_restringeAteCanonico (t : List (No n)) (hv : ValidaID t) (v : Fin n) (b : Bool)
    (base : List (No n)) (hb : ValidaID base) :
    ∀ (k : ℕ), k ≤ t.length → ∀ (i : ℕ) (x : Fin n → Bool) (f : ℕ),
      i < k → i < f → (restringeAteCanonico t v b base k).tabela.length < f →
      avaliaID (restringeAteCanonico t v b base k).tabela x f
        ((restringeAteCanonico t v b base k).mapa[i]?.getD 0) =
        avaliaID t (Function.update x v b) f i := by
  intro k
  induction k with
  | zero => intros; omega
  | succ k ih =>
      intro hk i x f hik hif hfl
      let s := restringeAteCanonico t v b base k
      have hs : BomEstadoRestricao base s := restringeAteCanonico_bom t hv v b base hb k
      have hml : s.mapa.length = k := restringeAteCanonico_mapa_length t v b base k
      let r := internoRestritoCanonico v b s.mapa (t[k]?.getD .falso) s.tabela
      have hr : ValidaID r.1 ∧ Extensao s.tabela r.1 ∧ r.2 < r.1.length := by
        simpa [r] using internoRestritoCanonico_propriedades t hv v b base k s hml hs
      have hext : Extensao s.tabela r.1 := hr.2.1
      have hflR : r.1.length < f := by
        simpa [restringeAteCanonico, passoRestricaoCanonico, s, r] using hfl
      have hflS : s.tabela.length < f := lt_of_le_of_lt (extensao_length hext) hflR
      by_cases hik' : i < k
      · have hmap : (s.mapa ++ [r.2])[i]? = s.mapa[i]? := by
          apply List.getElem?_append_left
          omega
        have himem : s.mapa[i]?.getD 0 ∈ s.mapa := by
          apply getD_mapa_mem
          omega
        have him : s.mapa[i]?.getD 0 < s.tabela.length := hs.2.2 _ himem
        change avaliaID r.1 x f ((s.mapa ++ [r.2])[i]?.getD 0) = _
        rw [hmap]
        calc
          avaliaID r.1 x f (s.mapa[i]?.getD 0) =
              avaliaID s.tabela x f (s.mapa[i]?.getD 0) :=
            avaliaID_extensao hext x hs.1 f _ him (by omega)
          _ = avaliaID t (Function.update x v b) f i :=
            ih (by omega) i x f hik' hif hflS
      · have hie : i = k := by omega
        subst i
        have hkt : k < t.length := by omega
        have hmap : (s.mapa ++ [r.2])[k]? = some r.2 := by
          rw [List.getElem?_append_right (show s.mapa.length ≤ k by omega)]
          rw [hml, Nat.sub_self]
          rfl
        change avaliaID r.1 x f ((s.mapa ++ [r.2])[k]?.getD 0) = _
        rw [hmap]
        simp only [Option.getD_some]
        cases hno : t[k]? with
        | none =>
            have hs0 := List.getElem?_eq_getElem hkt
            rw [hno] at hs0
            cases hs0
        | some no =>
            cases no with
            | falso =>
                have hroot : r.1[r.2]? = some (No.falso (n := n)) := by
                  simpa [r, internoRestritoCanonico, hno, noRestritoCom] using
                    (internoNo_getElem? (No.falso (n := n)) s.tabela)
                cases f <;> simp [avaliaID, hroot, hno, noRestritoCom]
            | verdadeiro =>
                have hroot : r.1[r.2]? = some (No.verdadeiro (n := n)) := by
                  simpa [r, internoRestritoCanonico, hno, noRestritoCom] using
                    (internoNo_getElem? (No.verdadeiro (n := n)) s.tabela)
                cases f <;> simp [avaliaID, hroot, hno, noRestritoCom]
            | letra l =>
                have hroot : r.1[r.2]? = some (noRestritoCom v b s.mapa (No.letra l)) := by
                  simpa [r, internoRestritoCanonico, hno] using
                    (internoNo_getElem? (noRestritoCom v b s.mapa (No.letra l)) s.tabela)
                by_cases hlv : l.var = v
                · subst v
                  by_cases hbp : b = l.pos <;>
                    cases f <;> simp [avaliaID, hroot, hno, noRestritoCom, Literal.vale, hbp]
                · cases f <;> simp [avaliaID, hroot, hno, noRestritoCom, Literal.vale, hlv]
            | e a c =>
                have hac : a < k ∧ c < k := hv k (No.e a c) hno
                have haml : s.mapa[a]?.getD 0 < s.tabela.length := by
                  apply hs.2.2
                  apply getD_mapa_mem
                  omega
                have hcml : s.mapa[c]?.getD 0 < s.tabela.length := by
                  apply hs.2.2
                  apply getD_mapa_mem
                  omega
                have hrf : r.2 < f := by omega
                have hrootE : (internoE (s.mapa[a]?.getD 0) (s.mapa[c]?.getD 0) s.tabela).2 < f := by
                  simpa [r, internoRestritoCanonico, hno] using hrf
                have hE := avaliaID_internoE s.tabela hs.1 (s.mapa[a]?.getD 0)
                  (s.mapa[c]?.getD 0) haml hcml x f (by omega) (by omega) hrootE
                have hE' : avaliaID r.1 x f r.2 =
                    eOpcao (avaliaID s.tabela x f (s.mapa[a]?.getD 0))
                      (avaliaID s.tabela x f (s.mapa[c]?.getD 0)) := by
                  simpa [r, internoRestritoCanonico, hno] using hE
                have hleft : avaliaID s.tabela x f (s.mapa[a]?.getD 0) =
                    avaliaID t (Function.update x v b) f a :=
                  ih (by omega) a x f hac.1 (by omega) hflS
                have hright : avaliaID s.tabela x f (s.mapa[c]?.getD 0) =
                    avaliaID t (Function.update x v b) f c :=
                  ih (by omega) c x f hac.2 (by omega) hflS
                cases f with
                | zero => omega
                | succ F =>
                    conv_rhs => simp only [avaliaID, hno]
                    rw [hE', hleft, hright]
                    have hsa := avaliaID_estavel t (Function.update x v b) hv (F + 1) F a
                      (by omega) (by omega)
                    have hsc := avaliaID_estavel t (Function.update x v b) hv (F + 1) F c
                      (by omega) (by omega)
                    rw [hsa, hsc]
                    rfl
            | ou a c =>
                have hac : a < k ∧ c < k := hv k (No.ou a c) hno
                have haml : s.mapa[a]?.getD 0 < s.tabela.length := by
                  apply hs.2.2
                  apply getD_mapa_mem
                  omega
                have hcml : s.mapa[c]?.getD 0 < s.tabela.length := by
                  apply hs.2.2
                  apply getD_mapa_mem
                  omega
                have hrf : r.2 < f := by omega
                have hrootOU : (internoOU (s.mapa[a]?.getD 0) (s.mapa[c]?.getD 0) s.tabela).2 < f := by
                  simpa [r, internoRestritoCanonico, hno] using hrf
                have hOU := avaliaID_internoOU s.tabela hs.1 (s.mapa[a]?.getD 0)
                  (s.mapa[c]?.getD 0) haml hcml x f (by omega) (by omega) hrootOU
                have hOU' : avaliaID r.1 x f r.2 =
                    ouOpcao (avaliaID s.tabela x f (s.mapa[a]?.getD 0))
                      (avaliaID s.tabela x f (s.mapa[c]?.getD 0)) := by
                  simpa [r, internoRestritoCanonico, hno] using hOU
                have hleft : avaliaID s.tabela x f (s.mapa[a]?.getD 0) =
                    avaliaID t (Function.update x v b) f a :=
                  ih (by omega) a x f hac.1 (by omega) hflS
                have hright : avaliaID s.tabela x f (s.mapa[c]?.getD 0) =
                    avaliaID t (Function.update x v b) f c :=
                  ih (by omega) c x f hac.2 (by omega) hflS
                cases f with
                | zero => omega
                | succ F =>
                    conv_rhs => simp only [avaliaID, hno]
                    rw [hOU', hleft, hright]
                    have hsa := avaliaID_estavel t (Function.update x v b) hv (F + 1) F a
                      (by omega) (by omega)
                    have hsc := avaliaID_estavel t (Function.update x v b) hv (F + 1) F c
                      (by omega) (by omega)
                    rw [hsa, hsc]
                    rfl

/-- Restrição canônica de um ID depois de processar toda a tabela antiga. -/
def restringeIDMemoCanonico (t : List (No n)) (_hv : ValidaID t) (v : Fin n) (b : Bool)
    (base : List (No n)) (i : ℕ) : List (No n) × ℕ :=
  let r := restringeAteCanonico t v b base t.length
  (r.tabela, r.mapa[i]?.getD 0)

/-- A restrição canônica memoizada produz tabela válida, extensão da base e raiz válida. -/
theorem restringeIDMemoCanonico_propriedades (t : List (No n)) (hv : ValidaID t)
    (v : Fin n) (b : Bool) (base : List (No n)) (hb : ValidaID base) (i : ℕ) (hi : i < t.length) :
    let r := restringeIDMemoCanonico t hv v b base i
    ValidaID r.1 ∧ Extensao base r.1 ∧ r.2 < r.1.length := by
  let r := restringeAteCanonico t v b base t.length
  have hr := restringeAteCanonico_bom t hv v b base hb t.length
  have him : i < r.mapa.length := by
    rw [restringeAteCanonico_mapa_length]
    exact hi
  have hmem : r.mapa[i]?.getD 0 ∈ r.mapa := getD_mapa_mem r.mapa i him
  exact ⟨hr.1, hr.2.1, hr.2.2 _ hmem⟩

/-- A restrição canônica memoizada lê a tabela antiga após atualizar a letra. -/
theorem avaliaID_restringeIDMemoCanonico (t : List (No n)) (hv : ValidaID t)
    (v : Fin n) (b : Bool) (base : List (No n)) (hb : ValidaID base) (i : ℕ) (hi : i < t.length)
    (x : Fin n → Bool) (f : ℕ) (hif : i < f)
    (hfl : (restringeIDMemoCanonico t hv v b base i).1.length < f) :
    avaliaID (restringeIDMemoCanonico t hv v b base i).1 x f
      (restringeIDMemoCanonico t hv v b base i).2 =
      avaliaID t (Function.update x v b) f i := by
  exact avaliaID_restringeAteCanonico t hv v b base hb t.length (Nat.le_refl _) i x f hi hif hfl

/-- Eliminação existencial com canonicalização em cada nó das duas restrições. -/
def eliminaIDMemoCanonicaInterna (t : List (No n)) (hv : ValidaID t) (v : Fin n) (i : ℕ) :
    List (No n) × ℕ :=
  let a := restringeIDMemoCanonico t hv v false t i
  let b := restringeIDMemoCanonico t hv v true a.1 i
  internoOU a.2 b.2 b.1

/-- A eliminação internamente canônica preserva validade e todos os IDs antigos. -/
theorem eliminaIDMemoCanonicaInterna_propriedades (t : List (No n)) (hv : ValidaID t)
    (v : Fin n) (i : ℕ) (hi : i < t.length) :
    let r := eliminaIDMemoCanonicaInterna t hv v i
    ValidaID r.1 ∧ Extensao t r.1 ∧ r.2 < r.1.length := by
  let a := restringeIDMemoCanonico t hv v false t i
  have ha := restringeIDMemoCanonico_propriedades t hv v false t hv i hi
  let b := restringeIDMemoCanonico t hv v true a.1 i
  have hb := restringeIDMemoCanonico_propriedades t hv v true a.1 ha.1 i hi
  have hp := internoOU_propriedades b.1 hb.1 a.2 b.2
    (lt_of_lt_of_le ha.2.2 (extensao_length hb.2.1)) hb.2.2
  exact ⟨hp.1, extensao_trans ha.2.1 (extensao_trans hb.2.1 hp.2.1), hp.2.2⟩

/-- A eliminação internamente canônica lê a disjunção exata das duas faces. -/
theorem avaliaID_eliminaIDMemoCanonicaInterna (t : List (No n)) (hv : ValidaID t)
    (v : Fin n) (i : ℕ) (hi : i < t.length) (x : Fin n → Bool) (f : ℕ)
    (hif : i < f)
    (haf : (restringeIDMemoCanonico t hv v false t i).1.length < f)
    (hbf : (restringeIDMemoCanonico t hv v true
      (restringeIDMemoCanonico t hv v false t i).1 i).1.length < f)
    (hrf : (eliminaIDMemoCanonicaInterna t hv v i).2 < f) :
    avaliaID (eliminaIDMemoCanonicaInterna t hv v i).1 x f
      (eliminaIDMemoCanonicaInterna t hv v i).2 =
      ouOpcao (avaliaID t (Function.update x v false) f i)
        (avaliaID t (Function.update x v true) f i) := by
  let a := restringeIDMemoCanonico t hv v false t i
  have ha := restringeIDMemoCanonico_propriedades t hv v false t hv i hi
  let b := restringeIDMemoCanonico t hv v true a.1 i
  have hb := restringeIDMemoCanonico_propriedades t hv v true a.1 ha.1 i hi
  have haf' : a.2 < f := by
    have hroot : a.2 < a.1.length := by simpa [a] using ha.2.2
    have hlen : a.1.length < f := by simpa [a] using haf
    omega
  have hbf' : b.2 < f := by
    have hroot : b.2 < b.1.length := by simpa [a, b] using hb.2.2
    have hlen : b.1.length < f := by simpa [a, b] using hbf
    omega
  have hOU := avaliaID_internoOU b.1 hb.1 a.2 b.2
    (lt_of_lt_of_le ha.2.2 (extensao_length hb.2.1)) hb.2.2 x f haf' hbf' (by
      simpa [eliminaIDMemoCanonicaInterna, a, b] using hrf)
  have hleft0 := avaliaID_extensao hb.2.1 x ha.1 f a.2 ha.2.2 haf'
  have hleft1 := avaliaID_restringeIDMemoCanonico t hv v false t hv i hi x f hif (by
    simpa [a] using haf)
  have hright1 := avaliaID_restringeIDMemoCanonico t hv v true a.1 ha.1 i hi x f hif (by
    simpa [a, b] using hbf)
  change avaliaID (internoOU a.2 b.2 b.1).1 x f (internoOU a.2 b.2 b.1).2 = _
  rw [hOU, hleft0, hleft1, hright1]

/-- A leitura verdadeira da eliminação interna é exatamente o existencial booleano. -/
theorem avaliaID_eliminaIDMemoCanonicaInterna_existe (t : List (No n)) (hv : ValidaID t)
    (v : Fin n) (i : ℕ) (hi : i < t.length) (x : Fin n → Bool) (f : ℕ)
    (hif : i < f)
    (haf : (restringeIDMemoCanonico t hv v false t i).1.length < f)
    (hbf : (restringeIDMemoCanonico t hv v true
      (restringeIDMemoCanonico t hv v false t i).1 i).1.length < f)
    (hrf : (eliminaIDMemoCanonicaInterna t hv v i).2 < f) :
    avaliaID (eliminaIDMemoCanonicaInterna t hv v i).1 x f
      (eliminaIDMemoCanonicaInterna t hv v i).2 = some true ↔
      ∃ b, avaliaID t (Function.update x v b) f i = some true := by
  obtain ⟨v0, h0⟩ := avaliaID_presente t (Function.update x v false) hv f i hi hif
  obtain ⟨v1, h1⟩ := avaliaID_presente t (Function.update x v true) hv f i hi hif
  rw [avaliaID_eliminaIDMemoCanonicaInterna t hv v i hi x f hif haf hbf hrf]
  simp [ouOpcao, h0, h1]

/-- Forma canônica da eliminação interna, usando somente a tabela final como relógio. -/
theorem avaliaID_eliminaIDMemoCanonicaInterna_canonico (t : List (No n)) (hv : ValidaID t)
    (v : Fin n) (i : ℕ) (hi : i < t.length) (x : Fin n → Bool) :
    avaliaID (eliminaIDMemoCanonicaInterna t hv v i).1 x
      ((eliminaIDMemoCanonicaInterna t hv v i).1.length + 1)
      (eliminaIDMemoCanonicaInterna t hv v i).2 = some true ↔
      ∃ b, avaliaID t (Function.update x v b)
        ((eliminaIDMemoCanonicaInterna t hv v i).1.length + 1) i = some true := by
  let a := restringeIDMemoCanonico t hv v false t i
  have ha := restringeIDMemoCanonico_propriedades t hv v false t hv i hi
  let b := restringeIDMemoCanonico t hv v true a.1 i
  have hb := restringeIDMemoCanonico_propriedades t hv v true a.1 ha.1 i hi
  have hr := eliminaIDMemoCanonicaInterna_propriedades t hv v i hi
  have hp := internoOU_propriedades b.1 hb.1 a.2 b.2
    (lt_of_lt_of_le ha.2.2 (extensao_length hb.2.1)) hb.2.2
  have hextB : Extensao b.1 (eliminaIDMemoCanonicaInterna t hv v i).1 := by
    simpa [eliminaIDMemoCanonicaInterna, a, b] using hp.2.1
  have hextA : Extensao a.1 (eliminaIDMemoCanonicaInterna t hv v i).1 :=
    extensao_trans hb.2.1 hextB
  have haf : a.1.length < (eliminaIDMemoCanonicaInterna t hv v i).1.length + 1 := by
    have hlen := extensao_length hextA
    omega
  have hbf : b.1.length < (eliminaIDMemoCanonicaInterna t hv v i).1.length + 1 := by
    have hlen := extensao_length hextB
    omega
  apply avaliaID_eliminaIDMemoCanonicaInterna_existe t hv v i hi x _ (by
    have hlen := extensao_length hr.2.1
    omega) (by simpa [a] using haf) (by simpa [a, b] using hbf) (by omega)

/-- Passo de suporte usando a eliminação internamente canônica. -/
def passoVariavelCanonicoInterno (s : EstadoPendente n) (hv : ValidaID s.tabela) (v : Fin n) :
    EstadoPendente n :=
  let suporte : List Bool := suporteTabela s.tabela v
  let j : List (No n) × ℕ := juntaIDsCanonica s.tabela (dentroComSuporte suporte s.raizes)
  have hd : ∀ i ∈ dentroComSuporte suporte s.raizes, i < s.tabela.length := by
    intro i hi
    have hi' : i ∈ dentroComSuporte (suporteTabela s.tabela v) s.raizes := by simpa [suporte] using hi
    rw [dentroComSuporte_e s.tabela hv v s.raizes s.hb] at hi'
    exact s.hb i (mem_dentroDaVariavel.mp hi').1
  have hjp : ValidaID j.1 ∧ Extensao s.tabela j.1 ∧ j.2 < j.1.length := by
    simpa [j] using juntaIDsCanonica_propriedades s.tabela hv (dentroComSuporte suporte s.raizes) hd
  let e : List (No n) × ℕ := eliminaIDMemoCanonicaInterna j.1 hjp.1 v j.2
  have hep : ValidaID e.1 ∧ Extensao j.1 e.1 ∧ e.2 < e.1.length := by
    simpa [e] using eliminaIDMemoCanonicaInterna_propriedades j.1 hjp.1 v j.2 hjp.2.2
  { tabela := e.1
    raizes := foraComSuporte suporte s.raizes ++ [e.2]
    hb := by
      intro i hi
      rcases List.mem_append.mp hi with hi | hi
      · have hi' : i ∈ foraComSuporte (suporteTabela s.tabela v) s.raizes := by simpa [suporte] using hi
        rw [foraComSuporte_e s.tabela hv v s.raizes s.hb] at hi'
        have hir := (mem_foraDaVariavel.mp hi').1
        exact lt_of_lt_of_le (s.hb i hir)
          (extensao_length (extensao_trans hjp.2.1 hep.2.1))
      · have hie : i = e.2 := by simpa using hi
        subst i
        exact hep.2.2 }

/-- O passo com restrição interna canônica preserva a validade global. -/
theorem passoVariavelCanonicoInterno_validaID (s : EstadoPendente n) (hv : ValidaID s.tabela)
    (v : Fin n) : ValidaID (passoVariavelCanonicoInterno s hv v).tabela := by
  let suporte : List Bool := suporteTabela s.tabela v
  let j : List (No n) × ℕ := juntaIDsCanonica s.tabela (dentroComSuporte suporte s.raizes)
  have hd : ∀ i ∈ dentroComSuporte suporte s.raizes, i < s.tabela.length := by
    intro i hi
    have hi' : i ∈ dentroComSuporte (suporteTabela s.tabela v) s.raizes := by simpa [suporte] using hi
    rw [dentroComSuporte_e s.tabela hv v s.raizes s.hb] at hi'
    exact s.hb i (mem_dentroDaVariavel.mp hi').1
  have hjp := juntaIDsCanonica_propriedades s.tabela hv (dentroComSuporte suporte s.raizes) hd
  have hep := eliminaIDMemoCanonicaInterna_propriedades j.1 hjp.1 v j.2 hjp.2.2
  simpa [passoVariavelCanonicoInterno, suporte, j] using hep.1

/-- O passo interno realiza exatamente a eliminação existencial da variável. -/
theorem leituraPendente_passoVariavelCanonicoInterno (s : EstadoPendente n)
    (hv : ValidaID s.tabela) (v : Fin n) (x : Fin n → Bool) :
    leituraPendente (passoVariavelCanonicoInterno s hv v) x = true ↔
      ∃ b, leituraPendente s (Function.update x v b) = true := by
  let suporte : List Bool := suporteTabela s.tabela v
  let j : List (No n) × ℕ := juntaIDsCanonica s.tabela (dentroComSuporte suporte s.raizes)
  have hd : ∀ i ∈ dentroComSuporte suporte s.raizes, i < s.tabela.length := by
    intro i hi
    have hi' : i ∈ dentroComSuporte (suporteTabela s.tabela v) s.raizes := by simpa [suporte] using hi
    rw [dentroComSuporte_e s.tabela hv v s.raizes s.hb] at hi'
    exact s.hb i (mem_dentroDaVariavel.mp hi').1
  have hjp : ValidaID j.1 ∧ Extensao s.tabela j.1 ∧ j.2 < j.1.length := by
    simpa [j] using juntaIDsCanonica_propriedades s.tabela hv (dentroComSuporte suporte s.raizes) hd
  let e : List (No n) × ℕ := eliminaIDMemoCanonicaInterna j.1 hjp.1 v j.2
  have hep : ValidaID e.1 ∧ Extensao j.1 e.1 ∧ e.2 < e.1.length := by
    simpa [e] using eliminaIDMemoCanonicaInterna_propriedades j.1 hjp.1 v j.2 hjp.2.2
  have hext : Extensao s.tabela e.1 := extensao_trans hjp.2.1 hep.2.1
  have hfora_eq : foraComSuporte suporte s.raizes = foraDaVariavel s.tabela v s.raizes := by
    simpa [suporte] using foraComSuporte_e s.tabela hv v s.raizes s.hb
  have hdentro_eq : dentroComSuporte suporte s.raizes = dentroDaVariavel s.tabela v s.raizes := by
    simpa [suporte] using dentroComSuporte_e s.tabela hv v s.raizes s.hb
  let f : ℕ := (passoVariavelCanonicoInterno s hv v).tabela.length + 1
  have hfe : f = e.1.length + 1 := rfl
  have hf : ∀ i ∈ s.raizes, i + 1 < f := by
    intro i hi
    have hi0 := s.hb i hi
    have hlen := extensao_length hext
    omega
  have hfl : j.1.length ≤ f := by
    have hlen := extensao_length hep.2.1
    omega
  change avaliaRaizesCom f e.1 x (foraComSuporte suporte s.raizes ++ [e.2]) = true ↔
    ∃ b, avaliaPendente (s.tabela.length + 1) s (Function.update x v b) = true
  have hfora_ext : avaliaRaizesCom f e.1 x (foraComSuporte suporte s.raizes) =
      avaliaRaizesCom f s.tabela x (foraComSuporte suporte s.raizes) := by
    unfold avaliaRaizesCom
    apply all_eq_of_pointwise
    intro i hi
    have hi' : i ∈ foraDaVariavel s.tabela v s.raizes := by rwa [← hfora_eq]
    have hir := (mem_foraDaVariavel.mp hi').1
    have hfi := hf i hir
    rw [avaliaID_extensao hext x hv f i (s.hb i hir) (by omega)]
  have hfora_update (b : Bool) :
      avaliaRaizesCom f s.tabela (Function.update x v b) (foraComSuporte suporte s.raizes) =
        avaliaRaizesCom f s.tabela x (foraComSuporte suporte s.raizes) := by
    rw [hfora_eq]
    exact avaliaRaizesCom_fora_update s.tabela hv v s.raizes s.hb x b f
      (fun i hi => by have h := hf i hi; omega)
  have hjunta (b : Bool) :
      avaliaID j.1 (Function.update x v b) f j.2 =
        some (avaliaRaizesCom f s.tabela (Function.update x v b) (dentroComSuporte suporte s.raizes)) := by
    have hj := avaliaID_juntaIDsCanonica s.tabela hv (dentroComSuporte suporte s.raizes) hd
      (Function.update x v b) f (fun i hi => by
        have hi' : i ∈ dentroDaVariavel s.tabela v s.raizes := by rwa [← hdentro_eq]
        exact hf i (mem_dentroDaVariavel.mp hi').1) hfl
    simpa only [avaliaRaizesCom, j] using hj
  have hetrue : avaliaID e.1 x f e.2 = some true ↔
      ∃ b, avaliaRaizesCom f s.tabela (Function.update x v b)
        (dentroComSuporte suporte s.raizes) = true := by
    have he := avaliaID_eliminaIDMemoCanonicaInterna_canonico j.1 hjp.1 v j.2 hjp.2.2 x
    have he' : avaliaID e.1 x f e.2 = some true ↔
        ∃ b, avaliaID j.1 (Function.update x v b) f j.2 = some true := by
      simpa [e, f, passoVariavelCanonicoInterno, suporte, j] using he
    rw [he']
    simp_rw [hjunta]
    simp
  have hstable (b : Bool) :
      avaliaRaizesCom f s.tabela (Function.update x v b) s.raizes =
        avaliaRaizesCom (s.tabela.length + 1) s.tabela (Function.update x v b) s.raizes := by
    exact avaliaLista_estavel s.tabela hv (Function.update x v b) f (s.tabela.length + 1)
      s.raizes (fun i hi => by have h := hf i hi; omega) (fun i hi => by have h := s.hb i hi; omega)
  have hpart (b : Bool) :
      avaliaRaizesCom f s.tabela (Function.update x v b) s.raizes = true ↔
        avaliaRaizesCom f s.tabela x (foraComSuporte suporte s.raizes) = true ∧
          avaliaRaizesCom f s.tabela (Function.update x v b)
            (dentroComSuporte suporte s.raizes) = true := by
    rw [hfora_eq, hdentro_eq, avaliaRaizesCom_particao,
      avaliaRaizesCom_fora_update s.tabela hv v s.raizes s.hb x b f
        (fun i hi => by have h := hf i hi; omega)]
  have horig (b : Bool) :
      avaliaPendente (s.tabela.length + 1) s (Function.update x v b) = true ↔
        avaliaRaizesCom f s.tabela (Function.update x v b) s.raizes = true := by
    unfold avaliaPendente
    rw [← hstable b]
  have hfinal (b : Bool) :
      avaliaPendente (s.tabela.length + 1) s (Function.update x v b) = true ↔
        avaliaRaizesCom f s.tabela x (foraComSuporte suporte s.raizes) = true ∧
          avaliaRaizesCom f s.tabela (Function.update x v b)
            (dentroComSuporte suporte s.raizes) = true :=
    (horig b).trans (hpart b)
  rw [avaliaRaizesCom_append_eq_true, avaliaRaizesCom_singleton_eq_true, hfora_ext, hetrue]
  simp_rw [hfinal]
  constructor
  · rintro ⟨ha, b, hb⟩
    exact ⟨b, ha, hb⟩
  · rintro ⟨b, ha, hb⟩
    exact ⟨ha, b, hb⟩

/-- Passo interno seguido da compactação ordenada dos nós vivos. -/
def passoVariavelCanonicoInternoCompactado (s : EstadoPendente n) (hv : ValidaID s.tabela)
    (v : Fin n) : EstadoPendente n :=
  compactaPendenteOrdenado (passoVariavelCanonicoInterno s hv v)
    (passoVariavelCanonicoInterno_validaID s hv v)

/-- O passo interno compactado preserva a validade global. -/
theorem passoVariavelCanonicoInternoCompactado_validaID (s : EstadoPendente n)
    (hv : ValidaID s.tabela) (v : Fin n) :
    ValidaID (passoVariavelCanonicoInternoCompactado s hv v).tabela := by
  exact compactaPendenteOrdenado_validaID _ _

/-- A compactação depois do passo interno preserva a leitura existencial. -/
theorem leituraPendente_passoVariavelCanonicoInternoCompactado (s : EstadoPendente n)
    (hv : ValidaID s.tabela) (v : Fin n) (x : Fin n → Bool) :
    leituraPendente (passoVariavelCanonicoInternoCompactado s hv v) x = true ↔
      ∃ b, leituraPendente s (Function.update x v b) = true := by
  let u := passoVariavelCanonicoInterno s hv v
  have hu : ValidaID u.tabela := passoVariavelCanonicoInterno_validaID s hv v
  let c := compactaPendenteOrdenado u hu
  have hc : ValidaID c.tabela := compactaPendenteOrdenado_validaID u hu
  have hlen : c.tabela.length ≤ u.tabela.length := compactaPendenteOrdenado_nao_aumenta u hu
  have hstable : avaliaPendente (c.tabela.length + 1) c x =
      avaliaPendente (u.tabela.length + 1) c x := by
    exact avaliaLista_estavel c.tabela hc x (c.tabela.length + 1) (u.tabela.length + 1)
      c.raizes (fun i hi => by have h := c.hb i hi; omega) (fun i hi => by have h := c.hb i hi; omega)
  have hcompact : avaliaPendente (u.tabela.length + 1) c x = avaliaPendente (u.tabela.length + 1) u x := by
    exact avaliaPendente_compactaOrdenado u hu x (u.tabela.length + 1)
      (fun i hi => by have h := u.hb i hi; omega)
  change avaliaPendente (c.tabela.length + 1) c x = true ↔ _
  rw [hstable, hcompact]
  exact leituraPendente_passoVariavelCanonicoInterno s hv v x

/-- Passo interno compactado no estado que transporta validade. -/
def passoValidoCompactadoInterno (s : EstadoValido n) (v : Fin n) : EstadoValido n where
  estado := passoVariavelCanonicoInternoCompactado s.estado s.valida v
  valida := passoVariavelCanonicoInternoCompactado_validaID s.estado s.valida v

@[simp] theorem passoValidoCompactadoInterno_estado (s : EstadoValido n) (v : Fin n) :
    (passoValidoCompactadoInterno s v).estado =
      passoVariavelCanonicoInternoCompactado s.estado s.valida v := rfl

/-- Compacta um estado válido sem alterar sua interface de prova. -/
def compactaValido {n : ℕ} (s : EstadoValido n) : EstadoValido n where
  estado := compactaPendenteOrdenado s.estado s.valida
  valida := compactaPendenteOrdenado_validaID s.estado s.valida

@[simp] theorem compactaValido_estado {n : ℕ} (s : EstadoValido n) :
    (compactaValido s).estado = compactaPendenteOrdenado s.estado s.valida := rfl

/-- A compactação de um estado válido preserva sua leitura conjunta. -/
theorem leituraPendente_compactaValido {n : ℕ} (s : EstadoValido n) (x : Fin n → Bool) :
    leituraPendente (compactaValido s).estado x = leituraPendente s.estado x := by
  let c := compactaPendenteOrdenado s.estado s.valida
  have hc : ValidaID c.tabela := compactaPendenteOrdenado_validaID s.estado s.valida
  have hlen : c.tabela.length ≤ s.estado.tabela.length :=
    compactaPendenteOrdenado_nao_aumenta s.estado s.valida
  have hstable : avaliaPendente (c.tabela.length + 1) c x =
      avaliaPendente (s.estado.tabela.length + 1) c x := by
    exact avaliaLista_estavel c.tabela hc x (c.tabela.length + 1) (s.estado.tabela.length + 1)
      c.raizes (fun i hi => by have h := c.hb i hi; omega)
        (fun i hi => by have h := c.hb i hi; omega)
  have hcompact : avaliaPendente (s.estado.tabela.length + 1) c x =
      avaliaPendente (s.estado.tabela.length + 1) s.estado x := by
    exact avaliaPendente_compactaOrdenado s.estado s.valida x (s.estado.tabela.length + 1)
      (fun i hi => by have h := s.estado.hb i hi; omega)
  change avaliaPendente (c.tabela.length + 1) c x =
    avaliaPendente (s.estado.tabela.length + 1) s.estado x
  rw [hstable, hcompact]

/-- Estado inicial canônico de um DAG arbitrário. -/
def inicialDagCanonico (d : Dag n) : EstadoValido n :=
  let r := internoDAGCanonica d []
  { estado :=
      { tabela := r.1
        raizes := [r.2]
        hb := by
          intro i hi
          have hie : i = r.2 := by simpa using hi
          subst i
          exact (internoDAGCanonica_propriedades d [] (by intro i no h; simp at h)).2.2 }
    valida := (internoDAGCanonica_propriedades d [] (by intro i no h; simp at h)).1 }

/-- A inicialização de um DAG lê exatamente esse DAG. -/
theorem leitura_inicialDagCanonico (d : Dag n) (x : Fin n → Bool) :
    leituraPendente (inicialDagCanonico d).estado x = true ↔ avalia x d = true := by
  have hv0 : ValidaID ([] : List (No n)) := by intro i no h; simp at h
  have haval := avaliaID_internoDAGCanonica d x []
    ((internoDAGCanonica d []).1.length + 1) hv0 (by omega)
  unfold leituraPendente avaliaPendente
  change avaliaRaizesCom ((internoDAGCanonica d []).1.length + 1)
    (internoDAGCanonica d []).1 x [(internoDAGCanonica d []).2] = true ↔ _
  rw [avaliaRaizesCom_singleton_eq_true, haval]
  simp

/-- A inicialização de CNF é a inicialização do seu DAG. -/
theorem inicialSuporteCanonico_e_inicialDag (f : CNF n) :
    inicialSuporteCanonico f = inicialDagCanonico (dagFormula f) := rfl

/-- Inicialização limpa de um DAG arbitrário. -/
def inicialDagCanonicoCompactado (d : Dag n) : EstadoValido n :=
  compactaValido (inicialDagCanonico d)

/-- A inicialização limpa de um DAG preserva sua leitura. -/
theorem leitura_inicialDagCanonicoCompactado (d : Dag n) (x : Fin n → Bool) :
    leituraPendente (inicialDagCanonicoCompactado d).estado x = true ↔ avalia x d = true := by
  unfold inicialDagCanonicoCompactado
  rw [leituraPendente_compactaValido]
  exact leitura_inicialDagCanonico d x

/-- Inicialização canônica já na forma limpa, sem nós inalcançáveis. -/
def inicialSuporteCanonicoCompactado (f : CNF n) : EstadoValido n :=
  compactaValido (inicialSuporteCanonico f)

/-- A inicialização canônica compactada lê exatamente a fórmula. -/
theorem leitura_inicialSuporteCanonicoCompactado (f : CNF n) (x : Fin n → Bool) :
    leituraPendente (inicialSuporteCanonicoCompactado f).estado x = true ↔
      avalia x (dagFormula f) = true := by
  unfold inicialSuporteCanonicoCompactado
  rw [leituraPendente_compactaValido]
  exact leitura_inicialSuporteCanonico f x

/-- As duas inicializações limpas coincidem na fórmula vista como DAG. -/
theorem inicialSuporteCanonicoCompactado_e_dag (f : CNF n) :
    inicialSuporteCanonicoCompactado f = inicialDagCanonicoCompactado (dagFormula f) := rfl

/-- Iteração com restrição interna canônica e compactação após cada variável. -/
def iteraSuporteCompactadoInterno : List (Fin n) → EstadoValido n → EstadoValido n
  | [], s => s
  | v :: vs, s => iteraSuporteCompactadoInterno vs (passoValidoCompactadoInterno s v)

/-- A iteração interna abre exatamente as variáveis da lista. -/
theorem leitura_iteraSuporteCompactadoInterno (vs : List (Fin n)) (s : EstadoValido n)
    (x : Fin n → Bool) :
    leituraPendente (iteraSuporteCompactadoInterno vs s).estado x = true ↔
      ∃ y, concordaFora vs x y ∧ leituraPendente s.estado y = true := by
  induction vs generalizing s x with
  | nil =>
      simp only [iteraSuporteCompactadoInterno]
      constructor
      · intro h
        exact ⟨x, by simp [concordaFora], h⟩
      · rintro ⟨y, h, hy⟩
        have hyx : y = x := funext fun i => h i (by simp)
        rwa [hyx] at hy
  | cons i is ih =>
      simp only [iteraSuporteCompactadoInterno]
      rw [ih]
      simp only [passoValidoCompactadoInterno_estado]
      simp_rw [leituraPendente_passoVariavelCanonicoInternoCompactado]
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

/-- Depois de todas as variáveis, a leitura interna não depende da palavra inicial. -/
theorem leitura_iteraSuporteCompactadoInterno_todas (s : EstadoValido n) (x : Fin n → Bool) :
    leituraPendente (iteraSuporteCompactadoInterno (List.finRange n) s).estado x = true ↔
      ∃ y, leituraPendente s.estado y = true := by
  rw [leitura_iteraSuporteCompactadoInterno]
  constructor
  · rintro ⟨y, _, hy⟩
    exact ⟨y, hy⟩
  · rintro ⟨y, hy⟩
    refine ⟨y, ?_, hy⟩
    intro i hi
    simp at hi

/-- Decisor SAT inteiramente canônico, inclusive dentro de cada restrição. -/
def decideSuporteCompactadoCanonicoInterno (f : CNF n) : Bool :=
  leituraPendente (iteraSuporteCompactadoInterno (List.finRange n)
    (inicialSuporteCanonico f)).estado (fun _ => false)

/-- O decisor internamente canônico é exatamente SAT. -/
theorem decideSuporteCompactadoCanonicoInterno_e_sat (f : CNF n) :
    decideSuporteCompactadoCanonicoInterno f = true ↔ SAT f := by
  unfold decideSuporteCompactadoCanonicoInterno
  rw [leitura_iteraSuporteCompactadoInterno_todas]
  constructor
  · rintro ⟨y, hy⟩
    exact (dagFormula_sat f).mp ⟨y, (leitura_inicialSuporteCanonico f y).mp hy⟩
  · intro h
    obtain ⟨y, hy⟩ := (dagFormula_sat f).mpr h
    exact ⟨y, (leitura_inicialSuporteCanonico f y).mpr hy⟩

/-- Na entrada crua, o decisor internamente canônico é `decideSAT`. -/
theorem decideSuporteCompactadoCanonicoInterno_paraCNF (f : FormulaCrua) :
    decideSuporteCompactadoCanonicoInterno (paraCNF f) = decideSAT f := by
  apply Bool.eq_iff_iff.mpr
  rw [decideSuporteCompactadoCanonicoInterno_e_sat]
  classical
  unfold decideSAT
  rw [decide_eq_true_eq]
  exact (sat_cru_sse_sat f).symm.trans (satisfazivel_iff_satcru f).symm

/-- A fronteira escrita para a variante com canonicalização interna. -/
def FronteiraDoCompactadoCanonicoInterno : Prop :=
  Nonempty (Turing.TM2ComputableInPolyTime codificaSoFormula codificaSaida
    (fun f => decideSuporteCompactadoCanonicoInterno (paraCNF f)))

/-- Existir uma TM2 polinomial para a variante interna é exatamente `AFronteira`. -/
theorem fronteiraDoCompactadoCanonicoInterno_e_fronteira :
    FronteiraDoCompactadoCanonicoInterno ↔ AFronteira := by
  unfold FronteiraDoCompactadoCanonicoInterno AFronteira
  simp only [decideSuporteCompactadoCanonicoInterno_paraCNF]


end TGLExt.RestricaoInternaCanonica


namespace TGLExt.FormaIsomorfa

open TGLExt.ODAGDaEliminacao

variable {n : ℕ}

/-- Renomeia os filhos de um nó, preservando sua operação e suas folhas. -/
def mapaNo (ρ : ℕ → ℕ) : No n → No n
  | .falso => .falso
  | .verdadeiro => .verdadeiro
  | .letra l => .letra l
  | .e a b => .e (ρ a) (ρ b)
  | .ou a b => .ou (ρ a) (ρ b)

/-- Isomorfismo explícito entre tabelas por IDs e suas raízes. -/
structure IsomorfismoIDs (A B : EstadoPendente n) where
  para : ℕ → ℕ
  volta : ℕ → ℕ
  nos_para : ∀ i no, A.tabela[i]? = some no →
    B.tabela[para i]? = some (mapaNo para no)
  nos_volta : ∀ i no, B.tabela[i]? = some no →
    A.tabela[volta i]? = some (mapaNo volta no)
  para_volta : ∀ i, i < A.tabela.length → volta (para i) = i
  volta_para : ∀ i, i < B.tabela.length → para (volta i) = i
  raizes : B.raizes = A.raizes.map para

/-- Um lookup com resultado força o ID a estar dentro da tabela. -/
theorem indice_valido_de_getElem {t : List (No n)} {i : ℕ} {no : No n}
    (h : t[i]? = some no) : i < t.length := by
  by_contra hc
  rw [List.getElem?_eq_none (by omega)] at h
  cases h

/-- IDs isomorfos têm exatamente o mesmo número de nomes. -/
theorem tamanho_de_isomorfismo {A B : EstadoPendente n} (e : IsomorfismoIDs A B) :
    A.tabela.length = B.tabela.length := by
  let f : Fin A.tabela.length → Fin B.tabela.length := fun i =>
    ⟨e.para i.val, by
      have hi : A.tabela[i.val]? = some A.tabela[i.val] := List.getElem?_eq_getElem i.isLt
      exact indice_valido_de_getElem (e.nos_para i.val _ hi)⟩
  let g : Fin B.tabela.length → Fin A.tabela.length := fun i =>
    ⟨e.volta i.val, by
      have hi : B.tabela[i.val]? = some B.tabela[i.val] := List.getElem?_eq_getElem i.isLt
      exact indice_valido_de_getElem (e.nos_volta i.val _ hi)⟩
  have hleft : Function.LeftInverse g f := by
    intro i
    apply Fin.ext
    exact e.para_volta i.val i.isLt
  have hright : Function.RightInverse g f := by
    intro i
    apply Fin.ext
    exact e.volta_para i.val i.isLt
  let equiv : Fin A.tabela.length ≃ Fin B.tabela.length := ⟨f, g, hleft, hright⟩
  have hc := Fintype.card_congr equiv
  simpa using hc

/-- Renomeações compostas agem nos nós pela composição. -/
theorem mapaNo_comp (ρ σ : ℕ → ℕ) (no : No n) :
    mapaNo σ (mapaNo ρ no) = mapaNo (fun i => σ (ρ i)) no := by
  cases no <;> rfl

/-- O isomorfismo de identidade. -/
def IsomorfismoIDs.refl (A : EstadoPendente n) : IsomorfismoIDs A A where
  para := id
  volta := id
  nos_para := by
    intro i no h
    cases no <;> simpa [mapaNo] using h
  nos_volta := by
    intro i no h
    cases no <;> simpa [mapaNo] using h
  para_volta := by intro i hi; rfl
  volta_para := by intro i hi; rfl
  raizes := by simp

/-- Reverter as raízes usa a inversa somente nos IDs válidos. -/
theorem mapa_volta_para {A B : EstadoPendente n} (e : IsomorfismoIDs A B)
    (l : List ℕ) (hl : ∀ i ∈ l, i < A.tabela.length) :
    (l.map e.para).map e.volta = l := by
  induction l with
  | nil => rfl
  | cons a l ih =>
      simp only [List.map_cons]
      rw [e.para_volta a (hl a (by simp))]
      congr
      exact ih (fun i hi => hl i (by simp [hi]))

/-- O inverso de um isomorfismo de IDs. -/
def IsomorfismoIDs.symm {A B : EstadoPendente n} (e : IsomorfismoIDs A B) :
    IsomorfismoIDs B A where
  para := e.volta
  volta := e.para
  nos_para := e.nos_volta
  nos_volta := e.nos_para
  para_volta := e.volta_para
  volta_para := e.para_volta
  raizes := by
    rw [e.raizes]
    exact (mapa_volta_para e A.raizes A.hb).symm

/-- Composição de isomorfismos de IDs. -/
def IsomorfismoIDs.comp {A B C : EstadoPendente n} (e : IsomorfismoIDs A B)
    (f : IsomorfismoIDs B C) : IsomorfismoIDs A C where
  para := fun i => f.para (e.para i)
  volta := fun i => e.volta (f.volta i)
  nos_para := by
    intro i no h
    have h1 := e.nos_para i no h
    have h2 := f.nos_para _ _ h1
    simpa only [mapaNo_comp] using h2
  nos_volta := by
    intro i no h
    have h1 := f.nos_volta i no h
    have h2 := e.nos_volta _ _ h1
    simpa only [mapaNo_comp] using h2
  para_volta := by
    intro i hi
    have hpara : e.para i < B.tabela.length := by
      have h0 : A.tabela[i]? = some A.tabela[i] := List.getElem?_eq_getElem hi
      exact indice_valido_de_getElem (e.nos_para i _ h0)
    rw [f.para_volta _ hpara, e.para_volta _ hi]
  volta_para := by
    intro i hi
    have hvolta : f.volta i < B.tabela.length := by
      have h0 : C.tabela[i]? = some C.tabela[i] := List.getElem?_eq_getElem hi
      exact indice_valido_de_getElem (f.nos_volta i _ h0)
    rw [e.volta_para _ hvolta, f.volta_para _ hi]
  raizes := by
    rw [f.raizes, e.raizes, List.map_map]
    rfl

/-- Um isomorfismo preserva a avaliação de todo ID válido. -/
theorem avaliaID_isomorfismo {A B : EstadoPendente n} (e : IsomorfismoIDs A B)
    (hvA : ValidaID A.tabela) (x : Fin n → Bool) :
    ∀ (f i : ℕ), i < A.tabela.length → i < f →
      avaliaID B.tabela x f (e.para i) = avaliaID A.tabela x f i := by
  intro f
  induction f with
  | zero => intros; omega
  | succ F ih =>
      intro i hi hif
      cases hno : A.tabela[i]? with
      | none =>
          have h0 := List.getElem?_eq_getElem hi
          rw [hno] at h0
          cases h0
      | some no =>
          have hn := e.nos_para i no hno
          cases no with
          | falso => simp [avaliaID, hno, hn, mapaNo]
          | verdadeiro => simp [avaliaID, hno, hn, mapaNo]
          | letra l => simp [avaliaID, hno, hn, mapaNo]
          | e a b =>
              have hab : a < i ∧ b < i := hvA i _ hno
              simp only [avaliaID, hno, hn, mapaNo]
              rw [ih a (by omega) (by omega), ih b (by omega) (by omega)]
          | ou a b =>
              have hab : a < i ∧ b < i := hvA i _ hno
              simp only [avaliaID, hno, hn, mapaNo]
              rw [ih a (by omega) (by omega), ih b (by omega) (by omega)]

/-- Um isomorfismo preserva a avaliação conjunta das raízes com o mesmo combustível. -/
theorem avaliaPendente_isomorfismo {A B : EstadoPendente n} (e : IsomorfismoIDs A B)
    (hvA : ValidaID A.tabela) (x : Fin n → Bool) (f : ℕ)
    (hf : ∀ i ∈ A.raizes, i < f) :
    avaliaPendente f B x = avaliaPendente f A x := by
  unfold avaliaPendente avaliaRaizesCom
  rw [e.raizes, List.all_map]
  apply all_eq_of_pointwise
  intro i hi
  simp only [Function.comp_def]
  rw [avaliaID_isomorfismo e hvA x f i (A.hb i hi) (hf i hi)]

/-- Estados isomorfos têm exatamente a mesma leitura padrão. -/
theorem leituraPendente_isomorfismo {A B : EstadoPendente n} (e : IsomorfismoIDs A B)
    (hvA : ValidaID A.tabela) (x : Fin n → Bool) :
    leituraPendente B x = leituraPendente A x := by
  have hlen := tamanho_de_isomorfismo e
  unfold leituraPendente
  rw [← hlen]
  exact avaliaPendente_isomorfismo e hvA x (A.tabela.length + 1)
    (fun i hi => by have h := A.hb i hi; omega)

end TGLExt.FormaIsomorfa


namespace TGLExt.FormaIsomorfaExtensao

open TGLExt.ODAGDaEliminacao
open TGLExt.FormaIsomorfa

variable {n : ℕ}

/-- O mapa de ida de um isomorfismo leva IDs válidos em IDs válidos. -/
theorem para_valido {A B : EstadoPendente n} (e : IsomorfismoIDs A B)
    {i : ℕ} (hi : i < A.tabela.length) : e.para i < B.tabela.length := by
  have h : A.tabela[i]? = some A.tabela[i] := List.getElem?_eq_getElem hi
  exact indice_valido_de_getElem (e.nos_para i _ h)

/-- O mapa de volta também preserva validade. -/
theorem volta_valido {A B : EstadoPendente n} (e : IsomorfismoIDs A B)
    {i : ℕ} (hi : i < B.tabela.length) : e.volta i < A.tabela.length := by
  have h : B.tabela[i]? = some B.tabela[i] := List.getElem?_eq_getElem hi
  exact indice_valido_de_getElem (e.nos_volta i _ h)

/-- A condição sobre filhos é monotônica no limite do pai. -/
theorem filhosID_mono {no : No n} {a b : ℕ} (h : filhosID no a) (hab : a ≤ b) :
    filhosID no b := by
  cases no with
  | e x y => exact ⟨by have h' : x < a ∧ y < a := h; omega, by have h' : x < a ∧ y < a := h; omega⟩
  | ou x y => exact ⟨by have h' : x < a ∧ y < a := h; omega, by have h' : x < a ∧ y < a := h; omega⟩
  | _ => trivial

/-- Atualizar a renomeação no novo ID não altera nenhum nó antigo. -/
theorem mapaNo_update (ρ : ℕ → ℕ) (a b : ℕ) (no : No n) (hno : filhosID no a) :
    mapaNo (Function.update ρ a b) no = mapaNo ρ no := by
  cases no with
  | e x y =>
      have hxy : x < a ∧ y < a := hno
      simp only [mapaNo]
      rw [Function.update_of_ne (by omega), Function.update_of_ne (by omega)]
  | ou x y =>
      have hxy : x < a ∧ y < a := hno
      simp only [mapaNo]
      rw [Function.update_of_ne (by omega), Function.update_of_ne (by omega)]
  | _ => rfl

/-- A volta atualizada desfaz a ida também nos filhos de um nó acrescentado. -/
theorem mapaNo_update_volta {A B : EstadoPendente n} (e : IsomorfismoIDs A B)
    (no : No n) (hno : filhosID no A.tabela.length) :
    mapaNo (Function.update e.volta B.tabela.length A.tabela.length) (mapaNo e.para no) = no := by
  rw [mapaNo_comp]
  cases no with
  | e x y =>
      have hxy : x < A.tabela.length ∧ y < A.tabela.length := hno
      have hx := para_valido e hxy.1
      have hy := para_valido e hxy.2
      simp only [mapaNo]
      rw [Function.update_of_ne (by omega), Function.update_of_ne (by omega),
        e.para_volta x hxy.1, e.para_volta y hxy.2]
  | ou x y =>
      have hxy : x < A.tabela.length ∧ y < A.tabela.length := hno
      have hx := para_valido e hxy.1
      have hy := para_valido e hxy.2
      simp only [mapaNo]
      rw [Function.update_of_ne (by omega), Function.update_of_ne (by omega),
        e.para_volta x hxy.1, e.para_volta y hxy.2]
  | _ => rfl

/-- Uma lista de IDs antigos não vê a atualização reservada ao novo ID. -/
theorem mapa_update_validos (ρ : ℕ → ℕ) (a b : ℕ) (l : List ℕ)
    (hl : ∀ i ∈ l, i < a) : l.map (Function.update ρ a b) = l.map ρ := by
  induction l with
  | nil => rfl
  | cons i l ih =>
      simp only [List.map_cons]
      rw [Function.update_of_ne (by have h := hl i (by simp); omega)]
      rw [ih (fun j hj => hl j (by simp [hj]))]

/-- Acrescenta um nó sem alterar as raízes de um estado pendente. -/
def acrescentaEstado (A : EstadoPendente n) (no : No n) : EstadoPendente n where
  tabela := A.tabela ++ [no]
  raizes := A.raizes
  hb := by
    intro i hi
    have h := A.hb i hi
    simp only [List.length_append, List.length_singleton]
    omega

/-- Estende um isomorfismo acrescentando o mesmo nó, módulo a renomeação, dos dois lados. -/
def acrescentaIsomorfismo {A B : EstadoPendente n} (e : IsomorfismoIDs A B)
    (hvA : ValidaID A.tabela) (hvB : ValidaID B.tabela)
    (no : No n) (hno : filhosID no A.tabela.length) :
    IsomorfismoIDs (acrescentaEstado A no)
      (acrescentaEstado B (mapaNo e.para no)) where
  para := Function.update e.para A.tabela.length B.tabela.length
  volta := Function.update e.volta B.tabela.length A.tabela.length
  nos_para := by
    intro i noi hi
    change (A.tabela ++ [no])[i]? = some noi at hi
    change (B.tabela ++ [mapaNo e.para no])[
      Function.update e.para A.tabela.length B.tabela.length i]? =
      some (mapaNo (Function.update e.para A.tabela.length B.tabela.length) noi)
    by_cases hiA : i < A.tabela.length
    · have hi0 : A.tabela[i]? = some noi := by
        rw [List.getElem?_append_left hiA] at hi
        exact hi
      have hnode := e.nos_para i noi hi0
      have hfi : filhosID noi i := hvA i noi hi0
      have hfl : filhosID noi A.tabela.length := filhosID_mono hfi (Nat.le_of_lt hiA)
      have hupdate : Function.update e.para A.tabela.length B.tabela.length i = e.para i := by
        apply Function.update_of_ne
        omega
      rw [hupdate, mapaNo_update _ _ _ _ hfl]
      have hvalid : e.para i < B.tabela.length := para_valido e hiA
      rw [List.getElem?_append_left hvalid]
      exact hnode
    · have hlen : i < A.tabela.length + 1 := by
        have h := indice_valido_de_getElem hi
        simpa using h
      have hie : i = A.tabela.length := by omega
      subst i
      have hnoi : noi = no := by
        rw [List.getElem?_append_right (Nat.le_refl _), Nat.sub_self] at hi
        simpa using hi.symm
      subst noi
      rw [Function.update_self, mapaNo_update _ _ _ _ hno]
      rw [List.getElem?_append_right (Nat.le_refl _), Nat.sub_self]
      rfl
  nos_volta := by
    intro i noi hi
    change (B.tabela ++ [mapaNo e.para no])[i]? = some noi at hi
    change (A.tabela ++ [no])[
      Function.update e.volta B.tabela.length A.tabela.length i]? =
      some (mapaNo (Function.update e.volta B.tabela.length A.tabela.length) noi)
    by_cases hiB : i < B.tabela.length
    · have hi0 : B.tabela[i]? = some noi := by
        rw [List.getElem?_append_left hiB] at hi
        exact hi
      have hnode := e.nos_volta i noi hi0
      have hfi : filhosID noi i := hvB i noi hi0
      have hfl : filhosID noi B.tabela.length := filhosID_mono hfi (Nat.le_of_lt hiB)
      have hupdate : Function.update e.volta B.tabela.length A.tabela.length i = e.volta i := by
        apply Function.update_of_ne
        omega
      rw [hupdate, mapaNo_update _ _ _ _ hfl]
      have hvalid : e.volta i < A.tabela.length := volta_valido e hiB
      rw [List.getElem?_append_left hvalid]
      exact hnode
    · have hlen : i < B.tabela.length + 1 := by
        have h := indice_valido_de_getElem hi
        simpa using h
      have hie : i = B.tabela.length := by omega
      subst i
      have hnoi : noi = mapaNo e.para no := by
        rw [List.getElem?_append_right (Nat.le_refl _), Nat.sub_self] at hi
        simpa using hi.symm
      subst noi
      rw [Function.update_self, mapaNo_update_volta e no hno]
      rw [List.getElem?_append_right (Nat.le_refl _), Nat.sub_self]
      rfl
  para_volta := by
    intro i hi
    simp only [acrescentaEstado, List.length_append, List.length_singleton] at hi
    by_cases hiA : i < A.tabela.length
    · have hvalid : e.para i < B.tabela.length := para_valido e hiA
      have hupdate : Function.update e.para A.tabela.length B.tabela.length i = e.para i := by
        apply Function.update_of_ne
        omega
      rw [hupdate, Function.update_of_ne (by omega), e.para_volta i hiA]
    · have hie : i = A.tabela.length := by omega
      subst i
      simp
  volta_para := by
    intro i hi
    simp only [acrescentaEstado, List.length_append, List.length_singleton] at hi
    by_cases hiB : i < B.tabela.length
    · have hvalid : e.volta i < A.tabela.length := volta_valido e hiB
      have hupdate : Function.update e.volta B.tabela.length A.tabela.length i = e.volta i := by
        apply Function.update_of_ne
        omega
      rw [hupdate, Function.update_of_ne (by omega), e.volta_para i hiB]
    · have hie : i = B.tabela.length := by omega
      subst i
      simp
  raizes := by
    change B.raizes = A.raizes.map (Function.update e.para A.tabela.length B.tabela.length)
    exact e.raizes.trans
      (mapa_update_validos e.para A.tabela.length B.tabela.length A.raizes A.hb).symm

/-- Se a procura falha, o nó não pertence à lista. -/
theorem nao_mem_de_procuraNone (no : No n) (t : List (No n))
    (h : procuraNo no t = none) : no ∉ t := by
  induction t with
  | nil => simp
  | cons a as ih =>
      by_cases ha : a = no
      · subst a
        simp [procuraNo] at h
      · have hr : procuraNo no as = none := by
          cases hs : procuraNo no as with
          | none => rfl
          | some j => simp [procuraNo, ha, hs] at h
        have hnot := ih hr
        simp only [List.mem_cons, not_or]
        exact ⟨Ne.symm ha, hnot⟩

/-- Numa lista sem duplicatas, a procura retorna exatamente a posição do nó encontrado. -/
theorem procuraNo_unico (t : List (No n)) (ht : t.Nodup) {i : ℕ} {no : No n}
    (hi : t[i]? = some no) : procuraNo no t = some i := by
  induction t generalizing i with
  | nil => simp at hi
  | cons a as ih =>
      have hnod := List.nodup_cons.mp ht
      cases i with
      | zero =>
          have ha : a = no := by simpa using hi
          subst a
          simp [procuraNo]
      | succ i =>
          have hi' : as[i]? = some no := by simpa using hi
          have hne : a ≠ no := by
            intro h
            subst a
            have hia : i < as.length := indice_valido_de_getElem hi'
            have hget := List.getElem?_eq_getElem hia
            have hval : as[i] = no := Option.some.inj (hget.symm.trans hi')
            have hmem := List.getElem_mem hia
            apply hnod.1
            simpa [hval] using hmem
          simp [procuraNo, hne, ih hnod.2 hi']

/-- Acrescentar um item ausente preserva Nodup. -/
theorem nodup_snoc (t : List (No n)) (ht : t.Nodup) {no : No n} (hn : no ∉ t) :
    (t ++ [no]).Nodup := by
  induction t with
  | nil => simp
  | cons a as ih =>
      have hnod := List.nodup_cons.mp ht
      have hne : a ≠ no := by
        intro h
        subst a
        exact hn (by simp)
      have hnot : a ∉ as ++ [no] := by
        simp only [List.mem_append, List.mem_singleton, not_or]
        exact ⟨hnod.1, hne⟩
      apply List.nodup_cons.mpr
      exact ⟨hnot, ih hnod.2 (fun h => hn (by simp [h]))⟩

/-- O interning preserva Nodup. -/
theorem internoNo_nodup (no : No n) (t : List (No n)) (ht : t.Nodup) :
    (internoNo no t).1.Nodup := by
  cases h : procuraNo no t with
  | some i => simpa [internoNo, h] using ht
  | none =>
      have hn := nao_mem_de_procuraNone no t h
      simpa [internoNo, h] using nodup_snoc t ht hn

/-- A volta de um isomorfismo desfaz a ida em qualquer nó com filhos válidos. -/
theorem mapaNo_volta_para {A B : EstadoPendente n} (e : IsomorfismoIDs A B)
    (no : No n) (hno : filhosID no A.tabela.length) :
    mapaNo e.volta (mapaNo e.para no) = no := by
  rw [mapaNo_comp]
  cases no with
  | e a b =>
      have hab : a < A.tabela.length ∧ b < A.tabela.length := hno
      simp [mapaNo, e.para_volta a hab.1, e.para_volta b hab.2]
  | ou a b =>
      have hab : a < A.tabela.length ∧ b < A.tabela.length := hno
      simp [mapaNo, e.para_volta a hab.1, e.para_volta b hab.2]
  | _ => rfl

/-- Estado obtido por um interning, mantendo as raízes do estado de partida. -/
def estadoInternoNo (A : EstadoPendente n) (no : No n) : EstadoPendente n :=
  let r := internoNo no A.tabela
  { tabela := r.1
    raizes := A.raizes
    hb := by
      intro i hi
      have h := A.hb i hi
      exact lt_of_lt_of_le h (extensao_length (internoNo_extensao no A.tabela)) }

/-- O interning de um nó respeita isomorfismo, inclusive na escolha da raiz devolvida. -/
def internoNoIsomorfismo {A B : EstadoPendente n} (e : IsomorfismoIDs A B)
    (hvA : ValidaID A.tabela) (hvB : ValidaID B.tabela)
    (_ndA : A.tabela.Nodup) (ndB : B.tabela.Nodup)
    (no : No n) (hno : filhosID no A.tabela.length) :
    IsomorfismoIDs (estadoInternoNo A no)
      (estadoInternoNo B (mapaNo e.para no)) := by
  cases hA : procuraNo no A.tabela with
  | some i =>
      have hi := (procuraNo_some no A.tabela i hA).2
      have hn := e.nos_para i no hi
      have hB := procuraNo_unico B.tabela ndB hn
      simpa [estadoInternoNo, internoNo, hA, hB] using e
  | none =>
      have hB : procuraNo (mapaNo e.para no) B.tabela = none := by
        cases hs : procuraNo (mapaNo e.para no) B.tabela with
        | none => rfl
        | some j =>
            exfalso
            have hj := procuraNo_some (mapaNo e.para no) B.tabela j hs
            have hinv := e.nos_volta j _ hj.2
            rw [mapaNo_volta_para e no hno] at hinv
            have hvalid : e.volta j < A.tabela.length := volta_valido e hj.1
            have hget := List.getElem?_eq_getElem hvalid
            have hval : A.tabela[e.volta j] = no := Option.some.inj (hget.symm.trans hinv)
            have hmem := List.getElem_mem hvalid
            have hnot := nao_mem_de_procuraNone no A.tabela hA
            apply hnot
            simpa [hval] using hmem
      simpa [estadoInternoNo, internoNo, hA, hB, acrescentaEstado] using
        acrescentaIsomorfismo e hvA hvB no hno

/-- A presença de falso é invariante pelo mapa de ida de um isomorfismo. -/
theorem falso_no_para {A B : EstadoPendente n} (e : IsomorfismoIDs A B)
    {i : ℕ} (hi : i < A.tabela.length) :
    B.tabela[e.para i]? = some No.falso ↔ A.tabela[i]? = some No.falso := by
  constructor
  · intro h
    have hn := e.nos_volta (e.para i) No.falso h
    rw [e.para_volta i hi] at hn
    simpa [mapaNo] using hn
  · intro h
    have hn := e.nos_para i No.falso h
    simpa [mapaNo] using hn

/-- A presença de verdadeiro é invariante pelo mapa de ida. -/
theorem verdadeiro_no_para {A B : EstadoPendente n} (e : IsomorfismoIDs A B)
    {i : ℕ} (hi : i < A.tabela.length) :
    B.tabela[e.para i]? = some No.verdadeiro ↔ A.tabela[i]? = some No.verdadeiro := by
  constructor
  · intro h
    have hn := e.nos_volta (e.para i) No.verdadeiro h
    rw [e.para_volta i hi] at hn
    simpa [mapaNo] using hn
  · intro h
    have hn := e.nos_para i No.verdadeiro h
    simpa [mapaNo] using hn

/-- internoE sempre estende a tabela, mesmo quando devolve um filho. -/
theorem internoE_extensao (t : List (No n)) (a b : ℕ) : Extensao t (internoE a b t).1 := by
  unfold internoE
  split
  · exact internoNo_extensao _ _
  · split
    · exact extensao_refl _
    · split
      · exact extensao_refl _
      · split
        · exact extensao_refl _
        · exact internoNo_extensao _ _

/-- internoOU sempre estende a tabela, mesmo quando devolve um filho. -/
theorem internoOU_extensao (t : List (No n)) (a b : ℕ) : Extensao t (internoOU a b t).1 := by
  unfold internoOU
  split
  · exact internoNo_extensao _ _
  · split
    · exact extensao_refl _
    · split
      · exact extensao_refl _
      · split
        · exact extensao_refl _
        · exact internoNo_extensao _ _

/-- Estado produzido por internoE, mantendo as raízes. -/
def estadoInternoE (A : EstadoPendente n) (a b : ℕ) : EstadoPendente n :=
  let r := internoE a b A.tabela
  { tabela := r.1
    raizes := A.raizes
    hb := by
      intro i hi
      have h := A.hb i hi
      exact lt_of_lt_of_le h (extensao_length (internoE_extensao A.tabela a b)) }

/-- Estado produzido por internoOU, mantendo as raízes. -/
def estadoInternoOU (A : EstadoPendente n) (a b : ℕ) : EstadoPendente n :=
  let r := internoOU a b A.tabela
  { tabela := r.1
    raizes := A.raizes
    hb := by
      intro i hi
      have h := A.hb i hi
      exact lt_of_lt_of_le h (extensao_length (internoOU_extensao A.tabela a b)) }

/-- internoE respeita isomorfismo em todas as suas regras de simplificação. -/
def internoEIsomorfismo {A B : EstadoPendente n} (e : IsomorfismoIDs A B)
    (hvA : ValidaID A.tabela) (hvB : ValidaID B.tabela)
    (ndA : A.tabela.Nodup) (ndB : B.tabela.Nodup)
    {a b : ℕ} (ha : a < A.tabela.length) (hb : b < A.tabela.length) :
    IsomorfismoIDs (estadoInternoE A a b)
      (estadoInternoE B (e.para a) (e.para b)) := by
  have hfA : A.tabela[a]? = some No.falso ↔ B.tabela[e.para a]? = some No.falso :=
    (falso_no_para e ha).symm
  have hfB : A.tabela[b]? = some No.falso ↔ B.tabela[e.para b]? = some No.falso :=
    (falso_no_para e hb).symm
  have htA : A.tabela[a]? = some No.verdadeiro ↔ B.tabela[e.para a]? = some No.verdadeiro :=
    (verdadeiro_no_para e ha).symm
  have htB : A.tabela[b]? = some No.verdadeiro ↔ B.tabela[e.para b]? = some No.verdadeiro :=
    (verdadeiro_no_para e hb).symm
  by_cases h0 : A.tabela[a]? = some No.falso ∨ A.tabela[b]? = some No.falso
  · have h0B : B.tabela[e.para a]? = some No.falso ∨ B.tabela[e.para b]? = some No.falso := by
      simpa only [hfA, hfB] using h0
    simpa [estadoInternoE, estadoInternoNo, internoE, h0, h0B, mapaNo] using
      internoNoIsomorfismo e hvA hvB ndA ndB (No.falso (n := n)) trivial
  · have h0B : ¬(B.tabela[e.para a]? = some No.falso ∨ B.tabela[e.para b]? = some No.falso) := by
      simpa only [hfA, hfB] using h0
    have hfa : A.tabela[a]? ≠ some No.falso := fun h => h0 (Or.inl h)
    have hfb : A.tabela[b]? ≠ some No.falso := fun h => h0 (Or.inr h)
    have hfaB : B.tabela[e.para a]? ≠ some No.falso := fun h => h0B (Or.inl h)
    have hfbB : B.tabela[e.para b]? ≠ some No.falso := fun h => h0B (Or.inr h)
    by_cases hta : A.tabela[a]? = some No.verdadeiro
    · have htaB : B.tabela[e.para a]? = some No.verdadeiro := htA.mp hta
      simpa [estadoInternoE, internoE, hfa, hfb, hfaB, hfbB, hta, htaB] using e
    · have htaB : B.tabela[e.para a]? ≠ some No.verdadeiro := by
        simpa only [htA] using hta
      by_cases htb : A.tabela[b]? = some No.verdadeiro
      · have htbB : B.tabela[e.para b]? = some No.verdadeiro := htB.mp htb
        simpa [estadoInternoE, internoE, hfa, hfb, hfaB, hfbB, hta, htaB, htb, htbB] using e
      · have htbB : B.tabela[e.para b]? ≠ some No.verdadeiro := by
          simpa only [htB] using htb
        by_cases hab : a = b
        · have hpab : e.para a = e.para b := congrArg e.para hab
          simpa [estadoInternoE, internoE, hfa, hfb, hfaB, hfbB, hta, htaB, htb, htbB, hab, hpab] using e
        · have hpab : e.para a ≠ e.para b := by
            intro h
            have hi := congrArg e.volta h
            rw [e.para_volta a ha, e.para_volta b hb] at hi
            exact hab hi
          simpa [estadoInternoE, estadoInternoNo, internoE, hfa, hfb, hfaB, hfbB, hta, htaB, htb, htbB,
            hab, hpab, mapaNo] using
            internoNoIsomorfismo e hvA hvB ndA ndB (No.e a b) ⟨ha, hb⟩

/-- internoOU respeita isomorfismo em todas as suas regras de simplificação. -/
def internoOUIsomorfismo {A B : EstadoPendente n} (e : IsomorfismoIDs A B)
    (hvA : ValidaID A.tabela) (hvB : ValidaID B.tabela)
    (ndA : A.tabela.Nodup) (ndB : B.tabela.Nodup)
    {a b : ℕ} (ha : a < A.tabela.length) (hb : b < A.tabela.length) :
    IsomorfismoIDs (estadoInternoOU A a b)
      (estadoInternoOU B (e.para a) (e.para b)) := by
  have htA : A.tabela[a]? = some No.verdadeiro ↔ B.tabela[e.para a]? = some No.verdadeiro :=
    (verdadeiro_no_para e ha).symm
  have htB : A.tabela[b]? = some No.verdadeiro ↔ B.tabela[e.para b]? = some No.verdadeiro :=
    (verdadeiro_no_para e hb).symm
  have hfA : A.tabela[a]? = some No.falso ↔ B.tabela[e.para a]? = some No.falso :=
    (falso_no_para e ha).symm
  have hfB : A.tabela[b]? = some No.falso ↔ B.tabela[e.para b]? = some No.falso :=
    (falso_no_para e hb).symm
  by_cases h0 : A.tabela[a]? = some No.verdadeiro ∨ A.tabela[b]? = some No.verdadeiro
  · have h0B : B.tabela[e.para a]? = some No.verdadeiro ∨ B.tabela[e.para b]? = some No.verdadeiro := by
      simpa only [htA, htB] using h0
    simpa [estadoInternoOU, estadoInternoNo, internoOU, h0, h0B, mapaNo] using
      internoNoIsomorfismo e hvA hvB ndA ndB (No.verdadeiro (n := n)) trivial
  · have h0B : ¬(B.tabela[e.para a]? = some No.verdadeiro ∨ B.tabela[e.para b]? = some No.verdadeiro) := by
      simpa only [htA, htB] using h0
    have hta0 : A.tabela[a]? ≠ some No.verdadeiro := fun h => h0 (Or.inl h)
    have htb0 : A.tabela[b]? ≠ some No.verdadeiro := fun h => h0 (Or.inr h)
    have hta0B : B.tabela[e.para a]? ≠ some No.verdadeiro := fun h => h0B (Or.inl h)
    have htb0B : B.tabela[e.para b]? ≠ some No.verdadeiro := fun h => h0B (Or.inr h)
    by_cases hfa : A.tabela[a]? = some No.falso
    · have hfaB : B.tabela[e.para a]? = some No.falso := hfA.mp hfa
      simpa [estadoInternoOU, internoOU, hta0, htb0, hta0B, htb0B, hfa, hfaB] using e
    · have hfaB : B.tabela[e.para a]? ≠ some No.falso := by
        simpa only [hfA] using hfa
      by_cases hfb : A.tabela[b]? = some No.falso
      · have hfbB : B.tabela[e.para b]? = some No.falso := hfB.mp hfb
        simpa [estadoInternoOU, internoOU, hta0, htb0, hta0B, htb0B, hfa, hfaB, hfb, hfbB] using e
      · have hfbB : B.tabela[e.para b]? ≠ some No.falso := by
          simpa only [hfB] using hfb
        by_cases hab : a = b
        · have hpab : e.para a = e.para b := congrArg e.para hab
          simpa [estadoInternoOU, internoOU, hta0, htb0, hta0B, htb0B, hfa, hfaB, hfb, hfbB, hab, hpab] using e
        · have hpab : e.para a ≠ e.para b := by
            intro h
            have hi := congrArg e.volta h
            rw [e.para_volta a ha, e.para_volta b hb] at hi
            exact hab hi
          simpa [estadoInternoOU, estadoInternoNo, internoOU, hta0, htb0, hta0B, htb0B, hfa, hfaB, hfb, hfbB,
            hab, hpab, mapaNo] using
            internoNoIsomorfismo e hvA hvB ndA ndB (No.ou a b) ⟨ha, hb⟩

end TGLExt.FormaIsomorfaExtensao


namespace TGLExt.CotaInicialLimpa

open CLRS.Chapter34
open TGLExt
open TGLExt.ODAGDaEliminacao
open TGLExt.RestricaoInternaCanonica
open TGLExt.IgualdadeOrdemBoa
open IALD.LeitorDaFormula
open TGLExt.PonteCookLevin TGLExt.APonteAoTM2
open TGLExt.TraducaoTuring

variable {n : ℕ}

/-- Número total de literais de uma CNF. -/
def pesoCNF (f : CNF n) : ℕ := (f.map List.length).sum

/-- A cláusula como DAG tem 2 por literal mais o nó vazio. -/
theorem tamanho_dagClausula (c : Clausula n) :
    tamanho (dagClausula c) = 2 * c.length + 1 := by
  induction c with
  | nil => rfl
  | cons l c ih => simp only [dagClausula, tamanho, ih, List.length_cons]; omega

/-- O DAG da fórmula é linear no número de cláusulas e de literais. -/
theorem tamanho_dagFormula (f : CNF n) :
    tamanho (dagFormula f) = 2 * pesoCNF f + 2 * f.length + 1 := by
  induction f with
  | nil => rfl
  | cons c f ih =>
      simp only [dagFormula, tamanho, tamanho_dagClausula, ih, List.length_cons,
        pesoCNF, List.map_cons, List.sum_cons]
      omega

/-- A família de 2k cláusulas que impõe X i ↔ Y i. -/
def igualdadesEm {k n : ℕ} (X Y : Fin k → Fin n) : CNF n :=
  (List.finRange k).flatMap fun i => parIgualdade (X i) (Y i)

/-- A fórmula das igualdades tem 2k cláusulas. -/
theorem igualdadesEm_length {k n : ℕ} (X Y : Fin k → Fin n) :
    (igualdadesEm X Y).length = 2 * k := by
  have h : ∀ l : List (Fin k),
      (l.flatMap fun i => parIgualdade (X i) (Y i)).length = 2 * l.length := by
    intro l
    induction l with
    | nil => rfl
    | cons i l ih =>
        simp only [List.flatMap_cons, List.length_append, ih, List.length_cons]
        have hp : (parIgualdade (X i) (Y i)).length = 2 := rfl
        omega
  simpa [igualdadesEm] using h (List.finRange k)

/-- A fórmula das igualdades tem 4k literais. -/
theorem igualdadesEm_peso {k n : ℕ} (X Y : Fin k → Fin n) :
    pesoCNF (igualdadesEm X Y) = 4 * k := by
  have happ (a b : CNF n) : pesoCNF (a ++ b) = pesoCNF a + pesoCNF b := by
    simp [pesoCNF, List.map_append, List.sum_append]
  have h : ∀ l : List (Fin k),
      pesoCNF (l.flatMap fun i => parIgualdade (X i) (Y i)) = 4 * l.length := by
    intro l
    induction l with
    | nil => rfl
    | cons i l ih =>
        simp only [List.flatMap_cons, happ, ih, List.length_cons]
        have hp : pesoCNF (parIgualdade (X i) (Y i)) = 4 := by
          simp [parIgualdade, pesoCNF]
        omega
  simpa [igualdadesEm] using h (List.finRange k)

/-- A inicialização limpa das igualdades tem no máximo 12k+1 nós, para posições arbitrárias. -/
theorem tabela_inicial_igualdades {k n : ℕ} (X Y : Fin k → Fin n) :
    (inicialSuporteCanonicoCompactado (igualdadesEm X Y)).estado.tabela.length ≤ 12 * k + 1 := by
  calc
    (inicialSuporteCanonicoCompactado (igualdadesEm X Y)).estado.tabela.length ≤
        (inicialSuporteCanonico (igualdadesEm X Y)).estado.tabela.length :=
      compactaPendenteOrdenado_nao_aumenta _ _
    _ = (internoDAGCanonica (dagFormula (igualdadesEm X Y)) []).1.length := rfl
    _ ≤ 0 + tamanho (dagFormula (igualdadesEm X Y)) :=
      internoDAGCanonica_tamanho_tabela _ _
    _ = 12 * k + 1 := by
      rw [tamanho_dagFormula, igualdadesEm_peso, igualdadesEm_length]
      omega

end TGLExt.CotaInicialLimpa


namespace TGLExt.RecorrenciaParDAG

open CLRS.Chapter34
open TGLExt
open TGLExt.ODAGDaEliminacao
open TGLExt.IgualdadeOrdemBoa
open TGLExt.TraducaoTuring
open IALD.LeitorDaFormula

variable {n : ℕ}

theorem eCanon_falso_l (b : Dag n) : eCanon .falso b = .falso := by cases b <;> rfl
theorem eCanon_falso_r (a : Dag n) : eCanon a .falso = .falso := by cases a <;> rfl
theorem eCanon_verd_l (b : Dag n) : eCanon .verdadeiro b = b := by cases b <;> rfl
theorem eCanon_verd_r (a : Dag n) : eCanon a .verdadeiro = a := by cases a <;> rfl
theorem eCanon_self (a : Dag n) : eCanon a a = a := by cases a <;> simp [eCanon]
theorem ouCanon_verd_l (b : Dag n) : ouCanon .verdadeiro b = .verdadeiro := by cases b <;> rfl
theorem ouCanon_verd_r (a : Dag n) : ouCanon a .verdadeiro = .verdadeiro := by cases a <;> rfl
theorem ouCanon_falso_l (b : Dag n) : ouCanon .falso b = b := by cases b <;> rfl
theorem ouCanon_falso_r (a : Dag n) : ouCanon a .falso = a := by cases a <;> rfl
theorem ouCanon_self (a : Dag n) : ouCanon a a = a := by cases a <;> simp [ouCanon]

theorem eCanon_ne (a b : Dag n) (ha0 : a ≠ .falso) (ha1 : a ≠ .verdadeiro)
    (hb0 : b ≠ .falso) (hb1 : b ≠ .verdadeiro) (hab : a ≠ b) : eCanon a b = .e a b := by
  cases a <;> cases b <;> simp_all [eCanon]

theorem ouCanon_ne (a b : Dag n) (ha0 : a ≠ .falso) (ha1 : a ≠ .verdadeiro)
    (hb0 : b ≠ .falso) (hb1 : b ≠ .verdadeiro) (hab : a ≠ b) : ouCanon a b = .ou a b := by
  cases a <;> cases b <;> simp_all [ouCanon]

/-- Canonização depois de restringir comuta com eCanon. -/
theorem canon_restringe_eCanon (i : Fin n) (b : Bool) (A B : Dag n) :
    canon (restringe i b (eCanon A B)) =
      eCanon (canon (restringe i b A)) (canon (restringe i b B)) := by
  by_cases hA0 : A = .falso
  · subst hA0
    simp only [eCanon_falso_l, restringe, canon]
  by_cases hB0 : B = .falso
  · subst hB0
    simp only [eCanon_falso_r, restringe, canon]
  by_cases hA1 : A = .verdadeiro
  · subst hA1
    simp only [eCanon_verd_l, restringe, canon]
  by_cases hB1 : B = .verdadeiro
  · subst hB1
    simp only [eCanon_verd_r, restringe, canon]
  by_cases hAB : A = B
  · subst hAB
    simp only [eCanon_self]
  rw [eCanon_ne A B hA0 hA1 hB0 hB1 hAB]
  rfl

/-- Canonização depois de restringir comuta com ouCanon. -/
theorem canon_restringe_ouCanon (i : Fin n) (b : Bool) (A B : Dag n) :
    canon (restringe i b (ouCanon A B)) =
      ouCanon (canon (restringe i b A)) (canon (restringe i b B)) := by
  by_cases hA1 : A = .verdadeiro
  · subst hA1
    simp only [ouCanon_verd_l, restringe, canon]
  by_cases hB1 : B = .verdadeiro
  · subst hB1
    simp only [ouCanon_verd_r, restringe, canon]
  by_cases hA0 : A = .falso
  · subst hA0
    simp only [ouCanon_falso_l, restringe, canon]
  by_cases hB0 : B = .falso
  · subst hB0
    simp only [ouCanon_falso_r, restringe, canon]
  by_cases hAB : A = B
  · subst hAB
    simp only [ouCanon_self]
  rw [ouCanon_ne A B hA0 hA1 hB0 hB1 hAB]
  rfl

/-- Restringir depois de canonicalizar não muda o resultado canonicalizado. -/
theorem canon_restringe_canon (i : Fin n) (b : Bool) (d : Dag n) :
    canon (restringe i b (canon d)) = canon (restringe i b d) := by
  induction d with
  | falso => rfl
  | verdadeiro => rfl
  | letra l => rfl
  | e a c iha ihc =>
      show canon (restringe i b (eCanon (canon a) (canon c))) =
        eCanon (canon (restringe i b a)) (canon (restringe i b c))
      rw [canon_restringe_eCanon, iha, ihc]
  | ou a c iha ihc =>
      show canon (restringe i b (ouCanon (canon a) (canon c))) =
        ouCanon (canon (restringe i b a)) (canon (restringe i b c))
      rw [canon_restringe_ouCanon, iha, ihc]

/-- Ausência sintática de uma variável num DAG. -/
def SemVarDag (v : Fin n) : Dag n → Prop
  | .falso => True
  | .verdadeiro => True
  | .letra l => l.var ≠ v
  | .e a b => SemVarDag v a ∧ SemVarDag v b
  | .ou a b => SemVarDag v a ∧ SemVarDag v b

/-- Restringir uma variável ausente não altera o DAG. -/
theorem restringe_de_semVarDag (v : Fin n) (b : Bool) (d : Dag n) :
    SemVarDag v d → restringe v b d = d := by
  induction d with
  | falso => intro; rfl
  | verdadeiro => intro; rfl
  | letra l =>
      intro h
      change l.var ≠ v at h
      simp [restringe, h]
  | e a c iha ihc =>
      intro h
      simp only [restringe]
      rw [iha h.1, ihc h.2]
  | ou a c iha ihc =>
      intro h
      simp only [restringe]
      rw [iha h.1, ihc h.2]

/-- Ausência de uma variável numa CNF. -/
def SemVarCNF (v : Fin n) (f : CNF n) : Prop :=
  ∀ c ∈ f, ∀ l ∈ c, l.var ≠ v

/-- A ausência na cláusula passa ao seu DAG. -/
theorem semVarDag_dagClausula (v : Fin n) (c : Clausula n) :
    (∀ l ∈ c, l.var ≠ v) → SemVarDag v (dagClausula c) := by
  induction c with
  | nil => intro; trivial
  | cons l c ih =>
      intro h
      exact ⟨h l (by simp), ih (fun l' hl' => h l' (by simp [hl']))⟩

/-- A ausência na fórmula passa ao seu DAG. -/
theorem semVarDag_dagFormula (v : Fin n) (f : CNF n) :
    SemVarCNF v f → SemVarDag v (dagFormula f) := by
  induction f with
  | nil => intro; trivial
  | cons c f ih =>
      intro h
      exact ⟨semVarDag_dagClausula v c (fun l hl => h c (by simp) l hl),
        ih (fun c' hc' => h c' (by simp [hc']))⟩

/-- Restringir uma variável ausente da CNF não altera o DAG da fórmula. -/
theorem restringe_de_semVarCNF (v : Fin n) (b : Bool) (f : CNF n) (h : SemVarCNF v f) :
    restringe v b (dagFormula f) = dagFormula f :=
  restringe_de_semVarDag v b _ (semVarDag_dagFormula v f h)

/-- Após eliminar x, o par inicial deixa as duas faces de y acompanhadas do restante canônico. -/
theorem elimina_x_par_com_resto (x y : Fin n) (R : CNF n) (hxy : x ≠ y)
    (hx : SemVarCNF x R) :
    eliminaCanon x (dagFormula (parIgualdade x y ++ R)) =
      ouCanon (eCanon (.letra ⟨y, false⟩) (canon (dagFormula R)))
        (eCanon (.letra ⟨y, true⟩) (canon (dagFormula R))) := by
  simp [parIgualdade, dagFormula, dagClausula, eliminaCanon, elimina, restringe,
    canon, eCanon_falso_l, eCanon_falso_r, eCanon_verd_l, eCanon_verd_r, eCanon_self,
    ouCanon_verd_l, ouCanon_verd_r, ouCanon_falso_l, ouCanon_falso_r, ouCanon_self,
    restringe_de_semVarCNF x false R hx, restringe_de_semVarCNF x true R hx, hxy, Ne.symm hxy]

/-- Eliminar x e depois y remove o par e devolve exatamente o restante canônico. -/
theorem elimina_xy_par_com_resto (x y : Fin n) (R : CNF n) (hxy : x ≠ y)
    (hx : SemVarCNF x R) (hy : SemVarCNF y R) :
    eliminaCanon y (eliminaCanon x (dagFormula (parIgualdade x y ++ R))) =
      canon (dagFormula R) := by
  rw [elimina_x_par_com_resto x y R hxy hx]
  simp only [eliminaCanon, elimina, canon]
  simp only [canon_restringe_ouCanon, canon_restringe_eCanon]
  simp [restringe, canon, canon_restringe_canon,
    restringe_de_semVarCNF y false R hy, restringe_de_semVarCNF y true R hy,
    eCanon_falso_l, eCanon_falso_r, eCanon_verd_l, eCanon_verd_r, eCanon_self,
    ouCanon_verd_l, ouCanon_verd_r, ouCanon_falso_l, ouCanon_falso_r, ouCanon_self]

end TGLExt.RecorrenciaParDAG


namespace TGLExt.NodupCanonica

open CLRS.Chapter34
open TGLExt
open TGLExt.ODAGDaEliminacao
open TGLExt.RestricaoInternaCanonica
open TGLExt.FormaIsomorfaExtensao
open TGLExt.TraducaoTuring
open IALD.LeitorDaFormula

variable {n : ℕ}

/-- internoE preserva Nodup. -/
theorem internoE_nodup (t : List (No n)) (a b : ℕ) (ht : t.Nodup) :
    (internoE a b t).1.Nodup := by
  unfold internoE
  split
  · exact internoNo_nodup _ _ ht
  · split
    · exact ht
    · split
      · exact ht
      · split
        · exact ht
        · exact internoNo_nodup _ _ ht

/-- internoOU preserva Nodup. -/
theorem internoOU_nodup (t : List (No n)) (a b : ℕ) (ht : t.Nodup) :
    (internoOU a b t).1.Nodup := by
  unfold internoOU
  split
  · exact internoNo_nodup _ _ ht
  · split
    · exact ht
    · split
      · exact ht
      · split
        · exact ht
        · exact internoNo_nodup _ _ ht

/-- O interning canônico de um DAG preserva Nodup. -/
theorem internoDAGCanonica_nodup (d : Dag n) :
    ∀ (t : List (No n)), t.Nodup → (internoDAGCanonica d t).1.Nodup := by
  induction d with
  | falso => exact fun t ht => internoNo_nodup _ _ ht
  | verdadeiro => exact fun t ht => internoNo_nodup _ _ ht
  | letra l => exact fun t ht => internoNo_nodup _ _ ht
  | e a b iha ihb =>
      intro t ht
      exact internoE_nodup _ _ _ (ihb _ (iha t ht))
  | ou a b iha ihb =>
      intro t ht
      exact internoOU_nodup _ _ _ (ihb _ (iha t ht))

/-- A junção canônica de IDs preserva Nodup. -/
theorem juntaIDsCanonica_nodup (t : List (No n)) (ht : t.Nodup) :
    ∀ is : List ℕ, (juntaIDsCanonica t is).1.Nodup := by
  intro is
  induction is with
  | nil => exact internoNo_nodup _ _ ht
  | cons i is ih => exact internoE_nodup _ _ _ ih

/-- Cada nó da restrição interna preserva Nodup. -/
theorem internoRestritoCanonico_nodup (v : Fin n) (b : Bool) (mapa : List ℕ)
    (no : No n) (t : List (No n)) (ht : t.Nodup) :
    (internoRestritoCanonico v b mapa no t).1.Nodup := by
  cases no with
  | e a c => exact internoE_nodup _ _ _ ht
  | ou a c => exact internoOU_nodup _ _ _ ht
  | _ => exact internoNo_nodup _ _ ht

/-- Toda a restrição interna por prefixos preserva Nodup. -/
theorem restringeAteCanonico_nodup (t : List (No n)) (v : Fin n) (b : Bool)
    (base : List (No n)) (hb : base.Nodup) :
    ∀ k : ℕ, (restringeAteCanonico t v b base k).tabela.Nodup := by
  intro k
  induction k with
  | zero => exact hb
  | succ k ih => exact internoRestritoCanonico_nodup _ _ _ _ _ ih

/-- A restrição canônica completa de um ID preserva Nodup. -/
theorem restringeIDMemoCanonico_nodup (t : List (No n)) (hv : ValidaID t)
    (v : Fin n) (b : Bool) (base : List (No n)) (i : ℕ)
    (hb : base.Nodup) : (restringeIDMemoCanonico t hv v b base i).1.Nodup := by
  exact restringeAteCanonico_nodup t v b base hb t.length

/-- A eliminação internamente canônica preserva Nodup. -/
theorem eliminaIDMemoCanonicaInterna_nodup (t : List (No n)) (hv : ValidaID t)
    (v : Fin n) (i : ℕ) (ht : t.Nodup) :
    (eliminaIDMemoCanonicaInterna t hv v i).1.Nodup := by
  let a := restringeIDMemoCanonico t hv v false t i
  have ha : a.1.Nodup := restringeIDMemoCanonico_nodup t hv v false t i ht
  let b := restringeIDMemoCanonico t hv v true a.1 i
  have hb : b.1.Nodup := restringeIDMemoCanonico_nodup t hv v true a.1 i ha
  exact internoOU_nodup _ _ _ hb

/-- A inicialização canônica de um DAG não tem nós duplicados. -/
theorem inicialDagCanonico_nodup (d : Dag n) :
    (inicialDagCanonico d).estado.tabela.Nodup := by
  simpa [inicialDagCanonico] using internoDAGCanonica_nodup d [] (List.nodup_nil)

/-- O passo interno, antes da compactação, preserva Nodup. -/
theorem passoVariavelCanonicoInterno_nodup (s : EstadoPendente n) (hv : ValidaID s.tabela)
    (v : Fin n) (hs : s.tabela.Nodup) :
    (passoVariavelCanonicoInterno s hv v).tabela.Nodup := by
  let suporte : List Bool := suporteTabela s.tabela v
  let j : List (No n) × ℕ := juntaIDsCanonica s.tabela (dentroComSuporte suporte s.raizes)
  have hnj : j.1.Nodup := by
    simpa [j] using juntaIDsCanonica_nodup s.tabela hs (dentroComSuporte suporte s.raizes)
  have hjp := juntaIDsCanonica_propriedades s.tabela hv (dentroComSuporte suporte s.raizes) (by
    intro i hi
    have hi' : i ∈ dentroComSuporte (suporteTabela s.tabela v) s.raizes := by simpa [suporte] using hi
    rw [dentroComSuporte_e s.tabela hv v s.raizes s.hb] at hi'
    exact s.hb i (mem_dentroDaVariavel.mp hi').1)
  simpa [passoVariavelCanonicoInterno, suporte, j] using
    eliminaIDMemoCanonicaInterna_nodup j.1 hjp.1 v j.2 hnj

/-- Um mapa injetivo sobre os membros de uma lista preserva Nodup. -/
theorem nodup_map_de_inj {α β : Type} (f : α → β) (l : List α) (hn : l.Nodup)
    (h : ∀ i ∈ l, ∀ j ∈ l, f i = f j → i = j) : (l.map f).Nodup := by
  induction l with
  | nil => exact List.nodup_nil
  | cons a l ih =>
      apply List.nodup_cons.mpr
      constructor
      · intro ha
        obtain ⟨b, hb, heq⟩ := List.mem_map.mp ha
        have hab : a = b := h a (by simp) b (by simp [hb]) heq.symm
        subst b
        exact (List.nodup_cons.mp hn).1 hb
      · apply ih (List.nodup_cons.mp hn).2
        intro i hi j hj hij
        exact h i (by simp [hi]) j (by simp [hj]) hij

/-- indiceNat é injetivo entre membros da lista. -/
theorem indiceNat_inj_de_mem {l : List ℕ} {i j : ℕ} (hi : i ∈ l) (hj : j ∈ l)
    (h : indiceNat i l = indiceNat j l) : i = j := by
  have hi' := getElem?_indiceNat i l hi
  have hj' := getElem?_indiceNat j l hj
  rw [h] at hi'
  exact Option.some.inj (hi'.symm.trans hj')

/-- A reindexação é injetiva entre nós cujos filhos pertencem aos vivos. -/
theorem no_eq_de_mapaNo_indice (vivos : List ℕ) {ni nj : No n}
    (hi : filhosPertencem ni vivos) (hj : filhosPertencem nj vivos)
    (h : mapeiaNo (fun k => indiceNat k vivos) ni =
      mapeiaNo (fun k => indiceNat k vivos) nj) : ni = nj := by
  cases ni <;> cases nj
  case e.e a b c d =>
      have hi' : a ∈ vivos ∧ b ∈ vivos := hi
      have hj' : c ∈ vivos ∧ d ∈ vivos := hj
      simp only [mapeiaNo, No.e.injEq] at h ⊢
      exact ⟨indiceNat_inj_de_mem hi'.1 hj'.1 h.1,
        indiceNat_inj_de_mem hi'.2 hj'.2 h.2⟩
  case ou.ou a b c d =>
      have hi' : a ∈ vivos ∧ b ∈ vivos := hi
      have hj' : c ∈ vivos ∧ d ∈ vivos := hj
      simp only [mapeiaNo, No.ou.injEq] at h ⊢
      exact ⟨indiceNat_inj_de_mem hi'.1 hj'.1 h.1,
        indiceNat_inj_de_mem hi'.2 hj'.2 h.2⟩
  all_goals simp_all [mapeiaNo]

/-- Se dois vivos têm o mesmo nó reindexado, eles são o mesmo ID. -/
theorem id_eq_de_mapaNo_indice (origem : List (No n)) (hnOrig : origem.Nodup)
    (vivos : List ℕ) (_hnV : vivos.Nodup) (hb : ∀ i ∈ vivos, i < origem.length)
    (hf : Fechado vivos origem) {i j : ℕ} (hi : i ∈ vivos) (hj : j ∈ vivos)
    (h : mapeiaNo (fun k => indiceNat k vivos) (leituraNo origem i) =
      mapeiaNo (fun k => indiceNat k vivos) (leituraNo origem j)) : i = j := by
  have hi0 := hb i hi
  have hj0 := hb j hj
  have hgi : origem[i]? = some (leituraNo origem i) := by
    simp [leituraNo, List.getElem?_eq_getElem hi0]
  have hgj : origem[j]? = some (leituraNo origem j) := by
    simp [leituraNo, List.getElem?_eq_getElem hj0]
  have hnodes : leituraNo origem i = leituraNo origem j :=
    no_eq_de_mapaNo_indice vivos (hf i _ hi hgi) (hf j _ hj hgj) h
  have hpi := procuraNo_unico origem hnOrig hgi
  have hpj : procuraNo (leituraNo origem i) origem = some j := by
    apply procuraNo_unico origem hnOrig
    simpa [← hnodes] using hgj
  exact Option.some.inj (hpi.symm.trans hpj)

/-- A compactação concreta por vivos preserva Nodup. -/
theorem compactacaoDosVivos_nodup (origem : List (No n)) (hnOrig : origem.Nodup)
    (vivos : List ℕ) (hnV : vivos.Nodup) (hb : ∀ i ∈ vivos, i < origem.length)
    (hf : Fechado vivos origem) : (compactacaoDosVivos vivos origem).Nodup := by
  unfold compactacaoDosVivos
  apply nodup_map_de_inj _ _ hnV
  intro i hi j hj h
  exact id_eq_de_mapaNo_indice origem hnOrig vivos hnV hb hf hi hj h

/-- A compactação ordenada preserva Nodup. -/
theorem compactacaoOrdenada_nodup (origem : List (No n)) (hv : ValidaID origem)
    (hnOrig : origem.Nodup) (vivos : List ℕ) (hf : Fechado vivos origem) :
    (compactacaoOrdenada vivos origem).Nodup := by
  let ord := ordenaVivos vivos origem
  have hnOrd : ord.Nodup := ordenaVivos_nodup vivos origem
  have hbOrd : ∀ i ∈ ord, i < origem.length := by
    intro i hi
    exact ((mem_ordenaVivos vivos origem i).mp hi).1
  have hfOrd : Fechado ord origem := by
    intro i no hi hget
    have hi' := (mem_ordenaVivos vivos origem i).mp hi
    have hc := hf i no hi'.2 hget
    cases no with
    | e a b =>
        have hab : a < i ∧ b < i := hv i _ hget
        exact ⟨(mem_ordenaVivos vivos origem a).mpr ⟨by omega, hc.1⟩,
          (mem_ordenaVivos vivos origem b).mpr ⟨by omega, hc.2⟩⟩
    | ou a b =>
        have hab : a < i ∧ b < i := hv i _ hget
        exact ⟨(mem_ordenaVivos vivos origem a).mpr ⟨by omega, hc.1⟩,
          (mem_ordenaVivos vivos origem b).mpr ⟨by omega, hc.2⟩⟩
    | _ => trivial
  exact compactacaoDosVivos_nodup origem hnOrig ord hnOrd hbOrd hfOrd

/-- A compactação de um estado pendente preserva Nodup. -/
theorem compactaPendenteOrdenado_nodup (s : EstadoPendente n) (hv : ValidaID s.tabela)
    (hn : s.tabela.Nodup) : (compactaPendenteOrdenado s hv).tabela.Nodup := by
  let vivos := coletaDasRaizes s.tabela hv s.raizes s.hb
  have hp := coletaDasRaizes_propriedades s.tabela hv s.raizes s.hb
  simpa [compactaPendenteOrdenado, vivos] using
    compactacaoOrdenada_nodup s.tabela hv hn vivos hp.2.2.1

/-- O passo interno completo, incluindo a compactação, preserva Nodup. -/
theorem passoVariavelCanonicoInternoCompactado_nodup (s : EstadoPendente n)
    (hv : ValidaID s.tabela) (v : Fin n) (hn : s.tabela.Nodup) :
    (passoVariavelCanonicoInternoCompactado s hv v).tabela.Nodup := by
  exact compactaPendenteOrdenado_nodup _ _ (passoVariavelCanonicoInterno_nodup s hv v hn)

/-- A forma limpa de qualquer DAG não tem nós duplicados. -/
theorem inicialDagCanonicoCompactado_nodup (d : Dag n) :
    (inicialDagCanonicoCompactado d).estado.tabela.Nodup := by
  exact compactaPendenteOrdenado_nodup _ _ (inicialDagCanonico_nodup d)

/-- A iteração interna preserva Nodup em todos os prefixos. -/
theorem iteraSuporteCompactadoInterno_nodup (vs : List (Fin n)) (s : EstadoValido n)
    (hs : s.estado.tabela.Nodup) :
    (iteraSuporteCompactadoInterno vs s).estado.tabela.Nodup := by
  induction vs generalizing s with
  | nil => exact hs
  | cons v vs ih =>
      exact ih _ (passoVariavelCanonicoInternoCompactado_nodup s.estado s.valida v hs)

end TGLExt.NodupCanonica


namespace TGLExt.OrdemIntercaladaPares

open CLRS.Chapter34
open TGLExt
open TGLExt.ODAGDaEliminacao
open TGLExt.IgualdadeOrdemBoa
open TGLExt.RecorrenciaParDAG
open TGLExt.TraducaoTuring
open IALD.LeitorDaFormula

variable {n : ℕ}

/-- Eliminar de um DAG já canônico é o mesmo que eliminar do DAG original. -/
theorem eliminaCanon_canon (i : Fin n) (d : Dag n) :
    eliminaCanon i (canon d) = eliminaCanon i d := by
  show ouCanon (canon (restringe i false (canon d))) (canon (restringe i true (canon d))) =
    ouCanon (canon (restringe i false d)) (canon (restringe i true d))
  rw [canon_restringe_canon, canon_restringe_canon]

/-- Numa sequência não vazia, canonicalizar a entrada não altera as eliminações seguintes. -/
theorem eliminaListaCanonica_canon_cons (i : Fin n) (is : List (Fin n)) (d : Dag n) :
    eliminaListaCanonica (i :: is) (canon d) = eliminaListaCanonica (i :: is) d := by
  simp only [eliminaListaCanonica]
  rw [eliminaCanon_canon]

/-- Conjunção dos pares de igualdade na ordem da lista. -/
def formulaPares : List (Fin n × Fin n) → CNF n
  | [] => []
  | p :: ps => parIgualdade p.1 p.2 ++ formulaPares ps

/-- Ordem intercalada das duas letras de cada par. -/
def ordemPares : List (Fin n × Fin n) → List (Fin n)
  | [] => []
  | p :: ps => [p.1, p.2] ++ ordemPares ps

/-- A ausência de v num par decorre de desigualdades nas duas coordenadas. -/
theorem semVar_parIgualdade (v x y : Fin n) (hx : x ≠ v) (hy : y ≠ v) :
    SemVarCNF v (parIgualdade x y) := by
  intro c hc
  simp only [parIgualdade, List.mem_cons, List.not_mem_nil, or_false] at hc
  rcases hc with rfl | rfl <;> intro l hl <;>
    simp only [List.mem_cons, List.not_mem_nil, or_false] at hl <;>
    rcases hl with rfl | rfl
  · exact hx
  · exact hy
  · exact hx
  · exact hy

/-- A ausência é preservada pela concatenação de CNFs. -/
theorem semVarCNF_append (v : Fin n) (a b : CNF n) :
    SemVarCNF v a → SemVarCNF v b → SemVarCNF v (a ++ b) := by
  intro ha hb c hc
  rcases List.mem_append.mp hc with hc | hc
  · exact ha c hc
  · exact hb c hc

/-- As duas letras do primeiro par estão ausentes de todos os pares seguintes. -/
theorem semVar_formulaPares_head (p : Fin n × Fin n) (ps : List (Fin n × Fin n))
    (h : ∀ q ∈ ps, p.1 ≠ q.1 ∧ p.1 ≠ q.2 ∧ p.2 ≠ q.1 ∧ p.2 ≠ q.2) :
    SemVarCNF p.1 (formulaPares ps) ∧ SemVarCNF p.2 (formulaPares ps) := by
  induction ps with
  | nil => constructor <;> intro c hc <;> simp [formulaPares] at hc
  | cons q ps ih =>
      have hq := h q (by simp)
      have htail := ih (fun r hr => h r (by simp [hr]))
      constructor
      · change SemVarCNF p.1 (parIgualdade q.1 q.2 ++ formulaPares ps)
        exact semVarCNF_append _ _ _
          (semVar_parIgualdade p.1 q.1 q.2 hq.1.symm hq.2.1.symm) htail.1
      · change SemVarCNF p.2 (parIgualdade q.1 q.2 ++ formulaPares ps)
        exact semVarCNF_append _ _ _
          (semVar_parIgualdade p.2 q.1 q.2 hq.2.2.1.symm hq.2.2.2.symm) htail.2

/-- Condição de pares: nomes distintos dentro do par e coordenadas disjuntas entre pares. -/
def ParesValidos (ps : List (Fin n × Fin n)) : Prop :=
  (∀ p ∈ ps, p.1 ≠ p.2) ∧
    List.Pairwise (fun p q => p.1 ≠ q.1 ∧ p.1 ≠ q.2 ∧ p.2 ≠ q.1 ∧ p.2 ≠ q.2) ps

/-- Toda família de pares válidos colapsa estruturalmente a verdadeiro na ordem intercalada. -/
theorem eliminaListaCanonica_ordemPares (ps : List (Fin n × Fin n))
    (hv : ParesValidos ps) :
    eliminaListaCanonica (ordemPares ps) (dagFormula (formulaPares ps)) = .verdadeiro := by
  induction ps with
  | nil => rfl
  | cons p ps ih =>
      rcases p with ⟨x, y⟩
      have hxy : x ≠ y := hv.1 (x, y) (by simp)
      have hpair : ∀ q ∈ ps, x ≠ q.1 ∧ x ≠ q.2 ∧ y ≠ q.1 ∧ y ≠ q.2 :=
        (List.pairwise_cons.mp hv.2).1
      have hR := semVar_formulaPares_head (x, y) ps hpair
      change eliminaListaCanonica (ordemPares ps)
        (eliminaCanon y (eliminaCanon x (dagFormula (parIgualdade x y ++ formulaPares ps)))) = _
      rw [elimina_xy_par_com_resto x y (formulaPares ps) hxy hR.1 hR.2]
      cases ps with
      | nil => rfl
      | cons q qs =>
          change eliminaListaCanonica (q.1 :: q.2 :: ordemPares qs)
            (canon (dagFormula (formulaPares (q :: qs)))) = .verdadeiro
          rw [eliminaListaCanonica_canon_cons]
          exact ih ⟨fun r hr => hv.1 r (by simp [hr]), (List.pairwise_cons.mp hv.2).2⟩

/-- Pares indexados pelas posições de finRange k. -/
def paresDe {k n : ℕ} (X Y : Fin k → Fin n) : List (Fin n × Fin n) :=
  (List.finRange k).map fun i => (X i, Y i)

/-- A fórmula dos pares indexados é igualdadesEm. -/
theorem formulaPares_paresDe {k n : ℕ} (X Y : Fin k → Fin n) :
    formulaPares (paresDe X Y) = CotaInicialLimpa.igualdadesEm X Y := by
  have h : ∀ l : List (Fin k), formulaPares (l.map fun i => (X i, Y i)) =
      l.flatMap fun i => parIgualdade (X i) (Y i) := by
    intro l
    induction l with
    | nil => rfl
    | cons i l ih => simp only [List.map_cons, formulaPares, List.flatMap_cons, ih]
  simpa [paresDe, CotaInicialLimpa.igualdadesEm] using h (List.finRange k)

/-- A ordem dos pares indexados é a intercalada. -/
theorem ordemPares_paresDe {k n : ℕ} (X Y : Fin k → Fin n) :
    ordemPares (paresDe X Y) = (List.finRange k).flatMap fun i => [X i, Y i] := by
  have h : ∀ l : List (Fin k), ordemPares (l.map fun i => (X i, Y i)) =
      l.flatMap fun i => [X i, Y i] := by
    intro l
    induction l with
    | nil => rfl
    | cons i l ih => simp only [List.map_cons, ordemPares, List.flatMap_cons, ih]
  simpa [paresDe] using h (List.finRange k)

/-- Pairwise para os pares, usando que finRange não repete índices. -/
theorem pairwise_paresDe_list {k n : ℕ} (X Y : Fin k → Fin n)
    (hX : Function.Injective X) (hY : Function.Injective Y)
    (hXY : ∀ i i', X i ≠ Y i') : ∀ l : List (Fin k), l.Nodup →
      List.Pairwise (fun p q => p.1 ≠ q.1 ∧ p.1 ≠ q.2 ∧ p.2 ≠ q.1 ∧ p.2 ≠ q.2)
        (l.map fun i => (X i, Y i)) := by
  intro l hl
  induction l with
  | nil => exact List.Pairwise.nil
  | cons a l ih =>
      have hnod := List.nodup_cons.mp hl
      apply List.pairwise_cons.mpr
      constructor
      · intro q hq
        obtain ⟨j, hj, rfl⟩ := List.mem_map.mp hq
        have haj : a ≠ j := by
          intro h
          subst j
          exact hnod.1 hj
        exact ⟨hX.ne haj, hXY a j, (hXY j a).symm, hY.ne haj⟩
      · exact ih hnod.2

/-- Injetividade das duas famílias e disjunção das imagens implicam ParesValidos. -/
theorem paresValidos_paresDe {k n : ℕ} (X Y : Fin k → Fin n)
    (hX : Function.Injective X) (hY : Function.Injective Y)
    (hXY : ∀ i i', X i ≠ Y i') : ParesValidos (paresDe X Y) := by
  constructor
  · intro p hp
    obtain ⟨i, hi, rfl⟩ := List.mem_map.mp hp
    exact hXY i i
  · exact pairwise_paresDe_list X Y hX hY hXY (List.finRange k) (List.nodup_finRange k)

/-- A família uniforme das igualdades colapsa a verdadeiro na ordem intercalada. -/
theorem eliminaListaCanonica_igualdadesEm {k n : ℕ} (X Y : Fin k → Fin n)
    (hX : Function.Injective X) (hY : Function.Injective Y)
    (hXY : ∀ i i', X i ≠ Y i') :
    eliminaListaCanonica ((List.finRange k).flatMap fun i => [X i, Y i])
      (dagFormula (CotaInicialLimpa.igualdadesEm X Y)) = .verdadeiro := by
  rw [← formulaPares_paresDe X Y, ← ordemPares_paresDe X Y]
  exact eliminaListaCanonica_ordemPares _ (paresValidos_paresDe X Y hX hY hXY)

end TGLExt.OrdemIntercaladaPares


namespace TGLExt.CotaInternaCanonica

open CLRS.Chapter34
open TGLExt
open TGLExt.ODAGDaEliminacao
open TGLExt.RestricaoInternaCanonica
open TGLExt.TraducaoTuring

variable {n : ℕ}

/-- Cada nó da restrição interna acrescenta no máximo um registro. -/
theorem internoRestritoCanonico_tamanho_tabela (v : Fin n) (b : Bool) (mapa : List ℕ)
    (no : No n) (t : List (No n)) :
    (internoRestritoCanonico v b mapa no t).1.length ≤ t.length + 1 := by
  cases no with
  | e a c => exact internoE_tamanho_tabela _ _ _
  | ou a c => exact internoOU_tamanho_tabela _ _ _
  | _ => exact internoNo_tamanho_tabela _ _

/-- Um passo da restrição interna tem a cota de um interning. -/
theorem passoRestricaoCanonico_tamanho_tabela (t : List (No n)) (v : Fin n) (b : Bool)
    (k : ℕ) (s : EstadoRestricao n) :
    (passoRestricaoCanonico t v b k s).tabela.length ≤ s.tabela.length + 1 := by
  exact internoRestritoCanonico_tamanho_tabela _ _ _ _ _

/-- Processar k nós antigos acrescenta no máximo k registros à base. -/
theorem restringeAteCanonico_tamanho_tabela (t : List (No n)) (v : Fin n) (b : Bool)
    (base : List (No n)) : ∀ k : ℕ,
      (restringeAteCanonico t v b base k).tabela.length ≤ base.length + k := by
  intro k
  induction k with
  | zero => simp [restringeAteCanonico]
  | succ k ih =>
      have h := passoRestricaoCanonico_tamanho_tabela t v b k (restringeAteCanonico t v b base k)
      simp only [restringeAteCanonico]
      omega

/-- A restrição completa de um ID tem cota base + tabela antiga. -/
theorem restringeIDMemoCanonico_tamanho_tabela (t : List (No n)) (hv : ValidaID t)
    (v : Fin n) (b : Bool) (base : List (No n)) (i : ℕ) :
    (restringeIDMemoCanonico t hv v b base i).1.length ≤ base.length + t.length := by
  exact restringeAteCanonico_tamanho_tabela t v b base t.length

/-- A eliminação interna inteira tem cota 3|t|+1. -/
theorem eliminaIDMemoCanonicaInterna_tamanho_tabela (t : List (No n)) (hv : ValidaID t)
    (v : Fin n) (i : ℕ) :
    (eliminaIDMemoCanonicaInterna t hv v i).1.length ≤ 3 * t.length + 1 := by
  let a := restringeIDMemoCanonico t hv v false t i
  let b := restringeIDMemoCanonico t hv v true a.1 i
  have ha : a.1.length ≤ t.length + t.length := by
    simpa [a] using restringeIDMemoCanonico_tamanho_tabela t hv v false t i
  have hb : b.1.length ≤ a.1.length + t.length := by
    simpa [a, b] using restringeIDMemoCanonico_tamanho_tabela t hv v true a.1 i
  have ho := internoOU_tamanho_tabela a.2 b.2 b.1
  change (internoOU a.2 b.2 b.1).1.length ≤ 3 * t.length + 1
  omega

/-- Antes da compactação, o passo interno é dominado por tabela e raízes de entrada. -/
theorem passoVariavelCanonicoInterno_cota_superior (s : EstadoPendente n)
    (hv : ValidaID s.tabela) (v : Fin n) :
    (passoVariavelCanonicoInterno s hv v).tabela.length ≤
      3 * (s.tabela.length + s.raizes.length + 1) + 1 := by
  let suporte : List Bool := suporteTabela s.tabela v
  let j : List (No n) × ℕ := juntaIDsCanonica s.tabela (dentroComSuporte suporte s.raizes)
  have hd : ∀ i ∈ dentroComSuporte suporte s.raizes, i < s.tabela.length := by
    intro i hi
    have hi' : i ∈ dentroComSuporte (suporteTabela s.tabela v) s.raizes := by simpa [suporte] using hi
    rw [dentroComSuporte_e s.tabela hv v s.raizes s.hb] at hi'
    exact s.hb i (mem_dentroDaVariavel.mp hi').1
  have hjv := juntaIDsCanonica_propriedades s.tabela hv
    (dentroComSuporte suporte s.raizes) hd
  have hj := juntaIDsCanonica_tamanho_tabela s.tabela (dentroComSuporte suporte s.raizes)
  have hfilter : (dentroComSuporte suporte s.raizes).length ≤ s.raizes.length := by
    exact List.length_filter_le _ _
  have hj' : j.1.length ≤ s.tabela.length + s.raizes.length + 1 := by
    dsimp [j]
    omega
  have he := eliminaIDMemoCanonicaInterna_tamanho_tabela j.1 hjv.1 v j.2
  have he' : (eliminaIDMemoCanonicaInterna j.1 hjv.1 v j.2).1.length ≤
      3 * (s.tabela.length + s.raizes.length + 1) + 1 := by
    omega
  simpa [passoVariavelCanonicoInterno, suporte, j] using he'

/-- A compactação preserva a cota superior do passo interno. -/
theorem passoVariavelCanonicoInternoCompactado_cota_superior (s : EstadoPendente n)
    (hv : ValidaID s.tabela) (v : Fin n) :
    (passoVariavelCanonicoInternoCompactado s hv v).tabela.length ≤
      3 * (s.tabela.length + s.raizes.length + 1) + 1 := by
  exact (compactaPendenteOrdenado_nao_aumenta _ _).trans
    (passoVariavelCanonicoInterno_cota_superior s hv v)

/-- O passo interno acrescenta no máximo uma raiz pendente. -/
theorem passoVariavelCanonicoInterno_raizes_length (s : EstadoPendente n)
    (hv : ValidaID s.tabela) (v : Fin n) :
    (passoVariavelCanonicoInterno s hv v).raizes.length ≤ s.raizes.length + 1 := by
  change (foraComSuporte (suporteTabela s.tabela v) s.raizes ++ [_]).length ≤ _
  rw [List.length_append, List.length_singleton]
  exact Nat.add_le_add_right (List.length_filter_le _ _) 1

/-- A compactação preserva essa cota de raízes. -/
theorem passoVariavelCanonicoInternoCompactado_raizes_length (s : EstadoPendente n)
    (hv : ValidaID s.tabela) (v : Fin n) :
    (passoVariavelCanonicoInternoCompactado s hv v).raizes.length ≤ s.raizes.length + 1 := by
  have h := passoVariavelCanonicoInterno_raizes_length s hv v
  change (compactaPendenteOrdenado (passoVariavelCanonicoInterno s hv v)
    (passoVariavelCanonicoInterno_validaID s hv v)).raizes.length ≤ _
  simp only [compactaPendenteOrdenado, List.length_map]
  exact h

/-- Após k passos internos há no máximo k raízes além das iniciais. -/
theorem iteraSuporteCompactadoInterno_raizes_length (vs : List (Fin n)) (s : EstadoValido n) :
    (iteraSuporteCompactadoInterno vs s).estado.raizes.length ≤
      s.estado.raizes.length + vs.length := by
  induction vs generalizing s with
  | nil => simp [iteraSuporteCompactadoInterno]
  | cons v vs ih =>
      have hpass := passoVariavelCanonicoInternoCompactado_raizes_length s.estado s.valida v
      have hrec := ih (passoValidoCompactadoInterno s v)
      simp only [passoValidoCompactadoInterno_estado] at hrec
      simp only [iteraSuporteCompactadoInterno, List.length_cons]
      omega

end TGLExt.CotaInternaCanonica


namespace TGLExt.CanonNormalForma

open TGLExt
open TGLExt.ODAGDaEliminacao
open TGLExt.RecorrenciaParDAG
open TGLExt.OrdemIntercaladaPares
open TGLExt.TraducaoTuring

variable {n : ℕ}

/-- canon comuta com eCanon. -/
theorem canon_eCanon (a b : Dag n) :
    canon (eCanon a b) = eCanon (canon a) (canon b) := by
  by_cases hA0 : a = .falso
  · subst hA0
    simp only [eCanon_falso_l, canon]
  by_cases hB0 : b = .falso
  · subst hB0
    simp only [eCanon_falso_r, canon]
  by_cases hA1 : a = .verdadeiro
  · subst hA1
    simp only [eCanon_verd_l, canon]
  by_cases hB1 : b = .verdadeiro
  · subst hB1
    simp only [eCanon_verd_r, canon]
  by_cases hAB : a = b
  · subst hAB
    simp only [eCanon_self]
  rw [eCanon_ne a b hA0 hA1 hB0 hB1 hAB]
  rfl

/-- canon comuta com ouCanon. -/
theorem canon_ouCanon (a b : Dag n) :
    canon (ouCanon a b) = ouCanon (canon a) (canon b) := by
  by_cases hA1 : a = .verdadeiro
  · subst hA1
    simp only [ouCanon_verd_l, canon]
  by_cases hB1 : b = .verdadeiro
  · subst hB1
    simp only [ouCanon_verd_r, canon]
  by_cases hA0 : a = .falso
  · subst hA0
    simp only [ouCanon_falso_l, canon]
  by_cases hB0 : b = .falso
  · subst hB0
    simp only [ouCanon_falso_r, canon]
  by_cases hAB : a = b
  · subst hAB
    simp only [ouCanon_self]
  rw [ouCanon_ne a b hA0 hA1 hB0 hB1 hAB]
  rfl

/-- canon é idempotente. -/
theorem canon_idem (d : Dag n) : canon (canon d) = canon d := by
  induction d with
  | falso => rfl
  | verdadeiro => rfl
  | letra l => rfl
  | e a b iha ihb =>
      change canon (eCanon (canon a) (canon b)) = eCanon (canon a) (canon b)
      rw [canon_eCanon, iha, ihb]
  | ou a b iha ihb =>
      change canon (ouCanon (canon a) (canon b)) = ouCanon (canon a) (canon b)
      rw [canon_ouCanon, iha, ihb]

/-- Canonicalizar a entrada e fazer a sequência canônica é canon da eliminação simples. -/
theorem eliminaListaCanonica_de_canon :
    ∀ (is : List (Fin n)) (d : Dag n),
      eliminaListaCanonica is (canon d) = canon (eliminaLista is d)
  | [], _ => rfl
  | i :: is, d => by
      show eliminaListaCanonica is (eliminaCanon i (canon d)) = canon (eliminaLista is (elimina i d))
      rw [eliminaCanon_canon]
      exact eliminaListaCanonica_de_canon is (elimina i d)

/-- Uma sequência não vazia canonicalizada é canon da eliminação simples. -/
theorem eliminaListaCanonica_cons (i : Fin n) (is : List (Fin n)) (d : Dag n) :
    eliminaListaCanonica (i :: is) d = canon (eliminaLista (i :: is) d) :=
  eliminaListaCanonica_de_canon is (elimina i d)

end TGLExt.CanonNormalForma


namespace TGLExt.FormaDeDag

open TGLExt
open TGLExt.ODAGDaEliminacao
open TGLExt.FormaIsomorfa
open TGLExt.FormaIsomorfaExtensao
open TGLExt.RecorrenciaParDAG
open TGLExt.NodupCanonica
open TGLExt.TraducaoTuring

variable {n : ℕ}

/-- Um ID representa um DAG pelo seu nó e, recursivamente, pelos IDs dos filhos. -/
def FormaDe (t : List (No n)) (i : ℕ) : Dag n → Prop
  | .falso => t[i]? = some No.falso
  | .verdadeiro => t[i]? = some No.verdadeiro
  | .letra l => t[i]? = some (No.letra l)
  | .e a b => ∃ ia ib, t[i]? = some (No.e ia ib) ∧ FormaDe t ia a ∧ FormaDe t ib b
  | .ou a b => ∃ ia ib, t[i]? = some (No.ou ia ib) ∧ FormaDe t ia a ∧ FormaDe t ib b

/-- Um ID que representa um DAG está dentro da tabela. -/
theorem formaDe_limite {t : List (No n)} {i : ℕ} {d : Dag n} (h : FormaDe t i d) :
    i < t.length := by
  cases d with
  | e a b =>
      obtain ⟨ia, ib, hi, ha, hb⟩ := h
      exact indice_valido_de_getElem hi
  | ou a b =>
      obtain ⟨ia, ib, hi, ha, hb⟩ := h
      exact indice_valido_de_getElem hi
  | _ => exact indice_valido_de_getElem h

/-- Toda extensão da tabela preserva a forma representada por um ID antigo. -/
theorem formaDe_extensao {t u : List (No n)} (he : Extensao t u) {i : ℕ} {d : Dag n}
    (h : FormaDe t i d) : FormaDe u i d := by
  induction d generalizing i with
  | falso =>
      have hi : i < t.length := formaDe_limite h
      exact (extensao_getElem? he i hi).trans h
  | verdadeiro =>
      have hi : i < t.length := formaDe_limite h
      exact (extensao_getElem? he i hi).trans h
  | letra l =>
      have hi : i < t.length := formaDe_limite h
      exact (extensao_getElem? he i hi).trans h
  | e a b iha ihb =>
      obtain ⟨ia, ib, hi, ha, hb⟩ := h
      have hi0 : i < t.length := indice_valido_de_getElem hi
      exact ⟨ia, ib, (extensao_getElem? he i hi0).trans hi, iha ha, ihb hb⟩
  | ou a b iha ihb =>
      obtain ⟨ia, ib, hi, ha, hb⟩ := h
      have hi0 : i < t.length := indice_valido_de_getElem hi
      exact ⟨ia, ib, (extensao_getElem? he i hi0).trans hi, iha ha, ihb hb⟩

/-- Um mesmo ID representa no máximo um DAG. -/
theorem formaDe_unica {t : List (No n)} :
    ∀ (a b : Dag n) {i : ℕ}, FormaDe t i a → FormaDe t i b → a = b := by
  intro a
  induction a with
  | falso => intro b i ha hb; cases b <;> simp_all [FormaDe]
  | verdadeiro => intro b i ha hb; cases b <;> simp_all [FormaDe]
  | letra l => intro b i ha hb; cases b <;> simp_all [FormaDe]
  | e a b iha ihb =>
      intro d i ha hb
      cases d
      case e c d =>
          obtain ⟨ia, ib, hi, haa, hbb⟩ := ha
          obtain ⟨ic, id, hj, hcc, hdd⟩ := hb
          have hroot := Option.some.inj (hi.symm.trans hj)
          have hia : ia = ic := (No.e.inj hroot).1
          have hib : ib = id := (No.e.inj hroot).2
          subst ic
          subst id
          rw [iha c haa hcc, ihb d hbb hdd]
      case ou c d =>
          exfalso
          obtain ⟨ia, ib, hi, haa, hbb⟩ := ha
          obtain ⟨ic, id, hj, hcc, hdd⟩ := hb
          have hroot := hi.symm.trans hj
          cases hroot
      all_goals simp_all [FormaDe]
  | ou a b iha ihb =>
      intro d i ha hb
      cases d
      case ou c d =>
          obtain ⟨ia, ib, hi, haa, hbb⟩ := ha
          obtain ⟨ic, id, hj, hcc, hdd⟩ := hb
          have hroot := Option.some.inj (hi.symm.trans hj)
          have hia : ia = ic := (No.ou.inj hroot).1
          have hib : ib = id := (No.ou.inj hroot).2
          subst ic
          subst id
          rw [iha c haa hcc, ihb d hbb hdd]
      case e c d =>
          exfalso
          obtain ⟨ia, ib, hi, haa, hbb⟩ := ha
          obtain ⟨ic, id, hj, hcc, hdd⟩ := hb
          have hroot := hi.symm.trans hj
          cases hroot
      all_goals simp_all [FormaDe]

/-- Numa tabela Nodup, um mesmo DAG tem no máximo um ID. -/
theorem formaDe_id_unica {t : List (No n)} (hn : t.Nodup) {d : Dag n} :
    ∀ {i j : ℕ}, FormaDe t i d → FormaDe t j d → i = j := by
  induction d with
  | falso =>
      intro i j hi hj
      exact Option.some.inj ((procuraNo_unico t hn hi).symm.trans (procuraNo_unico t hn hj))
  | verdadeiro =>
      intro i j hi hj
      exact Option.some.inj ((procuraNo_unico t hn hi).symm.trans (procuraNo_unico t hn hj))
  | letra l =>
      intro i j hi hj
      exact Option.some.inj ((procuraNo_unico t hn hi).symm.trans (procuraNo_unico t hn hj))
  | e a b iha ihb =>
      intro i j hi hj
      obtain ⟨ia, ib, hi0, hia, hib⟩ := hi
      obtain ⟨ja, jb, hj0, hja, hjb⟩ := hj
      have hiaj : ia = ja := iha hia hja
      have hibj : ib = jb := ihb hib hjb
      subst ja
      subst jb
      exact Option.some.inj ((procuraNo_unico t hn hi0).symm.trans (procuraNo_unico t hn hj0))
  | ou a b iha ihb =>
      intro i j hi hj
      obtain ⟨ia, ib, hi0, hia, hib⟩ := hi
      obtain ⟨ja, jb, hj0, hja, hjb⟩ := hj
      have hiaj : ia = ja := iha hia hja
      have hibj : ib = jb := ihb hib hjb
      subst ja
      subst jb
      exact Option.some.inj ((procuraNo_unico t hn hi0).symm.trans (procuraNo_unico t hn hj0))

/-- internoE transporta as formas dos dois argumentos para eCanon. -/
theorem internoE_forma {t : List (No n)} (hn : t.Nodup) {a b : ℕ} {da db : Dag n}
    (ha : FormaDe t a da) (hb : FormaDe t b db) :
    let r := internoE a b t
    FormaDe r.1 r.2 (eCanon da db) := by
  have hfA : t[a]? = some No.falso ↔ da = .falso := by
    constructor
    · intro h; exact formaDe_unica _ _ ha h
    · intro h; subst da; exact ha
  have hfB : t[b]? = some No.falso ↔ db = .falso := by
    constructor
    · intro h; exact formaDe_unica _ _ hb h
    · intro h; subst db; exact hb
  have htA : t[a]? = some No.verdadeiro ↔ da = .verdadeiro := by
    constructor
    · intro h; exact formaDe_unica _ _ ha h
    · intro h; subst da; exact ha
  have htB : t[b]? = some No.verdadeiro ↔ db = .verdadeiro := by
    constructor
    · intro h; exact formaDe_unica _ _ hb h
    · intro h; subst db; exact hb
  by_cases h0 : t[a]? = some No.falso ∨ t[b]? = some No.falso
  · have hd0 : da = .falso ∨ db = .falso := by
      rcases h0 with h | h
      · exact Or.inl (hfA.mp h)
      · exact Or.inr (hfB.mp h)
    have hc : eCanon da db = .falso := by
      rcases hd0 with rfl | rfl
      · exact eCanon_falso_l _
      · exact eCanon_falso_r _
    rw [hc]
    simpa [FormaDe, internoE, h0] using internoNo_getElem? (No.falso (n := n)) t
  · have hda0 : da ≠ .falso := fun h => h0 (Or.inl (hfA.mpr h))
    have hdb0 : db ≠ .falso := fun h => h0 (Or.inr (hfB.mpr h))
    have hfa0 : t[a]? ≠ some No.falso := fun h => h0 (Or.inl h)
    have hfb0 : t[b]? ≠ some No.falso := fun h => h0 (Or.inr h)
    by_cases hta : t[a]? = some No.verdadeiro
    · have hda : da = .verdadeiro := htA.mp hta
      rw [hda, eCanon_verd_l]
      simpa [internoE, h0, hta, hfa0, hfb0] using hb
    · have hda1 : da ≠ .verdadeiro := fun h => hta (htA.mpr h)
      by_cases htb : t[b]? = some No.verdadeiro
      · have hdb : db = .verdadeiro := htB.mp htb
        rw [hdb, eCanon_verd_r]
        simpa [internoE, h0, hta, htb, hfa0, hfb0] using ha
      · have hdb1 : db ≠ .verdadeiro := fun h => htb (htB.mpr h)
        by_cases hab : a = b
        · subst b
          have hd : da = db := formaDe_unica _ _ ha hb
          rw [hd, eCanon_self]
          simpa [← hd, internoE, h0, hta, htb, hfa0, hfb0] using ha
        · have hdab : da ≠ db := by
            intro h
            apply hab
            subst db
            exact formaDe_id_unica hn ha hb
          rw [eCanon_ne da db hda0 hda1 hdb0 hdb1 hdab]
          have hext := internoNo_extensao (No.e a b) t
          have hr : FormaDe (internoNo (No.e a b) t).1 (internoNo (No.e a b) t).2 (.e da db) := by
            refine ⟨a, b, internoNo_getElem? _ _, formaDe_extensao hext ha, formaDe_extensao hext hb⟩
          simpa [internoE, h0, hta, htb, hfa0, hfb0, hab] using hr

/-- internoOU transporta as formas dos dois argumentos para ouCanon. -/
theorem internoOU_forma {t : List (No n)} (hn : t.Nodup) {a b : ℕ} {da db : Dag n}
    (ha : FormaDe t a da) (hb : FormaDe t b db) :
    let r := internoOU a b t
    FormaDe r.1 r.2 (ouCanon da db) := by
  have htA : t[a]? = some No.verdadeiro ↔ da = .verdadeiro := by
    constructor
    · intro h; exact formaDe_unica _ _ ha h
    · intro h; subst da; exact ha
  have htB : t[b]? = some No.verdadeiro ↔ db = .verdadeiro := by
    constructor
    · intro h; exact formaDe_unica _ _ hb h
    · intro h; subst db; exact hb
  have hfA : t[a]? = some No.falso ↔ da = .falso := by
    constructor
    · intro h; exact formaDe_unica _ _ ha h
    · intro h; subst da; exact ha
  have hfB : t[b]? = some No.falso ↔ db = .falso := by
    constructor
    · intro h; exact formaDe_unica _ _ hb h
    · intro h; subst db; exact hb
  by_cases h0 : t[a]? = some No.verdadeiro ∨ t[b]? = some No.verdadeiro
  · have hd0 : da = .verdadeiro ∨ db = .verdadeiro := by
      rcases h0 with h | h
      · exact Or.inl (htA.mp h)
      · exact Or.inr (htB.mp h)
    have hc : ouCanon da db = .verdadeiro := by
      rcases hd0 with rfl | rfl
      · exact ouCanon_verd_l _
      · exact ouCanon_verd_r _
    rw [hc]
    simpa [FormaDe, internoOU, h0] using internoNo_getElem? (No.verdadeiro (n := n)) t
  · have hda1 : da ≠ .verdadeiro := fun h => h0 (Or.inl (htA.mpr h))
    have hdb1 : db ≠ .verdadeiro := fun h => h0 (Or.inr (htB.mpr h))
    have hnta : t[a]? ≠ some No.verdadeiro := fun h => h0 (Or.inl h)
    have hntb : t[b]? ≠ some No.verdadeiro := fun h => h0 (Or.inr h)
    by_cases hfa : t[a]? = some No.falso
    · have hda : da = .falso := hfA.mp hfa
      rw [hda, ouCanon_falso_l]
      simpa [internoOU, h0, hfa, hnta, hntb] using hb
    · have hda0 : da ≠ .falso := fun h => hfa (hfA.mpr h)
      by_cases hfb : t[b]? = some No.falso
      · have hdb : db = .falso := hfB.mp hfb
        rw [hdb, ouCanon_falso_r]
        simpa [internoOU, h0, hfa, hfb, hnta, hntb] using ha
      · have hdb0 : db ≠ .falso := fun h => hfb (hfB.mpr h)
        by_cases hab : a = b
        · subst b
          have hd : da = db := formaDe_unica _ _ ha hb
          rw [hd, ouCanon_self]
          simpa [← hd, internoOU, h0, hfa, hfb, hnta, hntb] using ha
        · have hdab : da ≠ db := by
            intro h
            apply hab
            subst db
            exact formaDe_id_unica hn ha hb
          rw [ouCanon_ne da db hda0 hda1 hdb0 hdb1 hdab]
          have hext := internoNo_extensao (No.ou a b) t
          have hr : FormaDe (internoNo (No.ou a b) t).1 (internoNo (No.ou a b) t).2 (.ou da db) := by
            refine ⟨a, b, internoNo_getElem? _ _, formaDe_extensao hext ha, formaDe_extensao hext hb⟩
          simpa [internoOU, h0, hfa, hfb, hnta, hntb, hab] using hr

/-- A raiz do interning canônico representa exatamente a forma canônica do DAG. -/
theorem internoDAGCanonica_forma (d : Dag n) :
    ∀ (t : List (No n)), ValidaID t → t.Nodup →
      let r := internoDAGCanonica d t
      FormaDe r.1 r.2 (canon d) := by
  induction d with
  | falso =>
      intro t hv hn
      simpa [internoDAGCanonica, canon, FormaDe] using internoNo_getElem? (No.falso (n := n)) t
  | verdadeiro =>
      intro t hv hn
      simpa [internoDAGCanonica, canon, FormaDe] using internoNo_getElem? (No.verdadeiro (n := n)) t
  | letra l =>
      intro t hv hn
      simpa [internoDAGCanonica, canon, FormaDe] using internoNo_getElem? (No.letra l) t
  | e a b iha ihb =>
      intro t hv hn
      let ra := internoDAGCanonica a t
      have hpa := internoDAGCanonica_propriedades a t hv
      have ha := iha t hv hn
      let rb := internoDAGCanonica b ra.1
      have hpb := internoDAGCanonica_propriedades b ra.1 hpa.1
      have hb := ihb ra.1 hpa.1 (internoDAGCanonica_nodup a t hn)
      have ha' : FormaDe rb.1 ra.2 (canon a) := formaDe_extensao hpb.2.1 ha
      have hnb : rb.1.Nodup := internoDAGCanonica_nodup b ra.1 (internoDAGCanonica_nodup a t hn)
      have h := internoE_forma hnb ha' hb
      simpa [internoDAGCanonica, canon, ra, rb] using h
  | ou a b iha ihb =>
      intro t hv hn
      let ra := internoDAGCanonica a t
      have hpa := internoDAGCanonica_propriedades a t hv
      have ha := iha t hv hn
      let rb := internoDAGCanonica b ra.1
      have hpb := internoDAGCanonica_propriedades b ra.1 hpa.1
      have hb := ihb ra.1 hpa.1 (internoDAGCanonica_nodup a t hn)
      have ha' : FormaDe rb.1 ra.2 (canon a) := formaDe_extensao hpb.2.1 ha
      have hnb : rb.1.Nodup := internoDAGCanonica_nodup b ra.1 (internoDAGCanonica_nodup a t hn)
      have h := internoOU_forma hnb ha' hb
      simpa [internoDAGCanonica, canon, ra, rb] using h


end TGLExt.FormaDeDag


namespace TGLExt.TransporteForma

open TGLExt
open TGLExt.ODAGDaEliminacao
open TGLExt.FormaDeDag
open TGLExt.FormaIsomorfa
open TGLExt.RestricaoInternaCanonica
open TGLExt.RecorrenciaParDAG
open TGLExt.NodupCanonica
open TGLExt.TraducaoTuring

variable {n : ℕ}

/-- Desenrola um ID em um DAG, usando ValidaID para descer aos filhos estritamente menores. -/
def desenrolaID (t : List (No n)) (hv : ValidaID t) (i : ℕ) : Dag n :=
  match h : t[i]? with
  | some (No.e a b) => .e (desenrolaID t hv a) (desenrolaID t hv b)
  | some (No.ou a b) => .ou (desenrolaID t hv a) (desenrolaID t hv b)
  | some No.falso => .falso
  | some No.verdadeiro => .verdadeiro
  | some (No.letra l) => .letra l
  | none => .falso
termination_by i
decreasing_by
  all_goals
    have hlt : a < i ∧ b < i := hv i _ h
    omega

/-- Todo ID representa o DAG que ele desenrola. -/
theorem formaDe_desenrolaID (t : List (No n)) (hv : ValidaID t) (i : ℕ)
    (hi : i < t.length) : FormaDe t i (desenrolaID t hv i) := by
  induction i using Nat.strong_induction_on with
  | h i ih =>
      rw [desenrolaID]
      cases h : t[i]? with
      | none =>
          have hs := List.getElem?_eq_getElem hi
          rw [h] at hs
          cases hs
      | some no =>
          cases no with
          | e a b =>
              have hab : a < i ∧ b < i := hv i _ h
              exact ⟨a, b, h, ih a hab.1 (by omega), ih b hab.2 (by omega)⟩
          | ou a b =>
              have hab : a < i ∧ b < i := hv i _ h
              exact ⟨a, b, h, ih a hab.1 (by omega), ih b hab.2 (by omega)⟩
          | falso => exact h
          | verdadeiro => exact h
          | letra l => exact h

/-- A compactação concreta preserva a forma de todo ID vivo. -/
theorem formaDe_compactacaoDosVivos (t : List (No n)) (vivos : List ℕ)
    (hf : Fechado vivos t) {i : ℕ} (hi : i ∈ vivos) {d : Dag n} (hd : FormaDe t i d) :
    FormaDe (compactacaoDosVivos vivos t) (indiceNat i vivos) d := by
  induction d generalizing i with
  | falso =>
      have hr := reindexa_compactacaoDosVivos vivos t i hi No.falso hd
      simpa [FormaDe, mapeiaNo] using hr
  | verdadeiro =>
      have hr := reindexa_compactacaoDosVivos vivos t i hi No.verdadeiro hd
      simpa [FormaDe, mapeiaNo] using hr
  | letra l =>
      have hr := reindexa_compactacaoDosVivos vivos t i hi (No.letra l) hd
      simpa [FormaDe, mapeiaNo] using hr
  | e a b iha ihb =>
      obtain ⟨ia, ib, hroot, ha, hb⟩ := hd
      have hc : filhosPertencem (No.e ia ib) vivos := hf i _ hi hroot
      have hr := reindexa_compactacaoDosVivos vivos t i hi (No.e ia ib) hroot
      refine ⟨indiceNat ia vivos, indiceNat ib vivos, ?_, iha hc.1 ha, ihb hc.2 hb⟩
      simpa [mapeiaNo] using hr
  | ou a b iha ihb =>
      obtain ⟨ia, ib, hroot, ha, hb⟩ := hd
      have hc : filhosPertencem (No.ou ia ib) vivos := hf i _ hi hroot
      have hr := reindexa_compactacaoDosVivos vivos t i hi (No.ou ia ib) hroot
      refine ⟨indiceNat ia vivos, indiceNat ib vivos, ?_, iha hc.1 ha, ihb hc.2 hb⟩
      simpa [mapeiaNo] using hr

/-- A compactação ordenada preserva a forma dos vivos. -/
theorem formaDe_compactacaoOrdenada (t : List (No n)) (hv : ValidaID t)
    (vivos : List ℕ) (hf : Fechado vivos t) {i : ℕ} (hi : i ∈ vivos)
    (hi0 : i < t.length) {d : Dag n} (hd : FormaDe t i d) :
    FormaDe (compactacaoOrdenada vivos t) (indiceNat i (ordenaVivos vivos t)) d := by
  exact formaDe_compactacaoDosVivos t (ordenaVivos vivos t)
    (fechado_ordenaVivos t hv vivos hf)
    ((mem_ordenaVivos vivos t i).mpr ⟨hi0, hi⟩) hd

/-- Equações controladas do desenrolamento, sem expansão recursiva pelo simplificador. -/
theorem desenrolaID_falso (t : List (No n)) (hv : ValidaID t) {i : ℕ}
    (h : t[i]? = some No.falso) : desenrolaID t hv i = .falso := by
  conv_lhs => rw [desenrolaID]
  split <;> simp_all

theorem desenrolaID_verdadeiro (t : List (No n)) (hv : ValidaID t) {i : ℕ}
    (h : t[i]? = some No.verdadeiro) : desenrolaID t hv i = .verdadeiro := by
  conv_lhs => rw [desenrolaID]
  split <;> simp_all

theorem desenrolaID_letra (t : List (No n)) (hv : ValidaID t) {i : ℕ} {l : Literal n}
    (h : t[i]? = some (No.letra l)) : desenrolaID t hv i = .letra l := by
  conv_lhs => rw [desenrolaID]
  split <;> simp_all

theorem desenrolaID_e (t : List (No n)) (hv : ValidaID t) {i a b : ℕ}
    (h : t[i]? = some (No.e a b)) :
    desenrolaID t hv i = .e (desenrolaID t hv a) (desenrolaID t hv b) := by
  conv_lhs => rw [desenrolaID]
  split <;> simp_all

theorem desenrolaID_ou (t : List (No n)) (hv : ValidaID t) {i a b : ℕ}
    (h : t[i]? = some (No.ou a b)) :
    desenrolaID t hv i = .ou (desenrolaID t hv a) (desenrolaID t hv b) := by
  conv_lhs => rw [desenrolaID]
  split <;> simp_all

/-- Cada ID processado pela restrição representa o seu DAG desenrolado, restringido e canonicalizado. -/
theorem restringeAteCanonico_forma (t : List (No n)) (hv : ValidaID t) (v : Fin n) (b : Bool)
    (base : List (No n)) (hbV : ValidaID base) (hbN : base.Nodup) :
    ∀ (k : ℕ), k ≤ t.length → ∀ (i : ℕ), i < k →
      FormaDe (restringeAteCanonico t v b base k).tabela
        ((restringeAteCanonico t v b base k).mapa[i]?.getD 0)
        (canon (restringe v b (desenrolaID t hv i))) := by
  intro k
  induction k with
  | zero => intro hk i hi; omega
  | succ k ih =>
      intro hk i hi
      let s := restringeAteCanonico t v b base k
      have hs : BomEstadoRestricao base s := restringeAteCanonico_bom t hv v b base hbV k
      have hml : s.mapa.length = k := restringeAteCanonico_mapa_length t v b base k
      let r := internoRestritoCanonico v b s.mapa (t[k]?.getD .falso) s.tabela
      have hr : ValidaID r.1 ∧ Extensao s.tabela r.1 ∧ r.2 < r.1.length := by
        simpa [r] using internoRestritoCanonico_propriedades t hv v b base k s hml hs
      have hsn : s.tabela.Nodup := restringeAteCanonico_nodup t v b base hbN k
      by_cases hik : i < k
      · have hmap : (s.mapa ++ [r.2])[i]? = s.mapa[i]? := by
          apply List.getElem?_append_left
          omega
        change FormaDe r.1 ((s.mapa ++ [r.2])[i]?.getD 0) _
        rw [hmap]
        exact formaDe_extensao hr.2.1 (ih (by omega) i hik)
      · have hie : i = k := by omega
        subst i
        have hkt : k < t.length := by omega
        have hmap : (s.mapa ++ [r.2])[k]? = some r.2 := by
          rw [List.getElem?_append_right (show s.mapa.length ≤ k by omega)]
          rw [hml, Nat.sub_self]
          rfl
        change FormaDe r.1 ((s.mapa ++ [r.2])[k]?.getD 0) _
        rw [hmap]
        simp only [Option.getD_some]
        cases hno : t[k]? with
        | none =>
            have hs0 := List.getElem?_eq_getElem hkt
            rw [hno] at hs0
            cases hs0
        | some no =>
            cases no with
            | falso =>
                rw [desenrolaID_falso t hv hno]
                simpa [r, internoRestritoCanonico, hno, noRestritoCom,
                  restringe, canon, FormaDe] using internoNo_getElem? (No.falso (n := n)) s.tabela
            | verdadeiro =>
                rw [desenrolaID_verdadeiro t hv hno]
                simpa [r, internoRestritoCanonico, hno, noRestritoCom,
                  restringe, canon, FormaDe] using internoNo_getElem? (No.verdadeiro (n := n)) s.tabela
            | letra l =>
                rw [desenrolaID_letra t hv hno]
                by_cases hlv : l.var = v
                · by_cases hbv : b = l.pos <;>
                    simpa [r, internoRestritoCanonico, hno, noRestritoCom,
                      restringe, canon, FormaDe, hlv, hbv] using
                      internoNo_getElem? (noRestritoCom v b s.mapa (No.letra l)) s.tabela
                · simpa [r, internoRestritoCanonico, hno, noRestritoCom,
                    restringe, canon, FormaDe, hlv] using
                    internoNo_getElem? (noRestritoCom v b s.mapa (No.letra l)) s.tabela
            | e a c =>
                have hac : a < k ∧ c < k := hv k _ hno
                have ha := ih (by omega) a hac.1
                have hc := ih (by omega) c hac.2
                rw [desenrolaID_e t hv hno]
                have h := internoE_forma hsn ha hc
                simpa [r, internoRestritoCanonico, hno, restringe, canon] using h
            | ou a c =>
                have hac : a < k ∧ c < k := hv k _ hno
                have ha := ih (by omega) a hac.1
                have hc := ih (by omega) c hac.2
                rw [desenrolaID_ou t hv hno]
                have h := internoOU_forma hsn ha hc
                simpa [r, internoRestritoCanonico, hno, restringe, canon] using h

/-- A restrição completa de um ID representa a restrição canônica do DAG desenrolado. -/
theorem restringeIDMemoCanonico_forma (t : List (No n)) (hv : ValidaID t) (hn : t.Nodup)
    (v : Fin n) (b : Bool) (base : List (No n)) (hbV : ValidaID base) (hbN : base.Nodup)
    (i : ℕ) (hi : i < t.length) :
    FormaDe (restringeIDMemoCanonico t hv v b base i).1
      (restringeIDMemoCanonico t hv v b base i).2
      (canon (restringe v b (desenrolaID t hv i))) := by
  exact restringeAteCanonico_forma t hv v b base hbV hbN t.length (Nat.le_refl _) i hi

/-- A eliminação interna representa exatamente eliminaCanon do DAG desenrolado. -/
theorem eliminaIDMemoCanonicaInterna_forma (t : List (No n)) (hv : ValidaID t) (hn : t.Nodup)
    (v : Fin n) (i : ℕ) (hi : i < t.length) :
    let r := eliminaIDMemoCanonicaInterna t hv v i
    FormaDe r.1 r.2 (canon (elimina v (desenrolaID t hv i))) := by
  let a := restringeIDMemoCanonico t hv v false t i
  have ha := restringeIDMemoCanonico_forma t hv hn v false t hv hn i hi
  have hpa := restringeIDMemoCanonico_propriedades t hv v false t hv i hi
  have hna : a.1.Nodup := restringeAteCanonico_nodup t v false t hn t.length
  let b := restringeIDMemoCanonico t hv v true a.1 i
  have hb := restringeIDMemoCanonico_forma t hv hn v true a.1 hpa.1 hna i hi
  have hpb := restringeIDMemoCanonico_propriedades t hv v true a.1 hpa.1 i hi
  have hnb : b.1.Nodup := restringeAteCanonico_nodup t v true a.1 hna t.length
  have ha' : FormaDe b.1 a.2 (canon (restringe v false (desenrolaID t hv i))) :=
    formaDe_extensao hpb.2.1 ha
  have h := internoOU_forma hnb ha' hb
  simpa [eliminaIDMemoCanonicaInterna, eliminaCanon, elimina, canon, a, b] using h

end TGLExt.TransporteForma


namespace TGLExt.IsoPorDesenrolamento

open TGLExt
open TGLExt.ODAGDaEliminacao
open TGLExt.FormaDeDag
open TGLExt.TransporteForma
open TGLExt.FormaIsomorfa
open TGLExt.FormaIsomorfaExtensao
open TGLExt.TraducaoTuring

variable {n : ℕ}

/-- O desenrolamento é injetivo entre IDs válidos de uma tabela Nodup. -/
theorem desenrolaID_inj (t : List (No n)) (hv : ValidaID t) (hn : t.Nodup)
    {i j : ℕ} (hi : i < t.length) (hj : j < t.length)
    (h : desenrolaID t hv i = desenrolaID t hv j) : i = j := by
  have hfi := formaDe_desenrolaID t hv i hi
  have hfj := formaDe_desenrolaID t hv j hj
  rw [h] at hfi
  exact formaDe_id_unica hn hfi hfj

/-- Mapa escolhido pela cobertura dos DAGs desenrolados. -/
def mapaUnroll (A B : EstadoPendente n) (hvA : ValidaID A.tabela) (hvB : ValidaID B.tabela)
    (h : ∀ i, i < A.tabela.length →
      ∃ j, j < B.tabela.length ∧ desenrolaID B.tabela hvB j = desenrolaID A.tabela hvA i) :
    ℕ → ℕ :=
  fun i => if hi : i < A.tabela.length then Classical.choose (h i hi) else 0

/-- A especificação do mapa escolhido para um ID válido. -/
theorem mapaUnroll_spec (A B : EstadoPendente n) (hvA : ValidaID A.tabela)
    (hvB : ValidaID B.tabela)
    (h : ∀ i, i < A.tabela.length →
      ∃ j, j < B.tabela.length ∧ desenrolaID B.tabela hvB j = desenrolaID A.tabela hvA i)
    {i : ℕ} (hi : i < A.tabela.length) :
    mapaUnroll A B hvA hvB h i < B.tabela.length ∧
      desenrolaID B.tabela hvB (mapaUnroll A B hvA hvB h i) = desenrolaID A.tabela hvA i := by
  unfold mapaUnroll
  rw [dif_pos hi]
  exact Classical.choose_spec (h i hi)

/-- O mapa por cobertura preserva os nós e traduz os filhos pelo mesmo mapa. -/
theorem nos_mapaUnroll (A B : EstadoPendente n) (hvA : ValidaID A.tabela)
    (hvB : ValidaID B.tabela) (hnB : B.tabela.Nodup)
    (h : ∀ i, i < A.tabela.length →
      ∃ j, j < B.tabela.length ∧ desenrolaID B.tabela hvB j = desenrolaID A.tabela hvA i)
    {i : ℕ} {no : No n} (hi : A.tabela[i]? = some no) :
    B.tabela[mapaUnroll A B hvA hvB h i]? =
      some (mapaNo (mapaUnroll A B hvA hvB h) no) := by
  let ρ := mapaUnroll A B hvA hvB h
  have hi0 : i < A.tabela.length := indice_valido_de_getElem hi
  have hspec := mapaUnroll_spec A B hvA hvB h hi0
  have hfB : FormaDe B.tabela (ρ i) (desenrolaID A.tabela hvA i) := by
    have hb := formaDe_desenrolaID B.tabela hvB (ρ i) hspec.1
    rwa [hspec.2] at hb
  cases no with
  | falso =>
      rw [desenrolaID_falso A.tabela hvA hi] at hfB
      simpa [ρ, mapaNo, FormaDe] using hfB
  | verdadeiro =>
      rw [desenrolaID_verdadeiro A.tabela hvA hi] at hfB
      simpa [ρ, mapaNo, FormaDe] using hfB
  | letra l =>
      rw [desenrolaID_letra A.tabela hvA hi] at hfB
      simpa [ρ, mapaNo, FormaDe] using hfB
  | e a b =>
      rw [desenrolaID_e A.tabela hvA hi] at hfB
      obtain ⟨ia, ib, hroot, hia, hib⟩ := hfB
      have hab : a < i ∧ b < i := hvA i _ hi
      have ha0 : a < A.tabela.length := by omega
      have hb0 : b < A.tabela.length := by omega
      have hsa := mapaUnroll_spec A B hvA hvB h ha0
      have hsb := mapaUnroll_spec A B hvA hvB h hb0
      have hfa : FormaDe B.tabela (ρ a) (desenrolaID A.tabela hvA a) := by
        have h0 := formaDe_desenrolaID B.tabela hvB (ρ a) hsa.1
        rwa [hsa.2] at h0
      have hfb : FormaDe B.tabela (ρ b) (desenrolaID A.tabela hvA b) := by
        have h0 := formaDe_desenrolaID B.tabela hvB (ρ b) hsb.1
        rwa [hsb.2] at h0
      have hpa : ρ a = ia := formaDe_id_unica hnB hfa hia
      have hpb : ρ b = ib := formaDe_id_unica hnB hfb hib
      subst ia
      subst ib
      simpa [ρ, mapaNo] using hroot
  | ou a b =>
      rw [desenrolaID_ou A.tabela hvA hi] at hfB
      obtain ⟨ia, ib, hroot, hia, hib⟩ := hfB
      have hab : a < i ∧ b < i := hvA i _ hi
      have ha0 : a < A.tabela.length := by omega
      have hb0 : b < A.tabela.length := by omega
      have hsa := mapaUnroll_spec A B hvA hvB h ha0
      have hsb := mapaUnroll_spec A B hvA hvB h hb0
      have hfa : FormaDe B.tabela (ρ a) (desenrolaID A.tabela hvA a) := by
        have h0 := formaDe_desenrolaID B.tabela hvB (ρ a) hsa.1
        rwa [hsa.2] at h0
      have hfb : FormaDe B.tabela (ρ b) (desenrolaID A.tabela hvA b) := by
        have h0 := formaDe_desenrolaID B.tabela hvB (ρ b) hsb.1
        rwa [hsb.2] at h0
      have hpa : ρ a = ia := formaDe_id_unica hnB hfa hia
      have hpb : ρ b = ib := formaDe_id_unica hnB hfb hib
      subst ia
      subst ib
      simpa [ρ, mapaNo] using hroot

/-- Cobertura nos dois sentidos e raízes únicas equivalentes induzem um isomorfismo de IDs. -/
def isomorfismoUnroll {A B : EstadoPendente n} (hvA : ValidaID A.tabela)
    (hvB : ValidaID B.tabela) (hnA : A.tabela.Nodup) (hnB : B.tabela.Nodup)
    (hAB : ∀ i, i < A.tabela.length →
      ∃ j, j < B.tabela.length ∧ desenrolaID B.tabela hvB j = desenrolaID A.tabela hvA i)
    (hBA : ∀ i, i < B.tabela.length →
      ∃ j, j < A.tabela.length ∧ desenrolaID A.tabela hvA j = desenrolaID B.tabela hvB i)
    (hroots : ∃ rA rB, A.raizes = [rA] ∧ B.raizes = [rB] ∧
      desenrolaID A.tabela hvA rA = desenrolaID B.tabela hvB rB) :
    IsomorfismoIDs A B := by
  let ρ := mapaUnroll A B hvA hvB hAB
  let σ := mapaUnroll B A hvB hvA hBA
  refine
    { para := ρ
      volta := σ
      nos_para := by
        intro i no hi
        exact nos_mapaUnroll A B hvA hvB hnB hAB hi
      nos_volta := by
        intro i no hi
        exact nos_mapaUnroll B A hvB hvA hnA hBA hi
      para_volta := by
        intro i hi
        have h1 := mapaUnroll_spec A B hvA hvB hAB hi
        have h2 := mapaUnroll_spec B A hvB hvA hBA h1.1
        have heq : desenrolaID A.tabela hvA (σ (ρ i)) = desenrolaID A.tabela hvA i :=
          h2.2.trans h1.2
        exact desenrolaID_inj A.tabela hvA hnA h2.1 hi heq
      volta_para := by
        intro i hi
        have h1 := mapaUnroll_spec B A hvB hvA hBA hi
        have h2 := mapaUnroll_spec A B hvA hvB hAB h1.1
        have heq : desenrolaID B.tabela hvB (ρ (σ i)) = desenrolaID B.tabela hvB i :=
          h2.2.trans h1.2
        exact desenrolaID_inj B.tabela hvB hnB h2.1 hi heq
      raizes := by
        obtain ⟨rA, rB, hRA, hRB, hroot⟩ := hroots
        have hrA : rA < A.tabela.length := A.hb rA (by simp [hRA])
        have hrB : rB < B.tabela.length := B.hb rB (by simp [hRB])
        have hspec := mapaUnroll_spec A B hvA hvB hAB hrA
        have heq : desenrolaID B.tabela hvB (ρ rA) = desenrolaID B.tabela hvB rB :=
          hspec.2.trans hroot
        have hpr : ρ rA = rB := desenrolaID_inj B.tabela hvB hnB hspec.1 hrB heq
        simp [hRA, hRB, hpr, ρ] }

end TGLExt.IsoPorDesenrolamento


namespace TGLExt.CoberturaPorForma

open TGLExt
open TGLExt.ODAGDaEliminacao
open TGLExt.TransporteForma
open TGLExt.FormaDeDag
open TGLExt.AlcanceUsaVariavel
open TGLExt.FormaIsomorfa
open TGLExt.TraducaoTuring

variable {n : ℕ}

/-- Todo ID alcançável desenrola um sub-DAG da raiz. -/
theorem desenrola_mem_subDags_de_alc (t : List (No n)) (hv : ValidaID t)
    {root i : ℕ} (hAlc : Alc t root i) :
    desenrolaID t hv i ∈ subDags (desenrolaID t hv root) := by
  induction hAlc with
  | refl i => exact mem_subDags _
  | @e_esq i a b j hab hAlc ih =>
      rw [desenrolaID_e t hv hab]
      simp only [subDags, List.mem_dedup, List.mem_cons, List.mem_append]
      exact Or.inr (Or.inl ih)
  | @e_dir i a b j hab hAlc ih =>
      rw [desenrolaID_e t hv hab]
      simp only [subDags, List.mem_dedup, List.mem_cons, List.mem_append]
      exact Or.inr (Or.inr ih)
  | @ou_esq i a b j hab hAlc ih =>
      rw [desenrolaID_ou t hv hab]
      simp only [subDags, List.mem_dedup, List.mem_cons, List.mem_append]
      exact Or.inr (Or.inl ih)
  | @ou_dir i a b j hab hAlc ih =>
      rw [desenrolaID_ou t hv hab]
      simp only [subDags, List.mem_dedup, List.mem_cons, List.mem_append]
      exact Or.inr (Or.inr ih)

/-- Toda sub-DAG de uma raiz representada ocorre como desenrolamento de algum ID. -/
theorem existe_desenrola_subDag (t : List (No n)) (hv : ValidaID t) {r : ℕ} {d : Dag n}
    (hr : FormaDe t r d) :
    ∀ {d' : Dag n}, d' ∈ subDags d →
      ∃ j, j < t.length ∧ desenrolaID t hv j = d' := by
  revert hr
  induction d generalizing r with
  | falso =>
      intro hr d' hd'
      simp [subDags] at hd'
      subst d'
      exact ⟨r, formaDe_limite hr, (formaDe_unica _ _ hr (formaDe_desenrolaID t hv r (formaDe_limite hr))).symm⟩
  | verdadeiro =>
      intro hr d' hd'
      simp [subDags] at hd'
      subst d'
      exact ⟨r, formaDe_limite hr, (formaDe_unica _ _ hr (formaDe_desenrolaID t hv r (formaDe_limite hr))).symm⟩
  | letra l =>
      intro hr d' hd'
      simp [subDags] at hd'
      subst d'
      exact ⟨r, formaDe_limite hr, (formaDe_unica _ _ hr (formaDe_desenrolaID t hv r (formaDe_limite hr))).symm⟩
  | e a b iha ihb =>
      intro hr d' hd'
      obtain ⟨ia, ib, hroot, ha, hb⟩ := hr
      simp only [subDags, List.mem_dedup, List.mem_cons, List.mem_append] at hd'
      rcases hd' with hd' | hd' | hd'
      · subst d'
        exact ⟨r, indice_valido_de_getElem hroot,
          (formaDe_unica _ _ (show FormaDe t r (.e a b) from ⟨ia, ib, hroot, ha, hb⟩)
            (formaDe_desenrolaID t hv r (indice_valido_de_getElem hroot))).symm⟩
      · exact iha (r := ia) ha hd'
      · exact ihb (r := ib) hb hd'
  | ou a b iha ihb =>
      intro hr d' hd'
      obtain ⟨ia, ib, hroot, ha, hb⟩ := hr
      simp only [subDags, List.mem_dedup, List.mem_cons, List.mem_append] at hd'
      rcases hd' with hd' | hd' | hd'
      · subst d'
        exact ⟨r, indice_valido_de_getElem hroot,
          (formaDe_unica _ _ (show FormaDe t r (.ou a b) from ⟨ia, ib, hroot, ha, hb⟩)
            (formaDe_desenrolaID t hv r (indice_valido_de_getElem hroot))).symm⟩
      · exact iha (r := ia) ha hd'
      · exact ihb (r := ib) hb hd'

end TGLExt.CoberturaPorForma


namespace TGLExt.AlcanceDaCompactacao

open TGLExt
open TGLExt.ODAGDaEliminacao
open TGLExt.AlcanceUsaVariavel
open TGLExt.TraducaoTuring

variable {n : ℕ}

/-- Alcance por concatenação de caminhos. -/
theorem alc_trans {t : List (No n)} {i j k : ℕ} (h1 : Alc t i j) (h2 : Alc t j k) :
    Alc t i k := by
  induction h1 generalizing k with
  | refl i => exact h2
  | @e_esq i a b j hab h1 ih => exact Alc.e_esq hab (ih h2)
  | @e_dir i a b j hab h1 ih => exact Alc.e_dir hab (ih h2)
  | @ou_esq i a b j hab h1 ih => exact Alc.ou_esq hab (ih h2)
  | @ou_dir i a b j hab h1 ih => exact Alc.ou_dir hab (ih h2)

/-- Ser alcançável de alguma das raízes fornecidas. -/
def AlcDeRaizes (t : List (No n)) (raizes : List ℕ) (i : ℕ) : Prop :=
  ∃ r, r ∈ raizes ∧ Alc t r i

/-- Uma expansão mantém a propriedade de ser alcançável das raízes. -/
theorem alc_de_expande (origem : List (No n)) (raizes vivos : List ℕ)
    (hb : ∀ i ∈ vivos, i < origem.length)
    (hc : ∀ i ∈ vivos, AlcDeRaizes origem raizes i) :
    ∀ i ∈ expandeVivos origem vivos, AlcDeRaizes origem raizes i := by
  intro i hi
  rw [mem_expandeVivos] at hi
  rcases hi with hi | ⟨j, hj, hi⟩
  · exact hc i hi
  · obtain ⟨r, hr, hAlc⟩ := hc j hj
    have hj0 := hb j hj
    have hget : origem[j]? = some (leituraNo origem j) := by
      simp [leituraNo, List.getElem?_eq_getElem hj0]
    cases hn : leituraNo origem j with
    | e a b =>
        simp [filhosLista, hn] at hi
        rcases hi with rfl | rfl
        · exact ⟨r, hr, alc_trans hAlc (Alc.e_esq (by simpa [hn] using hget) (Alc.refl _))⟩
        · exact ⟨r, hr, alc_trans hAlc (Alc.e_dir (by simpa [hn] using hget) (Alc.refl _))⟩
    | ou a b =>
        simp [filhosLista, hn] at hi
        rcases hi with rfl | rfl
        · exact ⟨r, hr, alc_trans hAlc (Alc.ou_esq (by simpa [hn] using hget) (Alc.refl _))⟩
        · exact ⟨r, hr, alc_trans hAlc (Alc.ou_dir (by simpa [hn] using hget) (Alc.refl _))⟩
    | falso => simp [filhosLista, hn] at hi
    | verdadeiro => simp [filhosLista, hn] at hi
    | letra l => simp [filhosLista, hn] at hi

/-- A coleta por expansões preserva o alcance das raízes iniciais. -/
theorem coletaVivos_alc (origem : List (No n)) (hv : ValidaID origem) (raizes : List ℕ) :
    ∀ (vivos : List ℕ) (hn : vivos.Nodup) (hb : ∀ i ∈ vivos, i < origem.length),
      (∀ i ∈ vivos, AlcDeRaizes origem raizes i) →
      ∀ i ∈ coletaVivos origem hv vivos hn hb, AlcDeRaizes origem raizes i := by
  intro vivos
  let P : List ℕ → Prop := fun v =>
    ∀ (hn : v.Nodup) (hb : ∀ i ∈ v, i < origem.length),
      (∀ i ∈ v, AlcDeRaizes origem raizes i) →
      ∀ i ∈ coletaVivos origem hv v hn hb, AlcDeRaizes origem raizes i
  have main : P vivos := by
    refine WellFounded.induction (measure (fun v : List ℕ => origem.length - v.length)).wf vivos ?_
    intro v ih hn hb hc i hi
    unfold coletaVivos at hi
    split at hi
    · next hlen => exact hc i hi
    · next hlen =>
        have hle := expandeVivos_len_le origem v hn
        have hb' := expandeVivos_validos origem hv v hb
        have hbound := lista_ids_tamanho_limitado (expandeVivos origem v) origem.length
          (expandeVivos_nodup origem v) hb'
        have hlt : v.length < (expandeVivos origem v).length := by omega
        have hmedida : origem.length - (expandeVivos origem v).length < origem.length - v.length := by
          omega
        have hc' := alc_de_expande origem raizes v hb hc
        exact ih (expandeVivos origem v) hmedida (expandeVivos_nodup origem v) hb' hc' i hi
  exact main

/-- A coleta das raízes contém apenas IDs alcançáveis delas. -/
theorem coletaDasRaizes_alc (origem : List (No n)) (hv : ValidaID origem) (raizes : List ℕ)
    (hb : ∀ i ∈ raizes, i < origem.length) {i : ℕ}
    (hi : i ∈ coletaDasRaizes origem hv raizes hb) : AlcDeRaizes origem raizes i := by
  exact coletaVivos_alc origem hv raizes raizes.dedup (List.nodup_dedup _) (by
    intro j hj
    exact hb j (by simpa using hj)) (by
    intro j hj
    exact ⟨j, by simpa using hj, Alc.refl j⟩) i hi

end TGLExt.AlcanceDaCompactacao


namespace TGLExt.CoberturaCompactada

open TGLExt
open TGLExt.ODAGDaEliminacao
open TGLExt.AlcanceUsaVariavel
open TGLExt.AlcanceDaCompactacao
open TGLExt.TransporteForma
open TGLExt.FormaDeDag
open TGLExt.TraducaoTuring

variable {n : ℕ}

/-- Cada ID compactado tem um antigo alcançável com o mesmo DAG desenrolado. -/
theorem existe_antigo_alcancavel_desenrola_compacta (s : EstadoPendente n)
    (hv : ValidaID s.tabela) {p : ℕ}
    (hp : p < (compactaPendenteOrdenado s hv).tabela.length) :
    ∃ i, AlcDeRaizes s.tabela s.raizes i ∧
      desenrolaID s.tabela hv i =
        desenrolaID (compactaPendenteOrdenado s hv).tabela
          (compactaPendenteOrdenado_validaID s hv) p := by
  let vivos := coletaDasRaizes s.tabela hv s.raizes s.hb
  let ord := ordenaVivos vivos s.tabela
  have hpLen : p < ord.length := by
    have h := hp
    change p < (compactacaoOrdenada vivos s.tabela).length at h
    rw [compactacaoOrdenada, compactacaoDosVivos_tamanho] at h
    exact h
  let i := ord[p]
  have hpi : ord[p]? = some i := by simpa [i] using List.getElem?_eq_getElem hpLen
  have hiOrd : i ∈ ord := by simpa [i] using List.getElem_mem hpLen
  have hiV : i ∈ vivos := ((mem_ordenaVivos vivos s.tabela i).mp hiOrd).2
  have hi0 : i < s.tabela.length := ((mem_ordenaVivos vivos s.tabela i).mp hiOrd).1
  have hAlc : AlcDeRaizes s.tabela s.raizes i := coletaDasRaizes_alc s.tabela hv s.raizes s.hb hiV
  have hpV := coletaDasRaizes_propriedades s.tabela hv s.raizes s.hb
  have hdOrig : FormaDe s.tabela i (desenrolaID s.tabela hv i) :=
    formaDe_desenrolaID s.tabela hv i hi0
  have hdComp : FormaDe (compactaPendenteOrdenado s hv).tabela (indiceNat i ord)
      (desenrolaID s.tabela hv i) := by
    simpa [compactaPendenteOrdenado, vivos, ord] using
      formaDe_compactacaoOrdenada s.tabela hv vivos hpV.2.2.1 hiV hi0 hdOrig
  have hidx : indiceNat i ord = p :=
    indiceNat_eq_getElem ord (ordenaVivos_nodup vivos s.tabela) hpi
  rw [hidx] at hdComp
  have hdNew : FormaDe (compactaPendenteOrdenado s hv).tabela p
      (desenrolaID (compactaPendenteOrdenado s hv).tabela
        (compactaPendenteOrdenado_validaID s hv) p) :=
    formaDe_desenrolaID _ _ _ hp
  refine ⟨i, hAlc, ?_⟩
  exact formaDe_unica _ _ hdComp hdNew

end TGLExt.CoberturaCompactada


namespace TGLExt.EstadosLimposIsomorfos

open TGLExt
open TGLExt.ODAGDaEliminacao
open TGLExt.TransporteForma
open TGLExt.FormaDeDag
open TGLExt.CoberturaPorForma
open TGLExt.CoberturaCompactada
open TGLExt.AlcanceDaCompactacao
open TGLExt.IsoPorDesenrolamento
open TGLExt.FormaIsomorfa
open TGLExt.FormaIsomorfaExtensao
open TGLExt.RestricaoInternaCanonica
open TGLExt.IgualdadeOrdemBoa
open TGLExt.NodupCanonica
open TGLExt.CanonNormalForma
open TGLExt.TraducaoTuring

variable {n : ℕ}

/-- Um estado limpo de d: raiz única que representa d e todos os nós são sub-DAGs de d. -/
def LimpoEm (A : EstadoPendente n) (hv : ValidaID A.tabela) (d : Dag n) : Prop :=
  ∃ r, A.raizes = [r] ∧ FormaDe A.tabela r d ∧
    ∀ i, i < A.tabela.length → desenrolaID A.tabela hv i ∈ subDags d

/-- Duas formas limpas do mesmo DAG são isomorfas. -/
def isomorfismo_de_limpos {A B : EstadoPendente n} {d : Dag n}
    (hvA : ValidaID A.tabela) (hvB : ValidaID B.tabela)
    (hnA : A.tabela.Nodup) (hnB : B.tabela.Nodup)
    (hA : LimpoEm A hvA d) (hB : LimpoEm B hvB d) : IsomorfismoIDs A B := by
  let rA := Classical.choose hA
  let rB := Classical.choose hB
  have hRA : A.raizes = [rA] := (Classical.choose_spec hA).1
  have hRB : B.raizes = [rB] := (Classical.choose_spec hB).1
  have hfA : FormaDe A.tabela rA d := (Classical.choose_spec hA).2.1
  have hfB : FormaDe B.tabela rB d := (Classical.choose_spec hB).2.1
  have hsubA := (Classical.choose_spec hA).2.2
  have hsubB := (Classical.choose_spec hB).2.2
  have hrootA : desenrolaID A.tabela hvA rA = d :=
    (formaDe_unica _ _ hfA (formaDe_desenrolaID A.tabela hvA rA (A.hb rA (by simp [hRA])))).symm
  have hrootB : desenrolaID B.tabela hvB rB = d :=
    (formaDe_unica _ _ hfB (formaDe_desenrolaID B.tabela hvB rB (B.hb rB (by simp [hRB])))).symm
  apply isomorfismoUnroll hvA hvB hnA hnB
  · intro i hi
    exact existe_desenrola_subDag B.tabela hvB hfB (hsubA i hi)
  · intro i hi
    exact existe_desenrola_subDag A.tabela hvA hfA (hsubB i hi)
  · exact ⟨rA, rB, hRA, hRB, hrootA.trans hrootB.symm⟩

/-- A compactação de uma raiz que representa d produz uma forma limpa de d. -/
theorem limpo_compactaPendenteOrdenado (u : EstadoPendente n) (hv : ValidaID u.tabela)
    {r : ℕ} {d : Dag n} (hroots : u.raizes = [r]) (hform : FormaDe u.tabela r d) :
    LimpoEm (compactaPendenteOrdenado u hv) (compactaPendenteOrdenado_validaID u hv) d := by
  let C := compactaPendenteOrdenado u hv
  let vivos := coletaDasRaizes u.tabela hv u.raizes u.hb
  let ord := ordenaVivos vivos u.tabela
  have hp := coletaDasRaizes_propriedades u.tabela hv u.raizes u.hb
  have hr : r < u.tabela.length := u.hb r (by simp [hroots])
  have hrV : r ∈ vivos := hp.2.2.2 r (by simp [hroots])
  let rC := indiceNat r ord
  have hrootsC : C.raizes = [rC] := by
    simp [C, compactaPendenteOrdenado, hroots, rC, ord, vivos]
  have hformC : FormaDe C.tabela rC d := by
    simpa [C, compactaPendenteOrdenado, rC, ord, vivos] using
      formaDe_compactacaoOrdenada u.tabela hv vivos hp.2.2.1 hrV hr hform
  refine ⟨rC, hrootsC, hformC, ?_⟩
  intro p hpC
  obtain ⟨i, hAlc, heq⟩ := existe_antigo_alcancavel_desenrola_compacta u hv hpC
  obtain ⟨r', hr', hAlc'⟩ := hAlc
  have hr'r : r' = r := by simpa [hroots] using hr'
  subst r'
  have hmem := desenrola_mem_subDags_de_alc u.tabela hv hAlc'
  have hroot : desenrolaID u.tabela hv r = d :=
    (formaDe_unica _ _ hform (formaDe_desenrolaID u.tabela hv r hr)).symm
  rw [← heq]
  rwa [hroot] at hmem

/-- Toda inicialização canônica compactada é uma forma limpa de canon d. -/
theorem limpo_inicialDagCanonicoCompactado (d : Dag n) :
    LimpoEm (inicialDagCanonicoCompactado d).estado
      (inicialDagCanonicoCompactado d).valida (canon d) := by
  have hv0 : ValidaID ([] : List (No n)) := by intro i no h; simp at h
  have hf := internoDAGCanonica_forma d [] hv0 (List.nodup_nil)
  simpa [inicialDagCanonicoCompactado, compactaValido] using
    limpo_compactaPendenteOrdenado (inicialDagCanonico d).estado (inicialDagCanonico d).valida
      (rfl : (inicialDagCanonico d).estado.raizes = [(internoDAGCanonica d []).2]) hf

/-- Uma única raiz que usa a variável passa pela junção sem mudar de identidade. -/
theorem juntaIDsCanonica_singleton_usa (t : List (No n)) (hv : ValidaID t)
    (v : Fin n) (r : ℕ) (hr : r < t.length) (hu : usaVariavel t v r = true) :
    juntaIDsCanonica t [r] = ((internoNo No.verdadeiro t).1, r) := by
  have hrF : t[r]? ≠ some No.falso := by
    intro h
    have hc : usaVariavel t v r = false := by simp [usaVariavel, contemVarID, h]
    rw [hc] at hu
    cases hu
  have hrV : t[r]? ≠ some No.verdadeiro := by
    intro h
    have hc : usaVariavel t v r = false := by simp [usaVariavel, contemVarID, h]
    rw [hc] at hu
    cases hu
  let q := internoNo No.verdadeiro t
  have hqRoot : q.1[q.2]? = some No.verdadeiro := by
    simpa [q] using internoNo_getElem? (No.verdadeiro (n := n)) t
  have htr : q.1[r]? = t[r]? := extensao_getElem? (internoNo_extensao _ _) r hr
  have h1 : q.1[r]? ≠ some No.falso := by rw [htr]; exact hrF
  have h2 : q.1[r]? ≠ some No.verdadeiro := by rw [htr]; exact hrV
  show internoE r q.2 q.1 = (q.1, r)
  simp [internoE, h1, h2, hqRoot]

/-- O passo interno compactado de uma forma limpa cuja raiz usa v é limpo de eliminaCanon v d. -/
theorem limpo_passo_interno {A : EstadoPendente n} {d : Dag n}
    (hvA : ValidaID A.tabela) (hnA : A.tabela.Nodup) (hA : LimpoEm A hvA d)
    (v : Fin n) (hu : usaVariavel A.tabela v (Classical.choose hA) = true) :
    LimpoEm (passoVariavelCanonicoInternoCompactado A hvA v)
      (passoVariavelCanonicoInternoCompactado_validaID A hvA v) (eliminaCanon v d) := by
  let r := Classical.choose hA
  change usaVariavel A.tabela v r = true at hu
  have hRA : A.raizes = [r] := (Classical.choose_spec hA).1
  have hfA : FormaDe A.tabela r d := (Classical.choose_spec hA).2.1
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

/-- O passo interno de uma forma limpa com ocorrência é isomorfo à inicialização limpa do eliminado. -/
def isomorfismo_passo_limpo {A : EstadoPendente n} {d : Dag n}
    (hvA : ValidaID A.tabela) (hnA : A.tabela.Nodup) (hA : LimpoEm A hvA d)
    (v : Fin n) (hu : usaVariavel A.tabela v (Classical.choose hA) = true) :
    IsomorfismoIDs (passoVariavelCanonicoInternoCompactado A hvA v)
      (inicialDagCanonicoCompactado (eliminaCanon v d)).estado := by
  have hC := limpo_passo_interno hvA hnA hA v hu
  have hT := limpo_inicialDagCanonicoCompactado (eliminaCanon v d)
  have hid : canon (eliminaCanon v d) = eliminaCanon v d := by
    simpa [eliminaCanon] using canon_idem (elimina v d)
  rw [hid] at hT
  exact isomorfismo_de_limpos
    (passoVariavelCanonicoInternoCompactado_validaID A hvA v)
    (inicialDagCanonicoCompactado (eliminaCanon v d)).valida
    (passoVariavelCanonicoInternoCompactado_nodup A hvA v hnA)
    (inicialDagCanonicoCompactado_nodup (eliminaCanon v d)) hC hT

/-- O tamanho da tabela é transportado exatamente pelo isomorfismo do passo limpo. -/
theorem tamanho_passo_limpo {A : EstadoPendente n} {d : Dag n}
    (hvA : ValidaID A.tabela) (hnA : A.tabela.Nodup) (hA : LimpoEm A hvA d)
    (v : Fin n) (hu : usaVariavel A.tabela v (Classical.choose hA) = true) :
    (passoVariavelCanonicoInternoCompactado A hvA v).tabela.length =
      (inicialDagCanonicoCompactado (eliminaCanon v d)).estado.tabela.length := by
  exact tamanho_de_isomorfismo (isomorfismo_passo_limpo hvA hnA hA v hu)



end TGLExt.EstadosLimposIsomorfos


namespace TGLExt.CotaOrdemIntercalada

open CLRS.Chapter34
open TGLExt
open TGLExt.ODAGDaEliminacao
open TGLExt.RestricaoInternaCanonica
open TGLExt.EstadosLimposIsomorfos
open TGLExt.FormaDeDag
open TGLExt.IgualdadeOrdemBoa
open TGLExt.RecorrenciaParDAG
open TGLExt.OrdemIntercaladaPares
open TGLExt.CanonNormalForma
open TGLExt.CotaInternaCanonica
open TGLExt.CotaInicialLimpa
open TGLExt.NodupCanonica
open TGLExt.AlcanceUsaVariavel
open TGLExt.TraducaoTuring
open IALD.LeitorDaFormula

variable {n : ℕ}

/-- A inicialização limpa nunca excede o número de construtores do DAG. -/
theorem tabela_inicial_dag_le_tamanho (d : Dag n) :
    (inicialDagCanonicoCompactado d).estado.tabela.length ≤ tamanho d := by
  calc
    (inicialDagCanonicoCompactado d).estado.tabela.length ≤
        (inicialDagCanonico d).estado.tabela.length := compactaPendenteOrdenado_nao_aumenta _ _
    _ = (internoDAGCanonica d []).1.length := rfl
    _ ≤ 0 + tamanho d := internoDAGCanonica_tamanho_tabela _ _
    _ = tamanho d := by omega

/-- O residual após x tem no máximo 2|R|+5 construtores. -/
theorem tamanho_residuo_x (x y : Fin n) (R : CNF n) (hxy : x ≠ y) (hx : SemVarCNF x R) :
    tamanho (eliminaCanon x (dagFormula (parIgualdade x y ++ R))) ≤
      2 * tamanho (dagFormula R) + 5 := by
  rw [elimina_x_par_com_resto x y R hxy hx]
  have h0 := tamanho_eCanon (.letra ⟨y, false⟩) (canon (dagFormula R))
  have h1 := tamanho_eCanon (.letra ⟨y, true⟩) (canon (dagFormula R))
  have h2 := tamanho_ouCanon
    (eCanon (.letra ⟨y, false⟩) (canon (dagFormula R)))
    (eCanon (.letra ⟨y, true⟩) (canon (dagFormula R)))
  have hc := tamanho_canon (dagFormula R)
  simp only [tamanho] at h0 h1 h2
  omega

/-- A forma limpa após x é exatamente o residual com as duas faces de y. -/
theorem limpo_depois_x {A : EstadoPendente n} (x y : Fin n) (R : CNF n)
    (hvA : ValidaID A.tabela) (hnA : A.tabela.Nodup)
    (hA : LimpoEm A hvA (canon (dagFormula (parIgualdade x y ++ R))))
    (hxy : x ≠ y) (hx : SemVarCNF x R)
    (hu : usaVariavel A.tabela x (Classical.choose hA) = true) :
    LimpoEm (passoVariavelCanonicoInternoCompactado A hvA x)
      (passoVariavelCanonicoInternoCompactado_validaID A hvA x)
      (ouCanon (eCanon (.letra ⟨y, false⟩) (canon (dagFormula R)))
        (eCanon (.letra ⟨y, true⟩) (canon (dagFormula R)))) := by
  have h := limpo_passo_interno hvA hnA hA x hu
  rw [eliminaCanon_canon, elimina_x_par_com_resto x y R hxy hx] at h
  exact h

/-- Eliminar y do residual recupera o restante canônico. -/
theorem elimina_y_residuo (x y : Fin n) (R : CNF n) (hxy : x ≠ y)
    (hx : SemVarCNF x R) (hy : SemVarCNF y R) :
    eliminaCanon y (ouCanon (eCanon (.letra ⟨y, false⟩) (canon (dagFormula R)))
      (eCanon (.letra ⟨y, true⟩) (canon (dagFormula R)))) = canon (dagFormula R) := by
  rw [← elimina_x_par_com_resto x y R hxy hx]
  exact elimina_xy_par_com_resto x y R hxy hx hy

/-- A forma limpa após x,y é o restante canônico, quando as duas ocorrências são fornecidas. -/
theorem limpo_depois_xy {A : EstadoPendente n} (x y : Fin n) (R : CNF n)
    (hvA : ValidaID A.tabela) (hnA : A.tabela.Nodup)
    (hA : LimpoEm A hvA (canon (dagFormula (parIgualdade x y ++ R))))
    (hxy : x ≠ y) (hx : SemVarCNF x R) (hy : SemVarCNF y R)
    (huX : usaVariavel A.tabela x (Classical.choose hA) = true)
    (huY : usaVariavel (passoVariavelCanonicoInternoCompactado A hvA x).tabela y
      (Classical.choose (limpo_depois_x x y R hvA hnA hA hxy hx huX)) = true) :
    LimpoEm (passoVariavelCanonicoInternoCompactado
      (passoVariavelCanonicoInternoCompactado A hvA x)
      (passoVariavelCanonicoInternoCompactado_validaID A hvA x) y)
      (passoVariavelCanonicoInternoCompactado_validaID _ _ y) (canon (dagFormula R)) := by
  let B := passoVariavelCanonicoInternoCompactado A hvA x
  have hB := limpo_depois_x x y R hvA hnA hA hxy hx huX
  have hY := limpo_passo_interno
    (passoVariavelCanonicoInternoCompactado_validaID A hvA x)
    (passoVariavelCanonicoInternoCompactado_nodup A hvA x hnA) hB y huY
  rw [elimina_y_residuo x y R hxy hx hy] at hY
  exact hY

/-- A tabela depois de x tem no máximo 2|R|+5 nós. -/
theorem tabela_depois_x {A : EstadoPendente n} (x y : Fin n) (R : CNF n)
    (hvA : ValidaID A.tabela) (hnA : A.tabela.Nodup)
    (hA : LimpoEm A hvA (canon (dagFormula (parIgualdade x y ++ R))))
    (hxy : x ≠ y) (hx : SemVarCNF x R)
    (hu : usaVariavel A.tabela x (Classical.choose hA) = true) :
    (passoVariavelCanonicoInternoCompactado A hvA x).tabela.length ≤
      2 * tamanho (dagFormula R) + 5 := by
  rw [tamanho_passo_limpo hvA hnA hA x hu]
  calc
    (inicialDagCanonicoCompactado (eliminaCanon x
      (canon (dagFormula (parIgualdade x y ++ R))))).estado.tabela.length ≤
        tamanho (eliminaCanon x (canon (dagFormula (parIgualdade x y ++ R)))) :=
      tabela_inicial_dag_le_tamanho _
    _ = tamanho (eliminaCanon x (dagFormula (parIgualdade x y ++ R))) := by
      rw [eliminaCanon_canon]
    _ ≤ 2 * tamanho (dagFormula R) + 5 := tamanho_residuo_x x y R hxy hx

/-- Depois do par inteiro, a tabela não excede o tamanho do restante. -/
theorem tabela_depois_xy {A : EstadoPendente n} (x y : Fin n) (R : CNF n)
    (hvA : ValidaID A.tabela) (hnA : A.tabela.Nodup)
    (hA : LimpoEm A hvA (canon (dagFormula (parIgualdade x y ++ R))))
    (hxy : x ≠ y) (hx : SemVarCNF x R) (hy : SemVarCNF y R)
    (huX : usaVariavel A.tabela x (Classical.choose hA) = true)
    (huY : usaVariavel (passoVariavelCanonicoInternoCompactado A hvA x).tabela y
      (Classical.choose (limpo_depois_x x y R hvA hnA hA hxy hx huX)) = true) :
    (passoVariavelCanonicoInternoCompactado
      (passoVariavelCanonicoInternoCompactado A hvA x)
      (passoVariavelCanonicoInternoCompactado_validaID A hvA x) y).tabela.length ≤
      tamanho (dagFormula R) := by
  rw [tamanho_passo_limpo
    (passoVariavelCanonicoInternoCompactado_validaID A hvA x)
    (passoVariavelCanonicoInternoCompactado_nodup A hvA x hnA)
    (limpo_depois_x x y R hvA hnA hA hxy hx huX) y huY]
  rw [elimina_y_residuo x y R hxy hx hy]
  exact (tabela_inicial_dag_le_tamanho _).trans (tamanho_canon _)

/-- O DAG tem uma folha com a variável v. -/
def TemFolha (v : Fin n) : Dag n → Prop
  | .falso => False
  | .verdadeiro => False
  | .letra l => l.var = v
  | .e a b => TemFolha v a ∨ TemFolha v b
  | .ou a b => TemFolha v a ∨ TemFolha v b

/-- eCanon conserva uma folha do ramo esquerdo quando o direito não é falso. -/
theorem temFolha_eCanon_esq (v : Fin n) (a b : Dag n)
    (ha : TemFolha v a) (hb : b ≠ .falso) : TemFolha v (eCanon a b) := by
  cases a <;> cases b <;> simp_all [eCanon, TemFolha] <;> split <;> simp_all [TemFolha]

/-- ouCanon conserva uma folha do ramo esquerdo quando o direito não é verdadeiro. -/
theorem temFolha_ouCanon_esq (v : Fin n) (a b : Dag n)
    (ha : TemFolha v a) (hb : b ≠ .verdadeiro) : TemFolha v (ouCanon a b) := by
  cases a <;> cases b <;> simp_all [ouCanon, TemFolha] <;> split <;> simp_all [TemFolha]

/-- eCanon não produz verdadeiro quando o ramo esquerdo já não é verdadeiro. -/
theorem eCanon_ne_true_esq (a b : Dag n) (ha : a ≠ .verdadeiro) :
    eCanon a b ≠ .verdadeiro := by
  cases a <;> cases b <;> simp_all [eCanon] <;> split <;> simp_all

/-- Toda folha de um DAG representado ocorre em um ID alcançável da raiz. -/
theorem existe_folha_alc_de_forma (t : List (No n)) (v : Fin n) {r : ℕ} {d : Dag n}
    (hr : FormaDe t r d) (h : TemFolha v d) :
    ∃ (j : ℕ) (l : Literal n), Alc t r j ∧ t[j]? = some (No.letra l) ∧ l.var = v := by
  induction d generalizing r with
  | falso => simp [TemFolha] at h
  | verdadeiro => simp [TemFolha] at h
  | letra l =>
      change l.var = v at h
      exact ⟨r, l, Alc.refl _, hr, h⟩
  | e a b iha ihb =>
      obtain ⟨ia, ib, hroot, ha, hb⟩ := hr
      rcases h with h | h
      · obtain ⟨j, l, hAlc, hj, hl⟩ := iha ha h
        exact ⟨j, l, Alc.e_esq hroot hAlc, hj, hl⟩
      · obtain ⟨j, l, hAlc, hj, hl⟩ := ihb hb h
        exact ⟨j, l, Alc.e_dir hroot hAlc, hj, hl⟩
  | ou a b iha ihb =>
      obtain ⟨ia, ib, hroot, ha, hb⟩ := hr
      rcases h with h | h
      · obtain ⟨j, l, hAlc, hj, hl⟩ := iha ha h
        exact ⟨j, l, Alc.ou_esq hroot hAlc, hj, hl⟩
      · obtain ⟨j, l, hAlc, hj, hl⟩ := ihb hb h
        exact ⟨j, l, Alc.ou_dir hroot hAlc, hj, hl⟩

/-- Uma folha alcançável força o suporte da raiz a conter a variável. -/
theorem usaVariavel_de_temFolha (t : List (No n)) (hv : ValidaID t)
    (v : Fin n) {r : ℕ} {d : Dag n} (hr : FormaDe t r d) (h : TemFolha v d) :
    usaVariavel t v r = true := by
  obtain ⟨j, l, hAlc, hj, hl⟩ := existe_folha_alc_de_forma t v hr h
  exact usaVariavel_true_de_alc_folha t hv v (formaDe_limite hr) hAlc hj hl

/-- O residual tem uma folha y quando o restante canônico não é falso. -/
theorem temFolha_residual (y : Fin n) (R : CNF n) (hR : canon (dagFormula R) ≠ .falso) :
    TemFolha y (ouCanon (eCanon (.letra ⟨y, false⟩) (canon (dagFormula R)))
      (eCanon (.letra ⟨y, true⟩) (canon (dagFormula R)))) := by
  have hP : TemFolha y (eCanon (.letra ⟨y, false⟩) (canon (dagFormula R))) :=
    temFolha_eCanon_esq _ _ _ (by simp [TemFolha]) hR
  have hQ : eCanon (.letra ⟨y, true⟩) (canon (dagFormula R)) ≠ .verdadeiro :=
    eCanon_ne_true_esq _ _ (by simp)
  exact temFolha_ouCanon_esq _ _ _ hP hQ

/-- A raiz do residual usa y quando o restante canônico não é falso. -/
theorem usaVariavel_residual (t : List (No n)) (hv : ValidaID t)
    (y : Fin n) (R : CNF n) {r : ℕ}
    (hr : FormaDe t r (ouCanon (eCanon (.letra ⟨y, false⟩) (canon (dagFormula R)))
      (eCanon (.letra ⟨y, true⟩) (canon (dagFormula R)))))
    (hR : canon (dagFormula R) ≠ .falso) : usaVariavel t y r = true := by
  exact usaVariavel_de_temFolha t hv y hr (temFolha_residual y R hR)

/-- A palavra toda falsa satisfaz qualquer fórmula formada por pares x↔y. -/
theorem avalia_formulaPares_false (ps : List (Fin n × Fin n)) :
    avalia (fun _ => false) (dagFormula (formulaPares ps)) = true := by
  induction ps with
  | nil => rfl
  | cons p ps ih =>
      rcases p with ⟨x, y⟩
      simp [formulaPares, parIgualdade, dagFormula, dagClausula, avalia, Literal.vale, ih]

/-- O restante de uma família de pares não canonicaliza a falso. -/
theorem canon_formulaPares_ne_falso (ps : List (Fin n × Fin n)) :
    canon (dagFormula (formulaPares ps)) ≠ .falso := by
  have hval : avalia (fun _ => false) (canon (dagFormula (formulaPares ps))) = true := by
    rw [avalia_canon]
    exact avalia_formulaPares_false ps
  intro h
  rw [h] at hval
  simp [avalia] at hval

/-- A ocorrência de y depois de x é derivada para qualquer restante de pares. -/
theorem usaVariavel_y_depois_x {A : EstadoPendente n} (x y : Fin n)
    (ps : List (Fin n × Fin n)) (hvA : ValidaID A.tabela) (hnA : A.tabela.Nodup)
    (hA : LimpoEm A hvA (canon (dagFormula (parIgualdade x y ++ formulaPares ps))))
    (hxy : x ≠ y) (hx : SemVarCNF x (formulaPares ps))
    (huX : usaVariavel A.tabela x (Classical.choose hA) = true) :
    usaVariavel (passoVariavelCanonicoInternoCompactado A hvA x).tabela y
      (Classical.choose (limpo_depois_x x y (formulaPares ps) hvA hnA hA hxy hx huX)) = true := by
  let B := passoVariavelCanonicoInternoCompactado A hvA x
  have hB := limpo_depois_x x y (formulaPares ps) hvA hnA hA hxy hx huX
  have hf := (Classical.choose_spec hB).2.1
  exact usaVariavel_residual B.tabela
    (passoVariavelCanonicoInternoCompactado_validaID A hvA x) y (formulaPares ps) hf
    (canon_formulaPares_ne_falso ps)

/-- O par inteiro, sem huY como premissa, devolve uma forma limpa do restante canônico. -/
theorem limpo_depois_xy_pares {A : EstadoPendente n} (x y : Fin n)
    (ps : List (Fin n × Fin n)) (hvA : ValidaID A.tabela) (hnA : A.tabela.Nodup)
    (hA : LimpoEm A hvA (canon (dagFormula (parIgualdade x y ++ formulaPares ps))))
    (hxy : x ≠ y) (hx : SemVarCNF x (formulaPares ps)) (hy : SemVarCNF y (formulaPares ps))
    (huX : usaVariavel A.tabela x (Classical.choose hA) = true) :
    LimpoEm (passoVariavelCanonicoInternoCompactado
      (passoVariavelCanonicoInternoCompactado A hvA x)
      (passoVariavelCanonicoInternoCompactado_validaID A hvA x) y)
      (passoVariavelCanonicoInternoCompactado_validaID _ _ y)
      (canon (dagFormula (formulaPares ps))) := by
  exact limpo_depois_xy x y (formulaPares ps) hvA hnA hA hxy hx hy huX
    (usaVariavel_y_depois_x x y ps hvA hnA hA hxy hx huX)

/-- A cota depois do par inteiro vale sem premissa adicional sobre y. -/
theorem tabela_depois_xy_pares {A : EstadoPendente n} (x y : Fin n)
    (ps : List (Fin n × Fin n)) (hvA : ValidaID A.tabela) (hnA : A.tabela.Nodup)
    (hA : LimpoEm A hvA (canon (dagFormula (parIgualdade x y ++ formulaPares ps))))
    (hxy : x ≠ y) (hx : SemVarCNF x (formulaPares ps)) (hy : SemVarCNF y (formulaPares ps))
    (huX : usaVariavel A.tabela x (Classical.choose hA) = true) :
    (passoVariavelCanonicoInternoCompactado
      (passoVariavelCanonicoInternoCompactado A hvA x)
      (passoVariavelCanonicoInternoCompactado_validaID A hvA x) y).tabela.length ≤
      tamanho (dagFormula (formulaPares ps)) := by
  exact tabela_depois_xy x y (formulaPares ps) hvA hnA hA hxy hx hy huX
    (usaVariavel_y_depois_x x y ps hvA hnA hA hxy hx huX)

/-- A forma estrutural determina a leitura de um ID com qualquer combustível acima dele. -/
theorem avaliaID_formaDe (t : List (No n)) (hv : ValidaID t) {r : ℕ} {d : Dag n}
    (hr : FormaDe t r d) (x : Fin n → Bool) (f : ℕ) (hf : r < f) :
    avaliaID t x f r = some (avalia x d) := by
  induction d generalizing r f with
  | falso =>
      change t[r]? = some No.falso at hr
      cases f with
      | zero => omega
      | succ F => simp [avaliaID, hr, avalia]
  | verdadeiro =>
      change t[r]? = some No.verdadeiro at hr
      cases f with
      | zero => omega
      | succ F => simp [avaliaID, hr, avalia]
  | letra l =>
      change t[r]? = some (No.letra l) at hr
      cases f with
      | zero => omega
      | succ F => simp [avaliaID, hr, avalia]
  | e a b iha ihb =>
      obtain ⟨ia, ib, hroot, ha, hb⟩ := hr
      have hchildren : ia < r ∧ ib < r := hv r _ hroot
      cases f with
      | zero => omega
      | succ F =>
          simp only [avaliaID, hroot]
          rw [iha ha F (by omega), ihb hb F (by omega)]
          rfl
  | ou a b iha ihb =>
      obtain ⟨ia, ib, hroot, ha, hb⟩ := hr
      have hchildren : ia < r ∧ ib < r := hv r _ hroot
      cases f with
      | zero => omega
      | succ F =>
          simp only [avaliaID, hroot]
          rw [iha ha F (by omega), ihb hb F (by omega)]
          rfl

/-- Uma diferença de leituras ao atualizar v força a ocorrência de v. -/
theorem usaVariavel_de_diferenca (t : List (No n)) (hv : ValidaID t) (v : Fin n) (r : ℕ)
    (hr : r < t.length) (x : Fin n → Bool) (b : Bool) (f : ℕ) (hf : r < f)
    (hdiff : avaliaID t x f r ≠ avaliaID t (Function.update x v b) f r) :
    usaVariavel t v r = true := by
  by_cases hu : usaVariavel t v r = true
  · exact hu
  · have hu0 : usaVariavel t v r = false := by simpa using hu
    have hinv := avaliaID_usaVariavel_false t hv v r hr hu0 x b f hf
    exact (hdiff hinv.symm).elim

/-- A avaliação de uma concatenação de CNFs é a conjunção das avaliações. -/
theorem avalia_dagFormula_append (a b : CNF n) (x : Fin n → Bool) :
    avalia x (dagFormula (a ++ b)) = (avalia x (dagFormula a) && avalia x (dagFormula b)) := by
  induction a with
  | nil => simp [dagFormula, avalia]
  | cons c a ih => simp [dagFormula, avalia, ih, Bool.and_assoc]

/-- A raiz de uma forma limpa com o par x↔y à frente usa x. -/
theorem usaVariavel_x_na_raiz {A : EstadoPendente n} (x y : Fin n)
    (ps : List (Fin n × Fin n)) (hvA : ValidaID A.tabela)
    (hA : LimpoEm A hvA (canon (dagFormula (parIgualdade x y ++ formulaPares ps))))
    (hxy : x ≠ y) : usaVariavel A.tabela x (Classical.choose hA) = true := by
  let r := Classical.choose hA
  have hfA : FormaDe A.tabela r (canon (dagFormula (parIgualdade x y ++ formulaPares ps))) :=
    (Classical.choose_spec hA).2.1
  have hRA : A.raizes = [r] := (Classical.choose_spec hA).1
  have hr : r < A.tabela.length := A.hb r (by
    rw [hRA]
    exact List.mem_singleton_self r)
  let x0 : Fin n → Bool := fun _ => false
  have h0 := avaliaID_formaDe A.tabela hvA hfA x0 (r + 1) (Nat.lt_succ_self r)
  have h1 := avaliaID_formaDe A.tabela hvA hfA (Function.update x0 x true) (r + 1)
    (Nat.lt_succ_self r)
  apply usaVariavel_de_diferenca A.tabela hvA x r hr x0 true (r + 1) (Nat.lt_succ_self r)
  rw [h0, h1]
  have hSat : avalia x0 (dagFormula (parIgualdade x y ++ formulaPares ps)) = true := by
    simpa [formulaPares, x0] using avalia_formulaPares_false ((x, y) :: ps)
  have hpair : avalia (Function.update x0 x true) (dagFormula (parIgualdade x y)) = false := by
    have hxx : Function.update x0 x true x = true := by
      simp [x0]
    have hyy : Function.update x0 x true y = false := by
      simp [x0, Ne.symm hxy]
    simp [parIgualdade, dagFormula, dagClausula, avalia, Literal.vale, hxx, hyy]
  have hNot : avalia (Function.update x0 x true)
      (dagFormula (parIgualdade x y ++ formulaPares ps)) = false := by
    rw [avalia_dagFormula_append, hpair]
    rfl
  rw [avalia_canon, avalia_canon, hSat, hNot]
  simp

/-- A concatenação de CNFs soma seus pesos. -/
theorem pesoCNF_append_local (a b : CNF n) :
    pesoCNF (a ++ b) = pesoCNF a + pesoCNF b := by
  induction a with
  | nil => simp [pesoCNF]
  | cons c a ih =>
      simp only [List.cons_append, pesoCNF, List.map_cons, List.sum_cons]
      simp only [pesoCNF] at ih
      omega

/-- A fórmula de ps pares tem 2·|ps| cláusulas. -/
theorem formulaPares_length (ps : List (Fin n × Fin n)) :
    (formulaPares ps).length = 2 * ps.length := by
  induction ps with
  | nil => rfl
  | cons p ps ih =>
      simp only [formulaPares, List.length_append, ih, List.length_cons]
      have hp : (parIgualdade p.1 p.2).length = 2 := rfl
      rw [hp]
      omega

/-- Cada par contribui com quatro literais. -/
theorem formulaPares_peso (ps : List (Fin n × Fin n)) :
    pesoCNF (formulaPares ps) = 4 * ps.length := by
  induction ps with
  | nil => rfl
  | cons p ps ih =>
      simp only [formulaPares]
      rw [pesoCNF_append_local, ih]
      have hp : pesoCNF (parIgualdade p.1 p.2) = 4 := rfl
      rw [hp]
      simp only [List.length_cons]
      omega

/-- O DAG de ps pares tem exatamente 12·|ps|+1 construtores. -/
theorem tamanho_dagFormula_formulaPares (ps : List (Fin n × Fin n)) :
    tamanho (dagFormula (formulaPares ps)) = 12 * ps.length + 1 := by
  rw [TGLExt.CotaInicialLimpa.tamanho_dagFormula, formulaPares_length, formulaPares_peso]
  omega

/-- Toda forma limpa canônica é transportada para a cota da inicialização. -/
theorem tabela_limpo_canon_le_tamanho {A : EstadoPendente n} (d : Dag n)
    (hvA : ValidaID A.tabela) (hnA : A.tabela.Nodup) (hA : LimpoEm A hvA (canon d)) :
    A.tabela.length ≤ tamanho d := by
  have e := isomorfismo_de_limpos hvA (inicialDagCanonicoCompactado d).valida hnA
    (inicialDagCanonicoCompactado_nodup d) hA (limpo_inicialDagCanonicoCompactado d)
  calc
    A.tabela.length = (inicialDagCanonicoCompactado d).estado.tabela.length :=
      TGLExt.FormaIsomorfa.tamanho_de_isomorfismo e
    _ ≤ tamanho d := tabela_inicial_dag_le_tamanho d

/-- Envelope linear para qualquer prefixo da ordem intercalada, em qualquer estado limpo. -/
theorem cota_take_ordemPares_aux (m : ℕ) (ps : List (Fin n × Fin n)) (S : EstadoValido n)
    (hnS : S.estado.tabela.Nodup)
    (hS : LimpoEm S.estado S.valida (canon (dagFormula (formulaPares ps))))
    (hp : ParesValidos ps)
    (hbase : S.estado.tabela.length ≤ tamanho (dagFormula (formulaPares ps))) :
    (iteraSuporteCompactadoInterno ((ordemPares ps).take m) S).estado.tabela.length ≤
      24 * ps.length + 5 := by
  induction ps generalizing m S with
  | nil =>
      simp only [ordemPares, List.take_nil, iteraSuporteCompactadoInterno]
      have ht := tamanho_dagFormula_formulaPares ([] : List (Fin n × Fin n))
      simp only [List.length_nil, Nat.mul_zero, Nat.zero_add] at ht
      omega
  | cons p ps ih =>
      rcases p with ⟨x, y⟩
      have hxy : x ≠ y := hp.1 (x, y) (by simp)
      have hpair : ∀ q ∈ ps, x ≠ q.1 ∧ x ≠ q.2 ∧ y ≠ q.1 ∧ y ≠ q.2 :=
        (List.pairwise_cons.mp hp.2).1
      have hR := semVar_formulaPares_head (x, y) ps hpair
      have hpTail : ParesValidos ps :=
        ⟨fun r hr => hp.1 r (by simp [hr]), (List.pairwise_cons.mp hp.2).2⟩
      have huX : usaVariavel S.estado.tabela x (Classical.choose hS) = true :=
        usaVariavel_x_na_raiz x y ps S.valida hS hxy
      cases m with
      | zero =>
          simp only [List.take_zero, iteraSuporteCompactadoInterno]
          have ht := tamanho_dagFormula_formulaPares ((x, y) :: ps)
          simp only [List.length_cons] at ht ⊢
          omega
      | succ m =>
          cases m with
          | zero =>
              change (passoVariavelCanonicoInternoCompactado S.estado S.valida x).tabela.length ≤
                24 * ((x, y) :: ps).length + 5
              have hc := tabela_depois_x x y (formulaPares ps) S.valida hnS hS hxy hR.1 huX
              have ht := tamanho_dagFormula_formulaPares ps
              simp only [List.length_cons]
              omega
          | succ m =>
              change (iteraSuporteCompactadoInterno ((ordemPares ps).take m)
                (passoValidoCompactadoInterno (passoValidoCompactadoInterno S x) y)).estado.tabela.length ≤
                  24 * ((x, y) :: ps).length + 5
              have hnX : (passoValidoCompactadoInterno S x).estado.tabela.Nodup :=
                passoVariavelCanonicoInternoCompactado_nodup S.estado S.valida x hnS
              have hnXY : (passoValidoCompactadoInterno
                  (passoValidoCompactadoInterno S x) y).estado.tabela.Nodup :=
                passoVariavelCanonicoInternoCompactado_nodup
                  (passoValidoCompactadoInterno S x).estado
                  (passoValidoCompactadoInterno S x).valida y hnX
              have hXY : LimpoEm
                  (passoValidoCompactadoInterno (passoValidoCompactadoInterno S x) y).estado
                  (passoValidoCompactadoInterno (passoValidoCompactadoInterno S x) y).valida
                  (canon (dagFormula (formulaPares ps))) :=
                limpo_depois_xy_pares x y ps S.valida hnS hS hxy hR.1 hR.2 huX
              have hcXY : (passoValidoCompactadoInterno
                  (passoValidoCompactadoInterno S x) y).estado.tabela.length ≤
                    tamanho (dagFormula (formulaPares ps)) :=
                tabela_depois_xy_pares x y ps S.valida hnS hS hxy hR.1 hR.2 huX
              have hrec := ih m (passoValidoCompactadoInterno (passoValidoCompactadoInterno S x) y)
                hnXY hXY hpTail hcXY
              simp only [List.length_cons]
              omega

/-- A hipótese numérica da recorrência decorre da forma limpa e de Nodup. -/
theorem cota_take_ordemPares (m : ℕ) (ps : List (Fin n × Fin n)) (S : EstadoValido n)
    (hnS : S.estado.tabela.Nodup)
    (hS : LimpoEm S.estado S.valida (canon (dagFormula (formulaPares ps))))
    (hp : ParesValidos ps) :
    (iteraSuporteCompactadoInterno ((ordemPares ps).take m) S).estado.tabela.length ≤
      24 * ps.length + 5 :=
  cota_take_ordemPares_aux m ps S hnS hS hp
    (tabela_limpo_canon_le_tamanho _ S.valida hnS hS)

/-- A ordem intercalada inteira mantém uma tabela linear no número de pares. -/
theorem cota_ordemPares (ps : List (Fin n × Fin n)) (S : EstadoValido n)
    (hnS : S.estado.tabela.Nodup)
    (hS : LimpoEm S.estado S.valida (canon (dagFormula (formulaPares ps))))
    (hp : ParesValidos ps) :
    (iteraSuporteCompactadoInterno (ordemPares ps) S).estado.tabela.length ≤
      24 * ps.length + 5 := by
  have h := cota_take_ordemPares (ordemPares ps).length ps S hnS hS hp
  simpa using h

/-- A cota linear vale desde a inicialização canônica compactada. -/
theorem cota_ordemPares_inicial (ps : List (Fin n × Fin n)) (hp : ParesValidos ps) :
    (iteraSuporteCompactadoInterno (ordemPares ps)
      (inicialDagCanonicoCompactado (dagFormula (formulaPares ps)))).estado.tabela.length ≤
        24 * ps.length + 5 :=
  cota_ordemPares ps (inicialDagCanonicoCompactado (dagFormula (formulaPares ps)))
    (inicialDagCanonicoCompactado_nodup _) (limpo_inicialDagCanonicoCompactado _) hp

/-- Especialização às igualdades indexadas: no máximo 24k+5 nós. -/
theorem cota_ordem_intercalada_igualdadesEm {k n : ℕ} (X Y : Fin k → Fin n)
    (hX : Function.Injective X) (hY : Function.Injective Y)
    (hXY : ∀ i i', X i ≠ Y i') :
    (iteraSuporteCompactadoInterno ((List.finRange k).flatMap fun i => [X i, Y i])
      (inicialDagCanonicoCompactado
        (dagFormula (TGLExt.CotaInicialLimpa.igualdadesEm X Y)))).estado.tabela.length ≤
          24 * k + 5 := by
  have h := cota_ordemPares_inicial (paresDe X Y) (paresValidos_paresDe X Y hX hY hXY)
  rw [formulaPares_paresDe X Y, ordemPares_paresDe X Y] at h
  have hlen : (paresDe X Y).length = k := by simp [paresDe]
  rw [hlen] at h
  exact h

/-- Todos os prefixos da família indexada têm a mesma cota linear uniforme. -/
theorem cota_take_ordem_intercalada_igualdadesEm {k n : ℕ} (m : ℕ) (X Y : Fin k → Fin n)
    (hX : Function.Injective X) (hY : Function.Injective Y)
    (hXY : ∀ i i', X i ≠ Y i') :
    (iteraSuporteCompactadoInterno
      (((List.finRange k).flatMap fun i => [X i, Y i]).take m)
      (inicialDagCanonicoCompactado
        (dagFormula (TGLExt.CotaInicialLimpa.igualdadesEm X Y)))).estado.tabela.length ≤
          24 * k + 5 := by
  have h := cota_take_ordemPares m (paresDe X Y)
    (inicialDagCanonicoCompactado (dagFormula (formulaPares (paresDe X Y))))
    (inicialDagCanonicoCompactado_nodup _) (limpo_inicialDagCanonicoCompactado _)
    (paresValidos_paresDe X Y hX hY hXY)
  rw [formulaPares_paresDe X Y, ordemPares_paresDe X Y] at h
  have hlen : (paresDe X Y).length = k := by simp [paresDe]
  rw [hlen] at h
  exact h



end TGLExt.CotaOrdemIntercalada
