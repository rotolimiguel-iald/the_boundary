<!-- LEITURA · gerado por tools/custodia_g1/leitura_ia.py; não editar · selo v421 -->
# The statements of the kernel · os enunciados do kernel — part 197 of 224 · parte 197 de 224

Every declaration of every module: its docstring and its STATEMENT, with the proof elided (`:= …`). The kernel proves; here you read what it proves. Textual reading of the .lean sources (the audited list is the proof manifest). · Cada declaração com a docstring e o enunciado; a prova elidida.

- previous · anterior: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_196.md · next · seguinte: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_198.md · the guide · o guia: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/LEIA_PRIMEIRO.md

---

### `TGLExt.AsIgualdadesNaTabelaDoDecisor` · v421 · 40 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/AsIgualdadesNaTabelaDoDecisor.lean)

> # As igualdades xᵢ ↔ yᵢ guardam 2ᵏ nomes na tabela por IDs do decisor canônico
>
> Parede sobre o decisor canônico e compactado (`TGLExt.ODAGDaEliminacao`):
> `iteraSuporteCompactado` a partir de `inicialSuporteCanonico`, o estado cuja cota polinomial é a
> condição `CotaPolinomialDosEstadosCompactadoCanonico`. `AsIgualdadesNaEliminacaoCanonica`
> contou 2ᵏ nomes no DAG por termos; aqui a contagem é feita na tabela por IDs do próprio decisor,
> com junção por suporte, restrição memoizada, disjunção canônica (`internoOU`) e compactação
> ordenada depois de cada letra.
>
> A fórmula tem k letras x e k letras y, em quaisquer posições distintas de `Fin n`
> (`X`, `Y` injetivas, imagens disjuntas), e 2k cláusulas de largura 2: (¬xᵢ ∨ yᵢ) e (xᵢ ∨ ¬yᵢ).
> É 2-SAT e satisfazível. A lista eliminada é x₀, x₁, …, xₖ₋₁.
>
> O argumento é semântico e só usa a forma do OU canônico: depois de eliminar x₀ … xⱼ₋₁, para cada
> palavra σ dessas letras há na tabela, alcançável da raiz, um ID que denota o resíduo
> (yᵢ = σᵢ para i < j) ∧ (xᵢ ↔ yᵢ para i ≥ j). A restrição leva cada nó ao seu restrito
> (`restringeAte_estrutura`); as duas faces da eliminação não são constantes e diferem, logo
> `internoOU` cria o nó `OU` com as duas como filhos; a compactação guarda tudo o que a raiz
> alcança. Resíduos de palavras diferentes denotam funções diferentes, logo IDs diferentes.
>
> * `restringeAte_estrutura`: o nó destino de cada posição é o nó restringido com os destinos
>   dos filhos.
> * `alc_mapa`: alcance pelos filhos passa por todo mapa que respeita E e OU.
> * `compacta_preserva`: a compactação ordenada guarda alcance e leitura de todo ID que uma raiz
>   alcança.
> * `inv_passo`: um passo do decisor leva o invariante de j letras a j + 1.
> * ★ `a_tabela_do_decisor_canonico_guarda_dois_a_k_nomes`:
>   `2 ^ k ≤ (iteraSuporteCompactado ((List.finRange k).map X)
>     (inicialSuporteCanonico (igualdadesEm X Y))).estado.tabela.length`.
>
> Leitura: a condição pede tabela polinomial no tamanho da fórmula para TODA lista de
> letras. Na família das igualdades, com a lista das x, a tabela do decisor tem pelo menos 2ᵏ
> entradas, com 2k cláusulas de largura 2. Não é cota inferior para SAT nem para o decisor numa
> ordem escolhida: a ordem x₀, y₀, x₁, y₁, … resolve as igualdades. É parede da condição como está
> escrita (toda lista). `AFronteira` segue aberta.

**inductive** `TGLExt.AsIgualdadesNaTabelaDoDecisor.Alc`

> `Alc t i j`: o ID `j` é alcançado a partir de `i` descendo pelos filhos de nós E e OU.

```lean
inductive Alc (t : List (No n)) : ℕ → ℕ → Prop
  | refl (i : ℕ) : Alc t i i
  | e_esq {i a b j : ℕ} : t[i]? = some (No.e a b) → Alc t a j → Alc t i j
  | e_dir {i a b j : ℕ} : t[i]? = some (No.e a b) → Alc t b j → Alc t i j
  | ou_esq {i a b j : ℕ} : t[i]? = some (No.ou a b) → Alc t a j → Alc t i j
  | ou_dir {i a b j : ℕ} : t[i]? = some (No.ou a b) → Alc t b j → Alc t i j
```

**theorem** `TGLExt.AsIgualdadesNaTabelaDoDecisor.lt_de_getElem?` (proof elided · prova elidida)

```lean
theorem lt_de_getElem? {t : List (No n)} {i : ℕ} {no : No n} (h : t[i]? = some no) :
    i < t.length := …
```

**theorem** `TGLExt.AsIgualdadesNaTabelaDoDecisor.alc_extensao` (proof elided · prova elidida)

> Uma extensão guarda todo alcance.

```lean
theorem alc_extensao {t u : List (No n)} (he : Extensao t u) {i j : ℕ} (h : Alc t i j) :
    Alc u i j := …
```

**theorem** `TGLExt.AsIgualdadesNaTabelaDoDecisor.alc_mapa` (proof elided · prova elidida)

> Todo mapa que respeita E e OU num conjunto fechado leva alcance em alcance.

```lean
theorem alc_mapa {t u : List (No n)} (ρ : ℕ → ℕ) (S : ℕ → Prop)
    (hE : ∀ i a b, S i → t[i]? = some (No.e a b) →
      S a ∧ S b ∧ u[ρ i]? = some (No.e (ρ a) (ρ b)))
    (hO : ∀ i a b, S i → t[i]? = some (No.ou a b) →
      S a ∧ S b ∧ u[ρ i]? = some (No.ou (ρ a) (ρ b)))
    {i j : ℕ} (h : Alc t i j) : S i → Alc u (ρ i) (ρ j) ∧ S j := …
```

**theorem** `TGLExt.AsIgualdadesNaTabelaDoDecisor.noRestritoCom_estavel` (proof elided · prova elidida)

```lean
theorem noRestritoCom_estavel (v : Fin n) (b : Bool) (m1 m2 : List ℕ) (no : No n) (k : ℕ)
    (hno : filhosID no k) (hk : k ≤ m1.length) :
    noRestritoCom v b (m1 ++ m2) no = noRestritoCom v b m1 no := …
```

**theorem** `TGLExt.AsIgualdadesNaTabelaDoDecisor.restringeAte_estrutura` (proof elided · prova elidida)

> O destino de cada posição processada é o nó restringido com os destinos dos filhos.

```lean
theorem restringeAte_estrutura (t : List (No n)) (hv : ValidaID t) (v : Fin n) (b : Bool)
    (base : List (No n)) (hb : ValidaID base) :
    ∀ m : ℕ, m ≤ t.length → ∀ k, k < m →
      (restringeAte t v b base m).tabela[(restringeAte t v b base m).mapa[k]?.getD 0]? =
        some (noRestritoCom v b (restringeAte t v b base m).mapa (t[k]?.getD No.falso)) := …
```

**theorem** `TGLExt.AsIgualdadesNaTabelaDoDecisor.restringe_e` (proof elided · prova elidida)

> A restrição completa leva cada nó E ao nó E dos destinos dos filhos.

```lean
theorem restringe_e (t : List (No n)) (hv : ValidaID t) (v : Fin n) (b : Bool)
    (base : List (No n)) (hb : ValidaID base) {k p q : ℕ} (hk : t[k]? = some (No.e p q)) :
    (restringeAte t v b base t.length).tabela[(restringeAte t v b base t.length).mapa[k]?.getD 0]? =
      some (No.e ((restringeAte t v b base t.length).mapa[p]?.getD 0)
        ((restringeAte t v b base t.length).mapa[q]?.getD 0)) := …
```

**theorem** `TGLExt.AsIgualdadesNaTabelaDoDecisor.restringe_ou` (proof elided · prova elidida)

> A restrição completa leva cada nó OU ao nó OU dos destinos dos filhos.

```lean
theorem restringe_ou (t : List (No n)) (hv : ValidaID t) (v : Fin n) (b : Bool)
    (base : List (No n)) (hb : ValidaID base) {k p q : ℕ} (hk : t[k]? = some (No.ou p q)) :
    (restringeAte t v b base t.length).tabela[(restringeAte t v b base t.length).mapa[k]?.getD 0]? =
      some (No.ou ((restringeAte t v b base t.length).mapa[p]?.getD 0)
        ((restringeAte t v b base t.length).mapa[q]?.getD 0)) := …
```

**theorem** `TGLExt.AsIgualdadesNaTabelaDoDecisor.alc_restringe` (proof elided · prova elidida)

> A restrição completa leva alcance em alcance.

```lean
theorem alc_restringe (t : List (No n)) (hv : ValidaID t) (v : Fin n) (b : Bool)
    (base : List (No n)) (hb : ValidaID base) {i j : ℕ} (h : Alc t i j) :
    Alc (restringeAte t v b base t.length).tabela
      ((restringeAte t v b base t.length).mapa[i]?.getD 0)
      ((restringeAte t v b base t.length).mapa[j]?.getD 0) := …
```

**def** `TGLExt.AsIgualdadesNaTabelaDoDecisor.Denota`

> `Denota T i g`: com todo combustível suficiente, o ID `i` lê `g`.

```lean
def Denota (T : List (No n)) (i : ℕ) (g : (Fin n → Bool) → Bool) : Prop :=
  ∀ x f, i < f → avaliaID T x f i = some (g x)
```

**theorem** `TGLExt.AsIgualdadesNaTabelaDoDecisor.denota_unica` (proof elided · prova elidida)

```lean
theorem denota_unica {T : List (No n)} {i : ℕ} {g g' : (Fin n → Bool) → Bool}
    (hd : Denota T i g) (hd' : Denota T i g') : g = g' := …
```

**theorem** `TGLExt.AsIgualdadesNaTabelaDoDecisor.denota_falso` (proof elided · prova elidida)

```lean
theorem denota_falso {T : List (No n)} {i : ℕ} {g : (Fin n → Bool) → Bool}
    (hd : Denota T i g) (h : T[i]? = some No.falso) (x : Fin n → Bool) : g x = false := …
```

**theorem** `TGLExt.AsIgualdadesNaTabelaDoDecisor.denota_verdadeiro` (proof elided · prova elidida)

```lean
theorem denota_verdadeiro {T : List (No n)} {i : ℕ} {g : (Fin n → Bool) → Bool}
    (hd : Denota T i g) (h : T[i]? = some No.verdadeiro) (x : Fin n → Bool) : g x = true := …
```

**theorem** `TGLExt.AsIgualdadesNaTabelaDoDecisor.denota_extensao` (proof elided · prova elidida)

```lean
theorem denota_extensao {t u : List (No n)} (he : Extensao t u) (hv : ValidaID t) {i : ℕ}
    (hi : i < t.length) {g : (Fin n → Bool) → Bool} (hd : Denota t i g) : Denota u i g := …
```

**theorem** `TGLExt.AsIgualdadesNaTabelaDoDecisor.denota_restringe` (proof elided · prova elidida)

> A restrição completa lê o restrito.

```lean
theorem denota_restringe (t : List (No n)) (hv : ValidaID t) (v : Fin n) (c : Bool)
    (base : List (No n)) (hb : ValidaID base) {i : ℕ} (hi : i < t.length)
    {g : (Fin n → Bool) → Bool} (hd : Denota t i g) :
    Denota (restringeAte t v c base t.length).tabela
      ((restringeAte t v c base t.length).mapa[i]?.getD 0)
      (fun x => g (Function.update x v c)) := …
```

**def** `TGLExt.AsIgualdadesNaTabelaDoDecisor.rho`

> O novo ID de um ID vivo na compactação ordenada.

```lean
def rho (P : EstadoPendente n) (hvP : ValidaID P.tabela) (i : ℕ) : ℕ :=
  indiceNat i (ordenaVivos (coletaDasRaizes P.tabela hvP P.raizes P.hb) P.tabela)
```

**theorem** `TGLExt.AsIgualdadesNaTabelaDoDecisor.compacta_raizes` (proof elided · prova elidida)

```lean
theorem compacta_raizes (P : EstadoPendente n) (hvP : ValidaID P.tabela) :
    (compactaPendenteOrdenado P hvP).raizes = P.raizes.map (rho P hvP) := …
```

**theorem** `TGLExt.AsIgualdadesNaTabelaDoDecisor.compacta_preserva` (proof elided · prova elidida)

```lean
theorem compacta_preserva (P : EstadoPendente n) (hvP : ValidaID P.tabela) {root : ℕ}
    (hroot : root ∈ P.raizes) {i : ℕ} (hAlc : Alc P.tabela root i)
    {g : (Fin n → Bool) → Bool} (hD : Denota P.tabela i g) :
    rho P hvP i < (compactaPendenteOrdenado P hvP).tabela.length ∧
      Alc (compactaPendenteOrdenado P hvP).tabela (rho P hvP root) (rho P hvP i) ∧
      Denota (compactaPendenteOrdenado P hvP).tabela (rho P hvP i) g := …
```

**def** `TGLExt.AsIgualdadesNaTabelaDoDecisor.igualdadesEm`

> As 2k cláusulas (¬xᵢ ∨ yᵢ) e (xᵢ ∨ ¬yᵢ), com xᵢ = `X i` e yᵢ = `Y i`.

```lean
def igualdadesEm (X Y : Fin k → Fin n) : CNF n :=
  (List.finRange k).flatMap fun i =>
    [[(⟨X i, false⟩ : Literal n), ⟨Y i, true⟩], [(⟨X i, true⟩ : Literal n), ⟨Y i, false⟩]]
```

**theorem** `TGLExt.AsIgualdadesNaTabelaDoDecisor.avalia_igualdadesEm` (proof elided · prova elidida)

```lean
theorem avalia_igualdadesEm (X Y : Fin k → Fin n) (z : Fin n → Bool) :
    avalia z (dagFormula (igualdadesEm X Y)) = true ↔ ∀ i, z (X i) = z (Y i) := …
```

**def** `TGLExt.AsIgualdadesNaTabelaDoDecisor.G`

> A leitura depois de eliminar x₀ … xⱼ₋₁: as igualdades restantes.

```lean
def G (X Y : Fin k → Fin n) (j : ℕ) (x : Fin n → Bool) : Bool :=
  decide (∀ i : Fin k, j ≤ i.val → x (X i) = x (Y i))
```

**def** `TGLExt.AsIgualdadesNaTabelaDoDecisor.H`

> O resíduo da palavra σ: yᵢ = σᵢ para i < j e as igualdades restantes.

```lean
def H (X Y : Fin k → Fin n) (j : ℕ) (σ : Fin k → Bool) (x : Fin n → Bool) : Bool :=
  decide ((∀ i : Fin k, i.val < j → x (Y i) = σ i) ∧ (∀ i : Fin k, j ≤ i.val → x (X i) = x (Y i)))
```

**theorem** `TGLExt.AsIgualdadesNaTabelaDoDecisor.G_zero` (proof elided · prova elidida)

```lean
theorem G_zero (z : Fin n → Bool) : avalia z (dagFormula (igualdadesEm X Y)) = G X Y 0 z := …
```

**theorem** `TGLExt.AsIgualdadesNaTabelaDoDecisor.H_zero` (proof elided · prova elidida)

```lean
theorem H_zero (σ : Fin k → Bool) : H X Y 0 σ = G X Y 0 := …
```

**theorem** `TGLExt.AsIgualdadesNaTabelaDoDecisor.update_X` (proof elided · prova elidida)

```lean
theorem update_X (hX : Function.Injective X) (j : ℕ) (hj : j < k) (c : Bool)
    (x : Fin n → Bool) (i : Fin k) :
    Function.update x (X ⟨j, hj⟩) c (X i) = if i.val = j then c else x (X i) := …
```

**theorem** `TGLExt.AsIgualdadesNaTabelaDoDecisor.update_Y` (proof elided · prova elidida)

```lean
theorem update_Y (hXY : ∀ i i', X i ≠ Y i') (j : ℕ) (hj : j < k) (c : Bool)
    (x : Fin n → Bool) (i : Fin k) :
    Function.update x (X ⟨j, hj⟩) c (Y i) = x (Y i) := …
```

**theorem** `TGLExt.AsIgualdadesNaTabelaDoDecisor.G_face` (proof elided · prova elidida)

> A face c da eliminação de xⱼ.

```lean
theorem G_face (hX : Function.Injective X) (hXY : ∀ i i', X i ≠ Y i') (j : ℕ) (hj : j < k)
    (c : Bool) (x : Fin n → Bool) :
    G X Y j (Function.update x (X ⟨j, hj⟩) c) =
      decide (c = x (Y ⟨j, hj⟩) ∧ ∀ i : Fin k, j + 1 ≤ i.val → x (X i) = x (Y i)) := …
```

**theorem** `TGLExt.AsIgualdadesNaTabelaDoDecisor.G_passo` (proof elided · prova elidida)

```lean
theorem G_passo (hX : Function.Injective X) (hXY : ∀ i i', X i ≠ Y i') (j : ℕ) (hj : j < k)
    (x : Fin n → Bool) :
    (G X Y j (Function.update x (X ⟨j, hj⟩) false) ||
      G X Y j (Function.update x (X ⟨j, hj⟩) true)) = G X Y (j + 1) x := …
```

**theorem** `TGLExt.AsIgualdadesNaTabelaDoDecisor.H_passo` (proof elided · prova elidida)

```lean
theorem H_passo (hX : Function.Injective X) (hXY : ∀ i i', X i ≠ Y i') (j : ℕ) (hj : j < k)
    (σ : Fin k → Bool) (x : Fin n → Bool) :
    H X Y j σ (Function.update x (X ⟨j, hj⟩) (σ ⟨j, hj⟩)) = H X Y (j + 1) σ x := …
```

**theorem** `TGLExt.AsIgualdadesNaTabelaDoDecisor.H_tudo` (proof elided · prova elidida)

> Com todas as letras x eliminadas, o resíduo é a palavra σ nas y.

```lean
theorem H_tudo (σ : Fin k → Bool) (x : Fin n → Bool) :
    H X Y k σ x = decide (∀ i : Fin k, x (Y i) = σ i) := …
```

**theorem** `TGLExt.AsIgualdadesNaTabelaDoDecisor.H_injetiva` (proof elided · prova elidida)

```lean
theorem H_injetiva (hY : Function.Injective Y) {σ σ' : Fin k → Bool}
    (h : H X Y k σ = H X Y k σ') : σ = σ' := …
```

**theorem** `TGLExt.AsIgualdadesNaTabelaDoDecisor.G_tudo_falso` (proof elided · prova elidida)

> Valores de G nas palavras constantes, usados para ver que as faces não são constantes.

```lean
theorem G_tudo_falso (j : ℕ) : G X Y j (fun _ => false) = true := …
```

**def** `TGLExt.AsIgualdadesNaTabelaDoDecisor.elimSem`

> Eliminação canônica sem o argumento de prova (mesma definição).

```lean
def elimSem (t : List (No n)) (v : Fin n) (i : ℕ) : List (No n) × ℕ :=
  internoOU ((restringeAte t v false t t.length).mapa[i]?.getD 0)
    ((restringeAte t v true (restringeAte t v false t t.length).tabela t.length).mapa[i]?.getD 0)
    (restringeAte t v true (restringeAte t v false t t.length).tabela t.length).tabela
```

**theorem** `TGLExt.AsIgualdadesNaTabelaDoDecisor.passo_tabela` (proof elided · prova elidida)

```lean
theorem passo_tabela (t : List (No n)) (rs : List ℕ) (hb : ∀ i ∈ rs, i < t.length)
    (hv : ValidaID t) (v : Fin n) :
    (passoVariavelCanonico ⟨t, rs, hb⟩ hv v).tabela =
      (elimSem (juntaIDsCanonica t (dentroComSuporte (suporteTabela t v) rs)).1 v
        (juntaIDsCanonica t (dentroComSuporte (suporteTabela t v) rs)).2).1 := …
```

**theorem** `TGLExt.AsIgualdadesNaTabelaDoDecisor.passo_raizes` (proof elided · prova elidida)

```lean
theorem passo_raizes (t : List (No n)) (rs : List ℕ) (hb : ∀ i ∈ rs, i < t.length)
    (hv : ValidaID t) (v : Fin n) :
    (passoVariavelCanonico ⟨t, rs, hb⟩ hv v).raizes =
      foraComSuporte (suporteTabela t v) rs ++
        [(elimSem (juntaIDsCanonica t (dentroComSuporte (suporteTabela t v) rs)).1 v
          (juntaIDsCanonica t (dentroComSuporte (suporteTabela t v) rs)).2).2] := …
```

**def** `TGLExt.AsIgualdadesNaTabelaDoDecisor.Inv`

> Depois de j letras: uma só raiz, que lê as igualdades restantes, e para cada palavra das j
> letras um ID alcançável da raiz que lê o seu resíduo.

```lean
def Inv (X Y : Fin k → Fin n) (j : ℕ) (s : EstadoValido n) : Prop :=
  ∃ r, s.estado.raizes = [r] ∧ r < s.estado.tabela.length ∧
    Denota s.estado.tabela r (G X Y j) ∧
    ∀ σ : Fin k → Bool, ∃ i, i < s.estado.tabela.length ∧ Alc s.estado.tabela r i ∧
      Denota s.estado.tabela i (H X Y j σ)
```

**theorem** `TGLExt.AsIgualdadesNaTabelaDoDecisor.inv_inicial` (proof elided · prova elidida)

```lean
theorem inv_inicial (X Y : Fin k → Fin n) :
    Inv X Y 0 (inicialSuporteCanonico (igualdadesEm X Y)) := …
```

**theorem** `TGLExt.AsIgualdadesNaTabelaDoDecisor.inv_passo` (proof elided · prova elidida)

```lean
theorem inv_passo {X Y : Fin k → Fin n} (hX : Function.Injective X)
    (hXY : ∀ i i', X i ≠ Y i') (j : ℕ) (hj : j < k) (s : EstadoValido n)
    (hI : Inv X Y j s) : Inv X Y (j + 1) (passoValidoCompactado s (X ⟨j, hj⟩)) := …
```

**theorem** `TGLExt.AsIgualdadesNaTabelaDoDecisor.inv_itera` (proof elided · prova elidida)

> A iteração leva o invariante de j letras a k letras.

```lean
theorem inv_itera {X Y : Fin k → Fin n} (hX : Function.Injective X)
    (hXY : ∀ i i', X i ≠ Y i') :
    ∀ (m j : ℕ) (s : EstadoValido n), j + m = k → Inv X Y j s →
      Inv X Y k (iteraSuporteCompactado (((List.finRange k).drop j).map X) s)
  | 0, j, s, h, hI => by
      have hjk : j = k := …
```

**theorem** `TGLExt.AsIgualdadesNaTabelaDoDecisor.a_tabela_do_decisor_canonico_guarda_dois_a_k_nomes` (proof elided · prova elidida)

> ★ Nas igualdades xᵢ ↔ yᵢ, o decisor canônico e compactado, eliminando x₀, …, xₖ₋₁,
> termina com pelo menos 2ᵏ nomes na tabela.

```lean
theorem a_tabela_do_decisor_canonico_guarda_dois_a_k_nomes (X Y : Fin k → Fin n)
    (hX : Function.Injective X) (hY : Function.Injective Y) (hXY : ∀ i i', X i ≠ Y i') :
    2 ^ k ≤ (iteraSuporteCompactado ((List.finRange k).map X)
      (inicialSuporteCanonico (igualdadesEm X Y))).estado.tabela.length := …
```

### `TGLExt.CaudaDaFormula` · v421 · 21 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/CaudaDaFormula.lean)

> # A cauda da fórmula na fita
>
> `corta` leva a fita `codificaSoFormula f` a `codificaSoFormula f.tail` (`corta_codificaSoFormula`):
> uma palavra iniciada por `fimF` é copiada; nas outras, descarta-se até o primeiro `fimC`,
> inclusive, e copia-se o sufixo. A máquina direta devolve a palavra reversa em no máximo
> `2·|entrada| + 2` passos (`cortaSteps_le`), e a composição com a inversão dá `corta` em tempo
> polinomial (`corta_computaEmTempoPolinomial`). Com a projeção da fórmula do estado, é a TM2 de
> tempo polinomial `codificaPomboSerial s ↦ codificaSoFormula s.resto.tail`
> (`caudaDaFormula_computaEmTempoPolinomial`).

**def** `TGLExt.CaudaDaFormula.depoisDoFimC`

> Sufixo posterior ao primeiro `fimC`; sem terminador, o resultado é vazio.

```lean
def depoisDoFimC : List Simbolo → List Simbolo
  | [] => []
  | .fimC :: rest => rest
  | _ :: rest => depoisDoFimC rest
```

**def** `TGLExt.CaudaDaFormula.corta`

> Corte total da primeira cláusula, preservando uma entrada iniciada por `fimF`.

```lean
def corta : List Simbolo → List Simbolo
  | [] => []
  | .fimF :: rest => .fimF :: rest
  | .fimC :: rest => rest
  | _ :: rest => depoisDoFimC rest
```

**inductive** `TGLExt.CaudaDaFormula.CortaLabel`

> Controle finito do corte; não há dados variáveis no controle.

```lean
inductive CortaLabel : Type
  | inicio | emiteFimF | descarta | copia | emite (s : Simbolo) | fim
  deriving DecidableEq, Fintype
```

**def** `TGLExt.CaudaDaFormula.cortaProgram`

> Programa reverso: descarte custa um passo por símbolo e cópia custa dois.

```lean
def cortaProgram : Program Simbolo Simbolo where
  Label := CortaLabel
  main := .inicio
  op
    | .inicio => .popInput .fim fun
        | .fimF => .emiteFimF
        | .fimC => .copia
        | _ => .descarta
    | .emiteFimF => .pushOutput .fimF .copia
    | .descarta => .popInput .fim fun
        | .fimC => .copia
        | _ => .descarta
    | .copia => .popInput .fim (fun s => .emite s)
    | .emite s => .pushOutput s .copia
    | .fim => .halt
```

**def** `TGLExt.CaudaDaFormula.cortaCfg`

> Configuração sem trabalho nem contadores auxiliares.

```lean
def cortaCfg (rotulo : CortaLabel) (entrada saida : List Simbolo)
    (buffer : Option Simbolo := none) : BuilderCfg cortaProgram :=
  { initialCfg cortaProgram entrada with
    label := some rotulo
    buffer₁ := buffer
    output := saida }
```

**theorem** `TGLExt.CaudaDaFormula.corta_compor` (proof elided · prova elidida)

```lean
private theorem corta_compor {α : Type} (F : Option α → Option α)
    {n m : ℕ} {x y z : Option α}
    (hxy : F^[n] x = y) (hyz : F^[m] y = z) : F^[m + n] x = z := …
```

**theorem** `TGLExt.CaudaDaFormula.corta_copia_eval` (proof elided · prova elidida)

> Cópia reversa de um sufixo, terminando com entrada e buffer limpos.

```lean
private theorem corta_copia_eval (entrada saida : List Simbolo) (buffer : Option Simbolo) :
    (flip Option.bind (step cortaProgram))^[2 * entrada.length + 1]
      (some (cortaCfg .copia entrada saida buffer)) =
      some (cortaCfg .fim [] (entrada.reverse ++ saida) none) := …
```

**def** `TGLExt.CaudaDaFormula.depoisDoFimCSteps`

> Passos da drenagem até `fimC`, incluindo cópia, limpeza e parada.

```lean
def depoisDoFimCSteps : List Simbolo → ℕ
  | [] => 2
  | .fimC :: rest => 2 * rest.length + 3
  | _ :: rest => depoisDoFimCSteps rest + 1
```

**def** `TGLExt.CaudaDaFormula.depoisDoFimC_run`

> Execução da drenagem em qualquer palavra, mesmo sem `fimC`.

```lean
def depoisDoFimC_run (entrada saida : List Simbolo) (buffer : Option Simbolo) :
    EvalsToInTime (step cortaProgram)
      (cortaCfg .descarta entrada saida buffer)
      (some (haltCfg cortaProgram ((depoisDoFimC entrada).reverse ++ saida)))
      (depoisDoFimCSteps entrada) := …
```

**def** `TGLExt.CaudaDaFormula.cortaSteps`

> Passos exatos do corte reverso em toda palavra.

```lean
def cortaSteps : List Simbolo → ℕ
  | [] => 2
  | .fimF :: rest => 2 * rest.length + 4
  | .fimC :: rest => 2 * rest.length + 3
  | _ :: rest => depoisDoFimCSteps rest + 1
```

**def** `TGLExt.CaudaDaFormula.cortaReversa_run`

> Execução completa do corte, com saída reversa e recursos limpos.

```lean
def cortaReversa_run (entrada : List Simbolo) :
    EvalsToInTime (step cortaProgram)
      (initialCfg cortaProgram entrada)
      (some (haltCfg cortaProgram (corta entrada).reverse))
      (cortaSteps entrada) := …
```

**theorem** `TGLExt.CaudaDaFormula.depoisDoFimCSteps_le` (proof elided · prova elidida)

> Cota linear da drenagem.

```lean
theorem depoisDoFimCSteps_le (entrada : List Simbolo) :
    depoisDoFimCSteps entrada ≤ 2 * entrada.length + 2 := …
```

**theorem** `TGLExt.CaudaDaFormula.cortaSteps_le` (proof elided · prova elidida)

> Cota linear uniforme do corte em qualquer palavra.

```lean
theorem cortaSteps_le (entrada : List Simbolo) :
    cortaSteps entrada ≤ 2 * entrada.length + 2 := …
```

**theorem** `TGLExt.CaudaDaFormula.fimC_fora_do_corpo` (proof elided · prova elidida)

> O corpo de uma cláusula não contém `fimC`.

```lean
theorem fimC_fora_do_corpo (C : List (ℕ × Bool)) :
    Simbolo.fimC ∉ C.flatMap codificaLiteral := …
```

**theorem** `TGLExt.CaudaDaFormula.fimF_fora_do_corpo` (proof elided · prova elidida)

> O corpo de uma cláusula não contém `fimF`.

```lean
theorem fimF_fora_do_corpo (C : List (ℕ × Bool)) :
    Simbolo.fimF ∉ C.flatMap codificaLiteral := …
```

**theorem** `TGLExt.CaudaDaFormula.depoisDoFimC_corpo` (proof elided · prova elidida)

> Drenagem de um corpo sem terminadores, seguida do primeiro `fimC`.

```lean
theorem depoisDoFimC_corpo (xs rest : List Simbolo) (h : Simbolo.fimC ∉ xs) :
    depoisDoFimC (xs ++ Simbolo.fimC :: rest) = rest := …
```

**theorem** `TGLExt.CaudaDaFormula.corta_corpo` (proof elided · prova elidida)

> Corte de um corpo sem terminadores, incluindo os casos de corpo vazio.

```lean
theorem corta_corpo (xs rest : List Simbolo)
    (hC : Simbolo.fimC ∉ xs) (hF : Simbolo.fimF ∉ xs) :
    corta (xs ++ Simbolo.fimC :: rest) = rest := …
```

**theorem** `TGLExt.CaudaDaFormula.corta_codificaSoFormula` (proof elided · prova elidida)

> O corte da fita canônica é exatamente a codificação da cauda.

```lean
theorem corta_codificaSoFormula (f : FormulaCrua) :
    corta (codificaSoFormula f) = codificaSoFormula f.tail := …
```

**def** `TGLExt.CaudaDaFormula.cortaReversa_computaEmTempoPolinomial`

> Máquina reversa polinomial do corte, com relógio `2N+2`.

```lean
noncomputable def cortaReversa_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime id id (fun w => (corta w).reverse) := …
```

**def** `TGLExt.CaudaDaFormula.corta_computaEmTempoPolinomial`

> O corte em ordem canônica, com o mesmo relógio polinomial da composição.

```lean
noncomputable def corta_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime id id corta := by
  let composed := Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch
    cortaReversa_computaEmTempoPolinomial (reverse_computableInPolyTime (Γ := Simbolo))
  let M := Classical.choice composed
  refine
    { tm := M.tm
      inputAlphabet := M.inputAlphabet
      outputAlphabet := M.outputAlphabet
      time := M.time
      outputsFun := ?_ }
  intro entrada
  have h := M.outputsFun entrada
  simpa [Function.comp_def] using h
```

**def** `TGLExt.CaudaDaFormula.caudaDaFormula_computaEmTempoPolinomial`

> TM2 de tempo polinomial de `codificaPomboSerial s` a `codificaSoFormula s.resto.tail`: a
> projeção da fórmula do estado seguida do corte da primeira cláusula.

```lean
noncomputable def caudaDaFormula_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime TGLExt.PomboBinarioNaFita.codificaPomboSerial id
      TGLExt.OLacoDoPomboDadoOPasso.caudaDaFormula := by
  let composed := Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch
    projetaFormulaPombo_computaEmTempoPolinomial corta_computaEmTempoPolinomial
  let M := Classical.choice composed
  refine
    { tm := M.tm
      inputAlphabet := M.inputAlphabet
      outputAlphabet := M.outputAlphabet
      time := M.time
      outputsFun := ?_ }
  intro s
  have h := M.outputsFun s
  simpa [Function.comp_def, projetaFormulaPombo, caudaDaFormula,
    corta_codificaSoFormula] using h
```

### `TGLExt.ContadorProposto` · v421 · 17 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ContadorProposto.lean)

> # O valor proposto de `k` na fita
>
> `contadorPropostoNaFita` leva a fita `codificaSoFormula f` a `contadorProposto f`
> (`contadorPropostoNaFita_codifica`), o contador, com o separador, da metade do comprimento da
> primeira cláusula, e zero na fórmula vazia: uma marca a cada dois marcadores `litT`/`litF` antes
> do primeiro `fimC` ou `fimF`, sem contar as marcas dos índices, e depois o separador. A máquina
> direta devolve a palavra reversa em no máximo `2·|entrada| + 4` passos, e a composição com a
> inversão dá a TM2 de tempo polinomial `codificaSoFormula f ↦ contadorProposto f`
> (`contadorProposto_computaEmTempoPolinomial`).

**def** `TGLExt.ContadorProposto.ehMarcador`

> Os únicos símbolos que representam um literal da cláusula.

```lean
def ehMarcador : Simbolo → Bool
  | .litT | .litF => true
  | _ => false
```

**def** `TGLExt.ContadorProposto.ehTerminador`

> Terminadores que encerram a contagem da primeira cláusula.

```lean
def ehTerminador : Simbolo → Bool
  | .fimC | .fimF => true
  | _ => false
```

**def** `TGLExt.ContadorProposto.contaMarcadores`

> Ticks emitidos pelos marcadores; a paridade registra um marcador pendente.

```lean
def contaMarcadores (paridade : Bool) : List Simbolo → List Simbolo
  | [] => []
  | a :: rest =>
      if ehMarcador a then
        if paridade then Simbolo.tick :: contaMarcadores false rest
        else contaMarcadores true rest
      else if ehTerminador a then [] else contaMarcadores paridade rest
```

**def** `TGLExt.ContadorProposto.contadorPropostoNaFita`

> O contador na fita, em toda palavra: as marcas de `contaMarcadores false` e o separador.

```lean
def contadorPropostoNaFita (entrada : List Simbolo) : List Simbolo :=
  contaMarcadores false entrada ++ [Simbolo.sep]
```

**inductive** `TGLExt.ContadorProposto.ContadorLabel`

> Controle finito: apenas a paridade é armazenada.

```lean
inductive ContadorLabel : Type
  | le (paridade : Bool) | emiteTick | drena | emiteSep | fim
  deriving DecidableEq, Fintype
```

**def** `TGLExt.ContadorProposto.contadorProgram`

> Programa reverso: cada marcador par emite um tick; o resto é drenado.

```lean
def contadorProgram : Program Simbolo Simbolo where
  Label := ContadorLabel
  main := .le false
  op
    | .le paridade => .popInput .emiteSep fun s =>
        if ehMarcador s then
          if paridade then .emiteTick else .le true
        else if ehTerminador s then .drena else .le paridade
    | .emiteTick => .pushOutput .tick (.le false)
    | .drena => .popInput .emiteSep (fun _ => .drena)
    | .emiteSep => .pushOutput .sep .fim
    | .fim => .halt
```

**def** `TGLExt.ContadorProposto.contadorCfg`

> Configuração sem trabalho nem contadores auxiliares.

```lean
def contadorCfg (rotulo : ContadorLabel) (entrada saida : List Simbolo)
    (buffer : Option Simbolo := none) : BuilderCfg contadorProgram :=
  { initialCfg contadorProgram entrada with
    label := some rotulo
    buffer₁ := buffer
    output := saida }
```

**theorem** `TGLExt.ContadorProposto.contador_compor` (proof elided · prova elidida)

```lean
private theorem contador_compor {α : Type} (F : Option α → Option α)
    {n m : ℕ} {x y z : Option α}
    (hxy : F^[n] x = y) (hyz : F^[m] y = z) : F^[m + n] x = z := …
```

**theorem** `TGLExt.ContadorProposto.contador_drena_eval` (proof elided · prova elidida)

> Drenagem completa depois do terminador, com buffer limpo.

```lean
private theorem contador_drena_eval (entrada saida : List Simbolo) (buffer : Option Simbolo) :
    (flip Option.bind (step contadorProgram))^[entrada.length + 1]
      (some (contadorCfg .drena entrada saida buffer)) =
      some (contadorCfg .emiteSep [] saida none) := …
```

**def** `TGLExt.ContadorProposto.contaMarcadores_run`

> Execução da contagem em toda palavra, com cota linear folgada.

```lean
def contaMarcadores_run (paridade : Bool) (entrada saida : List Simbolo)
    (buffer : Option Simbolo) :
    EvalsToInTime (step contadorProgram)
      (contadorCfg (.le paridade) entrada saida buffer)
      (some (haltCfg contadorProgram
        (Simbolo.sep :: (contaMarcadores paridade entrada).reverse ++ saida)))
      (2 * entrada.length + 4) := …
```

**theorem** `TGLExt.ContadorProposto.contaMarcadores_ticks` (proof elided · prova elidida)

> Ticks numéricos de índices não alteram a contagem nem a paridade.

```lean
theorem contaMarcadores_ticks (n : ℕ) (paridade : Bool) (rest : List Simbolo) :
    contaMarcadores paridade (List.replicate n Simbolo.tick ++ rest) =
      contaMarcadores paridade rest := …
```

**theorem** `TGLExt.ContadorProposto.contaMarcadores_corpo` (proof elided · prova elidida)

> Contagem de uma cláusula codificada, com qualquer paridade inicial.

```lean
theorem contaMarcadores_corpo (C : List (ℕ × Bool)) (paridade : Bool) (rest : List Simbolo) :
    contaMarcadores paridade (C.flatMap codificaLiteral ++ Simbolo.fimC :: rest) =
      List.replicate ((C.length + if paridade then 1 else 0) / 2) Simbolo.tick := …
```

**theorem** `TGLExt.ContadorProposto.contadorPropostoNaFita_codifica` (proof elided · prova elidida)

> A contagem na fita canônica é exatamente o contador proposto.

```lean
theorem contadorPropostoNaFita_codifica (f : FormulaCrua) :
    contadorPropostoNaFita (codificaSoFormula f) = contadorProposto f := …
```

**def** `TGLExt.ContadorProposto.contadorPropostoNaFitaReversa_run`

> Execução reversa da saída já separada, no codec de fórmulas.

```lean
def contadorPropostoNaFitaReversa_run (entrada : List Simbolo) :
    EvalsToInTime (step contadorProgram)
      (initialCfg contadorProgram entrada)
      (some (haltCfg contadorProgram (contadorPropostoNaFita entrada).reverse))
      (2 * entrada.length + 4) := by
  simpa [contadorPropostoNaFita, contadorCfg, initialCfg, contadorProgram,
    List.reverse_append] using contaMarcadores_run false entrada [] none
```

**def** `TGLExt.ContadorProposto.contadorPropostoNaFitaReversa_computaEmTempoPolinomial`

> Máquina reversa polinomial do contador, com relógio `2N+4`.

```lean
noncomputable def contadorPropostoNaFitaReversa_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime id id
      (fun w => (contadorPropostoNaFita w).reverse) := …
```

**def** `TGLExt.ContadorProposto.contadorPropostoNaFita_computaEmTempoPolinomial`

> O contador na fita em ordem canônica.

```lean
noncomputable def contadorPropostoNaFita_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime id id contadorPropostoNaFita := by
  let composed := Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch
    contadorPropostoNaFitaReversa_computaEmTempoPolinomial
    (reverse_computableInPolyTime (Γ := Simbolo))
  let M := Classical.choice composed
  refine
    { tm := M.tm
      inputAlphabet := M.inputAlphabet
      outputAlphabet := M.outputAlphabet
      time := M.time
      outputsFun := ?_ }
  intro entrada
  have h := M.outputsFun entrada
  simpa [Function.comp_def] using h
```

**def** `TGLExt.ContadorProposto.contadorProposto_computaEmTempoPolinomial`

> TM2 de tempo polinomial de `codificaSoFormula f` a `contadorProposto f`: o contador, com o
> separador, da metade do comprimento da primeira cláusula.

```lean
noncomputable def contadorProposto_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime codificaSoFormula id
      TGLExt.OLacoDoPomboDadoOPasso.contadorProposto := by
  let M := contadorPropostoNaFita_computaEmTempoPolinomial
  refine
    { tm := M.tm
      inputAlphabet := M.inputAlphabet
      outputAlphabet := M.outputAlphabet
      time := M.time
      outputsFun := ?_ }
  intro f
  have h := M.outputsFun (codificaSoFormula f)
  rw [contadorPropostoNaFita_codifica] at h
  exact h
```

### `TGLExt.ContadoresSeguintes` · v421 · 41 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ContadoresSeguintes.lean)

> # Os três contadores seguintes na fita
>
> Um seletor binário tipado é composto em árvore.  Se `a` representa `i+1<2^k` e
> `b` representa `p+1<q`, os contadores são `a ? q : (b ? q : q+1)`,
> `a ? p : (b ? p+1 : 0)` e `a ? i+1 : 0`.

**def** `TGLExt.ContadoresSeguintes.fitaContadorAjustado`

> Codec físico de um contador, com incremento opcional à esquerda.

```lean
def fitaContadorAjustado (campo : Fin 5) (incrementa : Bool) (s : EstadoPomboSerial) :
    List Simbolo :=
  ((if incrementa then [Simbolo.tick] else []) ++ projetaContadorPombo campo s) ++
    [Simbolo.sep]
```

**def** `TGLExt.ContadoresSeguintes.contadorAjustado`

> Valor tipado do contador ajustado.

```lean
def contadorAjustado (campo : Fin 5) (incrementa : Bool) (s : EstadoPomboSerial) : ℕ :=
  contadorPombo campo s + if incrementa then 1 else 0
```

**theorem** `TGLExt.ContadoresSeguintes.fitaContadorAjustado_eq` (proof elided · prova elidida)

> A fita ajustada codifica exatamente o valor ajustado.

```lean
theorem fitaContadorAjustado_eq (campo : Fin 5) (incrementa : Bool)
    (s : EstadoPomboSerial) :
    fitaContadorAjustado campo incrementa s =
      codificaContadorPombo (contadorAjustado campo incrementa s) := …
```

**def** `TGLExt.ContadoresSeguintes.contadorAjustado_computaEmTempoPolinomial`

> TM2 do contador ajustado, com entrada no estado original.

```lean
noncomputable def contadorAjustado_computaEmTempoPolinomial (campo : Fin 5)
    (incrementa : Bool) : Turing.TM2ComputableInPolyTime codificaPomboSerial id
      (fun s => codificaContadorPombo (contadorAjustado campo incrementa s)) := by
  let KT := Classical.choice (a_constante_tem_maquina
    idFitaEstado_computaEmTempoPolinomial (if incrementa then [Simbolo.tick] else []))
  let KS := Classical.choice (a_constante_tem_maquina
    idFitaEstado_computaEmTempoPolinomial [Simbolo.sep])
  let TC := fixedPairSameInputConcat_computableInPolyTime
    simboloClausulaPar simboloClausulaDePar simboloClausulaDePar_par KT
    (projetaContadorPombo_computaEmTempoPolinomial campo)
  let E := fixedPairSameInputConcat_computableInPolyTime
    simboloClausulaPar simboloClausulaDePar simboloClausulaDePar_par TC KS
  exact trocaSaida E (fun s => fitaContadorAjustado_eq campo incrementa s)
```

**def** `TGLExt.ContadoresSeguintes.selecionaContador`

> Escolha binária entre dois números naturais.

```lean
def selecionaContador (b : Bool) (m n : ℕ) : ℕ := if b then m else n
```

**def** `TGLExt.ContadoresSeguintes.entradaEscolhaContador`

> Entrada tipada do seletor: sinal e dois contadores, cada um com `sep`.

```lean
def entradaEscolhaContador (x : Bool × ℕ × ℕ) : List Simbolo :=
  [sinal x.1] ++ codificaContadorPombo x.2.1 ++ codificaContadorPombo x.2.2
```

**inductive** `TGLExt.ContadoresSeguintes.EscolhaLabel`

> Controle do seletor binário.

```lean
inductive EscolhaLabel : Type
  | inicio | copia | emite (s : Simbolo) | pula | drena | fim | invalido
  deriving DecidableEq, Fintype
```

**def** `TGLExt.ContadoresSeguintes.escolhaContadorProgram`

> O ramo verdadeiro copia o primeiro contador; o falso pula o primeiro e copia o segundo.

```lean
def escolhaContadorProgram : Program Simbolo Simbolo where
  Label := EscolhaLabel
  main := .inicio
  op
    | .inicio => .popInput .invalido (fun s => if s = Simbolo.um then .copia else .pula)
    | .copia => .popInput .invalido (fun s => .emite s)
    | .emite s => .pushOutput s (if s = Simbolo.sep then .drena else .copia)
    | .pula => .popInput .invalido (fun s => if s = Simbolo.sep then .copia else .pula)
    | .drena => .popInput .fim (fun _ => .drena)
    | .fim => .halt
    | .invalido => .halt
```

**def** `TGLExt.ContadoresSeguintes.escolhaContadorCfg`

> Configuração sem recursos auxiliares.

```lean
def escolhaContadorCfg (rotulo : EscolhaLabel) (entrada saida : List Simbolo)
    (buffer : Option Simbolo := none) : BuilderCfg escolhaContadorProgram :=
  { initialCfg escolhaContadorProgram entrada with
    label := some rotulo
    buffer₁ := buffer
    output := saida }
```

**theorem** `TGLExt.ContadoresSeguintes.escolhaContador_compor` (proof elided · prova elidida)

```lean
private theorem escolhaContador_compor {α : Type} (F : Option α → Option α)
    {n m : ℕ} {x y z : Option α}
    (hxy : F^[n] x = y) (hyz : F^[m] y = z) : F^[m + n] x = z := …
```

**theorem** `TGLExt.ContadoresSeguintes.escolha_copiaContador_eval` (proof elided · prova elidida)

> Cópia reversa de um contador inteiro, incluindo seu separador.

```lean
private theorem escolha_copiaContador_eval (n : ℕ) (rest saida : List Simbolo)
    (buffer : Option Simbolo) :
    (flip Option.bind (step escolhaContadorProgram))^[2 * n + 2]
      (some (escolhaContadorCfg .copia (codificaContadorPombo n ++ rest) saida buffer)) =
      some (escolhaContadorCfg .drena rest
        ((codificaContadorPombo n).reverse ++ saida) (some Simbolo.sep)) := …
```

**theorem** `TGLExt.ContadoresSeguintes.escolha_pulaContador_eval` (proof elided · prova elidida)

> Descarte de um contador inteiro antes de copiar a alternativa.

```lean
private theorem escolha_pulaContador_eval (n : ℕ) (rest saida : List Simbolo)
    (buffer : Option Simbolo) :
    (flip Option.bind (step escolhaContadorProgram))^[n + 1]
      (some (escolhaContadorCfg .pula (codificaContadorPombo n ++ rest) saida buffer)) =
      some (escolhaContadorCfg .copia rest saida (some Simbolo.sep)) := …
```

**theorem** `TGLExt.ContadoresSeguintes.escolha_drena_eval` (proof elided · prova elidida)

> Drenagem do contador não escolhido.

```lean
private theorem escolha_drena_eval (entrada saida : List Simbolo) (buffer : Option Simbolo) :
    (flip Option.bind (step escolhaContadorProgram))^[entrada.length + 1]
      (some (escolhaContadorCfg .drena entrada saida buffer)) =
      some (escolhaContadorCfg .fim [] saida none) := …
```

**def** `TGLExt.ContadoresSeguintes.escolhaContadorSteps`

> Relógio exato da seleção reversa.

```lean
def escolhaContadorSteps (x : Bool × ℕ × ℕ) : ℕ :=
  if x.1 then 2 * x.2.1 + x.2.2 + 6 else x.2.1 + 2 * x.2.2 + 6
```

**def** `TGLExt.ContadoresSeguintes.escolhaContadorReversa_run`

> Execução do seletor para toda entrada tipada.

```lean
def escolhaContadorReversa_run (x : Bool × ℕ × ℕ) :
    EvalsToInTime (step escolhaContadorProgram)
      (initialCfg escolhaContadorProgram (entradaEscolhaContador x))
      (some (haltCfg escolhaContadorProgram
        (codificaContadorPombo (selecionaContador x.1 x.2.1 x.2.2)).reverse))
      (escolhaContadorSteps x) := …
```

**theorem** `TGLExt.ContadoresSeguintes.escolhaContadorSteps_le` (proof elided · prova elidida)

> Cota linear do seletor no tamanho de sua entrada tipada.

```lean
theorem escolhaContadorSteps_le (x : Bool × ℕ × ℕ) :
    escolhaContadorSteps x ≤ 2 * (entradaEscolhaContador x).length := …
```

**def** `TGLExt.ContadoresSeguintes.escolhaContadorReversa_computaEmTempoPolinomial`

> Seletor binário polinomial, antes da reversão.

```lean
noncomputable def escolhaContadorReversa_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime entradaEscolhaContador id
      (fun x => (codificaContadorPombo (selecionaContador x.1 x.2.1 x.2.2)).reverse) := …
```

**def** `TGLExt.ContadoresSeguintes.escolhaContador_computaEmTempoPolinomial`

> Seletor binário em ordem canônica.

```lean
noncomputable def escolhaContador_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime entradaEscolhaContador id
      (fun x => codificaContadorPombo (selecionaContador x.1 x.2.1 x.2.2)) := by
  let composed := Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch
    escolhaContadorReversa_computaEmTempoPolinomial
    (reverse_computableInPolyTime (Γ := Simbolo))
  let M := Classical.choice composed
  refine
    { tm := M.tm
      inputAlphabet := M.inputAlphabet
      outputAlphabet := M.outputAlphabet
      time := M.time
      outputsFun := ?_ }
  intro x
  have h := M.outputsFun x
  simpa [Function.comp_def] using h
```

**def** `TGLExt.ContadoresSeguintes.compSelecaoContador`

> Dadas as máquinas do sinal e das duas alternativas, a escolha sobre a mesma entrada.

```lean
noncomputable def compSelecaoContador {α : Type} {ea : α → List Simbolo}
    (a : α → Bool) (m n : α → ℕ)
    (A : Turing.TM2ComputableInPolyTime ea id (fun x => [sinal (a x)]))
    (M : Turing.TM2ComputableInPolyTime ea id (fun x => codificaContadorPombo (m x)))
    (N : Turing.TM2ComputableInPolyTime ea id (fun x => codificaContadorPombo (n x))) :
    Turing.TM2ComputableInPolyTime ea id
      (fun x => codificaContadorPombo (selecionaContador (a x) (m x) (n x))) := …
```

**def** `TGLExt.ContadoresSeguintes.sinalA`

> Primeiro sinal: `i+1 < 2^k`.

```lean
def sinalA (s : EstadoPomboSerial) : Bool := decide (s.i + 1 < 2 ^ s.k)
```

**def** `TGLExt.ContadoresSeguintes.sinalB`

> Segundo sinal: `p+1 < q`.

```lean
def sinalB (s : EstadoPomboSerial) : Bool := decide (s.p + 1 < s.q)
```

**def** `TGLExt.ContadoresSeguintes.estadoAuxiliarI`

> Estado auxiliar para obter `2^k ≤ i+1` pela disponibilidade já compilada.

```lean
def estadoAuxiliarI (s : EstadoPomboSerial) : EstadoPomboSerial :=
  ⟨s.i + 1, s.k, 0, 0, 0, [], .andando⟩
```

**def** `TGLExt.ContadoresSeguintes.fitaEstadoAuxiliarI`

> Fita do estado auxiliar de `i+1`.

```lean
def fitaEstadoAuxiliarI (s : EstadoPomboSerial) : List Simbolo :=
  ((codificaContadorPombo (contadorAjustado 4 true s) ++
    codificaContadorPombo (contadorAjustado 1 false s))) ++ palavraFixaAuxiliar
```

**theorem** `TGLExt.ContadoresSeguintes.fita_estadoAuxiliarI` (proof elided · prova elidida)

> O codec do estado auxiliar tem exatamente a fita montada.

```lean
theorem fita_estadoAuxiliarI (s : EstadoPomboSerial) :
    fitaEstadoAuxiliarI s = codificaPomboSerial (estadoAuxiliarI s) := …
```

**def** `TGLExt.ContadoresSeguintes.negaSinalBody`

> Negação local de um sinal `zero/um`.

```lean
def negaSinalBody : LoopBody Simbolo Simbolo where
  emit s := [if s = Simbolo.um then Simbolo.zero else Simbolo.um]
  cost _ := 1
  emit_length_le_cost _ := by simp
```

**def** `TGLExt.ContadoresSeguintes.negaSinal`

> Negação de uma palavra de sinais.

```lean
def negaSinal (w : List Simbolo) : List Simbolo := w.flatMap negaSinalBody.emit
```

**theorem** `TGLExt.ContadoresSeguintes.negaSinal_estadoAuxiliarI` (proof elided · prova elidida)

> A disponibilidade negada do estado auxiliar é exatamente o sinal `a`.

```lean
theorem negaSinal_estadoAuxiliarI (s : EstadoPomboSerial) :
    negaSinal (disponibilidadePombo (estadoAuxiliarI s)) = [sinal (sinalA s)] := …
```

**def** `TGLExt.ContadoresSeguintes.estadoAuxiliarI_computaEmTempoPolinomial`

> Máquina do estado auxiliar de `i+1`.

```lean
noncomputable def estadoAuxiliarI_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime codificaPomboSerial codificaPomboSerial estadoAuxiliarI := …
```

**def** `TGLExt.ContadoresSeguintes.sinalA_computaEmTempoPolinomial`

> Máquina do sinal `a`, por disponibilidade e negação local.

```lean
noncomputable def sinalA_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime codificaPomboSerial id (fun s => [sinal (sinalA s)]) := by
  let C0 := Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch
    estadoAuxiliarI_computaEmTempoPolinomial disponibilidadePombo_computaEmTempoPolinomial
  let C1 := Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch (Classical.choice C0)
    (boundedLoop_computableInPolyTime negaSinalBody)
  let C := Classical.choice C1
  exact trocaSaida C (fun s => by
    simp only [Function.comp_apply, id_eq]
    exact negaSinal_estadoAuxiliarI s)
```

**def** `TGLExt.ContadoresSeguintes.entradaSinalB`

> Entrada da subtração `q-(p+1)`: o contador `p+1` já fornece o `sep`.

```lean
def entradaSinalB (s : EstadoPomboSerial) : List Simbolo :=
  codificaContadorPombo (contadorAjustado 3 true s) ++ projetaContadorPombo 2 s
```

**theorem** `TGLExt.ContadoresSeguintes.subtraiUnaria_entradaSinalB` (proof elided · prova elidida)

> A subtração usada pelo segundo sinal.

```lean
theorem subtraiUnaria_entradaSinalB (s : EstadoPomboSerial) :
    subtraiUnaria (entradaSinalB s) =
      List.replicate (s.q - (s.p + 1)) Simbolo.tick := …
```

**theorem** `TGLExt.ContadoresSeguintes.detectorSinalB` (proof elided · prova elidida)

> Não vacuidade de `q-(p+1)` equivale a `p+1<q`.

```lean
theorem detectorSinalB (s : EstadoPomboSerial) :
    primeiroSinal (fun _ : Simbolo => true) Simbolo.zero
      (List.replicate (s.q - (s.p + 1)) Simbolo.tick) = [sinal (sinalB s)] := …
```

**def** `TGLExt.ContadoresSeguintes.sinalB_computaEmTempoPolinomial`

> Máquina do sinal `b`, pela subtração comum e seu detector de não vacuidade.

```lean
noncomputable def sinalB_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime codificaPomboSerial id (fun s => [sinal (sinalB s)]) := …
```

**def** `TGLExt.ContadoresSeguintes.contadorQSeguinte`

> Palavra do primeiro contador seguinte.

```lean
def contadorQSeguinte (s : EstadoPomboSerial) : List Simbolo :=
  codificaContadorPombo (selecionaContador (sinalA s) (contadorAjustado 2 false s)
    (selecionaContador (sinalB s) (contadorAjustado 2 false s) (contadorAjustado 2 true s)))
```

**def** `TGLExt.ContadoresSeguintes.contadorPSeguinte`

> Palavra do segundo contador seguinte.

```lean
def contadorPSeguinte (s : EstadoPomboSerial) : List Simbolo :=
  codificaContadorPombo (selecionaContador (sinalA s) (contadorAjustado 3 false s)
    (selecionaContador (sinalB s) (contadorAjustado 3 true s) 0))
```

**def** `TGLExt.ContadoresSeguintes.contadorISeguinte`

> Palavra do terceiro contador seguinte.

```lean
def contadorISeguinte (s : EstadoPomboSerial) : List Simbolo :=
  codificaContadorPombo (selecionaContador (sinalA s) (contadorAjustado 4 true s) 0)
```

**def** `TGLExt.ContadoresSeguintes.contadorQSeguinte_computaEmTempoPolinomial`

> TM2 do primeiro contador seguinte.

```lean
noncomputable def contadorQSeguinte_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime codificaPomboSerial id contadorQSeguinte := by
  let K0 := contadorAjustado_computaEmTempoPolinomial 2 false
  let K1 := contadorAjustado_computaEmTempoPolinomial 2 true
  let I := compSelecaoContador sinalB (contadorAjustado 2 false) (contadorAjustado 2 true)
    sinalB_computaEmTempoPolinomial K0 K1
  exact compSelecaoContador sinalA (contadorAjustado 2 false)
    (fun s => selecionaContador (sinalB s) (contadorAjustado 2 false s)
      (contadorAjustado 2 true s)) sinalA_computaEmTempoPolinomial K0 I
```

**def** `TGLExt.ContadoresSeguintes.contadorPSeguinte_computaEmTempoPolinomial`

> TM2 do segundo contador seguinte.

```lean
noncomputable def contadorPSeguinte_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime codificaPomboSerial id contadorPSeguinte := by
  let K0 := contadorAjustado_computaEmTempoPolinomial 3 false
  let K1 := contadorAjustado_computaEmTempoPolinomial 3 true
  let Z := Classical.choice (a_constante_tem_maquina
    idFitaEstado_computaEmTempoPolinomial [Simbolo.sep])
  let I := compSelecaoContador sinalB (contadorAjustado 3 true) (fun _ => 0)
    sinalB_computaEmTempoPolinomial K1 Z
  exact compSelecaoContador sinalA (contadorAjustado 3 false)
    (fun s => selecionaContador (sinalB s) (contadorAjustado 3 true s) 0)
    sinalA_computaEmTempoPolinomial K0 I
```

**def** `TGLExt.ContadoresSeguintes.contadorISeguinte_computaEmTempoPolinomial`

> TM2 do terceiro contador seguinte.

```lean
noncomputable def contadorISeguinte_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime codificaPomboSerial id contadorISeguinte := by
  let K := contadorAjustado_computaEmTempoPolinomial 4 true
  let Z := Classical.choice (a_constante_tem_maquina
    idFitaEstado_computaEmTempoPolinomial [Simbolo.sep])
  exact compSelecaoContador sinalA (contadorAjustado 4 true) (fun _ => 0)
    sinalA_computaEmTempoPolinomial K Z
```

**theorem** `TGLExt.ContadoresSeguintes.contadoresSeguintes_eq_montagem` (proof elided · prova elidida)

> A montagem dos três contadores é literalmente `contadoresSeguintes`.

```lean
theorem contadoresSeguintes_eq_montagem (s : EstadoPomboSerial) :
    ((contadorQSeguinte s ++ contadorPSeguinte s) ++ contadorISeguinte s) =
      TGLExt.OLacoDoPomboDadoOPasso.contadoresSeguintes s := …
```

**def** `TGLExt.ContadoresSeguintes.contadoresSeguintes_computaEmTempoPolinomial`

> TM2 de tempo polinomial de `codificaPomboSerial s` a `contadoresSeguintes s`: os três
> contadores de `proximoEstadoPomboNumerico`.

```lean
noncomputable def contadoresSeguintes_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime codificaPomboSerial id
      TGLExt.OLacoDoPomboDadoOPasso.contadoresSeguintes := by
  let QP := fixedPairSameInputConcat_computableInPolyTime
    simboloClausulaPar simboloClausulaDePar simboloClausulaDePar_par
    contadorQSeguinte_computaEmTempoPolinomial contadorPSeguinte_computaEmTempoPolinomial
  let QPI := fixedPairSameInputConcat_computableInPolyTime
    simboloClausulaPar simboloClausulaDePar simboloClausulaDePar_par QP
    contadorISeguinte_computaEmTempoPolinomial
  exact trocaSaida QPI contadoresSeguintes_eq_montagem
```

### `TGLExt.DeSitterDaFronteira` · v421 · 27 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/DeSitterDaFronteira.lean)

> ## 1. A métrica, a conexão e a curvatura

**def** `TGLExt.DeSitterDaFronteira.fator`

> `e^{2Ht}`, com `t = x⁰`.

```lean
noncomputable def fator (H : ℝ) (x : Coordinate4) : ℝ := Real.exp (2 * H * x 0)
```

**theorem** `TGLExt.DeSitterDaFronteira.fator_pos` (proof elided · prova elidida)

```lean
theorem fator_pos (H : ℝ) (x : Coordinate4) : 0 < fator H x := …
```

**def** `TGLExt.DeSitterDaFronteira.deSitter`

> A métrica de de Sitter no fatiamento plano, assinatura `(−,+,+,+)`.

```lean
noncomputable def deSitter (H : ℝ) : TensorField4 := fun x =>
  diagonal ![-1, fator H x, fator H x, fator H x]
```

**theorem** `TGLExt.DeSitterDaFronteira.inversa_deSitter` (proof elided · prova elidida)

```lean
theorem inversa_deSitter (H : ℝ) (x : Coordinate4) :
    inversa (deSitter H) x = diagonal ![-1, (fator H x)⁻¹, (fator H x)⁻¹, (fator H x)⁻¹] := …
```

**theorem** `TGLExt.DeSitterDaFronteira.parcial_fator` (proof elided · prova elidida)

> `∂_i(b·e^{2Ht} + c)`.

```lean
theorem parcial_fator (H b c : ℝ) (x : Coordinate4) (i : Fin 4) :
    coordinatePartial (fun y => b * fator H y + c) x i = if i = 0 then 2 * H * (b * fator H x) else 0 := …
```

**def** `TGLExt.DeSitterDaFronteira.indE`

> A parte da métrica que leva o fator, e a que não leva.

```lean
def indE (p q : Fin 4) : ℝ := if p = q ∧ p ≠ 0 then 1 else 0
```

**def** `TGLExt.DeSitterDaFronteira.ind0`

```lean
def ind0 (p q : Fin 4) : ℝ := if p = q ∧ p = 0 then -1 else 0
```

**theorem** `TGLExt.DeSitterDaFronteira.deSitter_apply` (proof elided · prova elidida)

```lean
theorem deSitter_apply (H : ℝ) (y : Coordinate4) (p q : Fin 4) :
    deSitter H y p q = indE p q * fator H y + ind0 p q := …
```

**theorem** `TGLExt.DeSitterDaFronteira.jato_deSitter` (proof elided · prova elidida)

```lean
theorem jato_deSitter (H : ℝ) (x : Coordinate4) (i p q : Fin 4) :
    tensorFieldJet (deSitter H) x i p q = if i = 0 then 2 * H * (indE p q * fator H x) else 0 := …
```

**def** `TGLExt.DeSitterDaFronteira.coefA`

> Os coeficientes da conexão: `Γ^p_{jq} = H·α + H·β·e^{2Ht}`.

```lean
def coefA (j p q : Fin 4) : ℝ := if p ≠ 0 ∧ ((j = 0 ∧ p = q) ∨ (q = 0 ∧ j = p)) then 1 else 0
```

**def** `TGLExt.DeSitterDaFronteira.coefB`

```lean
def coefB (j p q : Fin 4) : ℝ := if p = 0 ∧ j = q ∧ q ≠ 0 then 1 else 0
```

**theorem** `TGLExt.DeSitterDaFronteira.gama_deSitter` (proof elided · prova elidida)

```lean
theorem gama_deSitter (H : ℝ) (y : Coordinate4) (j p q : Fin 4) :
    lc (deSitter H) y j p q = (H * coefB j p q) * fator H y + H * coefA j p q := …
```

**def** `TGLExt.DeSitterDaFronteira.conexaoM`

> A conexão e o seu jato num ponto.

```lean
def conexaoM (H A : ℝ) (i : Fin 4) : Matrix (Fin 4) (Fin 4) ℝ :=
  Matrix.of fun p q => (H * coefB i p q) * A + H * coefA i p q
```

**def** `TGLExt.DeSitterDaFronteira.jatoM`

```lean
def jatoM (H A : ℝ) (i j : Fin 4) : Matrix (Fin 4) (Fin 4) ℝ :=
  Matrix.of fun p q => if i = 0 then 2 * H * ((H * coefB j p q) * A) else 0
```

**theorem** `TGLExt.DeSitterDaFronteira.conexao_deSitter` (proof elided · prova elidida)

```lean
theorem conexao_deSitter (H : ℝ) (x : Coordinate4) :
    lc (deSitter H) x = conexaoM H (fator H x) := …
```

**theorem** `TGLExt.DeSitterDaFronteira.jato_da_conexao` (proof elided · prova elidida)

```lean
theorem jato_da_conexao (H : ℝ) (x : Coordinate4) :
    connectionFirstJet (lc (deSitter H)) x = jatoM H (fator H x) := …
```

**theorem** `TGLExt.DeSitterDaFronteira.ricci_algebra` (proof elided · prova elidida)

```lean
theorem ricci_algebra (H A : ℝ) (b j : Fin 4) :
    ∑ a, (jatoM H A a j - jatoM H A j a + conexaoM H A a * conexaoM H A j
      - conexaoM H A j * conexaoM H A a) a b
      = diagonal ![-(3 * H ^ 2), 3 * H ^ 2 * A, 3 * H ^ 2 * A, 3 * H ^ 2 * A] b j := …
```

**theorem** `TGLExt.DeSitterDaFronteira.ricci_de_sitter` (proof elided · prova elidida)

> ★★ `Ric = 3H²·g`.

```lean
theorem ricci_de_sitter (H : ℝ) (x : Coordinate4) :
    coordinateRicci (lc (deSitter H)) x = (3 * H ^ 2) • deSitter H x := …
```

**theorem** `TGLExt.DeSitterDaFronteira.escalar_de_sitter` (proof elided · prova elidida)

> ★★ `R = 12H²`.

```lean
theorem escalar_de_sitter (H : ℝ) (x : Coordinate4) : escalar (deSitter H) x = 12 * H ^ 2 := …
```

**theorem** `TGLExt.DeSitterDaFronteira.einstein_de_sitter` (proof elided · prova elidida)

> ★★ `G = −3H²·g`.

```lean
theorem einstein_de_sitter (H : ℝ) (x : Coordinate4) :
    einstein (deSitter H) x = -(3 * H ^ 2) • deSitter H x := …
```

**def** `TGLExt.DeSitterDaFronteira.parada`

> A fronteira parada em `u`, sobre a métrica de taxa `H`: os outros setores são nulos, `w = −1`, e o
>     escalar `R` do campo é o da métrica.

```lean
noncomputable def parada (N m : ℕ) (H : ℝ) (u : H4 → ℂ) (x : Coordinate4) : Campos N m where
  e := diagonal ![1, Real.exp (-(H * x 0)), Real.exp (-(H * x 0)), Real.exp (-(H * x 0))]
  R := escalar (deSitter H) x
  lcdm := 0
  w := -1
  Psi := u
  dPsi := 0
  A := 0
  chi := 0
  dchi := 0
  F := 0
  h := 0
  dh := 0
```

**theorem** `TGLExt.DeSitterDaFronteira.parada_det` (proof elided · prova elidida)

```lean
theorem parada_det (H : ℝ) (u : H4 → ℂ) (x : Coordinate4) : (parada N m H u x).e.det ≠ 0 := …
```

**theorem** `TGLExt.DeSitterDaFronteira.parada_lisa` (proof elided · prova elidida)

```lean
theorem parada_lisa (H : ℝ) (u : H4 → ℂ) : Liso ∞ (parada N m H u) := …
```

**theorem** `TGLExt.DeSitterDaFronteira.a_metrica_da_parada` (proof elided · prova elidida)

```lean
theorem a_metrica_da_parada (H : ℝ) (u : H4 → ℂ) :
    deSitter H = metricaDe fun y => (parada N m H u y).e := …
```

**theorem** `TGLExt.DeSitterDaFronteira.a_fronteira_expande_em_de_sitter` (proof elided · prova elidida)

> ★★★★ A FRONTEIRA EXPANDE EM DE SITTER: com `O = 1`, `V(0) = 0`, `Ku = k·u` e `|u| = 1`, a fronteira
>     parada em `u` sobre a métrica de taxa `H` é estacionária, em `Ψ` na esfera e em `g`, ⇔
>     `3H² = κ²/(1 − κ²/3)·(m² + betatgl·k)`.

```lean
theorem a_fronteira_expande_em_de_sitter {a : Acao m} (hb : 0 < a.betatgl) (hκ : 0 < a.kappa)
    (hκ3 : a.kappa ^ 2 ≠ 3) (hV : ContDiff ℝ ∞ a.V) (hV0 : a.V 0 = 0) (hO : a.O = 1)
    (hK : a.K.IsHermitian) {u : H4 → ℂ} (hu : prod u u = 1) {k : ℝ} (hk : a.K *ᵥ u = k • u) (H : ℝ) :
    (EstacionarioNaEsfera (fun Phi' x => densidade a (comPsi base (parada N m H u) Phi' x))
        (fun _ => u) ∧
      Estacionaria (fun x => rigidez a 0 (parada N m H u x)) (fun x => resto a 0 (parada N m H u x))
        (deSitter H)) ↔
      3 * H ^ 2 = a.kappa ^ 2 / (1 - a.kappa ^ 2 / 3) * (a.mPsi ^ 2 + a.betatgl * k) := …
```

**theorem** `TGLExt.DeSitterDaFronteira.a_taxa_da_fronteira` (proof elided · prova elidida)

> ★★★ A TAXA DA FRONTEIRA: sem massa e com `κ² < 3`, a taxa `H > 0` serve ⇔ `k > 0` e
>     `H = √(κ²·betatgl·k/(3(1 − κ²/3)))`.

```lean
theorem a_taxa_da_fronteira {κ betatgl k H : ℝ} (hκ : 0 < κ) (hκ3 : κ ^ 2 < 3) (hb : 0 < betatgl)
    (hH : 0 < H) :
    3 * H ^ 2 = κ ^ 2 / (1 - κ ^ 2 / 3) * ((0 : ℝ) ^ 2 + betatgl * k) ↔
      0 < k ∧ H = √(κ ^ 2 * betatgl * k / (3 * (1 - κ ^ 2 / 3))) := …
```

**theorem** `TGLExt.DeSitterDaFronteira.a_parede_do_sinal` (proof elided · prova elidida)

> ★★★ A PAREDE DO SINAL: sem massa e com `κ² < 3`, no autovalor negativo nenhuma taxa serve, e em `k = 0`
>     só serve `H = 0`, o espaço plano.

```lean
theorem a_parede_do_sinal {κ betatgl : ℝ} (hκ : 0 < κ) (hκ3 : κ ^ 2 < 3) (hb : 0 < betatgl) :
    (∀ k < 0, ∀ H : ℝ, 3 * H ^ 2 ≠ κ ^ 2 / (1 - κ ^ 2 / 3) * ((0 : ℝ) ^ 2 + betatgl * k)) ∧
      ∀ H : ℝ, 3 * H ^ 2 = κ ^ 2 / (1 - κ ^ 2 / 3) * ((0 : ℝ) ^ 2 + betatgl * 0) ↔ H = 0 := …
```

### `TGLExt.FechoDoPombo` · v421 · 1 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/FechoDoPombo.lean)

> # O reconhecedor do pombo binário pelas oito máquinas
>
> A máquina aceita exatamente as fórmulas literalmente iguais a `pomboCruo k` para
> algum `k`; não é um decisor SAT geral nem um termo de `AFronteira`.

**theorem** `TGLExt.FechoDoPombo.reconhecedorDoPombo_existe` (proof elided · prova elidida)

> Reconhecedor TM2 polinomial da família canônica, sem hipóteses.

```lean
theorem reconhecedorDoPombo_existe :
    Nonempty (Turing.TM2ComputableInPolyTime codificaSoFormula codificaSaida aceitaNoLaco) := …
```

### `TGLExt.Fronteira418.AParidadeDasSetas` · v421 · 13 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Fronteira418/AParidadeDasSetas.lean)

> # A PARIDADE DOS NOMES NÃO DECIDE; NO POSTO ATÉ UM, DECIDE
>
> A mensagem posta à prova: cada seta do grafo de incidência transporta 4 bits (`Fin 2 × Fin 2`), as
> mensagens se compõem por soma módulo 2 e o bit “há Nome” se lê como uma paridade, só com a fórmula na
> fita. Tipos do kernel: `CNF`, `satisfeita` e `SAT` de `TGLExt.TraducaoTuring`.
>
> * `o_nome_existe_sse_ha_nomes`: `SAT φ` se e só se o número de Nomes (palavras que satisfazem a fórmula)
>   é positivo.
> * ★★ PAREDE `a_paridade_dos_nomes_nao_decide`: nenhuma função da paridade do número de Nomes decide `SAT`.
>   Em uma letra, a fórmula vazia tem 2 Nomes e a fórmula com a cláusula vazia tem 0; as duas têm paridade
>   par e só a primeira tem Nome.
> * ★★ `no_posto_ate_um_a_paridade_decide`: quando a fórmula tem no máximo um Nome (o posto até um do
>   kernel, `OLeitorDoNomeProprio`), a paridade decide: `nomes φ % 2 = 1 ↔ SAT φ`.
> * `a_soma_de_mensagens_nulas_e_nula`: soma módulo 2 de mensagens que partem de `(0, 0)` nas folhas fica
>   `(0, 0)`; uma propagação assim lê o mesmo bit em toda fórmula.
>
> Leitura: a mensagem de paridade só serve sob a promessa de posto até um, que é o ponto aberto “nome
> próprio na fita”. Fora dela a paridade perde a distinção entre o Nome repetido e o zero. Não move
> `AFronteira`. Sem sorry, sem axiom.

**def** `Fronteira418.ParidadeDasSetas.EhNome`

> A palavra `x` é Nome da fórmula: satisfaz toda cláusula.

```lean
def EhNome (φ : CNF n) (x : Fin n → Bool) : Bool := φ.all (fun C => satisfeita C x)
```

**def** `Fronteira418.ParidadeDasSetas.nomes`

> O número de Nomes da fórmula.

```lean
def nomes (φ : CNF n) : ℕ := (Finset.univ.filter (fun x : Fin n → Bool => EhNome φ x = true)).card
```

**theorem** `Fronteira418.ParidadeDasSetas.ehNome_sse` (proof elided · prova elidida)

```lean
theorem ehNome_sse (φ : CNF n) (x : Fin n → Bool) :
    EhNome φ x = true ↔ ∀ C ∈ φ, satisfeita C x = true := …
```

**theorem** `Fronteira418.ParidadeDasSetas.o_nome_existe_sse_ha_nomes` (proof elided · prova elidida)

> `SAT φ` se e só se há pelo menos um Nome.

```lean
theorem o_nome_existe_sse_ha_nomes (φ : CNF n) : SAT φ ↔ 0 < nomes φ := …
```

**theorem** `Fronteira418.ParidadeDasSetas.no_posto_ate_um_a_paridade_decide` (proof elided · prova elidida)

> ★★ **NO POSTO ATÉ UM, A PARIDADE DECIDE.**

```lean
theorem no_posto_ate_um_a_paridade_decide (φ : CNF n) (h : nomes φ ≤ 1) :
    nomes φ % 2 = 1 ↔ SAT φ := …
```

**def** `Fronteira418.ParidadeDasSetas.formulaVazia`

> A fórmula vazia em uma letra: toda palavra é Nome.

```lean
def formulaVazia : CNF 1 := []
```

**def** `Fronteira418.ParidadeDasSetas.formulaDaClausulaVazia`

> A fórmula com a cláusula vazia em uma letra: nenhuma palavra é Nome.

```lean
def formulaDaClausulaVazia : CNF 1 := [[]]
```

**theorem** `Fronteira418.ParidadeDasSetas.nomes_formulaVazia` (proof elided · prova elidida)

```lean
theorem nomes_formulaVazia : nomes formulaVazia = 2 := …
```

**theorem** `Fronteira418.ParidadeDasSetas.nomes_formulaDaClausulaVazia` (proof elided · prova elidida)

```lean
theorem nomes_formulaDaClausulaVazia : nomes formulaDaClausulaVazia = 0 := …
```

**theorem** `Fronteira418.ParidadeDasSetas.sat_formulaVazia` (proof elided · prova elidida)

```lean
theorem sat_formulaVazia : SAT formulaVazia := …
```

**theorem** `Fronteira418.ParidadeDasSetas.nao_sat_formulaDaClausulaVazia` (proof elided · prova elidida)

```lean
theorem nao_sat_formulaDaClausulaVazia : ¬ SAT formulaDaClausulaVazia := …
```

**theorem** `Fronteira418.ParidadeDasSetas.a_paridade_dos_nomes_nao_decide` (proof elided · prova elidida)

> ★★ **PAREDE: A PARIDADE DOS NOMES NÃO DECIDE.** Nenhuma função da paridade do número de Nomes
> acerta `SAT` em toda fórmula.

```lean
theorem a_paridade_dos_nomes_nao_decide :
    ¬ ∃ g : ℕ → Bool, ∀ (m : ℕ) (φ : CNF m), (g (nomes φ % 2) = true ↔ SAT φ) := …
```

**theorem** `Fronteira418.ParidadeDasSetas.a_soma_de_mensagens_nulas_e_nula` (proof elided · prova elidida)

> A soma módulo 2 de mensagens que partem de `(0, 0)` fica `(0, 0)`.

```lean
theorem a_soma_de_mensagens_nulas_e_nula (l : List (Fin 2 × Fin 2)) (h : ∀ m ∈ l, m = 0) :
    l.sum = 0 := …
```

### `TGLExt.Fronteira418.AtoDaFronteiraFechado` · v421 · 2 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Fronteira418/AtoDaFronteiraFechado.lean)

> # O ato da fronteira em forma fechada
>
> `o_ato_da_fronteira_fechado`: para todo `n` e todo acoplamento, o ato da fronteira é
> `⌊n·ln 2 / (−ln(1 − betatgl))⌋₊ + 1`; a busca (`Nat.find`) da definição sai da conta.
> `o_referencial_e_exato_logaritmico`: o ato `k` tem o referencial se e só se `n·ln 2 < k·(−ln(1 − betatgl))`.
>
> **Parede.** É conta de atos, não de passos de fita: nada aqui habita `AFronteira`, que segue [OPEN].

**theorem** `Fronteira418.OperadorDaFronteira.o_referencial_e_exato_logaritmico` (proof elided · prova elidida)

> Forma logarítmica da condição exata do referencial.

```lean
theorem o_referencial_e_exato_logaritmico (n : ℕ) (c : TGLExt.TGLCoupling) (k : ℕ) :
    Referencial n (passo c) k ↔
      (n : ℝ) * Real.log 2 < (k : ℝ) * (-Real.log (passo c)) := …
```

**theorem** `Fronteira418.OperadorDaFronteira.o_ato_da_fronteira_fechado` (proof elided · prova elidida)

> O ato da fronteira é o sucessor do piso da razão entropia/perda logarítmica.

```lean
theorem o_ato_da_fronteira_fechado (n : ℕ) (c : TGLExt.TGLCoupling) :
    atoDaFronteira n c = ⌊((n : ℝ) * Real.log 2) / (-Real.log (passo c))⌋₊ + 1 := …
```

### `TGLExt.Fronteira418.ChainMortesSNaoPolinomial` · v421 · 21 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Fronteira418/ChainMortesSNaoPolinomial.lean)

> # A cota exponencial de uma máquina fixa de mortes
>
> Para toda execução completa de `mortesTM` de `initList` até `haltList` sobre `canonRaw n`:
> `2^n·(2(L − (n+1)) + 1) ≤ L(2L + 1) + relogioK·passos`, com `L = entradaL (canonRaw n) ≤ 24(n+1)²`
> (`chain_full_cells_steps_bound`); logo nenhum polinômio é relógio de `mortesTM` [REAL]. A cota é desta máquina
> fixa; SAT em geral e `AFronteira` seguem [OPEN].

**abbrev** `Chain418.MortesS.NaoPolinomial.passo`

```lean
abbrev passo := Turing.TM2.step prog
```

**theorem** `Chain418.MortesS.NaoPolinomial.inicio_rodadas` (proof elided · prova elidida)

> A fase de leitura chega ao início das rodadas com as pilhas canônicas.

```lean
theorem inicio_rodadas (f : List (List (ℕ × Bool))) (M : ℕ)
    (hM : ∀ k ≤ entradaL f, (rodada^[k] (inicial (entradaL f) f)).length ≤ M) :
    ∃ σ : Reg, ∃ N : ℕ, Runs N (Turing.initList mortesTM (codificaSoFormula f))
      (cfg .rod σ [] (pilhasIniciais f)) := …
```

**theorem** `Chain418.MortesS.NaoPolinomial.chain_cells_steps_bound_from` (proof elided · prova elidida)

> A cota de células também vale começando em qualquer registrador.

```lean
theorem chain_cells_steps_bound_from (n : ℕ) (σ₀ σ : Reg) {N : ℕ}
    (run : StateTransition.EvalsToInTime passo
      (cfg .rod σ₀ [] (pilhasIniciais (canonRaw n))) (some (cfgDepois (canonRaw n) (n + 1) σ)) N) :
    2 ^ n * (2 * (entradaL (canonRaw n) - (n + 1)) + 1) ≤
      entradaL (canonRaw n) * (2 * entradaL (canonRaw n) + 1) +
        relogioK * run.toEvalsTo.steps := …
```

**theorem** `Chain418.MortesS.NaoPolinomial.prefixo_rodadas_from` (proof elided · prova elidida)

> A execução prefixada começando em qualquer registrador.

```lean
theorem prefixo_rodadas_from (f : List (List (ℕ × Bool))) (M : ℕ)
    (hM : ∀ k ≤ entradaL f, (rodada^[k] (inicial (entradaL f) f)).length ≤ M) (σ₀ : Reg) :
    ∀ k ≤ entradaL f, ∃ σ : Reg, Runs (k * cRod M M (2 * entradaL f))
      (cfg .rod σ₀ [] (pilhasIniciais f)) (cfgDepois f k σ) := …
```

**theorem** `Chain418.MortesS.NaoPolinomial.chain_prefix_from_init` (proof elided · prova elidida)

> Um prefixo concreto desde `initList`, com a cota exponencial de células.

```lean
theorem chain_prefix_from_init (n : ℕ) :
    ∃ σ : Reg, ∃ run : StateTransition.EvalsTo passo
      (Turing.initList mortesTM (codificaSoFormula (canonRaw n)))
      (some (cfgDepois (canonRaw n) (n + 1) σ)),
      2 ^ n * (2 * (entradaL (canonRaw n) - (n + 1)) + 1) ≤
        entradaL (canonRaw n) * (2 * entradaL (canonRaw n) + 1) + relogioK * run.steps := …
```

**theorem** `Chain418.MortesS.NaoPolinomial.evalsTo_steps_le_of_halt` (proof elided · prova elidida)

> Qualquer prefixo de uma computação determinística é no máximo tão longo quanto uma parada.

```lean
theorem evalsTo_steps_le_of_halt {a b c : Cf}
    (pre : StateTransition.EvalsTo passo a (some c)) (stop : passo b = none)
    (run : StateTransition.EvalsTo passo a (some b)) : pre.steps ≤ run.steps := …
```

**theorem** `Chain418.MortesS.NaoPolinomial.chain_full_cells_steps_bound` (proof elided · prova elidida)

> A cota exponencial de células vale para toda execução completa até `haltList`.

```lean
theorem chain_full_cells_steps_bound (n : ℕ) (out : List Bool)
    (run : StateTransition.EvalsTo passo (Turing.initList mortesTM (codificaSoFormula (canonRaw n)))
      (some (Turing.haltList mortesTM out))) :
    2 ^ n * (2 * (entradaL (canonRaw n) - (n + 1)) + 1) ≤
      entradaL (canonRaw n) * (2 * entradaL (canonRaw n) + 1) + relogioK * run.steps := …
```

**theorem** `Chain418.MortesS.NaoPolinomial.polynomial_small` (proof elided · prova elidida)

> Para todo polinômio `p` de coeficientes naturais, `p(n) = o(2^n)` quando `n → ∞`, em ℝ [KNOWN].

```lean
theorem polynomial_small (p : Polynomial ℕ) :
    (fun n : ℕ => ((p.eval n : ℕ) : ℝ)) =o[atTop] (fun n => (2 : ℝ) ^ n) := …
```

**theorem** `Chain418.MortesS.NaoPolinomial.polynomial_loses` (proof elided · prova elidida)

> Uma versão natural do domínio exponencial sobre polinômios.

```lean
theorem polynomial_loses (p : Polynomial ℕ) : ∃ m : ℕ, ∀ n ≥ m, p.eval n < 2 ^ n := …
```

**def** `Chain418.MortesS.NaoPolinomial.Q`

> O polinômio que majora o comprimento da fita.

```lean
def Q (n : ℕ) : ℕ := 24 * (n + 1) ^ 2
```

**def** `Chain418.MortesS.NaoPolinomial.qPoly`

```lean
noncomputable def qPoly : Polynomial ℕ := Polynomial.C 24 * (Polynomial.X + 1) ^ 2
```

**theorem** `Chain418.MortesS.NaoPolinomial.qPoly_eval` (proof elided · prova elidida)

```lean
@[simp] theorem qPoly_eval (n : ℕ) : qPoly.eval n = Q n := …
```

**def** `Chain418.MortesS.NaoPolinomial.bPoly`

> O custo inicial majorado por `Q(2Q+1)`.

```lean
noncomputable def bPoly : Polynomial ℕ := qPoly * (2 * qPoly + 1)
```

**theorem** `Chain418.MortesS.NaoPolinomial.bPoly_eval` (proof elided · prova elidida)

```lean
@[simp] theorem bPoly_eval (n : ℕ) : bPoly.eval n = Q n * (2 * Q n + 1) := …
```

**def** `Chain418.MortesS.NaoPolinomial.totalPoly`

> O polinômio que tem de dominar `2^n` para contradizer o relógio.

```lean
noncomputable def totalPoly (p : Polynomial ℕ) : Polynomial ℕ :=
  bPoly + Polynomial.C relogioK * p.comp qPoly
```

**theorem** `Chain418.MortesS.NaoPolinomial.totalPoly_eval` (proof elided · prova elidida)

```lean
@[simp] theorem totalPoly_eval (p : Polynomial ℕ) (n : ℕ) :
    (totalPoly p).eval n = Q n * (2 * Q n + 1) + relogioK * p.eval (Q n) := …
```

**theorem** `Chain418.MortesS.NaoPolinomial.no_polynomial_clock` (proof elided · prova elidida)

> Para a máquina fixa `mortesTM`, que escreve `algo f`, nenhum polinômio `p` dá, para toda `f`, a saída em
> tempo `≤ p(|codificaSoFormula f|)` [REAL]. A cota é desta máquina; SAT em geral segue [OPEN].

```lean
theorem no_polynomial_clock (p : Polynomial ℕ) :
    ¬ (∀ f : List (List (ℕ × Bool)),
      Nonempty (Turing.TM2OutputsInTime mortesTM (codificaSoFormula f)
        (some (codificaSaida (algo f))) (p.eval (codificaSoFormula f).length))) := …
```

**def** `Chain418.MortesS.NaoPolinomial.mortesAux`

> A apresentação da máquina de mortes com alfabetos identidade.

```lean
def mortesAux : Turing.TM2ComputableAux Simbolo Bool where
  tm := mortesTM
  inputAlphabet := Equiv.refl _
  outputAlphabet := Equiv.refl _
```

**theorem** `Chain418.MortesS.NaoPolinomial.mortesAux_nao_polinomial` (proof elided · prova elidida)

> A apresentação fixa `mortesAux` não admite relógio polinomial.

```lean
theorem mortesAux_nao_polinomial :
    ¬ ∃ M : Turing.TM2ComputableInPolyTime codificaSoFormula codificaSaida algo,
      M.toTM2ComputableAux = mortesAux := …
```

**def** `Chain418.MortesS.NaoPolinomial.MortesTMPolyTime`

> O tipo de relógios polinomiais na apresentação fixa da máquina de mortes.

```lean
def MortesTMPolyTime := { M : Turing.TM2ComputableInPolyTime codificaSoFormula codificaSaida algo //
  M.toTM2ComputableAux = mortesAux }
```

**theorem** `Chain418.MortesS.NaoPolinomial.mortesTM_nao_polinomial` (proof elided · prova elidida)

> Não há `M : TM2ComputableInPolyTime codificaSoFormula codificaSaida algo` cuja máquina seja `mortesAux` (a
> `mortesTM` com alfabetos identidade) [REAL]. Elimina esta rota; SAT em geral segue [OPEN].

```lean
theorem mortesTM_nao_polinomial : ¬ Nonempty MortesTMPolyTime := …
```

