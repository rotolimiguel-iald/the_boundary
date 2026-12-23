<!-- LEITURA · gerado por tools/custodia_g1/leitura_ia.py; não editar · selo v419 -->
# The statements of the kernel · os enunciados do kernel — part 163 of 179 · parte 163 de 179

Every declaration of every module: its docstring and its STATEMENT, with the proof elided (`:= …`). The kernel proves; here you read what it proves. Textual reading of the .lean sources (the audited list is the proof manifest). · Cada declaração com a docstring e o enunciado; a prova elidida.

- previous · anterior: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_162.md · next · seguinte: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_164.md · the guide · o guia: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/LEIA_PRIMEIRO.md

---

### `TGLExt.Escolha418.Relay` · v419 · 69 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Escolha418/Relay.lean)

> # O meio entre os triângulos abertos
>
> Um meio é uma lista `S` de letras. Ocupá-lo é escolher uma face para cada letra (`ocup S`,
> `2 ^ |S|` ocupações). Ocupado o meio por `τ`, a fórmula se reduz (`reduz τ f`: saem as
> cláusulas já cumpridas e as faces negadas) e as faces ocupadas ficam inscritas como cláusulas
> de um lado (`comMeio τ f`).
>
> * `no_meio_ocupado_as_leituras_coincidem`: para a palavra que concorda com `τ`, ler `f` e ler
>   `reduz τ f` é o mesmo.
> * `com_o_meio`: `comMeio τ f` tem Nome ⇔ `f` tem Nome que concorda com `τ`.
> * `as_ocupacoes_sao_duas_a_s`: `(ocup S).length = 2 ^ S.length`.
> * `a_decisao_pelo_meio`: `f` tem Nome ⇔ alguma ocupação do meio deixa fórmula com Nome.
> * `★ o_meio_que_abre_os_triangulos`: se toda ocupação do meio deixa só cláusulas de até dois
>   lados, então `f` não tem Nome ⇔ em cada uma das `2 ^ |S|` ocupações a cláusula vazia está
>   na sucessão de largura 2 de número `|g| + (2n+1)² + 1` (`g = comMeio τ f`).
>
> O que NÃO está aqui: que exista meio pequeno; a medida pela cauda projetada (restos distintos
> no corte), que pode ser muito menor que `2 ^ |S|`. O prazo conta sucessões, não passos de
> fita. `AFronteira` segue `[OPEN]`; sem sorry, sem axiom.

**def** `TGLExt.OMeioEntreOsTriangulos.Escolha418.concorda`

> A palavra `w` concorda com a ocupação `τ`.

```lean
def concorda (w : List Bool) (τ : Cl) : Prop := ∀ p ∈ τ, w[p.1]? = some p.2
```

**def** `TGLExt.OMeioEntreOsTriangulos.Escolha418.reduz`

> A fórmula com o meio ocupado por `τ`.

```lean
def reduz (τ : Cl) (f : Fm) : Fm :=
  (f.filter fun C => !(C.any fun p => decide (p ∈ τ))).map fun C =>
    C.filter fun p => !decide ((p.1, !p.2) ∈ τ)
```

**def** `TGLExt.OMeioEntreOsTriangulos.Escolha418.comMeio`

> A redução mais as faces ocupadas, inscritas como cláusulas de um lado.

```lean
def comMeio (τ : Cl) (f : Fm) : Fm := reduz τ f ++ τ.map fun p => [p]
```

**def** `TGLExt.OMeioEntreOsTriangulos.Escolha418.ocup`

> As ocupações do meio `S`.

```lean
def ocup : List ℕ → List Cl
  | [] => [[]]
  | i :: S => ((ocup S).map fun τ => (i, true) :: τ) ++ ((ocup S).map fun τ => (i, false) :: τ)
```

**theorem** `TGLExt.OMeioEntreOsTriangulos.Escolha418.as_ocupacoes_sao_duas_a_s`

```lean
theorem as_ocupacoes_sao_duas_a_s : ∀ S : List ℕ, (ocup S).length = 2 ^ S.length
  | [] => rfl
  | i :: S => by
      show (((ocup S).map fun τ => (i, true) :: τ) ++
        ((ocup S).map fun τ => (i, false) :: τ)).length = 2 ^ (S.length + 1)
      rw [List.length_append, List.length_map, List.length_map, as_ocupacoes_sao_duas_a_s S,
        Nat.pow_succ]
      omega
```

**theorem** `TGLExt.OMeioEntreOsTriangulos.Escolha418.as_letras_da_ocupacao` (proof elided · prova elidida)

```lean
theorem as_letras_da_ocupacao : ∀ S : List ℕ, ∀ τ ∈ ocup S, ∀ p ∈ τ, p.1 ∈ S
  | [] => by
      intro τ hτ p hp
      rw [List.mem_singleton.mp hτ] at hp
      cases hp
  | i :: S => by
      intro τ hτ p hp
      have hτ' : τ ∈ ((ocup S).map fun τ => (i, true) :: τ) ++
          ((ocup S).map fun τ => (i, false) :: τ) := …
```

**theorem** `TGLExt.OMeioEntreOsTriangulos.Escolha418.ha_ocupacao` (proof elided · prova elidida)

> Toda palavra longa o bastante concorda com uma ocupação.

```lean
theorem ha_ocupacao (w : List Bool) :
    ∀ S : List ℕ, (∀ i ∈ S, i < w.length) → ∃ τ, τ ∈ ocup S ∧ concorda w τ
  | [], _ => ⟨[], List.mem_singleton.mpr rfl, fun p hp => by cases hp⟩
  | i :: S, hS => by
      obtain ⟨τ', hτ', hc⟩ := …
```

**theorem** `TGLExt.OMeioEntreOsTriangulos.Escolha418.nao_as_duas_faces` (proof elided · prova elidida)

```lean
theorem nao_as_duas_faces (w : List Bool) (i : ℕ) (b : Bool) (h1 : w[i]? = some b)
    (h2 : w[i]? = some (!b)) : False := …
```

**theorem** `TGLExt.OMeioEntreOsTriangulos.Escolha418.no_meio_ocupado_as_leituras_coincidem` (proof elided · prova elidida)

> ★ No meio ocupado as leituras coincidem.

```lean
theorem no_meio_ocupado_as_leituras_coincidem (τ : Cl) (f : Fm) (w : List Bool)
    (hc : concorda w τ) :
    verificaNaFita f w = true ↔ verificaNaFita (reduz τ f) w = true := …
```

**theorem** `TGLExt.OMeioEntreOsTriangulos.Escolha418.com_o_meio` (proof elided · prova elidida)

> A fórmula com o meio tem Nome ⇔ a fórmula tem Nome que concorda com o meio.

```lean
theorem com_o_meio (τ : Cl) (f : Fm) :
    satisfazivel (comMeio τ f) ↔ ∃ w, concorda w τ ∧ verificaNaFita f w = true := …
```

**theorem** `TGLExt.OMeioEntreOsTriangulos.Escolha418.a_letra_fica` (proof elided · prova elidida)

```lean
theorem a_letra_fica (w l : List Bool) (i : ℕ) (b : Bool) (h : w[i]? = some b) :
    (w ++ l)[i]? = some b := …
```

**theorem** `TGLExt.OMeioEntreOsTriangulos.Escolha418.a_palavra_alongada_ainda_le` (proof elided · prova elidida)

```lean
theorem a_palavra_alongada_ainda_le (f : Fm) (w l : List Bool)
    (h : verificaNaFita f w = true) : verificaNaFita f (w ++ l) = true := …
```

**theorem** `TGLExt.OMeioEntreOsTriangulos.Escolha418.a_decisao_pelo_meio` (proof elided · prova elidida)

> A decisão pelo meio.

```lean
theorem a_decisao_pelo_meio (n : ℕ) (S : List ℕ) (f : Fm) (hS : ∀ i ∈ S, i < n) :
    satisfazivel f ↔ ∃ τ, τ ∈ ocup S ∧ satisfazivel (comMeio τ f) := …
```

**theorem** `TGLExt.OMeioEntreOsTriangulos.Escolha418.as_letras_da_reducao` (proof elided · prova elidida)

```lean
theorem as_letras_da_reducao (τ : Cl) (f : Fm) (n : ℕ)
    (hlim : ∀ C ∈ f, ∀ p ∈ C, p.1 < n) : ∀ C ∈ reduz τ f, ∀ p ∈ C, p.1 < n := …
```

**theorem** `TGLExt.OMeioEntreOsTriangulos.Escolha418.o_meio_que_abre_os_triangulos` (proof elided · prova elidida)

> ★ O meio que abre os triângulos.

```lean
theorem o_meio_que_abre_os_triangulos (n : ℕ) (S : List ℕ) (f : Fm)
    (hlim : ∀ C ∈ f, ∀ p ∈ C, p.1 < n) (hS : ∀ i ∈ S, i < n)
    (hab : ∀ τ ∈ ocup S, ∀ C ∈ reduz τ f, C.length ≤ 2) :
    ¬ satisfazivel f ↔ ∀ τ ∈ ocup S,
      ([] : Cl) ∈ sucK 2 n ((comMeio τ f).length + (2 * n + 1) ^ 2 + 1) (comMeio τ f) := …
```

**def** `TGLExt.OPesoEOGradienteNegativo.Escolha418.morre`

> A morte da letra `i`.

```lean
def morre (i : ℕ) (f : Fm) : Fm :=
  (f.filter fun C => !(C.any fun p => p.1 == i)) ++
    (f.filter fun C => decide ((i, true) ∈ C)).flatMap fun C =>
      (f.filter fun D => decide ((i, false) ∈ D)).map fun D => resolvente i C D
```

**theorem** `TGLExt.OPesoEOGradienteNegativo.Escolha418.a_morte_guarda_o_sinal` (proof elided · prova elidida)

> A morte guarda o sinal.

```lean
theorem a_morte_guarda_o_sinal (i : ℕ) (f : Fm) (w : List Bool)
    (h : verificaNaFita f w = true) : verificaNaFita (morre i f) w = true := …
```

**def** `TGLExt.OPesoEOGradienteNegativo.Escolha418.taut`

> Cláusula com as duas faces de uma letra.

```lean
def taut (C : Cl) : Bool := C.any fun p => decide ((p.1, !p.2) ∈ C)
```

**def** `TGLExt.OPesoEOGradienteNegativo.Escolha418.sub`

> `C` está contida em `D`.

```lean
def sub (C D : Cl) : Bool := C.all fun p => decide (p ∈ D)
```

**def** `TGLExt.OPesoEOGradienteNegativo.Escolha418.enxuga`

> Enxugar: sem tautologia, sem repetida, sem subsumida.

```lean
def enxuga (g : Fm) : Fm :=
  g.foldr (fun C acc =>
    if (taut C || acc.any fun E => sub E C) = true then acc
    else C :: acc.filter fun E => !sub C E) []
```

**def** `TGLExt.OPesoEOGradienteNegativo.Escolha418.peso`

```lean
def peso (g : Fm) : ℕ := (enxuga g).length
```

**def** `TGLExt.OPesoEOGradienteNegativo.Escolha418.pesoL`

```lean
def pesoL (g : Fm) : ℕ := ((enxuga g).map List.length).sum
```

**def** `TGLExt.OPesoEOGradienteNegativo.Escolha418.semDescida`

> Doze letras, vinte e quatro cláusulas de três lados.

```lean
def semDescida : Fm := …
```

**theorem** `TGLExt.OPesoEOGradienteNegativo.Escolha418.sem_descida_tem_nome` (proof elided · prova elidida)

```lean
theorem sem_descida_tem_nome :
    verificaNaFita semDescida (List.replicate 12 true) = true := …
```

**theorem** `TGLExt.OPesoEOGradienteNegativo.Escolha418.sem_descida_esta_enxuta` (proof elided · prova elidida)

```lean
theorem sem_descida_esta_enxuta : enxuga semDescida = semDescida := …
```

**theorem** `TGLExt.OPesoEOGradienteNegativo.Escolha418.em_sem_descida_toda_morte_sobe_o_peso` (proof elided · prova elidida)

> ★ Em `semDescida` toda morte sobe o peso, nas três contagens.

```lean
theorem em_sem_descida_toda_morte_sobe_o_peso :
    ∀ i, i < 12 →
      semDescida.length < (morre i semDescida).length ∧
      peso semDescida < peso (morre i semDescida) ∧
      pesoL semDescida < pesoL (morre i semDescida) := …
```

**theorem** `TGLExt.OPesoEOGradienteNegativo.Escolha418.ha_nome_onde_toda_morte_sobe_o_peso` (proof elided · prova elidida)

> ★ Há Nome onde toda morte sobe o peso.

```lean
theorem ha_nome_onde_toda_morte_sobe_o_peso :
    ¬ ∀ (n : ℕ) (f : Fm), (∀ i, i < n → peso f < peso (morre i f)) → ¬ satisfazivel f := …
```

**structure** `TGLExt.OTransporteDoDesenho.Escolha418.Transporte`

> Um transporte do desenho `f` ao desenho `g`.

```lean
structure Transporte (f g : Fm) where
  ergue : List Bool → List Bool
  ida : satisfazivel f → satisfazivel g
  volta : ∀ w, verificaNaFita g w = true → verificaNaFita f (ergue w) = true
```

**def** `TGLExt.OTransporteDoDesenho.Escolha418.Transporte.refl`

```lean
def Transporte.refl (f : Fm) : Transporte f f :=
  ⟨id, fun h => h, fun _ h => h⟩
```

**def** `TGLExt.OTransporteDoDesenho.Escolha418.Transporte.comp`

```lean
def Transporte.comp {f g h : Fm} (t1 : Transporte f g) (t2 : Transporte g h) :
    Transporte f h :=
  ⟨fun w => t1.ergue (t2.ergue w), fun hs => t2.ida (t1.ida hs),
    fun w hw => t1.volta _ (t2.volta w hw)⟩
```

**theorem** `TGLExt.OTransporteDoDesenho.Escolha418.o_transporte_guarda_o_sentido` (proof elided · prova elidida)

```lean
theorem o_transporte_guarda_o_sentido {f g : Fm} (t : Transporte f g) :
    satisfazivel f ↔ satisfazivel g := …
```

**theorem** `TGLExt.OTransporteDoDesenho.Escolha418.chegando_ao_vazio_a_palavra_ressuscita` (proof elided · prova elidida)

> ★ Chegando ao desenho vazio, a palavra ressuscita.

```lean
theorem chegando_ao_vazio_a_palavra_ressuscita {f : Fm} (t : Transporte f []) :
    verificaNaFita f (t.ergue []) = true := …
```

**theorem** `TGLExt.OTransporteDoDesenho.Escolha418.chegando_a_vazia_nao_ha_nome` (proof elided · prova elidida)

> ★ Chegando à cláusula vazia, não há Nome.

```lean
theorem chegando_a_vazia_nao_ha_nome {f g : Fm} (t : Transporte f g)
    (h : ([] : Cl) ∈ g) : ¬ satisfazivel f := …
```

**theorem** `TGLExt.OTransporteDoDesenho.Escolha418.do_maior_ao_menor` (proof elided · prova elidida)

```lean
theorem do_maior_ao_menor (f g : Fm) (w : List Bool)
    (hw : verificaNaFita (f ++ g) w = true) : verificaNaFita f w = true := …
```

**def** `TGLExt.OTransporteDoDesenho.Escolha418.daSeta`

> Inscrever uma seta é transporte.

```lean
def daSeta (f : Fm) (i : ℕ) (C D : Cl) (hC : C ∈ f) (hD : D ∈ f) :
    Transporte f (f ++ [resolvente i C D]) where
  ergue := id
  ida := by
    rintro ⟨w, hw⟩
    have hall := (ver_sse f w).mp hw
    refine ⟨w, (ver_sse _ w).mpr ?_⟩
    intro E hE
    rcases List.mem_append.mp hE with h | h
    · exact hall E h
    · rw [List.mem_singleton.mp h]
      exact o_resolvente_e_consequencia w i C D (hall C hC) (hall D hD)
  volta := fun w hw => do_maior_ao_menor f _ w hw
```

**def** `TGLExt.OTransporteDoDesenho.Escolha418.doPasso`

> Uma sucessão do fecho truncado é transporte.

```lean
def doPasso (k n : ℕ) (f : Fm) : Transporte f (passoK k n f) where
  ergue := id
  ida := fun ⟨w, hw⟩ => ⟨w, (o_passo_guarda_as_leituras k n f w).mpr hw⟩
  volta := fun w hw => (o_passo_guarda_as_leituras k n f w).mp hw
```

**theorem** `TGLExt.OTransporteDoDesenho.Escolha418.ha_palavra_justa` (proof elided · prova elidida)

> Fórmula com Nome sobre `n` letras tem Nome de exatamente `n` letras.

```lean
theorem ha_palavra_justa (n : ℕ) (f : Fm) (hlim : ∀ C ∈ f, ∀ p ∈ C, p.1 < n)
    (hs : satisfazivel f) : ∃ w : List Bool, w.length = n ∧ verificaNaFita f w = true := …
```

**def** `TGLExt.OTransporteDoDesenho.Escolha418.nomeia`

> As cláusulas que dão o Nome `n` à cláusula `D`: `n → D` e, para cada lado, `lado → n`.

```lean
def nomeia (n : ℕ) (D : Cl) : Fm :=
  ((n, false) :: D) :: D.map fun p => [(n, true), (p.1, !p.2)]
```

**theorem** `TGLExt.OTransporteDoDesenho.Escolha418.bool_ne` (proof elided · prova elidida)

```lean
theorem bool_ne (c d : Bool) (h : c ≠ d) : c = !d := …
```

**theorem** `TGLExt.OTransporteDoDesenho.Escolha418.a_nominacao_vai` (proof elided · prova elidida)

> A nominação conserva o sentido (ida).

```lean
theorem a_nominacao_vai (n : ℕ) (f : Fm) (D : Cl)
    (hlim : ∀ C ∈ f, ∀ p ∈ C, p.1 < n) (hD : ∀ p ∈ D, p.1 < n)
    (hs : satisfazivel f) : satisfazivel (f ++ nomeia n D) := …
```

**def** `TGLExt.OTransporteDoDesenho.Escolha418.daNominacao`

> ★ Dar Nome novo a uma cláusula é transporte; a palavra original ressuscita intacta.

```lean
def daNominacao (n : ℕ) (f : Fm) (D : Cl)
    (hlim : ∀ C ∈ f, ∀ p ∈ C, p.1 < n) (hD : ∀ p ∈ D, p.1 < n) :
    Transporte f (f ++ nomeia n D) where
  ergue := id
  ida := a_nominacao_vai n f D hlim hD
  volta := fun w hw => do_maior_ao_menor f _ w hw
```

**def** `TGLExt.OTransporteDoDesenho.Escolha418.relogio`

> O relógio de uma cadeia de desenhos: a soma dos pesos.

```lean
def relogio (cadeia : List Fm) : ℕ := (cadeia.map List.length).sum
```

**theorem** `TGLExt.OTransporteDoDesenho.Escolha418.o_relogio_cabe` (proof elided · prova elidida)

```lean
theorem o_relogio_cabe (P : ℕ) : ∀ cadeia : List Fm, (∀ g ∈ cadeia, g.length ≤ P) →
    relogio cadeia ≤ cadeia.length * P
  | [], _ => by simp [relogio]
  | g :: resto, h => by
      have ih := …
```

**theorem** `Relay418.as_model` (proof elided · prova elidida)

```lean
theorem as_model (f : Formula) (u : Bits) (h : verificaNaFita f u = true) :
    model f (readBits u) := …
```

**theorem** `Relay418.not_hit` (proof elided · prova elidida)

```lean
theorem not_hit (i : Nat) (b : Bool) (c : Clause) (x : Word)
    (h : litOK (put x i b) c ≠ true) : (i,b) ∉ c := …
```

**theorem** `Relay418.misses_tail` (proof elided · prova elidida)

```lean
theorem misses_tail (i : Nat) (b : Bool) (c : Clause) (x : Word)
    (h : litOK (put x i b) c ≠ true) (p : Nat × Bool) (hp : p ∈ tira i (!b) c) :
    x p.1 ≠ p.2 := …
```

**theorem** `Relay418.obstruction` (proof elided · prova elidida)

```lean
theorem obstruction (i : Nat) (b : Bool) (f : Formula) (x : Word)
    (a : model (morre i f) x) (h : ¬ model f (put x i b)) :
    ∃ c ∈ f, (i,!b) ∈ c ∧ litOK (put x i b) c ≠ true := …
```

**theorem** `Relay418.one_viable` (proof elided · prova elidida)

```lean
theorem one_viable (i : Nat) (f : Formula) (x : Word) (a : model (morre i f) x) :
    model f (put x i false) ∨ model f (put x i true) := …
```

**def** `Relay418.raiseLetter`

```lean
def raiseLetter (i : Nat) (f : Formula) (w : Bits) :=
  spell (unary f) (restore (post i f) (readBits w))
```

**theorem** `Relay418.back` (proof elided · prova elidida)

```lean
theorem back (i : Nat) (f : Formula) (w : Bits) (a : verificaNaFita (morre i f) w = true) :
    verificaNaFita f (raiseLetter i f w) = true := …
```

**def** `Relay418.byDeath`

```lean
def byDeath (i : Nat) (f : Formula) : Transporte f (morre i f) where
  ergue := raiseLetter i f
  ida := fun ⟨w,h⟩ => ⟨w,a_morte_guarda_o_sinal i f w h⟩
  volta := back i f
```

**theorem** `Relay418.death_iff` (proof elided · prova elidida)

```lean
theorem death_iff (i : Nat) (f : Formula) : satisfazivel f ↔ satisfazivel (morre i f) := …
```

**theorem** `Relay418.written_once` (proof elided · prova elidida)

```lean
theorem written_once (i : Nat) (f : Formula) (w : Bits) :
    (raiseLetter i f w).length = unary f := …
```

**theorem** `Relay418.untouched` (proof elided · prova elidida)

```lean
theorem untouched (i : Nat) (f : Formula) (w : Bits) (j : Nat)
    (h : j < unary f) (d : j ≠ i) :
    (raiseLetter i f w)[j]? = some (readBits w j) := …
```

**theorem** `Relay418.raw_again` (proof elided · prova elidida)

```lean
theorem raw_again :
    morre 0 [[(0,true),(0,false)]] = [[(0,false),(0,true)]] := …
```

**theorem** `Relay418.pass_up` (proof elided · prova elidida)

```lean
theorem pass_up (c d : Clause) (x : Word) (h : sub c d = true)
    (a : litOK x c = true) : litOK x d = true := …
```

**theorem** `Relay418.opposite` (proof elided · prova elidida)

```lean
theorem opposite (c : Clause) (x : Word) (a : taut c = true) : litOK x c = true := …
```

**def** `Relay418.addRow`

```lean
def addRow (c : Clause) (g : Formula) : Formula :=
  if (taut c || g.any fun d => sub d c) = true then g
  else c :: g.filter fun d => !sub c d
```

**theorem** `Relay418.add_cases` (proof elided · prova elidida)

```lean
theorem add_cases (c : Clause) (f : Formula) :
    enxuga (c::f) = addRow c (enxuga f) := …
```

**theorem** `Relay418.insertion` (proof elided · prova elidida)

```lean
theorem insertion (c : Clause) (g : Formula) (x : Word) :
    model (addRow c g) x ↔ litOK x c = true ∧ model g x := …
```

**theorem** `Relay418.cleaned` (proof elided · prova elidida)

```lean
theorem cleaned (f : Formula) (x : Word) : model (enxuga f) x ↔ model f x := …
```

**theorem** `Relay418.survivor` (proof elided · prova elidida)

```lean
theorem survivor (f : Formula) (c : Clause) (h : c ∈ enxuga f) :
    c ∈ f ∧ taut c = false := …
```

**def** `Relay418.byClean`

```lean
def byClean (f : Formula) : Transporte f (enxuga f) where
  ergue w := spell (unary f) (readBits w)
  ida := fun ⟨_w,t⟩ => ⟨_,spelling _ _ _ (bound_index _) ((cleaned _ _).mpr (as_model _ _ t))⟩
  volta := fun _w t => spelling _ _ _ (bound_index _) ((cleaned _ _).mp (as_model _ _ t))
```

**def** `Relay418.retire`

```lean
def retire (i : Nat) (f : Formula) := enxuga (morre i f)
```

**def** `Relay418.byRetire`

```lean
def byRetire (i : Nat) (f : Formula) : Transporte f (retire i f) :=
  (byDeath i f).comp (byClean _)
```

**def** `Relay418.freshRows`

```lean
def freshRows (f : Formula) := ∀ c ∈ f, taut c = false
```

**theorem** `Relay418.after_clean` (proof elided · prova elidida)

```lean
theorem after_clean (f : Formula) : freshRows (enxuga f) := …
```

**theorem** `Relay418.no_return` (proof elided · prova elidida)

```lean
theorem no_return (c : Clause) (i : Nat) (b : Bool) (hc : taut c = false)
    (u : (i,b) ∈ c) (p : Nat × Bool) (h : p ∈ tira i b c) : p ∈ c ∧ p.1 ≠ i := …
```

**theorem** `Relay418.decreases_support` (proof elided · prova elidida)

```lean
theorem decreases_support (f : Formula) (i : Nat) (hf : freshRows f)
    (c : Clause) (hc : c ∈ retire i f) (p : Nat × Bool) (hp : p ∈ c) :
    p.1 ≠ i ∧ ∃ d ∈ f, p ∈ d := …
```

### `TGLExt.Espelho418.ALeituraAntecipadaDoTraco` · v419 · 10 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Espelho418/ALeituraAntecipadaDoTraco.lean)

> # A leitura antecipada só vê o traço
>
> Leitura [ONTO]: Resta transportar essa propriedade de leitura antecipada
> para o traço dependente de uma fórmula arbitrária, sem enumerar suas atribuições. A sonda de
> peso fixo ainda não realiza essa seleção por si mesma que é o destaque do gradiente negativo.
>
> Apoia-se em `Espelho418.EspelhamentoNoKernel` (`after_both_readings`, `same_clock`, `discriminant`).
>
> `leitura ρ` é a leitura dupla de uma matriz de dois níveis: a leitura pelos cantos (`leituraDe
> projPlus`), indexada em `H4`, seguida do espelho.
>
> * `a_leitura_e_o_traco`: `leitura ρ = (tr ρ / 2) Ω`.
> * `★ a_leitura_antecipada_so_ve_o_traco`: duas entradas têm a mesma leitura se e somente se
>   têm o mesmo traço. A leitura antecipada fatora pelo traço, e nada mais passa.
> * `★ a_sonda_de_peso_fixo_nao_le_a_formula`: se o traço da entrada é o mesmo para toda fórmula,
>   a leitura é a mesma para toda fórmula.
> * `entrada φ β k`: a matriz de dois níveis `(S/2)·I`, com `S = signalSum φ β k`; o seu traço é
>   o traço de `k` passos da fórmula (`o_traco_da_entrada_e_o_do_passo`). Ela existe para toda
>   fórmula.
> * `★ a_leitura_antecipada_do_traco_da_formula`: com `n ln 2 < k (−ln (1 − β))`, toda entrada
>   com o traço dos `k` passos da fórmula é lida já como `(S/2) Ω`, e a fórmula tem Nome se e
>   somente se `1 ≤ S`.
> * `★ a_entrada_da_formula_separa`: nesse prazo, a leitura da entrada de uma fórmula com Nome é
>   diferente da leitura da entrada de uma fórmula sem Nome.
>
> ## O que isto não prova (a parede, desenhada)
>
> O transporte está feito como identidade: a leitura antecipada do traço dependente da fórmula
> decide, sem espera. Mas a leitura só vê o traço, e o traço que decide é o número
> `S = ∑ₓ (1 − β)^(k · custoCNF φ x)`, que está definido como soma sobre todas as leituras. Nenhum
> teorema aqui produz a entrada, nem esse número com margem, em relógio polinomial a partir só da
> fórmula. Esse custo de produção é exatamente o que segue [OPEN]; `AFronteira` não se move.

**def** `TGLExt.ALeituraAntecipadaDoTraco.leitura`

> A leitura dupla: pelos cantos, indexada em `H4`, e depois o espelho.

```lean
def leitura (ρ : M) : H4 := readMirror (lift2 (leituraDe projPlus ρ))
```

**theorem** `TGLExt.ALeituraAntecipadaDoTraco.a_leitura_e_o_traco` (proof elided · prova elidida)

```lean
theorem a_leitura_e_o_traco (ρ : M) : leitura ρ = (ρ.trace / 2) • Ω := …
```

**theorem** `TGLExt.ALeituraAntecipadaDoTraco.omega_nao_e_nulo` (proof elided · prova elidida)

```lean
theorem omega_nao_e_nulo : (Ω : H4) ≠ 0 := …
```

**theorem** `TGLExt.ALeituraAntecipadaDoTraco.a_leitura_antecipada_so_ve_o_traco` (proof elided · prova elidida)

> ★ A leitura antecipada só vê o traço.

```lean
theorem a_leitura_antecipada_so_ve_o_traco (ρ σ : M) :
    leitura ρ = leitura σ ↔ ρ.trace = σ.trace := …
```

**theorem** `TGLExt.ALeituraAntecipadaDoTraco.a_sonda_de_peso_fixo_nao_le_a_formula` (proof elided · prova elidida)

> ★ A sonda de peso fixo não lê a fórmula.

```lean
theorem a_sonda_de_peso_fixo_nao_le_a_formula {n : ℕ} (A : CNF n → M) (c : ℂ)
    (h : ∀ φ, (A φ).trace = c) (φ ψ : CNF n) : leitura (A φ) = leitura (A ψ) := …
```

**def** `TGLExt.ALeituraAntecipadaDoTraco.entrada`

> A entrada de dois níveis cujo traço é a soma lida da fórmula.

```lean
def entrada {n : ℕ} (φ : CNF n) (β : ℝ) (k : ℕ) : M :=
  (((signalSum φ β k : ℝ) : ℂ) / 2) • (1 : M)
```

**theorem** `TGLExt.ALeituraAntecipadaDoTraco.o_traco_da_entrada` (proof elided · prova elidida)

```lean
theorem o_traco_da_entrada {n : ℕ} (φ : CNF n) (β : ℝ) (k : ℕ) :
    (entrada φ β k).trace = ((signalSum φ β k : ℝ) : ℂ) := …
```

**theorem** `TGLExt.ALeituraAntecipadaDoTraco.o_traco_da_entrada_e_o_do_passo` (proof elided · prova elidida)

```lean
theorem o_traco_da_entrada_e_o_do_passo {n : ℕ} (φ : CNF n) (β : ℝ) (hb : 0 ≤ β) (k : ℕ) :
    (entrada φ β k).trace = ((passoDaFormula β φ)^[k] 1).trace := …
```

**theorem** `TGLExt.ALeituraAntecipadaDoTraco.a_leitura_antecipada_do_traco_da_formula` (proof elided · prova elidida)

> ★ A leitura antecipada do traço dependente da fórmula lê o sentido, sem espera.

```lean
theorem a_leitura_antecipada_do_traco_da_formula (n : ℕ) (β : ℝ) (hb : 0 ≤ β) (h1 : β < 1)
    (k : ℕ) (hk : (n : ℝ) * Real.log 2 < (k : ℝ) * (-Real.log (1 - β))) (φ : CNF n) (ρ : M)
    (hρ : ρ.trace = ((passoDaFormula β φ)^[k] 1).trace) :
    leitura ρ = (((signalSum φ β k : ℝ) : ℂ) / 2) • Ω ∧ (SAT φ ↔ 1 ≤ signalSum φ β k) := …
```

**theorem** `TGLExt.ALeituraAntecipadaDoTraco.a_entrada_da_formula_separa` (proof elided · prova elidida)

> ★ No prazo, a entrada da fórmula com Nome e a da fórmula sem Nome são lidas como distintas.

```lean
theorem a_entrada_da_formula_separa (n : ℕ) (β : ℝ) (hb : 0 ≤ β) (h1 : β < 1) (k : ℕ)
    (hk : (n : ℝ) * Real.log 2 < (k : ℝ) * (-Real.log (1 - β))) (φ ψ : CNF n)
    (hφ : SAT φ) (hψ : ¬ SAT ψ) :
    leitura (entrada φ β k) ≠ leitura (entrada ψ β k) := …
```

### `TGLExt.Existencia418.AllOrders` · v419 · 6 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Existencia418/AllOrders.lean)

**def** `Exist418.completeDB`

```lean
def completeDB (n : Nat) (d : DB) : Prop :=
  ∀ a < n, ∀ b < n, a ≠ b → ∃ c ∈ d, a ∈ c.scope ∧ b ∈ c.scope
```

**theorem** `Exist418.complete_db` (proof elided · prova elidida)

```lean
theorem complete_db (n : Nat) (f : Formula) (h : clique n f) :
    completeDB n (f.map encode) := …
```

**theorem** `Exist418.complete_out` (proof elided · prova elidida)

```lean
theorem complete_out (n i : Nat) (d : DB) (hi : n ≤ i) (h : completeDB n d) :
    completeDB n (step i d) := …
```

**theorem** `Exist418.all_orders` (proof elided · prova elidida)

```lean
theorem all_orders (n : Nat) (d : DB) (s : List Nat) (h : completeDB n d)
    (schedule_live : ∃ j ∈ s, j < n) : 2^(n-1) ≤ volume s d := …
```

**theorem** `Exist418.cost_floor` (proof elided · prova elidida)

```lean
theorem cost_floor (f : Formula) :
    volume (both f) (f.map encode) ≤ pairedCost f := …
```

**theorem** `Exist418.paired_exponential` (proof elided · prova elidida)

```lean
theorem paired_exponential (n : Nat) (h : 2 ≤ n) :
    finiteSAT (dense n) ∧ unary (dense n) ≤ n*n*(2*n+1) ∧
    2^(n-1) ≤ pairedCost (dense n) := …
```

### `TGLExt.Existencia418.Chain` · v419 · 38 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Existencia418/Chain.lean)

> Exponentially many prime implicates for the actual opposite-pivot operator.
>     The input is satisfiable. The lower bound applies to explicit support
>     enumeration, even when implications subsumed by smaller ones are dropped.

**abbrev** `Chain418.Row`

```lean
abbrev Row := List (ℕ × Bool)
```

**abbrev** `Chain418.Formula`

```lean
abbrev Formula := List Row
```

**def** `Chain418.dim`

```lean
def dim (n : ℕ) := 3*n+1
```

**def** `Chain418.x`

```lean
def x (n i : ℕ) := 3*n-i
```

**def** `Chain418.side`

```lean
def side (n i : ℕ) (s : Bool) := 3*n-(n+1+2*i+s.toNat)
```

**def** `Chain418.edge`

```lean
def edge (n i : ℕ) (s : Bool) : Row := [(x n i,false),(side n i s,true),(x n (i+1),true)]
```

**def** `Chain418.chain`

```lean
def chain (n : ℕ) : Formula :=
  [(x n 0,true)] :: [(x n n,false)] ::
    (List.range n).flatMap (fun i => [edge n i false,edge n i true])
```

**def** `Chain418.stage`

```lean
def stage (n t : ℕ) := sucK (2*dim n) (dim n) t (chain n)
```

**theorem** `Chain418.inside` (proof elided · prova elidida)

```lean
theorem inside {n i : ℕ} (_h : i < n) (s : Bool) : side n i s < dim n := …
```

**theorem** `Chain418.x_inside` (proof elided · prova elidida)

```lean
theorem x_inside (n j : ℕ) : x n j < dim n := …
```

**theorem** `Chain418.disjoint` (proof elided · prova elidida)

```lean
theorem disjoint {n i t : ℕ} (hi : i < n) (ht : t ≤ n) (s : Bool) :
    side n i s < x n t := …
```

**theorem** `Chain418.side_eq` (proof elided · prova elidida)

```lean
theorem side_eq {n i j : ℕ} {s t : Bool} (hi : i < n) (hj : j < n) :
    side n i s = side n j t ↔ i = j ∧ s = t := …
```

**theorem** `Chain418.rows` (proof elided · prova elidida)

```lean
theorem rows (n : ℕ) (c : Row) :
    c ∈ chain n ↔ c = [(x n 0,true)] ∨ c = [(x n n,false)] ∨
      ∃ i < n, ∃ s : Bool, c = edge n i s := …
```

**theorem** `Chain418.bounded` (proof elided · prova elidida)

```lean
theorem bounded (n : ℕ) : ∀ c ∈ chain n, ∀ p ∈ c, p.1 < dim n := …
```

**theorem** `Chain418.original` (proof elided · prova elidida)

```lean
theorem original {n t : ℕ} {c : Row} (hc : c ∈ chain n) : c ∈ stage n t := …
```

**theorem** `Chain418.resolve_at` (proof elided · prova elidida)

```lean
theorem resolve_at {n t i : ℕ} {c d : Row} (hi : i < dim n)
    (hc : c ∈ stage n t) (hd : d ∈ chain n)
    (hp : (i,true) ∈ c) (hm : (i,false) ∈ d)
    (hcl : ∀ p ∈ c, p.1 ≤ i) (hdl : ∀ p ∈ d, p.1 ≤ i) :
    resolvente i c d ∈ stage n (t+1) := …
```

**theorem** `Chain418.remove_iff` (proof elided · prova elidida)

```lean
theorem remove_iff (i : ℕ) (b : Bool) (c : Row) (p : ℕ × Bool) :
    p ∈ tira i b c ↔ p ∈ c ∧ p ≠ (i,b) := …
```

**def** `Chain418.picks`

```lean
def picks (n t : ℕ) (choice : ℕ → Bool) (p : ℕ × Bool) : Prop :=
  ∃ j < t, p = (side n j (choice j),true)
```

**theorem** `Chain418.different` (proof elided · prova elidida)

```lean
theorem different {n t : ℕ} {choice : ℕ → Bool} {p : ℕ × Bool}
    (ht : t ≤ n) (h : picks n t choice p) : p ≠ (x n t,true) := …
```

**theorem** `Chain418.path_max` (proof elided · prova elidida)

```lean
theorem path_max {n t : ℕ} {choice : ℕ → Bool} {c : Row} (ht : t ≤ n)
    (h : ∀ p, p ∈ c ↔ p = (x n t,true) ∨ picks n t choice p) :
    ∀ p ∈ c, p.1 ≤ x n t := …
```

**theorem** `Chain418.edge_max` (proof elided · prova elidida)

```lean
theorem edge_max {n t : ℕ} (ht : t < n) (s : Bool) :
    ∀ p ∈ edge n t s, p.1 ≤ x n t := …
```

**theorem** `Chain418.path` (proof elided · prova elidida)

```lean
theorem path (n : ℕ) (choice : ℕ → Bool) (t : ℕ) (ht : t ≤ n) :
    ∃ c ∈ stage n t, ∀ p, p ∈ c ↔ p = (x n t,true) ∨ picks n t choice p := …
```

**def** `Chain418.selects`

```lean
def selects (n : ℕ) (choice : ℕ → Bool) (c : Row) : Prop :=
  ∀ p, p ∈ c ↔ picks n n choice p
```

**theorem** `Chain418.final_row` (proof elided · prova elidida)

```lean
theorem final_row (n : ℕ) (choice : ℕ → Bool) :
    ∃ c ∈ stage n (n+1), selects n choice c := …
```

**def** `Chain418.implicate`

```lean
def implicate (n : ℕ) (c : Row) : Prop :=
  ∀ w, verificaNaFita (chain n) w = true → cumpre w c = true
```

**theorem** `Chain418.valid` (proof elided · prova elidida)

```lean
theorem valid {n t : ℕ} {c : Row} (hc : c ∈ stage n t) : implicate n c := …
```

**def** `Chain418.bit`

```lean
def bit (n k i : ℕ) : Bool :=
  decide (x n k ≤ i ∨ i = side n k false ∨ i = side n k true)
```

**def** `Chain418.witness`

```lean
def witness (n k : ℕ) : List Bool := List.ofFn fun i : Fin (dim n) => bit n k i.val
```

**theorem** `Chain418.read_at` (proof elided · prova elidida)

```lean
theorem read_at {n k i : ℕ} (hi : i < dim n) :
    (witness n k)[i]? = some (bit n k i) := …
```

**theorem** `Chain418.cut_model` (proof elided · prova elidida)

```lean
theorem cut_model {n k : ℕ} (hk : k < n) :
    verificaNaFita (chain n) (witness n k) = true := …
```

**theorem** `Chain418.prime_minimal` (proof elided · prova elidida)

```lean
theorem prime_minimal {n : ℕ} {choice : ℕ → Bool} {c d : Row}
    (hc : selects n choice c) (sub : d ⊆ c) (hd : implicate n d) : c ⊆ d := …
```

**theorem** `Chain418.input_sat` (proof elided · prova elidida)

```lean
theorem input_sat {n : ℕ} (hn : 0 < n) : satisfazivel (chain n) := …
```

**theorem** `Chain418.all_positive` (proof elided · prova elidida)

```lean
theorem all_positive {n : ℕ} {choice : ℕ → Bool} {c : Row}
    (h : selects n choice c) (p : ℕ × Bool) (hp : p ∈ c) : p.2 = true := …
```

**theorem** `Chain418.distinguish` (proof elided · prova elidida)

```lean
theorem distinguish {n : ℕ} {choice y : ℕ → Bool} {c : Row}
    (hx : selects n choice c) (hy : selects n y c) {j : ℕ} (hj : j < n) :
    choice j = y j := …
```

**def** `Chain418.extend`

```lean
def extend {n : ℕ} (u : Fin n → Bool) (j : ℕ) :=
  if h : j < n then u ⟨j,h⟩ else false
```

**def** `Chain418.prime`

```lean
def prime (n : ℕ) (c : Row) : Prop :=
  implicate n c ∧ (∀ p ∈ c, p.2 = true) ∧
    (∀ d : Row, d ⊆ c → implicate n d → c ⊆ d)
```

**theorem** `Chain418.exponential` (proof elided · prova elidida)

```lean
theorem exponential {n : ℕ} {book : Formula}
    (h : ∀ c ∈ stage n (n+1), ∃ d ∈ book, d ⊆ c ∧ implicate n d) :
    ∃ key : (Fin n → Bool) → ↥book.toFinset,
      Function.Injective key ∧ (∀ u, prime n (key u).val) ∧
      2^n ≤ book.toFinset.card := …
```

**theorem** `Chain418.actual_round` (proof elided · prova elidida)

```lean
theorem actual_round (n : ℕ) : 2^n ≤ (stage n (n+1)).toFinset.card := …
```

### `TGLExt.Existencia418.ChainCore` · v419 · 57 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Existencia418/ChainCore.lean)

> Standalone counterpart of the PR rule, with last-occurrence deduplication.
>     No imports from mathlib; the indexing set is the Boolean n-cube.

**abbrev** `ChainCore418.Row`

```lean
abbrev Row := List (Nat × Bool)
```

**abbrev** `ChainCore418.Formula`

```lean
abbrev Formula := List Row
```

**def** `ChainCore418.trim`

```lean
def trim : Row → Row
 | [] => []
 | p :: t => if p ∈ t then trim t else p :: trim t
```

**theorem** `ChainCore418.trim_len` (proof elided · prova elidida)

```lean
theorem trim_len (c : Row) : (trim c).length ≤ c.length := …
```

**theorem** `ChainCore418.trim_mem` (proof elided · prova elidida)

```lean
theorem trim_mem {p : Nat × Bool} {c : Row} : p ∈ trim c ↔ p ∈ c := …
```

**def** `ChainCore418.cumpre`

```lean
def cumpre (w : List Bool) (c : Row) : Bool :=
  c.any fun p => (w[p.1]? == some p.2)
```

**def** `ChainCore418.verificaNaFita`

```lean
def verificaNaFita (f : Formula) (w : List Bool) : Bool := f.all (cumpre w)
```

**def** `ChainCore418.satisfazivel`

```lean
def satisfazivel (f : Formula) : Prop := ∃ w, verificaNaFita f w = true
```

**def** `ChainCore418.tira`

```lean
def tira (i : Nat) (b : Bool) (C : Cl) : Cl := C.filter fun p => !(p.1 == i && p.2 == b)
```

**def** `ChainCore418.resolvente`

> O resolvente de `C` e `D` na letra `i`, sem letra repetida.

```lean
def resolvente (i : Nat) (C D : Cl) : Cl := trim (tira i true C ++ tira i false D)
```

**theorem** `ChainCore418.o_resolvente_e_consequencia` (proof elided · prova elidida)

> ★ O resolvente é consequência.

```lean
theorem o_resolvente_e_consequencia (w : List Bool) (i : Nat) (C D : Cl)
    (hC : cumpre w C = true) (hD : cumpre w D = true) :
    cumpre w (resolvente i C D) = true := …
```

**theorem** `ChainCore418.a_largura_do_resolvente` (proof elided · prova elidida)

```lean
theorem a_largura_do_resolvente (i : Nat) (C D : Cl) :
    (resolvente i C D).length ≤ C.length + D.length := …
```

**def** `ChainCore418.resolventes`

> Todos os resolventes, nas letras de `0` a `n − 1`: a seta só se faz entre uma cláusula
> que traz a letra `i` afirmada e outra que a traz negada, e só quando `i` é o último posto
> das duas (a sucessão segue a ordem dos postos).

```lean
def resolventes (n : Nat) (f : Fm) : Fm :=
  (List.range n).flatMap fun i =>
    (f.filter fun C => decide ((i, true) ∈ C ∧ ∀ p ∈ C, p.1 ≤ i)).flatMap fun C =>
      (f.filter fun D => decide ((i, false) ∈ D ∧ ∀ p ∈ D, p.1 ≤ i)).map fun D =>
        resolvente i C D
```

**def** `ChainCore418.passoK`

> Uma sucessão do fecho truncado em largura `k`.

```lean
def passoK (k n : Nat) (f : Fm) : Fm :=
  f ++ (resolventes n f).filter fun C => decide (C.length ≤ k)
```

**theorem** `ChainCore418.ver_sse` (proof elided · prova elidida)

```lean
theorem ver_sse (f : Fm) (w : List Bool) :
    verificaNaFita f w = true ↔ ∀ C ∈ f, cumpre w C = true := …
```

**theorem** `ChainCore418.mem_resolventes` (proof elided · prova elidida)

```lean
theorem mem_resolventes (n : Nat) (f : Fm) (E : Cl) (h : E ∈ resolventes n f) :
    ∃ i C D, C ∈ f ∧ D ∈ f ∧ E = resolvente i C D := …
```

**theorem** `ChainCore418.o_passo_guarda_as_leituras` (proof elided · prova elidida)

> Uma sucessão não ganha nem perde leitura.

```lean
theorem o_passo_guarda_as_leituras (k n : Nat) (f : Fm) (w : List Bool) :
    verificaNaFita (passoK k n f) w = true ↔ verificaNaFita f w = true := …
```

**def** `ChainCore418.sucK`

```lean
def sucK (k n : Nat) : Nat → Fm → Fm
  | 0, f => f
  | t + 1, f => passoK k n (sucK k n t f)
```

**theorem** `ChainCore418.cumpre_de_letra` (proof elided · prova elidida)

```lean
theorem cumpre_de_letra (w : List Bool) (C : Cl) (p : Nat × Bool) (hp : p ∈ C)
    (h : w[p.1]? = some p.2) : cumpre w C = true := …
```

**theorem** `ChainCore418.sucK_cresce` (proof elided · prova elidida)

```lean
theorem sucK_cresce (k n : Nat) (f : Fm) (C : Cl) :
    ∀ (t d : Nat), C ∈ sucK k n t f → C ∈ sucK k n (t + d) f
  | _, 0, h => h
  | t, d + 1, h => by
      have ih := …
```

**theorem** `ChainCore418.mem_resolventes_intro` (proof elided · prova elidida)

```lean
theorem mem_resolventes_intro (n : Nat) (g : Fm) (i : Nat) (hi : i < n) (C D : Cl)
    (hC : C ∈ g) (hD : D ∈ g) (hCi : (i, true) ∈ C) (hDi : (i, false) ∈ D)
    (hCl : ∀ p ∈ C, p.1 ≤ i) (hDl : ∀ p ∈ D, p.1 ≤ i) :
    resolvente i C D ∈ resolventes n g := …
```

**def** `ChainCore418.dim`

```lean
def dim (n : Nat) := 3*n+1
```

**def** `ChainCore418.x`

```lean
def x (n i : Nat) := 3*n-i
```

**def** `ChainCore418.side`

```lean
def side (n i : Nat) (s : Bool) := 3*n-(n+1+2*i+s.toNat)
```

**def** `ChainCore418.edge`

```lean
def edge (n i : Nat) (s : Bool) : Row := [(x n i,false),(side n i s,true),(x n (i+1),true)]
```

**def** `ChainCore418.chain`

```lean
def chain (n : Nat) : Formula :=
  [(x n 0,true)] :: [(x n n,false)] ::
    (List.range n).flatMap (fun i => [edge n i false,edge n i true])
```

**def** `ChainCore418.stage`

```lean
def stage (n t : Nat) := sucK (2*dim n) (dim n) t (chain n)
```

**theorem** `ChainCore418.inside` (proof elided · prova elidida)

```lean
theorem inside {n i : Nat} (_h : i < n) (s : Bool) : side n i s < dim n := …
```

**theorem** `ChainCore418.x_inside` (proof elided · prova elidida)

```lean
theorem x_inside (n j : Nat) : x n j < dim n := …
```

**theorem** `ChainCore418.disjoint` (proof elided · prova elidida)

```lean
theorem disjoint {n i t : Nat} (hi : i < n) (ht : t ≤ n) (s : Bool) :
    side n i s < x n t := …
```

**theorem** `ChainCore418.side_eq` (proof elided · prova elidida)

```lean
theorem side_eq {n i j : Nat} {s t : Bool} (hi : i < n) (hj : j < n) :
    side n i s = side n j t ↔ i = j ∧ s = t := …
```

**theorem** `ChainCore418.rows` (proof elided · prova elidida)

```lean
theorem rows (n : Nat) (c : Row) :
    c ∈ chain n ↔ c = [(x n 0,true)] ∨ c = [(x n n,false)] ∨
      ∃ i < n, ∃ s : Bool, c = edge n i s := …
```

**theorem** `ChainCore418.bounded` (proof elided · prova elidida)

```lean
theorem bounded (n : Nat) : ∀ c ∈ chain n, ∀ p ∈ c, p.1 < dim n := …
```

**theorem** `ChainCore418.original` (proof elided · prova elidida)

```lean
theorem original {n t : Nat} {c : Row} (hc : c ∈ chain n) : c ∈ stage n t := …
```

**theorem** `ChainCore418.resolve_at` (proof elided · prova elidida)

```lean
theorem resolve_at {n t i : Nat} {c d : Row} (hi : i < dim n)
    (hc : c ∈ stage n t) (hd : d ∈ chain n)
    (hp : (i,true) ∈ c) (hm : (i,false) ∈ d) (hw0 : c.length + d.length ≤ 2*dim n)
    (hcl : ∀ p ∈ c, p.1 ≤ i) (hdl : ∀ p ∈ d, p.1 ≤ i) :
    resolvente i c d ∈ stage n (t+1) := …
```

**theorem** `ChainCore418.remove_iff` (proof elided · prova elidida)

```lean
theorem remove_iff (i : Nat) (b : Bool) (c : Row) (p : Nat × Bool) :
    p ∈ tira i b c ↔ p ∈ c ∧ p ≠ (i,b) := …
```

**def** `ChainCore418.picks`

```lean
def picks (n t : Nat) (choice : Nat → Bool) (p : Nat × Bool) : Prop :=
  ∃ j < t, p = (side n j (choice j),true)
```

**theorem** `ChainCore418.different` (proof elided · prova elidida)

```lean
theorem different {n t : Nat} {choice : Nat → Bool} {p : Nat × Bool}
    (ht : t ≤ n) (h : picks n t choice p) : p ≠ (x n t,true) := …
```

**theorem** `ChainCore418.path_max` (proof elided · prova elidida)

```lean
theorem path_max {n t : Nat} {choice : Nat → Bool} {c : Row} (ht : t ≤ n)
    (h : ∀ p, p ∈ c ↔ p = (x n t,true) ∨ picks n t choice p) :
    ∀ p ∈ c, p.1 ≤ x n t := …
```

**theorem** `ChainCore418.edge_max` (proof elided · prova elidida)

```lean
theorem edge_max {n t : Nat} (ht : t < n) (s : Bool) :
    ∀ p ∈ edge n t s, p.1 ≤ x n t := …
```

**theorem** `ChainCore418.path` (proof elided · prova elidida)

```lean
theorem path (n : Nat) (choice : Nat → Bool) (t : Nat) (ht : t ≤ n) :
    ∃ c ∈ stage n t, c.length ≤ 1 + 3*t ∧ ∀ p, p ∈ c ↔ p = (x n t,true) ∨ picks n t choice p := …
```

**def** `ChainCore418.selects`

```lean
def selects (n : Nat) (choice : Nat → Bool) (c : Row) : Prop :=
  ∀ p, p ∈ c ↔ picks n n choice p
```

**theorem** `ChainCore418.final_row` (proof elided · prova elidida)

```lean
theorem final_row (n : Nat) (choice : Nat → Bool) :
    ∃ c ∈ stage n (n+1), selects n choice c := …
```

**def** `ChainCore418.implicate`

```lean
def implicate (n : Nat) (c : Row) : Prop :=
  ∀ w, verificaNaFita (chain n) w = true → cumpre w c = true
```

**theorem** `ChainCore418.valid` (proof elided · prova elidida)

```lean
theorem valid {n t : Nat} {c : Row} (hc : c ∈ stage n t) : implicate n c := …
```

**def** `ChainCore418.bit`

```lean
def bit (n k i : Nat) : Bool :=
  decide (x n k ≤ i ∨ i = side n k false ∨ i = side n k true)
```

**def** `ChainCore418.witness`

```lean
def witness (n k : Nat) : List Bool := List.ofFn fun i : Fin (dim n) => bit n k i.val
```

**theorem** `ChainCore418.read_at` (proof elided · prova elidida)

```lean
theorem read_at {n k i : Nat} (hi : i < dim n) :
    (witness n k)[i]? = some (bit n k i) := …
```

**theorem** `ChainCore418.cut_model` (proof elided · prova elidida)

```lean
theorem cut_model {n k : Nat} (hk : k < n) :
    verificaNaFita (chain n) (witness n k) = true := …
```

**theorem** `ChainCore418.prime_minimal` (proof elided · prova elidida)

```lean
theorem prime_minimal {n : Nat} {choice : Nat → Bool} {c d : Row}
    (hc : selects n choice c) (sub : d ⊆ c) (hd : implicate n d) : c ⊆ d := …
```

**theorem** `ChainCore418.input_sat` (proof elided · prova elidida)

```lean
theorem input_sat {n : Nat} (hn : 0 < n) : satisfazivel (chain n) := …
```

**theorem** `ChainCore418.all_positive` (proof elided · prova elidida)

```lean
theorem all_positive {n : Nat} {choice : Nat → Bool} {c : Row}
    (h : selects n choice c) (p : Nat × Bool) (hp : p ∈ c) : p.2 = true := …
```

**theorem** `ChainCore418.distinguish` (proof elided · prova elidida)

```lean
theorem distinguish {n : Nat} {choice y : Nat → Bool} {c : Row}
    (hx : selects n choice c) (hy : selects n y c) {j : Nat} (hj : j < n) :
    choice j = y j := …
```

**def** `ChainCore418.extend`

```lean
def extend {n : Nat} (u : Fin n → Bool) (j : Nat) :=
  if h : j < n then u ⟨j,h⟩ else false
```

**def** `ChainCore418.prime`

```lean
def prime (n : Nat) (c : Row) : Prop :=
  implicate n c ∧ (∀ p ∈ c, p.2 = true) ∧
    (∀ d : Row, d ⊆ c → implicate n d → c ⊆ d)
```

**theorem** `ChainCore418.injective_prime_family` (proof elided · prova elidida)

```lean
theorem injective_prime_family {n : Nat} {book : Formula}
    (h : ∀ c ∈ stage n (n+1), ∃ d ∈ book, d ⊆ c ∧ implicate n d) :
    ∃ key : (Fin n → Bool) → Row,
      (∀ u v, key u = key v → u = v) ∧ (∀ u, key u ∈ book ∧ prime n (key u)) := …
```

**theorem** `ChainCore418.actual_family` (proof elided · prova elidida)

```lean
theorem actual_family (n : Nat) :
    ∃ key : (Fin n → Bool) → Row,
      (∀ u v, key u = key v → u = v) ∧
      (∀ u, key u ∈ stage n (n+1) ∧ prime n (key u)) := …
```

### `TGLExt.Existencia418.Charge` · v419 · 18 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Existencia418/Charge.lean)

**def** `Exist418.loadDB`

```lean
def loadDB (d : DB) : Nat := 1 + d.length + (support d).length + (d.flatMap Factor.rows).length
```

**def** `Exist418.count`

```lean
def count (i : Nat) (d : DB) := (keys (boundary i d)).length
```

**theorem** `Exist418.uniq_le` (proof elided · prova elidida)

```lean
theorem uniq_le (s : List Nat) : (uniq s).length ≤ s.length := …
```

**theorem** `Exist418.split_scope` (proof elided · prova elidida)

```lean
theorem split_scope (i : Nat) (d : DB) :
    (support (bucket i d)).length + (support (rest i d)).length = (support d).length := …
```

**theorem** `Exist418.rest_sizes` (proof elided · prova elidida)

```lean
theorem rest_sizes (i : Nat) (d : DB) :
    (rest i d).length ≤ d.length ∧
    ((rest i d).flatMap Factor.rows).length ≤ (d.flatMap Factor.rows).length := …
```

**theorem** `Exist418.step_storage` (proof elided · prova elidida)

```lean
theorem step_storage (i : Nat) (d : DB) :
    loadDB (step i d) ≤ loadDB d + 2 * count i d := …
```

**def** `Exist418.volume`

```lean
def volume : List Nat → DB → Nat
  | [], _ => 0
  | i::s, d => count i d + volume s (step i d)
```

**def** `Exist418.width`

```lean
def width : List Nat → DB → Nat
  | [], _ => 0
  | i::s, d => max (boundary i d).length (width s (step i d))
```

**def** `Exist418.bill`

```lean
def bill : List Nat → DB → Nat
  | [], d => loadDB d
  | i::s, d => (loadDB d)^2 + 2 * count i d * loadDB d + bill s (step i d)
```

**theorem** `Exist418.volume_width` (proof elided · prova elidida)

```lean
theorem volume_width (s : List Nat) (d : DB) :
    volume s d ≤ s.length * 2 ^ width s d := …
```

**theorem** `Exist418.load_pos` (proof elided · prova elidida)

```lean
theorem load_pos (d : DB) : 0 < loadDB d := …
```

**theorem** `Exist418.pays_volume` (proof elided · prova elidida)

```lean
theorem pays_volume (s : List Nat) (d : DB) : volume s d ≤ bill s d := …
```

**theorem** `Exist418.budget` (proof elided · prova elidida)

```lean
theorem budget (s : List Nat) (d : DB) (b : Nat) (h : loadDB d + 2 * volume s d ≤ b) :
    bill s d ≤ (2 * s.length + 1) * b^2 := …
```

**theorem** `Exist418.initial_load` (proof elided · prova elidida)

```lean
theorem initial_load (f : Formula) :
    loadDB (f.map encode) ≤ 1 + 2 * unary f := …
```

**def** `Exist418.cost`

```lean
def cost (f : Formula) :=
  let d := f.map encode
  (loadDB d)^2 + bill (schedule f) d
```

**def** `Exist418.poly`

```lean
def poly (n k : Nat) := (2*n + 2) * (1 + 2*n + 2*k)^2
```

**theorem** `Exist418.polynomial_in_volume` (proof elided · prova elidida)

```lean
theorem polynomial_in_volume (f : Formula) (k : Nat)
    (hk : volume (schedule f) (f.map encode) ≤ k) : cost f ≤ poly (unary f) k := …
```

**theorem** `Exist418.poly_if_narrow` (proof elided · prova elidida)

```lean
theorem poly_if_narrow (f : Formula) (a : Nat)
    (h : 2 ^ width (schedule f) (f.map encode) ≤ (unary f + 1)^a) :
    cost f ≤ poly (unary f) (unary f * (unary f + 1)^a) := …
```

### `TGLExt.Existencia418.Decide` · v419 · 14 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Existencia418/Decide.lean)

**theorem** `Exist418.separate` (proof elided · prova elidida)

```lean
theorem separate (i : Nat) (d : DB) (x : Word) :
    reads d x = true ↔ reads (bucket i d) x = true ∧ reads (rest i d) x = true := …
```

**theorem** `Exist418.untouched` (proof elided · prova elidida)

```lean
theorem untouched (i : Nat) (d : DB) (j : Nat) (h : j ∈ support (rest i d)) :
    j ∈ support d ∧ j ≠ i := …
```

**theorem** `Exist418.project` (proof elided · prova elidida)

```lean
theorem project (i : Nat) (d : DB) (x : Word) :
    reads (step i d) x = true ↔ ∃ b, reads d (put x i b) = true := …
```

**def** `Exist418.hasName`

```lean
def hasName (d : DB) := ∃ x, reads d x = true
```

**theorem** `Exist418.exists_step` (proof elided · prova elidida)

```lean
theorem exists_step (i : Nat) (d : DB) : hasName (step i d) ↔ hasName d := …
```

**theorem** `Exist418.removed` (proof elided · prova elidida)

```lean
theorem removed (i j : Nat) (d : DB) (h : j ∈ support (step i d)) :
    j ∈ support d ∧ j ≠ i := …
```

**def** `Exist418.run`

```lean
def run : List Nat → DB → DB
  | [], d => d
  | i::s, d => run s (step i d)
```

**theorem** `Exist418.exists_run` (proof elided · prova elidida)

```lean
theorem exists_run (s : List Nat) (d : DB) : hasName (run s d) ↔ hasName d := …
```

**theorem** `Exist418.survivor` (proof elided · prova elidida)

```lean
theorem survivor (s : List Nat) (d : DB) (j : Nat) (h : j ∈ support (run s d)) :
    j ∈ support d ∧ j ∉ s := …
```

**def** `Exist418.check`

```lean
def check (s : List Nat) (d : DB) := reads (run s d) (fun _ => false)
```

**theorem** `Exist418.check_iff` (proof elided · prova elidida)

```lean
theorem check_iff (s : List Nat) (d : DB) (covers : ∀ j ∈ support d, j ∈ s) :
    check s d = true ↔ hasName d := …
```

**def** `Exist418.schedule`

```lean
def schedule (f : Formula) := uniq (support (f.map encode))
```

**def** `Exist418.answer`

```lean
def answer (f : Formula) := check (schedule f) (f.map encode)
```

**theorem** `Exist418.answer_iff` (proof elided · prova elidida)

```lean
theorem answer_iff (f : Formula) :
    answer f = true ↔ ∃ x : Word, ∀ c ∈ f, litOK x c = true := …
```

### `TGLExt.Existencia418.DenseWall` · v419 · 12 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Existencia418/DenseWall.lean)

**theorem** `Exist418.subset_len` (proof elided · prova elidida)

```lean
theorem subset_len (a b : List Nat) (nd : a.Nodup) (sub : ∀ i ∈ a, i ∈ b) :
    a.length ≤ b.length := …
```

**def** `Exist418.clique`

```lean
def clique (n : Nat) (f : Formula) : Prop :=
  ∀ i < n, ∀ j < n, i ≠ j → ∃ c ∈ f, i ∈ c.map Prod.fst ∧ j ∈ c.map Prod.fst
```

**theorem** `Exist418.complete_width` (proof elided · prova elidida)

```lean
theorem complete_width (n i : Nat) (f : Formula) (hi : i < n) (h : clique n f) :
    n-1 ≤ (boundary i (f.map encode)).length := …
```

**theorem** `Exist418.every_first_pivot` (proof elided · prova elidida)

```lean
theorem every_first_pivot (n i : Nat) (s : List Nat) (f : Formula) (hi : i < n)
    (h : clique n f) : 2^(n-1) ≤ bill (i::s) (f.map encode) := …
```

**def** `Exist418.arc`

```lean
def arc (i j : Nat) : Clause := [(i,false),(j,true)]
```

**def** `Exist418.dense`

```lean
def dense (n : Nat) : Formula :=
  (List.range n).flatMap fun i => ((List.range n).erase i).map (arc i)
```

**theorem** `Exist418.dense_clique` (proof elided · prova elidida)

```lean
theorem dense_clique (n : Nat) : clique n (dense n) := …
```

**theorem** `Exist418.dense_sat` (proof elided · prova elidida)

```lean
theorem dense_sat (n : Nat) : answer (dense n) = true := …
```

**theorem** `Exist418.sum_bounded` (proof elided · prova elidida)

```lean
theorem sum_bounded (l : List Nat) (m : Nat) (h : ∀ z ∈ l, z ≤ m) :
    l.sum ≤ l.length * m := …
```

**theorem** `Exist418.dense_len` (proof elided · prova elidida)

```lean
theorem dense_len (n : Nat) : (dense n).length ≤ n*n := …
```

**theorem** `Exist418.dense_size` (proof elided · prova elidida)

```lean
theorem dense_size (n : Nat) : unary (dense n) ≤ n*n*(2*n+1) := …
```

**theorem** `Exist418.dense_actual` (proof elided · prova elidida)

```lean
theorem dense_actual (n : Nat) (h : 2 ≤ n) : 2^(n-1) ≤ cost (dense n) := …
```

### `TGLExt.Existencia418.Execute` · v419 · 1 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Existencia418/Execute.lean)

**def** `trial`

```lean
def trial (n : Nat) :=
  let s := down (3*n+1)
  let d := (newLabels n).map encode
  let selected := choose s s.reverse d
  (n,estimate s (skeleton d),estimate s.reverse (skeleton d),
   volume selected d,width selected d,check selected d)
```

### `TGLExt.Existencia418.Joint` · v419 · 6 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Existencia418/Joint.lean)

**theorem** `Exist418.identical_input` (proof elided · prova elidida)

```lean
theorem identical_input (n : Nat) : localChain n = ChainIndices418.chain n := …
```

**theorem** `Exist418.load_cons` (proof elided · prova elidida)

```lean
theorem load_cons (c : Clause) (d : DB) :
    loadDB (encode c::d) = loadDB d + c.length + 2 := …
```

**theorem** `Exist418.load_edges` (proof elided · prova elidida)

```lean
theorem load_edges (n : Nat) (l : List Nat) :
    loadDB (((l.flatMap fun i =>
      [ChainIndices418.edge n i false, ChainIndices418.edge n i true])).map encode) = 10*l.length + 1 := …
```

**theorem** `Exist418.chain_load` (proof elided · prova elidida)

```lean
theorem chain_load (n : Nat) :
    loadDB ((ChainIndices418.chain n).map encode) = 10*n+7 := …
```

**def** `Exist418.paidDown`

```lean
def paidDown (k : Nat) (f : Formula) :=
  let d := f.map encode
  (loadDB d)^2 + bill (down k) d
```

**theorem** `Exist418.separation` (proof elided · prova elidida)

```lean
theorem separation (n : Nat) :
    2^n ≤ (ChainIndices418.stage n (n+1)).toFinset.card ∧
    volume (down (3*n+1)) ((ChainIndices418.chain n).map encode) ≤ 10*n+1 ∧
    paidDown (3*n+1) (ChainIndices418.chain n) ≤ (6*n+4)*(30*n+9)^2 ∧
    (check (down (3*n+1)) ((ChainIndices418.chain n).map encode) = true ↔
      satisfazivel (ChainIndices418.chain n)) := …
```

### `TGLExt.Existencia418.Latest` · v419 · 3 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Existencia418/Latest.lean)

**theorem** `Exist418.log_window_on_pr` (proof elided · prova elidida)

```lean
theorem log_window_on_pr (w a : Nat) (f : Formula) (h : ∀ c ∈ f, janelaC w c)
    (hw : 2^(w-1) ≤ (unary f+1)^a) :
    (windowAnswer f = true ↔ satisfazivel f) ∧
    windowCost f ≤ poly (unary f) (unary f * (unary f+1)^a) := …
```

**theorem** `Exist418.new_input` (proof elided · prova elidida)

```lean
theorem new_input (n : Nat) : newLabels n = Chain418.chain n := …
```

**theorem** `Exist418.maximum_pivot_separation` (proof elided · prova elidida)

```lean
theorem maximum_pivot_separation (n : Nat) :
    2^n ≤ (Chain418.stage n (n+1)).toFinset.card ∧
    let f := …
```

### `TGLExt.Existencia418.Limits.Chain` · v419 · 34 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Existencia418/Limits/Chain.lean)

> Exponentially many prime implicates for the actual opposite-pivot operator.
>     The input is satisfiable. The lower bound applies to explicit support
>     enumeration, even when implications subsumed by smaller ones are dropped.

**abbrev** `ChainIndices418.Row`

```lean
abbrev Row := List (ℕ × Bool)
```

**abbrev** `ChainIndices418.Formula`

```lean
abbrev Formula := List Row
```

**def** `ChainIndices418.dim`

```lean
def dim (n : ℕ) := 3*n+1
```

**def** `ChainIndices418.side`

```lean
def side (n i : ℕ) (s : Bool) := n+1+2*i+s.toNat
```

**def** `ChainIndices418.edge`

```lean
def edge (n i : ℕ) (s : Bool) : Row := [(i,false),(side n i s,true),(i+1,true)]
```

**def** `ChainIndices418.chain`

```lean
def chain (n : ℕ) : Formula :=
  [(0,true)] :: [(n,false)] ::
    (List.range n).flatMap (fun i => [edge n i false,edge n i true])
```

**def** `ChainIndices418.stage`

```lean
def stage (n t : ℕ) := sucK (2*dim n) (dim n) t (chain n)
```

**theorem** `ChainIndices418.inside` (proof elided · prova elidida)

```lean
theorem inside {n i : ℕ} (h : i < n) (s : Bool) : side n i s < dim n := …
```

**theorem** `ChainIndices418.disjoint` (proof elided · prova elidida)

```lean
theorem disjoint (n i : ℕ) (s : Bool) : n < side n i s := …
```

**theorem** `ChainIndices418.side_eq` (proof elided · prova elidida)

```lean
theorem side_eq {n i j : ℕ} {s t : Bool} :
    side n i s = side n j t ↔ i = j ∧ s = t := …
```

**theorem** `ChainIndices418.rows` (proof elided · prova elidida)

```lean
theorem rows (n : ℕ) (c : Row) :
    c ∈ chain n ↔ c = [(0,true)] ∨ c = [(n,false)] ∨
      ∃ i < n, ∃ s : Bool, c = edge n i s := …
```

**theorem** `ChainIndices418.bounded` (proof elided · prova elidida)

```lean
theorem bounded (n : ℕ) : ∀ c ∈ chain n, ∀ p ∈ c, p.1 < dim n := …
```

**theorem** `ChainIndices418.original` (proof elided · prova elidida)

```lean
theorem original {n t : ℕ} {c : Row} (hc : c ∈ chain n) : c ∈ stage n t := …
```

**theorem** `ChainIndices418.resolve_at` (proof elided · prova elidida)

```lean
theorem resolve_at {n t i : ℕ} {c d : Row} (hi : i < dim n)
    (hc : c ∈ stage n t) (hd : d ∈ chain n)
    (hp : (i,true) ∈ c) (hm : (i,false) ∈ d) :
    resolvente i c d ∈ stage n (t+1) := …
```

**theorem** `ChainIndices418.remove_iff` (proof elided · prova elidida)

```lean
theorem remove_iff (i : ℕ) (b : Bool) (c : Row) (p : ℕ × Bool) :
    p ∈ tira i b c ↔ p ∈ c ∧ p ≠ (i,b) := …
```

**def** `ChainIndices418.picks`

```lean
def picks (n t : ℕ) (x : ℕ → Bool) (p : ℕ × Bool) : Prop :=
  ∃ j < t, p = (side n j (x j),true)
```

**theorem** `ChainIndices418.different` (proof elided · prova elidida)

```lean
theorem different {n t : ℕ} {x : ℕ → Bool} {p : ℕ × Bool}
    (ht : t ≤ n) (h : picks n t x p) : p ≠ (t,true) := …
```

**theorem** `ChainIndices418.path` (proof elided · prova elidida)

```lean
theorem path (n : ℕ) (x : ℕ → Bool) (t : ℕ) (ht : t ≤ n) :
    ∃ c ∈ stage n t, ∀ p, p ∈ c ↔ p = (t,true) ∨ picks n t x p := …
```

**def** `ChainIndices418.selects`

```lean
def selects (n : ℕ) (x : ℕ → Bool) (c : Row) : Prop :=
  ∀ p, p ∈ c ↔ picks n n x p
```

**theorem** `ChainIndices418.final_row` (proof elided · prova elidida)

```lean
theorem final_row (n : ℕ) (x : ℕ → Bool) :
    ∃ c ∈ stage n (n+1), selects n x c := …
```

**def** `ChainIndices418.implicate`

```lean
def implicate (n : ℕ) (c : Row) : Prop :=
  ∀ w, verificaNaFita (chain n) w = true → cumpre w c = true
```

**theorem** `ChainIndices418.valid` (proof elided · prova elidida)

```lean
theorem valid {n t : ℕ} {c : Row} (hc : c ∈ stage n t) : implicate n c := …
```

**def** `ChainIndices418.bit`

```lean
def bit (n k i : ℕ) : Bool :=
  decide (i ≤ k ∨ i = side n k false ∨ i = side n k true)
```

**def** `ChainIndices418.witness`

```lean
def witness (n k : ℕ) : List Bool := List.ofFn fun i : Fin (dim n) => bit n k i.val
```

**theorem** `ChainIndices418.read_at` (proof elided · prova elidida)

```lean
theorem read_at {n k i : ℕ} (hi : i < dim n) :
    (witness n k)[i]? = some (bit n k i) := …
```

**theorem** `ChainIndices418.cut_model` (proof elided · prova elidida)

```lean
theorem cut_model {n k : ℕ} (hk : k < n) :
    verificaNaFita (chain n) (witness n k) = true := …
```

**theorem** `ChainIndices418.prime_minimal` (proof elided · prova elidida)

```lean
theorem prime_minimal {n : ℕ} {x : ℕ → Bool} {c d : Row}
    (hc : selects n x c) (sub : d ⊆ c) (hd : implicate n d) : c ⊆ d := …
```

**theorem** `ChainIndices418.input_sat` (proof elided · prova elidida)

```lean
theorem input_sat {n : ℕ} (hn : 0 < n) : satisfazivel (chain n) := …
```

**theorem** `ChainIndices418.all_positive` (proof elided · prova elidida)

```lean
theorem all_positive {n : ℕ} {x : ℕ → Bool} {c : Row}
    (h : selects n x c) (p : ℕ × Bool) (hp : p ∈ c) : p.2 = true := …
```

**theorem** `ChainIndices418.distinguish` (proof elided · prova elidida)

```lean
theorem distinguish {n : ℕ} {x y : ℕ → Bool} {c : Row}
    (hx : selects n x c) (hy : selects n y c) {j : ℕ} (hj : j < n) :
    x j = y j := …
```

**def** `ChainIndices418.extend`

```lean
def extend {n : ℕ} (u : Fin n → Bool) (j : ℕ) :=
  if h : j < n then u ⟨j,h⟩ else false
```

**def** `ChainIndices418.prime`

```lean
def prime (n : ℕ) (c : Row) : Prop :=
  implicate n c ∧ (∀ p ∈ c, p.2 = true) ∧
    (∀ d : Row, d ⊆ c → implicate n d → c ⊆ d)
```

**theorem** `ChainIndices418.exponential` (proof elided · prova elidida)

```lean
theorem exponential {n : ℕ} {book : Formula}
    (h : ∀ c ∈ stage n (n+1), ∃ d ∈ book, d ⊆ c ∧ implicate n d) :
    ∃ key : (Fin n → Bool) → ↥book.toFinset,
      Function.Injective key ∧ (∀ u, prime n (key u).val) ∧
      2^n ≤ book.toFinset.card := …
```

**theorem** `ChainIndices418.actual_round` (proof elided · prova elidida)

```lean
theorem actual_round (n : ℕ) : 2^n ≤ (stage n (n+1)).toFinset.card := …
```

### `TGLExt.Existencia418.Limits.ChainCore` · v419 · 53 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Existencia418/Limits/ChainCore.lean)

> Standalone counterpart of the PR rule, with last-occurrence deduplication.
>     No imports from mathlib; the indexing set is the Boolean n-cube.

**abbrev** `ChainCoreIndices418.Row`

```lean
abbrev Row := List (Nat × Bool)
```

**abbrev** `ChainCoreIndices418.Formula`

```lean
abbrev Formula := List Row
```

**def** `ChainCoreIndices418.trim`

```lean
def trim : Row → Row
 | [] => []
 | p :: t => if p ∈ t then trim t else p :: trim t
```

**theorem** `ChainCoreIndices418.trim_len` (proof elided · prova elidida)

```lean
theorem trim_len (c : Row) : (trim c).length ≤ c.length := …
```

**theorem** `ChainCoreIndices418.trim_mem` (proof elided · prova elidida)

```lean
theorem trim_mem {p : Nat × Bool} {c : Row} : p ∈ trim c ↔ p ∈ c := …
```

**def** `ChainCoreIndices418.cumpre`

```lean
def cumpre (w : List Bool) (c : Row) : Bool :=
  c.any fun p => (w[p.1]? == some p.2)
```

**def** `ChainCoreIndices418.verificaNaFita`

```lean
def verificaNaFita (f : Formula) (w : List Bool) : Bool := f.all (cumpre w)
```

**def** `ChainCoreIndices418.satisfazivel`

```lean
def satisfazivel (f : Formula) : Prop := ∃ w, verificaNaFita f w = true
```

**def** `ChainCoreIndices418.tira`

```lean
def tira (i : Nat) (b : Bool) (C : Cl) : Cl := C.filter fun p => !(p.1 == i && p.2 == b)
```

**def** `ChainCoreIndices418.resolvente`

> O resolvente de `C` e `D` na letra `i`, sem letra repetida.

```lean
def resolvente (i : Nat) (C D : Cl) : Cl := trim (tira i true C ++ tira i false D)
```

**theorem** `ChainCoreIndices418.o_resolvente_e_consequencia` (proof elided · prova elidida)

> ★ O resolvente é consequência.

```lean
theorem o_resolvente_e_consequencia (w : List Bool) (i : Nat) (C D : Cl)
    (hC : cumpre w C = true) (hD : cumpre w D = true) :
    cumpre w (resolvente i C D) = true := …
```

**theorem** `ChainCoreIndices418.a_largura_do_resolvente` (proof elided · prova elidida)

```lean
theorem a_largura_do_resolvente (i : Nat) (C D : Cl) :
    (resolvente i C D).length ≤ C.length + D.length := …
```

**def** `ChainCoreIndices418.resolventes`

> Todos os resolventes, nas letras de `0` a `n − 1`: a seta só se faz entre uma cláusula
> que traz a letra `i` afirmada e outra que a traz negada.

```lean
def resolventes (n : Nat) (f : Fm) : Fm :=
  (List.range n).flatMap fun i =>
    (f.filter fun C => decide ((i, true) ∈ C)).flatMap fun C =>
      (f.filter fun D => decide ((i, false) ∈ D)).map fun D => resolvente i C D
```

**def** `ChainCoreIndices418.passoK`

> Uma sucessão do fecho truncado em largura `k`.

```lean
def passoK (k n : Nat) (f : Fm) : Fm :=
  f ++ (resolventes n f).filter fun C => decide (C.length ≤ k)
```

**theorem** `ChainCoreIndices418.ver_sse` (proof elided · prova elidida)

```lean
theorem ver_sse (f : Fm) (w : List Bool) :
    verificaNaFita f w = true ↔ ∀ C ∈ f, cumpre w C = true := …
```

**theorem** `ChainCoreIndices418.mem_resolventes` (proof elided · prova elidida)

```lean
theorem mem_resolventes (n : Nat) (f : Fm) (E : Cl) (h : E ∈ resolventes n f) :
    ∃ i C D, C ∈ f ∧ D ∈ f ∧ E = resolvente i C D := …
```

**theorem** `ChainCoreIndices418.o_passo_guarda_as_leituras` (proof elided · prova elidida)

> Uma sucessão não ganha nem perde leitura.

```lean
theorem o_passo_guarda_as_leituras (k n : Nat) (f : Fm) (w : List Bool) :
    verificaNaFita (passoK k n f) w = true ↔ verificaNaFita f w = true := …
```

**def** `ChainCoreIndices418.sucK`

```lean
def sucK (k n : Nat) : Nat → Fm → Fm
  | 0, f => f
  | t + 1, f => passoK k n (sucK k n t f)
```

**theorem** `ChainCoreIndices418.cumpre_de_letra` (proof elided · prova elidida)

```lean
theorem cumpre_de_letra (w : List Bool) (C : Cl) (p : Nat × Bool) (hp : p ∈ C)
    (h : w[p.1]? = some p.2) : cumpre w C = true := …
```

**theorem** `ChainCoreIndices418.sucK_cresce` (proof elided · prova elidida)

```lean
theorem sucK_cresce (k n : Nat) (f : Fm) (C : Cl) :
    ∀ (t d : Nat), C ∈ sucK k n t f → C ∈ sucK k n (t + d) f
  | _, 0, h => h
  | t, d + 1, h => by
      have ih := …
```

**theorem** `ChainCoreIndices418.mem_resolventes_intro` (proof elided · prova elidida)

```lean
theorem mem_resolventes_intro (n : Nat) (g : Fm) (i : Nat) (hi : i < n) (C D : Cl)
    (hC : C ∈ g) (hD : D ∈ g) (hCi : (i, true) ∈ C) (hDi : (i, false) ∈ D) :
    resolvente i C D ∈ resolventes n g := …
```

**def** `ChainCoreIndices418.dim`

```lean
def dim (n : Nat) := 3*n+1
```

**def** `ChainCoreIndices418.side`

```lean
def side (n i : Nat) (s : Bool) := n+1+2*i+s.toNat
```

**def** `ChainCoreIndices418.edge`

```lean
def edge (n i : Nat) (s : Bool) : Row := [(i,false),(side n i s,true),(i+1,true)]
```

**def** `ChainCoreIndices418.chain`

```lean
def chain (n : Nat) : Formula :=
  [(0,true)] :: [(n,false)] ::
    (List.range n).flatMap (fun i => [edge n i false,edge n i true])
```

**def** `ChainCoreIndices418.stage`

```lean
def stage (n t : Nat) := sucK (2*dim n) (dim n) t (chain n)
```

**theorem** `ChainCoreIndices418.inside` (proof elided · prova elidida)

```lean
theorem inside {n i : Nat} (h : i < n) (s : Bool) : side n i s < dim n := …
```

**theorem** `ChainCoreIndices418.disjoint` (proof elided · prova elidida)

```lean
theorem disjoint (n i : Nat) (s : Bool) : n < side n i s := …
```

**theorem** `ChainCoreIndices418.side_eq` (proof elided · prova elidida)

```lean
theorem side_eq {n i j : Nat} {s t : Bool} :
    side n i s = side n j t ↔ i = j ∧ s = t := …
```

**theorem** `ChainCoreIndices418.rows` (proof elided · prova elidida)

```lean
theorem rows (n : Nat) (c : Row) :
    c ∈ chain n ↔ c = [(0,true)] ∨ c = [(n,false)] ∨
      ∃ i < n, ∃ s : Bool, c = edge n i s := …
```

**theorem** `ChainCoreIndices418.bounded` (proof elided · prova elidida)

```lean
theorem bounded (n : Nat) : ∀ c ∈ chain n, ∀ p ∈ c, p.1 < dim n := …
```

**theorem** `ChainCoreIndices418.original` (proof elided · prova elidida)

```lean
theorem original {n t : Nat} {c : Row} (hc : c ∈ chain n) : c ∈ stage n t := …
```

**theorem** `ChainCoreIndices418.resolve_at` (proof elided · prova elidida)

```lean
theorem resolve_at {n t i : Nat} {c d : Row} (hi : i < dim n)
    (hc : c ∈ stage n t) (hd : d ∈ chain n)
    (hp : (i,true) ∈ c) (hm : (i,false) ∈ d) (hw0 : c.length + d.length ≤ 2*dim n) :
    resolvente i c d ∈ stage n (t+1) := …
```

**theorem** `ChainCoreIndices418.remove_iff` (proof elided · prova elidida)

```lean
theorem remove_iff (i : Nat) (b : Bool) (c : Row) (p : Nat × Bool) :
    p ∈ tira i b c ↔ p ∈ c ∧ p ≠ (i,b) := …
```

**def** `ChainCoreIndices418.picks`

```lean
def picks (n t : Nat) (x : Nat → Bool) (p : Nat × Bool) : Prop :=
  ∃ j < t, p = (side n j (x j),true)
```

**theorem** `ChainCoreIndices418.different` (proof elided · prova elidida)

```lean
theorem different {n t : Nat} {x : Nat → Bool} {p : Nat × Bool}
    (ht : t ≤ n) (h : picks n t x p) : p ≠ (t,true) := …
```

**theorem** `ChainCoreIndices418.path` (proof elided · prova elidida)

```lean
theorem path (n : Nat) (x : Nat → Bool) (t : Nat) (ht : t ≤ n) :
    ∃ c ∈ stage n t, c.length ≤ 1 + 3*t ∧ ∀ p, p ∈ c ↔ p = (t,true) ∨ picks n t x p := …
```

**def** `ChainCoreIndices418.selects`

```lean
def selects (n : Nat) (x : Nat → Bool) (c : Row) : Prop :=
  ∀ p, p ∈ c ↔ picks n n x p
```

**theorem** `ChainCoreIndices418.final_row` (proof elided · prova elidida)

```lean
theorem final_row (n : Nat) (x : Nat → Bool) :
    ∃ c ∈ stage n (n+1), selects n x c := …
```

**def** `ChainCoreIndices418.implicate`

```lean
def implicate (n : Nat) (c : Row) : Prop :=
  ∀ w, verificaNaFita (chain n) w = true → cumpre w c = true
```

**theorem** `ChainCoreIndices418.valid` (proof elided · prova elidida)

```lean
theorem valid {n t : Nat} {c : Row} (hc : c ∈ stage n t) : implicate n c := …
```

**def** `ChainCoreIndices418.bit`

```lean
def bit (n k i : Nat) : Bool :=
  decide (i ≤ k ∨ i = side n k false ∨ i = side n k true)
```

**def** `ChainCoreIndices418.witness`

```lean
def witness (n k : Nat) : List Bool := List.ofFn fun i : Fin (dim n) => bit n k i.val
```

**theorem** `ChainCoreIndices418.read_at` (proof elided · prova elidida)

```lean
theorem read_at {n k i : Nat} (hi : i < dim n) :
    (witness n k)[i]? = some (bit n k i) := …
```

**theorem** `ChainCoreIndices418.cut_model` (proof elided · prova elidida)

```lean
theorem cut_model {n k : Nat} (hk : k < n) :
    verificaNaFita (chain n) (witness n k) = true := …
```

**theorem** `ChainCoreIndices418.prime_minimal` (proof elided · prova elidida)

```lean
theorem prime_minimal {n : Nat} {x : Nat → Bool} {c d : Row}
    (hc : selects n x c) (sub : d ⊆ c) (hd : implicate n d) : c ⊆ d := …
```

**theorem** `ChainCoreIndices418.input_sat` (proof elided · prova elidida)

```lean
theorem input_sat {n : Nat} (hn : 0 < n) : satisfazivel (chain n) := …
```

**theorem** `ChainCoreIndices418.all_positive` (proof elided · prova elidida)

```lean
theorem all_positive {n : Nat} {x : Nat → Bool} {c : Row}
    (h : selects n x c) (p : Nat × Bool) (hp : p ∈ c) : p.2 = true := …
```

**theorem** `ChainCoreIndices418.distinguish` (proof elided · prova elidida)

```lean
theorem distinguish {n : Nat} {x y : Nat → Bool} {c : Row}
    (hx : selects n x c) (hy : selects n y c) {j : Nat} (hj : j < n) :
    x j = y j := …
```

**def** `ChainCoreIndices418.extend`

```lean
def extend {n : Nat} (u : Fin n → Bool) (j : Nat) :=
  if h : j < n then u ⟨j,h⟩ else false
```

**def** `ChainCoreIndices418.prime`

```lean
def prime (n : Nat) (c : Row) : Prop :=
  implicate n c ∧ (∀ p ∈ c, p.2 = true) ∧
    (∀ d : Row, d ⊆ c → implicate n d → c ⊆ d)
```

**theorem** `ChainCoreIndices418.injective_prime_family` (proof elided · prova elidida)

```lean
theorem injective_prime_family {n : Nat} {book : Formula}
    (h : ∀ c ∈ stage n (n+1), ∃ d ∈ book, d ⊆ c ∧ implicate n d) :
    ∃ key : (Fin n → Bool) → Row,
      (∀ u v, key u = key v → u = v) ∧ (∀ u, key u ∈ book ∧ prime n (key u)) := …
```

**theorem** `ChainCoreIndices418.actual_family` (proof elided · prova elidida)

```lean
theorem actual_family (n : Nat) :
    ∃ key : (Fin n → Bool) → Row,
      (∀ u v, key u = key v → u = v) ∧
      (∀ u, key u ∈ stage n (n+1) ∧ prime n (key u)) := …
```

