<!-- LEITURA · gerado por tools/custodia_g1/leitura_ia.py; não editar · selo v421 -->
# The statements of the kernel · os enunciados do kernel — part 191 of 224 · parte 191 de 224

Every declaration of every module: its docstring and its STATEMENT, with the proof elided (`:= …`). The kernel proves; here you read what it proves. Textual reading of the .lean sources (the audited list is the proof manifest). · Cada declaração com a docstring e o enunciado; a prova elidida.

- previous · anterior: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_190.md · next · seguinte: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_192.md · the guide · o guia: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/LEIA_PRIMEIRO.md

---

### `TGLExt.AParedeDoTransporte` · v421 · 19 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/AParedeDoTransporte.lean)

> # A parede do transporte: o que o cociclo sozinho não dá
>
> Os teoremas da torção e da curvatura usam dois dados: os estados das pernas e a regra que transporta uma perna de um ponto
> ao vizinho. Este módulo mostra que o segundo não sai do primeiro, e isola a hipótese que o fixa.
>
> * ★★★★ `sem_transporte_a_volta_e_um`, `a_familia_global_nao_tem_volta`: sem transporte, toda volta de cociclos é `1`; não há
>   2ª ordem.
> * ★★★★★ `os_mesmos_estados_duas_geometrias`: a mesma tétrada e os mesmos estados admitem duas conexões suaves de Lorentz: numa
>   tudo é torção e a 2ª ordem é zero; na outra a 1ª ordem é zero e a 2ª é o Riemann da métrica.
> * ★★★★★ `os_estados_sozinhos_nao_decidem`: onde o Riemann não é zero, nenhuma leitura só dos estados é a curvatura.
> * ★★★★★ `a_primeira_ordem_nula_fixa_o_transporte`: a hipótese que falta é a regra de transporte, e
>   a 1ª ordem nula a fixa: entre as conexões de Lorentz, a conexão é a de spin da tétrada, e só
>   ela.
> * ★★★★ `as_duas_ordens_sao_livres`: todo par (torção, curvatura) num ponto é realizado; uma ordem não dá a outra.
> * ★★★★ `a_volta_fecha_em_alguma_geometria`: o fecho em `±t` de `AsDuasOrdensNoTempoModular` acontece.
> * ★★★★ `a_escala_dos_relogios_e_a_torcao_tracial`: reescalar os relógios por `√F` sem mudar o transporte dá, na 1ª ordem, a
>   torção tracial do kernel com `A = dF/(2F)` (`CartanTracialSupplier`).
>
> Quando os estados são UMA família com os relógios na mesma álgebra, a regra sai dela: `AConexaoSaiDosEstados`. O que resta
> (o sinal do tempo no espaço dos relógios) está em `OSinalDoTempoNosRelogios`; ele sai do fluxo modular das cunhas em
> `OSinalDoTempoSaiDoFluxo`.
>
> Sem sorry, sem axioma além do trio.

**def** `TGLExt.AParedeDoTransporte.semTransporte`

> [DEF] SEM TRANSPORTE: a conexão nula, cada perna comparada como está.

```lean
def semTransporte : ConnectionField4 := fun _ _ => 0
```

**theorem** `TGLExt.AParedeDoTransporte.conexaoEm_sem` (proof elided · prova elidida)

```lean
theorem conexaoEm_sem (u y : Coordinate4) : conexaoEm semTransporte u y = 0 := …
```

**theorem** `TGLExt.AParedeDoTransporte.curvatura_sem` (proof elided · prova elidida)

```lean
theorem curvatura_sem (x u w : Coordinate4) : curvatura semTransporte x u w = 0 := …
```

**theorem** `TGLExt.AParedeDoTransporte.torcao_sem` (proof elided · prova elidida)

```lean
theorem torcao_sem (E : TensorField4) (x u w : Coordinate4) :
    torcao E semTransporte x u w = aoLongo E x u *ᵥ w - aoLongo E x w *ᵥ u := …
```

**theorem** `TGLExt.AParedeDoTransporte.sem_transporte_a_volta_e_um` (proof elided · prova elidida)

> ★★★★ A PAREDE, PRIMEIRA FACE: sem transporte, o cociclo da volta é `1` para todo lado `s` e todo `t`. O estado
> global sozinho não tem segunda ordem.

```lean
theorem sem_transporte_a_volta_e_um (E : TensorField4) (x u w v : Coordinate4) (s t : ℝ) :
    cocicloDaVolta L E semTransporte x u w v s t = 1 := …
```

**theorem** `TGLExt.AParedeDoTransporte.a_familia_global_nao_tem_volta` (proof elided · prova elidida)

> ★★★★ O MESMO PARA QUALQUER FAMÍLIA GLOBAL DE ESTADOS e qualquer polígono fechado de pontos: o produto dos cociclos é
> `1` em todo `t`.

```lean
theorem a_familia_global_nao_tem_volta {X : Type} (ρ : X → Matrix n n ℂ) (a : X) (l : List X) (t : ℝ) :
    aoLongoDosEstados (ρ a) (l.map ρ ++ [ρ a]) t = 1 := …
```

**theorem** `TGLExt.AParedeDoTransporte.sem_transporte_e_de_lorentz` (proof elided · prova elidida)

```lean
theorem sem_transporte_e_de_lorentz (U : Set Coordinate4) :
    SmoothConnectionOn U semTransporte ∧ DeLorentz U semTransporte := …
```

**theorem** `TGLExt.AParedeDoTransporte.sem_transporte_so_ha_torcao` (proof elided · prova elidida)

> ★★★★ SEM TRANSPORTE, A GEOMETRIA FICA NA PRIMEIRA ORDEM: a primeira ordem do cociclo é o relógio de `−dE(u,w)`.

```lean
theorem sem_transporte_so_ha_torcao (E : TensorField4) (x u w : Coordinate4)
    (hE : ∀ i j, DifferentiableAt ℝ (fun y => E y i j) x) :
    HasDerivAt (fun s => gerador (cocicloDoParalelogramo L E semTransporte x u w s))
      (-(L.relogio (aoLongo E x u *ᵥ w - aoLongo E x w *ᵥ u))) 0 := …
```

**theorem** `TGLExt.AParedeDoTransporte.as_duas_ordens_nao_somem_juntas` (proof elided · prova elidida)

> ★★★★ A CURVATURA NÃO SOME, MUDA DE ORDEM: se sem transporte a primeira ordem também é nula no aberto, o Riemann da
> métrica é zero ali.

```lean
theorem as_duas_ordens_nao_somem_juntas (U : Set Coordinate4) (hU : IsOpen U) (E D : TensorField4)
    (hE : SmoothMatrixOn U E) (hD : SmoothMatrixOn U D) (hED : ∀ x ∈ U, E x * D x = 1)
    (hDE : ∀ x ∈ U, D x * E x = 1) (h : PrimeiraOrdemNula L U E semTransporte) (x : Coordinate4) (hx : x ∈ U)
    (i j : Fin 4) : coordinateCurvature (frameLeviCivita E D) x i j = 0 := …
```

**theorem** `TGLExt.AParedeDoTransporte.os_mesmos_estados_duas_geometrias` (proof elided · prova elidida)

> ★★★★★ **A PAREDE**: a mesma tétrada, os mesmos estados, e duas conexões suaves de Lorentz. Numa a segunda ordem é zero em
> toda volta e tudo está na primeira; na outra a primeira é zero e a segunda é o tensor de Riemann da métrica.

```lean
theorem os_mesmos_estados_duas_geometrias (U : Set Coordinate4) (hU : IsOpen U) (E D : TensorField4)
    (hE : SmoothMatrixOn U E) (hD : SmoothMatrixOn U D) (hED : ∀ x ∈ U, E x * D x = 1)
    (hDE : ∀ x ∈ U, D x * E x = 1) :
    (SmoothConnectionOn U semTransporte ∧ DeLorentz U semTransporte ∧
      ∀ x u w v s t, cocicloDaVolta L E semTransporte x u w v s t = 1) ∧
    (SmoothConnectionOn U (conexaoDeSpin E D) ∧ DeLorentz U (conexaoDeSpin E D) ∧
      PrimeiraOrdemNula L U E (conexaoDeSpin E D) ∧
      SegundaOrdemLida L U E (conexaoDeSpin E D) fun x i j => coordinateCurvature (frameLeviCivita E D) x i j) := …
```

**theorem** `TGLExt.AParedeDoTransporte.os_estados_sozinhos_nao_decidem` (proof elided · prova elidida)

> ★★★★★ **OS ESTADOS SOZINHOS NÃO DECIDEM A CURVATURA**: onde o Riemann da métrica não é zero, nenhuma matriz `R` lida só dos
> estados é a curvatura de toda conexão de Lorentz deles.

```lean
theorem os_estados_sozinhos_nao_decidem (U : Set Coordinate4) (hU : IsOpen U) (E D : TensorField4)
    (hE : SmoothMatrixOn U E) (hD : SmoothMatrixOn U D) (hED : ∀ x ∈ U, E x * D x = 1)
    (hDE : ∀ x ∈ U, D x * E x = 1) (x : Coordinate4) (hx : x ∈ U) (i j : Fin 4)
    (hR : coordinateCurvature (frameLeviCivita E D) x i j ≠ 0) :
    ¬ ∃ R : Tensor4, ∀ ω : ConnectionField4, SmoothConnectionOn U ω → DeLorentz U ω →
      curvatura ω x (Pi.single i 1) (Pi.single j 1) = R := …
```

**theorem** `TGLExt.AParedeDoTransporte.a_primeira_ordem_nula_fixa_o_transporte` (proof elided · prova elidida)

> ★★★★★ **A HIPÓTESE QUE FALTA É A REGRA DE TRANSPORTE, E A PRIMEIRA ORDEM NULA A FIXA**: entre as conexões de Lorentz, a
> primeira ordem do cociclo é nula em `U` se e só se a conexão é a conexão de spin da tétrada.

```lean
theorem a_primeira_ordem_nula_fixa_o_transporte (U : Set Coordinate4) (hU : IsOpen U) (E D : TensorField4)
    (ω : ConnectionField4) (hE : SmoothMatrixOn U E) (hED : ∀ x ∈ U, E x * D x = 1)
    (hDE : ∀ x ∈ U, D x * E x = 1) (hL : DeLorentz U ω) :
    PrimeiraOrdemNula L U E ω ↔ ∀ x ∈ U, ω x = conexaoDeSpin E D x := …
```

**def** `TGLExt.AParedeDoTransporte.campoRadial`

> [DEF] O campo afim `C + ½ Σ_ν y^ν M_ν`.

```lean
def campoRadial (C : Tensor4) (M : Fin 4 → Tensor4) : TensorField4 := fun y => C + (1 / 2 : ℝ) • ∑ ν, y ν • M ν
```

**theorem** `TGLExt.AParedeDoTransporte.campoRadial_derivada` (proof elided · prova elidida)

```lean
theorem campoRadial_derivada (C : Tensor4) (M : Fin 4 → Tensor4) (x : Coordinate4) (a b : Fin 4) :
    HasFDerivAt (fun y => campoRadial C M y a b)
      ((1 / 2 : ℝ) • ∑ ν, (M ν a b) • (ContinuousLinearMap.proj ν : Coordinate4 →L[ℝ] ℝ)) x := …
```

**theorem** `TGLExt.AParedeDoTransporte.campoRadial_jato` (proof elided · prova elidida)

```lean
theorem campoRadial_jato (C : Tensor4) (M : Fin 4 → Tensor4) (x : Coordinate4) (i : Fin 4) :
    tensorFieldJet (campoRadial C M) x i = (1 / 2 : ℝ) • M i := …
```

**theorem** `TGLExt.AParedeDoTransporte.campoRadial_suave` (proof elided · prova elidida)

```lean
theorem campoRadial_suave (U : Set Coordinate4) (C : Tensor4) (M : Fin 4 → Tensor4) :
    SmoothMatrixOn U (campoRadial C M) := …
```

**theorem** `TGLExt.AParedeDoTransporte.as_duas_ordens_sao_livres` (proof elided · prova elidida)

> ★★★★ TODO PAR (TORÇÃO, CURVATURA) É REALIZADO: dados `T₀(i,j)` antissimétrico e `R₀(i,j)` antissimétrico, existem tétrada e
> conexão suaves, com `E(0) = 1`, cuja primeira ordem na origem é `T₀` e cuja segunda ordem é `R₀`. Uma ordem não dá a outra.

```lean
theorem as_duas_ordens_sao_livres (T0 : Fin 4 → Fin 4 → Coordinate4) (R0 : Fin 4 → Fin 4 → Tensor4)
    (hT : ∀ i j, T0 j i = -T0 i j) (hR : ∀ i j, R0 j i = -R0 i j) :
    ∃ (E : TensorField4) (ω : ConnectionField4), SmoothMatrixOn Set.univ E ∧ SmoothConnectionOn Set.univ ω ∧
      E 0 = 1 ∧ (∀ y μ, ω y μ ∈ Submodule.span ℝ (Set.range fun p : Fin 4 × Fin 4 => R0 p.1 p.2)) ∧
      (∀ i j, torcao E ω 0 (Pi.single i 1) (Pi.single j 1) = T0 i j) ∧
      ∀ i j, curvatura ω 0 (Pi.single i 1) (Pi.single j 1) = R0 i j := …
```

**theorem** `TGLExt.AParedeDoTransporte.a_volta_fecha_em_alguma_geometria` (proof elided · prova elidida)

> ★★★★ HÁ GEOMETRIA ONDE A VOLTA FECHA: para todo `t ≠ 0` existem tétrada e conexão suaves com a volta do cociclo
> transportado fechada em `±t` na origem, em todos os planos coordenados. A curvatura ali é `4t²·(e_i ∧ e_j)`.

```lean
theorem a_volta_fecha_em_alguma_geometria (K : LeituraDeClifford n) {t : ℝ} (ht : t ≠ 0) :
    ∃ (E : TensorField4) (ω : ConnectionField4), SmoothMatrixOn Set.univ E ∧ SmoothConnectionOn Set.univ ω ∧
      E 0 = 1 ∧ (∀ y μ, (ω y μ)ᵀ = -ω y μ) ∧
      (∀ i j, Fecha K E ω 0 (Pi.single i 1) (Pi.single j 1) t ∧ Fecha K E ω 0 (Pi.single i 1) (Pi.single j 1) (-t)) ∧
      ∀ i j, curvatura ω 0 (Pi.single i 1) (Pi.single j 1) =
        (4 * t ^ 2) • (Matrix.vecMulVec (Pi.single i 1) (Pi.single j 1) -
          Matrix.vecMulVec (Pi.single j 1) (Pi.single i 1)) := …
```

**theorem** `TGLExt.AParedeDoTransporte.a_escala_dos_relogios_e_a_torcao_tracial` (proof elided · prova elidida)

> ★★★★ A TORÇÃO TRACIAL DA TGL É PRIMEIRA ORDEM: se os relógios são reescalados por `√F` e o transporte não muda, a
> primeira ordem do cociclo é a torção tracial do kernel com `A = dF/(2F)`.

```lean
theorem a_escala_dos_relogios_e_a_torcao_tracial (E D : TensorField4) (ω : ConnectionField4) (F : Coordinate4 → ℝ)
    (x : Coordinate4) (hED : D x * E x = 1) (hF : 0 < F x) (dF : DifferentiableAt ℝ F x)
    (hE : ∀ i j, DifferentiableAt ℝ (fun y => E y i j) x) (hT : ∀ u w, torcao E ω x u w = 0) (b c a : Fin 4) :
    (((Real.sqrt (F x))⁻¹ • D x) *ᵥ
      torcao (fun y => Real.sqrt (F y) • E y) ω x (Pi.single b 1) (Pi.single c 1)) a =
      TracialTorsion.torsion (CartanTracialSupplier.cartanA (F x) fun μ => coordinatePartial F x μ) a c b := …
```

### `TGLExt.APassadaDaClasse` · v421 · 18 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/APassadaDaClasse.lean)

> # A passada da classe de Horn
>
> A máquina conta os marcadores `litT` de cada cláusula, saturando a contagem em dois. O primeiro
> marcador muda o estado de zero para um; ao atingir dois, toda a entrada restante é drenada e a
> saída é `false`. O terminador `fimC` zera a contagem. Se `fimF` aparece antes de uma cláusula com
> dois positivos, a máquina drena o separador e emite `true`.
>
> Prova-se `classe_run`: da fita de `f`, a máquina para com `[eHornBit f]` na saída em no
> máximo `|codificaSoFormula f| + 4` passos; daí `a_passada_da_classe : PassadaDaClasse`.

**def** `TGLExt.APassadaDaClasse.proximaContagem`

> A contagem tem três estados e satura em dois.

```lean
private def proximaContagem (n : Fin 3) : Fin 3 :=
  if n = 0 then 1 else 2
```

**def** `TGLExt.APassadaDaClasse.classeAux`

> Resultado da varredura a partir de uma contagem já acumulada na cláusula atual.

```lean
private def classeAux (n : Fin 3) : List Simbolo → Bool
  | [] => true
  | .litT :: rest =>
      if proximaContagem n = 2 then false else classeAux (proximaContagem n) rest
  | .fimC :: rest => classeAux 0 rest
  | .fimF :: _ => true
  | _ :: rest => classeAux n rest
```

**def** `TGLExt.APassadaDaClasse.classeNaFita`

> Resultado da varredura começando sem positivos na cláusula atual.

```lean
private def classeNaFita (entrada : List Simbolo) : Bool := classeAux 0 entrada
```

**inductive** `TGLExt.APassadaDaClasse.ClasseLabel`

> Controle finito com três estados de contagem, drenagem e emissão booleana.

```lean
inductive ClasseLabel : Type
  | le (n : Fin 3) | drena (b : Bool) | emite (b : Bool) | fim
  deriving DecidableEq, Fintype
```

**def** `TGLExt.APassadaDaClasse.classeProgram`

> Programa sem trabalho: um segundo `litT` na mesma cláusula inicia a rejeição.

```lean
def classeProgram : Program Simbolo Bool where
  Label := ClasseLabel
  main := .le 0
  op
    | .le n => .popInput (.drena true) fun
        | .litT =>
            let m := proximaContagem n
            if m = 2 then .drena false else .le m
        | .fimC => .le 0
        | .fimF => .drena true
        | _ => .le n
    | .drena b => .popInput (.emite b) (fun _ => .drena b)
    | .emite b => .pushOutput b .fim
    | .fim => .halt
```

**def** `TGLExt.APassadaDaClasse.classeCfg`

> Configuração sem recursos auxiliares, com entrada, saída e buffer explícitos.

```lean
def classeCfg (rotulo : ClasseLabel) (entrada : List Simbolo) (saida : List Bool)
    (buffer : Option Simbolo := none) : BuilderCfg classeProgram :=
  { initialCfg classeProgram entrada with
    label := some rotulo
    buffer₁ := buffer
    output := saida }
```

**theorem** `TGLExt.APassadaDaClasse.classe_compor` (proof elided · prova elidida)

```lean
private theorem classe_compor {α : Type} (F : Option α → Option α)
    {n m : ℕ} {x y z : Option α}
    (hxy : F^[n] x = y) (hyz : F^[m] y = z) : F^[m + n] x = z := …
```

**theorem** `TGLExt.APassadaDaClasse.classe_drena_eval` (proof elided · prova elidida)

> A drenagem consome toda a entrada e termina com o buffer limpo.

```lean
private theorem classe_drena_eval (b : Bool) (entrada : List Simbolo) (saida : List Bool)
    (buffer : Option Simbolo) :
    (flip Option.bind (step classeProgram))^[entrada.length + 1]
      (some (classeCfg (.drena b) entrada saida buffer)) =
      some (classeCfg (.emite b) [] saida none) := …
```

**theorem** `TGLExt.APassadaDaClasse.classe_drena_halt_eval` (proof elided · prova elidida)

> Drenagem, emissão e parada custam o comprimento do resto mais três passos.

```lean
private theorem classe_drena_halt_eval (b : Bool) (entrada : List Simbolo) (saida : List Bool)
    (buffer : Option Simbolo) :
    (flip Option.bind (step classeProgram))^[entrada.length + 3]
      (some (classeCfg (.drena b) entrada saida buffer)) =
      some (haltCfg classeProgram (b :: saida)) := …
```

**def** `TGLExt.APassadaDaClasse.classeAux_run`

> Execução total em no máximo `|entrada|+4` passos, com entrada e buffer limpos na parada.

```lean
private def classeAux_run (n : Fin 3) (entrada : List Simbolo) (saida : List Bool)
    (buffer : Option Simbolo) :
    EvalsToInTime (step classeProgram)
      (classeCfg (.le n) entrada saida buffer)
      (some (haltCfg classeProgram (classeAux n entrada :: saida)))
      (entrada.length + 4) := …
```

**theorem** `TGLExt.APassadaDaClasse.classeAux_ticks` (proof elided · prova elidida)

> Os ticks de um índice não alteram a contagem.

```lean
private theorem classeAux_ticks (n : Fin 3) (i : ℕ) (rest : List Simbolo) :
    classeAux n (List.replicate i Simbolo.tick ++ rest) = classeAux n rest := …
```

**theorem** `TGLExt.APassadaDaClasse.classeAux_um_corpo` (proof elided · prova elidida)

> Depois de um positivo, outro positivo no corpo rejeita; sem positivos, `fimC` zera a conta.

```lean
private theorem classeAux_um_corpo (C : List (ℕ × Bool)) (rest : List Simbolo) :
    classeAux 1 (C.flatMap codificaLiteral ++ Simbolo.fimC :: rest) =
      if (positivos C).length = 0 then classeAux 0 rest else false := …
```

**theorem** `TGLExt.APassadaDaClasse.classeAux_zero_corpo` (proof elided · prova elidida)

> A varredura de uma cláusula aceita exatamente quando ela tem no máximo um positivo.

```lean
private theorem classeAux_zero_corpo (C : List (ℕ × Bool)) (rest : List Simbolo) :
    classeAux 0 (C.flatMap codificaLiteral ++ Simbolo.fimC :: rest) =
      if (positivos C).length ≤ 1 then classeAux 0 rest else false := …
```

**theorem** `TGLExt.APassadaDaClasse.fita_cons` (proof elided · prova elidida)

> A fita de uma fórmula não vazia é a primeira cláusula seguida da fita da cauda.

```lean
private theorem fita_cons (C : List (ℕ × Bool)) (f : FormulaCrua) :
    codificaSoFormula (C :: f) = codificaClausula C ++ codificaSoFormula f := …
```

**theorem** `TGLExt.APassadaDaClasse.classeNaFita_codifica` (proof elided · prova elidida)

> Na fita canônica, a varredura calcula exatamente o bit da classe de Horn.

```lean
private theorem classeNaFita_codifica (f : FormulaCrua) :
    classeNaFita (codificaSoFormula f) = eHornBit f := …
```

**def** `TGLExt.APassadaDaClasse.classe_run`

> Execução da passada em toda fórmula tipada, com cota linear `N+4`.

```lean
def classe_run (f : FormulaCrua) :
    EvalsToInTime (step classeProgram)
      (initialCfg classeProgram (codificaSoFormula f))
      (some (haltCfg classeProgram [eHornBit f]))
      ((codificaSoFormula f).length + 4) := by
  have h := classeAux_run 0 (codificaSoFormula f) [] none
  have hc : classeAux 0 (codificaSoFormula f) = eHornBit f := by
    simpa [classeNaFita] using classeNaFita_codifica f
  rw [hc] at h
  exact h
```

**def** `TGLExt.APassadaDaClasse.classe_computaEmTempoPolinomial`

> A passada da classe tem TM2 de tempo polinomial, com relógio `N+4`.

```lean
noncomputable def classe_computaEmTempoPolinomial :
    TM2ComputableInPolyTime codificaSoFormula codificaSaida eHornBit := …
```

**theorem** `TGLExt.APassadaDaClasse.a_passada_da_classe` (proof elided · prova elidida)

> A passada da fita da fórmula ao bit `eHornBit f` existe.

```lean
theorem a_passada_da_classe : PassadaDaClasse := …
```

### `TGLExt.APassadaDaMarca` · v421 · 40 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/APassadaDaMarca.lean)

> # A passada da marca da unidade
>
> A primeira palavra carrega a unidade no primeiro contador. Cada lado é lido com seu sinal no
> controle: os ticks são emitidos e descontados da unidade, enquanto o segundo contador guarda a
> parte descontada. O excesso de ticks fica no controle. O teste final do primeiro contador distingue
> igualdade, déficit e excesso; a cópia no segundo contador restaura então a unidade. Um positivo
> igual à unidade marca a cláusula inteira. Como as emissões acrescentam à esquerda, a varredura
> produz diretamente as cláusulas e os lados na ordem reversa.
>
> Prova-se `marca_run`: de `fitaDaMarca (o, f)`, a máquina para com `formulaMarcada (o, f)` na
> saída em no máximo `7 · |fitaDaMarca (o, f)| + 4` passos; daí
> `a_passada_da_marca : PassadaDaMarca`.

**def** `TGLExt.APassadaDaMarca.cabecaOriginal`

> A cabeça de um literal ainda não marcado.

```lean
private def cabecaOriginal (sinal : Bool) : Simbolo :=
  if sinal then Simbolo.litT else Simbolo.litF
```

**def** `TGLExt.APassadaDaMarca.cabecaDepois`

> A cabeça depois da comparação: igualdade negativa vira `zero`; positiva igual conserva `litT`.

```lean
private def cabecaDepois (restante : ℕ) (passou sinal : Bool) : Simbolo :=
  if passou then cabecaOriginal sinal
  else if restante = 0 then
    if sinal then Simbolo.litT else Simbolo.zero
  else cabecaOriginal sinal
```

**def** `TGLExt.APassadaDaMarca.caiDepois`

> O bit de queda da cláusula recebe um positivo exatamente igual à unidade.

```lean
private def caiDepois (restante : ℕ) (passou cai sinal : Bool) : Bool :=
  if passou then cai else if restante = 0 then cai || sinal else cai
```

**def** `TGLExt.APassadaDaMarca.fimComBit`

> O terminador emitido a partir do bit de queda da cláusula.

```lean
private def fimComBit (cai : Bool) : Simbolo :=
  if cai then Simbolo.um else Simbolo.fimC
```

**inductive** `TGLExt.APassadaDaMarca.MarcaLabel`

> Controle da carga, da comparação unária e da emissão reversa.

```lean
inductive MarcaLabel : Type
  | carga | incrementaCarga | sepSemUnidade
  | inicio (semUnidade cai : Bool)
  | retoma (semUnidade cai : Bool) (proximo : Simbolo)
  | ticks (semUnidade cai sinal passou : Bool)
  | emiteTick (semUnidade cai sinal passou : Bool)
  | desconta (semUnidade cai sinal passou : Bool)
  | incrementaCopia (semUnidade cai sinal passou : Bool)
  | fimTicks (semUnidade cai sinal passou : Bool) (proximo : Simbolo)
  | repoeTeste (semUnidade cai sinal : Bool) (proximo : Simbolo)
  | cabecaZero (semUnidade cai sinal passou : Bool) (proximo : Simbolo)
  | cabecaNaoZero (semUnidade cai sinal : Bool) (proximo : Simbolo)
  | restaura (semUnidade cai : Bool) (proximo : Simbolo)
  | incrementaRestaura (semUnidade cai : Bool) (proximo : Simbolo)
  | fimClausula (semUnidade cai : Bool)
  | empurraFimF | empurraSep | drena | limpaC1 | limpaC2 | fim
  deriving DecidableEq, Fintype
```

**def** `TGLExt.APassadaDaMarca.despacha`

> O símbolo já consumido na fronteira de um lado determina a fase seguinte.

```lean
private def despacha (semUnidade cai : Bool) : Simbolo → MarcaLabel
  | .litT => .ticks semUnidade cai true semUnidade
  | .litF => .ticks semUnidade cai false semUnidade
  | .fimC => .fimClausula semUnidade cai
  | .fimF => .empurraFimF
  | _ => .inicio semUnidade cai
```

**def** `TGLExt.APassadaDaMarca.marcaProgram`

> Programa com dois contadores e sem fitas de trabalho.

```lean
def marcaProgram : Program Simbolo Simbolo where …
```

**def** `TGLExt.APassadaDaMarca.marcaCfg`

> Configuração com os dois contadores, o buffer, o teste e a saída explícitos.

```lean
def marcaCfg (rotulo : MarcaLabel) (entrada saida : List Simbolo)
    (contador₁ contador₂ : List Unit) (buffer : Option Simbolo := none)
    (teste : Bool := false) : BuilderCfg marcaProgram :=
  { initialCfg marcaProgram entrada with
    label := some rotulo
    buffer₁ := buffer
    test := teste
    output := saida
    counter₁ := contador₁
    counter₂ := contador₂ }
```

**theorem** `TGLExt.APassadaDaMarca.marca_compor` (proof elided · prova elidida)

```lean
private theorem marca_compor {α : Type} (F : Option α → Option α)
    {n m : ℕ} {x y z : Option α}
    (hxy : F^[n] x = y) (hyz : F^[m] y = z) : F^[m + n] x = z := …
```

**def** `TGLExt.APassadaDaMarca.marca_evals`

```lean
private def marca_evals {c d : BuilderCfg marcaProgram} {n : ℕ}
    (h : (flip Option.bind (step marcaProgram))^[n] (some c) = some d) :
    EvalsToInTime (step marcaProgram) c (some d) n :=
  ⟨⟨n, h⟩, le_rfl⟩
```

**theorem** `TGLExt.APassadaDaMarca.replicate_mais_um` (proof elided · prova elidida)

```lean
private theorem replicate_mais_um {α : Type} (n : ℕ) (a : α) (rest : List α) :
    List.replicate n a ++ a :: rest = List.replicate (n + 1) a ++ rest := …
```

**theorem** `TGLExt.APassadaDaMarca.sub_add_min` (proof elided · prova elidida)

```lean
private theorem sub_add_min (i j : ℕ) : i - j + min i j = i := …
```

**theorem** `TGLExt.APassadaDaMarca.codificaLiteral_abre` (proof elided · prova elidida)

```lean
private theorem codificaLiteral_abre (j : ℕ) (b : Bool) :
    codificaLiteral (j, b) = cabecaOriginal b :: List.replicate j Simbolo.tick := …
```

**theorem** `TGLExt.APassadaDaMarca.codificaClausula_abre` (proof elided · prova elidida)

```lean
private theorem codificaClausula_abre (j : ℕ) (b : Bool) (C : List (ℕ × Bool)) :
    codificaClausula ((j, b) :: C) = cabecaOriginal b ::
      (List.replicate j Simbolo.tick ++ C.flatMap codificaLiteral ++ [Simbolo.fimC]) := …
```

**theorem** `TGLExt.APassadaDaMarca.comprimento_codificaLiteral` (proof elided · prova elidida)

```lean
private theorem comprimento_codificaLiteral (j : ℕ) (b : Bool) :
    (codificaLiteral (j, b)).length = j + 1 := …
```

**theorem** `TGLExt.APassadaDaMarca.comprimento_codificaClausula_cons` (proof elided · prova elidida)

```lean
private theorem comprimento_codificaClausula_cons (j : ℕ) (b : Bool)
    (C : List (ℕ × Bool)) :
    (codificaClausula ((j, b) :: C)).length =
      j + 1 + (C.flatMap codificaLiteral).length + 1 := …
```

**theorem** `TGLExt.APassadaDaMarca.cabecaOriginal_naoTick` (proof elided · prova elidida)

```lean
private theorem cabecaOriginal_naoTick (b : Bool) :
    cabecaOriginal b ≠ Simbolo.tick := …
```

**theorem** `TGLExt.APassadaDaMarca.cabecaDepois_none` (proof elided · prova elidida)

```lean
private theorem cabecaDepois_none (j : ℕ) (b : Bool) :
    cabecaDepois (0 - j) (true || decide (0 < j)) b = cabecaMarcada none (j, b) := …
```

**theorem** `TGLExt.APassadaDaMarca.caiDepois_none` (proof elided · prova elidida)

```lean
private theorem caiDepois_none (cai : Bool) (j : ℕ) (b : Bool) :
    caiDepois (0 - j) (true || decide (0 < j)) cai b =
      (cai || caiAClausula none [(j, b)]) := …
```

**theorem** `TGLExt.APassadaDaMarca.cabecaDepois_some` (proof elided · prova elidida)

```lean
private theorem cabecaDepois_some (i j : ℕ) (b : Bool) :
    cabecaDepois (i - j) (false || decide (i < j)) b = cabecaMarcada (some i) (j, b) := …
```

**theorem** `TGLExt.APassadaDaMarca.caiDepois_some` (proof elided · prova elidida)

```lean
private theorem caiDepois_some (cai : Bool) (i j : ℕ) (b : Bool) :
    caiDepois (i - j) (false || decide (i < j)) cai b =
      (cai || caiAClausula (some i) [(j, b)]) := …
```

**theorem** `TGLExt.APassadaDaMarca.caiAClausula_cons` (proof elided · prova elidida)

```lean
private theorem caiAClausula_cons (o : Option ℕ) (p : ℕ × Bool)
    (C : List (ℕ × Bool)) :
    caiAClausula o (p :: C) = (caiAClausula o [p] || caiAClausula o C) := …
```

**theorem** `TGLExt.APassadaDaMarca.marca_carga_ticks_eval` (proof elided · prova elidida)

> A carga de ticks termina no separador e conserva qualquer prefixo já contado.

```lean
private theorem marca_carga_ticks_eval (i : ℕ) (rest saida : List Simbolo)
    (contador : List Unit) (buffer : Option Simbolo) :
    (flip Option.bind (step marcaProgram))^[2 * i + 1]
      (some (marcaCfg .carga (List.replicate i Simbolo.tick ++ Simbolo.sep :: rest)
        saida contador [] buffer)) =
      some (marcaCfg (.inicio false false) rest saida
        (List.replicate i () ++ contador) [] (some Simbolo.sep)) := …
```

**def** `TGLExt.APassadaDaMarca.marca_carga_run`

> A carga da palavra da unidade tem cota linear e deixa o segundo contador vazio.

```lean
private def marca_carga_run (o : Option ℕ) (rest : List Simbolo) :
    EvalsToInTime (step marcaProgram)
      (initialCfg marcaProgram (palavraDaUnidade o ++ Simbolo.sep :: rest))
      (some (marcaCfg (.inicio o.isNone false) rest []
        (List.replicate (o.getD 0) ()) [] (some Simbolo.sep)))
      (2 * (palavraDaUnidade o).length + 1) := by
  cases o with
  | none =>
      exact ⟨⟨2, by rfl⟩, by simp [palavraDaUnidade]⟩
  | some i =>
      have h := marca_carga_ticks_eval i rest [] [] none
      simp only [List.append_nil] at h
      exact ⟨⟨2 * i + 1,
        by simpa [palavraDaUnidade, marcaCfg, initialCfg, marcaProgram] using h⟩,
        by simp [palavraDaUnidade]⟩
```

**def** `TGLExt.APassadaDaMarca.marca_ticks_run`

> Cada tick é emitido e descontado; a cópia guarda exatamente a parte não excedente.

```lean
private def marca_ticks_run (semUnidade cai sinal passou : Bool) (j r c : ℕ)
    (proximo : Simbolo) (rest saida : List Simbolo) (buffer : Option Simbolo)
    (teste : Bool) (hprox : proximo ≠ Simbolo.tick) :
    Σ testeFinal : Bool, EvalsToInTime (step marcaProgram)
      (marcaCfg (.ticks semUnidade cai sinal passou)
        (List.replicate j Simbolo.tick ++ proximo :: rest) saida
        (List.replicate r ()) (List.replicate c ()) buffer teste)
      (some (marcaCfg
        (.fimTicks semUnidade cai sinal (passou || decide (r < j)) proximo)
        rest (List.replicate j Simbolo.tick ++ saida)
        (List.replicate (r - j) ()) (List.replicate (c + min r j) ())
        (some proximo) testeFinal))
      (4 * j + 1) := …
```

**def** `TGLExt.APassadaDaMarca.marca_restaura_run`

> A cópia devolve todas as unidades descontadas ao primeiro contador.

```lean
private def marca_restaura_run (semUnidade cai : Bool) (proximo : Simbolo)
    (r c : ℕ) (rest saida : List Simbolo) (teste : Bool) :
    EvalsToInTime (step marcaProgram)
      (marcaCfg (.restaura semUnidade cai proximo) rest saida
        (List.replicate r ()) (List.replicate c ()) (some proximo) teste)
      (some (marcaCfg (.retoma semUnidade cai proximo) rest saida
        (List.replicate (r + c) ()) [] (some proximo) false))
      (2 * c + 1) := …
```

**def** `TGLExt.APassadaDaMarca.marca_cabeca_restaura_run`

> O teste do resto emite a cabeça e restaura a unidade em tempo proporcional à cópia.

```lean
private def marca_cabeca_restaura_run (semUnidade cai sinal passou : Bool)
    (r c : ℕ) (proximo : Simbolo) (rest saida : List Simbolo) (teste : Bool) :
    EvalsToInTime (step marcaProgram)
      (marcaCfg (.fimTicks semUnidade cai sinal passou proximo) rest saida
        (List.replicate r ()) (List.replicate c ()) (some proximo) teste)
      (some (marcaCfg (.retoma semUnidade (caiDepois r passou cai sinal) proximo)
        rest (cabecaDepois r passou sinal :: saida)
        (List.replicate (r + c) ()) [] (some proximo) false))
      (2 * c + 4) := …
```

**def** `TGLExt.APassadaDaMarca.marca_lado_bruto_run`

> Execução bruta de um lado, antes de identificar a cabeça e o bit com as definições tipadas.

```lean
private def marca_lado_bruto_run (semUnidade cai : Bool) (i j : ℕ) (b : Bool)
    (proximo : Simbolo) (rest saida : List Simbolo) (hprox : proximo ≠ Simbolo.tick) :
    EvalsToInTime (step marcaProgram)
      (marcaCfg (.retoma semUnidade cai (cabecaOriginal b))
        (List.replicate j Simbolo.tick ++ proximo :: rest) saida
        (List.replicate i ()) [] (some (cabecaOriginal b)))
      (some (marcaCfg
        (.retoma semUnidade (caiDepois (i - j) (semUnidade || decide (i < j)) cai b) proximo)
        rest (cabecaDepois (i - j) (semUnidade || decide (i < j)) b ::
          List.replicate j Simbolo.tick ++ saida)
        (List.replicate (i - j + min i j) ()) [] (some proximo)))
      (6 * j + 6) := …
```

**def** `TGLExt.APassadaDaMarca.marca_lado_run`

> Um lado completo acrescenta sua forma marcada e restaura os dois contadores.

```lean
private def marca_lado_run (o : Option ℕ) (cai : Bool) (j : ℕ) (b : Bool)
    (proximo : Simbolo) (rest saida : List Simbolo) (hprox : proximo ≠ Simbolo.tick) :
    EvalsToInTime (step marcaProgram)
      (marcaCfg (.retoma o.isNone cai (cabecaOriginal b))
        (List.replicate j Simbolo.tick ++ proximo :: rest) saida
        (List.replicate (o.getD 0) ()) [] (some (cabecaOriginal b)))
      (some (marcaCfg (.retoma o.isNone (cai || caiAClausula o [(j, b)]) proximo)
        rest (ladoMarcado o (j, b) ++ saida)
        (List.replicate (o.getD 0) ()) [] (some proximo)))
      (6 * j + 6) := …
```

**def** `TGLExt.APassadaDaMarca.marca_restoClausula_run`

> Da cabeça já lida ao fim da cláusula, os lados são emitidos em ordem reversa.

```lean
private def marca_restoClausula_run (o : Option ℕ) (cai : Bool) (p : ℕ × Bool)
    (C : List (ℕ × Bool)) (rest saida : List Simbolo) :
    EvalsToInTime (step marcaProgram)
      (marcaCfg (.retoma o.isNone cai (cabecaOriginal p.2))
        (List.replicate p.1 Simbolo.tick ++ C.flatMap codificaLiteral ++ Simbolo.fimC :: rest)
        saida (List.replicate (o.getD 0) ()) [] (some (cabecaOriginal p.2)))
      (some (marcaCfg (.inicio o.isNone false) rest
        (fimComBit (cai || caiAClausula o (p :: C)) ::
          (p :: C).reverse.flatMap (ladoMarcado o) ++ saida)
        (List.replicate (o.getD 0) ()) [] (some Simbolo.fimC)))
      (6 * (codificaClausula (p :: C)).length) := …
```

**def** `TGLExt.APassadaDaMarca.marca_clausula_run`

> Uma cláusula tipada é transformada em seu bloco marcado, com a unidade restaurada.

```lean
private def marca_clausula_run (o : Option ℕ) (C : List (ℕ × Bool))
    (rest saida : List Simbolo) (buffer : Option Simbolo) :
    EvalsToInTime (step marcaProgram)
      (marcaCfg (.inicio o.isNone false) (codificaClausula C ++ rest) saida
        (List.replicate (o.getD 0) ()) [] buffer)
      (some (marcaCfg (.inicio o.isNone false) rest (clausulaMarcada o C ++ saida)
        (List.replicate (o.getD 0) ()) [] (some Simbolo.fimC)))
      (6 * (codificaClausula C).length + 1) := …
```

**theorem** `TGLExt.APassadaDaMarca.fita_cons` (proof elided · prova elidida)

```lean
private theorem fita_cons (C : List (ℕ × Bool)) (f : FormulaCrua) :
    codificaSoFormula (C :: f) = codificaClausula C ++ codificaSoFormula f := …
```

**def** `TGLExt.APassadaDaMarca.marca_ateFinal_run`

> A varredura das cláusulas termina imediatamente antes das duas emissões finais.

```lean
private def marca_ateFinal_run (o : Option ℕ) (f : FormulaCrua)
    (saida : List Simbolo) (buffer : Option Simbolo) :
    EvalsToInTime (step marcaProgram)
      (marcaCfg (.inicio o.isNone false) (codificaSoFormula f) saida
        (List.replicate (o.getD 0) ()) [] buffer)
      (some (marcaCfg .empurraFimF [Simbolo.sep]
        (f.reverse.flatMap (clausulaMarcada o) ++ saida)
        (List.replicate (o.getD 0) ()) [] (some Simbolo.fimF)))
      (7 * (codificaSoFormula f).length) := …
```

**theorem** `TGLExt.APassadaDaMarca.marca_drena_eval` (proof elided · prova elidida)

> A drenagem consome o separador final sem alterar os contadores.

```lean
private theorem marca_drena_eval (entrada saida : List Simbolo) (c1 c2 : List Unit)
    (buffer : Option Simbolo) (teste : Bool) :
    (flip Option.bind (step marcaProgram))^[entrada.length + 1]
      (some (marcaCfg .drena entrada saida c1 c2 buffer teste)) =
      some (marcaCfg .limpaC1 [] saida c1 c2 none teste) := …
```

**theorem** `TGLExt.APassadaDaMarca.marca_limpaC1_eval` (proof elided · prova elidida)

> O primeiro contador é esvaziado antes da parada.

```lean
private theorem marca_limpaC1_eval (i : ℕ) (saida : List Simbolo) (c2 : List Unit)
    (teste : Bool) :
    (flip Option.bind (step marcaProgram))^[i + 1]
      (some (marcaCfg .limpaC1 [] saida (List.replicate i ()) c2 none teste)) =
      some (marcaCfg .limpaC2 [] saida [] c2 none false) := …
```

**def** `TGLExt.APassadaDaMarca.marca_final_run`

> As emissões finais, a drenagem e as limpezas custam `i+7` passos.

```lean
private def marca_final_run (i : ℕ) (saida : List Simbolo) :
    EvalsToInTime (step marcaProgram)
      (marcaCfg .empurraFimF [Simbolo.sep] saida (List.replicate i ()) []
        (some Simbolo.fimF))
      (some (haltCfg marcaProgram (Simbolo.sep :: Simbolo.fimF :: saida)))
      (i + 7) := …
```

**def** `TGLExt.APassadaDaMarca.marca_depoisCarga_run`

> Depois da carga, a execução produz exatamente a fórmula marcada e limpa os recursos.

```lean
private def marca_depoisCarga_run (o : Option ℕ) (f : FormulaCrua) (buffer : Option Simbolo) :
    EvalsToInTime (step marcaProgram)
      (marcaCfg (.inicio o.isNone false) (codificaSoFormula f) []
        (List.replicate (o.getD 0) ()) [] buffer)
      (some (haltCfg marcaProgram (formulaMarcada (o, f))))
      (7 * (codificaSoFormula f).length + o.getD 0 + 7) := by
  have hF := marca_ateFinal_run o f [] buffer
  have hZ := marca_final_run (o.getD 0) (f.reverse.flatMap (clausulaMarcada o) ++ [])
  have h := EvalsToInTime.trans (step marcaProgram) _ _ _ _ _ hF hZ
  refine ⟨⟨h.steps, ?_⟩, ?_⟩
  · simpa [formulaMarcada] using h.evals_in_steps
  · exact h.steps_le_m.trans (by omega)
```

**def** `TGLExt.APassadaDaMarca.marca_run`

> Execução da passada em toda entrada tipada, com cota linear `7N+4`.

```lean
def marca_run (p : Option ℕ × FormulaCrua) :
    EvalsToInTime (step marcaProgram)
      (initialCfg marcaProgram (fitaDaMarca p))
      (some (haltCfg marcaProgram (formulaMarcada p)))
      (7 * (fitaDaMarca p).length + 4) := by
  rcases p with ⟨o, f⟩
  have hC := marca_carga_run o (codificaSoFormula f)
  have hR := marca_depoisCarga_run o f (some Simbolo.sep)
  have h := EvalsToInTime.trans (step marcaProgram) _ _ _ _ _ hC hR
  refine ⟨⟨h.steps, ?_⟩, ?_⟩
  · simpa [fitaDaMarca] using h.evals_in_steps
  · apply h.steps_le_m.trans
    cases o <;>
      simp [fitaDaMarca, palavraDaUnidade, List.length_append] <;> omega
```

**def** `TGLExt.APassadaDaMarca.marca_computaEmTempoPolinomial`

> A passada da marca tem TM2 de tempo polinomial, com relógio `7N+4`.

```lean
noncomputable def marca_computaEmTempoPolinomial :
    TM2ComputableInPolyTime fitaDaMarca id formulaMarcada := by
  let tempo : Polynomial ℕ := 7 * Polynomial.X + 4
  refine
    { tm := compile marcaProgram
      inputAlphabet := Equiv.refl _
      outputAlphabet := Equiv.refl _
      time := tempo
      outputsFun := ?_ }
  intro p
  have h := compile_evalsToInTime marcaProgram (marca_run p)
  simp only [compile, Equiv.refl, List.map_id]
  have hcompiled : Turing.TM2OutputsInTime (compile marcaProgram)
      (fitaDaMarca p) (some (formulaMarcada p)) (7 * (fitaDaMarca p).length + 4) := by
    unfold Turing.TM2OutputsInTime
    simp only [Option.map_some]
    rw [← encodeCfg_initialCfg, ← encodeCfg_haltCfg]
    exact h
  refine ⟨hcompiled.toEvalsTo, hcompiled.steps_le_m.trans ?_⟩
  simp [tempo, Polynomial.eval_add, Polynomial.eval_mul, Polynomial.eval_ofNat, Polynomial.eval_X]
```

**theorem** `TGLExt.APassadaDaMarca.a_passada_da_marca` (proof elided · prova elidida)

> A passada da fita da marca à fórmula marcada existe.

```lean
theorem a_passada_da_marca : PassadaDaMarca := …
```

### `TGLExt.APassadaDaUnidade` · v421 · 20 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/APassadaDaUnidade.lean)

> # A passada da primeira unidade positiva
>
> No começo de uma cláusula, `litT` inicia a contagem dos ticks do índice em `counter₁`. Se o
> primeiro símbolo depois dos ticks for `fimC`, a cláusula é exatamente uma unidade positiva: o
> contador é convertido em ticks na saída e a entrada restante é drenada. Nos demais casos o
> contador é esvaziado e a cláusula é descartada até `fimC`. Em `fimF`, sem unidade anterior, a
> máquina emite `um` e drena o separador.
>
> Prova-se `unidade_run`: da fita de `f`, a máquina para com `palavraDaUnidade (unidade f)` na
> saída em no máximo `4 · |codificaSoFormula f|` passos; daí
> `a_passada_da_unidade : PassadaDaUnidade`.

**inductive** `TGLExt.APassadaDaUnidade.UnidadeLabel`

> Controle da varredura, da contagem unária e da emissão da palavra da unidade.

```lean
inductive UnidadeLabel : Type
  | inicio | ticks | incrementa | pula | limpa
  | emiteTicks | emiteTick | emiteUm | drena | fim
  deriving DecidableEq, Fintype
```

**def** `TGLExt.APassadaDaUnidade.unidadeProgram`

> Programa com um único contador e sem fitas de trabalho.

```lean
def unidadeProgram : Program Simbolo Simbolo where
  Label := UnidadeLabel
  main := .inicio
  op
    | .inicio => .popInput .emiteUm fun
        | .litT => .ticks
        | .fimC => .inicio
        | .fimF => .emiteUm
        | _ => .pula
    | .ticks => .popInput .limpa fun
        | .tick => .incrementa
        | .fimC => .emiteTicks
        | _ => .limpa
    | .incrementa => .inc₁ .ticks
    | .pula => .popInput .emiteUm fun
        | .fimC => .inicio
        | .fimF => .emiteUm
        | _ => .pula
    | .limpa => .dec₁ .pula .limpa
    | .emiteTicks => .dec₁ .drena .emiteTick
    | .emiteTick => .pushOutput .tick .emiteTicks
    | .emiteUm => .pushOutput .um .drena
    | .drena => .popInput .fim (fun _ => .drena)
    | .fim => .halt
```

**def** `TGLExt.APassadaDaUnidade.unidadeCfg`

> Configuração com o primeiro contador explícito e todos os demais recursos vazios.

```lean
def unidadeCfg (rotulo : UnidadeLabel) (entrada saida : List Simbolo)
    (contador : List Unit) (buffer : Option Simbolo := none) (teste : Bool := false) :
    BuilderCfg unidadeProgram :=
  { initialCfg unidadeProgram entrada with
    label := some rotulo
    buffer₁ := buffer
    test := teste
    output := saida
    counter₁ := contador }
```

**theorem** `TGLExt.APassadaDaUnidade.unidade_compor` (proof elided · prova elidida)

```lean
private theorem unidade_compor {α : Type} (F : Option α → Option α)
    {n m : ℕ} {x y z : Option α}
    (hxy : F^[n] x = y) (hyz : F^[m] y = z) : F^[m + n] x = z := …
```

**def** `TGLExt.APassadaDaUnidade.unidade_evals`

> Uma equação de iteração fornece uma execução com o mesmo relógio.

```lean
private def unidade_evals {c d : BuilderCfg unidadeProgram} {n : ℕ}
    (h : (flip Option.bind (step unidadeProgram))^[n] (some c) = some d) :
    EvalsToInTime (step unidadeProgram) c (some d) n :=
  ⟨⟨n, h⟩, le_rfl⟩
```

**theorem** `TGLExt.APassadaDaUnidade.replicate_mais_um` (proof elided · prova elidida)

> Acrescentar uma unidade ao fim de um bloco unário dá o bloco sucessor.

```lean
private theorem replicate_mais_um {α : Type} (n : ℕ) (a : α) (rest : List α) :
    List.replicate n a ++ a :: rest = List.replicate (n + 1) a ++ rest := …
```

**theorem** `TGLExt.APassadaDaUnidade.fimC_fora_do_corpo` (proof elided · prova elidida)

> O corpo codificado de uma cláusula não contém `fimC`.

```lean
private theorem fimC_fora_do_corpo (C : List (ℕ × Bool)) :
    Simbolo.fimC ∉ C.flatMap codificaLiteral := …
```

**theorem** `TGLExt.APassadaDaUnidade.fimF_fora_do_corpo` (proof elided · prova elidida)

> O corpo codificado de uma cláusula não contém `fimF`.

```lean
private theorem fimF_fora_do_corpo (C : List (ℕ × Bool)) :
    Simbolo.fimF ∉ C.flatMap codificaLiteral := …
```

**theorem** `TGLExt.APassadaDaUnidade.fita_cons` (proof elided · prova elidida)

> A fita de uma fórmula não vazia é a primeira cláusula seguida da fita da cauda.

```lean
private theorem fita_cons (C : List (ℕ × Bool)) (f : FormulaCrua) :
    codificaSoFormula (C :: f) = codificaClausula C ++ codificaSoFormula f := …
```

**theorem** `TGLExt.APassadaDaUnidade.unidade_conta_fimC_eval` (proof elided · prova elidida)

> Contar `i` ticks e ler `fimC` deixa `i` unidades no contador.

```lean
private theorem unidade_conta_fimC_eval (i : ℕ) (rest saida : List Simbolo)
    (contador : List Unit) (buffer : Option Simbolo) :
    (flip Option.bind (step unidadeProgram))^[2 * i + 1]
      (some (unidadeCfg .ticks (List.replicate i Simbolo.tick ++ Simbolo.fimC :: rest)
        saida contador buffer)) =
      some (unidadeCfg .emiteTicks rest saida (List.replicate i () ++ contador)
        (some Simbolo.fimC)) := …
```

**theorem** `TGLExt.APassadaDaUnidade.unidade_conta_outro_eval` (proof elided · prova elidida)

> Contar `i` ticks e ler um símbolo diferente de `tick` e `fimC` inicia a limpeza.

```lean
private theorem unidade_conta_outro_eval (i : ℕ) (a : Simbolo) (rest saida : List Simbolo)
    (contador : List Unit) (buffer : Option Simbolo)
    (haTick : a ≠ Simbolo.tick) (haC : a ≠ Simbolo.fimC) :
    (flip Option.bind (step unidadeProgram))^[2 * i + 1]
      (some (unidadeCfg .ticks (List.replicate i Simbolo.tick ++ a :: rest)
        saida contador buffer)) =
      some (unidadeCfg .limpa rest saida (List.replicate i () ++ contador) (some a)) := …
```

**theorem** `TGLExt.APassadaDaUnidade.unidade_emite_ticks_eval` (proof elided · prova elidida)

> O contador é emitido como ticks e fica vazio antes da drenagem.

```lean
private theorem unidade_emite_ticks_eval (i : ℕ) (rest saida : List Simbolo)
    (buffer : Option Simbolo) (teste : Bool := false) :
    (flip Option.bind (step unidadeProgram))^[2 * i + 1]
      (some (unidadeCfg .emiteTicks rest saida (List.replicate i ()) buffer teste)) =
      some (unidadeCfg .drena rest (List.replicate i Simbolo.tick ++ saida) [] buffer) := …
```

**theorem** `TGLExt.APassadaDaUnidade.unidade_limpa_eval` (proof elided · prova elidida)

> A limpeza esvazia o contador sem consumir a entrada.

```lean
private theorem unidade_limpa_eval (i : ℕ) (entrada saida : List Simbolo)
    (buffer : Option Simbolo) (teste : Bool := false) :
    (flip Option.bind (step unidadeProgram))^[i + 1]
      (some (unidadeCfg .limpa entrada saida (List.replicate i ()) buffer teste)) =
      some (unidadeCfg .pula entrada saida [] buffer) := …
```

**theorem** `TGLExt.APassadaDaUnidade.unidade_pula_corpo_eval` (proof elided · prova elidida)

> O salto de um corpo sem terminadores para no primeiro `fimC` e retorna ao começo.

```lean
private theorem unidade_pula_corpo_eval (xs rest saida : List Simbolo)
    (buffer : Option Simbolo) (hC : Simbolo.fimC ∉ xs) (hF : Simbolo.fimF ∉ xs) :
    (flip Option.bind (step unidadeProgram))^[xs.length + 1]
      (some (unidadeCfg .pula (xs ++ Simbolo.fimC :: rest) saida [] buffer)) =
      some (unidadeCfg .inicio rest saida [] (some Simbolo.fimC)) := …
```

**theorem** `TGLExt.APassadaDaUnidade.unidade_limpa_pula_corpo_eval` (proof elided · prova elidida)

> Limpar `i` unidades e pular um corpo devolve o começo da fórmula seguinte.

```lean
private theorem unidade_limpa_pula_corpo_eval (i : ℕ) (xs rest saida : List Simbolo)
    (buffer : Option Simbolo) (hC : Simbolo.fimC ∉ xs) (hF : Simbolo.fimF ∉ xs) :
    (flip Option.bind (step unidadeProgram))^[(xs.length + 1) + (i + 1)]
      (some (unidadeCfg .limpa (xs ++ Simbolo.fimC :: rest) saida
        (List.replicate i ()) buffer)) =
      some (unidadeCfg .inicio rest saida [] (some Simbolo.fimC)) := …
```

**theorem** `TGLExt.APassadaDaUnidade.unidade_drena_halt_eval` (proof elided · prova elidida)

> A drenagem consome toda a entrada, limpa o buffer e para com o contador vazio.

```lean
private theorem unidade_drena_halt_eval (entrada saida : List Simbolo)
    (buffer : Option Simbolo) :
    (flip Option.bind (step unidadeProgram))^[entrada.length + 2]
      (some (unidadeCfg .drena entrada saida [] buffer)) =
      some (haltCfg unidadeProgram saida) := …
```

**def** `TGLExt.APassadaDaUnidade.unidade_comeco_run`

> Execução desde o começo de qualquer fórmula, com contador inicial vazio e cota `4N`.

```lean
private def unidade_comeco_run (f : FormulaCrua) (buffer : Option Simbolo) :
    EvalsToInTime (step unidadeProgram)
      (unidadeCfg .inicio (codificaSoFormula f) [] [] buffer)
      (some (haltCfg unidadeProgram (palavraDaUnidade (unidade f))))
      (4 * (codificaSoFormula f).length) := …
```

**def** `TGLExt.APassadaDaUnidade.unidade_run`

> Execução da passada em toda fórmula tipada, com contador e buffer limpos na parada.

```lean
def unidade_run (f : FormulaCrua) :
    EvalsToInTime (step unidadeProgram)
      (initialCfg unidadeProgram (codificaSoFormula f))
      (some (haltCfg unidadeProgram (palavraDaUnidade (unidade f))))
      (4 * (codificaSoFormula f).length) := by
  exact unidade_comeco_run f none
```

**def** `TGLExt.APassadaDaUnidade.unidade_computaEmTempoPolinomial`

> A passada da unidade tem TM2 de tempo polinomial, com relógio `4N`.

```lean
noncomputable def unidade_computaEmTempoPolinomial :
    TM2ComputableInPolyTime codificaSoFormula id
      (fun f : FormulaCrua => palavraDaUnidade (unidade f)) := …
```

**theorem** `TGLExt.APassadaDaUnidade.a_passada_da_unidade` (proof elided · prova elidida)

> A passada da fita da fórmula à palavra da primeira unidade positiva existe.

```lean
theorem a_passada_da_unidade : PassadaDaUnidade := …
```

### `TGLExt.APassadaDaVazia` · v421 · 14 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/APassadaDaVazia.lean)

> # A passada da cláusula vazia
>
> Uma máquina de controle finito percorre a fita da fórmula. No começo de uma cláusula, `fimC`
> indica uma cláusula vazia; dentro dela, `fimC` apenas inicia a cláusula seguinte. Ao encontrar
> uma vazia, a máquina drena a entrada e emite `false`. Se encontra `fimF` antes disso, drena o
> separador e emite `true`.
>
> Prova-se `vazia_run`: da fita de `f`, a máquina para com `[!(temVazia f)]` na saída em no
> máximo `|codificaSoFormula f| + 3` passos; daí `a_passada_da_vazia : PassadaDaVazia`.

**inductive** `TGLExt.APassadaDaVazia.VaziaLabel`

> Controle da varredura, da drenagem e da emissão do bit.

```lean
inductive VaziaLabel : Type
  | inicio | dentro | drena (b : Bool) | emite (b : Bool) | fim
  deriving DecidableEq, Fintype
```

**def** `TGLExt.APassadaDaVazia.vaziaProgram`

> Programa sem trabalho: somente os dois estados de varredura distinguem as cláusulas.

```lean
def vaziaProgram : Program Simbolo Bool where
  Label := VaziaLabel
  main := .inicio
  op
    | .inicio => .popInput (.drena true) fun
        | .fimC => .drena false
        | .fimF => .drena true
        | _ => .dentro
    | .dentro => .popInput (.drena true) fun
        | .fimC => .inicio
        | .fimF => .drena true
        | _ => .dentro
    | .drena b => .popInput (.emite b) (fun _ => .drena b)
    | .emite b => .pushOutput b .fim
    | .fim => .halt
```

**def** `TGLExt.APassadaDaVazia.vaziaCfg`

> Configuração com entrada, saída e buffer explícitos e sem recursos auxiliares.

```lean
def vaziaCfg (rotulo : VaziaLabel) (entrada : List Simbolo) (saida : List Bool)
    (buffer : Option Simbolo := none) : BuilderCfg vaziaProgram :=
  { initialCfg vaziaProgram entrada with
    label := some rotulo
    buffer₁ := buffer
    output := saida }
```

**theorem** `TGLExt.APassadaDaVazia.vazia_compor` (proof elided · prova elidida)

```lean
private theorem vazia_compor {α : Type} (F : Option α → Option α)
    {n m : ℕ} {x y z : Option α}
    (hxy : F^[n] x = y) (hyz : F^[m] y = z) : F^[m + n] x = z := …
```

**theorem** `TGLExt.APassadaDaVazia.vazia_drena_eval` (proof elided · prova elidida)

> A drenagem consome toda a entrada e termina com o buffer limpo.

```lean
private theorem vazia_drena_eval (b : Bool) (entrada : List Simbolo) (saida : List Bool)
    (buffer : Option Simbolo) :
    (flip Option.bind (step vaziaProgram))^[entrada.length + 1]
      (some (vaziaCfg (.drena b) entrada saida buffer)) =
      some (vaziaCfg (.emite b) [] saida none) := …
```

**theorem** `TGLExt.APassadaDaVazia.vazia_drena_halt_eval` (proof elided · prova elidida)

> Drenagem, emissão e parada custam o comprimento do resto mais três passos.

```lean
private theorem vazia_drena_halt_eval (b : Bool) (entrada : List Simbolo) (saida : List Bool)
    (buffer : Option Simbolo) :
    (flip Option.bind (step vaziaProgram))^[entrada.length + 3]
      (some (vaziaCfg (.drena b) entrada saida buffer)) =
      some (haltCfg vaziaProgram (b :: saida)) := …
```

**theorem** `TGLExt.APassadaDaVazia.fimC_fora_do_corpo` (proof elided · prova elidida)

> O corpo codificado de uma cláusula não contém `fimC`.

```lean
private theorem fimC_fora_do_corpo (C : List (ℕ × Bool)) :
    Simbolo.fimC ∉ C.flatMap codificaLiteral := …
```

**theorem** `TGLExt.APassadaDaVazia.fimF_fora_do_corpo` (proof elided · prova elidida)

> O corpo codificado de uma cláusula não contém `fimF`.

```lean
private theorem fimF_fora_do_corpo (C : List (ℕ × Bool)) :
    Simbolo.fimF ∉ C.flatMap codificaLiteral := …
```

**theorem** `TGLExt.APassadaDaVazia.fita_cons` (proof elided · prova elidida)

> A fita de uma fórmula não vazia é a primeira cláusula seguida da fita da cauda.

```lean
private theorem fita_cons (C : List (ℕ × Bool)) (f : FormulaCrua) :
    codificaSoFormula (C :: f) = codificaClausula C ++ codificaSoFormula f := …
```

**theorem** `TGLExt.APassadaDaVazia.vazia_depois_eval` (proof elided · prova elidida)

> A travessia de um corpo sem terminadores leva ao começo da fórmula seguinte.

```lean
private theorem vazia_depois_eval (xs rest : List Simbolo) (saida : List Bool)
    (buffer : Option Simbolo) (n : ℕ) (resultado : List Bool)
    (hC : Simbolo.fimC ∉ xs) (hF : Simbolo.fimF ∉ xs)
    (hrest : (flip Option.bind (step vaziaProgram))^[n]
      (some (vaziaCfg .inicio rest saida (some Simbolo.fimC))) =
      some (haltCfg vaziaProgram resultado)) :
    (flip Option.bind (step vaziaProgram))^[xs.length + 1 + n]
      (some (vaziaCfg .dentro (xs ++ Simbolo.fimC :: rest) saida buffer)) =
      some (haltCfg vaziaProgram resultado) := …
```

**theorem** `TGLExt.APassadaDaVazia.vazia_comeco_eval` (proof elided · prova elidida)

> Execução exata desde o começo de qualquer fórmula, com qualquer buffer inicial.

```lean
private theorem vazia_comeco_eval (f : FormulaCrua) (buffer : Option Simbolo) :
    (flip Option.bind (step vaziaProgram))^[(codificaSoFormula f).length + 3]
      (some (vaziaCfg .inicio (codificaSoFormula f) [] buffer)) =
      some (haltCfg vaziaProgram [!(temVazia f)]) := …
```

**def** `TGLExt.APassadaDaVazia.vazia_run`

> Execução da passada em toda fórmula tipada, com cota linear exata.

```lean
def vazia_run (f : FormulaCrua) :
    EvalsToInTime (step vaziaProgram)
      (initialCfg vaziaProgram (codificaSoFormula f))
      (some (haltCfg vaziaProgram [!(temVazia f)]))
      ((codificaSoFormula f).length + 3) := by
  exact ⟨⟨(codificaSoFormula f).length + 3, vazia_comeco_eval f none⟩, le_rfl⟩
```

**def** `TGLExt.APassadaDaVazia.vazia_computaEmTempoPolinomial`

> A passada da vazia tem TM2 de tempo polinomial, com relógio `N+3`.

```lean
noncomputable def vazia_computaEmTempoPolinomial :
    TM2ComputableInPolyTime codificaSoFormula codificaSaida
      (fun f : FormulaCrua => !(temVazia f)) := …
```

**theorem** `TGLExt.APassadaDaVazia.a_passada_da_vazia` (proof elided · prova elidida)

> A passada da fita da fórmula ao bit `!(temVazia f)` existe.

```lean
theorem a_passada_da_vazia : PassadaDaVazia := …
```

### `TGLExt.APassadaDeUmSinal` · v421 · 61 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/APassadaDeUmSinal.lean)

> # A passada a cláusulas de um sinal só
>
> Cada letra `i` recebe duas letras novas, `2i` e `2i+1`. Um lado positivo usa a primeira e um lado
> negativo usa a segunda, sempre com sinal positivo na fórmula principal. Duas amarras por letra,
> uma positiva e uma negativa, forçam as duas letras novas a terem valores opostos. As amarras vêm
> antes da fórmula principal; a ordem das cláusulas não altera a satisfação.
>
> Prova-se `a_passada_de_um_sinal : PassadaDeUmSinal`: uma TM2 de tempo polinomial leva a fita da
> fórmula à fita de `comUmSinal f`, que tem o mesmo sentido; quando a entrada tem até três lados
> por cláusula, a saída tem até três lados de um sinal só por cláusula.

**def** `TGLExt.APassadaDeUmSinal.indicePrincipal`

> A letra usada por um lado na fórmula principal.

```lean
private def indicePrincipal (i : ℕ) (b : Bool) : ℕ := if b then 2 * i else 2 * i + 1
```

**def** `TGLExt.APassadaDeUmSinal.ladoPrincipal`

> O lado correspondente na fórmula principal, agora positivo.

```lean
private def ladoPrincipal (p : ℕ × Bool) : ℕ × Bool := (indicePrincipal p.1 p.2, true)
```

**def** `TGLExt.APassadaDeUmSinal.amarraPos`

> A cláusula positiva que amarra as duas letras novas de `i`.

```lean
private def amarraPos (i : ℕ) : List (ℕ × Bool) := [(2 * i, true), (2 * i + 1, true)]
```

**def** `TGLExt.APassadaDeUmSinal.amarraNeg`

> A cláusula negativa que amarra as duas letras novas de `i`.

```lean
private def amarraNeg (i : ℕ) : List (ℕ × Bool) := [(2 * i, false), (2 * i + 1, false)]
```

**def** `TGLExt.APassadaDeUmSinal.amarrasDe`

> As duas amarras de um lado lido; só seu índice importa.

```lean
private def amarrasDe (p : ℕ × Bool) : FormulaCrua := [amarraPos p.1, amarraNeg p.1]
```

**def** `TGLExt.APassadaDeUmSinal.amarras`

> Todas as amarras, na ordem original dos lados.

```lean
private def amarras (f : FormulaCrua) : FormulaCrua := f.flatten.flatMap amarrasDe
```

**def** `TGLExt.APassadaDeUmSinal.principal`

> A fórmula principal, com todos os lados positivos.

```lean
private def principal (f : FormulaCrua) : FormulaCrua := f.map (fun C => C.map ladoPrincipal)
```

**def** `TGLExt.APassadaDeUmSinal.comUmSinal`

> A fórmula completa: amarras seguidas da fórmula principal.

```lean
private def comUmSinal (f : FormulaCrua) : FormulaCrua := amarras f ++ principal f
```

**def** `TGLExt.APassadaDeUmSinal.principalBody`

> O corpo local da fórmula principal: dobra os ticks, transforma `litF` em `litT` com um tick
> adicional e preserva os demais símbolos.

```lean
private def principalBody : LoopBody Simbolo Simbolo where
  emit
    | .litF => [.litT, .tick]
    | .tick => [.tick, .tick]
    | .litT => [.litT]
    | s => [s]
  cost _ := 2
  emit_length_le_cost := by
    intro s
    cases s <;> simp
```

**theorem** `TGLExt.APassadaDeUmSinal.flatMap_ticks_principal` (proof elided · prova elidida)

> A duplicação dos ticks de um índice.

```lean
private theorem flatMap_ticks_principal (i : ℕ) :
    (List.replicate i Simbolo.tick).flatMap principalBody.emit =
      List.replicate (2 * i) Simbolo.tick := …
```

**theorem** `TGLExt.APassadaDeUmSinal.laco_ladoPrincipal` (proof elided · prova elidida)

> O laço local codifica o lado principal correspondente.

```lean
private theorem laco_ladoPrincipal (p : ℕ × Bool) :
    (codificaLiteral p).flatMap principalBody.emit = codificaLiteral (ladoPrincipal p) := …
```

**theorem** `TGLExt.APassadaDeUmSinal.codificaClausula_cons` (proof elided · prova elidida)

> A codificação de uma cláusula não vazia separa o primeiro lado.

```lean
private theorem codificaClausula_cons (p : ℕ × Bool) (C : List (ℕ × Bool)) :
    codificaClausula (p :: C) = codificaLiteral p ++ codificaClausula C := …
```

**theorem** `TGLExt.APassadaDeUmSinal.laco_clausulaPrincipal` (proof elided · prova elidida)

> O laço local comuta com a codificação das cláusulas principais.

```lean
private theorem laco_clausulaPrincipal (C : List (ℕ × Bool)) :
    (codificaClausula C).flatMap principalBody.emit = codificaClausula (C.map ladoPrincipal) := …
```

**theorem** `TGLExt.APassadaDeUmSinal.fita_cons` (proof elided · prova elidida)

> A fita de uma fórmula não vazia é a primeira cláusula seguida da fita da cauda.

```lean
private theorem fita_cons (C : List (ℕ × Bool)) (f : FormulaCrua) :
    codificaSoFormula (C :: f) = codificaClausula C ++ codificaSoFormula f := …
```

**theorem** `TGLExt.APassadaDeUmSinal.laco_principal_fita` (proof elided · prova elidida)

> O laço local leva a fita original à fita principal.

```lean
private theorem laco_principal_fita (f : FormulaCrua) :
    (codificaSoFormula f).flatMap principalBody.emit = codificaSoFormula (principal f) := …
```

**def** `TGLExt.APassadaDeUmSinal.principal_computaEmTempoPolinomial`

> A fórmula principal tem TM2 polinomial, herdada do laço local.

```lean
noncomputable def principal_computaEmTempoPolinomial :
    TM2ComputableInPolyTime codificaSoFormula codificaSoFormula principal := by
  let M := boundedLoop_computableInPolyTime principalBody
  refine
    { tm := M.tm
      inputAlphabet := M.inputAlphabet
      outputAlphabet := M.outputAlphabet
      time := M.time
      outputsFun := ?_ }
  intro f
  have h := M.outputsFun (codificaSoFormula f)
  rw [laco_principal_fita] at h
  exact h
```

**def** `TGLExt.APassadaDeUmSinal.leituraNova`

> A leitura nas letras novas determinada por uma leitura original.

```lean
private def leituraNova (x : ℕ → Bool) : ℕ → Bool :=
  fun j => if j % 2 = 0 then x (j / 2) else !x (j / 2)
```

**theorem** `TGLExt.APassadaDeUmSinal.leituraNova_par` (proof elided · prova elidida)

> O valor na letra par é o valor original.

```lean
private theorem leituraNova_par (x : ℕ → Bool) (i : ℕ) : leituraNova x (2 * i) = x i := …
```

**theorem** `TGLExt.APassadaDeUmSinal.leituraNova_impar` (proof elided · prova elidida)

> O valor na letra ímpar é o complemento do valor original.

```lean
private theorem leituraNova_impar (x : ℕ → Bool) (i : ℕ) :
    leituraNova x (2 * i + 1) = !x i := …
```

**theorem** `TGLExt.APassadaDeUmSinal.nome_amarraPos` (proof elided · prova elidida)

> Uma amarra positiva é cumprida pela leitura complementar.

```lean
private theorem nome_amarraPos (x : ℕ → Bool) (i : ℕ) : ENome [amarraPos i] (leituraNova x) := …
```

**theorem** `TGLExt.APassadaDeUmSinal.nome_amarraNeg` (proof elided · prova elidida)

> Uma amarra negativa é cumprida pela leitura complementar.

```lean
private theorem nome_amarraNeg (x : ℕ → Bool) (i : ℕ) : ENome [amarraNeg i] (leituraNova x) := …
```

**theorem** `TGLExt.APassadaDeUmSinal.nome_principal_de_original` (proof elided · prova elidida)

> A parte principal de um Nome original é cumprida pela leitura complementar.

```lean
private theorem nome_principal_de_original {f : FormulaCrua} {x : ℕ → Bool}
    (hx : ENome f x) : ENome (principal f) (leituraNova x) := …
```

**theorem** `TGLExt.APassadaDeUmSinal.nome_comUmSinal_de_original` (proof elided · prova elidida)

> Um Nome da fórmula original produz um Nome da fórmula transformada.

```lean
private theorem nome_comUmSinal_de_original {f : FormulaCrua} {x : ℕ → Bool}
    (hx : ENome f x) : ENome (comUmSinal f) (leituraNova x) := …
```

**theorem** `TGLExt.APassadaDeUmSinal.nome_original_de_comUmSinal` (proof elided · prova elidida)

> Um Nome da fórmula transformada restringe-se a um Nome da fórmula original.

```lean
private theorem nome_original_de_comUmSinal {f : FormulaCrua} {y : ℕ → Bool}
    (hy : ENome (comUmSinal f) y) : ENome f (fun i => y (2 * i)) := …
```

**theorem** `TGLExt.APassadaDeUmSinal.satcru_comUmSinal` (proof elided · prova elidida)

> A transformação preserva exatamente a satisfação.

```lean
private theorem satcru_comUmSinal (f : FormulaCrua) : SATcru (comUmSinal f) ↔ SATcru f := …
```

**theorem** `TGLExt.APassadaDeUmSinal.comUmSinal_tresLados` (proof elided · prova elidida)

> Na faixa de largura três, toda cláusula da imagem tem até três lados de um sinal só.

```lean
private theorem comUmSinal_tresLados (f : FormulaCrua)
    (h : ∀ C ∈ f, C.length ≤ 3) : TresLadosDeUmSinal (comUmSinal f) := …
```

**def** `TGLExt.APassadaDeUmSinal.codificaAmarras`

> A palavra das duas amarras de índice `i`.

```lean
private def codificaAmarras (i : ℕ) : List Simbolo :=
  codificaClausula (amarraPos i) ++ codificaClausula (amarraNeg i)
```

**inductive** `TGLExt.APassadaDeUmSinal.DestinoAmarras`

> O destino de cada uma das quatro transferências entre contadores.

```lean
private inductive DestinoAmarras : Type
  | primeiro | segundo | terceiro | quarto
  deriving DecidableEq, Fintype
```

**abbrev** `TGLExt.APassadaDeUmSinal.DestinoComCauda`

> O próximo símbolo já lido fica no destino, ou `none` no fim da entrada.

```lean
private abbrev DestinoComCauda := DestinoAmarras × Option Simbolo
```

**inductive** `TGLExt.APassadaDeUmSinal.AmarrasLabel`

> Controle finito da leitura dos índices e da emissão das amarras.

```lean
inductive AmarrasLabel : Type
  | inicio | ticks | incrementa | comeca (proximo : Option Simbolo)
  | dobra (origem : Bool) (destino : DestinoComCauda)
  | tickUm (origem : Bool) (destino : DestinoComCauda)
  | tickDois (origem : Bool) (destino : DestinoComCauda)
  | incrementaDobra (origem : Bool) (destino : DestinoComCauda)
  | depoisDobra (destino : DestinoComCauda)
  | emiteLitTDois (proximo : Option Simbolo)
  | emiteExtraPos (proximo : Option Simbolo) | emiteFimCPos (proximo : Option Simbolo)
  | emiteLitFUm (proximo : Option Simbolo) | emiteLitFDois (proximo : Option Simbolo)
  | emiteExtraNeg (proximo : Option Simbolo) | emiteFimCNeg (proximo : Option Simbolo)
  | limpa (proximo : Option Simbolo) | termina (proximo : Option Simbolo) | fim
  deriving DecidableEq, Fintype
```

**def** `TGLExt.APassadaDeUmSinal.despachaAmarras`

> Depois de emitir uma amarra, um marcador inicia outro índice e os demais símbolos são lidos.

```lean
private def despachaAmarras : Simbolo → AmarrasLabel
  | .litT => .ticks
  | .litF => .ticks
  | _ => .inicio
```

**def** `TGLExt.APassadaDeUmSinal.amarrasProgram`

> Máquina das amarras com dois contadores alternados e sem fitas de trabalho.

```lean
def amarrasProgram : Program Simbolo Simbolo where …
```

**def** `TGLExt.APassadaDeUmSinal.amarrasCfg`

> Configuração com dois contadores, sem trabalho e com buffer e bit de teste explícitos.

```lean
def amarrasCfg (rotulo : AmarrasLabel) (entrada saida : List Simbolo)
    (contadorUm contadorDois : List Unit) (buffer : Option Simbolo := none)
    (teste : Bool := false) : BuilderCfg amarrasProgram :=
  { initialCfg amarrasProgram entrada with
    label := some rotulo
    buffer₁ := buffer
    test := teste
    output := saida
    counter₁ := contadorUm
    counter₂ := contadorDois }
```

**theorem** `TGLExt.APassadaDeUmSinal.amarras_compor` (proof elided · prova elidida)

```lean
private theorem amarras_compor {α : Type} (F : Option α → Option α)
    {n m : ℕ} {x y z : Option α}
    (hxy : F^[n] x = y) (hyz : F^[m] y = z) : F^[m + n] x = z := …
```

**def** `TGLExt.APassadaDeUmSinal.amarras_evals`

```lean
private def amarras_evals {c d : BuilderCfg amarrasProgram} {n : ℕ}
    (h : (flip Option.bind (step amarrasProgram))^[n] (some c) = some d) :
    EvalsToInTime (step amarrasProgram) c (some d) n :=
  ⟨⟨n, h⟩, le_rfl⟩
```

**theorem** `TGLExt.APassadaDeUmSinal.replicate_mais_um` (proof elided · prova elidida)

> Acrescentar uma unidade ao fim de um bloco unário dá o bloco sucessor.

```lean
private theorem replicate_mais_um {α : Type} (n : ℕ) (a : α) (rest : List α) :
    List.replicate n a ++ a :: rest = List.replicate (n + 1) a ++ rest := …
```

**theorem** `TGLExt.APassadaDeUmSinal.tick_replicate_cons` (proof elided · prova elidida)

> Um tick comuta com um bloco unário de ticks, mantendo o sufixo.

```lean
private theorem tick_replicate_cons (n : ℕ) (rest : List Simbolo) :
    Simbolo.tick :: (List.replicate n Simbolo.tick ++ rest) =
      List.replicate n Simbolo.tick ++ Simbolo.tick :: rest := …
```

**def** `TGLExt.APassadaDeUmSinal.amarrasInicio`

```lean
  private def amarrasInicio : List Simbolo → List Simbolo → List Simbolo
    | [], saida => saida
    | s :: rest, saida =>
        match s with
        | .litT => amarrasTicks 0 rest saida
        | .litF => amarrasTicks 0 rest saida
        | _ => amarrasInicio rest saida
```

**def** `TGLExt.APassadaDeUmSinal.amarrasTicks`

```lean
  private def amarrasTicks (i : ℕ) : List Simbolo → List Simbolo → List Simbolo
    | [], saida => (codificaAmarras i).reverse ++ saida
    | s :: rest, saida =>
        match s with
        | .tick => amarrasTicks (i + 1) rest saida
        | .litT => amarrasTicks 0 rest ((codificaAmarras i).reverse ++ saida)
        | .litF => amarrasTicks 0 rest ((codificaAmarras i).reverse ++ saida)
        | _ => amarrasInicio rest ((codificaAmarras i).reverse ++ saida)
```

**def** `amarrasNaFita`

> A palavra reversa produzida pela leitura completa das amarras.

```lean
private def amarrasNaFita (entrada : List Simbolo) : List Simbolo := amarrasInicio entrada []
```

**theorem** `dobra12_eval` (proof elided · prova elidida)

> Transferir o primeiro contador ao segundo emite dois ticks por unidade.

```lean
private theorem dobra12_eval (destino : DestinoComCauda) (i : ℕ) (rest saida : List Simbolo)
    (c2 : List Unit) (buffer : Option Simbolo) (teste : Bool) :
    (flip Option.bind (step amarrasProgram))^[4 * i + 1]
      (some (amarrasCfg (.dobra false destino) rest saida (List.replicate i ()) c2 buffer teste)) =
      some (amarrasCfg (.depoisDobra destino) rest
        (List.replicate (2 * i) Simbolo.tick ++ saida) [] (List.replicate i () ++ c2) buffer) := …
```

**theorem** `dobra21_eval` (proof elided · prova elidida)

> Transferir o segundo contador ao primeiro emite dois ticks por unidade.

```lean
private theorem dobra21_eval (destino : DestinoComCauda) (i : ℕ) (rest saida : List Simbolo)
    (c1 : List Unit) (buffer : Option Simbolo) (teste : Bool) :
    (flip Option.bind (step amarrasProgram))^[4 * i + 1]
      (some (amarrasCfg (.dobra true destino) rest saida c1 (List.replicate i ()) buffer teste)) =
      some (amarrasCfg (.depoisDobra destino) rest
        (List.replicate (2 * i) Simbolo.tick ++ saida) (List.replicate i () ++ c1) [] buffer) := …
```

**theorem** `amarras_limpa_eval` (proof elided · prova elidida)

> A limpeza final esvazia o primeiro contador e devolve o bit de teste a falso.

```lean
private theorem amarras_limpa_eval (proximo : Option Simbolo) (i : ℕ) (rest saida : List Simbolo)
    (buffer : Option Simbolo) (teste : Bool) :
    (flip Option.bind (step amarrasProgram))^[i + 1]
      (some (amarrasCfg (.limpa proximo) rest saida (List.replicate i ()) [] buffer teste)) =
      some (amarrasCfg (.termina proximo) rest saida [] [] buffer) := …
```

**def** `amarras_emite_run`

> A emissão completa das duas amarras de índice `i`, antes da limpeza do contador restante.

```lean
private def amarras_emite_run (i : ℕ) (proximo : Option Simbolo) (rest saida : List Simbolo)
    (buffer : Option Simbolo) :
    EvalsToInTime (step amarrasProgram)
      (amarrasCfg (.comeca proximo) rest saida (List.replicate i ()) [] buffer)
      (some (amarrasCfg (.limpa proximo) rest ((codificaAmarras i).reverse ++ saida)
        (List.replicate i ()) [] buffer))
      (20 * i + 20) := …
```

**def** `amarrasInicio_run`

```lean
  private def amarrasInicio_run (entrada saida : List Simbolo) (buffer : Option Simbolo) :
      EvalsToInTime (step amarrasProgram)
        (amarrasCfg .inicio entrada saida [] [] buffer)
        (some (haltCfg amarrasProgram (amarrasInicio entrada saida)))
        (24 * entrada.length + 24) := …
```

**def** `amarrasTicks_run`

```lean
  private def amarrasTicks_run (i : ℕ) (entrada saida : List Simbolo) (buffer : Option Simbolo) :
      EvalsToInTime (step amarrasProgram)
        (amarrasCfg .ticks entrada saida (List.replicate i ()) [] buffer)
        (some (haltCfg amarrasProgram (amarrasTicks i entrada saida)))
        (22 * i + 24 * entrada.length + 24) := …
```

**def** `amarrasNaFita_run`

> Execução total da leitura reversa das amarras.

```lean
private def amarrasNaFita_run (entrada : List Simbolo) :
    EvalsToInTime (step amarrasProgram)
      (initialCfg amarrasProgram entrada)
      (some (haltCfg amarrasProgram (amarrasNaFita entrada)))
      (24 * entrada.length + 24) := by
  exact amarrasInicio_run entrada [] none
```

**def** `CabecaNaoTick`

> A cabeça da continuação não é um tick.

```lean
private def CabecaNaoTick : List Simbolo → Prop
  | [] => True
  | s :: _ => s ≠ Simbolo.tick
```

**theorem** `amarrasTicks_replicate` (proof elided · prova elidida)

> Depois de um bloco de ticks, a máquina funcional emite o reverso das amarras do índice.

```lean
private theorem amarrasTicks_replicate (j i : ℕ) (rest saida : List Simbolo)
    (h : CabecaNaoTick rest) :
    amarrasTicks j (List.replicate i Simbolo.tick ++ rest) saida =
      amarrasInicio rest ((codificaAmarras (j + i)).reverse ++ saida) := …
```

**theorem** `amarras_lado` (proof elided · prova elidida)

> Um literal lido acrescenta o reverso de suas duas amarras à saída.

```lean
private theorem amarras_lado (p : ℕ × Bool) (rest saida : List Simbolo)
    (h : CabecaNaoTick rest) :
    amarrasInicio (codificaLiteral p ++ rest) saida =
      amarrasInicio rest ((codificaAmarras p.1).reverse ++ saida) := …
```

**theorem** `cabecaNaoTick_lados` (proof elided · prova elidida)

> Uma lista de literais seguida da continuação não começa por tick.

```lean
private theorem cabecaNaoTick_lados (lados : List (ℕ × Bool)) (rest : List Simbolo)
    (h : CabecaNaoTick rest) : CabecaNaoTick (lados.flatMap codificaLiteral ++ rest) := …
```

**theorem** `amarras_lados` (proof elided · prova elidida)

> Uma sequência de literais produz o reverso da concatenação de suas amarras.

```lean
private theorem amarras_lados (lados : List (ℕ × Bool)) (rest saida : List Simbolo)
    (h : CabecaNaoTick rest) :
    amarrasInicio (lados.flatMap codificaLiteral ++ rest) saida =
      amarrasInicio rest ((lados.flatMap (fun p => codificaAmarras p.1)).reverse ++ saida) := …
```

**theorem** `amarras_formula` (proof elided · prova elidida)

> Na fita canônica, a leitura produz o reverso de todas as amarras.

```lean
private theorem amarras_formula (f : FormulaCrua) (saida : List Simbolo) :
    amarrasInicio (codificaSoFormula f) saida =
      (f.flatten.flatMap (fun p => codificaAmarras p.1)).reverse ++ saida := …
```

**theorem** `flatMap_amarrasDe` (proof elided · prova elidida)

> A formação das duplas de amarras comuta com `flatMap`.

```lean
private theorem flatMap_amarrasDe (lados : List (ℕ × Bool)) :
    (lados.flatMap amarrasDe).flatMap codificaClausula =
      lados.flatMap (fun p => codificaAmarras p.1) := …
```

**theorem** `flatMap_amarras` (proof elided · prova elidida)

> O corpo das amarras é a concatenação das palavras de cada letra.

```lean
private theorem flatMap_amarras (f : FormulaCrua) :
    (amarras f).flatMap codificaClausula = f.flatten.flatMap (fun p => codificaAmarras p.1) := …
```

**theorem** `amarrasNaFita_canonica` (proof elided · prova elidida)

> A palavra produzida pela máquina é o reverso do corpo canônico das amarras.

```lean
private theorem amarrasNaFita_canonica (f : FormulaCrua) :
    amarrasNaFita (codificaSoFormula f) = ((amarras f).flatMap codificaClausula).reverse := …
```

**def** `amarrasReversa_computaEmTempoPolinomial`

> A leitura reversa das amarras tem TM2 de tempo linear.

```lean
noncomputable def amarrasReversa_computaEmTempoPolinomial :
    TM2ComputableInPolyTime codificaSoFormula id
      (fun f => amarrasNaFita (codificaSoFormula f)) := …
```

**def** `amarras_corpo_computaEmTempoPolinomial`

> O corpo canônico das amarras tem TM2 polinomial após a reversão.

```lean
noncomputable def amarras_corpo_computaEmTempoPolinomial :
    TM2ComputableInPolyTime codificaSoFormula id
      (fun f => (amarras f).flatMap codificaClausula) := by
  let C0 := Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch
    amarrasReversa_computaEmTempoPolinomial (reverse_computableInPolyTime (Γ := Simbolo))
  let C := Classical.choice C0
  exact trocaSaida C (fun f => by
    simp [amarrasNaFita_canonica])
```

**theorem** `fita_comUmSinal` (proof elided · prova elidida)

> A concatenação dos corpos das amarras com a fita principal é a fita da fórmula completa.

```lean
private theorem fita_comUmSinal (f : FormulaCrua) :
    codificaSoFormula (comUmSinal f) =
      (amarras f).flatMap codificaClausula ++ codificaSoFormula (principal f) := …
```

**def** `comUmSinal_computaEmTempoPolinomial`

> A fórmula completa tem TM2 polinomial pela concatenação das duas construções.

```lean
noncomputable def comUmSinal_computaEmTempoPolinomial :
    TM2ComputableInPolyTime codificaSoFormula codificaSoFormula comUmSinal := by
  let P : TM2ComputableInPolyTime codificaSoFormula id
      (fun f => codificaSoFormula (principal f)) :=
    trocaSaida principal_computaEmTempoPolinomial (fun _ => rfl)
  let J := junta amarras_corpo_computaEmTempoPolinomial P
  exact trocaSaida J (fun f => (fita_comUmSinal f).symm)
```

**theorem** `a_passada_de_um_sinal` (proof elided · prova elidida)

> Existe a passada polinomial que preserva SAT e dá um sinal só na faixa de largura três.

```lean
theorem a_passada_de_um_sinal : PassadaDeUmSinal := …
```

