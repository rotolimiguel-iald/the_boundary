<!-- LEITURA · gerado por tools/custodia_g1/leitura_ia.py; não editar · selo v421 -->
# The statements of the kernel · os enunciados do kernel — part 221 of 224 · parte 221 de 224

Every declaration of every module: its docstring and its STATEMENT, with the proof elided (`:= …`). The kernel proves; here you read what it proves. Textual reading of the .lean sources (the audited list is the proof manifest). · Cada declaração com a docstring e o enunciado; a prova elidida.

- previous · anterior: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_220.md · next · seguinte: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_222.md · the guide · o guia: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/LEIA_PRIMEIRO.md

---

> Restauração de `H` a partir do segundo contador.

```lean
private theorem casa_restauraH_eval (H base : ℕ)
    (trabalho₁ trabalho₂ : List UnaryFrameSym) (saida : List (Option Bool))
    (buffer₁ buffer₂ : Option UnaryFrameSym) (teste : Bool) :
    casaBitsTick^[2 * H + 1]
      (some (casaBitsCfg .restauraH [] trabalho₁ trabalho₂
        (List.replicate base ()) (List.replicate H ()) [] saida
        buffer₁ buffer₂ teste)) =
      some (casaBitsCfg .carregaK [] trabalho₁ trabalho₂
        (List.replicate (base + H) ()) [] [] saida buffer₁ buffer₂ false) := …
```

**theorem** `TGLExt.PomboBinarioNaFita.casa_carregaK_eval` (proof elided · prova elidida)

> Carga de `k` de `work₁` para o segundo contador.

```lean
private theorem casa_carregaK_eval (K base : ℕ) (H : List Unit)
    (trabalho₂ : List UnaryFrameSym) (saida : List (Option Bool))
    (buffer₁ buffer₂ : Option UnaryFrameSym) (teste : Bool) :
    casaBitsTick^[2 * K + 1]
      (some (casaBitsCfg .carregaK [] (List.replicate K .tick) trabalho₂ H
        (List.replicate base ()) [] saida buffer₁ buffer₂ teste)) =
      some (casaBitsCfg .carregaI [] [] trabalho₂ H (List.replicate (base + K) ()) []
        saida none buffer₂ teste) := …
```

**theorem** `TGLExt.PomboBinarioNaFita.casa_carregaI_eval` (proof elided · prova elidida)

> Carga de `i` de `work₂` para o terceiro contador.

```lean
private theorem casa_carregaI_eval (I base H K : ℕ) (saida : List (Option Bool))
    (buffer₂ : Option UnaryFrameSym) (teste : Bool) :
    casaBitsTick^[2 * I + 1]
      (some (casaBitsCfg .carregaI [] [] (List.replicate I .tick)
        (List.replicate H ()) (List.replicate K ()) (List.replicate base ()) saida
        none buffer₂ teste)) =
      some (casaBitsCfg .bitLoop [] [] [] (List.replicate H ())
        (List.replicate K ()) (List.replicate (base + I) ()) saida
        none none teste) := …
```

**theorem** `TGLExt.PomboBinarioNaFita.casa_divideH_eval` (proof elided · prova elidida)

> Halving destrutivo de `H`, preservando o quociente em `work₁`.

```lean
private theorem casa_divideH_eval (H t k i : ℕ) (saida : List (Option Bool))
    (buffer₁ buffer₂ : Option UnaryFrameSym) (teste : Bool) :
    casaBitsTick^[3 * (H / 2) + 1 + H % 2]
      (some (casaBitsCfg .divideH [] (List.replicate t .tick) []
        (List.replicate H ()) (List.replicate k ()) (List.replicate i ()) saida
        buffer₁ buffer₂ teste)) =
      some (casaBitsCfg .restauraQuocienteH [] (List.replicate (t + H / 2) .tick) []
        [] (List.replicate k ()) (List.replicate i ()) saida
        buffer₁ buffer₂ false) := …
```

**theorem** `TGLExt.PomboBinarioNaFita.casa_restauraQuocienteH_eval` (proof elided · prova elidida)

> Restauração do quociente `H/2` no primeiro contador.

```lean
private theorem casa_restauraQuocienteH_eval (q base k i : ℕ)
    (saida : List (Option Bool)) (buffer₁ buffer₂ : Option UnaryFrameSym) (teste : Bool) :
    casaBitsTick^[2 * q + 1]
      (some (casaBitsCfg .restauraQuocienteH [] (List.replicate q UnaryFrameSym.tick) []
        (List.replicate base ()) (List.replicate k ()) (List.replicate i ()) saida
        buffer₁ buffer₂ teste)) =
      some (casaBitsCfg .comparaI [] [] [] (List.replicate (base + q) ())
        (List.replicate k ()) (List.replicate i ()) saida none buffer₂ teste) := …
```

**theorem** `TGLExt.PomboBinarioNaFita.casa_comparaI_menor_eval` (proof elided · prova elidida)

> Comparação `i < H`, guardando as unidades necessárias para restaurar ambos.

```lean
private theorem casa_comparaI_menor_eval (i H t k : ℕ) (hiH : i < H)
    (saida : List (Option Bool)) (buffer₁ buffer₂ : Option UnaryFrameSym) (teste : Bool) :
    casaBitsTick^[4 * i + 2]
      (some (casaBitsCfg .comparaI [] (List.replicate t .tick) (List.replicate t .tick)
        (List.replicate H ()) (List.replicate k ()) (List.replicate i ()) saida
        buffer₁ buffer₂ teste)) =
      some (casaBitsCfg .iEsgotou [] (List.replicate (t + i) .tick)
        (List.replicate (t + i) .tick) (List.replicate (H - i - 1) ())
        (List.replicate k ()) [] saida buffer₁ buffer₂ false) := …
```

**theorem** `TGLExt.PomboBinarioNaFita.casa_comparaI_maior_eval` (proof elided · prova elidida)

> Comparação `H ≤ i`, preservando o novo valor `i-H`.

```lean
private theorem casa_comparaI_maior_eval (H i t k : ℕ) (hHi : H ≤ i)
    (saida : List (Option Bool)) (buffer₁ buffer₂ : Option UnaryFrameSym) (teste : Bool) :
    casaBitsTick^[4 * H + 1]
      (some (casaBitsCfg .comparaI [] (List.replicate t .tick) (List.replicate t .tick)
        (List.replicate H ()) (List.replicate k ()) (List.replicate i ()) saida
        buffer₁ buffer₂ teste)) =
      some (casaBitsCfg .hEsgotou [] (List.replicate (t + H) .tick)
        (List.replicate (t + H) .tick) [] (List.replicate k ())
        (List.replicate (i - H) ()) saida buffer₁ buffer₂ false) := …
```

**theorem** `TGLExt.PomboBinarioNaFita.casa_restauraIFalse_eval` (proof elided · prova elidida)

> Restauração de `i` no ramo falso.

```lean
private theorem casa_restauraIFalse_eval (t baseI H K : ℕ)
    (trabalho₁ : List UnaryFrameSym) (saida : List (Option Bool))
    (buffer₁ buffer₂ : Option UnaryFrameSym) (teste : Bool) :
    casaBitsTick^[2 * t + 1]
      (some (casaBitsCfg .restauraIFalse [] trabalho₁ (List.replicate t .tick)
        (List.replicate H ()) (List.replicate K ()) (List.replicate baseI ()) saida
        buffer₁ buffer₂ teste)) =
      some (casaBitsCfg .restauraHFalse [] trabalho₁ [] (List.replicate H ())
        (List.replicate K ()) (List.replicate (baseI + t) ()) saida buffer₁ none teste) := …
```

**theorem** `TGLExt.PomboBinarioNaFita.casa_restauraHFalse_eval` (proof elided · prova elidida)

> Restauração de `H` no ramo falso.

```lean
private theorem casa_restauraHFalse_eval (t baseH i K : ℕ)
    (saida : List (Option Bool)) (buffer₁ buffer₂ : Option UnaryFrameSym) (teste : Bool) :
    casaBitsTick^[2 * t + 1]
      (some (casaBitsCfg .restauraHFalse [] (List.replicate t .tick) []
        (List.replicate baseH ()) (List.replicate K ()) (List.replicate i ()) saida
        buffer₁ buffer₂ teste)) =
      some (casaBitsCfg .emiteFalse [] [] [] (List.replicate (baseH + t) ())
        (List.replicate K ()) (List.replicate i ()) saida none buffer₂ teste) := …
```

**theorem** `TGLExt.PomboBinarioNaFita.casa_hEsgotou_eval` (proof elided · prova elidida)

> Descarte da duplicata de `i` no ramo verdadeiro.

```lean
private theorem casa_hEsgotou_eval (t H i K : ℕ)
    (saida : List (Option Bool)) (buffer₁ buffer₂ : Option UnaryFrameSym) (teste : Bool) :
    casaBitsTick^[t + 1]
      (some (casaBitsCfg .hEsgotou [] (List.replicate H .tick)
        (List.replicate t .tick) [] (List.replicate K ()) (List.replicate i ()) saida
        buffer₁ buffer₂ teste)) =
      some (casaBitsCfg .restauraHTrue [] (List.replicate H .tick) [] []
        (List.replicate K ()) (List.replicate i ()) saida buffer₁ none teste) := …
```

**theorem** `TGLExt.PomboBinarioNaFita.casa_restauraHTrue_eval` (proof elided · prova elidida)

> Restauração de `H` no ramo verdadeiro.

```lean
private theorem casa_restauraHTrue_eval (t baseH i K : ℕ)
    (saida : List (Option Bool)) (buffer₁ buffer₂ : Option UnaryFrameSym) (teste : Bool) :
    casaBitsTick^[2 * t + 1]
      (some (casaBitsCfg .restauraHTrue [] (List.replicate t .tick) []
        (List.replicate baseH ()) (List.replicate K ()) (List.replicate i ()) saida
        buffer₁ buffer₂ teste)) =
      some (casaBitsCfg .emiteTrue [] [] [] (List.replicate (baseH + t) ())
        (List.replicate K ()) (List.replicate i ()) saida none buffer₂ teste) := …
```

**theorem** `TGLExt.PomboBinarioNaFita.casa_limpaHFinal_eval` (proof elided · prova elidida)

> Limpeza final de `H`.

```lean
private theorem casa_limpaHFinal_eval (H i : ℕ) (saida : List (Option Bool))
    (buffer₁ buffer₂ : Option UnaryFrameSym) (teste : Bool) :
    casaBitsTick^[H + 1]
      (some (casaBitsCfg .limpaHFinal [] [] [] (List.replicate H ()) []
        (List.replicate i ()) saida buffer₁ buffer₂ teste)) =
      some (casaBitsCfg .limpaIFinal [] [] [] [] [] (List.replicate i ())
        saida buffer₁ buffer₂ false) := …
```

**theorem** `TGLExt.PomboBinarioNaFita.casa_limpaIFinal_eval` (proof elided · prova elidida)

> Limpeza final do resíduo de `i`.

```lean
private theorem casa_limpaIFinal_eval (i : ℕ) (saida : List (Option Bool))
    (buffer₁ buffer₂ : Option UnaryFrameSym) (teste : Bool) :
    casaBitsTick^[i + 1]
      (some (casaBitsCfg .limpaIFinal [] [] [] [] [] (List.replicate i ())
        saida buffer₁ buffer₂ teste)) =
      some (casaBitsCfg .termina [] [] [] [] [] [] saida
        buffer₁ buffer₂ false) := …
```

**theorem** `TGLExt.PomboBinarioNaFita.casaBits_eval` (proof elided · prova elidida)

> Execução completa dos `k` bits, antes da reversão do codec de saída.

```lean
private theorem casaBits_eval (k H i : ℕ) (saida : List (Option Bool))
    (buffer₁ buffer₂ : Option UnaryFrameSym) (teste : Bool) :
    casaBitsTick^[casaBitsSteps k H i]
      (some (casaBitsCfg .bitLoop [] [] [] (List.replicate H ())
        (List.replicate k ()) (List.replicate i ()) saida buffer₁ buffer₂ teste)) =
      some (haltCfg casaBitsProgram
        (codificaOpcaoBitsReversa (some (casaPorPotencia k H i)) ++ saida)) := …
```

**def** `TGLExt.PomboBinarioNaFita.casaBitsDepoisCargaSteps`

> Relógio depois das cargas: detector, restauração/cargas no caso não saturado,
> ou limpeza total no caso saturado.

```lean
def casaBitsDepoisCargaSteps (H k i B : ℕ) : ℕ :=
  if H < B + 1 then
    (2 * H + 2) + (B - H + 1) + (2 * H + 1) + (2 * k + 1) +
      (2 * i + 1) + casaBitsSteps k H i
  else
    (2 * (B + 1) + 2) + (H - (B + 1) - 1 + 1) + (H + 1) + 1 +
      (k + 1) + (i + 1) + 1 + 1
```

**def** `TGLExt.PomboBinarioNaFita.casaBitsTotalSteps`

> Relógio builder total sobre `encodeUnaryFrame [H,k,i,B]`.

```lean
def casaBitsTotalSteps (H k i B : ℕ) : ℕ :=
  (3 * H + 1) + (2 * k + 1) + (2 * i + 1) + (2 * B + 1) + 1 +
    casaBitsDepoisCargaSteps H k i B
```

**def** `TGLExt.PomboBinarioNaFita.casaBits_run`

> Execução pública da máquina de detector e bits.

```lean
def casaBits_run (H k i B : ℕ) (hH : H ≤ B + 1) :
    EvalsToInTime (step casaBitsProgram)
      (initialCfg casaBitsProgram (encodeUnaryFrame [H, k, i, B]))
      (some (haltCfg casaBitsProgram
        (codificaOpcaoBitsReversa (casaPorPotenciaResposta k B H i))))
      (casaBitsTotalSteps H k i B) := …
```

**theorem** `TGLExt.PomboBinarioNaFita.casaBitsSteps_le` (proof elided · prova elidida)

> Cota quadrática folgada da recorrência de bits, incluindo índices fora da
> faixa e os resíduos de halving.

```lean
theorem casaBitsSteps_le (k H i : ℕ) :
    casaBitsSteps k H i ≤ 16 * (k + 1) * (H + i + 2) ^ 2 := …
```

**theorem** `TGLExt.PomboBinarioNaFita.casaBitsTotalSteps_le` (proof elided · prova elidida)

> Cota cúbica folgada de toda a execução, incluindo cargas, detector e
> limpeza de saturação.

```lean
theorem casaBitsTotalSteps_le (H k i B : ℕ) (hH : H ≤ B + 1) :
    casaBitsTotalSteps H k i B ≤ 128 * (H + k + i + B + 5) ^ 3 := …
```

**inductive** `TGLExt.PomboBinarioNaFita.EntradaCasaLimitada`

> Entrada da versão TM2 restrita: além de `k,B,i`, carrega a testemunha
> unária `H = potenciaLimitada k B`, que pode ser produzida pela máquina anterior.

```lean
inductive EntradaCasaLimitada where
  | intro (k b i h : ℕ) (potencia : h = potenciaLimitada k b)
```

**def** `TGLExt.PomboBinarioNaFita.EntradaCasaLimitada.k`

> Projeção do campo `k`.

```lean
def EntradaCasaLimitada.k (e : EntradaCasaLimitada) : ℕ :=
  match e with | .intro k _ _ _ _ => k
```

**def** `TGLExt.PomboBinarioNaFita.EntradaCasaLimitada.b`

> Projeção do campo `b`.

```lean
def EntradaCasaLimitada.b (e : EntradaCasaLimitada) : ℕ :=
  match e with | .intro _ b _ _ _ => b
```

**def** `TGLExt.PomboBinarioNaFita.EntradaCasaLimitada.i`

> Projeção do campo `i`.

```lean
def EntradaCasaLimitada.i (e : EntradaCasaLimitada) : ℕ :=
  match e with | .intro _ _ i _ _ => i
```

**def** `TGLExt.PomboBinarioNaFita.EntradaCasaLimitada.h`

> Projeção da potência carregada `h`.

```lean
def EntradaCasaLimitada.h (e : EntradaCasaLimitada) : ℕ :=
  match e with | .intro _ _ _ h _ => h
```

**theorem** `TGLExt.PomboBinarioNaFita.EntradaCasaLimitada.potencia` (proof elided · prova elidida)

> Invariante da entrada restrita.

```lean
theorem EntradaCasaLimitada.potencia (e : EntradaCasaLimitada) :
    e.h = potenciaLimitada e.k e.b := …
```

**def** `TGLExt.PomboBinarioNaFita.codificaEntradaCasaLimitada`

> Codec finito da entrada restrita.

```lean
def codificaEntradaCasaLimitada (e : EntradaCasaLimitada) : List UnaryFrameSym :=
  encodeUnaryFrame [e.h, e.k, e.i, e.b]
```

**def** `TGLExt.PomboBinarioNaFita.casaNumericaLimitada_computaEmTempoPolinomial`

> Contrato TM2 da casa com orçamento na entrada restrita.  O relógio é cúbico
> no tamanho do frame; a composição que produz `H` não é escondida neste bloco.

```lean
noncomputable def casaNumericaLimitada_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime codificaEntradaCasaLimitada codificaOpcaoBits
      (fun e : EntradaCasaLimitada => casaNumericaLimitada e.k e.b e.i) := …
```

**inductive** `TGLExt.PomboBinarioNaFita.PotenciaPrepLabel`

> Controle do adaptador que seleciona `(k,B)` e descarta `i`.

```lean
inductive PotenciaPrepLabel : Type
  | cargaK | cargaKNo | pulaI | cargaB | cargaBNo | emiteB | emiteBNo | marca | emiteK | emiteKNo | fim
  deriving DecidableEq, Fintype
```

**def** `TGLExt.PomboBinarioNaFita.potenciaPrepProgram`

> Adaptador direto do frame `(k,i,B)` ao par `(k,B)` usado pela potência.

```lean
def potenciaPrepProgram : Program UnaryFrameSym (Option Unit) where
  Label := PotenciaPrepLabel
  main := .cargaK
  op
    | .cargaK => .popInput .pulaI fun s =>
        if s = .separator then .pulaI else .cargaKNo
    | .cargaKNo => .pushWork₁ .tick .cargaK
    | .pulaI => .popInput .cargaB fun s =>
        if s = .separator then .cargaB else .pulaI
    | .cargaB => .popInput .emiteB fun s =>
        if s = .separator then .emiteB else .cargaBNo
    | .cargaBNo => .pushWork₂ .tick .cargaB
    | .emiteB => .popWork₂ .marca fun _ => .emiteBNo
    | .emiteBNo => .pushOutput (some ()) .emiteB
    | .marca => .pushOutput none .emiteK
    | .emiteK => .popWork₁ .fim fun _ => .emiteKNo
    | .emiteKNo => .pushOutput (some ()) .emiteK
    | .fim => .halt
```

**def** `TGLExt.PomboBinarioNaFita.potenciaPrepCfg`

> Configuração do adaptador de potência.

```lean
def potenciaPrepCfg (rotulo : PotenciaPrepLabel) (entrada : List UnaryFrameSym)
    (trabalho₁ trabalho₂ : List UnaryFrameSym) (saida : List (Option Unit) := [])
    (buffer₁ buffer₂ : Option UnaryFrameSym := none) (teste : Bool := false) :
    BuilderCfg potenciaPrepProgram :=
  { initialCfg potenciaPrepProgram entrada with
    label := some rotulo
    buffer₁ := buffer₁
    buffer₂ := buffer₂
    test := teste
    output := saida
    work₁ := trabalho₁
    work₂ := trabalho₂ }
```

**abbrev** `TGLExt.PomboBinarioNaFita.potenciaPrepTick`

```lean
abbrev potenciaPrepTick : Option (BuilderCfg potenciaPrepProgram) →
    Option (BuilderCfg potenciaPrepProgram) :=
  flip Option.bind (step potenciaPrepProgram)
```

**theorem** `TGLExt.PomboBinarioNaFita.potenciaPrep_compor` (proof elided · prova elidida)

```lean
private theorem potenciaPrep_compor {α : Type} (F : Option α → Option α)
    {n m : ℕ} {x y z : Option α}
    (hxy : F^[n] x = y) (hyz : F^[m] y = z) : F^[m + n] x = z := …
```

**theorem** `TGLExt.PomboBinarioNaFita.potenciaPrep_cargaK_eval` (proof elided · prova elidida)

```lean
private theorem potenciaPrep_cargaK_eval (K base i B : ℕ)
    (saida : List (Option Unit)) (buffer₁ buffer₂ : Option UnaryFrameSym) (teste : Bool) :
    potenciaPrepTick^[2 * K + 1]
      (some (potenciaPrepCfg .cargaK
        (List.replicate K .tick ++ .separator :: encodeUnaryFrame [i, B])
        (List.replicate base .tick) [] saida buffer₁ buffer₂ teste)) =
      some (potenciaPrepCfg .pulaI (encodeUnaryFrame [i, B])
        (List.replicate (base + K) .tick) [] saida (some .separator) buffer₂ teste) := …
```

**theorem** `TGLExt.PomboBinarioNaFita.potenciaPrep_pulaI_eval` (proof elided · prova elidida)

```lean
private theorem potenciaPrep_pulaI_eval (i K B : ℕ)
    (saida : List (Option Unit)) (buffer₁ buffer₂ : Option UnaryFrameSym) (teste : Bool) :
    potenciaPrepTick^[i + 1]
      (some (potenciaPrepCfg .pulaI
        (List.replicate i .tick ++ .separator :: encodeUnaryFrame [B])
        (List.replicate K .tick) [] saida buffer₁ buffer₂ teste)) =
      some (potenciaPrepCfg .cargaB (encodeUnaryFrame [B])
        (List.replicate K .tick) [] saida (some .separator) buffer₂ teste) := …
```

**theorem** `TGLExt.PomboBinarioNaFita.potenciaPrep_cargaB_eval` (proof elided · prova elidida)

```lean
private theorem potenciaPrep_cargaB_eval (B K base : ℕ)
    (saida : List (Option Unit)) (buffer₁ buffer₂ : Option UnaryFrameSym) (teste : Bool) :
    potenciaPrepTick^[2 * B + 1]
      (some (potenciaPrepCfg .cargaB (List.replicate B .tick ++ [UnaryFrameSym.separator])
        (List.replicate K .tick) (List.replicate base .tick) saida
        buffer₁ buffer₂ teste)) =
      some (potenciaPrepCfg .emiteB [] (List.replicate K .tick)
        (List.replicate (base + B) .tick) saida (some .separator) buffer₂ teste) := …
```

**theorem** `TGLExt.PomboBinarioNaFita.potenciaPrep_emiteB_eval` (proof elided · prova elidida)

```lean
private theorem potenciaPrep_emiteB_eval (B K : ℕ) (saida : List (Option Unit))
    (buffer₁ buffer₂ : Option UnaryFrameSym) (teste : Bool) :
    potenciaPrepTick^[2 * B + 1]
      (some (potenciaPrepCfg .emiteB [] (List.replicate K .tick)
        (List.replicate B .tick) saida buffer₁ buffer₂ teste)) =
      some (potenciaPrepCfg .marca [] (List.replicate K .tick) []
        (List.replicate B (some ()) ++ saida) buffer₁ none teste) := …
```

**theorem** `TGLExt.PomboBinarioNaFita.potenciaPrep_emiteK_eval` (proof elided · prova elidida)

```lean
private theorem potenciaPrep_emiteK_eval (K : ℕ) (saida : List (Option Unit))
    (buffer₁ buffer₂ : Option UnaryFrameSym) (teste : Bool) :
    potenciaPrepTick^[2 * K + 1]
      (some (potenciaPrepCfg .emiteK [] (List.replicate K .tick) [] saida
        buffer₁ buffer₂ teste)) =
      some (potenciaPrepCfg .fim [] [] []
        (List.replicate K (some ()) ++ saida) none buffer₂ teste) := …
```

**def** `TGLExt.PomboBinarioNaFita.potenciaPrepSteps`

> Relógio exato do adaptador `(k,i,B) ↦ (k,B)`.

```lean
def potenciaPrepSteps (k i B : ℕ) : ℕ := 4 * k + 4 * B + i + 7
```

**def** `TGLExt.PomboBinarioNaFita.potenciaPrep_run`

> Execução do adaptador de potência.

```lean
def potenciaPrep_run (k i B : ℕ) :
    EvalsToInTime (step potenciaPrepProgram)
      (initialCfg potenciaPrepProgram (encodeUnaryFrame [k, i, B]))
      (some (haltCfg potenciaPrepProgram
        (Fronteira418.parListas Unit (List.replicate k ()) (List.replicate B ()))))
      (potenciaPrepSteps k i B) := …
```

**theorem** `TGLExt.PomboBinarioNaFita.list_unit_replicate` (proof elided · prova elidida)

> Toda lista de `Unit` é sua reconstrução unária pelo comprimento.

```lean
private theorem list_unit_replicate (xs : List Unit) : List.replicate xs.length () = xs := …
```

**def** `TGLExt.PomboBinarioNaFita.potenciaPrep_computaEmTempoPolinomial`

> A seleção `(k,i,B) ↦ (k,B)` tem relógio polinomial explícito.

```lean
noncomputable def potenciaPrep_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime
      (fun p : List Unit × (List Unit × List Unit) =>
        entradaCasaFrame p.1 p.2.1 p.2.2)
      (fun p : List Unit × List Unit => Fronteira418.parListas Unit p.1 p.2)
      (fun p : List Unit × (List Unit × List Unit) => (p.1, p.2.2)) := …
```

**inductive** `TGLExt.PomboBinarioNaFita.PotenciaBlocoLabel`

> Controle da transformação de uma lista unária em um bloco com separador.

```lean
inductive PotenciaBlocoLabel : Type
  | move | marca | emite | emiteNo | fim
  deriving DecidableEq, Fintype
```

**def** `TGLExt.PomboBinarioNaFita.potenciaBlocoProgram`

> Adaptador linear `xs ↦ encodeUnaryFrameBlock xs.length`.

```lean
def potenciaBlocoProgram : Program Unit UnaryFrameSym where
  Label := PotenciaBlocoLabel
  main := .move
  op
    | .move => .moveInputWork₁ .marca fun _ => .move
    | .marca => .pushOutput .separator .emite
    | .emite => .popWork₁ .fim fun _ => .emiteNo
    | .emiteNo => .pushOutput .tick .emite
    | .fim => .halt
```

**def** `TGLExt.PomboBinarioNaFita.potenciaBlocoCfg`

> Configuração do adaptador de bloco.

```lean
def potenciaBlocoCfg (rotulo : PotenciaBlocoLabel) (entrada : List Unit)
    (trabalho : List Unit) (saida : List UnaryFrameSym := [])
    (buffer : Option Unit := none) (teste : Bool := false) :
    BuilderCfg potenciaBlocoProgram :=
  { initialCfg potenciaBlocoProgram entrada with
    label := some rotulo
    buffer₁ := buffer
    test := teste
    output := saida
    work₁ := trabalho }
```

**abbrev** `TGLExt.PomboBinarioNaFita.potenciaBlocoTick`

```lean
abbrev potenciaBlocoTick : Option (BuilderCfg potenciaBlocoProgram) →
    Option (BuilderCfg potenciaBlocoProgram) :=
  flip Option.bind (step potenciaBlocoProgram)
```

**theorem** `TGLExt.PomboBinarioNaFita.potenciaBloco_compor` (proof elided · prova elidida)

```lean
private theorem potenciaBloco_compor {α : Type} (F : Option α → Option α)
    {n m : ℕ} {x y z : Option α}
    (hxy : F^[n] x = y) (hyz : F^[m] y = z) : F^[m + n] x = z := …
```

**theorem** `TGLExt.PomboBinarioNaFita.potenciaBloco_move_eval` (proof elided · prova elidida)

```lean
private theorem potenciaBloco_move_eval (n base : ℕ) (saida : List UnaryFrameSym)
    (buffer : Option Unit) (teste : Bool) :
    potenciaBlocoTick^[n + 1]
      (some (potenciaBlocoCfg .move (List.replicate n ())
        (List.replicate base ()) saida buffer teste)) =
      some (potenciaBlocoCfg .marca [] (List.replicate (base + n) ())
        saida none teste) := …
```

**theorem** `TGLExt.PomboBinarioNaFita.potenciaBloco_emite_eval` (proof elided · prova elidida)

```lean
private theorem potenciaBloco_emite_eval (n : ℕ) (saida : List UnaryFrameSym)
    (buffer : Option Unit) (teste : Bool) :
    potenciaBlocoTick^[2 * n + 1]
      (some (potenciaBlocoCfg .emite [] (List.replicate n ()) saida buffer teste)) =
      some (potenciaBlocoCfg .fim [] [] (List.replicate n .tick ++ saida)
        none teste) := …
```

**def** `TGLExt.PomboBinarioNaFita.potenciaBlocoSteps`

> Relógio do adaptador de bloco unário.

```lean
def potenciaBlocoSteps (n : ℕ) : ℕ := 3 * n + 4
```

**def** `TGLExt.PomboBinarioNaFita.potenciaBloco_run`

> Execução do adaptador de bloco unário.

```lean
def potenciaBloco_run (n : ℕ) :
    EvalsToInTime (step potenciaBlocoProgram)
      (initialCfg potenciaBlocoProgram (List.replicate n ()))
      (some (haltCfg potenciaBlocoProgram (encodeUnaryFrameBlock n)))
      (potenciaBlocoSteps n) := …
```

**def** `TGLExt.PomboBinarioNaFita.potenciaParaBloco_computaEmTempoPolinomial`

> A transformação da potência em bloco unário tem relógio polinomial.

```lean
noncomputable def potenciaParaBloco_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime id id
      (fun xs : List Unit => encodeUnaryFrameBlock xs.length) := …
```

**def** `TGLExt.PomboBinarioNaFita.casaNumericaLimitada_semTestemunha_computaEmTempoPolinomial`

> Interface pública sem `H`: a máquina adaptadora constrói internamente a
> entrada restrita e a prova `rfl` corresponde à saída da TM2 de potência.

```lean
noncomputable def casaNumericaLimitada_semTestemunha_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime
      (fun p : List Unit × (List Unit × List Unit) =>
        entradaCasaFrame p.1 p.2.1 p.2.2)
      codificaOpcaoBits
      (fun p : List Unit × (List Unit × List Unit) =>
        casaNumericaLimitada p.1.length p.2.2.length p.2.1.length) := …
```

**inductive** `TGLExt.PomboBinarioNaFita.ParserFormulaFase`

> Fases finitas do parser: cláusula, literal, após `fimF`, testemunha ou
> inválido.

```lean
inductive ParserFormulaFase : Type
  | clausula | literal | depoisFormula | testemunha | invalido
  deriving DecidableEq, Fintype
```

**structure** `TGLExt.PomboBinarioNaFita.ParserFormulaEstado`

> Estado semântico completo; a TM2 usará apenas a fase e o bit de testemunha
> não vazia, nunca os índices ou as listas como controle finito.

```lean
structure ParserFormulaEstado where
  fase : ParserFormulaFase
  polaridade : Bool
  indice : ℕ
  atual : List (ℕ × Bool)
  clausulas : FormulaCrua
  bits : List Bool
```

**def** `TGLExt.PomboBinarioNaFita.parserFormulaInicial`

> Estado inicial: fórmula ainda não terminada, nenhum bit de testemunha.

```lean
def parserFormulaInicial : ParserFormulaEstado :=
  ⟨.clausula, false, 0, [], [], []⟩
```

**def** `TGLExt.PomboBinarioNaFita.parserFormulaPasso`

> Transição total do parser, incluindo todos os casos inválidos.

```lean
def parserFormulaPasso (s : ParserFormulaEstado) : Simbolo → ParserFormulaEstado
  | .litT =>
      match s.fase with
      | .clausula => { s with fase := .literal, polaridade := true, indice := 0 }
      | .literal =>
          { s with fase := .literal, atual := ((s.indice, s.polaridade) :: s.atual), polaridade := true, indice := 0 }
      | _ => { s with fase := .invalido }
  | .litF =>
      match s.fase with
      | .clausula => { s with fase := .literal, polaridade := false, indice := 0 }
      | .literal =>
          { s with fase := .literal, atual := ((s.indice, s.polaridade) :: s.atual), polaridade := false, indice := 0 }
      | _ => { s with fase := .invalido }
  | .tick =>
      match s.fase with
      | .literal => { s with indice := s.indice + 1 }
      | _ => { s with fase := .invalido }
  | .fimC =>
      match s.fase with
      | .clausula =>
          { s with clausulas := s.atual :: s.clausulas, atual := [] }
      | .literal =>
          { s with fase := .clausula, clausulas := ((s.indice, s.polaridade) :: s.atual) :: s.clausulas, atual := [] }
      | _ => { s with fase := .invalido }
  | .fimF =>
      match s.fase with
      | .clausula => { s with fase := .depoisFormula }
      | _ => { s with fase := .invalido }
  | .sep =>
      match s.fase with
      | .depoisFormula => { s with fase := .testemunha }
      | _ => { s with fase := .invalido }
  | .um =>
      match s.fase with
      | .testemunha => { s with bits := true :: s.bits }
      | _ => { s with fase := .invalido }
  | .zero =>
      match s.fase with
      | .testemunha => { s with bits := false :: s.bits }
      | _ => { s with fase := .invalido }
```

**def** `TGLExt.PomboBinarioNaFita.decodificaSoFormulaTotal`

> Parser público total.  A aceitação exige fim de fórmula, separador e
> testemunha vazia.

```lean
def decodificaSoFormulaTotal (word : List Simbolo) : Option FormulaCrua :=
  let s := word.foldl parserFormulaPasso parserFormulaInicial
  if s.fase = .testemunha then
    if s.bits = [] then some (s.clausulas.reverse.map List.reverse) else none
  else
    none
```

**def** `TGLExt.PomboBinarioNaFita.codificaRespostaParser`

> Código finito da resposta; `none` e `some []` são distintos.

```lean
def codificaRespostaParser : Option FormulaCrua → List (Option Simbolo)
  | none => [none]
  | some f => (codificaSoFormula f).map some ++ [none]
```

**def** `TGLExt.PomboBinarioNaFita.parserClausulasPrefixo`

> Prefixo de cláusulas já terminadas, antes de `fimF`.

```lean
def parserClausulasPrefixo (cs : FormulaCrua) : List Simbolo :=
  cs.reverse.flatMap fun C => codificaClausula C.reverse
```

**def** `TGLExt.PomboBinarioNaFita.parserFormulaPrefixo`

> Invariante de prefixo: cada estado não inválido descreve exatamente a palavra
> lida até agora.

```lean
def parserFormulaPrefixo (s : ParserFormulaEstado) : Option (List Simbolo) :=
  match s.fase with
  | .clausula =>
      some (parserClausulasPrefixo s.clausulas ++
        s.atual.reverse.flatMap codificaLiteral)
  | .literal =>
      some (parserClausulasPrefixo s.clausulas ++
        s.atual.reverse.flatMap codificaLiteral ++
          codificaLiteral (s.indice, s.polaridade))
  | .depoisFormula =>
      some (parserClausulasPrefixo s.clausulas ++
        s.atual.reverse.flatMap codificaLiteral ++ [.fimF])
  | .testemunha =>
      some (parserClausulasPrefixo s.clausulas ++
        s.atual.reverse.flatMap codificaLiteral ++ [.fimF, .sep] ++
          codificaBits s.bits.reverse)
  | .invalido => none
```

**def** `TGLExt.PomboBinarioNaFita.parserFormulaBitsOk`

> Antes da fase de testemunha não há bits acumulados.

```lean
def parserFormulaBitsOk (s : ParserFormulaEstado) : Prop :=
  match s.fase with
  | .testemunha | .invalido => True
  | _ => s.bits = []
```

**theorem** `TGLExt.PomboBinarioNaFita.parserFormulaPrefixo_passo` (proof elided · prova elidida)

> A transição válida acrescenta exatamente o símbolo lido ao prefixo.

```lean
theorem parserFormulaPrefixo_passo (s : ParserFormulaEstado) (a : Simbolo)
    (hnew : (parserFormulaPasso s a).fase ≠ .invalido)
    (hbits : parserFormulaBitsOk s) :
    parserFormulaPrefixo (parserFormulaPasso s a) =
      (parserFormulaPrefixo s).map (fun w => w ++ [a]) := …
```

**theorem** `TGLExt.PomboBinarioNaFita.parserFormulaInvalido_foldl` (proof elided · prova elidida)

> O estado inválido permanece inválido sob qualquer continuação.

```lean
theorem parserFormulaInvalido_foldl (rest : List Simbolo) (s : ParserFormulaEstado)
    (hs : s.fase = .invalido) : (rest.foldl parserFormulaPasso s).fase = .invalido := …
```

**theorem** `TGLExt.PomboBinarioNaFita.parserFormulaBitsOk_passo` (proof elided · prova elidida)

> A condição sobre bits é preservada por qualquer transição válida.

```lean
theorem parserFormulaBitsOk_passo (s : ParserFormulaEstado) (a : Simbolo)
    (hnew : (parserFormulaPasso s a).fase ≠ .invalido)
    (hbits : parserFormulaBitsOk s) : parserFormulaBitsOk (parserFormulaPasso s a) := …
```

**theorem** `TGLExt.PomboBinarioNaFita.parserFormulaPrefixo_foldl` (proof elided · prova elidida)

> O prefixo de uma continuação válida é a palavra anterior concatenada a ela.

```lean
theorem parserFormulaPrefixo_foldl (rest : List Simbolo) :
    ∀ (s : ParserFormulaEstado) (w : List Simbolo),
      parserFormulaPrefixo s = some w → parserFormulaBitsOk s →
      (rest.foldl parserFormulaPasso s).fase ≠ .invalido →
      parserFormulaPrefixo (rest.foldl parserFormulaPasso s) = some (w ++ rest) := …
```

**theorem** `TGLExt.PomboBinarioNaFita.parserFormulaPrefixo_total` (proof elided · prova elidida)

> A palavra lida desde o estado inicial é exatamente o prefixo de um estado
> final não inválido.

```lean
theorem parserFormulaPrefixo_total (word : List Simbolo)
    (hvalid : (word.foldl parserFormulaPasso parserFormulaInicial).fase ≠ .invalido) :
    parserFormulaPrefixo (word.foldl parserFormulaPasso parserFormulaInicial) =
      some word := …
```

**def** `TGLExt.PomboBinarioNaFita.parserFormulaAtualOk`

> Fora de uma cláusula/literal em construção, `atual` já foi esvaziado.

```lean
def parserFormulaAtualOk (s : ParserFormulaEstado) : Prop :=
  match s.fase with
  | .clausula | .depoisFormula | .testemunha => s.atual = []
  | _ => True
```

**theorem** `TGLExt.PomboBinarioNaFita.parserFormulaAtualOk_passo` (proof elided · prova elidida)

> Essa invariante é preservada por toda transição, inclusive as inválidas.

```lean
theorem parserFormulaAtualOk_passo (s : ParserFormulaEstado) (a : Simbolo)
    (h : parserFormulaAtualOk s) : parserFormulaAtualOk (parserFormulaPasso s a) := …
```

**theorem** `TGLExt.PomboBinarioNaFita.parserFormulaAtualOk_foldl` (proof elided · prova elidida)

> A invariante de `atual` vale após qualquer palavra.

```lean
theorem parserFormulaAtualOk_foldl (word : List Simbolo) :
    ∀ s, parserFormulaAtualOk s → parserFormulaAtualOk (word.foldl parserFormulaPasso s) := …
```

**theorem** `TGLExt.PomboBinarioNaFita.decodificaSoFormulaTotal_eq_some` (proof elided · prova elidida)

> Todo aceite do parser é literalmente a codificação pública da fórmula
> reconhecida, sem palavras inválidas aceitas acidentalmente.

```lean
theorem decodificaSoFormulaTotal_eq_some {word : List Simbolo} {f : FormulaCrua}
    (h : decodificaSoFormulaTotal word = some f) : word = codificaSoFormula f := …
```

**theorem** `TGLExt.PomboBinarioNaFita.parserFormulaTicks_exec` (proof elided · prova elidida)

> Ticks incrementam o índice de um literal em construção.

```lean
theorem parserFormulaTicks_exec (i : ℕ) :
    ∀ s : ParserFormulaEstado, s.fase = .literal →
      (List.replicate i Simbolo.tick).foldl parserFormulaPasso s =
        { s with indice := s.indice + i } := …
```

**theorem** `TGLExt.PomboBinarioNaFita.parserFormulaLiteral_literal` (proof elided · prova elidida)

> Um literal encontrado durante outro literal arquiva o anterior e começa um
> novo índice.

```lean
theorem parserFormulaLiteral_literal (i : ℕ) (b : Bool) (s : ParserFormulaEstado)
    (hf : s.fase = .literal) :
    (codificaLiteral (i, b)).foldl parserFormulaPasso s =
      { fase := .literal, polaridade := b, indice := i,
        atual := (s.indice, s.polaridade) :: s.atual,
        clausulas := s.clausulas, bits := s.bits } := …
```

**theorem** `TGLExt.PomboBinarioNaFita.parserFormulaLiteral_clausula` (proof elided · prova elidida)

> O primeiro literal de uma cláusula começa sem arquivar outro literal.

```lean
theorem parserFormulaLiteral_clausula (i : ℕ) (b : Bool) (s : ParserFormulaEstado)
    (hf : s.fase = .clausula) :
    (codificaLiteral (i, b)).foldl parserFormulaPasso s =
      { fase := .literal, polaridade := b, indice := i,
        atual := s.atual, clausulas := s.clausulas, bits := s.bits } := …
```

**theorem** `TGLExt.PomboBinarioNaFita.parserFormulaRestoClausula_exec` (proof elided · prova elidida)

> Processa o restante de uma cláusula e seu `fimC`, preservando a ordem inversa
> usada pelo acumulador.

```lean
theorem parserFormulaRestoClausula_exec (rest : List (ℕ × Bool)) :
    ∀ s : ParserFormulaEstado, s.fase = .literal →
      ∃ pol idx,
        (rest.flatMap codificaLiteral ++ [Simbolo.fimC]).foldl parserFormulaPasso s =
          { fase := .clausula, polaridade := pol,
            indice := idx, atual := [],
            clausulas := (rest.reverse ++ [(s.indice, s.polaridade)] ++ s.atual) ::
              s.clausulas,
            bits := s.bits } := …
```

**theorem** `TGLExt.PomboBinarioNaFita.parserFormulaClausula_exec` (proof elided · prova elidida)

> Processa uma cláusula completa, com uma configuração final explícita a menos
> da polaridade e do índice irrelevantes para a próxima cláusula.

```lean
theorem parserFormulaClausula_exec (C : List (ℕ × Bool)) (s : ParserFormulaEstado)
    (hf : s.fase = .clausula) :
    ∃ pol idx,
      (codificaClausula C).foldl parserFormulaPasso s =
        ⟨.clausula, pol, idx, [], (C.reverse ++ s.atual) :: s.clausulas, s.bits⟩ := …
```

**theorem** `TGLExt.PomboBinarioNaFita.parserFormulaClausulas_exec` (proof elided · prova elidida)

> Processa uma lista de cláusulas, acumulando suas reversas na ordem inversa.

```lean
theorem parserFormulaClausulas_exec (fs : FormulaCrua) :
    ∀ (pol : Bool) (idx : ℕ) (cs : FormulaCrua),
      ∃ pol' idx',
        (fs.flatMap codificaClausula).foldl parserFormulaPasso
          ⟨.clausula, pol, idx, [], cs, []⟩ =
        ⟨.clausula, pol', idx', [], (fs.map List.reverse).reverse ++ cs, []⟩ := …
```

**theorem** `TGLExt.PomboBinarioNaFita.decodificaSoFormulaTotal_canonico` (proof elided · prova elidida)

> Round-trip público e total: toda fórmula codificada é recuperada exatamente.

```lean
theorem decodificaSoFormulaTotal_canonico (f : FormulaCrua) :
    decodificaSoFormulaTotal (codificaSoFormula f) = some f := …
```

**def** `TGLExt.PomboBinarioNaFita.parserFormulaResumoPasso`

> Projeção finita do parser: apenas a fase e o predicado `bits = []` são
> necessários para decidir a aceitação.

```lean
def parserFormulaResumoPasso (fase : ParserFormulaFase) (bitsVazios : Bool)
    (a : Simbolo) : ParserFormulaFase × Bool :=
  let s := parserFormulaPasso
    { fase := fase, polaridade := false, indice := 0, atual := [],
      clausulas := [], bits := if bitsVazios then [] else [false] } a
  (s.fase, s.bits.isEmpty)
```

**theorem** `TGLExt.PomboBinarioNaFita.parserFormulaResumoPasso_correto` (proof elided · prova elidida)

> A projeção finita calcula exatamente a fase e o estado dos bits do parser
> completo, sem armazenar índices ou cláusulas na etiqueta.

```lean
theorem parserFormulaResumoPasso_correto (s : ParserFormulaEstado) (a : Simbolo) :
    parserFormulaResumoPasso s.fase s.bits.isEmpty a =
      ((parserFormulaPasso s a).fase, (parserFormulaPasso s a).bits.isEmpty) := …
```

**inductive** `TGLExt.PomboBinarioNaFita.ParserFormulaTM2Label`

> Controle finito da TM2.  Os argumentos são todos finitos; nenhum índice ou
> cláusula entra no controle.

```lean
inductive ParserFormulaTM2Label : Type
  | leitura (fase : ParserFormulaFase) (bitsVazios : Bool)
  | guarda (a : Simbolo) (fase : ParserFormulaFase) (bitsVazios : Bool)
  | drena | rejeita | marca | emite | emiteSimbolo (a : Simbolo) | fim
  deriving DecidableEq, Fintype
```

**def** `TGLExt.PomboBinarioNaFita.parserFormulaProgram`

> Dois passos por símbolo: retirar da entrada e guardar em `work₂`.  No fim da
> entrada, o próprio `popInput` escolhe o ramo de aceitação ou rejeição.

```lean
def parserFormulaProgram : Program Simbolo (Option Simbolo) where
  Label := ParserFormulaTM2Label
  main := .leitura .clausula true
  op
    | .leitura fase bitsVazios =>
        .popInput
          (if fase = .testemunha ∧ bitsVazios = true then .marca else .drena)
          (fun a =>
            let r := parserFormulaResumoPasso fase bitsVazios a
            .guarda a r.1 r.2)
    | .guarda a fase bitsVazios => .pushWork₂ a (.leitura fase bitsVazios)
    | .drena => .popWork₂ .rejeita (fun _ => .drena)
    | .rejeita => .pushOutput none .fim
    | .marca => .pushOutput none .emite
    | .emite => .popWork₂ .fim (fun a => .emiteSimbolo a)
    | .emiteSimbolo a => .pushOutput (some a) .emite
    | .fim => .halt
```

**def** `TGLExt.PomboBinarioNaFita.parserFormulaCfg`

> Configuração explícita da TM2; `work₁` e os três contadores permanecem
> sempre vazios.

```lean
def parserFormulaCfg (rotulo : ParserFormulaTM2Label) (entrada trabalho : List Simbolo)
    (saida : List (Option Simbolo) := []) (buffer₁ buffer₂ : Option Simbolo := none)
    (teste : Bool := false) : BuilderCfg parserFormulaProgram :=
  { initialCfg parserFormulaProgram entrada with
    label := some rotulo
    buffer₁ := buffer₁
    buffer₂ := buffer₂
    test := teste
    output := saida
    work₂ := trabalho }
```

**abbrev** `TGLExt.PomboBinarioNaFita.parserFormulaTick`

```lean
abbrev parserFormulaTick : Option (BuilderCfg parserFormulaProgram) →
    Option (BuilderCfg parserFormulaProgram) :=
  flip Option.bind (step parserFormulaProgram)
```

**theorem** `TGLExt.PomboBinarioNaFita.parserFormula_compor` (proof elided · prova elidida)

> Composição de equações de iteração na ordem temporal das fases.

```lean
private theorem parserFormula_compor {α : Type} (F : Option α → Option α)
    {n m : ℕ} {x y z : Option α}
    (hxy : F^[n] x = y) (hyz : F^[m] y = z) : F^[m + n] x = z := …
```

**theorem** `TGLExt.PomboBinarioNaFita.parserFormula_leitura_eval` (proof elided · prova elidida)

> A leitura termina com a entrada vazia, `work₂ = rest.reverse ++ trabalho` e
> a etiqueta de decisão determinada pelo resumo do estado final.

```lean
private theorem parserFormula_leitura_eval (rest : List Simbolo)
    (s : ParserFormulaEstado) (trabalho : List Simbolo)
    (saida : List (Option Simbolo)) (buffer₁ buffer₂ : Option Simbolo) (teste : Bool) :
    parserFormulaTick^[2 * rest.length + 1]
      (some (parserFormulaCfg (.leitura s.fase s.bits.isEmpty) rest trabalho saida
        buffer₁ buffer₂ teste)) =
      some (parserFormulaCfg
        (if (rest.foldl parserFormulaPasso s).fase = .testemunha ∧
            (rest.foldl parserFormulaPasso s).bits.isEmpty = true then .marca else .drena)
        [] (rest.reverse ++ trabalho) saida none buffer₂ teste) := …
```

**theorem** `TGLExt.PomboBinarioNaFita.parserFormula_emite_eval` (proof elided · prova elidida)

> A emissão desempilha `xs` e produz `xs.reverse`, cada símbolo protegido por
> `some`, antes da saída já acumulada.

```lean
private theorem parserFormula_emite_eval (xs : List Simbolo)
    (saida : List (Option Simbolo)) (buffer₁ buffer₂ : Option Simbolo) (teste : Bool) :
    parserFormulaTick^[2 * xs.length + 1]
      (some (parserFormulaCfg .emite [] xs saida buffer₁ buffer₂ teste)) =
      some (parserFormulaCfg .fim [] [] ((xs.reverse.map some) ++ saida)
        buffer₁ none teste) := …
```

**theorem** `TGLExt.PomboBinarioNaFita.parserFormula_drena_eval` (proof elided · prova elidida)

> A rejeição drena todo `work₂`, sem tocar na saída, e deixa os buffers de
> trabalho limpos antes de emitir o marcador `none`.

```lean
private theorem parserFormula_drena_eval (xs : List Simbolo)
    (saida : List (Option Simbolo)) (buffer₁ buffer₂ : Option Simbolo) (teste : Bool) :
    parserFormulaTick^[xs.length + 1]
      (some (parserFormulaCfg .drena [] xs saida buffer₁ buffer₂ teste)) =
      some (parserFormulaCfg .rejeita [] [] saida buffer₁ none teste) := …
```

**def** `TGLExt.PomboBinarioNaFita.parserFormulaSteps`

> Relógio linear comum aos ramos válido e inválido.

```lean
def parserFormulaSteps (n : ℕ) : ℕ := 4 * n + 4
```

**def** `TGLExt.PomboBinarioNaFita.parserFormula_run`

> Execução total do parser na TM2, incluindo limpeza das pilhas e buffers.

```lean
def parserFormula_run (input : List Simbolo) :
    EvalsToInTime (step parserFormulaProgram)
      (initialCfg parserFormulaProgram input)
      (some (haltCfg parserFormulaProgram
        (codificaRespostaParser (decodificaSoFormulaTotal input))))
      (parserFormulaSteps input.length) := …
```

**def** `TGLExt.PomboBinarioNaFita.decodificaSoFormulaTotal_computaEmTempoPolinomial`

> O parser total é computável em tempo polinomial por uma TM2 explícita, com
> saída codificada sem confundir rejeição e fórmula vazia.

```lean
noncomputable def decodificaSoFormulaTotal_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime id codificaRespostaParser
      decodificaSoFormulaTotal := …
```

**inductive** `TGLExt.PomboBinarioNaFita.StatusPomboSerial`

> Estado de controle da iteração: `pronto none` é esgotamento, enquanto
> `andando` ainda não tem resposta.

```lean
inductive StatusPomboSerial : Type
  | andando
  | pronto (resposta : Option Bool)
  deriving DecidableEq, Repr
```

**structure** `TGLExt.PomboBinarioNaFita.EstadoPomboSerial`

> Estado concreto, sem provas embutidas.  A fórmula restante é dado do estado.

```lean
structure EstadoPomboSerial where
  global : ℕ
  k : ℕ
  q : ℕ
  p : ℕ
  i : ℕ
  resto : FormulaCrua
  status : StatusPomboSerial
```

**def** `TGLExt.PomboBinarioNaFita.comparaPomboNumericoPasso`

> Uma etapa pública da recursão, já traduzida para `Option Bool`.

```lean
def comparaPomboNumericoPasso (global k q p i : ℕ) (f : FormulaCrua) : Option Bool :=
  if 2 ^ k + 1 ≤ q then
    some (decide (f = []))
  else
    match f with
    | [] => some false
    | C :: rest =>
        if global < custoCelulaPomboGlobal k then
          none
        else if C = clausulaCrua k p q (casaNumerica k i) then
          let e := proximoEstadoPomboNumerico k q p i
          comparaPomboNumerico (global - custoCelulaPomboGlobal k)
            k e.1 e.2.1 e.2.2 rest
        else
          some false
```

**theorem** `TGLExt.PomboBinarioNaFita.comparaPomboNumerico_eq_passo` (proof elided · prova elidida)

> A equação de passo é exatamente a equação recursiva já verificada.

```lean
theorem comparaPomboNumerico_eq_passo (global k q p i : ℕ) (f : FormulaCrua) :
    comparaPomboNumerico global k q p i f =
      comparaPomboNumericoPasso global k q p i f := …
```

**def** `TGLExt.PomboBinarioNaFita.passoPomboSerial`

> Uma iteração serializada.  A casa usa o orçamento global como corte; se o
> corte satura, a iteração conclui `none`, sem afirmar equivalência com a recursão
> ideal nesse caso.

```lean
def passoPomboSerial (s : EstadoPomboSerial) : EstadoPomboSerial := …
```

**def** `TGLExt.PomboBinarioNaFita.semanticaPomboSerial`

> Leitura semântica de um estado: um estado pronto já carrega sua resposta;
> um estado ativo usa o comparador recursivo existente.

```lean
def semanticaPomboSerial (s : EstadoPomboSerial) : Option Bool :=
  match s.status with
  | .pronto resposta => resposta
  | .andando => comparaPomboNumerico s.global s.k s.q s.p s.i s.resto
```

**theorem** `TGLExt.PomboBinarioNaFita.semanticaPomboSerial_andando` (proof elided · prova elidida)

> Leitura ativa depois de uma única reescrita recursiva controlada.

```lean
theorem semanticaPomboSerial_andando (s : EstadoPomboSerial)
    (hs : s.status = .andando) :
    semanticaPomboSerial s = comparaPomboNumericoPasso s.global s.k s.q s.p s.i s.resto := …
```

**theorem** `TGLExt.PomboBinarioNaFita.casaNumericaLimitada_valor` (proof elided · prova elidida)

> O valor de uma casa produzida sem saturação é a casa ideal.

```lean
theorem casaNumericaLimitada_valor {k global i : ℕ} {casa : List Bool}
    (h : casaNumericaLimitada k global i = some casa) : casa = casaNumerica k i := …
```

**theorem** `TGLExt.PomboBinarioNaFita.passoPomboSerial_pronto` (proof elided · prova elidida)

> Estados prontos são idempotentes pela iteração.

```lean
theorem passoPomboSerial_pronto (s : EstadoPomboSerial) (r : Option Bool)
    (hs : s.status = .pronto r) : passoPomboSerial s = s := …
```

**theorem** `TGLExt.PomboBinarioNaFita.passoPomboSerial_sound` (proof elided · prova elidida)

> Correção direcional sem hipótese de orçamento: qualquer resposta booleana
> produzida pela iteração é a resposta da recursão original.  A saturação só pode
> introduzir `none`, nunca trocar um veredito booleano.

```lean
theorem passoPomboSerial_sound {s : EstadoPomboSerial} {b : Bool}
    (h : semanticaPomboSerial (passoPomboSerial s) = some b) :
    semanticaPomboSerial s = some b := …
```

**theorem** `TGLExt.PomboBinarioNaFita.passoPomboSerial_semantica_of_potencia_le` (proof elided · prova elidida)

> Sob `2^k≤global`, o corte da casa não satura e a iteração preserva
> exatamente a semântica, inclusive o resultado `none`.

```lean
theorem passoPomboSerial_semantica_of_potencia_le (s : EstadoPomboSerial)
    (hpow : 2 ^ s.k ≤ s.global) :
    semanticaPomboSerial (passoPomboSerial s) = semanticaPomboSerial s := …
```

**theorem** `TGLExt.PomboBinarioNaFita.passoPomboSerial_avanca` (proof elided · prova elidida)

> Forma exata do avanço: desconta o custo, consome a cabeça e aplica a
> transição lexicográfica existente.

```lean
theorem passoPomboSerial_avanca (s : EstadoPomboSerial) (C : List (ℕ × Bool))
    (rest : FormulaCrua) (hs : s.status = .andando) (hr : s.resto = C :: rest)
    (hq : ¬ 2 ^ s.k + 1 ≤ s.q) (hg : ¬ s.global < custoCelulaPomboGlobal s.k)
    (hpow : 2 ^ s.k ≤ s.global)
    (hC : C = clausulaCrua s.k s.p s.q (casaNumerica s.k s.i)) :
    passoPomboSerial s =
      let e := …
```

**def** `TGLExt.PomboBinarioNaFita.estadoPomboSerialInicial`

> Estado inicial da travessia numérica.

```lean
def estadoPomboSerialInicial (global k : ℕ) (f : FormulaCrua) : EstadoPomboSerial :=
  ⟨global, k, 1, 0, 0, f, .andando⟩
```

**theorem** `TGLExt.PomboBinarioNaFita.estadoPomboSerialInicial_sound` (proof elided · prova elidida)

> Um aceite serializado desde o estado inicial certifica exatamente a fórmula
> canônica, herdando a correção já provada do comparador.

```lean
theorem estadoPomboSerialInicial_sound {global k : ℕ} {f : FormulaCrua}
    (h : semanticaPomboSerial (estadoPomboSerialInicial global k f) = some true) :
    pomboCruo k = f := …
```

**def** `TGLExt.PomboBinarioNaFita.codificaContadorPombo`

> Contador unário terminado por `sep`.

```lean
def codificaContadorPombo (n : ℕ) : List Simbolo :=
  List.replicate n .tick ++ [.sep]
```

**def** `TGLExt.PomboBinarioNaFita.codificaStatusPombo`

> Status em dois símbolos; os quatro valores são distintos por construção.

```lean
def codificaStatusPombo : StatusPomboSerial → List Simbolo
  | .andando => [.um, .um]
  | .pronto none => [.um, .zero]
  | .pronto (some false) => [.zero, .litF]
  | .pronto (some true) => [.zero, .litT]
```

**def** `TGLExt.PomboBinarioNaFita.decodificaStatusPombo`

> Leitura total do status.

```lean
def decodificaStatusPombo : List Simbolo → Option StatusPomboSerial
  | [.um, .um] => some .andando
  | [.um, .zero] => some (.pronto none)
  | [.zero, .litF] => some (.pronto (some false))
  | [.zero, .litT] => some (.pronto (some true))
  | _ => none
```

**def** `TGLExt.PomboBinarioNaFita.decodificaContadorPombo`

> Leitura de um contador e do sufixo ainda não consumido.

```lean
def decodificaContadorPombo : List Simbolo → Option (ℕ × List Simbolo)
  | .tick :: rest =>
      (fun p => (p.1 + 1, p.2)) <$> decodificaContadorPombo rest
  | .sep :: rest => some (0, rest)
  | _ => none
```

**def** `TGLExt.PomboBinarioNaFita.codificaPomboSerial`

> Codec do estado completo; a fórmula está materialmente presente na fita.

```lean
def codificaPomboSerial (s : EstadoPomboSerial) : List Simbolo :=
  codificaContadorPombo s.global ++ codificaContadorPombo s.k ++
    codificaContadorPombo s.q ++ codificaContadorPombo s.p ++
    codificaContadorPombo s.i ++ codificaSoFormula s.resto ++
    codificaStatusPombo s.status
```

**def** `TGLExt.PomboBinarioNaFita.decodificaPomboSerial`

> Decodificador total.  Os dois últimos símbolos são o status; o prefixo
> anterior a eles é validado pelo parser total de fórmulas.

```lean
def decodificaPomboSerial (w : List Simbolo) : Option EstadoPomboSerial := do
  let ⟨global, w⟩ ← decodificaContadorPombo w
  let ⟨k, w⟩ ← decodificaContadorPombo w
  let ⟨q, w⟩ ← decodificaContadorPombo w
  let ⟨p, w⟩ ← decodificaContadorPombo w
  let ⟨i, w⟩ ← decodificaContadorPombo w
  let corte := w.length - 2
  let resto ← decodificaSoFormulaTotal (w.take corte)
  let status ← decodificaStatusPombo (w.drop corte)
  return (⟨global, k, q, p, i, resto, status⟩ : EstadoPomboSerial)
```

**theorem** `TGLExt.PomboBinarioNaFita.decodificaContadorPombo_prefixo` (proof elided · prova elidida)

> Leitura exata de um contador seguido de qualquer sufixo.

```lean
theorem decodificaContadorPombo_prefixo (n : ℕ) (rest : List Simbolo) :
    decodificaContadorPombo (codificaContadorPombo n ++ rest) = some (n, rest) := …
```

**theorem** `TGLExt.PomboBinarioNaFita.decodificaStatusPombo_codifica` (proof elided · prova elidida)

```lean
@[simp] theorem decodificaStatusPombo_codifica (status : StatusPomboSerial) :
    decodificaStatusPombo (codificaStatusPombo status) = some status := …
```

**theorem** `TGLExt.PomboBinarioNaFita.codificaStatusPombo_length` (proof elided · prova elidida)

```lean
@[simp] theorem codificaStatusPombo_length (status : StatusPomboSerial) :
    (codificaStatusPombo status).length = 2 := …
```

**theorem** `TGLExt.PomboBinarioNaFita.decodificaPomboSerial_codifica` (proof elided · prova elidida)

> Round-trip do estado completo, incluindo fórmula e os três resultados
> possíveis `none`, `some false` e `some true`.

```lean
theorem decodificaPomboSerial_codifica (s : EstadoPomboSerial) :
    decodificaPomboSerial (codificaPomboSerial s) = some s := …
```

**theorem** `TGLExt.PomboBinarioNaFita.codificaPomboSerial_injective` (proof elided · prova elidida)

> O codec é injetivo porque o decodificador total inverte toda imagem.

```lean
theorem codificaPomboSerial_injective : Function.Injective codificaPomboSerial := …
```

**theorem** `TGLExt.PomboBinarioNaFita.passoPomboSerialInicial_sound` (proof elided · prova elidida)

> Um aceite já produzido pela iteração inicial continua certificando a fórmula
> canônica; esgotamento `none` não é tratado como aceite.

```lean
theorem passoPomboSerialInicial_sound {global k : ℕ} {f : FormulaCrua}
    (h : semanticaPomboSerial (passoPomboSerial (estadoPomboSerialInicial global k f)) =
      some true) : pomboCruo k = f := …
```

**structure** `TGLExt.PomboBinarioNaFita.EntradaClausulaPombo`

> Entrada da montagem, sem provas embutidas.

```lean
structure EntradaClausulaPombo where
  k : ℕ
  p : ℕ
  q : ℕ
  casa : List Bool
```

**def** `TGLExt.PomboBinarioNaFita.valorBitClausula`

> Cada bit ocupa um campo unário de valor zero ou um.

```lean
def valorBitClausula (b : Bool) : ℕ := if b then 1 else 0
```

**def** `TGLExt.PomboBinarioNaFita.codificaEntradaClausulaPombo`

> Codec finito total: três contadores seguidos dos campos da casa.

```lean
def codificaEntradaClausulaPombo (e : EntradaClausulaPombo) : List UnaryFrameSym :=
  encodeUnaryFrame ([e.k, e.p, e.q] ++ e.casa.map valorBitClausula)
```

**def** `TGLExt.PomboBinarioNaFita.ladoClausulaPombo`

> Lado `p` da cláusula, antes do terminador `fimC`.

```lean
def ladoClausulaPombo (k p : ℕ) (h : List Bool) : List (ℕ × Bool) :=
  (List.range k).map fun b => (p * k + b, !(h[b]?.getD false))
```

**def** `TGLExt.PomboBinarioNaFita.codificaLadoClausulaPombo`

> Fita do lado `p`, na ordem original dos índices.

```lean
def codificaLadoClausulaPombo (k p : ℕ) (h : List Bool) : List Simbolo :=
  (ladoClausulaPombo k p h).flatMap codificaLiteral
```

**def** `TGLExt.PomboBinarioNaFita.codificaLadoPomboDesde`

> Recursão usada pela máquina: índice atual, quantidade restante e sufixo de
> bits ainda não consumido.

```lean
def codificaLadoPomboDesde (indice : ℕ) : ℕ → List Bool → List Simbolo
  | 0, _ => []
  | restantes + 1, bits =>
      codificaLiteral (indice, !(bits[0]?.getD false)) ++
        codificaLadoPomboDesde (indice + 1) restantes (bits.drop 1)
```

**theorem** `TGLExt.PomboBinarioNaFita.codificaLadoPomboDesde_range'` (proof elided · prova elidida)

> A recursão operacional cobre um `range'` arbitrário, inclusive bits ausentes.

```lean
theorem codificaLadoPomboDesde_range' (indice b n : ℕ) (h : List Bool) :
    codificaLadoPomboDesde (indice + b) n (h.drop b) =
      (List.range' b n).flatMap fun x =>
        codificaLiteral (indice + x, !(h[x]?.getD false)) := …
```

**theorem** `TGLExt.PomboBinarioNaFita.codificaLadoClausulaPombo_eq_desde` (proof elided · prova elidida)

> O lado público é a recursão iniciada em `p*k`, com todos os bits.

```lean
theorem codificaLadoClausulaPombo_eq_desde (k p : ℕ) (h : List Bool) :
    codificaLadoClausulaPombo k p h = codificaLadoPomboDesde (p * k) k h := …
```

**inductive** `TGLExt.PomboBinarioNaFita.MontaLadoPomboLabel`

> Controle da máquina direta do lado `p`.

```lean
inductive MontaLadoPomboLabel : Type
  | cargaK | guardaK | cargaP | incrementaP | descartaQ
  | externo | restauraK | incRestauraK | interno | internoConta | internoGuarda | normaliza
  | finalK | finalKInc | rodada | casa | fechaFalsa | emiteT | emiteF | limpaBufferCasa
  | ticks | ticksEmite | ticksConta | restauraIndice | restauraIndiceInc | incrementaIndice
  | limpaEntrada | limpaIndice | fim | erro
  deriving DecidableEq, Fintype
```

**def** `TGLExt.PomboBinarioNaFita.montaLadoPomboProgram`

> Programa TM2 direto do lado `p` de uma cláusula.  A saída nasce invertida por `pushOutput`; a
> reversão é composta em `montaLadoClausulaPombo_computaEmTempoPolinomial` [REAL].

```lean
def montaLadoPomboProgram : Program UnaryFrameSym Simbolo where …
```

**def** `TGLExt.PomboBinarioNaFita.montaLadoPomboCfg`

> Configuração explícita de todos os recursos do programa.

```lean
def montaLadoPomboCfg (rotulo : MontaLadoPomboLabel)
    (entrada : List UnaryFrameSym) (saida : List Simbolo)
    (trabalho₁ trabalho₂ : List UnaryFrameSym)
    (contador₁ contador₂ contador₃ : List Unit)
    (buffer₁ buffer₂ : Option UnaryFrameSym := none) (teste : Bool := false) :
    BuilderCfg montaLadoPomboProgram :=
  { initialCfg montaLadoPomboProgram entrada with
    label := some rotulo
    buffer₁ := buffer₁
    buffer₂ := buffer₂
    test := teste
    output := saida
    work₁ := trabalho₁
    work₂ := trabalho₂
    counter₁ := contador₁
    counter₂ := contador₂
    counter₃ := contador₃ }
```

**abbrev** `TGLExt.PomboBinarioNaFita.montaLadoPomboTick`

```lean
abbrev montaLadoPomboTick : Option (BuilderCfg montaLadoPomboProgram) →
    Option (BuilderCfg montaLadoPomboProgram) :=
  flip Option.bind (step montaLadoPomboProgram)
```

**theorem** `TGLExt.PomboBinarioNaFita.replicate_cons_append` (proof elided · prova elidida)

```lean
private theorem replicate_cons_append {α : Type} (n : ℕ) (a : α) (rest : List α) :
    List.replicate n a ++ a :: rest = a :: (List.replicate n a ++ rest) := …
```

**theorem** `TGLExt.PomboBinarioNaFita.montaLadoPombo_compor` (proof elided · prova elidida)

```lean
private theorem montaLadoPombo_compor {α : Type} (F : Option α → Option α)
    {n m : ℕ} {x y z : Option α}
    (hxy : F^[n] x = y) (hyz : F^[m] y = z) : F^[m + n] x = z := …
```

**theorem** `TGLExt.PomboBinarioNaFita.montaLado_cargaK_eval` (proof elided · prova elidida)

```lean
private theorem montaLado_cargaK_eval (k : ℕ) (rest : List UnaryFrameSym)
    (saida : List Simbolo) (trabalho : List UnaryFrameSym) (c₂ c₃ : List Unit)
    (buffer₁ buffer₂ : Option UnaryFrameSym) :
    montaLadoPomboTick^[2 * k + 1]
      (some (montaLadoPomboCfg .cargaK
        (List.replicate k UnaryFrameSym.tick ++ .separator :: rest) saida trabalho [] [] c₂ c₃
        buffer₁ buffer₂)) =
      some (montaLadoPomboCfg .cargaP rest saida
        (List.replicate k UnaryFrameSym.tick ++ trabalho) [] [] c₂ c₃ (some .separator) buffer₂) := …
```

**theorem** `TGLExt.PomboBinarioNaFita.montaLado_cargaP_eval` (proof elided · prova elidida)

```lean
private theorem montaLado_cargaP_eval (p : ℕ) (rest : List UnaryFrameSym)
    (saida : List Simbolo) (trabalho : List UnaryFrameSym) (c₁ c₂ c₃ : List Unit)
    (buffer₁ buffer₂ : Option UnaryFrameSym) :
    montaLadoPomboTick^[2 * p + 1]
      (some (montaLadoPomboCfg .cargaP
        (List.replicate p UnaryFrameSym.tick ++ .separator :: rest) saida trabalho [] c₁ c₂ c₃
        buffer₁ buffer₂)) =
      some (montaLadoPomboCfg .descartaQ rest saida trabalho []
        c₁ (List.replicate p () ++ c₂) c₃ (some .separator) buffer₂) := …
```

**theorem** `TGLExt.PomboBinarioNaFita.montaLado_descartaQ_eval` (proof elided · prova elidida)

```lean
private theorem montaLado_descartaQ_eval (q : ℕ) (rest : List UnaryFrameSym)
    (saida : List Simbolo) (trabalho : List UnaryFrameSym) (c₁ c₂ c₃ : List Unit)
    (buffer₁ buffer₂ : Option UnaryFrameSym) :
    montaLadoPomboTick^[q + 1]
      (some (montaLadoPomboCfg .descartaQ
        (List.replicate q UnaryFrameSym.tick ++ .separator :: rest) saida trabalho [] c₁ c₂ c₃
        buffer₁ buffer₂)) =
      some (montaLadoPomboCfg .externo rest saida trabalho [] c₁ c₂ c₃
        (some .separator) buffer₂) := …
```

**theorem** `TGLExt.PomboBinarioNaFita.montaLado_restauraK_eval` (proof elided · prova elidida)

```lean
private theorem montaLado_restauraK_eval (k : ℕ) (entrada : List UnaryFrameSym)
    (saida : List Simbolo) (trabalho₂ : List UnaryFrameSym)
    (c₁ c₂ c₃ : List Unit) (buffer₁ buffer₂ : Option UnaryFrameSym) (teste : Bool) :
    montaLadoPomboTick^[2 * k + 1]
      (some (montaLadoPomboCfg .restauraK entrada saida
        (List.replicate k UnaryFrameSym.tick) trabalho₂ c₁ c₂ c₃ buffer₁ buffer₂ teste)) =
      some (montaLadoPomboCfg .interno entrada saida [] trabalho₂
        (List.replicate k () ++ c₁) c₂ c₃ none buffer₂ teste) := …
```

**theorem** `TGLExt.PomboBinarioNaFita.montaLado_interno_eval` (proof elided · prova elidida)

```lean
private theorem montaLado_interno_eval (k : ℕ) (entrada : List UnaryFrameSym)
    (saida : List Simbolo) (trabalho₂ : List UnaryFrameSym) (c₂ base : List Unit)
    (buffer₁ buffer₂ : Option UnaryFrameSym) (teste : Bool) :
    montaLadoPomboTick^[3 * k + 1]
      (some (montaLadoPomboCfg .interno entrada saida [] trabalho₂
        (List.replicate k ()) c₂ base buffer₁ buffer₂ teste)) =
      some (montaLadoPomboCfg .normaliza entrada saida []
        (List.replicate k UnaryFrameSym.tick ++ trabalho₂) [] c₂ (List.replicate k () ++ base)
        buffer₁ buffer₂) := …
```

**theorem** `TGLExt.PomboBinarioNaFita.montaLado_normaliza_eval` (proof elided · prova elidida)

```lean
private theorem montaLado_normaliza_eval (k : ℕ) (entrada : List UnaryFrameSym)
    (saida : List Simbolo) (trabalho₁ : List UnaryFrameSym)
    (c₁ c₂ c₃ : List Unit) (buffer₁ buffer₂ : Option UnaryFrameSym) :
    montaLadoPomboTick^[k + 1]
      (some (montaLadoPomboCfg .normaliza entrada saida trabalho₁
        (List.replicate k UnaryFrameSym.tick) c₁ c₂ c₃ buffer₁ buffer₂)) =
      some (montaLadoPomboCfg .externo entrada saida
        (List.replicate k UnaryFrameSym.tick ++ trabalho₁) [] c₁ c₂ c₃ buffer₁ none) := …
```

**theorem** `TGLExt.PomboBinarioNaFita.montaLado_finalK_eval` (proof elided · prova elidida)

```lean
private theorem montaLado_finalK_eval (k : ℕ) (entrada : List UnaryFrameSym)
    (saida : List Simbolo) (trabalho₂ : List UnaryFrameSym)
    (c₁ c₂ c₃ : List Unit) (buffer₁ buffer₂ : Option UnaryFrameSym) :
    montaLadoPomboTick^[2 * k + 1]
      (some (montaLadoPomboCfg .finalK entrada saida
        (List.replicate k UnaryFrameSym.tick) trabalho₂ c₁ c₂ c₃ buffer₁ buffer₂)) =
      some (montaLadoPomboCfg .rodada entrada saida [] trabalho₂
        (List.replicate k () ++ c₁) c₂ c₃ none buffer₂) := …
```

**def** `TGLExt.PomboBinarioNaFita.produtoMontaLadoSteps`

> Número de passos de `montaLadoPomboProgram` de `.externo` ao fim da fase de produto, o iterado de
> `montaLado_produto_eval`: `2k + 2` para `p = 0` e `6k + 4` a mais por unidade de `p`.

```lean
def produtoMontaLadoSteps : ℕ → ℕ → ℕ
  | 0, k => 2 * k + 2
  | p + 1, k => 6 * k + 4 + produtoMontaLadoSteps p k
```

**theorem** `TGLExt.PomboBinarioNaFita.montaLado_produto_eval` (proof elided · prova elidida)

```lean
private theorem montaLado_produto_eval (p k base : ℕ) (entrada : List UnaryFrameSym)
    (saida : List Simbolo) (buffer₁ : Option UnaryFrameSym) :
    montaLadoPomboTick^[produtoMontaLadoSteps p k]
      (some (montaLadoPomboCfg .externo entrada saida
        (List.replicate k UnaryFrameSym.tick) [] [] (List.replicate p ()) (List.replicate base ())
        buffer₁ none)) =
      some (montaLadoPomboCfg .rodada entrada saida [] []
        (List.replicate k ()) [] (List.replicate (base + p * k) ()) none none) := …
```

**def** `TGLExt.PomboBinarioNaFita.codificaCasaPombo`

> Sufixo de casa no mesmo formato da entrada.

```lean
def codificaCasaPombo (bits : List Bool) : List UnaryFrameSym :=
  encodeUnaryFrame (bits.map valorBitClausula)
```

**def** `TGLExt.PomboBinarioNaFita.marcadorCasaPombo`

> Marcador esperado para o bit atual, incluindo o padrão `false` fora da lista.

```lean
def marcadorCasaPombo (bits : List Bool) : Simbolo :=
  if !(bits[0]?.getD false) then .litT else .litF
```

**def** `TGLExt.PomboBinarioNaFita.casaClausulaSteps`

> Leitura, emissão do marcador e limpeza do buffer de uma casa.

```lean
def casaClausulaSteps : List Bool → ℕ
  | [] => 3
  | false :: _ => 3
  | true :: _ => 4
```

**theorem** `TGLExt.PomboBinarioNaFita.montaLado_casa_eval` (proof elided · prova elidida)

```lean
private theorem montaLado_casa_eval (bits : List Bool) (saida : List Simbolo)
    (c₁ : List Unit) (indice : ℕ) (buffer₁ buffer₂ : Option UnaryFrameSym) (teste : Bool) :
    montaLadoPomboTick^[casaClausulaSteps bits]
      (some (montaLadoPomboCfg .casa (codificaCasaPombo bits) saida [] []
        c₁ [] (List.replicate indice ()) buffer₁ buffer₂ teste)) =
      some (montaLadoPomboCfg .ticks (codificaCasaPombo (bits.drop 1))
        (marcadorCasaPombo bits :: saida) [] [] c₁ [] (List.replicate indice ())
        none buffer₂ teste) := …
```

**theorem** `TGLExt.PomboBinarioNaFita.montaLado_ticks_eval` (proof elided · prova elidida)

```lean
private theorem montaLado_ticks_eval (n : ℕ) (entrada : List UnaryFrameSym)
    (saida : List Simbolo) (c₁ c₂ : List Unit)
    (buffer₁ buffer₂ : Option UnaryFrameSym) (teste : Bool) :
    montaLadoPomboTick^[3 * n + 1]
      (some (montaLadoPomboCfg .ticks entrada saida [] [] c₁ c₂
        (List.replicate n ()) buffer₁ buffer₂ teste)) =
      some (montaLadoPomboCfg .restauraIndice entrada
        (List.replicate n .tick ++ saida) [] [] c₁ (List.replicate n () ++ c₂) []
        buffer₁ buffer₂ false) := …
```

**theorem** `TGLExt.PomboBinarioNaFita.montaLado_restauraIndice_eval` (proof elided · prova elidida)

```lean
private theorem montaLado_restauraIndice_eval (n : ℕ) (entrada : List UnaryFrameSym)
    (saida : List Simbolo) (c₁ c₃ : List Unit)
    (buffer₁ buffer₂ : Option UnaryFrameSym) (teste : Bool) :
    montaLadoPomboTick^[2 * n + 2]
      (some (montaLadoPomboCfg .restauraIndice entrada saida [] [] c₁
        (List.replicate n ()) c₃ buffer₁ buffer₂ teste)) =
      some (montaLadoPomboCfg .rodada entrada saida [] [] c₁ []
        (List.replicate (n + 1) () ++ c₃) buffer₁ buffer₂ false) := …
```

**def** `TGLExt.PomboBinarioNaFita.emissaoMontaLadoSteps`

> Custo da emissão de todos os literais restantes, incluindo o teste final
> que leva à limpeza da entrada.

```lean
def emissaoMontaLadoSteps (indice : ℕ) : ℕ → List Bool → ℕ
  | 0, _ => 1
  | restantes + 1, bits =>
      1 + casaClausulaSteps bits + (3 * indice + 1) + (2 * indice + 2) +
        emissaoMontaLadoSteps (indice + 1) restantes (bits.drop 1)
```

**theorem** `TGLExt.PomboBinarioNaFita.montaLado_emissao_eval` (proof elided · prova elidida)

```lean
private theorem montaLado_emissao_eval (restantes : ℕ) (indice : ℕ) (bits : List Bool)
    (saida : List Simbolo) :
    montaLadoPomboTick^[emissaoMontaLadoSteps indice restantes bits]
      (some (montaLadoPomboCfg .rodada (codificaCasaPombo bits) saida [] []
        (List.replicate restantes ()) [] (List.replicate indice ()) none none false)) =
      some (montaLadoPomboCfg .limpaEntrada (codificaCasaPombo (bits.drop restantes))
        ((codificaLadoPomboDesde indice restantes bits).reverse ++ saida) [] [] [] []
        (List.replicate (indice + restantes) ()) none none false) := …
```

**theorem** `TGLExt.PomboBinarioNaFita.montaLado_limpaEntrada_eval` (proof elided · prova elidida)

> Drenagem da casa excedente.

```lean
private theorem montaLado_limpaEntrada_eval (rest : List UnaryFrameSym)
    (saida : List Simbolo) (indice : ℕ) (buffer₁ buffer₂ : Option UnaryFrameSym) :
    montaLadoPomboTick^[rest.length + 1]
      (some (montaLadoPomboCfg .limpaEntrada rest saida [] [] [] []
        (List.replicate indice ()) buffer₁ buffer₂ false)) =
      some (montaLadoPomboCfg .limpaIndice [] saida [] [] [] []
        (List.replicate indice ()) none buffer₂ false) := …
```

**theorem** `TGLExt.PomboBinarioNaFita.montaLado_limpaIndice_eval` (proof elided · prova elidida)

```lean
private theorem montaLado_limpaIndice_eval (n : ℕ) (saida : List Simbolo)
    (buffer₁ buffer₂ : Option UnaryFrameSym) (teste : Bool) :
    montaLadoPomboTick^[n + 1]
      (some (montaLadoPomboCfg .limpaIndice [] saida [] [] [] []
        (List.replicate n ()) buffer₁ buffer₂ teste)) =
      some (montaLadoPomboCfg .fim [] saida [] [] [] [] [] buffer₁ buffer₂ false) := …
```

**def** `TGLExt.PomboBinarioNaFita.limpezaMontaLadoSteps`

> Limpeza completa depois da emissão reversa.

```lean
def limpezaMontaLadoSteps (rest : List UnaryFrameSym) (indice : ℕ) : ℕ :=
  rest.length + 1 + (indice + 1) + 1
```

**def** `TGLExt.PomboBinarioNaFita.montaLadoPomboSteps`

> Relógio exato da máquina direta do lado `p`.

```lean
def montaLadoPomboSteps (e : EntradaClausulaPombo) : ℕ :=
  (2 * e.k + 1) + (2 * e.p + 1) + (e.q + 1) +
    produtoMontaLadoSteps e.p e.k +
    emissaoMontaLadoSteps (e.p * e.k) e.k e.casa +
    limpezaMontaLadoSteps (codificaCasaPombo (e.casa.drop e.k)) (e.p * e.k + e.k)
```

**def** `TGLExt.PomboBinarioNaFita.montaLadoPombo_run`

> Execução completa de `montaLadoPomboProgram`, da configuração inicial com
> `codificaEntradaClausulaPombo e` até `haltCfg` (todas as pilhas, exceto a saída, vazias), em exatamente
> `montaLadoPomboSteps e` passos, com saída `(codificaLadoClausulaPombo e.k e.p e.casa).reverse` [REAL].

```lean
def montaLadoPombo_run (e : EntradaClausulaPombo) :
    EvalsToInTime (step montaLadoPomboProgram)
      (initialCfg montaLadoPomboProgram (codificaEntradaClausulaPombo e))
      (some (haltCfg montaLadoPomboProgram (codificaLadoClausulaPombo e.k e.p e.casa).reverse))
      (montaLadoPomboSteps e) := …
```

**theorem** `TGLExt.PomboBinarioNaFita.produtoMontaLadoSteps_eq` (proof elided · prova elidida)

> Forma fechada do custo do produto.

```lean
theorem produtoMontaLadoSteps_eq (p k : ℕ) :
    produtoMontaLadoSteps p k = p * (6 * k + 4) + (2 * k + 2) := …
```

**theorem** `TGLExt.PomboBinarioNaFita.casaClausulaSteps_le` (proof elided · prova elidida)

> Cada casa custa no máximo quatro passos antes dos ticks do índice.

```lean
theorem casaClausulaSteps_le (bits : List Bool) : casaClausulaSteps bits ≤ 4 := …
```

**theorem** `TGLExt.PomboBinarioNaFita.emissaoMontaLadoSteps_le` (proof elided · prova elidida)

> Cota uniforme da emissão, mesmo quando a casa termina antes dos índices.

```lean
theorem emissaoMontaLadoSteps_le (indice restantes : ℕ) (bits : List Bool) :
    emissaoMontaLadoSteps indice restantes bits ≤
      restantes * (5 * (indice + restantes) + 8) + 1 := …
```

**theorem** `TGLExt.PomboBinarioNaFita.codificaCasaPombo_length_le` (proof elided · prova elidida)

> Cada campo de uma casa tem no máximo dois símbolos.

```lean
theorem codificaCasaPombo_length_le (bits : List Bool) :
    (codificaCasaPombo bits).length ≤ 2 * bits.length := …
```

**theorem** `TGLExt.PomboBinarioNaFita.entradaClausulaPombo_campos_le` (proof elided · prova elidida)

> Os campos explícitos são limitados pelo tamanho total serializado.

```lean
theorem entradaClausulaPombo_campos_le (e : EntradaClausulaPombo) :
    e.k + e.p + e.q + 3 + e.casa.length ≤ (codificaEntradaClausulaPombo e).length := …
```

**theorem** `TGLExt.PomboBinarioNaFita.montaLadoPomboSteps_le` (proof elided · prova elidida)

> `montaLadoPomboSteps e ≤ 64·(|codificaEntradaClausulaPombo e| + 1)³`: cota cúbica no comprimento
> da entrada, somando carga, produto, emissão e limpeza [REAL].

```lean
theorem montaLadoPomboSteps_le (e : EntradaClausulaPombo) :
    montaLadoPomboSteps e ≤ 64 * ((codificaEntradaClausulaPombo e).length + 1) ^ 3 := …
```

**def** `TGLExt.PomboBinarioNaFita.montaLadoPomboReverso_computaEmTempoPolinomial`

> `Turing.TM2ComputableInPolyTime` da máquina compilada de `montaLadoPomboProgram`, com relógio
> `64(X+1)³` e saída `(codificaLadoClausulaPombo e.k e.p e.casa).reverse` [REAL].

```lean
noncomputable def montaLadoPomboReverso_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime codificaEntradaClausulaPombo id
      (fun e : EntradaClausulaPombo => (codificaLadoClausulaPombo e.k e.p e.casa).reverse) := …
```

**def** `TGLExt.PomboBinarioNaFita.montaLadoClausulaPombo_computaEmTempoPolinomial`

> `Turing.TM2ComputableInPolyTime` de `e ↦ codificaLadoClausulaPombo e.k e.p e.casa`: o lado `p` de
> uma cláusula na ordem direta exigida por `List.range`, por composição (`comp_scratch`) do produtor
> reverso com a reversão; a máquina composta é obtida por `Classical.choice` [REAL].

```lean
noncomputable def montaLadoClausulaPombo_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime codificaEntradaClausulaPombo id
      (fun e : EntradaClausulaPombo => codificaLadoClausulaPombo e.k e.p e.casa) := by
  let composed := Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch
    montaLadoPomboReverso_computaEmTempoPolinomial
    (reverse_computableInPolyTime (Γ := Simbolo))
  let M := Classical.choice composed
  refine
    { tm := M.tm
      inputAlphabet := M.inputAlphabet
      outputAlphabet := M.outputAlphabet
      time := M.time
      outputsFun := ?_ }
  intro e
  have h := M.outputsFun e
  simpa [Function.comp_def] using h
```

**def** `TGLExt.PomboBinarioNaFita.entradaClausulaLadoQ`

> A entrada com `p` trocado por `q`: o produtor do lado `p`, aplicado a ela, dá o lado `q`.

```lean
def entradaClausulaLadoQ (e : EntradaClausulaPombo) : EntradaClausulaPombo :=
  { e with p := e.q }
```

**def** `TGLExt.PomboBinarioNaFita.montaLadoClausulaPomboQ_computaEmTempoPolinomial`

> `Turing.TM2ComputableInPolyTime` de `e ↦ codificaLadoClausulaPombo e.k e.q e.casa`, lida na
> codificação da entrada adaptada `entradaClausulaLadoQ e`: a máquina, os alfabetos e o relógio são os
> de `montaLadoClausulaPombo_computaEmTempoPolinomial` [REAL].

```lean
noncomputable def montaLadoClausulaPomboQ_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime
      (fun e : EntradaClausulaPombo => codificaEntradaClausulaPombo (entradaClausulaLadoQ e))
      id (fun e : EntradaClausulaPombo => codificaLadoClausulaPombo e.k e.q e.casa) := by
  let M := montaLadoClausulaPombo_computaEmTempoPolinomial
  refine
    { tm := M.tm
      inputAlphabet := M.inputAlphabet
      outputAlphabet := M.outputAlphabet
      time := M.time
      outputsFun := ?_ }
  intro e
  have h := M.outputsFun (entradaClausulaLadoQ e)
  simpa [entradaClausulaLadoQ] using h
```

**theorem** `TGLExt.PomboBinarioNaFita.codificaLadosClausulaPombo` (proof elided · prova elidida)

> A codificação do lado `p`, seguida da do lado `q` e de `fimC`, é a codificação da cláusula crua
> `clausulaCrua e.k e.p e.q e.casa` [REAL].

```lean
theorem codificaLadosClausulaPombo (e : EntradaClausulaPombo) :
    codificaLadoClausulaPombo e.k e.p e.casa ++
        codificaLadoClausulaPombo e.k e.q e.casa ++ [Simbolo.fimC] =
      codificaClausula (clausulaCrua e.k e.p e.q e.casa) := …
```

**inductive** `TGLExt.PomboBinarioNaFita.PonteClausulaLabel`

> Controle da ponte: o carregador reetiquetado e as fases one-shot de saída.

```lean
inductive PonteClausulaLabel : Type
  | carga (label : UnaryTripleLoaderLabel)
  | emiteK | emiteKTick | emiteKSep | descartaP
  | emiteQ1 | emiteQ1Tick | guardaQ1 | separaQ1
  | restauraQ | incRestauraQ
  | emiteQ2 | emiteQ2Tick | separaQ2
  | copiaCasa | emiteCasa (s : UnaryFrameSym) | fim
  deriving DecidableEq, Fintype
```

**def** `TGLExt.PomboBinarioNaFita.ponteClausulaRelabelOp`

> Reetiquetagem genérica de instruções do carregador.

```lean
def ponteClausulaRelabelOp {Λ : Type} (tag : Λ → PonteClausulaLabel) :
    Op UnaryFrameSym UnaryFrameSym Λ → Op UnaryFrameSym UnaryFrameSym PonteClausulaLabel
  | .pushOutput symbol next => .pushOutput symbol (tag next)
  | .pushWork₁ symbol next => .pushWork₁ symbol (tag next)
  | .pushWork₂ symbol next => .pushWork₂ symbol (tag next)
  | .moveInputWork₁ empty moved => .moveInputWork₁ (tag empty) (fun s => tag (moved s))
  | .moveWork₁Input empty moved => .moveWork₁Input (tag empty) (fun s => tag (moved s))
  | .moveInputWork₂ empty moved => .moveInputWork₂ (tag empty) (fun s => tag (moved s))
  | .moveWork₂Input empty moved => .moveWork₂Input (tag empty) (fun s => tag (moved s))
  | .moveWork₁Work₂ empty moved => .moveWork₁Work₂ (tag empty) (fun s => tag (moved s))
  | .moveWork₂Work₁ empty moved => .moveWork₂Work₁ (tag empty) (fun s => tag (moved s))
  | .copyInputWorks empty copied => .copyInputWorks (tag empty) (fun s => tag (copied s))
  | .popInput empty next => .popInput (tag empty) (fun s => tag (next s))
  | .popWork₁ empty next => .popWork₁ (tag empty) (fun s => tag (next s))
  | .popWork₂ empty next => .popWork₂ (tag empty) (fun s => tag (next s))
  | .inc₁ next => .inc₁ (tag next)
  | .inc₂ next => .inc₂ (tag next)
  | .inc₃ next => .inc₃ (tag next)
  | .dec₁ zero succ => .dec₁ (tag zero) (tag succ)
  | .dec₂ zero succ => .dec₂ (tag zero) (tag succ)
  | .dec₃ zero succ => .dec₃ (tag zero) (tag succ)
  | .jump next => .jump (tag next)
  | .halt => .halt
```

**def** `TGLExt.PomboBinarioNaFita.ponteClausulaProgram`

> Programa one-shot que transforma `[k,p,q] ++ casa` em `[k,q,q] ++ casa`,
> com saída inicialmente reversa.

```lean
def ponteClausulaProgram : Program UnaryFrameSym UnaryFrameSym where …
```

**def** `TGLExt.PomboBinarioNaFita.ponteClausulaCfg`

> Configuração completa da ponte.

```lean
def ponteClausulaCfg (rotulo : PonteClausulaLabel)
    (entrada saida : List UnaryFrameSym) (trabalho₁ trabalho₂ : List UnaryFrameSym)
    (c₁ c₂ c₃ : List Unit) (buffer₁ buffer₂ : Option UnaryFrameSym := none)
    (teste : Bool := false) : BuilderCfg ponteClausulaProgram :=
  { initialCfg ponteClausulaProgram entrada with
    label := some rotulo
    buffer₁ := buffer₁
    buffer₂ := buffer₂
    test := teste
    output := saida
    work₁ := trabalho₁
    work₂ := trabalho₂
    counter₁ := c₁
    counter₂ := c₂
    counter₃ := c₃ }
```

**def** `TGLExt.PomboBinarioNaFita.ponteClausulaMapCfg`

> Reetiquetagem genérica de configuração, com a mesma etiqueta em ambos lados.

```lean
private def ponteClausulaMapCfg {P : Program UnaryFrameSym UnaryFrameSym}
    (tag : P.Label → PonteClausulaLabel) (c : BuilderCfg P) : BuilderCfg ponteClausulaProgram where
  label := c.label.map tag
  buffer₁ := c.buffer₁
  buffer₂ := c.buffer₂
  test := c.test
  input := c.input
  output := c.output
  work₁ := c.work₁
  work₂ := c.work₂
  counter₁ := c.counter₁
  counter₂ := c.counter₂
  counter₃ := c.counter₃
```

**def** `TGLExt.PomboBinarioNaFita.ponteClausulaLiftCfg`

> Reetiquetagem de uma configuração do carregador.

```lean
def ponteClausulaLiftCfg (c : BuilderCfg (unaryTripleLoaderProgramFor UnaryFrameSym)) :
    BuilderCfg ponteClausulaProgram :=
  ponteClausulaMapCfg PonteClausulaLabel.carga c
```

**theorem** `TGLExt.PomboBinarioNaFita.ponteClausula_relabel_stepOp` (proof elided · prova elidida)

```lean
private theorem ponteClausula_relabel_stepOp
    {P : Program UnaryFrameSym UnaryFrameSym} (tag : P.Label → PonteClausulaLabel)
    (op : Op UnaryFrameSym UnaryFrameSym P.Label) (c : BuilderCfg P) :
    stepOp (ponteClausulaRelabelOp tag op) (ponteClausulaMapCfg tag c) =
      ponteClausulaMapCfg tag (stepOp op c) := …
```

**theorem** `TGLExt.PomboBinarioNaFita.ponteClausula_op_carga` (proof elided · prova elidida)

```lean
