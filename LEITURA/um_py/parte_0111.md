<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v420 -->
# `um.py` — edição de leitura, parte 111 de 484 · reading edition, part 111 of 484

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 74.491.824 bytes, sha256 `7ff19b347d9aac2bd0edb51dc1ed797f469e620cc3ffef95fb49a9b7f693eca5` (selo v420)
- esta parte · this part: linhas 129.921 a 130.525 do um.py; bytes [31497362, 32205621) da fonte (o original exato desta faixa: `curl -L -r 31497362-32205620 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: `_ensure_prebuilt_packages` (l. 129.962), `materialize_embedded_kernel` (l. 129.984), `_V417_BASE` (l. 130.013), `_V417_AUDIT_FUNCS` (l. 130.027), `_V417_INHERITED` (l. 130.028), `_V417_SELFTEST_ACCEPTED` (l. 130.029), `_V417_SELFTEST_INHERITANCE` (l. 130.030), `_v417_audit_source_sha256` (l. 130.033), `selftest_inherited_v417` (l. 130.053), `selftest_fail_closed` (l. 130.103), `_LEAN_SENTINELS` (l. 130.137), `_LEAN_THEOREM_FLAGS` (l. 130.168)
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0110.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0112.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0111.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
129921      'TGLExt/Fronteira418/NegativosValida.lean': 'import TGLExt.Fronteira418.NegativosCota\n\n/-!\n# A máquina modular no contrato polinomial, sobre entradas válidas\n-/\nset_option autoImplicit false\nnoncomputable section\n\nnamespace Fronteira418\n\nopen Turing StateTransition\nopen TGLExt TGLExt.APonteAoTM2\n\n/-- Uma base positiva, ou uma corrente vazia quando a base é zero. -/\ndef ValidNegInput := { v : ℕ × List (ℕ × ℕ) // 0 < v.1 ∨ v.2 = [] }\n\n/-- Fita intermediária calculada pelo enumerador e pelo gerador de prefixo. -/\ndef validNegEncoding (v : ValidNegInput) : List NegSym := entradaNeg v.1.1 v.1.2\n\n/-- Saída reversa correspondente à entrada válida. -/\ndef validNegSpec (v : ValidNegInput) : List Simbolo := negativosReversaSpec v.1.1 v.1.2\n\n/-- A configuração inicial explícita usada nas provas é a `initList` do Mathlib. -/\ntheorem neg_initList (input : List NegSym) :\n    Turing.initList finTM2_Negativos input =\n      negCfg .carga none false false input [] [] [] [] [] [] [] [] [] [] := by\n  unfold Turing.initList\n  congr 1\n  funext k\n  cases k <;> rfl\n\n/-- O filtro modular habita o contrato de TM2 polinomial em entradas válidas. -/\nnoncomputable def negativosValid_TM2 :\n    Turing.TM2ComputableInPolyTime validNegEncoding id validNegSpec where\n  tm := finTM2_Negativos\n  inputAlphabet := Equiv.refl NegSym\n  outputAlphabet := Equiv.refl Simbolo\n  time := negativosPoly\n  outputsFun v := by\n    let run := negativos_run v.1.1 v.1.2 v.2\n    have hc := negativosSteps_le_valid v.1.1 v.1.2 v.2\n    change Turing.TM2OutputsInTime finTM2_Negativos ((validNegEncoding v).map id)\n      (some ((validNegSpec v).map id)) (negativosPoly.eval (validNegEncoding v).length)\n    rw [List.map_id, List.map_id]\n    change EvalsToInTime (Turing.TM2.step negM)\n      (Turing.initList finTM2_Negativos (validNegEncoding v))\n      (some (Turing.haltList finTM2_Negativos (validNegSpec v)))\n      (negativosPoly.eval (validNegEncoding v).length)\n    rw [neg_initList]\n    exact { run with steps_le_m := run.steps_le_m.trans hc }\n\nend Fronteira418\n\n',
129922      'TGLExt/Fronteira418/NegativosEntradaPHP.lean': ...,  # [EMBUTIDO] fonte Lean 4 TGLExt/Fronteira418/NegativosEntradaPHP.lean · 5.298 B, sha256 7a9b466e05afefa7 · legível em: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Fronteira418/NegativosEntradaPHP.lean
129923      'TGLExt/Fronteira418/NegativosPHP.lean': ...,  # [EMBUTIDO] fonte Lean 4 TGLExt/Fronteira418/NegativosPHP.lean · 2.782 B, sha256 48063632d7d435da · legível em: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Fronteira418/NegativosPHP.lean
129924      'TGLExt/Fronteira418/NegativosParser.lean': ...,  # [EMBUTIDO] fonte Lean 4 TGLExt/Fronteira418/NegativosParser.lean · 13.652 B, sha256 e51b1116631f753a · legível em: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Fronteira418/NegativosParser.lean
129925      'TGLExt/Fronteira418/NegativosParserPHP.lean': ...,  # [EMBUTIDO] fonte Lean 4 TGLExt/Fronteira418/NegativosParserPHP.lean · 10.696 B, sha256 fd1fca7a589ffe27 · legível em: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Fronteira418/NegativosParserPHP.lean
129926      'TGLExt/Fronteira418/NegativosParserComp.lean': ...,  # [EMBUTIDO] fonte Lean 4 TGLExt/Fronteira418/NegativosParserComp.lean · 7.375 B, sha256 097b3200cdf20af4 · legível em: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Fronteira418/NegativosParserComp.lean
129927      'TGLExt/Fronteira418/PombosFechamento.lean': 'import TGLExt.Fronteira418.NegativosParserComp\n\n/-!\n# Fechamento polinomial da família PHP\n\nO contrato é sobre o subtipo das fórmulas que são literalmente `phpCNF p b`\ncom `b < p`. Nenhuma conclusão sobre fórmulas arbitrárias é extraída daí.\n-/\nset_option autoImplicit false\nnoncomputable section\n\nnamespace Fronteira418\n\nopen Turing StateTransition\nopen TGLExt TGLExt.TraducaoTuring TGLExt.APonteAoTM2\nopen TGLExt.AFronteiraNaLinguaClassica\n\n/-- Uma fórmula crua que pertence literalmente à família PHP. -/\ndef PHPInput := { f : List (List (ℕ × Bool)) //\n  ∃ p b : ℕ, b < p ∧ f = aFormulaNaFita (phpCNF p b) }\n\n/-- Codificação pública da fórmula na fita. -/\ndef phpInputEncoding (v : PHPInput) : List Simbolo := codificaSoFormula v.1\n\n/-- A execução do parser e do poço tem o bit público em toda instância do subtipo. -/\ntheorem pocoViaParser_valid (v : PHPInput) :\n    algoritmoPHPmarcado (parseRawSpec (codificaSoFormula v.1)) = codificaSaida (decideSAT v.1) := by\n  obtain ⟨p, b, hb, he⟩ := v.2\n  rw [he]\n  exact pocoViaParser_php p b hb\n\n/-- Uma única TM2 polinomial decide toda a família PHP no contrato do Mathlib. -/\nnoncomputable def phpDecide_TM2 :\n    Turing.TM2ComputableInPolyTime phpInputEncoding (fun b : Bool => [b])\n      (fun v => decideSAT v.1) where\n  tm := pocoViaParser_TM2.tm\n  inputAlphabet := pocoViaParser_TM2.inputAlphabet\n  outputAlphabet := pocoViaParser_TM2.outputAlphabet\n  time := pocoViaParser_TM2.time\n  outputsFun v := by\n    have h := pocoViaParser_TM2.outputsFun (codificaSoFormula v.1)\n    rw [pocoViaParser_valid v] at h\n    exact h\n\nend Fronteira418\n\n',
129928      'TGLExt/PombosNaFita418/Fechamento.lean': ...,  # [EMBUTIDO] fonte Lean 4 TGLExt/PombosNaFita418/Fechamento.lean · 2.788 B, sha256 14cbe8795e58b0c0 · legível em: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/PombosNaFita418/Fechamento.lean
129929      'TGLExt/PombosNaFita418/AParedeDaFamilia.lean': ...,  # [EMBUTIDO] fonte Lean 4 TGLExt/PombosNaFita418/AParedeDaFamilia.lean · 8.706 B, sha256 1a452087cfd21b13 · legível em: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/PombosNaFita418/AParedeDaFamilia.lean
129930      'TGLExt/PombosNaFita418/ADiagonalDosNegativos.lean': ...,  # [EMBUTIDO] fonte Lean 4 TGLExt/PombosNaFita418/ADiagonalDosNegativos.lean · 3.812 B, sha256 57701f180e6a5d64 · legível em: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/PombosNaFita418/ADiagonalDosNegativos.lean
129931      'TGLExt/Fronteira418/QWEN/PombosFechamento.lean': ...,  # [EMBUTIDO] fonte Lean 4 TGLExt/Fronteira418/QWEN/PombosFechamento.lean · 8.444 B, sha256 7f10c379de486db9 · legível em: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Fronteira418/QWEN/PombosFechamento.lean
129932      'TGLExt/Fronteira418/QWEN/MapaDeBloqueios.lean': ...,  # [EMBUTIDO] fonte Lean 4 TGLExt/Fronteira418/QWEN/MapaDeBloqueios.lean · 6.926 B, sha256 b92f8a771b587b9c · legível em: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Fronteira418/QWEN/MapaDeBloqueios.lean
129933      'TGLExt/Fronteira418/NCompleto.lean': ...,  # [EMBUTIDO] fonte Lean 4 TGLExt/Fronteira418/NCompleto.lean · 10.963 B, sha256 cf01fd054d485804 · legível em: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Fronteira418/NCompleto.lean
129934      'TGLExt/Fronteira418/EquivalenciaDaRodada.lean': 'import TGLExt.Fronteira418.NCompleto\n\nset_option autoImplicit false\n\n/-!\n# A rodada polinomial não é uma hipótese mais fraca que a fronteira\n\nA autorredutibilidade fornece as duas direções. Portanto, instanciar a máquina\nda rodada é exatamente o trabalho que resta para obter `AFronteira`; a montagem\nposterior não elimina essa hipótese.\n-/\n\nnamespace Fronteira418\n\nopen Turing TGLExt.APonteAoTM2 TGLExt.PonteCookLevin\nopen TGLExt.AFronteiraNaLinguaClassica TGLExt.OSentidoConstroiONome\n\n/-- Uma decisão polinomial produz a rodada; uma rodada polinomial produz a fronteira. -/\ntheorem a_fronteira_equivale_a_rodada :\n    AFronteira ↔ Nonempty DecisorCompleto := by\n  constructor\n  · rintro ⟨D⟩\n    exact ⟨maquinaDaRodadaConcreta D⟩\n  · rintro ⟨M⟩\n    letI : Fintype (M.tm.Γ M.tm.k₁) :=\n      Fintype.ofEquiv Simbolo M.outputAlphabet.symm\n    exact a_fronteira_se_a_rodada_for_dada M\n\nend Fronteira418\n\n',
129935      'TGLExt/AAssinaturaEOGrupoDasCunhas.lean': ...,  # [EMBUTIDO] fonte Lean 4 TGLExt/AAssinaturaEOGrupoDasCunhas.lean · 25.722 B, sha256 d088c4421cb74fec · legível em: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/AAssinaturaEOGrupoDasCunhas.lean
129936      'TGLExt/ACinematicaDoAtlasCurvo.lean': ...,  # [EMBUTIDO] fonte Lean 4 TGLExt/ACinematicaDoAtlasCurvo.lean · 22.193 B, sha256 3be89977e34bef97 · legível em: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ACinematicaDoAtlasCurvo.lean
129937      'TGLExt/APedraDaMaquina.lean': ...,  # [EMBUTIDO] fonte Lean 4 TGLExt/APedraDaMaquina.lean · 91.931 B, sha256 80cc983f867a5e23 · legível em: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/APedraDaMaquina.lean
129938      'TGLExt/OCodigoEAMaquinaDeLeitura.lean': ...,  # [EMBUTIDO] fonte Lean 4 TGLExt/OCodigoEAMaquinaDeLeitura.lean · 71.645 B, sha256 662183f1a0c3d855 · legível em: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OCodigoEAMaquinaDeLeitura.lean
129939      'TGLExt/PombosNaFita418/AParedeDaMaquinaDasMortes.lean': ...,  # [EMBUTIDO] fonte Lean 4 TGLExt/PombosNaFita418/AParedeDaMaquinaDasMortes.lean · 26.667 B, sha256 21509acaf1d4fdf5 · legível em: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/PombosNaFita418/AParedeDaMaquinaDasMortes.lean
129940      'TGLExt/Fronteira418/OEspelhoNaFita.lean': ...,  # [EMBUTIDO] fonte Lean 4 TGLExt/Fronteira418/OEspelhoNaFita.lean · 12.461 B, sha256 b517282f209b1e44 · legível em: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Fronteira418/OEspelhoNaFita.lean
129941      'TGLExt/PombosNaFita418/ACasaForaDoBalde.lean': ...,  # [EMBUTIDO] fonte Lean 4 TGLExt/PombosNaFita418/ACasaForaDoBalde.lean · 4.329 B, sha256 0fddd5ca61feda42 · legível em: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/PombosNaFita418/ACasaForaDoBalde.lean
129942      'TGLExt/PombosNaFita418/OsPassosDaMaquinaDasMortes.lean': ...,  # [EMBUTIDO] fonte Lean 4 TGLExt/PombosNaFita418/OsPassosDaMaquinaDasMortes.lean · 21.767 B, sha256 607e8585208edcd2 · legível em: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/PombosNaFita418/OsPassosDaMaquinaDasMortes.lean
129943      'TGLExt/Fronteira418/AsSetasComOsNomes.lean': ...,  # [EMBUTIDO] fonte Lean 4 TGLExt/Fronteira418/AsSetasComOsNomes.lean · 11.100 B, sha256 da78516494c6839d · legível em: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Fronteira418/AsSetasComOsNomes.lean
129944      'TGLExt/Fronteira418/AsTresDobras.lean': ...,  # [EMBUTIDO] fonte Lean 4 TGLExt/Fronteira418/AsTresDobras.lean · 10.024 B, sha256 6c055f2b12418a7b · legível em: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Fronteira418/AsTresDobras.lean
129945      'TGLExt/Fronteira418/OOtimoEOPerfeito.lean': ...,  # [EMBUTIDO] fonte Lean 4 TGLExt/Fronteira418/OOtimoEOPerfeito.lean · 20.748 B, sha256 2ed18c280c50f62c · legível em: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Fronteira418/OOtimoEOPerfeito.lean
129946      'TGLExt/Fronteira418/ChainMortesS.lean': ...,  # [EMBUTIDO] fonte Lean 4 TGLExt/Fronteira418/ChainMortesS.lean · 22.673 B, sha256 b9baac2d5c0f5d32 · legível em: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Fronteira418/ChainMortesS.lean
129947      'TGLExt/Fronteira418/ChainMortesSCanonico.lean': ...,  # [EMBUTIDO] fonte Lean 4 TGLExt/Fronteira418/ChainMortesSCanonico.lean · 14.124 B, sha256 c6bd5e33cb052183 · legível em: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Fronteira418/ChainMortesSCanonico.lean
129948      'TGLExt/Fronteira418/ChainMortesSNaMaquina.lean': ...,  # [EMBUTIDO] fonte Lean 4 TGLExt/Fronteira418/ChainMortesSNaMaquina.lean · 17.955 B, sha256 49972eae54f12d4c · legível em: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Fronteira418/ChainMortesSNaMaquina.lean
129949      'TGLExt/Fronteira418/MortesEmTresLados.lean': 'import TGLExt.AMaquinaDasMortes\n\nset_option autoImplicit false\n\n/-!\n# As mortes não preservam cláusulas de até três lados\n\nUma cota polinomial baseada somente no número de cláusulas de tamanho ≤ 3\nnão pode ser usada para a sombra: a primeira resolução já pode produzir\nquatro lados.\n-/\n\nnamespace Fronteira418.MortesEmTresLados\n\nopen TGLExt.AMaquinaDasMortes\n\n/-- Duas cláusulas de três lados com a primeira letra em faces opostas. -/\ndef inicial : Finset (Finset (Fin 5 × Bool)) :=\n  { {(0, true), (1, true), (2, true)},\n    {(0, false), (3, true), (4, true)} }\n\n/-- A união das duas cláusulas depois da morte da primeira letra. -/\ndef quatro : Finset (Fin 5 × Bool) :=\n  {(1, true), (2, true), (3, true), (4, true)}\n\n/-- A entrada tem somente cláusulas de até três lados. -/\ntheorem inicial_tem_ate_tres : ∀ c ∈ inicial, c.card ≤ 3 := by\n  decide +kernel\n\n/-- A primeira morte produz concretamente uma cláusula de quatro lados. -/\ntheorem a_primeira_morte_produz_quatro_lados :\n    quatro ∈ morteS (0 : Fin 5) inicial ∧ quatro.card = 4 := by\n  decide +kernel\n\n/-- Logo, a sombra depois da morte não está contida nas cláusulas de até três lados. -/\ntheorem a_sombra_nao_permanece_em_tres_lados :\n    ∃ c ∈ morteS (0 : Fin 5) inicial, ¬ c.card ≤ 3 := by\n  exact ⟨quatro, a_primeira_morte_produz_quatro_lados.1, by decide⟩\n\nend Fronteira418.MortesEmTresLados\n\n',
129950      'TGLExt/Fronteira418/AsSetasComOsNomesNaFita.lean': 'import TGLExt.Fronteira418.AsSetasComOsNomes\n\nset_option autoImplicit false\n\n/-!\n# Regressão na fita: a máquina das setas não lê os Nomes\n\nO módulo `AsSetasComOsNomes` prova a falha da função `leSetas`. Aqui a mesma\nfalha é observada na execução concreta de `setTM`, com sua saída e seu relógio.\n-/\n\nnamespace Fronteira418.SetasComNomes\n\nopen TGLExt.APonteAoTM2 TGLExt.AFronteiraNaLinguaClassica\nopen TGLExt.AMaquinaDasSetas TGLExt.ALeituraDasSetas\n\n/-- Na forma satisfazível com os Nomes, `setTM` para e escreve `false` dentro\n do relógio polinomial, enquanto `decideSAT` responde `true`. -/\ntheorem a_parede_dos_nomes_na_fita :\n    Nonempty (Turing.TM2OutputsInTime setTM\n      (codificaSoFormula (formaComNomes 3 duplaSobXZero))\n      (some (codificaSaida false))\n      (relogio.eval (codificaSoFormula (formaComNomes 3 duplaSobXZero)).length)) ∧\n      decideSAT (formaComNomes 3 duplaSobXZero) = true := by\n  have run := setas_saida (formaComNomes 3 duplaSobXZero)\n  rw [as_setas_leem_a_forma_sem_nome] at run\n  exact ⟨run, a_forma_da_dupla_tem_nome⟩\n\nend Fronteira418.SetasComNomes\n\n',
129951      'TGLExt/Fronteira418/OCustoEAOrdemDasMortes.lean': ...,  # [EMBUTIDO] fonte Lean 4 TGLExt/Fronteira418/OCustoEAOrdemDasMortes.lean · 26.000 B, sha256 c2c2ca0fdd74495e · legível em: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Fronteira418/OCustoEAOrdemDasMortes.lean
129952      'TGLExt/Fronteira418/OFluxoEOLindblad.lean': ...,  # [EMBUTIDO] fonte Lean 4 TGLExt/Fronteira418/OFluxoEOLindblad.lean · 6.888 B, sha256 7410067f1037a7db · legível em: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Fronteira418/OFluxoEOLindblad.lean
129953      'TGLExt/AFormulaEAParidadeDoPar.lean': ...,  # [EMBUTIDO] fonte Lean 4 TGLExt/AFormulaEAParidadeDoPar.lean · 10.089 B, sha256 2e153c290ab5d130 · legível em: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/AFormulaEAParidadeDoPar.lean
129954      'TGLExt/ONomeProprioEAPlacaAjustada.lean': ...,  # [EMBUTIDO] fonte Lean 4 TGLExt/ONomeProprioEAPlacaAjustada.lean · 34.135 B, sha256 f888d62a8b260b99 · legível em: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ONomeProprioEAPlacaAjustada.lean
129955      'TGLExt/OLeitorDoNomeProprio.lean': ...,  # [EMBUTIDO] fonte Lean 4 TGLExt/OLeitorDoNomeProprio.lean · 28.230 B, sha256 78348770d00864ab · legível em: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OLeitorDoNomeProprio.lean
129956      'TGLExt/Fronteira418/OOperadorDaFronteira.lean': ...,  # [EMBUTIDO] fonte Lean 4 TGLExt/Fronteira418/OOperadorDaFronteira.lean · 28.324 B, sha256 a9c99593239b0d27 · legível em: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Fronteira418/OOperadorDaFronteira.lean
129957      'TGLExt/Fronteira418/APonteDaLegendreEORelogioDoPiso.lean': ...,  # [EMBUTIDO] fonte Lean 4 TGLExt/Fronteira418/APonteDaLegendreEORelogioDoPiso.lean · 26.727 B, sha256 d8a2e0bab36bff77 · legível em: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Fronteira418/APonteDaLegendreEORelogioDoPiso.lean
129958      'TGLExt/AFronteiraEOCustoExistencialDoFeixe.lean': ...,  # [EMBUTIDO] fonte Lean 4 TGLExt/AFronteiraEOCustoExistencialDoFeixe.lean · 15.105 B, sha256 401a15c77899e3c0 · legível em: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/AFronteiraEOCustoExistencialDoFeixe.lean
129959  }
129960  
129961  
129962  def _ensure_prebuilt_packages():
129963      """Reaproveita .lake/packages (mathlib construida) de um doador via juncao NTFS
129964      (sem admin). Fail-open honesto: sem doador, a primeira build faz o bootstrap."""
129965      lake_dir = os.path.join(FORMAL_DIR, ".lake")
129966      pkgs = os.path.join(lake_dir, "packages")
129967      if os.path.isdir(pkgs):
129968          return "packages_present"
129969      donor = os.environ.get("TGL_KERNEL_PREBUILT") or os.path.normpath(os.path.join(BASE, "..", "tgl_kernel"))
129970      donor_pkgs = os.path.join(donor, ".lake", "packages")
129971      if not os.path.isdir(donor_pkgs):
129972          return "no_donor__first_build_will_bootstrap (lake exe cache get)"
129973      os.makedirs(lake_dir, exist_ok=True)
129974      try:
129975          r = subprocess.run(["cmd", "/c", "mklink", "/J", pkgs, donor_pkgs],
129976                             capture_output=True, text=True, encoding="utf-8", errors="replace")
129977          if r.returncode == 0:
129978              return "junction_to:%s" % donor_pkgs
129979      except OSError:
129980          pass
129981      return "junction_failed__first_build_will_bootstrap"
129982  
129983  
129984  def materialize_embedded_kernel():
129985      """v31 -- escreve o projeto Lean a partir DESTE arquivo (forma = conteudo:
129986      o codigo carrega o proprio kernel). So' reescreve arquivos que diferem."""
129987      written, kept = [], 0
129988      for rel, content in _EMBEDDED_KERNEL_FILES.items():
129989          p = os.path.join(FORMAL_DIR, rel.replace("/", os.sep))
129990          os.makedirs(os.path.dirname(p), exist_ok=True)
129991          old = None
129992          if os.path.exists(p):
129993              try:
129994                  old = open(p, "r", encoding="utf-8", newline="").read()
129995              except OSError:
129996                  old = None
129997          if old != content:
129998              with open(p, "w", encoding="utf-8", newline="") as fh:
129999                  fh.write(content)
130000              written.append(rel)
130001          else:
130002              kept += 1
130003      pk = _ensure_prebuilt_packages()
130004      print("[kernel embutido] materializado em %s: %d escritos, %d inalterados; packages: %s" % (
130005          FORMAL_DIR, len(written), kept, pk))
130006      return {"written": written, "kept": kept, "packages": pk}
130007  
130008  
130009  # The fail-closed selftest has three states in the seal: PASSED (exercised in this run), FAILED, and INHERITED. It is inherited only from the
130010  # sealed complete run of the base version, and only while the audit is the same: the base seal by its sha256, the source of every function
130011  # reachable from the kernel verification, and the materialised files the audit depends on (the file the selftest tampers with, the audit file,
130012  # the build description, the pin of the dependencies and the toolchain). Any condition missing: the selftest runs.
130013  _V417_BASE = {
130014      "audit_source_sha256": "00dcf3a3e3742e3830fc10f0c93aa267271b16da6672f2174f45757110e8203f",
130015      "materialised_sha256": {
130016          "TGL/Audit.lean": "072a68f45189b8a539d2156e15749b53424c603f7ba65a2c60d69d69db17dcec",
130017          "TGL/HalfNat.lean": "cf79d85fdebab68641bec2ccc4592033b2e27327834243ef269b7b6a89e7d22c",
130018          "lake-manifest.json": "31a94eb76a8370ae8d75999ccec510f1ef7b994e369beebee2a3ea0088eee235",
130019          "lakefile.toml": "c3ddeea5ed0f6c4b65a8df0781c8336c1254d577dc3c546b797972259d07b813",
130020          "lean-toolchain": "efac0b94923b2d8b6840cd35be9177ad0fc5ab2332f4f4311c98712cee92fdee"
130021      },
130022      "run_id": "a5b570b44869426e87dc8a4600ee7d66",
130023      "seal_sha256": "ee16f89a8c832b776d30670d09cafc826fc7ebdbb116b2e5a29d7003b391dece",
130024      "um_py_sha256": "fd574ddcecdeee8386a802253235893d547bf39432a84b4d8ee9b3b25e503ab4",
130025      "version": "v419"
130026  }
130027  _V417_AUDIT_FUNCS = ('verify_tgl_kernel_formalization', '_find_lake', '_lean_source_forbidden_tokens', '_v392_axiom_coverage', '_v414_embedded_on_disk', '_v414_lean_library_ready', '_v415_build_second_pass', '_v416_base_included', 'finalize_v350_modular_frontier', 'parse_lean_axioms_v394', 'parse_lean_provenance_v394', 'run_process_checked', 'sha256_directory', '_lean_strip_comments_and_strings', '_v415_failed_targets', 'verify_v350_modular_provenance', 'sha_file')
130028  _V417_INHERITED = "FAIL_CLOSED_SELFTEST_INHERITED_FROM_SEALED_V419"
130029  _V417_SELFTEST_ACCEPTED = ("FAIL_CLOSED_SELFTEST_PASSED", _V417_INHERITED)
130030  _V417_SELFTEST_INHERITANCE = {"state": "NOT_ASKED"}
130031  
130032  
130033  def _v417_audit_source_sha256(text=None):
130034      import inspect as _insp
130035      if text is None:
130036          with open(os.path.abspath(__file__), "rb") as fh:
130037              text = fh.read().decode("utf-8")
130038      lines = text.replace("\r\n", "\n").splitlines(keepends=True)
130039      where = {}
130040      for i, ln in enumerate(lines):
130041          if ln.startswith("def "):
130042              name = ln[4:].split("(", 1)[0]
130043              where.setdefault(name, []).append(i)
130044      hh = hashlib.sha256()
130045      for name in _V417_AUDIT_FUNCS:
130046          at = where.get(name) or []
130047          if len(at) != 1:
130048              raise ValueError("DEF_NOT_UNIQUE:" + name)
130049          hh.update(name.encode("utf-8") + b"\x00" + "".join(_insp.getblock(lines[at[0]:])).encode("utf-8") + b"\x00")
130050      return hh.hexdigest()
130051  
130052  
130053  def selftest_inherited_v417():
130054      """The inherited verdict, or None (then the selftest runs). Asked only by TGL_SELFTEST_INHERIT=1."""
130055      global _V417_SELFTEST_INHERITANCE
130056      if os.environ.get("TGL_SELFTEST_INHERIT") != "1":
130057          return None
130058      why = []
130059      try:
130060          with open(os.environ.get("TGL_BASE_SEAL") or "", "rb") as fh:
130061              raw = fh.read()
130062          if hashlib.sha256(raw).hexdigest() != _V417_BASE["seal_sha256"]:
130063              why.append("BASE_SEAL_IS_NOT_THE_PINNED_ONE")
130064          else:
130065              base = json.loads(raw)
130066              rc = base.get("rite_checkpoints") or {}
130067              if base.get("um_version") != _V417_BASE["version"]:
130068                  why.append("BASE_SEAL_IS_OF_ANOTHER_VERSION")
130069              if (base.get("sha256") or {}).get("um.py") != _V417_BASE["um_py_sha256"]:
130070                  why.append("BASE_SEAL_PINS_ANOTHER_PROGRAM")
130071              if base.get("fail_closed_selftest") != "FAIL_CLOSED_SELFTEST_PASSED":
130072                  why.append("BASE_SELFTEST_NOT_PASSED")
130073              if not (rc.get("switch_on") is False and rc.get("reused") == 0):
130074                  why.append("BASE_RUN_NOT_COMPLETE")
130075      except Exception as e:   # noqa: BLE001
130076          why.append("BASE_SEAL_UNREADABLE:%s" % type(e).__name__)
130077      try:
130078          if _v417_audit_source_sha256() != _V417_BASE["audit_source_sha256"]:
130079              why.append("AUDIT_SOURCE_IS_NOT_THE_BASES")
130080      except Exception as e:   # noqa: BLE001
130081          why.append("AUDIT_SOURCE_UNREADABLE:%s" % type(e).__name__)
130082      for rel, pin in sorted(_V417_BASE["materialised_sha256"].items()):
130083          try:
130084              with open(os.path.join(FORMAL_DIR, *rel.split("/")), "rb") as fh:
130085                  if hashlib.sha256(fh.read()).hexdigest() != pin:
130086                      why.append("MATERIALISED_FILE_IS_NOT_THE_BASES:" + rel)
130087          except Exception as e:   # noqa: BLE001
130088              why.append("MATERIALISED_FILE_UNREADABLE:%s:%s" % (rel, type(e).__name__))
130089      if why:
130090          _V417_SELFTEST_INHERITANCE = {"state": "REFUSED", "reasons": why}
130091          print("\n[v417 autoteste] heranca RECUSADA (%s): o autoteste roda nesta rodada" % " . ".join(why))
130092          return None
130093      _V417_SELFTEST_INHERITANCE = {"state": "INHERITED", "base_version": _V417_BASE["version"], "base_seal_sha256": _V417_BASE["seal_sha256"],
130094                                    "base_um_py_sha256": _V417_BASE["um_py_sha256"], "base_run_id": _V417_BASE["run_id"],
130095                                    "audit_source_sha256": _V417_BASE["audit_source_sha256"], "audit_functions": len(_V417_AUDIT_FUNCS),
130096                                    "reading": "the fail-closed selftest was exercised in the sealed complete run of the base version, with the same audit; "
130097                                               "it was not exercised again in this run"}
130098      print("\n[v417 autoteste] HERDADO da rodada selada da %s (selo %s; a auditoria e' a mesma, %d funcoes, sha256 %s): nao foi re-exercitado nesta rodada"
130099            % (_V417_BASE["version"], _V417_BASE["seal_sha256"][:16], len(_V417_AUDIT_FUNCS), _V417_BASE["audit_source_sha256"][:16]))
130100      return _V417_INHERITED
130101  
130102  
130103  def selftest_fail_closed():
130104      """v31 -- o teste do sorry EMBUTIDO (absorve o antigo run_v22.ps1): injeta sorry
130105      no HalfNat MATERIALIZADO, exige REPROVACAO do kernel, restaura DA FONTE EMBUTIDA
130106      e exige o verde de volta. TGL_SKIP_SELFTEST=1 pula (ex.: maquinas lentas)."""
130107      if os.environ.get("TGL_SKIP_SELFTEST") == "1":
130108          print("\n[v31 autoteste] PULADO por TGL_SKIP_SELFTEST=1 (o fail-closed nao foi re-exercitado nesta rodada)")
130109          return None
130110      _inh417 = selftest_inherited_v417()
130111      if _inh417 is not None:
130112          return _inh417
130113      print("\n" + "=" * 64)
130114      print("  AUTOTESTE DO FAIL-CLOSED [v31 -- embutido; a auditoria da auditoria]")
130115      p = os.path.join(FORMAL_DIR, "TGL", "HalfNat.lean")
130116      src = open(p, "r", encoding="utf-8", newline="").read()
130117      with open(p, "w", encoding="utf-8", newline="") as fh:
130118          fh.write(src.replace("  linarith", "  sorry", 1))
130119      global _CAPTURE_STAGE
130120      _CAPTURE_STAGE = "_selftest_tampered"
130121      res = verify_tgl_kernel_formalization()
130122      ok_fail = bool(res.get("verdict") == "TGL_KERNEL_FORMALIZATION_FAILED"
130123                     and res.get("sorryAx_absent") is False)
130124      print("  com sorry injetado : verdict=%s ; sorryAx_absent=%s  [esperado: FAILED / False]" % (
130125          res.get("verdict"), res.get("sorryAx_absent")))
130126      with open(p, "w", encoding="utf-8", newline="") as fh:
130127          fh.write(_EMBEDDED_KERNEL_FILES["TGL/HalfNat.lean"])  # restaura da FONTE (este arquivo)
130128      _CAPTURE_STAGE = "_selftest_restored"
130129      res2 = verify_tgl_kernel_formalization()
130130      _CAPTURE_STAGE = ""
130131      ok_green = bool(res2.get("all_verified") is True)
130132      print("  restaurado da fonte: verdict=%s ; all_verified=%s" % (res2.get("verdict"), ok_green))
130133      verdict = "FAIL_CLOSED_SELFTEST_PASSED" if (ok_fail and ok_green) else "FAIL_CLOSED_SELFTEST_FAILED"
130134      print("  >>> %s <<<" % verdict)
130135      return verdict
130136  
130137  _LEAN_SENTINELS = ["TGL_KERNEL_BUILD_OK",
130138                     "FINITE_THREE_LOCKS_KERNEL_PROVED",
130139                     "CONTINUOUS_CORNER_IMPLICATION_KERNEL_PROVED",
130140                     # v135: a rede das cunhas habitou o tipo; a abertura honesta
130141                     # (U trivial; espectro de energia) fica NOMEADA na sentinela
130142                     "SPECIFIC_AQFT_WITNESS_CONSTRUCTED_BY_WEDGE_NET",
130143                     "WEDGE_NET_TRANSLATIONS_ACT_TRIVIALLY_OPENNESS_NAMED",
130144                     # v24: obrigacoes modulares = DADOS; termo final ausente
130145                     "MODULAR_OBLIGATIONS_ARE_DATA_NOT_PROP_LABELS",
130146                     # v132: a CUNHAGEM — a testemunha dinamica construida;
130147                     # a estatica segue impossivel POR TEOREMA (v61)
130148                     "CANONICAL_BOUNDARY_TRANSPORT_WITNESS_COINED_BY_CONSTRUCTION",
130149                     "FULL_STATIC_WITNESS_REMAINS_IMPOSSIBLE_BY_THEOREM_V61",
130150                     # v25: o habitante e' o Verbo
130151                     "THE_CANONICAL_INHABITANT_IS_THE_VERB",
130152                     # v26: Q1 = transporte; o defeito mede a resistencia
130153                     "TRANSPORT_DEFECT_MEASURES_RESISTANCE",
130154                     # v27: o indice do Nome e' lido no espelho de Jones
130155                     "THE_NAME_INDEX_IS_READ_IN_THE_JONES_MIRROR",
130156                     # v28: o primeiro habitante (torre de Jones da Meia-Nat)
130157                     "HALF_NAT_IS_THE_ONLY_FINITE_MARKOV_MIRROR",
130158                     # v29: a sombra finita do graviton (Bell; CCI=1/2; produto=0)
130159                     "GRAVITON_BELL_SHADOW_CCI_HALF",
130160                     # v30: o Nome e' a relacao (correcao do especialista; TL3 fiel)
130161                     "THE_NAME_IS_THE_RELATION_NOT_THE_ISOLATED_MATRIX",
130162                     # v32: fechamento por separacao de tipos (suporte != espelho)
130163                     "CORE_SUPPORT_IS_NOT_THE_NAME_MIRROR",
130164                     # v33: a colheita dos externos (escada TGLExt; Tomita finito completo)
130165                     "FINITE_TOMITA_TAKESAKI_LADDER_KERNEL_PROVED"]
130166  
130167  # teorema Lean -> flag do JSON (a presenca da linha `#print axioms` limpa e' a prova)
130168  _LEAN_THEOREM_FLAGS = {
130169      "half_nat_kernel_proved": "TGL.HalfNat.halfNat_of_selfConjugate",
130170      "area_scale_kernel_proved": "TGL.AreaScale.newtonPlanck_equivalence",
130171      "finite_three_locks_kernel_proved": "TGL.FiniteThreeLocks.ker_H3L_eq_threeLocks",
130172      "finite_corner_projection_kernel_proved": "TGL.FiniteThreeLocks.PF_isProjection",
130173      "finite_corner_trace_kernel_proved": "TGL.FiniteThreeLocks.normalizedCornerTrace_PF",
130174      "continuous_corner_implication_kernel_proved": "TGL.SpecificAQFT.continuousCorner_of_witness",
130175      # v23 (rigidificacao): informativos, NAO gateiam o veredito v22
130176      "wedge_geometry_kernel_proved": "TGL.SpecificAQFT.wedges_spacelike",
130177      "wedge_locality_kernel_proved": "TGL.SpecificAQFT.wedge_locality",
130178      # v24 (realizacao modular por DADOS + Fresnel): informativos
130179      "dual_invariant_PF_no_go_kernel_proved": "TGL.ModularRealization.dualInvariant_PF_no_go",
130180      "full_witness_infinite_dim_kernel_proved": "TGL.ModularRealization.fullWitness_not_finiteDimensional",
130181      "full_witness_PF_finite_kernel_proved": "TGL.ModularRealization.fullWitness_PF_nonzero_finite",
130182      "fresnel_half_weight_kernel_proved": "TGL.HalfNatFresnel.fresnel_selfConjugate_half",
130183      "modular_half_nat_calibration_kernel_proved": "TGL.HalfNatFresnel.modular_action_halfNat",
130184      # v25 (o Verbo habitante): informativos
130185      "verb_fixed_point_kernel_proved": "TGL.VerbInhabitant.exp_fixed_of_annihilates",
130186      "canonical_verb_term_kernel_proved": "TGL.VerbInhabitant.canonicalVerb_exists",
130187      "dual_calibration_kernel_proved": "TGL.VerbInhabitant.dual_calibration_exists",
130188      # v26 (o transporte do seletor): informativos
130189      "transport_descent_kernel_proved": "TGL.TransportData.descent_iff_defect_zero",
130190      "jones_defect_kernel_proved": "TGL.TransportData.transport_defect_of_jones",
130191      "selector_upstairs_kernel_proved": "TGL.TransportData.jones_selector_not_descended",
130192      # v27 (o indice do Nome): informativos
130193      "parity_average_kernel_proved": "TGL.NameIndex.ParityData.average_bimodular",
130194      "name_index_theorem_kernel_proved": "TGL.NameIndex.name_index_eq_csc_sq",
130195      "name_index_conclusion_kernel_proved": "TGL.NameIndex.name_index_mul_sin_sq",
130196      "tl_chain_kernel_proved": "TGL.NameIndex.amplitude_weight_index_chain",
130197      # v28 (o primeiro habitante): informativos
130198      "half_nat_tower_term_kernel_constructed": "TGL.HalfNatJonesTower.halfNatJonesTower_exists",
130199      "half_nat_mirror_upstairs_kernel_proved": "TGL.HalfNatJonesTower.halfNat_mirror_not_descended",
130200      "finite_markov_forces_half_kernel_proved": "TGL.HalfNatJonesTower.finite_markov_forces_half",
130201      # v29 (sombra do graviton + split das faces): informativos
130202      "graviton_shadow_term_kernel_constructed": "TGL.GravitonShadow.canonicalGravitonShadow_exists",
130203      "bell_cci_half_kernel_proved": "TGL.GravitonShadow.bell_cci_half",
130204      "product_cci_zero_kernel_proved": "TGL.GravitonShadow.product_cci_zero",
130205      "face_split_kernel_proved": "TGL.TransportData.faces_orthogonal",
130206      # v30 (o Nome e' a relacao): informativos
130207      "name_relation_kernel_proved": "TGL.NameRelation.pqp_eq",
130208      "geometric_vs_trace_kernel_proved": "TGL.NameRelation.geometric_eq_trace_weight_iff",
130209      "tl3_faithful_kernel_proved": "TGL.NameRelation.tl3_linearly_independent",
130210      "tl3_term_kernel_constructed": "TGL.NameRelation.canonicalTLThree_exists",
130211      # v32 (fechamento por separacao de tipos): informativos
130212      "support_maximal_kernel_proved": "TGL.CoreSupport.support_maximal",
130213      "three_locks_constructor_kernel": "TGL.CoreSupport.threeLocksFromSupport",
130214      "realization_constructor_kernel": "TGL.CoreSupport.realizationFromSupport",
130215      "gauge_invariant_kernel_proved": "TGL.CoreSupport.transport_defect_gauge_invariant",
130216      # v33 (a colheita dos externos -- lib TGLExt; TUDO finito-dimensional): informativos
130217      "ext_bicommutant_concrete_kernel_proved": "TGLExt.bicommutant_range_Lmul",
130218      "ext_jmj_commutant_kernel_proved": "TGLExt.Jconj_Lmul_Jconj",
130219      "ext_tomita_equation_kernel_proved": "TGLExt.Sop_tomita",
130220      "ext_polar_decomposition_kernel_proved": "TGLExt.J_deltaHalf",
130221      "ext_delta_positivity_kernel_proved": "TGLExt.frob_delta_nonneg",
130222      "ext_kms_gibbs_kernel_proved": "TGLExt.gibbs_kms",
130223      "ext_modular_flow_group_kernel_proved": "TGLExt.modPow_add",
130224      "ext_modular_flow_unitary_kernel_proved": "TGLExt.modPow_mem_unitary",
130225      "ext_state_invariance_kernel_proved": "TGLExt.gibbs_sigma",
130226      "ext_exp_log_anchor_kernel_proved": "TGLExt.exp_logRho",
130227      "ext_flow_fixes_omega_kernel_proved": "TGLExt.sigma_omega",
130228      "ext_tomiyama_bimodular_kernel_proved": "TGLExt.diagExpect_bimod",
130229      "ext_jones_relation_kernel_proved": "TGLExt.eD_Lmul_eD",
130230      "ext_masa_diagonal_kernel_proved": "TGLExt.commutant_range_diagonal",
130231      # v33.1 (painel adversarial: 'COMPLETO' exige auditar TODOS os teoremas citados)
130232      "ext_omega_cyclic_kernel_proved": "TGLExt.omega_cyclic",
130233      "ext_omega_separating_kernel_proved": "TGLExt.omega_separating",
130234      "ext_tomita_involutive_kernel_proved": "TGLExt.Sop_involutive",
130235      "ext_polar_square_kernel_proved": "TGLExt.deltaHalf_deltaHalf",
130236      "ext_delta_fixes_omega_kernel_proved": "TGLExt.delta_omega",
130237      "ext_flow_automorphism_kernel_proved": "TGLExt.sigma_mul",
130238      "ext_jones_scalar_kernel_proved": "TGLExt.eTr_Lmul_eTr",
130239      # v34 (Degrau 2: o indice de Pimsner-Popa COMPUTADO): informativos
130240      # v339 (ENTREGAS 063..066 (21 modulos) 09/09/2026): os 288 teoremas do Gibbs antes da fonte / limite extensivo / Fisher-Lorentz / Gibbs assinado
130241      "ext_v339_transversegibbs_tanh_smooth_kernel_proved": "ChatgptAudit.TransverseGibbs.tanh_smooth",
130242      "ext_v339_transversegibbs_tanh_derivative_kernel_proved": "ChatgptAudit.TransverseGibbs.tanh_derivative",
130243      "ext_v339_transversegibbs_radius_positive_kernel_proved": "ChatgptAudit.TransverseGibbs.radius_positive",
130244      "ext_v339_transversegibbs_radius_zero_kernel_proved": "ChatgptAudit.TransverseGibbs.radius_zero",
130245      "ext_v339_transversegibbs_radius_smooth_kernel_proved": "ChatgptAudit.TransverseGibbs.radius_smooth",
130246      "ext_v339_transversegibbs_radial_factor_smooth_kernel_proved": "ChatgptAudit.TransverseGibbs.radial_factor_smooth",
130247      "ext_v339_transversegibbs_radius_first_jet_kernel_proved": "ChatgptAudit.TransverseGibbs.radius_first_jet",
130248      "ext_v339_transversegibbs_radial_factor_first_jet_kernel_proved": "ChatgptAudit.TransverseGibbs.radial_factor_first_jet",
130249      "ext_v339_transversegibbs_magnetization_smooth_kernel_proved": "ChatgptAudit.TransverseGibbs.magnetization_smooth",
130250      "ext_v339_transversegibbs_magnetization_zero_kernel_proved": "ChatgptAudit.TransverseGibbs.magnetization_zero",
130251      "ext_v339_transversegibbs_magnetization_first_jet_kernel_proved": "ChatgptAudit.TransverseGibbs.magnetization_first_jet",
130252      "ext_v339_transversegibbs_linear_factor_second_jet_kernel_proved": "ChatgptAudit.TransverseGibbs.linear_factor_second_jet",
130253      "ext_v339_transversegibbs_tanh_second_jet_kernel_proved": "ChatgptAudit.TransverseGibbs.tanh_second_jet",
130254      "ext_v339_transversegibbs_magnetization_second_jet_kernel_proved": "ChatgptAudit.TransverseGibbs.magnetization_second_jet",
130255      "ext_v339_transversegibbs_magnetization_strict_bound_kernel_proved": "ChatgptAudit.TransverseGibbs.magnetization_strict_bound",
130256      "ext_v339_transversegibbs_weights_smooth_kernel_proved": "ChatgptAudit.TransverseGibbs.weights_smooth",
130257      "ext_v339_transversegibbs_weights_normalized_kernel_proved": "ChatgptAudit.TransverseGibbs.weights_normalized",
130258      "ext_v339_transversegibbs_weights_interior_kernel_proved": "ChatgptAudit.TransverseGibbs.weights_interior",
130259      "ext_v339_transversegibbs_weights_zero_kernel_proved": "ChatgptAudit.TransverseGibbs.weights_zero",
130260      "ext_v339_transversegibbs_weights_first_jet_kernel_proved": "ChatgptAudit.TransverseGibbs.weights_first_jet",
130261      "ext_v339_transversegibbs_response_weights_smooth_kernel_proved": "ChatgptAudit.TransverseGibbs.response_weights_smooth",
130262      "ext_v339_transversegibbs_response_first_jet_kernel_proved": "ChatgptAudit.TransverseGibbs.response_first_jet",
130263      "ext_v339_transversegibbs_response_tangent_zero_kernel_proved": "ChatgptAudit.TransverseGibbs.response_tangent_zero",
130264      "ext_v339_transversegibbs_response_fisher_kernel_proved": "ChatgptAudit.TransverseGibbs.response_fisher",
130265      "ext_v339_transversegibbs_response_relative_entropy_limit_kernel_proved": "ChatgptAudit.TransverseGibbs.response_relative_entropy_limit",
130266      "ext_v339_transversegibbs_uniform_modular_increment_zero_kernel_proved": "ChatgptAudit.TransverseGibbs.uniform_modular_increment_zero",
130267      "ext_v339_transversegibbs_entropy_response_identity_kernel_proved": "ChatgptAudit.TransverseGibbs.entropy_response_identity",
130268      "ext_v339_transversegibbs_response_entropy_quadratic_limit_kernel_proved": "ChatgptAudit.TransverseGibbs.response_entropy_quadratic_limit",
130269      "ext_v339_probesource_response_coupling_nonnegative_kernel_proved": "ChatgptAudit.ProbeSource.response_coupling_nonnegative",
130270      "ext_v339_probesource_response_coupling_positive_kernel_proved": "ChatgptAudit.ProbeSource.response_coupling_positive",
130271      "ext_v339_probesource_probe_response_nonpositive_kernel_proved": "ChatgptAudit.ProbeSource.probe_response_nonpositive",
130272      "ext_v339_probesource_probe_tensor_symmetric_kernel_proved": "ChatgptAudit.ProbeSource.probe_tensor_symmetric",
130273      "ext_v339_probesource_probe_tensor_quad_kernel_proved": "ChatgptAudit.ProbeSource.probe_tensor_quad",
130274      "ext_v339_probesource_normalized_probe_response_kernel_proved": "ChatgptAudit.ProbeSource.normalized_probe_response",
130275      "ext_v339_probesource_ten_probes_reconstruct_response_kernel_proved": "ChatgptAudit.ProbeSource.ten_probes_reconstruct_response",
130276      "ext_v339_probesource_trace_reverse_scaled_outer_kernel_proved": "ChatgptAudit.ProbeSource.trace_reverse_scaled_outer",
130277      "ext_v339_probesource_ten_probes_reconstruct_source_kernel_proved": "ChatgptAudit.ProbeSource.ten_probes_reconstruct_source",
130278      "ext_v339_probesource_probe_response_samples_smooth_kernel_proved": "ChatgptAudit.ProbeSource.probe_response_samples_smooth",
130279      "ext_v339_probesource_probe_record_metric_kernel_proved": "ChatgptAudit.ProbeSource.probe_record_metric",
130280      "ext_v339_probesource_probe_record_source_kernel_proved": "ChatgptAudit.ProbeSource.probe_record_source",
130281      "ext_v339_probesource_probe_record_null_response_kernel_proved": "ChatgptAudit.ProbeSource.probe_record_null_response",
130282      "ext_v339_probesource_probe_record_null_nonnegative_kernel_proved": "ChatgptAudit.ProbeSource.probe_record_null_nonnegative",
130283      "ext_v339_probesource_probe_record_conserved_kernel_proved": "ChatgptAudit.ProbeSource.probe_record_conserved",
130284      "ext_v339_finitecommutatorseries_left_multiplier_apply_kernel_proved": "ChatgptAudit.FiniteCommutatorSeries.left_multiplier_apply",
130285      "ext_v339_finitecommutatorseries_right_multiplier_apply_kernel_proved": "ChatgptAudit.FiniteCommutatorSeries.right_multiplier_apply",
130286      "ext_v339_finitecommutatorseries_left_multiplier_power_apply_kernel_proved": "ChatgptAudit.FiniteCommutatorSeries.left_multiplier_power_apply",
130287      "ext_v339_finitecommutatorseries_right_multiplier_power_apply_kernel_proved": "ChatgptAudit.FiniteCommutatorSeries.right_multiplier_power_apply",
130288      "ext_v339_finitecommutatorseries_multipliers_commute_kernel_proved": "ChatgptAudit.FiniteCommutatorSeries.multipliers_commute",
130289      "ext_v339_finitecommutatorseries_exp_left_multiplier_apply_kernel_proved": "ChatgptAudit.FiniteCommutatorSeries.exp_left_multiplier_apply",
130290      "ext_v339_finitecommutatorseries_exp_right_multiplier_apply_kernel_proved": "ChatgptAudit.FiniteCommutatorSeries.exp_right_multiplier_apply",
130291      "ext_v339_finitecommutatorseries_bracket_operator_apply_kernel_proved": "ChatgptAudit.FiniteCommutatorSeries.bracket_operator_apply",
130292      "ext_v339_finitecommutatorseries_scaled_bracket_split_kernel_proved": "ChatgptAudit.FiniteCommutatorSeries.scaled_bracket_split",
130293      "ext_v339_finitecommutatorseries_exp_scaled_bracket_apply_kernel_proved": "ChatgptAudit.FiniteCommutatorSeries.exp_scaled_bracket_apply",
130294      "ext_v339_finitecommutatorseries_cutoff_scaled_bracket_power_kernel_proved": "ChatgptAudit.FiniteCommutatorSeries.cutoff_scaled_bracket_power",
130295      "ext_v339_finitecommutatorseries_cutoff_conjugation_hassum_kernel_proved": "ChatgptAudit.FiniteCommutatorSeries.cutoff_conjugation_hasSum",
130296      "ext_v339_finitecommutatorseries_finite_evolution_hassum_kernel_proved": "ChatgptAudit.FiniteCommutatorSeries.finite_evolution_hasSum",
130297      "ext_v339_finitecommutatorseries_finite_evolution_eq_tsum_kernel_proved": "ChatgptAudit.FiniteCommutatorSeries.finite_evolution_eq_tsum",
130298      "ext_v339_finitecommutatorseries_finite_evolution_series_summable_kernel_proved": "ChatgptAudit.FiniteCommutatorSeries.finite_evolution_series_summable",
130299      "ext_v339_finitecommutatorseries_finite_evolution_isometry_kernel_proved": "ChatgptAudit.FiniteCommutatorSeries.finite_evolution_isometry",
130300      "ext_v339_mixedquadraticgibbs_mixed_radius_positive_kernel_proved": "ChatgptAudit.MixedQuadraticGibbs.mixed_radius_positive",
130301      "ext_v339_mixedquadraticgibbs_mixed_radius_zero_kernel_proved": "ChatgptAudit.MixedQuadraticGibbs.mixed_radius_zero",
130302      "ext_v339_mixedquadraticgibbs_mixed_radius_smooth_kernel_proved": "ChatgptAudit.MixedQuadraticGibbs.mixed_radius_smooth",
130303      "ext_v339_mixedquadraticgibbs_mixed_radius_first_jet_kernel_proved": "ChatgptAudit.MixedQuadraticGibbs.mixed_radius_first_jet",
130304      "ext_v339_mixedquadraticgibbs_mixed_z_smooth_kernel_proved": "ChatgptAudit.MixedQuadraticGibbs.mixed_z_smooth",
130305      "ext_v339_mixedquadraticgibbs_mixed_z_zero_kernel_proved": "ChatgptAudit.MixedQuadraticGibbs.mixed_z_zero",
130306      "ext_v339_mixedquadraticgibbs_mixed_z_first_jet_kernel_proved": "ChatgptAudit.MixedQuadraticGibbs.mixed_z_first_jet",
130307      "ext_v339_mixedquadraticgibbs_mixed_z_strict_bound_kernel_proved": "ChatgptAudit.MixedQuadraticGibbs.mixed_z_strict_bound",
130308      "ext_v339_mixedquadraticgibbs_mixed_weights_smooth_kernel_proved": "ChatgptAudit.MixedQuadraticGibbs.mixed_weights_smooth",
130309      "ext_v339_mixedquadraticgibbs_mixed_weights_normalized_kernel_proved": "ChatgptAudit.MixedQuadraticGibbs.mixed_weights_normalized",
130310      "ext_v339_mixedquadraticgibbs_mixed_weights_interior_kernel_proved": "ChatgptAudit.MixedQuadraticGibbs.mixed_weights_interior",
130311      "ext_v339_mixedquadraticgibbs_mixed_base_interior_kernel_proved": "ChatgptAudit.MixedQuadraticGibbs.mixed_base_interior",
130312      "ext_v339_mixedquadraticgibbs_mixed_weights_zero_kernel_proved": "ChatgptAudit.MixedQuadraticGibbs.mixed_weights_zero",
130313      "ext_v339_mixedquadraticgibbs_mixed_weights_first_jet_kernel_proved": "ChatgptAudit.MixedQuadraticGibbs.mixed_weights_first_jet",
130314      "ext_v339_mixedquadraticgibbs_mixed_base_exp_formula_kernel_proved": "ChatgptAudit.MixedQuadraticGibbs.mixed_base_exp_formula",
130315      "ext_v339_mixedquadraticgibbs_mixed_base_log_ratio_kernel_proved": "ChatgptAudit.MixedQuadraticGibbs.mixed_base_log_ratio",
130316      "ext_v339_mixedquadraticgibbs_mixed_entropy_binary_kernel_proved": "ChatgptAudit.MixedQuadraticGibbs.mixed_entropy_binary",
130317      "ext_v339_mixedquadraticgibbs_mixed_entropy_first_jet_kernel_proved": "ChatgptAudit.MixedQuadraticGibbs.mixed_entropy_first_jet",
130318      "ext_v339_mixedquadraticgibbs_derivative_quadratic_clock_limit_kernel_proved": "ChatgptAudit.MixedQuadraticGibbs.derivative_quadratic_clock_limit",
130319      "ext_v339_mixedquadraticgibbs_quadratic_weights_smooth_kernel_proved": "ChatgptAudit.MixedQuadraticGibbs.quadratic_weights_smooth",
130320      "ext_v339_mixedquadraticgibbs_quadratic_weights_first_jet_kernel_proved": "ChatgptAudit.MixedQuadraticGibbs.quadratic_weights_first_jet",
130321      "ext_v339_mixedquadraticgibbs_quadratic_tangent_zero_kernel_proved": "ChatgptAudit.MixedQuadraticGibbs.quadratic_tangent_zero",
130322      "ext_v339_mixedquadraticgibbs_quadratic_fisher_zero_kernel_proved": "ChatgptAudit.MixedQuadraticGibbs.quadratic_fisher_zero",
130323      "ext_v339_mixedquadraticgibbs_quadratic_relative_entropy_limit_kernel_proved": "ChatgptAudit.MixedQuadraticGibbs.quadratic_relative_entropy_limit",
130324      "ext_v339_mixedquadraticgibbs_quadratic_entropy_limit_kernel_proved": "ChatgptAudit.MixedQuadraticGibbs.quadratic_entropy_limit",
130325      "ext_v339_mixedquadraticgibbs_quadratic_modular_increment_limit_kernel_proved": "ChatgptAudit.MixedQuadraticGibbs.quadratic_modular_increment_limit",
130326      "ext_v339_mixedquadraticgibbs_mixed_response_coefficient_negative_kernel_proved": "ChatgptAudit.MixedQuadraticGibbs.mixed_response_coefficient_negative",
130327      "ext_v339_smalltimelocallimit_growth_product_factorial_choose_kernel_proved": "ChatgptAudit.SmallTimeLocalLimit.growth_product_factorial_choose",
130328      "ext_v339_smalltimelocallimit_growth_factorial_quotient_kernel_proved": "ChatgptAudit.SmallTimeLocalLimit.growth_factorial_quotient",
130329      "ext_v339_smalltimelocallimit_commutator_series_term_norm_kernel_proved": "ChatgptAudit.SmallTimeLocalLimit.commutator_series_term_norm",
130330      "ext_v339_smalltimelocallimit_commutator_series_uniform_bound_kernel_proved": "ChatgptAudit.SmallTimeLocalLimit.commutator_series_uniform_bound",
130331      "ext_v339_smalltimelocallimit_local_series_majorant_summable_kernel_proved": "ChatgptAudit.SmallTimeLocalLimit.local_series_majorant_summable",
130332      "ext_v339_smalltimelocallimit_commutator_series_term_stabilizes_kernel_proved": "ChatgptAudit.SmallTimeLocalLimit.commutator_series_term_stabilizes",
130333      "ext_v339_smalltimelocallimit_commutator_series_term_tendsto_kernel_proved": "ChatgptAudit.SmallTimeLocalLimit.commutator_series_term_tendsto",
130334      "ext_v339_smalltimelocallimit_stabilized_series_summable_kernel_proved": "ChatgptAudit.SmallTimeLocalLimit.stabilized_series_summable",
130335      "ext_v339_smalltimelocallimit_finite_evolution_tendsto_local_series_kernel_proved": "ChatgptAudit.SmallTimeLocalLimit.finite_evolution_tendsto_local_series",
130336      "ext_v339_smalltimelocallimit_finite_evolution_cauchy_local_kernel_proved": "ChatgptAudit.SmallTimeLocalLimit.finite_evolution_cauchy_local",
130337      "ext_v339_smalltimelocallimit_local_series_evolution_norm_kernel_proved": "ChatgptAudit.SmallTimeLocalLimit.local_series_evolution_norm",
130338      "ext_v339_smalltimelocallimit_local_series_evolution_independent_prefix_kernel_proved": "ChatgptAudit.SmallTimeLocalLimit.local_series_evolution_independent_prefix",
130339      "ext_v339_mixedgibbsgravity_gibbs_slope_sq_kernel_proved": "ChatgptAudit.MixedGibbsGravity.gibbs_slope_sq",
130340      "ext_v339_mixedgibbsgravity_gibbs_slope_positive_kernel_proved": "ChatgptAudit.MixedGibbsGravity.gibbs_slope_positive",
130341      "ext_v339_mixedgibbsgravity_gibbs_coupling_kernel_proved": "ChatgptAudit.MixedGibbsGravity.gibbs_coupling",
130342      "ext_v339_mixedgibbsgravity_gibbs_response_coefficient_kernel_proved": "ChatgptAudit.MixedGibbsGravity.gibbs_response_coefficient",
130343      "ext_v339_mixedgibbsgravity_gibbs_entropy_response_limit_kernel_proved": "ChatgptAudit.MixedGibbsGravity.gibbs_entropy_response_limit",
130344      "ext_v339_mixedgibbsgravity_gibbs_modular_response_limit_kernel_proved": "ChatgptAudit.MixedGibbsGravity.gibbs_modular_response_limit",
130345      "ext_v339_mixedgibbsgravity_gibbs_entropy_modular_difference_kernel_proved": "ChatgptAudit.MixedGibbsGravity.gibbs_entropy_modular_difference",
130346      "ext_v339_mixedgibbsgravity_gibbs_record_metric_kernel_proved": "ChatgptAudit.MixedGibbsGravity.gibbs_record_metric",
130347      "ext_v339_mixedgibbsgravity_gibbs_record_source_kernel_proved": "ChatgptAudit.MixedGibbsGravity.gibbs_record_source",
130348      "ext_v339_mixedgibbsgravity_gibbs_entropy_null_limit_kernel_proved": "ChatgptAudit.MixedGibbsGravity.gibbs_entropy_null_limit",
130349      "ext_v339_mixedgibbsgravity_gibbs_modular_null_limit_kernel_proved": "ChatgptAudit.MixedGibbsGravity.gibbs_modular_null_limit",
130350      "ext_v339_mixedgibbsgravity_gibbs_area_transfers_to_record_kernel_proved": "ChatgptAudit.MixedGibbsGravity.gibbs_area_transfers_to_record",
130351      "ext_v339_mixedgibbsgravity_gibbs_einstein_from_observed_area_kernel_proved": "ChatgptAudit.MixedGibbsGravity.gibbs_einstein_from_observed_area",
130352      "ext_v339_mixedgibbsgravity_gibbs_selector_recovers_fields_kernel_proved": "ChatgptAudit.MixedGibbsGravity.gibbs_selector_recovers_fields",
130353      "ext_v339_mixedgibbsgravity_gibbs_selector_einstein_from_observed_area_kernel_proved": "ChatgptAudit.MixedGibbsGravity.gibbs_selector_einstein_from_observed_area",
130354      "ext_v339_characterprecision_site_gap_positive_kernel_proved": "ChatgptAudit.CharacterPrecision.site_gap_positive",
130355      "ext_v339_characterprecision_prefix_gap_positive_kernel_proved": "ChatgptAudit.CharacterPrecision.prefix_gap_positive",
130356      "ext_v339_characterprecision_prefix_gap_le_site_gap_kernel_proved": "ChatgptAudit.CharacterPrecision.prefix_gap_le_site_gap",
130357      "ext_v339_characterprecision_binary_code_split_before_kernel_proved": "ChatgptAudit.CharacterPrecision.binary_code_split_before",
130358      "ext_v339_characterprecision_binary_code_prefix_error_kernel_proved": "ChatgptAudit.CharacterPrecision.binary_code_prefix_error",
130359      "ext_v339_characterprecision_reading_difference_eq_code_difference_kernel_proved": "ChatgptAudit.CharacterPrecision.reading_difference_eq_code_difference",
130360      "ext_v339_characterprecision_contrast_tail_explicit_bound_kernel_proved": "ChatgptAudit.CharacterPrecision.contrast_tail_explicit_bound",
130361      "ext_v339_characterprecision_geometric_reading_prefix_error_bound_kernel_proved": "ChatgptAudit.CharacterPrecision.geometric_reading_prefix_error_bound",
130362      "ext_v339_characterprecision_oriented_first_difference_gap_kernel_proved": "ChatgptAudit.CharacterPrecision.oriented_first_difference_gap",
130363      "ext_v339_characterprecision_first_difference_reading_gap_kernel_proved": "ChatgptAudit.CharacterPrecision.first_difference_reading_gap",
130364      "ext_v339_characterprecision_near_readings_have_same_prefix_kernel_proved": "ChatgptAudit.CharacterPrecision.near_readings_have_same_prefix",
130365      "ext_v339_characterprecision_noisy_candidates_have_same_prefix_kernel_proved": "ChatgptAudit.CharacterPrecision.noisy_candidates_have_same_prefix",
130366      "ext_v339_characterprecision_record_character_prefix_error_bound_kernel_proved": "ChatgptAudit.CharacterPrecision.record_character_prefix_error_bound",
130367      "ext_v339_characterprecision_near_record_characters_have_same_prefix_kernel_proved": "ChatgptAudit.CharacterPrecision.near_record_characters_have_same_prefix",
130368      "ext_v339_characterprecision_near_record_characters_same_rational_cut_kernel_proved": "ChatgptAudit.CharacterPrecision.near_record_characters_same_rational_cut",
130369      "ext_v339_responseerror_three_term_error_kernel_proved": "ChatgptAudit.ResponseError.three_term_error",
130370      "ext_v339_responseerror_decoded_response_error_kernel_proved": "ChatgptAudit.ResponseError.decoded_response_error",
130371      "ext_v339_responseerror_normalized_samples_error_kernel_proved": "ChatgptAudit.ResponseError.normalized_samples_error",
130372      "ext_v339_responseerror_trace_product_error_kernel_proved": "ChatgptAudit.ResponseError.trace_product_error",
130373      "ext_v339_responseerror_trace_reverse_error_kernel_proved": "ChatgptAudit.ResponseError.trace_reverse_error",
130374      "ext_v339_responseerror_decoded_source_error_kernel_proved": "ChatgptAudit.ResponseError.decoded_source_error",
130375      "ext_v339_responseerror_finite_difference_response_error_kernel_proved": "ChatgptAudit.ResponseError.finite_difference_response_error",
130376      "ext_v339_responseerror_measured_samples_error_kernel_proved": "ChatgptAudit.ResponseError.measured_samples_error",
130377      "ext_v339_responseerror_measured_source_error_kernel_proved": "ChatgptAudit.ResponseError.measured_source_error",
130378      "ext_v339_selectedfisher_positive_gram_factor_kernel_proved": "ChatgptAudit.SelectedFisher.positive_gram_factor",
130379      "ext_v339_selectedfisher_unit_vector_frame_kernel_proved": "ChatgptAudit.SelectedFisher.unit_vector_frame",
130380      "ext_v339_selectedfisher_eta_congruence_by_first_row_kernel_proved": "ChatgptAudit.SelectedFisher.eta_congruence_by_first_row",
130381      "ext_v339_selectedfisher_reflected_metric_symmetric_kernel_proved": "ChatgptAudit.SelectedFisher.reflected_metric_symmetric",
130382      "ext_v339_selectedfisher_clock_norm_positive_kernel_proved": "ChatgptAudit.SelectedFisher.clock_norm_positive",
130383      "ext_v339_selectedfisher_reflected_metric_lorentz_kernel_proved": "ChatgptAudit.SelectedFisher.reflected_metric_lorentz",
130384      "ext_v339_selectedfisher_reflected_inverse_right_kernel_proved": "ChatgptAudit.SelectedFisher.reflected_inverse_right",
130385      "ext_v339_selectedfisher_reflected_inverse_eq_kernel_proved": "ChatgptAudit.SelectedFisher.reflected_inverse_eq",
130386      "ext_v339_selectedfisher_reflected_inverse_left_kernel_proved": "ChatgptAudit.SelectedFisher.reflected_inverse_left",
130387      "ext_v339_selectedfisher_smooth_positive_inverse_kernel_proved": "ChatgptAudit.SelectedFisher.smooth_positive_inverse",
130388      "ext_v339_selectedfisher_smooth_clock_square_kernel_proved": "ChatgptAudit.SelectedFisher.smooth_clock_square",
130389      "ext_v339_selectedfisher_reflected_metric_smooth_kernel_proved": "ChatgptAudit.SelectedFisher.reflected_metric_smooth",
130390      "ext_v339_selectedfisher_selected_fisher_positive_kernel_proved": "ChatgptAudit.SelectedFisher.selected_fisher_positive",
130391      "ext_v339_selectedfisher_selected_metric_lorentz_kernel_proved": "ChatgptAudit.SelectedFisher.selected_metric_lorentz",
130392      "ext_v339_selectedfisher_selected_clock_smooth_kernel_proved": "ChatgptAudit.SelectedFisher.selected_clock_smooth",
130393      "ext_v339_selectedfisher_selected_metric_smooth_kernel_proved": "ChatgptAudit.SelectedFisher.selected_metric_smooth",
130394      "ext_v339_selectedfisher_selected_metric_inverse_kernel_proved": "ChatgptAudit.SelectedFisher.selected_metric_inverse",
130395      "ext_v339_selectedfisher_selected_metric_inverse_smooth_kernel_proved": "ChatgptAudit.SelectedFisher.selected_metric_inverse_smooth",
130396      "ext_v339_selectedfisher_selected_record_decodes_derived_metric_kernel_proved": "ChatgptAudit.SelectedFisher.selected_record_decodes_derived_metric",
130397      "ext_v339_selectedfisher_selected_probability_curve_fisher_kernel_proved": "ChatgptAudit.SelectedFisher.selected_probability_curve_fisher",
130398      "ext_v339_selectedfisher_zero_clock_control_kernel_proved": "ChatgptAudit.SelectedFisher.zero_clock_control",
130399      "ext_v339_scalarmattervariation_determinant_row_first_variation_kernel_proved": "ChatgptAudit.ScalarMatterVariation.determinant_row_first_variation",
130400      "ext_v339_scalarmattervariation_determinant_row_replacement_kernel_proved": "ChatgptAudit.ScalarMatterVariation.determinant_row_replacement",
130401      "ext_v339_scalarmattervariation_determinant_first_variation_kernel_proved": "ChatgptAudit.ScalarMatterVariation.determinant_first_variation",
130402      "ext_v339_scalarmattervariation_absolute_determinant_first_variation_kernel_proved": "ChatgptAudit.ScalarMatterVariation.absolute_determinant_first_variation",
130403      "ext_v339_scalarmattervariation_metric_volume_first_variation_kernel_proved": "ChatgptAudit.ScalarMatterVariation.metric_volume_first_variation",
130404      "ext_v339_scalarmattervariation_quadratic_inverse_first_variation_kernel_proved": "ChatgptAudit.ScalarMatterVariation.quadratic_inverse_first_variation",
130405      "ext_v339_scalarmattervariation_scalar_density_raw_first_variation_kernel_proved": "ChatgptAudit.ScalarMatterVariation.scalar_density_raw_first_variation",
130406      "ext_v339_scalarmattervariation_scalar_matter_stress_formula_kernel_proved": "ChatgptAudit.ScalarMatterVariation.scalar_matter_stress_formula",
130407      "ext_v339_scalarmattervariation_quadratic_trace_outer_kernel_proved": "ChatgptAudit.ScalarMatterVariation.quadratic_trace_outer",
130408      "ext_v339_scalarmattervariation_stress_trace_variation_kernel_proved": "ChatgptAudit.ScalarMatterVariation.stress_trace_variation",
130409      "ext_v339_scalarmattervariation_scalar_matter_density_first_variation_kernel_proved": "ChatgptAudit.ScalarMatterVariation.scalar_matter_density_first_variation",
130410      "ext_v339_scalarmattervariation_scalar_matter_density_raised_trace_kernel_proved": "ChatgptAudit.ScalarMatterVariation.scalar_matter_density_raised_trace",
130411      "ext_v339_scalarmattervariation_symmetric_trace_pairing_kernel_proved": "ChatgptAudit.ScalarMatterVariation.symmetric_trace_pairing",
130412      "ext_v339_scalarmattervariation_scalar_matter_density_covariant_variation_kernel_proved": "ChatgptAudit.ScalarMatterVariation.scalar_matter_density_covariant_variation",
130413      "ext_v339_scalarmattervariation_scalar_stress_equals_finite_field_kernel_proved": "ChatgptAudit.ScalarMatterVariation.scalar_stress_equals_finite_field",
130414      "ext_v339_scalarmattervariation_gibbs_scalar_coupling_positive_kernel_proved": "ChatgptAudit.ScalarMatterVariation.gibbs_scalar_coupling_positive",
130415      "ext_v339_scalarmattervariation_gibbs_scalar_matter_density_first_variation_kernel_proved": "ChatgptAudit.ScalarMatterVariation.gibbs_scalar_matter_density_first_variation",
130416      "ext_v339_sigmamatter_finite_closed_stress_divergence_kernel_proved": "ChatgptAudit.SigmaMatter.finite_closed_stress_divergence",
130417      "ext_v339_sigmamatter_finite_stress_conserved_of_aggregate_kernel_proved": "ChatgptAudit.SigmaMatter.finite_stress_conserved_of_aggregate",
130418      "ext_v339_sigmamatter_potential_family_smooth_kernel_proved": "ChatgptAudit.SigmaMatter.potential_family_smooth",
130419      "ext_v339_sigmamatter_potential_family_closed_kernel_proved": "ChatgptAudit.SigmaMatter.potential_family_closed",
130420      "ext_v339_sigmamatter_sphere_constraint_tangent_kernel_proved": "ChatgptAudit.SigmaMatter.sphere_constraint_tangent",
130421      "ext_v339_sigmamatter_sigma_aggregate_cancellation_kernel_proved": "ChatgptAudit.SigmaMatter.sigma_aggregate_cancellation",
130422      "ext_v339_sigmamatter_metric_finite_conserved_of_aggregate_kernel_proved": "ChatgptAudit.SigmaMatter.metric_finite_conserved_of_aggregate",
130423      "ext_v339_sigmamatter_metric_sigma_stress_conserved_kernel_proved": "ChatgptAudit.SigmaMatter.metric_sigma_stress_conserved",
130424      "ext_v339_sigmamatter_sigma_gibbs_metric_kernel_proved": "ChatgptAudit.SigmaMatter.sigma_gibbs_metric",
130425      "ext_v339_sigmamatter_sigma_gibbs_source_kernel_proved": "ChatgptAudit.SigmaMatter.sigma_gibbs_source",
130426      "ext_v339_sigmamatter_sigma_gibbs_conserved_kernel_proved": "ChatgptAudit.SigmaMatter.sigma_gibbs_conserved",
130427      "ext_v339_sigmamatter_sigma_gibbs_einstein_from_area_kernel_proved": "ChatgptAudit.SigmaMatter.sigma_gibbs_einstein_from_area",
130428      "ext_v339_finitecharacterprecision_finite_site_resolution_positive_kernel_proved": "ChatgptAudit.FiniteCharacterPrecision.finite_site_resolution_positive",
130429      "ext_v339_finitecharacterprecision_finite_site_resolution_le_gap_kernel_proved": "ChatgptAudit.FiniteCharacterPrecision.finite_site_resolution_le_gap",
130430      "ext_v339_finitecharacterprecision_finite_prefix_resolution_positive_kernel_proved": "ChatgptAudit.FiniteCharacterPrecision.finite_prefix_resolution_positive",
130431      "ext_v339_finitecharacterprecision_finite_prefix_resolution_le_gap_kernel_proved": "ChatgptAudit.FiniteCharacterPrecision.finite_prefix_resolution_le_gap",
130432      "ext_v339_finitecharacterprecision_finite_threshold_resolves_prefix_kernel_proved": "ChatgptAudit.FiniteCharacterPrecision.finite_threshold_resolves_prefix",
130433      "ext_v339_finitecharacterprecision_finite_threshold_resolves_noisy_candidates_kernel_proved": "ChatgptAudit.FiniteCharacterPrecision.finite_threshold_resolves_noisy_candidates",
130434      "ext_v339_finitecharacterprecision_finite_threshold_resolves_record_prefix_kernel_proved": "ChatgptAudit.FiniteCharacterPrecision.finite_threshold_resolves_record_prefix",
130435      "ext_v339_finitecharacterprecision_finite_threshold_resolves_record_cut_kernel_proved": "ChatgptAudit.FiniteCharacterPrecision.finite_threshold_resolves_record_cut",
130436      "ext_v339_recordmeshprecision_close_character_preserves_probe_interval_kernel_proved": "ChatgptAudit.RecordMeshPrecision.close_character_preserves_probe_interval",
130437      "ext_v339_recordmeshprecision_close_character_controls_probe_value_kernel_proved": "ChatgptAudit.RecordMeshPrecision.close_character_controls_probe_value",
130438      "ext_v339_recordmeshprecision_record_mesh_error_from_samples_kernel_proved": "ChatgptAudit.RecordMeshPrecision.record_mesh_error_from_samples",
130439      "ext_v339_recordmeshprecision_near_characters_control_record_fields_on_mesh_kernel_proved": "ChatgptAudit.RecordMeshPrecision.near_characters_control_record_fields_on_mesh",
130440      "ext_v339_gibbsaccuracy_mixed_entropy_smooth_kernel_proved": "ChatgptAudit.GibbsAccuracy.mixed_entropy_smooth",
130441      "ext_v339_gibbsaccuracy_first_order_taylor_interval_bound_kernel_proved": "ChatgptAudit.GibbsAccuracy.first_order_taylor_interval_bound",
130442      "ext_v339_gibbsaccuracy_mixed_entropy_parameter_remainder_kernel_proved": "ChatgptAudit.GibbsAccuracy.mixed_entropy_parameter_remainder",
130443      "ext_v339_gibbsaccuracy_quadratic_entropy_remainder_kernel_proved": "ChatgptAudit.GibbsAccuracy.quadratic_entropy_remainder",
130444      "ext_v339_gibbsaccuracy_finite_gibbs_entropy_remainder_kernel_proved": "ChatgptAudit.GibbsAccuracy.finite_gibbs_entropy_remainder",
130445      "ext_v339_gibbsaccuracy_ten_probe_gibbs_remainder_kernel_proved": "ChatgptAudit.GibbsAccuracy.ten_probe_gibbs_remainder",
130446      "ext_v339_gibbsaccuracy_gibbs_measured_source_error_kernel_proved": "ChatgptAudit.GibbsAccuracy.gibbs_measured_source_error",
130447      "ext_v339_selectedfishergibbs_probability_covectors_smooth_kernel_proved": "ChatgptAudit.SelectedFisherGibbs.probability_covectors_smooth",
130448      "ext_v339_selectedfishergibbs_probability_covectors_closed_kernel_proved": "ChatgptAudit.SelectedFisherGibbs.probability_covectors_closed",
130449      "ext_v339_selectedfishergibbs_selected_gibbs_metric_kernel_proved": "ChatgptAudit.SelectedFisherGibbs.selected_gibbs_metric",
130450      "ext_v339_selectedfishergibbs_selected_gibbs_source_kernel_proved": "ChatgptAudit.SelectedFisherGibbs.selected_gibbs_source",
130451      "ext_v339_selectedfishergibbs_selected_gibbs_entropy_null_limit_kernel_proved": "ChatgptAudit.SelectedFisherGibbs.selected_gibbs_entropy_null_limit",
130452      "ext_v339_selectedfishergibbs_selected_gibbs_modular_null_limit_kernel_proved": "ChatgptAudit.SelectedFisherGibbs.selected_gibbs_modular_null_limit",
130453      "ext_v339_selectedfishergibbs_selected_gibbs_source_conserved_kernel_proved": "ChatgptAudit.SelectedFisherGibbs.selected_gibbs_source_conserved",
130454      "ext_v339_selectedfishergibbs_selected_gibbs_einstein_from_wave_area_kernel_proved": "ChatgptAudit.SelectedFisherGibbs.selected_gibbs_einstein_from_wave_area",
130455      "ext_v339_gibbswindow_probe_speed_budget_positive_kernel_proved": "ChatgptAudit.GibbsWindow.probe_speed_budget_positive",
130456      "ext_v339_gibbswindow_probe_time_radius_positive_kernel_proved": "ChatgptAudit.GibbsWindow.probe_time_radius_positive",
130457      "ext_v339_gibbswindow_probe_speed_le_budget_kernel_proved": "ChatgptAudit.GibbsWindow.probe_speed_le_budget",
130458      "ext_v339_gibbswindow_probe_clock_window_of_small_time_kernel_proved": "ChatgptAudit.GibbsWindow.probe_clock_window_of_small_time",
130459      "ext_v339_gibbswindow_nonzero_probe_time_exists_kernel_proved": "ChatgptAudit.GibbsWindow.nonzero_probe_time_exists",
130460      "ext_v339_gibbswindow_noise_truncation_balance_kernel_proved": "ChatgptAudit.GibbsWindow.noise_truncation_balance",
130461      "ext_v339_gibbswindow_gibbs_source_error_on_explicit_window_kernel_proved": "ChatgptAudit.GibbsWindow.gibbs_source_error_on_explicit_window",
130462      "ext_v339_selectedsigma_conditional_probability_none_kernel_proved": "ChatgptAudit.SelectedSigma.conditional_probability_none",
130463      "ext_v339_selectedsigma_selected_complement_sum_kernel_proved": "ChatgptAudit.SelectedSigma.selected_complement_sum",
130464      "ext_v339_selectedsigma_selected_complement_positive_kernel_proved": "ChatgptAudit.SelectedSigma.selected_complement_positive",
130465      "ext_v339_selectedsigma_conditional_probability_positive_kernel_proved": "ChatgptAudit.SelectedSigma.conditional_probability_positive",
130466      "ext_v339_selectedsigma_conditional_probability_normalized_kernel_proved": "ChatgptAudit.SelectedSigma.conditional_probability_normalized",
130467      "ext_v339_selectedsigma_conditional_probability_smooth_kernel_proved": "ChatgptAudit.SelectedSigma.conditional_probability_smooth",
130468      "ext_v339_selectedsigma_sigma_potential_positive_kernel_proved": "ChatgptAudit.SelectedSigma.sigma_potential_positive",
130469      "ext_v339_selectedsigma_sigma_potential_square_kernel_proved": "ChatgptAudit.SelectedSigma.sigma_potential_square",
130470      "ext_v339_selectedsigma_sigma_potential_normalized_kernel_proved": "ChatgptAudit.SelectedSigma.sigma_potential_normalized",
130471      "ext_v339_selectedsigma_sigma_potential_smooth_kernel_proved": "ChatgptAudit.SelectedSigma.sigma_potential_smooth",
130472      "ext_v339_selectedsigma_sigma_covectors_smooth_kernel_proved": "ChatgptAudit.SelectedSigma.sigma_covectors_smooth",
130473      "ext_v339_selectedsigma_sigma_covectors_closed_kernel_proved": "ChatgptAudit.SelectedSigma.sigma_covectors_closed",
130474      "ext_v339_selectedsigma_sigma_tangent_constraint_kernel_proved": "ChatgptAudit.SelectedSigma.sigma_tangent_constraint",
130475      "ext_v339_selectedsigma_selected_sigma_metric_kernel_proved": "ChatgptAudit.SelectedSigma.selected_sigma_metric",
130476      "ext_v339_selectedsigma_selected_sigma_source_kernel_proved": "ChatgptAudit.SelectedSigma.selected_sigma_source",
130477      "ext_v339_selectedsigma_selected_sigma_entropy_null_limit_kernel_proved": "ChatgptAudit.SelectedSigma.selected_sigma_entropy_null_limit",
130478      "ext_v339_selectedsigma_selected_sigma_modular_null_limit_kernel_proved": "ChatgptAudit.SelectedSigma.selected_sigma_modular_null_limit",
130479      "ext_v339_selectedsigma_selected_sigma_conserved_kernel_proved": "ChatgptAudit.SelectedSigma.selected_sigma_conserved",
130480      "ext_v339_selectedsigma_selected_sigma_einstein_from_area_kernel_proved": "ChatgptAudit.SelectedSigma.selected_sigma_einstein_from_area",
130481      "ext_v339_signedgibbs_derivative_signed_clock_limit_kernel_proved": "ChatgptAudit.SignedGibbs.derivative_signed_clock_limit",
130482      "ext_v339_signedgibbs_signed_weights_normalized_kernel_proved": "ChatgptAudit.SignedGibbs.signed_weights_normalized",
130483      "ext_v339_signedgibbs_signed_weights_interior_kernel_proved": "ChatgptAudit.SignedGibbs.signed_weights_interior",
130484      "ext_v339_signedgibbs_signed_weights_at_zero_kernel_proved": "ChatgptAudit.SignedGibbs.signed_weights_at_zero",
130485      "ext_v339_signedgibbs_signed_weights_smooth_kernel_proved": "ChatgptAudit.SignedGibbs.signed_weights_smooth",
130486      "ext_v339_signedgibbs_signed_weights_first_jet_kernel_proved": "ChatgptAudit.SignedGibbs.signed_weights_first_jet",
130487      "ext_v339_signedgibbs_signed_tangent_zero_kernel_proved": "ChatgptAudit.SignedGibbs.signed_tangent_zero",
130488      "ext_v339_signedgibbs_signed_fisher_zero_kernel_proved": "ChatgptAudit.SignedGibbs.signed_fisher_zero",
130489      "ext_v339_signedgibbs_signed_relative_entropy_limit_kernel_proved": "ChatgptAudit.SignedGibbs.signed_relative_entropy_limit",
130490      "ext_v339_signedgibbs_signed_entropy_limit_kernel_proved": "ChatgptAudit.SignedGibbs.signed_entropy_limit",
130491      "ext_v339_signedgibbs_signed_modular_limit_kernel_proved": "ChatgptAudit.SignedGibbs.signed_modular_limit",
130492      "ext_v339_signedgibbs_signed_response_coefficient_kernel_proved": "ChatgptAudit.SignedGibbs.signed_response_coefficient",
130493      "ext_v339_signedgibbs_signed_coupling_negative_kernel_proved": "ChatgptAudit.SignedGibbs.signed_coupling_negative",
130494      "ext_v339_signedgibbs_signed_coupling_positive_kernel_proved": "ChatgptAudit.SignedGibbs.signed_coupling_positive",
130495      "ext_v339_signedgibbs_negative_clock_positive_entropy_response_kernel_proved": "ChatgptAudit.SignedGibbs.negative_clock_positive_entropy_response",
130496      "ext_v339_signedgibbs_finite_signed_entropy_limit_kernel_proved": "ChatgptAudit.SignedGibbs.finite_signed_entropy_limit",
130497      "ext_v339_signedgibbs_finite_signed_modular_limit_kernel_proved": "ChatgptAudit.SignedGibbs.finite_signed_modular_limit",
130498      "ext_v339_signedgibbs_signed_entropy_modular_difference_kernel_proved": "ChatgptAudit.SignedGibbs.signed_entropy_modular_difference",
130499      "ext_v339_renormalizedexpectation_amplitudes_square_sum_kernel_proved": "ChatgptAudit.RenormalizedExpectation.amplitudes_square_sum",
130500      "ext_v339_renormalizedexpectation_oscillator_vector_normalized_kernel_proved": "ChatgptAudit.RenormalizedExpectation.oscillator_vector_normalized",
130501      "ext_v339_renormalizedexpectation_oscillator_density_positive_kernel_proved": "ChatgptAudit.RenormalizedExpectation.oscillator_density_positive",
130502      "ext_v339_renormalizedexpectation_oscillator_density_entries_kernel_proved": "ChatgptAudit.RenormalizedExpectation.oscillator_density_entries",
130503      "ext_v339_renormalizedexpectation_oscillator_density_trace_kernel_proved": "ChatgptAudit.RenormalizedExpectation.oscillator_density_trace",
130504      "ext_v339_renormalizedexpectation_oscillator_diagonal_probabilities_kernel_proved": "ChatgptAudit.RenormalizedExpectation.oscillator_diagonal_probabilities",
130505      "ext_v339_renormalizedexpectation_negative_normal_ordered_expectation_kernel_proved": "ChatgptAudit.RenormalizedExpectation.negative_normal_ordered_expectation",
130506      "ext_v339_renormalizedexpectation_positive_shifted_expectation_kernel_proved": "ChatgptAudit.RenormalizedExpectation.positive_shifted_expectation",
130507      "ext_v339_renormalizedexpectation_shifted_square_gram_kernel_proved": "ChatgptAudit.RenormalizedExpectation.shifted_square_gram",
130508      "ext_v339_renormalizedexpectation_shifted_square_positive_kernel_proved": "ChatgptAudit.RenormalizedExpectation.shifted_square_positive",
130509      "ext_v339_renormalizedexpectation_normal_ordered_square_hermitian_kernel_proved": "ChatgptAudit.RenormalizedExpectation.normal_ordered_square_hermitian",
130510      "ext_v339_renormalizedexpectation_negative_expectation_real_kernel_proved": "ChatgptAudit.RenormalizedExpectation.negative_expectation_real",
130511      "ext_v339_renormalizedexpectation_unsigned_gibbs_null_nonnegative_kernel_proved": "ChatgptAudit.RenormalizedExpectation.unsigned_gibbs_null_nonnegative",
130512      "ext_v339_renormalizedexpectation_unsigned_gibbs_excludes_negative_value_kernel_proved": "ChatgptAudit.RenormalizedExpectation.unsigned_gibbs_excludes_negative_value",
130513      "ext_v339_renormalizedexpectation_unsigned_gibbs_record_null_nonnegative_kernel_proved": "ChatgptAudit.RenormalizedExpectation.unsigned_gibbs_record_null_nonnegative",
130514      "ext_v339_signedgibbscoverage_calibrated_coupling_kernel_proved": "ChatgptAudit.SignedGibbsCoverage.calibrated_coupling",
130515      "ext_v339_signedgibbscoverage_all_probe_probabilities_positive_kernel_proved": "ChatgptAudit.SignedGibbsCoverage.all_probe_probabilities_positive",
130516      "ext_v339_signedgibbscoverage_all_probe_probabilities_normalized_kernel_proved": "ChatgptAudit.SignedGibbsCoverage.all_probe_probabilities_normalized",
130517      "ext_v339_signedgibbscoverage_outer_quadratic_kernel_proved": "ChatgptAudit.SignedGibbsCoverage.outer_quadratic",
130518      "ext_v339_signedgibbscoverage_quadratic_sub_kernel_proved": "ChatgptAudit.SignedGibbsCoverage.quadratic_sub",
130519      "ext_v339_signedgibbscoverage_quadratic_sum_kernel_proved": "ChatgptAudit.SignedGibbsCoverage.quadratic_sum",
130520      "ext_v339_signedgibbscoverage_eight_probe_quadratic_kernel_proved": "ChatgptAudit.SignedGibbsCoverage.eight_probe_quadratic",
130521      "ext_v339_signedgibbscoverage_eight_probe_response_kernel_proved": "ChatgptAudit.SignedGibbsCoverage.eight_probe_response",
130522      "ext_v339_signedgibbscoverage_entropy_probe_limit_kernel_proved": "ChatgptAudit.SignedGibbsCoverage.entropy_probe_limit",
130523      "ext_v339_signedgibbscoverage_modular_probe_limit_kernel_proved": "ChatgptAudit.SignedGibbsCoverage.modular_probe_limit",
130524      "ext_v339_signedgibbscoverage_source_entropy_limit_kernel_proved": "ChatgptAudit.SignedGibbsCoverage.source_entropy_limit",
130525      "ext_v339_signedgibbscoverage_source_modular_limit_kernel_proved": "ChatgptAudit.SignedGibbsCoverage.source_modular_limit",
````
