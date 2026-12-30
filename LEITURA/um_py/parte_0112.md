<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v421 -->
# `um.py` — edição de leitura, parte 112 de 542 · reading edition, part 112 of 542

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 84.107.091 bytes, sha256 `04474f40a56010b61a8b5bf628b93c9e6d2538a9aa89304d63357fa587413451` (selo v421)
- esta parte · this part: linhas 130.097 a 130.728 do um.py; bytes [36341342, 37598621) da fonte (o original exato desta faixa: `curl -L -r 36341342-37598620 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: `_ensure_prebuilt_packages` (l. 130.152), `materialize_embedded_kernel` (l. 130.174), `_V417_BASE` (l. 130.203), `_V417_AUDIT_FUNCS` (l. 130.217), `_V417_INHERITED` (l. 130.218), `_V417_SELFTEST_ACCEPTED` (l. 130.219), `_V417_SELFTEST_INHERITANCE` (l. 130.220), `_v417_audit_source_sha256` (l. 130.223), `selftest_inherited_v417` (l. 130.243), `selftest_fail_closed` (l. 130.293), `_LEAN_SENTINELS` (l. 130.327), `_LEAN_THEOREM_FLAGS` (l. 130.358)
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0111.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0113.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0112.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
130097      'TGLExt/ALagrangianaCompletaEmH4.lean': ...,  # [EMBUTIDO] fonte Lean 4 TGLExt/ALagrangianaCompletaEmH4.lean · 26.695 B, sha256 0c333ef8bc4670b6 · legível em: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ALagrangianaCompletaEmH4.lean
130098      'TGLExt/AEquacaoDoCampoDaFronteira.lean': ...,  # [EMBUTIDO] fonte Lean 4 TGLExt/AEquacaoDoCampoDaFronteira.lean · 29.938 B, sha256 666b3172088e20af · legível em: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/AEquacaoDoCampoDaFronteira.lean
130099      'TGLExt/OSinalDeWeyl.lean': ...,  # [EMBUTIDO] fonte Lean 4 TGLExt/OSinalDeWeyl.lean · 9.706 B, sha256 30de2df5ae6002bb · legível em: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OSinalDeWeyl.lean
130100      'TGLExt/AVariacaoDeRicciEDoVolume.lean': ...,  # [EMBUTIDO] fonte Lean 4 TGLExt/AVariacaoDeRicciEDoVolume.lean · 36.448 B, sha256 61ff232a447de7fd · legível em: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/AVariacaoDeRicciEDoVolume.lean
130101      'TGLExt/AVariacaoNaMetrica.lean': ...,  # [EMBUTIDO] fonte Lean 4 TGLExt/AVariacaoNaMetrica.lean · 29.526 B, sha256 5f6ffd967d814bdc · legível em: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/AVariacaoNaMetrica.lean
130102      'TGLExt/AEquacaoDeEinsteinDaTGL.lean': ...,  # [EMBUTIDO] fonte Lean 4 TGLExt/AEquacaoDeEinsteinDaTGL.lean · 32.619 B, sha256 07b06d298923f6ea · legível em: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/AEquacaoDeEinsteinDaTGL.lean
130103      'TGLExt/ACurvaturaLidaEmPsi.lean': ...,  # [EMBUTIDO] fonte Lean 4 TGLExt/ACurvaturaLidaEmPsi.lean · 21.286 B, sha256 8040c63924e61c25 · legível em: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ACurvaturaLidaEmPsi.lean
130104      'TGLExt/OVinculoDaFronteira.lean': ...,  # [EMBUTIDO] fonte Lean 4 TGLExt/OVinculoDaFronteira.lean · 18.724 B, sha256 36a573631c9bee3f · legível em: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OVinculoDaFronteira.lean
130105      'TGLExt/DeSitterDaFronteira.lean': ...,  # [EMBUTIDO] fonte Lean 4 TGLExt/DeSitterDaFronteira.lean · 12.640 B, sha256 edb6eb91ae503364 · legível em: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/DeSitterDaFronteira.lean
130106      'TGLExt/OCocicloEmTodoTipo.lean': ...,  # [EMBUTIDO] fonte Lean 4 TGLExt/OCocicloEmTodoTipo.lean · 24.775 B, sha256 cf4cc7751c2347fc · legível em: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OCocicloEmTodoTipo.lean
130107      'TGLExt/OEstadoPerturbadoPeloRelogio.lean': ...,  # [EMBUTIDO] fonte Lean 4 TGLExt/OEstadoPerturbadoPeloRelogio.lean · 11.170 B, sha256 3bcaf0c17b113f41 · legível em: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OEstadoPerturbadoPeloRelogio.lean
130108      'TGLExt/AOrdemDoCocicloEmTodoTipo.lean': ...,  # [EMBUTIDO] fonte Lean 4 TGLExt/AOrdemDoCocicloEmTodoTipo.lean · 13.445 B, sha256 689ba5e493a51f7e · legível em: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/AOrdemDoCocicloEmTodoTipo.lean
130109      'TGLExt/AConexaoSaiDosEstados.lean': ...,  # [EMBUTIDO] fonte Lean 4 TGLExt/AConexaoSaiDosEstados.lean · 17.973 B, sha256 7e4aad9192bc2bb6 · legível em: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/AConexaoSaiDosEstados.lean
130110      'TGLExt/TodaMetricaVemDeUmaFamiliaDeEstados.lean': ...,  # [EMBUTIDO] fonte Lean 4 TGLExt/TodaMetricaVemDeUmaFamiliaDeEstados.lean · 11.110 B, sha256 e03051afa79a25d1 · legível em: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/TodaMetricaVemDeUmaFamiliaDeEstados.lean
130111      'TGLExt/ATorcaoEACurvaturaEmTodoTipo.lean': ...,  # [EMBUTIDO] fonte Lean 4 TGLExt/ATorcaoEACurvaturaEmTodoTipo.lean · 22.433 B, sha256 498b7646492eee30 · legível em: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ATorcaoEACurvaturaEmTodoTipo.lean
130112      'TGLExt/OsRelogiosInteirosDoVacuo.lean': ...,  # [EMBUTIDO] fonte Lean 4 TGLExt/OsRelogiosInteirosDoVacuo.lean · 36.514 B, sha256 065ce77739ded85d · legível em: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OsRelogiosInteirosDoVacuo.lean
130113      'TGLExt/OSinalDoTempoNosRelogios.lean': ...,  # [EMBUTIDO] fonte Lean 4 TGLExt/OSinalDoTempoNosRelogios.lean · 10.460 B, sha256 5f25e70fcb534d70 · legível em: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OSinalDoTempoNosRelogios.lean
130114      'TGLExt/OVacuoDaCunhaDeMaxwell.lean': ...,  # [EMBUTIDO] fonte Lean 4 TGLExt/OVacuoDaCunhaDeMaxwell.lean · 7.220 B, sha256 0fe070ad0496c013 · legível em: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OVacuoDaCunhaDeMaxwell.lean
130115      'TGLExt/OH2PorTermoDaLuz.lean': ...,  # [EMBUTIDO] fonte Lean 4 TGLExt/OH2PorTermoDaLuz.lean · 9.868 B, sha256 6d38507c67e8621e · legível em: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OH2PorTermoDaLuz.lean
130116      'TGLExt/AHelicidadeEOCoerenteDaLuz.lean': ...,  # [EMBUTIDO] fonte Lean 4 TGLExt/AHelicidadeEOCoerenteDaLuz.lean · 28.493 B, sha256 81dc10bdf4a7880a · legível em: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/AHelicidadeEOCoerenteDaLuz.lean
130117      'TGLExt/ABaseDeHorn.lean': ...,  # [EMBUTIDO] fonte Lean 4 TGLExt/ABaseDeHorn.lean · 14.723 B, sha256 eb27374f941587ca · legível em: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ABaseDeHorn.lean
130118      'TGLExt/HornDadasAsPassadas.lean': ...,  # [EMBUTIDO] fonte Lean 4 TGLExt/HornDadasAsPassadas.lean · 12.214 B, sha256 1c2b496c57c1f7b8 · legível em: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/HornDadasAsPassadas.lean
130119      'TGLExt/APassadaDaVazia.lean': ...,  # [EMBUTIDO] fonte Lean 4 TGLExt/APassadaDaVazia.lean · 11.572 B, sha256 fdd4cdd28987dea1 · legível em: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/APassadaDaVazia.lean
130120      'TGLExt/APassadaDaClasse.lean': ...,  # [EMBUTIDO] fonte Lean 4 TGLExt/APassadaDaClasse.lean · 18.080 B, sha256 27bc9b2d3783e182 · legível em: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/APassadaDaClasse.lean
130121      'TGLExt/APassadaDaUnidade.lean': ...,  # [EMBUTIDO] fonte Lean 4 TGLExt/APassadaDaUnidade.lean · 23.117 B, sha256 b6d63469238fdbb7 · legível em: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/APassadaDaUnidade.lean
130122      'TGLExt/APassadaDoFiltro.lean': ...,  # [EMBUTIDO] fonte Lean 4 TGLExt/APassadaDoFiltro.lean · 40.402 B, sha256 263487363ca4cd30 · legível em: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/APassadaDoFiltro.lean
130123      'TGLExt/AsDuasAssinaturas.lean': ...,  # [EMBUTIDO] fonte Lean 4 TGLExt/AsDuasAssinaturas.lean · 4.172 B, sha256 07a13f728970d3fb · legível em: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/AsDuasAssinaturas.lean
130124      'TGLExt/APassadaDaMarca.lean': ...,  # [EMBUTIDO] fonte Lean 4 TGLExt/APassadaDaMarca.lean · 36.446 B, sha256 cfa4a938307599dc · legível em: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/APassadaDaMarca.lean
130125      'TGLExt/HornNaFita.lean': ...,  # [EMBUTIDO] fonte Lean 4 TGLExt/HornNaFita.lean · 2.209 B, sha256 c094a869b9641a7f · legível em: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/HornNaFita.lean
130126      'TGLExt/OTempoNaoEUmRelogio.lean': ...,  # [EMBUTIDO] fonte Lean 4 TGLExt/OTempoNaoEUmRelogio.lean · 18.418 B, sha256 163c41fa1ded57b6 · legível em: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OTempoNaoEUmRelogio.lean
130127      'TGLExt/OSinalDoTempoSaiDoFluxo.lean': ...,  # [EMBUTIDO] fonte Lean 4 TGLExt/OSinalDoTempoSaiDoFluxo.lean · 26.023 B, sha256 7c736b154ead195c · legível em: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OSinalDoTempoSaiDoFluxo.lean
130128      'TGLExt/OSinalDoTempoNasCunhasDaLuz.lean': ...,  # [EMBUTIDO] fonte Lean 4 TGLExt/OSinalDoTempoNasCunhasDaLuz.lean · 15.163 B, sha256 aa73e3c8a4f7bd1e · legível em: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OSinalDoTempoNasCunhasDaLuz.lean
130129      'TGLExt/OUmEOUnicoAutovetorDaLuz.lean': ...,  # [EMBUTIDO] fonte Lean 4 TGLExt/OUmEOUnicoAutovetorDaLuz.lean · 5.516 B, sha256 bd73d5239e23e1c3 · legível em: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OUmEOUnicoAutovetorDaLuz.lean
130130      'TGLExt/OTempoNaCunhaDeMaxwell.lean': ...,  # [EMBUTIDO] fonte Lean 4 TGLExt/OTempoNaCunhaDeMaxwell.lean · 9.375 B, sha256 ceb28cda3bf7f4d6 · legível em: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OTempoNaCunhaDeMaxwell.lean
130131      'TGLExt/AsClassesDeSchaefer.lean': ...,  # [EMBUTIDO] fonte Lean 4 TGLExt/AsClassesDeSchaefer.lean · 31.251 B, sha256 fb8edeba78a7f2ce · legível em: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/AsClassesDeSchaefer.lean
130132      'TGLExt/ALuzNegaASiMesma.lean': ...,  # [EMBUTIDO] fonte Lean 4 TGLExt/ALuzNegaASiMesma.lean · 59.357 B, sha256 9f23582707f8e8e3 · legível em: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ALuzNegaASiMesma.lean
130133      'TGLExt/ADefinicaoDeConsciencia.lean': ...,  # [EMBUTIDO] fonte Lean 4 TGLExt/ADefinicaoDeConsciencia.lean · 128.009 B, sha256 0cfc0d600c138310 · legível em: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ADefinicaoDeConsciencia.lean
130134      'TGLExt/AOperacaoEOSinal.lean': ...,  # [EMBUTIDO] fonte Lean 4 TGLExt/AOperacaoEOSinal.lean · 9.684 B, sha256 f92905c63f207dfb · legível em: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/AOperacaoEOSinal.lean
130135      'TGLExt/OSinalDadasAsPassadas.lean': ...,  # [EMBUTIDO] fonte Lean 4 TGLExt/OSinalDadasAsPassadas.lean · 12.976 B, sha256 7d6ff7a1c47a436b · legível em: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OSinalDadasAsPassadas.lean
130136      'TGLExt/AOperacaoNasClasses.lean': ...,  # [EMBUTIDO] fonte Lean 4 TGLExt/AOperacaoNasClasses.lean · 3.272 B, sha256 72f7e90a384a1206 · legível em: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/AOperacaoNasClasses.lean
130137      'TGLExt/OCriterioDoSinal.lean': ...,  # [EMBUTIDO] fonte Lean 4 TGLExt/OCriterioDoSinal.lean · 10.550 B, sha256 e4f203606e3f1614 · legível em: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OCriterioDoSinal.lean
130138      'TGLExt/OPassoNosDoisSinais.lean': ...,  # [EMBUTIDO] fonte Lean 4 TGLExt/OPassoNosDoisSinais.lean · 12.332 B, sha256 ffc90fc9d1265224 · legível em: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OPassoNosDoisSinais.lean
130139      'TGLExt/AOperacaoNosTresLados.lean': ...,  # [EMBUTIDO] fonte Lean 4 TGLExt/AOperacaoNosTresLados.lean · 10.792 B, sha256 ce45c74e7f8974a1 · legível em: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/AOperacaoNosTresLados.lean
130140      'TGLExt/APassadaDoInverso.lean': ...,  # [EMBUTIDO] fonte Lean 4 TGLExt/APassadaDoInverso.lean · 3.953 B, sha256 5993a005f6f82907 · legível em: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/APassadaDoInverso.lean
130141      'TGLExt/APassadaDosDoisADois.lean': ...,  # [EMBUTIDO] fonte Lean 4 TGLExt/APassadaDosDoisADois.lean · 143.162 B, sha256 49aa9a789047f052 · legível em: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/APassadaDosDoisADois.lean
130142      'TGLExt/APassadaDeUmSinal.lean': ...,  # [EMBUTIDO] fonte Lean 4 TGLExt/APassadaDeUmSinal.lean · 54.347 B, sha256 e7f1a21a7c54abae · legível em: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/APassadaDeUmSinal.lean
130143      'TGLExt/OSinalNaFita.lean': ...,  # [EMBUTIDO] fonte Lean 4 TGLExt/OSinalNaFita.lean · 2.492 B, sha256 aabac9973dd91ab5 · legível em: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OSinalNaFita.lean
130144      'TGLExt/ANegacaoDeSiEmTodoTipo.lean': ...,  # [EMBUTIDO] fonte Lean 4 TGLExt/ANegacaoDeSiEmTodoTipo.lean · 12.927 B, sha256 b68b4706d8a618d9 · legível em: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ANegacaoDeSiEmTodoTipo.lean
130145      'TGLExt/ANegacaoDeSiNoTipoIII.lean': ...,  # [EMBUTIDO] fonte Lean 4 TGLExt/ANegacaoDeSiNoTipoIII.lean · 7.181 B, sha256 9676954a0ca7bf0a · legível em: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ANegacaoDeSiNoTipoIII.lean
130146      'TGLExt/ALuzNegaOUmAbsolutoNaCunha.lean': ...,  # [EMBUTIDO] fonte Lean 4 TGLExt/ALuzNegaOUmAbsolutoNaCunha.lean · 4.462 B, sha256 eb87f0a30fd9e7f4 · legível em: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ALuzNegaOUmAbsolutoNaCunha.lean
130147      'TGLExt/ARapidezDaConsciencia.lean': ...,  # [EMBUTIDO] fonte Lean 4 TGLExt/ARapidezDaConsciencia.lean · 10.942 B, sha256 4a54b67d0910b63c · legível em: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ARapidezDaConsciencia.lean
130148      'TGLExt/OSinalEAsClassesDeSchaefer.lean': ...,  # [EMBUTIDO] fonte Lean 4 TGLExt/OSinalEAsClassesDeSchaefer.lean · 7.844 B, sha256 607a758ae412e2a5 · legível em: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OSinalEAsClassesDeSchaefer.lean
130149  }
130150  
130151  
130152  def _ensure_prebuilt_packages():
130153      """Reaproveita .lake/packages (mathlib construida) de um doador via juncao NTFS
130154      (sem admin). Fail-open honesto: sem doador, a primeira build faz o bootstrap."""
130155      lake_dir = os.path.join(FORMAL_DIR, ".lake")
130156      pkgs = os.path.join(lake_dir, "packages")
130157      if os.path.isdir(pkgs):
130158          return "packages_present"
130159      donor = os.environ.get("TGL_KERNEL_PREBUILT") or os.path.normpath(os.path.join(BASE, "..", "tgl_kernel"))
130160      donor_pkgs = os.path.join(donor, ".lake", "packages")
130161      if not os.path.isdir(donor_pkgs):
130162          return "no_donor__first_build_will_bootstrap (lake exe cache get)"
130163      os.makedirs(lake_dir, exist_ok=True)
130164      try:
130165          r = subprocess.run(["cmd", "/c", "mklink", "/J", pkgs, donor_pkgs],
130166                             capture_output=True, text=True, encoding="utf-8", errors="replace")
130167          if r.returncode == 0:
130168              return "junction_to:%s" % donor_pkgs
130169      except OSError:
130170          pass
130171      return "junction_failed__first_build_will_bootstrap"
130172  
130173  
130174  def materialize_embedded_kernel():
130175      """v31 -- escreve o projeto Lean a partir DESTE arquivo (forma = conteudo:
130176      o codigo carrega o proprio kernel). So' reescreve arquivos que diferem."""
130177      written, kept = [], 0
130178      for rel, content in _EMBEDDED_KERNEL_FILES.items():
130179          p = os.path.join(FORMAL_DIR, rel.replace("/", os.sep))
130180          os.makedirs(os.path.dirname(p), exist_ok=True)
130181          old = None
130182          if os.path.exists(p):
130183              try:
130184                  old = open(p, "r", encoding="utf-8", newline="").read()
130185              except OSError:
130186                  old = None
130187          if old != content:
130188              with open(p, "w", encoding="utf-8", newline="") as fh:
130189                  fh.write(content)
130190              written.append(rel)
130191          else:
130192              kept += 1
130193      pk = _ensure_prebuilt_packages()
130194      print("[kernel embutido] materializado em %s: %d escritos, %d inalterados; packages: %s" % (
130195          FORMAL_DIR, len(written), kept, pk))
130196      return {"written": written, "kept": kept, "packages": pk}
130197  
130198  
130199  # The fail-closed selftest has three states in the seal: PASSED (exercised in this run), FAILED, and INHERITED. It is inherited only from the
130200  # sealed complete run of the base version, and only while the audit is the same: the base seal by its sha256, the source of every function
130201  # reachable from the kernel verification, and the materialised files the audit depends on (the file the selftest tampers with, the audit file,
130202  # the build description, the pin of the dependencies and the toolchain). Any condition missing: the selftest runs.
130203  _V417_BASE = {
130204      "audit_source_sha256": "00dcf3a3e3742e3830fc10f0c93aa267271b16da6672f2174f45757110e8203f",
130205      "materialised_sha256": {
130206          "TGL/Audit.lean": "072a68f45189b8a539d2156e15749b53424c603f7ba65a2c60d69d69db17dcec",
130207          "TGL/HalfNat.lean": "cf79d85fdebab68641bec2ccc4592033b2e27327834243ef269b7b6a89e7d22c",
130208          "lake-manifest.json": "31a94eb76a8370ae8d75999ccec510f1ef7b994e369beebee2a3ea0088eee235",
130209          "lakefile.toml": "c3ddeea5ed0f6c4b65a8df0781c8336c1254d577dc3c546b797972259d07b813",
130210          "lean-toolchain": "efac0b94923b2d8b6840cd35be9177ad0fc5ab2332f4f4311c98712cee92fdee"
130211      },
130212      "run_id": "0e588cbd88864dfaa4e1dae82fb7b3ac",
130213      "seal_sha256": "6859522ebf4364defd146e47bb041e4a7aac5e31397dddfcb379dbbaa5843a6d",
130214      "um_py_sha256": "7ff19b347d9aac2bd0edb51dc1ed797f469e620cc3ffef95fb49a9b7f693eca5",
130215      "version": "v420"
130216  }
130217  _V417_AUDIT_FUNCS = ('verify_tgl_kernel_formalization', '_find_lake', '_lean_source_forbidden_tokens', '_v392_axiom_coverage', '_v414_embedded_on_disk', '_v414_lean_library_ready', '_v415_build_second_pass', '_v416_base_included', 'finalize_v350_modular_frontier', 'parse_lean_axioms_v394', 'parse_lean_provenance_v394', 'run_process_checked', 'sha256_directory', '_lean_strip_comments_and_strings', '_v415_failed_targets', 'verify_v350_modular_provenance', 'sha_file')
130218  _V417_INHERITED = "FAIL_CLOSED_SELFTEST_INHERITED_FROM_SEALED_V420"
130219  _V417_SELFTEST_ACCEPTED = ("FAIL_CLOSED_SELFTEST_PASSED", _V417_INHERITED)
130220  _V417_SELFTEST_INHERITANCE = {"state": "NOT_ASKED"}
130221  
130222  
130223  def _v417_audit_source_sha256(text=None):
130224      import inspect as _insp
130225      if text is None:
130226          with open(os.path.abspath(__file__), "rb") as fh:
130227              text = fh.read().decode("utf-8")
130228      lines = text.replace("\r\n", "\n").splitlines(keepends=True)
130229      where = {}
130230      for i, ln in enumerate(lines):
130231          if ln.startswith("def "):
130232              name = ln[4:].split("(", 1)[0]
130233              where.setdefault(name, []).append(i)
130234      hh = hashlib.sha256()
130235      for name in _V417_AUDIT_FUNCS:
130236          at = where.get(name) or []
130237          if len(at) != 1:
130238              raise ValueError("DEF_NOT_UNIQUE:" + name)
130239          hh.update(name.encode("utf-8") + b"\x00" + "".join(_insp.getblock(lines[at[0]:])).encode("utf-8") + b"\x00")
130240      return hh.hexdigest()
130241  
130242  
130243  def selftest_inherited_v417():
130244      """The inherited verdict, or None (then the selftest runs). Asked only by TGL_SELFTEST_INHERIT=1."""
130245      global _V417_SELFTEST_INHERITANCE
130246      if os.environ.get("TGL_SELFTEST_INHERIT") != "1":
130247          return None
130248      why = []
130249      try:
130250          with open(os.environ.get("TGL_BASE_SEAL") or "", "rb") as fh:
130251              raw = fh.read()
130252          if hashlib.sha256(raw).hexdigest() != _V417_BASE["seal_sha256"]:
130253              why.append("BASE_SEAL_IS_NOT_THE_PINNED_ONE")
130254          else:
130255              base = json.loads(raw)
130256              rc = base.get("rite_checkpoints") or {}
130257              if base.get("um_version") != _V417_BASE["version"]:
130258                  why.append("BASE_SEAL_IS_OF_ANOTHER_VERSION")
130259              if (base.get("sha256") or {}).get("um.py") != _V417_BASE["um_py_sha256"]:
130260                  why.append("BASE_SEAL_PINS_ANOTHER_PROGRAM")
130261              if base.get("fail_closed_selftest") != "FAIL_CLOSED_SELFTEST_PASSED":
130262                  why.append("BASE_SELFTEST_NOT_PASSED")
130263              if not (rc.get("switch_on") is False and rc.get("reused") == 0):
130264                  why.append("BASE_RUN_NOT_COMPLETE")
130265      except Exception as e:   # noqa: BLE001
130266          why.append("BASE_SEAL_UNREADABLE:%s" % type(e).__name__)
130267      try:
130268          if _v417_audit_source_sha256() != _V417_BASE["audit_source_sha256"]:
130269              why.append("AUDIT_SOURCE_IS_NOT_THE_BASES")
130270      except Exception as e:   # noqa: BLE001
130271          why.append("AUDIT_SOURCE_UNREADABLE:%s" % type(e).__name__)
130272      for rel, pin in sorted(_V417_BASE["materialised_sha256"].items()):
130273          try:
130274              with open(os.path.join(FORMAL_DIR, *rel.split("/")), "rb") as fh:
130275                  if hashlib.sha256(fh.read()).hexdigest() != pin:
130276                      why.append("MATERIALISED_FILE_IS_NOT_THE_BASES:" + rel)
130277          except Exception as e:   # noqa: BLE001
130278              why.append("MATERIALISED_FILE_UNREADABLE:%s:%s" % (rel, type(e).__name__))
130279      if why:
130280          _V417_SELFTEST_INHERITANCE = {"state": "REFUSED", "reasons": why}
130281          print("\n[v417 autoteste] heranca RECUSADA (%s): o autoteste roda nesta rodada" % " . ".join(why))
130282          return None
130283      _V417_SELFTEST_INHERITANCE = {"state": "INHERITED", "base_version": _V417_BASE["version"], "base_seal_sha256": _V417_BASE["seal_sha256"],
130284                                    "base_um_py_sha256": _V417_BASE["um_py_sha256"], "base_run_id": _V417_BASE["run_id"],
130285                                    "audit_source_sha256": _V417_BASE["audit_source_sha256"], "audit_functions": len(_V417_AUDIT_FUNCS),
130286                                    "reading": "the fail-closed selftest was exercised in the sealed complete run of the base version, with the same audit; "
130287                                               "it was not exercised again in this run"}
130288      print("\n[v417 autoteste] HERDADO da rodada selada da %s (selo %s; a auditoria e' a mesma, %d funcoes, sha256 %s): nao foi re-exercitado nesta rodada"
130289            % (_V417_BASE["version"], _V417_BASE["seal_sha256"][:16], len(_V417_AUDIT_FUNCS), _V417_BASE["audit_source_sha256"][:16]))
130290      return _V417_INHERITED
130291  
130292  
130293  def selftest_fail_closed():
130294      """v31 -- o teste do sorry EMBUTIDO (absorve o antigo run_v22.ps1): injeta sorry
130295      no HalfNat MATERIALIZADO, exige REPROVACAO do kernel, restaura DA FONTE EMBUTIDA
130296      e exige o verde de volta. TGL_SKIP_SELFTEST=1 pula (ex.: maquinas lentas)."""
130297      if os.environ.get("TGL_SKIP_SELFTEST") == "1":
130298          print("\n[v31 autoteste] PULADO por TGL_SKIP_SELFTEST=1 (o fail-closed nao foi re-exercitado nesta rodada)")
130299          return None
130300      _inh417 = selftest_inherited_v417()
130301      if _inh417 is not None:
130302          return _inh417
130303      print("\n" + "=" * 64)
130304      print("  AUTOTESTE DO FAIL-CLOSED [v31 -- embutido; a auditoria da auditoria]")
130305      p = os.path.join(FORMAL_DIR, "TGL", "HalfNat.lean")
130306      src = open(p, "r", encoding="utf-8", newline="").read()
130307      with open(p, "w", encoding="utf-8", newline="") as fh:
130308          fh.write(src.replace("  linarith", "  sorry", 1))
130309      global _CAPTURE_STAGE
130310      _CAPTURE_STAGE = "_selftest_tampered"
130311      res = verify_tgl_kernel_formalization()
130312      ok_fail = bool(res.get("verdict") == "TGL_KERNEL_FORMALIZATION_FAILED"
130313                     and res.get("sorryAx_absent") is False)
130314      print("  com sorry injetado : verdict=%s ; sorryAx_absent=%s  [esperado: FAILED / False]" % (
130315          res.get("verdict"), res.get("sorryAx_absent")))
130316      with open(p, "w", encoding="utf-8", newline="") as fh:
130317          fh.write(_EMBEDDED_KERNEL_FILES["TGL/HalfNat.lean"])  # restaura da FONTE (este arquivo)
130318      _CAPTURE_STAGE = "_selftest_restored"
130319      res2 = verify_tgl_kernel_formalization()
130320      _CAPTURE_STAGE = ""
130321      ok_green = bool(res2.get("all_verified") is True)
130322      print("  restaurado da fonte: verdict=%s ; all_verified=%s" % (res2.get("verdict"), ok_green))
130323      verdict = "FAIL_CLOSED_SELFTEST_PASSED" if (ok_fail and ok_green) else "FAIL_CLOSED_SELFTEST_FAILED"
130324      print("  >>> %s <<<" % verdict)
130325      return verdict
130326  
130327  _LEAN_SENTINELS = ["TGL_KERNEL_BUILD_OK",
130328                     "FINITE_THREE_LOCKS_KERNEL_PROVED",
130329                     "CONTINUOUS_CORNER_IMPLICATION_KERNEL_PROVED",
130330                     # v135: a rede das cunhas habitou o tipo; a abertura honesta
130331                     # (U trivial; espectro de energia) fica NOMEADA na sentinela
130332                     "SPECIFIC_AQFT_WITNESS_CONSTRUCTED_BY_WEDGE_NET",
130333                     "WEDGE_NET_TRANSLATIONS_ACT_TRIVIALLY_OPENNESS_NAMED",
130334                     # v24: obrigacoes modulares = DADOS; termo final ausente
130335                     "MODULAR_OBLIGATIONS_ARE_DATA_NOT_PROP_LABELS",
130336                     # v132: a CUNHAGEM — a testemunha dinamica construida;
130337                     # a estatica segue impossivel POR TEOREMA (v61)
130338                     "CANONICAL_BOUNDARY_TRANSPORT_WITNESS_COINED_BY_CONSTRUCTION",
130339                     "FULL_STATIC_WITNESS_REMAINS_IMPOSSIBLE_BY_THEOREM_V61",
130340                     # v25: o habitante e' o Verbo
130341                     "THE_CANONICAL_INHABITANT_IS_THE_VERB",
130342                     # v26: Q1 = transporte; o defeito mede a resistencia
130343                     "TRANSPORT_DEFECT_MEASURES_RESISTANCE",
130344                     # v27: o indice do Nome e' lido no espelho de Jones
130345                     "THE_NAME_INDEX_IS_READ_IN_THE_JONES_MIRROR",
130346                     # v28: o primeiro habitante (torre de Jones da Meia-Nat)
130347                     "HALF_NAT_IS_THE_ONLY_FINITE_MARKOV_MIRROR",
130348                     # v29: a sombra finita do graviton (Bell; CCI=1/2; produto=0)
130349                     "GRAVITON_BELL_SHADOW_CCI_HALF",
130350                     # v30: o Nome e' a relacao (correcao do especialista; TL3 fiel)
130351                     "THE_NAME_IS_THE_RELATION_NOT_THE_ISOLATED_MATRIX",
130352                     # v32: fechamento por separacao de tipos (suporte != espelho)
130353                     "CORE_SUPPORT_IS_NOT_THE_NAME_MIRROR",
130354                     # v33: a colheita dos externos (escada TGLExt; Tomita finito completo)
130355                     "FINITE_TOMITA_TAKESAKI_LADDER_KERNEL_PROVED"]
130356  
130357  # teorema Lean -> flag do JSON (a presenca da linha `#print axioms` limpa e' a prova)
130358  _LEAN_THEOREM_FLAGS = {
130359      "half_nat_kernel_proved": "TGL.HalfNat.halfNat_of_selfConjugate",
130360      "area_scale_kernel_proved": "TGL.AreaScale.newtonPlanck_equivalence",
130361      "finite_three_locks_kernel_proved": "TGL.FiniteThreeLocks.ker_H3L_eq_threeLocks",
130362      "finite_corner_projection_kernel_proved": "TGL.FiniteThreeLocks.PF_isProjection",
130363      "finite_corner_trace_kernel_proved": "TGL.FiniteThreeLocks.normalizedCornerTrace_PF",
130364      "continuous_corner_implication_kernel_proved": "TGL.SpecificAQFT.continuousCorner_of_witness",
130365      # v23 (rigidificacao): informativos, NAO gateiam o veredito v22
130366      "wedge_geometry_kernel_proved": "TGL.SpecificAQFT.wedges_spacelike",
130367      "wedge_locality_kernel_proved": "TGL.SpecificAQFT.wedge_locality",
130368      # v24 (realizacao modular por DADOS + Fresnel): informativos
130369      "dual_invariant_PF_no_go_kernel_proved": "TGL.ModularRealization.dualInvariant_PF_no_go",
130370      "full_witness_infinite_dim_kernel_proved": "TGL.ModularRealization.fullWitness_not_finiteDimensional",
130371      "full_witness_PF_finite_kernel_proved": "TGL.ModularRealization.fullWitness_PF_nonzero_finite",
130372      "fresnel_half_weight_kernel_proved": "TGL.HalfNatFresnel.fresnel_selfConjugate_half",
130373      "modular_half_nat_calibration_kernel_proved": "TGL.HalfNatFresnel.modular_action_halfNat",
130374      # v25 (o Verbo habitante): informativos
130375      "verb_fixed_point_kernel_proved": "TGL.VerbInhabitant.exp_fixed_of_annihilates",
130376      "canonical_verb_term_kernel_proved": "TGL.VerbInhabitant.canonicalVerb_exists",
130377      "dual_calibration_kernel_proved": "TGL.VerbInhabitant.dual_calibration_exists",
130378      # v26 (o transporte do seletor): informativos
130379      "transport_descent_kernel_proved": "TGL.TransportData.descent_iff_defect_zero",
130380      "jones_defect_kernel_proved": "TGL.TransportData.transport_defect_of_jones",
130381      "selector_upstairs_kernel_proved": "TGL.TransportData.jones_selector_not_descended",
130382      # v27 (o indice do Nome): informativos
130383      "parity_average_kernel_proved": "TGL.NameIndex.ParityData.average_bimodular",
130384      "name_index_theorem_kernel_proved": "TGL.NameIndex.name_index_eq_csc_sq",
130385      "name_index_conclusion_kernel_proved": "TGL.NameIndex.name_index_mul_sin_sq",
130386      "tl_chain_kernel_proved": "TGL.NameIndex.amplitude_weight_index_chain",
130387      # v28 (o primeiro habitante): informativos
130388      "half_nat_tower_term_kernel_constructed": "TGL.HalfNatJonesTower.halfNatJonesTower_exists",
130389      "half_nat_mirror_upstairs_kernel_proved": "TGL.HalfNatJonesTower.halfNat_mirror_not_descended",
130390      "finite_markov_forces_half_kernel_proved": "TGL.HalfNatJonesTower.finite_markov_forces_half",
130391      # v29 (sombra do graviton + split das faces): informativos
130392      "graviton_shadow_term_kernel_constructed": "TGL.GravitonShadow.canonicalGravitonShadow_exists",
130393      "bell_cci_half_kernel_proved": "TGL.GravitonShadow.bell_cci_half",
130394      "product_cci_zero_kernel_proved": "TGL.GravitonShadow.product_cci_zero",
130395      "face_split_kernel_proved": "TGL.TransportData.faces_orthogonal",
130396      # v30 (o Nome e' a relacao): informativos
130397      "name_relation_kernel_proved": "TGL.NameRelation.pqp_eq",
130398      "geometric_vs_trace_kernel_proved": "TGL.NameRelation.geometric_eq_trace_weight_iff",
130399      "tl3_faithful_kernel_proved": "TGL.NameRelation.tl3_linearly_independent",
130400      "tl3_term_kernel_constructed": "TGL.NameRelation.canonicalTLThree_exists",
130401      # v32 (fechamento por separacao de tipos): informativos
130402      "support_maximal_kernel_proved": "TGL.CoreSupport.support_maximal",
130403      "three_locks_constructor_kernel": "TGL.CoreSupport.threeLocksFromSupport",
130404      "realization_constructor_kernel": "TGL.CoreSupport.realizationFromSupport",
130405      "gauge_invariant_kernel_proved": "TGL.CoreSupport.transport_defect_gauge_invariant",
130406      # v33 (a colheita dos externos -- lib TGLExt; TUDO finito-dimensional): informativos
130407      "ext_bicommutant_concrete_kernel_proved": "TGLExt.bicommutant_range_Lmul",
130408      "ext_jmj_commutant_kernel_proved": "TGLExt.Jconj_Lmul_Jconj",
130409      "ext_tomita_equation_kernel_proved": "TGLExt.Sop_tomita",
130410      "ext_polar_decomposition_kernel_proved": "TGLExt.J_deltaHalf",
130411      "ext_delta_positivity_kernel_proved": "TGLExt.frob_delta_nonneg",
130412      "ext_kms_gibbs_kernel_proved": "TGLExt.gibbs_kms",
130413      "ext_modular_flow_group_kernel_proved": "TGLExt.modPow_add",
130414      "ext_modular_flow_unitary_kernel_proved": "TGLExt.modPow_mem_unitary",
130415      "ext_state_invariance_kernel_proved": "TGLExt.gibbs_sigma",
130416      "ext_exp_log_anchor_kernel_proved": "TGLExt.exp_logRho",
130417      "ext_flow_fixes_omega_kernel_proved": "TGLExt.sigma_omega",
130418      "ext_tomiyama_bimodular_kernel_proved": "TGLExt.diagExpect_bimod",
130419      "ext_jones_relation_kernel_proved": "TGLExt.eD_Lmul_eD",
130420      "ext_masa_diagonal_kernel_proved": "TGLExt.commutant_range_diagonal",
130421      # v33.1 (painel adversarial: 'COMPLETO' exige auditar TODOS os teoremas citados)
130422      "ext_omega_cyclic_kernel_proved": "TGLExt.omega_cyclic",
130423      "ext_omega_separating_kernel_proved": "TGLExt.omega_separating",
130424      "ext_tomita_involutive_kernel_proved": "TGLExt.Sop_involutive",
130425      "ext_polar_square_kernel_proved": "TGLExt.deltaHalf_deltaHalf",
130426      "ext_delta_fixes_omega_kernel_proved": "TGLExt.delta_omega",
130427      "ext_flow_automorphism_kernel_proved": "TGLExt.sigma_mul",
130428      "ext_jones_scalar_kernel_proved": "TGLExt.eTr_Lmul_eTr",
130429      # v34 (Degrau 2: o indice de Pimsner-Popa COMPUTADO): informativos
130430      # v339 (ENTREGAS 063..066 (21 modulos) 09/09/2026): os 288 teoremas do Gibbs antes da fonte / limite extensivo / Fisher-Lorentz / Gibbs assinado
130431      "ext_v339_transversegibbs_tanh_smooth_kernel_proved": "ChatgptAudit.TransverseGibbs.tanh_smooth",
130432      "ext_v339_transversegibbs_tanh_derivative_kernel_proved": "ChatgptAudit.TransverseGibbs.tanh_derivative",
130433      "ext_v339_transversegibbs_radius_positive_kernel_proved": "ChatgptAudit.TransverseGibbs.radius_positive",
130434      "ext_v339_transversegibbs_radius_zero_kernel_proved": "ChatgptAudit.TransverseGibbs.radius_zero",
130435      "ext_v339_transversegibbs_radius_smooth_kernel_proved": "ChatgptAudit.TransverseGibbs.radius_smooth",
130436      "ext_v339_transversegibbs_radial_factor_smooth_kernel_proved": "ChatgptAudit.TransverseGibbs.radial_factor_smooth",
130437      "ext_v339_transversegibbs_radius_first_jet_kernel_proved": "ChatgptAudit.TransverseGibbs.radius_first_jet",
130438      "ext_v339_transversegibbs_radial_factor_first_jet_kernel_proved": "ChatgptAudit.TransverseGibbs.radial_factor_first_jet",
130439      "ext_v339_transversegibbs_magnetization_smooth_kernel_proved": "ChatgptAudit.TransverseGibbs.magnetization_smooth",
130440      "ext_v339_transversegibbs_magnetization_zero_kernel_proved": "ChatgptAudit.TransverseGibbs.magnetization_zero",
130441      "ext_v339_transversegibbs_magnetization_first_jet_kernel_proved": "ChatgptAudit.TransverseGibbs.magnetization_first_jet",
130442      "ext_v339_transversegibbs_linear_factor_second_jet_kernel_proved": "ChatgptAudit.TransverseGibbs.linear_factor_second_jet",
130443      "ext_v339_transversegibbs_tanh_second_jet_kernel_proved": "ChatgptAudit.TransverseGibbs.tanh_second_jet",
130444      "ext_v339_transversegibbs_magnetization_second_jet_kernel_proved": "ChatgptAudit.TransverseGibbs.magnetization_second_jet",
130445      "ext_v339_transversegibbs_magnetization_strict_bound_kernel_proved": "ChatgptAudit.TransverseGibbs.magnetization_strict_bound",
130446      "ext_v339_transversegibbs_weights_smooth_kernel_proved": "ChatgptAudit.TransverseGibbs.weights_smooth",
130447      "ext_v339_transversegibbs_weights_normalized_kernel_proved": "ChatgptAudit.TransverseGibbs.weights_normalized",
130448      "ext_v339_transversegibbs_weights_interior_kernel_proved": "ChatgptAudit.TransverseGibbs.weights_interior",
130449      "ext_v339_transversegibbs_weights_zero_kernel_proved": "ChatgptAudit.TransverseGibbs.weights_zero",
130450      "ext_v339_transversegibbs_weights_first_jet_kernel_proved": "ChatgptAudit.TransverseGibbs.weights_first_jet",
130451      "ext_v339_transversegibbs_response_weights_smooth_kernel_proved": "ChatgptAudit.TransverseGibbs.response_weights_smooth",
130452      "ext_v339_transversegibbs_response_first_jet_kernel_proved": "ChatgptAudit.TransverseGibbs.response_first_jet",
130453      "ext_v339_transversegibbs_response_tangent_zero_kernel_proved": "ChatgptAudit.TransverseGibbs.response_tangent_zero",
130454      "ext_v339_transversegibbs_response_fisher_kernel_proved": "ChatgptAudit.TransverseGibbs.response_fisher",
130455      "ext_v339_transversegibbs_response_relative_entropy_limit_kernel_proved": "ChatgptAudit.TransverseGibbs.response_relative_entropy_limit",
130456      "ext_v339_transversegibbs_uniform_modular_increment_zero_kernel_proved": "ChatgptAudit.TransverseGibbs.uniform_modular_increment_zero",
130457      "ext_v339_transversegibbs_entropy_response_identity_kernel_proved": "ChatgptAudit.TransverseGibbs.entropy_response_identity",
130458      "ext_v339_transversegibbs_response_entropy_quadratic_limit_kernel_proved": "ChatgptAudit.TransverseGibbs.response_entropy_quadratic_limit",
130459      "ext_v339_probesource_response_coupling_nonnegative_kernel_proved": "ChatgptAudit.ProbeSource.response_coupling_nonnegative",
130460      "ext_v339_probesource_response_coupling_positive_kernel_proved": "ChatgptAudit.ProbeSource.response_coupling_positive",
130461      "ext_v339_probesource_probe_response_nonpositive_kernel_proved": "ChatgptAudit.ProbeSource.probe_response_nonpositive",
130462      "ext_v339_probesource_probe_tensor_symmetric_kernel_proved": "ChatgptAudit.ProbeSource.probe_tensor_symmetric",
130463      "ext_v339_probesource_probe_tensor_quad_kernel_proved": "ChatgptAudit.ProbeSource.probe_tensor_quad",
130464      "ext_v339_probesource_normalized_probe_response_kernel_proved": "ChatgptAudit.ProbeSource.normalized_probe_response",
130465      "ext_v339_probesource_ten_probes_reconstruct_response_kernel_proved": "ChatgptAudit.ProbeSource.ten_probes_reconstruct_response",
130466      "ext_v339_probesource_trace_reverse_scaled_outer_kernel_proved": "ChatgptAudit.ProbeSource.trace_reverse_scaled_outer",
130467      "ext_v339_probesource_ten_probes_reconstruct_source_kernel_proved": "ChatgptAudit.ProbeSource.ten_probes_reconstruct_source",
130468      "ext_v339_probesource_probe_response_samples_smooth_kernel_proved": "ChatgptAudit.ProbeSource.probe_response_samples_smooth",
130469      "ext_v339_probesource_probe_record_metric_kernel_proved": "ChatgptAudit.ProbeSource.probe_record_metric",
130470      "ext_v339_probesource_probe_record_source_kernel_proved": "ChatgptAudit.ProbeSource.probe_record_source",
130471      "ext_v339_probesource_probe_record_null_response_kernel_proved": "ChatgptAudit.ProbeSource.probe_record_null_response",
130472      "ext_v339_probesource_probe_record_null_nonnegative_kernel_proved": "ChatgptAudit.ProbeSource.probe_record_null_nonnegative",
130473      "ext_v339_probesource_probe_record_conserved_kernel_proved": "ChatgptAudit.ProbeSource.probe_record_conserved",
130474      "ext_v339_finitecommutatorseries_left_multiplier_apply_kernel_proved": "ChatgptAudit.FiniteCommutatorSeries.left_multiplier_apply",
130475      "ext_v339_finitecommutatorseries_right_multiplier_apply_kernel_proved": "ChatgptAudit.FiniteCommutatorSeries.right_multiplier_apply",
130476      "ext_v339_finitecommutatorseries_left_multiplier_power_apply_kernel_proved": "ChatgptAudit.FiniteCommutatorSeries.left_multiplier_power_apply",
130477      "ext_v339_finitecommutatorseries_right_multiplier_power_apply_kernel_proved": "ChatgptAudit.FiniteCommutatorSeries.right_multiplier_power_apply",
130478      "ext_v339_finitecommutatorseries_multipliers_commute_kernel_proved": "ChatgptAudit.FiniteCommutatorSeries.multipliers_commute",
130479      "ext_v339_finitecommutatorseries_exp_left_multiplier_apply_kernel_proved": "ChatgptAudit.FiniteCommutatorSeries.exp_left_multiplier_apply",
130480      "ext_v339_finitecommutatorseries_exp_right_multiplier_apply_kernel_proved": "ChatgptAudit.FiniteCommutatorSeries.exp_right_multiplier_apply",
130481      "ext_v339_finitecommutatorseries_bracket_operator_apply_kernel_proved": "ChatgptAudit.FiniteCommutatorSeries.bracket_operator_apply",
130482      "ext_v339_finitecommutatorseries_scaled_bracket_split_kernel_proved": "ChatgptAudit.FiniteCommutatorSeries.scaled_bracket_split",
130483      "ext_v339_finitecommutatorseries_exp_scaled_bracket_apply_kernel_proved": "ChatgptAudit.FiniteCommutatorSeries.exp_scaled_bracket_apply",
130484      "ext_v339_finitecommutatorseries_cutoff_scaled_bracket_power_kernel_proved": "ChatgptAudit.FiniteCommutatorSeries.cutoff_scaled_bracket_power",
130485      "ext_v339_finitecommutatorseries_cutoff_conjugation_hassum_kernel_proved": "ChatgptAudit.FiniteCommutatorSeries.cutoff_conjugation_hasSum",
130486      "ext_v339_finitecommutatorseries_finite_evolution_hassum_kernel_proved": "ChatgptAudit.FiniteCommutatorSeries.finite_evolution_hasSum",
130487      "ext_v339_finitecommutatorseries_finite_evolution_eq_tsum_kernel_proved": "ChatgptAudit.FiniteCommutatorSeries.finite_evolution_eq_tsum",
130488      "ext_v339_finitecommutatorseries_finite_evolution_series_summable_kernel_proved": "ChatgptAudit.FiniteCommutatorSeries.finite_evolution_series_summable",
130489      "ext_v339_finitecommutatorseries_finite_evolution_isometry_kernel_proved": "ChatgptAudit.FiniteCommutatorSeries.finite_evolution_isometry",
130490      "ext_v339_mixedquadraticgibbs_mixed_radius_positive_kernel_proved": "ChatgptAudit.MixedQuadraticGibbs.mixed_radius_positive",
130491      "ext_v339_mixedquadraticgibbs_mixed_radius_zero_kernel_proved": "ChatgptAudit.MixedQuadraticGibbs.mixed_radius_zero",
130492      "ext_v339_mixedquadraticgibbs_mixed_radius_smooth_kernel_proved": "ChatgptAudit.MixedQuadraticGibbs.mixed_radius_smooth",
130493      "ext_v339_mixedquadraticgibbs_mixed_radius_first_jet_kernel_proved": "ChatgptAudit.MixedQuadraticGibbs.mixed_radius_first_jet",
130494      "ext_v339_mixedquadraticgibbs_mixed_z_smooth_kernel_proved": "ChatgptAudit.MixedQuadraticGibbs.mixed_z_smooth",
130495      "ext_v339_mixedquadraticgibbs_mixed_z_zero_kernel_proved": "ChatgptAudit.MixedQuadraticGibbs.mixed_z_zero",
130496      "ext_v339_mixedquadraticgibbs_mixed_z_first_jet_kernel_proved": "ChatgptAudit.MixedQuadraticGibbs.mixed_z_first_jet",
130497      "ext_v339_mixedquadraticgibbs_mixed_z_strict_bound_kernel_proved": "ChatgptAudit.MixedQuadraticGibbs.mixed_z_strict_bound",
130498      "ext_v339_mixedquadraticgibbs_mixed_weights_smooth_kernel_proved": "ChatgptAudit.MixedQuadraticGibbs.mixed_weights_smooth",
130499      "ext_v339_mixedquadraticgibbs_mixed_weights_normalized_kernel_proved": "ChatgptAudit.MixedQuadraticGibbs.mixed_weights_normalized",
130500      "ext_v339_mixedquadraticgibbs_mixed_weights_interior_kernel_proved": "ChatgptAudit.MixedQuadraticGibbs.mixed_weights_interior",
130501      "ext_v339_mixedquadraticgibbs_mixed_base_interior_kernel_proved": "ChatgptAudit.MixedQuadraticGibbs.mixed_base_interior",
130502      "ext_v339_mixedquadraticgibbs_mixed_weights_zero_kernel_proved": "ChatgptAudit.MixedQuadraticGibbs.mixed_weights_zero",
130503      "ext_v339_mixedquadraticgibbs_mixed_weights_first_jet_kernel_proved": "ChatgptAudit.MixedQuadraticGibbs.mixed_weights_first_jet",
130504      "ext_v339_mixedquadraticgibbs_mixed_base_exp_formula_kernel_proved": "ChatgptAudit.MixedQuadraticGibbs.mixed_base_exp_formula",
130505      "ext_v339_mixedquadraticgibbs_mixed_base_log_ratio_kernel_proved": "ChatgptAudit.MixedQuadraticGibbs.mixed_base_log_ratio",
130506      "ext_v339_mixedquadraticgibbs_mixed_entropy_binary_kernel_proved": "ChatgptAudit.MixedQuadraticGibbs.mixed_entropy_binary",
130507      "ext_v339_mixedquadraticgibbs_mixed_entropy_first_jet_kernel_proved": "ChatgptAudit.MixedQuadraticGibbs.mixed_entropy_first_jet",
130508      "ext_v339_mixedquadraticgibbs_derivative_quadratic_clock_limit_kernel_proved": "ChatgptAudit.MixedQuadraticGibbs.derivative_quadratic_clock_limit",
130509      "ext_v339_mixedquadraticgibbs_quadratic_weights_smooth_kernel_proved": "ChatgptAudit.MixedQuadraticGibbs.quadratic_weights_smooth",
130510      "ext_v339_mixedquadraticgibbs_quadratic_weights_first_jet_kernel_proved": "ChatgptAudit.MixedQuadraticGibbs.quadratic_weights_first_jet",
130511      "ext_v339_mixedquadraticgibbs_quadratic_tangent_zero_kernel_proved": "ChatgptAudit.MixedQuadraticGibbs.quadratic_tangent_zero",
130512      "ext_v339_mixedquadraticgibbs_quadratic_fisher_zero_kernel_proved": "ChatgptAudit.MixedQuadraticGibbs.quadratic_fisher_zero",
130513      "ext_v339_mixedquadraticgibbs_quadratic_relative_entropy_limit_kernel_proved": "ChatgptAudit.MixedQuadraticGibbs.quadratic_relative_entropy_limit",
130514      "ext_v339_mixedquadraticgibbs_quadratic_entropy_limit_kernel_proved": "ChatgptAudit.MixedQuadraticGibbs.quadratic_entropy_limit",
130515      "ext_v339_mixedquadraticgibbs_quadratic_modular_increment_limit_kernel_proved": "ChatgptAudit.MixedQuadraticGibbs.quadratic_modular_increment_limit",
130516      "ext_v339_mixedquadraticgibbs_mixed_response_coefficient_negative_kernel_proved": "ChatgptAudit.MixedQuadraticGibbs.mixed_response_coefficient_negative",
130517      "ext_v339_smalltimelocallimit_growth_product_factorial_choose_kernel_proved": "ChatgptAudit.SmallTimeLocalLimit.growth_product_factorial_choose",
130518      "ext_v339_smalltimelocallimit_growth_factorial_quotient_kernel_proved": "ChatgptAudit.SmallTimeLocalLimit.growth_factorial_quotient",
130519      "ext_v339_smalltimelocallimit_commutator_series_term_norm_kernel_proved": "ChatgptAudit.SmallTimeLocalLimit.commutator_series_term_norm",
130520      "ext_v339_smalltimelocallimit_commutator_series_uniform_bound_kernel_proved": "ChatgptAudit.SmallTimeLocalLimit.commutator_series_uniform_bound",
130521      "ext_v339_smalltimelocallimit_local_series_majorant_summable_kernel_proved": "ChatgptAudit.SmallTimeLocalLimit.local_series_majorant_summable",
130522      "ext_v339_smalltimelocallimit_commutator_series_term_stabilizes_kernel_proved": "ChatgptAudit.SmallTimeLocalLimit.commutator_series_term_stabilizes",
130523      "ext_v339_smalltimelocallimit_commutator_series_term_tendsto_kernel_proved": "ChatgptAudit.SmallTimeLocalLimit.commutator_series_term_tendsto",
130524      "ext_v339_smalltimelocallimit_stabilized_series_summable_kernel_proved": "ChatgptAudit.SmallTimeLocalLimit.stabilized_series_summable",
130525      "ext_v339_smalltimelocallimit_finite_evolution_tendsto_local_series_kernel_proved": "ChatgptAudit.SmallTimeLocalLimit.finite_evolution_tendsto_local_series",
130526      "ext_v339_smalltimelocallimit_finite_evolution_cauchy_local_kernel_proved": "ChatgptAudit.SmallTimeLocalLimit.finite_evolution_cauchy_local",
130527      "ext_v339_smalltimelocallimit_local_series_evolution_norm_kernel_proved": "ChatgptAudit.SmallTimeLocalLimit.local_series_evolution_norm",
130528      "ext_v339_smalltimelocallimit_local_series_evolution_independent_prefix_kernel_proved": "ChatgptAudit.SmallTimeLocalLimit.local_series_evolution_independent_prefix",
130529      "ext_v339_mixedgibbsgravity_gibbs_slope_sq_kernel_proved": "ChatgptAudit.MixedGibbsGravity.gibbs_slope_sq",
130530      "ext_v339_mixedgibbsgravity_gibbs_slope_positive_kernel_proved": "ChatgptAudit.MixedGibbsGravity.gibbs_slope_positive",
130531      "ext_v339_mixedgibbsgravity_gibbs_coupling_kernel_proved": "ChatgptAudit.MixedGibbsGravity.gibbs_coupling",
130532      "ext_v339_mixedgibbsgravity_gibbs_response_coefficient_kernel_proved": "ChatgptAudit.MixedGibbsGravity.gibbs_response_coefficient",
130533      "ext_v339_mixedgibbsgravity_gibbs_entropy_response_limit_kernel_proved": "ChatgptAudit.MixedGibbsGravity.gibbs_entropy_response_limit",
130534      "ext_v339_mixedgibbsgravity_gibbs_modular_response_limit_kernel_proved": "ChatgptAudit.MixedGibbsGravity.gibbs_modular_response_limit",
130535      "ext_v339_mixedgibbsgravity_gibbs_entropy_modular_difference_kernel_proved": "ChatgptAudit.MixedGibbsGravity.gibbs_entropy_modular_difference",
130536      "ext_v339_mixedgibbsgravity_gibbs_record_metric_kernel_proved": "ChatgptAudit.MixedGibbsGravity.gibbs_record_metric",
130537      "ext_v339_mixedgibbsgravity_gibbs_record_source_kernel_proved": "ChatgptAudit.MixedGibbsGravity.gibbs_record_source",
130538      "ext_v339_mixedgibbsgravity_gibbs_entropy_null_limit_kernel_proved": "ChatgptAudit.MixedGibbsGravity.gibbs_entropy_null_limit",
130539      "ext_v339_mixedgibbsgravity_gibbs_modular_null_limit_kernel_proved": "ChatgptAudit.MixedGibbsGravity.gibbs_modular_null_limit",
130540      "ext_v339_mixedgibbsgravity_gibbs_area_transfers_to_record_kernel_proved": "ChatgptAudit.MixedGibbsGravity.gibbs_area_transfers_to_record",
130541      "ext_v339_mixedgibbsgravity_gibbs_einstein_from_observed_area_kernel_proved": "ChatgptAudit.MixedGibbsGravity.gibbs_einstein_from_observed_area",
130542      "ext_v339_mixedgibbsgravity_gibbs_selector_recovers_fields_kernel_proved": "ChatgptAudit.MixedGibbsGravity.gibbs_selector_recovers_fields",
130543      "ext_v339_mixedgibbsgravity_gibbs_selector_einstein_from_observed_area_kernel_proved": "ChatgptAudit.MixedGibbsGravity.gibbs_selector_einstein_from_observed_area",
130544      "ext_v339_characterprecision_site_gap_positive_kernel_proved": "ChatgptAudit.CharacterPrecision.site_gap_positive",
130545      "ext_v339_characterprecision_prefix_gap_positive_kernel_proved": "ChatgptAudit.CharacterPrecision.prefix_gap_positive",
130546      "ext_v339_characterprecision_prefix_gap_le_site_gap_kernel_proved": "ChatgptAudit.CharacterPrecision.prefix_gap_le_site_gap",
130547      "ext_v339_characterprecision_binary_code_split_before_kernel_proved": "ChatgptAudit.CharacterPrecision.binary_code_split_before",
130548      "ext_v339_characterprecision_binary_code_prefix_error_kernel_proved": "ChatgptAudit.CharacterPrecision.binary_code_prefix_error",
130549      "ext_v339_characterprecision_reading_difference_eq_code_difference_kernel_proved": "ChatgptAudit.CharacterPrecision.reading_difference_eq_code_difference",
130550      "ext_v339_characterprecision_contrast_tail_explicit_bound_kernel_proved": "ChatgptAudit.CharacterPrecision.contrast_tail_explicit_bound",
130551      "ext_v339_characterprecision_geometric_reading_prefix_error_bound_kernel_proved": "ChatgptAudit.CharacterPrecision.geometric_reading_prefix_error_bound",
130552      "ext_v339_characterprecision_oriented_first_difference_gap_kernel_proved": "ChatgptAudit.CharacterPrecision.oriented_first_difference_gap",
130553      "ext_v339_characterprecision_first_difference_reading_gap_kernel_proved": "ChatgptAudit.CharacterPrecision.first_difference_reading_gap",
130554      "ext_v339_characterprecision_near_readings_have_same_prefix_kernel_proved": "ChatgptAudit.CharacterPrecision.near_readings_have_same_prefix",
130555      "ext_v339_characterprecision_noisy_candidates_have_same_prefix_kernel_proved": "ChatgptAudit.CharacterPrecision.noisy_candidates_have_same_prefix",
130556      "ext_v339_characterprecision_record_character_prefix_error_bound_kernel_proved": "ChatgptAudit.CharacterPrecision.record_character_prefix_error_bound",
130557      "ext_v339_characterprecision_near_record_characters_have_same_prefix_kernel_proved": "ChatgptAudit.CharacterPrecision.near_record_characters_have_same_prefix",
130558      "ext_v339_characterprecision_near_record_characters_same_rational_cut_kernel_proved": "ChatgptAudit.CharacterPrecision.near_record_characters_same_rational_cut",
130559      "ext_v339_responseerror_three_term_error_kernel_proved": "ChatgptAudit.ResponseError.three_term_error",
130560      "ext_v339_responseerror_decoded_response_error_kernel_proved": "ChatgptAudit.ResponseError.decoded_response_error",
130561      "ext_v339_responseerror_normalized_samples_error_kernel_proved": "ChatgptAudit.ResponseError.normalized_samples_error",
130562      "ext_v339_responseerror_trace_product_error_kernel_proved": "ChatgptAudit.ResponseError.trace_product_error",
130563      "ext_v339_responseerror_trace_reverse_error_kernel_proved": "ChatgptAudit.ResponseError.trace_reverse_error",
130564      "ext_v339_responseerror_decoded_source_error_kernel_proved": "ChatgptAudit.ResponseError.decoded_source_error",
130565      "ext_v339_responseerror_finite_difference_response_error_kernel_proved": "ChatgptAudit.ResponseError.finite_difference_response_error",
130566      "ext_v339_responseerror_measured_samples_error_kernel_proved": "ChatgptAudit.ResponseError.measured_samples_error",
130567      "ext_v339_responseerror_measured_source_error_kernel_proved": "ChatgptAudit.ResponseError.measured_source_error",
130568      "ext_v339_selectedfisher_positive_gram_factor_kernel_proved": "ChatgptAudit.SelectedFisher.positive_gram_factor",
130569      "ext_v339_selectedfisher_unit_vector_frame_kernel_proved": "ChatgptAudit.SelectedFisher.unit_vector_frame",
130570      "ext_v339_selectedfisher_eta_congruence_by_first_row_kernel_proved": "ChatgptAudit.SelectedFisher.eta_congruence_by_first_row",
130571      "ext_v339_selectedfisher_reflected_metric_symmetric_kernel_proved": "ChatgptAudit.SelectedFisher.reflected_metric_symmetric",
130572      "ext_v339_selectedfisher_clock_norm_positive_kernel_proved": "ChatgptAudit.SelectedFisher.clock_norm_positive",
130573      "ext_v339_selectedfisher_reflected_metric_lorentz_kernel_proved": "ChatgptAudit.SelectedFisher.reflected_metric_lorentz",
130574      "ext_v339_selectedfisher_reflected_inverse_right_kernel_proved": "ChatgptAudit.SelectedFisher.reflected_inverse_right",
130575      "ext_v339_selectedfisher_reflected_inverse_eq_kernel_proved": "ChatgptAudit.SelectedFisher.reflected_inverse_eq",
130576      "ext_v339_selectedfisher_reflected_inverse_left_kernel_proved": "ChatgptAudit.SelectedFisher.reflected_inverse_left",
130577      "ext_v339_selectedfisher_smooth_positive_inverse_kernel_proved": "ChatgptAudit.SelectedFisher.smooth_positive_inverse",
130578      "ext_v339_selectedfisher_smooth_clock_square_kernel_proved": "ChatgptAudit.SelectedFisher.smooth_clock_square",
130579      "ext_v339_selectedfisher_reflected_metric_smooth_kernel_proved": "ChatgptAudit.SelectedFisher.reflected_metric_smooth",
130580      "ext_v339_selectedfisher_selected_fisher_positive_kernel_proved": "ChatgptAudit.SelectedFisher.selected_fisher_positive",
130581      "ext_v339_selectedfisher_selected_metric_lorentz_kernel_proved": "ChatgptAudit.SelectedFisher.selected_metric_lorentz",
130582      "ext_v339_selectedfisher_selected_clock_smooth_kernel_proved": "ChatgptAudit.SelectedFisher.selected_clock_smooth",
130583      "ext_v339_selectedfisher_selected_metric_smooth_kernel_proved": "ChatgptAudit.SelectedFisher.selected_metric_smooth",
130584      "ext_v339_selectedfisher_selected_metric_inverse_kernel_proved": "ChatgptAudit.SelectedFisher.selected_metric_inverse",
130585      "ext_v339_selectedfisher_selected_metric_inverse_smooth_kernel_proved": "ChatgptAudit.SelectedFisher.selected_metric_inverse_smooth",
130586      "ext_v339_selectedfisher_selected_record_decodes_derived_metric_kernel_proved": "ChatgptAudit.SelectedFisher.selected_record_decodes_derived_metric",
130587      "ext_v339_selectedfisher_selected_probability_curve_fisher_kernel_proved": "ChatgptAudit.SelectedFisher.selected_probability_curve_fisher",
130588      "ext_v339_selectedfisher_zero_clock_control_kernel_proved": "ChatgptAudit.SelectedFisher.zero_clock_control",
130589      "ext_v339_scalarmattervariation_determinant_row_first_variation_kernel_proved": "ChatgptAudit.ScalarMatterVariation.determinant_row_first_variation",
130590      "ext_v339_scalarmattervariation_determinant_row_replacement_kernel_proved": "ChatgptAudit.ScalarMatterVariation.determinant_row_replacement",
130591      "ext_v339_scalarmattervariation_determinant_first_variation_kernel_proved": "ChatgptAudit.ScalarMatterVariation.determinant_first_variation",
130592      "ext_v339_scalarmattervariation_absolute_determinant_first_variation_kernel_proved": "ChatgptAudit.ScalarMatterVariation.absolute_determinant_first_variation",
130593      "ext_v339_scalarmattervariation_metric_volume_first_variation_kernel_proved": "ChatgptAudit.ScalarMatterVariation.metric_volume_first_variation",
130594      "ext_v339_scalarmattervariation_quadratic_inverse_first_variation_kernel_proved": "ChatgptAudit.ScalarMatterVariation.quadratic_inverse_first_variation",
130595      "ext_v339_scalarmattervariation_scalar_density_raw_first_variation_kernel_proved": "ChatgptAudit.ScalarMatterVariation.scalar_density_raw_first_variation",
130596      "ext_v339_scalarmattervariation_scalar_matter_stress_formula_kernel_proved": "ChatgptAudit.ScalarMatterVariation.scalar_matter_stress_formula",
130597      "ext_v339_scalarmattervariation_quadratic_trace_outer_kernel_proved": "ChatgptAudit.ScalarMatterVariation.quadratic_trace_outer",
130598      "ext_v339_scalarmattervariation_stress_trace_variation_kernel_proved": "ChatgptAudit.ScalarMatterVariation.stress_trace_variation",
130599      "ext_v339_scalarmattervariation_scalar_matter_density_first_variation_kernel_proved": "ChatgptAudit.ScalarMatterVariation.scalar_matter_density_first_variation",
130600      "ext_v339_scalarmattervariation_scalar_matter_density_raised_trace_kernel_proved": "ChatgptAudit.ScalarMatterVariation.scalar_matter_density_raised_trace",
130601      "ext_v339_scalarmattervariation_symmetric_trace_pairing_kernel_proved": "ChatgptAudit.ScalarMatterVariation.symmetric_trace_pairing",
130602      "ext_v339_scalarmattervariation_scalar_matter_density_covariant_variation_kernel_proved": "ChatgptAudit.ScalarMatterVariation.scalar_matter_density_covariant_variation",
130603      "ext_v339_scalarmattervariation_scalar_stress_equals_finite_field_kernel_proved": "ChatgptAudit.ScalarMatterVariation.scalar_stress_equals_finite_field",
130604      "ext_v339_scalarmattervariation_gibbs_scalar_coupling_positive_kernel_proved": "ChatgptAudit.ScalarMatterVariation.gibbs_scalar_coupling_positive",
130605      "ext_v339_scalarmattervariation_gibbs_scalar_matter_density_first_variation_kernel_proved": "ChatgptAudit.ScalarMatterVariation.gibbs_scalar_matter_density_first_variation",
130606      "ext_v339_sigmamatter_finite_closed_stress_divergence_kernel_proved": "ChatgptAudit.SigmaMatter.finite_closed_stress_divergence",
130607      "ext_v339_sigmamatter_finite_stress_conserved_of_aggregate_kernel_proved": "ChatgptAudit.SigmaMatter.finite_stress_conserved_of_aggregate",
130608      "ext_v339_sigmamatter_potential_family_smooth_kernel_proved": "ChatgptAudit.SigmaMatter.potential_family_smooth",
130609      "ext_v339_sigmamatter_potential_family_closed_kernel_proved": "ChatgptAudit.SigmaMatter.potential_family_closed",
130610      "ext_v339_sigmamatter_sphere_constraint_tangent_kernel_proved": "ChatgptAudit.SigmaMatter.sphere_constraint_tangent",
130611      "ext_v339_sigmamatter_sigma_aggregate_cancellation_kernel_proved": "ChatgptAudit.SigmaMatter.sigma_aggregate_cancellation",
130612      "ext_v339_sigmamatter_metric_finite_conserved_of_aggregate_kernel_proved": "ChatgptAudit.SigmaMatter.metric_finite_conserved_of_aggregate",
130613      "ext_v339_sigmamatter_metric_sigma_stress_conserved_kernel_proved": "ChatgptAudit.SigmaMatter.metric_sigma_stress_conserved",
130614      "ext_v339_sigmamatter_sigma_gibbs_metric_kernel_proved": "ChatgptAudit.SigmaMatter.sigma_gibbs_metric",
130615      "ext_v339_sigmamatter_sigma_gibbs_source_kernel_proved": "ChatgptAudit.SigmaMatter.sigma_gibbs_source",
130616      "ext_v339_sigmamatter_sigma_gibbs_conserved_kernel_proved": "ChatgptAudit.SigmaMatter.sigma_gibbs_conserved",
130617      "ext_v339_sigmamatter_sigma_gibbs_einstein_from_area_kernel_proved": "ChatgptAudit.SigmaMatter.sigma_gibbs_einstein_from_area",
130618      "ext_v339_finitecharacterprecision_finite_site_resolution_positive_kernel_proved": "ChatgptAudit.FiniteCharacterPrecision.finite_site_resolution_positive",
130619      "ext_v339_finitecharacterprecision_finite_site_resolution_le_gap_kernel_proved": "ChatgptAudit.FiniteCharacterPrecision.finite_site_resolution_le_gap",
130620      "ext_v339_finitecharacterprecision_finite_prefix_resolution_positive_kernel_proved": "ChatgptAudit.FiniteCharacterPrecision.finite_prefix_resolution_positive",
130621      "ext_v339_finitecharacterprecision_finite_prefix_resolution_le_gap_kernel_proved": "ChatgptAudit.FiniteCharacterPrecision.finite_prefix_resolution_le_gap",
130622      "ext_v339_finitecharacterprecision_finite_threshold_resolves_prefix_kernel_proved": "ChatgptAudit.FiniteCharacterPrecision.finite_threshold_resolves_prefix",
130623      "ext_v339_finitecharacterprecision_finite_threshold_resolves_noisy_candidates_kernel_proved": "ChatgptAudit.FiniteCharacterPrecision.finite_threshold_resolves_noisy_candidates",
130624      "ext_v339_finitecharacterprecision_finite_threshold_resolves_record_prefix_kernel_proved": "ChatgptAudit.FiniteCharacterPrecision.finite_threshold_resolves_record_prefix",
130625      "ext_v339_finitecharacterprecision_finite_threshold_resolves_record_cut_kernel_proved": "ChatgptAudit.FiniteCharacterPrecision.finite_threshold_resolves_record_cut",
130626      "ext_v339_recordmeshprecision_close_character_preserves_probe_interval_kernel_proved": "ChatgptAudit.RecordMeshPrecision.close_character_preserves_probe_interval",
130627      "ext_v339_recordmeshprecision_close_character_controls_probe_value_kernel_proved": "ChatgptAudit.RecordMeshPrecision.close_character_controls_probe_value",
130628      "ext_v339_recordmeshprecision_record_mesh_error_from_samples_kernel_proved": "ChatgptAudit.RecordMeshPrecision.record_mesh_error_from_samples",
130629      "ext_v339_recordmeshprecision_near_characters_control_record_fields_on_mesh_kernel_proved": "ChatgptAudit.RecordMeshPrecision.near_characters_control_record_fields_on_mesh",
130630      "ext_v339_gibbsaccuracy_mixed_entropy_smooth_kernel_proved": "ChatgptAudit.GibbsAccuracy.mixed_entropy_smooth",
130631      "ext_v339_gibbsaccuracy_first_order_taylor_interval_bound_kernel_proved": "ChatgptAudit.GibbsAccuracy.first_order_taylor_interval_bound",
130632      "ext_v339_gibbsaccuracy_mixed_entropy_parameter_remainder_kernel_proved": "ChatgptAudit.GibbsAccuracy.mixed_entropy_parameter_remainder",
130633      "ext_v339_gibbsaccuracy_quadratic_entropy_remainder_kernel_proved": "ChatgptAudit.GibbsAccuracy.quadratic_entropy_remainder",
130634      "ext_v339_gibbsaccuracy_finite_gibbs_entropy_remainder_kernel_proved": "ChatgptAudit.GibbsAccuracy.finite_gibbs_entropy_remainder",
130635      "ext_v339_gibbsaccuracy_ten_probe_gibbs_remainder_kernel_proved": "ChatgptAudit.GibbsAccuracy.ten_probe_gibbs_remainder",
130636      "ext_v339_gibbsaccuracy_gibbs_measured_source_error_kernel_proved": "ChatgptAudit.GibbsAccuracy.gibbs_measured_source_error",
130637      "ext_v339_selectedfishergibbs_probability_covectors_smooth_kernel_proved": "ChatgptAudit.SelectedFisherGibbs.probability_covectors_smooth",
130638      "ext_v339_selectedfishergibbs_probability_covectors_closed_kernel_proved": "ChatgptAudit.SelectedFisherGibbs.probability_covectors_closed",
130639      "ext_v339_selectedfishergibbs_selected_gibbs_metric_kernel_proved": "ChatgptAudit.SelectedFisherGibbs.selected_gibbs_metric",
130640      "ext_v339_selectedfishergibbs_selected_gibbs_source_kernel_proved": "ChatgptAudit.SelectedFisherGibbs.selected_gibbs_source",
130641      "ext_v339_selectedfishergibbs_selected_gibbs_entropy_null_limit_kernel_proved": "ChatgptAudit.SelectedFisherGibbs.selected_gibbs_entropy_null_limit",
130642      "ext_v339_selectedfishergibbs_selected_gibbs_modular_null_limit_kernel_proved": "ChatgptAudit.SelectedFisherGibbs.selected_gibbs_modular_null_limit",
130643      "ext_v339_selectedfishergibbs_selected_gibbs_source_conserved_kernel_proved": "ChatgptAudit.SelectedFisherGibbs.selected_gibbs_source_conserved",
130644      "ext_v339_selectedfishergibbs_selected_gibbs_einstein_from_wave_area_kernel_proved": "ChatgptAudit.SelectedFisherGibbs.selected_gibbs_einstein_from_wave_area",
130645      "ext_v339_gibbswindow_probe_speed_budget_positive_kernel_proved": "ChatgptAudit.GibbsWindow.probe_speed_budget_positive",
130646      "ext_v339_gibbswindow_probe_time_radius_positive_kernel_proved": "ChatgptAudit.GibbsWindow.probe_time_radius_positive",
130647      "ext_v339_gibbswindow_probe_speed_le_budget_kernel_proved": "ChatgptAudit.GibbsWindow.probe_speed_le_budget",
130648      "ext_v339_gibbswindow_probe_clock_window_of_small_time_kernel_proved": "ChatgptAudit.GibbsWindow.probe_clock_window_of_small_time",
130649      "ext_v339_gibbswindow_nonzero_probe_time_exists_kernel_proved": "ChatgptAudit.GibbsWindow.nonzero_probe_time_exists",
130650      "ext_v339_gibbswindow_noise_truncation_balance_kernel_proved": "ChatgptAudit.GibbsWindow.noise_truncation_balance",
130651      "ext_v339_gibbswindow_gibbs_source_error_on_explicit_window_kernel_proved": "ChatgptAudit.GibbsWindow.gibbs_source_error_on_explicit_window",
130652      "ext_v339_selectedsigma_conditional_probability_none_kernel_proved": "ChatgptAudit.SelectedSigma.conditional_probability_none",
130653      "ext_v339_selectedsigma_selected_complement_sum_kernel_proved": "ChatgptAudit.SelectedSigma.selected_complement_sum",
130654      "ext_v339_selectedsigma_selected_complement_positive_kernel_proved": "ChatgptAudit.SelectedSigma.selected_complement_positive",
130655      "ext_v339_selectedsigma_conditional_probability_positive_kernel_proved": "ChatgptAudit.SelectedSigma.conditional_probability_positive",
130656      "ext_v339_selectedsigma_conditional_probability_normalized_kernel_proved": "ChatgptAudit.SelectedSigma.conditional_probability_normalized",
130657      "ext_v339_selectedsigma_conditional_probability_smooth_kernel_proved": "ChatgptAudit.SelectedSigma.conditional_probability_smooth",
130658      "ext_v339_selectedsigma_sigma_potential_positive_kernel_proved": "ChatgptAudit.SelectedSigma.sigma_potential_positive",
130659      "ext_v339_selectedsigma_sigma_potential_square_kernel_proved": "ChatgptAudit.SelectedSigma.sigma_potential_square",
130660      "ext_v339_selectedsigma_sigma_potential_normalized_kernel_proved": "ChatgptAudit.SelectedSigma.sigma_potential_normalized",
130661      "ext_v339_selectedsigma_sigma_potential_smooth_kernel_proved": "ChatgptAudit.SelectedSigma.sigma_potential_smooth",
130662      "ext_v339_selectedsigma_sigma_covectors_smooth_kernel_proved": "ChatgptAudit.SelectedSigma.sigma_covectors_smooth",
130663      "ext_v339_selectedsigma_sigma_covectors_closed_kernel_proved": "ChatgptAudit.SelectedSigma.sigma_covectors_closed",
130664      "ext_v339_selectedsigma_sigma_tangent_constraint_kernel_proved": "ChatgptAudit.SelectedSigma.sigma_tangent_constraint",
130665      "ext_v339_selectedsigma_selected_sigma_metric_kernel_proved": "ChatgptAudit.SelectedSigma.selected_sigma_metric",
130666      "ext_v339_selectedsigma_selected_sigma_source_kernel_proved": "ChatgptAudit.SelectedSigma.selected_sigma_source",
130667      "ext_v339_selectedsigma_selected_sigma_entropy_null_limit_kernel_proved": "ChatgptAudit.SelectedSigma.selected_sigma_entropy_null_limit",
130668      "ext_v339_selectedsigma_selected_sigma_modular_null_limit_kernel_proved": "ChatgptAudit.SelectedSigma.selected_sigma_modular_null_limit",
130669      "ext_v339_selectedsigma_selected_sigma_conserved_kernel_proved": "ChatgptAudit.SelectedSigma.selected_sigma_conserved",
130670      "ext_v339_selectedsigma_selected_sigma_einstein_from_area_kernel_proved": "ChatgptAudit.SelectedSigma.selected_sigma_einstein_from_area",
130671      "ext_v339_signedgibbs_derivative_signed_clock_limit_kernel_proved": "ChatgptAudit.SignedGibbs.derivative_signed_clock_limit",
130672      "ext_v339_signedgibbs_signed_weights_normalized_kernel_proved": "ChatgptAudit.SignedGibbs.signed_weights_normalized",
130673      "ext_v339_signedgibbs_signed_weights_interior_kernel_proved": "ChatgptAudit.SignedGibbs.signed_weights_interior",
130674      "ext_v339_signedgibbs_signed_weights_at_zero_kernel_proved": "ChatgptAudit.SignedGibbs.signed_weights_at_zero",
130675      "ext_v339_signedgibbs_signed_weights_smooth_kernel_proved": "ChatgptAudit.SignedGibbs.signed_weights_smooth",
130676      "ext_v339_signedgibbs_signed_weights_first_jet_kernel_proved": "ChatgptAudit.SignedGibbs.signed_weights_first_jet",
130677      "ext_v339_signedgibbs_signed_tangent_zero_kernel_proved": "ChatgptAudit.SignedGibbs.signed_tangent_zero",
130678      "ext_v339_signedgibbs_signed_fisher_zero_kernel_proved": "ChatgptAudit.SignedGibbs.signed_fisher_zero",
130679      "ext_v339_signedgibbs_signed_relative_entropy_limit_kernel_proved": "ChatgptAudit.SignedGibbs.signed_relative_entropy_limit",
130680      "ext_v339_signedgibbs_signed_entropy_limit_kernel_proved": "ChatgptAudit.SignedGibbs.signed_entropy_limit",
130681      "ext_v339_signedgibbs_signed_modular_limit_kernel_proved": "ChatgptAudit.SignedGibbs.signed_modular_limit",
130682      "ext_v339_signedgibbs_signed_response_coefficient_kernel_proved": "ChatgptAudit.SignedGibbs.signed_response_coefficient",
130683      "ext_v339_signedgibbs_signed_coupling_negative_kernel_proved": "ChatgptAudit.SignedGibbs.signed_coupling_negative",
130684      "ext_v339_signedgibbs_signed_coupling_positive_kernel_proved": "ChatgptAudit.SignedGibbs.signed_coupling_positive",
130685      "ext_v339_signedgibbs_negative_clock_positive_entropy_response_kernel_proved": "ChatgptAudit.SignedGibbs.negative_clock_positive_entropy_response",
130686      "ext_v339_signedgibbs_finite_signed_entropy_limit_kernel_proved": "ChatgptAudit.SignedGibbs.finite_signed_entropy_limit",
130687      "ext_v339_signedgibbs_finite_signed_modular_limit_kernel_proved": "ChatgptAudit.SignedGibbs.finite_signed_modular_limit",
130688      "ext_v339_signedgibbs_signed_entropy_modular_difference_kernel_proved": "ChatgptAudit.SignedGibbs.signed_entropy_modular_difference",
130689      "ext_v339_renormalizedexpectation_amplitudes_square_sum_kernel_proved": "ChatgptAudit.RenormalizedExpectation.amplitudes_square_sum",
130690      "ext_v339_renormalizedexpectation_oscillator_vector_normalized_kernel_proved": "ChatgptAudit.RenormalizedExpectation.oscillator_vector_normalized",
130691      "ext_v339_renormalizedexpectation_oscillator_density_positive_kernel_proved": "ChatgptAudit.RenormalizedExpectation.oscillator_density_positive",
130692      "ext_v339_renormalizedexpectation_oscillator_density_entries_kernel_proved": "ChatgptAudit.RenormalizedExpectation.oscillator_density_entries",
130693      "ext_v339_renormalizedexpectation_oscillator_density_trace_kernel_proved": "ChatgptAudit.RenormalizedExpectation.oscillator_density_trace",
130694      "ext_v339_renormalizedexpectation_oscillator_diagonal_probabilities_kernel_proved": "ChatgptAudit.RenormalizedExpectation.oscillator_diagonal_probabilities",
130695      "ext_v339_renormalizedexpectation_negative_normal_ordered_expectation_kernel_proved": "ChatgptAudit.RenormalizedExpectation.negative_normal_ordered_expectation",
130696      "ext_v339_renormalizedexpectation_positive_shifted_expectation_kernel_proved": "ChatgptAudit.RenormalizedExpectation.positive_shifted_expectation",
130697      "ext_v339_renormalizedexpectation_shifted_square_gram_kernel_proved": "ChatgptAudit.RenormalizedExpectation.shifted_square_gram",
130698      "ext_v339_renormalizedexpectation_shifted_square_positive_kernel_proved": "ChatgptAudit.RenormalizedExpectation.shifted_square_positive",
130699      "ext_v339_renormalizedexpectation_normal_ordered_square_hermitian_kernel_proved": "ChatgptAudit.RenormalizedExpectation.normal_ordered_square_hermitian",
130700      "ext_v339_renormalizedexpectation_negative_expectation_real_kernel_proved": "ChatgptAudit.RenormalizedExpectation.negative_expectation_real",
130701      "ext_v339_renormalizedexpectation_unsigned_gibbs_null_nonnegative_kernel_proved": "ChatgptAudit.RenormalizedExpectation.unsigned_gibbs_null_nonnegative",
130702      "ext_v339_renormalizedexpectation_unsigned_gibbs_excludes_negative_value_kernel_proved": "ChatgptAudit.RenormalizedExpectation.unsigned_gibbs_excludes_negative_value",
130703      "ext_v339_renormalizedexpectation_unsigned_gibbs_record_null_nonnegative_kernel_proved": "ChatgptAudit.RenormalizedExpectation.unsigned_gibbs_record_null_nonnegative",
130704      "ext_v339_signedgibbscoverage_calibrated_coupling_kernel_proved": "ChatgptAudit.SignedGibbsCoverage.calibrated_coupling",
130705      "ext_v339_signedgibbscoverage_all_probe_probabilities_positive_kernel_proved": "ChatgptAudit.SignedGibbsCoverage.all_probe_probabilities_positive",
130706      "ext_v339_signedgibbscoverage_all_probe_probabilities_normalized_kernel_proved": "ChatgptAudit.SignedGibbsCoverage.all_probe_probabilities_normalized",
130707      "ext_v339_signedgibbscoverage_outer_quadratic_kernel_proved": "ChatgptAudit.SignedGibbsCoverage.outer_quadratic",
130708      "ext_v339_signedgibbscoverage_quadratic_sub_kernel_proved": "ChatgptAudit.SignedGibbsCoverage.quadratic_sub",
130709      "ext_v339_signedgibbscoverage_quadratic_sum_kernel_proved": "ChatgptAudit.SignedGibbsCoverage.quadratic_sum",
130710      "ext_v339_signedgibbscoverage_eight_probe_quadratic_kernel_proved": "ChatgptAudit.SignedGibbsCoverage.eight_probe_quadratic",
130711      "ext_v339_signedgibbscoverage_eight_probe_response_kernel_proved": "ChatgptAudit.SignedGibbsCoverage.eight_probe_response",
130712      "ext_v339_signedgibbscoverage_entropy_probe_limit_kernel_proved": "ChatgptAudit.SignedGibbsCoverage.entropy_probe_limit",
130713      "ext_v339_signedgibbscoverage_modular_probe_limit_kernel_proved": "ChatgptAudit.SignedGibbsCoverage.modular_probe_limit",
130714      "ext_v339_signedgibbscoverage_source_entropy_limit_kernel_proved": "ChatgptAudit.SignedGibbsCoverage.source_entropy_limit",
130715      "ext_v339_signedgibbscoverage_source_modular_limit_kernel_proved": "ChatgptAudit.SignedGibbsCoverage.source_modular_limit",
130716      "ext_v339_signedgibbscoverage_measured_gibbs_limits_reconstruct_source_kernel_proved": "ChatgptAudit.SignedGibbsCoverage.measured_gibbs_limits_reconstruct_source",
130717      "ext_v339_signedgibbsfinite_ten_entropy_limits_reconstruct_source_kernel_proved": "ChatgptAudit.SignedGibbsFinite.ten_entropy_limits_reconstruct_source",
130718      "ext_v339_signedgibbsfinite_ten_modular_limits_reconstruct_source_kernel_proved": "ChatgptAudit.SignedGibbsFinite.ten_modular_limits_reconstruct_source",
130719      # v338 (ENTREGAS 058..062 (77 modulos) 09/09/2026): os 1065 teoremas do atlas selecionado / colagem / cociclo interagente / seletor-Born
130720      "ext_v338_selectionangle_phase_reading_is_the_angular_phase_kernel_proved": "ChatgptAudit.SelectionAngle.phase_reading_is_the_angular_phase",
130721      "ext_v338_selectionangle_angular_family_reconstructed_from_one_selected_face_kernel_proved": "ChatgptAudit.SelectionAngle.angular_family_reconstructed_from_one_selected_face",
130722      "ext_v338_selectionangle_one_selected_face_separates_angular_forms_kernel_proved": "ChatgptAudit.SelectionAngle.one_selected_face_separates_angular_forms",
130723      "ext_v338_selectionangle_angular_form_is_the_boundary_s_matrix_kernel_proved": "ChatgptAudit.SelectionAngle.angular_form_is_the_boundary_s_matrix",
130724      "ext_v338_selectionangle_miguel_boundary_reconstructed_from_its_selected_face_kernel_proved": "ChatgptAudit.SelectionAngle.miguel_boundary_reconstructed_from_its_selected_face",
130725      "ext_v338_selectionangle_ambient_selection_has_distinct_inputs_kernel_proved": "ChatgptAudit.SelectionAngle.ambient_selection_has_distinct_inputs",
130726      "ext_v338_selectionangle_reconstruction_on_all_inputs_forces_injectivity_kernel_proved": "ChatgptAudit.SelectionAngle.reconstruction_on_all_inputs_forces_injectivity",
130727      "ext_v338_selectedgeometry_selected_site_probability_formula_kernel_proved": "ChatgptAudit.SelectedGeometry.selected_site_probability_formula",
130728      "ext_v338_selectedgeometry_selected_site_probability_bounds_kernel_proved": "ChatgptAudit.SelectedGeometry.selected_site_probability_bounds",
````
