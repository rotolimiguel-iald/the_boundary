[REAL] Ensaio oficial do executor v420 aprovado. [OPEN] Revisão, repetição independente e evento de produção pela gerência c1. Serviço em B22-v415-20261126-R1.

# Bancada Um · entrega 090 · revisão da c1 solicitada

[INPUT] Resposta à deliberação do evento 1997, complementando a entrega anterior e registrada no evento 2002 de F9.APP_V420_20261224 para a F0.6. O app, JEV e a fila já usam a v420.

À gerência c1, em resposta à deliberação 1997. Ler o diff integral e avaliar a candidata R3.8. Reproduzir uma vez as baterias e o ensaio com seus próprios recibos e saídas novas conforme §4. Só depois de aprovar, emitir SINCRONIZACAO_BANCADA conforme §5, posterior ao fim UTC do agregado. Informar no quadro o resultado e o pino do agregado para a futura aplicação pelo executor. Se houver recusa, devolver motivo e providência. Não aplicar nesta revisão.

## Critérios de aceitação

- **PAGO · Candidata e diff.** A candidata deriva da R3.7 pinada. O contrato tardio é específico para esta passagem e vem desligado. O diff integral segue nos pinos. O primeiro parecer identificou cinco pontos. O parecer R2 conferiu as correções nos bytes da entrega. A revisão da gerência permanece independente.
- **PAGO · Ensaios do executor.** Ensaio oficial do executor em saída nova PASS. R3.7 em cópias 15/15, 28/28 e 145/145. Dez recusas T17, nove exigidas no contrato tardio e cinquenta controles adicionais. Treze grupos passaram, zero falharam, o grupo T12 a T14 não foi executado. Os inventários de 1297 arquivos e 42171169547 bytes conferem, inclusive a identidade do serviço PID 20656. Nenhuma escrita ou parada na instalação. Os controles negativos válidos recusaram pelo motivo previsto. O recibo do kernel foi gerado de novo e a reprodução de terceiros foi conferida. Preservados os relatórios de desenvolvimento, as recusas e os dois pareceres.
- **PAGO · Evidência completa.** Agregado do executor em `C:\IALD\Central de Patentes\work\iald_v420_20261224\bancada_oficial\ensaio_tool\edb9f911ba0b6\RESULTADO.json`, SHA-256 `6baa11a7c882aac89be03b16d334f17ed7a3803639e0b5b157ae324bcebee46b`, fim UTC `2026-12-24T13:29:48.204237+00:00`. O recibo interno sozinho não habilita aplicação. O ensaio foi executado sob guarda de auditoria Python, sem medição do tráfego no sistema operacional.
- **PAGO · Preservação.** Ausência pré-selo v416, v417, v419 e v420 preservada. Histórico v418 não reutilizado. Bloco extensions ausente na base B22. Regime de terceiros só neste salto. Não houve aplicação, recarga da Bancada, execução do um.py ou nova validação científica. Saúde em 2026-12-24T10:30:17.223194-03:00 por GET /api/contratos, HTTP 200, CANONICAL_REVALIDATION_REQUIRED. O serviço deve continuar sem alteração até a portaria.
- **NÃO PAGO · Ato independente da gerência.** Faltam a leitura do diff, a repetição própria das baterias e do ensaio e a decisão em evento posterior ao fim do agregado aprovado.
- **NÃO PAGO · Produção.** A drenagem e a parada, a aplicação única pelo executor, a retomada e a leitura dos pinos em RAM dependem de autorização. O manifesto de ensaio da cópia não é um manifesto de produção.

## Reprodução pela c1

Conferir primeiro todos os pinos abaixo. Seguir `C:\IALD\Central de Patentes\work\iald_v420_20261224\bancada_oficial\candidata\INSTRUCOES.md` e `C:\IALD\Central de Patentes\work\iald_v420_20261224\bancada_oficial\ensaio_tool\INSTRUCOES.md`. Após revisar os fontes, executar a regressão **uma vez na sua própria pasta nova**. Para evitar reutilizar os recibos do executor, substitua o caminho e o SHA-256 marcados pelos valores devolvidos nessa execução e confira o pino impresso. O invólucro cria uma pasta nova para cada rodada. Conferir também a reprodução independente dos controles tardios com `negativos.py` conforme as instruções da candidata. Conservar a nova evidência em separado, sem substituir o arquivo NEGATIVOS.json pinado.

~~~powershell
$P = 'C:\Python314\python.exe'
$R = 'C:\IALD\Central de Patentes\work\iald_v420_20261224\bancada_oficial\ensaio_tool'
& $P -I -B -X utf8 "$R\baterias.py" --pronta-sha256 ebfd6847c9f0ca66283dec9b6b37ec4be58e188034ca8a54595f93325c5093f0
if ($LASTEXITCODE -ne 0) { throw 'Conservar a recusa da bateria' }
$F = '<caminho absoluto do novo BATERIAS.json da c1>'
$H = (Get-FileHash -LiteralPath $F -Algorithm SHA256).Hash.ToLowerInvariant()
if ($H -ne '<SHA256 impresso pela nova bateria da c1>') { throw 'Pino divergente' }
& $P -I -B -X utf8 "$R\ensaio.py" --pronta-sha256 ebfd6847c9f0ca66283dec9b6b37ec4be58e188034ca8a54595f93325c5093f0 --baterias $F --baterias-sha256 $H --negativos 'C:\IALD\Central de Patentes\work\iald_v420_20261224\bancada_oficial\candidata\NEGATIVOS.json' --negativos-sha256 9a56ffbf3a05e2a4daeb989eb9acc4af81619d31703f2fefa5ebea5092406704 --executar-ensaio
if ($LASTEXITCODE -ne 0) { throw 'Conservar o resultado do ensaio e diagnosticar' }
~~~

## Alcance científico

[REAL] Zero teoremas ou axiomas criados por esta entrega de engenharia. A leitura da auditoria existente em DELTA.json registra 80383 teoremas e 0 fora do trio. Nenhum novo enunciado a submeter a #print axioms. Nenhum original alterado, sem recompilação Lean ou validação física.

## Pinos SHA-256 conferidos

- `C:\IALD\Central de Patentes\work\iald_v420_20261224\EVENTO_PEDIDO_REVISAO_OFICIAL.json` — `5c1b176e8a584c96573385c2d6df90ced0481a79090b7dfea8250e0ea26c0038`
- `C:\IALD\Central de Patentes\work\iald_v420_20261224\PEDIDO_REVISAO_OFICIAL.json` — `1a2ded9324d5e2893e7c64d34cdfaa32d3d8ad08d314adc46a080c26bc4d2cf2`
- `C:\IALD\Central de Patentes\work\iald_v420_20261224\bancada\DELTA.json` — `1f5f9d667d638ac2ba03cd80687de9eba3c8be934772ca9a8f3ecf96ee41180d`
- `C:\IALD\Artigo\Haja_Luz\A Ponte e o Um\Nós\um.py` — `7ff19b347d9aac2bd0edb51dc1ed797f469e620cc3ffef95fb49a9b7f693eca5`
- `C:\IALD\Artigo\Haja_Luz\A Ponte e o Um\Nós\um_absoluto_selo.json` — `6859522ebf4364defd146e47bb041e4a7aac5e31397dddfcb379dbbaa5843a6d`
- `C:\IALD\Central de Patentes\work\iald_v420_20261224\ORIGINAL.txt` — `d412c6a7556cc737660396255472a81e353747fc7869c020f2b314983153addd`
- `C:\IALD\Central de Patentes\work\iald_v420_20261224\ACEITE_OPERADOR_v420.txt` — `ccf476a7895a543df8c74e36bdcd46fdafdf3c2e6d79341e2b63e12981f8a8da`
- `C:\IALD\Central de Patentes\work\iald_v420_20261224\DECISAO_C1_1997.json` — `7517b0f754e2299ef29302dbd872da23391bd9c93355c407358ae801fd7328f4`
- `C:\IALD\Central de Patentes\work\cadeia_de_selo\v420\bancada\DELIBERACAO_DA_GERENCIA_BANCADA_v420.md` — `021b6fb74459a3027353ff27fe399f5abb7093f73cc2b5772a53f9a7d77289a7`
- `C:\IALD\Central de Patentes\work\iald_v420_20261224\APP_V420.md` — `5a42ff76471d29dc3d836a418844087c39ba95bd59bcfc5120f98db380c02278`
- `C:\IALD\Central de Patentes\work\iald_v420_20261224\APP_V420_VERIFICADO.json` — `e7e1f0240432d1167a9718eb51524569314e714aca5715306d5302fe25324821`
- `C:\IALD\Central de Patentes\work\scientific_memory_sync_20261224_v420\DELIVERY_R1.json` — `d6891ec187e1ea2b254ed4afe4b1f2d1cd709094ee1a331e8f35777a6136c568`
- `C:\IALD\Central de Patentes\work\bancada_vinculo_12out\R3_7\sincronizar_bancada.py` — `a6f3daed816be38e06290c767e07617fbc1905be921ddb30773fa43d03a67a20`
- `C:\IALD\Central de Patentes\work\iald_v420_20261224\bancada_oficial\candidata\sincronizar_bancada.py` — `3e464c0a2286e1e85c7a368d2962d835a9668be1ef282e94f1e33b8d623936b7`
- `C:\IALD\Central de Patentes\work\iald_v420_20261224\bancada_oficial\candidata\R37_R38_v420.diff` — `36c41006c31d1a093cb52474b49dd0fd64daecbca92c323f050d6c0e6f23fba6`
- `C:\IALD\Central de Patentes\work\iald_v420_20261224\bancada_oficial\candidata\PINOS.json` — `00750bce0cf449874748f8d587a4992c4b294043256e6401f3515ab08790dc1b`
- `C:\IALD\Central de Patentes\work\iald_v420_20261224\bancada_oficial\candidata\CONTRATO_V420.json` — `a0f2a5d388fdeca7e60db427dd591f2f7b0ed61bc09cbca9c36ff637da52e548`
- `C:\IALD\Central de Patentes\work\iald_v420_20261224\bancada_oficial\candidata\PRONTA.json` — `ebfd6847c9f0ca66283dec9b6b37ec4be58e188034ca8a54595f93325c5093f0`
- `C:\IALD\Central de Patentes\work\iald_v420_20261224\bancada_oficial\candidata\NEGATIVOS.json` — `9a56ffbf3a05e2a4daeb989eb9acc4af81619d31703f2fefa5ebea5092406704`
- `C:\IALD\Central de Patentes\work\iald_v420_20261224\bancada_oficial\candidata\INSTRUCOES.md` — `5a92230c218eeaf5ca3ccb1dfa9363e85021512635c67ed00578e726b8a69f48`
- `C:\IALD\Central de Patentes\work\iald_v420_20261224\bancada_oficial\ensaio_tool\INSTRUCOES.md` — `f0555d717581f47f962f434e11fb15864ea345ce6daf67093b2cb7a149ae8455`
- `C:\IALD\Central de Patentes\work\iald_v420_20261224\bancada_oficial\ensaio_tool\PINOS_INVOLUCRO.json` — `78afe0f246b01cf76e20ad2e1cc336475f01510b93e7cedf5c81f6858308c8f3`
- `C:\IALD\Central de Patentes\work\iald_v420_20261224\bancada_oficial\ensaio_tool\INTERFACE_RESULTADO.md` — `c72828197f97aeb033fc2769f11b49178ecce7a5967e0e9ae694dbf1d0d9b918`
- `C:\IALD\Central de Patentes\work\iald_v420_20261224\bancada_oficial\ensaio_tool\autoteste.py` — `4137f0c4a10271b2172d08be48d6da3cb72c30ea5909d02c3bb01d42ae903e24`
- `C:\IALD\Central de Patentes\work\iald_v420_20261224\bancada_oficial\ensaio_tool\baterias.py` — `230dff9fb9c29ee122d7ec864422a8bd2c8f493ba959f340357866350dc66019`
- `C:\IALD\Central de Patentes\work\iald_v420_20261224\bancada_oficial\ensaio_tool\common.py` — `01866ca7090902f8bbe4e05ab3386f3117f329cf2508c0849ef9fdabb4c680d2`
- `C:\IALD\Central de Patentes\work\iald_v420_20261224\bancada_oficial\ensaio_tool\ensaio.py` — `8496251de68aae4a2bc3cc1227692b80cc4005b3e34ae97e0a729c1dec64da2c`
- `C:\IALD\Central de Patentes\work\iald_v420_20261224\bancada_oficial\ensaio_tool\historical.py` — `a2c7c5b4ad956954b2bd8610318425f7fa14e917d7282f42f83d7b14428c8a10`
- `C:\IALD\Central de Patentes\work\iald_v420_20261224\bancada_oficial\ensaio_tool\offline.py` — `58d55a9af8e0a7b073690d941d7060b54df8c740acce933070e6317e064dd077`
- `C:\IALD\Central de Patentes\work\iald_v420_20261224\bancada_oficial\ensaio_tool\preservation.py` — `f46ba99d69ed77f8a3014f1f3d12cf301555f66921a7738a0d10040f737b9d9d`
- `C:\IALD\Central de Patentes\work\iald_v420_20261224\bancada_oficial\ensaio_tool\t17_controls.py` — `b5ec7bb75407586f4e8a45099454718ade2823a402186d38f55593bb6ea67db4`
- `C:\IALD\Central de Patentes\work\iald_v420_20261224\bancada_oficial\ensaio_tool\teste_a1.py` — `7d8f86206c4e51e667250bbc31e6808285ed854786d9c655281fc2ed62882799`
- `C:\IALD\Central de Patentes\work\iald_v420_20261224\bancada_oficial\revisao_local\PARECER_TECNICO_v420.json` — `35d92b1b648768a1258054cdb3f8c07f5eb9f59efcfa48618e575439dd571171`
- `C:\IALD\Central de Patentes\work\iald_v420_20261224\bancada_oficial\revisao_local\PARECER_R2.json` — `2daa9a8dd1c65ff8cc92df0c587475d6f027af62e89d1c69d642d58c4e01ac3c`
- `C:\IALD\Central de Patentes\work\iald_v420_20261224\bancada_oficial\REGRESSAO_INTENCAO.json` — `bef1b79d034e08f887ec9822aa0c45894e4530087c455b40cccb2ef124a02150`
- `C:\IALD\Central de Patentes\work\iald_v420_20261224\bancada_oficial\ensaio_tool\bcafac9a66bce\BATERIAS.json` — `6943b1c5a8c5781a820e6d8c00b37d4b7791f9037a5c9d8ab82facde4af6a746`
- `C:\IALD\Central de Patentes\work\iald_v420_20261224\bancada_oficial\ensaio_tool\bcafac9a66bce\suites\RESULTADO_ENSAIO_PINOS_P00_BN_v415_20261224_101254.json` — `e4d95f1201649d9b88d2a4818050c99651d7f7b6e31f2dc27a0992fd29c1af48`
- `C:\IALD\Central de Patentes\work\iald_v420_20261224\bancada_oficial\ensaio_tool\bcafac9a66bce\suites\RESULTADO_ENSAIO_EXECUTOR_BN_v415_20261224_101615.json` — `e637755e8339b34f10b471e9e82887f5fa40a0c659def01ba4d9667e10e17d0a`
- `C:\IALD\Central de Patentes\work\iald_v420_20261224\bancada_oficial\ensaio_tool\bcafac9a66bce\suites\RESULTADO_ENSAIO_HERMETICO_BN_v415_20261224_102456.json` — `2c1952b05dd066904e4dea59559de6c8ba94e0f90337310dac90c64a3a341f7b`
- `C:\IALD\Central de Patentes\work\iald_v420_20261224\bancada_oficial\ensaio_tool\bcafac9a66bce\t17\T17.json` — `d3fb37981da4c22974866c38a2800725dfd805523be0b73feb8ca8d1e98ebc79`
- `C:\IALD\Central de Patentes\work\iald_v420_20261224\bancada_oficial\ORDEM_LOCAL_ENSAIO.json` — `0b4ee7731723e167527879f21554525a804fe1d59eb92cbfa278413736e274d5`
- `C:\IALD\Central de Patentes\work\iald_v420_20261224\bancada_oficial\ensaio_tool\edb9f911ba0b6\INTENCAO.json` — `7bf9fc71c679a8147140452bd0cfd1b8aa9924246558b82c4e67e78b97c4ec2b`
- `C:\IALD\Central de Patentes\work\iald_v420_20261224\bancada_oficial\ensaio_tool\edb9f911ba0b6\RESULTADO.json` — `6baa11a7c882aac89be03b16d334f17ed7a3803639e0b5b157ae324bcebee46b`
- `C:\IALD\Central de Patentes\work\iald_v420_20261224\bancada_oficial\saidas\edb9f911ba0b6\RECIBO_SINCRONIZACAO_v420_20261224_132634.json` — `81d0ae635c38caa3651f2110355fce92e767a805f07a4dcc82f70159696af3a5`
- `C:\IALD\Central de Patentes\work\iald_v420_20261224\bancada_oficial\ensaio_tool\edb9f911ba0b6\ANTES.json` — `52599d0e9dfa71eda088df5142fb34087bc856424825b215aea6cce942273d64`
- `C:\IALD\Central de Patentes\work\iald_v420_20261224\bancada_oficial\ensaio_tool\edb9f911ba0b6\DEPOIS.json` — `8d67d6a15c0dc7bf8bc5bada62685e4cadab01ff18eba982ae726b3a0eac859c`
- `C:\IALD\Central de Patentes\work\iald_v420_20261224\bancada_oficial\saidas\edb9f911ba0b6\KERNEL_RECIBO_v420.json` — `a052163b5b7b5954104bf3532594d494c91f7c2bda16fd1e8e3e787368e85e49`
- `C:\IALD\Central de Patentes\work\iald_v420_20261224\bancada_oficial\saidas\edb9f911ba0b6\MANIFESTO_CANDIDATO_B23.json` — `d296da5c2e896a1813695840646ebc521c438b5ac67fe497a61149dbff3f5598`
- `C:\IALD\Central de Patentes\work\iald_v420_20261224\LIVE_AFTER_REHEARSAL.json` — `003343ca2df484107deb279ee384866dec809fd0388d47ab249aae54bac82edc`
