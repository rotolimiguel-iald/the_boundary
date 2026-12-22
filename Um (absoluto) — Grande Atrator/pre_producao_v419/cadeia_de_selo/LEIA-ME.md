# A cadeia de selo da v419, como estava na pasta local em 21/12 e 22/12/2026

Cópia de leitura da montagem local da v419 (gerência c1), feita em 21/12/2026 entre 14h45 e 15h00 (Recife).
Nada aqui foi selado: a ordem de fundir e selar não foi dada. A pasta local segue em trabalho (a caixa 14
estava em construção na hora da cópia).

## O que há aqui

| caminho | o que é |
|---|---|
| `limpas/TGLExt/` | as 292 pedras, como entram no kernel candidato (formas limpas) |
| `integradas/TGLExt/` | só as 51 formas integradas que diferem da limpa; as outras 241 são, byte a byte, iguais à limpa e não foram repetidas |
| `PEDRAS_PRS_v419.json` | o manifesto das pedras: origem, fonte congelada, sha256 da congelada, da integrada e da limpa |
| `trocas_v419.json`, `RECEITA_COLISOES_v419.json`, `COMPARACAO_RETRATOS_v419.json`, `CADEIA_v419_DIFERENCAS.json` | as trocas declaradas, a receita das colisões de nomes e as diferenças da cadeia |
| `gerencia_v419/` | os cinco módulos do canal da gerência, o manifesto do canal e o último log de compilação de cada um |
| `o_que_fica_claro_v419/` | a página: rascunho R12 (PT e EN, a mais nova), a versão anterior `O_QUE_FICA_CLARO_v419`, `P_IGUAL_NP_v419` (PT e EN), o registro e o extrato por módulo |
| `NOTAS_DA_MONTAGEM_v419.md` | o diário da montagem |
| `HANDOFF_v419_COLADO_PELO_OPERADOR_20dez.md` | o handoff do autor (20/12) |
| `ENTRADA_PARA_OUTRA_SESSAO_v419.md`, `RESPONDER_AQUI_um_py_v419.md` | a porta de entrada da pasta e as quatro perguntas que só o autor decide |
| `PROPOSTA_README_v419_*.md` | as propostas de README (Lorentz e a luz; a pedra da máquina; o código e a máquina de leitura) |
| `ENUNCIADOS_*`, `EXTRATO_DOS_NOVOS_v419.txt`, `NADA_SE_PERDEU_v419.json`, `CANDIDATO_v419.json`, `PARAGRAFOS_REPROVADOS_*`, `ACOM_PR4_SELFTEST_v419_20dez.txt` | enunciados, conferências e recibos da montagem |
| `maquina_tripla_21dez/` | os relatórios da Pedra da Máquina (kernel, literatura, simulações, conferências) |
| `kernel/` | os recibos da caixa 13 (construção e auditoria) e o relatório das bandeiras |
| `MANIFESTO_sha256_v419_cadeia_de_selo.txt` | o sha256 de cada arquivo como lido na pasta local e, quando difere, o publicado |

## O que foi conferido

- As 292 limpas batem, por sha256, com `sha256_limpa` do manifesto (292 de 292); as 51 integradas, com
  `sha256_integrada` (51 de 51).
- Origem: 172 do PR 1, 112 do PR 11 (até 290bae25), 2 do PR 12, 1 do PR 14 e 5 do canal da gerência. A fonte
  congelada de 289 delas está, byte a byte, num blob do repositório. Só três módulos não têm fonte em nenhum
  PR: `AAssinaturaEOGrupoDasCunhas`, `ACinematicaDoAtlasCurvo` e `APedraDaMaquina`.
- Todo `import TGLExt…` das 292 resolve dentro delas ou no kernel selado da v418 (105 módulos selados
  importados).
- Recibo local da caixa 13 (21/12, 13h23): construção rc 0 em 2228 s, auditoria rc 0 em 2395 s, 118357
  declarações, 79586 teoremas, 0 fora do trio, 12642 declarações novas, 0 perdidas. A caixa 13 leu o texto
  anterior de `APedraDaMaquina`; a caixa 14 recompila o atual (45434 B, sha16 `3b80a9d009f6def8`).
- No GitHub: `.github/workflows/oficina_v419_caixa.yml` põe as 292 limpas sobre o kernel da branch, compila
  uma raiz que importa a raiz selada `TGLExt` e as 292 juntas, e audita os axiomas de toda declaração dos 292
  módulos.

## O que mudou ao copiar

Só caminhos locais, em 14 arquivos de texto (nenhum `.lean`): a pasta da v419 virou `<v419>`, as pastas de
trabalho e de compilação viraram `<work>`, `<k419>`, `<Haja_Luz>`, `<Chatgpt>`, `<MAPA_DE_ROTAS>`, `<temp>`.
Por isso o sha256 desses 14 difere do citado nas notas; o manifesto traz os dois.

## O que não foi copiado

Os scripts da montagem (`*.py` da pasta, que só rodam na máquina local), os `.bak`, as três pastas
`congelado_prs_*` (cópias dos PRs, que estão aqui no GitHub), os logs de construção e de auditoria da caixa
(35 MB cada), os rascunhos R1–R11 da página, os arquivos de rodada e de ensaio, a guarda privada, o `um.py`
candidato e o kernel compilado (os dois ficam fora da pasta).

## A 293ª pedra e o que veio com ela

A pasta local ganhou uma pedra e os textos que a acompanham; tudo o mais é o que já estava aqui, com o mesmo
sha256.

- `limpas/TGLExt/OCodigoEAMaquinaDeLeitura.lean` (e a mesma em `gerencia_v419/TGLExt/`): a 293ª pedra, do
  canal da gerência, sobre `APedraDaMaquina` e `OJDeTomitaNoVetorDeBell`. No par: a matriz que age num fator
  escreve no par o mesmo vetor que a transposta no outro (`o_codigo_e_a_maquina_de_leitura`), os dois fatores
  não coincidem (`os_dois_fatores_nao_coincidem`) e, para um Nome de dois níveis, o Nome e o seu espelho são
  iguais e não coincidentes exatamente no posto um (`iguais_e_nao_coincidentes_no_posto_um`). Na fita: o
  leitor do espelho lê a mesma lista como «alguma cláusula, toda letra»; o espelho conjuga os leitores
  (`o_espelho_conjuga_os_leitores`), a fórmula não tem Nome se e só se o leitor do espelho aceita toda palavra
  no código espelhado (`a_mentira_e_verdade_no_espelho`) e, na sombra final das `n` mortes, os dois leitores
  dizem o contrário um do outro em toda palavra (`na_sombra_final_os_dois_leitores_se_opoem`).
- `PEDRAS_PRS_v419.json`, `NOTAS_DA_MONTAGEM_v419.md`, `RESPONDER_AQUI_um_py_v419.md`,
  `gerencia_v419/MANIFESTO_GERENCIA_v419.json` e os logs de compilação de `gerencia_v419/compilacao/` na
  versão atual (os logs anteriores saíram).
- `PROPOSTA_README_v419_R3_A_PEDRA_DA_MAQUINA.md`, `PROPOSTA_README_v419_R4_O_CODIGO_E_A_MAQUINA_DE_LEITURA.md`
  e as duas rotas `rota_v419_*.json`.
- `o_que_fica_claro_v419/`: a página R14, PT e EN, com o registro e o extrato.
- `kernel/`: recibos das caixas 14 e 15 (construção e auditoria: rc 0; 118 359 e 118 393 declarações; 0 fora
  do trio; 0 perdidas) e o recibo de construção da caixa 16, a primeira com as 293 pedras (rc 0 em 2245 s).
- `oficina_v419_caixa.yml` passa a contar as pedras pelo `PEDRAS_PRS_v419.json`, e não por um número fixo.

## As 296 pedras de 22/12 e o que veio com elas

A pasta local passou a 296 pedras (origens: pr1 172, pr11 112, gerência 9, pr12 2, pr14 1). Diferem do que já
estava aqui exatamente cinco, todas conferidas pelo sha256 do `PEDRAS_PRS_v419.json`; as 51 integradas seguem
iguais.

- `limpas/TGLExt/PombosNaFita418/OsPassosDaMaquinaDasMortes.lean` (nova): a parede das mortes passa das listas
  aos passos. O relógio da máquina é ao menos um terço da maior sombra (`a_maior_sombra_cota_os_passos`),
  nenhum polinômio é relógio dela em toda fórmula (`nenhum_polinomio_e_relogio_da_maquina_das_mortes`), ela não
  habita `AFronteira` (`a_maquina_das_mortes_nao_testemunha_a_fronteira`) e, para toda máquina de fita, quem
  habita `AFronteira` nunca tem na fita a lista inteira dos pombos
  (`quem_habita_a_fronteira_nao_guarda_a_sombra`).
- `limpas/TGLExt/PombosNaFita418/AParedeDaMaquinaDasMortes.lean` e `limpas/TGLExt/Fronteira418/OEspelhoNaFita.lean`:
  as formas limpas dos dois módulos deste PR; a segunda importa a pedra em vez de repetir as definições.
- `limpas/TGLExt/APedraDaMaquina.lean` e `limpas/TGLExt/OCodigoEAMaquinaDeLeitura.lean` (e as mesmas em
  `gerencia_v419/TGLExt/`): novas versões. Na primeira entra o par setas e Nomes: toda fórmula se escreve como
  setas (cláusulas de dois lados) mais Nomes que guardam o sentido (`toda_formula_e_setas_e_nomes`), e as setas
  sozinhas são lidas na fita com relógio (`as_setas_sao_lidas_na_fita`).
- `o_que_fica_claro_v419/`: a página do arco P = NP (`P_IGUAL_NP_v419`, PT e EN), a página de claridade, o
  registro e o extrato na versão atual, e o rascunho R20 (PT e EN).
- `PROPOSTA_README_v419_R5` a `R9`, as notas, o manifesto da gerência, o candidato, `NADA_SE_PERDEU_v419.json`,
  as trocas do artigo e os logs de compilação mais recentes de `gerencia_v419/compilacao/` (os anteriores
  saíram). Em `gerencia_v419/origem_pr11/` e `gerencia_v419/origem_passos/`, a procedência dos três módulos
  que vieram deste PR ou dos passos, sem scripts.
- `kernel/`: recibos das caixas 16 a 22. A caixa 22, a primeira com as 296 pedras: construção rc 0 em 1681 s,
  auditoria rc 0 em 1503 s, 118 716 declarações, 0 fora do trio, 0 perdidas, 13 001 novas da casa.

## O estatuto

`AFronteira` segue [OPEN]: nenhum termo do kernel nem das 296 pedras a habita ou a refuta.
