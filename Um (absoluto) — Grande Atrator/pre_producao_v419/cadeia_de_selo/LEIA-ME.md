# A cadeia de selo da v419, como estava na pasta local em 21/12/2026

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
| `PROPOSTA_README_v419_*.md` | as duas propostas de README (Lorentz e a luz) |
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

## O estatuto

`AFronteira` segue [OPEN]: nenhum termo do kernel nem das 292 pedras a habita ou a refuta.
