# As bancadas de derivação da v419, como estavam na pasta local em 23/12/2026

Cópia de leitura de `<work>\bancada_de_derivacao\`: uma pasta por frase do autor, com a data no nome. Nada
aqui foi selado nem entrou na caixa local. Só caminhos locais mudaram (11 arquivos de texto, nenhum `.lean`);
o manifesto `MANIFESTO_sha256_bancada_de_derivacao.txt` traz o sha256 lido na pasta e, quando difere, o
publicado. Os scripts das medidas vieram junto, como registro: rodam na máquina local.

## Seladas na v419

O selo da v419 (main, commit 969ef7a4, 23/12/2026) levou as quatro pedras abaixo ao kernel, com as 306 da
cadeia de selo (310 da casa ao todo). `OFluxoEOLindblad` e `AFormulaEAParidadeDoPar` entraram com os mesmos
bytes daqui; `ONomeProprioEAPlacaAjustada` e `OLeitorDoNomeProprio` entraram com o cabeçalho corrigido (a placa
existe por contagem e o teorema não dá a máquina que a constrói; a redução pelas folhas citada de
`OProjetorNosNomes.o_posto_e_a_soma_das_folhas`), com os mesmos teoremas. As oficinas compilam a forma selada.

## As quatro pedras de rascunho que estavam na fila do canal

Compiladas pela gerência contra a caixa 24 (rc 0, sem aviso, sem `sorry`, axiomas no trio). Aqui, no
GitHub: `.github/workflows/oficina_v419_bancada.yml` põe as 306 pedras e as quatro sobre o kernel da
branch, compila as quatro, recusa aviso nelas e audita toda declaração; a caixa
(`oficina_v419_caixa.yml`) junta as quatro às 306 numa raiz só, para pegar colisão de nomes.

| pedra | caminho do módulo | teoremas | sha16 |
|---|---|---|---|
| `20261222_a_placa_de_video_e_a_proxima_palavra/OFluxoEOLindblad.lean` | `TGLExt/Fronteira418/OFluxoEOLindblad` | 7 | `7410067f1037a7db` |
| `20261222_o_nome_proprio_o_substrato_2d_e_a_paridade/AFormulaEAParidadeDoPar.lean` | `TGLExt/AFormulaEAParidadeDoPar` | 13 | `2e153c290ab5d130` |
| `20261222_o_nome_proprio_o_substrato_2d_e_a_paridade/ONomeProprioEAPlacaAjustada.lean` | `TGLExt/ONomeProprioEAPlacaAjustada` | 28 | `74b766dba2b27da0` |
| `20261222_o_nome_proprio_o_substrato_2d_e_a_paridade/OLeitorDoNomeProprio.lean` | `TGLExt/OLeitorDoNomeProprio` | 26 | `a59dd0d11b3585fb` |

- `OFluxoEOLindblad`: a Lagrangiana sem multiplicadores é o custo (`a_lagrangiana_sem_multiplicadores_e_o_custo`);
  o fluxo é a população do passo sem salto do Lindblad da fronteira e é o peso de Gibbs; a soma do fluxo é a
  partição e o traço; no fluxo bastam passos lineares (por citação de `OPassoEOFim.bastam_passos_lineares`).
- `AFormulaEAParidadeDoPar`: todo literal é a paridade do par (letra dada, sinal pedido); o custo é a soma dos
  produtos (`o_custo_e_a_soma_dos_produtos`); sem oposto a fórmula é lida de graça; a contradição pede o par
  de opostos.
- `ONomeProprioEAPlacaAjustada`: no nome próprio o projetor é o da palavra; a contagem exata das tabelas de
  paridade; 3 em 16 tabelas dão nome próprio; a placa ajustada existe e serve toda fórmula da família
  (`a_placa_ajustada_existe`, `a_placa_ajustada_serve_toda_formula_da_familia`); com a placa, o sentido é a
  paridade de uma contagem; a tabela sozinha é lida na fita (`a_tabela_sozinha_e_lida_na_fita`, pela
  escalonadora selada, com combustível polinomial).
- `OLeitorDoNomeProprio`: a fórmula com a tabela é de novo fórmula, de até três literais, com os mesmos
  Nomes (`a_formula_com_a_tabela_tem_os_mesmos_nomes`, `a_largura_tres_fica`); o posto um é o projetor de
  uma palavra; com a placa, ter Nome é ter posto um em alguma fórmula com tabela de altura até n + 2
  (`com_a_placa_o_sentido_e_o_posto_um`); bastam 4·(log₂|Φ| + 1) tabelas por altura; ★
  `reconhecer_o_posto_ate_um_basta` [KNOWN: Valiant e Vazirani 1986, na forma por contagem].

O ponto aberto, dito uma vez: reconhecer na fita, em tempo polinomial, se uma fórmula de cláusulas de até três
literais, com no máximo um Nome, tem Nome. A placa existe por contagem; o teorema não dá a máquina que a
constrói (o cabeçalho de `OLeitorDoNomeProprio` ainda diz «nenhuma máquina a constrói»; as notas da montagem
corrigem a frase, e a correção vai quando a pedra entrar no canal). `AFronteira` segue [OPEN].

## Os arquivos de apoio (ficam como registro, fora da fila)

- `20261222_a_placa_de_video_e_a_proxima_palavra/OsPassosDoFluxo.lean` (14 teoremas): repete na língua do
  módulo `QWEN` o que `OPassoEOFim` e `OPassoEOLindblad` já selam.
- `20261221_o_codigo_e_a_maquina_de_leitura/Candidatas_sonnet_21dez.lean` (17) e
  `resposta_o_filho_esta_para_o_pai/candidatas_sonnet.lean` (8): candidatas da derivação independente.

## As oito bancadas

| pasta | o que tem |
|---|---|
| `20261214_instancia_traco_expressao_luz` | medida e derivação independente |
| `20261214_o_coeficiente_constante_e_beta` | âncoras, medida e derivação independente |
| `20261216_a_cota_depois_do_custo` | medida, verificação numérica e rota |
| `20261221_a_maquina_que_da_nomes_e_a_lagrangiana` | `DERIVACAO.md`, `FONTE.json`, medida |
| `20261221_o_codigo_e_a_maquina_de_leitura` | três derivações independentes, candidatas Lean, medidas |
| `20261221_o_compressor_e_o_nome` | `DERIVACAO.md`, `FONTE.json`, medida |
| `20261222_a_placa_de_video_e_a_proxima_palavra` | `DERIVACAO.md`, `FONTE.json`, medida, `OFluxoEOLindblad` |
| `20261222_o_nome_proprio_o_substrato_2d_e_a_paridade` | `DERIVACAO.md`, `FONTE.json`, quatro medidas, três pedras |
