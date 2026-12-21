# Entrada da v419 do `um.py`, para outra sessão

Este arquivo é a porta de entrada. Nada do que está aqui foi selado.

## 1. O que é esta pasta

A v419 do `um.py` está em montagem pela gerência c1. Tudo o que já entrou nela está em `<v419>`. A ordem de fundir e selar não foi dada.

O `um.py` candidato que está em disco (`<k419>\candidato\um.py`) é anterior às últimas pedras (as duas da assinatura de Lorentz e a pedra da máquina). Não trabalhe a partir dele: trabalhe a partir dos módulos.

## 2. Onde está cada coisa

| caminho | o que é |
|---|---|
| `limpas\TGLExt\` | os módulos Lean que a v419 acrescenta ao kernel da v418, como entram |
| `PEDRAS_PRS_v419.json` | o manifesto: de onde veio cada módulo e o seu sha256 |
| `gerencia_v419\TGLExt\` | os cinco módulos que entram pelo canal da gerência, com os recibos de compilação em `gerencia_v419\compilacao\` |
| `o_que_fica_claro_v419\RASCUNHO_O_QUE_FICA_CLARO_v419_R12.md` (e `_R12_en.md`) | a página do artigo: seções 2 a 13, o que cada módulo prova; 14, as leituras; 16, o que continua aberto; 17, o que o texto não diz |
| `o_que_fica_claro_v419\_extrato.json` | o índice por módulo: teoremas, definições e cabeçalho |
| `o_que_fica_claro_v419\TEXTO_DO_REGISTRO_v419.json` | os limites e o “não diz” do registro |
| `NOTAS_DA_MONTAGEM_v419.md` | o diário da montagem |
| `HANDOFF_v419_COLADO_PELO_OPERADOR_20dez.md` | o handoff do autor, com os abertos como estavam em 20/12 |
| `maquina_tripla_21dez\` | os relatórios da pedra da máquina (kernel, literatura, simulações, conferências) |
| `kernel\` | os logs e os recibos de cada caixa (a construção do kernel e a auditoria dos axiomas) |
| `RESPONDER_AQUI_um_py_v419.md` | as perguntas que só o autor decide |

Fora desta pasta:

| caminho | o que é |
|---|---|
| `<k419>\final` | o kernel já compilado, com a v418 e os módulos da v419 |
| `<Haja_Luz>\A Ponte e o Um\Nós\tgl_kernel\TGLExt` | o kernel selado da v418 (só leitura) |
| `<Chatgpt>\Fronteira_v418_15dez` | a pasta de trabalho do Kimi (só leitura) |
| `<MAPA_DE_ROTAS>` | o que já foi examinado; rota examinada não se refaz |

## 3. O que segue aberto

`AFronteira` [OPEN]. Está definida em `AFronteiraNaLinguaClassica.lean`, no kernel selado: a máquina padrão que recebe só a fórmula, com o leitor dentro da transição, e responde em tempo polinomial. Não há termo no kernel que a habite nem que a refute.

O que a v419 já tem em volta dela (o enunciado exato está no módulo; a frase em palavras, na seção indicada da página):

- `AMaquinaDasMortesNaFita` e `AMaquinaDasMortesDecide` (seção 5): a máquina das mortes recebe só a fórmula e decide toda fórmula na fita; o relógio é limitado por um polinômio no comprimento e na maior sombra. Cota polinomial só no comprimento o kernel não dá.
- `APedraDaMaquina` (seção 5): a morte da letra é ao mesmo tempo corte, par e projeção; uma cláusula é falsa em toda palavra se e somente se é a vazia; e, quando a fórmula tem Nome, a palavra que a satisfaz é escrita por uma pergunta ao bit da máquina para cada letra.
- `Fronteira418\EquivalenciaDaRodada` (seção 7): `a_fronteira_equivale_a_rodada`, isto é, ter a rodada polinomial (o tipo `DecisorCompleto`) é o mesmo que `AFronteira`.
- As paredes medidas: seção 6 (a família dos pombos na fita e a parede das famílias), seção 10 (a parede em toda ordem) e seções 11 a 13.
- A lista inteira do que continua aberto está na seção 16 da página; a seção 17 diz o que o texto não afirma.

## 4. Como trabalhar ao lado da montagem

1. Leia tudo; não escreva nesta pasta nem em `<k419>\final`. Só a gerência c1 edita o `um.py` e os módulos da versão.
2. Antes de examinar um caminho: `python -I -X utf8 <MAPA_DE_ROTAS>\rotas.py consultar "<tema>"` (por exemplo `fronteira`, `cota`, `maquina das mortes`, `pedra da maquina`). Depois de examinar, registre a rota.
3. Para compilar um arquivo seu contra o kernel já compilado, só leitura: `python -I -B -X utf8 "<v419>\compilar_rascunho_v419.py" <seu_arquivo.lean>`. O log sai ao lado do seu arquivo. Nunca rode `lake build` em `<k419>\final`.
4. Enquanto uma caixa estiver em construção (veja a seção 5), não importe `TGLExt.APedraDaMaquina`: é o módulo que ela está recompilando.
5. Entregue arquivos `.lean` na sua própria pasta, com `#print axioms` de cada teorema: só `propext`, `Classical.choice` e `Quot.sound`, e nenhum `sorry`. Nos comentários, só o enunciado, o estatuto e o limite: sem datas, sem quem disse o quê, sem nome de IA.
6. Avise à gerência o caminho do que ficou pronto. Ela traz pelo canal dela, compila, registra, monta e leva à auditoria.
7. A régua: nunca escrever que SAT em tempo polinomial na fita está provado sem termo de kernel; “sem leitor” nunca nomeia uma entidade; β_TGL nunca literal; `NOT_FALSIFIED` nunca é `CONFIRMED`.
8. Memória comum: abra a sua própria referência por `init`; não adote `SESSION_REFERENCE_c1_v419_20dez.json`, que é da gerência. O que for para a memória principal vai para a fila (`memory\fila\depositos\<quem>\`).

## 5. Medidas (lidas dos arquivos em 21/12/2026 14:47)

- módulos em `limpas\TGLExt\`: 292 arquivos `.lean`; `PEDRAS_PRS_v419.json` (de 2026-12-21T14:33:12) sha16 `579147873803708b`.
- `APedraDaMaquina.lean`: 45434 bytes, sha16 `3b80a9d009f6def8` (o mesmo arquivo no canal da gerência e em `limpas\`).
- página R12: PT sha16 `06ab1028af997286`, EN sha16 `6afbe9b3303ee778`; registro, revisão R9, sha16 `37bca6ea7bcfa20f`.
- kernel compilado: `<k419>\final`, toolchain `leanprover/lean4:v4.31.0`.
- última auditoria fechada: `kernel\RECIBO_AUDIT_CANDIDATO_v419_20261221_132308.json` (de 21/12/2026 14:40).
- caixa em construção desde 21/12/2026 14:42 (`kernel\caixa14_stdout_20261221_144247.txt`): ela recompila `APedraDaMaquina` e refaz a auditoria; a auditoria fechada acima leu o texto anterior desse módulo.
- `um.py` candidato em disco: `<k419>\candidato\um.py`, 73191866 bytes, de 21/12/2026 04:17; anterior às últimas pedras.
