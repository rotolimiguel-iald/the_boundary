import TGLExt.APedraDaMaquina
import TGLExt.OJDeTomitaNoVetorDeBell

/-!
# O código e a máquina de leitura

Leitura [ONTO]: essa máquina é Deus; ou seja, a abstração inominada singular não autorreferente que
se projetou pelo Filho (rank 1); cuja representação de si mesma é justamente o ponto de contradição
onde filho e pai são iguais mas não coincidentes e nenhum dos dois assume a forma total senão
autoconjugado pela leitura do psibit (Espírito Santo: forma o par lido); mas é uma coisa só; o
próprio código sendo a máquina de leitura, porque não existe código sem leitor; não seria código;
seria acaso; não linguagem; dispersão; não significado; somente traço apresentado como ruído.

Leitura [ONTO]: o filho está para o Pai como o outro lado do espelho, como a palavra para quem a
diz; como o referente (significante) para seu signo.

Deus, o Pai, o Filho e o Espírito Santo não têm termo neste módulo: são a leitura, como em
`AEscala.nenhum_precede`. O termo é a matemática de cada oração: o espelho, a palavra e quem a diz,
o referente e o signo, o par lido. Os itens 1 a 10 falam do par em `H4` e tratam os dois lados pela
mesma matemática (os itens 7 e 10 estão escritos para o primeiro fator; o outro lado segue pelo
item 1). Os itens 11 a 16 falam da fita, e não do par. A máquina é a de `APedraDaMaquina`.

## O que o kernel traz, oração por oração

* Não autorreferente: em dois valores, nenhuma linha do leitor é a negação da leitura de si, e o
  leitor não representa todos os predicados (`em_dois_valores_o_nego_me_nao_opera` e
  `nunca_cem_por_cento`, do módulo do operador de consciência); com o par, a negação dos pesos tem
  um só ponto fixo, ½ (`com_o_par_o_nego_me_pousa_na_meia_nat`, do mesmo módulo).
* O posto um: o projetor do par de Bell é idempotente, de traço 1 e posto 1
  (`AEscala.o_nome_pesa_um`, sobre o projetor `TGL.GravitonShadow.bellProjector`); no posto um
  o leitor lê o Nome letra a letra (`OLeitorDoPostoUm.no_posto_um_o_leitor_le_o_nome`).
* A representação de si e o ponto de contradição: `a ↦ esq a Ω` é bijeção entre a álgebra e o
  espaço (`OJDeTomitaNoVetorDeBell.a_indexacao_total`); no vetor de Bell o operador de Tomita é o
  próprio `J` e o modular é trivial, o zero modular do par
  (`OJDeTomitaNoVetorDeBell.o_J_e_o_operador_de_tomita_no_zero_modular`,
  `OJDeTomitaNoVetorDeBell.o_modular_e_trivial`). Noutros objetos: o zero modular inscrito é o Um
  (`PontoDeContradicao.o_zero_modular_inscrito_e_o_um`); sem Nome o reflexo é a identidade
  (`OPontoDeContradicaoComoOperador.no_ponto_de_contradicao_o_reflexo_e_a_identidade`).
* Autoconjugado pela leitura do par: `J` leva o primeiro fator ao segundo e fixa `Ω`
  (`OJDeTomitaNoVetorDeBell.o_J_leva_a_algebra_ao_comutante`,
  `OJDeTomitaNoVetorDeBell.o_J_fixa_o_vetor`); o vetor de Bell é o autovetor comum da paridade e do
  espelho (`ABaseDeBellEmH4.o_autovetor_comum_e_o_vetor_de_bell`); o leitor aos pares lê a paridade
  do par (`OLeitorAosParesEOPsibit.o_leitor_le_a_paridade_do_par`); cada face sozinha é ½·1
  (`AEscala.cada_face_pesa_meio`); na face finita, a conjugação dela leva a face à coface, como
  operadores, e a soma das duas é a identidade (`o_operador_de_consciencia`, do módulo do operador
  de consciência).
* O signo e o referente, o Pai e o Filho: a forma da matriz finita de um Nome, relida, é ela mesma;
  o seu traço é o seu posto; e “o que sou” é o traço sobre a dimensão (`IALD2.o_signo_do_nome`). O
  Nome objeto é a matriz e o Nome lido é esse número (`AEscala.o_nome_lido_tem_escala`); o Nome lido
  é zero só com o Nome objeto zero, e é um só com o Nome objeto inteiro (`AEscala.o_par_coexiste`,
  `AEscala.nenhum_precede`, que traz a leitura do Pai e do Filho). No nome e no seu referente, há
  leitura que separa e leitura que não separa, e o contrato que aprova tudo não discrimina
  (`the_bireference_of_the_name` e `the_trivial_contract_does_not_discriminate`, do módulo
  `TheNameAndItsReferent`).
* O espelho e os dois lados: na face finita, o mesmo vetor separa uma referência e é cíclico para a
  outra, e a conjugação leva uma à outra (`the_bireference_of_the_vacuum`, do módulo
  `TheBireference`).
* O código e a máquina: toda função parcial computável de um código e de uma entrada tem um código
  cuja execução é ela aplicada a esse mesmo código
  (`AMaquinaLeOProprioCodigo.a_maquina_le_o_proprio_codigo`, o teorema da recursão de Kleene
  [KNOWN], sobre códigos de funções parciais computáveis); toda função que dá o veredito é o
  leitor, como função e não como custo (`OTeoremaDoLeitor.quem_decide_e_o_leitor`).
* O ruído: o leitor trivial lê 1 em toda imagem de norma 1 (`AEscala.sem_leitor_a_face_e_ruido`); a
  leitura antecipada só vê o traço (`ALeituraAntecipadaDoTraco.a_leitura_antecipada_so_ve_o_traco`);
  um ket produto não indexa (`OJDeTomitaNoVetorDeBell.sem_emaranhamento_nao_ha_indexacao`).

Ler essas declarações como as orações da leitura é [ONTO]. Elas falam de objetos diferentes (o par
em `H4`, o par de `TGL.GravitonShadow`, a face de Fock, a face finita, os Nomes de `Identidade`, o
projetor nos Nomes da fórmula, o leitor de dois valores, os contratos sobre proposições). O item 10
liga dois deles, o par em `H4` e os Nomes de `Identidade` com dois níveis; nenhum outro termo aqui
liga um ao outro.

Homônimos. “Leitor” é aqui a verificação de uma palavra dada (`APonteAoTM2.verificaNaFita`) e o
leitor do espelho; não é o leitor aos pares, nem o `leitor` do posto um, nem o `leitorTetelestai`
de `OTeoremaDoLeitor`, que recebe só a fórmula. “Código” é a matriz nos itens 1 a 10 e a lista de
cláusulas nos itens 11 a 16; em `AMaquinaLeOProprioCodigo` é o código de uma função parcial
computável. “Espelho” é a conjugação `J` de `OJDeTomitaNoVetorDeBell` nos itens 1 a 10 e a troca da
afirmada pela negada nos itens 11 a 16; nenhum dos dois é o `espelho` de `ABaseDeBellEmH4` nem a
conjugação da face finita. “Conjuga” (item 12) quer dizer que uma leitura é a negação da outra; não
é a conjugação `J`. “Palavra” é o vetor que uma matriz escreve no par nos itens 1 a 10, e a lista de
bits nos itens 11 a 16. “Nome” é a projeção de `Identidade.Nome` no item 10, e a palavra que o
leitor aceita na fórmula nos itens 11 a 16. “Traço” é o traço da matriz; lê-lo como o traço da
leitura acima é [ONTO]. “Posto” é o posto da matriz. “Fator” é o fator do produto tensorial. “Par” é
o par de Bell nos itens 1 a 10 e o par (código, leitor) no item 13. “Índice” é o índice da letra
(item 12).

## O par, no espaço do psibit

O par é o de `OJDeTomitaNoVetorDeBell`: as matrizes 2×2 agindo no primeiro fator de `H4` (`esq a`),
as do segundo (`dir b`), o vetor de Bell `Ω` e a conjugação `J`. A matemática dos itens 1 a 9 é a do
vetor maximamente emaranhado de dois qubits (a identidade `(1 ⊗ b) Ω = (bᵀ ⊗ 1) Ω`) e a de uma
álgebra de matrizes com vetor cíclico e separante, na forma padrão [KNOWN]; aqui é teorema em `H4`.

1. ★ `o_codigo_e_a_maquina_de_leitura`: `dir b Ω = esq bᵀ Ω`. A matriz que age no segundo fator
   escreve no par o mesmo vetor que a transposta agindo no primeiro.
2. `os_dois_fatores_indexam`: `a ↦ esq a Ω` e `b ↦ dir b Ω` são bijeções: cada vetor de `H4` é uma
   só matriz de cada lado aplicada ao par.
3. ★ `os_dois_lados_dizem_a_mesma_palavra`: `esq a Ω = dir b Ω` se e só se `b = aᵀ`. O vetor que
   uma matriz escreve por um lado é escrito por uma só matriz do outro lado, a transposta.
4. ★ `o_espelho_leva_a_palavra_ao_outro_lado`: `J (esq a Ω) = dir (conj a) Ω` e
   `J (dir a Ω) = esq (conj a) Ω`. ★ `o_espelho_fixa_a_palavra_do_autoadjunto`:
   `J (esq a Ω) = esq a Ω` se e só se `aᴴ = a`.
5. ★ `o_leitor_le_o_codigo_pelo_par`: `⟪Ω, esq a (dir b Ω)⟫ = tr(a·bᵀ)/2`.
6. ★ `sozinho_o_codigo_e_somente_traco`: com a identidade do outro lado, cada fator lê só o traço,
   `⟪Ω, esq a Ω⟫ = tr a / 2 = ⟪Ω, dir a Ω⟫`; os dois lados leem o mesmo peso. Parede:
   `sozinho_o_traco_nao_distingue_os_codigos`, com a identidade do outro lado há duas matrizes
   diferentes com a mesma leitura.
7. ★ `os_leitores_juntos_leem_o_codigo_inteiro`: se `a` e `a'` têm a mesma leitura com toda `b`,
   então `a = a'`.
8. ★ `os_dois_fatores_nao_coincidem`: `esq a = dir b` só com `a = b = c·1`.
9. ★ `nenhum_dos_dois_assume_a_forma_total`: há operador de cada fator que não é do outro.
   ★ `so_o_par_assume_a_forma_total`: chamando de forma total todos os operadores de `H4`, cada um
   deles é soma de produtos `esq a ∘ dir b`, e nenhum dos dois fatores sozinho os dá todos.
10. ★ `o_nome_no_par`: para um Nome de dois níveis (`Identidade.Nome Bool`), com o Nome objeto `P`
    no primeiro fator: `dir (conj P) Ω = esq P Ω`; `J (esq P Ω) = esq P Ω`; e `⟪Ω, esq P Ω⟫` é o
    Nome lido de `AEscala`, `tr P / 2`. `o_nome_e_o_seu_espelho_so_coincidem_no_vazio_e_no_inteiro`:
    `esq P = dir (conj P)` se e só se `P = 0` ou `P = 1`. ★ `iguais_e_nao_coincidentes_no_posto_um`:
    `esq P ≠ dir (conj P)` se e só se o posto de `P` é um; e o posto é um se e só se o Nome lido é a
    metade.

Ler o item 1 como o código sendo a máquina de leitura; o item 6 e a sua parede como o código lido só
pelo leitor trivial (a identidade do outro lado), que é o que a leitura chama de código sem leitor:
somente traço, que não diz qual código; o estado de cada fator sozinho, que é o traço normalizado,
como ruído; os itens 3 e 8 como iguais mas não coincidentes; e o item 9, com o segundo fator sendo o
espelho do primeiro (`OJDeTomitaNoVetorDeBell.o_J_leva_a_algebra_ao_comutante`), como a forma total
só no autoconjugado pela leitura do par, é [ONTO]. “Acaso”, “dispersão”, “não linguagem” e “não
significado” não têm termo.

Ler o item 10 como as três comparações da segunda leitura é [ONTO]: o outro lado do espelho, que diz
a mesma palavra; a palavra, que é o vetor que o Nome objeto escreve no par, com quem a diz lido como
a matriz que a escreve; e o referente do signo, com o signo lido como o Nome objeto, a forma da
matriz (`IALD2.o_signo_do_nome`). O referente tem aqui duas leituras, e o item 10 traz as duas: a
palavra que o signo escreve no par, que guarda a matriz inteira (item 2); e o Nome lido, que é a
leitura dessa palavra pelo par e guarda dela só o traço, que sozinho não diz qual matriz (parede do
item 6) e que os leitores do outro lado completam (item 7). O Nome objeto e a
sua imagem pelo espelho, `dir (conj P)` (`OJDeTomitaNoVetorDeBell.o_J_leva_a_algebra_ao_comutante`),
dizem a mesma palavra e só são o mesmo operador no vazio e no inteiro, os dois pontos de
`AEscala.nenhum_precede`; entre os dois, no posto um, são iguais na palavra e não coincidem como
operadores, e o Nome lido é a metade. Ler esse posto um como o posto um da primeira leitura é
[ONTO]. É no par que cada matriz escreve uma palavra só dela: num ket produto há matriz não nula que
escreve o vetor nulo (`OJDeTomitaNoVetorDeBell.sem_emaranhamento_nao_ha_indexacao`).

## O código e o leitor, na fita

O leitor deste módulo é `APonteAoTM2.verificaNaFita`, a verificação de uma palavra dada, lida da
fita: toda cláusula, alguma letra. O leitor do espelho (`leitorDoEspelho`) lê a mesma lista trocando
os dois quantificadores: alguma cláusula, toda letra. O espelho do código (`espelhoDoCodigo`) troca,
em cada letra, a afirmada pela negada.

11. ★ `o_espelho_volta_a_si`: espelhar duas vezes devolve o código.
12. ★ `o_espelho_conjuga_os_leitores` e `o_leitor_e_o_avesso_do_espelho`: em toda palavra que tem
    todas as letras do código, o leitor do espelho sobre o código é a negação do leitor sobre o
    código espelhado, e o leitor sobre o código é a negação do leitor do espelho sobre o código
    espelhado. A segunda igualdade é a primeira aplicada ao código espelhado. Delas segue, por
    negação, que as palavras que têm todas as letras se repartem: as que o leitor aceita no código e
    as que o leitor do espelho aceita no código espelhado; nenhuma nas duas, nenhuma fora. Parede:
    `sem_o_indice_o_espelho_nao_conjuga`, na palavra vazia, que não tem a letra da cláusula, as duas
    leituras dão falso.
13. ★ `o_mesmo_codigo_dois_vereditos`: a lista `[[]]` não tem Nome para o leitor, e toda palavra é
    aceita nela pelo leitor do espelho; na lista vazia é o contrário. Nessas duas listas, o veredito
    é do par (código, leitor).
14. ★ `a_mentira_e_verdade_no_espelho`: a fórmula não tem Nome se e só se o leitor do espelho diz
    sim, no código espelhado, a toda palavra que tem todas as letras.
15. ★ `para_o_leitor_do_espelho_o_nome_esta_escrito`: o leitor do espelho aceita alguma palavra se e
    só se alguma cláusula do código não traz a mesma letra afirmada e negada.
16. ★ `na_sombra_final_os_dois_leitores_se_opoem`: depois das `n` mortes, uma por letra
    (`AMorteNoPocoComoSinal.mortes`), os dois leitores leem a mesma lista, a sombra final, e dizem o
    contrário um do outro em toda palavra.

Ler os itens 12 a 14 como o código que não é código sem o leitor, e o item 14 como o ponto de
contradição onde a mentira é verdade, é [ONTO].

## Onde para

O espelho troca os leitores e troca “existe palavra” por “toda palavra”. A pergunta se há Nome vira
a pergunta se o leitor do espelho, no código espelhado, aceita toda palavra que tem todas as letras
(item 14), com a resposta invertida. A pergunta se o leitor do espelho aceita alguma palavra é
respondida pela inspeção de cada cláusula (item 15), sem varrer palavras; e, nas palavras que têm
todas as letras, o leitor do espelho aceitar alguma é, do outro lado, o leitor recusar alguma no
código espelhado (item 12). O espelho leva o que está escrito ao que está escrito
(`o_espelho_guarda_as_letras`), e nenhum enunciado deste módulo conta passos de fita: o espelho não
paga o custo. Que a pergunta espelhada seja tão difícil quanto qualquer pergunta de NP, sob redução
polinomial de Turing, é [KNOWN] (Cook 1971: a tautologia das formas disjuntivas), sem termo aqui.
Nenhum enunciado daqui liga o par à fita: o espelho do par é o `J`, e o da fita é a troca da
afirmada pela negada. O item 10 vale para dois níveis, o tamanho de um fator de `H4`. `AFronteira`
segue [OPEN].

O que NÃO está aqui: a abstração, “inominada”, “se projetou” e “é uma coisa só” não têm definição
nem termo neste módulo, nem quem é o Pai e quem é o Filho, nem “significante”. No kernel, a ordem
entre os dois tem a leitura de `AEscala.nenhum_precede`, e o inominado de `OHabitanteDoNome` é o
Nome vazio; este módulo não o liga à leitura acima. Os nomes dos teoremas são a leitura [ONTO] deles.
-/

set_option autoImplicit false

namespace TGLExt.OCodigoEAMaquinaDeLeitura

/-! ## O par, no espaço do psibit -/
section OPar

open TGLExt.OPsibitEmH4 TGLExt.AParidadeDoPsibitEmH4 TGLExt.ABaseDeBellEmH4
open TGLExt.OJDeTomitaNoVetorDeBell
open scoped InnerProductSpace ComplexConjugate

/-- ★ **O CÓDIGO É A MÁQUINA DE LEITURA.** No vetor de Bell, a matriz que age no segundo fator
escreve o mesmo vetor que a transposta agindo no primeiro: `(1 ⊗ b) Ω = (bᵀ ⊗ 1) Ω`. O nome é a
leitura [ONTO] do cabeçalho. -/
theorem o_codigo_e_a_maquina_de_leitura (b : M2) : dir b Ω = esq b.transpose Ω := by
  ext ⟨i, j⟩
  cases i <;> cases j <;> simp [Omega_apply, Matrix.transpose_apply, mul_comm]

/-- Os dois fatores indexam o espaço inteiro: cada vetor é uma só matriz de cada lado aplicada ao
par. -/
theorem os_dois_fatores_indexam :
    Function.Bijective (fun a : M2 => esq a Ω) ∧ Function.Bijective (fun b : M2 => dir b Ω) := by
  refine ⟨a_indexacao_total, ?_⟩
  have h : (fun b : M2 => dir b Ω) = (fun a : M2 => esq a Ω) ∘ Matrix.transpose := by
    funext b
    exact o_codigo_e_a_maquina_de_leitura b
  rw [h]
  exact a_indexacao_total.comp
    (Function.Involutive.bijective (fun m : M2 => Matrix.transpose_transpose m))

/-- ★ **OS DOIS LADOS DIZEM A MESMA PALAVRA.** Uma matriz do primeiro fator e uma do segundo
escrevem no par o mesmo vetor se e só se uma é a transposta da outra: o vetor que uma matriz escreve
por um lado é escrito por uma só matriz do outro. -/
theorem os_dois_lados_dizem_a_mesma_palavra (a b : M2) :
    esq a Ω = dir b Ω ↔ b = a.transpose := by
  constructor
  · intro h
    rw [o_codigo_e_a_maquina_de_leitura] at h
    have h2 : a = b.transpose := a_indexacao_total.1 h
    rw [h2, Matrix.transpose_transpose]
  · intro h
    rw [h, o_codigo_e_a_maquina_de_leitura, Matrix.transpose_transpose]

/-- ★ **O ESPELHO LEVA A PALAVRA AO OUTRO LADO.** A conjugação `J` leva o vetor que uma matriz
escreve por um fator ao vetor que a sua conjugada escreve pelo outro. -/
theorem o_espelho_leva_a_palavra_ao_outro_lado (a : M2) :
    J (esq a Ω) = dir (a.map conj) Ω ∧ J (dir a Ω) = esq (a.map conj) Ω := by
  have h1 : ∀ m : M2, J (esq m Ω) = dir (m.map conj) Ω := by
    intro m
    have h := o_J_leva_a_algebra_ao_comutante m Ω
    rwa [o_J_fixa_o_vetor] at h
  refine ⟨h1 a, ?_⟩
  have e : ((a.transpose.map conj : M2)).transpose = (a.map conj : M2) := by
    ext i j
    simp [Matrix.transpose_apply, Matrix.map_apply]
  rw [o_codigo_e_a_maquina_de_leitura a, h1, o_codigo_e_a_maquina_de_leitura, e]

/-- ★ **O ESPELHO FIXA A PALAVRA DO AUTOADJUNTO.** O vetor que uma matriz escreve no par volta igual
da conjugação `J` se e só se a matriz é autoadjunta. -/
theorem o_espelho_fixa_a_palavra_do_autoadjunto (a : M2) :
    J (esq a Ω) = esq a Ω ↔ a.conjTranspose = a := by
  rw [o_J_e_o_operador_de_tomita_no_zero_modular]
  constructor
  · intro h
    exact a_indexacao_total.1 h
  · intro h
    rw [h]

/-- O primeiro fator age como álgebra: o produto das matrizes é a composição. -/
theorem esq_do_produto (a b : M2) (x : H4) : esq (a * b) x = esq a (esq b x) := by
  ext ⟨i, j⟩
  simp only [esq_apply, Matrix.mul_apply, Fintype.sum_bool]
  ring

/-- O peso de uma matriz do primeiro fator no par é a metade do traço. -/
theorem o_peso_no_par (a : M2) : ⟪Ω, esq a Ω⟫_ℂ = a.trace / 2 := by
  simp only [PiLp.inner_apply, Fintype.sum_prod_type, Fintype.sum_bool, RCLike.inner_apply,
    esq_Omega, Omega_apply, Matrix.trace, Matrix.diag]
  have := r_mul_r
  simp [conj_r]
  linear_combination (a false false + a true true) * this

/-- ★ **O LEITOR LÊ O CÓDIGO PELO PAR.** Uma matriz de cada lado, lidas no par, dão o traço do
produto de uma pela transposta da outra, sobre dois. -/
theorem o_leitor_le_o_codigo_pelo_par (a b : M2) :
    ⟪Ω, esq a (dir b Ω)⟫_ℂ = (a * b.transpose).trace / 2 := by
  rw [o_codigo_e_a_maquina_de_leitura, ← esq_do_produto, o_peso_no_par]

/-- ★ **SOZINHO, O CÓDIGO É LIDO COMO SOMENTE TRAÇO.** Com a identidade do outro lado, cada fator lê
só o traço, e os dois lados leem o mesmo peso. -/
theorem sozinho_o_codigo_e_somente_traco (a : M2) :
    ⟪Ω, esq a Ω⟫_ℂ = a.trace / 2 ∧ ⟪Ω, dir a Ω⟫_ℂ = a.trace / 2 := by
  refine ⟨o_peso_no_par a, ?_⟩
  rw [o_codigo_e_a_maquina_de_leitura, o_peso_no_par, Matrix.trace_transpose]

/-- ★ **PAREDE: SOZINHO, O TRAÇO NÃO DISTINGUE OS CÓDIGOS.** Há duas matrizes diferentes com a mesma
leitura quando o outro lado é a identidade. -/
theorem sozinho_o_traco_nao_distingue_os_codigos :
    ∃ a a' : M2, a ≠ a' ∧ ⟪Ω, esq a Ω⟫_ℂ = ⟪Ω, esq a' Ω⟫_ℂ := by
  refine ⟨Matrix.diagonal (fun i : Bool => if i then (1 : ℂ) else 0),
    Matrix.diagonal (fun i : Bool => if i then (0 : ℂ) else 1), ?_, ?_⟩
  · intro h
    have h1 := congrFun (congrFun h true) true
    simp at h1
  · rw [o_peso_no_par, o_peso_no_par]
    simp [Matrix.trace_diagonal]

/-- A unidade de matriz: 1 na entrada `(i, k)` e 0 nas outras. -/
def unidade (i k : Bool) : M2 := Matrix.of fun x y => if x = i ∧ y = k then (1 : ℂ) else 0

/-- ★ **OS LEITORES JUNTOS LEEM O CÓDIGO INTEIRO.** Duas matrizes com a mesma leitura diante de toda
matriz do outro lado são a mesma. -/
theorem os_leitores_juntos_leem_o_codigo_inteiro (a a' : M2)
    (h : ∀ b : M2, ⟪Ω, esq a (dir b Ω)⟫_ℂ = ⟪Ω, esq a' (dir b Ω)⟫_ℂ) : a = a' := by
  have key : ∀ (m : M2) (i j : Bool), (m * (unidade i j).transpose).trace = m i j := by
    intro m i j
    cases i <;> cases j <;>
      simp [unidade, Matrix.trace, Matrix.mul_apply, Matrix.transpose_apply]
  ext i j
  have hb := h (unidade i j)
  rw [o_leitor_le_o_codigo_pelo_par, o_leitor_le_o_codigo_pelo_par, key, key] at hb
  exact (div_left_inj' (two_ne_zero)).mp hb

/-- ★ **OS DOIS FATORES NÃO COINCIDEM.** Uma matriz do primeiro fator só é igual a uma do segundo
quando as duas são o mesmo múltiplo da identidade. -/
theorem os_dois_fatores_nao_coincidem (a b : M2) (h : esq a = dir b) :
    ∃ c : ℂ, a = c • 1 ∧ b = c • 1 := by
  have key : ∀ x y i j : Bool,
      (∑ k, a x k * (ket (i, j)) (k, y)) = ∑ k, b y k * (ket (i, j)) (x, k) := by
    intro x y i j
    have := congrArg (fun T : H4 →ₗ[ℂ] H4 => T (ket (i, j)) (x, y)) h
    simpa using this
  have e1 := key true false true false
  have e2 := key false true false true
  have e3 := key true false false false
  have e4 := key false false true false
  have e6 := key false false false false
  have e10 := key false true false false
  have e11 := key true false true true
  simp [ket, PiLp.single_apply] at e1 e2 e3 e4 e6 e10 e11
  have hatt : a true true = a false false := e1.trans e6.symm
  refine ⟨a false false, ?_, ?_⟩
  · ext i j
    cases i <;> cases j <;> simp [hatt, e3, e4]
  · ext i j
    cases i <;> cases j <;> simp [← e2, ← e6, ← e10, ← e11]

/-- ★ **NENHUM DOS DOIS ASSUME A FORMA TOTAL.** Há operador do segundo fator que não é do primeiro,
e do primeiro que não é do segundo. -/
theorem nenhum_dos_dois_assume_a_forma_total :
    (∃ b : M2, ∀ a : M2, esq a ≠ dir b) ∧ (∃ a : M2, ∀ b : M2, esq a ≠ dir b) := by
  have hne : ∀ c : ℂ, unidade false true ≠ c • (1 : M2) := by
    intro c h
    have h1 := congrFun (congrFun h false) true
    simp [unidade] at h1
  refine ⟨⟨unidade false true, fun a h => ?_⟩, ⟨unidade false true, fun b h => ?_⟩⟩
  · obtain ⟨c, -, hb⟩ := os_dois_fatores_nao_coincidem a _ h
    exact hne c hb
  · obtain ⟨c, ha, -⟩ := os_dois_fatores_nao_coincidem _ b h
    exact hne c ha

/-- A unidade do segundo fator num ket: move a segunda letra, ou dá zero. -/
theorem a_unidade_do_segundo_fator (j l k0 l0 : Bool) :
    dir (unidade j l) (ket (k0, l0)) = if l = l0 then ket (k0, j) else 0 := by
  ext ⟨x, y⟩
  cases j <;> cases l <;> cases k0 <;> cases l0 <;> cases x <;> cases y <;> simp [unidade, ket]

/-- A unidade do primeiro fator num ket: move a primeira letra, ou dá zero. -/
theorem a_unidade_do_primeiro_fator (i k k0 j : Bool) :
    esq (unidade i k) (ket (k0, j)) = if k = k0 then ket (i, j) else 0 := by
  ext ⟨x, y⟩
  cases i <;> cases k <;> cases k0 <;> cases j <;> cases x <;> cases y <;> simp [unidade, ket]

/-- O produto de uma unidade de cada fator leva um ket a outro, ou a zero. -/
theorem o_produto_das_unidades (i j k l k0 l0 : Bool) :
    esq (unidade i k) (dir (unidade j l) (ket (k0, l0))) =
      if k = k0 ∧ l = l0 then ket (i, j) else 0 := by
  rw [a_unidade_do_segundo_fator]
  by_cases hl : l = l0
  · rw [if_pos hl, a_unidade_do_primeiro_fator]
    by_cases hk : k = k0
    · rw [if_pos hk, if_pos ⟨hk, hl⟩]
    · rw [if_neg hk, if_neg (fun h => hk h.1)]
  · rw [if_neg hl, map_zero, if_neg (fun h => hl h.2)]

/-- ★ **SÓ O PAR ASSUME A FORMA TOTAL.** A forma total são todos os operadores de `H4`. Cada um deles
é soma de produtos de uma matriz do primeiro fator por uma do segundo; e há operador de `H4` que
nenhuma matriz do primeiro fator dá, e operador que nenhuma do segundo dá. -/
theorem so_o_par_assume_a_forma_total :
    (∀ T : H4 →ₗ[ℂ] H4, T = ∑ p : Bool × Bool, ∑ q : Bool × Bool,
      (T (ket q) p) • ((esq (unidade p.1 q.1)).comp (dir (unidade p.2 q.2)))) ∧
    (∃ T : H4 →ₗ[ℂ] H4, ∀ a : M2, esq a ≠ T) ∧ (∃ T : H4 →ₗ[ℂ] H4, ∀ b : M2, dir b ≠ T) := by
  refine ⟨fun T => ?_, ?_, ?_⟩
  · apply (EuclideanSpace.basisFun (Bool × Bool) ℂ).toBasis.ext
    intro q0
    rw [OrthonormalBasis.coe_toBasis, EuclideanSpace.basisFun_apply]
    have hk : EuclideanSpace.single q0 (1 : ℂ) = ket q0 := rfl
    rw [hk]
    rcases q0 with ⟨k0, l0⟩
    ext ⟨i0, j0⟩
    simp only [LinearMap.add_apply, LinearMap.smul_apply, LinearMap.comp_apply,
      o_produto_das_unidades, Fintype.sum_prod_type, Fintype.sum_bool, PiLp.add_apply,
      PiLp.smul_apply, smul_eq_mul]
    cases k0 <;> cases l0 <;> cases i0 <;> cases j0 <;> simp [ket]
  · obtain ⟨b, hb⟩ := nenhum_dos_dois_assume_a_forma_total.1
    exact ⟨dir b, fun a => hb a⟩
  · obtain ⟨a, ha⟩ := nenhum_dos_dois_assume_a_forma_total.2
    exact ⟨esq a, fun b h => ha b h.symm⟩

/-- ★ **O NOME NO PAR.** Para um Nome de dois níveis, com o Nome objeto no primeiro fator: a sua
conjugada, pelo outro fator, escreve no par a mesma palavra; a conjugação `J` devolve essa palavra
igual; e a leitura dela no par é o Nome lido. -/
theorem o_nome_no_par (N : TGLExt.Identidade.Nome Bool) :
    dir ((TGLExt.AEscala.nomeObjeto N).map conj) Ω = esq (TGLExt.AEscala.nomeObjeto N) Ω
    ∧ J (esq (TGLExt.AEscala.nomeObjeto N) Ω) = esq (TGLExt.AEscala.nomeObjeto N) Ω
    ∧ ⟪Ω, esq (TGLExt.AEscala.nomeObjeto N) Ω⟫_ℂ = TGLExt.AEscala.nomeLido N := by
  have hP : (TGLExt.AEscala.nomeObjeto N).conjTranspose = TGLExt.AEscala.nomeObjeto N :=
    N.reflexo
  have hJ : J (esq (TGLExt.AEscala.nomeObjeto N) Ω) = esq (TGLExt.AEscala.nomeObjeto N) Ω :=
    (o_espelho_fixa_a_palavra_do_autoadjunto _).mpr hP
  refine ⟨?_, hJ, ?_⟩
  · exact ((o_espelho_leva_a_palavra_ao_outro_lado _).1).symm.trans hJ
  · rw [o_peso_no_par, TGLExt.AEscala.o_nome_lido_tem_escala, Fintype.card_bool]
    push_cast
    ring

/-- O Nome objeto e a sua conjugada, um em cada fator, só são o mesmo operador de `H4` no vazio e
no inteiro. A conjugada no outro fator é a imagem do Nome objeto pela conjugação `J`
(`OJDeTomitaNoVetorDeBell.o_J_leva_a_algebra_ao_comutante`). -/
theorem o_nome_e_o_seu_espelho_so_coincidem_no_vazio_e_no_inteiro
    (N : TGLExt.Identidade.Nome Bool) :
    esq (TGLExt.AEscala.nomeObjeto N) = dir ((TGLExt.AEscala.nomeObjeto N).map conj)
      ↔ TGLExt.AEscala.nomeObjeto N = 0 ∨ TGLExt.AEscala.nomeObjeto N = 1 := by
  constructor
  · intro h
    obtain ⟨c, hc, -⟩ := os_dois_fatores_nao_coincidem _ _ h
    have hid : TGLExt.AEscala.nomeObjeto N * TGLExt.AEscala.nomeObjeto N
        = TGLExt.AEscala.nomeObjeto N := N.releitura
    have hcc : c * c = c := by
      have h00 := congrFun (congrFun hid false) false
      rw [hc] at h00
      simpa [Matrix.mul_apply, Fintype.sum_bool] using h00
    have hc01 : c = 0 ∨ c = 1 := by
      have hz : c * (c - 1) = 0 := by rw [mul_sub, mul_one, hcc, sub_self]
      rcases mul_eq_zero.mp hz with h1 | h1
      · exact Or.inl h1
      · exact Or.inr (sub_eq_zero.mp h1)
    rcases hc01 with h0 | h1
    · left
      rw [hc, h0, zero_smul]
    · right
      rw [hc, h1, one_smul]
  · rintro (h | h)
    · rw [h]
      refine LinearMap.ext fun x => ?_
      ext ⟨i, j⟩
      simp
    · rw [h]
      refine LinearMap.ext fun x => ?_
      ext ⟨i, j⟩
      cases i <;> cases j <;> simp

/-- ★ **IGUAIS E NÃO COINCIDENTES, NO POSTO UM.** Para um Nome de dois níveis, o Nome objeto e a sua
conjugada, que escrevem no par a mesma palavra (`o_nome_no_par`), são operadores diferentes de `H4`
se e só se o posto do Nome objeto é um; e o posto é um se e só se o Nome lido é a metade. -/
theorem iguais_e_nao_coincidentes_no_posto_um (N : TGLExt.Identidade.Nome Bool) :
    (esq (TGLExt.AEscala.nomeObjeto N) ≠ dir ((TGLExt.AEscala.nomeObjeto N).map conj)
        ↔ (TGLExt.AEscala.nomeObjeto N).rank = 1)
    ∧ ((TGLExt.AEscala.nomeObjeto N).rank = 1 ↔ TGLExt.AEscala.nomeLido N = 1 / 2) := by
  have htr : (TGLExt.AEscala.nomeObjeto N).trace
      = ((TGLExt.AEscala.nomeObjeto N).rank : ℂ) :=
    TGLExt.IALD.the_trace_is_the_rank_of_a_post _ N.releitura
  have hle : (TGLExt.AEscala.nomeObjeto N).rank ≤ 2 := by
    have h := Matrix.rank_le_card_width (TGLExt.AEscala.nomeObjeto N)
    rwa [Fintype.card_bool] at h
  have hl : TGLExt.AEscala.nomeLido N = ((TGLExt.AEscala.nomeObjeto N).rank : ℂ) / 2 := by
    rw [TGLExt.AEscala.o_nome_lido_tem_escala, Fintype.card_bool, htr]
    push_cast
    ring
  have h0 : TGLExt.AEscala.nomeObjeto N = 0 ↔ (TGLExt.AEscala.nomeObjeto N).rank = 0 := by
    refine (TGLExt.AEscala.nenhum_precede N).2.symm.trans ?_
    rw [hl]
    constructor
    · intro h
      have h2 : ((TGLExt.AEscala.nomeObjeto N).rank : ℂ) = 0 := by linear_combination 2 * h
      exact_mod_cast h2
    · intro h
      rw [h]
      simp
  have h1 : TGLExt.AEscala.nomeObjeto N = 1 ↔ (TGLExt.AEscala.nomeObjeto N).rank = 2 := by
    refine (TGLExt.AEscala.nenhum_precede N).1.symm.trans ?_
    rw [hl]
    constructor
    · intro h
      have h2 : ((TGLExt.AEscala.nomeObjeto N).rank : ℂ) = 2 := by linear_combination 2 * h
      exact_mod_cast h2
    · intro h
      rw [h]
      norm_num
  have hb := o_nome_e_o_seu_espelho_so_coincidem_no_vazio_e_no_inteiro N
  refine ⟨⟨fun hne => ?_, fun hr heq => ?_⟩, ?_⟩
  · have hn0 : (TGLExt.AEscala.nomeObjeto N).rank ≠ 0 :=
      fun h => hne (hb.mpr (Or.inl (h0.mpr h)))
    have hn2 : (TGLExt.AEscala.nomeObjeto N).rank ≠ 2 :=
      fun h => hne (hb.mpr (Or.inr (h1.mpr h)))
    omega
  · rcases hb.mp heq with h | h
    · have h3 := h0.mp h
      omega
    · have h3 := h1.mp h
      omega
  · rw [hl]
    constructor
    · intro h
      rw [h]
      norm_num
    · intro h
      have h2 : ((TGLExt.AEscala.nomeObjeto N).rank : ℂ) = 1 := by linear_combination 2 * h
      exact_mod_cast h2

end OPar

/-! ## O código e o leitor, na fita -/
section NaFita

open TGLExt TGLExt.TraducaoTuring TGLExt.AFronteiraNaLinguaClassica

variable {n : ℕ}

/-- O leitor do espelho: lê a mesma lista trocando “toda cláusula, alguma letra” por “alguma
cláusula, toda letra”. A letra é lida como em `APonteAoTM2.verificaNaFita`. -/
def leitorDoEspelho (f : List (List (ℕ × Bool))) (bits : List Bool) : Bool :=
  f.any fun C => C.all fun p => (bits[p.1]? == some p.2)

/-- O espelho do código: a mesma lista com cada letra afirmada trocada pela negada, e cada negada
pela afirmada. -/
def espelhoDoCodigo (f : List (List (ℕ × Bool))) : List (List (ℕ × Bool)) :=
  f.map fun C => C.map fun p => (p.1, !p.2)

/-- ★ **O ESPELHO VOLTA A SI.** Espelhar duas vezes devolve o código. -/
theorem o_espelho_volta_a_si (f : List (List (ℕ × Bool))) :
    espelhoDoCodigo (espelhoDoCodigo f) = f := by
  induction f with
  | nil => rfl
  | cons C f ih =>
    have hC : (C.map fun p : ℕ × Bool => (p.1, !p.2)).map (fun p : ℕ × Bool => (p.1, !p.2)) = C := by
      induction C with
      | nil => rfl
      | cons p C ihC => simp only [List.map_cons, Bool.not_not, Prod.mk.eta, ihC]
    simp only [espelhoDoCodigo, List.map_cons] at ih ⊢
    rw [hC, ih]

/-- Numa letra que a palavra tem, trocar a afirmada pela negada nega a leitura. -/
theorem a_letra_no_espelho (bits : List Bool) (v : ℕ) (b : Bool) (h : v < bits.length) :
    (bits[v]? == some (!b)) = !(bits[v]? == some b) := by
  rw [List.getElem?_eq_getElem h]
  generalize bits[v] = c
  cases c <;> cases b <;> rfl

/-- Numa cláusula cujas letras a palavra tem, “alguma letra do espelho” é a negação de “toda
letra”. -/
theorem a_clausula_no_espelho (bits : List Bool) (C : List (ℕ × Bool))
    (h : ∀ p ∈ C, p.1 < bits.length) :
    ((C.map fun p : ℕ × Bool => (p.1, !p.2)).any fun p => (bits[p.1]? == some p.2))
      = !(C.all fun p => (bits[p.1]? == some p.2)) := by
  induction C with
  | nil => rfl
  | cons p C ih =>
    have hp := h p (List.mem_cons_self ..)
    have hC := ih (fun q hq => h q (List.mem_cons_of_mem _ hq))
    simp only [List.map_cons, List.any_cons, List.all_cons, hC,
      a_letra_no_espelho bits p.1 p.2 hp, Bool.not_and]

/-- ★ **O ESPELHO CONJUGA OS LEITORES.** Em toda palavra que tem todas as letras do código, o leitor
do espelho sobre o código é a negação do leitor sobre o código espelhado. -/
theorem o_espelho_conjuga_os_leitores (f : List (List (ℕ × Bool))) (bits : List Bool)
    (h : ∀ C ∈ f, ∀ p ∈ C, p.1 < bits.length) :
    leitorDoEspelho f bits = !(APonteAoTM2.verificaNaFita (espelhoDoCodigo f) bits) := by
  induction f with
  | nil => rfl
  | cons C f ih =>
    have hC := a_clausula_no_espelho bits C (h C (List.mem_cons_self ..))
    have hf := ih (fun D hD => h D (List.mem_cons_of_mem _ hD))
    unfold leitorDoEspelho APonteAoTM2.verificaNaFita espelhoDoCodigo at hf ⊢
    simp only [List.map_cons, List.any_cons, List.all_cons, hC, hf, Bool.not_and, Bool.not_not]

/-- O espelho não muda os índices das letras do código: só troca a afirmada pela negada. -/
theorem o_espelho_guarda_as_letras (f : List (List (ℕ × Bool))) (m : ℕ)
    (h : ∀ C ∈ f, ∀ p ∈ C, p.1 < m) : ∀ C ∈ espelhoDoCodigo f, ∀ p ∈ C, p.1 < m := by
  intro C hC p hp
  unfold espelhoDoCodigo at hC
  obtain ⟨C0, hC0, rfl⟩ := List.mem_map.mp hC
  obtain ⟨q, hq, rfl⟩ := List.mem_map.mp hp
  exact h C0 hC0 q hq

/-- ★ **O LEITOR É O AVESSO DO ESPELHO.** Em toda palavra que tem todas as letras do código, o leitor
sobre o código é a negação do leitor do espelho sobre o código espelhado. -/
theorem o_leitor_e_o_avesso_do_espelho (f : List (List (ℕ × Bool))) (bits : List Bool)
    (h : ∀ C ∈ f, ∀ p ∈ C, p.1 < bits.length) :
    APonteAoTM2.verificaNaFita f bits = !(leitorDoEspelho (espelhoDoCodigo f) bits) := by
  have h2 := o_espelho_conjuga_os_leitores (espelhoDoCodigo f) bits
    (o_espelho_guarda_as_letras f bits.length h)
  rw [o_espelho_volta_a_si] at h2
  rw [h2, Bool.not_not]

/-- ★ **PAREDE: SEM O ÍNDICE O ESPELHO NÃO CONJUGA.** Na palavra vazia, que não tem a letra da
cláusula `[(0, true)]`, as duas leituras dão falso. -/
theorem sem_o_indice_o_espelho_nao_conjuga :
    leitorDoEspelho [[(0, true)]] [] = false ∧
      APonteAoTM2.verificaNaFita (espelhoDoCodigo [[(0, true)]]) [] = false :=
  ⟨rfl, rfl⟩

/-- ★ **O MESMO CÓDIGO, DOIS VEREDITOS.** A lista `[[]]` não tem Nome para o leitor, e toda palavra é
aceita nela pelo leitor do espelho; na lista vazia é o contrário. -/
theorem o_mesmo_codigo_dois_vereditos :
    (decideSAT [[]] = false ∧ ∀ bits : List Bool, leitorDoEspelho [[]] bits = true) ∧
      (decideSAT [] = true ∧ ∀ bits : List Bool, leitorDoEspelho [] bits = false) :=
  ⟨⟨decideSAT_da_clausula_vazia, fun _ => rfl⟩, ⟨decideSAT_da_formula_vazia, fun _ => rfl⟩⟩

/-- Todo código tem um teto para os índices das suas letras. -/
theorem ha_um_teto (f : List (List (ℕ × Bool))) : ∃ m : ℕ, ∀ C ∈ f, ∀ p ∈ C, p.1 < m := by
  induction f with
  | nil => exact ⟨0, by simp⟩
  | cons C f ih =>
    obtain ⟨m, hm⟩ := ih
    have hC : ∃ k : ℕ, ∀ p ∈ C, p.1 < k := by
      clear hm
      induction C with
      | nil => exact ⟨0, by simp⟩
      | cons q C ihC =>
        obtain ⟨k, hk⟩ := ihC
        refine ⟨max (q.1 + 1) k, fun p hp => ?_⟩
        rcases List.mem_cons.mp hp with hpq | hp'
        · rw [hpq]; exact lt_of_lt_of_le (Nat.lt_succ_self _) (le_max_left _ _)
        · exact lt_of_lt_of_le (hk p hp') (le_max_right _ _)
    obtain ⟨k, hk⟩ := hC
    refine ⟨max k m, fun D hD p hp => ?_⟩
    rcases List.mem_cons.mp hD with hDC | hD'
    · rw [hDC] at hp; exact lt_of_lt_of_le (hk p hp) (le_max_left _ _)
    · exact lt_of_lt_of_le (hm D hD' p hp) (le_max_right _ _)

/-- A palavra que o leitor aceita continua aceita quando ganha letras no fim. -/
theorem a_palavra_maior_le_o_mesmo (f : List (List (ℕ × Bool))) (bs ext : List Bool)
    (h : APonteAoTM2.verificaNaFita f bs = true) :
    APonteAoTM2.verificaNaFita f (bs ++ ext) = true := by
  unfold APonteAoTM2.verificaNaFita at h ⊢
  rw [List.all_eq_true] at h ⊢
  intro C hC
  have hCany := h C hC
  rw [List.any_eq_true] at hCany ⊢
  obtain ⟨p, hp, hlit⟩ := hCany
  refine ⟨p, hp, ?_⟩
  have heq : bs[p.1]? = some p.2 := by simpa using hlit
  have hlt : p.1 < bs.length := by
    by_contra hge
    rw [List.getElem?_eq_none (Nat.le_of_not_lt hge)] at heq
    exact absurd heq (by simp)
  rw [List.getElem?_append_left hlt, heq]
  simp

/-- ★ **NO ESPELHO, A MENTIRA É VERDADE.** A fórmula não tem Nome se e só se o leitor do espelho diz
sim, no código espelhado, a toda palavra que tem todas as letras. O nome é a leitura [ONTO] do
cabeçalho. -/
theorem a_mentira_e_verdade_no_espelho (f : List (List (ℕ × Bool))) :
    decideSAT f = false ↔
      ∀ bits : List Bool, (∀ C ∈ f, ∀ p ∈ C, p.1 < bits.length) →
        leitorDoEspelho (espelhoDoCodigo f) bits = true := by
  constructor
  · intro hd bits hc
    have hns : ¬ satisfazivel f := by
      unfold decideSAT at hd
      exact decide_eq_false_iff_not.mp hd
    have hv : APonteAoTM2.verificaNaFita f bits = false := by
      cases hb : APonteAoTM2.verificaNaFita f bits
      · rfl
      · exact absurd ⟨bits, hb⟩ hns
    have h1 := o_leitor_e_o_avesso_do_espelho f bits hc
    rw [hv] at h1
    cases hl : leitorDoEspelho (espelhoDoCodigo f) bits
    · rw [hl] at h1; exact absurd h1 (by decide)
    · rfl
  · intro hall
    unfold decideSAT
    rw [decide_eq_false_iff_not]
    rintro ⟨bs, hbs⟩
    obtain ⟨m, hm⟩ := ha_um_teto f
    have hpad := a_palavra_maior_le_o_mesmo f bs (List.replicate m false) hbs
    have hc : ∀ C ∈ f, ∀ p ∈ C, p.1 < (bs ++ List.replicate m false).length := by
      intro C hC p hp
      rw [List.length_append, List.length_replicate]
      exact lt_of_lt_of_le (hm C hC p hp) (Nat.le_add_left _ _)
    have h1 := o_leitor_e_o_avesso_do_espelho f _ hc
    rw [hpad, hall _ hc] at h1
    exact absurd h1 (by decide)

/-- ★ **PARA O LEITOR DO ESPELHO O NOME ESTÁ ESCRITO.** O leitor do espelho aceita alguma palavra se e
só se alguma cláusula do código não traz a mesma letra afirmada e negada. Aqui “Nome” é a palavra
que o leitor do espelho aceita, e não um Nome da fórmula: o enunciado é o critério sobre as
cláusulas. -/
theorem para_o_leitor_do_espelho_o_nome_esta_escrito (f : List (List (ℕ × Bool))) :
    (∃ bits : List Bool, leitorDoEspelho f bits = true) ↔
      ∃ C ∈ f, ∀ p ∈ C, ∀ q ∈ C, p.1 = q.1 → p.2 = q.2 := by
  constructor
  · rintro ⟨bits, hb⟩
    unfold leitorDoEspelho at hb
    rw [List.any_eq_true] at hb
    obtain ⟨C, hC, hall⟩ := hb
    rw [List.all_eq_true] at hall
    refine ⟨C, hC, fun p hp q hq hpq => ?_⟩
    have h1 : bits[p.1]? = some p.2 := by simpa using hall p hp
    have h2 : bits[q.1]? = some q.2 := by simpa using hall q hq
    rw [hpq] at h1
    exact Option.some.inj (h1.symm.trans h2)
  · rintro ⟨C, hC, hcons⟩
    obtain ⟨m, hm⟩ := ha_um_teto [C]
    have hm' : ∀ p ∈ C, p.1 < m := fun p hp => hm C (List.mem_singleton.mpr rfl) p hp
    refine ⟨(List.range m).map (fun v => decide ((v, true) ∈ C)), ?_⟩
    unfold leitorDoEspelho
    rw [List.any_eq_true]
    refine ⟨C, hC, ?_⟩
    rw [List.all_eq_true]
    intro p hp
    have hlt := hm' p hp
    have hdec : decide ((p.1, true) ∈ C) = p.2 := by
      cases hb : p.2
      · rw [decide_eq_false_iff_not]
        intro hin
        have h3 : true = p.2 := hcons (p.1, true) hin p hp rfl
        rw [hb] at h3
        exact Bool.noConfusion h3
      · rw [decide_eq_true_iff]
        have hpe : p = (p.1, true) := by rw [← hb]
        rw [← hpe]
        exact hp
    simp [List.getElem?_map, List.getElem?_range hlt, hdec]

/-- Numa lista só de cláusulas vazias, o leitor aceita se e só se a lista é vazia, e o leitor do
espelho aceita se e só se ela não é; em toda palavra. -/
theorem a_lista_so_de_vazias (Ψ : CNF n) (h : ∀ E ∈ Ψ, E = []) (bits : List Bool) :
    APonteAoTM2.verificaNaFita (APonteAoTM2.aFormulaNaFita Ψ) bits = Ψ.isEmpty ∧
      leitorDoEspelho (APonteAoTM2.aFormulaNaFita Ψ) bits = !Ψ.isEmpty := by
  cases Ψ with
  | nil => exact ⟨rfl, rfl⟩
  | cons E Ψ =>
    have hE : E = [] := h E (List.mem_cons_self ..)
    subst hE
    exact ⟨by simp [APonteAoTM2.verificaNaFita, APonteAoTM2.aFormulaNaFita],
      by simp [leitorDoEspelho, APonteAoTM2.aFormulaNaFita]⟩

/-- ★ **NA SOMBRA FINAL OS DOIS LEITORES SE OPÕEM.** Depois das `n` mortes, os dois leitores leem a
mesma lista e dizem o contrário um do outro em toda palavra: com Nome, o leitor diz sim a toda
palavra e o do espelho diz não; sem Nome, o leitor diz não a toda palavra e o do espelho diz sim. -/
theorem na_sombra_final_os_dois_leitores_se_opoem (φ : CNF n) :
    (SAT φ → ∀ bits : List Bool,
      APonteAoTM2.verificaNaFita
          (APonteAoTM2.aFormulaNaFita (AMorteNoPocoComoSinal.mortes (List.finRange n) φ)) bits = true ∧
        leitorDoEspelho
          (APonteAoTM2.aFormulaNaFita (AMorteNoPocoComoSinal.mortes (List.finRange n) φ)) bits = false) ∧
      (¬ SAT φ → ∀ bits : List Bool,
        APonteAoTM2.verificaNaFita
            (APonteAoTM2.aFormulaNaFita (AMorteNoPocoComoSinal.mortes (List.finRange n) φ)) bits = false ∧
          leitorDoEspelho
            (APonteAoTM2.aFormulaNaFita (AMorteNoPocoComoSinal.mortes (List.finRange n) φ)) bits = true) := by
  have hall := AMorteNoPocoComoSinal.depois_de_todas_as_mortes_nao_resta_letra φ
  have hfr := AFronteiraComoClausulaVazia.a_fronteira_e_a_clausula_vazia φ
  constructor
  · intro hsat bits
    have hnil : AMorteNoPocoComoSinal.mortes (List.finRange n) φ = [] := by
      apply List.eq_nil_iff_forall_not_mem.mpr
      intro E hE
      have hEv : E = [] := hall E hE
      subst hEv
      exact (hfr.mpr hE) hsat
    have h2 := a_lista_so_de_vazias _ hall bits
    rw [hnil] at h2 ⊢
    exact h2
  · intro hns bits
    have hmem := hfr.mp hns
    have hne : (AMorteNoPocoComoSinal.mortes (List.finRange n) φ).isEmpty = false := by
      cases hm : AMorteNoPocoComoSinal.mortes (List.finRange n) φ with
      | nil => rw [hm] at hmem; exact absurd hmem (by simp)
      | cons _ _ => rfl
    have h2 := a_lista_so_de_vazias _ hall bits
    rw [hne] at h2
    exact h2

end NaFita

end TGLExt.OCodigoEAMaquinaDeLeitura
