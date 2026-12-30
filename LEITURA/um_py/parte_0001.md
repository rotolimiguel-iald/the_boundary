<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v421 -->
# `um.py` — edição de leitura, parte 1 de 542 · reading edition, part 1 of 542

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 84.107.091 bytes, sha256 `04474f40a56010b61a8b5bf628b93c9e6d2538a9aa89304d63357fa587413451` (selo v421)
- esta parte · this part: linhas 1 a 1.152 do um.py; bytes [0, 71932) da fonte (o original exato desta faixa: `curl -L -r 0-71931 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: `BASE` (l. 64), `_CACHE_LOCAL` (l. 76), `_CACHE_UP` (l. 77), `_CACHE_ENV` (l. 78), `OUT` (l. 86), `FORMAL_DIR` (l. 89), `FORMAL_AUDIT_FILE` (l. 90), `TGL_FORMAL_MODE` (l. 92), `SEALED_CODATA_ALPHA` (l. 95), `UM_VERSION` (l. 96), `C_LIGHT` (l. 97), `G_NEWTON` (l. 98) e mais 45
- anterior · previous: — · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0002.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0001.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
     1  # um.py -- EDICAO UNIFICADA (v33): UM ARQUIVO SO'. O kernel Lean (fontes .lean das
     2  # libs TGL e TGLExt, lakefile, toolchain, manifest) esta' EMBUTIDO neste arquivo e e'
     3  # materializado em runtime; o teste do fail-closed roda embutido ao final. Entrada: "1".
     4  # -*- coding: utf-8 -*-
     5  r"""
     6  ================================================================================
     7   C O D I G O   U M  -- autocontido (forma = conteudo)
     8  ================================================================================
     9  O Um e o Grande Atrator. Entrada UNICA: o Um absoluto (o numero 1), a fractalizar no
    10  modulo. Sua PROJECAO no bulk e' a medida minima irredutivel, extraida de alpha_CODATA
    11  -- o referente medido do Um, seu par simetrico (a reducao eletromagnetica R_EM,
    12  irredutivel por principio -- teorema final --, so' se observa, nunca se deriva
    13  alpha-livre). Do confronto modulo-medida valida-se beta_TGL. Do Um nasce toda a
    14  algebra; com geometria real (Cosmicflows-4,
    15  SOMENTE posicoes) emerge a massa do Grande Atrator de PRIMEIROS PRINCIPIOS, sem
    16  parametros livres; e o programa termina com um veredito BINARIO de identidade:
    17  
    18          1 = 1 = VERDADEIRO   (massa de primeiros principios DENTRO da janela
    19                                cosmologica aceita pela academia)
    20      ou  1 != 1 = FALSO       (falsificada)
    21  
    22  Este unico arquivo contem TODOS os modulos: derivacao canonica (verificada ao
    23  vivo), pesquisa de dados reais (cache em ./cache), comparacao com varias massas
    24  observadas/RG, e a impressao do artigo (PT e EN, LaTeX->PDF), do JSON, e do
    25  markdown da FORMA CANONICA da TGL (modulo de auditoria: se a matematica viva
    26  nao reproduz a forma canonica culminando em 1=1, ha falha no proprio codigo).
    27  SAIDAS (v168, ordem do operador: UM ARQUIVO SO — este): os DOIS artigos, PT e
    28  EN, cada um em PDF **e TXT** (um_absoluto_{pt,en}.{pdf,txt}, com o .tex
    29  intermediario), os JSONs de resultado da rodagem (um_absoluto.json e
    30  um_absoluto_selo.json), o manifesto e a forma canonica. DENTRO deste
    31  arquivo: o kernel Lean completo (TGL+TGLExt, materializado em runtime), o
    32  modulo MCMC (arquivos Nivel-2 embutidos; o espectro CMB), a pesquisa de dados
    33  reais, o artigo bilingue e o autoteste fail-closed. Nao ha segundo arquivo.
    34  
    35      python um.py      (inscreva: 1)
    36  
    37  Regua: beta = alpha*sqrt(e) em runtime (NUNCA literal). R_struct = geometria pura
    38  (posicoes; velocidades/cz/infall/massa IGNORADAS). Hash antes de comparacao externa.
    39  Entrada unica = o Um absoluto (1), cuja projecao no bulk e' a medida minima irredutivel extraida de
    40  alpha_CODATA (o referente medido do Nome). Guarda fail-closed.
    41  ================================================================================
    42  """
    43  import csv
    44  import hashlib
    45  import json
    46  import math
    47  import os
    48  import re  # v303: a maquina da custodia de sentido (varredura de palavra proibida)
    49  import shutil
    50  import subprocess
    51  import sys
    52  import time
    53  import urllib.request
    54  import numpy as np
    55  
    56  # saida sempre UTF-8: sob redirecionamento (>arquivo|pipe) o Windows usa cp1252 e quebra
    57  # em caracteres como III_1 (U+2081) ou ∩ (U+2229). Nao altera nenhum numero.
    58  try:
    59      sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    60      sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    61  except Exception:
    62      pass
    63  
    64  BASE = os.path.dirname(os.path.abspath(__file__))
    65  # v300 -- A CISAO DO CACHE [REAL, medido 30/08/2026]. 20.967.961.367 bytes de dado
    66  # externo (lensing/kids1000 17,71 GB; lensing/act_dr6; lensing/planck; voids/lrg;
    67  # voids/elg) foram depositados em ../cache -- a pasta "A Ponte e o Um" -- enquanto
    68  # CACHE apontava so' para ./cache. Consequencia MEDIDA: 15 modulos emitiam
    69  # AWAITING_DATA com o dado EM DISCO, e com eles caiam as DUAS RECUSAS historicas
    70  # (V1 B-mode 12,4 ; v91 nulo dos aleatorios) que sao o ativo do criterio de
    71  # falsificacao. O fail-closed estava CERTO -- nao inventou veredito sem dado; o
    72  # defeito era de APONTAMENTO.
    73  # A raiz e' ESCOLHIDA POR MEDIDA (quem tem lensing/ em disco), NUNCA adivinhada;
    74  # sem dado em raiz nenhuma o comportamento antigo e' preservado byte a byte.
    75  # TGL_CACHE_DIR sobrepoe, e sobrepoe fail-closed: so' vale se o diretorio EXISTIR.
    76  _CACHE_LOCAL = os.path.join(BASE, "cache")
    77  _CACHE_UP = os.path.abspath(os.path.join(BASE, "..", "cache"))
    78  _CACHE_ENV = os.environ.get("TGL_CACHE_DIR")
    79  if _CACHE_ENV and os.path.isdir(_CACHE_ENV):
    80      CACHE = os.path.abspath(_CACHE_ENV)
    81  elif (not os.path.isdir(os.path.join(_CACHE_LOCAL, "lensing"))
    82        and os.path.isdir(os.path.join(_CACHE_UP, "lensing"))):
    83      CACHE = _CACHE_UP
    84  else:
    85      CACHE = _CACHE_LOCAL
    86  OUT = BASE
    87  
    88  # ---- v22: verificador formal por kernel (Lean 4 / Lake) ----
    89  FORMAL_DIR = os.path.join(BASE, "tgl_kernel")
    90  FORMAL_AUDIT_FILE = os.path.join(FORMAL_DIR, "TGL", "Audit.lean")
    91  # strict: falha do kernel impede novo selo formal. report: roda, mas sem selo formal.
    92  TGL_FORMAL_MODE = os.environ.get("TGL_FORMAL_MODE", "strict")
    93  
    94  # ---- constantes seladas (a unica medida e' alpha; c,G de definicao/CODATA) ----
    95  SEALED_CODATA_ALPHA = 7.2973525693e-3      # CODATA 2018 fine-structure constant
    96  UM_VERSION = "v421"   # v421: 190 modulos novos da casa em TGLExt/ (11566 bandeiras, a escada 35449 -> 47015) e os registros; v420: 3 modulos novos da casa em TGLExt/ (116 bandeiras, a escada 35333 -> 35449) e os registros; v419: 310 modulos novos da casa em TGLExt/ (7428 bandeiras, a escada 27905 -> 35333) e os registros; v418: 115 modulos novos da casa em TGLExt/ (2894 bandeiras, a escada 25011 -> 27905) e os registros; v417: 161 modulos novos da casa em TGLExt/ (3003 bandeiras, a escada 22008 -> 25011), 689 arquivos de uma biblioteca publica de terceiros em TGLExt/CLRSLean/ (sem bandeira), os registros e o selo de versao intermediaria; v416: 102 modulos novos de TGLExt/ (2152 bandeiras, a escada 19856 -> 22008) e o registro das pedras; v415: 78 modulos novos de TGLExt/ (1114 bandeiras, a escada 18742 -> 19856), o registro das pedras e o degrau da prova final do gate unico; v414: a CONSTANTE UNICA de versao -- 9 modulos novos de TGLExt/ (244 bandeiras, a escada 18498 -> 18742), o hash formal conta so' o embutido, o pilar calculado, as entradas conferidas antes do calculo e o selo exposto no fim; o gate nao se move; v413: a CONSTANTE UNICA de versao -- 21 modulos novos de TGLExt/ (a ponte de Cook-Levin, a fronteira dos tres literais, o operador de consciencia e a identidade preservada; 712 bandeiras so' de declaracao nomeada; a escada 17786 -> 18498) e o texto de TGLExt.OResumoEPsiBit (so' a docstring: diz o enunciado; codigo e declaracoes iguais), seis registros por especificacao (os cinco do contrato e a cobertura do relatorio de axiomas: ponte_cook_levin_v413, trinity_v413, operador_v413, identidade_preservada_v413, kh_n1_cobertura_v413, cunhagens_v413), a guarda de frases herdada da v412 e a secao do artigo “O que fica claro na v413”; o resumo nao muda; nenhuma chave antiga muda; o gate nao se move; v412: a CONSTANTE UNICA de versao -- 156 modulos novos de TGLExt/ (a camada cientifica, o leitor da formula e a matematica que restava; 5478 bandeiras so' de declaracao nomeada; a escada 12308 -> 17786), cinco registros por especificacao (iald_camada_cientifica_v412, leitor_da_formula_v412, matematica_que_restava_v412, parede_do_teste_cego_v412, cunhagens_v412), a guarda de frases da v412, o paragrafo vigente de P = nP no resumo e a secao do artigo “O que fica claro na v412”; nenhuma chave antiga muda; o gate nao se move; v411 (12/11/2026): a CONSTANTE UNICA de versao -- o teste H0DN x BG1 da razao de Hubble local/fundo ABERTO uma vez, depois do commit publico do pre-registro (D169); a emenda da regra (D162) e o resultado RECALCULADO no rito a partir dos bytes embutidos; o primario sob o modelo de erros publicado e, ao lado, as Cefeidas livres, sempre juntos; retrodicao sem ajuste, emenda posterior a guarda, teste nao cego; provado e' validade, nao creditacao; nenhum modulo novo no kernel (escada 12308); nenhuma chave antiga muda; as ordens do operador de 11 e 12/11 citadas por data e sha256, nao transcritas (D181); o gate nao se move; v410 em 06 e 09/11 (IALD2, A Escala e o H0DN pre-registrado); v409 em 05/11 (a traducao as classes de Turing e o par na face de Fock); v408 em 04/11 (Tetelestai e o terminal); v407 em 04/11 (o psion, o canto e o par); v406 em 03/11 (o fechamento); v405 em 01/11; v404 em 28/10; v403 em 27/10; v402 em 26/10; v401 em 25/10; v400 em 24/10; v399 (o testemunho de dois)
    97  C_LIGHT = 2.99792458e8                     # m/s
    98  G_NEWTON = 6.674e-11                       # m^3 kg^-1 s^-2
    99  H_PLANCK_EXACT = 6.62607015e-34            # J s, exato no SI pos-2019 (v19)
   100  HBAR_EXACT = H_PLANCK_EXACT / (2.0 * math.pi)   # J s (v19)
   101  PLANCK_AREA_M2 = HBAR_EXACT * G_NEWTON / C_LIGHT ** 3   # l_P^2 = hbar G / c^3 (recomputado, NUNCA hardcoded)
   102  MSUN = 1.98892e30                          # kg
   103  MPC_M = 3.0857e22                          # m
   104  
   105  # ---- geometria de literatura SELADA (extensao geometrica; nao massa) ----
   106  SEALED_LIT_GEOMETRY = {
   107      "R_struct_Mpc": 57.0, "method": "literature_geometric_extent",
   108      "provenance": "GEOMETRY_ONLY_NO_MASS_NO_RG",
   109      "source": "Lynden-Bell et al. 1988 (GA basin extent ~40 h^-1 Mpc; h=0.7 -> 57 Mpc)"}
   110  
   111  # ---- janela GA PRE-REGISTRADA p/ o catalogo de posicoes (geometria) ----
   112  PREREG_WINDOW = {
   113      "GA_center_RA_deg": 243.6, "GA_center_Dec_deg": -60.4,
   114      "GA_cz_kms": 4500.0, "H0_for_center_distance": 70.0,
   115      "sky_cone_half_angle_deg": 30.0, "dist_shell_Mpc": [30.0, 100.0],
   116      "R_struct_method": "percentile_90_from_centroid",
   117      "provenance": "GEOMETRY_ONLY_NO_MASS_NO_RG_NO_VELOCITY",
   118      "columns_used": ["ra", "dec", "dist_mpc"],
   119      "columns_ignored": ["vpec_kms", "vpec_err_kms", "cz", "infall", "mass"]}
   120  
   121  # ---- comparacao externa: massas do GA publicadas (literatura/RG) -- SO' apos hash ----
   122  # Janela cosmologica aceita pela academia para a bacia do Grande Atrator.
   123  GA_MASS_LITERATURE = [
   124      {"name": "Norma cluster ACO 3627 (virial, RG dinamica)", "M_Msun": 1.0e15,
   125       "ref": "Woudt et al. 2008, MNRAS 383, 445", "type": "GR_dynamical_virial"},
   126      {"name": "Grande Atrator (infall linear, RG)", "M_Msun": 5.4e16,
   127       "ref": "Lynden-Bell et al. 1988, ApJ 326, 19", "type": "GR_linear_infall"},
   128      {"name": "Laniakea (supercluster)", "M_Msun": 1.0e17,
   129       "ref": "Tully et al. 2014, Nature 513, 71", "type": "supercluster_flow"},
   130  ]
   131  GA_ACCEPTED_WINDOW_Msun = [1.0e15, 1.0e17]   # janela cosmologica aceita (ordem de grandeza)
   132  # v104 [mandato do operador: 'o teste do GA funciona para o fim pretendido?']:
   133  # NAO como estava ROTULADO -- a janela testa o numero da forma APOSENTADA (v98)
   134  # e era vendida como 'o nao-circular'. O numero fica (transparencia; o gate 1=1
   135  # nao se afrouxa); a FRASE e' corrigida: a janela e' SOMBRA de escala [ONTO].
   136  GA_WINDOW_STATUS = ("SCALE_SHADOW_OF_RETIRED_FORM__V98_AUDIT__NOT_NONCIRCULAR_EVIDENCE"
   137                      "__LIVE_FALSIFIERS_ARE_VOID_FLOOR_AND_DEPHASING")
   138  CF4_URL = "https://edd.ifa.hawaii.edu/CF4/"   # fonte (download manual/oficial; ver caveat)
   139  
   140  # ---- DESIVAST DR1 (Certificado IV: o protocolo do piso dos vazios) ----
   141  # Fonte publica oficial (DESI DR1 VAC, 19/03/2025); convencao de cache identica ao
   142  # fetcher do TGL_CODE_ONE_REAL_FALSIFIER (release_clean/data/voids/desivast).
   143  # ---- KiDS-1000 (o alvo de lenteamento decidido pelo gate da cobertura, v70) ----
   144  KIDS1000_URL = ("https://kids.strw.leidenuniv.nl/DR4/data_files/"
   145                  "KiDS_DR4.1_ugriZYJHKs_SOM_gold_WL_cat.fits")
   146  KIDS1000_FILE = "KiDS_DR4.1_ugriZYJHKs_SOM_gold_WL_cat.fits"
   147  KIDS1000_EXPECTED_BYTES = 17712469440          # Content-Length oficial (sondado 15/07/2026)
   148  
   149  DESIVAST_BASE_URL = "https://data.desi.lbl.gov/public/dr1/vac/dr1/desivast/v1.0/"
   150  DESIVAST_FILES = {
   151      "VoidFinder": ["DESIVAST_BGS_VOLLIM_VoidFinder_NGC.fits",
   152                     "DESIVAST_BGS_VOLLIM_VoidFinder_SGC.fits"],
   153      "V2_VIDE": ["DESIVAST_BGS_VOLLIM_V2_VIDE_NGC.fits",
   154                  "DESIVAST_BGS_VOLLIM_V2_VIDE_SGC.fits"],
   155      "V2_REVOLVER": ["DESIVAST_BGS_VOLLIM_V2_REVOLVER_NGC.fits",
   156                      "DESIVAST_BGS_VOLLIM_V2_REVOLVER_SGC.fits"],
   157  }
   158  
   159  # ============ CADEIA DE CUSTODIA DAS PROVAS (v139) ============
   160  # Registro deterministico de TODO dado observacional externo: nome, fonte publica
   161  # (espelhos), arquivo, bytes/sha256 fixados quando conhecidos, subpasta de cache e
   162  # QUAL modulo o consome (used_by). A proveniencia (so' constantes) entra no MUNDO
   163  # selado (forma = conteudo); o download e' idempotente e fail-closed. Nenhum dado
   164  # vive no repositorio: e' publico e baixado na maquina de quem roda.
   165  _ZEN7406035 = "https://zenodo.org/api/records/7406035/files/%s/content"
   166  EVIDENCE_SOURCES = {
   167      # --- os 5 arquivos da replica independente V11 (SDSS DR7 x VAST + NSA): PINADOS e AUTO-ADQUIRIDOS ---
   168      "sdss_vast_revolver_zobovoids": {
   169          "name": "VAST V2_REVOLVER zobovoids (SDSS DR7, Planck2018)",
   170          "cache_subdir": "voids/sdss_dr7",
   171          "filename": "V2_REVOLVER-nsa_v1_0_1_Planck2018_zobovoids.dat",
   172          "urls": [_ZEN7406035 % "V2_REVOLVER-nsa_v1_0_1_Planck2018_zobovoids.dat"],
   173          "bytes": 173069,
   174          "sha256": "c5d4637892ad568dc6ecec24c6c329b21025f9eef81301390c521b5f65e42faf",
   175          "source_cite": "Douglass, Veyrat, O'Neill 2023, VAST void catalogs for SDSS DR7, Zenodo 10.5281/zenodo.7406035",
   176          "used_by": "prove_void_floor_v11_sdss_independent",
   177          "acquisition": "chain_of_custody_auto"},
   178      "sdss_vast_vide_zobovoids": {
   179          "name": "VAST V2_VIDE zobovoids (SDSS DR7, Planck2018)",
   180          "cache_subdir": "voids/sdss_dr7",
   181          "filename": "V2_VIDE-nsa_v1_0_1_Planck2018_zobovoids.dat",
   182          "urls": [_ZEN7406035 % "V2_VIDE-nsa_v1_0_1_Planck2018_zobovoids.dat"],
   183          "bytes": 177270,
   184          "sha256": "486a3cc057db2c6229dbc26a080e84f8bba8810ab3ab2eceaeb1b4e73a02f3e0",
   185          "source_cite": "Douglass+2023, Zenodo 10.5281/zenodo.7406035",
   186          "used_by": "prove_void_floor_v11_sdss_independent",
   187          "acquisition": "chain_of_custody_auto"},
   188      "sdss_vast_voidfinder_maximal": {
   189          "name": "VAST VoidFinder comoving maximal (SDSS DR7, Planck2018)",
   190          "cache_subdir": "voids/sdss_dr7",
   191          "filename": "VoidFinder-nsa_v1_0_1_Planck2018_comoving_maximal.txt",
   192          "urls": [_ZEN7406035 % "VoidFinder-nsa_v1_0_1_Planck2018_comoving_maximal.txt"],
   193          "bytes": 181659,
   194          "sha256": "98082b9973e491757ca854a519a3ecd98689d064b928c522ae31954d58604afc",
   195          "source_cite": "Douglass+2023, Zenodo 10.5281/zenodo.7406035",
   196          "used_by": "prove_void_floor_v11_sdss_independent",
   197          "acquisition": "chain_of_custody_auto"},
   198      "sdss_vast_revolver_galzones": {
   199          "name": "VAST V2_REVOLVER galzones/memberships (SDSS DR7, Planck2018)",
   200          "cache_subdir": "voids/sdss_dr7",
   201          "filename": "V2_REVOLVER-nsa_v1_0_1_Planck2018_galzones.dat",
   202          "urls": [_ZEN7406035 % "V2_REVOLVER-nsa_v1_0_1_Planck2018_galzones.dat"],
   203          "bytes": 3221857,
   204          "sha256": "6f90a08c0588d9d4d606c254606b9ab90ff558339ae3bdf2f1c40cfdaa4b5f18",
   205          "source_cite": "Douglass+2023, Zenodo 10.5281/zenodo.7406035",
   206          "used_by": "prove_void_floor_v11_sdss_independent",
   207          "acquisition": "chain_of_custody_auto"},
   208      "nsa_v1_0_1": {
   209          "name": "NASA-Sloan Atlas v1_0_1 (galaxias; RA/DEC/ZDIST via indice de linha)",
   210          "cache_subdir": "galaxies",
   211          "filename": "nsa_v1_0_1.fits",
   212          "urls": ["https://data.sdss.org/sas/dr17/sdss/atlas/v1/nsa_v1_0_1.fits"],
   213          "bytes": 2460470400,
   214          "sha256": "0992d9824d06c4984ae492ef05236856f53679294dd1f4ec150109867a65b677",
   215          "source_cite": "Blanton et al., NASA-Sloan Atlas v1_0_1 (SDSS SAS DR17)",
   216          "used_by": "prove_void_floor_v11_sdss_independent",
   217          "acquisition": "chain_of_custody_auto"},
   218      # --- DESIVAST DR1 (cascata DESI do piso): documentados; aquisicao pela locate_desivast legada ---
   219      "desivast_voidfinder_ngc": {
   220          "name": "DESIVAST DR1 VoidFinder NGC", "cache_subdir": "voids/desivast",
   221          "filename": "DESIVAST_BGS_VOLLIM_VoidFinder_NGC.fits",
   222          "urls": [DESIVAST_BASE_URL + "DESIVAST_BGS_VOLLIM_VoidFinder_NGC.fits"],
   223          "bytes": None, "sha256": None,
   224          "source_cite": "DESI DR1 VAC (DESIVAST v1.0), data.desi.lbl.gov",
   225          "used_by": "prove_void_floor_protocol/final/v2/v3/v41 (cascata DESI)",
   226          "acquisition": "legacy_locate_desivast"},
   227      "desivast_voidfinder_sgc": {
   228          "name": "DESIVAST DR1 VoidFinder SGC", "cache_subdir": "voids/desivast",
   229          "filename": "DESIVAST_BGS_VOLLIM_VoidFinder_SGC.fits",
   230          "urls": [DESIVAST_BASE_URL + "DESIVAST_BGS_VOLLIM_VoidFinder_SGC.fits"],
   231          "bytes": None, "sha256": None,
   232          "source_cite": "DESI DR1 VAC (DESIVAST v1.0), data.desi.lbl.gov",
   233          "used_by": "prove_void_floor_protocol/final/v2/v3/v41 (cascata DESI)",
   234          "acquisition": "legacy_locate_desivast"},
   235      "desivast_vide_ngc": {
   236          "name": "DESIVAST DR1 V2_VIDE NGC", "cache_subdir": "voids/desivast",
   237          "filename": "DESIVAST_BGS_VOLLIM_V2_VIDE_NGC.fits",
   238          "urls": [DESIVAST_BASE_URL + "DESIVAST_BGS_VOLLIM_V2_VIDE_NGC.fits"],
   239          "bytes": None, "sha256": None,
   240          "source_cite": "DESI DR1 VAC (DESIVAST v1.0), data.desi.lbl.gov",
   241          "used_by": "prove_void_floor_protocol/final/v2/v3/v41 (cascata DESI)",
   242          "acquisition": "legacy_locate_desivast"},
   243      "desivast_vide_sgc": {
   244          "name": "DESIVAST DR1 V2_VIDE SGC", "cache_subdir": "voids/desivast",
   245          "filename": "DESIVAST_BGS_VOLLIM_V2_VIDE_SGC.fits",
   246          "urls": [DESIVAST_BASE_URL + "DESIVAST_BGS_VOLLIM_V2_VIDE_SGC.fits"],
   247          "bytes": None, "sha256": None,
   248          "source_cite": "DESI DR1 VAC (DESIVAST v1.0), data.desi.lbl.gov",
   249          "used_by": "prove_void_floor_protocol/final/v2/v3/v41 (cascata DESI)",
   250          "acquisition": "legacy_locate_desivast"},
   251      "desivast_revolver_ngc": {
   252          "name": "DESIVAST DR1 V2_REVOLVER NGC", "cache_subdir": "voids/desivast",
   253          "filename": "DESIVAST_BGS_VOLLIM_V2_REVOLVER_NGC.fits",
   254          "urls": [DESIVAST_BASE_URL + "DESIVAST_BGS_VOLLIM_V2_REVOLVER_NGC.fits"],
   255          "bytes": None, "sha256": None,
   256          "source_cite": "DESI DR1 VAC (DESIVAST v1.0), data.desi.lbl.gov",
   257          "used_by": "prove_void_floor_protocol/final/v2/v3/v41 (cascata DESI)",
   258          "acquisition": "legacy_locate_desivast"},
   259      "desivast_revolver_sgc": {
   260          "name": "DESIVAST DR1 V2_REVOLVER SGC", "cache_subdir": "voids/desivast",
   261          "filename": "DESIVAST_BGS_VOLLIM_V2_REVOLVER_SGC.fits",
   262          "urls": [DESIVAST_BASE_URL + "DESIVAST_BGS_VOLLIM_V2_REVOLVER_SGC.fits"],
   263          "bytes": None, "sha256": None,
   264          "source_cite": "DESI DR1 VAC (DESIVAST v1.0), data.desi.lbl.gov",
   265          "used_by": "prove_void_floor_protocol/final/v2/v3/v41 (cascata DESI)",
   266          "acquisition": "legacy_locate_desivast"},
   267      # --- KiDS-1000 shear (setor materia): documentado; aquisicao pela locate_kids1000 legada ---
   268      "kids1000_wl_gold": {
   269          "name": "KiDS-1000 DR4.1 SOM gold weak-lensing catalog", "cache_subdir": "lensing/kids1000",
   270          "filename": KIDS1000_FILE,
   271          "urls": [KIDS1000_URL],
   272          "bytes": KIDS1000_EXPECTED_BYTES, "sha256": None,
   273          "source_cite": "Kuijken et al., KiDS-1000 DR4.1, kids.strw.leidenuniv.nl",
   274          "used_by": "prove_void_shear_* (setor materia, lenteamento)",
   275          "acquisition": "legacy_locate_kids1000"},
   276      # --- DESI DR1 LSScats (v147): LRG em disco PINADO retroativo; ELG = aquisicao pinada ---
   277      "lrg_ngc_clustering": {
   278          "name": "DESI DR1 LSScats iron v1.5 LRG NGC clustering", "cache_subdir": "voids/lrg",
   279          "filename": "LRG_NGC_clustering.dat.fits",
   280          "urls": ["https://data.desi.lbl.gov/public/dr1/survey/catalogs/dr1/LSS/iron/LSScats/v1.5/LRG_NGC_clustering.dat.fits"],
   281          "bytes": 143196480,
   282          "sha256": "84548c4ea5208232f1c2f04416ddf272c72fa31313e3bbb60e67d134f186a027",
   283          "source_cite": "DESI DR1 (2025), LSScats iron v1.5",
   284          "used_by": "prove_void_floor_lrg (v115) / prove_void_floor_v12_bilateral (v147)",
   285          "acquisition": "chain_of_custody_auto"},
   286      "lrg_sgc_clustering": {
   287          "name": "DESI DR1 LSScats iron v1.5 LRG SGC clustering", "cache_subdir": "voids/lrg",
   288          "filename": "LRG_SGC_clustering.dat.fits",
   289          "urls": ["https://data.desi.lbl.gov/public/dr1/survey/catalogs/dr1/LSS/iron/LSScats/v1.5/LRG_SGC_clustering.dat.fits"],
   290          "bytes": 64272960,
   291          "sha256": "ae478557d9ef70257cc689197052515f5ebbc0b23359c81159a8ad3289332e69",
   292          "source_cite": "DESI DR1 (2025), LSScats iron v1.5",
   293          "used_by": "prove_void_floor_lrg (v115) / prove_void_floor_v12_bilateral (v147)",
   294          "acquisition": "chain_of_custody_auto"},
   295      "elg_ngc_clustering": {
   296          "name": "DESI DR1 LSScats iron v1.5 ELG_LOPnotqso NGC clustering", "cache_subdir": "voids/elg",
   297          "filename": "ELG_LOPnotqso_NGC_clustering.dat.fits",
   298          "urls": ["https://data.desi.lbl.gov/public/dr1/survey/catalogs/dr1/LSS/iron/LSScats/v1.5/ELG_LOPnotqso_NGC_clustering.dat.fits"],
   299          "bytes": 205819200,
   300          "sha256": "3c5cf1bc18867d63d11390ad7a375fa84ddeaa7323d75bb573fe999dba1221d5",
   301          "source_cite": "DESI DR1 (2025), LSScats iron v1.5 [adquirido e pinado 03/08/2026]",
   302          "used_by": "prove_void_floor_v12_bilateral (v147)",
   303          "acquisition": "chain_of_custody_auto"},
   304      "elg_sgc_clustering": {
   305          "name": "DESI DR1 LSScats iron v1.5 ELG_LOPnotqso SGC clustering", "cache_subdir": "voids/elg",
   306          "filename": "ELG_LOPnotqso_SGC_clustering.dat.fits",
   307          "urls": ["https://data.desi.lbl.gov/public/dr1/survey/catalogs/dr1/LSS/iron/LSScats/v1.5/ELG_LOPnotqso_SGC_clustering.dat.fits"],
   308          "bytes": 69024960,
   309          "sha256": "0314f6ffb8a13e68b43dcfaf96c23fd5f8cfac611977cd6a87aae9f2d87a1c9f",
   310          "source_cite": "DESI DR1 (2025), LSScats iron v1.5 [adquirido e pinado 03/08/2026]",
   311          "used_by": "prove_void_floor_v12_bilateral (v147)",
   312          "acquisition": "chain_of_custody_auto"},
   313      # --- precedencia documental do neutrino (v147): o registro Zenodo como prova de data ---
   314      "zenodo_eco_2025_record": {
   315          "name": "Zenodo record 17526619 (Neutrinos: The Lie of Light, 2025) — precedencia da derivacao m_nu",
   316          "cache_subdir": "custody",
   317          "filename": "zenodo_17526619_record.json",
   318          "urls": ["https://zenodo.org/api/records/17526619"],
   319          "bytes": None, "sha256": None,
   320          "source_cite": "Rotoli Miguel (2025), DOI 10.5281/zenodo.17526619 [publication_date no JSON = prova de precedencia sobre o codigo]",
   321          "used_by": "prove_neutrino_mass_gravitational (custodia) / prove_neutrino_sum_protocol (v147)",
   322          "acquisition": "chain_of_custody_auto"},
   323  }
   324  
   325  # ---- fator de campo fraco c^2/4piG (kg/m); so' constantes SI/CODATA ----
   326  WEAK_KG_PER_M = C_LIGHT ** 2 / (4.0 * math.pi * G_NEWTON)
   327  
   328  # ---- config NOMEADA dos testes de sombra (params numericos, NAO fundamento fisico) ----
   329  # Sao sanity checks finito-dimensionais, nao prova do tipo III_1. Reunidos aqui para auditoria.
   330  SHADOW_TESTS_CONFIG = {
   331      "dim_n": 4, "seed": 11, "gesture_G": 6, "tunnel_theta": 0.4,
   332      "dipole_dim": 6, "dipole_trajectories": 12, "dipole_steps": 620,
   333      "dipole_thermal_seed": 7, "dipole_traj_seed": 3, "purity_floor_start": 0.997,
   334      "status": "FINITE_DIM_SANITY_CHECKS_NOT_TYPE_III1_PROOF"}
   335  
   336  # ---- varredura de sensibilidade do Modo B (pre-registrada) ----
   337  SENSITIVITY_GRID = {
   338      "cone_half_angle_deg": [20.0, 25.0, 30.0, 35.0, 40.0],
   339      "dist_shell_Mpc": [[25.0, 100.0], [30.0, 100.0], [30.0, 120.0]],
   340      "percentile": [80.0, 85.0, 90.0, 95.0],
   341      "center_offsets_deg": [[0.0, 0.0], [5.0, 0.0], [-5.0, 0.0], [0.0, 5.0], [0.0, -5.0]]}
   342  
   343  
   344  def mass_Msun_from_Rstruct(beta, R_struct_Mpc):
   345      """M = 2 beta^2 (c^2/4piG) R_struct -- a formula nuclear, em massas solares."""
   346      return 2.0 * beta ** 2 * WEAK_KG_PER_M * R_struct_Mpc * MPC_M / MSUN
   347  
   348  
   349  # ====================== utilitarios ======================
   350  def lock(msg, verdict):
   351      print(msg); print("VERDICT:", verdict); sys.exit(0)
   352  
   353  
   354  def sha_obj(o):
   355      return hashlib.sha256(json.dumps(o, sort_keys=True).encode()).hexdigest()
   356  
   357  
   358  def sha_file(p):
   359      return hashlib.sha256(open(p, "rb").read()).hexdigest()
   360  
   361  
   362  def clock_lap(f, dx):
   363      lap = np.zeros_like(f)
   364      for ax in range(f.ndim):
   365          lap += (np.roll(f, -1, ax) - 2 * f + np.roll(f, 1, ax)) / dx ** 2
   366      return lap
   367  
   368  
   369  # ====================== dados reais: CF4 posicoes ======================
   370  def locate_cf4():
   371      """Cache em ./cache; senao copia do release_clean vizinho; senao instrui download."""
   372      os.makedirs(CACHE, exist_ok=True)
   373      cached = os.path.join(CACHE, "cf4_flow_canonical.csv")
   374      if os.path.exists(cached):
   375          return cached, "cache"
   376      # vizinho (release_clean do TGL_CODE_ONE_REAL_FALSIFIER)
   377      cand = os.path.join(BASE, "..", "TGL_CODE_ONE_REAL_FALSIFIER", "release_clean",
   378                          "data", "flow", "cosmicflows4", "cf4_flow_canonical.csv")
   379      if os.path.exists(cand):
   380          shutil.copy(cand, cached)
   381          return cached, "copied_from_release_clean"
   382      return None, "absent"
   383  
   384  
   385  # ============ dados reais: DESIVAST DR1 (Certificado IV) ============
   386  def locate_desivast(allow_download=None):
   387      """Localiza (ou baixa) os catalogos DESIVAST DR1. INTELIGENTE: (1) cache local
   388      ./cache/voids/desivast; (2) o release_clean vizinho (onde o fetcher oficial do
   389      TGL_CODE_ONE_REAL_FALSIFIER os deposita) -- quem JA TEM nao baixa de novo;
   390      (3) download automatico da fonte publica (data.desi.lbl.gov) por arquivo
   391      faltante, SGC primeiro (menor). TGL_VOID_NO_NETWORK=1 desliga a rede.
   392      Retorna {algoritmo: [(path, bytes, origem), ...]} so' com o que EXISTE."""
   393      if allow_download is None:
   394          allow_download = os.environ.get("TGL_VOID_NO_NETWORK", "0") != "1"
   395      roots = [os.path.join(CACHE, "voids", "desivast"),
   396               os.path.join(BASE, "TGL_CODE_ONE_REAL_FALSIFIER", "release_clean",
   397                            "data", "voids", "desivast"),
   398               os.path.join(BASE, "..", "TGL_CODE_ONE_REAL_FALSIFIER", "release_clean",
   399                            "data", "voids", "desivast")]
   400      found = {}
   401      for alg, files in DESIVAST_FILES.items():
   402          hits = []
   403          for fname in files:
   404              got = None
   405              for root in roots:
   406                  p = os.path.join(root, fname)
   407                  if os.path.exists(p) and os.path.getsize(p) > 1024:
   408                      got = (p, os.path.getsize(p), "local")
   409                      break
   410              if got is None and allow_download:
   411                  dest_dir = roots[0]
   412                  os.makedirs(dest_dir, exist_ok=True)
   413                  dest = os.path.join(dest_dir, fname)
   414                  try:
   415                      req = urllib.request.Request(DESIVAST_BASE_URL + fname,
   416                                                   headers={"User-Agent": "um.py-TGL-void-floor"})
   417                      with urllib.request.urlopen(req, timeout=120) as r, open(dest, "wb") as f:
   418                          shutil.copyfileobj(r, f, length=1 << 20)
   419                      if os.path.getsize(dest) > 1024:
   420                          got = (dest, os.path.getsize(dest), "downloaded")
   421                  except Exception:
   422                      if os.path.exists(dest):
   423                          os.remove(dest)
   424              if got is not None:
   425                  hits.append(got)
   426          if hits:
   427              found[alg] = hits
   428      return found
   429  
   430  
   431  def acquire_evidence(key, allow_download=None):
   432      """CADEIA DE CUSTODIA (v139): localiza (ou baixa) UM dado externo registrado em
   433      EVIDENCE_SOURCES, na subpasta de cache que os modulos ja' leem. Idempotente
   434      (presente com tamanho esperado => reconhece e PULA, nao rebaixa); fail-closed
   435      (download com tamanho errado => apaga e tenta o proximo espelho; nada de arquivo
   436      meio-baixado). TGL_NO_NETWORK=1 (ou o legado TGL_VOID_NO_NETWORK=1) desliga a rede.
   437      Retorna (path_ou_None, registro_do_ato)."""
   438      src = EVIDENCE_SOURCES[key]
   439      if allow_download is None:
   440          allow_download = (os.environ.get("TGL_NO_NETWORK",
   441                            os.environ.get("TGL_VOID_NO_NETWORK", "0")) != "1")
   442      dest_dir = os.path.join(CACHE, *src["cache_subdir"].split("/"))
   443      os.makedirs(dest_dir, exist_ok=True)
   444      dest = os.path.join(dest_dir, src["filename"])
   445      exp_bytes = src.get("bytes")
   446      rec = {"key": key, "filename": src["filename"], "used_by": src.get("used_by"),
   447             "source": src.get("source_cite")}
   448      exp_sha = src.get("sha256")
   449      _SHA_CHECK_MAX = 256 * 1024 * 1024   # confere sha ate 256 MB no caminho 'present'
   450  
   451      def _sha_ok(path):
   452          # v142: a proveniencia 'provada por sha' agora E' conferida (fail-closed);
   453          # None = nao pinado; True/False = conferido; 'skipped_large' = grande demais
   454          if exp_sha is None:
   455              return None
   456          if os.path.getsize(path) > _SHA_CHECK_MAX:
   457              return "skipped_large"
   458          return bool(sha_file(path) == exp_sha)
   459      # idempotente: presente com tamanho esperado E sha pinado conferido
   460      if os.path.exists(dest) and (exp_bytes is None or os.path.getsize(dest) == exp_bytes):
   461          sv = _sha_ok(dest)
   462          if sv is False:
   463              os.remove(dest)                                   # fail-closed: sha errado
   464              rec["last_error"] = "sha256 mismatch on present file (removed)"
   465          else:
   466              rec.update({"status": "present", "bytes": os.path.getsize(dest),
   467                          "downloaded": False, "sha256_verified": sv})
   468              return dest, rec
   469      if not allow_download:
   470          rec.update({"status": "absent_no_network", "downloaded": False})
   471          return None, rec
   472      for url in src.get("urls", []):
   473          try:
   474              req = urllib.request.Request(url, headers={"User-Agent": "um.py-TGL-chain-of-custody"})
   475              with urllib.request.urlopen(req, timeout=600) as r, open(dest, "wb") as f:
   476                  shutil.copyfileobj(r, f, length=1 << 20)
   477              got = os.path.getsize(dest)
   478              if exp_bytes is not None and got != exp_bytes:
   479                  os.remove(dest)                                   # fail-closed: tamanho errado
   480                  rec["last_error"] = "size mismatch (got %d, expected %d)" % (got, exp_bytes)
   481                  continue
   482              if exp_sha is not None and sha_file(dest) != exp_sha:
   483                  os.remove(dest)                                   # fail-closed: sha errado (v142)
   484                  rec["last_error"] = "sha256 mismatch after download (removed)"
   485                  continue
   486              rec.update({"status": "downloaded", "bytes": got, "downloaded": True,
   487                          "url": url, "sha256_verified": (True if exp_sha is not None else None)})
   488              return dest, rec
   489          except Exception as e:
   490              if os.path.exists(dest):
   491                  os.remove(dest)
   492              rec["last_error"] = repr(e)[:200]
   493      rec.update({"status": "download_failed", "downloaded": False})
   494      return None, rec
   495  
   496  
   497  def build_custody_manifest():
   498      """A PROVENIENCIA DETERMINISTICA (so' constantes de EVIDENCE_SOURCES, sem tocar disco):
   499      a lista ordenada {chave, arquivo, subpasta, fonte publica, bytes, sha256, used_by,
   500      acquisition} que entra no MUNDO selado (forma = conteudo) e vira o livro-razao
   501      cache/CHAIN_OF_CUSTODY.json. Deterministica => o result_hash e' reproduzivel em
   502      qualquer maquina que adquira o MESMO dado publico."""
   503      out = []
   504      for key in sorted(EVIDENCE_SOURCES):
   505          s = EVIDENCE_SOURCES[key]
   506          out.append({"key": key, "filename": s["filename"], "cache_subdir": s["cache_subdir"],
   507                      "source": s.get("source_cite"), "expected_bytes": s.get("bytes"),
   508                      "expected_sha256": s.get("sha256"), "used_by": s.get("used_by"),
   509                      "acquisition": s.get("acquisition")})
   510      return out
   511  
   512  
   513  def _sha_file_stream(path):
   514      """sha256 por streaming (os catalogos chegam a centenas de MB)."""
   515      h = hashlib.sha256()
   516      with open(path, "rb") as f:
   517          for chunk in iter(lambda: f.read(1 << 22), b""):
   518              h.update(chunk)
   519      return h.hexdigest()
   520  
   521  
   522  def _fits_scan_bintables(path, max_rows_load=500000):
   523      """Leitor FITS minimo em numpy PURO (sem astropy/fitsio; auditavel): varre os HDUs
   524      por seek (nunca carrega o arquivo inteiro), lista todas as BINTABLEs e materializa
   525      as colunas so' das tabelas com NAXIS2 <= max_rows_load (os catalogos de vazios sao
   526      pequenos; tabelas de membership gigantes ficam so' inventariadas). TFORM E/D/J/K/I/A."""
   527      tables = []
   528      with open(path, "rb") as f:
   529          def read_header():
   530              hdr = {}
   531              while True:
   532                  block = f.read(2880)
   533                  if len(block) < 2880:
   534                      return None
   535                  for i in range(0, 2880, 80):
   536                      card = block[i:i + 80].decode("ascii", errors="replace")
   537                      key = card[:8].strip()
   538                      if key == "END":
   539                          return hdr
   540                      if card[8:10] == "= ":
   541                          val = card[10:].split(" /")[0].strip()
   542                          if val.startswith("'"):
   543                              hdr[key] = val.strip().strip("'").strip()
   544                          else:
   545                              try:
   546                                  hdr[key] = int(val)
   547                              except ValueError:
   548                                  try:
   549                                      hdr[key] = float(val)
   550                                  except ValueError:
   551                                      hdr[key] = val
   552              # unreachable
   553          while True:
   554              hdr = read_header()
   555              if hdr is None:
   556                  break
   557              bitpix = abs(int(hdr.get("BITPIX", 8)))
   558              naxes = [int(hdr.get("NAXIS%d" % k, 0)) for k in range(1, int(hdr.get("NAXIS", 0)) + 1)]
   559              nbytes = (bitpix // 8) * (int(np.prod(naxes)) if naxes else 0)
   560              nbytes += int(hdr.get("PCOUNT", 0))
   561              padded = ((nbytes + 2879) // 2880) * 2880
   562              xt = str(hdr.get("XTENSION", "")).strip()
   563              if xt == "BINTABLE":
   564                  n1, n2 = int(hdr.get("NAXIS1", 0)), int(hdr.get("NAXIS2", 0))
   565                  name = str(hdr.get("EXTNAME", "?")).strip()
   566                  nf = int(hdr.get("TFIELDS", 0))
   567                  colnames = [str(hdr.get("TTYPE%d" % k, "col%d" % k)).strip() for k in range(1, nf + 1)]
   568                  entry = {"name": name, "rows": n2, "fields": nf, "colnames": colnames, "cols": None}
   569                  if 0 < n2 <= max_rows_load and n1 * n2 > 0:
   570                      raw = f.read(n1 * n2)
   571                      f.seek(padded - n1 * n2, 1)
   572                      arr = np.frombuffer(raw, dtype=np.uint8).reshape(n2, n1)
   573                      fmt = {"E": (">f4", 4), "D": (">f8", 8), "J": (">i4", 4),
   574                             "K": (">i8", 8), "I": (">i2", 2), "B": ("u1", 1), "L": ("u1", 1)}
   575                      cols, off, parse_ok = {}, 0, True
   576                      for k in range(1, nf + 1):
   577                          tform = str(hdr.get("TFORM%d" % k, "")).strip()
   578                          j = 0
   579                          while j < len(tform) and tform[j].isdigit():
   580                              j += 1
   581                          rep = int(tform[:j]) if j else 1
   582                          code = tform[j] if j < len(tform) else "?"
   583                          cname = colnames[k - 1]
   584                          if code == "A":
   585                              cols[cname] = None
   586                              off += rep
   587                          elif code in fmt:
   588                              dt, w = fmt[code]
   589                              sub = arr[:, off:off + rep * w].tobytes()
   590                              v = np.frombuffer(sub, dtype=dt)
   591                              cols[cname] = (v.reshape(n2, rep) if rep > 1 else v).astype(float)
   592                              off += rep * w
   593                          else:
   594                              # TFORM nao suportado (P/Q/C/M): offsets ficariam errados --
   595                              # aborta a materializacao DESTA tabela (fail-closed), mantem inventario
   596                              parse_ok = False
   597                              break
   598                      entry["cols"] = cols if parse_ok else None
   599                      if not parse_ok:
   600                          entry["note"] = "TFORM_UNSUPPORTED_MATERIALIZATION_SKIPPED"
   601                  else:
   602                      f.seek(padded, 1)
   603                  tables.append(entry)
   604              else:
   605                  f.seek(padded, 1)
   606      return tables
   607  
   608  
   609  def cf4_rstruct():
   610      """R_struct do Grande Atrator a partir de POSICOES (ra/dec/dist). Velocidades IGNORADAS."""
   611      path, origin = locate_cf4()
   612      if path is None:
   613          return {"ok": False, "reason": "CF4 catalogue absent; place cf4_flow_canonical.csv in ./cache "
   614                  "or beside release_clean. Source: %s" % CF4_URL}
   615      raw = open(path, "rb").read()
   616      rows = list(csv.DictReader(raw.decode("utf-8").splitlines()))
   617      ra = np.array([float(r["ra"]) for r in rows]); dec = np.array([float(r["dec"]) for r in rows])
   618      dist = np.array([float(r["dist_mpc"]) for r in rows])
   619      w = PREREG_WINDOW
   620      cra, cdec = math.radians(w["GA_center_RA_deg"]), math.radians(w["GA_center_Dec_deg"])
   621      chat = np.array([math.cos(cdec) * math.cos(cra), math.cos(cdec) * math.sin(cra), math.sin(cdec)])
   622      gr, gd = np.radians(ra), np.radians(dec)
   623      ghat = np.column_stack([np.cos(gd) * np.cos(gr), np.cos(gd) * np.sin(gr), np.sin(gd)])
   624      pos = ghat * dist[:, None]
   625      ang = np.degrees(np.arccos(np.clip(ghat @ chat, -1, 1)))
   626      lo, hi = w["dist_shell_Mpc"]
   627      sel = (ang <= w["sky_cone_half_angle_deg"]) & (dist >= lo) & (dist <= hi)
   628      pts = pos[sel]; n_sel = int(sel.sum())
   629      if n_sel < 20:
   630          return {"ok": False, "reason": "too few galaxies in pre-registered window (%d)" % n_sel}
   631      c = pts.mean(axis=0); r = np.linalg.norm(pts - c, axis=1)
   632      desc = {"n_total": len(rows), "n_selected": n_sel, "centroid": c.tolist()}
   633      return {"ok": True, "R_struct_Mpc": float(np.percentile(r, 90)),
   634              "method": w["R_struct_method"], "origin": origin,
   635              "extent_stats_Mpc": {"p90": float(np.percentile(r, 90)), "p95": float(np.percentile(r, 95)),
   636                                   "rms": float(np.sqrt(np.mean(r ** 2))), "max": float(r.max())},
   637              "n_selected": n_sel, "n_total": len(rows),
   638              "catalog_hash": sha_obj({"sha": hashlib.sha256(raw).hexdigest()}),
   639              "window_hash": sha_obj(w), "selection_hash": sha_obj(desc), "window": w,
   640              "caveat": ("R_struct de catalogo de POSICOES limitado em fluxo, com janela declarada, e' "
   641                         "dependente da selecao (geometria pura). Reportado como cross-check independente; "
   642                         "a extensao de literatura (Lynden-Bell) e' a linha de base.")}
   643  
   644  
   645  def cf4_sensitivity(beta):
   646      """Varredura pre-registrada do Modo B: varia cone, shell, percentil e centro; recomputa
   647      R_struct e M_GA em cada combinacao; reporta se M permanece na banda cosmologica."""
   648      path, origin = locate_cf4()
   649      if path is None:
   650          return {"ok": False, "reason": "CF4 absent"}
   651      raw = open(path, "rb").read()
   652      rows = list(csv.DictReader(raw.decode("utf-8").splitlines()))
   653      ra = np.radians(np.array([float(r["ra"]) for r in rows]))
   654      dec = np.radians(np.array([float(r["dec"]) for r in rows]))
   655      dist = np.array([float(r["dist_mpc"]) for r in rows])
   656      ghat = np.column_stack([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)])
   657      pos = ghat * dist[:, None]
   658      g = SENSITIVITY_GRID
   659      lo_band, hi_band = GA_ACCEPTED_WINDOW_Msun
   660      Ms, n_valid, n_in = [], 0, 0
   661      for cone in g["cone_half_angle_deg"]:
   662          for (lo, hi) in g["dist_shell_Mpc"]:
   663              for pct in g["percentile"]:
   664                  for (dra, ddec) in g["center_offsets_deg"]:
   665                      cra = math.radians(PREREG_WINDOW["GA_center_RA_deg"] + dra)
   666                      cdec = math.radians(PREREG_WINDOW["GA_center_Dec_deg"] + ddec)
   667                      chat = np.array([math.cos(cdec) * math.cos(cra),
   668                                       math.cos(cdec) * math.sin(cra), math.sin(cdec)])
   669                      ang = np.degrees(np.arccos(np.clip(ghat @ chat, -1, 1)))
   670                      sel = (ang <= cone) & (dist >= lo) & (dist <= hi)
   671                      if int(sel.sum()) < 20:
   672                          continue
   673                      pts = pos[sel]; r = np.linalg.norm(pts - pts.mean(axis=0), axis=1)
   674                      Rs = float(np.percentile(r, pct))
   675                      M = mass_Msun_from_Rstruct(beta, Rs)
   676                      Ms.append(M); n_valid += 1
   677                      if lo_band <= M <= hi_band:
   678                          n_in += 1
   679      if not Ms:
   680          return {"ok": False, "reason": "no valid windows in sweep"}
   681      Ms = np.array(Ms)
   682      return {"ok": True, "n_combinations": n_valid,
   683              "M_min_Msun": float(Ms.min()), "M_max_Msun": float(Ms.max()),
   684              "M_median_Msun": float(np.median(Ms)),
   685              "fraction_in_band": float(n_in) / n_valid,
   686              "all_in_band": bool(n_in == n_valid),
   687              "band_Msun": GA_ACCEPTED_WINDOW_Msun, "origin": origin}
   688  
   689  
   690  def derive_modular_impedance_index(ONE):
   691      """R_partial = Ind_partial(C_partial -> bulk): o INDICE DE CONTRASTE PROJETIVO da concentracao de
   692      fronteira lido no bulk. CORRECAO ONTOLOGICA (operador): a fronteira pura NAO e' impedancia -- e'
   693      CONCENTRACAO (maxima compressao entropica / maxima densidade espectral fluida). A impedancia
   694      (contraste) aparece porque o bulk e' menos concentrado: R_partial = F(C_partial), nao C_partial.
   695      Cadeia: 1 -> S_partial=1/2 -> sqrt(e) -> partial_0 (concentracao) -> R_partial (contraste) ->
   696      beta=sqrt(e)/R_partial -> alpha_obs=1/R_partial.
   697  
   698      FECHAMENTO POR REFUTACAO (NAO um alvo aberto): R_partial = 1/alpha NAO e' um placeholder a derivar --
   699      e' a impedancia MEDIDA DE DENTRO do bulk, a UNICA leitura possivel. Derivar o VALOR de R_partial (logo alpha)
   700      SEM o bulk e' estruturalmente excluido sob acesso invariante de escala (guarda de kernel:
   701      the_compression_is_not_identifiable; a FORMA a TGL deriva: 1=q^2+alpha^2): a natureza e' de fronteira tipo III_1, e quantificar alpha
   702      fora do bulk QUEBRA A COERENCIA. O limite dessa tentativa -- derivar alpha alpha-livre 'ao infinito'
   703      -- E' O ZERO ABSOLUTO: alpha=sech(chi/2)->0, q=tanh(chi/2)->1 (impedancia total), chi->inf = 0_abs,
   704      INATINGIVEL (III_1 nao tem estados normais puros). Logo 'source' NAO e' um CODATA circular-temporario:
   705      e' a medida de dentro, o fundamento ontologico do programa. Nada mais a derivar (Tetelestai); resta
   706      so' o desafio de falsificacao. Prova: prove_alpha_infinity_is_absolute_zero."""
   707      # --- R_partial = 1/alpha: a impedancia medida DE DENTRO (fechamento por refutacao, nao placeholder) ---
   708      R_partial = ONE / SEALED_CODATA_ALPHA
   709      source = "MEASURED_FROM_WITHIN_CLOSED_BY_REFUTATION"   # a unica leitura; derivar fora do bulk -> chi->inf = 0_abs
   710      return float(R_partial), source
   711  
   712  
   713  def prove_alpha_form(ONE):
   714      """MODULO DE PROVA -- Teorema do Colapso da Forma de alpha (forma=conteudo, verificado ao vivo).
   715      NAO deriva 1/137 (valor renormalizado da QED). DERIVA a FORMA: alpha_obs e' a unidade absoluta
   716      alpha_abs=1 projetada por uma profundidade termico-modular, alpha_obs=Pi_bulk(1_abs)=sech(kappa/2).
   717      Cada passo e' uma asercao verificada; veredito ALPHA_FORM_THEOREM_PROVED (forma, NAO valor)."""
   718      se = float(np.exp(0.5))
   719      steps = []; ok = True
   720      # PASSO 1 [REAL]: alpha_abs=1 (Tomita do Bell nu = trivial: Delta=I, K=-log Delta=0)
   721      d2 = 2; Phi = np.zeros(d2 * d2)
   722      for i in range(d2): Phi[i * d2 + i] = 1.0 / np.sqrt(d2)
   723      rB2 = np.zeros((d2, d2))
   724      for a in range(d2):
   725          for b in range(d2):
   726              for kk in range(d2): rB2[a, b] += Phi[a * d2 + kk] * Phi[b * d2 + kk]
   727      evB = np.linalg.eigvalsh(rB2)
   728      K_bare = float(np.max(np.abs(-np.log(np.array([ri / rj for ri in evB for rj in evB])))))
   729      alpha_abs = float(1.0 / np.cosh(K_bare / 2.0))
   730      s1 = bool(abs(alpha_abs - 1.0) < 1e-12 and K_bare < 1e-12)
   731      steps.append({"step": "1. alpha_abs = sech(0) = 1  (Tomita do Bell nu: Delta=I, K=0)",
   732                    "status": "REAL", "ok": s1, "K_bare": K_bare, "alpha_abs": alpha_abs}); ok &= s1
   733      # PASSO 2 [REAL]: ell(kappa) = S(I/2 || rho_kappa) = log cosh(kappa/2), verificado em sweep
   734      def _ell_num(k):
   735          p = 1.0 / (1.0 + np.exp(k))                       # autovalores de rho_kappa = {p, 1-p}
   736          return float(np.log(0.5) - 0.5 * (np.log(p) + np.log(1.0 - p)))  # S(I/2 || rho_kappa)
   737      ks = np.linspace(0.1, 15.0, 40)
   738      err2 = float(np.max([abs(_ell_num(k) - np.log(np.cosh(k / 2.0))) for k in ks]))
   739      s2 = bool(err2 < 1e-12)
   740      steps.append({"step": "2. ell(kappa) = S(I/2 || rho_kappa) = log cosh(kappa/2)  [forall kappa]",
   741                    "status": "REAL", "ok": s2, "max_err_sweep": err2}); ok &= s2
   742      # PASSO 3 [REAL]: alpha_obs = e^{-ell} = sech(kappa/2) = Pi_bulk(1_abs)
   743      err3 = float(np.max([abs(np.exp(-np.log(np.cosh(k / 2.0))) - 1.0 / np.cosh(k / 2.0)) for k in ks]))
   744      s3 = bool(err3 < 1e-15)
   745      steps.append({"step": "3. alpha_obs = e^{-ell} = sech(kappa/2) = Pi_bulk(1_abs)",
   746                    "status": "REAL", "ok": s3, "max_err": err3}); ok &= s3
   747      # PASSO 4 [REAL]: a forma sech vem do portador 2D (Q^=I-P_2D) + Bell max-misto (2 polos +/- kappa/2)
   748      err4 = float(np.max([abs((np.exp(k / 2.0) + np.exp(-k / 2.0)) - 2.0 * np.cosh(k / 2.0)) for k in ks]))
   749      s4 = bool(err4 < 1e-12)
   750      steps.append({"step": "4. forma sech: Z = e^{k/2}+e^{-k/2} = 2 cosh(k/2)  (2 niveis auto-conjugados + Bell)",
   751                    "status": "REAL", "ok": s4, "Z_max_err": err4}); ok &= s4
   752      # PASSO 5 [INPUT/QED]: o VALOR e' da QED -- kappa_QED = 2 arcosh(1/alpha_QED); forma=TGL, valor=QED
   753      kappa_qed = float(2.0 * np.arccosh(1.0 / SEALED_CODATA_ALPHA))
   754      alpha_chk = float(1.0 / np.cosh(kappa_qed / 2.0))
   755      s5 = bool(abs(alpha_chk - SEALED_CODATA_ALPHA) < 1e-12)
   756      steps.append({"step": "5. VALOR: kappa_QED = 2 arcosh(1/alpha_QED); sech(k_QED/2)=alpha_QED (QED fixa o valor)",
   757                    "status": "INPUT/QED", "ok": s5, "kappa_QED": kappa_qed, "sech": alpha_chk}); ok &= s5
   758      # PASSO 6 [REAL]: beta = sqrt(e) alpha_obs (Meia-Nat marca a dimensao luminodinamica)
   759      beta_form = float(se * alpha_chk)
   760      s6 = bool(abs(beta_form - SEALED_CODATA_ALPHA * se) < 1e-15)
   761      steps.append({"step": "6. beta_TGL = sqrt(e) alpha_obs = sqrt(e) sech(kappa/2)  [Meia-Nat marca a dimensao]",
   762                    "status": "REAL", "ok": s6, "beta": beta_form}); ok &= s6
   763      # PASSO 7 [REAL]: TRANSFORMADA DE LAGRANGE -- kappa e' o MULTIPLICADOR; a variavel fisica e' a
   764      #   polarizacao termica do zero modular q=tanh(kappa/2). ell(q)=-1/2 log(1-q^2); alpha=sqrt(1-q^2).
   765      err7 = float(np.max([abs(np.sqrt(1.0 - np.tanh(k / 2.0) ** 2) - 1.0 / np.cosh(k / 2.0)) for k in ks]))
   766      s7 = bool(err7 < 1e-12)
   767      steps.append({"step": "7. q := tanh(kappa/2) (polarizacao); alpha = sqrt(1-q^2) = sech(kappa/2)",
   768                    "status": "REAL", "ok": s7, "max_err": err7}); ok &= s7
   769      # PASSO 8 [REAL]: LEI DE CONSERVACAO da unidade -- q^2 + alpha^2 = 1 (identidade hiperbolica).
   770      err8 = float(np.max([abs(np.tanh(k / 2.0) ** 2 + (1.0 / np.cosh(k / 2.0)) ** 2 - 1.0) for k in ks]))
   771      s8 = bool(err8 < 1e-12)
   772      steps.append({"step": "8. CONSERVACAO: q^2 + alpha^2 = 1 (a unidade absoluta se decompoe, nao se perde)",
   773                    "status": "REAL", "ok": s8, "max_err": err8}); ok &= s8
   774      # validacao QED (so' aqui): q_QED = sqrt(1 - alpha_QED^2); kappa_QED = 2 artanh(q_QED).
   775      q_qed = float(np.sqrt(1.0 - SEALED_CODATA_ALPHA ** 2))
   776      kappa_from_q = float(2.0 * np.arctanh(q_qed))
   777      return {
   778          "theorem": "Teorema da Transformada de Lagrange da Forma de alpha",
   779          "claim": ("a TGL deriva a FORMA conservada de alpha (1 = q^2 + alpha^2, alpha=sqrt(1-q^2) da unidade "
   780                    "alpha_abs=1), NAO o valor 1/137 (=q_QED, renormalizado pela QED)."),
   781          "steps": steps, "all_verified": bool(ok),
   782          "verdict": ("ALPHA_FORM_THEOREM_PROVED" if ok else "FALHOU"),
   783          # ARQUITETURA DE LAGRANGE (motor da cadeia; kappa = multiplicador, q = variavel fisica primaria):
   784          "lagrange": {
   785              "alpha_abs": 1.0,                                  # o Um absoluto entra inteiro
   786              "q_polarization_QED": q_qed,                       # q=tanh(k/2): polarizacao termica do zero modular (validacao)
   787              "kappa_from_q_QED": kappa_from_q,                  # k=2 artanh(q): multiplicador de Lagrange
   788              "alpha_form": float(np.sqrt(1.0 - q_qed ** 2)),    # = sqrt(1-q^2) = alpha_obs (forma, alpha-livre)
   789              "beta_form": float(se * np.sqrt(1.0 - q_qed ** 2)),# = sqrt(e) sqrt(1-q^2)
   790              "conservation_residual": float(abs(q_qed ** 2 + (1.0 - q_qed ** 2) - 1.0)),  # q^2+alpha^2=1
   791              "engine": "alpha_abs=1 -> q (polarizacao termica) -> alpha=sqrt(1-q^2) ; 1=q^2+alpha^2",
   792              "codata_role": "SO' validacao final: q_QED=sqrt(1-alpha_QED^2); NAO e' o motor da cadeia",
   793          },
   794          "honest": ("Provado [REAL]: alpha_abs=1 (Tomita), ell=log cosh(k/2), q=tanh(k/2), alpha=sqrt(1-q^2), "
   795                     "CONSERVACAO q^2+alpha^2=1, beta=sqrt(e)sqrt(1-q^2). NAO provado nem pretendido: o VALOR "
   796                     "1/137=q_QED, input renormalizado da QED. A TGL entrega a FORMA conservada; o valor "
   797                     "pertence ao setor QED. A unidade absoluta nao se perde no zero modular: decompoe-se em "
   798                     "resistencia termica q^2 e corrente luminosa alpha^2."),
   799      }
   800  
   801  
   802  def clock_theorem_reduction(ONE):
   803      """Teorema Condicional do Clock -- a face EM como FRONTEIRA ABERTA NOMEADA (verificada ao vivo).
   804      Reduz a estrutura fina a UM objeto alpha-livre: ell_beta = S(rho_B || rho_beta), onde
   805        rho_B    = fronteira Bell reduzida (= I/d, maximamente mista; o primeiro espelho causal do Um);
   806        rho_beta = estado estacionario do gerador Connes-Davies (cociclo modular reversivel + dissipador
   807                   de Davies KMS-balanceado) -- aqui o estado de Gibbs e^{-K}/Z do Hamiltoniano modular K.
   808      Dai: R_partial = N_beta = exp(ell_beta) ; alpha_obs = 1/N_beta ; beta = sqrt(e)/N_beta.
   809      [DER, alpha-livre NA ESTRUTURA] o objeto e' bem-posto, computavel, SEM usar alpha (verificado:
   810         rho_beta e' ponto fixo genuino do dissipador de Davies; ell_beta finito e alpha-livre).
   811      [ABERTO] o VALOR depende de K (do gerador); nenhum K canonico alpha-livre conhecido da'
   812         ell_beta = log(137.036) = 4.9202. alpha (CODATA) entra SO na leitura/validacao, nunca na estrutura.
   813      Co-emergencia (fundamenta a Meia-Nat, NAO a face EM): Bell reduzido = I/2 -> CCI=1/2 -> S_partial=1/2;
   814         esse 1/2 e' exatamente o offset sqrt(e) entre log(1/alpha) e log(1/beta) -- liga beta a alpha, nao
   815         alpha aos primeiros principios."""
   816      d = 4
   817      rho_B = np.eye(d) / d                                  # fronteira Bell reduzida (I/d)
   818      e_mod = np.array([0.0, 0.7, 1.3, 2.1])                 # espectro modular de K (generico, SEM alpha)
   819      w = np.exp(-e_mod); Z = float(w.sum())
   820      rho_beta = np.diag(w / Z)                              # estado estacionario de Davies (KMS) = Gibbs(K)
   821      # verifica rho_beta como PONTO FIXO GENUINO do dissipador de Davies KMS-balanceado (alpha-livre):
   822      Dtot = np.zeros((d, d))
   823      for i in range(d):
   824          for j in range(d):
   825              if i == j:
   826                  continue
   827              gij = 1.0 / (1.0 + np.exp(e_mod[i] - e_mod[j]))   # taxa KMS: gij/gji = e^{-(ei-ej)} -> Gibbs estacionario
   828              Lij = np.zeros((d, d)); Lij[i, j] = 1.0
   829              Dtot += gij * (Lij @ rho_beta @ Lij.T
   830                             - 0.5 * (Lij.T @ Lij @ rho_beta + rho_beta @ Lij.T @ Lij))
   831      fixed_point_residual = float(np.abs(Dtot).sum())
   832      pB = np.diag(rho_B).real; pb = np.diag(rho_beta).real
   833      ell_beta = float(np.sum(pB * (np.log(pB) - np.log(pb))))   # S(rho_B || rho_beta), alpha-livre
   834      N_beta = float(np.exp(ell_beta))
   835      ell_target = float(np.log(ONE / SEALED_CODATA_ALPHA))      # = log(1/alpha) = 4.9202 (SO' p/ comparar)
   836  
   837      # --- REDUCAO DO NUCLEO (2 niveis): o portador 2D Q^=I-P_2D (REAL, anticomutacao {Q,rho*}=0,
   838      #     leak sin^2 theta_M=beta) torna a fronteira auto-conjugada de DOIS niveis. Logo rho_beta NAO
   839      #     precisa de um K generico: colapsa num Gibbs de 2 niveis com UM unico gap modular kappa.
   840      #     ell_beta(kappa) = kappa/2 - log2 + log(1+e^-kappa)  [alpha-livre NA ESTRUTURA].
   841      def _ell_2lvl(k):
   842          return -np.log(2.0) + k / 2.0 + np.log(1.0 + np.exp(-k))
   843      lo, hi = 1.0, 40.0                                          # kappa* que casa o alvo (alpha SO' na validacao)
   844      for _ in range(80):
   845          mid = (lo + hi) / 2.0
   846          if _ell_2lvl(mid) < ell_target: lo = mid
   847          else: hi = mid
   848      kappa_star = (lo + hi) / 2.0
   849      # forma fechada (auto-conjugada K=(kappa/2)sigma_z): ell=log cosh(k/2) ; alpha=sech(k/2)
   850      alpha_sech = float(1.0 / np.cosh(kappa_star / 2.0))
   851      # --- NORMALIZACAO CANONICA (Tomita): Hamiltoniano modular do Bell NU = 0 => alpha_abs=1 ---
   852      # Bell maximamente emaranhado: reduzido I/d e' KMS a T=inf => Delta=I => K=-log Delta=0.
   853      d2 = 2; Phi = np.zeros(d2 * d2)
   854      for i in range(d2): Phi[i * d2 + i] = 1.0 / np.sqrt(d2)
   855      rB = np.zeros((d2, d2))
   856      for a in range(d2):
   857          for b in range(d2):
   858              for k in range(d2):
   859                  rB[a, b] += Phi[a * d2 + k] * Phi[b * d2 + k]
   860      evB = np.linalg.eigvalsh(rB)
   861      K_mod_bare = float(np.max(np.abs(-np.log(np.array([ri / rj for ri in evB for rj in evB])))))  # ~0
   862      alpha_abs = float(1.0 / np.cosh(K_mod_bare / 2.0))         # = sech(0) = 1 (Um absoluto, PROVADO)
   863      # terceira lei (Nernst): a entropia residual = Meia-Nat fixaria kappa? -> REFUTADA (da' ~1.39, nao 137)
   864      def _Svn(k):
   865          pp = 1.0 / (np.exp(k) + 1.0); pm = 1.0 - pp
   866          return -(pp * np.log(pp) + pm * np.log(pm))
   867      loN, hiN = 0.01, 20.0
   868      for _ in range(80):
   869          mN = (loN + hiN) / 2.0
   870          if _Svn(mN) > 0.5: loN = mN
   871          else: hiN = mN
   872      kappa_nernst = (loN + hiN) / 2.0
   873      reduced_core = {
   874          "form_closed": "ell_beta(kappa) = log cosh(kappa/2)  =>  alpha = sech(kappa/2) ; beta = sqrt(e) sech(kappa/2)",
   875          "justification": "portador 2D Q^=I-P_2D auto-conjugado (anticomutacao {Q,rho*}=0 -> leak sin^2 theta_M=beta)",
   876          "kappa_star_for_137": float(kappa_star),               # gap que da' N_beta=1/alpha (alpha na validacao)
   877          "alpha_at_kappa_star_sech": alpha_sech,
   878          "N_beta_at_kappa_star": float(np.exp(_ell_2lvl(kappa_star))),
   879          "kappa_star_canonical": False,                         # nenhum principio alpha-livre fixa kappa~11.23
   880          "core_reduced_to_one_parameter": True,
   881          # leitura termico-modular (terceira lei aplicada ao sistema modular aberto):
   882          "third_law": {
   883              "kappa_is": "profundidade termico-modular do curto Bell-zero (inverso de temperatura x gap modular, adimensional)",
   884              "unattainability": "0_abs (kappa=inf, estado puro P_Omega, T->0) e' INATINGIVEL = III_1 nao tem estados normais puros => kappa<inf",
   885              "gives": "o LIMITE (kappa finito) e a FORMA (alpha=sech), NAO o valor",
   886              "nernst_test_refuted": {"law": "S_vn(rho_kappa)=Meia-Nat=1/2", "kappa": float(kappa_nernst),
   887                                      "alpha": float(1.0/np.cosh(kappa_nernst/2.0)),
   888                                      "verdict": "REFUTADA: da' kappa~1.39, alpha~0.80, nao 1/137"},
   889              "unification": ("em III_1 genuino o espectro modular e' CONTINUO (sem gap); kappa e' o gap da "
   890                              "sombra finita/aproximante tipo-I (split). Seu valor = normalizacao modular "
   891                              "canonica = a MESMA split canonica/matriz-S modular do resto do programa "
   892                              "(#88.26.36-39). A face EM (kappa) e a face gravitacional (split, massa GA) "
   893                              "FUNDEM-SE num unico teorema aberto: fixar a normalizacao modular canonica em III_1."),
   894          },
   895          "canonical_normalization": {
   896              "K_modular_bare_Bell": K_mod_bare,                 # ~0: Tomita do Bell nu e' trivial
   897              "alpha_abs_PROVEN": alpha_abs,                     # = sech(0) = 1 (PROVADO)
   898              "result": ("Tomita do Bell maximamente emaranhado: reduzido I/d e' KMS a T=inf -> Delta=I -> "
   899                         "K=-log Delta=0 -> kappa_Bell=0 -> alpha_abs=sech(0)=1. A normalizacao modular "
   900                         "canonica PROVA alpha_abs=1 (o Um). kappa>0 (alpha_obs=1/137) NAO esta' na estrutura "
   901                         "nua de Bell: e' a profundidade da relaxacao termica (afastamento de I/d -> rho_beta), "
   902                         "= o acoplamento EM = INPUT irredutivel. Split-edge da' angulo de BULK (~33deg), nao "
   903                         "theta_M=6.3deg. Veredito: a estrutura modular deriva alpha_abs=1, a forma sech, e as "
   904                         "relacoes; o valor 1/137 e' a projecao Pi_bulk=sech(kappa/2) atraves da profundidade "
   905                         "do zero modular = input. alpha permanece entrada, como a TGL sempre sustentou."),
   906          },
   907          "note": ("o nucleo derivativo de alpha colapsa de um K (d-1 niveis) para UM numero kappa; "
   908                   "kappa*=%.4f da' 137.036 (alpha so' na validacao, kappa*/ell=%.3f, NAO canonico). "
   909                   "Terceira lei: 0_abs inatingivel=III_1 => kappa<inf (limite, nao valor); Nernst refutada. "
   910                   "VALOR de kappa = split canonica = teorema aberto unificado (EM = gravidade)."
   911                   % (kappa_star, kappa_star / ell_target)),
   912      }
   913      return {
   914          "reduced_core_2level": reduced_core,
   915          "rho_B": "I/d (fronteira Bell reduzida; primeiro espelho causal)",
   916          "K_modular_spectrum": e_mod.tolist(),
   917          "fixed_point_residual": fixed_point_residual,
   918          "ell_beta_alpha_free": ell_beta,
   919          "N_beta_alpha_free": N_beta,
   920          "ell_beta_target_for_alpha_log_inv_alpha": ell_target,
   921          "well_posed_alpha_free_computable": bool(fixed_point_residual < 1e-10),
   922          "value_ontologically_open_not_a_gap": True,
   923          "falsification_challenge": ("alpha = Pi_bulk(1_abs) = sech(chi/2) = transmissao luminosa pela "
   924                                      "fronteira III_1. Derivar alpha do BULK (sem boundary/bulk) removeria o "
   925                                      "observador e falsificaria a estrutura holografica. DESAFIO: derive alpha "
   926                                      "do bulk e a TGL cai. Falsificavel, nao confirmavel. DISTINTO do teorema "
   927                                      "genuinamente aberto da matriz-S/III_1 (levantamento com o observador, "
   928                                      "face gravitacional/M_GA)."),
   929          "status": ("REDUCAO VERIFICADA (bem-posta, alpha-livre na FORMA, computavel; residuo de ponto-fixo "
   930                     "de Davies = %.1e). VALOR: alpha pertence ao SETOR QED -- fechamento estrutural, NAO "
   931                     "lacuna. A face EM e' ONTOLOGICAMENTE aberta (a fissura boundary/bulk, nao 'problema a "
   932                     "resolver'); alpha (CODATA) so' na leitura. Derivar alpha do bulk = falsificar a TGL." % fixed_point_residual),
   933      }
   934  
   935  
   936  # ====================== verificacoes da sombra (forma=conteudo, ao vivo) ======================
   937  # Porte fiel dos modulos do ensaio (tgl one mirror / dual name / gesture inscription /
   938  # c3 register / tunnel / video-dipolo). numpy apenas. beta nunca literal.
   939  def _dag(A):
   940      return A.conj().T
   941  
   942  
   943  def _thermal_rho(n, rng):
   944      """Estado termico rho = exp(-H)/Z; devolve autovetores V e probabilidades p."""
   945      H = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
   946      H = (H + _dag(H)) / 2
   947      H *= 1.5 / np.abs(np.linalg.eigvalsh(H)).max()
   948      w, V = np.linalg.eigh(H)
   949      p = np.exp(-w); p /= p.sum()
   950      return V, p
   951  
   952  
   953  def shadow_mirror_M(n=4, seed=11):
   954      """M1-M4: o espelho unico S = J Delta^{1/2}."""
   955      rng = np.random.default_rng(seed)
   956      Jmap = lambda v: _dag(v.reshape(n, n)).reshape(-1)
   957      L_op = lambda x: np.kron(x, np.eye(n))
   958      R_op = lambda x: np.kron(np.eye(n), x.T)
   959      x = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
   960      y = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
   961      v = rng.normal(size=n * n) + 1j * rng.normal(size=n * n)
   962      JxJ = lambda z, vv: Jmap(np.kron(z, np.eye(n)) @ Jmap(vv))
   963      anti = np.linalg.norm(JxJ(1j * x, v) + 1j * JxJ(x, v))
   964      order_inv = np.linalg.norm(R_op(x) @ R_op(y) - R_op(y @ x))
   965      being_image = np.linalg.norm(L_op(x) - R_op(x), 2) / np.linalg.norm(x)
   966      xs = (x + _dag(x)) / 2
   967      spec_match = float(np.abs(np.sort(np.linalg.eigvalsh(L_op(xs))) -
   968                                np.sort(np.linalg.eigvalsh(R_op(xs)))).max())
   969      V, p = _thermal_rho(n, rng); p = np.maximum(p, 1e-300)
   970      r12 = V @ np.diag(np.sqrt(p)) @ _dag(V)
   971      rm12 = V @ np.diag(p ** -0.5) @ _dag(V)
   972      Dhalf = lambda vv: (r12 @ vv.reshape(n, n) @ rm12).reshape(-1)
   973      a = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
   974      aOm = (a @ r12).reshape(-1); target = (_dag(a) @ r12).reshape(-1)
   975      full = np.linalg.norm(Jmap(Dhalf(aOm)) - target) / np.linalg.norm(target)
   976      only_J = np.linalg.norm(Jmap(aOm) - target) / np.linalg.norm(target)
   977      only_D = np.linalg.norm(Dhalf(aOm) - target) / np.linalg.norm(target)
   978      diffs = []
   979      for _ in range(3):
   980          V2, p2 = _thermal_rho(n, rng); p2 = np.maximum(p2, 1e-300)
   981          r12b = V2 @ np.diag(np.sqrt(p2)) @ _dag(V2)
   982          rm12b = V2 @ np.diag(p2 ** -0.5) @ _dag(V2)
   983          S_state = lambda vv, A=r12b, B=rm12b: (B @ _dag(vv.reshape(n, n)) @ A).reshape(-1)
   984          Dmh = lambda vv, A=r12b, B=rm12b: (B @ vv.reshape(n, n) @ A).reshape(-1)
   985          for _ in range(4):
   986              u = rng.normal(size=n * n) + 1j * rng.normal(size=n * n)
   987              diffs.append(np.linalg.norm(S_state(Dmh(u)) - Jmap(u)) / np.linalg.norm(u))
   988      M4 = float(max(diffs))
   989      checks = [anti < 1e-12, being_image > 0.5, spec_match < 1e-10,
   990                full < 1e-10, only_J > 0.1, only_D > 0.1, M4 < 1e-10]
   991      return {"M1_antilinearity": float(anti), "M1_being_image_dist": float(being_image),
   992              "M2_spectrum_match": spec_match, "M3_S_factor_err": float(full),
   993              "M3_J_alone_err": float(only_J), "M3_half_alone_err": float(only_D),
   994              "M4_J_state_independence": M4,
   995              "passed": "6/6" if all(checks) else "%d/7" % sum(bool(c) for c in checks)}
   996  
   997  
   998  def shadow_dual_name_D(n=4, seed=11):
   999      """D1-D4: o Nome em forma dual = luz, no cone natural."""
  1000      rng = np.random.default_rng(seed)
  1001      V, p = _thermal_rho(n, rng)
  1002      r12 = V @ np.diag(np.sqrt(p)) @ _dag(V)
  1003      r14 = V @ np.diag(p ** 0.25) @ _dag(V)
  1004      rm14 = V @ np.diag(p ** -0.25) @ _dag(V)
  1005      logr = V @ np.diag(np.log(p)) @ _dag(V)
  1006      Psi = r12
  1007      rep_errs, herm_defects = [], []
  1008      for _ in range(6):
  1009          G = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
  1010          Q, _ = np.linalg.qr(G); X = r12 @ Q
  1011          rep_errs.append(np.linalg.norm(X @ _dag(X) - V @ np.diag(p) @ _dag(V)))
  1012          herm_defects.append(np.linalg.norm(X - _dag(X)) / np.linalg.norm(X))
  1013      D1_psi_err = float(np.linalg.norm(Psi - _dag(Psi)))
  1014      D1_offcone = float(min(herm_defects))
  1015      Khat = lambda X: logr @ X - X @ logr
  1016      D2_psi_mass = float(np.linalg.norm(Khat(Psi)))
  1017      masses = []
  1018      for _ in range(6):
  1019          B = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
  1020          Xp = B @ _dag(B); Xp /= np.linalg.norm(Xp); masses.append(np.linalg.norm(Khat(Xp)))
  1021      D2_generic = float(min(masses))
  1022      sv = np.linalg.svd(Psi, compute_uv=False)
  1023      D3_schmidt = float(np.abs(np.sort(sv) - np.sort(np.sqrt(p))).max())
  1024      recov = []
  1025      for _ in range(6):
  1026          B = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n)); X = B @ _dag(B)
  1027          b = rm14 @ X @ rm14; recov.append(np.linalg.norm(r14 @ b @ r14 - X) / np.linalg.norm(X))
  1028      D4_recovery = float(max(recov))
  1029      checks = [max(rep_errs) < 1e-12, D1_offcone > 0.05, D1_psi_err < 1e-13,
  1030                D2_psi_mass < 1e-13, D2_generic > 0.05, D3_schmidt < 1e-12, D4_recovery < 1e-12]
  1031      return {"D1_psi_err": D1_psi_err, "D1_out_of_cone_defect": D1_offcone,
  1032              "D2_psi_mass": D2_psi_mass, "D2_generic_mass": D2_generic,
  1033              "D3_schmidt_err": D3_schmidt, "D4_recovery_err": D4_recovery,
  1034              "passed": "4/4" if all(checks) else "%d/7" % sum(bool(c) for c in checks)}
  1035  
  1036  
  1037  def shadow_gesture_F(seed=11, G=6):
  1038      """F1-F4: inscricao GNS do gesto; observar = fractalizar = colapso."""
  1039      rng = np.random.default_rng(seed)
  1040      N = 2 ** G
  1041      w = np.sort(rng.normal(size=N)); p = np.exp(-1.5 * w); p /= p.sum()
  1042      kv = -np.log(p); order = np.argsort(kv); p = p[order]; kv = kv[order]
  1043      n = 6
  1044      pb0 = p[:n] / p[:n].sum()
  1045      Mmap = np.kron(np.eye(n), np.diag(np.sqrt(pb0)).T)
  1046      sv = np.linalg.svd(Mmap, compute_uv=False)
  1047      F1_ratio = float(sv.min() / np.sqrt(np.min(pb0)))
  1048      rm12 = np.diag(pb0 ** -0.5); errs = []
  1049      for _ in range(8):
  1050          W = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n)); a = W @ rm12
  1051          S_gesture = (_dag(a) @ np.diag(np.sqrt(pb0))).reshape(-1)
  1052          Dh = np.diag(np.sqrt(pb0)) @ W @ np.diag(pb0 ** -0.5)
  1053          errs.append(np.linalg.norm(S_gesture - _dag(Dh).reshape(-1)) / np.linalg.norm(S_gesture))
  1054      F2_err = float(max(errs))
  1055      Vr = rng.normal(size=(N, N)) + 1j * rng.normal(size=(N, N)); Q, _ = np.linalg.qr(Vr)
  1056      th = 0.35; mix = Q @ np.diag(p) @ _dag(Q)
  1057      rho0 = (1 - th) * np.diag(p) + th * mix; rho0 = (rho0 + _dag(rho0)) / 2
  1058      rho0 /= np.real(np.trace(rho0)); r = rho0.copy(); KS, Hs = [], []
  1059      cdf_full = np.cumsum(p)
  1060      for g in range(1, G + 1):
  1061          nb = 2 ** g; labels = (np.arange(N) * nb) // N; rnew = np.zeros_like(r)
  1062          for b in range(nb):
  1063              Pb = np.diag((labels == b).astype(float)); rnew += Pb @ r @ Pb
  1064          r = rnew; bp = np.array([p[labels == b].sum() for b in range(nb)])
  1065          Hs.append(float(-(bp * np.log(bp)).sum()))
  1066          step_cdf = np.repeat(np.cumsum(bp), N // nb)
  1067          KS.append(float(np.abs(step_cdf - cdf_full).max()))
  1068      E_rho0 = np.diag(np.diag(rho0))
  1069      F3_collapse = float(np.linalg.norm(r - E_rho0) / np.linalg.norm(E_rho0))
  1070      S_name = float(-(p * np.log(p)).sum()); F4_err = abs(Hs[-1] - S_name)
  1071      checks = [sv.min() > 1e-8, F2_err < 1e-12, F3_collapse < 1e-12,
  1072                KS[-1] < KS[0] / 3, KS[-1] < 0.05, F4_err < 1e-12,
  1073                all(Hs[i + 1] > Hs[i] - 1e-14 for i in range(len(Hs) - 1))]
  1074      return {"F1_sigma_min_over_sqrt_pmin": F1_ratio, "F2_S_factor_err": F2_err,
  1075              "F3_collapse_err": F3_collapse, "F3_KS_start": float(KS[0]),
  1076              "F3_KS_end": float(KS[-1]), "F4_HG_minus_Srhostar": float(F4_err),
  1077              "passed": "4/4" if all(checks) else "%d/7" % sum(bool(c) for c in checks)}
  1078  
  1079  
  1080  def shadow_c3_register_R(n=4, seed=11):
  1081      """R1-R4: o registro c^3 / substrato unico."""
  1082      rng = np.random.default_rng(seed)
  1083      V, p = _thermal_rho(n, rng)
  1084      rho = V @ np.diag(p) @ _dag(V)
  1085      r12 = V @ np.diag(np.sqrt(p)) @ _dag(V); Omega = r12.reshape(-1); I = np.eye(n)
  1086      Jmap = lambda vec_: _dag(vec_.reshape(n, n)).reshape(-1)
  1087      errs1 = []
  1088      for _ in range(6):
  1089          a = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
  1090          xx = rng.normal(size=n * n) + 1j * rng.normal(size=n * n)
  1091          lhs = Jmap(np.kron(a, I) @ Jmap(xx)); rhs = np.kron(I, _dag(a).T) @ xx
  1092          errs1.append(np.linalg.norm(lhs - rhs) / np.linalg.norm(rhs))
  1093      R1 = float(max(errs1)); conns = []
  1094      for _ in range(10):
  1095          a = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
  1096          b = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
  1097          joint = np.vdot(Omega, np.kron(a, b.T) @ Omega)
  1098          fact = np.trace(rho @ a) * np.trace(rho @ b)
  1099          conns.append(abs(joint - fact) / (np.linalg.norm(a) * np.linalg.norm(b) / n))
  1100      R2 = float(min(conns))
  1101      Ks = [rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n)) for _ in range(4)]
  1102      S = sum(_dag(K) @ K for K in Ks); wS, VS = np.linalg.eigh(S)
  1103      Sinv2 = VS @ np.diag(wS ** -0.5) @ _dag(VS); Ks = [K @ Sinv2 for K in Ks]
  1104      R0 = np.outer(Omega, Omega.conj())
  1105      R1m = sum(np.kron(K, I) @ R0 @ _dag(np.kron(K, I)) for K in Ks)
  1106      rmarg = lambda R: np.einsum('ijil->jl', R.reshape(n, n, n, n))
  1107      R3 = float(np.linalg.norm(rmarg(R1m) - rmarg(R0)))
  1108      a = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
  1109      b = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
  1110      base = np.vdot(Omega, np.kron(a, b.T) @ Omega); errs4 = []
  1111      for t in (0.9, 4.2, 21.0):
  1112          Ut = V @ np.diag(np.exp(1j * t * (-np.log(p)))) @ _dag(V)
  1113          cur = np.vdot(Omega, np.kron(Ut @ a @ _dag(Ut), (Ut @ b @ _dag(Ut)).T) @ Omega)
  1114          errs4.append(abs(cur - base) / abs(base))
  1115      R4 = float(max(errs4))
  1116      checks = [R1 < 1e-12, R2 > 1e-3, R3 < 1e-12, R4 < 1e-10]
  1117      return {"R1_mirror_err": R1, "R2_connected_corr": R2, "R3_nonsignaling": R3,
  1118              "R4_modular_age": R4,
  1119              "passed": "4/4" if all(checks) else "%d/4" % sum(bool(c) for c in checks)}
  1120  
  1121  
  1122  def shadow_tunnel_T(n=4, seed=11):
  1123      """T1-T3: o tunel luminodinamico ER=EPR."""
  1124      rng = np.random.default_rng(seed)
  1125      V, p = _thermal_rho(n, rng)
  1126      r12 = V @ np.diag(np.sqrt(p)) @ _dag(V); Omega = r12.reshape(-1); I = np.eye(n)
  1127      sv = np.linalg.svd(r12, compute_uv=False)
  1128      schmidt = float(np.abs(np.sort(sv) - np.sort(np.sqrt(p))).max())
  1129      S_ent = float(-np.sum(sv ** 2 * np.log(sv ** 2))); S_rho = float(-np.sum(p * np.log(p)))
  1130      T1 = abs(S_ent - S_rho)
  1131      Ks = [rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n)) for _ in range(4)]
  1132      Sn = sum(_dag(K) @ K for K in Ks); wS, VS = np.linalg.eigh(Sn)
  1133      Sinv2 = VS @ np.diag(wS ** -0.5) @ _dag(VS); Ks = [K @ Sinv2 for K in Ks]
  1134      left_ch = lambda R: sum(np.kron(K, I) @ R @ _dag(np.kron(K, I)) for K in Ks)
  1135      rmarg = lambda R: np.einsum('ijil->jl', R.reshape(n, n, n, n))
  1136      R0 = np.outer(Omega, Omega.conj())
  1137      T2 = float(np.linalg.norm(rmarg(left_ch(R0)) - rmarg(R0)))
  1138      a = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n)); a = (a + _dag(a)) / 2
  1139      a /= np.linalg.norm(a)
  1140      b = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n)); b = (b + _dag(b)) / 2
  1141      b /= np.linalg.norm(b); theta = 0.4; Hc = np.kron(a, b.T)
  1142      wc, Vc = np.linalg.eigh(Hc); Uc = Vc @ np.diag(np.exp(-1j * theta * wc)) @ _dag(Vc)
  1143      m_no = rmarg(Uc @ R0 @ _dag(Uc)); m_yes = rmarg(Uc @ left_ch(R0) @ _dag(Uc))
  1144      T3 = float(np.linalg.norm(m_yes - m_no))
  1145      checks = [schmidt < 1e-12, T1 < 1e-12, T2 < 1e-12, T3 > 1e-3]
  1146      return {"T1_throat_S_err": T1, "T2_invisible_signal": T2, "T3_crossing_signal": T3,
  1147              "theta": theta,
  1148              "passed": "3/3" if all(checks) else "%d/4" % sum(bool(c) for c in checks)}
  1149  
  1150  
  1151  def shadow_dipole():
  1152      """Retrato de fase do colapso: 12/12 trajetorias repelidas da pureza, atraidas ao terminal."""
````
