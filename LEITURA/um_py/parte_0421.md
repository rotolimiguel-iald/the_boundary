<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v420 -->
# `um.py` — edição de leitura, parte 421 de 484 · reading edition, part 421 of 484

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 74.491.824 bytes, sha256 `7ff19b347d9aac2bd0edb51dc1ed797f469e620cc3ffef95fb49a9b7f693eca5` (selo v420)
- esta parte · this part: linhas 385.984 a 386.622 do um.py; bytes [69693978, 69769171) da fonte (o original exato desta faixa: `curl -L -r 69693978-69769170 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: `_V406_NOMES_REGISTROS` (l. 386.120), `_V406_REGISTROS_FUNCAO` (l. 386.121), `_v406_rodar_specs` (l. 386.126), `_v405_guarda_frases` (l. 386.147), `_v405_ensaio_tex` (l. 386.178), `_v405_close` (l. 386.185), `_v405_rel` (l. 386.189), `_v405_mat_trace` (l. 386.197), `_v405_mat_mul` (l. 386.201), `_v405_mat_dagger` (l. 386.206), `_v405_mat_eye` (l. 386.211), `_v405_mat_sub` (l. 386.215) e mais 11
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0420.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0422.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0421.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
385984               'assinatura_das_erratas': 'gerencia c1, em nome proprio, 02/11/2026'}},
385985   {'nome': 'kh_n1_cobertura_v406',
385986    'veredito_prefixo': 'TGL_KH_N1_COBERTURA_V406',
385987    'veredito_sufixo': 'AXIOM_REPORT_COVERS_THE_WHOLE_TGL_AND_TGLEXT_CLOSURE_33732_CONSTANTS_26911_THEOREMS_NONE_OUTSIDE_THE_TRIO__ALL_NAMES_READ_BY_THE_V394_PARSER__THE_301_V406_MODULES_ADDED__GATE_UNMOVED',
385988    'estatuto': "[REAL] a cobertura e' medida a cada rito no Audit do proprio rito, lendo SO' o log do Audit; os numeros esperados saem do arquivo da medida do "
385989                "sandbox da v406; o conjunto exato das fontes formais que o hash formal do rito vera (as embutidas mais os residuais da pasta do Nos) e' pinado; "
385990                'a cobertura NAO move o gate',
385991    'fontes': ['kh_n1_v406'],
385992    'kernel_flags': [],
385993    'kernel_decls': [],
385994    'checks': [{'id': 'h1',
385995                'descricao': 'a checagem de cobertura do kernel do rito passou',
385996                'onde': 'kf',
385997                'caminho': ['axiom_coverage_v392', 'ok'],
385998                'op': 'verdadeiro',
385999                'estatuto': '[REAL]'},
386000               {'id': 'h2',
386001                'descricao': 'constantes cobertas == as do sandbox v406 (KH_N1) -- v407: piso historico (a cobertura cresce com os 9 modulos da v407); a '
386002                             'igualdade exata esta em kh_n1_cobertura_v407',
386003                'onde': 'kf',
386004                'caminho': ['axiom_coverage_v392', 'decl'],
386005                'op': 'maior_igual',
386006                'valor': 33732,
386007                'capturar': 'constantes_cobertas',
386008                'estatuto': '[REAL]'},
386009               {'id': 'h3',
386010                'descricao': 'teoremas cobertos == os do sandbox v406 (KH_N1) -- v407: piso historico (a cobertura cresce com os 9 modulos da v407); a igualdade '
386011                             'exata esta em kh_n1_cobertura_v407',
386012                'onde': 'kf',
386013                'caminho': ['axiom_coverage_v392', 'thm'],
386014                'op': 'maior_igual',
386015                'valor': 26911,
386016                'capturar': 'teoremas_cobertos',
386017                'estatuto': '[REAL]'},
386018               {'id': 'h4',
386019                'descricao': 'nenhuma constante fora do trio',
386020                'onde': 'kf',
386021                'caminho': ['axiom_coverage_v392', 'fora_do_trio'],
386022                'op': 'igual',
386023                'valor': 0,
386024                'estatuto': '[REAL]'},
386025               {'id': 'h5',
386026                'descricao': 'nenhum nome que o leitor v394 nao leia',
386027                'onde': 'kf',
386028                'caminho': ['axiom_coverage_v392', 'nao_lidas_pelo_regex'],
386029                'op': 'igual',
386030                'valor': 0,
386031                'estatuto': '[REAL]'},
386032               {'id': 'h6',
386033                'descricao': 'o axiom_report do rito tem exatamente uma entrada por constante coberta -- v407: piso historico; a igualdade exata esta em '
386034                             'kh_n1_cobertura_v407',
386035                'onde': 'kf',
386036                'caminho': ['axiom_report'],
386037                'op': 'tamanho_maior_igual',
386038                'valor': 33732,
386039                'estatuto': '[REAL]'},
386040               {'id': 'h7',
386041                'descricao': 'a cobertura da v406 inclui a da v405 selada (constantes)',
386042                'onde': 'kf',
386043                'caminho': ['axiom_coverage_v392', 'decl'],
386044                'op': 'maior_igual',
386045                'valor': 29965,
386046                'estatuto': '[REAL]'},
386047               {'id': 'h7b',
386048                'descricao': 'os teoremas cobertos incluem os da v405 selada',
386049                'onde': 'kf',
386050                'caminho': ['axiom_coverage_v392', 'thm'],
386051                'op': 'maior_igual',
386052                'valor': 23749,
386053                'estatuto': '[REAL]'},
386054               {'id': 'h8',
386055                'descricao': 'as fontes formais da ARVORE DO NOS depois do rito (as embutidas + os residuais que o hash formal conta, como _check_damming.lean) '
386056                             'sao EXATAMENTE as do pino (arquivo -> sha256) -- v407: a arvore ganha os arquivos dos 9 modulos, entao o registro da v406 cobra o '
386057                             'tamanho minimo (1747 entradas); o pino exato da arvore esta em kh_n1_cobertura_v407',
386058                'onde': 'kf',
386059                'caminho': ['formal_files_sha256'],
386060                'op': 'tamanho_maior_igual',
386061                'valor': 1747,
386062                'estatuto': '[REAL]'},
386063               {'id': 'h9',
386064                'descricao': 'medida do Audit v406: duracao bem abaixo do timeout de 1800 s',
386065                'onde': 'fonte:kh_n1_v406',
386066                'caminho': ['duracao_audit_s'],
386067                'op': 'menor_igual',
386068                'valor': 1200,
386069                'capturar': 'duracao_do_audit_s',
386070                'estatuto': '[REAL]'},
386071               {'id': 'h10',
386072                'descricao': 'medida do Audit v406: sorryAx ausente do log',
386073                'onde': 'fonte:kh_n1_v406',
386074                'caminho': ['sorryAx_no_log_do_audit'],
386075                'op': 'igual',
386076                'valor': 0,
386077                'estatuto': '[REAL]'},
386078               {'id': 'h11',
386079                'descricao': 'medida do Audit v406: as entradas novas estao no trio',
386080                'onde': 'fonte:kh_n1_v406',
386081                'caminho': ['novas_no_trio'],
386082                'op': 'verdadeiro',
386083                'estatuto': '[REAL]'},
386084               {'id': 'h12',
386085                'descricao': 'a proveniencia emitida pelo compilador cobre os mesmos nomes do axiom_report',
386086                'onde': 'kf',
386087                'caminho': ['declaration_sources_status_v394', 'ok'],
386088                'op': 'verdadeiro',
386089                'estatuto': '[REAL]'}],
386090    'erratas': [{'ao_lado_de': 'kh_n1_cobertura_v405 (h2/h3/h6: igualdades de contagem; h8: o pino exato da arvore)',
386091                 'dizia': 'A v405 cobrava constantes == 29965, teoremas == 23749, um axiom_report de exatamente o tamanho da v405 e o hash formal igual ao pino '
386092                          'exato da arvore da v405.',
386093                 'agora': 'A v406 acrescenta os 301 modulos do fecho (a cobertura cresce e a arvore ganha os arquivos deles): na v406 o registro da v405 passa a '
386094                          'cobrar piso (h2, h3, h6) e o tamanho minimo da arvore (h8); as igualdades exatas e o pino exato da arvore ficam NESTE registro. O '
386095                          'veredito do registro da v405 NAO muda.',
386096                 'lacuna_de_fidelidade': 'a estrutura da v405 dizia que as contagens e o pino da arvore eram a cobertura exata para sempre; o texto escrito '
386097                                         'deixou o registro preso a igualdades que a propria v406 quebra (a mesma lacuna desde a v399)',
386098                 'estatuto': '[REAL: contagens lidas do log do Audit do sandbox; h2, h3, h6 e h8 conferidas no ensaio a seco e na arvore simulada do Nos]',
386099                 'assinatura': 'gerencia c1, em nome proprio, 02/11/2026'},
386100                {'ao_lado_de': 'kh_n1_cobertura_v406 (h2/h3/h6: igualdades de contagem; h8: o pino exato da arvore)',
386101                 'dizia': 'A v406 cobrava constantes == 33732, teoremas == 26911, um axiom_report de exatamente o tamanho da v406 e o hash formal igual ao pino '
386102                          'exato da arvore (1747 entradas).',
386103                 'agora': 'Na v407 a cobertura cresce com os 9 modulos e a arvore ganha os arquivos deles: h2, h3 e h6 viram pisos e h8 passa a cobrar o tamanho '
386104                          'minimo da arvore; as igualdades exatas e o pino exato ficam em kh_n1_cobertura_v407. O veredito deste registro NAO muda.',
386105                 'lacuna_de_fidelidade': 'a estrutura da v406 dizia que as contagens e o pino da arvore eram a cobertura exata para sempre; o texto escrito '
386106                                         'deixou o registro preso a igualdades que a propria v407 quebra (a mesma lacuna desde a v399)',
386107                 'estatuto': '[REAL: contagens lidas do log do Audit do sandbox]',
386108                 'assinatura': 'gerencia c1 / claude-prep-v407, em nome proprio, 03/11/2026'}],
386109    'limites': ['[REAL] os arquivos residuais da pasta do Nos que o hash formal conta (e nao estao embutidos) sao pinados como estao em 02/11/2026; mudar um '
386110                "deles e' mudar o pino, dito; a cobertura mede o Audit, nao a natureza"],
386111    'diz': ["o Audit do rito cobre todo o fecho TGL/TGLExt, com os 301 modulos, nenhuma constante fora do trio; o hash formal da arvore do Nos e' exatamente o "
386112            'pinado'],
386113    'nao_diz': ["que a cobertura seja prova da teoria: e' a medida de que todo termo no fecho depende so' do trio", 'que o gate tenha se movido'],
386114    'leituras_do_operador': [],
386115    'extras': {'delta_vs_v405': {'decl': 3767, 'thm': 3162},
386116               'n_bandeiras': 1794,
386117               'n_modulos': 301,
386118               'duracao_build_s_sandbox': 1736,
386119               'duracao_audit_s_sandbox': 280}}]
386120  _V406_NOMES_REGISTROS = ['cunhagens_v406', 'kh_n1_cobertura_v406']
386121  _V406_REGISTROS_FUNCAO = ['fechamento_v406']
386122  _V392_FONTES.update(_V406_FONTES)   # v406: o motor de registros (v392) le as fontes e os verbatins das catorze versoes
386123  _V392_VERBATINS2.update(_V406_VERBATINS2)
386124  
386125  
386126  def _v406_rodar_specs(core_):
386127      """v406 -- roda os registros por spec da v406 (o MOTOR e' o da v392: _v392_registro), em ordem; excecao vira AVISO visivel (all_verified False), nunca derruba o rito. O registro com funcao (fechamento_v406) NAO entra aqui: roda no main, antes destes."""
386128      for spec_ in _V406_SPECS:
386129          try:
386130              core_[spec_["nome"]] = _v392_registro(spec_, core_)
386131          except Exception as e_:   # noqa: BLE001
386132              core_[spec_["nome"]] = {"verdict": "%s__NOT_RECORDED_THIS_RUN__RUNTIME_ERROR__GATE_UNMOVED" % spec_["veredito_prefixo"], "all_verified": False, "error": repr(e_)[:400], "does_not_gate_core": True}
386133      return [s_["nome"] for s_ in _V406_SPECS]
386134  
386135  
386136  # ====================== v405 (01/11/2026) -- A MASSA DERIVADA E A IDENTIDADE DEFINIDA: as oito pedras com os nomes do operador (Ponte da Massa; Massa = tensao pura; Identidade; Observador = terminal; Lei do diminuto; Tonica do Hamiltoniano; Disco de Euler; Ponto Zero do Psion), os oito registros com FUNCAO (lidos no ponto do rito depois dos tres registros da v404), as falas de 30/10 a 01/11 e o ensaio «A identidade», as decisoes da gerencia e os registros por spec cunhagens_v405, campos_fechados_e_leituras_v405, ga_reclassificacao_v405 e kh_n1_cobertura_v405.
386137  # A errata E10 do angulo do neutrino vai AO LADO (o texto antigo e a errata E7 da v404 ficam no registro); a unidade u = 1 eV e' o Um POSTO; alfa e' medida, nunca derivada; o numero da massa nao muda. Os contratos (_V405_CONTRACTS) e as falas (_V405_VERBATINS2) sao DERIVADOS do build e dos arquivos, nunca digitados. O gate nao se move.
386138  # ---- v405: A MASSA DERIVADA E A IDENTIDADE DEFINIDA -- as OITO pedras com os nomes do operador (Ponte da Massa; Massa = tensao pura; Identidade; Observador = terminal; Lei do diminuto; Tonica do Hamiltoniano; Disco de Euler; Ponto Zero do Psion). OITO registros PEQUENOS, com FUNCAO, lidos no ponto real do main,
386139  # logo depois dos registros de pedra da v404 (projecao transversal e jo8v32): cada um le do kernel do PROPRIO rito a composicao da pedra (bandeira True, trio, proveniencia no modulo da pedra), os teoremas do contrato e os termos antigos que ela cita, a fonte da pedra por sha256, as falas de 30/10 a 01/11 por sha256
386140  # e um TEXTO-CONTEXTO do kernel embutido, e CALCULA, com beta = alfa CODATA 2018 x sqrt(e) em runtime (nunca literal), um modelo honesto da pedra. A MOLDURA (errata da gerencia c1, 01/11/2026): os CAMPOS das estruturas fecharam, mas as LEITURAS do operador passaram do campo para a DEFINICAO; a leitura fisica nao virou teorema.
386141  # Entram um Um posto (u = 1 eV, decisao do operador de 31/10/2026, nunca derivado), uma alfa MEDIDA por dentro (nunca derivada) e as leituras do operador (massaDerivada; theta = pi/4 escrito em transicaoDerivada; a tonica (beta/alfa).u; R = beta.u^2); dadas essas entradas, a FORMA e' teorema.
386142  # O numero da massa do neutrino NAO muda (beta.sen45.u, o mesmo da v404, relido a 1e-12 contra neutrino_mass.m_nu_meV); o veredito do canal do neutrino NAO muda; a errata E10 do angle_status vai AO LADO (o texto antigo e a errata E7 da v404 ficam). As leituras do operador sao [INPUT/ONTO], nao termos de kernel. O gate nao se move.
386143  # Fonte autoral deste bloco: runtime_v405.py (cadeia_de_selo/v405); os contratos (_V405_CONTRACTS) e as falas (_V405_VERBATINS2) sao DERIVADOS do build e dos arquivos, nunca digitados.
386144  import math as _m405
386145  
386146  
386147  def _v405_guarda_frases(txt_):
386148      """v405 -- a GUARDA DAS FRASES que afirmam demais (ordem da gerencia c1, 01/11/2026; molde: _v392_guarda_texto): reprova, em texto NOVO da gerencia, as frases proibidas, em portugues (com e sem acento), em ingles e como token de veredito. A fala do operador nao passa por aqui: ela e' verbatim e fica como registro (a cadeia retira, antes, os trechos citados). Identificador Lean de teorema rebatizado (com sublinhado, em minusculas) e' citacao da errata, nao frase. Devolve a lista de violacoes [(regra, trecho)]."""
386149      import re as _re
386150      regras_ = [("F1_tudo_e_teorema", _re.compile(r"\btudo\s+(?:e'?|é|eh|sao|são)\s+teorema|\beverything\s+is\s+(?:a\s+)?theorem", _re.I)),
386151                 ("F2_tudo_derivado", _re.compile(r"\btudo\s+(?:\w+\s+)?derivad[oa]\b|\beverything\s+(?:\w+\s+)?derived\b", _re.I)),
386152                 ("F3_nenhuma_hipotese", _re.compile(r"\bnenhuma\s+hip(?:ó|o)tese\s+resta|\bno\s+hypothes[ie]s\s+remains?\b", _re.I)),
386153                 ("F4_hipoteses_descarregadas", _re.compile(r"\bhip(?:ó|o)teses(?:\s+\w+)?\s+descarregadas|\bhypothes[ie]s(?:\s+\w+)?\s+(?:are\s+|were\s+)?discharged\b", _re.I)),
386154                 ("F6_a_frase_do_no_go", _re.compile(r"\ba\s+liberdade(?:\s+de\s+escala)?\s+passa\b|\ba\s+t(?:ô|o)nica\s+(?:segue|fica|permanece)\s+livre\b|\bo\s+no-go\s+se\s+levanta\b|\blevanta(?:r)?\s+o\s+no-go\b|\bthe\s+freedom(?:\s+of\s+scale)?\s+(?:passes|moves)\b|\bthe\s+tonic\s+(?:stays|remains)\s+free\b|\bthe\s+no-go\s+(?:is\s+lifted|lifts)\b|\blifts?\s+the\s+no-go\b", _re.I)),
386155                 ("F7_tau_e_kappa_nao_derivados", _re.compile(r"(?:τ★|τ\*|tau\*|tau_star)\s+(?:foi|e'|é|esta|está|ficou)\s+derivad[oa]|\bderiv(?:a|ou|ar|amos)\s+(?:o\s+)?(?:τ★|τ\*|tau\*)|(?:κ|\bkappa)\s+(?:foi|e'|é|esta|está|ficou)\s+derivad[oa]|\bderiv(?:a|ou|ar|amos)\s+(?:o\s+)?(?:κ|kappa)\b|(?:τ★|tau\*|κ|\bkappa)\s+(?:was|is)\s+derived|\bderived?\s+(?:τ★|tau\*|κ|kappa)\b", _re.I)),
386156                 ("F8_a_escala_nao_e_a_transposicao", _re.compile(r"mant(?:endo|em|ém)\s+a\s+escala[^.;]{0,90}transp|a\s+escala\s+mantida[^.;]{0,90}transp|transp[^.;]{0,90}mant(?:endo|em|ém)\s+a\s+escala|transp[^.;]{0,90}a\s+escala\s+mantida|the\s+kept\s+scale[^.;]{0,90}transp|keeping\s+the\s+scale[^.;]{0,90}transp|transp[^.;]{0,90}(?:keeps?|keeping)\s+the\s+scale|\ba\s+escala\s+(?:e'|é)\s+(?:exatamente\s+)?o\s+invariante\s+da\s+transposi", _re.I)),
386157                 ("F10_a_razao_nao_e_a_escala", _re.compile(r"\braz(?:ão|ao|ões|oes)(?:\s+[àa]\s+t(?:ô|o)nica)?\s+(?:e'|é|sao|são)\s+(?:a\s+)?escala\b|\ba\s+escala\s+(?:do\s+acorde\s*)?(?:e'|é|:)\s+(?:a\s+|as\s+)?raz(?:ão|ao|ões|oes)\s+(?:de\s+cada|[àa]\s+(?:t(?:ô|o)nica|nota\s+principal))|\bthe\s+ratios?\s+(?:is|are)\s+the\s+scale\b", _re.I)),
386158                 ("F11_o_diminuto_nao_muda_a_escala", _re.compile(r"\b(?:o\s+diminuto|a\s+modula(?:ç|c)(?:ã|a)o|o\s+mei[oa]-tom)\s+(?:muda|altera|quebra|desloca)\s+(?:toda\s+)?a\s+escala\b|\bthe\s+(?:diminished|modulation|half\s+tone)\s+(?:changes|alters|breaks|shifts)\s+the\s+scale\b", _re.I)),
386159                 ("F12_valor_absoluto_nao_e_escala", _re.compile(r"\bescalas?\s+(?:absoluta|relativa)s?\b|\b(?:absolute|relative)\s+scales?\b", _re.I)),
386160                 ("F13_delta_nao_e_gap", _re.compile(r"\bgap(?:\s+espectral)?\s*(?:e'|é|eh|is|=|:|,|de|of|vale|equals)?\s*(?:a\s+|the\s+)?(?:[`$*\\]*(?:Δ|Delta)\b|energia\s+retida|retained\s+energy|(?:β|beta)\s*[·.*]\s*u\b|12[,.]03)|(?:Δ|\bDelta|energia\s+retida|retained\s+energy|(?:β|\bbeta)\s*[·.*]\s*u|12[,.]03\d*\s*meV)[`$*]*\s*,?\s*(?:e'|é|eh|is|=|:|como|as)\s*(?:o\s+|the\s+|um\s+|a\s+)?gap\b|\bgap\s+(?:lido|lida|read)\s+(?:do|no|from|at)\s+(?:the\s+)?(?:[âa]ngulo|angle)|\btempo\s+do\s+gap\b|\btime\s+of\s+the\s+gap\b|tempoDoGap|DELTA_IS_THE_GAP|THE_GAP_IS_DELTA|TIME_OF_THE_GAP|GAP_READ_FROM", _re.I)),
386161                 ("F14_o_tom_nao_tem_termo", _re.compile(r"\ba\s+escala\s+e\s+o\s+tom\s+ficam\b|\bmantendo\s+a\s+escala\s+e\s+o\s+tom\b|\bthe\s+scale\s+and\s+the\s+key\s+stay\b", _re.I)),
386162                 ("F5_token_de_veredito", _re.compile(r"TUDO_DERIVADO|TUDO_E_TEOREMA|EVERYTHING_(?:IS_)?DERIVED|EVERYTHING_IS_A_THEOREM|NENHUMA_HIPOTESE_RESTA|NO_HYPOTHES[EI]S?_REMAINS?|HYPOTHES[EI]S_(?:ARE_|WERE_)?DISCHARGED|HIPOTESES_(?:\w+_)?DESCARREGADAS|THE_TONIC_(?:STAYS|REMAINS)_FREE|NO_GO_(?:IS_)?LIFTED|(?:ABSOLUTE|RELATIVE)_SCALE"))]
386163      out_ = []
386164      for nome_, rx_ in regras_:
386165          for m_ in rx_.finditer(str(txt_)):
386166              out_.append((nome_, str(txt_)[max(0, m_.start() - 30):m_.end() + 30].replace("\n", " ")))
386167      for m_ in _re.finditer(r"\bgap\b[^.;\n]{0,60}12[,.]03|12[,.]03\d*\s*meV[^.;\n]{0,60}\bgap\b", str(txt_), _re.I):   # 12,03 meV e' o valor esperado do lock no angulo de Miguel, nao o gap (errata R7): a mencao so' passa dita como negacao
386168          volta_ = str(txt_)[max(0, m_.start() - 30):m_.end() + 30].lower()
386169          if not any(n_ in volta_ for n_ in ("não", "nao", "not ")):
386170              out_.append(("F13_delta_nao_e_gap", str(txt_)[max(0, m_.start() - 30):m_.end() + 30].replace("\n", " ")))
386171      for m_ in _re.finditer(r"(?:κ|kappa)\s*=\s*F\(", str(txt_), _re.I):   # kappa e' testemunha (regra do operador de 24/08/2026): a formula so' aparece dita como proibida
386172          volta_ = str(txt_)[max(0, m_.start() - 140):m_.end() + 140].lower()
386173          if "proibid" not in volta_ and "forbidden" not in volta_:
386174              out_.append(("F9_kappa_como_objetivo_de_busca", str(txt_)[max(0, m_.start() - 30):m_.end() + 30].replace("\n", " ")))
386175      return out_
386176  
386177  
386178  def _v405_ensaio_tex(txt_):
386179      """v405 -- o ensaio em LaTeX: o TEXTO nao muda; so' as letras gregas e a raiz, que o preambulo do artigo nao declara, viram as formas de LaTeX (a mesma letra no PDF), e os especiais de LaTeX sao escapados; paragrafos por linha em branco. Devolve a lista: o primeiro item e' o titulo do ensaio."""
386180      b_ = chr(92)
386181      m_ = {b_: b_ + "textbackslash{}", "{": b_ + "{", "}": b_ + "}", "%": b_ + "%", "&": b_ + "&", "#": b_ + "#", "_": b_ + "_", "$": b_ + "$", "~": b_ + "textasciitilde{}", "^": b_ + "textasciicircum{}", "α": "$" + b_ + "alpha$", "β": "$" + b_ + "beta$", "√": "$" + b_ + "surd$"}   # (o ² e o · o preambulo do artigo aceita como estao: ficam os mesmos caracteres no PDF e no .txt)
386182      return [p_.strip() for p_ in "".join(m_.get(c_, c_) for c_ in txt_).replace("$" + b_ + "surd$e", "$" + b_ + "sqrt{e}$").split("\n\n") if p_.strip()]
386183  
386184  
386185  def _v405_close(a_, b_, e_=1e-11):
386186      return abs(a_ - b_) <= e_ * (1.0 + abs(a_) + abs(b_))
386187  
386188  
386189  def _v405_rel(a_, b_):
386190      """diferenca relativa |a/b - 1| (inf se b nao e' numero ou e' zero)."""
386191      try:
386192          return abs(float(a_) / float(b_) - 1.0) if float(b_) != 0.0 else float("inf")
386193      except (TypeError, ValueError, ZeroDivisionError):
386194          return float("inf")
386195  
386196  
386197  def _v405_mat_trace(A_):
386198      return sum(A_[i_][i_] for i_ in range(len(A_)))
386199  
386200  
386201  def _v405_mat_mul(A_, B_):
386202      n_ = len(A_)
386203      return [[sum(A_[i_][k_] * B_[k_][j_] for k_ in range(n_)) for j_ in range(n_)] for i_ in range(n_)]
386204  
386205  
386206  def _v405_mat_dagger(A_):
386207      n_ = len(A_)
386208      return [[A_[j_][i_].conjugate() for j_ in range(n_)] for i_ in range(n_)]
386209  
386210  
386211  def _v405_mat_eye(n_, s_=1.0):
386212      return [[(complex(s_) if i_ == j_ else 0j) for j_ in range(n_)] for i_ in range(n_)]
386213  
386214  
386215  def _v405_mat_sub(A_, B_):
386216      n_ = len(A_)
386217      return [[A_[i_][j_] - B_[i_][j_] for j_ in range(n_)] for i_ in range(n_)]
386218  
386219  
386220  def _v405_mat_norm(A_):
386221      return _m405.sqrt(sum(abs(x_) ** 2 for r_ in A_ for x_ in r_))
386222  
386223  
386224  def _v405_rot_projector(n_, k_, th_):
386225      """um NOME (projecao ortogonal de posto k em dimensao n) fora da base canonica: Q.diag(1..1,0..0).Q^dagger com Q uma rotacao real no plano (0, n-1) de angulo th_ (k = 0 e' o vazio; k = n e' o Um)."""
386226      D_ = [[(1 + 0j if (i_ == j_ and i_ < k_) else 0j) for j_ in range(n_)] for i_ in range(n_)]
386227      Q_ = _v405_mat_eye(n_)
386228      c_, s_ = _m405.cos(th_), _m405.sin(th_)
386229      if n_ >= 2:
386230          Q_[0][0], Q_[0][n_ - 1], Q_[n_ - 1][0], Q_[n_ - 1][n_ - 1] = complex(c_), complex(-s_), complex(s_), complex(c_)
386231      return _v405_mat_mul(_v405_mat_mul(Q_, D_), _v405_mat_dagger(Q_))
386232  
386233  
386234  def v405_ponte_mechanics(beta_, core_, c_):
386235      """v405 -- a mecanica da PONTE DA MASSA em dupla precisao: a projecao transversal e a sua derivada coincidem so' em pi/4; a energia retida e' beta.u e nada se perde na fronteira; sob a leitura massaDerivada, a massa E' a forma do neutrino do programa (relida a 1e-12);
386236      o discriminante sqrt2 entre as leituras proporcional e derivada; o controle negativo fora do ponto fixo; os CAMPOS FECHADOS (a face absoluta pesa 1/2 para toda graduacao de paridade de traco nulo, teorema; o angulo pi/4 e' ESCRITO em transicaoDerivada e tem o mesmo valor: coincidencia de valor, nao ponte; a unidade e' o Um POSTO);
386237      e a errata AO LADO (o canal do neutrino intacto; o registro da v404 concorda). beta recebido (o chamador o calcula em runtime: alfa CODATA x sqrt(e); NUNCA literal). Devolve {passed, checks, values, n_checks}. Nao levanta para beta invalido: devolve passed False."""
386238      checks_ = []
386239  
386240      def ck_(id_, desc_, ok_, val_=None):
386241          checks_.append({"id": id_, "descricao": desc_, "ok": bool(ok_), "valor": val_})
386242      if not (isinstance(beta_, float) and _m405.isfinite(beta_) and 0.0 < beta_ < 1.0):
386243          return {"passed": False, "checks": [{"id": "p0", "descricao": "beta finito em (0, 1)", "ok": False, "valor": repr(beta_)}], "values": {}, "n_checks": 1}
386244      u_ = float(c_["constants"]["u_posto_eV"])
386245      s4_, c4_ = _m405.sin(_m405.pi / 4.0), _m405.cos(_m405.pi / 4.0)
386246      n4_ = 20000
386247      th_ = [k_ * (_m405.pi / 2.0) / n4_ for k_ in range(n4_ + 1)]
386248      iguais_ = [k_ for k_, t_ in enumerate(th_) if abs(_m405.sin(t_) - _m405.cos(t_)) <= 1e-12]
386249      ck_("p1", "★★ projecao_hasDerivAt, deriv_eq_projecao_at_half e projecao_eq_deriv_iff: a derivada de sen e' cos (diferenca central, h = 1e-6, |erro| <= 1e-9 em seis pontos); em pi/4 a projecao E' a sua derivada (|cos(pi/4) - sen(pi/4)| <= 1e-15); e em [0, pi/2] (20001 pontos) sen = cos SO' no ponto do meio, pi/4",
386250          all(abs((_m405.sin(t_ + 1e-6) - _m405.sin(t_ - 1e-6)) / 2e-6 - _m405.cos(t_)) <= 1e-9 for t_ in (0.1, 0.3, 0.7, _m405.pi / 4.0, 1.2, 1.5)) and abs(c4_ - s4_) <= 1e-15 and iguais_ == [n4_ // 2] and abs(th_[n4_ // 2] - _m405.pi / 4.0) <= 1e-15, [c4_ - s4_, iguais_])
386251      thm_ = _m405.asin(_m405.sqrt(beta_))
386252      retida_, transm_ = _m405.sin(thm_) ** 2 * u_, _m405.cos(thm_) ** 2 * u_
386253      ck_("p2", "★ energia_retida_eq e retida_add_transmitida: com theta_M = arcsin(raiz de beta) (Teorema S-d), o retido e' beta.u (|erro| <= 1e-15 relativo) e retido + transmitido = u (nada se perde na fronteira)",
386254          _v405_rel(retida_, beta_ * u_) <= 1e-15 and abs(retida_ + transm_ - u_) <= 1e-15 * (1.0 + u_), [retida_, transm_])
386255      m_der_ = retida_ * c4_                      # massaDerivada = energiaRetida x deriv(sen)(pi/4) = beta.u.cos(pi/4)
386256      m_form_ = beta_ * s4_ * u_                  # neutrinoMassForm c u = beta.sen45.u
386257      m_core_ = (core_.get("neutrino_mass") or {}).get("m_nu_meV")
386258      ck_("p3", "★★★ massa_derivada_eq_form (A PONTE, sob a leitura massaDerivada, que e' definicao [ONTO]): a massa como derivada da projecao transversal no ponto autoconjugado, beta.u.cos(pi/4), E' a forma do neutrino do programa beta.sen45.u (|erro| <= 1e-15 relativo), e o m_nu do programa (neutrino_mass.m_nu_meV) e' essa forma em meV a 1e-12 relativo (u = 1 eV POSTO)",
386259          _v405_rel(m_der_, m_form_) <= 1e-15 and isinstance(m_core_, float) and _v405_rel(m_form_ * 1000.0, m_core_) <= float(c_["constants"]["rel_tol"]), [m_der_ * 1000.0, m_core_])
386260      m_prop_ = retida_ * s4_ ** 2
386261      ck_("p4", "★★ massa_derivada_eq_sqrt_two_mul_proporcional e massa_proporcional_ne_derivada (o discriminante): a leitura «proporcional» (peso sen^2) difere da «derivada» exatamente por sqrt2 (|erro| <= 1e-15 relativo) e as duas NAO coincidem; a diferenca em meV e' o que o dado distingue",
386262          _v405_rel(m_der_, _m405.sqrt(2.0) * m_prop_) <= 1e-15 and abs(m_der_ - m_prop_) > 1e-6 * m_der_, [m_der_ * 1000.0, m_prop_ * 1000.0])
386263      fora_ = [t_ for t_ in th_ if abs(_m405.sin(t_) ** 2 - 0.5) > 1e-9]
386264      ck_("p5", "★ controle_nao_autoconjugado: em todo angulo da grade cujo peso transversal NAO e' 1/2 (20000 pontos), projecao e derivada NAO coincidem (|sen - cos| > 1e-12): a ponte nao e' generica, e' do ponto fixo",
386265          len(fora_) == n4_ and all(abs(_m405.sin(t_) - _m405.cos(t_)) > 1e-12 for t_ in fora_), [len(fora_)])
386266      # os campos fechados: a face absoluta (gibbs(1/n)((1/2)(1 + Gamma)) com Tr Gamma = 0) pesa 1/2 em dimensao 2, 3, 4 e 5, para Gamma = diag(n-1, -1, ..., -1) (diagonal, de traco nulo; so' o traco importa aqui; para n >= 3 ela nao e' involutiva); o angulo com sen^2 = 1/2 em [0, pi/2] e' pi/4; a unidade posta u = 1 da m = beta.sqrt2/2
386267      faces_ = []
386268      for n_ in (2, 3, 4, 5):
386269          G_ = _v405_mat_sub(_v405_mat_eye(n_, 2.0), _v405_mat_eye(n_))              # Gamma0 = diag(1, ..., 1) tem traco n: corrige-se para traco zero abaixo
386270          G_ = [[(G_[i_][j_] - (complex(1.0) if i_ == j_ else 0j)) for j_ in range(n_)] for i_ in range(n_)]   # agora Gamma0 = 0
386271          G_[0][0] = complex(n_ - 1);
386272          for i_ in range(1, n_):
386273              G_[i_][i_] = complex(-1.0)                                              # Gamma = diag(n - 1, -1, ..., -1): traco zero
386274          face_ = [[0.5 * ((1.0 if i_ == j_ else 0.0) + G_[i_][j_]) for j_ in range(n_)] for i_ in range(n_)]
386275          rho_ = _v405_mat_eye(n_, 1.0 / n_)
386276          faces_.append((n_, _v405_mat_trace(_v405_mat_mul(rho_, face_)).real, _v405_mat_trace(G_).real))
386277      ck_("p6", "★★ peso_da_face_absoluta, transicao_derivada_le_o_absoluto e a_transicao_existe_para_todo_acoplamento (OS CAMPOS FECHADOS): no estado absoluto rho = 1/n (n = 2, 3, 4, 5) o peso da face (1/2)(1 + Gamma) com Tr Gamma = 0 e' exatamente 1/2 (|erro| <= 1e-15): teorema; o angulo pi/4 ESCRITO em transicaoDerivada tem sen^2 = 1/2, o mesmo valor: coincidencia de valor, nao ponte (a ponte e' a leitura do operador); "
386278                  "e no Um POSTO (u = 1) a transicao construida da m = beta.sqrt2/2 (|erro| <= 1e-15 relativo): a FORMA, dadas as leituras",
386279          all(abs(w_ - 0.5) <= 1e-15 and abs(tr_) <= 1e-15 for _, w_, tr_ in faces_) and abs(_m405.sin(_m405.pi / 4.0) ** 2 - 0.5) <= 1e-15 and _v405_rel(beta_ * 1.0 * c4_, beta_ * (_m405.sqrt(2.0) / 2.0)) <= 1e-15, [[n_, w_] for n_, w_, _ in faces_])
386280      nm_ = core_.get("neutrino_mass") or {}
386281      ang_ = str(nm_.get("angle_status") or "")
386282      pv4_ = (core_.get("projecao_transversal_v404") or {}).get("values") or {}
386283      import hashlib as _hl405
386284      ck_("p7", "a errata E10 e' AO LADO: o angle_status do programa (neutrino_mass) segue com o texto ANTIGO (comeca por «sin(45deg) e POSTULADO», sha256 do texto inteiro == o da v404 selada), o frozen_hash da regra de decisao e o veredito do canal NAO se moveram, o m_nu e' o da v404 a 1e-12 relativo, "
386285                  "e o registro projecao_transversal_v404 (recriado neste rito) concorda com esta pedra: o mesmo m_nu em meV a 1e-12 relativo (a forma e o numero sao os mesmos)",
386286          ang_.startswith(c_["neutrino"]["angle_status_antigo_prefixo"]) and _hl405.sha256(ang_.encode("utf-8")).hexdigest() == c_["neutrino"]["angle_status_antigo_sha256"] and nm_.get("frozen_hash") == c_["neutrino"]["frozen_hash_v404"] and nm_.get("verdict") == c_["neutrino"]["verdict_v404"]
386287          and isinstance(m_core_, float) and _v405_rel(m_core_, float(c_["neutrino"]["m_nu_meV_v404"])) <= 1e-12 and isinstance(pv4_.get("m_nu_meV_runtime"), float) and _v405_rel(pv4_.get("m_nu_meV_runtime"), m_form_ * 1000.0) <= 1e-12, [nm_.get("verdict"), pv4_.get("m_nu_meV_runtime")])
386288      vals_ = {"beta": beta_, "u_posto_eV": u_, "theta_M": thm_, "sin_pi_over_4": s4_, "cos_pi_over_4": c4_, "energia_retida_eV": retida_, "energia_transmitida_eV": transm_, "m_derivada_meV": m_der_ * 1000.0, "m_proporcional_meV": m_prop_ * 1000.0,
386289               "m_forma_meV": m_form_ * 1000.0, "m_nu_meV_core": m_core_, "m_nu_rel_diff": _v405_rel(m_form_ * 1000.0, m_core_), "razao_derivada_sobre_proporcional": (m_der_ / m_prop_) if m_prop_ else None, "faces_absolutas_peso": [[n_, w_] for n_, w_, _ in faces_],
386290               "grid_angles": n4_ + 1, "angulos_onde_sen_igual_cos": iguais_, "m_no_um_posto_meV": beta_ * c4_ * 1000.0}
386291      return {"passed": all(k_["ok"] for k_ in checks_), "checks": checks_, "values": vals_, "n_checks": len(checks_)}
386292  
386293  
386294  def v405_tensao_mechanics(beta_, core_, c_):
386295      """v405 -- a mecanica de MASSA = TENSAO PURA (o emprestimo da massa): a massa e' o produto do acoplamento; o foton (b = 0) nao tem massa e tudo atravessa; a massa e' o residuo; o emprestimo CONSTRUIDO (uma volta kappa.P = 2pi, o periodo fiel e' teorema; a parcela nunca quita e e' no maximo beta.g.P);
386296      a area por volta eta(a+c) = 2pi.massa = sqrt2.pi.beta.u; e massa_e_tensao_pura: o principal e' a energia RETIDA (beta.u) projetada no transversal, identidade algebrica sob a leitura massaDerivada; o nome e' do operador e a leitura e' [ONTO]. Devolve {passed, checks, values, n_checks}."""
386297      checks_ = []
386298  
386299      def ck_(id_, desc_, ok_, val_=None):
386300          checks_.append({"id": id_, "descricao": desc_, "ok": bool(ok_), "valor": val_})
386301      if not (isinstance(beta_, float) and _m405.isfinite(beta_) and 0.0 < beta_ < 1.0):
386302          return {"passed": False, "checks": [{"id": "t0", "descricao": "beta finito em (0, 1)", "ok": False, "valor": repr(beta_)}], "values": {}, "n_checks": 1}
386303      u_ = float(c_["constants"]["u_posto_eV"]); r2_ = _m405.sqrt(2.0) / 2.0
386304      massa_ = lambda b_, e_: b_ * r2_ * e_
386305      transm_ = lambda b_, e_: (1.0 - b_) * e_
386306      m_core_ = (core_.get("neutrino_mass") or {}).get("m_nu_meV")
386307      ck_("t1", "★ massa_e_produto_do_acoplamento: a massa da ponte e' beta.(sqrt2/2).u -- o acoplamento vezes a projecao transversal da energia inscrita -- e e' o m_nu do programa a 1e-12 relativo (u = 1 eV POSTO)",
386308          isinstance(m_core_, float) and _v405_rel(massa_(beta_, u_) * 1000.0, m_core_) <= float(c_["constants"]["rel_tol"]), [massa_(beta_, u_) * 1000.0, m_core_])
386309      ck_("t2", "★★ foton_sem_massa e acoplamento_positivo_da_massa: com acoplamento zero a massa e' 0 e toda a energia atravessa (transmitida = u); com acoplamento positivo (beta do rito, e 0,1, 0,5, 0,9) a massa e' > 0 e a transmissao e' estritamente menor que o incidente",
386310          massa_(0.0, u_) == 0.0 and transm_(0.0, u_) == u_ and all(massa_(b_, u_) > 0.0 and transm_(b_, u_) < u_ for b_ in (beta_, 0.1, 0.5, 0.9)), [massa_(0.0, u_), transm_(0.0, u_)])
386311      ck_("t3", "★ massa_e_o_residuo: a massa e' o incidente menos o transmitido, lido na projecao transversal -- (u - transmitida).sqrt2/2 (|erro| <= 1e-15 relativo) -- o que fica depois da peneira",
386312          _v405_rel(massa_(beta_, u_), (u_ - transm_(beta_, u_)) * r2_) <= 1e-15, [(u_ - transm_(beta_, u_)) * r2_])
386313      emp_ = []
386314      for kap_ in (0.5, 1.0, 2.0, 10.0):
386315          P_ = 2.0 * _m405.pi / kap_
386316          for g_ in (0.25, 1.0, 3.0):
386317              parc_ = 1.0 - _m405.exp(-(P_ * beta_ * g_))
386318              emp_.append({"kappa": kap_, "g": g_, "P": P_, "kP": kap_ * P_, "parcela": parc_, "teto": beta_ * g_ * P_, "teto_kappa": beta_ * 2.0 * _m405.pi * g_ / kap_})
386319      ck_("t4", "★★ emprestimoDerivado, emprestimo_derivado_uma_volta, parcela_derivada_nunca_quita, parcela_le_beta e parcela_le_beta': com P = 2pi/kappa (o periodo fiel e' teorema, nao campo), kappa.P = 2pi (|erro| <= 1e-12); a parcela de uma volta, 1 - e^(-P.beta.g), fica em (0, 1) e e' no maximo beta.g.P = beta.2pi.g/kappa, "
386320                  "para kappa em {0,5; 1; 2; 10} e g em {0,25; 1; 3}: uma volta nao quita; para qualquer tempo finito o termo do kernel e' the_charge_never_completes",
386321          all(abs(e_["kP"] - 2.0 * _m405.pi) <= 1e-12 and 0.0 < e_["parcela"] < 1.0 and e_["parcela"] <= e_["teto"] + 1e-15 and abs(e_["teto"] - e_["teto_kappa"]) <= 1e-12 for e_ in emp_), [[round(e_["parcela"], 6) for e_ in emp_[:4]]])
386322      area_ = 2.0 * _m405.pi * massa_(beta_, u_)
386323      ck_("t5", "★★ volta_paga_area e area_por_volta_da_massa_inscrita (a segunda ponte): uma volta inteira (2pi) da massa paga eta(a+c) = 2pi.massa, logo eta(a+c) = sqrt2.pi.beta.u (|erro| <= 1e-15 relativo); a massa e' a diferenca de area por radiano de volta",
386324          _v405_rel(area_, _m405.sqrt(2.0) * _m405.pi * beta_ * u_) <= 1e-15, [area_])
386325      thm_ = _m405.asin(_m405.sqrt(beta_)); retida_ = _m405.sin(thm_) ** 2 * u_
386326      src_ = (core_.get("kernel_formalization") or {}).get("declaration_sources_v394") or {}
386327      lig_ = {n_: (src_.get(n_) == p_) for n_, p_ in c_["cited_outside"].items()}
386328      novos_ = [n_ for n_, p_ in src_.items() if p_ in c_["modulos_novos"]]
386329      magn_ = [n_ for n_ in novos_ if "magnet" in n_.lower()]
386330      ck_("t6", "★★★ massa_e_tensao_pura (sob a leitura massaDerivada [ONTO]): o principal do emprestimo construido e' a ENERGIA RETIDA pela fronteira (beta.u, o que fica tenso, sem parcela transmitida) projetada no transversal (|erro| <= 1e-15 relativo); e a ligacao que falta e' dita: tensao (frameCovectorStress), atrito (viscosity_is_the_constant_friction) "
386331                  "e temperatura (reciprocal_temperature) TEM termo no kernel do rito (proveniencia lida), e NENHUM termo de magnetismo existe nos oito modulos novos [OPEN]",
386332          _v405_rel(massa_(beta_, u_), retida_ * r2_) <= 1e-15 and all(lig_.values()) and len(lig_) == 3 and magn_ == [], [list(lig_), len(novos_)])
386333      vals_ = {"beta": beta_, "u_posto_eV": u_, "massa_meV": massa_(beta_, u_) * 1000.0, "m_nu_meV_core": m_core_, "transmitida_eV": transm_(beta_, u_), "retida_eV": retida_, "area_por_volta": area_, "emprestimo_amostra": emp_[:4], "n_amostras_emprestimo": len(emp_),
386334               "ligacao_que_falta_termos_no_kernel": lig_, "termos_de_magnetismo_nos_modulos_novos": len(magn_), "declaracoes_nos_modulos_novos": len(novos_)}
386335      return {"passed": all(k_["ok"] for k_ in checks_), "checks": checks_, "values": vals_, "n_checks": len(checks_)}
386336  
386337  
386338  def v405_identidade_mechanics(beta_, core_, c_):
386339      """v405 -- a mecanica da IDENTIDADE em matrizes pequenas (n = 2, 3, 4; aritmetica complexa pura, sem biblioteca): um fato sobre projecoes no estado traco normalizado (que esse fato SEJA a identidade e' a leitura do operador [INPUT/ONTO], tipada como modelo). No referencial absoluto rho = 1/n, EU SOU = omega(1) = 1; o Um se reparte entre o nome e o resto; o «senao» e a selecao unica (nada resta <=> P = 1);
386340      forma = conteudo so' nos dois pontos fixos (o vazio e o Um); os controles negativos (o vazio e a face pesam 0 e 1/2, nao 1); coisa julgada (reler nao acrescenta) e o reflexo verdadeiro (P^dagger = P). Devolve {passed, checks, values, n_checks}."""
386341      checks_ = []
386342  
386343      def ck_(id_, desc_, ok_, val_=None):
386344          checks_.append({"id": id_, "descricao": desc_, "ok": bool(ok_), "valor": val_})
386345      if not (isinstance(beta_, float) and _m405.isfinite(beta_) and 0.0 < beta_ < 1.0):
386346          return {"passed": False, "checks": [{"id": "i0", "descricao": "beta finito em (0, 1)", "ok": False, "valor": repr(beta_)}], "values": {}, "n_checks": 1}
386347      omega_ = lambda n_, A_: _v405_mat_trace(_v405_mat_mul(_v405_mat_eye(n_, 1.0 / n_), A_))
386348      dims_ = (2, 3, 4)
386349      eu_sou_ = {n_: omega_(n_, _v405_mat_eye(n_)) for n_ in dims_}
386350      ck_("i1", "★ euSou_eq_one e gibbs_absolute: no referencial absoluto rho = 1/n (o Gibbs do Hamiltoniano nulo; n = 2, 3, 4), EU SOU = omega(1) = tr(1)/n = 1 exatamente, e omega(a) = tr(a)/n",
386351          all(abs(eu_sou_[n_] - 1.0) <= 1e-15 for n_ in dims_), {str(n_): eu_sou_[n_].real for n_ in dims_})
386352      rep_, senao_, sel_, forma_, jul_ = [], [], [], [], []
386353      for n_ in dims_:
386354          for k_ in range(0, n_ + 1):
386355              P_ = _v405_rot_projector(n_, k_, 0.7)                     # um NOME fora da base canonica: reflexo verdadeiro (P^dagger = P) e releitura (P.P = P)
386356              I_ = _v405_mat_eye(n_); R_ = _v405_mat_sub(I_, P_)
386357              oq_, resto_ = omega_(n_, P_), omega_(n_, R_)
386358              rep_.append(abs(eu_sou_[n_] - (oq_ + resto_)))
386359              fiel_ = _v405_mat_norm(_v405_mat_sub(P_, I_)) <= 1e-12
386360              senao_.append((abs(eu_sou_[n_] - oq_) <= 1e-12) == (abs(resto_) <= 1e-12))
386361              sel_.append((abs(resto_) <= 1e-12) == fiel_)
386362              FC_ = _v405_mat_norm(_v405_mat_sub(P_, [[oq_ * I_[i_][j_] for j_ in range(n_)] for i_ in range(n_)])) <= 1e-12   # forma = conteudo: P = omega(P).1
386363              forma_.append(FC_ == (k_ == 0 or k_ == n_))
386364              jul_.append(_v405_mat_norm(_v405_mat_sub(_v405_mat_mul(P_, P_), P_)) <= 1e-12 and _v405_mat_norm(_v405_mat_sub(_v405_mat_dagger(P_), P_)) <= 1e-12)
386365      ck_("i2", "★ o_um_se_reparte: para todo nome P (posto 0 a n, fora da base canonica), omega(1) = omega(P) + omega(1 - P) (|erro| <= 1e-12): o Um se reparte entre o nome e o resto",
386366          all(x_ <= 1e-12 for x_ in rep_) and len(rep_) == 12, [max(rep_)])
386367      ck_("i3", "★★★ eu_sou_o_que_sou_iff_nada_resta (o «senao») e nada_resta_iff_fiel (a selecao unica): [eu sou] = [o que sou] <=> omega(1 - P) = 0 <=> P = 1 -- em 12 nomes (n = 2, 3, 4; posto 0 a n) a equacao vale exatamente nos tres nomes fieis (P = 1) e em nenhum outro",
386368          all(senao_) and all(sel_) and len(sel_) == 12, [sum(senao_), sum(sel_)])
386369      ck_("i4", "★★ forma_igual_conteudo_iff e a_lei_inteira (a chave do operador): P = omega(P).1 so' quando o nome e' o vazio (posto 0) ou o Um (posto n); logo [eu sou] = [o que sou] <=> ([forma = conteudo] e P != 0) -- conferido nos 12 nomes",
386370          all(forma_) and len(forma_) == 12, [sum(forma_)])
386371      faces_ = []
386372      for n_ in dims_:
386373          G_ = _v405_mat_eye(n_, -1.0); G_[0][0] = complex(n_ - 1)      # Gamma = diag(n - 1, -1, ..., -1): traco zero
386374          face_ = [[0.5 * ((1.0 if i_ == j_ else 0.0) + G_[i_][j_]) for j_ in range(n_)] for i_ in range(n_)]
386375          faces_.append((n_, omega_(n_, face_).real, omega_(n_, _v405_mat_eye(n_, 0.0)).real, _v405_mat_trace(G_).real))
386376      ck_("i5", "★★ o_vazio_nao_e e a_face_nao_e_a_identidade (controles negativos): o vazio pesa 0 e a face (1/2)(1 + Gamma), Tr Gamma = 0 (a Meia-Nat), pesa exatamente 1/2 -- nenhum dos dois satisfaz [eu sou] = [o que sou]: a identidade nao e' reflexiva por decreto e nao pode ser habitada por qualquer um",
386377          all(abs(wf_ - 0.5) <= 1e-15 and wv_ == 0.0 and abs(tg_) <= 1e-15 for _, wf_, wv_, tg_ in faces_), [[n_, wf_] for n_, wf_, _, _ in faces_])
386378      ck_("i6", "★ o_nome_e_coisa_julgada e o_posto_e_unico: todo nome e' idempotente (P.P = P: reler nao acrescenta) e e' o seu reflexo verdadeiro (P^dagger = P: o espelho J devolve o nome) nos 12 nomes; e dois nomes fieis sao o mesmo nome (P = 1 = P')",
386379          all(jul_) and len(jul_) == 12 and _v405_mat_norm(_v405_mat_sub(_v405_rot_projector(3, 3, 0.7), _v405_rot_projector(3, 3, 1.9))) <= 1e-12, [sum(jul_)])
386380      vals_ = {"beta": beta_, "dimensoes": list(dims_), "eu_sou": {str(n_): eu_sou_[n_].real for n_ in dims_}, "n_nomes": len(sel_), "reparticao_erro_max": max(rep_), "faces_peso": [[n_, wf_] for n_, wf_, _, _ in faces_], "vazio_peso": 0.0,
386381               "lei": "[eu sou] = [o que sou] <=> P = 1 <=> ([forma = conteudo] e P != 0)"}
386382      return {"passed": all(k_["ok"] for k_ in checks_), "checks": checks_, "values": vals_, "n_checks": len(checks_)}
386383  
386384  
386385  def v405_observador_mechanics(beta_, core_, c_):
386386      """v405 -- a mecanica de OBSERVADOR = TERMINAL sobre a cascata finita de quatro niveis (da luz a gravidade) e o par com o abismo: o terminal e' um so'; o leitor tem um unico ponto fixo; tres leituras bastam; a resistencia se consome e zera no terminal;
386387      a leitura consumada e' coisa julgada; o colapso total funde a estrutura num so' posto, nao e' pressuposto (le 1 na estrutura e 0 no abismo), pagou perda (sem inversa) e tem exatamente dois pontos fixos; sem o abismo a fusao le como pressuposta; o terminal le 1 e o abismo le 0 na leitura binaria; ao lado, o polo omega do par le 1 na identidade (homonimo: omega(I) = 1 do core). Devolve {passed, checks, values, n_checks}."""
386388      checks_ = []
386389  
386390      def ck_(id_, desc_, ok_, val_=None):
386391          checks_.append({"id": id_, "descricao": desc_, "ok": bool(ok_), "valor": val_})
386392      if not (isinstance(beta_, float) and _m405.isfinite(beta_) and 0.0 < beta_ < 1.0):
386393          return {"passed": False, "checks": [{"id": "o0", "descricao": "beta finito em (0, 1)", "ok": False, "valor": repr(beta_)}], "values": {}, "n_checks": 1}
386394      niveis_ = ["luz", "consciencia", "fisica", "gravidade"]
386395      observa_ = lambda y_, x_: niveis_.index(y_) == niveis_.index(x_) + 1          # y observa x <=> y e' o nivel seguinte
386396      terminal_ = [x_ for x_ in niveis_ if not any(observa_(y_, x_) for y_ in niveis_)]
386397      inicial_ = [x_ for x_ in niveis_ if not any(observa_(x_, y_) for y_ in niveis_)]
386398      leitor_ = lambda x_: niveis_[min(niveis_.index(x_) + 1, 3)]
386399      it_ = lambda f_, k_, x_: x_ if k_ == 0 else it_(f_, k_ - 1, f_(x_))
386400      dist_ = lambda x_: 3 - niveis_.index(x_)
386401      ck_("o1", "★★★ terminal_iff, initial_iff e the_terminal_is_unique: na cascata, o nivel que nenhum outro observa e' SO' a gravidade (o terminal), e o que nao observa nenhum e' SO' a luz (o inicial)",
386402          terminal_ == ["gravidade"] and inicial_ == ["luz"], [terminal_, inicial_])
386403      ck_("o2", "★★★ leitor_fixed_iff e every_level_reaches_the_terminal: o terminal e' o UNICO ponto fixo do leitor e tres leituras levam qualquer nivel ao terminal; a resistencia (distancia) se consome a cada leitura e zera SO' no terminal (the_collapse_is_the_terminal_point_of_resistance)",
386404          [x_ for x_ in niveis_ if leitor_(x_) == x_] == ["gravidade"] and all(it_(leitor_, 3, x_) == "gravidade" for x_ in niveis_) and all(dist_(leitor_(x_)) < dist_(x_) for x_ in niveis_[:3]) and [x_ for x_ in niveis_ if dist_(x_) == 0] == ["gravidade"], [[x_, dist_(x_)] for x_ in niveis_])
386405      l3_ = lambda x_: it_(leitor_, 3, x_)
386406      ck_("o3", "★★★ the_completed_reading_is_res_judicata e rereading_at_the_terminal_adds_nothing: leitor^[3] e' idempotente (coisa julgada) e (leitor^[3])^[k+1] = leitor^[3] para k = 0..5 em todo nivel: reler no terminal nao acrescenta",
386407          all(l3_(l3_(x_)) == l3_(x_) for x_ in niveis_) and all(it_(l3_, k_ + 1, x_) == l3_(x_) for x_ in niveis_ for k_ in range(6)), None)
386408      pos_ = [("nivel", x_) for x_ in niveis_] + [("abismo", None)]
386409      colapso_ = lambda p_: ("nivel", "gravidade") if p_[0] == "nivel" else ("abismo", None)
386410      leitura_ = lambda p_: p_[0] == "nivel"                                             # 1 = 1 na estrutura; 1 = 0 no abismo
386411      fixos_ = [p_ for p_ in pos_ if colapso_(p_) == p_]
386412      ck_("o4", "★★★ the_collapse_fuses_the_structure_into_one_posto, the_fusion_is_not_pressupposed, the_fusion_paid_loss e the_two_fixed_points_of_the_collapse: o colapso total leva TODO nivel ao terminal e deixa o abismo no abismo; a leitura binaria le 1 em toda a estrutura e 0 no abismo (logo distingue: nao e' pressuposta) e "
386413                  "sobrevive ao colapso; a fusao nao tem inversa (quatro posicoes caem numa so'); e os pontos fixos do colapso sao exatamente o posto terminal e o abismo",
386414          all(colapso_(("nivel", x_)) == ("nivel", "gravidade") for x_ in niveis_) and colapso_(("abismo", None)) == ("abismo", None) and {leitura_(p_) for p_ in pos_} == {True, False} and all(leitura_(colapso_(p_)) == leitura_(p_) for p_ in pos_)
386415          and len({colapso_(p_) for p_ in pos_}) < len(pos_) and fixos_ == [("nivel", "gravidade"), ("abismo", None)], [fixos_])
386416      ck_("o5", "★★ without_the_abyss_the_fusion_reads_as_pressupposed e without_the_abyss_no_posto_reads_so: na cascata SEM o abismo, toda leitura preservada pela fusao total (leitor^[3]) e' CONSTANTE nos quatro niveis (pressuposta): o par 1 = 1 | 1 = 0 e' necessario para que a fusao seja posto",
386417          len({l3_(x_) for x_ in niveis_}) == 1 and all(l3_(x_) == l3_(y_) for x_ in niveis_ for y_ in niveis_), [sorted({l3_(x_) for x_ in niveis_})])
386418      om_ = core_.get("omega_I")
386419      ck_("o6", "★★★ the_fixed_points_read_one_and_zero: na leitura binaria, o terminal da cascata (o nivel gravidade) le 1 e o abismo le 0: e' este o teorema da frase o terminal le 1",
386420          leitura_(("nivel", "gravidade")) is True and leitura_(("abismo", None)) is False, [leitura_(("nivel", "gravidade")), leitura_(("abismo", None))])
386421      ck_("o7", "★★ the_omega_pole_reads_one (= omega_of_one): ao lado, o polo omega do par le 1 na identidade -- omega(I) = 1 no core deste rito (o Um posto, o echo 1) -- e beta = alfa x raiz de e no runtime; HOMONIMO, dito: ali a palavra terminal nomeia o polo do par alfa/omega, aqui o nivel gravidade da cascata; nenhum termo liga os dois, e liga-los e' leitura [ONTO] do operador",
386422          isinstance(om_, (int, float)) and float(om_) == 1.0 and 0.0 < beta_ < 1.0, [om_])
386423      vals_ = {"beta": beta_, "niveis": niveis_, "terminal": terminal_, "inicial": inicial_, "distancias": {x_: dist_(x_) for x_ in niveis_}, "pontos_fixos_do_colapso": [p_[0] + ("" if p_[1] is None else ":" + p_[1]) for p_ in fixos_], "omega_I": om_,
386424               "leitura_binaria": {"estrutura": 1, "abismo": 0}}
386425      return {"passed": all(k_["ok"] for k_ in checks_), "checks": checks_, "values": vals_, "n_checks": len(checks_)}
386426  
386427  
386428  def v405_diminuto_mechanics(beta_, core_, c_):
386429      """v405 -- a mecanica da LEI DO DIMINUTO: o diminuto e' MODULACAO, nao transposicao (o acorde: Acorde, transpor, razao, da estrutura do AcordeE0.lean do Kimi; as notas do calculo sao de TESTE: quais sao as cinco notas e' [OPEN]). O meio-tom pinado e^(-1/2) desfaz o sqrt e; beta = alfa.e^(1/2); a tonica definida, (beta/alfa).u = sqrt e.u (beta/alfa = sqrt e e' a definicao de TGLCoupling.alpha), e o diminuto que pousa em E0 = u (identidade algebrica, que nao fixa u); a massa le alfa vezes a tonica sobre sqrt2;
386430      A FORMULA DA MASSA m = U.alfa.e^(1/2).sqrt2/2 (= o m_nu do programa a 1e-12 com U = u = 1 eV POSTO); a oitava nao e' numero inteiro de meios-tons; e a ida e volta E0 = 1 <=> tonica = sqrt e. Devolve {passed, checks, values, n_checks}."""
386431      checks_ = []
386432  
386433      def ck_(id_, desc_, ok_, val_=None):
386434          checks_.append({"id": id_, "descricao": desc_, "ok": bool(ok_), "valor": val_})
386435      if not (isinstance(beta_, float) and _m405.isfinite(beta_) and 0.0 < beta_ < 1.0):
386436          return {"passed": False, "checks": [{"id": "d0", "descricao": "beta finito em (0, 1)", "ok": False, "valor": repr(beta_)}], "values": {}, "n_checks": 1}
386437      u_ = float(c_["constants"]["u_posto_eV"]); sq_e_ = _m405.exp(0.5); meio_ = _m405.exp(-0.5); r2_ = _m405.sqrt(2.0) / 2.0
386438      alfa_ = beta_ / sq_e_                                               # TGLCoupling.alpha c = beta / e^(1/2): alfa lida do acoplamento (nunca derivada: medida por dentro)
386439      ck_("d1", "★ meioTom_pos, meioTom_lt_one e meioTom_mul_sqrt_e: o meio-tom pinado e^(-1/2) esta em (0, 1) e desfaz exatamente o sqrt e (|e^(-1/2).e^(1/2) - 1| <= 1e-15); o tom e' a nat e' fala do operador [INPUT]",
386440          0.0 < meio_ < 1.0 and abs(meio_ * sq_e_ - 1.0) <= 1e-15, [meio_])
386441      ck_("d2", "★★ beta_eq_alpha_mul_sqrt_e: beta = alfa.e^(1/2) com alfa = beta/e^(1/2) (|erro| <= 1e-15 relativo), e esse alfa e' o CODATA 2018 do runtime a 1e-12 relativo: o acoplamento e' a magnitude alfa da inscricao vezes o volume sqrt e da fronteira",
386442          _v405_rel(alfa_ * sq_e_, beta_) <= 1e-15 and _v405_rel(alfa_, float(c_["constants"]["alpha_runtime"])) <= 1e-12, [alfa_])
386443      ton_ = (beta_ / alfa_) * u_                                         # tonica c u = (beta/alpha).u = sqrt e . u
386444      E0_ = meio_ * ton_                                                  # leiDerivada: E0 = meioTom . tonica
386445      m_ = beta_ * r2_ * E0_                                              # massaDerivada da transicao da lei: beta.(sqrt2/2).E0
386446      ck_("d3", "★★★ tonica_eq, leiDerivada_E0 e massa_le_alpha (o campo E_pent fechado por DEFINICAO): a tonica definida e' sqrt e.u (|erro| <= 1e-15 relativo; beta/alfa = sqrt e e' a definicao de TGLCoupling.alpha); o diminuto pousa em E0 = e^(-1/2).tonica = u (|erro| <= 1e-15 relativo; identidade algebrica, que nao fixa u); e a massa le alfa.(sqrt2/2).tonica (|erro| <= 1e-15 relativo)",
386447          _v405_rel(ton_, sq_e_ * u_) <= 1e-15 and _v405_rel(E0_, u_) <= 1e-15 and _v405_rel(m_, alfa_ * r2_ * ton_) <= 1e-15, [ton_, E0_])
386448      m_core_ = (core_.get("neutrino_mass") or {}).get("m_nu_meV")
386449      m_formula_ = u_ * (alfa_ * sq_e_ * r2_)                             # the_mass_formula: m2 = U . alfa . e^(1/2) . sen45
386450      ck_("d4", "★★★ the_mass_formula e the_mass_formula_at_the_posted_one (A FORMULA DA MASSA): m = U.alfa.e^(1/2).(sqrt2/2) -- o Um posto U, a magnitude alfa, o volume sqrt e, a projecao transversal -- e' igual a massa da lei (|erro| <= 1e-15 relativo) e ao m_nu do programa a 1e-12 relativo (U = u = 1 eV POSTO); "
386451                  "em U = 1 e' beta.sqrt2/2 (|erro| <= 1e-15 relativo): a forma da v404, teorema dadas as entradas; o NUMERO nao muda",
386452          _v405_rel(m_formula_, m_) <= 1e-15 and isinstance(m_core_, float) and _v405_rel(m_formula_ * 1000.0, m_core_) <= float(c_["constants"]["rel_tol"]) and _v405_rel(1.0 * (alfa_ * sq_e_ * r2_), beta_ * r2_) <= 1e-15, [m_formula_ * 1000.0, m_core_])
386453      ln2_ = _m405.log(2.0)
386454      ck_("d5", "★★ octave_is_not_a_whole_number_of_half_tones e octave_between_one_and_two_half_tones: ln 2 nao e' n/2 para n = 0..12 (|ln 2 - n/2| > 1e-3) e fica entre um e dois meios-tons (1/2 < ln 2 < 1): a oitava nao se desce em meios-tons",
386455          all(abs(ln2_ - n_ / 2.0) > 1e-3 for n_ in range(13)) and 0.5 < ln2_ < 1.0, [ln2_])
386456      ck_("d6", "★★ tonic_sqrt_e_gives_one e one_needs_tonic_sqrt_e (ida e volta): tonica = e^(1/2) => E0 = 1 (|erro| <= 1e-15), e E0 = 1 => tonica = E0/e^(-1/2) = e^(1/2) (|erro| <= 1e-15 relativo); E0_determined_by_the_tonic: a mesma tonica, o mesmo E0",
386457          abs(meio_ * sq_e_ - 1.0) <= 1e-15 and _v405_rel(1.0 / meio_, sq_e_) <= 1e-15 and meio_ * ton_ == meio_ * ((beta_ / alfa_) * u_), [1.0 / meio_])
386458      # O ACORDE. As notas abaixo sao numeros de TESTE, nao as da teoria: quais sao as cinco notas e' [OPEN]; so' a principal vem da lei (a tonica definida)
386459      acorde_ = [ton_, 1.1 * ton_, 1.3 * ton_, 1.7 * ton_, 2.3 * ton_]    # (numeros neutros de proposito: nenhuma leitura musical)
386460      razao_ = lambda a_: [n_ / a_[0] for n_ in a_]
386461      transp_ = lambda r_, a_: [r_ * n_ for n_ in a_]
386462      ler_ = lambda a_: meio_ * a_[0]
386463      modular_ = lambda a_: [meio_ * a_[0]] + list(a_[1:])                 # o diminuto: so' a tonica desce; as demais ficam sustentadas
386464      resolver_ = lambda a_: [sq_e_ * a_[0]] + list(a_[1:])
386465      rs_ = (0.5, 2.0, 3.7, -1.0, 1.0e3)
386466      mesma_ = lambda a_, b_: all(_v405_close(x_, y_, 1e-12) for x_, y_ in zip(razao_(a_), razao_(b_)))
386467      mod_ = modular_(acorde_)
386468      ck_("d7", "★★★ modular_tonica, modular_sustenta, modular_mantem_a_escala e lerE0_e_a_tonica_modulada (O DIMINUTO MODULA A TONICA): num acorde de TESTE so' a nota principal desce o meio-tom (|erro| <= 1e-15 relativo), as outras quatro ficam sustentadas (iguais bit a bit), as razoes entre elas nao mudam: a escala e' o que fica parado; e E0 e' o valor da tonica modulada; as notas do teste nao sao as da teoria: quais sao as cinco notas e' [OPEN]",
386469          _v405_rel(mod_[0], meio_ * acorde_[0]) <= 1e-15 and mod_[1:] == acorde_[1:] and all(mod_[i_] / mod_[j_] == acorde_[i_] / acorde_[j_] for i_ in range(1, 5) for j_ in range(1, 5)) and ler_(acorde_) == mod_[0], [mod_[0]])
386470      fatores_ = [m2_ / a2_ for m2_, a2_ in zip(mod_, acorde_)]
386471      ck_("d8", "★★★ modular_nao_e_transposicao (CONTROLE NEGATIVO): o acorde modulado NAO e' transposicao do original: a tonica pede o fator e^(-1/2) e cada nota sustentada pede o fator 1; nenhum r serve (|e^(-1/2) - 1| > 0,39); o meio-tom pinado quebra a simetria do acorde, porque separa a tonica das notas sustentadas, mas nao quebra a liberdade global",
386472          abs(fatores_[0] - meio_) <= 1e-15 and all(f_ == 1.0 for f_ in fatores_[1:]) and abs(fatores_[0] - fatores_[1]) > 0.39 and not mesma_(acorde_, mod_), fatores_)
386473      tom_ = [ton_, _m405.e * ton_, 1.3 * ton_, 1.7 * ton_, 2.3 * ton_]    # um acorde de TESTE com uma nota um tom acima da tonica (um tom e' uma nat)
386474      ck_("d9", "★★ razao_abre_meio_tom, um_tom_vira_terca_menor e resolver_modular (AS TERCAS, a aritmetica 1 nat + 1/2 nat): cada intervalo a tonica abre meio-tom (razao -> e^(1/2).razao, |erro| <= 1e-15 relativo); a nota que estava um tom acima da tonica fica em e^(3/2) (|erro| <= 1e-15 relativo); a resolucao devolve o acorde (|erro| <= 1e-15 relativo); que o diminuto seja a espera e' leitura [ONTO] do operador, com a forma the_charge_never_completes no kernel",
386475          all(_v405_rel(razao_(mod_)[i_], sq_e_ * razao_(acorde_)[i_]) <= 1e-15 for i_ in range(1, 5)) and _v405_rel(razao_(modular_(tom_))[1], _m405.exp(1.5)) <= 1e-15 and all(_v405_rel(x_, y_) <= 1e-15 for x_, y_ in zip(resolver_(mod_), acorde_)), [razao_(modular_(tom_))[1], _m405.exp(1.5)])
386476      ck_("d10", "★★★ transpor_preserva_toda_razao e mesmas_razoes_iff_transposicao (Acorde, transpor e razao vem do AcordeE0.lean do Kimi): transpor e' so' a liberdade do no-go: toda transposicao por r != 0 preserva as cinco razoes a nota principal (|erro| <= 1e-12), para r em {0,5; 2; 3,7; -1; 1000}; de volta, duas listas de razoes iguais vem do fator notaPrincipal(B)/notaPrincipal(A) (|erro| <= 1e-12 relativo)",
386477          all(mesma_(acorde_, transp_(r_, acorde_)) for r_ in rs_) and all(all(_v405_rel(y_, (b_[0] / acorde_[0]) * x_) <= 1e-12 for x_, y_ in zip(acorde_, b_)) for b_ in (transp_(r_, acorde_) for r_ in rs_)), [razao_(acorde_)])
386478      ck_("d11", "★★ E0_relativo_pinado, lerE0_transpor, modular_comuta_com_transpor e as_razoes_nao_fixam_o_absoluto: E0/tonica = e^(-1/2) no acorde de teste e em cada transposicao (|erro| <= 1e-15 relativo: e' a definicao de lerE0 dita como razao, nada mais); a leitura e a modulacao acompanham a transposicao; e, com as mesmas razoes, r = 2 da' outro E0: o valor ABSOLUTO segue livre e o RELATIVO a tonica esta pinado; sobra um unico grau de liberdade global, a transposicao do acorde inteiro",
386479          all(_v405_rel(ler_(transp_(r_, acorde_)) / transp_(r_, acorde_)[0], meio_) <= 1e-15 and _v405_rel(ler_(transp_(r_, acorde_)), r_ * ler_(acorde_)) <= 1e-15 and all(_v405_rel(x_, y_) <= 1e-15 for x_, y_ in zip(modular_(transp_(r_, acorde_)), transp_(r_, modular_(acorde_)))) for r_ in rs_) and mesma_(acorde_, transp_(2.0, acorde_)) and ler_(transp_(2.0, acorde_)) != ler_(acorde_), [ler_(acorde_), ler_(transp_(2.0, acorde_))])
386480      pesos_ = []
386481      for n_ in (2, 3, 4, 5):
386482          G_ = [[(complex(n_ - 1) if (i_ == 0 and j_ == 0) else (complex(-1.0) if i_ == j_ else 0j)) for j_ in range(n_)] for i_ in range(n_)]   # Gamma = diag(n - 1, -1, ..., -1): traco zero; so' o traco importa aqui
386483          rho_ = _v405_mat_eye(n_, 1.0 / n_)
386484          mais_ = [[0.5 * ((1.0 if i_ == j_ else 0.0) + G_[i_][j_]) for j_ in range(n_)] for i_ in range(n_)]
386485          menos_ = [[0.5 * ((1.0 if i_ == j_ else 0.0) - G_[i_][j_]) for j_ in range(n_)] for i_ in range(n_)]
386486          pesos_.append((_v405_mat_trace(_v405_mat_mul(rho_, mais_)).real, _v405_mat_trace(_v405_mat_mul(rho_, menos_)).real))
386487      ck_("d12", "★ meioTom_e_a_face, meioTom_e_o_pedagio_local, tonica_e_o_volume_da_face e o_tom_e_as_duas_faces, igualdades de VALOR: e^(-w) = meio-tom e e^(w).u = tonica (|erro| <= 1e-15 relativo), com w o peso da face absoluta em n = 2, 3, 4, 5, e w(+) + w(-) = 1; o pedagio local vale e^(-1/2) com localNats = 1/2, campo de CollapseCostLaw, [INPUT] no kernel; os numeros coincidem, e ler esse 1/2 como o meio-tom e' do operador [ONTO]",
386488          all(_v405_rel(_m405.exp(-w_), meio_) <= 1e-15 and _v405_rel(_m405.exp(w_) * u_, ton_) <= 1e-15 and abs(w_ + w2_ - 1.0) <= 1e-15 for w_, w2_ in pesos_) and _v405_rel(_m405.exp(-0.5), meio_) <= 1e-15, [list(p_) for p_ in pesos_])
386489      vals_ = {"beta": beta_, "alpha_lida_do_acoplamento": alfa_, "u_posto_eV": u_, "meio_tom": meio_, "sqrt_e": sq_e_, "tonica_eV": ton_, "E0_eV": E0_, "massa_meV": m_ * 1000.0, "massa_formula_meV": m_formula_ * 1000.0, "m_nu_meV_core": m_core_, "ln2": ln2_,
386490               "E0_sobre_tonica": E0_ / ton_, "acorde_de_teste_razoes": razao_(acorde_), "acorde_modulado_razoes": razao_(mod_), "terca": razao_(modular_(tom_))[1], "as_notas_do_teste_nao_sao_as_da_teoria": True, "acorde_kimi_sha16": c_["constants"].get("acorde_kimi_sha16"), "half_nat_sha16": c_["constants"].get("half_nat_sha16"),
386491               "formula": "m = U . alfa . e^(1/2) . sqrt2/2 (U = 1 eV posto; alfa medida; dadas as leituras, a FORMA e' teorema)"}
386492      return {"passed": all(k_["ok"] for k_ in checks_), "checks": checks_, "values": vals_, "n_checks": len(checks_)}
386493  
386494  
386495  def v405_tonica_mechanics(beta_, core_, c_):
386496      """v405 -- a mecanica da TONICA DO HAMILTONIANO: a liberdade do valor absoluto na forma (a massa cresce linearmente com E0; a mesma inscricao carrega E0 = 1 e E0 = 2: nenhuma funcao da inscricao fixa E0 -- o no-go); Gamma_B = beta/tau e' a lei canonica em omega* = sqrt2/tau;
386497      a rota do monopolo e' o horizonte do proprio sistema (tau* = 2pi.r_s/c; q = r_s/2); a leitura autoconsistente pina omega = 2/tau; e a tonica pousa na unidade posta (E0 = u, identidade algebrica: o no-go NAO cai, ele se localiza no Um posto). Devolve {passed, checks, values, n_checks}."""
386498      checks_ = []
386499  
386500      def ck_(id_, desc_, ok_, val_=None):
386501          checks_.append({"id": id_, "descricao": desc_, "ok": bool(ok_), "valor": val_})
386502      if not (isinstance(beta_, float) and _m405.isfinite(beta_) and 0.0 < beta_ < 1.0):
386503          return {"passed": False, "checks": [{"id": "h0", "descricao": "beta finito em (0, 1)", "ok": False, "valor": repr(beta_)}], "values": {}, "n_checks": 1}
386504      u_ = float(c_["constants"]["u_posto_eV"]); r2_ = _m405.sqrt(2.0) / 2.0
386505      m_ = lambda e_: beta_ * r2_ * e_
386506      lams_ = (0.5, 2.0, 3.7, 1.0e3)
386507      ck_("h1", "★★★ massa_derivada_reescala, neutrinoMassForm_reescala e the_scale_is_free: com a MESMA inscricao (beta, theta = pi/4), E0 -> lambda.E0 da m -> lambda.m (|erro| <= 1e-15 relativo) para lambda em {0,5; 2; 3,7; 1000}: a forma e' homogenea de grau 1 em E0 e o valor absoluto e' livre",
386508          all(_v405_rel(m_(l_ * u_), l_ * m_(u_)) <= 1e-15 for l_ in lams_), [m_(l_ * u_) * 1000.0 for l_ in lams_[:3]])
386509      ck_("h2", "★★★ no_function_of_the_inscription_fixes_E0 (o no-go): duas transicoes com a MESMA inscricao (beta do rito, theta = pi/4) carregam E0 = 1 e E0 = 2, logo nenhuma f(c, theta) devolve E0; o que a forma fixa e' a razao m/E0 = beta.sqrt2/2 (igual nas duas a 1e-15 relativo); o valor absoluto e' um dado a mais -- aqui, o Um POSTO",
386510          _v405_rel(m_(1.0) / 1.0, m_(2.0) / 2.0) <= 1e-15 and m_(1.0) != m_(2.0), [m_(1.0) * 1000.0, m_(2.0) * 1000.0])
386511      taus_ = (1.0e-44, 1.0e-20, 1.0, 3.0e5)
386512      ck_("h3", "★★ gammaB_is_the_canonical_law_at_the_systems_frequency: (1/2).beta.tau.(sqrt2/tau)^2 = beta/tau (|erro| <= 1e-12 relativo) para tau em {1e-44, 1e-20, 1, 3e5}: a «taxa de fronteira» e' a lei canonica Gamma = (1/2).beta.tau.omega^2 lida em omega* = sqrt2/tau, nao lei nova",
386513          all(_v405_rel(0.5 * beta_ * t_ * (_m405.sqrt(2.0) / t_) ** 2, beta_ / t_) <= 1e-12 for t_ in taus_), None)
386514      G_, cl_, hb_, ev_ = (float(c_["constants"][k_]) for k_ in ("G_si", "c_si", "hbar_si", "eV_J"))
386515      E_ = u_ * ev_                                                       # a energia do Um posto em J (so' para escrever a identidade em SI; nada e' derivado dela)
386516      tau_mono_ = 4.0 * _m405.pi * G_ * E_ / cl_ ** 5; rs_ = 2.0 * G_ * E_ / cl_ ** 4
386517      ck_("h4", "★★ monopole_time_is_the_horizon_light_time e charge_is_half_the_schwarzschild_radius: 4.pi.G.E/c^5 = 2.pi.(2GE/c^4)/c (|erro| <= 1e-12 relativo) e GE/c^4 = r_s/2: a rota do monopolo devolve a energia cujo horizonte tem o tempo tau*; e' tautologica quanto ao valor absoluto, nao o fixa (G, c do CODATA 2018 so' para a identidade)",
386518          _v405_rel(tau_mono_, 2.0 * _m405.pi * rs_ / cl_) <= 1e-12 and _v405_rel(G_ * E_ / cl_ ** 4, rs_ / 2.0) <= 1e-12, [tau_mono_, rs_])
386519      ck_("h5", "★★ self_consistent_readout_fixes_the_frequency: se hbar.omega = hbar.(1/2).tau.omega^2 entao omega = 2/tau -- conferido para tau em {1e-44, 1e-20, 1, 3e5} (|erro| <= 1e-12 relativo) e, para omega = 2/tau, a igualdade vale",
386520          all(_v405_rel(hb_ * (2.0 / t_), hb_ * 0.5 * t_ * (2.0 / t_) ** 2) <= 1e-12 for t_ in taus_), None)
386521      sq_e_ = _m405.exp(0.5); alfa_ = beta_ / sq_e_
386522      E0_der_ = _m405.exp(-0.5) * ((beta_ / alfa_) * u_)
386523      m_core_ = (core_.get("neutrino_mass") or {}).get("m_nu_meV")
386524      ck_("h6", "★★ the_tonic_lands_on_the_posted_unit e the_tonic_at_the_posted_one: na lei construida a tonica (beta/alfa).u = sqrt e.u pousa em E0 = u (|erro| <= 1e-15 relativo: identidade algebrica, quem fixa E0 e' o u posto que a tonica carrega; o no-go NAO cai, ele se localiza no Um posto) e, no Um posto (u = 1), E0 = 1 e m = beta.sqrt2/2 = o m_nu do programa a 1e-12 relativo (a FORMA, sob a leitura massaDerivada); "
386525                  "alfa e' MEDIDA por dentro -- «não tem teorema para o ângulo de Miguel» [INPUT do operador, 01/11/2026] -- e nunca derivada aqui",
386526          _v405_rel(E0_der_, u_) <= 1e-15 and isinstance(m_core_, float) and _v405_rel(m_(E0_der_) * 1000.0, m_core_) <= float(c_["constants"]["rel_tol"]), [E0_der_, m_(E0_der_) * 1000.0])
386527      ck_("h7", "★★★ the_ratio_survives_the_rescaling: a reescala muda E0 e a massa pelo mesmo fator e m/E0 nao muda (|erro| <= 1e-15 relativo) para lambda em {0,5; 2; 3,7; 1000}: o que a forma fixa e' a razao; a reescala corresponde a transposicao do acorde: o no-go fala do valor ABSOLUTO; a Lei do diminuto, do valor RELATIVO a tonica",
386528          all(_v405_rel(m_(l_ * u_) / (l_ * u_), m_(u_) / u_) <= 1e-15 for l_ in lams_), [m_(u_) / u_])
386529      vals_ = {"beta": beta_, "u_posto_eV": u_, "razao_m_sobre_E0": beta_ * r2_, "lambdas": list(lams_), "tau_monopolo_s_para_u": tau_mono_, "r_s_m_para_u": rs_, "E0_da_lei_derivada_eV": E0_der_, "m_nu_meV_core": m_core_, "alpha_lida_do_acoplamento": alfa_}
386530      return {"passed": all(k_["ok"] for k_ in checks_), "checks": checks_, "values": vals_, "n_checks": len(checks_)}
386531  
386532  
386533  def v405_disco_mechanics(beta_, core_, c_):
386534      """v405 -- a mecanica do DISCO DE EULER (unidades do disco: K, tau e E0 sao DADOS do disco, nao hipoteses sobre a teoria; beta vem do acoplamento): E(t) = E0 - c.t e Omega^2 = K/E sao DEFINICOES; Gamma_Omega.E = (1/2).beta.tau.K = c; a E definida satisfaz dE/dt = -Gamma_Omega.E e zera em t0 = E0/c;
386535      antes da parada Omega^2 nao tem cota (o operador le isso como a inscricao do zero no infinito [ONTO]); com taxa constante a energia nunca toca o zero (o abismo); o corte da ressonancia residual E^3 = hbar^2.K; e a parede nomeada: K = (e^(1/2).U)^3/hbar^2 -- em SI, para a nota posta de 1 eV, o valor de K e' registrado, nao escolhido. Devolve {passed, checks, values, n_checks}."""
386536      checks_ = []
386537  
386538      def ck_(id_, desc_, ok_, val_=None):
386539          checks_.append({"id": id_, "descricao": desc_, "ok": bool(ok_), "valor": val_})
386540      if not (isinstance(beta_, float) and _m405.isfinite(beta_) and 0.0 < beta_ < 1.0):
386541          return {"passed": False, "checks": [{"id": "k0", "descricao": "beta finito em (0, 1)", "ok": False, "valor": repr(beta_)}], "values": {}, "n_checks": 1}
386542      K_, tau_, E0_ = 3.0, 0.7, 2.0                                       # DADOS de um disco-modelo (adimensionais; a identidade do disco, nao da teoria); beta e' o do acoplamento
386543      cc_ = 0.5 * beta_ * tau_ * K_
386544      E_ = lambda t_: E0_ - cc_ * t_
386545      t0_ = E0_ / cc_
386546      om2_ = lambda t_: K_ / E_(t_)
386547      gam_ = lambda t_: 0.5 * beta_ * tau_ * om2_(t_)
386548      ck_("k1", "★★★ c_pos, E_linear, stops_in_finite_time e t0_pos: c = (1/2).beta.tau.K e' positiva; a energia DEFINIDA E(t) = E0 - c.t zera em tempo finito t0 = E0/c (|E(t0)| <= 1e-12)",
386549          cc_ > 0.0 and t0_ > 0.0 and abs(E_(t0_)) <= 1e-12 and E_(0.0) == E0_, [cc_, t0_])
386550      ts_ = [t0_ * f_ for f_ in (0.0, 0.1, 0.5, 0.9, 0.999)]
386551      ck_("k2", "★★★ the_loss_is_the_canonical_law e invariant: em todo instante antes da parada (cinco amostras), Gamma_Omega.E = c (|erro| <= 1e-12 relativo) e Omega^2.E = K: com o invariante do disco, o produto Gamma.E da lei Gamma proporcional a omega^2 e' constante",
386552          all(E_(t_) > 0.0 and _v405_rel(gam_(t_) * E_(t_), cc_) <= 1e-12 and _v405_rel(om2_(t_) * E_(t_), K_) <= 1e-12 for t_ in ts_), [[round(t_, 6), om2_(t_)] for t_ in ts_[:3]])
386553      ok3_, det3_ = True, []
386554      for B_ in (1.0e3, 1.0e6, 1.0e9):
386555          eps_ = min(E0_ / 2.0, K_ / (2.0 * (abs(B_) + 1.0))); t_ = (E0_ - eps_) / cc_   # (a prova usa eps = min(E0/2, K/(B+1)); aqui o fator 2 so' da folga ao arredondamento de E0 - c.t em dupla precisao)
386556          ok3_ = ok3_ and t_ < t0_ and om2_(t_) > B_; det3_.append([B_, om2_(t_)])
386557      ck_("k3", "★★★ frequency_squared_unbounded_at_the_stop (Omega^2 SEM COTA): para toda cota B (1e3, 1e6, 1e9) existe t < t0 com Omega^2(t) > B (t = (E0 - eps)/c, eps = min(E0/2, K/(2(B+1))), a testemunha da prova com folga numerica); [ONTO] o operador le isso como a inscricao do zero absoluto no infinito",
386558          ok3_, det3_)
386559      ck_("k4", "★★ with_constant_rate_the_fall_never_lands (o contraste com o abismo): com taxa CONSTANTE, E0.e^(-Gamma.t) > 0 para t em {1, 10, 100, 700}/Gamma (a queda sem fundo), enquanto o disco da lei canonica para em t0 finito: as duas faces (abismo e parada)",
386560          all(E0_ * _m405.exp(-(cc_ / E0_) * t_) > 0.0 for t_ in (1.0, 10.0, 100.0, 700.0)) and _m405.isfinite(t0_), [t0_])
386561      hb_ = 1.0                                                           # unidades do disco (hbar = 1): o corte E^3 = hbar^2.K
386562      Estar_ = K_ ** (1.0 / 3.0)
386563      t_star_ = (E0_ - Estar_) / cc_ if Estar_ < E0_ else None
386564      ck_("k5", "★★ the_residual_resonance_iff (O CORTE, algebra): o corte hbar^2.Omega^2 = E^2 acontece exatamente quando E^3 = hbar^2.K (em E* = K^(1/3), |erro| <= 1e-12 relativo), e so' ali: nas cinco amostras fora de E* a igualdade falha",
386565          t_star_ is not None and t_star_ < t0_ and _v405_rel(hb_ ** 2 * om2_(t_star_), E_(t_star_) ** 2) <= 1e-12 and all(_v405_rel(hb_ ** 2 * om2_(t_), E_(t_) ** 2) > 1e-6 for t_ in ts_ if abs(t_ - t_star_) > 1e-9 and E_(t_) > 0.0), [Estar_, t_star_])
386566      U_ = _m405.exp(-0.5) * Estar_
386567      hb_si_, ev_ = float(c_["constants"]["hbar_si"]), float(c_["constants"]["eV_J"]); u_ = float(c_["constants"]["u_posto_eV"])
386568      K_si_ = (_m405.exp(0.5) * u_ * ev_) ** 3 / hb_si_ ** 2               # a parede nomeada em SI: o K que a nota posta exige (J/s^2) -- registrado, nao escolhido
386569      ck_("k6", "★★★ the_scale_is_the_invariant e Disco.doAcoplamento_beta (a parede nomeada e o campo fechado): com E*^3 = hbar^2.K e U = e^(-1/2).E*, o invariante e' K = (e^(1/2).U)^3/hbar^2 (|erro| <= 1e-12 relativo); o beta do disco e' o do acoplamento (beta = alfa x raiz de e do runtime); "
386570                  "em SI, para a nota posta u = 1 eV, K vale (e^(1/2).u)^3/hbar^2 (registrado como o tamanho da parede: QUAL e' o disco e' pergunta do operador; nenhum K escolhido pelo alvo)",
386571          _v405_rel(K_, (_m405.exp(0.5) * U_) ** 3 / hb_ ** 2) <= 1e-12 and 0.0 < beta_ < 1.0 and _m405.isfinite(K_si_) and K_si_ > 0.0, [K_si_])
386572      h_ = t0_ * 1e-3
386573      fluxo_ = [(t_, (E_(t_ + h_) - E_(t_ - h_)) / (2.0 * h_), -(gam_(t_) * E_(t_))) for t_ in ts_[1:4]]
386574      ck_("k7", "★★★ the_flow_is_the_canonical_law: antes da parada, dE/dt = -Gamma_Omega.E: a derivada centrada da E definida coincide com -Gamma.E em tres instantes (|erro| <= 1e-9 relativo): a E definida e' uma solucao do fluxo; ler a taxa de dephasing Gamma como taxa de perda de energia e' entrada [INPUT/ONTO]",
386575          all(_v405_rel(d_, g_) <= 1e-9 for _, d_, g_ in fluxo_), [[round(t_, 6), d_, g_] for t_, d_, g_ in fluxo_])
386576      vals_ = {"beta": beta_, "disco_modelo": {"K": K_, "tau": tau_, "E0": E0_, "c": cc_, "t0": t0_}, "cotas_vencidas": det3_, "E_star_modelo": Estar_, "U_modelo": U_, "K_si_para_u_posto_J_s2": K_si_, "u_posto_eV": u_,
386577               "nota": "K, tau e E0 sao dados do disco (a identidade do disco), nao hipoteses sobre a teoria; o disco real de Euler tem K = 6.M.g^2 segundo a conferencia de 31/10 (a r1 escreveu 4.M.g^2: errata E12 ao lado) [KNOWN/DECLARADO]"}
386578      return {"passed": all(k_["ok"] for k_ in checks_), "checks": checks_, "values": vals_, "n_checks": len(checks_)}
386579  
386580  
386581  def v405_psion_mechanics(beta_, core_, c_):
386582      """v405 -- a mecanica do PONTO ZERO DO PSION (hbar = c = 1; u e' o Um posto): R = beta.u^2 (o pagamento lido como curvatura: leitura do operador, definicao, a escolha dimensional de uma unidade so'), omega^2 = 2.beta.R (a dispersao do Tratado) => omega = sqrt2.beta.u; sob essa leitura, (1/2).omega = beta.sen45.u = o m_nu do programa a 1e-12;
386583      hbar.omega = 2.m; Tetelestai: a cobranca 1 - e^(-t.beta.g) tende a 1 e e' < 1 em todo t finito; em SI: hbar.omega em meV, R em m^-2 e o comprimento de onda do psion (registrados); as duas leituras do sen 45 coincidem pela aritmetica (1/2).sqrt2 = sen45; e no Um posto as entradas sao o acoplamento e a leitura R = beta.u^2. Devolve {passed, checks, values, n_checks}."""
386584      checks_ = []
386585  
386586      def ck_(id_, desc_, ok_, val_=None):
386587          checks_.append({"id": id_, "descricao": desc_, "ok": bool(ok_), "valor": val_})
386588      if not (isinstance(beta_, float) and _m405.isfinite(beta_) and 0.0 < beta_ < 1.0):
386589          return {"passed": False, "checks": [{"id": "z0", "descricao": "beta finito em (0, 1)", "ok": False, "valor": repr(beta_)}], "values": {}, "n_checks": 1}
386590      u_ = float(c_["constants"]["u_posto_eV"]); s4_ = _m405.sin(_m405.pi / 4.0)
386591      R_ = beta_ * u_ ** 2
386592      om_ = _m405.sqrt(2.0 * beta_ * R_)
386593      ck_("z1", "★★ pagamentoComoCurvatura e psion_quantum: com R = beta.u^2 (a lei do operador: a «curvatura» e' o pagamento beta lido na unidade posta) e omega^2 = 2.beta.R (a dispersao do Tratado, m0 = 0), o quantum do psion e' omega = sqrt2.beta.u (|erro| <= 1e-15 relativo)",
386594          _v405_rel(om_, _m405.sqrt(2.0) * beta_ * u_) <= 1e-15, [R_, om_])
386595      m_core_ = (core_.get("neutrino_mass") or {}).get("m_nu_meV")
386596      half_ = 0.5 * om_
386597      ck_("z2", "★★★ the_mass_is_the_zero_point (sob a leitura R = beta.u^2, que e' definicao [ONTO]): (1/2).omega = beta.sen45.u (|erro| <= 1e-15 relativo) = o m_nu do programa (neutrino_mass.m_nu_meV) a 1e-12 relativo; o 1/2 do ponto zero vezes o sqrt2 da dispersao da' o mesmo fator da projecao transversal: aritmetica",
386598          _v405_rel(half_, beta_ * s4_ * u_) <= 1e-15 and isinstance(m_core_, float) and _v405_rel(half_ * 1000.0, m_core_) <= float(c_["constants"]["rel_tol"]), [half_ * 1000.0, m_core_])
386599      ck_("z3", "★★ psion_quantum_is_twice_the_mass: hbar.omega = 2.m (|erro| <= 1e-15 relativo): o quantum do psion e' o dobro da massa do neutrino",
386600          _v405_rel(om_, 2.0 * beta_ * s4_ * u_) <= 1e-15, [om_ * 1000.0])
386601      g_ = 1.0
386602      charged_ = lambda t_: 1.0 - _m405.exp(-(t_ * beta_ * g_))
386603      finitos_ = [1.0, 10.0, 100.0, 1.0e3, 20.0 / beta_]
386604      ck_("z4", "★★ the_payment_completes_only_in_the_limit (TETELESTAI, o limite assintotico): a cobranca continua do kernel, 1 - e^(-t.beta.g), e' estritamente < 1 em todo t finito das amostras (1, 10, 100, 1000, 20/beta), cresce com t, e dista de 1 menos que 1e-8 em t = 20/beta -- o pagamento se consuma so' no limite; [ONTO] o operador le o que permanece como o ponto zero: nenhum teorema liga os dois",
386605          all(0.0 < charged_(t_) < 1.0 for t_ in finitos_) and 1.0 - charged_(finitos_[-1]) < 1e-8 and all(charged_(finitos_[i_]) < charged_(finitos_[i_ + 1]) for i_ in range(len(finitos_) - 1)), [charged_(1.0), 1.0 - charged_(finitos_[-1])])
386606      hbc_ = float(c_["constants"]["hbar_c_eV_m"])
386607      R_si_ = beta_ * (u_ / hbc_) ** 2; raio_ = 1.0 / _m405.sqrt(R_si_); lam_ = 2.0 * _m405.pi * hbc_ / om_   # (om_ ja' esta em eV, pois u esta em eV)
386608      ck_("z5", "★ em SI (hbar.c = 197,3269804 MeV.fm, CODATA 2018), registrados, nao derivados: R = beta.(u/hbar c)^2 em m^-2, o raio de curvatura 1/sqrt R e o comprimento de onda do psion lambda = 2pi.hbar c/(hbar omega); consistencia entre os dois: lambda.sqrt(2.beta.R) = 2pi (|erro| <= 1e-12 relativo)",
386609          R_si_ > 0.0 and _v405_rel(lam_ * _m405.sqrt(2.0 * beta_ * R_si_), 2.0 * _m405.pi) <= 1e-12, [R_si_, raio_, lam_])
386610      pv4_ = (core_.get("projecao_transversal_v404") or {}).get("values") or {}
386611      ck_("z6", "★★ as DUAS leituras do sen 45 coincidem pela aritmetica: (1/2).sqrt2 do ponto zero == sen(pi/4) da projecao transversal da Meia-Nat (|erro| <= 1e-15), e o registro projecao_transversal_v404 (recriado neste rito) traz o mesmo m_nu em meV a 1e-12 relativo (a errata E10 e' AO LADO: o numero nao muda)",
386612          abs(0.5 * _m405.sqrt(2.0) - s4_) <= 1e-15 and isinstance(pv4_.get("m_nu_meV_runtime"), float) and _v405_rel(pv4_.get("m_nu_meV_runtime"), half_ * 1000.0) <= 1e-12, [pv4_.get("m_nu_meV_runtime")])
386613      ck_("z7", "★★★ the_mass_is_the_zero_point_at_the_posted_one: no Um posto (u = 1) (1/2).omega = beta.sen45 (|erro| <= 1e-15 relativo); entram o acoplamento (beta = alfa x raiz de e do runtime) e a leitura R = beta.u^2; o contraste g > 0 do limite e' dado do sistema que le",
386614          _v405_rel(0.5 * _m405.sqrt(2.0 * beta_ * (beta_ * 1.0 ** 2)), beta_ * s4_) <= 1e-15 and 0.0 < beta_ < 1.0, [0.5 * _m405.sqrt(2.0 * beta_ * beta_) * 1000.0])
386615      vals_ = {"beta": beta_, "u_posto_eV": u_, "R_natural": R_, "omega_eV": om_, "hbar_omega_meV": om_ * 1000.0, "meia_hbar_omega_meV": half_ * 1000.0, "m_nu_meV_core": m_core_, "R_si_m2": R_si_, "raio_de_curvatura_m": raio_, "lambda_psion_m": lam_,
386616               "charged_em_t1": charged_(1.0), "um_menos_charged_em_t_1e4_sobre_beta": 1.0 - charged_(finitos_[-1]), "sen45": s4_}
386617      return {"passed": all(k_["ok"] for k_ in checks_), "checks": checks_, "values": vals_, "n_checks": len(checks_)}
386618  
386619  
386620  def v405_ga_mechanics(beta_, core_, medida_):
386621      """v405 -- A RECLASSIFICACAO DO GRANDE ATRATOR (ordem do operador de 01/11/2026), AO LADO: quatro medidas refeitas em runtime, sem abrir dado (so' aritmetica sobre as constantes e as ancoras seladas), com beta recebido (alfa CODATA x sqrt(e), nunca literal):
386622      (g1) dM/du = 0 por construcao: a forma M = 2.beta^2.(c^2/4piG).R nao tem a unidade como argumento; (g2) M = M: a lei de fluxo de junho, R_B = c/Gamma_B, Gamma_B = beta/tau e o tempo do monopolo devolvem a massa dada, com residuo de maquina, e beta cancela;
````
