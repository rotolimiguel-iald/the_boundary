<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v421 -->
# `um.py` — edição de leitura, parte 480 de 542 · reading edition, part 480 of 542

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 84.107.091 bytes, sha256 `04474f40a56010b61a8b5bf628b93c9e6d2538a9aa89304d63357fa587413451` (selo v421)
- esta parte · this part: linhas 441.048 a 441.821 do um.py; bytes [79343670, 79418233) da fonte (o original exato desta faixa: `curl -L -r 79343670-79418232 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: `_V405_RECUSA` (l. 441.054), `_v405_registro` (l. 441.057), `ponte_da_massa_v405` (l. 441.082), `massa_tensao_pura_v405` (l. 441.088), `identidade_v405` (l. 441.093), `observador_terminal_v405` (l. 441.098), `lei_do_diminuto_v405` (l. 441.103), `tonica_do_hamiltoniano_v405` (l. 441.108), `disco_de_euler_v405` (l. 441.113), `ponto_zero_do_psion_v405` (l. 441.118), `_V405_CONTRACTS` (l. 441.124), `_V405_TEXTS` (l. 441.730)
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0479.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0481.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0480.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
441048      guarda_ = list(_v392_guarda_texto(_j405.dumps(txt_, ensure_ascii=False))) + list(_v405_guarda_frases(_j405.dumps(txt_, ensure_ascii=False)))   # as duas guardas de texto: a P18 (v392) e a das frases que afirmam demais (v405)
441049      formal_ = bool(kf_.get("all_verified") is True and exact_ and per_ and all(per_.values()) and sup_ and all(sup_.values()) and all(cit_.values()) and all(aux_.values()) and src_ok_ and all(ver_.values()) and key_["in_kernel"] and unc_["in_kernel"] and ctx_["ok"] and not guarda_)
441050      return {"exact_ladder": exact_, "formal_theorems": per_, "support_theorems": sup_, "cited_outside": cit_, "auxiliaries_outside_the_composition": aux_, "embedded_source_ok": src_ok_, "inscriptions": ver_, "unconditional": unc_, "key_theorem": key_,
441051              "context": ctx_, "guarda": guarda_, "formal": formal_}
441052  
441053  
441054  _V405_RECUSA = "TGL_%s_V405__REFUSED_%s__GATE_UNMOVED"
441055  
441056  
441057  def _v405_registro(core, chave_, nome_, tag_):
441058      """v405 -- o miolo comum dos OITO registros de pedra com FUNCAO: le o kernel do rito (evidencia FORMAL), confere o beta (alfa x raiz de e, nunca literal), CALCULA a mecanica da pedra e sela. Fail-closed em cada elo; excecao vira recusa visivel; nao move o gate."""
441059      c_ = _V405_CONTRACTS[chave_]; t_ = _V405_TEXTS[chave_]; mec_ = _V405_MECANICAS[chave_]
441060      f_ = _v405_formal(core, c_, t_)
441061      beta_rt_, beta_rel_, dois_nomes_, beta_ok_ = _v398_beta(core)
441062      out_ = {"all_verified": False, "estatuto": t_["estatuto"], "exact_ladder": f_["exact_ladder"], "formal_theorems": f_["formal_theorems"], "support_theorems": f_["support_theorems"], "cited_outside": f_["cited_outside"], "embedded_source_ok": f_["embedded_source_ok"],
441063              "inscriptions": f_["inscriptions"], "beta_ok": beta_ok_, "beta_core_rel_diff": beta_rel_, "alpha_two_names_same": dois_nomes_, "unconditional": f_["unconditional"], "key_theorem": f_["key_theorem"], "context": f_["context"],
441064              "runtime_executed": False, "does_not_gate_core": True, "scope": t_["escopo"], "limites": t_["limites"], "diz": t_["diz"], "nao_diz": t_["nao_diz"], "guarda_p18_violacoes": f_["guarda"][:5], "nome_do_operador": c_["nome_do_operador"]}
441065      out_.update(t_["extras"])
441066      if not f_["formal"]:
441067          out_["verdict"] = _V405_RECUSA % (tag_, "FORMAL_OR_SOURCE_EVIDENCE")
441068      elif not beta_ok_:
441069          out_["verdict"] = _V405_RECUSA % (tag_, "BETA_IS_NOT_ALPHA_SQRT_E")
441070      else:
441071          try:
441072              mec_r_ = mec_(beta_rt_, core, c_)
441073              out_.update(runtime_executed=True, mechanics={"passed": mec_r_["passed"], "n_checks": mec_r_["n_checks"], "checks": mec_r_["checks"]}, values=mec_r_["values"], all_verified=bool(mec_r_["passed"]))
441074              out_["verdict"] = (t_["veredito_ok"] if mec_r_["passed"] else _V405_RECUSA % (tag_, "MECHANICS_CHECK_FAILED"))
441075          except Exception as e_:   # noqa: BLE001
441076              out_.update(runtime_executed=True, error=repr(e_)[:300])
441077              out_["verdict"] = _V405_RECUSA % (tag_, "RUNTIME_ERROR")
441078      core[nome_] = out_
441079      return out_
441080  
441081  
441082  def ponte_da_massa_v405(core):
441083      """v405 -- A PONTE DA MASSA (nome do operador, 01/11/2026): lida no PONTO REAL do main, logo depois dos tres registros da v404. Le do kernel do PROPRIO rito a pedra (bandeira, trio, modulo), os termos que ela cita, a fonte por sha256, as falas de 30/10 a 01/11 e o cabecalho da pedra no kernel embutido;
441084      e CALCULA, com beta = alfa CODATA 2018 x sqrt(e) em runtime, a FORMA da massa dadas as leituras (m = beta.sqrt2/2.u com u = 1 eV POSTO), o discriminante, os campos fechados e a errata E10 AO LADO do angle_status. Fail-closed em cada elo; nao move o gate. Validade no kernel nao e' creditacao."""
441085      return _v405_registro(core, "ponte", "ponte_da_massa_v405", "PONTE_DA_MASSA")
441086  
441087  
441088  def massa_tensao_pura_v405(core):
441089      """v405 -- MASSA = TENSAO PURA (nome do operador, 01/11/2026): o emprestimo construido (uma volta kappa.P = 2pi, o periodo fiel e' teorema; a parcela nunca quita), a massa como residuo do acoplamento e o principal como a energia RETIDA projetada no transversal; a ligacao que falta dita (tensao, atrito e temperatura tem termo; magnetismo nao). Fail-closed; nao move o gate."""
441090      return _v405_registro(core, "tensao", "massa_tensao_pura_v405", "MASSA_TENSAO_PURA")
441091  
441092  
441093  def identidade_v405(core):
441094      """v405 -- IDENTIDADE (nome do operador, 30/10/2026; a lei do fecho, 01/11/2026): um fato sobre projecoes no estado traco normalizado -- [eu sou] = [o que sou] <=> P = 1 <=> ([forma = conteudo] e P != 0); o «senao», a selecao unica, os controles (o vazio e a face), coisa julgada -- conferido em matrizes pequenas, sem biblioteca; que esse fato SEJA a identidade e' a leitura do operador [INPUT/ONTO], tipada como modelo. Fail-closed; nao move o gate."""
441095      return _v405_registro(core, "identidade", "identidade_v405", "IDENTIDADE")
441096  
441097  
441098  def observador_terminal_v405(core):
441099      """v405 -- OBSERVADOR = TERMINAL (nome do operador, 31/10/2026): o posto do observador e' o terminal; a fusao de tudo num so' posto e' o colapso e o colapso e' um Um posto do kernel (nao pressuposto; pagou perda; dois pontos fixos: o posto e o abismo); sem o par nao ha posto; o terminal le 1. Fail-closed; nao move o gate."""
441100      return _v405_registro(core, "observador", "observador_terminal_v405", "OBSERVADOR_TERMINAL")
441101  
441102  
441103  def lei_do_diminuto_v405(core):
441104      """v405 -- A LEI DO DIMINUTO (nome do operador, 01/11/2026): o meio-tom pinado e^(-1/2), a tonica definida (beta/alfa = sqrt e e' a definicao de TGLCoupling.alpha), o diminuto que pousa em E0 = u (identidade algebrica, que nao fixa u), e A FORMULA DA MASSA m = U.alfa.e^(1/2).sqrt2/2 (o mesmo numero da v404; dadas as entradas, a FORMA e' teorema). Fail-closed; nao move o gate."""
441105      return _v405_registro(core, "diminuto", "lei_do_diminuto_v405", "LEI_DO_DIMINUTO")
441106  
441107  
441108  def tonica_do_hamiltoniano_v405(core):
441109      """v405 -- A TONICA DO HAMILTONIANO (nome do operador, 01/11/2026): o no-go (a forma nao fixa E0: o valor absoluto e' livre, nenhuma funcao da inscricao a devolve), que NAO cai: ele se localiza no Um posto (a tonica pousa em E0 = u, identidade algebrica); as identidades da rota do monopolo e da leitura autoconsistente; alfa medida por dentro, nunca derivada. Fail-closed; nao move o gate."""
441110      return _v405_registro(core, "tonica", "tonica_do_hamiltoniano_v405", "TONICA_DO_HAMILTONIANO")
441111  
441112  
441113  def disco_de_euler_v405(core):
441114      """v405 -- O DISCO DE EULER (nome do operador, 01/11/2026): sob a lei canonica com o invariante Omega^2.E = K a perda e' constante e o disco para em tempo finito; antes da parada a frequencia nao tem cota (a inscricao do zero no infinito); o corte da ressonancia residual E^3 = hbar^2.K; a parede nomeada K = (e^(1/2).U)^3/hbar^2; beta do acoplamento. Fail-closed; nao move o gate."""
441115      return _v405_registro(core, "disco", "disco_de_euler_v405", "DISCO_DE_EULER")
441116  
441117  
441118  def ponto_zero_do_psion_v405(core):
441119      """v405 -- O PONTO ZERO DO PSION (nome do operador, 01/11/2026): sob a leitura R = beta.u^2 (o pagamento lido como curvatura) e com a dispersao do Tratado, (1/2).hbar.omega = beta.sen45.u = a massa do neutrino do programa (a segunda leitura do sen 45, que coincide com a projecao transversal pela aritmetica (1/2).sqrt2 = sen45); Tetelestai e' o limite da cobranca; em SI os numeros ficam registrados. Fail-closed; nao move o gate."""
441120      return _v405_registro(core, "psion", "ponto_zero_do_psion_v405", "PONTO_ZERO_DO_PSION")
441121  
441122  
441123  # ---- v405: os contratos (derivados do build e do core da v404 selada), os textos, as fontes pinadas, as falas de 30/10 a 01/11, o ensaio e os registros por spec
441124  _V405_CONTRACTS = {'ponte': {'stone': {'path': 'TGLExt/PonteDaMassa.lean',
441125                       'sha256': '51f3d207eb5bcba5ac61282eb859b339a419d6c083d3529548c811ab537e74a0',
441126                       'module': 'TGLExt.PonteDaMassa'},
441127             'nome_do_operador': 'Ponte da Massa',
441128             'unconditional': {'theorem': 'TGLExt.PonteDaMassa.a_transicao_existe_para_todo_acoplamento', 'flag': 'ext_pdm405_0033'},
441129             'key_theorem': {'theorem': 'TGLExt.PonteDaMassa.TransicaoParaAMassa.massa_derivada_eq_form', 'flag': 'ext_pdm405_0014'},
441130             'key_statement': 'massa_derivada_eq_form: under the reading massaDerivada (a definition), the mass as the derivative of the transverse '
441131                              'projection at the self-conjugate point EQUALS the neutrino form beta . sin45 . E0; '
441132                              'a_transicao_existe_para_todo_acoplamento: for every coupling the structure is INHABITED with E0 = 1 (the posted One), '
441133                              'theta = pi/4 (written, the reading) and m = beta . sqrt2/2: the fields close, the reading does not become a theorem',
441134             'theorems': {'TGLExt.PonteDaMassa.projecao_hasDerivAt': 'ext_pdm405_0046',
441135                          'TGLExt.PonteDaMassa.half_sq': 'ext_pdm405_0040',
441136                          'TGLExt.PonteDaMassa.deriv_eq_projecao_at_half': 'ext_pdm405_0036',
441137                          'TGLExt.PonteDaMassa.projecao_eq_deriv_iff': 'ext_pdm405_0045',
441138                          'TGLExt.PonteDaMassa.energia_retida_eq': 'ext_pdm405_0039',
441139                          'TGLExt.PonteDaMassa.retida_add_transmitida': 'ext_pdm405_0047',
441140                          'TGLExt.PonteDaMassa.TransicaoParaAMassa.theta_eq_pi_div_four': 'ext_pdm405_0030',
441141                          'TGLExt.PonteDaMassa.TransicaoParaAMassa.massa_derivada_eq_form': 'ext_pdm405_0014',
441142                          'TGLExt.PonteDaMassa.TransicaoParaAMassa.massa_derivada_eq_beta_mul': 'ext_pdm405_0013',
441143                          'TGLExt.PonteDaMassa.TransicaoParaAMassa.massa_derivada_eq_projecao': 'ext_pdm405_0015',
441144                          'TGLExt.PonteDaMassa.TransicaoParaAMassa.massa_derivada_eq_sqrt_two_mul_proporcional': 'ext_pdm405_0016',
441145                          'TGLExt.PonteDaMassa.TransicaoParaAMassa.massa_derivada_pos': 'ext_pdm405_0017',
441146                          'TGLExt.PonteDaMassa.TransicaoParaAMassa.massa_proporcional_ne_derivada': 'ext_pdm405_0018',
441147                          'TGLExt.PonteDaMassa.controle_nao_autoconjugado': 'ext_pdm405_0035',
441148                          'TGLExt.PonteDaMassa.peso_da_face_absoluta': 'ext_pdm405_0043',
441149                          'TGLExt.PonteDaMassa.angulo_derivado_do_absoluto': 'ext_pdm405_0034',
441150                          'TGLExt.PonteDaMassa.transicao_derivada_le_o_absoluto': 'ext_pdm405_0049',
441151                          'TGLExt.PonteDaMassa.massa_da_transicao_derivada': 'ext_pdm405_0041',
441152                          'TGLExt.PonteDaMassa.umPosto_pos': 'ext_pdm405_0051',
441153                          'TGLExt.PonteDaMassa.massa_no_um_posto': 'ext_pdm405_0042',
441154                          'TGLExt.PonteDaMassa.a_transicao_existe_para_todo_acoplamento': 'ext_pdm405_0033'},
441155             'support': {'TGLExt.ProjecaoTransversalDaMeiaNat.neutrinoMassForm': 'TGLExt/ProjecaoTransversalDaMeiaNat.lean',
441156                         'TGLExt.ProjecaoTransversalDaMeiaNat.forty_five_unique': 'TGLExt/ProjecaoTransversalDaMeiaNat.lean',
441157                         'TGLExt.ProjecaoTransversalDaMeiaNat.half_from_self_conjugate': 'TGLExt/ProjecaoTransversalDaMeiaNat.lean',
441158                         'TGLExt.Posto.sin_sq_thetaMiguel': 'TGLExt/Posto.lean',
441159                         'TGLExt.thetaMiguel': 'TGLExt/TheVerbalCoupling.lean',
441160                         'TGLExt.absolute_faces_half': 'TGLExt/ContinuousModularZero.lean'},
441161             'cited_outside': {},
441162             'auxiliaries_outside_the_composition': [],
441163             'context': {'path': 'TGLExt/PonteDaMassa.lean', 'needles': ['# A PONTE DA MASSA', 'a_transicao_existe_para_todo_acoplamento']},
441164             'named_hypotheses_in_the_statement': False,
441165             'expected_ladder': 47015,
441166             'n_flags': 51,
441167             'n_flags_total': 368,
441168             'verbatins': ['v405_cun_493172b80e96eb60', 'v405_cun_1f16a74c05d9d4cb', 'v405_cun_2c3da184ebefc7c4'],
441169             'baseline': {'version': 'v404', 'sha256': '3820476c83267f614fee8f8df13bedcc814998015ddf3b95c8252f5cf6043395'},
441170             'constants': {'u_posto_eV': 1.0,
441171                           'rel_tol': 1e-12,
441172                           'hbar_c_eV_m': 1.973269804e-07,
441173                           'G_si': 6.6743e-11,
441174                           'c_si': 299792458.0,
441175                           'hbar_si': 1.054571817e-34,
441176                           'eV_J': 1.602176634e-19,
441177                           'acorde_kimi_sha16': '5da93b9e5e65a4ed',
441178                           'half_nat_sha16': 'c23ce83106c69ff6',
441179                           'nota': "u = 1 eV e' o Um POSTO (decisao do operador, 31/10/2026), nunca derivado; alpha_runtime e' preenchido na geracao "
441180                                   "com o SEALED_CODATA_ALPHA da base (so' para conferir que alfa = beta/sqrt e; alfa e' MEDIDA, nunca derivada); G, "
441181                                   "c, hbar e eV->J sao CODATA 2018 / SI exatos, so' para escrever identidades e registrar numeros em SI (nenhum entra "
441182                                   'em veredito)',
441183                           'alpha_runtime': 0.0072973525693},
441184             'modulos_novos': ['TGLExt/PonteDaMassa.lean',
441185                               'TGLExt/MassaTensaoPura.lean',
441186                               'TGLExt/Identidade.lean',
441187                               'TGLExt/ObservadorTerminal.lean',
441188                               'TGLExt/LeiDoDiminuto.lean',
441189                               'TGLExt/TonicaDoHamiltoniano.lean',
441190                               'TGLExt/DiscoDeEuler.lean',
441191                               'TGLExt/PontoZeroDoPsion.lean'],
441192             'neutrino': {'angle_status_antigo_prefixo': 'sin(45deg) e POSTULADO [POSTULATE, ordem do operador 20/08/2026], NAO derivado.',
441193                          'angle_status_antigo_sha256': '3f6752c5be67e9cdf47c0500fbd8abb971046174a67a4a0b86d0e847684a32a0',
441194                          'frozen_hash_v404': '54721f5d3de0708d7fb5e6ae3987d3f66e47ec11b0528a8bec1a8dbe5788d2c4',
441195                          'm_nu_meV_v404': 8.507414099900329,
441196                          'verdict_v404': 'TGL_NEUTRINO_MASS_NOT_FALSIFIED_POWERED'}},
441197   'tensao': {'stone': {'path': 'TGLExt/MassaTensaoPura.lean',
441198                        'sha256': '9ec48bf6d608ae5a9d85c5c28caa21c972ba9847ec05703f733b582a17a9956b',
441199                        'module': 'TGLExt.MassaTensaoPura'},
441200              'nome_do_operador': 'Massa=tensão pura',
441201              'unconditional': {'theorem': 'TGLExt.MassaTensaoPura.massa_e_tensao_pura', 'flag': 'ext_mtp405_0039'},
441202              'key_theorem': {'theorem': 'TGLExt.MassaTensaoPura.principal_derivado', 'flag': 'ext_mtp405_0041'},
441203              'key_statement': 'principal_derivado: the principal of the derived loan is beta . (sqrt2/2) . u; massa_e_tensao_pura: the principal is '
441204                               'the RETAINED energy (beta . u) projected on the transverse (sqrt2/2), an algebraic identity under the reading '
441205                               "massaDerivada; the name is the operator's and the reading is [ONTO]",
441206              'theorems': {'TGLExt.MassaTensaoPura.massa_e_produto_do_acoplamento': 'ext_mtp405_0038',
441207                           'TGLExt.MassaTensaoPura.foton_sem_massa': 'ext_mtp405_0035',
441208                           'TGLExt.MassaTensaoPura.acoplamento_positivo_da_massa': 'ext_mtp405_0031',
441209                           'TGLExt.MassaTensaoPura.massa_e_o_residuo': 'ext_mtp405_0037',
441210                           'TGLExt.MassaTensaoPura.Emprestimo.uma_volta': 'ext_mtp405_0030',
441211                           'TGLExt.MassaTensaoPura.Emprestimo.parcela_nunca_quita': 'ext_mtp405_0023',
441212                           'TGLExt.MassaTensaoPura.Emprestimo.parcela_le_beta': 'ext_mtp405_0021',
441213                           "TGLExt.MassaTensaoPura.Emprestimo.parcela_le_beta'": 'ext_mtp405_0022',
441214                           'TGLExt.MassaTensaoPura.Emprestimo.principal_e_beta_vezes': 'ext_mtp405_0027',
441215                           'TGLExt.MassaTensaoPura.volta_paga_area': 'ext_mtp405_0043',
441216                           'TGLExt.MassaTensaoPura.area_por_volta_da_massa_inscrita': 'ext_mtp405_0032',
441217                           'TGLExt.MassaTensaoPura.emprestimo_derivado_uma_volta': 'ext_mtp405_0034',
441218                           'TGLExt.MassaTensaoPura.principal_derivado': 'ext_mtp405_0041',
441219                           'TGLExt.MassaTensaoPura.parcela_derivada_nunca_quita': 'ext_mtp405_0040',
441220                           'TGLExt.MassaTensaoPura.massa_e_tensao_pura': 'ext_mtp405_0039'},
441221              'support': {'TGLExt.PonteDaMassa.massa_da_transicao_derivada': 'TGLExt/PonteDaMassa.lean',
441222                          'ChatgptAudit.PolarPeriod016.one_turn_gives_faithful_period': 'TGLExt/O16/PolarMinimalPeriod_v2.lean',
441223                          'ChatgptAudit.PolarPeriod016.positive_faithful_period': 'TGLExt/O16/PolarMinimalPeriod_v2.lean',
441224                          'TGLExt.ThePsionAndTheViscosity.charged': 'TGLExt/ThePsionAndTheViscosity.lean',
441225                          'TGLExt.ThePsionAndTheViscosity.the_charge_never_completes': 'TGLExt/ThePsionAndTheViscosity.lean',
441226                          'ChatgptAudit.Boost044.boost_segment_quadratic_balance_iff': 'TGLExt/BoostHeatConstruction.lean'},
441227              'cited_outside': {'TGLExt.ThePsionAndTheViscosity.viscosity_is_the_constant_friction': 'TGLExt/ThePsionAndTheViscosity.lean',
441228                                'ChatgptAudit.PolarPeriod016.reciprocal_temperature': 'TGLExt/O16/PolarMinimalPeriod_v2.lean',
441229                                'ChatgptAudit.Coherent023.frameCovectorStress': 'TGLExt/CoherentEinsteinBridge.lean'},
441230              'auxiliaries_outside_the_composition': [],
441231              'context': {'path': 'TGLExt/MassaTensaoPura.lean', 'needles': ['# MASSA = TENSÃO PURA', 'massa_e_tensao_pura']},
441232              'named_hypotheses_in_the_statement': False,
441233              'expected_ladder': 47015,
441234              'n_flags': 43,
441235              'n_flags_total': 368,
441236              'verbatins': ['v405_cun_fdd78cac25c947a0', 'v405_cun_b31fa435fd03e4dc', 'v405_cun_1f16a74c05d9d4cb'],
441237              'baseline': {'version': 'v404', 'sha256': '3820476c83267f614fee8f8df13bedcc814998015ddf3b95c8252f5cf6043395'},
441238              'constants': {'u_posto_eV': 1.0,
441239                            'rel_tol': 1e-12,
441240                            'hbar_c_eV_m': 1.973269804e-07,
441241                            'G_si': 6.6743e-11,
441242                            'c_si': 299792458.0,
441243                            'hbar_si': 1.054571817e-34,
441244                            'eV_J': 1.602176634e-19,
441245                            'acorde_kimi_sha16': '5da93b9e5e65a4ed',
441246                            'half_nat_sha16': 'c23ce83106c69ff6',
441247                            'nota': "u = 1 eV e' o Um POSTO (decisao do operador, 31/10/2026), nunca derivado; alpha_runtime e' preenchido na geracao "
441248                                    "com o SEALED_CODATA_ALPHA da base (so' para conferir que alfa = beta/sqrt e; alfa e' MEDIDA, nunca derivada); G, "
441249                                    "c, hbar e eV->J sao CODATA 2018 / SI exatos, so' para escrever identidades e registrar numeros em SI (nenhum "
441250                                    'entra em veredito)',
441251                            'alpha_runtime': 0.0072973525693},
441252              'modulos_novos': ['TGLExt/PonteDaMassa.lean',
441253                                'TGLExt/MassaTensaoPura.lean',
441254                                'TGLExt/Identidade.lean',
441255                                'TGLExt/ObservadorTerminal.lean',
441256                                'TGLExt/LeiDoDiminuto.lean',
441257                                'TGLExt/TonicaDoHamiltoniano.lean',
441258                                'TGLExt/DiscoDeEuler.lean',
441259                                'TGLExt/PontoZeroDoPsion.lean'],
441260              'neutrino': {'angle_status_antigo_prefixo': 'sin(45deg) e POSTULADO [POSTULATE, ordem do operador 20/08/2026], NAO derivado.',
441261                           'angle_status_antigo_sha256': '3f6752c5be67e9cdf47c0500fbd8abb971046174a67a4a0b86d0e847684a32a0',
441262                           'frozen_hash_v404': '54721f5d3de0708d7fb5e6ae3987d3f66e47ec11b0528a8bec1a8dbe5788d2c4',
441263                           'm_nu_meV_v404': 8.507414099900329,
441264                           'verdict_v404': 'TGL_NEUTRINO_MASS_NOT_FALSIFIED_POWERED'}},
441265   'identidade': {'stone': {'path': 'TGLExt/Identidade.lean',
441266                            'sha256': '94f51e0f80d911ab4375c529be0b906acb40394a4a621f5167f5ef74dbe441f5',
441267                            'module': 'TGLExt.Identidade'},
441268                  'nome_do_operador': 'Identidade',
441269                  'unconditional': {'theorem': 'TGLExt.Identidade.a_identidade_fecha', 'flag': 'ext_idt405_0020'},
441270                  'key_theorem': {'theorem': 'TGLExt.Identidade.a_lei_inteira', 'flag': 'ext_idt405_0021'},
441271                  'key_statement': 'a fact about projections in the normalized trace state (rho = 1/n): a_lei_inteira: tr(1)/n = tr(P)/n <=> (P = '
441272                                   '(tr(P)/n).1 and P != 0); a_identidade_fecha: the law (<=> P = 1), the key, and the two negative controls (the void '
441273                                   "and the face) together; that this fact IS the identity is the operator's reading [ONTO], typed as a model",
441274                  'theorems': {'TGLExt.Identidade.gibbs_absolute': 'ext_idt405_0029',
441275                               'TGLExt.Identidade.euSou_eq_one': 'ext_idt405_0023',
441276                               'TGLExt.Identidade.o_um_se_reparte': 'ext_idt405_0035',
441277                               'TGLExt.Identidade.eu_sou_o_que_sou_iff_nada_resta': 'ext_idt405_0025',
441278                               'TGLExt.Identidade.resto_posSemidef': 'ext_idt405_0038',
441279                               'TGLExt.Identidade.nada_resta_iff_fiel': 'ext_idt405_0030',
441280                               'TGLExt.Identidade.eu_sou_o_que_sou_iff_fiel': 'ext_idt405_0024',
441281                               'TGLExt.Identidade.one_ne_zero_matrix': 'ext_idt405_0037',
441282                               'TGLExt.Identidade.forma_igual_conteudo_iff': 'ext_idt405_0028',
441283                               'TGLExt.Identidade.a_lei_inteira': 'ext_idt405_0021',
441284                               'TGLExt.Identidade.o_vazio_nao_e': 'ext_idt405_0036',
441285                               'TGLExt.Identidade.a_face_nao_e_a_identidade': 'ext_idt405_0019',
441286                               'TGLExt.Identidade.o_nome_e_coisa_julgada': 'ext_idt405_0033',
441287                               'TGLExt.Identidade.o_posto_e_unico': 'ext_idt405_0034',
441288                               'TGLExt.Identidade.a_identidade_fecha': 'ext_idt405_0020'},
441289                  'support': {'TGLExt.absoluteRho': 'TGLExt/AbsoluteOne.lean',
441290                              'TGLExt.absoluteRho_trace': 'TGLExt/AbsoluteOne.lean',
441291                              'TGLExt.absolute_faces_half': 'TGLExt/ContinuousModularZero.lean',
441292                              'TGLExt.gibbs': 'TGLExt/FiniteTomita.lean',
441293                              'TGLExt.Jconj': 'TGLExt/LeftRight.lean',
441294                              'TGLExt.ResJudicata': 'TGLExt/TheJudgedThing.lean'},
441295                  'cited_outside': {'TGLExt.observing_adds_nothing': 'TGLExt/TheObserverReadsTheAngle.lean'},
441296                  'auxiliaries_outside_the_composition': [],
441297                  'context': {'path': 'TGLExt/Identidade.lean', 'needles': ['# IDENTIDADE', 'a_lei_inteira']},
441298                  'named_hypotheses_in_the_statement': True,
441299                  'expected_ladder': 47015,
441300                  'n_flags': 39,
441301                  'n_flags_total': 368,
441302                  'verbatins': ['v405_cun_f1f8b4011ce96be5', 'v405_cun_f0fdd2c1f770e34a', 'v405_cun_f0ec2867391c644f', 'v405_cun_2c3da184ebefc7c4'],
441303                  'baseline': {'version': 'v404', 'sha256': '3820476c83267f614fee8f8df13bedcc814998015ddf3b95c8252f5cf6043395'},
441304                  'constants': {'u_posto_eV': 1.0,
441305                                'rel_tol': 1e-12,
441306                                'hbar_c_eV_m': 1.973269804e-07,
441307                                'G_si': 6.6743e-11,
441308                                'c_si': 299792458.0,
441309                                'hbar_si': 1.054571817e-34,
441310                                'eV_J': 1.602176634e-19,
441311                                'acorde_kimi_sha16': '5da93b9e5e65a4ed',
441312                                'half_nat_sha16': 'c23ce83106c69ff6',
441313                                'nota': "u = 1 eV e' o Um POSTO (decisao do operador, 31/10/2026), nunca derivado; alpha_runtime e' preenchido na "
441314                                        "geracao com o SEALED_CODATA_ALPHA da base (so' para conferir que alfa = beta/sqrt e; alfa e' MEDIDA, nunca "
441315                                        "derivada); G, c, hbar e eV->J sao CODATA 2018 / SI exatos, so' para escrever identidades e registrar numeros "
441316                                        'em SI (nenhum entra em veredito)',
441317                                'alpha_runtime': 0.0072973525693},
441318                  'modulos_novos': ['TGLExt/PonteDaMassa.lean',
441319                                    'TGLExt/MassaTensaoPura.lean',
441320                                    'TGLExt/Identidade.lean',
441321                                    'TGLExt/ObservadorTerminal.lean',
441322                                    'TGLExt/LeiDoDiminuto.lean',
441323                                    'TGLExt/TonicaDoHamiltoniano.lean',
441324                                    'TGLExt/DiscoDeEuler.lean',
441325                                    'TGLExt/PontoZeroDoPsion.lean'],
441326                  'neutrino': {'angle_status_antigo_prefixo': 'sin(45deg) e POSTULADO [POSTULATE, ordem do operador 20/08/2026], NAO derivado.',
441327                               'angle_status_antigo_sha256': '3f6752c5be67e9cdf47c0500fbd8abb971046174a67a4a0b86d0e847684a32a0',
441328                               'frozen_hash_v404': '54721f5d3de0708d7fb5e6ae3987d3f66e47ec11b0528a8bec1a8dbe5788d2c4',
441329                               'm_nu_meV_v404': 8.507414099900329,
441330                               'verdict_v404': 'TGL_NEUTRINO_MASS_NOT_FALSIFIED_POWERED'}},
441331   'observador': {'stone': {'path': 'TGLExt/ObservadorTerminal.lean',
441332                            'sha256': '162eeeb8c16cea81f6f0537e46a995f48551656dbc7c1874a98afa0087dc52fb',
441333                            'module': 'TGLExt.ObservadorTerminal'},
441334                  'nome_do_operador': 'observador=terminal',
441335                  'unconditional': {'theorem': 'TGLExt.ObservadorTerminal.the_observers_posto_is_the_terminal', 'flag': 'ext_obt405_0050'},
441336                  'key_theorem': {'theorem': 'TGLExt.ObservadorTerminal.the_fusion_is_not_pressupposed', 'flag': 'ext_obt405_0047'},
441337                  'key_statement': 'the_fusion_is_not_pressupposed: with the pair (structure | abyss) in the state space the total collapse reads 1 on '
441338                                   'the structure and 0 on the abyss, hence it distinguishes, hence it is a posto; '
441339                                   'the_observers_posto_is_the_terminal: the terminal is unique, the only fixed point of the reading, res judicata, a '
441340                                   'posto that paid loss, two fixed points; the terminal reads 1 and the abyss reads 0 on the binary reading '
441341                                   '(the_fixed_points_read_one_and_zero); beside it, the omega pole of the pair reads 1 on the identity (a homonym: no '
441342                                   "term links the two; the link is the operator's [ONTO] reading)",
441343                  'theorems': {'TGLExt.ObservadorTerminal.terminal_iff': 'ext_obt405_0040',
441344                               'TGLExt.ObservadorTerminal.initial_iff': 'ext_obt405_0028',
441345                               'TGLExt.ObservadorTerminal.the_terminal_is_unique': 'ext_obt405_0055',
441346                               'TGLExt.ObservadorTerminal.leitor_observes': 'ext_obt405_0035',
441347                               'TGLExt.ObservadorTerminal.leitor_fixed_iff': 'ext_obt405_0034',
441348                               'TGLExt.ObservadorTerminal.every_level_reaches_the_terminal': 'ext_obt405_0027',
441349                               'TGLExt.ObservadorTerminal.distancia_reaches': 'ext_obt405_0025',
441350                               'TGLExt.ObservadorTerminal.each_reading_consumes_resistance': 'ext_obt405_0026',
441351                               'TGLExt.ObservadorTerminal.the_collapse_is_the_terminal_point_of_resistance': 'ext_obt405_0042',
441352                               'TGLExt.ObservadorTerminal.the_position_is_legible': 'ext_obt405_0052',
441353                               'TGLExt.ObservadorTerminal.the_completed_reading_is_res_judicata': 'ext_obt405_0043',
441354                               'TGLExt.ObservadorTerminal.rereading_at_the_terminal_adds_nothing': 'ext_obt405_0039',
441355                               'TGLExt.ObservadorTerminal.the_collapse_fuses_the_structure_into_one_posto': 'ext_obt405_0041',
441356                               'TGLExt.ObservadorTerminal.the_fusion_is_a_posto': 'ext_obt405_0046',
441357                               'TGLExt.ObservadorTerminal.the_fusion_paid_loss': 'ext_obt405_0048',
441358                               'TGLExt.ObservadorTerminal.the_fusion_was_measured_before_being_posited': 'ext_obt405_0049',
441359                               'TGLExt.ObservadorTerminal.the_fusion_anchors_the_reading': 'ext_obt405_0045',
441360                               'TGLExt.ObservadorTerminal.the_fusion_is_not_pressupposed': 'ext_obt405_0047',
441361                               'TGLExt.ObservadorTerminal.the_structure_reads_one': 'ext_obt405_0054',
441362                               'TGLExt.ObservadorTerminal.the_reading_survives_the_collapse': 'ext_obt405_0053',
441363                               'TGLExt.ObservadorTerminal.the_two_fixed_points_of_the_collapse': 'ext_obt405_0056',
441364                               'TGLExt.ObservadorTerminal.the_fixed_points_read_one_and_zero': 'ext_obt405_0044',
441365                               'TGLExt.ObservadorTerminal.without_the_abyss_the_fusion_reads_as_pressupposed': 'ext_obt405_0058',
441366                               'TGLExt.ObservadorTerminal.without_the_abyss_no_posto_reads_so': 'ext_obt405_0057',
441367                               'TGLExt.ObservadorTerminal.the_omega_pole_reads_one': 'ext_obt405_0051',
441368                               'TGLExt.ObservadorTerminal.the_observers_posto_is_the_terminal': 'ext_obt405_0050'},
441369                  'support': {'TGLExt.gravity_is_observed_by_nothing': 'TGLExt/TheCascadeOfObservers.lean',
441370                              'TGLExt.light_observes_nothing': 'TGLExt/TheCascadeOfObservers.lean',
441371                              'TGLExt.res_judicata_is_terminal': 'TGLExt/TheJudgedThing.lean',
441372                              'TGLExt.UmPostoRelacao.posto_paid_loss': 'TGLExt/UmPostoRelacao.lean',
441373                              'TGLExt.UmPostoRelacao.no_posto_reading_is_pressupposed': 'TGLExt/UmPostoRelacao.lean',
441374                              'TGLExt.UmPostoRelacao.pressupposed_is_never_posto': 'TGLExt/UmPostoRelacao.lean',
441375                              'TGLExt.omega_of_one': 'TGLExt/TheAlphaAndTheOmega.lean'},
441376                  'cited_outside': {'TGLExt.TheAxiomAndTheFalseWitness.the_reading_has_two_fixed_points': 'TGLExt/TheAxiomAndTheFalseWitness.lean',
441377                                    'TGLExt.Fundacao.abismo': 'TGLExt/Fundacao.lean'},
441378                  'auxiliaries_outside_the_composition': [],
441379                  'context': {'path': 'TGLExt/ObservadorTerminal.lean', 'needles': ['# OBSERVADOR = TERMINAL', 'the_observers_posto_is_the_terminal']},
441380                  'named_hypotheses_in_the_statement': False,
441381                  'expected_ladder': 47015,
441382                  'n_flags': 58,
441383                  'n_flags_total': 368,
441384                  'verbatins': ['v405_cun_e4e105fe14615f39', 'v405_cun_08e98d212f11b554', 'v405_cun_a22a54dfc97d9611'],
441385                  'baseline': {'version': 'v404', 'sha256': '3820476c83267f614fee8f8df13bedcc814998015ddf3b95c8252f5cf6043395'},
441386                  'constants': {'u_posto_eV': 1.0,
441387                                'rel_tol': 1e-12,
441388                                'hbar_c_eV_m': 1.973269804e-07,
441389                                'G_si': 6.6743e-11,
441390                                'c_si': 299792458.0,
441391                                'hbar_si': 1.054571817e-34,
441392                                'eV_J': 1.602176634e-19,
441393                                'acorde_kimi_sha16': '5da93b9e5e65a4ed',
441394                                'half_nat_sha16': 'c23ce83106c69ff6',
441395                                'nota': "u = 1 eV e' o Um POSTO (decisao do operador, 31/10/2026), nunca derivado; alpha_runtime e' preenchido na "
441396                                        "geracao com o SEALED_CODATA_ALPHA da base (so' para conferir que alfa = beta/sqrt e; alfa e' MEDIDA, nunca "
441397                                        "derivada); G, c, hbar e eV->J sao CODATA 2018 / SI exatos, so' para escrever identidades e registrar numeros "
441398                                        'em SI (nenhum entra em veredito)',
441399                                'alpha_runtime': 0.0072973525693},
441400                  'modulos_novos': ['TGLExt/PonteDaMassa.lean',
441401                                    'TGLExt/MassaTensaoPura.lean',
441402                                    'TGLExt/Identidade.lean',
441403                                    'TGLExt/ObservadorTerminal.lean',
441404                                    'TGLExt/LeiDoDiminuto.lean',
441405                                    'TGLExt/TonicaDoHamiltoniano.lean',
441406                                    'TGLExt/DiscoDeEuler.lean',
441407                                    'TGLExt/PontoZeroDoPsion.lean'],
441408                  'neutrino': {'angle_status_antigo_prefixo': 'sin(45deg) e POSTULADO [POSTULATE, ordem do operador 20/08/2026], NAO derivado.',
441409                               'angle_status_antigo_sha256': '3f6752c5be67e9cdf47c0500fbd8abb971046174a67a4a0b86d0e847684a32a0',
441410                               'frozen_hash_v404': '54721f5d3de0708d7fb5e6ae3987d3f66e47ec11b0528a8bec1a8dbe5788d2c4',
441411                               'm_nu_meV_v404': 8.507414099900329,
441412                               'verdict_v404': 'TGL_NEUTRINO_MASS_NOT_FALSIFIED_POWERED'}},
441413   'diminuto': {'stone': {'path': 'TGLExt/LeiDoDiminuto.lean',
441414                          'sha256': '3df80334792c043e3f253c3adc0bc7920bb5ac46851b2bc8a6e360520b35820e',
441415                          'module': 'TGLExt.LeiDoDiminuto'},
441416                'nome_do_operador': 'Lei do diminuto',
441417                'unconditional': {'theorem': 'TGLExt.LeiDoDiminuto.the_diminished_law_closes', 'flag': 'ext_ldd405_0081'},
441418                'key_theorem': {'theorem': 'TGLExt.LeiDoDiminuto.modular_nao_e_transposicao', 'flag': 'ext_ldd405_0070'},
441419                'key_statement': 'the diminished is a modulation, not a transposition. modular_nao_e_transposicao: with a nonzero tonic and another '
441420                                 'nonzero note, no factor takes the chord to the modulated chord; the_diminished_law_closes: only the tonic goes down '
441421                                 'the half tone, the other notes are sustained, the ratios among them do not change, each interval to the tonic opens '
441422                                 'a half tone, the resolution returns the chord, E0 is pinned to the principal note, the transposition is the freedom '
441423                                 'left and the ratios do not fix the absolute, the octave is not descended in half tones; Lei.the_mass_formula: m = U '
441424                                 '. alpha . e^(1/2) . (sqrt2/2); leiDerivada_no_um_posto: at u = 1, E0 = 1 and m = beta . sqrt2/2, with the tonic '
441425                                 'defined as (beta/alpha) . u (beta/alpha = sqrt e is the definition of TGLCoupling.alpha) and E0 = u an algebraic '
441426                                 'identity that does not fix u',
441427                'theorems': {'TGLExt.LeiDoDiminuto.meioTom_pos': 'ext_ldd405_0065',
441428                             'TGLExt.LeiDoDiminuto.meioTom_lt_one': 'ext_ldd405_0063',
441429                             'TGLExt.LeiDoDiminuto.meioTom_mul_sqrt_e': 'ext_ldd405_0064',
441430                             'TGLExt.LeiDoDiminuto.beta_eq_alpha_mul_sqrt_e': 'ext_ldd405_0052',
441431                             'TGLExt.LeiDoDiminuto.Lei.E0_eq': 'ext_ldd405_0023',
441432                             'TGLExt.LeiDoDiminuto.Lei.E0_determined_by_the_tonic': 'ext_ldd405_0021',
441433                             'TGLExt.LeiDoDiminuto.Lei.massa_le_alpha': 'ext_ldd405_0032',
441434                             'TGLExt.LeiDoDiminuto.Lei.tonic_sqrt_e_gives_one': 'ext_ldd405_0049',
441435                             'TGLExt.LeiDoDiminuto.Lei.one_needs_tonic_sqrt_e': 'ext_ldd405_0041',
441436                             'TGLExt.LeiDoDiminuto.Lei.the_mass_formula': 'ext_ldd405_0044',
441437                             'TGLExt.LeiDoDiminuto.Lei.the_mass_formula_at_the_posted_one': 'ext_ldd405_0045',
441438                             'TGLExt.LeiDoDiminuto.octave_is_not_a_whole_number_of_half_tones': 'ext_ldd405_0076',
441439                             'TGLExt.LeiDoDiminuto.octave_between_one_and_two_half_tones': 'ext_ldd405_0075',
441440                             'TGLExt.LeiDoDiminuto.the_law_closes': 'ext_ldd405_0082',
441441                             'TGLExt.LeiDoDiminuto.tonica_eq': 'ext_ldd405_0085',
441442                             'TGLExt.LeiDoDiminuto.tonica_pos': 'ext_ldd405_0086',
441443                             'TGLExt.LeiDoDiminuto.leiDerivada_E0': 'ext_ldd405_0054',
441444                             'TGLExt.LeiDoDiminuto.leiDerivada_massa': 'ext_ldd405_0055',
441445                             'TGLExt.LeiDoDiminuto.leiDerivada_no_um_posto': 'ext_ldd405_0056',
441446                             'TGLExt.LeiDoDiminuto.transpor_preserva_toda_razao': 'ext_ldd405_0088',
441447                             'TGLExt.LeiDoDiminuto.mesmas_razoes_iff_transposicao': 'ext_ldd405_0066',
441448                             'TGLExt.LeiDoDiminuto.lerE0_transpor': 'ext_ldd405_0059',
441449                             'TGLExt.LeiDoDiminuto.E0_relativo_pinado': 'ext_ldd405_0019',
441450                             'TGLExt.LeiDoDiminuto.as_razoes_nao_fixam_o_absoluto': 'ext_ldd405_0051',
441451                             'TGLExt.LeiDoDiminuto.Lei.E0_e_a_leitura': 'ext_ldd405_0022',
441452                             'TGLExt.LeiDoDiminuto.meioTom_e_o_pedagio_local': 'ext_ldd405_0062',
441453                             'TGLExt.LeiDoDiminuto.meioTom_e_a_face': 'ext_ldd405_0061',
441454                             'TGLExt.LeiDoDiminuto.tonica_e_o_volume_da_face': 'ext_ldd405_0084',
441455                             'TGLExt.LeiDoDiminuto.o_tom_e_as_duas_faces': 'ext_ldd405_0074',
441456                             'TGLExt.LeiDoDiminuto.modular_tonica': 'ext_ldd405_0072',
441457                             'TGLExt.LeiDoDiminuto.modular_sustenta': 'ext_ldd405_0071',
441458                             'TGLExt.LeiDoDiminuto.modular_mantem_a_escala': 'ext_ldd405_0069',
441459                             'TGLExt.LeiDoDiminuto.lerE0_e_a_tonica_modulada': 'ext_ldd405_0058',
441460                             'TGLExt.LeiDoDiminuto.modular_comuta_com_transpor': 'ext_ldd405_0068',
441461                             'TGLExt.LeiDoDiminuto.modular_nao_e_transposicao': 'ext_ldd405_0070',
441462                             'TGLExt.LeiDoDiminuto.razao_abre_meio_tom': 'ext_ldd405_0078',
441463                             'TGLExt.LeiDoDiminuto.um_tom_vira_terca_menor': 'ext_ldd405_0089',
441464                             'TGLExt.LeiDoDiminuto.resolver_modular': 'ext_ldd405_0080',
441465                             'TGLExt.LeiDoDiminuto.the_diminished_law_closes': 'ext_ldd405_0081'},
441466                'support': {'TGLExt.TGLCoupling.alpha': 'TGLExt/TheSameBetaReadsThreeFaces.lean',
441467                            'TGLExt.TGLCoupling.beta_eq_alpha_exp': 'TGLExt/TheSameBetaReadsThreeFaces.lean',
441468                            'TGLExt.PonteDaMassa.massa_da_transicao_derivada': 'TGLExt/PonteDaMassa.lean',
441469                            'TGLExt.PonteDaMassa.TransicaoParaAMassa.massa_derivada_eq_beta_mul': 'TGLExt/PonteDaMassa.lean',
441470                            'TGLExt.PonteDaMassa.half_sq': 'TGLExt/PonteDaMassa.lean',
441471                            'TGLExt.PonteDaMassa.peso_da_face_absoluta': 'TGLExt/PonteDaMassa.lean',
441472                            'TGLExt.absolute_faces_half': 'TGLExt/ContinuousModularZero.lean',
441473                            'ChatgptAudit.Collapse057.CollapseCostLaw.local_half': 'TGLExt/CollapseCostAndAttestation.lean'},
441474                'cited_outside': {'TGLExt.no_positive_scale_invariant': 'TGLExt/TheScaleHasNoFixedPoint.lean',
441475                                  'TGLExt.Sonico.the_pin_is_not_the_half_nat': 'TGLExt/Sonico.lean',
441476                                  'TGLExt.ThePsionAndTheViscosity.the_charge_never_completes': 'TGLExt/ThePsionAndTheViscosity.lean'},
441477                'auxiliaries_outside_the_composition': [],
441478                'context': {'path': 'TGLExt/LeiDoDiminuto.lean', 'needles': ['# A LEI DO DIMINUTO', 'the_diminished_law_closes']},
441479                'named_hypotheses_in_the_statement': True,
441480                'expected_ladder': 47015,
441481                'n_flags': 89,
441482                'n_flags_total': 368,
441483                'verbatins': ['v405_cun_8300a509ca9549e3',
441484                              'v405_cun_270fd74d5d79bf4d',
441485                              'v405_cun_79c7999956e6d8e0',
441486                              'v405_cun_9445171a763afcfc',
441487                              'v405_cun_7e2454bc48ec47de',
441488                              'v405_cun_7c2caaa87b0cdb01',
441489                              'v405_cun_1f16a74c05d9d4cb'],
441490                'baseline': {'version': 'v404', 'sha256': '3820476c83267f614fee8f8df13bedcc814998015ddf3b95c8252f5cf6043395'},
441491                'constants': {'u_posto_eV': 1.0,
441492                              'rel_tol': 1e-12,
441493                              'hbar_c_eV_m': 1.973269804e-07,
441494                              'G_si': 6.6743e-11,
441495                              'c_si': 299792458.0,
441496                              'hbar_si': 1.054571817e-34,
441497                              'eV_J': 1.602176634e-19,
441498                              'acorde_kimi_sha16': '5da93b9e5e65a4ed',
441499                              'half_nat_sha16': 'c23ce83106c69ff6',
441500                              'nota': "u = 1 eV e' o Um POSTO (decisao do operador, 31/10/2026), nunca derivado; alpha_runtime e' preenchido na "
441501                                      "geracao com o SEALED_CODATA_ALPHA da base (so' para conferir que alfa = beta/sqrt e; alfa e' MEDIDA, nunca "
441502                                      "derivada); G, c, hbar e eV->J sao CODATA 2018 / SI exatos, so' para escrever identidades e registrar numeros em "
441503                                      'SI (nenhum entra em veredito)',
441504                              'alpha_runtime': 0.0072973525693},
441505                'modulos_novos': ['TGLExt/PonteDaMassa.lean',
441506                                  'TGLExt/MassaTensaoPura.lean',
441507                                  'TGLExt/Identidade.lean',
441508                                  'TGLExt/ObservadorTerminal.lean',
441509                                  'TGLExt/LeiDoDiminuto.lean',
441510                                  'TGLExt/TonicaDoHamiltoniano.lean',
441511                                  'TGLExt/DiscoDeEuler.lean',
441512                                  'TGLExt/PontoZeroDoPsion.lean'],
441513                'neutrino': {'angle_status_antigo_prefixo': 'sin(45deg) e POSTULADO [POSTULATE, ordem do operador 20/08/2026], NAO derivado.',
441514                             'angle_status_antigo_sha256': '3f6752c5be67e9cdf47c0500fbd8abb971046174a67a4a0b86d0e847684a32a0',
441515                             'frozen_hash_v404': '54721f5d3de0708d7fb5e6ae3987d3f66e47ec11b0528a8bec1a8dbe5788d2c4',
441516                             'm_nu_meV_v404': 8.507414099900329,
441517                             'verdict_v404': 'TGL_NEUTRINO_MASS_NOT_FALSIFIED_POWERED'}},
441518   'tonica': {'stone': {'path': 'TGLExt/TonicaDoHamiltoniano.lean',
441519                        'sha256': '9618a2b0e0cce323fc7a4af2d97a266c2b7061a5fb1172d5c1d327227685abfa',
441520                        'module': 'TGLExt.TonicaDoHamiltoniano'},
441521              'nome_do_operador': 'Tônica do Hamiltoniano',
441522              'unconditional': {'theorem': 'TGLExt.TonicaDoHamiltoniano.the_tonic_at_the_posted_one', 'flag': 'ext_tdh405_0015'},
441523              'key_theorem': {'theorem': 'TGLExt.TonicaDoHamiltoniano.no_function_of_the_inscription_fixes_E0', 'flag': 'ext_tdh405_0007'},
441524              'key_statement': 'no_function_of_the_inscription_fixes_E0: no f(c, theta) returns E0 (the same inscription carries E0 = 1 and E0 = 2); '
441525                               'the no-go stands and localizes at the posted One: the_tonic_lands_on_the_posted_unit (an algebraic identity) and '
441526                               'the_tonic_at_the_posted_one: at u = 1, E0 = 1 and m = beta . sqrt2/2 (the FORM, under the reading massaDerivada); '
441527                               'the_ratio_survives_the_rescaling: the rescaling changes E0 and the mass by the same factor and m/E0 does not change',
441528              'theorems': {'TGLExt.TonicaDoHamiltoniano.reescala_c': 'ext_tdh405_0010',
441529                           'TGLExt.TonicaDoHamiltoniano.reescala_theta': 'ext_tdh405_0011',
441530                           'TGLExt.TonicaDoHamiltoniano.reescala_E0': 'ext_tdh405_0009',
441531                           'TGLExt.TonicaDoHamiltoniano.massa_derivada_reescala': 'ext_tdh405_0004',
441532                           'TGLExt.TonicaDoHamiltoniano.neutrinoMassForm_reescala': 'ext_tdh405_0006',
441533                           'TGLExt.TonicaDoHamiltoniano.the_ratio_survives_the_rescaling': 'ext_tdh405_0013',
441534                           'TGLExt.TonicaDoHamiltoniano.the_scale_is_free': 'ext_tdh405_0014',
441535                           'TGLExt.TonicaDoHamiltoniano.no_function_of_the_inscription_fixes_E0': 'ext_tdh405_0007',
441536                           'TGLExt.TonicaDoHamiltoniano.gammaB_is_the_canonical_law_at_the_systems_frequency': 'ext_tdh405_0003',
441537                           'TGLExt.TonicaDoHamiltoniano.monopole_time_is_the_horizon_light_time': 'ext_tdh405_0005',
441538                           'TGLExt.TonicaDoHamiltoniano.charge_is_half_the_schwarzschild_radius': 'ext_tdh405_0001',
441539                           'TGLExt.TonicaDoHamiltoniano.self_consistent_readout_fixes_the_frequency': 'ext_tdh405_0012',
441540                           'TGLExt.TonicaDoHamiltoniano.the_tonic_lands_on_the_posted_unit': 'ext_tdh405_0016',
441541                           'TGLExt.TonicaDoHamiltoniano.the_tonic_at_the_posted_one': 'ext_tdh405_0015'},
441542              'support': {'TGLExt.LeiDoDiminuto.leiDerivada_E0': 'TGLExt/LeiDoDiminuto.lean',
441543                          'TGLExt.LeiDoDiminuto.leiDerivada_no_um_posto': 'TGLExt/LeiDoDiminuto.lean',
441544                          'TGLExt.ProjecaoTransversalDaMeiaNat.neutrinoMassForm': 'TGLExt/ProjecaoTransversalDaMeiaNat.lean',
441545                          'TGLExt.PonteDaMassa.TransicaoParaAMassa.massa_derivada_eq_beta_mul': 'TGLExt/PonteDaMassa.lean'},
441546              'cited_outside': {'TGLExt.Verdade.alpha_is_measured_from_within': 'TGLExt/Verdade.lean'},
441547              'auxiliaries_outside_the_composition': [],
441548              'context': {'path': 'TGLExt/TonicaDoHamiltoniano.lean', 'needles': ['# A TÔNICA DO HAMILTONIANO', 'the_tonic_lands_on_the_posted_unit']},
441549              'named_hypotheses_in_the_statement': False,
441550              'expected_ladder': 47015,
441551              'n_flags': 16,
441552              'n_flags_total': 368,
441553              'verbatins': ['v405_cun_79c7999956e6d8e0', 'v405_cun_3aafdd3f9e7ea518', 'v405_cun_f0fdd2c1f770e34a', 'v405_cun_1f16a74c05d9d4cb'],
441554              'baseline': {'version': 'v404', 'sha256': '3820476c83267f614fee8f8df13bedcc814998015ddf3b95c8252f5cf6043395'},
441555              'constants': {'u_posto_eV': 1.0,
441556                            'rel_tol': 1e-12,
441557                            'hbar_c_eV_m': 1.973269804e-07,
441558                            'G_si': 6.6743e-11,
441559                            'c_si': 299792458.0,
441560                            'hbar_si': 1.054571817e-34,
441561                            'eV_J': 1.602176634e-19,
441562                            'acorde_kimi_sha16': '5da93b9e5e65a4ed',
441563                            'half_nat_sha16': 'c23ce83106c69ff6',
441564                            'nota': "u = 1 eV e' o Um POSTO (decisao do operador, 31/10/2026), nunca derivado; alpha_runtime e' preenchido na geracao "
441565                                    "com o SEALED_CODATA_ALPHA da base (so' para conferir que alfa = beta/sqrt e; alfa e' MEDIDA, nunca derivada); G, "
441566                                    "c, hbar e eV->J sao CODATA 2018 / SI exatos, so' para escrever identidades e registrar numeros em SI (nenhum "
441567                                    'entra em veredito)',
441568                            'alpha_runtime': 0.0072973525693},
441569              'modulos_novos': ['TGLExt/PonteDaMassa.lean',
441570                                'TGLExt/MassaTensaoPura.lean',
441571                                'TGLExt/Identidade.lean',
441572                                'TGLExt/ObservadorTerminal.lean',
441573                                'TGLExt/LeiDoDiminuto.lean',
441574                                'TGLExt/TonicaDoHamiltoniano.lean',
441575                                'TGLExt/DiscoDeEuler.lean',
441576                                'TGLExt/PontoZeroDoPsion.lean'],
441577              'neutrino': {'angle_status_antigo_prefixo': 'sin(45deg) e POSTULADO [POSTULATE, ordem do operador 20/08/2026], NAO derivado.',
441578                           'angle_status_antigo_sha256': '3f6752c5be67e9cdf47c0500fbd8abb971046174a67a4a0b86d0e847684a32a0',
441579                           'frozen_hash_v404': '54721f5d3de0708d7fb5e6ae3987d3f66e47ec11b0528a8bec1a8dbe5788d2c4',
441580                           'm_nu_meV_v404': 8.507414099900329,
441581                           'verdict_v404': 'TGL_NEUTRINO_MASS_NOT_FALSIFIED_POWERED'}},
441582   'disco': {'stone': {'path': 'TGLExt/DiscoDeEuler.lean',
441583                       'sha256': '5634eef0833dded793c2fd649a6b57ceda1fefbc7e7e9edd689ef527d1a18459',
441584                       'module': 'TGLExt.DiscoDeEuler'},
441585             'nome_do_operador': 'Disco de Euler',
441586             'unconditional': {'theorem': 'TGLExt.DiscoDeEuler.Disco.stops_in_finite_time', 'flag': 'ext_dde405_0033'},
441587             'key_theorem': {'theorem': 'TGLExt.DiscoDeEuler.Disco.frequency_squared_unbounded_at_the_stop', 'flag': 'ext_dde405_0019'},
441588             'key_statement': 'Disco.frequency_squared_unbounded_at_the_stop: before the stop Omega^2 = K/E has no bound, for the defined linear '
441589                              'energy [REAL]; the operator reads this as the inscription of zero at infinity [ONTO]; Disco.stops_in_finite_time: the '
441590                              'defined energy reaches zero at t0 = E0/c; Disco.the_flow_is_the_canonical_law: before t0, dE/dt = -Gamma.E, so the '
441591                              'defined E solves the flow; reading the dephasing rate as an energy-loss rate is an [INPUT/ONTO] input',
441592             'theorems': {'TGLExt.DiscoDeEuler.Disco.c_pos': 'ext_dde405_0014',
441593                          'TGLExt.DiscoDeEuler.Disco.E_linear': 'ext_dde405_0005',
441594                          'TGLExt.DiscoDeEuler.Disco.stops_in_finite_time': 'ext_dde405_0033',
441595                          'TGLExt.DiscoDeEuler.Disco.t0_pos': 'ext_dde405_0035',
441596                          'TGLExt.DiscoDeEuler.Disco.E_pos_before': 'ext_dde405_0006',
441597                          'TGLExt.DiscoDeEuler.Disco.the_loss_is_the_canonical_law': 'ext_dde405_0039',
441598                          'TGLExt.DiscoDeEuler.Disco.the_flow_is_the_canonical_law': 'ext_dde405_0038',
441599                          'TGLExt.DiscoDeEuler.Disco.invariant': 'ext_dde405_0021',
441600                          'TGLExt.DiscoDeEuler.Disco.frequency_squared_unbounded_at_the_stop': 'ext_dde405_0019',
441601                          'TGLExt.DiscoDeEuler.Disco.with_constant_rate_the_fall_never_lands': 'ext_dde405_0042',
441602                          'TGLExt.DiscoDeEuler.Disco.the_residual_resonance_iff': 'ext_dde405_0040',
441603                          'TGLExt.DiscoDeEuler.Disco.the_scale_is_the_invariant': 'ext_dde405_0041',
441604                          'TGLExt.DiscoDeEuler.Disco.doAcoplamento_beta': 'ext_dde405_0018'},
441605             'support': {'TGLExt.TGLCoupling.beta_pos': 'TGLExt/TheSameBetaReadsThreeFaces.lean',
441606                         'TGLExt.Fundacao.the_fall_never_lands': 'TGLExt/Fundacao.lean',
441607                         'TGLExt.Fundacao.abismo': 'TGLExt/Fundacao.lean'},
441608             'cited_outside': {},
441609             'auxiliaries_outside_the_composition': [],
441610             'context': {'path': 'TGLExt/DiscoDeEuler.lean', 'needles': ['# O DISCO DE EULER', 'frequency_squared_unbounded_at_the_stop']},
441611             'named_hypotheses_in_the_statement': True,
441612             'expected_ladder': 47015,
441613             'n_flags': 42,
441614             'n_flags_total': 368,
441615             'verbatins': ['v405_cun_fe064b0b802c1d1a', 'v405_cun_dc150f9bbc5b1a4a', 'v405_cun_7c2caaa87b0cdb01', 'v405_cun_1f16a74c05d9d4cb'],
441616             'baseline': {'version': 'v404', 'sha256': '3820476c83267f614fee8f8df13bedcc814998015ddf3b95c8252f5cf6043395'},
441617             'constants': {'u_posto_eV': 1.0,
441618                           'rel_tol': 1e-12,
441619                           'hbar_c_eV_m': 1.973269804e-07,
441620                           'G_si': 6.6743e-11,
441621                           'c_si': 299792458.0,
441622                           'hbar_si': 1.054571817e-34,
441623                           'eV_J': 1.602176634e-19,
441624                           'acorde_kimi_sha16': '5da93b9e5e65a4ed',
441625                           'half_nat_sha16': 'c23ce83106c69ff6',
441626                           'nota': "u = 1 eV e' o Um POSTO (decisao do operador, 31/10/2026), nunca derivado; alpha_runtime e' preenchido na geracao "
441627                                   "com o SEALED_CODATA_ALPHA da base (so' para conferir que alfa = beta/sqrt e; alfa e' MEDIDA, nunca derivada); G, "
441628                                   "c, hbar e eV->J sao CODATA 2018 / SI exatos, so' para escrever identidades e registrar numeros em SI (nenhum entra "
441629                                   'em veredito)',
441630                           'alpha_runtime': 0.0072973525693},
441631             'modulos_novos': ['TGLExt/PonteDaMassa.lean',
441632                               'TGLExt/MassaTensaoPura.lean',
441633                               'TGLExt/Identidade.lean',
441634                               'TGLExt/ObservadorTerminal.lean',
441635                               'TGLExt/LeiDoDiminuto.lean',
441636                               'TGLExt/TonicaDoHamiltoniano.lean',
441637                               'TGLExt/DiscoDeEuler.lean',
441638                               'TGLExt/PontoZeroDoPsion.lean'],
441639             'neutrino': {'angle_status_antigo_prefixo': 'sin(45deg) e POSTULADO [POSTULATE, ordem do operador 20/08/2026], NAO derivado.',
441640                          'angle_status_antigo_sha256': '3f6752c5be67e9cdf47c0500fbd8abb971046174a67a4a0b86d0e847684a32a0',
441641                          'frozen_hash_v404': '54721f5d3de0708d7fb5e6ae3987d3f66e47ec11b0528a8bec1a8dbe5788d2c4',
441642                          'm_nu_meV_v404': 8.507414099900329,
441643                          'verdict_v404': 'TGL_NEUTRINO_MASS_NOT_FALSIFIED_POWERED'}},
441644   'psion': {'stone': {'path': 'TGLExt/PontoZeroDoPsion.lean',
441645                       'sha256': 'c64079a9c5b3e0e1e727b64ec4cb6c4d46906aa3e528a5c995bafd74c9f07c7a',
441646                       'module': 'TGLExt.PontoZeroDoPsion'},
441647             'nome_do_operador': 'Ponto Zero do Psion',
441648             'unconditional': {'theorem': 'TGLExt.PontoZeroDoPsion.the_mass_is_the_zero_point_at_the_posted_one', 'flag': 'ext_pzp405_0028'},
441649             'key_theorem': {'theorem': 'TGLExt.PontoZeroDoPsion.the_mass_is_the_zero_point', 'flag': 'ext_pzp405_0027'},
441650             'key_statement': 'the_mass_is_the_zero_point: under the reading R = beta . u^2 (the payment read as curvature, a definition) and omega^2 '
441651                              '= 2 beta R (a definition, Treatise section 3), (1/2) omega = beta . sin45 . u = neutrinoMassForm c u; the statement '
441652                              'equates numbers: that (1/2) omega IS the mass is a reading [ONTO]; at the posted one (u = 1) the inputs are the '
441653                              'coupling and those readings; the section O GAP is read by the record gap_v405',
441654             'theorems': {'TGLExt.PontoZeroDoPsion.psion_quantum': 'ext_pzp405_0020',
441655                          'TGLExt.PontoZeroDoPsion.the_mass_is_the_zero_point': 'ext_pzp405_0027',
441656                          'TGLExt.PontoZeroDoPsion.psion_quantum_is_twice_the_mass': 'ext_pzp405_0021',
441657                          'TGLExt.PontoZeroDoPsion.the_payment_completes_only_in_the_limit': 'ext_pzp405_0029',
441658                          'TGLExt.PontoZeroDoPsion.the_zero_point_closes': 'ext_pzp405_0030',
441659                          'TGLExt.PontoZeroDoPsion.the_mass_is_the_zero_point_at_the_posted_one': 'ext_pzp405_0028',
441660                          'TGLExt.PontoZeroDoPsion.o_retido_e_lido_do_angulo_de_miguel': 'ext_pzp405_0016',
441661                          'TGLExt.PontoZeroDoPsion.a_tonica_e_o_retido_sobre_alpha': 'ext_pzp405_0006',
441662                          'TGLExt.PontoZeroDoPsion.a_massa_e_a_projecao_do_retido': 'ext_pzp405_0003',
441663                          'TGLExt.PontoZeroDoPsion.o_psion_e_raiz_de_dois_retidos': 'ext_pzp405_0014',
441664                          'TGLExt.PontoZeroDoPsion.a_frequencia_do_sistema_e_a_do_psion_iff': 'ext_pzp405_0002',
441665                          'TGLExt.PontoZeroDoPsion.a_taxa_de_fronteira_no_psion': 'ext_pzp405_0005',
441666                          'TGLExt.PontoZeroDoPsion.o_ponto_zero_autoconsistente_e_o_retido': 'ext_pzp405_0012',
441667                          'TGLExt.PontoZeroDoPsion.o_psion_e_a_projecao_do_modo': 'ext_pzp405_0013',
441668                          'TGLExt.PontoZeroDoPsion.a_qualidade_nao_depende_da_unidade': 'ext_pzp405_0004',
441669                          'TGLExt.PontoZeroDoPsion.o_relogio_do_retido': 'ext_pzp405_0015',
441670                          'TGLExt.PontoZeroDoPsion.o_lock_tem_gap_um': 'ext_pzp405_0011',
441671                          'TGLExt.PontoZeroDoPsion.o_gap_com_unidade': 'ext_pzp405_0010',
441672                          'TGLExt.PontoZeroDoPsion.lock_no_angulo': 'ext_pzp405_0008',
441673                          'TGLExt.PontoZeroDoPsion.lock_no_angulo_de_miguel': 'ext_pzp405_0009',
441674                          'TGLExt.PontoZeroDoPsion.o_retido_e_o_valor_esperado_do_lock': 'ext_pzp405_0017',
441675                          'TGLExt.PontoZeroDoPsion.the_gap_closes': 'ext_pzp405_0026',
441676                          'TGLExt.PontoZeroDoPsion.HminMic_e_o_lock': 'ext_pzp405_0001'},
441677             'support': {'TGLExt.ProjecaoTransversalDaMeiaNat.neutrinoMassForm': 'TGLExt/ProjecaoTransversalDaMeiaNat.lean',
441678                         'TGLExt.ProjecaoTransversalDaMeiaNat.halfAmplitude': 'TGLExt/ProjecaoTransversalDaMeiaNat.lean',
441679                         'TGLExt.ThePsionAndTheViscosity.charged': 'TGLExt/ThePsionAndTheViscosity.lean',
441680                         'TGLExt.ThePsionAndTheViscosity.the_charge_never_completes': 'TGLExt/ThePsionAndTheViscosity.lean',
441681                         'TGLExt.ThePsionAndTheViscosity.psion_norm_one': 'TGLExt/ThePsionAndTheViscosity.lean',
441682                         'TGLExt.QGReaderUVLock.HminMic': 'TGLExt/QGReaderUVLock.lean',
441683                         'TGLExt.ThePsionAndTheViscosity.psion_is_the_zero_of_the_hidden_hamiltonian': 'TGLExt/ThePsionAndTheViscosity.lean',
441684                         'TGLExt.Posto.sin_sq_thetaMiguel': 'TGLExt/Posto.lean',
441685                         'TGLExt.PonteDaMassa.energia_retida_eq': 'TGLExt/PonteDaMassa.lean',
441686                         'TGLExt.LeiDoDiminuto.tonica': 'TGLExt/LeiDoDiminuto.lean',
441687                         'TGLExt.LeiDoDiminuto.tonica_eq': 'TGLExt/LeiDoDiminuto.lean',
441688                         'TGLExt.LeiDoDiminuto.leiDerivada_E0': 'TGLExt/LeiDoDiminuto.lean',
441689                         'TGLExt.TonicaDoHamiltoniano.gammaB_is_the_canonical_law_at_the_systems_frequency': 'TGLExt/TonicaDoHamiltoniano.lean'},
441690             'cited_outside': {},
441691             'auxiliaries_outside_the_composition': [],
441692             'context': {'path': 'TGLExt/PontoZeroDoPsion.lean', 'needles': ['# O PONTO ZERO DO PSÍON', 'the_mass_is_the_zero_point']},
441693             'named_hypotheses_in_the_statement': False,
441694             'expected_ladder': 47015,
441695             'n_flags': 30,
441696             'n_flags_total': 368,
441697             'verbatins': ['v405_cun_38f03b56b2689c34',
441698                           'v405_cun_4428784fd80f7574',
441699                           'v405_cun_dc150f9bbc5b1a4a',
441700                           'v405_cun_7c2caaa87b0cdb01',
441701                           'v405_cun_1f16a74c05d9d4cb'],
441702             'baseline': {'version': 'v404', 'sha256': '3820476c83267f614fee8f8df13bedcc814998015ddf3b95c8252f5cf6043395'},
441703             'constants': {'u_posto_eV': 1.0,
441704                           'rel_tol': 1e-12,
441705                           'hbar_c_eV_m': 1.973269804e-07,
441706                           'G_si': 6.6743e-11,
441707                           'c_si': 299792458.0,
441708                           'hbar_si': 1.054571817e-34,
441709                           'eV_J': 1.602176634e-19,
441710                           'acorde_kimi_sha16': '5da93b9e5e65a4ed',
441711                           'half_nat_sha16': 'c23ce83106c69ff6',
441712                           'nota': "u = 1 eV e' o Um POSTO (decisao do operador, 31/10/2026), nunca derivado; alpha_runtime e' preenchido na geracao "
441713                                   "com o SEALED_CODATA_ALPHA da base (so' para conferir que alfa = beta/sqrt e; alfa e' MEDIDA, nunca derivada); G, "
441714                                   "c, hbar e eV->J sao CODATA 2018 / SI exatos, so' para escrever identidades e registrar numeros em SI (nenhum entra "
441715                                   'em veredito)',
441716                           'alpha_runtime': 0.0072973525693},
441717             'modulos_novos': ['TGLExt/PonteDaMassa.lean',
441718                               'TGLExt/MassaTensaoPura.lean',
441719                               'TGLExt/Identidade.lean',
441720                               'TGLExt/ObservadorTerminal.lean',
441721                               'TGLExt/LeiDoDiminuto.lean',
441722                               'TGLExt/TonicaDoHamiltoniano.lean',
441723                               'TGLExt/DiscoDeEuler.lean',
441724                               'TGLExt/PontoZeroDoPsion.lean'],
441725             'neutrino': {'angle_status_antigo_prefixo': 'sin(45deg) e POSTULADO [POSTULATE, ordem do operador 20/08/2026], NAO derivado.',
441726                          'angle_status_antigo_sha256': '3f6752c5be67e9cdf47c0500fbd8abb971046174a67a4a0b86d0e847684a32a0',
441727                          'frozen_hash_v404': '54721f5d3de0708d7fb5e6ae3987d3f66e47ec11b0528a8bec1a8dbe5788d2c4',
441728                          'm_nu_meV_v404': 8.507414099900329,
441729                          'verdict_v404': 'TGL_NEUTRINO_MASS_NOT_FALSIFIED_POWERED'}}}
441730  _V405_TEXTS = {'ponte': {'estatuto': '[REAL] os termos do kernel (os 21 teoremas do contrato da pedra, lidos a cada rito, no trio, com proveniencia no modulo da '
441731                         'pedra, e os termos de suporte que ela cita: neutrinoMassForm, forty_five_unique, half_from_self_conjugate, '
441732                         'sin_sq_thetaMiguel, thetaMiguel, absolute_faces_half) e o calculo em dupla precisao, com beta = alfa CODATA 2018 x sqrt(e) '
441733                         "em runtime (nunca literal) e u = 1 eV [POSTO]; [REAL] a FORMA: dadas as leituras, m = beta.(sqrt2/2).u e' teorema; o 1/2 da "
441734                         "face absoluta e' teorema; a unicidade de pi/4 e' teorema; [INPUT/ONTO] as leituras do operador, que entram como DEFINICAO, "
441735                         "nao como teorema: massaDerivada (a massa e' a energia retida vezes a derivada da projecao transversal) e o angulo pi/4 "
441736                         'ESCRITO em transicaoDerivada; [INPUT] a ordem do operador (30/10/2026, sha16 493172b80e96eb60: «realizar a prova que falta, '
441737                         'a ponte»), a fala e o nome (01/11/2026, sha16 1f16a74c05d9d4cb) e a ratificacao (sha16 2c3da184ebefc7c4: «é isso , perfeito, '
441738                         'concordo com tudo»); [MEDIDA] alfa, nao derivada; [OPEN] o teste com a natureza (JUNO)',
441739             'escopo': "[REAL] A pedra TGLExt/PonteDaMassa.lean (Ponte da Massa, nome do operador) faz da identificacao «a massa e' a projecao "
441740                       'transversal» uma DEFINICAO (massaDerivada) e prova: (1) a projecao transversal sen theta tem derivada cos theta e, no ponto '
441741                       "autoconjugado, a projecao E' a sua derivada (cos(pi/4) = sen(pi/4)), e so' ali em [0, pi/2]; (2) a energia incidente se "
441742                       'reparte sem perda entre o retido (beta.E0, Teorema S-d) e o transmitido; (3) A PONTE (massa_derivada_eq_form): sob a '
441743                       "definicao, a massa E' a forma do neutrino beta.sen45.E0 -- o sen 45 e' cos(pi/4) no unico angulo autoconjugado; (4) o "
441744                       'discriminante: a leitura «proporcional» difere da «derivada» por sqrt2; (5) o controle negativo fora do ponto fixo; (6) OS '
441745                       "CAMPOS FECHADOS (01/11/2026): o peso da face absoluta e' 1/2 para toda graduacao de paridade de traco nulo "
441746                       "(peso_da_face_absoluta: teorema); SE o estado inscrito pesa isso, o angulo e' pi/4 (angulo_derivado_do_absoluto: a premissa e' "
441747                       "a leitura); a estrutura e' HABITADA por construcao (transicaoDerivada, com o angulo pi/4 ESCRITO: o valor coincide com o da "
441748                       'face absoluta, transicao_derivada_le_o_absoluto, coincidencia de valor, nao ponte) e, para todo acoplamento, a transicao '
441749                       'existe com E0 = 1, theta = pi/4 e m = beta.sqrt2/2 (massa_no_um_posto, a_transicao_existe_para_todo_acoplamento). Isto fecha '
441750                       'os campos; nao prova que a massa do neutrino seja esta grandeza. O calculo CONFERE os termos em dupla precisao, rele o m_nu do '
441751                       'programa (neutrino_mass.m_nu_meV) contra beta.cos(pi/4).1 eV a 1e-12 relativo e grava, AO LADO, a errata E10 do angle_status: '
441752                       'o texto antigo e a errata E7 da v404 ficam',
441753             'limites': ["[REAL] a pedra NAO deriva alfa (beta = alfa x sqrt(e) e' a regra, do axioma; alfa e' medida por dentro) e NAO deriva a "
441754                         "unidade (u = 1 eV e' o Um POSTO); a unica massa cuja forma o programa escreve a partir de beta e de u e' a do neutrino",
441755                         "[ONTO] que a massa do neutrino SEJA a derivada da projecao transversal da energia retida, lida em theta = pi/4, e' a leitura "
441756                         'do operador (28 e 30/10/2026), feita definicao no kernel: a pedra prova que a definicao IMPLICA a forma do programa, nao que '
441757                         "a natureza a adota; quem a testa e' o rito do neutrino (bilateral, regra de morte a 5 sigma), que NAO muda",
441758                         'E10 -- o texto de neutrino_mass.angle_status (v141, v303) continua no registro, intacto, e na funcao '
441759                         'prove_neutrino_mass_gravitational (nao reescrita); a errata E7 da v404 (o sen 45 graus DERIVADO no kernel, condicional a '
441760                         'identificacao [ONTO]) FICA; na v405 o fator sen 45 graus tem DUAS leituras que coincidem na forma: a derivada da projecao '
441761                         'transversal em theta = pi/4 (PonteDaMassa; a definicao massaDerivada e o angulo pi/4 escrito em transicaoDerivada sao '
441762                         "leituras do operador) e o ponto zero do psion sob R = beta.u^2 (PontoZeroDoPsion; a coincidencia e' a aritmetica (1/2).sqrt2 "
441763                         '= sen45), e mais uma leitura do mesmo sen 45, por aritmetica: o psion como projecao transversal do modo autoconsistente '
441764                         "(o_psion_e_a_projecao_do_modo); os campos das estruturas fecharam e as leituras NAO viraram teorema; E0 = u = 1 eV e' POSTO "
441765                         "(o Um), por decisao do operador de 31/10/2026, nao DECLARADO nem derivado; a funcao do neutrino NAO e' reescrita e o numero "
441766                         'nao muda',
441767                         'E11 -- a v404 (registro projecao_transversal_v404, decisao D26, erratas E7) e os adendos 1 a 5 do handoff v405 dizem «E0 = 1 '
441768                         'eV segue DECLARADO» e citam os nomes PROVISORIOS das pedras (PonteDaMassaTransversal, EmprestimoDaMassa, '
441769                         "E0LiberdadeDeEscala, LeiDoMeioTom); isto era verdadeiro na data; em 31/10/2026 o operador POS a unidade (u = 1 eV e' o Um "
441770                         'posto) e em 01/11/2026 deu os nomes (Ponte da Massa, Massa=tensao pura, Observador=terminal, Tonica do Hamiltoniano, Lei do '
441771                         'diminuto, Disco de Euler, Ponto Zero do Psion); os textos da v404 ficam como registro',
441772                         'E13 -- o recibo RECIBO_NOMEACAO_E_DERIVACAO_01nov.json, o adendo 6 do handoff v405 e a ordem da preparacao desta versao '
441773                         "(gerencia c1, 01/11/2026) escreveram que a cadeia da massa ficava sem hipotese e que so' restavam o Um posto e alfa; isto "
441774                         'afirmava demais e foi erro da gerencia: os CAMPOS das estruturas fecharam, mas as LEITURAS do operador passaram do campo '
441775                         'para a DEFINICAO; a leitura fisica nao virou teorema. Entram um Um posto, uma alfa medida e as leituras do operador; dadas '
441776                         "essas entradas, a FORMA e' teorema. Quatro teoremas foram rebatizados antes do selo (RECIBO_ERRATA_PEDRAS_01nov.json e "
441777                         'RECIBO_ERRATA_PEDRAS_R2_01nov.json; nenhuma prova mudou por isso): nenhuma_hipotese_resta -> '
441778                         'a_transicao_existe_para_todo_acoplamento; the_tonic_fixes_what_the_form_leaves_free -> the_tonic_lands_on_the_posted_unit; '
441779                         'the_tonic_fixes_the_posted_one -> the_tonic_at_the_posted_one; the_terminal_reads_one -> the_omega_pole_reads_one: o nome '
441780                         "afirmava mais do que o teorema prova (no ultimo, um homonimo: o enunciado e' sobre o polo omega do par, nao sobre o nivel "
441781                         'terminal da cascata). A revisao de terceiro pegou, antes do selo, frases residuais nas docstrings das oito pedras, '
441782                         'corrigidas pela R2; a R2 deu ao disco o teorema the_flow_is_the_canonical_law e ao fecho do observador a leitura binaria '
441783                         '(the_fixed_points_read_one_and_zero). As docstrings das pedras trazem a correcao AO LADO; o no-go de E0 NAO cai, ele se '
441784                         'localiza no Um posto. A revisita da Lei do Diminuto, ordenada pelo operador (RECIBO_ERRATA_PEDRAS_R3_01nov.json, _R4 e _R5), '
441785                         'corrigiu tres coisas: o acorde nao estava tipado (o AcordeE0.lean do Kimi, sha16 5da93b9e5e65a4ed, o tinha); a frase sobre o '
441786                         'no-go errou por excesso e por falta; e a primeira correcao leu a segunda metade da lei como transposicao, erro da gerencia: '
441787                         "o diminuto e' MODULACAO, so' a tonica desce e as demais notas ficam sustentadas, e transpor e' so' a liberdade do no-go. "
441788                         "Vigente: a escala e' o que fica parado, as notas sustentadas e as razoes entre elas, e quem se move e' a tonica; o valor "
441789                         'ABSOLUTO segue livre e o no-go nao cai; o valor RELATIVO a tonica esta pinado; sobra um unico grau de liberdade global, a '
441790                         'transposicao do acorde inteiro; o meio-tom pinado quebra a simetria do acorde, porque separa a tonica das notas sustentadas, '
441791                         'mas nao quebra a liberdade global',
441792                         "o calculo e' numerico em dupla precisao e CONFERE os teoremas, nao os prova: quem prova e' o kernel; validade no kernel nao "
441793                         "e' creditacao; o gate nao se move; nao e' teste: nao acrescenta rito, dado nem desfecho; o m2 do neutrino segue lido pelo "
441794                         'canal vivo neutrino_m2 como antes',
441795                         "[POSTO] a unidade u = 1 eV e' o Um posto pelo operador (31/10/2026): nao e' derivada nem ajustada ao dado; [MEDIDA] alfa e' "
441796                         'medida por dentro (CODATA 2018 no runtime), nunca derivada: «não tem teorema para o ângulo de Miguel é a definição de '
441797                         'singularidade, a meu ver» (01/11/2026)',
441798                         "[REAL + INPUT/ONTO] a moldura: um Um posto, uma alfa medida e as leituras do operador; dadas essas entradas, a FORMA e' "
441799                         'teorema; a leitura fisica nao virou teorema (errata E13, ao lado)'],
441800             'diz': ['a pedra PonteDaMassa esta no kernel do rito, no trio, com bandeira e proveniencia no modulo dela; os 21 teoremas do contrato e '
441801                     'os termos de suporte sao lidos deste kernel',
441802                     "o calculo, com beta = alfa CODATA 2018 x sqrt(e): a derivada da projecao coincide com a projecao so' em pi/4; o retido e' beta.u "
441803                     "e nada se perde; sob a definicao massaDerivada, a massa e' beta.cos(pi/4).u = o m_nu do programa a 1e-12; a leitura proporcional "
441804                     'difere por sqrt2; a face absoluta pesa 1/2 em n = 2, 3, 4, 5',
441805                     'os CAMPOS da transicao fecharam; entram o Um posto (u = 1), alfa medida e as leituras massaDerivada e theta = pi/4; dadas essas '
441806                     "entradas, a FORMA e' teorema; a errata E10 esta ao lado, o texto antigo fica; o numero da massa e o veredito do canal nao mudam"],
441807             'nao_diz': ['que a unidade u (1 eV) tenha sido derivada',
441808                         'que alfa tenha sido derivado nesta pedra',
441809                         "que a massa do neutrino SEJA a derivada da projecao transversal (e' a definicao do operador [ONTO], nao termo da natureza)",
441810                         'que o peso da face absoluta deduza o angulo do estado inscrito (coincidencia de valor, nao ponte)',
441811                         'que a materia em geral seja proporcional ao raio de beta (a forma retirada do Grande Atrator segue retirada)',
441812                         "que o m2 do neutrino passe a discriminar a TGL: o veredito do canal e' o de antes",
441813                         'que isto seja um teste: nao ha desfecho experimental',
441814                         'que a gravidade quantica esteja creditada na natureza',
441815                         "que o numero da massa do neutrino tenha mudado (e' o mesmo da v404) ou que o veredito do canal tenha mudado",
441816                         'que a leitura fisica tenha virado teorema: os campos fecharam; as leituras do operador entram como definicao'],
441817             'extras': {'neutrino_angle_errata': {'dizia_prefixo': 'sin(45deg) e POSTULADO [POSTULATE, ordem do operador 20/08/2026], NAO derivado.',
441818                                                  'errata_v404_fica': 'E7 (projecao_transversal_v404)',
441819                                                  'agora': 'E10 -- o texto de neutrino_mass.angle_status (v141, v303) continua no registro, intacto, e '
441820                                                           'na funcao prove_neutrino_mass_gravitational (nao reescrita); a errata E7 da v404 (o sen 45 '
441821                                                           'graus DERIVADO no kernel, condicional a identificacao [ONTO]) FICA; na v405 o fator sen 45 '
````
