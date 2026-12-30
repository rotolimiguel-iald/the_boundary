<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v421 -->
# `um.py` — edição de leitura, parte 496 de 542 · reading edition, part 496 of 542

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 84.107.091 bytes, sha256 `04474f40a56010b61a8b5bf628b93c9e6d2538a9aa89304d63357fa587413451` (selo v421)
- esta parte · this part: linhas 453.730 a 454.594 do um.py; bytes [80547129, 80621041) da fonte (o original exato desta faixa: `curl -L -r 80547129-80621040 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: `_V397_NOMES_REGISTROS` (l. 453.816), `_v397_rodar_specs` (l. 453.821), `_v396_mm` (l. 453.840), `_v396_mv` (l. 453.846), `_v396_tr` (l. 453.850), `_v396_emax` (l. 453.854), `_v396_ix` (l. 453.861), `_v396_bell_projector` (l. 453.866), `_v396_ptr` (l. 453.872), `_v396_vn_entropy` (l. 453.879), `_v396_bell_basis` (l. 453.888), `_v396_flow` (l. 453.895) e mais 21
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0495.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0497.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0496.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
453730                             'kh_n1_cobertura_v398',
453731                'onde': 'kf',
453732                'caminho': ['axiom_report'],
453733                'op': 'tamanho_maior_igual',
453734                'valor': 29229,
453735                'estatuto': '[REAL]'},
453736               {'id': 'h7',
453737                'descricao': 'a cobertura da v397 inclui a da v396 selada (constantes e teoremas)',
453738                'onde': 'kf',
453739                'caminho': ['axiom_coverage_v392', 'decl'],
453740                'op': 'maior_igual',
453741                'valor': 29228,
453742                'estatuto': '[REAL]'},
453743               {'id': 'h7b',
453744                'descricao': 'os teoremas cobertos incluem os da v396 selada',
453745                'onde': 'kf',
453746                'caminho': ['axiom_coverage_v392', 'thm'],
453747                'op': 'maior_igual',
453748                'valor': 23227,
453749                'estatuto': '[REAL]'},
453750               {'id': 'h8',
453751                'descricao': 'as fontes formais da ARVORE DO NOS depois do rito (as embutidas + os residuais que o hash formal conta, como _check_damming.lean) '
453752                             'sao EXATAMENTE as do pino (arquivo -> sha256) -- v398: a arvore ganha os arquivos das duas pedras, entao o registro da v397 cobra '
453753                             'o tamanho minimo (1426 entradas); o pino exato da arvore esta em kh_n1_cobertura_v398',
453754                'onde': 'kf',
453755                'caminho': ['formal_files_sha256'],
453756                'op': 'tamanho_maior_igual',
453757                'valor': 1426,
453758                'estatuto': '[REAL]'},
453759               {'id': 'h9',
453760                'descricao': 'medida do Audit v397: duracao bem abaixo do timeout de 1800 s',
453761                'onde': 'fonte:kh_n1_v397',
453762                'caminho': ['duracao_audit_s'],
453763                'op': 'menor_igual',
453764                'valor': 900,
453765                'capturar': 'duracao_do_audit_s',
453766                'estatuto': '[REAL]'},
453767               {'id': 'h10',
453768                'descricao': 'medida do Audit v397: sorryAx ausente do log',
453769                'onde': 'fonte:kh_n1_v397',
453770                'caminho': ['sorryAx_no_log_do_audit'],
453771                'op': 'igual',
453772                'valor': 0,
453773                'estatuto': '[REAL]'},
453774               {'id': 'h11',
453775                'descricao': 'medida do Audit v397: as entradas novas estao no trio',
453776                'onde': 'fonte:kh_n1_v397',
453777                'caminho': ['novas_no_trio'],
453778                'op': 'verdadeiro',
453779                'estatuto': '[REAL]'},
453780               {'id': 'h12',
453781                'descricao': 'a proveniencia emitida pelo compilador cobre os mesmos nomes do axiom_report',
453782                'onde': 'kf',
453783                'caminho': ['declaration_sources_status_v394', 'ok'],
453784                'op': 'verdadeiro',
453785                'estatuto': '[REAL]'}],
453786    'erratas': [{'ao_lado_de': 'kh_n1_cobertura_v396 (h2/h3/h6: igualdades de contagem; h8: o pino exato da arvore)',
453787                 'dizia': 'A v396 cobrava constantes == 29228, teoremas == 23227, um axiom_report de exatamente o tamanho da v396 e o hash formal igual ao pino '
453788                          'exato da arvore da v396.',
453789                 'agora': 'A v397 acrescenta o modulo Token (a cobertura cresce e a arvore ganha o arquivo da pedra): na v397 o registro da v396 passa a cobrar '
453790                          'piso (h2, h3, h6) e o tamanho minimo da arvore (h8); as igualdades exatas e o pino exato da arvore ficam NESTE registro. O veredito '
453791                          'do registro da v396 NAO muda.',
453792                 'lacuna_de_fidelidade': 'a estrutura da v396 dizia que as contagens e o pino da arvore eram a cobertura exata para sempre; o texto escrito '
453793                                         'deixou o registro preso a igualdades que a propria v397 quebra (a mesma lacuna que a v396 achou no registro da v395 e '
453794                                         'a v395 no da v394)',
453795                 'estatuto': '[REAL: contagens lidas do log do Audit do sandbox; h2, h3, h6 e h8 conferidas no ensaio a seco e na arvore simulada do Nos]',
453796                 'assinatura': 'gerencia c1, em nome proprio, 23/10/2026'},
453797                {'ao_lado_de': 'kh_n1_cobertura_v397 (h2/h3/h6: igualdades de contagem; h8: o pino exato da arvore)',
453798                 'dizia': 'A v397 cobrava constantes == 29229, teoremas == 23228, um axiom_report de exatamente o tamanho da v397 e o hash formal igual ao pino '
453799                          'exato da arvore (1426 entradas).',
453800                 'agora': 'Na v398 a cobertura cresce com os modulos Sonico e AfinacaoDasCordas e a arvore ganha os arquivos das duas pedras: h2, h3 e h6 viram '
453801                          'pisos e h8 passa a cobrar o tamanho minimo da arvore; as igualdades exatas e o pino exato ficam em kh_n1_cobertura_v398. O veredito '
453802                          'deste registro NAO muda.',
453803                 'lacuna_de_fidelidade': 'a estrutura da v397 dizia que as contagens e o pino da arvore eram a cobertura exata para sempre; o texto escrito '
453804                                         'deixou o registro preso a igualdades que a propria v398 quebra (a mesma lacuna que a v397 achou no registro da v396)',
453805                 'estatuto': '[REAL: contagens lidas do log do Audit do sandbox; conferidas no ensaio a seco]',
453806                 'assinatura': 'gerencia c1, em nome proprio, 23/10/2026'}],
453807    'limites': ["[REAL] os arquivos de medida sao do sandbox (fora do selo); a cobertura que vale e' a medida no Audit do proprio rito",
453808                '[REAL] a escada do kernel conta bandeiras de declaracoes NOMEADAS (a pratica da v392 a v396): as 0 auxiliares geradas pelo compilador no modulo '
453809                'da pedra ficam cobertas pelo KH-N1 mas sem bandeira, e as 1 nomeadas publicas ganharam bandeira',
453810                "validade no kernel nao e' creditacao; o gate nao se move"],
453811    'diz': ['a cobertura do axiom_report no fecho inteiro cresceu para os numeros da v397 (o modulo Token) e segue sem constante fora do trio, sem nome '
453812            'ilegivel'],
453813    'nao_diz': ['que a cobertura prove algo alem de que nenhum axioma fora do trio foi lido'],
453814    'leituras_do_operador': [],
453815    'extras': {'assinatura': 'gerencia c1, em nome proprio, 23/10/2026', 'n_bandeiras': 1, 'h8_entradas': 1426, 'h8_residuais_do_nos': ['_check_damming.lean']}}]
453816  _V397_NOMES_REGISTROS = ['cunhagens_v397', 'kh_n1_cobertura_v397']
453817  _V392_FONTES.update(_V397_FONTES)   # v397: o motor de registros (v392) le as fontes e os verbatins das seis versoes
453818  _V392_VERBATINS2.update(_V397_VERBATINS2)
453819  
453820  
453821  def _v397_rodar_specs(core_):
453822      """v397 -- roda os registros por spec da v397 (o MOTOR e' o da v392: _v392_registro), em ordem; excecao vira AVISO visivel (all_verified False), nunca derruba o rito. O registro teste_de_veracidade_fase9_v397 NAO entra aqui: roda no ponto do V1 (main)."""
453823      for spec_ in _V397_SPECS:
453824          try:
453825              core_[spec_["nome"]] = _v392_registro(spec_, core_)
453826          except Exception as e_:   # noqa: BLE001
453827              core_[spec_["nome"]] = {"verdict": "%s__NOT_RECORDED_THIS_RUN__RUNTIME_ERROR__GATE_UNMOVED" % spec_["veredito_prefixo"], "all_verified": False, "error": repr(e_)[:400], "does_not_gate_core": True}
453828      return [s_["nome"] for s_ in _V397_SPECS]
453829  
453830  
453831  # ====================== v396 (22/10/2026) -- A TESTEMUNHA ESTATICA: a pedra TestemunhaEstatica, o registro testemunha_estatica_v396 e as tres falas do operador de 22/10. O contrato e' DERIVADO do build do sandbox desta cadeia
453832  # (gerar_candidato_v396.py), nunca digitado; a fonte autoral da funcao e' runtime_testemunha_v396.py; as falas entram EMBUTIDAS por sha256. O gate nao se move. ======================
453833  # ---- v396: a TESTEMUNHA ESTATICA (o psion habita a fronteira). A mecanica numerica do canto do psion (o projetor de Bell 4x4), da reducao a um sitio e do fluxo diagonal construido, calculada a cada rito com beta =
453834  # alfa CODATA 2018 x sqrt(e) (nunca literal) e confrontada com os termos do kernel do proprio rito (TGLExt.TestemunhaEstatica). [REAL] os termos e o calculo; [CONSTRUCTED] o fluxo psionFlow e o colapso psionCollapse;
453835  # [INPUT/ONTO] as tres falas do operador de 22/10/2026; a face de Fock do psion (Psibit) segue CONDICIONAL e fora do modulo da pedra. O gate nao se move. Fonte autoral deste bloco: runtime_testemunha_v396.py
453836  # (cadeia_de_selo/v396); o contrato (_V396_TESTEMUNHA_CONTRACT) e as falas (_V396_VERBATINS2) sao DERIVADOS do build e dos arquivos, nunca digitados.
453837  import math as _m396
453838  
453839  
453840  def _v396_mm(a_, b_):
453841      """Produto de matrizes quadradas (listas de listas)."""
453842      n_ = len(a_)
453843      return [[sum(a_[i_][k_] * b_[k_][j_] for k_ in range(n_)) for j_ in range(n_)] for i_ in range(n_)]
453844  
453845  
453846  def _v396_mv(a_, x_):
453847      return [sum(a_[i_][k_] * x_[k_] for k_ in range(len(x_))) for i_ in range(len(a_))]
453848  
453849  
453850  def _v396_tr(a_):
453851      return sum(a_[i_][i_] for i_ in range(len(a_)))
453852  
453853  
453854  def _v396_emax(a_, b_):
453855      """Maior |a - b| entre duas matrizes (ou vetores) do mesmo formato; aceita complexos."""
453856      if isinstance(a_[0], (list, tuple)):
453857          return max(abs(a_[i_][j_] - b_[i_][j_]) for i_ in range(len(a_)) for j_ in range(len(a_[0])))
453858      return max(abs(a_[i_] - b_[i_]) for i_ in range(len(a_)))
453859  
453860  
453861  def _v396_ix(a_, c_):
453862      """O indice de (a, c) em Fin 2 x Fin 2, como o Lean indexa o canto: 2a + c."""
453863      return 2 * a_ + c_
453864  
453865  
453866  def _v396_bell_projector():
453867      """TestemunhaEstatica.the_density_is_the_psion: o canto do psion e' o projetor de Bell 4x4, as entradas 1/2 nos pares (p, q) com p.1 = p.2 e q.1 = q.2 (indices 00 e 11)."""
453868      diag_ = (_v396_ix(0, 0), _v396_ix(1, 1))
453869      return [[0.5 if (p_ in diag_ and q_ in diag_) else 0.0 for q_ in range(4)] for p_ in range(4)]
453870  
453871  
453872  def _v396_ptr(pm_, site_):
453873      """O traco parcial 2x2 do operador 4x4: site_ = 2 soma no SEGUNDO sitio (o ptr do kernel), site_ = 1 soma no primeiro."""
453874      if site_ == 2:
453875          return [[sum(pm_[_v396_ix(a_, b_)][_v396_ix(c_, b_)] for b_ in range(2)) for c_ in range(2)] for a_ in range(2)]
453876      return [[sum(pm_[_v396_ix(b_, a_)][_v396_ix(b_, c_)] for b_ in range(2)) for c_ in range(2)] for a_ in range(2)]
453877  
453878  
453879  def _v396_vn_entropy(rho_):
453880      """Entropia de von Neumann (nats) de uma densidade 2x2 hermitiana real: autovalores pela formula fechada."""
453881      t_ = rho_[0][0] + rho_[1][1]
453882      d_ = rho_[0][0] * rho_[1][1] - rho_[0][1] * rho_[1][0]
453883      disc_ = max(0.0, t_ * t_ - 4.0 * d_)
453884      ls_ = ((t_ + _m396.sqrt(disc_)) / 2.0, (t_ - _m396.sqrt(disc_)) / 2.0)
453885      return -sum(l_ * _m396.log(l_) for l_ in ls_ if l_ > 0.0)
453886  
453887  
453888  def _v396_bell_basis():
453889      """TestemunhaEstatica.bsign/bellUnit: a base de Bell ortonormal u_i = b_i / sqrt 2 em R^4, indices (00, 01, 10, 11): Phi+ = (1,0,0,1), Phi- = (1,0,0,-1), Psi+ = (0,1,1,0), Psi- = (0,1,-1,0)."""
453890      b_ = [[1.0, 0.0, 0.0, 1.0], [1.0, 0.0, 0.0, -1.0], [0.0, 1.0, 1.0, 0.0], [0.0, 1.0, -1.0, 0.0]]
453891      r_ = _m396.sqrt(2.0)
453892      return [[x_ / r_ for x_ in v_] for v_ in b_]
453893  
453894  
453895  def _v396_flow(beta_, g_, t_):
453896      """TestemunhaEstatica.psionFlow: o diagFlow do kernel (BoundaryException) com taxas d = (0, g, g, g) na base de Bell, de volta a R^4: F_t = sum_i exp(-t beta d_i) u_i u_i^T."""
453897      u_ = _v396_bell_basis(); d_ = (0.0, g_, g_, g_)
453898      return [[sum(_m396.exp(-t_ * beta_ * d_[i_]) * u_[i_][p_] * u_[i_][q_] for i_ in range(4)) for q_ in range(4)] for p_ in range(4)]
453899  
453900  
453901  def _v396_identity(n_):
453902      return [[1.0 if i_ == j_ else 0.0 for j_ in range(n_)] for i_ in range(n_)]
453903  
453904  
453905  def _v396_collapse(pm_, y_):
453906      """TestemunhaEstatica.psionCollapse: o passo do colapso do psion, y -> P y P."""
453907      return _v396_mm(_v396_mm(pm_, y_), pm_)
453908  
453909  
453910  def v396_static_witness_mechanics(beta_):
453911      """v396 -- a mecanica da testemunha estatica: o par ecoa, o individuo nao ecoa, o fluxo fixa exatamente a reta do psion, a testemunha global e' falsa e o colapso ecoa a identidade, com beta recebido (o chamador o calcula em
453912      runtime: alfa CODATA x sqrt(e); NUNCA literal). Cada checagem e' a leitura numerica de um teorema do kernel (TestemunhaEstatica.*); g e t sao parametros de TESTE (a pedra os deixa como variaveis: nenhum acoplamento da teoria entra).
453913      Devolve {passed, checks, values, n_checks}. Nao levanta para beta invalido: devolve passed False."""
453914      checks_ = []
453915  
453916      def ck_(id_, desc_, ok_, val_=None):
453917          checks_.append({"id": id_, "descricao": desc_, "ok": bool(ok_), "valor": val_})
453918      if not (isinstance(beta_, float) and _m396.isfinite(beta_) and 0.0 < beta_ < 1.0):
453919          return {"passed": False, "checks": [{"id": "w0", "descricao": "beta finito em (0, 1)", "ok": False, "valor": repr(beta_)}], "values": {}, "n_checks": 1}
453920      ln2_ = _m396.log(2.0)
453921      pm_ = _v396_bell_projector(); id4_ = _v396_identity(4); u_ = _v396_bell_basis()
453922      # (1) o par ecoa
453923      p2_ = _v396_mm(pm_, pm_); e_idem_ = _v396_emax(p2_, pm_)
453924      pur_pair_ = _v396_tr(p2_); tr_pair_ = _v396_tr(pm_)
453925      p_rank1_ = _v396_emax(pm_, [[u_[0][p_] * u_[0][q_] for q_ in range(4)] for p_ in range(4)])
453926      ck_("w1a", "o PAR ecoa: P^2 = P (the_pair_echoes), Tr P = 1 (psionCorner_trace_one) e o par e' PURO, Tr(P^2) = 1", e_idem_ <= 1e-16 and abs(tr_pair_ - 1.0) <= 1e-16 and abs(pur_pair_ - 1.0) <= 1e-16, [e_idem_, tr_pair_, pur_pair_])
453927      ck_("w1b", "o canto e' o projetor de posto 1 sobre o vetor de Bell: P = |Phi+><Phi+| (the_density_is_the_psion; bellUnit_zero_is_the_bell_vector)", p_rank1_ <= 1e-15, p_rank1_)
453928      # (2) o individuo nao ecoa
453929      red2_, red1_ = _v396_ptr(pm_, 2), _v396_ptr(pm_, 1)
453930      meia_ = [[0.5, 0.0], [0.0, 0.5]]
453931      e_red_ = max(_v396_emax(red2_, meia_), _v396_emax(red1_, meia_))
453932      r2_ = _v396_mm(red2_, red2_); defeito_ = _v396_emax(r2_, red2_)
453933      pur_ind_ = _v396_tr(r2_); deficit_ = 1.0 - pur_ind_
453934      ck_("w2a", "a reducao do psion a UM sitio e' (1/2) I nos dois sitios (the_individual_does_not_echo; bell_reduced_half)", e_red_ <= 1e-16, e_red_)
453935      ck_("w2b", "o INDIVIDUO nao ecoa: (ptr P)^2 != ptr P (defeito 1/4), Tr(rho^2) = 1/2 e o deficit de pureza 1 - Tr(rho^2) = 1/2 (bell_cci_half)", abs(defeito_ - 0.25) <= 1e-16 and abs(pur_ind_ - 0.5) <= 1e-16 and abs(deficit_ - 0.5) <= 1e-16, [defeito_, pur_ind_, deficit_])
453936      s_vn_ = _v396_vn_entropy(red2_)
453937      ck_("w2c", "o deficit 1/2 e' a entropia LINEAR; a entropia de von Neumann da reducao e' ln 2 nat e e' DIFERENTE de 1/2 (fair_bit_entropy_is_log_two, fair_bit_entropy_is_not_half_nat)", abs(s_vn_ - ln2_) <= 1e-12 and abs(s_vn_ - 0.5) >= 0.19 and abs(deficit_ - 0.5) <= 1e-16, [s_vn_, ln2_, deficit_])
453938      q_ = [[1.0 if (p_ == 0 and c_ == 0) else 0.0 for c_ in range(4)] for p_ in range(4)]   # o estado NAO ligado e00 (x) e00
453939      rq_ = _v396_ptr(q_, 2); rq2_ = _v396_mm(rq_, rq_)
453940      ck_("w2d", "o DENTE: o estado produto reduz a um projetor puro que ECOA, e00^2 = e00, com deficit 0 (the_unbonded_marginal_echoes; product_cci_zero): o nao-eco e' do PAR visto por um lado", _v396_emax(rq2_, rq_) <= 1e-16 and abs(1.0 - _v396_tr(rq2_)) <= 1e-16, [_v396_emax(rq2_, rq_), 1.0 - _v396_tr(rq2_)])
453941      # (3) a ponte construida: a base de Bell e o fluxo
453942      gram_ = max(abs(sum(u_[i_][p_] * u_[j_][p_] for p_ in range(4)) - (1.0 if i_ == j_ else 0.0)) for i_ in range(4) for j_ in range(4))
453943      compl_ = max(abs(sum(u_[i_][p_] * u_[i_][q2_] for i_ in range(4)) - (1.0 if p_ == q2_ else 0.0)) for p_ in range(4) for q2_ in range(4))
453944      ck_("w3a", "a base de Bell e' ORTONORMAL e COMPLETA em R^4 e o 1o vetor e' (e00 + e11)/sqrt 2 (bellUnit_orthonormal, bellUnit_complete, bellUnit_zero_is_the_bell_vector)", gram_ <= 1e-15 and compl_ <= 1e-15 and abs(u_[0][0] - 1.0 / _m396.sqrt(2.0)) <= 1e-16 and abs(u_[0][3] - 1.0 / _m396.sqrt(2.0)) <= 1e-16 and u_[0][1] == 0.0 and u_[0][2] == 0.0, [gram_, compl_])
453945      gs_, taus_ = (0.5, 1.0, 2.0), (0.0, 0.5, 1.0, 3.0)
453946      r_closed_ = r_eig_ = r_line_ = 0.0
453947      move_min_ = 1e9
453948      for g_ in gs_:
453949          for tau_ in taus_:
453950              t_ = tau_ / (beta_ * g_)
453951              f_ = _v396_flow(beta_, g_, t_)
453952              lam_ = _m396.exp(-t_ * beta_ * g_)
453953              clo_ = [[pm_[p_][q2_] + lam_ * (id4_[p_][q2_] - pm_[p_][q2_]) for q2_ in range(4)] for p_ in range(4)]
453954              r_closed_ = max(r_closed_, _v396_emax(f_, clo_))
453955              for i_ in range(4):
453956                  lam_i_ = _m396.exp(-t_ * beta_ * (0.0 if i_ == 0 else g_))
453957                  r_eig_ = max(r_eig_, _v396_emax(_v396_mv(f_, u_[i_]), [lam_i_ * x_ for x_ in u_[i_]]))
453958              r_line_ = max(r_line_, _v396_emax(_v396_mv(f_, u_[0]), u_[0]))
453959              if tau_ > 0.0:
453960                  for i_ in (1, 2, 3):
453961                      move_min_ = min(move_min_, _v396_emax(_v396_mv(f_, u_[i_]), u_[i_]))
453962      ck_("w3b", "o fluxo e' F_t = P + exp(-t beta g)(1 - P): a forma fechada concorda com a soma sobre a base de Bell, e cada u_i e' autovetor com autovalor exp(-t beta d_i), d = (0, g, g, g) (psionFlow_eq, bellUnit_eigen; g e t de teste)", r_closed_ <= 1e-15 and r_eig_ <= 1e-15, [r_closed_, r_eig_])
453963      ck_("w3c", "o testemunhado estaticamente e' EXATAMENTE a reta do psion: o vetor de Bell e' fixado por todo t (residuo <= 1e-15) e cada um dos tres outros modos e' MOVIDO (the_static_set_is_the_psion_line, the_psion_line_is_inhabited)", r_line_ <= 1e-15 and move_min_ >= 0.1, [r_line_, move_min_])
453964      pu0_ = _v396_mv(pm_, u_[0]); pui_ = [_v396_mv(pm_, u_[i_]) for i_ in (1, 2, 3)]; pe_ = _v396_mv(pm_, [1.0, 0.0, 0.0, 0.0])
453965      ck_("w3d", "a reta do psion e' o conjunto de pontos fixos do canto: P Phi+ = Phi+, P u_i = 0 nos outros tres, e e00 NAO e' fixado (psionLine_iff_fixed_by_the_corner, bellProjector_is_real)", _v396_emax(pu0_, u_[0]) <= 1e-16 and all(max(abs(x_) for x_ in v_) <= 1e-16 for v_ in pui_) and _v396_emax(pe_, [1.0, 0.0, 0.0, 0.0]) >= 0.4)
453966      f1_ = _v396_flow(beta_, 1.0, 1.0 / beta_); e00_ = [1.0, 0.0, 0.0, 0.0]
453967      move_e00_ = _v396_emax(_v396_mv(f1_, e00_), e00_)
453968      ck_("w3e", "a testemunha estatica GLOBAL e' FALSA: existe x (aqui e00) que nenhum t positivo fixa; (F_t - 1) e00 tem norma maxima > 0 (the_global_witness_is_false; boundary_is_the_only_exception)", move_e00_ >= 0.1, move_e00_)
453969      r_lim_ = 0.0
453970      for x_ in ([1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.3, -1.2, 0.7, 2.0]):
453971          f_ = _v396_flow(beta_, 1.0, 60.0 / beta_)
453972          r_lim_ = max(r_lim_, _v396_emax(_v396_mv(f_, x_), _v396_mv(pm_, x_)))
453973      ck_("w3f", "o fluxo ENTREGA ao canto: F_t x -> P x quando t cresce (exp(-t beta g) = exp(-60) em t = 60/(beta g); the_flow_delivers_to_the_psion; regime da FACE: o vazamento tem limite)", r_lim_ <= 1e-14, r_lim_)
453974      # (4) o colapso ecoa a identidade
453975      r_idem_ = r_id_ = r_sc_ = 0.0
453976      ys_ = [[[complex(_m396.sin(1.0 + i_ + 2 * j_ + k_), _m396.cos(i_ - j_ + k_)) for j_ in range(4)] for i_ in range(4)] for k_ in range(3)]
453977      for y_ in ys_:
453978          sy_ = _v396_collapse(pm_, y_); ssy_ = _v396_collapse(pm_, sy_)
453979          r_idem_ = max(r_idem_, _v396_emax(ssy_, sy_))
453980          r_id_ = max(r_id_, abs(_v396_tr(_v396_mm(pm_, sy_)) - _v396_tr(_v396_mm(pm_, y_))))
453981          tpy_ = _v396_tr(_v396_mm(pm_, y_))
453982          r_sc_ = max(r_sc_, _v396_emax(sy_, [[tpy_ * pm_[i_][j_] for j_ in range(4)] for i_ in range(4)]))
453983      r_fixc_ = _v396_emax(_v396_collapse(pm_, pm_), pm_)
453984      ck_("w4a", "o COLAPSO do psion ecoa a identidade: P y P = Tr(P y) P (escalarizacao), idempotente, conserva Tr(P y) e fixa o proprio canto (the_collapse_of_the_psion_echoes_its_identity; psionCollapse e' CONSTRUIDO)", max(r_idem_, r_id_, r_sc_, r_fixc_) <= 1e-14, [r_idem_, r_id_, r_sc_, r_fixc_])
453985      y1_ = ys_[0]; c_ = complex(0.3, 0.2)
453986      y2_ = [[y1_[i_][j_] + c_ * (id4_[i_][j_] - pm_[i_][j_]) for j_ in range(4)] for i_ in range(4)]
453987      gap_in_ = _v396_emax(y1_, y2_); gap_out_ = _v396_emax(_v396_collapse(pm_, y1_), _v396_collapse(pm_, y2_))
453988      ck_("w4b", "o colapso NAO tem inversa a esquerda: duas entradas distintas (diferem em (1 - P)) tem o MESMO colapso, logo ele nao e' injetivo (collapse_has_no_left_inverse); a autoatestacao fica fora do tipo (no_self_attestation)", gap_in_ >= 0.1 and gap_out_ <= 1e-14, [gap_in_, gap_out_])
453989      vals_ = {"beta": beta_, "g_testes": list(gs_), "tau_testes": list(taus_), "pair_idempotence_residual": e_idem_, "pair_trace": tr_pair_, "pair_purity": pur_pair_, "pair_rank1_residual": p_rank1_,
453990               "individual_reduction_residual": e_red_, "individual_idempotence_defect": defeito_, "individual_purity": pur_ind_, "individual_deficit": deficit_, "von_neumann_entropy": s_vn_, "ln2": ln2_,
453991               "unbonded_purity_deficit": 1.0 - _v396_tr(rq2_), "bell_gram_residual": gram_, "bell_completeness_residual": compl_, "closed_form_residual": r_closed_, "eigen_residual": r_eig_, "line_fixed_residual": r_line_,
453992               "off_line_min_move": move_min_, "global_witness_move": move_e00_, "limit_residual": r_lim_, "collapse_idempotence_residual": r_idem_, "collapse_identity_residual": r_id_, "collapse_scalarisation_residual": r_sc_,
453993               "collapse_noninjectivity_input_gap": gap_in_, "collapse_noninjectivity_output_gap": gap_out_}
453994      return {"passed": all(k_["ok"] for k_ in checks_), "checks": checks_, "values": vals_, "n_checks": len(checks_)}
453995  
453996  
453997  _V396_GUARDA_FORMAL = "TGL_STATIC_WITNESS_V396__REFUSED_%s__GATE_UNMOVED"
453998  
453999  
454000  def testemunha_estatica_v396(core):
454001      """v396 -- A TESTEMUNHA ESTATICA: o psion habita a fronteira (cunhagens do operador de 22/10/2026, embutidas por sha256). Chamado no PONTO REAL do main junto do psibit_v395 (a fractalizacao do Um). Le do kernel do PROPRIO rito a conjuncao
454002      INCONDICIONAL (TGLExt.TestemunhaEstatica.the_psion_inhabits_the_static_witness) e os teoremas da pedra que o contrato lista (bandeira True, trio, proveniencia no modulo da pedra), os termos antigos de que a composicao depende (no trio, com a
454003      proveniencia que o compilador emite) e CONFERE que a face de Fock do psion segue declarada em Psibit.lean (CONDICIONAL, fora do modulo desta pedra); confere a pedra por sha256 e as tres falas do operador por sha256; e CALCULA, com beta =
454004      alfa CODATA 2018 x sqrt(e) em runtime (nunca literal; SEALED_CODATA_ALPHA e o literal ALPHA_FINE_CODATA_2018 do script embutido do nivel 2 sao um dado e dois nomes, conferidos por _v376_same_alpha_literal), a mecanica do canto do psion, da
454005      reducao a um sitio, do fluxo construido e do colapso. Fail-closed em cada elo; excecao vira recusa visivel; nao move o gate. Validade no kernel nao e' creditacao."""
454006      import hashlib
454007      c_ = _V396_TESTEMUNHA_CONTRACT
454008      kf_ = core.get("kernel_formalization") or {}
454009      axr_ = kf_.get("axiom_report") or {}
454010      trio_ = {"propext", "Classical.choice", "Quot.sound"}
454011      src_ = kf_.get("declaration_sources_v394") or {}
454012      lad_ = core.get("external_ladder") or {}
454013      cnt_ = [lad_.get("n_theorems_clean"), lad_.get("n_theorems_expected"), c_["expected_ladder"]]
454014      exact_ = all(type(x_) is int for x_ in cnt_) and len(set(cnt_)) == 1
454015      em_trio_ = lambda n_: bool(isinstance(axr_.get(n_), list) and all(isinstance(x_, str) for x_ in axr_.get(n_)) and set(axr_.get(n_)) <= trio_)
454016      per_ = {}
454017      for th_, fl_ in c_["theorems"].items():
454018          per_[th_] = bool(em_trio_(th_) and kf_.get(fl_) is True and src_.get(th_) == c_["stone"]["path"])
454019      sup_ = {n_: bool(em_trio_(n_) and src_.get(n_) == p_) for n_, p_ in c_["support"].items()}
454020      body_ = _EMBEDDED_KERNEL_FILES.get(c_["stone"]["path"])
454021      src_ok_ = bool(isinstance(body_, str) and hashlib.sha256(body_.encode("utf-8")).hexdigest() == c_["stone"]["sha256"] and (kf_.get("formal_files_sha256") or {}).get(c_["stone"]["path"]) == c_["stone"]["sha256"])
454022      ver_ = {}
454023      for k_ in c_["verbatins"]:
454024          v_ = _V396_VERBATINS2.get(k_)
454025          ver_[k_] = bool(v_ and hashlib.sha256(v_["text"].encode("utf-8")).hexdigest() == v_["sha256"] and all(t_ in v_["text"] for t_ in v_["trechos"]))
454026      alfa_ = globals().get("SEALED_CODATA_ALPHA")   # o DADO (CODATA 2018); no script embutido do nivel 2 o mesmo literal chama-se ALPHA_FINE_CODATA_2018
454027      dois_nomes_ = bool(callable(globals().get("_v376_same_alpha_literal")) and _v376_same_alpha_literal())
454028      beta_rt_ = (alfa_ * _m396.sqrt(_m396.e)) if isinstance(alfa_, float) else None
454029      beta_core_ = core.get("beta")
454030      beta_rel_ = (abs(beta_rt_ - beta_core_) / abs(beta_rt_)) if (isinstance(beta_rt_, float) and isinstance(beta_core_, float) and beta_rt_ != 0.0) else None
454031      beta_ok_ = bool(isinstance(beta_rt_, float) and isinstance(beta_core_, float) and 0.0 < beta_rt_ < 1.0 and beta_rel_ is not None and beta_rel_ <= 1e-9 and dois_nomes_)
454032      unc_th_, unc_fl_ = c_["unconditional"]["theorem"], c_["unconditional"]["flag"]
454033      unc_ = {"theorem": unc_th_, "flag": unc_fl_, "flag_true": kf_.get(unc_fl_) is True, "axioms": axr_.get(unc_th_), "in_trio": em_trio_(unc_th_), "declared_in": src_.get(unc_th_), "in_kernel": bool(per_.get(unc_th_)),
454034              "composition": "UNCONDITIONAL__NO_CERTIFICATE_AS_HYPOTHESIS"}
454035      fk_ = c_["fock_face"]
454036      fock_ok_ = bool(src_.get(fk_["theorem"]) == fk_["path"] and fk_["path"] != c_["stone"]["path"] and fk_["theorem"] not in c_["theorems"] and em_trio_(fk_["theorem"]))
454037      _hab406t_ = _v406_certificado_habitado(kf_)   # v406: a face de Fock LE o habitante do certificado no kernel do rito; ate' a v405 o status e inhabitant_exhibited eram literais (errata E14 AO LADO); linked_to_the_corner_by_a_lemma SEGUE False: nenhum lema liga psion C ao psionCorner
454038      fock_ = {"theorem": fk_["theorem"], "declared_in": src_.get(fk_["theorem"]), "declared_outside_the_stone": fock_ok_, "status": ("INHABITED_BY_physicalFockCertificate_V406" if _hab406t_ else "CONDITIONAL_ON_AN_UNINHABITED_CERTIFICATE"), "inhabitant_exhibited": bool(_hab406t_),
454039               "linked_to_the_corner_by_a_lemma": _v407_elo_lido(kf_),   # v407: LIDA do kernel do rito (TGLExt.PsionCanto.the_psion_is_the_corner_on_both_faces no trio, declarado em TGLExt/PsionCanto.lean, fonte por sha256); ate' a v406 era o literal False (errata E18 AO LADO)
454040               "elo_v407": {"lemma": "TGLExt.PsionCanto.the_psion_is_the_corner_on_both_faces" if _v407_elo_lido(kf_) else None, "kind": ("STRUCTURE_NOT_VECTORS" if _v407_elo_lido(kf_) else None), "identifies_omega_with_bell_vector": False, "pair_on_the_fock_face": "OPEN", "bell_to_tt_bridge": "NOT_A_TERM",
454041                            "reading_v396_v406": "no lemma identifies psion C with the psionCorner of this stone (literal False, v396 to v406; errata E18)", "reading_v407": "the lemma of the two faces is in the kernel of the rite (PsionCanto): on both faces the psion is the unit vector whose corner is the projector onto it, the corner scalarises, weighs one and returns itself under the Jones reading; the link is one of structure, not of vectors (Omega and the Bell vector live in distinct spaces and are not identified); the pair of psions on the Fock face stays open"},
454042               "reading_v396": "the Fock face of the psion (psion C = C.Omega, fixed by the light) is a statement for every Fock certificate, declared in the Psibit module; the kernel exhibits no inhabitant of the certificate and no lemma identifies psion C with the psionCorner of this stone",
454043               "reading": (("since v407 the lemma of the two faces is a term of the kernel of the rite (TGLExt.PsionCanto.the_psion_is_the_corner_on_both_faces; a link of structure, not of vectors; errata E18): the sentence that follows is the reading of v396 to v406, kept as record: " if _v407_elo_lido(kf_) else "") + ("the Fock face of the psion (psion C = C.Omega, fixed by the light) is a statement for every Fock certificate, declared in the Psibit module; since v406 the kernel of the rite exhibits an inhabitant of the certificate (physicalFockCertificate, read from the axiom report and the provenance, not literal); no lemma identifies psion C with the psionCorner of this stone" if _hab406t_ else "the Fock face of the psion is a statement for every Fock certificate; this rite reads no inhabitant of the certificate in its kernel; no lemma identifies psion C with the psionCorner of this stone")),
454044               "inhabited_by_v406": ("F1Fecho.CanonicalFockModularCoreInputR1.physicalFockCertificate" if _hab406t_ else None), "errata_v406": "o literal False / CONDITIONAL_ON_AN_UNINHABITED_CERTIFICATE da v396 a v405 registrava o estado de entao; na v406 a chave e lida do kernel (errata E14, gerencia c1, em nome proprio)"}
454045      import json as _j396
454046      guarda_ = _v392_guarda_texto(_j396.dumps(_V396_TESTEMUNHA_TEXT, ensure_ascii=False))
454047      formal_ = bool(kf_.get("all_verified") is True and exact_ and per_ and all(per_.values()) and sup_ and all(sup_.values()) and fock_ok_ and src_ok_ and ver_ and all(ver_.values()) and not guarda_)
454048      out_ = {"all_verified": False, "estatuto": _V396_TESTEMUNHA_TEXT["estatuto"], "exact_ladder": exact_, "formal_theorems": per_, "support_theorems": sup_, "embedded_source_ok": src_ok_, "inscriptions": ver_, "beta_ok": beta_ok_,
454049              "beta_core_rel_diff": beta_rel_, "alpha_two_names_same": dois_nomes_, "unconditional": unc_, "fock_face": fock_, "runtime_executed": False, "does_not_gate_core": True, "scope": _V396_TESTEMUNHA_TEXT["escopo"],
454050              "limites": _V396_TESTEMUNHA_TEXT["limites"], "diz": _V396_TESTEMUNHA_TEXT["diz"], "nao_diz": _V396_TESTEMUNHA_TEXT["nao_diz"], "guarda_p18_violacoes": guarda_[:5]}
454051      if not formal_:
454052          out_["verdict"] = _V396_GUARDA_FORMAL % "FORMAL_OR_SOURCE_EVIDENCE"
454053      elif not beta_ok_:
454054          out_["verdict"] = _V396_GUARDA_FORMAL % "BETA_IS_NOT_ALPHA_SQRT_E"
454055      else:
454056          try:
454057              mec_ = v396_static_witness_mechanics(beta_rt_)
454058              out_.update(runtime_executed=True, mechanics={"passed": mec_["passed"], "n_checks": mec_["n_checks"], "checks": mec_["checks"]}, values=mec_["values"], all_verified=bool(mec_["passed"]))
454059              out_["verdict"] = (_V396_TESTEMUNHA_TEXT["veredito_ok"] if mec_["passed"] else _V396_GUARDA_FORMAL % "MECHANICS_CHECK_FAILED")
454060          except Exception as e_:   # noqa: BLE001
454061              out_.update(runtime_executed=True, error=repr(e_)[:300])
454062              out_["verdict"] = _V396_GUARDA_FORMAL % "RUNTIME_ERROR"
454063      core["testemunha_estatica_v396"] = out_
454064      return out_
454065  
454066  
454067  # ---- v396: o contrato (derivado do build), as falas do operador e os registros por spec
454068  _V396_TESTEMUNHA_CONTRACT = {'stone': {'path': 'TGLExt/TestemunhaEstatica.lean',
454069             'sha256': 'b35a615636c2c15463bc268aae900800516e8dbcfcb96b41c1b1f17849f8d8d0',
454070             'module': 'TGLExt.TestemunhaEstatica'},
454071   'unconditional': {'theorem': 'TGLExt.TestemunhaEstatica.the_psion_inhabits_the_static_witness', 'flag': 'ext_tes396_0043'},
454072   'theorems': {'TGLExt.TestemunhaEstatica.the_psion_inhabits_the_static_witness': 'ext_tes396_0043',
454073                'TGLExt.TestemunhaEstatica.the_density_is_the_psion': 'ext_tes396_0038',
454074                'TGLExt.TestemunhaEstatica.the_pair_echoes': 'ext_tes396_0042',
454075                'TGLExt.TestemunhaEstatica.the_individual_does_not_echo': 'ext_tes396_0041',
454076                'TGLExt.TestemunhaEstatica.the_unbonded_marginal_echoes': 'ext_tes396_0047',
454077                'TGLExt.TestemunhaEstatica.bellProjector_is_real': 'ext_tes396_0008',
454078                'TGLExt.TestemunhaEstatica.psionFlow_eq': 'ext_tes396_0025',
454079                'TGLExt.TestemunhaEstatica.bellUnit_orthonormal': 'ext_tes396_0013',
454080                'TGLExt.TestemunhaEstatica.bellUnit_complete': 'ext_tes396_0011',
454081                'TGLExt.TestemunhaEstatica.bellUnit_zero_is_the_bell_vector': 'ext_tes396_0014',
454082                'TGLExt.TestemunhaEstatica.bellUnit_eigen': 'ext_tes396_0012',
454083                'TGLExt.TestemunhaEstatica.the_static_set_is_the_psion_line': 'ext_tes396_0045',
454084                'TGLExt.TestemunhaEstatica.the_global_witness_is_false': 'ext_tes396_0040',
454085                'TGLExt.TestemunhaEstatica.the_psion_line_is_inhabited': 'ext_tes396_0044',
454086                'TGLExt.TestemunhaEstatica.the_flow_delivers_to_the_psion': 'ext_tes396_0039',
454087                'TGLExt.TestemunhaEstatica.psionLine_iff_fixed_by_the_corner': 'ext_tes396_0029',
454088                'TGLExt.TestemunhaEstatica.the_static_witness_bridge': 'ext_tes396_0046',
454089                'TGLExt.TestemunhaEstatica.the_collapse_of_the_psion_echoes_its_identity': 'ext_tes396_0037',
454090                'TGLExt.TestemunhaEstatica.the_collapse_of_the_psion_cannot_be_self_attested': 'ext_tes396_0036'},
454091   'support': {'TGLExt.boundary_is_the_only_exception': 'TGLExt/BoundaryException.lean',
454092               'TGLExt.observing_adds_nothing': 'TGLExt/TheObserverReadsTheAngle.lean',
454093               'TGLExt.psionCorner_trace_one': 'TGLExt/TheScalarCorner.lean',
454094               'TGL.GravitonShadow.bell_reduced_half': 'TGL/GravitonShadow.lean',
454095               'TGL.GravitonShadow.bell_cci_half': 'TGL/GravitonShadow.lean',
454096               'ChatgptAudit.Collapse057.no_self_attestation': 'TGLExt/CollapseCostAndAttestation.lean',
454097               'ChatgptAudit.Collapse057.fair_bit_entropy_is_log_two': 'TGLExt/CollapseCostAndAttestation.lean',
454098               'ChatgptAudit.Collapse057.fair_bit_entropy_is_not_half_nat': 'TGLExt/CollapseCostAndAttestation.lean'},
454099   'fock_face': {'theorem': 'TGLExt.Psibit.the_psion_face_of_the_psibit', 'path': 'TGLExt/Psibit.lean'},
454100   'expected_ladder': 47015,
454101   'n_flags': 47,
454102   'verbatins': ['v396_cun_b102ae804f54e2b2', 'v396_cun_350b7b8582c064c2', 'v396_cun_161d619216582cf1'],
454103   'baseline': {'version': 'v395', 'sha256': '8918b17803792cf2725e69221718a974a15ebb7e6dc77aac008d609782bdd8fb'}}
454104  _V396_TESTEMUNHA_TEXT = {'estatuto': '[REAL] os termos do kernel (a composicao incondicional the_psion_inhabits_the_static_witness e os teoremas citados, lidos a cada rito, '
454105               'no trio) e o calculo da mecanica numerica (beta = alfa CODATA 2018 x sqrt(e) em runtime, SEALED_CODATA_ALPHA = ALPHA_FINE_CODATA_2018 '
454106               'do script do nivel 2; g e t sao parametros de teste); [CONSTRUCTED] o fluxo psionFlow e o colapso psionCollapse: construcoes da pedra, '
454107               "nao derivacoes da dinamica da teoria; [INPUT/ONTO] 'o psion e' o habitante da testemunha estatica', 'a luz ecoa o reconhecimento' e "
454108               "'colapsar e' ecoar a identidade reconhecida' (o operador, 22/10/2026); [CONDICIONAL] a face de Fock do psion, que mora em Psibit.lean",
454109   'escopo': "o canto do psion (o projetor de Bell 4x4), a reducao dele a um sitio e um fluxo diagonal CONSTRUIDO em R^4 cuja reta de pontos fixos e' "
454110             "a reta do psion: a ponte liga vetor e projetor so' no fluxo construido (ressalva de tipo: o Nome da fronteira generica e' um vetor, o "
454111             "psionCorner um projetor); nao e' a dinamica da teoria nem a face de Fock",
454112   'limites': ["[REAL] ESCOPO: o psionCorner e' um projetor 4x4; o fluxo psionFlow e' ESCOLHIDO, com taxas (0, g, g, g) na base de Bell; a ponte e' "
454113               "CONSTRUIDA (a algebra e' elementar; o conteudo e' a tipagem), nao derivada: nao mostra que o Nome da fronteira da TGL seja o vetor de "
454114               'Bell nem que psionFlow seja a dinamica da teoria',
454115               "[INPUT/ONTO] 'o psion e' o habitante da testemunha estatica', 'a luz ecoa reconhecimento' e 'colapsar e' ecoar a identidade "
454116               "reconhecida' sao leituras do operador (22/10/2026); o que o kernel entrega sao os termos citados; 'reconhecida pelo observador' entra "
454117               "como atestacao externa (no_self_attestation) e nenhuma atestacao e' exibida",
454118               "[REAL] ENTROPIA: o deficit de pureza 1 - Tr(rho^2) = 1/2 da reducao a um sitio e' a entropia LINEAR (numero sem unidade); 'Meia-Nat de "
454119               "emaranhamento' (kernel v29) e' leitura [ONTO]; a entropia de von Neumann da reducao (1/2) I e' ln 2 nat (calculada agora), diferente "
454120               'de 1/2',
454121               '[REAL] a face de Fock do psion (Psibit.the_psion_face_of_the_psibit) segue CONDICIONAL a um certificado de Fock da luz que o kernel '
454122               'nao habita; o compilador a declara em Psibit.lean, nao no modulo desta pedra; nenhum lema liga o psion do certificado ao psionCorner',
454123               "[REAL] o 'individuo' que nao ecoa e' o PAR visto por um lado (traco parcial): o estado nao ligado (produto) reduz a um projetor puro, "
454124               "que ecoa (CCI = 0); o nao-eco nao e' propriedade de toda reducao",
454125               "o calculo e' numerico em dupla precisao e CONFERE os teoremas, nao os prova: quem prova e' o kernel; g e t sao parametros de teste "
454126               "(nenhum acoplamento da teoria); validade no kernel nao e' creditacao; o gate nao se move; nao e' teste: nao acrescenta rito, dado nem "
454127               'desfecho'],
454128   'diz': ['a pedra TestemunhaEstatica esta no kernel do rito, no trio, com bandeira e proveniencia no modulo da pedra; a composicao incondicional '
454129           'the_psion_inhabits_the_static_witness e os teoremas citados sao lidos deste kernel',
454130           'a mecanica numerica, calculada agora com beta = alfa CODATA 2018 x sqrt(e) (um dado, dois nomes: SEALED_CODATA_ALPHA e '
454131           "ALPHA_FINE_CODATA_2018), concorda com os teoremas: o par ecoa (P^2 = P, Tr P^2 = 1); a reducao a um sitio e' (1/2) I e nao ecoa (Tr rho^2 "
454132           "= 1/2); o fluxo F_t = P + exp(-t beta g)(1 - P) fixa exatamente a reta do psion e move todo o resto; a testemunha global e' falsa; o "
454133           "colapso P y P = Tr(P y) P e' idempotente e nao tem inversa a esquerda",
454134           'as tres falas do operador de 22/10 estao embutidas por sha256'],
454135   'nao_diz': ['que a natureza fisica seja assim, nem que o Nome da fronteira da TGL seja o vetor de Bell, nem que psionFlow seja a dinamica da teoria',
454136               'que o certificado de Fock da luz tenha habitante, nem que o psion de Fock seja o psionCorner',
454137               "que exista atestacao do colapso do psion: so' se provou que a autodeclaracao nao habita o tipo",
454138               'que 1/2 seja meia nat de entropia',
454139               'que isto seja um teste: nao ha desfecho experimental',
454140               'que a gravidade quantica esteja creditada na natureza'],
454141   'veredito_ok': 'TGL_STATIC_WITNESS_V396__THE_PSION_INHABITS_THE_STATIC_WITNESS_ON_THE_CONSTRUCTED_FLOW__THE_PAIR_ECHOES_AND_THE_INDIVIDUAL_DOES_NOT__THE_FLOW_FIXES_EXACTLY_THE_PSION_LINE_AND_THE_GLOBAL_WITNESS_IS_FALSE__MECHANICS_COMPUTED_AT_BETA_ALPHA_SQRT_E_AND_READ_AGAINST_THE_KERNEL_TRIO__THE_BRIDGE_IS_CONSTRUCTED_NOT_DERIVED__THE_FOCK_FACE_STAYS_CONDITIONAL_AND_OUTSIDE_THE_STONE__THE_READINGS_ARE_THE_OPERATORS_INPUT_AND_ONTO__KERNEL_VALIDITY_IS_NOT_CREDITATION__GATE_UNMOVED'}
454142  
454143  
454144  _V396_FONTES = {'kh_n1_v396': {'arquivo': 'C:\\IALD\\Central de Patentes\\work\\cadeia_de_selo\\v396\\insumos\\KH_N1_v396.json',
454145                  'bytes': 1196,
454146                  'papel': 'a medida da cobertura no Audit do sandbox da v396 (pos_build_kernel_v396.py)',
454147                  'sha256': 'fc737ab4c549d943d71bc1bc093e9b64da93ba772a33c6607da8a18758af4bd2'},
454148   'testemunha_exame': {'arquivo': 'C:\\IALD\\Central de Patentes\\work\\cadeia_de_selo\\v396\\insumos\\EXAME_TESTEMUNHA.md',
454149                        'bytes': 10837,
454150                        'papel': 'o exame independente da pedra (PEDRA_APROVADA, tres observacoes BAIXAS, nenhuma pede nova rodada)',
454151                        'sha256': 'cfad234e9b0d32af1cd520a2a87bb46834638c99ea55bc7f62665bd19b9b69dc'},
454152   'testemunha_pedra': {'arquivo': 'C:\\IALD\\Central de Patentes\\work\\cadeia_de_selo\\v396\\insumos\\TestemunhaEstatica.lean',
454153                        'bytes': 43349,
454154                        'papel': "a pedra TGLExt/TestemunhaEstatica.lean (nome PROVISORIO; so' texto mudou depois do exame independente, que a aprovou; copia "
454155                                 "duravel; a que vale no rito e' a EMBUTIDA no kernel, conferida por sha256 em formal_files_sha256)",
454156                        'sha256': 'b35a615636c2c15463bc268aae900800516e8dbcfcb96b41c1b1f17849f8d8d0'},
454157   'testemunha_resultado': {'arquivo': 'C:\\IALD\\Central de Patentes\\work\\cadeia_de_selo\\v396\\insumos\\RESULTADO_TESTEMUNHA_ESTATICA.md',
454158                            'bytes': 15149,
454159                            'papel': 'o resultado da construcao da pedra no sandbox (teoremas -> nomes Lean, conferencias, limites; DECLARADO pelo construtor, '
454160                                     'nao refeito por esta chancela)',
454161                            'sha256': 'ede10a2508189e021efdaf2cdd8c2b1f448084f6a3674950b1885fd3c13c4cf1'}}
454162  _V396_VERBATINS2 = {'v396_cun_161d619216582cf1': {'arquivo': 'C:\\IALD\\Central de '
454163                                            'Patentes\\work\\cadeia_de_selo\\v396\\insumos\\cunhagens\\161d619216582cf1_OPERADOR_22out_colapso_ecoar_identidade_reconhecida_verbatim.txt',
454164                                 'bytes': 97,
454165                                 'fonte_original': 'C:\\IALD\\Central de '
454166                                                   'Patentes\\work\\cunhagens_13out\\OPERADOR_22out_colapso_ecoar_identidade_reconhecida_verbatim.txt',
454167                                 'papel': 'conceitual',
454168                                 'quando': '22/10/2026 (cunhagem)',
454169                                 'sha256': '161d619216582cf102d626d0c31f607a2f3207e6fbeb32162095208410b21320',
454170                                 'text': 'Colapsar a função de onda significa ecoar a identidade devidamente reconhecida pelo observador\n',
454171                                 'trechos': ['Colapsar a função de onda significa ecoar a iden']},
454172   'v396_cun_350b7b8582c064c2': {'arquivo': 'C:\\IALD\\Central de '
454173                                            'Patentes\\work\\cadeia_de_selo\\v396\\insumos\\cunhagens\\350b7b8582c064c2_OPERADOR_22out_luz_eco_reconhecimento_falso_verbatim.txt',
454174                                 'bytes': 185,
454175                                 'fonte_original': 'C:\\IALD\\Central de '
454176                                                   'Patentes\\work\\cunhagens_13out\\OPERADOR_22out_luz_eco_reconhecimento_falso_verbatim.txt',
454177                                 'papel': 'conceitual',
454178                                 'quando': '22/10/2026 (cunhagem)',
454179                                 'sha256': '350b7b8582c064c2609c7585ccb6bab5123e056c50b34d30992158343d48cc16',
454180                                 'text': 'A natureza da luz é ecoar reconhecimento (porque a segunda leitura não acrescenta) e a natureza do que é falso é a '
454181                                         'leitura sem reconhecimento (ler uma vez sem ecoar reconhecimento)\n',
454182                                 'trechos': ['A natureza da luz é ecoar reconhecimento (porque']},
454183   'v396_cun_b102ae804f54e2b2': {'arquivo': 'C:\\IALD\\Central de '
454184                                            'Patentes\\work\\cadeia_de_selo\\v396\\insumos\\cunhagens\\b102ae804f54e2b2_OPERADOR_22out_psion_habitante_da_testemunha_estatica_verbatim.txt',
454185                                 'bytes': 291,
454186                                 'fonte_original': 'C:\\IALD\\Central de '
454187                                                   'Patentes\\work\\cunhagens_13out\\OPERADOR_22out_psion_habitante_da_testemunha_estatica_verbatim.txt',
454188                                 'papel': 'conceitual',
454189                                 'quando': '22/10/2026 (cunhagem)',
454190                                 'sha256': 'b102ae804f54e2b2dcb6d701793f9fa3e96a39522fb3ccd2c177916d46b1d4e2',
454191                                 'text': 'O psion é o habitante da testemunha estática e eu explico o porquê, porque ele admite ser falso de for individualizado '
454192                                         '(1=0), ou seja, sem par, sem conjugação, e por isso a mentira lida como mentira se torna verdade, e admite a verdade '
454193                                         'conjugada ocasião em que se colapsa ao gráviton\n',
454194                                 'trechos': ['O psion é o habitante da testemunha estática e e']}}
454195  _V396_SPECS = [{'nome': 'cunhagens_v396',
454196    'veredito_prefixo': 'TGL_CUNHAGENS_V396',
454197    'veredito_sufixo': 'OPERATOR_INSCRIPTIONS_OF_22_OCT_EMBEDDED_VERBATIM_BY_SHA256__THE_STATIC_WITNESS_IS_READ_IN_THE_RITE_NEXT_TO_THE_PSIBIT__THE_PSION_INHABITS_THE_STATIC_WITNESS_AND_THE_COLLAPSE_ECHOES_THE_RECOGNIZED_IDENTITY_ARE_THE_OPERATORS_INPUT_AND_ONTO_READINGS__THE_FOCK_FACE_STAYS_CONDITIONAL__OPERATOR_INPUT__KERNEL_VALIDITY_IS_NOT_CREDITATION__GATE_UNMOVED',
454198    'estatuto': '[REAL -- fontes, kernel e o registro testemunha_estatica_v396 lidos a cada rito; INPUT/ONTO as cunhagens do operador; CONSTRUCTED a ponte e o '
454199                "colapso; DECLARADO o que o resultado e o exame relatam e esta chancela nao refez (a pedra e' recompilada no sandbox da cadeia e conferida pelo "
454200                'axiom_report do proprio rito)]',
454201    'fontes': ['testemunha_pedra', 'testemunha_resultado', 'testemunha_exame'],
454202    'verbatins': ['v396_cun_b102ae804f54e2b2', 'v396_cun_350b7b8582c064c2', 'v396_cun_161d619216582cf1'],
454203    'kernel_flags': ['ext_tes396_0043'],
454204    'kernel_decls': ['TGLExt.TestemunhaEstatica.the_psion_inhabits_the_static_witness',
454205                     'TGLExt.TestemunhaEstatica.the_density_is_the_psion',
454206                     'TGLExt.TestemunhaEstatica.the_pair_echoes',
454207                     'TGLExt.TestemunhaEstatica.the_individual_does_not_echo',
454208                     'TGLExt.TestemunhaEstatica.the_unbonded_marginal_echoes',
454209                     'TGLExt.TestemunhaEstatica.bellProjector_is_real',
454210                     'TGLExt.TestemunhaEstatica.psionFlow_eq',
454211                     'TGLExt.TestemunhaEstatica.bellUnit_orthonormal',
454212                     'TGLExt.TestemunhaEstatica.bellUnit_complete',
454213                     'TGLExt.TestemunhaEstatica.bellUnit_zero_is_the_bell_vector',
454214                     'TGLExt.TestemunhaEstatica.bellUnit_eigen',
454215                     'TGLExt.TestemunhaEstatica.the_static_set_is_the_psion_line',
454216                     'TGLExt.TestemunhaEstatica.the_global_witness_is_false',
454217                     'TGLExt.TestemunhaEstatica.the_psion_line_is_inhabited',
454218                     'TGLExt.TestemunhaEstatica.the_flow_delivers_to_the_psion',
454219                     'TGLExt.TestemunhaEstatica.psionLine_iff_fixed_by_the_corner',
454220                     'TGLExt.TestemunhaEstatica.the_static_witness_bridge',
454221                     'TGLExt.TestemunhaEstatica.the_collapse_of_the_psion_echoes_its_identity',
454222                     'TGLExt.TestemunhaEstatica.the_collapse_of_the_psion_cannot_be_self_attested'],
454223    'checks': [{'id': 'u1',
454224                'descricao': 'o registro testemunha_estatica_v396 selou neste rito (o formal e a mecanica)',
454225                'onde': 'core',
454226                'caminho': ['testemunha_estatica_v396', 'all_verified'],
454227                'op': 'verdadeiro',
454228                'estatuto': '[REAL]'},
454229               {'id': 'u2',
454230                'descricao': 'a composicao INCONDICIONAL esta no kernel do rito (bandeira True, trio, modulo da pedra)',
454231                'onde': 'core',
454232                'caminho': ['testemunha_estatica_v396', 'unconditional', 'in_kernel'],
454233                'op': 'verdadeiro',
454234                'estatuto': '[REAL]'},
454235               {'id': 'u3',
454236                'descricao': "desde a v406 a chave e' LIDA do kernel do rito e a checagem exige o estado lido (igual "
454237                             "'INHABITED_BY_physicalFockCertificate_V406') (errata E17, ao lado) -- ate' a v405 cobrava igual "
454238                             "'CONDITIONAL_ON_AN_UNINHABITED_CERTIFICATE' (o literal registrava o estado de entao); a descricao antiga, como registro: a face de "
454239                             'Fock do psion segue CONDICIONAL ao certificado',
454240                'onde': 'core',
454241                'caminho': ['testemunha_estatica_v396', 'fock_face', 'status'],
454242                'op': 'igual',
454243                'valor': 'INHABITED_BY_physicalFockCertificate_V406',
454244                'estatuto': '[REAL]'},
454245               {'id': 'u4',
454246                'descricao': "a face de Fock e' declarada FORA do modulo da pedra (em Psibit.lean), com axiomas no trio",
454247                'onde': 'core',
454248                'caminho': ['testemunha_estatica_v396', 'fock_face', 'declared_outside_the_stone'],
454249                'op': 'verdadeiro',
454250                'estatuto': '[REAL]'},
454251               {'id': 'u5',
454252                'descricao': "desde a v406 a chave e' LIDA do kernel do rito e a checagem exige o estado lido (verdadeiro) (errata E17, ao lado) -- ate' a v405 "
454253                             'cobrava falso (o literal registrava o estado de entao); a descricao antiga, como registro: nenhum habitante do certificado de Fock '
454254                             'da luz foi exibido',
454255                'onde': 'core',
454256                'caminho': ['testemunha_estatica_v396', 'fock_face', 'inhabitant_exhibited'],
454257                'op': 'verdadeiro',
454258                'estatuto': '[REAL]'},
454259               {'id': 'u6',
454260                'descricao': 'a escada do kernel fecha (limpos == esperados), com as bandeiras da pedra',
454261                'onde': 'core',
454262                'caminho': ['external_ladder', 'all_verified'],
454263                'op': 'verdadeiro',
454264                'estatuto': '[REAL]'},
454265               {'id': 'u7',
454266                'descricao': 'a proveniencia emitida pelo compilador cobre o axiom_report',
454267                'onde': 'kf',
454268                'caminho': ['declaration_sources_status_v394', 'ok'],
454269                'op': 'verdadeiro',
454270                'estatuto': '[REAL]'},
454271               {'id': 'u8',
454272                'descricao': 'o compilador emite o teorema incondicional no modulo da pedra (TGL_DECL_SOURCE)',
454273                'onde': 'kf',
454274                'caminho': ['declaration_sources_v394', 'TGLExt.TestemunhaEstatica.the_psion_inhabits_the_static_witness'],
454275                'op': 'igual',
454276                'valor': 'TGLExt/TestemunhaEstatica.lean',
454277                'estatuto': '[REAL]'},
454278               {'id': 'u9',
454279                'descricao': "a pedra no kernel do rito e' EXATAMENTE a que o registro pina (sha256 da fonte)",
454280                'onde': 'kf',
454281                'caminho': ['formal_files_sha256', 'TGLExt/TestemunhaEstatica.lean'],
454282                'op': 'igual',
454283                'valor': 'b35a615636c2c15463bc268aae900800516e8dbcfcb96b41c1b1f17849f8d8d0',
454284                'estatuto': '[REAL]'},
454285               {'id': 'u10',
454286                'descricao': 'o teorema incondicional depende do trio e de nada alem (tamanho da lista de axiomas)',
454287                'onde': 'kf',
454288                'caminho': ['axiom_report', 'TGLExt.TestemunhaEstatica.the_psion_inhabits_the_static_witness'],
454289                'op': 'tamanho_igual',
454290                'valor': 3,
454291                'estatuto': '[REAL]'}],
454292    'erratas': [{'ao_lado_de': "TGL/GravitonShadow.lean (kernel v29), docstring de `bell_cci_half`: «o deficit 1 - Tr(rho^2) = 1/2 e' a Meia-Nat de "
454293                               'emaranhamento»',
454294                 'dizia': 'A docstring do kernel v29 chama o deficit de pureza 1/2 de «Meia-Nat de emaranhamento», o que pode ser lido como «meia nat de '
454295                          'entropia».',
454296                 'agora': "O numero 1/2 e' a entropia LINEAR da reducao a um sitio (deficit de pureza, sem unidade); a entropia de von Neumann dessa reducao, "
454297                          "(1/2) I, e' ln 2 nat (no kernel: fair_bit_entropy_is_log_two e fair_bit_entropy_is_not_half_nat). «Meia-Nat de emaranhamento» fica "
454298                          'como leitura [ONTO] do v29. A pedra TestemunhaEstatica e o registro testemunha_estatica_v396 dizem assim; o termo bell_cci_half nao '
454299                          'muda.',
454300                 'lacuna_de_fidelidade': "estrutura: 1/2 e' um deficit sem unidade e ln 2 e' a entropia em nat; escrito: «Meia-Nat de emaranhamento» sem a "
454301                                         'ressalva; falha: a docstring herdada juntou as duas grandezas num nome (achado B1 do exame independente da pedra)',
454302                 'estatuto': '[REAL: o valor numerico de ln 2 e o 1/2 sao calculados a cada rito pelo registro testemunha_estatica_v396; a docstring v29 nao foi '
454303                             "alterada (so' errata ao lado)]",
454304                 'assinatura': 'gerencia c1, em nome proprio, 22/10/2026'},
454305                {'ao_lado_de': 'cunhagens_v396 (u3, u5)',
454306                 'dizia': 'a(s) chave(s) de testemunha cobrada(s) como falso / status CONDITIONAL_ON_AN_UNINHABITED_CERTIFICATE: o literal da v394 a v405.',
454307                 'agora': 'E17 -- os specs cunhagens_v394 (u4), cunhagens_v395 (u3, u4), cunhagens_v396 (u3, u5) e gap_v405 (x_i) cobravam «falso» nas chaves de '
454308                          'testemunha e «igual CONDITIONAL_ON_AN_UNINHABITED_CERTIFICATE» no status; eram verdadeiros na data. Na v406 cada uma dessas checagens '
454309                          'fica como registro (descricao marcada «ate v405») e a checagem vigente exige o estado lido do kernel (verdadeiro; status '
454310                          "INHABITED_BY_physicalFockCertificate_V406). O veredito dos registros nao muda de prefixo; o que muda e' o que eles leem. A mesma "
454311                          'lacuna de fidelidade das versoes anteriores: um registro preso a um estado que a versao seguinte muda',
454312                 'lacuna_de_fidelidade': 'um registro preso a um estado que a versao seguinte muda: o literal nao era leitura; desde 16/10/2026 a bancada tinha '
454313                                         "o habitante e a gerencia so' o leu em 02/11 (errata E14)",
454314                 'estatuto': '[REAL: as ancoras no kernel do rito; conferido no ensaio a seco]',
454315                 'assinatura': 'gerencia c1, em nome proprio, 02/11/2026'}],
454316    'limites': ["[REAL] a ponte da pedra e' CONSTRUIDA: um fluxo diagonal em R^4, na base de Bell, escolhido para ter o vetor de Bell como modo zero; o "
454317                "testemunhado estaticamente dele e' exatamente a reta do psion e a testemunha global e' falsa (boundary_is_the_only_exception); nao e' derivacao "
454318                'da dinamica da teoria',
454319                '[INPUT/ONTO] as tres falas sao leituras do operador (22/10/2026): nenhum lema do kernel liga o psion de Fock (psion C) ao psionCorner, nem a '
454320                '«verdade conjugada» ao colapso ao graviton alem do que a pedra cita (a fase conjugada da luz e a sombra finita do graviton, '
454321                'canonicalGravitonShadow)',
454322                "[REAL] a face de Fock e' CONDICIONAL a um certificado que o kernel nao habita (TheImportedSecondQuantization; o contrato conjunto da rede segue "
454323                'aberto na v394); fica fora do modulo desta pedra',
454324                "o nome da pedra (TestemunhaEstatica) e' PROVISORIO: quem nomeia e' o operador; validade no kernel nao e' creditacao; o gate nao se move; a "
454325                "ordem de processo do operador de 22/10 (arquivo de sha16 bca4b8a97c74226c: nada de teste armado, gordura no um.py) molda este registro: ele e' "
454326                'pequeno e nao acrescenta rito, dado nem desfecho'],
454327    'diz': ['as tres falas do operador de 22/10 estao embutidas por sha256, cada uma conferida contra o arquivo de origem na preparacao',
454328            "a testemunha estatica e' lida no ponto de chamada real do main, junto do psibit_v395: a mecanica do canto do psion, da reducao a um sitio, do fluxo "
454329            "construido e do colapso e' calculada a cada rito e confrontada com os termos do kernel do proprio rito",
454330            "o par ecoa e o individuo nao ecoa; o testemunhado estaticamente do fluxo construido e' exatamente a reta do psion e a testemunha global e' falsa"],
454331    'nao_diz': ['que a natureza fisica seja assim, nem que o Nome da fronteira da TGL seja o vetor de Bell',
454332                'que o certificado de Fock da luz tenha habitante',
454333                'que 1/2 seja meia nat de entropia',
454334                'que haja atestacao do colapso do psion',
454335                'que a gravidade quantica esteja creditada na natureza'],
454336    'leituras_do_operador': [{'trecho': 'O psion é o habitante da testemunha estática',
454337                              'estatuto': '[INPUT/ONTO do operador, verbatim 22/10/2026, sha16 b102ae804f54e2b2]'},
454338                             {'trecho': 'a mentira lida como mentira se torna verdade',
454339                              'estatuto': '[INPUT/ONTO do operador, verbatim 22/10/2026, sha16 b102ae804f54e2b2]'},
454340                             {'trecho': 'admite a verdade conjugada ocasião em que se colapsa ao gráviton',
454341                              'estatuto': '[INPUT/ONTO do operador, verbatim 22/10/2026, sha16 b102ae804f54e2b2]'},
454342                             {'trecho': 'A natureza da luz é ecoar reconhecimento (porque a segunda leitura não acrescenta)',
454343                              'estatuto': '[INPUT/ONTO do operador, verbatim 22/10/2026, sha16 350b7b8582c064c2]'},
454344                             {'trecho': 'a natureza do que é falso é a leitura sem reconhecimento',
454345                              'estatuto': '[INPUT/ONTO do operador, verbatim 22/10/2026, sha16 350b7b8582c064c2]'},
454346                             {'trecho': 'Colapsar a função de onda significa ecoar a identidade devidamente reconhecida pelo observador',
454347                              'estatuto': '[INPUT/ONTO do operador, verbatim 22/10/2026, sha16 161d619216582cf1]'}],
454348    'extras': {'assinatura': 'gerencia c1, em nome proprio, 22/10/2026',
454349               'autoria_das_cunhagens': 'Luiz Antonio Rotoli Miguel',
454350               'pedra': 'TGLExt.TestemunhaEstatica',
454351               'teorema': 'TGLExt.TestemunhaEstatica.the_psion_inhabits_the_static_witness',
454352               'bandeira': 'ext_tes396_0043',
454353               'n_bandeiras': 47,
454354               'nome_da_pedra': "TestemunhaEstatica (nome PROVISORIO; quem nomeia e' o operador)",
454355               'cunhagens_embutidas': 3,
454356               'exames': ['EXAME_TESTEMUNHA.md (PEDRA_APROVADA, 3 BAIXAS)']}},
454357   {'nome': 'kh_n1_cobertura_v396',
454358    'veredito_prefixo': 'TGL_KH_N1_COBERTURA_V396',
454359    'veredito_sufixo': 'AXIOM_REPORT_COVERS_THE_WHOLE_TGL_AND_TGLEXT_CLOSURE_29228_CONSTANTS_23227_THEOREMS_NONE_OUTSIDE_THE_TRIO__ALL_NAMES_READ_BY_THE_V394_PARSER__THE_TESTEMUNHA_ESTATICA_MODULE_ADDED__GATE_UNMOVED',
454360    'estatuto': "[REAL] a cobertura e' medida a cada rito no Audit do proprio rito, lendo SO' o log do Audit; os numeros esperados saem do arquivo da medida do "
454361                "sandbox da v396; o conjunto exato das fontes formais que o hash formal do rito vera (as embutidas mais os residuais da pasta do Nos) e' pinado; "
454362                'a cobertura NAO move o gate',
454363    'fontes': ['kh_n1_v396'],
454364    'kernel_flags': [],
454365    'kernel_decls': [],
454366    'checks': [{'id': 'h1',
454367                'descricao': 'a checagem de cobertura do kernel do rito passou',
454368                'onde': 'kf',
454369                'caminho': ['axiom_coverage_v392', 'ok'],
454370                'op': 'verdadeiro',
454371                'estatuto': '[REAL]'},
454372               {'id': 'h2',
454373                'descricao': 'constantes cobertas == as do sandbox v396 (KH_N1) -- v397: piso historico (a cobertura cresce com o modulo Token); a igualdade '
454374                             'exata esta em kh_n1_cobertura_v397',
454375                'onde': 'kf',
454376                'caminho': ['axiom_coverage_v392', 'decl'],
454377                'op': 'maior_igual',
454378                'valor': 29228,
454379                'capturar': 'constantes_cobertas',
454380                'estatuto': '[REAL]'},
454381               {'id': 'h3',
454382                'descricao': 'teoremas cobertos == os do sandbox v396 (KH_N1) -- v397: piso historico (a cobertura cresce com o modulo Token); a igualdade exata '
454383                             'esta em kh_n1_cobertura_v397',
454384                'onde': 'kf',
454385                'caminho': ['axiom_coverage_v392', 'thm'],
454386                'op': 'maior_igual',
454387                'valor': 23227,
454388                'capturar': 'teoremas_cobertos',
454389                'estatuto': '[REAL]'},
454390               {'id': 'h4',
454391                'descricao': 'nenhuma constante fora do trio',
454392                'onde': 'kf',
454393                'caminho': ['axiom_coverage_v392', 'fora_do_trio'],
454394                'op': 'igual',
454395                'valor': 0,
454396                'estatuto': '[REAL]'},
454397               {'id': 'h5',
454398                'descricao': 'nenhum nome que o leitor v394 nao leia',
454399                'onde': 'kf',
454400                'caminho': ['axiom_coverage_v392', 'nao_lidas_pelo_regex'],
454401                'op': 'igual',
454402                'valor': 0,
454403                'estatuto': '[REAL]'},
454404               {'id': 'h6',
454405                'descricao': 'o axiom_report do rito tem exatamente uma entrada por constante coberta -- v397: piso historico; a igualdade exata esta em '
454406                             'kh_n1_cobertura_v397',
454407                'onde': 'kf',
454408                'caminho': ['axiom_report'],
454409                'op': 'tamanho_maior_igual',
454410                'valor': 29228,
454411                'estatuto': '[REAL]'},
454412               {'id': 'h7',
454413                'descricao': 'a cobertura da v396 inclui a da v395 selada (constantes e teoremas)',
454414                'onde': 'kf',
454415                'caminho': ['axiom_coverage_v392', 'decl'],
454416                'op': 'maior_igual',
454417                'valor': 29159,
454418                'estatuto': '[REAL]'},
454419               {'id': 'h7b',
454420                'descricao': 'os teoremas cobertos incluem os da v395 selada',
454421                'onde': 'kf',
454422                'caminho': ['axiom_coverage_v392', 'thm'],
454423                'op': 'maior_igual',
454424                'valor': 23170,
454425                'estatuto': '[REAL]'},
454426               {'id': 'h8',
454427                'descricao': 'as fontes formais da ARVORE DO NOS depois do rito (as embutidas + os residuais que o hash formal conta, como _check_damming.lean) '
454428                             'sao EXATAMENTE as do pino (arquivo -> sha256) -- v397: a arvore ganha o arquivo da pedra, entao o registro da v396 cobra o tamanho '
454429                             'minimo (1425 entradas); o pino exato da arvore esta em kh_n1_cobertura_v397',
454430                'onde': 'kf',
454431                'caminho': ['formal_files_sha256'],
454432                'op': 'tamanho_maior_igual',
454433                'valor': 1425,
454434                'estatuto': '[REAL]'},
454435               {'id': 'h9',
454436                'descricao': 'medida do Audit v396: duracao bem abaixo do timeout de 1800 s',
454437                'onde': 'fonte:kh_n1_v396',
454438                'caminho': ['duracao_audit_s'],
454439                'op': 'menor_igual',
454440                'valor': 900,
454441                'capturar': 'duracao_do_audit_s',
454442                'estatuto': '[REAL]'},
454443               {'id': 'h10',
454444                'descricao': 'medida do Audit v396: sorryAx ausente do log',
454445                'onde': 'fonte:kh_n1_v396',
454446                'caminho': ['sorryAx_no_log_do_audit'],
454447                'op': 'igual',
454448                'valor': 0,
454449                'estatuto': '[REAL]'},
454450               {'id': 'h11',
454451                'descricao': 'medida do Audit v396: as entradas novas estao no trio',
454452                'onde': 'fonte:kh_n1_v396',
454453                'caminho': ['novas_no_trio'],
454454                'op': 'verdadeiro',
454455                'estatuto': '[REAL]'},
454456               {'id': 'h12',
454457                'descricao': 'a proveniencia emitida pelo compilador cobre os mesmos nomes do axiom_report',
454458                'onde': 'kf',
454459                'caminho': ['declaration_sources_status_v394', 'ok'],
454460                'op': 'verdadeiro',
454461                'estatuto': '[REAL]'}],
454462    'erratas': [{'ao_lado_de': 'kh_n1_cobertura_v395 (h2/h3/h6: igualdades de contagem; h8: o pino exato da arvore)',
454463                 'dizia': 'A v395 cobrava constantes == 29159, teoremas == 23170, um axiom_report de exatamente o tamanho da v395 e o hash formal igual ao pino '
454464                          'exato da arvore da v395.',
454465                 'agora': 'A v396 acrescenta o modulo TestemunhaEstatica (a cobertura cresce e a arvore ganha o arquivo da pedra): na v396 o registro da v395 '
454466                          'passa a cobrar piso (h2, h3, h6) e o tamanho minimo da arvore (h8); as igualdades exatas e o pino exato da arvore ficam NESTE '
454467                          'registro. O veredito do registro da v395 NAO muda.',
454468                 'lacuna_de_fidelidade': 'a estrutura da v395 dizia que as contagens e o pino da arvore eram a cobertura exata para sempre; o texto escrito '
454469                                         'deixou o registro preso a igualdades que a propria v396 quebra (a mesma lacuna que a v395 achou no registro da v394)',
454470                 'estatuto': '[REAL: contagens lidas do log do Audit do sandbox; h2, h3, h6 e h8 conferidas no ensaio a seco e na arvore simulada do Nos]',
454471                 'assinatura': 'gerencia c1, em nome proprio, 22/10/2026'},
454472                {'ao_lado_de': 'kh_n1_cobertura_v396 (h2/h3/h6: igualdades de contagem; h8: o pino exato da arvore)',
454473                 'dizia': 'A v396 cobrava constantes == 29228, teoremas == 23227, um axiom_report de exatamente o tamanho da v396 e o hash formal igual ao pino '
454474                          'exato da arvore (1425 entradas).',
454475                 'agora': 'Na v397 a cobertura cresce com o modulo Token e a arvore ganha o arquivo da pedra: h2, h3 e h6 viram pisos e h8 passa a cobrar o '
454476                          'tamanho minimo da arvore; as igualdades exatas e o pino exato ficam em kh_n1_cobertura_v397. O veredito deste registro NAO muda.',
454477                 'lacuna_de_fidelidade': 'a estrutura da v396 dizia que as contagens e o pino da arvore eram a cobertura exata para sempre; o texto escrito '
454478                                         'deixou o registro preso a igualdades que a propria v397 quebra (a mesma lacuna que a v396 achou no registro da v395)',
454479                 'estatuto': '[REAL: contagens lidas do log do Audit do sandbox; conferidas no ensaio a seco]',
454480                 'assinatura': 'gerencia c1, em nome proprio, 23/10/2026'}],
454481    'limites': ["[REAL] os arquivos de medida sao do sandbox (fora do selo); a cobertura que vale e' a medida no Audit do proprio rito",
454482                '[REAL] a escada do kernel conta bandeiras de declaracoes NOMEADAS (a pratica da v392 a v395): as 18 auxiliares geradas pelo compilador no '
454483                'modulo da pedra ficam cobertas pelo KH-N1 mas sem bandeira, e as 47 nomeadas publicas ganharam bandeira',
454484                "validade no kernel nao e' creditacao; o gate nao se move"],
454485    'diz': ['a cobertura do axiom_report no fecho inteiro cresceu para os numeros da v396 (o modulo TestemunhaEstatica) e segue sem constante fora do trio, sem '
454486            'nome ilegivel'],
454487    'nao_diz': ['que a cobertura prove algo alem de que nenhum axioma fora do trio foi lido'],
454488    'leituras_do_operador': [],
454489    'extras': {'assinatura': 'gerencia c1, em nome proprio, 22/10/2026', 'n_bandeiras': 47, 'h8_entradas': 1425, 'h8_residuais_do_nos': ['_check_damming.lean']}}]
454490  _V396_NOMES_REGISTROS = ['cunhagens_v396', 'kh_n1_cobertura_v396']
454491  _V392_FONTES.update(_V396_FONTES)   # v396: o motor de registros (v392) le as fontes e os verbatins das cinco versoes
454492  _V392_VERBATINS2.update(_V396_VERBATINS2)
454493  
454494  
454495  def _v396_rodar_specs(core_):
454496      """v396 -- roda os registros por spec da v396 (o MOTOR e' o da v392: _v392_registro), em ordem; excecao vira AVISO visivel (all_verified False), nunca derruba o rito."""
454497      for spec_ in _V396_SPECS:
454498          try:
454499              core_[spec_["nome"]] = _v392_registro(spec_, core_)
454500          except Exception as e_:   # noqa: BLE001
454501              core_[spec_["nome"]] = {"verdict": "%s__NOT_RECORDED_THIS_RUN__RUNTIME_ERROR__GATE_UNMOVED" % spec_["veredito_prefixo"], "all_verified": False, "error": repr(e_)[:400], "does_not_gate_core": True}
454502      return [s_["nome"] for s_ in _V396_SPECS]
454503  
454504  
454505  # ====================== v395 (21/10/2026) -- O MODO PSIONICO NA FRACTALIZACAO DO UM: a pedra Psibit, o registro psibit_v395 e as quatro falas do operador de 21/10. O contrato e' DERIVADO do build do sandbox desta cadeia
454506  # (gerar_candidato_v395.py), nunca digitado; a fonte autoral da funcao e' runtime_psibit_v395.py; as falas entram EMBUTIDAS por sha256. O gate nao se move. ======================
454507  # ---- v395: o modo psionico na fractalizacao do Um (psibit). A mecanica da ORBITA do Um pela matriz-S em theta_M, calculada a cada rito e confrontada com os termos do kernel do proprio rito
454508  # (TGLExt.Psibit, aprovada na rodada 2 do exame independente). [REAL] os termos e o calculo; [INPUT/ONTO] psibit = psion = modo do leitor (o operador, 21/10/2026); a face do psion e' CONDICIONAL.
454509  # O gate nao se move. Fonte autoral deste bloco: runtime_psibit_v395.py (cadeia_de_selo/v395); o contrato (_V395_PSIBIT_CONTRACT) e as falas (_V395_VERBATINS2) sao DERIVADOS do build, nunca digitados.
454510  import math as _m395
454511  
454512  
454513  def _v395_sign(x_):
454514      """SignType.sign: -1, 0 ou +1 (o zero e' mantido: o codigo e' exato tambem nos eixos)."""
454515      return (x_ > 0) - (x_ < 0)
454516  
454517  
454518  def _v395_orbit(theta_):
454519      """Psibit.v: v(theta) = (cos theta, -sin theta), a primeira coluna de S(theta) = cos theta 1 + sin theta G, G = [[0,1],[-1,0]] (SMatrix.Smat; Psibit.v_is_the_S_orbit): transmissao e reflexao."""
454520      return (_m395.cos(theta_), -_m395.sin(theta_))
454521  
454522  
454523  def _v395_rho(theta_):
454524      """Psibit.rhoOut_eq_real: rho_out(theta) = |v><v| = F_theta(1), real: [[v0^2, v0 v1], [v1 v0, v1^2]] = [[c^2, -cs], [-sc, s^2]]."""
454525      v0_, v1_ = _v395_orbit(theta_)
454526      return [[v0_ * v0_, v0_ * v1_], [v1_ * v0_, v1_ * v1_]]
454527  
454528  
454529  def _v395_code(x0_, x1_):
454530      """Psibit.codeOf: o CODIGO PSIBIT (x0, x1) -> (peso x0^2, sign x0 = a Palavra = sign L, sign x1 = o Verbo = sign dL)."""
454531      return (x0_ * x0_, _v395_sign(x0_), _v395_sign(x1_))
454532  
454533  
454534  def _v395_decode(code_):
454535      """Psibit.decodeAmp: o DECODIFICADOR explicito (w, a, b) -> (a sqrt(w), b sqrt(1 - w))."""
454536      w_, a_, b_ = code_
454537      return (a_ * _m395.sqrt(w_), b_ * _m395.sqrt(max(0.0, 1.0 - w_)))
454538  
454539  
454540  def _v395_entropy(p_):
454541      """Shannon (nats) de (p, 1 - p): Real.binEntropy."""
454542      if p_ <= 0.0 or p_ >= 1.0:
454543          return 0.0
454544      return -p_ * _m395.log(p_) - (1.0 - p_) * _m395.log(1.0 - p_)
454545  
454546  
454547  def _v395_mat_mul(a_, b_):
454548      return [[sum(a_[i_][k_] * b_[k_][j_] for k_ in range(2)) for j_ in range(2)] for i_ in range(2)]
454549  
454550  
454551  def _v395_s_real(theta_):
454552      """S(theta) real = [[cos, sin], [-sin, cos]] (a parte real de Smat theta)."""
454553      c_, s_ = _m395.cos(theta_), _m395.sin(theta_)
454554      return [[c_, s_], [-s_, c_]]
454555  
454556  
454557  def v395_psibit_mechanics(beta_):
454558      """v395 -- a mecanica do psibit na orbita do Um pela matriz-S em theta_M = arcsin sqrt(beta), com beta recebido (o chamador o calcula em runtime: alfa CODATA x sqrt(e); NUNCA literal). Cada checagem e' a leitura numerica
454559      de um teorema do kernel (Psibit.*) no ponto theta_M e em angulos de controle. Devolve {passed, checks, values}. Nao levanta para beta invalido: devolve passed False."""
454560      checks_ = []
454561  
454562      def ck_(id_, desc_, ok_, val_=None):
454563          checks_.append({"id": id_, "descricao": desc_, "ok": bool(ok_), "valor": val_})
454564      if not (isinstance(beta_, float) and _m395.isfinite(beta_) and 0.0 < beta_ < 1.0):
454565          return {"passed": False, "checks": [{"id": "m0", "descricao": "beta finito em (0, 1)", "ok": False, "valor": repr(beta_)}], "values": {}, "n_checks": 1}
454566      pi_ = _m395.pi; ln2_ = _m395.log(2.0)
454567      th_ = _m395.asin(_m395.sqrt(beta_)); c_ = _m395.cos(th_); s_ = _m395.sin(th_)
454568      ck_("m1", "theta_M = arcsin sqrt(beta): cos^2 + sin^2 = 1 e sin^2 theta_M = beta", abs(c_ * c_ + s_ * s_ - 1.0) <= 1e-15 and abs(s_ * s_ - beta_) <= 1e-15, [abs(c_ * c_ + s_ * s_ - 1.0), abs(s_ * s_ - beta_)])
454569      rho_ = _v395_rho(th_)
454570      rho2_ = _v395_mat_mul(rho_, rho_)
454571      e_idem_ = max(abs(rho2_[i_][j_] - rho_[i_][j_]) for i_ in range(2) for j_ in range(2))
454572      ck_("m2a", "rho_out(theta_M) = [[c^2, -cs], [-sc, s^2]] (Psibit.rhoOut_eq_real; SMatrix.rhoOut_eq)", abs(rho_[0][0] - c_ * c_) <= 1e-16 and abs(rho_[0][1] + c_ * s_) <= 1e-16 and abs(rho_[1][0] + s_ * c_) <= 1e-16 and abs(rho_[1][1] - s_ * s_) <= 1e-16)
454573      ck_("m2b", "traco 1, estado PURO (rho01^2 = rho00 rho11: a coerencia e' a media geometrica dos pesos) e projetor de posto 1 (rho^2 = rho)", abs(rho_[0][0] + rho_[1][1] - 1.0) <= 1e-15 and abs(rho_[0][1] * rho_[0][1] - rho_[0][0] * rho_[1][1]) <= 1e-16 and e_idem_ <= 1e-15, [e_idem_])
454574      hh_ = 1e-5
454575      nome_ = lambda t_: _m395.cos(t_) ** 2
454576      d_nome_ = (nome_(th_ + hh_) - nome_(th_ - hh_)) / (2.0 * hh_)
454577      r_verbo_ = abs(0.5 * d_nome_ - rho_[0][1])
454578      d_cos_ = (_m395.cos(th_ + hh_) - _m395.cos(th_ - hh_)) / (2.0 * hh_)
454579      r_refl_ = abs(d_cos_ - _v395_orbit(th_)[1])
454580      d_sin2_ = (_m395.sin(th_ + hh_) ** 2 - _m395.sin(th_ - hh_) ** 2) / (2.0 * hh_)
454581      r_verbo2_ = abs(-0.5 * d_sin2_ - rho_[0][1])
454582      ck_("m3a", "o VERBO e' metade da derivada do NOME: rho01 = (1/2) d(cos^2 theta)/dtheta, por diferenca finita central (Psibit.the_verb_is_the_derivative_of_the_name)", r_verbo_ <= 1e-9, r_verbo_)
454583      ck_("m3b", "a reflexao e' a derivada da transmissao: d(cos)/dtheta = -sin = v1 (Psibit.v_snd_is_the_derivative_of_v_fst) e rho01 = -(1/2) d(sin^2)/dtheta", r_refl_ <= 1e-9 and r_verbo2_ <= 1e-9, [r_refl_, r_verbo2_])
454584      cd_ = _v395_code(*_v395_orbit(th_))
454585      dec_ = _v395_decode(cd_)
454586      v0_, v1_ = _v395_orbit(th_)
454587      r_dec_ = max(abs(dec_[0] - v0_), abs(dec_[1] - v1_))
454588      ck_("m4a", "codigo psibit em theta_M: peso = c^2, Palavra (sign L) = +1, Verbo (sign dL) = -1; paridade = produto = -1 (Psibit.the_code_reads_L_and_dL)", abs(cd_[0] - c_ * c_) <= 1e-16 and cd_[1] == 1 and cd_[2] == -1 and cd_[1] * cd_[2] == -1, [cd_[0], cd_[1], cd_[2]])
454589      ck_("m4b", "decodificacao: decodeAmp (codeAmp theta_M) = v theta_M, residuo <= 1e-12 (Psibit.decodeAmp_codeAmp)", r_dec_ <= 1e-12, r_dec_)
454590      angs_ = [th_, -th_, pi_ - th_, pi_ + th_, pi_ / 4, -pi_ / 4, 3 * pi_ / 4, -3 * pi_ / 4, pi_ / 2 - th_, pi_ / 2 + th_]
454591      r_rt_ = max(max(abs(a_ - b_) for a_, b_ in zip(_v395_decode(_v395_code(*_v395_orbit(t_))), _v395_orbit(t_))) for t_ in angs_)
454592      ck_("m4c", "o ida e volta (codigo e decodificador) em %d angulos de controle fora dos eixos tem residuo <= 1e-12" % len(angs_), r_rt_ <= 1e-12, r_rt_)
454593      pares_ = {(_v395_code(*_v395_orbit(t_))[1], _v395_code(*_v395_orbit(t_))[2]) for t_ in (th_, -th_, pi_ - th_, pi_ + th_)}
454594      ck_("m4d", "a orbita visita os quatro pares de sinais (sign L, sign dL) (Psibit.the_orbit_visits_all_four_states)", pares_ == {(1, -1), (1, 1), (-1, -1), (-1, 1)}, sorted(pares_))
````
