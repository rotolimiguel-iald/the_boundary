<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v421 -->
# `um.py` — edição de leitura, parte 490 de 542 · reading edition, part 490 of 542

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 84.107.091 bytes, sha256 `04474f40a56010b61a8b5bf628b93c9e6d2538a9aa89304d63357fa587413451` (selo v421)
- esta parte · this part: linhas 448.664 a 449.324 do um.py; bytes [80102797, 80178103) da fonte (o original exato desta faixa: `curl -L -r 80102797-80178102 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: `_V403_NOMES_REGISTROS` (l. 448.714), `_v403_rodar_specs` (l. 448.719), `_v402_close` (l. 448.740), `v402_ponte_mechanics` (l. 448.744), `v402_queda_mechanics` (l. 448.795), `v402_esperanca_mechanics` (l. 448.850), `_v402_formal` (l. 448.904), `_V402_RECUSA` (l. 448.938), `_v402_registro` (l. 448.941), `ponte_da_escala_dual_v402` (l. 448.966), `queda_sem_geometria_v402` (l. 448.972), `esperanca_condicional_v402` (l. 448.978) e mais 2
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0489.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0491.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0490.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
448664               {'id': 'h10',
448665                'descricao': 'medida do Audit v403: sorryAx ausente do log',
448666                'onde': 'fonte:kh_n1_v403',
448667                'caminho': ['sorryAx_no_log_do_audit'],
448668                'op': 'igual',
448669                'valor': 0,
448670                'estatuto': '[REAL]'},
448671               {'id': 'h11',
448672                'descricao': 'medida do Audit v403: as entradas novas estao no trio',
448673                'onde': 'fonte:kh_n1_v403',
448674                'caminho': ['novas_no_trio'],
448675                'op': 'verdadeiro',
448676                'estatuto': '[REAL]'},
448677               {'id': 'h12',
448678                'descricao': 'a proveniencia emitida pelo compilador cobre os mesmos nomes do axiom_report',
448679                'onde': 'kf',
448680                'caminho': ['declaration_sources_status_v394', 'ok'],
448681                'op': 'verdadeiro',
448682                'estatuto': '[REAL]'}],
448683    'erratas': [{'ao_lado_de': 'kh_n1_cobertura_v402 (h2/h3/h6: igualdades de contagem; h8: o pino exato da arvore)',
448684                 'dizia': 'A v402 cobrava constantes == 29464, teoremas == 23412, um axiom_report de exatamente o tamanho da v402 e o hash formal igual ao pino '
448685                          'exato da arvore da v402.',
448686                 'agora': 'A v403 acrescenta os modulos Caminho, Vida e VerdadeAdendo (a cobertura cresce e a arvore ganha os arquivos das pedras): na v403 o '
448687                          'registro da v402 passa a cobrar piso (h2, h3, h6) e o tamanho minimo da arvore (h8); as igualdades exatas e o pino exato da arvore '
448688                          'ficam NESTE registro. O veredito do registro da v402 NAO muda.',
448689                 'lacuna_de_fidelidade': 'a estrutura da v402 dizia que as contagens e o pino da arvore eram a cobertura exata para sempre; o texto escrito '
448690                                         'deixou o registro preso a igualdades que a propria v403 quebra (a mesma lacuna que a v402 achou no registro da v401, a '
448691                                         'v401 no da v399 e a v399 no da v398)',
448692                 'estatuto': '[REAL: contagens lidas do log do Audit do sandbox; h2, h3, h6 e h8 conferidas no ensaio a seco e na arvore simulada do Nos]',
448693                 'assinatura': 'gerencia c1, em nome proprio, 27/10/2026'},
448694                {'ao_lado_de': 'kh_n1_cobertura_v403 (h2/h3/h6: igualdades de contagem; h8: o pino exato da arvore)',
448695                 'dizia': 'A v403 cobrava constantes == 29469, teoremas == 23417, um axiom_report de exatamente o tamanho da v403 e o hash formal igual ao pino '
448696                          'exato da arvore (1436 entradas).',
448697                 'agora': 'Na v404 a cobertura cresce com os modulos ProjecaoTransversalDaMeiaNat e Jo8v32 e a arvore ganha os arquivos das pedras: h2, h3 e h6 '
448698                          'viram pisos e h8 passa a cobrar o tamanho minimo da arvore; as igualdades exatas e o pino exato ficam em kh_n1_cobertura_v404. O '
448699                          'veredito deste registro NAO muda.',
448700                 'lacuna_de_fidelidade': 'a estrutura da v403 dizia que as contagens e o pino da arvore eram a cobertura exata para sempre; o texto escrito '
448701                                         'deixou o registro preso a igualdades que a propria v404 quebra (a mesma lacuna que a v403 achou no registro da v402, a '
448702                                         'v402 no da v401 e a v401 no da v399)',
448703                 'estatuto': '[REAL: contagens lidas do log do Audit do sandbox]',
448704                 'assinatura': 'gerencia c1, em nome proprio, 28/10/2026'}],
448705    'limites': ["[REAL] os arquivos de medida sao do sandbox (fora do selo); a cobertura que vale e' a medida no Audit do proprio rito",
448706                '[REAL] a escada do kernel conta bandeiras de declaracoes NOMEADAS (a pratica da v392 a v402): as 0 auxiliares geradas pelo compilador nos '
448707                'modulos das pedras ficam cobertas pelo KH-N1 mas sem bandeira, e as 5 nomeadas publicas ganharam bandeira',
448708                "validade no kernel nao e' creditacao; o gate nao se move"],
448709    'diz': ['a cobertura do axiom_report no fecho inteiro cresceu para os numeros da v403 (os tres modulos novos) e segue sem constante fora do trio, sem nome '
448710            'ilegivel'],
448711    'nao_diz': ['que a cobertura prove algo alem de que nenhum axioma fora do trio foi lido'],
448712    'leituras_do_operador': [],
448713    'extras': {'assinatura': 'gerencia c1, em nome proprio, 27/10/2026', 'n_bandeiras': 5, 'h8_entradas': 1436, 'h8_residuais_do_nos': ['_check_damming.lean']}}]
448714  _V403_NOMES_REGISTROS = ['cunhagens_v403', 'kh_n1_cobertura_v403']
448715  _V392_FONTES.update(_V403_FONTES)   # v403: o motor de registros (v392) le as fontes e os verbatins das onze versoes
448716  _V392_VERBATINS2.update(_V403_VERBATINS2)
448717  
448718  
448719  def _v403_rodar_specs(core_):
448720      """v403 -- roda os registros por spec da v403 (o MOTOR e' o da v392: _v392_registro), em ordem; excecao vira AVISO visivel (all_verified False), nunca derruba o rito. Os registros caminho_v403, vida_v403, verdade_adendo_v403 e bandeiras_do_gate_v403 NAO entram aqui: rodam no main, depois da esperanca condicional."""
448721      for spec_ in _V403_SPECS:
448722          try:
448723              core_[spec_["nome"]] = _v392_registro(spec_, core_)
448724          except Exception as e_:   # noqa: BLE001
448725              core_[spec_["nome"]] = {"verdict": "%s__NOT_RECORDED_THIS_RUN__RUNTIME_ERROR__GATE_UNMOVED" % spec_["veredito_prefixo"], "all_verified": False, "error": repr(e_)[:400], "does_not_gate_core": True}
448726      return [s_["nome"] for s_ in _V403_SPECS]
448727  
448728  
448729  # ====================== v402 (26/10/2026) -- A PONTE DA ESCALA DUAL, A QUEDA SEM GEOMETRIA E A ESPERANCA CONDICIONAL: as tres pedras (PonteDaEscalaDual do Codex, ORDEM 025; QuedaSemGeometria; EsperancaCondicional; nomes provisorios), os registros ponte_da_escala_dual_v402, queda_sem_geometria_v402 e esperanca_condicional_v402 (com FUNCAO, lidos no ponto do rito depois da falsidade da inercia), as tres inscricoes de 26/10, as decisoes da gerencia e os registros por spec cunhagens_v402 e kh_n1_cobertura_v402.
448730  # A ponte entra com as erratas E1 a E4 ao lado (a forma literal de H_tau e' REFUTADA no kernel; H_BW, H_cal, H3, a assinatura e rank c = 4 seguem NOMEADAS). Os contratos (_V402_CONTRACTS) e as inscricoes (_V402_VERBATINS2) sao DERIVADOS do build e dos arquivos, nunca digitados. O gate nao se move.
448731  # ---- v402: A PONTE DA ESCALA DUAL, A QUEDA SEM GEOMETRIA E A ESPERANCA CONDICIONAL. TRES registros PEQUENOS, com FUNCAO, lidos no ponto real do main, logo depois da falsidade_da_inercia_v401: cada um LE do kernel do PROPRIO rito a composicao da sua pedra
448732  # (bandeira True, trio, proveniencia no modulo da pedra), os teoremas do contrato e os termos antigos que ela cita, a fonte da pedra por sha256, as inscricoes de 26/10 por sha256 e um TEXTO-CONTEXTO do kernel embutido, e CALCULA, com beta = alfa CODATA 2018 x sqrt(e) em
448733  # runtime (nunca literal), um modelo honesto de cada pedra: a ponte (o boost longitudinal sobre (E, p) com c = 1: p+ escala por e^{-s}, p- por e^{+s}, m^2 = p+ p- e' invariante, E e' a leitura do observador, a massa NAO e' selecionada pela lei de escala), a queda (o peso cai
448734  # estritamente, nats = s, a seta e' o sinal de s, o chao e' o posto e nunca o zero, a entrega custa, o regime angular so' le, a isotropia e' hipotese nomeada) e a esperanca condicional (em M2(C) o Nome de rho* e' a esperanca diagonal, preserva o Um, reler nao acrescenta,
448735  # memoria-subalgebra, bimodular, a compressao pelo espelho; o indice 1/beta e' CONDICIONAL). A lei de escala de Takesaki e' [KNOWN] (campo da estrutura); a identificacao com o fluxo de um corpo fisico e' [OPEN]; H_BW, H_cal e H3 seguem NOMEADAS [OPEN]. O gate nao se move.
448736  # Fonte autoral deste bloco: runtime_v402.py (cadeia_de_selo/v402); os contratos (_V402_CONTRACTS) e as inscricoes (_V402_VERBATINS2) sao DERIVADOS do build e dos arquivos, nunca digitados.
448737  import math as _m402
448738  
448739  
448740  def _v402_close(a_, b_, e_=1e-11):
448741      return abs(a_ - b_) <= e_ * (1.0 + abs(a_) + abs(b_))
448742  
448743  
448744  def v402_ponte_mechanics(beta_):
448745      """v402 -- a mecanica da PONTE DA ESCALA DUAL no modelo longitudinal (E, p) com c = 1, p+ = E + p, p- = E - p, theta_s = boost(-s): theta_energy e theta_momentum do kernel, com beta recebido (o chamador o calcula em runtime: alfa CODATA x sqrt(e); NUNCA literal).
448746      Cada checagem e' a leitura numerica de um ou mais teoremas do kernel (TGLExt.PonteDaEscalaDual.*). Devolve {passed, checks, values, n_checks}. Nao levanta para beta invalido: devolve passed False."""
448747      checks_ = []
448748  
448749      def ck_(id_, desc_, ok_, val_=None):
448750          checks_.append({"id": id_, "descricao": desc_, "ok": bool(ok_), "valor": val_})
448751      if not (isinstance(beta_, float) and _m402.isfinite(beta_) and 0.0 < beta_ < 1.0):
448752          return {"passed": False, "checks": [{"id": "p0", "descricao": "beta finito em (0, 1)", "ok": False, "valor": repr(beta_)}], "values": {}, "n_checks": 1}
448753      ch_, sh_, ex_ = _m402.cosh, _m402.sinh, _m402.exp
448754      th_ = lambda s_, v_: (ch_(s_) * v_[0] - sh_(s_) * v_[1], -sh_(s_) * v_[0] + ch_(s_) * v_[1])      # theta s v (theta_energy, theta_momentum)
448755      pp_ = lambda v_: v_[0] + v_[1]
448756      pm_ = lambda v_: v_[0] - v_[1]
448757      m2_ = lambda v_: pp_(v_) * pm_(v_)
448758      cl_ = _v402_close
448759      esc_ = [k_ / 4.0 for k_ in range(-12, 13)]
448760      esc_nz_ = [s_ for s_ in esc_ if s_ != 0.0]
448761      est_ = [(1.0, 0.0), (2.0, 1.0), (3.0, -2.0), (5.0, 4.5), (0.5, 0.25), (10.0, -9.0), (1.0, 1.0), (2.0, -2.0)]
448762      ck_("p1", "pPlus_scaling e pMinus_scaling: p+(theta_s v) = e^{-s} p+(v) e p-(theta_s v) = e^{+s} p-(v), nos 8 estados e nas 25 escalas de teste (s de -3 a 3, passo 1/4)",
448763          all(cl_(pp_(th_(s_, v_)), ex_(-s_) * pp_(v_)) and cl_(pm_(th_(s_, v_)), ex_(s_) * pm_(v_)) for v_ in est_ for s_ in esc_), [len(est_), len(esc_)])
448764      ck_("p2", "mass_is_the_invariant e mass_is_minkowski: m^2 = p+ p- = E^2 - p^2 e' INVARIANTE sob p+- -> e^{-+s} p+- (a massa e' o invariante do boost)",
448765          all(cl_(m2_(th_(s_, v_)), m2_(v_)) and cl_(m2_(v_), v_[0] ** 2 - v_[1] ** 2) for v_ in est_ for s_ in esc_), [len(est_) * len(esc_)])
448766      nulo_ = (1.0, 1.0); rep_ = (2.0, 0.0)
448767      desl_nulo_ = min(abs(th_(s_, nulo_)[0] - nulo_[0]) for s_ in esc_nz_); desl_rep_ = min(abs(th_(s_, rep_)[0] - rep_[0]) for s_ in esc_nz_)
448768      ck_("p3", "energy_is_the_reading e observer_energy_changes: E(theta_s v) = (e^{-s} p+ + e^{s} p-)/2 e a ENERGIA MUDA com o observador: no estado nulo (1, 1) vale e^{-s} != 1 em toda escala nao trivial (desvio minimo > 0,22) e no repouso (2, 0) vale 2 cosh s != 2 (desvio minimo > 0,06)",
448769          all(cl_(th_(s_, v_)[0], (ex_(-s_) * pp_(v_) + ex_(s_) * pm_(v_)) / 2.0) for v_ in est_ for s_ in esc_) and desl_nulo_ > 0.22 and desl_rep_ > 0.06, [desl_nulo_, desl_rep_])
448770      ck_("p4", "theta_zero e theta_add: theta_0 = id (exato) e theta_{s+t} = theta_s . theta_t (a lei de grupo da acao do boost) nos pares de escalas de teste",
448771          all(th_(0.0, v_) == v_ for v_ in est_) and all(all(cl_(a_, b_) for a_, b_ in zip(th_(s_ + t_, v_), th_(s_, th_(t_, v_)))) for v_ in est_[:4] for s_ in esc_[::4] for t_ in esc_[2::4]), [len(est_)])
448772      um_ = lambda mu2_, a_: ((a_ + mu2_ / a_) / 2.0, (a_ - mu2_ / a_) / 2.0)                    # lift D mu2 a, com o dado oneScaling (tau a = a, theta_s a = e^{-s} a)
448773      avals_ = (0.5, 2.0, 3.0); mus_ = (0.0, 1.0, 4.0, 9.0)
448774      ck_("p5", "lift_pPlus, lift_pMinus, lift_mass e lift_equivariant: o levantamento lift(mu^2, a) = ((a + mu^2/a)/2, (a - mu^2/a)/2) tem p+ = tau(a), p- = mu^2/tau(a), massa mu^2 e e' EQUIVARIANTE: lift(mu^2, theta_s a) = theta_s lift(mu^2, a)",
448775          all(cl_(pp_(um_(m_, a_)), a_) and cl_(pm_(um_(m_, a_)), m_ / a_) and cl_(m2_(um_(m_, a_)), m_) and all(cl_(x_, y_) for x_, y_ in zip(um_(m_, ex_(-s_) * a_), th_(s_, um_(m_, a_)))) for a_ in avals_ for m_ in mus_ for s_ in esc_), [len(avals_) * len(mus_) * len(esc_)])
448776      L1_, L4_, L9_ = um_(1.0, 2.0), um_(4.0, 2.0), um_(9.0, 2.0)
448777      ck_("p6", "★ lift_mass_not_selected (H_tau na forma literal e' REFUTADA): com o MESMO p+ = tau(a) = 2, os invariantes mu^2 = 1, 4, 9 dao tres realizacoes equivariantes DISTINTAS (massas 1, 4, 9): a lei de escala determina a componente nula p+ e DEIXA a massa livre",
448778          pp_(L1_) == pp_(L4_) == pp_(L9_) == 2.0 and len({L1_, L4_, L9_}) == 3 and [round(m2_(x_), 9) for x_ in (L1_, L4_, L9_)] == [1.0, 4.0, 9.0], [L1_, L4_, L9_])
448779      ck_("p7", "invariant_weight_is_zero, positive_weight_cannot_be_invariant_mass e positive_weight_stays_positive: um peso positivo que escala por e^{-s} nunca e' invariante (desvio minimo >= 0,1 do peso em toda escala nao trivial) e segue positivo; o unico peso fixo por toda a escala e' 0",
448780          all(min(abs(ex_(-s_) * a_ - a_) for s_ in esc_nz_) >= 0.1 * a_ for a_ in avals_) and all(pp_(th_(s_, v_)) > 0.0 for v_ in est_ if pp_(v_) > 0.0 for s_ in esc_) and all(ex_(-s_) * 0.0 == 0.0 for s_ in esc_), [list(avals_)])
448781      m3_ = 3.0; c2_ = 2.0; l_rep_ = um_(m3_ ** 2, m3_); l_fora_ = um_(m3_ ** 2, 1.0)
448782      ck_("p8", "rest_energy_eq_mc2 e lift_rest_energy (E3: algebra real com premissas explicitas; a composicao e' do REPOUSO, c = 1, condicionada a mu^2 e a tau = m): com p = 0 e E >= 0 a casca E^2 = m^2 c^4 da E = m c^2 (m = 3, c = 2: E = 12); no levantamento, o momento e' nulo so' quando tau(a) = m (tau = 3, mu^2 = 9: (3, 0), E = 3 = m) e NAO quando tau != m (tau = 1, mu^2 = 9: (5, -4))",
448783          cl_(m3_ * c2_ ** 2, 12.0) and cl_((m3_ * c2_ ** 2) ** 2, m3_ ** 2 * c2_ ** 4) and l_rep_ == (3.0, 0.0) and l_rep_[0] == m3_ and l_fora_ == (5.0, -4.0) and l_fora_[1] != 0.0, [l_rep_, l_fora_])
448784      fixos_ = [v_ for v_ in est_ + [(0.0, 0.0)] if all(th_(s_, v_) == v_ for s_ in esc_)]
448785      desl_rest_ = min(_m402.hypot(th_(s_, (1.0, 0.0))[0] - 1.0, th_(s_, (1.0, 0.0))[1]) for s_ in esc_nz_)
448786      ck_("p9", "inertial_momentum_is_zero e rest_post_exists_and_moves (E2): nesta instancia INERCIAL (fixo por todo boost) e' o VETOR ZERO e nada mais (nos 9 estados de teste so' (0, 0) e' fixo); o posto em repouso (1, 0) tem p+ = 1 e SE MOVE em toda escala nao trivial (deslocamento minimo > 0,25)",
448787          fixos_ == [(0.0, 0.0)] and pp_((1.0, 0.0)) == 1.0 and desl_rest_ > 0.25, [fixos_, desl_rest_])
448788      ck_("p10", "[DERIVED] a unidade de defasagem s = beta (beta = alfa x raiz de e em runtime): p+ encolhe pelo fator e^{-beta}, com 1 - beta < e^{-beta} < 1 - beta + beta^2/2 < 1, e o repouso (1, 0) ganha energia cosh(beta) - 1, com 0 < cosh(beta) - 1 < beta^2 (numeros deste rito, NAO estao no kernel)",
448789          1.0 - beta_ < ex_(-beta_) < 1.0 - beta_ + beta_ ** 2 / 2.0 < 1.0 and 0.0 < ch_(beta_) - 1.0 < beta_ ** 2 and pp_(th_(beta_, (2.0, 1.0))) < pp_((2.0, 1.0)), [ex_(-beta_), ch_(beta_) - 1.0])
448790      vals_ = {"beta": beta_, "grid_scales": len(esc_), "n_states": len(est_), "min_null_energy_shift": desl_nulo_, "min_rest_energy_shift": desl_rep_, "pplus_factor_at_beta": ex_(-beta_), "cosh_beta_minus_one": ch_(beta_) - 1.0,
448791               "lifts_same_pplus_masses": [m2_(L1_), m2_(L4_), m2_(L9_)], "rest_lift": list(l_rep_), "off_rest_lift": list(l_fora_), "fixed_by_every_boost": [list(x_) for x_ in fixos_], "rest_post_min_displacement": desl_rest_, "rest_energy_c2": m3_ * c2_ ** 2}
448792      return {"passed": all(k_["ok"] for k_ in checks_), "checks": checks_, "values": vals_, "n_checks": len(checks_)}
448793  
448794  
448795  def v402_queda_mechanics(beta_):
448796      """v402 -- a mecanica da QUEDA SEM GEOMETRIA no modelo oneScaling (tau = id, theta_s = e^{-s}), no fluxo diagonal e na matriz-S, com beta recebido (alfa CODATA x sqrt(e) em runtime; NUNCA literal).
448797      Cada checagem e' a leitura numerica de um ou mais teoremas do kernel (TGLExt.QuedaSemGeometria.*). Devolve {passed, checks, values, n_checks}. Nao levanta para beta invalido: devolve passed False."""
448798      checks_ = []
448799  
448800      def ck_(id_, desc_, ok_, val_=None):
448801          checks_.append({"id": id_, "descricao": desc_, "ok": bool(ok_), "valor": val_})
448802      if not (isinstance(beta_, float) and _m402.isfinite(beta_) and 0.0 < beta_ < 1.0):
448803          return {"passed": False, "checks": [{"id": "q0", "descricao": "beta finito em (0, 1)", "ok": False, "valor": repr(beta_)}], "values": {}, "n_checks": 1}
448804      ex_, lg_ = _m402.exp, _m402.log
448805      cl_ = _v402_close
448806      esc_ = [k_ / 8.0 for k_ in range(-80, 81)]
448807      taus_ = (0.5, 1.0, 7.0)
448808      tau_ = lambda s_, t0_: ex_(-s_) * t0_                                                                 # tau(theta_s m) = e^{-s} tau(m)
448809      ck_("q1", "the_fall_is_a_loss_of_measure e the_fall_is_strictly_anti: com tau(m) > 0, s -> tau(theta_s m) = e^{-s} tau(m) e' ESTRITAMENTE decrescente (a fase cai, sem fim) nas 161 escalas de teste (s de -10 a 10, passo 1/8), para tau = 0,5; 1; 7",
448810          all(all(tau_(s2_, t0_) < tau_(s1_, t0_) for s1_, s2_ in zip(esc_, esc_[1:])) for t0_ in taus_), [len(esc_), list(taus_)])
448811      caminho_a_ = lambda s_, x_: ex_(-s_) * x_                                                              # portador A: um real, tau = ele mesmo
448812      caminho_b_ = lambda s_, ab_: (ex_(-s_) * ab_[0], ex_(-s_) * ab_[1])                                    # portador B: um par, tau = soma
448813      ck_("q2", "the_fall_in_nats_is_s e the_fall_depends_only_on_the_weight: log tau(theta_s m) = log tau(m) - s (a queda, em nats, e' s), e dois PORTADORES diferentes com o mesmo peso (um real 3; um par (1, 2)) caem igual: a queda depende so' do peso",
448814          all(abs(lg_(tau_(s_, t0_)) - (lg_(t0_) - s_)) <= 1e-12 for t0_ in taus_ for s_ in esc_) and all(cl_(caminho_a_(s_, 3.0), sum(caminho_b_(s_, (1.0, 2.0)))) for s_ in esc_), [len(esc_)])
448815      ck_("q3", "the_arrow_is_the_sign_of_s: tau(theta_s m) < tau(m) <=> s > 0; tau(m) < tau(theta_s m) <=> s < 0; tau(theta_s m) = tau(m) <=> s = 0 (a SETA e' o sinal de s, nao uma direcao do espaco)",
448816          all((tau_(s_, t0_) < t0_) == (s_ > 0.0) and (t0_ < tau_(s_, t0_)) == (s_ < 0.0) and (tau_(s_, t0_) == t0_) == (s_ == 0.0) for t0_ in taus_ for s_ in esc_), [len(esc_) * len(taus_)])
448817      eps_ = (1e-3, 1e-6, 1e-12, 1e-30)
448818      quedas_ = [(e_, -lg_(e_) + 1.0) for e_ in eps_]
448819      ck_("q4", "the_floor_is_the_post_and_is_never_touched: o CHAO e' o POSTO (peso 1 = omega(I), o corte a = 0), nunca o infimo 0: e^{-a} = 1 so' em a = 0, o peso e' estritamente positivo em toda escala, e fica abaixo de todo epsilon testado (%s) em s = -ln(epsilon) + 1 (a fase cai sem fim e sem tocar o zero)" % (list(eps_),),
448820          [a_ for a_ in esc_ if ex_(-a_) == 1.0] == [0.0] and all(ex_(-a_) > 0.0 for a_ in esc_) and all(ex_(-s_) < e_ for e_, s_ in quedas_), [len(quedas_)])
448821      gs_ = (0.5, 1.0, 2.0, 3.7); ts_ = (0.1, 1.0, 10.0, 100.0)
448822      custos_ = [(t_ * beta_ * g_, ex_(-(t_ * beta_ * g_))) for g_ in gs_ for t_ in ts_]
448823      vaza_ = [(e_, lg_(1.0 / e_) / (beta_ * 0.5) + 1.0) for e_ in (0.5, 0.1, 1e-3, 1e-6)]
448824      ck_("q5", "surrender_is_the_cost (a ENTREGA CUSTA) com beta = alfa x raiz de e em runtime e contrastes g de teste %s: o custo t . beta . g e' estritamente POSITIVO, a defasagem e^{-t beta g} e' estritamente menor que 1, a perda tau(m) - tau(theta m) esta em (0, tau(m)), e o vazamento fica abaixo de cada epsilon em t = ln(1/epsilon)/(beta g) + 1 (g = 1/2)" % (list(gs_),),
448825          all(c_ > 0.0 and f_ < 1.0 for c_, f_ in custos_) and all(0.0 < 7.0 - tau_(t_ * beta_ * g_, 7.0) < 7.0 for g_ in gs_ for t_ in ts_) and all(ex_(-(t_ * beta_ * 0.5)) < e_ for e_, t_ in vaza_), [min(c_ for c_, _ in custos_), max(f_ for _, f_ in custos_)])
448826      dgap_ = (0.0, 0.5, 1.3); x0_ = (2.0, -1.0, 0.75)
448827      fluxo_ = lambda t_, i_: ex_(-(t_ * beta_ * dgap_[i_])) * x0_[i_]
448828      ck_("q6", "relaxation_to_the_attractor: o fluxo diagonal diagFlow(beta, d, t) x_i = e^{-t beta d_i} x_i relaxa ao atrator: a coordenada com gap d_i != 0 e' podada ate' zero no limite (t = 1e9/beta: |fluxo| < 1e-12) e e' DIFERENTE de zero em todo t finito testado, a de gap 0 e' o equilibrio (fixa em todo t), e vale a lei de semigrupo diagFlow(t1 + t2) = diagFlow(t1) . diagFlow(t2)",
448829          all(abs(fluxo_(1e9 / beta_, i_)) < 1e-12 for i_ in (1, 2)) and all(fluxo_(t_, i_) != 0.0 for t_ in (0.0, 1.0, 10.0, 100.0) for i_ in (1, 2)) and all(fluxo_(t_, 0) == x0_[0] for t_ in (0.0, 1.0, 10.0, 100.0, 1e9))
448830          and all(cl_(fluxo_(t1_ + t2_, i_), ex_(-(t1_ * beta_ * dgap_[i_])) * fluxo_(t2_, i_)) for t1_ in (0.0, 1.0, 10.0) for t2_ in (0.0, 2.0, 30.0) for i_ in range(3)), [dgap_, x0_])
448831      S_ = lambda th_: ((_m402.cos(th_), _m402.sin(th_)), (-_m402.sin(th_), _m402.cos(th_)))              # Smat theta = cos theta . 1 + sin theta . Grot, Grot = [[0, 1], [-1, 0]]
448832      mx_ = lambda A_, B_: max(abs(A_[i_][j_] - B_[i_][j_]) for i_ in (0, 1) for j_ in (0, 1))
448833      voltas_ = [2.0 * _m402.pi * n_ for n_ in range(0, 101)]
448834      ck_("q7", "Smat_add_two_pi, Smat_pi, Smat_has_no_limit, the_two_regimes_of_one_orbit: o regime ANGULAR so' le: Smat(theta + 2 pi) = Smat(theta) (periodica), Smat(pi) = -1, e NAO tem limite (Smat(2 pi n) = 1 e Smat(2 pi n + pi) = -1 diferem de 2 para todo n testado); o regime da FACE tem limite: a orbita com taxa r > 0 (e^{-r s}) tende a zero (r = beta, s = 1e9/beta: < 1e-12)",
448835          all(mx_(S_(th_ + 2.0 * _m402.pi), S_(th_)) <= 1e-10 for th_ in (0.0, 0.3, 1.0, 2.5, -1.7, 40.0)) and mx_(S_(_m402.pi), ((-1.0, 0.0), (0.0, -1.0))) <= 1e-15 and all(abs(S_(t_ + _m402.pi)[0][0] - S_(t_)[0][0]) > 1.999999 for t_ in voltas_) and ex_(-(beta_ * (1e9 / beta_))) < 1e-12, [len(voltas_)])
448836      G_ = 12                                                                                                # um grupo finito (Z/12) agindo por translacao em W = Z/12: o modelo finito de IsotropicPost
448837      age_ = lambda g_, w_: (g_ + w_) % G_
448838      P_cov_ = lambda w_: True                                                                               # predicado covariante
448839      P_ret_ = lambda w_: w_ == 0                                                                            # predicado NAO covariante
448840      transitivo_ = all(any(age_(g_, 0) == w_ for g_ in range(G_)) for w_ in range(G_))
448841      cov_ = lambda P_: all((not P_(w_)) or P_(age_(g_, w_)) for g_ in range(G_) for w_ in range(G_))
448842      ck_("q8", "IsotropicPost, clausius_everywhere_from_one_wedge_by_covariance e covariance_is_load_bearing (a isotropia e' hipotese NOMEADA, e' CARGA): num modelo finito (Z/12 agindo por translacao em W = Z/12, transitivo), um predicado COVARIANTE valido em um ponto vale em todos; o predicado 'w = 0' vale em 0 mas NAO e' covariante e a conclusao falha (nao vale em todos): sem a covariancia nada se transporta",
448843          transitivo_ and cov_(P_cov_) and all(P_cov_(w_) for w_ in range(G_)) and P_ret_(0) and not cov_(P_ret_) and not all(P_ret_(w_) for w_ in range(G_)), [G_])
448844      vals_ = {"beta": beta_, "grid_scales": len(esc_), "post_weight_at_scale_one": ex_(-1.0), "post_weight_at_minus_one": ex_(1.0), "min_cost_t_beta_g": min(c_ for c_, _ in custos_), "max_dephasing_factor": max(f_ for _, f_ in custos_), "dephasing_factor_at_t1_g1": ex_(-beta_),
448845               "loss_per_unit": 1.0 - ex_(-beta_), "abyss_witnesses": [[e_, s_] for e_, s_ in quedas_], "leak_witnesses_g_half": [[e_, t_] for e_, t_ in vaza_], "diag_flow_gap_zero_is_fixed": fluxo_(1e9, 0) == x0_[0], "diag_flow_gap_pruned_at_1e9_over_beta": [abs(fluxo_(1e9 / beta_, i_)) for i_ in (1, 2)],
448846               "angular_period": 2.0 * _m402.pi, "finite_model_group_order": G_}
448847      return {"passed": all(k_["ok"] for k_ in checks_), "checks": checks_, "values": vals_, "n_checks": len(checks_)}
448848  
448849  
448850  def v402_esperanca_mechanics(beta_):
448851      """v402 -- a mecanica da ESPERANCA CONDICIONAL = NOME em M2(C) (matrizes 2 x 2 de complexos e o espaco GNS 4 x 4), com beta recebido (alfa CODATA x sqrt(e) em runtime; NUNCA literal): nameOp p x = p x p + (1 - p) x (1 - p) com p = rho* = e_00,
448852      diagExpect x = diag(x_00, x_11), trExpect x = (tr x / 2) . 1. Cada checagem e' a leitura numerica de um ou mais teoremas do kernel (TGLExt.EsperancaCondicional.*). Devolve {passed, checks, values, n_checks}. Nao levanta para beta invalido: devolve passed False."""
448853      checks_ = []
448854  
448855      def ck_(id_, desc_, ok_, val_=None):
448856          checks_.append({"id": id_, "descricao": desc_, "ok": bool(ok_), "valor": val_})
448857      if not (isinstance(beta_, float) and _m402.isfinite(beta_) and 0.0 < beta_ < 1.0):
448858          return {"passed": False, "checks": [{"id": "e0", "descricao": "beta finito em (0, 1)", "ok": False, "valor": repr(beta_)}], "values": {}, "n_checks": 1}
448859      mm_ = lambda A_, B_: tuple(tuple(sum(A_[i_][k_] * B_[k_][j_] for k_ in (0, 1)) for j_ in (0, 1)) for i_ in (0, 1))
448860      ad_ = lambda A_, B_: tuple(tuple(A_[i_][j_] + B_[i_][j_] for j_ in (0, 1)) for i_ in (0, 1))
448861      sb_ = lambda A_, B_: tuple(tuple(A_[i_][j_] - B_[i_][j_] for j_ in (0, 1)) for i_ in (0, 1))
448862      sc_ = lambda c_, A_: tuple(tuple(c_ * A_[i_][j_] for j_ in (0, 1)) for i_ in (0, 1))
448863      dist_ = lambda A_, B_: max(abs(A_[i_][j_] - B_[i_][j_]) for i_ in (0, 1) for j_ in (0, 1))
448864      UM_ = ((1.0 + 0j, 0j), (0j, 1.0 + 0j)); P_ = ((1.0 + 0j, 0j), (0j, 0j))                                    # 1 e rho* = Matrix.single 0 0 1
448865      nome_ = lambda x_: ad_(mm_(mm_(P_, x_), P_), mm_(mm_(sb_(UM_, P_), x_), sb_(UM_, P_)))                    # nameOp rho* x = p x p + (1 - p) x (1 - p)
448866      diag_ = lambda x_: ((x_[0][0], 0j), (0j, x_[1][1]))                                                         # diagExpect
448867      tr_ = lambda x_: sc_((x_[0][0] + x_[1][1]) / 2.0, UM_)                                                      # trExpect
448868      xs_ = [((1 + 2j, 3 - 1j), (0.5j, 2 + 0j)), ((0j, 1 + 0j), (1 + 0j, 0j)), ((2 + 0j, -1j), (1j, 3 + 0j)), ((0.3 + 0j, 0.4 + 0.1j), (0.4 - 0.1j, 0.7 + 0j)), ((1 + 0j, 0j), (0j, 0j)), ((5j, 2 + 0j), (-3 + 0j, 1 + 1j))]
448869      ck_("e1", "★ the_name_of_the_unit_is_the_diagonal_expectation (PostoAdendo.A1c): em M2(C) o Operador do Nome de rho* ( x -> p x p + (1 - p) x (1 - p), p = rho* = e_00 ) E a esperanca diagonal x -> diag(x_00, x_11), nas 6 matrizes de teste",
448870          all(dist_(nome_(x_), diag_(x_)) <= 1e-14 for x_ in xs_), [len(xs_)])
448871      ck_("e2", "the_name_preserves_the_one e every_expectation_preserves_the_one: E(1) = 1 para o Nome, para a esperanca diagonal e para a esperanca do traco (o POSTO e' o peso que a esperanca preserva)",
448872          dist_(nome_(UM_), UM_) <= 1e-15 and dist_(diag_(UM_), UM_) <= 1e-15 and dist_(tr_(UM_), UM_) <= 1e-15, [3])
448873      ths_ = (0.0, 0.4, 1.1, 2.3, -0.8)
448874      K_ = ((0j, 1 + 0j), (-1 + 0j, 0j))                                                                         # genK = Grot
448875      pplus_ = sc_(0.5, sb_(UM_, sc_(1j, K_)))                                                                    # projPlus = (1 - i K)/2
448876      ang_ = lambda t_: ad_(sc_(_m402.cos(t_), UM_), sc_(_m402.sin(t_), K_))                                      # angFamily theta
448877      ck_("e3", "rereading_the_name_adds_nothing (RELER NAO ACRESCENTA): E(E(x)) = E(x) para o Nome, a esperanca diagonal e a do traco, e P+ . (P+ . A(theta)) = P+ . A(theta) (a leitura do observador; P+ . A(theta) = e^{i theta} P+) nos angulos de teste",
448878          all(dist_(nome_(nome_(x_)), nome_(x_)) <= 1e-14 and dist_(diag_(diag_(x_)), diag_(x_)) <= 1e-14 and dist_(tr_(tr_(x_)), tr_(x_)) <= 1e-14 for x_ in xs_)
448879          and all(dist_(mm_(pplus_, mm_(pplus_, ang_(t_))), mm_(pplus_, ang_(t_))) <= 1e-14 and dist_(mm_(pplus_, ang_(t_)), sc_(_m402.cos(t_) + 1j * _m402.sin(t_), pplus_)) <= 1e-14 for t_ in ths_), [len(xs_), len(ths_)])
448880      ds_ = [((1.0 + 0j, 0j), (0j, 2 - 1j)), ((0.5j, 0j), (0j, 3 + 0j)), ((1 + 1j, 0j), (0j, -2 + 0j))]
448881      ck_("e4", "the_name_memory_is_a_subalgebra: os pontos fixos do Nome (a memoria) sao EXATAMENTE as matrizes diagonais, e o produto de dois pontos fixos e' ponto fixo (E(x y) = x y); uma matriz com termo fora da diagonal NAO e' fixa",
448882          all(dist_(nome_(d_), d_) <= 1e-15 for d_ in ds_) and all(dist_(nome_(mm_(a_, b_)), mm_(a_, b_)) <= 1e-14 for a_ in ds_ for b_ in ds_) and all((dist_(nome_(x_), x_) <= 1e-14) == (abs(x_[0][1]) + abs(x_[1][0]) <= 1e-14) for x_ in xs_), [len(ds_)])
448883      ck_("e5", "the_name_of_the_unit_is_bimodular: E(d x d') = d E(x) d' para d, d' diagonais (a esperanca e' bimodular sobre a diagonal)",
448884          all(dist_(nome_(mm_(mm_(d_, x_), e_)), mm_(mm_(d_, nome_(x_)), e_)) <= 1e-13 for d_ in ds_ for e_ in ds_ for x_ in xs_), [len(ds_) * len(ds_) * len(xs_)])
448885      th_m_ = _m402.asin(_m402.sqrt(beta_)); b_ind_ = _m402.sin(th_m_) ** 2; indice_ = 1.0 / b_ind_
448886      psd_ = lambda h_: h_[0][0].real >= -1e-12 and h_[1][1].real >= -1e-12 and (h_[0][0] * h_[1][1] - h_[0][1] * h_[1][0]).real >= -1e-12
448887      xps_ = [((1 + 0j, 1 + 0j), (1 + 0j, 1 + 0j)), ((2 + 0j, 1j), (-1j, 1 + 0j)), ((0.3 + 0j, 0.1 + 0.2j), (0.1 - 0.2j, 0.9 + 0j)), ((1 + 0j, 0j), (0j, 0j))]
448888      pp_ok_ = all(psd_(sb_(diag_(x_), sc_(0.5, x_))) for x_ in xps_) and not psd_(sb_(diag_(xps_[0]), sc_(0.5 + 1e-3, xps_[0])))
448889      ck_("e6", "the_index_of_the_name_is_one_over_beta (CONDICIONAL a hpp e hopt do kernel; nenhuma instancia e' construida): com theta_M = arcsin(raiz de beta) e beta = alfa x raiz de e em runtime, sin^2(theta_M) = beta e o indice do Nome 1/beta = %.4f (> 83,1 e < 83,2), com (1/beta) . beta = 1; e a esperanca diagonal da face M2 tem constante de Pimsner-Popa 1/2 (indice 2: E(x) - x/2 >= 0 nas matrizes positivas de teste, e a constante 1/2 + 0,001 falha em x = [[1, 1], [1, 1]]): os dois numeros NAO sao identificados" % indice_,
448890          abs(b_ind_ - beta_) <= 1e-15 and abs(indice_ * beta_ - 1.0) <= 1e-12 and 83.1 < indice_ < 83.2 and pp_ok_, [indice_, b_ind_])
448891      bas_ = lambda i_, j_: [[1.0 + 0j if (a_, b_) == (i_, j_) else 0j for b_ in (0, 1)] for a_ in (0, 1)]
448892      idx_ = [(0, 0), (0, 1), (1, 0), (1, 1)]
448893      vec_ = lambda x_: [x_[0][0], x_[0][1], x_[1][0], x_[1][1]]                                                    # o espaco GNS: M2 como C^4
448894      Lm_ = lambda a_: [[vec_(mm_(a_, bas_(i_, j_)))[r_] for (i_, j_) in idx_] for r_ in range(4)]                  # Lmul a (a matriz 4 x 4 da multiplicacao a esquerda)
448895      eD_ = [[1.0 + 0j if r_ == c_ and r_ in (0, 3) else 0j for c_ in range(4)] for r_ in range(4)]                  # e_D: projecao ortogonal nas diagonais
448896      mm4_ = lambda A_, B_: [[sum(A_[i_][k_] * B_[k_][j_] for k_ in range(4)) for j_ in range(4)] for i_ in range(4)]
448897      d4_ = lambda A_, B_: max(abs(A_[i_][j_] - B_[i_][j_]) for i_ in range(4) for j_ in range(4))
448898      ck_("e7", "the_mirror_compression_is_the_expectation e the_mirror_compression_is_the_name (a relacao de Jones): no espaco GNS M2 = C^4, e_D . L_x . e_D = L_{E_D(x)} . e_D, e e_D . L_x . e_D = L_{nameOp rho* x} . e_D: a compressao pelo espelho E a esperanca, que e' o Nome",
448899          all(d4_(mm4_(mm4_(eD_, Lm_(x_)), eD_), mm4_(Lm_(diag_(x_)), eD_)) <= 1e-13 and d4_(mm4_(mm4_(eD_, Lm_(x_)), eD_), mm4_(Lm_(nome_(x_)), eD_)) <= 1e-13 for x_ in xs_), [len(xs_)])
448900      vals_ = {"beta": beta_, "theta_M": th_m_, "sin2_theta_M": b_ind_, "name_index_one_over_beta": indice_, "diagonal_expectation_pp_constant": 0.5, "diagonal_expectation_index_M2": 2, "test_matrices": len(xs_), "test_angles": len(ths_), "gns_dimension": 4}
448901      return {"passed": all(k_["ok"] for k_ in checks_), "checks": checks_, "values": vals_, "n_checks": len(checks_)}
448902  
448903  
448904  def _v402_formal(core, c_, txt_):
448905      """A evidencia FORMAL do registro, lida do kernel do PROPRIO rito: a escada exata, a composicao e os teoremas do contrato (bandeira True, trio, proveniencia no modulo da pedra), os termos antigos que a pedra cita (no trio, com a proveniencia que o compilador emite),
448906      a fonte da pedra por sha256 (embutida == contrato == hash formal do rito), as inscricoes por sha256, o TEXTO-CONTEXTO no kernel embutido e a guarda P18 sobre o texto. Devolve um dict; `formal` e' o conjunto."""
448907      import hashlib, json as _j402
448908      kf_ = core.get("kernel_formalization") or {}; axr_ = kf_.get("axiom_report") or {}; src_ = kf_.get("declaration_sources_v394") or {}
448909      trio_ = {"propext", "Classical.choice", "Quot.sound"}
448910      lad_ = core.get("external_ladder") or {}
448911      cnt_ = [lad_.get("n_theorems_clean"), lad_.get("n_theorems_expected"), c_["expected_ladder"]]
448912      exact_ = all(type(x_) is int for x_ in cnt_) and len(set(cnt_)) == 1
448913      em_trio_ = lambda n_: bool(isinstance(axr_.get(n_), list) and all(isinstance(x_, str) for x_ in axr_.get(n_)) and set(axr_.get(n_)) <= trio_)
448914      per_ = {th_: bool(em_trio_(th_) and kf_.get(fl_) is True and src_.get(th_) == c_["stone"]["path"]) for th_, fl_ in c_["theorems"].items()}
448915      sup_ = {n_: bool(em_trio_(n_) and src_.get(n_) == p_) for n_, p_ in c_["support"].items()}
448916      cit_ = {n_: bool(em_trio_(n_) and src_.get(n_) == p_) for n_, p_ in c_["cited_outside"].items()}
448917      aux_ = {n_: bool(em_trio_(n_) and src_.get(n_) == c_["stone"]["path"]) for n_ in c_["auxiliaries_outside_the_composition"]}
448918      body_ = _EMBEDDED_KERNEL_FILES.get(c_["stone"]["path"])
448919      src_ok_ = bool(isinstance(body_, str) and hashlib.sha256(body_.encode("utf-8")).hexdigest() == c_["stone"]["sha256"] and (kf_.get("formal_files_sha256") or {}).get(c_["stone"]["path"]) == c_["stone"]["sha256"])
448920      ver_ = {}
448921      for k_ in c_["verbatins"]:
448922          v_ = _V402_VERBATINS2.get(k_)
448923          ver_[k_] = bool(v_ and hashlib.sha256(v_["text"].encode("utf-8")).hexdigest() == v_["sha256"] and all(t_ in v_["text"] for t_ in v_["trechos"]))
448924      unc_th_, unc_fl_ = c_["unconditional"]["theorem"], c_["unconditional"]["flag"]
448925      unc_ = {"theorem": unc_th_, "flag": unc_fl_, "flag_true": kf_.get(unc_fl_) is True, "axioms": axr_.get(unc_th_), "in_trio": em_trio_(unc_th_), "declared_in": src_.get(unc_th_), "in_kernel": bool(per_.get(unc_th_)),
448926              "composition": "NO_CERTIFICATE_AS_HYPOTHESIS" if not c_.get("named_hypotheses_in_the_statement") else "CONDITIONAL_ON_NAMED_HYPOTHESES_IN_THE_STATEMENT"}
448927      key_th_, key_fl_ = c_["key_theorem"]["theorem"], c_["key_theorem"]["flag"]
448928      key_ = {"theorem": key_th_, "flag": key_fl_, "flag_true": kf_.get(key_fl_) is True, "in_trio": em_trio_(key_th_), "declared_in": src_.get(key_th_), "in_kernel": bool(per_.get(key_th_)), "statement": c_["key_statement"]}
448929      cx_ = c_["context"]; cb_ = _EMBEDDED_KERNEL_FILES.get(cx_["path"])
448930      ctx_ = {"path": cx_["path"], "needles": list(cx_["needles"]), "text_in_embedded_kernel": bool(isinstance(cb_, str) and all(n_ in cb_ for n_ in cx_["needles"]))}
448931      ctx_["ok"] = bool(ctx_["text_in_embedded_kernel"])
448932      guarda_ = _v392_guarda_texto(_j402.dumps(txt_, ensure_ascii=False))
448933      formal_ = bool(kf_.get("all_verified") is True and exact_ and per_ and all(per_.values()) and sup_ and all(sup_.values()) and all(cit_.values()) and all(aux_.values()) and src_ok_ and all(ver_.values()) and key_["in_kernel"] and unc_["in_kernel"] and ctx_["ok"] and not guarda_)
448934      return {"exact_ladder": exact_, "formal_theorems": per_, "support_theorems": sup_, "cited_outside": cit_, "auxiliaries_outside_the_composition": aux_, "embedded_source_ok": src_ok_, "inscriptions": ver_, "unconditional": unc_, "key_theorem": key_,
448935              "context": ctx_, "guarda": guarda_, "formal": formal_}
448936  
448937  
448938  _V402_RECUSA = "TGL_%s_V402__REFUSED_%s__GATE_UNMOVED"
448939  
448940  
448941  def _v402_registro(core, chave_, nome_, mec_, tag_):
448942      """v402 -- o miolo comum dos TRES registros com FUNCAO: le o kernel do rito (evidencia FORMAL), confere o beta (alfa x raiz de e, nunca literal), CALCULA a mecanica da pedra e sela. Fail-closed em cada elo; excecao vira recusa visivel; nao move o gate."""
448943      c_ = _V402_CONTRACTS[chave_]; t_ = _V402_TEXTS[chave_]
448944      f_ = _v402_formal(core, c_, t_)
448945      beta_rt_, beta_rel_, dois_nomes_, beta_ok_ = _v398_beta(core)
448946      out_ = {"all_verified": False, "estatuto": t_["estatuto"], "exact_ladder": f_["exact_ladder"], "formal_theorems": f_["formal_theorems"], "support_theorems": f_["support_theorems"], "embedded_source_ok": f_["embedded_source_ok"],
448947              "inscriptions": f_["inscriptions"], "beta_ok": beta_ok_, "beta_core_rel_diff": beta_rel_, "alpha_two_names_same": dois_nomes_, "unconditional": f_["unconditional"], "key_theorem": f_["key_theorem"], "context": f_["context"],
448948              "runtime_executed": False, "does_not_gate_core": True, "scope": t_["escopo"], "limites": t_["limites"], "diz": t_["diz"], "nao_diz": t_["nao_diz"], "guarda_p18_violacoes": f_["guarda"][:5]}
448949      out_.update(t_["extras"])
448950      if not f_["formal"]:
448951          out_["verdict"] = _V402_RECUSA % (tag_, "FORMAL_OR_SOURCE_EVIDENCE")
448952      elif not beta_ok_:
448953          out_["verdict"] = _V402_RECUSA % (tag_, "BETA_IS_NOT_ALPHA_SQRT_E")
448954      else:
448955          try:
448956              mec_r_ = mec_(beta_rt_)
448957              out_.update(runtime_executed=True, mechanics={"passed": mec_r_["passed"], "n_checks": mec_r_["n_checks"], "checks": mec_r_["checks"]}, values=mec_r_["values"], all_verified=bool(mec_r_["passed"]))
448958              out_["verdict"] = (t_["veredito_ok"] if mec_r_["passed"] else _V402_RECUSA % (tag_, "MECHANICS_CHECK_FAILED"))
448959          except Exception as e_:   # noqa: BLE001
448960              out_.update(runtime_executed=True, error=repr(e_)[:300])
448961              out_["verdict"] = _V402_RECUSA % (tag_, "RUNTIME_ERROR")
448962      core[nome_] = out_
448963      return out_
448964  
448965  
448966  def ponte_da_escala_dual_v402(core):
448967      """v402 -- A PONTE DA ESCALA DUAL (modulo do Codex, ORDEM 025; exame independente INTEGRAR_COM_ERRATA_AO_LADO): lida no PONTO REAL do main, logo depois da falsidade da inercia (v401). Le do kernel do PROPRIO rito a pedra (bandeiras, trio, modulo), os termos antigos que ela cita, a fonte por sha256
448968      e o texto de Bisognano-Wichmann no kernel embutido; e CALCULA, com beta = alfa CODATA 2018 x sqrt(e) em runtime, o modelo longitudinal (E, p), c = 1. Fail-closed em cada elo; nao move o gate. Validade no kernel nao e' creditacao."""
448969      return _v402_registro(core, "ponte", "ponte_da_escala_dual_v402", v402_ponte_mechanics, "PONTE_DA_ESCALA_DUAL")
448970  
448971  
448972  def queda_sem_geometria_v402(core):
448973      """v402 -- A QUEDA SEM GEOMETRIA (nome do modulo PROVISORIO; o operador nomeia): lida logo depois da ponte. Le do kernel do PROPRIO rito a composicao e os teoremas, a Fundacao embutida («o piso limita») e as inscricoes; e CALCULA, com beta em runtime, o modelo oneScaling, o fluxo diagonal
448974      e a matriz-S. Fail-closed em cada elo; nao move o gate. Validade no kernel nao e' creditacao."""
448975      return _v402_registro(core, "queda", "queda_sem_geometria_v402", v402_queda_mechanics, "QUEDA_SEM_GEOMETRIA")
448976  
448977  
448978  def esperanca_condicional_v402(core):
448979      """v402 -- A ESPERANCA CONDICIONAL = NOME (nome do modulo PROVISORIO): lida logo depois da queda. Le do kernel do PROPRIO rito a composicao e os teoremas, o texto do indice do Nome no kernel embutido (TGL/NameIndex) e as inscricoes; e CALCULA, com beta em runtime, a esperanca diagonal
448980      em M2(C), a lei de Jones e o indice 1/beta (CONDICIONAL). Fail-closed em cada elo; nao move o gate. Validade no kernel nao e' creditacao."""
448981      return _v402_registro(core, "esperanca", "esperanca_condicional_v402", v402_esperanca_mechanics, "ESPERANCA_CONDICIONAL")
448982  
448983  
448984  # ---- v402: os contratos (derivados do build), os textos, as fontes pinadas, as tres inscricoes de 26/10 e os registros por spec
448985  _V402_CONTRACTS = {'ponte': {'stone': {'path': 'TGLExt/PonteDaEscalaDual.lean',
448986                       'sha256': '0e55b6e448adbd91babfa338d41b2d494f4dde1e2564f6985ff6ffcff8ac5b92',
448987                       'module': 'TGLExt.PonteDaEscalaDual'},
448988             'unconditional': {'theorem': 'TGLExt.PonteDaEscalaDual.core_positive_realization_exists', 'flag': 'ext_pde402_0005'},
448989             'key_theorem': {'theorem': 'TGLExt.PonteDaEscalaDual.lift_mass_not_selected', 'flag': 'ext_pde402_0016'},
448990             'key_statement': 'two distinct invariants mu^2 give two distinct equivariant realizations with the SAME p+: the dual scaling law does not '
448991                              'select the mass',
448992             'theorems': {'TGLExt.PonteDaEscalaDual.theta_energy': 'ext_pde402_0038',
448993                          'TGLExt.PonteDaEscalaDual.theta_momentum': 'ext_pde402_0039',
448994                          'TGLExt.PonteDaEscalaDual.pPlus_scaling': 'ext_pde402_0031',
448995                          'TGLExt.PonteDaEscalaDual.pMinus_scaling': 'ext_pde402_0029',
448996                          'TGLExt.PonteDaEscalaDual.theta_zero': 'ext_pde402_0040',
448997                          'TGLExt.PonteDaEscalaDual.theta_add': 'ext_pde402_0037',
448998                          'TGLExt.PonteDaEscalaDual.inertial_momentum_is_zero': 'ext_pde402_0010',
448999                          'TGLExt.PonteDaEscalaDual.rest_post_exists_and_moves': 'ext_pde402_0035',
449000                          'TGLExt.PonteDaEscalaDual.positive_weight_stays_positive': 'ext_pde402_0033',
449001                          'TGLExt.PonteDaEscalaDual.mass_is_the_invariant': 'ext_pde402_0023',
449002                          'TGLExt.PonteDaEscalaDual.mass_is_minkowski': 'ext_pde402_0022',
449003                          'TGLExt.PonteDaEscalaDual.energy_is_the_reading': 'ext_pde402_0009',
449004                          'TGLExt.PonteDaEscalaDual.observer_energy_changes': 'ext_pde402_0027',
449005                          'TGLExt.PonteDaEscalaDual.mass_is_eta4': 'ext_pde402_0021',
449006                          'TGLExt.PonteDaEscalaDual.boost_is_existing_4D_block': 'ext_pde402_0002',
449007                          'TGLExt.PonteDaEscalaDual.embed_equivariant': 'ext_pde402_0007',
449008                          'TGLExt.PonteDaEscalaDual.rest_energy_eq_mc2': 'ext_pde402_0034',
449009                          'TGLExt.PonteDaEscalaDual.lift_pPlus': 'ext_pde402_0018',
449010                          'TGLExt.PonteDaEscalaDual.lift_pMinus': 'ext_pde402_0017',
449011                          'TGLExt.PonteDaEscalaDual.lift_mass': 'ext_pde402_0015',
449012                          'TGLExt.PonteDaEscalaDual.null_coordinates_injective': 'ext_pde402_0026',
449013                          'TGLExt.PonteDaEscalaDual.lift_equivariant': 'ext_pde402_0013',
449014                          'TGLExt.PonteDaEscalaDual.lift_mass_not_selected': 'ext_pde402_0016',
449015                          'TGLExt.PonteDaEscalaDual.invariant_weight_is_zero': 'ext_pde402_0011',
449016                          'TGLExt.PonteDaEscalaDual.positive_weight_cannot_be_invariant_mass': 'ext_pde402_0032',
449017                          'TGLExt.PonteDaEscalaDual.lift_future': 'ext_pde402_0014',
449018                          'TGLExt.PonteDaEscalaDual.lift_rest_energy': 'ext_pde402_0019',
449019                          'TGLExt.PonteDaEscalaDual.core_lift_equivariant': 'ext_pde402_0004',
449020                          'TGLExt.PonteDaEscalaDual.core_positive_realization_exists': 'ext_pde402_0005',
449021                          'TGLExt.PonteDaEscalaDual.momentumScaling': 'ext_pde402_0025',
449022                          'TGLExt.PonteDaEscalaDual.lift': 'ext_pde402_0012',
449023                          'TGLExt.PonteDaEscalaDual.coreLift': 'ext_pde402_0003'},
449024             'support': {'TGLExt.boost': 'TGLExt/BisognanoWichmann.lean',
449025                         'TGLExt.boost_zero': 'TGLExt/BisognanoWichmann.lean',
449026                         'TGLExt.boost_add': 'TGLExt/BisognanoWichmann.lean',
449027                         'TGLExt.boostMat': 'TGLExt/PoincareGroup.lean',
449028                         'TGLExt.eta4': 'TGLExt/Solder4D.lean',
449029                         'TGLExt.DualScalingData': 'TGLExt/GlobalLiftLadder.lean',
449030                         'TGLExt.Fundacao.the_floor_fixes_the_cut': 'TGLExt/Fundacao.lean',
449031                         'TGLExt.FalsidadeDaInercia.Inertial': 'TGLExt/FalsidadeDaInercia.lean',
449032                         'TGLExt.FalsidadeDaInercia.IsPost': 'TGLExt/FalsidadeDaInercia.lean',
449033                         'TGLExt.FalsidadeDaInercia.the_inertia_is_the_absolute_zero': 'TGLExt/FalsidadeDaInercia.lean',
449034                         'TGLExt.FalsidadeDaInercia.a_post_is_not_inertial': 'TGLExt/FalsidadeDaInercia.lean',
449035                         'ChatgptAudit.BoostBridges016.boost_is_first_block': 'TGLExt/O16/BoostRepresentationBridges.lean',
449036                         'F12Completion.finiteTracePositive_has_positive': 'TGLExt/AgapeNonVacuity.lean',
449037                         'TGLV351.regularCoreDualScalingData': 'TGLExt/V351DualScalingBridge.lean',
449038                         'TGLV351.finiteTraceDual': 'TGLExt/V351DualScalingBridge.lean',
449039                         'TGLV351.FiniteTracePositive': 'TGLExt/V351DualScalingBridge.lean',
449040                         'TGLExt.SiteProfile': 'TGLExt/TowerDefinite.lean'},
449041             'cited_outside': {},
449042             'auxiliaries_outside_the_composition': [],
449043             'context': {'path': 'TGLExt/BisognanoWichmann.lean', 'needles': ['Bisognano', 'U(Λ_W(2πt))']},
449044             'named_hypotheses_in_the_statement': False,
449045             'expected_ladder': 47015,
449046             'n_flags': 40,
449047             'n_flags_total': 118,
449048             'verbatins': [],
449049             'baseline': {'version': 'v401', 'sha256': '1925cb691e933ae811933a6286b4acb9c25853ba2d89f926a6610d2d837eba01'}},
449050   'queda': {'stone': {'path': 'TGLExt/QuedaSemGeometria.lean',
449051                       'sha256': '0ffce7f1d564d271fbc7844eac03a59550beced4e368b0906ffa3fa17ada7f48',
449052                       'module': 'TGLExt.QuedaSemGeometria'},
449053             'unconditional': {'theorem': 'TGLExt.QuedaSemGeometria.a_queda_sem_geometria', 'flag': 'ext_qsg402_0040'},
449054             'key_theorem': {'theorem': 'TGLExt.QuedaSemGeometria.the_fall_is_strictly_anti', 'flag': 'ext_qsg402_0056'},
449055             'key_statement': 's |-> tau(theta_s m) is strictly decreasing (the phase falls, without end)',
449056             'theorems': {'TGLExt.QuedaSemGeometria.the_fall_is_a_loss_of_measure': 'ext_qsg402_0055',
449057                          'TGLExt.QuedaSemGeometria.the_fall_is_strictly_anti': 'ext_qsg402_0056',
449058                          'TGLExt.QuedaSemGeometria.the_fall_in_nats_is_s': 'ext_qsg402_0054',
449059                          'TGLExt.QuedaSemGeometria.the_fall_depends_only_on_the_weight': 'ext_qsg402_0053',
449060                          'TGLExt.QuedaSemGeometria.the_fall_is_the_fall_of_the_weight': 'ext_qsg402_0057',
449061                          'TGLExt.QuedaSemGeometria.the_arrow_is_the_sign_of_s': 'ext_qsg402_0052',
449062                          'TGLExt.QuedaSemGeometria.the_floor_is_the_post_and_is_never_touched': 'ext_qsg402_0058',
449063                          'TGLExt.QuedaSemGeometria.surrender_is_the_cost': 'ext_qsg402_0051',
449064                          'TGLExt.QuedaSemGeometria.relaxation_to_the_attractor': 'ext_qsg402_0050',
449065                          'TGLExt.QuedaSemGeometria.periodic_limit_is_constant': 'ext_qsg402_0049',
449066                          'TGLExt.QuedaSemGeometria.Smat_add_two_pi': 'ext_qsg402_0037',
449067                          'TGLExt.QuedaSemGeometria.Smat_pi': 'ext_qsg402_0039',
449068                          'TGLExt.QuedaSemGeometria.Smat_has_no_limit': 'ext_qsg402_0038',
449069                          'TGLExt.QuedaSemGeometria.the_two_regimes_of_one_orbit': 'ext_qsg402_0060',
449070                          'TGLExt.QuedaSemGeometria.the_labyrinth_reads_the_angle': 'ext_qsg402_0059',
449071                          'TGLExt.QuedaSemGeometria.IsotropicPost': 'ext_qsg402_0003',
449072                          'TGLExt.QuedaSemGeometria.clausius_everywhere_from_one_wedge_by_covariance': 'ext_qsg402_0042',
449073                          'TGLExt.QuedaSemGeometria.IsotropicPostOver': 'ext_qsg402_0012',
449074                          'TGLExt.QuedaSemGeometria.clausius_everywhere_from_base_wedges': 'ext_qsg402_0041',
449075                          'TGLExt.QuedaSemGeometria.isotropic_post_is_inhabited': 'ext_qsg402_0045',
449076                          'TGLExt.QuedaSemGeometria.covariance_is_load_bearing': 'ext_qsg402_0043',
449077                          'TGLExt.QuedaSemGeometria.namedAtlasH3_iff_all_indices': 'ext_qsg402_0046',
449078                          'TGLExt.QuedaSemGeometria.namedAtlasH3_of_one_screen': 'ext_qsg402_0047',
449079                          'TGLExt.QuedaSemGeometria.namedAtlasH3_of_one_screen_per_orbit': 'ext_qsg402_0048',
449080                          'TGLExt.QuedaSemGeometria.a_queda_sem_geometria': 'ext_qsg402_0040'},
449081             'support': {'TGLExt.DualScalingData': 'TGLExt/GlobalLiftLadder.lean',
449082                         'TGLExt.Fundacao.the_floor_fixes_the_cut': 'TGLExt/Fundacao.lean',
449083                         'TGLExt.FullStaticWitness': 'TGLExt/NoFullWitness.lean',
449084                         'TGLExt.diagFlow': 'TGLExt/BoundaryException.lean',
449085                         'TGLExt.permanent': 'TGLExt/ObserverInside.lean',
449086                         'TGLExt.observerProj': 'TGLExt/ObserverInside.lean',
449087                         'TGLExt.Smat': 'TGLExt/SMatrix.lean',
449088                         'TGLExt.boost': 'TGLExt/BisognanoWichmann.lean',
449089                         'TGLExt.IALDJones.orbit': 'TGLExt/IALDJones.lean',
449090                         'TGLExt.IALDJones.angular_orbit_periodic': 'TGLExt/IALDJones.lean',
449091                         'TGLExt.IALDJones.angular_orbit_no_limit': 'TGLExt/IALDJones.lean',
449092                         'TGLExt.IALDJones.orbit_tendsto_center': 'TGLExt/IALDJones.lean',
449093                         'ChatgptAudit.PolarPeriod016.AngularQuotientFaithful': 'TGLExt/O16/PolarMinimalPeriod_v2.lean',
449094                         'ChatgptAudit.PolarPeriod016.faithful_period_iff': 'TGLExt/O16/PolarMinimalPeriod_v2.lean',
449095                         'ChatgptAudit.Wick016.rotation_two_pi': 'TGLExt/O16/WickBoostRotation_v2.lean',
449096                         'ChatgptAudit.Wick016.wickW': 'TGLExt/O16/WickBoostRotation_v2.lean',
449097                         'ChatgptAudit.Wick016.complexBoost': 'TGLExt/O16/WickBoostRotation_v2.lean',
449098                         'TGLExt.Palavra.the_face_does_not_close': 'TGLExt/Palavra.lean',
449099                         'TGLExt.Palavra.the_read_face_closes': 'TGLExt/Palavra.lean',
449100                         'ChatgptAudit.F23CurvedFieldLigand.NamedAtlasH3': 'TGLExt/LiganteLeiCampoCurvo.lean'},
449101             'cited_outside': {},
449102             'auxiliaries_outside_the_composition': [],
449103             'context': {'path': 'TGLExt/Fundacao.lean', 'needles': ['não existe acima, o piso limita', 'cair sem fim']},
449104             'named_hypotheses_in_the_statement': True,
449105             'expected_ladder': 47015,
449106             'n_flags': 60,
449107             'n_flags_total': 118,
449108             'verbatins': ['v402_cun_36cfa0027565dcff', 'v402_cun_a1c4bae4a87aa173'],
449109             'baseline': {'version': 'v401', 'sha256': '1925cb691e933ae811933a6286b4acb9c25853ba2d89f926a6610d2d837eba01'}},
449110   'esperanca': {'stone': {'path': 'TGLExt/EsperancaCondicional.lean',
449111                           'sha256': '8579115333f84428751d0070579de425f3de6958ee5931e3d21214aec2890c2a',
449112                           'module': 'TGLExt.EsperancaCondicional'},
449113                 'unconditional': {'theorem': 'TGLExt.EsperancaCondicional.esperanca_condicional_e_nome', 'flag': 'ext_ecn402_0002'},
449114                 'key_theorem': {'theorem': 'TGLExt.EsperancaCondicional.the_name_of_the_unit_is_the_diagonal_expectation', 'flag': 'ext_ecn402_0012'},
449115                 'key_statement': 'nameOp rho* x = diagExpect x in M2(C): the Name of the unit is the diagonal expectation',
449116                 'theorems': {'TGLExt.EsperancaCondicional.RereadAddsNothing': 'ext_ecn402_0001',
449117                              'TGLExt.EsperancaCondicional.every_expectation_preserves_the_one': 'ext_ecn402_0003',
449118                              'TGLExt.EsperancaCondicional.every_name_preserves_the_one': 'ext_ecn402_0004',
449119                              'TGLExt.EsperancaCondicional.the_scalar_expectation_adds_nothing': 'ext_ecn402_0018',
449120                              'TGLExt.EsperancaCondicional.the_diagonal_expectation_adds_nothing': 'ext_ecn402_0006',
449121                              'TGLExt.EsperancaCondicional.the_parity_average_adds_nothing': 'ext_ecn402_0016',
449122                              'TGLExt.EsperancaCondicional.the_parity_average_preserves_the_one': 'ext_ecn402_0017',
449123                              'TGLExt.EsperancaCondicional.the_name_operator_adds_nothing': 'ext_ecn402_0013',
449124                              'TGLExt.EsperancaCondicional.the_observer_reading_adds_nothing': 'ext_ecn402_0015',
449125                              'TGLExt.EsperancaCondicional.rereading_the_name_adds_nothing': 'ext_ecn402_0005',
449126                              'TGLExt.EsperancaCondicional.the_name_memory_is_a_subalgebra': 'ext_ecn402_0010',
449127                              'TGLExt.EsperancaCondicional.the_name_preserves_the_one': 'ext_ecn402_0014',
449128                              'TGLExt.EsperancaCondicional.the_name_of_the_unit_is_the_diagonal_expectation': 'ext_ecn402_0012',
449129                              'TGLExt.EsperancaCondicional.the_name_of_the_unit_is_bimodular': 'ext_ecn402_0011',
449130                              'TGLExt.EsperancaCondicional.the_mirror_compression_is_the_expectation': 'ext_ecn402_0008',
449131                              'TGLExt.EsperancaCondicional.the_mirror_compression_is_the_name': 'ext_ecn402_0009',
449132                              'TGLExt.EsperancaCondicional.the_index_of_the_name_is_one_over_beta': 'ext_ecn402_0007',
449133                              'TGLExt.EsperancaCondicional.esperanca_condicional_e_nome': 'ext_ecn402_0002'},
449134                 'support': {'TGLExt.nameOp': 'TGLExt/TheNameOperator.lean',
449135                             'TGLExt.diagExpect': 'TGLExt/CondExpect.lean',
449136                             'TGLExt.trExpect': 'TGLExt/CondExpect.lean',
449137                             'TGLExt.eD': 'TGLExt/CondExpect.lean',
449138                             'TGLExt.eTr': 'TGLExt/CondExpect.lean',
449139                             'TGLExt.Lmul': 'TGLExt/LeftRight.lean',
449140                             'TGLExt.Posto.rhoStar': 'TGLExt/Posto.lean',
449141                             'TGLExt.PostoAdendo.A1c_nameOp_rhoStar_eq_diagExpect': 'TGLExt/PostoAdendo.lean',
449142                             'TGL.NameIndex.ppIndex': 'TGL/NameIndex.lean',
449143                             'TGL.NameIndex.IsPPLowerBound': 'TGL/NameIndex.lean',
449144                             'TGLExt.projPlus': 'TGLExt/TheAngleIsTheProjection.lean',
449145                             'TGLExt.angFamily': 'TGLExt/TheAngleIsTheProjection.lean',
449146                             'TGLExt.observing_adds_nothing': 'TGLExt/TheObserverReadsTheAngle.lean',
449147                             'TGLExt.IALDJones.iald_reads_the_expectation': 'TGLExt/IALDJones.lean'},
449148                 'cited_outside': {},
449149                 'auxiliaries_outside_the_composition': [],
449150                 'context': {'path': 'TGL/NameIndex.lean', 'needles': ['e_Nome = projecao de Jones = espelho']},
449151                 'named_hypotheses_in_the_statement': True,
449152                 'expected_ladder': 47015,
449153                 'n_flags': 18,
449154                 'n_flags_total': 118,
449155                 'verbatins': ['v402_cun_5d3976cd0cc10dc8', 'v402_cun_a1c4bae4a87aa173'],
449156                 'baseline': {'version': 'v401', 'sha256': '1925cb691e933ae811933a6286b4acb9c25853ba2d89f926a6610d2d837eba01'}}}
449157  _V402_TEXTS = {'ponte': {'estatuto': '[REAL] os termos do kernel (os 32 itens do contrato da pedra PonteDaEscalaDual, lidos a cada rito, no trio; a estrela '
449158                         'lift_mass_not_selected: dois invariantes mu^2 distintos dao duas realizacoes equivariantes distintas com o MESMO p+) e o '
449159                         'calculo no modelo longitudinal (E, p), c = 1, p+ = E + p, p- = E - p, theta_s = boost(-s), com beta = alfa CODATA 2018 x '
449160                         "sqrt(e) em runtime (nunca literal); [KNOWN] a lei de escala de Takesaki (tau . theta_s = e^{-s} . tau) e' CAMPO da estrutura "
449161                         'DualScalingData; Bisognano-Wichmann (1975/76) identifica o gerador do boost da cunha com o fluxo modular (a costura esta '
449162                         'escrita no modulo BisognanoWichmann embutido); a relatividade restrita; [DERIVED] a realizacao explicita da lei de escala '
449163                         'como acao do boost sobre p+ (a instancia momentumScaling E a estrutura real do kernel, nao uma copia local) e o levantamento '
449164                         "NAO canonico lift D mu^2 a; [OPEN] H_BW (a rapidez e' o tempo modular de BW, 2 pi), H_cal (este p+ e' a energia de UM corpo; "
449165                         'a escolha de mu^2), H3 (Clausius em toda direcao nula), a assinatura (a positividade completa da a metrica induzida (4,0), '
449166                         'nao (1,3)) e rank c = 4 (H2); [INPUT] a ORDEM 025 ao Codex (sha16 3fd2b5a801071343) e o exame independente da gerencia c1 '
449167                         '(INTEGRAR_COM_ERRATA_AO_LADO); as erratas E1 a E4 estao ditas ao lado, em nome proprio da gerencia c1',
449168             'escopo': "[DERIVED] sobre os dados da escala dual (a lei de Takesaki e' campo da estrutura): (1) a escala e' realizada como o boost "
449169                       "longitudinal sobre (E, p): p+ escala por e^{-s}, p- por e^{+s}, e m^2 = p+ p- = E^2 - p^2 e' invariante; (2) a energia E e' a "
449170                       "LEITURA do observador e muda com s (E = (e^{-s} p+ + e^{s} p-)/2); (3) a massa NAO e' selecionada pela lei de escala: dois "
449171                       'mu^2 distintos com o mesmo p+ dao realizacoes distintas (lift_mass_not_selected), e um peso positivo que escala por e^{-s} '
449172                       "nunca e' invariante (positive_weight_cannot_be_invariant_mass): H_tau na forma literal (tau e' a massa de Newton) e' REFUTADA "
449173                       "no kernel, tau so' pode ser p+; (4) Inertial nesta instancia e' o VETOR ZERO (E2); (5) rest_energy_eq_mc2 e' algebra real com "
449174                       "premissas explicitas e a composicao e' lift_rest_energy, do REPOUSO, c = 1, condicionada a mu^2 e a tau = m (E3); (6) existe "
449175                       'realizacao positiva no nucleo canonico (traco finito positivo), para todo mu^2 >= 0 (core_positive_realization_exists)',
449176             'limites': ["[REAL] a lei de escala de Takesaki e' DADO (campo de DualScalingData, [KNOWN]); a ponte REALIZA a lei como a acao de um "
449177                         'boost 2 x 2 sobre (E, p) (o mesmo TGLExt.boost, relido em (E, p) com metrica E^2 - p^2 e rapidez -s) e nao acrescenta lei '
449178                         "fisica; a identificacao da escala dual com o fluxo modular de Bisognano-Wichmann (rapidez = 2 pi t) e' H_BW, NOMEADA [OPEN]",
449179                         '[REAL] este registro NAO prova a primeira lei de Newton nem identifica o p+ do traco canonico com a energia de um corpo '
449180                         "(H_cal, [OPEN]); nenhuma dimensao, assinatura, Einstein-H3 ou identificacao empirica segue da ponte; E = mc^2 e' [KNOWN] "
449181                         "(relatividade restrita), nao e' composta da escala (E3)",
449182                         "E1 -- H_tau na forma literal («tau e' a massa de Newton e a metrica de Einstein», como a v401 a escreveu) e' REFUTADA no "
449183                         "kernel: positive_weight_cannot_be_invariant_mass (um peso positivo que escala por e^{-s} nunca e' invariante na propria "
449184                         'orbita) e lift_mass_not_selected (dois invariantes mu^2 distintos dao duas realizacoes equivariantes DISTINTAS com o MESMO '
449185                         "p+). tau so' pode ser p+ (a energia da frente de luz) e a massa e' dado livre. H_tau decompoe-se em pendencias NOMEADAS "
449186                         "[OPEN]: H_BW (a rapidez e' o tempo modular de Bisognano-Wichmann, 2 pi), H_cal (este p+ e' a energia de UM corpo; a escolha "
449187                         'de mu^2), H3 (Clausius em toda direcao nula) e as dividas do adendo de 03-04/09 (a positividade completa da a metrica '
449188                         'induzida (4,0), nao (1,3); rank c = 4, o H2 nao sai de graca)',
449189                         "E2 -- «Inertial» nesta instancia (momentumScaling) e' o VETOR ZERO (fixo por todo boost: p+ = 0 e p- = 0), nao «movimento "
449190                         "livre»: a leitura de que a inercia implica p+ = 0 nao e' fisica da primeira lei; a lacuna de que a rapidez nao e' "
449191                         "automaticamente o tempo modular de BW e' H_BW, NOMEADA [OPEN]",
449192                         "E3 -- nunca ler como E = mc^2 composta da escala: rest_energy_eq_mc2 e' algebra real com premissas explicitas (casca, "
449193                         "repouso, E >= 0, m >= 0; c > 0 nao e' usado); a composicao e' lift_rest_energy (c = 1), do REPOUSO, condicionada a mu^2 e a "
449194                         'tau = m',
449195                         'E4 -- proveniencia: a entrega do Codex compilou contra o kernel do Nos v400 e contra a copia superada da pedra '
449196                         "FalsidadeDaInercia (8a3a1c0baa8b7faf, so' docstrings diferem); o revisor recompilou no kernel v401 com a pedra instalada "
449197                         '(9f6efcb2a0987e18): rc 0, 40 #print axioms no trio, .olean identico',
449198                         "o modulo do Codex declara set_option maxHeartbeats 2000000 (dito, condicao C3 do exame); entrou SO' o arquivo .lean "
449199                         "(condicao C1): nenhum outro arquivo da entrega e' copiado",
449200                         "o calculo e' numerico em dupla precisao e CONFERE os teoremas no modelo longitudinal, nao os prova: quem prova e' o kernel; "
449201                         "validade no kernel nao e' creditacao; o gate nao se move; nao e' teste: nao acrescenta rito, dado nem desfecho"],
449202             'diz': ['a pedra PonteDaEscalaDual esta no kernel do rito, no trio, com bandeiras e proveniencia no modulo da pedra; os teoremas do '
449203                     'contrato sao lidos deste kernel',
449204                     'o calculo, com beta = alfa CODATA 2018 x sqrt(e) (um dado, dois nomes), concorda com os teoremas no modelo longitudinal: m^2 = '
449205                     "p+ p- e' invariante sob p+- -> e^{-+s} p+-, a energia muda com o observador, a massa NAO e' selecionada pela lei (dois mu^2 com "
449206                     "o mesmo p+), um peso positivo nao e' invariante, e o repouso e' condicao sobre tau e mu^2",
449207                     'as erratas E1 a E4 da integracao estao ditas ao lado, em nome proprio da gerencia c1; H_BW, H_cal, H3, a assinatura e rank c = 4 '
449208                     'seguem NOMEADAS [OPEN]'],
449209             'nao_diz': ["que tau seja a massa de Newton (H_tau na forma literal e' REFUTADA no kernel)",
449210                         'que a escala dual seja o fluxo modular de Bisognano-Wichmann (H_BW, [OPEN])',
449211                         'que o p+ do traco canonico seja a energia de um corpo (H_cal, [OPEN])',
449212                         'que E = mc^2 seja composta da escala (E3)',
449213                         'que a pedra prove Newton, a assinatura (1,3) ou rank c = 4',
449214                         'que isto seja um teste: nao ha desfecho experimental',
449215                         'que a gravidade quantica esteja creditada na natureza'],
449216             'extras': {'named_pending': [{'name': 'H_BW',
449217                                           'status': 'OPEN',
449218                                           'content': 'the rapidity is the Bisognano-Wichmann modular time (2 pi t): the dual action IS the modular '
449219                                                      'group of the wedge'},
449220                                          {'name': 'H_cal',
449221                                           'status': 'OPEN',
449222                                           'content': 'this p+ (the canonical core trace) is the energy of ONE body: units and the choice of mu^2'},
449223                                          {'name': 'H3', 'status': 'OPEN', 'content': 'Clausius with conserved T in every null direction'},
449224                                          {'name': 'signature',
449225                                           'status': 'OPEN',
449226                                           'content': 'complete positivity gives the induced metric (4,0), not (1,3) (adendo of 03-04/09, debt 1)'},
449227                                          {'name': 'rank_c_4',
449228                                           'status': 'OPEN',
449229                                           'content': 'rank c = 4 is a condition (H2), not a consequence (adendo of 03-04/09, debt 2)'}],
449230                        'literal_h_tau': {'status': 'REFUTED_IN_THE_KERNEL',
449231                                          'by': ['positive_weight_cannot_be_invariant_mass', 'lift_mass_not_selected'],
449232                                          'meaning': 'tau can only be p+ (the light-front energy); the invariant mass is free data'},
449233                        'erratas_ao_lado': ["E1 -- H_tau na forma literal («tau e' a massa de Newton e a metrica de Einstein», como a v401 a escreveu) "
449234                                            "e' REFUTADA no kernel: positive_weight_cannot_be_invariant_mass (um peso positivo que escala por e^{-s} "
449235                                            "nunca e' invariante na propria orbita) e lift_mass_not_selected (dois invariantes mu^2 distintos dao duas "
449236                                            "realizacoes equivariantes DISTINTAS com o MESMO p+). tau so' pode ser p+ (a energia da frente de luz) e a "
449237                                            "massa e' dado livre. H_tau decompoe-se em pendencias NOMEADAS [OPEN]: H_BW (a rapidez e' o tempo modular "
449238                                            "de Bisognano-Wichmann, 2 pi), H_cal (este p+ e' a energia de UM corpo; a escolha de mu^2), H3 (Clausius "
449239                                            'em toda direcao nula) e as dividas do adendo de 03-04/09 (a positividade completa da a metrica induzida '
449240                                            '(4,0), nao (1,3); rank c = 4, o H2 nao sai de graca)',
449241                                            "E2 -- «Inertial» nesta instancia (momentumScaling) e' o VETOR ZERO (fixo por todo boost: p+ = 0 e p- = "
449242                                            "0), nao «movimento livre»: a leitura de que a inercia implica p+ = 0 nao e' fisica da primeira lei; a "
449243                                            "lacuna de que a rapidez nao e' automaticamente o tempo modular de BW e' H_BW, NOMEADA [OPEN]",
449244                                            "E3 -- nunca ler como E = mc^2 composta da escala: rest_energy_eq_mc2 e' algebra real com premissas "
449245                                            "explicitas (casca, repouso, E >= 0, m >= 0; c > 0 nao e' usado); a composicao e' lift_rest_energy (c = "
449246                                            '1), do REPOUSO, condicionada a mu^2 e a tau = m',
449247                                            'E4 -- proveniencia: a entrega do Codex compilou contra o kernel do Nos v400 e contra a copia superada da '
449248                                            "pedra FalsidadeDaInercia (8a3a1c0baa8b7faf, so' docstrings diferem); o revisor recompilou no kernel v401 "
449249                                            'com a pedra instalada (9f6efcb2a0987e18): rc 0, 40 #print axioms no trio, .olean identico'],
449250                        'assinatura_das_erratas': 'gerencia c1, em nome proprio, 26/10/2026',
449251                        'codex_order': {'ordem': '025',
449252                                        'sha16': '3fd2b5a801071343',
449253                                        'exame': 'INTEGRAR_COM_ERRATA_AO_LADO',
449254                                        'condicoes': ['C1 only the .lean enters',
449255                                                      'C2 CITACOES/applied stay out',
449256                                                      'C3 module name provisional; maxHeartbeats 2000000 said']},
449257                        'maxheartbeats_ponte': 2000000},
449258             'veredito_ok': 'TGL_PONTE_DA_ESCALA_DUAL_V402__THE_DUAL_SCALING_LAW_REALIZED_AS_THE_LONGITUDINAL_BOOST_ON_E_P__MASS_SQUARED_IS_THE_INVARIANT_PPLUS_PMINUS__ENERGY_IS_THE_READING__THE_MASS_IS_NOT_SELECTED_BY_THE_LAW__THE_LITERAL_H_TAU_IS_REFUTED_IN_THE_KERNEL__READ_AGAINST_THE_KERNEL_TRIO_AT_BETA_ALPHA_SQRT_E__H_BW_H_CAL_H3_THE_SIGNATURE_AND_RANK_C_ARE_OPEN__KERNEL_VALIDITY_IS_NOT_CREDITATION__GATE_UNMOVED'},
449259   'queda': {'estatuto': '[REAL] os termos do kernel (os 25 itens do contrato da pedra QuedaSemGeometria, lidos a cada rito, no trio; a composicao '
449260                         'a_queda_sem_geometria e a estrela the_fall_is_strictly_anti) e o calculo no modelo oneScaling (tau = id, theta_s = e^{-s}), '
449261                         'no fluxo diagonal e na matriz-S, com beta = alfa CODATA 2018 x sqrt(e) em runtime (nunca literal); [KNOWN] a lei de escala '
449262                         'de Takesaki como campo da estrutura DualScalingData; a isotropia do vacuo de Bisognano-Wichmann / covariancia de Poincare '
449263                         '(motivacao de IsotropicPost, NAO termo do kernel); [INPUT] a fala de 26/10/2026 (sha16 36cfa0027565dcff: «o Um quando se põe '
449264                         'realiza a operação "input"»; a parabola do labirinto) e «é isso, faça a prova, prossiga.» (sha16 a1c4bae4a87aa173); [ONTO] a '
449265                         "leitura 1 + 3 (a direcao do Um posto e' a seta da queda da fase, nao do espaco; o resto e' isotropico), o labirinto como o "
449266                         'regime angular e a queda como o regime da face; [OPEN] que o parametro s da acao dual seja a fase de um corpo fisico; a '
449267                         'dimensao 3; o IsotropicPost do atlas curvo; a H3 em toda tela e direcao',
449268             'escopo': "[DERIVED] sobre os dados da escala dual (M e' um tipo nu: nenhuma metrica, topologia ou acao geometrica): o peso cai "
449269                       "ESTRITAMENTE e sem fim (tau(theta_s m) = e^{-s} tau m, estritamente decrescente; a queda, em nats, e' s); a seta e' o sinal de "
449270                       "s; a queda depende so' do peso, nao do portador; o CHAO e' o POSTO (peso 1 = omega(I), o corte a = 0), nunca o infimo 0 (o 0 "
449271                       "e' o abismo, nunca tocado); a entrega CUSTA (t . beta . g > 0, e^{-t beta g} < 1 e abaixo de todo epsilon); o fluxo diagonal "
449272                       "relaxa ao atrator; o regime ANGULAR so' le (a matriz-S e' periodica em 2 pi e nao tem limite) enquanto o regime da FACE tem "
449273                       'limite; a isotropia entra como hipotese NOMEADA (IsotropicPost): uma tela por orbita basta para a H3 em todo o atlas, e a '
449274                       "covariancia e' CARGA (covariance_is_load_bearing)",
449275             'limites': ["[REAL] a lei de escala de Takesaki e' DADO (campo de DualScalingData, [KNOWN]); a pedra COMPOE por citacao termos que o "
449276                         'kernel ja tem (Fundacao, NoFullWitness, TheGreatAttractor, IALDJones, Palavra, a ligante da lei de campo curva) e a '
449277                         "matematica nova e' so' de COLA; o parametro s da acao dual como fase de um corpo fisico e' [OPEN] e nenhum termo o faz",
449278                         "[REAL] IsotropicPost e' hipotese NOMEADA, nao termo do kernel: num atlas curvo nenhum grupo leva um ponto noutro (so' a "
449279                         "versao uma tela por orbita), e a H3 NAO e' automatica (AuditF23Flat.s8_h3_is_load_bearing: com fonte anisotropica ela "
449280                         "falha); a dimensao 3 NAO e' provada; o 1 + 3 e' leitura [ONTO]",
449281                         "[REAL] o chao e' o POSTO (peso 1), nunca o infimo 0 [decisao da gerencia c1, 26/10/2026, ratificavel pelo operador]: a queda "
449282                         "de que fala a fala («porque vc sabe que tem um chão, então relaxa») e' a queda do que NAO e' o posto "
449283                         '(no_post_before_the_impression, da FalsidadeDaInercia v401); o kernel diz na Fundacao «não existe acima, o piso limita» '
449284                         '(cunhagem de 07/10, sha16 e2a915e23692f85c) e este registro CONFERE que o texto esta no kernel embutido',
449285                         '[INPUT/ONTO] a fala de 26/10 (sha16 36cfa0027565dcff) e a parabola do labirinto sao do operador, com a grafia dele; a '
449286                         "polissemia entre «queda» geometrica e a queda da fase e' dita: a pedra tipa a queda do PESO, sem geometria; o titulo "
449287                         "«Lorentz vem da queda da fase» e' do escriba (E5 do adendo), nao do operador",
449288                         "o calculo e' numerico em dupla precisao e CONFERE os teoremas no modelo oneScaling, no fluxo diagonal e na matriz-S, nao os "
449289                         "prova: quem prova e' o kernel; validade no kernel nao e' creditacao; o gate nao se move; nao e' teste: nao acrescenta rito, "
449290                         'dado nem desfecho'],
449291             'diz': ['a pedra QuedaSemGeometria esta no kernel do rito, no trio, com bandeiras e proveniencia no modulo da pedra; a composicao e os '
449292                     'teoremas do contrato sao lidos deste kernel',
449293                     "o calculo, com beta = alfa CODATA 2018 x sqrt(e), concorda com os teoremas: o peso cai estritamente (nats = s), a seta e' o "
449294                     "sinal de s, o chao e' o posto (e^{-a} = 1 so' em a = 0; o zero nunca e' tocado), a entrega custa (t . beta . g > 0), o fluxo "
449295                     "diagonal relaxa ao atrator, o regime angular so' le (periodico, sem limite) e a isotropia e' carga de um modelo finito",
449296                     'a decisao da gerencia sobre o chao (o posto, nunca o 0) e a de manter IsotropicPost como hipotese NOMEADA estao ditas, '
449297                     'ratificaveis pelo operador'],
449298             'nao_diz': ["que a dimensao do espaco seja 3 (a leitura 1 + 3 e' [ONTO])",
449299                         'que IsotropicPost seja termo do kernel ou valha no atlas curvo (hipotese NOMEADA, [OPEN])',
449300                         'que a H3 valha em toda tela e direcao',
449301                         'que o parametro s seja a fase de um corpo fisico ([OPEN])',
449302                         'que a queda aqui seja uma forca ou uma queda no espaco: a pedra tipa a perda de peso, sem geometria',
449303                         'que isto seja um teste: nao ha desfecho experimental',
449304                         'que a gravidade quantica esteja creditada na natureza'],
449305             'extras': {'named_hypothesis': {'name': 'IsotropicPost',
449306                                             'status': 'OPEN',
449307                                             'content': 'a group acting transitively on the screens with a covariant predicate: Clausius at one wedge '
449308                                                        'reaches every wedge by covariance',
449309                                             'used_by_a_theorem_as_a_hypothesis_of_the_statement': True},
449310                        'floor': {'is': 'the post (weight 1 = omega(I), the cut a = 0)',
449311                                  'is_never': 'the infimum 0 (the abyss)',
449312                                  'decision': 'gerencia c1, 26/10/2026, ratifiable by the operator'},
449313                        'reading_1_plus_3': {'status': 'ONTO',
449314                                             'content': 'the direction of the posted One is the arrow of the fall of the phase, not of space; the rest '
449315                                                        'is isotropic',
449316                                             'dimension_three_proved': False},
449317                        'operator_question_and_answer_26oct': {'pergunta': 'o Um posto tem direcao?',
449318                                                               'resposta': 'a seta da queda da fase, nao do espaco',
449319                                                               'estatuto': '[INPUT (a pergunta, do operador, na sessao de 26/10/2026) / ONTO (a '
449320                                                                           'resposta, leitura da gerencia c1)]',
449321                                                               'declarado': 'a pergunta e a resposta nao tem arquivo verbatim no acervo desta cadeia: '
449322                                                                            'sao registradas como a gerencia c1 as guardou [DECLARADO]; a fala 1 '
449323                                                                            '(sha16 36cfa0027565dcff) traz a base verbatim: «então tem direção, mas '
449324                                                                            'não é gemétrica»'},
````
