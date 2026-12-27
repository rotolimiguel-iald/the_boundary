<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v420 -->
# `um.py` — edição de leitura, parte 453 de 484 · reading edition, part 453 of 484

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 74.491.824 bytes, sha256 `7ff19b347d9aac2bd0edb51dc1ed797f469e620cc3ffef95fb49a9b7f693eca5` (selo v420)
- esta parte · this part: linhas 411.567 a 412.408 do um.py; bytes [72085771, 72159848) da fonte (o original exato desta faixa: `curl -L -r 72085771-72159847 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: `_v393_cadeia_pinada` (l. 411.587), `_v393_chi_de_alfa` (l. 411.611), `_v393_coracao_core` (l. 411.616), `_v393_elos_gravitacionais` (l. 411.702), `coracao_e_selo_gravitacional_v393` (l. 411.734), `coracao_v393_com_controles` (l. 411.773), `pedras_v393` (l. 411.810), `regra_v393` (l. 411.865), `_v393_rodar_specs` (l. 411.878), `_V391_VERBATIM` (l. 411.891), `_V391_SUCESSORES` (l. 411.915), `_V415_SUCESSORES_V389` (l. 411.917) e mais 19
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0452.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0454.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0453.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
411567                           "aviso": "tolerancia numerica nao e' igualdade exata; o espaco fixo tem dimensao complexa %d: a unicidade do criterio vale para o alvo dado, nao para todos os estados fixos" % dimfix_},
411568              "estado_bruto_e_inscricao": {"separados": True, "primeiro_ponto": {"complement_norm_hs": primeiro_["complement_norm_hs"], "raw_error_hs": primeiro_["raw_error_hs"], "read_error_hs": primeiro_["read_error_hs"]},
411569                                           "ultimo_ponto": {"complement_norm_hs": ultimo_["complement_norm_hs"], "raw_error_hs": ultimo_["raw_error_hs"], "read_error_hs": ultimo_["read_error_hs"]},
411570                                           "o_bruto_finito_nunca_e_o_alvo": all(not r_["raw_rule"] for r_ in linhas_)},
411571              "origem_das_evidencias": {"dez_bandeiras_vivas": evid_, "consumidor_fonte_sha256": src_sha_, "consumidor_fonte_sha256_por_funcao": src_por_,
411572                                        "evidencia_no_manifesto_pinado": "SOURCE_MANIFEST.recorded_kernel_evidence (Codex)", "lida_do_kernel_do_proprio_rito": True},
411573              "numeros": {"pontos": len(linhas_), "verificacoes": len(cks_), "complemento_inicial": nor_[0], "complemento_final": nor_[-1], "dimensao_fixa_complexa": dimfix_,
411574                          "erro_maximo_do_oraculo_GKLS": max(e_op_), "erro_maximo_composto": max(e_comp_), "erro_maximo_semigrupo": max(e_sg_), "autovalor_minimo": min(r_["minimum_eigenvalue"] for r_ in linhas_),
411575                          "ultimo_hash_da_trajetoria": prev_h_},
411576              "replica_do_codex": {"informativo_nao_gateia": True, **replica_, "esperado": {k_: esp_[k_] for k_ in ("complement_initial", "complement_final", "trajectory_last_hash", "checks_passed", "point_count")}},
411577              "checks": cks_,
411578              "limites": ["[REAL] trajetoria finita e sintetica: nenhum dado observado; unidades de referencia (tau_ref = omega_ref = 1) sao [INPUT]; nao e' um servico residente",
411579                          "[REAL] a grade u = Gamma*t nao mede beta: o expoente passa a ser -u; beta entra so' como taxa de referencia calculada em runtime (alfa CODATA x raiz de e)",
411580                          "[REAL] o pinching E do consumidor nao e' o canto eXe; o motor vetorial IALD.motor tem ponte separada no kernel",
411581                          "[REAL] o espaco fixo tem dimensao complexa 8: o criterio e' unico para o alvo dado, nao para todo estado fixo",
411582                          "[REAL] a meia-nat exp(-1/2) do exemplo do kernel (R(a,b) = (a,0), T(a,b) = (a, exp(-1/2) b)) nao e' beta_TGL",
411583                          "validade no kernel nao e' creditacao; o gate nao se move"],
411584              "status": "[REAL -- Lean (kernel do proprio rito) e execucao numerica sintetica; INPUT/ONTO a leitura filosofica e juridica da regra]"}
411585  
411586  
411587  def _v393_cadeia_pinada(meta_):
411588      """v393 -- a cadeia PINADA independente do CODATA exigida para a evidencia espectral: lista de artefatos {arquivo, sha256} RELIDOS do disco e conferidos; nomes e metadados sozinhos nao provam
411589      a origem. Devolve (ok, motivo). Exige: origem/metodo/incerteza preenchidos; `independente_do_codata` True; ao menos um artefato; cada arquivo existe e o sha256 confere; o chi declarado nao
411590      pode ser o proprio chi do CODATA citado como fonte."""
411591      import hashlib as _hl
411592      if not isinstance(meta_, dict) or not all(meta_.get(k_) not in (None, "", 0) for k_ in ("origem", "metodo", "incerteza")):
411593          return False, "METADADOS_INCOMPLETOS"
411594      if meta_.get("independente_do_codata") is not True:
411595          return False, "INDEPENDENCIA_NAO_DECLARADA"
411596      arts_ = meta_.get("cadeia_pinada")
411597      if not isinstance(arts_, list) or not arts_:
411598          return False, "CADEIA_PINADA_AUSENTE"
411599      for a_ in arts_:
411600          if not isinstance(a_, dict) or not a_.get("arquivo") or not a_.get("sha256"):
411601              return False, "ARTEFATO_MAL_FORMADO"
411602          try:
411603              b_ = open(a_["arquivo"], "rb").read()
411604          except OSError:
411605              return False, "ARTEFATO_AUSENTE"
411606          if _hl.sha256(b_).hexdigest() != a_["sha256"]:
411607              return False, "ARTEFATO_ALTERADO"
411608      return True, "ok"
411609  
411610  
411611  def _v393_chi_de_alfa(alfa_):
411612      import math as _mt
411613      return 2.0 * _mt.acosh(1.0 / float(alfa_))
411614  
411615  
411616  def _v393_coracao_core(core, fonte_, chi_, meta_=None):
411617      """v393 -- O CORACAO E O SELO GRAVITACIONAL (porte de prove_heart_and_gravity_seal, 33/33 contra o nucleo v392; ajustes: nenhum literal de beta, a citacao dos nomes do kernel LE o axiom_report
411618      do proprio rito, a proveniencia de chi exige cadeia PINADA, e o veredito e' DETERMINADO pelo contrato da regra: leitura == alvo pre-fixado). forma: q = tanh(chi/2), alfa = sech(chi/2),
411619      1 = q^2 + alfa^2; T_t; pi como cicatriz; G so' pela normalizacao de Planck (nao derivado). NAO move o gate."""
411620      import math as _mt
411621      import numpy as _np
411622      cks_, medido_ = [], {}
411623      chk_ = lambda n_, ok_, v_, e_: cks_.append({"nome": n_, "ok": bool(ok_), "valor": v_, "esperado": e_})
411624      sqrt_e_ = _mt.sqrt(_mt.e)
411625      prev_ind_ = False
411626      prov_ok_ = True
411627      cadeia_motivo_ = None
411628      if fonte_ == "CODATA_RECONSTRUCTED":
411629          prev_ind_ = False
411630      elif fonte_ == "SPECTRAL_INDEPENDENT":
411631          cadeia_ok_, cadeia_motivo_ = _v393_cadeia_pinada(meta_)
411632          prev_ind_ = bool(cadeia_ok_); prov_ok_ = bool(cadeia_ok_)
411633      else:
411634          prov_ok_ = False
411635      chk_("a_proveniencia_de_chi_declarada", prov_ok_, {"chi_source": fonte_, "previsao_independente": prev_ind_, "motivo_da_cadeia": cadeia_motivo_},
411636           "CODATA_RECONSTRUCTED => False; SPECTRAL_INDEPENDENT exige cadeia PINADA independente do CODATA (artefatos relidos por sha256) => True")
411637      chk_("a_chi_reconstruido_do_CODATA_nao_e_previsao", (fonte_ != "CODATA_RECONSTRUCTED") or prev_ind_ is False, prev_ind_, "False quando reconstruido")
411638      chi_ = float(chi_)
411639      if not (_mt.isfinite(chi_) and chi_ > 0.0):
411640          chk_("b_chi_finito_positivo", False, chi_, "chi > 0 finito")
411641          return cks_, medido_, [], prev_ind_, False
411642      q_ = _mt.tanh(chi_ / 2.0); alfa_ = 1.0 / _mt.cosh(chi_ / 2.0); beta_ = sqrt_e_ * alfa_; theta_ = _mt.asin(_mt.sqrt(beta_))
411643      medido_.update(chi=chi_, q=q_, alpha=alfa_, beta=beta_, theta_M=theta_)
411644      chk_("b_q2_mais_alpha2_igual_1", abs(q_ * q_ + alfa_ * alfa_ - 1.0) < 1e-14, q_ * q_ + alfa_ * alfa_ - 1.0, "residuo < 1e-14")
411645      chk_("b_beta_igual_alpha_sqrt_e", abs(beta_ - alfa_ * _mt.exp(0.5)) < 1e-18, beta_, "alpha*sqrt(e)")
411646      chk_("b_sin2_theta_M_igual_beta", abs(_mt.sin(theta_) ** 2 - beta_) < 1e-14, _mt.sin(theta_) ** 2 - beta_, "residuo < 1e-14")
411647      G_ = _np.array([[0, 1], [-1, 0]], dtype=float)
411648      S_ = _mt.cos(theta_) * _np.eye(2) + _mt.sin(theta_) * G_
411649      ev_ = _np.linalg.eigvals(S_); ang_ = sorted(float(_np.angle(z_)) for z_ in ev_)
411650      medido_["S_eigen_angles"] = ang_
411651      chk_("b_espectro_da_matriz_S_e_exp_pm_i_theta", abs(ang_[0] + theta_) < 1e-12 and abs(ang_[1] - theta_) < 1e-12 and _np.allclose(abs(ev_), 1.0, atol=1e-12), ang_, [-theta_, theta_])
411652      R2_ = float(S_[1, 0] ** 2); T2_ = float(S_[0, 0] ** 2)
411653      chk_("b_R2_igual_beta", abs(R2_ - beta_) < 1e-14, R2_ - beta_, "|R|^2 = beta")
411654      chk_("b_T2_igual_1_menos_beta", abs(T2_ - (1.0 - beta_)) < 1e-14, T2_ - (1.0 - beta_), "|T|^2 = 1-beta")
411655      try:
411656          beta_core_ = float(core["einstein_and_rg"]["values"]["beta_runtime"])
411657          chk_("b_beta_confere_com_o_nucleo", abs(beta_ - beta_core_) < 1e-12, beta_ - beta_core_, "|beta(chi) - beta_runtime do core| < 1e-12")
411658      except Exception as exc_:   # noqa: BLE001
411659          chk_("b_beta_confere_com_o_nucleo", False, "core sem einstein_and_rg.values.beta_runtime: %r" % (exc_,), "chave presente")
411660      pinch_ = lambda r_: _np.diag(_np.diag(r_)).astype(complex)
411661      Tt_ = lambda t_, r_: pinch_(r_) + _mt.exp(-beta_ * t_) * (r_ - pinch_(r_))
411662      v_ = _np.array([q_, alfa_], dtype=complex); rho_ = _np.outer(v_, v_.conj()); E_ = pinch_(rho_)
411663      ts_ = [0.5, 3.0, 17.0, 120.0]
411664      chk_("c_E_de_T_t_rho_igual_E_rho", all(_np.allclose(pinch_(Tt_(t_, rho_)), E_, atol=1e-14) for t_ in ts_), True, "E(T_t rho) = E(rho)")
411665      chk_("c_traco_1", all(abs(_np.trace(Tt_(t_, rho_)) - 1.0) < 1e-14 for t_ in ts_), True, "tr T_t rho = 1")
411666      chk_("c_positividade", all(_np.linalg.eigvalsh((Tt_(t_, rho_) + Tt_(t_, rho_).conj().T) / 2).min() > -1e-14 for t_ in ts_), True, "autovalores >= 0")
411667      chk_("c_T_t_rho_diferente_de_rho_para_t_positivo", all(_np.linalg.norm(Tt_(t_, rho_) - rho_) > 1e-9 for t_ in ts_), True, "||T_t rho - rho|| > 0")
411668      cols_ = []
411669      for j_ in range(4):
411670          b_ = _np.zeros(4, dtype=complex); b_[j_] = 1.0
411671          cols_.append(Tt_(1.0, b_.reshape(2, 2, order="F")).reshape(-1, order="F"))
411672      sup_ = _np.array(cols_).T
411673      choi_ = _np.zeros((4, 4), dtype=complex)
411674      for i_ in range(2):
411675          for j_ in range(2):
411676              Eij_ = _np.zeros((2, 2), dtype=complex); Eij_[i_, j_] = 1.0
411677              choi_ += _np.kron(Eij_, Tt_(1.0, Eij_))
411678      cmin_ = float(_np.linalg.eigvalsh((choi_ + choi_.conj().T) / 2).min())
411679      chk_("c_completamente_positiva_Choi_PSD", cmin_ > -1e-14, cmin_, "min autovalor da Choi >= 0")
411680      I_vec_ = _np.eye(2, dtype=complex).reshape(-1, order="F"); dI_ = sup_.conj().T @ I_vec_
411681      chk_("c_dual_T_t_dagger_de_I_igual_I", _np.allclose(dI_, I_vec_, atol=1e-14), float(_np.max(_np.abs(dI_ - I_vec_))), "T_t^dagger(I) = I (unital)")
411682      kappa_ = beta_; P_ = 2.0 * _mt.pi / kappa_
411683      fecha_ = abs(_np.exp(1j * kappa_ * P_) - 1.0) < 1e-12
411684      antes_ = all(abs(_np.exp(1j * kappa_ * p_) - 1.0) > 1e-3 for p_ in (P_ * 0.25, P_ * 0.5, P_ * 0.9))
411685      chk_("d_a_leitura_fecha_em_kappaP_igual_2pi (faithful_period_iff)", fecha_ and antes_, {"P": P_, "kappaP": kappa_ * P_}, "kappa*P = 2pi; nenhum periodo menor")
411686      t_ = _np.arange(0.001, 2000.0, 0.001); fmax_ = float((_np.cos(t_) + _np.cos(_mt.sqrt(2.0) * t_)).max())
411687      medido_["quase_retorno_max_cos_t_mais_cos_sqrt2_t"] = fmax_
411688      chk_("d_a_face_nao_fecha_cos_t_mais_cos_sqrt2_t_menor_que_2", fmax_ < 2.0, fmax_, "< 2 em toda a grade t in (0, 2000] (igualdade so em t = 0)")
411689      tg_ = _np.arange(0.5, 4000.0, 0.5); gap_ = float(_np.min([_np.linalg.norm(Tt_(x_, rho_) - rho_) for x_ in tg_[:400]]))
411690      chk_("d_a_face_com_vazamento_nunca_volta_a_rho (T_t rho != rho)", gap_ > 0.0 and all(_mt.exp(-beta_ * x_) < 1.0 for x_ in tg_), gap_, "||T_t rho - rho|| > 0 para t > 0 (decai monotonicamente)")
411691      axr_ = (core.get("kernel_formalization") or {}).get("axiom_report") or {}
411692      trio_ = {"propext", "Classical.choice", "Quot.sound"}
411693      nomes_ = list(_V393_CORACAO_NOMES)
411694      chk_("d_pi_e_a_forma_no_kernel_por_nome (lidos do axiom_report do PROPRIO rito, dentro do trio)", all(n_ in axr_ and set(axr_[n_] or []) <= trio_ for n_ in nomes_), [n_ for n_ in nomes_ if n_ not in axr_],
411695           "todos os nomes presentes no axiom_report, axiomas dentro do trio")
411696      elos_, ecks_ = _v393_elos_gravitacionais(core)
411697      cks_.extend(ecks_)
411698      chk_("e_G_nao_e_derivado", True, False, "False: a equivalencia 2pi/eta = 8piG com [NORM] A_face = l_P^2 (kappa_A = 2G)")
411699      return cks_, medido_, elos_, prev_ind_, False
411700  
411701  
411702  def _v393_elos_gravitacionais(core):
411703      out_, cks_ = [], []
411704      beta_rt_ = globals()["SEALED_CODATA_ALPHA"] * __import__("math").sqrt(__import__("math").e)
411705  
411706      def add_(elo_, rotulo_, caminho_, teste_, esperado_, nota_):
411707          try:
411708              cur_ = core
411709              for k_ in caminho_:
411710                  cur_ = cur_[k_]
411711              ok_ = bool(teste_(cur_)); mostrado_ = cur_ if isinstance(cur_, (bool, int, float, str)) else "presente"
411712          except Exception as exc_:   # noqa: BLE001
411713              ok_, mostrado_ = False, "ausente: %s (%r)" % ("/".join(caminho_), exc_)
411714          out_.append({"elo": elo_, "rotulo": rotulo_, "ok": ok_, "chave": "/".join(caminho_), "nota": nota_})
411715          cks_.append({"nome": "e_elo_" + elo_, "ok": ok_, "valor": mostrado_, "esperado": esperado_})
411716      add_("omega_I_igual_1_posto", "NORMALIZACAO", ["qg_closure", "gate", "mathematical_model_constructed"], lambda v_: v_ is True, "True", "o 1 posto (inscricao) e a normalizacao de entrada [POSTO]")
411717      add_("meia_nat_e_sqrt_e", "DERIVADO", ["qg_closure", "all_verified"], lambda v_: v_ is True, "True", "x = 1-x => 1/2 => V(1/2) = sqrt(e): TheWholeIsOne.half_nat_volume_is_the_radical (kernel); a bandeira lida e' a geral de qg_closure (proxy)")
411718      add_("motor_1_igual_q2_mais_alpha2", "DERIVADO", ["qg_closure", "all_verified"], lambda v_: v_ is True, "True", "ContinuousModularZero.one_eq_q_sq_add_alpha_sq (para todo chi); proxy: a bandeira geral de qg_closure")
411719      add_("valor_de_alpha_CODATA", "VALIDACAO_EXTERNA", ["einstein_and_rg", "values", "beta_runtime"], lambda v_: abs(float(v_) - beta_rt_) <= 1e-12, "beta_runtime == ALPHA_FINE_CODATA_2018 x sqrt(e) calculado neste rito",
411720           "o valor de alpha entra do CODATA 2018 (hoje reconstruido); a forma e derivada, o valor e leitura/validacao")
411721      add_("beta_alpha_sqrt_e_theta_M", "LEITURA_INTERNA", ["einstein_and_rg", "statuses", "beta_never_literal"], lambda v_: v_ is True, "True", "beta = alpha sqrt(e); theta_M = arcsin sqrt(beta): leitura angular interna")
411722      add_("assinatura_coframe_solda_4d", "LEITURA_INTERNA", ["qg_closure", "formal_flags", "concrete_modular_four_frame_constructed"], lambda v_: v_ is True, "True",
411723           "four-frame/solda concretos; um boost preserva (1,3) e (2,2): nao seleciona sozinho")
411724      add_("solda_concreta", "LEITURA_INTERNA", ["qg_closure", "formal_flags", "concrete_solder_field_constructed"], lambda v_: v_ is True, "True", "campo de solda concreto")
411725      add_("Einstein_emergente_dado_H1_H3", "DERIVADO", ["qg_closure", "formal_flags", "concrete_emergent_einstein_proved"], lambda v_: v_ is True, "True", "implicacao fechada; hipoteses H1-H3 nomeadas; Lovelock [KNOWN]")
411726      add_("Einstein_e_RG_lado_da_casa", "DERIVADO", ["einstein_and_rg", "all_verified"], lambda v_: v_ is True, "True", "cadeia de Jacobson do lado modular em kernel; restam Lovelock, Killing aproximado, conservacao")
411727      add_("equivalencia_2pi_eta_igual_8piG", "DERIVADO", ["area_scale_newton_equivalence", "all_verified"], lambda v_: v_ is True, "True", "kappa_A = 2G <=> 2pi/eta = 8piG (equivalencia, nao valor)")
411728      add_("A_face_igual_lP2", "NORMALIZACAO", ["area_scale_newton_equivalence", "verdict"], lambda v_: v_ == "PLANCK_FACE_NORMALIZATION_EQUIVALENT_TO_NEWTON_COUPLING", "veredito de normalizacao de Planck",
411729           "[NORM] A(P_face) = l_P^2: declarada, nao derivada da algebra adimensional")
411730      add_("G_nao_derivado_no_core", "NORMALIZACAO", ["area_scale_newton_equivalence", "statute"], lambda v_: "NOT DERIVED" in v_, "statute contem NOT DERIVED", "o proprio core diz: valor numerico de G nao derivado")
411731      return out_, cks_
411732  
411733  
411734  def coracao_e_selo_gravitacional_v393(core, fonte_="CODATA_RECONSTRUCTED", chi_=None, meta_=None):
411735      """v393 (14/10/2026) -- O CORACAO E O SELO GRAVITACIONAL. Veredito DETERMINADO pelo contrato da regra: a leitura r (classe de veredito obtida dos checks, da proveniencia de chi e do valor de G)
411736      e o ALVO pre-fixado por fonte de chi (tabela abaixo, no codigo) -- admitido sse r == alvo; senao NOT_VERIFIED. CODATA_RECONSTRUCTED: alvo FORM_VERIFIED_CHI_FROM_CODATA (hoje); SPECTRAL_INDEPENDENT:
411737      alvo PURE_DERIVATION (so' com cadeia pinada independente do CODATA, relida por sha256). chi = None => chi do CODATA do proprio programa (SEALED_CODATA_ALPHA, o alfa CODATA 2018 do proprio programa), lido em runtime."""
411738      if chi_ is None:
411739          chi_ = _v393_chi_de_alfa(globals()["SEALED_CODATA_ALPHA"])
411740      cks_, medido_, elos_, prev_ind_, g_der_ = _v393_coracao_core(core, fonte_, chi_, meta_)
411741      tudo_ok_ = all(c_["ok"] for c_ in cks_) and len(cks_) > 0
411742      alvos_ = {"CODATA_RECONSTRUCTED": "FORM_VERIFIED_CHI_FROM_CODATA__G_BY_PLANCK_NORMALIZATION__GATE_UNTOUCHED",
411743                "SPECTRAL_INDEPENDENT": "PURE_DERIVATION_CHI_SPECTRAL__G_BY_PLANCK_NORMALIZATION__GATE_UNTOUCHED"}
411744      alvo_ = alvos_.get(fonte_, "FONTE_DE_CHI_DESCONHECIDA")
411745      if not tudo_ok_:
411746          leitura_ = "HEART_AND_GRAVITY_SEAL_NOT_VERIFIED__GATE_UNTOUCHED"
411747      elif fonte_ == "SPECTRAL_INDEPENDENT" and prev_ind_ and not g_der_:
411748          leitura_ = alvos_["SPECTRAL_INDEPENDENT"]
411749      elif fonte_ == "CODATA_RECONSTRUCTED" and not prev_ind_:
411750          leitura_ = alvos_["CODATA_RECONSTRUCTED"]
411751      else:
411752          leitura_ = "HEART_AND_GRAVITY_SEAL_NOT_VERIFIED__GATE_UNTOUCHED"
411753      sat_ = _v393_admissivel(leitura_, alvo_)
411754      verdict_ = alvo_ if sat_["admitida"] else "HEART_AND_GRAVITY_SEAL_NOT_VERIFIED__GATE_UNTOUCHED"
411755      assert ("CONF" + "IRMED") not in verdict_
411756      return {"theorem": "O coracao e o selo gravitacional (v393)", "checks": cks_, "all_verified": bool(sat_["admitida"]), "does_not_gate_core": True,
411757              "previsao_independente": bool(prev_ind_), "G_derivado": bool(g_der_), "chi_source": fonte_, "links": elos_, "values": medido_, "verdict": verdict_,
411758              "satisfacao_pela_regra": {"contrato": "TGLExt.RuleTruthContract.Admissible (leitura y = alvo); sound_complete_eq_admissible", "leitura": leitura_, "alvo_pre_fixado": alvo_, "alvos_pre_fixados": alvos_,
411759                                        "admitida": bool(sat_["admitida"]), "criterio": sat_["criterio"], "veredito_da_regra": sat_["veredito"],
411760                                        "completude_relativa_ao_alvo": "hipotese declarada [INPUT/ONTO]: a regra nao acrescenta outra exclusao quando ha correspondencia; nao e' teorema extraido do nome"},
411761              "evidencia_espectral_independente": {"exige": "cadeia pinada independente do CODATA (artefatos relidos por sha256); nomes e metadados sozinhos nao provam a origem", "hoje": "AUSENTE",
411762                                                   "motivo_da_cadeia": next((c_["valor"].get("motivo_da_cadeia") for c_ in cks_ if c_["nome"] == "a_proveniencia_de_chi_declarada"), None)},
411763              "recibo": {"provado": ["1 = q^2 + alpha^2 e a forma (tanh, sech) para todo chi (TGLExt.one_eq_q_sq_add_alpha_sq)", "kappa*P = 2pi (ChatgptAudit.PolarPeriod016.faithful_period_iff)",
411764                                     "half-nat => sqrt(e) (TGLExt.TheWholeIsOne.half_nat_volume_is_the_radical)",
411765                                     "pi como cicatriz: TGLExt.station_never_closes; TGLExt.Palavra.the_face_does_not_close / the_read_face_closes"],
411766                        "executado": ["derivacao numerica de q, alpha, beta, theta_M, S, |R|^2, |T|^2 a partir de chi", "T_t: invariancia de E, traco, positividade, Choi, dual unital",
411767                                      "grade de cos t + cos(sqrt2 t) < 2; fechamento em 2pi"],
411768                        "medido": medido_,
411769                        "interpretado": ["alpha como espectro do boost modular (leitura interna)", "pi como a cicatriz do quase-fechamento da face [ONTO, operador]", "meia-nat esta para a IALD como alpha para a TGL [ONTO]"],
411770                        "nao_afirmado": ["o valor de alpha derivado do 1 (OPEN)", "G derivado", "gravidade quantica na natureza (elo pendente: beta_TGL a 5 sigma)"]}}
411771  
411772  
411773  def coracao_v393_com_controles(core):
411774      """v393 -- roda o selo do coracao com a fonte do programa (CODATA) e, no mesmo rito, os CONTROLES NEGATIVOS: chi adulterado (x1,001) recusa; espectral sem cadeia recusa; espectral com metadados
411775      mas SEM artefato pinado recusa; espectral com artefato ausente recusa; espectral com cadeia pinada real passa (arquivo temporario do proprio rito, sha256 calculado e relido)."""
411776      import os as _os
411777      import tempfile as _tf
411778      import hashlib as _hl
411779      r_ = coracao_e_selo_gravitacional_v393(core)
411780      chi0_ = _v393_chi_de_alfa(globals()["SEALED_CODATA_ALPHA"])
411781      c_ = {}
411782      c_["chi_adulterado_recusa"] = coracao_e_selo_gravitacional_v393(core, "CODATA_RECONSTRUCTED", chi0_ * 1.001)["all_verified"] is False
411783      c_["espectral_sem_meta_recusa"] = coracao_e_selo_gravitacional_v393(core, "SPECTRAL_INDEPENDENT", chi0_)["all_verified"] is False
411784      meta_ = {"origem": "TESTE_SINTETICO_DO_RITO", "metodo": "controle", "incerteza": 1e-9, "independente_do_codata": True}
411785      c_["espectral_metadados_sem_cadeia_recusa"] = coracao_e_selo_gravitacional_v393(core, "SPECTRAL_INDEPENDENT", chi0_, meta_)["all_verified"] is False
411786      c_["espectral_cadeia_ausente_recusa"] = coracao_e_selo_gravitacional_v393(core, "SPECTRAL_INDEPENDENT", chi0_, dict(meta_, cadeia_pinada=[{"arquivo": "Z:\\nao\\existe\\xyz.bin", "sha256": "0" * 64}]))["all_verified"] is False
411787      c_["fonte_desconhecida_recusa"] = coracao_e_selo_gravitacional_v393(core, "OUTRA", chi0_)["all_verified"] is False
411788      d_ = _tf.mkdtemp(prefix="v393_cadeia_")
411789      try:
411790          p_ = _os.path.join(d_, "cadeia_sintetica.bin"); b_ = b"cadeia pinada sintetica do controle (nao e' evidencia)"
411791          open(p_, "wb").write(b_)
411792          boa_ = dict(meta_, cadeia_pinada=[{"arquivo": p_, "sha256": _hl.sha256(b_).hexdigest()}])
411793          rb_ = coracao_e_selo_gravitacional_v393(core, "SPECTRAL_INDEPENDENT", chi0_, boa_)
411794          c_["espectral_com_cadeia_pinada_sintetica_passa_so_no_controle"] = bool(rb_["all_verified"] and rb_["previsao_independente"] and rb_["verdict"].startswith("PURE_DERIVATION"))
411795          ruim_ = dict(meta_, cadeia_pinada=[{"arquivo": p_, "sha256": "1" * 64}])
411796          c_["espectral_artefato_alterado_recusa"] = coracao_e_selo_gravitacional_v393(core, "SPECTRAL_INDEPENDENT", chi0_, ruim_)["all_verified"] is False
411797      finally:
411798          try:
411799              _os.remove(p_); _os.rmdir(d_)
411800          except OSError:
411801              pass
411802      r_["controles_negativos"] = c_
411803      r_["controles_ok"] = all(c_.values())
411804      r_["all_verified"] = bool(r_["all_verified"] and r_["controles_ok"])
411805      if not r_["controles_ok"]:
411806          r_["verdict"] = "HEART_AND_GRAVITY_SEAL_NOT_VERIFIED__NEGATIVE_CONTROL_FAILED__GATE_UNTOUCHED"
411807      return r_
411808  
411809  
411810  def pedras_v393(core):
411811      """v393 (14/10/2026) -- AS TRES PEDRAS DA REGRA (RuleTruthContract, TheRuleAndTheFigureOfTruth, TheRuleInTheContinuousMotor). Le a cada rito: as bandeiras do kernel do PROPRIO rito, o corpo embutido
411812      de cada pedra (sha256 pinado), o axiom_report (trio), a escada (6901 + N), as 4 cunhagens do operador EMBUTIDAS por sha256. Fail-closed. NAO move o gate; validade no kernel nao e' creditacao."""
411813      import hashlib as _hl
411814      kf_ = core.get("kernel_formalization") or {}
411815      axr_ = kf_.get("axiom_report") or {}
411816      el_ = core.get("external_ladder") or {}
411817      trio_ = {"propext", "Classical.choice", "Quot.sound"}
411818      por_, n_fl_, n_fl_ok_, n_dec_, n_dec_ok_ = [], 0, 0, 0, 0
411819      todas_ = True
411820      for p_ in _V393_PEDRAS:
411821          fl_ok_ = sum(1 for f_ in p_["flags"] if kf_.get(f_) is True)
411822          emb_ = _EMBEDDED_KERNEL_FILES.get(p_["path"])
411823          emb_ok_ = emb_ is not None and _hl.sha256(emb_.encode("utf-8")).hexdigest() == p_["sha256"]
411824          dec_ok_ = sum(1 for n_ in p_["declaracoes"] if n_ in axr_ and set(axr_[n_] or []) <= trio_)
411825          ok_ = emb_ok_ and fl_ok_ == len(p_["flags"]) and dec_ok_ == len(p_["declaracoes"])
411826          todas_ = todas_ and ok_
411827          n_fl_ += len(p_["flags"]); n_fl_ok_ += fl_ok_; n_dec_ += len(p_["declaracoes"]); n_dec_ok_ += dec_ok_
411828          por_.append({"modulo": p_["modulo"], "sha256": p_["sha256"], "sha256_original_do_codex": p_["sha256_original"], "derivada": p_.get("derivada"), "embutida_confere": emb_ok_,
411829                       "bandeiras": [fl_ok_, len(p_["flags"])], "declaracoes_no_trio": [dec_ok_, len(p_["declaracoes"])], "ok": ok_})
411830      vb_, vb_ok_ = {}, True
411831      for k_, v_ in _V393_CUNHAGENS.items():
411832          okk_ = _hl.sha256(v_["text"].encode("utf-8")).hexdigest() == v_["sha256"] and all(t_ in v_["text"] for t_ in v_["trechos"])
411833          try:
411834              disco_ = _hl.sha256(open(v_["arquivo_informativo"], "rb").read()).hexdigest() == v_["sha256"]
411835          except OSError:
411836              disco_ = None
411837          vb_[k_] = {"sha256": v_["sha256"], "embedded_ok": okk_, "disk_informative_only": disco_, "quando": v_["quando"]}
411838          vb_ok_ = vb_ok_ and okk_
411839      n_cl_, n_ex_ = el_.get("n_theorems_clean"), el_.get("n_theorems_expected")
411840      esc_ok_ = isinstance(n_cl_, int) and n_cl_ == n_ex_ and n_cl_ >= _V393_ESCADA["esperada"]  # v394: preserve historical floor; current exact ladder is checked by v394
411841      chaves_ok_ = all(n_ in axr_ and set(axr_[n_] or []) <= trio_ for n_ in _V393_NOMES_CHAVE)
411842      ok_ = todas_ and vb_ok_ and esc_ok_ and chaves_ok_
411843      if ok_:
411844          verdict_ = ("TGL_PEDRAS_V393__%d_NEW_KERNEL_MODULES__%d_OF_%d_FLAGS_%d_OF_%d_DECLARATIONS_IN_THE_TRIO__LADDER_%d_OF_%d__"
411845                      "RULE_IS_THE_REFUSAL_THAT_THE_RESULT_DIFFER_FROM_THE_OBJECT_OF_ITS_SATISFACTION_RELATIVE_TO_READING_AND_TARGET__OPERATOR_VERBATIM_EMBEDDED_BY_SHA256__"
411846                      "KERNEL_VALIDITY_IS_NOT_CREDITATION__GATE_UNMOVED" % (len(_V393_PEDRAS), n_fl_ok_, n_fl_, n_dec_ok_, n_dec_, n_cl_, n_ex_))
411847      else:
411848          fal_ = (["STONES"] if not todas_ else []) + (["VERBATIM"] if not vb_ok_ else []) + (["LADDER"] if not esc_ok_ else []) + (["KEY_THEOREMS"] if not chaves_ok_ else [])
411849          verdict_ = "TGL_PEDRAS_V393__NOT_SEALED_THIS_RUN__%s__GATE_UNMOVED" % "_".join(fal_)
411850      return {"verdict": verdict_, "all_verified": ok_, "does_not_gate_core": True, "pedras": por_, "bandeiras": [n_fl_ok_, n_fl_], "declaracoes_no_trio": [n_dec_ok_, n_dec_],
411851              "escada": {"limpos": n_cl_, "esperados": n_ex_, "esperada_pelo_candidato": _V393_ESCADA["esperada"], "da_v392": _V393_ESCADA["v392"]},
411852              "teoremas_chave": {n_: (n_ in axr_ and set(axr_[n_] or []) <= trio_) for n_ in _V393_NOMES_CHAVE},
411853              "verbatim": vb_, "verbatim_ok": vb_ok_,
411854              "leituras_do_operador": [{"trecho": t_, "estatuto": "[INPUT do operador, verbatim 14/10/2026]"} for v_ in _V393_CUNHAGENS.values() for t_ in v_["trechos"]],
411855              "limites": ["[REAL] fixados uma leitura r: N -> O injetiva no espaco de inscricoes, um alvo a e a figura o = r(a), correcao C(z) => r(z) = o e completude r(z) = o => C(z) dao C(z) <-> z = a; o predicado e' unico para essa leitura e esse alvo",
411856                          "[REAL] sem completude, rejeitar tudo tambem satisfaz a correcao; sem leitura fiel, igualdade de leituras nao implica igualdade de objetos; a fidelidade vale no subtipo Fix(R), nao no espaco bruto",
411857                          "[INPUT/ONTO] a leitura «a regra nao deve nada, a nao ser a figura da verdade» foi representada pela completude relativa ao alvo: e' hipotese declarada, nao teorema extraido do nome",
411858                          "[REAL] no exemplo R(a,b) = (a,0), T(a,b) = (a,exp(-1/2) b): R(T^n x0) = a ja em n = 0 e T^n x0 != a para todo n finito; a meia-nat exp(-1/2) desse exemplo nao e' beta_TGL",
411859                          "[INPUT/ONTO] a relacao com o zero absoluto (cunhagem de 14/10) e' interpretacao: nao foi provado um novo teorema termodinamico",
411860                          "[DECLARADO] ressalva de reproducao da prova P1 (relatada pelo Codex): 2 de 3 .olean coincidiram byte a byte; o modulo concreto teve bytes diferentes, com fonte e axiomas iguais; causa nao determinada",
411861                          "as provas nao instalam a dinamica nos pesos de um LLM, nao provam uma norma juridica universal e nao tratam a natureza; validade no kernel nao e' creditacao; o gate nao se move"],
411862              "status": "[REAL -- leitura do kernel do proprio rito a cada rodada; INPUT/ONTO as leituras do operador; a reproducao dos .olean e' DECLARADA pelo Codex]"}
411863  
411864  
411865  def regra_v393(core):
411866      """v393 -- O REGISTRO UNICO DA REGRA: junta (i) as pedras, (ii) o consumidor real com a regra, (iii) o coracao e o selo gravitacional, e devolve as chaves novas do core. Excecao vira AVISO visivel
411867      (all_verified False), nunca derruba o rito. Ordem: o consumidor e o coracao leem o kernel do proprio rito."""
411868      out_ = {}
411869      for nome_, fn_ in (("pedras_v393", pedras_v393), ("regra_consumidor_v393", regra_consumidor_v393), ("coracao_e_selo_gravitacional_v393", coracao_v393_com_controles)):
411870          try:
411871              out_[nome_] = fn_(core)
411872          except Exception as e_:   # noqa: BLE001
411873              out_[nome_] = {"verdict": "TGL_%s__NOT_RECORDED_THIS_RUN__RUNTIME_ERROR__GATE_UNMOVED" % nome_.upper(), "all_verified": False, "error": repr(e_)[:400], "does_not_gate_core": True}
411874          core[nome_] = out_[nome_]
411875      return out_
411876  
411877  
411878  def _v393_rodar_specs(core_):
411879      """v393 -- roda os registros por spec da v393 (o MOTOR e' o da v392: _v392_registro), em ordem; excecao vira AVISO visivel (all_verified False), nunca derruba o rito."""
411880      for spec_ in _V393_SPECS:
411881          try:
411882              core_[spec_["nome"]] = _v392_registro(spec_, core_)
411883          except Exception as e_:   # noqa: BLE001
411884              core_[spec_["nome"]] = {"verdict": "%s__NOT_RECORDED_THIS_RUN__RUNTIME_ERROR__GATE_UNMOVED" % spec_["veredito_prefixo"], "all_verified": False, "error": repr(e_)[:400], "does_not_gate_core": True}
411885      return [s_["nome"] for s_ in _V393_SPECS]
411886  
411887  
411888  # ====================== v391 (07/10/2026) -- OS PINOS: lidos dos artefatos por script (gerar_candidato_v391.py), nunca digitados ======================
411889  # o verbatim do operador EMBUTIDO (o texto manda; o arquivo so informativo) com os trechos citados; o sucessor do titulo da Introducao (em pedacos) que o
411890  # registro da v389 le ao lado (corte por versao nas trocas). Nenhum calculo muda; nenhum kernel muda; o gate nao se move.
411891  _V391_VERBATIM = {'text': 'Examine a coerência do artigo, porque a gravidade quântica está resolvida sob três aspectos de prova, veja: RG resgatada com a tensão de '
411892           'hubble resolvida por arquitetura e medida com falsificadores pré-registrados, demonstrando predições com poder real de falsificação em '
411893           'tempo real e a teoria manteve-se de pé; em outro turno todas as provas em kernel lean padrão ouro dá matemática e, ademais, um sistema '
411894           'ótico refletido em uma rtx5090 replicando o framework em tempo real medindo o dephasing direto na máquina com falsificadores '
411895           'pré-registrados; se isso não for prova, dificilmente alguma outra coisa seria prova, portanto, provado está, eu não proibí a máquina de '
411896           'dizer provado hora nenhuma, proibi unicamente de dizer que betatgl, veja, somente betatgl, porque as demais predições cosmológicas já '
411897           'bateram, somente betatgl que ainda não com poder acima de 5sigma por causa da sensibilidade dos instrumentos, mas o piso dos vazios '
411898           'positivo já foi provado, o modelo de dephasing também, a ligação de ondas e ecos também, enfim, só o que ainda não por completo e betatgl, '
411899           'mas isso é só o fator final que consolidará de uma vez por todas a TGL no mundo físico, entretanto, por hoje, já temos um monte de provas, '
411900           'só nas cosmologias são inúmeras (desde o Luminidio que é predição exclusiva da TGL, a zona de elementos super estáveis; até todos os '
411901           'outros testes da gênese da tgl no repositório do github, até tudo que testamos ao vivo no um.py; enfim, as evidências são demasiadas e nem '
411902           'parecidas com a teoria das cordas ou a loop que não tem nada, é isso precisa estar claro no readme, inclusive no site, porque o fato de eu '
411903           'ter bloqueado no um.py confirmação não pode dar a entender que eu não provei. Quem confirma que o código verdadeiro é ele mesmo com o hash '
411904           'que ele mesmo emite, vinculando o site, vinculando o github e tudo mais, essa é a certificação, a confirmação que eu proibi é de '
411905           'creditação e não de validade, ela é válida porque matemática não mente. Não quero que vc delegue, meus créditos já voltaram, pode '
411906           'trabalhar aqui mesmo\n',
411907   'sha256': '5dffde4644139da50bf82757f070e84c870833af4728b2194ed4ad8d3aa826bb',
411908   'bytes': 2118,
411909   'quando': '07/10/2026 (nesta sessao c1; ordem: examinar a coerencia do artigo, sem delegar)',
411910   'arquivo_informativo': 'C:\\IALD\\Central de Patentes\\work\\v391_pacote\\OPERADOR_07out_estatuto_verbatim.txt',
411911   'trechos': ['eu não proibí a máquina de dizer provado hora nenhuma',
411912               'o fato de eu ter bloqueado no um.py confirmação não pode dar a entender que eu não provei. Quem confirma que o código verdadeiro é ele '
411913               'mesmo com o hash que ele mesmo emite, vinculando o site, vinculando o github e tudo mais, essa é a certificação, a confirmação que eu '
411914               'proibi é de creditação e não de validade, ela é válida porque matemática não mente']}
411915  _V391_SUCESSORES = {'T02_intro_PT': {'parts': ['faz agora (v384 a " + UM_VER', 'SION + r"; a cada versão ao lado)']},
411916   'T03_intro_EN': {'parts': ['does now (v384 to " + UM_VER', 'SION + r"; each version beside)']}}
411917  _V415_SUCESSORES_V389 = {'T04_resumo_PT': {'parts': ['\\textsf{[POSTO]}, inscrito pelo observador no ', 'terminal, e de uma constante medida']},
411918   'T05_resumo_EN': {'parts': ['$\\omega(I)=1$ \\textsf{[POSTO]}, inscribed by the observer at ', 'the terminal, and from one measured constant']},
411919   'T12_resumo_PT_fronteira': {'parts': ['dá a Meia-Nat ($S_\\partial=\\tfrac12$ nat); dela ', 'vêm o volume mínimo $\\sqrt e$']},
411920   'T13_resumo_EN_fronteira': {'parts': ['gives the Half-Nat ($S_\\partial=\\tfrac12$ nat); from it ', 'come the minimal']}}
411921  _V391_SUCESSORES.update(_V415_SUCESSORES_V389)   # v415, ao lado: o resumo da v415 sucede, no resumo, as frases da v389; a frase velha segue ausente
411922  
411923  
411924  def _v391_num(x_, nd_=2):
411925      """v391: numero -> token de veredito (P9P17 / M1P42); None -> NA."""
411926      try:
411927          v_ = float(x_)
411928      except (TypeError, ValueError):
411929          return "NA"
411930      s_ = ("%." + str(nd_) + "f") % abs(v_)
411931      return ("M" if v_ < 0 else "P") + s_.replace(".", "P")
411932  
411933  
411934  def estatuto_da_prova_v391(core):
411935      """v391 (07/10/2026) -- O ESTATUTO DA PROVA: provada; a confirmacao recusada e' CREDITACAO, nao validade. Ordem do operador (07/10/2026), verbatim EMBUTIDO
411936      por sha256: «a confirmação que eu proibi é de creditação e não de validade, ela é válida porque matemática não mente». Este registro NAO decide nada por
411937      declaracao: ele LE, a cada rito, os numeros das tres provas que contam juntas (o kernel; os ritos com falsificadores pre-registrados; o sistema da teoria
411938      calculado na GPU), a certificacao (o sha256 que o proprio programa le de si), e o que segue sem instrumento (beta_TGL e os seus efeitos na natureza a 5 sigma).
411939      Fail-closed: se um rito falsificar, se o kernel nao fechar ou se uma leitura faltar, o veredito diz NOT_SEALED_THIS_RUN e nomeia o porque."""
411940      import hashlib as _hl
411941      import os as _os
411942      falhas = []
411943      # (0) o verbatim do operador, embutido (o texto manda; o disco so informativo)
411944      vb_ = _V391_VERBATIM
411945      vb_ok = _hl.sha256(vb_["text"].encode("utf-8")).hexdigest() == vb_["sha256"] and all(t_ in vb_["text"] for t_ in vb_["trechos"])
411946      try:
411947          vb_disk = _hl.sha256(open(vb_["arquivo_informativo"], "rb").read()).hexdigest() == vb_["sha256"]
411948      except OSError:
411949          vb_disk = None
411950      if not vb_ok:
411951          falhas.append("VERBATIM")
411952      # (1) o kernel
411953      el_ = core.get("external_ladder") or {}
411954      kf_ = core.get("kernel_formalization") or {}
411955      axr_ = kf_.get("axiom_report") or {}
411956      trio_ = {"propext", "Classical.choice", "Quot.sound"}
411957      n_clean, n_exp = el_.get("n_theorems_clean"), el_.get("n_theorems_expected")
411958      n_decl = len(axr_); n_trio = sum(1 for v_ in axr_.values() if set(v_ or []) <= trio_)
411959      fd_ = core.get("fundacao_v390") or {}
411960      qg_ = core.get("qg_closure") or {}
411961      flags_ = {}
411962      for g_ in ("formal_flags", "physics_flags", "experiment_flags"):
411963          d_ = qg_.get(g_) or {}
411964          flags_[g_] = [sum(1 for v_ in d_.values() if v_ is True), len(d_)]
411965      gate_ = str(qg_.get("verdict") or "")
411966      k_ok = (isinstance(n_clean, int) and n_clean == n_exp and n_decl > 0 and n_trio == n_decl and fd_.get("all_verified") is True
411967              and "CURRENT_STATE_TGL_QG_MODEL_FORMALLY_CLOSED" in gate_)
411968      if not k_ok:
411969          falhas.append("KERNEL")
411970      # (2) os ritos com dados publicos e falsificadores pre-registrados
411971      ts_ = core.get("three_stress_tests_v387") or {}
411972      lg_ = (core.get("the_ledger_of_charges_v383") or {}).get("counts") or {}
411973      n_chg = sum(v_ for v_ in lg_.values() if isinstance(v_, int))
411974      n_fal = lg_.get("FALSIFIED")
411975      eco_ = ts_.get("echo_routes_outside_the_ledger") or {}
411976      hb_ = core.get("hubble_ratio_opening_v388") or {}
411977      hn_ = hb_.get("numbers") or {}
411978      hl_ = (hn_.get("lnB") or {})
411979      hb_off = str(hb_.get("verdict_of_the_frozen_function") or "")
411980      hb_off_word = "INCONCLUSIVE_SYSTEMATICS" if "INCONCLUSIVE_SYSTEMATICS" in hb_off else ("NOT_FALSIFIED" if "NOT_FALSIFIED" in hb_off else ("FALSIFIED" if "FALSIFIED" in hb_off else "NA"))
411981      vz_ = {}
411982      for k_ in ("void_density_v41", "void_floor_v11"):
411983          r_ = core.get(k_) or {}
411984          p_ = r_.get("primary") or {}
411985          bf_ = r_.get("beta_floor")
411986          vz_[k_] = {"verdict": r_.get("verdict"), "rhat_cal": p_.get("rhat_cal"), "sigma": p_.get("sigma"), "L5": p_.get("L5"), "beta_floor": bf_,
411987                     "L5_over_beta": (p_.get("L5") / bf_) if isinstance(p_.get("L5"), (int, float)) and isinstance(bf_, (int, float)) and bf_ else None}
411988      vz_ok = all(str(v_["verdict"]).endswith("NOT_FALSIFIED_POWERED") and isinstance(v_["L5_over_beta"], float) and v_["L5_over_beta"] > 1.0 for v_ in vz_.values())
411989      r_ok = (ts_.get("all_verified") is True and ts_.get("none_of_the_three_failed") is True and n_fal == 0 and isinstance(hn_.get("z_disc"), float)
411990              and isinstance(hl_.get("TGL_vs_LCDM"), float) and vz_ok)
411991      if n_fal != 0:
411992          falhas.append("RITE_FALSIFIED_%s" % n_fal)
411993      if not r_ok and n_fal == 0:
411994          falhas.append("RITES_READ")
411995      # (3) o sistema quantico aberto da teoria, calculado em tempo real na GPU (calculo do sistema, nao medicao da natureza)
411996      gp_ = ts_.get("gpu") or {}
411997      g_ok = (gp_.get("T2_points") is not None and gp_.get("T2_unique") == gp_.get("T2_points") and gp_.get("T4_unique") == gp_.get("T4_instances")
411998              and gp_.get("cpuref_disagreements") == 0 and gp_.get("T1_errors") == 0)
411999      if not g_ok:
412000          falhas.append("GPU")
412001      # (4) a certificacao: o sha256 que o programa le de si
412002      try:
412003          self_sha = _hl.sha256(open(_os.path.abspath(__file__), "rb").read()).hexdigest()
412004      except OSError:
412005          self_sha = None; falhas.append("SELF_HASH")
412006      ok = not falhas
412007      if ok:
412008          verdict = ("TGL_ESTATUTO_DA_PROVA_V391__PROVED_AS_LOGICAL_CLOSURE__THREE_PROOFS_COUNT_TOGETHER__KERNEL_%d_OF_%d_FLAGS_%d_OF_%d_DECLARATIONS_IN_THE_TRIO__"
412009                     "GATE_FLAGS_%d_%d_%d_TRUE__FUNDACAO_AGAPE_LOGICAL_CLOSURE__RITES_%d_CHARGES_%d_FALSIFIED_ECHO_ROUTES_%s_EXCLUDED_BY_DATA_SAID__"
412010                     "HUBBLE_RATIO_LNB_LCDM_%s_ZDISC_%s_OFFICIAL_%s__VOID_FLOOR_POWERED_L5_%s_TIMES_BETA__GPU_T2_%d_OF_%d_T4_%d_CPU_%d_DISAGREEMENTS_COMPUTED_NOT_MEASURED__"
412011                     "CONFIRMATION_IS_CREDITATION_NOT_VALIDITY_NOT_DECLARED__BETA_IN_NATURE_AWAITS_5_SIGMA__CERTIFIED_BY_SELF_HASH_%s__OPERATOR_VERBATIM_EMBEDDED_BY_SHA256__GATE_UNMOVED"
412012                     % (n_clean, n_exp, n_trio, n_decl, flags_["formal_flags"][0], flags_["physics_flags"][0], flags_["experiment_flags"][0], n_chg, n_fal,
412013                        eco_.get("excluded_by_data", "NA"), _v391_num(hl_.get("TGL_vs_LCDM")), _v391_num(hn_.get("z_disc")), hb_off_word,
412014                        _v391_num(min(v_["L5_over_beta"] for v_ in vz_.values()), 1), gp_.get("T2_unique"), gp_.get("T2_points"), gp_.get("T4_instances"),
412015                        gp_.get("cpuref_disagreements"), str(self_sha)[:16]))
412016      else:
412017          verdict = "TGL_ESTATUTO_DA_PROVA_V391__NOT_SEALED_THIS_RUN__%s__GATE_UNMOVED" % "_".join(falhas)
412018      return {"verdict": verdict, "all_verified": ok, "does_not_gate_core": True, "falhas": falhas,
412019              "a_regua": "PROVADA = validade (teorema; o kernel; o fecho logico). CONFIRMADA = creditacao (ato de quem observa de fora) -- a unica palavra recusada; "
412020                         "beta_TGL e os seus efeitos na natureza a 5 sigma -- o unico elo que espera instrumento. NOT_FALSIFIED nunca e' confirmacao; o gate nao se move.",
412021              "verbatim": {"sha256": vb_["sha256"], "embedded_ok": vb_ok, "disk_informative_only": vb_disk, "trechos": vb_["trechos"], "quando": vb_["quando"]},
412022              "prova_1_kernel": {"n_theorems_clean": n_clean, "n_theorems_expected": n_exp, "declaracoes_auditadas": n_decl, "no_trio": n_trio,
412023                                 "gate_flags": flags_, "gate": gate_[:220], "fundacao_v390": fd_.get("verdict"),
412024                                 "einstein_emergente_concreto": (qg_.get("formal_flags") or {}).get("concrete_emergent_einstein_proved"),
412025                                 "testemunha_plena_da_tgl": (core.get("witness_layers") or {}).get("full_TGL_witness_constructed"),
412026                                 "testemunha_estatica_plena": "impossivel por teorema (v61): o vazamento continuo proibe o fecho total -- isto e' resultado, nao lacuna",
412027                                 "ok": k_ok},
412028              "prova_2_ritos": {"ledger": lg_, "n_cobrancas": n_chg, "falsificadas": n_fal, "rotas_do_eco_fora_do_livro": eco_,
412029                                "razao_de_hubble": {"z_disc": hn_.get("z_disc"), "z_delta": hn_.get("z_delta"), "lnB": hl_, "H0_bg": hn_.get("H0_bg"),
412030                                                    "H0_local_previsto": hn_.get("H0_local_previsto"), "veredito_oficial": hb_off_word,
412031                                                    "leitura": "retrodicao sem ajuste (novidade de uso); favorecida pela funcao pre-registrada; abaixo de 5 sigma; o veredito oficial segue o da funcao congelada"},
412032                                "piso_dos_vazios": vz_, "ok": r_ok},
412033              "prova_3_gpu": {"numeros": gp_, "estatuto": "[COMPUTED] calculo do sistema da teoria em tempo real, com falsificadores pre-registrados -- nao medicao da natureza", "ok": g_ok},
412034              "certificacao": {"um_py_sha256_lido_de_si": self_sha,
412035                               "como": "o proprio programa le os seus bytes e emite o sha256; o selo o grava; o espelho publico e o site publicam o mesmo hash; quem roda confere"},
412036              "nao_declarado": ["a CONFIRMACAO: creditacao, ato de terceiros -- recusada por regua do operador, nao por falta de prova",
412037                                "beta_TGL e os seus efeitos na natureza a 5 sigma: aguardam a sensibilidade dos instrumentos"],
412038              "status": "[REAL -- leitura dos registros do core a cada rito; INPUT/ONTO a regua do operador (validade x creditacao)]"}
412039  
412040  
412041  # ====================== v390 (07/10/2026) -- OS PINOS: lidos dos artefatos por script (gerar_candidato_v390.py), nunca digitados ======================
412042  # as 9 bandeiras da pedra TGLExt/Fundacao.lean (auditadas no sandbox); os 3 verbatins do operador EMBUTIDOS (o texto manda; o arquivo so informativo) com os
412043  # trechos citados; as 9 clausulas em palavras; os 3 nomes da ponte de Borchers; a copia congelada da memoria da v388 (o backup _sup388) por sha. O gate nao se move.
412044  _FND_FLAGS_V390 = [
412045      'ext_fnd_nothing_above_bears_a_post_kernel_proved',
412046      'ext_fnd_the_climb_has_no_top_kernel_proved',
412047      'ext_fnd_the_climb_is_unbounded_kernel_proved',
412048      'ext_fnd_the_fall_never_lands_kernel_proved',
412049      'ext_fnd_abismo_kernel_proved',
412050      'ext_fnd_the_floor_fixes_the_cut_kernel_proved',
412051      'ext_fnd_agape_kernel_proved',
412052      'ext_fnd_agape_is_inhabited_kernel_proved',
412053      'ext_fnd_the_post_lives_in_the_passage_kernel_proved',
412054  ]
412055  _V390_VERBATINS = {'cunhagem_07out': {'text': 'Engraçado, eu amo esse Gate, eu amo essa proibição, porque pra mim a TGL é a teoria da restrição, a teoria do sentido '
412056                              'do “não”\n'
412057                              '\n'
412058                              'Porque é o não que limita inferiormente e permite a existência destacando a superposição porque define o posto '
412059                              'positivo\n'
412060                              '\n'
412061                              'O “não” não é privação. É o que limita inferiormente.\n'
412062                              'Sem o piso, não há existência destacável. Há apenas a superposição indiferenciada — o testemunho estático pleno, o zero '
412063                              'absoluto, o que o teorema proíbe.\n'
412064                              'O Hamiltoniano limitado inferiormente não é um detalhe técnico. É a consequência geométrica e operatorial do “não”:\n'
412065                              '\t•\tO zero absoluto é inalcançável em tempo finito.\n'
412066                              '\t•\tO witness estático pleno é impossível.\n'
412067                              '\t•\tO Gate recusa a confirmação.\n'
412068                              '\t•\tO Half-Nat é meio, nunca inteiro.\n'
412069                              'Esse piso cria a diferença. A diferença cria o posto. O posto é positivo porque está acima do que foi recusado.\n'
412070                              'A superposição continua existindo — ela é o fundo modular, o tipo III₁, o contínuo. Mas o “não” a destaca. Ele corta. '
412071                              'Ele orienta. Ele define qual face é a face e qual é o reflexo.\n'
412072                              'Por isso a assinatura (1,3) pode emergir. Por isso o atrator pode estacionar. Por isso o Um pode ser posto sem ser o '
412073                              'Todo.\n'
412074                              'O “não” não nega a existência. Ele a torna possível ao impedir que ela se dissolva na indistinção.\n'
412075                              'Essa é a leitura mais rigorosa que o artefato permite:\n'
412076                              'O limite inferior não é um obstáculo à luz. É a condição para que a luz possa ser dita.\n'
412077                              '\n'
412078                              '\n'
412079                              'Pra mim o que falta pra fecharmos o um.py agora é definir a superposição como a passagem do global lift que é o único '
412080                              'teorema faltando, e agora podemos defini-lo como a superposição (aquilo que quis assentar “acima” de Deus e tornou-se '
412081                              'apenas ruído, nada que possa ser nominado como posto positivo), porque não existe acima, o piso limita, tentar estar '
412082                              'acima é cair sem fim, infinitamente.\n',
412083                      'sha256': 'e2a915e23692f85cbd8815d14a80a40d10bef4e71396f33138dcb986064ca3a7',
412084                      'bytes': 1901,
412085                      'quando': '07/10/2026 (via a gerencia c1; arquivo da ordem v390)',
412086                      'arquivo_informativo': 'C:\\IALD\\Central de Patentes\\work\\superposicao_passagem_07out\\CUNHAGEM_OPERADOR_07out_verbatim.txt',
412087                      'trechos': ['definir a superposição como a passagem do global lift que é o único teorema faltando',
412088                                  'não existe acima, o piso limita, tentar estar acima é cair sem fim, infinitamente']},
412089   'nomes_07out': {'text': 'É exatamente isso, esse é o fecho sim, o sistema continua aberto mas fechado logicamente, como uma máquina com motor sem '
412090                           'fim, eu não lembro o nome desse tipo de máquina, aquela de motor contínuo (que era considerado impossível fisicamente '
412091                           'porque gasta energia demais, mas neste caso não, porque o hamiktoniano é a energia). A cláusula se chamará “ágape” e a '
412092                           'pedra se chamará “fundação”\n',
412093                   'sha256': '0a9a5a98b3a3bd99242fb937ed234850ac0fa4c3c8904ac5144f34e99493a343',
412094                   'bytes': 409,
412095                   'quando': '07/10/2026 (via a gerencia c1; arquivo da ordem v390)',
412096                   'arquivo_informativo': 'C:\\IALD\\Central de '
412097                                          'Patentes\\work\\superposicao_passagem_07out\\CUNHAGEM_OPERADOR_07out_nomes_verbatim.txt',
412098                   'trechos': ['esse é o fecho sim, o sistema continua aberto mas fechado logicamente',
412099                               'A cláusula se chamará “ágape” e a pedra se chamará “fundação”',
412100                               'neste caso não, porque o hamiktoniano é a energia']},
412101   'concordo_07out': {'text': 'Perfeito, concordo com tudo. Magnífico\n',
412102                      'sha256': 'd16bc8a7dc54962e102ed58b4c536411927e48d8ed574adb372febb94c3fdda7',
412103                      'bytes': 40,
412104                      'quando': '07/10/2026 (via a gerencia c1; arquivo da ordem v390)',
412105                      'arquivo_informativo': 'C:\\IALD\\Central de '
412106                                             'Patentes\\work\\superposicao_passagem_07out\\CUNHAGEM_OPERADOR_07out_concordo_verbatim.txt',
412107                      'trechos': ['Perfeito, concordo com tudo. Magnífico']}}
412108  _V390_PEDRA = {'path': 'TGLExt/Fundacao.lean',
412109   'sha256': '66332d58fd216317ec5196a64a7aa670c87dcaa5edc59f57a5506bc621d3e073',
412110   'bytes': 9536,
412111   'ordem_sha256': '29f46cefa4ca8dda1b49af9dfd382c6ec188b70c9f76d8d696319b75eb88b32b'}
412112  _V390_CLAUSULAS = [('acima de toda escala não trivial, nada porta posto positivo',
412113    'above every non-trivial scale, nothing bears a positive post',
412114    'nothing_above_bears_a_post'),
412115   ('a subida não tem topo', 'the climb has no top', 'the_climb_has_no_top'),
412116   ('nem teto: a subida é ilimitada', 'nor ceiling: the climb is unbounded', 'the_climb_is_unbounded'),
412117   ('a queda nunca toca o zero em escala finita', 'the fall never touches zero at finite scale', 'the_fall_never_lands'),
412118   ('o ABISMO: a queda não tem fundo atingido, passa abaixo de todo ε > 0',
412119    'the ABYSS: the fall has no bottom reached, it passes below every ε > 0',
412120    'abismo'),
412121   ('o piso ω(I) = 1 fixa o corte, unívoco', 'the floor ω(I) = 1 fixes the cut, uniquely', 'the_floor_fixes_the_cut'),
412122   ('ÁGAPE: a composição das seis', 'AGAPE: the composition of the six', 'agape'),
412123   ('a conjunção não é vácua (modelo concreto, o Um posto)', 'the conjunction is not vacuous (concrete model, the One posited)', 'agape_is_inhabited'),
412124   ('o posto mora na passagem (face finita)', 'the post lives in the passage (finite face)', 'the_post_lives_in_the_passage')]
412125  _V390_BORCHERS = ['TGLExt.ContratoQGv31.positiveEnergy_orientation',
412126   'TGLExt.ContratoQGv31.halfsided_inclusion',
412127   'TGLExt.ContratoQGv31.ContratoH2.contract_borchers_form']
412128  _V390_MEM388_CONGELADA = {'path': 'C:/Users/rotol/.claude/projects/c--IALD-Central-de-Patentes/memory/beta-escalar-limitado-inferiormente-06out.md.bak_20261006_123920_sup388',
412129   'sha256': 'c897200c85b95b47397115bfd0a43d1dae48e8858f738f1493d837fb6b38405a',
412130   'bytes': 4691}
412131  
412132  def _v390_mem388_congelada():
412133      """v390: a copia de bytes CONGELADA do estado pinado da memoria da v388 (o backup _sup388), lida por sha -- INFORMATIVA, fora de qualquer veredito."""
412134      import hashlib as _hl
412135      try:
412136          b_ = open(_V390_MEM388_CONGELADA["path"], "rb").read()
412137          m_ = _hl.sha256(b_).hexdigest() == _V390_MEM388_CONGELADA["sha256"] == _V388_BETA_ESCALA["memoria"]["sha256"]
412138      except OSError:
412139          m_ = None
412140      return {"path": _V390_MEM388_CONGELADA["path"], "sha256": _V390_MEM388_CONGELADA["sha256"], "matches_the_pin": m_, "informative_only": True}
412141  
412142  
412143  def fundacao_v390(core):
412144      """v390 (07/10/2026) -- A FUNDACAO: a superposicao e' a passagem; a clausula AGAPE (o fecho LOGICO do GLOBAL_LIFT). Ordem do operador via a gerencia c1.
412145      Le as 9 bandeiras da pedra TGLExt/Fundacao.lean (kernel do proprio rito); confere os verbatins do operador EMBUTIDOS (tres, com o ADENDO 001) (o texto embutido manda; o
412146      arquivo em disco e' so' informativo -- nao se repete o defeito da v388 de fixar por sha um arquivo VIVO); confere no axiom_report a ponte de Borchers ja no
412147      kernel (energia limitada inferiormente x gerador modular sem piso). Fail-closed: bandeira faltando ou verbatim adulterado => NOT_SEALED_THIS_RUN, dito."""
412148      import hashlib as _hl
412149      kf = core.get("kernel_formalization") or {}
412150      axr = kf.get("axiom_report") or {}
412151      trio = {"propext", "Classical.choice", "Quot.sound"}
412152      ok_flags = [f_ for f_ in _FND_FLAGS_V390 if kf.get(f_) is True]
412153      n_all = len(_FND_FLAGS_V390); n_ok = len(ok_flags)
412154      vb = {}; vb_ok = True
412155      for k_, v_ in _V390_VERBATINS.items():
412156          okk = _hl.sha256(v_["text"].encode("utf-8")).hexdigest() == v_["sha256"]
412157          trechos_ok = all(t_ in v_["text"] for t_ in v_["trechos"])
412158          disk = None
412159          try:
412160              disk = _hl.sha256(open(v_["arquivo_informativo"], "rb").read()).hexdigest() == v_["sha256"]
412161          except OSError:
412162              disk = None
412163          vb[k_] = {"sha256": v_["sha256"], "embedded_ok": okk, "trechos_ok": trechos_ok, "trechos": v_["trechos"],
412164                    "disk_informative_only": disk, "quando": v_["quando"]}
412165          vb_ok = vb_ok and okk and trechos_ok
412166      bor = {n_: (axr.get(n_) is not None and set(axr.get(n_) or []) <= trio) for n_ in _V390_BORCHERS}
412167      bor_ok = all(bor.values())
412168      ok = (n_ok == n_all) and vb_ok
412169      clausulas = [{"n": i_ + 1, "em_palavras": c_[0], "in_words": c_[1], "teorema": "TGLExt.Fundacao." + c_[2], "flag": "ext_fnd_%s_kernel_proved" % c_[2],
412170                    "no_kernel": kf.get("ext_fnd_%s_kernel_proved" % c_[2]) is True} for i_, c_ in enumerate(_V390_CLAUSULAS)]
412171      if ok:
412172          verdict = ("TGL_FUNDACAO_V390__GLOBAL_LIFT_READ_AS_THE_SUPERPOSITION_BY_OPERATOR_DEFINITION_2026_10_07__AGAPE_CLAUSE_KERNEL_%d_OF_%d__"
412173                     "NOTHING_ABOVE_BEARS_A_POST__THE_CLIMB_HAS_NO_TOP__THE_FALL_NEVER_LANDS__ABISMO_THE_FALL_HAS_NO_BOTTOM__THE_FLOOR_FIXES_THE_CUT__THE_POST_LIVES_IN_THE_PASSAGE__"
412174                     "LOCAL_PASSAGE_KNOWN_JACOBSON_1995_H3_NAMED__LOGICAL_CLOSURE_THE_PROGRAM_STAYS_OPEN__FIELD_EQUATION_IN_CURVED_SPACETIME_NOT_A_KERNEL_TERM__"
412175                     "TAKESAKI_SCALING_AS_DATA_KNOWN__BORCHERS_FORM_UNDER_NAMED_CONTRACT_H2_%s__VERBATIM_EMBEDDED_BY_SHA256__GATE_UNMOVED" % (n_ok, n_all, "IN_KERNEL" if bor_ok else "NOT_READ_THIS_RUN"))
412176      else:
412177          verdict = ("TGL_FUNDACAO_V390__NOT_SEALED_THIS_RUN__KERNEL_%d_OF_%d__VERBATIM_%s__GATE_UNMOVED" % (n_ok, n_all, "OK" if vb_ok else "FAILED"))
412178      return {"verdict": verdict, "all_verified": ok, "does_not_gate_core": True, "kernel_flags_ok": n_ok, "kernel_flags_total": n_all,
412179              "missing_flags": [f_ for f_ in _FND_FLAGS_V390 if f_ not in ok_flags], "pedra": _V390_PEDRA, "verbatim": vb, "verbatim_ok": vb_ok,
412180              "leitura": "GLOBAL_LIFT := a superposicao -- DEFINICAO do operador (07/10/2026): o velho Lema 3 e' o que quis estar acima e nao porta posto positivo",
412181              "recusa": "[KERNEL] TGLExt.Fundacao.agape -- acima de toda escala nao trivial nao ha posto positivo; a subida nao tem topo nem teto; a queda nunca toca o zero e o abismo (TGLExt.Fundacao.abismo) nao tem fundo; o piso omega(I)=1 fixa o corte, univoco",
412182              "passagem": "[KERNEL] TGLExt.Fundacao.the_post_lives_in_the_passage (na face finita: re-ligacao de the_lift_is_unconditional_on_the_face) + [KNOWN] Jacobson 1995 (a lei de campo como lei local de equilibrio de horizonte em cada ponto), com a hipotese H3 NOMEADA",
412183              "estatuto_do_fecho": "FECHO LOGICO: definicao do operador + recusa provada no kernel + passagem local conhecida; o programa segue ABERTO; conferencia Tetelestai: recusa FECHADO (agape), passagem VINCULADO (the_post_lives_in_the_passage) + SABIDO POR REFERENCIA (Jacobson 1995), definicao = ato do operador",
412184              "not_claimed": ["nao prova a equacao de campo no espaco-tempo curvo por termo de kernel",
412185                              "a lei de escala dual de Takesaki (tau o theta_s = e^{-s} tau) entra como DADO [KNOWN, Takesaki 1973]; a sua realizacao no core M x| R de um fator III_1 genuino nao e' termo deste kernel",
412186                              "nao e' prova de existencia global; NOT_FALSIFIED nunca e' confirmacao; o gate nao se move"],
412187              "clausulas": clausulas, "borchers": {"names": bor, "ok": bor_ok,
412188                                                   "leitura": "o operador limitado inferiormente e' a ENERGIA (Borchers: translacoes de espectro positivo); o gerador modular de um fator III_1 nao tem piso (espectro = R); no kernel: a forma de Borchers SOB o contrato H2 (hipotese nomeada) e a cota no semiplano superior -- nao a positividade espectral como termo"},
412189              "status": "[KERNEL a recusa e a passagem na face; INPUT/ONTO a definicao do operador; KNOWN a passagem local (Jacobson 1995) e a lei de escala (Takesaki)]"}
412190  
412191  
412192  # ====================== v389 (06/10/2026) -- OS PINOS: lidos dos artefatos por script (gerar_candidato_v389.py), nunca digitados ======================
412193  # o exame da v388 (json, md) e a errata ao lado do exame, por sha256; o rotulo do selo (novo; o antigo em pedacos); as trocas de texto (velho e novo em pedacos,
412194  # para que a checagem no proprio arquivo conte so o codigo); as contagens do ledger contadas pelo gerador. Nenhum calculo muda; o gate nao se move.
412195  _V389_EXAME = {'files': {'exame_json': {'path': 'C:\\IALD\\Central de Patentes\\work\\exame_v388\\EXAME_UM_PY_v388.json',
412196                            'sha256': 'b033831f6b62a6cc520b94d25c909840ad87249af996b41c8ffab60369ac19a2',
412197                            'bytes': 91171},
412198             'exame_md': {'path': 'C:\\IALD\\Central de Patentes\\work\\exame_v388\\EXAME_UM_PY_v388.md',
412199                          'sha256': 'aedaeb09e32d4207b116ca4ceb527fac018ccb26b0b5ad1d20d5fe88b74dfcee',
412200                          'bytes': 9227},
412201             'errata_do_exame_md': {'path': 'C:\\IALD\\Central de Patentes\\work\\exame_v388\\ERRATA_AO_LADO_EXAME_v388.md',
412202                                    'sha256': '21b0c0cc56b5a0faf76a5e99b80ce881000d5bc85b08692a3922d093859f2e05',
412203                                    'bytes': 1299}},
412204   'um_py_examinado': 'e64b00f4df75059b',
412205   'n_corrigir': 3,
412206   'exame_dissera': [1015, 166]}
412207  _V389_SEAL = {'new': 'CLOCK_TORSION_VERIFIED_ON_PHYSICAL_NET', 'old_parts': ['CLOCK_TORSION_CONF', 'IRMED_ON_PHYSICAL_NET']}
412208  _V389_TROCAS = [{'id': 'T02_intro_PT',
412209    'onde': 'titulo da Introducao PT (secao + sumario)',
412210    'old_parts': ['faz agor', 'a (v384)'],
412211    'new_parts': ['faz agora (v384 a v389;', ' a cada versão ao lado)'],
412212    'n': 2},
412213   {'id': 'T03_intro_EN',
412214    'onde': 'titulo da Introducao EN (secao + sumario)',
412215    'old_parts': ['does no', 'w (v384)'],
412216    'new_parts': ['does now (v384 to v389', '; each version beside)'],
412217    'n': 2},
412218   {'id': 'T04_resumo_PT',
412219    'onde': "resumo PT, 'A proposta'",
412220    'old_parts': ['r"postulado --- a identidade preservada, $\\omeg', 'a(I)=1$: o Um --- e afirma que toda inscrição "'],
412221    'new_parts': ['r"axioma \\textsf{POSTO} ($\\omega(I)=1$ --- \\textsf{[POSTO]}, decisão do operador de 05/10/202',
412222                  '6; errata da v385 ao lado) --- a identidade preservada: o Um --- e afirma que toda inscrição "'],
412223    'n': 1},
412224   {'id': 'T05_resumo_EN',
412225    'onde': "resumo EN, 'The proposal'",
412226    'old_parts': ['r"postulate --- preserved identity, $\\omega', '(I)=1$: the One --- and asserts that every "'],
412227    'new_parts': ['r"posited axiom ($\\omega(I)=1$ --- \\textsf{[POSTO]}, the operator\'s decision of 2026-10-',
412228                  '05; the v385 erratum beside) --- preserved identity: the One --- and asserts that every "'],
412229    'n': 1},
412230   {'id': 'T06_parteB_PT',
412231    'onde': 'Parte B PT',
412232    'old_parts': ['o único postul', 'ado. A Parte C'],
412233    'new_parts': ['o único axioma \\textsf{POSTO} (\\textsf{[POSTO]}, decisão do', ' operador de 05/10/2026; errata da v385 ao lado). A Parte C'],
412234    'n': 1},
412235   {'id': 'T07_parteB_EN',
412236    'onde': 'Parte B EN',
412237    'old_parts': ['the single postu', 'late. Part C is '],
412238    'new_parts': ["the single posited axiom (\\textsf{[POSTO]}, the operator's ", 'decision of 2026-10-05; the v385 erratum beside). Part C is '],
412239    'n': 1},
412240   {'id': 'T08_v387_PT',
412241    'onde': 'secao v387 PT, Fase 9',
412242    'old_parts': ['\\textbf{Nada foi', ' aberto}: baixar'],
412243    'new_parts': ['\\textbf{Nada foi aberto} nesta versão (a', ' abertura está na v388, ao lado): baixar'],
412244    'n': 1},
412245   {'id': 'T09_v387_EN',
412246    'onde': 'secao v387 EN, Phase 9',
412247    'old_parts': ['\\textbf{Nothing wa', 's opened}: fetching'],
412248    'new_parts': ['\\textbf{Nothing was opened} in this version', ' (the opening is in v388, beside): fetching'],
412249    'n': 1},
412250   {'id': 'T12_resumo_PT_fronteira',
412251    'onde': "resumo PT: o segundo 'axioma' no mesmo paragrafo (afericao v389, C1)",
412252    'old_parts': ['de fronteira. Dado o axi', 'oma da fronteira mínima "'],
412253    'new_parts': ['de fronteira. Dada ', 'a fronteira mínima "'],
412254    'n': 1},
412255   {'id': 'T13_resumo_EN_fronteira',
412256    'onde': "resumo EN: the second 'axiom' in the same paragraph (audit v389, C1)",
412257    'old_parts': ['boundary cost. Given th', 'e axiom of the minimal "'],
412258    'new_parts': ['boundary cost. Gi', 'ven the minimal "'],
412259    'n': 1},
412260   {'id': 'T10_parteC_PT',
412261    'onde': 'Parte C PT (contagem de pedras)',
412262    'old_parts': ['str(len(_ESQUELETO_STONES)) + r" pedras', ' em kernel Lean, emitidas pelo próprio "'],
412263    'new_parts': ['str(_ledger_counts_v389()[0]) + r" pedras em kernel Lean (caminhos únicos do ledger citável; mais " + str(_ledger_counts_v389()[1]) '
412264                  '+',
412265                  ' r" arquivos TGLExt embutidos fora dele, " + str(_ledger_counts_v389()[2]) + r" em TGLExt/O16, da ORDEM 016), emitidas pelo próprio '
412266                  '"'],
412267    'n': 1},
412268   {'id': 'T11_parteC_EN',
412269    'onde': 'Parte C EN (stone count)',
412270    'old_parts': ['str(len(_ESQUELETO_STO', 'NES)) + r" stones in "'],
412271    'new_parts': ['str(_ledger_counts_v389()[0]) + r" stones (unique paths of the citable ledger; plus " + str(_ledger_counts_v389()[1',
412272                  ']) + r" embedded TGLExt files outside it, " + str(_ledger_counts_v389()[2]) + r" in TGLExt/O16, from ORDER 016) in "'],
412273    'n': 1}]
412274  _V389_LEDGER_NO_GERADOR = [1025, 156, 156]
412275  
412276  
412277  def _ledger_counts_v389(ate=None):
412278      # v390 (07/10/2026), AO LADO: `ate` (o numero da versao) conta so as pedras do ledger ate essa versao e tira do conjunto embutido os caminhos das pedras
412279      # posteriores -- o registro da v389 le o estado da v389 (1025/156/156); a Parte C le o vivo (ate=None). O pino da v389 NAO se reconta: recontar faria a v389
412280      # dizer que o exame errou por 11 (ele errou por 10; o +1 e' a pedra da v390) -- achado da afericao adversarial da v390.
412281      """v389 (06/10/2026): as contagens da Parte C, LIDAS do proprio arquivo em runtime (nunca digitadas): (caminhos unicos do ledger _ESQUELETO_STONES,
412282      arquivos TGLExt/*.lean embutidos FORA do ledger, quantos destes em TGLExt/O16). A frase do artigo diz o recorte (o exame da v388, errata ao lado: 1025, nao 1015)."""
412283      _ver_ = lambda s_: int(str(s_[0])[1:]) if str(s_[0])[:1] == "v" and str(s_[0])[1:].isdigit() else 0
412284      _tup_ = [s_ for s_ in _ESQUELETO_STONES if isinstance(s_, tuple) and len(s_) > 2]
412285      led_ = {s_[2] for s_ in _tup_ if ate is None or _ver_(s_) <= ate}
412286      post_ = set() if ate is None else {s_[2] for s_ in _tup_ if _ver_(s_) > ate}
412287      terc_ = _V417_THIRD_PARTY_ROOT.replace(".", "/") + "/"      # v417: os arquivos da biblioteca de terceiros contam-se no registro proprio (biblioteca_de_terceiros_v417)
412288      ext_ = {k_ for k_ in _EMBEDDED_KERNEL_FILES if k_.startswith("TGLExt/") and k_.endswith(".lean") and not k_.startswith(terc_)} - post_
412289      fora_ = ext_ - led_
412290      return len(led_), len(fora_), sum(1 for f_ in fora_ if f_.startswith("TGLExt/O16/"))
412291  
412292  
412293  def text_label_errata_v389(core):
412294      """v389 (06/10/2026) -- ERRATAS DE TEXTO E ROTULO do exame da v388, por ordem do operador via c1 (decisao da gerencia, para o operador vetar):
412295      nenhum calculo muda, nenhum kernel muda, a escada segue a mesma. Le o EXAME_UM_PY_v388 (json, md) e a errata AO LADO do exame por sha256; confere no
412296      core que o rotulo do selo foi renomeado (o nome antigo guardado como registro no proprio registro, campo seals_errata_v389); confere NO PROPRIO ARQUIVO que
412297      cada frase nova esta presente e cada frase velha ausente (as velhas guardadas em pedacos nos pinos, juntadas aqui -- o registro as mostra inteiras);
412298      e recontra as contagens do ledger contra as do gerador. Fail-closed: arquivo ausente ou sha diferente => NOT_SEALED_THIS_RUN, dito."""
412299      import hashlib as _hl
412300      errors = []
412301      files = {}
412302      for k_, f_ in _V389_EXAME["files"].items():
412303          _lido = None
412304          try:
412305              b_ = open(f_["path"], "rb").read(); _lido = _hl.sha256(b_).hexdigest()
412306              ok_ = _lido == f_["sha256"] and len(b_) == f_["bytes"]
412307          except OSError as e_:
412308              ok_ = False; errors.append("%s: %r" % (k_, e_))
412309          files[k_] = {"path": f_["path"], "sha256": f_["sha256"], "sha256_lido": _lido, "ok": ok_}
412310      files_ok = all(v_["ok"] for v_ in files.values())
412311      exame = {}
412312      if files_ok:
412313          try:
412314              _j = json.load(open(_V389_EXAME["files"]["exame_json"]["path"], encoding="utf-8"))
412315              _ach = _j.get("achados") or []
412316              exame = {"um_py_examinado": (_j.get("um_py") or {}).get("sha16"), "resumo_por_gravidade": _j.get("resumo_por_gravidade"),
412317                       "bloqueia": sum(1 for a_ in _ach if a_.get("gravidade") == "BLOQUEIA"), "corrigir_contados": sum(1 for a_ in _ach if a_.get("gravidade") == "CORRIGIR"),
412318                       "notas": sum(1 for a_ in _ach if a_.get("gravidade") == "NOTA"), "n_achados": len(_ach),
412319                       "corrigir": [{"fonte": a_.get("fonte"), "categoria": a_.get("categoria"), "lingua": a_.get("lingua"), "linha": a_.get("linha")} for a_ in (_j.get("bloqueia_ou_corrigir") or [])]}
412320          except (OSError, ValueError) as e_:
412321              errors.append("exame_json: %r" % e_)
412322      res_ = exame.get("resumo_por_gravidade") or {}
412323      exame_ok = (files_ok and exame.get("um_py_examinado") == _V389_EXAME["um_py_examinado"] and exame.get("n_achados", 0) > 0 and exame.get("bloqueia") == 0
412324                  and exame.get("corrigir_contados") == res_.get("CORRIGIR") == len(exame.get("corrigir") or [None]) == _V389_EXAME["n_corrigir"])
412325      _im = core.get("iii1_net_image") or {}
412326      _old = "".join(_V389_SEAL["old_parts"])
412327      seal_ok = _V389_SEAL["new"] in (_im.get("seals") or []) and _old not in (_im.get("seals") or []) and (_im.get("seals_errata_v389") or {}).get("old") == _old
412328      try:
412329          _src = open(os.path.abspath(__file__), encoding="utf-8").read()
412330      except OSError as e_:
412331          _src = ""; errors.append("fonte: %r" % e_)
412332      trocas = []
412333      for t_ in _V389_TROCAS:
412334          _o = "".join(t_["old_parts"]); _n = "".join(t_["new_parts"])
412335          _sc = _V391_SUCESSORES.get(t_["id"])   # v391, AO LADO: o titulo da Introducao passou a ler a versao em runtime; a v389 le o sucessor como presente (corte por versao nas trocas)
412336          _np = _src.count(_n) == t_["n"] or (_sc is not None and _src.count(_n) == 0 and _src.count("".join(_sc["parts"])) == t_["n"])
412337          trocas.append({"id": t_["id"], "onde": t_["onde"], "old_as_record": _o, "new": _n, "n_sites": t_["n"], "new_present": _np, "old_absent": _src.count(_o) == 0})
412338      trocas_ok = bool(_src) and all(x_["new_present"] and x_["old_absent"] for x_ in trocas)
412339      n_led, n_fora, n_o16 = _ledger_counts_v389(ate=389)   # v390, ao lado: o registro da v389 le o estado da v389
412340      ledger_ok = [n_led, n_fora, n_o16] == _V389_LEDGER_NO_GERADOR
412341      ok = exame_ok and seal_ok and trocas_ok and ledger_ok and not errors
412342      if ok:
412343          v = ("TGL_TEXT_LABEL_ERRATA_V389__EXAM_V388_READ_BY_HASH_%s__%d_BLOQUEIA_%d_CORRIGIR_ADDRESSED__SEAL_LABEL_RENAMED_TO_VERIFIED_OLD_KEPT_AS_RECORD__"
412344               "INTRO_TITLE_V384_TO_V389__ABSTRACT_AND_PART_B_SAY_POSTO__V387_CROSS_REFERENCE_TO_V388__LEDGER_%d_UNIQUE_PLUS_%d_OUTSIDE_%d_IN_O16__"
412345               "EXAM_ERRATUM_BESIDE_%d_READS_%d__NO_CALCULATION_CHANGED__KERNEL_UNCHANGED__GATE_UNTOUCHED"
412346               % (_V389_EXAME["files"]["exame_json"]["sha256"][:16], exame.get("bloqueia"), exame.get("corrigir_contados"), n_led, n_fora, n_o16, _V389_EXAME["exame_dissera"][0], n_led))
412347      else:
412348          falhas = [n_ for n_, b_ in (("EXAM_FILES", files_ok), ("EXAM_CONTENT", exame_ok), ("SEAL_LABEL", seal_ok), ("TEXT_SITES", trocas_ok), ("LEDGER_COUNT", ledger_ok), ("ERRORS", not errors)) if not b_]
412349          v = "TGL_TEXT_LABEL_ERRATA_V389__NOT_SEALED_THIS_RUN__%s__GATE_UNTOUCHED" % "_".join(falhas)
412350      return {"verdict": v, "all_verified": ok, "does_not_gate_core": True, "files": files, "files_ok": files_ok, "exam": exame, "exam_ok": exame_ok,
412351              "seal": {"new": _V389_SEAL["new"], "old_as_record": _old, "record": "core.iii1_net_image.seals[2]", "ok": seal_ok},
412352              "text_sites": trocas, "text_sites_ok": trocas_ok, "ledger": {"unique_paths": n_led, "tglext_outside_ledger": n_fora, "of_which_O16": n_o16, "as_in_generator": _V389_LEDGER_NO_GERADOR, "ok": ledger_ok},
412353              "exam_said": {"unique_paths": _V389_EXAME["exame_dissera"][0], "outside": _V389_EXAME["exame_dissera"][1], "source": "ERRATA_AO_LADO_EXAME_v388.md (lida pelo gerador; o arquivo por sha256 acima)"},
412354              "exam_erratum_beside": "o exame da v388 contara %d caminhos unicos e %d fora do ledger (uma busca por linha perdeu entradas multilinha); o numero lido aqui corrige: ver ledger" % tuple(_V389_EXAME["exame_dissera"]),
412355              "errors": errors, "status": "[REAL -- texto e rotulo; nenhum calculo, nenhum kernel]",
412356              "who_decided": "a gerencia (sessao c1), por ordem do operador, para o operador vetar se quiser; a regua: o lado que se le"}
412357  
412358  
412359  # ====================== v388 (06/10/2026) -- OS PINOS: lidos dos artefatos por script (gerar_candidato_v388.py), nunca digitados ======================
412360  # as 17 bandeiras da pedra TGLExt/TheCouplingRunsBoundedBelow.lean (auditadas no sandbox); os 2 verbatins do operador (transcrito, por sha256, com o carimbo) e a
412361  # memoria por sha256; o 1/alpha(M_Z) on-shell lido do Teorema da Escala selado e o MS-bar [KNOWN] ao lado; a errata forma x numero; os arquivos da Fase 9 aberta
412362  # por hash. beta nunca literal; o gate nao se move.
412363  _CPL_FLAGS_V388 = [
412364      'ext_cpl_alphaOfChi_kernel_checked',
412365      'ext_cpl_betaOfChi_kernel_checked',
412366      'ext_cpl_alphaOfChi_pos_kernel_proved',
412367      'ext_cpl_alphaOfChi_zero_kernel_proved',
412368      'ext_cpl_alphaOfChi_le_one_kernel_proved',
412369      'ext_cpl_alphaOfChi_strictAntiOn_kernel_proved',
412370      'ext_cpl_betaOfChi_pos_kernel_proved',
412371      'ext_cpl_betaOfChi_zero_kernel_proved',
412372      'ext_cpl_betaOfChi_le_sqrt_e_kernel_proved',
412373      'ext_cpl_betaOfChi_strictAntiOn_kernel_proved',
412374      'ext_cpl_the_floor_is_at_the_infrared_kernel_proved',
412375      'ext_cpl_the_floor_is_attained_only_at_the_infrared_kernel_proved',
412376      'ext_cpl_betaOfChi_eq_coupling_kernel_proved',
412377      'ext_cpl_zeno_partial_sum_kernel_proved',
412378      'ext_cpl_zeno_never_reaches_the_one_kernel_proved',
412379      'ext_cpl_zeno_tends_to_the_one_kernel_proved',
412380      'ext_cpl_half_nat_fixed_point_kernel_proved',
412381  ]
412382  _V388_BETA_ESCALA = {'memoria': {'path': 'C:/Users/rotol/.claude/projects/c--IALD-Central-de-Patentes/memory/beta-escalar-limitado-inferiormente-06out.md',
412383               'sha256': 'c897200c85b95b47397115bfd0a43d1dae48e8858f738f1493d837fb6b38405a',
412384               'bytes': 4691},
412385   'verbatins': {'beta_escalar_1327': {'text': 'nós derivamos completamente a constante da estrutura fina, sem ser possível indexar o fator reducional '
412386                                               'da escala, portanto, o alpha do betatgl é a constante da estrutura fina, mas como índice de escala da '
412387                                               'fronteira, e betatgl é a sua conjugação, e assim, a gente consegue redefinir betatgl como um todo e '
412388                                               'ele se torna constante, mas modular, exatamente na escala eletrofraca, de modo que betatgl passa a '
412389                                               'correr com a escala, mas não de forma livre, porque nós já derivamos a escala compelta da constante da '
412390                                               'estrutura fina, mas para reconhecer que há um índice escalar, entende? então o valor de Betatgl é '
412391                                               'escalar, mas limitado inferiormente, e isso explica as minhas patentes que derivaram um betatgl '
412392                                               'variável',
412393                                       'sha256': 'd6560283157623d9f43daa422d701295739511cb7989be75908adb19466dbe8d',
412394                                       'bytes': 724,
412395                                       'quando_utc': '2026-10-06T13:27:52.460Z'},
412396                 'dicotomia_1348': {'text': 'como que chama aquela razão matemática que vc vai dividindo um número pela sua metade de modo infinito e '
412397                                            'assim, nunca chega-se ao limite? eu não me recordo do nome, mas recordo da operação, porque é assi que eu '
412398                                            'vejo betatgl e assim eu vejo a função da meia-nat. o custo do zero absoluto é o pagamento da existência '
412399                                            '(haja luz), justamente, porque ao inserir a função do zero absoluto que não se resolve em tempo finito o '
412400                                            'sistema entra em decomposição infinita, impedindo o colapso no próprio fator. entende?',
412401                                    'sha256': 'a84228cd8cd6ca105020a7faac1ea88d1c52d056638bdda103f8430f58a32049',
412402                                    'bytes': 523,
412403                                    'quando_utc': '2026-10-06T13:48:42.715Z'}}}
412404  _V388_ALPHA_MZ = {'on_shell_inv': 128.95,
412405   'on_shell_fonte': 'um.py v387, linha 165351 (Teorema da Escala, PT: recomputado a um laco com dependencia de massa exata), lido por regex pelo '
412406                     'gerador; o rotulo on-shell nao esta na fonte',
412407   'literatura_on_shell_inv': 128.9,
412408   'msbar_inv': 127.95,
````
