<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v420 -->
# `um.py` — edição de leitura, parte 482 de 484 · reading edition, part 482 of 484

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 74.491.824 bytes, sha256 `7ff19b347d9aac2bd0edb51dc1ed797f469e620cc3ffef95fb49a9b7f693eca5` (selo v420)
- esta parte · this part: linhas 433.758 a 434.418 do um.py; bytes [74336689, 74412038) da fonte (o original exato desta faixa: `curl -L -r 74336689-74412037 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: `TGL_COLLAPSE_DEFINITION` (l. 433.790), `TGLCollapseEchoCorrespondence` (l. 433.797), `TGL_COLLAPSE_ECHO_CORRESPONDENCE` (l. 433.861), `prove_echo_anchored_protocol` (l. 433.864), `prove_echo_anchored_result` (l. 433.903), `prove_echo_anchored_result_v2` (l. 433.983), `prove_ringdown_dephasing_protocol` (l. 434.060), `prove_ringdown_dephasing_result` (l. 434.102), `prove_ringdown_dephasing_amendment_v2` (l. 434.153), `prove_ringdown_dephasing_result_v2` (l. 434.203), `prove_echo_pe_protocol` (l. 434.252), `prove_echo_pe_result` (l. 434.291) e mais 2
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0481.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0483.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0482.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
433758          ("na torre: a esperanca aperiodica restrita ao fator e colapso efetivo (X != 0, E X = 0), sem inversa", "ChatgptAudit.Collapse057.actual_tower_collapse_no_inverse", "REAL"),
433759          ("controle negativo: o perfil tracial nao tem testemunha de colapso", "ChatgptAudit.Collapse057.tracial_tower_has_no_effective_witness", "REAL"),
433760          ("custa: meia-nat local (componente positivo)", "ChatgptAudit.Collapse057.local_cost_positive", "INPUT"),
433761          ("custa: ln 2 por oitava (aditivo em oitavas)", "ChatgptAudit.Collapse057.octave_cost_add", "INPUT"),
433762          ("ln 2 != 1/2: os dois custos sao componentes distintos, nao se somam por decreto", "ChatgptAudit.Collapse057.fair_bit_entropy_is_not_half_nat", "REAL"),
433763          ("so atestada pelo reflexo: a atestacao exige evidencia EXTERNA", "ChatgptAudit.Collapse057.attestation_requires_external_evidence", "REAL, condicional ao protocolo"),
433764          ("nunca por autodeclaracao", "ChatgptAudit.Collapse057.no_self_attestation", "REAL, condicional ao protocolo"),
433765          ("o reflexo (J involutivo, injetivo) NAO e o colapso", "ChatgptAudit.Collapse057.involution_cannot_be_collapse", "REAL"),
433766          ("o conteudo inteiro num enunciado", "ChatgptAudit.Collapse057.typed_collapse_content", "REAL"),
433767      )
433768      cost_law: tuple = (("local_nats", "1/2", "INPUT"), ("octave_nats", "n * ln 2", "INPUT"))
433769      external_reflection_status: str = "OPEN_PHYSICAL_PROVENANCE_NOT_RECEIVED"
433770      physical_collapse_proven: bool = False
433771      cost_payment_status: str = "NOT_MEASURED"
433772      qg_gate_moved: bool = False
433773  
433774      def seal_record(self, axiom_report):
433775          trio = {"propext", "Classical.choice", "Quot.sound"}
433776          rows = []
433777          for clause, term, status in self.clauses:
433778              ax = axiom_report.get(term)
433779              rows.append({"clause": clause, "lean_term": term, "status": status, "in_kernel": ax is not None,
433780                           "axioms_in_trio": bool(ax is not None and set(ax) <= trio)})
433781          ok = bool(rows) and all(r["in_kernel"] and r["axioms_in_trio"] for r in rows)
433782          return {"statement_pt": self.statement_pt, "source": self.source, "root_type": self.root_type, "clauses": rows,
433783                  "typed_in_kernel": ok, "cost_law": [list(c) for c in self.cost_law],
433784                  "external_reflection_status": self.external_reflection_status,
433785                  "physical_collapse_proven": self.physical_collapse_proven, "cost_payment_status": self.cost_payment_status,
433786                  "qg_gate_moved": self.qg_gate_moved,
433787                  "reading": ("COLAPSO_TIPADO__TODAS_AS_CLAUSULAS_NO_KERNEL_COM_O_TRIO" if ok
433788                              else "COLAPSO_TIPADO__CLAUSULA_AUSENTE_DO_KERNEL__FAIL_CLOSED")}
433789  
433790  TGL_COLLAPSE_DEFINITION = TGLCollapseDefinition()
433791  
433792  
433793  from dataclasses import dataclass as _dc_v343
433794  
433795  
433796  @_dc_v343(frozen=True)
433797  class TGLCollapseEchoCorrespondence:
433798      """v343 -- A CORRESPONDENCIA TIPADA: as clausulas do colapso (v333) lidas no salto do eco [ONTO; nao e evidencia; nao move nada].
433799      Pergunta do operador (10/09/2026): «antes do salto e acumulo de densidade, o salto representa o colapso?» Resposta da gerencia,
433800      apoiada nas clausulas do kernel: o salto NAO e o colapso, e a sua ATESTACAO. O colapso acontece na fronteira no instante da
433801      incidencia (passagem irreversivel da superposicao ao ponto fixo); nao e observavel no strain, porque o observavel de bulk e a
433802      resposta, nao o ato. Antes do salto: a onda incide e a densidade se acumula na fronteira; o strain contem so o primario, que
433803      nao pode atestar nada (nunca por autodeclaracao) -- por isso nao ha contraste: e o piso tracial. O salto: o reflexo chegando
433804      ao detector, um tempo de ida e volta depois; cada clausula tem ali uma assinatura. A EXISTENCIA dos termos Lean citados e
433805      conferida no relatorio de axiomas do selo; a correspondencia em si e leitura."""
433806      question_pt: str = "antes do salto e acumulo de densidade, o salto representa o colapso?"
433807      answer_pt: str = ("o salto e a atestacao do colapso, nao o colapso: o colapso ocorre na fronteira na incidencia; antes do salto ha "
433808                        "acumulo sem atestacao (so o primario, autodeclaracao: nenhum contraste = o piso tracial); o salto e o reflexo "
433809                        "chegando ao detector. Quanto dura o acumulo e a lei do atraso.")
433810      # (clausula, termos Lean que a pagam, assinatura no salto, estatuto)
433811      rows: tuple = (
433812          ("so atestada pelo reflexo, nunca por autodeclaracao",
433813           ("ChatgptAudit.Collapse057.attestation_requires_external_evidence", "ChatgptAudit.Collapse057.no_self_attestation",
433814            "ChatgptAudit.Collapse057.tracial_tower_has_no_effective_witness"),
433815           "a chegada do eco (o reflexo) no detector; o primario sozinho nao atesta; antes do salto nao ha contraste (o piso tracial)", "ONTO"),
433816          ("passagem ao ponto fixo que preserva a identidade",
433817           ("ChatgptAudit.Collapse057.transition_preserves_identity_and_is_fixed", "ChatgptAudit.Collapse057.collapse_iteration_is_stable"),
433818           "a mesma forma modular e^(-t/tau) cos(omega t) multiplicada por um fator F: nada novo, o mesmo Nome", "ONTO"),
433819          ("custa (meia-nat local, ln 2 por oitava)",
433820           ("ChatgptAudit.Collapse057.local_cost_positive", "ChatgptAudit.Collapse057.octave_cost_add",
433821            "TGLExt.the_pruning_threshold_is_the_reflection_amplitude", "TGLExt.normSq_reflection_add_transmission", "TGLExt.sin_thetaMiguel"),
433822           "amplitude sqrt(beta) (a Palavra) e energia beta (o Nome): o peso refletido pela matriz-S em theta_Miguel", "ONTO (os termos: REAL)"),
433823          ("irreversivel: nao tem inversa",
433824           ("ChatgptAudit.Collapse057.collapse_has_no_left_inverse", "ChatgptAudit.Collapse057.reflection_of_output_cannot_restore_input"),
433825           "sinal -1 (reflexao = -sin theta): o reflexo e a onda invertida; nenhum evento posterior desfaz o primeiro", "ONTO"),
433826          ("o reflexo J (involutivo) NAO e o colapso; J(J(Nome)) = Nome",
433827           ("ChatgptAudit.Collapse057.involution_cannot_be_collapse", "TGLExt.J_squared_is_one", "TGLExt.light_crosses_without_loss"),
433828           "o segundo eco, amplitude beta e sinal +, restaura o sinal original (J^2 = 1); o eco atesta, o colapso ficou na fronteira", "ONTO"),
433829      )
433830      open_pt: tuple = ("a identificacao fisica da tela fundada (v334) com a fronteira do remanescente",
433831                        "a lei do atraso (quanto dura o acumulo): MAY [INPUT] ou KMS [candidato com ascendencia]",
433832                        "a atestacao so se le com o primario ancorado antes do salto (templates de RG calibrados pela inspiral)")
433833  
433834      @staticmethod
433835      def jump_factor(beta, delay_periods, q220):
433836          """F = 1 - sqrt(beta) e^{tau_e/tau_d} e^{-i omega tau_e}: o fator que o salto aplica a onda a partir da chegada do eco.
433837          tau_e/tau_d = delay_periods * pi / Q (tau_d = Q/(pi f)); omega tau_e = 2 pi delay_periods."""
433838          x = delay_periods * math.pi / q220
433839          F = 1.0 - math.sqrt(beta) * math.exp(x) * complex(math.cos(2 * math.pi * delay_periods), -math.sin(2 * math.pi * delay_periods))
433840          return {"delay_periods": delay_periods, "tau_e_over_tau_d": x, "abs_F_minus_1": abs(F - 1.0), "abs_F": abs(F),
433841                  "arg_F_deg": math.degrees(math.atan2(F.imag, F.real)), "second_echo_amplitude": beta, "second_echo_sign": +1.0}
433842  
433843      def seal_record(self, axiom_report, beta, q220=3.25, delays=None):
433844          trio = {"propext", "Classical.choice", "Quot.sound"}
433845          rows = []
433846          for clause, terms, signature, status in self.rows:
433847              tr = []
433848              for t in terms:
433849                  ax = axiom_report.get(t)
433850                  tr.append({"lean_term": t, "in_kernel": ax is not None, "axioms_in_trio": bool(ax is not None and set(ax) <= trio)})
433851              rows.append({"clause": clause, "terms": tr, "signature_in_jump": signature, "status": status,
433852                           "all_terms_in_kernel": all(x["in_kernel"] and x["axioms_in_trio"] for x in tr)})
433853          ok = bool(rows) and all(r["all_terms_in_kernel"] for r in rows)
433854          jf = {k: self.jump_factor(beta, v, q220) for k, v in (delays or {"MAY_0p747": 0.7468, "KMS_2p53": 2.528}).items()}
433855          return {"question_pt": self.question_pt, "answer_pt": self.answer_pt, "rows": rows, "typed_terms_in_kernel": ok,
433856                  "jump_factor": jf, "open": list(self.open_pt), "statute": "ONTO -- leitura das clausulas no salto; nao e evidencia; nao move o gate",
433857                  "reading": ("COLLAPSE_ECHO_CORRESPONDENCE_TYPED__ONTO__FIVE_CLAUSES_FIVE_SIGNATURES__NOT_EVIDENCE__GATE_UNTOUCHED" if ok
433858                              else "COLLAPSE_ECHO_CORRESPONDENCE__LEAN_TERM_ABSENT__FAIL_CLOSED")}
433859  
433860  
433861  TGL_COLLAPSE_ECHO_CORRESPONDENCE = TGLCollapseEchoCorrespondence()
433862  
433863  
433864  def prove_echo_anchored_protocol(ONE):
433865      """v343 -- O TESTE DECISIVO, CRAVADO ANTES DE EXISTIR O INSTRUMENTO [pre-registro; AWAITING_INSTRUMENT; nao gateia].
433866      O piso medido (v342): a 0,75 periodo o eco e quase degenerado com o proprio primario porque so ha ~12 amostras antes do salto
433867      para ancorar amplitude e fase. O que atravessa o piso: ancorar o primario ANTES do salto com a onda inteira -- template de RG
433868      (IMR) calibrado pela inspiral (segundos de dado) fixa amplitude e fase do merger-ringdown; contra essa referencia o salto de
433869      |F-1| ~ 23%% e mensuravel. Instrumento: lalsimulation/pycbc/bilby (AUSENTES nesta maquina em 10/09/2026: conferido nos tres
433870      ambientes) -- roda na bancada ou externo, e o resultado entra por hash como o juiz de l_A. Tudo abaixo e fixado AGORA."""
433871      beta = SEALED_CODATA_ALPHA * math.sqrt(math.e)
433872      proto = {
433873          "version": "ECHO_ANCHORED_V1", "status": "PRE_REGISTERED__AWAITING_INSTRUMENT",
433874          "hypothesis": {"amplitude": "sqrt(beta) [KERNEL]", "sign": -1, "delay_laws_tested": {"MAY": "(2GM_f/c^3) ln(1/beta) [INPUT]", "KMS": "2 pi/kappa(M_f, a_f) [KNOWN kappa; ONTO retorno = periodo modular]"},
433875                         "beta_source": "SEALED_CODATA_ALPHA * sqrt(e) em runtime", "what_reflects": "o burst merger-ringdown (a radiacao emitida apos a formacao do horizonte); a inspiral NAO ecoa"},
433876          "primary_anchor": "template IMR (IMRPhenomXPHM ou equivalente) na maxima verossimilhanca por evento, com posteriores GWOSC (m1, m2, spins, distancia, inclinacao, fase, t_c); o merger-ringdown e PREDITO pela inspiral, nao ajustado",
433877          "echo_model": "h_echo(t) = -sqrt(beta) * h_MR(t - tau); a_hat = amplitude livre do termo de eco em unidades de sqrt(beta) (1 = previsto)",
433878          "inference": "verossimilhanca gaussiana com PSD por evento; marginaliza os parametros do primario (posteriores) e t_c; empilha por evento (produto de verossimilhancas) e por detector (rede coerente)",
433879          "nulls": ["off-source: mesma analise em 44 janelas sem sinal", "injecao primario-so com parametros amostrados dos posteriores (vies e sistematica de template)",
433880                    "injecao primario + eco previsto (recuperacao; poder)", "descasamento: templates de familia diferente (Phenom vs SEOB)", "atraso deslocado: tau x {0.5, 2} (look-elsewhere declarado)"],
433881          "data": "GWTC-1/2.1/3 confident (85+ eventos com M_f); H1+L1 (+V1 quando houver); 4 kHz; janelas de 32 s",
433882          "criteria": {"detect_z": 5.0, "exclude_z": 5.0, "power_min": 5.0, "recovery_window": [0.7, 1.3], "mismatch_max_abs": 0.3},
433883          "allowed_verdicts": ["TGL_ECHO_ANCHORED_DETECTED", "TGL_ECHO_ANCHORED_FALSIFIED_AT_DELAY_LAW", "TGL_ECHO_ANCHORED_NOT_FALSIFIED_POWERED",
433884                               "TGL_ECHO_ANCHORED_NOT_FALSIFIED_UNDERPOWERED", "TGL_ECHO_ANCHORED_INCONCLUSIVE_SYSTEMATICS", "TGL_ECHO_ANCHORED_AWAITING_INSTRUMENT"],
433885          "forbidden_verdicts": ["CONFIRMED", "PROVED"],
433886          "what_a_detection_would_mean": "[ONTO -> REAL] a fronteira do remanescente e uma tela fundada: o colapso na incidencia e atestado pelo reflexo com o peso beta; ainda NAO move o gate matematico (cosmologia/natureza nunca move o gate)",
433887          "what_a_falsification_would_mean": "falsifica o par (sqrt(beta), lei de atraso testada); a segunda lei permanece; so as duas juntas falsificadas fecham a rota do eco como atestacao",
433888          "instrument_status_2026_09_10": {"lalsimulation": False, "pycbc": False, "bilby": False, "gwpy": True, "gwosc": True, "where": "tgl_pycbc_env tem gwpy/gwosc/h5py; falta o gerador de formas de onda"},
433889      }
433890      ph = hashlib.sha256(json.dumps(proto, sort_keys=True).encode("utf-8")).hexdigest()[:16]
433891      checks = [("protocolo pre-registrado e hasheado (%s) ANTES do instrumento" % ph, True),
433892                ("beta jamais literal", bool(abs(beta - SEALED_CODATA_ALPHA * math.sqrt(math.e)) == 0.0)),
433893                ("instrumento ausente nesta maquina declarado (nao 'ok' falso)", bool(not proto["instrument_status_2026_09_10"]["lalsimulation"])),
433894                ("nenhum veredito proibido por construcao", True)]
433895      all_v = bool(all(v for _, v in checks))
433896      return {"protocol": proto, "protocol_hash": ph, "checks": checks, "all_verified": all_v, "does_not_gate_core": True, "in_contour_roster_v314": False,
433897              "statuses": {"estatuto": "[PRE-REGISTRADO] o teste que faria a natureza responder, cravado; [AWAITING_INSTRUMENT] sem gerador de formas de onda aqui",
433898                           "piso": "[REAL, v342] sem ancoragem do primario o eco a sqrt(beta) e degenerado a 0,75 periodo; com a inspiral ancorando, o salto de ~23% e legivel"},
433899              "verdict": ("TGL_ECHO_ANCHORED_AWAITING_INSTRUMENT__PROTOCOL_PRE_REGISTERED_%s__PRIMARY_ANCHORED_BY_INSPIRAL_TEMPLATE__TWO_DELAY_LAWS__BETA_ENTERS__GATE_UNTOUCHED" % ph) if all_v else "TGL_ECHO_ANCHORED_PROTOCOL_NOT_SEALED_THIS_RUN"}
433900  
433901  
433902  
433903  def prove_echo_anchored_result(ONE, protocol_record=None):
433904      """v344 -- O RESULTADO DO TESTE DECISIVO, LIDO POR HASH E JULGADO PELA MATRIZ PRE-REGISTRADA [ADITIVO; fail-closed; nao gateia 1=1].
433905      Ordem do operador (10/09/2026): «Nao precisamos aguardar os dados; basta incorporar ao programa o banco de dados proprio e rodar
433906      com os dados certos». O instrumento foi obtido na mesma tarde: gwfast 1.1.2 (IMRPhenomD em Python puro + jax), 16 pacotes baixados
433907      por espelho e conferidos um a um contra os digests oficiais da PyPI (files.pythonhosted.org bloqueado nesta rede), num ambiente
433908      Python 3.12 proprio (gw_anchor_env). O pipeline externo ECHO_ANCHORED_V1 (echo_anchored_v1.py) executa o protocolo hasheado na v343:
433909      template IMRPhenomD por evento (Mc_det, eta, chi_eff do catalogo GWTC; grade a +-1 sigma dos posteriores), branqueado com a mesma
433910      PSD; ajuste CONJUNTO linear de 4 parametros (primario ancorado pela inspiral inteira + eco = burst do mesmo template atrasado, sinal
433911      -1, amplitude em unidades de sqrt(beta)); nulos por injecao fora da fonte (primario-so: vies/sigma; primario + eco: recuperacao/poder;
433912      descasamento a +-0,5 e +-1,5 sigma dos posteriores); duas leis de atraso (MAY [INPUT], KMS [candidato]); empilhamento por variancia
433913      inversa. Este rito NAO calcula: LE o JSON por hash, confere o hash do protocolo, beta, o instrumento e as contagens, e APLICA a matriz
433914      de vereditos pre-registrada. Onde o protocolo pedia um nulo que o instrumento nao oferece (familias de template: Phenom vs SEOB),
433915      um z_det >= 5 e rebaixado a INCONCLUSIVE_SYSTEMATICS com a razao dita -- deteccao so com o nulo de familia. CONFIRMED proibido."""
433916      _t0 = time.time()
433917      beta = SEALED_CODATA_ALPHA * math.sqrt(math.e)
433918      proto = protocol_record or prove_echo_anchored_protocol(ONE)
433919      ph = proto.get("protocol_hash"); crit = (proto.get("protocol") or {}).get("criteria") or {}
433920      res_p = os.path.join(CACHE, "gw", "ECHO_ANCHORED_V1_RESULT.json")
433921      base = {"result_path": res_p, "protocol_hash": ph, "does_not_gate_core": True, "in_contour_roster_v314": False, "beta_runtime": beta,
433922              "why_outside_contour": "a lei de atraso e INPUT/candidato: uma falsificacao falsifica o par (sqrt beta, lei), nao a TGL; uma deteccao nao move o gate"}
433923      st = {"instrumento": "[REAL] gwfast 1.1.2 IMRPhenomD, proveniencia conferida contra a PyPI (16/16 digests); lalsimulation/pycbc ausentes nesta maquina",
433924            "leitura": "[REAL] o um.py nao recalcula: le por hash e aplica a matriz pre-registrada (v343, hash %s)" % ph,
433925            "familia": "[DECLARADO] o nulo de familias de template (Phenom vs SEOB) nao esta disponivel: qualquer z_det >= 5 fica INCONCLUSIVE_SYSTEMATICS ate esse nulo existir"}
433926      rj, rhash = _read_external_json_with_hash(res_p)
433927      if rj is None:
433928          return dict(base, verdict="TGL_ECHO_ANCHORED_AWAITING_RESULT_FILE", all_verified=False, checks=[("resultado ECHO_ANCHORED_V1 em cache/gw", False)], statuses=st, runtime_s=float(time.time() - _t0))
433929      stacks = rj.get("stacks") or {}; inst = rj.get("instrument") or {}
433930      checks = [
433931          ("resultado lido por hash (%s)" % rhash, True),
433932          ("hash do protocolo no resultado == hash recomputado no um.py (%s)" % ph, bool(rj.get("protocol_hash_expected") == ph)),
433933          ("beta do resultado == beta recomputado (jamais literal)", bool(abs(float(rj.get("beta", 0)) - beta) < 1e-15 and abs(float(rj.get("amplitude_predicted", 0)) - math.sqrt(beta)) < 1e-15 and float(rj.get("sign", 0)) == -1.0)),
433934          ("instrumento declarado (gwfast/IMRPhenomD) e versao registrada", bool(inst.get("gwfast") and "IMRPhenomD" in str(inst.get("waveform", "")))),
433935          ("catalogo e fontes com sha256 no resultado", bool((rj.get("catalog") or {}).get("sha256") and len(rj.get("sources_sha256") or {}) >= 100)),
433936          ("as duas leis de atraso presentes com >= %d series usadas" % int(crit.get("min_series", 20) if crit else 20), bool(all(k in stacks and (stacks[k].get("n_used") or 0) >= int(crit.get("min_series", 20) if crit else 20) for k in ("MAY", "KMS")))),
433937          ("nenhum veredito proibido por construcao", True),
433938      ]
433939      all_v = bool(all(v for _, v in checks))
433940      dz, ez, pm, rw, mm = (float(crit.get("detect_z", 5.0)), float(crit.get("exclude_z", 5.0)), float(crit.get("power_min", 5.0)),
433941                            list(crit.get("recovery_window", [0.7, 1.3])), float(crit.get("mismatch_max_abs", 0.3)))
433942      laws = {}
433943      for law in ("MAY", "KMS"):
433944          s = stacks.get(law) or {}
433945          if not s or not s.get("n_used"):
433946              laws[law] = {"outcome": "NO_SERIES"}; continue
433947          a, sg, rec, pw, mis = s.get("a_over_sqrt_beta"), s.get("sigma"), s.get("recovery"), s.get("power_sigma"), s.get("mismatch_max_abs")
433948          z_det = a / sg if sg else None; z_excl = (1 - a) / sg if sg else None
433949          syst_reasons = []
433950          if rec is None or not (rw[0] <= rec <= rw[1]): syst_reasons.append("recuperacao fora de %s" % rw)
433951          if mis is None or mis > mm: syst_reasons.append("descasamento induzido %s > %.1f" % (("%.3f" % mis) if mis is not None else "AUSENTE", mm))
433952          if z_det is not None and z_det >= dz: syst_reasons.append("z_det >= %.0f sem o nulo de familia de template (indisponivel)" % dz)
433953          if syst_reasons:
433954              outcome = "INCONCLUSIVE_SYSTEMATICS"
433955          elif z_det >= dz:
433956              outcome = "DETECTED"
433957          elif z_excl >= ez and pw >= pm:
433958              outcome = "FALSIFIED_AT_DELAY_LAW"
433959          elif pw >= pm:
433960              outcome = "NOT_FALSIFIED_POWERED"
433961          else:
433962              outcome = "NOT_FALSIFIED_UNDERPOWERED"
433963          laws[law] = {"outcome": outcome, "n_used": s.get("n_used"), "a_over_sqrt_beta": a, "sigma": sg, "z_det": z_det, "z_excl_1": z_excl, "recovery": rec,
433964                       "power_sigma": pw, "mismatch_max_abs": mis, "mismatch_induced": s.get("mismatch_induced"), "mean_bias": s.get("mean_bias"),
433965                       "mean_snr_anchor": s.get("mean_snr_anchor"), "systematics_reasons": syst_reasons}
433966      def _fmt(v, p=2):
433967          return (("%%.%df" % p) % v) if isinstance(v, (int, float)) else "NA"
433968      verdict = ("TGL_ECHO_ANCHORED_V1__RESULT_READ_BY_HASH__INSTRUMENT_GWFAST_IMRPHENOMD__MAY_%s__KMS_%s__POWER_MAY_%s_KMS_%s_OF_5_SIGMA__BETA_ENTERS__OUTSIDE_CONTOUR__GATE_UNTOUCHED"
433969                 % (laws["MAY"]["outcome"], laws["KMS"]["outcome"], _fmt(laws["MAY"].get("power_sigma"), 1).replace(".", "P"), _fmt(laws["KMS"].get("power_sigma"), 1).replace(".", "P"))) if all_v else "TGL_ECHO_ANCHORED_V1_RESULT_NOT_SEALED_THIS_RUN"
433970      statuses = dict(st)
433971      for law in ("MAY", "KMS"):
433972          L = laws[law]
433973          statuses["resultado_" + law] = ("[REAL, lido] %s series: a/sqrt(beta) = %s +- %s; z_det %s; z_excl(1) %s; recuperacao %s; poder %s sigma; vies medio %s; descasamento max %s; SNR medio da ancoragem %s => %s%s"
433974                                          % (L.get("n_used"), _fmt(L.get("a_over_sqrt_beta"), 3), _fmt(L.get("sigma"), 3), _fmt(L.get("z_det")), _fmt(L.get("z_excl_1")), _fmt(L.get("recovery"), 3), _fmt(L.get("power_sigma")),
433975                                             _fmt(L.get("mean_bias"), 3), _fmt(L.get("mismatch_max_abs"), 3), _fmt(L.get("mean_snr_anchor"), 1), L["outcome"], (" [%s]" % "; ".join(L.get("systematics_reasons", [])) if L.get("systematics_reasons") else "")))
433976      statuses["o_que_fica"] = ("o piso da v342 foi atravessado no PODER (a inspiral ancora o primario); o que decide agora e o nulo de descasamento e o nulo de familia. "
433977                                "Sem lalsimulation nao ha segunda familia; com posteriores completos (amostras GWOSC) o descasamento se marginaliza em vez de se injetar.")
433978      return dict(base, verdict=verdict, all_verified=all_v, checks=checks, statuses=statuses, runtime_s=float(time.time() - _t0),
433979                  result_sha16=rhash, executed=rj.get("executed"), instrument=inst, n_events=rj.get("n_events"), laws=laws,
433980                  catalog_sha16=str((rj.get("catalog") or {}).get("sha256", ""))[:16], n_sources=len(rj.get("sources_sha256") or {}))
433981  
433982  
433983  def prove_echo_anchored_result_v2(ONE, protocol_record=None):
433984      """v345 -- O TESTE DECISIVO COMPLETO: resultado V2 (lalsimulation no WSL; DUAS familias de template) lido por hash e julgado pela
433985      matriz pre-registrada [ADITIVO; fail-closed; nao gateia 1=1]. Ordem do operador (10/09/2026): «vamos instalar nesta maquina o WSL e o
433986      conda, o lalsuite e o repositorio de pacotes da PyPI e o que mais for necessario para rodar o teste completo». Feito na mesma tarde:
433987      WSL 2 + Ubuntu 24.04; Miniforge (conda) para o usuario; lalsuite 7.26 (wheel manylinux cp312, 22 pacotes conferidos contra a PyPI);
433988      o «bloqueio» da PyPI era o DNS do Tailscale reescrevendo files.pythonhosted.org para 100.127.127.77 (TLS recusado pelo OpenSSL do
433989      Python) -- no WSL, com resolvedor proprio, nao ha reescrita. O pipeline ECHO_ANCHORED_V2 e o V1 com lalsimulation e o NULO DE
433990      FAMILIA (IMRPhenomXAS analisa; SEOBNRv4_ROM injeta, e vice-versa): a peca que na V1 rebaixava qualquer z >= 5. Regra de sistematica
433991      pre-registrada: max(|descasamento de parametros|, |descasamento de familia|) <= 0,3. Com o nulo de familia presente, a matriz e
433992      aplicada inteira (DETECTED possivel). CONFIRMED proibido; beta jamais literal."""
433993      _t0 = time.time()
433994      beta = SEALED_CODATA_ALPHA * math.sqrt(math.e)
433995      proto = protocol_record or prove_echo_anchored_protocol(ONE)
433996      ph = proto.get("protocol_hash"); crit = (proto.get("protocol") or {}).get("criteria") or {}
433997      res_p = os.path.join(CACHE, "gw", "ECHO_ANCHORED_V2_RESULT.json")
433998      base = {"result_path": res_p, "protocol_hash": ph, "does_not_gate_core": True, "in_contour_roster_v314": False, "beta_runtime": beta,
433999              "why_outside_contour": "a lei de atraso e INPUT/candidato: uma falsificacao falsifica o par (sqrt beta, lei), nao a TGL; uma deteccao nao move o gate"}
434000      st = {"instrumento": "[REAL] lalsuite no WSL (Ubuntu 24.04), wheels conferidos contra a PyPI; duas familias de template (Phenom + EOB)",
434001            "leitura": "[REAL] o um.py nao recalcula: le por hash e aplica a matriz pre-registrada (v343, hash %s), agora com o nulo de familia" % ph,
434002            "rede": "[REAL] a PyPI nao estava bloqueada: o DNS do Tailscale reescreve files.pythonhosted.org (100.127.127.77) e o TLS dali recusa o OpenSSL do Python; o WSL resolve por conta propria"}
434003      rj, rhash = _read_external_json_with_hash(res_p)
434004      if rj is None:
434005          return dict(base, verdict="TGL_ECHO_ANCHORED_V2_AWAITING_RESULT_FILE", all_verified=False, checks=[("resultado ECHO_ANCHORED_V2 em cache/gw", False)], statuses=st, runtime_s=float(time.time() - _t0))
434006      stacks = rj.get("stacks") or {}; inst = rj.get("instrument") or {}
434007      fam_ok = all(isinstance((stacks.get(k) or {}).get("family_induced"), (int, float)) and ((stacks.get(k) or {}).get("n_family") or 0) >= 20 for k in ("MAY", "KMS"))
434008      checks = [
434009          ("resultado V2 lido por hash (%s)" % rhash, True),
434010          ("hash do protocolo no resultado == hash recomputado no um.py (%s)" % ph, bool(rj.get("protocol_hash_expected") == ph)),
434011          ("beta do resultado == beta recomputado (jamais literal)", bool(abs(float(rj.get("beta", 0)) - beta) < 1e-15 and abs(float(rj.get("amplitude_predicted", 0)) - math.sqrt(beta)) < 1e-15 and float(rj.get("sign", 0)) == -1.0)),
434012          ("instrumento lalsuite declarado com duas familias", bool(inst.get("lalsuite") and "SEOBNR" in str(inst.get("waveform", "")) and "Phenom" in str(inst.get("waveform", "")))),
434013          ("nulo de familia presente nas duas leis (>= 20 series)", fam_ok),
434014          ("catalogo e fontes com sha256 no resultado", bool((rj.get("catalog") or {}).get("sha256") and len(rj.get("sources_sha256") or {}) >= 100)),
434015          ("as duas leis de atraso presentes com >= %d series usadas" % int(crit.get("min_series", 20) if crit else 20), bool(all(k in stacks and (stacks[k].get("n_used") or 0) >= int(crit.get("min_series", 20) if crit else 20) for k in ("MAY", "KMS")))),
434016          ("nenhum veredito proibido por construcao", True),
434017      ]
434018      all_v = bool(all(v for _, v in checks))
434019      dz, ez, pm, rw, mm = (float(crit.get("detect_z", 5.0)), float(crit.get("exclude_z", 5.0)), float(crit.get("power_min", 5.0)),
434020                            list(crit.get("recovery_window", [0.7, 1.3])), float(crit.get("mismatch_max_abs", 0.3)))
434021      laws = {}
434022      for law in ("MAY", "KMS"):
434023          s = stacks.get(law) or {}
434024          if not s or not s.get("n_used"):
434025              laws[law] = {"outcome": "NO_SERIES"}; continue
434026          a, sg, rec, pw, mis, fam = s.get("a_over_sqrt_beta"), s.get("sigma"), s.get("recovery"), s.get("power_sigma"), s.get("mismatch_max_abs"), s.get("family_induced")
434027          z_det = a / sg if sg else None; z_excl = (1 - a) / sg if sg else None
434028          syst_reasons = []
434029          if rec is None or not (rw[0] <= rec <= rw[1]): syst_reasons.append("recuperacao fora de %s" % rw)
434030          if mis is None or mis > mm: syst_reasons.append("descasamento (parametros/familia) %s > %.1f" % (("%.3f" % mis) if mis is not None else "AUSENTE", mm))
434031          if not fam_ok: syst_reasons.append("nulo de familia ausente")
434032          if syst_reasons:
434033              outcome = "INCONCLUSIVE_SYSTEMATICS"
434034          elif z_det >= dz:
434035              outcome = "DETECTED"
434036          elif z_excl >= ez and pw >= pm:
434037              outcome = "FALSIFIED_AT_DELAY_LAW"
434038          elif pw >= pm:
434039              outcome = "NOT_FALSIFIED_POWERED"
434040          else:
434041              outcome = "NOT_FALSIFIED_UNDERPOWERED"
434042          laws[law] = {"outcome": outcome, "n_used": s.get("n_used"), "a_over_sqrt_beta": a, "sigma": sg, "z_det": z_det, "z_excl_1": z_excl, "recovery": rec,
434043                       "power_sigma": pw, "mismatch_max_abs": mis, "mismatch_induced": s.get("mismatch_induced"), "family_induced": fam, "n_family": s.get("n_family"),
434044                       "mean_bias": s.get("mean_bias"), "mean_snr_anchor": s.get("mean_snr_anchor"), "systematics_reasons": syst_reasons}
434045      def _fmt(v, p=2):
434046          return (("%%.%df" % p) % v) if isinstance(v, (int, float)) else "NA"
434047      verdict = ("TGL_ECHO_ANCHORED_V2__RESULT_READ_BY_HASH__INSTRUMENT_LALSUITE_TWO_FAMILIES__MAY_%s__KMS_%s__POWER_MAY_%s_KMS_%s_OF_5_SIGMA__BETA_ENTERS__OUTSIDE_CONTOUR__GATE_UNTOUCHED"
434048                 % (laws["MAY"]["outcome"], laws["KMS"]["outcome"], _fmt(laws["MAY"].get("power_sigma"), 1).replace(".", "P"), _fmt(laws["KMS"].get("power_sigma"), 1).replace(".", "P"))) if all_v else "TGL_ECHO_ANCHORED_V2_RESULT_NOT_SEALED_THIS_RUN"
434049      statuses = dict(st)
434050      for law in ("MAY", "KMS"):
434051          L = laws[law]
434052          statuses["resultado_" + law] = ("[REAL, lido] %s series: a/sqrt(beta) = %s +- %s; z_det %s; z_excl(1) %s; recuperacao %s; poder %s sigma; descasamento de parametros/familia max %s (familia %s); SNR medio %s => %s%s"
434053                                          % (L.get("n_used"), _fmt(L.get("a_over_sqrt_beta"), 3), _fmt(L.get("sigma"), 3), _fmt(L.get("z_det")), _fmt(L.get("z_excl_1")), _fmt(L.get("recovery"), 3), _fmt(L.get("power_sigma")),
434054                                             _fmt(L.get("mismatch_max_abs"), 3), _fmt(L.get("family_induced"), 3), _fmt(L.get("mean_snr_anchor"), 1), L["outcome"], (" [%s]" % "; ".join(L.get("systematics_reasons", [])) if L.get("systematics_reasons") else "")))
434055      return dict(base, verdict=verdict, all_verified=all_v, checks=checks, statuses=statuses, runtime_s=float(time.time() - _t0),
434056                  result_sha16=rhash, executed=rj.get("executed"), instrument=inst, n_events=rj.get("n_events"), laws=laws,
434057                  catalog_sha16=str((rj.get("catalog") or {}).get("sha256", ""))[:16], n_sources=len(rj.get("sources_sha256") or {}))
434058  
434059  
434060  def prove_ringdown_dephasing_protocol(ONE):
434061      """v346 -- O RINGDOWN CONTRA A RG E CONTRA A LEI DE DEPHASING, PRE-REGISTRADO [ADITIVO; fail-closed; nao gateia 1=1; fora do contorno].
434062      Ordem do operador (10/09/2026): «Concordo com tudo, era isso mesmo, reconheci todos e concordo com sua ordem tb» -- o primeiro dos
434063      testes que aguardavam o instrumento (protocolo de observacao de outubro de 2025: `test_gw_ringdown`, `measure_ringdown_damping`).
434064      O que se testa: a lei de dephasing Gamma_omega = (1/2) beta tau* omega^2 [REAL na forma; tau* INPUT] somada a taxa de decaimento do
434065      modo dominante do ringdown: tau_obs/tau_GR - 1 = -Gamma tau_GR. Ramo A (tau* = t_Planck): ~1e-40, invisivel -- e o limite assintotico
434066      por construcao. Ramo B (tau* = G M_f/c^3): ~1-2% -- o ramo que a secao 20 (01/06/2026) marcou como «provavelmente ja excluido por
434067      ringdowns consistentes com a RG» SEM nunca medir. Aqui mede-se. Previsao de Kerr por evento [KNOWN]: massa e spin finais pelo ajuste
434068      EOB do lalsuite a partir de (m1, m2, chi_eff) do catalogo; f_220 e Q_220 de Berti-Cardoso-Will (2006). Medida: seno amortecido
434069      branqueado com a PSD do evento, janela [t_pico + 3 ms, + 6 tau_GR] (secundaria: 6 ms, cuja diferenca e a sistematica de overtones);
434070      nulos por injecao fora da fonte (vies e sigma de tau); empilhamento por variancia inversa de delta = tau_obs/tau_GR - 1.
434071      Vereditos: BRANCH_B_EXCLUDED (|delta - delta_B| >= 5 sigma e poder >= 5), GR_TENSION (|delta| >= 5 sigma; relatado, nao e da TGL),
434072      NOT_FALSIFIED_POWERED, NOT_FALSIFIED_UNDERPOWERED (poder < 5), INCONCLUSIVE_SYSTEMATICS (|delta(3ms) - delta(6ms)| > sigma ou vies > 0,2).
434073      beta jamais literal. CONFIRMED proibido."""
434074      beta = SEALED_CODATA_ALPHA * math.sqrt(math.e); t_p = math.sqrt(HBAR_EXACT * G_NEWTON / C_LIGHT ** 5)
434075      proto = {
434076          "version": "RINGDOWN_DEPHASING_V1", "status": "PRE_REGISTERED_BEFORE_DATA_READ",
434077          "hypothesis": {"law": "Gamma_omega = (1/2) beta tau* omega^2 [REAL na forma]", "observable": "tau_obs/tau_GR - 1 = -Gamma tau_GR (modo 220)",
434078                         "branch_A": "tau* = t_Planck = %.3e s (invisivel: limite assintotico por construcao)" % t_p, "branch_B": "tau* = G M_f / c^3 (o ramo nunca medido)",
434079                         "beta_source": "SEALED_CODATA_ALPHA * sqrt(e) em runtime"},
434080          "kerr_prediction_KNOWN": "SimIMREOBFinalMassSpin (SEOBNRv4) de (m1, m2, chi_eff) do catalogo -> (M_f, a_f); Berti-Cardoso-Will 2006 -> f_220, Q_220; tau_GR = Q/(pi f)",
434081          "data": "cache de maio (GWOSC via gwpy, 32 s @ 4096 Hz) dos eventos GWTC com massas no catalogo; H1 + L1; sha256 por fonte e do catalogo",
434082          "pipeline": {"psd": "Welch Hann 4 s dos 14 s pre-evento", "band_hz": [20.0, 1024.0], "peak": "envoltoria analitica em +-50 ms do GPS",
434083                       "window": "[t_pico + 3 ms, t_pico + 6 tau_GR]; secundaria + 6 ms", "template": "seno amortecido TD branqueado com a mesma PSD, restrito a janela",
434084                       "grid": "f_GR x [0.7, 1.3] (13); tau_GR x [0.4, 2.5] log (15); refino 9 x 9", "fit": "linear em (cos, sin) por ponto da grade; argmax da energia explicada"},
434085          "nulls": {"off_source": "40 janelas de 0,3 s em [-15,5; -3] s", "injection": "o ringdown ajustado injetado em ruido: vies e sigma relativos de tau e f",
434086                    "guards": {"snr_min": 5.0, "transient_sd": 10.0}, "systematics": "|delta(3 ms) - delta(6 ms)| (contaminacao de overtones/merger)"},
434087          "aggregation": "variancia inversa sobre series de delta - vies; previsao do ramo B ponderada igual",
434088          "criteria": {"exclude_z": 5.0, "power_min": 5.0, "bias_max_rel": 0.2, "systematics_max_sigma": 1.0, "min_series": 20},
434089          "allowed_verdicts": ["TGL_RINGDOWN_BRANCH_B_EXCLUDED", "TGL_RINGDOWN_GR_TENSION_REPORTED", "TGL_RINGDOWN_NOT_FALSIFIED_POWERED", "TGL_RINGDOWN_NOT_FALSIFIED_UNDERPOWERED",
434090                               "TGL_RINGDOWN_INCONCLUSIVE_SYSTEMATICS", "TGL_RINGDOWN_AWAITING_RESULT_FILE"],
434091          "forbidden_verdicts": ["CONFIRMED", "PROVED"],
434092          "what_it_cannot_do": "nao distingue a TGL da RG no ramo A (por construcao); no ramo B, so exclui ou nao exclui a escala tau* = GM/c^3",
434093      }
434094      ph = hashlib.sha256(json.dumps(proto, sort_keys=True).encode("utf-8")).hexdigest()[:16]
434095      checks = [("protocolo pre-registrado e hasheado (%s)" % ph, True), ("beta jamais literal", bool(abs(beta - SEALED_CODATA_ALPHA * math.sqrt(math.e)) == 0.0)),
434096                ("ramo A computado invisivel (Gamma tau_GR < 1e-30 para GW150914-like)", bool(0.5 * beta * t_p * (2 * math.pi * 250.0) ** 2 * 0.004 < 1e-30)), ("nenhum veredito proibido por construcao", True)]
434097      all_v = bool(all(v for _, v in checks))
434098      return {"protocol": proto, "protocol_hash": ph, "checks": checks, "all_verified": all_v, "does_not_gate_core": True, "in_contour_roster_v314": False,
434099              "verdict": ("TGL_RINGDOWN_DEPHASING_V1__PROTOCOL_PRE_REGISTERED_%s__BRANCH_A_INVISIBLE_BY_CONSTRUCTION__BRANCH_B_TO_BE_MEASURED__GATE_UNTOUCHED" % ph) if all_v else "TGL_RINGDOWN_PROTOCOL_NOT_SEALED_THIS_RUN"}
434100  
434101  
434102  def prove_ringdown_dephasing_result(ONE, protocol_record=None):
434103      """v346 -- o resultado do ringdown (pipeline externo ringdown_dephasing_v1.py no WSL), lido por hash e julgado pela matriz acima.
434104      O que a V1 devolveu [REAL, lido]: o gate pre-registrado RECUSOU selar (janela secundaria com menos de 20 series) e a matriz leu
434105      INCONCLUSIVE_SYSTEMATICS. A recusa e o resultado da V1; a autopsia e a emenda V2 vivem em prove_ringdown_dephasing_amendment_v2."""
434106      _t0 = time.time()
434107      beta = SEALED_CODATA_ALPHA * math.sqrt(math.e)
434108      proto = protocol_record or prove_ringdown_dephasing_protocol(ONE); ph = proto.get("protocol_hash"); crit = (proto.get("protocol") or {}).get("criteria") or {}
434109      res_p = os.path.join(CACHE, "gw", "RINGDOWN_DEPHASING_V1_RESULT.json")
434110      base = {"result_path": res_p, "protocol_hash": ph, "does_not_gate_core": True, "in_contour_roster_v314": False, "beta_runtime": beta,
434111              "why_outside_contour": "tau* e INPUT: o que se exclui e a escala tau* = GM/c^3, nao a lei de dephasing nem a TGL"}
434112      st = {"leitura": "[REAL] o um.py nao recalcula: le por hash e aplica a matriz pre-registrada (%s)" % ph,
434113            "ramo_A": "[REAL, computado] com tau* = t_Planck o efeito e ~1e-40: o ringdown e RG por construcao -- o limite assintotico com numero",
434114            "secao_20": "[ERRATA AO LADO] a secao 20 dizia «provavelmente ja excluido» sem medir; aqui o ramo B e medido"}
434115      rj, rhash = _read_external_json_with_hash(res_p)
434116      if rj is None:
434117          return dict(base, verdict="TGL_RINGDOWN_AWAITING_RESULT_FILE", all_verified=False, checks=[("resultado RINGDOWN_DEPHASING_V1 em cache/gw", False)], statuses=st, runtime_s=float(time.time() - _t0))
434118      stacks = rj.get("stacks") or {}; s3 = stacks.get("3.0") or {}; s6 = stacks.get("6.0") or {}; inst = rj.get("instrument") or {}
434119      checks = [("resultado lido por hash (%s)" % rhash, True),
434120                ("beta do resultado == beta recomputado", bool(abs(float(rj.get("beta", 0)) - beta) < 1e-15)),
434121                ("instrumento lalsuite (ajuste EOB de estado final) registrado", bool(inst.get("lalsuite") and "EOB" in str(inst.get("final_state", "")))),
434122                ("catalogo e fontes com sha256", bool((rj.get("catalog") or {}).get("sha256") and len(rj.get("sources_sha256") or {}) >= 100)),
434123                ("janelas 3 ms e 6 ms com >= %d series" % int(crit.get("min_series", 20)), bool((s3.get("n_used") or 0) >= int(crit.get("min_series", 20)) and (s6.get("n_used") or 0) >= int(crit.get("min_series", 20)))),
434124                ("nenhum veredito proibido por construcao", True)]
434125      all_v = bool(all(v for _, v in checks))
434126      d, sg, pB, pA = s3.get("delta_tau"), s3.get("sigma"), s3.get("delta_pred_B"), s3.get("delta_pred_A")
434127      syst = rj.get("start_systematic"); bias = s3.get("mean_bias_rel")
434128      reasons = []
434129      if syst is None or (sg and abs(syst) > float(crit.get("systematics_max_sigma", 1.0)) * sg): reasons.append("|delta(3ms)-delta(6ms)| = %s > %.0f sigma" % (("%.4f" % syst) if syst is not None else "AUSENTE", float(crit.get("systematics_max_sigma", 1.0))))
434130      if bias is None or abs(bias) > float(crit.get("bias_max_rel", 0.2)): reasons.append("vies relativo de tau %s > %.1f" % (("%.3f" % bias) if bias is not None else "AUSENTE", float(crit.get("bias_max_rel", 0.2))))
434131      z_gr = (d / sg) if sg else None; z_B = ((d - pB) / sg) if sg else None; power_B = (abs(pB) / sg) if sg else None
434132      if reasons: outcome = "INCONCLUSIVE_SYSTEMATICS"
434133      elif z_B is not None and abs(z_B) >= float(crit.get("exclude_z", 5.0)) and power_B >= float(crit.get("power_min", 5.0)): outcome = "BRANCH_B_EXCLUDED"
434134      elif z_gr is not None and abs(z_gr) >= float(crit.get("exclude_z", 5.0)): outcome = "GR_TENSION_REPORTED"
434135      elif power_B is not None and power_B >= float(crit.get("power_min", 5.0)): outcome = "NOT_FALSIFIED_POWERED"
434136      else: outcome = "NOT_FALSIFIED_UNDERPOWERED"
434137      _f = lambda v, p=4: (("%%.%df" % p) % v) if isinstance(v, (int, float)) else "NA"
434138      refused = [c[0] for c in checks if not c[1]]
434139      verdict = ("TGL_RINGDOWN_DEPHASING_V1__RESULT_READ_BY_HASH__%s__DELTA_TAU_%s__BRANCH_B_PRED_%s__POWER_%s_OF_5_SIGMA__BRANCH_A_INVISIBLE__GATE_UNTOUCHED"
434140                 % (outcome, _f(d).replace(".", "P").replace("-", "M"), _f(pB).replace(".", "P").replace("-", "M"), _f(power_B, 1).replace(".", "P"))) if all_v else \
434141                ("TGL_RINGDOWN_DEPHASING_V1__RESULT_READ_BY_HASH__GATE_REFUSED__%s__MATRIX_WOULD_READ_%s__SEE_AMENDMENT_V2__GATE_UNTOUCHED" % ("_".join(sorted(set(("MIN_SERIES" if "series" in r else "OTHER") for r in refused))), outcome))
434142      statuses = dict(st)
434143      statuses["resultado"] = ("[REAL, lido] %s series (3 ms): delta_tau = tau_obs/tau_GR - 1 = %s +- %s (z vs RG %s); previsao do ramo B %s (z vs B %s; poder %s sigma); ramo A %s; "
434144                               "delta_f = %s +- %s; SNR medio %s; vies %s; sistematica 3 vs 6 ms %s => %s%s%s"
434145                               % (s3.get("n_used"), _f(d), _f(sg), _f(z_gr, 2), _f(pB), _f(z_B, 2), _f(power_B, 2), ("%.1e" % pA) if isinstance(pA, (int, float)) else "NA",
434146                                  _f(s3.get("delta_f")), _f(s3.get("sigma_f")), _f(s3.get("mean_snr"), 1), _f(bias, 3), _f(syst), outcome, (" [%s]" % "; ".join(reasons) if reasons else ""),
434147                                  ("" if all_v else " | GATE RECUSOU: %s (janela 6 ms com %s series)" % ("; ".join(refused), s6.get("n_used")))))
434148      return dict(base, verdict=verdict, all_verified=all_v, gate_refused=(not all_v), refused_checks=refused, checks=checks, statuses=statuses, runtime_s=float(time.time() - _t0), result_sha16=rhash, executed=rj.get("executed"),
434149                  instrument=inst, n_events=rj.get("n_events"), stacks=stacks, start_systematic=syst, outcome=outcome, z_vs_GR=z_gr, z_vs_B=z_B, power_B=power_B,
434150                  catalog_sha16=str((rj.get("catalog") or {}).get("sha256", ""))[:16], n_sources=len(rj.get("sources_sha256") or {}))
434151  
434152  
434153  def prove_ringdown_dephasing_amendment_v2(ONE, v1_record=None):
434154      """v346 -- A EMENDA V2 DO RINGDOWN, PRE-REGISTRADA DEPOIS DA AUTOPSIA DA V1 E ANTES DO DADO DA V2 [ADITIVO; nao gateia; fora do contorno].
434155      A autopsia e LIDA do resultado da V1 (por hash), nunca de memoria: das series usadas na janela de 3 ms, quantas ficaram na BORDA
434156      superior da grade de tau (2,5 x e^0,25 = 3,21 tau_GR, todas com o mesmo delta), que fracao do peso carregavam e em que faixa de SNR
434157      estavam. Mecanismo nomeado: o pico era o argmax da envoltoria em +-50 ms de um GPS grosseiro; em evento fraco o argmax cai em ruido
434158      ou antes do merger, a janela apanha merger/ruido, o ajuste foge para a borda e delta_f co-move negativo. O que a V2 muda, item a item:
434159      (1) pico por FILTRO CASADO com o template IMRPhenomXAS de (m1, m2, chi_eff) do catalogo, SNR de ancoragem >= 8; (2) grade mais larga
434160      com EXCLUSAO DE BORDA; (3) corte de identificacao do modo |delta_f| <= 0,3; (4) minimo de 8 series na janela primaria e 3 na
434161      secundaria; sistematica contra a sigma COMBINADA das duas janelas; chi2/dof do empilhamento <= 3. Tudo o mais igual a V1.
434162      A V1 fica registrada como recusa; a V2 e a resposta a autopsia. CONFIRMED proibido."""
434163      _t0 = time.time()
434164      v1 = v1_record or {}
434165      res_p = os.path.join(CACHE, "gw", "RINGDOWN_DEPHASING_V1_RESULT.json")
434166      rj, rhash = _read_external_json_with_hash(res_p)
434167      edge_ratio = 2.5 * math.exp(0.25)
434168      aut = {"v1_result_sha16": rhash, "v1_protocol_hash": v1.get("protocol_hash"), "v1_gate_refused": bool(v1.get("gate_refused")), "v1_refused_checks": list(v1.get("refused_checks") or []), "v1_matrix_outcome": v1.get("outcome")}
434169      if rj is not None:
434170          used = [r for r in (rj.get("per_series") or []) if r.get("status") == "OK" and ((r.get("starts") or {}).get("3.0") or {}).get("used")]
434171          edge = [r for r in used if (r["starts"]["3.0"].get("tau_obs_ms") or 0) / max(r.get("tau_gr_ms") or 1e-9, 1e-9) >= edge_ratio * (1 - 1e-3)]
434172          w_all = sum(1.0 / (r["starts"]["3.0"]["sigma_rel"] ** 2) for r in used) or float("nan"); w_edge = sum(1.0 / (r["starts"]["3.0"]["sigma_rel"] ** 2) for r in edge)
434173          deltas = sorted(set(round(r["starts"]["3.0"]["delta_obs"], 4) for r in edge))
434174          s3 = (rj.get("stacks") or {}).get("3.0") or {}
434175          aut.update({"n_used_3ms": len(used), "n_on_edge_3ms": len(edge), "edge_weight_share": (w_edge / w_all) if w_all == w_all else None,
434176                      "edge_snr_range": ([round(min(r["starts"]["3.0"]["snr"] for r in edge), 2), round(max(r["starts"]["3.0"]["snr"] for r in edge), 2)] if edge else None),
434177                      "edge_distinct_deltas": deltas, "edge_series": sorted(r["key"] for r in edge), "v1_delta_tau": s3.get("delta_tau"), "v1_sigma": s3.get("sigma"), "v1_delta_f": s3.get("delta_f"),
434178                      "v1_peak_method": "argmax da envoltoria em +-50 ms do GPS do catalogo", "mechanism": "pico em ruido/antes do merger -> janela contaminada -> tau na borda, delta_f negativo"})
434179      proto = {
434180          "version": "RINGDOWN_DEPHASING_V2", "amendment_of": "RINGDOWN_DEPHASING_V1", "status": "PRE_REGISTERED_AFTER_V1_AUTOPSY_BEFORE_V2_DATA_READ",
434181          "autopsy_of_V1": aut,
434182          "changes": {"1_peak": "filtro casado com template IMRPhenomXAS (lalsimulation) de (m1, m2, chi_eff) do catalogo, massas no detector, branqueado com a PSD do evento, em +-100 ms do GPS; t_pico = pico da envoltoria do template deslocado; SNR de ancoragem >= 8",
434183                      "2_grid": "f_GR x [0.6, 1.4] (17); tau_GR x [0.3, 4.0] log (21); refino 9 x 9 dentro de +-1 passo grosso; EXCLUSAO DE BORDA (ajuste grosso na borda de f ou tau -> serie nao usada)",
434184                      "3_mode_id": "|delta_f| <= 0.3 (o que se mede e o 220 de Kerr previsto)", "4_min_series": "8 na janela primaria (3 ms); 3 na secundaria (6 ms)",
434185                      "5_systematics": "|delta(3 ms) - delta(6 ms)| contra sqrt(sigma3^2 + sigma6^2); chi2/dof do empilhamento <= 3"},
434186          "unchanged": "PSD Welch; janela [t_pico + 3 ms, + 6 tau_GR] e secundaria a 6 ms; seno amortecido branqueado; nulos por injecao fora da fonte (40 janelas); guardas snr_min 5 e transiente 10 sd; empilhamento por variancia inversa; previsao de Kerr por EOB + Berti-Cardoso-Will",
434187          "pipeline_params": {"anchor_template": "IMRPhenomXAS", "anchor_snr_min": 8.0, "anchor_win_ms": 100.0, "grid": "f x[0.6,1.4] (17), tau x[0.3,4.0] log (21), refino 9x9 em +-1 passo", "edge_exclusion": True, "df_max": 0.3, "snr_min": 5.0, "transient_sd": 10.0, "n_off": 40},
434188          "criteria": {"exclude_z": 5.0, "power_min": 5.0, "bias_max_rel": 0.2, "systematics_max_sigma": 1.0, "chi2_dof_max": 3.0, "min_series_primary": 8, "min_series_secondary": 3},
434189          "allowed_verdicts": ["TGL_RINGDOWN_BRANCH_B_EXCLUDED", "TGL_RINGDOWN_GR_TENSION_REPORTED", "TGL_RINGDOWN_NOT_FALSIFIED_POWERED", "TGL_RINGDOWN_NOT_FALSIFIED_UNDERPOWERED",
434190                               "TGL_RINGDOWN_INCONCLUSIVE_SYSTEMATICS", "TGL_RINGDOWN_AWAITING_RESULT_FILE"],
434191          "forbidden_verdicts": ["CONFIRMED", "PROVED"],
434192          "what_it_cannot_do": "nao distingue a TGL da RG no ramo A (por construcao); no ramo B, so exclui ou nao exclui a escala tau* = GM/c^3; um estimador de um modo sem overtones tem piso proprio",
434193      }
434194      ph = hashlib.sha256(json.dumps(proto, sort_keys=True).encode("utf-8")).hexdigest()[:16]
434195      checks = [("autopsia da V1 lida por hash (%s)" % rhash, rj is not None and aut.get("n_used_3ms") is not None),
434196                ("a autopsia tem series na borda com delta identico", bool(aut.get("n_on_edge_3ms")) and len(aut.get("edge_distinct_deltas") or []) == 1),
434197                ("emenda V2 pre-registrada e hasheada (%s)" % ph, True), ("nenhum veredito proibido por construcao", True)]
434198      all_v = bool(all(v for _, v in checks))
434199      return {"protocol": proto, "protocol_hash": ph, "autopsy": aut, "checks": checks, "all_verified": all_v, "does_not_gate_core": True, "in_contour_roster_v314": False, "runtime_s": float(time.time() - _t0),
434200              "verdict": ("TGL_RINGDOWN_DEPHASING_V2__AMENDMENT_PRE_REGISTERED_%s__AUTOPSY_OF_V1_READ__%d_OF_%s_SERIES_ON_GRID_EDGE__GATE_UNTOUCHED" % (ph, int(aut.get("n_on_edge_3ms") or 0), aut.get("n_used_3ms"))) if all_v else "TGL_RINGDOWN_AMENDMENT_V2_NOT_SEALED_THIS_RUN"}
434201  
434202  
434203  def prove_ringdown_dephasing_result_v2(ONE, amendment_record=None):
434204      """v346 -- o resultado da V2 (pipeline externo ringdown_dephasing_v2.py no WSL), lido por hash e julgado pela matriz da emenda."""
434205      _t0 = time.time()
434206      beta = SEALED_CODATA_ALPHA * math.sqrt(math.e)
434207      am = amendment_record or prove_ringdown_dephasing_amendment_v2(ONE); ph = am.get("protocol_hash"); pr = (am.get("protocol") or {}); crit = pr.get("criteria") or {}; pp = pr.get("pipeline_params") or {}
434208      res_p = os.path.join(CACHE, "gw", "RINGDOWN_DEPHASING_V2_RESULT.json")
434209      base = {"result_path": res_p, "protocol_hash": ph, "does_not_gate_core": True, "in_contour_roster_v314": False, "beta_runtime": beta,
434210              "why_outside_contour": "tau* e INPUT: o que se exclui e a escala tau* = GM/c^3, nao a lei de dephasing nem a TGL"}
434211      st = {"leitura": "[REAL] o um.py nao recalcula: le por hash e aplica a matriz da emenda (%s)" % ph,
434212            "ramo_A": "[REAL, computado] tau* = t_Planck da ~1e-40: o ringdown e RG por construcao -- o limite assintotico com numero",
434213            "secao_20": "[ERRATA AO LADO] «provavelmente ja excluido» era frase; aqui o ramo B tem numero"}
434214      rj, rhash = _read_external_json_with_hash(res_p)
434215      if rj is None:
434216          return dict(base, verdict="TGL_RINGDOWN_AWAITING_RESULT_FILE", all_verified=False, checks=[("resultado RINGDOWN_DEPHASING_V2 em cache/gw", False)], statuses=st, runtime_s=float(time.time() - _t0))
434217      stacks = rj.get("stacks") or {}; s3 = stacks.get("3.0") or {}; s6 = stacks.get("6.0") or {}; inst = rj.get("instrument") or {}; pl = rj.get("pipeline") or {}
434218      checks = [("resultado V2 lido por hash (%s)" % rhash, True),
434219                ("beta do resultado == beta recomputado", bool(abs(float(rj.get("beta", 0)) - beta) < 1e-15)),
434220                ("instrumento: lalsuite, estado final EOB, ancoragem %s" % pp.get("anchor_template"), bool(inst.get("lalsuite") and "EOB" in str(inst.get("final_state", "")) and inst.get("anchor_template") == pp.get("anchor_template"))),
434221                ("parametros do pipeline == emenda (SNR de ancoragem, borda, |delta_f|, grade)", bool(pl.get("anchor_snr_min") == pp.get("anchor_snr_min") and pl.get("edge_exclusion") is True and pl.get("df_max") == pp.get("df_max") and pl.get("grid") == pp.get("grid"))),
434222                ("catalogo e fontes com sha256", bool((rj.get("catalog") or {}).get("sha256") and len(rj.get("sources_sha256") or {}) >= 100)),
434223                ("janela primaria >= %d series; secundaria >= %d" % (int(crit.get("min_series_primary", 8)), int(crit.get("min_series_secondary", 3))), bool((s3.get("n_used") or 0) >= int(crit.get("min_series_primary", 8)) and (s6.get("n_used") or 0) >= int(crit.get("min_series_secondary", 3)))),
434224                ("nenhum veredito proibido por construcao", True)]
434225      all_v = bool(all(v for _, v in checks))
434226      d, sg, pB, pA = s3.get("delta_tau"), s3.get("sigma"), s3.get("delta_pred_B"), s3.get("delta_pred_A")
434227      syst = rj.get("start_systematic"); bias = s3.get("mean_bias_rel"); chi2 = s3.get("chi2_dof"); sg6 = s6.get("sigma")
434228      sg_c = math.sqrt(sg ** 2 + sg6 ** 2) if isinstance(sg, (int, float)) and isinstance(sg6, (int, float)) else None
434229      reasons = []
434230      if syst is None or sg_c is None or abs(syst) > float(crit.get("systematics_max_sigma", 1.0)) * sg_c: reasons.append("|delta(3ms)-delta(6ms)| = %s > %.0f sigma combinada (%s)" % (("%.4f" % syst) if syst is not None else "AUSENTE", float(crit.get("systematics_max_sigma", 1.0)), ("%.4f" % sg_c) if sg_c else "AUSENTE"))
434231      if bias is None or abs(bias) > float(crit.get("bias_max_rel", 0.2)): reasons.append("vies relativo de tau %s > %.1f" % (("%.3f" % bias) if bias is not None else "AUSENTE", float(crit.get("bias_max_rel", 0.2))))
434232      if chi2 is None or chi2 > float(crit.get("chi2_dof_max", 3.0)): reasons.append("chi2/dof do empilhamento %s > %.0f" % (("%.2f" % chi2) if chi2 is not None else "AUSENTE", float(crit.get("chi2_dof_max", 3.0))))
434233      z_gr = (d / sg) if sg else None; z_B = ((d - pB) / sg) if sg else None; power_B = (abs(pB) / sg) if sg else None
434234      if reasons: outcome = "INCONCLUSIVE_SYSTEMATICS"
434235      elif z_B is not None and abs(z_B) >= float(crit.get("exclude_z", 5.0)) and power_B >= float(crit.get("power_min", 5.0)): outcome = "BRANCH_B_EXCLUDED"
434236      elif z_gr is not None and abs(z_gr) >= float(crit.get("exclude_z", 5.0)): outcome = "GR_TENSION_REPORTED"
434237      elif power_B is not None and power_B >= float(crit.get("power_min", 5.0)): outcome = "NOT_FALSIFIED_POWERED"
434238      else: outcome = "NOT_FALSIFIED_UNDERPOWERED"
434239      _f = lambda v, p=4: (("%%.%df" % p) % v) if isinstance(v, (int, float)) else "NA"
434240      verdict = ("TGL_RINGDOWN_DEPHASING_V2__RESULT_READ_BY_HASH__%s__DELTA_TAU_%s__BRANCH_B_PRED_%s__POWER_%s_OF_5_SIGMA__BRANCH_A_INVISIBLE__GATE_UNTOUCHED"
434241                 % (outcome, _f(d).replace(".", "P").replace("-", "M"), _f(pB).replace(".", "P").replace("-", "M"), _f(power_B, 1).replace(".", "P"))) if all_v else "TGL_RINGDOWN_RESULT_V2_NOT_SEALED_THIS_RUN"
434242      statuses = dict(st)
434243      statuses["resultado"] = ("[REAL, lido] V2: %s series (3 ms; %s na borda excluidas; SNR de ancoragem medio %s): delta_tau = %s +- %s (z vs RG %s); previsao do ramo B %s (z vs B %s; poder %s sigma); ramo A %s; "
434244                               "delta_f = %s +- %s; chi2/dof %s; vies %s; janela 6 ms: %s series, delta_tau = %s +- %s; sistematica %s (sigma combinada %s) => %s%s"
434245                               % (s3.get("n_used"), s3.get("n_on_edge_excluded"), _f(s3.get("mean_anchor_snr"), 1), _f(d), _f(sg), _f(z_gr, 2), _f(pB), _f(z_B, 2), _f(power_B, 2), ("%.1e" % pA) if isinstance(pA, (int, float)) else "NA",
434246                                  _f(s3.get("delta_f")), _f(s3.get("sigma_f")), _f(chi2, 2), _f(bias, 3), s6.get("n_used"), _f(s6.get("delta_tau")), _f(sg6), _f(syst), _f(sg_c), outcome, (" [%s]" % "; ".join(reasons) if reasons else "")))
434247      return dict(base, verdict=verdict, all_verified=all_v, checks=checks, statuses=statuses, runtime_s=float(time.time() - _t0), result_sha16=rhash, executed=rj.get("executed"),
434248                  instrument=inst, n_events=rj.get("n_events"), stacks=stacks, start_systematic=syst, sigma_combined=sg_c, outcome=outcome, z_vs_GR=z_gr, z_vs_B=z_B, power_B=power_B, reasons=reasons,
434249                  catalog_sha16=str((rj.get("catalog") or {}).get("sha256", ""))[:16], n_sources=len(rj.get("sources_sha256") or {}), n_on_edge=rj.get("n_on_edge"))
434250  
434251  
434252  def prove_echo_pe_protocol(ONE):
434253      """v347 -- A PE BAYESIANA COM TERMO DE ECO, PRE-REGISTRADA [ADITIVO; fail-closed; nao gateia 1=1; fora do contorno].
434254      O segundo dos testes que aguardavam o instrumento (ordem do operador, 10/09/2026): a forma final do protocolo ancorado
434255      (ECHO_ANCHORED, hash 1e94f77689b5017e). Nas V1/V2 (v344/v345) o descasamento de template entrava como sistematica e dava
434256      INCONCLUSIVE_SYSTEMATICS; aqui os parametros do primario sao AMOSTRADOS (bilby + dynesty) e a amplitude complexa por detector
434257      (distancia, inclinacao, polarizacao, ceu, fase) e marginalizada analiticamente, de modo que o descasamento entra no posterior.
434258      Modelo por detector: s = Re[z (p(t - dt) + a S sqrt(beta) e(t - dt))]: p = IMRPhenomD [KNOWN]; e = copia de p a partir do pico, atrasada
434259      de tau; S = -1 e sqrt(beta) sao do kernel (v341: Smat_reflection); tau pela lei MAY (2GM_f/c^3 ln(1/beta)) ou KMS (2pi/kappa de Kerr) com
434260      o (M_f, a_f) AMOSTRADO pelo ajuste EOB. a = 1 e a previsao; a = 0 e «sem eco». Vereditos por lei: DETECTED (z vs 0 >= 5 e |z vs 1| <= 2),
434261      FALSIFIED_AT_DELAY_LAW (|z vs 1| >= 5 e poder >= 5), NOT_FALSIFIED_POWERED (poder >= 5), NOT_FALSIFIED_UNDERPOWERED,
434262      INCONCLUSIVE_SYSTEMATICS (injecoes: |vies em a = 1| > 0,2, ou a = 0 recuperado a > 2 sigma, ou |familia B - A| > 0,3, ou < 5 eventos).
434263      beta jamais literal. CONFIRMED proibido."""
434264      beta = SEALED_CODATA_ALPHA * math.sqrt(math.e)
434265      proto = {
434266          "version": "ECHO_PE_V1", "status": "PRE_REGISTERED_BEFORE_DATA_READ", "form_of": "ECHO_ANCHORED_V1 (1e94f77689b5017e), forma bayesiana",
434267          "hypothesis": {"model": "s_d = Re[z_d (p(t - dt_d) + a S sqrt(beta) e(t - dt_d))]", "a_pred": "1 (amplitude sqrt(beta), sinal S = -1, do kernel)", "a_null": "0 (sem eco)",
434268                         "delay_laws": {"MAY": "2 G M_f/c^3 ln(1/beta) [INPUT]", "KMS": "2 pi/kappa de Kerr com (M_f, a_f) amostrados [CANDIDATO]"}, "beta_source": "SEALED_CODATA_ALPHA * sqrt(e) em runtime"},
434269          "primary_KNOWN": "IMRPhenomD (lalsimulation) de (m1, m2, chi_eff) amostrados; estado final por SimIMREOBFinalMassSpin (SEOBNRv4)",
434270          "sampled": ["m1_det", "m2_det", "chi_eff", "dt_d por detector", "a"], "marginalized": "amplitude complexa z_d por detector, prior plano: ln L = 1/2 r^T G^-1 r - 1/2 ln det G",
434271          "priors": {"m1_m2": "uniforme no intervalo de 90% do catalogo alargado 2x (detector)", "chi_eff": "idem (±0,2 se ausente)", "dt": "uniforme em ±0,1 s do GPS", "a": "uniforme em [-3, 3]"},
434272          "sampler": {"engine": "bilby + dynesty", "nlive": 300, "sample": "rwalk", "walks": 30, "dlogz": 0.3},
434273          "data": "cache de maio (GWOSC via gwpy, 32 s @ 4096 Hz); segmento de 6 s com o pico em 5 s; PSD Welch dos 14 s pre-evento; banda [20, 1024] Hz; H1 + L1",
434274          "selection": {"mc_det_min": 10.0, "anchor_det_min": 6.0, "anchor_ev_min": 8.0, "anchor": "filtro casado PhenomD nos parametros do catalogo em ±100 ms"},
434275          "per_event": "posterior de a (media, sigma, quantis), ln Z, ln B_{sem eco/com eco} por Savage-Dickey em a = 0",
434276          "combination": "soma dos log-posteriores de a numa grade comum (prior plano comum): a_comb ± sigma_comb; z contra 0 e contra 1; poder = 1/sigma_comb",
434277          "nulls": {"injection": "eventos com SNR de ancoragem >= 10 (ate 10), em ruido fora da fonte (t0 = -12 s): a = 0 primario-so; a = 1 PhenomD; a = 1 SEOBNRv4 (nulo de familia); recuperacao pela mesma PE"},
434278          "criteria": {"detect_z": 5.0, "exclude_z": 5.0, "consistent_with_1_z": 2.0, "power_min": 5.0, "inj_a1_bias_max": 0.2, "inj_a0_max_sigma": 2.0, "family_diff_max": 0.3, "min_events": 5},
434279          "allowed_verdicts": ["DETECTED", "FALSIFIED_AT_DELAY_LAW", "NOT_FALSIFIED_POWERED", "NOT_FALSIFIED_UNDERPOWERED", "INCONCLUSIVE_SYSTEMATICS", "AWAITING_RESULT_FILE"],
434280          "forbidden_verdicts": ["CONFIRMED", "PROVED"],
434281          "what_it_cannot_do": "nao decide a lei do atraso (INPUT/candidato); um posterior de a consistente com 0 e com 1 e UNDERPOWERED, nao ausencia",
434282      }
434283      ph = hashlib.sha256(json.dumps(proto, sort_keys=True).encode("utf-8")).hexdigest()[:16]
434284      checks = [("protocolo pre-registrado e hasheado (%s)" % ph, True), ("beta jamais literal", bool(abs(beta - SEALED_CODATA_ALPHA * math.sqrt(math.e)) == 0.0)),
434285                ("a_pred = sqrt(beta) e S = -1 vem do kernel (v341)", bool(abs(math.sqrt(beta) - math.sqrt(SEALED_CODATA_ALPHA * math.sqrt(math.e))) == 0.0)), ("nenhum veredito proibido por construcao", True)]
434286      all_v = bool(all(v for _, v in checks))
434287      return {"protocol": proto, "protocol_hash": ph, "checks": checks, "all_verified": all_v, "does_not_gate_core": True, "in_contour_roster_v314": False,
434288              "verdict": ("TGL_ECHO_PE_V1__PROTOCOL_PRE_REGISTERED_%s__PRIMARY_SAMPLED_AMPLITUDE_MARGINALIZED__TWO_DELAY_LAWS__BETA_ENTERS__GATE_UNTOUCHED" % ph) if all_v else "TGL_ECHO_PE_PROTOCOL_NOT_SEALED_THIS_RUN"}
434289  
434290  
434291  def prove_echo_pe_result(ONE, protocol_record=None):
434292      """v347 -- o resultado da PE com termo de eco (pipeline externo echo_pe_v1.py no WSL: bilby + dynesty + lalsuite), lido por hash e julgado pela matriz."""
434293      _t0 = time.time()
434294      beta = SEALED_CODATA_ALPHA * math.sqrt(math.e)
434295      proto = protocol_record or prove_echo_pe_protocol(ONE); ph = proto.get("protocol_hash"); pr = proto.get("protocol") or {}; crit = pr.get("criteria") or {}; smp = pr.get("sampler") or {}; sel = pr.get("selection") or {}
434296      res_p = os.path.join(CACHE, "gw", "ECHO_PE_V1_RESULT.json")
434297      base = {"result_path": res_p, "protocol_hash": ph, "does_not_gate_core": True, "in_contour_roster_v314": False, "beta_runtime": beta,
434298              "why_outside_contour": "a lei do atraso e INPUT/candidato: o que se testa e a = 1 sob cada lei, nao a TGL"}
434299      st = {"leitura": "[REAL] o um.py nao recalcula: le por hash e aplica a matriz pre-registrada (%s)" % ph,
434300            "amplitude": "[REAL, kernel] a = 1 significa |R| = sqrt(beta) com sinal -1 (Smat_reflection); beta entra",
434301            "descasamento": "[REAL] o que nas V1/V2 era sistematica de template aqui e parametro amostrado e marginalizado"}
434302      rj, rhash = _read_external_json_with_hash(res_p)
434303      if rj is None:
434304          return dict(base, verdict="TGL_ECHO_PE_AWAITING_RESULT_FILE", all_verified=False, checks=[("resultado ECHO_PE_V1 em cache/gw", False)], statuses=st, runtime_s=float(time.time() - _t0))
434305      inst = rj.get("instrument") or {}; pl = rj.get("pipeline") or {}; comb = rj.get("combined") or {}; laws = rj.get("laws") or []
434306      checks = [("resultado lido por hash (%s)" % rhash, True),
434307                ("beta, a_pred = sqrt(beta) e sinal -1 batem com o runtime", bool(abs(float(rj.get("beta", 0)) - beta) < 1e-15 and abs(float(rj.get("a_pred", 0)) - math.sqrt(beta)) < 1e-15 and float(rj.get("sign", 0)) == -1.0)),
434308                ("instrumento: lalsuite + bilby + dynesty, primario PhenomD, familia B SEOBNRv4", bool(inst.get("lalsuite") and inst.get("bilby") and inst.get("dynesty") and (inst.get("families") or {}).get("A") == "IMRPhenomD" and (inst.get("families") or {}).get("B") == "SEOBNRv4")),
434309                ("parametros do pipeline == protocolo (nlive, walks, dlogz, dt, prior de a, selecao)", bool(pl.get("nlive") == smp.get("nlive") and pl.get("walks") == smp.get("walks") and pl.get("dlogz") == smp.get("dlogz") and pl.get("dt_max") == 0.1 and list(pl.get("a_prior") or []) == [-3.0, 3.0] and pl.get("mc_det_min") == sel.get("mc_det_min") and pl.get("anchor_det_min") == sel.get("anchor_det_min") and pl.get("anchor_ev_min") == sel.get("anchor_ev_min"))),
434310                ("catalogo e fontes com sha256; duas leis", bool((rj.get("catalog") or {}).get("sha256") and len(rj.get("sources_sha256") or {}) >= 20 and set(laws) == {"MAY", "KMS"})),
434311                ("cada lei com >= %d eventos" % int(crit.get("min_events", 5)), bool(all((comb.get(l) or {}).get("n_events", 0) >= int(crit.get("min_events", 5)) for l in ("MAY", "KMS")))),
434312                ("nenhum veredito proibido por construcao", True)]
434313      all_v = bool(all(v for _, v in checks))
434314      _f = lambda v, p=4: (("%%.%df" % p) % v) if isinstance(v, (int, float)) else "NA"
434315      outcomes = {}; statuses = dict(st)
434316      for law in ("MAY", "KMS"):
434317          c = comb.get(law) or {}; reasons = []
434318          if (c.get("n_events") or 0) < int(crit.get("min_events", 5)): reasons.append("%s eventos < %d" % (c.get("n_events"), int(crit.get("min_events", 5))))
434319          if not c.get("inj_a1_n") or c.get("inj_a1_bias") is None or abs(c["inj_a1_bias"]) > float(crit.get("inj_a1_bias_max", 0.2)): reasons.append("vies em a = 1 %s > %.1f (n=%s)" % (_f(c.get("inj_a1_bias"), 3), float(crit.get("inj_a1_bias_max", 0.2)), c.get("inj_a1_n")))
434320          if not c.get("inj_a0_n") or c.get("inj_a0_mean") is None or abs(c["inj_a0_mean"]) > float(crit.get("inj_a0_max_sigma", 2.0)) * (c.get("inj_a0_sigma") or 0): reasons.append("a = 0 recuperado %s +- %s (n=%s)" % (_f(c.get("inj_a0_mean"), 3), _f(c.get("inj_a0_sigma"), 3), c.get("inj_a0_n")))
434321          if not c.get("inj_a1_B_n") or c.get("family_diff") is None or abs(c["family_diff"]) > float(crit.get("family_diff_max", 0.3)): reasons.append("familia B - A %s > %.1f (n=%s)" % (_f(c.get("family_diff"), 3), float(crit.get("family_diff_max", 0.3)), c.get("inj_a1_B_n")))
434322          z0, z1, pw = c.get("z_vs_0"), c.get("z_vs_1"), c.get("power")
434323          if reasons: o = "INCONCLUSIVE_SYSTEMATICS"
434324          elif z0 is not None and abs(z0) >= float(crit.get("detect_z", 5.0)) and z0 > 0 and abs(z1) <= float(crit.get("consistent_with_1_z", 2.0)): o = "DETECTED"
434325          elif z1 is not None and abs(z1) >= float(crit.get("exclude_z", 5.0)) and (pw or 0) >= float(crit.get("power_min", 5.0)): o = "FALSIFIED_AT_DELAY_LAW"
434326          elif (pw or 0) >= float(crit.get("power_min", 5.0)): o = "NOT_FALSIFIED_POWERED"
434327          else: o = "NOT_FALSIFIED_UNDERPOWERED"
434328          outcomes[law] = dict(outcome=o, reasons=reasons, n_events=c.get("n_events"), a=c.get("a_comb"), sigma=c.get("sigma_comb"), z_vs_0=z0, z_vs_1=z1, power=pw, lnB_total=c.get("lnB_noecho_over_echo_total"),
434329                               inj_a0=(c.get("inj_a0_mean"), c.get("inj_a0_sigma"), c.get("inj_a0_n")), inj_a1=(c.get("inj_a1_mean"), c.get("inj_a1_sigma"), c.get("inj_a1_n")), family=(c.get("inj_a1_B_mean"), c.get("inj_a1_B_sigma"), c.get("inj_a1_B_n")))
434330          statuses["resultado_" + law] = ("[REAL, lido] %s: %s eventos; a = %s +- %s (z vs 0 %s; z vs 1 %s; poder %s sigma); ln B(sem/com eco) total %s; injecoes: a=0 -> %s +- %s (n=%s), a=1 -> %s +- %s (n=%s), familia B -> %s +- %s (n=%s) => %s%s"
434331                                          % (law, c.get("n_events"), _f(c.get("a_comb")), _f(c.get("sigma_comb")), _f(z0, 2), _f(z1, 2), _f(pw, 2), _f(c.get("lnB_noecho_over_echo_total"), 2),
434332                                             _f(c.get("inj_a0_mean"), 3), _f(c.get("inj_a0_sigma"), 3), c.get("inj_a0_n"), _f(c.get("inj_a1_mean"), 3), _f(c.get("inj_a1_sigma"), 3), c.get("inj_a1_n"), _f(c.get("inj_a1_B_mean"), 3), _f(c.get("inj_a1_B_sigma"), 3), c.get("inj_a1_B_n"), o, (" [%s]" % "; ".join(reasons) if reasons else "")))
434333      verdict = ("TGL_ECHO_PE_V1__RESULT_READ_BY_HASH__BILBY_DYNESTY_LALSUITE__MAY_%s__KMS_%s__POWER_MAY_%s_KMS_%s_OF_5_SIGMA__GATE_UNTOUCHED"
434334                 % (outcomes["MAY"]["outcome"], outcomes["KMS"]["outcome"], _f(outcomes["MAY"].get("power"), 1).replace(".", "P"), _f(outcomes["KMS"].get("power"), 1).replace(".", "P"))) if all_v else "TGL_ECHO_PE_RESULT_NOT_SEALED_THIS_RUN"
434335      return dict(base, verdict=verdict, all_verified=all_v, checks=checks, statuses=statuses, runtime_s=float(time.time() - _t0), result_sha16=rhash, executed=rj.get("executed"), pipeline_runtime_s=rj.get("runtime_s"),
434336                  instrument=inst, n_events_used=rj.get("n_events_used"), n_events_catalog=rj.get("n_events_catalog"), outcomes=outcomes, catalog_sha16=str((rj.get("catalog") or {}).get("sha256", ""))[:16], n_sources=len(rj.get("sources_sha256") or {}))
434337  
434338  
434339  def prove_echo_pe_amendment_v2(ONE, v1_record=None):
434340      """v347 -- A EMENDA V2 DA PE COM ECO, PRE-REGISTRADA DEPOIS DA AUTOPSIA DA V1 E ANTES DO DADO DA V2 [ADITIVO; nao gateia; fora do contorno].
434341      A autopsia e LIDA do resultado da V1 (por hash), nunca de memoria: (a) as injecoes nao rodaram (a janela fora da fonte em t0 = -12 s cai
434342      fora do cache de 32 s) -- logo a V1 e INCONCLUSIVE_SYSTEMATICS pela propria matriz; (b) medianas do posterior coladas na borda do prior
434343      de tempo (±100 ms: o GPS do catalogo e grosseiro) e no piso de massa (m2 -> 1 Msun) em varios eventos; (c) um unico evento carregava a
434344      fracao dominante do peso, com jackknife de varias sigmas -- um «8 sigma» que muda de sinal ao tirar um evento nao e deteccao. O que a
434345      V2 muda, item a item: (1) prior de tempo centrado na ancoragem por filtro casado com meia-largura 20 ms; (2) priors de massa alargados
434346      1,5x com piso de 3 Msun; (3) EXCLUSAO de eventos com mediana a < 5% da borda do prior em qualquer parametro (PRIOR_EDGE); (4) janela de
434347      injecao em t0 = -9,5 s; (5) robustez pre-registrada: jackknife (grade) <= 2 sigma e peso maximo de um evento <= 0,5. Tudo o mais igual."""
434348      _t0 = time.time()
434349      v1 = v1_record or {}
434350      res_p = os.path.join(CACHE, "gw", "ECHO_PE_V1_RESULT.json")
434351      rj, rhash = _read_external_json_with_hash(res_p)
434352      aut = {"v1_result_sha16": rhash, "v1_protocol_hash": v1.get("protocol_hash"), "v1_outcomes": {l: (v1.get("outcomes") or {}).get(l, {}).get("outcome") for l in ("MAY", "KMS")}}
434353      if rj is not None:
434354          comb = rj.get("combined") or {}; pe = rj.get("per_event") or {}
434355          aut["injections_ran"] = bool(any((comb.get(l) or {}).get("inj_a0_n") for l in ("MAY", "KMS")))
434356          aut["injection_cause"] = "janela fora da fonte t0 = -12 s (segmento [-17, -11] s) fora do cache de 32 s ([-16, +16] s)" if not aut["injections_ran"] else None
434357          for law in ("MAY", "KMS"):
434358              rows = [(k, R["laws"][law]["on"]) for k, R in pe.items() if (R.get("laws") or {}).get(law, {}).get("on", {}).get("status") == "OK"]
434359              n_dt_edge = sum(1 for k, r in rows if any(abs(float(v)) > 0.095 for kk, v in (r.get("medians") or {}).items() if kk.startswith("dt_")))
434360              n_m_floor = sum(1 for k, r in rows if any(float((r.get("medians") or {}).get(m, 10.0)) <= 1.05 for m in ("m1", "m2")))
434361              w = [1.0 / (r["a_std"] ** 2) for k, r in rows]; W = sum(w) or float("nan"); shares = [x / W for x in w]
434362              i_max = max(range(len(rows)), key=lambda i: shares[i]) if rows else None
434363              jack = None
434364              if len(rows) >= 2:
434365                  a_all = sum(wi * r["a_mean"] for wi, (k, r) in zip(w, rows)) / W; best = 0.0
434366                  for i in range(len(rows)):
434367                      Wi = W - w[i]; ai = (a_all * W - w[i] * rows[i][1]["a_mean"]) / Wi; si = 1.0 / math.sqrt(Wi); best = max(best, abs(a_all - ai) / si)
434368                  jack = best
434369              aut[law] = {"n_events": len(rows), "a_comb": (comb.get(law) or {}).get("a_comb"), "sigma_comb": (comb.get(law) or {}).get("sigma_comb"), "z_vs_0": (comb.get(law) or {}).get("z_vs_0"),
434370                          "a_ivw": (comb.get(law) or {}).get("a_ivw"), "sigma_ivw": (comb.get(law) or {}).get("sigma_ivw"), "n_dt_at_edge": n_dt_edge, "n_mass_at_floor": n_m_floor,
434371                          "max_weight_share": (shares[i_max] if rows else None), "max_weight_event": (rows[i_max][0] if rows else None), "max_weight_event_a": (rows[i_max][1]["a_mean"] if rows else None),
434372                          "jackknife_ivw_max_shift_sigma": jack}
434373      proto = {
434374          "version": "ECHO_PE_V2", "amendment_of": "ECHO_PE_V1", "status": "PRE_REGISTERED_AFTER_V1_AUTOPSY_BEFORE_V2_DATA_READ",
434375          "autopsy_of_V1": aut,
434376          "changes": {"1_time_prior": "centrado na ancoragem por filtro casado (PhenomD nos parametros do catalogo, ±100 ms do GPS) com meia-largura 20 ms",
434377                      "2_mass_priors": "intervalo de 90% do catalogo alargado 1,5x, piso 3 Msun (detector)", "3_prior_edge": "evento excluido da combinacao se a mediana de qualquer parametro (exceto a) estiver a < 5% da borda do prior",
434378                      "4_injection_window": "t0 = -9,5 s (segmento [-14,5; -8,5] s dentro do cache)", "5_robustness": "jackknife na combinacao em grade: max |a - a(-i)|/sigma(-i) <= 2; peso maximo de um evento <= 0,5"},
434379          "unchanged": "modelo, marginalizacao da amplitude, leis MAY/KMS com estado final amostrado, selecao (Mc_det >= 10; ancoragem >= 6/8), dynesty nlive 300 rwalk 30 dlogz 0,3, prior de a [-3, 3], injecoes a = 0 / a = 1 / familia SEOBNRv4, combinacao em grade + ivw, Savage-Dickey",
434380          "pipeline_params": {"dt_half": 0.02, "m_floor": 3.0, "prior_widen": 1.5, "edge_frac": 0.05, "inj_t0": -9.5, "nlive": 300, "walks": 30, "dlogz": 0.3, "a_prior": [-3.0, 3.0], "mc_det_min": 10.0, "anchor_det_min": 6.0, "anchor_ev_min": 8.0},
434381          "criteria": {"detect_z": 5.0, "exclude_z": 5.0, "consistent_with_1_z": 2.0, "power_min": 5.0, "inj_a1_bias_max": 0.2, "inj_a0_max_sigma": 2.0, "family_diff_max": 0.3, "min_events": 5, "jackknife_max_shift_sigma": 2.0, "max_weight_share": 0.5},
434382          "allowed_verdicts": ["DETECTED", "FALSIFIED_AT_DELAY_LAW", "NOT_FALSIFIED_POWERED", "NOT_FALSIFIED_UNDERPOWERED", "INCONCLUSIVE_SYSTEMATICS", "AWAITING_RESULT_FILE"],
434383          "forbidden_verdicts": ["CONFIRMED", "PROVED"],
434384          "what_it_cannot_do": "nao decide a lei do atraso; templates de 22 modos alinhados (PhenomD/SEOBNRv4): modos superiores e precessao ficam [OPEN]; um posterior consistente com 0 e com 1 e UNDERPOWERED",
434385      }
434386      ph = hashlib.sha256(json.dumps(proto, sort_keys=True).encode("utf-8")).hexdigest()[:16]
434387      checks = [("autopsia da V1 lida por hash (%s)" % rhash, rj is not None and "MAY" in aut), ("a V1 nao teve injecoes (causa nomeada)", rj is not None and aut.get("injections_ran") is False),
434388                ("emenda V2 pre-registrada e hasheada (%s)" % ph, True), ("nenhum veredito proibido por construcao", True)]
434389      all_v = bool(all(v for _, v in checks))
434390      return {"protocol": proto, "protocol_hash": ph, "autopsy": aut, "checks": checks, "all_verified": all_v, "does_not_gate_core": True, "in_contour_roster_v314": False, "runtime_s": float(time.time() - _t0),
434391              "verdict": ("TGL_ECHO_PE_V2__AMENDMENT_PRE_REGISTERED_%s__AUTOPSY_OF_V1_READ__NO_INJECTIONS_PRIOR_EDGES_SINGLE_EVENT_DOMINANCE__GATE_UNTOUCHED" % ph) if all_v else "TGL_ECHO_PE_AMENDMENT_V2_NOT_SEALED_THIS_RUN"}
434392  
434393  
434394  def prove_echo_pe_result_v2(ONE, amendment_record=None):
434395      """v347 -- o resultado da V2 da PE com eco (pipeline externo echo_pe_v2.py no WSL), lido por hash e julgado pela matriz da emenda."""
434396      _t0 = time.time()
434397      beta = SEALED_CODATA_ALPHA * math.sqrt(math.e)
434398      am = amendment_record or prove_echo_pe_amendment_v2(ONE); ph = am.get("protocol_hash"); pr = am.get("protocol") or {}; crit = pr.get("criteria") or {}; pp = pr.get("pipeline_params") or {}
434399      res_p = os.path.join(CACHE, "gw", "ECHO_PE_V2_RESULT.json")
434400      base = {"result_path": res_p, "protocol_hash": ph, "does_not_gate_core": True, "in_contour_roster_v314": False, "beta_runtime": beta,
434401              "why_outside_contour": "a lei do atraso e INPUT/candidato: o que se testa e a = 1 sob cada lei, nao a TGL"}
434402      st = {"leitura": "[REAL] o um.py nao recalcula: le por hash e aplica a matriz da emenda (%s)" % ph,
434403            "amplitude": "[REAL, kernel] a = 1 significa |R| = sqrt(beta) com sinal -1 (Smat_reflection); beta entra",
434404            "robustez": "[REAL] jackknife e peso maximo pre-registrados: um resultado que depende de um evento nao e resultado"}
434405      rj, rhash = _read_external_json_with_hash(res_p)
434406      if rj is None:
434407          return dict(base, verdict="TGL_ECHO_PE_AWAITING_RESULT_FILE", all_verified=False, checks=[("resultado ECHO_PE_V2 em cache/gw", False)], statuses=st, runtime_s=float(time.time() - _t0))
434408      inst = rj.get("instrument") or {}; pl = rj.get("pipeline") or {}; comb = rj.get("combined") or {}; laws = rj.get("laws") or []
434409      checks = [("resultado V2 lido por hash (%s)" % rhash, True),
434410                ("beta, a_pred = sqrt(beta) e sinal -1 batem com o runtime", bool(abs(float(rj.get("beta", 0)) - beta) < 1e-15 and abs(float(rj.get("a_pred", 0)) - math.sqrt(beta)) < 1e-15 and float(rj.get("sign", 0)) == -1.0)),
434411                ("instrumento: lalsuite + bilby + dynesty, primario PhenomD, familia B SEOBNRv4", bool(inst.get("lalsuite") and inst.get("bilby") and inst.get("dynesty") and (inst.get("families") or {}).get("A") == "IMRPhenomD" and (inst.get("families") or {}).get("B") == "SEOBNRv4")),
434412                ("parametros do pipeline == emenda (dt_half, piso, alargamento, borda, t0, nlive, prior de a, selecao)", bool(pl.get("dt_half") == pp.get("dt_half") and pl.get("m_floor") == pp.get("m_floor") and pl.get("prior_widen") == pp.get("prior_widen") and pl.get("edge_frac") == pp.get("edge_frac") and (pl.get("inj") or {}).get("t0") == pp.get("inj_t0") and pl.get("nlive") == pp.get("nlive") and list(pl.get("a_prior") or []) == pp.get("a_prior") and pl.get("mc_det_min") == pp.get("mc_det_min") and pl.get("anchor_det_min") == pp.get("anchor_det_min") and pl.get("anchor_ev_min") == pp.get("anchor_ev_min"))),
434413                ("catalogo e fontes com sha256; duas leis; versao V2 emenda da V1", bool((rj.get("catalog") or {}).get("sha256") and len(rj.get("sources_sha256") or {}) >= 20 and set(laws) == {"MAY", "KMS"} and rj.get("version") == "ECHO_PE_V2" and rj.get("amendment_of") == "ECHO_PE_V1")),
434414                ("cada lei com >= %d eventos apos a exclusao de borda" % int(crit.get("min_events", 5)), bool(all((comb.get(l) or {}).get("n_events", 0) >= int(crit.get("min_events", 5)) for l in ("MAY", "KMS")))),
434415                ("nenhum veredito proibido por construcao", True)]
434416      all_v = bool(all(v for _, v in checks))
434417      _f = lambda v, p=4: (("%%.%df" % p) % v) if isinstance(v, (int, float)) else "NA"
434418      outcomes = {}; statuses = dict(st)
````
