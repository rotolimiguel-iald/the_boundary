<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v421 -->
# `um.py` — edição de leitura, parte 521 de 542 · reading edition, part 521 of 542

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 84.107.091 bytes, sha256 `04474f40a56010b61a8b5bf628b93c9e6d2538a9aa89304d63357fa587413451` (selo v421)
- esta parte · this part: linhas 473.582 a 474.378 do um.py; bytes [82494978, 82569339) da fonte (o original exato desta faixa: `curl -L -r 82494978-82569338 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: `prove_clock_test_protocol_v369` (l. 473.609), `_v369_band_psd` (l. 473.692), `_v369_p2_ligo` (l. 473.707), `_v369_z_one_sided` (l. 473.782), `prove_clock_test_result_v369` (l. 473.794), `_v369_clock_result_body` (l. 473.807), `_V369_NOMES` (l. 474.014), `_v369_nome` (l. 474.025), `_v369_tipo` (l. 474.036), `_v369_ao_lado` (l. 474.041), `_v415_guardar` (l. 474.090), `_v415_num` (l. 474.098) e mais 9
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0520.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0522.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0521.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
473582           "E_keV": 93.312, "tau_s": 13.085e-6, "width_um_s": 0.36, "width_unc_um_s": 0.04, "error_bar_verified": False,
473583           "note": ("NAO e' relogio e NAO e' a linha mais estreita: e' a medida DIRETA de largura com o MAIOR ALCANCE para uma lei em omega^2 (93 keV). "
473584                    "Largura BRUTA fonte (Ga)ZnO x absorvedor ZnO (sem subtrair espessura: conservador); excesso = 4 Gamma_phi (os dois lados defasam); "
473585                    "o +-0,04 lido como 1 sigma [NAO VERIFICADO]: cota NOMINAL"),
473586           "source": ("W. Potzel, A. Forster, G. M. Kalvius, J. Phys. Colloq. 37, C6-691 (1976), doi 10.1051/jphyscol:19766143; E e T1/2 do ENSDF "
473587                      "(IAEA LiveChart API: E = 93,312(5) keV, T1/2 = 9,07(4) us)"),
473588           "date": "1976-12", "verification": "SO' O RESUMO (HAL jpa-00216660 e CORE/EDP); texto integral NAO aberto (anti-bot); ENSDF baixado pela API da IAEA"},
473589      ],
473590      "gwosc_echo_npz_sha256": "d03536e834ae778dee66a143f859b4f0f416be84b373a894c03ecef67c008b16",
473591      "gwosc_echo_source": ("cache/gw/GWOSC_ECHO_WINDOWS_V1.npz (extrator v341, janelas [-16,+4] s em torno da fusao; strain calibrado do GWOSC a 4 kHz); "
473592                            "o pino sha256 acima foi lido por script em 19/09/2026 e e' conferido contra o ARQUIVO, nao so' contra o manifesto vizinho"),
473593      "ligo_published_reference": ("curvas LIGO-T2000012-v2 (O3 medido: L1 minimo 4,16e-24 /sqrt(Hz) em 209 Hz; H1 4,53e-24 em 165 Hz), baixadas do DCC "
473594                                   "publico em 19/09/2026; Buikema et al., PRD 102, 062003 (2020), abstract"),
473595      "lpi": [
473596          {"id": "galileo_delva2018", "quantity": "alpha_rs (violacao do redshift gravitacional)", "value": 0.19e-5, "sigma": 2.48e-5,
473597           "source": "P. Delva et al., 'Gravitational Redshift Test Using Eccentric Galileo Satellites', Phys. Rev. Lett. 121, 231101 (2018); arXiv:1812.03711",
473598           "date": "2018-12", "verification": "abstract do arXiv lido: '(+0.19 +- 2.48)x10^-5 at 1 sigma'"},
473599          {"id": "lpi_filzinger2023", "quantity": "(c^2/alpha) d alpha/d Phi (LPI dependente de especie, 171Yb+ E3/E2)", "value": -2.4e-9, "sigma": 3.0e-9,
473600           "source": "M. Filzinger et al., Phys. Rev. Lett. 130, 253001 (2023); arXiv:2301.03433",
473601           "date": "2023-06", "verification": "abstract e PDF do arXiv lidos (Eqs. 9 e 10 do apendice)"},
473602          {"id": "cassini_bertotti2003", "quantity": "gamma_PPN - 1 (atraso de Shapiro)", "value": 2.1e-5, "sigma": 2.3e-5,
473603           "source": "B. Bertotti, L. Iess, P. Tortora, 'A test of general relativity using radio links with the Cassini spacecraft', Nature 425, 374-376 (2003)",
473604           "date": "2003-09", "verification": "abstract via Europe PMC: 'gamma = 1 + (2.1 +/- 2.3) x 10(-5)'"},
473605      ],
473606  }
473607  
473608  
473609  def prove_clock_test_protocol_v369(ONE, core):
473610      """v369 -- O TESTE DOS RELOGIOS: O PROTOCOLO, REGISTRADO COM HASH [ADITIVO; nao gateia 1=1].
473611      Ordem do operador (19/09/2026): inserir no um.py e no artigo o teste com os relogios, com a expectativa [INPUT do operador] de que o
473612      arcabouco de agora permita alcancar 5 sigma. O portao do poder veio ANTES do registro: o alcance experimental foi reconferido com fonte
473613      e data, e o arcabouco foi varrido (um.py, kernel, acervo) em busca de mudanca de MAGNITUDE ou de OBSERVAVEL.
473614      NAO-CEGO, DITO SEM ATENUAR: a literatura foi lida, o ruido do LIGO foi medido pela gerencia (rascunho das 08:55 e teste das 09:19 de
473615      19/09/2026) e pelos ceticos, e a funcao FINAL deste rito foi executada inteira num ensaio ANTES de o hash ser gravado. O hash do
473616      protocolo trava as REGRAS (lei, leituras, estimadores, parametros executados, matriz de vereditos), o sha256 da literatura embutida e o
473617      pino do dado; o CODIGO e' travado pelo sha256 gravado no arquivo de registro (fn_sha256), conferido na incorporacao e na verificacao.
473618      Nada disso trava cegueira: um pre-registro de verdade exigiria dado novo.
473619      A lei nao diz a que Hamiltoniano se aplica. Perguntado (19/09/2026), o operador remeteu ao banco de pesquisa da sessao auxiliar (Codex);
473620      la', 'vacuo = dephasing' (frase dele) recebe duas realizacoes matematicas (pinching completo, estacionario; pinching parcial, com
473621      movimento) e a identificacao fisica fica ABERTA. Por isso as tres leituras de laboratorio entram CONDICIONAIS."""
473622      record = {
473623          "version": "CLOCK_TEST_V1", "status": "REGISTERED_AFTER_FULL_DRY_EVALUATION__NOT_BLIND_TO_LITERATURE_AND_TO_LIGO_NOISE",
473624          "law": "Gamma_omega = (1/2) beta tau_star omega^2 ; beta = alpha_CODATA2018 sqrt(e) em runtime ; tau_star = t_Planck [PRINCIPLED IDENTIFICATION]",
473625          "equivalence": ("forma de Milburn (PRA 44, 5401, 1991), com o TEMPO beta*tau_star no papel do inverso da taxa gamma de Milburn: "
473626                          "d rho/dt = -(beta tau_star/(2 hbar^2)) [H,[H,rho]]"),
473627          "readings": {
473628              "P1_LOCAL_MATTER": {"H": "Hamiltoniano interno de cada atomo/nucleo, independente por particula",
473629                                  "observable": "perda de contraste (Ramsey/eco) ou largura homogenea de linha",
473630                                  "estimator": ("cota de 95%: 1/(T - k95 dT) [coerencia] ; pi (FWHM + k95 dFWHM) [largura] ; "
473631                                                "((E/hbar)(w + k95 dw)/c - 2/tau)/4 [Mossbauer: fonte x absorvedor, os dois lados defasam]; "
473632                                                "sem barra verificada a cota e' NOMINAL; largura abaixo do natural = INPUT_INCONSISTENT, fora da conta"),
473633                                  "power": ("Z = Gamma_pred / sigma_excess, so' onde ha' piso modelado publicado; POWERED sse Z >= nsigma_power. POWERED e' "
473634                                            "afirmacao de PODER, nao de resultado: detectar ou falsificar pelo EXCESSO sobre o piso exige emenda datada (o "
473635                                            "orcamento Raman + colisoes nao e' publicado com barras); sem ela, POWERED nao conclui nada sobre a lei"),
473636                                  "falsification": ("FALSIFIED_IN_READING sse Gamma_pred excede a cota a z_bonf NA MESMA FORMA DO ESTIMADOR (1/(T - z dT) na "
473637                                                    "coerencia, infinita se T - z dT <= 0; pi (FWHM + z dFWHM) na largura; ((E/hbar)(w + z dw)/c - 2/tau)/4 no "
473638                                                    "Mossbauer), numa plataforma com barra de erro VERIFICADA, com z = um lado a nsigma_falsify com correcao "
473639                                                    "de Bonferroni sobre essas plataformas")},
473640              "P2_LOCAL_MODE_WITH_LIGHT": {"H": "hbar omega a^dagger a de cada modo de campo localizado (a luz de cada braco de um interferometro), independente entre regioes separadas",
473641                                           "observable": "ruido branco de deformacao na leitura diferencial de um interferometro de ondas gravitacionais",
473642                                           "estimator": ("PSD unilateral media em [band_Hz] de cada serie de cache/gw/GWOSC_ECHO_WINDOWS_V1 (sha256 do npz conferido contra o PINO "
473643                                                         "da literatura e contra o manifesto), so' t_rel <= t_max_s (longe da fusao), segmentos Hann de seg_s com 50% de "
473644                                                         "sobreposicao; erro = dispersao entre segmentos / sqrt(K) (subestimado ~10% pela sobreposicao; o fator de erro que desfaria a "
473645                                                         "exclusao e' CALCULADO no resultado: min_err_factor_to_undo_exclusion); series descartadas contadas com o motivo"),
473646                                           "prediction": ("PSD_pred = factor * beta tau_star (unilateral, deformacao^2/Hz): a forma de Milburn APLICADA POR MODO (generalizacao "
473647                                                          "local do tipo da eq. (12) de Diosi, Braz. J. Phys. 35, 260, 2005; a de Milburn vale para o H total, com um tempo "
473648                                                          "comum, e nela um Michelson de bracos iguais e' cego) = ruido branco de frequencia fracional "
473649                                                          "com S_y = 2 beta tau_star por braco; h = -(y_x - y_y); bracos independentes -> S_h = 4 beta tau_star; ASD = 2 sqrt(beta tau_star)"),
473650                                           "exclusion": "EXCLUDED_IN_READING sse, em >= frac_min das series, PSD_pred > (1 + cal_amplitude)^2 (PSD_med + nsigma sigma)",
473651                                           "validity": "so' vale com o jitter de cada braco coerente ao longo dos 4 km e independente entre os bracos (correlacao < ~0,98); supermodos coletivos ou tempo global: cego"},
473652              "P3_UNIVERSAL": {"H": "Hamiltoniano total (um tempo estocastico comum a tudo)",
473653                               "observable": "nenhum local: e' reparametrizacao do tempo; toda comparacao de relogios e todo interferometro sao cegos por construcao",
473654                               "verdict": "P3_NO_LOCAL_OBSERVABLE (nao e' teste; e' dito como tal)"},
473655          },
473656          "exec_params": {"P1": {"k95": 1.645, "nsigma_falsify": 5.0, "nsigma_power": 5.0, "nsigma_detect": 5.0,
473657                                 "coherence_T_unc_rule": "usa-se a MAIOR incerteza publicada"},
473658                          "P2": {"factor": 4.0, "band_Hz": [100.0, 300.0], "cal_amplitude": 0.20, "t_max_s": -2.0, "seg_s": 1.0, "frac_min": 0.75, "nsigma": 5.0,
473659                                 "injection_seed": 3691, "injection_tol": 0.20, "min_series": 10, "min_len_s": 4.0},
473660                          "P1_mc_sanity": {"T_s": [5.0, 20.0, 40.0, 60.0, 80.0, 100.0, 120.0], "sigma_C": 0.01, "n": 400, "seed": 369,
473661                                           "status": "[SANITY, fora de all_verified]: parametros INPUT; mostra so' que o estimador de excesso morde, nao o alcance"}},
473662          "literature_sha256": sha_obj(_V369_CLOCK_LITERATURE),
473663          "root_law_transpositions": ("Gamma_ij = (1/2) beta (sqrt k_i - sqrt k_j)^2 com k = E tau_star/hbar e taxa em unidades de 1/tau_star, isto e' "
473664                                      "Gamma_ij = (beta/(2 hbar)) (sqrt E_i - sqrt E_j)^2, independente de tau_star; coeficiente IR = beta/(8 kbar); lidas kbar = 0, "
473665                                      "kbar = repouso do atomo, kbar = 1 (o codigo), kbar = 1/4 (Ebar = E_P/4, o canonico)"),
473666          "tau_star_alternatives": "t_P (canonico), t_P/beta (Artigo A), t_mod Unruh-g com g terrestre, G M/c^3 com M = Terra e com M = o atomo (o ramo B exige nomear M)",
473667          "lpi_conditional": "aritmetica CONDICIONAL: se houvesse correcao de ordem beta, sem supressao, em alpha_rs, em (c^2/alpha) d alpha/d Phi ou em gamma_PPN - 1, a quantos sigma estaria excluida (nao e' predicao da TGL)",
473668          "five_sigma_requirement": "sigma_excess <= Gamma_pred/5 em cada plataforma; hbar omega necessario com o sigma de hoje; GHZ N^2 [PROJECAO]",
473669          "questions_asked": "as duas perguntas da gerencia (19/09/2026): o ruido do tempo e' proprio de cada sistema ou comum? a luz defasa como sistema proprio?",
473670          "operator_answer_verbatim_sha256": hashlib.sha256(_OPERATOR_19SET_PARTITION_VERBATIM.encode("utf-8")).hexdigest(),
473671          "partition_declared": ("MODULAR_LAB_BRIDGE_OPEN -- [INPUT do operador, 19/09/2026; excerto TRANSLITERADO: 'essa resposta esta no banco dados de pesquisa "
473672                                 "feito pelo chatgpt me modo codex como sessao auxiliar' / 'idem a resposta anterior...'; o verbatim byte a byte esta em "
473673                                 "_OPERATOR_19SET_PARTITION_VERBATIM, sha256 acima]; lido o banco: 'vacuo=dephasing' e' frase do operador [INPUT/ONTO] com duas "
473674                                 "realizacoes matematicas; a identificacao fisica fica [OPEN]; se a luz sofre a lei, o banco nao diz (varredura declarada); as "
473675                                 "leituras P1, P2 e P3 sao CONDICIONAIS; qualquer escolha posterior entre elas sera declarada NAO-CEGA"),
473676          "verdict_composition": ("TGL_CLOCKS_V1__<P1>__<P2>__P3_NO_LOCAL_OBSERVABLE__PARTITION_<etiqueta>__<numeros> (as leituras primeiro: superficies cortam em 72). "
473677                                  "Checks = so' os que dependem de entrada externa (o dado do cache): P2 integro e injecao; all_verified = os dois. Injecao "
473678                                  "reprovada com o dado presente: a leitura P2 NAO se sela (token P2_INJECTION_FAILED; P1 intacta). Dado ausente: "
473679                                  "P2_AWAITING_DATA; dado que nao confere o pino ou leitura que falha: P2_INPUT_INTEGRITY_FAILED (recusas ditas; P1 se sela so'). "
473680                                  "Guardas (funcoes de entradas travadas: hash e literatura, cota finita, palavra proibida): nao contam como teste; "
473681                                  "se uma falha, NOT_SEALED_THIS_RUN__GUARD_FAILED. A lei-raiz e' RESULTADO (root_law), nao check"),
473682          "allowed_verdicts": ["TGL_CLOCKS_V1__P1_{POWERED|NOT_FALSIFIED_UNDERPOWERED|FALSIFIED_IN_READING}__P2_{EXCLUDED_IN_READING|NOT_EXCLUDED|AWAITING_DATA|INPUT_INTEGRITY_FAILED|INJECTION_FAILED}__P3_NO_LOCAL_OBSERVABLE__...",
473683                               "TGL_CLOCKS_V1_NOT_SEALED_THIS_RUN__{PROTOCOL_EDITED_OR_ABSENT|GUARD_FAILED|EXCEPTION}__..."],
473684          "forbidden_verdicts": ["CONFIRMED", "PROVED"],
473685      }
473686      ph = sha_obj(record)[:16]
473687      ok = bool(ph == _V369_CLOCK_PROTOCOL_HASH)
473688      return {"record": record, "protocol_hash": ph, "registered_hash": _V369_CLOCK_PROTOCOL_HASH, "all_verified": ok, "does_not_gate_core": True,
473689              "verdict": "CLOCK_TEST_V1_PROTOCOL_REGISTERED__HASH_MATCHES" if ok else "CLOCK_TEST_V1_PROTOCOL_EDITED_AFTER_REGISTRATION"}
473690  
473691  
473692  def _v369_band_psd(h, fs, f_lo, f_hi, seg_s=1.0):
473693      """PSD unilateral media na banda, por segmento (Hann, 50% de sobreposicao): devolve (media, erro da media, K)."""
473694      n = int(round(seg_s * fs)); step = n // 2; w = np.hanning(n); U = float((w ** 2).sum())
473695      f = np.fft.rfftfreq(n, 1.0 / fs); band = (f >= f_lo) & (f <= f_hi)
473696      vals = []
473697      for i in range(0, len(h) - n + 1, step):
473698          x = h[i:i + n] - float(np.mean(h[i:i + n]))
473699          P = 2.0 * np.abs(np.fft.rfft(x * w)) ** 2 / (fs * U)
473700          vals.append(float(P[band].mean()))
473701      v = np.asarray(vals)
473702      if len(v) < 3:
473703          return float("nan"), float("nan"), int(len(v))
473704      return float(v.mean()), float(v.std(ddof=1) / math.sqrt(len(v))), int(len(v))
473705  
473706  
473707  def _v369_p2_ligo(gam, prm, pin):
473708      """P2 -- leitura por modo localizado com a luz: PSD unilateral prevista = factor * gamma (deformacao^2/Hz), contra o ruido TOTAL medido
473709      nas series GWOSC do cache do programa. O ruido total e' cota superior de qualquer componente nao correlacionada: se a previsao passa do
473710      total medido, a leitura esta' excluida. Sem o arquivo: AWAITING_DATA (o espelho publico nao carrega o npz de ~111 MB). Arquivo que nao
473711      confere o pino, ou leitura que falha: INPUT_INTEGRITY_FAILED -- recusa dita, nunca excecao que derrube o rito."""
473712      gw_dir = os.path.join(CACHE, "gw")
473713      npz_p = os.path.join(gw_dir, "GWOSC_ECHO_WINDOWS_V1.npz"); man_p = os.path.join(gw_dir, "GWOSC_ECHO_WINDOWS_V1.manifest.json")
473714      if not (os.path.exists(npz_p) and os.path.exists(man_p)):
473715          return {"verdict": "P2_AWAITING_DATA", "expected": [npz_p, man_p],
473716                  "reason": "o strain GWOSC (npz de ~111 MB) nao esta' no cache desta rodada; o espelho publico nao o carrega (limite de 100 MB do GitHub)"}
473717      try:
473718          hs = hashlib.sha256()
473719          with open(npz_p, "rb") as fh:
473720              for b in iter(lambda: fh.read(1 << 22), b""):
473721                  hs.update(b)
473722          with open(man_p, "rb") as fh:
473723              mb = fh.read()
473724          man = json.loads(mb.decode("utf-8-sig"))
473725          npz_sha = hs.hexdigest()
473726          if npz_sha != pin or npz_sha != (man.get("npz") or {}).get("sha256"):
473727              return {"verdict": "P2_INPUT_INTEGRITY_FAILED", "npz_sha16": npz_sha[:16], "pin_sha16": pin[:16],
473728                      "manifest_sha16": hashlib.sha256(mb).hexdigest()[:16]}
473729          factor = float(prm["factor"]); band = [float(x) for x in prm["band_Hz"]]; cal = float(prm["cal_amplitude"])
473730          t_max = float(prm["t_max_s"]); seg = float(prm["seg_s"]); fmin = float(prm["frac_min"]); nsg = float(prm["nsigma"])
473731          n_min = int(prm["min_series"]); len_min = float(prm["min_len_s"])
473732          psd_pred = factor * gam
473733          rows = []; skipped = {}
473734          with np.load(npz_p) as Z:
473735              files = set(Z.files); ser = {}
473736              for s in man["series"]:
473737                  if s.get("status") != "OK":
473738                      continue
473739                  key = "%s_%s" % (s["event"], s["det"])
473740                  if key not in files:
473741                      skipped[key] = "chave ausente no npz"; continue
473742                  h = np.asarray(Z[key], dtype=np.float64); fs = float(s["fs"])
473743                  t = np.arange(len(h)) / fs + float(s["t_rel_start_s"])
473744                  x = h[t <= t_max]
473745                  if not np.all(np.isfinite(x)):
473746                      skipped[key] = "valores nao finitos antes de t_max"; continue
473747                  if len(x) < int(len_min * fs):
473748                      skipped[key] = "curta: %.2f s antes de t_max (minimo %.1f s)" % (len(x) / fs, len_min); continue
473749                  m, e, K = _v369_band_psd(x, fs, band[0], band[1], seg)
473750                  if not (m == m and e == e and m > 0):
473751                      skipped[key] = "PSD invalida (K = %d segmentos)" % K; continue
473752                  ser[key] = (x, fs)
473753                  thr = (1.0 + cal) ** 2 * (m + nsg * e)
473754                  rows.append({"series": key, "psd_mean": m, "psd_err": e, "K": K, "asd": math.sqrt(m), "ratio_asd_pred_over_meas": math.sqrt(psd_pred / m),
473755                               "z_excl_with_cal": ((psd_pred - (1.0 + cal) ** 2 * m) / ((1.0 + cal) ** 2 * e)) if e > 0 else float("nan"),
473756                               "err_factor_to_undo": (((psd_pred / (1.0 + cal) ** 2 - m) / (nsg * e)) if e > 0 else float("inf")),
473757                               "excluded": bool(psd_pred > thr)})
473758              if len(rows) < n_min:
473759                  return {"verdict": "P2_AWAITING_DATA", "reason": "menos de %d series validas no cache" % n_min, "n_series": len(rows),
473760                          "n_skipped": len(skipped), "skipped": skipped}
473761              frac = sum(1 for r in rows if r["excluded"]) / float(len(rows))
473762              asds = np.array([r["asd"] for r in rows]); med = float(np.median(asds)); best = float(asds.min())
473763              im = int(np.argsort(asds)[len(asds) // 2]); rk = rows[im]["series"]; x, fs = ser[rk]
473764              rng = np.random.default_rng(int(prm["injection_seed"]))
473765              xi = x + rng.normal(0.0, math.sqrt(psd_pred * fs / 2.0), len(x))
473766              m0, _, _ = _v369_band_psd(x, fs, band[0], band[1], seg); m1, _, _ = _v369_band_psd(xi, fs, band[0], band[1], seg)
473767              rec = (m1 - m0) / psd_pred
473768      except Exception as ex:
473769          return {"verdict": "P2_INPUT_INTEGRITY_FAILED", "error": repr(ex)[:300]}
473770      gamma_ub = (1.0 + cal) ** 2 * float(np.median([r["psd_mean"] for r in rows])) / factor
473771      exc = [r["err_factor_to_undo"] for r in rows if r["excluded"]]
473772      return {"verdict": ("P2_EXCLUDED_IN_READING" if frac >= fmin else "P2_NOT_EXCLUDED"), "n_series": len(rows), "fraction_excluded": frac,
473773              "n_excluded": sum(1 for r in rows if r["excluded"]), "psd_pred": psd_pred, "asd_pred": math.sqrt(psd_pred),
473774              "asd_meas_median": med, "asd_meas_best": best, "ratio_asd_median": math.sqrt(psd_pred) / med,
473775              "gamma_upper_bound_s_median_with_cal": gamma_ub, "orders_excluded_median_with_cal": math.log10(gam / gamma_ub),
473776              "gamma_upper_bound_note": "serie MEDIANA, com a margem de calibracao, sem nivel de confianca (nsigma nao entra)",
473777              "min_err_factor_to_undo_exclusion": (min(exc) if exc else None), "n_skipped": len(skipped), "skipped": skipped,
473778              "injection": {"series": rk, "recovered_over_injected": rec, "tol": float(prm["injection_tol"])}, "band_Hz": band, "cal_amplitude": cal,
473779              "factor": factor, "npz_sha16": npz_sha[:16], "manifest_sha16": hashlib.sha256(mb).hexdigest()[:16], "rows": rows}
473780  
473781  
473782  def _v369_z_one_sided(p):
473783      """z com cauda unilateral p (bissecao em erfc; sem scipy)."""
473784      lo, hi = 0.0, 40.0
473785      for _ in range(200):
473786          mid = 0.5 * (lo + hi)
473787          if 0.5 * math.erfc(mid / math.sqrt(2.0)) > p:
473788              lo = mid
473789          else:
473790              hi = mid
473791      return 0.5 * (lo + hi)
473792  
473793  
473794  def prove_clock_test_result_v369(ONE, core):
473795      """v369 -- O TESTE DOS RELOGIOS: O RESULTADO [ADITIVO; nao gateia 1=1; laboratorio jamais vira prova matematica].
473796      Le o protocolo registrado (hash travado), aplica-o aos dados de literatura embutidos (P1) e ao strain do GWOSC do cache do programa
473797      (P2, pino sha256), e diz que P3 nao tem observavel local. O numero corrige a frase: o '5 sigma' esperado pelo operador [INPUT] e' medido
473798      aqui contra o alcance de hoje. Qualquer excecao vira recusa dita (NOT_SEALED_THIS_RUN), nunca queda do rito inteiro."""
473799      t0 = time.time()
473800      try:
473801          return _v369_clock_result_body(ONE, core, t0)
473802      except Exception as ex:
473803          return {"verdict": "TGL_CLOCKS_V1_NOT_SEALED_THIS_RUN__EXCEPTION", "error": repr(ex)[:300], "all_verified": False,
473804                  "does_not_gate_core": True, "in_contour_roster_v314": False, "runtime_s": round(time.time() - t0, 3)}
473805  
473806  
473807  def _v369_clock_result_body(ONE, core, t0):
473808      proto = core.get("clock_test_protocol_v369") or {}
473809      rec = proto.get("record") or {}
473810      ph = sha_obj(rec)[:16] if rec else None
473811      if not rec or ph != _V369_CLOCK_PROTOCOL_HASH or rec.get("literature_sha256") != sha_obj(_V369_CLOCK_LITERATURE):
473812          return {"verdict": "TGL_CLOCKS_V1_NOT_SEALED_THIS_RUN__PROTOCOL_EDITED_OR_ABSENT", "all_verified": False, "protocol_hash": ph,
473813                  "does_not_gate_core": True, "in_contour_roster_v314": False, "runtime_s": round(time.time() - t0, 3)}
473814      P1p = rec["exec_params"]["P1"]; k95 = float(P1p["k95"]); nsf = float(P1p["nsigma_falsify"])
473815      nsp = float(P1p["nsigma_power"]); nsd = float(P1p["nsigma_detect"])
473816      beta = SEALED_CODATA_ALPHA * ONE * math.sqrt(math.e)
473817      tau = math.sqrt(HBAR_EXACT * G_NEWTON / C_LIGHT ** 5)
473818      gam = beta * tau
473819      eV = 1.602176634e-19
473820      L = _V369_CLOCK_LITERATURE
473821      nu_th = L["th229_freq_kHz"] * 1e3; nu_sr = nu_th / L["ratio_th_sr"]
473822      w_of = {"TH": 2.0 * math.pi * nu_th, "SR": 2.0 * math.pi * nu_sr}
473823      n_ver = sum(1 for p in L["platforms"] if p.get("error_bar_verified"))
473824      z_bonf = _v369_z_one_sided(0.5 * math.erfc(nsf / math.sqrt(2.0)) / max(n_ver, 1))
473825      # ---------------- P1: materia local por particula ----------------
473826      p1 = []
473827      for p in L["platforms"]:
473828          if p["kind"] == "mossbauer":
473829              w = p["E_keV"] * 1e3 * eV / HBAR_EXACT
473830          else:
473831              w = w_of.get(p.get("freq")) or 2.0 * math.pi * float(p["freq_Hz"])
473832          g_pred = 0.5 * gam * w * w
473833          sx = None
473834          if p["kind"] == "coherence":
473835              cen = 1.0 / p["T_s"]; sig = p["T_unc_s"] / p["T_s"] ** 2
473836              T_lo = p["T_s"] - k95 * p["T_unc_s"]; ub = (1.0 / T_lo) if T_lo > 0 else float("inf")
473837              T_z = p["T_s"] - z_bonf * p["T_unc_s"]; thr_z = (1.0 / T_z) if T_z > 0 else float("inf")   # a MESMA forma do estimador (nao a linearizada)
473838              if p.get("floor_per_s") is not None:
473839                  sx = math.hypot(sig, p["floor_unc_per_s"])
473840          elif p["kind"] == "mossbauer":
473841              wc = w * p["width_um_s"] * 1e-6 / C_LIGHT; ws = w * p["width_unc_um_s"] * 1e-6 / C_LIGHT
473842              cen = (wc - 2.0 / p["tau_s"]) / 4.0; sig = ws / 4.0; ub = (wc + k95 * ws - 2.0 / p["tau_s"]) / 4.0
473843              thr_z = (wc + z_bonf * ws - 2.0 / p["tau_s"]) / 4.0
473844          else:
473845              cen = math.pi * p["fwhm_Hz"]; sig = math.pi * p["fwhm_unc_Hz"]; ub = math.pi * (p["fwhm_Hz"] + k95 * p["fwhm_unc_Hz"])
473846              thr_z = math.pi * (p["fwhm_Hz"] + z_bonf * p["fwhm_unc_Hz"])
473847          consistent = bool(ub > 0 and math.isfinite(ub))
473848          kind95 = "95CL" if (p.get("error_bar_verified") and sig > 0) else "NOMINAL"
473849          falsifiable = bool(consistent and kind95 == "95CL" and math.isfinite(thr_z))
473850          det5 = nsd * sx if sx else None
473851          p1.append({"id": p["id"], "species": p["species"], "clock": bool(p.get("clock")), "omega_rad_s": w, "Gamma_pred_per_s": g_pred,
473852                     "Gamma_central_per_s": cen, "sigma_per_s": sig, "Gamma_ub_per_s": (ub if consistent else float("nan")), "bound_kind": kind95,
473853                     "input_consistent": consistent, "sigma_excess_per_s": sx, "Z_expected": ((g_pred / sx) if sx else None),
473854                     "deficit_orders_bound": (math.log10(ub / g_pred) if consistent else float("nan")),
473855                     "deficit_orders_5sigma_detect": (math.log10(det5 / g_pred) if det5 else None),
473856                     "tau_star_max_s": ((2.0 * ub / (beta * w * w)) if consistent else float("nan")),
473857                     "falsify_threshold_per_s": thr_z, "falsifiable": falsifiable, "falsified_in_reading": bool(falsifiable and g_pred > thr_z),
473858                     "source": p["source"], "date": p["date"], "verification": p["verification"], "T_s": p.get("T_s")})
473859      ok_rows = [r for r in p1 if r["input_consistent"]]
473860      clk95 = [r for r in ok_rows if r["clock"] and r["bound_kind"] == "95CL"]
473861      det_rows = [r for r in ok_rows if r["deficit_orders_5sigma_detect"] is not None]
473862      best5 = min(det_rows, key=lambda r: r["deficit_orders_5sigma_detect"]) if det_rows else None
473863      best_clk = min(clk95, key=lambda r: r["deficit_orders_bound"]) if clk95 else None
473864      best_any = min(ok_rows, key=lambda r: r["deficit_orders_bound"]) if ok_rows else None
473865      th_rows = [r for r in clk95 if r["species"].startswith("229Th")]
473866      th_best = min(th_rows, key=lambda r: r["deficit_orders_bound"]) if th_rows else None
473867      tau_clk = min(r["tau_star_max_s"] for r in clk95) if clk95 else float("nan")
473868      tau_any_row = min(ok_rows, key=lambda r: r["tau_star_max_s"]) if ok_rows else None
473869      if any(r["falsified_in_reading"] for r in p1):
473870          v1 = "P1_FALSIFIED_IN_READING"
473871      elif any((r["Z_expected"] or 0.0) >= nsp for r in p1):
473872          v1 = "P1_POWERED"   # afirmacao de PODER, nao de resultado (registro: deteccao/falsificacao pelo excesso exige emenda datada)
473873      else:
473874          v1 = "P1_NOT_FALSIFIED_UNDERPOWERED"
473875      # [SANITY, fora de all_verified e fora do selamento]: o estimador de excesso morde (parametros INPUT do registro). Try proprio:
473876      # uma sanidade nao pode selar nem deixar de selar o resultado.
473877      mcp = rec["exec_params"]["P1_mc_sanity"]
473878      try:
473879          rng = np.random.default_rng(int(mcp["seed"]))
473880          Tj = np.array(mcp["T_s"], dtype=float); sC = float(mcp["sigma_C"]); kim = next(p for p in L["platforms"] if p["id"] == "sr87_kim2025")
473881          floor, sfl = kim["floor_per_s"], kim["floor_unc_per_s"]
473882          if floor is None or sfl is None:
473883              raise ValueError("o piso do Kim nao esta' na literatura embutida")
473884  
473885          def _fit_excess(gx, n=int(mcp["n"])):
473886              out = []
473887              for _ in range(n):
473888                  C = np.exp(-(floor + gx) * Tj) + rng.normal(0.0, sC, len(Tj))
473889                  C = np.clip(C, 1e-6, None); y = np.log(C); wts = (C / sC) ** 2
473890                  A = np.vstack([np.ones_like(Tj), -Tj]).T; Wm = np.diag(wts)
473891                  coef = np.linalg.solve(A.T @ Wm @ A, A.T @ Wm @ y)
473892                  out.append(coef[1] - rng.normal(floor, sfl))
473893              out = np.asarray(out); return float(out.mean()), float(out.std(ddof=1))
473894          m0, s0 = _fit_excess(0.0); m5, s5 = _fit_excess(5.0 * s0)
473895          sanity = {"status": mcp["status"], "null": {"mean": m0, "sd": s0, "z": m0 / s0}, "five_sigma": {"injected": 5.0 * s0, "mean": m5, "sd": s5, "z": m5 / s5},
473896                    "bites": bool(abs(m0 / s0) < 3.0 and 3.5 <= m5 / s5 <= 6.5)}
473897      except Exception as ex_s:
473898          sanity = {"status": mcp.get("status"), "skipped": repr(ex_s)[:200], "bites": None}
473899      # ---------------- P2: modo local com a luz (LIGO, dado real do cache, pino sha256) ----------------
473900      p2 = _v369_p2_ligo(gam, rec["exec_params"]["P2"], L["gwosc_echo_npz_sha256"])
473901      p2_rows = p2.pop("rows", [])
473902      tau_p2 = (p2["gamma_upper_bound_s_median_with_cal"] / beta) if "gamma_upper_bound_s_median_with_cal" in p2 else None
473903      # ---------------- P3 ----------------
473904      p3 = {"verdict": "P3_NO_LOCAL_OBSERVABLE",
473905            "reason": "com o Hamiltoniano total, [H,[H,rho]] preserva toda distribuicao de energia; um tempo estocastico comum e' reparametrizacao: nenhuma razao de frequencias, largura ou franja o ve"}
473906      # ---------------- lei-raiz e tau* alternativos (transposicoes; nenhuma e' a lei canonica) ----------------
473907      w_sr = w_of["SR"]; hw = HBAR_EXACT * w_sr
473908      m_u = 1.66053906660e-27; GM_E = 3.986004418e14            # [KNOWN, CODATA 2018 e IERS 2010 -- constantes de referencia, nao reabertas]
473909      Mc2 = 87.0 * m_u * C_LIGHT ** 2                             # 87Sr aproximado por A*m_u (erro < 0,2%; a margem da exclusao e' ~1e4)
473910      ub_sr = kim_ub = next(r["Gamma_ub_per_s"] for r in p1 if r["id"] == "sr87_kim2025")
473911  
473912      def _root(E_lo):
473913          # forma estavel: (sqrt(a+d) - sqrt(a))^2 = d^2/(sqrt(a+d) + sqrt(a))^2 (sem cancelamento quando a >> d)
473914          return (beta / (2.0 * HBAR_EXACT)) * hw * hw / (math.sqrt(E_lo + hw) + math.sqrt(E_lo)) ** 2
473915      E_P = HBAR_EXACT / tau
473916      rl = {"kbar_zero_Gamma_per_s": _root(0.0), "kbar_rest_mass_Gamma_per_s": _root(Mc2), "kbar_code_1_Gamma_per_s": _root(E_P),
473917            "kbar_quarter_EP_Gamma_per_s": _root(0.25 * E_P), "Gamma_canonical_per_s": 0.5 * gam * w_sr * w_sr, "Gamma_ub_Sr_95_per_s": kim_ub,
473918            "units_note": "as leituras usam as unidades do proprio modulo P6 (k = E tau*/hbar, taxa em 1/tau*): tau* cancela"}
473919      rl["kbar_zero_excluded"] = bool(rl["kbar_zero_Gamma_per_s"] > ub_sr)
473920      rl["kbar_rest_mass_excluded"] = bool(rl["kbar_rest_mass_Gamma_per_s"] > ub_sr)
473921      rl["code_over_canonical"] = rl["kbar_code_1_Gamma_per_s"] / rl["Gamma_canonical_per_s"]
473922      rl["quarter_EP_over_canonical"] = rl["kbar_quarter_EP_Gamma_per_s"] / rl["Gamma_canonical_per_s"]
473923      g_atom = 0.5 * beta * (G_NEWTON * 87.0 * m_u / C_LIGHT ** 3) * w_sr ** 2
473924      alt = {"tP_over_beta_vs_clock_5sigma_orders": ((best5["deficit_orders_5sigma_detect"] - math.log10(1.0 / beta)) if best5 else None),
473925             "tP_over_beta_vs_best_matter_bound_orders": ((best_any["deficit_orders_bound"] - math.log10(1.0 / beta)) if best_any else None),
473926             "unruh_g_Gamma_Sr_per_s": 0.5 * beta * (2.0 * math.pi * C_LIGHT / 9.80665) * w_sr ** 2,
473927             "GM_earth_over_c3_Gamma_Sr_per_s": 0.5 * beta * (GM_E / C_LIGHT ** 3) * w_sr ** 2,
473928             "Gm_atom_over_c3_Gamma_Sr_per_s": g_atom}
473929      alt["unruh_g_excluded"] = bool(alt["unruh_g_Gamma_Sr_per_s"] > ub_sr); alt["GM_earth_excluded"] = bool(alt["GM_earth_over_c3_Gamma_Sr_per_s"] > ub_sr)
473930      alt["Gm_atom_invisible"] = bool(g_atom < ub_sr)   # abaixo da cota do Sr: invisivel ao dado (e ainda abaixo da canonica)
473931      alt["Gm_atom_below_canonical"] = bool(g_atom < rl["Gamma_canonical_per_s"])
473932      # ---------------- EP/LPI: aritmetica CONDICIONAL (nao e' predicao da TGL) ----------------
473933      lpi = [{"id": e["id"], "quantity": e["quantity"], "sigma": e["sigma"], "sigmas_if_order_beta": beta / e["sigma"], "source": e["source"], "date": e["date"]}
473934             for e in L["lpi"]]
473935      lpi_range = [min(x["sigmas_if_order_beta"] for x in lpi), max(x["sigmas_if_order_beta"] for x in lpi)]
473936      # ---------------- 5 sigma ----------------
473937      req = {}
473938      if best5:
473939          w_req = math.sqrt(2.0 * nsd * best5["sigma_excess_per_s"] / gam)
473940          req = {"sigma_excess_needed_per_s": best5["Gamma_pred_per_s"] / nsd, "sigma_excess_today_per_s": best5["sigma_excess_per_s"],
473941                 "hbar_omega_needed_eV_at_todays_sigma": HBAR_EXACT * w_req / eV, "ghz_N_needed": math.sqrt(nsd * best5["sigma_excess_per_s"] / best5["Gamma_pred_per_s"]),
473942                 "platform": best5["id"], "note": "com a resolucao MAIS FAVORAVEL publicada: os numeros sao LIMITES INFERIORES"}
473943      # ---------------- veredito ----------------
473944      part = str(rec.get("partition_declared", "")); part_tag = part.split(" ")[0] if part else "UNDECLARED"
473945      _o = lambda x: ("%.1f" % x).replace(".", "P") if isinstance(x, float) and math.isfinite(x) else "NA"
473946      _e = lambda x: ("%.1e" % x).replace(".", "P").replace("+", "") if isinstance(x, float) and math.isfinite(x) else "NA"
473947      has_data = p2.get("verdict") in ("P2_EXCLUDED_IN_READING", "P2_NOT_EXCLUDED")
473948      inj = (p2.get("injection") or {}).get("recovered_over_injected")
473949      inj_ok = bool(has_data and isinstance(inj, float) and math.isfinite(inj)
473950                    and abs(inj - 1.0) < float(rec["exec_params"]["P2"]["injection_tol"]))
473951      if has_data and not inj_ok:
473952          # a injecao existe para pegar erro de fator no estimador: reprovada, a leitura P2 NAO se sela (recusa dita, P1 intacta)
473953          p2["verdict_measured_not_sealed"] = p2["verdict"]; p2["verdict"] = "P2_INJECTION_FAILED"
473954      verdict = ("TGL_CLOCKS_V1__%s__%s__%s__PARTITION_%s__CLOCK_5SIGMA_DEFICIT_GE_%s_ORDERS__TH229_TODAY_BOUND_%s__BEST_MATTER_%s_%s"
473955                 "__TAU_STAR_LE_%s_TP_CLOCK_95CL__%s_TP_%s__GATE_UNTOUCHED" % (
473956                     v1, p2.get("verdict"), p3["verdict"], part_tag, _o(best5["deficit_orders_5sigma_detect"] if best5 else None),
473957                     _o(th_best["deficit_orders_bound"] if th_best else None), _o(best_any["deficit_orders_bound"] if best_any else None),
473958                     ((best_any["bound_kind"] + ("_MOSSBAUER_ABSTRACT_ONLY" if best_any["id"] == "zn67_potzel1976" else "")) if best_any else "NA"),
473959                     _e(tau_clk / tau), _e(tau_any_row["tau_star_max_s"] / tau if tau_any_row else None),
473960                     (tau_any_row["bound_kind"] if tau_any_row else "NA")))
473961      toks = set(verdict.split("_"))
473962      # CHECKS: so' os que dependem de entrada externa (o dado do cache) e podem falhar numa rodada com o hash conferido (regra v303).
473963      checks = [
473964          ("P2 com dado integro: o npz confere o PINO sha256 e o manifesto (%s)" % p2.get("verdict"), has_data),
473965          ("injecao P2: o ruido branco injetado volta a +-%.0f%% (%s)" % (100.0 * float(rec["exec_params"]["P2"]["injection_tol"]),
473966                                                                           ("%.3f" % inj) if isinstance(inj, float) else "sem dado"), inj_ok),
473967      ]
473968      all_v = all(v for _, v in checks)
473969      # GUARDAS: funcoes de entradas travadas (hash, literatura, constantes seladas, tokens fixos). Nao contam como teste; se uma falhar,
473970      # o rito nao se sela (algo foi editado fora do registro).
473971      guards = [
473972          ("[GUARDA] o registro executado confere o hash (%s) e o sha256 da literatura embutida" % ph, bool(ph == _V369_CLOCK_PROTOCOL_HASH and rec.get("literature_sha256") == sha_obj(L))),
473973          ("[GUARDA] ha' ao menos um relogio com cota de 95% e toda plataforma consistente da' cota finita", bool(clk95) and all(math.isfinite(r["Gamma_ub_per_s"]) for r in ok_rows)),
473974          ("[GUARDA] nenhuma palavra proibida no veredito composto", not ({"CONFIRMED", "PROVED"} & toks)),
473975      ]
473976      if not all(v for _, v in guards):
473977          verdict = "TGL_CLOCKS_V1_NOT_SEALED_THIS_RUN__GUARD_FAILED__%s__%s" % (v1, p2.get("verdict"))
473978          all_v = False   # nao selado => nao verificado (o selo o lista; fail-closed)
473979      _v200 = core.get("dephasing_reach") or prove_dephasing_reach_deficit(ONE)   # v200: a funcao e' pura
473980      v200 = _v200.get("Gamma_pred_Th229_per_s")
473981      g_th = next(r["Gamma_pred_per_s"] for r in p1 if r["species"].startswith("229Th"))
473982      declared = {"literatura_com_fonte_data_verificacao": all(p.get("source") and p.get("date") and p.get("verification") for p in L["platforms"]),
473983                  "v200_vs_frequencia_medida_rel": (abs(v200 / g_th - 1.0) if isinstance(v200, float) else None),
473984                  "v200_deficit_Th_orders": _v200.get("deficit_orders_Th229"),
473985                  "nota": "integridade DECLARADA: constantes contra constantes; fora da contagem (regra v303: um check que nao pode falhar nao testa)"}
473986      return {"protocol_hash": ph, "beta_runtime": beta, "tau_star_s": tau, "gamma_s": gam, "nu_Sr_Hz_from_ratio": nu_sr, "nu_Th_Hz": nu_th,
473987              "numpy_version": np.__version__, "partition_declared": part, "partition_tag": part_tag, "z_bonferroni": z_bonf, "n_platforms_bar_verified": n_ver,
473988              "P1": {"platforms": p1, "verdict": v1,
473989                     "best_5sigma_detect": (best5["id"] if best5 else None), "clock_5sigma_deficit_orders": (best5["deficit_orders_5sigma_detect"] if best5 else None),
473990                     # v370 [ERRATA AO LADO]: a string do veredito arredonda este campo com _o (uma casa decimal) e o grava como
473991                     # CLOCK_5SIGMA_DEFICIT_GE_<x>P<y>_ORDERS; o numero vigente e' o campo abaixo, LIDO (nunca literal):
473992                     "clock_5sigma_deficit_orders_read": (best5["deficit_orders_5sigma_detect"] if best5 else None),   # [W6_final: W1 escrevia P1[...], nome inexistente aqui]
473993                     "errata_v370": ("a string do veredito arredonda %r para CLOCK_5SIGMA_DEFICIT_GE_%s_ORDERS (_o, uma casa decimal); o numero vigente e' o campo clock_5sigma_deficit_orders, nunca a string [W6_final_v2: formatado em runtime, sem literal]"
473994                                     % ((best5["deficit_orders_5sigma_detect"] if best5 else None), _o((best5["deficit_orders_5sigma_detect"] if best5 else None)))),
473995                     "best_clock_95": (best_clk["id"] if best_clk else None), "best_clock_95_deficit_orders": (best_clk["deficit_orders_bound"] if best_clk else None),
473996                     "best_clock_95_T_s": (best_clk["T_s"] if best_clk else None), "best_clock_95_date": (best_clk["date"] if best_clk else None),
473997                     "th229_today_bound_orders": (th_best["deficit_orders_bound"] if th_best else None),
473998                     "best_matter": (best_any["id"] if best_any else None), "best_matter_bound_orders": (best_any["deficit_orders_bound"] if best_any else None),
473999                     "best_matter_bound_kind": (best_any["bound_kind"] if best_any else None),
474000                     "tau_star_bound_clock_95_s": tau_clk, "tau_star_bound_clock_95_in_tP": tau_clk / tau,
474001                     "tau_star_bound_best_s": (tau_any_row["tau_star_max_s"] if tau_any_row else None),
474002                     "tau_star_bound_best_in_tP": ((tau_any_row["tau_star_max_s"] / tau) if tau_any_row else None),
474003                     "tau_star_bound_best_platform": (tau_any_row["id"] if tau_any_row else None), "tau_star_bound_best_kind": (tau_any_row["bound_kind"] if tau_any_row else None),
474004                     "sanity_mc": sanity},
474005              "P2": dict(p2, n_rows=len(p2_rows), not_excluded=[r["series"] for r in p2_rows if not r["excluded"]],
474006                         tau_star_bound_if_reading_in_tP=((tau_p2 / tau) if tau_p2 else None)),
474007              "P3": p3, "root_law": rl, "tau_star_alternatives": alt, "lpi_conditional": {"entries": lpi, "sigmas_range_if_order_beta": lpi_range},
474008              "five_sigma_requirement": req, "declared_integrity": declared,
474009              "verdict_short": "P1=%s;P2=%s;P3=%s" % (v1[3:], str(p2.get("verdict"))[3:], p3["verdict"][3:]),
474010              "checks": checks, "guards": guards, "all_verified": all_v, "does_not_gate_core": True, "in_contour_roster_v314": False,
474011              "runtime_s": round(time.time() - t0, 3), "verdict": verdict}
474012  
474013  
474014  _V369_NOMES = {   # v369: nome de cada plataforma por id (o texto nomeia o que o NUMERO leu; id desconhecido sai como id)
474015      "sr87_kim2025": (("estrôncio em rede, Kim et al.", "estrôncio de Kim et al."), ("lattice strontium, Kim et al.", "Kim et al.'s strontium")),
474016      "sr87_ma2025": (("estrôncio em rede com eco de spin, Ma et al.", "estrôncio de Ma et al."), ("lattice strontium with spin echo, Ma et al.", "Ma et al.'s strontium")),
474017      "al27_clements2020": (("íon de alumínio, Clements et al.", "alumínio de Clements et al."), ("aluminium ion, Clements et al.", "Clements et al.'s aluminium")),
474018      "th229_morawetz2026": (("tório-229 em CaF$_2$, Morawetz et al., preprint", "tório de Morawetz et al."), ("thorium-229 in CaF$_2$, Morawetz et al., preprint", "Morawetz et al.'s thorium")),
474019      "th229_ooi2026": (("tório-229 em CaF$_2$, Ooi et al.", "tório de Ooi et al."), ("thorium-229 in CaF$_2$, Ooi et al.", "Ooi et al.'s thorium")),
474020      "zn67_potzel1976": (("Mössbauer do zinco-67, 93 keV, Potzel et al., lida só no resumo, com a barra de erro não verificada", "Mössbauer do zinco-67"),
474021                          ("zinc-67 Mössbauer, 93 keV, Potzel et al., read from the abstract only, with the error bar unverified", "zinc-67 Mössbauer")),
474022  }
474023  
474024  
474025  def _v369_nome(P1, pid, lang, curto=False):
474026      """v369 -- o nome da plataforma pelo id LIDO (com o ano da fonte); id desconhecido sai escapado."""
474027      rows = {r.get("id"): r for r in (P1.get("platforms") or [])}
474028      nm = _V369_NOMES.get(pid)
474029      if not nm:
474030          return str(pid or ("n/d" if lang == "pt" else "n/a")).replace("_", r"\_")
474031      t = nm[0 if lang == "pt" else 1][1 if curto else 0]
474032      ano = str((rows.get(pid) or {}).get("date") or "")[:4]
474033      return t if (curto or not ano) else "%s, %s" % (t, ano)
474034  
474035  
474036  def _v369_tipo(kind, lang):
474037      return ({"95CL": "cota de 95 por cento", "NOMINAL": "cota nominal"} if lang == "pt" else
474038              {"95CL": "95 per cent bound", "NOMINAL": "nominal bound"}).get(kind, str(kind))
474039  
474040  
474041  def _v369_ao_lado(core, lang, onde):
474042      """v369 -- as frases AO LADO do artigo, nos pontos que prometiam sem o numero (regra 11: a frase falsa nao fica viva onde e' lida).
474043      Cada palavra de veredito e cada NOME de plataforma e' LIDO do nucleo desta rodada (forma = conteudo): sem o modulo, sem o dado do LIGO
474044      ou com a injecao reprovada, a frase diz isso."""
474045      ck = core.get("clock_test_result_v369") or {}
474046      p1 = (ck.get("P1") or {}).get("verdict"); p2 = (ck.get("P2") or {}).get("verdict")
474047      rl = ck.get("root_law") or {}; P1 = ck.get("P1") or {}
474048      selado = bool(ck) and not str(ck.get("verdict", "")).startswith("TGL_CLOCKS_V1_NOT_SEALED")
474049      pt = (lang == "pt")
474050      w1 = ({"P1_NOT_FALSIFIED_UNDERPOWERED": "muito além do alcance de hoje", "P1_POWERED": "ao alcance, em poder, de um teste a cinco desvios (afirmação de poder, não de resultado)",
474051             "P1_FALSIFIED_IN_READING": "falsificada"} if pt else
474052            {"P1_NOT_FALSIFIED_UNDERPOWERED": "far beyond today's reach", "P1_POWERED": "within the power of a five-sigma test (a statement of power, not of result)",
474053             "P1_FALSIFIED_IN_READING": "falsified"}).get(p1, "sem veredito nesta rodada" if pt else "without a verdict in this run")
474054      w2 = ({"P2_EXCLUDED_IN_READING": "excluída pelo LIGO", "P2_NOT_EXCLUDED": "não excluída nesta rodada",
474055             "P2_AWAITING_DATA": "aguardando o dado (o strain do LIGO não está no cache desta rodada)", "P2_INPUT_INTEGRITY_FAILED": "recusada por integridade do cache",
474056             "P2_INJECTION_FAILED": "não selada nesta rodada (a injeção de controle reprovou)"} if pt else
474057            {"P2_EXCLUDED_IN_READING": "excluded by LIGO", "P2_NOT_EXCLUDED": "not excluded in this run",
474058             "P2_AWAITING_DATA": "awaiting the data (the LIGO strain is not in this run's cache)", "P2_INPUT_INTEGRITY_FAILED": "refused on cache integrity",
474059             "P2_INJECTION_FAILED": "not sealed in this run (the control injection failed)"}).get(p2, "sem veredito nesta rodada" if pt else "without a verdict in this run")
474060      ver = (" --- ver o teste dos relógios" if pt else " --- see the clock test")
474061      if not selado:
474062          return (r"\emph{(Ao lado, v369: o teste dos relógios não se selou nesta rodada%s.)}" % ver) if pt else (r"\emph{(Beside, v369: the clock test did not seal in this run%s.)}" % ver)
474063      if onde == "forte":
474064          return ((r"\emph{(Ao lado, v369: na leitura por partícula, %s; na leitura por modo de luz de cada braço, %s; a partição é [OPEN]%s.)}" % (w1, w2, ver)) if pt else
474065                  (r"\emph{(Beside, v369: in the per-particle reading, %s; in the per-arm light-mode reading, %s; the partition is [OPEN]%s.)}" % (w1, w2, ver)))
474066      if onde == "raiz":
474067          exc = bool(rl.get("kbar_zero_excluded") and rl.get("kbar_rest_mass_excluded"))
474068          return ((r"\emph{(Ao lado, v369: nas unidades do próprio módulo e lida com os níveis de um átomo --- zero no fundamental ou na energia de repouso ---, esta lei %s pela coerência do estrôncio de Kim et al. (2025); ela só reproduz a banda canônica com o nível médio em um quarto da energia de Planck [INPUT], e não é pré-registrável como está.)}"
474069                   % ("já está excluída" if exc else "não fica excluída nesta rodada")) if pt else
474070                  (r"\emph{(Beside, v369: in the module's own units and read with the levels of an atom --- zero at the ground state or at the rest energy ---, this law is %s by Kim et al.'s strontium coherence (2025); it only reproduces the canonical band with the mean level at one quarter of the Planck energy [INPUT], and it is not pre-registrable as it stands.)}"
474071                   % ("already excluded" if exc else "not excluded in this run")))
474072      if onde == "magnitude":
474073          tc = P1.get("tau_star_bound_clock_95_in_tP"); tb = P1.get("tau_star_bound_best_in_tP")
474074          bc = P1.get("best_clock_95"); bt = P1.get("tau_star_bound_best_platform")
474075          fx = lambda x: ((r"%s\times10^{%d}" % ((("%.1f" % (x / 10.0 ** math.floor(math.log10(x)))).replace(".", "{,}") if pt else ("%.1f" % (x / 10.0 ** math.floor(math.log10(x))))),
474076                                                 int(math.floor(math.log10(x))))) if isinstance(x, float) and x > 0 else ("n/d" if pt else "n/a"))
474077          nao_th = not any(str(x or "").startswith("th229") for x in (bc, bt))
474078          return ((r"\emph{Ao lado (v369): o limite de $\tau_\star$ hoje vem, entre os relógios com barra de erro verificada, do %s ($\le %s$ tempos de Planck, cota de 95 por cento) e, entre todas as plataformas, do %s ($\le %s$, %s)%s: o que decide é a largura dividida por $\omega^2$. A inclinação $\neq 2$ não tem estimador hoje (todas as plataformas dão só cotas superiores) e não está no CLOCK\_TEST\_V1. Na leitura por partícula a lei está %s; na leitura por modo de luz de cada braço, %s. Ver o teste dos relógios.}"
474079                   % (_v369_nome(P1, bc, "pt", True), fx(tc), _v369_nome(P1, bt, "pt", True), fx(tb), _v369_tipo(P1.get("tau_star_bound_best_kind"), "pt"),
474080                      (" --- não do tório" if nao_th else ""), w1, w2)) if pt else
474081                  (r"\emph{Beside (v369): the limit on $\tau_\star$ today comes, among clocks with a verified error bar, from %s ($\le %s$ Planck times, 95 per cent bound) and, among all platforms, from %s ($\le %s$, %s)%s: what decides is the width divided by $\omega^2$. The slope $\neq 2$ has no estimator today (every platform gives only upper bounds) and is not in CLOCK\_TEST\_V1. In the per-particle reading the law is %s; in the per-arm light-mode reading, %s. See the clock test.}"
474082                   % (_v369_nome(P1, bc, "en", True), fx(tc), _v369_nome(P1, bt, "en", True), fx(tb), _v369_tipo(P1.get("tau_star_bound_best_kind"), "en"),
474083                      (" --- not from thorium" if nao_th else ""), w1, w2)))
474084      return ""
474085  
474086  
474087  # ---- v415: the article's form. The abstract tells the whole arc of the program, with every number read from this run's core; the
474088  # article has its own section on P = nP; the dedication and the closing are always the last thing in the article; the summary and
474089  # the PDF outline reach the end; the plain text never carries the summary commands. Every text passes the inherited phrase guard.
474090  def _v415_guardar(superficie_, linhas_):
474091      """v415 -- the inherited phrase guard over TeX lines; a violation (or no unit examined) is a visible failure, never a warning."""
474092      t_ = _v412_travessia(superficie_, list(linhas_), "tex")
474093      if not t_["ok"]:
474094          raise ValueError("the inherited phrase guard refuses %s: %r" % (superficie_, t_["violacoes"][:3]))
474095      return list(linhas_)
474096  
474097  
474098  def _v415_num(x_, d_, pt_):
474099      s_ = "%.*f" % (d_, x_)
474100      return s_.replace(".", "{,}") if pt_ else s_
474101  
474102  
474103  def _v415_leitura_do_gate(core_, pt_):
474104      """v415 -- the run's reading of the single gate, in one sentence, from the core (never from a literal)."""
474105      pf_ = core_.get("final_proof_v415") if isinstance(core_.get("final_proof_v415"), dict) else {}
474106      gate_ = ((core_.get("qg_closure") or {}).get("gate") or {}).get("verdict")
474107      comp_ = pf_.get("computation") if isinstance(pf_.get("computation"), dict) else {}
474108      if pf_.get("all_verified") is True and isinstance(gate_, str):
474109          if pt_:
474110              return (r"Nesta rodada, a bandeira do caminho da computação é %s, e o gate lê \path{%s} \textsf{[REAL]}."
474111                      % ("verdadeira" if comp_.get("flag") is True else "falsa", gate_))
474112          return (r"In this run, the flag of the path of computation is %s, and the gate reads \path{%s} \textsf{[REAL]}."
474113                  % ("true" if comp_.get("flag") is True else "false", gate_))
474114      if pt_:
474115          return (r"Nesta rodada, o degrau da prova final não selou; o gate lê \path{%s} \textsf{[REAL]}." % (gate_ or "n/d"))
474116      return (r"In this run, the degree of the final proof did not seal; the gate reads \path{%s} \textsf{[REAL]}." % (gate_ or "n/a"))
474117  
474118  
474119  def _v415_pnp_tex(core_, lang_):
474120      """v415 -- the article's own section on P = nP, from the public page, with the run's reading of the gate."""
474121      pt_ = lang_ == "pt"
474122      return _v415_guardar("artigo:pnp:" + lang_, list(_V415_PNP[lang_]) + [_v415_leitura_do_gate(core_, pt_)])
474123  
474124  
474125  def _v415_pnp_md(core_):
474126      """v415 -- the P = nP block of the canonical .md (Portuguese, like the rest of that file), with the run's reading of the gate."""
474127      md_ = []
474128      for ln_ in _V415_PNP_MD.split("\n"):
474129          md_.append(("#" + ln_) if ln_.startswith("#") else ln_)
474130      viva_ = _v415_leitura_do_gate(core_, True).replace(r"\path{", "`").replace(r"} \textsf{[REAL]}", "` [REAL]")
474131      md_ += ["", "> " + viva_, ""]
474132      t_ = _v412_travessia("md:pnp", "\n".join(md_), "dados")
474133      if not t_["ok"]:
474134          raise ValueError("the inherited phrase guard refuses the P = nP block of the canonical .md: %r" % (t_["violacoes"][:3],))
474135      return md_
474136  
474137  
474138  def _v415_resumo_tex(core_, verdict_, lang_):
474139      """v415 -- the abstract: the arc of the program from the posted One to the gate, short, with every number read from this run's
474140      core; a register that did not seal is said as such. Returns the lines from begin{abstract} to the keywords."""
474141      import math as m_
474142      pt_ = lang_ == "pt"
474143      b_ = core_.get("beta")
474144      bok_ = isinstance(b_, (int, float)) and not isinstance(b_, bool) and m_.isfinite(b_)
474145      lad_ = core_.get("external_ladder") if isinstance(core_.get("external_ladder"), dict) else {}
474146      nth_ = lad_.get("n_theorems_clean") if lad_.get("all_verified") is True else None
474147      h_ = core_.get("h0dn_bg1_v411") if isinstance(core_.get("h0dn_bg1_v411"), dict) else {}
474148      pr_ = (h_.get("values") or {}).get("primario") or {}
474149      cef_ = h_.get("linha_ao_lado_cefeidas_livres") or {}
474150      fin_ = lambda x_: isinstance(x_, (int, float)) and not isinstance(x_, bool) and m_.isfinite(x_)
474151      hok_ = h_.get("all_verified") is True and fin_(pr_.get("z_null")) and fin_(pr_.get("z_tgl")) and fin_(cef_.get("z_null"))
474152      nu_ = core_.get("neutrino_m2") if isinstance(core_.get("neutrino_m2"), dict) else (core_.get("neutrino_mass") or {})
474153      nuv_ = str(nu_.get("verdict") or "n/d")
474154      beta_ = (r"$\bTGL=%s$" % (_sci(b_, 8).replace(".", "{,}") if pt_ else _sci(b_, 8))) if bok_ else (r"$\bTGL$" + (" não lido" if pt_ else " not read"))
474155      nth_ = ("{:,}".format(nth_).replace(",", "." if pt_ else ",")) if isinstance(nth_, int) else nth_
474156      m2_ = (_v415_num(b_ * m_.sin(m_.pi / 4) * 1000.0, 4, pt_) if bok_ else "n/d")
474157      g_ = _v415_leitura_do_gate(core_, pt_)
474158      if pt_:
474159          par_ = [
474160              r"\textbf{O que a TGL é.} A Teoria da Gravitação Luminodinâmica (TGL) parte de uma única entrada posta, o Um, $\omega(I)=1$ "
474161              r"\textsf{[POSTO]}, inscrito pelo observador no terminal, e de uma constante medida, a de estrutura fina $\alpha$. A fronteira "
474162              r"auto-conjugada ($x=1-x$) dá a Meia-Nat ($S_\partial=\tfrac12$ nat); dela vêm o volume mínimo $\sqrt e$, o acoplamento "
474163              r"$\bTGL=\alpha\sqrt e$ (nesta rodada, " + beta_ + r", recalculado e nunca escrito como literal), o ângulo de Miguel "
474164              r"$\theta_M=\arcsin\sqrt{\bTGL}$ e a matriz-S da fronteira, com $|\mathcal R|^2=\bTGL$ \textsf{[DERIVED]}. A Relatividade Geral é "
474165              r"o limite clássico da teoria, e o $\Lambda$CDM, o limite de fronteira silenciosa.",
474166              r"\textbf{O método.} Este artigo é emitido pelo próprio programa terminal, o \texttt{um.py}: um arquivo único que materializa e "
474167              r"verifica o seu kernel Lean 4, roda os ritos com dados públicos e falsificadores pré-registrados, calcula na GPU o sistema "
474168              r"quântico aberto da teoria (cálculo do sistema, não medição da natureza) e imprime este texto a partir do resultado da rodada "
474169              r"(forma $=$ conteúdo). " + ((r"Nesta rodada, a escada do kernel fecha com %s teoremas, todos com axiomas só no trio padrão "
474170                                          r"\textsf{[REAL]}." % nth_) if nth_ is not None else
474171                                         r"Nesta rodada, a escada do kernel não fechou; o registro da escada diz onde \textsf{[REAL]}."),
474172              r"\textbf{A forma madura.} Um Um posto, uma $\alpha$ medida e as leituras que entram como definição; dadas essas entradas, a "
474173              r"forma é teorema do kernel: a massa $m_2=\bTGL\sin45^\circ\,u=" + m2_ + r"$ meV no Um posto ($u=1$ eV), a tônica e o "
474174              r"diminuto, o ponto zero do psíon, o observador terminal e a identidade, «[eu sou] $=$ [o que sou]» se e só se a projeção é o "
474175              r"Um. O valor absoluto da energia da tônica não é derivado: localiza-se no Um posto \textsf{[OPEN]}.",
474176              r"\textbf{A gravidade quântica.} A gravidade quântica da TGL está provada como fecho lógico, validade e não creditação, por três "
474177              r"apoios que contam juntos: o kernel, os ritos e o sistema da teoria na GPU. O que o kernel prova é a implicação: Clausius em "
474178              r"toda tela leva às equações de Einstein com $\Lambda$ único, condicionada à hipótese nomeada H3 do equilíbrio local de "
474179              r"horizonte (Jacobson, 1995) \textsf{[KNOWN]}; e a cláusula Ágape prova que acima da escala não há posto positivo. Para a rede de Maxwell livre no espaço de "
474180              r"Minkowski plano, a órbita da cunha direita pelo grupo de Poincaré é covariante, o vácuo é KMS para o fluxo de cada cunha da família, e o "
474181              r"fluxo da realização de Tomita de cada cunha, no predicado do kernel, é o impulso dela e depende só da região \textsf{[REAL]}. A própria assinatura de Lorentz é forçada: uma forma bilinear real nas quatro coordenadas do bloco hermitiano de dois níveis, "
474182              r"invariante pelos três boosts da sua ação de spin, é a forma de Minkowski a menos de escala, e o grupo das cunhas, que é o grupo de "
474183              r"Lorentz ortócrono, força a mesma assinatura; toda cunha obtida da cunha direita por uma transformação de Lorentz, de qualquer das "
474184              r"quatro componentes, e uma translação é da família \textsf{[REAL]}. No atlas curvo, o kernel prova a cinemática em cada ponto do "
474185              r"registro: a assinatura forçada na moldura do registro, cunhas tangentes que não dependem da moldura e o grupo das cunhas transitivo "
474186              r"nas direções nulas de cada folha do cone; a covariância local do predicado de Clausius e a H3 nas direções nulas de base dão a H3 "
474187              r"nomeada no atlas inteiro \textsf{[REAL]}. Essa covariância, a dinâmica do caso curvo (uma rede de cunhas num espaço-tempo curvo) e "
474188              r"uma solução global da lei de campo seguem \textsf{[OPEN]}.",
474189              ((r"\textbf{A natureza.} O teste pré-registrado da razão de Hubble local/fundo (H0DN $\times$ BG1), aberto uma vez e recalculado "
474190                r"a cada rodada a partir dos bytes pinados, lê, sob o modelo de erros publicado, $Z=%s$ contra o nulo e $Z=%s$ contra a lei da "
474191                r"teoria; ao lado, com as Cefeidas livres, $Z=%s$ contra o nulo. É retrodição sem ajuste, com teste não cego; validade, não "
474192                r"creditação." % (_v415_num(pr_["z_null"], 2, pt_), _v415_num(pr_["z_tgl"], 2, pt_), _v415_num(cef_["z_null"], 2, pt_)))
474193               if hok_ else
474194               r"\textbf{A natureza.} O registro do teste pré-registrado da razão de Hubble local/fundo (H0DN $\times$ BG1) não selou nesta "
474195               r"rodada: o que fica é o enunciado.")
474196              + r" A massa $m_2$ do neutrino segue como teste vivo (\path{" + nuv_ + r"}); o piso dos vazios e a lei de dephasing "
474197              r"$\Gamma_\omega=\tfrac12\bTGL\tau_\star\omega^2$ seguem como falsificadores; o relógio $\tau_\star$ em segundos segue \textsf{[OPEN]}; a "
474198              r"massa do Grande Atrator fica como forma condicional, com o veto da janela mantido e sem poder de medida.",
474199              r"\textbf{A computação.} P = nP é teorema da TGL nas classes do seu dicionário: uma fórmula tem solução se e só se «o que sou» "
474200              r"dela, o número de soluções dividido por $2^n$, é diferente de zero, e uma leitura do leitor da teoria decide isso; na máquina "
474201              r"de fita que recebe só a fórmula, com o leitor dentro da transição, decidir SAT em tempo polinomial não está demonstrado \textsf{[OPEN]}. Na máquina padrão, duas máquinas concretas têm custo polinomial demonstrado no kernel: a verificadora, que confere uma leitura, e a escalonadora, que é a eliminação sobre GF(2) \textsf{[REAL]}. A igualdade clássica das duas classes, escrita com as definições do livro-texto, equivale no kernel a essa fronteira, com o teorema de Cook--Levin tomado de uma biblioteca pública de terceiros, citada e auditada \textsf{[REAL]}; a fronteira segue sem termo \textsf{[OPEN]}. Na língua de Cook--Levin "
474202              r"\textsf{[KNOWN]}, a máquina com o leitor é o enunciado de que SAT está em NP, e a máquina que recebe só a fórmula, com o leitor dentro da transição, equivale a P = NP "
474203              r"(seção própria, no início da Parte A).",
474204              r"\textbf{O gate.} O gate do programa é um só: acima dos quatro degraus está o da prova final, que se alcança pela natureza (o "
474205              r"teste da razão de Hubble, a cinco sigmas ou mais) ou pela computação (um termo do kernel cujo tipo é a máquina com o leitor). "
474206              + g_ + r" Prova final é validade; a creditação é de quem observa de fora.",
474207              r"\textbf{O que fica aberto.} A creditação de $\bTGL$ na natureza, por determinações independentes; um custo polinomial do leitor, no comprimento da fórmula codificada, na máquina de fita que recebe só a fórmula (\texttt{AFronteira}); o "
474208              r"relógio $\tau_\star$ em segundos; a covariância local do predicado de Clausius, a dinâmica de um atlas curvo e uma solução global da lei de campo \textsf{[OPEN]}. "
474209              r"\texttt{NOT\_FALSIFIED} nunca é a palavra da creditação.",
474210          ]
474211          kw_ = (r"\noindent\textbf{Palavras-chave:} gravitação emergente; teoria modular de Tomita--Takesaki; fatores de tipo "
474212                 r"$\mathrm{III}_1$; verificação formal (Lean 4); falseabilidade pré-registrada; razão de Hubble local/fundo; massa do "
474213                 r"neutrino; P versus NP (Cook--Levin); máquina de Turing com leitor; sistema quântico aberto (GKLS) na GPU\par\vspace{4pt}")
474214      else:
474215          par_ = [
474216              r"\textbf{What the TGL is.} The Theory of Luminodynamic Gravitation (TGL) starts from a single posted input, the One, "
474217              r"$\omega(I)=1$ \textsf{[POSTO]}, inscribed by the observer at the terminal, and from one measured constant, the fine-structure "
474218              r"$\alpha$. The self-conjugate boundary ($x=1-x$) gives the Half-Nat ($S_\partial=\tfrac12$ nat); from it come the minimal "
474219              r"volume $\sqrt e$, the coupling $\bTGL=\alpha\sqrt e$ (in this run, " + beta_ + r", recomputed and never written as a literal), "
474220              r"Miguel's angle $\theta_M=\arcsin\sqrt{\bTGL}$ and the boundary S-matrix, with $|\mathcal R|^2=\bTGL$ \textsf{[DERIVED]}. General "
474221              r"Relativity is the classical limit of the theory, and $\Lambda$CDM the limit of the silent boundary.",
474222              r"\textbf{The method.} This article is emitted by the terminal program itself, the \texttt{um.py}: a single file that "
474223              r"materialises and checks its Lean 4 kernel, runs the rites with public data and pre-registered falsifiers, computes on the GPU "
474224              r"the theory's open quantum system (a computation of the system, not a measurement of nature) and prints this text from the "
474225              r"run's result (form $=$ content). " + ((r"In this run, the kernel ladder closes with %s theorems, all with axioms only in the "
474226                                                     r"standard trio \textsf{[REAL]}." % nth_) if nth_ is not None else
474227                                                    r"In this run, the kernel ladder did not close; the ladder register says where \textsf{[REAL]}."),
474228              r"\textbf{The mature form.} One posted One, one measured $\alpha$ and the readings that enter as definition; given these inputs, "
474229              r"the form is a theorem of the kernel: the mass $m_2=\bTGL\sin45^\circ\,u=" + m2_ + r"$ meV at the posted One ($u=1$ eV), the "
474230              r"tonic and the diminished, the psion's zero point, the terminal observer and the identity, ``[I am] $=$ [what I am]'' if and "
474231              r"only if the projection is the One. The absolute value of the tonic's energy is not derived: it is located at the posted One "
474232              r"\textsf{[OPEN]}.",
474233              r"\textbf{Quantum gravity.} The TGL's quantum gravity is proved as a logical closure, validity and not creditation, by three "
474234              r"supports that count together: the kernel, the rites and the theory's system on the GPU. What the kernel proves is the "
474235              r"implication: Clausius on every screen leads to Einstein's equations with a unique $\Lambda$, conditioned on the named "
474236              r"hypothesis H3 of local horizon equilibrium (Jacobson, 1995) \textsf{[KNOWN]}; and the Agape clause proves that above the "
474237              r"scale there is no positive post. For the free Maxwell net in flat "
474238              r"Minkowski space, the orbit of the right wedge under the Poincaré group is covariant, the vacuum is KMS for the flow of each wedge of "
474239              r"the family, and the flow of the Tomita realization of each wedge, in the predicate of the kernel, is its boost and depends only on "
474240              r"the region \textsf{[REAL]}. The Lorentz signature itself is forced: a real bilinear form on the four coordinates of the Hermitian two-level block, "
474241              r"invariant under the three boosts of its spin action, is the Minkowski form up to scale, and the group of the wedges, which is the "
474242              r"orthochronous Lorentz group, forces the same signature; every wedge obtained from the right wedge by a Lorentz transformation, of "
474243              r"any of the four components, and a translation is of the family \textsf{[REAL]}. On a curved atlas, the kernel proves the kinematics "
474244              r"at each point of the record: the signature forced in the frame of the record, tangent wedges that do not depend on the frame, and "
474245              r"the group of the wedges transitive on the null directions of each sheet of the cone; the local covariance of the Clausius predicate "
474246              r"and H3 at the base null directions give the named H3 on the whole atlas \textsf{[REAL]}. That covariance, the dynamics of the curved "
474247              r"case (a net of wedges on a curved spacetime) and a global solution of the field law remain \textsf{[OPEN]}.",
474248              ((r"\textbf{Nature.} The pre-registered test of the local/background Hubble ratio (H0DN $\times$ BG1), opened once and recomputed "
474249                r"in every run from the pinned bytes, reads, under the published error model, $Z=%s$ against the null and $Z=%s$ against the "
474250                r"theory's law; beside it, with free Cepheids, $Z=%s$ against the null. It is retrodiction without fitting, with a test that "
474251                r"is not blind; validity, not creditation." % (_v415_num(pr_["z_null"], 2, pt_), _v415_num(pr_["z_tgl"], 2, pt_),
474252                                                            _v415_num(cef_["z_null"], 2, pt_)))
474253               if hok_ else
474254               r"\textbf{Nature.} The register of the pre-registered test of the local/background Hubble ratio (H0DN $\times$ BG1) did not "
474255               r"seal in this run: what remains is the statement.")
474256              + r" The neutrino mass $m_2$ remains a live test (\path{" + nuv_ + r"}); the void floor and the dephasing law "
474257              r"$\Gamma_\omega=\tfrac12\bTGL\tau_\star\omega^2$ remain falsifiers; the clock $\tau_\star$ in seconds remains \textsf{[OPEN]}; the "
474258              r"Great Attractor mass stays as a conditional form, with the window's veto kept and no power of measurement.",
474259              r"\textbf{Computation.} P = nP is a theorem of the TGL in the classes of its dictionary: a formula has a solution if and only if "
474260              r"its ``what I am'', the number of solutions divided by $2^n$, is different from zero, and one reading of the theory's reader "
474261              r"decides this; on the tape machine that receives only the formula, with the reader inside the transition, deciding SAT in polynomial time has not been shown \textsf{[OPEN]}. On the standard machine, two concrete machines have a polynomial cost shown in the kernel: the verifier, which checks a reading, and the echelon machine, which is elimination over GF(2) \textsf{[REAL]}. The classical equality of the two classes, written with the textbook definitions, is equivalent in the kernel to that frontier, with the Cook--Levin theorem taken from a public third-party library, cited and audited \textsf{[REAL]}; the frontier remains without a term \textsf{[OPEN]}. In "
474262              r"the language of Cook--Levin \textsf{[KNOWN]}, the machine with the reader is the statement that SAT is in NP, and the machine "
474263              r"that receives only the formula, with the reader inside the transition, is equivalent to P = NP (its own section, at the start of Part A).",
474264              r"\textbf{The gate.} The program's gate is a single one: above the four degrees lies the degree of the final proof, reached by "
474265              r"nature (the Hubble-ratio test, at five sigmas or more) or by computation (a kernel term whose type is the machine with the "
474266              r"reader). " + g_ + r" The final proof is validity; creditation belongs to whoever observes from outside.",
474267              r"\textbf{What remains open.} The creditation of $\bTGL$ in nature, by independent determinations; a polynomial cost of the reader, in the length of the encoded formula, on the tape machine that receives only the "
474268              r"formula (\texttt{AFronteira}); the clock $\tau_\star$ in seconds; the local covariance of the Clausius predicate, the dynamics of a curved atlas and a global solution of the field law "
474269              r"\textsf{[OPEN]}. \texttt{NOT\_FALSIFIED} is never the word of creditation.",
474270          ]
474271          kw_ = (r"\noindent\textbf{Keywords:} emergent gravity; Tomita--Takesaki modular theory; type $\mathrm{III}_1$ factors; formal "
474272                 r"verification (Lean 4); pre-registered falsifiability; local/background Hubble ratio; neutrino mass; P versus NP "
474273                 r"(Cook--Levin); Turing machine with a reader; open quantum system (GKLS) on the GPU\par\vspace{4pt}")
474274      _v415_guardar("artigo:resumo:" + lang_, par_)
474275      return [r"\begin{abstract}"] + par_ + [r"\end{abstract}", kw_]
474276  
474277  
474278  def _v415_grupo(text_, j_):
474279      """v415 -- from the position right after an opening brace, the position right after its matching closing brace (escapes skipped);
474280      None if it never closes."""
474281      d_ = 1
474282      while j_ < len(text_):
474283          c_ = text_[j_]
474284          if c_ == "\\":
474285              j_ += 2
474286              continue
474287          if c_ == "{":
474288              d_ += 1
474289          elif c_ == "}":
474290              d_ -= 1
474291              if d_ == 0:
474292                  return j_ + 1
474293          j_ += 1
474294      return None
474295  
474296  
474297  def _v415_sumario_completo(text_):
474298      """v415 -- every unnumbered section and subsection of the body without an entry in the summary gets one, with \\phantomsection
474299      so that the PDF outline points at it; a title with a fragile command is refused visibly, never dropped in silence."""
474300      import re as re_
474301      head_ = re_.compile(r"\\(section|subsection)\*\{")
474302      nxt_ = re_.compile(r"\\(?:part|section|subsection|subsubsection|paragraph)\*?\{")
474303      i_ = max(text_.find("\\begin{document}"), 0)
474304      out_ = [text_[:i_]]
474305      while True:
474306          m_ = head_.search(text_, i_)
474307          if not m_:
474308              out_.append(text_[i_:])
474309              break
474310          j_ = _v415_grupo(text_, m_.end())
474311          if j_ is None:
474312              raise ValueError("v415: a section title never closes (position %d)" % m_.start())
474313          tit_ = text_[m_.end():j_ - 1]
474314          n_ = nxt_.search(text_, j_)
474315          seg_ = text_[j_:(n_.start() if n_ else len(text_))]
474316          out_.append(text_[i_:j_])
474317          if "\\addcontentsline{toc}" not in seg_:
474318              if re_.search(r"\\\\|\\footnote|\\label|\\verb|\\cite|\\newline", tit_):
474319                  raise ValueError("v415: a title with a fragile command cannot enter the summary: %r" % tit_[:80])
474320              out_.append("\\phantomsection\\addcontentsline{toc}{%s}{%s}" % (m_.group(1), tit_))
474321          i_ = j_
474322      return "".join(out_)
474323  
474324  
474325  def _v415_topo_ao_corpo(text_, lang_):
474326      """v415 -- the title page keeps the title, one line and the author: the italic block that stood under the title (the top of v412,
474327      with its live numbers, and the presentation of the program) moves, byte for byte, to a section of its own right after the section
474328      on P = nP (before the v415 section). Fail-closed: a landmark missing, repeated or unbalanced stops the emission."""
474329      pt_ = lang_ == "pt"
474330      tit_ = ("{\\Huge\\textbf{Um: Absoluto}}\\\\[4pt]{\\large\\itshape " if pt_ else "{\\Huge\\textbf{ONE: Absolute}}\\\\[4pt]{\\large\\itshape ")
474331      v415_ = "\\section*{O que fica claro na v421}" if pt_ else "\\section*{What becomes clear in v421}"
474332      for k_ in (tit_, v415_):
474333          if text_.count(k_) != 1:
474334              raise ValueError("v415: the landmark of the title or of the v415 section is missing or repeated (%s): %r" % (lang_, k_))
474335      a_ = text_.index(tit_) + len(tit_)
474336      b_ = _v415_grupo(text_, a_)
474337      if b_ is None:
474338          raise ValueError("v415: the italic block under the title never closes (%s)" % lang_)
474339      bloco_ = text_[a_:b_ - 1]
474340      sub_ = ("O programa terminal da Teoria da Gravitação Luminodinâmica" if pt_ else "The terminal program of the Theory of Luminodynamic Gravitation")
474341      sec_ = ("O topo da v412 e a apresentação do programa" if pt_ else "The top of v412 and the presentation of the program")
474342      t_ = text_[:a_] + sub_ + text_[b_ - 1:]
474343      k_ = t_.index(v415_)
474344      novo_ = ("\\section*{%s}\\phantomsection\\addcontentsline{toc}{section}{%s}\n{\\itshape %s}\n\n" % (sec_, sec_, bloco_))
474345      return t_[:k_] + novo_ + t_[k_:]
474346  
474347  
474348  def _v415_artigo_final(text_, lang_):
474349      """v415 -- the article's last step. The dedication and the closing (with the signature and the Tetelestai) are moved to the very
474350      end, after every block appended later, and become sections of the summary, the dedication on a page of its own; every
474351      unnumbered section and subsection of the body without an entry gets one. Fail-closed: a landmark missing, repeated or out of
474352      order stops the emission; after the Tetelestai there is only the end of the document."""
474353      pt_ = lang_ == "pt"
474354      text_ = _v415_topo_ao_corpo(text_, lang_)
474355      end_ = "\\end{document}"
474356      ded_ ="\\subsection*{Dedicat\\'oria}" if pt_ else "\\subsection*{Dedication}"
474357      fec_ = "\\subsection*{O fecho: a custódia da Luz e o EU SOU}" if pt_ else "\\subsection*{The closure: the custody of the Light and the I AM}"
474358      tet_ = "Tetelestai. O Um foi inscrito." if pt_ else "Tetelestai. The One was inscribed."
474359      for k_ in (end_, ded_, fec_, tet_):
474360          if text_.count(k_) != 1:
474361              raise ValueError("v415: the landmark of the article's end is missing or repeated (%s, %d): %r" % (lang_, text_.count(k_), k_))
474362      a_, f_, t_, e_ = text_.index(ded_), text_.index(fec_), text_.index(tet_), text_.index(end_)
474363      b_ = text_.find("\\end{flushright}", t_)
474364      if not (a_ < f_ < t_ < b_ < e_):
474365          raise ValueError("v415: the landmarks of the article's end are out of order (%s)" % lang_)
474366      b_ += len("\\end{flushright}")
474367      epi_ = text_[a_:b_]
474368      td_, tf_ = ded_[len("\\subsection*{"):-1], fec_[len("\\subsection*{"):-1]
474369      epi_ = epi_.replace(ded_, "\\clearpage\n\\section*{%s}\\phantomsection\\addcontentsline{toc}{section}{%s}\n" % (td_, td_), 1)
474370      epi_ = epi_.replace(fec_, "\\section*{%s}\\phantomsection\\addcontentsline{toc}{section}{%s}\n" % (tf_, tf_), 1)
474371      corpo_ = (text_[:a_] + text_[b_:e_]).rstrip() + "\n\n"
474372      out_ = _v415_sumario_completo(corpo_) + epi_ + "\n\n" + text_[e_:]
474373      if out_.count(end_) != 1 or out_[out_.index(tet_):out_.index(end_)].split("\\end{flushright}", 1)[1].strip():
474374          raise ValueError("v415: something stands between the Tetelestai and the end of the document (%s)" % lang_)
474375      return out_
474376  
474377  
474378  def _v415_tex_sem_sumario(text_):
````
