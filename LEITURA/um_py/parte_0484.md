<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v420 -->
# `um.py` — edição de leitura, parte 484 de 484 · reading edition, part 484 of 484

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 74.491.824 bytes, sha256 `7ff19b347d9aac2bd0edb51dc1ed797f469e620cc3ffef95fb49a9b7f693eca5` (selo v420)
- esta parte · this part: linhas 435.086 a 435.144 do um.py; bytes [74487362, 74491824) da fonte (o original exato desta faixa: `curl -L -r 74487362-74491823 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: —
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0483.md · seguinte · next: — · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0484.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
435086      # v321: o selo registra se a rodada reaproveitou checkpoints (versao intermediaria) ou nao (versao final)
435087      try:
435088          _sp = _v414_seal_tmp()
435089          if os.path.exists(_sp):
435090              with open(_sp, "r", encoding="utf-8") as _fh:
435091                  _seal = json.load(_fh)
435092              _n_reused = sum(1 for _r in _RITE_CKPT_LOG if _r.get("reused"))
435093              _seal["rite_checkpoints"] = {"switch_on": bool(_RITE_CKPT_ON), "reused": _n_reused,
435094                                           "computed_and_saved": len(_RITE_CKPT_LOG) - _n_reused, "log": _RITE_CKPT_LOG,
435095                                           "reading": ("RODADA_INTERMEDIARIA__%d_RITOS_REAPROVEITADOS__A_VERSAO_FINAL_RODA_SEM_A_CHAVE" % _n_reused
435096                                                       if _n_reused else "RODADA_COMPLETA__NENHUM_RITO_REAPROVEITADO")}
435097              with open(_sp, "w", encoding="utf-8") as _fh:
435098                  json.dump(_seal, _fh, indent=2)
435099              print("[selo] rite_checkpoints: chave %s ; reaproveitados %d ; calculados+gravados %d" % (
435100                  "LIGADA" if _RITE_CKPT_ON else "desligada", _n_reused, len(_RITE_CKPT_LOG) - _n_reused))
435101      except Exception as _e:
435102          print("[selo] AVISO: nao consegui registrar rite_checkpoints no selo: %r" % _e)
435103      # v333: a DEFINICAO TIPADA DO COLAPSO entra no selo, conferida termo a termo no relatorio de axiomas (fail-closed)
435104      try:
435105          _sp = _v414_seal_tmp(); _rp = os.path.join(OUT, "um_absoluto.json")
435106          if os.path.exists(_sp) and os.path.exists(_rp):
435107              with open(_rp, "r", encoding="utf-8") as _fh:
435108                  _axr = ((json.load(_fh).get("core") or {}).get("kernel_formalization") or {}).get("axiom_report") or {}
435109              _rec = TGL_COLLAPSE_DEFINITION.seal_record(_axr)
435110              with open(_sp, "r", encoding="utf-8") as _fh:
435111                  _seal = json.load(_fh)
435112              _seal["collapse_definition"] = _rec
435113              # v343: a correspondencia tipada colapso <-> salto do eco [ONTO], conferida contra o mesmo relatorio de axiomas
435114              try:
435115                  with open(_rp, "r", encoding="utf-8") as _fh:
435116                      _core_v343 = (json.load(_fh).get("core") or {})
435117                  _dl = {"MAY": ((_core_v343.get("gw_echo_rite") or {}).get("delay_in_ringdown_periods") or 0.7468),
435118                         "KMS": ((_core_v343.get("gw_echo_kms_rite") or {}).get("delay_in_ringdown_periods") or 2.528)}
435119                  _cec = TGL_COLLAPSE_ECHO_CORRESPONDENCE.seal_record(_axr, SEALED_CODATA_ALPHA * math.sqrt(math.e), delays=_dl)
435120                  _seal["collapse_echo_correspondence"] = _cec
435121                  print("[selo] correspondencia colapso<->salto: %s ; clausulas %d/%d com todos os termos no kernel ; |F-1| MAY %.3f KMS %.3f" % (
435122                      _cec["reading"], sum(1 for _r in _cec["rows"] if _r["all_terms_in_kernel"]), len(_cec["rows"]),
435123                      _cec["jump_factor"]["MAY"]["abs_F_minus_1"], _cec["jump_factor"]["KMS"]["abs_F_minus_1"]))
435124              except Exception as _e2:
435125                  print("[selo] AVISO: nao consegui registrar collapse_echo_correspondence no selo: %r" % _e2)
435126              with open(_sp, "w", encoding="utf-8") as _fh:
435127                  json.dump(_seal, _fh, indent=2)
435128              print("[selo] colapso tipado: %s ; clausulas %d/%d no kernel com o trio ; custo %s ; reflexo fisico %s" % (
435129                  _rec["reading"], sum(1 for _r in _rec["clauses"] if _r["in_kernel"] and _r["axioms_in_trio"]),
435130                  len(_rec["clauses"]), _rec["cost_payment_status"], _rec["external_reflection_status"]))
435131      except Exception as _e:
435132          print("[selo] AVISO: nao consegui registrar collapse_definition no selo: %r" % _e)
435133      try:   # v399: a segunda testemunha do um.py, do core e do selo FINAIS, em um_absoluto_selo_acom.json (o SHA-256 ao lado); depois da ULTIMA escrita do selo; desde a v414 o selo so' e' exposto se as duas testemunhas conferem
435134          selo_acom_sidecar_v399()
435135      except Exception as _e399c:
435136          print("[selo_acom] AVISO: nao consegui escrever o sidecar: %r" % (_e399c,))
435137      if not (os.path.exists(_v414_seal_tmp()) and _v414_expose_seal(_st)):   # v414: sem selo exposto, a rodada nao termina com zero
435138          print("[v414] nenhum selo exposto nesta rodada")
435139          raise SystemExit(3 if _st == "FAIL_CLOSED_SELFTEST_FAILED" else 5)
435140  
435141  if __name__ == "__main__":
435142      _unified_main()
435143  
435144  # fim do modulo Um: Grande Atrator
````
