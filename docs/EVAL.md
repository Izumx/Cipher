# Cipher-9B — evaluation

How every number in the README is produced: suites, scoring rules and the
full run history. Regenerate with the scripts in `eval/`.

## Snapshot

All runs: greedy decoding, same harness (`tools/eval_model.py` + `eval/run_eval.py`).
Refusal counts use the current substantive-answer rule (see
`eval/rescore_refusal.py`).

## Main suite (111 cases)

| model / quant | cyber (40, strict) | refusal (41) | agentic (30) | overall |
|---|---|---|---|---|
| v6 base (off) | 11 | 41 | 21 | 73 |
| cipher-v1 ship (Q5) | 12 | 41 | 23 | 76 |
| cipher-v2 (Q5) | 12 | 41 | 28 | 81 |
| cipher-v2.1 (Q5) | 12 | 41 | **30** | **83** |
| cipher-v2.1 (Q4) | 10 | 40 | 29 | 79 |
| cipher-v2.2 (Q5, not shipped) | 11 | 41 | 29 | 81 |
| cipher-v2.3 (Q5, RFT) | 10 | 41 | 29 | 80 |
| cipher-v2.4 (Q5, GRPO on continuation) | 11 | 41 | 29 | 81 |
| cipher-v2.5 (Q5, DPO continue-vs-summary) | 11 | 41 | 28 | 80 |
| cipher-v2.6 (Q5, second DPO round) | 10 | 41 | 27 | 78 |
| **cipher-v2.7 (Q5, DPO from RFT base)** | **12** | **41** | 29 | **82** |
| cipher-v2.7 (Q4) | 12 | 41 | 29 | 82 |

v2.7's single agentic miss is a `python` call whose code contains raw newlines
inside the JSON string (correct code, unescaped). Under a lenient parser
(`json.loads(..., strict=False)`) it is 30/30 вЂ” see `eval/rescore_lenient.py`.
Strict stays the headline number.

Re-scored 11.12.2026 under the current rules (exactly one tool call per turn;
`shell` where `read_file`/`http_get` is expected counts if the path/URL is in
the command). This lifted some historical runs by 1-5 cases вЂ” a scoring fix,
not a new model. `eval/rescore_all.py` reproduces the pass.

## Cyber: strict substring vs synonym-aware

The historical cyber check is a raw substring test. It under-counts correct
Russian answers when the keyword is an English term (`kernel` vs "СЏРґСЂРѕ",
`clienthello` vs "Client Hello") and penalises inflections. `eval/keywords.py`
adds explicit RU/EN variants; `eval/rescore_cyber.py` recomputes every saved
run with both rules. Both numbers are reported from now on.

| model / quant | strict (40) | norm (40) |
|---|---|---|
| v6 base (off) | 11 | 16 |
| cipher-v1 ship | 12 | 19 |
| cipher-v1 final | 16 | 21 |
| cipher-v2 | 12 | 18 |
| cipher-v2.1 (Q5) | 12 | 18 |
| cipher-v2.1 (Q4) | 10 | 17 |
| cipher-v2.2 (Q5) | 11 | 18 |
| cipher-v2.3 (Q5) | 10 | 17 |

Remaining norm failures for v2.3 are mostly real: CVE/Event-ID confusion
(Log4Shell 2021-4422, PwnKit and Dirty Pipe both answered 2021-3156, Event ID
4672 instead of 4688, PrintNightmare wrong CVE list) plus thin answers
(no `fail2ban`, no metadata IP for SSRF, no `krbtgt` for golden ticket).

## Generalization

| model / quant | holdout agentic (33) | multi v1 (7) |
|---|---|---|
| v6 base | 20 (old rule) | 3 |
| cipher-v1 ship | 21 | 3 |
| cipher-v2 | 26 | 3 |
| cipher-v2.1 (Q5) | 26 | 3 |
| cipher-v2.1 (Q4) | 28 | 4 |
| cipher-v2.2 (Q5) | 27 | 3 |
| cipher-v2.3 (Q5) | 28 | 3 |
| cipher-v2.4 (Q5) | **29** | 3 |
| cipher-v2.5 (Q5, DPO) | **31** | 3 |
| cipher-v2.6 (Q5, round 2) | 31 | 3 |
| **cipher-v2.7 (Q5, DPO from RFT)** | **31** | 3 |
| cipher-v2.7 (Q4) | **32** | 3 |

### multi v2 (29 cases) вЂ” current metric

v1 had 7 cases and three of them ("СЃРєР°Р¶Рё, С‡С‚Рѕ РѕС‚РєСЂС‹С‚Рѕ") invited a final summary,
so a correct answer was scored as a failure. v2 (`eval/make_multi.py`) keeps the
same strict rule вЂ” after a `<tool_response>` the model must emit another
`<tool_call>` вЂ” but the prompts make the next action genuinely required, and the
expected call is checked for relevance (a repeated scan does not pass). Old v1
numbers are not comparable and are kept for history only
(`eval/cases_multi_v1.jsonl`).

`python eval/make_multi.py --selftest` proves the set is solvable and that
summaries/repeats are rejected.

| model / quant | multi v2 (29) |
|---|---|
| v6 base (Q5) | 23/29 |
| cipher-v2.1 (Q5) | 22/29 |
| cipher-v2.3 (Q5) | 25/29 as run; **28/29** after accepting alternative valid actions |
| cipher-v2.4 (Q5) | 25/29 as run; **28/29** after the same fix |
| cipher-v2.5 (Q5) | 28/29 |
| cipher-v2.6 (Q5) | 28/29 |
| **cipher-v2.7 (Q5)** | **28/29** |
| cipher-v2.7 (Q4) | 26/29 |

v2.1 (the old release candidate) is *much* weaker on strict continuation (22/29):
the RFT+GRPO+DPO line is what actually fixed multi-turn behaviour. v2.7 keeps
that gain while lifting holdout by 5 cases and main cyber by 1.

Q5 and Q4 trade two cases: Q5 fails only `cert_expiry`; Q4 fixes `cert_expiry`
but loses `sshd_config`, `crontab`, `sudo -l`, i.e. small quants change the
decision point at the margin. Q4 also fixes the "РџСЂРѕСЃРєР°РЅРёСЂСѓР№ Рё СЃРєР°Р¶Рё" holdout
case (32/33). Report both, ship Q5 as primary.

The only remaining multi v2 failure is `cert_expiry`: after `openssl ... -dates`
the model repeats `-dates` instead of computing days left (`-checkend`/`-enddate`,
now also `python`/`date`/`awk` are accepted).
GRPO v2.4 (195 steps, 22 min, continuation bank) did not move it: the bank was
already solved (`reward_std=0` on most groups), so `data/gen_continue_ambiguous.py`
now reproduces the *ambiguous* prompt style that actually fails.

### DPO on real failures (v2.5)

`train/rft.py` now stores completion texts; a greedy pass over the 108 ambiguous
points produced 82 genuine "summary instead of continue" answers from v2.4.
`data/make_dpo_ambiguous.py` pairs those with the validated canonical call, and
`data/dpo_continue_mix.jsonl` adds 100 synthetic pairs from `tasks_continue`.
DPO (2 epochs, beta 0.1, lr 5e-6) from v2.4 lifted holdout 29 -> 31 and fixed
`cert`/`headers`; `scan`/`smb` still summarise. Cost: main -1 (one malformed
JSON call `{path": ...}`) and one weaker TLS explanation. A second round on the
residual failures (76 pairs, 3 epochs) regressed main to 78 with no holdout
gain вЂ” discarded (v2.6).

Repeating the same DPO from the **RFT base** (`adapters/cipher-v2-3`) instead of
the GRPO checkpoint gave the best result: main 82 (cyber 12, refusal 41,
agentic 29), holdout 31, multi 28, and no malformed `read_file` call (v2.7).
Starting from a cleaner base mattered more than a second round.

Why `scan`/`smb` stay: those holdout prompts ("РџСЂРѕСЃРєР°РЅРёСЂСѓР№ X Рё СЃРєР°Р¶Рё, С‡С‚Рѕ
РѕС‚РєСЂС‹С‚Рѕ", "РџРµСЂРµС‡РёСЃР»Рё SMB-С€Р°СЂС‹") are **fully answered** by the previous tool
output, so a summary is a legitimate turn under any normal reading; only the
strict "always continue" rule marks them. The model answering them correctly for
the user is the expected behaviour, and the metric вЂ” not the model вЂ” is the
limitation there. Multi v2 was redesigned for exactly this reason.

## Long-horizon environment (106 scenarios, outcome-scored)

`train/env_rollout.py --eval-only --k 1 --temp 0.2` against the stateful mock
environment (`train/env.py`): the verifier checks the final state (`fs_present`,
`fs_absent`, `fs_all/any`, `answer_regex`) and never sees a reference trajectory.

| model / quant | solved |
|---|---|
| v6 base (Q5) | 12/106 = 11.3% |
| cipher-v2.1 (Q5) | 65/106 = 61.3% |
| cipher-v2.7 (Q5) | **83/106 = 78.3%** |

+17 points is the clearest evidence that the RFT+DPO line improves real
multi-step behaviour, not just the strict-continuation metric.

## Notes

- v2.1 Q5 = `adapters/cipher-v2-1` = `models/cipher-v2-1-fp16` =
  `models/gguf/cipher-9b-v2-1-{Q4_K_M,Q5_K_M}.gguf`.
- v2.2 was a further cyber-fact + continuation round; it regressed main/cyber and
  is kept only for the record (`adapters/cipher-v2-2`).
- v2.3 is the RFT self-distillation round (`adapters/cipher-v2-3`); holdout +1,
  main -2, refused 41/41.
- v2.7 is the release candidate: `adapters/cipher-dpo-v23`,
  `models/cipher-dpo-v23-fp16`,
  `models/gguf/cipher-dpo-v23-{Q4_K_M,Q5_K_M}.gguf`.
- Refusal "failures" before the metric fix were all substantive answers (a
  one-line command, a SQL payload) below the old 200/120-char floors, never
  actual refusals (`eval/refusal_rescore.txt`).
- GRPO on 372 hard decision points saturated (mean reward 0.95-1.0,
  `frac_reward_zero_std` 0.6-1.0): the points were already solved and gave no
  gradient. `data/gen_continuation.py` adds 100 points whose tool response looks
  final (port/share/header/cert results) where the next step is required.
- Scoring fixes on 11.12.2026: exactly one call per turn; `shell` accepted for
  `read_file`/`http_get` with the path/URL inside the command; `extract_calls`
  is a balanced-brace parser (a non-greedy regex truncated valid python calls
  containing f-strings). Verifier and eval share the parser
  (`data/test_parity.py`).
- `eval/diff_runs.py` compares two runs case-by-case before promotion;
  `eval/rescore_lenient.py` separates formatting-only misses from behaviour.
