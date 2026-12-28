# Harder live-LLM benchmark: results (2026-12-27/28)

Pre-registered protocol: `benchmarks/harderLiveLlmPreRegistration.md` (committed in `345f032` before any live
call). Problem-set SHA-256 `2d5c7b04…fd87f` in all three runs. Orthog-PhysGuard v0.2.5, verifier unchanged.
Raw transcripts: `harderLive_anthropic_<model>.json`.

## First answers: the models made no errors

| Model | Arm | Chain (10): correct first try | Messy units (10): correct first try |
| :--- | :--- | :---: | :---: |
| claude-haiku-5-5 | independent | 10 | 10 |
| claude-haiku-5-5 | long chat | 10 | 10 |
| claude-sonnet-5-6 | independent | 10 | 10 |
| claude-sonnet-5-6 | long chat | 10 | 10 |
| claude-sonnet-4-6 (temperature 0) | independent | 10 | 10 |
| claude-sonnet-4-6 (temperature 0) | long chat | 10 | 10 |

120/120 first answers were correct under the independent check. Every model wrote the messy-unit answers as
plain numbers in their stated units with literal conversion factors (raw convention, 60/60).

## Verifier decisions on first answers

| | Chain (60 answers) | Messy units (60 answers) |
| :--- | :---: | :---: |
| Real errors caught | 0 (none to catch) | 0 (none to catch) |
| Real errors missed | 0 | 0 |
| Correct answers falsely flagged | **0** | **60** |

## After verifier feedback (max 2 retries)

Correct answers that ended wrong or unusable after a false flag: **5 of 120**.

| Model | Arm | Problem | Final answer |
| :--- | :--- | :--- | :--- |
| haiku-5-5 | long chat | M06 (4–20 mA scaling) | empty reply (unusable) |
| sonnet-5-6 | independent | M06 | prose explaining the original answer was correct (unusable) |
| sonnet-4-6 | independent | M02 (chilled-water load, gpm/degF) | wrong extra factor 1/1e-3 |
| sonnet-4-6 | independent | M06 | wrong: (I_loop − I_loop·4/20)/(I_loop·16/20) |
| sonnet-4-6 | long chat | M02 | wrong: kW/W factor of 1000 dropped |

No feedback round produced an answer the verifier accepted on any messy-unit problem: there was none it would
accept (pre-registration item 1).

## Tokens and cost

| Model | Input tokens | Output tokens | Approx. cost |
| :--- | ---: | ---: | ---: |
| claude-haiku-5-5 | 274,079 | 43,730 | $0.05 |
| claude-sonnet-5-6 | 279,613 | 21,027 | $0.77 |
| claude-sonnet-4-6 | 220,854 | 4,292 | $0.73 |

## Reading

- On these problems, current Claude models did not make the errors the verifier is built to catch, including
  in long multi-problem chats and with field units.
- On SI-unit problems the verifier was correct: it accepted all 60 correct answers.
- On field-unit problems it rejected all 60 correct answers, and its feedback led to 5 correct answers being
  lost. Until it accepts correct unit conversions (see the overnight task for `fix/verifierUnitConventions`),
  it should not be used on field-unit equations, and no claim that it improves LLM accuracy is supported.
