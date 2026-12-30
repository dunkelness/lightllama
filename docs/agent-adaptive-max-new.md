# Adaptive agent output budgets and transactional recovery

The M1 report showed a 2,048-token truncated tool call followed by five
1,024-token attempts, each taking roughly ten minutes, followed by a pause.
The cap was shrinking instead of adapting. Long prefill amplified each retry.

- Automatic action allowance is monotonic on unrecoverable truncation:
  512/2048 initial, up to 1024/4096, 8192, 16384, subject to context.
  Persisted task state retains the allowance across resume.
  An explicit LIGHTLLAMA_MAX_NEW still overrides it.
- Recovered source lines from a single incomplete Hermes or Qwen-Coder call
  may be saved to a private draft; append requires matching path and byte
  offset. No partial source is committed and no partial shell/edit executes.
  A completed explicit write_chunk commit still checks permission and original
  file fingerprint. If source cannot be recovered, re-ask with a larger cap.
- Preserve automatic thinking for new tasks, including visible reasoning.
  Optional LIGHTLLAMA_AGENT_ACTION_FIRST=1 prioritizes tool actions for explicit
  file mutations. Resumed or stalled tasks retain the existing action-first
  policy; /think on and explicit reasoning budgets keep their behavior.
- Exact simple directory-listing requests execute locally without model
  prefill. Other requests still use the agent. LIGHTLLAMA_AGENT_DIRECT_LIST=0
  restores inference for those phrases. Follow-ups across directory grants
  carry the previous actual user task when the phrase explicitly refers to it.
- Every agent step reports actual max_new and whether it is manual or auto.

Tests cover recovery in both formats, exact offsets and no partial commit,
budget growth and persistence, direct listing and existing verification gates.
Actual model behavior, token identity and Metal throughput require M1 tests.
No pruning, quantization changes, or approximation of expert decisions.
