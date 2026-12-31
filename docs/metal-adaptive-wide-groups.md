# Wide decode groups and feedback

- Atomic hot group acquisition gets all already-cached matrix references
  under one dispatcher lock; cold uploads keep the original path.
- Qwen4 QSA combines indexer K/Q plus attention Q/K/V with the same exact
  input into one resident Metal command for decode and two-position
  verification. Long prefill retains the multivec path. PLE K/V also
  share a command for single positions. Refusal falls back to the original
  paths; the existing grouped numerical checks remain in force.
- Opt-in shared budget credit is bounded by 768 MiB, a third of current
  overlap and a quarter of headroom above the memory reserve. It grows by
  128 MiB at a time only while eviction count grows and shrinks immediately
  on the next pressure sample. Explicit budgets remain unchanged.
- Learned horizon precision adjusts the candidate budget from 3 to 8
  without changing actual router choices. Batch quality cannot expand
  decode breadth. Existing persisted observations survive restart.
- Exact greedy speculation extends consensus to at most four historical
  tokens and uses actual verification cost per committed token to select
  mature draft sizes. Stochastic sampling is unchanged. The full model
  still verifies every proposed continuation.

Counters: atomic_hot_groups, qsa_wide_groups, ple_pair_groups.
Disable individually with LIGHTLLAMA_METAL_ATOMIC_HOT_GROUP=0,
LIGHTLLAMA_METAL_QSA_WIDE=0, LIGHTLLAMA_METAL_PLE_PAIR=0, and
LIGHTLLAMA_SPEC_LENGTH_LEARNING=0. Compare identical warm prompts,
agent turns and token identity on real M1 hardware.
