# Week 4A · GRPO on local training fixtures

**Question.** Can eight independent attempts share a generation batch while each
training target keeps the exact prompt the agent saw? Two CPU checks exercise
different parts of the path. Neither measures Qwen3-4B policy quality.

## Reproduce the CPU checks

Use the [isolated TRL environment](grpo-compatibility.md#reproduce-the-two-probes)
and run from the repository root. The first script needs the [pinned tokenizer
files](sft-tokens.md#reproduce-on-cpu). The second builds a tiny random model,
tokenizer and LoRA adapter in memory. Both scripts work offline.

```bash
export PYTHONPATH=src HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
"$py" scripts/check_grpo_rollouts.py
"$py" scripts/check_grpo_step.py
```

With pytest in the isolated environment, run `"$py" -m pytest -q tests/test_grpo*.py`.
The original SFT environment can also run the rollout check. Its frozen dependency
versions remain unchanged.

### Tool histories and rewards

The [rollout check](../scripts/check_grpo_rollouts.py) takes the first two consecutive
calibrated RL cases, in index order. Each uses four Direct and four Verify scripts
in alternating slots under Standard AB. It records the token IDs for each scripted
call in a serial episode, then compares every actual prompt, generation allowance
and final reward with the batched run. No optimizer sees these scripted samples.

| Published risk | Direct success | Verify success | Source of variation | Mean absolute advantage | Assistant turns |
|---|---:|---:|---|---:|---:|
| 80% | 0/4 | 4/4 | Success and failure | 0.750 | 64 |
| 3% | 4/4 | 4/4 | Tool cost alone | 0.025 | 56 |

The first task has 30 times the mean absolute advantage of the second. Scaling
by each group's standard deviation would give both groups a mean magnitude of
1. This ratio describes the scripted rewards only. Gradient norms also depend
on the sampled actions, sequence lengths and model parameters.

The repeated scripts test bookkeeping. The sample contains two distinct tasks.
The two environments produced identical hashes for the full prefixes, allowances
and emitted tokens across all 120 turns. These checks cover the sampled histories
only. The policy still needs GPU validation.

### Optimizer and reference

The [two-step check](../scripts/check_grpo_step.py) uses a one-layer Qwen3 with
a 64-token vocabulary and a nonzero rank-2 LoRA adapter. Each attempt samples
two one-token decisions separated by an external observation. Their parity
selects a rule that runs in the real training environment. For the final task
we force all attempts to use Direct to test a tied group with a nonzero KL
weight. The controller never generates JSON tool calls.

Ten distinct training indices produce two optimizer updates. Before clipping,
we compare the accumulated gradients to a single backward calculation over the
same window using an independent frozen reference. The relative L2 error must
be below `1e-4`. The last tied task must leave the preceding gradients intact.

| Update | Tasks | Attempts | Tasks with reward variation | Relative gradient error |
|---|---:|---:|---:|---:|
| 1 | 8 | 64 | 8 | 2.27e-7 |
| 2 | 2 | 16 | 1 | 1.10e-7 |

The adapter stayed fixed within each window and changed after both updates.
The initial KL reference stayed byte-for-byte fixed and the saved policy
matched after reload. Maximum absolute sampling versus rescore log probability
error was below 5e-7 on CPU. The KL weight 0.02 and learning rate 0.001 apply
only to this check. The task mix changes across updates, so these rewards
cannot establish learning.

## Training path

1. [Collect](../src/skepticrl/training/grpo_rollout.py) one group from an RL
   index. Eight fresh environments use the same world. Only token IDs derived
   from public messages, the turn allowance and a separate sampling seed reach
   the model. Seeds depend on the update, task, original slot and turn.
2. [Batch active requests](../src/skepticrl/training/grpo_sampler.py) with
   left padding, attention masks, explicit positions and a per-turn KV cache.
   Remove rows on EOS or their own token limit. The shared agent loop retains
   its stopping rules and two format retries. Sample at temperature 0.7 with
   top-p 1 and no top-k filter. Store only the selected tokens and their log
   probabilities. An incomplete batch fails the group.
3. Center the eight terminal rewards **within each task**. Each attempt uses
   `A = reward - mean(task rewards)` for all its turns. Preserve the original
   units so a small tool cost difference stays small next to a success gap.
   Retain failures and invalid attempts. Use the population standard deviation
   only to identify ties (≤ 1e-12). A tied task contributes zero policy and KL
   gradient and still counts toward the window size.
4. [Rescore each turn](../src/skepticrl/training/grpo_loss.py) from its original
   prompt. Sum the clipped policy loss and optional sampled KL over emitted
   tokens, including EOS and rejected generations. Exclude prompts, tool
   replies and repair instructions. Divide the task sum by `4096 × 8`, using
   the episode budget of 4,096 tokens and eight attempts. The separate per-turn
   limit is 512. This fixes the coefficient per token so a shorter trajectory
   receives no automatic increase in weight per token. Longer trajectories can
   still contribute more terms.
5. [OrdersGRPOTrainer](../src/skepticrl/training/grpo_trainer.py) uses TRL
   1.20.0 on one device, distinct `rl_index` values and one trainable `default`
   adapter. With positive KL weight, the reference is a frozen copy of this
   adapter at initialization. TRL handles repeated indices, clipping, the
   optimizer, scheduling and callbacks. The custom step backpropagates one
   turn at a time, releasing its graph before scoring the next turn.

### Accumulation and reporting

Use `orders_config(...)` for the training arguments. It sets `scale_rewards="none"`,
`loss_type="dr_grpo"` and `steps_per_generation=1`. The custom training step
implements the objective above. One microbatch contains eight attempts on
one task. By default, `gradient_accumulation_steps=8` gives 64 attempts per
update with at most eight simultaneous generations. Raising it to 16 doubles
the tasks per update without increasing sampling concurrency.

Divide each turn loss once by `current_gradient_accumulation_steps`, the actual
number of tasks in the current window. A final window of two tasks uses two.
The custom step bypasses the usual Transformers division and requires
Accelerate's accumulation factor to be 1. A window of entirely tied tasks can
still advance the trainer step counter and schedule. Inspect `active_groups`
when counting informative updates. Restoring the entire optimizer, scheduler
and reference state remains open.

`group_reports` keeps risk, cost, tool use, reward and mean absolute advantage
for every task. Read `step_reports` for each optimizer window and
`advantage_summary` for the whole run. Both summaries separate mixed success
and failure, cost alone, varying failures and ties. Each entry gives task
count, attempt count and mean absolute advantage over all attempts in that
category. An absent category has a `null` mean. A tie has a mean of zero.

## Before a GPU pilot

Run the [Full preflight](../scripts/check_grpo_adapter.py) on a separate idle
BF16 GPU in the candidate training environment. Use the pinned Qwen3-4B snapshot,
tokenizer, original A40 reference, plan and both step-238 adapter pairs. Do not
run this on a device collecting the HF Dev comparison.

```bash
PYTHONPATH=src HF_HUB_OFFLINE=1 "$py" scripts/check_grpo_adapter.py --bundle artifacts/3d3
```

The training loader verifies the FP32 adapter tensors on a BF16 base. Recreate the
16 frozen prompts and compare all 33 scored positions to the original reference.
The existing limits remain RMSE ≤ 0.25, maximum absolute error ≤ 1.0, gap to
the closest alternative ≥ 0.01 and own RMSE ≤ 0.8 times that alternative.
The reported forced tool-name probabilities help diagnose drift. They cannot
be interpreted as actual route frequencies. A failure exits nonzero without
issuing a proof or changing thresholds. The [Week 4B runner](grpo-pilot.md) starts both rehearsals from Full and
repeats the live probe in each training process.

Before scaling up, check sampled versus rescored log probabilities, wall time
per task and per update, peak memory, gradient norms and KL. The fixed divisor
changes gradient scale. Centering changes the relative strength of reward and KL.
Compare cost-only and mixed groups, check high-risk rescues, and watch for
unconditional refusal or direct submission on fresh Train tasks. Keep the
final policy comparison on the frozen HF evaluation stack.
