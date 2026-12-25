# SN56 integrated quantization trainer

Build from this directory with the original trainer Dockerfile.

```sh
docker build -t sn56-trainer:merge1220 -f ops/docker/standalone-text-trainer.dockerfile .
```

The entrypoint is `python3 -m quantkit.cli`. Fixed AutoRound tasks select the QAT recipe from the weight bits in the supplied quantization specification. No task IDs, saved AutoRound artifacts or research scripts are required.

## Task selection

The top-level CLI makes the routing decision once. The parameter count comes from the safetensors headers.

| Task | Default selection | Implementation |
| --- | --- | --- |
| Gemma 2 freeform | `model_type=gemma2` | `peras14` under PyTorch 2.8 with PRS1, knee adjustment 0 |
| R1 and Boss1 | Other freeform through 4B parameters | `quantkit_c72`, c77 with the MiniCPM zero-budget LR guard change, the Granite check and 1.5 sigma for small models using landing mode g |
| R3 and large freeform | Other freeform over 4B or unknown size | `quantkit_r3`, R3-11 with its own `quantkit_p45` helpers, seed 0 and conditional challengers |
| Boss2 | Fixed at least 4B with a negative or inconclusive template probe | `peras` F4 under PyTorch 2.8, seed 0, polish stream continuation across epochs |
| R2 | Remaining fixed tasks through 5B | `quantkit.qat_run` |
| Boss4 | Remaining fixed tasks over 5B | `quantkit.e2e_run` with `quantkit.block_run` fallback |

The fixed probe samples up to 96 examples. With at least 32 labeled template positions, a BF16 teacher NLL above 8 nats on at least half of those positions keeps the task in the local fixed pipeline. The 4B probe threshold and 5B E2E threshold are independent. A failed parameter count stays with the local pipeline. The existing overrides `SN56_FIXED_CODE=main|peras` and `SN56_FREEFORM_CODE=main|p45` still work. Gemma 2 freeform runs before the size selection unless `SN56_GEMMA_CODE=off`. For the remaining freeform tasks, `main` selects R3-11 and `p45` selects c77.

The decoder checks for PRS1 and runs `prs1.py` before loading any shared libraries. It reads QKF4 with `q4.so`, QKF2 with `q.so` and L241 with `cells.so`. Keep the entire `decoder/` directory with this trainer. The R3-11 challenger requires a valid nats target, calibration data and at least 2400 seconds remaining on the first attempt. It keeps the existing payload unless the comparison supports a replacement.

## R2

| Weight format | Recipe | LR |
| --- | --- | --- |
| W2 asymmetric g32, g64, g128 and symmetric g64 | CONF + Forward KL + NT + EMA200 | Original W2 weight RMS rule |
| W3 asymmetric or symmetric g128 | SKL + NT + EMA200 | AutoLR after AutoRound, then LatentGain |

Seed defaults to 1. The existing generation policy determines the W2 multiplier. Generated prompts retain their KL weight. W3 uses Gen1 with a 3,200,000-token budget and a multiplier of one in every generation band. With generated KL-only rows, OwnCE divides each 50-step CE mean by the original rows’ share of normalized weight for the LatentGain controller only. It leaves the training loss unchanged. Missing or incomplete CE windows disable the gain adjustment.

SKL uses a mixture of 10% teacher and 90% student probabilities. NT uses conditional KL excluding the observed next token with coefficient 0.5. On W2, CONF changes the CE and KL weights from 0.1 and 0.9 to 0.2 and 0.8 on ordinary answers when the teacher top probability is strictly below 0.5. The original short answer CE rule remains separate.

W3 uses 0.004 times the median of all AutoRound group scales. The mean training CE of the first 200 steps determines the latent weight LR multiplier. Steps 201 through 400 ramp it to `1 + clamp(CE - ln(2), 0, 1/3)`. Scale LR keeps its own schedule. An explicit fixed LR disables both W3 adjustments.

EMA starts halfway through QAT and updates every four steps with a half-life of 200 steps. The trainer prefers final EMA when available and retains checkpoint recovery for interrupted training.

## Offline checks

Run from the source directory. The tests use synthetic weights, CPU execution, the Triton interpreter and offline compilation targeting H100.

```sh
test_image=sn56-trainer:merge1220
for script in tests/unified.py tests/train_unified.py tests/compile_h100.py tests/test_r3_challengers.py; do
  interpret=0
  if [ "$script" = tests/unified.py ]; then interpret=1; fi
  docker run --rm -i --network=none -e OMP_NUM_THREADS=2 -e PYTHONPATH=/app \
    -e TRITON_INTERPRET="$interpret" --entrypoint python3 "$test_image" - < "$script" || exit 1
done
for script in tests/merged.py tests/entrypoint.py; do
  docker run --rm -i --network=none --memory=6g --cpus=3 -e OMP_NUM_THREADS=2 -e PYTHONPATH=/app \
    --entrypoint bash "$test_image" -ec 'mkdir /build; ln -s /app/decoder /decoder; sh /decoder/build.sh; python3 -u -' < "$script" || exit 1
done
```

The CLI check uses a synthetic one-layer Llama model and exercises initial artifact publication. The Boss4 training calls are mocked. These checks do not measure GPU training quality.

R3-11 uses late latent updates and low-budget QAT with periodic calibration probes. Explicit environment overrides take precedence.

## Source versions

| Component | Revision |
| --- | --- |
| Fixed R2 and Boss4 base | `10d408a4aa646ae6b6bf60095b1d5a0e28835866` plus W2 CONF and W3 Gen1 with OwnCE |
| c72 | `code_c72.tgz` SHA-256 `61e552086a29ece47263dffbf83b095aab1d38a531f6ea64afcf6b8e5c1a73c0` |
| R3-11 including Leech24 | `1790a3116165ae168bd24fb0a1ae3ca3a7d7a41f` |
| Boss2 F4 | `339d11451d45474aab1a19a086403e72a2a32a17` |
