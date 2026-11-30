# Optimisation findings — Inkling 2 Mini on one DGX Spark (measured 2026-11-30)

What this is: an optimisation round run against the recipe default config on one **NVIDIA DGX Spark** (GB10, `sm_121`,
121.6 GiB unified, driver 580.178.04), image `tensorfold-inkling2:c4-dc2ca8a` (patches `0001`–`0050`), upstream
`thinkingmachines/Inkling-2-Mini` (`RERISKED=0`), DFlash2 drafter. It measured nine changes — six environment knobs and
three serving shapes — against the default, and declined five more without a run (two whose patch header self-reports
below this panel's resolution, three on arithmetic or risk). **The result is that the shipped defaults win: no candidate
beat the two controls on its own target metric**, and the only two accepted results are *serving shapes* for specific
workloads, not changes to the default.

**These numbers are this harness's, not sparkDash's, and are not comparable with the sparkDash tables in the
README.** Different harness, different prompt panel, different checkpoint (upstream here; `Inkling-2-Mini-Derisked`
there), different sampling and different medians. Read them as "this build, this box, this panel, 2026-11-30", not as a
re-measurement of any published table. Where measurement disagrees with a claim in `README.md` or with a knob comment
in `scripts/config.sh`, §8 says so.

The raw material is in `work/hillclimb/`: `hc.py` (harness), `configs/*.json` (one file per run), `ledger.jsonl`
(one JSON line per run), `runs-*.log` (raw output) and `reports/{gpu-decode,gpu-prefill,gpu-config,gates,repo-fixes}.md`
(the lane reports this document condenses).

## 1. The harness

Everything below ran through one harness, `work/hillclimb/hc.py`, with the same prompt panel, so the numbers are
comparable to each other and to nothing else.

* **One config per change.** `python3 mkjson.py NAME KEY=VAL …` writes `configs/NAME.json`: the environment overrides
  for `start.sh`, the stop/launch argv, and the panel. A candidate differs from its control by exactly one environment
  variable or one serving shape.
* **Control–candidate–control.** Each wave brackets its candidates in wall time with two runs of the unchanged
  default config (`*-ctl-a`, `*-ctl-b`) launched minutes before and after, so host drift is visible. A candidate is
  accepted only if it **beats both controls** on its target metric and regresses nothing else by more than 3 %.
* **Fixed prompt panel**, never randomised (acceptance is content-dependent):
  * decode prose: `"Explain why the sky is blue in a few paragraphs."`, `temperature 0.7`, `top_k 20`, thinking on,
    `max_tokens 384`, 1/2/4/8 concurrent requests started together;
  * decode code (`decode_code`): `"Write a Python quicksort with docstring and tests."`, one stream;
  * short TTFT: `"Reply with the single word: ready"`;
  * prefill: a **cold, unique** generated document with a random head (defeats prefix caching) and three secret
    codes, `max_tokens 1`, `temperature 0`; the nominal lengths are 4096/8192/32768/131072 but the harness sends
    3,302/6,490/25,554/102,557 tokens because it generates ≈ L/1.6 words (`hc.py:113-115`).
* **Token counts come from the server's `usage` block**, never from counting streamed chunks. Prefill tok/s is
  `prompt_tokens / tensorfold.prefill_seconds` (the server's own timer; `hc.py:221`). Decode aggregate is total
  completion tokens over the wall window from the first request to the last event (`hc.py:157`).
* **Medians.** Every cell is the median of `--reps` rounds (2–4 depending on the lane); the per-stream rate is the
  mean of the streams' own decode rates.
* **One GPU job at a time.** `hc.py` holds `flock /tmp/inference-hillclimb.lock` around stop + launch + bench
  (`hc.py:25,132`), so ten agents can share the box without two benchmarks touching it; the server is restarted by the
  run's own `launch` argv (`work/hillclimb/launch.sh` → `./start.sh restart`) and left running afterwards.
* **Startup** is measured from the launch argv to `/v1/models` answering; **memory** is `/health`'s `memory.active`
  after load; **loops** (`hc.py:107`) counts replies that degenerate into repeated n-grams.

`python3 hc.py show` prints the ledger as the table used below.

## 2. Baseline (default config, this box, this harness)

Two controls, both the untouched default (`CONTEXT=262144 PARALLEL=8 MAX_TOKENS=32768 KV_DTYPE=fp8 DRAFTS=1
DRAFTER=dflash2 VISION=1 TF_INKLING2_ATTN_FP8=1 TF_INKLING2_PREFILL_TC=1 TF_INKLING2_ATTN_FP8_TC=1`, reserve 9 GiB);
`ctl-base` was a warm server, `ctl-restart` a cold `./start.sh restart`.

| Metric | `ctl-base` 11:32 | `ctl-restart` 11:37 |
| --- | ---: | ---: |
| decode c1 (prose) | 66.2 tok/s | 68.0 tok/s |
| decode c2 (aggregate) | 101.2 tok/s | 103.3 tok/s |
| decode c4 (aggregate) | 154.5 tok/s | 150.8 tok/s |
| decode c8 (aggregate) | 220.4 tok/s | 217.2 tok/s |
| decode c1 (code) | 75.6 tok/s | 76.9 tok/s |
| TTFT short | 72.7 ms | 74.0 ms |
| prefill 3.3k / 6.5k / 25.5k / 102.5k | 5,412 / 5,972 / 5,840 / 4,843 tok/s | – / 6,020 / 5,820 / 4,842 tok/s |
| startup | – (already running) | 40.7 s |
| memory active after load | 69,497,388,968 B (64.72 GiB) | 69,476,763,560 B (64.71 GiB) |

Engine plan line of a default boot (`docker logs inkling2-mini-tf`), verbatim:

```
model 64.37 GiB; 8 streams at once, 4.91 GiB each at a 262144-token window (fp8 caches), of 1.3 GiB left after a
9.0 GiB reserve; prompts in passes of up to 8192 rows, a 1.3 GiB prompt cache
```

## 3. Noise, and the bar a candidate had to clear

Ten boots of the **identical** default environment on this box, in one day (`ledger.jsonl`, all lanes' controls plus
the ship runs):

| Metric | Range over 10 default-env boots | Median | Spread |
| --- | --- | ---: | ---: |
| decode c1 | 64.5 – 69.7 tok/s | 66.5 | ±3.9 % |
| decode c8 | 216.6 – 225.3 tok/s | 221.8 | ±2.0 % |
| prefill 25.5k | 5,798 – 5,928 tok/s | 5,845 | ±1.1 % |
| prefill 6.5k | 5,962 – 6,020 tok/s | 6,007 | ±0.5 % |
| prefill 102.5k | 4,842 – 4,896 tok/s | 4,876 | ±0.6 % |
| startup | 40.7 s in 6 of 9 boots that recorded one (43.7 / 47.5 / 53.5 s under other lanes' host pressure) | 40.7 s | — |

So: a single-run delta below ±4 % on c1, ±2 % on c8 or ±1 % on prefill is **not evidence**. The bar used throughout
was the stricter one — beat `max(control A, control B)` on the target metric and stay above `0.97 × min(A, B)`
everywhere.

Measurement conditions worth knowing: ten agents shared the GPU. The engine's CUDA budget at boot was 74.3–75.1 GiB
(four boots agreeing to ±0.5 GiB) out of 121.6 GiB of RAM; the remaining ~47 GiB was other tenants' page cache and RSS,
which the allocator does not get. That is why the prompt cache is small today (§4.3) and why `PARALLEL` cannot be
raised at `CONTEXT=262144`.

## 4. Experiments

Every row below is one environment change or one serving shape against the default. Numbers are medians; `ctl`
columns are the lane's two bracketing controls. Verdicts use the bar in §3.

### 4.1 Decode lane (`gd-*`, panel: streams 1/2/4/8, prefill 32768, `reps 3`)

| config | change | c1 | c2 | c4 | c8 | verdict | reason |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| `gd-ctl-a` (12:03) | — | 64.5 | 101.2 | 154.3 | 216.6 | control A | — |
| `gd-1-shared-off` | `TF_INKLING2_SHARED_COSTS=0` | 62.4 | 88.3 | 132.9 | 207.8 | **rejected** | c2 −12.7/−15.0 %, c4 −13.9/−9.7 %, c8 −4.1/−7.8 % vs A/B. Removing the shared-round price table makes rounds wider, not better |
| `gd-2-conf010` | `TF_INKLING2_DRAFT_CONFIDENCE=0.10` | 58.9 | 81.6 | 123.2 | 162.9 | **rejected** | c8 −24.8/−27.7 %, c4 −20.2/−16.3 %, c2 −19.4/−21.5 %, c1 −8.7 %. A confidence floor forces the full draft block (64 rows at 8 streams) and rows stop landing |
| `gd-3-plain` | `DRAFTS=0` | 43.0 | 66.7 | 102.4 | 160.7 | **rejected** (diagnostic) | c1 −33/−36 %: the ceiling test, not a shipping candidate. Also: prefill unchanged, memory −2.0 GiB, startup *+6.8 s* |
| `dec-4-pdl` / `dec-3-split-down` | `TF_INKLING2_PDL=1` / `TF_NVFP4_SPLIT_DOWN=1` | — | — | — | — | not run | their own patch headers measure <1 %, below this panel's 2–4 % resolution; no slot spent |
| `gd-ctl-b` (12:30) | — | 67.6 | 103.9 | 147.2 | 225.3 | control B | — |

What `gd-3-plain` bought besides a rejection: the `/metrics` counters read at the end of the default control
`gd-ctl-b` (`generation_tokens_total 18,106`, `mtp_accepted_total 10,061`, `mtp_drafted_total 15,497`) show the
engine verifying **1.93 drafts per stream-round**,
i.e. ~2.9 rows, accepted length **a = 2.25** tokens/round, 64.9 % acceptance — not the 8-row/`a=2.48` round that
`THEORY.md` first modelled. At that width a c1 round moves ~4.7–6.1 GiB in 33.3 ms = 140–184 GB/s of the box's
227 GB/s memcpy, so speculative decoding is worth its bytes (1.57× c1) but c1 is **not** at the copy ceiling; ~6.4 ms
per round (19 %) is launch/dependency tail, sampling and the BV host walk. Read the counters before the next restart:
they reset per boot.

### 4.2 Prefill lane (`gp-*`, panel: streams 1/8, prefill 8192/32768/131072, `reps 2`)

| config | change | pf 6.5k | pf 25.5k | pf 102.5k | verdict | reason |
| --- | --- | ---: | ---: | ---: | --- | --- |
| `gp-ctl-a` (12:02) | — | 6,015 | 5,858 | 4,896 | control A | — |
| `gp-c3` | `TF_INKLING2_FA2_KV8_EXPAND_KEYS=4096` | 6,010 | 5,829 | 4,893 | **rejected** | −0.1/−0.5/−0.05 %: a null at the only point it can act (6,490 keys), as patch `0039`'s own A/B said |
| `gp-c2` | `TF_INKLING2_PROMPT_MOE_V2_MODE=1` | 5,738 | 5,554 | 4,689 | **rejected** | −4.6/−5.2/−4.2 % vs A. Cause: 64-pair items fall off patch `0049`'s V3 tile path (`md.fi == 1` is only the 128-pair form), so the arm discards V3's own +6.1 % at 32k to buy a padding term worth ~1.7 % |
| `gp-c1` | `TF_INKLING2_PREFILL_TC=0` | 4,736 | 4,617 | 3,984 | **rejected** as a speedup; kept as the price of exactness | inverts to ×1.264 / ×1.273 / ×1.226 — the quantised prompt-MoE stack (patches `0015`+`0043`+`0049`) is worth **+26.4/+27.3/+22.6 %** at 8k/32k/128k, and the gain *shrinks* with length |
| `gp-ctl-b` (12:26) | — | 5,962 | 5,899 | 4,870 | control B | — |

Consequence worth carrying: halving the prompt-MoE item to the smallest legal form lost 5 %, so the "item padding is
11 % of MoE at 8,192 rows" model that motivated a 16,384-row chunk is **falsified**. Only the streaming half of that
argument survives (~1.06 s of 5.6 s at 32k), and it needs a rebuild.

### 4.3 Serving-shape lane (`gc-*`, panel: streams 1/2/4/8 (+12), prefill 32768 (+131072), `reps 3`)

| config | shape | prompt cache | c1 | c2 | c4 | c8 | c12 | pf 25.5k | verdict | reason |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `gc-ctl-a` (12:03) | 262144 × 8 | 1.4 GiB | 67.8 | 98.8 | 152.3 | 223.0 | – | 5,832 | control A | — |
| `gc-ctx131-p8` | 131072 × 8 | **16.0 GiB** | 64.7 | 105.7 | 158.0 | 215.3 | – | 5,824 | **rejected as throughput; accepted as the agent shape** | c8 −3.5/−4.4 % (repeated by a second 131k boot at 215.0). It buys 11.4× the prompt cache and a 102.5k-token prompt accepted at 4,837 tok/s, and gives up the 262k horizon |
| `gc-ctx262-p12` | 262144 × 12 | — | — | — | — | — | — | — | **refused by the engine** | `--parallel 12 needs 64.32 GiB … leaves 49.19 GiB after the weights: 8 streams fit`. The default already sits at the full-context lane ceiling of this box |
| `gc-ctx131-p12` | 131072 × 12 | 7.3 GiB | 65.6 | 101.7 | 151.8 | 215.0 | **284.7** | 5,817 | **accepted as the fleet shape** | +26.4/+27.7 % aggregate at 12 in flight, c8 unchanged by the extra idle lanes. Not a default: it halves the horizon for a workload that holds 12 requests |
| `gc-ctl-b` (12:41) | 262144 × 8 | 1.0 GiB | 66.5 | 100.5 | 152.2 | 225.3 | – | 5,798 | control B | — |
| `CONTEXT=65536 × 8` | — | — | — | — | — | — | — | — | rejected before running | 131072 × 8 already hits the engine's 16 GiB cache cap, so 65536 adds no cache and halves the horizon |
| `PARALLEL=14/16` at 131072 | — | — | — | — | — | — | — | — | rejected before running | `(49.19 − 9.0)/2.85 = 14.1` lanes of budget: the same "fewer streams than asked" refusal |
| reserve 9 → 4 GiB | — | — | — | — | — | — | — | — | rejected without a run | the pool would grow ~5 GiB, but the same 9 GiB is the load-time kill switch on a host where other tenants' memory is the usual failure |

The prompt cache is **not** a shape constant: it is `min(free at load − 9 GiB reserve, 16 GiB)`. The same
`262144 × 8` shape got 16.0 GiB at 11:38 (≈105 GiB free) and 1.0–1.4 GiB at 12:03–12:41 (≈75 GiB free), the
difference being other agents' page cache. Dropping the host page cache before boot is untested here (a host-wide
action, not a lane's to take) and is the only lever that would give the default shape a 16 GiB pool without changing
its shape.

### 4.4 The ship config, run twice (`winner`, `winner-b`)

`configs/winner.json` pins the default env explicitly so a future default change cannot silently move the ship
candidate; `configs/winner-b.json` is the same env, the bracketing control. Panel: streams 1/2/4/8, prefill
4096/8192/32768/131072, `reps 4`.

| run | c1 | c2 | c4 | c8 | pf 3.3k | pf 6.5k | pf 25.5k | pf 102.5k | TTFT | startup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `winner` (12:52) | 64.9 | 100.1 | 150.1 | 222.4 | 5,366 | 5,992 | 5,802 | 4,877 | 73.0 ms | 40.7 s |
| `winner-b` (13:00) | 65.4 | 101.4 | 151.3 | 217.9 | 5,356 | 6,007 | 5,928 | 4,891 | 77.9 ms | 40.7 s |

Deltas against the two baseline controls: c1 −1.2…−4.6 %, c2 −3.1…+0.2 %, c4 −2.9…+0.3 %, c8 −1.1…+2.4 %, prefill
25.5k −0.7…+1.9 %, everything else inside ±2 %. Read as **zero**: this is the baseline reproduced, which is the
outcome of every candidate failing. Also measured on the ship config: prefill at 200k tokens = **3,786 tok/s**
(−22 % below 102.5k), i.e. the length decay is steeper past 128k than the attention term alone suggests.

## 5. What the round accepted

1. **Nothing changes the default.** All six wave-B candidates were rejected on their own target metric.
2. **Two serving shapes, as workload choices, not defaults** (they trade the 262k horizon, so they are the owner's
   call, and the published default stays `262144 × 8`):
   * agent / long-document shape: `CONTEXT=131072 PARALLEL=8` → 16.0 GiB prompt cache (≈7 retained 131k states or
     ≈31 32k states), c8 −3.5…−4.4 %;
   * fleet shape: `CONTEXT=131072 PARALLEL=12` → 284.7 tok/s aggregate at 12 in flight (+26…28 %), 7.3 GiB cache.
3. **One measured fact about the stack, for anyone tuning it:** the quantised prompt-MoE stack (`PREFILL_TC=1`) is
   worth +26/+27/+23 % prefill at 8k/32k/128k, and disabling it costs −19…−21 %. Keep it on unless exactness is the
   point; if exactness is the point, that is the price.

## 6. Gates on the shipped config

Run against the live default-config server under the same flock (the tools generate inference, so they cannot run next
to a restart).

| Gate | Result | Detail |
| --- | --- | --- |
| `tools/exact.py` | **PASS** | 6/6 prompts: drafted = `"draft": false` = 6-concurrent, on both the reply text SHA and the server's `token_sha`; 724 drafts accepted, so the drafted path ran |
| `tools/prompt_reuse.py` | **PASS** | 31.7k-token conversation: cold prefill 5.55 s, follow-ups resume 99.4–99.5 % of the prompt and prefill in 0.22 s (25× the throughput); proves reuse on the ~1.3 GiB pool |
| `tools/needle.py` | **PASS after a tool fix** (was a tool defect, not a retrieval failure) | as shipped its hard-coded `max_tokens=64` (`tools/needle.py:47`) was spent inside the model's reasoning preamble, so `content` was empty at 32k, 128k *and* 200k. **Fixed 2026-11-30:** the budget is now `NEEDLE_MAX_TOKENS`, default 1024, and the tool answers `--help` instead of starting a run. Verified on the ship config: 32k **found** (`warm-library-4557`, 4.4 s, prefilled from the cache) and 200k **found** (199,951 prompt tokens, 51.7 s cold prefill); 256 was enough for one 200k needle but not for a 32k one, which is why the default is generous |

Not gated, and not verifiable from this box: quality against an exact reference (bf16 KV / bf16 attention /
`PREFILL_TC=0`) — the lossy defaults rest on their patches' own top-1 agreement figures; `exact.py --pad`;
`prompt_reuse.py --other`; vision; any soak longer than one 200k prompt.

## 7. Ceilings (from `THEORY.md`, with this round's correction)

Hardware measured on this box: 1 GiB D2D copy **244 GB/s** of moved bytes (~89 % of LPDDR5X's 273 GB/s spec);
8192³ bf16 matmul 93 TFLOPS. Allocation 121.6 GiB unified.

| Area | Ceiling | Basis | Where the gap is |
| --- | --- | --- | --- |
| decode c1 | 66–81 tok/s (bytes-bound at 244 GB/s, u(3) = 0.21–0.15) | byte inventory over 48 visits, 1.8 GiB/row of expert weights | measured round: 4.7–6.1 GiB in 33.3 ms = 140–184 GB/s of 227; ~6.4 ms/round of non-bandwidth cost. **+19 % at most from byte-shaving** |
| decode c8 | union-bound over ~20 rows (engine shares expert reads across streams) | 8 streams × 9 GiB would be 33 GiB/step, so it must share | 284.7 tok/s at 12 streams on `131072 × 12` is the only larger aggregate; `262144 × 12` is refused by the engine |
| prefill 32k | 7,500–9,000 tok/s (1.3–1.6× today) | MoE GEMM efficiency at 8–64 rows/expert/chunk; 63 TFLOPS of paper FLOPs today against 93 TFLOPS bf16 peak | the quantised stack is already on; the padding model was falsified (−5 %); what is left is kernels and a compile-time chunk width |
| prefill ≥ 64k | −15…−25 % vs 32k | attention FLOPs; only 8 of 48 visits are full-context | measured −16.8 % at 102.5k, −35 % at 200k |
| TTFT short | one forward ≈ 33–38 ms + tokenize + schedule | c1 round time | 73–78 ms measured: the same non-bandwidth round cost as c1 |
| startup | ~15 s (22 GiB weight read at ~2 GB/s ≈ 11 s + graph capture) | log + graph cache already on | 40.7 s, and insensitive to every knob measured |

`THEORY.md`'s first decode model assumed the engine verifies 8 rows with accepted length 2.48 and concluded "c1 is at
100 % of its bandwidth ceiling". The counters (§4.1) say ~2.9 rows and `a = 2.25`, so the honest statement is **60–81 %
of the copy ceiling with ~19 % of the round in dispatch** — which is why every runtime decode knob lost: the lever is
accepted length per round, and the verify block width is a compile-time 8 (patch `0018`), i.e. a rebuild.

## 8. Where the repository and the measurement disagree

1. **`README.md`'s sparkDash prefill table contradicts its own TTFT column at short lengths.** It reports
   6,953.5 tok/s at 4k while the same row says 772 ms for 4,128 tokens (= 5,347 tok/s), and 6,458.4 tok/s at 8k while
   that row says 1.46 s for 8,225 tokens (= 5,634 tok/s). From 32k up that column agrees with the TTFT column to
   ±3 %. This box measures 5,366 tok/s at a 3,302-token prompt, which matches the TTFT arithmetic (5,347) to 0.4 %.
   The table is left as published; do not plan against its 4k/8k rows.
2. **`scripts/config.sh:124-125`'s comment on `TF_INKLING2_PREFILL_TC` ("+5 % at 8k to +41 % at 120k") is wrong in
   size and in trend for this build.** Measured as a single-variable delta it is +26.4 % / +27.3 % / +22.6 % at
   8k / 32k / 128k — it *shrinks* with length. Keep the knob; the number is not the reason.
3. **`README.md`'s "KV cache & memory budget" section over-states what the engine gets on a shared box.** It says
   `model 59.83 GiB`, 4.59 GiB a stream and an 18.5 GiB prompt cache on an idle Spark. Measured boot line on this
   build: `model 64.37 GiB`, **4.91 GiB** a stream at 262144, and a **1.0–1.4 GiB** prompt cache, because the pool is
   `min(free at load − reserve, 16 GiB)` and ten agents' page cache held ~47 GiB. On a genuinely idle box the
   18.5 GiB figure is reachable; today it is a best case, not the default experience.
4. **`README.md`'s "prefill 4k to 128k" tools row does not describe what the tool does.** `bench.prose()` is
   ~1.21 tokens a word (measured offline with the checkpoint's own BPE), so `bench_streams.py`'s default sizes cover
   ≈6k…≈195k tokens. Fixed in the README this round; the tool itself was also given its missing `bench` module
   (`tools/bench.py`, new and **not yet committed** — its `import` at `tools/bench_streams.py:19` previously raised
   `ModuleNotFoundError`).
5. **The 200k needle in `README.md`'s Checks section** ran with `max_tokens=512`; the repository's own
   `tools/needle.py` used 64 and could not pass any needle length on this build (§6). Fixed this round: the shipped
   default is 1024 and both a 32k and a 200k needle pass with it.

## 9. Reproduce

```bash
cd work/hillclimb

# the ledger as a table (no GPU work)
python3 hc.py show

# the ship config, controls, and any single-knob candidate
python3 hc.py run configs/winner.json
python3 hc.py run configs/gd-ctl-a.json
python3 hc.py run configs/gd-2-conf010.json

# a new candidate: NAME must be lane-prefixed; env keys go to start.sh
python3 mkjson.py mylane-vcap4 TF_INKLING2_DFLASH2_VCAP=4 --streams 1,2,4,8 --prefill 32768 --reps 3
python3 hc.py run configs/mylane-vcap4.json

# gates against a live server (they generate inference; hold the same lock)
flock /tmp/inference-hillclimb.lock -c 'python3 ../../tools/exact.py'
flock /tmp/inference-hillclimb.lock -c 'python3 ../../tools/prompt_reuse.py'

# the spec-decode counters behind §4.1 (reset at every restart; read before the next run)
curl -s http://127.0.0.1:8888/metrics | grep -E 'mtp_(drafted|accepted)|generation_tokens'
```

`python3 hc.py run` stops and restarts the server (`work/hillclimb/launch.sh` → `./start.sh restart`) under
`flock /tmp/inference-hillclimb.lock`, so never run it next to a benchmark or another agent's run; if the lock is
busy, wait. `work/hillclimb/` is a scratch directory (`*.md` and `*.log` are git-ignored) — it is the evidence trail,
not part of the recipe.

## 10. Decode at long context (measured after the waves)

The wave-B harness decoded only at a ~3k-token context, so the KV term (16,896 B/token with `fp8` caches) was never in
a measurement. `work/hillclimb/hc.py` gained a `decode_context` field for this: prefill a unique document to L tokens,
then generate and report the decode rate.

| config | c1 (3k panel) | decode at 32k ctx | decode at 131k ctx | startup |
| --- | ---: | ---: | ---: | ---: |
| `lc-decode` (ship config) | 63.9 | **76.6 tok/s** | **65.6 tok/s** | 40.7 s |

Two caveats, both in the numbers above: the two long-context prompts are generated filler (highly predictable), so
they accept drafts better than the prose panel — that is why 32k decodes *faster* than the 3k panel — and the 32k
point was served from the prompt cache. The comparable pair is 32k → 131k, same generator, same question:

- **−14.4 %** decode at 131k. The KV read grows by 1.67 GiB a round there; at the box's ~233 GB/s that is +7.2 ms on
  a ~29 ms round, i.e. a predicted 61.5 tok/s against 65.6 measured. The KV model holds to within ~7 %.
- Extrapolating the same arithmetic to a full 262,144-token window gives **~53-58 tok/s single stream** and, at 8
  streams (8 × 4.14 GiB of KV per round), the aggregate collapse the serving-shape audit predicted. `CONTEXT=262144`
  is therefore a *capacity* setting: a conversation may reach it, but serving 8 streams *at* it is not a
  220 tok/s shape.

Not measured, and the reason: an 8-stream soak with every stream at full window needs 33 GiB of KV reads a round plus
8 × 196k-token prefills; that is a 20+ minute run whose admission behaviour would also be exercised. Left for the next
round with a dedicated soak config (`work/hillclimb/configs/cfg-soak-c12.json` is the closest draft).
