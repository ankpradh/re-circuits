# Experiment results

After following the experiment setup in [README.md](README.md), run `sh run.sh reproduce`
from the repository root. New data and TeX plots go to `results/reproduce/vectorized/`.
The saved measurements are in [`reference/`](reference/), and the paper plots are in
[`figures/`](figures/).

The individual `synthetic` and `case-study` commands compile PDFs with `pdflatex`,
TikZ, the `standalone` class, and PGFPlots 1.18. Pass `--no-pdf` to skip PDF compilation.

## Paper tables and figures

| Paper result | Command | Output |
|---|---|---|
| Figure 3, synthetic state sizes, memory growth, support, and timings | `./run.sh synthetic` | Raw records and CSV in `results/synthetic/vectorized/results/`, with figures in `results/synthetic/vectorized/plots/` |
| Case-study tables and patient and timer sweeps | `./run.sh case-study --skip-growth` | `results/case-study/vectorized/{ehr,ics,oauth}/` contains `results.json`, `policies.csv`, `sweep.tex`, and `sweep.pdf` |
| Requirement growth in Figures 4 and 5 | `./run.sh case-study --growth` | Per-study `growth.json`, `growth.tex`, and `growth.pdf` |
| Paper's case-study timing budget | `./run.sh timings` | `results/timings/vectorized/case/` |

Table rows are matched by policy names. For the online timing panel in Figure 3, select
the 96 instances with `analysis_status=complete`. The standard plot also includes
circuit timings for incomplete cases. Figures 4 and 5 use local measurements and
the server counts and lower bounds listed below.

## Synthetic experiments

The full suite uses [`full.yaml`](recirc/synthetic/configs/full.yaml). In the saved
vectorized run, product analysis completed for 96 of 104 instances. Minimum
sufficient support was smaller than Boolean support in 20 of those 96 instances.
All available monolithic baselines produced the same releases as the circuits.

[`reference/synthetic/`](reference/synthetic/) contains `raw.jsonl` for per-instance
records, `summary.csv` for the tabular results, `environment.json` for the run
settings, and `policy-reuse.json` for the shared-policy experiments. The median
per-instance ratio of circuit time to monolithic time was 2.97 across the completed
cases. Timings vary by machine.

The smoke run generates all specifications and measures four cases.

```sh
./run.sh synthetic --smoke --no-pdf --output results/synthetic-smoke
```

## Case studies

| Study | Policies | Sweep | Requirement-growth steps |
|---|---:|---|---:|
| EHR | 10 | 5 patient counts | 12 |
| ICS | 8 | 4 timer values | 12 |
| OAuth | 8 | 4 timer values | 11 |

The EHR policy names in the paper map to these command-line names.

| Paper | Code |
|---|---|
| mfa-or-glass | `intro` |
| deny-overrides | `deny-ovr` |
| permit-overrides | `permit-ovr` |
| permit-unless-deny | `permit-unl-deny` |
| first-applicable | `first-app` |
| only-one-applicable | `only-one` |
| HIPAA-2013 | `legacy` |
| HIPAA-2025 | `nprm` |

Saved case-study data are in [`reference/case/`](reference/case/).

- `timings.json` contains calibrated samples for all 26 policies and 13 sweep settings, including 29 minimal-DFA baselines.
- `experiment-audit.json` contains component sizes, policy analyses, workload replay, and the growth results from local runs.
- `ehr-five-patients.json` records the exact five-patient product size of 45,227,160 reachable states.
- `large-oauth-reachability.json` records product sizes and acceptance vectors from separate OAuth reachability runs.
- `intel-reported-results.json` records exact counts and lower bounds from the Intel server reports.
- `intel-growth-nesting.json` records the component-subset and final-policy equivalence checks used to infer growth bounds.

The paper's EHR table gives the following circuit times, rounded to one decimal place.

| Code policy | Time (µs/event) |
|---|---:|
| `intro` | 5.4 |
| `permit-ovr` | 6.6 |
| `permit-unl-deny` | 6.0 |
| `legacy` | 7.4 |
| `nprm` | 7.3 |
| `first-app` | 8.1 |
| `only-one` | 8.7 |
| `deny-ovr` | 8.0 |
| `conj` | 8.4 |
| `full` | 8.8 |

These measurements were taken on the Mac. Each timed session starts with fresh
enforcer states. Circuit and minimal-DFA baseline timings include session
initialization and output hashing. Transition tables are prepared before timing.
The reported medians and quartiles use samples taken after warm-up and calibration.

Policy replay uses the study's workload generator with seeds 1–5 and 300 sessions
per seed. Timing runs use seed 99, up to 20,000 events, and at least five calibrated
samples. A release mismatch against a baseline raises an error.

## Larger runs

The commands below set state and time limits. The original reachability runs also
used a separate 50 GB memory watchdog. On the server, EHR conjunction took about
96 minutes and used 15.8 GB of memory. Other runs reached 47–49 GB before stopping.
Large policies can take hours, and running all growth sequences can take days.

### OAuth product construction and minimization

```sh
./run.sh case-study oauth --policy fapi2 --policy tenant \
    --state-limit 60000000 --reach-limit 0 --time-limit 21600 \
    --skip-sweep --skip-growth --skip-timing --residual-h 0 \
    --output results/large/oauth-policies
```

### OAuth requirement growth

```sh
./run.sh case-study oauth --growth --state-limit 60000000 \
    --reach-limit 0 --time-limit 21600 --output results/large/oauth-growth
```

### EHR conjunction with reachability fallback

```sh
./run.sh case-study ehr --policy conj --state-limit 12000000 \
    --reach-limit 1000000000 --time-limit 21600 --residual-h 0 \
    --skip-sweep --skip-growth --skip-timing --output results/large/ehr-conj
```

### Other large EHR policies

```sh
./run.sh case-study ehr --policy deny-ovr --policy first-app --policy only-one \
    --state-limit 12000000 --reach-limit 1000000000 --time-limit 21600 \
    --residual-h 0 --skip-sweep --skip-growth --skip-timing \
    --output results/large/ehr-combining
```

### ICS override authorization

```sh
./run.sh case-study ics --policy override-auth --state-limit 12000000 \
    --reach-limit 1000000000 --time-limit 21600 --residual-h 0 \
    --skip-sweep --skip-growth --skip-timing --output results/large/ics-override
```

### EHR and ICS requirement growth

```sh
./run.sh case-study ehr --growth --state-limit 12000000 \
    --reach-limit 1000000000 --time-limit 21600 --output results/large/ehr-growth
./run.sh case-study ics --growth --state-limit 12000000 \
    --reach-limit 1000000000 --time-limit 21600 --output results/large/ics-growth
```

The EHR run can exhaust the memory budget at steps 11–12, and the ICS run at step
12. Checkpoints hold the completed steps. To run the final EHR or ICS property
by itself, use `--policy full` or `--policy any-sec` in place of `--growth` and
give the run its own output directory.

### Recorded counts and bounds

| Instance | Reachable states |
|---|---:|
| OAuth `fapi2` | 23,356,796 |
| OAuth `tenant`, growth step 11 | 25,192,028 |
| EHR `conj` | 763,172,928 |
| ICS `override-auth` | 234,882,305 |
| EHR growth step 9 | 152,638,992 |
| EHR growth step 10 | 528,269,850 |
| ICS growth step 11 | 243,982,513 |
| EHR `deny-ovr`, `first-app`, `only-one` | Each greater than 1,043,693,678 in the reported capped runs |
| EHR `full`, growth steps 11–12 | At least 528,269,850, inferred |
| ICS `any-sec`, growth step 12 | At least 243,982,513, inferred |

The minimal DFAs for OAuth `fapi2` and `tenant` have 953,790 and 11,001 states,
respectively.

The runs stopped by the memory watchdog established lower bounds of over 210 million
states for EHR and over 207 million for ICS. The inferred bounds in the table come
from projecting onto the components at an earlier growth step. The state cap is
checked after each breadth-first search level, so capped runs can cross the
nominal billion-state limit.

EHR `conj` has 1,152 of 2,048 possible acceptance vectors. Its minimum sufficient
support drops `Pwd` and `Reauth`, reducing the support from 11 to 9. OAuth `fapi2`
has 384 reachable vectors and reduces support from 9 to 8. OAuth `tenant` has 449
reachable vectors and reduces support from 7 to 6. Both minimal OAuth DFAs have
bounded pending information.

## Reading result fields

| Field | Meaning |
|---|---|
| `product_exact`, `product_states` | When `product_exact` is true, `product_states` is the exact reachable product size. Otherwise it is a lower bound. |
| `reach_complete`, `reach_states` | When `reach_complete` is true, `reach_states` is exact. When false, `reach_states` is the lower bound reached before the fallback stopped. |
| `status` | Outcome of product construction or minimization. A construction limit can still be followed by a completed reachability search. |
| `minimal_states`, `target_regime` | Minimal DFA size and pending-information regime, when the corresponding analyses complete. |
| `minimum_support`, `minimum_support_exact` | Sufficient support and whether the search established that it was minimum. |

Replay records include release fractions, event delays and maxima, admission by
workload kind, and mismatch counts. Timing records give microseconds per event and
raw sample durations in seconds. The reference JSON also records settings and
dependency versions where available.
