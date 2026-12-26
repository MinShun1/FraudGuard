# Stage B journals and safe resume (protocol A1.12 to A1.14)

**Status:** procedural amendment A1.12, approved by the owner on 2026-12-22 (option 1 of the
Stage B feasibility assessment), before any Stage B run. A1.13, the code check before and
after every trial, was added the same day at the owner's request, and A1.14, the stop at every
failed trial, by the owner's decision of the same day. None of them changes a method.
The models, search spaces, sampler and seed, trial counts, time limit, folds, strategies and
metrics are those of A1.1. A1.9 (the 8.5-hour checkpoint and the owner's approval) is
unchanged.

Code: `src/fraudguard/models/journal.py` (file format, integrity, locks, fingerprint),
`src/fraudguard/models/tuning.py` (replay and search loop) and `CodeGuard` in
`src/fraudguard/provenance.py` (code check). Tests: `tests/unit/test_resume.py` (synthetic
outcomes only; no model trained, no real data read).

## Why

A Stage B search on full data can run for hours. The estimate for GradientBoosting S2 alone is
about 4.7 hours for its 10 trials. Without a journal, a power cut or a crash would lose every
finished trial. The journal keeps each finished trial on disk. The resume rules make sure a
continued search either is the search an uninterrupted run would have made, or does not run
at all.

## 1. Journal files

- **Location:** `artifacts/runs/stage_b/<model_type>__<strategy>.jsonl`, one file per search.
  This directory is git-ignored and is never committed, because it holds results derived from
  the licensed dataset. It is also not a DVC output, so `dvc repro` never deletes it.
- **Locks:** `<journal>.lock` for each journal and `stage_b.lock` for a whole Stage B run.
- **Line format:** JSON Lines in canonical form (sorted keys, no spaces, ASCII only, LF line
  ends), one record per line. Each line is written, flushed and synced to disk (`fsync`)
  before the run moves on.
- **Fields in every record:**
  - `seq`: 0, 1, 2, ...
  - `kind`: the record kind (table below)
  - `prev`: the previous record's digest (null for the header)
  - `written_utc`
  - `digest`: SHA-256 of the record's canonical JSON without `digest`

| Kind | Written when | Content |
|---|---|---|
| `header` | once, when the search starts | format 1, search name, fingerprint (section 2), fingerprint SHA-256, creation time |
| `trial` | a trial finishes, complete or failed | the trial record: number, parameters, strategy choice, `sampler_state`, `elapsed_at_start`, `elapsed_at_end`, `started_after_time_limit`, state; if complete: score, fold scores, iterations, fold counts, PR-AUC, fold details, seconds; if failed: the error |
| `memory_abort` | the memory watchdog stops a trial | the trial record with state `aborted: memory` and the watchdog's message |
| `resume` | a run continues the journal | finished and completed trials so far, elapsed seconds carried over, the cut-off bytes kept aside (if any), the memory-stopped trial approved for a re-run (if any), the failed trial approved to continue past (if any) |
| `end` | the search stops under its budget | reason (`max_trials` or `time_limit`), completed trials, whether the time limit was extended, elapsed seconds, best trial |

A journal takes well under 1 MB per search.

## 2. Fingerprint

The header stores the fingerprint as two parts, `environment` and `search`. A resume requires
both parts to equal the current values exactly; no field is ignored. If any field differs, the
resume is refused and the error lists the differing fields.

- **Environment** (`journal.environment_fingerprint`):
  - the git commit;
  - the SHA-256 over the running package's source files (relative path and content), which
    does not depend on git;
  - the SHA-256 of every `configs/*.yaml`, of `pyproject.toml`, `uv.lock` and `dvc.yaml`;
  - the dataset:
    - the pinned SHA-256 of `Base.csv`;
    - the processed Parquet path;
    - the SHA-256 of the processed Parquet file's bytes. This is a byte-level check like
      DVC's own; no rows are decoded.
  - the development folds (fit and evaluation months);
  - the Python version and the library versions (the provenance list plus SciPy, PyArrow and
    joblib);
  - the platform (system, machine, processor);
  - the Stage B shortlist.
- **Search** (`tuning.search_fingerprint`):
  - the model type's settings, including its search space and fixed tuning parameters;
  - the strategy's settings;
  - whether the type takes sample weights;
  - the `tuning` configuration block;
  - the effective budget (maximum and minimum trials, time limit in seconds);
  - the sampler (TPE, seed, no pruner) and the number of folds;
  - the metric settings, the training seed, the thread count, lean data types and the data
    settings.

**Commit nothing between an interruption and its resume.** The commit is part of the
fingerprint, as the owner required. Even a commit that changes only documentation therefore
refuses the resume.

## 3. Replay with verification

When a run continues a journal, it first checks the journal's integrity (section 6) and its
fingerprint. Then it replays the search:

1. A new Optuna study is created with the same TPE sampler and seed.
2. For each journaled trial, in order, the replay does the following:
   1. It checks the approved budget rule (A1.1) against the record:
      - the trial number is the next one;
      - the recorded times follow the search's clock;
      - `started_after_time_limit` matches the recorded start time;
      - the rule allowed the trial to start: fewer than the maximum number of trials were
        complete, and the time limit had not passed with the minimum number already complete.
   2. It asks the sampler for the next proposal. The parameters and the strategy choice must
      equal the record exactly.
   3. It checks the SHA-256 of the sampler's two random-number generator states against the
      record's `sampler_state`. These are the seeded generator of the first trials and TPE's
      own generator. A mismatch refuses the resume even when the parameters happen to match.
   4. It tells the study the recorded outcome: the score for a complete trial, a failure for a
      failed one.
3. The search time continues from `elapsed_at_end` of the last finished trial (section 5).
4. A recorded `end` must follow the budget rule. A finished search is rebuilt from its journal
   and nothing is trained.

After the replay, the continued search makes the same proposals and the same stopping decisions
as a search that was never interrupted. The tests check this field by field (section 8).

## 4. Procedures

### Starting Stage B

The owner approved the run on 2026-12-22 (decision 101). The `stage_b` command in `dvc.yaml`
carries the owner's shortlist (decision 92) and `--owner-approved`. Without that flag it stops at
the 8.5-hour checkpoint (A1.9; the estimate is 21.8 h) before any training.

1. **Record the approval** (done, decision 101): `--owner-approved` in the `stage_b` command in
   `dvc.yaml` and a row in the decision log, committed before the start (decision 70).
2. **Start it** with `uv run dvc repro --single-item stage_b`. This runs
   `python -m fraudguard models stage-b --shortlist gradient_boosting,xgboost --owner-approved`.

- Always use `--single-item`. The owner chose to leave the DVC records of `stage_a` and
  `stability_check` as they are (decision 97): `dvc status` reports both as changed because the
  code in `src/fraudguard/models` changed, while their recorded outputs are untouched. A plain
  `dvc repro` would train both again first.
- `--shortlist` is accepted only when the stability check changed the shortlist, and only for
  types that check refit on full data. A confirmed shortlist cannot be replaced.
- Stage B holds `stage_b.lock` for the whole run.
- It refuses to start while any journal exists in `artifacts/runs/stage_b`
  (`ResumeRequiredError`).

### Stopping

- **Deliberate stop:** press Ctrl+C or end the process. Finished trials are already on disk.
  The running trial is lost and runs again on resume.
- **Unplanned stop:** a power cut, a crash or a killed process has the same effect. The line
  being written at that moment may be cut off; section 5 says how that is handled.
- **Code change (protocol A1.13):** immediately before each trial starts and immediately after
  it ends, Stage B checks that HEAD is still the commit the run started from and that the code
  paths (`src`, `configs`, `pyproject.toml`, `uv.lock`, `dvc.yaml`) have no staged, unstaged or
  untracked changes. If not, the search stops with exit code 3 (`CodeChangedError`). Recorded
  trials stay in the journal. A trial that ran while the code changed is not recorded, so a
  search never holds trials from two versions of the code. The run log marks the search
  `stopped: code changed`. To continue, return to the original commit and resume; with other
  code, start over.
- **Failed trial (protocol A1.14):** a trial that fails for any reason other than memory is
  recorded and Stage B stops with exit code 3 (`TrialFailedError`). The run log marks the
  search `stopped: trial failed`. Section 5 says how it continues.
- **After any stop:** report it to the owner. A resume starts only with the owner's go-ahead.
  Do not run `dvc repro` again: Stage B refuses to restart, but DVC deletes the stage's earlier
  report files (`reports/models/stage_b_checkpoint.*`) before it starts the command. The
  journals are not DVC outputs and stay untouched; the resume writes the report again.

### Resuming

1. **Change nothing.** Do not commit and do not edit code, configuration, `dvc.yaml` or
   `uv.lock`. Do not sync other library versions. Use the same machine and the same data file.
2. **Run the same CLI command with `--resume` added,** for example
   `uv run python -m fraudguard models stage-b --shortlist gradient_boosting,xgboost
   --owner-approved --resume`. Run it through the CLI, not through `dvc.yaml`: changing
   `dvc.yaml` would change the commit and refuse the resume. After a memory stop add `--rerun-memory-aborted`, and after a failed trial add
   `--continue-after-failure`, but only when the owner has approved it.
3. **Let Stage B verify everything first.** Before it writes a report or a run log, or trains
   anything, Stage B checks every existing journal: integrity, fingerprint, replay, budget rule
   and any approval a stop needs. Any failed check stops it with exit code 3, and every file
   stays as it was.
4. **Expect these effects:**
   - Finished searches are rebuilt from their journals without training.
   - The interrupted search continues at its first unfinished trial.
   - The run log keeps the earlier attempt under `previous_attempts`.
   - The tuning report notes which searches were continued.
5. **Record the outputs afterwards** with `uv run dvc commit -f stage_b`. The stage's command in
   `dvc.yaml` stays unchanged.

### Starting over

Move the journal directory away, for example rename it `artifacts/runs/stage_b_<date>`; never
delete it. Then start Stage B as above.

## 5. Unfinished, failed and memory-stopped trials

- **Unfinished trial** (the run stopped while it ran): it is never recorded and never reused.
  On resume its trial number receives the same proposal and runs from scratch on both folds.
  - A last line without its newline is a write that was cut off. Its trial counts as
    unfinished, even if the line is otherwise a valid record.
  - The cut-off bytes are kept in `<journal>.torn-<n>` before anything is appended, and the
    `resume` record notes them.
- **Search time:** a continued search counts on from the elapsed time recorded when its last
  finished trial ended. The time of an unfinished attempt and of the interruption itself is not
  counted, so the continued search takes the same stopping decisions as an uninterrupted one.
  The limits (25 completed trials or 45 minutes, at least 10 trials) are unchanged.
- **Failed trial** (an error other than memory; protocol A1.14, the owner's decision of
  2026-12-22, replacing the earlier stop after three consecutive failures):
  - It is recorded in the journal with its error, discarded, and not counted as a completed
    trial.
  - Stage B stops at once with exit code 3; no further trial starts.
  - A resume is refused (`FailedTrialPendingError`) until the owner approves continuing, by
    adding `--continue-after-failure` to `--resume`. The `resume` record notes the failed
    trial's number. One approval covers one failed trial; a later failure stops the search
    again.
  - When it continues, the search goes on with the sampler's next proposal, in the order the
    journal replays (the failed trial told to the sampler as failed). The failed trial is never
    repeated and no parameter changes.
  - Its time counts toward the 45 minutes; the time between the stop and the approval does not.
  - The budget counts completed trials only, so a failure adds an attempt and never replaces a
    completed trial. A failure among the first 10 trials lengthens the sampler's random phase by
    one proposal, because Optuna's TPE counts completed trials for it.
- **Memory stop:** the watchdog's stop is recorded (`memory_abort`) and Stage B stops (stop and
  ask).
  - A resume is refused (`MemoryAbortPendingError`) until the owner approves running that trial
    again, by adding `--rerun-memory-aborted` to `--resume`.
  - The re-run uses the same trial number and exactly the same settings. It is verified before
    anything runs. Nothing is shrunk, skipped or changed.
  - The stop's record stays in the journal and in the tuning report, and the re-run trial is
    marked `rerun_of_memory_stop`.
  - The approval covers only memory stops already in the journals when the resume starts. A
    new memory stop during the continued run stops it again.
  - Plan section 7 allows re-running an identical job after applications are closed. For Stage
    B this happens only through this explicit, recorded approval.

## 6. When a resume is refused

Every refusal exits with code 3 (stop and ask) unless stated otherwise. A refusal writes
nothing: the tests check that journals stay byte-identical and that no report or run log is
written.

| Condition | Error |
|---|---|
| Another process holds Stage B or the journal | `JournalLockedError` |
| Journals exist, but `--resume` was not given | `ResumeRequiredError` |
| `--resume` was given, but there is no journal | `NothingToResumeError` |
| Journals exist for searches outside the current shortlist | `FingerprintMismatchError` |
| Any fingerprint field differs (commit, code, configuration, lockfile, data, libraries, Python, platform, shortlist, search settings or budget) | `FingerprintMismatchError` |
| A complete line is damaged, edited, reformatted, missing, reordered or of an unknown format | `JournalCorruptError` |
| The replay differs from the record: proposal, sampler state, budget rule or the recorded end | `ReplayMismatchError` |
| A memory stop was not approved for a re-run | `MemoryAbortPendingError` |
| A failed trial was not approved to continue past | `FailedTrialPendingError` |
| `--rerun-memory-aborted` was given, but no search ended with a memory stop | `JournalError` |
| `--continue-after-failure` was given, but no search stopped at a failed trial | `JournalError` |
| `--rerun-memory-aborted` or `--continue-after-failure` was given without `--resume` | usage error, exit code 2 |

## 7. Limitations and assumptions

- **Integrity is not authenticity.** The digests detect accidental damage and manual edits.
  Someone who recomputes every digest can still forge a journal. The replay catches forged
  parameters, strategy choices, sampler states, trial numbers and budget violations. It cannot
  catch a forged score or fold metric, because those are not recomputed.
- **Reused trials are not retrained.** Their recorded results are trusted as written. A
  continued search equals an uninterrupted one only if training gives the same result for the
  same parameters on the same machine, library versions and thread count (fixed seeds,
  `threads: 8`). This is assumed, not proven, for each library: scikit-learn's
  GradientBoosting runs on one thread, while XGBoost, LightGBM and CatBoost use several threads
  and floating-point arithmetic. If a library were not deterministic, an uninterrupted run
  would not be reproducible either. The unfinished trial is evaluated once on resume, just as
  in an uninterrupted run.
- **Wall-clock time decides the stops.** The number of trials in a time-limited search is not
  exactly reproducible between any two runs, interrupted or not. A resume reproduces the
  recorded times, not the machine's speed. For the last trial before an interruption, the
  milliseconds between its end and the next budget check (MLflow logging) are not recorded.
- **Optuna internals.** The sampler-state check reads private attributes of Optuna 5.1's TPE
  sampler. That version is pinned in `uv.lock`. Another Optuna version changes the
  fingerprint, and a version without these attributes stops Stage B before its first trial.
- **MLflow.** Replayed trials are not logged again. If the process stopped between writing the
  journal and writing to MLflow, the last finished trial may be missing from MLflow. The
  journal and `reports/models/tuning.json` are the record.
- **Same machine.** The platform is part of the fingerprint, so a journal cannot move to
  another machine.
- **Code edited during a run.** Each trial's child process imports the code when it starts.
  The code check (A1.13) runs before and after every trial, so a change stops the search and
  the affected trial is not recorded. A change that is made and undone between two checks
  cannot be seen. Do not edit the working tree while Stage B runs.

## 8. Tests (synthetic)

`tests/unit/test_resume.py` uses deterministic synthetic trial outcomes and durations. Time
moves only while a trial runs, so an interrupted-and-resumed search can be compared with an
uninterrupted one field by field. The tests show the following:

- **Identical continuation.** Interruptions were tested at trial 0, at 3 (random phase), at 10
  (first TPE trial), at 11 and 12, for another model type and strategy, for a time-limited stop
  and for an extended time limit. In each case the resumed search has the same trial order,
  parameters, strategy choices, outcomes, sampler states, recorded times, best trial and
  stopping decision as the uninterrupted one.
- **Sampler state.** At every trial, the full random-number states of both generators equal
  the uninterrupted run's. The whole study history is identical too.
- **Unfinished trial.** It runs again with the same proposal. Finished trials are not evaluated
  again, and the journal holds each trial once.
- **Cut-off journal.** A cut-off last line, including a valid and correctly chained record
  missing only its newline, never counts as a finished trial.
- **Refusals.** Changed fingerprints (commit, code, configuration, lockfile, data, library,
  Python, shortlist, sampler seed, search space, strategy options, budget, threads) are
  refused. So are damaged or edited lines (ten kinds), forged records with every digest
  recomputed (sampler state, parameters, strategy choice, trial number, time-limit flag), and
  a trial the budget rule would not have started.
- **Memory stop.** It runs again only with approval, and with the same settings.
- **Failed trials (A1.14).** A failed trial at trial 0, 4 or 12 is recorded, not counted, and
  stops the search; nothing runs after it. A resume without the approval, or with the memory
  approval instead, is refused and writes nothing. With the approval the search goes on, tested
  for failures at trial 0, 4 (before the 10th), 12 and 13 (the attempt that would reach the
  cap), two failures in one search, an extended time limit and a time-limited stop. In each
  case:
  - every failure stopped the search and needed its own recorded approval;
  - no trial ran twice and no parameter changed;
  - every proposal, sampler state and the whole study history equal an independent plain Optuna
    loop with the same seed that tells the failed trials as failed;
  - each trial starts exactly when the one before it ended, so the time is never reset;
  - the limits count completed trials only.

  Forged approvals are refused. In Stage B end to end, a failed trial stops the stage, a resume
  needs the approval, and every refusal writes nothing.
- **Code check (A1.13).** The code is checked before and after every trial. A change before a
  trial stops the search before the trial starts. A change while a trial runs stops the search
  and that trial, complete or failed, is not recorded. Back on the original commit, the search
  continues exactly like an uninterrupted one. One test uses a real git repository and edits a
  source file while a trial runs. `tests/unit/test_provenance.py` covers the check itself:
  edited, new and staged files, configuration, `dvc.yaml`, a documentation-only commit, and
  stage outputs that must not count.
- **Locks.** A second process cannot open a held journal, and the lock of a killed process is
  released.
- **Stage B end to end.** An interrupted Stage B resumes to the uninterrupted result. Every
  refusal writes nothing.

To check that the tests have teeth, safeguards were weakened one at a time on 2026-12-22. Each
time, the tests failed. The weakened safeguards were:
- the sampler-state check, the time carry-over, the operating-system lock and the handling of
  cut-off lines;
- the code checks before and after a trial;
- for failed trials: the stop, telling the failed trial to the sampler as failed, the required
  approval, counting only completed trials, and the time carry-over after a stop.
