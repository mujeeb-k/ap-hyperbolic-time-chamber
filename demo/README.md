# Walkthrough exhibit: test case test-V5-12

A static page that replays one held-out test case: two recorded runs, SFT-v2 and GRPO seed 1, take the same business
actions and file differently graded evidence reports. Every value from the replay comes from `site/data/test-V5-12.js`, which
`build_data.py` builds by replaying the stored episodes through this release's environment and grader. The counts under
"This case in the study" are the paper's study-wide results, written into the page.

[View the walkthrough](https://mujeeb-k.github.io/right-actions-walkthrough/). The live site publishes `site/` from this folder.

## View it (static, nothing to build)

```bash
python3 -m http.server 8765 --directory demo/site
```

Then open `http://127.0.0.1:8765/walkthrough.html`. The page loads four files from `demo/site/` (`walkthrough.html`,
`walkthrough.css`, `walkthrough.js`, `data/test-V5-12.js`) and nothing else.

## Rebuild it from this release

Inputs, all in this release: `data/episodes/sft-v2_test-V5-12.json` and `data/episodes/grpo-seed-1_test-V5-12.json`, the
environment and grader (`src/ap_sim/`), the frozen case manifests (`manifests/v2/`), and `scripts/posthoc/posthoc_common.py`,
`scripts/strong_model_check.py`, `scripts/strong_model_sweep.py`, `scripts/phase4/demos.py` and `scripts/verify_release.py`.

```bash
uv sync --frozen --group train          # the train group pins transformers, which builds the tool schemas
uv run playwright install chromium      # the browser-surface replay check reads the rendered pages in Chromium
uv run python demo/build_data.py --inputs public --out /tmp/test-V5-12.js
cmp /tmp/test-V5-12.js demo/site/data/test-V5-12.js
```

`cmp` prints nothing when the rebuild is byte-identical to the shipped file. The build stops with a non-zero exit if any
check fails. Its report is written to `demo/verification/test-V5-12.rebuild.json`.

The public build reruns every check except five, whose results it carries over from the author's build
(`verification/test-V5-12.public.json`). It labels each carried-over result "recorded in the author's build; not rerun"
and never presents one as rerun:

- two checks that read the stored SFT demonstrations (in the data archive): that test-V5-12 is not one of them, and
  that its invoice appears in none of their transcripts. The public build adds a weaker check it does rerun: test-V5-12
  is in the frozen test split, not in the frozen sft split the demonstrations were built from;
- three checks of the tool code against the primary evaluation's commit `01dd084`, which needs the private repository.
  The public build instead compares this release's tool code with `verification/tool_code_01dd084.json`: the sha256 of
  each file's exact bytes at that commit and the release's structural hash (`scripts/verify_release.py`). The copies
  here had comments and docstrings edited for publication, so the structural hash must match, and `PUBLIC_EDITS.json`
  must record the original's sha256 as the fingerprint. These fingerprints are supplied by the author. They let you check
  this code against the author's record; they do not independently authenticate the private commit.

The input files must have the sha256 the author's build recorded, or the build stops.

## Check the page

With the server above running:

```bash
uv run python demo/walkthrough_checks.py /tmp/walkthrough-checks --url http://127.0.0.1:8765/walkthrough.html
```

It checks every step and the report comparison at four screen sizes against the data file, and saves screenshots.

## Full verification (needs material this release does not hold)

`--inputs private` reads the full stored records under `runs/` from the data archive, reruns the two demonstration
checks, and writes the original verification report and `verification/test-V5-12.public.json`. The tool-code checks against
`01dd084` need the author's repository. `compare_builds.py --run` builds both ways and requires the two data files to be
byte-identical except for the record paths (`runs/` versus `data/episodes/`) and the labels of the two demonstration
checks, the only carried-over results that appear in the page's data. The three tool-code checks are in the build report
only.
