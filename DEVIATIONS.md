# Deviations and interpretations

The brief (`theory/STAGE1_BRIEF.md`) is unchanged since commit e73472c. This file records every place where the code departs from the brief or had to choose between readings.

## Deviations

1. **Repository creation.** Section 3.1 says to ask Richard before creating the repository. Richard gave permission in the chat before work started, so Claude created `SoulFireMage/bcr-duet-memory` as public without asking again.
2. **Brief location.** The brief was in the project root. It was moved (not edited) to `theory/STAGE1_BRIEF.md` for the first commit.
3. **Extra files.** `pytest.ini` (registers the `slow` marker for the section 6 test) and `.gitignore` (`.venv/`, `logs/`) were added next to `stage1.py` and `test_stage1.py`.
4. **Reference check.** 58 of 60 cells (96.7%) were within limits on the first attempt, so it passed. The 2 misses are N = 1024, n = 4 damage (smart and random are the same cluster at n = 4): 0.0030 against 0.0018, a factor of 1.67.

## Interpretations

1. **Facts across sizes.** Each network gets one set of 24 facts. The same 24 facts are used at every cluster size and for both cluster types. The brief asks for the same facts across types; reusing them across sizes as well makes the leak and damage curves paired.
2. **Weights across `p`.** For one seed and one `N`, every `p` uses the same standard normal draws; only the scale per block level changes. Fact home blocks, inputs, the 64 damage inputs and the random cluster units come from seed-based streams that do not depend on `p` (but the discard rule in 4.3 step 6 depends on the network, so the kept facts can differ).
3. **Start value of `v`.** The mean over the 8 states after each step (H1 to H8), on the cluster units, scaled to length 1.
4. **Stopping.** The relative error is checked before each Adam step. An edit succeeds if it is below 0.02 after at most 300 steps.
5. **Bootstrap (7.4).** Within each `p` that is kept, networks with a crossing are resampled with replacement (10,000 times); the 95% interval is the 2.5 and 97.5 percentiles. The section 10 rule (drop a `p` if more than 2 of 10 networks have no crossing) is applied to every slope, not only the verdict slopes.
6. **"Both N = 512 slopes" (section 10)** means the smart floor and smart ceiling point estimates at N = 512.
7. **Order test (8).** For a pair, fact B's target is set from the unedited network, the same as A's. Random clusters are drawn once per fact and are the same in both orders. A pair is dropped if any of its 4 edits fails. The table gives the median across pairs, then the median across networks.
8. **Figure after the run.** After the main run (code commit da48783, recorded in `results.jsonl`), only the figure code was changed: the median line is now drawn only where at most 2 of 10 networks have no crossing. Before this change, a single crossing network gave the random floor a misleading "median". The results and the analysis rules did not change.
