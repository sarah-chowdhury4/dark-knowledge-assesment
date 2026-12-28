# AI usage

I used Claude (Claude Code, model Claude Opus 5.6) throughout this project. It wrote most of the code and the first drafts of the documents. I ran the experiments, made the decisions listed below, and reviewed the work.

## What Claude did

| Part | What it was used for |
|---|---|
| Setup | Planned the repo structure, commit steps and commit messages, and wrote the `.gitignore` |
| A. Data | Found the merged splits, overlaps, repeats and conflicting labels, and wrote the checking and cleaning code |
| B. Predictions | Explained how S1 to S4 differ and gave me a template. It suggested a ranking order from my answers and drafted wording that I edited |
| C. Code | Wrote the losses, training loop, temperature search, test scoring and latency code |
| C. Settings | Suggested the starting settings |
| D. Analysis | Wrote the analysis code, and drafted the gradient derivation and explanations |
| E. Errors | Drafted the reading of each sentence and who was right |
| Checks | Tested the notebook on a small sample before the full run, and recalculated all 13 test scores from the saved predictions |
| Writing | Drafted `REPORT.md` and this file |

## What I did

- Ran the teacher experiments and the final notebook on Kaggle.
- Decided the reasoning behind my predictions: that the teacher's top class alone would not help much, that its confidence would help, and that the split between the wrong classes would help. I committed them before training any student.
- Asked for the data checks to be shown and explained, so that each cleaning rule has a reason.
- Asked for the training settings to be made easy to change, and ran the teacher comparisons.
- Tweaked the training settings to try to find a better score for the teacher.

## Mistakes and limits

- Claude's first cleaning code only removed exact matches. A later check found near-duplicates that differed only in punctuation, spacing or emoji, so the cleaning was changed and the teacher was retrained.
- The student settings are Claude's suggested defaults. They were not tuned.
