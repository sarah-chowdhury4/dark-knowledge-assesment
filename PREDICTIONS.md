# Predictions

Written before training any student. At this point I have only trained the
teacher (validation macro-F1 0.6797).

## Predicted ranking (test macro-F1, best to worst)

1. S3
2. S4
3. S1
4. S2

## Reasons

- **S1 vs S2:** I expect S1 to do better because the teacher is wrong sometimes, and the student will be learning the mistakes.
- **S2 vs S4:** I expect S4 to do better because it includes the confidence score from the teacher which I think will outweigh the mistakes.
- **S4 vs S3:** I expect S3 to do better because it shows which wrong class is more plausible.

## Size of the differences

I expect the gaps to be smaller than the variation between seeds,
because All students use the same architecture and sentences.

## What would prove me wrong

- S2 scoring above S1 on average across the 3 seeds.
- S1 matching or beating S3, which would mean soft labels did not help.
- S4 matching S3, which would mean the split between the wrong classes added
  nothing.