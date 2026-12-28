# Does dark knowledge help a small Bangla sentiment model?

**Short answer:** not in a way I can show here. All three students that learned from the teacher scored higher than the gold-label student on the test set, but the gaps are small, the order is reversed on validation, and the dark knowledge step itself (S4 to S3) lowered the score.

Code and outputs are in `dark-knowledge-assesment.ipynb`. Scores are in `results.json`, and test probabilities are in `results/test_predictions/`.

## A. Checking the data

`load_dataset("khondoker/SentNoB")` returns a single `train` split of 15,728 rows. That is the train, validation and test files joined together, so the obvious way of loading the data trains on the test set. I load the three CSV files separately instead.

The files also overlap. I compared texts after normalizing them and ignoring punctuation, spacing and emoji. **471 of the 1,586 test rows (30%) also appear in train or validation**, so a model could score well partly by remembering sentences.

I applied these rules in order:

| Rule | Train | Validation | Why |
|---|---|---|---|
| Rows before | 12,575 | 1,567 | |
| Also in test | -425 | -63 | Test scores should not reward memory |
| Also in validation | -418 | | Validation picks the epoch and T, so it must be unseen too |
| Same text, different labels | -296 | -2 | One sentence cannot teach two answers |
| Repeats | -1,413 | -17 | Repeated sentences would count more than others |
| **Rows after** | **10,023** | **1,485** | |

The official test set is unchanged at 1,586 rows. It still contains a few repeats of its own.

## C. Results

The teacher is BanglaBERT (4 epochs, learning rate 2e-5, batch 32). Three other settings were all within 0.01 validation macro-F1, so I kept this one. Students are BanglaBERT-small (8 epochs, learning rate 5e-5, batch 32). I did not tune the student settings. Every model keeps the epoch with the best validation macro-F1.

| T (S3, seed 42) | 1 | 2 | 4 | 8 |
|---|---|---|---|---|
| Validation macro-F1 | **0.6516** | 0.6450 | 0.6447 | 0.6394 |

I used **T = 1** for S3 and S4. This means neither student used any extra softening in the final comparison.

| Model | Test macro-F1 | Parameters | CPU latency |
|---|---|---|---|
| Teacher | 0.6686 | 110.6M | 62.4 ms |
| S1: gold only | 0.6351 ± 0.0037 | 13.7M | 14.8 ms |
| S2: gold + teacher's top class | 0.6444 ± 0.0048 | 13.7M | 14.8 ms |
| S3: gold + teacher's probabilities | 0.6424 ± 0.0043 | 13.7M | 14.8 ms |
| S4: S3 with non-top classes averaged | 0.6499 ± 0.0049 | 13.7M | 14.8 ms |

Student scores are the mean ± sample standard deviation over 3 seeds. Latency is the median time for one sentence, including tokenization, on Kaggle's CPU with 2 threads. The students share one architecture, so I measured latency once for all of them. The student has 8 times fewer parameters and is about 4 times faster.

I predicted S3 > S4 > S1 > S2. The test order was S4 > S2 > S3 > S1. I was wrong about S2, and wrong that the split between the wrong classes would help.

## D. Explanation

### D1. The KL gradient and T²

Let $q = \mathrm{softmax}(t/T)$ and $p = \mathrm{softmax}(s/T)$. Then

$$KL(q \,\|\, p) = \sum_j q_j \log q_j - \sum_j q_j \log p_j$$

Only the second sum depends on the student. For a softmax with temperature,

$$\frac{\partial \log p_j}{\partial s_i} = \frac{1}{T}(\delta_{ij} - p_i)$$

so, because $\sum_j q_j = 1$,

$$\frac{\partial KL}{\partial s_i} = -\sum_j q_j \cdot \frac{1}{T}(\delta_{ij} - p_i) = \frac{1}{T}(p_i - q_i)$$

The notebook checks this formula against PyTorch's gradient.

One factor of 1/T is visible. The second is hidden in $p_i - q_i$. For large T and K classes, $\mathrm{softmax}(z/T)_i \approx \frac{1}{K} + \frac{z_i - \bar z}{KT}$, so

$$\frac{\partial KL}{\partial s_i} \approx \frac{1}{KT^2}\big[(s_i - \bar s) - (t_i - \bar t)\big]$$

The gradient shrinks like 1/T². Multiplying by T² cancels this, so the balance between the gold and teacher terms stays about the same when T changes.

Without T² at T = 8, the teacher term would be 64 times smaller: its weight would fall from 0.5 to 0.5/64 ≈ 0.008. **S3 would become almost the same as S1**, trained on half the cross-entropy. The search over T would then really be a search over how much to listen to the teacher. In my final runs T = 1, so T² = 1 and changed nothing.

### D2. What each step adds

| Step | What it adds | Change on test, by seed (42, 43, 44) | Mean |
|---|---|---|---|
| S1 to S2 | The teacher's top class | +0.003, +0.017, +0.008 | +0.0093 |
| S2 to S4 | The teacher's confidence | +0.011, +0.007, -0.001 | +0.0055 |
| S4 to S3 | How the rest is split between the other two classes | -0.012, -0.010, -0.001 | **-0.0075** |

- **S1 to S2** had the largest gain and was positive for every seed. The teacher agrees with the gold label on 90.7% of training rows, so S2 only differs from S1 on the other 9.3%. There, its target is split evenly between two labels. One explanation is that this softens some wrong gold labels.
- **S2 to S4** helped for two seeds out of three. This is the step where the student learns how sure the teacher is.
- **S4 to S3** is the dark knowledge step, and it was negative for every seed. With 3 classes there is only one extra number to learn, the split between two unlikely classes. The teacher puts only 0.107 of its probability there on average, so that split may be mostly noise.

On the test set, the first two steps helped on average and the third did not. D4 explains why I do not treat this as proven.

### D3. Teacher confidence on train and validation

| | Train | Validation |
|---|---|---|
| Average top-class probability (T = 1) | 0.893 | 0.860 |
| Accuracy | 0.907 | 0.720 |

Confidence falls by only 0.03 on unseen data, while accuracy falls by 0.19. On validation the teacher is right 72% of the time but 86% confident, so it is overconfident.

The students learn from its outputs on **training** sentences, which it has already seen with their labels. This makes the soft labels worse in two ways. They are close to hard labels, so S3 and S4 look more like S2. They also partly repeat gold labels the teacher has memorized, instead of showing which sentences are really ambiguous. Raising T makes them flatter but does not bring back that information, which fits with T > 1 not helping on validation.

**Proposed fix:** use out-of-fold soft labels. Split the training set into 5 parts, train 5 teachers on 4 parts each, and label each part with the teacher that did not see it. Every soft label would then come from a teacher that had not seen that sentence. This costs 5 teacher runs, and I have not tested it.

### D4. Are the gaps bigger than the seed variation?

The standard deviation within one student is 0.004 to 0.005. The steps in D2 are 0.005 to 0.009, so they are about the same size or up to twice as big. That is not enough with 3 seeds. The 95% t-intervals for the paired differences all include zero:

| Comparison | Mean ± std | 95% interval |
|---|---|---|
| S1 to S2 | +0.0093 ± 0.0069 | -0.008 to +0.026 |
| S2 to S4 | +0.0055 ± 0.0060 | -0.009 to +0.020 |
| S4 to S3 | -0.0075 ± 0.0061 | -0.023 to +0.008 |
| S1 to S4 (largest gap) | +0.0148 ± 0.0086 | -0.007 to +0.036 |

Validation also disagrees with the test set:

| | S1 | S2 | S3 | S4 |
|---|---|---|---|---|
| Validation (mean of 3 seeds) | **0.6569** | 0.6518 | 0.6508 | 0.6524 |
| Test (mean of 3 seeds) | 0.6351 | 0.6444 | 0.6424 | **0.6499** |

S1 is best on validation and worst on test. Validation scores are slightly too high because they also chose the epoch, but a strong effect should appear in both.

**What I cannot conclude:**

- That distillation helps on this dataset. The evidence points that way on test only.
- That dark knowledge is harmful. S3 was below S4 for all 3 seeds, but the interval includes zero.
- Anything about other teachers. I trained one teacher with one seed, so its own variation is not measured.
- That T = 1 is really best. I chose it with one seed, and its lead of 0.007 is close to the seed variation.
- Anything about tasks with more classes, where the non-top probabilities carry more information.

## E. Errors

The teacher and S3 (seed 42) disagree on 356 test sentences. Against the gold label, the teacher is right on 175, S3 on 107, and neither on 74. These 10 were picked at random with a fixed seed.

| Row | Sentence | Gold | Teacher | S3 | Who is right, and why |
|---|---|---|---|---|---|
| 1040 | সাবাস যমুনা টিভি । ❤ কিন্তু কোনো লাভ হবে না | positive | positive | neutral | **Teacher.** It praises the channel, then says it will do no good. The mixed message may have pulled S3 to neutral. |
| 175 | আপু আমি তো প্রতি দিন হাটা হাটি করি কিন্ত প্যাটের চরভি তো কমেনা | neutral | positive | negative | **Neither.** The writer walks every day but is not losing belly fat. It is a mild complaint, so S3's negative is understandable and the gold label is debatable. |
| 1165 | মহান আল্লাহ বান্দা বিপদে পড়লে ভূলেনা না । কিন্তু অবুঝ বান্দারা বিপদ হতে উদ্ধার হয়ে আল্লাহকে ভূলে যায় | neutral | neutral | positive | **Teacher.** It praises God and criticizes people, which balances out. S3 seems to have followed the praise. |
| 841 | আপনাদের সবার কমেন্ট গুলো মনোযোগ দিয়ে পড়লাম , তাই বলতেছি , জমুনা টিভি কে এইটা বুঝে নিবার দরকার ছিলো যে গানের মধ্যে গালি বয় বলছে নাকি গল্লি বয় বলছে | negative | positive | negative | **S3.** It criticizes the channel for mishearing a song lyric. The polite opening may have misled the teacher. |
| 253 | আলুর দম কি আর ভুনা হয় ? আলুর দম আলুর দম থেকে ই হয় । ভুনা মানে মাংস । একটু বুঝে শুনে জেনে কথা বলবেন | negative | neutral | positive | **Neither.** The writer is telling someone off for not knowing about food. The criticism is in the tone, and most of the words are about cooking. |
| 1500 | কিছুক্ষণের জন্য মনে হয়ছিল আমি সাজেক চলে গেছি | positive | positive | neutral | **Teacher.** "For a moment I felt I was in Sajek" is a compliment, but it has no positive word. It needs to be known that Sajek is a popular travel spot. |
| 70 | আমরা 28 জন গিয়েছিলাম । ব্যাচেলর দের পার হেড 6500 টাকা করে পড়েছিল । ফ্যামিলি হলে 9000 টাকা পার হেড | positive | positive | neutral | **S3, and the gold label looks wrong.** It only lists group size and prices. The teacher gave positive a probability of 0.96. |
| 254 | বড় শিল্পী হয়ে জাহান্নামে যাওয়ার থেকে মাদ্রাসায় পড়ে জান্নাতে যাওয়া ভালো | negative | negative | positive | **Teacher.** It criticizes becoming an artist. S3 may have reacted to ভালো ("good"), which is only used to compare. |
| 629 | আদর করে খাওয়া তো শিখলাম , এইবার ধমকাইয়া , পিটাইয়া কেমনে খাইতে হয় সেইটা শিখান | negative | negative | positive | **Teacher.** The writer asks to be taught how to eat by scolding and beating. It is sarcastic, and S3 seems to have followed the friendly first half. |
| 1339 | বাংলাদেশের ভোজ কোম্পানি আর ইন্ডিয়ারটার একই মেন্যুতে প্রাইসের ডিফারেন্স কত | neutral | positive | neutral | **S3.** It is a plain question about prices. The teacher was wrong with a probability of 0.87. |

Many of these need tone, sarcasm or background knowledge, which the words alone do not show. At least two gold labels are open to question, which puts a limit on how high any model can score here.
