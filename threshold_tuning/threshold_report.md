# BeeHave validation-only threshold tuning

- Class mapping: bee present = 1; non-bee = 0
- Decision rule: bee present when probability >= threshold
- Selected threshold: 0.5075232992
- Default threshold: 0.5
- Selection: balanced accuracy, then F1, then score margin
- Validation samples: 2255 (1200 bee, 1055 non-bee)
- Selected-threshold errors: FP=0, FN=0
- Selected balanced accuracy: 1.000000000
- Selected F1: 1.000000000
- Maximum non-bee score: 0.0150535125
- Minimum bee score: 0.9999930859
- Perfect-separation gap: 0.9849395734
- Bootstrap median threshold: 0.5075232992
- Bootstrap 95% percentile interval: [0.5005415951, 0.5075258026]
- Test set used: No

The threshold is frozen before locked testing. It must not be changed in response to test results.
