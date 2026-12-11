# Data format and numerical contract

`data/paired_features.npz` contains no object arrays. Load it using `numpy.load(..., allow_pickle=False)`. The first dimension follows `data/samples.csv` exactly.

| Array | Shape suffix | Meaning |
|---|---|---|
| `xa` | 16 × 9 | Packed AIS features, latest at the last slot |
| `ma` | 16 | AIS validity mask; left padding |
| `ta` | 16 | Retained AIS times relative to decision, seconds |
| `xv` | 100 × 5 | Packed one-second visual history features |
| `mv` | 100 | Video validity mask |
| `delta` | 1 | Actual latest-report age, seconds |
| `h` | 36 | Actual future report queries, seconds; right-padded |
| `valid` | 36 | Valid future-query mask |
| `ba`, `bv` | 36 × 2 | Analytical AIS/video candidates in common channel coordinates, metres |
| `y` | 36 × 2 | Actual future AIS reference positions in the same coordinates |
| `rot` | 2 × 2 | Existing channel-axis rotation |
| `east_scale` | scalar | Frozen east-metric conversion ratio required for original evaluation |

The AIS feature channels are:

1. Along-channel position relative to latest AIS anchor, /100 m.
2. Cross-channel position relative to latest AIS anchor, /100 m.
3. `log1p(preceding retained-report interval /30 s)`; first valid entry has a zero interval.
4. Speed over ground, /10 knots.
5. Along-channel component of the heading unit vector.
6. Cross-channel component of the heading unit vector.
7. `log1p(report age at the decision /30 s)`.
8. Original missing-speed flag.
9. Original missing-course flag.

The visual channels are along/cross displacement from the latest visual position (/100 m), speed (/5 m/s), and along/cross components of the visual motion direction. Encoder positions use source-relative representations; `ba`, `bv` and `y` already use the common AIS-anchor coordinate reference. The two encoders need not share the same internal position origin.

`samples.csv` includes public identifiers, the original fold and its current role: fold 1 test, fold 2 validation, folds 3 and 4 train. Vessels cannot cross roles. Natural cutoff `0` retains the naturally available AIS history; a controlled cutoff `d` retains only reports at or before decision-minus-`d`. Actual age `delta` can be greater than `d`.

An observation-history tensor is not indexed by the number of future reports. Each future query is decoded independently using the same histories. Labels are only read by the loss and evaluation functions. Padded label positions contribute neither loss nor metrics.

The metric pipeline follows the archived implementation: prediction-minus-label in channel coordinates; rotate to east/north; apply the stored east-scale ratio; compute Euclidean distance for ADE and final-query FDE; rotate back to the scoring channel axes for the two directional MAEs. First average valid queries within a sequence, then sequences within a vessel, then vessels. Different cutoff conditions are summarised separately.

`registration_window.npz` contains actual historical AIS/video positions in local metres and their relative times. The window ends at relative time zero; all AIS times lie within [-100,0], every video time is at or before its AIS report with lag at most 2 s. Its expected offset is the mean paired video-minus-AIS position. This is a calculation fixture, not independent held-out registration validation.
