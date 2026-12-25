# Headcounter Beta 0.2

Counts the people in an overhead crowd photo, in the browser. No API, no libraries, no uploads.

**Try it: https://jonjiv.github.io/headcounter/**

## Run it

```bash
python3 -m http.server 8765 --bind 127.0.0.1
```

Then open http://localhost:8765. Choose, drop or paste a photo, or pick one of the examples if you have them.

The three example photos are not in this repository because they belong to their photographers. The app works without them;
`tools/evaluate.js` and `tools/train.swift` need them in a `Crowd examples` folder.

## Check the count

Pass the cursor over a ring to confirm it is a person (on a touch screen, tap it). It turns pink, and the panel shows how
many heads you have checked. If a ring is not a person, turn on **Correct by hand** and click it to remove it. Heads you
add yourself stay yellow and count as checked.

## How it counts

A small neural network (about 695,000 parameters), trained from scratch for this project, looks at the photo in overlapping
sections and predicts where each head is and how large it is. Overlapping marks are merged and the rest are tallied.
Before counting, the app estimates the typical head size and rescales the photo if needed.

- `js/engine.js`: the network, a hand-written WebAssembly SIMD kernel, and the merging step
- `js/model.js`: the trained weights
- `js/app.js`: the interface and Web Workers

## Accuracy

Compared with hand-placed marks, one per head (`tools/labels`).

| Photo | Hand count | App count | Difference |
|---|---|---|---|
| Theatre | 217 | 224 | +3% |
| Stadium | 725 | 731 | +1% |
| Festival, hand-labelled parts | 925 | 939 | +2% |
| Festival, whole photo | about 2,100 (rough estimate) | 2,171 | not measurable |

**The model was trained on these same photos, so that table flatters it.** Two stricter tests:

- **Unseen parts of the same photos** (a quarter held back): at the shipped settings, counts were 2 to 9% low and about 86% of marks matched.
- **A photo it never saw** (trained without the stadium): 761 against 725, or 5% high, but only 64% of marks were on
  real heads and 32% of heads were missed. The total was close partly because those errors cancel out.

Expect new photos to behave like the last test. Labelling a few more kinds of crowd and retraining is the best way to improve it.

Reproduce the first table with `node tools/evaluate.js` (macOS). To retrain, see the notes at the top of `tools/train.swift`.
