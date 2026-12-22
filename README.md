# ILDR: Geometric early detection of grokking

Grokking: a network fits its training set early, then generalizes much later. **Can the representations tell us before validation accuracy does?**

[Paper (arXiv 2604.20923)](https://doi.org/10.48550/arXiv.2604.20923) · [Notebook](ILDR_scripts.ipynb)

## Idea

If a model is about to generalize, held-out inputs of the same class should pull together and different classes should push apart.

```
ILDR = mean squared distance between class centroids
       ─────────────────────────────────────────────
       mean squared distance to own class centroid
```

It is Fisher's discriminant criterion without the projection: no eigendecomposition, one scalar.

```python
z = model.get_repr(x)                       # held-out inputs, layer before the head
groups = [z[y == c] for c in y.unique()]
groups = [g for g in groups if len(g) > 1]
mu = torch.stack([g.mean(0) for g in groups])
intra = torch.stack([((g - m) ** 2).sum(-1).mean() for g, m in zip(groups, mu)]).mean()
inter = (torch.pdist(mu) ** 2).mean()
ildr = inter / (intra + 1e-8)
```

**Flag:** the first step where ILDR exceeds 2.5× its value at step 3000.

## How it was built

The starting gap: weight norm and gradient statistics watch parameters and the optimizer. Generalization should show up in the representations, so measure those.

### Step 1. A task with a known answer

Every input pair is enumerated, labelled, shuffled with a seeded generator and split. Nothing is sampled from outside, so there is no label noise.

```python
pairs  = [(a, b) for a in range(p) for b in range(p)]    # division skips b = 0
labels = [(a * b) % p for a, b in pairs]
idx    = torch.randperm(len(pairs), generator=rng)
split  = int(len(pairs) * frac)                          # 30% train by default
```

S5 works the same way: 120 × 120 permutation pairs, labelled by their composition.

### Step 2. A model that exposes its representation

A small transformer reads `[a, b, =]`. The only special requirement is a way to get the vector at `=` before the classifier.

```python
def get_repr(self, x):                  # x: (batch, 2)
    x = torch.cat([x, eq_token], 1)     # append "="
    h = self.token_embed(x) + self.pos_embed(positions)
    return self.transformer(h)[:, -1]   # vector at "="

def forward(self, x):
    return self.head(self.get_repr(x))
```

### Step 3. The metric

Fisher's criterion uses two d × d scatter matrices. ILDR keeps one number from each: centroid spread and within-class spread. It scores up to 1,500 held-out examples and skips classes with fewer than two samples.

### Step 4. One loop, every signal

All detectors read the same training run, so none of them gets a luckier trajectory.

```python
for step in range(1, steps + 1):
    loss = F.cross_entropy(model(xb), yb)
    opt.zero_grad(); loss.backward()
    update_grad_ema(alpha=0.99)         # Grokfast signal, never fed back
    opt.step()
    if step % 100 == 0:
        log(train_acc, val_acc, ildr, intra, inter,
            weight_norm, spectral_entropy, grad_ema_norm)
```

`intra` and `inter` are logged separately to show *why* ILDR moves, not just that it does.

### Step 5. Turn curves into decisions

At step 3000, after early transients, each signal stores a baseline. A flag is the first crossing.

| Signal | Flag when |
|---|---|
| ILDR | above 2.5× baseline |
| Weight norm | below 75% of baseline |
| Gradient EMA | below 50% of baseline |

Spectral entropy is logged for diagnosis only.

### Step 6. Try to break it

| Question | Experiment |
|---|---|
| Is it luck? | 8 seeds |
| Is it one task? | add, multiply, divide, S5 |
| Is it one setting? | modulus, depth, train fraction |
| Is it stable afterwards? | 30,000-step run |

Each experiment is one function: build data, train, record flag steps, save a CSV and plots.

### Step 7. Try to use it

Stop at the flag, measure the overhead, then change learning rate or weight decay at the flag and see whether grokking moves.

### Design choices

| Choice | Why | Cost |
|---|---|---|
| Representations, not weights | Closest to what generalizes | Needs labelled held-out data |
| Scalar scatter | Cheap, nothing to fit | Ignores direction and class size |
| Relative threshold | Comparable across runs | Cannot fire before step 3000 |
| Passive baselines | All signals share one trajectory | Grokfast is not tested as an optimizer |

## Setup

Transformer encoder (1 layer, d=128, 4 heads), input `[a, b, =]`. AdamW, lr 1e-3, weight decay 1.0, batch 512. Modular multiplication, p=97, 30% train, unless noted. **Grok** = first logged step with held-out accuracy above 95%.

## Results

Numbers are as reported in the paper. **Lead = grok step − flag step**; positive means early. WN = weight norm, GF = Grokfast, — = not reported or never fired.

### 1. Seeds

| Seed | Grok | ILDR lead | WN lead | GF lead |
|---|---|---|---|---|
| 0 | 5300 | +500 | −200 | +2200 |
| 1 | 5400 | +1000 | −300 | +2300 |
| 2 | 5900 | +1300 | −900 | −6500 |
| 3 | 4700 | +800 | −500 | −5800 |
| 42 | 5000 | +1000 | −300 | +1900 |
| 123 | 5200 | +1100 | −400 | −300 |
| 777 | 5100 | +1200 | −500 | −4400 |
| 9999 | 4200 | +700 | −500 | −4300 |
| **Mean ± std** | | **950 ± 250** | −450 ± 200 | −1862 ± 3532 |

### 2. Operations

| Operation | Grok | ILDR lead | WN lead | GF lead |
|---|---|---|---|---|
| Add | 4400 | +400 | −700 | −3000 |
| Multiply | 3900 | +400 | −700 | −3000 |
| Divide | 9100 | +2900 | −700 | −800 |

A separate baseline-comparison run gave add 4800 / +700 / −500 / −4300; multiply and divide matched.

### 3. Permutation group S5 (2 layers, d=256)

| Grok | ILDR lead | WN lead | GF lead |
|---|---|---|---|
| 20200 | +14800 | +12600 | +12500 |

All three signals lead here. ILDR is first by 2200 steps.

### 4–6. Modulus, depth, train fraction

| Setting | Grok | ILDR lead | WN lead | GF lead |
|---|---|---|---|---|
| p=43 | 6500 | +1800 | −1000 | — |
| p=67 | 8500 | +2600 | −600 | — |
| p=97 | 3900 | +500 | −700 | −5700 |
| p=113 | 4500 | +800 | −600 | −600 |
| 1 layer | 5000 | +800 | −500 | −13600 |
| 2 layers | 3700 | +300 | −800 | −4900 |
| 4 layers | 3600 | +400 | −600 | −1000 |
| 20% train | 15800 | +3400 | −1100 | — |
| 30% train | 3800 | +500 | −700 | −700 |
| 40% train | 3000 | **−500** | −800 | −700 |
| 50% train | 3100 | **0** | −2300 | 0 |

The lead vanishes when grokking is fast. At 40–50% it happens near the step-3000 baseline, so the detector has little or no room to fire early.

### 7. After grokking

One run to 30,000 steps: grok 5100, ILDR lead +1300.

| | Before grok | After grok |
|---|---|---|
| Coefficient of variation | 121.8% | 61.6% |
| Variance, after ÷ before | | 1696 |

Relative fluctuation falls. Absolute variance **rises**, because ILDR settles at a much larger value.

### 8. Early stopping (flag + 200 steps)

| Seed | Grok | Stop | Steps saved | Val. accuracy at stop |
|---|---|---|---|---|
| 0 | 4800 | 4200 | 600 (12.5%) | 35.2% |
| 1 | 5200 | 4200 | 1000 (19.2%) | 31.6% |
| 2 | 5100 | 4600 | 500 (9.8%) | 36.5% |
| 42 | 5900 | 4100 | 1800 (30.5%) | 7.1% |
| 123 | 3700 | 3700 | 0 (0%) | 99.3% |

**Not usable as a stopping rule.** Four of five runs stop before the model generalizes.

### 9. Cost

A training step takes 3.31 ms. ILDR at 1,000 samples takes about 82 ms.

| Log every (steps) | 50 | 100 | 200 | 500 | 1000 |
|---|---|---|---|---|---|
| Overhead | 82.5% | 41.3% | 20.6% | 8.3% | 4.1% |

### 10. Intervention at the flag (reverted after 500 steps)

| Config | Seed 42 | Seed 0 | Seed 1 | Mean grok |
|---|---|---|---|---|
| Baseline | 6400 | 4800 | 5500 | 5567 |
| LR ×5 | 5200 | 4400 | 5100 | 4900 |
| Weight decay ×3 | 5600 | 4500 | 4900 | 5000 |
| Both | 5300 | 4500 | 5200 | 5000 |
| LR ÷10 | — | 14000 | — | 1 of 3 grokked |
| Weight decay ÷10 | 15900 | 14400 | 18500 | 16267 |

The timing of grokking can be moved in both directions. This does not yet show the ILDR step is special: there is no control that intervenes at an unrelated step.

## Takeaways

- **Holds:** on modular arithmetic at 30% train, ILDR fired before grokking on all 8 seeds.
- **Does not hold:** a guaranteed lead (40–50% train), or predicting when generalization completes.
- **Open:** threshold sensitivity, noisy or large-class tasks, the placebo-timing control.
