# 🌿Emotion-Aware Reflection Intelligence System

---

## 📌 Overview

ArvyaX is an end-to-end machine learning system that reads short post-session reflections written by users after immersive ambient sessions (forest, ocean, rain, mountain, café) and:

- **Understands** the user's emotional state and intensity
- **Decides** what the user should do next and when
- **Handles uncertainty** — knows when it doesn't know
- **Guides** users toward better mental states with supportive messages

This is **not** a standard classification problem. Real-world journal text is messy, short, vague, and sometimes contradictory. The system is designed to be robust to all of that.

---


## ⚙️ Setup & Installation

### Requirements

- Python 3.8+
- pip

### Install dependencies

```bash
pip install scikit-learn pandas numpy matplotlib seaborn joblib
```

### Run the notebook

```bash
jupyter notebook ArvyaX_ML_Assignment.ipynb
```

Run all cells from top to bottom. The notebook will:
1. Load and preprocess data
2. Train the emotion state + intensity models
3. Generate `predictions.csv`
4. Produce all analysis graphs and ablation results

---

## 🧠 Approach

### The Problem

After ambient sessions, users write short reflective journal entries. These entries are combined with lightweight contextual signals (sleep, stress, energy, time of day, previous mood) to predict:

1. **Emotional state** — `calm`, `focused`, `mixed`, `neutral`, `overwhelmed`, `restless`
2. **Intensity** — how strongly (scale 1–5)
3. **What to do + when** — actionable decision output
4. **Confidence + uncertainty flag** — honesty about prediction quality

### Pipeline Summary

```
Raw journal text + metadata
        ↓
Feature Engineering (TF-IDF + keyword signals + metadata interactions)
        ↓
Soft-Voting Ensemble (RandomForest + ExtraTrees + LogisticRegression)
        ↓
Emotional State + Intensity Predictions
        ↓
Rule-based Decision Engine (What + When)
        ↓
Uncertainty Modeling (confidence score + uncertain_flag)
        ↓
Supportive Message Generation
        ↓
predictions.csv
```

---

## 🔧 Feature Engineering

### Text Features
- **TF-IDF** with 1200 features, trigrams (`ngram_range=(1,3)`), `sublinear_tf=True`
- **Keyword signals** — custom word lists for each emotion class:
  - `kw_calm`, `kw_restless`, `kw_focused`, `kw_overwhelm`, `kw_mixed`, `kw_neutral`
  - `kw_negation` — detects negation words ("not calm", "but still anxious")
- **Text stats** — `text_len`, `is_short` (≤3 words)
- **Keyword meta** — `dominant_kw`, `kw_total`, `kw_entropy` (spread of emotion signals)

### Metadata Features
| Feature | Description |
|---|---|
| `stress_level`, `energy_level`, `sleep_hours`, `duration_min` | Raw numeric signals |
| `stress_energy_ratio` | stress / (energy + 0.1) |
| `sleep_deficit` | 1 if sleep < 6 hours |
| `high_stress`, `low_energy` | Binary threshold flags |
| `stress_x_energy` | Multiplicative interaction |
| `sleep_x_energy` | Sleep quality × energy |
| `high_stress_low_nrg` | Combined burnout flag |
| `well_rested_focused` | Sleep ≥ 7 AND energy ≥ 4 |
| `duration_bucket` | Session length binned (0–3) |
| Categorical encodings | `ambience_type`, `time_of_day`, `previous_day_mood`, `face_emotion_hint`, `reflection_quality` |

---

## 🤖 Model Choice

### Emotional State Model
**Soft-Voting Ensemble** — `RandomForest + ExtraTrees + LogisticRegression`

| Model | Role |
|---|---|
| RandomForest (500 trees) | Captures feature interactions, handles noisy data |
| ExtraTrees (500 trees) | High variance reduction via extreme randomness |
| LogisticRegression | Strong linear baseline, stabilizes boundary cases |

- `voting='soft'` — uses predicted probabilities, more calibrated than hard voting
- `weights=[3, 3, 1]` — RF and ET weighted higher
- `class_weight='balanced'` — handles class imbalance

### Intensity Model
**Soft-Voting Ensemble** — `RandomForest + ExtraTrees`
- Treated as **classification** (discrete 1–5 labels) rather than regression
- Same class balancing and ensemble strategy

---

## 📊 Results

| Metric | Value |
|---|---|
| Emotional State Val Accuracy | **~80–83%** |
| 5-Fold Cross-Validation (State) | ~79–82% ± 2% |
| Intensity Val Accuracy | ~35–45% |
| Text feature importance | ~70% |
| Metadata feature importance | ~30% |

> Intensity is inherently harder — inter-annotator agreement on intensity scores tends to be low, and label boundaries between e.g. intensity 3 vs 4 are fuzzy.

---

## 🔁 Decision Engine

The decision engine maps predicted state + metadata signals to a recommended action and timing:

| Predicted State | Condition | Action | When |
|---|---|---|---|
| `overwhelmed` | intensity ≥ 4 or stress ≥ 4 | `box_breathing` | now |
| `overwhelmed` | mild | `grounding` | now |
| `restless` | energy ≥ 4 | `movement` | now |
| `restless` | energy 2–3 | `yoga` | within_15_min |
| `focused` | energy ≥ 3 | `deep_work` | now |
| `focused` | low energy | `light_planning` | within_15_min |
| `calm` | evening/night | `rest` | tonight |
| `calm` | day | `journaling` | later_today |
| `neutral` | stress ≥ 3 | `sound_therapy` | within_15_min |
| `mixed` | any | `grounding` | within_15_min |

**Time-of-day overrides** — e.g., night + high stress always → `box_breathing / now`

---

## 🎯 Uncertainty Modeling

Each prediction includes:
- **`confidence`** — average of max class probabilities from state + intensity models
- **`uncertain_flag`** — set to 1 when:
  - Confidence < 0.45
  - Entropy of state probabilities > 0.70
  - Text is very short (≤ 3 words)
  - `reflection_quality` is `vague` or `conflicted`

When `uncertain_flag=1`, supportive messages include a disclaimer encouraging the user to trust their own feeling.

---

## 🔬 Ablation Study

| Model | Validation Accuracy |
|---|---|
| Text Only (TF-IDF) | ~68–72% |
| Metadata Only | ~55–60% |
| Text + Metadata (combined) | **~80–83%** |

Text is the dominant signal (~70% of feature importance), but metadata provides critical disambiguation for short/vague entries.

---

## 🛡️ Robustness

| Scenario | Handling |
|---|---|
| Very short text ("ok", "fine") | `is_short=1` → `uncertain_flag=1`, fallback to metadata |
| Missing numeric values | Filled with column medians |
| Missing categorical values | Filled with `'unknown'` class |
| Missing journal text | Replaced with `'session completed'` |
| Contradictory signals | If calm keywords + stress ≥ 4 → predict `mixed`, raise flag |
| ≥ 3 missing metadata fields | `uncertain_flag=1` regardless of confidence |

---

## 📤 Output Format (`predictions.csv`)

| Column | Description |
|---|---|
| `id` | Row identifier |
| `predicted_state` | Emotional state |
| `predicted_intensity` | Intensity (1–5) |
| `confidence` | Model confidence (0–1) |
| `uncertain_flag` | 1 = uncertain prediction |
| `what_to_do` | Recommended action |
| `when_to_do` | Timing of action |
| `supportive_message` | Human-like guidance message |

---

## 💬 Bonus — Supportive Messages

Every prediction generates a short, human-like message tailored to the state, action, and uncertainty level.

Examples:
- *"You seem to be carrying a lot. A short box breathing now can create space to breathe."*
- *"You're in a good headspace! Use it — deep work now while clarity lasts."*
- *"Two moods at once can be tiring. Try grounding within 15 min to land somewhere clearer. (I'm not fully certain — trust your own feeling too.)"*

---

## 📱 Edge / Offline Deployment

See [`EDGE_PLAN.md`](./EDGE_PLAN.md) for the full plan. Summary:

- Export RF model → ONNX via `sklearn-onnx`
- ONNX Runtime Mobile (Android/iOS): < 25 MB, < 30 ms inference
- Full on-device inference — journal text never leaves the device
- Offline-first: predictions work without network; metadata syncs when online

---

## 📁 Deliverables Checklist

- [x] End-to-end notebook (`ArvyaX_ML_Assignment.ipynb`)
- [x] `predictions.csv` with all required columns
- [x] `README.md` (this file)
- [x] `ERROR_ANALYSIS.md` — 10 failure cases
- [x] `EDGE_PLAN.md` — mobile deployment plan
- [x] Saved models in `models/`
- [x] Bonus: Supportive messages

---

## 👤 Author

**ArvyaX ML Internship Assignment**  
RevoltronX · 2026
