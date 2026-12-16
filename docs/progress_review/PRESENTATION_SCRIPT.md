# Phase 2 progress update: presentation script

For `TriECG_Phase2_Update.pptx` (11 slides). All numbers match the deck built
on 2026-12-16. Each person speaks in one block, so the mic moves only twice.

| Order | Who | Slides | Topic | About |
|---|---|---|---|---|
| 1 | Aditya | 1–3 | Project, progress, single-view models | 3 min |
| 2 | Rohith | 4–7 | Signal results, image models, the shortcut fix, results compared by input | 5 min |
| 3 | Anshika | 8–11 | Fusion models, report checking, what is next | 3 min |

**Mic handoffs**

- Aditya → Rohith, end of slide 3: *"That's where training stands. Rohith will
  now take you through the results, starting with the signal models."*
- Rohith → Anshika, end of slide 7: *"So far every model looks at one thing.
  Anshika will cover the fusion models, which look at everything together."*
- Questions at the end: whoever owns the topic answers. If nobody is sure, say
  *"We'll check and get back to you."* Do not guess numbers.

---

## Read this first (all three)

### The dataset (built in Phase 1)

- **800,035 ECGs from 161,352 patients**, from MIMIC-IV-ECG, a public hospital
  ECG dataset. 749,112 pass our quality checks.
- An ECG is a 10-second recording of the heart's electrical activity. A
  standard ECG has **12 leads**: 12 views of the same heartbeat from different
  angles. **Lead II** is one of them, and it is the kind of single lead a
  smartwatch or bedside monitor records.
- Every ECG comes in **three forms**, and that is what "tri-modal" means:
  1. **Signal:** the raw numbers, 500 per second for each lead.
  2. **Image:** the ECG drawn as a chart, the way a doctor sees it on paper.
     We drew two versions: a clean one, and a **scan-like** one that looks like
     a photocopied or scanned paper ECG.
  3. **Report:** the short written text that comes with each ECG.
- About **468,000 ECGs are linked to a hospital stay**, so for those we also
  know diagnoses, lab results, and whether the patient died or came back to
  hospital.
- Patients are split **70 / 10 / 20** into training, validation and test. A
  patient is in only one group, so every test score is on people the model
  has never seen.

### The 12 tasks

Track A uses the hospital-linked ECGs. Track B uses the ECG alone.

| Task | In plain words |
|---|---|
| A1 | Diagnose 5 conditions: heart attack, AF/flutter, conduction disorder, heart failure, dangerous ventricular rhythms |
| A2 | Read heart rate, QRS width and QTc (hospital-linked ECGs) |
| A3 | Guess whether lab values (potassium, sodium, calcium, magnesium, creatinine, lactate) are abnormal |
| A4 | Find where each heartbeat is |
| A5 | Do this signal, image and report belong to the same ECG? |
| A6 | Will the patient die, or come back to hospital, within 30 or 90 days? |
| B1 | Same as A2, on all ECGs |
| B2 | Same as B1, with noise added to the signal |
| B3 | Find where in the 10 seconds an event happens |
| B4 | Same as A5, on all ECGs |
| B5 | Spot a report that was edited to contradict its ECG |
| B6 | All results split by how hard the case is |

### The models

- **Signal model:** a ResNet-18 that reads the raw numbers. Trained from scratch.
- **Image model:** a ResNet-50 that already knew everyday photos (ImageNet)
  and was then trained on ECG pictures.
- **Report models:** TF-IDF, which just counts words, and BioClinicalBERT, a
  language model already trained on hospital notes.
- **Fusion model:** each form is read by its own model, their outputs are
  joined, and a small network makes one decision. A second version leaves the
  report out, because a report sometimes states the diagnosis directly.
- **Embedding similarity:** a simple comparison model that checks whether the
  three forms "look alike". Fusion has to beat it.

### How we train and test

- **104 model setups** (task × model type), each trained **3 times** with
  different random starts (seeds 42, 123, 456): **312 training runs**. If the
  3 runs agree, the result is not luck.
- During training we check the model on the validation patients after every
  pass through the data. When it stops improving for 5 passes, we stop and
  keep the best version.
- Scores are on the **test patients only**, averaged over the 3 runs, with 95 %
  confidence intervals.
- Everything runs on the university **DGX server** (A100 GPUs) across three
  accounts. A job is cut off after 7 days, so models save their progress and
  the next job continues from there.

### Words you will hear

| Word | Meaning |
|---|---|
| AUROC | Can the model rank positive cases above negative ones? 0.5 = chance, 1.0 = perfect |
| AUPRC | Similar, but focused on how well the model finds the positive cases. 1.0 = perfect |
| F1 | Balance of "found the right things" and "no false alarms". 1.0 = perfect |
| Error (MAE) | Average size of the mistake, in the measurement's own unit |
| Seed | The random starting point of a training run |
| Preprocessed vs raw | Signal after filtering out noise vs the signal as recorded |
| dB (noise) | Signal-to-noise ratio. 30 dB = light noise; 0 dB = noise as strong as the ECG |

---

## Aditya: slides 1–3

**Your part in one line:** what the project is, how far training has got, and
what the single-view models are.

### Slide 1: Title

- "We are Anshika, Rohith and Aditya. Our project is TriECG-Truth."
- "In Phase 1 we built a dataset where every ECG comes in three forms: the
  signal, a picture of it, and the written report. In Phase 2 we train models
  on each form, and on all three together, and test them on 12 tasks."
- "This update covers training and the first results."

### Slide 2: Training progress at a glance

- "We have 104 model setups. Each is trained 3 times with different random
  starts, so 312 training runs in total."
- "256 of the 312 runs are done, and 79 of the 104 setups are fully
  evaluated on the test patients."
- "The text, signal and Lead II image models are finished. The fusion models
  are training now."

### Slide 3: Single-view models

- "Single-view means the model sees one form only: the report, the signal or
  the picture."
- "Text models read only the report. We tried a simple one that counts words
  and BioClinicalBERT, which understands medical language."
- "Signal models read the raw recording. We trained them on Lead II alone and
  on all 12 leads, on both the filtered and the raw signal, to see what each
  choice changes."
- "Almost everything here is done. The two 12-lead image rows are still being
  retrained; Rohith will explain why."
- Hand the mic to Rohith (line above).

**If they ask**

- *Why Lead II?* "It's the single lead watches and monitors record. We wanted
  to know how far one lead gets you."
- *Why 3 seeds?* "To show the result isn't luck. The 3 runs agree closely."

---

## Rohith: slides 4–7

**Your part in one line:** the signal results, the image models, a shortcut we
caught and fixed, and how the different inputs compare.

### Slide 4: B1 measurements and A4 beat detection

- "First we checked the basics: can the model read the standard measurements
  straight from the signal?"
- "With 12 leads the heart rate is off by 1.1 beats per minute on average,
  the QRS width by 3.3 milliseconds and the QTc by 5.5 milliseconds. The small
  numbers under each are for Lead II alone: always a bit worse."
- "The grey text under each card is the normal range, so you can see the errors are small."
- "At the bottom, A4: finding each heartbeat. The score is 0.91 with 12 leads
  and 0.83 with Lead II."

### Slide 5: B2 noise robustness

- "Real recordings are often noisy: a loose electrode, muscle movement,
  electrical hum. We added 8 kinds of noise at 5 strengths."
- "Left is clean; moving right the noise gets stronger. At 0 dB the noise is
  as strong as the heartbeat."
- "The grey model was trained on clean signals only. It falls from 0.88 to
  0.73. The teal model saw noise during training. It stays at 0.86 and is just
  as good on clean signals."

### Slide 6: A1 diagnosis, results by input

- Start with the image models: "Image models look at the ECG as a picture,
  the way a doctor does. We used clean pictures and scan-like ones, because
  many hospitals only have paper ECGs."
- Then the shortcut: "We caught one problem. In the matching task, every
  scan-like picture happened to be a correct match, so a model could score
  well just by noticing the scan style. We fixed the data so scan-like
  pictures also appear in wrong pairs, and we're retraining the 16 runs that
  used the old data. That's why two image rows on slide 3 were not finished."
- Then the chart: "This compares every input on A1, diagnosing 5 heart
  conditions. Each bar is the average score over the 5."
- "The report scores 0.77, the picture 0.80, and the 12-lead signal is
  highest at 0.83. 12 leads beat Lead II for both pictures and signals."
- "The fusion model, which Anshika covers next, scores 0.81. So it does not
  beat the signal alone yet."

### Slide 7: A6 risk, death and readmission

- "A6 asks: from one ECG, can we tell whether a patient will die, or come back
  to hospital, within 30 days?"
- "For death, yes: up to 0.80 with the 12-lead signal."
- "For readmission, no input does much better than chance, 0.53 to 0.56. That
  makes sense: coming back to hospital depends on many things the heart
  recording cannot show."
- Hand the mic to Anshika (line above).

**If they ask**

- *Raw or filtered: which is better?* "It depends on the task. Raw is a bit
  better for QTc, filtered for finding beats. Both are in our full tables."
- *How did you know it was a shortcut?* "The image model scored well overall
  but at chance on clean pictures alone. That gap gave it away."
- *Does the shortcut affect other results?* "No. Text and signal models never
  see the picture, so their results stand."
- *Why do the two report models score the same?* "On this task, understanding
  the words did not beat counting them."

---

## Anshika: slides 8–11

**Your part in one line:** the fusion models, what they already show, and
what is left.

### Slide 8: Fusion models

- "Fusion models look at the signal, the picture and the report together. The
  main question of the project is whether that beats looking at one form."
- "Each form is read by its own model, their outputs are joined, and one small
  network makes the decision."
- "We also train a version without the report, because the report sometimes
  states the diagnosis outright. That version shows what the model learns from
  the heartbeat itself."
- "The 12-lead fusion runs for diagnosis, labs and risk are trained. The rest
  are training now. These runs are the slowest, several days each."

### Slide 9: B5 edited reports and A5/B4 matching

- "In B5 we took real reports and changed one fact, like the heart rate, so
  the report contradicts its ECG. The model has to find the edited ones."
- "The signal alone can't, 0.50, because it never sees the report. The report
  alone finds most, 0.98. Fusion, signal plus report, gets 1.00."
- "On the right, A5 and B4: do this signal, picture and report belong to the
  same ECG? All 16 single-input models score 0.50. That's expected: with only
  one input there is nothing to compare. It also confirms the shortcut Rohith
  explained is gone. Fusion results for matching are still training."

### Slide 10: Running now and next steps

- Left: "This is what's on the DGX right now: mostly fusion runs."
- Right: "Next we finish the last 56 training runs, evaluate the remaining 25
  setups, run the statistical tests and final checks, and write the paper."

### Slide 11: Thank you

- "Thank you. We're happy to take questions."

**If they ask**

- *Why doesn't fusion beat the signal yet?* "These are the first fusion
  results, 12-lead only. The Lead II fusion runs and the comparison model are
  still training, and they'll show whether combining needs a better method."
- *What if fusion never wins?* "That's still a useful result for the field: it
  says combining these forms needs better methods."
- *When will it finish?* Don't give a date: "It's queued and runs
  automatically. Fusion results come next."
