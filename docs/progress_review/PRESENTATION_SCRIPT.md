# Phase 2 progress update: script

This goes with `TriECG_Phase2_Update.pptx`, 11 slides. Each slide below has two
parts. **What it means** is for you, so you understand the slide. **Say** is
roughly what you say out loud. You don't have to say it word for word. Read it
a few times and then say it your own way.

Who presents what:

- **Aditya:** slides 1 to 3, about 3 minutes
- **Rohith:** slides 4 to 7, about 5 minutes
- **Anshika:** slides 8 to 11, about 3 minutes

The mic changes hands twice. Aditya passes it to Rohith after slide 3, and
Rohith passes it to Anshika after slide 7. At question time, whoever presented
that part answers. If you don't know an answer, say "We'll check and get back
to you." Don't guess a number.

---

## Background for all three

Read this once even if it isn't your part. People can ask anyone anything.

### What we built in Phase 1

We took a public hospital ECG dataset called MIMIC-IV-ECG. It has 800,035 ECGs
from 161,352 patients. An ECG is a 10-second recording of the heart's
electrical signal. A normal hospital ECG records the heart from 12 angles,
and each angle is called a lead. Lead II is one of those 12. It's the kind of
single lead a smartwatch or a bedside monitor records.

For every ECG we have it in three forms. That's why the project is called
tri-modal.

1. The **signal**, which is the raw recording as numbers.
2. An **image**, which is the ECG drawn as a chart, like the paper printout a
   doctor looks at. We made a clean version and a "scan-like" version that
   looks like a photocopied paper ECG.
3. The **report**, which is the short text written for that ECG.

About 468,000 of the ECGs are linked to a hospital stay. For those we also
know the diagnoses, lab results, and whether the patient died or came back to
hospital later.

We split the patients into three groups. 70% are used for training, 10% for
checking during training, and 20% for the final test. A patient is only ever
in one group, so every test score is on patients the model has never seen.

### The 12 tasks

The A tasks use the hospital-linked ECGs. The B tasks only need the ECG.

- **A1** Diagnose 5 heart conditions: heart attack, AF, conduction problems,
  heart failure and dangerous fast rhythms.
- **A2** Read heart rate, QRS width and QTc from the signal (hospital patients).
- **A3** Guess whether blood test values like potassium or sodium are abnormal.
- **A4** Find where each heartbeat is in the recording.
- **A5** Check whether a signal, an image and a report belong to the same ECG.
- **A6** Predict death or a return to hospital within 30 or 90 days.
- **B1** Same as A2, but on all ECGs.
- **B2** Same as B1, but with noise added to the signal.
- **B3** Find where in the 10 seconds a certain event happens.
- **B4** Same as A5, but on all ECGs.
- **B5** Spot a report that was edited so it no longer matches its ECG.
- **B6** Break all results down by how hard the case is.

### The models

There's one model for each form. The signal model is a ResNet-18 that we
trained from scratch. The image model is a ResNet-50 that was already trained
on normal photos, and we trained it further on ECG pictures. For reports we
used two models. TF-IDF just counts which words appear. BioClinicalBERT is a
language model that has already read a lot of hospital notes.

The **fusion** model looks at all three forms together. Each form goes through
its own model, the outputs are joined, and a small network makes one
decision. We also train a version without the report, because the report
sometimes just states the diagnosis.

### How we train and test

We have 104 different model setups. Each one is trained 3 times with a
different random starting point, called a seed. That's 312 training runs. If
all 3 runs give about the same score, we know the result isn't luck.

While a model trains, we keep checking it on the checking group. When it stops
getting better for 5 rounds, we stop and keep the best version. Then we test it
once on the test patients.

Everything runs on the university's DGX server, which has A100 GPUs. A job
there can only run for 7 days. Our jobs save their progress, and the next job
picks up from where the last one stopped.

### The scores on the slides

- **AUROC:** 0.5 means the model is basically guessing. 1.0 means it's always
  right. Most of our results use this.
- **AUPRC:** a similar score. 1.0 is perfect.
- **F1:** used for finding heartbeats. 1.0 means every beat found and no false
  ones.
- **Error:** how far off a measurement is on average, in its own unit (beats
  per minute or milliseconds).
- **dB:** how strong the noise is. 30 dB is a little noise. 0 dB means the
  noise is as strong as the heartbeat itself.

---

## Aditya: slides 1 to 3

### Slide 1 · Title

**Say:** Hi, we're Anshika, Rohith and Aditya, and our project is
TriECG-Truth. In Phase 1 we built a dataset where every ECG comes in three
forms: the raw signal, a picture of it, and the written report. In Phase 2 we
train models on each of these and on all three together, and we test them on
12 tasks. Today we'll show how far the training has got and our first
results.

### Slide 2 · Training progress at a glance

**What it means:** 104 setups, each trained 3 times, gives 312 runs. "Done"
means the model is trained and has made its predictions on the test patients.
"Evaluated" means we've also calculated the final scores.

**Say:** We have 104 model setups, and each one is trained 3 times, so 312
training runs in total. 256 of them are done. For 79 of the 104 setups we
also have the final test scores. The text, signal and Lead II image models are
finished. The fusion models, which use all three forms together, are training
right now.

### Slide 3 · Single-view models

**What it means:** "Single-view" means the model only sees one form. Green
means finished. Orange means still running. Two image rows are orange because
those runs had to be redone. Rohith explains why.

**Say:** These are the models that only look at one thing. The text models
read only the report. We tried a simple one that counts words and a bigger one
called BioClinicalBERT that understands medical language. The signal models
read the raw recording. We trained them on just Lead II, which is what a watch
records, and on all 12 leads. We also tried the signal as it was recorded and
after cleaning up the noise. Almost all of this is done. The two 12-lead image
rows are still being retrained, and Rohith will explain why.

**Pass the mic:** That's where the training is. Rohith will now go through
the results, starting with the signal models.

**If someone asks:**

- *Why Lead II?* It's the single lead a watch or a hospital monitor records.
  We wanted to see how well one lead does compared to all 12.
- *Why train everything 3 times?* So we know a result isn't luck. The 3 runs
  give very close scores.

---

## Rohith: slides 4 to 7

### Slide 4 · B1 measurements and A4 beat detection

**What it means:** Doctors read a few standard numbers off every ECG. Heart
rate. QRS width, which is how long one beat takes to spread through the heart.
QTc, which is how long the heart takes to reset between beats. Here the model
reads them straight from the signal. The big number is the average error with
12 leads. The smaller one is with Lead II only. The bottom box is about
finding each heartbeat.

**Say:** First we checked the basics. Can the model read the standard numbers
a doctor reads, just from the signal? With all 12 leads, the heart rate is off
by about 1 beat per minute. The QRS width is off by about 3 milliseconds and
the QTc by about 5. With only Lead II it's a bit worse every time. For
comparison, a normal QRS is under 120 milliseconds, so these errors are small.
At the bottom is finding each heartbeat. The model scores 0.91 with 12 leads
and 0.83 with Lead II, where 1 would mean every beat found with no false ones.

### Slide 5 · B2 noise robustness

**What it means:** Real recordings get noisy, from a loose electrode, muscle
movement or electrical hum. We added 8 kinds of noise at different strengths.
Left is no noise and right is the most noise. Grey is a model trained only on
clean signals. Green is a model that also saw noisy signals while training.

**Say:** Real ECGs are often noisy. A loose electrode or the patient moving
can mess up the recording. So we added 8 kinds of noise, from light on the
left to very heavy on the right. At 0 dB the noise is as strong as the
heartbeat. The grey line is a model trained only on clean signals. It drops
from 0.88 to 0.73 as the noise gets worse. The green line is a model that saw
noisy signals during training. It stays at 0.86, and it's just as good on
clean signals.

### Slide 6 · A1 diagnosis, results by input

**What it means:** This compares every type of input on one task, diagnosing
5 heart conditions. Each bar is the average score over the 5 conditions. Also
use this slide to explain the image models and the scan-like mistake we fixed.

**Say:** Before the results, a word on the image models. They look at the ECG
as a picture, the way a doctor does. We used clean pictures and scan-like
ones, because many hospitals only have their old ECGs on paper.

We also caught a mistake in our own data, and fixed it.

One of our tasks is matching. We show the model an ECG picture and a report,
and ask: do these two belong together? Some pairs are real. In the others we
swapped in a different patient's report on purpose, so the answer is no.

The mistake was in how the pictures were made. Every scan-like picture ended
up in a real pair. Every wrong pair had a clean picture. So the model didn't
have to read the ECG or the report at all. It could just think "scan-like
picture, so it's a match" and be right most of the time.

It's like a quiz where every true answer is printed in bold. You can score
well without knowing anything, just by looking for bold text.

We spotted it because the image model scored 0.75 overall, but only 0.50,
which is a coin flip, when we tested it on clean pictures alone. So the score
was coming from the picture style, not from the ECG.

The fix was simple. Wrong pairs now get a scan-like picture half the time
too, so the style gives nothing away. We set aside the 16 training runs that
had learned from the old data and started them again. That's why two image
rows on slide 3 aren't finished yet.

Now the chart. This is diagnosis of 5 heart conditions, and each bar is how
well one type of input does. The report gets 0.77. The picture gets up to
0.80. The 12-lead signal is the best at 0.83. Using all 12 leads is better
than one lead, for both pictures and signals. The fusion model, which Anshika
will explain, gets 0.81. So for now it doesn't beat the signal on its own.

### Slide 7 · A6 risk, death and readmission

**What it means:** From one ECG, can we tell if a patient will die or come
back to hospital within 30 days? Red bars are death and grey bars are coming
back to hospital.

**Say:** This one asks if a single ECG can warn us that a patient is at risk.
The red bars are death within 30 days. The grey bars are coming back to
hospital within 30 days. For death, the ECG does help. The 12-lead signal gets
0.80. For coming back to hospital, every input is close to guessing, between
0.53 and 0.56. That's not surprising, because whether someone comes back
depends on a lot of things an ECG can't show.

**Pass the mic:** So far every model looks at one thing at a time. Anshika
will now talk about the fusion models, which look at everything together.

**If someone asks:**

- *Raw or cleaned signal, which is better?* It depends on the task. Raw is a
  bit better for QTc and cleaned is better for finding beats. We have both in
  our full results.
- *Why not just drop the scan-like pictures?* Because many hospitals only have
  paper ECGs, so the model needs to handle scans. We fixed the pairs instead.
- *Does the mistake affect the other results?* No. The text and signal models
  never see the picture.
- *Why do both report models score the same?* For diagnosis, understanding
  the words didn't beat just counting them.

---

## Anshika: slides 8 to 11

### Slide 8 · Fusion models

**What it means:** Fusion is the main point of the project. It checks whether
looking at all three forms together beats looking at one. The table shows how
far the fusion training has got.

**Say:** The main question in our project is whether looking at the signal,
the picture and the report together does better than looking at just one. The
fusion models answer that. Each form goes through its own model. Then we join
what they found and one small network makes the final decision. We also train
a version without the report, because sometimes the report just says the
diagnosis directly, and we want to see what the model learns from the heartbeat
alone. The 12-lead fusion runs for diagnosis, lab tests and risk are trained.
The rest are training now. These are the slowest runs, several days each.

### Slide 9 · B5 edited reports and A5/B4 matching

**What it means:** In B5 we took real reports and changed one fact, like the
heart rate, so the report no longer matches the ECG. The model has to find
these edited reports. On the right, A5 and B4 are the matching tasks: does
this signal, picture and report belong to the same ECG?

**Say:** For B5, we took real reports and changed one fact, like the heart
rate, so the report no longer matches the ECG. Then the model has to find the
edited ones. The signal on its own gets 0.50, which is guessing, because it
never sees the report. The report on its own already gets 0.98. Fusion, which
sees both, gets 1.00.

On the right are the matching tasks. The model has to say whether a signal, a
picture and a report belong to the same ECG. All 16 models that see only one
form get 0.50. That's what should happen, because with one form there's
nothing to compare. It also shows the scan-like mistake Rohith mentioned is really
gone. The fusion results for matching are still training.

### Slide 10 · Running now and next steps

**Say:** On the left is what's running on the DGX right now, mostly fusion
models. On the right is what's left. We need to finish the last 56 training
runs and get test scores for the last 25 setups. Then we run the statistical
tests and final checks, and write the paper.

### Slide 11 · Thank you

**Say:** That's our update. Thank you, and we're happy to take questions.

**If someone asks:**

- *Why doesn't fusion beat the signal yet?* These are only the first fusion
  results, for 12 leads. The Lead II fusion and the comparison models are
  still training, and they'll tell us more.
- *What if fusion never wins?* That's still a useful finding. It would mean
  combining these forms needs better methods.
- *When will it be done?* Don't give a date. Say it's queued and running on
  its own, and the fusion results come next.
