# Accuracy

These benchmarks were used to choose Keyscribe's models and settings. The scripts are in `tests/`, and [TESTING.md](TESTING.md) explains how to re-run them.

Treat the numbers as a comparison between settings, not as a promise for every song. A dense band mix still scores lower.

## Piano notes

**Test set.** Until 1.4 the benchmark was seven pieces played by a synthesizer. Every setting scored over 99% on most of it, so it could no longer show what was better. Since 1.5 the benchmark is real concert recordings from [MAESTRO v3](https://magenta.tensorflow.org/datasets/maestro), made on a piano that logged every key (`tests/make_realbench.py`):

- ten clips from its validation split were used to choose settings;
- sixteen clips from its test split were kept aside: ten for the table below, and six more to confirm the one choice the ten had influenced (see "band").

The transcription models were trained on MAESTRO's training split, so the clean recordings are the easiest case they can meet. The other conditions are not:

| Condition | What it simulates |
|---|---|
| clean | The concert recording itself |
| phone | A phone in the room: reverb, narrow band, noise, a 64 kbit/s MP3 |
| band | Strings, bass, guitar and drums 9 dB below the piano, as imperfect separation leaves behind |

**Metric.** Note F1 from `mir_eval`: the right key within 50 ms. "+ lengths" also asks for the right end (within 50 ms or 20% of the note).

Ten recordings kept aside, 26 seconds each, 2,779 notes (`bench_piano.py run --seconds 26`):

| Recording | Setting | Notes 1.4 (F1 %) | Notes 1.5 (F1 %) | + lengths 1.4 | + lengths 1.5 |
|---|---|---|---|---|---|
| phone | Fast | 96.1 | **96.4** | 75.1 | 75.4 |
| phone | High | 95.1 | **96.4** | 58.5 | **75.4** |
| phone | Maximum | 94.8 | **96.4** | 58.3 | **75.4** |
| band | Fast | 90.2 | **90.8** | 71.7 | 72.0 |
| band | High | 92.2 | 92.1 | 70.5 | **72.6** |
| band | Maximum | 92.3 | 92.1 | 70.5 | **72.6** |
| clean | Fast | 98.3 | **98.4** | 83.3 | 83.4 |

High and Maximum of 1.4 were not measured on the clean recordings.

**With a singer.** Six other recordings kept aside, 16 seconds each, with a sung voice mixed in 4 dB louder than the piano (reverb, compression, MP3) and removed again by BS-RoFormer:

| Read as in | Notes (F1 %) | + lengths |
|---|---|---|
| 1.4 Fast (one pass) | 95.0 | 74.6 |
| 1.4 High (voting) | 93.4 | (not measured) |
| **1.5, every setting** | **95.3** | 75.1 |

The voice is synthesized from real speech, as in [Voice and piano](#voice-and-piano).

**What this shows**

- **High and Maximum were worse than Fast on a piano recorded with a phone**, on 7 and 8 of the 10 recordings, and their note lengths were far worse. In 1.5 they are as good as Fast there.
- **Fast itself gained little** (0.2 points on phone recordings, 0.6 with a band). Transkun was already good; what 1.4 added around it was not.
- **With a band around the piano, voting is worth it.** High and Maximum find the same notes as in 1.4 and get more of the lengths right. In these tests the band is what a separation leaves behind; High also separates the piano better than Fast ([Piano isolation](#piano-isolation)), which this table does not show.
- **"Band".** On four of the tuning clips, one stricter pass was as good as voting (96.5 against 96.4). On the ten recordings above it was a point worse, so voting stayed. Because those ten had now influenced a choice, it was checked on six recordings never used before: voting 89.7, one stricter pass 88.8, one pass as it is 88.5.

**How notes are decided since 1.5**

- **A piano on its own** (solo, or with a singer who has been removed) is read once by Transkun, at every setting. Transkun is a little too careful by itself, so doubtful notes are kept from a slightly lower certainty than it uses on its own (`PIANO_READING` in `quality.py`).
- **A piano pulled out of a band** needs the opposite: what is left of the other instruments looks like notes. Fast asks for a little more certainty. High and Maximum read the recording three times, with the 16-second windows of the network cut at other places, and keep the notes all three found.
- 1.4 voted at High and Maximum for every recording. That helped with a band, but a piano on its own lost more right notes than wrong ones.
- **Note lengths always come from Transkun.** hFT-Transformer set them at High and Maximum since 1.2, because its ends were better on synthesized pieces. On real recordings they were right for 55% of the notes, Transkun's own for 68 to 69%.

**Tested and not used**

- **Averaging instead of voting.** Transkun's scores for every possible note, averaged over the recording as it is, a semitone up and a semitone down, or over shifted copies, and decided once: no better than one pass (96.6 to 96.9 against 96.9 to 97.0 on the tuning clips).
- **Second opinions from other models.** hFT-Transformer, Aria-AMT and the noise-robust model of [Edwards et al.](https://arxiv.org/abs/2402.01424) were allowed to move Transkun's certainty about doubtful notes. The gain was 0.1 points at most. hFT-Transformer and Aria-AMT are therefore gone from Keyscribe, which also makes High and Maximum faster and about half a gigabyte smaller.

## Rhythm

**Test set.** [(n)ASAP](https://github.com/CPJKU/asap-dataset) matches concert performances note by note to the printed scores. `tests/bench_rhythm.py` reads one performance each of 72 pieces, from Bach to Prokofiev, and asks how many notes land where the composer wrote them. The beats are given (blurred like a beat tracker's), so only the reading between the beats is measured.

| | 1.4 | 1.5 |
|---|---|---|
| Notes that start at the right place in the beat, all 72 pieces | 81 to 84 % | **90.0 %** |
| The same, on pieces not used while building it | 83.4 % | **89.3 to 89.9 %** |
| Pieces in 6/8, 9/8 or 12/8 told apart from 2/4, 3/4 and 4/4 | 84 % | **93.5 %** |

These are concert performances with a lot of rubato. Songs with a steady beat are easier.

**What changed.** 1.4 rounded each beat to its best-fitting grid by itself. 1.5 reads the whole song at once and weighs how far a note is from its place against how common that rhythm is and how evenly this song is played (`music/rhythm.py`).

**Time signature and bar lines.** `tests/bench_meter.py` performs songs from the OpenScore Lieder corpus with a drifting tempo, renders piano and voice, and runs the real beat tracker (Beat This!) on the audio. The songs are in 4/4, 3/4, 2/4 and 6/8 in similar numbers.

| | 1.4 | 1.5 |
|---|---|---|
| Right time signature, 56 songs kept aside | 68 % | **80 %** |
| Right time signature, 112 songs used for tuning | 55 % | **72 %** |
| Bar lines in the right place (F1), kept aside | 81.8 % | **84.3 %** |

The biggest mistakes of 1.4 came from the pulse, not the meter. The tracker often follows the 8th notes of 6/8, and halving that tempo turned the song into 3/4. It also often follows the half notes of 4/4, which became 2/4. Now the bars the tracker hears decide how its beats are grouped. Many of the remaining mistakes are 2/4 against 4/4, which sound alike. The test has as many songs in 2/4 as in 6/8, but most songs people transcribe are in 4/4, so Keyscribe writes 2/4 only when there is more evidence for it. The time signature can be changed in the Adjust panel.

**Tested and not used**

- **A second voice per hand** for notes held under a melody. The transcription tells when a key was let go, not when the composer ends the note: a second voice would have been right about 30% of the time.
- **Other rules for note lengths.** Filling small gaps up to the next note, as before, stayed the best of the rules tried: about 81% of lengths right with the starts and hands given.

## Voice and piano

The numbers in this section were measured with 1.3 and 1.4, when High still used hFT-Transformer.

Keyscribe is made above all for songs with one singer and a piano, so 1.3 added a benchmark for exactly that (`tests/make_vpbench.py`, `tests/bench_vp.py`).

**Test set.** Eight songs of about a minute each, 3,300 piano notes in total:

- the openings of songs by Franz Schubert, Louise Reichardt and Emilie Mayer, from the OpenScore Lieder Corpus;
- three accompaniments written for the test (Alberti bass, broken chords, a pop ballad).

The piano parts are played with sustain pedal and a little human timing on two sampled pianos (Salamander Grand and FluidR3). The voice sings the song's melody: real speech from LibriSpeech, turned into singing with the WORLD vocoder, because the separation model ignores a synthetic voice (an additive "ah" voice was left in the piano track almost untouched). Each song is mixed two ways:

| Mix | What it simulates |
|---|---|
| plain | The voice 2 dB over the piano, light room reverb |
| released song | The voice 6 dB over the piano with a long reverb of its own, bus compression, a 128 kbit/s MP3 |

**Notes.** Note F1 as above, mean over the eight songs (six released-song mixes, two plain):

| Method | Notes (F1 %) | + lengths (F1 %) |
|---|---|---|
| The piano alone, without the voice (upper bound) | 99.6 | 40.2 |
| Fast: the separated accompaniment | 99.4 | 39.1 |
| High | 99.4 | 38.4 |
| High as in 1.2 (note ends from hFT-Transformer, even under the pedal) | 99.4 | 20.7 |
| The original mix, voice and all | 90.1 | 35.3 |
| Fast + "Recover muffled notes" | 99.3 | 39.1 |

**What this shows**

- **The vocal separation costs very little here.** Even in the released-song mixes, transcribing the separated accompaniment comes within 0.2 points of transcribing the piano alone. Transcribing the mix instead adds hundreds of false notes: the singer's notes and their overtones.
- **Note lengths under the pedal.** hFT-Transformer was trained to end a note where the pedal lifts. With pedalled accompaniments that made High's note lengths far worse than Fast's. Since 1.3 the note ends come from Transkun while the pedal is down, which brings correct lengths from 20.7% back to 38.4%. Lengths remain the weakest part of every transcription (the piano alone reaches only 40%), because a pianist's key releases under the pedal do not leave much trace in the sound.
- **"Recover muffled notes" found nothing to recover.** The option compares the separated piano with a transcription of the original mix and puts back notes the separation lost, using the sung pitch to tell the singer from the piano. On this benchmark the separated track never lost a note the mix transcription had, so every note it added was wrong; it is tuned so cautiously that it now adds almost none (F1 99.3 against 99.4). It stays an experimental option, off by default, for real recordings where the separation muffles the piano more than in these mixes.

## Repeated bars

Music repeats, and a transcriber makes slightly different mistakes in each repeat. Keyscribe groups bars that are near copies of each other and makes them agree, but only where the audio supports it: a note is put back only where the spectrum shows that key being struck, and a stray note is removed only where it does not.

**The audio test** (`ml/evidence.py`). For a candidate note it compares the spectrum just after and just before the moment, at the note's first six overtones: they must appear at that moment and stand out from the spectrum a quarter tone either side. How well this tells real notes from wrong ones (AUC, 1.0 = perfect, 0.5 = chance) on the separated accompaniment:

| Real notes against… | AUC |
|---|---|
| a neighbouring key at the same moment | 0.93 |
| the octave below a played note | 0.89 |
| the same key at another beat | 0.90 |
| the octave above a played note | 0.50 |

A frame-by-frame onset measure we tried first could not tell a note from its neighbour at all (AUC 0.4). The octave above a played note cannot be told apart from the spectrum: every overtone it has, the lower note has too. So a note that only some repeats have is put back only when few bars lack it, and never when the bars that lack it all play another note there instead (that is a real variation, such as a different bass note).

**Results**, on the true beat grid, so that the sheet is compared bar for bar:

| Transcription | Notes at the right place (F1 %) | Truly identical bars written identically | Bars exactly right |
|---|---|---|---|
| Fast | 99.4 | 89 % | 91 % |
| Fast + repeated bars | **99.6** | **96 %** | **94 %** |
| True notes with random mistakes in every repeat | 93.0 | 3 % | 17 % |
| …+ repeated bars | **96.8** | **64 %** | **62 %** |

The second pair is the case users describe: the true notes with a missed note, an extra note a step away, or an onset an eighth early or late, different in every repeat (5%, 3% and 3% of notes). Making the repeats agree removes more than half of those mistakes. On the real transcriptions there were fewer mistakes to fix, and the step changed little else; in the Alberti-bass song every repeated bar came out identical (69% before).

## Tuning

The transcription models were trained on well-tuned concert grands. A home piano that has drifted flat, a recording that was sped up or slowed down, or a song tuned to another reference pitch falls between the keys they know.

**Test** (`tests/bench_tuning.py`). The seven clean piano pieces, resampled so that every pitch moves by some cents (100 cents = a semitone), transcribed by Transkun as they are and again through Keyscribe's tuning correction (`ml/tuning.py`, since 1.4): the tuning is measured from the spectral peaks, and a recording more than 12 cents off is resampled to concert pitch for the transcribers.

| Piano is off by | Notes found, as it is | Note F1, as it is | Note F1, corrected | Tuning measured |
|---|---|---|---|---|
| 0 cents | 99.5 % | 99.7 | (left alone) | +0.4 |
| 15 cents sharp | 99.9 % | 99.9 | 99.7 | +15.6 |
| 20 cents flat | 99.6 % | 99.5 | 99.7 | −19.6 |
| 30 cents flat | 95.5 % | 97.5 | **99.7** | −29.6 |
| 30 cents sharp | 98.4 % | 99.2 | **99.7** | +30.6 |
| 45 cents flat | 8.3 % | 14.5 | **99.7** | −44.5 |
| 45 cents sharp | 4.0 % | 7.4 | **99.7** | +45.5 |
| 50 cents (a quarter tone) | 1.5 % | 2.8 | see below | ±50 |

**What this shows**

- **A piano 30 cents flat loses 4.5% of its notes; from 45 cents on, the transcriber finds almost nothing.** Flat is worse than sharp. Up to about 15 cents nothing is lost, which is why small deviations (under 12 cents) are left alone.
- **Bringing the recording to concert pitch first repairs it completely**: every corrected row is back at the tuned piano's 99.7. (Differences of 0.2 between rows are a handful of notes.) The measurement was within 1 cent of the true value on every piece, also with room sound and band bleed.
- **Exactly a quarter tone off is ambiguous.** Such a recording is as close to the key above as to the key below, so the sheet can come out a semitone higher or lower than you expect. Transpose (Adjust panel) moves it.
- The singer's melody already followed the recording's own tuning before 1.4 (`ml/melody.py`), and the audio check for repeated bars now does too.

**Dull recordings are not a problem.** The same pieces with the treble filtered away (`bench_tuning.py dull`) transcribe as well as the originals, so no "brightening" step was added:

| Recording | Note F1 |
|---|---|
| as rendered | 99.7 |
| nothing above 3 kHz | 99.7 |
| nothing above 1.5 kHz | 99.7 |
| nothing above 800 Hz | 99.5 |
| telephone band (300 to 3400 Hz) | 99.9 |

## Render and compare

**The idea** (a user's suggestion, tested for 1.4): play the finished transcription on a synthesizer, compare the result with the piano in the recording, and wherever a section matches poorly, change its notes until it matches.

**It is not in Keyscribe, because it did not make transcriptions better and often made them worse.** The experiment was `tests/bench_resynth.py`, which is in the source of 1.4. The transcription is rendered with Keyscribe's sampled piano and fitted to the audio as closely as a fixed set of notes allows: every note gets its own loudness, and one equalisation curve for the whole piece absorbs the difference between the two pianos. The benchmark pianos are other pianos than the synthesizer's, except in four of the voice + piano songs, which were rendered with the very same samples: the best case any synthesizer could reach.

*Does a poorly matching section contain a mistake?* The recording is cut into 2-second sections; AUC 1.0 would mean the worst-matching sections are exactly the ones with mistakes, 0.5 is chance.

| Recording | Match of the transcription | AUC, the transcriber's own mistakes | AUC, with 5% mistakes added |
|---|---|---|---|
| clean piano | 54 % | 0.62 | 0.62 |
| another piano | 57 % | 0.49 | 0.66 |
| room recording | 42 % | 0.52 | 0.45 |
| band bleed (heavy) | 37 % | 0.34 | 0.20 |
| voice + piano, the synthesizer's own piano | 75 % | 0.74 | 0.69 |
| voice + piano, another piano | 48 % | 0.73 | 0.65 |

*Are the loop's two moves right?* On the Fast transcription: dropping the notes the fit gives almost no loudness, and adding notes where the audio is left unexplained (every key, at every moment a note starts).

| Recording | False notes | Dropping: AUC | F1 before → after | Missed notes within reach | Wrong notes added to get half of them back |
|---|---|---|---|---|---|
| clean piano | 6 | 0.54 | 99.77 → 99.78 | 7 | 19,786 |
| another piano | 25 | 0.93 | 99.46 → 99.64 | 5 | 4,618 |
| room recording | 10 | 0.47 | 99.69 → 99.39 | 7 | 19,648 |
| band bleed (heavy) | 343 | 0.52 | 94.00 → 93.81 | 10 | 34,664 |
| voice + piano, the synthesizer's own piano | 4 | 0.04 | 99.41 → 99.28 | 14 | 316 |
| voice + piano, another piano | 6 | 0.36 | 99.29 → 99.29 | 2 | 2 |

**Why it fails**

- **The match measures the piano and the room, not the notes.** A correct transcription matches the audio by 37 to 57% on another piano, and by only 75% when the synthesizer is the recorded piano itself (pedal resonance, the room, the vocal removal). One wrong or missing note moves that figure by a fraction of a percent. No threshold on "percentage matching" separates good sections from bad ones.
- **The transcriber's mistakes are the ones the spectrum cannot settle.** What a modern transcriber gets wrong is an octave or an overtone of a note that really was played, or a soft note under a loud one. Rendered and compared, those look as good as the right notes: among the notes of a transcription, the fit could not tell the false ones from the true ones (AUC around 0.5 or below in five of six cases; the exception is the thin-sounding piano, whose false notes are faint ghosts). Dropping the weakly supported notes changed the score by between −0.3 and +0.2 points.
- **Given the freedom to add notes, the loop explains the piano with them.** This is the overfitting the idea invites. The audio always contains something the synthesizer did not produce, and some note always explains a little of it: to win back half of the few missed notes, the loop would add hundreds to tens of thousands of wrong ones.
- **A better synthesizer would not change this.** The rows with the synthesizer's own piano are the limit of what a better synthesizer could reach, and the moves fail there too.

**What does carry information** is agreement between independent passes of the transcriber. In the same test, "how many of six passes found this note" separated true from false notes with an AUC of 0.95 to 1.00, against 0.73 to 0.94 for the fitted loudness. High and Maximum use it where false notes are the problem, for a piano pulled out of a band. The audio itself is only asked narrow questions it can answer, such as "is this key struck here, as in the other repeats of this bar?" ([Repeated bars](#repeated-bars)).

## Piano isolation

Keyscribe needs the piano on its own before transcribing it. BS-RoFormer SW, used at High and Maximum, separates the piano far better than HT-Demucs, used at Fast: about 7.8 dB vs 2.2 dB piano SDR on the MVSep multi-song benchmark.

Because the SW model is new to Keyscribe, every run checks its output, and Keyscribe falls back to HT-Demucs when the check fails. The six stems must add back up to the input (at least 6 dB reconstruction SNR). When the SW model finds a substantial piano, it must resemble the Demucs piano (correlation at least 0.25).

## Left and right hand

**Test sets.** The share of notes put on the correct staff, measured on:

- **Held-out Lieder:** 136 song accompaniments by 12 composers from the OpenScore Lieder Corpus. None of these composers was used in fine-tuning. The composers are Brahms, Burleigh, Chaminade, Coleridge-Taylor, Fauré, Holmès, Jaëll, Joplin, Mahler, R. Schumann, White and Wolf.
- **Own pieces:** Keyscribe's seven test pieces.

| Method | Held-out Lieder | Own pieces |
|---|---|---|
| Split at middle C | 84.45 % | 73.78 % |
| Keyscribe 1.0–1.1 (beam search over hand span, register and voice-leading) | 90.07 % | 94.73 % |
| Staff GNN, published weights | 91.03 % | 93.77 % |
| Staff GNN, fine-tuned | 92.25 % | 93.77 % |
| Keyscribe 1.2: beam search guided by the fine-tuned GNN | 92.30 % | 94.81 % |
| **Keyscribe 1.3: the same, the GNN trained on every Lieder composer** | (in training) | **95.45 %** |

**What this shows**

- **About 22% fewer notes on the wrong staff.** The 1.2 method cuts wrong-staff notes on unseen composers by about 22% compared with 1.0–1.1, and stays at least as good on the test pieces.
- **The two methods catch different mistakes.**
  - The graph neural network ("Cluster and Separate", ISMIR 2024) sees the musical context: which notes form a melody, and which form an accompaniment pattern.
  - The beam search guarantees that each hand stays playable.

**Trained on every composer since 1.3.** The held-out run chooses the recipe: five epochs scored best on composers never trained on (92.30% Lieder, 94.20% own pieces for the GNN alone). The shipped network is then trained the same way on every composer of the Lieder corpus, since song accompaniments are what Keyscribe is for (`finetune_staff_gnn.py --all`). The held-out Lieder can no longer measure it; on the test pieces, which are in no training set, wrong-staff notes fell by another 12%.

**Where the remaining errors are.** They sit almost entirely in the middle of the keyboard, where either hand could play:

| Register | Notes on the wrong staff |
|---|---|
| below C3 | 0.2 % |
| C3–B3 | 13.0 % |
| C4–B4 | 9.6 % |
| C5 and above | 2.6 % |
