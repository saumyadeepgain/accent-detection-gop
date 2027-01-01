# January 2 2027 · completed frozen WavLM extension

Pinned official WavLM Base Plus (digest 3bb273a6ace99408b50cfc81afdbb7ef2de02da2eab0234e18db608ce692fe51) encoded all 530 real archive entries on CPU. Two 2.5-second windows pooled layer-6 and layer-9 means and standard deviations. Row labels, ranks, and split order exactly match the previously extracted acoustic features. All 530×1536 values in each feature view are finite. No fine-tuning of the encoder or audio upload.

Original baseline exact reproduction: 20/72, 27.78%; macro-F1 .278625. Acoustic fallback (separate validation-only grid): 37/72, 51.39%; macro-F1 .508209.
Neural extension: 331 predeclared candidates selected solely by the unchanged 48-record validation set; winner expanded-training pooled WavLM layer 6 + ridge alpha 1000, validation 36/48 and macro-F1 .749669.

**Reused original six-label benchmark**: 52/72 correct (72.22%, 95% Wilson interval 60.95–81.24%); macro-F1 .706790. +44.44 percentage points over the reproduced original baseline. Paired exact McNemar p=4.4337e−7 (37 newly correct, five newly incorrect).
**Same reserved five-covered-group stress cohort, second comparison**: 26/40 (65.00%, 95% Wilson interval 49.51–77.87%), macro-F1 .645513. Predictions include all six labels; no Korean support outside original 52. This cohort was already reported in the separately completed acoustic fallback; the optional extension rules and candidate definitions were locked before that evaluation, and unchanged afterward. Do not call this a new blind test.

Population: 530 unique decoded recordings, 370 fitting (192 prior +178 additional), 48 validation, 72 reused test, 40 separate stress. Exact decoded waveform duplicate screening. Archive filenames are speaker-ID proxies, not independently verified distinct speakers. Single common English reading; device/source confounds remain possible. No external corpus, accent identity, personal language origin, proficiency, hiring suitability or generalization claims.

Private noncommercial academic use only: Speech Accent Archive, George Mason University CC BY-NC-SA 4.0. No raw audio, individual outputs, features, IDs or trained weights included. Local checkpoint restore reproduced predictions exactly.
