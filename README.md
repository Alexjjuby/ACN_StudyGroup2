# Advanced Cognitive Neuroscience – Group 2

## Project: Decoding Stimulus Orientation From Early Posterior Source Activity Mediated By PAS Score

This repository contains the code developed for the Advanced Cognitive Neuroscience examination (MSc in Cognitive Science, Aarhus University, Autumn 2026).

The project investigates whether stimulus orientation can be decoded from early posterior brain activity recorded using magnetoencephalography (MEG), and whether orientation-decoding accuracy varies with subjective perceptual clarity.

### Experimental Design

Eight participants completed a visual orientation-discrimination task involving Gabor patches tilted at either 45° (Right) or 135° (Left). Each participant completed 600 experimental trials across 10 blocks. Following each stimulus presentation, participants reported their perceived orientation and rated their subjective perceptual clarity using the four-point Perceptual Awareness Scale (PAS).

### Analysis

The project combines behavioural statistical analysis and MEG source-space decoding.

The main analytical components include:

- **MEG preprocessing:** Filtering, bad-channel identification, independent component analysis (ICA), photodiode-based event correction, epoching, artifact rejection and source reconstruction.
- **Behavioural analysis:** Mixed-effects modelling of PAS ratings, orientation-discrimination accuracy and response times, accounting for target orientation, experimental block and target contrast where appropriate.
- **MEG orientation decoding:** Multivariate pattern analysis (MVPA) using logistic regression and stratified 10-fold cross-validation to distinguish between the two target orientations.
- **PAS-based decoding:** Comparison of orientation-decoding accuracy between low (PAS 1–2) and high (PAS 3–4) perceptual awareness trials.

The MEG decoding analysis focuses on a posterior region of interest (ROI) comprising the cuneus, lateral occipital cortex, lingual gyrus and pericalcarine cortex.

### Main Research Questions

1. Can target orientation be decoded above chance from early posterior MEG activity?
2. Does orientation-decoding accuracy increase with reported perceptual clarity, as measured by PAS?

### Packages used

- Python 3.12.3
- MNE-Python
- scikit-learn
- NumPy
- Pandas
- R
- lme4, lmerTest and ordinal

### Authors

**Study Group 2 – MSc in Cognitive Science, Aarhus University**

- Vyara Krasteva
- Alexander Juby-Rasmussen
- Daniel Lindblad Sørensen
- Nadia Kinga Wójtowicz

### Context

This project was conducted as part of the Advanced Cognitive Neuroscience course at Aarhus University in November 2026. The experimental data were collected for educational purposes as part of the course.
