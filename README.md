# ABR Wave V Classification: Supplementary Methodology Code

## Overview
This repository contains the implementation used for methodology transparency in a Scientific Reports manuscript on ABR wave V classification. It covers the computational stages after ROI extraction and supports systematic comparisons across wavelet and ROI-size configurations.

The code is provided for:
- Methodological inspection
- Reuse of the computational pipeline
- Verification of processing logic and model configuration

It is not a fully self-contained reproducibility package.

## Pipeline Stages in the Study
The full study workflow consists of four stages:

1. Stage 1: Region of Interest (ROI) extraction
2. Stage 2: 2D-DWT decomposition
3. Stage 3: Feature extraction
4. Stage 4: SVM classification

This repository focuses on Stages 2-4 and assumes ROI images from Stage 1 are already available.

## Method Summary (Aligned with Manuscript)

### Stage 1: ROI extraction
ROI windows are defined around the wave V region based on audiologist annotations. Multiple ROI size variants are used to evaluate the effect of ROI geometry.

Important scope note:
- Stage 1 annotation workflow and raw clinical source files are not distributed in this repository.

### Stage 2: 2D-DWT decomposition
For each ROI, a single-level 2D-DWT is applied with all 106 wavelets available in PyWavelets (v1.5.0).

Design rationale:
- The objective is comparative evaluation of mother wavelets for ABR wave V morphology representation.
- Single-level decomposition is used because the analyzed ROI is a plotted 1D waveform projected in 2D, not a complex multiscale 2D medical texture.

From the four subbands (LL, LH, HL, HH), the subband with the highest variance is selected as the representation for downstream processing.

### Stage 3: Feature extraction
Two feature-extraction strategies are implemented:

1. Multi-template strategy:
- One template per intensity group (10 groups)
- Similarity computed with 2D normalized cross-correlation (scipy.signal.fftconvolve)
- For each correlation map: max, mean, std
- 10 templates x 3 statistics = 30 correlation features
- Plus 5 global ROI features (mean, std, min, max, median)
- Total dimensionality: 35 features

2. Single-template strategy:
- One global template across all recordings
- 3 correlation features (max, mean, std)
- Plus 5 global ROI features
- Total dimensionality: 8 features

### Stage 4: SVM classification
Feature vectors are classified using SVM (RBF) with fixed hyperparameters:
- C = 10
- gamma = scale
- class_weight = balanced

Fixed hyperparameters are a deliberate methodological choice to isolate the impact of wavelet and ROI-size settings under controlled classification conditions.

Binary predictions are aggregated at patient/ear level to estimate hearing threshold as the lowest detected intensity in {10, 20, ..., 100} dB HL. If no detection occurs, threshold is set to 100 dB HL.

## Repository Scope and Limitations
Please cite and interpret results with the following constraints:

1. No raw clinical data included:
- Due to privacy and governance constraints, source clinical data are not part of this repository.

2. This is a methodology transparency release:
- The repository is intended to document algorithmic design and implementation details.
- It is not a one-command end-to-end replication package of the full pipeline.

3. Public release profile (algorithm showcase):
- The final public version may exclude environment-specific runtime configuration files.
- The repository is intended to present algorithmic logic and methodology rather than provide a dataset-coupled executable package.
- Local paths, private datasets, and site-specific orchestration are intentionally omitted.

## Active Entry Points
- run_pipeline.py
  - Main batch-oriented execution script across variants
- dwt.py
  - Stage 2 (2D-DWT) wavelet modeling/template-generation module (PyWavelets-based)
  - Generates wavelet representations/templates used later in feature extraction and classification

## Citation
If you use this code, please cite the corresponding Scientific Reports article and reference this repository version.

## Environment
Python 3.10, CPU-only. GPU acceleration (CuPy) was used internally
during experiments but is not required to inspect the pipeline logic.
