"""Shared data and evaluation contracts for Open Polymer Prediction."""

TARGETS = ("Tg", "FFV", "Tc", "Density", "Rg")
SUBMISSION_COLUMNS = ("id", *TARGETS)
OOF_COLUMNS = ("id", "fold", *TARGETS)
