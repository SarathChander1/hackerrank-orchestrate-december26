import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "..", "dataset")
OUTPUT_DIR = os.path.join(BASE_DIR, "..", "output")

# Optimization & Policy Parameters
REGULARIZATION_LAMBDA = 0.01       # Penalty weight for concentration / noise
MIN_ALLOCATION = 10.0              # Minimum spend per active ad/scope pair
TESTING_ONLY_MAX_BUDGET = 10.0     # Cap when a guardrail metric is missing and testing is allowed
DEFAULT_GUARDRAIL_LIMIT = 0.10     # Fallback max uninstall/guardrail rate if not specified on request

# Empirical Bayes Smoothing Parameters
EB_PRIOR_STRENGTH = 20.0           # Pseudo-impressions / weight toward campaign prior

# A/B Test Parameters
AB_TEST_SIG_THRESHOLD = 0.05       # Max p-value for statistically significant A/B winner

# VLM Trigger Parameters
VLM_TRIGGER_CTR_THRESHOLD = 0.05
VLM_TRIGGER_CVR_THRESHOLD = 0.01