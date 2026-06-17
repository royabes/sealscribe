"""Local PII redaction: deterministic recognizers + reversible pseudonymization.

The deterministic recognizers and the pseudonymization/restore logic are pure
Python (no ML deps) so the leak-critical core always runs and is fully tested in
CI. Name NER (span-marker / spaCy / gliner) is a lazy-imported augmentation
(see app.redaction.ner), validated on-box. Bias is toward OVER-redaction.
"""
