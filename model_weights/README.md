# Multitrack Weights

Files here retain their original checkpoint names. `docs/source_dependency_audit.json`
records their source paths. The primary K562 and HepG2 evaluation checkpoints
are listed in the root README and validation script. They have 138 and 104
output channels respectively and are not multilabel classification weights.

Payloads are local-only and ignored by Git. Checkpoints are trusted historical
Lightning files; explicitly acknowledge trust before loading serialized objects.
