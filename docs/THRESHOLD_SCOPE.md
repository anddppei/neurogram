# Threshold scope and candidate isolation

The validation-selected threshold in `experiment.json` belongs only to the reference GRU trained on the complete fusion and multi-timeframe feature matrix. It is not evidence for the separately refitted compact GRU-16 candidate, which uses only the 17 base 15m features.

The compact candidate therefore retains the fixed configuration observation threshold and explicitly marks it as unvalidated. Consumers must not transfer the reference model's validation-selected threshold to the compact candidate.

This is a reporting and metadata guard only. It does not change model weights, candidate activation, inference, forecasts, or execution. The historical holdout remains retired; prospective paper-forward evidence is still required.
