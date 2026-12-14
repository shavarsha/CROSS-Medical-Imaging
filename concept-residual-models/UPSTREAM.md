# DCRM upstream code

Source: https://github.com/renos/concept-residual-models

The supplied repository identifies commit `9a75cc10b5878889a43f1e6013e0dcc01a481c7b`. The Python modules required by the frozen-embedding adapter are copied from that upload without changes to their model, loss, optimizer, or utility functions. The package initializer is reduced to DCRM imports to avoid importing removed unrelated model families. The original MIT license is included in `LICENSE`. No original Git history or unrelated experiments are redistributed.
