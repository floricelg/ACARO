# Interpretation and release checklist

- ACARO learns action-specific expected asymmetric loss and applies a lagged EWMA residual correction. These ingredients are established techniques; novelty of their combination requires a literature comparison, not a priority claim.
- The replay assumes full historical CPU demand is observable under counterfactual capacity choices. This is not a production deployment or bandit-feedback evaluation.
- The policy is one-step greedy, not a proof of globally optimal switching schedules.
- The economic baseline is a compatible SKU in a selected catalog, not the original VM invoice. The minimum catalog size is two vCPU. RAM allocation is preserved but RAM utilization is unavailable. Transition fees are hypothetical; no downtime, network, disk or license costs are measured.
- Test-set supplementary analyses are exploratory. A fresh holdout is needed for confirmatory tuning or new policy selection.
- Before release: check author and employer rights, data and price redistribution terms, secret scan, full clean-environment run, final author approval, license selection, GitHub release and Zenodo DOI.
