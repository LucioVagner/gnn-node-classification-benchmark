# Journal strategy and pre-submission decision

Checked 2026-12-24. Primary target: **Knowledge and Information Systems (KAIS), Springer Nature**.

- Scope: https://link.springer.com/journal/10115/aims-and-scope
- Author instructions: https://link.springer.com/journal/10115/submission-guidelines
- Publishing options: https://link.springer.com/journal/10115/how-to-publish-with-us
- SCImago 2025: https://www.scimagojr.com/journalsearch.php?q=15703&tip=sid — SJR 0.869; Q1 in Information Systems, Q2 in Artificial Intelligence. Quartile is not the Brazilian Qualis system.
- Fees: official journal page explicitly states no APC for subscription publication. Select subscription after acceptance. Optional open access is paid unless a covered agreement applies. Verify again at submission/acceptance; do not pay for optional services.
- Template: official Springer Nature December 2024 (v3.1), from https://www.springernature.com/la/authors/campaigns/latex-author-support ; class preserved unchanged.
- Fallback after a final decision, never simultaneously submit: Journal of Intelligent Information Systems (Springer; SJR 2025 Q2 in AI/Information Systems, 0.775; subscription no APC, https://link.springer.com/journal/10844/how-to-publish-with-us ; https://www.scimagojr.com/journalsearch.php?q=24361&tip=sid). Revise scope toward relational information systems first. JBCS is a legitimate diamond-OA option but SJR 2025 Q4; it is not the requested ambitious first target.

## Scientific decision

The new study is empirically complete under its specified protocol and more defensible than the historical paper. The finding is the *distinction between graph-smoothing benefit and edge-arrangement advantage* using the same classifier, shared partitions, degree-preserving controls and validation-based regularization. It is an empirical contribution, not a claim of new neural architecture, first-ever rewiring, resource efficiency or universal ranking. Recent broad benchmarks already exist (Luo et al. 2024, NodeGround 2026 preprint); they make a generic comparison insufficient. The main editorial risk remains contribution breadth/novelty: five graphs and limited tuning could be judged too narrow for KAIS. The additional diagnostic and robustness assessments address some concerns but do not eliminate that risk.

## Before clicking Submit

- [x] Reimplement and run the primary, label budget, classifier diagnostic and neural sensitivity studies.
- [x] Check data integrity; exclude 15 unlabeled CiteSeer indices and invalidate affected scores.
- [x] Recompute metrics and test/validation/train lists for every stored prediction.
- [x] Verify GCN and GraphSAGE against reference layers; independently replay Cora primary results.
- [x] Rebuild tables and figures from data; compile manuscript in official Springer class.
- [ ] All authors read and independently validate paper, experiments and citations; confirm names, order, institutions, corresponding author, ORCIDs and affiliations. Existing draft is anonymous because identities were not verified; adapt to current review policy.
- [ ] Complete factual funding, conflicts and CRediT contributions; review institutional ethics/data-policy requirements; declare all AI assistance.
- [ ] Create private GitHub repository first; confirm data/code sharing rights and avoid publishing confidential original review files. Deposit versioned artifact (e.g. Zenodo DOI after authorization) and replace manuscript's data-availability placeholder with actual URL/DOI.
- [ ] Check sponsor/funder open-access obligations and journal submission policies. KAIS requires data availability and documentation of substantive LLM use.
- [ ] Revisit ENIAC reviewer letter if available; not supplied, so we cannot say exactly why ENIAC rejected the paper.
- [ ] Consider additional independently chosen non-citation graphs and cost-controlled tuning if the authors want another round before KAIS. Serial resource measurements are needed for cost claims.
- [ ] Verify journal submission format, compile exact submitted source, choose subscription option when accepted. Submit to a single journal with all coauthors' agreement.

The manuscript is a technically reviewed draft for author verification, not accepted/submitted. Its artifact is packaged, not published remotely. GitHub connector has no create-repository action and GitHub CLI was unauthenticated; no unrelated repository or account visibility was changed. There is no acceptance guarantee.
