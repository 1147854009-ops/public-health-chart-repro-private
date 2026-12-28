# Restricted peer-review submission checklist

Repository access guidance: This package is intended for restricted anonymous peer review. Its contents do not establish the repository's live deposit status, DOI registration or reviewer access. A reserved draft DOI is not a registered DOI; reviewer access must be separately created or confirmed and verified before sharing.

- [x] Only aggregated evaluation statistics, verified numerical check code, official links and fingerprints included.
- [x] Core chart reader, OCR/calibration implementation, model artefacts, raw source tables/images, individual positions/predictions, and private repository history excluded.
- [x] Clean file manifest and verification run required before any deposit; rerun after downloading the final archive to a clean directory.
- [ ] Author checks all data licenses and target-journal material/code-sharing policy; confirms with the editor whether full author-generated algorithm code or complete executable reproduction is required. PLOS ONE expects relevant author-generated code underlying the findings to be shared; this limited aggregate verifier is not a guarantee of compliance and no exemption has been established. See https://journals.plos.org/plosone/s/materials-and-software-sharing and https://journals.plos.org/plosone/s/data-availability.
- [ ] Keep the private staging package under author control. If peer-review access is requested, use only an approved unpublished Restricted draft and the restricted preview workflow; do not publish or claim identifier availability until confirmed.
- [x] Historical deposit snapshot (28 December 2026; depositor-reported): an earlier verified ZIP had been uploaded to an unpublished Zenodo Restricted draft, the DOI had only been reserved, and reviewer-link creation and access verification had not been reported. This snapshot does not describe subsequent repository changes.
- [ ] If depositing or replacing a ZIP, use only the verified archive in an approved Restricted draft and save without publishing. Create a secret review link using Can preview draft only and a suitable expiry; verify it before sharing. Do not enable edit permission or automatic release.
- [ ] A published Zenodo record exposes metadata even for restricted files. Do not Publish during anonymous peer review; do not provide fabricated creator identities or use a public personal GitHub repository URL, which can expose identity.
- [ ] Before eventual publication verify rights, editor requirements, author identity/affiliations, applicable data and code sharing, and the actual registered identifier. Restore legitimate author metadata; only the author may publish and choose file access. Do not invent access exemptions.
- [ ] Replace [ZENODO_DOI] only after a real registered identifier exists and the authorised access arrangements match the statement. Never describe a prepared or reserved draft identifier as a published record.

Official Zenodo guidance: https://help.zenodo.org/docs/share/link-sharing/ and https://help.zenodo.org/docs/deposit/about-records/.

## Optional local Git staging (instructions only; no external push authorization)
If requested, use a new private local working copy of only the reviewed release files; never initialise or add the parent research project. No identities, no existing Git history and no remote are included. A possible command sequence after explicit author approval is:

    git init
    git status --short

Do not create a commit with fabricated or personal metadata in an anonymous review release. A remote GitHub repository, public or private, may reveal the hosting account identity: do not create, add a remote or push without verified anonymization and the author's specific instruction. A GitHub repository or push is not required by this package.

