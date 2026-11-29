# Data rules

These rules are acceptance criteria (E1-09). A delivery that breaks any of them is not
accepted, even if it works.

| Rule | How the repository complies | Verification |
|---|---|---|
| Private research data only with recorded authorization, and never in the public repository | `private/` is git-ignored; data classified as private only goes to a provider with a declared guarantee; the authorization is a row in `decision` | `test_private_data_only_goes_to_providers_that_declare_no_training`; `test_hygiene.py` |
| Paywalled papers are only downloaded by hand, never automatically or in bulk | `paper fetch` refuses a paper that is not open access; `paper register` pins the hash of a PDF the owner downloaded; `papers_manual/` is git-ignored | `test_paywalled_paper_is_never_downloaded_automatically` |
| Apuana cluster: manual submission only | The module builds a package and validates the return; it has no network or subprocess code | `test_package_is_complete_and_never_submits_by_itself` |
| Destination and authentication of every send to a provider are recorded | Before sending, the router logs provider, model, billing kind, authentication context and data classification | `test_destination_and_login_context_are_audited_before_sending` |
| Official code of the target paper is blocked to agents in evaluation mode | Field `official_code.access_in_evaluation_mode: blocked` in the manifest; the current pilot is registered as assisted mode | `test_official_code_is_blocked_in_evaluation_mode` |
| Secrets out of the code and out of agents' reach | `.env` is ignored; the sandbox gets no host variables | Command arguments tested; container **not executed** |
| No personal data of the owner in the repository | The owner is `human:owner`; tests look for e-mail addresses and personal machine paths | `test_hygiene.py` |

## Dataset license

ETTh1 is CC BY-ND 4.0 (no derivatives). The file is downloaded from the official source,
used as published and never redistributed. Standardized values exist only in memory and
in local prediction tables, which do not enter the repository either.

## What never enters git

`var/` (local database and artifacts), `data/` (datasets), `papers_manual/` (PDFs),
`private/`, `.env`.

## Limit of the block on official code

The block is a rule declared in the manifest. There is not yet a mechanism that
technically prevents an agent from fetching the official code: that depends on the
sandbox without network and on the list of allowed tools, neither of which has been
exercised with real agents.

## Commits

Before the first commit, configure an identity with no personal data, for example the
`noreply` address GitHub provides for the account.
