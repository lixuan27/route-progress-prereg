# Route Progress Below the Floor: preregistration v1.2

Version 1.2 of the preregistration in this repository. It adds to v1.1 (release `prereg-v1.1`) and v1.0 (release
`prereg-v1.0`) the postable files that are new in v1.2, and updates the files of the v1.1 post that v1.2 changes
(the other changed files of the v1.1 listing stay withheld; their sha256 is in the listing). Every file of the v1.0
and v1.1 listings that `prereg/FREEZE_SHA256SUMS_v1.2` does not name is unchanged; the listings `prereg/FREEZE_SHA256SUMS` and `prereg/FREEZE_SHA256SUMS_v1.1` are as
posted.

- The preregistration v1.2: `prereg/PREREG_v1.2.md`. It lists every change against v1.1.
- `prereg/FREEZE_SHA256SUMS_v1.2` lists the sha256 of every file frozen with v1.2 (24 files).
  sha256 of that listing: `93af0eb819ed646a5d048496201c91fe93fe288b129795c75f77c220052e7215`.
- The freeze time of v1.2 is the server timestamp of the GitHub release `prereg-v1.2` of this repository, whose
  description carries the same sha256.

## Files changed by v1.2 are updated in place

The commit of v1.2 adds the new files and updates in place, in this same commit, the files that v1.1 posted and
v1.2 changes. Their v1.1 contents stay available at tag `prereg-v1.1` (`git show prereg-v1.1:<path>`); at the head
of the repository such a file has the sha256 of `prereg/FREEZE_SHA256SUMS_v1.2`, not the one of `prereg/FREEZE_SHA256SUMS_v1.1`.
Nothing is deleted. Files v1.1 posted that are listed again (a line whose sha256 equals the v1.1 line is unchanged):

- `cluster/sbatch/rp_g0_SHA256SUMS` (v1.1 sha256 `0def58c820c62108c77ab76b0c7bc3564dbe6e6546aad611e203b2987a095348`)
- `rl/SHA256SUMS.rl` (v1.1 sha256 `bd2420bb56b8a3bcaa5911e3a0e227bba1eac364e15fce6a772fdd773b6a67d1`)
- `rl/rp_preflight.py` (v1.1 sha256 `5a441ec3367f1b1e2e06d12fcbb7d56ecfc0d8e093ce6846e2e71b378284c298`)
- `tests/test_freeze_v11.py` (v1.1 sha256 `c38595f7762339f9ee585da895cf034ebbaaa47e276bb302ff315a87faaf520f`)
- `tests/test_rl_integration.py` (v1.1 sha256 `ad4f47dabc4b5c0193b050e0214d7bebee0d8454b8669c8ea68ffaf8a8256312`)

## Verify

```
shasum -a 256 prereg/FREEZE_SHA256SUMS_v1.2            # must equal the value above and in the release
shasum -a 256 -c --ignore-missing prereg/FREEZE_SHA256SUMS_v1.2
```

(`--ignore-missing` skips the files that are listed but not posted. Checking `prereg/FREEZE_SHA256SUMS_v1.1` at the
head reports the files updated in place as changed; check it at tag `prereg-v1.1`.)

## Files of FREEZE_SHA256SUMS_v1.2 posted here

- `THIRD_PARTY_NOTICES.md`
- `cluster/sbatch/rp_g0_SHA256SUMS`
- `env/rp_env_20261130.packages.txt`
- `licenses/verl-0.9.1-LICENSE.txt`
- `licenses/verl-0.9.1-Notice.txt`
- `prereg/PREREG_v1.2.md`
- `prereg/freeze_manifest_v1.2.txt`
- `prereg/publish_v12.py`
- `rl/SHA256SUMS.rl`
- `rl/rp_env.lock`
- `rl/rp_preflight.py`
- `rl/rp_stage_env.sh`
- `tests/test_freeze_v11.py`
- `tests/test_publish_v12.py`
- `tests/test_rl_integration.py`
- `tests/test_v12_package.py`

## Files listed in FREEZE_SHA256SUMS_v1.2 but not posted

- `cluster/rp_build_env.sh`: contains cluster paths and is never posted verbatim (PREREG v1.0 section 13, as for the recipe files); a copy whose differences are only path substitutions may be posted with the results
- `cluster/rp_g0_submit.py`: contains cluster identifiers (login name, host alias, scheduler account and QoS names, other projects' job names) and is not posted verbatim, by the rule of PREREG v1.0 section 13 for cluster paths; a copy whose differences are only substitutions of these names may be posted with the results
- `cluster/sbatch/rp_g0_readout.sbatch`: contains cluster paths and is never posted verbatim (PREREG v1.0 section 13, as for the recipe files); a copy whose differences are only path substitutions may be posted with the results
- `rl/launch_rl.sh`: contains cluster paths and is never posted verbatim (PREREG v1.0 section 13, as for the recipe files); a copy whose differences are only path substitutions may be posted with the results
- `rl/rp_runlib.py`: contains cluster paths and is never posted verbatim (PREREG v1.0 section 13, as for the recipe files); a copy whose differences are only path substitutions may be posted with the results
- `tests/test_o_package.py`: contains cluster identifiers (login name, host alias, scheduler account and QoS names, other projects' job names) and is not posted verbatim, by the rule of PREREG v1.0 section 13 for cluster paths; a copy whose differences are only substitutions of these names may be posted with the results
- `tests/test_p_package.py`: contains cluster identifiers (login name, host alias, scheduler account and QoS names, other projects' job names) and is not posted verbatim, by the rule of PREREG v1.0 section 13 for cluster paths; a copy whose differences are only substitutions of these names may be posted with the results
- `tests/test_readout_pipeline.py`: contains cluster paths and is never posted verbatim (PREREG v1.0 section 13, as for the recipe files); a copy whose differences are only path substitutions may be posted with the results

Still withheld from v1.1: the files `README_v1.1.md` names, unless posted above. Still withheld from v1.0:
`s0/audit_v2/audit_v2_key.json` (posted after the audit labels are scored).
