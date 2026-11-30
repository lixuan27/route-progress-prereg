# Third-party notices

## verl 0.9.1 — Apache License, Version 2.0

`rl/rp_trainer.py` contains one part adapted from verl 0.9.1: the class `RPTaskRunner` (section "task runner"
of that file) follows `verl.trainer.main_ppo.TaskRunnerV1` of verl 0.9.1, Copyright 2024 Bytedance Ltd. and/or
its affiliates, licensed under the Apache License, Version 2.0.

Changes made to the adapted part: it builds the project's trainer subclass `RPTrainerSync` instead of the
trainer class verl selects from the configuration; it always builds verl's `AgentLoopManagerTQ` (verl's method
`init_agent_loop_manager`, which can load another manager class named in the configuration, is folded into
`run` without that option); and it catches the project's clean-stop exception `RPCleanStop` around `fit`.
Everything else in `rl/rp_trainer.py` imports verl modules or subclasses verl classes (`PPOTrainerSync`,
`ActorRolloutRefWorker`); it does not copy their code.

The full licence text is in `licenses/verl-0.9.1-LICENSE.txt`, copied unchanged from the `LICENSE` file of the
installed verl 0.9.1 distribution (`verl-0.9.1.dist-info/licenses/LICENSE`). The installed distribution carries no
NOTICE file; the verl source repository does, at tag v0.9.1 (`Notice.txt`). Its attribution notice is reproduced
unchanged in `licenses/verl-0.9.1-Notice.txt`:

    Copyright 2023-2024 Bytedance Ltd. and/or its affiliates

This notice was added with preregistration v1.2. Asked on 2026-11-30, after the v1.1 release, whether to add a
third-party licence notice to the public repository at once, the account owner chose to defer it to v1.2.
