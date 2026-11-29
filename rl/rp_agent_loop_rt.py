"""RouteProgress: the frozen raw-completion agent loop, made constructible under verl 0.9.1.

verl 0.9.1's AgentLoopBase.__init__ builds a "continuous token" chat builder chosen by the root
`model_type` of config.json. Delphi checkpoints are Qwen3ForCausalLM (model_type "qwen3") with the
Llama-3 vocabulary: the Qwen builder requires the token "<|im_end|>", which this tokenizer does not
define, so the frozen rp_agent_loop.RawCompletionAgentLoop cannot be instantiated (GPU smoke job
599110: "Tokenizer does not define required token '<|im_end|>'", every trajectory fails).

The frozen loop never uses that builder: run() encodes the raw prompt itself (no chat template).
This subclass changes ONE thing: the constructor passes hf_model_type=None to the base class, which
then builds verl's generic default builder (it needs no model-specific token and stays unused).
run() and everything it computes (prompt ids, per-request seed, termination, outputs) are the
frozen code, inherited unchanged. The frozen file is not edited; the launcher selects this class
through rollout.agent.agent_loop_config_path / default_agent_loop (rp_runlib.plan_launch).
"""
import logging

from verl.experimental.agent_loop.agent_loop import register

from rp_agent_loop import RawCompletionAgentLoop

NAME = "rp_raw_completion_rt"
# the base class logs one "no model-specific builder" warning per constructed loop (1,024 per step)
logging.getLogger("verl.utils.tokenizer.continuous_token_wiring").setLevel(logging.ERROR)


@register(NAME)
class RawCompletionAgentLoopRT(RawCompletionAgentLoop):
    def __init__(self, *args, hf_model_type=None, **kwargs):
        self.rp_hf_model_type = hf_model_type          # what verl inferred from config.json (kept for the record)
        super().__init__(*args, hf_model_type=None, **kwargs)
