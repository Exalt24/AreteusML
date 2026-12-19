"""Total and active parameter counts of a mixture-of-experts model, counted on the meta device so nothing is loaded.

Expert weights are the parameters whose name contains `experts.` (one MLP per expert); the router and everything else
(attention, embeddings, norms, shared experts) run for every token. Active parameters are the non-expert ones plus
`num_experts_per_tok / num_experts` of the expert ones.

    python -m llm.moe_stats allenai/OLMoE-1B-7B-0924-Instruct
"""

from __future__ import annotations

import json
import sys


def active_fraction(top_k: int, n_experts: int) -> float:
    return top_k / n_experts


def main() -> None:
    import torch
    from accelerate import init_empty_weights
    from transformers import AutoConfig, AutoModelForCausalLM

    name = sys.argv[1]
    cfg = AutoConfig.from_pretrained(name)
    with init_empty_weights():
        model = AutoModelForCausalLM.from_config(cfg, dtype=torch.bfloat16)
    total = expert = 0
    for pname, p in model.named_parameters():
        total += p.numel()
        if ".experts." in pname:
            expert += p.numel()
    top_k = getattr(cfg, "num_experts_per_tok", 0)
    n_experts = getattr(cfg, "num_experts", 0) or getattr(cfg, "num_local_experts", 0)
    active = total - expert + round(expert * active_fraction(top_k, n_experts))
    print(
        json.dumps(
            {
                "model": name,
                "experts": n_experts,
                "experts_per_token": top_k,
                "total_params": total,
                "expert_params": expert,
                "active_params": active,
                "active_share": round(active / total, 3),
            }
        )
    )


if __name__ == "__main__":
    main()
