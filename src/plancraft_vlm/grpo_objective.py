"""Group advantages and token-level clipped policy objective; independent of Qwen."""
import torch


def advantages(rewards, epsilon=1e-6):
    rewards = torch.as_tensor(rewards, dtype=torch.float32)
    std = rewards.std(unbiased=False)
    return (rewards - rewards.mean()) / std.clamp_min(epsilon), bool(std <= epsilon)


def clipped_loss(logp, old_logp, advantage, clip_epsilon=0.2):
    """Per-completion token mean (then the caller averages across the group).

    beta=0: no reference-policy KL penalty. Old log probabilities are detached and
    computed before *any* updates for the group; prompt/padding tokens never enter.
    """
    ratio = (logp - old_logp.detach()).exp()
    surrogate = torch.minimum(ratio * advantage, ratio.clamp(1-clip_epsilon, 1+clip_epsilon) * advantage)
    return -surrogate.mean(), ((ratio - 1).abs() > clip_epsilon).float().mean()
