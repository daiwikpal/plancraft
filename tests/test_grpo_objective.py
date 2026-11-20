import pytest
torch = pytest.importorskip("torch")
from plancraft_vlm.grpo_objective import advantages, clipped_loss


def test_ties_are_finite_and_zero():
    a, tied = advantages([.5] * 8)
    assert tied and torch.isfinite(a).all() and not a.any()
    a, tied = advantages([-1., 1.])
    assert not tied and torch.allclose(a, torch.tensor([-1., 1.]))


def test_policy_gradient_increases_rewarded_action_probability():
    logits = torch.nn.Parameter(torch.zeros(2))
    optimizer = torch.optim.SGD([logits], lr=.1)
    old = logits.log_softmax(0).detach()
    a, _ = advantages([-1., 1.])
    loss = sum(clipped_loss(logits.log_softmax(0)[i:i+1], old[i:i+1], a[i])[0] for i in range(2)) / 2
    loss.backward()
    optimizer.step()
    assert logits.softmax(0)[1] > .5


def test_clipping_blocks_overlarge_positive_ratio_and_detaches_old():
    current = torch.tensor([0.], requires_grad=True)
    old = torch.tensor([-1.], requires_grad=True)
    loss, fraction = clipped_loss(current, old, torch.tensor(1.))
    loss.backward()
    assert current.grad.item() == 0 and old.grad is None
    assert fraction.item() == 1
