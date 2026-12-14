import torch

from depeak.regularizer import log_stable_rank


def test_qr_objective_and_gradients_match_dense_reference():
    torch.manual_seed(7)
    inputs = torch.randn(3, 5, 8, requires_grad=True)
    derivatives = torch.randn(3, 5, 6, requires_grad=True)
    loss, measured, active = log_stable_rank(inputs, derivatives)
    dense = derivatives.transpose(1, 2) @ inputs
    spectrum = torch.linalg.svdvals(dense).square()
    reference = spectrum.sum(1) / spectrum[:, 0]
    torch.testing.assert_close(measured, reference.detach(), rtol=2e-5, atol=1e-6)
    assert active.all()
    actual = torch.autograd.grad(loss, (inputs, derivatives))
    expected = torch.autograd.grad(reference.log().mean(), (inputs, derivatives))
    for a, b in zip(actual, expected):
        torch.testing.assert_close(a, b, rtol=2e-4, atol=1e-6)


def test_zero_gradient_is_excluded_from_calculation():
    inputs = torch.randn(2, 4, 5, requires_grad=True)
    derivatives = torch.zeros(2, 4, 3, requires_grad=True)
    loss, _, active = log_stable_rank(inputs, derivatives)
    assert loss.item() == 0 and not active.any()
    assert all(torch.isfinite(grad).all() for grad in torch.autograd.grad(loss, (inputs, derivatives)))
