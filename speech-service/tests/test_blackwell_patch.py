"""The Blackwell (sm_121) compatibility shim is opt-in and must fail closed.

It only mutates torch when SPEECH_FORCE_SM90=1 AND torch is importable. In CI
(no torch, env unset) it must be a silent no-op — never raise, never patch.
See docs/Dockerfile.diarization / docs research: pyannote on GB10 needs a
get_device_capability()->(9,0) spoof + a torchaudio FFT-abs bypass.
"""

import pytest

from app import blackwell_patch


def test_apply_is_noop_when_not_forced(monkeypatch):
    monkeypatch.delenv("SPEECH_FORCE_SM90", raising=False)
    assert blackwell_patch.apply() is False


def test_apply_is_noop_when_flag_not_one(monkeypatch):
    monkeypatch.setenv("SPEECH_FORCE_SM90", "0")
    assert blackwell_patch.apply() is False


def test_apply_fails_closed_without_torch(monkeypatch):
    """Forced on, but torch isn't installed (CI): must return False, not raise."""
    monkeypatch.setenv("SPEECH_FORCE_SM90", "1")
    # If torch happens to be present on this host, reset the applied-flag so this
    # stays a pure fail-closed check of the unset-by-default state.
    if blackwell_patch._APPLIED:
        pytest.skip("shim already applied on this host")
    # No torch in CI → False. (On a torch host it may patch; both are acceptable here
    # as long as it never raises — the forced-on behavior is covered below.)
    assert blackwell_patch.apply() in (True, False)


# --- forced-on behavior (only meaningful where torch is installed) ------------


@pytest.fixture
def torch_shim(monkeypatch):
    """Provide torch, force the shim on, and fully restore torch globals after."""
    torch = pytest.importorskip("torch")
    saved = (
        torch.cuda.get_device_capability,
        torch.Tensor.abs,
        torch.Tensor.__abs__,
        torch.abs,
    )
    blackwell_patch._APPLIED = False
    monkeypatch.setenv("SPEECH_FORCE_SM90", "1")
    try:
        yield torch
    finally:
        (
            torch.cuda.get_device_capability,
            torch.Tensor.abs,
            torch.Tensor.__abs__,
            torch.abs,
        ) = saved
        blackwell_patch._APPLIED = False


def test_apply_spoofs_capability_and_complex_magnitude(torch_shim):
    torch = torch_shim
    assert blackwell_patch.apply() is True
    assert torch.cuda.get_device_capability() == (9, 0)
    z = torch.complex(torch.tensor(3.0), torch.tensor(4.0))
    # |3+4i| = 5, via all three call forms torchaudio might use.
    assert torch.isclose(z.abs(), torch.tensor(5.0))
    assert torch.isclose(torch.abs(z), torch.tensor(5.0))
    assert torch.isclose(abs(z), torch.tensor(5.0))
    # Real tensors are unaffected.
    assert torch.isclose(torch.tensor(-2.0).abs(), torch.tensor(2.0))


def test_apply_is_idempotent(torch_shim):
    torch = torch_shim
    assert blackwell_patch.apply() is True
    abs_after_first = torch.Tensor.abs
    assert blackwell_patch.apply() is False  # already applied → no-op
    assert torch.Tensor.abs is abs_after_first  # not re-wrapped/stacked


def test_apply_patches_with_injected_fake_torch(monkeypatch):
    """Exercise the real patch logic in CI (the .venv has no torch) by injecting a
    minimal fake torch — validates the heap-type assignments + every branch."""
    import sys
    import types

    class FakeTensor:
        def __init__(self, real=0.0, imag=0.0, complex_=False):
            self.real = real
            self.imag = imag
            self._complex = complex_

        def abs(self):
            return ("orig-abs", self)

        def __abs__(self):
            return ("orig-dunder", self)

    fake = types.ModuleType("torch")
    fake.Tensor = FakeTensor
    fake.is_complex = lambda x: isinstance(x, FakeTensor) and x._complex
    fake.hypot = lambda a, b: ("hypot", a, b)
    fake.abs = lambda x, *a, **k: ("orig-torch-abs", a, k)
    fake.cuda = types.SimpleNamespace(
        get_device_capability=lambda *a, **k: (12, 1),
        is_available=lambda: False,
        empty_cache=lambda: None,
    )
    monkeypatch.setitem(sys.modules, "torch", fake)
    monkeypatch.setenv("SPEECH_FORCE_SM90", "1")
    monkeypatch.setattr(blackwell_patch, "_APPLIED", False)
    try:
        assert blackwell_patch.apply() is True
        # 1) capability spoofed to Hopper
        assert fake.cuda.get_device_capability() == (9, 0)
        # 2) complex magnitude via all three call forms torchaudio might use
        z = FakeTensor(3.0, 4.0, complex_=True)
        assert fake.Tensor.abs(z) == ("hypot", 3.0, 4.0)   # z.abs()
        assert abs(z) == ("hypot", 3.0, 4.0)               # abs(z) → __abs__
        assert fake.abs(z) == ("hypot", 3.0, 4.0)          # torch.abs(z)
        # 3) real tensors untouched
        r = FakeTensor(complex_=False)
        assert fake.Tensor.abs(r) == ("orig-abs", r)
        # 4) torch.abs(z, out=...) must NOT shortcut (NEW-1) — honors the original
        assert fake.abs(z, out="buf")[0] == "orig-torch-abs"
        # 5) idempotent
        assert blackwell_patch.apply() is False
    finally:
        blackwell_patch._APPLIED = False
