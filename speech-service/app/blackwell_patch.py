"""Blackwell / sm_121 compatibility shim for the in-process pyannote backend.

The GPU host is an NVIDIA Blackwell (e.g. GB10) (DGX-class host): aarch64 Grace CPU + Blackwell GPU with
compute capability sm_121. As of mid-2026 the shipped NVRTC/torchaudio stack
doesn't emit sm_121 kernels, so pyannote's torchaudio FFT path (`rfft(...).abs()`)
crashes with an NVRTC/Jiterator error — even though Whisper STT and wav2vec2 run
fine. The verified workaround (from the `mekopa/whisperx-blackwell` write-up) is:

  1. spoof ``torch.cuda.get_device_capability()`` to ``(9, 0)`` — Hopper SM_90 is
     binary-compatible with sm_121, so cached kernels load; and
  2. replace the complex-FFT magnitude ``|z| = sqrt(re² + im²)`` so it never hits
     the broken Jiterator path. torchaudio reaches this via any of three forms —
     ``z.abs()``, ``torch.abs(z)``, ``abs(z)`` (``__abs__``) — so we cover all
     three (use ``torch.hypot`` for an overflow-safe magnitude).

This is a **temporary** shim, **opt-in** via ``SPEECH_FORCE_SM90=1``, **idempotent**,
and **fails closed**: if the flag is unset or torch isn't importable (CI / stub
hosts) it is a silent no-op. Remove it once NVIDIA ships an NVRTC that knows
sm_121 (or when basing the image on an NGC PyTorch container that already does).
"""

import os

_APPLIED = False


def _forced() -> bool:
    return os.environ.get("SPEECH_FORCE_SM90", "").strip() == "1"


def apply() -> bool:
    """Apply the sm_121→sm_90 shim. Returns True iff it patched torch on this call.

    No-op (returns False, never raises) when not forced, already applied, or when
    torch isn't installed.
    """
    global _APPLIED
    if _APPLIED or not _forced():
        return False
    try:
        import torch
    except Exception:
        return False

    # 1) Force Hopper capability so sm_90 kernels are selected for the Blackwell GPU.
    try:
        _orig_cap = torch.cuda.get_device_capability

        def _spoofed_capability(*args, **kwargs):  # noqa: ANN002, ANN003
            return (9, 0)

        _spoofed_capability._speech_orig = _orig_cap  # original, for restore/debug
        torch.cuda.get_device_capability = _spoofed_capability
    except Exception:
        return False

    # 2) Bypass the complex-magnitude Jiterator crash on every call form torchaudio
    #    might use: z.abs(), torch.abs(z), abs(z). |z| = hypot(re, im) (overflow-safe).
    try:
        _orig_tensor_abs = torch.Tensor.abs
        _orig_torch_abs = torch.abs

        def _safe_abs(self):  # noqa: ANN001
            if torch.is_complex(self):
                return torch.hypot(self.real, self.imag)
            return _orig_tensor_abs(self)

        def _safe_torch_abs(x, *args, **kwargs):  # noqa: ANN001, ANN002, ANN003
            # Only shortcut the plain torch.abs(z) form. Anything with out=/extra
            # args (e.g. torch.abs(z, out=buf)) must go to the original so the out
            # buffer is written correctly — never silently dropped.
            if not args and not kwargs:
                try:
                    if torch.is_complex(x):
                        return torch.hypot(x.real, x.imag)
                except (TypeError, AttributeError):
                    pass  # not a tensor (e.g. a Python number) → original behavior
            return _orig_torch_abs(x, *args, **kwargs)

        _safe_abs._speech_orig = _orig_tensor_abs
        _safe_torch_abs._speech_orig = _orig_torch_abs
        torch.Tensor.abs = _safe_abs  # type: ignore[assignment]
        torch.Tensor.__abs__ = _safe_abs  # type: ignore[assignment]  # abs(z)
        torch.abs = _safe_torch_abs  # type: ignore[assignment]
    except Exception:
        # Patch site moved — the capability spoof alone is often enough; don't
        # fail the whole shim over the magnitude bypass.
        pass

    _APPLIED = True
    return True
