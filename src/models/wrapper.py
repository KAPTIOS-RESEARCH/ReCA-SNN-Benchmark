import torch
from torch import nn
from spikingjelly.activation_based import functional, neuron
from src.models.config import ModelConfig, SNNReadout

try:
    import cupy
    HAS_CUPY = True
except ImportError:
    HAS_CUPY = False

class SpikingWrapper(nn.Module):
    def __init__(self, backbone: nn.Module, config: ModelConfig):
        super().__init__()
        self.backbone = backbone
        self.n_steps = config.snn_config.n_steps
        self.readout = config.snn_config.readout
        self.mpp_std = config.snn_config.mpp_std
        self.channel_as_time = config.snn_config.channel_as_time
        self._backend_set = False

        if self.channel_as_time and self.readout == SNNReadout.MEMBRANE:
            raise ValueError(
                "snn_config.channel_as_time and readout='membrane' are incompatible: "
                "membrane readout collapses T into a single accumulated value, but "
                "channel_as_time needs every per-step output kept and re-stacked."
            )

        self.__class__ = type(
            f"Spiking{type(backbone).__name__}",
            (type(self),),
            {},
        )

        self.readout_neuron = None
        if self.readout == SNNReadout.MEMBRANE:
            # v_threshold=inf: never fires, so this is a pure leaky
            # integrator, not a spiking neuron. v_reset must stay finite --
            # spikingjelly's soft reset computes `spike * v_threshold`, and
            # with spike frozen at 0 that's `0 * inf = nan` if v_reset=None.
            self.readout_neuron = neuron.LIFNode(v_threshold=float("inf"), v_reset=0.0)

        # Single-step mode: the T loop is driven by hand in `forward` (below)
        # instead of spikingjelly's built-in multi-step path, so `apply_mpp`
        # has somewhere to run *between* timesteps. Multi-step mode runs all
        # T steps inside one C-level call, leaving no point to inject noise
        # mid-simulation -- every neuron's `v` is still an uninitialized
        # float at the moment `forward` would call it.
        functional.set_step_mode(self, step_mode="s")

    def apply_mpp(self) -> None:
        """Perturb every LIFNode's membrane potential with Gaussian noise.

        Ported from ``DnSNN.apply_mpp``. Skips any neuron whose state hasn't
        been materialized into a tensor yet (e.g. before the first step of
        a simulation has run) -- ``module.v`` is a plain float until then.
        """
        for module in self.modules():
            if isinstance(module, neuron.LIFNode):
                v = module.v
                if not isinstance(v, torch.Tensor):
                    continue
                noise = torch.randn_like(v) * self.mpp_std
                v.data.add_(noise)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self._backend_set:
            backend = "cupy" if x.device.type == "cuda" and HAS_CUPY else "torch"
            functional.set_backend(self, backend)
            self._backend_set = True

        functional.reset_net(self)
        inject_mpp = self.training and self.mpp_std > 0

        if self.channel_as_time:
            return self._forward_channel_as_time(x, inject_mpp)

        if self.n_steps <= 1:
            return self.backbone(x)

        # Same static input fed at every timestep (rate-coded input), run
        # step-by-step so the LIF/IF states persist and accumulate across
        # calls exactly as spikingjelly's multi-step mode would, but with a
        # seam to perturb the membrane state after each step.
        outputs = []
        for _ in range(self.n_steps):
            out_t = self.backbone(x)
            if self.readout_neuron is not None:
                # Discard the (all-zero) spike output; the membrane potential
                # is the continuous readout, updated each step.
                self.readout_neuron(out_t)
            else:
                outputs.append(out_t)
            if inject_mpp:
                self.apply_mpp()

        if self.readout_neuron is not None:
            return self.readout_neuron.v
        # Rate-coded readout: average the per-timestep outputs back down to [N, ...]
        return torch.stack(outputs, dim=0).mean(0)

    def _forward_channel_as_time(self, x: torch.Tensor, inject_mpp: bool) -> torch.Tensor:
        """Real sequential structure in place of a repeated static image.

        A 5-D volume [B, C, D, H, W] steps over its depth axis, each step
        keeping the full channel width -- a 2-D backbone gets 3-D-volume
        processing via the SNN's temporal recurrence, with no Conv3d
        involved. A multi-channel 4-D image [B, C, H, W] (e.g. RGB) instead
        steps over its channel axis, one plane at a time (backbone built
        with `in_channels=1`), letting the LIF states carry information
        from one channel's pass into the next's rather than treating
        channels as independent.

        Per-step outputs are re-stacked along the same axis they were split
        from, so shapes round-trip: [B, C, D, H, W] in -> same out; a 4-D
        [B, C, H, W] with a `DnCNN`-style 1-channel-in/1-channel-out
        backbone also round-trips, since C single-channel outputs
        concatenate back to C channels.
        """
        if x.dim() == 5:
            axis = 2
            step = lambda t: x.select(axis, t)
        elif x.dim() == 4 and x.shape[1] > 1:
            axis = 1
            step = lambda t: x.select(axis, t).unsqueeze(1)
        else:
            raise ValueError(
                "channel_as_time needs a 5-D volume [B,C,D,H,W] or a multi-channel "
                f"4-D image [B,C,H,W], got shape {tuple(x.shape)}"
            )

        outputs = []
        for t in range(x.shape[axis]):
            outputs.append(self.backbone(step(t)))
            if inject_mpp:
                self.apply_mpp()

        return torch.cat(outputs, dim=1) if axis == 1 else torch.stack(outputs, dim=axis)