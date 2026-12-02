"""Calibration and native reconstruction objective for an ordinary K4 down failure."""
import torch


def add_native_row_objective(hessian, native, ordinary):
    """Add a source-only unit of relative native-row loss to a unit of calibration loss."""
    H = hessian['H']
    if (hessian['finalized'] or hessian['count'] <= 0 or native.ndim != 2 or ordinary.shape != native.shape
            or H.shape != (len(native), len(native)) or H.dtype != torch.float32):
        raise ValueError('rank-one fallback requires the unfactored calibration Hessian and matching native rows')
    native_energy = torch.empty(len(native), device=native.device, dtype=torch.float64)
    residual_energy = torch.empty_like(native_energy)
    for first in range(0, len(native), 128):
        block = slice(first, first + 128)
        reference = native[block].double()
        residual_energy[block] = (ordinary[block].double() - reference).square_().sum(1)
        native_energy[block] = reference.square_().sum(1)
    if not torch.isfinite(residual_energy).all() or not torch.isfinite(native_energy).all():
        raise ValueError('nonfinite native source or decoded weights')
    if torch.any((native_energy == 0) & (residual_energy != 0)):
        raise ValueError('decoded source-zero row has nonzero output')
    relative = torch.where(native_energy > 0, residual_energy / native_energy, 0)
    selected = int(relative.argmax())
    if relative[selected] <= 0:
        raise ValueError('no nonzero relative source error')
    # tr(W.T @ H @ W) in native input-major orientation. Bound FP64 scratch by
    # the calibration Hessian plus one 128-column native and product tile.
    H64 = H.double()
    reference_energy = H64.new_zeros(())
    for first in range(0, native.shape[1], 128):
        columns = native[:, first:first + 128].double()
        reference_energy.add_((H64 @ columns).mul_(columns).sum())
    coefficient = (reference_energy / native_energy[selected]).item()
    if not 0 < coefficient < float('inf'):
        raise ValueError('invalid source-row objective weight')
    before = H[selected, selected].item()
    H[selected, selected].add_(coefficient)
    if not torch.isfinite(H[selected, selected]):
        raise ValueError('source-row objective exceeds captured Hessian dtype')
    return dict(fallback_row_index=selected, ordinary_source_row_nmse=relative[selected].item(),
                native_row_energy=native_energy[selected].item(), calibration_reference=reference_energy.item(),
                coefficient=coefficient, diagonal_before=before, diagonal_after=H[selected, selected].item())
