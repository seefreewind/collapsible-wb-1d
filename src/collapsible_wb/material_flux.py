"""Material-face fluctuations and the physical-trace entropy budget."""

import numpy as np

from .es_flux import ec, roe
from .physics import c2, flux, head, invert


def head_jump(left, right, ml, mr):
    """Right minus left. Cancel the pressure datum before adding kinetic terms."""
    intrinsic = head(*right, *mr[:2], 0.) - head(*left, *ml[:2], 0.)
    return intrinsic + (mr[2] - ml[2])


def path_penalty(left, right, material_left, material_right):
    """Head/discharge path, with one-sided fluctuations in supercritical flow."""
    a, q = left
    b, j = right
    ul, ur = q / a, j / b
    cl2, cr2 = c2(a, *material_left[:2]), c2(b, *material_right[:2])
    dq = j - q
    dh = head_jump(left, right, material_left, material_right)
    scale = np.sqrt(a * b / (0.5 * (cl2 + cr2)))
    loss = 0.5 * (scale * dh**2 + dq**2 / scale)

    dl_a, dr_a = 0.5 * (dq - scale * dh), 0.5 * (dq + scale * dh)
    dl_q = ul * dl_a + 0.5 * a * (dh - dq / scale)
    dr_q = ur * dr_a + 0.5 * b * (dh + dq / scale)

    forward = (ul > 0) & (ur > 0) & (ul**2 > cl2) & (ur**2 > cr2)
    reverse = (ul < 0) & (ur < 0) & (ul**2 > cl2) & (ur**2 > cr2)
    reverse_q = ul * dq + a * dh + (loss + dq * dh) / np.where(reverse, ul, 1.)
    forward_q = ur * dq + b * dh + (loss - dq * dh) / np.where(forward, ur, 1.)
    dl = np.array([
        np.where(forward, 0., np.where(reverse, dq, dl_a)),
        np.where(forward, 0., np.where(reverse, reverse_q, dl_q)),
    ])
    dr = np.array([
        np.where(reverse, 0., np.where(forward, dq, dr_a)),
        np.where(reverse, 0., np.where(forward, forward_q, dr_q)),
    ])
    return dl, dr, loss, forward | reverse


def physical_production(left, right, material_left, material_right, dl, dr):
    """Evaluate the entropy production using one common mass flux."""
    q, j = left[1], right[1]
    ul, ur = q / left[0], j / right[0]
    mass = q + dl[0]
    return (
        -head_jump(left, right, material_left, material_right) * mass
        + ul * (dl[1] - ul * dl[0])
        + ur * (dr[1] - ur * dr[0])
    )


def reconstructed(left, right, material_left, material_right):
    """Uncorrected Roe fluctuations in the lexicographically chosen material."""
    kl, rl, el = material_left
    kr, rr, er = material_right
    use_left = (el > er) | ((el == er) & ((kl > kr) | ((kl == kr) & (rl >= rr))))
    m = tuple(np.where(use_left, l, r) for l, r in zip(material_left, material_right))
    same = (kl == kr) & (rl == rr) & (el == er)
    area, flow = np.where(use_left, right, left)
    source = tuple(np.where(use_left, r, l) for l, r in zip(material_left, material_right))
    sup = (flow / area)**2 > c2(area, *source[:2])

    def project(a, q, src, ref, branch):
        # The inversion uses the reference side as the local pressure datum.
        target = head(a, q, *src[:2], src[2] - ref[2])
        return invert(target, q, *ref[:2], 0., branch, clip=True)

    try:
        projected = project(area, flow, source, m, sup)
    except ValueError:
        # Isolate an out-of-range projection to its face before falling back.
        projected = np.empty_like(area, dtype=float)
        for idx in np.ndindex(area.shape):
            try:
                projected[idx] = project(
                    area[idx], flow[idx], tuple(v[idx] for v in source),
                    tuple(v[idx] for v in m), sup[idx],
                )
            except ValueError:
                projected[idx] = np.nan

    valid = same | (np.isfinite(projected) & (projected > 0))
    projected = np.where(same | ~valid, area, projected)
    a = np.array([np.where(use_left, left[0], projected), left[1]])
    b = np.array([np.where(use_left, projected, right[0]), right[1]])
    star = ec(a, b, *m[:2]) - 0.5 * roe(a, b, *m[:2])
    return star - flux(*a, *m[:2]), flux(*b, *m[:2]) - star, valid


def entropy_checked_ghr(left, right, material_left, material_right):
    """Blend the original GHR fluctuations toward the dissipative path.

    The final output is (left, right, production, fraction of path penalty).
    Use the one-sided path outright when both supercritical velocities have
    the same sign, so the interface cannot perturb the upstream cell.
    """
    dl, dr, valid = reconstructed(left, right, material_left, material_right)
    fallback_l, fallback_r, path_loss, one_sided = path_penalty(
        left, right, material_left, material_right
    )
    raw_loss = physical_production(left, right, material_left, material_right, dl, dr)
    valid = valid & np.isfinite(raw_loss) & ~one_sided
    deficit = np.where(valid, np.maximum(-raw_loss, 0), 0)
    # For a negative loss, solve the linear constraint in the mixing fraction.
    # A small margin moves the candidate to the dissipative side in roundoff.
    denominator = path_loss + deficit
    weight = np.divide(
        deficit, denominator, out=np.zeros_like(denominator), where=deficit > 0
    )
    margin = 16 * np.finfo(float).eps
    weight = np.where(valid, np.where(deficit > 0, np.minimum(weight + margin, 1), 0), 1)
    dl = np.where(weight == 1, fallback_l, (1 - weight) * dl + weight * fallback_l)
    dr = np.where(weight == 1, fallback_r, (1 - weight) * dr + weight * fallback_r)
    loss = physical_production(left, right, material_left, material_right, dl, dr)
    # Roundoff can dominate the entropy production at the minimal blend.
    # Reevaluate the full path if the computed candidate is still negative.
    retry = (weight < 1) & (loss < 0)
    dl = np.where(retry, fallback_l, dl)
    dr = np.where(retry, fallback_r, dr)
    loss = np.where(
        retry, physical_production(left, right, material_left, material_right, dl, dr), loss
    )
    return dl, dr, loss, np.where(retry, 1., weight)
