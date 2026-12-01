"""Full ISM RIRs and arrival-relative early responses; CUDA is imported lazily."""
import numpy as np

from .spatial import SAMPLE_RATE, SOUND_SPEED


def generate_rirs(scene, positions):
    """Accept [source, position, xyz], including a singleton static position axis."""
    try:
        import gpuRIR
    except ImportError as exc:
        raise RuntimeError('Install requirements-spatial.txt and a compatible CUDA toolkit to render mc_static') from exc
    positions = np.asarray(positions, dtype=np.float64)
    if positions.ndim != 3 or positions.shape[-1] != 3:
        raise ValueError('RIR positions must have shape [source, position, 3]')
    room = np.array(scene['room_dimensions_m'])
    microphones = np.array(scene['microphones_m'])
    duration = scene['rt60_s']
    images = gpuRIR.t2n(duration, room, c=SOUND_SPEED)
    # Explicit Tdiff=Tmax keeps the existing recipe's full ISM, without random tails.
    response = gpuRIR.simulateRIR(
        room, np.array(scene['wall_reflection_coefficients']),
        positions.reshape(-1, 3), microphones, images, duration, SAMPLE_RATE,
        Tdiff=duration, c=SOUND_SPEED,
    )
    response = np.asarray(response, dtype=np.float64).reshape(*positions.shape[:2], len(microphones), -1)
    if not np.isfinite(response).all():
        raise ValueError('Nonfinite RIR values')
    return response


def early_rirs(full, positions, microphones, early_window_ms):
    early = full.copy()
    window = round(early_window_ms * SAMPLE_RATE / 1000)
    for source, trajectory in enumerate(positions):
        for frame, position in enumerate(trajectory):
            for channel, microphone in enumerate(microphones):
                arrival = round(np.linalg.norm(position - microphone) / SOUND_SPEED * SAMPLE_RATE)
                cutoff = arrival + window
                if cutoff > full.shape[-1]:
                    raise ValueError('RIR shorter than arrival + early window; increase RT60 or reduce early_window_ms')
                early[source, frame, channel, cutoff:] = 0.0
    return early
