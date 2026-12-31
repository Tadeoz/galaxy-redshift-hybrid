"""Small networks that turn the 232 features into a redshift.

All of them squeeze the features through four numbers in the middle. In the photonic heads
the four numbers are the average detector outputs of a simulated photonic circuit whose
beam splitter angles are set by the layer before it. In the classical head they come from
an ordinary tanh layer.
"""
from torch import nn

FEATURES, HIDDEN, MODES = 232, 64, 4

# Light entering the four modes of the circuit, and the number of delay loops.
CIRCUITS = {
    "single_photons": {"state": (1, 0, 1, 0), "loops": 1, "options": {}},
    "squeezed_light": {"state": (0.5, 1.7, 0.5, 1.7), "loops": 2, "options": {"backend": "gbs"}},
}
KINDS = ("classical", *CIRCUITS)


def photonic_layer(kind, shots):
    # ptseries is ORCA Computing's own library and has to be installed separately.
    from ptseries.models import PTLayer
    from ptseries.tbi import create_tbi

    circuit = CIRCUITS[kind]
    tbi = create_tbi(n_loops=circuit["loops"], **circuit["options"])
    angles = tbi.calculate_n_beam_splitters(MODES)
    layer = PTLayer(input_state=circuit["state"], in_features=angles, tbi=tbi,
                    observable="mean", n_samples=shots, gradient_mode="parameter-shift")
    return angles, layer


def build_head(kind, shots):
    if kind == "classical":
        width, middle = MODES, nn.Tanh()
    else:
        width, middle = photonic_layer(kind, shots)
    return nn.Sequential(nn.Linear(FEATURES, HIDDEN), nn.ReLU(), nn.Linear(HIDDEN, width), middle,
                         nn.Linear(MODES, HIDDEN), nn.ReLU(), nn.Linear(HIDDEN, 1))
