import numpy as np


def _execute(model, start, commands, gain):
    # Gain is hidden from both the predictor and the replay. Clip BEFORE scaling.
    return model.walk(start, np.clip(commands, -1., 1.) * gain)


def _codes(model, points):
    return model.encode(np.stack([model.frame(point) for point in points]))
