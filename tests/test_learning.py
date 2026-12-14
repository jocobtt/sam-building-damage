"""Guards against a training loop that runs but doesn't learn.

The other tests check that training runs and its outputs round-trip. These check that, on a
tiny task with an obvious answer and fixed seeds, the loss really goes down and the model
beats guessing. A broken loss, a frozen backbone or labels shuffled apart from their images
all pass the other tests and fail here. They use a random tiny model, so they take seconds.

There is no equivalent for the detector. A randomly initialised tiny RT-DETR collapses within a
few steps: every query gets the same score whatever the image (its loss rises from about 11 to a
plateau near 28 at any learning rate from 1e-4 to 3e-3), so a loss assertion would test the toy
model rather than the loop. The loop itself was checked against the pretrained detector on bright
squares over dark noise: loss 323 -> 149 and F1 0.89 in 6 epochs, and the real runs' logged loss
fell from 30.8 to 8.3 and from 12.2 to 5.0. In the pipeline the detector is guarded by its
validation F1 and the promotion gate.
"""

import numpy as np

from sam_plat import damage

LEVEL_BRIGHTNESS = [30, 90, 150, 210]  # the after crop gets brighter with damage; the before crop is mid-grey


def damage_data(count, seed):
    rng = np.random.default_rng(seed)
    size = damage.Crop().size
    levels = np.arange(count) % 4
    crops = np.empty((count, 2, size, size, 3), dtype=np.uint8)
    crops[:, 0] = 120
    for i, level in enumerate(levels):
        crops[i, 1] = LEVEL_BRIGHTNESS[level]
    noise = rng.integers(-15, 16, crops.shape)
    return np.clip(crops + noise, 0, 255).astype(np.uint8), levels


def test_damage_classifier_learns_an_obvious_rule(tiny_resnet):
    train, val = damage_data(64, seed=0), damage_data(32, seed=1)
    model = damage.load_base(tiny_resnet)
    losses = []
    untrained = damage.scores(damage.predict_proba(model, val[0]), val[1])
    _, best = damage.train_classifier(
        model, train, val, epochs=6, batch_size=16, learning_rate=3e-3, seed=0,
        on_epoch=lambda epoch, loss, result: losses.append(loss),
    )  # fmt: skip
    # Margins are wide on purpose: across other initialisations the loss falls to 0.34-0.43 of its
    # start and macro-F1 reaches 0.67-1.0, against 0.1 untrained, so a different platform won't flake.
    assert losses[-1] < 0.6 * losses[0]
    assert best["macro_f1"] > 0.5 > untrained["macro_f1"]
