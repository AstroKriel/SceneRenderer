## { U-TEST

##
## === DEPENDENCIES
##

## stdlib
import dataclasses
import unittest

## third-party
import numpy

## local
from hlidskjalf.backdrop import (
    Backdrop,
    BackdropNoise,
    create_solid_backdrop,
)
from hlidskjalf.scene_types import FloatArray

##
## === HELPERS
##

GRADIENT: Backdrop = Backdrop(
    zenith_color=(0.0, 0.0, 1.0),
    horizon_color=(1.0, 0.0, 0.0),
    ground_color=(0.0, 1.0, 0.0),
    falloff=2.0,
)


def generate_directions(
    num_directions: int,
) -> FloatArray:
    """Generate unit vectors spread evenly over all directions."""
    vectors = numpy.random.default_rng(0).normal(size=(num_directions, 3))
    return vectors / numpy.linalg.norm(
        vectors,
        axis=1,
        keepdims=True,
    )


##
## === TEST SUITE
##


class TestBackdrop(unittest.TestCase):

    def test_solid_is_the_same_everywhere(
        self,
    ) -> None:
        colors = create_solid_backdrop((0.2, 0.4, 0.6)).compute_colors(generate_directions(100))
        numpy.testing.assert_allclose(colors, numpy.tile([0.2, 0.4, 0.6], (100, 1)))

    def test_gradient_runs_from_horizon_to_zenith(
        self,
    ) -> None:
        colors = GRADIENT.compute_colors(
            numpy.array([[1.0, 0.0, 0.0], [0.0, 0.8, 0.6], [0.0, 0.0, 1.0], [0.0, 0.0, -1.0]]),
        )
        numpy.testing.assert_allclose(colors[0], [1.0, 0.0, 0.0])
        numpy.testing.assert_allclose(colors[1], [numpy.exp(-1.2), 0.0, 1.0 - numpy.exp(-1.2)])
        numpy.testing.assert_allclose(colors[2], [numpy.exp(-2.0), 0.0, 1.0 - numpy.exp(-2.0)])
        numpy.testing.assert_allclose(colors[3], [0.0, 1.0, 0.0])

    def test_ground_continues_the_horizon_by_default(
        self,
    ) -> None:
        backdrop = dataclasses.replace(GRADIENT, ground_color=None)
        colors = backdrop.compute_colors(numpy.array([[0.0, 0.6, -0.8]]))
        numpy.testing.assert_allclose(colors, [[1.0, 0.0, 0.0]])


class TestBackdropNoise(unittest.TestCase):

    def compute_brightness(
        self,
        directions: FloatArray,
        *,
        backdrop_noise: BackdropNoise,
    ) -> FloatArray:
        white_backdrop = create_solid_backdrop(
            (1.0, 1.0, 1.0),
            backdrop_noise=backdrop_noise,
        )
        return white_backdrop.compute_colors(directions)[:, 0]

    def test_seed_sets_the_pattern(
        self,
    ) -> None:
        directions = generate_directions(100)
        brightness = self.compute_brightness(directions, backdrop_noise=BackdropNoise(seed=1))
        same_seed = self.compute_brightness(directions, backdrop_noise=BackdropNoise(seed=1))
        other_seed = self.compute_brightness(directions, backdrop_noise=BackdropNoise(seed=2))
        numpy.testing.assert_array_equal(brightness, same_seed)
        self.assertGreater(float(numpy.max(numpy.abs(brightness - other_seed))), 0.1)

    def test_statistics_over_many_patterns(
        self,
    ) -> None:
        ## two directions 0.3 apart, measured straight through the sphere, and one far away
        width = 0.3
        half_angle = numpy.arcsin(0.5 * width)
        directions = numpy.array(
            [
                [numpy.cos(half_angle), numpy.sin(half_angle), 0.0],
                [numpy.cos(half_angle), -numpy.sin(half_angle), 0.0],
                [-1.0, 0.0, 0.0],
            ],
        )
        ## weak enough that the brightness never reaches zero, where it is cut off
        samples = numpy.array(
            [
                self.compute_brightness(
                    directions,
                    backdrop_noise=BackdropNoise(
                        width=width,
                        strength=0.1,
                        seed=_seed,
                    ),
                ) for _seed in range(4000)
            ],
        )
        deviations = (samples - 1.0) / 0.1
        near_correlation = float(numpy.mean(deviations[:, 0] * deviations[:, 1]))
        far_correlation = float(numpy.mean(deviations[:, 0] * deviations[:, 2]))
        numpy.testing.assert_allclose(numpy.mean(samples, axis=0), 1.0, atol=0.01)
        numpy.testing.assert_allclose(numpy.std(samples, axis=0), 0.1, rtol=0.05)
        self.assertAlmostEqual(near_correlation, numpy.exp(-0.5), delta=0.05)
        self.assertAlmostEqual(far_correlation, 0.0, delta=0.06)

    def test_strong_noise_never_gives_negative_light(
        self,
    ) -> None:
        brightness = self.compute_brightness(
            generate_directions(2000),
            backdrop_noise=BackdropNoise(strength=1.0),
        )
        self.assertEqual(float(numpy.min(brightness)), 0.0)


##
## === ENTRY POINT
##

if __name__ == "__main__":
    unittest.main()

## } U-TEST
