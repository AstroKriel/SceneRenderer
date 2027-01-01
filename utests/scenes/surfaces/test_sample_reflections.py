## { U-TEST

##
## === DEPENDENCIES
##

## stdlib
import math
import unittest

## third-party
import numpy

## local
from hlidskjalf import vector_operators
from hlidskjalf.scene_types import FloatArray
from hlidskjalf.scenes.surfaces import _sample_reflections
from hlidskjalf.vector_operators import Vector

##
## === GLOBAL PARAMS
##

NUM_SAMPLES: int = 20_000
UP: Vector = (0.0, 0.0, 1.0)

##
## === HELPERS
##


def sample_directions(
    ray_direction: Vector,
    *,
    exponent: float,
) -> FloatArray:
    """Reflect one ray many times off a level surface; shape (NUM_SAMPLES, 3)."""
    random_numbers = _sample_reflections.draw_random_numbers(
        ray_seeds=numpy.arange(NUM_SAMPLES),
        num_reflections=1,
    )
    return numpy.array(
        [
            _sample_reflections.sample_reflected_direction(ray_direction, UP, exponent, (_pair[0], _pair[1]))
            for _pair in random_numbers[:, 0]
        ],
    )


##
## === TEST SUITE
##


class TestRandomNumbers(unittest.TestCase):

    def test_scene_without_reflections_needs_none(
        self,
    ) -> None:
        random_numbers = _sample_reflections.draw_random_numbers(
            ray_seeds=numpy.arange(3),
            num_reflections=0,
        )
        self.assertEqual(random_numbers.shape, (3, 0, 2))

    def test_every_reflection_gets_its_own(
        self,
    ) -> None:
        random_numbers = _sample_reflections.draw_random_numbers(
            ray_seeds=numpy.arange(100),
            num_reflections=3,
        )
        self.assertEqual(random_numbers.shape, (100, 3, 2))
        self.assertEqual(numpy.unique(random_numbers).size, random_numbers.size)
        self.assertTrue(numpy.all((random_numbers >= 0.0) & (random_numbers < 1.0)))


class TestReflectedDirection(unittest.TestCase):

    def test_infinite_exponent_is_a_mirror(
        self,
    ) -> None:
        ray_direction = (0.6, 0.0, -0.8)
        self.assertEqual(
            _sample_reflections.sample_reflected_direction(ray_direction, UP, math.inf, (0.5, 0.5)),
            vector_operators.mirror_direction(ray_direction, UP),
        )

    def test_spread_matches_highlight(
        self,
    ) -> None:
        ## for angles that come up as often as cos^n says, the average cosine is (n + 1) / (n + 2)
        for exponent in [2.0, 30.0]:
            directions = sample_directions((0.0, 0.0, -1.0), exponent=exponent)
            numpy.testing.assert_allclose(numpy.linalg.norm(directions, axis=1), 1.0, atol=1e-12)
            numpy.testing.assert_allclose(
                numpy.mean(directions, axis=0),
                (0.0, 0.0, (exponent + 1.0) / (exponent + 2.0)),
                atol=0.02,
            )

    def test_never_points_into_the_surface(
        self,
    ) -> None:
        directions = sample_directions((0.995, 0.0, -math.sqrt(1.0 - 0.995**2)), exponent=2.0)
        self.assertGreaterEqual(float(numpy.min(directions[:, 2])), 0.0)


##
## === ENTRY POINT
##

if __name__ == "__main__":
    unittest.main()

## } U-TEST
