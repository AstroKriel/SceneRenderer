## { U-TEST

##
## === DEPENDENCIES
##

## stdlib
import unittest

## local
from hlidskjalf.scene_types import OrbitalCamera
from hlidskjalf.views import place_window
from hlidskjalf.views.place_window import WindowPlacement

##
## === GLOBAL PARAMS
##

ORBITAL_CAMERA: OrbitalCamera = OrbitalCamera(
    target=(0.0, 0.0, 0.0),
    distance=2.0,
    azimuth=0.0,
    elevation=0.0,
    field_of_view=1.0,
    num_pixels_x=64,
    num_pixels_z=48,
)

##
## === TEST SUITE
##


class TestWindowPlacement(unittest.TestCase):

    def test_window_fits_half_the_screen_by_default(
        self,
    ) -> None:
        for screen_size, window_size in [
            ((1000, 1000), (500, 375)),
            ((2000, 600), (400, 300)),
        ]:
            with self.subTest(screen_size=screen_size):
                self.assertEqual(
                    place_window.compute_window_size(
                        WindowPlacement(),
                        orbital_camera=ORBITAL_CAMERA,
                        screen_size=screen_size,
                    ),
                    window_size,
                )

    def test_window_stays_on_the_screen(
        self,
    ) -> None:
        for center, window_position in [
            ((0.5, 0.5), (300, 200)),
            ((0.0, 0.0), (0, 0)),
            ((1.0, 1.0), (600, 400)),
            ((0.25, 0.5), (50, 200)),
        ]:
            with self.subTest(center=center):
                self.assertEqual(
                    place_window.compute_window_position(
                        WindowPlacement(center=center),
                        window_size=(400, 300),
                        screen_size=(1000, 700),
                    ),
                    window_position,
                )

    def test_values_outside_the_screen_are_refused(
        self,
    ) -> None:
        for screen_fraction in (0.0, -0.5, 1.5, float("nan")):
            with self.subTest(screen_fraction=screen_fraction), self.assertRaises(ValueError):
                WindowPlacement(screen_fraction=screen_fraction)
        for center in ((-0.1, 0.5), (0.5, 1.1)):
            with self.subTest(center=center), self.assertRaises(ValueError):
                WindowPlacement(center=center)


##
## === ENTRY POINT
##

if __name__ == "__main__":
    unittest.main()

## } U-TEST
