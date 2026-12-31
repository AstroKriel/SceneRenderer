## { U-TEST

##
## === DEPENDENCIES
##

## stdlib
import dataclasses
import math
import unittest

## third-party
import numpy

## local
from hlidskjalf import create_camera_rays
from hlidskjalf.scene_types import OrbitalCamera
from hlidskjalf.views import move_camera

##
## === TEST SUITE
##

ORBITAL_CAMERA: OrbitalCamera = OrbitalCamera(
    target=(0.0, 0.0, 0.0),
    distance=2.0,
    azimuth=0.0,
    elevation=0.0,
    field_of_view=1.0,
    num_pixels_x=40,
    num_pixels_z=30,
)


class TestMoveCamera(unittest.TestCase):

    def test_scene_follows_mouse(
        self,
    ) -> None:
        ## for the near side to move right and down, the camera must move left and up
        orbital_camera = move_camera.rotate_camera(
            ORBITAL_CAMERA,
            drag_right=0.1,
            drag_down=0.1,
        )
        camera_position = create_camera_rays.compute_camera_position(orbital_camera)
        self.assertLess(camera_position[0], 0.0)
        self.assertGreater(camera_position[2], 0.0)

    def test_rotation_stops_overhead(
        self,
    ) -> None:
        orbital_camera = move_camera.rotate_camera(
            ORBITAL_CAMERA,
            drag_right=0.0,
            drag_down=10.0,
        )
        self.assertAlmostEqual(orbital_camera.elevation, 0.5 * math.pi)

    def test_panning_keeps_target_under_mouse(
        self,
    ) -> None:
        orbital_camera = dataclasses.replace(
            ORBITAL_CAMERA,
            azimuth=0.7,
            elevation=0.4,
        )
        panned_orbital_camera = move_camera.pan_camera(
            orbital_camera,
            drag_right=0.2,
            drag_down=0.1,
        )
        right, forward, up = create_camera_rays.compute_camera_axes(panned_orbital_camera)
        offset = numpy.array(
            ORBITAL_CAMERA.target,
        ) - create_camera_rays.compute_camera_position(panned_orbital_camera)
        view_height = 2.0 * float(offset @ forward) * math.tan(0.5 * orbital_camera.field_of_view)
        ## the old target started in the middle, so where it is now is how far it moved
        self.assertAlmostEqual(float(offset @ right) / view_height, 0.2)
        self.assertAlmostEqual(float(offset @ up) / view_height, -0.1)

    def test_zoom_in_and_out_returns(
        self,
    ) -> None:
        closer_orbital_camera = move_camera.zoom_camera(ORBITAL_CAMERA, num_notches=3)
        self.assertLess(closer_orbital_camera.distance, ORBITAL_CAMERA.distance)
        returned_orbital_camera = move_camera.zoom_camera(closer_orbital_camera, num_notches=-3)
        self.assertAlmostEqual(returned_orbital_camera.distance, ORBITAL_CAMERA.distance)

    def test_coarse_camera_keeps_at_least_one_pixel(
        self,
    ) -> None:
        coarse_orbital_camera = move_camera.coarsen_camera(ORBITAL_CAMERA, pixel_divisor=32)
        self.assertEqual((coarse_orbital_camera.num_pixels_x, coarse_orbital_camera.num_pixels_z), (1, 1))


##
## === ENTRY POINT
##

if __name__ == "__main__":
    unittest.main()

## } U-TEST
