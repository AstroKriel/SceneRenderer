## { U-TEST

##
## === DEPENDENCIES
##

## stdlib
import dataclasses
import math
import subprocess
import sys
import tempfile
import unittest

from pathlib import Path

## third-party
import numpy

from matplotlib import image as mpl_image
from PIL import Image

## local
from hlidskjalf.scene_types import FloatArray, OrbitalCamera
from hlidskjalf.views import (
    camera_info,
    choose_view,
    move_camera,
)
from hlidskjalf.views.choose_view import Views

##
## === HELPERS
##

ORBITAL_CAMERA: OrbitalCamera = OrbitalCamera(
    target=(0.0, 0.0, 0.0),
    distance=2.0,
    azimuth=0.5,
    elevation=0.0,
    field_of_view=1.0,
    num_pixels_x=400,
    num_pixels_z=300,
)


class DirectionScene:
    """Each ray has a colour set by where it points, so that every view looks different."""

    def compute_ray_colors(
        self,
        *,
        ray_origin: FloatArray,  # pyright: ignore[reportUnusedParameter]
        ray_directions: FloatArray,
    ) -> FloatArray:
        return 0.5 + 0.5 * ray_directions


def save_view(
    *,
    view: str | Views,
    output_dir: Path,
    show_camera_info: bool,
) -> OrbitalCamera:
    return choose_view.show_scene(
        DirectionScene(),
        orbital_camera=ORBITAL_CAMERA,
        view=view,
        output_dir=output_dir,
        scene_name="scene",
        show_camera_info=show_camera_info,
        num_orbit_frames=4,
    )


##
## === TEST SUITES
##


class TestShowScene(unittest.TestCase):

    def test_member_or_value_is_accepted(
        self,
    ) -> None:
        self.assertIs(choose_view.resolve_view("orbit"), Views.ORBIT)
        self.assertIs(choose_view.resolve_view(Views.ORBIT), Views.ORBIT)
        self.assertIs(choose_view.resolve_view("Orbit"), Views.ORBIT)
        with self.assertRaisesRegex(ValueError, "snapshot.*got `movie`"):
            choose_view.resolve_view("movie")

    def test_snapshot_info_only_changes_top_left(
        self,
    ) -> None:
        pictures: list[FloatArray] = []
        for show_camera_info in (False, True):
            with tempfile.TemporaryDirectory() as output_dir:
                last_orbital_camera = save_view(
                    view="snapshot",
                    output_dir=Path(output_dir),
                    show_camera_info=show_camera_info,
                )
                pictures.append(mpl_image.imread(Path(output_dir) / "scene.png"))
            self.assertEqual(last_orbital_camera, ORBITAL_CAMERA)
        is_changed = numpy.any(pictures[0] != pictures[1], axis=-1)
        num_rows, num_cols, _ = camera_info.draw_camera_panel(ORBITAL_CAMERA).shape
        self.assertTrue(is_changed[0, 0])
        self.assertFalse(numpy.any(is_changed[num_rows:]))
        self.assertFalse(numpy.any(is_changed[:, num_cols:]))

    def test_orbit_goes_around_once(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as output_dir:
            save_view(
                view=Views.ORBIT,
                output_dir=Path(output_dir),
                show_camera_info=True,
            )
            with Image.open(Path(output_dir) / "scene_orbit.gif") as animation:
                self.assertEqual(getattr(animation, "n_frames"), 4)
        azimuths = [
            _orbital_camera.azimuth for _orbital_camera in move_camera.create_orbit_cameras(
                ORBITAL_CAMERA,
                num_frames=4,
            )
        ]
        numpy.testing.assert_allclose(azimuths, 0.5 + 0.5 * math.pi * numpy.arange(4))

    def test_saving_does_not_need_pygame(
        self,
    ) -> None:
        ## a fresh interpreter, because other tests have already imported pygame
        code = (
            "import sys; sys.modules['pygame'] = None\n"
            "import test_choose_view as tests, tempfile, pathlib\n"
            "for view in ('snapshot', 'orbit'):\n"
            "    with tempfile.TemporaryDirectory() as output_dir:\n"
            "        tests.save_view(view=view, output_dir=pathlib.Path(output_dir), show_camera_info=True)\n"
        )
        subprocess.run(
            [sys.executable, "-c", code],
            cwd=Path(__file__).parent,
            check=True,
        )


class TestFormatCamera(unittest.TestCase):

    def test_pasting_back_gives_the_same_view(
        self,
    ) -> None:
        for length_unit in (1e-20, 1.0, 3e18):
            with self.subTest(length_unit=length_unit):
                orbital_camera = dataclasses.replace(
                    ORBITAL_CAMERA,
                    target=(0.12 * length_unit, -0.3 * length_unit, 1e-17 * length_unit),
                    distance=2.349 * length_unit,
                )
                values = {
                    _name: eval(_text)
                    for _name, _text in camera_info.format_camera(orbital_camera).items()
                }
                pasted_orbital_camera = dataclasses.replace(orbital_camera, **values)
                numpy.testing.assert_allclose(
                    pasted_orbital_camera.target,
                    orbital_camera.target,
                    rtol=0.0,
                    atol=1e-3 * orbital_camera.distance,
                )
                self.assertAlmostEqual(
                    pasted_orbital_camera.distance / orbital_camera.distance,
                    1.0,
                    places=3,
                )
                self.assertEqual(pasted_orbital_camera.azimuth, orbital_camera.azimuth)


##
## === ENTRY POINT
##

if __name__ == "__main__":
    unittest.main()

## } U-TEST
