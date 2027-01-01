## { U-TEST

##
## === DEPENDENCIES
##

## stdlib
import unittest

from typing import Any

## third-party
import numpy

## local
from hlidskjalf.scene_types import OrbitalCamera
from hlidskjalf.views import camera_info, draw_text_boxes
from hlidskjalf.views.draw_text_boxes import Corners, TextBoxStyle

##
## === GLOBAL PARAMS
##

NUM_PIXELS_X: int = 400
NUM_PIXELS_Z: int = 300

##
## === TEST SUITES
##


class TestTextBoxStyle(unittest.TestCase):

    def test_values_that_cannot_be_drawn_are_refused(
        self,
    ) -> None:
        settings: list[dict[str, Any]] = [
            {
                "corner": "middle",
            },
            {
                "text_size_px": 0.0,
            },
            {
                "text_color": "no such colour",
            },
            {
                "box_color": (0.0, 0.0, 2.0),
            },
            {
                "box_alpha": 1.5,
            },
        ]
        for setting in settings:
            with self.subTest(setting=setting), self.assertRaises(ValueError):
                TextBoxStyle(**setting)


class TestDrawTextBox(unittest.TestCase):

    def test_box_has_the_chosen_colors(
        self,
    ) -> None:
        text_box = draw_text_boxes.draw_text_box(
            {"speed": "fast"},
            num_pixels_x=NUM_PIXELS_X,
            num_pixels_z=NUM_PIXELS_Z,
            text_box_style=TextBoxStyle(
                text_size_px=40.0,
                text_color="#ff0000",
                box_color=(0.0, 0.0, 1.0),
                box_alpha=0.2,
            ),
        )
        self.assertEqual(text_box[0, 0].tolist(), [0, 0, 255, 51])
        self.assertTrue(numpy.any(numpy.all(text_box == [255, 0, 0, 255], axis=-1)))

    def test_text_keeps_its_size_only_when_it_is_set(
        self,
    ) -> None:
        for text_size_px, size_is_kept in [(20.0, True), (None, False)]:
            with self.subTest(text_size_px=text_size_px):
                small_box, large_box = (
                    draw_text_boxes.draw_text_box(
                        {"speed": "fast"},
                        num_pixels_x=_scale * NUM_PIXELS_X,
                        num_pixels_z=_scale * NUM_PIXELS_Z,
                        text_box_style=TextBoxStyle(text_size_px=text_size_px),
                    ) for _scale in (2, 4)
                )
                self.assertEqual(small_box.shape == large_box.shape, size_is_kept)


class TestComputeBoxPosition(unittest.TestCase):

    def test_boxes_stack_away_from_their_corner(
        self,
    ) -> None:
        text_box = numpy.zeros((30, 100, 4), dtype=numpy.uint8)
        for corner, box_position in [
            (Corners.TopLeft, (0, 50)),
            (Corners.TopRight, (300, 50)),
            (Corners.BottomLeft, (0, 220)),
            ("lower right", (300, 220)),
        ]:
            with self.subTest(corner=corner):
                self.assertEqual(
                    draw_text_boxes.compute_box_position(
                        text_box,
                        num_pixels_x=NUM_PIXELS_X,
                        num_pixels_z=NUM_PIXELS_Z,
                        corner=corner,
                        num_rows_taken=50,
                    ),
                    box_position,
                )

    def test_saved_picture_has_the_view_in_the_chosen_corner(
        self,
    ) -> None:
        orbital_camera = OrbitalCamera(
            target=(0.0, 0.0, 0.0),
            distance=2.0,
            azimuth=0.0,
            elevation=0.0,
            field_of_view=1.0,
            num_pixels_x=NUM_PIXELS_X,
            num_pixels_z=NUM_PIXELS_Z,
        )
        ## the large text does not fit, so that part of it is cut off
        for text_size_px in (10.0, 60.0):
            with self.subTest(text_size_px=text_size_px):
                labelled_picture = camera_info.add_camera_info(
                    numpy.zeros((NUM_PIXELS_Z, NUM_PIXELS_X, 3)),
                    orbital_camera=orbital_camera,
                    text_box_style=TextBoxStyle(
                        corner=Corners.BottomRight,
                        text_size_px=text_size_px,
                    ),
                )
                self.assertTrue(numpy.all(labelled_picture[-1, -1] > 0.5))
        self.assertEqual(labelled_picture.shape, (NUM_PIXELS_Z, NUM_PIXELS_X, 3))


##
## === ENTRY POINT
##

if __name__ == "__main__":
    unittest.main()

## } U-TEST
