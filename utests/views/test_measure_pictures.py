## { U-TEST

##
## === DEPENDENCIES
##

## stdlib
import unittest

## local
from hlidskjalf.views.measure_pictures import MAX_RECENT_PICTURES, PictureTimes

##
## === HELPERS
##


def add_pictures(
    picture_times: PictureTimes,
    *,
    num_pictures: int,
    drawing_seconds: float,
    num_pixels_x: int = 80,
) -> None:
    """Add a picture that appears at the end of each second."""
    for picture_index in range(num_pictures):
        picture_times.add_picture(
            num_pixels_x=num_pixels_x,
            num_pixels_z=60,
            start_seconds=picture_index + 1.0 - drawing_seconds,
            stop_seconds=picture_index + 1.0,
        )


##
## === TEST SUITE
##


class TestPictureTimes(unittest.TestCase):

    def test_nothing_is_described_before_the_first_picture(
        self,
    ) -> None:
        self.assertEqual(PictureTimes().describe(), {})

    def test_measurements_keep_their_names(
        self,
    ) -> None:
        picture_times = PictureTimes()
        start_values = picture_times.measure()
        self.assertIsNone(start_values["frames_per_s"])
        add_pictures(
            picture_times,
            num_pictures=5,
            drawing_seconds=0.25,
        )
        values = picture_times.measure()
        self.assertEqual(list(values), list(start_values))
        self.assertEqual(values["rendering_cost_ms"], 250.0)

    def test_one_picture_has_no_rate(
        self,
    ) -> None:
        picture_times = PictureTimes()
        add_pictures(
            picture_times,
            num_pictures=1,
            drawing_seconds=0.25,
        )
        self.assertEqual(
            picture_times.describe(),
            {
                "frame size": "80 x 60 pixels",
                "rendering cost": "250 ms per frame",
            },
        )

    def test_waiting_counts_for_the_rate_but_not_for_drawing(
        self,
    ) -> None:
        picture_times = PictureTimes()
        add_pictures(
            picture_times,
            num_pictures=5,
            drawing_seconds=0.25,
        )
        self.assertEqual(picture_times.drawing_seconds, 0.25)
        self.assertEqual(picture_times.pictures_per_second, 1.0)

    def test_old_pictures_are_forgotten(
        self,
    ) -> None:
        picture_times = PictureTimes()
        add_pictures(
            picture_times,
            num_pictures=1,
            drawing_seconds=0.75,
        )
        add_pictures(
            picture_times,
            num_pictures=MAX_RECENT_PICTURES,
            drawing_seconds=0.25,
        )
        self.assertEqual(picture_times.drawing_seconds, 0.25)

    def test_another_size_starts_again(
        self,
    ) -> None:
        picture_times = PictureTimes()
        add_pictures(
            picture_times,
            num_pictures=5,
            drawing_seconds=0.25,
        )
        add_pictures(
            picture_times,
            num_pictures=1,
            drawing_seconds=0.5,
            num_pixels_x=160,
        )
        self.assertEqual(picture_times.drawing_seconds, 0.5)
        self.assertIsNone(picture_times.pictures_per_second)


##
## === ENTRY POINT
##

if __name__ == "__main__":
    unittest.main()

## } U-TEST
