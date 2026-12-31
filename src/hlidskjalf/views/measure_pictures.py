## { MODULE

##
## === DEPENDENCIES
##

## stdlib
from collections import deque
from dataclasses import dataclass, field

##
## === GLOBAL PARAMS
##

## averages are over this many pictures, so that they follow a change but do not jump about
MAX_RECENT_PICTURES: int = 20

##
## === DATA TYPES
##


@dataclass(frozen=True)
class _TimedPicture:
    start_seconds: float
    stop_seconds: float


@dataclass
class PictureTimes:
    """
    How long the most recent pictures took to draw. Pictures of another size start the averages again, because they are not comparable.

    Fields
    ---
    - `num_pixels_x`, `num_pixels_z`:
        The size of the most recent picture, which is smaller than the window while the view moves; 0 before the first one.
    """

    num_pixels_x: int = 0
    num_pixels_z: int = 0
    _recent_pictures: deque[_TimedPicture] = field(
        default_factory=lambda: deque(maxlen=MAX_RECENT_PICTURES),
    )

    def add_picture(
        self,
        *,
        num_pixels_x: int,
        num_pixels_z: int,
        start_seconds: float,
        stop_seconds: float,
    ) -> None:
        """Record one picture, with the readings of one clock when it was begun and when it was on screen."""
        if (num_pixels_x, num_pixels_z) != (self.num_pixels_x, self.num_pixels_z):
            self._recent_pictures.clear()
            self.num_pixels_x = num_pixels_x
            self.num_pixels_z = num_pixels_z
        self._recent_pictures.append(
            _TimedPicture(
                start_seconds=start_seconds,
                stop_seconds=stop_seconds,
            ),
        )

    @property
    def drawing_seconds(
        self,
    ) -> float | None:
        """The average time to draw a picture, without the wait for something new to draw; `None` before the first one."""
        num_recent_pictures = len(self._recent_pictures)
        if num_recent_pictures == 0:
            return None
        total_seconds = sum(
            _picture.stop_seconds - _picture.start_seconds for _picture in self._recent_pictures
        )
        return total_seconds / num_recent_pictures

    @property
    def pictures_per_second(
        self,
    ) -> float | None:
        """How often a picture appeared, with the waits in between; `None` before the second one."""
        num_recent_pictures = len(self._recent_pictures)
        if num_recent_pictures < 2:
            return None
        elapsed_seconds = self._recent_pictures[-1].stop_seconds - self._recent_pictures[0].stop_seconds
        return (num_recent_pictures - 1) / elapsed_seconds

    def describe(
        self,
    ) -> dict[str, str]:
        """Write the measurements as text, by name; empty before the first picture."""
        values: dict[str, str] = {}
        if self.drawing_seconds is not None:
            values["picture size"] = f"{self.num_pixels_x} x {self.num_pixels_z} pixels"
            values["drawing time"] = f"{1000.0 * self.drawing_seconds:.0f} ms per picture"
        if self.pictures_per_second is not None:
            values["picture rate"] = f"{self.pictures_per_second:.1f} per second"
        return values


## } MODULE
