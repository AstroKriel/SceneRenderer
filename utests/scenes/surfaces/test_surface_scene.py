## { U-TEST

##
## === DEPENDENCIES
##

## stdlib
import math
import unittest

## third-party
import numba
import numpy

## local
from hlidskjalf import create_camera_rays
from hlidskjalf.backdrop import Backdrop, BackdropNoise, create_solid_backdrop
from hlidskjalf.scene_types import Ball, FloatArray, OrbitCamera
from hlidskjalf.scenes.surfaces.light_types import Lighting, LightSource
from hlidskjalf.scenes.surfaces.material_types import Material
from hlidskjalf.scenes.surfaces.surface_scene import SurfaceScene
from hlidskjalf.vector_operators import Vector

##
## === GLOBAL PARAMS
##

## compiled functions can read plain numbers, but not a `Ball`
CENTER: Vector = (0.3, -0.2, 0.5)
RADIUS: float = 1.5
BOUNDS: Ball = Ball(
    center=CENTER,
    radius=1.6,
)
WHITE_BACKDROP: Backdrop = create_solid_backdrop((1.0, 1.0, 1.0))
MIRROR: Material = Material(
    color=(0.0, 0.0, 0.0),
    reflection=1.0,
)
## no light but what a surface gives off by itself
DARKNESS: Lighting = Lighting(
    ambient=0.0,
    diffuse=0.0,
)

##
## === HELPERS
##


@numba.njit
def compute_ball_distance(
    x: float,
    y: float,
    z: float,
) -> float:
    return numpy.sqrt((x - CENTER[0])**2 + (y - CENTER[1])**2 + (z - CENTER[2])**2) - RADIUS


@numba.njit
def compute_sized_ball_distance(
    x: float,
    y: float,
    z: float,
    radius: float,
) -> float:
    return numpy.sqrt(x**2 + y**2 + z**2) - radius


@numba.njit
def pick_side_color(
    x: float,
    _y: float,
    _z: float,
    side_colors: FloatArray,
) -> Vector:
    """Pick the first colour on the -x side, and the second on the +x side."""
    side_index = int(x > CENTER[0])
    return (side_colors[side_index, 0], side_colors[side_index, 1], side_colors[side_index, 2])


@numba.njit
def compute_side_glow(
    x: float,
    _y: float,
    _z: float,
    strength: float,
) -> float:
    """Glow on the +x side only."""
    return strength * (x > CENTER[0])


def compute_uncompiled_distance(
    x: float,
    y: float,
    z: float,
) -> float:
    return math.sqrt(x**2 + y**2 + z**2) - 1.0


def make_camera(
    *,
    azimuth: float,
    elevation: float,
) -> OrbitCamera:
    return OrbitCamera(
        target=CENTER,
        distance=5.0,
        azimuth=azimuth,
        elevation=elevation,
        field_of_view=0.9,
        num_pixels_x=41,
        num_pixels_z=41,
    )


def compute_colors_on_both_sides(
    scene: SurfaceScene,
) -> FloatArray:
    """Look at the -x side of the ball, then at its +x side, both from the -y side; shape (2, 3)."""
    return numpy.concatenate(
        [
            scene.compute_ray_colors(
                ray_origin=numpy.array([CENTER[0] + offset_x, -6.0, CENTER[2]]),
                ray_directions=numpy.array([[0.0, 1.0, 0.0]]),
            ) for offset_x in (-0.5, 0.5)
        ],
    )


##
## === TEST SUITE
##


class TestSurfaceScene_Mirror(unittest.TestCase):

    def test_reflections_match_exact_answer(
        self,
    ) -> None:
        """
        A ray that would pass the centre at distance b meets the surface at an angle i, where sin(i) = b / radius, and turns by pi - 2i, away from the centre.
        """
        backdrop = Backdrop(
            zenith_color=(0.2, 0.4, 0.8),
            horizon_color=(0.9, 0.5, 0.2),
            noise=BackdropNoise(),
        )
        scene = SurfaceScene(
            distance_fn=compute_ball_distance,
            bounds=BOUNDS,
            material=MIRROR,
            backdrop=backdrop,
            hit_tolerance=1e-6,
        )
        for azimuth, elevation in [(0.0, 0.0), (1.1, 0.4), (4.0, -1.2)]:
            camera = make_camera(
                azimuth=azimuth,
                elevation=elevation,
            )
            ray_origin = create_camera_rays.compute_camera_position(camera)
            ray_directions = create_camera_rays.create_camera_rays(camera)
            offset = numpy.array(CENTER) - ray_origin
            ## from the centre of the ball to the closest point of each ray
            closest_offsets = (ray_directions @ offset)[:, numpy.newaxis] * ray_directions - offset
            miss_distances = numpy.linalg.norm(closest_offsets, axis=1)
            hits_ball = miss_distances < RADIUS
            expected_directions = ray_directions.copy()
            ## the middle ray has no sideways part, so dividing by a tiny distance would only add noise
            outward_directions = closest_offsets[hits_ball] / numpy.maximum(
                miss_distances[hits_ball, numpy.newaxis],
                1e-9,
            )
            turn_angles = math.pi - 2.0 * numpy.arcsin(miss_distances[hits_ball] / RADIUS)
            expected_directions[hits_ball] = (
                numpy.cos(turn_angles)[:, numpy.newaxis] * ray_directions[hits_ball] +
                numpy.sin(turn_angles)[:, numpy.newaxis] * outward_directions
            )
            ## where a ray only just grazes the ball, the hit tolerance matters most
            is_checked = numpy.abs(miss_distances - RADIUS) > 0.01
            self.assertGreater(int(numpy.count_nonzero(is_checked & hits_ball)), 500)
            self.assertGreater(int(numpy.count_nonzero(is_checked & ~hits_ball)), 100)
            numpy.testing.assert_allclose(
                scene.compute_ray_colors(
                    ray_origin=ray_origin,
                    ray_directions=ray_directions,
                )[is_checked],
                backdrop.compute_colors(expected_directions[is_checked]),
                atol=5e-4,
            )

    def test_metals_tint_what_they_reflect(
        self,
    ) -> None:
        tint = (0.9, 0.6, 0.3)
        for metalness, expected_color in [(0.0, (1.0, 1.0, 1.0)), (1.0, tint)]:
            scene = SurfaceScene(
                distance_fn=compute_ball_distance,
                bounds=BOUNDS,
                material=Material(
                    color=tint,
                    reflection=1.0,
                    metalness=metalness,
                ),
                backdrop=WHITE_BACKDROP,
            )
            for color in compute_colors_on_both_sides(scene):
                numpy.testing.assert_allclose(color, expected_color)


class TestSurfaceScene_Light(unittest.TestCase):

    def test_plain_ball_matches_exact_answer(
        self,
    ) -> None:
        """
        Without a material, brightness is ambient + diffuse * cos(angle to the light), since nothing blocks light around a ball.
        """
        scene = SurfaceScene(
            distance_fn=compute_ball_distance,
            bounds=BOUNDS,
            light_source=LightSource(
                azimuth=0.0,
                elevation=0.0,
                distance=1000.0,
            ),
            lighting=Lighting(
                ambient=0.2,
                diffuse=0.7,
            ),
            hit_tolerance=1e-6,
        )
        cos_light_angle = math.sqrt(1.0 - (0.5 / RADIUS)**2)
        numpy.testing.assert_allclose(
            compute_colors_on_both_sides(scene),
            0.2 + 0.7 * cos_light_angle,
            atol=2e-3,
        )

    def test_light_source_must_be_outside(
        self,
    ) -> None:
        with self.assertRaisesRegex(ValueError, "`light_source`"):
            SurfaceScene(
                distance_fn=compute_ball_distance,
                bounds=Ball(
                    center=(0.0, 0.0, 0.0),
                    radius=10.0,
                ),
            )


class TestSurfaceScene_Functions(unittest.TestCase):

    def test_functions_must_be_compiled(
        self,
    ) -> None:
        with self.assertRaisesRegex(TypeError, "`distance_fn`"):
            SurfaceScene(
                distance_fn=compute_uncompiled_distance,
                bounds=BOUNDS,
            )

    def test_distance_params_change_the_shape(
        self,
    ) -> None:
        ## this ray passes the centre at a distance of 1
        for radius, expected_brightness in [(0.8, 1.0), (1.2, 0.0)]:
            scene = SurfaceScene(
                distance_fn=compute_sized_ball_distance,
                distance_params=(radius,),
                bounds=Ball(
                    center=(0.0, 0.0, 0.0),
                    radius=1.5,
                ),
                lighting=DARKNESS,
                backdrop=WHITE_BACKDROP,
            )
            ray_colors = scene.compute_ray_colors(
                ray_origin=numpy.array([1.0, -6.0, 0.0]),
                ray_directions=numpy.array([[0.0, 1.0, 0.0]]),
            )
            numpy.testing.assert_allclose(ray_colors, expected_brightness)

    def test_color_fn_varies_the_colour(
        self,
    ) -> None:
        side_colors = numpy.array([[1.0, 0.0, 0.0], [0.0, 0.5, 1.0]])
        scene = SurfaceScene(
            distance_fn=compute_ball_distance,
            bounds=BOUNDS,
            material=Material(color=(0.5, 1.0, 1.0)),
            lighting=Lighting(
                ambient=1.0,
                diffuse=0.0,
            ),
            color_fn=pick_side_color,
            color_params=(side_colors,),
        )
        numpy.testing.assert_allclose(
            compute_colors_on_both_sides(scene),
            [[0.5, 0.0, 0.0], [0.0, 0.5, 1.0]],
            atol=1e-3,
        )

    def test_glow_fn_varies_the_glow(
        self,
    ) -> None:
        glow_color = (2.0, 1.0, 0.5)
        scene = SurfaceScene(
            distance_fn=compute_ball_distance,
            bounds=BOUNDS,
            material=Material(glow_color=glow_color),
            lighting=DARKNESS,
            glow_fn=compute_side_glow,
            glow_params=(0.5,),
        )
        numpy.testing.assert_allclose(
            compute_colors_on_both_sides(scene),
            [[0.0, 0.0, 0.0], [1.0, 0.5, 0.25]],
        )


##
## === ENTRY POINT
##

if __name__ == "__main__":
    unittest.main()

## } U-TEST
