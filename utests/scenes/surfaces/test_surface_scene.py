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
from hlidskjalf.backdrop import (
    Backdrop,
    BackdropNoise,
    create_solid_backdrop,
)
from hlidskjalf.scene_types import (
    Ball,
    FloatArray,
    OrbitalCamera,
)
from hlidskjalf.scenes.surfaces.light_types import Lighting, LightSource
from hlidskjalf.scenes.surfaces.material_types import Material
from hlidskjalf.scenes.surfaces.surface_scene import SurfaceScene
from hlidskjalf.scenes.surfaces.surface_types import Surface
from hlidskjalf.vector_operators import Vector

##
## === GLOBAL PARAMS
##

## compiled functions can read plain numbers, but not a `Ball`
CENTER: Vector = (0.3, -0.2, 0.5)
RADIUS: float = 1.5
BOUNDING_BALL: Ball = Ball(
    center=CENTER,
    radius=1.6,
)
WHITE_BACKDROP: Backdrop = create_solid_backdrop((1.0, 1.0, 1.0))
MIRROR: Material = Material(
    color=(0.0, 0.0, 0.0),
    reflected_fraction=1.0,
)
PLAIN: Material = Material()
## without light sources either, the only light is what a surface gives off by itself
NO_AMBIENT: Lighting = Lighting(ambient_brightness=0.0)
## far away, so that its light arrives from the same direction everywhere
OVERHEAD_LIGHT: LightSource = LightSource(
    elevation=0.5 * math.pi,
    distance=1000.0,
    brightness=0.8,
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


@numba.njit
def compute_level_distance(
    _x: float,
    _y: float,
    z: float,
    height: float,
) -> float:
    """Everything below a height, which `bounding_ball` has to cut off."""
    return z - height


@numba.njit
def compute_quartic(
    x: float,
    y: float,
    z: float,
    center_z: float,
) -> float:
    """A ball of radius 1; far too large away from it, as with most functions that are not true distances."""
    return 0.2 * ((x**2 + y**2 + (z - center_z)**2)**2 - 1.0)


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
) -> OrbitalCamera:
    return OrbitalCamera(
        target=CENTER,
        distance=5.0,
        azimuth=azimuth,
        elevation=elevation,
        field_of_view=0.9,
        num_pixels_x=41,
        num_pixels_z=41,
    )


def make_level_surface(
    *,
    height: float,
    radius: float,
    material: Material = PLAIN,
) -> Surface:
    """Level ground that reaches as far as `radius`, over the origin."""
    return Surface(
        signed_distance_fn=compute_level_distance,
        signed_distance_params=(height, ),
        bounding_ball=Ball(
            center=(0.0, 0.0, height),
            radius=radius,
        ),
        material=material,
    )


def make_quartic_surface(
    *,
    center_z: float,
    material: Material = PLAIN,
) -> Surface:
    return Surface(
        signed_distance_fn=compute_quartic,
        signed_distance_params=(center_z, ),
        bounding_ball=Ball(
            center=(0.0, 0.0, center_z),
            radius=1.2,
        ),
        material=material,
    )


def compute_ground_colors(
    surfaces: list[Surface],
    *,
    ambient_brightness: float,
    light_sources: list[LightSource],
) -> FloatArray:
    """Look at the ground at x = 0 and x = 3; shape (2, 3)."""
    scene = SurfaceScene(
        surfaces=surfaces,
        light_sources=light_sources,
        lighting=Lighting(ambient_brightness=ambient_brightness),
        hit_tolerance=1e-6,
    )
    ## from just above the ground, where nothing is in the way
    return numpy.array(
        [
            scene.compute_ray_colors(
                ray_origin=numpy.array([_position_x, 0.0, 0.1]),
                ray_directions=numpy.array([[0.0, 0.0, -1.0]]),
            )[0] for _position_x in (0.0, 3.0)
        ],
    )


def compute_colors_on_both_sides(
    scene: SurfaceScene,
) -> FloatArray:
    """Look at the -x side of the ball, then at its +x side, both from the -y side; shape (2, 3)."""
    return numpy.concatenate(
        [
            scene.compute_ray_colors(
                ray_origin=numpy.array([CENTER[0] + _offset_x, -6.0, CENTER[2]]),
                ray_directions=numpy.array([[0.0, 1.0, 0.0]]),
            ) for _offset_x in (-0.5, 0.5)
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
            backdrop_noise=BackdropNoise(),
        )
        scene = SurfaceScene(
            surfaces=[
                Surface(
                    signed_distance_fn=compute_ball_distance,
                    bounding_ball=BOUNDING_BALL,
                    material=MIRROR,
                ),
            ],
            backdrop=backdrop,
            hit_tolerance=1e-6,
        )
        for azimuth, elevation in [(0.0, 0.0), (1.1, 0.4), (4.0, -1.2)]:
            orbital_camera = make_camera(
                azimuth=azimuth,
                elevation=elevation,
            )
            ray_origin = create_camera_rays.compute_camera_position(orbital_camera)
            ray_directions = create_camera_rays.create_camera_rays(orbital_camera)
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
                surfaces=[
                    Surface(
                        signed_distance_fn=compute_ball_distance,
                        bounding_ball=BOUNDING_BALL,
                        material=Material(
                            color=tint,
                            reflected_fraction=1.0,
                            metalness=metalness,
                        ),
                    ),
                ],
                backdrop=WHITE_BACKDROP,
            )
            for color in compute_colors_on_both_sides(scene):
                numpy.testing.assert_allclose(color, expected_color)


class TestSurfaceScene_Light(unittest.TestCase):

    def test_plain_ball_matches_exact_answer(
        self,
    ) -> None:
        """
        Without a material, brightness is ambient + brightness of the light * cos(angle to the light), since nothing blocks light around a ball.
        """
        scene = SurfaceScene(
            surfaces=[
                Surface(
                    signed_distance_fn=compute_ball_distance,
                    bounding_ball=BOUNDING_BALL,
                ),
            ],
            light_sources=[
                LightSource(
                    azimuth=0.0,
                    elevation=0.0,
                    distance=1000.0,
                    brightness=0.7,
                ),
            ],
            lighting=Lighting(ambient_brightness=0.2),
            hit_tolerance=1e-6,
        )
        cos_light_angle = math.sqrt(1.0 - (0.5 / RADIUS)**2)
        numpy.testing.assert_allclose(
            compute_colors_on_both_sides(scene),
            0.2 + 0.7 * cos_light_angle,
            atol=2e-3,
        )

    def test_lights_add_up(
        self,
    ) -> None:
        """A red light shines straight on the ground, and a blue one at 60 degrees from straight on, so half as brightly."""
        ground = make_level_surface(
            height=0.0,
            radius=5.0,
        )
        red_light = LightSource(
            elevation=0.5 * math.pi,
            distance=1000.0,
            color=(1.0, 0.0, 0.0),
            brightness=0.6,
        )
        blue_light = LightSource(
            elevation=math.pi / 6.0,
            distance=1000.0,
            color=(0.0, 0.5, 1.0),
        )
        for light_sources, expected_color in [
            ([], (0.0, 0.0, 0.0)),
            ([red_light], (0.6, 0.0, 0.0)),
            ([blue_light], (0.0, 0.25, 0.5)),
            ([red_light, blue_light], (0.6, 0.25, 0.5)),
        ]:
            for ground_color in compute_ground_colors(
                [ground],
                    ambient_brightness=0.0,
                    light_sources=light_sources,
            ):
                numpy.testing.assert_allclose(ground_color, expected_color, atol=2e-3)

    def test_each_light_casts_its_own_shadow(
        self,
    ) -> None:
        """A ball of radius 1 at height 3 blocks the light from straight above at x = 0, and the one at 45 degrees at x = 3."""
        surfaces = [
            make_level_surface(
                height=0.0,
                radius=5.0,
            ),
            make_quartic_surface(center_z=3.0),
        ]
        red_light = LightSource(
            elevation=0.5 * math.pi,
            distance=1000.0,
            color=(1.0, 0.0, 0.0),
        )
        ## on the -x side
        blue_light = LightSource(
            azimuth=-0.5 * math.pi,
            elevation=0.25 * math.pi,
            distance=1000.0,
            color=(0.0, 0.0, 1.0),
        )
        numpy.testing.assert_allclose(
            compute_ground_colors(
                surfaces,
                ambient_brightness=0.0,
                light_sources=[red_light, blue_light],
            ),
            [[0.0, 0.0, math.sqrt(0.5)], [1.0, 0.0, 0.0]],
            atol=5e-3,
        )

    def test_light_colours_highlights(
        self,
    ) -> None:
        """A black surface has nothing but highlights, which take the colour and the brightness of the light."""
        light_color = (1.0, 0.5, 0.2)
        white_highlight, colored_highlight = (
            compute_colors_on_both_sides(
                SurfaceScene(
                    surfaces=[
                        Surface(
                            signed_distance_fn=compute_ball_distance,
                            bounding_ball=BOUNDING_BALL,
                            material=Material(
                                color=(0.0, 0.0, 0.0),
                                glossiness=0.0,
                                highlight_strength=1.0,
                            ),
                        ),
                    ],
                    light_sources=[_light_source],
                ),
            ) for _light_source in (
                LightSource(elevation=0.0),
                LightSource(
                    elevation=0.0,
                    color=light_color,
                    brightness=2.0,
                ),
            )
        )
        self.assertGreater(float(numpy.min(white_highlight)), 0.01)
        numpy.testing.assert_allclose(colored_highlight, white_highlight * numpy.multiply(2.0, light_color))

    def test_light_sources_must_be_outside(
        self,
    ) -> None:
        with self.assertRaisesRegex(ValueError, "light source 1 is"):
            SurfaceScene(
                surfaces=[
                    Surface(
                        signed_distance_fn=compute_ball_distance,
                        bounding_ball=Ball(
                            center=(0.0, 0.0, 0.0),
                            radius=10.0,
                        ),
                    ),
                ],
                light_sources=[
                    LightSource(distance=20.0),
                    LightSource(distance=5.0),
                ],
            )


class TestSurfaceScene_Functions(unittest.TestCase):

    def test_functions_must_be_compiled(
        self,
    ) -> None:
        with self.assertRaisesRegex(TypeError, "`signed_distance_fn`"):
            SurfaceScene(
                surfaces=[
                    Surface(
                        signed_distance_fn=compute_uncompiled_distance,
                        bounding_ball=BOUNDING_BALL,
                    ),
                ],
            )

    def test_distance_params_change_the_shape(
        self,
    ) -> None:
        ## this ray passes the centre at a distance of 1
        for radius, expected_brightness in [(0.8, 1.0), (1.2, 0.0)]:
            scene = SurfaceScene(
                surfaces=[
                    Surface(
                        signed_distance_fn=compute_sized_ball_distance,
                        signed_distance_params=(radius, ),
                        bounding_ball=Ball(
                            center=(0.0, 0.0, 0.0),
                            radius=1.5,
                        ),
                    ),
                ],
                light_sources=[],
                lighting=NO_AMBIENT,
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
            surfaces=[
                Surface(
                    signed_distance_fn=compute_ball_distance,
                    bounding_ball=BOUNDING_BALL,
                    material=Material(color=(0.5, 1.0, 1.0)),
                    color_fn=pick_side_color,
                    color_params=(side_colors, ),
                ),
            ],
            light_sources=[],
            lighting=Lighting(ambient_brightness=1.0),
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
            surfaces=[
                Surface(
                    signed_distance_fn=compute_ball_distance,
                    bounding_ball=BOUNDING_BALL,
                    material=Material(glow_color=glow_color),
                    glow_fn=compute_side_glow,
                    glow_params=(0.5, ),
                ),
            ],
            light_sources=[],
            lighting=NO_AMBIENT,
        )
        numpy.testing.assert_allclose(
            compute_colors_on_both_sides(scene),
            [[0.0, 0.0, 0.0], [1.0, 0.5, 0.25]],
        )


class TestSurfaceScene_ManySurfaces(unittest.TestCase):

    def test_nearest_surface_is_seen(
        self,
    ) -> None:
        """Whatever the order they are listed in, and with different kinds of signed distance function."""
        near_surface = make_quartic_surface(
            center_z=0.0,
            material=Material(glow_color=(1.0, 0.0, 0.0)),
        )
        far_surface = make_level_surface(
            height=-3.0,
            radius=5.0,
            material=Material(glow_color=(0.0, 1.0, 0.0)),
        )
        for surfaces in ([near_surface, far_surface], [far_surface, near_surface]):
            scene = SurfaceScene(
                surfaces=surfaces,
                light_sources=[],
                lighting=NO_AMBIENT,
                backdrop=WHITE_BACKDROP,
            )
            for position_x, expected_color in [
                (0.0, (1.0, 0.0, 0.0)),
                (2.0, (0.0, 1.0, 0.0)),
                (9.0, (1.0, 1.0, 1.0)),
            ]:
                ray_colors = scene.compute_ray_colors(
                    ray_origin=numpy.array([position_x, 0.0, 6.0]),
                    ray_directions=numpy.array([[0.0, 0.0, -1.0]]),
                )
                numpy.testing.assert_allclose(ray_colors, [expected_color])

    def test_surfaces_shadow_each_other(
        self,
    ) -> None:
        """What is above the ground blocks the light at 0, but not at 3; what `bounding_ball` cuts off blocks nothing."""
        ground = make_level_surface(
            height=0.0,
            radius=5.0,
        )
        small_roof = make_level_surface(
            height=20.0,
            radius=1.0,
        )
        for surfaces, expected_brightness in [
            ([ground], (0.8, 0.8)),
            ([ground, make_quartic_surface(center_z=20.0)], (0.0, 0.8)),
            ([ground, small_roof], (0.0, 0.8)),
        ]:
            numpy.testing.assert_allclose(
                compute_ground_colors(
                    surfaces,
                    ambient_brightness=0.0,
                    light_sources=[OVERHEAD_LIGHT],
                ),
                numpy.multiply.outer(expected_brightness, (1.0, 1.0, 1.0)),
                atol=1e-4,
            )

    def test_surfaces_block_ambient_light(
        self,
    ) -> None:
        """
        Above the origin, a ball of radius 1 at height 2 is closer than the ground from a height of 0.5 up.

        Light is judged at heights 0.5, 1, 1.5, 2 and 2.5, and the gaps there are at most 0.5, 0, and then negative or 0.
        """
        ground = make_level_surface(
            height=0.0,
            radius=5.0,
        )
        blocked_color, open_color = compute_ground_colors(
            [ground, make_quartic_surface(center_z=2.0)],
            ambient_brightness=1.0,
            light_sources=[],
        )
        self.assertLess(blocked_color[0], 0.21)
        self.assertGreater(open_color[0], 0.8)

    def test_surfaces_reflect_each_other(
        self,
    ) -> None:
        """A ray that meets a level mirror at 45 degrees leaves at 45 degrees, and sees the ball that is there."""
        mirror = make_level_surface(
            height=0.0,
            radius=5.0,
            material=MIRROR,
        )
        glow_color = (0.3, 0.6, 0.9)
        glowing_ball = make_quartic_surface(
            center_z=4.0,
            material=Material(glow_color=glow_color),
        )
        slope = math.sqrt(0.5)
        for surfaces, expected_color in [
            ([mirror], (1.0, 1.0, 1.0)),
            ([mirror, glowing_ball], glow_color),
        ]:
            scene = SurfaceScene(
                surfaces=surfaces,
                light_sources=[],
                lighting=NO_AMBIENT,
                backdrop=WHITE_BACKDROP,
            )
            ## it reaches the mirror at x = -4, and the ball is as high above the origin
            ray_colors = scene.compute_ray_colors(
                ray_origin=numpy.array([-6.0, 0.0, 2.0]),
                ray_directions=numpy.array([[slope, 0.0, -slope]]),
            )
            numpy.testing.assert_allclose(ray_colors, [expected_color])

    def test_needs_a_surface(
        self,
    ) -> None:
        with self.assertRaisesRegex(ValueError, "`surfaces`"):
            SurfaceScene(surfaces=[])


class TestSurfaceScene_SharedWithVolumes(unittest.TestCase):

    def test_hit_distances_match_exact_answer(
        self,
    ) -> None:
        """The first ray meets the front of a mirror ball head on, and the second passes it."""
        scene = SurfaceScene(
            surfaces=[
                Surface(
                    signed_distance_fn=compute_ball_distance,
                    bounding_ball=BOUNDING_BALL,
                    material=MIRROR,
                ),
            ],
            hit_tolerance=1e-6,
        )
        traced_rays = scene.trace_rays(
            ray_origin=numpy.array([CENTER[0], CENTER[1] - 5.0, CENTER[2]]),
            ray_directions=numpy.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0]]),
        )
        numpy.testing.assert_allclose(
            traced_rays.hit_distances,
            (5.0 - RADIUS, numpy.inf),
            atol=1e-5,
        )

    def test_light_transmittance_dims_light_sources_only(
        self,
    ) -> None:
        """Half of the light gets through at x = 0, and all of it at x = 3; ambient light arrives in full."""

        def compute_transmittances(
            points: FloatArray,
            light_position: Vector,
        ) -> FloatArray:
            self.assertEqual(light_position, OVERHEAD_LIGHT.compute_position())
            return numpy.where(points[:, 0] < 1.0, 0.5, 1.0)

        scene = SurfaceScene(
            surfaces=[
                make_level_surface(
                    height=0.0,
                    radius=5.0,
                ),
            ],
            light_sources=[OVERHEAD_LIGHT],
            lighting=Lighting(ambient_brightness=0.1),
            light_transmittance_fn=compute_transmittances,
            hit_tolerance=1e-6,
        )
        colors = [
            scene.compute_ray_colors(
                ray_origin=numpy.array([_position_x, 0.0, 0.1]),
                ray_directions=numpy.array([[0.0, 0.0, -1.0]]),
            )[0] for _position_x in (0.0, 3.0)
        ]
        numpy.testing.assert_allclose(
            colors,
            [[0.5] * 3, [0.9] * 3],
            atol=1e-4,
        )

    def test_occlusion_distance_sets_what_blocks_ambient_light(
        self,
    ) -> None:
        """A roof 2 above the ground blocks ambient light only if the search for it reaches that far."""
        surfaces = [
            make_level_surface(
                height=0.0,
                radius=8.0,
            ),
            Surface(
                signed_distance_fn=compute_quartic,
                signed_distance_params=(3.0, ),
                bounding_ball=Ball(
                    center=(0.0, 0.0, 3.0),
                    radius=1.2,
                ),
            ),
        ]
        brightnesses = [
            SurfaceScene(
                surfaces=surfaces,
                light_sources=[],
                lighting=Lighting(
                    ambient_brightness=1.0,
                    occlusion_distance=_occlusion_distance,
                ),
                hit_tolerance=1e-6,
            ).compute_ray_colors(
                ray_origin=numpy.array([0.0, 0.0, 0.1]),
                ray_directions=numpy.array([[0.0, 0.0, -1.0]]),
            )[0, 0] for _occlusion_distance in (0.5, 4.0)
        ]
        self.assertAlmostEqual(brightnesses[0], 1.0, places=4)
        self.assertLess(brightnesses[1], 0.8)


##
## === ENTRY POINT
##

if __name__ == "__main__":
    unittest.main()

## } U-TEST
