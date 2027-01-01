# SceneRenderer (`hlidskjalf`; Odin's high seat)

Projects that render a three-dimensional scene all need a camera, a window to move around in, and a way to save pictures, whatever the scene is. `hlidskjalf` provides these, along with two ways to render: shapes given by signed distance functions are ray traced, and a cube of values is volume rendered. A project can also bring a scene of its own, as long as it can say what colour arrives along a ray. It all runs on the CPU, and the window is limited to rotating, panning and zooming.

<p align="center">
  <img src="./gallery/turbulent_cube.png" width="60%" alt="A cube of synthetic turbulence on white, with lines along its edges">
</p>

The figure shows a random field with a Kolmogorov spectrum, darker where it is denser. For a project built on `hlidskjalf`, see the [Mandelbulb](https://github.com/AstroKriel/Mandelbulb).

---

## Getting set up

Clone the repository and install the library, along with what the demos need, using [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/AstroKriel/SceneRenderer.git
cd SceneRenderer
uv sync
```

A project that opens a window depends on `hlidskjalf[interactive]`, which adds `pygame-ce`. One that only saves pictures depends on plain `hlidskjalf`.

---

## Quick start

### Exploring an example

```bash
uv run demos/demo_turbulent_cube.py
```

In the window:

| Input | What it does |
|---|---|
| drag | rotate around the vertical axis through the middle of the view, and tilt |
| drag with the right button, or arrow keys | pan; the middle of the view, and so the axis, moves along |
| scroll | zoom |
| R | go back to the first view |
| escape | stop |

The window opens in the middle of the screen, at up to half its width and height, and can be resized. A project can choose another size and place: `window_placement=WindowPlacement(screen_fraction=0.8, center=(0.0, 0.0))` fills up to 80% of the screen, from the top left corner. The camera's `num_pixels_x` and `num_pixels_z` set how many pixels are drawn, and the picture is stretched to fill the window, so a larger window looks softer but is as quick to draw.

The script then prints the view you stopped at. To save it, paste those lines into `ORBITAL_CAMERA` in the script, and change `VIEW` to `Views.SNAPSHOT` or `Views.ORBIT`. `SHOW_CAMERA_INFO` writes the view in the top left corner.

`demo_reflective_sphere.py` has the same options, and shows a ray traced reflective sphere in front of a backdrop.

### Showing surfaces

`SurfaceScene` ray traces shapes by marching along their signed distance functions, which say how far a point is from the surface, negative inside. The surfaces in a scene shadow and reflect each other. This is a ring with a reflective sphere in the middle:

```python
import numba
import numpy
from hlidskjalf.scene_types import Ball
from hlidskjalf.scenes.surfaces.material_types import Material
from hlidskjalf.scenes.surfaces.surface_scene import SurfaceScene
from hlidskjalf.scenes.surfaces.surface_types import Surface


@numba.njit
def compute_ring_distance(x, y, z):
    return numpy.sqrt((numpy.sqrt(x**2 + y**2) - 0.7)**2 + z**2) - 0.2


@numba.njit
def compute_sphere_distance(x, y, z):
    return numpy.sqrt(x**2 + y**2 + z**2) - 0.4


ring = Surface(
    signed_distance_fn=compute_ring_distance,
    bounding_ball=Ball(
        center=(0.0, 0.0, 0.0),
        radius=1.0,
    ),
    material=Material(color=(1.0, 0.56, 0.36)),
)
sphere = Surface(
    signed_distance_fn=compute_sphere_distance,
    bounding_ball=Ball(
        center=(0.0, 0.0, 0.0),
        radius=0.5,
    ),
    material=Material(reflected_fraction=0.8),
)
surface_scene = SurfaceScene(surfaces=[ring, sphere])
```

`color_fn` and `glow_fn` vary the colour and the glow of a `Surface` from point to point. A `SurfaceScene` also takes a list of `light_sources`, each with its own position, colour and brightness, the shared `lighting`, and a `backdrop`. The docstrings of these classes describe every option.

To draw something else in the same picture, such as a cloud above a landscape, call `trace_rays` instead of `compute_ray_colors`. It also returns how far away each surface is, so your own scene knows where to stop. `light_transmittance_fn` lets that object cast shadows on the surfaces.

Shapes that should become one object, with one material, belong in one signed distance function: `min(a, b)` joins two of them, and `max(a, -b)` cuts the second out of the first.

> **Note:** a compiled function treats the values it reads from outside as fixed. To change a number without compiling again, make it an extra argument after `x, y, z`, and pass its value in `signed_distance_params`, `color_params` or `glow_params`.

### Showing a cube of values

`VolumeScene` volume renders values on a uniform grid, where a `TransferTable` sets the colour and extinction of each value:

```python
import numpy
from hlidskjalf.scene_types import Box, OrbitalCamera
from hlidskjalf.scenes.volumes import volume_scene

fractions = numpy.linspace(0.0, 1.0, 256)
scene = volume_scene.VolumeScene(
    values=numpy.random.default_rng(1).random((32, 32, 32)),
    box=Box(
        lower_corner=(-0.5, -0.5, -0.5),
        upper_corner=(0.5, 0.5, 0.5),
    ),
    transfer_table=volume_scene.TransferTable(
        value_bounds=(0.0, 1.0),
        colors=numpy.stack([fractions, fractions**2, 1.0 - fractions], axis=1),
        extinctions=20.0 * fractions**4,
    ),
)
orbital_camera = OrbitalCamera(
    target=(0.0, 0.0, 0.0),
    distance=2.2,
    azimuth=0.6,
    elevation=0.4,
    field_of_view=0.8,
    num_pixels_x=800,
    num_pixels_z=600,
)
```

The box can have any lengths, and any number of cells along each axis. To draw its edges, also pass a `Wireframe` from `hlidskjalf.scenes.volumes.wireframe`.

### Choosing a view

`choose_view.show_scene` shows any scene in one of three ways, chosen by `view`:

| `view` | What it does |
|---|---|
| `"snapshot"` | saves one picture |
| `"interactive"` | opens a window to move around in |
| `"orbit"` | saves an animation that goes around the scene once |

```python
from pathlib import Path
from hlidskjalf.views import choose_view

choose_view.show_scene(
    scene,
    orbital_camera=orbital_camera,
    view="snapshot",
    output_dir=Path("."),
    scene_name="random_cube",
    num_passes=4,
    show_camera_info=True,
)
```

`num_passes` is the number of pictures to average, which smooths edges and noise. `show_camera_info` writes the camera's settings in the top left corner. `show_performance` writes how long a picture takes to draw, and how many appear per second, in the same corner of the window. `text_box_style` changes the corner, the size of the text, and the colours, such as `TextBoxStyle(corner="lower right", text_size_px=14, text_color="white", box_color="black")`. `SceneViewer` can also save those measurements every second, to the `.csv` file given as `performance_file_path`.

### Showing your own scene

Write a class with a `compute_ray_colors` method, as described by `Scene` in `src/hlidskjalf/scene_types.py`. If those colours can be brighter than 1, also pass `show_scene` a `display_fn` that maps them to between 0 and 1.

### Adding a backdrop

A `Backdrop` gives every direction a colour, either solid or a gradient from the horizon to the zenith, with optional noise. It is fixed in space, so rotating the view is like turning around inside it. Your own scene can call `backdrop.compute_colors`.

> **Note:** a gradient looks the same all the way around, so sideways rotation only shows in the backdrop if it has noise.

---

## Running the test suite

Run the unit tests:

```bash
uv run pytest
```

Run the validation tests, which compare with exact solutions and save convergence plots to `figures/`:

```bash
uv run vtests/run_all.py
```

---

## Project layout

```text
SceneRenderer/
├── src/hlidskjalf/  # the camera and the backdrop, which everything below shares
│   ├── scenes/  # the two ways to render
│   │   ├── surfaces/  # ray traced, by marching along signed distance functions; materials and light
│   │   └── volumes/  # volume rendered: values on a grid
│   └── views/  # the window, and saving pictures and animations
├── demos/  # scripts that show what the library does
├── gallery/  # the figures above
├── utests/  # unit tests
└── vtests/  # validation tests
```

---

## License

This project is licensed under the MIT License; see the [LICENSE](./LICENSE) file for details.
