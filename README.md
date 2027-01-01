# SceneRenderer (`hlidskjalf`; Odin's high seat)

Projects that render a three-dimensional scene all need a camera, a window to move around in, and a way to save pictures, whatever the scene is. `hlidskjalf` provides these, along with two ways to render: shapes given by signed distance functions are ray traced, and a cube of values is volume rendered. A project can also bring a scene of its own, as long as it can say what colour arrives along a ray. It all runs on the CPU, and the window is limited to rotating, panning and zooming.

<p align="center">
  <img src="./gallery/reflective_sphere.png" width="45%" alt="A reflective sphere in front of a blue backdrop, which it mirrors">
  <img src="./gallery/turbulent_cube.png" width="45%" alt="A cube of synthetic turbulence on white, with lines along its edges">
</p>

Left: a ray traced sphere that reflects the backdrop all around it. Right: a volume rendered random field with a Kolmogorov spectrum, darker where it is denser. For a project built on `hlidskjalf`, see the [Mandelbulb](https://github.com/AstroKriel/Mandelbulb).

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

### Exploring the examples

```bash
uv run demos/demo_reflective_sphere.py
uv run demos/demo_turbulent_cube.py
```

Each opens a window, and the terminal lists what the mouse and keys do. When you close it, the script prints the view you stopped at, and how to save it as a picture or an animation.

### Showing surfaces

`SurfaceScene` ray traces shapes given by signed distance functions, which say how far a point is from the surface, negative inside. Surfaces shadow and reflect each other, and reflect the backdrop:

```python
import numba
import numpy
from hlidskjalf.backdrop import Backdrop
from hlidskjalf.scene_types import Ball
from hlidskjalf.scenes.surfaces.material_types import Material
from hlidskjalf.scenes.surfaces.surface_scene import SurfaceScene
from hlidskjalf.scenes.surfaces.surface_types import Surface


@numba.njit
def compute_sphere_distance(x, y, z):
    return numpy.sqrt(x**2 + y**2 + z**2) - 0.5


sphere = Surface(
    signed_distance_fn=compute_sphere_distance,
    bounding_ball=Ball(center=(0.0, 0.0, 0.0), radius=0.6),
    material=Material(reflected_fraction=0.8),
)
scene = SurfaceScene(
    surfaces=[sphere],
    backdrop=Backdrop(zenith_color=(0.75, 0.88, 1.0), horizon_color=(0.1, 0.16, 0.3)),
)
```

The docstrings of these classes describe the other options, such as coloured lights and colours that vary over a surface.

### Showing a cube of values

`VolumeScene` volume renders values on a uniform grid, where a `TransferTable` sets the colour and extinction of each value:

```python
import numpy
from hlidskjalf.scene_types import Box
from hlidskjalf.scenes.volumes import volume_scene

fractions = numpy.linspace(0.0, 1.0, 256)
scene = volume_scene.VolumeScene(
    values=numpy.random.default_rng(1).random((32, 32, 32)),
    box=Box(lower_corner=(-0.5, -0.5, -0.5), upper_corner=(0.5, 0.5, 0.5)),
    transfer_table=volume_scene.TransferTable(
        value_bounds=(0.0, 1.0),
        colors=numpy.stack([fractions, fractions**2, 1.0 - fractions], axis=1),
        extinctions=20.0 * fractions**4,
    ),
)
```

The box can have any lengths, and any number of cells along each axis.

### Choosing a view

`show_scene` takes either scene, and `view` says what to do with it: `"snapshot"` saves a picture, `"interactive"` opens a window, and `"orbit"` saves an animation that goes around the scene once.

```python
from pathlib import Path
from hlidskjalf.scene_types import OrbitalCamera
from hlidskjalf.views import choose_view

choose_view.show_scene(
    scene,
    orbital_camera=OrbitalCamera(
        target=(0.0, 0.0, 0.0),
        distance=2.2,
        azimuth=0.6,
        elevation=0.4,
        field_of_view=0.8,
        num_pixels_x=800,
        num_pixels_z=600,
    ),
    view="snapshot",
    output_dir=Path("."),
    scene_name="my_scene",
)
```

### Showing your own scene

`show_scene` also takes any class with a `compute_ray_colors` method, as described by `Scene` in `src/hlidskjalf/scene_types.py`.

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
