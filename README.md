# SceneRenderer (`hlidskjalf`; Odin's high seat)

Projects that render a three-dimensional scene all need a camera, a window to move around in, and a way to save pictures, whatever the scene is. `hlidskjalf` provides these for any scene that can say what colour arrives along a ray, such as a fractal, a cloud, or a cube from a simulation. It runs on the CPU, and is limited to viewing: it rotates, pans and zooms, while each project decides what its scene looks like.

<p align="center">
  <a href="./gallery/mirror_ball.gif"><img src="./gallery/mirror_ball.gif" width="32%" alt="A mirror ball in front of a backdrop, seen from all the way around"></a>
  <a href="./gallery/turbulent_cube-backdrop=black.png"><img src="./gallery/turbulent_cube-backdrop=black.png" width="32%" alt="A cube of synthetic turbulence on black"></a>
  <a href="./gallery/turbulent_cube-backdrop=white.png"><img src="./gallery/turbulent_cube-backdrop=white.png" width="32%" alt="The same cube on white, with dense gas in orange and thin gas in green"></a>
</p>

From left to right: a mirror ball in front of a backdrop, and the same cube of synthetic turbulence on black and on white. The turbulence is a random field with a Kolmogorov spectrum. On black, only the dense gas shows; on white, dense gas is orange, thin gas is green, and gas in between is clear. For a project built on `hlidskjalf`, see the [Mandelbulb](https://github.com/AstroKriel/Mandelbulb).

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
uv run demos/demo_turbulent_cube_window.py
```

Drag to rotate, drag with the right button to pan, scroll to zoom, and press escape to stop. `demo_mirror_ball_window.py` opens the mirror ball in the same way, and the other scripts in `demos/` save figures next to themselves.

### Showing a cube of values

`VolumeScene` renders values on a uniform grid, where a `TransferTable` sets the colour and extinction of each value:

```python
import numpy
from hlidskjalf import view_scenes, volume_scene
from hlidskjalf.scene_types import Box, OrbitCamera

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
camera = OrbitCamera(
    target=(0.0, 0.0, 0.0),
    distance=2.2,
    azimuth=0.6,
    elevation=0.4,
    field_of_view=0.8,
    num_pixels_x=800,
    num_pixels_z=600,
)
view_scenes.SceneViewer(scene, camera=camera).run()
```

The box can have any lengths, and any number of cells along each axis. To draw its edges, also pass `VolumeScene` a `wireframe`, such as `Wireframe(line_width=0.005, color=(0.0, 0.0, 0.0))` from `hlidskjalf.wireframe`. Edges behind the box are dimmed by the values in front of them.

To save a picture instead, pass the same scene and camera to `render_pictures.render_picture`. Both take `num_passes`, the number of pictures to average, which smooths edges and noise.

### Showing your own scene

Write a class with a `compute_ray_colors` method, as described by `Scene` in `src/hlidskjalf/scene_types.py`. It takes the origin and directions of the rays, and returns one colour per ray. If those colours can be brighter than 1, also pass `SceneViewer` a `display_fn` that maps them to between 0 and 1.

### Adding a backdrop

A `Backdrop` gives every direction a colour, either solid or a gradient from the horizon to the zenith, with optional noise. It is fixed in space, so rotating the view is like turning around inside it. `VolumeScene` and `MirrorBallScene` take one as `backdrop`, and your own scene can call `backdrop.compute_colors`.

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
├── src/hlidskjalf/  # the camera, the window, and the scenes that come with it
├── demos/  # scripts that show what the library does
├── gallery/  # the figures above
├── utests/  # unit tests
└── vtests/  # validation tests
```

---

## License

This project is licensed under the MIT License; see the [LICENSE](./LICENSE) file for details.
