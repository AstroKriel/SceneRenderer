# SceneRenderer (`hlidskjalf`; Odin's high seat)

`hlidskjalf` is a Python library for turning a 3D scene into a picture that you can move around in. It never knows what the scene is: a fractal, a cloud, and a cube from a simulation all look the same to it.

| a mirror ball in front of a backdrop | a cube of made-up turbulence |
|---|---|
| ![a mirror ball seen from all the way around](./gallery/mirror_ball.gif) | ![a cube of made-up turbulence](./gallery/turbulent_cube.png) |

Both are rendered entirely by this project. The turbulence is random numbers with the spectrum of Kolmogorov's turbulence, made with [`jormi`](https://github.com/AstroKriel/PythonHelpers). The [Mandelbulb](https://github.com/AstroKriel/Mandelbulb) project uses `hlidskjalf` to show a fractal.

A feature belongs here only if it is about rendering or viewing, and at least two projects need it.

---

## Getting set up

```bash
uv sync
```

Open a window on the mirror ball, or on the turbulence. Drag to rotate, drag with the right button to pan, scroll to zoom, and press escape to stop:

```bash
uv run demos/demo_mirror_ball_window.py
uv run demos/demo_turbulent_cube_window.py
```

The other demos save their figures next to themselves, where git ignores them:

```bash
uv run demos/demo_turbulent_cube.py
uv run demos/demo_mirror_ball.py
uv run demos/demo_backdrops.py
uv run demos/demo_fog_ball.py
```

To renew the figures in `gallery/` after the look has changed, set `SAVE_TO_GALLERY` at the top of `demo_mirror_ball.py` and `demo_turbulent_cube.py`, and run them again.

Run the unit tests:

```bash
uv run pytest
```

Run the validation tests, which also save convergence plots to `figures/`:

```bash
uv run vtests/test_fog_ball.py
uv run vtests/test_volume_scene.py
```

---

## Showing your own scene

Anything with a `compute_ray_colors` method can be shown, as described by `Scene` in `scene_types.py`: it is given where the rays start and which way they go, and returns one colour per ray. `VolumeScene` does this for a cube of values. Then:

- `render_pictures.render_picture` makes one picture;
- `view_scenes.SceneViewer` opens a window.

Both take `num_passes`, the number of pictures to average. Averaging smooths jagged edges, and lets a scene follow random light paths: each picture is noisy, but the average is not. A scene that returns light brighter than 1 needs a `display_fn` to turn the average into colours.

---

## Putting a backdrop behind it

A `Backdrop` is a colour for each direction: one solid colour, or a gradient from the horizon to the zenith, with a smooth random pattern on top if you want one. It is fixed in space and infinitely far away, so rotating the camera is like turning around inside it.

A gradient looks the same all the way around, so only the pattern shows that you are moving sideways. `demo_backdrops.py` shows this with a mirror ball.

A scene decides where its light rays end up, so each kind of scene has to ask the backdrop for a colour itself:

- `VolumeScene` and `MirrorBallScene` take a `backdrop`;
- your own scene can call `backdrop.compute_colors` for many rays at once;
- a compiled loop can call `compute_backdrop_color` for one ray, with `backdrop.params`. This is how to follow light that has bounced.

---

## Project layout

```text
<project>/
├── demos/
│   ├── demo_mirror_ball.py  # an animation of a mirror ball, from all the way around
│   ├── demo_mirror_ball_window.py  # opens a window on it
│   ├── demo_backdrops.py  # the mirror ball in front of three backdrops
│   ├── demo_turbulent_cube.py  # a picture of a cube of made-up turbulence
│   ├── demo_turbulent_cube_window.py  # opens a window on it
│   └── demo_fog_ball.py  # a picture of two balls of fog
├── gallery/  # the figures on this page
├── src/
│   └── hlidskjalf/
│       ├── scene_types.py  # the ball, the box, the orbiting camera, and what a scene must be able to do
│       ├── compute_intersections.py  # where rays enter and leave a shape
│       ├── compute_transmittance.py  # how much light survives along a ray
│       ├── create_camera_rays.py  # where the camera sits, and one ray per pixel
│       ├── backdrop.py  # the colour of what surrounds a scene, in each direction
│       ├── mirror_ball.py  # a ball that reflects its backdrop
│       ├── volume_scene.py  # a cube of values that glow and block light
│       ├── _march_volumes.py  # the compiled loops behind it
│       ├── interpolate_grids.py  # the value between cell centres, for compiled loops
│       ├── render_pictures.py  # one picture of a scene, and saving it
│       ├── move_camera.py  # rotate, zoom, and use fewer pixels
│       └── view_scenes.py  # the window
├── utests/  # unit tests
└── vtests/  # comparison with exact answers
```

---

## License

This project is licensed under the MIT License; see the [LICENSE](./LICENSE) file for details.
