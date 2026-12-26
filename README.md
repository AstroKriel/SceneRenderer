# SceneRenderer (`hlidskjalf`; Odin's high seat)

`hlidskjalf` is a Python library for turning a 3D scene into a picture that you can move around in. It never knows what the scene is: a fractal, a cloud, and a cube from a simulation all look the same to it.

A feature belongs here only if it is about rendering or viewing, and at least two projects need it.

## Getting set up

```bash
uv sync
```

Run the unit tests:

```bash
uv run pytest
```

Run the validation tests, which also save convergence plots to `figures/`:

```bash
uv run vtests/test_fog_ball.py
uv run vtests/test_volume_scene.py
```

Render the ball of fog:

```bash
uv run demos/render_fog_ball.py
```

Open a window on a cube of made-up turbulence. Drag to rotate it, drag with the right button to pan, scroll to zoom, and press escape to stop:

```bash
uv run demos/view_turbulent_cube.py
```

## Showing your own scene

Anything with a `compute_ray_colors` method can be shown, as described by `Scene` in `scene_types.py`: it is given where the rays start and which way they go, and returns one colour per ray. `VolumeScene` does this for a cube of values. Then:

- `render_pictures.render_picture` makes one picture;
- `view_scenes.SceneViewer` opens a window.

Both take `num_passes`, the number of pictures to average. Averaging smooths jagged edges, and lets a scene follow random light paths: each picture is noisy, but the average is not. A scene that returns light brighter than 1 needs a `display_fn` to turn the average into colours.

## Project layout

```text
<project>/
├── demos/
│   ├── render_fog_ball.py  # makes a picture of a ball of fog
│   └── view_turbulent_cube.py  # opens a window on a cube of made-up turbulence
├── src/
│   └── hlidskjalf/
│       ├── scene_types.py  # the ball, the box, the orbiting camera, and what a scene must be able to do
│       ├── compute_intersections.py  # where rays enter and leave a shape
│       ├── compute_transmittance.py  # how much light survives along a ray
│       ├── create_camera_rays.py  # where the camera sits, and one ray per pixel
│       ├── volume_scene.py  # a cube of values that glow and block light
│       ├── _march_volumes.py  # the compiled loops behind it
│       ├── interpolate_grids.py  # the value between cell centres, for compiled loops
│       ├── render_pictures.py  # one picture of a scene, and saving it
│       ├── move_camera.py  # rotate, zoom, and use fewer pixels
│       └── view_scenes.py  # the window
├── utests/  # unit tests
└── vtests/  # comparison with exact answers
```

## License

This project is licensed under the MIT License; see the [LICENSE](./LICENSE) file for details.
