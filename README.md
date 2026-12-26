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

Run the validation test, which also saves a convergence plot to `figures/`:

```bash
uv run vtests/test_fog_ball.py
```

Render the ball of fog:

```bash
uv run demos/render_fog_ball.py
```

## Project layout

```text
<project>/
├── demos/
│   └── render_fog_ball.py  # makes a picture of a ball of fog
├── src/
│   └── hlidskjalf/
│       ├── scene_types.py  # the ball, the orbiting camera, and array types
│       ├── compute_intersections.py  # where rays enter and leave a shape
│       ├── compute_transmittance.py  # how much light survives along a ray
│       └── create_camera_rays.py  # where the camera sits, and one ray per pixel
├── utests/  # unit tests
└── vtests/  # comparison with the exact answer
```

## License

This project is licensed under the MIT License; see the [LICENSE](./LICENSE) file for details.
